//! Inference engine: one worker thread owns the llama.cpp backend, the loaded model and its context.
//!
//! Requests (load / unload / generate) are queued on a channel and handled in order, so the UI
//! and the HTTP API can share one model without locking. Speed-relevant choices:
//! - weights are mmap'ed and offloaded to the GPU (Metal / CUDA / Vulkan) by default: all layers
//!   when they fit, otherwise as many as fit in free VRAM (llama.cpp's own fitting), the rest on CPU;
//! - the KV cache is kept between requests and only the part of the new prompt that differs
//!   from the previous one is evaluated (a chat turn re-uses the whole history: near-zero
//!   prompt time even for long conversations);
//! - prompt tokens are decoded in large batches, generated tokens one at a time.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use crate::template::{ChatMessage, JinjaTemplate, chatml};

const N_BATCH: u32 = 2048;
const N_UBATCH: u32 = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadOptions {
    /// Context length in tokens. 0 = min(model's training context, 8192).
    pub n_ctx: u32,
    /// Layers to offload to the GPU. -1 = automatic (all that fit in free VRAM).
    pub n_gpu_layers: i32,
    /// CPU threads for generation. 0 = automatic.
    pub n_threads: u32,
    pub flash_attn: bool,
    /// Store the KV cache as q8_0: half the memory of f16 for long contexts.
    pub kv_q8: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { n_ctx: 0, n_gpu_layers: -1, n_threads: 0, flash_attn: true, kv_q8: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GenOptions {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    /// 0 = until the end-of-turn token or the context is full.
    pub max_tokens: u32,
    pub seed: Option<u32>,
    pub stop: Vec<String>,
    /// Passed to the chat template as `enable_thinking` (Qwen3 style reasoning models).
    pub think: bool,
}

impl Default for GenOptions {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            max_tokens: 0,
            seed: None,
            stop: Vec::new(),
            think: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub name: String,
    pub arch: String,
    pub n_params: u64,
    pub size: u64,
    pub n_ctx: u32,
    pub n_ctx_train: u32,
    pub n_gpu_layers: i32,
    pub n_layer: u32,
    /// "jinja" (model's own template), "builtin" (llama.cpp detection) or "chatml" (fallback).
    pub template: &'static str,
    pub load_ms: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// Prompt tokens that were already in the KV cache (not evaluated again).
    pub cached_tokens: usize,
    pub gen_tokens: usize,
    pub prompt_ms: f64,
    pub gen_ms: f64,
    /// "stop" | "length" | "cancelled"
    pub finish: &'static str,
    /// Older messages dropped to fit the context.
    pub dropped_messages: usize,
}

impl GenStats {
    pub fn tokens_per_sec(&self) -> f64 {
        if self.gen_ms > 0.0 { self.gen_tokens as f64 * 1000.0 / self.gen_ms } else { 0.0 }
    }
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    /// A piece of the answer. `thinking` is true inside a `<think>` block.
    Text { text: String, thinking: bool },
    Done(Result<GenStats, String>),
}

pub type Sink = Box<dyn FnMut(GenEvent) + Send>;
pub type Progress = Box<dyn FnMut(f32) + Send>;

enum Cmd {
    Load { path: PathBuf, opts: LoadOptions, progress: Progress, reply: oneshot::Sender<Result<ModelInfo, String>> },
    Unload { reply: oneshot::Sender<()> },
    /// Free everything (model, context, backend) and end the worker thread.
    Shutdown { reply: oneshot::Sender<()> },
    Generate { messages: Vec<ChatMessage>, opts: GenOptions, cancel: Arc<AtomicBool>, sink: Sink },
    /// Can llama.cpp open this GGUF? (`None` = could not check)
    Probe { path: PathBuf, reply: oneshot::Sender<Option<bool>> },
}

#[derive(Default)]
struct Shared {
    model: Option<ModelInfo>,
    loading: Option<PathBuf>,
    busy: bool,
}

/// Cheap to clone; all clones talk to the same worker thread.
#[derive(Clone)]
pub struct Engine {
    tx: Sender<Cmd>,
    shared: Arc<Mutex<Shared>>,
    gpu: Arc<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineStatus {
    pub model: Option<ModelInfo>,
    pub loading: Option<PathBuf>,
    pub busy: bool,
    /// GPU backend devices llama.cpp found (empty = CPU only).
    pub gpu: String,
}

impl Engine {
    pub fn spawn() -> Self {
        let (tx, rx) = channel();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let (gpu_tx, gpu_rx) = std::sync::mpsc::sync_channel(1);
        let s = shared.clone();
        std::thread::Builder::new()
            .name("llm-engine".into())
            .spawn(move || worker(rx, s, gpu_tx))
            .expect("spawn engine thread");
        let gpu = gpu_rx.recv().unwrap_or_default();
        Self { tx, shared, gpu: Arc::new(gpu) }
    }

    pub fn status(&self) -> EngineStatus {
        let s = self.shared.lock().unwrap();
        EngineStatus { model: s.model.clone(), loading: s.loading.clone(), busy: s.busy, gpu: (*self.gpu).clone() }
    }

    pub fn current(&self) -> Option<ModelInfo> {
        self.shared.lock().unwrap().model.clone()
    }

    pub async fn load(&self, path: PathBuf, opts: LoadOptions, progress: Progress) -> Result<ModelInfo, String> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Cmd::Load { path, opts, progress, reply }).map_err(|_| "엔진이 종료되었습니다".to_string())?;
        rx.await.map_err(|_| "엔진이 종료되었습니다".to_string())?
    }

    /// Checks whether llama.cpp can open a GGUF: reads the metadata and tensor layout only (no
    /// weights, no memory allocated). `None` while a model is loading or generating, so the check
    /// never waits behind a long reply.
    pub async fn probe(&self, path: PathBuf) -> Option<bool> {
        {
            let s = self.shared.lock().unwrap();
            if s.busy || s.loading.is_some() {
                return None;
            }
        }
        let (reply, rx) = oneshot::channel();
        self.tx.send(Cmd::Probe { path, reply }).ok()?;
        rx.await.ok().flatten()
    }

    pub async fn unload(&self) {
        let (reply, rx) = oneshot::channel();
        if self.tx.send(Cmd::Unload { reply }).is_ok() {
            let _ = rx.await;
        }
    }

    /// Frees the model before the process exits. Call on shutdown: with Metal, exiting while
    /// GPU buffers are still alive trips an assertion in ggml's static destructors.
    pub fn shutdown_blocking(&self) {
        let (reply, rx) = oneshot::channel();
        if self.tx.send(Cmd::Shutdown { reply }).is_ok() {
            let _ = rx.blocking_recv();
        }
    }

    /// Queue a chat completion. Events arrive on `sink` from the engine thread; the last one is
    /// always `GenEvent::Done`. Set the returned flag to stop early.
    pub fn generate(&self, messages: Vec<ChatMessage>, opts: GenOptions, sink: Sink) -> Arc<AtomicBool> {
        let cancel = Arc::new(AtomicBool::new(false));
        self.generate_with(messages, opts, cancel.clone(), sink);
        cancel
    }

    /// Like [`Self::generate`] with a caller-owned cancel flag.
    pub fn generate_with(&self, messages: Vec<ChatMessage>, opts: GenOptions, cancel: Arc<AtomicBool>, sink: Sink) {
        let cmd = Cmd::Generate { messages, opts, cancel, sink };
        if let Err(std::sync::mpsc::SendError(Cmd::Generate { mut sink, .. })) = self.tx.send(cmd) {
            sink(GenEvent::Done(Err("엔진이 종료되었습니다".into())));
        }
    }
}

fn worker(rx: Receiver<Cmd>, shared: Arc<Mutex<Shared>>, gpu_tx: std::sync::mpsc::SyncSender<String>) {
    let mut backend = match LlamaBackend::init() {
        Ok(b) => b,
        Err(e) => {
            tracing::error!("llama backend init failed: {e}");
            let _ = gpu_tx.send(String::new());
            // Answer every request with the error instead of hanging callers.
            for cmd in rx {
                fail(cmd, &format!("llama.cpp 초기화 실패: {e}"));
            }
            return;
        }
    };
    if std::env::var_os("RUST_LLM_VERBOSE").is_none() {
        backend.void_logs();
    }
    let gpu = llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|d| !matches!(d.device_type, llama_cpp_2::LlamaBackendDeviceType::Cpu | llama_cpp_2::LlamaBackendDeviceType::Accelerator))
        .map(|d| d.description)
        .collect::<Vec<_>>()
        .join(", ");
    let has_gpu = !gpu.is_empty();
    let _ = gpu_tx.send(gpu);

    let mut pending: Option<Cmd> = None;
    let mut shutdown_reply = None;
    loop {
        let Some(cmd) = pending.take().or_else(|| rx.recv().ok()) else { break };
        match cmd {
            Cmd::Shutdown { reply } => {
                shutdown_reply = Some(reply);
                break;
            }
            Cmd::Load { path, opts, progress, reply } => {
                shared.lock().unwrap().loading = Some(path.clone());
                let started = Instant::now();
                let loaded = load_model(&backend, &path, &opts, has_gpu, progress);
                shared.lock().unwrap().loading = None;
                match loaded {
                    Ok((model, gpu_layers)) => {
                        pending = run_loaded(&backend, model, gpu_layers, path, opts, started, reply, &rx, &shared);
                    }
                    Err(e) => {
                        let _ = reply.send(Err(e));
                    }
                }
            }
            Cmd::Probe { path, reply } => {
                let _ = reply.send(Some(probe_model(&backend, &path)));
            }
            other => fail(other, "로드된 모델이 없습니다"),
        }
    }
    drop(backend);
    if let Some(r) = shutdown_reply {
        let _ = r.send(());
    }
    // Anything queued after shutdown gets an answer instead of hanging.
    for cmd in rx.try_iter() {
        fail(cmd, "엔진이 종료되었습니다");
    }
}

fn fail(cmd: Cmd, msg: &str) {
    match cmd {
        Cmd::Load { reply, .. } => {
            let _ = reply.send(Err(msg.to_string()));
        }
        Cmd::Unload { reply } | Cmd::Shutdown { reply } => {
            let _ = reply.send(());
        }
        Cmd::Generate { mut sink, .. } => sink(GenEvent::Done(Err(msg.to_string()))),
        Cmd::Probe { reply, .. } => {
            let _ = reply.send(None);
        }
    }
}

/// Free VRAM to leave per GPU when fitting a model (other apps, the desktop, compute buffers).
const FIT_MARGIN: usize = 1024 * 1024 * 1024;

/// Loads the weights. Returns the model and the number of layers on the GPU (-1 = all).
fn load_model(
    backend: &LlamaBackend,
    path: &Path,
    opts: &LoadOptions,
    has_gpu: bool,
    mut progress: Progress,
) -> Result<(LlamaModel, i32), String> {
    check_gguf(path)?;
    let mut params = LlamaModelParams::default().with_use_mmap(true).with_progress_callback({
        let mut last = -1i32;
        move |p| {
            let pct = (p * 100.0) as i32;
            if pct != last {
                last = pct;
                progress(p);
            }
            true
        }
    });
    let mut gpu_layers = opts.n_gpu_layers;
    if opts.n_gpu_layers >= 0 {
        params = params.with_n_gpu_layers(opts.n_gpu_layers as u32);
    } else if has_gpu {
        gpu_layers = fit_to_vram(&mut params, path, opts);
    }
    let model = LlamaModel::load_from_file(backend, path, &params).map_err(|e| {
        tracing::warn!("model load failed: {e}");
        let ollama = path.components().any(|c| c.as_os_str() == ".ollama");
        if ollama {
            "모델을 불러오지 못했습니다. Ollama가 받은 최신 모델(예: gemma4, qwen3.5)은 Ollama 전용 GGUF라 \
             llama.cpp에서 열리지 않습니다. 같은 모델의 Hugging Face GGUF를 받아 사용하세요."
                .to_string()
        } else {
            format!("모델을 불러오지 못했습니다 ({e}). 지원하지 않는 모델 구조이거나 메모리가 부족할 수 있습니다.")
        }
    })?;
    Ok((model, gpu_layers))
}

/// Lets llama.cpp choose how much of the model goes to the GPU so weights + KV cache fit in free
/// VRAM (e.g. a 14B model on an 8 GB card: part on GPU, rest on CPU, instead of failing or
/// spilling into slow shared memory). Returns the layers placed on the GPU, -1 = all.
/// On failure the defaults stay (all layers on the GPU).
fn fit_to_vram(params: &mut LlamaModelParams, path: &Path, opts: &LoadOptions) -> i32 {
    let Some(c_path) = path.to_str().and_then(|p| std::ffi::CString::new(p).ok()) else { return -1 };
    let mut cparams = context_params(opts, planned_ctx(opts, 0));
    // RUST_LLM_VRAM_MARGIN_MB: leave more VRAM free (or simulate a smaller card when testing).
    let margin = std::env::var("RUST_LLM_VRAM_MARGIN_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(FIT_MARGIN, |mb| mb * 1024 * 1024);
    let mut margins = vec![margin; llama_cpp_2::max_devices()];
    let started = Instant::now();
    let res = std::pin::Pin::new(&mut *params).fit_params(
        &c_path,
        &mut cparams,
        &mut margins,
        512,
        llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
    );
    let layers = params.n_gpu_layers();
    match res {
        Ok(_) => tracing::info!(layers, ms = started.elapsed().as_millis() as u64, "fitted to VRAM"),
        Err(e) => tracing::warn!("VRAM fit failed ({e}); offloading all layers"),
    }
    layers
}

/// Context length to use: the requested one (0 = 8192), capped by the model's training length
/// when it is known (`n_ctx_train` 0 = unknown, before loading).
fn planned_ctx(opts: &LoadOptions, n_ctx_train: u32) -> u32 {
    let mut n_ctx = if opts.n_ctx == 0 { 8192 } else { opts.n_ctx };
    if n_ctx_train > 0 {
        n_ctx = n_ctx.min(n_ctx_train);
    }
    n_ctx.max(512)
}

fn context_params(opts: &LoadOptions, n_ctx: u32) -> LlamaContextParams {
    let (auto_t, auto_tb) = default_threads();
    let threads = if opts.n_threads == 0 { auto_t } else { opts.n_threads as i32 };
    let threads_batch = if opts.n_threads == 0 { auto_tb } else { opts.n_threads as i32 };
    let mut cparams = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(N_BATCH.min(n_ctx))
        .with_n_ubatch(N_UBATCH.min(n_ctx))
        .with_n_threads(threads)
        .with_n_threads_batch(threads_batch)
        .with_offload_kqv(opts.n_gpu_layers != 0)
        .with_flash_attention_policy(if opts.flash_attn {
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_AUTO
        } else {
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED
        });
    if opts.kv_q8 {
        cparams = cparams.with_type_k(KvCacheType::Q8_0).with_type_v(KvCacheType::Q8_0);
    }
    cparams
}

/// Dry-run load: hyperparameters and tensor list are validated, nothing is allocated or read.
/// Catches GGUFs llama.cpp cannot open, e.g. Ollama's own variants of newer models.
fn probe_model(backend: &LlamaBackend, path: &Path) -> bool {
    if check_gguf(path).is_err() {
        return false;
    }
    let params = LlamaModelParams::default().with_n_gpu_layers(0).with_no_alloc(true);
    LlamaModel::load_from_file(backend, path, &params).is_ok()
}

fn check_gguf(path: &Path) -> Result<(), String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("파일을 열 수 없습니다: {} ({e})", path.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|_| "GGUF 파일이 아닙니다".to_string())?;
    if &magic != b"GGUF" {
        return Err("GGUF 형식의 모델 파일이 아닙니다".into());
    }
    Ok(())
}

enum Prompter {
    Jinja(Box<JinjaTemplate>),
    Builtin(LlamaChatTemplate),
    ChatMl,
}

impl Prompter {
    fn kind(&self) -> &'static str {
        match self {
            Prompter::Jinja(_) => "jinja",
            Prompter::Builtin(_) => "builtin",
            Prompter::ChatMl => "chatml",
        }
    }

    fn render(&self, model: &LlamaModel, messages: &[ChatMessage], think: bool) -> String {
        if let Prompter::Jinja(t) = self {
            match t.render(messages, think) {
                Ok(s) => return s,
                Err(e) => tracing::warn!("jinja chat template failed, falling back: {e:#}"),
            }
        }
        let builtin = match self {
            Prompter::Builtin(t) => Some(t.clone()),
            _ => model.chat_template(None).ok(),
        };
        if let Some(tmpl) = builtin {
            let chat: Result<Vec<_>, _> =
                messages.iter().map(|m| LlamaChatMessage::new(m.role.clone(), m.content.clone())).collect();
            if let Ok(chat) = chat
                && let Ok(s) = model.apply_chat_template(&tmpl, &chat, true)
            {
                return s;
            }
        }
        chatml(messages)
    }
}

fn token_text(model: &LlamaModel, tok: LlamaToken) -> String {
    if tok.0 < 0 {
        return String::new();
    }
    String::from_utf8_lossy(&model.vocab().token_to_piece(tok, true, None)).into_owned()
}

fn make_prompter(model: &LlamaModel) -> Prompter {
    let bos = token_text(model, model.vocab().bos());
    let eos = token_text(model, model.vocab().eos());
    if let Ok(src) = model.meta_val_str("tokenizer.chat_template") {
        match JinjaTemplate::new(&src, bos, eos) {
            Ok(t) => {
                let t = Box::new(t);
                // Probe once so a template minijinja cannot run is detected at load time.
                if t.render(&[ChatMessage::new("user", "hi")], false).is_ok() {
                    return Prompter::Jinja(t);
                }
                tracing::warn!("jinja template does not render; using llama.cpp built-in");
            }
            Err(e) => tracing::warn!("jinja template does not parse: {e:#}"),
        }
    }
    match model.chat_template(None) {
        Ok(t) => {
            let probe = LlamaChatMessage::new("user".into(), "hi".into()).unwrap();
            if model.apply_chat_template(&t, &[probe], true).is_ok() {
                return Prompter::Builtin(t);
            }
            Prompter::ChatMl
        }
        Err(_) => Prompter::ChatMl,
    }
}

/// One tiny decode right after loading: compiles the GPU kernels and pages in the weights so the
/// first real answer does not pay for it.
fn warmup(model: &LlamaModel, ctx: &mut LlamaContext<'_>) {
    let vocab = model.vocab();
    let tok = if vocab.bos().0 >= 0 { vocab.bos() } else { LlamaToken(0) };
    let mut batch = LlamaBatch::new(1, 1);
    if batch.add(tok, 0, &[0], true).is_ok() {
        let _ = ctx.decode(&mut batch);
    }
    ctx.clear_kv_cache();
}

fn default_threads() -> (i32, i32) {
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) as i32;
    ((n / 2).max(1), n)
}

#[allow(clippy::too_many_arguments)]
fn run_loaded(
    backend: &LlamaBackend,
    model: LlamaModel,
    gpu_layers: i32,
    path: PathBuf,
    opts: LoadOptions,
    started: Instant,
    reply: oneshot::Sender<Result<ModelInfo, String>>,
    rx: &Receiver<Cmd>,
    shared: &Arc<Mutex<Shared>>,
) -> Option<Cmd> {
    let n_ctx_train = model.n_ctx_train();
    let cparams = context_params(&opts, planned_ctx(&opts, n_ctx_train));
    let mut ctx = match model.new_context(backend, cparams) {
        Ok(c) => c,
        Err(e) => {
            let _ = reply.send(Err(format!(
                "컨텍스트를 만들지 못했습니다 ({e}). 컨텍스트 길이를 줄여 보세요."
            )));
            return None;
        }
    };
    warmup(&model, &mut ctx);
    let prompter = make_prompter(&model);
    let name = model
        .meta_val_str("general.name")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    let info = ModelInfo {
        name,
        arch: model.meta_val_str("general.architecture").unwrap_or_default(),
        n_params: model.n_params(),
        size: std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
        n_ctx: ctx.n_ctx(),
        n_ctx_train,
        n_gpu_layers: gpu_layers,
        n_layer: model.n_layer(),
        template: prompter.kind(),
        load_ms: started.elapsed().as_millis() as u64,
        path,
    };
    tracing::info!(name = %info.name, n_ctx = info.n_ctx, template = info.template, ms = info.load_ms, "model loaded");
    shared.lock().unwrap().model = Some(info.clone());
    let _ = reply.send(Ok(info));

    // Tokens whose keys/values are in the KV cache (sequence 0), in order.
    let mut cache: Vec<LlamaToken> = Vec::new();
    let mut batch = LlamaBatch::new(N_BATCH as usize, 1);

    let next = loop {
        let Ok(cmd) = rx.recv() else { break None };
        match cmd {
            Cmd::Generate { messages, opts, cancel, mut sink } => {
                shared.lock().unwrap().busy = true;
                let mut emit = |text: &str, thinking: bool| {
                    if !text.is_empty() {
                        sink(GenEvent::Text { text: text.to_string(), thinking });
                    }
                };
                let res = generate(&model, &mut ctx, &mut batch, &prompter, &mut cache, &messages, &opts, &cancel, &mut emit);
                shared.lock().unwrap().busy = false;
                sink(GenEvent::Done(res));
            }
            Cmd::Unload { reply } => {
                let _ = reply.send(());
                break None;
            }
            Cmd::Probe { path, reply } => {
                let _ = reply.send(Some(probe_model(backend, &path)));
            }
            other @ (Cmd::Load { .. } | Cmd::Shutdown { .. }) => break Some(other),
        }
    };
    shared.lock().unwrap().model = None;
    drop(ctx);
    drop(model);
    tracing::info!("model unloaded");
    next
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    batch: &mut LlamaBatch,
    prompter: &Prompter,
    cache: &mut Vec<LlamaToken>,
    messages: &[ChatMessage],
    opts: &GenOptions,
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(&str, bool),
) -> Result<GenStats, String> {
    let vocab = model.vocab();
    let n_ctx = ctx.n_ctx() as usize;
    let reserve = if opts.max_tokens > 0 { (opts.max_tokens as usize).min(n_ctx / 2) } else { (n_ctx / 4).min(2048) };

    // Render and tokenize; drop the oldest turns (never the system prompt or the last message)
    // until the prompt leaves room for the answer.
    let mut msgs: Vec<ChatMessage> = messages.to_vec();
    let mut dropped = 0;
    let (prompt, tokens) = loop {
        let prompt = prompter.render(model, &msgs, opts.think);
        let bos = token_text(model, vocab.bos());
        let add_special = bos.is_empty() || !prompt.starts_with(&bos);
        let tokens = vocab.tokenize(prompt.as_bytes(), add_special, true);
        if tokens.len() + reserve <= n_ctx {
            break (prompt, tokens);
        }
        let first = usize::from(msgs.first().is_some_and(|m| m.role == "system"));
        if msgs.len() > first + 1 {
            msgs.remove(first);
            dropped += 1;
        } else if tokens.len() < n_ctx {
            break (prompt, tokens);
        } else {
            return Err(format!(
                "입력이 너무 깁니다: {}토큰 (컨텍스트 {}토큰). 컨텍스트 길이를 늘려 주세요.",
                tokens.len(),
                n_ctx
            ));
        }
    };
    if tokens.is_empty() {
        return Err("빈 프롬프트입니다".into());
    }

    // Re-use the longest common prefix with what is already in the KV cache.
    let mut n_keep = cache.iter().zip(&tokens).take_while(|(a, b)| a == b).count();
    if n_keep == tokens.len() {
        n_keep -= 1; // the last prompt token must be evaluated again to get logits
    }
    if n_keep < cache.len() {
        let ok = ctx.clear_kv_cache_seq(Some(0), Some(n_keep as u32), None).unwrap_or(false);
        if !ok {
            // Recurrent / hybrid models cannot drop a suffix: start over.
            ctx.clear_kv_cache();
            n_keep = 0;
        }
    }
    cache.truncate(n_keep);

    let mut stats = GenStats { prompt_tokens: tokens.len(), cached_tokens: n_keep, dropped_messages: dropped, ..Default::default() };
    let t0 = Instant::now();
    let n_batch = ctx.n_batch() as usize;
    let mut last_idx = 0;
    for (ci, chunk) in tokens[n_keep..].chunks(n_batch).enumerate() {
        if cancel.load(Ordering::Relaxed) {
            stats.finish = "cancelled";
            return Ok(stats);
        }
        batch.clear();
        let base = n_keep + ci * n_batch;
        for (i, &t) in chunk.iter().enumerate() {
            let pos = base + i;
            batch.add(t, pos as i32, &[0], pos == tokens.len() - 1).map_err(|e| e.to_string())?;
        }
        if let Err(e) = ctx.decode(batch) {
            ctx.clear_kv_cache();
            cache.clear();
            return Err(format!("프롬프트 처리 실패: {e}"));
        }
        cache.extend_from_slice(chunk);
        last_idx = batch.n_tokens() - 1;
    }
    stats.prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let seed = opts.seed.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(1234)
    });
    let mut sampler = build_sampler(model, opts, seed);

    let mut out = OutputFilter::new(&opts.stop, prompt_opens_thinking(&prompt));
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut piece = Vec::with_capacity(32);
    let mut text = String::with_capacity(64);
    let t1 = Instant::now();
    stats.finish = "length";
    loop {
        if cancel.load(Ordering::Relaxed) {
            stats.finish = "cancelled";
            break;
        }
        let tok = sampler.sample(ctx, last_idx);
        if vocab.is_eog(tok) {
            stats.finish = "stop";
            break;
        }
        stats.gen_tokens += 1;
        if !vocab.is_control(tok) {
            piece.clear();
            vocab.token_to_piece_into(tok, &mut piece, true, None);
            text.clear();
            text.reserve(decoder.max_utf8_buffer_length(piece.len()).unwrap_or(piece.len() * 3));
            let _ = decoder.decode_to_string(&piece, &mut text, false);
            if out.push(&text, emit) {
                stats.finish = "stop";
                break;
            }
        }
        if (opts.max_tokens > 0 && stats.gen_tokens >= opts.max_tokens as usize) || cache.len() + 1 >= n_ctx {
            break;
        }
        batch.clear();
        batch.add(tok, cache.len() as i32, &[0], true).map_err(|e| e.to_string())?;
        if let Err(e) = ctx.decode(batch) {
            ctx.clear_kv_cache();
            cache.clear();
            return Err(format!("생성 실패: {e}"));
        }
        cache.push(tok);
        last_idx = 0;
    }
    out.finish(emit);
    stats.gen_ms = t1.elapsed().as_secs_f64() * 1000.0;
    Ok(stats)
}

fn build_sampler(model: &LlamaModel, o: &GenOptions, seed: u32) -> LlamaSampler {
    // top-k runs first: every later stage (penalties in particular) then works on ~40 candidates
    // instead of the whole vocabulary (150k+ for recent models), ~10% faster generation.
    let mut chain = Vec::new();
    let greedy = o.temperature <= 0.0;
    if o.top_k > 0 || greedy {
        chain.push(LlamaSampler::top_k(if greedy { 1 } else { o.top_k }));
    }
    if o.repeat_penalty != 1.0 && o.repeat_last_n != 0 {
        chain.push(LlamaSampler::penalties(model.n_vocab(), o.repeat_last_n, o.repeat_penalty, 0.0, 0.0));
    }
    if greedy {
        chain.push(LlamaSampler::greedy());
    } else {
        if o.top_p > 0.0 && o.top_p < 1.0 {
            chain.push(LlamaSampler::top_p(o.top_p, 1));
        }
        if o.min_p > 0.0 {
            chain.push(LlamaSampler::min_p(o.min_p, 1));
        }
        chain.push(LlamaSampler::temp(o.temperature));
        chain.push(LlamaSampler::dist(seed));
    }
    LlamaSampler::chain_simple(chain)
}

/// Reasoning blocks as models write them: (open, close).
/// Qwen3 / DeepSeek-R1 style `<think>..</think>`, Gemma 4 `<|channel>thought ..<channel|>`.
const THINK_TAGS: [(&str, &str); 2] = [("<think>", "</think>"), ("<|channel>thought", "<channel|>")];

/// If the rendered prompt already opened a reasoning block (template forces thinking), the
/// output starts inside it.
fn prompt_opens_thinking(prompt: &str) -> Option<usize> {
    let p = prompt.trim_end();
    THINK_TAGS.iter().position(|(open, _)| p.ends_with(open))
}

/// Splits streamed text into answer / thinking parts and cuts it at stop strings, holding back
/// only the few characters that could still be the start of a tag or stop string.
struct OutputFilter {
    stops: Vec<String>,
    /// Index into THINK_TAGS of the open reasoning block.
    thinking: Option<usize>,
    buf: String,
}

impl OutputFilter {
    fn new(stops: &[String], thinking: Option<usize>) -> Self {
        Self { stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(), thinking, buf: String::new() }
    }

    /// Returns true when a stop string was hit (generation should end).
    fn push(&mut self, text: &str, emit: &mut dyn FnMut(&str, bool)) -> bool {
        self.buf.push_str(text);
        loop {
            let tags: Vec<(usize, &str)> = match self.thinking {
                Some(i) => vec![(i, THINK_TAGS[i].1)],
                None => THINK_TAGS.iter().enumerate().map(|(i, t)| (i, t.0)).collect(),
            };
            let th = self.thinking.is_some();
            let stop_at = self.stops.iter().filter_map(|s| self.buf.find(s.as_str())).min();
            let tag_at = tags.iter().filter_map(|&(i, t)| self.buf.find(t).map(|at| (at, i, t.len()))).min();
            match (stop_at, tag_at) {
                (Some(s), t) if t.is_none_or(|t| s <= t.0) => {
                    emit(&self.buf[..s], th);
                    self.buf.clear();
                    return true;
                }
                (_, Some((at, i, len))) => {
                    emit(&self.buf[..at], th);
                    self.buf.drain(..at + len);
                    self.thinking = if th { None } else { Some(i) };
                }
                _ => {
                    let mut pats: Vec<&str> = self.stops.iter().map(String::as_str).collect();
                    pats.extend(tags.iter().map(|t| t.1));
                    let safe = safe_prefix_len(&self.buf, &pats);
                    if safe > 0 {
                        emit(&self.buf[..safe], th);
                        self.buf.drain(..safe);
                    }
                    return false;
                }
            }
        }
    }

    fn finish(&mut self, emit: &mut dyn FnMut(&str, bool)) {
        emit(&self.buf, self.thinking.is_some());
        self.buf.clear();
    }
}

/// Length of the prefix of `buf` that cannot be part of any pattern: everything except the
/// longest suffix that is a proper prefix of one of the patterns.
fn safe_prefix_len(buf: &str, pats: &[&str]) -> usize {
    for (i, _) in buf.char_indices() {
        let tail = &buf[i..];
        if pats.iter().any(|p| p.len() > tail.len() && p.starts_with(tail)) {
            return i;
        }
    }
    buf.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], thinking: Option<usize>, chunks: &[&str]) -> (Vec<(String, bool)>, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut f = OutputFilter::new(&stops, thinking);
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut emit = |t: &str, th: bool| {
            if t.is_empty() {
                return;
            }
            match out.last_mut() {
                Some((s, k)) if *k == th => s.push_str(t),
                _ => out.push((t.to_string(), th)),
            }
        };
        let mut stopped = false;
        for c in chunks {
            if f.push(c, &mut emit) {
                stopped = true;
                break;
            }
        }
        f.finish(&mut emit);
        (out, stopped)
    }

    #[test]
    fn splits_think_tags_across_chunks() {
        let (out, stopped) = run(&[], None, &["<th", "ink>plan", "ning</", "think>\n\n답", "변"]);
        assert!(!stopped);
        assert_eq!(out, vec![("planning".into(), true), ("\n\n답변".into(), false)]);
    }

    #[test]
    fn starts_in_thinking_mode() {
        let (out, _) = run(&[], Some(0), &["a", "</think>b"]);
        assert_eq!(out, vec![("a".into(), true), ("b".into(), false)]);
    }

    #[test]
    fn stop_string_cuts_output() {
        let (out, stopped) = run(&["User:"], None, &["hello Us", "er: more"]);
        assert!(stopped);
        assert_eq!(out, vec![("hello ".into(), false)]);
    }

    #[test]
    fn gemma_channel_thinking() {
        let (out, _) = run(&[], None, &["<|chan", "nel>thought\n계획", "<chann", "el|>답"]);
        assert_eq!(out, vec![("\n계획".into(), true), ("답".into(), false)]);
        assert_eq!(prompt_opens_thinking("...<think>\n"), Some(0));
        assert_eq!(prompt_opens_thinking("<|im_start|>assistant\n"), None);
    }

    #[test]
    fn safe_prefix_handles_multibyte() {
        assert_eq!(safe_prefix_len("한글<", &["<think>"]), "한글".len());
        assert_eq!(safe_prefix_len("한글", &["<think>"]), "한글".len());
    }
}
