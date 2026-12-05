//! Local HTTP API on 127.0.0.1, compatible with the common parts of the Ollama and OpenAI APIs,
//! so existing clients (Open WebUI, Continue, LangChain, `curl` scripts, ...) can use the model
//! loaded in the app.
//!
//! Ollama:  GET /api/tags, GET /api/ps, GET /api/version, POST /api/chat, POST /api/generate
//! OpenAI:  GET /v1/models, POST /v1/chat/completions (stream or not)
//!
//! A request naming a different model switches the loaded model, like Ollama does.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::engine::{GenEvent, GenOptions, GenStats, ModelInfo};
use crate::state::{ApiHandle, AppState};
use crate::template::ChatMessage;

type S = Arc<AppState>;

pub async fn start(state: S, port: u16) -> Result<ApiHandle, String> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|e| format!("API 포트 {port}를 열 수 없습니다: {e}"))?;
    let app = Router::new()
        .route("/", get(|| async { "RustLLM is running" }))
        .route("/api/version", get(|| async { Json(json!({ "version": env!("CARGO_PKG_VERSION") })) }))
        .route("/api/tags", get(tags))
        .route("/api/ps", get(ps))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat))
        .with_state(state);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let server = axum::serve(listener, app).with_graceful_shutdown(async {
            let _ = rx.await;
        });
        if let Err(e) = server.await {
            tracing::warn!("api server stopped: {e}");
        }
    });
    tracing::info!(port, "api server listening on 127.0.0.1");
    Ok(ApiHandle { port, shutdown: tx })
}

/// JSON body regardless of Content-Type (Ollama accepts `curl -d '{...}'`, which sends a form type).
struct AnyJson<T>(T);

impl<T: serde::de::DeserializeOwned, St: Send + Sync> axum::extract::FromRequest<St> for AnyJson<T> {
    type Rejection = Response;
    async fn from_request(req: axum::extract::Request, state: &St) -> Result<Self, Self::Rejection> {
        let bytes = Bytes::from_request(req, state).await.map_err(IntoResponse::into_response)?;
        serde_json::from_slice(&bytes)
            .map(AnyJson)
            .map_err(|e| err(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")))
    }
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn rfc3339_now() -> String {
    // Clients only display it; second precision UTC is enough.
    let s = now_secs() as i64;
    let (days, rem) = (s.div_euclid(86_400), s.rem_euclid(86_400));
    let (y, m, d) = crate::template::civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

async fn tags(State(st): State<S>) -> Json<Value> {
    let models: Vec<Value> = st
        .scan_models()
        .into_iter()
        .map(|m| {
            json!({
                "name": m.name, "model": m.name, "size": m.size,
                "modified_at": rfc3339_now(), "digest": "",
                "details": { "format": "gguf", "family": "", "parameter_size": "", "quantization_level": "" }
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

fn model_name(st: &AppState, info: &ModelInfo) -> String {
    st.scan_models().into_iter().find(|m| m.path == info.path).map(|m| m.name).unwrap_or_else(|| info.name.clone())
}

async fn ps(State(st): State<S>) -> Json<Value> {
    let list: Vec<Value> = st
        .engine
        .current()
        .map(|i| json!({ "name": model_name(&st, &i), "model": model_name(&st, &i), "size": i.size, "size_vram": i.size, "context_length": i.n_ctx }))
        .into_iter()
        .collect();
    Json(json!({ "models": list }))
}

async fn openai_models(State(st): State<S>) -> Json<Value> {
    let data: Vec<Value> = st
        .scan_models()
        .into_iter()
        .map(|m| json!({ "id": m.name, "object": "model", "created": 0, "owned_by": m.source }))
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

/// The requested model, loading it first if needed. Unknown or empty names fall back to the
/// model that is already loaded.
async fn select_model(st: &S, name: Option<&str>) -> Result<ModelInfo, Response> {
    let name = name.unwrap_or("").trim();
    if let Some(cur) = st.engine.current()
        && (name.is_empty() || model_name(st, &cur) == name || cur.name == name)
    {
        return Ok(cur);
    }
    match st.resolve_model(name) {
        Some(path) => st.ensure_loaded(path).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e)),
        None => match st.engine.current() {
            Some(cur) => Ok(cur),
            None => Err(err(StatusCode::NOT_FOUND, format!("model '{name}' not found"))),
        },
    }
}

/// Text of a message `content`, which OpenAI clients may send as an array of parts.
fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[derive(Deserialize)]
struct InMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

fn to_messages(msgs: Vec<InMessage>) -> Vec<ChatMessage> {
    msgs.into_iter().map(|m| ChatMessage::new(m.role, content_text(&m.content))).collect()
}

fn stop_list(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

fn apply_ollama_options(o: &mut GenOptions, opts: &Option<Value>) {
    let Some(v) = opts else { return };
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    if let Some(x) = f("temperature") {
        o.temperature = x as f32;
    }
    if let Some(x) = f("top_p") {
        o.top_p = x as f32;
    }
    if let Some(x) = f("top_k") {
        o.top_k = x as i32;
    }
    if let Some(x) = f("min_p") {
        o.min_p = x as f32;
    }
    if let Some(x) = f("repeat_penalty") {
        o.repeat_penalty = x as f32;
    }
    if let Some(x) = f("repeat_last_n") {
        o.repeat_last_n = x as i32;
    }
    if let Some(x) = f("num_predict") {
        o.max_tokens = if x < 0.0 { 0 } else { x as u32 };
    }
    if let Some(x) = f("seed") {
        o.seed = Some(x as u32);
    }
    let stops = stop_list(&v.get("stop").cloned());
    if !stops.is_empty() {
        o.stop = stops;
    }
}

/// Starts a generation whose events arrive on a tokio channel. Dropping the receiver (client
/// went away) stops the generation.
fn spawn_gen(st: &S, messages: Vec<ChatMessage>, opts: GenOptions) -> mpsc::UnboundedReceiver<GenEvent> {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    st.engine.generate_with(
        st.with_system_prompt(messages),
        opts,
        cancel,
        Box::new(move |ev| {
            if tx.send(ev).is_err() {
                c2.store(true, Ordering::Relaxed);
            }
        }),
    );
    rx
}

fn ndjson(stream: impl tokio_stream::Stream<Item = Value> + Send + 'static) -> Response {
    let body = Body::from_stream(stream.map(|v| Ok::<_, Infallible>(Bytes::from(format!("{v}\n")))));
    let mut r = Response::new(body);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"));
    r
}

/// Each stream item is one or more events; every event becomes a `data:` frame.
fn sse(stream: impl tokio_stream::Stream<Item = Vec<String>> + Send + 'static) -> Response {
    let body = Body::from_stream(stream.map(|events| {
        let mut out = String::new();
        for e in events {
            out.push_str("data: ");
            out.push_str(&e);
            out.push_str("\n\n");
        }
        Ok::<_, Infallible>(Bytes::from(out))
    }));
    let mut r = Response::new(body);
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    r
}

fn ollama_done(model: &str, s: &GenStats, started: Instant, key: &str) -> Value {
    let mut v = json!({
        "model": model, "created_at": rfc3339_now(), "done": true,
        "done_reason": if s.finish == "length" { "length" } else { "stop" },
        "total_duration": started.elapsed().as_nanos() as u64,
        "load_duration": 0,
        "prompt_eval_count": s.prompt_tokens,
        "prompt_eval_duration": (s.prompt_ms * 1e6) as u64,
        "eval_count": s.gen_tokens,
        "eval_duration": (s.gen_ms * 1e6) as u64,
    });
    if key == "message" {
        v["message"] = json!({ "role": "assistant", "content": "" });
    } else {
        v["response"] = json!("");
    }
    v
}

#[derive(Deserialize)]
struct OllamaChatReq {
    model: Option<String>,
    #[serde(default)]
    messages: Vec<InMessage>,
    stream: Option<bool>,
    options: Option<Value>,
    think: Option<bool>,
}

async fn ollama_chat(State(st): State<S>, AnyJson(req): AnyJson<OllamaChatReq>) -> Response {
    let info = match select_model(&st, req.model.as_deref()).await {
        Ok(i) => i,
        Err(r) => return r,
    };
    let mut opts = st.gen_defaults();
    apply_ollama_options(&mut opts, &req.options);
    if let Some(t) = req.think {
        opts.think = t;
    }
    let messages = to_messages(req.messages);
    ollama_respond(st.clone(), info, messages, opts, req.stream.unwrap_or(true), req.think == Some(true), "message").await
}

#[derive(Deserialize)]
struct OllamaGenerateReq {
    model: Option<String>,
    #[serde(default)]
    prompt: String,
    system: Option<String>,
    stream: Option<bool>,
    options: Option<Value>,
    think: Option<bool>,
}

async fn ollama_generate(State(st): State<S>, AnyJson(req): AnyJson<OllamaGenerateReq>) -> Response {
    let info = match select_model(&st, req.model.as_deref()).await {
        Ok(i) => i,
        Err(r) => return r,
    };
    // Empty prompt = "load the model" in Ollama.
    if req.prompt.is_empty() {
        let name = model_name(&st, &info);
        return Json(json!({ "model": name, "created_at": rfc3339_now(), "response": "", "done": true, "done_reason": "load" }))
            .into_response();
    }
    let mut opts = st.gen_defaults();
    apply_ollama_options(&mut opts, &req.options);
    if let Some(t) = req.think {
        opts.think = t;
    }
    let mut messages = Vec::new();
    if let Some(s) = req.system.filter(|s| !s.is_empty()) {
        messages.push(ChatMessage::new("system", s));
    }
    messages.push(ChatMessage::new("user", req.prompt));
    ollama_respond(st.clone(), info, messages, opts, req.stream.unwrap_or(true), req.think == Some(true), "response").await
}

/// `key` is "message" for /api/chat and "response" for /api/generate. Thinking text is returned
/// separately only when the client asked for it (`think: true`), otherwise dropped, as Ollama does.
async fn ollama_respond(
    st: S,
    info: ModelInfo,
    messages: Vec<ChatMessage>,
    opts: GenOptions,
    stream: bool,
    want_thinking: bool,
    key: &'static str,
) -> Response {
    let model = model_name(&st, &info);
    let started = Instant::now();
    let rx = spawn_gen(&st, messages, opts);
    let chunk = move |model: &str, text: &str, thinking: bool| -> Value {
        if key == "message" {
            let msg = if thinking {
                json!({ "role": "assistant", "content": "", "thinking": text })
            } else {
                json!({ "role": "assistant", "content": text })
            };
            json!({ "model": model, "created_at": rfc3339_now(), "message": msg, "done": false })
        } else if thinking {
            json!({ "model": model, "created_at": rfc3339_now(), "response": "", "thinking": text, "done": false })
        } else {
            json!({ "model": model, "created_at": rfc3339_now(), "response": text, "done": false })
        }
    };
    if stream {
        let s = UnboundedReceiverStream::new(rx).filter_map(move |ev| match ev {
            GenEvent::Text { text, thinking } => (!thinking || want_thinking).then(|| chunk(&model, &text, thinking)),
            GenEvent::Done(Ok(s)) => Some(ollama_done(&model, &s, started, key)),
            GenEvent::Done(Err(e)) => Some(json!({ "error": e })),
        });
        return ndjson(s);
    }
    let (text, thinking, res) = collect(rx).await;
    match res {
        Ok(s) => {
            let mut v = ollama_done(&model, &s, started, key);
            if key == "message" {
                v["message"]["content"] = json!(text);
                if want_thinking && !thinking.is_empty() {
                    v["message"]["thinking"] = json!(thinking);
                }
            } else {
                v["response"] = json!(text);
                if want_thinking && !thinking.is_empty() {
                    v["thinking"] = json!(thinking);
                }
            }
            Json(v).into_response()
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn collect(mut rx: mpsc::UnboundedReceiver<GenEvent>) -> (String, String, Result<GenStats, String>) {
    let (mut text, mut thinking) = (String::new(), String::new());
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Text { text: t, thinking: true } => thinking.push_str(&t),
            GenEvent::Text { text: t, .. } => text.push_str(&t),
            GenEvent::Done(r) => return (text, thinking, r),
        }
    }
    (text, thinking, Err("생성이 중단되었습니다".into()))
}

#[derive(Deserialize)]
struct OpenAiReq {
    model: Option<String>,
    #[serde(default)]
    messages: Vec<InMessage>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    stop: Option<Value>,
    seed: Option<u32>,
    // Non-standard but widely used (llama-server, vLLM).
    top_k: Option<i32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
}

async fn openai_chat(State(st): State<S>, AnyJson(req): AnyJson<OpenAiReq>) -> Response {
    let info = match select_model(&st, req.model.as_deref()).await {
        Ok(i) => i,
        Err(r) => return r,
    };
    let mut o = st.gen_defaults();
    if let Some(x) = req.temperature {
        o.temperature = x;
    }
    if let Some(x) = req.top_p {
        o.top_p = x;
    }
    if let Some(x) = req.top_k {
        o.top_k = x;
    }
    if let Some(x) = req.min_p {
        o.min_p = x;
    }
    if let Some(x) = req.repeat_penalty {
        o.repeat_penalty = x;
    }
    if let Some(x) = req.max_completion_tokens.or(req.max_tokens) {
        o.max_tokens = x;
    }
    if let Some(x) = req.seed {
        o.seed = Some(x);
    }
    let stops = stop_list(&req.stop);
    if !stops.is_empty() {
        o.stop = stops;
    }
    let model = model_name(&st, &info);
    let id = format!("chatcmpl-{}", st.new_id());
    let created = now_secs();
    let rx = spawn_gen(&st, to_messages(req.messages), o);
    let finish_reason = |s: &GenStats| if s.finish == "length" { "length" } else { "stop" };

    if req.stream.unwrap_or(false) {
        let first = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": null }]
        })
        .to_string();
        let (id2, model2) = (id.clone(), model.clone());
        let body = UnboundedReceiverStream::new(rx).map(move |ev| {
            let base = |delta: Value, finish: Value| {
                json!({
                    "id": id2, "object": "chat.completion.chunk", "created": created, "model": model2,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
                })
                .to_string()
            };
            let items: Vec<String> = match ev {
                GenEvent::Text { text, thinking: false } => vec![base(json!({ "content": text }), Value::Null)],
                GenEvent::Text { text, thinking: true } => vec![base(json!({ "reasoning_content": text }), Value::Null)],
                GenEvent::Done(Ok(s)) => {
                    let mut last: Value = serde_json::from_str(&base(json!({}), json!(finish_reason(&s)))).unwrap_or_default();
                    last["usage"] = json!({
                        "prompt_tokens": s.prompt_tokens, "completion_tokens": s.gen_tokens,
                        "total_tokens": s.prompt_tokens + s.gen_tokens
                    });
                    vec![last.to_string(), "[DONE]".to_string()]
                }
                GenEvent::Done(Err(e)) => vec![json!({ "error": { "message": e } }).to_string(), "[DONE]".to_string()],
            };
            items
        });
        return sse(tokio_stream::once(vec![first]).chain(body));
    }

    let (text, thinking, res) = collect(rx).await;
    match res {
        Ok(s) => {
            let mut message = json!({ "role": "assistant", "content": text });
            if !thinking.is_empty() {
                message["reasoning_content"] = json!(thinking);
            }
            Json(json!({
                "id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": [{ "index": 0, "message": message, "finish_reason": finish_reason(&s) }],
                "usage": { "prompt_tokens": s.prompt_tokens, "completion_tokens": s.gen_tokens, "total_tokens": s.prompt_tokens + s.gen_tokens }
            }))
            .into_response()
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}
