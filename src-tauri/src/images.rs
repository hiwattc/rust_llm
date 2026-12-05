//! Image generation: model presets, the `rustllm-imagegen` sidecar process, and serving results.
//!
//! stable-diffusion.cpp ships its own ggml, which would clash with llama.cpp's ggml in one binary,
//! so it runs in a separate process (`imagegen/`, bundled next to the app). The process keeps the
//! image model loaded between requests; stopping a generation kills it (the next one reloads).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::http::{Request, Response, StatusCode, header};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

// ---------- presets ----------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// Single-file checkpoint.
    Model,
    Diffusion,
    Llm,
    Vae,
}

pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    pub files: &'static [(Role, &'static str)],
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: Option<&'static str>,
    pub flash_attn: bool,
    /// Whether a negative prompt has any effect (cfg > 1).
    pub negative: bool,
    pub size_gb: f32,
}

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "sd-turbo",
        name: "SD-Turbo",
        desc: "가장 가볍고 빠름 (512×512, 1~4단계). 영어 프롬프트, 품질은 기본 수준",
        files: &[(Role::Model, "https://huggingface.co/Green-Sky/SD-Turbo-GGUF/resolve/main/sd_turbo-f16-q8_0.gguf")],
        width: 512,
        height: 512,
        steps: 2,
        cfg: 1.0,
        sampler: Some("euler_a"),
        flash_attn: false,
        negative: false,
        size_gb: 2.0,
    },
    Preset {
        id: "z-image-turbo",
        name: "Z-Image-Turbo",
        desc: "고품질 사실적 이미지, 글자 표현 (8단계). 영어·중국어 프롬프트. 무거움: Apple M4 768px 약 2분, RTX 3090급은 수 초~십수 초",
        files: &[
            (Role::Diffusion, "https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_K.gguf"),
            (
                Role::Llm,
                "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            ),
            (Role::Vae, "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors"),
        ],
        width: 768,
        height: 768,
        steps: 8,
        cfg: 1.0,
        sampler: None,
        flash_attn: true,
        negative: false,
        size_gb: 6.7,
    },
];

pub fn preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

pub fn file_name(url: &str) -> &str {
    url.rsplit('/').next().unwrap_or(url)
}

/// Folder for image model files (kept out of the chat model list, see `models::scan`).
pub fn image_models_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("image")
}

#[derive(Serialize)]
pub struct PresetInfo {
    id: &'static str,
    name: &'static str,
    desc: &'static str,
    /// Download size of the whole preset, GB.
    size_gb: f32,
    installed: bool,
    missing: Vec<String>,
    width: u32,
    height: u32,
    steps: u32,
    cfg: f32,
    negative: bool,
}

pub fn preset_infos(models_dir: &Path) -> Vec<PresetInfo> {
    let dir = image_models_dir(models_dir);
    PRESETS
        .iter()
        .map(|p| {
            let missing: Vec<String> =
                p.files.iter().map(|(_, u)| file_name(u).to_string()).filter(|f| !dir.join(f).is_file()).collect();
            PresetInfo {
                id: p.id,
                name: p.name,
                desc: p.desc,
                size_gb: p.size_gb,
                installed: missing.is_empty(),
                missing,
                width: p.width,
                height: p.height,
                steps: p.steps,
                cfg: p.cfg,
                negative: p.negative,
            }
        })
        .collect()
}

// ---------- what to load and run ----------

/// The `load` request for the sidecar. `key` identifies it, so the same model is not reloaded.
pub struct LoadSpec {
    pub key: String,
    pub json: serde_json::Value,
    pub defaults: GenDefaults,
}

#[derive(Clone)]
pub struct GenDefaults {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: Option<String>,
}

/// `model` setting: a preset id, or a path to a single-file checkpoint (SD1.x/2.x/SDXL).
pub fn load_spec(model: &str, models_dir: &Path) -> Result<LoadSpec, String> {
    if let Some(p) = preset(model) {
        let dir = image_models_dir(models_dir);
        let mut json = serde_json::json!({"cmd": "load", "flash_attn": p.flash_attn});
        for (role, url) in p.files {
            let path = dir.join(file_name(url));
            if !path.is_file() {
                return Err(format!("{} 모델 파일이 없습니다. 모델 창에서 먼저 받으세요.", p.name));
            }
            let k = match role {
                Role::Model => "model",
                Role::Diffusion => "diffusion",
                Role::Llm => "llm",
                Role::Vae => "vae",
            };
            json[k] = path.to_string_lossy().into();
        }
        return Ok(LoadSpec {
            key: p.id.to_string(),
            json,
            defaults: GenDefaults {
                width: p.width,
                height: p.height,
                steps: p.steps,
                cfg: p.cfg,
                sampler: p.sampler.map(str::to_string),
            },
        });
    }
    let path = PathBuf::from(model);
    if !path.is_file() {
        return Err("이미지 모델 파일을 찾을 수 없습니다. 모델 창에서 다시 고르세요.".into());
    }
    // Guess the family from the file name for sensible defaults.
    let lower = model.to_ascii_lowercase();
    let xl = lower.contains("xl");
    let turbo = lower.contains("turbo") || lower.contains("lightning") || lower.contains("lcm");
    let size = if xl { 1024 } else { 512 };
    Ok(LoadSpec {
        key: model.to_string(),
        json: serde_json::json!({"cmd": "load", "model": model}),
        defaults: GenDefaults {
            width: size,
            height: size,
            steps: if turbo { 4 } else { 20 },
            cfg: if turbo { 1.0 } else { 7.0 },
            sampler: turbo.then(|| "euler_a".to_string()),
        },
    })
}

/// Display name for the `model` setting.
pub fn model_name(model: &str) -> String {
    preset(model).map(|p| p.name.to_string()).unwrap_or_else(|| {
        Path::new(model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| model.to_string())
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative: String,
    /// 0 = model default.
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub steps: u32,
    #[serde(default)]
    pub cfg: f32,
    /// Negative = random.
    #[serde(default = "random_seed")]
    pub seed: i64,
}

fn random_seed() -> i64 {
    -1
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ImageEvent {
    /// Starting the sidecar / loading the image model (first use, or after a model change).
    Loading,
    Progress { step: u32, steps: u32 },
    Done { image: ImageMeta },
    Error { message: String },
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageMeta {
    /// File name in the images folder (served at `rimg://localhost/<file>`).
    pub file: String,
    pub prompt: String,
    pub negative: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub seed: i64,
    pub ms: u64,
}

// ---------- sidecar ----------

struct Proc {
    child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    loaded: Option<String>,
    /// Last lines of stderr, to explain a crash.
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

pub struct ImageGen {
    proc: tokio::sync::Mutex<Option<Proc>>,
    /// Kept outside the async lock so app exit can kill the process without waiting.
    pid: Mutex<Option<u32>>,
}

enum Msg {
    Ready,
    Loaded,
    Progress(u32, u32),
    Done { seed: i64, ms: u64 },
    Error(String),
}

fn parse(line: &str) -> Option<Msg> {
    let v: serde_json::Value = serde_json::from_str(line.strip_prefix("@@ ")?).ok()?;
    Some(match v["type"].as_str()? {
        "ready" => Msg::Ready,
        "loaded" => Msg::Loaded,
        "progress" => Msg::Progress(v["step"].as_u64()? as u32, v["steps"].as_u64()? as u32),
        "done" => Msg::Done { seed: v["seed"].as_i64().unwrap_or(-1), ms: v["ms"].as_u64().unwrap_or(0) },
        "error" => Msg::Error(v["message"].as_str().unwrap_or("알 수 없는 오류").to_string()),
        _ => return None,
    })
}

/// The sidecar executable: next to the app (bundled), or the dev build in `imagegen/target`.
pub fn sidecar_path() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "rustllm-imagegen.exe" } else { "rustllm-imagegen" };
    if let Some(p) = std::env::var_os("RUSTLLM_IMAGEGEN") {
        return Some(PathBuf::from(p));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let p = dir.join(exe_name);
        if p.is_file() {
            return Some(p);
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("../imagegen/target/release").join(exe_name);
    dev.is_file().then_some(dev)
}

enum Wait {
    Msg(Msg),
    Cancelled,
    Exited,
}

impl Default for ImageGen {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageGen {
    pub fn new() -> Self {
        Self { proc: tokio::sync::Mutex::new(None), pid: Mutex::new(None) }
    }

    fn spawn() -> Result<Proc, String> {
        let exe = sidecar_path().ok_or("이미지 생성 엔진(rustllm-imagegen)을 찾을 수 없습니다. 앱을 다시 설치하세요.")?;
        let mut cmd = Command::new(&exe);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let mut child = cmd.spawn().map_err(|e| format!("이미지 생성 엔진을 실행하지 못했습니다: {e}"))?;
        let stdin = child.stdin.take().ok_or("stdin")?;
        let stdout = child.stdout.take().ok_or("stdout")?;
        let stderr = child.stderr.take().ok_or("stderr")?;
        let tail = Arc::new(Mutex::new(VecDeque::new()));
        let t2 = tail.clone();
        tauri::async_runtime::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                tracing::debug!(target: "imagegen", "{l}");
                let mut t = t2.lock().unwrap();
                t.push_back(l);
                if t.len() > 30 {
                    t.pop_front();
                }
            }
        });
        Ok(Proc { child, stdin, lines: BufReader::new(stdout).lines(), loaded: None, stderr_tail: tail })
    }

    async fn next(p: &mut Proc, cancel: &AtomicBool) -> Wait {
        let mut tick = tokio::time::interval(Duration::from_millis(100));
        loop {
            tokio::select! {
                line = p.lines.next_line() => match line {
                    Ok(Some(l)) => if let Some(m) = parse(&l) { return Wait::Msg(m) },
                    _ => return Wait::Exited,
                },
                _ = tick.tick() => if cancel.load(Ordering::Relaxed) { return Wait::Cancelled },
            }
        }
    }

    fn crash_message(p: &Proc) -> String {
        let tail = p.stderr_tail.lock().unwrap();
        let why = tail.iter().rev().find(|l| l.contains("error") || l.contains("ERROR")).cloned();
        tracing::warn!("imagegen exited: {:?}", tail);
        match why {
            Some(w) => format!("이미지 생성 엔진이 종료되었습니다 (메모리 부족일 수 있습니다): {w}"),
            None => "이미지 생성 엔진이 종료되었습니다 (메모리 부족일 수 있습니다)".into(),
        }
    }

    /// Generates one image into `out`. `on` gets Loading / Progress events.
    pub async fn generate(
        &self,
        spec: &LoadSpec,
        req: &GenRequest,
        out: &Path,
        cancel: &AtomicBool,
        mut on: impl FnMut(ImageEvent),
    ) -> Result<(i64, u64), String> {
        let mut guard = self.proc.lock().await;
        // A finished/crashed process is replaced.
        if let Some(p) = guard.as_mut()
            && p.child.try_wait().ok().flatten().is_some()
        {
            *guard = None;
        }
        if guard.as_ref().is_none_or(|p| p.loaded.as_deref() != Some(&spec.key)) {
            on(ImageEvent::Loading);
            if guard.is_none() {
                let mut p = Self::spawn()?;
                *self.pid.lock().unwrap() = p.child.id();
                match Self::next(&mut p, cancel).await {
                    Wait::Msg(Msg::Ready) => {}
                    Wait::Cancelled => return Err("취소했습니다".into()),
                    _ => return Err(Self::crash_message(&p)),
                }
                *guard = Some(p);
            }
            let p = guard.as_mut().unwrap();
            p.loaded = None;
            send(p, &spec.json).await?;
            loop {
                match Self::next(p, cancel).await {
                    Wait::Msg(Msg::Loaded) => {
                        p.loaded = Some(spec.key.clone());
                        break;
                    }
                    Wait::Msg(Msg::Error(e)) => return Err(e),
                    // Tensor loading also reports progress.
                    Wait::Msg(_) => {}
                    Wait::Cancelled => {
                        *guard = None; // kill_on_drop
                        return Err("취소했습니다".into());
                    }
                    Wait::Exited => {
                        let msg = Self::crash_message(p);
                        *guard = None;
                        return Err(msg);
                    }
                }
            }
        }
        let p = guard.as_mut().unwrap();
        let d = &spec.defaults;
        let pick = |v: u32, def: u32| if v == 0 { def } else { v };
        // Sizes must be multiples of 64 for the VAE / patching.
        let size = |v: u32| (v.clamp(128, 2048) / 64 * 64).max(128);
        let request = serde_json::json!({
            "cmd": "gen",
            "prompt": req.prompt,
            "negative": req.negative,
            "width": size(pick(req.width, d.width)),
            "height": size(pick(req.height, d.height)),
            "steps": pick(req.steps, d.steps).clamp(1, 100),
            "cfg": if req.cfg > 0.0 { req.cfg } else { d.cfg },
            "seed": req.seed,
            "sampler": d.sampler,
            "out": out.to_string_lossy(),
            "meta": format!("{}\nNegative prompt: {}\nSteps: {}, Model: {}", req.prompt, req.negative, pick(req.steps, d.steps), spec.key),
        });
        send(p, &request).await?;
        let sample_steps = request["steps"].as_u64().unwrap_or(0) as u32;
        loop {
            match Self::next(p, cancel).await {
                // Progress is also reported for tensor loading; only sampling steps go to the UI.
                Wait::Msg(Msg::Progress(step, steps)) if steps == sample_steps => on(ImageEvent::Progress { step, steps }),
                Wait::Msg(Msg::Done { seed, ms }) => return Ok((seed, ms)),
                Wait::Msg(Msg::Error(e)) => return Err(e),
                Wait::Msg(_) => {}
                Wait::Cancelled => {
                    *guard = None;
                    return Err("취소했습니다".into());
                }
                Wait::Exited => {
                    let msg = Self::crash_message(p);
                    *guard = None;
                    return Err(msg);
                }
            }
        }
    }

    /// Frees the image model's memory (kills the sidecar).
    pub async fn unload(&self) {
        *self.proc.lock().await = None;
        *self.pid.lock().unwrap() = None;
    }

    /// At app exit: kill without waiting for a running generation.
    pub fn kill_now(&self) {
        if let Some(pid) = self.pid.lock().unwrap().take() {
            kill_pid(pid);
        }
    }
}

async fn send(p: &mut Proc, v: &serde_json::Value) -> Result<(), String> {
    let line = format!("{v}\n");
    p.stdin.write_all(line.as_bytes()).await.map_err(|_| "이미지 생성 엔진과 연결이 끊겼습니다".to_string())?;
    p.stdin.flush().await.map_err(|_| "이미지 생성 엔진과 연결이 끊겼습니다".to_string())
}

pub fn kill_pid(pid: u32) {
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill").arg("-9").arg(pid.to_string()).status();
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .creation_flags(0x0800_0000)
            .status();
    }
}

// ---------- serving results ----------

/// Only plain file names from the images folder: no paths.
pub fn valid_image_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() < 128
        && name.ends_with(".png")
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !name.starts_with('.')
}

/// `rimg://localhost/<file>` (Windows: `http://rimg.localhost/<file>`).
pub fn respond(images_dir: &Path, req: &Request<Vec<u8>>) -> Response<Vec<u8>> {
    let name = req.uri().path().trim_start_matches('/');
    let data = valid_image_name(name).then(|| std::fs::read(images_dir.join(name)).ok()).flatten();
    match data {
        Some(bytes) => Response::builder()
            .header(header::CONTENT_TYPE, "image/png")
            .header(header::CACHE_CONTROL, "max-age=31536000, immutable")
            .body(bytes)
            .unwrap(),
        None => Response::builder().status(StatusCode::NOT_FOUND).body(Vec::new()).unwrap(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_names() {
        assert!(valid_image_name("1733390000000-42.png"));
        assert!(!valid_image_name("../x.png"));
        assert!(!valid_image_name("a/b.png"));
        assert!(!valid_image_name("x.jpg"));
        assert!(!valid_image_name(".png"));
    }

    #[test]
    fn protocol_lines() {
        assert!(matches!(parse("@@ {\"type\":\"progress\",\"step\":2,\"steps\":8}"), Some(Msg::Progress(2, 8))));
        assert!(matches!(parse("@@ {\"type\":\"done\",\"seed\":5,\"ms\":10}"), Some(Msg::Done { seed: 5, ms: 10 })));
        assert!(parse("ggml_metal_init: found device").is_none());
    }

    #[test]
    fn presets_have_unique_files() {
        for p in PRESETS {
            assert!(p.files.iter().all(|(_, u)| u.starts_with("https://huggingface.co/")));
        }
        assert!(load_spec("sd-turbo", Path::new("/nonexistent")).is_err());
    }
}
