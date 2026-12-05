//! Music generation (ACE-Step 1.5): model presets and the `rustllm-music` sidecar.
//!
//! The sidecar is acestep.cpp's `ace-server` (built from the `music/acestep.cpp` submodule): an
//! HTTP job server on 127.0.0.1. A song is two jobs: `/lm` writes lyrics, metadata and audio codes
//! from the description, `/synth` renders them to MP3. The server is started on first use and
//! kept running (it loads each model only while it is needed, so idle memory is small).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

const HF: &str = "https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/resolve/main/";

pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    /// Model file names as the server's registry knows them (with `.gguf`).
    pub lm: &'static str,
    pub dit: &'static str,
    /// All files (LM, text encoder, DiT, VAE); shared files are downloaded once.
    pub files: &'static [&'static str],
    pub size_gb: f32,
}

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "ace-step",
        name: "ACE-Step 1.5",
        desc: "가사·보컬이 있는 노래, 연주곡. 가사 작성 모델 1.7B (권장)",
        lm: "acestep-5Hz-lm-1.7B-Q8_0.gguf",
        dit: "acestep-v15-turbo-Q8_0.gguf",
        files: &[
            "acestep-5Hz-lm-1.7B-Q8_0.gguf",
            "Qwen3-Embedding-0.6B-Q8_0.gguf",
            "acestep-v15-turbo-Q8_0.gguf",
            "vae-BF16.gguf",
        ],
        size_gb: 5.7,
    },
    Preset {
        id: "ace-step-4b",
        name: "ACE-Step 1.5 (가사 4B)",
        desc: "가사·곡 구성을 더 잘 쓰는 4B 모델. 메모리 여유가 있을 때",
        lm: "acestep-5Hz-lm-4B-Q8_0.gguf",
        dit: "acestep-v15-turbo-Q8_0.gguf",
        files: &[
            "acestep-5Hz-lm-4B-Q8_0.gguf",
            "Qwen3-Embedding-0.6B-Q8_0.gguf",
            "acestep-v15-turbo-Q8_0.gguf",
            "vae-BF16.gguf",
        ],
        size_gb: 8.1,
    },
];

pub fn preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

pub fn file_url(file: &str) -> String {
    format!("{HF}{file}")
}

/// Folder for music model files (kept out of the chat model list, see `models::scan`).
pub fn music_models_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("music")
}

#[derive(Serialize)]
pub struct PresetInfo {
    id: &'static str,
    name: &'static str,
    desc: &'static str,
    size_gb: f32,
    installed: bool,
}

pub fn preset_infos(models_dir: &Path) -> Vec<PresetInfo> {
    let dir = music_models_dir(models_dir);
    PRESETS
        .iter()
        .map(|p| PresetInfo {
            id: p.id,
            name: p.name,
            desc: p.desc,
            size_gb: p.size_gb,
            installed: p.files.iter().all(|f| dir.join(f).is_file()),
        })
        .collect()
}

#[derive(Debug, Clone, Deserialize)]
pub struct SongRequest {
    /// Style / mood / instruments.
    pub caption: String,
    /// Empty: the model writes lyrics. "[Instrumental]": no vocals.
    #[serde(default)]
    pub lyrics: String,
    /// Seconds; 0 = the model decides.
    #[serde(default)]
    pub duration: f32,
    /// BCP-47 code ("ko", "en", ...); empty = detect.
    #[serde(default)]
    pub language: String,
    #[serde(default = "random_seed")]
    pub seed: i64,
}

fn random_seed() -> i64 {
    -1
}

#[derive(Debug, Clone, Serialize)]
pub struct SongMeta {
    /// File name in the music folder.
    pub file: String,
    /// The user's description and the model's enriched caption.
    pub prompt: String,
    pub caption: String,
    pub lyrics: String,
    pub model: String,
    pub duration: f64,
    pub bpm: i64,
    pub keyscale: String,
    pub language: String,
    pub seed: i64,
    pub ms: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum MusicEvent {
    /// Starting the music engine.
    Starting,
    /// Writing lyrics, structure and audio codes (language model).
    Composing,
    /// Rendering audio (diffusion + VAE).
    Rendering,
    Done { song: SongMeta },
    Error { message: String },
}

// ---------- sidecar ----------

struct Server {
    child: Child,
    port: u16,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

/// `synth` renders audio on the best device. `lm` is a second process only where the LM must run
/// elsewhere (see `LM_DEVICE`); otherwise one process serves both.
#[derive(Default)]
struct Servers {
    synth: Option<Server>,
    lm: Option<Server>,
}

/// acestep.cpp's language model produces garbage on Metal (checked on Apple M4: random tokens, no
/// audio codes; the same build is correct on CPU, and DiT/VAE on Metal match CPU). So on macOS the
/// LM runs in its own CPU process (about 35 tok/s for 1.7B), and rendering stays on the GPU.
const LM_DEVICE: Option<&str> = if cfg!(target_os = "macos") { Some("CPU") } else { None };

pub struct MusicGen {
    servers: tokio::sync::Mutex<Servers>,
    pids: Mutex<Vec<u32>>,
    http: reqwest::Client,
}

impl Default for MusicGen {
    fn default() -> Self {
        Self::new()
    }
}

/// The sidecar executable: next to the app (bundled), or the dev copy in src-tauri/binaries.
pub fn sidecar_path() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "rustllm-music.exe" } else { "rustllm-music" };
    if let Some(p) = std::env::var_os("RUSTLLM_MUSIC") {
        return Some(PathBuf::from(p));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let p = dir.join(exe_name);
        if p.is_file() {
            return Some(p);
        }
    }
    let triple = env!("TARGET_TRIPLE");
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("binaries").join(format!("rustllm-music-{triple}{ext}"));
    dev.is_file().then_some(dev)
}

fn free_port() -> Result<u16, String> {
    let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    Ok(l.local_addr().map_err(|e| e.to_string())?.port())
}

const CANCELLED: &str = "취소했습니다";

impl MusicGen {
    pub fn new() -> Self {
        Self {
            servers: tokio::sync::Mutex::new(Servers::default()),
            pids: Mutex::new(Vec::new()),
            http: reqwest::Client::builder().no_proxy().build().expect("http client"),
        }
    }

    async fn start(&self, models: &Path, device: Option<&str>, cancel: &AtomicBool) -> Result<Server, String> {
        let exe = sidecar_path().ok_or("음악 생성 엔진(rustllm-music)을 찾을 수 없습니다. 앱을 다시 설치하세요.")?;
        let port = free_port()?;
        let mut cmd = Command::new(&exe);
        cmd.arg("--models")
            .arg(models)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(device.map(|d| vec!["--device", d]).unwrap_or_default())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let mut child = cmd.spawn().map_err(|e| format!("음악 생성 엔진을 실행하지 못했습니다: {e}"))?;
        self.pids.lock().unwrap().extend(child.id());
        let tail = Arc::new(Mutex::new(VecDeque::new()));
        if let Some(stderr) = child.stderr.take() {
            let t2 = tail.clone();
            tauri::async_runtime::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(l)) = lines.next_line().await {
                    tracing::debug!(target: "music", "{l}");
                    let mut t = t2.lock().unwrap();
                    t.push_back(l);
                    if t.len() > 40 {
                        t.pop_front();
                    }
                }
            });
        }
        let mut server = Server { child, port, stderr_tail: tail };
        let t = Instant::now();
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            if server.child.try_wait().ok().flatten().is_some() {
                return Err(crash_message(&server, "음악 생성 엔진이 시작하자마자 종료되었습니다"));
            }
            if let Ok(r) = self.http.get(url(port, "/health")).send().await
                && r.status().is_success()
            {
                return Ok(server);
            }
            if t.elapsed() > Duration::from_secs(60) {
                server.child.start_kill().ok();
                return Err("음악 생성 엔진이 응답하지 않습니다".into());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// Composes and renders one song into `out` (MP3).
    pub async fn generate(
        &self,
        preset: &Preset,
        models_dir: &Path,
        req: &SongRequest,
        out: &Path,
        cancel: &AtomicBool,
        mut on: impl FnMut(MusicEvent),
    ) -> Result<Value, String> {
        let mut guard = self.servers.lock().await;
        let dir = music_models_dir(models_dir);
        let servers = &mut *guard;
        for slot in [&mut servers.synth, &mut servers.lm] {
            if slot.as_mut().is_some_and(|s| s.child.try_wait().ok().flatten().is_some()) {
                *slot = None;
            }
        }
        if guard.synth.is_none() || (LM_DEVICE.is_some() && guard.lm.is_none()) {
            on(MusicEvent::Starting);
        }
        if guard.synth.is_none() {
            guard.synth = Some(self.start(&dir, None, cancel).await?);
        }
        if LM_DEVICE.is_some() && guard.lm.is_none() {
            guard.lm = Some(self.start(&dir, LM_DEVICE, cancel).await?);
        }
        let synth = guard.synth.as_ref().unwrap();
        let lm = guard.lm.as_ref().unwrap_or(synth);
        let (server, port) = (lm, lm.port);

        on(MusicEvent::Composing);
        let mut lm_req = json!({
            "caption": req.caption,
            "lyrics": req.lyrics,
            "seed": req.seed,
            "lm_model": preset.lm,
            "synth_model": preset.dit,
        });
        if req.duration > 0.0 {
            lm_req["duration"] = json!(req.duration);
        }
        if !req.language.is_empty() {
            lm_req["vocal_language"] = json!(req.language);
        }
        let id = self.submit(port, "/lm", &lm_req).await?;
        self.wait(server, port, &id, cancel).await?;
        let composed: Value = self
            .http
            .get(url(port, &format!("/job?id={id}&result=1")))
            .send()
            .await
            .map_err(|e| format!("음악 생성 엔진 연결 오류: {e}"))?
            .json()
            .await
            .map_err(|e| format!("가사 생성 결과를 읽지 못했습니다: {e}"))?;
        let mut song = match composed {
            Value::Array(mut a) if !a.is_empty() => a.swap_remove(0),
            v @ Value::Object(_) => v,
            _ => return Err("가사 생성 결과가 비어 있습니다".into()),
        };

        on(MusicEvent::Rendering);
        let (server, port) = (synth, synth.port);
        song["synth_model"] = json!(preset.dit);
        song["output_format"] = json!("mp3");
        song["mp3_bitrate"] = json!(192);
        let id = self.submit(port, "/synth", &song).await?;
        self.wait(server, port, &id, cancel).await?;
        let resp = self
            .http
            .get(url(port, &format!("/job?id={id}&result=1")))
            .send()
            .await
            .map_err(|e| format!("음악 생성 엔진 연결 오류: {e}"))?;
        let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let body = resp.bytes().await.map_err(|e| format!("음악 파일을 받지 못했습니다: {e}"))?;
        let audio = first_audio_part(&ctype, &body).ok_or("음악 생성 결과에서 오디오를 찾지 못했습니다")?;
        let tmp = out.with_extension("mp3.part");
        tokio::fs::write(&tmp, audio).await.map_err(|e| format!("음악 파일을 쓸 수 없습니다: {e}"))?;
        tokio::fs::rename(&tmp, out).await.map_err(|e| format!("음악 파일을 쓸 수 없습니다: {e}"))?;
        // Codes are large and useless to the UI.
        if let Some(o) = song.as_object_mut() {
            o.remove("audio_codes");
        }
        Ok(song)
    }

    async fn submit(&self, port: u16, path: &str, body: &Value) -> Result<String, String> {
        let r = self
            .http
            .post(url(port, path))
            .json(body)
            .send()
            .await
            .map_err(|e| format!("음악 생성 엔진 연결 오류: {e}"))?;
        let status = r.status();
        let v: Value = r.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(format!("음악 생성 요청 실패: {}", v["error"].as_str().unwrap_or(status.as_str())));
        }
        v["id"].as_str().map(str::to_string).or_else(|| v["id"].as_u64().map(|n| n.to_string())).ok_or("작업 ID가 없습니다".into())
    }

    async fn wait(&self, server: &Server, port: u16, id: &str, cancel: &AtomicBool) -> Result<(), String> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = self.http.post(url(port, &format!("/job?id={id}&cancel=1"))).send().await;
                return Err(CANCELLED.into());
            }
            let v: Value = match self.http.get(url(port, &format!("/job?id={id}"))).send().await {
                Ok(r) => r.json().await.unwrap_or(Value::Null),
                Err(_) => return Err(crash_message(server, "음악 생성 엔진이 종료되었습니다 (메모리 부족일 수 있습니다)")),
            };
            match v["status"].as_str() {
                Some("done") => return Ok(()),
                Some("cancelled") => return Err(CANCELLED.into()),
                Some("failed") => {
                    let err: Value = match self.http.get(url(port, &format!("/job?id={id}&result=1"))).send().await {
                        Ok(r) => r.json().await.unwrap_or(Value::Null),
                        Err(_) => Value::Null,
                    };
                    let why = err["error"].as_str().map(str::to_string);
                    return Err(match why {
                        Some(w) => format!("음악 생성 실패: {w}"),
                        None => crash_message(server, "음악 생성 실패"),
                    });
                }
                _ => tokio::time::sleep(Duration::from_millis(300)).await,
            }
        }
    }

    /// Stops the engine (frees its memory).
    pub async fn unload(&self) {
        *self.servers.lock().await = Servers::default();
        self.pids.lock().unwrap().clear();
    }

    pub fn kill_now(&self) {
        for pid in self.pids.lock().unwrap().drain(..) {
            crate::images::kill_pid(pid);
        }
    }
}

fn url(port: u16, path: &str) -> String {
    format!("http://127.0.0.1:{port}{path}")
}

fn crash_message(s: &Server, head: &str) -> String {
    let tail = s.stderr_tail.lock().unwrap();
    tracing::warn!("music engine: {:?}", tail);
    match tail.iter().rev().find(|l| l.to_ascii_lowercase().contains("error")) {
        Some(l) => format!("{head}: {l}"),
        None => head.to_string(),
    }
}

/// The first `audio/*` part of a `multipart/mixed` body (or the body itself if it is audio).
pub fn first_audio_part<'a>(content_type: &str, body: &'a [u8]) -> Option<&'a [u8]> {
    if content_type.starts_with("audio/") {
        return Some(body);
    }
    let boundary = content_type.split(';').find_map(|p| p.trim().strip_prefix("boundary="))?.trim_matches('"');
    let delim = format!("--{boundary}");
    let d = delim.as_bytes();
    let mut pos = 0;
    while let Some(start) = find(&body[pos..], d).map(|i| pos + i + d.len()) {
        // `--boundary--` ends the body.
        if body[start..].starts_with(b"--") {
            return None;
        }
        let head_end = find(&body[start..], b"\r\n\r\n").map(|i| start + i + 4)?;
        let headers = String::from_utf8_lossy(&body[start..head_end]).to_ascii_lowercase();
        let end = find(&body[head_end..], d).map(|i| head_end + i)?;
        // The part body ends before the CRLF that precedes the next delimiter.
        let part = &body[head_end..end];
        let part = part.strip_suffix(b"\r\n").unwrap_or(part);
        if headers.contains("content-type: audio/") {
            return Some(part);
        }
        pos = end;
    }
    None
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_audio() {
        let body = b"--XB\r\nContent-Type: audio/mpeg\r\n\r\nID3abc\r\n--XB\r\nContent-Type: application/octet-stream\r\n\r\nLAT\r\n--XB--\r\n";
        assert_eq!(first_audio_part("multipart/mixed; boundary=XB", body), Some(&b"ID3abc"[..]));
        assert_eq!(first_audio_part("audio/mpeg", b"x"), Some(&b"x"[..]));
        assert_eq!(first_audio_part("multipart/mixed; boundary=XB", b"--XB--"), None);
    }

    #[test]
    fn presets_share_files() {
        for p in PRESETS {
            assert!(p.files.contains(&p.lm));
            assert!(p.files.contains(&p.dit));
        }
    }
}
