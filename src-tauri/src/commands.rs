//! Tauri commands called from the UI.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::Serialize;
use tauri::State;
use tauri::ipc::Channel;

use crate::engine::{EngineStatus, GenEvent, GenStats, ModelInfo};
use crate::images::{self, GenRequest, ImageEvent, ImageMeta};
use crate::music;
use crate::web;
use crate::models::{self, DownloadProgress, ModelEntry};
use crate::state::AppState;
use crate::store::{Chat, ChatSummary, Settings};
use crate::template::ChatMessage;

type St<'a> = State<'a, Arc<AppState>>;

#[derive(Serialize)]
pub struct Status {
    engine: EngineStatus,
    models_dir: PathBuf,
    api_port: Option<u16>,
    version: &'static str,
}

#[tauri::command]
pub fn status(st: St<'_>) -> Status {
    Status {
        engine: st.engine.status(),
        models_dir: st.models_dir.clone(),
        api_port: st.api.lock().unwrap().as_ref().map(|a| a.port),
        version: env!("CARGO_PKG_VERSION"),
    }
}

#[tauri::command]
pub async fn models_list(st: St<'_>) -> Result<Vec<ModelEntry>, String> {
    let st = st.inner().clone();
    let scan = st.clone();
    let mut list = tokio::task::spawn_blocking(move || scan.scan_models()).await.map_err(|e| e.to_string())?;
    st.check_models(&mut list).await;
    Ok(list)
}

#[tauri::command]
pub async fn model_load(st: St<'_>, path: PathBuf) -> Result<ModelInfo, String> {
    st.ensure_loaded(path).await
}

#[tauri::command]
pub async fn model_unload(st: St<'_>) -> Result<(), String> {
    st.unload().await;
    Ok(())
}

#[derive(Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum StreamEvent {
    Text { text: String, thinking: bool },
    Done { stats: GenStats },
    Error { message: String },
    /// Web search progress, before the answer starts.
    Search { status: String },
    SearchStep { text: String },
    Sources { query: String, engine: &'static str, sources: Vec<web::Hit> },
    SearchFailed { message: String },
}

/// Starts a reply; returns an id for `chat_stop`. Events arrive on `on_event`.
#[tauri::command]
pub fn chat_send(
    app: tauri::AppHandle,
    st: St<'_>,
    messages: Vec<ChatMessage>,
    think: Option<bool>,
    web: Option<web::WebOptions>,
    on_event: Channel<StreamEvent>,
) -> Result<u64, String> {
    if st.engine.current().is_none() {
        return Err("먼저 모델을 불러오세요".into());
    }
    let mut opts = st.gen_defaults();
    if let Some(t) = think {
        opts.think = t;
    }
    let id = st.new_id();
    let cancel = Arc::new(AtomicBool::new(false));
    st.register_cancel(id, cancel.clone());
    let st = st.inner().clone();
    let Some(web) = web else {
        generate(&st, id, messages, opts, cancel, on_event);
        return Ok(id);
    };
    tauri::async_runtime::spawn(async move {
        let ch = on_event.clone();
        let messages = web::augment(&app, &st, messages, &web, &cancel, |p| {
            let _ = ch.send(match p {
                web::Progress::Status(status) => StreamEvent::Search { status },
                web::Progress::Step(text) => StreamEvent::SearchStep { text },
                web::Progress::Sources { query, engine, hits } => StreamEvent::Sources { query, engine, sources: hits },
                web::Progress::Failed(message) => StreamEvent::SearchFailed { message },
            });
        })
        .await;
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            st.finish(id);
            let _ = on_event.send(StreamEvent::Error { message: "검색을 중지했습니다".into() });
            return;
        }
        generate(&st, id, messages, opts, cancel, on_event);
    });
    Ok(id)
}

/// Streams the answer for `messages` to `on_event`.
fn generate(st: &Arc<AppState>, id: u64, messages: Vec<ChatMessage>, opts: crate::engine::GenOptions, cancel: Arc<AtomicBool>, on_event: Channel<StreamEvent>) {
    let st2 = st.clone();
    // Coalesce tokens: one IPC message per ~30 ms instead of per token keeps the UI smooth.
    let mut pending: Option<(String, bool)> = None;
    let mut last = std::time::Instant::now();
    st.engine.generate_with(
        st.with_system_prompt(messages),
        opts,
        cancel,
        Box::new(move |ev| match ev {
            GenEvent::Text { text, thinking } => {
                match &mut pending {
                    Some((buf, th)) if *th == thinking => buf.push_str(&text),
                    _ => {
                        if let Some((t, th)) = pending.take() {
                            let _ = on_event.send(StreamEvent::Text { text: t, thinking: th });
                        }
                        pending = Some((text, thinking));
                    }
                }
                if last.elapsed().as_millis() >= 30 {
                    last = std::time::Instant::now();
                    if let Some((t, th)) = pending.take() {
                        let _ = on_event.send(StreamEvent::Text { text: t, thinking: th });
                    }
                }
            }
            GenEvent::Done(res) => {
                if let Some((t, th)) = pending.take() {
                    let _ = on_event.send(StreamEvent::Text { text: t, thinking: th });
                }
                st2.finish(id);
                let _ = on_event.send(match res {
                    Ok(stats) => StreamEvent::Done { stats },
                    Err(message) => StreamEvent::Error { message },
                });
            }
        }),
    );
}

/// Opens the browser pane (Google by default): a source link, or to sign in / pass a robot check.
#[tauri::command]
pub async fn browser_open(app: tauri::AppHandle, url: Option<String>) -> Result<(), String> {
    let url = url.as_deref().unwrap_or("https://www.google.com/");
    let url = tauri::Url::parse(url).map_err(|e| e.to_string())?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("http(s) 주소만 열 수 있습니다".into());
    }
    web::open_browser(&app, url).map(|_| ())
}

/// Where the browser pane's panel is (CSS px of the main page, whose height is `viewport_height`);
/// hidden without a rect.
#[tauri::command]
pub async fn browser_bounds(app: tauri::AppHandle, rect: Option<(f64, f64, f64, f64)>, viewport_height: Option<f64>) -> Result<(), String> {
    web::set_browser_bounds(&app, rect, viewport_height)
}

/// back | forward | reload, in the browser pane.
#[tauri::command]
pub async fn browser_nav(app: tauri::AppHandle, action: String) -> Result<(), String> {
    use tauri::Manager;
    let Some(wv) = app.get_webview(web::BROWSER_LABEL) else { return Ok(()) };
    match action.as_str() {
        "back" => wv.eval("history.back()"),
        "forward" => wv.eval("history.forward()"),
        "reload" => wv.reload(),
        _ => return Err("알 수 없는 동작".into()),
    }
    .map_err(|e| e.to_string())
}

/// The page shown in the browser pane, to open it in the default browser.
#[tauri::command]
pub async fn browser_url(app: tauri::AppHandle) -> Option<String> {
    use tauri::Manager;
    app.get_webview(web::BROWSER_LABEL)?.url().ok().map(|u| u.to_string())
}

#[tauri::command]
pub fn chat_stop(st: St<'_>, id: u64) {
    st.cancel(id);
}

#[tauri::command]
pub fn chats_list(st: St<'_>) -> Vec<ChatSummary> {
    st.chats.list()
}

#[tauri::command]
pub fn chat_get(st: St<'_>, id: String) -> Result<Chat, String> {
    st.chats.get(&id)
}

#[tauri::command]
pub fn chat_save(st: St<'_>, chat: Chat) -> Result<(), String> {
    st.chats.save(&chat)
}

#[tauri::command]
pub fn chat_delete(st: St<'_>, id: String) -> Result<(), String> {
    // Generated images belong to their chat.
    if let Ok(chat) = st.chats.get(&id) {
        for m in &chat.messages {
            if let Some(f) = m.extra.get("image").and_then(|i| i["file"].as_str())
                && images::valid_image_name(f)
            {
                let _ = std::fs::remove_file(st.images_dir.join(f));
            }
            if let Some(f) = m.extra.get("music").and_then(|i| i["file"].as_str())
                && valid_song_name(f)
            {
                let _ = std::fs::remove_file(st.music_dir.join(f));
            }
        }
    }
    st.chats.delete(&id)
}

#[tauri::command]
pub fn settings_get(st: St<'_>) -> Settings {
    st.settings()
}

/// Saves settings; starts, stops or moves the HTTP API when its options changed.
/// Load options apply to the next model load.
#[tauri::command]
pub async fn settings_set(st: St<'_>, settings: Settings) -> Result<Settings, String> {
    let saved = st.update_settings(|s| {
        let last = s.last_model.clone();
        *s = settings;
        s.last_model = last;
    })?;
    apply_api(st.inner().clone(), &saved).await?;
    Ok(saved)
}

pub async fn apply_api(st: Arc<AppState>, s: &Settings) -> Result<(), String> {
    let running = st.api.lock().unwrap().as_ref().map(|a| a.port);
    let want = s.api_enabled.then_some(s.api_port);
    if running == want {
        return Ok(());
    }
    if let Some(h) = st.api.lock().unwrap().take() {
        let _ = h.shutdown.send(());
    }
    if let Some(port) = want {
        // Give the old listener a moment to close when only the port changed.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let h = crate::server::start(st.clone(), port).await?;
        *st.api.lock().unwrap() = Some(h);
    }
    Ok(())
}

#[derive(Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DownloadEvent {
    Progress { received: u64, total: u64 },
    Done { path: PathBuf },
    Error { message: String },
}

/// Downloads a GGUF (URL or `owner/repo/file.gguf`) into the app's models folder.
#[tauri::command]
pub fn download_start(st: St<'_>, spec: String, on_event: Channel<DownloadEvent>) -> Result<u64, String> {
    let url = models::resolve_url(&spec)?;
    let id = st.new_id();
    let cancel = Arc::new(AtomicBool::new(false));
    st.register_cancel(id, cancel.clone());
    let st2 = st.inner().clone();
    tauri::async_runtime::spawn(async move {
        let ch = on_event.clone();
        let res = models::download(&url, &st2.models_dir, cancel, move |p: DownloadProgress| {
            let _ = ch.send(DownloadEvent::Progress { received: p.received, total: p.total });
        })
        .await;
        st2.finish(id);
        let _ = on_event.send(match res {
            Ok(path) => DownloadEvent::Done { path },
            Err(message) => DownloadEvent::Error { message },
        });
    });
    Ok(id)
}

#[tauri::command]
pub fn cancel(st: St<'_>, id: u64) {
    st.cancel(id);
}

#[tauri::command]
pub fn open_models_dir(st: St<'_>) -> Result<(), String> {
    std::fs::create_dir_all(&st.models_dir).map_err(|e| e.to_string())?;
    tauri_plugin_opener::open_path(&st.models_dir, None::<&str>).map_err(|e| e.to_string())
}

/// Store a page for the preview pane; the UI loads it from the `preview` scheme by this id.
#[tauri::command]
pub fn preview_put(previews: tauri::State<'_, crate::preview::Previews>, html: String) -> u64 {
    previews.put(html)
}

/// Open a stored preview page in the default browser (as a temp file).
#[tauri::command]
pub fn preview_open_browser(
    app: tauri::AppHandle,
    previews: tauri::State<'_, crate::preview::Previews>,
    id: u64,
) -> Result<(), String> {
    use tauri::Manager;
    let html = previews.get(id).ok_or("미리보기가 만료되었습니다. 다시 실행하세요.")?;
    let dir = app.path().app_cache_dir().map_err(|e| e.to_string())?.join("preview");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let file = dir.join(format!("preview-{id}.html"));
    std::fs::write(&file, html).map_err(|e| format!("임시 파일을 쓰지 못했습니다: {e}"))?;
    tauri_plugin_opener::open_path(&file, None::<&str>).map_err(|e| e.to_string())
}

// ---------- image generation ----------

#[derive(Serialize)]
pub struct ImageStatus {
    presets: Vec<images::PresetInfo>,
    /// Selected model (preset id or checkpoint path) and its display name.
    model: Option<String>,
    model_name: Option<String>,
    /// The sidecar executable is present.
    engine: bool,
}

#[tauri::command]
pub fn image_status(st: St<'_>) -> ImageStatus {
    let model = st.settings().image.model;
    ImageStatus {
        presets: images::preset_infos(&st.models_dir),
        model_name: model.as_deref().map(images::model_name),
        model,
        engine: images::sidecar_path().is_some(),
    }
}

#[tauri::command]
pub async fn image_set_model(st: St<'_>, model: Option<String>) -> Result<(), String> {
    let before = st.settings().image.model;
    st.update_settings(|s| s.image.model = model.clone())?;
    if before != model {
        st.images.unload().await;
    }
    Ok(())
}

#[derive(Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ImageDownloadEvent {
    Progress { file: String, index: usize, count: usize, received: u64, total: u64 },
    Done,
    Error { message: String },
}

/// Downloads the missing files of a preset into `models/image/`, one after another.
#[tauri::command]
pub fn image_download(st: St<'_>, preset: String, on_event: Channel<ImageDownloadEvent>) -> Result<u64, String> {
    let p = images::preset(&preset).ok_or("알 수 없는 이미지 모델입니다")?;
    let dir = images::image_models_dir(&st.models_dir);
    let urls: Vec<String> =
        p.files.iter().map(|(_, u)| u.to_string()).filter(|u| !dir.join(images::file_name(u)).is_file()).collect();
    Ok(start_downloads(st.inner(), dir, urls, on_event))
}

/// Downloads `urls` into `dir` one after another, reporting per-file progress.
fn start_downloads(st: &Arc<AppState>, dir: PathBuf, urls: Vec<String>, on_event: Channel<ImageDownloadEvent>) -> u64 {
    let id = st.new_id();
    let cancel = Arc::new(AtomicBool::new(false));
    st.register_cancel(id, cancel.clone());
    let st2 = st.clone();
    tauri::async_runtime::spawn(async move {
        let count = urls.len();
        let mut result = Ok(());
        for (index, url) in urls.iter().enumerate() {
            let file = images::file_name(url).to_string();
            let ch = on_event.clone();
            let f2 = file.clone();
            let mut progress = move |d: DownloadProgress| {
                let _ = ch.send(ImageDownloadEvent::Progress {
                    file: f2.clone(),
                    index,
                    count,
                    received: d.received,
                    total: d.total,
                });
            };
            if let Err(e) = models::download_to(url, &dir, &file, cancel.clone(), &mut progress).await {
                result = Err(e);
                break;
            }
        }
        st2.finish(id);
        let _ = on_event.send(match result {
            Ok(()) => ImageDownloadEvent::Done,
            Err(message) => ImageDownloadEvent::Error { message },
        });
    });
    id
}

/// Generates one image with the selected image model. Stop with `cancel(id)`.
#[tauri::command]
pub fn image_generate(st: St<'_>, req: GenRequest, on_event: Channel<ImageEvent>) -> Result<u64, String> {
    let settings = st.settings().image;
    let model = settings.model.ok_or("이미지 모델이 선택되지 않았습니다. 모델 창의 '이미지 생성 모델'에서 고르세요.")?;
    let spec = images::load_spec(&model, &st.models_dir)?;
    if req.prompt.trim().is_empty() {
        return Err("만들 이미지를 설명해 주세요".into());
    }
    std::fs::create_dir_all(&st.images_dir).map_err(|e| format!("이미지 폴더를 만들 수 없습니다: {e}"))?;
    let id = st.new_id();
    let cancel = Arc::new(AtomicBool::new(false));
    st.register_cancel(id, cancel.clone());
    let st2 = st.inner().clone();
    tauri::async_runtime::spawn(async move {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
        let file = format!("{stamp}-{id}.png");
        let out = st2.images_dir.join(&file);
        let ch = on_event.clone();
        let res = st2.images.generate(&spec, &req, &out, &cancel, move |ev| {
            let _ = ch.send(ev);
        });
        let res = res.await;
        st2.finish(id);
        let _ = on_event.send(match res {
            Ok((seed, ms)) => {
                let d = &spec.defaults;
                let pick = |v: u32, def: u32| if v == 0 { def } else { v };
                // Actual size from the file (the sidecar rounds to multiples of 64).
                let (width, height) = png_size(&out).unwrap_or((pick(req.width, d.width), pick(req.height, d.height)));
                ImageEvent::Done {
                    image: ImageMeta {
                        file,
                        prompt: req.prompt,
                        negative: req.negative,
                        model: images::model_name(&model),
                        width,
                        height,
                        steps: pick(req.steps, d.steps),
                        cfg: if req.cfg > 0.0 { req.cfg } else { d.cfg },
                        seed,
                        ms,
                    },
                }
            }
            Err(message) => ImageEvent::Error { message },
        });
    });
    Ok(id)
}

fn png_size(path: &std::path::Path) -> Option<(u32, u32)> {
    let mut head = [0u8; 24];
    use std::io::Read;
    std::fs::File::open(path).ok()?.read_exact(&mut head).ok()?;
    (&head[..8] == b"\x89PNG\r\n\x1a\n").then(|| {
        (u32::from_be_bytes(head[16..20].try_into().unwrap()), u32::from_be_bytes(head[20..24].try_into().unwrap()))
    })
}

/// Frees the image model's memory.
#[tauri::command]
pub async fn image_unload(st: St<'_>) -> Result<(), String> {
    st.images.unload().await;
    Ok(())
}

fn media_path(st: &AppState, kind: &str, file: &str) -> Result<PathBuf, String> {
    let (ok, dir) = match kind {
        "image" => (images::valid_image_name(file), &st.images_dir),
        "music" => (valid_song_name(file), &st.music_dir),
        _ => (false, &st.images_dir),
    };
    if !ok {
        return Err("잘못된 파일 이름입니다".into());
    }
    let p = dir.join(file);
    if p.is_file() { Ok(p) } else { Err("파일이 없습니다".into()) }
}

/// Opens a generated image / song with the default app.
#[tauri::command]
pub fn media_open(st: St<'_>, kind: String, file: String) -> Result<(), String> {
    let p = media_path(&st, &kind, &file)?;
    tauri_plugin_opener::open_path(&p, None::<&str>).map_err(|e| e.to_string())
}

/// Shows a generated image / song in Finder / Explorer.
#[tauri::command]
pub fn media_reveal(st: St<'_>, kind: String, file: String) -> Result<(), String> {
    let p = media_path(&st, &kind, &file)?;
    tauri_plugin_opener::reveal_item_in_dir(&p).map_err(|e| e.to_string())
}

// ---------- music generation ----------

fn valid_song_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() < 128
        && name.ends_with(".mp3")
        && !name.starts_with('.')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

#[derive(Serialize)]
pub struct MusicStatus {
    presets: Vec<music::PresetInfo>,
    model: Option<String>,
    model_name: Option<String>,
    engine: bool,
}

#[tauri::command]
pub fn music_status(st: St<'_>) -> MusicStatus {
    let model = st.settings().music.model;
    MusicStatus {
        presets: music::preset_infos(&st.models_dir),
        model_name: model.as_deref().and_then(music::preset).map(|p| p.name.to_string()),
        model,
        engine: music::sidecar_path().is_some(),
    }
}

#[tauri::command]
pub fn music_set_model(st: St<'_>, model: Option<String>) -> Result<(), String> {
    st.update_settings(|s| s.music.model = model)?;
    Ok(())
}

/// Downloads the missing files of a music preset into `models/music/`.
#[tauri::command]
pub fn music_download(st: St<'_>, preset: String, on_event: Channel<ImageDownloadEvent>) -> Result<u64, String> {
    let p = music::preset(&preset).ok_or("알 수 없는 음악 모델입니다")?;
    let dir = music::music_models_dir(&st.models_dir);
    let urls: Vec<String> = p.files.iter().filter(|f| !dir.join(f).is_file()).map(|f| music::file_url(f)).collect();
    Ok(start_downloads(st.inner(), dir, urls, on_event))
}

/// Generates one song with the selected music model. Stop with `cancel(id)`.
#[tauri::command]
pub fn music_generate(st: St<'_>, req: music::SongRequest, on_event: Channel<music::MusicEvent>) -> Result<u64, String> {
    let model = st.settings().music.model.ok_or("음악 모델이 선택되지 않았습니다. 모델 창의 '음악 생성 모델'에서 고르세요.")?;
    let preset = music::preset(&model).ok_or("알 수 없는 음악 모델입니다")?;
    let dir = music::music_models_dir(&st.models_dir);
    if !preset.files.iter().all(|f| dir.join(f).is_file()) {
        return Err(format!("{} 모델 파일이 없습니다. 모델 창에서 먼저 받으세요.", preset.name));
    }
    if req.caption.trim().is_empty() {
        return Err("만들 음악을 설명해 주세요".into());
    }
    std::fs::create_dir_all(&st.music_dir).map_err(|e| format!("음악 폴더를 만들 수 없습니다: {e}"))?;
    let id = st.new_id();
    let cancel = Arc::new(AtomicBool::new(false));
    st.register_cancel(id, cancel.clone());
    let st2 = st.inner().clone();
    tauri::async_runtime::spawn(async move {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
        let file = format!("{stamp}-{id}.mp3");
        let out = st2.music_dir.join(&file);
        let t = std::time::Instant::now();
        let ch = on_event.clone();
        let res = st2
            .music
            .generate(preset, &st2.models_dir, &req, &out, &cancel, move |ev| {
                let _ = ch.send(ev);
            })
            .await;
        st2.finish(id);
        let _ = on_event.send(match res {
            Ok(song) => music::MusicEvent::Done {
                song: music::SongMeta {
                    file,
                    prompt: req.caption.clone(),
                    caption: song["caption"].as_str().unwrap_or(&req.caption).to_string(),
                    lyrics: song["lyrics"].as_str().unwrap_or("").to_string(),
                    model: preset.name.to_string(),
                    duration: song["duration"].as_f64().unwrap_or(0.0),
                    bpm: song["bpm"].as_i64().unwrap_or(0),
                    keyscale: song["keyscale"].as_str().unwrap_or("").to_string(),
                    language: song["vocal_language"].as_str().unwrap_or("").to_string(),
                    seed: song["seed"].as_i64().unwrap_or(req.seed),
                    ms: t.elapsed().as_millis() as u64,
                },
            },
            Err(message) => music::MusicEvent::Error { message },
        });
    });
    Ok(id)
}

/// Stops the music engine (frees its memory).
#[tauri::command]
pub async fn music_unload(st: St<'_>) -> Result<(), String> {
    st.music.unload().await;
    Ok(())
}

/// The MP3 bytes of a generated song (played through a blob: URL).
#[tauri::command]
pub fn music_read(st: St<'_>, file: String) -> Result<tauri::ipc::Response, String> {
    let p = media_path(&st, "music", &file)?;
    std::fs::read(&p).map(tauri::ipc::Response::new).map_err(|e| format!("음악 파일을 읽을 수 없습니다: {e}"))
}
