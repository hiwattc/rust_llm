//! Tauri commands called from the UI.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::Serialize;
use tauri::State;
use tauri::ipc::Channel;

use crate::engine::{EngineStatus, GenEvent, GenStats, ModelInfo};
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
}

/// Starts a reply; returns an id for `chat_stop`. Events arrive on `on_event`.
#[tauri::command]
pub fn chat_send(st: St<'_>, messages: Vec<ChatMessage>, think: Option<bool>, on_event: Channel<StreamEvent>) -> Result<u64, String> {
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
    let st2 = st.inner().clone();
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
    Ok(id)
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
