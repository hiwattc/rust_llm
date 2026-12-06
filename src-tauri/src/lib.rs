//! RustLLM: a lightweight local LLM runner with a chat UI.
//!
//! - `engine`   : llama.cpp inference on a dedicated thread (load, stream, KV-cache reuse)
//! - `template` : chat prompt rendering from the model's own Jinja template
//! - `models`   : finding GGUF files (own folder, Ollama, LM Studio, HF cache) and downloads
//! - `store`    : settings and conversations (JSON files)
//! - `server`   : Ollama / OpenAI compatible HTTP API on 127.0.0.1
//! - `images`   : image generation (stable-diffusion.cpp sidecar), presets, serving results
//! - `music`    : music generation (ACE-Step 1.5 via acestep.cpp's server, sidecar)
//! - `preview`  : serving model-written HTML to the sandboxed preview pane
//! - `commands` : Tauri commands for the UI

mod commands;
pub mod engine;
pub mod images;
pub mod models;
pub mod music;
pub mod preview;
mod web;
pub mod server;
pub mod state;
pub mod store;
pub mod template;

use std::sync::Arc;

use tauri::Manager;

use crate::engine::Engine;
use crate::state::AppState;

fn init_logging() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    init_logging();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(preview::Previews::default())
        .register_uri_scheme_protocol("preview", |ctx, req| {
            preview::respond(&ctx.app_handle().state::<preview::Previews>(), &req)
        })
        .register_uri_scheme_protocol("rimg", |ctx, req| {
            let st = ctx.app_handle().state::<Arc<AppState>>();
            images::respond(&st.images_dir, &req)
        })
        .setup(|app| {
            let config_dir = app.path().app_config_dir()?;
            let data_dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&config_dir)?;
            std::fs::create_dir_all(data_dir.join("models"))?;
            let state = Arc::new(AppState::new(app.handle().clone(), Engine::spawn(), config_dir, data_dir));
            app.manage(state.clone());
            let settings = state.settings();
            tauri::async_runtime::spawn(async move {
                if let Err(e) = commands::apply_api(state.clone(), &settings).await {
                    tracing::warn!("{e}");
                }
                if settings.auto_load
                    && let Some(path) = settings.last_model.filter(|p| p.is_file())
                    && let Err(e) = state.ensure_loaded(path).await
                {
                    tracing::warn!("auto load failed: {e}");
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::status,
            commands::models_list,
            commands::model_load,
            commands::model_unload,
            commands::chat_send,
            commands::chat_stop,
            commands::browser_open,
            commands::chats_list,
            commands::chat_get,
            commands::chat_save,
            commands::chat_delete,
            commands::settings_get,
            commands::settings_set,
            commands::download_start,
            commands::cancel,
            commands::open_models_dir,
            commands::preview_put,
            commands::preview_open_browser,
            commands::image_status,
            commands::image_set_model,
            commands::image_download,
            commands::image_generate,
            commands::image_unload,
            commands::media_open,
            commands::media_reveal,
            commands::music_status,
            commands::music_set_model,
            commands::music_download,
            commands::music_generate,
            commands::music_unload,
            commands::music_read,
        ])
        .on_window_event(|window, event| {
            // The search browser is a helper: it goes with the main window.
            if window.label() == "main"
                && let tauri::WindowEvent::Destroyed = event
                && let Some(b) = window.app_handle().get_webview_window(web::BROWSER_LABEL)
            {
                let _ = b.destroy();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");
    app.run(|handle, event| {
        if let tauri::RunEvent::Exit = event {
            // Free GPU buffers before process exit (Metal asserts otherwise).
            let st = handle.state::<Arc<AppState>>();
            st.images.kill_now();
            st.music.kill_now();
            st.engine.shutdown_blocking();
        }
    });
}
