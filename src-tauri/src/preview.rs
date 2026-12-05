//! Running HTML that the model wrote, like an artifact view.
//!
//! The UI stores a page with `preview_put` and shows it in an iframe at `preview://localhost/<id>`
//! (`http://preview.localhost/<id>` on Windows), served here. Two things keep it apart from the app:
//! - the iframe is sandboxed without `allow-same-origin`, so the page has an opaque origin and
//!   cannot reach the parent document (or the Tauri IPC key that lives only there);
//! - Tauri injects its IPC scripts into the main frame only.
//!
//! The page gets its own permissive CSP from this response (a `srcdoc` iframe would inherit the
//! app's strict CSP, which blocks inline scripts), so generated pages may also load CDN scripts.

use std::collections::VecDeque;
use std::sync::Mutex;

use tauri::http::{Request, Response, StatusCode, header};

/// Pages kept: enough for several open previews and reloads; old ones drop off.
const KEEP: usize = 32;

#[derive(Default)]
pub struct Previews {
    inner: Mutex<(u64, VecDeque<(u64, String)>)>,
}

impl Previews {
    pub fn put(&self, html: String) -> u64 {
        let mut g = self.inner.lock().unwrap();
        g.0 += 1;
        let id = g.0;
        g.1.push_back((id, html));
        while g.1.len() > KEEP {
            g.1.pop_front();
        }
        id
    }

    pub fn get(&self, id: u64) -> Option<String> {
        let g = self.inner.lock().unwrap();
        g.1.iter().find(|(i, _)| *i == id).map(|(_, h)| h.clone())
    }
}

const PAGE_CSP: &str = "default-src * data: blob: 'unsafe-inline' 'unsafe-eval'";

pub fn respond(previews: &Previews, req: &Request<Vec<u8>>) -> Response<Vec<u8>> {
    let id = req.uri().path().trim_matches('/').parse::<u64>().ok();
    match id.and_then(|id| previews.get(id)) {
        Some(html) => Response::builder()
            .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
            .header(header::CONTENT_SECURITY_POLICY, PAGE_CSP)
            .header(header::CACHE_CONTROL, "no-store")
            .body(html.into_bytes())
            .unwrap(),
        None => Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .body("미리보기가 만료되었습니다. 코드 블록의 실행 버튼을 다시 누르세요.".as_bytes().to_vec())
            .unwrap(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serves_stored_pages_and_drops_old_ones() {
        let p = Previews::default();
        let first = p.put("<p>1</p>".into());
        let req = Request::builder().uri(format!("preview://localhost/{first}")).body(vec![]).unwrap();
        let res = respond(&p, &req);
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.body(), b"<p>1</p>");
        for i in 0..KEEP {
            p.put(format!("{i}"));
        }
        assert!(p.get(first).is_none());
        let bad = Request::builder().uri("http://preview.localhost/x").body(vec![]).unwrap();
        assert_eq!(respond(&p, &bad).status(), StatusCode::NOT_FOUND);
    }
}
