//! Web search for chat answers.
//!
//! The search runs in a browser pane: a second webview inside the main window, laid over the
//! right-hand panel of the UI (Google serves results only to a real browser, and the user can
//! solve a robot check there). The app reads the result list from it with `eval_with_callback`;
//! the pane gets no app permissions (the capability covers the `main` webview only, and remote
//! pages have no command access). If Google gives nothing, Bing's plain HTML
//! page is fetched directly. The top pages' text is then fetched and put in front of the
//! question, numbered, so the model can cite `[1]`.
//!
//! The loaded model steers the research (`plan`, `judge`): it writes the queries, then after each
//! search decides whether the pages answer the question, another search is needed, or a site
//! must be entered (`explore.rs`), within `ROUNDS` decisions.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use scraper::{ElementRef, Html, Selector};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::{AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, Url, Webview, WebviewBuilder, WebviewUrl};

use crate::engine::{GenEvent, GenOptions};
use crate::state::AppState;
use crate::template::ChatMessage;

pub const BROWSER_LABEL: &str = "browser";

/// Results shown as sources; the first `PAGES` of them are read in full.
const HITS: usize = 6;
const PAGES: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Hit {
    pub title: String,
    pub url: String,
    #[serde(default)]
    pub snippet: String,
}

/// From the UI: the user's local date, so "today" questions work.
#[derive(Debug, Clone, Deserialize)]
pub struct WebOptions {
    pub today: String,
    /// Go into the top site and read its board / posts (`explore.rs`).
    #[serde(default)]
    pub deep: bool,
}

pub enum Progress {
    /// Shown while working ("'…' 검색 중").
    Status(String),
    /// A step of the research, kept with the answer ("판단: 추가 검색 '…'").
    Step(String),
    Sources { query: String, engine: &'static str, hits: Vec<Hit> },
    Failed(String),
}

fn http() -> &'static reqwest::Client {
    static C: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent(DESKTOP_UA)
            .timeout(Duration::from_secs(8))
            .connect_timeout(Duration::from_secs(5))
            .build()
            .expect("http client")
    })
}

const DESKTOP_UA: &str =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

/// Pages read per search: the first search reads more, later ones fill gaps.
const PAGES_NEXT: usize = 2;
/// Times the model may look at what was found and ask for more (another search or a site visit).
const ROUNDS: usize = 2;
/// Sources given to the model at most.
const MAX_SOURCES: usize = 8;

/// A search result, and its page text once read.
struct Found {
    hit: Hit,
    text: Option<String>,
}

/// Researches the question and returns `messages` with the last user message wrapped in what was
/// found. The loaded model steers it: it plans the searches, then looks at what came back and
/// decides whether that answers the question, needs another search, or needs a visit into a site
/// (`explore.rs`). On failure the messages come back unchanged (the answer goes on without the web).
pub async fn augment(
    app: &AppHandle,
    st: &AppState,
    mut messages: Vec<ChatMessage>,
    opts: &WebOptions,
    cancel: &Arc<AtomicBool>,
    mut on: impl FnMut(Progress),
) -> Vec<ChatMessage> {
    let Some(last) = messages.iter().rposition(|m| m.role == "user") else { return messages };
    let question = messages[last].content.clone();
    let stopped = || cancel.load(Ordering::Relaxed);

    on(Progress::Status("검색 계획 세우는 중".into()));
    let plan = plan(st, &messages[..=last], &opts.today, cancel).await;
    if stopped() {
        return messages;
    }
    if !plan.reason.is_empty() {
        on(Progress::Step(format!("계획: {}", plan.reason)));
    }
    let mut explore_at: Option<Option<usize>> = None;
    if opts.deep {
        explore_at = Some(None);
    } else if plan.explore {
        on(Progress::Step("판단: 사이트에 직접 들어가 게시판·글을 봐야 하는 질문".into()));
        explore_at = Some(None);
    }

    let mut found: Vec<Found> = Vec::new();
    let mut queries: Vec<String> = Vec::new();
    let mut pending = plan.queries;
    let mut used_bing = false;
    let mut explored: Vec<(Hit, String)> = Vec::new();
    let mut rounds = 0;
    loop {
        for q in std::mem::take(&mut pending) {
            if queries.iter().any(|x| x == &q) {
                continue;
            }
            queries.push(q.clone());
            let read_n = if queries.len() == 1 { PAGES } else { PAGES_NEXT };
            match search(app, &q, cancel, &mut on).await {
                Ok((engine, hits)) => {
                    used_bing |= engine != "Google";
                    let before = found.len();
                    for h in hits.into_iter().take(HITS) {
                        if !found.iter().any(|f| f.hit.url == h.url) {
                            found.push(Found { hit: h, text: None });
                        }
                    }
                    on(Progress::Step(format!("검색 '{q}' → 새 결과 {}개 ({engine})", found.len() - before)));
                    read_pages(&mut found[before..], read_n, &mut on).await;
                }
                Err(e) => on(Progress::Step(format!("검색 '{q}' 실패: {e}"))),
            }
            if stopped() {
                return messages;
            }
        }
        if found.is_empty() {
            on(Progress::Failed("웹 검색 결과가 없습니다. 검색 없이 답합니다.".into()));
            return messages;
        }

        if let Some(start) = explore_at.take() {
            let hits: Vec<Hit> = found.iter().map(|f| f.hit.clone()).collect();
            match crate::explore::explore(app, st, &question, &queries[0], &hits, start, cancel, &mut on).await {
                Ok(pages) => {
                    on(Progress::Step(format!("사이트 탐색: 페이지 {}개 읽음", pages.len())));
                    explored = pages;
                }
                Err(_) if stopped() => return messages,
                Err(e) => {
                    tracing::info!("explore: {e}");
                    on(Progress::Step(format!("사이트 탐색 실패 ({e}), 검색 결과로 답합니다")));
                }
            }
            // A site visit is the deepest step: answer from it.
            break;
        }
        if rounds >= ROUNDS {
            break;
        }
        rounds += 1;
        on(Progress::Status("찾은 자료로 답할 수 있는지 판단 중".into()));
        let verdict = judge(st, &question, &opts.today, &found, &queries, cancel).await;
        if stopped() {
            return messages;
        }
        match verdict {
            Verdict::Enough(why) => {
                on(Progress::Step(format!("판단: 충분{}", reason_suffix(&why))));
                break;
            }
            Verdict::Search(q, why) if !queries.iter().any(|x| same_search(x, &q)) => {
                on(Progress::Step(format!("판단: 추가 검색 '{q}'{}", reason_suffix(&why))));
                pending.push(q);
            }
            // The same search again: searching is not finding it. A site's own list may.
            Verdict::Search(_, why) if explored.is_empty() && wants_list(&question, &why) => {
                on(Progress::Step(format!("판단: 검색으로는 안 나와 사이트에 들어가 확인{}", reason_suffix(&why))));
                explore_at = Some(None);
            }
            Verdict::Search(..) => {
                on(Progress::Step("판단: 더 찾을 검색어가 없어 지금 자료로 답함".into()));
                break;
            }
            Verdict::Explore(n, why) => {
                let target = n.and_then(|n| found.get(n)).map(|f| format!(" ({})", host_of(&f.hit.url))).unwrap_or_default();
                on(Progress::Step(format!("판단: 사이트에 들어가 확인{target}{}", reason_suffix(&why))));
                explore_at = Some(n);
            }
        }
    }

    // Pages read inside a site first (the posts asked about), then the search results.
    let mut hits: Vec<Hit> = Vec::new();
    let mut texts: Vec<Option<String>> = Vec::new();
    for (h, t) in &explored {
        hits.push(h.clone());
        texts.push(Some(t.clone()));
    }
    for f in &found {
        if hits.len() >= MAX_SOURCES {
            break;
        }
        if !hits.iter().any(|h| h.url == f.hit.url) {
            hits.push(f.hit.clone());
            texts.push(f.text.clone());
        }
    }
    let n_ctx = st.engine.current().map_or(4096, |m| m.n_ctx as usize);
    // Leave room for the history and the answer; Korean text is ~1 token per 1–2 chars.
    let budget = n_ctx.saturating_sub(3000).clamp(1500, 12000);
    let per_page = budget / (texts.iter().filter(|t| t.is_some()).count() + 1);
    let texts: Vec<Option<String>> = texts.into_iter().map(|t| t.map(|t| truncate_chars(&t, per_page))).collect();
    let query = queries.join(" · ");
    let engine = match (used_bing, explored.is_empty()) {
        (false, true) => "Google",
        (true, true) => "Google·Bing",
        (_, false) => "Google + 사이트 탐색",
    };
    messages[last].content = context_prompt(&query, &opts.today, &hits, &texts, &question);
    on(Progress::Sources { query, engine, hits });
    messages
}

/// The question (or the model's reason) is about a list of posts on a site.
fn wants_list(question: &str, why: &str) -> bool {
    ["공지", "게시판", "게시물", "게시글", "목록", "보도자료", "공고", "새소식", "최신 글", "최근 글"].iter().any(|w| question.contains(w) || why.contains(w))
}

/// Two queries that would find the same pages: the same words, give or take numbers (years).
fn same_search(a: &str, b: &str) -> bool {
    let words = |q: &str| -> Vec<String> {
        crate::explore::keywords(q).into_iter().filter(|w| !w.chars().all(|c| c.is_ascii_digit() || "년월일".contains(c))).collect()
    };
    let (wa, wb) = (words(a), words(b));
    wa == wb || (!wb.is_empty() && wb.iter().all(|w| wa.contains(w))) || (!wa.is_empty() && wa.iter().all(|w| wb.contains(w)))
}

fn reason_suffix(why: &str) -> String {
    if why.is_empty() { String::new() } else { format!(" — {why}") }
}

fn host_of(url: &str) -> String {
    Url::parse(url).ok().and_then(|u| u.host_str().map(|h| h.trim_start_matches("www.").to_string())).unwrap_or_default()
}

/// Google in the pane; Bing fills in when Google's usable results are few.
async fn search(app: &AppHandle, query: &str, cancel: &AtomicBool, on: &mut impl FnMut(Progress)) -> Result<(&'static str, Vec<Hit>), String> {
    on(Progress::Status(format!("Google에서 '{query}' 검색 중")));
    let mut hits = match google(app, query, cancel, on).await {
        Ok(h) => h,
        Err(e) => {
            tracing::info!("google search: {e}");
            Vec::new()
        }
    };
    if hits.len() >= 4 {
        return Ok(("Google", hits));
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("취소".into());
    }
    on(Progress::Status(format!("Bing에서 '{query}' 검색 중")));
    let from_google = !hits.is_empty();
    match bing(query).await {
        Ok(more) => {
            for h in more {
                if !hits.iter().any(|x| x.url == h.url) {
                    hits.push(h);
                }
            }
        }
        Err(e) if hits.is_empty() => return Err(e),
        Err(e) => tracing::info!("bing search: {e}"),
    }
    match (from_google, hits.is_empty()) {
        (_, true) => Err("결과 없음".into()),
        (true, false) => Ok(("Google·Bing", hits)),
        (false, false) => Ok(("Bing", hits)),
    }
}

/// Reads the first `n` unread results' pages in parallel (kept long; cut to size at the end).
async fn read_pages(found: &mut [Found], n: usize, on: &mut impl FnMut(Progress)) {
    let idx: Vec<usize> = (0..found.len()).filter(|&i| found[i].text.is_none()).take(n).collect();
    if idx.is_empty() {
        return;
    }
    on(Progress::Status(format!("페이지 {}개 읽는 중", idx.len())));
    let tasks: Vec<_> = idx
        .iter()
        .map(|&i| {
            let url = found[i].hit.url.clone();
            tauri::async_runtime::spawn(async move { page_text(&url, 12000).await })
        })
        .collect();
    for (i, t) in idx.into_iter().zip(tasks) {
        found[i].text = t.await.ok().flatten();
    }
}

pub fn context_prompt(query: &str, today: &str, hits: &[Hit], texts: &[Option<String>], question: &str) -> String {
    let mut s = format!("다음은 '{query}'의 웹 검색 결과입니다 (오늘 날짜: {today}).\n");
    for (i, h) in hits.iter().enumerate() {
        let body = texts.get(i).cloned().flatten().filter(|t| t.chars().count() > h.snippet.chars().count()).unwrap_or_else(|| h.snippet.clone());
        s.push_str(&format!("\n[{}] {}\nURL: {}\n{}\n", i + 1, h.title, h.url, body.trim()));
    }
    s.push_str(
        "\n위 검색 결과를 참고해 아래 질문에 답하세요. 검색 결과에서 가져온 내용에는 문장 끝에 [1]처럼 출처 번호를 붙이세요. \
         검색 결과에 없는 내용은 지어내지 말고, 결과가 질문과 맞지 않으면 그렇다고 말하세요.\n\n질문: ",
    );
    s.push_str(question);
    s
}

// ---------- the model's plan and judgement ----------

#[derive(Debug, PartialEq)]
pub struct Plan {
    pub reason: String,
    /// One or two queries, searched in order.
    pub queries: Vec<String>,
    /// The question is about a site's own board / notices / newest posts.
    pub explore: bool,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Enough(String),
    Search(String, String),
    /// Go into the site of this result (0-based), or the best-matching one.
    Explore(Option<usize>, String),
}

/// The model plans the search: what to find, the queries, and whether a site must be visited.
async fn plan(st: &AppState, messages: &[ChatMessage], today: &str, cancel: &Arc<AtomicBool>) -> Plan {
    let question = messages.last().map(|m| m.content.trim().to_string()).unwrap_or_default();
    let mut convo = String::new();
    for m in messages.iter().filter(|m| m.role != "system").rev().skip(1).take(4).collect::<Vec<_>>().into_iter().rev() {
        let who = if m.role == "user" { "사용자" } else { "어시스턴트" };
        let text: String = m.content.chars().take(300).collect();
        convo.push_str(&format!("{who}: {text}\n"));
    }
    let prompt = format!(
        "오늘 날짜: {today}\n{}질문: {}\n\n\
         이 질문에 답하려고 웹을 검색합니다. 무엇을 찾아야 하는지 생각하고, 아래 형식 그대로만 쓰세요.\n\
         이유: (무엇을 어디서 찾아야 하는지 한 문장)\n\
         검색어: (검색창에 넣을 짧은 검색어. 앞 대화의 대상 이름을 채우세요. 날짜는 꼭 필요할 때만)\n\
         검색어: (전혀 다른 정보가 더 필요할 때만 하나 더. 비슷한 검색어면 이 줄은 쓰지 마세요)\n\
         사이트탐색: (특정 기관·회사 사이트의 공지·게시판·목록·최신 글을 직접 봐야 하면 예, 아니면 아니오)",
        if convo.is_empty() { String::new() } else { format!("앞 대화:\n{convo}") },
        question.chars().take(1000).collect::<String>()
    );
    let got = complete(st, vec![ChatMessage::new("user", prompt)], 160, cancel.clone()).await.unwrap_or_default();
    tracing::debug!("web plan: {got:?}");
    parse_plan(&got, &question)
}

pub fn parse_plan(raw: &str, question: &str) -> Plan {
    let mut queries: Vec<String> = Vec::new();
    for q in fields(raw, "검색어").into_iter().filter_map(|q| clean_query(&q)) {
        if queries.len() < 2 && !queries.iter().any(|x| same_search(x, &q)) {
            queries.push(q);
        }
    }
    if queries.is_empty() {
        queries.push(clean_query(question).unwrap_or_else(|| question.chars().take(120).collect()));
    }
    let explore = fields(raw, "사이트탐색").first().is_some_and(|v| v.starts_with('예') || v.to_lowercase().starts_with("yes"));
    Plan { reason: first_field(raw, "이유"), queries, explore }
}

/// The model looks at what was found and decides what to do next.
async fn judge(st: &AppState, question: &str, today: &str, found: &[Found], queries: &[String], cancel: &Arc<AtomicBool>) -> Verdict {
    let mut list = String::new();
    for (i, f) in found.iter().take(MAX_SOURCES).enumerate() {
        let body = f.text.as_deref().filter(|t| t.chars().count() > f.hit.snippet.chars().count()).unwrap_or(&f.hit.snippet);
        let body: String = body.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(260).collect();
        list.push_str(&format!("[{}] {} ({})\n{}\n", i + 1, f.hit.title, host_of(&f.hit.url), body));
    }
    let prompt = format!(
        "오늘 날짜: {today}\n질문: {question}\n이미 검색한 검색어: {}\n\n지금까지 찾은 자료:\n{list}\n\
         이 자료만으로 질문에 정확히 답할 수 있는지 판단하고, 아래 형식 그대로만 쓰세요.\n\
         이유: (한 문장)\n\
         판단: 충분 / 추가검색 / 사이트탐색 중 하나\n\
         검색어: (추가검색일 때: 빠진 정보를 찾을 새 검색어)\n\
         번호: (사이트탐색일 때: 들어가 볼 자료 번호)\n\
         참고: 기관·회사 사이트의 공지·게시판·최신 글 목록이 필요하면 추가검색보다 사이트탐색이 낫습니다 \
         (검색 결과에는 최신 글이 잘 나오지 않습니다). 이미 한 검색어를 다시 쓰지 마세요.",
        queries.join(", ")
    );
    let got = complete(st, vec![ChatMessage::new("user", prompt)], 120, cancel.clone()).await.unwrap_or_default();
    tracing::debug!("web judge: {got:?}");
    parse_verdict(&got, found.len().min(MAX_SOURCES))
}

pub fn parse_verdict(raw: &str, n_found: usize) -> Verdict {
    let why = first_field(raw, "이유");
    let decision = first_field(raw, "판단");
    if decision.contains("추가") || decision.contains("검색") && !decision.contains("탐색") {
        if let Some(q) = fields(raw, "검색어").into_iter().find_map(|q| clean_query(&q)) {
            return Verdict::Search(q, why);
        }
    } else if decision.contains("탐색") || decision.contains("사이트") {
        let n = first_field(raw, "번호")
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_sub(1))
            .filter(|&n| n < n_found);
        return Verdict::Explore(n, why);
    }
    Verdict::Enough(why)
}

/// Values of `key: value` lines (markdown bullets and bold tolerated).
fn fields(raw: &str, key: &str) -> Vec<String> {
    raw.lines()
        .filter_map(|l| {
            let l = l.trim().trim_start_matches(['-', '*', '•', ' ']);
            let rest = l.strip_prefix(key)?.trim_start_matches(['*', ' ']);
            let v = rest.strip_prefix([':', '：'])?.trim().trim_matches('*').trim();
            (!v.is_empty() && !v.starts_with('(')).then(|| v.to_string())
        })
        .collect()
}

fn first_field(raw: &str, key: &str) -> String {
    fields(raw, key).into_iter().next().map(|v| v.chars().take(120).collect()).unwrap_or_default()
}

fn clean_query(raw: &str) -> Option<String> {
    let line = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    let line = line.trim_start_matches("검색어").trim_start_matches([':', '：', ' ']);
    let q = line.trim_matches(|c: char| c == '"' || c == '\'' || c == '“' || c == '”' || c == '`' || c.is_whitespace());
    // Some models space numbers out ("2026 년 12 월").
    let mut out = String::new();
    let mut it = q.chars().peekable();
    while let Some(c) = it.next() {
        if c == ' ' && out.ends_with(|p: char| p.is_ascii_digit()) && it.peek().is_some_and(|n| "년월일".contains(*n)) {
            continue;
        }
        out.push(c);
    }
    (!out.is_empty() && out.chars().count() <= 120).then_some(out)
}

/// One short, non-streamed answer from the loaded model (thinking off).
pub(crate) async fn complete(st: &AppState, messages: Vec<ChatMessage>, max_tokens: u32, cancel: Arc<AtomicBool>) -> Result<String, String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut tx = Some(tx);
    let mut out = String::new();
    let opts = GenOptions { temperature: 0.1, max_tokens, think: false, ..st.gen_defaults() };
    st.engine.generate_with(
        messages,
        opts,
        cancel,
        Box::new(move |ev| match ev {
            GenEvent::Text { text, thinking: false } => out.push_str(&text),
            GenEvent::Text { .. } => {}
            GenEvent::Done(r) => {
                if let Some(tx) = tx.take() {
                    let _ = tx.send(r.map(|_| std::mem::take(&mut out)));
                }
            }
        }),
    );
    rx.await.map_err(|_| "엔진이 응답하지 않습니다".to_string())?
}

// ---------- Google, in the browser window ----------

#[cfg(target_os = "macos")]
const BROWSER_UA: Option<&str> =
    Some("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15");
// WebView2 already identifies itself as Edge.
#[cfg(not(target_os = "macos"))]
const BROWSER_UA: Option<&str> = None;

/// Shows the browser pane at `url` (creating its webview on first use). The UI opens the panel
/// on `browser-open` and then places the webview over it with `browser_bounds`.
pub fn open_browser(app: &AppHandle, url: Url) -> Result<Webview, String> {
    let wv = match app.get_webview(BROWSER_LABEL) {
        Some(w) => {
            w.navigate(url).map_err(|e| e.to_string())?;
            w
        }
        None => {
            let win = app.get_window("main").ok_or("메인 창이 없습니다")?;
            // Until the UI reports the panel's place: the right part of the window.
            let scale = win.scale_factor().unwrap_or(1.0);
            let size = win.inner_size().map(|s| s.to_logical::<f64>(scale)).unwrap_or(LogicalSize::new(1200.0, 800.0));
            let w = (size.width * 0.45).max(320.0);
            let mut b = WebviewBuilder::new(BROWSER_LABEL, WebviewUrl::External(url)).on_page_load(|wv, _| {
                if let Ok(u) = wv.url() {
                    let _ = wv.app_handle().emit_to("main", "browser-page", u.to_string());
                }
            });
            if let Some(ua) = BROWSER_UA {
                b = b.user_agent(ua);
            }
            win.add_child(b, LogicalPosition::new(size.width - w, 80.0), LogicalSize::new(w, (size.height - 48.0).max(200.0)))
                .map_err(|e| format!("브라우저를 열지 못했습니다: {e}"))?
        }
    };
    let _ = wv.show();
    let _ = app.emit_to("main", "browser-open", ());
    Ok(wv)
}

/// On macOS the main page starts below the title bar, but a child webview is placed in a view
/// that spans the title bar too (measured: window content 760 px, page 728 px, pane one title bar
/// too high). The difference between the two heights is that offset. Elsewhere it is 0.
fn top_offset(app: &AppHandle, viewport_height: Option<f64>) -> f64 {
    if !cfg!(target_os = "macos") {
        return 0.0;
    }
    let (Some(win), Some(vh)) = (app.get_window("main"), viewport_height) else { return 0.0 };
    let scale = win.scale_factor().unwrap_or(1.0);
    win.inner_size().map_or(0.0, |s| (s.height as f64 / scale - vh).clamp(0.0, 100.0))
}

/// Places the pane's webview (logical px of the main window); `None` hides it.
pub fn set_browser_bounds(app: &AppHandle, rect: Option<(f64, f64, f64, f64)>, viewport_height: Option<f64>) -> Result<(), String> {
    let Some(wv) = app.get_webview(BROWSER_LABEL) else { return Ok(()) };
    match rect {
        Some((x, y, w, h)) if w >= 1.0 && h >= 1.0 => {
            let y = y + top_offset(app, viewport_height);
            wv.set_position(LogicalPosition::new(x, y)).map_err(|e| e.to_string())?;
            wv.set_size(LogicalSize::new(w, h)).map_err(|e| e.to_string())?;
            wv.show().map_err(|e| e.to_string())
        }
        _ => wv.hide().map_err(|e| e.to_string()),
    }
}

/// Reads the result page: `{state, href, hits}`. state: loading | results | empty | blocked | consent.
const GOOGLE_JS: &str = r##"(() => {
  const href = location.href;
  const out = (state, hits) => JSON.stringify({ state, href, hits: hits || [], complete: document.readyState === "complete" });
  if (location.hostname.startsWith("consent.")) return out("consent");
  if (location.pathname.startsWith("/sorry") || document.querySelector("#captcha-form, iframe[src*='recaptcha']")) return out("blocked");
  if (document.readyState === "loading") return out("loading");
  const hits = [], seen = new Set();
  for (const h3 of document.querySelectorAll("#search a h3, #rso a h3")) {
    const a = h3.closest("a");
    const url = a && a.href;
    if (!url || !/^https?:/.test(url) || seen.has(url)) continue;
    // Google's own pages, except its redirect links (/goto, /url), which the app resolves.
    const g = /^https?:\/\/([a-z]+\.)?google\.[a-z.]+\/(.*)$/.exec(url);
    if (g && !/^(goto|url)\?/.test(g[2])) continue;
    seen.add(url);
    let el = a, block = a, snippet = "";
    for (let i = 0; i < 10 && el.parentElement; i++) {
      el = el.parentElement;
      if (el.querySelectorAll("h3").length > 1) break;
      block = el;
      const sn = el.querySelector(".VwiC3b, [data-sncf], [style*='line-clamp']");
      if (sn) { snippet = sn.innerText; break; }
    }
    if (!snippet) snippet = (block.innerText || "").replace(h3.innerText, "");
    hits.push({ title: h3.innerText.trim(), url, snippet: snippet.replace(/\s+/g, " ").trim().slice(0, 400) });
    if (hits.length >= 10) break;
  }
  return out(hits.length ? "results" : document.readyState === "complete" ? "empty" : "loading", hits);
})()"##;

#[derive(Deserialize)]
struct PageState {
    state: String,
    href: String,
    hits: Vec<Hit>,
    #[serde(default)]
    complete: bool,
}

pub(crate) async fn google(app: &AppHandle, query: &str, cancel: &AtomicBool, on: &mut impl FnMut(Progress)) -> Result<Vec<Hit>, String> {
    let url = Url::parse_with_params("https://www.google.com/search", &[("q", query), ("hl", "ko")]).map_err(|e| e.to_string())?;
    let win = open_browser(app, url)?;
    let start = Instant::now();
    let mut waiting_user = false;
    let mut empty_since: Option<Instant> = None;
    // Results render in steps: take them once the page has loaded and the list stopped growing.
    let mut last_count = 0;
    let mut results_since: Option<Instant> = None;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("취소".into());
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
        let Some(page) = eval_json(&win, GOOGLE_JS).await.and_then(|v| serde_json::from_value::<PageState>(v).ok()) else {
            if start.elapsed() > Duration::from_secs(20) && !waiting_user {
                return Err("검색 페이지가 응답하지 않습니다".into());
            }
            continue;
        };
        // Still on the previous page (navigation not started yet)?
        let current = Url::parse(&page.href).ok().is_some_and(|u| {
            !u.host_str().unwrap_or("").contains("google.") || u.query_pairs().any(|(k, v)| k == "q" && v == query)
        });
        match page.state.as_str() {
            "results" if current => {
                let since = *results_since.get_or_insert_with(Instant::now);
                let settled = page.complete && page.hits.len() == last_count;
                last_count = page.hits.len();
                if settled || since.elapsed() > Duration::from_secs(4) {
                    let found = page.hits.len();
                    // `/goto` links resolve only within the browser's Google session.
                    let wv = win.clone();
                    let cookies = tauri::async_runtime::spawn_blocking(move || {
                        let url = Url::parse("https://www.google.com/").ok()?;
                        let c = wv.cookies_for_url(url).ok()?;
                        Some(c.iter().map(|c| format!("{}={}", c.name(), c.value())).collect::<Vec<_>>().join("; "))
                    })
                    .await
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                    let hits = resolve_google_links(page.hits, &cookies).await;
                    tracing::debug!("google '{query}': {found} results, {} resolved", hits.len());
                    return Ok(hits);
                }
            }
            "blocked" | "consent" => {
                if !waiting_user {
                    waiting_user = true;
                    on(Progress::Status("오른쪽 브라우저에서 Google 확인(로봇 확인·동의)을 마쳐 주세요".into()));
                    let _ = app.emit_to("main", "browser-open", ());
                }
                if start.elapsed() > Duration::from_secs(180) {
                    return Err("Google 확인을 기다리다 시간이 지났습니다".into());
                }
            }
            "empty" if current => {
                // A results page with no parsable results: give it a moment (late rendering), then give up.
                if empty_since.get_or_insert_with(Instant::now).elapsed() > Duration::from_secs(3) {
                    return Ok(Vec::new());
                }
            }
            _ => {
                if !waiting_user && start.elapsed() > Duration::from_secs(20) {
                    return Err("검색 페이지를 불러오지 못했습니다".into());
                }
            }
        }
    }
}

/// Google hides result targets behind `/goto?url=<opaque>` (answered with a 302 to the target)
/// or `/url?q=<target>`. Some `/goto` links answer with a "checking your request" page meant to
/// stop automated clients instead: those results are dropped (and `search` adds Bing's).
async fn resolve_google_links(hits: Vec<Hit>, cookies: &str) -> Vec<Hit> {
    static NO_REDIRECT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    let client = NO_REDIRECT
        .get_or_init(|| {
            reqwest::Client::builder()
                .user_agent(BROWSER_UA.unwrap_or(DESKTOP_UA))
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(5))
                .build()
                .expect("http client")
        })
        .clone();
    let tasks: Vec<_> = hits
        .into_iter()
        .map(|mut h| {
            let client = client.clone();
            let cookies = cookies.to_string();
            tauri::async_runtime::spawn(async move {
                let u = Url::parse(&h.url).ok()?;
                if !u.host_str().is_some_and(|x| x.contains("google.")) {
                    return Some(h);
                }
                let target = if u.path() == "/url" {
                    u.query_pairs().find(|(k, _)| k == "q" || k == "url").map(|(_, v)| v.into_owned())
                } else {
                    let mut req = client.get(u);
                    if !cookies.is_empty() {
                        req = req.header(reqwest::header::COOKIE, cookies.clone());
                    }
                    let r = req.send().await.ok()?;
                    r.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()).map(str::to_string)
                }?;
                (target.starts_with("https://") || target.starts_with("http://")).then(|| {
                    h.url = target;
                    h
                })
            })
        })
        .collect();
    let mut out: Vec<Hit> = Vec::new();
    for t in tasks {
        if let Ok(Some(h)) = t.await
            && out.iter().all(|o| o.url != h.url)
        {
            out.push(h);
        }
    }
    out
}

/// Runs `js` (which returns a JSON string) in the window and parses the result.
pub(crate) async fn eval_json(win: &Webview, js: &str) -> Option<Value> {
    let (tx, rx) = tokio::sync::oneshot::channel::<String>();
    let tx = Mutex::new(Some(tx));
    win.eval_with_callback(js, move |s| {
        if let Some(tx) = tx.lock().unwrap().take() {
            let _ = tx.send(s);
        }
    })
    .ok()?;
    let s = tokio::time::timeout(Duration::from_secs(3), rx).await.ok()?.ok()?;
    // The callback gets the JSON encoding of the returned value: here a string holding JSON.
    match serde_json::from_str::<Value>(&s).ok()? {
        Value::String(inner) => serde_json::from_str(&inner).ok(),
        v => Some(v),
    }
}

// ---------- Bing, plain HTTP ----------

async fn bing(query: &str) -> Result<Vec<Hit>, String> {
    let url = Url::parse_with_params("https://www.bing.com/search", &[("q", query), ("setlang", "ko"), ("cc", "KR")]).map_err(|e| e.to_string())?;
    let r = http()
        .get(url)
        .header("Accept-Language", "ko-KR,ko;q=0.9,en;q=0.8")
        .send()
        .await
        .map_err(|e| format!("Bing에 연결하지 못했습니다 ({e})"))?;
    if !r.status().is_success() {
        return Err(format!("Bing 응답 {}", r.status()));
    }
    let html = r.text().await.map_err(|e| e.to_string())?;
    Ok(parse_bing(&html))
}

pub fn parse_bing(html: &str) -> Vec<Hit> {
    let doc = Html::parse_document(html);
    let item = Selector::parse("li.b_algo").unwrap();
    let link = Selector::parse("h2 a").unwrap();
    let para = Selector::parse(".b_caption p, p").unwrap();
    let mut hits = Vec::new();
    for it in doc.select(&item) {
        let Some(a) = it.select(&link).next() else { continue };
        let Some(url) = a.value().attr("href").and_then(bing_target) else { continue };
        let title = text_of(a);
        let snippet = it.select(&para).next().map(text_of).unwrap_or_default();
        // "1일 전 · " date prefix
        let snippet = snippet.split_once(" · ").filter(|(d, _)| d.chars().count() < 20).map_or(snippet.clone(), |(_, s)| s.to_string());
        if !title.is_empty() && hits.iter().all(|h: &Hit| h.url != url) {
            hits.push(Hit { title, url, snippet });
        }
    }
    hits
}

/// Bing wraps result links in a click tracker: `…/ck/a?…&u=a1<base64url of the target>`.
fn bing_target(href: &str) -> Option<String> {
    let u = Url::parse(href).ok()?;
    let target = if u.host_str().is_some_and(|h| h.ends_with("bing.com")) && u.path().starts_with("/ck/") {
        let enc = u.query_pairs().find(|(k, _)| k == "u")?.1.into_owned();
        let b64 = enc.strip_prefix("a1")?;
        let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(b64.trim_end_matches('=')).ok()?;
        String::from_utf8(bytes).ok()?
    } else {
        href.to_string()
    };
    (target.starts_with("https://") || target.starts_with("http://")).then_some(target)
}

// ---------- page text ----------

async fn page_text(url: &str, max_chars: usize) -> Option<String> {
    let r = http().get(url).header("Accept-Language", "ko-KR,ko;q=0.9,en;q=0.8").send().await.ok()?;
    if !r.status().is_success() || r.content_length().is_some_and(|n| n > 4_000_000) {
        return None;
    }
    let ct = r.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
    if !(ct.is_empty() || ct.contains("html") || ct.contains("text/plain")) {
        return None;
    }
    let body = r.text().await.ok()?;
    let text = if ct.contains("text/plain") { body } else { extract_text(&body) };
    let text = text.trim();
    (text.chars().count() > 80).then(|| truncate_chars(text, max_chars))
}

pub(crate) fn truncate_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Visible text under `e` (no script/style contents), whitespace collapsed.
fn text_of(e: ElementRef) -> String {
    let mut out = String::new();
    for node in e.descendants() {
        if let Some(t) = node.value().as_text() {
            let hidden = node.ancestors().take_while(|a| a.id() != e.id()).filter_map(ElementRef::wrap).any(|a| {
                matches!(a.value().name(), "script" | "style" | "noscript" | "template")
            });
            if !hidden {
                out.push_str(t);
            }
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Boxes around the article that are not its text (Wikipedia and similar).
fn is_clutter(e: ElementRef) -> bool {
    e.value().classes().any(|c| {
        let c = c.to_ascii_lowercase();
        ["infobox", "navbox", "sidebar", "reflist", "references", "editsection", "toc", "breadcrumb", "share", "comment", "related", "advert", "banner"]
            .iter()
            .any(|k| c.contains(k))
    })
}

const SKIP: &[&str] = &["nav", "header", "footer", "aside", "script", "style", "noscript", "form", "button", "svg", "template"];
const BLOCKS: &[&str] = &["p", "h1", "h2", "h3", "h4", "li", "pre", "blockquote", "dd", "dt", "figcaption"];

/// The readable text of a page: paragraphs, headings and list items of the main part,
/// without navigation, headers, footers and scripts.
pub fn extract_text(html: &str) -> String {
    let doc = Html::parse_document(html);
    let root = ["article", "main", "[role=main]", "#content", "#mw-content-text", "body"]
        .iter()
        .filter_map(|s| Selector::parse(s).ok())
        .find_map(|sel| doc.select(&sel).find(|e| text_of(*e).chars().count() > 200))
        .or_else(|| doc.select(&Selector::parse("body").unwrap()).next());
    let Some(root) = root else { return String::new() };
    let blocks = Selector::parse(&BLOCKS.join(",")).unwrap();
    let mut lines: Vec<String> = Vec::new();
    for e in root.select(&blocks) {
        let nested = e.ancestors().filter_map(ElementRef::wrap).take_while(|a| a.id() != root.id()).any(|a| {
            let n = a.value().name();
            SKIP.contains(&n) || matches!(n, "p" | "li" | "blockquote" | "dd" | "pre" | "table") || is_clutter(a)
        });
        if nested {
            continue;
        }
        let t = text_of(e);
        if t.chars().count() < 2 || lines.last() == Some(&t) {
            continue;
        }
        lines.push(t);
    }
    if lines.is_empty() {
        return text_of(root);
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bing_results_and_tracker_links() {
        let target = "https://rust-lang.org/";
        let enc = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(target);
        let html = format!(
            r#"<ol><li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u=a1{enc}&amp;ntb=1">Rust <b>Language</b></a></h2>
            <div class="b_caption"><p>1일 전 · Rust is fast.</p></div></li>
            <li class="b_algo"><h2><a href="https://namu.wiki/w/Rust">나무위키</a></h2><p>러스트</p></li>
            <li class="b_algo"><h2><a href="javascript:x()">bad</a></h2></li></ol>"#
        );
        let hits = parse_bing(&html);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0], Hit { title: "Rust Language".into(), url: target.into(), snippet: "Rust is fast.".into() });
        assert_eq!(hits[1].url, "https://namu.wiki/w/Rust");
    }

    #[test]
    fn page_text_skips_chrome() {
        let html = "<html><body><nav><li>메뉴</li></nav><article><h1>제목</h1><p>첫 문단 <b>강조</b></p>\
                    <ul><li><p>항목</p></li></ul><script>x()</script></article><footer><p>저작권</p></footer></body></html>";
        // Short article: falls back to the body, still without nav/footer.
        let t = extract_text(html);
        assert_eq!(t, "제목\n첫 문단 강조\n항목");
    }

    #[test]
    fn query_cleanup() {
        assert_eq!(clean_query("  \n검색어: \"아이폰 17 가격\"\n설명").as_deref(), Some("아이폰 17 가격"));
        assert_eq!(clean_query(""), None);
        assert_eq!(clean_query("보안공지 2026 년 12 월").as_deref(), Some("보안공지 2026년 12월"));
        assert!(same_search("갤럭시 S26 울트라 출시일 가격", "갤럭시 S26 울트라 출시일 가격 2026"));
        assert!(same_search("KISA 보안공지 2026", "KISA 보안공지 2026년 12월 6일"));
        assert!(!same_search("갤럭시 S26 가격", "갤럭시 S26 배터리 수명"));
    }

    #[test]
    fn plan_and_verdict_parsing() {
        let p = parse_plan("이유: 최신 공지를 찾아야 함\n**검색어:** KISA 보안공지 2026\n- 검색어: \"보호나라 보안공지\"\n검색어: (필요 없음)\n사이트탐색: 예", "q");
        assert_eq!(p, Plan { reason: "최신 공지를 찾아야 함".into(), queries: vec!["KISA 보안공지 2026".into(), "보호나라 보안공지".into()], explore: true });
        let p = parse_plan("엉뚱한 출력", "서울 날씨");
        assert_eq!((p.queries, p.explore), (vec!["서울 날씨".to_string()], false));

        assert_eq!(parse_verdict("이유: 가격이 없음\n판단: 추가검색\n검색어: 아이폰 17 가격", 5), Verdict::Search("아이폰 17 가격".into(), "가격이 없음".into()));
        assert_eq!(parse_verdict("판단: 사이트탐색\n번호: [2]", 5), Verdict::Explore(Some(1), String::new()));
        assert_eq!(parse_verdict("판단: 사이트탐색\n번호: 9", 5), Verdict::Explore(None, String::new()));
        assert_eq!(parse_verdict("이유: 다 있음\n판단: 충분", 5), Verdict::Enough("다 있음".into()));
        // Asked for more without saying what: answer with what there is.
        assert_eq!(parse_verdict("판단: 추가검색", 5), Verdict::Enough(String::new()));
    }

    #[test]
    fn prompt_numbers_sources() {
        let hits = vec![Hit { title: "A".into(), url: "https://a".into(), snippet: "짧음".into() }, Hit { title: "B".into(), url: "https://b".into(), snippet: "b 요약".into() }];
        let p = context_prompt("q", "2026년 12월 6일", &hits, &[Some("A 본문이 더 깁니다".into()), None], "질문?");
        assert!(p.contains("[1] A\nURL: https://a\nA 본문이 더 깁니다"));
        assert!(p.contains("[2] B\nURL: https://b\nb 요약"));
        assert!(p.ends_with("질문: 질문?"));
    }
}
