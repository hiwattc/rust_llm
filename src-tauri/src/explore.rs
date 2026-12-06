//! Deep web search ("깊이 탐색"): instead of reading only the search results, go into the top
//! site in the browser pane, follow its menu links toward what the question asks for (a board,
//! a notice list), and read the newest or best-matching posts there.
//!
//! Links are chosen by rules first (the question's words against the link text, weighted so the
//! site's own name does not count), and the loaded model is asked only when no link matches.
//! Only links are followed (no forms), only within the first site, and at most `MAX_PAGES` pages.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use tauri::{AppHandle, Manager, Url, Webview};

use crate::state::AppState;
use crate::template::ChatMessage;
use crate::web::{self, Hit, Progress};

const MAX_PAGES: usize = 8;
/// Posts read from a board list.
const POSTS: usize = 3;

#[derive(Debug, Clone, Deserialize)]
pub struct Link {
    /// Index of the `<a>` on the page (marked `data-rl-i`), to click links without a URL.
    pub i: usize,
    pub text: String,
    /// Absolute http(s) URL, or empty for script links.
    #[serde(default)]
    pub href: String,
    /// For script links: the `href`/`onclick` code, to group them.
    #[serde(default)]
    pub js: String,
    /// In the site's navigation (header, menus, footer): never a board post.
    #[serde(default)]
    pub menu: bool,
}

#[derive(Debug, Deserialize)]
struct Page {
    state: String,
    href: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    links: Vec<Link>,
    /// Set by us before following a link; gone once a new document has loaded.
    #[serde(default)]
    mark: bool,
}

/// A page read on the way: becomes a numbered source.
struct Visited {
    title: String,
    url: String,
    text: String,
    /// A post (read from a board list) rather than a page passed through.
    post: bool,
}

/// Marks the current document; a new document after a navigation has no mark.
const MARK: &str = "window.__rlMark = true";

/// Reads the page: visible text of its main part and its links.
const PAGE_JS: &str = r##"(() => {
  const mark = !!window.__rlMark;
  if (document.readyState !== "complete") return JSON.stringify({ state: "loading", href: location.href, mark });
  const pick = ["article", "main", "[role=main]", "#content", "#contents", ".content", ".contents", "#container"];
  let root = document.body;
  for (const s of pick) {
    const e = document.querySelector(s);
    if (e && (e.innerText || "").trim().length > 200) { root = e; break; }
  }
  const links = [];
  const NAV = "nav, header, footer, aside, [role=navigation], [class*=menu], [id*=menu], [class*=gnb], [id*=gnb], [class*=lnb], [id*=lnb], [class*=sitemap], [id*=sitemap], [class*=footer], [id*=footer], [class*=header], [id*=header]";
  let n = 0;
  const add = (el, link) => {
    const text = (el.innerText || el.title || el.getAttribute("aria-label") || "").replace(/\s+/g, " ").trim();
    if (!text || text.length > 200) return;
    const i = n++;
    el.dataset.rlI = String(i);
    links.push(Object.assign({ i, text, menu: !!el.closest(NAV) }, link));
  };
  document.querySelectorAll("a").forEach((a) => {
    const raw = (a.getAttribute("href") || "").trim();
    if (/^https?:/.test(a.href) && !raw.startsWith("#") && !/^javascript:/i.test(raw)) return add(a, { href: a.href.split("#")[0] });
    // Script links: their own code, or (an empty link in a clickable row) the row's onclick.
    const code = a.getAttribute("onclick") || (/^javascript:/i.test(raw) && !/^javascript:\s*(void\s*\(?\s*0?\s*\)?|;)?\s*;?$/i.test(raw) ? raw : "");
    const row = !code && a.parentElement && a.parentElement.closest("[onclick]");
    if (code) add(a, { js: code.slice(0, 120) });
    else if (row && !row.querySelector("a[href^=http], a[href^='/']")) add(a, { js: row.getAttribute("onclick").slice(0, 120) });
  });
  // Clickable rows without any link inside.
  document.querySelectorAll("tr[onclick], li[onclick], div[onclick]").forEach((el) => {
    if (!el.querySelector("a")) add(el, { js: el.getAttribute("onclick").slice(0, 120) });
  });
  return JSON.stringify({ state: "ready", href: location.href, title: document.title, text: (root.innerText || "").slice(0, 30000), links: links.slice(0, 600), mark });
})()"##;

pub async fn explore(
    app: &AppHandle,
    st: &AppState,
    question: &str,
    query: &str,
    today: &str,
    cancel: &Arc<AtomicBool>,
    on: &mut impl FnMut(Progress),
) -> Result<String, String> {
    on(Progress::Status(format!("Google에서 '{query}' 검색 중")));
    let hits = web::google(app, query, cancel, on).await?;
    let tokens = keywords(query);
    for h in &hits {
        tracing::info!("explore hit: {} | {}", h.title, h.url);
    }
    // The result that best matches the question's words, favouring institutions' own sites over
    // news about them (ties: Google's order).
    let all_words: Vec<(String, f64)> = tokens.iter().map(|t| (squash(t), 1.0)).collect();
    // A site that comes up several times is more likely the one asked about than a site that
    // mentions it once (news, a ministry's press release).
    let rank = |h: &Hit| link_score(&h.title, &all_words) + if institution(&h.url) { 1.0 } else { 0.0 };
    let site_of_hit = |h: &Hit| Url::parse(&h.url).map(|u| site_of(&u)).unwrap_or_default();
    let mut per_site: HashMap<String, f64> = HashMap::new();
    for h in &hits {
        *per_site.entry(site_of_hit(h)).or_default() += 0.75;
    }
    let total = |h: &Hit| rank(h) + per_site.get(&site_of_hit(h)).copied().unwrap_or(0.0) - 0.75;
    let start = hits
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| total(a).total_cmp(&total(b)).then(j.cmp(i)))
        .map(|(_, h)| h)
        .ok_or("검색 결과가 없습니다")?;
    let start_url = Url::parse(&start.url).map_err(|e| e.to_string())?;
    let site = site_of(&start_url);

    // The pane still shows the Google results: mark that page so it is not read as the site.
    let prev = app.get_webview(web::BROWSER_LABEL).and_then(|w| {
        let _ = w.eval(MARK);
        w.url().ok().map(|u| u.to_string())
    });
    let wv = web::open_browser(app, start_url.clone())?;
    on(Progress::Status(format!("{site} 들어가는 중")));
    let mut page = wait_page(&wv, prev.as_deref(), cancel).await.ok_or_else(|| format!("{site} 페이지를 열지 못했습니다"))?;

    let mut seen: HashSet<String> = HashSet::new();
    // Script links have no URL to remember: remember what was clicked.
    let mut clicked: HashSet<String> = HashSet::new();
    let mut visited: Vec<Visited> = Vec::new();
    let mut asked_model = false;
    // The text that brought us to the current page (a result title, a menu link): its words are
    // reached, so they no longer pull toward other links ("공지사항" on the 공지사항 page).
    let mut arrived_via = start.title.clone();
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("취소".into());
        }
        seen.insert(norm_url(&page.href));
        let title = clean_title(&page.title, &page.href);
        visited.push(Visited { title: title.clone(), url: page.href.clone(), text: page.text.clone(), post: false });
        if visited.len() >= MAX_PAGES {
            break;
        }

        let weights = token_weights(&tokens, &format!("{} {arrived_via}", page.title));
        let links: Vec<&Link> = page.links.iter().filter(|l| allowed(l, &site, &seen) && !clicked.contains(&link_key(l))).collect();
        let items = list_items(&links);
        let item_set: HashSet<usize> = items.iter().map(|l| l.i).collect();
        let score = |l: &Link| link_score(&l.text, &weights);
        let nav_best = links.iter().filter(|l| !item_set.contains(&l.i)).map(|l| (score(l), *l)).filter(|(s, _)| *s > 0.0).max_by(|a, b| a.0.total_cmp(&b.0));
        let item_best = items.iter().map(|l| score(l)).fold(0.0, f64::max);
        tracing::info!("explore page {} '{}': {} links, {} items (best {item_best}), nav best {:?}, weights {:?}", page.href, page.title, links.len(), items.len(), nav_best.map(|(s, l)| (s, l.text.clone())), weights);

        // A board: read its newest (or best matching) posts, then stop.
        if !items.is_empty() && nav_best.is_none_or(|(s, _)| s <= item_best) {
            let mut chosen: Vec<&Link> = if item_best > 0.0 {
                let mut v = items.clone();
                v.sort_by(|a, b| score(b).total_cmp(&score(a)));
                v.into_iter().filter(|l| score(l) > 0.0).collect()
            } else {
                items.clone()
            };
            chosen.truncate(POSTS);
            let chosen: Vec<Link> = chosen.into_iter().cloned().collect();
            let list_url = page.href.clone();
            let mut cur = page.href.clone();
            for (n, link) in chosen.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err("취소".into());
                }
                on(Progress::Status(format!("'{}' 게시판 글 읽는 중 ({}/{}): {}", short(&title, 20), n + 1, chosen.len(), short(&link.text, 30))));
                if let Some(p) = follow(&wv, link, &cur, cancel).await {
                    seen.insert(norm_url(&p.href));
                    cur = p.href.clone();
                    visited.push(Visited { title: link.text.clone(), url: p.href.clone(), text: p.text.clone(), post: true });
                }
                // Script links are clicked on the list page: go back to it first.
                if chosen.get(n + 1).is_some_and(|l| l.href.is_empty()) {
                    if let Ok(u) = Url::parse(&list_url) {
                        let _ = wv.eval(MARK);
                        let _ = wv.navigate(u);
                    }
                    match wait_page(&wv, Some(&cur), cancel).await {
                        Some(p) => cur = p.href,
                        None => break,
                    }
                }
            }
            break;
        }

        // Otherwise go one level deeper: the best matching link, or the model's choice.
        let next = match nav_best {
            Some((_, l)) => Some(l),
            None if !asked_model => {
                asked_model = true;
                on(Progress::Status("어느 링크로 갈지 모델에게 묻는 중".into()));
                choose_link(st, question, &title, &links, cancel).await
            }
            None => None,
        };
        let Some(next) = next else { break };
        clicked.insert(link_key(next));
        arrived_via = next.text.clone();
        on(Progress::Status(format!("'{}' 링크로 이동", short(&next.text, 30))));
        match follow(&wv, next, &page.href, cancel).await {
            Some(p) => page = p,
            None => break,
        }
    }

    // Posts first, then the pages passed through (a board list itself lists titles and dates).
    let mut pages: Vec<&Visited> = visited.iter().filter(|v| v.post).collect();
    pages.extend(visited.iter().filter(|v| !v.post).rev());
    pages.truncate(6);
    let n_ctx = st.engine.current().map_or(4096, |m| m.n_ctx as usize);
    let per_page = n_ctx.saturating_sub(3000).clamp(1500, 12000) / pages.len().max(1);
    let hits: Vec<Hit> = pages.iter().map(|v| Hit { title: v.title.clone(), url: v.url.clone(), snippet: String::new() }).collect();
    let texts: Vec<Option<String>> = pages.iter().map(|v| Some(web::truncate_chars(&tidy(&v.text), per_page))).collect();
    let prompt = web::context_prompt(query, today, &hits, &texts, question);
    on(Progress::Sources { query: query.to_string(), engine: "Google + 사이트 탐색", hits });
    Ok(prompt)
}

/// Follows a link (URL or script) and waits for the next page.
async fn follow(wv: &Webview, link: &Link, from: &str, cancel: &AtomicBool) -> Option<Page> {
    let _ = wv.eval(MARK);
    if !link.href.is_empty() {
        wv.navigate(Url::parse(&link.href).ok()?).ok()?;
    } else {
        wv.eval(format!("(() => {{ const a = document.querySelector('[data-rl-i=\"{}\"]'); if (a) a.click(); }})()", link.i)).ok()?;
    }
    wait_page(wv, Some(from), cancel).await
}

/// Waits until a page has loaded (after following a link: a new page) and stopped changing
/// (boards are often filled in by script after the load event).
async fn wait_page(wv: &Webview, from: Option<&str>, cancel: &AtomicBool) -> Option<Page> {
    let start = Instant::now();
    tokio::time::sleep(Duration::from_millis(300)).await;
    while start.elapsed() < Duration::from_secs(20) {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(p) = web::eval_json(wv, PAGE_JS).await.and_then(|v| serde_json::from_value::<Page>(v).ok())
            && p.state == "ready"
            && from.is_none_or(|f| !p.mark || norm_url(&p.href) != norm_url(f))
        {
            let mut last = p;
            let settle = Instant::now();
            let mut stable = 0;
            while settle.elapsed() < Duration::from_secs(5) && stable < 2 {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let Some(next) = web::eval_json(wv, PAGE_JS).await.and_then(|v| serde_json::from_value::<Page>(v).ok()) else { break };
                stable = if next.links.len() == last.links.len() && next.text.len() == last.text.len() { stable + 1 } else { 0 };
                last = next;
            }
            return Some(last);
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    None
}

/// Asks the loaded model which link leads to the answer (number), or none.
async fn choose_link<'a>(st: &AppState, question: &str, page_title: &str, links: &[&'a Link], cancel: &Arc<AtomicBool>) -> Option<&'a Link> {
    let mut uniq: Vec<&Link> = Vec::new();
    for l in links {
        if uniq.len() < 40 && l.text.chars().count() >= 2 && !uniq.iter().any(|u| u.text == l.text) {
            uniq.push(l);
        }
    }
    if uniq.is_empty() {
        return None;
    }
    let list: String = uniq.iter().enumerate().map(|(n, l)| format!("{}. {}\n", n + 1, short(&l.text, 60))).collect();
    let prompt = format!(
        "웹 페이지 '{page_title}'의 링크 목록입니다.\n{list}\n질문: {question}\n\n질문의 답을 찾으려면 어느 링크로 가야 합니까? 번호 하나만 쓰세요. 맞는 링크가 없으면 0을 쓰세요."
    );
    let got = web::complete(st, vec![ChatMessage::new("user", prompt)], 8, cancel.clone()).await.ok()?;
    let n: usize = got.chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()?;
    uniq.get(n.checked_sub(1)?).copied()
}

// ---------- link choice rules ----------

const STOP: &[&str] = &[
    "검색", "검색해", "검색해줘", "찾아", "찾아줘", "알려줘", "보여줘", "해줘", "정리", "정리해줘", "요약", "요약해줘", "사이트", "홈페이지", "들어가서",
    "최근", "최신", "내용", "목록", "어떤", "뭐야", "있어", "좀", "관련", "대해", "대해서", "the", "a", "of", "in", "and", "site", "search",
];
const JOSA: &[&str] = &["에서", "으로", "에게", "까지", "부터", "의", "을", "를", "은", "는", "이", "가", "에", "로", "와", "과", "도"];

/// The question's content words, lowercased, without particles and request words.
pub fn keywords(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in query.split(|c: char| c.is_whitespace() || ",.?!·:;\"'()[]".contains(c)) {
        let mut w = w.to_lowercase();
        for j in JOSA {
            if w.chars().count() > j.chars().count() + 1
                && let Some(stem) = w.strip_suffix(j)
            {
                w = stem.to_string();
                break;
            }
        }
        if w.chars().count() >= 2 && !STOP.contains(&w.as_str()) && !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

fn squash(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| !c.is_whitespace()).collect()
}

/// Words in the page title name the site ("KISA 보호나라"): they match every menu link, so they
/// do not count; the rest count once each.
fn token_weights(tokens: &[String], page_title: &str) -> Vec<(String, f64)> {
    let title = squash(page_title);
    tokens.iter().map(|t| (squash(t), if title.contains(&squash(t)) { 0.0 } else { 1.0 })).collect()
}

fn link_score(text: &str, weights: &[(String, f64)]) -> f64 {
    let t = squash(text);
    let mut s: f64 = weights.iter().filter(|(w, _)| t.contains(w.as_str())).map(|(_, x)| x).sum();
    // An exact menu name ("보안공지") beats a long title that mentions it.
    if s > 0.0 && weights.iter().any(|(w, x)| *x > 0.0 && t == *w) {
        s += 0.5;
    }
    s
}

/// The posts of a board: the largest group (≥ 5) of links to the same page with different
/// parameters (`view.do?nttId=…`) or calling the same script, with title-like texts.
pub fn list_items<'a>(links: &[&'a Link]) -> Vec<&'a Link> {
    let mut groups: HashMap<String, Vec<&Link>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for l in links.iter().filter(|l| !l.menu) {
        let key = if l.href.is_empty() {
            format!("js:{}", l.js.split('(').next().unwrap_or("").trim())
        } else {
            match Url::parse(&l.href) {
                Ok(u) if u.query().is_some() || u.path().split('/').filter(|s| !s.is_empty()).count() >= 2 => {
                    // Same page, different ids. Path segments that are numbers are ids too.
                    let path: Vec<&str> = u.path().split('/').map(|s| if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() { "#" } else { s }).collect();
                    format!("{}{}", u.host_str().unwrap_or(""), path.join("/"))
                }
                _ => continue,
            }
        };
        let g = groups.entry(key.clone()).or_default();
        if g.is_empty() {
            order.push(key);
        }
        if !g.iter().any(|x| x.text == l.text) {
            g.push(l);
        }
    }
    order
        .into_iter()
        .filter_map(|k| groups.remove(&k))
        .filter(|g| {
            let titled = g.iter().map(|l| l.text.chars().count()).sum::<usize>() / g.len() >= 8;
            // A short board still shows a date on each row.
            let dated = g.iter().filter(|l| has_date(&l.text)).count() * 2 > g.len();
            titled && (g.len() >= 5 || (g.len() >= 2 && dated))
        })
        .max_by_key(|g| g.len())
        .unwrap_or_default()
}

/// Government, public-body, school and organisation sites: where boards and notices live.
fn institution(url: &str) -> bool {
    let host = Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_string)).unwrap_or_default();
    [".go.kr", ".or.kr", ".ac.kr", ".re.kr", ".gov", ".org", ".edu", ".go.jp", ".gov.uk"].iter().any(|s| host.ends_with(s))
}

fn link_key(l: &Link) -> String {
    if l.href.is_empty() { format!("js:{}:{}", l.js, l.text) } else { norm_url(&l.href) }
}

/// "2026-08-14", "2026.08.14", "2026/8/14", "26.08.14".
fn has_date(s: &str) -> bool {
    let b = s.as_bytes();
    (0..b.len()).any(|i| {
        let digits = |from: usize, n: usize| from + n <= b.len() && b[from..from + n].iter().all(u8::is_ascii_digit);
        let sep = |at: usize| at < b.len() && matches!(b[at], b'-' | b'.' | b'/');
        let start = i == 0 || !b[i - 1].is_ascii_digit();
        start && (digits(i, 4) || digits(i, 2)) && {
            let y = if digits(i, 4) { 4 } else { 2 };
            sep(i + y) && (digits(i + y + 1, 2) || digits(i + y + 1, 1)) && {
                let m = if digits(i + y + 1, 2) { 2 } else { 1 };
                sep(i + y + 1 + m) && digits(i + y + 2 + m, 1)
            }
        }
    })
}

fn site_of(u: &Url) -> String {
    u.host_str().unwrap_or("").trim_start_matches("www.").to_string()
}

const SKIP_EXT: &[&str] = &[".pdf", ".hwp", ".hwpx", ".zip", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".exe", ".jpg", ".png", ".gif", ".mp4"];

fn allowed(l: &Link, site: &str, seen: &HashSet<String>) -> bool {
    if l.href.is_empty() {
        return !l.js.is_empty();
    }
    let Ok(u) = Url::parse(&l.href) else { return false };
    let host = u.host_str().unwrap_or("");
    let same = host == site || host.ends_with(&format!(".{site}"));
    let path = u.path().to_lowercase();
    same && !SKIP_EXT.iter().any(|e| path.ends_with(e)) && !path.contains("download") && !seen.contains(&norm_url(&l.href))
}

fn norm_url(u: &str) -> String {
    u.split('#').next().unwrap_or(u).trim_end_matches('/').to_string()
}

fn clean_title(title: &str, url: &str) -> String {
    let t = title.trim();
    if t.is_empty() { url.to_string() } else { t.to_string() }
}

fn short(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

/// innerText keeps menus as many short lines: drop very short lines and repeats.
fn tidy(text: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for l in text.lines().map(str::trim) {
        if l.chars().count() >= 2 && !out.contains(&l) {
            out.push(l);
        }
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(i: usize, text: &str, href: &str) -> Link {
        Link { i, text: text.into(), href: href.into(), js: String::new(), menu: false }
    }

    #[test]
    fn keywords_drop_requests_and_particles() {
        assert_eq!(keywords("KISA 보호나라 보안공지 검색해줘"), vec!["kisa", "보호나라", "보안공지"]);
        assert_eq!(keywords("보호나라에서 최신 랜섬웨어 공지를 알려줘"), vec!["보호나라", "랜섬웨어", "공지"]);
    }

    #[test]
    fn menu_link_beats_site_name() {
        let w = token_weights(&keywords("KISA 보호나라 보안공지 검색해줘"), "KISA 보호나라&KrCERT/CC");
        assert_eq!(link_score("보호나라 소개", &w), 0.0);
        assert!(link_score("보안공지", &w) > link_score("보안공지 더보기 안내 페이지", &w));
        assert!(link_score("보안공지 더보기 안내 페이지", &w) > 0.0);
    }

    #[test]
    fn finds_board_posts() {
        let base = "https://www.boho.or.kr/kr/bbs";
        let mut links = vec![
            link(0, "보안공지", &format!("{base}/list.do?menuNo=205020&bbsId=B0000133")),
            link(1, "공지사항", &format!("{base}/list.do?menuNo=205022&bbsId=B0000132")),
            link(2, "2", &format!("{base}/list.do?menuNo=205020&pageIndex=2")),
            link(3, "3", &format!("{base}/list.do?menuNo=205020&pageIndex=3")),
        ];
        for (n, t) in ["TeamViewer 제품 보안 업데이트 권고", "카카오톡 사칭 악성코드 유포 주의권고", "AI 개발도구 위장 악성코드 유포 주의 권고", "최근 사이버공격 대비 기업 보안강화 권고", "개발 운영 환경의 자격증명 노출에 따른 침해사고 예방"].iter().enumerate() {
            links.push(link(10 + n, t, &format!("{base}/view.do?bbsId=B0000133&nttId={}", 72000 + n)));
        }
        let refs: Vec<&Link> = links.iter().collect();
        let items = list_items(&refs);
        assert_eq!(items.len(), 5);
        assert_eq!(items[0].text, "TeamViewer 제품 보안 업데이트 권고");
        // A menu (short texts) is not a board, nor are links in the site's navigation.
        assert!(list_items(&refs[..4]).is_empty());
        let menus: Vec<Link> = links.iter().map(|l| Link { menu: true, ..l.clone() }).collect();
        assert!(list_items(&menus.iter().collect::<Vec<_>>()).is_empty());
    }

    #[test]
    fn short_dated_board() {
        let rows = [
            Link { i: 1, text: "침해대응부 2026-08-14 2 「2026 금융보안 AI 활용 해킹방어」".into(), href: String::new(), js: "moveToBbsDetail(12032)".into(), menu: false },
            Link { i: 2, text: "개인정보보호부 2026-06-23 0 2026년 서울 핀테크 아카데미".into(), href: String::new(), js: "moveToBbsDetail(11979)".into(), menu: false },
        ];
        let menu = [
            Link { i: 3, text: "공지사항".into(), href: String::new(), js: "openSubDetail(66, `BBS` )".into(), menu: false },
            Link { i: 4, text: "입찰공고".into(), href: String::new(), js: "openSubDetail(68, `BBS` )".into(), menu: false },
        ];
        let all: Vec<&Link> = rows.iter().chain(menu.iter()).collect();
        assert_eq!(list_items(&all).len(), 2);
        assert!(has_date("2026.8.4 공지") && has_date("26/08/14") && !has_date("v1.2 버전") && !has_date("전화 02-405-4911"));
    }

    #[test]
    fn institutions() {
        assert!(institution("https://www.fsec.or.kr/bbs/66"));
        assert!(institution("https://www.boho.or.kr/"));
        assert!(!institution("https://www.newstomato.com/ReadNews.aspx?no=1"));
    }

    #[test]
    fn stays_on_site_and_skips_files() {
        let seen = HashSet::new();
        assert!(allowed(&link(0, "a", "https://www.boho.or.kr/kr/x.do"), "boho.or.kr", &seen));
        assert!(allowed(&link(0, "a", "https://sub.boho.or.kr/"), "boho.or.kr", &seen));
        assert!(!allowed(&link(0, "a", "https://knvd.krcert.or.kr"), "boho.or.kr", &seen));
        assert!(!allowed(&link(0, "a", "https://www.boho.or.kr/file/a.hwp"), "boho.or.kr", &seen));
    }
}
