// Small Markdown renderer for model output.
// Everything is HTML-escaped first, so model output can never inject markup or script into the
// app (the webview can call the backend). Supports what chat answers use: fenced code, inline
// code, headings, lists, quotes, tables, bold/italic/strike, links, horizontal rules.

import { previewDocument } from "./preview";

export function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function inline(src: string): string {
  // Pull inline code out first so its content is not formatted.
  const codes: string[] = [];
  let s = src.replace(/`([^`\n]+)`/g, (_, c: string) => {
    codes.push(`<code>${escapeHtml(c)}</code>`);
    return `\u0000${codes.length - 1}\u0000`;
  });
  s = escapeHtml(s);
  s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, t: string, u: string) => `<a href="${u}" data-ext="1">${t}</a>`);
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+[^\s<).,;:!?'"])/g, (_, p: string, u: string) => `${p}<a href="${u}" data-ext="1">${u}</a>`);
  s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/__([^_\n]+?)__/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\w)/g, "$1<em>$2</em>");
  s = s.replace(/(^|[^_\w])_([^_\s][^_\n]*?)_(?!\w)/g, "$1<em>$2</em>");
  s = s.replace(/~~([^~\n]+?)~~/g, "<del>$1</del>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i: string) => codes[Number(i)]);
}

/// `closed`: the fence has ended. Only then does an HTML/SVG block get a run button (a page cut
/// off mid-stream is not worth running).
function codeBlock(lang: string, code: string, closed: boolean): string {
  const l = escapeHtml(lang.trim().split(/\s/)[0] || "");
  const run = closed && previewDocument(lang, code) !== null ? `<button class="copy run" data-run="1" title="미리보기 창에서 실행">▶ 실행</button>` : "";
  return `<div class="code" data-lang="${l}"><div class="code-head"><span>${l || "code"}</span><span class="code-actions">${run}<button class="copy" data-copy="1">복사</button></span></div><pre><code>${escapeHtml(code)}</code></pre></div>`;
}

const TABLE_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

function cells(row: string): string[] {
  let r = row.trim();
  if (r.startsWith("|")) r = r.slice(1);
  if (r.endsWith("|")) r = r.slice(0, -1);
  return r.split("|").map((c) => c.trim());
}

function blocks(text: string): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }
    let m: RegExpMatchArray | null;
    if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
      const n = m[1].length;
      out.push(`<h${n}>${inline(m[2])}</h${n}>`);
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.push("<hr>");
      i++;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1])) {
      const head = cells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(cells(lines[i++]));
      out.push(
        `<div class="table"><table><thead><tr>${head.map((h) => `<th>${inline(h)}</th>`).join("")}</tr></thead><tbody>` +
          rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("") +
          "</tbody></table></div>",
      );
      continue;
    }
    if (/^\s*>/.test(line)) {
      const q: string[] = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) q.push(lines[i++].replace(/^\s*>\s?/, ""));
      out.push(`<blockquote>${blocks(q.join("\n"))}</blockquote>`);
      continue;
    }
    const listRe = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
    if (listRe.test(line)) {
      out.push(list(lines, i, (next) => (i = next)));
      continue;
    }
    const para: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,6})\s/.test(lines[i]) &&
      !listRe.test(lines[i]) &&
      !/^\s*>/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1]))
    ) {
      para.push(lines[i++]);
    }
    if (para.length === 0) {
      out.push(`<p>${inline(lines[i++])}</p>`);
    } else {
      out.push(`<p>${para.map(inline).join("<br>")}</p>`);
    }
  }
  return out.join("");
}

/// Nested lists by indentation. Calls `advance` with the index after the list.
function list(lines: string[], start: number, advance: (i: number) => void): string {
  const re = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
  const first = lines[start].match(re)!;
  const indent = first[1].length;
  const ordered = /\d/.test(first[2]);
  const startNum = ordered ? parseInt(first[2], 10) : 1;
  const items: string[] = [];
  let i = start;
  while (i < lines.length) {
    const m = lines[i].match(re);
    if (m && m[1].length === indent && /\d/.test(m[2]) === ordered) {
      let body = m[3];
      i++;
      // Continuation lines and nested lists.
      const sub: string[] = [];
      while (i < lines.length && lines[i].trim() && !(lines[i].match(re) && lines[i].match(re)![1].length <= indent)) {
        sub.push(lines[i++]);
      }
      let inner = inline(body);
      if (sub.length) {
        const nested = sub.findIndex((l) => re.test(l));
        const cont = nested === -1 ? sub : sub.slice(0, nested);
        if (cont.length) inner += "<br>" + cont.map((l) => inline(l.trim())).join("<br>");
        if (nested !== -1) {
          const rest = sub.slice(nested);
          inner += list(rest, 0, () => {});
        }
      }
      items.push(`<li>${inner}</li>`);
      // A blank line between items keeps the same list.
      if (i < lines.length && !lines[i].trim() && i + 1 < lines.length) {
        const n = lines[i + 1].match(re);
        if (n && n[1].length === indent && /\d/.test(n[2]) === ordered) i++;
      }
    } else break;
  }
  advance(i);
  const tag = ordered ? "ol" : "ul";
  const startAttr = ordered && startNum !== 1 ? ` start="${startNum}"` : "";
  return `<${tag}${startAttr}>${items.join("")}</${tag}>`;
}

export function renderMarkdown(src: string): string {
  const out: string[] = [];
  const fence = /^(\s*)(```|~~~)(.*)$/;
  const lines = src.split("\n");
  let text: string[] = [];
  let i = 0;
  while (i < lines.length) {
    const m = lines[i].match(fence);
    if (!m) {
      text.push(lines[i++]);
      continue;
    }
    out.push(blocks(text.join("\n")));
    text = [];
    const mark = m[2];
    const lang = m[3];
    i++;
    const code: string[] = [];
    // An unclosed fence (still streaming) runs to the end.
    while (i < lines.length && !lines[i].trim().startsWith(mark)) code.push(lines[i++]);
    const closed = i < lines.length;
    i++;
    out.push(codeBlock(lang, code.join("\n"), closed));
  }
  out.push(blocks(text.join("\n")));
  return out.join("");
}

/// Turns the model's "[1]" citations into links to the numbered sources (outside code).
export function linkCitations(html: string, sources: { title: string; url: string }[]): string {
  return html
    .split(/(<pre[\s\S]*?<\/pre>|<code>[\s\S]*?<\/code>|<a [\s\S]*?<\/a>)/)
    .map((part, i) =>
      i % 2 === 1
        ? part
        : part.replace(/\[(\d{1,2})\]/g, (all, n: string) => {
            const s = sources[Number(n) - 1];
            return s ? `<a class="cite" href="${escapeHtml(s.url)}" data-ext="1" title="${escapeHtml(s.title)}">[${n}]</a>` : all;
          }),
    )
    .join("");
}
