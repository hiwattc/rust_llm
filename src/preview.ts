// Which code blocks can run in the preview pane, and the page each one becomes.

const HTML_LANGS = new Set(["html", "htm", "xhtml"]);

/// A full page for the preview pane, or null if this code block is not something to run.
export function previewDocument(lang: string, code: string): string | null {
  const l = lang.trim().split(/\s/)[0].toLowerCase();
  const src = code.trim();
  if (!src) return null;
  const looksHtml = /^(<!doctype html|<html[\s>])/i.test(src);
  const looksSvg = /^(<\?xml[^>]*>\s*)?<svg[\s>]/i.test(src);
  if (l === "svg" || ((l === "xml" || l === "") && looksSvg)) {
    return (
      '<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;height:100%}' +
      "body{display:grid;place-items:center}svg{max-width:100%;max-height:100vh}</style></head><body>" +
      src +
      "</body></html>"
    );
  }
  if (HTML_LANGS.has(l) || ((l === "" || l === "xml") && looksHtml)) {
    // A fragment (no <html>/<body>) gets a minimal page around it.
    if (looksHtml || /<body[\s>]/i.test(src)) return src;
    return `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head><body>\n${src}\n</body></html>`;
  }
  return null;
}
