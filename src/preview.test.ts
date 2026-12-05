import { describe, expect, it } from "vitest";
import { renderMarkdown } from "./markdown";
import { previewDocument } from "./preview";

describe("previewDocument", () => {
  it("runs html pages as they are and wraps fragments", () => {
    const page = "<!DOCTYPE html>\n<html><body><script>x()</script></body></html>";
    expect(previewDocument("html", page)).toBe(page);
    expect(previewDocument("", page)).toBe(page);
    expect(previewDocument("html", "<button>hi</button>")).toContain("<body>\n<button>hi</button>");
  });
  it("wraps svg", () => {
    expect(previewDocument("svg", '<svg viewBox="0 0 1 1"></svg>')).toContain("<body><svg");
    expect(previewDocument("xml", '<?xml version="1.0"?><svg></svg>')).toContain("<svg>");
  });
  it("ignores other code", () => {
    expect(previewDocument("js", "document.body")).toBeNull();
    expect(previewDocument("", "<div>not a page</div>")).toBeNull();
    expect(previewDocument("html", "  ")).toBeNull();
  });
});

describe("run button", () => {
  it("only on finished html blocks", () => {
    expect(renderMarkdown("```html\n<p>a</p>\n```")).toContain('data-run="1"');
    expect(renderMarkdown("```html\n<p>a</p>")).not.toContain("data-run");
    expect(renderMarkdown("```css\na{}\n```")).not.toContain("data-run");
  });
});
