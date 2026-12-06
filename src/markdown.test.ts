import { describe, expect, it } from "vitest";
import { linkCitations, renderMarkdown } from "./markdown";

describe("renderMarkdown", () => {
  it("escapes html from the model", () => {
    const out = renderMarkdown('<img src=x onerror="alert(1)"> <script>x</script>');
    expect(out).not.toContain("<img");
    expect(out).not.toContain("<script");
    expect(out).toContain("&lt;img");
  });
  it("renders code fences, also unclosed while streaming", () => {
    expect(renderMarkdown("```rust\nfn a() {}\n```")).toContain('<pre><code>fn a() {}</code></pre>');
    expect(renderMarkdown("```py\nprint(1)")).toContain("print(1)");
    expect(renderMarkdown("```\n<b>\n```")).toContain("&lt;b&gt;");
  });
  it("inline formatting", () => {
    const out = renderMarkdown("**굵게** *기울임* `x<y` [링크](https://a.b/c)");
    expect(out).toContain("<strong>굵게</strong>");
    expect(out).toContain("<em>기울임</em>");
    expect(out).toContain("<code>x&lt;y</code>");
    expect(out).toContain('<a href="https://a.b/c" data-ext="1">링크</a>');
  });
  it("only http links", () => {
    expect(renderMarkdown("[x](javascript:alert(1))")).not.toContain("<a");
  });
  it("lists, headings, tables", () => {
    const out = renderMarkdown("# 제목\n\n- a\n- b\n  - c\n\n1. one\n2. two\n\n| a | b |\n|---|---|\n| 1 | 2 |");
    expect(out).toContain("<h1>제목</h1>");
    expect(out).toContain("<ul><li>a</li><li>b<ul><li>c</li></ul></li></ul>");
    expect(out).toContain("<ol><li>one</li><li>two</li></ol>");
    expect(out).toContain("<td>1</td><td>2</td>");
  });
  it("snake_case words are not italic", () => {
    expect(renderMarkdown("my_var_name")).not.toContain("<em>");
  });
});

describe("linkCitations", () => {
  const src = [{ title: "A", url: "https://a.example/?x=1&y=2" }];
  it("links known numbers outside code", () => {
    const html = linkCitations("<p>사실이다 [1] 그리고 [3]</p><pre><code>arr[1]</code></pre>", src);
    expect(html).toBe('<p>사실이다 <a class="cite" href="https://a.example/?x=1&amp;y=2" data-ext="1" title="A">[1]</a> 그리고 [3]</p><pre><code>arr[1]</code></pre>');
  });
});
