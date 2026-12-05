import { describe, expect, it } from "vitest";
import { parseSongInput } from "./song";

describe("parseSongInput", () => {
  it("description only: the model writes the lyrics", () => {
    expect(parseSongInput("  rainy night ballad  ")).toEqual({ caption: "rainy night ballad", lyrics: "" });
  });
  it("splits at a lyrics line", () => {
    expect(parseSongInput("잔잔한 발라드\n가사:\n[Verse]\n비가 와")).toEqual({ caption: "잔잔한 발라드", lyrics: "[Verse]\n비가 와" });
    expect(parseSongInput("pop\nLyrics: hello")).toEqual({ caption: "pop", lyrics: "hello" });
  });
});
