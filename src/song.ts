// Music mode input: a description, optionally followed by lyrics.

/// "설명\n가사:\n..." → caption + lyrics. Without a lyrics line the model writes the lyrics.
export function parseSongInput(text: string): { caption: string; lyrics: string } {
  const m = text.match(/^\s*(가사|lyrics)\s*[:：]\s*/im);
  if (!m || m.index === undefined) return { caption: text.trim(), lyrics: "" };
  return { caption: text.slice(0, m.index).trim(), lyrics: text.slice(m.index + m[0].length).trim() };
}
