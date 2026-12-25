// A deliberately small reader for shell commands a model asks to run. It only
// answers "is this a plain list of simple commands, and what are their words?".
// Anything it does not fully understand (expansion, substitution, redirection
// to a file, subshells, newlines) returns null, and null always means "ask".

export interface ShellSegment {
  /** Words after quote removal. */
  readonly words: readonly string[];
  /** Operator before this segment; "" for the first one. */
  readonly operator: "" | "&&" | "||" | ";" | "|";
  /** An unquoted glob or brace is present, so the real words are unknown. */
  readonly glob: boolean;
}

const DISCARD = /^(?:[12&]?>{1,2}[ \t]*\/dev\/null|2>&1)(?=$|[ \t;|&])/;

export function parseSimpleShell(command: string): ShellSegment[] | null {
  const segments: ShellSegment[] = [];
  let words: string[] = [];
  let word: string | null = null;
  let glob = false;
  let operator: ShellSegment["operator"] = "";
  const endWord = (): void => { if (word !== null) words.push(word); word = null; };
  const endSegment = (next: ShellSegment["operator"]): boolean => {
    endWord();
    if (words.length === 0) return false;
    segments.push({ words, operator, glob });
    words = []; glob = false; operator = next;
    return true;
  };
  let i = 0;
  while (i < command.length) {
    const ch = command[i]!;
    if (word === null) {
      const discard = DISCARD.exec(command.slice(i));
      if (discard) { i += discard[0].length; continue; }
    }
    if (ch === " " || ch === "\t") { endWord(); i++; continue; }
    if (ch === "'" || ch === '"') {
      const close = command.indexOf(ch, i + 1);
      if (close < 0) return null;
      const text = command.slice(i + 1, close);
      if (/[\x00-\x1f\x7f]/.test(text) || (ch === '"' && /[$`\\!]/.test(text))) return null;
      word = (word ?? "") + text;
      i = close + 1;
      continue;
    }
    if (ch === "&" || ch === "|" || ch === ";") {
      const two = command.slice(i, i + 2);
      const op = two === "&&" || two === "||" ? two : ch === "&" ? null : ch as ";" | "|";
      if (op === null || !endSegment(op)) return null;
      i += op.length;
      continue;
    }
    if (/[\\$`(){}<>~#!\x00-\x1f\x7f\u2028\u2029]/.test(ch) || /\p{Cf}/u.test(ch)) return null;
    if (ch === "*" || ch === "?" || ch === "[" || ch === "]") glob = true;
    word = (word ?? "") + ch;
    i++;
  }
  return endSegment("") ? segments : null;
}
