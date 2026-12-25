// Single-key questions that share the terminal with the chat composer.
//
// The previous prompt opened a readline on the same stdin. Closing a readline
// pauses stdin and turns raw mode off, so after one approval the composer was
// left in cooked mode: pastes showed up as literal ^[[200~ text, Enter did not
// submit, and the session looked dead. This prompt never owns the terminal: it
// adds one listener, restores exactly the mode it found, and removes itself.

import { StringDecoder } from "node:string_decoder";
import type { Readable, Writable } from "node:stream";
import type { ToolApprovalChoice, ToolApprovalPrompt } from "../core/tool_approval.js";
import { decodeKey, splitKeys } from "./keys.js";
import { errTheme } from "./theme.js";

export interface KeyPromptIO {
  input?: Readable & { isRaw?: boolean; setRawMode?: (raw: boolean) => unknown };
  output?: Writable;
  signal?: AbortSignal;
  /** Keys count only after this much silence, so text being typed when the
   * question appears can never answer it. */
  quietMs?: number;
  /** The prompt now owns the keyboard; earlier keys belong to the composer. */
  onArmed?: () => void;
  /** Ctrl+C, after the question is declined. The composer handles its own. */
  onInterrupt?: () => void;
}

const DEFAULT_QUIET_MS = 250;

export interface KeyChoice<T> { readonly key: string; readonly value: T; readonly echo: string }

/** Ask one question. Escape, Ctrl+C, abort and a closed stdin give `fallback`;
 * Enter does too when `enterFallback` is set. Pasted text is never an answer. */
export function promptKey<T>(
  question: string,
  choices: readonly KeyChoice<T>[],
  fallback: { value: T; echo: string; enter: boolean },
  io: KeyPromptIO = {},
): Promise<T> {
  const input = io.input ?? process.stdin;
  const output = io.output ?? process.stderr;
  if (io.signal?.aborted) return Promise.resolve(fallback.value);
  const quietMs = io.quietMs ?? DEFAULT_QUIET_MS;
  const wasPaused = input.isPaused();
  let changedRaw = false;
  if (!input.isRaw && input.setRawMode) {
    try { input.setRawMode(true); changedRaw = true; } catch { return Promise.resolve(fallback.value); }
  }
  output.write(question);
  return new Promise<T>((resolve) => {
    const decoder = new StringDecoder("utf8");
    let settled = false;
    let armed = false;
    let pasting = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const finish = (value: T, echo: string): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      input.off("data", onData);
      input.off("end", onEnd);
      io.signal?.removeEventListener("abort", onEnd);
      if (changedRaw) { try { input.setRawMode?.(false); } catch { /* terminal closed */ } }
      if (wasPaused) input.pause();
      output.write(echo + "\n");
      resolve(value);
    };
    const onEnd = (): void => finish(fallback.value, fallback.echo);
    const arm = (): void => { armed = true; io.onArmed?.(); };
    const waitForQuiet = (): void => { clearTimeout(timer); timer = setTimeout(arm, quietMs); };
    const onData = (chunk: Buffer | string): void => {
      const text = typeof chunk === "string" ? chunk : decoder.write(chunk);
      if (text.includes("\x03")) { onEnd(); io.onInterrupt?.(); return; }
      if (!armed) { waitForQuiet(); return; }
      const keys = splitKeys(text).map((seq) => decodeKey(seq));
      for (const key of keys) {
        if (key.kind === "paste-start") { pasting = true; continue; }
        if (key.kind === "paste-end") { pasting = false; continue; }
        if (pasting) continue;
        if (key.kind === "eof" || key.kind === "escape") { onEnd(); return; }
        if (key.kind === "submit" || key.kind === "newline") {
          if (fallback.enter) { onEnd(); return; }
          continue;
        }
        if (key.kind !== "char") continue;
        const match = choices.find((choice) => choice.key === key.value.toLowerCase());
        if (match) { finish(match.value, match.echo); return; }
      }
    };
    input.on("data", onData);
    input.once("end", onEnd);
    io.signal?.addEventListener("abort", onEnd, { once: true });
    if (quietMs <= 0) arm(); else waitForQuiet();
    input.resume();
  });
}

/** y/N. Enter means no. */
export function promptYesNo(question: string, io: KeyPromptIO = {}): Promise<boolean> {
  return promptKey(question, [{ key: "y", value: true, echo: "yes" }, { key: "n", value: false, echo: "no" }],
    { value: false, echo: "no", enter: true }, io);
}

/** The approval card: what will run, then one key. */
export function promptToolApproval(prompt: ToolApprovalPrompt, io: KeyPromptIO = {}): Promise<ToolApprovalChoice> {
  const key = (name: string, text: string): string => `  ${errTheme.cyan(name)} ${text}`;
  const choices: KeyChoice<ToolApprovalChoice>[] = [{ key: "y", value: "once", echo: "yes" }];
  const lines = [key("y", "yes, once")];
  if (prompt.offer) {
    choices.push({ key: "a", value: "session", echo: `always this session: ${prompt.offer.label}` },
      { key: "w", value: "workspace", echo: `always in this workspace: ${prompt.offer.label}` });
    lines.push(key("a", `always this session: ${errTheme.bold(prompt.offer.label)}`), key("w", "always in this workspace"));
  } else if (prompt.risky) {
    lines[0] += errTheme.dim("   (risky, so it is asked every time)");
  }
  choices.push({ key: "n", value: "deny", echo: "no" });
  lines.push(key("n", "no, and say what to do instead"));
  return promptKey(`${prompt.review}${lines.join("\n")}\n${errTheme.cyan("?")} `, choices,
    { value: "deny", echo: "no", enter: false }, io);
}
