// Memory for the local chat. Each turn builds a fresh OllamaBrain; without this
// every message started from nothing, and a turn that failed after ten tool
// calls took all of its work with it.

import { join } from "node:path";
import { homedir } from "node:os";
import { readdirSync, rmSync } from "node:fs";
import { atomicWriteFile, readJsonFile } from "./durable_store.js";
import { historyEnabled } from "./history_store.js";
import type { ChatMessage } from "./ollama.js";
import { redactSecrets } from "./redaction.js";
import { workspaceFingerprint } from "./workspace_scope.js";

/** Used until Ollama reports the loaded window. */
export const ASSUMED_CONTEXT_TOKENS = 16_384;
const MAX_SAVED_BYTES = 4 * 1024 * 1024;

/** Conservative: code averages a little over three bytes per token. */
export function estimateTokens(text: string): number {
  return Math.ceil(Buffer.byteLength(text, "utf8") / 3.2);
}

function messageTokens(message: ChatMessage): number {
  return 8 + estimateTokens(message.content) + (message.tool_calls ? estimateTokens(JSON.stringify(message.tool_calls)) : 0);
}

function redactArguments(raw: string): string {
  try {
    const args = JSON.parse(raw) as Record<string, unknown>;
    for (const [name, value] of Object.entries(args)) if (typeof value === "string") args[name] = redactSecrets(value);
    return JSON.stringify(args);
  } catch { return "{}"; }
}

const TRIM_NOTE = "\n[older output trimmed to fit the context window; run the tool again if you need it]";
const KEEP_CHARS = 240;

function trimArguments(raw: string): string {
  try {
    const args = JSON.parse(raw) as Record<string, unknown>;
    for (const [name, value] of Object.entries(args)) {
      if (typeof value === "string" && value.length > 2 * KEEP_CHARS) args[name] = value.slice(0, KEEP_CHARS) + " [trimmed]";
    }
    return JSON.stringify(args);
  } catch { return "{}"; }
}

/**
 * Shrink `messages` in place until they fit, oldest and bulkiest first, never
 * the system message, the current task, or the latest exchange. It cuts well
 * below the limit because every cut makes Ollama re-read the prompt.
 */
export function fitContext(
  messages: ChatMessage[],
  task: ChatMessage | null,
  windowTokens: number,
): { outputs: number; turns: number } | null {
  const limit = Math.max(1_024, Math.floor(windowTokens * 0.8)); // the rest is for the reply
  let total = messages.reduce((sum, message) => sum + messageTokens(message), 0);
  if (total <= limit) return null;
  const target = Math.floor(limit * 0.6);
  let outputs = 0;
  let turns = 0;
  const shrink = (keepLast: number): void => {
    for (let i = 1; i < messages.length - keepLast && total > target; i++) {
      const message = messages[i]!;
      if (message === task) continue;
      let next = message;
      if (message.role === "tool" && message.content.length > 2 * KEEP_CHARS) {
        next = { ...message, content: message.content.slice(0, KEEP_CHARS) + TRIM_NOTE };
      } else if (message.tool_calls && JSON.stringify(message.tool_calls).length > 4 * KEEP_CHARS) {
        next = { ...message, tool_calls: message.tool_calls.map((call) => ({
          ...call, function: { ...call.function, arguments: trimArguments(call.function.arguments) } })) };
      }
      if (next === message) continue;
      total += messageTokens(next) - messageTokens(message);
      messages[i] = next;
      outputs++;
    }
  };
  shrink(6);
  // Whole earlier turns, oldest first: a user message up to the next one.
  while (total > target) {
    const taskAt = task ? messages.indexOf(task) : -1;
    if (taskAt <= 1) break;
    let end = 2;
    while (end < taskAt && messages[end]!.role !== "user") end++;
    total -= messages.splice(1, end - 1).reduce((sum, message) => sum + messageTokens(message), 0);
    turns++;
  }
  if (total > limit) shrink(1);
  return outputs || turns ? { outputs, turns } : null;
}

interface SavedChat { version: 1; savedAt: string; model: string; messages: ChatMessage[] }

function isMessage(value: unknown): value is ChatMessage {
  const message = value as ChatMessage | null;
  return typeof message === "object" && message !== null && typeof message.content === "string"
    && (message.role === "user" || message.role === "assistant" || message.role === "tool")
    && (message.tool_calls === undefined || (Array.isArray(message.tool_calls)
      && message.tool_calls.every((call) => typeof call?.id === "string" && typeof call.function?.name === "string" && typeof call.function.arguments === "string")));
}

const KEEP_CHATS = 20;

export function chatsDir(cwd: string): string {
  return join(homedir(), ".aether-agent", "chats", workspaceFingerprint(cwd));
}

export interface SavedChatSummary { file: string; savedAt: Date; turns: number; model: string; title: string }

/** `dir` null keeps the conversation in memory only (pipes, embeds). */
export class LocalConversation {
  private messages: ChatMessage[] = [];
  private sequence = 0;
  private file: string | null = null;
  private model = "";

  constructor(private readonly dir: string | null) {}

  get history(): readonly ChatMessage[] { return this.messages; }
  get turns(): number { return this.messages.filter((message) => message.role === "user").length; }

  /** Keep one finished, failed or interrupted turn. `prompt` is what the user
   * typed, without the rules and skills that are added again every turn;
   * `history` is the earlier part as the run left it, trims included. */
  record(prompt: string, history: readonly ChatMessage[], transcript: readonly ChatMessage[], ending: "done" | "interrupted" | "failed", model: string): void {
    this.messages = [...history];
    // Nothing happened yet: a failed prompt goes back to the composer for a
    // retry. An interrupted one does not, so it is remembered here.
    if (ending === "failed" && transcript.length === 0) return;
    const turn: ChatMessage[] = [{ role: "user", content: prompt }, ...transcript];
    // Every tool call needs an answer or the next request is invalid.
    const answered = new Set(transcript.flatMap((message) => message.tool_call_id ?? []));
    for (const call of transcript.flatMap((message) => message.tool_calls ?? [])) {
      if (!answered.has(call.id)) turn.push({ role: "tool", tool_call_id: call.id, name: call.function.name, content: `[no result: the turn was ${ending}]` });
    }
    if (turn.at(-1)!.role !== "assistant") turn.push({ role: "assistant", content: `[This turn was ${ending} before a final answer.]` });
    // Ids restart in every run; keep them unique across the conversation.
    this.sequence += 1;
    const prefix = `t${Date.now().toString(36)}${this.sequence}-`;
    this.messages.push(...turn.map((message) => ({
      ...message,
      ...(message.tool_call_id ? { tool_call_id: prefix + message.tool_call_id } : {}),
      ...(message.tool_calls ? { tool_calls: message.tool_calls.map((call) => ({ ...call, id: prefix + call.id })) } : {}),
    })));
    this.model = model;
    this.save(model);
  }

  /** Tell the model about something that happened after its last answer. */
  note(text: string): void {
    const last = this.messages.at(-1);
    if (!last || last.role !== "assistant") return;
    this.messages[this.messages.length - 1] = { ...last, content: `${last.content}\n[${text}]`.trimStart() };
    this.save(this.model);
  }

  /** Start over. The saved copy of the old chat stays available to resume. */
  clear(): void { this.messages = []; this.file = null; }

  /** Chats saved for this workspace, newest first, without the current one. */
  saved(): SavedChatSummary[] {
    if (!this.dir || !historyEnabled()) return [];
    return this.files().filter((file) => file !== this.file).reverse().flatMap((file) => {
      const data = this.load(file);
      if (!data) return [];
      const prompts = data.messages.filter((message) => message.role === "user");
      return [{ file, savedAt: new Date(data.savedAt), turns: prompts.length, model: data.model, title: prompts[0]?.content ?? "" }];
    });
  }

  resume(file: string): boolean {
    const data = this.load(file);
    if (!data) return false;
    this.messages = data.messages;
    this.file = file;
    this.model = data.model;
    return true;
  }

  /** The last few exchanges, for showing where a resumed chat left off. */
  tail(): { prompt: string; answer: string } | null {
    const prompt = this.messages.filter((message) => message.role === "user").at(-1)?.content;
    const answer = this.messages.filter((message) => message.role === "assistant" && message.content).at(-1)?.content;
    return prompt === undefined ? null : { prompt, answer: answer ?? "" };
  }

  /** Oldest first: names start with the time the chat began. */
  private files(): string[] {
    try { return readdirSync(this.dir!).filter((name) => /^[\w-]+\.json$/.test(name)).sort(); } catch { return []; }
  }

  private load(file: string): SavedChat | null {
    if (!this.dir) return null;
    const read = readJsonFile<SavedChat>(join(this.dir, file));
    if (!read.ok) return null;
    const data = read.value;
    return data?.version === 1 && Array.isArray(data.messages) && data.messages.length > 0 && data.messages.every(isMessage)
      && !Number.isNaN(Date.parse(data.savedAt)) ? { ...data, model: String(data.model) } : null;
  }

  private save(model: string): void {
    if (!this.dir || !historyEnabled()) return;
    this.file ??= `${new Date().toISOString().replace(/[:.]/g, "-")}-${process.pid}.json`;
    const redact = (message: ChatMessage): ChatMessage => ({
      ...message, content: redactSecrets(message.content),
      ...(message.tool_calls ? { tool_calls: message.tool_calls.map((call) => ({
        ...call, function: { ...call.function, arguments: redactArguments(call.function.arguments) } })) } : {}),
    });
    const data: SavedChat = { version: 1, savedAt: new Date().toISOString(), model, messages: this.messages.map(redact) };
    const text = JSON.stringify(data);
    if (Buffer.byteLength(text, "utf8") > MAX_SAVED_BYTES) return;
    try {
      atomicWriteFile(join(this.dir, this.file), text);
      for (const old of this.files().slice(0, -KEEP_CHATS)) rmSync(join(this.dir, old), { force: true });
    } catch { /* a full disk never breaks the chat */ }
  }
}
