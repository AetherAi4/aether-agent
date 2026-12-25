// Direct Ollama client (OpenAI-compatible /v1/chat/completions, stream:false).
//
// This is the inference seam for the LOCAL brain when it runs entirely in TS
// (no Python). It mirrors the spirit of the sibling aether_agent reference:
//  - per-model sampling (profiles.py): coder models want low-temp determinism;
//    the Gemma family wants Google's sampling (temp 1.0 / top_k 64 / top_p 0.95).
//  - tool-call RECOVERY (toolparse.py): many small local models emit the tool
//    call as JSON TEXT in `content` instead of the structured `tool_calls` field.
//    extractToolCalls() recovers them so the loop never stalls on "no call".
//  - clear, actionable errors when Ollama is down or the model is not pulled.
//
// No new deps: Node's global fetch only.

export const DEFAULT_OLLAMA_HOST = "http://localhost:11434";
export const DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b";
const DEFAULT_TIMEOUT_MS = 600_000;

// --- wire types (OpenAI-compatible) ----------------------------------------
export interface ToolFunction {
  readonly name: string;
  /** JSON STRING (the OpenAI tool_call contract; the caller json-parses it). */
  readonly arguments: string;
}

export interface ToolCall {
  readonly id: string;
  readonly type: "function";
  readonly function: ToolFunction;
}

export type ChatRole = "system" | "user" | "assistant" | "tool";

export interface ChatMessage {
  readonly role: ChatRole;
  readonly content: string;
  /** present on assistant turns that called tools (or recovered from content). */
  readonly tool_calls?: readonly ToolCall[];
  /** present on role:"tool" replies — correlates to a tool_call id. */
  readonly tool_call_id?: string;
  readonly name?: string;
}

/** A tool advertised to the model (OpenAI function-tool schema, opaque here). */
export interface ToolSchema {
  readonly type: "function";
  readonly function: {
    readonly name: string;
    readonly description?: string;
    readonly parameters?: Record<string, unknown>;
  };
}

export interface Sampling {
  readonly temperature: number;
  readonly top_p: number;
  readonly top_k: number;
}

export interface ChatOptions {
  readonly host?: string;
  readonly model?: string;
  readonly tools?: readonly ToolSchema[];
  /** Explicit temperature override; wins over the per-model profile default. */
  readonly temperature?: number;
  /** Longest silence tolerated: the whole request, or between streamed chunks. */
  readonly timeoutMs?: number;
  /** Cancels the HTTP request, so Ollama stops generating too. */
  readonly signal?: AbortSignal;
  /** Stream the reply and report each piece as it arrives. */
  readonly onDelta?: (delta: ChatDelta) => void;
}

export interface ChatDelta {
  readonly text: string;
  /** Model reasoning, which is progress but never part of the answer. */
  readonly reasoning: string;
}

export interface ChatReply {
  readonly role: ChatRole;
  readonly content: string;
  readonly tool_calls?: readonly ToolCall[];
  /** The reply hit the token or context limit, so it stops mid-thought. */
  readonly truncated?: boolean;
  /** Tokens the server counted, when it reported them. */
  readonly usage?: { readonly prompt: number; readonly completion: number };
}

// --- per-model sampling (port of profiles.py spirit) ------------------------
interface Profile {
  readonly match: string; // lowercased substring that selects this profile
  readonly sampling: Sampling;
}

// Order matters: first substring match wins. Specific before generic.
const PROFILES: readonly Profile[] = [
  { match: "gemma", sampling: { temperature: 1.0, top_p: 0.95, top_k: 64 } },
  { match: "qwen", sampling: { temperature: 0.2, top_p: 0.9, top_k: 40 } },
  { match: "devstral", sampling: { temperature: 0.2, top_p: 0.9, top_k: 40 } },
  { match: "deepseek", sampling: { temperature: 0.3, top_p: 0.95, top_k: 40 } },
  { match: "coder", sampling: { temperature: 0.2, top_p: 0.9, top_k: 40 } },
];

// Safe default for an unknown tag: deterministic, like Qwen coding.
const DEFAULT_SAMPLING: Sampling = { temperature: 0.2, top_p: 0.9, top_k: 40 };

// --- host normalization ------------------------------------------------------
// Ollama's own convention for OLLAMA_HOST is a scheme-LESS host:port — that is
// exactly what `ollama serve` prints and binds ("127.0.0.1:11434", "0.0.0.0:11434").
// Concatenating "/v1/chat/completions" onto that produces a string fetch() cannot
// parse, so every local turn died with "Failed to parse URL" and an error hint
// telling the user to set the very variable they had just set. Normalize once,
// here, and route every call site through it.

/** Matches an explicit `scheme://` prefix (http, https, or anything else). */
const SCHEME_RE = /^[a-z][a-z0-9+.-]*:\/\//i;

/**
 * Canonicalize an Ollama base URL. Accepts every form users actually type:
 *   `127.0.0.1:11434` · `localhost:11434` · `0.0.0.0:11434` ·
 *   `http://localhost:11434` · `https://ollama.example.com` ·
 *   `http://localhost:11434/` (trailing slashes stripped) · `` (→ default).
 *
 * A bare `0.0.0.0` is a *bind* address, not a *connect* address, so it maps to
 * `127.0.0.1` for the client side. Throws an Error naming the offending value
 * when the result still will not parse.
 */
export function normalizeOllamaHost(raw?: string | null): string {
  const trimmed = (raw ?? "").trim();
  if (trimmed === "") return DEFAULT_OLLAMA_HOST;

  const candidate = SCHEME_RE.test(trimmed) ? trimmed : `http://${trimmed}`;
  let url: URL;
  try {
    url = new URL(candidate);
  } catch {
    throw new Error(
      `Invalid Ollama host ${JSON.stringify(trimmed)}. Use 'host:port' (e.g. 127.0.0.1:11434) ` +
        `or a full URL (e.g. http://localhost:11434).`,
    );
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(
      `Invalid Ollama host ${JSON.stringify(trimmed)}: unsupported scheme '${url.protocol.replace(/:$/, "")}'. ` +
        `Ollama speaks http (or https behind a proxy).`,
    );
  }
  if (url.hostname === "") {
    throw new Error(
      `Invalid Ollama host ${JSON.stringify(trimmed)}: no hostname. Use 'host:port' (e.g. 127.0.0.1:11434).`,
    );
  }
  // 0.0.0.0 / :: mean "bind every interface"; you cannot connect to them portably.
  if (url.hostname === "0.0.0.0") url.hostname = "127.0.0.1";
  else if (url.hostname === "[::]") url.hostname = "[::1]";

  const path = url.pathname.replace(/\/+$/, "");
  return `${url.protocol}//${url.host}${path}`;
}

/** The sampling knobs for a model tag (first substring match; safe default). */
export function samplingFor(model: string): Sampling {
  const low = (model || "").toLowerCase();
  for (const p of PROFILES) {
    if (low.includes(p.match)) return p.sampling;
  }
  return DEFAULT_SAMPLING;
}

// --- tool-call recovery from content (port of toolparse.py) -----------------
/** Every top-level balanced {...} substring (string/escape aware). */
function balancedJsonObjects(text: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let start = -1;
  let inStr = false;
  let esc = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') inStr = true;
    else if (ch === "{") {
      if (depth === 0) start = i;
      depth += 1;
    } else if (ch === "}") {
      if (depth > 0) {
        depth -= 1;
        if (depth === 0 && start >= 0) {
          out.push(text.slice(start, i + 1));
          start = -1;
        }
      }
    }
  }
  return out;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Normalize a parsed object to {name, args} if it looks like a tool call. */
function asCall(input: unknown): { name: string; args: Record<string, unknown> } | null {
  let obj = input;
  if (isRecord(obj) && isRecord(obj["tool_call"])) obj = obj["tool_call"];
  if (isRecord(obj) && isRecord(obj["function"])) obj = obj["function"];
  if (!isRecord(obj)) return null;
  const name = obj["name"];
  if (typeof name !== "string" || !name) return null;
  if (!("arguments" in obj) && !("parameters" in obj)) return null;
  let raw: unknown = "arguments" in obj ? obj["arguments"] : obj["parameters"];
  if (typeof raw === "string") {
    try {
      raw = JSON.parse(raw);
    } catch {
      raw = {};
    }
  }
  const args = isRecord(raw) ? raw : {};
  return { name, args };
}

/** Pull the most-likely JSON-bearing fragments, best signal first. */
function candidates(content: string): string[] {
  const frags: string[] = [];
  const tag = /<tool_call>\s*(\{[\s\S]*?\})\s*<\/tool_call>/g;
  for (const m of content.matchAll(tag)) if (m[1]) frags.push(m[1]);
  const fence = /```(?:json|tool_code)?\s*(\{[\s\S]*?\})\s*```/g;
  for (const m of content.matchAll(fence)) if (m[1]) frags.push(m[1]);
  frags.push(...balancedJsonObjects(content));
  return frags;
}

/**
 * Qwen's own tool-call form, which servers normally parse and sometimes leave in
 * the text: `<function=NAME><parameter=KEY>value</parameter>…</function>`.
 * Values are raw text. Only whole calls outside code fences are taken, and a
 * value keeps its spelling except where the tool declares an integer.
 */
function nativeCalls(content: string, tools: readonly ToolSchema[]): { name: string; args: Record<string, unknown> }[] {
  const out: { name: string; args: Record<string, unknown> }[] = [];
  let fenced = false;
  let after = 0;
  for (const match of content.matchAll(/<function=([A-Za-z_][\w-]*)>([\s\S]*?)<\/function>/g)) {
    // Fences are counted between calls only: one inside a parameter is file content.
    if ((content.slice(after, match.index).match(/^\s*```/gm)?.length ?? 0) % 2 === 1) fenced = !fenced;
    after = match.index + match[0].length;
    if (fenced) continue;
    const schema = tools.find((tool) => tool.function.name === match[1]);
    if (!schema) continue;
    const properties = isRecord(schema.function.parameters?.["properties"]) ? schema.function.parameters["properties"] : {};
    const args: Record<string, unknown> = {};
    for (const part of match[2]!.matchAll(/<parameter=([A-Za-z_]\w*)>([\s\S]*?)<\/parameter>/g)) {
      // The format puts one newline after the opening tag and one before the closing.
      const value = part[2]!.replace(/^\r?\n/, "").replace(/\r?\n$/, "");
      const spec = properties[part[1]!];
      args[part[1]!] = isRecord(spec) && spec["type"] === "integer" && /^\s*-?\d+\s*$/.test(value) ? Number(value) : value;
    }
    out.push({ name: match[1]!, args });
  }
  return out;
}

/**
 * Recover OpenAI-shaped tool_calls from message content. Empty if none.
 * Qwen's native form counts only for a name in `tools`, the tools on offer.
 * Deduplicates identical (name,args) and assigns stable ids call-1, call-2, …
 * `arguments` is a JSON STRING (matches the OpenAI tool_call contract).
 */
export function extractToolCalls(content: string | null | undefined, tools: readonly ToolSchema[] = []): ToolCall[] {
  if (!content) return [];
  const seen = new Set<string>();
  const calls: ToolCall[] = [];
  const found = nativeCalls(content, tools);
  // JSON inside a native call's parameter is that call's data, not another call.
  if (found.length === 0) {
    for (const frag of candidates(content)) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(frag);
      } catch {
        continue;
      }
      const nc = asCall(parsed);
      if (nc) found.push(nc);
    }
  }
  for (const nc of found) {
    const key = nc.name + " " + stableStringify(nc.args);
    if (seen.has(key)) continue;
    seen.add(key);
    calls.push({
      id: `call-${calls.length + 1}`,
      type: "function",
      function: { name: nc.name, arguments: JSON.stringify(nc.args) },
    });
  }
  return calls;
}

/** Deterministic JSON (sorted keys) for dedupe — mirrors json.dumps(sort_keys). */
function stableStringify(value: unknown): string {
  if (Array.isArray(value)) return "[" + value.map(stableStringify).join(",") + "]";
  if (isRecord(value)) {
    const keys = Object.keys(value).sort();
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + stableStringify(value[k])).join(",") + "}";
  }
  return JSON.stringify(value);
}

// --- response normalization -------------------------------------------------
function normalizeToolCalls(raw: unknown): ToolCall[] {
  if (!Array.isArray(raw)) return [];
  const out: ToolCall[] = [];
  for (let i = 0; i < raw.length; i += 1) {
    const c = raw[i];
    if (!isRecord(c)) continue;
    const fn = c["function"];
    if (!isRecord(fn) || typeof fn["name"] !== "string") continue;
    const argsRaw = fn["arguments"];
    const args = typeof argsRaw === "string" ? argsRaw : JSON.stringify(argsRaw ?? {});
    const id = typeof c["id"] === "string" && c["id"] ? c["id"] : `call-${i + 1}`;
    out.push({ id, type: "function", function: { name: fn["name"], arguments: args } });
  }
  return out;
}

// --- the client -------------------------------------------------------------
function usageOf(raw: unknown): ChatReply["usage"] {
  if (!isRecord(raw)) return undefined;
  const prompt = Number(raw["prompt_tokens"]);
  const completion = Number(raw["completion_tokens"]);
  return Number.isFinite(prompt) && Number.isFinite(completion) ? { prompt, completion } : undefined;
}

/** Fold an OpenAI-style SSE body into one message. */
async function readStream(
  body: ReadableStream<Uint8Array>,
  onChunk: () => void,
  onDelta: (delta: ChatDelta) => void,
): Promise<{ content: string; toolCalls: unknown[]; truncated: boolean; usage: ChatReply["usage"] }> {
  const decoder = new TextDecoder();
  const calls: { index: number; id: string; name: string; args: string }[] = [];
  let content = "";
  let usage: ChatReply["usage"];
  let pending = "";
  let finished = false;
  let truncated = false;
  const line = (raw: string): void => {
    if (!raw.startsWith("data:")) return;
    const data = raw.slice(5).trim();
    if (data === "[DONE]") { finished = true; return; }
    let frame: unknown;
    try { frame = JSON.parse(data); } catch { return; }
    if (!isRecord(frame)) return;
    if (frame["error"]) {
      const error = frame["error"];
      const text = String(isRecord(error) ? error["message"] : error);
      throw new Error(`Ollama stream failed: ${text.slice(0, 300)}${errorHint(text)}`);
    }
    usage = usageOf(frame["usage"]) ?? usage;
    const choices = frame["choices"];
    const choice = Array.isArray(choices) && isRecord(choices[0]) ? choices[0] : {};
    if (choice["finish_reason"]) finished = true;
    if (choice["finish_reason"] === "length") truncated = true;
    const delta = isRecord(choice["delta"]) ? choice["delta"] : {};
    const text = typeof delta["content"] === "string" ? delta["content"] : "";
    const reasoning = typeof delta["reasoning"] === "string" ? delta["reasoning"]
      : typeof delta["reasoning_content"] === "string" ? delta["reasoning_content"] : "";
    for (const part of Array.isArray(delta["tool_calls"]) ? delta["tool_calls"] : []) {
      if (!isRecord(part)) continue;
      const fn = isRecord(part["function"]) ? part["function"] : {};
      const index = typeof part["index"] === "number" ? part["index"] : calls.length;
      const id = typeof part["id"] === "string" ? part["id"] : "";
      const args = typeof fn["arguments"] === "string" ? fn["arguments"] : fn["arguments"] ? JSON.stringify(fn["arguments"]) : "";
      // Some servers reuse index 0 for every call; a new id is a new call.
      const known = calls.filter((call) => call.index === index && (!id || call.id === id)).at(-1);
      if (known) { known.args += args; if (typeof fn["name"] === "string" && !known.name) known.name = fn["name"]; }
      else calls.push({ index, id, name: typeof fn["name"] === "string" ? fn["name"] : "", args });
    }
    content += text;
    if (text || reasoning) onDelta({ text, reasoning });
  };
  for await (const chunk of body as unknown as AsyncIterable<Uint8Array>) {
    onChunk();
    pending += decoder.decode(chunk, { stream: true });
    const lines = pending.split(/\r?\n/);
    pending = lines.pop() ?? "";
    for (const entry of lines) line(entry);
  }
  if (pending) line(pending);
  // A connection cut mid-answer must not pass for a finished one.
  if (!finished) throw new Error("Ollama closed the stream before the reply was complete.");
  return { content, usage, truncated, toolCalls: calls.map((call) => ({ id: call.id, function: { name: call.name, arguments: call.args } })) };
}

/** What to do about a server error, when the text says what went wrong. */
function errorHint(text: string): string {
  if (/exceed\w*.{0,40}context|context.{0,40}exceed/i.test(text)) {
    return " The conversation no longer fits the model's context window. Start a new chat, or load the model with a larger window.";
  }
  if (/out of memory|requires more system memory|unable to allocate|failed to allocate|CUDA error/i.test(text)) {
    return " The model did not fit in memory. Unload other models ('ollama ps', then 'ollama stop <model>'), " +
      "use a smaller context window, or pick a smaller model.";
  }
  return "";
}

/** The per-request window of a llama.cpp server, which has /props and no /api/ps. */
async function llamaServerContext(host: string): Promise<number | null> {
  const response = await fetch(`${host}/props`, { signal: AbortSignal.timeout(2_000) });
  if (!response.ok) return null;
  const json = await response.json() as unknown;
  const settings = isRecord(json) && isRecord(json["default_generation_settings"]) ? json["default_generation_settings"] : {};
  const length = Number(settings["n_ctx"]);
  return Number.isInteger(length) && length > 0 ? length : null;
}

/** Context window the loaded model really runs with. Ollama silently drops the
 * oldest messages past it, so guessing high loses the task. Null = unknown. */
export async function loadedContextLength(model: string, rawHost?: string): Promise<number | null> {
  try {
    const host = normalizeOllamaHost(rawHost || process.env["OLLAMA_HOST"] || DEFAULT_OLLAMA_HOST);
    const response = await fetch(`${host}/api/ps`, { signal: AbortSignal.timeout(2_000) });
    if (response.status === 404) return await llamaServerContext(host);
    if (!response.ok) return null;
    const json = await response.json() as unknown;
    const models = isRecord(json) && Array.isArray(json["models"]) ? json["models"] : [];
    const wanted = model.includes(":") ? model : `${model}:latest`;
    const found = models.find((item) => isRecord(item) && (item["name"] === wanted || item["model"] === wanted));
    const length = isRecord(found) ? Number(found["context_length"]) : NaN;
    return Number.isInteger(length) && length > 0 ? length : null;
  } catch { return null; }
}

/**
 * One chat turn against an Ollama OpenAI-compatible endpoint.
 * Throws an Error with an actionable hint when Ollama is unreachable or the
 * model is not pulled. On success returns {role, content, tool_calls?}, where
 * tool_calls is taken from the structured field when present, else RECOVERED
 * from JSON emitted in the content (the small-model stall fix).
 */
export async function ollamaChat(
  messages: readonly ChatMessage[],
  opts: ChatOptions = {},
): Promise<ChatReply> {
  const host = normalizeOllamaHost(opts.host || process.env["OLLAMA_HOST"] || DEFAULT_OLLAMA_HOST);
  const model = opts.model || DEFAULT_OLLAMA_MODEL;
  const sampling = samplingFor(model);
  const temperature = opts.temperature ?? sampling.temperature;
  const url = `${host}/v1/chat/completions`;

  const body: Record<string, unknown> = {
    model,
    messages,
    stream: Boolean(opts.onDelta),
    ...(opts.onDelta ? { stream_options: { include_usage: true } } : {}),
    temperature,
    top_p: sampling.top_p,
    top_k: sampling.top_k,
  };
  if (opts.tools && opts.tools.length > 0) body["tools"] = opts.tools;

  const controller = new AbortController();
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  let timer = setTimeout(() => controller.abort(), timeoutMs);
  const stillAlive = (): void => {
    clearTimeout(timer);
    timer = setTimeout(() => controller.abort(), timeoutMs);
  };
  const cancel = (): void => controller.abort();
  if (opts.signal?.aborted) cancel();
  else opts.signal?.addEventListener("abort", cancel, { once: true });
  const timedOut = (): Error => opts.signal?.aborted
    ? new DOMException("Ollama request cancelled", "AbortError")
    : new Error(`Ollama request timed out after ${Math.round(timeoutMs / 1000)}s (${url}).`);
  const isAbort = (err: unknown): boolean => {
    const msg = err instanceof Error ? err.message : String(err);
    return (err instanceof Error && err.name === "AbortError") || msg.includes("aborted");
  };

  // The timer must stay armed until the BODY is read, not just until headers
  // arrive: stream:false means the whole completion is in the body, so a server
  // that answers 200 and then stalls mid-body would otherwise hang forever.
  try {
    let res: Response;
    try {
      res = await fetch(url, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (err) {
      if (isAbort(err)) throw timedOut();
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(
        `Cannot reach Ollama at ${host}. Is it running? Start it with 'ollama serve' ` +
          `(default port 11434), or set OLLAMA_HOST. Underlying error: ${msg}`,
      );
    }

    if (!res.ok) {
      let text = "";
      try {
        text = await res.text();
      } catch (err) {
        if (isAbort(err)) throw timedOut();
      }
      if (res.status === 404) {
        throw new Error(
          `Ollama model '${model}' not found (404). Pull it first: 'ollama pull ${model}'. ` +
            `Server said: ${text.slice(0, 300)}`,
        );
      }
      throw new Error(`Ollama error ${res.status} at ${url}: ${text.slice(0, 300)}${errorHint(text)}`);
    }

    if (opts.onDelta && res.body && /event-stream/i.test(res.headers.get("content-type") ?? "")) {
      let streamed: Awaited<ReturnType<typeof readStream>>;
      try { streamed = await readStream(res.body, stillAlive, opts.onDelta); }
      catch (err) {
        if (controller.signal.aborted) throw timedOut();
        throw err;
      }
      const named = normalizeToolCalls(streamed.toolCalls.filter((call) => isRecord(call) && isRecord(call["function"]) && call["function"]["name"]));
      const calls = named.length > 0 ? named : extractToolCalls(streamed.content, opts.tools);
      return { role: "assistant", content: streamed.content, ...(calls.length > 0 ? { tool_calls: calls } : {}),
        ...(streamed.truncated ? { truncated: true } : {}),
        ...(streamed.usage ? { usage: streamed.usage } : {}) };
    }

    let json: Record<string, unknown> = {};
    try {
      json = (await res.json()) as Record<string, unknown>;
    } catch (err) {
      if (isAbort(err)) throw timedOut();
      json = {};
    }
    const choices = json["choices"];
    const first = Array.isArray(choices) && isRecord(choices[0]) ? (choices[0] as Record<string, unknown>) : {};
    const message = isRecord(first["message"]) ? (first["message"] as Record<string, unknown>) : {};
    const content = typeof message["content"] === "string" ? message["content"] : "";

    const structured = normalizeToolCalls(message["tool_calls"]);
    const toolCalls = structured.length > 0 ? structured : extractToolCalls(content, opts.tools);

    const reply: ChatReply = {
      role: "assistant",
      content,
      ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      ...(first["finish_reason"] === "length" ? { truncated: true } : {}),
      ...(usageOf(json["usage"]) ? { usage: usageOf(json["usage"])! } : {}),
    };
    return reply;
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener("abort", cancel);
  }
}
