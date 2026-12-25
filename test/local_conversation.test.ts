import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { mkdtempSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { OllamaBrain } from "../src/core/brain_ollama.js";
import { LocalConversation, estimateTokens, fitContext } from "../src/core/local_conversation.js";
import { loadedContextLength, ollamaChat, type ChatMessage } from "../src/core/ollama.js";
import { TurnDeadline } from "../src/core/turn_deadline.js";

const call = (id: string, args: unknown = {}) => ({ id, type: "function" as const, function: { name: "read_file", arguments: JSON.stringify(args) } });

/** Every tool call answered exactly once, right order: what a server accepts. */
function assertValid(messages: readonly ChatMessage[]): void {
  const open = new Set<string>();
  const seen = new Set<string>();
  for (const message of messages) {
    if (message.role === "tool") assert.ok(open.delete(message.tool_call_id!), `answer without a call: ${message.tool_call_id}`);
    else assert.equal(open.size, 0, "a call was left unanswered");
    for (const item of message.tool_calls ?? []) { assert.ok(!seen.has(item.id), "duplicate id"); seen.add(item.id); open.add(item.id); }
  }
  assert.equal(open.size, 0);
}

test("the next turn sees earlier turns, including an interrupted one", async () => {
  const conversation = new LocalConversation(null);
  const seen: ChatMessage[][] = [];
  const turn = async (text: string, replies: (string | "tool")[]): Promise<void> => {
    const brain = new OllamaBrain({ history: conversation.history, contextTokens: 32_768, chat: async (messages) => {
      seen.push([...messages]);
      const next = replies.shift()!;
      return next === "tool" ? { role: "assistant", content: "", tool_calls: [call("x")] } : { role: "assistant", content: next };
    } });
    for await (const event of brain.run({ type: "task", text, cwd: "/", poolGb: 5 } as never)) {
      if (event.type === "tool_call") brain.sendToolResult(event.id, { output: "file body", exitCode: 0 });
    }
    conversation.record(text, brain.trimmedHistory(), brain.transcript(), "done", "m");
  };
  await turn("first", ["tool", "one"]);
  await turn("second", ["tool", "two"]);
  conversation.record("third", conversation.history, [{ role: "assistant", content: "", tool_calls: [call("p"), call("q")] },
    { role: "tool", tool_call_id: "p", name: "read_file", content: "done" }], "interrupted", "m");
  await turn("fourth", ["four"]);
  const last = seen.at(-1)!;
  assert.deepEqual(last.filter((m) => m.role === "user").map((m) => m.content), ["first", "second", "third", "fourth"]);
  assert.ok(last.some((m) => m.content.includes("turn was interrupted")));
  assertValid(last);
});

test("a turn that failed before doing anything is not remembered", () => {
  const conversation = new LocalConversation(null);
  conversation.record("hello", [], [], "failed", "m");
  assert.equal(conversation.history.length, 0);
  conversation.record("stopped by me", [], [], "interrupted", "m");
  assert.deepEqual(conversation.history.map((m) => m.role), ["user", "assistant"]);
});

test("fitContext trims old bulk first and keeps the task, the system message and valid pairs", () => {
  const task: ChatMessage = { role: "user", content: "current task" };
  const messages: ChatMessage[] = [{ role: "system", content: "system" }];
  for (let i = 0; i < 12; i++) messages.push({ role: "user", content: `old ${i}` }, { role: "assistant", content: "", tool_calls: [call(`h${i}`, { content: "z".repeat(4_000) })] },
    { role: "tool", tool_call_id: `h${i}`, name: "read_file", content: "y".repeat(8_000) }, { role: "assistant", content: "w".repeat(3_000) });
  messages.push(task);
  for (let i = 0; i < 4; i++) messages.push({ role: "assistant", content: "", tool_calls: [call(`n${i}`)] }, { role: "tool", tool_call_id: `n${i}`, name: "read_file", content: `${i}`.repeat(4_000) });
  const newest = messages.at(-1)!.content;
  const trimmed = fitContext(messages, task, 8_000);
  assert.ok(trimmed && trimmed.outputs > 0 && trimmed.turns > 0);
  assert.ok(messages.reduce((sum, m) => sum + estimateTokens(m.content), 0) < 6_400);
  assert.equal(messages[0]!.content, "system");
  assert.ok(messages.includes(task));
  assert.equal(messages.at(-1)!.content, newest);
  assertValid(messages);
  assert.equal(fitContext(messages, task, 8_000), null, "one pass leaves room, so the prompt prefix stays stable");
});

test("chats are saved privately, redacted, listed newest first and resumable", () => {
  const dir = mkdtempSync(join(tmpdir(), "aether-chats-"));
  try {
    const first = new LocalConversation(dir);
    first.record("use api_key=sk-abcdefghijklmnop1234", [], [{ role: "assistant", content: "ok " + "long ".repeat(400) }], "done", "m");
    const [name] = readdirSync(dir);
    const text = readFileSync(join(dir, name!), "utf8");
    assert.ok(!text.includes("sk-abcdefghijklmnop1234"));
    assert.ok(text.includes("long ".repeat(400)), "answers are not cut");
    if (process.platform !== "win32") assert.equal(statSync(join(dir, name!)).mode & 0o777, 0o600);
    const later = new LocalConversation(dir);
    const [saved] = later.saved();
    assert.equal(saved?.turns, 1);
    assert.equal(later.resume(saved!.file), true);
    assert.equal(later.history.length, 2);
    later.clear();
    assert.equal(later.history.length, 0);
    assert.equal(later.saved().length, 1, "a new chat keeps the old one");
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

async function withServer(handler: Parameters<typeof createServer>[1], run: (host: string) => Promise<void>): Promise<void> {
  const server = createServer(handler as never);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try { await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`); }
  finally { server.closeAllConnections(); await new Promise((resolve) => server.close(resolve)); }
}
const sse = (value: unknown): string => `data: ${JSON.stringify(value)}\n\n`;

test("streamed replies assemble text, reasoning and tool calls that share an index", () => withServer((_req, res) => {
  res.setHeader("content-type", "text/event-stream");
  res.write(sse({ choices: [{ delta: { reasoning: "hm" } }] }) + 'data: {"choices":[{"del');
  setTimeout(() => res.end('ta":{"content":"he"}}]}\n\n' + sse({ choices: [{ delta: { content: "llo" } }] })
    + sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "a", function: { name: "read_file", arguments: '{"path":' } }] } }] })
    + sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "a", function: { arguments: '"x"}' } }] } }] })
    + sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "b", function: { name: "run_tests", arguments: "{}" } }] }, finish_reason: "tool_calls" }] })
    + sse({ choices: [], usage: { prompt_tokens: 7, completion_tokens: 3 } }) + "data: [DONE]\n\n"), 10);
}, async (host) => {
  const deltas: string[] = [];
  const reply = await ollamaChat([], { host, model: "m", onDelta: (d) => deltas.push(d.reasoning ? `(${d.reasoning})` : d.text) });
  assert.deepEqual(deltas, ["(hm)", "he", "llo"]);
  assert.equal(reply.content, "hello");
  assert.deepEqual(reply.tool_calls?.map((c) => [c.function.name, c.function.arguments]), [["read_file", '{"path":"x"}'], ["run_tests", "{}"]]);
  assert.deepEqual(reply.usage, { prompt: 7, completion: 3 });
}));

test("a stream cut mid-answer fails, and cancelling closes the request", async () => {
  await withServer((_req, res) => { res.setHeader("content-type", "text/event-stream"); res.end(sse({ choices: [{ delta: { content: "half" } }] })); },
    async (host) => { await assert.rejects(ollamaChat([], { host, model: "m", onDelta: () => {} }), /before the reply was complete/); });
  let closed!: () => void;
  const dropped = new Promise<void>((resolve) => { closed = resolve; });
  await withServer((_req, res) => { res.on("close", closed); }, async (host) => {
    const abort = new AbortController();
    const pending = ollamaChat([], { host, model: "m", signal: abort.signal, onDelta: () => {} });
    setTimeout(() => abort.abort(), 20);
    await assert.rejects(pending, { name: "AbortError" });
    await dropped;
  });
});

test("the context window comes from the loaded model, else unknown", () => withServer((_req, res) => {
  res.end(JSON.stringify({ models: [{ name: "m:latest", context_length: 32_768 }] }));
}, async (host) => {
  assert.equal(await loadedContextLength("m", host), 32_768);
  assert.equal(await loadedContextLength("other", host), null);
}));

test("a turn deadline stands still while paused", async () => {
  let expired = 0;
  const deadline = new TurnDeadline(40, () => { expired++; });
  deadline.pause();
  await new Promise((resolve) => setTimeout(resolve, 80));
  assert.equal(expired, 0);
  assert.equal(deadline.expired, false);
  deadline.resume();
  await new Promise((resolve) => setTimeout(resolve, 80));
  assert.equal(expired, 1);
});
