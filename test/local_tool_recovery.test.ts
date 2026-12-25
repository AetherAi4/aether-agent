// Local-model faults that used to pass for a finished turn: a Qwen call left in
// the text, a reply cut at the length limit, and arguments that are not JSON.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";

import { OllamaBrain, ollamaToolSchemas } from "../src/core/brain_ollama.js";
import type { BrainEvent } from "../src/core/brain_protocol.js";
import { extractToolCalls, loadedContextLength, ollamaChat, type ChatMessage, type ChatReply } from "../src/core/ollama.js";

const TOOLS = ollamaToolSchemas();
const args = (content: string): unknown[] => extractToolCalls(content, TOOLS).map((call) => [call.function.name, JSON.parse(call.function.arguments)]);

async function withServer(handler: (req: IncomingMessage, res: ServerResponse) => void, run: (host: string) => Promise<void>): Promise<void> {
  const server = createServer(handler);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try { await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`); }
  finally { server.closeAllConnections(); server.close(); }
}

/** Drive the brain with scripted replies; every tool call gets "ok". */
async function drive(replies: ChatReply[], maxTurns = 8): Promise<{ events: BrainEvent[]; requests: ChatMessage[][] }> {
  const requests: ChatMessage[][] = [];
  const brain = new OllamaBrain({ maxTurns, chat: async (messages) => {
    requests.push([...messages]);
    const next = replies.shift();
    assert.ok(next, "the brain asked for more replies than scripted");
    return next;
  } });
  const events: BrainEvent[] = [];
  for await (const event of brain.run({ text: "do it" } as never)) {
    events.push(event);
    if (event.type === "tool_call") brain.sendToolResult(event.id, { output: "ok", exitCode: 0 });
  }
  return { events, requests };
}

test("a Qwen call left in the text is recovered, with integers typed by the tool's schema", () => {
  assert.deepEqual(args("Reading.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.ts\n</parameter>\n<parameter=start_line>\n10\n</parameter>\n</function>\n</tool_call>"),
    [["read_file", { path: "src/a.ts", start_line: 10 }]]);
  assert.deepEqual(args("<function=repo_search>\n<parameter=query>\n42\n</parameter>\n</function>"), [["repo_search", { query: "42" }]]);
});

test("a recovered value keeps its indentation, fences and JSON", () => {
  const content = "  # Title\n\n```json\n{\"name\":\"run_shell\",\"arguments\":{\"command\":\"ls\"}}\n```\n";
  assert.deepEqual(args(`<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\n${content}\n</parameter>\n</function>`),
    [["write_file", { path: "a.md", content }]]);
});

test("a quoted example, an unknown tool and half a call are not run", () => {
  const call = "<function=run_shell>\n<parameter=command>\nls\n</parameter>\n</function>";
  assert.deepEqual(args("The format is:\n```\n" + call + "\n```\nThat is all."), []);
  assert.deepEqual(args("<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>"), []);
  assert.deepEqual(args("<function=run_shell>\n<parameter=command>\nls"), []);
  assert.deepEqual(extractToolCalls(call), [], "no tools on offer, nothing to call");
});

test("a reply cut at the length limit is retried, not taken as the answer", async () => {
  const { events, requests } = await drive([
    { role: "assistant", content: "I will rewrite the whole", truncated: true },
    { role: "assistant", content: "All done." },
  ]);
  assert.equal(requests.length, 2);
  assert.match(requests[1]!.at(-1)!.content, /cut off/);
  assert.deepEqual(events.filter((event) => event.type === "monologue").map((event) => (event as { text: string }).text), ["All done."]);
});

test("a model that never fits its reply ends the run as failed", async () => {
  const cut = (): ChatReply => ({ role: "assistant", content: "and then", truncated: true });
  for (const maxTurns of [8, 1]) {
    const { events } = await drive([cut(), cut(), cut()], maxTurns);
    const done = events.at(-1) as { type: string; ok: boolean };
    assert.equal(done.type, "done");
    assert.equal(done.ok, false);
    assert.ok(events.some((event) => event.type === "error"));
  }
});

test("a call whose arguments are not JSON goes back to the model instead of running empty", async () => {
  const call = (raw: string) => ({ id: "x", type: "function" as const, function: { name: "run_tests", arguments: raw } });
  const { events, requests } = await drive([
    { role: "assistant", content: "", truncated: true, tool_calls: [call('{"command":"npm te')] },
    { role: "assistant", content: "", tool_calls: [call("")] },
    { role: "assistant", content: "Done." },
  ]);
  assert.equal(events.filter((event) => event.type === "tool_call").length, 1, "only the valid call ran");
  assert.match(requests[1]!.at(-1)!.content, /not executed: the arguments were cut off/);
});

test("the length limit is reported by both reply forms", () => withServer((req, res) => {
  let body = "";
  req.on("data", (chunk) => (body += chunk));
  req.on("end", () => {
    if ((JSON.parse(body) as { stream: boolean }).stream) {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end('data: {"choices":[{"delta":{"content":"half"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n');
    } else {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ choices: [{ message: { content: "half" }, finish_reason: "length" }] }));
    }
  });
}, async (host) => {
  assert.equal((await ollamaChat([], { host, model: "m" })).truncated, true);
  assert.equal((await ollamaChat([], { host, model: "m", onDelta: () => {} })).truncated, true);
}));

test("a llama.cpp server reports its window through /props", () => withServer((req, res) => {
  const found = req.url === "/props";
  res.writeHead(found ? 200 : 404, { "content-type": "application/json" });
  res.end(JSON.stringify(found ? { default_generation_settings: { n_ctx: 32_768 }, total_slots: 3 } : { error: { code: 404 } }));
}, async (host) => { assert.equal(await loadedContextLength("m", host), 32_768); }));

test("out-of-memory and full-context errors say what to do", async () => {
  for (const [text, hint] of [
    ["model requires more system memory (36.1 GiB) than is available (20.0 GiB)", /Unload other models/],
    ["request (40000 tokens) exceeds the available context size (32768 tokens)", /Start a new chat/],
  ] as const) {
    await withServer((_req, res) => { res.writeHead(500); res.end(JSON.stringify({ error: { message: text } })); }, async (host) => {
      await assert.rejects(ollamaChat([], { host, model: "m" }), (error: Error) => hint.test(error.message) && error.message.includes(text));
    });
  }
});
