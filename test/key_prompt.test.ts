import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { PassThrough, Writable } from "node:stream";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promptToolApproval, promptYesNo } from "../src/ui/key_prompt.js";
import { InputBuffer } from "../src/ui/input_line.js";

function terminal(isRaw: boolean) {
  const input = Object.assign(new PassThrough(), { isRaw, modes: [] as boolean[],
    setRawMode(raw: boolean) { this.isRaw = raw; this.modes.push(raw); return this; } });
  let shown = "";
  const output = new Writable({ write(chunk, _encoding, done) { shown += String(chunk); done(); } });
  return { input, output, shown: () => shown };
}
const tick = (ms = 5) => new Promise((resolve) => setTimeout(resolve, ms));

test("a question leaves a raw, flowing terminal exactly as it found it", async () => {
  const io = terminal(true);
  io.input.on("data", () => {});
  io.input.resume();
  const answer = promptYesNo("ok? ", { ...io, quietMs: 0 });
  io.input.write("y");
  assert.equal(await answer, true);
  assert.deepEqual(io.input.modes, []);
  assert.equal(io.input.isPaused(), false);
  assert.equal(io.input.listenerCount("data"), 1);
});

test("typing in progress and pasted text never answer", async () => {
  const io = terminal(true);
  let armed = false;
  let settled = false;
  const answer = promptToolApproval({ review: "run", offer: { rules: ["edits"], label: "file edits" }, risky: false },
    { ...io, quietMs: 40, onArmed: () => { armed = true; } });
  void answer.then(() => { settled = true; });
  for (let i = 0; i < 4; i++) { io.input.write("y"); await tick(15); }
  assert.equal(armed, false);
  await tick(80);
  assert.equal(armed, true);
  io.input.write("\x1b[200~y\na\x1b[201~");
  io.input.write("\r");
  io.input.write("yes please");
  await tick();
  assert.equal(settled, false);
  io.input.write("a\r");
  assert.equal(await answer, "session");
});

test("a risky call has no always key; Ctrl+C and Escape decline", async () => {
  const prompt = { review: "rm", offer: null, risky: true };
  const risky = terminal(true);
  const answer = promptToolApproval(prompt, { ...risky, quietMs: 0 });
  risky.input.write("a"); risky.input.write("w"); risky.input.write("n");
  assert.equal(await answer, "deny");
  assert.doesNotMatch(risky.shown(), /always this session/);
  let interrupted = 0;
  const io = terminal(false);
  const stopped = promptToolApproval(prompt, { ...io, quietMs: 0, onInterrupt: () => { interrupted++; } });
  io.input.write("\x03");
  assert.equal(await stopped, "deny");
  assert.equal(interrupted, 1);
  assert.deepEqual(io.input.modes, [true, false]);
});

test("pasted line ends become newlines", () => {
  const buffer = new InputBuffer();
  buffer.paste("a\rb\r\nc\nd");
  assert.equal(buffer.value, "a\nb\nc\nd");
});

const python = process.platform === "linux" && spawnSync("python3", ["-c", "import pty"]).status === 0;

// The regression this file exists for: in a real terminal, one approval used to
// leave the composer in cooked mode, so the next paste arrived as ^[[200~ text.
test("real terminal: approve, then paste and submit; the model remembers", { skip: !python, timeout: 60_000 }, async () => {
  const home = mkdtempSync(join(tmpdir(), "aether-pty-"));
  const requests: { role: string; content: string }[][] = [];
  const server = createServer((req, res) => {
    let body = "";
    req.on("data", (chunk) => { body += chunk; });
    req.on("end", () => {
      if (!req.url!.includes("/chat/completions")) { res.end(JSON.stringify({ models: [] })); return; }
      const messages = (JSON.parse(body) as { messages: { role: string; content: string }[] }).messages;
      requests.push(messages);
      const first = requests.length === 1;
      const message = first ? { role: "assistant", content: "", tool_calls: [{ id: "1", type: "function", function: { name: "write_file", arguments: '{"path":"made.txt","content":"x"}' } }] }
        : { role: "assistant", content: `REPLY_${requests.length}` };
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ choices: [{ message }] }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const relay = `
import os, pty, sys, select
pid, fd = pty.fork()
if pid == 0: os.execvp(sys.argv[1], sys.argv[1:])
while True:
    ready, _, _ = select.select([fd, 0], [], [])
    try:
        if fd in ready:
            data = os.read(fd, 65536)
            if not data: break
            os.write(1, data)
        if 0 in ready:
            data = os.read(0, 65536)
            if not data: break
            os.write(fd, data)
    except OSError: break
`;
  const child = spawn("python3", ["-c", relay, process.execPath, join(process.cwd(), "dist/src/main.js"), "--local", "--model", "fake", "--cwd", home], {
    env: { ...process.env, HOME: home, AETHER_CONFIG_DIR: join(home, "cfg"), AETHER_BACKEND: "local", TERM: "xterm-256color", NO_COLOR: "1",
      OLLAMA_HOST: `http://127.0.0.1:${(server.address() as AddressInfo).port}` },
    stdio: ["pipe", "pipe", "inherit"],
  });
  let screen = "";
  child.stdout.on("data", (chunk) => { screen += String(chunk); });
  const until = async (text: string): Promise<void> => {
    const deadline = Date.now() + 15_000;
    while (!screen.includes(text)) { if (Date.now() > deadline) assert.fail(`never showed ${text}:\n${screen.slice(-2_000)}`); await tick(20); }
  };
  try {
    await until("\x1b[?2004h");
    child.stdin.write("make a file\r");
    await until("no, and say what to do instead");
    await tick(500);
    child.stdin.write("y");
    await until("REPLY_2");
    await tick(700);
    child.stdin.write("\x1b[200~pasted one\rpasted two\x1b[201~");
    await until("pasted one⏎pasted two");
    child.stdin.write("\r");
    await until("REPLY_3");
    assert.doesNotMatch(screen, /\^\[\[200~/);
    const last = requests.at(-1)!;
    assert.deepEqual(last.filter((m) => m.role === "user").map((m) => m.content).map((text) => text.includes("make a file") ? "make a file" : text.slice(-21)),
      ["make a file", "pasted one\npasted two"]);
  } finally {
    child.kill("SIGKILL");
    server.closeAllConnections();
    server.close();
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});
