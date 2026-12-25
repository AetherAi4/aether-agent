import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EditJournal } from "../src/core/edit_journal.js";
import { LocalConversation } from "../src/core/local_conversation.js";
import { ToolExecutor } from "../src/core/tool_executor.js";

async function withWorkspace(run: (w: ReturnType<typeof workspace>) => void | Promise<void>): Promise<void> {
  const w = workspace();
  try { await run(w); } finally { rmSync(w.root, { recursive: true, force: true }); }
}
function workspace() {
  const root = mkdtempSync(join(tmpdir(), "aether-undo-"));
  const exec = new ToolExecutor(root);
  const journal = exec.journal = new EditJournal();
  const at = (path: string) => join(root, path);
  const read = (path: string) => readFileSync(at(path), "utf8");
  const create = (path: string, content: string) => assert.equal(exec.execute("write_file", { path, content }).exitCode, 0);
  const patch = (path: string, old_text: string, new_text: string) => {
    const expected_sha256 = createHash("sha256").update(readFileSync(at(path))).digest("hex");
    const result = exec.execute("patch_file", { path, expected_sha256, old_text, new_text });
    assert.equal(result.exitCode, 0, result.output);
  };
  const step = (direction: "undo" | "redo") => {
    const turn = direction === "undo" ? journal.takeUndo() : journal.takeRedo();
    if (!turn) return null;
    const outcome = exec.applyJournal(turn, direction);
    if ("busy" in outcome) return assert.fail(outcome.busy);
    journal.settle(turn, outcome.applied, direction);
    return outcome;
  };
  return { root, exec, journal, at, read, create, patch, step };
}

test("undo restores the state before the turn, keeping the user's own earlier edits; redo reverses it", () => withWorkspace((w) => {
  writeFileSync(w.at("a.txt"), "user draft\n");
  if (process.platform !== "win32") chmodSync(w.at("a.txt"), 0o755);
  w.journal.beginTurn("one");
  w.patch("a.txt", "draft", "draft one");
  w.patch("a.txt", "one", "two");
  w.create("new/deep/b.txt", "b");
  w.create("new/deep/c.txt", "c");
  w.journal.beginTurn("just talk");
  assert.equal(w.step("undo")?.applied.length, 3);
  assert.equal(w.read("a.txt"), "user draft\n");
  if (process.platform !== "win32") assert.equal(statSync(w.at("a.txt")).mode & 0o777, 0o755);
  assert.equal(existsSync(w.at("new")), false, "folders the turn created go too");
  assert.equal(w.step("redo")?.applied.length, 3);
  assert.equal(w.read("a.txt"), "user draft two\n");
  assert.equal(w.read("new/deep/c.txt"), "c");
  assert.equal(w.step("undo")?.applied.length, 3);
  assert.equal(existsSync(w.at("new")), false);
  assert.equal(w.step("undo"), null);
}));

test("undo goes back turn by turn and new work drops the redo", () => withWorkspace((w) => {
  w.journal.beginTurn("one"); w.create("a", "1");
  w.journal.beginTurn("two"); w.patch("a", "1", "2");
  w.step("undo");
  assert.equal(w.read("a"), "1");
  w.step("undo");
  assert.equal(existsSync(w.at("a")), false);
  w.step("redo");
  assert.equal(w.read("a"), "1");
  w.journal.beginTurn("three"); w.create("b", "b");
  assert.equal(w.step("redo"), null);
}));

test("a file changed or replaced after the turn is left alone", { skip: process.platform === "win32" }, () => withWorkspace((w) => {
  mkdirSync(w.at("kept"));
  w.journal.beginTurn("one");
  w.create("a", "1"); w.create("b", "1"); w.create("kept/c", "1");
  writeFileSync(w.at("a"), "mine");
  rmSync(w.at("b"));
  symlinkSync(w.at("a"), w.at("b"));
  const outcome = w.step("undo");
  assert.deepEqual(outcome?.skipped.map((s) => s.path).sort(), ["a", "b"]);
  assert.equal(w.read("a"), "mine");
  assert.equal(existsSync(w.at("kept")), true, "a folder that was already there stays");
}));

test("a formatter run by the turn does not block undo, a user edit does", () => withWorkspace((w) => {
  writeFileSync(w.at("a"), "x"); writeFileSync(w.at("b"), "x");
  w.journal.beginTurn("one");
  w.patch("a", "x", "y"); w.patch("b", "x", "y");
  writeFileSync(w.at("b"), "user");
  const done = w.journal.beginCommand();
  writeFileSync(w.at("a"), "y formatted"); writeFileSync(w.at("b"), "user formatted");
  done();
  const turn = w.journal.takeUndo()!;
  assert.equal(turn.commands, 1);
  const outcome = w.exec.applyJournal(turn, "undo");
  assert.ok(!("busy" in outcome));
  assert.deepEqual(outcome.applied.map((e) => e.path), ["a"]);
  assert.equal(w.read("a"), "x");
  assert.equal(w.read("b"), "user formatted");
}));

test("the model is told after an undo", () => {
  const conversation = new LocalConversation(null);
  conversation.note("nothing to attach to");
  assert.equal(conversation.history.length, 0);
  conversation.record("edit", [], [{ role: "assistant", content: "done" }], "done", "m");
  conversation.note("undone");
  assert.equal(conversation.history.at(-1)?.content, "done\n[undone]");
  assert.equal(conversation.history.length, 2);
});
