// The interactive transcript of a local turn: answers stream as they are
// written, each tool is one line with its result underneath, and the turn ends
// with one short status line. Pipes and --json keep the HostRenderer output.

import { terminalSafeReview } from "../core/tool_approval.js";
import { MdStream } from "./md_stream.js";
import { sanitizeTerm } from "./text.js";
import { clipCodePoints, theme } from "./theme.js";

const TOOL_VERB: Readonly<Record<string, string>> = {
  run_shell: "Run", run_tests: "Test", read_file: "Read", list_directory: "List", repo_search: "Search",
  patch_file: "Edit", write_file: "Write", git_commit: "Commit", web_search: "Web search", web_fetch: "Fetch",
};
const COMMAND_ROWS = 6;
const RESULT_ROWS = 4;

export function toolLine(name: string, args: Readonly<Record<string, unknown>>): string {
  const detail = args["command"] ?? args["path"] ?? args["query"] ?? args["url"] ?? args["message"] ?? "";
  const rows = terminalSafeReview(String(detail)).split("\n");
  const shown = rows.slice(0, COMMAND_ROWS);
  if (rows.length > shown.length) shown.push(`… ${rows.length - shown.length} more lines`);
  return `${theme.cyan("●")} ${theme.bold(TOOL_VERB[name] ?? sanitizeTerm(name))} ${shown.join("\n    ")}\n`;
}

export function toolResultLines(name: string, output: string, exitCode: number, ms: number, cols: number): string {
  const mark = exitCode === 0 ? theme.dim("└ ok") : theme.red(`└ exit ${exitCode}`);
  const time = ms >= 1_000 ? theme.dim(` · ${formatSeconds(ms)}`) : "";
  const isCommand = name === "run_shell" || name === "run_tests";
  // File contents and listings are for the model; a command's output or any
  // failure is what a person wants to glance at.
  const rows = isCommand || exitCode !== 0
    ? sanitizeTerm(output).split("\n").map((row) => row.trimEnd()).filter((row) => row && !/^\[exit \d+\]$/.test(row)) : [];
  const shown = rows.slice(-RESULT_ROWS);
  const hidden = rows.length - shown.length;
  return `  ${mark}${time}${hidden > 0 ? theme.dim(` · last ${shown.length} of ${rows.length} lines`) : ""}\n`
    + shown.map((row) => theme.dim(`    ${clipCodePoints(row.replace(/\t/g, "  "), Math.max(20, cols - 6))}`) + "\n").join("");
}

export function formatSeconds(ms: number): string {
  const seconds = Math.round(ms / 1_000);
  return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

export function formatTokens(count: number): string {
  return count < 1_000 ? String(count) : `${(count / 1_000).toFixed(count < 10_000 ? 1 : 0)}k`;
}

/** One model reply shown while it arrives. A reply that starts like a tool call
 * written as text is held back; the host shows the recovered call instead. */
export class LiveReply {
  private readonly markdown = new MdStream(true);
  private text = "";
  private written = "";
  private held = "";
  private suppressed = false;

  constructor(private readonly write: (text: string) => void, private readonly beforeFirst: () => void) {}

  delta(text: string): void {
    this.text += text;
    if (this.suppressed) return;
    this.held += text;
    if (!this.written) {
      const start = this.held.trimStart();
      if (!start) return;
      if (/^(?:[{[<]|```)/.test(start)) { this.suppressed = true; return; }
      this.held = start;
    }
    // Hold a possible tag back until it is clearly not the start of a tool call.
    const tag = this.held.indexOf("<tool_call");
    if (tag >= 0) { this.suppressed = true; this.held = this.held.slice(0, tag); }
    const partial = this.suppressed ? null : /<[a-z_]{0,9}$/.exec(this.held);
    const ready = partial ? this.held.slice(0, partial.index) : this.held;
    this.held = partial ? partial[0] : "";
    if (!ready) return;
    if (!this.written) { this.beforeFirst(); this.write("\n"); }
    this.written += ready;
    this.write(this.markdown.feed(sanitizeTerm(ready)));
  }

  /** Close the reply; true when all of it is already on screen. */
  end(): boolean {
    if (this.held && !this.suppressed && this.written) { this.written += this.held; this.write(this.markdown.feed(sanitizeTerm(this.held))); }
    const complete = this.written.length > 0 && this.written.trim() === this.text.trim();
    if (this.written) this.write(this.markdown.flush() + "\n");
    this.text = this.written = this.held = "";
    this.suppressed = false;
    return complete;
  }

  /** Print a whole reply that was not streamed. */
  print(text: string): void {
    this.write("\n" + this.markdown.feed(sanitizeTerm(text)) + this.markdown.flush() + "\n");
  }
}
