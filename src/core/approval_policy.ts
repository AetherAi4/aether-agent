// Which model tool calls may skip the approval prompt, and what "always allow"
// means. Three sources, all owned by the operator and none by the repository:
//
//   1. read-only commands confined to the workspace (parity with read_file)
//   2. rules the operator granted at a prompt ("npm test", "file edits")
//   3. the session mode (ask | edits | auto), cycled with Shift+Tab
//
// A command this file does not fully understand always asks. Risky commands
// (delete, push, sudo, …) ask in every mode here and can never become a rule.
// The risk list is a seatbelt for honest mistakes, not a sandbox.

import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { configDir } from "./config.js";
import { atomicWriteFile, readJsonFile, withFileLock } from "./durable_store.js";
import { parseSimpleShell, type ShellSegment } from "./shell_words.js";
import { confineToWorkspace, workspaceFingerprint } from "./workspace_scope.js";

export const APPROVAL_MODES = ["ask", "edits", "auto"] as const;
export type ApprovalMode = (typeof APPROVAL_MODES)[number];

export const APPROVAL_MODE_HELP: Readonly<Record<ApprovalMode, string>> = {
  ask: "ask before edits and commands (read-only commands run)",
  edits: "file edits run; commands still ask",
  auto: "edits and commands run; risky commands still ask",
};

/** What "always" would cover for one call. */
export interface ApprovalOffer {
  readonly rules: readonly string[];
  readonly label: string;
}

export type ApprovalDecision =
  | { allow: true; reason: string }
  | { allow: false; risky: boolean; offer: ApprovalOffer | null };

// ── read-only commands ───────────────────────────────────────────────────────
// Flags are allowlisted per command: `rg --pre`, `git diff --output`, or
// `grep -f/etc/passwd` turn a "reader" into something else.
interface ReadRule { short: string; long: readonly string[]; paths: boolean }
const READERS: Readonly<Record<string, ReadRule>> = {
  pwd: { short: "LP", long: [], paths: false },
  echo: { short: "neE", long: [], paths: false },
  true: { short: "", long: [], paths: false },
  date: { short: "u", long: [], paths: false },
  which: { short: "a", long: [], paths: false },
  ls: { short: "1aAlhrtSRdFp", long: ["--all", "--almost-all", "--human-readable", "--recursive", "--reverse"], paths: true },
  cat: { short: "nbAsET", long: ["--number"], paths: true },
  head: { short: "ncqv0123456789", long: ["--lines", "--bytes"], paths: true },
  tail: { short: "ncqv0123456789", long: ["--lines", "--bytes"], paths: true },
  wc: { short: "lwcmL", long: ["--lines", "--words", "--bytes"], paths: true },
  stat: { short: "", long: [], paths: true },
  file: { short: "b", long: ["--brief"], paths: true },
  du: { short: "shacd0123456789", long: ["--summarize", "--human-readable", "--max-depth"], paths: true },
  grep: { short: "rnilcvwxEFHhoqsABCm0123456789", long: ["--include", "--exclude", "--exclude-dir", "--line-number", "--ignore-case", "--count", "--files-with-matches"], paths: true },
  rg: { short: "nilcvwFSHoqtTgABCm0123456789", long: ["--files", "--type", "--glob", "--line-number", "--ignore-case", "--count", "--files-with-matches", "--no-heading"], paths: true },
};
const GIT_READERS: Readonly<Record<string, ReadRule>> = {
  status: { short: "sbu", long: ["--short", "--branch", "--porcelain"], paths: true },
  diff: { short: "pwbU0123456789", long: ["--stat", "--cached", "--staged", "--name-only", "--name-status", "--check"], paths: true },
  log: { short: "pn0123456789", long: ["--oneline", "--stat", "--graph", "--decorate", "--all", "--name-only", "--max-count"], paths: true },
  show: { short: "s", long: ["--stat", "--name-only", "--oneline"], paths: true },
  "ls-files": { short: "mosc", long: ["--modified", "--others", "--exclude-standard"], paths: true },
  "rev-parse": { short: "", long: ["--short", "--abbrev-ref", "--show-toplevel", "--is-inside-work-tree"], paths: true },
  branch: { short: "", long: ["--show-current"], paths: false },
};
const VERSIONED = new Set(["node", "npm", "python3", "python", "git", "cargo", "go", "tsc", "rustc"]);

function inWorkspace(root: string, cwd: string, value: string): boolean {
  try { confineToWorkspace(root, resolve(cwd, value)); return true; } catch { return false; }
}

function readsOnly(words: readonly string[], rule: ReadRule, root: string, cwd: string): boolean {
  let flags = true;
  for (const word of words) {
    if (flags && word === "--") { flags = false; continue; }
    if (flags && word.startsWith("--")) {
      const [name, value] = word.split(/=(.*)/s, 2);
      if (!rule.long.includes(name!)) return false;
      if (value && rule.paths && !inWorkspace(root, cwd, value)) return false;
      continue;
    }
    if (flags && word.length > 1 && word.startsWith("-")) {
      for (const letter of word.slice(1)) if (!rule.short.includes(letter)) return false;
      continue;
    }
    if (rule.paths && !inWorkspace(root, cwd, word)) return false;
    if (!rule.paths && rule === GIT_READERS["branch"]) return false; // `git branch x` creates one
    if (rule === READERS["date"] && !word.startsWith("+")) return false; // `date 1231…` sets the clock
  }
  return true;
}

function segmentReadsOnly(segment: ShellSegment, root: string, cwd: string): boolean {
  if (segment.glob) return false; // a glob may expand to a link that leaves the workspace
  const [command, ...rest] = segment.words;
  if (rest.length === 1 && rest[0] === "--version" && VERSIONED.has(command!)) return true;
  if (command === "git") {
    const rule = Object.hasOwn(GIT_READERS, rest[0] ?? "") ? GIT_READERS[rest[0]!] : undefined;
    return rule ? readsOnly(rest.slice(1), rule, root, cwd) : false;
  }
  const rule = Object.hasOwn(READERS, command!) ? READERS[command!] : undefined;
  return rule ? readsOnly(rest, rule, root, cwd) : false;
}

// ── risk and rules ───────────────────────────────────────────────────────────
const RISKY_COMMANDS = new Set([
  "sudo", "doas", "su", "rm", "rmdir", "unlink", "shred", "truncate", "dd", "mkfs", "fdisk", "mount", "umount",
  "chmod", "chown", "kill", "pkill", "killall", "shutdown", "reboot", "systemctl", "service", "crontab", "at",
  "curl", "wget", "ssh", "scp", "sftp", "rsync", "nc", "ncat", "socat", "telnet",
  "eval", "exec", "source", ".", "xargs", "env", "nohup", "gh", "docker", "podman", "kubectl", "terraform",
  "apt", "apt-get", "dnf", "yum", "pacman", "brew", "snap", "passwd", "useradd", "iptables",
  "del", "erase", "rd", "format", "reg", "remove-item", "invoke-expression", "iex", "invoke-webrequest", "iwr",
]);
const RISKY_SUBCOMMANDS: Readonly<Record<string, ReadonlySet<string>>> = {
  git: new Set(["push", "reset", "clean", "rebase", "restore", "checkout", "filter-branch", "config", "remote", "gc", "stash", "submodule", "update-ref", "-c", "-C"]),
  npm: new Set(["publish", "unpublish", "login", "logout", "adduser", "token", "deprecate", "config"]),
  pnpm: new Set(["publish", "config"]), yarn: new Set(["publish", "config"]), bun: new Set(["publish"]),
  cargo: new Set(["publish", "login", "yank"]),
};
const RISKY_FLAGS = /^(?:--force|--force-with-lease|--hard|--delete|-delete|-exec|-execdir|-ok|-okdir|--no-verify)(?:$|=)/;
const RISKY_WORD = new RegExp(
  `(?:^|[\\s;|&(\`/'"])(?:${[...RISKY_COMMANDS].filter((name) => /^[a-z]/.test(name) && name !== "at" && name !== "format" && name !== "service" && name !== "source").join("|")})(?=$|[\\s;|&)\`'"])`, "i");

function baseCommand(word: string): string {
  return word.replace(/^.*[\\/]/, "").replace(/\.exe$/i, "").toLowerCase();
}

const WRAPPERS = new Set(["time", "nice", "command", "builtin", "timeout", "stdbuf", "setsid", "busybox"]);
const SHELLS = new Set(["sh", "bash", "zsh", "dash", "fish", "cmd", "powershell", "pwsh"]);

function segmentRisky(segment: ShellSegment): boolean {
  let words = segment.words;
  while (words.length > 1 && /^[A-Za-z_]\w*=/.test(words[0]!)) words = words.slice(1); // FOO=1 rm x
  const [command, ...rest] = words;
  const name = baseCommand(command!);
  if (WRAPPERS.has(name) && rest.some((word) => RISKY_COMMANDS.has(baseCommand(word)))) return true;
  if (SHELLS.has(name) && RISKY_WORD.test(rest.join(" "))) return true;
  if (RISKY_COMMANDS.has(name)) return true;
  if (Object.hasOwn(RISKY_SUBCOMMANDS, name) && RISKY_SUBCOMMANDS[name]!.has(rest[0] ?? "")) return true;
  return rest.some((word) => RISKY_FLAGS.test(word));
}

export function isRiskyCommand(command: string): boolean {
  const segments = parseSimpleShell(command);
  if (segments) return segments.some(segmentRisky);
  return RISKY_WORD.test(command) || /\bgit\s+(?:\S+\s+)*?(?:push|reset|clean|checkout|restore|config)\b/i.test(command)
    || /\s(?:--force|--hard|-delete)\b/.test(command);
}

const TWO_WORD = new Set(["npm", "pnpm", "yarn", "bun", "cargo", "go", "make", "just", "npx", "git", "uv", "poetry", "dotnet", "mvn", "gradle"]);
const ONE_WORD = new Set(["pytest", "jest", "vitest", "tsc", "eslint", "prettier", "ruff", "mypy", "black", "mkdir", "touch", "node", "python", "python3", ...Object.keys(READERS), "find", "sort", "uniq", "diff", "tree"]);
const INTERPRETERS = new Set(["node", "python", "python3"]);

/** The words a rule keeps for one plain command, or null when only the exact
 * command may be remembered. */
function rulePrefix(segment: ShellSegment): string[] | null {
  const [command, first, second] = segment.words;
  if (!command || segmentRisky(segment)) return null;
  if (INTERPRETERS.has(command)) {
    if (first === "-m" && second) return [command, first, second];
    return first && !first.startsWith("-") ? [command, first] : null; // never -c / -e
  }
  if (TWO_WORD.has(command)) {
    if (!first || first.startsWith("-")) return null;
    if (first === "run" || first === "exec") return second && !second.startsWith("-") ? [command, first, second] : null;
    return [command, first];
  }
  return ONE_WORD.has(command) ? [command] : null;
}

const prefixRule = (words: readonly string[]): string => `run:${JSON.stringify(words)}`;
const exactRule = (command: string): string => `exact:${command}`;
const EDIT_RULE = "edits";
const COMMIT_RULE = "commits";

export function describeRule(rule: string): string {
  if (rule === EDIT_RULE) return "file edits";
  if (rule === COMMIT_RULE) return "git commits";
  if (rule.startsWith("exact:")) return `exactly: ${rule.slice(6)}`;
  try { return `${(JSON.parse(rule.slice(4)) as string[]).join(" ")} …`; } catch { return rule; }
}

function validRule(value: unknown): value is string {
  if (typeof value !== "string" || value.length > 4096) return false;
  if (value === EDIT_RULE || value === COMMIT_RULE) return true;
  if (value.startsWith("exact:")) return !isRiskyCommand(value.slice(6));
  if (!value.startsWith("run:")) return false;
  try {
    const words = JSON.parse(value.slice(4)) as unknown;
    return Array.isArray(words) && words.length > 0 && words.every((word) => typeof word === "string");
  } catch { return false; }
}

interface ApprovalFile { version: 1; workspaces: Record<string, { rules: string[] }> }

export function approvalsPath(): string { return join(configDir(), "approvals.json"); }

/** Rules for one console session, plus the ones saved for its workspace. */
export class ApprovalSession {
  private currentMode: ApprovalMode = "ask";
  private readonly session = new Set<string>();
  private readonly saved = new Set<string>();

  /** `root` confines read-only paths; `workspace` names where saved rules live
   * (they differ when a run works in a generated worktree). */
  constructor(private readonly root: string, private readonly file: string = approvalsPath(), private readonly workspace: string = root) {
    for (const rule of this.readFile().workspaces[this.key()]?.rules ?? []) if (validRule(rule)) this.saved.add(rule);
  }

  get mode(): ApprovalMode { return this.currentMode; }
  setMode(mode: ApprovalMode): void { this.currentMode = mode; }
  cycleMode(): ApprovalMode {
    this.currentMode = APPROVAL_MODES[(APPROVAL_MODES.indexOf(this.currentMode) + 1) % APPROVAL_MODES.length]!;
    return this.currentMode;
  }

  decide(name: string, args: Readonly<Record<string, unknown>>, shellCwd: string): ApprovalDecision {
    if (name === "write_file" || name === "patch_file") return this.decideEdit(String(args["path"] ?? ""));
    if (name === "git_commit") {
      if (this.has(COMMIT_RULE)) return { allow: true, reason: "always allowed" };
      if (this.currentMode === "auto") return { allow: true, reason: "auto mode" };
      return { allow: false, risky: false, offer: { rules: [COMMIT_RULE], label: "git commits" } };
    }
    const command = args["command"];
    if ((name === "run_shell" || name === "run_tests") && typeof command === "string" && command.trim()) {
      return this.decideCommand(command.trim(), shellCwd);
    }
    return { allow: false, risky: false, offer: null };
  }

  grant(offer: ApprovalOffer, scope: "session" | "workspace"): boolean {
    for (const rule of offer.rules) this.session.add(rule);
    if (scope === "session") return true;
    try {
      this.updateFile((rules) => [...new Set([...rules, ...offer.rules])]);
      for (const rule of offer.rules) this.saved.add(rule);
      return true;
    } catch { return false; } // still granted for this session
  }

  /** Forget every rule and return to asking. */
  reset(): void {
    this.updateFile(() => []);
    this.session.clear();
    this.saved.clear();
    this.currentMode = "ask";
  }

  rules(): { session: string[]; workspace: string[] } {
    return {
      session: [...this.session].filter((rule) => !this.saved.has(rule)).map(describeRule),
      workspace: [...this.saved].map(describeRule),
    };
  }

  private has(rule: string): boolean { return this.session.has(rule) || this.saved.has(rule); }

  private decideEdit(path: string): ApprovalDecision {
    // Git internals can carry hooks and config that execute later.
    if (path.split(/[\\/]+/).some((part) => part.toLowerCase() === ".git")) return { allow: false, risky: true, offer: null };
    if (this.has(EDIT_RULE)) return { allow: true, reason: "always allowed" };
    if (this.currentMode !== "ask") return { allow: true, reason: `${this.currentMode} mode` };
    return { allow: false, risky: false, offer: { rules: [EDIT_RULE], label: "file edits" } };
  }

  private decideCommand(command: string, shellCwd: string): ApprovalDecision {
    if (isRiskyCommand(command)) return { allow: false, risky: true, offer: null };
    if (this.has(exactRule(command))) return { allow: true, reason: "always allowed" };
    const segments = parseSimpleShell(command);
    if (!segments) {
      return this.currentMode === "auto" ? { allow: true, reason: "auto mode" }
        : { allow: false, risky: false, offer: { rules: [exactRule(command)], label: "this exact command" } };
    }
    let cwd = shellCwd;
    let readOnly = true;
    const missing: (string[] | null)[] = [];
    for (const [index, segment] of segments.entries()) {
      if (this.isConfinedCd(segment, segments.slice(index + 1), cwd)) { cwd = resolve(cwd, segment.words[1]!); continue; }
      if (segmentReadsOnly(segment, this.root, cwd)) continue;
      readOnly = false;
      const prefix = rulePrefix(segment);
      if (prefix && this.has(prefixRule(prefix))) continue;
      missing.push(prefix);
    }
    if (missing.length === 0) return { allow: true, reason: readOnly ? "read-only" : "always allowed" };
    if (this.currentMode === "auto") return { allow: true, reason: "auto mode" };
    const prefixes = missing.filter((prefix): prefix is string[] => prefix !== null);
    if (prefixes.length !== missing.length || prefixes.length > 3) {
      return { allow: false, risky: false, offer: { rules: [exactRule(command)], label: "this exact command" } };
    }
    const names = [...new Set(prefixes.map((prefix) => prefix.join(" ")))];
    return { allow: false, risky: false, offer: { rules: prefixes.map(prefixRule), label: names.map((name) => `${name} …`).join(" and ") } };
  }

  /** `cd sub && …`: everything after it must depend on it, so a failed cd
   * can never leave a later relative path pointing outside the workspace. */
  private isConfinedCd(segment: ShellSegment, after: readonly ShellSegment[], cwd: string): boolean {
    const target = segment.words[1];
    return segment.words[0] === "cd" && segment.words.length === 2 && !segment.glob && Boolean(target) && !target!.startsWith("-")
      && (segment.operator === "" || segment.operator === "&&")
      && (after.length === 0 || after[0]!.operator === "&&")
      && after.every((next) => next.operator === "&&" || next.operator === "|")
      && existsSync(resolve(cwd, target!)) && inWorkspace(this.root, cwd, target!);
  }

  private key(): string { return workspaceFingerprint(this.workspace); }

  private readFile(): ApprovalFile {
    const read = readJsonFile<ApprovalFile>(this.file);
    const value = read.ok ? read.value : null;
    return value && value.version === 1 && typeof value.workspaces === "object" && value.workspaces !== null
      ? value : { version: 1, workspaces: {} };
  }

  private updateFile(change: (rules: string[]) => string[]): void {
    if (!existsSync(this.file) && change([]).length === 0) return;
    withFileLock(`${this.file}.lock`, "approvals", () => {
      const data = this.readFile();
      const rules = change((data.workspaces[this.key()]?.rules ?? []).filter(validRule));
      if (rules.length) data.workspaces[this.key()] = { rules };
      else delete data.workspaces[this.key()];
      atomicWriteFile(this.file, JSON.stringify(data, null, 2) + "\n");
    });
  }
}
