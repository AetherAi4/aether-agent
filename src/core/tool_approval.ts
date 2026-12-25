import { validateToolCall, type ValidatedToolArgs } from "./tool_registry.js";
import { decideGate } from "./autonomy.js";
import type { ApprovalOffer, ApprovalSession } from "./approval_policy.js";
import type { PermissionMode } from "../types.js";

/** A validated, copied call is the only call that may follow this review. */
export function prepareToolApproval(
  name: string,
  rawArgs: unknown,
  configuredTestCommand = "",
): { ok: true; args: ValidatedToolArgs; binding: string } | { ok: false; error: string } {
  const validation = validateToolCall(name, rawArgs);
  if (!validation.ok) return validation;
  const args = { ...validation.args };
  // run_tests can execute the host's configured command when the model omits
  // one. Materialize that command before review so the visible and executed
  // strings agree.
  if (name === "run_tests" && !args["command"] && configuredTestCommand) {
    args["command"] = configuredTestCommand;
  }
  const binding = toolCallBinding(name, args);
  if (binding === null) return { ok: false, error: "configured test command is invalid" };
  return { ok: true, args, binding };
}

/** Canonical form after tool-registry validation, independent of object key order. */
export function toolCallBinding(name: string, rawArgs: unknown): string | null {
  const validation = validateToolCall(name, rawArgs);
  return validation.ok ? JSON.stringify([name, validation.args]) : null;
}

/** Render every byte of a command without letting terminal controls take effect. */
export function terminalSafeReview(value: string, preserveNewlines = true): string {
  return value.replace(/[\\\x00-\x1f\x7f-\x9f\u2028\u2029\p{Cf}]/gu, (character) => {
    if (character === "\\") return "\\\\";
    if (character === "\n") return preserveNewlines ? "\n" : "\\n";
    if (character === "\t") return "\\t";
    if (character === "\r") return "\\r";
    const code = character.codePointAt(0)!;
    return code <= 0xff ? `\\x${code.toString(16).padStart(2, "0")}` : `\\u${code.toString(16).padStart(4, "0")}`;
  });
}

const REVIEW_TITLE: Readonly<Record<string, string>> = {
  run_shell: "Run command", run_tests: "Run tests", git_commit: "Commit changes",
  write_file: "Write file", patch_file: "Edit file",
};

const PREVIEW_ROWS = 12;

function contentPreview(content: string): string {
  const rows = content.replace(/\n$/, "").split("\n");
  const shown = rows.slice(0, PREVIEW_ROWS).map((row) => `\n    + ${terminalSafeReview(row.slice(0, 160))}${row.length > 160 ? " …" : ""}`).join("");
  const more = rows.length > PREVIEW_ROWS ? `\n    … ${rows.length - PREVIEW_ROWS} more lines` : "";
  return `\n  ${rows.length} ${rows.length === 1 ? "line" : "lines"}, ${Buffer.byteLength(content, "utf8")} B${shown}${more}`;
}

/** What the operator is asked to approve: every byte of the call that matters,
 * escaped, with the place it runs. The question itself belongs to the prompt. */
export function formatToolApprovalReview(
  name: string,
  args: ValidatedToolArgs,
  shellCwd: string,
  fileRoot: string,
  patchPreview?: string,
): string {
  const shell = name === "run_shell" || name === "run_tests";
  const detail = args[shell ? "command" : name === "git_commit" ? "message" : "path"];
  const raw = typeof detail === "string" ? detail : "";
  const safe = terminalSafeReview(raw);
  const rows = safe.split("\n");
  const body = raw.length === 0 ? "    (no command configured)"
    : rows.length === 1 ? `    ${rows[0]}`
      : rows.map((line, index) => `  ${String(index + 1).padStart(3)} | ${line}`).join("\n");
  const place = shell ? `Shell cwd: ${terminalSafeReview(shellCwd, false)}` : `File root: ${terminalSafeReview(fileRoot, false)}`;
  const elsewhere = shell && shellCwd !== fileRoot ? `\n  File root: ${terminalSafeReview(fileRoot, false)}` : "";
  const escaped = safe !== raw ? "\n  (control characters and backslashes are shown escaped)" : "";
  const content = name === "write_file" && typeof args["content"] === "string" ? args["content"] : null;
  const size = content === null ? "" : contentPreview(content);
  const diff = name === "patch_file" && patchPreview ? `\nAffected diff:\n${terminalSafeReview(patchPreview)}` : "";
  return `\n▌ ${REVIEW_TITLE[name] ?? name}? · Model-requested ${name}\n${body}\n  ${place}${elsewhere}${size}${escaped}${diff}\n`;
}

export const MAX_DENIAL_FEEDBACK_BYTES = 512;

/** Feedback is inert tool-result text, never a command or an approval. */
export function boundedDenialFeedback(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const cleaned = raw.replace(/[\r\n\t]+/g, " ")
    .replace(/[\x00-\x1f\x7f-\x9f\u2028\u2029\p{Cf}]/gu, "").trim();
  let bounded = "";
  for (const character of cleaned) {
    if (Buffer.byteLength(bounded + character, "utf8") > MAX_DENIAL_FEEDBACK_BYTES) break;
    bounded += character;
  }
  return bounded || null;
}

export interface ToolApprovalVerdict {
  readonly callId: string;
  readonly approved: boolean;
  /** Present only for a declined, interactive call. */
  readonly feedback?: string;
}

/** Existing embedders may still return a boolean; bind it to this exact call. */
export function bindToolApprovalVerdict(callId: string, decision: ToolApprovalVerdict | boolean): ToolApprovalVerdict {
  if (typeof decision === "boolean") return { callId, approved: decision };
  if (decision.callId !== callId) return { callId, approved: false };
  if (decision.approved) return { callId, approved: true };
  const feedback = boundedDenialFeedback(decision.feedback);
  return { callId, approved: false, ...(feedback ? { feedback } : {}) };
}

export function deniedToolResult(name: string, verdict: ToolApprovalVerdict): { output: string; exitCode: number } {
  const base = `[denied: ${name} not approved by user]`;
  return { output: verdict.feedback ? `${base}\nOperator instruction for this denied call: ${verdict.feedback}` : base, exitCode: 1 };
}

export type ToolApprovalChoice = "once" | "session" | "workspace" | "deny";

export interface ToolApprovalPrompt {
  readonly review: string;
  /** What "always" would cover, or null when this call must be asked each time. */
  readonly offer: ApprovalOffer | null;
  readonly risky: boolean;
}

export interface ToolApprovalRequest {
  callId: string;
  name: string;
  args: ValidatedToolArgs;
  permissionMode: PermissionMode;
  autoApply: boolean;
  yes: boolean;
  isTty: boolean;
  shellCwd: string;
  fileRoot: string;
  patchPreview?: string;
  confirm: (review: string) => Promise<boolean>;
  /** Interactive prompt with "always" choices. Without it, `confirm` asks y/N. */
  choose?: (prompt: ToolApprovalPrompt) => Promise<ToolApprovalChoice>;
  /** Operator-granted rules and session mode; consulted only where the gate
   * would otherwise prompt, so it can never widen a refusal. */
  session?: ApprovalSession;
  /** The call runs without a prompt; `reason` says why, for the transcript. */
  onAutoApprove?: (reason: string) => void;
  feedback?: () => Promise<string | null>;
  onDeny: () => void;
}

export async function requestToolApproval(request: ToolApprovalRequest): Promise<ToolApprovalVerdict> {
  const outcome = decideGate(request.name, request.permissionMode, request.autoApply, {
    yes: request.yes,
    isTty: request.isTty,
  });
  const approved: ToolApprovalVerdict = { callId: request.callId, approved: true };
  if (outcome === "allow") return approved;
  if (outcome === "deny") {
    request.onDeny();
    return { callId: request.callId, approved: false };
  }
  const decision = request.session?.decide(request.name, request.args, request.shellCwd)
    ?? { allow: false as const, risky: false, offer: null };
  if (decision.allow) {
    request.onAutoApprove?.(decision.reason);
    return approved;
  }
  const review = formatToolApprovalReview(request.name, request.args, request.shellCwd, request.fileRoot, request.patchPreview);
  if (request.choose) {
    const choice = await request.choose({ review, offer: decision.offer, risky: decision.risky });
    if (choice !== "deny") {
      if (choice !== "once" && decision.offer && request.session?.grant(decision.offer, choice) === false) {
        request.onAutoApprove?.("remembered for this session only; the approvals file could not be written");
      }
      return approved;
    }
  } else if (await request.confirm(`${review}Declining offers an optional one-call instruction.\nRun this exact tool call? [y/N] `)) return approved;
  const feedback = boundedDenialFeedback(await request.feedback?.());
  return { callId: request.callId, approved: false, ...(feedback ? { feedback } : {}) };
}
