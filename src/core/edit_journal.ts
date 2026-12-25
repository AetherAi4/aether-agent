// What the model's file tools changed, turn by turn, so /undo can put it back.
// Kept in memory for this session only. Shell commands are not reversible and
// are only counted, so the user can be told what /undo did not cover.
import { lstatSync, readFileSync } from "node:fs";

export interface FileState { readonly bytes: Buffer; readonly mode: number }
export interface JournaledEdit {
  /** Workspace-relative path, checked again by the executor before any write. */
  readonly path: string;
  readonly abs: string;
  /** null: the file did not exist. */
  readonly before: FileState | null;
  readonly after: FileState | null;
  /** Folders the edit had to create, deepest first. */
  readonly createdDirs: readonly string[];
}
export interface JournaledTurn { readonly title: string; readonly commands: number; readonly edits: readonly JournaledEdit[] }

interface OpenTurn { title: string; commands: number; edits: Map<string, JournaledEdit> }

const MAX_TURNS = 20;
const MAX_BYTES = 64 * 1024 * 1024;

/** The file as it is now: null when missing, undefined when it is not a plain readable file. */
export function readFileState(abs: string): FileState | null | undefined {
  try {
    const stat = lstatSync(abs);
    return stat.isFile() ? { bytes: readFileSync(abs), mode: stat.mode & 0o777 } : undefined;
  } catch (error) { return (error as NodeJS.ErrnoException).code === "ENOENT" ? null : undefined; }
}

export function sameContent(a: FileState | null | undefined, b: FileState | null): boolean {
  return a === null || a === undefined || b === null ? a === b : a.bytes.equals(b.bytes);
}

export class EditJournal {
  private done: OpenTurn[] = [];
  private undone: OpenTurn[] = [];

  beginTurn(title: string): void {
    const last = this.done.at(-1);
    // A turn that edited nothing leaves nothing to undo.
    if (last && last.edits.size === 0) this.done.pop();
    this.done.push({ title, commands: 0, edits: new Map() });
    while (this.done.length > MAX_TURNS || (this.done.length > 1 && this.size() > MAX_BYTES)) this.done.shift();
  }

  /** Called by the file tools after a successful write. */
  record(edit: JournaledEdit): void {
    const turn = this.done.at(-1);
    if (!turn) return;
    this.undone = []; // new work: the old redo no longer applies
    const first = turn.edits.get(edit.abs);
    turn.edits.set(edit.abs, first
      ? { ...edit, before: first.before, createdDirs: [...edit.createdDirs, ...first.createdDirs] } : edit);
  }

  /** Follow a command that rewrites files this turn already edited (a formatter,
   * say). Returns the function to call when the command has finished. */
  beginCommand(): () => void {
    const turn = this.done.at(-1);
    if (!turn) return () => {};
    turn.commands++;
    const tracked = [...turn.edits.values()].filter((edit) => sameContent(readFileState(edit.abs), edit.after));
    return () => {
      for (const edit of tracked) {
        const now = readFileState(edit.abs);
        if (now !== undefined && !sameContent(now, edit.after)) turn.edits.set(edit.abs, { ...edit, after: now });
      }
    };
  }

  /** Take the newest turn with edits off the stack, ready to be applied in reverse. */
  takeUndo(): JournaledTurn | null {
    while (this.done.length && this.done.at(-1)!.edits.size === 0) this.done.pop();
    const turn = this.done.pop();
    return turn ? { ...turn, edits: [...turn.edits.values()] } : null;
  }

  takeRedo(): JournaledTurn | null {
    const turn = this.undone.pop();
    return turn ? { ...turn, edits: [...turn.edits.values()] } : null;
  }

  /** File a turn back after the edits in `applied` were undone or redone. */
  settle(turn: JournaledTurn, applied: readonly JournaledEdit[], direction: "undo" | "redo"): void {
    if (!applied.length) return;
    (direction === "undo" ? this.undone : this.done).push({
      title: turn.title, commands: turn.commands, edits: new Map(applied.map((edit) => [edit.abs, edit])) });
  }

  private size(): number {
    let total = 0;
    for (const turn of this.done) for (const edit of turn.edits.values()) total += (edit.before?.bytes.length ?? 0) + (edit.after?.bytes.length ?? 0);
    return total;
  }
}
