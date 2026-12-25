// Read the desktop clipboard for Ctrl+V. Terminals normally paste on their own
// shortcut (Ctrl+Shift+V, Cmd+V) and send Ctrl+V through as a bare control
// byte, which the composer used to drop without a word.

import { execFile } from "node:child_process";

type Command = readonly [file: string, ...args: string[]];

/** Readers to try, best match for this session first. */
export function clipboardCommands(env: NodeJS.ProcessEnv = process.env, platform: NodeJS.Platform = process.platform): Command[] {
  const powershell: Command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "Get-Clipboard -Raw"];
  if (platform === "darwin") return [["pbpaste"]];
  if (platform === "win32") return [powershell];
  return [
    ...(env["WAYLAND_DISPLAY"] ? [["wl-paste", "--no-newline", "--type", "text"] as Command] : []),
    ...(env["DISPLAY"] ? [["xclip", "-selection", "clipboard", "-out"] as Command, ["xsel", "--clipboard", "--output"] as Command] : []),
    ...(env["WSL_DISTRO_NAME"] ? [powershell] : []),
    ...(env["TMUX"] ? [["tmux", "show-buffer"] as Command] : []),
  ];
}

function run([file, ...args]: Command): Promise<string | null> {
  return new Promise((resolve) => {
    execFile(file, args, { timeout: 2_000, maxBuffer: 8 * 1024 * 1024, encoding: "utf8", windowsHide: true },
      (error, stdout) => resolve(error || !stdout ? null : stdout));
  });
}

export async function readClipboard(commands: readonly Command[] = clipboardCommands()): Promise<string | null> {
  for (const command of commands) {
    const text = await run(command);
    if (text) return text;
  }
  return null;
}

/** Shown when nothing could be read. */
export function clipboardHint(env: NodeJS.ProcessEnv = process.env, platform: NodeJS.Platform = process.platform): string {
  if (platform === "darwin") return "Clipboard is empty. Cmd+V pastes from the terminal.";
  const install = platform === "linux" && !env["SSH_CONNECTION"]
    ? ` To make Ctrl+V work, install ${env["WAYLAND_DISPLAY"] ? "wl-clipboard" : "xclip"}.` : "";
  return `Could not read the clipboard. Paste with your terminal's shortcut, usually Ctrl+Shift+V.${install}`;
}
