// A turn's absolute time limit, which stands still while the host waits for a
// person: reading an approval is not the model running away.

/** Longest silence from a local model. It must cover reading a long prompt on
 * a CPU, which emits nothing; streamed tokens reset it. */
export const DEFAULT_LOCAL_SILENCE_MS = 15 * 60_000;

export class TurnDeadline {
  private timer: ReturnType<typeof setTimeout> | undefined;
  private endsAt: number;
  private pausedAt: number | null = null;

  constructor(ms: number, private readonly onExpire: () => void) {
    this.endsAt = Date.now() + ms;
    this.arm();
  }

  get expired(): boolean { return this.pausedAt === null && Date.now() >= this.endsAt; }

  pause(): void {
    if (this.pausedAt !== null) return;
    this.pausedAt = Date.now();
    clearTimeout(this.timer);
  }

  resume(): void {
    if (this.pausedAt === null) return;
    this.endsAt += Date.now() - this.pausedAt;
    this.pausedAt = null;
    this.arm();
  }

  clear(): void { clearTimeout(this.timer); }

  private arm(): void {
    clearTimeout(this.timer);
    this.timer = setTimeout(this.onExpire, Math.max(1, this.endsAt - Date.now()));
    this.timer.unref?.();
  }
}

/** Wait for a person: no time limit, only cancellation. */
export function untilAborted<T>(work: () => T | PromiseLike<T>, signal?: AbortSignal): Promise<T> {
  const reason = (): Error => signal?.reason instanceof Error ? signal.reason : new DOMException("turn cancelled", "AbortError");
  if (signal?.aborted) return Promise.reject(reason());
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(reason());
    signal?.addEventListener("abort", onAbort, { once: true });
    Promise.resolve().then(work).then(resolve, reject).finally(() => signal?.removeEventListener("abort", onAbort));
  });
}
