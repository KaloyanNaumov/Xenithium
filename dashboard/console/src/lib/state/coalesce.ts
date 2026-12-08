/**
 * A task asked for often but run seldom: at most one run at a time, runs at least `minGapMs` apart, and the last ask
 * is never lost (an ask during a run runs once more after it, an ask inside the gap runs when the gap is over).
 */
export class CoalescedTask {
  private timer: ReturnType<typeof setTimeout> | null = null;
  private running = false;
  private askedWhileRunning = false;
  private lastStartMs = -Infinity;
  private readonly task: () => Promise<void>;
  private readonly minGapMs: number;
  private readonly nowMs: () => number;

  constructor(task: () => Promise<void>, minGapMs: number, nowMs: () => number = () => performance.now()) {
    this.task = task;
    this.minGapMs = minGapMs;
    this.nowMs = nowMs;
  }

  request(): void {
    if (this.running) {
      this.askedWhileRunning = true;
      return;
    }
    if (this.timer !== null) return;
    const waitMs = Math.max(0, this.lastStartMs + this.minGapMs - this.nowMs());
    this.timer = setTimeout(() => void this.run(), waitMs);
  }

  /** Drops a waiting run (a run under way finishes, but does not run again). */
  cancel(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.askedWhileRunning = false;
  }

  private async run(): Promise<void> {
    this.timer = null;
    this.running = true;
    this.lastStartMs = this.nowMs();
    try {
      await this.task();
    } catch {
      // the task reports its own failures; the next ask tries again
    } finally {
      this.running = false;
      if (this.askedWhileRunning) {
        this.askedWhileRunning = false;
        this.request();
      }
    }
  }
}
