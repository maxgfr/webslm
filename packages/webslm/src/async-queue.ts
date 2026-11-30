/** A push-based async iterable shared by the streaming APIs. */

/**
 * Values pushed by a producer, read by one consumer with `for await`. The
 * producer ends the queue, or fails it with an error the consumer rethrows
 * once the values pushed before it are read.
 */
export class AsyncQueue<T> {
  readonly #items: T[] = [];
  #wake: (() => void) | undefined;
  #done = false;
  #failed = false;
  #error: unknown;

  /** Whether the producer ended (or failed) the queue. */
  get done(): boolean {
    return this.#done;
  }

  push(value: T): void {
    if (this.#done) return;
    this.#items.push(value);
    this.#notify();
  }

  /** Ends the queue; later pushes are ignored. */
  end(): void {
    if (this.#done) return;
    this.#done = true;
    this.#notify();
  }

  /** Ends the queue with an error. */
  fail(error: unknown): void {
    if (this.#done) return;
    this.#failed = true;
    this.#error = error;
    this.end();
  }

  #notify(): void {
    const wake = this.#wake;
    this.#wake = undefined;
    wake?.();
  }

  /**
   * Yields the values until the queue ends. `onExit` runs when iteration
   * stops, including when the consumer leaves early (`break`, `return`, a
   * throw in the loop body).
   */
  async *iterate(onExit?: () => void): AsyncGenerator<T> {
    try {
      for (;;) {
        const next = this.#items.shift();
        if (next !== undefined) {
          yield next;
          continue;
        }
        if (this.#done) {
          if (this.#failed) throw this.#error;
          return;
        }
        await new Promise<void>((resolve) => {
          this.#wake = resolve;
        });
      }
    } finally {
      onExit?.();
    }
  }
}
