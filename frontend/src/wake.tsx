import React, { useEffect, useState } from "react";

/** Failed HTTP response, keeping the status so retry logic can tell "server asleep" from "bad request". */
export class HttpError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const RETRY_WINDOW_MS = 120_000;
const ATTEMPT_TIMEOUT_MS = 60_000;
const SLOW_AFTER_SECONDS = 4;

function isTemporary(err: unknown): boolean {
  if (err instanceof HttpError) return err.status === 408 || err.status === 429 || err.status >= 500;
  // fetch rejects with TypeError on network failure; AbortSignal.timeout rejects with TimeoutError
  return err instanceof TypeError || (err instanceof DOMException && err.name === "TimeoutError");
}

/** Repeats a request while the server is waking up. Gives up after two minutes or on a real error. */
export async function withRetry<T>(
  request: (signal: AbortSignal) => Promise<T>,
  stillWanted: () => boolean = () => true
): Promise<T> {
  const deadline = Date.now() + RETRY_WINDOW_MS;
  for (let delay = 2000; ; delay = Math.min(delay * 1.5, 8000)) {
    try {
      return await request(AbortSignal.timeout(ATTEMPT_TIMEOUT_MS));
    } catch (err) {
      if (!isTemporary(err) || !stillWanted() || Date.now() + delay > deadline) throw err;
      await new Promise((resolve) => setTimeout(resolve, delay));
      if (!stillWanted()) throw err;
    }
  }
}

function useElapsedSeconds(): number {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 500);
    return () => clearInterval(timer);
  }, []);
  return seconds;
}

/**
 * Loading notice. A warm server answers in under a second, so the "waking up"
 * explanation and the timer only appear when the wait is noticeably long.
 */
export function WakeNotice({ compact = false }: { compact?: boolean }) {
  const seconds = useElapsedSeconds();
  const slow = seconds >= SLOW_AFTER_SECONDS;
  const title = !slow ? "Finding open roles..." : seconds < 60 ? "Waking up the server" : "Still waking up";
  const detail =
    seconds < 60
      ? "It rests when nobody is using it. This can take up to a minute, and your jobs will appear on their own."
      : "This is taking longer than usual. We are still trying, so there is no need to reload.";

  return (
    <div className={compact ? "wake wake-compact" : "wake"}>
      <span className="wake-spinner" aria-hidden="true" />
      <div>
        <p className="wake-title" role="status">{title}</p>
        {slow && !compact && <p className="wake-detail">{detail}</p>}
      </div>
      {slow && <span className="wake-time" aria-hidden="true">{seconds}s</span>}
    </div>
  );
}
