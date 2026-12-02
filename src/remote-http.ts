/**
 * Bounded JSON POST shared by remote model clients. Callers validate their URL
 * and response schema. One attempt, no redirects, no response/error text escapes.
 * Limits apply to encoded request bytes and streamed response bytes, not tokens.
 */
const MAX_REQUEST_BYTES = 2 * 1024 * 1024;
const MAX_RESPONSE_BYTES = 8 * 1024 * 1024;
/**
 * Per-request timeout. A pool that unloaded an idle model needs 5-30 s to cold-load it
 * before answering, so the default leaves room for that plus one batched call.
 * Override with QMD_REMOTE_TIMEOUT_MS (1 s .. 10 min).
 */
export function remoteTimeoutMs(env: string | undefined = process.env.QMD_REMOTE_TIMEOUT_MS): number {
  if (env === undefined || env.trim() === "") return 90_000;
  const v = Number(env);
  return Number.isInteger(v) && v >= 1_000 && v <= 600_000 ? v : 90_000;
}

/**
 * The remote model service failed to answer (unreachable, non-2xx such as a paused pool,
 * timeout, malformed response). Not raised for caller aborts. Search paths treat it as
 * "degrade this leg", never as "fail the query".
 */
export class RemoteModelUnavailableError extends Error {
  constructor(message = "Remote model request failed") {
    super(message);
    this.name = "RemoteModelUnavailableError";
  }
}

export function isRemoteModelUnavailable(error: unknown): error is RemoteModelUnavailableError {
  return error instanceof RemoteModelUnavailableError;
}

export async function postModelJson(
  url: string,
  payload: unknown,
  apiKeyEnv?: string,
  callerSignal?: AbortSignal,
): Promise<unknown> {
  const body = JSON.stringify(payload);
  if (Buffer.byteLength(body, "utf8") > MAX_REQUEST_BYTES) {
    throw new Error("Remote model request exceeds byte limit");
  }
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKeyEnv !== undefined) {
    const key = process.env[apiKeyEnv];
    if (!key || !/^[\x21-\x7e]+$/.test(key)) {
      throw new Error("Remote model credential unavailable");
    }
    headers.Authorization = `Bearer ${key}`;
  }
  const controller = new AbortController();
  const signal = callerSignal
    ? AbortSignal.any([callerSignal, controller.signal])
    : controller.signal;
  const timer = setTimeout(() => controller.abort(), remoteTimeoutMs());
  timer.unref();
  let cancelBody: (() => Promise<void>) | undefined;
  try {
    signal.throwIfAborted();
    const response = await fetch(url, { method: "POST", headers, body, signal, redirect: "error" });
    signal.throwIfAborted();
    if (!response.ok) throw new Error();
    const length = response.headers.get("content-length");
    if (length !== null && (!/^\d+$/.test(length) || Number(length) > MAX_RESPONSE_BYTES)) throw new Error();
    if (!response.body) throw new Error();
    const reader = response.body.getReader();
    cancelBody = () => reader.cancel();
    const chunks: Uint8Array[] = [];
    let bytes = 0;
    while (true) {
      const { done, value } = await reader.read();
      signal.throwIfAborted();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > MAX_RESPONSE_BYTES) throw new Error();
      chunks.push(value);
    }
    const result: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks, bytes)));
    signal.throwIfAborted();
    return result;
  } catch {
    // A caller abort stays a plain abort; our own timeout counts as "unavailable".
    if (callerSignal?.aborted) throw new Error("Remote model request aborted");
    throw new RemoteModelUnavailableError();
  } finally {
    clearTimeout(timer);
    // Cancel unread data on failure, including rejected Content-Length headers.
    if (cancelBody) await cancelBody().catch(() => {});
    controller.abort();
  }
}
