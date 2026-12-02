/**
 * Self-hosted reranker over the llama.cpp / Jina-style `POST {apiBase}/rerank` API,
 * selected explicitly by an http[s] API-base#model-id rerank URI, e.g.
 *   http://127.0.0.1:8302/v1#zerank-2
 * One batched request per query: the server already spreads a batch over its slots,
 * and concurrent single-document calls only contend for the same GPU.
 */
import { createHash } from "node:crypto";
import type { RerankDocument, RerankResult } from "./llm.js";
import { postModelJson, RemoteModelUnavailableError } from "./remote-http.js";
import { isRemoteEmbedModel, parseRemoteEmbedUri } from "./remote-embed.js";

const MAX_DOCS = 128;
const MAX_DOC_BYTES = 64 * 1024;

export type RemoteRerankOptions = {
  revision?: string;
  /** Environment variable NAME, never a credential value. Absent means keyless. */
  apiKeyEnv?: string;
};

export function isRemoteRerankModel(uri: string): boolean {
  return isRemoteEmbedModel(uri);
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export class RemoteReranker {
  private readonly endpoint: ReturnType<typeof parseRemoteEmbedUri>;
  private readonly apiKeyEnv?: string;
  readonly modelName: string;

  constructor(uri: string, options: RemoteRerankOptions = {}) {
    this.endpoint = parseRemoteEmbedUri(uri);
    if (options.apiKeyEnv !== undefined && !/^[A-Za-z_][A-Za-z0-9_]{0,127}$/.test(options.apiKeyEnv)) {
      throw new Error("Invalid remote rerank options");
    }
    this.apiKeyEnv = options.apiKeyEnv ?? process.env.QMD_REMOTE_API_KEY_ENV ?? undefined;
    // Cache identity: endpoint + model + revision. A different deployment of the same
    // model name is a different scorer, so llm_cache entries must not be shared.
    const identity = JSON.stringify([this.endpoint.apiBase, this.endpoint.modelId, options.revision ?? "", "rerank/v1"]);
    this.modelName = `remote-rerank:${createHash("sha256").update(identity).digest("hex")}`;
  }

  async rerank(query: string, documents: RerankDocument[], signal?: AbortSignal): Promise<RerankResult> {
    signal?.throwIfAborted();
    if (typeof query !== "string" || !query.length || !Array.isArray(documents)) {
      throw new Error("Invalid remote rerank inputs");
    }
    if (documents.length === 0) return { results: [], model: this.modelName };
    if (documents.length > MAX_DOCS) {
      throw new Error(`Remote rerank limit is ${MAX_DOCS} documents per call; reduce candidateLimit (CLI -C)`);
    }
    // Score each distinct text once; map scores back to every doc that shares it.
    const textIndex = new Map<string, number>();
    const texts: string[] = [];
    const docSlot = documents.map(doc => {
      if (!doc || typeof doc.text !== "string" || typeof doc.file !== "string") throw new Error("Invalid remote rerank inputs");
      let text = doc.text;
      if (Buffer.byteLength(text, "utf8") > MAX_DOC_BYTES) text = Buffer.from(text, "utf8").subarray(0, MAX_DOC_BYTES).toString("utf8");
      let slot = textIndex.get(text);
      if (slot === undefined) {
        slot = texts.length;
        textIndex.set(text, slot);
        texts.push(text);
      }
      return slot;
    });

    const body = await postModelJson(`${this.endpoint.apiBase}/rerank`, {
      model: this.endpoint.modelId,
      query,
      documents: texts,
      top_n: texts.length,
    }, this.apiKeyEnv, signal);

    const invalid = () => new RemoteModelUnavailableError("Invalid remote rerank response");
    if (!record(body) || !Array.isArray(body.results) || body.results.length !== texts.length) throw invalid();
    const scores: number[] = new Array(texts.length);
    for (const item of body.results) {
      if (!record(item) || typeof item.index !== "number" || !Number.isInteger(item.index)
        || item.index < 0 || item.index >= texts.length || scores[item.index] !== undefined
        || typeof item.relevance_score !== "number" || !Number.isFinite(item.relevance_score)) throw invalid();
      scores[item.index] = item.relevance_score;
    }
    signal?.throwIfAborted();
    const results = documents
      .map((doc, index) => ({ file: doc.file, score: scores[docSlot[index]!]!, index }))
      .sort((a, b) => b.score - a.score);
    return { results, model: this.modelName };
  }
}
