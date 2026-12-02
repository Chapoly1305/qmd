import { afterEach, describe, expect, test, vi } from "vitest";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createStore, type CollectionConfig, type QMDStore } from "../src/index.js";
import { setNodeLlamaCppModuleForTest } from "../src/llm.js";
import { RemoteReranker } from "../src/remote-rerank.js";
import { RemoteModelUnavailableError, isRemoteModelUnavailable, remoteTimeoutMs } from "../src/remote-http.js";

const embedUri = "http://localhost:1234/v1#synthetic-embed";
const rerankUri = "http://localhost:1234/v1#synthetic-rerank";
const roots: string[] = [];
const stores: QMDStore[] = [];

afterEach(async () => {
  vi.restoreAllMocks();
  setNodeLlamaCppModuleForTest(null);
  delete process.env.QMD_RRF_WEIGHT;
  for (const store of stores.splice(0)) await store.close();
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function forbidNative() {
  const getLlama = vi.fn(() => { throw new Error("native model loading forbidden"); });
  const resolveModelFile = vi.fn(() => { throw new Error("model download forbidden"); });
  setNodeLlamaCppModuleForTest({ getLlama, resolveModelFile, LlamaChatSession: class { async prompt(): Promise<string> { throw new Error("forbidden"); } }, LlamaLogLevel: { error: 0 } });
  return { getLlama };
}

type Mode = { embed: "ok" | "down"; rerank: "ok" | "down" };

/** One fetch mock for both endpoints; `mode` can be flipped between calls. */
function mockPool(mode: Mode) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    const body = JSON.parse(String(init?.body));
    if (String(url).endsWith("/embeddings")) {
      if (mode.embed === "down") return new Response("paused", { status: 503 });
      return Response.json({ model: body.model, data: body.input.map((text: string, index: number) => ({
        index, embedding: /Garden|carrots|vegetable/.test(text) ? [0, 1] : [1, 0],
      })) });
    }
    if (String(url).endsWith("/rerank")) {
      if (mode.rerank === "down") return new Response("paused", { status: 503 });
      // Garden first, whatever the input order: proves the reranker decided.
      return Response.json({ results: body.documents.map((text: string, index: number) => ({
        index, relevance_score: /Garden|carrots/.test(text) ? 0.9 : 0.1,
      })) });
    }
    return new Response("not found", { status: 404 });
  });
}

function fixture() {
  const root = mkdtempSync(join(tmpdir(), "qmd-remote-rerank-"));
  roots.push(root);
  const docs = join(root, "docs");
  mkdirSync(docs);
  writeFileSync(join(docs, "stars.md"), "# Nebula\nA luminous cloud among distant stars and a vegetable patch.\n");
  writeFileSync(join(docs, "garden.md"), "# Garden\nGrowing carrots and cabbages among the stars.\n");
  const config: CollectionConfig = {
    collections: { docs: { path: docs, pattern: "**/*.md" } },
    models: { embed: embedUri, embedOptions: { dimensions: 2, revision: "v1" }, rerank: rerankUri },
  };
  return { config, dbPath: join(root, "index.sqlite") };
}

async function indexed(mode: Mode) {
  const f = fixture();
  const store = await createStore({ dbPath: f.dbPath, config: f.config });
  stores.push(store);
  await store.update();
  expect((await store.embed()).errors).toBe(0);
  return store;
}

const structured = [{ type: "lex" as const, query: "stars" }, { type: "vec" as const, query: "vegetable" }];

describe("remote reranker", () => {
  test("one batched call per query, identical texts scored once, scores mapped back by index", async () => {
    const http = vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      expect(body).toMatchObject({ model: "synthetic-rerank", query: "q", top_n: 2 });
      expect(body.documents).toEqual(["alpha", "beta"]);
      return Response.json({ results: [{ index: 1, relevance_score: 0.8 }, { index: 0, relevance_score: 0.2 }] });
    });
    const rr = new RemoteReranker(rerankUri);
    const out = await rr.rerank("q", [{ file: "a", text: "alpha" }, { file: "b", text: "beta" }, { file: "c", text: "alpha" }]);
    expect(http).toHaveBeenCalledTimes(1);
    expect(String(http.mock.calls[0]![0])).toBe("http://localhost:1234/v1/rerank");
    expect(out.results.map(r => [r.file, r.score])).toEqual([["b", 0.8], ["a", 0.2], ["c", 0.2]]);
    expect(out.model.startsWith("remote-rerank:")).toBe(true);
  });

  test("non-2xx (paused pool) and malformed responses are RemoteModelUnavailableError", async () => {
    const rr = new RemoteReranker(rerankUri);
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("paused", { status: 503 }));
    await expect(rr.rerank("q", [{ file: "a", text: "alpha" }])).rejects.toBeInstanceOf(RemoteModelUnavailableError);
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(Response.json({ results: [{ index: 5, relevance_score: 1 }] }));
    await expect(rr.rerank("q", [{ file: "a", text: "alpha" }])).rejects.toBeInstanceOf(RemoteModelUnavailableError);
  });

  test("a caller abort stays an abort, not 'unavailable'", async () => {
    const rr = new RemoteReranker(rerankUri);
    const controller = new AbortController();
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      controller.abort();
      return Response.json({ results: [{ index: 0, relevance_score: 1 }] });
    });
    const error = await rr.rerank("q", [{ file: "a", text: "alpha" }], controller.signal).catch(e => e);
    expect(isRemoteModelUnavailable(error)).toBe(false);
    expect(String(error.message)).toMatch(/abort/i);
  });

  test("QMD_REMOTE_TIMEOUT_MS: default 90 s, bounded, invalid values ignored", () => {
    expect(remoteTimeoutMs(undefined)).toBe(90_000);
    expect(remoteTimeoutMs("45000")).toBe(45_000);
    expect(remoteTimeoutMs("10")).toBe(90_000);
    expect(remoteTimeoutMs("abc")).toBe(90_000);
    expect(remoteTimeoutMs("9999999")).toBe(90_000);
  });
});

describe("search degrades when the remote pool is unavailable", () => {
  test("reranker down: structured search returns the RRF order, warns, caches nothing", async () => {
    const native = forbidNative();
    const mode: Mode = { embed: "ok", rerank: "ok" };
    const http = mockPool(mode);
    const store = await indexed(mode);
    const warn = vi.spyOn(process.stderr, "write").mockImplementation(() => true);

    mode.rerank = "down";
    const degraded = await store.search({ queries: structured, limit: 5 });
    expect(degraded.length).toBeGreaterThan(0);
    expect(warn.mock.calls.some(([m]) => String(m).includes("remote reranker unavailable"))).toBe(true);

    // Nothing was cached for the failed call: once the pool is back, the reranker is asked again.
    mode.rerank = "ok";
    process.env.QMD_RRF_WEIGHT = "0"; // pure reranker order, so the reranker's choice is visible
    const before = http.mock.calls.filter(([u]) => String(u).endsWith("/rerank")).length;
    const reranked = await store.search({ queries: structured, limit: 5 });
    const after = http.mock.calls.filter(([u]) => String(u).endsWith("/rerank")).length;
    expect(after).toBe(before + 1);
    expect(reranked[0]?.title).toBe("Garden");
    expect(native.getLlama).not.toHaveBeenCalled();
  });

  test("embedding down at query time: the vector leg is skipped, lexical results still come back", async () => {
    forbidNative();
    const mode: Mode = { embed: "ok", rerank: "ok" };
    mockPool(mode);
    const store = await indexed(mode);
    const warn = vi.spyOn(process.stderr, "write").mockImplementation(() => true);

    mode.embed = "down";
    mode.rerank = "down";
    const results = await store.search({ queries: structured, limit: 5 });
    expect(results.length).toBeGreaterThan(0);
    const lines = warn.mock.calls.map(([m]) => String(m));
    expect(lines.some(m => m.includes("remote query embedding unavailable"))).toBe(true);
    expect(lines.some(m => m.includes("remote reranker unavailable"))).toBe(true);
  });

  test("a non-remote error still fails the search", async () => {
    forbidNative();
    const mode: Mode = { embed: "ok", rerank: "ok" };
    mockPool(mode);
    const store = await indexed(mode);
    vi.spyOn(RemoteReranker.prototype, "rerank").mockRejectedValue(new Error("bug"));
    await expect(store.search({ queries: structured, limit: 5 })).rejects.toThrow("bug");
  });
});
