/**
 * rrf-blend-weight.test.ts - RRF/reranker blend weight (QMD_RRF_WEIGHT)
 *
 * Run with: npx vitest run test/rrf-blend-weight.test.ts
 */

import { describe, test, expect } from "vitest";
import { parseRrfWeight, rrfBlendWeight } from "../src/store.js";

const blend = (rank: number, rerank: number, flat?: number) => {
  const w = rrfBlendWeight(rank, flat);
  return w * (1 / rank) + (1 - w) * rerank;
};

describe("parseRrfWeight", () => {
  test("unset or empty means default tiers", () => {
    expect(parseRrfWeight(undefined)).toBeUndefined();
    expect(parseRrfWeight("")).toBeUndefined();
    expect(parseRrfWeight("  ")).toBeUndefined();
  });

  test("accepts values in [0, 1]", () => {
    expect(parseRrfWeight("0")).toBe(0);
    expect(parseRrfWeight("0.3")).toBe(0.3);
    expect(parseRrfWeight("1")).toBe(1);
  });

  test("rejects non-numeric and out-of-range values", () => {
    expect(parseRrfWeight("abc")).toBeUndefined();
    expect(parseRrfWeight("-0.1")).toBeUndefined();
    expect(parseRrfWeight("1.5")).toBeUndefined();
    expect(parseRrfWeight("NaN")).toBeUndefined();
  });
});

describe("rrfBlendWeight", () => {
  test("default tiers by RRF rank", () => {
    expect(rrfBlendWeight(1)).toBe(0.75);
    expect(rrfBlendWeight(3)).toBe(0.75);
    expect(rrfBlendWeight(4)).toBe(0.60);
    expect(rrfBlendWeight(10)).toBe(0.60);
    expect(rrfBlendWeight(11)).toBe(0.40);
  });

  test("flat weight overrides every tier", () => {
    for (const rank of [1, 2, 5, 40]) expect(rrfBlendWeight(rank, 0.2)).toBe(0.2);
  });

  test("default tiers: reranker cannot displace RRF #1", () => {
    // worst case for rank 1 vs best case for rank 2
    expect(blend(1, 0)).toBeGreaterThan(blend(2, 1));
  });

  test("flat weight 0: order follows the reranker", () => {
    expect(blend(2, 0.9, 0)).toBeGreaterThan(blend(1, 0.1, 0));
  });
});
