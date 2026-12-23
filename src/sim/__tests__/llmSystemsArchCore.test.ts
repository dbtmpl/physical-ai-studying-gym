import { describe, it, expect } from "vitest";
import {
  computeDistributed5dParallelism,
  computeSubquadraticSsmAndDeltanet,
  computeSparseMoeRouting,
  computeLlmServingPagedSpecPtq
} from "../llmSystemsArchCore";

describe("LLM Systems Architecture Core Simulation Suite", () => {
  it("verifies Distributed 5D Parallelism memory and ZeRO stages", () => {
    const resZero0 = computeDistributed5dParallelism({ zeroStage: 0, modelParamsB: 7 });
    const resZero3 = computeDistributed5dParallelism({ zeroStage: 3, modelParamsB: 7 });

    expect(resZero3.totalMemGiB).toBeLessThan(resZero0.totalMemGiB);
    expect(resZero3.fitsIn80GiB).toBe(true);
    expect(resZero0.bubbleFraction).toBeCloseTo((2 - 1) / (8 + 2 - 1), 8);
    expect(resZero0.scheduleBlocks.length).toBe(2 * 2 * 8);
    // Verify no overlapping slots on the same pipeline stage
    for (let s = 0; s < 2; s++) {
      const stageBlocks = resZero0.scheduleBlocks
        .filter((b) => b.stage === s)
        .sort((a, b) => a.startSlot - b.startSlot);
      for (let i = 1; i < stageBlocks.length; i++) {
        expect(stageBlocks[i].startSlot).toBeGreaterThanOrEqual(stageBlocks[i - 1].endSlot);
      }
    }
    expect(resZero0.commOverheadPct).toBeGreaterThanOrEqual(0);
    expect(resZero0.commOverheadPct).toBeLessThanOrEqual(95);
    expect(resZero0.estimatedMfu).toBeGreaterThanOrEqual(0.05);
    expect(resZero0.estimatedMfu).toBeLessThanOrEqual(0.65);
  });

  it("verifies subquadratic SSM selectivity and DeltaNet recall over Linear Attention", () => {
    const resLti = computeSubquadraticSsmAndDeltanet({ selectiveStrength: 0.1, assocPairs: 6 });
    const resSel = computeSubquadraticSsmAndDeltanet({ selectiveStrength: 1.0, assocPairs: 6 });

    expect(resSel.selectiveRetentionErr).toBeLessThan(resLti.ltiRetentionErr);
    expect(resSel.deltaNetRecallMse).toBeLessThan(resSel.linearRecallMse);
    expect(resSel.crossoverSeqLen).toBeGreaterThan(0);
  });

  it("verifies Sparse MoE routing entropy and dropped tokens with auxiliary loss", () => {
    const resNoAux = computeSparseMoeRouting({ auxAlpha: 0.0 });
    const resWithAux = computeSparseMoeRouting({ auxAlpha: 0.8 });

    expect(resWithAux.normalizedEntropy).toBeGreaterThan(resNoAux.normalizedEntropy);
    expect(resWithAux.droppedTokens).toBeLessThanOrEqual(resNoAux.droppedTokens);
    expect(resWithAux.auxLossValue).toBeGreaterThan(0);
  });

  it("verifies LLM serving paged memory waste, speculative decoding, and AWQ quantization", () => {
    const resPaged = computeLlmServingPagedSpecPtq({ usePagedKv: true, quantBits: 4, useAwqScale: true });
    const resContig = computeLlmServingPagedSpecPtq({ usePagedKv: false, quantBits: 4, useAwqScale: false });

    expect(resPaged.activeWastePct).toBeLessThan(resContig.contiguousWastePct);
    const expectedExact = (1 - Math.pow(0.75, 5)) / (1 - 0.75);
    expect(resPaged.expectedTokens).toBeCloseTo(expectedExact, 8);
    expect(resPaged.specSpeedup).toBeCloseTo(expectedExact / (1 + 4 * 0.1), 8);
    expect(resPaged.speedupCurve.length).toBe(10);
    expect(resPaged.awqQuantMse).toBeGreaterThan(0);
    expect(resPaged.awqQuantMse).toBeLessThan(resContig.naiveQuantMse);
    expect(resPaged.activeQuantMse).toBe(resPaged.awqQuantMse);
    expect(resPaged.loraParamPct).toBeCloseTo(((2 * 4096 * 16) / (4096 * 4096)) * 100, 8);
  });
});
