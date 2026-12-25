import { describe, it, expect } from "vitest";
import {
  computeDistributed5dParallelism,
  computeSubquadraticSsmAndDeltanet,
  computeSparseMoeRouting,
  computeLlmServingPagedSpecPtq,
  computePeftQloraAndModelMerging,
  computeTokenizationLongContextData,
  computeInContextInductionAndFim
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

    const resSlowBw = computeDistributed5dParallelism({
      modelParamsB: 13,
      zeroStage: 2,
      dpDegree: 2,
      tpDegree: 2,
      ppDegree: 4,
      cpDegree: 1,
      microbatchesM: 12,
      seqLen: 4096,
      interNodeBwGBps: 50
    });
    const resFastBw = computeDistributed5dParallelism({
      modelParamsB: 13,
      zeroStage: 2,
      dpDegree: 2,
      tpDegree: 2,
      ppDegree: 4,
      cpDegree: 1,
      microbatchesM: 12,
      seqLen: 4096,
      interNodeBwGBps: 300
    });
    expect(resSlowBw.commOverheadPct).toBeGreaterThan(40);
    expect(resFastBw.commOverheadPct).toBeLessThan(18);
    expect(resSlowBw.estimatedMfu).toBeLessThan(0.30);
    expect(resFastBw.estimatedMfu).toBeGreaterThan(0.40);

    const resSingleGpu = computeDistributed5dParallelism({
      modelParamsB: 7,
      zeroStage: 0,
      dpDegree: 1,
      tpDegree: 1,
      ppDegree: 1,
      cpDegree: 1
    });
    expect(resSingleGpu.commOverheadPct).toBe(0);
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
    expect(resPaged.h100PeakTflops).toBe(989);
    expect(resPaged.h100RidgePoint).toBe(295);
    expect(resPaged.rooflineCurve.length).toBe(8);
    expect(resPaged.rooflineCurve.map((p) => p.batch)).toEqual([1, 2, 4, 8, 16, 32, 64, 128]);
    expect(resPaged.rooflineCurve[0].attainableTflops).toBeCloseTo(3.35, 6);
    expect(resPaged.rooflineCurve[7].isComputeBound).toBe(false);
  });

  it("verifies L.3 Context Parallelism & Activation Checkpointing extensions", () => {
    const base = computeDistributed5dParallelism({ modelParamsB: 7, cpDegree: 1, activationCheckpointing: "none" });
    const cp4Sel = computeDistributed5dParallelism({ modelParamsB: 7, cpDegree: 4, activationCheckpointing: "selective" });
    const cp4Full = computeDistributed5dParallelism({ modelParamsB: 7, cpDegree: 4, activationCheckpointing: "full" });

    expect(base.ringAllReduceMB).toBe(0);
    expect(base.effectiveFlopOverheadPct).toBe(0);

    expect(cp4Sel.activationGiB).toBeCloseTo(base.activationGiB / 4 * 0.5, 6);
    expect(cp4Sel.ringAllReduceMB).toBeGreaterThan(0);
    expect(cp4Sel.effectiveFlopOverheadPct).toBe(12);

    expect(cp4Full.activationGiB).toBeLessThan(cp4Sel.activationGiB);
    expect(cp4Full.effectiveFlopOverheadPct).toBe(33);
  });

  it("verifies L.4 TTT-RNN inner-loop gradient descent and L.5 Hybrid Attention-MoE tradeoff", () => {
    const tttNoLr = computeSubquadraticSsmAndDeltanet({ assocPairs: 6, tttInnerLr: 0.0 });
    const tttFast = computeSubquadraticSsmAndDeltanet({ assocPairs: 6, tttInnerLr: 0.5 });

    expect(tttFast.tttLossTrace.length).toBe(6);
    expect(tttFast.tttStepErrors.length).toBe(6);
    expect(tttFast.tttRecallErr).toBeLessThan(tttNoLr.tttRecallErr);
    for (let i = 0; i < 6; i++) {
      expect(tttFast.tttStepErrors[i]).toBeLessThanOrEqual(tttFast.tttLossTrace[i] + 1e-9);
    }

    const pureSsm = computeSparseMoeRouting({ hybridAttnRatio: 0.0 });
    const hybridQuarter = computeSparseMoeRouting({ hybridAttnRatio: 0.25 });
    const pureAttn = computeSparseMoeRouting({ hybridAttnRatio: 1.0 });

    expect(hybridQuarter.hybridCurve.length).toBe(9);
    expect(pureSsm.hybridKvCacheGiB).toBeLessThan(hybridQuarter.hybridKvCacheGiB);
    expect(hybridQuarter.hybridKvCacheGiB).toBeLessThan(pureAttn.hybridKvCacheGiB);
    expect(hybridQuarter.hybridLongRecall).toBeGreaterThan(pureSsm.hybridLongRecall);
    expect(pureAttn.hybridLongRecall).toBeGreaterThanOrEqual(hybridQuarter.hybridLongRecall);
  });

  it("verifies L.10 PEFT HBM ledger, exact Jacobi SVD, Quantization & Model Merging", () => {
    const resFull70 = computePeftQloraAndModelMerging({ modelBillions: 70, method: "full" });
    const resLora70 = computePeftQloraAndModelMerging({ modelBillions: 70, method: "lora" });
    const resQlora70 = computePeftQloraAndModelMerging({ modelBillions: 70, method: "qlora" });
    const resGalore7 = computePeftQloraAndModelMerging({ modelBillions: 7, method: "galore" });

    expect(resFull70.fits80GiB).toBe(false);
    expect(resLora70.fits80GiB).toBe(false);
    expect(resQlora70.fits80GiB).toBe(true);
    expect(resGalore7.fits80GiB).toBe(true);

    // SVD rank error strictly decreases to 0 at rank 64
    expect(resQlora70.svdCurve.map((p) => p.rank)).toEqual([1, 2, 4, 8, 16, 32, 64]);
    for (let i = 1; i < resQlora70.svdCurve.length; i++) {
      expect(resQlora70.svdCurve[i].relFrobError).toBeLessThanOrEqual(resQlora70.svdCurve[i - 1].relFrobError + 1e-12);
    }
    expect(resQlora70.svdCurve[resQlora70.svdCurve.length - 1].relFrobError).toBeLessThan(1e-6);

    // Quantization MSE ordering: AWQ < naive uniform, INT8 < INT4, BF16 < INT8
    expect(resQlora70.awqQuantMse).toBeLessThan(resQlora70.naiveQuantMse);
    expect(resQlora70.nf4QuantMse).toBeLessThan(resQlora70.naiveQuantMse);
    const resInt8 = computePeftQloraAndModelMerging({ quantBits: 8 });
    const resBf16 = computePeftQloraAndModelMerging({ quantBits: 16 });
    expect(resInt8.naiveQuantMse).toBeLessThan(resQlora70.naiveQuantMse);
    expect(resBf16.naiveQuantMse).toBeLessThan(resInt8.naiveQuantMse);

    // Merging: conflictNorm grows with angle; SLERP/TIES retain tasks better than naive sum at high conflict
    const sumHigh = computePeftQloraAndModelMerging({ mergeMethod: "sum", mergeConflictDeg: 140 });
    const tiesHigh = computePeftQloraAndModelMerging({ mergeMethod: "ties", mergeConflictDeg: 140 });
    const slerpHigh = computePeftQloraAndModelMerging({ mergeMethod: "slerp", mergeConflictDeg: 140, mergeLambda: 0.5 });
    const aligned = computePeftQloraAndModelMerging({ mergeMethod: "slerp", mergeConflictDeg: 10 });

    expect(slerpHigh.conflictNorm).toBeGreaterThan(aligned.conflictNorm);
    expect(slerpHigh.taskARetain).toBeGreaterThan(sumHigh.taskARetain);
    expect(tiesHigh.taskARetain).toBeGreaterThan(sumHigh.taskARetain);
  });

  it("verifies L.12 BPE tokenization, Context Extrapolation, Sink, MLA & Model Collapse", () => {
    const bpe0 = computeTokenizationLongContextData({ bpeMerges: 0, extMethod: "rope", sinkEnabled: false });
    const bpe16 = computeTokenizationLongContextData({ bpeMerges: 16, extMethod: "yarn", sinkEnabled: true, mlaRankRatio: 0.125 });

    // Greedy BPE reduces token count & increases bytes/token while normalized BPB stays invariant
    expect(bpe16.vocabSize).toBe(256 + 16);
    expect(bpe16.tokenCount).toBeLessThan(bpe0.tokenCount);
    expect(bpe16.bytesPerToken).toBeGreaterThan(bpe0.bytesPerToken);
    expect(bpe16.bpbNormalized).toBeCloseTo(bpe0.bpbNormalized, 8);
    expect(bpe16.rawPplExample).toBeGreaterThan(bpe0.rawPplExample);

    // YaRN outperforms unscaled RoPE past trainLenK=4
    expect(bpe16.extrapolationMeanScore).toBeGreaterThan(bpe0.extrapolationMeanScore);
    const farPoint = bpe16.extrapolationCurve[bpe16.extrapolationCurve.length - 1];
    expect(farPoint.yarnScore).toBeGreaterThan(farPoint.ropeScore);
    expect(farPoint.ntkScore).toBeGreaterThan(farPoint.ropeScore);

    // Attention Sink & MLA compression
    expect(bpe16.sinkCollapseError).toBeLessThan(bpe0.sinkCollapseError);
    expect(bpe16.mlaKvBytesPerToken).toBeLessThan(bpe16.mhaKvBytesPerToken);
    expect(bpe16.mlaCompressionRatio).toBeGreaterThan(3);

    // Muennighoff diminishing effective data + Model collapse variance contraction across G=0..10
    expect(bpe16.muennighoffCurve.length).toBe(12);
    expect(bpe16.muennighoffCurve[11].effectiveRatio).toBeLessThan(bpe16.muennighoffCurve[11].nominalRatio);
    expect(bpe16.collapseCurve.length).toBe(11);
    expect(bpe16.collapseCurve[10].empiricalVar).toBeLessThan(bpe16.collapseCurve[0].empiricalVar);
    expect(bpe16.collapseCurve[10].theoreticalVar).toBeLessThan(bpe16.collapseCurve[0].theoreticalVar);
  });

  it("verifies L.13 Induction Heads, In-Context Linear Regression & FIM/Execution Retry", () => {
    const sharp = computeInContextInductionAndFim({ headSharpness: 8.0, iclShotsK: 12, fimEnabled: true, execRetries: 4 });
    const diffuse = computeInContextInductionAndFim({ headSharpness: 0.5, iclShotsK: 2, fimEnabled: false, execRetries: 1 });

    expect(sharp.tokens).toEqual(["A", "B", "C", "D", "A"]);
    expect(sharp.layer1Attn.length).toBe(5);
    expect(sharp.layer2Attn.length).toBe(5);
    expect(sharp.targetBProb).toBeGreaterThan(diffuse.targetBProb);
    expect(sharp.targetBProb).toBeGreaterThan(0.95);
    expect(sharp.entropy).toBeLessThan(diffuse.entropy);

    // In-context regression MSE drops as shots k grows past d=4
    expect(sharp.iclMseCurve.length).toBe(16);
    expect(sharp.activeRidgeMse).toBeLessThan(diffuse.activeRidgeMse);
    expect(sharp.activeGdMse).toBeLessThan(diffuse.activeGdMse);

    // FIM accuracy > L2R and retry success follows 1 - (1 - p)^retries
    expect(sharp.fimAccuracy).toBeGreaterThan(sharp.l2rAccuracy);
    expect(sharp.activeContextAcc).toBe(sharp.fimAccuracy);
    expect(diffuse.activeContextAcc).toBe(diffuse.l2rAccuracy);
    expect(sharp.retrySuccessRate).toBeCloseTo(1 - Math.pow(1 - sharp.basePassRate, 4), 8);
    expect(sharp.retrySuccessRate).toBeGreaterThan(diffuse.retrySuccessRate);
  });
});
