import { describe, it, expect } from "vitest";
import {
  computeArVsMaskedDiffusion,
  computeVqCodebook,
  computeGumbelSimplex,
  computeTopKSubsetSampling,
  computeSinkhornKnopp,
  computeNriDiscreteGraphSampling
} from "../discreteSamplingCore";

describe("Discrete Sampling Core Simulation Kernels (D.4..D.6)", () => {
  it("D.4: computeArVsMaskedDiffusion finishes with 0 remaining masks and valid grammar", () => {
    const resAr = computeArVsMaskedDiffusion({ lengthL: 12, unmaskSteps: 12, mode: "ar" });
    const resRand = computeArVsMaskedDiffusion({ lengthL: 12, unmaskSteps: 12, mode: "masked_random" });
    const resConf = computeArVsMaskedDiffusion({ lengthL: 12, unmaskSteps: 12, mode: "masked_confident" });

    // Final snapshots should have no -1 masks
    const finalAr = resAr.snapshots[resAr.snapshots.length - 1];
    const finalRand = resRand.snapshots[resRand.snapshots.length - 1];
    const finalConf = resConf.snapshots[resConf.snapshots.length - 1];

    expect(finalAr.includes(-1)).toBe(false);
    expect(finalRand.includes(-1)).toBe(false);
    expect(finalConf.includes(-1)).toBe(false);

    // AR and confident propagation stay coherent (1.0) while random island unmasking creates phase seams
    expect(resAr.grammarValidity).toBe(1.0);
    expect(resConf.grammarValidity).toBe(1.0);
    expect(resRand.grammarValidity).toBeLessThan(resConf.grammarValidity);
  });

  it("D.4: computeVqCodebook with ema and deadReset achieves higher perplexity than naive VQ", () => {
    const naive = computeVqCodebook({ useEma: false, deadReset: false, steps: 25 });
    const improved = computeVqCodebook({ useEma: true, deadReset: true, steps: 25 });

    expect(improved.perplexity).toBeGreaterThanOrEqual(naive.perplexity);
    expect(improved.activeCodes).toBeGreaterThanOrEqual(naive.activeCodes);
    expect(improved.quantizationMse).toBeLessThan(10.0);
  });

  it("D.4: computeVqCodebook commitment loss scales with commitmentBeta", () => {
    const vq1 = computeVqCodebook({ commitmentBeta: 0.1, steps: 10 });
    const vq2 = computeVqCodebook({ commitmentBeta: 1.0, steps: 10 });
    expect(vq2.commitmentLoss).toBeGreaterThan(vq1.commitmentLoss);
  });

  it("D.4: computeArVsMaskedDiffusion mask fraction history decreases monotonically", () => {
    const res = computeArVsMaskedDiffusion({ lengthL: 12, unmaskSteps: 6, mode: "masked_confident" });
    for (let i = 1; i < res.maskFractionHistory.length; i++) {
      expect(res.maskFractionHistory[i]).toBeLessThanOrEqual(res.maskFractionHistory[i - 1]);
    }
  });

  it("D.5: computeGumbelSimplex satisfies simplex constraints and variance reduction", () => {
    const res = computeGumbelSimplex({ tau: 1.0, numSamples: 60 });
    
    for (const sample of res.simplexSamples) {
      const sum = sample[0] + sample[1] + sample[2];
      expect(Math.abs(sum - 1.0)).toBeLessThan(1e-10);
      expect(sample[0]).toBeGreaterThanOrEqual(0);
      expect(sample[1]).toBeGreaterThanOrEqual(0);
      expect(sample[2]).toBeGreaterThanOrEqual(0);
    }

    // Gumbel-Softmax gradient variance should be lower than REINFORCE variance
    expect(res.gumbelGradVar).toBeLessThan(res.reinforceGradVar);
  });

  it("D.5: computeGumbelSimplex sharpening occurs as tau drops", () => {
    const hot = computeGumbelSimplex({ tau: 2.0, numSamples: 40 });
    const cold = computeGumbelSimplex({ tau: 0.08, numSamples: 40 });

    const maxHot = hot.simplexSamples.reduce((acc, s) => acc + Math.max(...s), 0) / hot.simplexSamples.length;
    const maxCold = cold.simplexSamples.reduce((acc, s) => acc + Math.max(...s), 0) / cold.simplexSamples.length;

    expect(maxCold).toBeGreaterThan(maxHot);
  });

  it("D.5: computeTopKSubsetSampling relaxed inclusion sums strictly to kSelect", () => {
    const res = computeTopKSubsetSampling({ scores: [2.2, 1.8, 1.3, 0.9, 0.3, -0.2, -0.8, -1.4], kSelect: 3, tau: 0.5 });
    
    const sumInc = res.relaxedInclusion.reduce((a, b) => a + b, 0);
    expect(Math.abs(sumInc - 3.0)).toBeLessThan(1e-9);

    for (const val of res.relaxedInclusion) {
      expect(val).toBeGreaterThanOrEqual(0);
      expect(val).toBeLessThanOrEqual(1.0);
    }
  });

  it("D.6: computeSinkhornKnopp marginal errors decay and entropic cost bounds opt cost", () => {
    const res = computeSinkhornKnopp({ tau: 0.25, iterations: 25 });

    expect(res.rowError).toBeLessThan(1e-6);
    expect(res.colError).toBeLessThan(1e-6);
    expect(res.entropicCost).toBeGreaterThanOrEqual(res.optCost - 1e-9);
  });

  it("D.6: computeSinkhornKnopp entropic cost approaches optCost as tau drops", () => {
    const highTau = computeSinkhornKnopp({ tau: 1.5, iterations: 20 });
    const lowTau = computeSinkhornKnopp({ tau: 0.1, iterations: 20 });

    const gapHigh = highTau.entropicCost - highTau.optCost;
    const gapLow = lowTau.entropicCost - lowTau.optCost;

    expect(gapLow).toBeLessThan(gapHigh);
  });

  it("D.7: computeNriDiscreteGraphSampling is deterministic, beats fully-connected baseline, and respects klSparsityWeight", () => {
    const resA = computeNriDiscreteGraphSampling({
      temperature: 0.4,
      klSparsityWeight: 0.15,
      numRolloutSteps: 30,
      noiseLevel: 0.05,
      seed: 42
    });
    const resB = computeNriDiscreteGraphSampling({
      temperature: 0.4,
      klSparsityWeight: 0.15,
      numRolloutSteps: 30,
      noiseLevel: 0.05,
      seed: 42
    });

    expect(resA).toEqual(resB);
    expect(resA.rolloutMse).toBeLessThan(resA.fullyConnectedMse);
    expect(resA.edgeF1).toBeGreaterThan(0.75);
    expect(resA.klLoss).toBeGreaterThanOrEqual(0);
    expect(resA.trueTraj.length).toBe(4);
    expect(resA.predTraj.length).toBe(4);

    for (let i = 0; i < 4; i++) {
      expect(resA.trueTraj[i].length).toBe(31);
      expect(resA.predTraj[i].length).toBe(31);
      for (const pt of [...resA.trueTraj[i], ...resA.predTraj[i]]) {
        expect(Number.isFinite(pt[0])).toBe(true);
        expect(Number.isFinite(pt[1])).toBe(true);
      }
    }

    const lowSparse = computeNriDiscreteGraphSampling({
      temperature: 0.5,
      klSparsityWeight: 0.05,
      noiseLevel: 0.05,
      seed: 42
    });
    const highSparse = computeNriDiscreteGraphSampling({
      temperature: 0.5,
      klSparsityWeight: 1.5,
      noiseLevel: 0.05,
      seed: 42
    });
    expect(highSparse.sparsityPct).toBeLessThan(lowSparse.sparsityPct);
  });
});
