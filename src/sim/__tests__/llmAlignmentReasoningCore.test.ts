import { describe, it, expect } from "vitest";
import {
  computeRlhfBoltzmannAndDpo,
  computeReasoningTestTimeAndAdaptiveDepth,
  computeMultimodalRagAgentsAndSae,
} from "../llmAlignmentReasoningCore";

describe("LLM Alignment & Reasoning Core Simulation Kernels", () => {
  it("computeRlhfBoltzmannAndDpo meets all specifications", () => {
    const res = computeRlhfBoltzmannAndDpo({ beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 });
    
    // Sum to 1
    const piSum = res.piStar.reduce((a, b) => a + b, 0);
    expect(Math.abs(piSum - 1.0)).toBeLessThan(1e-5);
    
    // KL >= 0
    expect(res.klDiv).toBeGreaterThanOrEqual(0);

    // Goodhart peak at interior beta and drops as beta -> 0.03
    const lowBetaTrueReward = res.paretoCurve.find(p => Math.abs(p.beta - 0.03) < 0.01)?.trueReward ?? 0;
    const peakTrueReward = Math.max(...res.paretoCurve.map(p => p.trueReward));
    expect(peakTrueReward).toBeGreaterThan(lowBetaTrueReward);

    // Exact Bradley-Terry and DPO closed-form checks
    const expectedBt = 1 / (1 + Math.exp(-1.2));
    const expectedU = 0.25 * 1.0;
    const expectedLoss = Math.log1p(Math.exp(-expectedU));
    const expectedGrad = 0.25 * (1 - 1 / (1 + Math.exp(-expectedU)));
    expect(res.btProb).toBeCloseTo(expectedBt, 8);
    expect(res.dpoMarginU).toBeCloseTo(expectedU, 8);
    expect(res.dpoLoss).toBeCloseTo(expectedLoss, 8);
    expect(res.dpoGradWeight).toBeCloseTo(expectedGrad, 8);
    expect(res.paretoCurve.length).toEqual(24);
    expect(res.dpoCurve.length).toEqual(25);
  });

  it("computeReasoningTestTimeAndAdaptiveDepth meets all specifications", () => {
    const res = computeReasoningTestTimeAndAdaptiveDepth({ basePassProb: 0.25, sampleBudgetK: 16 });

    expect(res.passAtKCurve.length).toEqual(7);
    expect(res.currentPassAtK).toBeCloseTo(1 - Math.pow(0.75, 16), 8);

    // ORM and PRM bounds
    for (const val of res.ormBestOfN) {
      expect(val).toBeGreaterThanOrEqual(0);
      expect(val).toBeLessThanOrEqual(1);
    }
    for (const val of res.prmTreeSearch) {
      expect(val).toBeGreaterThanOrEqual(0);
      expect(val).toBeLessThanOrEqual(1);
    }

    // Exact PRM Markov tree search beats noisy ORM Best-of-N on hard p = 0.15 at high budget
    const hardRes = computeReasoningTestTimeAndAdaptiveDepth({ basePassProb: 0.15, sampleBudgetK: 32, verifierAccuracy: 0.78 });
    const lastIdx = hardRes.computeBudgets.length - 1;
    expect(hardRes.prmTreeSearch[lastIdx]).toBeGreaterThan(hardRes.ormBestOfN[lastIdx]);

    // GRPO advantages are exact zero-mean
    const advMean = res.grpoAdvantages.reduce((a, b) => a + b, 0) / res.grpoAdvantages.length;
    expect(Math.abs(advMean)).toBeLessThan(1e-5);

    // Loop trajectory residual decreases monotonically for t >= 1 and halts
    expect(res.loopTrajectory.length).toBe(17);
    for (let t = 2; t < res.loopTrajectory.length; t++) {
      expect(res.loopTrajectory[t].residual).toBeLessThanOrEqual(res.loopTrajectory[t - 1].residual + 1e-9);
    }
    expect(res.haltStep).toBeLessThanOrEqual(16);
  });

  it("computeMultimodalRagAgentsAndSae meets all specifications", () => {
    const res = computeMultimodalRagAgentsAndSae({ imageRes: 224, patchSize: 16, ragTopK: 4, saeL1Lambda: 0.2 });

    // ViT token scaling
    expect(res.gridSide).toEqual(14);
    expect(res.visTokens).toEqual(196);
    expect(res.totalTokens).toEqual(196 + 64);

    // RAG curves & distractor dilution peak
    expect(res.ragChunks.length).toEqual(12);
    expect(res.ragAccuracyCurve.length).toEqual(12);
    const maxRagAcc = Math.max(...res.ragAccuracyCurve.map((p) => p.accuracy));
    expect(maxRagAcc).toBeGreaterThan(res.ragAccuracyCurve[11].accuracy);

    // ReAct vs Open loop
    for (const step of res.agentCurve) {
      expect(step.reactRetry).toBeGreaterThanOrEqual(step.openLoop);
    }

    // Exact pentagon interference cos(72 deg)
    const v0 = res.superpositionVectors[0];
    const v1 = res.superpositionVectors[1];
    expect(v0.x * v1.x + v0.y * v1.y).toBeCloseTo(Math.cos((2 * Math.PI) / 5), 8);

    // Exact SAE curve matches single-point eval and L0 decreases monotonically with lambda
    expect(res.saeCurve.length).toEqual(17);
    const ptLam02 = res.saeCurve.find((p) => Math.abs(p.lambda - 0.2) < 1e-6)!;
    expect(ptLam02.l0).toBeCloseTo(res.saeMeanL0, 8);
    expect(ptLam02.mse).toBeCloseTo(res.saeReconMse, 8);
    for (let i = 1; i < res.saeCurve.length; i++) {
      expect(res.saeCurve[i].l0).toBeLessThanOrEqual(res.saeCurve[i - 1].l0 + 1e-9);
    }
    expect(res.saeF1).toBeGreaterThan(0);
    expect(res.superpositionVectors.length).toEqual(5);
  });
});
