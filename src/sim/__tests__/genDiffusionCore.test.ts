/**
 * Comprehensive Vitest unit tests for Wave 3 Pillar F2 Labs D.1..D.3 Simulation Kernels:
 * McmcHmcEbmSim, VaeFlowSim, ScoreSdeRectifiedFlowSim.
 */

import { describe, it, expect } from "vitest";
import {
  computeImportanceSampling,
  computeMhGibbsHmc2D,
  computeEbmContrastiveDivergence,
  computeAffineCouplingFlow,
  computeBetaVaeIwae,
  computeScoreSdeVsOdeVsRf,
  computeFlowPriorVaeGain,
  computeDitPatchScaling
} from "../genDiffusionCore";

describe("Wave 3 Pillar F2 Labs D.1..D.3 Simulation Kernels", () => {
  it("D.1: computeImportanceSampling ESS drops strictly from dim = 1 to dim = 20 when proposalScale = 1.6", () => {
    const resLowDim = computeImportanceSampling({ proposalScale: 1.6, dim: 1 });
    const resHighDim = computeImportanceSampling({ proposalScale: 1.6, dim: 20 });

    expect(resLowDim.essRatio).toBeGreaterThan(0);
    expect(resHighDim.essRatio).toBeGreaterThan(0);
    expect(resLowDim.essRatio).toBeGreaterThan(resHighDim.essRatio);
    expect(resHighDim.analyticalEssRatio).toBeLessThan(resLowDim.analyticalEssRatio);
  });

  it("D.1: computeMhGibbsHmc2D keeps meanHamiltonianError small and returns finite paths for HMC/MH/Gibbs", () => {
    const hmcRes = computeMhGibbsHmc2D({ method: "hmc", steps: 50, stepSize: 0.03, leapfrogL: 6, corrRho: 0.5 });
    expect(hmcRes.meanHamiltonianError).toBeLessThan(0.35);
    expect(hmcRes.path.length).toBeGreaterThan(10);
    expect(hmcRes.acceptanceRate).toBeGreaterThan(0);

    const mhRes = computeMhGibbsHmc2D({ method: "mh", steps: 30, corrRho: 0.5 });
    expect(mhRes.path.length).toBeGreaterThan(5);

    const gibbsRes = computeMhGibbsHmc2D({ method: "gibbs", steps: 30, corrRho: 0.5 });
    expect(gibbsRes.path.length).toBeGreaterThan(5);
  });

  it("D.1: computeEbmContrastiveDivergence reduces finalKl relative to klHistory[0]", () => {
    const ebmRes = computeEbmContrastiveDivergence({ cdSteps: 6, lrSteps: 15, langevinStep: 0.04 });
    expect(ebmRes.klHistory.length).toBe(15);
    expect(ebmRes.finalKl).toBeLessThanOrEqual(ebmRes.klHistory[0]);
    expect(ebmRes.energyCurve.length).toBe(81);
    expect(ebmRes.boltzmannDensity.length).toBe(81);
  });

  it("D.2: computeAffineCouplingFlow achieves maxRoundTripError < 1e-11 across numLayers = 1..4", () => {
    for (let numLayers = 1; numLayers <= 4; numLayers++) {
      const flowRes = computeAffineCouplingFlow({ numLayers, shearScale: 0.8, shiftAmp: 0.5 });
      expect(flowRes.maxRoundTripError).toBeLessThan(1e-11);
      expect(flowRes.transformedSamples.length).toBe(48);
      expect(flowRes.densityGrid.length).toBe(441); // 21x21
    }
  });

  it("D.2: computeBetaVaeIwae kl strictly decreases as beta increases and IWAE bound is non-decreasing", () => {
    const vaeRes1 = computeBetaVaeIwae({ beta: 0.1, iwaeSamplesK: 8 });
    const vaeRes4 = computeBetaVaeIwae({ beta: 4.0, iwaeSamplesK: 8 });
    expect(vaeRes4.kl).toBeLessThan(vaeRes1.kl);

    const iwaeK1 = computeBetaVaeIwae({ iwaeSamplesK: 1 });
    const iwaeK32 = computeBetaVaeIwae({ iwaeSamplesK: 32 });
    expect(iwaeK32.selectedIwaeBound).toBeGreaterThanOrEqual(iwaeK1.selectedIwaeBound - 1e-3);
    expect(iwaeK32.selectedIwaeBound).toBeLessThanOrEqual(iwaeK32.trueLogPx + 0.05);
  });

  it("D.3: computeScoreSdeVsOdeVsRf handles finite vector fields, targetModeHitRate, and rectified curvature", () => {
    const rfRes = computeScoreSdeVsOdeVsRf({ sampler: "rectified", nfeSteps: 10, cfgScale: 2.0, targetClass: 0 });
    const odeRes = computeScoreSdeVsOdeVsRf({ sampler: "pf_ode", nfeSteps: 10, cfgScale: 2.0, targetClass: 0 });

    expect(rfRes.gridVecs.length).toBe(225); // 15x15
    expect(rfRes.trajectories.length).toBe(8);
    expect(rfRes.targetModeHitRate).toBeGreaterThanOrEqual(0);
    expect(rfRes.meanCurvature).toBeLessThan(odeRes.meanCurvature);

    const sdeRes = computeScoreSdeVsOdeVsRf({ sampler: "sde", nfeSteps: 6, cfgScale: 3.0 });
    expect(sdeRes.snrCurve.length).toBeGreaterThan(0);
  });

  it("D.2: computeFlowPriorVaeGain achieves flowPriorKl < gaussPriorKl and elboGain > 0", () => {
    const res = computeFlowPriorVaeGain({ modeSeparation: 1.8, flowSteps: 2, numSamples: 80, seed: 314 });
    expect(res.flowPriorKl).toBeLessThan(res.gaussPriorKl);
    expect(res.elboGain).toBeGreaterThan(0);
    expect(Math.abs(res.elboGain - (res.gaussPriorKl - res.flowPriorKl))).toBeLessThan(1e-12);
    expect(res.baseSamples.length).toBe(80);
    expect(res.warpedSamples.length).toBe(80);
    expect(res.targetPoints.length).toBe(80);
    for (const pt of [...res.baseSamples, ...res.warpedSamples, ...res.targetPoints]) {
      expect(Number.isFinite(pt[0])).toBe(true);
      expect(Number.isFinite(pt[1])).toBe(true);
    }
  });

  it("D.3: computeDitPatchScaling quadruples tokens on halving patchSize and grows attention FLOPs strongly", () => {
    const resP8 = computeDitPatchScaling({ imageRes: 32, patchSize: 8, modelDim: 768, numLayers: 12, nfe: 50 });
    const resP4 = computeDitPatchScaling({ imageRes: 32, patchSize: 4, modelDim: 768, numLayers: 12, nfe: 50 });
    const resP2 = computeDitPatchScaling({ imageRes: 32, patchSize: 2, modelDim: 768, numLayers: 12, nfe: 50 });

    expect(resP8.tokens).toBe(16);
    expect(resP4.tokens).toBe(4 * resP8.tokens);
    expect(resP2.tokens).toBe(4 * resP4.tokens);
    expect(resP4.attnFlopsPerStep).toBe(16 * resP8.attnFlopsPerStep);
    expect(resP2.attnFlopsPerStep).toBe(16 * resP4.attnFlopsPerStep);
    expect(resP2.qualityScore).toBeGreaterThan(resP4.qualityScore);
    expect(resP4.qualityScore).toBeGreaterThan(resP8.qualityScore);
    expect(resP4.paretoSweep.map((p) => p.patchSize)).toEqual([2, 4, 8, 16]);
    for (let i = 1; i < resP4.qualityCurveByNfe.length; i++) {
      expect(resP4.qualityCurveByNfe[i].qualityScore).toBeGreaterThan(resP4.qualityCurveByNfe[i - 1].qualityScore);
    }
  });
});
