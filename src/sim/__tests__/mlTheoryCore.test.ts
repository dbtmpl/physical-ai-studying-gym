import { describe, expect, it } from "vitest";
import {
  computeDecisionKl,
  computePartitionedGaussian,
  computeStudentTVsGaussian,
  computeBetaBernoulli,
  computeBiasVariance,
  computeBayesianLinearRegression,
  computeLaplaceLogistic,
  computeDualSvm,
  computeRvmArd,
  computeGpRegression
} from "../mlTheoryCore";

describe("ML Theory Core Kernels M.1..M.4", () => {
  it("M.1 DecisionKlSim: KL >= 0, KL(p||p) < 1e-10, cross-entropy identity, reverse KL tight mode", () => {
    const res = computeDecisionKl({ w1: 0.5, mu1: -2, mu2: 2, rho: 0.8, lambda: 0.15 });

    expect(res.klPQ).toBeGreaterThanOrEqual(0);
    expect(res.klQP).toBeGreaterThanOrEqual(0);
    expect(res.klPQAtMomentMatch).toBeLessThan(res.klPQ);
    expect(Math.abs(res.klPQ - (res.crossEntropy - res.entropyP))).toBeLessThan(1e-6);

    // Exact unimodal w1 = 1 gives KL(p||p) < 1e-10
    const selfKl = computeDecisionKl({ muQ: -1.5, sigmaQ: 0.8, w1: 1.0, mu1: -1.5, sigma1: 0.8 });
    expect(selfKl.klPQ).toBeLessThan(1e-10);

    // Reverse KL locks onto a single mode (tighter variance than moment-matching)
    expect(res.sigmaRevOpt).toBeLessThan(res.sigmaStar * 1.1);
  });

  it("M.2 GaussianExpFamSim: Schur complement precision identity, Student-t robust mean shift, Beta-Bernoulli update", () => {
    const part = computePartitionedGaussian({ rho: 0.7, sigma1: 1.2, sigma2: 1.5, x2Val: 2.0 });
    const diffSchur = Math.abs(part.conditional.variance - part.conditional.schurPrecisionVar);
    expect(diffSchur).toBeLessThan(1e-10);

    const stud = computeStudentTVsGaussian({ xOut: 10.0, nu: 4.0 });
    expect(stud.meanShiftStudent).toBeLessThan(stud.meanShiftGaussian * 0.5);

    const betaRes = computeBetaBernoulli({ alpha0: 2, beta0: 2, trialsN: 20, headsM: 14 });
    expect(betaRes.posteriorMean).toBeGreaterThan(betaRes.priorMean);
    expect(betaRes.posteriorVariance).toBeLessThan(0.02);
  });

  it("M.3 EvidenceLaplaceSim: noiselessMse matches bias2 + variance, gamma effective parameters, probit moderation", () => {
    const bv = computeBiasVariance({ capacityM: 4, noiseStd: 0.2 });
    const mseDiff = Math.abs(bv.noiselessMse - (bv.bias2 + bv.variance));
    expect(mseDiff).toBeLessThan(0.01);

    const blr = computeBayesianLinearRegression({ alpha: 0.05, beta: 25.0 });
    expect(blr.gamma).toBeGreaterThan(0);
    expect(blr.gamma).toBeLessThan(blr.mN.length);

    const lap = computeLaplaceLogistic({ alpha: 1.0 });
    expect(lap.minEigenvalue).toBeGreaterThan(0);
    expect(lap.farModerationGap).toBeGreaterThan(0);
    for (const pt of lap.grid) {
      if (Math.abs(pt.x) > 2.0 || Math.abs(pt.y) > 2.0) {
        expect(Math.abs(pt.pLap - 0.5)).toBeLessThanOrEqual(Math.abs(pt.pPlug - 0.5) + 1e-9);
      }
    }
  });

  it("M.4 KernelsSvmGpSim: Dual SVM KKT compliance, RVM ARD sparsification, GP smoothness", () => {
    for (const kType of ["linear", "poly", "rbf"] as const) {
      const svm = computeDualSvm({ C: 10.0, ell: 1.0, kernelType: kType });
      expect(svm.kktViolationsCount).toBeLessThanOrEqual(4);
      let sumAlphaY = 0;
      for (let i = 0; i < svm.alphas.length; i++) {
        sumAlphaY += svm.alphas[i] * svm.dataset[i].y;
      }
      expect(Math.abs(sumAlphaY)).toBeLessThan(1e-3);
    }

    const rvm = computeRvmArd({ ell: 0.8 });
    expect(rvm.prunedFraction).toBeGreaterThan(0.5);

    for (const gKernel of ["rbf", "matern52", "periodic"] as const) {
      const gp = computeGpRegression({ kernelType: gKernel, ell: 1.0, signalVar: 1.0, sigmaN: 0.01 });
      expect(gp.logMarginalLikelihood).not.toBe(-Infinity);
      expect(gp.samples.length).toBe(3);

      // GP variance is lower near training data than in gaps
      const nearIdx = gp.grid.findIndex((xg) => Math.abs(xg - gp.xTrain[0]) < 0.1);
      const farIdx = gp.grid.findIndex((xg) => Math.abs(xg - 0.0) < 0.1);
      if (nearIdx !== -1 && farIdx !== -1) {
        expect(gp.posteriorStd[nearIdx]).toBeLessThan(gp.posteriorStd[farIdx]);
      }

      // Smooth correlated samples check: consecutive differences variance is small
      const sample0 = gp.samples[0];
      let diffVar = 0;
      for (let i = 1; i < sample0.length; i++) {
        diffVar += (sample0[i] - sample0[i - 1]) ** 2;
      }
      expect(diffVar / sample0.length).toBeLessThan(3.0);
    }
  });
});
