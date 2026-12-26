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
  computeGpRegression,
  computeSparseGpAndClassification
} from "../mlTheoryCore";

describe("ML Theory Core Kernels M.1..M.4", () => {
  it("M.1 DecisionKlSim: KL >= 0, KL(p||p) < 1e-10, cross-entropy identity, reverse KL tight mode", () => {
    const res = computeDecisionKl({ w1: 0.5, mu1: -2, mu2: 2, rho: 0.8, lambda: 0.15 });

    expect(res.klPQ).toBeGreaterThanOrEqual(0);
    expect(res.klQP).toBeGreaterThanOrEqual(0);
    expect(res.klPQAtMomentMatch).toBeLessThan(res.klPQ);
    expect(Math.abs(res.klPQ - (res.crossEntropy - res.entropyP))).toBeLessThan(1e-12);

    // Exact unimodal w1 = 1 gives KL(p||p) < 1e-12
    const selfKl = computeDecisionKl({ muQ: -1.5, sigmaQ: 0.8, w1: 1.0, mu1: -1.5, sigma1: 0.8 });
    expect(selfKl.klPQ).toBeLessThan(1e-12);

    // Untruncated wide quadrature keeps entropyQ accurate at boundary muQ=3.0, sigmaQ=2.5
    const wideQ = computeDecisionKl({ muQ: 3.0, sigmaQ: 2.5 });
    const exactEntropyQ = 0.5 * Math.log(2 * Math.PI * Math.E * 6.25);
    expect(Math.abs(wideQ.entropyQ - exactEntropyQ)).toBeLessThan(2e-3);

    // Reverse KL locks onto a single mode (tighter variance than moment-matching)
    expect(res.sigmaRevOpt).toBeLessThan(res.sigmaStar * 1.1);

    // Asymmetric false-negative cost L12 shifts boundary leftward (more C2 predictions = decision 1)
    const symNoReject = computeDecisionKl({ L12: 1.0, L21: 1.0, lambda: 0.9, pi1: 0.5 });
    const asymNoReject = computeDecisionKl({ L12: 3.0, L21: 1.0, lambda: 0.9, pi1: 0.5 });
    const c2CountSym = symNoReject.bayes.decision.filter((d) => d === 1).length;
    const c2CountAsym = asymNoReject.bayes.decision.filter((d) => d === 1).length;
    expect(c2CountAsym).toBeGreaterThan(c2CountSym);
    expect(symNoReject.bayes.bayesRisk).toBeLessThan(0.1);

    // Lowering reject cost lambda opens a contiguous abstention band (~5.8% of [-6, 6])
    const highLambda = computeDecisionKl({ L12: 1.0, L21: 1.0, lambda: 0.6, pi1: 0.5 });
    const lowLambda = computeDecisionKl({ L12: 1.0, L21: 1.0, lambda: 0.2, pi1: 0.5 });
    expect(highLambda.bayes.abstentionFraction).toBe(0);
    expect(lowLambda.bayes.abstentionFraction).toBeGreaterThan(0.04);
    expect(lowLambda.bayes.bayesRisk).toBeLessThanOrEqual(0.2);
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
    expect(mseDiff).toBeLessThan(1e-10);
    expect(Math.abs(bv.totalMse - (bv.bias2 + bv.variance + bv.noiseFloor))).toBeLessThan(1e-10);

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

      // GP variance is lower near training data than in gaps (x = -2.6 is away from all points mod period 2)
      const nearIdx = gp.grid.findIndex((xg) => Math.abs(xg - gp.xTrain[0]) < 0.1);
      const farIdx = gp.grid.findIndex((xg) => Math.abs(xg - (-2.6)) < 0.1);
      if (nearIdx !== -1 && farIdx !== -1) {
        expect(gp.posteriorStd[nearIdx]).toBeLessThan(gp.posteriorStd[farIdx]);
      }

      // Smooth correlated samples check: adjacent diff std << marginal std (not white noise)
      for (const sampleVec of gp.samples) {
        const nPts = sampleVec.length;
        const meanS = sampleVec.reduce((a, b) => a + b, 0) / nPts;
        const marginalVar =
          sampleVec.reduce((a, b) => a + (b - meanS) * (b - meanS), 0) / nPts;
        let diffSq = 0;
        for (let i = 1; i < nPts; i++) {
          const d = sampleVec[i] - sampleVec[i - 1];
          diffSq += d * d;
        }
        const diffStd = Math.sqrt(diffSq / (nPts - 1));
        const marginalStd = Math.sqrt(marginalVar);
        const maxRatio = gKernel === "periodic" ? 0.75 : 0.25;
        expect(diffStd).toBeLessThan(maxRatio * marginalStd);
      }
    }

    // Determinism check for GP samples
    const gpA = computeGpRegression({ kernelType: "rbf", ell: 1.0, signalVar: 1.0, sigmaN: 0.05 });
    const gpB = computeGpRegression({ kernelType: "rbf", ell: 1.0, signalVar: 1.0, sigmaN: 0.05 });
    expect(gpA.samples).toEqual(gpB.samples);
  });

  it("M.10 SparseGpAndClassification: FITC error drops as M grows, Laplace GPC probit moderation", () => {
    const resM2 = computeSparseGpAndClassification({ numInducingM: 2 });
    const resM6 = computeSparseGpAndClassification({ numInducingM: 6 });
    const resM14 = computeSparseGpAndClassification({ numInducingM: 14 });

    expect(resM14.sparseGp.rmseVsExact).toBeLessThan(resM6.sparseGp.rmseVsExact);
    expect(resM6.sparseGp.rmseVsExact).toBeLessThan(resM2.sparseGp.rmseVsExact);
    expect(resM14.sparseGp.rmseVsExact).toBeLessThan(0.05);

    expect(resM6.sparseGp.costExact).toBe(16 * 16 * 16);
    expect(resM6.sparseGp.costSparse).toBe(16 * 6 * 6);
    expect(resM6.sparseGp.costSparse).toBeLessThan(resM6.sparseGp.costExact);

    for (const s of [...resM6.sparseGp.exactStd, ...resM6.sparseGp.sparseStd]) {
      expect(Number.isFinite(s)).toBe(true);
      expect(s).toBeGreaterThan(0);
    }

    const { gpc } = resM6;
    expect(Number.isFinite(gpc.logMarginalLikelihood)).toBe(true);
    for (const p of gpc.predProb) {
      expect(p).toBeGreaterThan(0);
      expect(p).toBeLessThan(1);
    }
    for (const w of gpc.hessianDiagW) {
      expect(w).toBeGreaterThan(0);
      expect(w).toBeLessThanOrEqual(0.25 + 1e-12);
    }
    for (let i = 0; i < gpc.xTrain.length; i++) {
      const pTrain = gpc.trainPredProb[i];
      expect(pTrain).toBeGreaterThan(0);
      expect(pTrain).toBeLessThan(1);
      if (gpc.yTrain[i] > 0) {
        expect(pTrain).toBeGreaterThan(0.5);
      } else {
        expect(pTrain).toBeLessThan(0.5);
      }
    }
  });
});
