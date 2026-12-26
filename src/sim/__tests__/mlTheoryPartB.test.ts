/**
 * Vitest Unit Tests for ML Theory Simulation Kernels Part B (Labs M.5..M.8)
 */

import { describe, it, expect } from "vitest";
import {
  computeDSeparation,
  computeTreeBeliefPropagation,
  computeGmmEm,
  computeViVsEp2D,
  computePpca,
  computeFactorAnalysisAndIca,
  computeMdnInverse,
  computeBnnVsEnsembleOod,
  computeInfoNceRing,
  computeFgsmVsPgd
} from "../mlTheoryPartB";

describe("ML Theory Simulation Kernels Part B (M.5..M.8)", () => {
  it("M.5 GraphicalModelsSim: d-separation and exact tree belief propagation", () => {
    const chainUnobs = computeDSeparation({ motif: "chain", observeMid: false, strength: 0.85 });
    const chainObs = computeDSeparation({ motif: "chain", observeMid: true, strength: 0.85 });
    expect(chainUnobs.miUncond).toBeGreaterThan(0.05);
    expect(Math.abs(chainObs.activeMi)).toBeLessThan(1e-10);

    const forkUnobs = computeDSeparation({ motif: "fork", observeMid: false, strength: 0.85 });
    const forkObs = computeDSeparation({ motif: "fork", observeMid: true, strength: 0.85 });
    expect(forkUnobs.miUncond).toBeGreaterThan(0.05);
    expect(Math.abs(forkObs.activeMi)).toBeLessThan(1e-10);

    const colliderUnobs = computeDSeparation({ motif: "collider", observeMid: false, strength: 0.85 });
    const colliderObs = computeDSeparation({ motif: "collider", observeMid: true, strength: 0.85 });
    expect(Math.abs(colliderUnobs.miUncond)).toBeLessThan(1e-10);
    expect(colliderObs.activeMi).toBeGreaterThan(0.02);

    const bpRes = computeTreeBeliefPropagation({ unaryLogits: [0.2, -0.1, 0.4, 0.1, -0.2], couplingJ: 0.5 });
    expect(bpRes.maxBeliefError).toBeLessThan(1e-10);
    expect(bpRes.mapStates).toEqual(bpRes.bruteForceMapStates);
  });

  it("M.6 EmVariationalPpcaSim: GMM EM monotonicity, VI vs EP variances, and PPCA shrinkage", () => {
    const gmmRes = computeGmmEm({ steps: 8, sep: 2.5 });
    const llHist = gmmRes.logLikelihoodHistory;
    for (let t = 0; t < llHist.length - 1; t++) {
      expect(llHist[t + 1]).toBeGreaterThanOrEqual(llHist[t] - 1e-7);
    }

    const rho = 0.8;
    const viEpRes = computeViVsEp2D({ rho });
    const expectedVar = 1 - rho * rho;
    expect(Math.abs(viEpRes.viVar - expectedVar)).toBeLessThan(1e-10);
    expect(Math.abs(viEpRes.epVar - 1.0)).toBeLessThan(1e-10);
    expect(Math.abs(viEpRes.klViQP - (-0.5 * Math.log(1 - rho * rho)))).toBeLessThan(1e-10);

    const ppcaLow = computePpca({ noiseSigma2: 0.1 });
    const ppcaHigh = computePpca({ noiseSigma2: 0.8 });
    expect(ppcaHigh.shrinkageFactor).toBeLessThan(ppcaLow.shrinkageFactor);

    const faIca = computeFactorAnalysisAndIca({
      sensorNoiseY: 1.6,
      icaMixAngleDeg: 35,
      icaAngleDeg: 0
    });
    expect(faIca.fa.faAngleErrorDeg).toBeLessThan(faIca.fa.ppcaAngleErrorDeg);
    expect(faIca.fa.faAngleErrorDeg).toBeLessThan(5.0);
    expect(faIca.fa.ppcaAngleDeg).toBeGreaterThan(60);
    expect(faIca.fa.faPsi[1]).toBeGreaterThan(faIca.fa.faPsi[0]);

    expect(Math.abs(faIca.ica.icaOptimalAngleDeg - 35)).toBeLessThan(2.0);
    expect(faIca.ica.optimalKurtosis).toBeGreaterThan(2.0);
    expect(faIca.ica.optimalKurtosis).toBeGreaterThan(faIca.ica.mixedKurtosis);

    const faIcaOpt = computeFactorAnalysisAndIca({
      sensorNoiseY: 1.6,
      icaMixAngleDeg: 35,
      icaAngleDeg: faIca.ica.icaOptimalAngleDeg
    });
    expect(faIcaOpt.ica.demixError).toBeLessThan(0.1);
    expect(faIcaOpt.ica.demixError).toBeLessThan(faIca.ica.demixError);
    expect(Math.abs(faIcaOpt.ica.currentKurtosis - faIcaOpt.ica.optimalKurtosis)).toBeLessThan(1e-6);
  });

  it("M.7 MdnBnnEnsemblesSim: MDN K=3 NLL beats K=1, OOD epistemic variance", () => {
    const mdnK1 = computeMdnInverse({ numComponents: 1, noise: 0.04 });
    const mdnK3 = computeMdnInverse({ numComponents: 3, noise: 0.04 });
    expect(mdnK3.nll).toBeLessThan(mdnK1.nll);

    const bnnRes = computeBnnVsEnsembleOod({ ensembleSize: 5 });
    expect(bnnRes.gapEpistemicMean).toBeGreaterThan(0.18);
    expect(Math.sqrt(bnnRes.gapEpistemicMean)).toBeGreaterThan(0.18);
    expect(bnnRes.gapEpistemicMean).toBeGreaterThan(bnnRes.inDataEpistemicMean);

    const bnnLowKl = computeBnnVsEnsembleOod({ ensembleSize: 5, klWeight: 0.02 });
    const bnnHighKl = computeBnnVsEnsembleOod({ ensembleSize: 5, klWeight: 0.5 });
    const maxVarDiff = Math.max(
      ...bnnLowKl.bnnPredictiveVar.map((v, i) => Math.abs(v - bnnHighKl.bnnPredictiveVar[i]))
    );
    expect(maxVarDiff).toBeGreaterThan(0.05);
  });

  it("M.8 ContrastiveAdversarialSim: InfoNCE temperature sensitivity & PGD constraints", () => {
    const infoNceHigh = computeInfoNceRing({ tau: 1.0 });
    const infoNceLow = computeInfoNceRing({ tau: 0.1 });
    const infoNceTiny = computeInfoNceRing({ tau: 0.01 });

    expect(infoNceLow.infoNceLoss).toBeLessThan(infoNceHigh.infoNceLoss);
    expect(Number.isFinite(infoNceTiny.infoNceLoss)).toBe(true);

    const epsilon = 0.25;
    const pgdRes = computeFgsmVsPgd({ epsilon, pgdSteps: 8 });
    expect(pgdRes.maxLInfDist).toBeLessThanOrEqual(epsilon + 1e-9);
    expect(pgdRes.pgdLoss).toBeGreaterThanOrEqual(pgdRes.fgsmLoss - 1e-6);
  });
});
