import { describe, it, expect } from 'vitest';
import {
  computeNeuralOdeAndSindy,
  computeCausalScmAndCitris,
  computeHmmAndKalmanRts
} from '../dynamicalCausalSeqCore';

describe('dynamicalCausalSeqCore (Wave 5B: Labs G.4, G.5, R.1)', () => {
  it('G.4: Neural ODE & SINDy sparse identification', () => {
    const res = computeNeuralOdeAndSindy({
      alpha: 0.25,
      omega: 1.4,
      eulerSteps: 20,
      rkTol: 0.02,
      sindyNoise: 0.03,
      sindyLambda: 0.12
    });

    // Verify adjoint gradient error relative to finite differences < 0.05
    expect(res.adjointRelError).toBeLessThan(0.05);

    // Verify RK adaptive error is less than Euler error
    expect(res.rkError).toBeLessThan(res.eulerError);

    // SINDy sparse identification: active terms count <= 6 with low L2 error
    expect(res.sindy.activeTermsCount).toBeLessThanOrEqual(6);
    expect(res.sindy.sindyL2Error).toBeLessThan(0.5);
  });

  it('G.5: Causal SCM & CITRIS latent identifiability', () => {
    const res = computeCausalScmAndCitris({
      causalBeta: -0.6,
      confounderStrength: 1.1,
      doX: 1.0,
      mixAngle: 0.65,
      interventionRate: 0.5
    });

    // Simpson sign flip: obsSlope > 0 while doSlope < 0
    expect(res.obsSlope).toBeGreaterThan(0);
    expect(res.doSlope).toBeLessThan(0);

    // CITRIS identifiability is high and valid
    expect(res.citrisIdentifiability).toBeGreaterThan(0.5);
    expect(res.entanglementScore).toBeLessThan(0.5);
  });

  it('R.1: HMM posteriors & Kalman-RTS smoother variance bound', () => {
    const res = computeHmmAndKalmanRts({
      obsNoise: 0.8,
      processNoise: 0.15,
      hmmSwitchProb: 0.18
    });

    // Verify HMM posteriors sum_k gamma[t][k] equal 1.0 within 1e-10
    for (let t = 0; t < res.hmm.gamma.length; t++) {
      const sumGamma = res.hmm.gamma[t].reduce((a, b) => a + b, 0);
      expect(sumGamma).toBeCloseTo(1.0, 10);
    }

    // Verify log evidence is finite and negative
    expect(Number.isFinite(res.hmm.logEvidence)).toBe(true);
    expect(res.hmm.logEvidence).toBeLessThan(0);

    // Viterbi path length is 10
    expect(res.hmm.viterbiPath.length).toBe(10);

    // Verify Kalman/RTS smoother variance bound: smoothVar[t] <= filterVar[t] + 1e-10 at every t
    for (let t = 0; t < res.kalman.smoothVar.length; t++) {
      expect(res.kalman.smoothVar[t]).toBeLessThanOrEqual(res.kalman.filterVar[t] + 1e-10);
    }

    // Smooth MSE <= Raw MSE
    expect(res.kalman.smoothMse).toBeLessThanOrEqual(res.kalman.rawMse + 1e-5);
  });
});
