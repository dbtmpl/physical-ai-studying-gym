import { describe, it, expect } from 'vitest';
import {
  computeNeuralOdeAndSindy,
  computeCausalScmAndCitris,
  computeHmmAndKalmanRts,
  computeNeuralOdeMemoryAndCrossing,
  computeParticleFilterSmcCorridor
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

  it('G.4: computeNeuralOdeMemoryAndCrossing verifies O(1) adjoint memory and 2D crossing homeomorphism', () => {
    const res1D = computeNeuralOdeMemoryAndCrossing({
      solverSteps: 32,
      augmented: false,
      coupling: 1.0
    });

    // 1D autonomous ODE cannot cross: xA(t) < xB(t) always, high endpoint MSE
    expect(res1D.crossed).toBe(false);
    expect(res1D.endpointMse).toBeGreaterThan(0.95);
    expect(res1D.timeGrid.length).toBe(33);
    for (let i = 0; i < res1D.trajA.length; i++) {
      expect(res1D.trajA[i].x).toBeLessThan(res1D.trajB[i].x);
    }

    const res2D = computeNeuralOdeMemoryAndCrossing({
      solverSteps: 128,
      augmented: true,
      coupling: 1.0
    });

    // 2D augmented Neural ODE detours in (x, a) phase space (aA > 0, aB < 0) and swaps cleanly
    expect(res2D.crossed).toBe(true);
    expect(res2D.endpointMse).toBeLessThan(1e-6);
    const midIdx = Math.floor(res2D.trajA.length / 2);
    expect(res2D.trajA[midIdx].a).toBeGreaterThan(0.5);
    expect(res2D.trajB[midIdx].a).toBeLessThan(-0.5);

    // Memory scaling curve [4, 8, 16, 32, 64, 128]: BPTT O(N) vs Adjoint O(1)
    expect(res2D.memoryCurve.map((m) => m.steps)).toEqual([4, 8, 16, 32, 64, 128]);
    expect(res2D.adjointMemMB).toBeLessThan(res2D.bpttMemMB * 0.05);
    const curve = res2D.memoryCurve;
    expect(curve[curve.length - 1].bpttMemMB).toBeGreaterThan(curve[0].bpttMemMB * 10);
    expect(curve[curve.length - 1].adjointMemMB).toBeCloseTo(curve[0].adjointMemMB, 10);
  });

  it('R.4: computeParticleFilterSmcCorridor maintains multimodal belief at doors and collapses at unique wall', () => {
    // Near doors before seeing the unique wall (step 2): multimodal belief across doors
    const resDoors = computeParticleFilterSmcCorridor({
      numParticles: 150,
      motionNoise: 0.18,
      sensorNoise: 0.35,
      resampleThreshold: 0.5,
      stepCount: 2,
      seed: 42
    });
    expect(resDoors.doorPositions).toEqual([2.0, 6.0, 9.0]);
    expect(resDoors.wallPosition).toBe(11.4);
    expect(resDoors.histBins.length).toBe(24);
    const histSumDoors = resDoors.histBins.reduce((a, b) => a + b, 0);
    expect(histSumDoors).toBeCloseTo(1.0, 6);
    expect(resDoors.trace[1].modesActive).toBeGreaterThanOrEqual(2);
    expect(resDoors.smcStd).toBeGreaterThan(1.0);

    // After observing unique end-wall marker (step 12): collapses cleanly onto trueX
    const resWall = computeParticleFilterSmcCorridor({
      numParticles: 150,
      motionNoise: 0.18,
      sensorNoise: 0.35,
      resampleThreshold: 0.5,
      stepCount: 12,
      seed: 42
    });
    expect(resWall.trueX).toBeCloseTo(11.4, 6);
    expect(resWall.obsIsDoor).toBe(false);
    expect(resWall.smcErr).toBeLessThan(0.35);
    expect(resWall.smcErr).toBeLessThan(resWall.ekfErr);
    expect(resWall.trace.length).toBe(13);
    expect(resWall.trace[resWall.trace.length - 1].modesActive).toBe(1);

    // Resampling threshold triggers when nEffRatio < resampleThreshold and stays off when threshold is 0
    const resTrig = computeParticleFilterSmcCorridor({
      numParticles: 120,
      resampleThreshold: 0.9,
      stepCount: 1,
      seed: 42
    });
    expect(resTrig.nEffRatio).toBeLessThan(0.9);
    expect(resTrig.resampled).toBe(true);

    const resNoTrig = computeParticleFilterSmcCorridor({
      numParticles: 120,
      resampleThreshold: 0.0,
      stepCount: 1,
      seed: 42
    });
    expect(resNoTrig.resampled).toBe(false);
  });
});
