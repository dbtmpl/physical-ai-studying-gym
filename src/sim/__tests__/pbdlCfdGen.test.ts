import { describe, expect, it } from "vitest";
import {
  DEFAULT_REALNVP_LAYERS,
  buildDefaultCconvKernel,
  buildEllipseMesh,
  cconvCubicWindow,
  computeCconvForces,
  evaluateAutoregRollout,
  evaluateBayesianInverse,
  evaluateDgnEllipse,
  evaluateTempoGanFrames,
  evaluateWakeMetrics,
  forwardRealNvp,
  initSphTank,
  inverseRealNvp,
  mapBallToCube2D,
  simulateSmdp1D,
  stepSphTank,
  wasserstein2_1d
} from "../pbdlCfdGen";

describe("PBDL CFD & Probabilistic Simulation Kernels (1.10, 1.11, 1.12, 2.6)", () => {
  it("Lab 1.10: CConv disk-to-square map is odd and antisymmetric CConv conserves total momentum (< 1e-13)", () => {
    expect(cconvCubicWindow(0, 0.2)).toBeCloseTo(1, 12);
    expect(cconvCubicWindow(0.2, 0.2)).toBe(0);
    expect(cconvCubicWindow(0.25, 0.2)).toBe(0);

    const [u1, v1] = mapBallToCube2D(0.08, -0.05, 0.16);
    const [u2, v2] = mapBallToCube2D(-0.08, 0.05, 0.16);
    expect(u1 + u2).toBeCloseTo(0, 13);
    expect(v1 + v2).toBeCloseTo(0, 13);
    expect(Math.max(Math.abs(u1), Math.abs(v1))).toBeLessThanOrEqual(1 + 1e-12);

    const tank = initSphTank(24);
    const k = buildDefaultCconvKernel();
    const un = computeCconvForces(tank.particles, 0.22, k, "unconstrained");
    const anti = computeCconvForces(tank.particles, 0.22, k, "antisymmetric");
    expect(un.netMomentumErr).toBeGreaterThan(1e-3);
    expect(anti.netMomentumErr).toBeLessThan(1e-13);

    stepSphTank(tank, 0.012, { radius: 0.18, solver: "dfsph", convMode: "antisymmetric", gravity: 1.5 });
    expect(Number.isFinite(tank.densityErr)).toBe(true);
    expect(tank.particles.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
  });

  it("Lab 1.11: unrolled training & ACDM stabilize rollouts, tempoGAN cuts flicker, LSiM beats RMSE on phase shift", () => {
    const tf = evaluateAutoregRollout({ mode: "teacher_forced", unrollM: 1, batchSize: 32 });
    const acdm = evaluateAutoregRollout({ mode: "acdm_diffusion", unrollM: 8, batchSize: 8 });
    expect(tf.finalGrowthRatio).toBeGreaterThan(acdm.finalGrowthRatio);
    expect(acdm.stableRunPct).toBe(100);

    const sp = evaluateTempoGanFrames("spatial_gan");
    const tg = evaluateTempoGanFrames("tempogan");
    expect(tg.advectedDiscrepancy).toBeLessThan(sp.advectedDiscrepancy);

    const wm = evaluateWakeMetrics(3);
    // RMSE paradoxically scores the blurred dead wake lower than a crisp shifted vortex!
    expect(wm.blurRmse).toBeLessThan(wm.shiftedRmse);
    // LSiM & PSD correctly prefer the crisp shifted vortex over the blurred wake
    expect(wm.shiftedLsim).toBeLessThan(wm.blurLsim);
    expect(wm.shiftedPsdErr).toBeLessThan(wm.blurPsdErr);
  });

  it("Lab 1.12: node-independent GMM passes marginal W2 yet fails joint W2 vs flow LDGN", () => {
    const mesh = buildEllipseMesh(2.0, 15);
    expect(mesh.nodes.length).toBe(72);
    expect(mesh.triangles.length).toBeGreaterThan(80);

    expect(wasserstein2_1d([0, 2], [1, 3])).toBeCloseTo(1, 12);

    const steady = evaluateDgnEllipse({ reynolds: 30, aspectRatio: 2, angleDeg: 10, model: "flow_ldgn", betaKl: 0.1, nfe: 4 });
    expect(steady.isOscillating).toBe(false);
    expect(steady.bifurcationAmp).toBe(0);

    const gmm = evaluateDgnEllipse({ reynolds: 95, aspectRatio: 2, angleDeg: 10, model: "node_indep_gmm", betaKl: 0.1, nfe: 4 });
    const ldgn = evaluateDgnEllipse({ reynolds: 95, aspectRatio: 2, angleDeg: 10, model: "flow_ldgn", betaKl: 0.1, nfe: 4 });
    expect(gmm.marginalW2).toBeLessThan(0.35);
    expect(gmm.jointW2).toBeGreaterThan(ldgn.jointW2);
  });

  it("Lab 2.6: Bayesian epistemic variance drops with data, RealNVP round-trips (< 1e-12), SMDP recovers bimodal roots", () => {
    const low = evaluateBayesianInverse({ nData: 6, noiseSigma: 0.1, queryX: -0.2 });
    const high = evaluateBayesianInverse({ nData: 36, noiseSigma: 0.1, queryX: -0.2 });
    expect(high.queryEpistemic).toBeLessThan(low.queryEpistemic);
    expect(high.queryAleatoric).toBeCloseTo(low.queryAleatoric, 12);

    const z0: [number, number] = [0.65, -0.42];
    const fwd = forwardRealNvp(z0, DEFAULT_REALNVP_LAYERS);
    const inv = inverseRealNvp(fwd.x, DEFAULT_REALNVP_LAYERS);
    expect(Math.hypot(inv.z[0] - z0[0], inv.z[1] - z0[1])).toBeLessThan(1e-12);
    expect(Math.abs(fwd.logAbsDetJ + inv.logAbsDetJ)).toBeLessThan(1e-12);

    const sde = simulateSmdp1D({ mode: "sde", windowSteps: 8, gammaPhys: 1.0, nPaths: 12 });
    expect(sde.forwardPaths).toHaveLength(12);
    expect(sde.reversePaths).toHaveLength(12);
    expect(sde.meanAbsEndpoint).toBeGreaterThan(0.65);
  });
});
