import { describe, expect, it } from "vitest";
import {
  backpropBurgersControl,
  computeHigStep,
  computeSvd,
  evaluatePpoVsDpControl,
  evaluateSolBurgers,
  makeBurgersPulse,
  runHeatSipComparison,
  runHigToyOptimization,
  runToy3SpaceComparison,
  solveBurgersPinn,
  stepBurgersControlForward
} from "../pbdlFoundations";

describe("PBDL Foundations Simulation Kernels (0.10, 0.11, 0.12)", () => {
  it("Lab 0.10: discrete Burgers adjoint matches central finite differences (< 1e-7)", () => {
    const n = 16;
    const tSteps = 8;
    const u0 = makeBurgersPulse(n, -0.1);
    const uTarget = makeBurgersPulse(n, 0.2);
    const actions = Array.from({ length: tSteps }, (_, t) =>
      Array.from({ length: n }, (_, i) => (i === 0 || i === n - 1 ? 0 : 0.1 * Math.sin(0.5 * t + 0.3 * i)))
    );
    const res = backpropBurgersControl(u0, actions, uTarget, 0.015, 0.03, 0.04, 0.9, 1.0);
    const eps = 1e-6;
    let maxErr = 0;
    for (const [t, i] of [[0, 4], [2, 8], [5, 11], [7, 6]]) {
      const aPlus = actions.map((r) => r.slice());
      const aMinus = actions.map((r) => r.slice());
      aPlus[t][i] += eps;
      aMinus[t][i] -= eps;
      const lp = backpropBurgersControl(u0, aPlus, uTarget, 0.015, 0.03, 0.04, 0.9, 1.0).loss;
      const lm = backpropBurgersControl(u0, aMinus, uTarget, 0.015, 0.03, 0.04, 0.9, 1.0).loss;
      const fd = (lp - lm) / (2 * eps);
      maxErr = Math.max(maxErr, Math.abs(fd - res.gradActions[t][i]));
    }
    expect(maxErr).toBeLessThan(1e-7);

    // Forward step preserves pinned zero boundaries
    const u1 = stepBurgersControlForward(u0, null, 2 / (n - 1), 0.02, 0.015);
    expect(u1[0]).toBe(0);
    expect(u1[n - 1]).toBe(0);
  });

  it("Lab 0.10: PINN generalizes poorly to shifted IC while SOL K=8 beats coarse & PRE/NON", () => {
    const pinnTrain = solveBurgersPinn({ alphaBc: 1.0, alphaPde: 1.0, iters: 120, shiftXc: 0, variant: "autodiff" });
    const pinnShift = solveBurgersPinn({ alphaBc: 1.0, alphaPde: 1.0, iters: 120, shiftXc: 0.35, variant: "autodiff" });
    expect(pinnTrain.bcError).toBeLessThan(0.15);
    expect(pinnShift.trajMae).toBeGreaterThan(pinnTrain.trajMae * 1.5);

    const solNon = evaluateSolBurgers({ mode: "non", unrollK: 1, shiftXc: 0 });
    const solK8 = evaluateSolBurgers({ mode: "sol", unrollK: 8, shiftXc: 0 });
    expect(Number.isFinite(solK8.finalMae)).toBe(true);
    expect(solK8.finalMae).toBeLessThan(solNon.finalMae);
  });

  it("Lab 0.11: 3-space PG beats GD under anisotropy and Jacobi SVD reconstructs A cleanly", () => {
    const paths = runToy3SpaceComparison({ lambda: 3.5, rotDeg: 28, steps: 16 });
    expect(paths.finalDist.pg).toBeLessThan(paths.finalDist.gd);
    expect(paths.finalDist.pg).toBeLessThan(0.1);

    const A = [
      [3.0, 1.2, -0.5],
      [0.4, -2.5, 1.1],
      [1.7, 0.3, 0.8],
      [-0.6, 1.9, 2.2]
    ];
    const { U, S, V } = computeSvd(A);
    let maxRecon = 0;
    for (let i = 0; i < A.length; i++) {
      for (let j = 0; j < A[0].length; j++) {
        let s = 0;
        for (let k = 0; k < S.length; k++) s += U[i][k] * S[k] * V[j][k];
        maxRecon = Math.max(maxRecon, Math.abs(s - A[i][j]));
      }
    }
    expect(maxRecon).toBeLessThan(1e-11);
    expect(S[0]).toBeGreaterThanOrEqual(S[1]);
    expect(S[1]).toBeGreaterThanOrEqual(S[2]);
  });

  it("Lab 0.11: Heat SIP Bayes avoids naive inverse blowup and HIG truncate beats clamp on noise modes", () => {
    const gd = runHeatSipComparison({ nuT: 0.045, sigmaNoise: 0.08, mode: "gd" });
    const naive = runHeatSipComparison({ nuT: 0.045, sigmaNoise: 0.08, mode: "naive_inv" });
    const sip = runHeatSipComparison({ nuT: 0.045, sigmaNoise: 0.08, mode: "sip_bayes" });
    expect(sip.mse).toBeLessThan(naive.mse);
    expect(sip.highFreqEnergyRatio).toBeGreaterThan(gd.highFreqEnergyRatio);

    const J = [
      [2.0, 0.0, 0.0],
      [0.0, 0.5, 0.0],
      [0.0, 0.0, 1e-6]
    ];
    const dy = [1, 1, 1];
    const trunc = computeHigStep(J, dy, 1e-4, "hig_truncate");
    const clamp = computeHigStep(J, dy, 1e-4, "hig_clamp");
    expect(trunc.keptModes).toBe(2);
    expect(trunc.dx[2]).toBe(0);
    expect(Math.abs(clamp.dx[2])).toBeGreaterThan(50);

    const toyTrunc = runHigToyOptimization({ condLambda: 0.05, tau: 0.05, method: "hig_truncate" });
    expect(Number.isFinite(toyTrunc.finalLoss)).toBe(true);
    expect(toyTrunc.finalLoss).toBeLessThan(toyTrunc.lossHistory[0]);
  });

  it("Lab 0.12: DP control outperforms low-budget PPO and OP splits horizons cleanly", () => {
    const res = evaluatePpoVsDpControl({ effortWeight: 0.02, subgoalLevels: 2, chaosGain: 1.0, ppoBudget: 96 });
    expect(res.dpTerminalErr).toBeLessThan(res.ppoTerminalErr);
    expect(res.subgoalFrames).toHaveLength(2);
    expect(res.uFinalDp).toHaveLength(32);

    const chaotic = evaluatePpoVsDpControl({ effortWeight: 0.02, subgoalLevels: 4, chaosGain: 2.6, ppoBudget: 96 });
    expect(Math.max(...chaotic.dpGradNorms)).toBeGreaterThan(Math.max(...chaotic.sbpttGradNorms));
  });
});
