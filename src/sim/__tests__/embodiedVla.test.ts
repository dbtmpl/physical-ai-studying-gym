import { describe, expect, it } from "vitest";
import {
  buildVlaAttentionMask,
  computeUniformPuckStoppingDistance,
  endEffectorVelocity,
  evaluateActionQuantization,
  evaluateVlaFail,
  forwardKinematics2Link,
  GRAVITY,
  integratePiecewisePuckStop,
  inverseKinematics2Link,
  jacobian2Link,
  jointTorquesFromForce,
  simulatePegInHole,
  simulatePuckParadigms,
  simulateRtcTracking
} from "../embodiedVla";

describe("embodiedVla — Pillar 5 physics & VLA math", () => {
  it("satisfies virtual work τ · q_dot ≈ F · v across 2-link Jacobian configurations", () => {
    const configs = [
      { q1: 0.45, q2: -0.9, qd1: 0.7, qd2: -1.1, fx: 24, fy: -18 },
      { q1: -0.3, q2: -1.35, qd1: -0.5, qd2: 0.85, fx: -42, fy: 31 },
      { q1: 1.05, q2: -0.55, qd1: 1.2, qd2: 0.4, fx: 15, fy: 52 }
    ];

    for (const c of configs) {
      const J = jacobian2Link(c.q1, c.q2, 0.42, 0.38);
      const { vx, vy } = endEffectorVelocity(J, c.qd1, c.qd2);
      const { tau1, tau2 } = jointTorquesFromForce(J, c.fx, c.fy);

      const powerJoint = tau1 * c.qd1 + tau2 * c.qd2;
      const powerTask = c.fx * vx + c.fy * vy;
      expect(powerJoint).toBeCloseTo(powerTask, 10);

      // Verify IK -> FK round-trip within reachable workspace
      const fk = forwardKinematics2Link(c.q1, c.q2, 0.42, 0.38);
      const ik = inverseKinematics2Link(fk.x, fk.y, 0.42, 0.38, c.q2 < 0);
      expect(ik.x).toBeCloseTo(fk.x, 6);
      expect(ik.y).toBeCloseTo(fk.y, 6);
    }
  });

  it("yields > 5x higher peak contact force for stiff lateral K_x than soft compliant K_x at 2 mm offset", () => {
    const soft = simulatePegInHole({
      offsetMm: 2.0,
      kx: 140,
      kz: 900,
      friction: 0.22
    });
    const stiff = simulatePegInHole({
      offsetMm: 2.0,
      kx: 3400,
      kz: 1800,
      friction: 0.22
    });

    expect(soft.jammed).toBe(false);
    expect(soft.inserted).toBe(true);
    expect(soft.peakForceN).toBeLessThan(40);

    expect(stiff.jammed).toBe(true);
    expect(stiff.peakForceN).toBeGreaterThan(150);
    expect(stiff.peakForceN).toBeGreaterThan(soft.peakForceN * 5);

    const hiMu = simulatePegInHole({
      offsetMm: 2.4,
      kx: 480,
      kz: 1300,
      friction: 0.48
    });
    expect(hiMu.jammed).toBe(true);
    expect(hiMu.inserted).toBe(false);
  });

  it("distinguishes PaliGemma prefix-LM vs LLaVA causal masks, enforces pi0 isolation, and computes real Mahalanobis LLMD + chunk L2 ACC", () => {
    const paliMask = buildVlaAttentionMask("vlm");
    expect(paliMask.matrix[0][1]).toBe(1);
    expect(paliMask.matrix[1][0]).toBe(1);
    expect(paliMask.matrix[1][1]).toBe(1);

    const llavaMask = buildVlaAttentionMask("llava");
    expect(llavaMask.matrix[0][1]).toBe(0);
    expect(llavaMask.matrix[1][1]).toBe(0.7);

    const pi0Mask = buildVlaAttentionMask("pi0");
    // VLM Image (row 0) and Text (row 1) must be strictly masked (0) from Proprio (col 2) and Action (col 3)
    expect(pi0Mask.matrix[0][2]).toBe(0);
    expect(pi0Mask.matrix[0][3]).toBe(0);
    expect(pi0Mask.matrix[1][2]).toBe(0);
    expect(pi0Mask.matrix[1][3]).toBe(0);
    // Action Expert (row 3) cross-attends to VLM + Proprio and is bidirectional within chunk
    expect(pi0Mask.matrix[3][0]).toBe(1);
    expect(pi0Mask.matrix[3][1]).toBe(1);
    expect(pi0Mask.matrix[3][3]).toBe(1);

    const naive = simulateRtcTracking({
      delayMs: 160,
      chunkMode: "naive",
      targetPeakY: 0.7,
      tau: 1
    });
    const rtc = simulateRtcTracking({
      delayMs: 160,
      chunkMode: "rtc",
      targetPeakY: 0.7,
      tau: 1
    });

    expect(rtc.boundaryJerk).toBeLessThan(naive.boundaryJerk * 0.5);
    expect(rtc.boundaryJerk).toBeLessThan(rtc.naiveBoundaryJerk);

    const quant = evaluateActionQuantization();
    expect(quant.fastCompressionRatio).toBeGreaterThan(4);

    const nominal = evaluateVlaFail(0.95, "rtc", 160);
    expect(nominal.stopAlert).toBe(false);
    expect(nominal.llmd).toBeLessThan(2.0);
    expect(nominal.acc).toBeGreaterThan(0.8);

    const oodAlert = evaluateVlaFail(0.05, "naive", 160);
    expect(oodAlert.stopAlert).toBe(true);
    expect(oodAlert.llmd).toBeGreaterThan(3.0);
    expect(oodAlert.chunkL2Diff).toBeGreaterThan(nominal.chunkL2Diff * 5);
    expect(oodAlert.acc).toBeLessThan(nominal.acc);

    // Exact 2x2 Mahalanobis quadratic form verification: sqrt((z - mu)^T Sigma^{-1} (z - mu))
    const S = oodAlert.sigmaMatrix;
    const det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
    const dz0 = oodAlert.z[0] - oodAlert.mu[0];
    const dz1 = oodAlert.z[1] - oodAlert.mu[1];
    const expectedLlmd = Math.sqrt(
      (S[1][1] * dz0 * dz0 - 2 * S[0][1] * dz0 * dz1 + S[0][0] * dz1 * dz1) / det
    );
    expect(oodAlert.llmd).toBeCloseTo(expectedLlmd, 10);
  });

  it("matches puck stopping distance v0^2 / (2 μ g), avoids oracle vOpt cheats under Δμ mismatch, and converges via RECAP", () => {
    const v0 = 1.65;
    const mu = 0.14;
    const expected = (v0 * v0) / (2 * mu * GRAVITY);
    expect(computeUniformPuckStoppingDistance(v0, mu)).toBeCloseTo(expected, 12);

    const uniformPiecewise = integratePiecewisePuckStop(0.1, v0, 0.3, 0.6, mu, mu);
    expect(uniformPiecewise.xStop - 0.1).toBeCloseTo(expected, 12);

    // Slippery ice shift (mu = 0.08 vs nominal 0.28): Reactive overshoots badly, MPC nails goal via 7-candidate shooting
    const reactiveIce = simulatePuckParadigms({
      pattern: "reactive",
      frictionMu: 0.08,
      goalX: 0.78
    });
    const mpcIce = simulatePuckParadigms({
      pattern: "hierarchical",
      frictionMu: 0.08,
      goalX: 0.78
    });

    expect(reactiveIce.fellOff).toBe(true);
    expect(mpcIce.candidates).toHaveLength(7);
    expect(mpcIce.fellOff).toBe(false);
    expect(mpcIce.errorCm).toBeLessThan(1.0);
    expect(mpcIce.errorCm).toBeLessThan(reactiveIce.errorCm);

    // Non-oracle verification: sim-to-real world-model mismatch deltaMu > 0 causes real execution error
    const mpcMismatch = simulatePuckParadigms({
      pattern: "hierarchical",
      frictionMu: 0.08,
      deltaMu: 0.10,
      goalX: 0.78
    });
    expect(mpcMismatch.errorCm).toBeGreaterThan(5.0);
    expect(mpcMismatch.successRatePct).toBeLessThan(mpcIce.successRatePct);

    // Sticky felt shift (mu = 0.62): MPC & RECAP still beat reactive
    const reactiveFelt = simulatePuckParadigms({
      pattern: "reactive",
      frictionMu: 0.62,
      goalX: 0.78
    });
    const mpcFelt = simulatePuckParadigms({
      pattern: "hierarchical",
      frictionMu: 0.62,
      goalX: 0.78
    });
    expect(mpcFelt.errorCm).toBeLessThan(reactiveFelt.errorCm);

    // Pattern 2 coupled flow improves from tau=0 to tau=1
    const wamEarly = simulatePuckParadigms({ pattern: "unified", frictionMu: 0.14, tau: 0.0, goalX: 0.78 });
    const wamDone = simulatePuckParadigms({ pattern: "unified", frictionMu: 0.14, tau: 1.0, goalX: 0.78 });
    expect(wamDone.errorCm).toBeLessThan(wamEarly.errorCm);

    // Pattern 3 RECAP episodic RL updates improve empirical success from epoch 0 to epoch 20
    const recapEp0 = simulatePuckParadigms({ pattern: "arena", frictionMu: 0.56, rlEpoch: 0, goalX: 0.78 });
    const recapEp20 = simulatePuckParadigms({ pattern: "arena", frictionMu: 0.56, rlEpoch: 20, goalX: 0.78 });
    expect(recapEp20.errorCm).toBeLessThan(recapEp0.errorCm * 0.25);
    expect(recapEp20.successRatePct).toBeGreaterThan(recapEp0.successRatePct + 40);
  });
});
