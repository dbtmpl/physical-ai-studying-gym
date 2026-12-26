import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab44So3LieAlgebra } from "../../labs/pillar4/lab44So3LieAlgebra";
import { lab45EkfFactorGraphSlam } from "../../labs/pillar4/lab45EkfFactorGraphSlam";
import { lab46TsdfNerf4dgs } from "../../labs/pillar4/lab46TsdfNerf4dgs";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  SCENE_DISK,
  eulerZyxJacobian,
  fuse2dTsdfAndExtractContours,
  init4dgsBeam,
  integrateNerfRay,
  mat3Det,
  mat3OrthogonalityError,
  quatFromAxisAngle,
  quatSlerp,
  rodriguesExp,
  runSe2Ekf,
  runSe3PointCloudAlignment,
  so3Log,
  solvePoseGraphGn,
  step4dgsBeam,
  type Quat
} from "../spatialSlamReps";

const VERIFIED_CITE_KEYS = new Set([
  "sola2017",
  "barfoot2017",
  "lynch2017",
  "dellaert2017fg",
  "forster2017imu",
  "curless1996tsdf",
  "mildenhall2020nerf",
  "phystwin2025",
  "robot3dgs2026"
]);

describe("Lab 4.4 — SO(3), Quaternions, Rodrigues Exp & se(3) Alignment", () => {
  it("computes Rodrigues exp on SO(3) with R^T R = I, det(R) = 1, and Taylor stability near 0", () => {
    const vectors: [number, number, number][] = [
      [0, 0, 0],
      [1e-10, -2e-10, 1.5e-10],
      [0.45, -0.72, 0.91],
      [1.8, -1.2, 0.6]
    ];

    for (const phi of vectors) {
      const R = rodriguesExp(phi);
      expect(mat3OrthogonalityError(R)).toBeLessThan(1e-13);
      expect(mat3Det(R)).toBeCloseTo(1.0, 13);

      const logPhi = so3Log(R);
      expect(logPhi[0]).toBeCloseTo(phi[0], 9);
      expect(logPhi[1]).toBeCloseTo(phi[1], 9);
      expect(logPhi[2]).toBeCloseTo(phi[2], 9);
    }
  });

  it("reproduces exact Euler ZYX Jacobian det E = cos(theta) and gimbal lock at +-90 deg", () => {
    const nominal = eulerZyxJacobian(0.4, (35 * Math.PI) / 180);
    expect(nominal.det).toBeCloseTo(Math.cos((35 * Math.PI) / 180), 12);

    const lockPos = eulerZyxJacobian(0.4, Math.PI / 2);
    expect(Math.abs(lockPos.det)).toBeLessThan(1e-14);
    expect(lockPos.condNumber).toBe(Infinity);
  });

  it("enforces SLERP shortest-arc hemisphere check and unit norm", () => {
    const q0 = quatFromAxisAngle([0, 0, 1], 0.3);
    const q1Pos = quatFromAxisAngle([0.2, 0.8, 0.4], 1.1);
    const q1Neg: Quat = [-q1Pos[0], -q1Pos[1], -q1Pos[2], -q1Pos[3]];

    const shortRes = quatSlerp(q0, q1Neg, 0.5, true);
    const longRes = quatSlerp(q0, q1Neg, 0.5, false);

    expect(shortRes.flipped).toBe(true);
    expect(shortRes.pathAngleDeg).toBeLessThan(180);
    expect(longRes.flipped).toBe(false);
    expect(longRes.pathAngleDeg).toBeGreaterThan(180);

    const normShort = Math.hypot(...shortRes.q);
    const normLong = Math.hypot(...longRes.q);
    expect(normShort).toBeCloseTo(1.0, 12);
    expect(normLong).toBeCloseTo(1.0, 12);
  });

  it("se(3) left-perturbation GN beats Euclidean 3x3 GD and keeps ||R^T R - I||_F < 1e-12", () => {
    const res = runSe3PointCloudAlignment({ iterations: 12 });
    const finalLie = res.lieGnHistory[res.lieGnHistory.length - 1];
    const finalEuc = res.euclideanHistory[res.euclideanHistory.length - 1];

    expect(finalLie.rmsErr).toBeLessThan(1e-9);
    expect(finalLie.orthoErr).toBeLessThan(1e-12);
    expect(finalLie.detR).toBeCloseTo(1.0, 12);

    // Euclidean GD violates SO(3) and lags in RMS error
    expect(finalLie.rmsErr).toBeLessThan(finalEuc.rmsErr);
    const peakEucOrtho = Math.max(...res.euclideanHistory.map((s) => s.orthoErr));
    expect(peakEucOrtho).toBeGreaterThan(0.05);
  });
});

describe("Lab 4.5 — SE(2) EKF (Joseph + NIS) & 16-Pose Pose-Graph GN (48x48)", () => {
  it("keeps Joseph covariance symmetric PSD and rejects outliers via NIS chi2 gate", () => {
    const gated = runSe2Ekf({
      enableNisGate: true,
      outlierStep: 20,
      outlierSpikeM: 2.8
    });
    const ungated = runSe2Ekf({
      enableNisGate: false,
      outlierStep: 20,
      outlierSpikeM: 2.8
    });

    for (const s of gated.steps) {
      expect(s.covAsym).toBeLessThan(1e-13);
      expect(s.covMinEig).toBeGreaterThan(0);
    }
    expect(gated.rejectedCount).toBeGreaterThanOrEqual(1);
    expect(gated.rmsePosM).toBeLessThan(ungated.rmsePosM * 0.6);
  });

  it("closes 16-pose corridor drift via 48x48 GN and Huber IRLS defeats false loop closure", () => {
    const open = solvePoseGraphGn({
      enableLoopClosure: false,
      enableFalseLoopEdge: false,
      odomDriftRad: 0.05
    });
    const closed = solvePoseGraphGn({
      enableLoopClosure: true,
      enableFalseLoopEdge: false,
      odomDriftRad: 0.05
    });
    expect(closed.loopGapM).toBeLessThan(0.05);
    expect(closed.loopGapM).toBeLessThan(open.loopGapM * 0.15);
    expect(closed.hessian48).toHaveLength(48);
    expect(closed.hessian48[0]).toHaveLength(48);

    const l2WithFalse = solvePoseGraphGn({
      enableLoopClosure: true,
      enableFalseLoopEdge: true,
      useHuber: false,
      odomDriftRad: 0.045
    });
    const huberWithFalse = solvePoseGraphGn({
      enableLoopClosure: true,
      enableFalseLoopEdge: true,
      useHuber: true,
      odomDriftRad: 0.045
    });

    expect(huberWithFalse.falseEdgeWeight).toBeLessThan(0.1);
    expect(huberWithFalse.ateTrueM).toBeLessThan(0.25);
    expect(huberWithFalse.ateTrueM).toBeLessThan(l2WithFalse.ateTrueM * 0.35);
  });
});

describe("Lab 4.6 — 2D TSDF, NeRF Ray Quadrature & Dynamic 4DGS Beam", () => {
  it("TSDF zero-crossing converges toward true disk radius and loses thin antenna at 16^2", () => {
    const coarse = fuse2dTsdfAndExtractContours(16);
    const fine = fuse2dTsdfAndExtractContours(48);

    expect(coarse.antennaSegments).toBe(0);
    expect(fine.antennaSegments).toBeGreaterThan(2);
    expect(fine.diskRadiusErrM).toBeLessThan(coarse.diskRadiusErrM);
    expect(fine.measuredDiskRadiusM).toBeCloseTo(SCENE_DISK.radius, 1);
  });

  it("NeRF transmittance T_i decays monotonically and PE bands sharpen boundary", () => {
    const ray = integrateNerfRay({ numSamples: 40, peLevels: 5 });
    expect(ray.samples).toHaveLength(40);

    for (let i = 1; i < ray.samples.length; i++) {
      expect(ray.samples[i].transmittance).toBeLessThanOrEqual(
        ray.samples[i - 1].transmittance + 1e-12
      );
      expect(ray.samples[i].transmittance).toBeGreaterThan(0);
      expect(ray.samples[i].transmittance).toBeLessThanOrEqual(1);
    }

    const lowPe = integrateNerfRay({ numSamples: 40, peLevels: 0, target: [0.85, 0.16] });
    const highPe = integrateNerfRay({ numSamples: 40, peLevels: 6, target: [0.85, 0.16] });
    expect(highPe.peakWeight).toBeGreaterThan(lowPe.peakWeight);
  });

  it("4DGS Sigma_t = F_t Sigma_0 F_t^T stays symmetric PSD under beam deformation", () => {
    const beam = init4dgsBeam(8);
    for (let step = 0; step < 30; step++) {
      step4dgsBeam(beam, 0.02, 0.65, 1.0);
      expect(beam.allCovSpd).toBe(true);
      for (const sp of beam.splats) {
        expect(Math.abs(sp.SigmaT[0][1] - sp.SigmaT[1][0])).toBeLessThan(1e-14);
        expect(sp.detSigma).toBeGreaterThan(0);
        expect(sp.minEigSigma).toBeGreaterThan(0);
      }
    }
    expect(beam.maxStretchRatio).toBeGreaterThan(1.01);
  });
});

describe("Pillar 4 Labs (4.4, 4.5, 4.6) — Metadata, KaTeX, Citations & Runtime Contracts", () => {
  const LABS: LabDefinition<any>[] = [lab44So3LieAlgebra, lab45EkfFactorGraphSlam, lab46TsdfNerf4dgs];
  const dummySafe: SafeRect = {
    x: 0,
    y: 0,
    w: 900,
    h: 560,
    cx: 450,
    cy: 280,
    fullW: 900,
    fullH: 560
  };

  it("satisfies strict KaTeX, citations, presets, steps, handles, and HUD contracts", () => {
    expect(LABS.map((l) => l.code)).toEqual(["4.4", "4.5", "4.6"]);
    expect(LABS.map((l) => l.previewKind)).toEqual(["gimbal", "slam", "nerf"]);

    for (const lab of LABS) {
      expect(lab.pillarId).toBe("pillar4");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);

      for (const k of lab.landmarkPapers) {
        expect(VERIFIED_CITE_KEYS.has(k), `${lab.code} landmark ${k}`).toBe(true);
      }

      for (const step of lab.steps) {
        for (const k of extractCiteKeys(step.body)) {
          expect(VERIFIED_CITE_KEYS.has(k), `${lab.code} step cite ${k}`).toBe(true);
        }
        for (const blk of extractMathBlocks(step.body)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
        }
      }

      for (const dd of lab.diveDeeper) {
        for (const k of dd.citations ?? []) {
          expect(Boolean(CITATIONS[k]), `${lab.code} dd cite ${k}`).toBe(true);
        }
        for (const k of extractCiteKeys(dd.markdown)) {
          expect(Boolean(CITATIONS[k]), `${lab.code} dd md cite ${k}`).toBe(true);
        }
        for (const blk of extractMathBlocks(dd.markdown)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
        }
        if (dd.formula) {
          expect(() =>
            katex.renderToString(dd.formula!, { displayMode: true, throwOnError: true })
          ).not.toThrow();
        }
      }

      const params = { ...lab.defaultParams };
      const sim = lab.initSim(params);
      const hud = lab.getHud(sim, params, 0, 0);
      expect(hud.length).toBeGreaterThanOrEqual(3);
      expect(hud.length).toBeLessThanOrEqual(6);

      const handles = lab.getHandles?.(dummySafe, {
        sim,
        params,
        stepIndex: 0,
        time: 0,
        dt: 0.02,
        playing: false,
        hoveredHandle: null,
        activeHandle: null
      });
      expect(handles).toBeDefined();
      expect(handles!.length).toBeGreaterThanOrEqual(2);
      expect(handles!.length).toBeLessThanOrEqual(4);

      lab.onDrag?.(
        handles![0].id,
        {
          x: handles![0].x + 20,
          y: handles![0].y - 10,
          dx: 20,
          dy: -10,
          safe: dummySafe,
          params,
          time: 0
        },
        sim
      );
      lab.stepSim?.(sim, 0.02, params, 0.02);
    }
  });
});
