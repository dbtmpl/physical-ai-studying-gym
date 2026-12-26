import katex from "katex";
import { createElement } from "react";
import { describe, expect, it } from "vitest";
import { CITATIONS } from "../../data/citations";
import { lab47GenieTokenizersVicreg } from "../../labs/pillar4/lab47GenieTokenizersVicreg";
import { lab48SensorPhysicsSim2Real } from "../../labs/pillar4/lab48SensorPhysicsSim2Real";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  computeExtrinsicGroundOffset,
  computeStereoDepthUncertainty,
  computeTokenizerScaling,
  computeVicregGradients,
  runGenieVqVaeLam,
  runSim2RealClosedLoop,
  se3Exp,
  simulateRollingShutterCorridor,
  simulateSslBatch,
  type Vec2
} from "../worldModelSensors";

function extractInlineLatex(text: string): string[] {
  const out: string[] = [];
  const re = /\$([^$]+)\$/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    out.push(m[1]);
  }
  return out;
}

describe("4.7 Genie VQ-VAE LAM, Factorized Tokenizers & VICReg Dynamics", () => {
  it("VQ-VAE K=4 discovers directional actions with higher purity than oversized K=32 under background noise", () => {
    for (const bgNoiseAmp of [0.45, 0.75, 0.95]) {
      const k2 = runGenieVqVaeLam(2, bgNoiseAmp);
      const k4 = runGenieVqVaeLam(4, bgNoiseAmp);
      const k8 = runGenieVqVaeLam(8, bgNoiseAmp);
      const k32 = runGenieVqVaeLam(32, bgNoiseAmp);

      expect(k4.directionalPurity).toBeGreaterThan(k32.directionalPurity);
      expect(k4.directionalPurity).toBeGreaterThan(k2.directionalPurity);
      expect(k8.directionalPurity).toBeGreaterThan(k32.directionalPurity);
      expect(k4.nmi).toBeGreaterThan(k32.nmi);
      // K=32 memorizes more background noise on training transitions than K=4
      expect(k32.bgMemorization).toBeGreaterThan(k4.bgMemorization);
    }
  });

  it("Factorized Space+Time attention FLOPs are strictly smaller than Joint 3D FLOPs and block-causal curbs drift", () => {
    for (const arch of ["cosmos3", "gaia4", "dreamerv4"] as const) {
      const res = computeTokenizerScaling({
        arch,
        framesT: 16,
        spatialGridSide: 16,
        rolloutHorizon: 24
      });
      expect(res.factorizedAttnFlops).toBeLessThan(res.joint3dAttnFlops);
      expect(res.dreamerShortcutFlops).toBeLessThan(res.factorizedAttnFlops);
      expect(res.flopReductionFactor).toBeGreaterThan(5);
      expect(res.finalBlockCausalErr).toBeLessThan(res.finalArErr);
    }
  });

  it("matches analytical VICReg gradients against central finite differences", () => {
    const Z: Vec2[] = [
      [0.4, -0.3],
      [-0.7, 0.5],
      [0.9, 0.6],
      [-0.2, -0.8],
      [0.3, 0.2],
      [-0.5, -0.1]
    ];
    const Zp: Vec2[] = [
      [0.35, -0.22],
      [-0.62, 0.44],
      [0.82, 0.58],
      [-0.28, -0.71],
      [0.25, 0.15],
      [-0.45, -0.05]
    ];
    const weights = { invWeight: 1.0, varWeight: 6.0, covWeight: 3.5, gamma: 1.0 };
    const { gradZ } = computeVicregGradients(Z, Zp, weights);

    const totalLoss = (pts: Vec2[]) => {
      const r = computeVicregGradients(pts, Zp, weights);
      return weights.invWeight * r.invLoss + 2 * (weights.varWeight * r.varLoss + weights.covWeight * r.covLoss);
    };

    const eps = 1e-6;
    for (let i = 0; i < Z.length; i++) {
      for (let d = 0; d < 2; d++) {
        const plus = Z.map((p) => [...p] as Vec2);
        const minus = Z.map((p) => [...p] as Vec2);
        plus[i][d] += eps;
        minus[i][d] -= eps;
        const fd = (totalLoss(plus) - totalLoss(minus)) / (2 * eps);
        expect(gradZ[i][d]).toBeCloseTo(fd, 5);
      }
    }
  });

  it("Naive MSE collapses embeddings (std < 0.1) while VICReg & Stop-Grad EMA preserve both singular values > 0.5", () => {
    const naive = simulateSslBatch("naive_mse", 70);
    expect(naive.dimStds[0]).toBeLessThan(0.1);
    expect(naive.dimStds[1]).toBeLessThan(0.1);
    expect(naive.singularValues[0]).toBeLessThan(0.1);
    expect(naive.singularValues[1]).toBeLessThan(0.1);

    const vicreg = simulateSslBatch("vicreg", 70, { varWeight: 8.0, covWeight: 4.0 });
    expect(vicreg.singularValues[0]).toBeGreaterThan(0.5);
    expect(vicreg.singularValues[1]).toBeGreaterThan(0.5);
    expect(vicreg.effectiveRank).toBeGreaterThan(1.8);
    expect(Math.abs(vicreg.offDiagCov)).toBeLessThan(0.12);

    const ema = simulateSslBatch("stopgrad_ema", 70);
    expect(ema.singularValues[0]).toBeGreaterThan(0.5);
    expect(ema.singularValues[1]).toBeGreaterThan(0.5);
  });
});

describe("4.8 Rolling Shutter SE(3), Stereo Uncertainty & Live RLS SysID", () => {
  it("SE(3) exponential map returns valid orthonormal SO(3) and exact identity at zero twist", () => {
    const id = se3Exp([0, 0, 0, 0, 0, 0]);
    expect(id.R[0][0]).toBeCloseTo(1, 10);
    expect(id.R[1][1]).toBeCloseTo(1, 10);
    expect(id.R[2][2]).toBeCloseTo(1, 10);
    expect(id.t).toEqual([0, 0, 0]);

    const pose = se3Exp([0.1, -0.2, 0.3, 0.25, -0.4, 0.15]);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const dot =
          pose.R[0][i] * pose.R[0][j] +
          pose.R[1][i] * pose.R[1][j] +
          pose.R[2][i] * pose.R[2][j];
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 10);
      }
    }
  });

  it("Rolling shutter gives 0 shear at omega=0 or t_read=0 and scales monotonically with omega*t_read", () => {
    const zeroOmega = simulateRollingShutterCorridor({ yawRateRadS: 0, readoutTimeMs: 30 });
    const zeroRead = simulateRollingShutterCorridor({ yawRateRadS: 2.5, readoutTimeMs: 0 });
    expect(zeroOmega.maxShearPx).toBeCloseTo(0, 10);
    expect(zeroRead.maxShearPx).toBeCloseTo(0, 10);

    const s1 = simulateRollingShutterCorridor({ yawRateRadS: 1.0, readoutTimeMs: 20 });
    const s2 = simulateRollingShutterCorridor({ yawRateRadS: 2.0, readoutTimeMs: 20 });
    const s3 = simulateRollingShutterCorridor({ yawRateRadS: 2.0, readoutTimeMs: 35 });

    expect(s1.maxShearPx).toBeGreaterThan(2.0);
    expect(s2.maxShearPx).toBeGreaterThan(s1.maxShearPx * 1.8);
    expect(s3.maxShearPx).toBeGreaterThan(s2.maxShearPx * 1.6);
  });

  it("Stereo uncertainty sigma_z scales quadratically with z and inversely with baseline B", () => {
    const sz3 = computeStereoDepthUncertainty(3.0, 0.12, 600, 0.25);
    const sz6 = computeStereoDepthUncertainty(6.0, 0.12, 600, 0.25);
    expect(sz6 / sz3).toBeCloseTo(4.0, 10);

    const szWide = computeStereoDepthUncertainty(6.0, 0.24, 600, 0.25);
    expect(sz6 / szWide).toBeCloseTo(2.0, 10);

    const extClean = computeExtrinsicGroundOffset({ pitchErrDeg: 0, yawErrDeg: 0 });
    expect(extClean.phantomErrorM).toBeCloseTo(0, 10);
    const extSkew = computeExtrinsicGroundOffset({ pitchErrDeg: 2.5, yawErrDeg: 2.0 });
    expect(extSkew.phantomErrorM).toBeGreaterThan(0.3);
  });

  it("Live RLS online SysID converges |theta_hat - theta_true| monotonically toward 0 and outperforms DR", () => {
    const res = runSim2RealClosedLoop({
      trueInvMass: 0.65,
      trueDamping: 0.55,
      forgettingFactor: 0.99,
      measNoise: 0.0,
      horizonSteps: 120
    });

    expect(res.converged).toBe(true);
    expect(res.finalParamError).toBeLessThan(0.01);
    expect(res.finalThetaHat[0]).toBeCloseTo(res.thetaTrue[0], 2);
    expect(res.finalThetaHat[1]).toBeCloseTo(res.thetaTrue[1], 2);

    // Check monotonic convergence after initial excitation step
    for (let i = 10; i < res.trace.length; i++) {
      expect(res.trace[i].paramErrorNorm).toBeLessThanOrEqual(
        res.trace[i - 1].paramErrorNorm + 1e-6
      );
    }

    // Closed-loop RLS tracking RMSE beats mis-specified Narrow DR & conservative Wide DR
    expect(res.rmseRlsSysId).toBeLessThan(res.rmseNarrowDr * 0.35);
    expect(res.rmseRlsSysId).toBeLessThan(res.rmseWideDr * 0.5);
  });
});

describe("Lab 4.7 & 4.8 Definitions, Strict KaTeX, Citations & SafeRect Handles", () => {
  const safe: SafeRect = {
    x: 0,
    y: 0,
    w: 920,
    h: 560,
    cx: 460,
    cy: 280,
    fullW: 920,
    fullH: 560
  };

  const cases: {
    lab: LabDefinition<any>;
    code: string;
    slug: string;
    previewKind: string;
    modes: string[];
  }[] = [
    {
      lab: lab47GenieTokenizersVicreg,
      code: "4.7",
      slug: "genie-lam-cosmos-jepa-internals",
      previewKind: "vicreg",
      modes: ["lam", "tokens", "vicreg"]
    },
    {
      lab: lab48SensorPhysicsSim2Real,
      code: "4.8",
      slug: "sensor-physics-sim-to-real",
      previewKind: "shutter",
      modes: ["sensors", "sysid"]
    }
  ];

  it("satisfies metadata, strict KaTeX, verified citations, HUD, presets, steps, and SafeRect bounds", () => {
    for (const { lab, code, slug, previewKind, modes } of cases) {
      expect(lab.code).toBe(code);
      expect(lab.slug).toBe(slug);
      expect(lab.pillarId).toBe("pillar4");
      expect(lab.previewKind).toBe(previewKind);
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(typeof lab.Inspector).toBe("function");
      expect(typeof lab.getHandles).toBe("function");
      expect(typeof lab.onDrag).toBe("function");

      for (const key of lab.landmarkPapers) {
        expect(Boolean(CITATIONS[key]), `Missing CITATIONS[${key}] in ${code}`).toBe(true);
      }

      for (const dd of lab.diveDeeper) {
        if (dd.formula) {
          expect(() =>
            katex.renderToString(dd.formula!, { throwOnError: true, displayMode: true })
          ).not.toThrow();
        }
        for (const expr of extractInlineLatex(dd.markdown)) {
          expect(() => katex.renderToString(expr, { throwOnError: true })).not.toThrow();
        }
        for (const ck of dd.citations ?? []) {
          expect(Boolean(CITATIONS[ck]), `Missing CITATIONS[${ck}] in ${dd.id}`).toBe(true);
        }
      }

      for (const step of lab.steps) {
        for (const expr of [
          ...extractInlineLatex(step.body),
          ...extractInlineLatex(step.tryPrompt)
        ]) {
          expect(() => katex.renderToString(expr, { throwOnError: true })).not.toThrow();
        }
        if (step.microCheck) {
          for (const expr of [
            ...extractInlineLatex(step.microCheck.question),
            ...extractInlineLatex(step.microCheck.explanation)
          ]) {
            expect(() => katex.renderToString(expr, { throwOnError: true })).not.toThrow();
          }
        }
      }

      const sim = lab.initSim({ ...lab.defaultParams });
      for (const m of modes) {
        const params = { ...lab.defaultParams, mode: m };
        const hud = lab.getHud(sim, params, 0, 0);
        expect(hud.length).toBeGreaterThanOrEqual(3);
        expect(hud.length).toBeLessThanOrEqual(6);

        const handles = lab.getHandles!(safe, {
          sim,
          params,
          stepIndex: 0,
          time: 0,
          dt: 0.02,
          playing: false,
          hoveredHandle: null,
          activeHandle: null
        });
        expect(handles.length).toBeGreaterThanOrEqual(2);
        expect(handles.length).toBeLessThanOrEqual(4);
        for (const h of handles) {
          expect(h.x).toBeGreaterThanOrEqual(safe.x + 16);
          expect(h.x).toBeLessThanOrEqual(safe.x + safe.w - 16);
          expect(h.y).toBeGreaterThanOrEqual(safe.y + 16);
          expect(h.y).toBeLessThanOrEqual(safe.y + safe.h - 16);

          // Exercise onDrag + Inspector + stepSim
          lab.onDrag!(
            h.id,
            { x: h.x + 15, y: h.y - 10, dx: 15, dy: -10, safe, params, time: 0.2 },
            sim
          );
        }
        lab.stepSim?.(sim, 0.02, params, 0.2);
        const Insp = lab.Inspector!;
        const tree = createElement(Insp, { sim, params, stepIndex: 0, time: 0.2, setParam: () => {} });
        expect(tree).toBeTruthy();
      }
      lab.resetSim?.(sim, { ...lab.defaultParams });
    }
  });
});
