import { describe, expect, it } from "vitest";
import katex from "katex";
import { CITATIONS } from "../../data/citations";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  DEFAULT_THREE_LINK_LENGTHS,
  DEFAULT_TWO_LINK_PARAMS,
  computeCattaneoMindlin,
  computeComputedTorqueControl,
  computeGelSightImageAndMarkers,
  computeHertzContact,
  computeManipulability2Link,
  computeNullSpace3Link,
  computeTwoLinkFk,
  computeTwoLinkMatrices,
  evaluateSlipModalities,
  simulateSlipRamp,
  solveDlsIk2Link,
  stepTwoLinkRk4
} from "../manipulatorTactile";
import { lab54ManipulatorDynamicsIk } from "../../labs/pillar5/lab54ManipulatorDynamicsIk";
import { lab55TactileVisuotactileSlip } from "../../labs/pillar5/lab55TactileVisuotactileSlip";

function extractCiteKeys(text: string): string[] {
  const keys: string[] = [];
  const regex = /\[([^\]]+)\]/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(text)) !== null) {
    const inner = match[1];
    if (!inner.includes("@")) continue;
    const partRegex = /@([a-zA-Z0-9_-]+)/g;
    let p: RegExpExecArray | null;
    while ((p = partRegex.exec(inner)) !== null) {
      keys.push(p[1]);
    }
  }
  return keys;
}

function extractMathBlocks(text: string): { tex: string; display: boolean }[] {
  const blocks: { tex: string; display: boolean }[] = [];
  const displayRegex = /\$\$([\s\S]+?)\$\$/g;
  let m: RegExpExecArray | null;
  const stripped = text.replace(displayRegex, (_, inner: string) => {
    blocks.push({ tex: inner.trim(), display: true });
    return " ";
  });
  const inlineRegex = /\$([^$\n]+?)\$/g;
  while ((m = inlineRegex.exec(stripped)) !== null) {
    blocks.push({ tex: m[1].trim(), display: false });
  }
  return blocks;
}

describe("manipulatorTactile — Lab 5.4 Manipulator Dynamics, SVD Ellipsoids, DLS IK & Null-Space", () => {
  it("produces symmetric positive-definite M(q) and strictly skew-symmetric (dM/dt - 2C)", () => {
    const samples = [
      { q1: 0.4, q2: 0.85, qd1: 1.3, qd2: -0.9 },
      { q1: -0.7, q2: -1.25, qd1: -2.1, qd2: 1.7 },
      { q1: 1.2, q2: 0.25, qd1: 0.6, qd2: 2.4 }
    ];
    const probes: [number, number][] = [
      [1, 0],
      [0, 1],
      [1.7, -0.9],
      [-0.8, 2.3]
    ];

    for (const s of samples) {
      const mats = computeTwoLinkMatrices(s.q1, s.q2, s.qd1, s.qd2, DEFAULT_TWO_LINK_PARAMS);
      // SPD check
      expect(mats.M[0][1]).toBeCloseTo(mats.M[1][0], 14);
      expect(mats.M[0][0]).toBeGreaterThan(0);
      expect(mats.M[1][1]).toBeGreaterThan(0);
      const detM = mats.M[0][0] * mats.M[1][1] - mats.M[0][1] * mats.M[1][0];
      expect(detM).toBeGreaterThan(0);

      // Finite-difference check on dM/dt
      const eps = 1e-6;
      const mPlus = computeTwoLinkMatrices(
        s.q1 + s.qd1 * eps,
        s.q2 + s.qd2 * eps,
        s.qd1,
        s.qd2,
        DEFAULT_TWO_LINK_PARAMS
      );
      const mMinus = computeTwoLinkMatrices(
        s.q1 - s.qd1 * eps,
        s.q2 - s.qd2 * eps,
        s.qd1,
        s.qd2,
        DEFAULT_TWO_LINK_PARAMS
      );
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
          const dMNum = (mPlus.M[i][j] - mMinus.M[i][j]) / (2 * eps);
          expect(mats.dM[i][j]).toBeCloseTo(dMNum, 7);
        }
      }

      // Strict skew-symmetry: v^T (dM/dt - 2C) v === 0
      const S = mats.skewDiff;
      expect(S[0][0]).toBeCloseTo(0, 12);
      expect(S[1][1]).toBeCloseTo(0, 12);
      expect(S[0][1] + S[1][0]).toBeCloseTo(0, 12);
      for (const v of probes) {
        const quad =
          v[0] * (S[0][0] * v[0] + S[0][1] * v[1]) +
          v[1] * (S[1][0] * v[0] + S[1][1] * v[1]);
        expect(Math.abs(quad)).toBeLessThan(1e-11);
      }
    }
  });

  it("matches J(q) against finite-difference FK to < 1e-6 and satisfies SVD manipulability duality", () => {
    const q1 = 0.55;
    const q2 = -0.78;
    const mats = computeTwoLinkMatrices(q1, q2, 0, 0, DEFAULT_TWO_LINK_PARAMS);
    const eps = 1e-7;

    const fkQ1p = computeTwoLinkFk(q1 + eps, q2, DEFAULT_TWO_LINK_PARAMS);
    const fkQ1m = computeTwoLinkFk(q1 - eps, q2, DEFAULT_TWO_LINK_PARAMS);
    const fkQ2p = computeTwoLinkFk(q1, q2 + eps, DEFAULT_TWO_LINK_PARAMS);
    const fkQ2m = computeTwoLinkFk(q1, q2 - eps, DEFAULT_TWO_LINK_PARAMS);

    const jFd = [
      [(fkQ1p.x - fkQ1m.x) / (2 * eps), (fkQ2p.x - fkQ2m.x) / (2 * eps)],
      [(fkQ1p.y - fkQ1m.y) / (2 * eps), (fkQ2p.y - fkQ2m.y) / (2 * eps)]
    ];

    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        expect(Math.abs(mats.J[r][c] - jFd[r][c])).toBeLessThan(1e-7);
      }
    }

    const manip = computeManipulability2Link(q1, q2, DEFAULT_TWO_LINK_PARAMS);
    const expectedDet =
      DEFAULT_TWO_LINK_PARAMS.l1 * DEFAULT_TWO_LINK_PARAMS.l2 * Math.sin(q2);
    expect(manip.detJ).toBeCloseTo(expectedDet, 12);
    expect(manip.yoshikawaIndex).toBeCloseTo(Math.abs(expectedDet), 10);
    expect(manip.forceAxis1 * manip.sigma1).toBeCloseTo(1, 8);
    expect(manip.forceAxis2 * manip.sigma2).toBeCloseTo(1, 8);
  });

  it("conserves total mechanical energy under unactuated RK4 integration (ΔE < 1e-6)", () => {
    let state = { q1: 0.9, q2: -1.1, qd1: 0.8, qd2: -0.6 };
    const e0 = computeTwoLinkMatrices(
      state.q1,
      state.q2,
      state.qd1,
      state.qd2,
      DEFAULT_TWO_LINK_PARAMS
    ).totalEnergy;

    let maxDeltaE = 0;
    const dt = 0.01;
    for (let step = 0; step < 300; step++) {
      const next = stepTwoLinkRk4(state, dt, [0, 0], [0, 0], DEFAULT_TWO_LINK_PARAMS, 8, 0);
      maxDeltaE = Math.max(maxDeltaE, Math.abs(next.totalEnergy - e0));
      state = { q1: next.q1, q2: next.q2, qd1: next.qd1, qd2: next.qd2 };
    }
    expect(maxDeltaE).toBeLessThan(1e-6);
  });

  it("shows computed-torque ablation degrades tracking relative to full model compensation", () => {
    const targetQ: [number, number] = [0.6, 0.7];
    const runTrack = (useGravityComp: boolean, useOffDiagM12: boolean) => {
      let s = { q1: 0.1, q2: 0.2, qd1: 0, qd2: 0 };
      for (let i = 0; i < 150; i++) {
        const next = stepTwoLinkRk4(
          s,
          0.01,
          (st) =>
            computeComputedTorqueControl(st, targetQ, [0, 0], [0, 0], 45, 13.4, {
              useGravityComp,
              useCoriolisComp: true,
              useOffDiagM12
            }).tau,
          [0, 0],
          DEFAULT_TWO_LINK_PARAMS,
          2,
          0
        );
        s = { q1: next.q1, q2: next.q2, qd1: next.qd1, qd2: next.qd2 };
      }
      return Math.hypot(targetQ[0] - s.q1, targetQ[1] - s.q2);
    };

    const fullErr = runTrack(true, true);
    const noGravErr = runTrack(false, true);
    expect(fullErr).toBeLessThan(1e-3);
    expect(noGravErr).toBeGreaterThan(fullErr * 50);
  });

  it("keeps DLS IK bounded near singularity q2 -> 0 while exact J^{-1} blows up", () => {
    const lambda = 0.08;
    const nearSing = solveDlsIk2Link(0.2, 0.002, 0.86, 0.22, lambda, DEFAULT_TWO_LINK_PARAMS, 1);
    const awaySing = solveDlsIk2Link(0.2, 0.7, 0.86, 0.22, lambda, DEFAULT_TWO_LINK_PARAMS, 1);

    expect(nearSing.dqExactInvNorm).toBeGreaterThan(100);
    expect(nearSing.dqExactInvNorm).toBeGreaterThan(awaySing.dqExactInvNorm * 25);

    const fk0 = computeTwoLinkFk(0.2, 0.002, DEFAULT_TWO_LINK_PARAMS);
    const eNorm = Math.hypot(0.86 - fk0.x, 0.22 - fk0.y);
    // Theoretical DLS upper bound ||dq_dls|| <= ||e|| / (2 lambda)
    expect(nearSing.dqDlsNorm).toBeLessThanOrEqual(eNorm / (2 * lambda) + 1e-10);
    expect(nearSing.dqDlsNorm).toBeLessThan(3.0);
  });

  it("projects 3-link posture self-motion into exact null space ||J (I - J^+ J) qd0|| < 1e-10", () => {
    const q: [number, number, number] = [0.5, -1.1, 0.8];
    const qd0: [number, number, number] = [2.0, -3.5, 2.5];
    const ns = computeNullSpace3Link(q, qd0, DEFAULT_THREE_LINK_LENGTHS, [0, 0], 0);

    const qdNullNorm = Math.hypot(ns.qdNull[0], ns.qdNull[1], ns.qdNull[2]);
    expect(qdNullNorm).toBeGreaterThan(0.2);
    expect(ns.eeResidualNorm).toBeLessThan(1e-10);
  });
});

describe("manipulatorTactile — Lab 5.5 Hertzian Contact, Cattaneo-Mindlin & Tactile vs Stribeck", () => {
  it("integrates Hertzian pressure profile over [0, a] to exact normal force F_n", () => {
    const fn = 6.4;
    const hertz = computeHertzContact({
      normalForceN: fn,
      radiusM: 0.014,
      effectiveModulusPa: 420_000
    });
    expect(hertz.contactRadiusM).toBeGreaterThan(0);
    expect(hertz.peakPressurePa).toBeCloseTo((3 * fn) / (2 * Math.PI * hertz.contactRadiusM ** 2), 8);

    // Midpoint quadrature of \int_0^a 2 pi r p(r) dr
    const nBins = 25000;
    const dr = hertz.contactRadiusM / nBins;
    let integral = 0;
    for (let i = 0; i < nBins; i++) {
      const r = (i + 0.5) * dr;
      integral += 2 * Math.PI * r * hertz.pressureAt(r) * dr;
    }
    expect(integral).toBeCloseTo(fn, 5);
  });

  it("satisfies Cattaneo-Mindlin c(0)=a, c(mu F_n)=0, and shear integral === |F_t|", () => {
    const fn = 6.0;
    const mu = 0.45;
    const hertz = computeHertzContact({
      normalForceN: fn,
      radiusM: 0.014,
      effectiveModulusPa: 420_000
    });

    const stick = computeCattaneoMindlin({
      normalForceN: fn,
      tangentialForceN: 0,
      frictionMu: mu,
      contactRadiusM: hertz.contactRadiusM,
      peakPressurePa: hertz.peakPressurePa
    });
    expect(stick.stickRadiusM).toBeCloseTo(hertz.contactRadiusM, 12);
    expect(stick.grossSlip).toBe(false);

    const ftPartial = 1.45;
    const partial = computeCattaneoMindlin({
      normalForceN: fn,
      tangentialForceN: ftPartial,
      frictionMu: mu,
      contactRadiusM: hertz.contactRadiusM,
      peakPressurePa: hertz.peakPressurePa
    });
    expect(partial.stickRadiusM).toBeGreaterThan(0);
    expect(partial.stickRadiusM).toBeLessThan(hertz.contactRadiusM);
    expect(partial.grossSlip).toBe(false);

    // Integrate 2 pi r q(r) dr === |F_t|
    const nBins = 4000;
    const dr = hertz.contactRadiusM / nBins;
    let shearSum = 0;
    for (let i = 0; i < nBins; i++) {
      const r = (i + 0.5) * dr;
      shearSum += 2 * Math.PI * r * partial.shearTractionAt(r) * dr;
    }
    expect(shearSum).toBeCloseTo(ftPartial, 4);

    const gross = computeCattaneoMindlin({
      normalForceN: fn,
      tangentialForceN: mu * fn,
      frictionMu: mu,
      contactRadiusM: hertz.contactRadiusM,
      peakPressurePa: hertz.peakPressurePa
    });
    expect(gross.stickRadiusM).toBe(0);
    expect(gross.grossSlip).toBe(true);
  });

  it("proves GelSight incipient slip warns strictly before gross slip while low-force current sits inside stiction", () => {
    const ramp = simulateSlipRamp(2.5, 0.4, 1.8);
    expect(ramp.tactileDetectFtN).toBeLessThan(ramp.grossSlipFtN * 0.5);
    expect(ramp.leadMarginRatio).toBeGreaterThan(0.5);
    // At low normal force (mu*F_n = 1.0 N -> tau_load = 0.32 N·m < tau_s = 1.8 N·m), current observer never trips!
    expect(ramp.currentDetectFtN).toBeNull();

    const hertz = computeHertzContact({
      normalForceN: 6.0,
      radiusM: 0.014,
      effectiveModulusPa: 420_000
    });
    const cm = computeCattaneoMindlin({
      normalForceN: 6.0,
      tangentialForceN: 1.5,
      frictionMu: 0.45,
      contactRadiusM: hertz.contactRadiusM,
      peakPressurePa: hertz.peakPressurePa
    });
    const mod = evaluateSlipModalities(hertz, cm, 1.5, 1.6);
    expect(mod.tactileAlert).toBe(true);
    expect(mod.currentBuriedInStiction).toBe(true);
    expect(mod.rgbAlert).toBe(false);

    const gel = computeGelSightImageAndMarkers(hertz, cm, 1.5, 32, 10.5);
    expect(gel.markers).toHaveLength(64);
    expect(gel.markers.some((m) => m.inStickCore)).toBe(true);
    expect(gel.markers.some((m) => m.inSlipRing)).toBe(true);
  });
});

describe("Labs 5.4 & 5.5 — Strict KaTeX, Citations, Presets, Handles & Inspector Contracts", () => {
  const safe: SafeRect = {
    x: 320,
    y: 72,
    w: 760,
    h: 640,
    cx: 700,
    cy: 392,
    fullW: 1440,
    fullH: 900
  };

  const cases: {
    lab: LabDefinition<any>;
    code: string;
    slug: string;
    previewKind: string;
    expectedCites: Set<string>;
    paramVariants: Record<string, number | string | boolean>[];
  }[] = [
    {
      lab: lab54ManipulatorDynamicsIk,
      code: "5.4",
      slug: "manipulator-dynamics-dls-ik",
      previewKind: "manipulator",
      expectedCites: new Set(["lynch2017", "siciliano2009", "hogan1985"]),
      paramVariants: [
        { ...lab54ManipulatorDynamicsIk.defaultParams, mode: "dynamics" },
        { ...lab54ManipulatorDynamicsIk.defaultParams, mode: "ik" },
        { ...lab54ManipulatorDynamicsIk.defaultParams, mode: "nullspace" }
      ]
    },
    {
      lab: lab55TactileVisuotactileSlip,
      code: "5.5",
      slug: "tactile-visuotactile-slip",
      previewKind: "tactile",
      expectedCites: new Set(["yuan2017gelsight", "lambeta2020digit", "hogan1985", "fact2026"]),
      paramVariants: lab55TactileVisuotactileSlip.presets.map((p) => p.params)
    }
  ];

  it("satisfies all LabDefinition invariants, strict KaTeX, verified citations, HUD & SafeRect bounds", () => {
    for (const c of cases) {
      const { lab, code, slug, previewKind, expectedCites, paramVariants } = c;
      expect(lab.code).toBe(code);
      expect(lab.slug).toBe(slug);
      expect(lab.pillarId).toBe("pillar5");
      expect(lab.previewKind).toBe(previewKind);
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.diveDeeper).toHaveLength(3);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(typeof lab.Inspector).toBe("function");
      expect(typeof lab.getHandles).toBe("function");
      expect(typeof lab.onDrag).toBe("function");

      for (const k of lab.landmarkPapers) {
        expect(expectedCites.has(k), `Unexpected landmarkPaper ${k} in ${code}`).toBe(true);
        expect(Boolean(CITATIONS[k]), `Missing CITATIONS[${k}]`).toBe(true);
      }

      for (const step of lab.steps) {
        for (const k of extractCiteKeys(step.body)) {
          expect(expectedCites.has(k), `${code} step cite ${k}`).toBe(true);
          expect(Boolean(CITATIONS[k])).toBe(true);
        }
        for (const blk of extractMathBlocks(step.body)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
        }
        for (const blk of extractMathBlocks(step.tryPrompt)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
        }
      }

      for (const item of lab.diveDeeper) {
        for (const k of item.citations ?? []) {
          expect(expectedCites.has(k), `${code} dd cite ${k}`).toBe(true);
          expect(Boolean(CITATIONS[k])).toBe(true);
        }
        for (const k of extractCiteKeys(item.markdown)) {
          expect(expectedCites.has(k), `${code} dd md cite ${k}`).toBe(true);
          expect(Boolean(CITATIONS[k])).toBe(true);
        }
        for (const blk of extractMathBlocks(item.markdown)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
        }
        if (item.formula) {
          expect(() =>
            katex.renderToString(item.formula!, { displayMode: true, throwOnError: true })
          ).not.toThrow();
        }
      }

      const sim = lab.initSim({ ...lab.defaultParams });
      for (const params of paramVariants) {
        lab.stepSim?.(sim, 0.016, params, 0.5);
        const hud = lab.getHud(sim, params, 0, 0.5);
        expect(hud.length).toBeGreaterThanOrEqual(3);
        expect(hud.length).toBeLessThanOrEqual(6);

        const handles = lab.getHandles!(safe, {
          sim,
          params,
          stepIndex: 0,
          time: 0.5,
          dt: 0.016,
          playing: true,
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
        }

        const InspectorComp = lab.Inspector as React.FC<any>;
        const element = InspectorComp({
          sim,
          params,
          stepIndex: 0,
          time: 0.5,
          setParam: () => {}
        });
        expect(element).toBeTruthy();
      }
    }
  });
});
