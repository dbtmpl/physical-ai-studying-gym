import katex from "katex";
import React from "react";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab14AirfoilSeparation } from "../../labs/pillar1/lab14AirfoilSeparation";
import { lab15TurbomachineryChoking } from "../../labs/pillar1/lab15TurbomachineryChoking";
import { lab18TurbulenceClosureNut } from "../../labs/pillar1/lab18TurbulenceClosureNut";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  areaMachRatio,
  computeTurbGridScaling,
  computeVkiLs59Kpis,
  evaluateLes128Field,
  evaluatePohlhausenProfile,
  solveAirfoilAeroBL,
  solveAreaMach,
  solveNormalShock,
  solveQuasi1DNozzle,
  solveThwaitesHowarth,
  solveVortexPanelAirfoil,
  trainNutSgdComparison
} from "../cfdAeroThermo";

const ALLOWED_NEW_CITES = new Set([
  "anderson2010",
  "pope2000",
  "ferziger2020",
  "dixon2014turbo",
  "geotransolver2025",
  "flare2025"
]);

describe("Lab 1.4 — Vortex-Panel Kutta, Thwaites Howarth & Pohlhausen", () => {
  it("enforces Kutta condition and monotonic Cl(alpha) on cambered airfoil", () => {
    const sym0 = solveVortexPanelAirfoil({ aoaDeg: 0, camberPct: 0, thicknessPct: 12, nPanels: 44 });
    expect(sym0.kuttaResidual).toBeLessThan(1e-10);
    expect(Math.abs(sym0.clPressure)).toBeLessThan(1e-3);

    const cam0 = solveVortexPanelAirfoil({ aoaDeg: 0, camberPct: 4, thicknessPct: 12, nPanels: 44 });
    const cam4 = solveVortexPanelAirfoil({ aoaDeg: 4, camberPct: 4, thicknessPct: 12, nPanels: 44 });
    const cam8 = solveVortexPanelAirfoil({ aoaDeg: 8, camberPct: 4, thicknessPct: 12, nPanels: 44 });

    expect(cam0.kuttaResidual).toBeLessThan(1e-10);
    expect(cam0.clPressure).toBeGreaterThan(0.35);
    expect(cam4.clPressure).toBeGreaterThan(cam0.clPressure);
    expect(cam8.clPressure).toBeGreaterThan(cam4.clPressure);
    expect(Math.abs(cam4.clPressure - cam4.clKutta)).toBeLessThan(0.08);
  });

  it("matches Howarth linear-ramp laminar separation at x/L ~= 0.123 (+/- 0.005)", () => {
    const hw = solveThwaitesHowarth({ nPoints: 501 });
    expect(hw.xSepOverL).toBeGreaterThan(0.115);
    expect(hw.xSepOverL).toBeLessThan(0.125);
    expect(Math.abs(hw.xSepOverL - hw.xSepExact)).toBeLessThan(0.001);
    expect(Math.abs(hw.xSepOverL - 0.12)).toBeLessThan(0.005);
  });

  it("produces Pohlhausen inflection and backflow, and turbulent BL delays stall", () => {
    const attached = evaluatePohlhausenProfile({ lambdaTheta: 0.04, separated: false });
    expect(attached.uOverUe[0]).toBe(0);
    expect(attached.uOverUe[attached.uOverUe.length - 1]).toBeCloseTo(1, 6);
    expect(attached.inflectionEta).toBeNull();
    expect(attached.hasBackflow).toBe(false);

    const adverse = evaluatePohlhausenProfile({ lambdaTheta: -0.05, separated: false });
    expect(adverse.inflectionEta).not.toBeNull();

    const stalled = evaluatePohlhausenProfile({ lambdaTheta: -0.11, separated: true });
    expect(stalled.hasBackflow).toBe(true);

    const lam = solveAirfoilAeroBL({
      aoaDeg: 8.5,
      camberPct: 2,
      thicknessPct: 12,
      reynolds: 4e5,
      blRegime: "laminar"
    });
    const turb = solveAirfoilAeroBL({
      aoaDeg: 8.5,
      camberPct: 2,
      thicknessPct: 12,
      reynolds: 4e5,
      blRegime: "turbulent"
    });
    expect(lam.xSepUpper).not.toBeNull();
    expect(lam.cdFriction).toBeGreaterThan(0);
    expect(lam.cdPressure).toBeGreaterThan(0);
    if (turb.xSepUpper !== null && lam.xSepUpper !== null) {
      expect(turb.xSepUpper).toBeGreaterThan(lam.xSepUpper);
    }
  });
});

describe("Lab 1.5 — Area-Mach, Normal Shock, Choked Plateau & VKI-LS59 KPIs", () => {
  it("inverts Area-Mach relation to < 1e-10 on both subsonic and supersonic branches", () => {
    for (const ar of [1.02, 1.25, 1.8, 2.5, 4.0]) {
      const mSub = solveAreaMach(ar, "subsonic");
      const mSup = solveAreaMach(ar, "supersonic");
      expect(mSub).toBeLessThan(1.0);
      expect(mSup).toBeGreaterThan(1.0);
      expect(Math.abs(areaMachRatio(mSub) - ar)).toBeLessThan(1e-10);
      expect(Math.abs(areaMachRatio(mSup) - ar)).toBeLessThan(1e-10);
    }
  });

  it("satisfies Rankine-Hugoniot jumps and strict entropy increase deltaS > 0", () => {
    const sh = solveNormalShock(2.0);
    expect(sh.p2OverP1).toBeCloseTo(4.5, 6);
    expect(sh.rho2OverRho1).toBeCloseTo(8 / 3, 6);
    expect(sh.mach2).toBeCloseTo(Math.sqrt(1.8 / 5.4), 6);
    expect(sh.p02OverP01).toBeLessThan(1.0);
    expect(sh.deltaS).toBeGreaterThan(0);
  });

  it("places exact normal shock inside diverger and plateaus choked mass flow", () => {
    const sub = solveQuasi1DNozzle({ pbRatio: 0.97, exitAreaRatio: 2.2 });
    expect(sub.regime).toBe("subsonic");
    expect(sub.choked).toBe(false);
    expect(sub.mDot).toBeLessThan(sub.mDotChoked);

    const shock = solveQuasi1DNozzle({ pbRatio: 0.64, exitAreaRatio: 2.2 });
    expect(shock.regime).toBe("normal-shock");
    expect(shock.choked).toBe(true);
    expect(shock.xShock).not.toBeNull();
    expect(shock.xShock!).toBeGreaterThan(0.4);
    expect(shock.xShock!).toBeLessThanOrEqual(1.0);
    expect(shock.exitPressureRatio).toBeCloseTo(0.64, 4);
    expect(shock.deltaS).toBeGreaterThan(0);
    expect(shock.mDot).toBeCloseTo(shock.mDotChoked, 10);

    const sup = solveQuasi1DNozzle({ pbRatio: 0.08, exitAreaRatio: 2.2 });
    expect(sup.choked).toBe(true);
    expect(sup.mDot).toBeCloseTo(shock.mDotChoked, 10);
    expect(sup.deltaS).toBe(0);

    const kpis = computeVkiLs59Kpis({ nozzle: shock, t01K: 900, bladeSpeedU: 260 });
    expect(kpis.Q).toBeCloseTo(shock.mDot, 8);
    expect(kpis.power).toBeGreaterThan(0);
    expect(kpis.Pr).toBeGreaterThan(1);
    expect(kpis.Tr).toBeGreaterThan(1);
    expect(kpis.eth_is).toBeGreaterThan(0.3);
    expect(kpis.eth_is).toBeLessThan(1.0);
    expect(Number.isFinite(kpis.angle_out)).toBe(true);
  });
});

describe("Lab 1.8 — 128-Mode LES Parseval Conservation & SignedLog1p SA nu_t SGD", () => {
  it("obeys exact discrete Parseval identity across all 128 modes", () => {
    const coarse = evaluateLes128Field({ cutoffKc: 10, reynoldsExp: 6.0 });
    const mid = evaluateLes128Field({ cutoffKc: 28, reynoldsExp: 6.0 });
    const fine = evaluateLes128Field({ cutoffKc: 64, reynoldsExp: 6.0 });

    expect(coarse.nModes).toBe(128);
    expect(coarse.parsevalResidual).toBeLessThan(1e-11);
    expect(mid.parsevalResidual).toBeLessThan(1e-11);
    expect(fine.parsevalResidual).toBeLessThan(1e-11);

    expect(mid.resolvedFraction).toBeGreaterThan(coarse.resolvedFraction);
    expect(fine.resolvedFraction).toBeGreaterThan(mid.resolvedFraction);
    expect(coarse.tauSubgrid).toBeGreaterThan(fine.tauSubgrid);

    const sc = computeTurbGridScaling(1e6);
    expect(sc.dns).toBeGreaterThan(sc.wrles);
    expect(sc.wrles).toBeGreaterThan(sc.wmles);
    expect(sc.wmles).toBeGreaterThan(sc.rans);
  });

  it("shows Linear MSE collapsing near null while SignedLog1p + Global Camber + Clamp recovers wake", () => {
    const res = trainNutSgdComparison({ epochs: 180, wallClamp: true, useGlobalCamber: true });
    expect(res.zeroFracPct).toBeGreaterThan(85);
    expect(res.linearRelL2).toBeGreaterThan(0.75);
    expect(res.nullRelL2).toBeGreaterThan(0.8);
    expect(res.negativePredFrac).toBeGreaterThan(0);
    expect(res.signedLogRelL2).toBeLessThan(res.linearRelL2 * 0.45);
    expect(res.signedLogLogMae).toBeLessThan(res.linearLogMae * 0.35);
  });
});

describe("Pillar 1 New Labs (1.4, 1.5, 1.8) — Metadata, Handles, KaTeX & Citations", () => {
  const newLabs: LabDefinition[] = [
    lab14AirfoilSeparation,
    lab15TurbomachineryChoking,
    lab18TurbulenceClosureNut
  ];
  const safe: SafeRect = {
    x: 380,
    y: 80,
    w: 720,
    h: 720,
    cx: 740,
    cy: 440,
    fullW: 1440,
    fullH: 900
  };

  it("validates slugs, codes, presets, steps, handles, HUD, Inspector & strict KaTeX", () => {
    expect(newLabs.map((l) => l.slug)).toEqual([
      "airfoil-cp-cf-separation",
      "turbomachinery-thermo-kpis",
      "turbulence-hierarchy-nut-loss"
    ]);
    expect(newLabs.map((l) => l.code)).toEqual(["1.4", "1.5", "1.8"]);
    expect(newLabs.map((l) => l.previewKind)).toEqual(["airfoil", "nozzle", "turbulence"]);

    for (const lab of newLabs) {
      expect(lab.pillarId).toBe("pillar1");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.steps.some((s) => Boolean(s.microCheck))).toBe(true);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);

      for (const k of lab.landmarkPapers) {
        expect(ALLOWED_NEW_CITES.has(k)).toBe(true);
      }

      for (const step of lab.steps) {
        for (const k of extractCiteKeys(step.body)) {
          expect(ALLOWED_NEW_CITES.has(k)).toBe(true);
        }
        for (const blk of extractMathBlocks(step.body)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
        }
        if (step.microCheck) {
          for (const opt of step.microCheck.options) {
            for (const blk of extractMathBlocks(opt)) {
              expect(() =>
                katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
              ).not.toThrow();
            }
          }
        }
      }

      for (const item of lab.diveDeeper) {
        for (const k of item.citations ?? []) {
          expect(Boolean(CITATIONS[k]), `${lab.code} dd cite ${k}`).toBe(true);
        }
        for (const k of extractCiteKeys(item.markdown)) {
          expect(Boolean(CITATIONS[k]), `${lab.code} dd md cite ${k}`).toBe(true);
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

      const sim = lab.initSim(lab.defaultParams);
      lab.stepSim?.(sim, 0.016, lab.defaultParams, 0.016);
      const hud = lab.getHud(sim, lab.defaultParams, 0, 0.016);
      expect(hud.length).toBeGreaterThanOrEqual(3);
      expect(hud.length).toBeLessThanOrEqual(6);

      const handles =
        lab.getHandles?.(safe, {
          sim,
          params: lab.defaultParams,
          stepIndex: 0,
          time: 0.016,
          dt: 0.016,
          playing: false,
          hoveredHandle: null,
          activeHandle: null
        }) ?? [];
      expect(handles.length).toBeGreaterThanOrEqual(2);
      expect(handles.length).toBeLessThanOrEqual(4);
      for (const h of handles) {
        expect(h.x).toBeGreaterThanOrEqual(safe.x + 16);
        expect(h.x).toBeLessThanOrEqual(safe.x + safe.w - 16);
        expect(h.y).toBeGreaterThanOrEqual(safe.y + 16);
        expect(h.y).toBeLessThanOrEqual(safe.y + safe.h - 16);
        lab.onDrag?.(
          h.id,
          { x: h.x + 10, y: h.y - 6, dx: 10, dy: -6, safe, params: lab.defaultParams, time: 0.02 },
          sim
        );
      }

      if (lab.Inspector) {
        const el = React.createElement(lab.Inspector, {
          sim,
          params: lab.defaultParams,
          stepIndex: 0,
          time: 0.02,
          setParam: () => {}
        });
        expect(el).toBeTruthy();
      }

      // Exercise draw() in all presets with a lightweight 2D canvas mock
      const noop = () => {};
      const mockGrad = { addColorStop: noop };
      const mockCtx = {
        save: noop,
        restore: noop,
        beginPath: noop,
        closePath: noop,
        moveTo: noop,
        lineTo: noop,
        arc: noop,
        arcTo: noop,
        rect: noop,
        clip: noop,
        fill: noop,
        stroke: noop,
        fillRect: noop,
        strokeRect: noop,
        setLineDash: noop,
        fillText: noop,
        quadraticCurveTo: noop,
        createLinearGradient: () => mockGrad,
        measureText: (t: string) => ({ width: t.length * 6 }),
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        lineCap: "butt",
        lineJoin: "miter",
        font: "",
        textAlign: "left",
        textBaseline: "alphabetic",
        shadowColor: "",
        shadowBlur: 0,
        shadowOffsetY: 0,
        globalAlpha: 1
      } as unknown as CanvasRenderingContext2D;

      for (const preset of lab.presets) {
        const pSim = lab.initSim(preset.params);
        const pState = {
          sim: pSim,
          params: preset.params,
          stepIndex: 0,
          time: 0.1,
          dt: 0.016,
          playing: false,
          hoveredHandle: null,
          activeHandle: null
        };
        expect(() => lab.draw(mockCtx, safe, pState)).not.toThrow();
        const pHandles = lab.getHandles?.(safe, pState) ?? [];
        expect(pHandles.length).toBeGreaterThanOrEqual(1);
        for (const h of pHandles) {
          expect(Number.isFinite(h.x)).toBe(true);
          expect(Number.isFinite(h.y)).toBe(true);
          expect(h.x).toBeGreaterThanOrEqual(safe.x + 16);
          expect(h.x).toBeLessThanOrEqual(safe.x + safe.w - 16);
          expect(h.y).toBeGreaterThanOrEqual(safe.y + 16);
          expect(h.y).toBeLessThanOrEqual(safe.y + safe.h - 16);
        }
      }

      lab.resetSim?.(sim, lab.defaultParams);
    }
  });
});
