import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab07PidLqrMppi } from "../../labs/foundations/lab07PidLqrMppi";
import { lab08BcDaggerRecap } from "../../labs/foundations/lab08BcDaggerRecap";
import { lab09GpuRooflineAoti } from "../../labs/foundations/lab09GpuRooflineAoti";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  analyzePidDelayMargin,
  buildCartPoleSystem,
  buildDoubleIntegratorSystem,
  computeAotiWaterfall,
  computeCnfVsFlowFlops,
  computeCubeSphereRejection,
  computeFlashAttnTiling,
  computeRooflinePoint,
  computeTopKTraffic,
  evaluateBcVsDagger,
  evaluateRecapVsGrpo,
  runLab07Comparison,
  solveDare4x4,
  solveMppiStep
} from "../foundationsControlSys";

const EXPECTED_CITE_KEYS = new Set([
  "williams2017mppi",
  "lynch2017",
  "siciliano2009",
  "hairer2006",
  "ross2011dagger",
  "shao2024",
  "recap2025",
  "lipman2023",
  "meanflow2025",
  "williams2009roofline",
  "dao2022flashattn",
  "flare2025",
  "geotransolver2025"
]);

describe("Lab 0.7 — PID Delay Margin, 4x4 DARE LQR & 64-Trajectory MPPI", () => {
  it("solves 4x4 DARE with residual < 1e-8 and closed-loop eigenvalues |λ| < 1", () => {
    const dt = 0.02;
    const di = buildDoubleIntegratorSystem(dt);
    const Q = [
      [8, 0, 0, 0],
      [0, 8, 0, 0],
      [0, 0, 2.8, 0],
      [0, 0, 0, 2.8]
    ];
    const R = [
      [0.25, 0],
      [0, 0.25]
    ];
    const dareDi = solveDare4x4(di.A, di.B, Q, R);
    expect(dareDi.residual).toBeLessThan(1e-8);
    expect(dareDi.stable).toBe(true);
    expect(dareDi.maxEigMag).toBeLessThan(1.0);
    for (const ev of dareDi.eigenvalues) {
      expect(ev.mag).toBeLessThan(1.0);
    }

    const cp = buildCartPoleSystem(dt);
    const cpQ = [
      [2, 0, 0, 0],
      [0, 0.4, 0, 0],
      [0, 0, 12, 0],
      [0, 0, 0, 1]
    ];
    const cpR = [[0.2]];
    const dareCp = solveDare4x4(cp.A, cp.B, cpQ, cpR);
    expect(dareCp.residual).toBeLessThan(1e-8);
    expect(dareCp.stable).toBe(true);
    expect(dareCp.maxEigMag).toBeLessThan(1.0);
  });

  it("flags PID delay instability at exact ωc * τd >= φm margin", () => {
    const below = analyzePidDelayMargin(12, 1.5, 3.2, 40);
    expect(below.unstable).toBe(false);
    expect(below.delayPhaseRad).toBeLessThan(below.phiMRad);

    const above = analyzePidDelayMargin(12, 1.5, 3.2, below.tauCritMs + 15);
    expect(above.unstable).toBe(true);
    expect(above.delayPhaseRad).toBeGreaterThanOrEqual(above.phiMRad);
  });

  it("normalizes 64 MPPI rollout weights to 1 and detours a central obstacle", () => {
    const plan = solveMppiStep({
      state: [-0.85, 0.02, 0, 0],
      goal: { x: 0.85, y: 0.0 },
      obs: { x: 0.0, y: 0.0 },
      obsR: 0.24,
      uMax: 6.0,
      lambda: 0.9,
      numRollouts: 64
    });

    expect(plan.weights).toHaveLength(64);
    const sumW = plan.weights.reduce((a, b) => a + b, 0);
    expect(sumW).toBeCloseTo(1.0, 8);
    for (const w of plan.weights) {
      expect(w).toBeGreaterThanOrEqual(0);
    }

    const comp = runLab07Comparison({
      start: { x: -0.86, y: 0.02 },
      goal: { x: 0.86, y: 0.0 },
      obs: { x: 0.0, y: 0.0 },
      obsR: 0.24,
      kp: 8.5,
      ki: 0.9,
      kd: 4.2,
      tauMs: 30,
      uMax: 6.0,
      lqrQ: 8.0,
      lqrR: 0.25,
      mppiLambda: 0.9
    });
    expect(comp.lqr.collided).toBe(true);
    expect(comp.mppi.collided).toBe(false);
    expect(comp.mppi.finalErr).toBeLessThan(0.25);
  });
});

describe("Lab 0.8 — RBF Ridge BC vs DAgger, CNF FLOPs & RECAP vs GRPO", () => {
  it("reduces rollout error dramatically after DAgger rounds", () => {
    const res = evaluateBcVsDagger({
      nDemos: 5,
      epsPerturb: 0.14,
      daggerRounds: 4,
      bendAmp: 0.38,
      corridorHalfWidth: 0.16,
      regLambda: 0.018
    });

    expect(res.roundErrors).toHaveLength(5);
    expect(res.daggerMeanErr).toBeLessThan(res.bcMeanErr * 0.65);
    expect(res.daggerOutPct).toBeLessThanOrEqual(res.bcOutPct);
  });

  it("shows simulation-free CFM slashes FLOPs vs exact CNF trace", () => {
    const fl = computeCnfVsFlowFlops({
      dim: 32,
      width: 128,
      depth: 4,
      odeSteps: 20
    });
    expect(fl.speedupExactVsCfm).toBeGreaterThan(100);
    expect(fl.cfmFlops).toBeLessThan(fl.cnfExactFlops);
  });

  it("computes GRPO (G=8) rollouts and clips probability ratios r_i to [1-ε, 1+ε]", () => {
    const eps = 0.2;
    const rl = evaluateRecapVsGrpo({
      obsY: 0.0,
      obsR: 0.24,
      recapThreshold: 0.15,
      grpoEps: eps
    });

    expect(rl.grpoRollouts).toHaveLength(8);
    expect(rl.grpoClippedCount).toBeGreaterThan(0);
    for (const r of rl.grpoRollouts) {
      expect(r.clippedRatio).toBeGreaterThanOrEqual(1 - eps - 1e-9);
      expect(r.clippedRatio).toBeLessThanOrEqual(1 + eps + 1e-9);
    }
    expect(rl.recapAccepted.length).toBeGreaterThan(0);
    expect(rl.recapMeanReward).toBeGreaterThan(rl.grpoMeanReward);
  });
});

describe("Lab 0.9 — Roofline, 3D Cube-Sphere Rejection, Top-K, FlashAttn & AOTI", () => {
  it("computes exact L4 GDDR6 (403.3) and H100 HBM3 (295.2) ridge points", () => {
    const l4Low = computeRooflinePoint("l4", 20);
    expect(l4Low.ridgePoint).toBeCloseTo(403.3333, 1);
    expect(l4Low.regime).toBe("Memory-Bound");
    expect(l4Low.attainableTflops).toBeCloseTo(6.0, 4);

    const h100High = computeRooflinePoint("h100", 500);
    expect(h100High.ridgePoint).toBeCloseTo(295.2239, 1);
    expect(h100High.regime).toBe("Compute-Bound");
    expect(h100High.attainableTflops).toBeCloseTo(989, 2);
  });

  it("proves 5x5x5 (0.5r) vs 3x3x3 (1.0r) cube-sphere fills 0.2681 vs 0.1551 (1.728x)", () => {
    const cs = computeCubeSphereRejection(1.0, 6000);
    expect(cs.fine5FillFrac).toBeCloseTo((4 * Math.PI) / 3 / Math.pow(2.5, 3), 6);
    expect(cs.fine5FillFrac).toBeCloseTo(0.2681, 3);
    expect(cs.coarse3FillFrac).toBeCloseTo((4 * Math.PI) / 3 / Math.pow(3.0, 3), 6);
    expect(cs.coarse3FillFrac).toBeCloseTo(0.1551, 3);
    expect(cs.rejectionRatio).toBeCloseTo(1.728, 4);
  });

  it("computes Register Top-K, FlashAttention SRAM savings, and AOTI speedup", () => {
    const topk = computeTopKTraffic(65536, 224, 64);
    expect(topk.trafficReductionRatio).toBeGreaterThan(2);

    const flash = computeFlashAttnTiling({
      nTokens: 65536,
      kNeighbors: 64,
      dimC: 64,
      tileR: 64,
      tileC: 64
    });
    expect(flash.hbmSavingsRatio).toBeGreaterThan(10);
    expect(flash.fitsL4Sram).toBe(true);

    const aoti = computeAotiWaterfall(32768, "l4");
    expect(aoti).toHaveLength(3);
    expect(aoti[2].totalMs).toBeLessThan(aoti[0].totalMs);
    expect(aoti[2].speedupVsEager).toBeGreaterThan(1.5);
  });
});

describe("Section 0 Part B Labs (0.7, 0.8, 0.9) — KaTeX, Citations & Contracts", () => {
  const NEW_LABS: LabDefinition<any>[] = [
    lab07PidLqrMppi,
    lab08BcDaggerRecap,
    lab09GpuRooflineAoti
  ];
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

  it("passes strict KaTeX throwOnError: true, verified citations, presets, handles & HUD contracts", () => {
    expect(NEW_LABS.map((l) => l.code)).toEqual(["0.7", "0.8", "0.9"]);

    for (const lab of NEW_LABS) {
      expect(lab.pillarId).toBe("foundations");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);

      for (const k of lab.landmarkPapers) {
        expect(EXPECTED_CITE_KEYS.has(k), `${lab.code} landmark ${k}`).toBe(true);
      }

      for (const step of lab.steps) {
        for (const k of extractCiteKeys(step.body)) {
          expect(EXPECTED_CITE_KEYS.has(k), `${lab.code} step cite ${k}`).toBe(true);
        }
        for (const blk of extractMathBlocks(step.body)) {
          expect(() =>
            katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true })
          ).not.toThrow();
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
          x: handles![0].x + 18,
          y: handles![0].y - 12,
          dx: 18,
          dy: -12,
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
