import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab16FvmFdmLbm } from "../../labs/pillar1/lab16FvmFdmLbm";
import { lab17UpwindingFluxLimiters } from "../../labs/pillar1/lab17UpwindingFluxLimiters";
import { lab19FrontierTreeOperators } from "../../labs/pillar1/lab19FrontierTreeOperators";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  D2Q9_CS2,
  D2Q9_WEIGHTS,
  buildFrontierAirfoilCloud,
  compute3DLbmVramBudget,
  computeEulerIntegrals,
  computeTotalVariation,
  createD2Q9Sim,
  estimateShockLocation,
  evaluateCadJitterAndSobolev,
  evaluateFourCellFvmVsFdm,
  gatherNeighborsFirstK,
  gatherNeighborsSorted,
  gatherNeighborsUnsortedHeap,
  initBurgersProfile,
  initLinearAdvectionProfile,
  initSodTube,
  probeD2Q9Node,
  runAbUptRouting,
  runBallTreePartition,
  runD2Q9Poiseuille,
  runNeighborTieBreakExperiment,
  solveSodExact,
  stepBurgersConservative,
  stepBurgersNonConservative,
  stepD2Q9,
  stepEulerSod,
  stepLinearAdvection
} from "../cfdDiscretization";

function assertStrictKatex(tex: string, context: string, displayMode = false) {
  const html = katex.renderToString(tex, {
    displayMode,
    throwOnError: true,
    strict: "ignore"
  });
  expect(html, `KaTeX error in ${context}: ${tex}`).not.toContain("katex-error");
}

describe("Lab 1.6: FVM vs FDM Conservation, D2Q9 LBM & 3D VRAM Trap", () => {
  it("conserves global flux to < 1e-13 in FVM on skewed quads while non-conservative FDM drifts", () => {
    const ortho = evaluateFourCellFvmVsFdm(0.5, 0.5);
    expect(ortho.fvmGlobalConservationError).toBeLessThan(1e-13);
    expect(ortho.internalCancelResidual).toBeLessThan(1e-14);
    expect(ortho.meanSkewness).toBeCloseTo(0, 6);

    const skewed = evaluateFourCellFvmVsFdm(0.74, 0.28);
    expect(skewed.meanSkewness).toBeGreaterThan(0.35);
    expect(skewed.internalCancelResidual).toBeLessThan(1e-14);
    expect(skewed.fvmGlobalConservationError).toBeLessThan(1e-13);
    expect(skewed.fdmGlobalConservationError).toBeGreaterThan(1e-3);
  });

  it("enforces exact D2Q9 weights summing to 1.0 and matches analytical Poiseuille parabola (L_inf < 0.02)", () => {
    expect(D2Q9_WEIGHTS[0]).toBeCloseTo(4 / 9, 12);
    expect(D2Q9_WEIGHTS[1]).toBeCloseTo(1 / 9, 12);
    expect(D2Q9_WEIGHTS[5]).toBeCloseTo(1 / 36, 12);
    expect(D2Q9_CS2).toBeCloseTo(1 / 3, 12);
    const wSum = D2Q9_WEIGHTS.reduce((a, b) => a + b, 0);
    expect(wSum).toBeCloseTo(1.0, 12);

    const pois = runD2Q9Poiseuille({ nx: 48, ny: 24, tau: 0.85, bodyForceX: 6e-5, steps: 3200 });
    expect(pois.weightsSum).toBeCloseTo(1.0, 12);
    expect(pois.lInfError).toBeLessThan(0.02);
    expect(pois.l2Error).toBeLessThan(0.015);
  });

  it("runs 48x24 D2Q9 cylinder flow and computes 24 GB VRAM y+ trap", () => {
    const lbm = createD2Q9Sim({ nx: 48, ny: 24, tau: 0.6, uInlet: 0.09, mode: "cylinder" });
    stepD2Q9(lbm, 40);
    const probe = probeD2Q9Node(lbm, 24, 12);
    expect(probe.f).toHaveLength(9);
    expect(probe.fEq).toHaveLength(9);
    expect(Number.isFinite(probe.speed)).toBe(true);
    expect(probe.rho).toBeGreaterThan(0.8);

    const budget = compute3DLbmVramBudget({ voxelSizeMm: 2.0, reynolds: 5e6 });
    expect(budget.minFeasibleYPlusAt24Gb).toBeGreaterThan(250);
    expect(budget.memoryExplosionRatio).toBeGreaterThan(1e4);
  });
});

describe("Lab 1.7: 1D Finite-Volume Hyperbolic Solver (Linear, Burgers, Sod)", () => {
  it("keeps TVD schemes strictly total-variation-diminishing on linear advection", () => {
    const n = 120;
    const dx = 1 / n;
    const cfl = 0.65;
    const dt = cfl * dx;

    for (const limiter of ["minmod", "vanleer", "superbee"] as const) {
      let u = initLinearAdvectionProfile(n);
      const tv0 = computeTotalVariation(u);
      for (let step = 0; step < 30; step++) {
        const next = stepLinearAdvection(u, 1.0, dx, dt, "muscl_tvd", limiter);
        const tvNext = computeTotalVariation(next);
        expect(tvNext).toBeLessThanOrEqual(computeTotalVariation(u) + 1e-11);
        u = next;
      }
      expect(computeTotalVariation(u)).toBeLessThanOrEqual(tv0 + 1e-11);
    }

    // Lax-Wendroff overshoots and grows TV
    let uLw = initLinearAdvectionProfile(n);
    const tvLw0 = computeTotalVariation(uLw);
    for (let step = 0; step < 20; step++) {
      uLw = stepLinearAdvection(uLw, 1.0, dx, dt, "lax_wendroff");
    }
    expect(computeTotalVariation(uLw)).toBeGreaterThan(tvLw0 + 0.1);
  });

  it("matches exact Rankine-Hugoniot shock speed s = 0.5(u_L + u_R) in conservative Burgers while non-conservative lags", () => {
    const n = 120;
    const dx = 1 / n;
    const uL = 1.2;
    const uR = 0.2;
    const xJump = 0.2;
    const sExact = 0.5 * (uL + uR); // 0.7

    let uCons = initBurgersProfile(n, uL, uR, xJump);
    let uNon = initBurgersProfile(n, uL, uR, xJump);
    let t = 0;
    const dt = 0.5 * dx;
    for (let step = 0; step < 120; step++) {
      uCons = stepBurgersConservative(uCons, dx, dt, "muscl_tvd", "vanleer");
      uNon = stepBurgersNonConservative(uNon, dx, dt);
      t += dt;
    }

    const xExact = xJump + sExact * t;
    const xCons = estimateShockLocation(uCons, dx, uL, uR);
    const xNon = estimateShockLocation(uNon, dx, uL, uR);

    expect(Math.abs(xCons - xExact)).toBeLessThan(0.015);
    expect(xNon).toBeLessThan(xExact - 0.08);
  });

  it("preserves total mass and energy in 1D Euler Sod shock tube and aligns with exact Riemann solution", () => {
    const n = 120;
    const dx = 1 / n;
    let sod = initSodTube(n, 1.4);
    const initInt = computeEulerIntegrals(sod, dx);

    let t = 0;
    for (let step = 0; step < 60; step++) {
      const dt = 0.002;
      sod = stepEulerSod(sod, dx, dt, "muscl_tvd", "vanleer", 1.4);
      t += dt;
    }
    const endInt = computeEulerIntegrals(sod, dx);
    expect(Math.abs(endInt.totalMass - initInt.totalMass)).toBeLessThan(1e-10);
    expect(Math.abs(endInt.totalEnergy - initInt.totalEnergy)).toBeLessThan(1e-10);

    const xs = Array.from({ length: n }, (_, i) => (i + 0.5) * dx);
    const exact = solveSodExact(xs, t, 1.4, 0.5);
    expect(exact.shockPos).toBeGreaterThan(exact.contactPos);
    expect(exact.contactPos).toBeGreaterThan(exact.rarefactionTailPos);

    let l1Rho = 0;
    for (let i = 0; i < n; i++) {
      l1Rho += Math.abs(sod.rho[i] - exact.rho[i]) * dx;
    }
    expect(l1Rho).toBeLessThan(0.025);
  });
});

describe("Lab 1.9: Erwin Ball-Tree, AB-UPT, Lipschitz-1 sdf_cad & _vec3_gt Tie-Break", () => {
  it("builds balanced recursive Ball-Tree partitions and AB-UPT anchor routing", () => {
    const cloud = buildFrontierAirfoilCloud(1901);
    expect(cloud).toHaveLength(128);

    const bt = runBallTreePartition(cloud, 8, Math.PI / 6);
    expect(bt.leaves.length).toBeGreaterThanOrEqual(16);
    expect(bt.crossLinks).toHaveLength(bt.leaves.length - 1);
    expect(bt.speedupRatio).toBeGreaterThan(100);

    const ab = runAbUptRouting(cloud, -0.05, 0.14, 16);
    expect(ab.surfaceAnchors.length + ab.volumeAnchors.length).toBe(16);
    expect(Number.isFinite(ab.probePressureEstimate)).toBe(true);
  });

  it("satisfies exact Lipschitz-1 bound |Δsdf| <= ||δ|| while GLOBE 2D dipole spikes", () => {
    for (const jitterAmp of [0.005, 0.018, 0.035]) {
      const res = evaluateCadJitterAndSobolev({
        probeX: 0.0,
        probeY: 0.068,
        jitterAmp,
        sobolevGamma: 0.5
      });
      expect(res.lipschitzBoundSatisfied).toBe(true);
      expect(res.sdfDelta).toBeLessThanOrEqual(res.maxVertexShift + 1e-12);
      expect(res.sobolevLossSdf).toBeLessThan(res.sobolevLossGlobe);
    }
  });

  it("achieves 0.000 permutation drift with _vec3_gt sorted heap across arbitrary vertex shuffles", () => {
    for (const seed of [3, 7, 13, 19]) {
      const exp = runNeighborTieBreakExperiment(seed, 6);
      expect(exp.sortedDriftPa).toBe(0);
      expect(exp.sortedBase.canonicalIds).toEqual(exp.sortedShuffled.canonicalIds);
      expect(exp.firstKDriftPa).toBeGreaterThan(50);
      expect(exp.unsortedDriftPa).toBeGreaterThan(5);

      // Direct unit check on gather functions
      const q: [number, number, number] = [0, 0, 0];
      const f1 = gatherNeighborsFirstK(exp.candidates, q, 0.28, 6);
      const f2 = gatherNeighborsFirstK(exp.shuffledCandidates, q, 0.28, 6);
      expect(f1.canonicalIds).not.toEqual(f2.canonicalIds);

      const u1 = gatherNeighborsUnsortedHeap(exp.candidates, q, 0.28, 6);
      const u2 = gatherNeighborsUnsortedHeap(exp.shuffledCandidates, q, 0.28, 6);
      expect(u1.canonicalIds).not.toEqual(u2.canonicalIds);

      const s1 = gatherNeighborsSorted(exp.candidates, q, 0.28, 6);
      const s2 = gatherNeighborsSorted(exp.shuffledCandidates, q, 0.28, 6);
      expect(s1.canonicalIds).toEqual(s2.canonicalIds);
    }
  });
});

describe("Labs 1.6, 1.7, 1.9 Metadata, KaTeX, Citations & Lifecycle", () => {
  const newLabs: LabDefinition[] = [
    lab16FvmFdmLbm,
    lab17UpwindingFluxLimiters,
    lab19FrontierTreeOperators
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

  it("validates metadata, presets, steps, citations, KaTeX, handles, and lifecycle", () => {
    expect(newLabs.map((l) => l.code)).toEqual(["1.6", "1.7", "1.9"]);
    expect(newLabs.map((l) => l.slug)).toEqual([
      "fvm-fdm-lbm-discretization",
      "upwinding-shocks-flux-limiters",
      "frontier-3d-operators-erwin-abupt"
    ]);

    for (const lab of newLabs) {
      expect(lab.pillarId).toBe("pillar1");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps.some((s) => Boolean(s.microCheck))).toBe(true);
      expect(lab.Inspector).toBeDefined();

      // Verify landmarkPapers & inline [@cite] exist in CITATIONS
      for (const k of lab.landmarkPapers) {
        expect(CITATIONS[k], `Missing citation ${k} in ${lab.code}`).toBeDefined();
      }

      const texts: string[] = [lab.subtitle];
      for (const step of lab.steps) {
        texts.push(step.body, step.tryPrompt);
        if (step.microCheck) {
          texts.push(
            step.microCheck.question,
            ...step.microCheck.options,
            step.microCheck.explanation
          );
        }
      }
      for (const dd of lab.diveDeeper) {
        texts.push(dd.markdown);
        if (dd.formula) {
          assertStrictKatex(dd.formula, `${lab.code} diveDeeper ${dd.id}`, true);
        }
        for (const ck of dd.citations ?? []) {
          expect(CITATIONS[ck], `Missing citation ${ck} in ${lab.code}`).toBeDefined();
        }
      }

      for (const txt of texts) {
        for (const ck of extractCiteKeys(txt)) {
          expect(CITATIONS[ck], `Missing inline citation ${ck} in ${lab.code}`).toBeDefined();
        }
        for (const blk of extractMathBlocks(txt)) {
          assertStrictKatex(blk.tex, `${lab.code}`, blk.display);
        }
      }

      // Exercise lifecycle across every preset mode
      for (const preset of lab.presets) {
        const sim = lab.initSim(preset.params);
        lab.stepSim?.(sim, 0.032, preset.params, 0.032);
        const hud = lab.getHud(sim, preset.params, 0, 0.032);
        expect(hud.length).toBeGreaterThanOrEqual(3);
        expect(hud.length).toBeLessThanOrEqual(6);

        const state = {
          sim,
          params: preset.params,
          stepIndex: 0,
          time: 0.032,
          dt: 0.032,
          playing: true,
          hoveredHandle: null,
          activeHandle: null
        };
        const handles = lab.getHandles?.(safe, state) ?? [];
        expect(handles.length).toBeGreaterThanOrEqual(1);
        for (const h of handles) {
          expect(h.x).toBeGreaterThanOrEqual(safe.x);
          expect(h.x).toBeLessThanOrEqual(safe.x + safe.w);
          expect(h.y).toBeGreaterThanOrEqual(safe.y);
          expect(h.y).toBeLessThanOrEqual(safe.y + safe.h);
          lab.onDrag?.(
            h.id,
            {
              x: h.x + 10,
              y: h.y - 8,
              dx: 10,
              dy: -8,
              safe,
              params: preset.params,
              time: 0.05
            },
            sim
          );
        }
        lab.resetSim?.(sim, preset.params);
      }
    }
  });
});
