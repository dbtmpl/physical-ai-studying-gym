import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab24SdfEikonalSimp } from "../../labs/pillar2/lab24SdfEikonalSimp";
import { lab25ParetoBoOperators } from "../../labs/pillar2/lab25ParetoBoOperators";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  buildQ4StiffnessMatrix,
  computeExpectedImprovement,
  computeParetoFrontier,
  eigSymmetricJacobi,
  evaluateCsgEikonalGrid,
  evaluateOperatorPermutationBenchmark,
  fitMatern52Gp,
  hiddenEgoObjective,
  runSimpCantilever,
  runThinAirfoilNormalRepair,
  type CsgSceneParams
} from "../cadOptExt";

const LAB24_CITES = new Set([
  "bendsoe2003",
  "hughes2000fem",
  "jacobson2013",
  "occt",
  "barill2018"
]);

const LAB25_CITES = new Set([
  "jones1998ego",
  "rasmussen2006gp",
  "lu2021deeponet",
  "shapedino2026",
  "gano2026",
  "alexandrov1998"
]);

describe("Lab 2.4 — Smooth-Min CSG Eikonal, Airfoil Normal Repair & Q4 SIMP FEM", () => {
  it("smooth-min smin breaks Eikonal ||∇φ|| = 1 in the blend zone while hard min stays unit away from medial axis", () => {
    const base: Omit<CsgSceneParams, "mode" | "blendK"> = {
      circleCenter: { x: -0.25, y: 0.0 },
      circleRadius: 0.36,
      boxCenter: { x: 0.25, y: 0.0 },
      boxHalf: { x: 0.32, y: 0.24 },
      boxCornerRadius: 0.06
    };

    const hardGrid = evaluateCsgEikonalGrid({ ...base, mode: "hard", blendK: 0 });
    const polyGrid = evaluateCsgEikonalGrid({ ...base, mode: "poly", blendK: 0.30 });
    const lseGrid = evaluateCsgEikonalGrid({ ...base, mode: "lse", blendK: 0.30 });

    expect(hardGrid.bandMeanViolation).toBeLessThan(0.03);
    expect(polyGrid.bandMeanViolation).toBeGreaterThan(hardGrid.bandMeanViolation * 2.5);
    expect(polyGrid.bandMaxViolation).toBeGreaterThan(0.35);
    expect(lseGrid.bandMaxViolation).toBeGreaterThan(0.35);
  });

  it("elem_plus_tangent stays 100% side-faithful on thin airfoil while euclidean_knn flips normals across the thin gap", () => {
    const res = runThinAirfoilNormalRepair({
      thickness: 0.036,
      nChordSamples: 16,
      camber: 0.075,
      seed: 2026
    });

    expect(res.topoAccuracy).toBe(1.0);
    expect(res.topoFlippedCount).toBe(0);
    expect(res.knnFlippedCount).toBeGreaterThan(2);
    expect(res.knnAccuracy).toBeLessThan(0.88);
    expect(res.gapJumps).toBeGreaterThan(0);
  });

  it("Q4 plane-stress k0 is symmetric PSD with exact 3 zero rigid-body eigenvalues and 5 positive eigenvalues", () => {
    const k0 = buildQ4StiffnessMatrix(1.0, 0.3);
    expect(k0).toHaveLength(8);
    for (let i = 0; i < 8; i++) {
      expect(k0[i]).toHaveLength(8);
      for (let j = 0; j < 8; j++) {
        expect(Math.abs(k0[i][j] - k0[j][i])).toBeLessThan(1e-13);
      }
    }

    const eigs = eigSymmetricJacobi(k0);
    expect(eigs).toHaveLength(8);
    // 3 zero rigid-body modes
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(eigs[i])).toBeLessThan(1e-10);
    }
    // 5 strictly positive deformation modes
    for (let i = 3; i < 8; i++) {
      expect(eigs[i]).toBeGreaterThan(0.1);
    }
  });

  it("18x9 Q4 SIMP reduces compliance f^T u while honoring volume fraction Vf (±0.02), and filter suppresses checkerboarding", () => {
    const filtered = runSimpCantilever({
      nelx: 18,
      nely: 9,
      volFrac: 0.45,
      penaltyP: 3.0,
      filterEnabled: true,
      rMin: 1.5,
      nIters: 24,
      loadYNorm: 0.5
    });

    expect(filtered.finalCompliance).toBeLessThan(filtered.initialCompliance * 0.55);
    expect(Math.abs(filtered.volumeFraction - 0.45)).toBeLessThanOrEqual(0.02);
    expect(filtered.state.solveTimeMs).toBeLessThan(25);

    const unfiltered = runSimpCantilever({
      nelx: 18,
      nely: 9,
      volFrac: 0.45,
      penaltyP: 3.0,
      filterEnabled: false,
      nIters: 24,
      loadYNorm: 0.5
    });

    expect(Math.abs(unfiltered.volumeFraction - 0.45)).toBeLessThanOrEqual(0.02);
    expect(unfiltered.checkerboardIndex).toBeGreaterThan(filtered.checkerboardIndex * 1.4);
  });
});

describe("Lab 2.5 — Non-Convex Pareto, Cholesky Matérn-5/2 GP + EI & Neural Operators", () => {
  it("Chebyshev and epsilon-constraint visit non-convex Pareto points skipped by linear scalarization", () => {
    const res = computeParetoFrontier({ weight: 0.52, epsilonBound: 0.68 });
    expect(res.linearSkippedFraction).toBeGreaterThan(0.4);
    expect(res.linearChoice.inNonConvexIndent).toBe(false);
    expect(res.chebyshevChoice.inNonConvexIndent).toBe(true);
    expect(res.epsilonChoice.inNonConvexIndent).toBe(true);

    // Every frontier point must be non-dominated (strictly increasing J1, strictly decreasing J2)
    for (let i = 1; i < res.frontier.length; i++) {
      expect(res.frontier[i].j1).toBeGreaterThan(res.frontier[i - 1].j1);
      expect(res.frontier[i].j2).toBeLessThan(res.frontier[i - 1].j2);
    }
  });

  it("Matérn-5/2 GP interpolates observed points (|μ(x_i) - y_i| < 1e-4) and EI(x_i) ≈ 0 at observed points", () => {
    const xTrain = [0.08, 0.34, 0.62, 0.92];
    const yTrain = xTrain.map(hiddenEgoObjective);
    const xTest = [...xTrain, 0.21, 0.48, 0.77];

    const gp = fitMatern52Gp(xTrain, yTrain, xTest, {
      lengthscale: 0.15,
      noiseVar: 1e-8,
      signalStd: 0.35,
      xi: 0.01
    });

    for (let i = 0; i < xTrain.length; i++) {
      expect(Math.abs(gp.mean[i] - yTrain[i])).toBeLessThan(1e-4);
      expect(gp.std[i]).toBeLessThan(1e-3);
      expect(gp.ei[i]).toBeLessThan(1e-5);
    }

    // Unobserved gaps should have positive uncertainty and positive EI peak
    const eiGap = Math.max(gp.ei[4], gp.ei[5], gp.ei[6]);
    expect(eiGap).toBeGreaterThan(1e-4);
    expect(computeExpectedImprovement(gp.fMin - 0.1, 0.2, gp.fMin, 0.01)).toBeGreaterThan(0.05);
  });

  it("Operator permutation test reproduces FixedMesh_POD_Oracle 0.0134 -> 277.12 blowup vs DeepONet & Shape-DINO invariance", () => {
    const bench = evaluateOperatorPermutationBenchmark({ permuted: true });
    const pod = bench.rows.find((r) => r.id === "fixed_pod")!;
    const deep = bench.rows.find((r) => r.id === "deeponet")!;
    const dino = bench.rows.find((r) => r.id === "shape_dino")!;

    expect(pod.canonicalL2).toBeCloseTo(0.0134, 4);
    expect(pod.permutedL2).toBeCloseTo(277.12, 2);
    expect(pod.permutationInvariant).toBe(false);

    expect(deep.permutationInvariant).toBe(true);
    expect(deep.permutedL2).toBe(deep.canonicalL2);

    expect(dino.permutationInvariant).toBe(true);
    expect(dino.permutedL2).toBe(dino.canonicalL2);
    expect(dino.frechetGradError).toBeLessThan(deep.frechetGradError * 0.2);
  });
});

describe("Labs 2.4 & 2.5 — Pedagogical, KaTeX, Citation & Handle Integrity", () => {
  const safe: SafeRect = {
    x: 368,
    y: 76,
    w: 732,
    h: 740,
    cx: 734,
    cy: 446,
    fullW: 1440,
    fullH: 900
  };

  const cases: {
    lab: LabDefinition<any>;
    cites: Set<string>;
    code: string;
    slug: string;
    previewKind: string;
    modes: string[];
  }[] = [
    {
      lab: lab24SdfEikonalSimp,
      cites: LAB24_CITES,
      code: "2.4",
      slug: "sdf-eikonal-levelset-simp",
      previewKind: "simp",
      modes: ["csg", "airfoil", "simp"]
    },
    {
      lab: lab25ParetoBoOperators,
      cites: LAB25_CITES,
      code: "2.5",
      slug: "pareto-bayesian-opt-operators",
      previewKind: "pareto",
      modes: ["pareto", "ego", "operators"]
    }
  ];

  it("validates strict KaTeX, verified citations, presets, steps, diveDeeper, HUD & handles across all modes", () => {
    for (const { lab, cites, code, slug, previewKind, modes } of cases) {
      expect(lab.code).toBe(code);
      expect(lab.slug).toBe(slug);
      expect(lab.pillarId).toBe("pillar2");
      expect(lab.previewKind).toBe(previewKind);
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.diveDeeper).toHaveLength(3);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(typeof lab.Inspector).toBe("function");
      expect(typeof lab.getHandles).toBe("function");
      expect(typeof lab.onDrag).toBe("function");

      for (const k of lab.landmarkPapers) {
        expect(cites.has(k), `Unexpected landmarkPaper ${k} in ${code}`).toBe(true);
        expect(Boolean(CITATIONS[k]), `Missing CITATIONS[${k}]`).toBe(true);
      }

      // Verify HUD and 2..4 drag handles inside SafeRect for every mode
      const sim = lab.initSim({ ...lab.defaultParams });
      for (const m of modes) {
        const params = { ...lab.defaultParams, mode: m };
        const hud = lab.getHud(sim, params, 0, 0);
        expect(hud.length).toBeGreaterThanOrEqual(3);
        expect(hud.length).toBeLessThanOrEqual(6);
        for (const metric of hud) {
          expect(metric.label.trim().length).toBeGreaterThan(0);
          expect(metric.value.trim().length).toBeGreaterThan(0);
        }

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
          expect(h.x).toBeGreaterThanOrEqual(safe.x);
          expect(h.x).toBeLessThanOrEqual(safe.x + safe.w);
          expect(h.y).toBeGreaterThanOrEqual(safe.y);
          expect(h.y).toBeLessThanOrEqual(safe.y + safe.h);
        }
      }

      const texts: string[] = [lab.title, lab.subtitle];
      for (const step of lab.steps) {
        texts.push(step.body, step.tryPrompt);
        if (step.microCheck) {
          texts.push(
            step.microCheck.question,
            step.microCheck.explanation,
            ...step.microCheck.options
          );
        }
      }
      for (const dd of lab.diveDeeper) {
        texts.push(dd.markdown);
        for (const ck of dd.citations ?? []) {
          expect(cites.has(ck), `Unexpected diveDeeper cite ${ck} in ${code}`).toBe(true);
          expect(Boolean(CITATIONS[ck]), `Missing CITATIONS[${ck}]`).toBe(true);
        }
        if (dd.formula) {
          const html = katex.renderToString(dd.formula, {
            displayMode: true,
            throwOnError: true,
            strict: "ignore"
          });
          expect(html).not.toContain("katex-error");
        }
      }

      for (const txt of texts) {
        for (const ck of extractCiteKeys(txt)) {
          expect(cites.has(ck), `Unexpected inline cite @${ck} in ${code}`).toBe(true);
          expect(Boolean(CITATIONS[ck]), `Missing CITATIONS[${ck}]`).toBe(true);
        }
        for (const blk of extractMathBlocks(txt)) {
          const html = katex.renderToString(blk.tex, {
            displayMode: blk.display,
            throwOnError: true,
            strict: "ignore"
          });
          expect(html).not.toContain("katex-error");
        }
      }
    }
  });
});
