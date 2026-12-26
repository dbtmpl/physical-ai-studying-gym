import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import type { LabDefinition } from "../../types/lab";
import { lab04PdeArchetypes } from "../../labs/foundations/lab04PdeArchetypes";
import { lab05SymplecticEquivariance } from "../../labs/foundations/lab05SymplecticEquivariance";
import { lab06SpectralBiasFourier } from "../../labs/foundations/lab06SpectralBiasFourier";
import {
  PDE_DX,
  computeDiscreteLaplacianResidualInf,
  evalStabilityAmplification,
  evaluateSo2Equivariance,
  evaluateTwoVaneNonUniqueness,
  shoelaceArea,
  solvePdeArchetype,
  solveSymplecticLab,
  trainCoordinateMlp
} from "../foundationsPdeMech";

const LAB04_CITES = new Set([
  "leveque2002",
  "ferziger2020",
  "chorin1968",
  "tancik2020fourier",
  "li2021fno"
]);

const LAB05_CITES = new Set([
  "hairer2006",
  "lynch2017",
  "pfaff2021",
  "barfoot2017"
]);

const LAB06_CITES = new Set([
  "tancik2020fourier",
  "li2021fno",
  "czarnecki2017",
  "geotransolver2025"
]);

describe("Lab 0.4 — PDE Archetypes, Green's Function & 2-Grid Multigrid", () => {
  it("solves 1D Poisson via Thomas tridiagonal to discrete residual < 1e-10", () => {
    const res = solvePdeArchetype({
      archetype: "elliptic",
      x0: 0.42,
      impulseAmp: 1.0,
      uLeft: -0.2,
      uRight: 0.4,
      mgIter: 8,
      nu: 0.012,
      cSpeed: 0.9,
      dt: 0.012,
      timeStepCount: 40
    });

    expect(res.x).toHaveLength(65);
    expect(res.exactResidualInf).toBeLessThan(1e-10);

    const checkRes = computeDiscreteLaplacianResidualInf(
      res.uExact.slice(1, -1),
      res.rhs,
      -0.2,
      0.4,
      PDE_DX
    );
    expect(checkRes).toBeLessThan(1e-10);
  });

  it("achieves faster low-k error decay and orders-of-magnitude lower residual with 2-grid Multigrid vs Jacobi", () => {
    const res = solvePdeArchetype({
      archetype: "elliptic",
      x0: 0.37,
      impulseAmp: 0.9,
      uLeft: 0.0,
      uRight: 0.0,
      mgIter: 6,
      nu: 0.012,
      cSpeed: 0.9,
      dt: 0.012,
      timeStepCount: 0
    });

    // Low-wavenumber modes k=1, k=2 stall under Jacobi but collapse under 2-grid V-cycle
    expect(res.errorSpectrumMg[0]).toBeLessThan(res.errorSpectrumJacobi[0] * 0.02);
    expect(res.errorSpectrumMg[1]).toBeLessThan(res.errorSpectrumJacobi[1] * 0.02);
    expect(res.mgResidualInf).toBeLessThan(res.jacobiResidualInf * 1e-3);
    expect(res.mgResidualHistory[10]).toBeLessThan(1e-6);
  });

  it("evolves Parabolic Heat (Crank-Nicolson) stably above FTCS r=0.5 and Hyperbolic Wave stably for CFL <= 1", () => {
    const heat = solvePdeArchetype({
      archetype: "parabolic",
      x0: 0.5,
      impulseAmp: 1.0,
      uLeft: 0,
      uRight: 0,
      mgIter: 6,
      nu: 0.03,
      cSpeed: 0.9,
      dt: 0.02, // r = 0.03 * 0.02 / (1/64)^2 = 2.4576 >> 0.5
      timeStepCount: 40
    });
    expect(heat.diffusionNumber).toBeGreaterThan(2.0);
    expect(heat.heatEnergy).toBeGreaterThan(0);
    expect(heat.energyHistory[heat.energyHistory.length - 1]).toBeLessThan(
      heat.energyHistory[0]
    );

    const wave = solvePdeArchetype({
      archetype: "hyperbolic",
      x0: 0.5,
      impulseAmp: 0.8,
      uLeft: 0,
      uRight: 0,
      mgIter: 6,
      nu: 0.01,
      cSpeed: 0.9,
      dt: 0.012, // CFL = 0.9 * 0.012 * 64 = 0.6912 <= 1
      timeStepCount: 60
    });
    expect(wave.cflNumber).toBeLessThan(1.0);
    const eFirst = wave.energyHistory[0];
    const eLast = wave.energyHistory[wave.energyHistory.length - 1];
    expect(Math.abs(eLast - eFirst) / eFirst).toBeLessThan(0.05);
  });
});

describe("Lab 0.5 — Symplectic Integrators, Stability & SO(2) Equivariance", () => {
  const springParams = {
    hamiltonian: "spring" as const,
    omega: 1.8,
    dt: 0.25,
    steps: 40,
    q0: 1.2,
    p0: 0.4,
    boxHalfQ: 0.25,
    boxHalfP: 0.25,
    lambdaRe: 0,
    lambdaIm: 2.0,
    rotThetaDeg: 55
  };

  it("preserves exact 4-corner shoelace area (< 1e-10) with Störmer-Verlet while FE grows and BE shrinks", () => {
    const verlet = solveSymplecticLab({ ...springParams, integrator: "verlet" });
    const fe = solveSymplecticLab({ ...springParams, integrator: "forward_euler" });
    const be = solveSymplecticLab({ ...springParams, integrator: "backward_euler" });

    expect(shoelaceArea(verlet.initialCorners)).toBeCloseTo(0.25, 10);
    expect(Math.abs(verlet.areaFinal - verlet.areaInitial)).toBeLessThan(1e-10);
    expect(fe.areaFinal).toBeGreaterThan(fe.areaInitial * 1.5);
    expect(be.areaFinal).toBeLessThan(be.areaInitial * 0.5);

    // Nonlinear pendulum also bounds Hamiltonian drift with Verlet vs FE blowup
    const pendVerlet = solveSymplecticLab({
      ...springParams,
      hamiltonian: "pendulum",
      integrator: "verlet"
    });
    const pendFe = solveSymplecticLab({
      ...springParams,
      hamiltonian: "pendulum",
      integrator: "forward_euler"
    });
    expect(pendVerlet.maxEnergyDrift).toBeLessThan(pendFe.maxEnergyDrift * 0.25);
  });

  it("computes complex stability amplification |R(z)| matching analytical bounds", () => {
    // Pure imaginary z = i * 1.0: FE unstable (>1), BE damped (<1), Verlet exact (=1)
    expect(evalStabilityAmplification(0, 1.0, "forward_euler")).toBeGreaterThan(1.0);
    expect(evalStabilityAmplification(0, 1.0, "backward_euler")).toBeLessThan(1.0);
    expect(evalStabilityAmplification(0, 1.0, "verlet")).toBeCloseTo(1.0, 10);
    expect(evalStabilityAmplification(0, 2.5, "verlet")).toBeGreaterThan(1.0);
    expect(evalStabilityAmplification(-2.0, 1.5, "backward_euler")).toBeLessThan(1.0);
  });

  it("enforces SO(2) equivariance error < 1e-12 for pairwise kernel vs non-zero error for raw MLP", () => {
    for (const deg of [37, -120, 163]) {
      const eq = evaluateSo2Equivariance(deg);
      expect(eq.eqErrorL2).toBeLessThan(1e-12);
      expect(eq.rawErrorL2).toBeGreaterThan(0.1);
    }
  });
});

describe("Lab 0.6 — Spectral Bias, Random Fourier Features & 2-Vane Non-Uniqueness", () => {
  it("achieves strictly lower high-k MSE and test MSE with Fourier Features vs Plain ReLU on shock target", () => {
    const relu = trainCoordinateMlp({
      arch: "relu",
      rffSigma: 5.5,
      cadJitter: 0,
      epochs: 240,
      lr: 0.03,
      seed: 2026
    });
    const rff = trainCoordinateMlp({
      arch: "rff",
      rffSigma: 5.5,
      cadJitter: 0,
      epochs: 240,
      lr: 0.03,
      seed: 2026
    });

    expect(rff.highKMse).toBeLessThan(relu.highKMse);
    expect(rff.testMse).toBeLessThan(relu.testMse);
    expect(rff.testMse).toBeLessThan(0.015);
  });

  it("exhibits E003 high-frequency ringing overfitting when sigma is excessive under CAD jitter", () => {
    const cleanMod = trainCoordinateMlp({
      arch: "rff",
      rffSigma: 5.0,
      cadJitter: 0.07,
      epochs: 260,
      lr: 0.03,
      seed: 2026
    });
    const highSigJitter = trainCoordinateMlp({
      arch: "rff",
      rffSigma: 16.0,
      cadJitter: 0.07,
      epochs: 260,
      lr: 0.03,
      seed: 2026
    });

    expect(highSigJitter.testMse).toBeGreaterThan(highSigJitter.trainMse);
    expect(highSigJitter.sobolevGradErr).toBeGreaterThan(cleanMod.sobolevGradErr * 1.5);
  });

  it("demonstrates 2-vane local (x, y, sdf) collapse resolved by global geometry/normal conditioning", () => {
    const localOnly = evaluateTwoVaneNonUniqueness(0.5, 0.14, false);
    const geoCond = evaluateTwoVaneNonUniqueness(0.5, 0.14, true);

    expect(localOnly.nonUniquenessGap).toBeGreaterThan(0.8);
    expect(localOnly.localMlpError).toBeGreaterThan(0.4);
    expect(geoCond.geoMlpError).toBeLessThan(0.05);
  });
});

describe("Labs 0.4, 0.5, 0.6 — Pedagogical, KaTeX & Citation Integrity", () => {
  const cases: { lab: LabDefinition<any>; cites: Set<string>; code: string; slug: string }[] = [
    { lab: lab04PdeArchetypes, cites: LAB04_CITES, code: "0.4", slug: "pde-archetypes-greens-solvers" },
    { lab: lab05SymplecticEquivariance, cites: LAB05_CITES, code: "0.5", slug: "lagrangian-symplectic-equivariance" },
    { lab: lab06SpectralBiasFourier, cites: LAB06_CITES, code: "0.6", slug: "spectral-bias-fourier-features" }
  ];

  it("satisfies strict KaTeX, allowed citations, HUD metrics, presets, steps, and drag hooks", () => {
    for (const { lab, cites, code, slug } of cases) {
      expect(lab.code).toBe(code);
      expect(lab.slug).toBe(slug);
      expect(lab.pillarId).toBe("foundations");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(typeof lab.getHandles).toBe("function");
      expect(typeof lab.onDrag).toBe("function");

      for (const k of lab.landmarkPapers) {
        expect(cites.has(k), `Unexpected landmarkPaper ${k} in ${code}`).toBe(true);
      }

      const sim = lab.initSim({ ...lab.defaultParams });
      const hud = lab.getHud(sim, { ...lab.defaultParams }, 0, 0);
      expect(hud.length).toBeGreaterThanOrEqual(3);
      expect(hud.length).toBeLessThanOrEqual(6);
      for (const m of hud) {
        expect(m.label.trim().length).toBeGreaterThan(0);
        expect(m.value.trim().length).toBeGreaterThan(0);
      }

      const texts: string[] = [lab.title, lab.subtitle];
      for (const step of lab.steps) {
        texts.push(step.body, step.tryPrompt);
        if (step.microCheck) {
          texts.push(step.microCheck.question, step.microCheck.explanation, ...step.microCheck.options);
        }
      }
      for (const dd of lab.diveDeeper) {
        texts.push(dd.markdown);
        for (const ck of dd.citations ?? []) {
          expect(Boolean(CITATIONS[ck]), `Unexpected diveDeeper cite ${ck} in ${code}`).toBe(true);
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
          expect(Boolean(CITATIONS[ck]), `Unexpected inline cite @${ck} in ${code}`).toBe(true);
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
