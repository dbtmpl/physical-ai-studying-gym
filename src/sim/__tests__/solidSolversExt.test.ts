import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab34MohrLocking } from "../../labs/pillar3/lab34MohrLocking";
import { lab35ShellBucklingHinges } from "../../labs/pillar3/lab35ShellBucklingHinges";
import { lab36IntegratorsContactSolvers } from "../../labs/pillar3/lab36IntegratorsContactSolvers";
import type { LabDefinition } from "../../types/lab";
import {
  computeMohrCircle,
  computeShellBuckling,
  computeWierzbickiCrush,
  runFourBarLinkage,
  runWaveChainIntegrators,
  solveCantileverQ4,
  solveContactTower
} from "../solidSolversExt";

describe("Lab 3.4: Mohr's Circle Invariants & Q4 FEM Volumetric/Shear Locking", () => {
  it("preserves trace invariant sigma1 + sigma2 = sigma_xx + sigma_yy and keeps von Mises invariant under hydrostatic pressure p", () => {
    const base = computeMohrCircle({
      sigmaXx: 85,
      sigmaYy: -25,
      tauXy: 42,
      thetaDeg: 33,
      hydrostaticP: 0
    });

    expect(base.sigma1 + base.sigma2).toBeCloseTo(85 + -25, 10);
    expect(Math.hypot(base.sigmaN - base.center, base.tauN)).toBeCloseTo(base.radius, 10);

    const deepOcean = computeMohrCircle({
      sigmaXx: 85,
      sigmaYy: -25,
      tauXy: 42,
      thetaDeg: 33,
      hydrostaticP: 120
    });

    expect(deepOcean.center).toBeCloseTo(base.center - 120, 10);
    expect(deepOcean.radius).toBeCloseTo(base.radius, 10);
    expect(deepOcean.J2).toBeCloseTo(base.J2, 9);
    expect(deepOcean.vonMises).toBeCloseTo(base.vonMises, 9);
    expect(deepOcean.sigma1 + deepOcean.sigma2).toBeCloseTo(
      deepOcean.sigmaXxEff + deepOcean.sigmaYyEff,
      10
    );
  });

  it("demonstrates severe Q4 full 2x2 locking near nu=0.499 and L/t=40 while SRI/B-bar tracks Timoshenko", () => {
    const locked = solveCantileverQ4({
      length: 40,
      thickness: 1.0,
      youngModulus: 10000,
      nu: 0.499,
      tipLoad: 1.0
    });

    expect(locked.fullQ4.normalizedDeflection).toBeLessThan(0.05);
    expect(locked.sriQ4.normalizedDeflection).toBeGreaterThan(0.95);
    expect(locked.sriQ4.normalizedDeflection).toBeLessThan(1.12);
    expect(locked.lockingStiffnessRatio).toBeGreaterThan(40);

    // Pure shear locking at nu = 0.0, L/t = 40
    const shearLocked = solveCantileverQ4({
      length: 40,
      thickness: 1.0,
      youngModulus: 10000,
      nu: 0.0,
      tipLoad: 1.0
    });
    expect(shearLocked.fullQ4.normalizedDeflection).toBeLessThan(0.05);
    expect(shearLocked.sriQ4.normalizedDeflection).toBeGreaterThan(0.95);
    expect(shearLocked.lockingStiffnessRatio).toBeGreaterThan(30);
  });
});

describe("Lab 3.5: Thin-Shell Scaling, Euler-Southwell Buckling & Wierzbicki Crush-Can", () => {
  it("scales membrane rigidity C ~ t vs bending rigidity D ~ t^3 and matches Southwell w(P)", () => {
    const thick = computeShellBuckling({
      youngModulus: 210000,
      nu: 0.3,
      thicknessMm: 2.0,
      widthMm: 60,
      lengthMm: 320,
      imperfectionMm: 1.5,
      axialLoadKn: 0
    });
    const thin = computeShellBuckling({
      youngModulus: 210000,
      nu: 0.3,
      thicknessMm: 1.0,
      widthMm: 60,
      lengthMm: 320,
      imperfectionMm: 1.5,
      axialLoadKn: 0.75 * (thick.eulerPcrKn / 8)
    });

    expect(thick.membraneRigidityC / thin.membraneRigidityC).toBeCloseTo(2.0, 9);
    expect(thick.bendingRigidityD / thin.bendingRigidityD).toBeCloseTo(8.0, 9);

    const pCr = thin.eulerPcrKn;
    const pApp = 0.75 * pCr;
    expect(thin.southwellDeflectionMm).toBeCloseTo(1.5 / (pCr / pApp - 1), 9);
  });

  it("matches Wierzbicki-Abramowicz M_p, H, and P_m = 13.06 * sigma_0 * t^(5/3) * b^(1/3)", () => {
    const b = 60;
    const t = 1.5;
    const sigma0 = 300;
    const crush = computeWierzbickiCrush({
      widthMm: b,
      thicknessMm: t,
      flowStressMpa: sigma0,
      densityKgM3: 7850,
      lengthMm: 240,
      strokeMm: 120
    });

    const expectedMp = 0.25 * sigma0 * t * t;
    const expectedH = 0.99 * Math.pow(b, 2 / 3) * Math.pow(t, 1 / 3);
    const expectedPmN = 13.06 * sigma0 * Math.pow(t, 5 / 3) * Math.pow(b, 1 / 3);

    expect(crush.plasticMomentMp).toBeCloseTo(expectedMp, 9);
    expect(crush.foldHalfWavelengthH).toBeCloseTo(expectedH, 9);
    expect(crush.meanCrushForceN).toBeCloseTo(expectedPmN, 6);
    expect(crush.meanCrushForceKn).toBeCloseTo(expectedPmN / 1000, 9);
    expect(crush.seaKjPerKg).toBeGreaterThan(5);
    expect(crush.absorbedEnergyKj).toBeGreaterThan(0);
  });
});

describe("Lab 3.6: Wave Chain Integrators, 4-Bar Projection & Contact Tower Solvers", () => {
  it("conserves energy in Newmark-beta (< 1e-6), dissipates in Backward Euler, and blows up in Central Diff past 2/omega_max", () => {
    // 1. Safe CFL step (0.7 * dt_crit)
    const probe = runWaveChainIntegrators({
      numMasses: 10,
      mass: 1.0,
      stiffness: 400,
      dt: 0.01,
      steps: 100
    });
    const safeDt = 0.7 * probe.dtCritical;
    const safeRun = runWaveChainIntegrators({
      numMasses: 10,
      mass: 1.0,
      stiffness: 400,
      dt: safeDt,
      steps: 100
    });

    expect(safeRun.newmark.maxRelativeEnergyError).toBeLessThan(1e-6);
    expect(safeRun.backwardEuler.finalEnergy).toBeLessThan(
      safeRun.backwardEuler.initialEnergy * 0.9
    );
    expect(safeRun.centralDiff.diverged).toBe(false);

    // 2. Past CFL limit (1.15 * dt_crit): Central Difference blows up while Newmark stays exact!
    const unstableDt = 1.15 * probe.dtCritical;
    const unstableRun = runWaveChainIntegrators({
      numMasses: 10,
      mass: 1.0,
      stiffness: 400,
      dt: unstableDt,
      steps: 80
    });

    expect(unstableRun.centralDiff.diverged).toBe(true);
    expect(unstableRun.centralDiff.finalEnergy).toBeGreaterThan(
      unstableRun.centralDiff.initialEnergy * 100
    );
    expect(unstableRun.newmark.diverged).toBe(false);
    expect(unstableRun.newmark.maxRelativeEnergyError).toBeLessThan(1e-6);
  });

  it("keeps 4-bar linkage constraint drift near zero under P-ADMM while uncorrected velocity projection drifts", () => {
    const res = runFourBarLinkage({ dt: 0.024, steps: 60 });
    const lastUnc = res.uncorrected[res.uncorrected.length - 1];
    const lastPadmm = res.padmm[res.padmm.length - 1];

    expect(lastUnc.maxDrift).toBeGreaterThan(0.01);
    expect(lastPadmm.maxDrift).toBeLessThan(1e-6);
  });

  it("enforces strict non-penetration (d > 0) in IPC log-barrier contact tower", () => {
    const tower = solveContactTower({
      dt: 0.016,
      iterations: 6,
      topMassRatio: 8,
      stiffness: 8000,
      steps: 45,
      dHat: 0.016
    });

    expect(tower.ipc.minGap).toBeGreaterThan(0);
    expect(tower.ipc.strictlyNonPenetrating).toBe(true);
    expect(tower.ipc.maxPenetration).toBe(0);
    // Penalty penetrates under heavy top load
    expect(tower.penalty.minGap).toBeLessThan(0);
  });
});

describe("Labs 3.4, 3.5, 3.6 Pedagogical, Strict KaTeX & Citation Integrity", () => {
  const newLabs: LabDefinition<any>[] = [
    lab34MohrLocking,
    lab35ShellBucklingHinges,
    lab36IntegratorsContactSolvers
  ];

  it("validates strict KaTeX, citations, presets, handles, HUD metrics, and microChecks", () => {
    for (const lab of newLabs) {
      expect(lab.pillarId).toBe("pillar3");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps.length).toBe(4);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);

      const sim = lab.initSim({ ...lab.defaultParams });
      const hud = lab.getHud(sim, { ...lab.defaultParams }, 0, 0);
      expect(hud.length).toBeGreaterThanOrEqual(3);
      expect(hud.length).toBeLessThanOrEqual(6);

      const handles = lab.getHandles!(
        { x: 0, y: 0, w: 800, h: 520, cx: 400, cy: 260, fullW: 800, fullH: 520 },
        {
          sim,
          params: { ...lab.defaultParams },
          stepIndex: 0,
          time: 0,
          dt: 0,
          playing: false,
          hoveredHandle: null,
          activeHandle: null
        }
      );
      expect(handles.length).toBeGreaterThanOrEqual(2);
      expect(handles.length).toBeLessThanOrEqual(4);

      for (const key of lab.landmarkPapers) {
        expect(CITATIONS[key], `Missing landmarkPaper ${key}`).toBeDefined();
      }

      const texts: string[] = [lab.title, lab.subtitle];
      for (const st of lab.steps) {
        texts.push(st.body, st.tryPrompt);
        if (st.microCheck) {
          texts.push(st.microCheck.question, st.microCheck.explanation, ...st.microCheck.options);
        }
      }
      for (const dd of lab.diveDeeper) {
        texts.push(dd.markdown);
        for (const ck of dd.citations ?? []) {
          expect(CITATIONS[ck], `Missing dd citation ${ck}`).toBeDefined();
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
          expect(CITATIONS[ck], `Missing inline citation [@${ck}]`).toBeDefined();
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
