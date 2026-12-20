import { describe, expect, it } from "vitest";
import {
  buildDeformationGradient,
  computeBounceGradient,
  computeExplicitCfl,
  evaluateContinuum,
  evaluateCrashFrame,
  initExplicitWaveBar,
  mat2Det,
  mat2Identity,
  sampleBounceLandscape,
  simulateBounce,
  solveSignoriniCoulomb,
  stepExplicitWaveBar,
  type BounceParams,
  type CrashParams
} from "../contactCrash";

describe("Lab 3.1: Continuum Mechanics, von Mises Return Mapping & Signorini-Coulomb", () => {
  it("keeps Green-Lagrange ||E|| < 1e-10 under pure rotation while linear ||eps_lin|| > 0.1", () => {
    const F = buildDeformationGradient({
      stretchX: 0,
      stretchY: 0,
      shear: 0,
      angleRad: Math.PI / 4 // 45 deg pure rotation
    });

    const state = evaluateContinuum(F, 210, 0.3, 45);
    expect(state.normE).toBeLessThan(1e-10);
    expect(state.normEpsLin).toBeGreaterThan(0.1);
    expect(state.psi).toBeLessThan(1e-10);
    expect(state.vonMises).toBeLessThan(1e-9);
    expect(state.yielded).toBe(false);
  });

  it("enforces von Mises yield surface via radial return and preserves permanent plastic F_p", () => {
    const F = buildDeformationGradient({
      stretchX: 0.42,
      stretchY: -0.1,
      shear: 0.25,
      angleRad: 0.15
    });

    const sigmaY = 40;
    const yieldedState = evaluateContinuum(F, 210, 0.3, sigmaY);
    expect(yieldedState.yielded).toBe(true);
    expect(yieldedState.vonMises).toBeLessThanOrEqual(sigmaY + 1e-6);
    expect(yieldedState.plasticStrainEq).toBeGreaterThan(0.01);
    expect(Math.abs(mat2Det(yieldedState.Fp) - 1)).toBeLessThan(1e-6);

    // Unloading to F = I leaves residual stress & permanent plastic distortion in F_p
    const unloaded = evaluateContinuum(mat2Identity(), 210, 0.3, sigmaY, yieldedState.Fp);
    expect(unloaded.plasticStrainEq).toBeGreaterThan(0.01);
  });

  it("satisfies Signorini complementarity g * lambda_n === 0 across LIFT_OFF, STICK, and SLIP", () => {
    // 1. Lift-off when upward pull exceeds block weight
    const liftOff = solveSignoriniCoulomb({
      weightN: 100,
      appliedFx: 20,
      appliedFy: 140,
      mu: 0.45
    });
    expect(liftOff.regime).toBe("LIFT_OFF");
    expect(liftOff.gap).toBeGreaterThan(0);
    expect(liftOff.lambdaN).toBe(0);
    expect(liftOff.complementarity).toBe(0);

    // 2. Stick when |Fx| < mu * lambda_n
    const stick = solveSignoriniCoulomb({
      weightN: 100,
      appliedFx: 30,
      appliedFy: -20, // lambda_n = 120, mu*lambda_n = 54
      mu: 0.45
    });
    expect(stick.regime).toBe("STICK");
    expect(stick.gap).toBe(0);
    expect(stick.lambdaN).toBe(120);
    expect(Math.abs(stick.lambdaT)).toBeLessThan(0.45 * stick.lambdaN);
    expect(stick.complementarity).toBe(0);

    // 3. Slip when |Fx| > mu * lambda_n
    const slip = solveSignoriniCoulomb({
      weightN: 100,
      appliedFx: 90,
      appliedFy: -20, // max friction = 54
      mu: 0.45
    });
    expect(slip.regime).toBe("SLIP");
    expect(slip.gap).toBe(0);
    expect(slip.lambdaN).toBe(120);
    expect(Math.abs(slip.lambdaT)).toBeCloseTo(0.45 * slip.lambdaN, 6);
    expect(slip.complementarity).toBe(0);
  });

  it("computes continuous signed logarithmic axial strain ln(lambda_1) and axial stress across zero-crossing", () => {
    const eps = 1e-4;
    const fNeg = buildDeformationGradient({ stretchX: -eps, stretchY: 0, shear: 0.12, angleRad: 0.3 });
    const fZero = buildDeformationGradient({ stretchX: 0, stretchY: 0, shear: 0.12, angleRad: 0.3 });
    const fPos = buildDeformationGradient({ stretchX: eps, stretchY: 0, shear: 0.12, angleRad: 0.3 });

    const sNeg = evaluateContinuum(fNeg, 210, 0.3, 45);
    const sZero = evaluateContinuum(fZero, 210, 0.3, 45);
    const sPos = evaluateContinuum(fPos, 210, 0.3, 45);

    expect(sNeg.logAxialStrain).toBeCloseTo(Math.log(1 - eps), 10);
    expect(sZero.logAxialStrain).toBeCloseTo(0, 10);
    expect(sPos.logAxialStrain).toBeCloseTo(Math.log(1 + eps), 10);

    // No sign-flip jump discontinuity across zero stretch
    expect(Math.abs(sPos.logAxialStrain - sNeg.logAxialStrain)).toBeLessThan(3e-4);
    expect(Math.abs(sPos.axialStress - sNeg.axialStress)).toBeLessThan(0.2);
  });

  it("computes acoustic wave speed, explicit CFL stability <= 1.0x, and genuine divergence > 1.0x", () => {
    const cfl = computeExplicitCfl(210000, 7850, 0.005, 2e-6);
    expect(cfl.cWave).toBeCloseTo(Math.sqrt(210e9 / 7850), 1);
    expect(cfl.dtCfl).toBeCloseTo(0.005 / cfl.cWave, 9);
    expect(cfl.stable).toBe(false);

    const bar0 = initExplicitWaveBar(210000, 7850, 0.005, 2e-5);
    expect(bar0.dtCfl).toBeCloseTo(2 / bar0.omegaMax, 12);

    const stableBar = stepExplicitWaveBar(bar0, 0.9, 250, 210000, 7850, 0.005, 100);
    expect(Number.isFinite(stableBar.amplitudeM)).toBe(true);
    expect(stableBar.overflowed).toBe(false);
    expect(stableBar.amplitudeM).toBeLessThan(2e-4);

    const unstableBar = stepExplicitWaveBar(bar0, 1.25, 30, 210000, 7850, 0.005, 100);
    expect(unstableBar.amplitudeM).toBeGreaterThan(bar0.amplitudeM * 1000);
  });
});

describe("Lab 3.2: Discontinuous Contact Gradient Wall", () => {
  const baseBounce: BounceParams = {
    thetaDeg: 34,
    v0: 8.6,
    ledgeX: 2.6,
    ledgeY: 1.25,
    ledgeW: 1.0,
    targetX: 5.5,
    kPen: 140,
    smoothSigmaDeg: 2.5
  };

  it("exhibits a sharp jump discontinuity in J(theta) across the grazing ledge corner", () => {
    const landscape = sampleBounceLandscape(baseBounce, 120, false);
    expect(landscape.length).toBe(120);

    let maxStepJump = 0;
    let jumpTheta = 36;
    for (let i = 1; i < landscape.length; i++) {
      const dJ = Math.abs(landscape[i].loss - landscape[i - 1].loss);
      if (dJ > maxStepJump) {
        maxStepJump = dJ;
        jumpTheta = 0.5 * (landscape[i].thetaDeg + landscape[i - 1].thetaDeg);
      }
    }

    // Verify large jump discontinuity across a tiny angle interval around the cliff
    expect(maxStepJump).toBeGreaterThan(2.0);

    const below = simulateBounce({ ...baseBounce, thetaDeg: jumpTheta - 0.6 }, false, false);
    const above = simulateBounce({ ...baseBounce, thetaDeg: jumpTheta + 0.6 }, false, false);
    expect(Math.abs(above.xLand - below.xLand)).toBeGreaterThan(1.0);

    // Smoothed estimator returns finite, bounded gradient even right at the discontinuity cliff
    const smoothAtCliff = computeBounceGradient({ ...baseBounce, thetaDeg: jumpTheta }, "smooth");
    expect(Number.isFinite(smoothAtCliff.grad)).toBe(true);
    expect(Math.abs(smoothAtCliff.grad)).toBeLessThan(30);

    const implicitAtCliff = computeBounceGradient({ ...baseBounce, thetaDeg: jumpTheta }, "implicit");
    expect(Number.isFinite(implicitAtCliff.grad)).toBe(true);
    expect(Math.abs(implicitAtCliff.grad)).toBeLessThan(30);
  });

  it("matches KKT implicit differentiation and pathwise Hard AD against finite differences in all active contact modes", () => {
    const modesToCheck: BounceParams[] = [
      { ...baseBounce, thetaDeg: 21.0 }, // wall reflection
      { ...baseBounce, thetaDeg: 32.0, v0: 7.2, ledgeX: 4.0, ledgeY: 1.0, ledgeW: 1.5 }, // ledge-top bounce
      { ...baseBounce, thetaDeg: 48.0 } // clear-floor
    ];

    const h = 1e-4;
    for (const p of modesToCheck) {
      const fP = simulateBounce({ ...p, thetaDeg: p.thetaDeg + h }, false, false).loss;
      const fM = simulateBounce({ ...p, thetaDeg: p.thetaDeg - h }, false, false).loss;
      const fd = (fP - fM) / (2 * h);

      const hard = computeBounceGradient(p, "hard");
      const implicit = computeBounceGradient(p, "implicit");

      expect(hard.grad).toBeCloseTo(fd, 3);
      expect(implicit.grad).toBeCloseTo(fd, 3);
    }
  });
});

describe("Lab 3.3: DeFormer, Crashtral & Coupled Double-Beam Weld Severance", () => {
  const baseCrash: CrashParams = {
    v0Kmh: 56,
    offsetX: 0.08,
    impactDepth: 1.0,
    sigmaY_MPa: 340,
    weldThreshold: 0.62,
    timeMs: 32
  };

  it("preserves total work-energy within < 1% and zero crossings for DeFormer while Crashtral drifts slightly and GNN diverges", () => {
    for (const tMs of [0, 10, 20, 30, 40]) {
      const deformer = evaluateCrashFrame({ ...baseCrash, timeMs: tMs }, "deformer");
      expect(deformer.energy.relError).toBeLessThan(0.01);
      expect(deformer.crossingCount).toBe(0);
    }

    const crashtralEnd = evaluateCrashFrame({ ...baseCrash, timeMs: 40 }, "crashtral");
    // Crashtral predicts direct snapshots without explicit timestepping conservation (arXiv:2612.04257)
    expect(crashtralEnd.energy.relError).toBeGreaterThan(0.01);
    expect(crashtralEnd.energy.relError).toBeLessThan(0.08);
    // Misses oblique weld-rupture generalization on off-center pole impact
    expect(crashtralEnd.welds.filter((w) => w.ruptured).length).toBe(0);

    const gnnEnd = evaluateCrashFrame({ ...baseCrash, timeMs: 40 }, "gnn");
    expect(gnnEnd.energy.relError).toBeGreaterThan(0.08);
    expect(gnnEnd.crossingCount).toBeGreaterThan(0);

    const deformerEnd = evaluateCrashFrame({ ...baseCrash, timeMs: 40 }, "deformer");
    expect(deformerEnd.maxCrossing_mm).toBeLessThan(gnnEnd.maxCrossing_mm * 0.25);
  });

  it("mechanically severs force transfer between outer and inner shells when a spot-weld ruptures", () => {
    const severed = evaluateCrashFrame({ ...baseCrash, weldThreshold: 0.2, timeMs: 12 }, "deformer");
    const intact = evaluateCrashFrame({ ...baseCrash, weldThreshold: 1.0, timeMs: 12 }, "deformer");
    expect(severed.welds.some((w) => w.ruptured)).toBe(true);
    // With spot-welds severed (F_weld = 0), outer shell cannot pull/push inner shell down as far
    expect(Math.abs(severed.innerY[12] - intact.innerY[12])).toBeGreaterThan(0.01);
  });
});
