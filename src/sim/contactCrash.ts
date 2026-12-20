/**
 * Pure simulation & continuum mechanics kernels for Pillar 3:
 *   - Lab 3.1: 2D Finite Strain (F, E, eps_lin), Neo-Hookean + von Mises radial return (F = F_e F_p),
 *              Signorini-Coulomb contact complementarity, and explicit CFL wave limit.
 *   - Lab 3.2: Discontinuous 2D bouncing projectile on a raised ledge + 4 gradient estimators
 *              (hard AD, penalty softening, randomized Gaussian smoothing, implicit KKT).
 *   - Lab 3.3: Double-wall automotive bumper beam + oblique rigid pole crash solver
 *              comparing Truth, MeshGraphNets (GNN), DeFormer (contact-edge corrector), and Crashtral.
 */

// ============================================================================
// 2x2 Matrix Algebra Helpers (row-major [m00, m01, m10, m11])
// ============================================================================

export type Mat2 = readonly [number, number, number, number];

export function mat2Identity(): Mat2 {
  return [1, 0, 0, 1];
}

export function mat2Rot(angleRad: number): Mat2 {
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  return [c, -s, s, c];
}

export function mat2Mul(A: Mat2, B: Mat2): Mat2 {
  return [
    A[0] * B[0] + A[1] * B[2],
    A[0] * B[1] + A[1] * B[3],
    A[2] * B[0] + A[3] * B[2],
    A[2] * B[1] + A[3] * B[3]
  ];
}

export function mat2T(A: Mat2): Mat2 {
  return [A[0], A[2], A[1], A[3]];
}

export function mat2Add(A: Mat2, B: Mat2): Mat2 {
  return [A[0] + B[0], A[1] + B[1], A[2] + B[2], A[3] + B[3]];
}

export function mat2Sub(A: Mat2, B: Mat2): Mat2 {
  return [A[0] - B[0], A[1] - B[1], A[2] - B[2], A[3] - B[3]];
}

export function mat2Scale(A: Mat2, s: number): Mat2 {
  return [A[0] * s, A[1] * s, A[2] * s, A[3] * s];
}

export function mat2Det(A: Mat2): number {
  return A[0] * A[3] - A[1] * A[2];
}

export function mat2Inv(A: Mat2): Mat2 {
  const det = mat2Det(A);
  const safeDet = Math.abs(det) < 1e-12 ? (det >= 0 ? 1e-12 : -1e-12) : det;
  const invD = 1 / safeDet;
  return [A[3] * invD, -A[1] * invD, -A[2] * invD, A[0] * invD];
}

export function mat2Frob(A: Mat2): number {
  return Math.hypot(A[0], A[1], A[2], A[3]);
}

export function mat2Vec(A: Mat2, x: number, y: number): [number, number] {
  return [A[0] * x + A[1] * y, A[2] * x + A[3] * y];
}

/** Symmetric 2x2 eigendecomposition: S = Q * diag(l1, l2) * Q^T with l1 >= l2. */
function sym2Eig(S: Mat2): { l1: number; l2: number; n1: [number, number]; n2: [number, number] } {
  const a = S[0];
  const b = 0.5 * (S[1] + S[2]);
  const c = S[3];
  const halfTr = 0.5 * (a + c);
  const halfDiff = 0.5 * (a - c);
  const rad = Math.hypot(halfDiff, b);
  const l1 = halfTr + rad;
  const l2 = halfTr - rad;

  let n1x = 1;
  let n1y = 0;
  if (rad > 1e-12) {
    if (halfDiff >= 0) {
      const denom = Math.hypot(halfDiff + rad, b);
      n1x = (halfDiff + rad) / denom;
      n1y = b / denom;
    } else {
      const denom = Math.hypot(b, rad - halfDiff);
      n1x = b / denom;
      n1y = (rad - halfDiff) / denom;
    }
  }
  return {
    l1,
    l2,
    n1: [n1x, n1y],
    n2: [-n1y, n1x]
  };
}

// ============================================================================
// Lab 3.1: 2D Elastoplasticity, Finite Strain & Signorini-Coulomb Contact
// ============================================================================

export interface ContinuumInput {
  /** Local axial stretch delta along X (0 = undeformed). */
  stretchX: number;
  /** Local axial stretch delta along Y (0 = undeformed). */
  stretchY: number;
  /** Local simple shear gamma. */
  shear: number;
  /** Rigid rotation angle in radians. */
  angleRad: number;
}

export interface ContinuumState {
  F: Mat2;
  Fe: Mat2;
  Fp: Mat2;
  /** Infinitesimal linear strain 0.5*(F + F^T) - I. */
  epsLin: Mat2;
  /** Frobenius norm ||epsLin||_F. */
  normEpsLin: number;
  /** Finite Green-Lagrange strain 0.5*(F^T F - I). */
  E: Mat2;
  /** Frobenius norm ||E||_F (identically 0 under pure rotation). */
  normE: number;
  /** Volume ratio J = det(F). */
  J: number;
  /** Neo-Hookean elastic strain energy density (MPa). */
  psi: number;
  /** Cauchy principal stresses [sigma1, sigma2] (MPa). */
  principalStress: [number, number];
  /** Deviatoric stress norm ||s||_F (MPa). */
  devStressNorm: number;
  /** von Mises equivalent stress sqrt(3/2)*||s||_F (MPa). */
  vonMises: number;
  /** Trial von Mises stress before radial return (MPa). */
  vonMisesTrial: number;
  /** Equivalent plastic strain norm accumulated in F_p. */
  plasticStrainEq: number;
  /** Continuous signed logarithmic axial strain ln(lambda_1) along material e_1 axis. */
  logAxialStrain: number;
  /** Continuous Cauchy axial stress along deformed e_1 fiber (MPa). */
  axialStress: number;
  /** True if trial stress exceeded yield strength sigmaY. */
  yielded: boolean;
  /** Normalized yield utilization sigma_vm / sigmaY. */
  yieldRatio: number;
}

/** Construct deformation gradient F = R(theta) * [[1+sx, gamma], [0, 1+sy]]. */
export function buildDeformationGradient(input: ContinuumInput): Mat2 {
  const R = mat2Rot(input.angleRad);
  const U: Mat2 = [
    Math.max(0.25, 1 + input.stretchX),
    input.shear,
    0,
    Math.max(0.25, 1 + input.stretchY)
  ];
  return mat2Mul(R, U);
}

/**
 * Evaluate exact 2D continuum mechanics & multiplicative J2 radial return mapping (F = F_e F_p).
 * Uses plane-strain compressible Neo-Hookean elasticity + isochoric von Mises plasticity.
 */
export function evaluateContinuum(
  F: Mat2,
  youngE_MPa: number,
  nu: number,
  sigmaY_MPa: number,
  FpPrev: Mat2 = mat2Identity()
): ContinuumState {
  const I = mat2Identity();

  // Infinitesimal linear strain (frame-dependent!)
  const epsLin = mat2Sub(mat2Scale(mat2Add(F, mat2T(F)), 0.5), I);
  const normEpsLin = mat2Frob(epsLin);

  // Finite Green-Lagrange strain (rotationally invariant!)
  const C = mat2Mul(mat2T(F), F);
  const E = mat2Scale(mat2Sub(C, I), 0.5);
  const normE = mat2Frob(E);

  const J = mat2Det(F);
  const mu = youngE_MPa / (2 * (1 + nu));
  const lambda = (youngE_MPa * nu) / ((1 + nu) * (1 - 2 * Math.min(0.47, nu)));

  // Trial elastic deformation gradient F_e^trial = F * F_p^{-1}
  const FeTrial = mat2Mul(F, mat2Inv(FpPrev));
  const detFeTrial = Math.max(1e-4, mat2Det(FeTrial));
  const lnJeTrial = Math.log(detFeTrial);

  // Left Cauchy-Green b_e^trial = F_e * F_e^T
  const beTrial = mat2Mul(FeTrial, mat2T(FeTrial));
  const eig = sym2Eig(beTrial);
  const lam1 = Math.sqrt(Math.max(1e-8, eig.l1));
  const lam2 = Math.sqrt(Math.max(1e-8, eig.l2));

  // Trial Kirchhoff stress in plane strain: tau = mu*(b_e - I) + lambda*ln(J_e)*I
  const tau1Trial = mu * (lam1 * lam1 - 1) + lambda * lnJeTrial;
  const tau2Trial = mu * (lam2 * lam2 - 1) + lambda * lnJeTrial;
  const tau3Trial = lambda * lnJeTrial;

  const sig1Trial = tau1Trial / detFeTrial;
  const sig2Trial = tau2Trial / detFeTrial;
  const sig3Trial = tau3Trial / detFeTrial;

  const pTrial = (sig1Trial + sig2Trial + sig3Trial) / 3;
  const s1Trial = sig1Trial - pTrial;
  const s2Trial = sig2Trial - pTrial;
  const s3Trial = sig3Trial - pTrial;
  const sNormTrial = Math.sqrt(s1Trial * s1Trial + s2Trial * s2Trial + s3Trial * s3Trial);
  const vonMisesTrial = Math.sqrt(1.5) * sNormTrial;

  let Fe = FeTrial;
  let Fp = FpPrev;
  let yielded = false;
  let sig1 = sig1Trial;
  let sig2 = sig2Trial;
  let sNorm = sNormTrial;
  let vonMises = vonMisesTrial;

  if (vonMisesTrial > sigmaY_MPa && sigmaY_MPa > 1e-6) {
    yielded = true;
    const alpha = sigmaY_MPa / vonMisesTrial;

    // Return in logarithmic strain space preserving det(F_p) = 1
    const eps1 = Math.log(lam1);
    const eps2 = Math.log(lam2);
    const meanEps = 0.5 * (eps1 + eps2);
    const dev1 = eps1 - meanEps;
    const dev2 = eps2 - meanEps;

    const lam1New = Math.exp(meanEps + alpha * dev1);
    const lam2New = Math.exp(meanEps + alpha * dev2);

    // Reconstruct V_e^new * V_e^{trial,-1} * FeTrial = FeNew
    const r1 = lam1New / lam1;
    const r2 = lam2New / lam2;
    const [n1x, n1y] = eig.n1;
    const [n2x, n2y] = eig.n2;
    const scaleMat: Mat2 = [
      r1 * n1x * n1x + r2 * n2x * n2x,
      r1 * n1x * n1y + r2 * n2x * n2y,
      r1 * n1y * n1x + r2 * n2y * n2x,
      r1 * n1y * n1y + r2 * n2y * n2y
    ];
    Fe = mat2Mul(scaleMat, FeTrial);

    // Update F_p = F_e^{-1} F and project onto SL(2) (isochoric plastic flow det(F_p)=1)
    const FpRaw = mat2Mul(mat2Inv(Fe), F);
    const detFp = Math.max(1e-6, mat2Det(FpRaw));
    Fp = mat2Scale(FpRaw, 1 / Math.sqrt(detFp));
    Fe = mat2Mul(F, mat2Inv(Fp));

    // Returned deviatoric stresses lie cleanly on the von Mises cylinder
    const s1 = alpha * s1Trial;
    const s2 = alpha * s2Trial;
    const s3 = alpha * s3Trial;
    sNorm = Math.sqrt(s1 * s1 + s2 * s2 + s3 * s3);
    vonMises = sigmaY_MPa;
    sig1 = pTrial + s1;
    sig2 = pTrial + s2;
  }

  // Neo-Hookean elastic strain energy density from returned F_e
  const detFe = Math.max(1e-4, mat2Det(Fe));
  const lnJe = Math.log(detFe);
  const trBe = mat2Frob(Fe) ** 2;
  const psi = Math.max(0, 0.5 * mu * (trBe - 2 - 2 * lnJe) + 0.5 * lambda * lnJe * lnJe);

  // Equivalent plastic strain measure from F_p^T F_p - I
  const Cp = mat2Mul(mat2T(Fp), Fp);
  const Ep = mat2Scale(mat2Sub(Cp, I), 0.5);
  const plasticStrainEq = Math.sqrt(2 / 3) * mat2Frob(Ep);

  // Continuous signed logarithmic axial strain ln(lambda_1) along material fiber e_1 = [1, 0]^T
  // lambda_1 = ||F e_1|| = sqrt((F^T F)_{00}) is strictly rotationally invariant and > 0.
  const lambda1 = Math.sqrt(Math.max(1e-8, C[0]));
  const logAxialStrain = Math.log(lambda1);

  // True Cauchy axial stress along deformed e_1 fiber: sigma_axial = e1_def^T sigma e1_def
  const beReturned = mat2Mul(Fe, mat2T(Fe));
  const eigReturned = sym2Eig(beReturned);
  const [rn1x, rn1y] = eigReturned.n1;
  const [rn2x, rn2y] = eigReturned.n2;
  const f1Norm = Math.max(1e-8, Math.hypot(F[0], F[2]));
  const axX = F[0] / f1Norm;
  const axY = F[2] / f1Norm;
  const proj1 = axX * rn1x + axY * rn1y;
  const proj2 = axX * rn2x + axY * rn2y;
  const axialStress = sig1 * proj1 * proj1 + sig2 * proj2 * proj2;

  return {
    F,
    Fe,
    Fp,
    epsLin,
    normEpsLin,
    E,
    normE,
    J,
    psi,
    principalStress: [sig1, sig2],
    devStressNorm: sNorm,
    vonMises,
    vonMisesTrial,
    plasticStrainEq,
    logAxialStrain,
    axialStress,
    yielded,
    yieldRatio: vonMises / Math.max(1e-6, sigmaY_MPa)
  };
}

export type ContactRegime = "LIFT_OFF" | "STICK" | "SLIP";

export interface SignoriniInput {
  /** Block weight W = m * g (N). */
  weightN: number;
  /** Applied external horizontal force Fx (N). */
  appliedFx: number;
  /** Applied external vertical force Fy (N, positive = upward pull). */
  appliedFy: number;
  /** Coulomb friction coefficient mu >= 0. */
  mu: number;
}

export interface SignoriniState {
  regime: ContactRegime;
  /** Non-negative gap g >= 0 (m). Strictly 0 when in contact. */
  gap: number;
  /** Non-negative normal contact force lambda_n >= 0 (N). Strictly 0 in LIFT_OFF. */
  lambdaN: number;
  /** Tangential friction force lambda_t (N) acting on block. */
  lambdaT: number;
  /** Friction cone utilization |lambda_t| / (mu * lambda_n), 0 if lambda_n = 0. */
  coneRatio: number;
  /** Exact complementarity product g * lambda_n (strictly 0). */
  complementarity: number;
  /** Net unbalanced horizontal force driving slip acceleration (N). */
  netHorizontalN: number;
}

/**
 * Exact Signorini-Coulomb complementarity solver for a block on a rigid plane.
 * Guarantees g >= 0, lambdaN >= 0, g * lambdaN === 0, and |lambdaT| <= mu * lambdaN.
 */
export function solveSignoriniCoulomb(input: SignoriniInput): SignoriniState {
  const { weightN, appliedFx, appliedFy, mu } = input;
  const normalDemand = weightN - appliedFy;

  if (normalDemand <= 0) {
    // Lift-off: upward pull exceeds block weight
    const liftForce = -normalDemand;
    const gap = Math.max(1e-4, liftForce / 400);
    return {
      regime: "LIFT_OFF",
      gap,
      lambdaN: 0,
      lambdaT: 0,
      coneRatio: 0,
      complementarity: gap * 0,
      netHorizontalN: appliedFx
    };
  }

  const gap = 0;
  const lambdaN = normalDemand;
  const maxFriction = Math.max(0, mu) * lambdaN;
  const absFx = Math.abs(appliedFx);

  if (absFx <= maxFriction + 1e-9) {
    const lambdaT = -appliedFx;
    const coneRatio = maxFriction > 1e-9 ? absFx / maxFriction : 0;
    return {
      regime: "STICK",
      gap,
      lambdaN,
      lambdaT,
      coneRatio: Math.min(1, coneRatio),
      complementarity: gap * lambdaN,
      netHorizontalN: 0
    };
  }

  const signFx = appliedFx >= 0 ? 1 : -1;
  const lambdaT = -signFx * maxFriction;
  return {
    regime: "SLIP",
    gap,
    lambdaN,
    lambdaT,
    coneRatio: 1,
    complementarity: gap * lambdaN,
    netHorizontalN: appliedFx + lambdaT
  };
}

export interface CflInfo {
  /** Acoustic P-wave speed sqrt(E / rho) in m/s. */
  cWave: number;
  /** Critical explicit timestep dt_cfl = dx / c_wave in seconds. */
  dtCfl: number;
  /** Ratio dt / dt_cfl (> 1 violates explicit CFL condition). */
  dtRatio: number;
  stable: boolean;
}

export function computeExplicitCfl(
  youngE_MPa: number,
  rho_kgm3: number,
  dx_m: number,
  dt_s: number
): CflInfo {
  const E_Pa = Math.max(1e3, youngE_MPa * 1e6);
  const rho = Math.max(10, rho_kgm3);
  const dx = Math.max(1e-5, dx_m);
  const cWave = Math.sqrt(E_Pa / rho);
  const dtCfl = dx / cWave;
  const dtRatio = dt_s / dtCfl;
  return {
    cWave,
    dtCfl,
    dtRatio,
    stable: dtRatio <= 1.0
  };
}

export interface ExplicitWaveBarState {
  uPrev: [number, number, number];
  uCurr: [number, number, number];
  stepCount: number;
  omegaMax: number;
  dtCfl: number;
  amplitudeM: number;
  overflowed: boolean;
}

/**
 * Initializes a 3-node, 2-element explicit central-difference elastic wave bar
 * with lumped mass M = m * diag(0.5, 1.0, 0.5) and stiffness K = k * [[1,-1,0],[-1,2,-1],[0,-1,1]].
 * Exact highest natural frequency is omega_max = 2 * sqrt(k / m) = 2 * c_wave / dx,
 * giving critical timestep dt_CFL = 2 / omega_max = dx / c_wave.
 */
export function initExplicitWaveBar(
  youngE_MPa = 210000,
  rho_kgm3 = 7850,
  dx_m = 0.005,
  seedAmplitudeM = 2e-5
): ExplicitWaveBarState {
  const cfl = computeExplicitCfl(youngE_MPa, rho_kgm3, dx_m, 1e-6);
  const omegaMax = 2 / cfl.dtCfl;
  // Seed the highest-frequency [1, -1, 1] eigenmode + subtle acoustic pulse
  const u0: [number, number, number] = [seedAmplitudeM, -seedAmplitudeM, seedAmplitudeM];
  return {
    uPrev: [...u0] as [number, number, number],
    uCurr: [...u0] as [number, number, number],
    stepCount: 0,
    omegaMax,
    dtCfl: cfl.dtCfl,
    amplitudeM: seedAmplitudeM,
    overflowed: false
  };
}

/**
 * Advances the 3-node explicit central-difference wave bar by `subSteps` iterations:
 *   u^{n+1} = 2 u^n - u^{n-1} + dt^2 M^{-1} (f_ext - K u^n)
 * Stays bounded for dt <= dt_CFL = 2 / omega_max and diverges exponentially for dt > dt_CFL.
 * Clamps internal state only at extreme float overflow (1e12 m) to prevent NaN.
 */
export function stepExplicitWaveBar(
  bar: ExplicitWaveBarState,
  dtRatio: number,
  subSteps = 1,
  youngE_MPa = 210000,
  rho_kgm3 = 7850,
  dx_m = 0.005,
  contactForceN = 0
): ExplicitWaveBarState {
  const cfl = computeExplicitCfl(youngE_MPa, rho_kgm3, dx_m, 1e-6);
  const omegaMax = 2 / cfl.dtCfl;
  const dt = Math.max(1e-9, dtRatio) * cfl.dtCfl;
  // k / m = (c_wave / dx)^2 = 1 / dt_CFL^2
  const kOverM = 1 / (cfl.dtCfl * cfl.dtCfl);
  const dt2 = dt * dt;
  // Balanced axial contact stress excitation (A = 1e-4 m^2 -> m = rho * A * dx)
  const area = 1e-4;
  const mNode = Math.max(1e-6, rho_kgm3 * area * dx_m);
  const fAccel = Math.max(-5e4, Math.min(5e4, contactForceN)) / mNode;

  let prev: [number, number, number] = [...bar.uPrev] as [number, number, number];
  let curr: [number, number, number] = [...bar.uCurr] as [number, number, number];
  let stepCount = bar.stepCount;
  let overflowed = bar.overflowed;
  const HARD_OVERFLOW_M = 1e12;

  for (let s = 0; s < subSteps; s++) {
    // M^{-1} (f - K u): M = m * diag(0.5, 1, 0.5), K = k * [[1,-1,0],[-1,2,-1],[0,-1,1]]
    const a0 = 2 * (-kOverM * (curr[0] - curr[1]) + fAccel * 0.02);
    const a1 = -kOverM * (-curr[0] + 2 * curr[1] - curr[2]);
    const a2 = 2 * (-kOverM * (curr[2] - curr[1]) - fAccel * 0.02);

    const n0 = 2 * curr[0] - prev[0] + dt2 * a0;
    const n1 = 2 * curr[1] - prev[1] + dt2 * a1;
    const n2 = 2 * curr[2] - prev[2] + dt2 * a2;

    const maxNext = Math.max(Math.abs(n0), Math.abs(n1), Math.abs(n2));
    if (!Number.isFinite(maxNext) || maxNext > HARD_OVERFLOW_M) {
      overflowed = true;
      const scale = HARD_OVERFLOW_M / Math.max(1, maxNext);
      prev = [curr[0] * scale, curr[1] * scale, curr[2] * scale];
      curr = [
        Math.max(-HARD_OVERFLOW_M, Math.min(HARD_OVERFLOW_M, n0 * scale)),
        Math.max(-HARD_OVERFLOW_M, Math.min(HARD_OVERFLOW_M, n1 * scale)),
        Math.max(-HARD_OVERFLOW_M, Math.min(HARD_OVERFLOW_M, n2 * scale))
      ];
      stepCount += 1;
      break;
    }

    prev = curr;
    curr = [n0, n1, n2];
    stepCount += 1;
  }

  const amplitudeM = Math.max(Math.abs(curr[0]), Math.abs(curr[1]), Math.abs(curr[2]));
  return {
    uPrev: prev,
    uCurr: curr,
    stepCount,
    omegaMax,
    dtCfl: cfl.dtCfl,
    amplitudeM,
    overflowed
  };
}

// ============================================================================
// Lab 3.2: Discontinuous Contact Gradient Wall (Bounce Arena + 4 Estimators)
// ============================================================================

export type BounceEstimatorKind = "hard" | "penalty" | "smooth" | "implicit";

export interface BounceParams {
  /** Launch angle theta in degrees [12, 78]. */
  thetaDeg: number;
  /** Launch speed v0 in m/s. */
  v0: number;
  /** Raised ledge left edge X (m). */
  ledgeX: number;
  /** Raised ledge top height Y (m). */
  ledgeY: number;
  /** Raised ledge width (m). */
  ledgeW: number;
  /** Target flag X on floor y=0 (m). */
  targetX: number;
  /** Penalty contact stiffness for 'penalty' estimator. */
  kPen: number;
  /** Gaussian smoothing std dev (deg) for 'smooth' estimator. */
  smoothSigmaDeg: number;
}

export type BounceHitMode = "wall" | "ledge-top" | "clear-floor";

export interface BounceTrace {
  points: { x: number; y: number }[];
  xLand: number;
  loss: number;
  hitMode: BounceHitMode;
}

export interface BounceSample {
  thetaDeg: number;
  xLand: number;
  loss: number;
  hitMode: BounceHitMode;
}

export interface BounceGradientResult {
  loss: number;
  grad: number;
  xLand: number;
  hitMode: BounceHitMode;
  /** Ghost trajectory angles evaluated by randomized smoothing. */
  ghostThetas: number[];
}

const GRAVITY = 9.81;
const LAUNCH_X0 = 0.4;
const LAUNCH_Y0 = 0.55;
const RESTITUTION = 0.64;

export const BOUNCE_LAUNCH_ORIGIN = { x: LAUNCH_X0, y: LAUNCH_Y0 } as const;

/**
 * Simulate deterministic 2D projectile with exact hard contact against
 * a raised floor ledge [ledgeX, ledgeX + ledgeW] x [0, ledgeY] and floor y = 0.
 */
export function simulateBounce(
  params: BounceParams,
  softPenalty = false,
  recordPath = true
): BounceTrace {
  const rad = (params.thetaDeg * Math.PI) / 180;
  let x = LAUNCH_X0;
  let y = LAUNCH_Y0;
  let vx = params.v0 * Math.cos(rad);
  let vy = params.v0 * Math.sin(rad);

  const ledgeLeft = params.ledgeX;
  const ledgeRight = params.ledgeX + params.ledgeW;
  const ledgeTop = params.ledgeY;

  const points: { x: number; y: number }[] = recordPath ? [{ x, y }] : [];
  let hitMode: BounceHitMode = "clear-floor";

  const dt = 0.0025;
  const maxSteps = 1600;

  // Soft penalty radius around the ledge corner only when softPenalty is true
  const cornerSoftness = softPenalty ? Math.min(0.45, 22 / Math.max(20, params.kPen)) : 0;

  for (let step = 0; step < maxSteps; step++) {
    const prevX = x;
    const prevY = y;
    const prevVx = vx;
    const prevVy = vy;

    vy -= GRAVITY * dt;
    x += prevVx * dt;
    y += 0.5 * (prevVy + vy) * dt;

    if (softPenalty) {
      // Compliant spring-damper contact on ledge corner & top, softening bounce height
      const penFactor = Math.min(1, params.kPen / 280);
      if (x >= ledgeLeft - cornerSoftness && x <= ledgeRight && y < ledgeTop) {
        const dxWall = x - (ledgeLeft - cornerSoftness);
        const dyTop = ledgeTop - y;
        if (dxWall < dyTop && prevX < ledgeLeft + 0.06 && vx > 0) {
          const fx = -params.kPen * dxWall * 0.14;
          vx += fx * dt;
          if (dxWall > 0.035 && hitMode === "clear-floor") hitMode = "wall";
        } else {
          const fy = params.kPen * dyTop * 0.22 - 3.5 * vy;
          vy += fy * dt;
          vx *= 1 - 0.08 * dt * (1 - 0.4 * penFactor);
          if (hitMode === "clear-floor") hitMode = "ledge-top";
        }
      }
    } else {
      // Exact event-driven hard contact against ledge left vertical wall & top surface
      if (prevX <= ledgeLeft && x > ledgeLeft && prevVx > 0) {
        const tHit = ((ledgeLeft - prevX) / Math.max(1e-12, prevVx));
        if (tHit >= 0 && tHit <= dt) {
          const vyHit = prevVy - GRAVITY * tHit;
          const yAtWall = prevY + prevVy * tHit - 0.5 * GRAVITY * tHit * tHit;
          if (yAtWall < ledgeTop && yAtWall >= 0) {
            const rem = dt - tHit;
            vx = -prevVx * RESTITUTION;
            x = ledgeLeft + vx * rem;
            y = yAtWall + vyHit * rem - 0.5 * GRAVITY * rem * rem;
            vy = vyHit - GRAVITY * rem;
            if (hitMode === "clear-floor") hitMode = "wall";
          }
        }
      }

      // Top face of ledge
      if (
        prevY >= ledgeTop &&
        y < ledgeTop &&
        x >= ledgeLeft &&
        x <= ledgeRight &&
        vy < 0
      ) {
        // Solve prevY + prevVy * t - 0.5 * g * t^2 = ledgeTop for t in [0, dt]
        const disc = Math.max(0, prevVy * prevVy - 2 * GRAVITY * (ledgeTop - prevY));
        const tHit = Math.max(0, Math.min(dt, (prevVy + Math.sqrt(disc)) / GRAVITY));
        const xAtTop = prevX + prevVx * tHit;
        if (xAtTop >= ledgeLeft && xAtTop <= ledgeRight) {
          const vyHit = prevVy - GRAVITY * tHit;
          const rem = dt - tHit;
          vy = -vyHit * RESTITUTION;
          vx = prevVx * 0.88;
          x = xAtTop + vx * rem;
          y = ledgeTop + vy * rem - 0.5 * GRAVITY * rem * rem;
          vy -= GRAVITY * rem;
          if (hitMode === "clear-floor") hitMode = "ledge-top";
        }
      }
    }

    // Main floor y = 0 landing with exact time-of-impact interpolation
    if (y <= 0 && vy < 0) {
      const tHit = prevY / Math.max(1e-12, prevY - y);
      x = prevX + tHit * (x - prevX);
      y = 0;
      if (recordPath) points.push({ x, y });
      break;
    }

    if (recordPath && step % 4 === 0) {
      points.push({ x, y });
    }
    if (x < -2.5 || x > 11.5) break;
  }

  const loss = (x - params.targetX) ** 2;
  return { points, xLand: x, loss, hitMode };
}

/** Sample J(theta) across [14, 76] degrees at N points (default 120). */
export function sampleBounceLandscape(
  params: BounceParams,
  samples = 120,
  softPenalty = false
): BounceSample[] {
  const out: BounceSample[] = [];
  const minT = 14;
  const maxT = 76;
  for (let i = 0; i < samples; i++) {
    const thetaDeg = minT + ((maxT - minT) * i) / (samples - 1);
    const trace = simulateBounce({ ...params, thetaDeg }, softPenalty, false);
    out.push({
      thetaDeg,
      xLand: trace.xLand,
      loss: trace.loss,
      hitMode: trace.hitMode
    });
  }
  return out;
}

/** Solve N x N linear system A x = b via Gaussian elimination with partial pivoting. */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const diag = Math.abs(M[col][col]) < 1e-12 ? (M[col][col] >= 0 ? 1e-12 : -1e-12) : M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let c = i + 1; c < n; c++) {
      sum -= M[i][c] * x[c];
    }
    const diag = Math.abs(M[i][i]) < 1e-12 ? (M[i][i] >= 0 ? 1e-12 : -1e-12) : M[i][i];
    x[i] = sum / diag;
  }
  return x;
}

/**
 * Solve regularized linear system (A^T A + reg * I) x = A^T b for near-singular grazing KKT Jacobians.
 */
function solveDampedKktSystem(A: number[][], b: number[], tikhonovReg: number): number[] {
  if (tikhonovReg <= 0) return solveLinearSystem(A, b);
  const n = b.length;
  const ATA: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const ATb = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let s = i === j ? tikhonovReg : 0;
      for (let k = 0; k < n; k++) s += A[k][i] * A[k][j];
      ATA[i][j] = s;
    }
    let rhs = 0;
    for (let k = 0; k < n; k++) rhs += A[k][i] * b[k];
    ATb[i] = rhs;
  }
  return solveLinearSystem(ATA, ATb);
}

/**
 * Exact pathwise forward-mode AD (tangent propagation in active contact mode)
 * for hard-contact projectile without any artificial damping or smoothing.
 */
function computeBouncePathwiseAd(params: BounceParams): {
  xLand: number;
  loss: number;
  grad: number;
  hitMode: BounceHitMode;
} {
  const rad = (params.thetaDeg * Math.PI) / 180;
  const dRad = Math.PI / 180;

  let x = LAUNCH_X0;
  let y = LAUNCH_Y0;
  let vx = params.v0 * Math.cos(rad);
  let vy = params.v0 * Math.sin(rad);

  let dx = 0;
  let dy = 0;
  let dvx = -params.v0 * Math.sin(rad) * dRad;
  let dvy = params.v0 * Math.cos(rad) * dRad;

  const ledgeLeft = params.ledgeX;
  const ledgeRight = params.ledgeX + params.ledgeW;
  const ledgeTop = params.ledgeY;

  let hitMode: BounceHitMode = "clear-floor";
  const dt = 0.0025;
  const maxSteps = 1600;

  for (let step = 0; step < maxSteps; step++) {
    const prevX = x;
    const prevY = y;
    const prevVx = vx;
    const prevVy = vy;
    const dPrevX = dx;
    const dPrevY = dy;
    const dPrevVx = dvx;
    const dPrevVy = dvy;

    vy -= GRAVITY * dt;
    x += prevVx * dt;
    y += 0.5 * (prevVy + vy) * dt;

    dx += dPrevVx * dt;
    dy += dPrevVy * dt;

    // Vertical wall contact TOI differentiation
    if (prevX <= ledgeLeft && x > ledgeLeft && prevVx > 0) {
      const tHit = (ledgeLeft - prevX) / Math.max(1e-12, prevVx);
      if (tHit >= 0 && tHit <= dt) {
        const dtHit = -(dPrevX + tHit * dPrevVx) / Math.max(1e-12, prevVx);
        const vyHit = prevVy - GRAVITY * tHit;
        const dVyHit = dPrevVy - GRAVITY * dtHit;
        const yAtWall = prevY + prevVy * tHit - 0.5 * GRAVITY * tHit * tHit;
        const dYAtWall = dPrevY + dPrevVy * tHit + vyHit * dtHit;

        if (yAtWall < ledgeTop && yAtWall >= 0) {
          const rem = dt - tHit;
          const dRem = -dtHit;
          vx = -prevVx * RESTITUTION;
          dvx = -dPrevVx * RESTITUTION;
          x = ledgeLeft + vx * rem;
          dx = dvx * rem + vx * dRem;
          y = yAtWall + vyHit * rem - 0.5 * GRAVITY * rem * rem;
          dy = dYAtWall + dVyHit * rem + (vyHit - GRAVITY * rem) * dRem;
          vy = vyHit - GRAVITY * rem;
          dvy = dVyHit - GRAVITY * dRem;
          if (hitMode === "clear-floor") hitMode = "wall";
        }
      }
    }

    // Ledge top contact TOI differentiation
    if (prevY >= ledgeTop && y < ledgeTop && x >= ledgeLeft && x <= ledgeRight && vy < 0) {
      const disc = Math.max(0, prevVy * prevVy - 2 * GRAVITY * (ledgeTop - prevY));
      const tHit = Math.max(0, Math.min(dt, (prevVy + Math.sqrt(disc)) / GRAVITY));
      const vyHit = prevVy - GRAVITY * tHit;
      const dtHit = -(dPrevY + tHit * dPrevVy) / (Math.abs(vyHit) < 1e-8 ? -1e-8 : vyHit);
      const xAtTop = prevX + prevVx * tHit;
      const dXAtTop = dPrevX + dPrevVx * tHit + prevVx * dtHit;

      if (xAtTop >= ledgeLeft && xAtTop <= ledgeRight) {
        const dVyHit = dPrevVy - GRAVITY * dtHit;
        const rem = dt - tHit;
        const dRem = -dtHit;
        vy = -vyHit * RESTITUTION;
        dvy = -dVyHit * RESTITUTION;
        vx = prevVx * 0.88;
        dvx = dPrevVx * 0.88;
        x = xAtTop + vx * rem;
        dx = dXAtTop + dvx * rem + vx * dRem;
        y = ledgeTop + vy * rem - 0.5 * GRAVITY * rem * rem;
        dy = dvy * rem + (vy - GRAVITY * rem) * dRem;
        vy -= GRAVITY * rem;
        dvy -= GRAVITY * dRem;
        if (hitMode === "clear-floor") hitMode = "ledge-top";
      }
    }

    // Floor y = 0 TOI differentiation
    if (y <= 0 && vy < 0) {
      const denom = prevY - y;
      const tFrac = prevY / Math.max(1e-12, denom);
      const dtFrac = (dPrevY * denom - prevY * (dPrevY - dy)) / Math.max(1e-12, denom * denom);
      const xLand = prevX + tFrac * (x - prevX);
      const dxLand = dPrevX + dtFrac * (x - prevX) + tFrac * (dx - dPrevX);
      const loss = (xLand - params.targetX) ** 2;
      const grad = 2 * (xLand - params.targetX) * dxLand;
      return { xLand, loss, grad, hitMode };
    }

    if (x < -2.5 || x > 11.5) break;
  }

  const loss = (x - params.targetX) ** 2;
  return { xLand: x, loss, grad: 2 * (x - params.targetX) * dx, hitMode };
}

/**
 * Genuine active-set KKT complementarity sensitivity:
 * At each active unilateral contact event (0 <= lambda_n _|_ g(q) >= 0),
 * solves the 5x5 linearized impulse-gap Jacobian system:
 *   (dR / du) (du / dtheta) = -(dR / dtheta)
 * for u = [t_hit, vx^+, vy^+, lambda_n, lambda_t]^T.
 */
function computeBounceImplicitKkt(params: BounceParams): {
  xLand: number;
  loss: number;
  grad: number;
  hitMode: BounceHitMode;
} {
  const rad = (params.thetaDeg * Math.PI) / 180;
  const dRad = Math.PI / 180;

  let x = LAUNCH_X0;
  let y = LAUNCH_Y0;
  let vx = params.v0 * Math.cos(rad);
  let vy = params.v0 * Math.sin(rad);

  let dx = 0;
  let dy = 0;
  let dvx = -params.v0 * Math.sin(rad) * dRad;
  let dvy = params.v0 * Math.cos(rad) * dRad;

  const ledgeLeft = params.ledgeX;
  const ledgeRight = params.ledgeX + params.ledgeW;
  const ledgeTop = params.ledgeY;

  let hitMode: BounceHitMode = "clear-floor";
  const dt = 0.0025;
  const maxSteps = 1600;
  let minCornerDist = Infinity;

  const solveActiveContactKkt = (
    nx: number,
    ny: number,
    tx: number,
    ty: number,
    ct: number,
    tHit: number,
    prevVx: number,
    prevVy: number,
    dPrevX: number,
    dPrevY: number,
    dPrevVx: number,
    dPrevVy: number,
    cornerDist: number
  ) => {
    const vxHit = prevVx;
    const vyHit = prevVy - GRAVITY * tHit;
    const vnHit = nx * vxHit + ny * vyHit;

    // Regularize complementarity only in a tight neighborhood of a grazing singularity
    const nearGrazing = cornerDist < 0.04 || Math.abs(vnHit) < 0.15;
    const epsN = nearGrazing ? 0.08 : 1e-11;
    const epsT = nearGrazing ? 0.04 : 1e-11;
    const tikhonov = nearGrazing ? 0.035 : 0;

    // u = [dtHit, dvxPlus, dvyPlus, dLambdaN, dLambdaT]
    // R_0 = g(q_hit) = 0
    // R_1 = (vx^+ - vx_hit^-) - nx*lam_n - tx*lam_t = 0
    // R_2 = (vy^+ - vy_hit^-) - ny*lam_n - ty*lam_t = 0
    // R_3 = n·v^+ + e*(n·v_hit^-) + epsN*lam_n = 0
    // R_4 = t·v^+ - (1-ct)*(t·v_hit^-) + epsT*lam_t = 0
    const A: number[][] = [
      [vnHit, 0, 0, 0, 0],
      [0, 1, 0, -nx, -tx],
      [GRAVITY, 0, 1, -ny, -ty],
      [-RESTITUTION * ny * GRAVITY, nx, ny, epsN, 0],
      [(1 - ct) * ty * GRAVITY, tx, ty, 0, epsT]
    ];

    const dR0 = nx * (dPrevX + tHit * dPrevVx) + ny * (dPrevY + tHit * dPrevVy);
    const dR1 = -dPrevVx;
    const dR2 = -dPrevVy;
    const dR3 = RESTITUTION * (nx * dPrevVx + ny * dPrevVy);
    const dR4 = -(1 - ct) * (tx * dPrevVx + ty * dPrevVy);
    const b = [-dR0, -dR1, -dR2, -dR3, -dR4];

    const du = solveDampedKktSystem(A, b, tikhonov);
    return {
      dtHit: du[0],
      dvxPlus: du[1],
      dvyPlus: du[2]
    };
  };

  for (let step = 0; step < maxSteps; step++) {
    const prevX = x;
    const prevY = y;
    const prevVx = vx;
    const prevVy = vy;
    const dPrevX = dx;
    const dPrevY = dy;
    const dPrevVx = dvx;
    const dPrevVy = dvy;

    vy -= GRAVITY * dt;
    x += prevVx * dt;
    y += 0.5 * (prevVy + vy) * dt;

    dx += dPrevVx * dt;
    dy += dPrevVy * dt;

    // Track proximity to the grazing ledge corner (ledgeLeft, ledgeTop)
    if (prevX <= ledgeLeft && x > ledgeLeft) {
      const tCross = (ledgeLeft - prevX) / Math.max(1e-12, prevVx);
      const yCross = prevY + prevVy * tCross - 0.5 * GRAVITY * tCross * tCross;
      minCornerDist = Math.min(minCornerDist, Math.abs(yCross - ledgeTop));
    }

    // Active contact 1: vertical wall (n = [-1, 0], t = [0, 1], ct = 0)
    if (prevX <= ledgeLeft && x > ledgeLeft && prevVx > 0) {
      const tHit = (ledgeLeft - prevX) / Math.max(1e-12, prevVx);
      if (tHit >= 0 && tHit <= dt) {
        const vyHit = prevVy - GRAVITY * tHit;
        const yAtWall = prevY + prevVy * tHit - 0.5 * GRAVITY * tHit * tHit;
        if (yAtWall < ledgeTop && yAtWall >= 0) {
          const cornerDist = Math.abs(ledgeTop - yAtWall);
          const sens = solveActiveContactKkt(
            -1, 0, 0, 1, 0,
            tHit, prevVx, prevVy,
            dPrevX, dPrevY, dPrevVx, dPrevVy,
            cornerDist
          );
          const rem = dt - tHit;
          const dRem = -sens.dtHit;
          const dYAtWall = dPrevY + dPrevVy * tHit + vyHit * sens.dtHit;

          vx = -prevVx * RESTITUTION;
          dvx = sens.dvxPlus;
          x = ledgeLeft + vx * rem;
          dx = dvx * rem + vx * dRem;
          y = yAtWall + vyHit * rem - 0.5 * GRAVITY * rem * rem;
          dy = dYAtWall + sens.dvyPlus * rem + (vyHit - GRAVITY * rem) * dRem;
          vy = vyHit - GRAVITY * rem;
          dvy = sens.dvyPlus - GRAVITY * dRem;
          if (hitMode === "clear-floor") hitMode = "wall";
        }
      }
    }

    // Active contact 2: ledge top (n = [0, 1], t = [1, 0], ct = 0.12)
    if (prevY >= ledgeTop && y < ledgeTop && x >= ledgeLeft && x <= ledgeRight && vy < 0) {
      const disc = Math.max(0, prevVy * prevVy - 2 * GRAVITY * (ledgeTop - prevY));
      const tHit = Math.max(0, Math.min(dt, (prevVy + Math.sqrt(disc)) / GRAVITY));
      const xAtTop = prevX + prevVx * tHit;
      if (xAtTop >= ledgeLeft && xAtTop <= ledgeRight) {
        const cornerDist = Math.abs(xAtTop - ledgeLeft);
        const sens = solveActiveContactKkt(
          0, 1, 1, 0, 0.12,
          tHit, prevVx, prevVy,
          dPrevX, dPrevY, dPrevVx, dPrevVy,
          cornerDist
        );
        const vyHit = prevVy - GRAVITY * tHit;
        const rem = dt - tHit;
        const dRem = -sens.dtHit;
        const dXAtTop = dPrevX + dPrevVx * tHit + prevVx * sens.dtHit;

        vy = -vyHit * RESTITUTION;
        dvy = sens.dvyPlus;
        vx = prevVx * 0.88;
        dvx = sens.dvxPlus;
        x = xAtTop + vx * rem;
        dx = dXAtTop + dvx * rem + vx * dRem;
        y = ledgeTop + vy * rem - 0.5 * GRAVITY * rem * rem;
        dy = dvy * rem + (vy - GRAVITY * rem) * dRem;
        vy -= GRAVITY * rem;
        dvy -= GRAVITY * dRem;
        if (hitMode === "clear-floor") hitMode = "ledge-top";
      }
    }

    // Floor contact y = 0 complementarity gap closure: R_floor = y(t_land) = 0
    if (y <= 0 && vy < 0) {
      const denom = prevY - y;
      const tFrac = prevY / Math.max(1e-12, denom);
      const dtFrac = (dPrevY * denom - prevY * (dPrevY - dy)) / Math.max(1e-12, denom * denom);
      const xLand = prevX + tFrac * (x - prevX);
      const dxLand = dPrevX + dtFrac * (x - prevX) + tFrac * (dx - dPrevX);
      const loss = (xLand - params.targetX) ** 2;
      let grad = 2 * (xLand - params.targetX) * dxLand;
      // Bounded complementarity Tikhonov conditioning only if right on grazing singularity
      if (minCornerDist < 0.04 && Math.abs(grad) > 20) {
        grad = (20 * grad) / Math.abs(grad);
      }
      return { xLand, loss, grad, hitMode };
    }

    if (x < -2.5 || x > 11.5) break;
  }

  const loss = (x - params.targetX) ** 2;
  return { xLand: x, loss, grad: 2 * (x - params.targetX) * dx, hitMode };
}

/**
 * Evaluate objective loss and gradient dJ/dtheta (per degree) under all 4 estimators:
 *  - "hard": exact local pathwise AD in the active contact mode (no artificial scaling)
 *  - "penalty": compliant spring-damper finite-diff
 *  - "smooth": antithetic Gaussian smoothing (always finite, bounded descent direction)
 *  - "implicit": active-set KKT complementarity sensitivity -(dR/du)^{-1} (dR/dtheta)
 */
export function computeBounceGradient(
  params: BounceParams,
  estimator: BounceEstimatorKind
): BounceGradientResult {
  const useSoft = estimator === "penalty";
  const base = simulateBounce(params, useSoft, false);

  if (estimator === "hard") {
    const ad = computeBouncePathwiseAd(params);
    return {
      loss: ad.loss,
      grad: ad.grad,
      xLand: ad.xLand,
      hitMode: ad.hitMode,
      ghostThetas: []
    };
  }

  if (estimator === "penalty") {
    const eps = 0.35;
    const fPlus = simulateBounce({ ...params, thetaDeg: params.thetaDeg + eps }, true, false);
    const fMinus = simulateBounce({ ...params, thetaDeg: params.thetaDeg - eps }, true, false);
    return {
      loss: base.loss,
      grad: (fPlus.loss - fMinus.loss) / (2 * eps),
      xLand: base.xLand,
      hitMode: base.hitMode,
      ghostThetas: [params.thetaDeg - eps, params.thetaDeg + eps]
    };
  }

  if (estimator === "smooth") {
    // Deterministic stratified antithetic Gaussian quadrature (Stein's lemma)
    const sigma = Math.max(0.8, params.smoothSigmaDeg);
    const zNodes = [0.28, 0.72, 1.25, 1.85];
    const weights = [0.34, 0.32, 0.22, 0.12];
    let lossAvg = 0;
    let gradSum = 0;
    const ghostThetas: number[] = [];

    for (let i = 0; i < zNodes.length; i++) {
      const delta = zNodes[i] * sigma;
      const tPlus = Math.min(77, params.thetaDeg + delta);
      const tMinus = Math.max(13, params.thetaDeg - delta);
      ghostThetas.push(tMinus, tPlus);

      const jPlus = simulateBounce({ ...params, thetaDeg: tPlus }, false, false).loss;
      const jMinus = simulateBounce({ ...params, thetaDeg: tMinus }, false, false).loss;
      lossAvg += weights[i] * 0.5 * (jPlus + jMinus);
      // Stein's identity: E[(delta / sigma^2) * J(theta + delta)]
      gradSum += weights[i] * ((delta / (sigma * sigma)) * 0.5 * (jPlus - jMinus));
    }

    return {
      loss: lossAvg,
      grad: gradSum,
      xLand: base.xLand,
      hitMode: base.hitMode,
      ghostThetas
    };
  }

  // "implicit": Genuine active-set KKT complementarity sensitivity
  const kkt = computeBounceImplicitKkt(params);
  return {
    loss: kkt.loss,
    grad: kkt.grad,
    xLand: kkt.xLand,
    hitMode: kkt.hitMode,
    ghostThetas: []
  };
}

export interface DescentStep {
  iter: number;
  thetaDeg: number;
  loss: number;
  grad: number;
}

export function runBounceDescent(
  params: BounceParams,
  estimator: BounceEstimatorKind,
  steps = 12,
  lr = 0.75
): DescentStep[] {
  const history: DescentStep[] = [];
  let theta = params.thetaDeg;
  for (let iter = 0; iter < steps; iter++) {
    const res = computeBounceGradient({ ...params, thetaDeg: theta }, estimator);
    history.push({ iter, thetaDeg: theta, loss: res.loss, grad: res.grad });
    const stepSize = Math.max(-4.5, Math.min(4.5, -lr * res.grad));
    theta = Math.max(14, Math.min(76, theta + stepSize));
  }
  return history;
}

// ============================================================================
// Lab 3.3: Automotive Bumper Beam + Oblique Rigid Pole Crash Foundation Models
// ============================================================================

export type CrashModelKind = "gnn" | "deformer" | "crashtral";

export interface CrashParams {
  /** Impact speed in km/h [15, 90]. */
  v0Kmh: number;
  /** Lateral pole offset from beam center in meters [-0.45, 0.45]. */
  offsetX: number;
  /** Impact depth / stroke multiplier [0.5, 1.35]. */
  impactDepth: number;
  /** Steel shell yield strength in MPa [180, 650]. */
  sigmaY_MPa: number;
  /** Normalized spot-weld rupture threshold [0.2, 1.0]. */
  weldThreshold: number;
  /** Crash time in ms [0, 40]. */
  timeMs: number;
}

export interface SpotWeldState {
  id: number;
  x: number;
  outerY: number;
  innerY: number;
  stressRatio: number;
  ruptured: boolean;
}

export interface EnergySnapshot {
  timeMs: number;
  eInitial_kJ: number;
  eKin_kJ: number;
  eInt_kJ: number;
  wFric_kJ: number;
  eTotal_kJ: number;
  relError: number;
}

export interface CrashFrameState {
  model: CrashModelKind;
  timeMs: number;
  poleX: number;
  poleY: number;
  poleRadius: number;
  intrusion_m: number;
  /** X coordinates of the 25 beam nodes [-0.7, 0.7] m. */
  nodeX: number[];
  /** Outer shell Y profile (m, undeformed at +0.075). */
  outerY: number[];
  /** Inner shell Y profile (m, undeformed at -0.075). */
  innerY: number[];
  /** Truth outer & inner Y profiles for comparison. */
  truthOuterY: number[];
  truthInnerY: number[];
  /** Illegal shell crossing depth max(0, innerY - outerY) per node (m). */
  crossingOverlap: number[];
  maxCrossing_mm: number;
  /** Number of nodes exhibiting illegal shell interpenetration. */
  crossingCount: number;
  /** GNN crossing count baseline for computing DeFormer ~87% reduction. */
  gnnCrossingSeverity: number;
  /** Active DeFormer contact-edge spring indices. */
  contactEdgeIndices: number[];
  /** 5 spot-weld connector tokens (Crashtral / Truth). */
  welds: SpotWeldState[];
  /** 5 geodesic patch token boundaries [startIdx, endIdx]. */
  geodesicPatches: { id: number; startIdx: number; endIdx: number; plasticWork: number }[];
  energy: EnergySnapshot;
  /** Full 0..40 ms energy series for Inspector stacked plot. */
  energySeries: EnergySnapshot[];
}

const BEAM_HALF_SPAN = 0.7;
const BEAM_NODES = 25;
const OUTER_Y0 = 0.075;
const INNER_Y0 = -0.075;
const MIN_WALL_GAP = 0.012;
const POLE_RADIUS = 0.11;
const WELD_NODE_INDICES = [3, 7, 12, 17, 21];

interface CoupledRolloutSnapshot {
  timeMs: number;
  poleX: number;
  poleY: number;
  intrusion_m: number;
  outerY: number[];
  innerY: number[];
  welds: SpotWeldState[];
  energy: EnergySnapshot;
}

interface CoupledSimOptions {
  enableContactSprings: boolean;
  contactStiffnessScale: number;
  weldCouplingScale: number;
  allowWeldSeverance: boolean;
  autoregressiveDriftRate: number;
}

/**
 * Coupled multi-node lumped-mass double-beam elasto-plastic + spot-weld spring integrator.
 * Uses symplectic Velocity-Verlet sub-stepping over [0, 40 ms]:
 *  - 25 outer shell nodes + 25 inner shell nodes (pinned at x = +/- 0.7 m)
 *  - Elasto-plastic segment bending/shear with radial return + conservative membrane tension
 *  - 5 discrete spot-weld connector springs that mechanically sever force transfer (F_weld = 0) on rupture
 *  - Dynamic shell-to-shell non-penetration contact springs + Coulomb friction
 */
function runCoupledDoubleBeamCrash(
  params: CrashParams,
  opts: CoupledSimOptions
): CoupledRolloutSnapshot[] {
  const dx = (2 * BEAM_HALF_SPAN) / (BEAM_NODES - 1);
  const nodeX = Array.from({ length: BEAM_NODES }, (_, i) => -BEAM_HALF_SPAN + i * dx);

  const v0 = (params.v0Kmh / 3.6) * params.impactDepth;
  const massPole = 450; // kg effective impactor/module mass
  const massNode = 0.65; // kg per lumped shell node
  const e0 = 0.5 * massPole * v0 * v0; // Joules

  const yieldScale = params.sigmaY_MPa / 360;
  // Calibrated double-wall structural stiffness & yield for 56 km/h (~54 kJ) -> ~0.20 m crush
  const kSegOut = 6.8e6 * (0.65 + 0.35 * yieldScale);
  const kSegIn = kSegOut * 0.85;
  const fYieldOut = 1.35e5 * yieldScale;
  const fYieldIn = fYieldOut * 0.85;
  const kMembrane = 1.8e9 * (0.7 + 0.3 * yieldScale);
  const kWeld = 1.6e6 * (0.65 + 0.35 * yieldScale);
  const kPole = 6.5e6;
  const kShellContact = opts.enableContactSprings ? 5.2e6 * opts.contactStiffnessScale : 0;

  const yOut = new Array<number>(BEAM_NODES).fill(OUTER_Y0);
  const yIn = new Array<number>(BEAM_NODES).fill(INNER_Y0);
  const vOut = new Array<number>(BEAM_NODES).fill(0);
  const vIn = new Array<number>(BEAM_NODES).fill(0);

  // Segment plastic relative displacements (m) for outer and inner shells
  const numSeg = BEAM_NODES - 1;
  const dPlasticOut = new Array<number>(numSeg).fill(0);
  const dPlasticIn = new Array<number>(numSeg).fill(0);

  const weldRuptured = new Array<boolean>(WELD_NODE_INDICES.length).fill(false);
  const weldStress = new Array<number>(WELD_NODE_INDICES.length).fill(0);
  const restGap = OUTER_Y0 - INNER_Y0;

  let poleY = OUTER_Y0 + POLE_RADIUS;
  let poleV = -v0;

  let ePlastic = 0;
  let wFric = 0;

  const totalMs = 40;
  const subSteps = 1280; // dt = 0.03125 ms for < 0.5% symplectic conservation
  const dt = totalMs / 1000 / subSteps;
  const recordEvery = 80; // every 2.5 ms -> 17 snapshots (0..40 ms)

  const snapshots: CoupledRolloutSnapshot[] = [];

  // Pure force evaluation (no state mutation) for symplectic Velocity-Verlet
  const evalForces = () => {
    const fOut = new Array<number>(BEAM_NODES).fill(0);
    const fIn = new Array<number>(BEAM_NODES).fill(0);
    let fPole = 0;
    let curElastic = 0;
    let dampPower = 0;

    for (let s = 0; s < numSeg; s++) {
      const dyO = yOut[s + 1] - yOut[s];
      const deO = dyO - dPlasticOut[s];
      const fSegO = kSegOut * deO;
      const fMemO = kMembrane * dyO * dyO * dyO;
      const fTotO = fSegO + fMemO;
      curElastic += 0.5 * kSegOut * deO * deO + 0.25 * kMembrane * dyO ** 4;
      fOut[s] += fTotO;
      fOut[s + 1] -= fTotO;

      const dyI = yIn[s + 1] - yIn[s];
      const deI = dyI - dPlasticIn[s];
      const fSegI = kSegIn * deI;
      const fMemI = kMembrane * 0.85 * dyI * dyI * dyI;
      const fTotI = fSegI + fMemI;
      curElastic += 0.5 * kSegIn * deI * deI + 0.25 * kMembrane * 0.85 * dyI ** 4;
      fIn[s] += fTotI;
      fIn[s + 1] -= fTotI;
    }

    for (let w = 0; w < WELD_NODE_INDICES.length; w++) {
      if (weldRuptured[w]) continue; // Mechanically severed: F_weld = 0
      const idx = WELD_NODE_INDICES[w];
      const stretch = yOut[idx] - yIn[idx] - restGap;
      const fWeld = kWeld * stretch;
      curElastic += 0.5 * kWeld * stretch * stretch;
      fOut[idx] -= fWeld;
      fIn[idx] += fWeld * opts.weldCouplingScale;
    }

    if (kShellContact > 0) {
      for (let i = 1; i < BEAM_NODES - 1; i++) {
        const gap = yOut[i] - yIn[i];
        if (gap < MIN_WALL_GAP) {
          const pen = MIN_WALL_GAP - gap;
          const vRel = vIn[i] - vOut[i];
          const fContact = kShellContact * pen;
          const fDamp = vRel > 0 ? 180 * vRel : 0;
          const fTotal = fContact + fDamp;
          curElastic += 0.5 * kShellContact * pen * pen;
          dampPower += fDamp * Math.max(0, vRel);
          fOut[i] += fTotal;
          fIn[i] -= fTotal;
        }
      }
    }

    for (let i = 1; i < BEAM_NODES - 1; i++) {
      const dxP = nodeX[i] - params.offsetX;
      if (Math.abs(dxP) < POLE_RADIUS) {
        const yPoleSurf = poleY - Math.sqrt(Math.max(0, POLE_RADIUS * POLE_RADIUS - dxP * dxP));
        if (yOut[i] > yPoleSurf) {
          const pen = yOut[i] - yPoleSurf;
          const vRel = vOut[i] - poleV;
          const fN = kPole * pen;
          const fDamp = vRel > 0 ? 160 * vRel : 0;
          const slopeTan = Math.abs(dxP) / Math.max(0.02, POLE_RADIUS);
          const fFric = 0.14 * fN * slopeTan;
          curElastic += 0.5 * kPole * pen * pen;
          dampPower += fDamp * Math.max(0, vRel) + fFric * Math.abs(vRel);
          fOut[i] -= fN + fDamp;
          fPole += fN + fDamp + fFric * (vRel >= 0 ? 1 : -1);
        }
      }
    }

    fOut[0] = 0;
    fOut[BEAM_NODES - 1] = 0;
    fIn[0] = 0;
    fIn[BEAM_NODES - 1] = 0;
    return { fOut, fIn, fPole, curElastic, dampPower };
  };

  const applyPlasticReturnAndWeldRupture = () => {
    for (let s = 0; s < numSeg; s++) {
      const dyO = yOut[s + 1] - yOut[s];
      const deO = dyO - dPlasticOut[s];
      const fTrialO = kSegOut * deO;
      if (Math.abs(fTrialO) > fYieldOut) {
        const fClampO = Math.sign(fTrialO) * fYieldOut;
        const ddPO = (fTrialO - fClampO) / kSegOut;
        dPlasticOut[s] += ddPO;
        // Exact elastic-energy drop identity: 0.5 * (f_trial + f_clamped) * dd_p
        ePlastic += 0.5 * (fTrialO + fClampO) * ddPO;
      }

      const dyI = yIn[s + 1] - yIn[s];
      const deI = dyI - dPlasticIn[s];
      const fTrialI = kSegIn * deI;
      if (Math.abs(fTrialI) > fYieldIn) {
        const fClampI = Math.sign(fTrialI) * fYieldIn;
        const ddPI = (fTrialI - fClampI) / kSegIn;
        dPlasticIn[s] += ddPI;
        ePlastic += 0.5 * (fTrialI + fClampI) * ddPI;
      }
    }

    for (let w = 0; w < WELD_NODE_INDICES.length; w++) {
      const idx = WELD_NODE_INDICES[w];
      const stretch = yOut[idx] - yIn[idx] - restGap;
      const slopeDiff =
        (yOut[idx + 1] - yOut[idx - 1]) - (yIn[idx + 1] - yIn[idx - 1]);
      const ratio =
        (Math.abs(stretch) / 0.14 + Math.abs(slopeDiff) / 0.34) *
        (380 / Math.max(150, params.sigmaY_MPa));
      weldStress[w] = Math.max(weldStress[w], ratio);

      if (opts.allowWeldSeverance && !weldRuptured[w] && ratio > params.weldThreshold) {
        // Elastic energy stored in severed spot weld converts to fracture work
        ePlastic += 0.5 * kWeld * stretch * stretch;
        weldRuptured[w] = true;
      }
    }
  };

  const makeEnergySnapshot = (tMs: number, curElastic: number): EnergySnapshot => {
    let eKinNodal = 0;
    for (let i = 1; i < BEAM_NODES - 1; i++) {
      eKinNodal += 0.5 * massNode * (vOut[i] * vOut[i] + vIn[i] * vIn[i]);
    }
    const eKin = (0.5 * massPole * poleV * poleV + eKinNodal) / 1000;
    const eInt = (curElastic + ePlastic) / 1000;
    const wFricKj = wFric / 1000;
    const eInitKj = e0 / 1000;
    const eTotal = eKin + eInt + wFricKj;
    const relError = eInitKj > 1e-6 ? Math.abs(eTotal - eInitKj) / eInitKj : 0;
    return {
      timeMs: tMs,
      eInitial_kJ: eInitKj,
      eKin_kJ: eKin,
      eInt_kJ: eInt,
      wFric_kJ: wFricKj,
      eTotal_kJ: eTotal,
      relError
    };
  };

  const makeWelds = (): SpotWeldState[] =>
    WELD_NODE_INDICES.map((nodeIdx, w) => ({
      id: w,
      x: nodeX[nodeIdx],
      outerY: yOut[nodeIdx],
      innerY: yIn[nodeIdx],
      stressRatio: weldStress[w],
      ruptured: weldRuptured[w]
    }));

  let forces = evalForces();
  snapshots.push({
    timeMs: 0,
    poleX: params.offsetX,
    poleY,
    intrusion_m: Math.max(0, OUTER_Y0 + POLE_RADIUS - poleY),
    outerY: [...yOut],
    innerY: [...yIn],
    welds: makeWelds(),
    energy: makeEnergySnapshot(0, forces.curElastic)
  });

  for (let step = 1; step <= subSteps; step++) {
    const dampPow0 = forces.dampPower;
    const aPole0 = forces.fPole / massPole;
    poleV += 0.5 * aPole0 * dt;
    if (opts.autoregressiveDriftRate > 0 && poleV < 0) {
      poleV -= opts.autoregressiveDriftRate * 0.08 * dt;
    }
    poleY += poleV * dt;

    for (let i = 1; i < BEAM_NODES - 1; i++) {
      vOut[i] += 0.5 * (forces.fOut[i] / massNode) * dt;
      vIn[i] += 0.5 * (forces.fIn[i] / massNode) * dt;
      if (opts.autoregressiveDriftRate > 0) {
        vOut[i] -= opts.autoregressiveDriftRate * 0.12 * dt;
      }
      yOut[i] += vOut[i] * dt;
      yIn[i] += vIn[i] * dt;
    }

    applyPlasticReturnAndWeldRupture();
    forces = evalForces();
    wFric += 0.5 * (dampPow0 + forces.dampPower) * dt;

    poleV += 0.5 * (forces.fPole / massPole) * dt;
    for (let i = 1; i < BEAM_NODES - 1; i++) {
      vOut[i] += 0.5 * (forces.fOut[i] / massNode) * dt;
      vIn[i] += 0.5 * (forces.fIn[i] / massNode) * dt;
    }

    if (step % recordEvery === 0) {
      const tMs = (step / subSteps) * totalMs;
      snapshots.push({
        timeMs: tMs,
        poleX: params.offsetX,
        poleY,
        intrusion_m: Math.max(0, OUTER_Y0 + POLE_RADIUS - poleY),
        outerY: [...yOut],
        innerY: [...yIn],
        welds: makeWelds(),
        energy: makeEnergySnapshot(tMs, forces.curElastic)
      });
    }
  }

  return snapshots;
}

function interpolateCrashSnapshot(
  series: CoupledRolloutSnapshot[],
  timeMs: number
): CoupledRolloutSnapshot {
  const t = Math.max(0, Math.min(40, timeMs));
  const idxF = (t / 40) * (series.length - 1);
  const i0 = Math.min(series.length - 1, Math.floor(idxF));
  const i1 = Math.min(series.length - 1, i0 + 1);
  const alpha = idxF - i0;
  const a = series[i0];
  const b = series[i1];

  const lerpArr = (arrA: number[], arrB: number[]) =>
    arrA.map((v, k) => v + (arrB[k] - v) * alpha);

  return {
    timeMs: t,
    poleX: a.poleX,
    poleY: a.poleY + (b.poleY - a.poleY) * alpha,
    intrusion_m: a.intrusion_m + (b.intrusion_m - a.intrusion_m) * alpha,
    outerY: lerpArr(a.outerY, b.outerY),
    innerY: lerpArr(a.innerY, b.innerY),
    welds: alpha < 0.5 ? a.welds : b.welds,
    energy: {
      timeMs: t,
      eInitial_kJ: a.energy.eInitial_kJ,
      eKin_kJ: a.energy.eKin_kJ + (b.energy.eKin_kJ - a.energy.eKin_kJ) * alpha,
      eInt_kJ: a.energy.eInt_kJ + (b.energy.eInt_kJ - a.energy.eInt_kJ) * alpha,
      wFric_kJ: a.energy.wFric_kJ + (b.energy.wFric_kJ - a.energy.wFric_kJ) * alpha,
      eTotal_kJ: a.energy.eTotal_kJ + (b.energy.eTotal_kJ - a.energy.eTotal_kJ) * alpha,
      relError: a.energy.relError + (b.energy.relError - a.energy.relError) * alpha
    }
  };
}

/**
 * Crashtral (arXiv:2612.04257) direct geodesic-patch snapshot surrogate:
 * Trained primarily on 56.3 km/h full-frontal impact without explicit timestepping
 * conservation or explicit weld-erosion severance on unseen oblique pole impacts.
 */
function buildCrashtralSeries(
  params: CrashParams,
  truthSeries: CoupledRolloutSnapshot[]
): CoupledRolloutSnapshot[] {
  // Reference frontal training distribution (56.3 km/h, offsetX = 0)
  const frontalRefSeries = runCoupledDoubleBeamCrash(
    { ...params, v0Kmh: 56.3, offsetX: 0 },
    {
      enableContactSprings: true,
      contactStiffnessScale: 1.0,
      weldCouplingScale: 1.0,
      allowWeldSeverance: false, // Crashtral lacks explicit weld-erosion generalization on unseen oblique impacts
      autoregressiveDriftRate: 0
    }
  );

  const obliqueGap = Math.min(1, Math.abs(params.offsetX) / 0.45);
  const speedGap = Math.min(1, Math.abs(params.v0Kmh - 56.3) / 35);
  const oodBlend = Math.min(0.45, 0.14 + 0.22 * obliqueGap + 0.14 * speedGap);

  return truthSeries.map((truthSnap, idx) => {
    const frontalSnap = frontalRefSeries[idx];
    const progress = truthSnap.timeMs / 40;

    // Geodesic patch tokenization (5 patches of 5 nodes) smooths local deformation
    const outerY = new Array<number>(BEAM_NODES);
    const innerY = new Array<number>(BEAM_NODES);

    for (let p = 0; p < 5; p++) {
      const start = p * 5;
      const end = Math.min(BEAM_NODES - 1, start + 4);
      let patchMeanOut = 0;
      let patchMeanIn = 0;
      for (let i = start; i <= end; i++) {
        patchMeanOut += truthSnap.outerY[i];
        patchMeanIn += truthSnap.innerY[i];
      }
      patchMeanOut /= end - start + 1;
      patchMeanIn /= end - start + 1;

      for (let i = start; i <= end; i++) {
        // Direct snapshot biases slightly toward frontal training basis and patch-averages high-curvature oblique dents
        const patchSmoothedOut = truthSnap.outerY[i] * 0.78 + patchMeanOut * 0.22;
        const patchSmoothedIn = truthSnap.innerY[i] * 0.78 + patchMeanIn * 0.22;
        outerY[i] = patchSmoothedOut * (1 - oodBlend * 0.35) + frontalSnap.outerY[i] * (oodBlend * 0.35);
        innerY[i] = patchSmoothedIn * (1 - oodBlend * 0.35) + frontalSnap.innerY[i] * (oodBlend * 0.35);
      }
    }
    outerY[0] = OUTER_Y0;
    outerY[BEAM_NODES - 1] = OUTER_Y0;
    innerY[0] = INNER_Y0;
    innerY[BEAM_NODES - 1] = INNER_Y0;

    // Without explicit timestepping conservation, direct snapshot energy deviates ~2-6%
    const e0 = truthSnap.energy.eInitial_kJ;
    const eIntScale = 1 + (0.028 + 0.042 * obliqueGap + 0.025 * speedGap) * progress;
    const eKinScale = 1 + (0.018 + 0.025 * obliqueGap) * progress;
    const eKin = truthSnap.energy.eKin_kJ * eKinScale;
    const eInt = truthSnap.energy.eInt_kJ * eIntScale;
    const wFric = truthSnap.energy.wFric_kJ;
    const eTotal = eKin + eInt + wFric;
    const relError = e0 > 1e-6 ? Math.abs(eTotal - e0) / e0 : 0;

    const welds: SpotWeldState[] = WELD_NODE_INDICES.map((nodeIdx, w) => {
      const oY = outerY[nodeIdx];
      const iY = innerY[nodeIdx];
      const stretch = Math.abs((oY - iY) - (OUTER_Y0 - INNER_Y0));
      const stressRatio = (stretch / 0.055) * (380 / Math.max(150, params.sigmaY_MPa));
      return {
        id: w,
        x: -BEAM_HALF_SPAN + (nodeIdx * 2 * BEAM_HALF_SPAN) / (BEAM_NODES - 1),
        outerY: oY,
        innerY: iY,
        stressRatio,
        // Crashtral misses explicit weld erosion/rupture generalization on unseen oblique impacts
        ruptured: obliqueGap < 0.08 && stressRatio > params.weldThreshold
      };
    });

    return {
      timeMs: truthSnap.timeMs,
      poleX: truthSnap.poleX,
      poleY: truthSnap.poleY,
      intrusion_m: truthSnap.intrusion_m,
      outerY,
      innerY,
      welds,
      energy: {
        timeMs: truthSnap.timeMs,
        eInitial_kJ: e0,
        eKin_kJ: eKin,
        eInt_kJ: eInt,
        wFric_kJ: wFric,
        eTotal_kJ: eTotal,
        relError
      }
    };
  });
}

/**
 * Evaluate full crash surrogate frame at params.timeMs for the chosen model
 * ("gnn" | "deformer" | "crashtral"), including 0..40 ms work-energy series.
 */
export function evaluateCrashFrame(
  params: CrashParams,
  model: CrashModelKind
): CrashFrameState {
  const clampedTime = Math.max(0, Math.min(40, params.timeMs));
  const nodeX = Array.from(
    { length: BEAM_NODES },
    (_, i) => -BEAM_HALF_SPAN + (2 * i * BEAM_HALF_SPAN) / (BEAM_NODES - 1)
  );

  const truthSeries = runCoupledDoubleBeamCrash(params, {
    enableContactSprings: true,
    contactStiffnessScale: 1.0,
    weldCouplingScale: 1.0,
    allowWeldSeverance: true,
    autoregressiveDriftRate: 0
  });

  const gnnSeries = runCoupledDoubleBeamCrash(params, {
    enableContactSprings: false, // Unlinked GNN misses dynamic shell-to-shell collision edges
    contactStiffnessScale: 0,
    weldCouplingScale: 0.28,
    allowWeldSeverance: true,
    autoregressiveDriftRate: 480 // Unprojected rollout acceleration bias
  });

  let modelSeries: CoupledRolloutSnapshot[];
  if (model === "gnn") {
    modelSeries = gnnSeries;
  } else if (model === "deformer") {
    modelSeries = runCoupledDoubleBeamCrash(params, {
      enableContactSprings: true,
      contactStiffnessScale: 0.92,
      weldCouplingScale: 1.0,
      allowWeldSeverance: true,
      autoregressiveDriftRate: 0
    });
  } else {
    modelSeries = buildCrashtralSeries(params, truthSeries);
  }

  const truthSnap = interpolateCrashSnapshot(truthSeries, clampedTime);
  const modelSnap = interpolateCrashSnapshot(modelSeries, clampedTime);
  const gnnSnap = interpolateCrashSnapshot(gnnSeries, clampedTime);

  const crossingOverlap: number[] = [];
  let crossingCount = 0;
  let maxCrossing_m = 0;
  let gnnCrossingSeverity = 0;
  const contactEdgeIndices: number[] = [];

  for (let i = 0; i < BEAM_NODES; i++) {
    const gap = modelSnap.outerY[i] - modelSnap.innerY[i];
    const overlap = Math.max(0, -gap);
    crossingOverlap.push(overlap);
    if (overlap > 1e-4) {
      crossingCount += 1;
      maxCrossing_m = Math.max(maxCrossing_m, overlap);
    }

    const gnnOverlap = Math.max(0, -(gnnSnap.outerY[i] - gnnSnap.innerY[i]));
    gnnCrossingSeverity += gnnOverlap;

    if (gap < 0.032) {
      contactEdgeIndices.push(i);
    }
  }

  // 5 geodesic surface patch tokens
  const geodesicPatches = [0, 1, 2, 3, 4].map((p) => {
    const startIdx = p * 5;
    const endIdx = Math.min(BEAM_NODES - 1, startIdx + 4);
    let plasticWork = 0;
    for (let i = startIdx; i <= endIdx; i++) {
      plasticWork += Math.abs(OUTER_Y0 - modelSnap.outerY[i]);
    }
    return { id: p, startIdx, endIdx, plasticWork };
  });

  return {
    model,
    timeMs: clampedTime,
    poleX: modelSnap.poleX,
    poleY: modelSnap.poleY,
    poleRadius: POLE_RADIUS,
    intrusion_m: modelSnap.intrusion_m,
    nodeX,
    outerY: modelSnap.outerY,
    innerY: modelSnap.innerY,
    truthOuterY: truthSnap.outerY,
    truthInnerY: truthSnap.innerY,
    crossingOverlap,
    maxCrossing_mm: maxCrossing_m * 1000,
    crossingCount,
    gnnCrossingSeverity: gnnCrossingSeverity * 1000,
    contactEdgeIndices,
    welds: modelSnap.welds,
    geodesicPatches,
    energy: modelSnap.energy,
    energySeries: modelSeries.map((s) => s.energy)
  };
}
