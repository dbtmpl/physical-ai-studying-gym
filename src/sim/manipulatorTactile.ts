/**
 * Pure simulation & mathematical solvers for Pillar 5 (Labs 5.4 & 5.5):
 *   5.4 2-Link Manipulator Lagrangian Dynamics (RK4), Computed-Torque Control,
 *       Yoshikawa Manipulability Ellipsoids, Damped Least-Squares IK & 3-Link Null-Space
 *   5.5 Hertzian Sphere-on-Elastomer Contact, Cattaneo-Mindlin Partial Slip,
 *       RGB Photometric-Stereo GelSight/DIGIT Tactile Imaging & Stribeck Motor Current Observer
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat2x2 = [[number, number], [number, number]];
export type Mat2x3 = [[number, number, number], [number, number, number]];
export type Mat3x2 = [[number, number], [number, number], [number, number]];
export type Mat3x3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number]
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/** Deterministic seeded PRNG (Mulberry32) for reproducible micro-noise/texture. */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Wrap angle smoothly into (-pi, pi]. */
export function wrapAngle(rad: number): number {
  let a = (rad + Math.PI) % (2 * Math.PI);
  if (a < 0) a += 2 * Math.PI;
  return a - Math.PI;
}

/** Solve 2x2 linear system A x = b; returns null if singular. */
function solve2x2(A: Mat2x2, b: Vec2): Vec2 | null {
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  if (Math.abs(det) < 1e-14) return null;
  const invDet = 1 / det;
  return [
    (A[1][1] * b[0] - A[0][1] * b[1]) * invDet,
    (-A[1][0] * b[0] + A[0][0] * b[1]) * invDet
  ];
}

/* ============================================================================
 * LAB 5.4 — 2-Link Manipulator Dynamics, Manipulability, DLS IK & 3-Link Null-Space
 * ============================================================================ */

export interface TwoLinkParams {
  m1: number;
  m2: number;
  l1: number;
  l2: number;
  lc1: number;
  lc2: number;
  I1: number;
  I2: number;
  g: number;
}

/**
 * Standard textbook 2-link planar manipulator parameters (SI units).
 * q1 = 0 points along +x, positive angles CCW, gravity acts in -y.
 */
export const DEFAULT_TWO_LINK_PARAMS: TwoLinkParams = {
  m1: 2.0,
  m2: 1.5,
  l1: 0.45,
  l2: 0.38,
  lc1: 0.225,
  lc2: 0.19,
  I1: 0.035,
  I2: 0.018,
  g: 9.81
};

export interface TwoLinkState {
  q1: number;
  q2: number;
  qd1: number;
  qd2: number;
}

export interface TwoLinkFkResult {
  elbowX: number;
  elbowY: number;
  x: number;
  y: number;
  com1X: number;
  com1Y: number;
  com2X: number;
  com2Y: number;
}

/** Forward kinematics for the 2-link planar manipulator (joints + link COMs). */
export function computeTwoLinkFk(
  q1: number,
  q2: number,
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS
): TwoLinkFkResult {
  const c1 = Math.cos(q1);
  const s1 = Math.sin(q1);
  const c12 = Math.cos(q1 + q2);
  const s12 = Math.sin(q1 + q2);

  const elbowX = params.l1 * c1;
  const elbowY = params.l1 * s1;
  const x = elbowX + params.l2 * c12;
  const y = elbowY + params.l2 * s12;

  return {
    elbowX,
    elbowY,
    x,
    y,
    com1X: params.lc1 * c1,
    com1Y: params.lc1 * s1,
    com2X: elbowX + params.lc2 * c12,
    com2Y: elbowY + params.lc2 * s12
  };
}

export interface TwoLinkMatrices {
  M: Mat2x2;
  C: Mat2x2;
  Cqd: Vec2;
  g: Vec2;
  bias: Vec2;
  J: Mat2x2;
  dM: Mat2x2;
  skewDiff: Mat2x2;
  kineticEnergy: number;
  potentialEnergy: number;
  totalEnergy: number;
}

/**
 * Exact Euler-Lagrange manipulator matrices M(q), C(q, qd), g(q), and Jacobian J(q).
 * Matches MuJoCo planar 2-link rigid-body dynamics (mj_fullM, qfrc_bias, mj_jac)
 * and satisfies strict skew-symmetry of (dM/dt - 2 C).
 */
export function computeTwoLinkMatrices(
  q1: number,
  q2: number,
  qd1: number,
  qd2: number,
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS
): TwoLinkMatrices {
  const { m1, m2, l1, l2, lc1, lc2, I1, I2, g } = params;

  const c2 = Math.cos(q2);
  const s2 = Math.sin(q2);
  const c1 = Math.cos(q1);
  const s1 = Math.sin(q1);
  const c12 = Math.cos(q1 + q2);
  const s12 = Math.sin(q1 + q2);

  const M11 = I1 + I2 + m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2 * l1 * lc2 * c2);
  const M12 = I2 + m2 * (lc2 * lc2 + l1 * lc2 * c2);
  const M22 = I2 + m2 * lc2 * lc2;
  const M: Mat2x2 = [
    [M11, M12],
    [M12, M22]
  ];

  // Christoffel Coriolis parameterization guaranteeing dM/dt - 2C skew-symmetric
  const h = -m2 * l1 * lc2 * s2;
  const C11 = h * qd2;
  const C12 = h * (qd1 + qd2);
  const C21 = -h * qd1;
  const C22 = 0;
  const C: Mat2x2 = [
    [C11, C12],
    [C21, C22]
  ];

  const Cqd: Vec2 = [C11 * qd1 + C12 * qd2, C21 * qd1 + C22 * qd2];

  const g1 = (m1 * lc1 + m2 * l1) * g * c1 + m2 * lc2 * g * c12;
  const g2 = m2 * lc2 * g * c12;
  const gVec: Vec2 = [g1, g2];

  const bias: Vec2 = [Cqd[0] + g1, Cqd[1] + g2];

  const J: Mat2x2 = [
    [-l1 * s1 - l2 * s12, -l2 * s12],
    [l1 * c1 + l2 * c12, l2 * c12]
  ];

  // Time derivative of M(q): d/dt(cos q2) = -sin(q2) * qd2
  const dM11 = 2 * h * qd2;
  const dM12 = h * qd2;
  const dM: Mat2x2 = [
    [dM11, dM12],
    [dM12, 0]
  ];

  const skewDiff: Mat2x2 = [
    [dM[0][0] - 2 * C[0][0], dM[0][1] - 2 * C[0][1]],
    [dM[1][0] - 2 * C[1][0], dM[1][1] - 2 * C[1][1]]
  ];

  const kineticEnergy =
    0.5 * (M11 * qd1 * qd1 + 2 * M12 * qd1 * qd2 + M22 * qd2 * qd2);
  const potentialEnergy = m1 * g * lc1 * s1 + m2 * g * (l1 * s1 + lc2 * s12);

  return {
    M,
    C,
    Cqd,
    g: gVec,
    bias,
    J,
    dM,
    skewDiff,
    kineticEnergy,
    potentialEnergy,
    totalEnergy: kineticEnergy + potentialEnergy
  };
}

/**
 * Compute joint accelerations qdd = M(q)^{-1} (tau + J^T F_ext - C qd - g(q)).
 */
export function computeTwoLinkAcceleration(
  state: TwoLinkState,
  tau: Vec2,
  fExt: Vec2 = [0, 0],
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS,
  jointDamping = 0
): Vec2 {
  const { M, bias, J } = computeTwoLinkMatrices(
    state.q1,
    state.q2,
    state.qd1,
    state.qd2,
    params
  );
  // tau_ext = J^T F_ext
  const tauExt1 = J[0][0] * fExt[0] + J[1][0] * fExt[1];
  const tauExt2 = J[0][1] * fExt[0] + J[1][1] * fExt[1];

  const rhs: Vec2 = [
    tau[0] + tauExt1 - bias[0] - jointDamping * state.qd1,
    tau[1] + tauExt2 - bias[1] - jointDamping * state.qd2
  ];
  const qdd = solve2x2(M, rhs);
  return qdd ?? [0, 0];
}

export interface TwoLinkStepResult extends TwoLinkState {
  kineticEnergy: number;
  potentialEnergy: number;
  totalEnergy: number;
}

export type TorqueInput = Vec2 | ((s: TwoLinkState) => Vec2);

/**
 * Integrate 2-link manipulator equations over dt using classical 4th-order Runge-Kutta (RK4).
 */
export function stepTwoLinkRk4(
  state: TwoLinkState,
  dt: number,
  tau: TorqueInput = [0, 0],
  fExt: Vec2 = [0, 0],
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS,
  substeps = 8,
  jointDamping = 0
): TwoLinkStepResult {
  const steps = Math.max(1, Math.round(substeps));
  const h = dt / steps;
  let s: TwoLinkState = { ...state };

  const evalTau = (st: TwoLinkState): Vec2 => (typeof tau === "function" ? tau(st) : tau);

  const deriv = (st: TwoLinkState): [number, number, number, number] => {
    const t = evalTau(st);
    const [qdd1, qdd2] = computeTwoLinkAcceleration(st, t, fExt, params, jointDamping);
    return [st.qd1, st.qd2, qdd1, qdd2];
  };

  for (let i = 0; i < steps; i++) {
    const k1 = deriv(s);
    const s2: TwoLinkState = {
      q1: s.q1 + 0.5 * h * k1[0],
      q2: s.q2 + 0.5 * h * k1[1],
      qd1: s.qd1 + 0.5 * h * k1[2],
      qd2: s.qd2 + 0.5 * h * k1[3]
    };
    const k2 = deriv(s2);
    const s3: TwoLinkState = {
      q1: s.q1 + 0.5 * h * k2[0],
      q2: s.q2 + 0.5 * h * k2[1],
      qd1: s.qd1 + 0.5 * h * k2[2],
      qd2: s.qd2 + 0.5 * h * k2[3]
    };
    const k3 = deriv(s3);
    const s4: TwoLinkState = {
      q1: s.q1 + h * k3[0],
      q2: s.q2 + h * k3[1],
      qd1: s.qd1 + h * k3[2],
      qd2: s.qd2 + h * k3[3]
    };
    const k4 = deriv(s4);

    s = {
      q1: s.q1 + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      q2: s.q2 + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
      qd1: s.qd1 + (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
      qd2: s.qd2 + (h / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
    };
  }

  const mats = computeTwoLinkMatrices(s.q1, s.q2, s.qd1, s.qd2, params);
  return {
    ...s,
    kineticEnergy: mats.kineticEnergy,
    potentialEnergy: mats.potentialEnergy,
    totalEnergy: mats.totalEnergy
  };
}

export interface ComputedTorqueAblation {
  useGravityComp: boolean;
  useCoriolisComp: boolean;
  useOffDiagM12: boolean;
}

export interface ComputedTorqueOutput {
  tau: Vec2;
  tauFeedforward: Vec2;
  tauFeedback: Vec2;
}

/**
 * Inverse-dynamics (computed-torque) controller with toggleable model compensation terms:
 *   tau = M_hat(q) (qdd_d + Kp e + Kd edot) + C_hat(q, qd) qd + g_hat(q)
 */
export function computeComputedTorqueControl(
  state: TwoLinkState,
  targetQ: Vec2,
  targetQd: Vec2 = [0, 0],
  targetQdd: Vec2 = [0, 0],
  kp = 64,
  kd = 16,
  ablation: ComputedTorqueAblation = {
    useGravityComp: true,
    useCoriolisComp: true,
    useOffDiagM12: true
  },
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS,
  torqueLimit = 90
): ComputedTorqueOutput {
  const mats = computeTwoLinkMatrices(state.q1, state.q2, state.qd1, state.qd2, params);
  const e1 = wrapAngle(targetQ[0] - state.q1);
  const e2 = wrapAngle(targetQ[1] - state.q2);
  const ed1 = targetQd[0] - state.qd1;
  const ed2 = targetQd[1] - state.qd2;

  const v1 = targetQdd[0] + kp * e1 + kd * ed1;
  const v2 = targetQdd[1] + kp * e2 + kd * ed2;

  const m12Hat = ablation.useOffDiagM12 ? mats.M[0][1] : 0;
  const fb1 = mats.M[0][0] * v1 + m12Hat * v2;
  const fb2 = m12Hat * v1 + mats.M[1][1] * v2;

  const ff1 =
    (ablation.useCoriolisComp ? mats.Cqd[0] : 0) + (ablation.useGravityComp ? mats.g[0] : 0);
  const ff2 =
    (ablation.useCoriolisComp ? mats.Cqd[1] : 0) + (ablation.useGravityComp ? mats.g[1] : 0);

  return {
    tau: [
      clamp(fb1 + ff1, -torqueLimit, torqueLimit),
      clamp(fb2 + ff2, -torqueLimit, torqueLimit)
    ],
    tauFeedforward: [ff1, ff2],
    tauFeedback: [fb1, fb2]
  };
}

export interface ManipulabilityResult {
  sigma1: number;
  sigma2: number;
  forceAxis1: number;
  forceAxis2: number;
  principalAngleRad: number;
  yoshikawaIndex: number;
  conditionNumber: number;
  detJ: number;
}

/**
 * Exact 2x2 SVD of J(q) giving Yoshikawa velocity (J J^T) & force ((J J^T)^{-1}) ellipsoids.
 */
export function computeManipulability2Link(
  q1: number,
  q2: number,
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS
): ManipulabilityResult {
  const { J } = computeTwoLinkMatrices(q1, q2, 0, 0, params);
  const a = J[0][0] * J[0][0] + J[0][1] * J[0][1];
  const b = J[0][0] * J[1][0] + J[0][1] * J[1][1];
  const d = J[1][0] * J[1][0] + J[1][1] * J[1][1];

  const halfTrace = 0.5 * (a + d);
  const diff = 0.5 * (a - d);
  const rad = Math.hypot(diff, b);

  const lam1 = Math.max(0, halfTrace + rad);
  const lam2 = Math.max(0, halfTrace - rad);
  const sigma1 = Math.sqrt(lam1);
  const sigma2 = Math.sqrt(lam2);

  const principalAngleRad = Math.abs(diff) < 1e-12 && Math.abs(b) < 1e-12 ? 0 : 0.5 * Math.atan2(2 * b, a - d);
  const detJ = J[0][0] * J[1][1] - J[0][1] * J[1][0];
  const yoshikawaIndex = sigma1 * sigma2;
  const conditionNumber = sigma1 / Math.max(sigma2, 1e-9);

  return {
    sigma1,
    sigma2,
    forceAxis1: 1 / Math.max(sigma1, 1e-4),
    forceAxis2: 1 / Math.max(sigma2, 1e-4),
    principalAngleRad,
    yoshikawaIndex,
    conditionNumber,
    detJ
  };
}

export interface DlsIkResult {
  q1: number;
  q2: number;
  x: number;
  y: number;
  errorNorm: number;
  dqDls: Vec2;
  dqDlsNorm: number;
  dqExactInv: Vec2 | null;
  dqExactInvNorm: number;
  detJ: number;
  sigmaMin: number;
  converged: boolean;
}

/**
 * Compare exact J^{-1} velocity step (which blows up as q2 -> 0) against
 * Damped Least-Squares IK: dq = J^T (J J^T + lambda^2 I)^{-1} e,
 * and iteratively advance (q1, q2) toward (targetX, targetY).
 */
export function solveDlsIk2Link(
  q1Init: number,
  q2Init: number,
  targetX: number,
  targetY: number,
  lambda = 0.08,
  params: TwoLinkParams = DEFAULT_TWO_LINK_PARAMS,
  maxIter = 18,
  stepAlpha = 0.55
): DlsIkResult {
  // First evaluate single-step exact J^{-1} vs DLS at the initial pose
  const fk0 = computeTwoLinkFk(q1Init, q2Init, params);
  const e0: Vec2 = [targetX - fk0.x, targetY - fk0.y];
  const mats0 = computeTwoLinkMatrices(q1Init, q2Init, 0, 0, params);
  const J0 = mats0.J;
  const detJ = J0[0][0] * J0[1][1] - J0[0][1] * J0[1][0];
  const manip0 = computeManipulability2Link(q1Init, q2Init, params);

  const dqExactInv = solve2x2(J0, e0);
  const dqExactInvNorm = dqExactInv ? Math.hypot(dqExactInv[0], dqExactInv[1]) : Number.POSITIVE_INFINITY;

  const dlsStep = (J: Mat2x2, err: Vec2, damp: number): Vec2 => {
    const l2 = damp * damp;
    const jjt: Mat2x2 = [
      [J[0][0] * J[0][0] + J[0][1] * J[0][1] + l2, J[0][0] * J[1][0] + J[0][1] * J[1][1]],
      [J[1][0] * J[0][0] + J[1][1] * J[0][1], J[1][0] * J[1][0] + J[1][1] * J[1][1] + l2]
    ];
    const w = solve2x2(jjt, err) ?? [0, 0];
    return [
      J[0][0] * w[0] + J[1][0] * w[1],
      J[0][1] * w[0] + J[1][1] * w[1]
    ];
  };

  const dqDls = dlsStep(J0, e0, lambda);
  const dqDlsNorm = Math.hypot(dqDls[0], dqDls[1]);

  let q1 = q1Init;
  let q2 = q2Init;
  let errNorm = Math.hypot(e0[0], e0[1]);

  for (let iter = 0; iter < maxIter; iter++) {
    const fk = computeTwoLinkFk(q1, q2, params);
    const err: Vec2 = [targetX - fk.x, targetY - fk.y];
    errNorm = Math.hypot(err[0], err[1]);
    if (errNorm < 1e-4) break;
    const { J } = computeTwoLinkMatrices(q1, q2, 0, 0, params);
    const dq = dlsStep(J, err, lambda);
    const stepMag = Math.hypot(dq[0], dq[1]);
    const scale = stepMag > 0.35 ? 0.35 / stepMag : stepAlpha;
    q1 = wrapAngle(q1 + dq[0] * scale);
    q2 = wrapAngle(q2 + dq[1] * scale);
  }

  const fkFinal = computeTwoLinkFk(q1, q2, params);
  const finalErr = Math.hypot(targetX - fkFinal.x, targetY - fkFinal.y);

  return {
    q1,
    q2,
    x: fkFinal.x,
    y: fkFinal.y,
    errorNorm: finalErr,
    dqDls,
    dqDlsNorm,
    dqExactInv,
    dqExactInvNorm,
    detJ,
    sigmaMin: manip0.sigma2,
    converged: finalErr < 5e-3
  };
}

export interface ThreeLinkFkResult {
  joints: [Vec2, Vec2, Vec2, Vec2];
  x: number;
  y: number;
}

export interface NullSpace3LinkResult {
  fk: ThreeLinkFkResult;
  J: Mat2x3;
  Jplus: Mat3x2;
  N: Mat3x3;
  qdNull: Vec3;
  eeVelocityFromNull: Vec2;
  eeResidualNorm: number;
  qdTask: Vec3;
}

export const DEFAULT_THREE_LINK_LENGTHS: Vec3 = [0.34, 0.28, 0.22];

/** 3-link planar forward kinematics returning joint chain [(0,0), p1, p2, p3]. */
export function computeThreeLinkFk(
  q: Vec3,
  lengths: Vec3 = DEFAULT_THREE_LINK_LENGTHS
): ThreeLinkFkResult {
  const [l1, l2, l3] = lengths;
  const a1 = q[0];
  const a12 = q[0] + q[1];
  const a123 = a12 + q[2];

  const p1: Vec2 = [l1 * Math.cos(a1), l1 * Math.sin(a1)];
  const p2: Vec2 = [p1[0] + l2 * Math.cos(a12), p1[1] + l2 * Math.sin(a12)];
  const p3: Vec2 = [p2[0] + l3 * Math.cos(a123), p2[1] + l3 * Math.sin(a123)];

  return {
    joints: [[0, 0], p1, p2, p3],
    x: p3[0],
    y: p3[1]
  };
}

/**
 * Redundant 3-link planar null-space projection:
 *   N = I_3 - J^+ J,   qd_null = N qd_0
 * where J qd_null = 0 (end-effector stays pinned on target while internal posture moves).
 */
export function computeNullSpace3Link(
  q: Vec3,
  qd0: Vec3,
  lengths: Vec3 = DEFAULT_THREE_LINK_LENGTHS,
  targetTaskVel: Vec2 = [0, 0],
  damping = 0
): NullSpace3LinkResult {
  const [l1, l2, l3] = lengths;
  const a1 = q[0];
  const a12 = q[0] + q[1];
  const a123 = a12 + q[2];

  const s1 = Math.sin(a1);
  const c1 = Math.cos(a1);
  const s12 = Math.sin(a12);
  const c12 = Math.cos(a12);
  const s123 = Math.sin(a123);
  const c123 = Math.cos(a123);

  const j02 = -l3 * s123;
  const j01 = -l2 * s12 + j02;
  const j00 = -l1 * s1 + j01;

  const j12 = l3 * c123;
  const j11 = l2 * c12 + j12;
  const j10 = l1 * c1 + j11;

  const J: Mat2x3 = [
    [j00, j01, j02],
    [j10, j11, j12]
  ];

  // Gram matrix G = J J^T + damping^2 I_2
  const lam2 = damping * damping;
  const g00 = J[0][0] * J[0][0] + J[0][1] * J[0][1] + J[0][2] * J[0][2] + lam2;
  const g01 = J[0][0] * J[1][0] + J[0][1] * J[1][1] + J[0][2] * J[1][2];
  const g11 = J[1][0] * J[1][0] + J[1][1] * J[1][1] + J[1][2] * J[1][2] + lam2;
  const detG = g00 * g11 - g01 * g01;

  // Fallback regularization only if literally singular
  const reg = detG < 1e-14 ? 1e-6 : 0;
  const invDet = 1 / ((g00 + reg) * (g11 + reg) - g01 * g01);
  const invG: Mat2x2 = [
    [(g11 + reg) * invDet, -g01 * invDet],
    [-g01 * invDet, (g00 + reg) * invDet]
  ];

  // J^+ = J^T (J J^T)^{-1} in R^{3x2}
  const Jplus: Mat3x2 = [
    [
      J[0][0] * invG[0][0] + J[1][0] * invG[1][0],
      J[0][0] * invG[0][1] + J[1][0] * invG[1][1]
    ],
    [
      J[0][1] * invG[0][0] + J[1][1] * invG[1][0],
      J[0][1] * invG[0][1] + J[1][1] * invG[1][1]
    ],
    [
      J[0][2] * invG[0][0] + J[1][2] * invG[1][0],
      J[0][2] * invG[0][1] + J[1][2] * invG[1][1]
    ]
  ];

  // N = I_3 - J^+ J
  const N: Mat3x3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const jpJ = Jplus[i][0] * J[0][j] + Jplus[i][1] * J[1][j];
      N[i][j] = (i === j ? 1 : 0) - jpJ;
    }
  }

  const qdNull: Vec3 = [
    N[0][0] * qd0[0] + N[0][1] * qd0[1] + N[0][2] * qd0[2],
    N[1][0] * qd0[0] + N[1][1] * qd0[1] + N[1][2] * qd0[2],
    N[2][0] * qd0[0] + N[2][1] * qd0[1] + N[2][2] * qd0[2]
  ];

  const eeVelocityFromNull: Vec2 = [
    J[0][0] * qdNull[0] + J[0][1] * qdNull[1] + J[0][2] * qdNull[2],
    J[1][0] * qdNull[0] + J[1][1] * qdNull[1] + J[1][2] * qdNull[2]
  ];
  const eeResidualNorm = Math.hypot(eeVelocityFromNull[0], eeVelocityFromNull[1]);

  const qdTask: Vec3 = [
    Jplus[0][0] * targetTaskVel[0] + Jplus[0][1] * targetTaskVel[1],
    Jplus[1][0] * targetTaskVel[0] + Jplus[1][1] * targetTaskVel[1],
    Jplus[2][0] * targetTaskVel[0] + Jplus[2][1] * targetTaskVel[1]
  ];

  return {
    fk: computeThreeLinkFk(q, lengths),
    J,
    Jplus,
    N,
    qdNull,
    eeVelocityFromNull,
    eeResidualNorm,
    qdTask
  };
}

/* ============================================================================
 * LAB 5.5 — Hertzian Contact, Cattaneo-Mindlin Partial Slip & Visuotactile GelSight
 * ============================================================================ */

export interface HertzContactInput {
  normalForceN: number;
  radiusM: number;
  effectiveModulusPa: number;
}

export interface HertzContactResult {
  normalForceN: number;
  radiusM: number;
  effectiveModulusPa: number;
  contactRadiusM: number;
  contactRadiusMm: number;
  indentationDepthM: number;
  indentationDepthMm: number;
  peakPressurePa: number;
  peakPressureKpa: number;
  meanPressurePa: number;
  pressureAt: (rM: number) => number;
  surfaceHeightAt: (rM: number) => number;
  surfaceSlopeAt: (rM: number) => number;
}

export const DEFAULT_TACTILE_INDENTER_RADIUS_M = 0.014; // 14 mm spherical probe
export const DEFAULT_ELASTOMER_MODULUS_PA = 420_000; // 420 kPa silicone gel

/**
 * Exact Hertzian frictionless sphere-on-elastic-half-space contact:
 *   a = (3 F_n R / (4 E*))^(1/3)
 *   p_0 = 3 F_n / (2 pi a^2)
 *   p(r) = p_0 sqrt(max(0, 1 - r^2 / a^2))
 */
export function computeHertzContact(input: HertzContactInput): HertzContactResult {
  const fn = Math.max(0, input.normalForceN);
  const R = Math.max(1e-5, input.radiusM);
  const E = Math.max(1e2, input.effectiveModulusPa);

  const a = fn > 0 ? Math.cbrt((3 * fn * R) / (4 * E)) : 0;
  const delta = R > 0 ? (a * a) / R : 0;
  const p0 = a > 1e-12 ? (3 * fn) / (2 * Math.PI * a * a) : 0;
  const pMean = (2 / 3) * p0;

  const pressureAt = (rM: number): number => {
    if (a <= 1e-12) return 0;
    const ratio = Math.abs(rM) / a;
    if (ratio >= 1) return 0;
    return p0 * Math.sqrt(1 - ratio * ratio);
  };

  // Exact C^1 Boussinesq/Hertzian half-space vertical deflection z(r) <= 0
  const surfaceHeightAt = (rM: number): number => {
    if (a <= 1e-12) return 0;
    const r = Math.abs(rM);
    if (r <= a) {
      return -delta + (r * r) / (2 * R);
    }
    const x = r / a;
    const invX = Math.min(1, 1 / x);
    const f = (2 - x * x) * Math.asin(invX) + Math.sqrt(Math.max(0, x * x - 1));
    return -((a * a) / (Math.PI * R)) * f;
  };

  // Exact radial derivative dz/dr
  const surfaceSlopeAt = (rM: number): number => {
    if (a <= 1e-12) return 0;
    const r = Math.abs(rM);
    if (r <= a) {
      return r / R;
    }
    const x = r / a;
    const invX = Math.min(1, 1 / x);
    const dfdx = -2 * x * Math.asin(invX) + (2 * Math.sqrt(Math.max(0, x * x - 1))) / x;
    return -((a * a) / (Math.PI * R)) * (dfdx / a);
  };

  return {
    normalForceN: fn,
    radiusM: R,
    effectiveModulusPa: E,
    contactRadiusM: a,
    contactRadiusMm: a * 1000,
    indentationDepthM: delta,
    indentationDepthMm: delta * 1000,
    peakPressurePa: p0,
    peakPressureKpa: p0 / 1000,
    meanPressurePa: pMean,
    pressureAt,
    surfaceHeightAt,
    surfaceSlopeAt
  };
}

export interface CattaneoMindlinInput {
  normalForceN: number;
  tangentialForceN: number;
  frictionMu: number;
  contactRadiusM: number;
  peakPressurePa?: number;
}

export type SlipRegime = "no-contact" | "pure-stick" | "incipient-slip" | "gross-slip";

export interface CattaneoMindlinResult {
  contactRadiusM: number;
  stickRadiusM: number;
  stickRadiusMm: number;
  stickRatio: number;
  slipRingAreaFraction: number;
  maxStaticFrictionN: number;
  tractionUtilization: number;
  grossSlip: boolean;
  incipientSlip: boolean;
  regime: SlipRegime;
  shearTractionAt: (rM: number) => number;
}

/**
 * Exact Cattaneo-Mindlin tangential partial-slip contact law:
 *   c = a * (max(0, 1 - |F_t| / (mu F_n)))^(1/3)
 * Outer annulus c < r <= a experiences micro-slip; c -> 0 at gross slip.
 */
export function computeCattaneoMindlin(input: CattaneoMindlinInput): CattaneoMindlinResult {
  const fn = Math.max(0, input.normalForceN);
  const ftAbs = Math.abs(input.tangentialForceN);
  const mu = Math.max(1e-4, input.frictionMu);
  const a = Math.max(0, input.contactRadiusM);
  const ftMax = mu * fn;

  if (fn <= 1e-9 || a <= 1e-12) {
    return {
      contactRadiusM: a,
      stickRadiusM: 0,
      stickRadiusMm: 0,
      stickRatio: 0,
      slipRingAreaFraction: 0,
      maxStaticFrictionN: ftMax,
      tractionUtilization: ftAbs > 0 ? 1 : 0,
      grossSlip: ftAbs > 0,
      incipientSlip: false,
      regime: "no-contact",
      shearTractionAt: () => 0
    };
  }

  const ratio = ftAbs / Math.max(ftMax, 1e-12);
  const grossSlip = ratio >= 1 - 1e-9;
  const stickRatio = grossSlip ? 0 : Math.cbrt(Math.max(0, 1 - ratio));
  const c = a * stickRatio;
  const slipRingAreaFraction = 1 - stickRatio * stickRatio;
  const incipientSlip = !grossSlip && slipRingAreaFraction >= 0.12;

  let regime: SlipRegime = "pure-stick";
  if (grossSlip) regime = "gross-slip";
  else if (slipRingAreaFraction > 0.03) regime = "incipient-slip";

  const p0 = input.peakPressurePa ?? (3 * fn) / (2 * Math.PI * a * a);
  const signFt = input.tangentialForceN >= 0 ? 1 : -1;

  const shearTractionAt = (rM: number): number => {
    const r = Math.abs(rM);
    if (r >= a) return 0;
    const hertzTerm = Math.sqrt(Math.max(0, 1 - (r * r) / (a * a)));
    if (c <= 1e-12 || r >= c) {
      return signFt * mu * p0 * hertzTerm;
    }
    const coreTerm = stickRatio * Math.sqrt(Math.max(0, 1 - (r * r) / (c * c)));
    return signFt * mu * p0 * (hertzTerm - coreTerm);
  };

  return {
    contactRadiusM: a,
    stickRadiusM: c,
    stickRadiusMm: c * 1000,
    stickRatio,
    slipRingAreaFraction,
    maxStaticFrictionN: ftMax,
    tractionUtilization: ratio,
    grossSlip,
    incipientSlip,
    regime,
    shearTractionAt
  };
}

export interface GelSightSampleGrid {
  size: number;
  padHalfWidthMm: number;
  rgbPixels: Uint8ClampedArray;
  markers: {
    xMm: number;
    yMm: number;
    dxMm: number;
    dyMm: number;
    inContact: boolean;
    inStickCore: boolean;
    inSlipRing: boolean;
    slipMagMm: number;
  }[];
}

/**
 * Compute 3-directional RGB photometric-stereo GelSight/DIGIT tactile image
 * directly from exact Hertzian surface normals lit by 120-deg R/G/B LEDs,
 * plus an 8x8 shear-marker displacement vector field.
 */
export function computeGelSightImageAndMarkers(
  hertz: HertzContactResult,
  cm: CattaneoMindlinResult,
  tangentialForceN: number,
  gridSize = 48,
  padHalfWidthMm = 10.5
): GelSightSampleGrid {
  const rgbPixels = new Uint8ClampedArray(gridSize * gridSize * 4);
  const sinTilt = Math.sin((58 * Math.PI) / 180);
  const cosTilt = Math.cos((58 * Math.PI) / 180);

  // 120-degree spaced RGB LED unit vectors
  const leds: [number, number, number][] = [
    [Math.cos(0) * sinTilt, Math.sin(0) * sinTilt, cosTilt],
    [Math.cos((2 * Math.PI) / 3) * sinTilt, Math.sin((2 * Math.PI) / 3) * sinTilt, cosTilt],
    [Math.cos((4 * Math.PI) / 3) * sinTilt, Math.sin((4 * Math.PI) / 3) * sinTilt, cosTilt]
  ];

  // Subtle deterministic elastomer micro-grain
  const rng = createSeededRng(55017);
  const grain = new Float32Array(gridSize * gridSize);
  for (let i = 0; i < grain.length; i++) {
    grain[i] = (rng() - 0.5) * 0.025;
  }

  for (let py = 0; py < gridSize; py++) {
    const yMm = ((py + 0.5) / gridSize - 0.5) * 2 * padHalfWidthMm;
    const yM = yMm / 1000;
    for (let px = 0; px < gridSize; px++) {
      const xMm = ((px + 0.5) / gridSize - 0.5) * 2 * padHalfWidthMm;
      const xM = xMm / 1000;
      const rM = Math.hypot(xM, yM);

      let nx = 0;
      let ny = 0;
      let nz = 1;
      if (rM > 1e-8) {
        const dzdr = hertz.surfaceSlopeAt(rM);
        // Surface is z(r); normal proportional to (-dz/dx, -dz/dy, 1)
        const gx = dzdr * (xM / rM);
        const gy = dzdr * (yM / rM);
        const invLen = 1 / Math.sqrt(gx * gx + gy * gy + 1);
        nx = -gx * invLen;
        ny = -gy * invLen;
        nz = invLen;
      }

      const idx = py * gridSize + px;
      const gShift = grain[idx];
      const channels = [0, 0, 0];
      for (let c = 0; c < 3; c++) {
        const l = leds[c];
        const diff = Math.max(0, nx * l[0] + ny * l[1] + nz * l[2]);
        // Half-vector with camera view (0, 0, 1)
        const hx = l[0];
        const hy = l[1];
        const hz = l[2] + 1;
        const hLen = Math.hypot(hx, hy, hz);
        const spec = Math.pow(Math.max(0, (nx * hx + ny * hy + nz * hz) / hLen), 12);
        const val = 0.24 + 0.68 * diff + 0.24 * spec + gShift;
        channels[c] = clamp(Math.round(val * 255), 0, 255);
      }

      const outIdx = idx * 4;
      rgbPixels[outIdx] = channels[0];
      rgbPixels[outIdx + 1] = channels[1];
      rgbPixels[outIdx + 2] = channels[2];
      rgbPixels[outIdx + 3] = 255;
    }
  }

  // 8x8 shear-marker displacement field
  const markers: GelSightSampleGrid["markers"] = [];
  const shearScaleMm =
    hertz.contactRadiusMm > 0
      ? clamp((tangentialForceN / Math.max(cm.maxStaticFrictionN, 0.25)) * 1.15, -1.6, 1.6)
      : 0;

  for (let iy = 0; iy < 8; iy++) {
    const yMm = ((iy + 0.5) / 8 - 0.5) * 2 * (padHalfWidthMm * 0.84);
    for (let ix = 0; ix < 8; ix++) {
      const xMm = ((ix + 0.5) / 8 - 0.5) * 2 * (padHalfWidthMm * 0.84);
      const rMm = Math.hypot(xMm, yMm);
      const aMm = hertz.contactRadiusMm;
      const cMm = cm.stickRadiusMm;
      const inContact = rMm <= aMm && aMm > 0.05;
      const inStickCore = inContact && rMm <= cMm;
      const inSlipRing = inContact && !inStickCore;

      let dxMm = 0;
      let dyMm = 0;
      let slipMagMm = 0;

      if (inContact) {
        if (inStickCore) {
          // Stick core moves cohesively with tangential shear load
          dxMm = shearScaleMm;
          dyMm = 0;
        } else {
          // Outer slip annulus lags relative to rigid core, showing local slip gradient
          const ringFrac = (rMm - cMm) / Math.max(aMm - cMm, 1e-4);
          const stickCarry = cm.grossSlip ? 0.25 : 1 - 0.65 * ringFrac;
          dxMm = shearScaleMm * stickCarry;
          // Radial/azimuthal micro-slip distortion in the annulus
          const signFt = tangentialForceN >= 0 ? 1 : -1;
          dyMm = signFt * 0.22 * ringFrac * (yMm / Math.max(aMm, 1));
          slipMagMm = Math.abs(shearScaleMm) * (1 - stickCarry) + Math.abs(dyMm);
        }
      } else if (aMm > 0.05) {
        // Elastic half-space far-field shear decay outside contact circle
        const decay = Math.min(1, (aMm / Math.max(rMm, aMm)) * 0.35);
        dxMm = shearScaleMm * decay * 0.55;
      }

      markers.push({
        xMm,
        yMm,
        dxMm,
        dyMm,
        inContact,
        inStickCore,
        inSlipRing,
        slipMagMm
      });
    }
  }

  return { size: gridSize, padHalfWidthMm, rgbPixels, markers };
}

export interface ModalityComparisonResult {
  loadTorqueNm: number;
  stictionDeadbandNm: number;
  observedCurrentAmps: number;
  tactileAlert: boolean;
  tactileLabel: string;
  currentAlert: boolean;
  currentBuriedInStiction: boolean;
  currentLabel: string;
  rgbAlert: boolean;
  rgbLabel: string;
  objectDropMm: number;
}

/**
 * Compare optical tactile (GelSight/DIGIT) vs Stribeck motor-current observer I_m
 * vs occluded external RGB camera under given tangential shear and gearbox stiction.
 */
export function evaluateSlipModalities(
  hertz: HertzContactResult,
  cm: CattaneoMindlinResult,
  tangentialForceN: number,
  stictionTorqueNm = 1.6,
  effectiveLeverArmM = 0.32,
  motorKt = 0.48
): ModalityComparisonResult {
  const ftAbs = Math.abs(tangentialForceN);
  const loadTorqueNm = ftAbs * effectiveLeverArmM;
  const currentBuriedInStiction = loadTorqueNm < stictionTorqueNm;

  // Stribeck observer sees nonzero residual current only once load torque breaks gearbox stiction
  const excessTorque = Math.max(0, loadTorqueNm - stictionTorqueNm);
  const observedCurrentAmps = currentBuriedInStiction ? 0 : excessTorque / motorKt;

  // Optical tactile detects incipient slip once outer slip ring covers >= 12% of contact area
  const tactileAlert = cm.grossSlip || cm.incipientSlip;
  const tactileLabel = cm.grossSlip
    ? "GROSS SLIP"
    : cm.incipientSlip
      ? `INCIPIENT (${(cm.slipRingAreaFraction * 100).toFixed(0)}% RING)`
      : hertz.normalForceN > 0.05
        ? "STICK CORE INTACT"
        : "NO CONTACT";

  // Motor current cannot detect slip inside the Stribeck deadband
  const currentAlert = !currentBuriedInStiction && cm.grossSlip;
  const currentLabel =
    loadTorqueNm < stictionTorqueNm
      ? "BURIED IN STICTION"
      : cm.grossSlip
        ? "BREAKAWAY DETECTED"
        : "HIGH TORQUE (NO SLIP ID)";

  // Occluded RGB sees nothing until gross slip induces macroscopic object drop
  const excessRatio = Math.max(0, cm.tractionUtilization - 1.0);
  const objectDropMm = cm.grossSlip ? 1.8 + excessRatio * 12.0 : 0;
  const rgbAlert = objectDropMm >= 1.5;
  const rgbLabel = rgbAlert ? `DROP (${objectDropMm.toFixed(1)} mm)` : "BLIND (OCCLUDED)";

  return {
    loadTorqueNm,
    stictionDeadbandNm: stictionTorqueNm,
    observedCurrentAmps,
    tactileAlert,
    tactileLabel,
    currentAlert,
    currentBuriedInStiction,
    currentLabel,
    rgbAlert,
    rgbLabel,
    objectDropMm
  };
}

export interface SlipRampSample {
  ftN: number;
  utilization: number;
  stickRatio: number;
  slipRingFrac: number;
  tactileSignal: number;
  currentObserverSignal: number;
  rgbSignal: number;
}

export interface SlipRampSummary {
  samples: SlipRampSample[];
  grossSlipFtN: number;
  tactileDetectFtN: number;
  currentDetectFtN: number | null;
  leadMarginRatio: number;
}

/**
 * Sweep F_t from 0 to 1.25 * (mu F_n) to prove optical tactile detects incipient outer-ring
 * slip strictly before gross slip (mu F_n), while low-force current sits inside stiction.
 */
export function simulateSlipRamp(
  normalForceN: number,
  frictionMu: number,
  stictionTorqueNm = 1.6,
  radiusM = DEFAULT_TACTILE_INDENTER_RADIUS_M,
  effectiveModulusPa = DEFAULT_ELASTOMER_MODULUS_PA,
  effectiveLeverArmM = 0.32
): SlipRampSummary {
  const hertz = computeHertzContact({ normalForceN, radiusM, effectiveModulusPa });
  const grossSlipFtN = Math.max(1e-6, frictionMu * normalForceN);
  const maxFt = grossSlipFtN * 1.25;
  const nPts = 60;
  const samples: SlipRampSample[] = [];

  let tactileDetectFtN = grossSlipFtN;
  let foundTactile = false;
  let currentDetectFtN: number | null = null;

  for (let i = 0; i <= nPts; i++) {
    const ftN = (i / nPts) * maxFt;
    const cm = computeCattaneoMindlin({
      normalForceN,
      tangentialForceN: ftN,
      frictionMu,
      contactRadiusM: hertz.contactRadiusM,
      peakPressurePa: hertz.peakPressurePa
    });
    const mod = evaluateSlipModalities(hertz, cm, ftN, stictionTorqueNm, effectiveLeverArmM);
    const tactileSignal = cm.slipRingAreaFraction;
    const currentObserverSignal = mod.currentBuriedInStiction
      ? 0
      : clamp(mod.observedCurrentAmps / 3.0, 0, 1);
    const rgbSignal = mod.rgbAlert ? clamp(mod.objectDropMm / 5.0, 0.35, 1) : 0;

    if (!foundTactile && mod.tactileAlert) {
      tactileDetectFtN = ftN;
      foundTactile = true;
    }
    if (currentDetectFtN === null && !mod.currentBuriedInStiction && cm.grossSlip) {
      currentDetectFtN = ftN;
    }

    samples.push({
      ftN,
      utilization: cm.tractionUtilization,
      stickRatio: cm.stickRatio,
      slipRingFrac: cm.slipRingAreaFraction,
      tactileSignal,
      currentObserverSignal,
      rgbSignal
    });
  }

  return {
    samples,
    grossSlipFtN,
    tactileDetectFtN,
    currentDetectFtN,
    leadMarginRatio: 1 - tactileDetectFtN / grossSlipFtN
  };
}
