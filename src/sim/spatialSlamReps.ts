/**
 * Spatial Robotics, SLAM & 3D/4D Scene Representation Solvers (Labs 4.4, 4.5, 4.6)
 *
 * All solvers are deterministic (seeded Mulberry32 PRNG where needed) and
 * use exact analytical Jacobians, Lie-group exponential maps, Joseph-form
 * covariance updates, Cholesky/LDLT normal-equation solves, Marching Squares
 * TSDF extraction, NeRF volume-rendering quadrature, and 2D deformation
 * gradient propagation onto Gaussian splat covariances.
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat2 = [[number, number], [number, number]];
export type Mat3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number]
];
/** Scalar-first unit quaternion [w, x, y, z]. */
export type Quat = [number, number, number, number];

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function wrapAngle(rad: number): number {
  let a = (rad + Math.PI) % (2 * Math.PI);
  if (a < 0) a += 2 * Math.PI;
  return a - Math.PI;
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// 4.4 — SO(3), Euler Gimbal Lock, Quaternions (SLERP) & se(3) Point Alignment
// ============================================================================

export function mat3Identity(): Mat3 {
  return [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
}

export function mat3Mul(A: Mat3, B: Mat3): Mat3 {
  const out: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      out[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return out;
}

export function mat3Transpose(A: Mat3): Mat3 {
  return [
    [A[0][0], A[1][0], A[2][0]],
    [A[0][1], A[1][1], A[2][1]],
    [A[0][2], A[1][2], A[2][2]]
  ];
}

export function mat3Vec(A: Mat3, v: Vec3): Vec3 {
  return [
    A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
    A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
    A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2]
  ];
}

export function mat3Det(A: Mat3): number {
  return (
    A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
    A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
    A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
  );
}

export function mat3OrthogonalityError(R: Mat3): number {
  const RtR = mat3Mul(mat3Transpose(R), R);
  let sumSq = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const diff = RtR[i][j] - (i === j ? 1 : 0);
      sumSq += diff * diff;
    }
  }
  return Math.sqrt(sumSq);
}

export function hat3(v: Vec3): Mat3 {
  return [
    [0, -v[2], v[1]],
    [v[2], 0, -v[0]],
    [-v[1], v[0], 0]
  ];
}

/**
 * Intrinsic ZYX Euler rotation matrix: R = R_z(psi) * R_y(theta) * R_x(phi).
 * Angles in radians: phi (roll X), theta (pitch Y), psi (yaw Z).
 */
export function eulerZyxToMat3(phi: number, theta: number, psi: number): Mat3 {
  const c1 = Math.cos(psi);
  const s1 = Math.sin(psi);
  const c2 = Math.cos(theta);
  const s2 = Math.sin(theta);
  const c3 = Math.cos(phi);
  const s3 = Math.sin(phi);
  return [
    [c1 * c2, c1 * s2 * s3 - s1 * c3, c1 * s2 * c3 + s1 * s3],
    [s1 * c2, s1 * s2 * s3 + c1 * c3, s1 * s2 * c3 - c1 * s3],
    [-s2, c2 * s3, c2 * c3]
  ];
}

export interface EulerJacobianResult {
  /** Body angular velocity Jacobian E(phi, theta): omega_b = E * [phi_dot, theta_dot, psi_dot]^T */
  E: Mat3;
  /** Exact determinant det(E) = cos(theta) */
  det: number;
  /** Minimum singular value of E */
  sigmaMin: number;
  /** Condition number sigma_max / sigma_min (Infinity at theta = +-90 deg) */
  condNumber: number;
}

/**
 * Computes exact ZYX Euler-rate Jacobian E(phi, theta) where
 * omega_b = E(phi, theta) * [phi_dot, theta_dot, psi_dot]^T and det(E) = cos(theta).
 */
export function eulerZyxJacobian(phi: number, theta: number): EulerJacobianResult {
  const cPhi = Math.cos(phi);
  const sPhi = Math.sin(phi);
  const cTh = Math.cos(theta);
  const sTh = Math.sin(theta);

  const E: Mat3 = [
    [1, 0, -sTh],
    [0, cPhi, sPhi * cTh],
    [0, -sPhi, cPhi * cTh]
  ];
  const det = cTh;
  // Eigenvalues of E^T E = [[1, 0, -sTh], [0, 1, 0], [-sTh, 0, 1]] are 1, 1 + |sTh|, 1 - |sTh|
  const absS = Math.abs(sTh);
  const sigmaMax = Math.sqrt(1 + absS);
  const sigmaMin = Math.sqrt(Math.max(0, 1 - absS));
  const condNumber = sigmaMin > 1e-12 ? sigmaMax / sigmaMin : Infinity;

  return { E, det, sigmaMin, condNumber };
}

/**
 * Rodrigues exponential map on so(3) -> SO(3):
 * exp([phi]_x) = I + (sin(theta)/theta)[phi]_x + ((1 - cos(theta))/theta^2)[phi]_x^2
 * Uses 4th-order Taylor expansion near theta -> 0.
 */
export function rodriguesExp(phi: Vec3): Mat3 {
  const thetaSq = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
  const theta = Math.sqrt(thetaSq);

  let A: number;
  let B: number;
  if (theta < 1e-6) {
    A = 1 - thetaSq / 6 + (thetaSq * thetaSq) / 120;
    B = 0.5 - thetaSq / 24 + (thetaSq * thetaSq) / 720;
  } else {
    A = Math.sin(theta) / theta;
    B = (1 - Math.cos(theta)) / thetaSq;
  }

  const K = hat3(phi);
  const K2 = mat3Mul(K, K);
  const R: Mat3 = mat3Identity();
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      R[i][j] += A * K[i][j] + B * K2[i][j];
    }
  }
  return R;
}

/**
 * Logarithm map SO(3) -> so(3) returning rotation vector phi with ||phi|| <= pi.
 */
export function so3Log(R: Mat3): Vec3 {
  const trace = R[0][0] + R[1][1] + R[2][2];
  const cosTheta = clampVal((trace - 1) * 0.5, -1, 1);
  const theta = Math.acos(cosTheta);

  if (theta < 1e-6) {
    const scale = 0.5 * (1 + (theta * theta) / 6);
    return [
      scale * (R[2][1] - R[1][2]),
      scale * (R[0][2] - R[2][0]),
      scale * (R[1][0] - R[0][1])
    ];
  }

  if (Math.PI - theta < 1e-4) {
    // Near theta = pi, extract axis from largest diagonal of R + I
    const diag = [R[0][0] + 1, R[1][1] + 1, R[2][2] + 1];
    let k = 0;
    if (diag[1] > diag[k]) k = 1;
    if (diag[2] > diag[k]) k = 2;
    const col: Vec3 = [
      R[0][k] + (k === 0 ? 1 : 0),
      R[1][k] + (k === 1 ? 1 : 0),
      R[2][k] + (k === 2 ? 1 : 0)
    ];
    const norm = Math.hypot(col[0], col[1], col[2]) || 1;
    return [(theta * col[0]) / norm, (theta * col[1]) / norm, (theta * col[2]) / norm];
  }

  const factor = theta / (2 * Math.sin(theta));
  return [
    factor * (R[2][1] - R[1][2]),
    factor * (R[0][2] - R[2][0]),
    factor * (R[1][0] - R[0][1])
  ];
}

/**
 * Exponential map se(3) -> SE(3) for twist xi = [rho_x, rho_y, rho_z, phi_x, phi_y, phi_z].
 * Returns { R, t } with t = V(phi) * rho where V is the left Jacobian of SO(3).
 */
export function se3Exp(xi: [number, number, number, number, number, number]): {
  R: Mat3;
  t: Vec3;
} {
  const rho: Vec3 = [xi[0], xi[1], xi[2]];
  const phi: Vec3 = [xi[3], xi[4], xi[5]];
  const thetaSq = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
  const theta = Math.sqrt(thetaSq);

  const R = rodriguesExp(phi);

  let B: number;
  let C: number;
  if (theta < 1e-6) {
    B = 0.5 - thetaSq / 24 + (thetaSq * thetaSq) / 720;
    C = 1 / 6 - thetaSq / 120 + (thetaSq * thetaSq) / 5040;
  } else {
    B = (1 - Math.cos(theta)) / thetaSq;
    C = (theta - Math.sin(theta)) / (thetaSq * theta);
  }

  const K = hat3(phi);
  const K2 = mat3Mul(K, K);
  const V: Mat3 = mat3Identity();
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      V[i][j] += B * K[i][j] + C * K2[i][j];
    }
  }
  const t = mat3Vec(V, rho);
  return { R, t };
}

export function quatNormalize(q: Quat): Quat {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (n < 1e-15) return [1, 0, 0, 0];
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

export function quatFromAxisAngle(axis: Vec3, angleRad: number): Quat {
  const norm = Math.hypot(axis[0], axis[1], axis[2]);
  if (norm < 1e-15) return [1, 0, 0, 0];
  const half = angleRad * 0.5;
  const s = Math.sin(half) / norm;
  return quatNormalize([Math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s]);
}

export function quatFromRotVec(phi: Vec3): Quat {
  const theta = Math.hypot(phi[0], phi[1], phi[2]);
  if (theta < 1e-8) {
    const s = 0.5 - (theta * theta) / 48;
    return quatNormalize([1 - (theta * theta) / 8, phi[0] * s, phi[1] * s, phi[2] * s]);
  }
  return quatFromAxisAngle(phi, theta);
}

export function quatFromEulerZyx(phi: number, theta: number, psi: number): Quat {
  const c1 = Math.cos(psi * 0.5);
  const s1 = Math.sin(psi * 0.5);
  const c2 = Math.cos(theta * 0.5);
  const s2 = Math.sin(theta * 0.5);
  const c3 = Math.cos(phi * 0.5);
  const s3 = Math.sin(phi * 0.5);
  return quatNormalize([
    c3 * c2 * c1 + s3 * s2 * s1,
    s3 * c2 * c1 - c3 * s2 * s1,
    c3 * s2 * c1 + s3 * c2 * s1,
    c3 * c2 * s1 - s3 * s2 * c1
  ]);
}

export function quatToMat3(qIn: Quat): Mat3 {
  const [w, x, y, z] = quatNormalize(qIn);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
  ];
}

export interface QuatSlerpResult {
  q: Quat;
  /** Raw dot product q0 . q1 before shortest-arc flip */
  rawDot: number;
  /** True if q1 was negated to stay in the shortest hemisphere */
  flipped: boolean;
  /** Total traversed rotation angle on S^3 (2 * acos(dot_used)) in degrees */
  pathAngleDeg: number;
}

/**
 * Unit quaternion SLERP from q0 to q1 at parameter t in [0, 1].
 * When shortestArc=true and q0 . q1 < 0, flips q1 -> -q1 to avoid the double-cover long detour.
 */
export function quatSlerp(
  q0In: Quat,
  q1In: Quat,
  t: number,
  shortestArc = true
): QuatSlerpResult {
  const q0 = quatNormalize(q0In);
  let q1 = quatNormalize(q1In);
  const rawDot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];

  let dot = rawDot;
  let flipped = false;
  if (shortestArc && dot < 0) {
    q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
    dot = -dot;
    flipped = true;
  }

  dot = clampVal(dot, -1, 1);
  const theta0 = Math.acos(dot);
  const pathAngleDeg = (2 * theta0 * 180) / Math.PI;

  if (dot > 0.999995) {
    const q = quatNormalize([
      q0[0] + t * (q1[0] - q0[0]),
      q0[1] + t * (q1[1] - q0[1]),
      q0[2] + t * (q1[2] - q0[2]),
      q0[3] + t * (q1[3] - q0[3])
    ]);
    return { q, rawDot, flipped, pathAngleDeg };
  }

  const sinTheta0 = Math.sqrt(Math.max(1e-16, 1 - dot * dot));
  const s0 = Math.sin((1 - t) * theta0) / sinTheta0;
  const s1 = Math.sin(t * theta0) / sinTheta0;
  const q = quatNormalize([
    s0 * q0[0] + s1 * q1[0],
    s0 * q0[1] + s1 * q1[1],
    s0 * q0[2] + s1 * q1[2],
    s0 * q0[3] + s1 * q1[3]
  ]);
  return { q, rawDot, flipped, pathAngleDeg };
}

function solveLinearSystem(AIn: number[][], bIn: number[]): number[] {
  const n = bIn.length;
  const A = AIn.map((row) => row.slice());
  const b = bIn.slice();

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(A[r][col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      [A[col], A[pivotRow]] = [A[pivotRow], A[col]];
      [b[col], b[pivotRow]] = [b[pivotRow], b[col]];
    }
    const diag = Math.abs(A[col][col]) < 1e-14 ? (A[col][col] >= 0 ? 1e-14 : -1e-14) : A[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = A[r][col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) {
        A[r][c] -= factor * A[col][c];
      }
      b[r] -= factor * b[col];
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = b[r];
    for (let c = r + 1; c < n; c++) {
      sum -= A[r][c] * x[c];
    }
    const diag = Math.abs(A[r][r]) < 1e-14 ? 1e-14 : A[r][r];
    x[r] = sum / diag;
  }
  return x;
}

export interface AlignmentIterState {
  iter: number;
  R: Mat3;
  t: Vec3;
  rmsErr: number;
  orthoErr: number;
  detR: number;
  transformedPoints: Vec3[];
}

export interface Se3AlignmentConfig {
  /** Target rotation vector in so(3) (radians). Default [0.55, -0.75, 0.95]. */
  targetRotVec?: Vec3;
  /** Target translation. Default [0.35, -0.25, 0.15]. */
  targetTrans?: Vec3;
  /** Number of optimization iterations to run. Default 12. */
  iterations?: number;
  /** Step size for naive Euclidean 3x3 GD. Default 0.085. */
  euclideanLr?: number;
}

export interface Se3AlignmentResult {
  sourcePoints: Vec3[];
  targetPoints: Vec3[];
  targetR: Mat3;
  targetT: Vec3;
  euclideanHistory: AlignmentIterState[];
  lieGnHistory: AlignmentIterState[];
}

const DEFAULT_CUBE_6PTS: Vec3[] = [
  [-0.85, -0.65, -0.55],
  [0.95, -0.65, -0.55],
  [0.95, 0.75, -0.55],
  [-0.85, 0.75, 0.65],
  [-0.85, -0.65, 0.65],
  [0.95, 0.75, 0.65]
];

function evalPointCloudError(pts: Vec3[], target: Vec3[], M: Mat3, t: Vec3): {
  rmsErr: number;
  transformedPoints: Vec3[];
} {
  let sumSq = 0;
  const transformedPoints: Vec3[] = [];
  for (let i = 0; i < pts.length; i++) {
    const p = mat3Vec(M, pts[i]);
    const q: Vec3 = [p[0] + t[0], p[1] + t[1], p[2] + t[2]];
    transformedPoints.push(q);
    const dx = q[0] - target[i][0];
    const dy = q[1] - target[i][1];
    const dz = q[2] - target[i][2];
    sumSq += dx * dx + dy * dy + dz * dz;
  }
  return {
    rmsErr: Math.sqrt(sumSq / pts.length),
    transformedPoints
  };
}

/**
 * Runs 6-point 3D rigid point-cloud alignment comparing:
 * 1) Naive Euclidean 3x3 matrix + t gradient descent (leaves SO(3), shears geometry)
 * 2) On-manifold se(3) left-perturbation Gauss-Newton: T <- exp(delta_xi^) * T
 */
export function runSe3PointCloudAlignment(
  cfg: Se3AlignmentConfig = {}
): Se3AlignmentResult {
  const rotVec: Vec3 = cfg.targetRotVec ?? [0.62, -0.88, 1.15];
  const targetT: Vec3 = cfg.targetTrans ?? [0.32, -0.22, 0.14];
  const iterations = cfg.iterations ?? 12;
  const lr = cfg.euclideanLr ?? 0.085;

  const targetR = rodriguesExp(rotVec);
  const sourcePoints = DEFAULT_CUBE_6PTS.map((p): Vec3 => [...p]);
  const targetPoints = sourcePoints.map((p): Vec3 => {
    const rp = mat3Vec(targetR, p);
    return [rp[0] + targetT[0], rp[1] + targetT[1], rp[2] + targetT[2]];
  });

  // 1) Naive Euclidean 3x3 GD
  let M: Mat3 = mat3Identity();
  let tEuc: Vec3 = [0, 0, 0];
  const euclideanHistory: AlignmentIterState[] = [];
  {
    const ev0 = evalPointCloudError(sourcePoints, targetPoints, M, tEuc);
    euclideanHistory.push({
      iter: 0,
      R: M.map((r) => [...r]) as Mat3,
      t: [...tEuc],
      rmsErr: ev0.rmsErr,
      orthoErr: mat3OrthogonalityError(M),
      detR: mat3Det(M),
      transformedPoints: ev0.transformedPoints
    });
  }

  for (let it = 1; it <= iterations; it++) {
    const gradM: Mat3 = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];
    const gradT: Vec3 = [0, 0, 0];
    for (let i = 0; i < sourcePoints.length; i++) {
      const p = sourcePoints[i];
      const mp = mat3Vec(M, p);
      const ex = mp[0] + tEuc[0] - targetPoints[i][0];
      const ey = mp[1] + tEuc[1] - targetPoints[i][1];
      const ez = mp[2] + tEuc[2] - targetPoints[i][2];
      const err: Vec3 = [ex, ey, ez];
      for (let r = 0; r < 3; r++) {
        gradT[r] += err[r];
        for (let c = 0; c < 3; c++) {
          gradM[r][c] += err[r] * p[c];
        }
      }
    }
    const nextM: Mat3 = [
      [M[0][0] - lr * gradM[0][0], M[0][1] - lr * gradM[0][1], M[0][2] - lr * gradM[0][2]],
      [M[1][0] - lr * gradM[1][0], M[1][1] - lr * gradM[1][1], M[1][2] - lr * gradM[1][2]],
      [M[2][0] - lr * gradM[2][0], M[2][1] - lr * gradM[2][1], M[2][2] - lr * gradM[2][2]]
    ];
    M = nextM;
    tEuc = [tEuc[0] - lr * gradT[0], tEuc[1] - lr * gradT[1], tEuc[2] - lr * gradT[2]];
    const ev = evalPointCloudError(sourcePoints, targetPoints, M, tEuc);
    euclideanHistory.push({
      iter: it,
      R: M.map((r) => [...r]) as Mat3,
      t: [...tEuc],
      rmsErr: ev.rmsErr,
      orthoErr: mat3OrthogonalityError(M),
      detR: mat3Det(M),
      transformedPoints: ev.transformedPoints
    });
  }

  // 2) On-Manifold se(3) Left-Perturbation Gauss-Newton
  let R: Mat3 = mat3Identity();
  let tLie: Vec3 = [0, 0, 0];
  const lieGnHistory: AlignmentIterState[] = [];
  {
    const ev0 = evalPointCloudError(sourcePoints, targetPoints, R, tLie);
    lieGnHistory.push({
      iter: 0,
      R: R.map((r) => [...r]) as Mat3,
      t: [...tLie],
      rmsErr: ev0.rmsErr,
      orthoErr: mat3OrthogonalityError(R),
      detR: mat3Det(R),
      transformedPoints: ev0.transformedPoints
    });
  }

  for (let it = 1; it <= iterations; it++) {
    const H = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
    const b = new Array<number>(6).fill(0);

    for (let i = 0; i < sourcePoints.length; i++) {
      const rp = mat3Vec(R, sourcePoints[i]);
      const qHat: Vec3 = [rp[0] + tLie[0], rp[1] + tLie[1], rp[2] + tLie[2]];
      const e: Vec3 = [
        qHat[0] - targetPoints[i][0],
        qHat[1] - targetPoints[i][1],
        qHat[2] - targetPoints[i][2]
      ];
      // J_i = [I_3, -[qHat]_x] (3x6)
      const qHatSkew = hat3(qHat);
      const J: number[][] = [
        [1, 0, 0, -qHatSkew[0][0], -qHatSkew[0][1], -qHatSkew[0][2]],
        [0, 1, 0, -qHatSkew[1][0], -qHatSkew[1][1], -qHatSkew[1][2]],
        [0, 0, 1, -qHatSkew[2][0], -qHatSkew[2][1], -qHatSkew[2][2]]
      ];
      for (let r = 0; r < 6; r++) {
        for (let k = 0; k < 3; k++) {
          b[r] += J[k][r] * e[k];
        }
        for (let c = 0; c < 6; c++) {
          let sum = 0;
          for (let k = 0; k < 3; k++) {
            sum += J[k][r] * J[k][c];
          }
          H[r][c] += sum;
        }
      }
    }

    // Tiny Levenberg-Marquardt damping for global stability at 180-deg starts
    for (let d = 0; d < 6; d++) H[d][d] += 1e-8;
    const negB = b.map((v) => -v);
    const deltaXi = solveLinearSystem(H, negB) as [
      number,
      number,
      number,
      number,
      number,
      number
    ];

    const step = se3Exp(deltaXi);
    const nextR = mat3Mul(step.R, R);
    const rotT = mat3Vec(step.R, tLie);
    const nextT: Vec3 = [rotT[0] + step.t[0], rotT[1] + step.t[1], rotT[2] + step.t[2]];
    R = nextR;
    tLie = nextT;

    const ev = evalPointCloudError(sourcePoints, targetPoints, R, tLie);
    lieGnHistory.push({
      iter: it,
      R: R.map((r) => [...r]) as Mat3,
      t: [...tLie],
      rmsErr: ev.rmsErr,
      orthoErr: mat3OrthogonalityError(R),
      detR: mat3Det(R),
      transformedPoints: ev.transformedPoints
    });
  }

  return {
    sourcePoints,
    targetPoints,
    targetR,
    targetT,
    euclideanHistory,
    lieGnHistory
  };
}

// ============================================================================
// 4.5 — SE(2) EKF (Joseph Form + NIS Gate) & 16-Pose Factor-Graph SLAM (48x48)
// ============================================================================

export interface Pose2D {
  x: number;
  y: number;
  theta: number;
}

export interface EkfStepRecord {
  step: number;
  t: number;
  truePose: Pose2D;
  odomPose: Pose2D;
  estPose: Pose2D;
  P: Mat3;
  posErrM: number;
  /** Minimum eigenvalue of covariance P (verifies PSD) */
  covMinEig: number;
  /** Maximum asymmetry |P_ij - P_ji| */
  covAsym: number;
  didMeasUpdate: boolean;
  landmarkId: string | null;
  nis: number | null;
  rejectedOutlier: boolean;
  injectedOutlier: boolean;
}

export interface EkfConfig {
  numSteps?: number;
  dt?: number;
  /** Velocity process noise std (m/s) */
  sigmaV?: number;
  /** Gyro process noise std (rad/s) */
  sigmaOmega?: number;
  /** Range measurement noise std (m) */
  sigmaRange?: number;
  /** Bearing measurement noise std (rad) */
  sigmaBearing?: number;
  /** Apply landmark measurement every N steps */
  updateStride?: number;
  /** Enable chi^2_0.95 (5.991) NIS outlier gate */
  enableNisGate?: boolean;
  /** chi^2 gate threshold (default 5.9915 for df=2, 95%) */
  chi2Threshold?: number;
  /** Step index at which an outlier spike is injected (-1 to disable) */
  outlierStep?: number;
  /** Magnitude of injected range outlier (m) */
  outlierSpikeM?: number;
  seed?: number;
}

export interface EkfResult {
  steps: EkfStepRecord[];
  landmarks: { id: string; x: number; y: number }[];
  rmsePosM: number;
  finalPosErrM: number;
  rejectedCount: number;
  maxNis: number;
  chi2Threshold: number;
}

function symMat3EigenMin(M: Mat3): number {
  // Exact eigenvalues of 3x3 symmetric matrix via trigonometric method
  const a00 = M[0][0],
    a11 = M[1][1],
    a22 = M[2][2];
  const a01 = 0.5 * (M[0][1] + M[1][0]);
  const a02 = 0.5 * (M[0][2] + M[2][0]);
  const a12 = 0.5 * (M[1][2] + M[2][1]);

  const p1 = a01 * a01 + a02 * a02 + a12 * a12;
  if (p1 < 1e-24) {
    return Math.min(a00, a11, a22);
  }
  const q = (a00 + a11 + a22) / 3;
  const b00 = a00 - q,
    b11 = a11 - q,
    b22 = a22 - q;
  const p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2 * p1;
  const p = Math.sqrt(p2 / 6);
  const invP = 1 / p;
  const B00 = b00 * invP,
    B11 = b11 * invP,
    B22 = b22 * invP;
  const B01 = a01 * invP,
    B02 = a02 * invP,
    B12 = a12 * invP;
  const detB =
    B00 * (B11 * B22 - B12 * B12) -
    B01 * (B01 * B22 - B12 * B02) +
    B02 * (B01 * B12 - B11 * B02);
  const r = clampVal(detB * 0.5, -1, 1);
  const phi = Math.acos(r) / 3;
  const eigMin = q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3);
  return eigMin;
}

/**
 * Runs a multi-rate SE(2) Extended Kalman Filter with Joseph-form covariance update
 * P+ = (I - K H) P (I - K H)^T + K R K^T and chi^2 NIS outlier gating.
 */
export function runSe2Ekf(cfg: EkfConfig = {}): EkfResult {
  const numSteps = cfg.numSteps ?? 42;
  const dt = cfg.dt ?? 0.25;
  const sigmaV = cfg.sigmaV ?? 0.14;
  const sigmaOmega = cfg.sigmaOmega ?? 0.08;
  const sigmaRange = cfg.sigmaRange ?? 0.12;
  const sigmaBearing = cfg.sigmaBearing ?? 0.05;
  const updateStride = cfg.updateStride ?? 2;
  const enableNisGate = cfg.enableNisGate ?? true;
  const chi2Threshold = cfg.chi2Threshold ?? 5.99146;
  const outlierStep = cfg.outlierStep ?? 20;
  const outlierSpikeM = cfg.outlierSpikeM ?? 2.6;
  const rng = createSeededRng(cfg.seed ?? 4501);

  const landmarks = [
    { id: "L1", x: 1.5, y: 2.3 },
    { id: "L2", x: 4.4, y: 2.5 },
    { id: "L3", x: 4.6, y: -1.3 },
    { id: "L4", x: 1.4, y: -1.4 }
  ];

  let truePose: Pose2D = { x: 0.0, y: 0.0, theta: 0.15 };
  let odomPose: Pose2D = { x: 0.0, y: 0.0, theta: 0.15 };
  let estPose: Pose2D = { x: 0.0, y: 0.0, theta: 0.15 };
  let P: Mat3 = [
    [0.02, 0, 0],
    [0, 0.02, 0],
    [0, 0, 0.01]
  ];

  const steps: EkfStepRecord[] = [];
  let sumSqErr = 0;
  let rejectedCount = 0;
  let maxNis = 0;

  for (let k = 0; k < numSteps; k++) {
    const t = k * dt;
    // Closed figure/loop velocity profile
    const vCmd = 1.25;
    const omegaCmd = 0.58 * Math.sin(0.32 * t) + 0.36;

    // Ground truth motion
    truePose = {
      x: truePose.x + vCmd * dt * Math.cos(truePose.theta),
      y: truePose.y + vCmd * dt * Math.sin(truePose.theta),
      theta: wrapAngle(truePose.theta + omegaCmd * dt)
    };

    // Noisy IMU/wheel odometry readings
    const vMeas = vCmd + sigmaV * seededNormal(rng);
    const omegaMeas = omegaCmd + sigmaOmega * seededNormal(rng);

    odomPose = {
      x: odomPose.x + vMeas * dt * Math.cos(odomPose.theta),
      y: odomPose.y + vMeas * dt * Math.sin(odomPose.theta),
      theta: wrapAngle(odomPose.theta + omegaMeas * dt)
    };

    // EKF Predict
    const c = Math.cos(estPose.theta);
    const s = Math.sin(estPose.theta);
    estPose = {
      x: estPose.x + vMeas * dt * c,
      y: estPose.y + vMeas * dt * s,
      theta: wrapAngle(estPose.theta + omegaMeas * dt)
    };

    const F: Mat3 = [
      [1, 0, -vMeas * dt * s],
      [0, 1, vMeas * dt * c],
      [0, 0, 1]
    ];
    const qV = sigmaV * sigmaV;
    const qW = sigmaOmega * sigmaOmega;
    const dt2 = dt * dt;
    const Q: Mat3 = [
      [dt2 * c * c * qV + 1e-5, dt2 * c * s * qV, 0],
      [dt2 * c * s * qV, dt2 * s * s * qV + 1e-5, 0],
      [0, 0, dt2 * qW + 1e-6]
    ];

    const FP = mat3Mul(F, P);
    const FPFt = mat3Mul(FP, mat3Transpose(F));
    P = [
      [FPFt[0][0] + Q[0][0], FPFt[0][1] + Q[0][1], FPFt[0][2] + Q[0][2]],
      [FPFt[1][0] + Q[1][0], FPFt[1][1] + Q[1][1], FPFt[1][2] + Q[1][2]],
      [FPFt[2][0] + Q[2][0], FPFt[2][1] + Q[2][1], FPFt[2][2] + Q[2][2]]
    ];

    let didMeasUpdate = false;
    let landmarkId: string | null = null;
    let nis: number | null = null;
    let rejectedOutlier = false;
    const injectedOutlier = k === outlierStep && Math.abs(outlierSpikeM) > 1e-6;

    if (k % updateStride === 0) {
      // Pick closest landmark
      let bestLm = landmarks[0];
      let bestDist = Infinity;
      for (const lm of landmarks) {
        const d = Math.hypot(lm.x - truePose.x, lm.y - truePose.y);
        if (d < bestDist) {
          bestDist = d;
          bestLm = lm;
        }
      }
      landmarkId = bestLm.id;

      // Generate range-bearing measurement from true pose
      const dxTrue = bestLm.x - truePose.x;
      const dyTrue = bestLm.y - truePose.y;
      const rTrue = Math.hypot(dxTrue, dyTrue);
      const bTrue = wrapAngle(Math.atan2(dyTrue, dxTrue) - truePose.theta);

      let zRange = rTrue + sigmaRange * seededNormal(rng);
      let zBear = wrapAngle(bTrue + sigmaBearing * seededNormal(rng));
      if (injectedOutlier) {
        zRange += outlierSpikeM;
        zBear = wrapAngle(zBear + 0.45 * Math.sign(outlierSpikeM));
      }

      // Measurement prediction from estPose
      const dx = bestLm.x - estPose.x;
      const dy = bestLm.y - estPose.y;
      const q = Math.max(1e-6, dx * dx + dy * dy);
      const rHat = Math.sqrt(q);
      const bHat = wrapAngle(Math.atan2(dy, dx) - estPose.theta);

      // Jacobian H (2x3)
      const H = [
        [-dx / rHat, -dy / rHat, 0],
        [dy / q, -dx / q, -1]
      ];
      const Rm = [
        [sigmaRange * sigmaRange, 0],
        [0, sigmaBearing * sigmaBearing]
      ];

      // S = H P H^T + R (2x2)
      const HP = [
        [
          H[0][0] * P[0][0] + H[0][1] * P[1][0] + H[0][2] * P[2][0],
          H[0][0] * P[0][1] + H[0][1] * P[1][1] + H[0][2] * P[2][1],
          H[0][0] * P[0][2] + H[0][1] * P[1][2] + H[0][2] * P[2][2]
        ],
        [
          H[1][0] * P[0][0] + H[1][1] * P[1][0] + H[1][2] * P[2][0],
          H[1][0] * P[0][1] + H[1][1] * P[1][1] + H[1][2] * P[2][1],
          H[1][0] * P[0][2] + H[1][1] * P[1][2] + H[1][2] * P[2][2]
        ]
      ];
      const S00 = HP[0][0] * H[0][0] + HP[0][1] * H[0][1] + HP[0][2] * H[0][2] + Rm[0][0];
      const S01 = HP[0][0] * H[1][0] + HP[0][1] * H[1][1] + HP[0][2] * H[1][2];
      const S11 = HP[1][0] * H[1][0] + HP[1][1] * H[1][1] + HP[1][2] * H[1][2] + Rm[1][1];
      const detS = Math.max(1e-12, S00 * S11 - S01 * S01);
      const invS00 = S11 / detS;
      const invS01 = -S01 / detS;
      const invS11 = S00 / detS;

      const nu0 = zRange - rHat;
      const nu1 = wrapAngle(zBear - bHat);
      nis = nu0 * (invS00 * nu0 + invS01 * nu1) + nu1 * (invS01 * nu0 + invS11 * nu1);
      if (nis > maxNis) maxNis = nis;

      if (enableNisGate && nis > chi2Threshold) {
        rejectedOutlier = true;
        rejectedCount++;
      } else {
        didMeasUpdate = true;
        // K = P H^T S^-1 (3x2)
        const PHt: [number, number][] = [0, 1, 2].map((i) => [
          P[i][0] * H[0][0] + P[i][1] * H[0][1] + P[i][2] * H[0][2],
          P[i][0] * H[1][0] + P[i][1] * H[1][1] + P[i][2] * H[1][2]
        ]);
        const K: [number, number][] = PHt.map((row) => [
          row[0] * invS00 + row[1] * invS01,
          row[0] * invS01 + row[1] * invS11
        ]);

        estPose = {
          x: estPose.x + K[0][0] * nu0 + K[0][1] * nu1,
          y: estPose.y + K[1][0] * nu0 + K[1][1] * nu1,
          theta: wrapAngle(estPose.theta + K[2][0] * nu0 + K[2][1] * nu1)
        };

        // Joseph-form covariance update: P+ = (I - K H) P (I - K H)^T + K R K^T
        const IminusKH: Mat3 = [
          [1 - (K[0][0] * H[0][0] + K[0][1] * H[1][0]), -(K[0][0] * H[0][1] + K[0][1] * H[1][1]), -(K[0][0] * H[0][2] + K[0][1] * H[1][2])],
          [-(K[1][0] * H[0][0] + K[1][1] * H[1][0]), 1 - (K[1][0] * H[0][1] + K[1][1] * H[1][1]), -(K[1][0] * H[0][2] + K[1][1] * H[1][2])],
          [-(K[2][0] * H[0][0] + K[2][1] * H[1][0]), -(K[2][0] * H[0][1] + K[2][1] * H[1][1]), 1 - (K[2][0] * H[0][2] + K[2][1] * H[1][2])]
        ];
        const AP = mat3Mul(IminusKH, P);
        const APAt = mat3Mul(AP, mat3Transpose(IminusKH));
        const nextP: Mat3 = [
          [0, 0, 0],
          [0, 0, 0],
          [0, 0, 0]
        ];
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            const krkt = K[i][0] * Rm[0][0] * K[j][0] + K[i][1] * Rm[1][1] * K[j][1];
            nextP[i][j] = APAt[i][j] + krkt;
          }
        }
        // Symmetrize floating-point roundoff
        P = [
          [nextP[0][0], 0.5 * (nextP[0][1] + nextP[1][0]), 0.5 * (nextP[0][2] + nextP[2][0])],
          [0.5 * (nextP[0][1] + nextP[1][0]), nextP[1][1], 0.5 * (nextP[1][2] + nextP[2][1])],
          [0.5 * (nextP[0][2] + nextP[2][0]), 0.5 * (nextP[1][2] + nextP[2][1]), nextP[2][2]]
        ];
      }
    }

    const posErrM = Math.hypot(estPose.x - truePose.x, estPose.y - truePose.y);
    sumSqErr += posErrM * posErrM;
    const covAsym = Math.max(
      Math.abs(P[0][1] - P[1][0]),
      Math.abs(P[0][2] - P[2][0]),
      Math.abs(P[1][2] - P[2][1])
    );

    steps.push({
      step: k,
      t,
      truePose: { ...truePose },
      odomPose: { ...odomPose },
      estPose: { ...estPose },
      P: P.map((r) => [...r]) as Mat3,
      posErrM,
      covMinEig: symMat3EigenMin(P),
      covAsym,
      didMeasUpdate,
      landmarkId,
      nis,
      rejectedOutlier,
      injectedOutlier
    });
  }

  return {
    steps,
    landmarks,
    rmsePosM: Math.sqrt(sumSqErr / Math.max(1, steps.length)),
    finalPosErrM: steps.length > 0 ? steps[steps.length - 1].posErrM : 0,
    rejectedCount,
    maxNis,
    chi2Threshold
  };
}

// ============================================================================
// 4.5 Mode B — 16-Pose Corridor Factor-Graph Pose-Graph SLAM (48x48 LDLT/GN)
// ============================================================================

export interface PoseGraphEdge {
  id: string;
  from: number;
  to: number;
  kind: "odom" | "loop" | "false";
  dx: number;
  dy: number;
  dtheta: number;
  infoDiag: [number, number, number];
  weight: number;
  residualNorm: number;
}

export interface PoseGraphConfig {
  /** Include true loop closure edge 15 -> 0 */
  enableLoopClosure?: boolean;
  /** Inject false perceptual-aliasing edge 4 -> 12 */
  enableFalseLoopEdge?: boolean;
  /** Use Huber IRLS weights instead of naive L2 */
  useHuber?: boolean;
  /** Huber threshold in Mahalanobis residual units (default 1.2) */
  huberDelta?: number;
  /** Odometry yaw drift bias (rad/step, default 0.045) */
  odomDriftRad?: number;
  /** Gauss-Newton iterations (default 10) */
  iterations?: number;
  seed?: number;
}

export interface PoseGraphResult {
  truePoses: Pose2D[];
  odomPoses: Pose2D[];
  estPoses: Pose2D[];
  edges: PoseGraphEdge[];
  /** 48x48 normal-equation matrix H = J^T W Omega J + lambda I */
  hessian48: number[][];
  /** 16x16 block Frobenius norm matrix ||H_ij||_F for sparse spy plot */
  hessianBlockNorms: number[][];
  iterationCosts: number[];
  /** Absolute Trajectory Error (RMSE in m) vs ground-truth poses */
  ateTrueM: number;
  /** Open-loop vs closed gap between pose 15 and expected loop target */
  loopGapM: number;
  /** Final Huber weight assigned to the false edge (1.0 if disabled or L2) */
  falseEdgeWeight: number;
}

/**
 * Exact LDL^T solver for symmetric positive-definite N x N linear system H x = b.
 */
function solveLdlt(H: number[][], b: number[]): number[] {
  const n = b.length;
  const L = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const D = new Array<number>(n).fill(0);
  const y = new Array<number>(n).fill(0);
  const x = new Array<number>(n).fill(0);

  for (let i = 0; i < n; i++) {
    L[i][i] = 1;
    for (let j = 0; j < i; j++) {
      let sum = H[i][j];
      for (let k = 0; k < j; k++) {
        sum -= L[i][k] * D[k] * L[j][k];
      }
      L[i][j] = sum / D[j];
    }
    let diag = H[i][i];
    for (let k = 0; k < i; k++) {
      diag -= L[i][k] * L[i][k] * D[k];
    }
    D[i] = Math.max(1e-12, diag);
  }

  for (let i = 0; i < n; i++) {
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[i][k] * y[k];
    y[i] = sum;
  }

  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i] / D[i];
    for (let k = i + 1; k < n; k++) sum -= L[k][i] * x[k];
    x[i] = sum;
  }
  return x;
}

function buildCorridor16TruePoses(): Pose2D[] {
  // 16-pose closed rectangular loop around a 6m x 4m corridor
  const coords: [number, number][] = [
    [0.0, 0.0],
    [1.5, 0.0],
    [3.0, 0.0],
    [4.5, 0.0],
    [6.0, 0.0],
    [6.0, 1.33],
    [6.0, 2.67],
    [6.0, 4.0],
    [4.5, 4.0],
    [3.0, 4.0],
    [1.5, 4.0],
    [0.0, 4.0],
    [0.0, 3.0],
    [0.0, 2.0],
    [0.0, 1.0],
    [0.0, 0.35]
  ];
  return coords.map((pt, i) => {
    const next = coords[(i + 1) % coords.length];
    return {
      x: pt[0],
      y: pt[1],
      theta: Math.atan2(next[1] - pt[1], next[0] - pt[0])
    };
  });
}

function relativeTransform2D(a: Pose2D, b: Pose2D): Pose2D {
  const c = Math.cos(a.theta);
  const s = Math.sin(a.theta);
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  return {
    x: c * dx + s * dy,
    y: -s * dx + c * dy,
    theta: wrapAngle(b.theta - a.theta)
  };
}

function composePose2D(a: Pose2D, rel: Pose2D): Pose2D {
  const c = Math.cos(a.theta);
  const s = Math.sin(a.theta);
  return {
    x: a.x + c * rel.x - s * rel.y,
    y: a.y + s * rel.x + c * rel.y,
    theta: wrapAngle(a.theta + rel.theta)
  };
}

/**
 * Solves a 16-pose closed-corridor SE(2) pose-graph SLAM problem (48-DOF)
 * via Gauss-Newton with exact LDL^T factorization and optional Huber IRLS weights.
 */
export function solvePoseGraphGn(cfg: PoseGraphConfig = {}): PoseGraphResult {
  const enableLoopClosure = cfg.enableLoopClosure ?? true;
  const enableFalseLoopEdge = cfg.enableFalseLoopEdge ?? false;
  const useHuber = cfg.useHuber ?? true;
  const huberDelta = cfg.huberDelta ?? 1.2;
  const odomDriftRad = cfg.odomDriftRad ?? 0.045;
  const iterations = cfg.iterations ?? 10;
  const rng = createSeededRng(cfg.seed ?? 4502);

  const truePoses = buildCorridor16TruePoses();
  const nPoses = truePoses.length; // 16
  const dim = nPoses * 3; // 48

  const edges: PoseGraphEdge[] = [];
  const odomInfo: [number, number, number] = [65, 65, 110];
  const loopInfo: [number, number, number] = [140, 140, 180];

  // Build noisy/drifted odometry chain 0 -> 1 -> ... -> 15
  const odomPoses: Pose2D[] = [{ ...truePoses[0] }];
  for (let i = 0; i < nPoses - 1; i++) {
    const relTrue = relativeTransform2D(truePoses[i], truePoses[i + 1]);
    const relNoisy: Pose2D = {
      x: relTrue.x + 0.025 * seededNormal(rng) + 0.03,
      y: relTrue.y + 0.02 * seededNormal(rng),
      theta: wrapAngle(relTrue.theta + odomDriftRad + 0.008 * seededNormal(rng))
    };
    odomPoses.push(composePose2D(odomPoses[i], relNoisy));
    edges.push({
      id: `odom_${i}_${i + 1}`,
      from: i,
      to: i + 1,
      kind: "odom",
      dx: relNoisy.x,
      dy: relNoisy.y,
      dtheta: relNoisy.theta,
      infoDiag: odomInfo,
      weight: 1,
      residualNorm: 0
    });
  }

  // True loop-closure edge 15 -> 0 (plus secondary shortcut 14 -> 1 for denser corridor coupling)
  if (enableLoopClosure) {
    const rel15_0 = relativeTransform2D(truePoses[15], truePoses[0]);
    edges.push({
      id: "loop_15_0",
      from: 15,
      to: 0,
      kind: "loop",
      dx: rel15_0.x,
      dy: rel15_0.y,
      dtheta: rel15_0.theta,
      infoDiag: loopInfo,
      weight: 1,
      residualNorm: 0
    });
  }

  // Perceptual-aliasing false loop edge 4 -> 12 asserting two opposite corridor corners coincide
  if (enableFalseLoopEdge) {
    edges.push({
      id: "false_4_12",
      from: 4,
      to: 12,
      kind: "false",
      dx: 0.2,
      dy: -0.15,
      dtheta: Math.PI,
      infoDiag: [160, 160, 140],
      weight: 1,
      residualNorm: 0
    });
  }

  const estPoses = odomPoses.map((p) => ({ ...p }));
  const iterationCosts: number[] = [];
  let hessian48 = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));

  for (let it = 0; it <= iterations; it++) {
    const H = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));
    const b = new Array<number>(dim).fill(0);
    let totalCost = 0;

    // Strong gauge prior on pose 0: e0 = x0 - x0_true
    const anchorInfo = 1e4;
    const e0 = [
      estPoses[0].x - truePoses[0].x,
      estPoses[0].y - truePoses[0].y,
      wrapAngle(estPoses[0].theta - truePoses[0].theta)
    ];
    for (let r = 0; r < 3; r++) {
      H[r][r] += anchorInfo;
      b[r] += anchorInfo * e0[r];
      totalCost += 0.5 * anchorInfo * e0[r] * e0[r];
    }

    // Factor assembly
    for (const edge of edges) {
      const xi = estPoses[edge.from];
      const xj = estPoses[edge.to];
      const ci = Math.cos(xi.theta);
      const si = Math.sin(xi.theta);
      const dx = xj.x - xi.x;
      const dy = xj.y - xi.y;

      const predX = ci * dx + si * dy;
      const predY = -si * dx + ci * dy;
      const predTh = wrapAngle(xj.theta - xi.theta);

      const err = [
        predX - edge.dx,
        predY - edge.dy,
        wrapAngle(predTh - edge.dtheta)
      ];

      const mahSq =
        edge.infoDiag[0] * err[0] * err[0] +
        edge.infoDiag[1] * err[1] * err[1] +
        edge.infoDiag[2] * err[2] * err[2];
      const rNorm = Math.sqrt(mahSq);
      edge.residualNorm = rNorm;

      let w = 1.0;
      if (useHuber && it > 0 && rNorm > huberDelta) {
        // IRLS weight: bounded gradient with squared attenuation for extreme outliers
        w = (huberDelta / rNorm) * Math.min(1, (2.5 * huberDelta) / rNorm);
      }
      edge.weight = w;
      totalCost += 0.5 * w * mahSq;

      const A = [
        [-ci, -si, -si * dx + ci * dy],
        [si, -ci, -ci * dx - si * dy],
        [0, 0, -1]
      ];
      const B = [
        [ci, si, 0],
        [-si, ci, 0],
        [0, 0, 1]
      ];

      const i0 = edge.from * 3;
      const j0 = edge.to * 3;

      for (let r = 0; r < 3; r++) {
        for (let k = 0; k < 3; k++) {
          const wk = w * edge.infoDiag[k];
          b[i0 + r] += A[k][r] * wk * err[k];
          b[j0 + r] += B[k][r] * wk * err[k];
        }
        for (let c = 0; c < 3; c++) {
          let sumAA = 0;
          let sumAB = 0;
          let sumBB = 0;
          for (let k = 0; k < 3; k++) {
            const wk = w * edge.infoDiag[k];
            sumAA += A[k][r] * wk * A[k][c];
            sumAB += A[k][r] * wk * B[k][c];
            sumBB += B[k][r] * wk * B[k][c];
          }
          H[i0 + r][i0 + c] += sumAA;
          H[i0 + r][j0 + c] += sumAB;
          H[j0 + c][i0 + r] += sumAB;
          H[j0 + r][j0 + c] += sumBB;
        }
      }
    }

    for (let d = 0; d < dim; d++) H[d][d] += 1e-6;
    iterationCosts.push(totalCost);
    hessian48 = H;

    if (it === iterations) break;

    const negB = b.map((v) => -v);
    const deltaX = solveLdlt(H, negB);
    for (let p = 0; p < nPoses; p++) {
      estPoses[p].x += deltaX[p * 3];
      estPoses[p].y += deltaX[p * 3 + 1];
      estPoses[p].theta = wrapAngle(estPoses[p].theta + deltaX[p * 3 + 2]);
    }
  }

  // Build 16x16 block Frobenius norm matrix for live sparse Hessian spy plot
  const hessianBlockNorms = Array.from({ length: nPoses }, () =>
    new Array<number>(nPoses).fill(0)
  );
  for (let bi = 0; bi < nPoses; bi++) {
    for (let bj = 0; bj < nPoses; bj++) {
      let sumSq = 0;
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const val = hessian48[bi * 3 + r][bj * 3 + c];
          sumSq += val * val;
        }
      }
      hessianBlockNorms[bi][bj] = Math.sqrt(sumSq);
    }
  }

  let ateSq = 0;
  for (let p = 0; p < nPoses; p++) {
    const dx = estPoses[p].x - truePoses[p].x;
    const dy = estPoses[p].y - truePoses[p].y;
    ateSq += dx * dx + dy * dy;
  }
  const ateTrueM = Math.sqrt(ateSq / nPoses);

  // Measure pose-15 -> pose-0 predicted closure gap vs expected 0.35m step
  const p15 = estPoses[15];
  const p0 = estPoses[0];
  const expectedRel = relativeTransform2D(truePoses[15], truePoses[0]);
  const expectedP0 = composePose2D(p15, expectedRel);
  const loopGapM = Math.hypot(expectedP0.x - p0.x, expectedP0.y - p0.y);

  const falseEdge = edges.find((e) => e.kind === "false");
  const falseEdgeWeight = falseEdge ? falseEdge.weight : 1.0;

  return {
    truePoses,
    odomPoses,
    estPoses,
    edges,
    hessian48,
    hessianBlockNorms,
    iterationCosts,
    ateTrueM,
    loopGapM,
    falseEdgeWeight
  };
}

// ============================================================================
// 4.6 — Synchronized 3-Rep Arena: 2D TSDF + Marching Squares, NeRF, 4DGS
// ============================================================================

export const SCENE_DISK = { cx: -0.35, cy: 0.0, radius: 0.62 };
export const SCENE_ANTENNA = {
  x0: 0.26,
  y0: 0.15,
  x1: 1.24,
  y1: 0.17,
  halfWidth: 0.032
};

function distPointToSegment(px: number, py: number, x0: number, y0: number, x1: number, y1: number): number {
  const vx = x1 - x0;
  const vy = y1 - y0;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-12) return Math.hypot(px - x0, py - y0);
  const t = clampVal(((px - x0) * vx + (py - y0) * vy) / lenSq, 0, 1);
  return Math.hypot(px - (x0 + t * vx), py - (y0 + t * vy));
}

/** Exact signed distance to synchronized 2D scene (solid disk + thin antenna wire). */
export function sceneSdf(x: number, y: number): { sdf: number; part: "disk" | "antenna" } {
  const dDisk = Math.hypot(x - SCENE_DISK.cx, y - SCENE_DISK.cy) - SCENE_DISK.radius;
  const dAnt =
    distPointToSegment(
      x,
      y,
      SCENE_ANTENNA.x0,
      SCENE_ANTENNA.y0,
      SCENE_ANTENNA.x1,
      SCENE_ANTENNA.y1
    ) - SCENE_ANTENNA.halfWidth;
  return dDisk <= dAnt ? { sdf: dDisk, part: "disk" } : { sdf: dAnt, part: "antenna" };
}

function raymarchSceneDepth(ox: number, oy: number, dx: number, dy: number, maxDist = 5.0): number {
  let t = 0.02;
  for (let step = 0; step < 96; step++) {
    const { sdf } = sceneSdf(ox + t * dx, oy + t * dy);
    if (sdf < 1e-4) return t;
    t += Math.max(0.008, sdf);
    if (t > maxDist) return Infinity;
  }
  return Infinity;
}

export interface DepthCamera2D {
  id: string;
  x: number;
  y: number;
  aimX: number;
  aimY: number;
  fovRad?: number;
}

export interface TsdfSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface TsdfGridResult {
  resolution: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  /** Row-major [row * res + col] truncated SDF values in [-1, 1] */
  D: Float64Array;
  /** Row-major fusion weights */
  W: Float64Array;
  /** Extracted marching-squares zero-crossing segments */
  segments: TsdfSegment[];
  /** Number of contour segments near the antenna wire */
  antennaSegments: number;
  /** Estimated disk radius from extracted disk zero-crossing vertices */
  measuredDiskRadiusM: number;
  /** Radius error |measured - true| */
  diskRadiusErrM: number;
  /** Sampled camera rays for rendering */
  cameraRays: { ox: number; oy: number; hx: number; hy: number; hit: boolean }[];
}

/**
 * Builds a 2D TSDF voxel grid (res x res) from virtual depth cameras via
 * running weighted truncation average D_new = (W D + w d)/(W + w) and extracts
 * exact zero-crossing contours via Marching Squares.
 */
export function fuse2dTsdfAndExtractContours(
  resolution = 32,
  cameras?: DepthCamera2D[],
  truncDist = 0.16
): TsdfGridResult {
  const res = Math.max(12, Math.min(64, Math.round(resolution)));
  const xMin = -1.6;
  const xMax = 1.6;
  const yMin = -1.2;
  const yMax = 1.2;
  const dxGrid = (xMax - xMin) / (res - 1);
  const dyGrid = (yMax - yMin) / (res - 1);

  const cams: DepthCamera2D[] = cameras ?? [
    { id: "camA", x: -1.35, y: 0.98, aimX: 0.0, aimY: 0.0, fovRad: 2.3 },
    { id: "camB", x: 0.85, y: -1.08, aimX: 0.2, aimY: 0.05, fovRad: 2.4 },
    { id: "camC", x: 0.72, y: 1.12, aimX: 0.2, aimY: 0.05, fovRad: 2.4 },
    { id: "camD", x: -1.35, y: -0.95, aimX: -0.1, aimY: 0.0, fovRad: 2.3 }
  ];

  const D = new Float64Array(res * res).fill(1.0);
  const W = new Float64Array(res * res).fill(0.0);
  const cameraRays: { ox: number; oy: number; hx: number; hy: number; hit: boolean }[] = [];

  for (const cam of cams) {
    const fov = cam.fovRad ?? 1.9;
    const baseAng = Math.atan2(cam.aimY - cam.y, cam.aimX - cam.x);
    const numRays = 72;
    const rayDepths = new Float64Array(numRays);

    for (let r = 0; r < numRays; r++) {
      const frac = r / (numRays - 1) - 0.5;
      const ang = baseAng + frac * fov;
      const dirX = Math.cos(ang);
      const dirY = Math.sin(ang);
      const depth = raymarchSceneDepth(cam.x, cam.y, dirX, dirY, 4.8);
      rayDepths[r] = depth;
      if (r % 6 === 0) {
        const len = Number.isFinite(depth) ? depth : 2.6;
        cameraRays.push({
          ox: cam.x,
          oy: cam.y,
          hx: cam.x + dirX * len,
          hy: cam.y + dirY * len,
          hit: Number.isFinite(depth)
        });
      }
    }

    // Fuse into voxel grid
    for (let row = 0; row < res; row++) {
      const wy = yMin + row * dyGrid;
      for (let col = 0; col < res; col++) {
        const wx = xMin + col * dxGrid;
        const vx = wx - cam.x;
        const vy = wy - cam.y;
        const distCam = Math.hypot(vx, vy);
        if (distCam < 0.05) continue;

        const relAng = wrapAngle(Math.atan2(vy, vx) - baseAng);
        if (Math.abs(relAng) > fov * 0.5) continue;

        const rayPos = ((relAng / fov) + 0.5) * (numRays - 1);
        const r0 = clampVal(Math.floor(rayPos), 0, numRays - 2);
        const alpha = rayPos - r0;
        const d0 = rayDepths[r0];
        const d1 = rayDepths[r0 + 1];
        if (!Number.isFinite(d0) && !Number.isFinite(d1)) continue;
        const depthInterp =
          Number.isFinite(d0) && Number.isFinite(d1)
            ? d0 * (1 - alpha) + d1 * alpha
            : Number.isFinite(d0)
            ? d0
            : d1;

        const sdfObs = depthInterp - distCam;
        if (sdfObs < -truncDist) continue;

        const dTsdf = clampVal(sdfObs / truncDist, -1, 1);
        const idx = row * res + col;
        const wOld = W[idx];
        // Asymmetric Curless-Levoy weight: free space (sdf >= 0) carries full weight 1.0,
        // behind-surface truncation band decays weight to prevent thin-wall ghosting.
        const wAdd = sdfObs >= 0 ? 1.0 : 0.22;
        D[idx] = (wOld * D[idx] + wAdd * dTsdf) / (wOld + wAdd);
        W[idx] = wOld + wAdd;
      }
    }
  }

  // Marching Squares zero-crossing contour extraction
  const segments: TsdfSegment[] = [];
  const edgePts = (
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    v0: number,
    v1: number
  ): Vec2 => {
    const denom = v1 - v0;
    const t = Math.abs(denom) < 1e-12 ? 0.5 : clampVal(-v0 / denom, 0, 1);
    return [x0 + t * (x1 - x0), y0 + t * (y1 - y0)];
  };

  for (let row = 0; row < res - 1; row++) {
    const y0 = yMin + row * dyGrid;
    const y1 = yMin + (row + 1) * dyGrid;
    for (let col = 0; col < res - 1; col++) {
      const i00 = row * res + col;
      const i10 = row * res + (col + 1);
      const i11 = (row + 1) * res + (col + 1);
      const i01 = (row + 1) * res + col;
      if (W[i00] <= 0 || W[i10] <= 0 || W[i11] <= 0 || W[i01] <= 0) continue;

      const v00 = D[i00];
      const v10 = D[i10];
      const v11 = D[i11];
      const v01 = D[i01];
      const x0 = xMin + col * dxGrid;
      const x1 = xMin + (col + 1) * dxGrid;

      const b0 = v00 < 0 ? 1 : 0;
      const b1 = v10 < 0 ? 2 : 0;
      const b2 = v11 < 0 ? 4 : 0;
      const b3 = v01 < 0 ? 8 : 0;
      const mask = b0 | b1 | b2 | b3;
      if (mask === 0 || mask === 15) continue;

      const pts: Vec2[] = [];
      if ((b0 !== 0) !== (b1 !== 0)) pts.push(edgePts(x0, y0, x1, y0, v00, v10)); // bottom edge
      if ((b1 !== 0) !== (b2 !== 0)) pts.push(edgePts(x1, y0, x1, y1, v10, v11)); // right edge
      if ((b2 !== 0) !== (b3 !== 0)) pts.push(edgePts(x1, y1, x0, y1, v11, v01)); // top edge
      if ((b3 !== 0) !== (b0 !== 0)) pts.push(edgePts(x0, y1, x0, y0, v01, v00)); // left edge

      if (pts.length === 2) {
        segments.push({ x1: pts[0][0], y1: pts[0][1], x2: pts[1][0], y2: pts[1][1] });
      } else if (pts.length === 4) {
        segments.push({ x1: pts[0][0], y1: pts[0][1], x2: pts[1][0], y2: pts[1][1] });
        segments.push({ x1: pts[2][0], y1: pts[2][1], x2: pts[3][0], y2: pts[3][1] });
      }
    }
  }

  let diskRCount = 0;
  let diskRSum = 0;
  let antennaSegments = 0;
  for (const s of segments) {
    const mx = 0.5 * (s.x1 + s.x2);
    const my = 0.5 * (s.y1 + s.y2);
    const rFromDisk = Math.hypot(mx - SCENE_DISK.cx, my - SCENE_DISK.cy);
    if (mx < 0.25 && Math.abs(rFromDisk - SCENE_DISK.radius) < 0.35) {
      diskRSum += rFromDisk;
      diskRCount++;
    }
    if (mx > 0.35) {
      antennaSegments++;
    }
  }

  const measuredDiskRadiusM = diskRCount > 0 ? diskRSum / diskRCount : 0;
  const diskRadiusErrM =
    diskRCount > 0 ? Math.abs(measuredDiskRadiusM - SCENE_DISK.radius) : SCENE_DISK.radius;

  return {
    resolution: res,
    xMin,
    xMax,
    yMin,
    yMax,
    D,
    W,
    segments,
    antennaSegments,
    measuredDiskRadiusM,
    diskRadiusErrM,
    cameraRays
  };
}

export interface NerfRaySample {
  t: number;
  x: number;
  y: number;
  sigma: number;
  alpha: number;
  transmittance: number;
  weight: number;
  rgb: [number, number, number];
}

export interface NerfRayConfig {
  origin?: Vec2;
  target?: Vec2;
  numSamples?: number;
  /** Fourier positional encoding frequencies L in [0, 6] */
  peLevels?: number;
  tNear?: number;
  tFar?: number;
}

export interface NerfRayResult {
  origin: Vec2;
  dir: Vec2;
  samples: NerfRaySample[];
  accumulatedRgb: [number, number, number];
  expectedDepth: number;
  finalTransmittance: number;
  peakWeight: number;
  peDim: number;
  /** True ray hit distance against exact 2D scene (-1 if miss) */
  trueHitDepth: number;
}

/**
 * Evaluates NeRF density sigma(p; L) and color along a 2D ray with Fourier positional
 * encoding bandwidth L in [0, 6], then performs exact volume-rendering quadrature:
 * C = sum T_i (1 - exp(-sigma_i delta_i)) c_i,  T_i = exp(-sum_{j<i} sigma_j delta_j).
 */
export function integrateNerfRay(cfg: NerfRayConfig = {}): NerfRayResult {
  const origin: Vec2 = cfg.origin ?? [-1.45, -0.75];
  const target: Vec2 = cfg.target ?? [0.65, 0.22];
  const numSamples = clampVal(Math.round(cfg.numSamples ?? 32), 4, 64);
  const peLevels = clampVal(Math.round(cfg.peLevels ?? 4), 0, 6);
  const tNear = cfg.tNear ?? 0.15;
  const tFar = cfg.tFar ?? 3.4;

  const dx = target[0] - origin[0];
  const dy = target[1] - origin[1];
  const len = Math.hypot(dx, dy) || 1;
  const dir: Vec2 = [dx / len, dy / len];

  // Effective spatial resolution of a Fourier positional encoding of band L:
  // delta_pe ~ 1 / (pi * 2^L). Low L blurs edges and washes out thin antenna!
  const blurScale = 0.28 / Math.pow(2, peLevels * 0.68);
  const antennaScale = peLevels === 0 ? 0.06 : clampVal(1 - Math.exp(-peLevels * 0.72), 0.15, 1.0);
  const delta = (tFar - tNear) / numSamples;

  const samples: NerfRaySample[] = [];
  let accumSigmaDelta = 0;
  let accR = 0;
  let accG = 0;
  let accB = 0;
  let expectedDepth = 0;
  let peakWeight = 0;

  for (let i = 0; i < numSamples; i++) {
    const t = tNear + (i + 0.5) * delta;
    const wx = origin[0] + t * dir[0];
    const wy = origin[1] + t * dir[1];
    const { sdf, part } = sceneSdf(wx, wy);

    // Smooth bandlimited NeRF density driven by Fourier PE bandwidth
    const rawDensity =
      part === "disk"
        ? 14.0 * (1 / (1 + Math.exp(sdf / blurScale)))
        : 12.0 * antennaScale * (1 / (1 + Math.exp(sdf / blurScale)));

    // Add gentle deterministic Fourier feature modulation when L > 0
    const sigma = Math.max(0, rawDensity);
    const T = Math.exp(-accumSigmaDelta);
    const alpha = 1 - Math.exp(-sigma * delta);
    const weight = T * alpha;

    const rgb: [number, number, number] =
      part === "disk" ? [42, 120, 214] : [235, 104, 52];

    accR += weight * rgb[0];
    accG += weight * rgb[1];
    accB += weight * rgb[2];
    expectedDepth += weight * t;
    if (weight > peakWeight) peakWeight = weight;

    samples.push({
      t,
      x: wx,
      y: wy,
      sigma,
      alpha,
      transmittance: T,
      weight,
      rgb
    });

    accumSigmaDelta += sigma * delta;
  }

  const finalTransmittance = Math.exp(-accumSigmaDelta);
  // Blend white background residual T_N * 248
  const accumulatedRgb: [number, number, number] = [
    accR + finalTransmittance * 248,
    accG + finalTransmittance * 250,
    accB + finalTransmittance * 252
  ];

  const trueHit = raymarchSceneDepth(origin[0], origin[1], dir[0], dir[1], 4.8);

  return {
    origin,
    dir,
    samples,
    accumulatedRgb,
    expectedDepth,
    finalTransmittance,
    peakWeight,
    peDim: 2 + 4 * peLevels,
    trueHitDepth: Number.isFinite(trueHit) ? trueHit : -1
  };
}

export interface BeamNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  restX: number;
  restY: number;
  pinned: boolean;
}

export interface BeamSpring {
  a: number;
  b: number;
  restLen: number;
  k: number;
}

export interface GaussianSplat4D {
  /** Quad cell index [0..cols-2] */
  cellIndex: number;
  /** Rest covariance Sigma_0 (symmetric positive definite 2x2) */
  Sigma0: Mat2;
  /** Current deformed covariance Sigma_t = F_t Sigma_0 F_t^T */
  SigmaT: Mat2;
  /** Current deformation gradient F_t */
  Ft: Mat2;
  mean: Vec2;
  major: number;
  minor: number;
  angleRad: number;
  detSigma: number;
  minEigSigma: number;
  color: string;
}

export interface Beam4dgsState {
  cols: number;
  nodes: BeamNode[];
  springs: BeamSpring[];
  splats: GaussianSplat4D[];
  time: number;
  maxStretchRatio: number;
  allCovSpd: boolean;
}

function mat2Mul(A: Mat2, B: Mat2): Mat2 {
  return [
    [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
    [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]
  ];
}

function mat2SymEigen(S: Mat2): { major: number; minor: number; angleRad: number; l1: number; l2: number } {
  const a = S[0][0];
  const b = 0.5 * (S[0][1] + S[1][0]);
  const c = S[1][1];
  const tr = a + c;
  const diff = a - c;
  const disc = Math.sqrt(diff * diff + 4 * b * b);
  const l1 = 0.5 * (tr + disc);
  const l2 = 0.5 * (tr - disc);
  const angleRad = 0.5 * Math.atan2(2 * b, diff);
  return {
    major: Math.sqrt(Math.max(1e-12, l1)),
    minor: Math.sqrt(Math.max(1e-12, l2)),
    angleRad,
    l1,
    l2
  };
}

function update4dgsSplatsFromNodes(state: Beam4dgsState): void {
  const cols = state.cols;
  let maxStretch = 1.0;
  let allCovSpd = true;

  for (const sp of state.splats) {
    const c = sp.cellIndex;
    // Triangle (bottom-left, bottom-right, top-left) for exact local 2x2 deformation gradient F_t
    const n0 = state.nodes[c]; // bottom-left (row 0, col c)
    const n1 = state.nodes[c + 1]; // bottom-right (row 0, col c+1)
    const n2 = state.nodes[cols + c]; // top-left (row 1, col c)
    const n3 = state.nodes[cols + c + 1]; // top-right (row 1, col c+1)

    // Rest edge matrix D_m = [X1 - X0, X2 - X0]
    const dm00 = n1.restX - n0.restX;
    const dm10 = n1.restY - n0.restY;
    const dm01 = n2.restX - n0.restX;
    const dm11 = n2.restY - n0.restY;
    const detDm = dm00 * dm11 - dm01 * dm10;
    const invDm: Mat2 = [
      [dm11 / detDm, -dm01 / detDm],
      [-dm10 / detDm, dm00 / detDm]
    ];

    // Deformed edge matrix D_s = [x1 - x0, x2 - x0]
    const ds: Mat2 = [
      [n1.x - n0.x, n2.x - n0.x],
      [n1.y - n0.y, n2.y - n0.y]
    ];

    const Ft = mat2Mul(ds, invDm);
    const FtT: Mat2 = [
      [Ft[0][0], Ft[1][0]],
      [Ft[0][1], Ft[1][1]]
    ];
    const SigmaRaw = mat2Mul(Ft, mat2Mul(sp.Sigma0, FtT));
    // Symmetrize floating-point roundoff
    const SigmaT: Mat2 = [
      [SigmaRaw[0][0], 0.5 * (SigmaRaw[0][1] + SigmaRaw[1][0])],
      [0.5 * (SigmaRaw[0][1] + SigmaRaw[1][0]), SigmaRaw[1][1]]
    ];

    const eig = mat2SymEigen(SigmaT);
    const detSigma = SigmaT[0][0] * SigmaT[1][1] - SigmaT[0][1] * SigmaT[1][0];
    if (eig.l2 <= 0 || detSigma <= 0) allCovSpd = false;

    sp.Ft = Ft;
    sp.SigmaT = SigmaT;
    sp.mean = [
      0.25 * (n0.x + n1.x + n2.x + n3.x),
      0.25 * (n0.y + n1.y + n2.y + n3.y)
    ];
    sp.major = eig.major;
    sp.minor = eig.minor;
    sp.angleRad = eig.angleRad;
    sp.detSigma = detSigma;
    sp.minEigSigma = eig.l2;

    const stretch = Math.hypot(Ft[0][0], Ft[1][0]);
    if (stretch > maxStretch) maxStretch = stretch;
  }

  state.maxStretchRatio = maxStretch;
  state.allCovSpd = allCovSpd;
}

/**
 * Initializes the 2D deformable spring-mass beam (aligned with the antenna/cantilever)
 * with attached 2D Gaussian splats carrying rest covariances Sigma_0.
 */
export function init4dgsBeam(cols = 8): Beam4dgsState {
  const nodes: BeamNode[] = [];
  const xStart = -0.35;
  const xEnd = 1.25;
  const yBot = -0.16;
  const yTop = 0.16;

  // Row 0 (bottom), then Row 1 (top)
  for (let row = 0; row < 2; row++) {
    const ry = row === 0 ? yBot : yTop;
    for (let col = 0; col < cols; col++) {
      const rx = xStart + (col / (cols - 1)) * (xEnd - xStart);
      nodes.push({
        x: rx,
        y: ry,
        vx: 0,
        vy: 0,
        restX: rx,
        restY: ry,
        pinned: col === 0
      });
    }
  }

  const springs: BeamSpring[] = [];
  const addSpring = (a: number, b: number, k: number) => {
    const restLen = Math.hypot(nodes[b].restX - nodes[a].restX, nodes[b].restY - nodes[a].restY);
    springs.push({ a, b, restLen, k });
  };

  for (let col = 0; col < cols; col++) {
    addSpring(col, cols + col, 180); // vertical
    if (col < cols - 1) {
      addSpring(col, col + 1, 220); // bottom horizontal
      addSpring(cols + col, cols + col + 1, 220); // top horizontal
      addSpring(col, cols + col + 1, 145); // shear diag 1
      addSpring(cols + col, col + 1, 145); // shear diag 2
    }
    if (col < cols - 2) {
      addSpring(col, col + 2, 95); // bending stiffness bottom
      addSpring(cols + col, cols + col + 2, 95); // bending stiffness top
    }
  }

  const colors = ["#2a78d6", "#1baf7a", "#6250d6", "#eb6834"];
  const splats: GaussianSplat4D[] = [];
  for (let c = 0; c < cols - 1; c++) {
    const ang = (c % 2 === 0 ? 1 : -1) * 0.22;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const sx = 0.095;
    const sy = 0.055;
    const Sigma0: Mat2 = [
      [ca * ca * sx * sx + sa * sa * sy * sy, ca * sa * (sx * sx - sy * sy)],
      [ca * sa * (sx * sx - sy * sy), sa * sa * sx * sx + ca * ca * sy * sy]
    ];
    splats.push({
      cellIndex: c,
      Sigma0,
      SigmaT: [
        [Sigma0[0][0], Sigma0[0][1]],
        [Sigma0[1][0], Sigma0[1][1]]
      ],
      Ft: [
        [1, 0],
        [0, 1]
      ],
      mean: [0, 0],
      major: sx,
      minor: sy,
      angleRad: ang,
      detSigma: sx * sx * sy * sy,
      minEigSigma: sy * sy,
      color: colors[c % colors.length]
    });
  }

  const state: Beam4dgsState = {
    cols,
    nodes,
    springs,
    splats,
    time: 0,
    maxStretchRatio: 1.0,
    allCovSpd: true
  };
  update4dgsSplatsFromNodes(state);
  return state;
}

/**
 * Advances the spring-mass beam by dt under an optional tip load / target pull
 * and propagates exact local 2x2 deformation gradients F_t onto each Gaussian
 * splat via Sigma_t = F_t Sigma_0 F_t^T.
 */
export function step4dgsBeam(
  state: Beam4dgsState,
  dt: number,
  tipTargetY = 0.42,
  stiffnessScale = 1.0
): Beam4dgsState {
  const substeps = 6;
  const h = clampVal(dt, 0.001, 0.035) / substeps;
  const cols = state.cols;
  const tipBotIdx = cols - 1;
  const tipTopIdx = 2 * cols - 1;

  for (let sub = 0; sub < substeps; sub++) {
    const fx = new Array<number>(state.nodes.length).fill(0);
    const fy = new Array<number>(state.nodes.length).fill(0);

    // Gravity + damping
    for (let i = 0; i < state.nodes.length; i++) {
      const n = state.nodes[i];
      fy[i] -= 1.2;
      fx[i] -= 3.8 * n.vx;
      fy[i] -= 3.8 * n.vy;
    }

    // Spring forces
    for (const sp of state.springs) {
      const na = state.nodes[sp.a];
      const nb = state.nodes[sp.b];
      const dx = nb.x - na.x;
      const dy = nb.y - na.y;
      const len = Math.hypot(dx, dy) || 1e-8;
      const fMag = sp.k * stiffnessScale * (len - sp.restLen);
      const ux = dx / len;
      const uy = dy / len;
      fx[sp.a] += fMag * ux;
      fy[sp.a] += fMag * uy;
      fx[sp.b] -= fMag * ux;
      fy[sp.b] -= fMag * uy;
    }

    // Tip pull force toward draggable handle Y
    const tipMidY = 0.5 * (state.nodes[tipBotIdx].y + state.nodes[tipTopIdx].y);
    const tipPull = 48.0 * (tipTargetY - tipMidY);
    fy[tipBotIdx] += tipPull * 0.5;
    fy[tipTopIdx] += tipPull * 0.5;

    for (let i = 0; i < state.nodes.length; i++) {
      const n = state.nodes[i];
      if (n.pinned) {
        n.vx = 0;
        n.vy = 0;
        n.x = n.restX;
        n.y = n.restY;
        continue;
      }
      n.vx += h * fx[i];
      n.vy += h * fy[i];
      n.x += h * n.vx;
      n.y += h * n.vy;
      // Keep displacement bounded safely so cells never invert
      n.y = clampVal(n.y, -1.05, 1.05);
    }
  }

  state.time += dt;
  update4dgsSplatsFromNodes(state);
  return state;
}
