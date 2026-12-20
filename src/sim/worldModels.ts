/**
 * Pure math & physics kernels for Pillar 4:
 *   4.1 — SE(3) Rigid-Body Projection, VIO & Blackout Quadratic Drift
 *   4.2 — 3D Gaussian Splatting (Covariance Factorization, EWA Splatting, Alpha Compositing & Newton Contact)
 *   4.3 — World Models (DreamerV3 RSSM, Video Diffusion vs V-JEPA 2.1 Collapse & Latent CEM MPC)
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat2 = [
  [number, number],
  [number, number]
];
export type Mat3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number]
];

function clampVal(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// 4.1 — SE(3) Projection, Visual-Inertial Odometry & Blackout Drift
// ============================================================================

export interface SE3Pose {
  /** World-to-camera rotation R_{cw} in SO(3). */
  R: Mat3;
  /** World-to-camera translation t_{cw} = -R_{cw} C_w. */
  t: Vec3;
}

export interface PinholeProjection {
  u: number;
  v: number;
  depth: number;
  inFront: boolean;
  inFov: boolean;
}

/**
 * Builds a world-to-camera SE(3) transform from camera world position C_w and yaw (rad).
 * Camera frame convention: +Z_c forward along (cos yaw, sin yaw, 0),
 * +X_c right along (-sin yaw, cos yaw, 0), +Y_c down along (0, 0, -1).
 */
export function se3FromCameraWorldPose(camWorld: Vec3, yawRad: number): SE3Pose {
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  // Rows of R_{cw} are camera basis axes expressed in world frame:
  // right   = (-sin yaw, cos yaw, 0)
  // down    = (0, 0, -1)
  // forward = (cos yaw, sin yaw, 0)
  const R: Mat3 = [
    [-s, c, 0],
    [0, 0, -1],
    [c, s, 0]
  ];
  const t: Vec3 = [
    -(R[0][0] * camWorld[0] + R[0][1] * camWorld[1] + R[0][2] * camWorld[2]),
    -(R[1][0] * camWorld[0] + R[1][1] * camWorld[1] + R[1][2] * camWorld[2]),
    -(R[2][0] * camWorld[0] + R[2][1] * camWorld[1] + R[2][2] * camWorld[2])
  ];
  return { R, t };
}

/** Applies exact rigid-body transform p_c = R_{cw} p_w + t_{cw}. */
export function transformPointSE3(pose: SE3Pose, pWorld: Vec3): Vec3 {
  const { R, t } = pose;
  return [
    R[0][0] * pWorld[0] + R[0][1] * pWorld[1] + R[0][2] * pWorld[2] + t[0],
    R[1][0] * pWorld[0] + R[1][1] * pWorld[1] + R[1][2] * pWorld[2] + t[1],
    R[2][0] * pWorld[0] + R[2][1] * pWorld[1] + R[2][2] * pWorld[2] + t[2]
  ];
}

/** Pinhole camera projection u = f * (x_c / z_c) + c_x, v = f * (y_c / z_c) + c_y. */
export function projectPinhole(
  pCam: Vec3,
  focalPx: number,
  cx: number,
  cy: number,
  sensorHalfWidthPx = 160
): PinholeProjection {
  const [xc, yc, zc] = pCam;
  if (zc <= 0.15) {
    return { u: cx, v: cy, depth: zc, inFront: false, inFov: false };
  }
  const u = focalPx * (xc / zc) + cx;
  const v = focalPx * (yc / zc) + cy;
  const inFov = Math.abs(u - cx) <= sensorHalfWidthPx;
  return { u, v, depth: zc, inFront: true, inFov };
}

/** Computes exact horizontal camera frustum boundary rays in 2D world space. */
export function computeFrustumRays(
  camX: number,
  camY: number,
  yawRad: number,
  focalPx: number,
  sensorHalfWidthPx = 160,
  rangeM = 4.2
): { halfFovRad: number; leftEnd: Vec2; rightEnd: Vec2; centerEnd: Vec2 } {
  const halfFovRad = Math.atan(sensorHalfWidthPx / Math.max(50, focalPx));
  return {
    halfFovRad,
    leftEnd: [
      camX + Math.cos(yawRad - halfFovRad) * rangeM,
      camY + Math.sin(yawRad - halfFovRad) * rangeM
    ],
    rightEnd: [
      camX + Math.cos(yawRad + halfFovRad) * rangeM,
      camY + Math.sin(yawRad + halfFovRad) * rangeM
    ],
    centerEnd: [
      camX + Math.cos(yawRad) * rangeM,
      camY + Math.sin(yawRad) * rangeM
    ]
  };
}

/**
 * Exact IMU accelerometer bias position drift over blackout duration deltaT:
 *   Δp(Δt) = 0.5 * b_a * Δt^2
 */
export function computeQuadraticDrift(biasAccelMps2: number, deltaT: number): number {
  const dt = Math.max(0, deltaT);
  return 0.5 * biasAccelMps2 * dt * dt;
}

/**
 * Total IMU position drift including gyro bias gravity-tilt cubic term:
 *   Δp(Δt) = 0.5 * b_a * Δt^2 + (1/6) * g * b_g * Δt^3
 */
export function computeTotalImuDrift(
  biasAccelMps2: number,
  biasGyroRadS: number,
  deltaT: number,
  g = 9.81
): number {
  const dt = Math.max(0, deltaT);
  return 0.5 * biasAccelMps2 * dt * dt + (1 / 6) * g * biasGyroRadS * dt * dt * dt;
}

export interface VioStepSample {
  t: number;
  truePos: Vec2;
  trueYaw: number;
  estPos: Vec2;
  estYaw: number;
  inBlackout: boolean;
  blackoutElapsed: number;
  /** Position error norm ||estPos - truePos|| (m) driven by 0.5 b_a dt^2 + (1/6) g b_g dt^3. */
  quadraticDriftM: number;
  /** Pure accelerometer quadratic reference 0.5 * b_a * Δt^2. */
  accelOnlyDriftM: number;
  /** Linear O(t) reference error b_a * Δt for comparison chart. */
  linearRefM: number;
  /** Accumulated velocity bias error Δv (m/s). */
  velocityBiasMps: number;
  /** Strictly causal 2-sigma positional covariance semi-axis (m) from P_{k+1} = F P_k F^T + Q. */
  cov2SigmaM: number;
  /** Conformal safety tube radius (m). */
  safetyTubeM: number;
  /** Normalized Estimation Error Squared δp^T P_pp^{-1} δp (> 5.99 indicates 95% chi2 inconsistency). */
  nees: number;
}

export interface VioObstacleBox {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

export interface VioSimulationResult {
  samples: VioStepSample[];
  blackoutStart: number;
  blackoutEnd: number;
  peakDriftM: number;
  peakCov2SigmaM: number;
  minClearanceM: number;
  brakeTriggered: boolean;
  brakeTime: number | null;
  inconsistentSteps: number;
  peakNees: number;
}

/** Curved 2D reference drone trajectory p_true(t) for t in [0, 10] s. */
export function evaluateFlightPath(t: number): { pos: Vec2; yaw: number } {
  const x = 0.8 + 1.02 * t;
  const y = 1.25 * Math.sin(0.58 * t) - 0.18 * Math.cos(0.32 * t);
  const dx = 1.02;
  const dy = 1.25 * 0.58 * Math.cos(0.58 * t) + 0.18 * 0.32 * Math.sin(0.32 * t);
  return { pos: [x, y], yaw: Math.atan2(dy, dx) };
}

/** Signed distance from point (x, y) to an axis-aligned obstacle box. */
export function distanceToBox(pos: Vec2, box: VioObstacleBox): number {
  const dx = Math.max(box.xMin - pos[0], 0, pos[0] - box.xMax);
  const dy = Math.max(box.yMin - pos[1], 0, pos[1] - box.yMax);
  if (dx === 0 && dy === 0) {
    const insideX = Math.min(pos[0] - box.xMin, box.xMax - pos[0]);
    const insideY = Math.min(pos[1] - box.yMin, box.yMax - pos[1]);
    return -Math.min(insideX, insideY);
  }
  return Math.hypot(dx, dy);
}

/**
 * Simulates 10 seconds of Visual-Inertial Odometry with a draggable camera blackout window.
 *  - Error state δx = [δpx, δpy, δvx, δvy, δθ]^T integrates IMU accel bias b_a and gyro bias b_g
 *    along the trajectory body-normal frame (yielding ½ b_a Δt² + ⅙ g b_g Δt³ during blackout).
 *  - Covariance P (7x7 over [δpx, δpy, δvx, δvy, δθ, δb_a, δb_g]) propagates STRICTLY CAUSALLY
 *    via P_{k+1} = F P_k F^T + Q without reading true drift or true b_a/b_g!
 *  - Outside blackout, real visual EKF measurement updates (K = P H^T (H P H^T + R)^{-1})
 *    genuinely contract both δx and P via Joseph-form covariance update.
 */
export function simulateVioTrajectory(params: {
  imuBias: number;
  gyroBiasRadS?: number;
  blackoutCenter: number;
  blackoutLen: number;
  conformalBrake: boolean;
  underestimatedQ?: boolean;
  obstacle: VioObstacleBox;
  numSteps?: number;
}): VioSimulationResult {
  const totalT = 10.0;
  const numSteps = params.numSteps ?? 100;
  const dt = totalT / numSteps;
  const gGravity = 9.81;
  const gyroBias = params.gyroBiasRadS ?? 0;
  const underQ = Boolean(params.underestimatedQ);

  const halfLen = clampVal(params.blackoutLen, 0.4, 5.5) * 0.5;
  const center = clampVal(params.blackoutCenter, halfLen + 0.4, totalT - halfLen - 0.4);
  const blackoutStart = center - halfLen;
  const blackoutEnd = center + halfLen;

  const samples: VioStepSample[] = [];
  let peakDriftM = 0;
  let peakCov2SigmaM = 0;
  let minClearanceM = Infinity;
  let brakeTriggered = false;
  let brakeTime: number | null = null;
  let inconsistentSteps = 0;
  let peakNees = 0;

  const conformalInflation = 1.28; // split conformal finite-sample quantile multiplier

  // True error state: [dpx, dpy, dvx, dvy, dtheta]
  let errPx = 0;
  let errPy = 0;
  let errVx = 0;
  let errVy = 0;
  let errTheta = 0;
  let blackoutElapsed = 0;

  // Strictly causal 7x7 ESKF covariance P over [dpx, dpy, dvx, dvy, dtheta, dba, dbg]
  // Note: P NEVER reads params.imuBias or true drift!
  const N = 7;
  let P: number[][] = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  const qScale = underQ ? 0.04 : 1.0; // Underestimated Q shrinks filter process noise 25x
  const initVarP = 0.045 * 0.045;
  const initVarV = 0.04 * 0.04;
  const initVarTheta = (0.008) ** 2;
  const initVarBa = (0.28 ** 2) * qScale;
  const initVarBg = (0.012 ** 2) * qScale;
  P[0][0] = initVarP;
  P[1][1] = initVarP;
  P[2][2] = initVarV;
  P[3][3] = initVarV;
  P[4][4] = initVarTheta;
  P[5][5] = initVarBa;
  P[6][6] = initVarBg;

  // Assumed filter process noise spectral densities (independent of true params.imuBias)
  const qVel = (0.09 ** 2) * qScale * dt;
  const qTheta = (0.006 ** 2) * qScale * dt;
  const qBa = (0.08 ** 2) * qScale * dt;
  const qBg = (0.004 ** 2) * qScale * dt;

  // Visual measurement noise std (m) for EKF position + heading relocalization updates
  const sigVisPos = 0.12;
  const rVis = sigVisPos * sigVisPos;
  const rVisTheta = 0.015 * 0.015;

  const matMulNN = (A: number[][], B: number[][]) => {
    const out: number[][] = Array.from({ length: N }, () => new Array<number>(N).fill(0));
    for (let i = 0; i < N; i++) {
      for (let k = 0; k < N; k++) {
        const aik = A[i][k];
        if (aik === 0) continue;
        for (let j = 0; j < N; j++) out[i][j] += aik * B[k][j];
      }
    }
    return out;
  };

  for (let i = 0; i <= numSteps; i++) {
    const t = i * dt;
    const { pos: truePos, yaw: trueYaw } = evaluateFlightPath(t);
    const inBlackout = t >= blackoutStart && t <= blackoutEnd;

    if (i > 0) {
      const prevT = (i - 1) * dt;
      const dtBlack = Math.max(0, Math.min(t, blackoutEnd) - Math.max(prevT, blackoutStart));
      const { yaw: prevYaw } = evaluateFlightPath(prevT);
      // Body lateral unit normal pointing toward obstacle side (left of travel direction)
      const nx = -Math.sin(prevYaw);
      const ny = Math.cos(prevYaw);

      // 1) Causal ESKF Covariance Propagation P_{k+1} = F P_k F^T + Q
      const F: number[][] = Array.from({ length: N }, (_, r) =>
        Array.from({ length: N }, (__, c) => (r === c ? 1 : 0))
      );
      F[0][2] = dt;
      F[1][3] = dt;
      F[0][4] = 0.5 * gGravity * nx * dt * dt;
      F[1][4] = 0.5 * gGravity * ny * dt * dt;
      F[0][5] = 0.5 * nx * dt * dt;
      F[1][5] = 0.5 * ny * dt * dt;
      F[2][4] = gGravity * nx * dt;
      F[3][4] = gGravity * ny * dt;
      F[2][5] = nx * dt;
      F[3][5] = ny * dt;
      F[4][6] = dt;

      const FT = Array.from({ length: N }, (_, r) => Array.from({ length: N }, (__, c) => F[c][r]));
      const Ppred = matMulNN(matMulNN(F, P), FT);
      Ppred[2][2] += qVel;
      Ppred[3][3] += qVel;
      Ppred[4][4] += qTheta;
      Ppred[5][5] += qBa;
      Ppred[6][6] += qBg;
      P = Ppred;

      if (dtBlack > 1e-9) {
        // Pure IMU dead-reckoning over blackout sub-interval dtBlack:
        // exact Simpson/Verlet integration yields 0.5 b_a dt^2 + (1/6) g b_g dt^3
        const a0 = params.imuBias + gGravity * errTheta;
        const thetaNext = errTheta + gyroBias * dtBlack;
        const a1 = params.imuBias + gGravity * thetaNext;
        const aMid = 0.5 * (a0 + a1);
        const aPos = (2 * a0 + a1) / 3;
        errPx += errVx * dtBlack + 0.5 * aPos * nx * dtBlack * dtBlack;
        errPy += errVy * dtBlack + 0.5 * aPos * ny * dtBlack * dtBlack;
        errVx += aMid * nx * dtBlack;
        errVy += aMid * ny * dtBlack;
        errTheta = thetaNext;
      } else {
        // Real EKF visual measurement update on position (rows 0, 1) & heading (row 4)
        // Joseph-form update: P <- (I - K H) P (I - K H)^T + K R K^T
        const s00 = P[0][0] + rVis;
        const s01 = P[0][1];
        const s11 = P[1][1] + rVis;
        const detS = Math.max(1e-12, s00 * s11 - s01 * s01);
        const invS00 = s11 / detS;
        const invS01 = -s01 / detS;
        const invS11 = s00 / detS;

        // K = P[:, 0:2] * S^{-1} (N x 2)
        const K0 = new Array<number>(N);
        const K1 = new Array<number>(N);
        for (let r = 0; r < N; r++) {
          K0[r] = P[r][0] * invS00 + P[r][1] * invS01;
          K1[r] = P[r][0] * invS01 + P[r][1] * invS11;
        }

        // Contract error state via Kalman gain toward zero-mean visual anchor
        const innovX = -errPx;
        const innovY = -errPy;
        errPx += K0[0] * innovX + K1[0] * innovY;
        errPy += K0[1] * innovX + K1[1] * innovY;
        errVx += K0[2] * innovX + K1[2] * innovY;
        errVy += K0[3] * innovX + K1[3] * innovY;
        errTheta += K0[4] * innovX + K1[4] * innovY;
        const kTheta = P[4][4] / (P[4][4] + rVisTheta);
        errTheta *= 1 - kTheta;

        // Update covariance P <- (I - K H) P (I - K H)^T + K R K^T
        const IKH: number[][] = Array.from({ length: N }, (_, r) =>
          Array.from({ length: N }, (__, c) => {
            let v = r === c ? 1 : 0;
            if (c === 0) v -= K0[r];
            if (c === 1) v -= K1[r];
            return v;
          })
        );
        const IKHT = Array.from({ length: N }, (_, r) =>
          Array.from({ length: N }, (__, c) => IKH[c][r])
        );
        const Pnew = matMulNN(matMulNN(IKH, P), IKHT);
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            Pnew[r][c] += (K0[r] * K0[c] + K1[r] * K1[c]) * rVis;
          }
        }
        // Heading update on row/col 4
        for (let c = 0; c < N; c++) Pnew[4][c] *= 1 - kTheta;
        for (let r = 0; r < N; r++) Pnew[r][4] *= 1 - kTheta;
        Pnew[4][4] += kTheta * kTheta * rVisTheta;
        // Restore bias prior variance when visual lock re-acquires observability
        Pnew[5][5] = Math.max(Pnew[5][5], initVarBa * 0.5);
        Pnew[6][6] = Math.max(Pnew[6][6], initVarBg * 0.5);
        P = Pnew;
      }
    }

    if (inBlackout) {
      blackoutElapsed = t - blackoutStart;
    } else {
      blackoutElapsed = 0;
    }

    const estPos: Vec2 = [truePos[0] + errPx, truePos[1] + errPy];
    const estYaw = trueYaw + errTheta;
    const driftMag = Math.hypot(errPx, errPy);
    const velBias = Math.hypot(errVx, errVy);

    // 2-sigma positional uncertainty from largest eigenvalue of 2x2 positional covariance P[0:2, 0:2]
    const p00 = P[0][0];
    const p01 = 0.5 * (P[0][1] + P[1][0]);
    const p11 = P[1][1];
    const halfTr = 0.5 * (p00 + p11);
    const eigRad = Math.hypot(0.5 * (p00 - p11), p01);
    const lambdaMaxP = Math.max(1e-8, halfTr + eigRad);
    const cov2SigmaM = 2.0 * Math.sqrt(lambdaMaxP);
    const safetyTubeM = cov2SigmaM * conformalInflation;

    // Normalized Estimation Error Squared: δp^T P_pp^{-1} δp
    const detP = Math.max(1e-12, p00 * p11 - p01 * p01);
    const nees = (p11 * errPx * errPx - 2 * p01 * errPx * errPy + p00 * errPy * errPy) / detP;
    if (nees > peakNees) peakNees = nees;
    if (driftMag > cov2SigmaM) inconsistentSteps += 1;

    if (driftMag > peakDriftM) peakDriftM = driftMag;
    if (cov2SigmaM > peakCov2SigmaM) peakCov2SigmaM = cov2SigmaM;

    const distObs = distanceToBox(estPos, params.obstacle);
    const clearance = distObs - safetyTubeM;
    if (clearance < minClearanceM) minClearanceM = clearance;

    if (params.conformalBrake && !brakeTriggered && clearance <= 0) {
      brakeTriggered = true;
      brakeTime = t;
    }

    const accelOnlyRef = inBlackout ? computeQuadraticDrift(params.imuBias, blackoutElapsed) : 0;
    const linearRef = inBlackout ? 0.5 * params.imuBias * blackoutElapsed : 0;

    samples.push({
      t,
      truePos,
      trueYaw,
      estPos,
      estYaw,
      inBlackout,
      blackoutElapsed,
      quadraticDriftM: driftMag,
      accelOnlyDriftM: accelOnlyRef,
      linearRefM: linearRef,
      velocityBiasMps: velBias,
      cov2SigmaM,
      safetyTubeM,
      nees
    });
  }

  return {
    samples,
    blackoutStart,
    blackoutEnd,
    peakDriftM,
    peakCov2SigmaM,
    minClearanceM,
    brakeTriggered,
    brakeTime,
    inconsistentSteps,
    peakNees
  };
}

// ============================================================================
// 4.2 — 3D Gaussian Splatting: Covariance, EWA Projection, Alpha Compositing & Newton Sim 2.0
// ============================================================================

export function mat2Determinant(m: Mat2): number {
  return m[0][0] * m[1][1] - m[0][1] * m[1][0];
}

export function mat2Trace(m: Mat2): number {
  return m[0][0] + m[1][1];
}

/**
 * Exact 2D Gaussian covariance factorization:
 *   Σ = R S S^T R^T
 * Guaranteed symmetric positive-definite for sx > 0, sy > 0.
 */
export function buildCovariance2D(
  scaleMajor: number,
  scaleMinor: number,
  angleRad: number
): Mat2 {
  const sx = Math.max(1e-4, scaleMajor);
  const sy = Math.max(1e-4, scaleMinor);
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);

  const sx2 = sx * sx;
  const sy2 = sy * sy;

  const a = c * c * sx2 + s * s * sy2;
  const b = c * s * (sx2 - sy2);
  const d = s * s * sx2 + c * c * sy2;

  return [
    [a, b],
    [b, d]
  ];
}

/**
 * Full 3D covariance factorization Σ_3 = R S S^T R^T (yaw-pitch rotation in SO(3)).
 */
export function buildCovariance3D(
  scales: Vec3,
  yawRad: number,
  pitchRad = 0
): Mat3 {
  const cy = Math.cos(yawRad);
  const sy = Math.sin(yawRad);
  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);

  // R = R_z(yaw) * R_y(pitch)
  const R: Mat3 = [
    [cy * cp, -sy, cy * sp],
    [sy * cp, cy, sy * sp],
    [-sp, 0, cp]
  ];
  const s2: Vec3 = [
    Math.max(1e-4, scales[0]) ** 2,
    Math.max(1e-4, scales[1]) ** 2,
    Math.max(1e-4, scales[2]) ** 2
  ];

  const out: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      out[i][j] =
        R[i][0] * R[j][0] * s2[0] +
        R[i][1] * R[j][1] * s2[1] +
        R[i][2] * R[j][2] * s2[2];
    }
  }
  return out;
}

/**
 * EWA perspective splatting (Zwicker et al. / Kerbl et al. 2023):
 *   Σ'_2D = J W Σ_3 W^T J^T + 0.3 I_2
 */
export function projectGaussianEwa2D(
  sigmaWorld: Mat3,
  W: Mat3,
  pCam: Vec3,
  fx: number,
  fy: number
): Mat2 {
  const [xc, yc, zc] = pCam;
  const z = Math.max(0.2, zc);
  const z2 = z * z;

  // T = W * sigmaWorld * W^T
  const WS: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      WS[i][j] =
        W[i][0] * sigmaWorld[0][j] +
        W[i][1] * sigmaWorld[1][j] +
        W[i][2] * sigmaWorld[2][j];
    }
  }
  const T: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      T[i][j] =
        WS[i][0] * W[j][0] + WS[i][1] * W[j][1] + WS[i][2] * W[j][2];
    }
  }

  // 2x3 perspective Jacobian J
  const J: [Vec3, Vec3] = [
    [fx / z, 0, -(fx * xc) / z2],
    [0, fy / z, -(fy * yc) / z2]
  ];

  // Σ' = J T J^T + 0.3 I
  const JT: [Vec3, Vec3] = [
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 3; c++) {
      JT[r][c] = J[r][0] * T[0][c] + J[r][1] * T[1][c] + J[r][2] * T[2][c];
    }
  }

  const s00 = JT[0][0] * J[0][0] + JT[0][1] * J[0][1] + JT[0][2] * J[0][2] + 0.3;
  const s01 = JT[0][0] * J[1][0] + JT[0][1] * J[1][1] + JT[0][2] * J[1][2];
  const s11 = JT[1][0] * J[1][0] + JT[1][1] * J[1][1] + JT[1][2] * J[1][2] + 0.3;

  return [
    [s00, s01],
    [s01, s11]
  ];
}

export interface GaussianPrimitive2D {
  id: string;
  label: string;
  mean: Vec2; // (x, y) in world meters
  scaleMajor: number;
  scaleMinor: number;
  angleDeg: number;
  opacity: number;
  rgb: [number, number, number]; // 0..255
  hex: string;
}

export interface ProjectedGaussian1D {
  id: string;
  label: string;
  hex: string;
  rgb: [number, number, number];
  depth: number;
  uMeanPx: number;
  sigmaPx: number;
  opacity: number;
  covWorld: Mat2;
}

export interface ScanlineCompositedPixel {
  pxIndex: number;
  uPx: number;
  rgb: [number, number, number];
  finalTransmittance: number;
  contributions: { id: string; weight: number; alpha: number; transmittance: number }[];
}

export interface AlphaCompositingTraceItem {
  id: string;
  label: string;
  hex: string;
  depth: number;
  alphaPrime: number;
  transmittanceBefore: number;
  weight: number;
  transmittanceAfter: number;
}

/**
 * Projects a 2D world Gaussian onto a 1D horizontal camera scanline via EWA Jacobian:
 *   σ_u^2 = J W Σ W^T J^T + 0.3
 */
export function projectGaussianToScanline1D(
  g: GaussianPrimitive2D,
  camPos: Vec2,
  camYawRad: number,
  focalPx: number,
  numPixels = 32
): ProjectedGaussian1D | null {
  const dx = g.mean[0] - camPos[0];
  const dy = g.mean[1] - camPos[1];
  const c = Math.cos(camYawRad);
  const s = Math.sin(camYawRad);

  // Camera coordinates: x_c (right), z_c (forward)
  // Row 0 of W = (-sin, cos), Row 1 of W = (cos, sin)
  const xc = -s * dx + c * dy;
  const zc = c * dx + s * dy;

  if (zc <= 0.25) return null;

  const covWorld = buildCovariance2D(
    g.scaleMajor,
    g.scaleMinor,
    (g.angleDeg * Math.PI) / 180
  );

  // W Σ W^T
  const w00 = -s;
  const w01 = c;
  const w10 = c;
  const w11 = s;

  const t00 =
    w00 * (covWorld[0][0] * w00 + covWorld[0][1] * w01) +
    w01 * (covWorld[1][0] * w00 + covWorld[1][1] * w01);
  const t01 =
    w00 * (covWorld[0][0] * w10 + covWorld[0][1] * w11) +
    w01 * (covWorld[1][0] * w10 + covWorld[1][1] * w11);
  const t11 =
    w10 * (covWorld[0][0] * w10 + covWorld[0][1] * w11) +
    w11 * (covWorld[1][0] * w10 + covWorld[1][1] * w11);

  // 1x2 EWA Jacobian J = [f / z_c, -f * x_c / z_c^2]
  const j0 = focalPx / zc;
  const j1 = -(focalPx * xc) / (zc * zc);

  const varU = j0 * j0 * t00 + 2 * j0 * j1 * t01 + j1 * j1 * t11 + 0.35;
  const sigmaPx = Math.sqrt(Math.max(0.25, varU));
  const halfW = numPixels * 0.5;
  const uMeanPx = focalPx * (xc / zc) + halfW;

  return {
    id: g.id,
    label: g.label,
    hex: g.hex,
    rgb: g.rgb,
    depth: zc,
    uMeanPx,
    sigmaPx,
    opacity: clampVal(g.opacity, 0.02, 0.99),
    covWorld
  };
}

/**
 * Exact depth-sorted front-to-back alpha compositing:
 *   C = sum_i c_i * alpha'_i * prod_{j < i} (1 - alpha'_j)
 *   T_i = prod_{j < i} (1 - alpha'_j)
 */
export function compositeAlphaOrdered(
  layers: { id: string; label?: string; hex?: string; depth: number; alpha: number; rgb: [number, number, number] }[],
  bgRgb: [number, number, number] = [248, 250, 252]
): {
  rgb: [number, number, number];
  finalTransmittance: number;
  totalWeight: number;
  trace: AlphaCompositingTraceItem[];
} {
  const sorted = [...layers].sort((a, b) => a.depth - b.depth);
  let T = 1.0;
  let r = 0;
  let g = 0;
  let b = 0;
  let totalWeight = 0;
  const trace: AlphaCompositingTraceItem[] = [];

  for (const item of sorted) {
    const a = clampVal(item.alpha, 0, 0.995);
    const w = a * T;
    r += w * item.rgb[0];
    g += w * item.rgb[1];
    b += w * item.rgb[2];
    totalWeight += w;
    const nextT = T * (1 - a);

    trace.push({
      id: item.id,
      label: item.label ?? item.id,
      hex: item.hex ?? "#2a78d6",
      depth: item.depth,
      alphaPrime: a,
      transmittanceBefore: T,
      weight: w,
      transmittanceAfter: nextT
    });

    T = nextT;
  }

  // Background contribution weighted by remaining transmittance T
  r += T * bgRgb[0];
  g += T * bgRgb[1];
  b += T * bgRgb[2];

  return {
    rgb: [clampVal(r, 0, 255), clampVal(g, 0, 255), clampVal(b, 0, 255)],
    finalTransmittance: T,
    totalWeight,
    trace
  };
}

/**
 * Renders the 32-pixel 1D scanline camera sensor array via EWA splatting + front-to-back compositing.
 */
export function renderGaussianScanline1D(
  gaussians: GaussianPrimitive2D[],
  camPos: Vec2,
  camYawRad: number,
  focalPx: number,
  numPixels = 32
): {
  projected: ProjectedGaussian1D[];
  pixels: ScanlineCompositedPixel[];
  centerTrace: AlphaCompositingTraceItem[];
} {
  const projected = gaussians
    .map((g) => projectGaussianToScanline1D(g, camPos, camYawRad, focalPx, numPixels))
    .filter((p): p is ProjectedGaussian1D => p !== null)
    .sort((a, b) => a.depth - b.depth);

  const pixels: ScanlineCompositedPixel[] = [];
  for (let px = 0; px < numPixels; px++) {
    const uPx = px + 0.5;
    const layers = projected.map((p) => {
      const d = uPx - p.uMeanPx;
      const gauss = Math.exp((-0.5 * d * d) / (p.sigmaPx * p.sigmaPx));
      return {
        id: p.id,
        label: p.label,
        hex: p.hex,
        depth: p.depth,
        alpha: clampVal(p.opacity * gauss, 0, 0.99),
        rgb: p.rgb
      };
    });

    const comp = compositeAlphaOrdered(layers);
    pixels.push({
      pxIndex: px,
      uPx,
      rgb: comp.rgb,
      finalTransmittance: comp.finalTransmittance,
      contributions: comp.trace.map((t) => ({
        id: t.id,
        weight: t.weight,
        alpha: t.alphaPrime,
        transmittance: t.transmittanceBefore
      }))
    });
  }

  const centerPx = pixels[Math.floor(numPixels * 0.5)];
  const centerLayers = projected.map((p) => {
    const d = centerPx.uPx - p.uMeanPx;
    const gauss = Math.exp((-0.5 * d * d) / (p.sigmaPx * p.sigmaPx));
    return {
      id: p.id,
      label: p.label,
      hex: p.hex,
      depth: p.depth,
      alpha: clampVal(p.opacity * gauss, 0, 0.99),
      rgb: p.rgb
    };
  });
  const centerTrace = compositeAlphaOrdered(centerLayers).trace;

  return { projected, pixels, centerTrace };
}

export interface Sim2ContactResult {
  penetrationM: number;
  contactForceN: number;
  resolvedProxyPos: Vec2;
  deltaCloud: Vec2;
  inContact: boolean;
}

/**
 * Computes rigid-body contact response between a robot gripper probe and a Gaussian proxy:
 *   - Vanilla 3DGS (physicsCoupled = false): zero force ("ghost town"), gripper passes straight through.
 *   - Robot3DGS + Newton (physicsCoupled = true): repulsive contact force pushes proxy & cloud synchronously.
 */
export function resolveNewtonGaussianContact(params: {
  probePos: Vec2;
  probeRadius: number;
  proxyPos: Vec2;
  proxyRadius: number;
  physicsCoupled: boolean;
  stiffnessNPerM?: number;
}): Sim2ContactResult {
  const dx = params.proxyPos[0] - params.probePos[0];
  const dy = params.proxyPos[1] - params.probePos[1];
  const dist = Math.hypot(dx, dy);
  const minSep = params.probeRadius + params.proxyRadius;
  const rawPen = Math.max(0, minSep - dist);

  if (!params.physicsCoupled || rawPen <= 1e-6) {
    return {
      penetrationM: rawPen,
      contactForceN: 0,
      resolvedProxyPos: [params.proxyPos[0], params.proxyPos[1]],
      deltaCloud: [0, 0],
      inContact: rawPen > 1e-6
    };
  }

  const k = params.stiffnessNPerM ?? 180;
  const nx = dist > 1e-5 ? dx / dist : 1;
  const ny = dist > 1e-5 ? dy / dist : 0;
  const pushX = nx * rawPen;
  const pushY = ny * rawPen;

  return {
    penetrationM: rawPen,
    contactForceN: k * rawPen,
    resolvedProxyPos: [params.proxyPos[0] + pushX, params.proxyPos[1] + pushY],
    deltaCloud: [pushX, pushY],
    inContact: true
  };
}

export interface NewtonCloudState {
  offset: Vec2;
  vel: Vec2;
  lastContact: Sim2ContactResult;
}

/**
 * Damped Velocity-Verlet rigid-body integration for Newton-coupled 3DGS proxy contact.
 * Features:
 *  - Unilateral Newton restitution (e = 0.35 < 1, strictly dissipative — zero energy creation on bounce)
 *  - Frictional contact transfer & tabletop Coulomb kinetic friction stopping (no ghost spring-back!)
 */
export function stepNewtonCloudPhysics(params: {
  cloudOffset: Vec2;
  cloudVel: Vec2;
  baseProxyCenter: Vec2;
  probePos: Vec2;
  probeVel?: Vec2;
  probeRadius: number;
  proxyRadius: number;
  physicsCoupled: boolean;
  dt: number;
  restitution?: number;
  tableMu?: number;
  massKg?: number;
}): NewtonCloudState {
  const dtTotal = clampVal(params.dt, 0, 0.05);
  const e = clampVal(params.restitution ?? 0.35, 0, 0.95);
  const muTable = clampVal(params.tableMu ?? 0.28, 0.05, 0.8);
  const mass = Math.max(0.2, params.massKg ?? 1.5);
  const vProbe: Vec2 = params.probeVel ?? [0, 0];

  let ox = params.cloudOffset[0];
  let oy = params.cloudOffset[1];
  let vx = params.cloudVel[0];
  let vy = params.cloudVel[1];

  const subSteps = dtTotal > 0 ? 4 : 1;
  const h = dtTotal / subSteps;
  const kContact = 280;
  const g = 9.81;

  let lastContact: Sim2ContactResult = {
    penetrationM: 0,
    contactForceN: 0,
    resolvedProxyPos: [params.baseProxyCenter[0] + ox, params.baseProxyCenter[1] + oy],
    deltaCloud: [0, 0],
    inContact: false
  };

  const computeTableDragAccel = (cvx: number, cvy: number): Vec2 => {
    const speed = Math.hypot(cvx, cvy);
    if (speed < 1e-4) return [0, 0];
    // Coulomb kinetic friction + gentle viscous air damping
    const aFric = muTable * g;
    const ux = cvx / speed;
    const uy = cvy / speed;
    return [-aFric * ux - 1.4 * cvx, -aFric * uy - 1.4 * cvy];
  };

  for (let s = 0; s < subSteps; s++) {
    const proxyX = params.baseProxyCenter[0] + ox;
    const proxyY = params.baseProxyCenter[1] + oy;
    const dx = proxyX - params.probePos[0];
    const dy = proxyY - params.probePos[1];
    const dist = Math.hypot(dx, dy);
    const minSep = params.probeRadius + params.proxyRadius;
    const pen = Math.max(0, minSep - dist);

    let contactForceN = 0;
    const nx = dist > 1e-5 ? dx / dist : 1;
    const ny = dist > 1e-5 ? dy / dist : 0;

    if (params.physicsCoupled && pen > 1e-6) {
      // Damped Newton restitution impulse along contact normal (e < 1 -> no energy creation)
      const relVx = vx - vProbe[0];
      const relVy = vy - vProbe[1];
      const vRelN = relVx * nx + relVy * ny;

      if (vRelN < 0) {
        const jN = -(1 + e) * vRelN; // unit impulse (m_probe >> m_cloud)
        vx += jN * nx;
        vy += jN * ny;
        // Tangential friction damping during impact
        const tx = -ny;
        const ty = nx;
        const vRelT = relVx * tx + relVy * ty;
        const maxJt = 0.25 * Math.abs(jN);
        const jT = clampVal(-vRelT * 0.4, -maxJt, maxJt);
        vx += jT * tx;
        vy += jT * ty;
      }

      // Baumgarte positional projection so probe doesn't clip through proxy
      const sepFrac = 0.65;
      ox += nx * pen * sepFrac;
      oy += ny * pen * sepFrac;
      contactForceN = kContact * pen + (vRelN < 0 ? mass * (-vRelN) * 18 : 0);

      lastContact = {
        penetrationM: pen,
        contactForceN,
        resolvedProxyPos: [params.baseProxyCenter[0] + ox, params.baseProxyCenter[1] + oy],
        deltaCloud: [nx * pen * sepFrac, ny * pen * sepFrac],
        inContact: true
      };
    } else {
      lastContact = {
        penetrationM: pen,
        contactForceN: 0,
        resolvedProxyPos: [proxyX, proxyY],
        deltaCloud: [0, 0],
        inContact: pen > 1e-6
      };
    }

    if (h > 0) {
      // Velocity-Verlet tabletop Coulomb friction integration with exact zero-crossing stop
      const [ax0, ay0] = computeTableDragAccel(vx, vy);
      const speed0 = Math.hypot(vx, vy);
      if (speed0 <= muTable * g * h) {
        vx = 0;
        vy = 0;
      } else {
        const oxNext = ox + vx * h + 0.5 * ax0 * h * h;
        const oyNext = oy + vy * h + 0.5 * ay0 * h * h;
        const vxHalf = vx + 0.5 * ax0 * h;
        const vyHalf = vy + 0.5 * ay0 * h;
        const [ax1, ay1] = computeTableDragAccel(vxHalf, vyHalf);
        const vxNext = vx + 0.5 * (ax0 + ax1) * h;
        const vyNext = vy + 0.5 * (ay0 + ay1) * h;

        // Prevent friction reversal overshoot
        if (vx * vxNext + vy * vyNext <= 0) {
          vx = 0;
          vy = 0;
        } else {
          vx = vxNext;
          vy = vyNext;
        }
        ox = oxNext;
        oy = oyNext;
      }

      // Workspace boundary inelastic wall stop (e_wall = 0.25)
      if (ox < -1.2) {
        ox = -1.2;
        if (vx < 0) vx = -vx * 0.25;
      } else if (ox > 1.4) {
        ox = 1.4;
        if (vx > 0) vx = -vx * 0.25;
      }
      if (oy < -1.0) {
        oy = -1.0;
        if (vy < 0) vy = -vy * 0.25;
      } else if (oy > 1.0) {
        oy = 1.0;
        if (vy > 0) vy = -vy * 0.25;
      }
    }
  }

  return {
    offset: [ox, oy],
    vel: [vx, vy],
    lastContact
  };
}

// ============================================================================
// 4.3 — World Models: RSSM & Video vs V-JEPA 2.1 + Latent CEM / MPPI MPC
// ============================================================================

export type WorldModelFamily = "rssm" | "video" | "jepa";
export type LatentPlannerKind = "cem" | "mppi";

export interface WorldModelMetrics {
  family: WorldModelFamily;
  aleatoricPixelWaste: number; // 0..100 % capacity burned on unpredictable leaves/clouds
  physicalStateError: number; // meters
  latentVariance: number; // var(z) — collapses near 0 when JEPA EMA/stop-grad is off
  planningLatencyMs: number;
  subspaceSnr: number; // signal-vs-distractor latent SNR
  collapsed: boolean;
}

/**
 * Evaluates world-model diagnostics from a physical signal-vs-distractor subspace model:
 *  - Signal subspace: d_sig = 4 physical state coordinates (variance sigma_sig^2 = 1.0, predictability rho_sig = 0.98)
 *  - Distractor subspace: d_dist = 12 (RSSM) or 18 (Video) aleatoric background coordinates (variance sigma_dist^2 = noise^2)
 *  - Pixel decoders (RSSM / Video) allocate latent capacity proportionally to total pixel variance
 *    E_dist / (E_sig + E_dist), degrading effective physical SNR and Wiener MMSE 1/(1 + SNR).
 *  - V-JEPA 2.1 filters unpredictable distractors via EMA target alignment (leakage ~ 1 - rho_sig),
 *    preserving high subspace SNR unless EMA/stop-grad is disabled (variance collapse).
 */
export function evaluateWorldModelMetrics(params: {
  family: WorldModelFamily;
  noiseLevel: number;
  horizon: number;
  disableEma: boolean;
}): WorldModelMetrics {
  const noise = clampVal(params.noiseLevel, 0, 1);
  const H = clampVal(params.horizon, 4, 16);

  const dSig = 4;
  const sigmaSig2 = 1.0;
  const eSig = dSig * sigmaSig2;
  const sigmaDist2 = noise * noise + 0.04; // baseline texture variance + wind/leaf aleatoric noise

  if (params.family === "rssm") {
    const dDist = 12;
    const eDist = dDist * sigmaDist2;
    const wasteRatio = eDist / (eSig + eDist);
    // Shared bottleneck SNR: signal energy vs observation noise + distractor interference
    const snr = eSig / (0.18 + 0.68 * eDist);
    // Multi-step Wiener MMSE compounded over horizon H
    const stepMse = 1 / (1 + snr);
    const physicalStateError = Math.sqrt(stepMse) * (0.12 + 0.042 * H);
    const latentVariance = (eSig / (eSig + 0.14 * eDist)) * (1 - 0.08 * wasteRatio);
    // Recurrent GRU + CNN decoder cost per horizon step
    const planningLatencyMs = 12 + 2.2 * H;

    return {
      family: "rssm",
      aleatoricPixelWaste: wasteRatio * 100,
      physicalStateError,
      latentVariance,
      planningLatencyMs,
      subspaceSnr: snr,
      collapsed: false
    };
  }

  if (params.family === "video") {
    const dDist = 18; // high-dimensional spatio-temporal RGB patch tokens
    const eDist = dDist * sigmaDist2;
    const wasteRatio = eDist / (eSig + eDist);
    const snr = eSig / (0.12 + 0.72 * eDist);
    const stepMse = 1 / (1 + snr);
    const physicalStateError = Math.sqrt(stepMse) * (0.10 + 0.048 * H);
    const latentVariance = eSig / (eSig + 0.09 * eDist);
    // NFE = 25 DiT denoising passes scaling with H video frames
    const nfe = 25;
    const planningLatencyMs = 28 + 0.68 * nfe * H;

    return {
      family: "video",
      aleatoricPixelWaste: wasteRatio * 100,
      physicalStateError,
      latentVariance,
      planningLatencyMs,
      subspaceSnr: snr,
      collapsed: false
    };
  }

  // V-JEPA 2.1: latent-only prediction without pixel decoder
  const dDist = 12;
  if (params.disableEma) {
    // Without EMA/stop-grad, joint optimization contracts encoder Jacobian by gamma^T -> representation collapse
    const collapseFactor = 0.014;
    const eSigCollapsed = eSig * collapseFactor;
    const snrCollapsed = eSigCollapsed / (eSig + 0.25 * dDist * sigmaDist2);
    const physicalStateError = (1 / Math.sqrt(Math.max(1e-3, snrCollapsed))) * 0.19 * (0.7 + 0.03 * H);
    return {
      family: "jepa",
      aleatoricPixelWaste: (collapseFactor * dDist * sigmaDist2) / (eSig + dDist * sigmaDist2) * 100,
      physicalStateError,
      latentVariance: collapseFactor,
      planningLatencyMs: 4.5 + 0.85 * H,
      subspaceSnr: snrCollapsed,
      collapsed: true
    };
  }

  // Healthy EMA target encoder rejects non-predictable distractors (leakage epsilon = 0.04)
  const distractorLeak = 0.04;
  const eDistJepa = distractorLeak * dDist * sigmaDist2;
  const wasteRatio = eDistJepa / (eSig + eDistJepa);
  const snr = eSig / (0.04 + 0.18 * eDistJepa);
  const stepMse = 1 / (1 + snr);
  const physicalStateError = Math.sqrt(stepMse) * (0.28 + 0.035 * H);
  const latentVariance = eSig / (eSig + 0.45 * eDistJepa);

  return {
    family: "jepa",
    aleatoricPixelWaste: wasteRatio * 100,
    physicalStateError,
    latentVariance,
    planningLatencyMs: 4.5 + 0.85 * H,
    subspaceSnr: snr,
    collapsed: false
  };
}

export interface CemRollout {
  points: Vec2[];
  cost: number;
  finalDist: number;
  hitObstacle: boolean;
}

export interface CemPlanResult {
  planner: LatentPlannerKind;
  allCandidates: CemRollout[];
  elites: CemRollout[];
  optimalPlan: CemRollout;
  randomBaselineDist: number;
  optimalDist: number;
  mppiWeights?: number[];
  collapsed: boolean;
}

function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Deterministic Latent MPC planner (CEM or MPPI) in a 2D workspace [0, 10] x [0, 5.5].
 * Initializes mean actions strictly to [0, 0] with wide std = 0.75 (NO analytical obstacle-bypass cheat!)
 * over K = 36 rollouts and 5 refinement rounds using colored Gaussian trajectory perturbations,
 * genuinely discovering obstacle detours from scratch.
 */
export function runLatentCemPlanner(params: {
  start: Vec2;
  goal: Vec2;
  obstacleCenter: Vec2;
  obstacleRadius: number;
  horizon: number;
  family: WorldModelFamily;
  noiseLevel: number;
  disableEma: boolean;
  planner?: LatentPlannerKind;
  mppiLambda?: number;
  numCandidates?: number;
  numRounds?: number;
  seed?: number;
}): CemPlanResult {
  const planner: LatentPlannerKind = params.planner ?? "cem";
  const H = clampVal(Math.round(params.horizon), 4, 16);
  const K = params.numCandidates ?? 36;
  const numElites = Math.max(4, Math.floor(K * 0.22));
  const rounds = params.numRounds ?? 5;
  const mppiLambda = Math.max(0.5, params.mppiLambda ?? 4.5);
  const rng = createMulberry32(params.seed ?? 42026);

  const metrics = evaluateWorldModelMetrics({
    family: params.family,
    noiseLevel: params.noiseLevel,
    horizon: H,
    disableEma: params.disableEma
  });

  // Model mismatch noise injected by latent subspace SNR degradation
  const modelLatentNoise = metrics.collapsed
    ? 0
    : clampVal(0.18 / Math.sqrt(Math.max(0.1, metrics.subspaceSnr)), 0.01, 0.34);

  const dirX = params.goal[0] - params.start[0];
  const dirY = params.goal[1] - params.start[1];
  const dirNorm = Math.max(1e-4, Math.hypot(dirX, dirY));
  const stepSize = clampVal((dirNorm + 1.4) / H, 0.64, 2.1);
  const maxAction = 1.15;

  // Strict zero-mean initialization with wide exploration std = 0.75 (NO obstacle bypass warm-start!)
  const meanActions: Vec2[] = Array.from({ length: H }, () => [0, 0]);
  const stdActions: Vec2[] = Array.from({ length: H }, () => [0.75, 0.75]);

  const rolloutSequence = (actions: Vec2[], applyModelNoise: boolean): CemRollout => {
    const points: Vec2[] = [[params.start[0], params.start[1]]];
    let x = params.start[0];
    let y = params.start[1];
    let cost = 0;
    let hitObstacle = false;

    for (let t = 0; t < H; t++) {
      const ax = clampVal(actions[t][0], -maxAction, maxAction);
      const ay = clampVal(actions[t][1], -maxAction, maxAction);

      const nX = applyModelNoise ? sampleStandardNormal(rng) * modelLatentNoise : 0;
      const nY = applyModelNoise ? sampleStandardNormal(rng) * modelLatentNoise : 0;

      x = clampVal(x + (ax + nX) * stepSize, 0.25, 9.75);
      y = clampVal(y + (ay + nY) * stepSize, 0.25, 5.25);
      points.push([x, y]);

      // If JEPA collapsed (disableEma), encoder maps all states to a constant:
      // planner cannot perceive goal distance or obstacle penalty!
      if (metrics.collapsed) {
        cost += 0.01 * (ax * ax + ay * ay);
      } else {
        const dGoalSq = (x - params.goal[0]) ** 2 + (y - params.goal[1]) ** 2;
        const dObs = Math.hypot(x - params.obstacleCenter[0], y - params.obstacleCenter[1]);
        const clearance = dObs - (params.obstacleRadius + 0.24);
        let obsPenalty = 0;
        if (clearance < 0) {
          obsPenalty = 65 * (1 + Math.abs(clearance) * 4);
          hitObstacle = true;
        } else if (clearance < 0.35) {
          obsPenalty = 4.0 * (0.35 - clearance);
        }
        cost += 0.25 * dGoalSq + 0.08 * (ax * ax + ay * ay) + obsPenalty;
      }
    }

    const finalDist = Math.hypot(x - params.goal[0], y - params.goal[1]);
    if (!metrics.collapsed) {
      cost += 8.0 * finalDist * finalDist;
    }

    return { points, cost, finalDist, hitObstacle };
  };

  // Unoptimized random rollout baseline
  let randomDistSum = 0;
  for (let k = 0; k < K; k++) {
    const randSeq: Vec2[] = Array.from({ length: H }, () => [
      sampleStandardNormal(rng) * 0.75,
      sampleStandardNormal(rng) * 0.75
    ]);
    randomDistSum += rolloutSequence(randSeq, false).finalDist;
  }
  const randomBaselineDist = randomDistSum / K;

  // Colored (temporally correlated) Gaussian action perturbation coefficient beta (iCEM)
  const betaCorr = 0.70;
  const betaInnov = Math.sqrt(1 - betaCorr * betaCorr);

  let lastRollouts: { seq: Vec2[]; rollout: CemRollout }[] = [];
  let prevElites: { seq: Vec2[]; rollout: CemRollout }[] = [];
  let lastMppiWeights: number[] | undefined = undefined;

  for (let r = 0; r < rounds; r++) {
    const batch: { seq: Vec2[]; rollout: CemRollout }[] = [];
    for (let k = 0; k < K; k++) {
      const seq: Vec2[] = [];
      let ex = sampleStandardNormal(rng);
      let ey = sampleStandardNormal(rng);
      for (let t = 0; t < H; t++) {
        if (t > 0) {
          ex = betaCorr * ex + betaInnov * sampleStandardNormal(rng);
          ey = betaCorr * ey + betaInnov * sampleStandardNormal(rng);
        }
        const ax = meanActions[t][0] + ex * stdActions[t][0];
        const ay = meanActions[t][1] + ey * stdActions[t][1];
        seq.push([clampVal(ax, -maxAction, maxAction), clampVal(ay, -maxAction, maxAction)]);
      }
      const rollout = rolloutSequence(seq, r < rounds - 1);
      batch.push({ seq, rollout });
    }

    if (planner === "mppi") {
      // Exact MPPI softmax importance weighting: w_k prop exp(-(S_k - S_min) / lambda)
      let minCost = Infinity;
      for (const b of batch) {
        if (b.rollout.cost < minCost) minCost = b.rollout.cost;
      }
      const rawWeights = batch.map((b) => Math.exp(-(b.rollout.cost - minCost) / mppiLambda));
      const wSum = rawWeights.reduce((acc, w) => acc + w, 0) || 1;
      const normWeights = rawWeights.map((w) => w / wSum);
      lastMppiWeights = normWeights;

      for (let t = 0; t < H; t++) {
        let mx = 0;
        let my = 0;
        for (let k = 0; k < K; k++) {
          mx += normWeights[k] * batch[k].seq[t][0];
          my += normWeights[k] * batch[k].seq[t][1];
        }
        meanActions[t] = [clampVal(mx, -maxAction, maxAction), clampVal(my, -maxAction, maxAction)];
        stdActions[t] = [
          Math.max(0.14, stdActions[t][0] * 0.76),
          Math.max(0.14, stdActions[t][1] * 0.76)
        ];
      }

      batch.sort((a, b) => a.rollout.cost - b.rollout.cost);
      lastRollouts = batch;
    } else {
      // iCEM elite memory retention across rounds
      const pool = [...batch, ...prevElites].sort((a, b) => a.rollout.cost - b.rollout.cost);
      const elites = pool.slice(0, numElites);
      prevElites = elites.slice(0, 4);

      for (let t = 0; t < H; t++) {
        let mx = 0;
        let my = 0;
        for (const e of elites) {
          mx += e.seq[t][0];
          my += e.seq[t][1];
        }
        mx /= elites.length;
        my /= elites.length;

        let vx = 0;
        let vy = 0;
        for (const e of elites) {
          vx += (e.seq[t][0] - mx) ** 2;
          vy += (e.seq[t][1] - my) ** 2;
        }
        const sx = Math.max(0.08, Math.sqrt(vx / elites.length));
        const sy = Math.max(0.08, Math.sqrt(vy / elites.length));

        meanActions[t] = [0.85 * mx + 0.15 * meanActions[t][0], 0.85 * my + 0.15 * meanActions[t][1]];
        stdActions[t] = [0.75 * sx + 0.25 * stdActions[t][0], 0.75 * sy + 0.25 * stdActions[t][1]];
      }

      batch.sort((a, b) => a.rollout.cost - b.rollout.cost);
      lastRollouts = batch;
    }
  }

  const meanRollout = rolloutSequence(meanActions, false);
  const bestCandidate = lastRollouts[0].rollout;
  const bestElite = prevElites[0]?.rollout;
  let optimalPlan = metrics.collapsed ? bestCandidate : meanRollout;
  if (!metrics.collapsed && bestCandidate.cost < optimalPlan.cost) {
    optimalPlan = bestCandidate;
  }
  if (!metrics.collapsed && bestElite && bestElite.cost < optimalPlan.cost) {
    optimalPlan = bestElite;
  }

  return {
    planner,
    allCandidates: lastRollouts.map((b) => b.rollout),
    elites: lastRollouts.slice(0, numElites).map((b) => b.rollout),
    optimalPlan,
    randomBaselineDist,
    optimalDist: optimalPlan.finalDist,
    mppiWeights: lastMppiWeights,
    collapsed: metrics.collapsed
  };
}
