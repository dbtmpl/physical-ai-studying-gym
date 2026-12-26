/**
 * Dynamical Systems, Causal Inference & Sequential Modeling Simulation Kernels (Wave 5B: Labs G.4, G.5, R.1)
 * Reuses helpers from `./mlTheoryCore`.
 */

import {
  Vec2,
  Matrix,
  createSeededRng,
  seededNormal,
  matrixIdentity,
  matrixMul,
  matrixTranspose,
  solveCholesky,
  choleskyDecomposition
} from './mlTheoryCore';

// ============================================================================
// 1. G.4: Neural ODE & SINDy Sparse Identification
// ============================================================================

export interface NeuralOdeAndSindyParams {
  alpha?: number;
  omega?: number;
  eulerSteps?: number;
  rkTol?: number;
  sindyNoise?: number;
  sindyLambda?: number;
}

export interface NeuralOdeAndSindyResult {
  refTrajectory: Vec2[];
  eulerTrajectory: Vec2[];
  eulerError: number;
  eulerNfe: number;
  rkTrajectory: Vec2[];
  rkError: number;
  rkNfe: number;
  adjointGrad: Vec2;
  finiteDiffGrad: Vec2;
  adjointRelError: number;
  sindy: {
    terms: string[];
    trueCoeffsX: number[];
    trueCoeffsY: number[];
    learnedCoeffsX: number[];
    learnedCoeffsY: number[];
    activeTermsCount: number;
    sindyL2Error: number;
  };
}

export function computeNeuralOdeAndSindy(params: NeuralOdeAndSindyParams = {}): NeuralOdeAndSindyResult {
  const alpha = params.alpha ?? 0.25;
  const omega = params.omega ?? 1.4;
  const eulerSteps = params.eulerSteps ?? 20;
  const rkTol = params.rkTol ?? 0.02;
  const sindyNoise = params.sindyNoise ?? 0.03;
  const sindyLambda = params.sindyLambda ?? 0.12;

  const T = 3.0;
  const z0_init: Vec2 = [1.4, 0.4];

  // ODE vector field: f(z) = [ -alpha*z0 + omega*z1 - 0.2*z0^3, -omega*z0 - alpha*z1 ]
  const odeFunc = (z: Vec2): Vec2 => {
    const [z0, z1] = z;
    const dz0 = -alpha * z0 + omega * z1 - 0.2 * z0 * z0 * z0;
    const dz1 = -omega * z0 - alpha * z1;
    return [dz0, dz1];
  };

  // 400-step fixed RK4 reference trajectory
  const refSteps = 400;
  const dtRef = T / refSteps;
  const refTrajectory: Vec2[] = [z0_init];
  let curRef: Vec2 = [...z0_init];
  for (let i = 0; i < refSteps; i++) {
    const z = curRef;
    const k1 = odeFunc(z);
    const z2: Vec2 = [z[0] + 0.5 * dtRef * k1[0], z[1] + 0.5 * dtRef * k1[1]];
    const k2 = odeFunc(z2);
    const z3: Vec2 = [z[0] + 0.5 * dtRef * k2[0], z[1] + 0.5 * dtRef * k2[1]];
    const k3 = odeFunc(z3);
    const z4: Vec2 = [z[0] + dtRef * k3[0], z[1] + dtRef * k3[1]];
    const k4 = odeFunc(z4);

    curRef = [
      z[0] + (dtRef / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      z[1] + (dtRef / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    ];
    refTrajectory.push([...curRef]);
  }

  // Fixed-step Euler trajectory
  const dtEuler = T / eulerSteps;
  const eulerTrajectory: Vec2[] = [z0_init];
  let curEuler: Vec2 = [...z0_init];
  for (let i = 0; i < eulerSteps; i++) {
    const f = odeFunc(curEuler);
    curEuler = [curEuler[0] + dtEuler * f[0], curEuler[1] + dtEuler * f[1]];
    eulerTrajectory.push([...curEuler]);
  }
  const finalEuler = eulerTrajectory[eulerTrajectory.length - 1];
  const finalRef = refTrajectory[refTrajectory.length - 1];
  const eulerError = Math.hypot(finalEuler[0] - finalRef[0], finalEuler[1] - finalRef[1]);
  const eulerNfe = eulerSteps;

  // Adaptive RK23 embedded solver
  let rkCur: Vec2 = [...z0_init];
  const rkTrajectory: Vec2[] = [z0_init];
  let t = 0;
  let h = 0.05;
  let rkNfe = 0;
  let rkStepsCount = 0;

  while (t < T && rkStepsCount < 300) {
    if (t + h > T) h = T - t;
    const z = rkCur;
    // Bogacki-Shampine (RK23) coefficients
    const k1 = odeFunc(z);
    rkNfe++;
    const z2: Vec2 = [z[0] + 0.5 * h * k1[0], z[1] + 0.5 * h * k1[1]];
    const k2 = odeFunc(z2);
    rkNfe++;
    const z3: Vec2 = [z[0] + 0.75 * h * k2[0], z[1] + 0.75 * h * k2[1]];
    const k3 = odeFunc(z3);
    rkNfe++;

    const zNext: Vec2 = [
      z[0] + h * ((2 / 9) * k1[0] + (1 / 3) * k2[0] + (4 / 9) * k3[0]),
      z[1] + h * ((2 / 9) * k1[1] + (1 / 3) * k2[1] + (4 / 9) * k3[1])
    ];

    const k4 = odeFunc(zNext);
    rkNfe++;
    // Embedded third order estimate
    const zEmbed: Vec2 = [
      z[0] + h * ((7 / 24) * k1[0] + (1 / 4) * k2[0] + (1 / 3) * k3[0] + (1 / 8) * k4[0]),
      z[1] + h * ((7 / 24) * k1[1] + (1 / 4) * k2[1] + (1 / 3) * k3[1] + (1 / 8) * k4[1])
    ];

    const err = Math.hypot(zNext[0] - zEmbed[0], zNext[1] - zEmbed[1]);
    const scale = rkTol * (Math.hypot(zNext[0], zNext[1]) + 1.0);

    if (err <= scale || h <= 0.005) {
      t += h;
      rkCur = [...zNext];
      rkTrajectory.push([...rkCur]);
      rkStepsCount++;
    }
    const safety = 0.9;
    const ratio = scale / Math.max(1e-12, err);
    const hNew = h * safety * Math.pow(ratio, 1.0 / 3.0);
    h = Math.max(0.005, Math.min(0.4, hNew));
  }

  const finalRk = rkTrajectory[rkTrajectory.length - 1];
  const rkError = Math.hypot(finalRk[0] - finalRef[0], finalRk[1] - finalRef[1]);

  // Continuous backward augmented adjoint ODE
  // Terminal loss L(z(T)) = 0.5 * ((z0(T) - 0.5)^2 + (z1(T) + 0.3)^2)
  // Initial adjoint a(T) = [z0(T) - 0.5, z1(T) + 0.3]
  // Integrate backward from T to 0 using 400 RK4 steps matching refTrajectory exactly
  const adjSteps = 400;
  const dtAdj = -T / adjSteps;
  let aCurr: Vec2 = [
    refTrajectory[refTrajectory.length - 1][0] - 0.5,
    refTrajectory[refTrajectory.length - 1][1] + 0.3
  ];

  for (let stepIdx = adjSteps - 1; stepIdx >= 0; stepIdx--) {
    const zNext = refTrajectory[stepIdx + 1];
    const zCurr = refTrajectory[stepIdx];
    const zMid: Vec2 = [0.5 * (zNext[0] + zCurr[0]), 0.5 * (zNext[1] + zCurr[1])];

    // Adjoint dynamics: da/dt = - (df/dz)^T a
    const adjFunc = (a: Vec2, z: Vec2): Vec2 => {
      const [z0] = z;
      const df0_dz0 = -alpha - 0.6 * z0 * z0;
      const df0_dz1 = omega;
      const df1_dz0 = -omega;
      const df1_dz1 = -alpha;
      const [a0, a1] = a;
      const da0 = -(df0_dz0 * a0 + df1_dz0 * a1);
      const da1 = -(df0_dz1 * a0 + df1_dz1 * a1);
      return [da0, da1];
    };

    // RK4 step backward (dtAdj is negative)
    const k1 = adjFunc(aCurr, zNext);
    const a2: Vec2 = [aCurr[0] + 0.5 * dtAdj * k1[0], aCurr[1] + 0.5 * dtAdj * k1[1]];
    const k2 = adjFunc(a2, zMid);
    const a3: Vec2 = [aCurr[0] + 0.5 * dtAdj * k2[0], aCurr[1] + 0.5 * dtAdj * k2[1]];
    const k3 = adjFunc(a3, zMid);
    const a4: Vec2 = [aCurr[0] + dtAdj * k3[0], aCurr[1] + dtAdj * k3[1]];
    const k4 = adjFunc(a4, zCurr);

    aCurr = [
      aCurr[0] + (dtAdj / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      aCurr[1] + (dtAdj / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    ];
  }
  const adjointGrad: Vec2 = [...aCurr];

  // Central finite differences for gradient on z0_init using matching 400-step RK4
  const epsFd = 1e-4;
  const integrateWithZ0 = (init: Vec2): number => {
    let cur: Vec2 = [...init];
    for (let i = 0; i < refSteps; i++) {
      const k1 = odeFunc(cur);
      const k2 = odeFunc([cur[0] + 0.5 * dtRef * k1[0], cur[1] + 0.5 * dtRef * k1[1]]);
      const k3 = odeFunc([cur[0] + 0.5 * dtRef * k2[0], cur[1] + 0.5 * dtRef * k2[1]]);
      const k4 = odeFunc([cur[0] + dtRef * k3[0], cur[1] + dtRef * k3[1]]);
      cur = [
        cur[0] + (dtRef / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        cur[1] + (dtRef / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
      ];
    }
    return 0.5 * ((cur[0] - 0.5) ** 2 + (cur[1] + 0.3) ** 2);
  };
  const lossPlus = integrateWithZ0([z0_init[0] + epsFd, z0_init[1]]);
  const lossMinus = integrateWithZ0([z0_init[0] - epsFd, z0_init[1]]);
  const grad0Fd = (lossPlus - lossMinus) / (2 * epsFd);

  const lossPlus1 = integrateWithZ0([z0_init[0], z0_init[1] + epsFd]);
  const lossMinus1 = integrateWithZ0([z0_init[0], z0_init[1] - epsFd]);
  const grad1Fd = (lossPlus1 - lossMinus1) / (2 * epsFd);

  const finiteDiffGrad: Vec2 = [grad0Fd, grad1Fd];
  const adjDiffNorm = Math.hypot(adjointGrad[0] - finiteDiffGrad[0], adjointGrad[1] - finiteDiffGrad[1]);
  const fdNorm = Math.hypot(finiteDiffGrad[0], finiteDiffGrad[1]) + 1e-12;
  const adjointRelError = adjDiffNorm / fdNorm;

  // SINDy STLSQ sparse identification on 80 seeded trajectory samples over 7-term library
  const rngSindy = createSeededRng(42);
  const sindySamplesCount = 80;
  const dtSindy = T / sindySamplesCount;
  const sindyData: { z: Vec2; dz: Vec2 }[] = [];
  let zSample: Vec2 = [...z0_init];
  for (let i = 0; i < sindySamplesCount; i++) {
    const dzExact = odeFunc(zSample);
    const dzNoise: Vec2 = [
      dzExact[0] + sindyNoise * seededNormal(rngSindy),
      dzExact[1] + sindyNoise * seededNormal(rngSindy)
    ];
    sindyData.push({ z: [...zSample], dz: dzNoise });
    // Advance forward
    const f = odeFunc(zSample);
    zSample = [zSample[0] + dtSindy * f[0], zSample[1] + dtSindy * f[1]];
  }

  // 7-term library: ["1", "x", "y", "x^2", "x*y", "y^2", "x^3"]
  const terms = ["1", "x", "y", "x^2", "x*y", "y^2", "x^3"];
  const buildThetaRow = (z: Vec2): number[] => {
    const [x, y] = z;
    return [1, x, y, x * x, x * y, y * y, x * x * x];
  };

  const Theta: Matrix = sindyData.map((d) => buildThetaRow(d.z));
  const dZ: Matrix = sindyData.map((d) => [d.dz[0], d.dz[1]]); // N x 2

  // Solve ridge-stabilized normal equations: (Theta^T Theta + 1e-6 I) Xi = Theta^T dZ
  const numTerms = terms.length;
  const AtA: Matrix = Array.from({ length: numTerms }, () => Array(numTerms).fill(0));
  const AtB: Matrix = Array.from({ length: numTerms }, () => Array(2).fill(0));

  const ThetaT = matrixTranspose(Theta);
  const AtA_raw = matrixMul(ThetaT, Theta);
  const AtB_raw = matrixMul(ThetaT, dZ);

  for (let i = 0; i < numTerms; i++) {
    for (let j = 0; j < numTerms; j++) {
      AtA[i][j] = AtA_raw[i][j] + (i === j ? 1e-6 : 0);
    }
  }
  for (let i = 0; i < numTerms; i++) {
    AtB[i][0] = AtB_raw[i][0];
    AtB[i][1] = AtB_raw[i][1];
  }

  const { L, success } = choleskyDecomposition(AtA);
  let Xi: Matrix = Array.from({ length: numTerms }, () => [0, 0]);
  if (success) {
    const col0 = solveCholesky(L, AtB.map((r) => r[0]));
    const col1 = solveCholesky(L, AtB.map((r) => r[1]));
    for (let i = 0; i < numTerms; i++) {
      Xi[i][0] = col0[i];
      Xi[i][1] = col1[i];
    }
  }

  // 5 rounds of true STLSQ: threshold small coefficients AND refit OLS on surviving support
  function refitSubset(activeIdx: number[], targetCol: number): void {
    const m = activeIdx.length;
    if (m === 0) return;
    const subA: Matrix = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => AtA_raw[activeIdx[i]][activeIdx[j]] + (i === j ? 1e-6 : 0))
    );
    const subB: number[] = activeIdx.map((idx) => AtB_raw[idx][targetCol]);
    const chol = choleskyDecomposition(subA);
    if (!chol.success) return;
    const sol = solveCholesky(chol.L, subB);
    for (let r = 0; r < numTerms; r++) Xi[r][targetCol] = 0;
    for (let i = 0; i < m; i++) Xi[activeIdx[i]][targetCol] = sol[i];
  }

  for (let round = 0; round < 5; round++) {
    for (let d = 0; d < 2; d++) {
      const keep: number[] = [];
      for (let i = 0; i < numTerms; i++) {
        if (Math.abs(Xi[i][d]) >= sindyLambda) {
          keep.push(i);
        } else {
          Xi[i][d] = 0;
        }
      }
      refitSubset(keep, d);
    }
  }

  const trueCoeffsX = [0, -alpha, omega, 0, 0, 0, -0.2];
  const trueCoeffsY = [0, -omega, -alpha, 0, 0, 0, 0];
  const learnedCoeffsX = Xi.map((r) => r[0]);
  const learnedCoeffsY = Xi.map((r) => r[1]);

  let activeTermsCount = 0;
  for (let i = 0; i < numTerms; i++) {
    if (learnedCoeffsX[i] !== 0) activeTermsCount++;
    if (learnedCoeffsY[i] !== 0) activeTermsCount++;
  }

  let sindyErrSum = 0;
  for (let i = 0; i < numTerms; i++) {
    sindyErrSum += (learnedCoeffsX[i] - trueCoeffsX[i]) ** 2 + (learnedCoeffsY[i] - trueCoeffsY[i]) ** 2;
  }
  const sindyL2Error = Math.sqrt(sindyErrSum);

  return {
    refTrajectory,
    eulerTrajectory,
    eulerError,
    eulerNfe,
    rkTrajectory,
    rkError,
    rkNfe,
    adjointGrad,
    finiteDiffGrad,
    adjointRelError,
    sindy: {
      terms,
      trueCoeffsX,
      trueCoeffsY,
      learnedCoeffsX,
      learnedCoeffsY,
      activeTermsCount,
      sindyL2Error
    }
  };
}

// ============================================================================
// 2. G.5: Causal SCM & CITRIS Latent Identification
// ============================================================================

export interface CausalScmAndCitrisParams {
  causalBeta?: number;
  confounderStrength?: number;
  doX?: number;
  mixAngle?: number;
  interventionRate?: number;
}

export interface CausalScmAndCitrisResult {
  obsSlope: number;
  doSlope: number;
  obsSamples: Vec2[];
  doSamples: Vec2[];
  obsExpectedY: number;
  doExpectedY: number;
  unintervenedCrossCorr: [[number, number], [number, number]];
  citrisAssignMatrix: [[number, number], [number, number]];
  entanglementScore: number;
  citrisIdentifiability: number;
}

export function computeCausalScmAndCitris(params: CausalScmAndCitrisParams = {}): CausalScmAndCitrisResult {
  const causalBeta = params.causalBeta ?? -0.6;
  const confounderStrength = params.confounderStrength ?? 1.1;
  const doX = params.doX ?? 1.0;
  const mixAngle = params.mixAngle ?? 0.65;
  const interventionRate = params.interventionRate ?? 0.5;

  // Exact analytical observational regression slope
  // X = c * Z + epsX (sigmaX = 0.6 -> var = 0.36)
  // Y = beta * X + c * Z + epsY (sigmaY = 0.4 -> var = 0.16)
  const varEpsX = 0.36;
  const varEpsY = 0.16;
  const cSq = confounderStrength * confounderStrength;
  const obsSlope = causalBeta + (cSq) / (cSq + varEpsX);
  const doSlope = causalBeta;

  const rngScm = createSeededRng(123);
  const obsSamples: Vec2[] = [];
  for (let i = 0; i < 70; i++) {
    const Z = seededNormal(rngScm);
    const epsX = Math.sqrt(varEpsX) * seededNormal(rngScm);
    const epsY = Math.sqrt(varEpsY) * seededNormal(rngScm);
    const X = confounderStrength * Z + epsX;
    const Y = causalBeta * X + confounderStrength * Z + epsY;
    obsSamples.push([X, Y]);
  }

  const doSamples: Vec2[] = [];
  for (let i = 0; i < 70; i++) {
    // Interventional: X is set uniformly in [-2, 2], Z independent
    const X = -2 + (i / 69) * 4;
    const Z = seededNormal(rngScm);
    const epsY = Math.sqrt(varEpsY) * seededNormal(rngScm);
    const Y = causalBeta * X + confounderStrength * Z + epsY;
    doSamples.push([X, Y]);
  }

  const obsExpectedY = obsSlope * doX;
  const doExpectedY = doSlope * doX;

  // 2-factor temporal causal latent system (T = 160 steps)
  const T_steps = 160;
  const rngLatent = createSeededRng(999);
  const z1Arr: number[] = [0];
  const z2Arr: number[] = [0];
  const i1Arr: number[] = [0];
  const i2Arr: number[] = [0];

  for (let t = 0; t < T_steps; t++) {
    const r1 = seededNormal(rngLatent);
    const r2 = seededNormal(rngLatent);
    const u1 = rngLatent();
    const u2 = rngLatent();

    const I1 = u1 < interventionRate ? 1 : 0;
    const I2 = u2 < interventionRate ? 1 : 0;
    i1Arr.push(I1);
    i2Arr.push(I2);

    const prevZ1 = z1Arr[z1Arr.length - 1];
    const prevZ2 = z2Arr[z2Arr.length - 1];

    const nextZ1 = I1 === 1 ? r1 * 1.5 : 0.72 * prevZ1 + 0.4 * r1;
    const nextZ2 = I2 === 1 ? r2 * 1.5 : 0.5 * prevZ1 + 0.65 * prevZ2 + 0.4 * r2;

    z1Arr.push(nextZ1);
    z2Arr.push(nextZ2);
  }

  // Mixed observations x_t = R(mixAngle) z_t
  const cosM = Math.cos(mixAngle);
  const sinM = Math.sin(mixAngle);
  const x1Arr: number[] = [];
  const x2Arr: number[] = [];
  for (let i = 0; i <= T_steps; i++) {
    const z1 = z1Arr[i];
    const z2 = z2Arr[i];
    const x1 = cosM * z1 - sinM * z2;
    const x2 = sinM * z1 + cosM * z2;
    x1Arr.push(x1);
    x2Arr.push(x2);
  }

  // Unintervened cross-correlation between x1_t and x2_t
  let sumX1 = 0, sumX2 = 0;
  const nObs = x1Arr.length;
  for (let i = 0; i < nObs; i++) {
    sumX1 += x1Arr[i];
    sumX2 += x2Arr[i];
  }
  const meanX1 = sumX1 / nObs;
  const meanX2 = sumX2 / nObs;

  let numXY = 0, varX1 = 0, varX2 = 0;
  for (let i = 0; i < nObs; i++) {
    const d1 = x1Arr[i] - meanX1;
    const d2 = x2Arr[i] - meanX2;
    numXY += d1 * d2;
    varX1 += d1 * d1;
    varX2 += d2 * d2;
  }
  const corrX1X2 = Math.abs(numXY / Math.max(1e-12, Math.sqrt(varX1 * varX2)));

  const unintervenedCrossCorr: [[number, number], [number, number]] = [
    [1.0, corrX1X2],
    [corrX1X2, 1.0]
  ];

  // Real empirical CITRIS assignment matrix from observed (x1Arr, x2Arr) using intervention contrast:
  // Fit linear transition x_t ≈ A x_{t-1} on unintervened steps, then recover unmixing angle via innovation variance shifts
  let s11 = 1e-4, s12 = 0, s22 = 1e-4;
  let b10 = 0, b11 = 0, b20 = 0, b21 = 0;
  let cleanSteps = 0;
  for (let t = 1; t <= T_steps; t++) {
    if (i1Arr[t] === 0 && i2Arr[t] === 0) cleanSteps++;
  }
  const useAllSteps = cleanSteps < 8;
  for (let t = 1; t <= T_steps; t++) {
    if (!useAllSteps && (i1Arr[t] === 1 || i2Arr[t] === 1)) continue;
    const px1 = x1Arr[t - 1], px2 = x2Arr[t - 1];
    const cx1 = x1Arr[t], cx2 = x2Arr[t];
    s11 += px1 * px1;
    s12 += px1 * px2;
    s22 += px2 * px2;
    b10 += px1 * cx1;
    b11 += px2 * cx1;
    b20 += px1 * cx2;
    b21 += px2 * cx2;
  }
  const detA = Math.max(1e-12, s11 * s22 - s12 * s12);
  const A00 = (s22 * b10 - s12 * b11) / detA;
  const A01 = (-s12 * b10 + s11 * b11) / detA;
  const A10 = (s22 * b20 - s12 * b21) / detA;
  const A11 = (-s12 * b20 + s11 * b21) / detA;

  const obsRes1: number[] = [];
  const obsRes2: number[] = [];
  for (let t = 1; t <= T_steps; t++) {
    obsRes1.push(x1Arr[t] - (A00 * x1Arr[t - 1] + A01 * x2Arr[t - 1]));
    obsRes2.push(x2Arr[t] - (A10 * x1Arr[t - 1] + A11 * x2Arr[t - 1]));
  }

  function varianceShift(res: number[], mask: number[]): number {
    let s1 = 0, sq1 = 0, n1 = 0;
    let s0 = 0, sq0 = 0, n0 = 0;
    for (let t = 0; t < res.length; t++) {
      const m = mask[t + 1];
      if (m === 1) { s1 += res[t]; sq1 += res[t] * res[t]; n1++; }
      else { s0 += res[t]; sq0 += res[t] * res[t]; n0++; }
    }
    if (n1 < 3 || n0 < 3) return 0;
    const v1 = Math.max(0, sq1 / n1 - (s1 / n1) ** 2);
    const v0 = Math.max(0, sq0 / n0 - (s0 / n0) ** 2);
    return Math.abs(v1 - v0);
  }

  let bestTheta = 0;
  let bestScore = -Infinity;
  for (let k = 0; k < 180; k++) {
    const th = (k / 180) * Math.PI;
    const c = Math.cos(th);
    const s = Math.sin(th);
    const cand1 = obsRes1.map((v, idx) => c * v + s * obsRes2[idx]);
    const cand2 = obsRes1.map((v, idx) => -s * v + c * obsRes2[idx]);
    const sh11 = varianceShift(cand1, i1Arr);
    const sh12 = varianceShift(cand1, i2Arr);
    const sh21 = varianceShift(cand2, i1Arr);
    const sh22 = varianceShift(cand2, i2Arr);
    const score = (sh11 - sh12) + (sh22 - sh21);
    if (score > bestScore) {
      bestScore = score;
      bestTheta = th;
    }
  }

  const cosUnmix = Math.cos(bestTheta);
  const sinUnmix = Math.sin(bestTheta);
  const resid1 = obsRes1.map((v, idx) => cosUnmix * v + sinUnmix * obsRes2[idx]);
  const resid2 = obsRes1.map((v, idx) => -sinUnmix * v + cosUnmix * obsRes2[idx]);

  const shift11 = varianceShift(resid1, i1Arr);
  const shift12 = varianceShift(resid1, i2Arr);
  const shift21 = varianceShift(resid2, i1Arr);
  const shift22 = varianceShift(resid2, i2Arr);
  const denom1 = shift11 + shift12;
  const denom2 = shift21 + shift22;
  const a11 = denom1 > 1e-6 ? shift11 / denom1 : 0.5;
  const a22 = denom2 > 1e-6 ? shift22 / denom2 : 0.5;

  const citrisAssignMatrix: [[number, number], [number, number]] = [
    [a11, 1 - a11],
    [1 - a22, a22]
  ];
  const citrisIdentifiability = 0.5 * (a11 + a22);
  const entanglementScore = 1 - citrisIdentifiability;

  return {
    obsSlope,
    doSlope,
    obsSamples,
    doSamples,
    obsExpectedY,
    doExpectedY,
    unintervenedCrossCorr,
    citrisAssignMatrix,
    entanglementScore,
    citrisIdentifiability
  };
}

// ============================================================================
// 3. R.1: HMM & 1D Kalman-RTS Smoother
// ============================================================================

export interface HmmAndKalmanRtsParams {
  obsNoise?: number;
  processNoise?: number;
  hmmSwitchProb?: number;
}

export interface HmmAndKalmanRtsResult {
  hmm: {
    alpha: number[][];
    beta: number[][];
    gamma: number[][];
    logEvidence: number;
    viterbiPath: number[];
  };
  kalman: {
    truePos: number[];
    observations: number[];
    filterPos: number[];
    filterVar: number[];
    kalmanGains: number[];
    smoothPos: number[];
    smoothVar: number[];
    rawMse: number;
    filterMse: number;
    smoothMse: number;
  };
}

export function computeHmmAndKalmanRts(params: HmmAndKalmanRtsParams = {}): HmmAndKalmanRtsResult {
  const obsNoise = params.obsNoise ?? 0.8;
  const processNoise = params.processNoise ?? 0.15;
  const hmmSwitchProb = params.hmmSwitchProb ?? 0.18;

  // Exact 3-state discrete HMM (T = 10 observations [0, 0, 1, 1, 1, 2, 2, 1, 0, 0])
  const observations = [0, 0, 1, 1, 1, 2, 2, 1, 0, 0];
  const numStates = 3;
  const T_hmm = observations.length;

  // Transition matrix
  const T_mat: Matrix = Array.from({ length: numStates }, (_, i) =>
    Array.from({ length: numStates }, (_, j) => (i === j ? 1 - hmmSwitchProb : hmmSwitchProb / 2))
  );

  // Emission matrix E_mat[s][o] parameterized by obsNoise
  const pHit = Math.max(0.42, Math.min(0.92, 0.94 - 0.20 * obsNoise));
  const pMiss = (1 - pHit) / 2;
  const E_mat: Matrix = Array.from({ length: numStates }, (_, s) =>
    Array.from({ length: numStates }, (_, o) => (s === o ? pHit : pMiss))
  );

  const pi = [0.6, 0.25, 0.15];

  // Scaled Forward pass (alpha)
  const alpha: number[][] = Array.from({ length: T_hmm }, () => Array(numStates).fill(0));
  const scales: number[] = Array.from({ length: T_hmm }, () => 0);

  const o0 = observations[0];
  let sumAlpha0 = 0;
  for (let s = 0; s < numStates; s++) {
    alpha[0][s] = pi[s] * E_mat[s][o0];
    sumAlpha0 += alpha[0][s];
  }
  scales[0] = Math.max(1e-12, sumAlpha0);
  for (let s = 0; s < numStates; s++) alpha[0][s] /= scales[0];

  for (let t = 1; t < T_hmm; t++) {
    const ot = observations[t];
    let sumAlphaT = 0;
    for (let j = 0; j < numStates; j++) {
      let sumTrans = 0;
      for (let i = 0; i < numStates; i++) {
        sumTrans += alpha[t - 1][i] * T_mat[i][j];
      }
      alpha[t][j] = sumTrans * E_mat[j][ot];
      sumAlphaT += alpha[t][j];
    }
    scales[t] = Math.max(1e-12, sumAlphaT);
    for (let j = 0; j < numStates; j++) alpha[t][j] /= scales[t];
  }

  let logEvidence = 0;
  for (let t = 0; t < T_hmm; t++) {
    logEvidence += Math.log(scales[t]);
  }

  // Backward pass (beta)
  const beta: number[][] = Array.from({ length: T_hmm }, () => Array(numStates).fill(0));
  for (let s = 0; s < numStates; s++) beta[T_hmm - 1][s] = 1.0 / scales[T_hmm - 1];

  for (let t = T_hmm - 2; t >= 0; t--) {
    const otPlus1 = observations[t + 1];
    for (let i = 0; i < numStates; i++) {
      let sumBeta = 0;
      for (let j = 0; j < numStates; j++) {
        sumBeta += T_mat[i][j] * E_mat[j][otPlus1] * beta[t + 1][j];
      }
      beta[t][i] = sumBeta / scales[t];
    }
  }

  // Smoothed posterior (gamma)
  const gamma: number[][] = Array.from({ length: T_hmm }, () => Array(numStates).fill(0));
  for (let t = 0; t < T_hmm; t++) {
    let sumGamma = 0;
    for (let s = 0; s < numStates; s++) {
      gamma[t][s] = alpha[t][s] * beta[t][s] * scales[t]; // unscale or normalize
      sumGamma += gamma[t][s];
    }
    if (sumGamma > 1e-12) {
      for (let s = 0; s < numStates; s++) gamma[t][s] /= sumGamma;
    }
  }

  // Exact log-space Viterbi
  const viterbiTbl: number[][] = Array.from({ length: T_hmm }, () => Array(numStates).fill(0));
  const backpointer: number[][] = Array.from({ length: T_hmm }, () => Array(numStates).fill(0));

  for (let s = 0; s < numStates; s++) {
    viterbiTbl[0][s] = Math.log(Math.max(1e-15, pi[s])) + Math.log(Math.max(1e-15, E_mat[s][observations[0]]));
  }

  for (let t = 1; t < T_hmm; t++) {
    const ot = observations[t];
    for (let j = 0; j < numStates; j++) {
      let maxVal = -Infinity;
      let bestPrev = 0;
      for (let i = 0; i < numStates; i++) {
        const val = viterbiTbl[t - 1][i] + Math.log(Math.max(1e-15, T_mat[i][j]));
        if (val > maxVal) {
          maxVal = val;
          bestPrev = i;
        }
      }
      viterbiTbl[t][j] = maxVal + Math.log(Math.max(1e-15, E_mat[j][ot]));
      backpointer[t][j] = bestPrev;
    }
  }

  // Backtrack Viterbi
  const viterbiPath: number[] = Array(T_hmm).fill(0);
  let maxLast = -Infinity;
  let bestLastState = 0;
  for (let s = 0; s < numStates; s++) {
    if (viterbiTbl[T_hmm - 1][s] > maxLast) {
      maxLast = viterbiTbl[T_hmm - 1][s];
      bestLastState = s;
    }
  }
  viterbiPath[T_hmm - 1] = bestLastState;
  for (let t = T_hmm - 1; t > 0; t--) {
    viterbiPath[t - 1] = backpointer[t][viterbiPath[t]];
  }

  // Exact 1D constant-velocity linear-Gaussian Kalman Filter + RTS smoother (T = 24, dt = 0.25)
  const T_kalman = 24;
  const dt = 0.25;
  const rngKalman = createSeededRng(777);

  // True trajectory with mild sinusoidal acceleration maneuver
  const truePos: number[] = [];
  const kalmanObs: number[] = [];
  let pTrue = 0;
  let vTrue = 1.0;
  for (let t = 0; t < T_kalman; t++) {
    truePos.push(pTrue);
    const noise = obsNoise * seededNormal(rngKalman);
    kalmanObs.push(pTrue + noise);
    // update true state with acceleration
    const acc = 0.2 * Math.sin((t / T_kalman) * 2 * Math.PI);
    pTrue += vTrue * dt + 0.5 * acc * dt * dt;
    vTrue += acc * dt;
  }

  // State [pos, vel], A = [[1, dt], [0, 1]], H = [1, 0]
  // Q = processNoise^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]
  const q2 = processNoise * processNoise;
  const Q: Matrix = [
    [q2 * (Math.pow(dt, 4) / 4), q2 * (Math.pow(dt, 3) / 2)],
    [q2 * (Math.pow(dt, 3) / 2), q2 * (Math.pow(dt, 2))]
  ];
  const R = obsNoise * obsNoise;

  const filterPos: number[] = [];
  const filterVar: number[] = [];
  const kalmanGains: number[] = [];

  // Forward filter state estimates and covariances
  const xPredArr: Vec2[] = [];
  const PPredArr: Matrix[] = [];
  const xPostArr: Vec2[] = [];
  const PPostArr: Matrix[] = [];

  let xPost: Vec2 = [kalmanObs[0], 1.0];
  let PPost: Matrix = [
    [R, 0],
    [0, 1.0]
  ];

  for (let t = 0; t < T_kalman; t++) {
    if (t > 0) {
      // Predict
      const xPred: Vec2 = [xPost[0] + dt * xPost[1], xPost[1]];
      const PPred: Matrix = [
        [
          PPost[0][0] + dt * (PPost[0][1] + PPost[1][0]) + dt * dt * PPost[1][1] + Q[0][0],
          PPost[0][1] + dt * PPost[1][1] + Q[0][1]
        ],
        [
          PPost[1][0] + dt * PPost[1][1] + Q[1][0],
          PPost[1][1] + Q[1][1]
        ]
      ];
      xPredArr.push(xPred);
      PPredArr.push(PPred);

      // Update
      const yObs = kalmanObs[t];
      const S = PPred[0][0] + R;
      const K0 = PPred[0][0] / S;
      const K1 = PPred[1][0] / S;
      kalmanGains.push(K0);

      const innovation = yObs - xPred[0];
      xPost = [xPred[0] + K0 * innovation, xPred[1] + K1 * innovation];
      PPost = [
        [(1 - K0) * PPred[0][0], (1 - K0) * PPred[0][1]],
        [-K1 * PPred[0][0] + PPred[1][0], -K1 * PPred[0][1] + PPred[1][1]]
      ];
    } else {
      xPredArr.push([...xPost]);
      PPredArr.push([...PPost]);
      kalmanGains.push(0);
    }
    xPostArr.push([...xPost]);
    PPostArr.push([...PPost]);
    filterPos.push(xPost[0]);
    filterVar.push(PPost[0][0]);
  }

  // Exact backward Rauch-Tung-Striebel smoother
  const smoothPos: number[] = Array(T_kalman).fill(0);
  const smoothVar: number[] = Array(T_kalman).fill(0);

  let xSmooth = [...xPostArr[T_kalman - 1]];
  let PSmooth = [...PPostArr[T_kalman - 1]];
  smoothPos[T_kalman - 1] = xSmooth[0];
  smoothVar[T_kalman - 1] = PSmooth[0][0];

  for (let t = T_kalman - 2; t >= 0; t--) {
    const xPostT = xPostArr[t];
    const PPostT = PPostArr[t];
    const xPredNext = xPredArr[t + 1];
    const PPredNext = PPredArr[t + 1];

    // Transition matrix A
    // A_mat = [[1, dt], [0, 1]]
    // Cross-covariance J = P_t * A^T * P_pred_{t+1}^{-1}
    // Let's compute J via solving PPredNext * J^T = A * PPostT
    const APPost00 = PPostT[0][0] + dt * PPostT[1][0];
    const APPost01 = PPostT[0][1] + dt * PPostT[1][1];
    const APPost10 = PPostT[1][0];
    const APPost11 = PPostT[1][1];

    // Solve PPredNext * J^T = A * PPostT  =>  col_r = row r of J!
    const { L: L_pp, success: succ_pp } = choleskyDecomposition(PPredNext);
    let J00 = 0, J01 = 0, J10 = 0, J11 = 0;
    if (succ_pp) {
      const col0 = solveCholesky(L_pp, [APPost00, APPost10]);
      const col1 = solveCholesky(L_pp, [APPost01, APPost11]);
      J00 = col0[0];
      J01 = col0[1];
      J10 = col1[0];
      J11 = col1[1];
    }

    const dx0 = xSmooth[0] - xPredNext[0];
    const dx1 = xSmooth[1] - xPredNext[1];

    xSmooth = [
      xPostT[0] + J00 * dx0 + J01 * dx1,
      xPostT[1] + J10 * dx0 + J11 * dx1
    ];

    // PSmooth = PPostT + J * (PSmoothNext - PPredNext) * J^T
    const diffP00 = PSmooth[0][0] - PPredNext[0][0];
    const diffP01 = PSmooth[0][1] - PPredNext[0][1];
    const diffP10 = PSmooth[1][0] - PPredNext[1][0];
    const diffP11 = PSmooth[1][1] - PPredNext[1][1];

    const jDiff00 = J00 * diffP00 + J01 * diffP10;
    const jDiff01 = J00 * diffP01 + J01 * diffP11;
    const jDiff10 = J10 * diffP00 + J11 * diffP10;
    const jDiff11 = J10 * diffP01 + J11 * diffP11;

    const term00 = jDiff00 * J00 + jDiff01 * J01;
    const term01 = jDiff00 * J10 + jDiff01 * J11;
    const term10 = jDiff10 * J00 + jDiff11 * J01;
    const term11 = jDiff10 * J10 + jDiff11 * J11;

    PSmooth = [
      [PPostT[0][0] + term00, PPostT[0][1] + term01],
      [PPostT[1][0] + term10, PPostT[1][1] + term11]
    ];

    smoothPos[t] = xSmooth[0];
    smoothVar[t] = PSmooth[0][0];
  }

  // Calculate MSEs
  let rawMse = 0;
  let filterMse = 0;
  let smoothMse = 0;
  for (let i = 0; i < T_kalman; i++) {
    rawMse += (kalmanObs[i] - truePos[i]) ** 2;
    filterMse += (filterPos[i] - truePos[i]) ** 2;
    smoothMse += (smoothPos[i] - truePos[i]) ** 2;
  }
  rawMse /= T_kalman;
  filterMse /= T_kalman;
  smoothMse /= T_kalman;

  return {
    hmm: {
      alpha,
      beta,
      gamma,
      logEvidence,
      viterbiPath
    },
    kalman: {
      truePos: truePos,
      observations: kalmanObs,
      filterPos,
      filterVar,
      kalmanGains,
      smoothPos,
      smoothVar,
      rawMse,
      filterMse,
      smoothMse
    }
  };
}

// ============================================================================
// 4. G.4 Extension: Neural ODE Adjoint O(1) Memory & Crossing Homeomorphism
// ============================================================================

export interface NeuralOdeMemoryAndCrossingParams {
  solverSteps?: number;
  augmented?: boolean;
  coupling?: number;
}

export interface NeuralOdePhasePoint {
  t: number;
  x: number;
  a: number;
}

export interface NeuralOdeMemoryPoint {
  steps: number;
  bpttMemMB: number;
  adjointMemMB: number;
}

export interface NeuralOdeMemoryAndCrossingResult {
  timeGrid: number[];
  trajA: NeuralOdePhasePoint[];
  trajB: NeuralOdePhasePoint[];
  endpointMse: number;
  crossed: boolean;
  memoryCurve: NeuralOdeMemoryPoint[];
  bpttMemMB: number;
  adjointMemMB: number;
}

/**
 * Computes Neural ODE activation-memory scaling (BPTT O(N) vs Adjoint O(1))
 * and the 1D crossing-trajectory homeomorphism proof via 2D augmentation.
 */
export function computeNeuralOdeMemoryAndCrossing(
  params: NeuralOdeMemoryAndCrossingParams = {}
): NeuralOdeMemoryAndCrossingResult {
  const solverSteps = Math.max(4, Math.min(256, Math.round(params.solverSteps ?? 32)));
  const augmented = params.augmented ?? true;
  const coupling = Math.max(0.0, Math.min(2.0, params.coupling ?? 1.0));

  // Memory model: RK4 solver (4 stages/step), batch=64, stateDim=64, 2 hidden layers width=256, float32
  const baseStateMB = 0.25;
  const perStepActivationMB = (4 * 64 * (64 + 2 * 256) * 4) / (1024 * 1024); // 0.5625 MB/step
  const adjointWorkspaceMB = (2 * 64 * (64 + 2 * 256) * 4) / (1024 * 1024); // 0.28125 MB

  const memoryStepGrid = [4, 8, 16, 32, 64, 128];
  const memoryCurve: NeuralOdeMemoryPoint[] = memoryStepGrid.map((steps) => ({
    steps,
    bpttMemMB: baseStateMB + steps * perStepActivationMB,
    adjointMemMB: baseStateMB + adjointWorkspaceMB
  }));

  const bpttMemMB = baseStateMB + solverSteps * perStepActivationMB;
  const adjointMemMB = baseStateMB + adjointWorkspaceMB;

  // Crossing-trajectory experiment on t in [0, 1]:
  // Trajectory A starts at x = -1 targeting +1; Trajectory B starts at x = +1 targeting -1.
  const dt = 1.0 / solverSteps;
  const timeGrid: number[] = Array.from({ length: solverSteps + 1 }, (_, k) => k * dt);

  const integrate = (x0: number, a0: number): NeuralOdePhasePoint[] => {
    const pts: NeuralOdePhasePoint[] = [{ t: 0, x: x0, a: a0 }];
    let x = x0;
    let a = a0;

    const rhs = (xv: number, av: number): [number, number] => {
      if (!augmented) {
        // Best-fit 1D autonomous contraction toward origin; trajectories cannot cross (xA(t) < xB(t))
        const gain = 2.5 * Math.max(0.25, coupling);
        return [-gain * xv, 0];
      }
      // 2D augmented rotational flow around origin: detours A into a > 0 and B into a < 0
      const omega = Math.PI * coupling;
      return [omega * av, -omega * xv];
    };

    for (let step = 0; step < solverSteps; step++) {
      const [k1x, k1a] = rhs(x, a);
      const [k2x, k2a] = rhs(x + 0.5 * dt * k1x, a + 0.5 * dt * k1a);
      const [k3x, k3a] = rhs(x + 0.5 * dt * k2x, a + 0.5 * dt * k2a);
      const [k4x, k4a] = rhs(x + dt * k3x, a + dt * k3a);

      x += (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
      a += (dt / 6) * (k1a + 2 * k2a + 2 * k3a + k4a);
      pts.push({ t: (step + 1) * dt, x, a });
    }
    return pts;
  };

  const trajA = integrate(-1.0, 0.0);
  const trajB = integrate(1.0, 0.0);

  const finalA = trajA[trajA.length - 1].x;
  const finalB = trajB[trajB.length - 1].x;
  const endpointMse = 0.5 * ((finalA - 1.0) ** 2 + (finalB + 1.0) ** 2);
  const crossed = finalA > finalB;

  return {
    timeGrid,
    trajA,
    trajB,
    endpointMse,
    crossed,
    memoryCurve,
    bpttMemMB,
    adjointMemMB
  };
}

// ============================================================================
// 5. Lab R.4: Bootstrap Particle Filter (SMC) vs EKF in Multimodal Corridor
// ============================================================================

export interface ParticleFilterSmcCorridorParams {
  numParticles?: number;
  motionNoise?: number;
  sensorNoise?: number;
  resampleThreshold?: number;
  stepCount?: number;
  seed?: number;
}

export interface ParticleState {
  x: number;
  w: number;
}

export interface ParticleFilterTraceStep {
  step: number;
  trueX: number;
  ekfMean: number;
  smcMean: number;
  nEffRatio: number;
  modesActive: number;
}

export interface ParticleFilterSmcCorridorResult {
  doorPositions: number[];
  wallPosition: number;
  trueX: number;
  obsIsDoor: boolean;
  particles: ParticleState[];
  nEff: number;
  nEffRatio: number;
  resampled: boolean;
  smcMean: number;
  smcStd: number;
  ekfMean: number;
  ekfStd: number;
  smcErr: number;
  ekfErr: number;
  histBins: number[];
  trace: ParticleFilterTraceStep[];
}

/**
 * Deterministic Bootstrap Particle Filter (SMC) vs unimodal EKF in a 1D corridor
 * [0, 12] with three identical doors at {2.0, 6.0, 9.0} and a unique wall at 11.4.
 */
export function computeParticleFilterSmcCorridor(
  params: ParticleFilterSmcCorridorParams = {}
): ParticleFilterSmcCorridorResult {
  const numParticles = Math.max(10, Math.min(200, Math.round(params.numParticles ?? 120)));
  const motionNoise = Math.max(0.01, Math.min(1.5, params.motionNoise ?? 0.18));
  const sensorNoise = Math.max(0.05, Math.min(1.5, params.sensorNoise ?? 0.35));
  const resampleThreshold = Math.max(0.0, Math.min(1.0, params.resampleThreshold ?? 0.5));
  const stepCount = Math.max(0, Math.min(12, Math.round(params.stepCount ?? 12)));
  const seed = params.seed ?? 42;

  const corridorLen = 12.0;
  const doorPositions = [2.0, 6.0, 9.0];
  const wallPosition = 11.4;
  const stepDelta = 0.85;
  const startX = 1.2; // 1.2 + 12 * 0.85 = 11.4 (end-wall marker)
  const numBins = 24;

  const rng = createSeededRng(seed);

  // Stratified initial uniform prior over [0, 12]
  let particles: ParticleState[] = Array.from({ length: numParticles }, (_, i) => ({
    x: ((i + rng()) / numParticles) * corridorLen,
    w: 1.0 / numParticles
  }));

  // Unimodal EKF state initialized at corridor midpoint
  let ekfMean = 6.0;
  let ekfVar = 3.2 * 3.2;

  const clampCorridor = (x: number): number => Math.max(0.0, Math.min(corridorLen, x));

  const computeStats = (pts: ParticleState[]): { mean: number; std: number; nEff: number } => {
    let mean = 0;
    let sumSqW = 0;
    for (const p of pts) {
      mean += p.w * p.x;
      sumSqW += p.w * p.w;
    }
    let varVal = 0;
    for (const p of pts) {
      const dx = p.x - mean;
      varVal += p.w * dx * dx;
    }
    const nEff = sumSqW > 1e-15 ? 1.0 / sumSqW : numParticles;
    return { mean, std: Math.sqrt(Math.max(0, varVal)), nEff };
  };

  const computeHistogram = (pts: ParticleState[]): number[] => {
    const bins = Array(numBins).fill(0);
    const binWidth = corridorLen / numBins;
    for (const p of pts) {
      const idx = Math.max(0, Math.min(numBins - 1, Math.floor(p.x / binWidth)));
      bins[idx] += p.w;
    }
    return bins;
  };

  const countActiveModes = (bins: number[]): number => {
    const activeThresh = 0.045;
    let modes = 0;
    let inCluster = false;
    for (let i = 0; i < bins.length; i++) {
      if (bins[i] >= activeThresh) {
        if (!inCluster) {
          modes++;
          inCluster = true;
        }
      } else {
        inCluster = false;
      }
    }
    return modes;
  };

  const observationLikelihood = (x: number, isWall: boolean, isDoor: boolean): number => {
    const invTwoSigSq = 0.5 / (sensorNoise * sensorNoise);
    const pWall = Math.exp(-((x - wallPosition) ** 2) * invTwoSigSq);
    let pDoor = 0;
    for (const d of doorPositions) {
      const val = Math.exp(-((x - d) ** 2) * invTwoSigSq);
      if (val > pDoor) pDoor = val;
    }
    if (isWall) {
      return 0.01 + 0.99 * pWall;
    }
    if (isDoor) {
      return 0.02 + 0.98 * pDoor * (1.0 - 0.9 * pWall);
    }
    return 0.05 + 0.95 * (1.0 - 0.85 * pDoor) * (1.0 - 0.95 * pWall);
  };

  const systematicResample = (pts: ParticleState[]): ParticleState[] => {
    const N = pts.length;
    const cdf: number[] = Array(N);
    let acc = 0;
    for (let i = 0; i < N; i++) {
      acc += pts[i].w;
      cdf[i] = acc;
    }
    cdf[N - 1] = 1.0;

    const u0 = rng() / N;
    const out: ParticleState[] = Array(N);
    let idx = 0;
    for (let j = 0; j < N; j++) {
      const target = u0 + j / N;
      while (idx < N - 1 && target > cdf[idx]) {
        idx++;
      }
      out[j] = { x: pts[idx].x, w: 1.0 / N };
    }
    return out;
  };

  let trueX = startX;
  let obsIsDoor = false;
  let lastNEff = numParticles;
  let lastNEffRatio = 1.0;
  let lastResampled = false;
  let lastHist = computeHistogram(particles);
  let lastStats = computeStats(particles);

  const trace: ParticleFilterTraceStep[] = [
    {
      step: 0,
      trueX,
      ekfMean,
      smcMean: lastStats.mean,
      nEffRatio: 1.0,
      modesActive: countActiveModes(lastHist)
    }
  ];

  for (let step = 1; step <= stepCount; step++) {
    trueX = startX + step * stepDelta;
    const obsIsWall = Math.abs(trueX - wallPosition) <= 0.55;
    obsIsDoor = !obsIsWall && doorPositions.some((d) => Math.abs(trueX - d) <= 0.45);

    // 1. EKF Predict + Nearest-Neighbor Update
    const ekfMeanPred = ekfMean + stepDelta;
    const ekfVarPred = ekfVar + motionNoise * motionNoise;
    const measVar = sensorNoise * sensorNoise;
    if (obsIsWall) {
      const gain = ekfVarPred / (ekfVarPred + measVar);
      ekfMean = ekfMeanPred + gain * (wallPosition - ekfMeanPred);
      ekfVar = (1.0 - gain) * ekfVarPred;
    } else if (obsIsDoor) {
      let nearestDoor = doorPositions[0];
      let bestDist = Math.abs(ekfMeanPred - nearestDoor);
      for (let dIdx = 1; dIdx < doorPositions.length; dIdx++) {
        const dist = Math.abs(ekfMeanPred - doorPositions[dIdx]);
        if (dist < bestDist) {
          bestDist = dist;
          nearestDoor = doorPositions[dIdx];
        }
      }
      const gain = ekfVarPred / (ekfVarPred + measVar);
      ekfMean = ekfMeanPred + gain * (nearestDoor - ekfMeanPred);
      ekfVar = (1.0 - gain) * ekfVarPred;
    } else {
      ekfMean = ekfMeanPred;
      ekfVar = ekfVarPred;
    }

    // 2. SMC Predict + Weight Update
    let weightSum = 0;
    for (let i = 0; i < numParticles; i++) {
      const nextX = clampCorridor(particles[i].x + stepDelta + motionNoise * seededNormal(rng));
      const nextW = particles[i].w * observationLikelihood(nextX, obsIsWall, obsIsDoor);
      particles[i] = { x: nextX, w: nextW };
      weightSum += nextW;
    }
    if (weightSum > 1e-15) {
      for (let i = 0; i < numParticles; i++) {
        particles[i].w /= weightSum;
      }
    } else {
      for (let i = 0; i < numParticles; i++) {
        particles[i].w = 1.0 / numParticles;
      }
    }

    // Measure pre-resampling degeneracy and posterior stats
    lastStats = computeStats(particles);
    lastNEff = lastStats.nEff;
    lastNEffRatio = lastNEff / numParticles;
    lastHist = computeHistogram(particles);
    const modesActive = countActiveModes(lastHist);

    lastResampled = lastNEffRatio < resampleThreshold;
    if (lastResampled) {
      particles = systematicResample(particles);
      lastHist = computeHistogram(particles);
      lastStats = computeStats(particles);
    }

    trace.push({
      step,
      trueX,
      ekfMean,
      smcMean: lastStats.mean,
      nEffRatio: lastNEffRatio,
      modesActive
    });
  }

  const smcMean = lastStats.mean;
  const smcStd = lastStats.std;
  const ekfStd = Math.sqrt(Math.max(0, ekfVar));
  const smcErr = Math.abs(smcMean - trueX);
  const ekfErr = Math.abs(ekfMean - trueX);

  return {
    doorPositions,
    wallPosition,
    trueX,
    obsIsDoor,
    particles,
    nEff: lastNEff,
    nEffRatio: lastNEffRatio,
    resampled: lastResampled,
    smcMean,
    smcStd,
    ekfMean,
    ekfStd,
    smcErr,
    ekfErr,
    histBins: lastHist,
    trace
  };
}
