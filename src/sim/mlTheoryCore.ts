/**
 * Machine Learning & Probabilistic Reasoning Theory Simulation Kernels (Labs M.1..M.4, M.10)
 *
 * All solvers are deterministic (seeded Mulberry32 PRNG where needed) and
 * use exact linear algebra (Cholesky, Gauss-Jordan matrix inverse, log-determinant,
 * symmetric Jacobi eigenvalue decomposition, trapezoidal quadrature, Lanczos log-gamma).
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat2 = [[number, number], [number, number]];
export type Mat3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number]
];
export type Matrix = number[][];

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function seededNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// Linear Algebra Helpers
// ============================================================================

export function mat2Inverse(A: Mat2): { inv: Mat2; det: number } {
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  if (Math.abs(det) < 1e-15) {
    return { inv: [[1, 0], [0, 1]], det: 0 };
  }
  const inv: Mat2 = [
    [A[1][1] / det, -A[0][1] / det],
    [-A[1][0] / det, A[0][0] / det]
  ];
  return { inv, det };
}

export function matrixIdentity(n: number): Matrix {
  const I: Matrix = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) I[i][i] = 1;
  return I;
}

export function matrixMul(A: Matrix, B: Matrix): Matrix {
  const rowsA = A.length;
  const colsA = A[0].length;
  const colsB = B[0].length;
  const C: Matrix = Array.from({ length: rowsA }, () => Array(colsB).fill(0));
  for (let i = 0; i < rowsA; i++) {
    for (let k = 0; k < colsA; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < colsB; j++) {
        C[i][j] += aik * B[k][j];
      }
    }
  }
  return C;
}

export function matrixTranspose(A: Matrix): Matrix {
  const rows = A.length;
  const cols = A[0].length;
  const At: Matrix = Array.from({ length: cols }, () => Array(rows).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      At[j][i] = A[i][j];
    }
  }
  return At;
}

export function choleskyDecomposition(A: Matrix): { L: Matrix; success: boolean } {
  const n = A.length;
  const L: Matrix = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) {
        sum += L[i][k] * L[j][k];
      }
      if (i === j) {
        const val = A[i][i] - sum;
        if (val <= 1e-12) {
          return { L: matrixIdentity(n), success: false };
        }
        L[i][j] = Math.sqrt(val);
      } else {
        L[i][j] = (A[i][j] - sum) / (L[j][j] === 0 ? 1e-12 : L[j][j]);
      }
    }
  }
  return { L, success: true };
}

export function solveCholesky(L: Matrix, b: number[]): number[] {
  const n = L.length;
  const y = Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let k = 0; k < i; k++) {
      sum += L[i][k] * y[k];
    }
    y[i] = (b[i] - sum) / (L[i][i] === 0 ? 1e-12 : L[i][i]);
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = 0;
    for (let k = i + 1; k < n; k++) {
      sum += L[k][i] * x[k];
    }
    x[i] = (y[i] - sum) / (L[i][i] === 0 ? 1e-12 : L[i][i]);
  }
  return x;
}

export function solveLowerTriangular(L: Matrix, b: number[]): number[] {
  const n = L.length;
  const v = Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let k = 0; k < i; k++) {
      sum += L[i][k] * v[k];
    }
    const diag = L[i][i];
    if (!(diag > 1e-12)) {
      throw new Error(`solveLowerTriangular: invalid diagonal <= 1e-12 at row ${i} (${diag})`);
    }
    v[i] = (b[i] - sum) / diag;
  }
  return v;
}

export function matrixInverseCholesky(A: Matrix): { inv: Matrix; logDet: number; success: boolean } {
  const n = A.length;
  const { L, success } = choleskyDecomposition(A);
  if (!success) {
    return { inv: matrixIdentity(n), logDet: -Infinity, success: false };
  }
  let logDet = 0;
  for (let i = 0; i < n; i++) {
    logDet += 2 * Math.log(Math.max(1e-15, L[i][i]));
  }
  const inv: Matrix = Array.from({ length: n }, () => Array(n).fill(0));
  const I = matrixIdentity(n);
  for (let j = 0; j < n; j++) {
    const colSol = solveCholesky(L, I.map((row) => row[j]));
    for (let i = 0; i < n; i++) {
      inv[i][j] = colSol[i];
    }
  }
  return { inv, logDet, success: true };
}

export function symmetricJacobiEigenvalues(A: Matrix, maxIter = 100): { eigenvalues: number[]; eigenvectors: Matrix } {
  const n = A.length;
  const V = matrixIdentity(n);
  const S: Matrix = A.map((row) => [...row]);
  const eps = 1e-14;

  for (let iter = 0; iter < maxIter; iter++) {
    let maxOff = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const off = Math.abs(S[i][j]);
        if (off > maxOff) {
          maxOff = off;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < eps) break;

    const app = S[p][p];
    const aqq = S[q][q];
    const apq = S[p][q];

    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi);
    const s = Math.sin(phi);

    for (let i = 0; i < n; i++) {
      if (i !== p && i !== q) {
        const sip = S[i][p];
        const siq = S[i][q];
        S[i][p] = c * sip - s * siq;
        S[p][i] = S[i][p];
        S[i][q] = s * sip + c * siq;
        S[q][i] = S[i][q];
      }
    }
    S[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    S[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    S[p][q] = 0;
    S[q][p] = 0;

    for (let i = 0; i < n; i++) {
      const vip = V[i][p];
      const viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }

  const eigenvalues = S.map((row, i) => row[i]);
  return { eigenvalues, eigenvectors: V };
}

export function logGamma(z: number): number {
  const g = 7;
  const C = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  z -= 1;
  let x = C[0];
  for (let i = 1; i < g + 2; i++) {
    x += C[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

// ============================================================================
// 1. Kernel M.1 (`DecisionKlSim`)
// ============================================================================

export interface DecisionKlParams {
  w1?: number;
  mu1?: number;
  sigma1?: number;
  mu2?: number;
  sigma2?: number;
  muQ?: number;
  sigmaQ?: number;
  rho?: number;
  pi1?: number;
  L12?: number;
  L21?: number;
  lambda?: number;
}

export interface DecisionKlResult {
  grid: number[];
  p: number[];
  q: number[];
  entropyP: number;
  entropyQ: number;
  crossEntropy: number;
  klPQ: number;
  klQP: number;
  muStar: number;
  sigmaStar: number;
  klPQAtMomentMatch: number;
  muRevOpt: number;
  sigmaRevOpt: number;
  klQPAtRevOpt: number;
  mutualInfo: number;
  mu1: number;
  sigma1: number;
  mu2: number;
  sigma2: number;
  w1: number;
  bayes: {
    pC1: number[];
    pC2: number[];
    risk1: number[];
    risk2: number[];
    decision: number[];
    bayesRisk: number;
    abstentionFraction: number;
  };
}

export function computeDecisionKl(params: DecisionKlParams = {}): DecisionKlResult {
  const w1 = clamp(params.w1 ?? 0.5, 0.0, 1.0);
  const mu1 = params.mu1 ?? -1.5;
  const sigma1 = Math.max(0.15, params.sigma1 ?? 0.8);
  const mu2 = params.mu2 ?? 1.5;
  const sigma2 = Math.max(0.15, params.sigma2 ?? 1.0);
  const muQ = params.muQ ?? 0.0;
  const sigmaQ = Math.max(0.15, params.sigmaQ ?? 1.2);
  const rho = clamp(params.rho ?? 0.5, -0.98, 0.98);
  const pi1 = clamp(params.pi1 ?? 0.5, 0.01, 0.99);
  const L12 = params.L12 ?? 1.0;
  const L21 = params.L21 ?? 1.0;
  const lambda = clamp(params.lambda ?? 0.1, 0.0, 0.95);

  const numPoints = 241;
  const xMin = -6;
  const xMax = 6;
  const dx = (xMax - xMin) / (numPoints - 1);
  const grid: number[] = Array.from({ length: numPoints }, (_, i) => xMin + i * dx);

  const qPoints = 561;
  const qMin = -14;
  const qMax = 14;
  const qDx = (qMax - qMin) / (qPoints - 1);
  const qGrid: number[] = Array.from({ length: qPoints }, (_, i) => qMin + i * qDx);

  const normPdf = (x: number, mu: number, sigma: number) => {
    const s = Math.max(1e-12, sigma);
    const diff = (x - mu) / s;
    return Math.exp(-0.5 * diff * diff) / (s * Math.sqrt(2 * Math.PI));
  };

  const evalRawP = (x: number) => {
    const g1 = normPdf(x, mu1, sigma1);
    const g2 = normPdf(x, mu2, sigma2);
    return Math.max(1e-15, w1 * g1 + (1 - w1) * g2);
  };

  const evalRawQ = (x: number, m: number, s: number) => Math.max(1e-15, normPdf(x, m, s));

  const rawPWide = qGrid.map((x) => evalRawP(x));
  const rawQWide = qGrid.map((x) => evalRawQ(x, muQ, sigmaQ));

  let intPWide = 0;
  let intQWide = 0;
  for (let i = 0; i < qPoints; i++) {
    const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
    intPWide += w * rawPWide[i] * qDx;
    intQWide += w * rawQWide[i] * qDx;
  }

  const scaleP = 1 / Math.max(1e-12, intPWide);
  const scaleQ = 1 / Math.max(1e-12, intQWide);

  const pWide = rawPWide.map((val) => val * scaleP);
  const qWide = rawQWide.map((val) => val * scaleQ);

  // Evaluate visual grid [-6, 6] from exact untruncated PDFs normalized on [-14, 14]
  const p = grid.map((x) => evalRawP(x) * scaleP);
  const q = grid.map((x) => evalRawQ(x, muQ, sigmaQ) * scaleQ);

  let meanP = 0;
  for (let i = 0; i < qPoints; i++) {
    const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
    meanP += w * qGrid[i] * pWide[i] * qDx;
  }
  let varP = 0;
  for (let i = 0; i < qPoints; i++) {
    const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
    const diff = qGrid[i] - meanP;
    varP += w * diff * diff * pWide[i] * qDx;
  }
  const stdP = Math.sqrt(Math.max(0.01, varP));

  let entropyP = 0;
  let entropyQ = 0;
  let crossEntropy = 0;
  let klPQ = 0;
  let klQP = 0;

  for (let i = 0; i < qPoints; i++) {
    const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
    const pi = pWide[i];
    const qi = qWide[i];

    entropyP -= w * pi * Math.log(pi) * qDx;
    entropyQ -= w * qi * Math.log(qi) * qDx;
    crossEntropy -= w * pi * Math.log(qi) * qDx;
    klPQ += w * pi * Math.log(pi / qi) * qDx;
    klQP += w * qi * Math.log(qi / pi) * qDx;
  }

  const qStarWide = qGrid.map((x) => evalRawQ(x, meanP, stdP));
  let intQStar = 0;
  for (let i = 0; i < qPoints; i++) {
    const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
    intQStar += w * qStarWide[i] * qDx;
  }
  const scaleQStar = 1 / Math.max(1e-12, intQStar);
  let klPQAtMomentMatch = 0;
  for (let i = 0; i < qPoints; i++) {
    const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
    const pi = pWide[i];
    const qsi = qStarWide[i] * scaleQStar;
    klPQAtMomentMatch += w * pi * Math.log(pi / qsi) * qDx;
  }

  // Reverse KL mode-seeking optimization with fine coordinate descent refinement around peaks
  const evalRevKlWide = (mCand: number, sCand: number): number => {
    const qCand = qGrid.map((x) => evalRawQ(x, mCand, sCand));
    let intC = 0;
    for (let i = 0; i < qPoints; i++) {
      const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
      intC += w * qCand[i] * qDx;
    }
    const scaleC = 1 / Math.max(1e-12, intC);
    let klVal = 0;
    for (let i = 0; i < qPoints; i++) {
      const w = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;
      const qi = qCand[i] * scaleC;
      const pi = pWide[i];
      klVal += w * qi * Math.log(qi / pi) * qDx;
    }
    return klVal;
  };

  const tallerMu = w1 >= 0.5 ? mu1 : mu2;
  const tallerSigma = w1 >= 0.5 ? sigma1 : sigma2;
  let muRevOpt = tallerMu;
  let sigmaRevOpt = tallerSigma;
  let minKlQP = Infinity;

  const testMus = [mu1, mu2, (mu1 + mu2) / 2, 0, tallerMu - 0.2, tallerMu + 0.2];
  const testSigmas = [sigma1, sigma2, 0.3, 0.5, 0.8, 1.0, tallerSigma * 0.7];
  for (const mCand of testMus) {
    for (const sCand of testSigmas) {
      const sClamped = Math.max(0.1, sCand);
      const klVal = evalRevKlWide(mCand, sClamped);
      if (klVal < minKlQP) {
        minKlQP = klVal;
        muRevOpt = mCand;
        sigmaRevOpt = sClamped;
      }
    }
  }

  // Fine coordinate descent refinement for reverse KL
  let curMu = muRevOpt;
  let curSig = sigmaRevOpt;
  let curKl = minKlQP;
  const stepSizes = [0.1, 0.02, 0.005];
  for (const step of stepSizes) {
    let improved = true;
    while (improved) {
      improved = false;
      for (const dm of [-step, step]) {
        for (const ds of [-step, step]) {
          const mTry = curMu + dm;
          const sTry = Math.max(0.1, curSig + ds);
          const klVal = evalRevKlWide(mTry, sTry);
          if (klVal < curKl) {
            curKl = klVal;
            curMu = mTry;
            curSig = sTry;
            improved = true;
          }
        }
      }
    }
  }
  muRevOpt = curMu;
  sigmaRevOpt = curSig;
  minKlQP = curKl;

  const mutualInfo = -0.5 * Math.log(Math.max(1e-6, 1 - rho * rho));

  const pC1Arr: number[] = [];
  const pC2Arr: number[] = [];
  const risk1Arr: number[] = [];
  const risk2Arr: number[] = [];
  const decisionArr: number[] = [];

  for (let i = 0; i < numPoints; i++) {
    const x = grid[i];
    const likelihood1 = normPdf(x, mu1, sigma1);
    const likelihood2 = normPdf(x, mu2, sigma2);
    const evidence = pi1 * likelihood1 + (1 - pi1) * likelihood2;
    const post1 = evidence > 1e-12 ? (pi1 * likelihood1) / evidence : 0.5;
    const post2 = evidence > 1e-12 ? ((1 - pi1) * likelihood2) / evidence : 0.5;

    pC1Arr.push(post1);
    pC2Arr.push(post2);

    const r1 = L12 * post2;
    const r2 = L21 * post1;
    risk1Arr.push(r1);
    risk2Arr.push(r2);

    const minClassRisk = Math.min(r1, r2);
    if (lambda < minClassRisk) {
      decisionArr.push(2);
    } else if (r1 <= r2) {
      decisionArr.push(0);
    } else {
      decisionArr.push(1);
    }
  }

  let totalEvidenceMass = 0;
  let rejectMass = 0;
  let totalBayesRisk = 0;
  for (let i = 0; i < qPoints; i++) {
    const x = qGrid[i];
    const likelihood1 = normPdf(x, mu1, sigma1);
    const likelihood2 = normPdf(x, mu2, sigma2);
    const evidence = pi1 * likelihood1 + (1 - pi1) * likelihood2;
    const post1 = evidence > 1e-12 ? (pi1 * likelihood1) / evidence : 0.5;
    const post2 = evidence > 1e-12 ? ((1 - pi1) * likelihood2) / evidence : 0.5;

    const r1 = L12 * post2;
    const r2 = L21 * post1;
    const minClassRisk = Math.min(r1, r2);
    const wgt = i === 0 || i === qPoints - 1 ? 0.5 : 1.0;

    totalEvidenceMass += wgt * evidence * qDx;
    if (lambda < minClassRisk) {
      rejectMass += wgt * evidence * qDx;
      totalBayesRisk += wgt * lambda * evidence * qDx;
    } else if (r1 <= r2) {
      totalBayesRisk += wgt * r1 * evidence * qDx;
    } else {
      totalBayesRisk += wgt * r2 * evidence * qDx;
    }
  }

  totalBayesRisk /= Math.max(1e-12, totalEvidenceMass);
  const abstentionFraction = rejectMass / Math.max(1e-12, totalEvidenceMass);

  return {
    grid,
    p,
    q,
    entropyP,
    entropyQ,
    crossEntropy,
    klPQ,
    klQP,
    muStar: meanP,
    sigmaStar: stdP,
    klPQAtMomentMatch,
    muRevOpt,
    sigmaRevOpt,
    klQPAtRevOpt: minKlQP,
    mutualInfo,
    mu1,
    sigma1,
    mu2,
    sigma2,
    w1,
    bayes: {
      pC1: pC1Arr,
      pC2: pC2Arr,
      risk1: risk1Arr,
      risk2: risk2Arr,
      decision: decisionArr,
      bayesRisk: totalBayesRisk,
      abstentionFraction
    }
  };
}

// ============================================================================
// 2. Kernel M.2 (`GaussianExpFamSim`)
// ============================================================================

export interface GaussianExpFamParams {
  mu1?: number;
  mu2?: number;
  sigma1?: number;
  sigma2?: number;
  rho?: number;
  x2Val?: number;
  xOut?: number;
  nu?: number;
  alpha0?: number;
  beta0?: number;
  trialsN?: number;
  headsM?: number;
}

export interface PartitionedGaussianResult {
  mu: Vec2;
  sigma: Mat2;
  precision: Mat2;
  marginal: { mean: number; variance: number };
  conditional: {
    mean: number;
    variance: number;
    schurPrecisionVar: number;
  };
  grid1: number[];
  marginalPdf: number[];
  conditionalPdf: number[];
  ellipse1Sigma: Vec2[];
  ellipse2Sigma: Vec2[];
}

export interface StudentTvGaussianResult {
  cleanPoints: number[];
  outlierVal: number;
  gaussianMle: { mean: number; std: number };
  studentRobust: { mu: number; sigma: number; nu: number };
  wOutlier: number;
  meanShiftGaussian: number;
  meanShiftStudent: number;
  grid: number[];
  gaussianPdf: number[];
  studentPdf: number[];
}

export interface BetaBernoulliResult {
  alpha0: number;
  beta0: number;
  trialsN: number;
  headsM: number;
  alphaN: number;
  betaN: number;
  priorMean: number;
  mle: number;
  posteriorMean: number;
  posteriorMode: number;
  posteriorVariance: number;
  grid: number[];
  priorPdf: number[];
  likelihoodShape: number[];
  posteriorPdf: number[];
}

export function computePartitionedGaussian(params: GaussianExpFamParams = {}): PartitionedGaussianResult {
  const mu1 = params.mu1 ?? 0.0;
  const mu2 = params.mu2 ?? 0.0;
  const sigma1 = Math.max(0.1, params.sigma1 ?? 1.0);
  const sigma2 = Math.max(0.1, params.sigma2 ?? 1.5);
  const rho = clamp(params.rho ?? 0.6, -0.95, 0.95);
  const x2Val = params.x2Val ?? 1.0;

  const cov12 = rho * sigma1 * sigma2;
  const Sigma: Mat2 = [
    [sigma1 * sigma1, cov12],
    [cov12, sigma2 * sigma2]
  ];

  const { inv: Lambda } = mat2Inverse(Sigma);
  const schurPrecisionVar = 1 / Math.max(1e-12, Lambda[0][0]);

  const condMean = mu1 + rho * (sigma1 / sigma2) * (x2Val - mu2);
  const condVar = sigma1 * sigma1 * (1 - rho * rho);
  const condStd = Math.sqrt(Math.max(1e-6, condVar));

  const numGrid = 161;
  const gLo = Math.min(mu1 - 3.5 * sigma1, condMean - 3.5 * condStd, -5);
  const gHi = Math.max(mu1 + 3.5 * sigma1, condMean + 3.5 * condStd, 5);
  const grid1: number[] = Array.from({ length: numGrid }, (_, i) => gLo + (i * (gHi - gLo)) / (numGrid - 1));

  const normPdf = (x: number, m: number, s: number) => {
    const sd = Math.max(1e-12, s);
    const d = (x - m) / sd;
    return Math.exp(-0.5 * d * d) / (sd * Math.sqrt(2 * Math.PI));
  };

  const marginalPdf = grid1.map((x) => normPdf(x, mu1, sigma1));
  const conditionalPdf = grid1.map((x) => normPdf(x, condMean, Math.sqrt(Math.max(1e-6, condVar))));

  const ellipse1Sigma: Vec2[] = [];
  const ellipse2Sigma: Vec2[] = [];
  const { L } = choleskyDecomposition(Sigma);

  for (let i = 0; i <= 36; i++) {
    const theta = (i / 36) * 2 * Math.PI;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);

    const x1_1 = mu1 + L[0][0] * cosT;
    const x2_1 = mu2 + L[1][0] * cosT + L[1][1] * sinT;
    ellipse1Sigma.push([x1_1, x2_1]);

    const x1_2 = mu1 + 2 * L[0][0] * cosT;
    const x2_2 = mu2 + 2 * (L[1][0] * cosT + L[1][1] * sinT);
    ellipse2Sigma.push([x1_2, x2_2]);
  }

  return {
    mu: [mu1, mu2],
    sigma: Sigma,
    precision: Lambda,
    marginal: { mean: mu1, variance: sigma1 * sigma1 },
    conditional: { mean: condMean, variance: condVar, schurPrecisionVar },
    grid1,
    marginalPdf,
    conditionalPdf,
    ellipse1Sigma,
    ellipse2Sigma
  };
}

export function computeStudentTVsGaussian(params: GaussianExpFamParams = {}): StudentTvGaussianResult {
  const cleanPoints = [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
  const xOut = params.xOut ?? 10.0;
  const nu = Math.max(1.0, params.nu ?? 4.0);
  const allPoints = [...cleanPoints, xOut];

  const cleanMean = 0;

  const sumAll = allPoints.reduce((a, b) => a + b, 0);
  const meanMle = sumAll / allPoints.length;
  const varMle = allPoints.reduce((acc, x) => acc + (x - meanMle) ** 2, 0) / allPoints.length;
  const stdMle = Math.sqrt(Math.max(1e-4, varMle));

  let muT = meanMle;
  let sigmaT = stdMle;
  let wOutlier = 1.0;

  for (let iter = 0; iter < 40; iter++) {
    let sumW = 0;
    let sumWX = 0;
    let sumWResSq = 0;
    const weights: number[] = [];

    for (const x of allPoints) {
      const mahalanobisSq = ((x - muT) / Math.max(1e-4, sigmaT)) ** 2;
      const w = (nu + 1) / (nu + mahalanobisSq);
      weights.push(w);
      sumW += w;
      sumWX += w * x;
    }
    muT = sumWX / Math.max(1e-12, sumW);

    for (let i = 0; i < allPoints.length; i++) {
      const x = allPoints[i];
      const w = weights[i];
      sumWResSq += w * (x - muT) ** 2;
    }
    sigmaT = Math.sqrt(Math.max(1e-4, sumWResSq / Math.max(1, allPoints.length)));
    wOutlier = weights[weights.length - 1];
  }

  const meanShiftGaussian = Math.abs(meanMle - cleanMean);
  const meanShiftStudent = Math.abs(muT - cleanMean);

  const numGrid = 61;
  const grid: number[] = Array.from({ length: numGrid }, (_, i) => -4 + (i * 18) / (numGrid - 1));

  const normPdf = (x: number, m: number, s: number) => {
    const sd = Math.max(1e-12, s);
    const d = (x - m) / sd;
    return Math.exp(-0.5 * d * d) / (sd * Math.sqrt(2 * Math.PI));
  };

  const studentPdfVal = (x: number, m: number, s: number, deg: number) => {
    const sd = Math.max(1e-12, s);
    const y = (x - m) / sd;
    const coeff = Math.exp(logGamma((deg + 1) / 2) - logGamma(deg / 2)) / (Math.sqrt(deg * Math.PI) * sd);
    return coeff * Math.pow(1 + (y * y) / deg, -(deg + 1) / 2);
  };

  const gaussianPdf = grid.map((x) => normPdf(x, meanMle, stdMle));
  const studentPdf = grid.map((x) => studentPdfVal(x, muT, sigmaT, nu));

  return {
    cleanPoints,
    outlierVal: xOut,
    gaussianMle: { mean: meanMle, std: stdMle },
    studentRobust: { mu: muT, sigma: sigmaT, nu },
    wOutlier,
    meanShiftGaussian,
    meanShiftStudent,
    grid,
    gaussianPdf,
    studentPdf
  };
}

export function computeBetaBernoulli(params: GaussianExpFamParams = {}): BetaBernoulliResult {
  const alpha0 = Math.max(0.1, params.alpha0 ?? 2.0);
  const beta0 = Math.max(0.1, params.beta0 ?? 2.0);
  const trialsN = Math.max(1, params.trialsN ?? 20);
  const headsM = clamp(params.headsM ?? 12, 0, trialsN);

  const alphaN = alpha0 + headsM;
  const betaN = beta0 + (trialsN - headsM);

  const priorMean = alpha0 / (alpha0 + beta0);
  const mle = headsM / trialsN;
  const posteriorMean = alphaN / (alphaN + betaN);
  const posteriorMode = alphaN > 1 && betaN > 1 ? (alphaN - 1) / (alphaN + betaN - 2) : posteriorMean;
  const posteriorVariance = (alphaN * betaN) / ((alphaN + betaN) ** 2 * (alphaN + betaN + 1));

  const numGrid = 101;
  const grid: number[] = Array.from({ length: numGrid }, (_, i) => 0.005 + (i * 0.99) / (numGrid - 1));

  const betaPdfVal = (theta: number, a: number, b: number) => {
    const t = clamp(theta, 1e-6, 1 - 1e-6);
    const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
    return Math.exp((a - 1) * Math.log(t) + (b - 1) * Math.log(1 - t) - logB);
  };

  const priorPdf = grid.map((th) => betaPdfVal(th, alpha0, beta0));
  const likelihoodShape = grid.map((th) => {
    const t = clamp(th, 1e-6, 1 - 1e-6);
    return Math.pow(t, headsM) * Math.pow(1 - t, trialsN - headsM);
  });
  const posteriorPdf = grid.map((th) => betaPdfVal(th, alphaN, betaN));

  return {
    alpha0,
    beta0,
    trialsN,
    headsM,
    alphaN,
    betaN,
    priorMean,
    mle,
    posteriorMean,
    posteriorMode,
    posteriorVariance,
    grid,
    priorPdf,
    likelihoodShape,
    posteriorPdf
  };
}

// ============================================================================
// 3. Kernel M.3 (`EvidenceLaplaceSim`)
// ============================================================================

export interface EvidenceLaplaceParams {
  noiseStd?: number;
  capacityM?: number;
  alpha?: number;
  beta?: number;
  lambdaRidge?: number;
}

export interface BiasVarianceResult {
  datasetsCount: number;
  capacityM: number;
  noiseStd: number;
  grid: number[];
  meanPred: number[];
  bias2: number;
  variance: number;
  noiseFloor: number;
  totalMse: number;
  noiselessMse: number;
  individualCurves: number[][];
}

export interface BayesianLinearRegressionResult {
  capacityM: number;
  alpha: number;
  beta: number;
  mN: number[];
  sn: Matrix;
  gamma: number;
  xTrain: number[];
  tTrain: number[];
  logEvidence: number;
  evidenceVsM: { m: number; evidence: number }[];
  grid: number[];
  predictiveMean: number[];
  predictiveStd: number[];
}

export interface LaplaceLogisticResult {
  wMap: number[];
  hessian: Matrix;
  sn: Matrix;
  minEigenvalue: number;
  grid: { x: number; y: number; pPlug: number; pLap: number }[];
  weightEllipse: Vec2[];
  dataset: { x: Vec2; y: number }[];
  uncertaintyGapAvg: number;
  farModerationGap: number;
}

export function computeBiasVariance(params: EvidenceLaplaceParams = {}): BiasVarianceResult {
  const noiseStd = Math.max(0.01, params.noiseStd ?? 0.2);
  const M = Math.max(1, Math.min(12, params.capacityM ?? 4));
  const K = 24;
  const N = 16;
  const lambdaRidge = params.lambdaRidge ?? 1e-4;

  const rng = createSeededRng(42);
  const gridCount = 61;
  const grid: number[] = Array.from({ length: gridCount }, (_, i) => i / (gridCount - 1));

  const trueFunc = (x: number) => Math.sin(2 * Math.PI * x);
  const trueEvaluated = grid.map((x) => trueFunc(x));

  const buildPhi = (xVals: number[], degree: number) => {
    return xVals.map((x) => {
      const row = [1];
      for (let j = 1; j <= degree; j++) {
        row.push(Math.pow(x, j));
      }
      return row;
    });
  };

  const individualCurves: number[][] = [];
  const allPredictions: number[][] = Array.from({ length: gridCount }, () => []);

  for (let k = 0; k < K; k++) {
    const xTrain = Array.from({ length: N }, (_, i) => (i + 0.5) / N + (rng() - 0.5) * 0.03);
    const tTrain = xTrain.map((x) => trueFunc(x) + seededNormal(rng) * noiseStd);

    const Phi = buildPhi(xTrain, M);
    const PhiT = matrixTranspose(Phi);
    const PhiTPhi = matrixMul(PhiT, Phi);
    const nCols = PhiTPhi.length;
    for (let i = 0; i < nCols; i++) PhiTPhi[i][i] += lambdaRidge;

    const PhiTt = matrixMul(PhiT, tTrain.map((v) => [v])).map((row) => row[0]);
    const { L, success } = choleskyDecomposition(PhiTPhi);
    const w = success ? solveCholesky(L, PhiTt) : Array(nCols).fill(0);

    const PhiGrid = buildPhi(grid, M);
    const predK = PhiGrid.map((row) => row.reduce((sum, phiVal, idx) => sum + phiVal * w[idx], 0));
    individualCurves.push(predK);
    for (let i = 0; i < gridCount; i++) {
      allPredictions[i].push(predK[i]);
    }
  }

  const meanPred = allPredictions.map((preds) => preds.reduce((a, b) => a + b, 0) / K);

  let bias2Sum = 0;
  let varSum = 0;
  let noiselessMseSum = 0;
  for (let i = 0; i < gridCount; i++) {
    const diffBias = meanPred[i] - trueEvaluated[i];
    bias2Sum += diffBias * diffBias;

    let varI = 0;
    const preds = allPredictions[i];
    for (const pVal of preds) {
      varI += (pVal - meanPred[i]) ** 2;
      noiselessMseSum += (pVal - trueEvaluated[i]) ** 2;
    }
    varSum += varI / K;
  }

  const bias2 = bias2Sum / gridCount;
  const variance = varSum / gridCount;
  const noiseFloor = noiseStd * noiseStd;
  const noiselessMse = noiselessMseSum / (K * gridCount);
  const totalMse = noiselessMse + noiseFloor;

  return {
    datasetsCount: K,
    capacityM: M,
    noiseStd,
    grid,
    meanPred,
    bias2,
    variance,
    noiseFloor,
    totalMse,
    noiselessMse,
    individualCurves: individualCurves.slice(0, 6)
  };
}

export function computeBayesianLinearRegression(params: EvidenceLaplaceParams = {}): BayesianLinearRegressionResult {
  const alpha = Math.max(1e-4, params.alpha ?? 0.05);
  const beta = Math.max(1e-4, params.beta ?? 25.0);
  const M = Math.max(1, Math.min(10, params.capacityM ?? 5));
  const N = 15;

  const rng = createSeededRng(1337);
  const xTrain = Array.from({ length: N }, (_, i) => i / (N - 1));
  const tTrain = xTrain.map((x) => Math.sin(2 * Math.PI * x) + seededNormal(rng) * Math.sqrt(1 / beta));

  const buildPhi = (xVals: number[], deg: number) => {
    return xVals.map((x) => {
      const row = [1];
      for (let j = 1; j <= deg; j++) {
        row.push(Math.pow(x, j));
      }
      return row;
    });
  };

  const Phi = buildPhi(xTrain, M);
  const PhiT = matrixTranspose(Phi);
  const PhiTPhi = matrixMul(PhiT, Phi);
  const nCols = PhiTPhi.length;

  const A: Matrix = Array.from({ length: nCols }, () => Array(nCols).fill(0));
  for (let i = 0; i < nCols; i++) {
    for (let j = 0; j < nCols; j++) {
      A[i][j] = beta * PhiTPhi[i][j];
      if (i === j) A[i][j] += alpha;
    }
  }

  const { inv: Sn, logDet: logDetA, success } = matrixInverseCholesky(A);
  const PhiTt = matrixMul(PhiT, tTrain.map((v) => [v])).map((row) => row[0]);
  const betaPhiTt = PhiTt.map((v) => beta * v);
  const { L } = choleskyDecomposition(A);
  const mN = success ? solveCholesky(L, betaPhiTt) : Array(nCols).fill(0);

  // Compute eigenvalues of beta * Phi^T * Phi via symmetricJacobiEigenvalues
  const betaPhiTPhi = PhiTPhi.map((row) => row.map((v) => beta * v));
  const { eigenvalues } = symmetricJacobiEigenvalues(betaPhiTPhi);
  let gamma = 0;
  for (const lam of eigenvalues) {
    gamma += lam / (alpha + Math.max(0, lam));
  }

  let sumResSq = 0;
  for (let i = 0; i < N; i++) {
    let pred = 0;
    for (let j = 0; j < nCols; j++) pred += Phi[i][j] * mN[j];
    sumResSq += (tTrain[i] - pred) ** 2;
  }
  let sumWeightSq = mN.reduce((acc, w) => acc + w * w, 0);
  const EN = (beta / 2) * sumResSq + (alpha / 2) * sumWeightSq;

  const logEvidence =
    (nCols / 2) * Math.log(alpha) +
    (N / 2) * Math.log(beta) -
    EN -
    0.5 * logDetA -
    (N / 2) * Math.log(2 * Math.PI);

  const evidenceVsM: { m: number; evidence: number }[] = [];
  for (let testM = 1; testM <= 10; testM++) {
    const pM = buildPhi(xTrain, testM);
    const pMT = matrixTranspose(pM);
    const pMTPM = matrixMul(pMT, pM);
    const dim = testM + 1;
    const matA: Matrix = Array.from({ length: dim }, () => Array(dim).fill(0));
    for (let i = 0; i < dim; i++) {
      for (let j = 0; j < dim; j++) {
        matA[i][j] = beta * pMTPM[i][j];
        if (i === j) matA[i][j] += alpha;
      }
    }
    const { inv: sMat, logDet: ldA, success: sOk } = matrixInverseCholesky(matA);
    if (!sOk) {
      evidenceVsM.push({ m: testM, evidence: -Infinity });
      continue;
    }
    const pMTt = matrixMul(pMT, tTrain.map((v) => [v])).map((row) => row[0]).map((v) => beta * v);
    const { L: lMat } = choleskyDecomposition(matA);
    const mW = solveCholesky(lMat, pMTt);
    let sqErr = 0;
    for (let i = 0; i < N; i++) {
      let pr = 0;
      for (let j = 0; j < dim; j++) pr += pM[i][j] * mW[j];
      sqErr += (tTrain[i] - pr) ** 2;
    }
    let wNormSq = mW.reduce((acc, w) => acc + w * w, 0);
    let eVal = (beta / 2) * sqErr + (alpha / 2) * wNormSq;
    let ev = (dim / 2) * Math.log(alpha) + (N / 2) * Math.log(beta) - eVal - 0.5 * ldA - (N / 2) * Math.log(2 * Math.PI);
    evidenceVsM.push({ m: testM, evidence: ev });
  }

  const gridCount = 61;
  const grid: number[] = Array.from({ length: gridCount }, (_, i) => i / (gridCount - 1));
  const PhiGrid = buildPhi(grid, M);

  const predictiveMean: number[] = [];
  const predictiveStd: number[] = [];

  for (let i = 0; i < gridCount; i++) {
    const phiX = PhiGrid[i];
    let mu = 0;
    for (let j = 0; j < nCols; j++) mu += phiX[j] * mN[j];

    let quad = 0;
    for (let r = 0; r < nCols; r++) {
      for (let c = 0; c < nCols; c++) {
        quad += phiX[r] * Sn[r][c] * phiX[c];
      }
    }
    const varPred = 1 / beta + quad;
    predictiveMean.push(mu);
    predictiveStd.push(Math.sqrt(Math.max(1e-6, varPred)));
  }

  return {
    capacityM: M,
    alpha,
    beta,
    mN,
    sn: Sn,
    gamma,
    xTrain,
    tTrain,
    logEvidence,
    evidenceVsM,
    grid,
    predictiveMean,
    predictiveStd
  };
}

export function computeLaplaceLogistic(params: EvidenceLaplaceParams = {}): LaplaceLogisticResult {
  const alpha = Math.max(0.01, params.alpha ?? 1.0);
  const rng = createSeededRng(777);

  const nPerClass = 12;
  const c1 = Array.from({ length: nPerClass }, () => [-1.2 + seededNormal(rng) * 0.4, -1.0 + seededNormal(rng) * 0.4]);
  const c2 = Array.from({ length: nPerClass }, () => [1.2 + seededNormal(rng) * 0.4, 1.0 + seededNormal(rng) * 0.4]);

  const dataset: { x: Vec2; y: number }[] = [
    ...c1.map((pt) => ({ x: pt as Vec2, y: 0 })),
    ...c2.map((pt) => ({ x: pt as Vec2, y: 1 }))
  ];

  const sigmoid = (z: number) => 1 / (1 + Math.exp(-clamp(z, -30, 30)));

  let w = [0, 0.5, -0.5];
  const dim = 3;

  for (let iter = 0; iter < 20; iter++) {
    let grad = [alpha * w[0], alpha * w[1], alpha * w[2]];
    const H: Matrix = Array.from({ length: dim }, () => Array(dim).fill(0));
    for (let i = 0; i < dim; i++) H[i][i] = alpha;

    for (const d of dataset) {
      const phi = [1, d.x[0], d.x[1]];
      const a = w[0] * phi[0] + w[1] * phi[1] + w[2] * phi[2];
      const yHat = sigmoid(a);
      const err = yHat - d.y;

      for (let i = 0; i < dim; i++) {
        grad[i] += err * phi[i];
      }

      const weightFactor = yHat * (1 - yHat);
      for (let i = 0; i < dim; i++) {
        for (let j = 0; j < dim; j++) {
          H[i][j] += weightFactor * phi[i] * phi[j];
        }
      }
    }

    const { L, success } = choleskyDecomposition(H);
    if (!success) break;
    const delta = solveCholesky(L, grad);
    for (let i = 0; i < dim; i++) w[i] -= 0.8 * delta[i];
  }

  const HFinal: Matrix = Array.from({ length: dim }, () => Array(dim).fill(0));
  for (let i = 0; i < dim; i++) HFinal[i][i] = alpha;

  for (const d of dataset) {
    const phi = [1, d.x[0], d.x[1]];
    const a = w[0] * phi[0] + w[1] * phi[1] + w[2] * phi[2];
    const yHat = sigmoid(a);
    const wf = yHat * (1 - yHat);
    for (let i = 0; i < dim; i++) {
      for (let j = 0; j < dim; j++) {
        HFinal[i][j] += wf * phi[i] * phi[j];
      }
    }
  }

  const { inv: Sn } = matrixInverseCholesky(HFinal);
  const { eigenvalues } = symmetricJacobiEigenvalues(HFinal);
  const minEigenvalue = Math.min(...eigenvalues);

  const gridRes = 21;
  const grid: { x: number; y: number; pPlug: number; pLap: number }[] = [];
  let totalGap = 0;
  let countGrid = 0;
  let farGapSum = 0;
  let farCount = 0;

  for (let i = 0; i < gridRes; i++) {
    const xCoord = -3 + (i * 6) / (gridRes - 1);
    for (let j = 0; j < gridRes; j++) {
      const yCoord = -3 + (j * 6) / (gridRes - 1);
      const phi = [1, xCoord, yCoord];
      const muA = w[0] * phi[0] + w[1] * phi[1] + w[2] * phi[2];
      const pPlug = sigmoid(muA);

      let sSq = 0;
      for (let r = 0; r < dim; r++) {
        for (let c = 0; c < dim; c++) {
          sSq += phi[r] * Sn[r][c] * phi[c];
        }
      }

      const kappa = 1 / Math.sqrt(1 + (Math.PI * Math.max(0, sSq)) / 8);
      const pLap = sigmoid(kappa * muA);

      grid.push({ x: xCoord, y: yCoord, pPlug, pLap });
      totalGap += Math.abs(pPlug - pLap);
      countGrid++;

      // Far from data (e.g. outer corners where |x| > 2 or |y| > 2)
      if (Math.abs(xCoord) > 2.0 || Math.abs(yCoord) > 2.0) {
        farGapSum += Math.abs(pPlug - pLap);
        farCount++;
      }
    }
  }

  // Weight ellipse contour from posterior covariance Sn (submatrix for weights [w1, w2])
  const weightEllipse: Vec2[] = [];
  const CovW2: Mat2 = [
    [Sn[1][1], Sn[1][2]],
    [Sn[2][1], Sn[2][2]]
  ];
  const { L: lCovW2, success: covOk } = choleskyDecomposition(CovW2);
  if (covOk) {
    for (let i = 0; i <= 36; i++) {
      const theta = (i / 36) * 2 * Math.PI;
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      const w1Val = w[1] + lCovW2[0][0] * c;
      const w2Val = w[2] + lCovW2[1][0] * c + lCovW2[1][1] * s;
      weightEllipse.push([w1Val, w2Val]);
    }
  } else {
    for (let i = 0; i <= 36; i++) {
      const theta = (i / 36) * 2 * Math.PI;
      weightEllipse.push([w[1] + Math.cos(theta) * 0.1, w[2] + Math.sin(theta) * 0.1]);
    }
  }

  return {
    wMap: w,
    hessian: HFinal,
    sn: Sn,
    minEigenvalue,
    grid,
    weightEllipse,
    dataset,
    uncertaintyGapAvg: totalGap / Math.max(1, countGrid),
    farModerationGap: farCount > 0 ? farGapSum / farCount : 0
  };
}

// ============================================================================
// 4. Kernel M.4 (`KernelsSvmGpSim`)
// ============================================================================

export interface KernelsSvmGpParams {
  kernelType?: "linear" | "poly" | "rbf" | "matern52" | "periodic";
  C?: number;
  ell?: number;
  sigmaN?: number;
  signalVar?: number;
  dataset?: { x: Vec2; y: number }[];
  trainPoints?: { x: number; y: number }[];
}

export interface DualSvmResult {
  alphas: number[];
  bias: number;
  supportVectorIndices: number[];
  marginSupportIndices: number[];
  kktViolationsCount: number;
  decisionGrid: { x: number; y: number; score: number }[];
  marginWidth: number;
  dataset: { x: Vec2; y: number }[];
}

export interface RvmArdResult {
  initialAlphas: number[];
  finalAlphas: number[];
  activeMask: boolean[];
  prunedFraction: number;
  predictiveMean: number[];
  predictiveStd: number[];
  lmlTrajectory: number[];
  grid: number[];
  xTrain: number[];
  tTrain: number[];
  basisCenters: number[];
}

export interface GpRegressionResult {
  grid: number[];
  posteriorMean: number[];
  posteriorStd: number[];
  logMarginalLikelihood: number;
  samples: number[][];
  xTrain: number[];
  yTrain: number[];
}

export function computeDualSvm(params: KernelsSvmGpParams = {}): DualSvmResult {
  const C = Math.max(0.1, params.C ?? 10.0);
  const ell = Math.max(0.1, params.ell ?? 1.0);
  const kType = params.kernelType ?? "rbf";

  const dataset = params.dataset ?? [
    { x: [-1.2, -1.0], y: -1 },
    { x: [-1.0, -0.8], y: -1 },
    { x: [-0.9, -1.2], y: -1 },
    { x: [-1.5, -1.1], y: -1 },
    { x: [-0.8, -0.7], y: -1 },
    { x: [-1.1, -1.3], y: -1 },
    { x: [1.2, 1.0], y: 1 },
    { x: [1.0, 0.8], y: 1 },
    { x: [0.9, 1.2], y: 1 },
    { x: [1.5, 1.1], y: 1 },
    { x: [0.8, 0.7], y: 1 },
    { x: [1.1, 1.3], y: 1 }
  ];
  const N = dataset.length;

  const kernelFn = (x1: Vec2, x2: Vec2) => {
    const dx = x1[0] - x2[0];
    const dy = x1[1] - x2[1];
    if (kType === "linear") {
      return x1[0] * x2[0] + x1[1] * x2[1];
    } else if (kType === "poly") {
      const dot = x1[0] * x2[0] + x1[1] * x2[1];
      return Math.pow(dot + 1, 3);
    } else {
      const distSq = dx * dx + dy * dy;
      return Math.exp(-distSq / (2 * ell * ell));
    }
  };

  const alphas = Array(N).fill(0);
  let b = 0;

  // Run robust SMO passes (up to 200 iterations for convergence)
  for (let iter = 0; iter < 200; iter++) {
    let changed = 0;
    for (let i = 0; i < N; i++) {
      let ei = b - dataset[i].y;
      for (let j = 0; j < N; j++) {
        ei += dataset[j].y * alphas[j] * kernelFn(dataset[j].x, dataset[i].x);
      }

      const yi = dataset[i].y;
      if ((yi * ei < -1e-3 && alphas[i] < C) || (yi * ei > 1e-3 && alphas[i] > 0)) {
        // Pick j greedily by max |ei - ej|
        let maxDelta = -1;
        let j = (i + 1) % N;
        for (let candidate = 0; candidate < N; candidate++) {
          if (candidate === i) continue;
          let ej = b - dataset[candidate].y;
          for (let k = 0; k < N; k++) ej += dataset[k].y * alphas[k] * kernelFn(dataset[k].x, dataset[candidate].x);
          const diff = Math.abs(ei - ej);
          if (diff > maxDelta) {
            maxDelta = diff;
            j = candidate;
          }
        }

        const yj = dataset[j].y;
        const aiOld = alphas[i];
        const ajOld = alphas[j];

        let L_b = 0;
        let H_b = C;
        if (yi !== yj) {
          L_b = Math.max(0, ajOld - aiOld);
          H_b = Math.min(C, C + ajOld - aiOld);
        } else {
          L_b = Math.max(0, aiOld + ajOld - C);
          H_b = Math.min(C, aiOld + ajOld);
        }
        if (Math.abs(L_b - H_b) < 1e-5) continue;

        const k11 = kernelFn(dataset[i].x, dataset[i].x);
        const k22 = kernelFn(dataset[j].x, dataset[j].x);
        const k12 = kernelFn(dataset[i].x, dataset[j].x);
        const eta = 2 * k12 - k11 - k22;

        if (eta >= 0) continue;

        let ej = b - dataset[j].y;
        for (let k = 0; k < N; k++) ej += dataset[k].y * alphas[k] * kernelFn(dataset[k].x, dataset[j].x);

        alphas[j] -= (yj * (ei - ej)) / eta;
        alphas[j] = clamp(alphas[j], L_b, H_b);

        if (Math.abs(alphas[j] - ajOld) < 1e-5) continue;

        alphas[i] += yi * yj * (ajOld - alphas[j]);

        const b1 = b - ei - yi * (alphas[i] - aiOld) * k11 - yj * (alphas[j] - ajOld) * k12;
        const b2 = b - ej - yi * (alphas[i] - aiOld) * k12 - yj * (alphas[j] - ajOld) * k22;
        if (alphas[i] > 0 && alphas[i] < C) b = b1;
        else if (alphas[j] > 0 && alphas[j] < C) b = b2;
        else b = (b1 + b2) / 2;

        changed++;
      }
    }
    if (changed === 0 && iter > 20) break;
  }

  const supportVectorIndices: number[] = [];
  const marginSupportIndices: number[] = [];
  let kktViolationsCount = 0;
  const tol = 0.05;

  for (let i = 0; i < N; i++) {
    const ai = alphas[i];
    const yi = dataset[i].y;
    let fi = b;
    for (let k = 0; k < N; k++) {
      if (alphas[k] > 1e-6) {
        fi += alphas[k] * dataset[k].y * kernelFn(dataset[k].x, dataset[i].x);
      }
    }
    const marginCondition = yi * fi;

    if (ai === 0) {
      if (marginCondition < 1.0 - tol) kktViolationsCount++;
    } else if (ai > 0 && ai < C) {
      if (Math.abs(marginCondition - 1.0) > tol) kktViolationsCount++;
    } else if (ai >= C - 1e-5) {
      if (marginCondition > 1.0 + tol) kktViolationsCount++;
    }

    if (ai > 1e-4) {
      supportVectorIndices.push(i);
      if (ai < C - 1e-4) {
        marginSupportIndices.push(i);
      }
    }
  }

  const gridRes = 21;
  const decisionGrid: { x: number; y: number; score: number }[] = [];
  for (let i = 0; i < gridRes; i++) {
    const xCoord = -2.5 + (i * 5) / (gridRes - 1);
    for (let j = 0; j < gridRes; j++) {
      const yCoord = -2.5 + (j * 5) / (gridRes - 1);
      let score = b;
      for (let k = 0; k < N; k++) {
        if (alphas[k] > 1e-4) {
          score += alphas[k] * dataset[k].y * kernelFn(dataset[k].x, [xCoord, yCoord]);
        }
      }
      decisionGrid.push({ x: xCoord, y: yCoord, score });
    }
  }

  let denomMargin = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      denomMargin += alphas[i] * alphas[j] * dataset[i].y * dataset[j].y * kernelFn(dataset[i].x, dataset[j].x);
    }
  }
  const marginWidth = denomMargin > 1e-6 ? 2 / Math.sqrt(denomMargin) : 1.0;

  return {
    alphas,
    bias: b,
    supportVectorIndices,
    marginSupportIndices,
    kktViolationsCount,
    decisionGrid,
    marginWidth,
    dataset
  };
}

export function computeRvmArd(params: KernelsSvmGpParams = {}): RvmArdResult {
  const N = 15;
  const rng = createSeededRng(555);
  const xTrain = Array.from({ length: N }, (_, i) => (i / (N - 1)) * 2 - 1);
  const tTrain = xTrain.map((x) => Math.sin(Math.PI * x) + seededNormal(rng) * 0.1);

  const M = N;
  const ell = Math.max(0.2, params.ell ?? 0.8);
  const basisCenters = xTrain;

  const phiMatrix: Matrix = xTrain.map((xi) => {
    const row = [1];
    for (let j = 0; j < N; j++) {
      const c = basisCenters[j];
      row.push(Math.exp(-((xi - c) ** 2) / (2 * ell * ell)));
    }
    return row;
  });

  const dim = M + 1;
  let alphas = Array(dim).fill(1.0);
  let beta = 100.0;
  const initialAlphas = [...alphas];
  const lmlTrajectory: number[] = [];

  for (let iter = 0; iter < 40; iter++) {
    const PhiT = matrixTranspose(phiMatrix);
    const PhiTPhi = matrixMul(PhiT, phiMatrix);
    const A: Matrix = Array.from({ length: dim }, () => Array(dim).fill(0));
    for (let i = 0; i < dim; i++) {
      A[i][i] = Math.min(1e6, alphas[i]);
      for (let j = 0; j < dim; j++) {
        A[i][j] += beta * PhiTPhi[i][j];
      }
    }

    const { inv: Sn, logDet, success } = matrixInverseCholesky(A);
    if (!success) break;

    const PhiTt = matrixMul(PhiT, tTrain.map((v) => [v])).map((row) => row[0]);
    const { L } = choleskyDecomposition(A);
    const mN = solveCholesky(L, PhiTt.map((v) => beta * v));

    const newAlphas = [...alphas];
    for (let i = 0; i < dim; i++) {
      const gamma_i = 1 - Math.min(1e6, alphas[i]) * Sn[i][i];
      if (mN[i] * mN[i] > 1e-12) {
        newAlphas[i] = Math.max(1e-4, gamma_i / (mN[i] * mN[i]));
      } else {
        newAlphas[i] = 1e6;
      }
      if (newAlphas[i] > 1e4) newAlphas[i] = 1e6;
    }
    alphas = newAlphas;

    let sumRes = 0;
    for (let i = 0; i < N; i++) {
      let pr = 0;
      for (let j = 0; j < dim; j++) pr += phiMatrix[i][j] * mN[j];
      sumRes += (tTrain[i] - pr) ** 2;
    }

    let sumAlphaWSq = 0;
    let sumLogAlpha = 0;
    for (let i = 0; i < dim; i++) {
      sumAlphaWSq += Math.min(1e6, alphas[i]) * mN[i] * mN[i];
      sumLogAlpha += Math.log(Math.max(1e-12, Math.min(1e6, alphas[i])));
    }

    // Bishop Eq. 7.85 Evidence / LML formula
    const lml = 0.5 * (sumLogAlpha + N * Math.log(beta) - beta * sumRes - sumAlphaWSq - logDet - N * Math.log(2 * Math.PI));
    lmlTrajectory.push(lml);
  }

  const activeMask = alphas.map((a) => a <= 1e4);
  const activeCount = activeMask.filter(Boolean).length;
  const prunedFraction = (dim - activeCount) / dim;

  const gridCount = 41;
  const grid: number[] = Array.from({ length: gridCount }, (_, i) => -1 + (i * 2) / (gridCount - 1));
  const PhiGrid: Matrix = grid.map((xi) => {
    const row = [1];
    for (let j = 0; j < N; j++) {
      const c = basisCenters[j];
      row.push(Math.exp(-((xi - c) ** 2) / (2 * ell * ell)));
    }
    return row;
  });

  const PhiT = matrixTranspose(phiMatrix);
  const PhiTPhi = matrixMul(PhiT, phiMatrix);
  const AFinal: Matrix = Array.from({ length: dim }, () => Array(dim).fill(0));
  for (let i = 0; i < dim; i++) {
    AFinal[i][i] = Math.min(1e6, alphas[i]);
    for (let j = 0; j < dim; j++) AFinal[i][j] += beta * PhiTPhi[i][j];
  }
  const { inv: SnFinal } = matrixInverseCholesky(AFinal);
  const PhiTt = matrixMul(PhiT, tTrain.map((v) => [v])).map((row) => row[0]);
  const { L: lFinal } = choleskyDecomposition(AFinal);
  const mNFinal = solveCholesky(lFinal, PhiTt.map((v) => beta * v));

  const predictiveMean: number[] = [];
  const predictiveStd: number[] = [];

  for (let i = 0; i < gridCount; i++) {
    const phiX = PhiGrid[i];
    let mu = 0;
    for (let j = 0; j < dim; j++) mu += phiX[j] * mNFinal[j];

    let quad = 0;
    for (let r = 0; r < dim; r++) {
      for (let c = 0; c < dim; c++) {
        quad += phiX[r] * SnFinal[r][c] * phiX[c];
      }
    }
    const varPred = 1 / beta + quad;
    predictiveMean.push(mu);
    predictiveStd.push(Math.sqrt(Math.max(1e-6, varPred)));
  }

  return {
    initialAlphas,
    finalAlphas: alphas,
    activeMask,
    prunedFraction,
    predictiveMean,
    predictiveStd,
    lmlTrajectory,
    grid,
    xTrain,
    tTrain,
    basisCenters
  };
}

export function computeGpRegression(params: KernelsSvmGpParams = {}): GpRegressionResult {
  const ell = Math.max(0.1, params.ell ?? 1.0);
  const signalVar = Math.max(0.01, params.signalVar ?? 1.0);
  const sigmaN = Math.max(1e-3, params.sigmaN ?? 0.1);
  const noiseVar = Math.max(1e-4, sigmaN * sigmaN);
  const kType = params.kernelType ?? "rbf";

  const trainPoints = params.trainPoints ?? [
    { x: -2.0, y: 0.9 },
    { x: -1.2, y: 0.1 },
    { x: -0.5, y: -0.4 },
    { x: 0.2, y: 0.2 },
    { x: 1.0, y: 0.8 },
    { x: 1.8, y: -0.5 }
  ];
  const N = trainPoints.length;
  const xTrain = trainPoints.map((p) => p.x);
  const yTrain = trainPoints.map((p) => p.y);

  const kernelFn = (x1: number, x2: number) => {
    const d = Math.abs(x1 - x2);
    if (kType === "matern52") {
      const sqrt5d = Math.sqrt(5) * d / ell;
      return signalVar * (1 + sqrt5d + (5 * d * d) / (3 * ell * ell)) * Math.exp(-sqrt5d);
    } else if (kType === "periodic") {
      const pPeriod = 2.0;
      const sinTerm = Math.sin((Math.PI * d) / pPeriod);
      return signalVar * Math.exp((-2 * sinTerm * sinTerm) / (ell * ell));
    } else {
      // rbf
      return signalVar * Math.exp(-(d * d) / (2 * ell * ell));
    }
  };

  const K: Matrix = Array.from({ length: N }, () => Array(N).fill(0));
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      K[i][j] = kernelFn(xTrain[i], xTrain[j]);
      if (i === j) K[i][j] += noiseVar;
    }
  }

  const { L, success } = choleskyDecomposition(K);
  if (!success) {
    return {
      grid: [],
      posteriorMean: [],
      posteriorStd: [],
      logMarginalLikelihood: -Infinity,
      samples: [],
      xTrain,
      yTrain
    };
  }

  let logDetK = 0;
  for (let i = 0; i < N; i++) logDetK += 2 * Math.log(Math.max(1e-15, L[i][i]));

  const alphaV = solveCholesky(L, yTrain);
  let yKy = 0;
  for (let i = 0; i < N; i++) yKy += yTrain[i] * alphaV[i];
  const logMarginalLikelihood = -0.5 * yKy - 0.5 * logDetK - (N / 2) * Math.log(2 * Math.PI);

  const gridCount = 61;
  const grid: number[] = Array.from({ length: gridCount }, (_, i) => -3 + (i * 6) / (gridCount - 1));

  const posteriorMean: number[] = [];
  const posteriorStd: number[] = [];

  const kStarMat: Matrix = grid.map((xg) => xTrain.map((xt) => kernelFn(xg, xt)));

  // Compute full posterior covariance matrix K_** - V^T V where L V = K_{X*}
  const K_star_star: Matrix = grid.map((xi) => grid.map((xj) => kernelFn(xi, xj)));
  const V_mat: Matrix = grid.map((xg) =>
    solveLowerTriangular(
      L,
      xTrain.map((xt) => kernelFn(xg, xt))
    )
  );

  const CovPost: Matrix = Array.from({ length: gridCount }, () => Array(gridCount).fill(0));
  for (let i = 0; i < gridCount; i++) {
    for (let j = i; j < gridCount; j++) {
      let vdot = 0;
      for (let k = 0; k < N; k++) {
        vdot += V_mat[i][k] * V_mat[j][k];
      }
      const val = K_star_star[i][j] - vdot + (i === j ? 1e-5 * signalVar : 0);
      CovPost[i][j] = val;
      CovPost[j][i] = val;
    }
  }

  const { L: L_post } = choleskyDecomposition(CovPost);

  for (let i = 0; i < gridCount; i++) {
    const kS = kStarMat[i];
    let mu = 0;
    for (let j = 0; j < N; j++) mu += kS[j] * alphaV[j];
    posteriorMean.push(mu);

    const varPost = Math.max(1e-6, CovPost[i][i]);
    posteriorStd.push(Math.sqrt(varPost));
  }

  // Draw 3 smooth correlated function samples via mu_* + L_post * z
  const samples: number[][] = [];
  const rngSample = createSeededRng(777);
  for (let s = 0; s < 3; s++) {
    const z = Array.from({ length: gridCount }, () => seededNormal(rngSample));
    const sampleVec = Array(gridCount).fill(0);
    for (let i = 0; i < gridCount; i++) {
      let sumLz = 0;
      for (let j = 0; j <= i; j++) {
        sumLz += L_post[i][j] * z[j];
      }
      sampleVec[i] = posteriorMean[i] + sumLz;
    }
    samples.push(sampleVec);
  }

  return {
    grid,
    posteriorMean,
    posteriorStd,
    logMarginalLikelihood,
    samples,
    xTrain,
    yTrain
  };
}

// ============================================================================
// 5. Kernel M.10 (`SparseGpAndClassificationSim`)
// ============================================================================

export interface SparseGpAndClassificationParams {
  numInducingM?: number;
  inducingSpread?: number;
  lengthScale?: number;
  gpNoise?: number;
  gpcScale?: number;
}

export interface SparseGpResult {
  numInducingM: number;
  inducingSpread: number;
  lengthScale: number;
  gpNoise: number;
  grid: number[];
  xTrain: number[];
  yTrain: number[];
  xInducing: number[];
  exactMean: number[];
  exactStd: number[];
  sparseMean: number[];
  sparseStd: number[];
  rmseVsExact: number;
  costExact: number;
  costSparse: number;
}

export interface LaplaceGpcResult {
  gpcScale: number;
  lengthScale: number;
  grid: number[];
  xTrain: number[];
  yTrain: number[];
  fHat: number[];
  hessianDiagW: number[];
  posteriorCov: Matrix;
  logMarginalLikelihood: number;
  predMean: number[];
  predVar: number[];
  predProb: number[];
  trainPredProb: number[];
}

export interface SparseGpAndClassificationResult {
  sparseGp: SparseGpResult;
  gpc: LaplaceGpcResult;
}

function rbfKernelVal(x1: number, x2: number, ell: number, signalVar = 1.0): number {
  const d = x1 - x2;
  return signalVar * Math.exp(-(d * d) / (2 * ell * ell));
}

function dotVec(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function matVecMul(A: Matrix, v: number[]): number[] {
  return A.map((row) => dotVec(row, v));
}

function choleskyWithJitter(A: Matrix): { L: Matrix; jitterUsed: number } {
  const n = A.length;
  for (const jitter of [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]) {
    const reg: Matrix = A.map((row, i) =>
      row.map((val, j) => (i === j ? val + jitter : val))
    );
    const { L, success } = choleskyDecomposition(reg);
    if (success) {
      return { L, jitterUsed: jitter };
    }
  }
  const fallback = matrixIdentity(n);
  return { L: fallback, jitterUsed: 1.0 };
}

export function computeSparseGpAndClassification(
  params: SparseGpAndClassificationParams = {}
): SparseGpAndClassificationResult {
  const numInducingM = clamp(Math.round(params.numInducingM ?? 6), 2, 14);
  const inducingSpread = clamp(params.inducingSpread ?? 2.8, 0.5, 3.0);
  const lengthScale = clamp(params.lengthScale ?? 0.85, 0.15, 3.0);
  const gpNoise = clamp(params.gpNoise ?? 0.15, 0.02, 1.0);
  const gpcScale = clamp(params.gpcScale ?? 2.5, 0.3, 6.0);

  const gridCount = 61;
  const grid: number[] = Array.from({ length: gridCount }, (_, i) => -3 + (i * 6) / (gridCount - 1));

  // --------------------------------------------------------------------------
  // Part A: Nystrom / FITC Sparse Inducing-Point GP (16 noisy points)
  // --------------------------------------------------------------------------
  const N = 16;
  const rngGp = createSeededRng(1010);
  const xTrain: number[] = Array.from({ length: N }, (_, i) => -2.85 + (i * 5.7) / (N - 1));
  const yTrain: number[] = xTrain.map((x) => Math.sin(1.8 * x) + seededNormal(rngGp) * 0.12);

  const noiseVar = gpNoise * gpNoise;
  const Kff: Matrix = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (_, j) => rbfKernelVal(xTrain[i], xTrain[j], lengthScale) + (i === j ? noiseVar : 0))
  );
  const { L: Lff } = choleskyWithJitter(Kff);
  const alphaExact = solveCholesky(Lff, yTrain);

  const exactMean: number[] = [];
  const exactStd: number[] = [];
  for (let g = 0; g < gridCount; g++) {
    const xg = grid[g];
    const kStar = xTrain.map((xt) => rbfKernelVal(xg, xt, lengthScale));
    exactMean.push(dotVec(kStar, alphaExact));
    const v = solveLowerTriangular(Lff, kStar);
    const varEx = Math.max(1e-8, rbfKernelVal(xg, xg, lengthScale) - dotVec(v, v));
    exactStd.push(Math.sqrt(varEx));
  }

  const M = numInducingM;
  const xInducing: number[] = Array.from(
    { length: M },
    (_, m) => -inducingSpread + (m * 2 * inducingSpread) / (M - 1)
  );

  const Kmm: Matrix = Array.from({ length: M }, (_, i) =>
    Array.from({ length: M }, (_, j) => rbfKernelVal(xInducing[i], xInducing[j], lengthScale))
  );
  const { L: Lm } = choleskyWithJitter(Kmm);

  const Knm: Matrix = Array.from({ length: N }, (_, i) =>
    Array.from({ length: M }, (_, m) => rbfKernelVal(xTrain[i], xInducing[m], lengthScale))
  );

  // Nystrom Q_nn diagonal and FITC heteroscedastic diagonal residual Lambda
  const lambdaDiag: number[] = Array(N).fill(0);
  for (let i = 0; i < N; i++) {
    const vm = solveLowerTriangular(Lm, Knm[i]);
    const qii = dotVec(vm, vm);
    const residual = Math.max(1e-6, rbfKernelVal(xTrain[i], xTrain[i], lengthScale) - qii);
    lambdaDiag[i] = residual + noiseVar;
  }

  // B = K_mm + K_mn * Lambda^{-1} * K_nm (M x M)
  const B: Matrix = Array.from({ length: M }, (_, a) =>
    Array.from({ length: M }, (_, b) => {
      let sum = Kmm[a][b];
      for (let i = 0; i < N; i++) {
        sum += (Knm[i][a] * Knm[i][b]) / lambdaDiag[i];
      }
      return sum;
    })
  );
  const { L: LB } = choleskyWithJitter(B);

  const rhsSparse: number[] = Array(M).fill(0);
  for (let m = 0; m < M; m++) {
    let s = 0;
    for (let i = 0; i < N; i++) {
      s += (Knm[i][m] * yTrain[i]) / lambdaDiag[i];
    }
    rhsSparse[m] = s;
  }
  const betaSparse = solveCholesky(LB, rhsSparse);

  const sparseMean: number[] = [];
  const sparseStd: number[] = [];
  let sqDiffSum = 0;
  for (let g = 0; g < gridCount; g++) {
    const xg = grid[g];
    const kStarM = xInducing.map((xm) => rbfKernelVal(xg, xm, lengthScale));
    const muSp = dotVec(kStarM, betaSparse);
    sparseMean.push(muSp);

    const vm = solveLowerTriangular(Lm, kStarM);
    const vb = solveLowerTriangular(LB, kStarM);
    const priorCond = Math.max(0, rbfKernelVal(xg, xg, lengthScale) - dotVec(vm, vm));
    const varSp = Math.max(1e-8, priorCond + dotVec(vb, vb));
    sparseStd.push(Math.sqrt(varSp));

    const diff = muSp - exactMean[g];
    sqDiffSum += diff * diff;
  }

  const rmseVsExact = Math.sqrt(sqDiffSum / gridCount);
  const costExact = N * N * N;
  const costSparse = N * M * M;

  // --------------------------------------------------------------------------
  // Part B: Laplace Binary GP Classification (12 labeled 1D points, y in {-1, +1})
  // --------------------------------------------------------------------------
  const xGpc: number[] = [-2.6, -2.1, -1.6, -1.1, -0.6, -0.1, 0.4, 0.9, 1.4, 1.9, 2.3, 2.7];
  const yGpc: number[] = [-1, -1, -1, -1, 1, 1, 1, 1, 1, -1, -1, -1];
  const nGpc = xGpc.length;
  const gpcSignalVar = gpcScale * gpcScale;

  const Kgpc: Matrix = Array.from({ length: nGpc }, (_, i) =>
    Array.from({ length: nGpc }, (_, j) =>
      rbfKernelVal(xGpc[i], xGpc[j], lengthScale, gpcSignalVar) + (i === j ? 1e-5 : 0)
    )
  );
  const { L: LK } = choleskyWithJitter(Kgpc);

  const sigmoid = (z: number) => 1 / (1 + Math.exp(-clamp(z, -35, 35)));
  const logSigmoid = (z: number) => (z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z)));

  const evalObjective = (fVec: number[]): number => {
    let logLik = 0;
    for (let i = 0; i < nGpc; i++) {
      logLik += logSigmoid(yGpc[i] * fVec[i]);
    }
    const kInvF = solveCholesky(LK, fVec);
    return logLik - 0.5 * dotVec(fVec, kInvF);
  };

  let fHat = Array(nGpc).fill(0);
  let psiCurr = evalObjective(fHat);

  for (let iter = 0; iter < 30; iter++) {
    const pVec = fHat.map((fv) => sigmoid(fv));
    const wVec = pVec.map((pv) => Math.max(1e-8, pv * (1 - pv)));
    const wSqrt = wVec.map((wv) => Math.sqrt(wv));
    const gradLik = pVec.map((pv, i) => 0.5 * (yGpc[i] + 1) - pv);

    const Bmat: Matrix = Array.from({ length: nGpc }, (_, i) =>
      Array.from({ length: nGpc }, (_, j) => (i === j ? 1 : 0) + wSqrt[i] * Kgpc[i][j] * wSqrt[j])
    );
    const { L: LB_gpc } = choleskyWithJitter(Bmat);

    const bVec = fHat.map((fv, i) => wVec[i] * fv + gradLik[i]);
    const Kb = matVecMul(Kgpc, bVec);
    const wSqrtKb = Kb.map((val, i) => wSqrt[i] * val);
    const BinvWkb = solveCholesky(LB_gpc, wSqrtKb);
    const aVec = bVec.map((bv, i) => bv - wSqrt[i] * BinvWkb[i]);
    const fTarget = matVecMul(Kgpc, aVec);

    let stepSize = 1.0;
    let accepted = false;
    let nextF = fHat;
    for (let ls = 0; ls < 6; ls++) {
      const cand = fHat.map((fv, i) => fv + stepSize * (fTarget[i] - fv));
      const psiCand = evalObjective(cand);
      if (psiCand >= psiCurr - 1e-12) {
        nextF = cand;
        psiCurr = psiCand;
        accepted = true;
        break;
      }
      stepSize *= 0.5;
    }
    if (!accepted) break;

    let maxDiff = 0;
    for (let i = 0; i < nGpc; i++) {
      const d = Math.abs(nextF[i] - fHat[i]);
      if (d > maxDiff) maxDiff = d;
    }
    fHat = nextF;
    if (maxDiff < 1e-9) break;
  }

  const pMode = fHat.map((fv) => sigmoid(fv));
  const hessianDiagW = pMode.map((pv) => pv * (1 - pv));
  const wSqrtMode = hessianDiagW.map((wv) => Math.sqrt(Math.max(1e-8, wv)));
  const gradMode = pMode.map((pv, i) => 0.5 * (yGpc[i] + 1) - pv);

  const BFinal: Matrix = Array.from({ length: nGpc }, (_, i) =>
    Array.from({ length: nGpc }, (_, j) => (i === j ? 1 : 0) + wSqrtMode[i] * Kgpc[i][j] * wSqrtMode[j])
  );
  const { L: LB_final } = choleskyWithJitter(BFinal);

  let logDetB = 0;
  for (let i = 0; i < nGpc; i++) logDetB += 2 * Math.log(Math.max(1e-15, LB_final[i][i]));
  const aMode = solveCholesky(LK, fHat);
  let logLikMode = 0;
  for (let i = 0; i < nGpc; i++) logLikMode += logSigmoid(yGpc[i] * fHat[i]);
  const logMarginalLikelihood = -0.5 * dotVec(fHat, aMode) + logLikMode - 0.5 * logDetB;

  // Laplace posterior covariance: (K^{-1} + W)^{-1} = K - K W^{1/2} B^{-1} W^{1/2} K
  const posteriorCov: Matrix = Array.from({ length: nGpc }, () => Array(nGpc).fill(0));
  const Vpost: Matrix = Array.from({ length: nGpc }, (_, col) => {
    const rhsCol = Array.from({ length: nGpc }, (_, row) => wSqrtMode[row] * Kgpc[row][col]);
    return solveLowerTriangular(LB_final, rhsCol);
  });
  for (let i = 0; i < nGpc; i++) {
    for (let j = i; j < nGpc; j++) {
      const val = Kgpc[i][j] - dotVec(Vpost[i], Vpost[j]);
      posteriorCov[i][j] = val;
      posteriorCov[j][i] = val;
    }
  }

  const predictAt = (xq: number): { mu: number; varS: number; prob: number } => {
    const kStar = xGpc.map((xt) => rbfKernelVal(xq, xt, lengthScale, gpcSignalVar));
    const mu = dotVec(kStar, gradMode);
    const wK = kStar.map((kv, i) => wSqrtMode[i] * kv);
    const v = solveLowerTriangular(LB_final, wK);
    const varS = Math.max(1e-8, rbfKernelVal(xq, xq, lengthScale, gpcSignalVar) - dotVec(v, v));
    const prob = sigmoid(mu / Math.sqrt(1 + (Math.PI / 8) * varS));
    return { mu, varS, prob };
  };

  const predMean: number[] = [];
  const predVar: number[] = [];
  const predProb: number[] = [];
  for (let g = 0; g < gridCount; g++) {
    const p = predictAt(grid[g]);
    predMean.push(p.mu);
    predVar.push(p.varS);
    predProb.push(p.prob);
  }
  const trainPredProb = xGpc.map((xt) => predictAt(xt).prob);

  return {
    sparseGp: {
      numInducingM,
      inducingSpread,
      lengthScale,
      gpNoise,
      grid,
      xTrain,
      yTrain,
      xInducing,
      exactMean,
      exactStd,
      sparseMean,
      sparseStd,
      rmseVsExact,
      costExact,
      costSparse
    },
    gpc: {
      gpcScale,
      lengthScale,
      grid,
      xTrain: xGpc,
      yTrain: yGpc,
      fHat,
      hessianDiagW,
      posteriorCov,
      logMarginalLikelihood,
      predMean,
      predVar,
      predProb,
      trainPredProb
    }
  };
}
