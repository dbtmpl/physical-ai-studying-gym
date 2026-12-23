/**
 * Machine Learning & Probabilistic Reasoning Theory Simulation Kernels (Labs M.5..M.8)
 *
 * All solvers are deterministic (seeded Mulberry32 PRNG where needed) and
 * use exact linear algebra and probability methods.
 */

import {
  createSeededRng,
  seededNormal,
  mat2Inverse,
  matrixIdentity,
  matrixMul,
  matrixTranspose,
  choleskyDecomposition,
  solveCholesky,
  matrixInverseCholesky,
  symmetricJacobiEigenvalues,
  Vec2,
  Mat2,
  Matrix
} from "./mlTheoryCore";

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// M.5: GraphicalModelsSim (Bishop Ch. 8)
// ============================================================================

export interface DSeparationResult {
  motif: "chain" | "fork" | "collider";
  observeMid: boolean;
  pRoot: number;
  strength: number;
  joint: number[];
  miUncond: number;
  miCondMid: number;
  activeMi: number;
  pA: number;
  pB: number;
  pC: number;
  pA_given_B1: number;
  pA_given_C1: number;
  pA_given_C1_B1?: number;
}

export function computeDSeparation(params?: {
  motif?: "chain" | "fork" | "collider";
  observeMid?: boolean;
  pRoot?: number;
  strength?: number;
}): DSeparationResult {
  const motif = params?.motif ?? "chain";
  const observeMid = params?.observeMid ?? false;
  const pRoot = params?.pRoot ?? 0.5;
  const strength = params?.strength ?? 0.85;

  const joint = new Array(8).fill(0);

  for (let a = 0; a <= 1; a++) {
    for (let b = 0; b <= 1; b++) {
      for (let c = 0; c <= 1; c++) {
        let p = 0;
        if (motif === "chain") {
          const pA = a === 1 ? pRoot : 1 - pRoot;
          const pB_given_A = (b === 1) === (a === 1) ? strength : 1 - strength;
          const pC_given_B = (c === 1) === (b === 1) ? strength : 1 - strength;
          p = pA * pB_given_A * pC_given_B;
        } else if (motif === "fork") {
          const pB = b === 1 ? pRoot : 1 - pRoot;
          const pA_given_B = (a === 1) === (b === 1) ? strength : 1 - strength;
          const pC_given_B = (c === 1) === (b === 1) ? strength : 1 - strength;
          p = pB * pA_given_B * pC_given_B;
        } else {
          const pA = a === 1 ? pRoot : 1 - pRoot;
          const pB = b === 1 ? pRoot : 1 - pRoot;
          let pC_given_AB = 0.05;
          if (a === 1 && b === 1) pC_given_AB = strength;
          else if (a === 1 || b === 1) pC_given_AB = 0.05 + 0.8 * strength;
          pC_given_AB = clamp(pC_given_AB, 0.01, 0.99);
          const pC = c === 1 ? pC_given_AB : 1 - pC_given_AB;
          p = pA * pB * pC;
        }
        const idx = (a << 2) | (b << 1) | c;
        joint[idx] = p;
      }
    }
  }

  const sumJ = joint.reduce((s, v) => s + v, 0);
  for (let i = 0; i < 8; i++) joint[i] /= sumJ;

  let pA = 0, pB = 0, pC = 0;
  const pA_arr = [0, 0];
  const pB_arr = [0, 0];
  const pC_arr = [0, 0];

  for (let a = 0; a <= 1; a++) {
    for (let b = 0; b <= 1; b++) {
      for (let c = 0; c <= 1; c++) {
        const p = joint[(a << 2) | (b << 1) | c];
        if (a === 1) pA += p;
        if (b === 1) pB += p;
        if (c === 1) pC += p;
        pA_arr[a] += p;
        pB_arr[b] += p;
        pC_arr[c] += p;
      }
    }
  }

  let miUncond = 0;
  let miCondMid = 0;

  const getJoint2 = (e1Node: number, e2Node: number) => {
    const j2 = Array.from({ length: 2 }, () => [0, 0]);
    for (let a = 0; a <= 1; a++) {
      for (let b = 0; b <= 1; b++) {
        for (let c = 0; c <= 1; c++) {
          const p = joint[(a << 2) | (b << 1) | c];
          const val1 = e1Node === 0 ? a : e1Node === 1 ? b : c;
          const val2 = e2Node === 0 ? a : e2Node === 1 ? b : c;
          j2[val1][val2] += p;
        }
      }
    }
    return j2;
  };

  if (motif === "chain" || motif === "fork") {
    const jAC = getJoint2(0, 2);
    for (let a = 0; a <= 1; a++) {
      for (let c = 0; c <= 1; c++) {
        const p_ac = jAC[a][c];
        const p_a = pA_arr[a];
        const p_c = pC_arr[c];
        if (p_ac > 1e-12 && p_a > 1e-12 && p_c > 1e-12) {
          miUncond += p_ac * Math.log(p_ac / (p_a * p_c));
        }
      }
    }

    for (let b = 0; b <= 1; b++) {
      const pb = pB_arr[b];
      if (pb < 1e-12) continue;
      const jAC_given_b = Array.from({ length: 2 }, () => [0, 0]);
      const pA_given_b = [0, 0];
      const pC_given_b = [0, 0];
      for (let a = 0; a <= 1; a++) {
        for (let c = 0; c <= 1; c++) {
          const p = joint[(a << 2) | (b << 1) | c];
          const cond = p / pb;
          jAC_given_b[a][c] = cond;
          pA_given_b[a] += cond;
          pC_given_b[c] += cond;
        }
      }
      for (let a = 0; a <= 1; a++) {
        for (let c = 0; c <= 1; c++) {
          const pac_b = jAC_given_b[a][c];
          const pa_b = pA_given_b[a];
          const pc_b = pC_given_b[c];
          if (pac_b > 1e-12 && pa_b > 1e-12 && pc_b > 1e-12) {
            miCondMid += pb * pac_b * Math.log(pac_b / (pa_b * pc_b));
          }
        }
      }
    }
  } else {
    const jAB = getJoint2(0, 1);
    for (let a = 0; a <= 1; a++) {
      for (let b = 0; b <= 1; b++) {
        const p_ab = jAB[a][b];
        const p_a = pA_arr[a];
        const p_b = pB_arr[b];
        if (p_ab > 1e-12 && p_a > 1e-12 && p_b > 1e-12) {
          miUncond += p_ab * Math.log(p_ab / (p_a * p_b));
        }
      }
    }

    for (let c = 0; c <= 1; c++) {
      const pc = pC_arr[c];
      if (pc < 1e-12) continue;
      const jAB_given_c = Array.from({ length: 2 }, () => [0, 0]);
      const pA_given_c = [0, 0];
      const pB_given_c = [0, 0];
      for (let a = 0; a <= 1; a++) {
        for (let b = 0; b <= 1; b++) {
          const p = joint[(a << 2) | (b << 1) | c];
          const cond = p / pc;
          jAB_given_c[a][b] = cond;
          pA_given_c[a] += cond;
          pB_given_c[b] += cond;
        }
      }
      for (let a = 0; a <= 1; a++) {
        for (let b = 0; b <= 1; b++) {
          const pab_c = jAB_given_c[a][b];
          const pa_c = pA_given_c[a];
          const pb_c = pB_given_c[b];
          if (pab_c > 1e-12 && pa_c > 1e-12 && pb_c > 1e-12) {
            miCondMid += pc * pab_c * Math.log(pab_c / (pa_c * pb_c));
          }
        }
      }
    }
  }

  const activeMi = observeMid ? miCondMid : miUncond;

  let sumB1 = 0, sumA1B1 = 0;
  let sumC1 = 0, sumA1C1 = 0;
  let sumC1B1 = 0, sumA1C1B1 = 0;

  for (let a = 0; a <= 1; a++) {
    for (let b = 0; b <= 1; b++) {
      for (let c = 0; c <= 1; c++) {
        const p = joint[(a << 2) | (b << 1) | c];
        if (b === 1) {
          sumB1 += p;
          if (a === 1) sumA1B1 += p;
        }
        if (c === 1) {
          sumC1 += p;
          if (a === 1) sumA1C1 += p;
          if (b === 1) {
            sumC1B1 += p;
            if (a === 1) sumA1C1B1 += p;
          }
        }
      }
    }
  }

  const pA_given_B1_exact = sumB1 > 1e-12 ? sumA1B1 / sumB1 : 0.5;
  const pA_given_C1 = sumC1 > 1e-12 ? sumA1C1 / sumC1 : 0.5;
  const pA_given_C1_B1 = (motif === "collider" && sumC1B1 > 1e-12) ? sumA1C1B1 / sumC1B1 : undefined;

  return {
    motif,
    observeMid,
    pRoot,
    strength,
    joint,
    miUncond,
    miCondMid,
    activeMi,
    pA,
    pB,
    pC,
    pA_given_B1: pA_given_B1_exact,
    pA_given_C1,
    pA_given_C1_B1
  };
}

export interface TreeBeliefResult {
  unaryLogits: number[];
  couplingJ: number;
  clampNode3: -1 | 0 | 1;
  pPos: number[];
  logZ: number;
  mapStates: number[];
  mapLogScore: number;
  bruteForceBeliefs: number[];
  bruteForceMapStates: number[];
  maxBeliefError: number;
  messages: { from: number; to: number; msg: [number, number] }[];
}

export function computeTreeBeliefPropagation(params?: {
  unaryLogits?: number[];
  couplingJ?: number;
  clampNode3?: -1 | 0 | 1;
}): TreeBeliefResult {
  const unaryLogits = params?.unaryLogits ?? [0.2, -0.1, 0.4, 0.1, -0.2];
  const couplingJ = params?.couplingJ ?? 0.5;
  const clampNode3 = params?.clampNode3 ?? -1;

  const n = 5;
  const edges = [
    [0, 1],
    [0, 2],
    [1, 3],
    [1, 4]
  ];

  const adj: number[][] = Array.from({ length: n }, () => []);
  for (const [u, v] of edges) {
    adj[u].push(v);
    adj[v].push(u);
  }

  const bruteForceBeliefs = new Array(n).fill(0);
  let maxScore = -Infinity;
  let bruteForceMapStates = new Array(n).fill(1);
  let Z = 0;

  const statesCount = 1 << n;
  for (let mask = 0; mask < statesCount; mask++) {
    const s = new Array(n);
    for (let i = 0; i < n; i++) {
      s[i] = (mask & (1 << i)) ? 1 : -1;
    }

    if (clampNode3 !== -1) {
      const targetS3 = clampNode3 === 1 ? 1 : -1;
      if (s[3] !== targetS3) continue;
    }

    let score = 0;
    for (let i = 0; i < n; i++) {
      score += unaryLogits[i] * s[i];
    }
    for (const [u, v] of edges) {
      score += couplingJ * s[u] * s[v];
    }

    const weight = Math.exp(score);
    Z += weight;

    if (score > maxScore) {
      maxScore = score;
      bruteForceMapStates = [...s];
    }

    for (let i = 0; i < n; i++) {
      if (s[i] === 1) bruteForceBeliefs[i] += weight;
    }
  }

  for (let i = 0; i < n; i++) {
    bruteForceBeliefs[i] /= Z;
  }
  const logZ = Math.log(Z);

  const getPhi = (i: number, s: number) => {
    if (i === 3 && clampNode3 !== -1) {
      const target = clampNode3 === 1 ? 1 : -1;
      return s === target ? 1 : 0;
    }
    return Math.exp(unaryLogits[i] * s);
  };

  const getPsi = (s_i: number, s_j: number) => {
    return Math.exp(couplingJ * s_i * s_j);
  };

  const msgMap = new Map<string, [number, number]>();

  const computeMsg = (u: number, v: number): [number, number] => {
    const incomingFrom = adj[u].filter(w => w !== v);
    const m_plus = [ -1, 1 ].reduce((sum, su) => {
      let prodIncoming = 1;
      for (const w of incomingFrom) {
        const mWU = msgMap.get(`${w}->${u}`) || [1, 1];
        prodIncoming *= su === -1 ? mWU[0] : mWU[1];
      }
      const phiU = getPhi(u, su);
      const psiVal = getPsi(su, 1);
      return sum + phiU * psiVal * prodIncoming;
    }, 0);

    const m_minus = [ -1, 1 ].reduce((sum, su) => {
      let prodIncoming = 1;
      for (const w of incomingFrom) {
        const mWU = msgMap.get(`${w}->${u}`) || [1, 1];
        prodIncoming *= su === -1 ? mWU[0] : mWU[1];
      }
      const phiU = getPhi(u, su);
      const psiVal = getPsi(su, -1);
      return sum + phiU * psiVal * prodIncoming;
    }, 0);

    return [m_minus, m_plus];
  };

  msgMap.set("3->1", computeMsg(3, 1));
  msgMap.set("4->1", computeMsg(4, 1));
  msgMap.set("2->0", computeMsg(2, 0));
  msgMap.set("1->0", computeMsg(1, 0));
  msgMap.set("0->1", computeMsg(0, 1));
  msgMap.set("0->2", computeMsg(0, 2));
  msgMap.set("1->3", computeMsg(1, 3));
  msgMap.set("1->4", computeMsg(1, 4));

  const messages: { from: number; to: number; msg: [number, number] }[] = [];
  for (const [k, msg] of msgMap.entries()) {
    const parts = k.split("->");
    messages.push({ from: parseInt(parts[0]), to: parseInt(parts[1]), msg });
  }

  const pPos = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let bel_minus = getPhi(i, -1);
    let bel_plus = getPhi(i, 1);
    for (const w of adj[i]) {
      const mWI = msgMap.get(`${w}->${i}`) || [1, 1];
      bel_minus *= mWI[0];
      bel_plus *= mWI[1];
    }
    const sumBel = bel_minus + bel_plus;
    pPos[i] = sumBel > 1e-12 ? bel_plus / sumBel : 0.5;
  }

  const maxMsgMap = new Map<string, [number, number]>();
  const computeMaxMsg = (u: number, v: number): [number, number] => {
    const incomingFrom = adj[u].filter(w => w !== v);
    const getVal = (su: number, sv: number) => {
      let incomingSum = 0;
      for (const w of incomingFrom) {
        const mWU = maxMsgMap.get(`${w}->${u}`) || [0, 0];
        incomingSum += su === -1 ? mWU[0] : mWU[1];
      }
      const lnPhi = Math.log(Math.max(1e-15, getPhi(u, su)));
      const lnPsi = Math.log(Math.max(1e-15, getPsi(su, sv)));
      return lnPhi + lnPsi + incomingSum;
    };

    const valMinus = Math.max(getVal(-1, -1), getVal(1, -1));
    const valPlus = Math.max(getVal(-1, 1), getVal(1, 1));
    return [valMinus, valPlus];
  };

  maxMsgMap.set("3->1", computeMaxMsg(3, 1));
  maxMsgMap.set("4->1", computeMaxMsg(4, 1));
  maxMsgMap.set("2->0", computeMaxMsg(2, 0));
  maxMsgMap.set("1->0", computeMaxMsg(1, 0));
  maxMsgMap.set("0->1", computeMaxMsg(0, 1));
  maxMsgMap.set("0->2", computeMaxMsg(0, 2));
  maxMsgMap.set("1->3", computeMaxMsg(1, 3));
  maxMsgMap.set("1->4", computeMaxMsg(1, 4));

  const mapStates = new Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    let bestMinus = Math.log(Math.max(1e-15, getPhi(i, -1)));
    let bestPlus = Math.log(Math.max(1e-15, getPhi(i, 1)));
    for (const w of adj[i]) {
      const mWI = maxMsgMap.get(`${w}->${i}`) || [0, 0];
      bestMinus += mWI[0];
      bestPlus += mWI[1];
    }
    mapStates[i] = bestPlus >= bestMinus ? 1 : -1;
  }

  if (clampNode3 !== -1) {
    mapStates[3] = clampNode3 === 1 ? 1 : -1;
  }

  let mapLogScore = 0;
  for (let i = 0; i < n; i++) {
    mapLogScore += unaryLogits[i] * mapStates[i];
  }
  for (const [u, v] of edges) {
    mapLogScore += couplingJ * mapStates[u] * mapStates[v];
  }

  let maxBeliefError = 0;
  for (let i = 0; i < n; i++) {
    const err = Math.abs(pPos[i] - bruteForceBeliefs[i]);
    if (err > maxBeliefError) maxBeliefError = err;
  }

  return {
    unaryLogits,
    couplingJ,
    clampNode3,
    pPos,
    logZ,
    mapStates,
    mapLogScore,
    bruteForceBeliefs,
    bruteForceMapStates,
    maxBeliefError,
    messages
  };
}

// ============================================================================
// M.6: EmVariationalPpcaSim (Bishop Ch. 9, 10, 12)
// ============================================================================

export interface GmmEmResult {
  points: Vec2[];
  means: Vec2[];
  weights: number[];
  covs: Mat2[];
  ellipses: Vec2[][];
  responsibilities: number[][];
  logLikelihoodHistory: number[];
  elboHistory: number[];
}

export function computeGmmEm(params?: { steps?: number; sep?: number }): GmmEmResult {
  const steps = Math.max(0, Math.min(25, Math.round(params?.steps ?? 6)));
  const sep = params?.sep ?? 2.4;

  const N = 36;
  const K = 3;
  const points: Vec2[] = [];
  const rng = createSeededRng(42);
  for (let k = 0; k < K; k++) {
    const center: Vec2 = [ (k - 1) * sep, (k % 2) * 0.8 ];
    for (let i = 0; i < 12; i++) {
      points.push([
        center[0] + seededNormal(rng) * 0.35,
        center[1] + seededNormal(rng) * 0.35
      ]);
    }
  }

  const means: Vec2[] = [
    [0.5, 0.5],
    [-0.5, -0.5],
    [0.0, 1.0]
  ];
  const weights: number[] = [1 / K, 1 / K, 1 / K];
  const covs: Mat2[] = Array.from({ length: K }, () => [
    [1.0, 0.0],
    [0.0, 1.0]
  ]);

  const logLikelihoodHistory: number[] = [];
  const elboHistory: number[] = [];

  let responsibilities: number[][] = Array.from({ length: N }, () => [1 / 3, 1 / 3, 1 / 3]);

  const evalGaussian2D = (x: Vec2, mean: Vec2, cov: Mat2): number => {
    const diff: Vec2 = [x[0] - mean[0], x[1] - mean[1]];
    const { inv, det } = mat2Inverse(cov);
    const safeDet = Math.max(1e-12, det);
    const quad = diff[0] * (inv[0][0] * diff[0] + inv[0][1] * diff[1]) +
                 diff[1] * (inv[1][0] * diff[0] + inv[1][1] * diff[1]);
    const norm = 2 * Math.PI * Math.sqrt(safeDet);
    return Math.exp(-0.5 * quad) / norm;
  };

  for (let step = 0; step <= steps; step++) {
    let logLikelihood = 0;
    const resp: number[][] = Array.from({ length: N }, () => Array(K).fill(0));

    for (let n = 0; n < N; n++) {
      const compVals = new Array(K);
      let sumComps = 0;
      for (let k = 0; k < K; k++) {
        const val = weights[k] * evalGaussian2D(points[n], means[k], covs[k]);
        compVals[k] = Math.max(1e-15, val);
        sumComps += compVals[k];
      }
      logLikelihood += Math.log(sumComps);
      for (let k = 0; k < K; k++) {
        resp[n][k] = compVals[k] / sumComps;
      }
    }
    logLikelihoodHistory.push(logLikelihood);
    elboHistory.push(logLikelihood);
    responsibilities = resp;

    if (step === steps) break;

    const Nk = new Array(K).fill(0);
    for (let k = 0; k < K; k++) {
      let sumNk = 0;
      for (let n = 0; n < N; n++) sumNk += resp[n][k];
      Nk[k] = Math.max(1e-5, sumNk);
      weights[k] = Nk[k] / N;

      let meanSumX = 0, meanSumY = 0;
      for (let n = 0; n < N; n++) {
        meanSumX += resp[n][k] * points[n][0];
        meanSumY += resp[n][k] * points[n][1];
      }
      means[k] = [meanSumX / Nk[k], meanSumY / Nk[k]];

      let covXX = 0, covXY = 0, covYY = 0;
      for (let n = 0; n < N; n++) {
        const dx = points[n][0] - means[k][0];
        const dy = points[n][1] - means[k][1];
        covXX += resp[n][k] * dx * dx;
        covXY += resp[n][k] * dx * dy;
        covYY += resp[n][k] * dy * dy;
      }
      covs[k] = [
        [covXX / Nk[k] + 1e-3, covXY / Nk[k]],
        [covXY / Nk[k], covYY / Nk[k] + 1e-3]
      ];
    }
  }

  const ellipses: Vec2[][] = [];
  for (let k = 0; k < K; k++) {
    const contour: Vec2[] = [];
    const symMat: Matrix = [
      [covs[k][0][0], covs[k][0][1]],
      [covs[k][1][0], covs[k][1][1]]
    ];
    const eig = symmetricJacobiEigenvalues(symMat);
    const idxMax = eig.eigenvalues[0] >= eig.eigenvalues[1] ? 0 : 1;
    const idxMin = 1 - idxMax;
    const l1 = Math.sqrt(Math.max(1e-5, eig.eigenvalues[idxMax]));
    const l2 = Math.sqrt(Math.max(1e-5, eig.eigenvalues[idxMin]));
    const v1: Vec2 = [eig.eigenvectors[0][idxMax], eig.eigenvectors[1][idxMax]];

    const angle = Math.atan2(v1[1], v1[0]);
    for (let th = 0; th <= 2 * Math.PI + 0.1; th += Math.PI / 16) {
      const cx = Math.cos(th) * l1;
      const cy = Math.sin(th) * l2;
      const rx = cx * Math.cos(angle) - cy * Math.sin(angle);
      const ry = cx * Math.sin(angle) + cy * Math.cos(angle);
      contour.push([means[k][0] + rx, means[k][1] + ry]);
    }
    ellipses.push(contour);
  }

  return {
    points,
    means,
    weights,
    covs,
    ellipses,
    responsibilities,
    logLikelihoodHistory,
    elboHistory
  };
}

export interface ViVsEpResult {
  rho: number;
  targetEllipse: Vec2[];
  viEllipse: Vec2[];
  epEllipse: Vec2[];
  viVar: number;
  epVar: number;
  klViQP: number;
  klEpPQ: number;
  axisRanges: [number, number];
}

export function computeViVsEp2D(params?: { rho?: number }): ViVsEpResult {
  const rho = clamp(params?.rho ?? 0.8, -0.92, 0.92);

  const viVar = 1 - rho * rho;
  const klViQP = -0.5 * Math.log(Math.max(1e-12, viVar));

  const epVar = 1.0;
  const klEpPQ = -0.5 * Math.log(Math.max(1e-12, viVar));

  const makeEllipse = (mean: Vec2, rx: number, ry: number): Vec2[] => {
    const contour: Vec2[] = [];
    for (let th = 0; th <= 2 * Math.PI + 0.1; th += Math.PI / 16) {
      contour.push([
        mean[0] + rx * Math.cos(th),
        mean[1] + ry * Math.sin(th)
      ]);
    }
    return contour;
  };

  const targetEllipse: Vec2[] = [];
  for (let th = 0; th <= 2 * Math.PI + 0.1; th += Math.PI / 16) {
    const x = Math.cos(th);
    const y = rho * Math.cos(th) + Math.sqrt(Math.max(1e-5, 1 - rho * rho)) * Math.sin(th);
    targetEllipse.push([x, y]);
  }

  const viEllipse = makeEllipse([0, 0], Math.sqrt(viVar), Math.sqrt(viVar));
  const epEllipse = makeEllipse([0, 0], Math.sqrt(epVar), Math.sqrt(epVar));

  return {
    rho,
    targetEllipse,
    viEllipse,
    epEllipse,
    viVar,
    epVar,
    klViQP,
    klEpPQ,
    axisRanges: [-2.5, 2.5]
  };
}

export interface PpcaResult {
  points: Vec2[];
  mean: Vec2;
  eigenvalues: [number, number];
  principalDir: Vec2;
  wMl: Vec2;
  pcaRecon: Vec2[];
  ppcaRecon: Vec2[];
  shrinkageFactor: number;
}

export function computePpca(params?: { noiseSigma2?: number }): PpcaResult {
  const sigma2 = params?.noiseSigma2 ?? 0.4;
  const N = 28;
  const rng = createSeededRng(123);
  const points: Vec2[] = [];

  for (let i = 0; i < N; i++) {
    const z1 = seededNormal(rng) * 1.8;
    const z2 = seededNormal(rng) * 0.6;
    points.push([
      1.2 * z1 + 0.3 * z2,
      0.8 * z1 - 0.5 * z2
    ]);
  }

  let sumX = 0, sumY = 0;
  for (const p of points) {
    sumX += p[0];
    sumY += p[1];
  }
  const mean: Vec2 = [sumX / N, sumY / N];

  let sXX = 0, sXY = 0, sYY = 0;
  for (const p of points) {
    const dx = p[0] - mean[0];
    const dy = p[1] - mean[1];
    sXX += dx * dx;
    sXY += dx * dy;
    sYY += dy * dy;
  }
  const S: Matrix = [
    [sXX / N, sXY / N],
    [sXY / N, sYY / N]
  ];

  const eig = symmetricJacobiEigenvalues(S);
  const idxMax = eig.eigenvalues[0] >= eig.eigenvalues[1] ? 0 : 1;
  const idxMin = 1 - idxMax;
  const l1 = Math.max(1e-5, eig.eigenvalues[idxMax]);
  const l2 = Math.max(1e-5, eig.eigenvalues[idxMin]);
  const u1: Vec2 = [eig.eigenvectors[0][idxMax], eig.eigenvectors[1][idxMax]];

  const scaleW = Math.sqrt(Math.max(0, l1 - sigma2));
  const wMl: Vec2 = [u1[0] * scaleW, u1[1] * scaleW];

  const wDotW = wMl[0] * wMl[0] + wMl[1] * wMl[1];
  const M_scalar = wDotW + sigma2;

  const pcaRecon: Vec2[] = [];
  const ppcaRecon: Vec2[] = [];

  for (const p of points) {
    const dx = p[0] - mean[0];
    const dy = p[1] - mean[1];
    const proj = dx * u1[0] + dy * u1[1];
    pcaRecon.push([mean[0] + proj * u1[0], mean[1] + proj * u1[1]]);

    const wTx = wMl[0] * dx + wMl[1] * dy;
    const eZ = wTx / M_scalar;
    ppcaRecon.push([mean[0] + wMl[0] * eZ, mean[1] + wMl[1] * eZ]);
  }

  const shrinkageFactor = wDotW / Math.max(1e-12, wDotW + sigma2);

  return {
    points,
    mean,
    eigenvalues: [l1, l2],
    principalDir: u1,
    wMl,
    pcaRecon,
    ppcaRecon,
    shrinkageFactor
  };
}

// ============================================================================
// M.7: MdnBnnEnsemblesSim (Bishop Ch. 5.6, 14 + DL2 BNN Tut 1-2)
// ============================================================================

export interface MdnResult {
  points: { x: number; t: number }[];
  gridX: number[];
  gridT: number[];
  densityGrid: number[][];
  means: number[][];
  weights: number[][];
  nll: number;
}

export function computeMdnInverse(params?: { numComponents?: 1 | 3; noise?: number }): MdnResult {
  const K = params?.numComponents ?? 3;
  const noise = params?.noise ?? 0.05;
  const N = 45;
  const rng = createSeededRng(77);

  const points: { x: number; t: number }[] = [];
  for (let i = 0; i < N; i++) {
    const t = 0.05 + (i / (N - 1)) * 0.9;
    const x = t + 0.3 * Math.sin(2 * Math.PI * t) + seededNormal(rng) * noise;
    points.push({ x, t });
  }

  const gridX = Array.from({ length: 41 }, (_, i) => i / 40);
  const gridT = Array.from({ length: 41 }, (_, i) => i / 40);
  const densityGrid: number[][] = Array.from({ length: 41 }, () => Array(41).fill(0));

  const means: number[][] = [];
  const weights: number[][] = [];

  if (K === 1) {
    const Xmat: Matrix = points.map(pt => [1, pt.x, pt.x * pt.x]);
    const Ymat: Matrix = points.map(pt => [pt.t]);
    const Xt = matrixTranspose(Xmat);
    const XtX = matrixMul(Xt, Xmat);
    for (let i = 0; i < 3; i++) XtX[i][i] += 1e-4;
    const XtY = matrixMul(Xt, Ymat);
    const chol = choleskyDecomposition(XtX);
    const betaCol = solveCholesky(chol.L, XtY.map(row => row[0]));
    const beta0 = betaCol[0];
    const beta1 = betaCol[1];
    const beta2 = betaCol[2];

    let resSqSum = 0;
    for (const pt of points) {
      const pred = beta0 + beta1 * pt.x + beta2 * pt.x * pt.x;
      const diff = pt.t - pred;
      resSqSum += diff * diff;
    }
    const stdFit = Math.max(0.05, Math.sqrt(resSqSum / N));

    for (const gx of gridX) {
      const mu = beta0 + beta1 * gx + beta2 * gx * gx;
      means.push([clamp(mu, 0, 1)]);
      weights.push([1.0]);
    }

    for (let ix = 0; ix < gridX.length; ix++) {
      const mu = means[ix][0];
      for (let it = 0; it < gridT.length; it++) {
        const gt = gridT[it];
        const diff = gt - mu;
        const g = Math.exp(-0.5 * (diff * diff) / (stdFit * stdFit)) / (stdFit * Math.sqrt(2 * Math.PI));
        densityGrid[ix][it] = Math.max(1e-6, g);
      }
    }

    let totalNll = 0;
    for (const pt of points) {
      const mu = beta0 + beta1 * pt.x + beta2 * pt.x * pt.x;
      const diff = pt.t - mu;
      const g = Math.exp(-0.5 * (diff * diff) / (stdFit * stdFit)) / (stdFit * Math.sqrt(2 * Math.PI));
      totalNll -= Math.log(Math.max(1e-12, g));
    }
    const nll = totalNll / N;

    return { points, gridX, gridT, densityGrid, means, weights, nll };
  } else {
    let mu_a = [0.1, 0.4, 0.7];
    let mu_b = [0.4, 0.2, 0.1];
    let sigmas = [0.1, 0.1, 0.1];
    let pi_w = [1/3, 1/3, 1/3];

    for (let iter = 0; iter < 15; iter++) {
      const resp = points.map(pt => {
        const vals = [0, 1, 2].map(k => {
          const mu_k = mu_a[k] + mu_b[k] * pt.x;
          const diff = pt.t - mu_k;
          const g = Math.exp(-0.5 * (diff * diff) / (sigmas[k] * sigmas[k])) / (sigmas[k] * Math.sqrt(2 * Math.PI));
          return pi_w[k] * Math.max(1e-12, g);
        });
        const sumVals = vals.reduce((a, b) => a + b, 1e-15);
        return vals.map(v => v / sumVals);
      });

      for (let k = 0; k < 3; k++) {
        let sumResp = 0;
        let sumX = 0, sumXX = 0, sumXt = 0, sumT = 0;
        for (let i = 0; i < N; i++) {
          const r = resp[i][k];
          sumResp += r;
          sumX += r * points[i].x;
          sumXX += r * points[i].x * points[i].x;
          sumT += r * points[i].t;
          sumXt += r * points[i].x * points[i].t;
        }
        const nk = Math.max(1e-4, sumResp);
        pi_w[k] = nk / N;

        const det = nk * sumXX - sumX * sumX;
        if (Math.abs(det) > 1e-6) {
          mu_a[k] = (sumT * sumXX - sumXt * sumX) / det;
          mu_b[k] = (nk * sumXt - sumX * sumT) / det;
        }

        let varSum = 0;
        for (let i = 0; i < N; i++) {
          const r = resp[i][k];
          const mu_k = mu_a[k] + mu_b[k] * points[i].x;
          const diff = points[i].t - mu_k;
          varSum += r * diff * diff;
        }
        sigmas[k] = Math.max(0.01, Math.sqrt(varSum / nk));
      }
    }

    const sumPi = pi_w.reduce((a, b) => a + b, 0);
    const normPi = pi_w.map(w => w / sumPi);

    for (const gx of gridX) {
      const mList = [0, 1, 2].map(k => clamp(mu_a[k] + mu_b[k] * gx, 0, 1));
      means.push(mList);
      weights.push([...normPi]);
    }

    for (let ix = 0; ix < gridX.length; ix++) {
      const gx = gridX[ix];
      for (let it = 0; it < gridT.length; it++) {
        const gt = gridT[it];
        let pMix = 0;
        for (let k = 0; k < 3; k++) {
          const mu_k = mu_a[k] + mu_b[k] * gx;
          const diff = gt - mu_k;
          const g = Math.exp(-0.5 * (diff * diff) / (sigmas[k] * sigmas[k])) / (sigmas[k] * Math.sqrt(2 * Math.PI));
          pMix += normPi[k] * g;
        }
        densityGrid[ix][it] = Math.max(1e-6, pMix);
      }
    }

    let totalNll = 0;
    for (const pt of points) {
      let pMix = 0;
      for (let k = 0; k < 3; k++) {
        const mu_k = mu_a[k] + mu_b[k] * pt.x;
        const diff = pt.t - mu_k;
        const g = Math.exp(-0.5 * (diff * diff) / (sigmas[k] * sigmas[k])) / (sigmas[k] * Math.sqrt(2 * Math.PI));
        pMix += normPi[k] * g;
      }
      totalNll -= Math.log(Math.max(1e-12, pMix));
    }
    const nll = totalNll / N;

    return { points, gridX, gridT, densityGrid, means, weights, nll };
  }
}

export interface BnnEnsembleResult {
  ensembleSize: number;
  klWeight: number;
  trainX: number[];
  trainY: number[];
  gridX: number[];
  ensembleMean: number[];
  epistemicVar: number[];
  aleatoricVar: number[];
  totalVar: number[];
  bnnPredictiveVar: number[];
  gapEpistemicMean: number;
  inDataEpistemicMean: number;
  memberPreds: number[][];
}

export function computeBnnVsEnsembleOod(params?: {
  ensembleSize?: number;
  klWeight?: number;
}): BnnEnsembleResult {
  const ensembleSize = clamp(Math.round(params?.ensembleSize ?? 5), 1, 8);
  const klWeight = params?.klWeight ?? 0.1;

  const trainX = [-2.2, -1.9, -1.6, -1.3, -1.1, -0.95, 0.95, 1.1, 1.3, 1.6, 1.9, 2.2, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0].sort((a, b) => a - b);
  const trainY = trainX.map(x => 0.6 * Math.sin(1.7 * x) + 0.25 * x + (x * x * 0.02));

  const gridX = Array.from({ length: 61 }, (_, i) => -3 + i * (6 / 60));
  const memberPreds: number[][] = [];

  const numBasis = 11;
  const centers = Array.from({ length: numBasis }, (_, i) => -2.1 + i * (4.2 / (numBasis - 1)));
  const lengthScale = 0.42;

  const getPhi = (x: number): number[] => {
    const phi = [1.0];
    for (const c of centers) {
      const d = x - c;
      phi.push(Math.exp(-0.5 * (d * d) / (lengthScale * lengthScale)));
    }
    return phi;
  };

  const PhiMat = trainX.map(x => getPhi(x));
  const D = PhiMat[0].length;
  const priorScale = 0.9;
  const memberRidge = 0.03;

  for (let m = 0; m < ensembleSize; m++) {
    const rngSub = createSeededRng(100 + m * 37);
    const subIdx = Array.from({ length: trainX.length }, () =>
      Math.floor(rngSub() * trainX.length)
    );
    const subPhi = subIdx.map(idx => PhiMat[idx]);
    const subY = subIdx.map(idx => trainY[idx] + seededNormal(rngSub) * 0.02);
    const betaPrior = Array.from({ length: D }, (_, j) =>
      (j === 0 ? 0.15 : priorScale) * seededNormal(rngSub)
    );

    const XtX: Matrix = Array.from({ length: D }, () => Array(D).fill(0));
    const rhs: number[] = Array(D).fill(0);
    for (let r = 0; r < subPhi.length; r++) {
      const phi = subPhi[r];
      let priorPred = 0;
      for (let j = 0; j < D; j++) priorPred += phi[j] * betaPrior[j];
      const resid = subY[r] - priorPred;
      for (let i = 0; i < D; i++) {
        rhs[i] += phi[i] * resid;
        for (let j = 0; j < D; j++) {
          XtX[i][j] += phi[i] * phi[j];
        }
      }
    }
    for (let i = 0; i < D; i++) XtX[i][i] += memberRidge + m * 0.002;

    const chol = choleskyDecomposition(XtX);
    const deltaBeta = solveCholesky(chol.L, rhs);
    const betaCol = betaPrior.map((bp, j) => bp + deltaBeta[j]);

    const preds = gridX.map(x => {
      const phi = getPhi(x);
      let p = 0;
      for (let j = 0; j < D; j++) p += phi[j] * betaCol[j];
      return p;
    });
    memberPreds.push(preds);
  }

  const ensembleMean = new Array(gridX.length).fill(0);
  const epistemicVar = new Array(gridX.length).fill(0);
  const aleatoricVar = new Array(gridX.length).fill(0.05);
  const totalVar = new Array(gridX.length).fill(0);
  const bnnPredictiveVar = new Array(gridX.length).fill(0);

  const Xt = matrixTranspose(PhiMat);
  const XtX = matrixMul(Xt, PhiMat);
  for (let i = 0; i < D; i++) XtX[i][i] += klWeight;
  const cholBayes = choleskyDecomposition(XtX);
  const invRes = matrixInverseCholesky(cholBayes.L);
  const invCov = invRes.inv;

  for (let i = 0; i < gridX.length; i++) {
    let sumP = 0;
    for (let m = 0; m < ensembleSize; m++) sumP += memberPreds[m][i];
    const mean = sumP / ensembleSize;
    ensembleMean[i] = mean;

    let varM = 0;
    for (let m = 0; m < ensembleSize; m++) {
      const diff = memberPreds[m][i] - mean;
      varM += diff * diff;
    }
    const epistemic = varM / Math.max(1, ensembleSize - 1);
    epistemicVar[i] = epistemic;
    totalVar[i] = epistemic + aleatoricVar[i];

    const phi = getPhi(gridX[i]);
    let quad = 0;
    for (let r = 0; r < D; r++) {
      for (let c = 0; c < D; c++) {
        quad += phi[r] * invCov[r][c] * phi[c];
      }
    }
    bnnPredictiveVar[i] = aleatoricVar[i] * (1 + Math.max(0, quad));
  }

  let gapEpSum = 0, gapCount = 0;
  let inDataEpSum = 0, inDataCount = 0;

  for (let i = 0; i < gridX.length; i++) {
    const x = gridX[i];
    if (x >= -0.8 && x <= 0.8) {
      gapEpSum += epistemicVar[i];
      gapCount++;
    } else {
      inDataEpSum += epistemicVar[i];
      inDataCount++;
    }
  }

  const gapEpistemicMean = gapCount > 0 ? gapEpSum / gapCount : 1;
  const inDataEpistemicMean = inDataCount > 0 ? inDataEpSum / inDataCount : 0.05;

  return {
    ensembleSize,
    klWeight,
    trainX,
    trainY,
    gridX,
    ensembleMean,
    epistemicVar,
    aleatoricVar,
    totalVar,
    bnnPredictiveVar,
    gapEpistemicMean,
    inDataEpistemicMean,
    memberPreds
  };
}

// ============================================================================
// M.8: ContrastiveAdversarialSim (DL1 Tut 10 & Tut 17)
// ============================================================================

export interface InfoNceResult {
  tau: number;
  numNegatives: number;
  spread: number;
  sPos: number;
  sNeg: number[];
  infoNceLoss: number;
  alignment: number;
  uniformity: number;
  tauSweep: { tau: number; loss: number }[];
}

export function computeInfoNceRing(params?: {
  tau?: number;
  numNegatives?: number;
  spread?: number;
}): InfoNceResult {
  const tau = Math.max(0.005, params?.tau ?? 0.2);
  const numNegatives = clamp(Math.round(params?.numNegatives ?? 8), 2, 16);
  const spread = params?.spread ?? 0.15;

  const za: Vec2 = [1, 0];
  const zp: Vec2 = [Math.cos(spread), Math.sin(spread)];
  const sPos = za[0] * zp[0] + za[1] * zp[1];

  const sNeg: number[] = [];
  const negatives: Vec2[] = [];
  for (let j = 0; j < numNegatives; j++) {
    const angle = ((j + 1) * 2 * Math.PI) / numNegatives + 0.5;
    const zn: Vec2 = [Math.cos(angle), Math.sin(angle)];
    negatives.push(zn);
    sNeg.push(za[0] * zn[0] + za[1] * zn[1]);
  }

  const logits = [sPos / tau, ...sNeg.map(sn => sn / tau)];
  const maxLogit = Math.max(...logits);
  let sumExp = 0;
  for (const l of logits) sumExp += Math.exp(l - maxLogit);
  const infoNceLoss = -((sPos / tau - maxLogit) - Math.log(sumExp));

  const dZaZp = [za[0] - zp[0], za[1] - zp[1]];
  const alignment = dZaZp[0] * dZaZp[0] + dZaZp[1] * dZaZp[1];

  let sumExpDist = 0;
  let pairCount = 0;
  for (let i = 0; i < negatives.length; i++) {
    for (let j = i + 1; j < negatives.length; j++) {
      const dx = negatives[i][0] - negatives[j][0];
      const dy = negatives[i][1] - negatives[j][1];
      const distSq = dx * dx + dy * dy;
      sumExpDist += Math.exp(-2 * distSq);
      pairCount++;
    }
  }
  const uniformity = Math.log(Math.max(1e-12, sumExpDist / Math.max(1, pairCount)));

  const tauSweep: { tau: number; loss: number }[] = [];
  for (let tVal = 0.01; tVal <= 1.51; tVal += 0.05) {
    const lArr = [sPos / tVal, ...sNeg.map(sn => sn / tVal)];
    const mLog = Math.max(...lArr);
    let sExp = 0;
    for (const l of lArr) sExp += Math.exp(l - mLog);
    const lLoss = -((sPos / tVal - mLog) - Math.log(sExp));
    tauSweep.push({ tau: Number(tVal.toFixed(2)), loss: lLoss });
  }

  return {
    tau,
    numNegatives,
    spread,
    sPos,
    sNeg,
    infoNceLoss,
    alignment,
    uniformity,
    tauSweep
  };
}

export interface AdversarialResult {
  epsilon: number;
  pgdSteps: number;
  startX: number;
  startY: number;
  grid25: { prob: number[][]; loss: number[][] };
  fgsmPoint: Vec2;
  pgdPath: Vec2[];
  cleanLoss: number;
  fgsmLoss: number;
  pgdLoss: number;
  maxLInfDist: number;
}

export function computeFgsmVsPgd(params?: {
  epsilon?: number;
  pgdSteps?: number;
  startX?: number;
  startY?: number;
}): AdversarialResult {
  const epsilon = params?.epsilon ?? 0.25;
  const pgdSteps = clamp(Math.round(params?.pgdSteps ?? 5), 1, 15);
  const startX = params?.startX ?? 0.55;
  const startY = params?.startY ?? 0.25;

  const fLogit = (x: number, y: number) => 2.2 * (x - 0.35 * Math.sin(2.4 * y)) - 0.4 * y;
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-clamp(z, -40, 40)));

  const gradF = (x: number, y: number): Vec2 => {
    const df_dx = 2.2;
    const df_dy = 2.2 * (-0.35 * 2.4 * Math.cos(2.4 * y)) - 0.4;
    return [df_dx, df_dy];
  };

  const softplus = (z: number) => (z > 30 ? z : Math.log1p(Math.exp(z)));
  const lossFn = (x: number, y: number) => {
    const f = fLogit(x, y);
    return softplus(-f);
  };

  const gradLoss = (x: number, y: number): Vec2 => {
    const f = fLogit(x, y);
    const sigNeg = sigmoid(-f);
    const [df_dx, df_dy] = gradF(x, y);
    return [-sigNeg * df_dx, -sigNeg * df_dy];
  };

  const grid25: { prob: number[][]; loss: number[][] } = {
    prob: Array.from({ length: 25 }, () => Array(25).fill(0)),
    loss: Array.from({ length: 25 }, () => Array(25).fill(0))
  };

  for (let i = 0; i < 25; i++) {
    const x = -1.5 + (i / 24) * 3.0;
    for (let j = 0; j < 25; j++) {
      const y = -1.5 + (j / 24) * 3.0;
      const f = fLogit(x, y);
      grid25.prob[i][j] = sigmoid(f);
      grid25.loss[i][j] = lossFn(x, y);
    }
  }

  const x0: Vec2 = [startX, startY];
  const cleanLoss = lossFn(x0[0], x0[1]);

  const g0 = gradLoss(x0[0], x0[1]);
  const fgsmPoint: Vec2 = [
    x0[0] + epsilon * Math.sign(g0[0]),
    x0[1] + epsilon * Math.sign(g0[1])
  ];
  const fgsmLoss = lossFn(fgsmPoint[0], fgsmPoint[1]);

  const pgdPath: Vec2[] = [[x0[0], x0[1]]];
  let currX: Vec2 = [x0[0], x0[1]];
  const alpha = (1.5 * epsilon) / Math.max(1, pgdSteps);

  for (let step = 0; step < pgdSteps; step++) {
    const g = gradLoss(currX[0], currX[1]);
    const nextX: Vec2 = [
      currX[0] + alpha * Math.sign(g[0]),
      currX[1] + alpha * Math.sign(g[1])
    ];
    const projX = clamp(nextX[0], x0[0] - epsilon, x0[0] + epsilon);
    const projY = clamp(nextX[1], x0[1] - epsilon, x0[1] + epsilon);
    currX = [projX, projY];
    pgdPath.push([currX[0], currX[1]]);
  }

  const pgdLoss = lossFn(currX[0], currX[1]);

  let maxLInfDist = 0;
  for (const p of pgdPath) {
    const dist = Math.max(Math.abs(p[0] - x0[0]), Math.abs(p[1] - x0[1]));
    if (dist > maxLInfDist) maxLInfDist = dist;
  }

  return {
    epsilon,
    pgdSteps,
    startX,
    startY,
    grid25,
    fgsmPoint,
    pgdPath,
    cleanLoss,
    fgsmLoss,
    pgdLoss,
    maxLInfDist
  };
}

// ============================================================================
// M.6 Refocused: Factor Analysis vs PPCA & 2-Channel FastICA Demixing
// ============================================================================

export interface FactorAnalysisAndIcaParams {
  sensorNoiseY?: number;
  icaAngleDeg?: number;
  icaMixAngleDeg?: number;
}

export interface FactorAnalysisVsPpcaResult {
  sensorNoiseY: number;
  points: Vec2[];
  mean: Vec2;
  sampleCov: Mat2;
  trueLoading: Vec2;
  ppcaDir: Vec2;
  ppcaAngleDeg: number;
  ppcaAngleErrorDeg: number;
  faLoading: Vec2;
  faDir: Vec2;
  faPsi: Vec2;
  faAngleDeg: number;
  faAngleErrorDeg: number;
}

export interface FastIcaDemixResult {
  icaAngleDeg: number;
  icaMixAngleDeg: number;
  mixed: Vec2[];
  whitened: Vec2[];
  unmixed: Vec2[];
  pcaAngleDeg: number;
  icaOptimalAngleDeg: number;
  currentKurtosis: number;
  optimalKurtosis: number;
  mixedKurtosis: number;
  demixError: number;
}

export interface FactorAnalysisAndIcaResult {
  fa: FactorAnalysisVsPpcaResult;
  ica: FastIcaDemixResult;
}

function angularErrorMod180Deg(dir: Vec2, ref: Vec2): number {
  const n1 = Math.hypot(dir[0], dir[1]);
  const n2 = Math.hypot(ref[0], ref[1]);
  if (n1 < 1e-12 || n2 < 1e-12) return 0;
  const dotAbs = Math.abs((dir[0] * ref[0] + dir[1] * ref[1]) / (n1 * n2));
  return (Math.acos(clamp(dotAbs, 0, 1)) * 180) / Math.PI;
}

export function computeFactorAnalysisAndIca(
  params?: FactorAnalysisAndIcaParams
): FactorAnalysisAndIcaResult {
  const sensorNoiseY = clamp(params?.sensorNoiseY ?? 1.2, 0.15, 2.0);
  const icaAngleDeg = clamp(params?.icaAngleDeg ?? 0, -180, 180);
  const icaMixAngleDeg = clamp(params?.icaMixAngleDeg ?? 35, -85, 85);

  // --------------------------------------------------------------------------
  // Part A: Factor Analysis EM vs Isotropic PPCA on heteroscedastic 2D data
  // --------------------------------------------------------------------------
  const nFa = 120;
  const noiseX = 0.15;
  const trueLoading: Vec2 = [1.0, 1.0];
  const rngFa = createSeededRng(601);
  const points: Vec2[] = [];
  for (let i = 0; i < nFa; i++) {
    const z = seededNormal(rngFa);
    points.push([
      trueLoading[0] * z + noiseX * seededNormal(rngFa),
      trueLoading[1] * z + sensorNoiseY * seededNormal(rngFa)
    ]);
  }

  let meanX = 0;
  let meanY = 0;
  for (const p of points) {
    meanX += p[0];
    meanY += p[1];
  }
  const mean: Vec2 = [meanX / nFa, meanY / nFa];

  let s00 = 0;
  let s01 = 0;
  let s11 = 0;
  for (const p of points) {
    const dx = p[0] - mean[0];
    const dy = p[1] - mean[1];
    s00 += dx * dx;
    s01 += dx * dy;
    s11 += dy * dy;
  }
  s00 /= nFa;
  s01 /= nFa;
  s11 /= nFa;
  const sampleCov: Mat2 = [
    [s00, s01],
    [s01, s11]
  ];

  const eig = symmetricJacobiEigenvalues([
    [s00, s01],
    [s01, s11]
  ]);
  const idxMax = eig.eigenvalues[0] >= eig.eigenvalues[1] ? 0 : 1;
  let ppcaDir: Vec2 = [eig.eigenvectors[0][idxMax], eig.eigenvectors[1][idxMax]];
  if (ppcaDir[0] + ppcaDir[1] < 0) ppcaDir = [-ppcaDir[0], -ppcaDir[1]];
  const ppcaAngleDeg = (Math.atan2(ppcaDir[1], ppcaDir[0]) * 180) / Math.PI;
  const ppcaAngleErrorDeg = angularErrorMod180Deg(ppcaDir, trueLoading);

  // Exact 1-factor Factor Analysis EM with heteroscedastic diagonal Psi = diag(psi1, psi2)
  const wScale = Math.sqrt(Math.max(0.05, Math.abs(s01)));
  let wFa: Vec2 = [wScale, (s01 >= 0 ? 1 : -1) * wScale];
  let psiFa: Vec2 = [
    Math.max(0.01, s00 - wFa[0] * wFa[0]),
    Math.max(0.01, s11 - wFa[1] * wFa[1])
  ];

  for (let iter = 0; iter < 60; iter++) {
    const invPsi0 = 1 / Math.max(1e-5, psiFa[0]);
    const invPsi1 = 1 / Math.max(1e-5, psiFa[1]);
    const G = 1 / (1 + wFa[0] * wFa[0] * invPsi0 + wFa[1] * wFa[1] * invPsi1);
    const beta0 = G * wFa[0] * invPsi0;
    const beta1 = G * wFa[1] * invPsi1;
    const sBeta0 = s00 * beta0 + s01 * beta1;
    const sBeta1 = s01 * beta0 + s11 * beta1;
    const ez2 = G + beta0 * sBeta0 + beta1 * sBeta1;
    wFa = [sBeta0 / ez2, sBeta1 / ez2];
    psiFa = [
      Math.max(1e-5, s00 - wFa[0] * sBeta0),
      Math.max(1e-5, s11 - wFa[1] * sBeta1)
    ];
  }

  if (wFa[0] + wFa[1] < 0) wFa = [-wFa[0], -wFa[1]];
  const wNorm = Math.max(1e-12, Math.hypot(wFa[0], wFa[1]));
  const faDir: Vec2 = [wFa[0] / wNorm, wFa[1] / wNorm];
  const faAngleDeg = (Math.atan2(faDir[1], faDir[0]) * 180) / Math.PI;
  const faAngleErrorDeg = angularErrorMod180Deg(faDir, trueLoading);

  // --------------------------------------------------------------------------
  // Part B: 2-Channel Non-Gaussian FastICA / Cocktail-Party Demixing
  // --------------------------------------------------------------------------
  const nIca = 300;
  const rngIca = createSeededRng(602);
  const drawLaplace = () => {
    const u = clamp(rngIca() - 0.5, -0.499999, 0.499999);
    return -(1 / Math.SQRT2) * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
  };

  const sources: Vec2[] = Array.from({ length: nIca }, () => [drawLaplace(), drawLaplace()]);
  for (let c = 0; c < 2; c++) {
    let m = 0;
    for (let i = 0; i < nIca; i++) m += sources[i][c];
    m /= nIca;
    for (let i = 0; i < nIca; i++) sources[i][c] -= m;
    let v = 0;
    for (let i = 0; i < nIca; i++) v += sources[i][c] * sources[i][c];
    const sd = Math.sqrt(Math.max(1e-12, v / nIca));
    for (let i = 0; i < nIca; i++) sources[i][c] /= sd;
  }

  const mixRad = (icaMixAngleDeg * Math.PI) / 180;
  const cm = Math.cos(mixRad);
  const sm = Math.sin(mixRad);
  const mixed: Vec2[] = sources.map(([s1, s2]) => [cm * s1 - sm * s2, sm * s1 + cm * s2]);

  // PCA on mixed signals + ZCA symmetric whitening
  let c00 = 0;
  let c01 = 0;
  let c11 = 0;
  for (const [x, y] of mixed) {
    c00 += x * x;
    c01 += x * y;
    c11 += y * y;
  }
  c00 /= nIca;
  c01 /= nIca;
  c11 /= nIca;

  const eigIca = symmetricJacobiEigenvalues([
    [c00, c01],
    [c01, c11]
  ]);
  const maxIdx = eigIca.eigenvalues[0] >= eigIca.eigenvalues[1] ? 0 : 1;
  const minIdx = 1 - maxIdx;
  const lam1 = Math.max(1e-8, eigIca.eigenvalues[maxIdx]);
  const lam2 = Math.max(1e-8, eigIca.eigenvalues[minIdx]);
  const v1: Vec2 = [eigIca.eigenvectors[0][maxIdx], eigIca.eigenvectors[1][maxIdx]];
  const v2: Vec2 = [eigIca.eigenvectors[0][minIdx], eigIca.eigenvectors[1][minIdx]];
  const pcaAngleDeg = (Math.atan2(v1[1], v1[0]) * 180) / Math.PI;

  const invS1 = 1 / Math.sqrt(lam1);
  const invS2 = 1 / Math.sqrt(lam2);
  const Wz00 = invS1 * v1[0] * v1[0] + invS2 * v2[0] * v2[0];
  const Wz01 = invS1 * v1[0] * v1[1] + invS2 * v2[0] * v2[1];
  const Wz11 = invS1 * v1[1] * v1[1] + invS2 * v2[1] * v2[1];
  const whitened: Vec2[] = mixed.map(([x, y]) => [Wz00 * x + Wz01 * y, Wz01 * x + Wz11 * y]);

  const rotatePoints = (pts: Vec2[], thetaRad: number): Vec2[] => {
    const c = Math.cos(thetaRad);
    const s = Math.sin(thetaRad);
    return pts.map(([x, y]) => [c * x + s * y, -s * x + c * y]);
  };

  const meanExcessKurtosis = (pts: Vec2[]): number => {
    let m1 = 0;
    let m2 = 0;
    for (const [u1, u2] of pts) {
      m1 += u1 * u1 * u1 * u1;
      m2 += u2 * u2 * u2 * u2;
    }
    const k1 = m1 / pts.length - 3;
    const k2 = m2 / pts.length - 3;
    return 0.5 * (k1 + k2);
  };

  // Multi-start FastICA fixed-point updates maximizing kurtosis E[u^4] - 3
  let bestTheta = 0;
  let optimalKurtosis = -Infinity;
  for (const initDeg of [0, 22.5, 45, 67.5]) {
    let w: Vec2 = [
      Math.cos((initDeg * Math.PI) / 180),
      Math.sin((initDeg * Math.PI) / 180)
    ];
    for (let it = 0; it < 25; it++) {
      let g0 = 0;
      let g1 = 0;
      for (const [x, y] of whitened) {
        const u = w[0] * x + w[1] * y;
        const u3 = u * u * u;
        g0 += x * u3;
        g1 += y * u3;
      }
      w = [g0 / nIca - 3 * w[0], g1 / nIca - 3 * w[1]];
      const wn = Math.max(1e-12, Math.hypot(w[0], w[1]));
      w = [w[0] / wn, w[1] / wn];
    }
    const thetaCand = Math.atan2(w[1], w[0]);
    const kCand = meanExcessKurtosis(rotatePoints(whitened, thetaCand));
    if (kCand > optimalKurtosis) {
      optimalKurtosis = kCand;
      bestTheta = thetaCand;
    }
  }

  let icaOptimalAngleDeg = ((bestTheta * 180) / Math.PI) % 90;
  if (icaOptimalAngleDeg < 0) icaOptimalAngleDeg += 90;

  const userRad = (icaAngleDeg * Math.PI) / 180;
  const unmixed = rotatePoints(whitened, userRad);
  const currentKurtosis = meanExcessKurtosis(unmixed);
  const mixedKurtosis = meanExcessKurtosis(whitened);

  const rmsMatchErr = (aIdx: 0 | 1, bIdx: 0 | 1): number => {
    let sumPos = 0;
    let sumNeg = 0;
    for (let i = 0; i < nIca; i++) {
      const u = unmixed[i][aIdx];
      const s = sources[i][bIdx];
      const dp = u - s;
      const dn = u + s;
      sumPos += dp * dp;
      sumNeg += dn * dn;
    }
    return Math.sqrt(Math.min(sumPos, sumNeg) / nIca);
  };
  const errDirect = 0.5 * (rmsMatchErr(0, 0) + rmsMatchErr(1, 1));
  const errSwapped = 0.5 * (rmsMatchErr(0, 1) + rmsMatchErr(1, 0));
  const demixError = Math.min(errDirect, errSwapped);

  return {
    fa: {
      sensorNoiseY,
      points,
      mean,
      sampleCov,
      trueLoading,
      ppcaDir,
      ppcaAngleDeg,
      ppcaAngleErrorDeg,
      faLoading: wFa,
      faDir,
      faPsi: psiFa,
      faAngleDeg,
      faAngleErrorDeg
    },
    ica: {
      icaAngleDeg,
      icaMixAngleDeg,
      mixed,
      whitened,
      unmixed,
      pcaAngleDeg,
      icaOptimalAngleDeg,
      currentKurtosis,
      optimalKurtosis,
      mixedKurtosis,
      demixError
    }
  };
}
