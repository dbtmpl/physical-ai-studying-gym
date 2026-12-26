/**
 * Wave 6 Pure TypeScript Simulation Kernel (RL, Meta-Learning, LLM Attention, Scaling Laws & muP)
 *
 * Implements deterministic numerical solvers for:
 * 1. MDP Bellman Optimality and GAE (Generalized Advantage Estimation) Bias-Variance U-Curve.
 * 2. Prototypical Networks (Voronoi classification) and MAML (Model-Agnostic Meta-Learning).
 * 3. Transformer Attention, RoPE (Rotary Position Embedding), GQA (Grouped-Query Attention) KV-cache.
 * 4. Chinchilla Scaling Laws, Kaplan Comparison, Iso-Flop curves, Parameterization (SP vs muP), and Emergence.
 */

import { type Vec2, type Matrix, createSeededRng, seededNormal } from "./mlTheoryCore";

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// 1. MDP Bellman Optimality & GAE Analysis
// ============================================================================

export interface MdpGaeParams {
  gamma?: number;
  gaeLambda?: number;
  wallBlocked?: boolean;
  valueIterSteps?: number;
  livingReward?: number;
}

export interface GaeLambdaPoint {
  lambda: number;
  biasSq: number;
  variance: number;
  mse: number;
}

export interface MdpGaeResult {
  values: number[][];
  greedyPolicy: number[][];
  contractionResiduals: number[];
  optimalStartValue: number;
  isGoal: boolean[][];
  isHazard: boolean[][];
  isWall: boolean[][];
  gaeBiasSq: number;
  gaeVariance: number;
  gaeMse: number;
  lambdaCurve: GaeLambdaPoint[];
}

export function computeMdpBellmanAndGae(params?: MdpGaeParams): MdpGaeResult {
  const gamma = params?.gamma ?? 0.9;
  const gaeLambda = params?.gaeLambda ?? 0.8;
  const wallBlocked = params?.wallBlocked ?? true;
  const valueIterSteps = params?.valueIterSteps ?? 20;
  const livingReward = params?.livingReward ?? -0.04;

  const rows = 4;
  const cols = 4;

  const isGoal: boolean[][] = Array.from({ length: rows }, () => Array(cols).fill(false));
  const isHazard: boolean[][] = Array.from({ length: rows }, () => Array(cols).fill(false));
  const isWall: boolean[][] = Array.from({ length: rows }, () => Array(cols).fill(false));

  isGoal[0][3] = true;
  isHazard[1][3] = true;
  isWall[1][1] = true;
  if (wallBlocked) {
    isWall[2][1] = true;
  }

  // Value Iteration
  let V: number[][] = Array.from({ length: rows }, () => Array(cols).fill(0));
  const contractionResiduals: number[] = [];

  // Actions: 0=Up, 1=Right, 2=Down, 3=Left
  const dr = [-1, 0, 1, 0];
  const dc = [0, 1, 0, -1];

  for (let step = 0; step < valueIterSteps; step++) {
    const V_next: number[][] = Array.from({ length: rows }, () => Array(cols).fill(0));
    let maxDiff = 0;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (isWall[r][c] || isGoal[r][c] || isHazard[r][c]) {
          V_next[r][c] = isGoal[r][c] ? 1.0 : isHazard[r][c] ? -1.0 : 0.0;
          continue;
        }

        let maxActionVal = -Infinity;
        for (let a = 0; a < 4; a++) {
          let expectedVal = 0;
          // Stochastic slip: 0.8 intended, 0.1 left perp, 0.1 right perp
          const intended = a;
          const leftPerp = (a + 3) % 4;
          const rightPerp = (a + 1) % 4;

          const transitions = [
            { act: intended, prob: 0.8 },
            { act: leftPerp, prob: 0.1 },
            { act: rightPerp, prob: 0.1 }
          ];

          for (const tr of transitions) {
            const nr = r + dr[tr.act];
            const nc = c + dc[tr.act];
            let nextR = r;
            let nextC = c;
            let reward = livingReward;

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !isWall[nr][nc]) {
              nextR = nr;
              nextC = nc;
              if (isGoal[nextR][nextC]) reward = 1.0;
              else if (isHazard[nextR][nextC]) reward = -1.0;
            }

            const term = (isGoal[nextR][nextC] || isHazard[nextR][nextC]) ? 0 : gamma * V[nextR][nextC];
            expectedVal += tr.prob * (reward + term);
          }

          if (expectedVal > maxActionVal) {
            maxActionVal = expectedVal;
          }
        }
        V_next[r][c] = maxActionVal;
        const diff = Math.abs(V_next[r][c] - V[r][c]);
        if (diff > maxDiff) maxDiff = diff;
      }
    }
    contractionResiduals.push(maxDiff);
    V = V_next;
  }

  // Greedy policy extraction
  const greedyPolicy: number[][] = Array.from({ length: rows }, () => Array(cols).fill(-1));
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (isWall[r][c] || isGoal[r][c] || isHazard[r][c]) {
        greedyPolicy[r][c] = -1;
        continue;
      }
      let bestA = 0;
      let bestVal = -Infinity;
      for (let a = 0; a < 4; a++) {
        let expectedVal = 0;
        const transitions = [
          { act: a, prob: 0.8 },
          { act: (a + 3) % 4, prob: 0.1 },
          { act: (a + 1) % 4, prob: 0.1 }
        ];
        for (const tr of transitions) {
          const nr = r + dr[tr.act];
          const nc = c + dc[tr.act];
          let nextR = r;
          let nextC = c;
          let reward = livingReward;
          if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !isWall[nr][nc]) {
            nextR = nr;
            nextC = nc;
            if (isGoal[nextR][nextC]) reward = 1.0;
            else if (isHazard[nextR][nextC]) reward = -1.0;
          }
          const term = (isGoal[nextR][nextC] || isHazard[nextR][nextC]) ? 0 : gamma * V[nextR][nextC];
          expectedVal += tr.prob * (reward + term);
        }
        if (expectedVal > bestVal) {
          bestVal = expectedVal;
          bestA = a;
        }
      }
      greedyPolicy[r][c] = bestA;
    }
  }

  const optimalStartValue = V[3][0];

  // 40-episode H=8 rollout chain (common random numbers across all lambda values)
  const rng = createSeededRng(101);
  const H = 8;
  const numEpisodes = 40;
  const sigma = 0.45;

  const vTrueSeq: number[] = [];
  const vHatSeq: number[] = [];
  for (let t = 0; t <= H; t++) {
    const vT = 0.5 * (H - t) / H;
    vTrueSeq.push(vT);
    const biasT = t < H ? 0.4 * Math.sin(t * 0.7) : 0;
    vHatSeq.push(vT + biasT);
  }

  const episodeRewards: number[][] = [];
  const trueReturns: number[] = [];
  for (let ep = 0; ep < numEpisodes; ep++) {
    const rewards: number[] = [];
    for (let t = 0; t < H; t++) {
      const rMean = 0.1 + 0.05 * Math.sin(t);
      rewards.push(rMean + sigma * seededNormal(rng));
    }
    episodeRewards.push(rewards);

    let trueRet = 0;
    for (let l = 0; l < H; l++) {
      trueRet += Math.pow(gamma, l) * rewards[l];
    }
    trueRet += Math.pow(gamma, H) * vTrueSeq[H];
    trueReturns.push(trueRet - vHatSeq[0]);
  }
  const meanTrue = trueReturns.reduce((a, b) => a + b, 0) / numEpisodes;

  const evalGaeStats = (lam: number): GaeLambdaPoint => {
    const estimates: number[] = [];
    for (let ep = 0; ep < numEpisodes; ep++) {
      const rewards = episodeRewards[ep];
      let gae0 = 0;
      let discountProduct = 1;
      for (let l = 0; l < H; l++) {
        const delta = rewards[l] + gamma * vHatSeq[l + 1] - vHatSeq[l];
        gae0 += discountProduct * delta;
        discountProduct *= gamma * lam;
      }
      estimates.push(gae0);
    }

    const meanEst = estimates.reduce((a, b) => a + b, 0) / numEpisodes;
    const bias = meanEst - meanTrue;
    const biasSq = bias * bias;

    let variance = 0;
    for (let ep = 0; ep < numEpisodes; ep++) {
      const diff = estimates[ep] - meanEst;
      variance += diff * diff;
    }
    variance /= numEpisodes;
    const mse = biasSq + variance;

    return { lambda: lam, biasSq, variance, mse };
  };

  const lambdaValues = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
  const lambdaStats: GaeLambdaPoint[] = lambdaValues.map((lam) => evalGaeStats(lam));

  const activeGae = evalGaeStats(gaeLambda);
  const defaultGaeBiasSq = activeGae.biasSq;
  const defaultGaeVariance = activeGae.variance;
  const defaultGaeMse = activeGae.mse;

  return {
    values: V,
    greedyPolicy,
    contractionResiduals,
    optimalStartValue,
    isGoal,
    isHazard,
    isWall,
    gaeBiasSq: defaultGaeBiasSq,
    gaeVariance: defaultGaeVariance,
    gaeMse: defaultGaeMse,
    lambdaCurve: lambdaStats
  };
}

// ============================================================================
// 2. Prototypical Networks & MAML
// ============================================================================

export interface ProtoMamlParams {
  supportSpread?: number;
  queryX?: number;
  queryY?: number;
  innerLr?: number;
  innerSteps?: number;
  useSecondOrder?: boolean;
}

export interface ProtoMamlResult {
  supportPoints: Vec2[][];
  prototypes: Vec2[];
  queryProbs: [number, number, number];
  voronoiGrid: number[][];
  voronoiBounds: { min: number; max: number };
  jointAdaptedLoss: number;
  mamlAdaptedLoss: number;
  metaInitDistance: number;
  jointTrajectories: Vec2[][];
  mamlTrajectories: Vec2[][];
}

export function computeProtoNetAndMaml(params?: ProtoMamlParams): ProtoMamlResult {
  const supportSpread = params?.supportSpread ?? 0.45;
  const queryX = params?.queryX ?? 0.15;
  const queryY = params?.queryY ?? 0.2;
  const innerLr = clamp(params?.innerLr ?? 0.25, 0.05, 0.35);
  const innerSteps = params?.innerSteps ?? 2;
  const useSecondOrder = params?.useSecondOrder ?? true;

  const rng = createSeededRng(202);
  const centers: Vec2[] = [[-1.1, -0.7], [1.1, -0.6], [0.0, 1.15]];
  const K = 4;
  const supportPoints: Vec2[][] = [];
  const prototypes: Vec2[] = [];

  for (let c = 0; c < 3; c++) {
    const pts: Vec2[] = [];
    let sumX = 0;
    let sumY = 0;
    for (let k = 0; k < K; k++) {
      const x = centers[c][0] + supportSpread * seededNormal(rng);
      const y = centers[c][1] + supportSpread * seededNormal(rng);
      pts.push([x, y]);
      sumX += x;
      sumY += y;
    }
    supportPoints.push(pts);
    prototypes.push([sumX / K, sumY / K]);
  }

  // Query softmax probabilities
  const qVec: Vec2 = [queryX, queryY];
  const dists = prototypes.map(proto => {
    const dx = qVec[0] - proto[0];
    const dy = qVec[1] - proto[1];
    return dx * dx + dy * dy;
  });
  const logits = dists.map(d => -d);
  const maxLogit = Math.max(...logits);
  const expLogits = logits.map(l => Math.exp(l - maxLogit));
  const sumExp = expLogits.reduce((a, b) => a + b, 0);
  const queryProbs: [number, number, number] = [
    expLogits[0] / sumExp,
    expLogits[1] / sumExp,
    expLogits[2] / sumExp
  ];

  // 14x14 Voronoi grid covering [-2.2, 2.2] x [-2.2, 2.2]
  const gridSize = 14;
  const minCoord = -2.2;
  const maxCoord = 2.2;
  const stepSize = (maxCoord - minCoord) / (gridSize - 1);
  const voronoiGrid: number[][] = [];

  for (let r = 0; r < gridSize; r++) {
    const rowVals: number[] = [];
    const py = maxCoord - r * stepSize;
    for (let col = 0; col < gridSize; col++) {
      const px = minCoord + col * stepSize;
      let minDist = Infinity;
      let nearestClass = 0;
      for (let c = 0; c < 3; c++) {
        const dx = px - prototypes[c][0];
        const dy = py - prototypes[c][1];
        const dist = dx * dx + dy * dy;
        if (dist < minDist) {
          minDist = dist;
          nearestClass = c;
        }
      }
      rowVals.push(nearestClass);
    }
    voronoiGrid.push(rowVals);
  }

  const taskOptima: Vec2[] = [[-1.2, 0.8], [1.3, 0.7], [0.0, -1.2]];
  const Hessians: Matrix[] = [
    [[3.5, 0.8], [0.8, 1.2]],
    [[1.5, -0.9], [-0.9, 3.8]],
    [[2.8, 0.5], [0.5, 2.2]]
  ];

  let sumH00 = 0, sumH01 = 0, sumH11 = 0;
  let rhsX = 0, rhsY = 0;
  for (let m = 0; m < 3; m++) {
    const H = Hessians[m];
    const opt = taskOptima[m];
    sumH00 += H[0][0];
    sumH01 += H[0][1];
    sumH11 += H[1][1];
    rhsX += H[0][0] * opt[0] + H[0][1] * opt[1];
    rhsY += H[1][0] * opt[0] + H[1][1] * opt[1];
  }
  const detH = sumH00 * sumH11 - sumH01 * sumH01;
  const thetaJointX = (sumH11 * rhsX - sumH01 * rhsY) / detH;
  const thetaJointY = (sumH00 * rhsY - sumH01 * rhsX) / detH;
  const thetaJoint: Vec2 = [thetaJointX, thetaJointY];

  const jointTrajectories: Vec2[][] = [];
  let thetaMaml: Vec2 = [0.0, 0.0];
  const metaLr = 0.15;
  const alpha = innerLr;

  for (let metaStep = 0; metaStep < 40; metaStep++) {
    let gradMX = 0;
    let gradMY = 0;

    for (let m = 0; m < 3; m++) {
      const H = Hessians[m];
      const opt = taskOptima[m];

      let theta: Vec2 = [thetaMaml[0], thetaMaml[1]];
      for (let k = 0; k < innerSteps; k++) {
        const gX = H[0][0] * (theta[0] - opt[0]) + H[0][1] * (theta[1] - opt[1]);
        const gY = H[1][0] * (theta[0] - opt[0]) + H[1][1] * (theta[1] - opt[1]);
        theta = [theta[0] - alpha * gX, theta[1] - alpha * gY];
      }

      const adaptedGradX = H[0][0] * (theta[0] - opt[0]) + H[0][1] * (theta[1] - opt[1]);
      const adaptedGradY = H[1][0] * (theta[0] - opt[0]) + H[1][1] * (theta[1] - opt[1]);

      if (useSecondOrder) {
        let jX = adaptedGradX;
        let jY = adaptedGradY;
        for (let k = 0; k < innerSteps; k++) {
          const nx = jX - alpha * (H[0][0] * jX + H[0][1] * jY);
          const ny = jY - alpha * (H[1][0] * jX + H[1][1] * jY);
          jX = nx;
          jY = ny;
        }
        gradMX += jX / 3;
        gradMY += jY / 3;
      } else {
        gradMX += adaptedGradX / 3;
        gradMY += adaptedGradY / 3;
      }
    }

    thetaMaml = [thetaMaml[0] - metaLr * gradMX, thetaMaml[1] - metaLr * gradMY];
  }

  const mamlTrajectories: Vec2[][] = [];
  let mamlTotalLoss = 0;
  let jointTotalLoss = 0;

  for (let m = 0; m < 3; m++) {
    const H = Hessians[m];
    const opt = taskOptima[m];
    const traj: Vec2[] = [[thetaMaml[0], thetaMaml[1]]];
    const jTraj: Vec2[] = [[thetaJoint[0], thetaJoint[1]]];

    let theta: Vec2 = [thetaMaml[0], thetaMaml[1]];
    let jTheta: Vec2 = [thetaJoint[0], thetaJoint[1]];
    for (let k = 0; k < innerSteps; k++) {
      const gX = H[0][0] * (theta[0] - opt[0]) + H[0][1] * (theta[1] - opt[1]);
      const gY = H[1][0] * (theta[0] - opt[0]) + H[1][1] * (theta[1] - opt[1]);
      theta = [theta[0] - alpha * gX, theta[1] - alpha * gY];
      traj.push([theta[0], theta[1]]);

      const jgX = H[0][0] * (jTheta[0] - opt[0]) + H[0][1] * (jTheta[1] - opt[1]);
      const jgY = H[1][0] * (jTheta[0] - opt[0]) + H[1][1] * (jTheta[1] - opt[1]);
      jTheta = [jTheta[0] - alpha * jgX, jTheta[1] - alpha * jgY];
      jTraj.push([jTheta[0], jTheta[1]]);
    }
    mamlTrajectories.push(traj);
    jointTrajectories.push(jTraj);

    const diffX = theta[0] - opt[0];
    const diffY = theta[1] - opt[1];
    const lossMaml = 0.5 * (diffX * (H[0][0] * diffX + H[0][1] * diffY) + diffY * (H[1][0] * diffX + H[1][1] * diffY));
    mamlTotalLoss += lossMaml / 3;

    const jDiffX = jTheta[0] - opt[0];
    const jDiffY = jTheta[1] - opt[1];
    const lossJoint = 0.5 * (jDiffX * (H[0][0] * jDiffX + H[0][1] * jDiffY) + jDiffY * (H[1][0] * jDiffX + H[1][1] * jDiffY));
    jointTotalLoss += lossJoint / 3;
  }

  const metaInitDistance = Math.sqrt(thetaMaml[0] * thetaMaml[0] + thetaMaml[1] * thetaMaml[1]);

  return {
    supportPoints,
    prototypes,
    queryProbs,
    voronoiGrid,
    voronoiBounds: { min: minCoord, max: maxCoord },
    jointAdaptedLoss: jointTotalLoss,
    mamlAdaptedLoss: mamlTotalLoss,
    metaInitDistance,
    jointTrajectories,
    mamlTrajectories
  };
}

// ============================================================================
// 3. Transformer Attention, RoPE & GQA
// ============================================================================

export interface AttentionParams {
  headDim?: number;
  useSqrtScale?: boolean;
  causalMask?: boolean;
  ropePosM?: number;
  ropePosN?: number;
  numQueryHeads?: number;
  numKvHeads?: number;
  seqLen?: number;
  numLayers?: number;
}

export interface AttentionResult {
  tokenLabels: string[];
  attnWeights: number[][];
  attentionEntropy: number;
  logitVariance: number;
  qRot: Vec2;
  kRot: Vec2;
  qShift: Vec2;
  kShift: Vec2;
  ropeDotProduct: number;
  shiftedDotProduct: number;
  ropeInvarianceError: number;
  kvCacheMiB: number;
  mhaBaselineMiB: number;
  kvCompressionRatio: number;
}

export function computeTransformerAttentionRopeGqa(params?: AttentionParams): AttentionResult {
  const headDim = params?.headDim ?? 64;
  const useSqrtScale = params?.useSqrtScale ?? true;
  const causalMask = params?.causalMask ?? true;
  const ropePosM = params?.ropePosM ?? 4;
  const ropePosN = params?.ropePosN ?? 1;
  const numQueryHeads = params?.numQueryHeads ?? 32;
  const numKvHeads = params?.numKvHeads ?? 8;
  const seqLen = params?.seqLen ?? 4096;
  const numLayers = params?.numLayers ?? 32;

  const tokenLabels = ["The", "arm", "grasps", "red", "cup"];
  const T = tokenLabels.length;

  const rng = createSeededRng(303);
  const Q: Matrix = Array.from({ length: T }, () => Array.from({ length: headDim }, () => seededNormal(rng)));
  const K: Matrix = Array.from({ length: T }, () => Array.from({ length: headDim }, () => seededNormal(rng)));

  const scale = useSqrtScale ? Math.sqrt(headDim) : 1.0;
  const scores: Matrix = Array.from({ length: T }, () => Array(T).fill(0));
  const rawEntries: number[] = [];

  for (let i = 0; i < T; i++) {
    for (let j = 0; j < T; j++) {
      let dot = 0;
      for (let d = 0; d < headDim; d++) {
        dot += Q[i][d] * K[j][d];
      }
      const val = dot / scale;
      scores[i][j] = val;
      rawEntries.push(val);
    }
  }

  const meanLogit = rawEntries.reduce((a, b) => a + b, 0) / rawEntries.length;
  const logitVariance = rawEntries.reduce((a, b) => a + (b - meanLogit) ** 2, 0) / rawEntries.length;

  const attnWeights: Matrix = Array.from({ length: T }, () => Array(T).fill(0));
  let totalEntropy = 0;
  let entropyCount = 0;

  for (let i = 0; i < T; i++) {
    const rowScores = [...scores[i]];
    for (let j = 0; j < T; j++) {
      if (causalMask && j > i) {
        rowScores[j] = -1e9;
      }
    }

    const maxScore = Math.max(...rowScores);
    const expRow = rowScores.map(s => Math.exp(s - maxScore));
    const sumExp = expRow.reduce((a, b) => a + b, 0);
    const rowWeights = expRow.map(e => e / Math.max(1e-12, sumExp));
    attnWeights[i] = rowWeights;

    if (!(causalMask && i === 0)) {
      let rowEntropy = 0;
      for (const w of rowWeights) {
        if (w > 1e-12) {
          rowEntropy -= w * Math.log(w);
        }
      }
      totalEntropy += rowEntropy;
      entropyCount++;
    }
  }

  const attentionEntropy = entropyCount > 0 ? totalEntropy / entropyCount : 0;

  const q0: Vec2 = [0.9, 0.45];
  const k0: Vec2 = [0.6, -0.7];
  const theta = 0.42;

  function rotate(v: Vec2, angle: number): Vec2 {
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    return [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos];
  }

  const qRot = rotate(q0, ropePosM * theta);
  const kRot = rotate(k0, ropePosN * theta);
  const ropeDotProduct = qRot[0] * kRot[0] + qRot[1] * kRot[1];

  const qShift = rotate(q0, (ropePosM + 5) * theta);
  const kShift = rotate(k0, (ropePosN + 5) * theta);
  const shiftedDotProduct = qShift[0] * kShift[0] + qShift[1] * kShift[1];

  const ropeInvarianceError = Math.abs(ropeDotProduct - shiftedDotProduct);

  const kvBytes = 2 * 2 * numLayers * numKvHeads * headDim * seqLen;
  const kvCacheMiB = kvBytes / (1024 * 1024);

  const mhaBytes = 2 * 2 * numLayers * numQueryHeads * headDim * seqLen;
  const mhaBaselineMiB = mhaBytes / (1024 * 1024);

  const kvCompressionRatio = mhaBaselineMiB / Math.max(1e-12, kvCacheMiB);

  return {
    tokenLabels,
    attnWeights,
    attentionEntropy,
    logitVariance,
    qRot,
    kRot,
    qShift,
    kShift,
    ropeDotProduct,
    shiftedDotProduct,
    ropeInvarianceError,
    kvCacheMiB,
    mhaBaselineMiB,
    kvCompressionRatio
  };
}

// ============================================================================
// 4. Chinchilla Scaling Laws, Kaplan Comparison, muP & Emergence
// ============================================================================

export interface ScalingParams {
  log10Flops?: number;
  paramTokenRatioScale?: number;
  baseLr?: number;
  useMuP?: boolean;
  taskStepsK?: number;
}

export interface IsoFlopPoint {
  log10N: number;
  N: number;
  D: number;
  loss: number;
}

export interface WidthPoint {
  width: number;
  spLoss: number;
  mupLoss: number;
  activeLoss: number;
}

export interface EmergencePoint {
  log10C: number;
  loss: number;
  tokenAcc: number;
  exactMatchAcc: number;
}

export interface ScalingResult {
  optimalN: number;
  optimalD: number;
  optimalLoss: number;
  userN: number;
  userD: number;
  userLoss: number;
  kaplanLoss: number;
  isoFlopCurve: IsoFlopPoint[];
  widthCurve: WidthPoint[];
  divergedAtLargeWidth: boolean;
  emergenceCurve: EmergencePoint[];
}

export function computeChinchillaScalingAndMup(params?: ScalingParams): ScalingResult {
  const log10Flops = params?.log10Flops ?? 21.0;
  const paramTokenRatioScale = params?.paramTokenRatioScale ?? 1.0;
  const baseLr = params?.baseLr ?? 0.01;
  const useMuP = params?.useMuP ?? true;
  const taskStepsK = params?.taskStepsK ?? 4;

  const C = Math.pow(10, log10Flops);

  const E = 1.69;
  const A = 406.4;
  const B = 410.7;
  const alpha = 0.34;
  const beta = 0.28;

  function lossFn(N: number, D: number): number {
    return E + A / Math.pow(N, alpha) + B / Math.pow(D, beta);
  }

  const factor = (alpha * A) / (beta * B) * Math.pow(C / 6, beta);
  const optimalN = Math.pow(factor, 1 / (alpha + beta));
  const optimalD = C / (6 * optimalN);
  const optimalLoss = lossFn(optimalN, optimalD);

  const userN = optimalN * paramTokenRatioScale;
  const userD = C / (6 * userN);
  const userLoss = lossFn(userN, userD);

  const C_0 = 1e19;
  const N_opt_c0 = Math.pow((alpha * A) / (beta * B) * Math.pow(C_0 / 6, beta), 1 / (alpha + beta));
  const kaplanN = N_opt_c0 * Math.pow(C / C_0, 0.73);
  const kaplanD = C / (6 * kaplanN);
  const kaplanLoss = lossFn(kaplanN, kaplanD);

  const isoFlopCurve: IsoFlopPoint[] = [];
  const numIsoPoints = 25;
  for (let i = 0; i < numIsoPoints; i++) {
    const logRatio = -1.2 + (2.4 * i) / (numIsoPoints - 1);
    const ratio = Math.pow(10, logRatio);
    const nVal = optimalN * ratio;
    const dVal = C / (6 * nVal);
    const lVal = lossFn(nVal, dVal);
    isoFlopCurve.push({
      log10N: Math.log10(nVal),
      N: nVal,
      D: dVal,
      loss: lVal
    });
  }

  const widths = [128, 256, 512, 1024, 2048, 4096];
  const widthCurve: WidthPoint[] = [];
  const curvature = 4.0;
  let divergedAtLargeWidth = false;

  for (const w of widths) {
    const spEffLr = baseLr * (w / 128);
    const spLoss = spEffLr >= 2.0 / curvature ? 12.0 : 2.1 + spEffLr * 3.0;
    const mupLoss = baseLr >= 2.0 / curvature
      ? 12.0
      : 2.1 - 0.05 * Math.log2(w / 128) + 0.1 * baseLr;
    const activeLoss = useMuP ? mupLoss : spLoss;
    if (activeLoss >= 12.0) {
      divergedAtLargeWidth = true;
    }

    widthCurve.push({
      width: w,
      spLoss,
      mupLoss,
      activeLoss
    });
  }

  const emergenceCurve: EmergencePoint[] = [];
  const numEmergencePoints = 25;
  for (let i = 0; i < numEmergencePoints; i++) {
    const log10cVal = 18.0 + (6.0 * i) / (numEmergencePoints - 1);
    const cVal = Math.pow(10, log10cVal);
    const fVal = (alpha * A) / (beta * B) * Math.pow(cVal / 6, beta);
    const nOptC = Math.pow(fVal, 1 / (alpha + beta));
    const dOptC = cVal / (6 * nOptC);
    const lVal = lossFn(nOptC, dOptC);

    const tokenAcc = clamp(Math.exp(-(lVal - E) * 1.15), 0.02, 0.999);
    const exactMatchAcc = Math.pow(tokenAcc, taskStepsK);

    emergenceCurve.push({
      log10C: log10cVal,
      loss: lVal,
      tokenAcc,
      exactMatchAcc
    });
  }

  return {
    optimalN,
    optimalD,
    optimalLoss,
    userN,
    userD,
    userLoss,
    kaplanLoss,
    isoFlopCurve,
    widthCurve,
    divergedAtLargeWidth,
    emergenceCurve
  };
}

// ============================================================================
// 5. Tabular Softmax Actor-Critic (Policy Gradient with vs without Baseline)
// ============================================================================

export interface TabularActorCriticParams {
  actorLr?: number;
  criticLr?: number;
  useBaseline?: boolean;
  episodes?: number;
}

export interface ActorCriticEpisodePoint {
  ep: number;
  avgReturn: number;
  tdErrorAbs: number;
  policyEntropy: number;
  gradVarianceProxy: number;
}

export interface TabularActorCriticResult {
  episodeTrace: ActorCriticEpisodePoint[];
  finalReturn: number;
  finalEntropy: number;
  finalTdError: number;
}

export function computeTabularActorCritic(params?: TabularActorCriticParams): TabularActorCriticResult {
  const actorLr = clamp(params?.actorLr ?? 0.08, 0.005, 0.5);
  const criticLr = clamp(params?.criticLr ?? 0.15, 0.005, 0.5);
  const useBaseline = params?.useBaseline ?? true;
  const episodes = clamp(Math.round(params?.episodes ?? 120), 10, 500);

  const numStates = 4;
  const numActions = 3;
  const gamma = 0.95;
  const rewardSigma = 0.65;
  const optAction = [1, 2, 0, 1];

  const theta: number[][] = Array.from({ length: numStates }, () => Array(numActions).fill(0));
  const V: number[] = Array(numStates).fill(0);
  const rng = createSeededRng(404);

  function softmaxProbs(logits: number[]): number[] {
    const maxL = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxL));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / Math.max(1e-12, sumExp));
  }

  function sampleAction(probs: number[]): number {
    const u = rng();
    let acc = 0;
    for (let a = 0; a < probs.length; a++) {
      acc += probs[a];
      if (u <= acc) return a;
    }
    return probs.length - 1;
  }

  function meanReward(s: number, a: number): number {
    if (a === optAction[s]) return 1.0 + 0.25 * s;
    if (a === (optAction[s] + 1) % numActions) return 0.1;
    return -0.3;
  }

  const recentReturns: number[] = [];
  const recentGrads: number[][] = [];
  const episodeTrace: ActorCriticEpisodePoint[] = [];

  for (let ep = 1; ep <= episodes; ep++) {
    const trajActions: number[] = [];
    const trajRewards: number[] = [];
    const trajProbs: number[][] = [];

    for (let s = 0; s < numStates; s++) {
      const probs = softmaxProbs(theta[s]);
      const a = sampleAction(probs);
      const r = meanReward(s, a) + rewardSigma * seededNormal(rng);
      trajActions.push(a);
      trajRewards.push(r);
      trajProbs.push(probs);
    }

    const returnsToGo = Array(numStates).fill(0);
    let runningG = 0;
    for (let s = numStates - 1; s >= 0; s--) {
      runningG = trajRewards[s] + gamma * runningG;
      returnsToGo[s] = runningG;
    }

    let epTdAbs = 0;
    const step0Grad = Array(numActions).fill(0);

    for (let s = 0; s < numStates; s++) {
      const a = trajActions[s];
      const r = trajRewards[s];
      const probs = trajProbs[s];
      const vNext = s + 1 < numStates ? V[s + 1] : 0;
      const tdErr = r + gamma * vNext - V[s];

      epTdAbs += useBaseline ? Math.abs(tdErr) : Math.abs(returnsToGo[s]);

      const advantage = useBaseline ? tdErr : returnsToGo[s];

      if (useBaseline) {
        V[s] += criticLr * tdErr;
      }

      for (let b = 0; b < numActions; b++) {
        const indicator = b === a ? 1 : 0;
        const gradB = advantage * (indicator - probs[b]);
        theta[s][b] += actorLr * gradB;
        if (s === 0) {
          step0Grad[b] = gradB;
        }
      }
    }

    recentReturns.push(returnsToGo[0]);
    if (recentReturns.length > 10) recentReturns.shift();
    const avgReturn = recentReturns.reduce((a, b) => a + b, 0) / recentReturns.length;

    recentGrads.push(step0Grad);
    if (recentGrads.length > 10) recentGrads.shift();

    let gradVarianceProxy = 0;
    if (recentGrads.length > 1) {
      const meanG = Array(numActions).fill(0);
      for (const g of recentGrads) {
        for (let b = 0; b < numActions; b++) meanG[b] += g[b] / recentGrads.length;
      }
      for (const g of recentGrads) {
        for (let b = 0; b < numActions; b++) {
          const diff = g[b] - meanG[b];
          gradVarianceProxy += diff * diff;
        }
      }
      gradVarianceProxy /= recentGrads.length;
    } else {
      gradVarianceProxy = step0Grad.reduce((acc, val) => acc + val * val, 0);
    }

    let entSum = 0;
    for (let s = 0; s < numStates; s++) {
      const probs = softmaxProbs(theta[s]);
      for (const p of probs) {
        if (p > 1e-12) entSum -= p * Math.log(p);
      }
    }
    const policyEntropy = entSum / numStates;
    const tdErrorAbs = epTdAbs / numStates;

    episodeTrace.push({
      ep,
      avgReturn,
      tdErrorAbs,
      policyEntropy,
      gradVarianceProxy
    });
  }

  const last = episodeTrace[episodeTrace.length - 1];
  return {
    episodeTrace,
    finalReturn: last.avgReturn,
    finalEntropy: last.policyEntropy,
    finalTdError: last.tdErrorAbs
  };
}

// ============================================================================
// 6. Pre-LN/RMSNorm vs Post-LN Residual Jacobian & SwiGLU Diagnostics
// ============================================================================

export interface NormAndSwiGluParams {
  depthL?: number;
  normMode?: "pre_rms" | "post_ln";
  useSwiGlu?: boolean;
}

export interface LayerGradientPoint {
  layer: number;
  preRmsGradNorm: number;
  postLnGradNorm: number;
  activeGradNorm: number;
  preRmsActRms: number;
  postLnActRms: number;
}

export interface NormAndSwiGluResult {
  layerTrace: LayerGradientPoint[];
  preRmsDistortionRatio: number;
  postLnDistortionRatio: number;
  activeDistortionRatio: number;
  dModel: number;
  reluHiddenDim: number;
  swigluHiddenDim: number;
  reluParamCount: number;
  swigluParamCount: number;
  reluDeadFrac: number;
  swigluDeadFrac: number;
  activeDeadFrac: number;
  reluOutputNorm: number;
  swigluOutputNorm: number;
}

export function computeNormAndSwiGluDiagnostics(params?: NormAndSwiGluParams): NormAndSwiGluResult {
  const depthL = clamp(Math.round(params?.depthL ?? 24), 4, 64);
  const normMode = params?.normMode ?? "pre_rms";
  const useSwiGlu = params?.useSwiGlu ?? true;

  const dJac = 8;
  const dHiddenJac = 16;
  const beta = 0.95;
  const eps = 1e-6;
  const rng = createSeededRng(707);

  const layerWeights = Array.from({ length: depthL }, () => {
    const W1 = Array.from({ length: dHiddenJac }, () =>
      Array.from({ length: dJac }, () => seededNormal(rng) / Math.sqrt(dJac))
    );
    const W2 = Array.from({ length: dJac }, () =>
      Array.from({ length: dHiddenJac }, () => seededNormal(rng) / Math.sqrt(dHiddenJac))
    );
    return { W1, W2 };
  });

  function matVec(M: number[][], v: number[]): number[] {
    return M.map((row) => row.reduce((acc, val, j) => acc + val * v[j], 0));
  }

  function matMulLocal(A: number[][], B: number[][]): number[][] {
    const rows = A.length;
    const mid = B.length;
    const cols = B[0].length;
    const C = Array.from({ length: rows }, () => Array(cols).fill(0));
    for (let i = 0; i < rows; i++) {
      for (let k = 0; k < mid; k++) {
        const aik = A[i][k];
        for (let j = 0; j < cols; j++) C[i][j] += aik * B[k][j];
      }
    }
    return C;
  }

  function rmsNormAndJac(x: number[]): { y: number[]; jac: number[][]; rms: number } {
    const meanSq = x.reduce((acc, val) => acc + val * val, 0) / dJac;
    const rms = Math.sqrt(meanSq + eps);
    const y = x.map((val) => val / rms);
    const jac = Array.from({ length: dJac }, (_, i) =>
      Array.from({ length: dJac }, (__, j) => {
        const delta = i === j ? 1 : 0;
        return (delta - (y[i] * y[j]) / dJac) / rms;
      })
    );
    return { y, jac, rms };
  }

  function layerNormAndJac(x: number[]): { y: number[]; jac: number[][]; rms: number } {
    const mean = x.reduce((a, b) => a + b, 0) / dJac;
    const xc = x.map((val) => val - mean);
    const varVal = xc.reduce((acc, val) => acc + val * val, 0) / dJac;
    const std = Math.sqrt(varVal + eps);
    const y = xc.map((val) => val / std);
    const jac = Array.from({ length: dJac }, (_, i) =>
      Array.from({ length: dJac }, (__, j) => {
        const delta = i === j ? 1 : 0;
        return (delta - 1 / dJac - (y[i] * y[j]) / dJac) / std;
      })
    );
    const rms = Math.sqrt(y.reduce((acc, val) => acc + val * val, 0) / dJac);
    return { y, jac, rms };
  }

  function residualBranchAndJac(u: number[], W1: number[][], W2: number[][]): { fx: number[]; jacF: number[][] } {
    const z1 = matVec(W1, u);
    const h = z1.map((v) => Math.tanh(v));
    const dh = h.map((v) => 1 - v * v);
    const w2h = matVec(W2, h);
    const fx = w2h.map((v) => beta * v);

    // jacF[i][j] = beta * sum_k W2[i][k] * dh[k] * W1[k][j]
    const jacF = Array.from({ length: dJac }, () => Array(dJac).fill(0));
    for (let i = 0; i < dJac; i++) {
      for (let k = 0; k < dHiddenJac; k++) {
        const coeff = beta * W2[i][k] * dh[k];
        for (let j = 0; j < dJac; j++) {
          jacF[i][j] += coeff * W1[k][j];
        }
      }
    }
    return { fx, jacF };
  }

  const x0: number[] = Array.from({ length: dJac }, (_, i) => (i % 2 === 0 ? 1 : -1));
  let xPre: number[] = [...x0];
  let xPost: number[] = [...x0];

  const preLayerJacs: number[][][] = [];
  const postLayerJacs: number[][][] = [];
  const preActRms: number[] = [];
  const postActRms: number[] = [];

  for (let l = 0; l < depthL; l++) {
    const { W1, W2 } = layerWeights[l];

    // Pre-RMSNorm: x_l = x_{l-1} + F_l(RMSNorm(x_{l-1}))
    const rmsRes = rmsNormAndJac(xPre);
    const fPre = residualBranchAndJac(rmsRes.y, W1, W2);
    const jfJrms = matMulLocal(fPre.jacF, rmsRes.jac);
    const jPre = jfJrms.map((row, i) => row.map((val, j) => (i === j ? 1 + val : val)));
    xPre = xPre.map((v, i) => v + fPre.fx[i]);
    preLayerJacs.push(jPre);
    preActRms.push(Math.sqrt(xPre.reduce((acc, v) => acc + v * v, 0) / dJac));

    // Post-LN: x_l = LN(x_{l-1} + F_l(x_{l-1}))
    const fPost = residualBranchAndJac(xPost, W1, W2);
    const zPost = xPost.map((v, i) => v + fPost.fx[i]);
    const lnRes = layerNormAndJac(zPost);
    const iPlusJf = fPost.jacF.map((row, i) => row.map((val, j) => (i === j ? 1 + val : val)));
    const jPost = matMulLocal(lnRes.jac, iPlusJf);
    xPost = lnRes.y;
    postLayerJacs.push(jPost);
    postActRms.push(lnRes.rms);
  }

  // Backward propagation of unit-norm top loss gradient
  const gInit = Array.from({ length: dJac }, (_, i) => (i % 2 === 0 ? 1 : -1) / Math.sqrt(dJac));
  let gPre = [...gInit];
  let gPost = [...gInit];

  const preGradNorms = Array(depthL).fill(0);
  const postGradNorms = Array(depthL).fill(0);

  function matTransposeVec(M: number[][], v: number[]): number[] {
    const out = Array(M[0].length).fill(0);
    for (let i = 0; i < M.length; i++) {
      for (let j = 0; j < M[0].length; j++) {
        out[j] += M[i][j] * v[i];
      }
    }
    return out;
  }

  for (let l = depthL - 1; l >= 0; l--) {
    gPre = matTransposeVec(preLayerJacs[l], gPre);
    gPost = matTransposeVec(postLayerJacs[l], gPost);
    preGradNorms[l] = Math.sqrt(gPre.reduce((acc, v) => acc + v * v, 0));
    postGradNorms[l] = Math.sqrt(gPost.reduce((acc, v) => acc + v * v, 0));
  }

  const layerTrace: LayerGradientPoint[] = [];
  for (let l = 0; l < depthL; l++) {
    layerTrace.push({
      layer: l + 1,
      preRmsGradNorm: preGradNorms[l],
      postLnGradNorm: postGradNorms[l],
      activeGradNorm: normMode === "pre_rms" ? preGradNorms[l] : postGradNorms[l],
      preRmsActRms: preActRms[l],
      postLnActRms: postActRms[l]
    });
  }

  const preMax = Math.max(...preGradNorms);
  const preMin = Math.max(1e-12, Math.min(...preGradNorms));
  const postMax = Math.max(...postGradNorms);
  const postMin = Math.max(1e-12, Math.min(...postGradNorms));

  const preRmsDistortionRatio = preMax / preMin;
  const postLnDistortionRatio = postMax / postMin;
  const activeDistortionRatio = normMode === "pre_rms" ? preRmsDistortionRatio : postLnDistortionRatio;

  // Parameter-matched SwiGLU (8d/3 gated) vs ReLU MLP (4d) under negative bias shift
  const dModel = 48;
  const reluHiddenDim = 4 * dModel;
  const swigluHiddenDim = Math.round((8 * dModel) / 3);
  const reluParamCount = 2 * dModel * reluHiddenDim;
  const swigluParamCount = 3 * dModel * swigluHiddenDim;

  const batchSize = 64;
  const negBias = -0.75;
  const mlpRng = createSeededRng(709);

  const X = Array.from({ length: batchSize }, () =>
    Array.from({ length: dModel }, () => seededNormal(mlpRng))
  );

  const WReluIn = Array.from({ length: reluHiddenDim }, () =>
    Array.from({ length: dModel }, () => seededNormal(mlpRng) / Math.sqrt(dModel))
  );
  const WReluOut = Array.from({ length: dModel }, () =>
    Array.from({ length: reluHiddenDim }, () => seededNormal(mlpRng) / Math.sqrt(reluHiddenDim))
  );

  const WGate = Array.from({ length: swigluHiddenDim }, () =>
    Array.from({ length: dModel }, () => seededNormal(mlpRng) / Math.sqrt(dModel))
  );
  const WUp = Array.from({ length: swigluHiddenDim }, () =>
    Array.from({ length: dModel }, () => seededNormal(mlpRng) / Math.sqrt(dModel))
  );
  const WDown = Array.from({ length: dModel }, () =>
    Array.from({ length: swigluHiddenDim }, () => seededNormal(mlpRng) / Math.sqrt(swigluHiddenDim))
  );

  let reluZeroActivations = 0;
  let reluOutputNormSum = 0;
  let swigluZeroActivations = 0;
  let swigluOutputNormSum = 0;

  for (let b = 0; b < batchSize; b++) {
    const xb = X[b];

    const hRelu = Array(reluHiddenDim).fill(0);
    for (let j = 0; j < reluHiddenDim; j++) {
      let pre = negBias;
      for (let i = 0; i < dModel; i++) pre += WReluIn[j][i] * xb[i];
      const act = pre > 0 ? pre : 0;
      if (act === 0) reluZeroActivations++;
      hRelu[j] = act;
    }
    let outReluSq = 0;
    for (let i = 0; i < dModel; i++) {
      let o = 0;
      for (let j = 0; j < reluHiddenDim; j++) o += WReluOut[i][j] * hRelu[j];
      outReluSq += o * o;
    }
    reluOutputNormSum += Math.sqrt(outReluSq);

    const hSwiglu = Array(swigluHiddenDim).fill(0);
    for (let j = 0; j < swigluHiddenDim; j++) {
      let gPre = negBias;
      let uPre = 0;
      for (let i = 0; i < dModel; i++) {
        gPre += WGate[j][i] * xb[i];
        uPre += WUp[j][i] * xb[i];
      }
      const sig = 1 / (1 + Math.exp(-gPre));
      const silu = gPre * sig;
      const act = silu * uPre;
      if (Math.abs(act) < 1e-12) swigluZeroActivations++;
      hSwiglu[j] = act;
    }
    let outSwiSq = 0;
    for (let i = 0; i < dModel; i++) {
      let o = 0;
      for (let j = 0; j < swigluHiddenDim; j++) o += WDown[i][j] * hSwiglu[j];
      outSwiSq += o * o;
    }
    swigluOutputNormSum += Math.sqrt(outSwiSq);
  }

  const reluDeadFrac = reluZeroActivations / (batchSize * reluHiddenDim);
  const swigluDeadFrac = swigluZeroActivations / (batchSize * swigluHiddenDim);
  const activeDeadFrac = useSwiGlu ? swigluDeadFrac : reluDeadFrac;

  return {
    layerTrace,
    preRmsDistortionRatio,
    postLnDistortionRatio,
    activeDistortionRatio,
    dModel,
    reluHiddenDim,
    swigluHiddenDim,
    reluParamCount,
    swigluParamCount,
    reluDeadFrac,
    swigluDeadFrac,
    activeDeadFrac,
    reluOutputNorm: reluOutputNormSum / batchSize,
    swigluOutputNorm: swigluOutputNormSum / batchSize
  };
}
