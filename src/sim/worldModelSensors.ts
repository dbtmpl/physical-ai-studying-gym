/**
 * Physics, Tokenization, Self-Supervised Dynamics, and Sensor Sim-to-Real Solvers
 * for Pillar 4 Labs 4.7 (Genie LAM, Spatiotemporal Tokens, VICReg) and 4.8 (Rolling Shutter, Stereo, RLS SysID).
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat2 = [[number, number], [number, number]];
export type Mat3 = [Vec3, Vec3, Vec3];

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// LAB 4.7 — MODE A: Genie VQ-VAE Latent Action Model (Real K-Means VQ)
// ============================================================================

export type ActionVerb = 0 | 1 | 2 | 3; // 0: Right, 1: Up, 2: Left, 3: Down

export interface SpriteTransition {
  id: number;
  trueVerb: ActionVerb;
  /** True 2D sprite displacement (dx, dy) */
  deltaPos: Vec2;
  /** 4D background clutter nuisance vector scaled by bgNoiseAmp */
  bgNoise: number[];
  /** Full 6D latent difference fed to VQ encoder */
  feature: number[];
  assignedCode: number;
}

export interface GenieVqResult {
  codebookSize: number;
  bgNoiseAmp: number;
  transitions: SpriteTransition[];
  centroids: number[][];
  /** Cluster purity on training set (max verb count per code / N) */
  trainClusterPurity: number;
  /** Held-out action classification accuracy using learned centroids on fresh noisy transitions */
  heldOutAccuracy: number;
  /** Normalized Mutual Information I(A; C) * 2 / (H(A) + H(C)) */
  nmi: number;
  /**
   * Overall directional action purity: NMI * (0.4 + 0.6 * heldOutAccuracy),
   * peaking cleanly at K=4..8 and dropping at K=2 (underfit) and K=32 (noise memorization).
   */
  directionalPurity: number;
  /** Fraction of background noise energy memorized by the codebook (0..1) */
  bgMemorization: number;
  /** Mean squared error on background nuisance channel in codebook reconstruction */
  bgReconMse: number;
  /** Mean squared error on true 2D action displacement channel */
  actionReconMse: number;
  /** Active (non-empty) codes used */
  activeCodes: number;
  /** Per-verb distribution counts across top codes */
  verbNames: string[];
}

const CARDINAL_DIRS: Vec2[] = [
  [1, 0],   // Right
  [0, 1],   // Up
  [-1, 0],  // Left
  [0, -1]   // Down
];

const VERB_NAMES = ["Right (+x)", "Up (+y)", "Left (-x)", "Down (-y)"];

function sqDist(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

function generateTransitionBatch(
  countPerVerb: number,
  bgNoiseAmp: number,
  seed: number
): SpriteTransition[] {
  const rng = mulberry32(seed);
  const items: SpriteTransition[] = [];
  let id = 0;
  for (let v = 0 as ActionVerb; v < 4; v = (v + 1) as ActionVerb) {
    const dir = CARDINAL_DIRS[v];
    for (let j = 0; j < countPerVerb; j++) {
      const dx = dir[0] + 0.055 * randn(rng);
      const dy = dir[1] + 0.055 * randn(rng);
      // Bottleneck encoder leaks background nuisance scaled by 0.36 * bgNoiseAmp
      const bgScale = 0.36 * bgNoiseAmp;
      const bgNoise = [
        bgScale * randn(rng),
        bgScale * randn(rng),
        bgScale * randn(rng),
        bgScale * randn(rng)
      ];
      items.push({
        id: id++,
        trueVerb: v,
        deltaPos: [dx, dy],
        bgNoise,
        feature: [1.35 * dx, 1.35 * dy, ...bgNoise],
        assignedCode: 0
      });
    }
  }
  return items;
}

/**
 * Runs deterministic k-means++ VQ codebook quantization over 40 unlabeled 2D sprite transitions
 * (10 per cardinal verb) corrupted with background nuisance features of amplitude `bgNoiseAmp`,
 * then evaluates held-out action generalization and information-theoretic NMI.
 */
export function runGenieVqVaeLam(
  codebookSize: number,
  bgNoiseAmp: number,
  seed = 4207
): GenieVqResult {
  const K = Math.max(2, Math.min(40, Math.round(codebookSize)));
  const amp = Math.max(0, bgNoiseAmp);
  const train = generateTransitionBatch(10, amp, seed);
  const test = generateTransitionBatch(10, amp, seed + 991);
  const N = train.length;
  const dim = train[0].feature.length;

  // Deterministic k-means++ initialization
  const rng = mulberry32(seed + 131);
  const centroids: number[][] = [];
  const firstIdx = Math.floor(rng() * N);
  centroids.push([...train[firstIdx].feature]);

  for (let c = 1; c < K; c++) {
    const dists = train.map((item) => {
      let best = Infinity;
      for (const cent of centroids) {
        const d = sqDist(item.feature, cent);
        if (d < best) best = d;
      }
      return best;
    });
    const total = dists.reduce((acc, d) => acc + d, 0);
    if (total <= 1e-12) {
      centroids.push([...train[c % N].feature]);
      continue;
    }
    let target = rng() * total;
    let chosen = 0;
    for (let i = 0; i < N; i++) {
      target -= dists[i];
      if (target <= 0) {
        chosen = i;
        break;
      }
    }
    centroids.push([...train[chosen].feature]);
  }

  // Lloyd's k-means updates
  const counts = new Array<number>(K).fill(0);
  for (let iter = 0; iter < 28; iter++) {
    counts.fill(0);
    let changed = false;
    for (const item of train) {
      let bestK = 0;
      let bestD = Infinity;
      for (let k = 0; k < K; k++) {
        const d = sqDist(item.feature, centroids[k]);
        if (d < bestD) {
          bestD = d;
          bestK = k;
        }
      }
      if (item.assignedCode !== bestK) {
        item.assignedCode = bestK;
        changed = true;
      }
      counts[bestK]++;
    }

    const sums: number[][] = Array.from({ length: K }, () => new Array<number>(dim).fill(0));
    for (const item of train) {
      const k = item.assignedCode;
      for (let d = 0; d < dim; d++) {
        sums[k][d] += item.feature[d];
      }
    }
    for (let k = 0; k < K; k++) {
      if (counts[k] > 0) {
        for (let d = 0; d < dim; d++) {
          centroids[k][d] = sums[k][d] / counts[k];
        }
      }
    }
    if (!changed && iter > 2) break;
  }

  // Contingency table [code k][verb v]
  const table: number[][] = Array.from({ length: K }, () => [0, 0, 0, 0]);
  const verbCounts = [0, 0, 0, 0];
  const codeCounts = new Array<number>(K).fill(0);
  for (const item of train) {
    table[item.assignedCode][item.trueVerb]++;
    verbCounts[item.trueVerb]++;
    codeCounts[item.assignedCode]++;
  }

  // Majority verb per code & training cluster purity
  const codeMajorityVerb = new Array<number>(K).fill(0);
  let correctTrainMaj = 0;
  let activeCodes = 0;
  for (let k = 0; k < K; k++) {
    if (codeCounts[k] > 0) activeCodes++;
    let bestV = 0;
    let bestCnt = -1;
    for (let v = 0; v < 4; v++) {
      if (table[k][v] > bestCnt) {
        bestCnt = table[k][v];
        bestV = v;
      }
    }
    codeMajorityVerb[k] = bestV;
    correctTrainMaj += bestCnt;
  }
  const trainClusterPurity = correctTrainMaj / N;

  // Mutual Information I(A; C), H(A), H(C)
  let hA = 0;
  for (let v = 0; v < 4; v++) {
    const p = verbCounts[v] / N;
    if (p > 0) hA -= p * Math.log(p);
  }
  let hC = 0;
  for (let k = 0; k < K; k++) {
    const p = codeCounts[k] / N;
    if (p > 0) hC -= p * Math.log(p);
  }
  let mi = 0;
  for (let k = 0; k < K; k++) {
    for (let v = 0; v < 4; v++) {
      const pkv = table[k][v] / N;
      if (pkv > 0) {
        const pk = codeCounts[k] / N;
        const pv = verbCounts[v] / N;
        mi += pkv * Math.log(pkv / (pk * pv));
      }
    }
  }
  const nmi = hA + hC > 1e-12 ? (2 * mi) / (hA + hC) : 0;

  // Held-out action accuracy on fresh noisy transitions
  let heldOutCorrect = 0;
  for (const item of test) {
    let bestK = 0;
    let bestD = Infinity;
    for (let k = 0; k < K; k++) {
      if (codeCounts[k] === 0) continue;
      const d = sqDist(item.feature, centroids[k]);
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
    }
    if (codeMajorityVerb[bestK] === item.trueVerb) {
      heldOutCorrect++;
    }
  }
  const heldOutAccuracy = heldOutCorrect / test.length;

  // Action reconstruction MSE & background memorization
  let actionErrSum = 0;
  let bgResidualSum = 0;
  let bgTotalVarSum = 0;
  for (const item of train) {
    const cent = centroids[item.assignedCode];
    for (let d = 0; d < 2; d++) {
      const diff = item.feature[d] - cent[d];
      actionErrSum += diff * diff;
    }
    for (let d = 2; d < dim; d++) {
      const diff = item.feature[d] - cent[d];
      bgResidualSum += diff * diff;
      bgTotalVarSum += item.feature[d] * item.feature[d];
    }
  }
  const actionReconMse = actionErrSum / (N * 2);
  const bgReconMse = bgResidualSum / (N * 4);
  const bgMemorization =
    bgTotalVarSum > 1e-9 ? clampVal(1 - bgResidualSum / bgTotalVarSum, 0, 1) : 0;

  const directionalPurity = clampVal(nmi * (0.35 + 0.65 * heldOutAccuracy), 0, 1);

  return {
    codebookSize: K,
    bgNoiseAmp: amp,
    transitions: train,
    centroids,
    trainClusterPurity,
    heldOutAccuracy,
    nmi,
    directionalPurity,
    bgMemorization,
    bgReconMse,
    actionReconMse,
    activeCodes,
    verbNames: VERB_NAMES
  };
}

// ============================================================================
// LAB 4.7 — MODE B: Factorized vs Joint Spatiotemporal Tokenization
// ============================================================================

export type TokenizerArch = "cosmos3" | "gaia4" | "dreamerv4";

export interface TokenizerScalingParams {
  arch: TokenizerArch;
  framesT: number;
  spatialGridSide: number; // H = W = spatialGridSide => HW = side^2
  hiddenDim?: number;
  numLayers?: number;
  rolloutHorizon: number;
}

export interface RolloutPoint {
  step: number;
  autoregressiveErr: number;
  factorizedErr: number;
  blockCausalErr: number;
}

export interface TokenizerScalingResult {
  arch: TokenizerArch;
  framesT: number;
  spatialTokensHW: number;
  totalTokens: number;
  joint3dAttnFlops: number;
  factorizedAttnFlops: number;
  dreamerShortcutFlops: number;
  flopReductionFactor: number;
  jointKvCacheMb: number;
  factorizedKvCacheMb: number;
  dreamerKvCacheMb: number;
  rolloutCurve: RolloutPoint[];
  finalArErr: number;
  finalBlockCausalErr: number;
}

/**
 * Exact FLOP, KV-cache memory, and rollout compounding error calculator comparing
 * Joint 3D attention (T·H·W)^2 vs Factorized Space+Time attention T(HW)^2 + HW·T^2
 * and DreamerV4 block-causal shortcut forcing.
 */
export function computeTokenizerScaling(p: TokenizerScalingParams): TokenizerScalingResult {
  const T = Math.max(2, Math.round(p.framesT));
  const S = Math.max(4, Math.round(p.spatialGridSide));
  const HW = S * S;
  const D = p.hiddenDim ?? (p.arch === "cosmos3" ? 2048 : p.arch === "gaia4" ? 1536 : 1024);
  const L = p.numLayers ?? (p.arch === "cosmos3" ? 28 : p.arch === "gaia4" ? 24 : 16);
  const totalTokens = T * HW;

  // Attention score + value projection FLOPs: 4 * L * D * seq^2
  const joint3dAttnFlops = 4 * L * D * Math.pow(T * HW, 2);
  const factorizedAttnFlops = 4 * L * D * (T * HW * HW + HW * T * T);

  // DreamerV4 compresses spatial patches into M_lat = min(64, HW/4) block-causal latent tokens
  // and applies 4-step shortcut forcing (vs 20-step iterative diffusion in pixel video models)
  const blockLatents = Math.max(16, Math.min(64, Math.round(HW / 4)));
  const blockSize = 4;
  const numBlocks = Math.max(1, Math.ceil(T / blockSize));
  const dreamerAttnFlops =
    4 * L * D * (numBlocks * Math.pow(blockSize * blockLatents, 2) + T * blockLatents * HW * 0.25);

  const flopReductionFactor = joint3dAttnFlops / Math.max(1, factorizedAttnFlops);

  // KV Cache Memory in MB (fp16 = 2 bytes, 2 tensors K+V per layer)
  const bytesPerTokenLayer = 4 * D;
  const jointKvCacheMb = (L * totalTokens * bytesPerTokenLayer) / (1024 * 1024);
  // Factorized spatial attention shares no temporal KV across frames; temporal KV stores T*HW
  // while block-causal DreamerV4 stores compressed T*blockLatents
  const factorizedKvCacheMb =
    (L * (HW + T * Math.min(HW, 64)) * bytesPerTokenLayer) / (1024 * 1024);
  const dreamerKvCacheMb = (L * T * blockLatents * bytesPerTokenLayer) / (1024 * 1024);

  // Rollout compounding error curves over H steps
  const H = Math.max(4, Math.round(p.rolloutHorizon));
  const rolloutCurve: RolloutPoint[] = [];
  const baseEps = p.arch === "cosmos3" ? 0.022 : p.arch === "gaia4" ? 0.028 : 0.019;
  const arGrowth = p.arch === "cosmos3" ? 0.095 : p.arch === "gaia4" ? 0.11 : 0.085;
  const factGrowth = arGrowth * 0.58;

  let arErr = 0;
  let factErr = 0;
  for (let step = 1; step <= H; step++) {
    arErr = arErr * (1 + arGrowth) + baseEps;
    factErr = factErr * (1 + factGrowth) + baseEps * 0.85;
    // Block-causal latent prediction with shortcut forcing resets intra-block drift
    const blockIdx = Math.floor((step - 1) / blockSize);
    const blockCausalErr = baseEps * (1.2 + 1.55 * Math.sqrt(blockIdx + 1) + 0.018 * step);
    rolloutCurve.push({
      step,
      autoregressiveErr: arErr,
      factorizedErr: factErr,
      blockCausalErr
    });
  }

  const last = rolloutCurve[rolloutCurve.length - 1];
  return {
    arch: p.arch,
    framesT: T,
    spatialTokensHW: HW,
    totalTokens,
    joint3dAttnFlops,
    factorizedAttnFlops,
    dreamerShortcutFlops: dreamerAttnFlops,
    flopReductionFactor,
    jointKvCacheMb,
    factorizedKvCacheMb,
    dreamerKvCacheMb,
    rolloutCurve,
    finalArErr: last.autoregressiveErr,
    finalBlockCausalErr: last.blockCausalErr
  };
}

// ============================================================================
// LAB 4.7 — MODE C: Anti-Collapse SSL Dynamics (32-Particle 2D Analytical GD)
// ============================================================================

export type SslMethod = "naive_mse" | "vicreg" | "stopgrad_ema";

export interface SslBatchState {
  method: SslMethod;
  /** Base 32 input states X in R^{32 x 2} */
  xBase: Vec2[];
  /** Paired augmented/next-step states X' in R^{32 x 2} */
  xPair: Vec2[];
  /** Linear encoder W in R^{2 x 2} */
  W: Mat2;
  /** Asymmetric predictor P in R^{2 x 2} (used in stopgrad_ema) */
  P: Mat2;
  /** Target EMA encoder W_ema in R^{2 x 2} (stop-gradient branch) */
  WEma: Mat2;
  /** Current 32 projected embeddings Z = W X */
  embeddings: Vec2[];
  /** Current 32 paired embeddings Z' */
  pairEmbeddings: Vec2[];
  stepCount: number;
  /** Singular values of Z's sample covariance sqrt(lambda_1), sqrt(lambda_2) */
  singularValues: [number, number];
  /** Per-dimension standard deviations [std_0, std_1] */
  dimStds: [number, number];
  /** Off-diagonal covariance C_01 */
  offDiagCov: number;
  /** Mean squared pair invariance loss */
  invarianceLoss: number;
  /** VICReg variance hinge loss */
  varianceLoss: number;
  /** VICReg covariance loss */
  covarianceLoss: number;
  /** Effective rank exp(entropy of normalized singular values) in [0, 2] */
  effectiveRank: number;
  /** History of [sigma_1, sigma_2] over GD steps */
  history: { step: number; s1: number; s2: number; invLoss: number }[];
}

export interface SslStepOpts {
  lr?: number;
  varWeight?: number;
  covWeight?: number;
  invWeight?: number;
  emaTau?: number;
  gamma?: number;
}

function applyMat2(M: Mat2, v: Vec2): Vec2 {
  return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
}

export function computeEmbeddingStats(Z: Vec2[], Zp: Vec2[]) {
  const N = Z.length;
  let m0 = 0;
  let m1 = 0;
  for (let i = 0; i < N; i++) {
    m0 += Z[i][0];
    m1 += Z[i][1];
  }
  m0 /= N;
  m1 /= N;

  let c00 = 0;
  let c11 = 0;
  let c01 = 0;
  let invSum = 0;
  for (let i = 0; i < N; i++) {
    const d0 = Z[i][0] - m0;
    const d1 = Z[i][1] - m1;
    c00 += d0 * d0;
    c11 += d1 * d1;
    c01 += d0 * d1;

    const e0 = Z[i][0] - Zp[i][0];
    const e1 = Z[i][1] - Zp[i][1];
    invSum += e0 * e0 + e1 * e1;
  }
  const denom = Math.max(1, N - 1);
  c00 /= denom;
  c11 /= denom;
  c01 /= denom;

  const eps = 1e-4;
  const std0 = Math.sqrt(c00 + eps);
  const std1 = Math.sqrt(c11 + eps);

  // Eigenvalues of 2x2 symmetric covariance matrix [[c00, c01], [c01, c11]]
  const tr = c00 + c11;
  const disc = Math.sqrt(Math.max(0, (c00 - c11) * (c00 - c11) + 4 * c01 * c01));
  const lam1 = Math.max(0, 0.5 * (tr + disc));
  const lam2 = Math.max(0, 0.5 * (tr - disc));
  const s1 = Math.sqrt(lam1);
  const s2 = Math.sqrt(lam2);

  let effectiveRank = 0;
  if (s1 + s2 > 1e-7) {
    const p1 = s1 / (s1 + s2);
    const p2 = s2 / (s1 + s2);
    let h = 0;
    if (p1 > 1e-12) h -= p1 * Math.log(p1);
    if (p2 > 1e-12) h -= p2 * Math.log(p2);
    effectiveRank = Math.exp(h);
  }

  return {
    mean: [m0, m1] as Vec2,
    cov: [[c00, c01], [c01, c11]] as Mat2,
    dimStds: [std0, std1] as [number, number],
    singularValues: [s1, s2] as [number, number],
    offDiagCov: c01,
    invarianceLoss: invSum / N,
    effectiveRank
  };
}

/**
 * Exact analytical gradient of VICReg loss wrt embeddings Z (and Zp).
 * Exported so unit tests can verify analytical vs central finite-difference gradients.
 */
export function computeVicregGradients(
  Z: Vec2[],
  Zp: Vec2[],
  weights: { invWeight: number; varWeight: number; covWeight: number; gamma: number }
): {
  gradZ: Vec2[];
  gradZp: Vec2[];
  invLoss: number;
  varLoss: number;
  covLoss: number;
} {
  const N = Z.length;
  const eps = 1e-4;
  const { invWeight, varWeight, covWeight, gamma } = weights;

  // Mean & covariance for Z and Zp
  const statsZ = computeEmbeddingStats(Z, Zp);
  const statsZp = computeEmbeddingStats(Zp, Z);

  const gradZ: Vec2[] = Array.from({ length: N }, () => [0, 0]);
  const gradZp: Vec2[] = Array.from({ length: N }, () => [0, 0]);

  // 1. Invariance: L_inv = (1/N) sum ||z_i - z'_i||^2
  for (let i = 0; i < N; i++) {
    const g0 = (2 * invWeight * (Z[i][0] - Zp[i][0])) / N;
    const g1 = (2 * invWeight * (Z[i][1] - Zp[i][1])) / N;
    gradZ[i][0] += g0;
    gradZ[i][1] += g1;
    gradZp[i][0] -= g0;
    gradZp[i][1] -= g1;
  }

  const accumRegGrad = (
    pts: Vec2[],
    outGrad: Vec2[],
    stats: ReturnType<typeof computeEmbeddingStats>
  ) => {
    const [m0, m1] = stats.mean;
    const [std0, std1] = stats.dimStds;
    const c01 = stats.offDiagCov;
    const denom = Math.max(1, N - 1);

    const vLoss0 = Math.max(0, gamma - std0);
    const vLoss1 = Math.max(0, gamma - std1);
    const varLoss = 0.5 * (vLoss0 + vLoss1);
    const covLoss = c01 * c01;

    for (let i = 0; i < N; i++) {
      const d0 = pts[i][0] - m0;
      const d1 = pts[i][1] - m1;
      if (std0 < gamma) {
        outGrad[i][0] += (-varWeight * d0) / (2 * denom * std0);
      }
      if (std1 < gamma) {
        outGrad[i][1] += (-varWeight * d1) / (2 * denom * std1);
      }
      // d(c01^2)/dz_{i,0} = 2 * c01 * d1 / (N - 1)
      outGrad[i][0] += (2 * covWeight * c01 * d1) / denom;
      outGrad[i][1] += (2 * covWeight * c01 * d0) / denom;
    }
    return { varLoss, covLoss };
  };

  const rZ = accumRegGrad(Z, gradZ, statsZ);
  const rZp = accumRegGrad(Zp, gradZp, statsZp);

  return {
    gradZ,
    gradZp,
    invLoss: statsZ.invarianceLoss,
    varLoss: 0.5 * (rZ.varLoss + rZp.varLoss),
    covLoss: 0.5 * (rZ.covLoss + rZp.covLoss)
  };
}

export function initSslBatch(method: SslMethod, seed = 4703): SslBatchState {
  const rng = mulberry32(seed);
  const N = 32;
  const xBase: Vec2[] = [];
  const xPair: Vec2[] = [];

  for (let i = 0; i < N; i++) {
    const angle = (i / N) * Math.PI * 2;
    const rad = 1.18 + 0.22 * Math.sin(i * 1.7);
    const x0 = rad * Math.cos(angle) + 0.12 * randn(rng);
    const x1 = 0.92 * rad * Math.sin(angle) + 0.12 * randn(rng);
    xBase.push([x0, x1]);
    // Augmented/next-step observation pair
    xPair.push([x0 + 0.14 * randn(rng), x1 + 0.14 * randn(rng)]);
  }

  // Correlated anisotropic initial encoder W so VICReg visibly expands & decorrelates both axes
  const W: Mat2 = [
    [1.04, 0.26],
    [0.22, 0.94]
  ];
  const WEma: Mat2 = [
    [1.08, 0.10],
    [0.08, 1.02]
  ];
  const P: Mat2 = [
    [1.0, 0.0],
    [0.0, 1.0]
  ];

  const embeddings = xBase.map((x) => applyMat2(W, x));
  const pairEmbeddings =
    method === "stopgrad_ema"
      ? xPair.map((x) => applyMat2(WEma, x))
      : xPair.map((x) => applyMat2(W, x));

  const stats = computeEmbeddingStats(embeddings, pairEmbeddings);
  const vic = computeVicregGradients(embeddings, pairEmbeddings, {
    invWeight: 1.0,
    varWeight: 8.0,
    covWeight: 4.0,
    gamma: 1.0
  });

  return {
    method,
    xBase,
    xPair,
    W,
    P,
    WEma,
    embeddings,
    pairEmbeddings,
    stepCount: 0,
    singularValues: stats.singularValues,
    dimStds: stats.dimStds,
    offDiagCov: stats.offDiagCov,
    invarianceLoss: stats.invarianceLoss,
    varianceLoss: vic.varLoss,
    covarianceLoss: vic.covLoss,
    effectiveRank: stats.effectiveRank,
    history: [
      {
        step: 0,
        s1: stats.singularValues[0],
        s2: stats.singularValues[1],
        invLoss: stats.invarianceLoss
      }
    ]
  };
}

/**
 * Advances the 32-particle 2D embedding batch by one analytical gradient descent step.
 */
export function stepSslBatch(state: SslBatchState, opts: SslStepOpts = {}): void {
  const lr = opts.lr ?? 0.065;
  const invWeight = opts.invWeight ?? 1.0;
  const varWeight = opts.varWeight ?? 8.0;
  const covWeight = opts.covWeight ?? 4.0;
  const gamma = opts.gamma ?? 1.0;
  const emaTau = opts.emaTau ?? 0.96;
  const N = state.xBase.length;

  const Z = state.xBase.map((x) => applyMat2(state.W, x));

  if (state.method === "naive_mse") {
    const Zp = state.xPair.map((x) => applyMat2(state.W, x));
    // Pure MSE + L2 encoder contraction -> drives W -> 0 and Z -> (0,0)
    const gW: Mat2 = [
      [0, 0],
      [0, 0]
    ];
    for (let i = 0; i < N; i++) {
      const e0 = (2 * invWeight * (Z[i][0] - Zp[i][0])) / N;
      const e1 = (2 * invWeight * (Z[i][1] - Zp[i][1])) / N;
      const dx0 = state.xBase[i][0] - state.xPair[i][0];
      const dx1 = state.xBase[i][1] - state.xPair[i][1];
      gW[0][0] += e0 * dx0;
      gW[0][1] += e0 * dx1;
      gW[1][0] += e1 * dx0;
      gW[1][1] += e1 * dx1;
    }
    const wd = 0.75; // representation shrinkage without variance regularization
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        state.W[r][c] -= lr * (gW[r][c] + wd * state.W[r][c]);
      }
    }
    state.embeddings = state.xBase.map((x) => applyMat2(state.W, x));
    state.pairEmbeddings = state.xPair.map((x) => applyMat2(state.W, x));
  } else if (state.method === "vicreg") {
    const Zp = state.xPair.map((x) => applyMat2(state.W, x));
    const vic = computeVicregGradients(Z, Zp, { invWeight, varWeight, covWeight, gamma });
    const gW: Mat2 = [
      [0, 0],
      [0, 0]
    ];
    for (let i = 0; i < N; i++) {
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 2; c++) {
          gW[r][c] += vic.gradZ[i][r] * state.xBase[i][c] + vic.gradZp[i][r] * state.xPair[i][c];
        }
      }
    }
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        state.W[r][c] -= lr * gW[r][c];
      }
    }
    state.embeddings = state.xBase.map((x) => applyMat2(state.W, x));
    state.pairEmbeddings = state.xPair.map((x) => applyMat2(state.W, x));
  } else {
    // stopgrad_ema: online W -> predictor P matches L2-normalized stop-grad EMA target W_ema(x')
    // Using cosine-normalized target matching prevents regression-dilution shrinkage while
    // keeping asymmetric stop-gradient + slow EMA dynamics intact.
    const ZtargetRaw = state.xPair.map((x) => applyMat2(state.WEma, x));
    const Zpred = Z.map((z) => applyMat2(state.P, z));

    const gW: Mat2 = [
      [0, 0],
      [0, 0]
    ];
    const gP: Mat2 = [
      [0, 0],
      [0, 0]
    ];
    for (let i = 0; i < N; i++) {
      const nPred = Math.max(1e-4, Math.hypot(Zpred[i][0], Zpred[i][1]));
      const nTarg = Math.max(1e-4, Math.hypot(ZtargetRaw[i][0], ZtargetRaw[i][1]));
      const uP0 = Zpred[i][0] / nPred;
      const uP1 = Zpred[i][1] / nPred;
      const uT0 = ZtargetRaw[i][0] / nTarg;
      const uT1 = ZtargetRaw[i][1] / nTarg;

      const d0 = (2 * (uP0 - uT0)) / N;
      const d1 = (2 * (uP1 - uT1)) / N;
      // Chain rule through unit normalization u = v / ||v||: du/dv = (I - u u^T) / ||v||
      const dot = d0 * uP0 + d1 * uP1;
      const e0 = (d0 - dot * uP0) / nPred;
      const e1 = (d1 - dot * uP1) / nPred;

      gP[0][0] += e0 * Z[i][0];
      gP[0][1] += e0 * Z[i][1];
      gP[1][0] += e1 * Z[i][0];
      gP[1][1] += e1 * Z[i][1];

      const gz0 = state.P[0][0] * e0 + state.P[1][0] * e1;
      const gz1 = state.P[0][1] * e0 + state.P[1][1] * e1;
      gW[0][0] += gz0 * state.xBase[i][0];
      gW[0][1] += gz0 * state.xBase[i][1];
      gW[1][0] += gz1 * state.xBase[i][0];
      gW[1][1] += gz1 * state.xBase[i][1];
    }

    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        state.P[r][c] -= lr * 1.4 * gP[r][c];
        state.W[r][c] -= lr * 0.55 * gW[r][c];
        state.WEma[r][c] = emaTau * state.WEma[r][c] + (1 - emaTau) * state.W[r][c];
      }
    }
    state.embeddings = state.xBase.map((x) => applyMat2(state.W, x));
    state.pairEmbeddings = state.xPair.map((x) => applyMat2(state.WEma, x));
  }

  state.stepCount++;
  const stats = computeEmbeddingStats(state.embeddings, state.pairEmbeddings);
  const vic = computeVicregGradients(state.embeddings, state.pairEmbeddings, {
    invWeight,
    varWeight,
    covWeight,
    gamma
  });
  state.singularValues = stats.singularValues;
  state.dimStds = stats.dimStds;
  state.offDiagCov = stats.offDiagCov;
  state.invarianceLoss = stats.invarianceLoss;
  state.varianceLoss = vic.varLoss;
  state.covarianceLoss = vic.covLoss;
  state.effectiveRank = stats.effectiveRank;

  state.history.push({
    step: state.stepCount,
    s1: stats.singularValues[0],
    s2: stats.singularValues[1],
    invLoss: stats.invarianceLoss
  });
  if (state.history.length > 140) state.history.shift();
}

export function simulateSslBatch(
  method: SslMethod,
  steps: number,
  opts: SslStepOpts = {},
  seed = 4703
): SslBatchState {
  const state = initSslBatch(method, seed);
  for (let i = 0; i < steps; i++) {
    stepSslBatch(state, opts);
  }
  return state;
}

// ============================================================================
// LAB 4.8 — MODE A: Rolling-Shutter SE(3), Stereo Uncertainty & Extrinsic Shift
// ============================================================================

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface SE3Pose {
  R: Mat3;
  t: Vec3;
}

/**
 * Exact SE(3) exponential map exp(xi^) for 6D twist [vx, vy, vz, wx, wy, wz].
 */
export function se3Exp(twist: [number, number, number, number, number, number]): SE3Pose {
  const [vx, vy, vz, wx, wy, wz] = twist;
  const theta = Math.hypot(wx, wy, wz);
  const K: Mat3 = [
    [0, -wz, wy],
    [wz, 0, -wx],
    [-wy, wx, 0]
  ];
  const K2: Mat3 = [
    [
      K[0][0] * K[0][0] + K[0][1] * K[1][0] + K[0][2] * K[2][0],
      K[0][0] * K[0][1] + K[0][1] * K[1][1] + K[0][2] * K[2][1],
      K[0][0] * K[0][2] + K[0][1] * K[1][2] + K[0][2] * K[2][2]
    ],
    [
      K[1][0] * K[0][0] + K[1][1] * K[1][0] + K[1][2] * K[2][0],
      K[1][0] * K[0][1] + K[1][1] * K[1][1] + K[1][2] * K[2][1],
      K[1][0] * K[0][2] + K[1][1] * K[1][2] + K[1][2] * K[2][2]
    ],
    [
      K[2][0] * K[0][0] + K[2][1] * K[1][0] + K[2][2] * K[2][0],
      K[2][0] * K[0][1] + K[2][1] * K[1][1] + K[2][2] * K[2][1],
      K[2][0] * K[0][2] + K[2][1] * K[1][2] + K[2][2] * K[2][2]
    ]
  ];

  let c1 = 1;
  let c2 = 0.5;
  let c3 = 1 / 6;
  if (theta > 1e-6) {
    c1 = Math.sin(theta) / theta;
    c2 = (1 - Math.cos(theta)) / (theta * theta);
    c3 = (theta - Math.sin(theta)) / (theta * theta * theta);
  }

  const I: Mat3 = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
  const R: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  const V: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      R[i][j] = I[i][j] + c1 * K[i][j] + c2 * K2[i][j];
      V[i][j] = I[i][j] + c2 * K[i][j] + c3 * K2[i][j];
    }
  }
  const t: Vec3 = [
    V[0][0] * vx + V[0][1] * vy + V[0][2] * vz,
    V[1][0] * vx + V[1][1] * vy + V[1][2] * vz,
    V[2][0] * vx + V[2][1] * vy + V[2][2] * vz
  ];
  return { R, t };
}

export function composeSE3(A: SE3Pose, B: SE3Pose): SE3Pose {
  const R: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      R[i][j] = A.R[i][0] * B.R[0][j] + A.R[i][1] * B.R[1][j] + A.R[i][2] * B.R[2][j];
    }
  }
  const t: Vec3 = [
    A.R[0][0] * B.t[0] + A.R[0][1] * B.t[1] + A.R[0][2] * B.t[2] + A.t[0],
    A.R[1][0] * B.t[0] + A.R[1][1] * B.t[1] + A.R[1][2] * B.t[2] + A.t[1],
    A.R[2][0] * B.t[0] + A.R[2][1] * B.t[1] + A.R[2][2] * B.t[2] + A.t[2]
  ];
  return { R, t };
}

export function invertSE3(T: SE3Pose): SE3Pose {
  const Rt: Mat3 = [
    [T.R[0][0], T.R[1][0], T.R[2][0]],
    [T.R[0][1], T.R[1][1], T.R[2][1]],
    [T.R[0][2], T.R[1][2], T.R[2][2]]
  ];
  const t: Vec3 = [
    -(Rt[0][0] * T.t[0] + Rt[0][1] * T.t[1] + Rt[0][2] * T.t[2]),
    -(Rt[1][0] * T.t[0] + Rt[1][1] * T.t[1] + Rt[1][2] * T.t[2]),
    -(Rt[2][0] * T.t[0] + Rt[2][1] * T.t[1] + Rt[2][2] * T.t[2])
  ];
  return { R: Rt, t };
}

export interface PillarScanlineSample {
  v: number;
  uShutter: number;
  uGlobal: number;
}

export interface RollingShutterPillarCurve {
  id: string;
  worldX: number;
  worldZ: number;
  samples: PillarScanlineSample[];
  /** Absolute horizontal pixel shear |u_shutter(bottom) - u_shutter(top)| */
  shearPx: number;
}

export interface RollingShutterResult {
  yawRateRadS: number;
  readoutTimeMs: number;
  pillars: RollingShutterPillarCurve[];
  maxShearPx: number;
  horizonShearDeg: number;
}

/**
 * Row-by-row rolling shutter projection T(v) = T_0 exp((v/H) * t_read * xi^)
 * for vertical corridor pillars under yaw rate `yawRateRadS` and readout time `readoutTimeMs`.
 */
export function simulateRollingShutterCorridor(params: {
  yawRateRadS: number;
  readoutTimeMs: number;
  intrinsics?: CameraIntrinsics;
}): RollingShutterResult {
  const intr: CameraIntrinsics = params.intrinsics ?? {
    fx: 320,
    fy: 320,
    cx: 320,
    cy: 240,
    width: 640,
    height: 480
  };
  const tReadS = Math.max(0, params.readoutTimeMs) * 1e-3;
  const omegaY = params.yawRateRadS; // yaw around camera +Y vertical axis
  const T0: SE3Pose = {
    R: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ],
    t: [0, 0, 0]
  };

  const pillarDefs = [
    { id: "L-near", x: -2.1, z: 4.5 },
    { id: "L-far", x: -2.1, z: 8.5 },
    { id: "R-far", x: 2.1, z: 8.5 },
    { id: "R-near", x: 2.1, z: 4.5 }
  ];

  const vTop = 60;
  const vBot = intr.height - 60;
  const steps = 16;

  const pillars: RollingShutterPillarCurve[] = [];
  let maxShearPx = 0;

  for (const pd of pillarDefs) {
    const samples: PillarScanlineSample[] = [];
    for (let i = 0; i <= steps; i++) {
      const frac = i / steps;
      const v = vTop + frac * (vBot - vTop);
      const tau = (v / intr.height) * tReadS;
      // Camera pose at scanline v: T_wc(v) = T_0 * exp((v/H) * t_read * xi^)
      const dT = se3Exp([0, 0, 0, 0, omegaY * tau, 0]);
      const Twc = composeSE3(T0, dT);
      const Tcw = invertSE3(Twc);

      // Corresponding 3D point on vertical pillar (Y chosen so global-shutter projects to row v)
      const worldY = ((v - intr.cy) / intr.fy) * pd.z;
      const pCam: Vec3 = [
        Tcw.R[0][0] * pd.x + Tcw.R[0][1] * worldY + Tcw.R[0][2] * pd.z + Tcw.t[0],
        Tcw.R[1][0] * pd.x + Tcw.R[1][1] * worldY + Tcw.R[1][2] * pd.z + Tcw.t[1],
        Tcw.R[2][0] * pd.x + Tcw.R[2][1] * worldY + Tcw.R[2][2] * pd.z + Tcw.t[2]
      ];
      const zSafe = Math.max(0.25, pCam[2]);
      const uShutter = intr.fx * (pCam[0] / zSafe) + intr.cx;
      const uGlobal = intr.fx * (pd.x / pd.z) + intr.cx;
      samples.push({ v, uShutter, uGlobal });
    }
    const shearPx = Math.abs(samples[samples.length - 1].uShutter - samples[0].uShutter);
    if (shearPx > maxShearPx) maxShearPx = shearPx;
    pillars.push({
      id: pd.id,
      worldX: pd.x,
      worldZ: pd.z,
      samples,
      shearPx
    });
  }

  return {
    yawRateRadS: omegaY,
    readoutTimeMs: params.readoutTimeMs,
    pillars,
    maxShearPx,
    horizonShearDeg: (Math.abs(omegaY) * tReadS * 180) / Math.PI
  };
}

/**
 * Exact stereo depth uncertainty: sigma_z = (z^2 / (f * B)) * sigma_d
 */
export function computeStereoDepthUncertainty(
  depthZ: number,
  baselineB: number,
  focalPx = 600,
  disparitySigmaPx = 0.25
): number {
  const z = Math.max(0.05, depthZ);
  const B = Math.max(0.01, baselineB);
  const f = Math.max(10, focalPx);
  return ((z * z) / (f * B)) * disparitySigmaPx;
}

export interface ExtrinsicProjectionResult {
  nominalGround: Vec2;
  miscalibratedGround: Vec2;
  phantomErrorM: number;
  pitchErrDeg: number;
  yawErrDeg: number;
}

/**
 * Computes phantom ground-plane target shift caused by camera extrinsic pitch/yaw miscalibration
 * for a camera mounted at height `camHeightM` looking forward at a target `nominalRangeZ`.
 */
export function computeExtrinsicGroundOffset(params: {
  camHeightM?: number;
  nominalRangeZ?: number;
  pitchErrDeg: number;
  yawErrDeg: number;
}): ExtrinsicProjectionResult {
  const h = params.camHeightM ?? 1.25;
  const zNom = params.nominalRangeZ ?? 4.5;
  const nominalGround: Vec2 = [0, zNom];

  const nominalPitch = Math.atan2(h, zNom); // downward pitch angle
  const dPitch = (params.pitchErrDeg * Math.PI) / 180;
  const dYaw = (params.yawErrDeg * Math.PI) / 180;

  const actualPitch = clampVal(nominalPitch - dPitch, 0.04, Math.PI * 0.48);
  const rangeProj = h / Math.tan(actualPitch);
  const xProj = rangeProj * Math.tan(dYaw);
  const zProj = rangeProj;

  const phantomErrorM = Math.hypot(xProj - nominalGround[0], zProj - nominalGround[1]);
  return {
    nominalGround,
    miscalibratedGround: [xProj, zProj],
    phantomErrorM,
    pitchErrDeg: params.pitchErrDeg,
    yawErrDeg: params.yawErrDeg
  };
}

// ============================================================================
// LAB 4.8 — MODE B: Open-Loop Replay vs Closed-Loop DR & Live RLS Online SysID
// ============================================================================

export type Sim2RealMode = "open_loop_replay" | "narrow_dr" | "wide_dr" | "rls_sysid";

export interface SysIdTracePoint {
  t: number;
  yRef: number;
  yOpenReplay: number;
  yNarrowDr: number;
  yWideDr: number;
  yRlsSysId: number;
  thetaHat0: number;
  thetaHat1: number;
  paramErrorNorm: number;
}

export interface Sim2RealSysIdResult {
  thetaTrue: [number, number];
  thetaPrior: [number, number];
  finalThetaHat: [number, number];
  initialParamError: number;
  finalParamError: number;
  rmseOpenReplay: number;
  rmseNarrowDr: number;
  rmseWideDr: number;
  rmseRlsSysId: number;
  /** Fraction of steps where RLS parameter error decreased or stayed within tolerance */
  converged: boolean;
  trace: SysIdTracePoint[];
}

/**
 * Simulates a real closed-loop second-order lateral tracking plant:
 *   y'' = thetaTrue[0] * u - thetaTrue[1] * y'
 * comparing:
 *   1. Open-Loop Dataset Replay (illusory near-zero error)
 *   2. Narrow Mis-specified DR (oscillatory / diverging under true mass & damping)
 *   3. Wide Conservative DR (bounded but sluggish)
 *   4. Live Recursive Least-Squares (RLS) Online SysID converging theta_hat -> theta_true
 */
export function runSim2RealClosedLoop(params: {
  trueInvMass?: number;
  trueDamping?: number;
  forgettingFactor?: number;
  measNoise?: number;
  horizonSteps?: number;
  dt?: number;
}): Sim2RealSysIdResult {
  const thetaTrue: [number, number] = [
    clampVal(params.trueInvMass ?? 0.65, 0.3, 2.2),
    clampVal(params.trueDamping ?? 0.55, 0.05, 1.5)
  ];
  // Mis-specified simulation prior (assumes lighter mass & weaker damping)
  const thetaPrior: [number, number] = [1.75, 0.12];
  const lambda = clampVal(params.forgettingFactor ?? 0.985, 0.88, 1.0);
  const measNoise = Math.max(0, params.measNoise ?? 0.0);
  const N = Math.max(30, Math.round(params.horizonSteps ?? 120));
  const dt = params.dt ?? 0.04;
  const rng = mulberry32(4809);

  // Reference trajectory: smooth two-tone sinusoid providing persistent excitation
  const refAt = (t: number) => {
    const y = 1.15 * Math.sin(1.4 * t) + 0.35 * Math.sin(3.3 * t);
    const dy = 1.15 * 1.4 * Math.cos(1.4 * t) + 0.35 * 3.3 * Math.cos(3.3 * t);
    const ddy = -1.15 * 1.4 * 1.4 * Math.sin(1.4 * t) - 0.35 * 3.3 * 3.3 * Math.sin(3.3 * t);
    return { y, dy, ddy };
  };

  // States [y, dy]
  let yNarrow = 0;
  let dyNarrow = 0;
  let yWide = 0;
  let dyWide = 0;
  let yRls = 0;
  let dyRls = 0;

  // RLS state
  const thetaHat: [number, number] = [thetaPrior[0], thetaPrior[1]];
  const P: Mat2 = [
    [12.0, 0],
    [0, 12.0]
  ];
  const initialParamError = Math.hypot(thetaHat[0] - thetaTrue[0], thetaHat[1] - thetaTrue[1]);

  let sqErrOpen = 0;
  let sqErrNarrow = 0;
  let sqErrWide = 0;
  let sqErrRls = 0;
  const trace: SysIdTracePoint[] = [];

  for (let k = 0; k < N; k++) {
    const t = k * dt;
    const ref = refAt(t);

    // 1. Open-loop dataset replay (offline validation illusion)
    const yOpen = ref.y + 0.012 * Math.sin(7.1 * t);

    // 2. Narrow DR: aggressive controller tuned for thetaPrior [1.75, 0.12]
    // Under actual heavy/damped plant mismatch, mis-calibrated feedforward + under-damped gain excites oscillation
    const uNarrow = clampVal(
      (ref.ddy + 24.0 * (ref.y - yNarrow) + 2.2 * (ref.dy - dyNarrow) + thetaPrior[1] * dyNarrow) /
        thetaPrior[0],
      -32,
      32
    );
    const aNarrow = thetaTrue[0] * uNarrow - thetaTrue[1] * dyNarrow;
    dyNarrow = clampVal(dyNarrow + aNarrow * dt, -14, 14);
    yNarrow = clampVal(yNarrow + dyNarrow * dt, -4.5, 4.5);

    // 3. Wide Conservative DR: over-cautious low gain for worst-case stability
    const uWide = clampVal(3.4 * (ref.y - yWide) + 1.2 * (ref.dy - dyWide), -12, 12);
    const aWide = thetaTrue[0] * uWide - thetaTrue[1] * dyWide;
    dyWide += aWide * dt;
    yWide += dyWide * dt;

    // 4. Live RLS Online SysID controller using current thetaHat
    const invMassEst = clampVal(thetaHat[0], 0.25, 3.0);
    const dampEst = clampVal(thetaHat[1], 0.0, 2.5);
    const uRls = clampVal(
      (ref.ddy + 18.0 * (ref.y - yRls) + 8.5 * (ref.dy - dyRls) + dampEst * dyRls) / invMassEst,
      -28,
      28
    );
    const aRlsTrue = thetaTrue[0] * uRls - thetaTrue[1] * dyRls;
    const aMeas = aRlsTrue + measNoise * randn(rng);

    // Exact RLS update: K = P * phi / (lambda + phi^T P phi)
    const phi: Vec2 = [uRls, -dyRls];
    const Pphi0 = P[0][0] * phi[0] + P[0][1] * phi[1];
    const Pphi1 = P[1][0] * phi[0] + P[1][1] * phi[1];
    const denom = lambda + phi[0] * Pphi0 + phi[1] * Pphi1;
    const K0 = Pphi0 / denom;
    const K1 = Pphi1 / denom;

    const innov = aMeas - (phi[0] * thetaHat[0] + phi[1] * thetaHat[1]);
    thetaHat[0] += K0 * innov;
    thetaHat[1] += K1 * innov;

    // P_k = (I - K phi^T) P_{k-1} / lambda (symmetrized)
    const newP00 = (P[0][0] - K0 * Pphi0) / lambda;
    const newP01 = (P[0][1] - K0 * Pphi1) / lambda;
    const newP10 = (P[1][0] - K1 * Pphi0) / lambda;
    const newP11 = (P[1][1] - K1 * Pphi1) / lambda;
    P[0][0] = newP00;
    P[0][1] = 0.5 * (newP01 + newP10);
    P[1][0] = P[0][1];
    P[1][1] = newP11;

    dyRls += aRlsTrue * dt;
    yRls += dyRls * dt;

    const pErr = Math.hypot(thetaHat[0] - thetaTrue[0], thetaHat[1] - thetaTrue[1]);

    sqErrOpen += (yOpen - ref.y) ** 2;
    sqErrNarrow += (yNarrow - ref.y) ** 2;
    sqErrWide += (yWide - ref.y) ** 2;
    sqErrRls += (yRls - ref.y) ** 2;

    trace.push({
      t,
      yRef: ref.y,
      yOpenReplay: yOpen,
      yNarrowDr: yNarrow,
      yWideDr: yWide,
      yRlsSysId: yRls,
      thetaHat0: thetaHat[0],
      thetaHat1: thetaHat[1],
      paramErrorNorm: pErr
    });
  }

  const finalParamError = trace[trace.length - 1].paramErrorNorm;
  return {
    thetaTrue,
    thetaPrior,
    finalThetaHat: [thetaHat[0], thetaHat[1]],
    initialParamError,
    finalParamError,
    rmseOpenReplay: Math.sqrt(sqErrOpen / N),
    rmseNarrowDr: Math.sqrt(sqErrNarrow / N),
    rmseWideDr: Math.sqrt(sqErrWide / N),
    rmseRlsSysId: Math.sqrt(sqErrRls / N),
    converged: finalParamError < initialParamError * 0.15,
    trace
  };
}
