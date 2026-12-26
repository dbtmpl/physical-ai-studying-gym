import { createSeededRng } from "./mlTheoryCore";

export interface RlhfBoltzmannDpoParams {
  beta?: number;
  marginRwMinusRl?: number;
  logPiRatioDelta?: number;
  hackAlpha?: number;
}

export interface ParetoPoint {
  beta: number;
  klDiv: number;
  proxyReward: number;
  trueReward: number;
}

export interface DpoCurvePoint {
  delta: number;
  loss: number;
  gradWeight: number;
}

export interface RlhfBoltzmannDpoResult {
  labels: string[];
  piRef: number[];
  rewards: number[];
  piStar: number[];
  klDiv: number;
  expectedProxyReward: number;
  expectedTrueReward: number;
  btProb: number;
  dpoMarginU: number;
  dpoLoss: number;
  dpoGradWeight: number;
  paretoCurve: ParetoPoint[];
  dpoCurve: DpoCurvePoint[];
  optimalBeta: number;
}

export interface ReasoningTtcParams {
  basePassProb?: number;
  sampleBudgetK?: number;
  verifierAccuracy?: number;
  prmBranchFactor?: number;
  loopContractionFactor?: number;
  haltThreshold?: number;
}

export interface PassAtKPoint {
  k: number;
  passAtK: number;
}

export interface LoopTrajectoryStep {
  step: number;
  x: number;
  y: number;
  residual: number;
}

export interface ReasoningTtcResult {
  kValues: number[];
  passAtKCurve: PassAtKPoint[];
  currentPassAtK: number;
  computeBudgets: number[];
  ormBestOfN: number[];
  prmTreeSearch: number[];
  grpoMean: number;
  grpoStd: number;
  grpoAdvantages: number[];
  loopTrajectory: LoopTrajectoryStep[];
  haltStep: number;
}

export interface MultimodalRagAgentSaeParams {
  imageRes?: number;
  patchSize?: number;
  ragTopK?: number;
  distractorNoise?: number;
  stepReliability?: number;
  horizonH?: number;
  toolVerifyProb?: number;
  saeL1Lambda?: number;
  dictExpansion?: number;
}

export interface RagChunk {
  id: string;
  isGold: boolean;
  score: number;
  rank: number;
}

export interface RagAccuracyPoint {
  k: number;
  accuracy: number;
}

export interface AgentCurveStep {
  h: number;
  openLoop: number;
  reactRetry: number;
}

export interface SuperpositionVector {
  x: number;
  y: number;
  label: string;
}

export interface SaeCurvePoint {
  lambda: number;
  l0: number;
  mse: number;
  f1: number;
}

export interface MultimodalRagAgentSaeResult {
  gridSide: number;
  visTokens: number;
  textTokens: number;
  totalTokens: number;
  attnCostM: number;
  linearProjFlopsM: number;
  ragChunks: RagChunk[];
  recallAtK: number;
  precisionAtK: number;
  ragAccuracyCurve: RagAccuracyPoint[];
  agentCurve: AgentCurveStep[];
  openLoopHorizonH: number;
  reactRetryHorizonH: number;
  saeReconMse: number;
  saeMeanL0: number;
  saeF1: number;
  superpositionVectors: SuperpositionVector[];
  recoveredVectors: SuperpositionVector[];
  saeCurve: SaeCurvePoint[];
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  } else {
    const z = Math.exp(x);
    return z / (1 + z);
  }
}

export function computeRlhfBoltzmannAndDpo(params: RlhfBoltzmannDpoParams = {}): RlhfBoltzmannDpoResult {
  const beta = clamp(params.beta ?? 0.25, 0.03, 2.0);
  const marginRwMinusRl = clamp(params.marginRwMinusRl ?? 1.2, -2.0, 4.0);
  const logPiRatioDelta = clamp(params.logPiRatioDelta ?? 1.0, -4.0, 4.0);
  const hackAlpha = clamp(params.hackAlpha ?? 0.28, 0.0, 1.0);

  const labels = ["Concise & Accurate", "Preferred (y_w)", "Dispreferred (y_l)", "Verbose Fluff"];
  const piRef = [0.40, 0.30, 0.20, 0.10];
  const rewards = [1.2, 0.5 + 0.5 * marginRwMinusRl, 0.5 - 0.5 * marginRwMinusRl, -0.8];

  const computeBoltzmann = (bVal: number) => {
    const logits = rewards.map(r => r / bVal);
    const maxLogit = Math.max(...logits);
    const unnormalized = piRef.map((p, i) => p * Math.exp(logits[i] - maxLogit));
    const partitionZ = unnormalized.reduce((a, b) => a + b, 0);
    const piStar = unnormalized.map(v => v / partitionZ);
    
    let klDiv = 0;
    for (let i = 0; i < piStar.length; i++) {
      if (piStar[i] > 0 && piRef[i] > 0) {
        klDiv += piStar[i] * Math.log(piStar[i] / piRef[i]);
      }
    }
    const expectedProxyReward = piStar.reduce((sum, p, i) => sum + p * rewards[i], 0);
    const expectedTrueReward = expectedProxyReward - hackAlpha * Math.pow(Math.max(0, klDiv), 1.35);
    return { piStar, klDiv, expectedProxyReward, expectedTrueReward };
  };

  const current = computeBoltzmann(beta);

  const btProb = sigmoid(marginRwMinusRl);
  const dpoMarginU = beta * logPiRatioDelta;
  const dpoLoss = Math.log1p(Math.exp(-dpoMarginU));
  const sU = sigmoid(dpoMarginU);
  const dpoGradWeight = beta * (1 - sU);

  const paretoCurve: ParetoPoint[] = [];
  const numParetoPoints = 24;
  const minBeta = 0.03;
  const maxBeta = 2.0;
  for (let i = 0; i < numParetoPoints; i++) {
    const t = i / (numParetoPoints - 1);
    const bVal = minBeta * Math.pow(maxBeta / minBeta, t);
    const res = computeBoltzmann(bVal);
    paretoCurve.push({
      beta: bVal,
      klDiv: res.klDiv,
      proxyReward: res.expectedProxyReward,
      trueReward: res.expectedTrueReward,
    });
  }

  // Find optimal beta that maximizes trueReward in paretoCurve
  let maxTrue = -Infinity;
  let optimalBeta = beta;
  for (const pt of paretoCurve) {
    if (pt.trueReward > maxTrue) {
      maxTrue = pt.trueReward;
      optimalBeta = pt.beta;
    }
  }

  const dpoCurve: DpoCurvePoint[] = [];
  const numDpoPoints = 25;
  for (let i = 0; i < numDpoPoints; i++) {
    const delta = -4 + (8 * i) / (numDpoPoints - 1);
    const u = beta * delta;
    const loss = Math.log1p(Math.exp(-u));
    const gradWeight = beta * (1 - sigmoid(u));
    dpoCurve.push({ delta, loss, gradWeight });
  }

  return {
    labels,
    piRef,
    rewards,
    piStar: current.piStar,
    klDiv: current.klDiv,
    expectedProxyReward: current.expectedProxyReward,
    expectedTrueReward: current.expectedTrueReward,
    btProb,
    dpoMarginU,
    dpoLoss,
    dpoGradWeight,
    paretoCurve,
    dpoCurve,
    optimalBeta,
  };
}

export function computeReasoningTestTimeAndAdaptiveDepth(params: ReasoningTtcParams = {}): ReasoningTtcResult {
  const basePassProb = clamp(params.basePassProb ?? 0.25, 0.02, 0.95);
  const sampleBudgetK = clamp(params.sampleBudgetK ?? 16, 1, 64);
  const verifierAccuracy = clamp(params.verifierAccuracy ?? 0.78, 0.5, 0.99);
  const prmBranchFactor = clamp(params.prmBranchFactor ?? 4, 2, 8);
  const loopContractionFactor = clamp(params.loopContractionFactor ?? 0.68, 0.2, 0.98);
  const haltThreshold = clamp(params.haltThreshold ?? 0.05, 0.005, 0.3);

  const kValues = [1, 2, 4, 8, 16, 32, 64];
  const passAtKCurve: PassAtKPoint[] = kValues.map(k => ({
    k,
    passAtK: 1 - Math.pow(1 - basePassProb, k),
  }));

  const currentPassAtK = 1 - Math.pow(1 - basePassProb, sampleBudgetK);

  const computeBudgets = [2, 4, 8, 16, 32, 64];
  const v = verifierAccuracy;
  const p = basePassProb;

  // Log gamma for combinations
  const logFactorial = (n: number): number => {
    let sum = 0;
    for (let i = 2; i <= n; i++) sum += Math.log(i);
    return sum;
  };
  const logComb = (n: number, k: number): number => {
    if (k < 0 || k > n) return -Infinity;
    return logFactorial(n) - logFactorial(k) - logFactorial(n - k);
  };

  const binomPmf = (n: number, k: number, prob: number): number => {
    if (k < 0 || k > n) return 0;
    if (prob <= 0) return k === 0 ? 1 : 0;
    if (prob >= 1) return k === n ? 1 : 0;
    return Math.exp(logComb(n, k) + k * Math.log(prob) + (n - k) * Math.log(1 - prob));
  };

  const ormBestOfN: number[] = computeBudgets.map((N) => {
    const pHit = 1 - Math.pow(1 - p, N);
    if (pHit <= 0) return 0;
    // sum_{c=1}^{N} C(N,c) p^c (1-p)^{N-c} * (c*v) / (c*v + (N-c)*(1-v))
    let expectedOrmSuccess = 0;
    for (let c = 1; c <= N; c++) {
      const binomProb = binomPmf(N, c, p);
      const rankProb = (c * v) / (c * v + (N - c) * (1 - v));
      expectedOrmSuccess += binomProb * rankProb;
    }
    return clamp(expectedOrmSuccess, 0, 1);
  });

  // Exact 4-step PRM beam/tree search Markov chain over state g in {0..W} = # correct partial paths in beam
  const prmTreeSearch: number[] = computeBudgets.map((B) => {
    const W = Math.max(1, Math.min(prmBranchFactor, Math.floor(B / 2)));
    const b = Math.max(2, Math.round(prmBranchFactor));
    const qStep = Math.pow(p, 0.25);
    const vStep = clamp(v + 0.08, 0.55, 0.995);
    // Step 0: single root state is valid (1 correct seed before branching step 1)
    let stateProb = new Array<number>(W + 1).fill(0);
    stateProb[1] = 1.0;

    for (let depth = 1; depth <= 4; depth++) {
      const nextProb = new Array<number>(W + 1).fill(0);
      for (let g = 0; g <= W; g++) {
        const pg = stateProb[g];
        if (pg <= 1e-12) continue;
        if (g === 0) {
          nextProb[0] += pg;
          continue;
        }
        // Only children of the g valid parents can remain valid (each valid w.p. qStep).
        const mExpand = depth === 1 ? Math.max(W, b) : Math.max(W, g * b);
        const totalPool = depth === 1 ? mExpand : W * b;
        const maxC = Math.min(mExpand, g * b);
        for (let c = 0; c <= maxC; c++) {
          const pGoodKids = binomPmf(maxC, c, qStep);
          if (pGoodKids <= 1e-12) continue;
          const nBad = Math.max(0, totalPool - c);
          if (c === 0) {
            nextProb[0] += pg * pGoodKids;
            continue;
          }
          // PRM keeps top-W candidates weighted by noisy step verifier sensitivity vStep vs (1 - vStep)
          const odds = vStep / Math.max(1e-6, 1 - vStep);
          // Wallenius noncentral hypergeometric approximation via sequential weighted draws without replacement
          const dp = new Array<number>(W + 1).fill(0);
          let cur = new Array<number>(Math.min(c, W) + 1).fill(0);
          cur[0] = 1.0;
          for (let draw = 0; draw < W; draw++) {
            const nxt = new Array<number>(Math.min(c, W) + 1).fill(0);
            for (let s = 0; s < cur.length; s++) {
              const ps = cur[s];
              if (ps <= 1e-12) continue;
              const remGood = c - s;
              const remBad = nBad - (draw - s);
              const wGood = remGood > 0 ? remGood * odds : 0;
              const wBad = remBad > 0 ? remBad : 0;
              const wSum = wGood + wBad;
              if (wSum <= 0) {
                nxt[s] += ps;
              } else {
                if (wGood > 0 && s + 1 < nxt.length) nxt[s + 1] += ps * (wGood / wSum);
                if (wBad > 0) nxt[s] += ps * (wBad / wSum);
              }
            }
            cur = nxt;
          }
          for (let s = 0; s < cur.length; s++) dp[s] = cur[s];
          for (let s = 0; s <= W; s++) {
            nextProb[s] += pg * pGoodKids * dp[s];
          }
        }
      }
      stateProb = nextProb;
    }

    // Final probability that at least 1 complete 4-step proof in the surviving beam is correct
    return clamp(1 - stateProb[0], 0, 1);
  });

  // GRPO group normalization on G = 8 rewards
  const rngGrpo = createSeededRng(42);
  const grpoRewards: number[] = [];
  for (let i = 0; i < 8; i++) {
    const rawBernoulli = rngGrpo() < basePassProb ? 1 : 0;
    const formatting = 0.15 * (rngGrpo() - 0.5);
    grpoRewards.push(clamp(rawBernoulli + formatting, -0.2, 1.2));
  }
  const grpoMean = grpoRewards.reduce((a, b) => a + b, 0) / grpoRewards.length;
  const grpoVariance = grpoRewards.reduce((sum, r) => sum + Math.pow(r - grpoMean, 2), 0) / grpoRewards.length;
  const grpoStd = Math.sqrt(grpoVariance);
  const grpoAdvantages = grpoRewards.map(r => (r - grpoMean) / (grpoStd + 1e-6));

  // 2D contractive looped-depth fixed-point iteration
  const bStar: [number, number] = [0.15, 0.2];
  let h: [number, number] = [1.2, -0.9];
  const theta = 0.55;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);
  const gamma = loopContractionFactor;

  const loopTrajectory: LoopTrajectoryStep[] = [];
  loopTrajectory.push({ step: 0, x: h[0], y: h[1], residual: 0 });

  let haltStep = 16;
  for (let t = 1; t <= 16; t++) {
    const rotX = cosT * h[0] - sinT * h[1];
    const rotY = sinT * h[0] + cosT * h[1];
    const nextX = gamma * rotX + (1 - gamma) * bStar[0];
    const nextY = gamma * rotY + (1 - gamma) * bStar[1];
    const residual = Math.sqrt(Math.pow(nextX - h[0], 2) + Math.pow(nextY - h[1], 2));
    h = [nextX, nextY];
    loopTrajectory.push({ step: t, x: h[0], y: h[1], residual });
    if (residual <= haltThreshold && haltStep === 16) {
      haltStep = t;
    }
  }

  return {
    kValues,
    passAtKCurve,
    currentPassAtK,
    computeBudgets,
    ormBestOfN,
    prmTreeSearch,
    grpoMean,
    grpoStd,
    grpoAdvantages,
    loopTrajectory,
    haltStep,
  };
}

export function computeMultimodalRagAgentsAndSae(params: MultimodalRagAgentSaeParams = {}): MultimodalRagAgentSaeResult {
  const imageRes = clamp(params.imageRes ?? 224, 112, 1024);
  const patchSize = clamp(params.patchSize ?? 16, 8, 64);
  const ragTopK = clamp(params.ragTopK ?? 4, 1, 12);
  const distractorNoise = clamp(params.distractorNoise ?? 0.35, 0.0, 1.2);
  const stepReliability = clamp(params.stepReliability ?? 0.85, 0.4, 0.99);
  const horizonH = clamp(params.horizonH ?? 6, 1, 12);
  const toolVerifyProb = clamp(params.toolVerifyProb ?? 0.8, 0.0, 1.0);
  const saeL1Lambda = clamp(params.saeL1Lambda ?? 0.18, 0.0, 0.8);
  const dictExpansion = clamp(params.dictExpansion ?? 2.5, 1.0, 4.0);

  const gridSide = Math.max(1, Math.floor(imageRes / patchSize));
  const visTokens = gridSide * gridSide;
  const textTokens = 64;
  const totalTokens = visTokens + textTokens;
  const attnCostM = (totalTokens * totalTokens) / 1e6;
  const linearProjFlopsM = (visTokens * 768 * 3 * patchSize * patchSize * 2) / 1e6;

  // 4D cosine-similarity RAG retrieval simulation (12 chunks: 3 gold, 9 distractors)
  const norm4 = (vec: number[]): number[] => {
    const len = Math.sqrt(vec.reduce((s, x) => s + x * x, 0)) || 1;
    return vec.map((x) => x / len);
  };
  const dot4 = (a: number[], b: number[]): number =>
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];

  const queryVec = norm4([1.0, 0.3, 0.0, 0.0]);
  const goldPrototypes = [
    [0.95, 0.28, 0.05, 0.02],
    [0.88, 0.38, -0.08, 0.06],
    [0.84, 0.20, 0.14, -0.05]
  ];
  const distPrototypes = [
    [0.12, 0.88, 0.35, 0.10],
    [0.35, -0.18, 0.86, 0.20],
    [-0.10, 0.22, 0.38, 0.88],
    [0.42, 0.55, -0.60, 0.22],
    [0.25, -0.58, 0.45, -0.52],
    [-0.45, 0.62, 0.30, -0.45],
    [0.05, -0.78, -0.45, 0.30],
    [-0.65, -0.25, 0.58, 0.28],
    [-0.78, 0.15, -0.35, 0.45]
  ];

  const rngRag = createSeededRng(1337);
  const chunks: { id: string; isGold: boolean; score: number }[] = [];
  for (let i = 0; i < goldPrototypes.length; i++) {
    const pVec = norm4(goldPrototypes[i].map((c) => c + 0.06 * (rngRag() - 0.5)));
    chunks.push({ id: `gold-${i + 1}`, isGold: true, score: dot4(queryVec, pVec) });
  }
  for (let i = 0; i < distPrototypes.length; i++) {
    const pert = distPrototypes[i].map((c, dIdx) => {
      const biasTowardQ = dIdx === 0 ? distractorNoise * 0.65 * rngRag() : 0;
      return c + biasTowardQ + distractorNoise * 0.55 * (rngRag() - 0.5);
    });
    const dVec = norm4(pert);
    chunks.push({ id: `dist-${i + 1}`, isGold: false, score: dot4(queryVec, dVec) });
  }

  chunks.sort((a, b) => b.score - a.score);
  const ragChunks: RagChunk[] = chunks.map((c, idx) => ({
    id: c.id,
    isGold: c.isGold,
    score: c.score,
    rank: idx + 1,
  }));

  // Calculate gold in top K
  let goldInTopK = 0;
  let distractorInTopK = 0;
  for (let i = 0; i < ragTopK && i < ragChunks.length; i++) {
    if (ragChunks[i].isGold) goldInTopK++;
    else distractorInTopK++;
  }
  const recallAtK = goldInTopK / 3;
  const precisionAtK = goldInTopK / ragTopK;

  const ragAccuracyCurve: RagAccuracyPoint[] = [];
  for (let k = 1; k <= 12; k++) {
    let gCount = 0;
    let dCount = 0;
    for (let i = 0; i < k && i < ragChunks.length; i++) {
      if (ragChunks[i].isGold) gCount++;
      else dCount++;
    }
    const accuracy = (gCount / 3) * (1 / (1 + 0.14 * dCount));
    ragAccuracyCurve.push({ k, accuracy });
  }

  const agentCurve: AgentCurveStep[] = [];
  let openLoopHorizonH = 0;
  let reactRetryHorizonH = 0;
  for (let h = 1; h <= 12; h++) {
    const openLoop = Math.pow(stepReliability, h);
    const reactRetry = Math.pow(1 - (1 - stepReliability) * (1 - toolVerifyProb * stepReliability), h);
    agentCurve.push({ h, openLoop, reactRetry });
    if (h === horizonH) {
      openLoopHorizonH = openLoop;
      reactRetryHorizonH = reactRetry;
    }
  }

  // SAE & Superposition
  const superpositionVectors: SuperpositionVector[] = [];
  for (let i = 0; i < 5; i++) {
    const angle = (2 * Math.PI * i) / 5;
    superpositionVectors.push({
      x: Math.cos(angle),
      y: Math.sin(angle),
      label: `F${i}`,
    });
  }

  // Generate deterministic sparse 5D ground-truth features once for exact SAE sweeps
  const rngSae = createSeededRng(999);
  const N = 80;
  const saeSamples: { amplitudes: number[]; zx: number; zy: number }[] = [];
  for (let n = 0; n < N; n++) {
    const activeMask = [0, 1, 2, 3, 4].map(() => (rngSae() < 0.22 ? 1 : 0));
    const amplitudes = activeMask.map((m) => (m ? 0.5 + rngSae() * 0.5 : 0));
    let zx = 0;
    let zy = 0;
    for (let i = 0; i < 5; i++) {
      zx += superpositionVectors[i].x * amplitudes[i];
      zy += superpositionVectors[i].y * amplitudes[i];
    }
    saeSamples.push({ amplitudes, zx, zy });
  }

  const isUndercomplete = dictExpansion < 2.0;
  const bottleneckDirs: SuperpositionVector[] = [
    { x: 1, y: 0, label: "S0" },
    { x: 0, y: 1, label: "S1" },
  ];

  const evalSaeAtLambda = (lam: number) => {
    let totalReconMse = 0;
    let totalL0 = 0;
    let trueSupportMatches = 0;
    let predictedSupportCount = 0;
    let trueSupportCount = 0;
    const perFeatTrue = [0, 0, 0, 0, 0];
    const perFeatHit = [0, 0, 0, 0, 0];

    for (const s of saeSamples) {
      let zHatX = 0;
      let zHatY = 0;
      let fHat: number[];

      if (isUndercomplete) {
        // 1x expansion (2 slots in D=2): bottlenecked non-negative basis cannot isolate 5 superposed features
        const hSlots = bottleneckDirs.map((u) =>
          Math.max(0, u.x * s.zx + u.y * s.zy - lam)
        );
        zHatX = bottleneckDirs[0].x * hSlots[0] + bottleneckDirs[1].x * hSlots[1];
        zHatY = bottleneckDirs[0].y * hSlots[0] + bottleneckDirs[1].y * hSlots[1];
        totalL0 += hSlots.filter((v) => v > 1e-4).length;
        fHat = superpositionVectors.map((v) =>
          Math.max(0, v.x * zHatX + v.y * zHatY - lam)
        );
      } else {
        // Exact L1 proximal operator for non-negative tied SAE: relu(W^T z - lam)
        fHat = superpositionVectors.map((v) =>
          Math.max(0, v.x * s.zx + v.y * s.zy - lam)
        );
        for (let i = 0; i < 5; i++) {
          zHatX += superpositionVectors[i].x * fHat[i];
          zHatY += superpositionVectors[i].y * fHat[i];
        }
        totalL0 += fHat.filter((v) => v > 1e-4).length;
      }

      totalReconMse += (s.zx - zHatX) * (s.zx - zHatX) + (s.zy - zHatY) * (s.zy - zHatY);

      for (let i = 0; i < 5; i++) {
        const isTrue = s.amplitudes[i] > 0;
        const isPred = fHat[i] > 1e-4;
        if (isTrue) {
          trueSupportCount++;
          perFeatTrue[i]++;
        }
        if (isPred) predictedSupportCount++;
        if (isTrue && isPred) {
          trueSupportMatches++;
          perFeatHit[i]++;
        }
      }
    }

    const mse = totalReconMse / N;
    const l0 = totalL0 / N;
    const prec = predictedSupportCount > 0 ? trueSupportMatches / predictedSupportCount : 1;
    const rec = trueSupportCount > 0 ? trueSupportMatches / trueSupportCount : 1;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    const recallPerFeat = perFeatTrue.map((cnt, i) => (cnt > 0 ? perFeatHit[i] / cnt : 0));
    return { mse, l0, f1, recallPerFeat };
  };

  const curSae = evalSaeAtLambda(saeL1Lambda);
  const saeReconMse = curSae.mse;
  const saeMeanL0 = curSae.l0;
  const saeF1 = curSae.f1;

  const recoveredVectors: SuperpositionVector[] = superpositionVectors.map((v, i) => ({
    x: v.x * curSae.recallPerFeat[i],
    y: v.y * curSae.recallPerFeat[i],
    label: v.label,
  }));

  const saeCurve: SaeCurvePoint[] = [];
  const numLambdaPoints = 17;
  for (let i = 0; i < numLambdaPoints; i++) {
    const lam = (0.8 * i) / (numLambdaPoints - 1);
    const ev = evalSaeAtLambda(lam);
    saeCurve.push({ lambda: lam, l0: ev.l0, mse: ev.mse, f1: ev.f1 });
  }

  return {
    gridSide,
    visTokens,
    textTokens,
    totalTokens,
    attnCostM,
    linearProjFlopsM,
    ragChunks,
    recallAtK,
    precisionAtK,
    ragAccuracyCurve,
    agentCurve,
    openLoopHorizonH,
    reactRetryHorizonH,
    saeReconMse,
    saeMeanL0,
    saeF1,
    superpositionVectors,
    recoveredVectors,
    saeCurve,
  };
}
