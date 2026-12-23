import { type Matrix, createSeededRng, seededNormal } from "./mlTheoryCore";

export interface DistributedParallelismParams {
  modelParamsB?: number;
  zeroStage?: 0 | 1 | 2 | 3;
  dpDegree?: number;
  tpDegree?: number;
  ppDegree?: number;
  microbatchesM?: number;
  seqLen?: number;
  interNodeBwGBps?: number;
}

export interface ScheduleBlock {
  stage: number;
  startSlot: number;
  endSlot: number;
  kind: "F" | "B";
  microbatch: number;
}

export interface DistributedParallelismResult {
  paramGiB: number;
  gradGiB: number;
  optGiB: number;
  activationGiB: number;
  totalMemGiB: number;
  fitsIn80GiB: boolean;
  bubbleFraction: number;
  scheduleBlocks: ScheduleBlock[];
  commOverheadPct: number;
  estimatedMfu: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function computeDistributed5dParallelism(params: DistributedParallelismParams = {}): DistributedParallelismResult {
  const modelParamsB = params.modelParamsB ?? 7;
  const zeroStage = params.zeroStage ?? 0;
  const dpDegree = params.dpDegree ?? 4;
  const tpDegree = params.tpDegree ?? 2;
  const ppDegree = params.ppDegree ?? 2;
  const microbatchesM = params.microbatchesM ?? 8;
  const seqLen = params.seqLen ?? 4096;
  const interNodeBwGBps = params.interNodeBwGBps ?? 200;

  const totalParams = modelParamsB * 1e9;
  const mpDegree = tpDegree * ppDegree;

  const paramBytesPerRank = (totalParams * 2) / mpDegree;
  const gradBytesPerRank = (totalParams * 2) / mpDegree;
  const optBytesPerRank = (totalParams * 12) / mpDegree;

  let effectiveParamBytes = paramBytesPerRank;
  let effectiveGradBytes = gradBytesPerRank;
  let effectiveOptBytes = optBytesPerRank;

  if (zeroStage === 1) {
    effectiveOptBytes = optBytesPerRank / dpDegree;
  } else if (zeroStage === 2) {
    effectiveOptBytes = optBytesPerRank / dpDegree;
    effectiveGradBytes = gradBytesPerRank / dpDegree;
  } else if (zeroStage === 3) {
    effectiveOptBytes = optBytesPerRank / dpDegree;
    effectiveGradBytes = gradBytesPerRank / dpDegree;
    effectiveParamBytes = paramBytesPerRank / dpDegree;
  }

  const paramGiB = effectiveParamBytes / (1024 ** 3);
  const gradGiB = effectiveGradBytes / (1024 ** 3);
  const optGiB = effectiveOptBytes / (1024 ** 3);

  const hiddenSize = Math.round(Math.sqrt((modelParamsB * 1e9) / (12 * 32)));
  const layersPerStage = Math.max(1, Math.round(32 / ppDegree));
  const inFlightMicrobatches = Math.min(ppDegree, microbatchesM);
  const activationBytes = (inFlightMicrobatches * layersPerStage * seqLen * hiddenSize * 12) / tpDegree;
  const activationGiB = activationBytes / (1024 ** 3);

  const totalMemGiB = paramGiB + gradGiB + optGiB + activationGiB;
  const fitsIn80GiB = totalMemGiB <= 80;

  const bubbleFraction = (ppDegree - 1) / (microbatchesM + ppDegree - 1);

  const scheduleBlocks: ScheduleBlock[] = [];
  const numStages = ppDegree;
  const M = microbatchesM;

  const stageTime = Array(numStages).fill(0);
  const fwdDoneTime = Array.from({ length: numStages }, () => Array(M).fill(-1));
  const bwdDoneTime = Array.from({ length: numStages }, () => Array(M).fill(-1));

  const fwdScheduled = Array.from({ length: numStages }, () => Array(M).fill(false));
  const bwdScheduled = Array.from({ length: numStages }, () => Array(M).fill(false));

  let scheduledCount = 0;
  const totalTasks = 2 * numStages * M;

  while (scheduledCount < totalTasks) {
    let bestTask: { s: number; mb: number; kind: "F" | "B"; startTime: number } | null = null;
    let earliestTime = Infinity;

    for (let s = 0; s < numStages; s++) {
      for (let mb = 0; mb < M; mb++) {
        if (!fwdScheduled[s][mb]) {
          const depTime = s === 0 ? mb : fwdDoneTime[s - 1][mb];
          if (depTime !== -1) {
            const startTime = Math.max(stageTime[s], depTime);
            if (startTime < earliestTime) {
              earliestTime = startTime;
              bestTask = { s, mb, kind: "F", startTime };
            }
          }
        }
        if (!bwdScheduled[s][mb] && fwdDoneTime[s][mb] !== -1) {
          const depTime = s === numStages - 1 ? fwdDoneTime[s][mb] : bwdDoneTime[s + 1][mb];
          if (depTime !== -1) {
            const startTime = Math.max(stageTime[s], depTime);
            if (startTime < earliestTime) {
              earliestTime = startTime;
              bestTask = { s, mb, kind: "B", startTime };
            }
          }
        }
      }
    }

    if (!bestTask) break;

    const { s, mb, kind, startTime } = bestTask;
    const endTime = startTime + 1;
    stageTime[s] = endTime;

    if (kind === "F") {
      fwdScheduled[s][mb] = true;
      fwdDoneTime[s][mb] = endTime;
    } else {
      bwdScheduled[s][mb] = true;
      bwdDoneTime[s][mb] = endTime;
    }

    scheduleBlocks.push({ stage: s, startSlot: startTime, endSlot: endTime, kind, microbatch: mb });
    scheduledCount++;
  }

  const worldSize = dpDegree * tpDegree * ppDegree;
  const computeFlops = 6 * modelParamsB * 1e9 * seqLen;
  const peakTflops = 989e12;
  const effectiveComputeTime = computeFlops / (worldSize * peakTflops * 0.45);

  const numLayers = 32;
  const tpCommBytesPerToken = 2 * (modelParamsB * 1e9 / 32) * 2;
  const totalTpCommBytes = seqLen * numLayers * tpCommBytesPerToken / tpDegree;
  const dpCommBytes = zeroStage > 0 ? (totalParams * (zeroStage === 3 ? 4 : 2)) / dpDegree : 0;
  const totalCommBytes = totalTpCommBytes + dpCommBytes;

  const interNodeBwBytesPerSec = interNodeBwGBps * 1e9;
  const commTime = totalCommBytes / interNodeBwBytesPerSec;

  const commOverheadPct = clamp((commTime / (commTime + effectiveComputeTime)) * 100, 0, 95);
  const estimatedMfu = clamp((1 - bubbleFraction) * (1 - commOverheadPct / 100) * 0.62, 0.05, 0.65);

  return {
    paramGiB,
    gradGiB,
    optGiB,
    activationGiB,
    totalMemGiB,
    fitsIn80GiB,
    bubbleFraction,
    scheduleBlocks,
    commOverheadPct,
    estimatedMfu
  };
}

export interface SubquadraticSsmParams {
  seqLen?: number;
  dModel?: number;
  stateDimN?: number;
  selectiveStrength?: number;
  assocPairs?: number;
}

export interface SubquadraticSsmResult {
  crossoverSeqLen: number;
  ltiRetentionErr: number;
  selectiveRetentionErr: number;
  linearRecallMse: number;
  deltaNetRecallMse: number;
  seqLens: number[];
  attnFlopsCurve: number[];
  ssmFlopsCurve: number[];
  attnKvBytesCurve: number[];
  ssmStateBytesCurve: number[];
  inputStream: number[];
  targetTrace: number[];
  ltiStateTrace: number[];
  selectiveStateTrace: number[];
  deltaGateTrace: number[];
}

export function computeSubquadraticSsmAndDeltanet(params: SubquadraticSsmParams = {}): SubquadraticSsmResult {
  const seqLen = params.seqLen ?? 4096;
  const dModel = params.dModel ?? 512;
  const stateDimN = params.stateDimN ?? 16;
  const selectiveStrength = params.selectiveStrength ?? 1.0;
  const assocPairs = params.assocPairs ?? 6;
  void seqLen;

  const seqLens = [512, 1024, 2048, 4096, 8192, 16384, 32768];

  const attnFlopsCurve = seqLens.map((L) => 2 * L * L * dModel + 4 * L * dModel * dModel);
  const ssmFlopsCurve = seqLens.map((L) => 6 * L * dModel * stateDimN + 2 * L * dModel * dModel);
  const attnKvBytesCurve = seqLens.map((L) => 4 * L * dModel);
  const ssmStateBytesCurve = seqLens.map(() => 4 * dModel * stateDimN);

  let crossoverSeqLen = seqLens[seqLens.length - 1];
  for (let i = 0; i < seqLens.length; i++) {
    if (attnFlopsCurve[i] > ssmFlopsCurve[i]) {
      crossoverSeqLen = seqLens[i];
      break;
    }
  }

  const T = 20;
  const inputStream: number[] = Array(T).fill(0);
  const targetTrace: number[] = Array(T).fill(0);

  const rng = createSeededRng(123);
  for (let t = 0; t < T; t++) {
    const noise = (rng() - 0.5) * 0.36;
    inputStream[t] = noise;
  }
  inputStream[2] = 1.0 + (rng() - 0.5) * 0.1;
  inputStream[9] = -0.9 + (rng() - 0.5) * 0.1;
  inputStream[15] = 1.1 + (rng() - 0.5) * 0.1;

  let currentTarget = 0;
  for (let t = 0; t < T; t++) {
    if (t === 2) currentTarget = inputStream[2];
    if (t === 9) currentTarget = inputStream[9];
    if (t === 15) currentTarget = inputStream[15];
    targetTrace[t] = currentTarget;
  }

  // Exact Zero-Order Hold (ZOH) discretization: h_t = exp(-dt) * h_{t-1} + (1 - exp(-dt)) * x_t
  const deltaLti = 0.35;
  const ltiStateTrace: number[] = Array(T).fill(0);
  let hLti = 0;
  for (let t = 0; t < T; t++) {
    const decay = Math.exp(-deltaLti);
    hLti = decay * hLti + (1 - decay) * inputStream[t];
    ltiStateTrace[t] = hLti;
  }

  const selectiveStateTrace: number[] = Array(T).fill(0);
  const deltaGateTrace: number[] = Array(T).fill(0);
  let hSel = 0;
  for (let t = 0; t < T; t++) {
    const x = inputStream[t];
    const isSalient = Math.abs(x) > 0.5;
    const deltaT = isSalient ? 0.02 + selectiveStrength * 2.4 : 0.02 + (1 - clamp(selectiveStrength, 0, 1)) * 0.33;
    deltaGateTrace[t] = deltaT;
    const decay = Math.exp(-deltaT);
    hSel = decay * hSel + (1 - decay) * x;
    selectiveStateTrace[t] = hSel;
  }

  let ltiRetentionErr = 0;
  let selectiveRetentionErr = 0;
  for (let t = 0; t < T; t++) {
    ltiRetentionErr += (ltiStateTrace[t] - targetTrace[t]) ** 2;
    selectiveRetentionErr += (selectiveStateTrace[t] - targetTrace[t]) ** 2;
  }
  ltiRetentionErr /= T;
  selectiveRetentionErr /= T;

  const dimK = 8;
  const S_lin: Matrix = Array.from({ length: dimK }, () => Array(dimK).fill(0));
  const S_dn: Matrix = Array.from({ length: dimK }, () => Array(dimK).fill(0));

  const keyStore: { k: number[]; v: number[] }[] = [];
  const assocRng = createSeededRng(456);
  for (let i = 0; i < assocPairs; i++) {
    const k: number[] = Array.from({ length: dimK }, () => assocRng() - 0.5);
    const normK = Math.sqrt(k.reduce((acc, val) => acc + val * val, 0)) + 1e-6;
    for (let d = 0; d < dimK; d++) k[d] /= normK;

    if (i >= 2 && assocPairs >= 4) {
      const reuseIdx = i % 2;
      for (let d = 0; d < dimK; d++) k[d] = keyStore[reuseIdx].k[d];
    }

    const v: number[] = Array.from({ length: dimK }, () => assocRng() - 0.5);
    keyStore.push({ k, v });

    for (let r = 0; r < dimK; r++) {
      for (let c = 0; c < dimK; c++) {
        S_lin[r][c] += v[r] * k[c];
      }
    }

    const S_dn_k = Array(dimK).fill(0);
    for (let r = 0; r < dimK; r++) {
      let sum = 0;
      for (let c = 0; c < dimK; c++) {
        sum += S_dn[r][c] * k[c];
      }
      S_dn_k[r] = sum;
    }

    const beta = 0.9;
    for (let r = 0; r < dimK; r++) {
      for (let c = 0; c < dimK; c++) {
        S_dn[r][c] += beta * (v[r] - S_dn_k[r]) * k[c];
      }
    }
  }

  const latestValues = new Map<number, number[]>();
  for (let i = 0; i < assocPairs; i++) {
    const keyId = i >= 2 && assocPairs >= 4 ? i % 2 : i;
    latestValues.set(keyId, keyStore[i].v);
  }

  let linearRecallMse = 0;
  let deltaNetRecallMse = 0;
  let queryCount = 0;

  for (const [keyId, trueV] of latestValues.entries()) {
    const k = keyStore[keyId].k;
    const predLin = Array(dimK).fill(0);
    for (let r = 0; r < dimK; r++) {
      let sum = 0;
      for (let c = 0; c < dimK; c++) {
        sum += S_lin[r][c] * k[c];
      }
      predLin[r] = sum;
    }

    const predDn = Array(dimK).fill(0);
    for (let r = 0; r < dimK; r++) {
      let sum = 0;
      for (let c = 0; c < dimK; c++) {
        sum += S_dn[r][c] * k[c];
      }
      predDn[r] = sum;
    }

    for (let d = 0; d < dimK; d++) {
      linearRecallMse += (predLin[d] - trueV[d]) ** 2;
      deltaNetRecallMse += (predDn[d] - trueV[d]) ** 2;
    }
    queryCount += dimK;
  }

  linearRecallMse /= Math.max(1, queryCount);
  deltaNetRecallMse /= Math.max(1, queryCount);

  return {
    crossoverSeqLen,
    ltiRetentionErr,
    selectiveRetentionErr,
    linearRecallMse,
    deltaNetRecallMse,
    seqLens,
    attnFlopsCurve,
    ssmFlopsCurve,
    attnKvBytesCurve,
    ssmStateBytesCurve,
    inputStream,
    targetTrace,
    ltiStateTrace,
    selectiveStateTrace,
    deltaGateTrace
  };
}

export interface SparseMoeParams {
  numExperts?: number;
  topK?: number;
  auxAlpha?: number;
  capacityFactor?: number;
  routerTemp?: number;
}

export interface SparseMoeResult {
  expertCounts: number[];
  droppedTokens: number;
  droppedPct: number;
  normalizedEntropy: number;
  auxLossValue: number;
  routingHeatmap: number[][];
  activeFlopRatio: number;
}

export function computeSparseMoeRouting(params: SparseMoeParams = {}): SparseMoeResult {
  const numExperts = params.numExperts ?? 8;
  const topK = params.topK ?? 2;
  const auxAlpha = params.auxAlpha ?? 0.0;
  const capacityFactor = params.capacityFactor ?? 1.25;
  const routerTemp = params.routerTemp ?? 1.0;

  const T = 32;
  const rng = createSeededRng(505);
  const baseBias = [2.6, 2.0, 0.3, -0.2, -0.4, -0.6, -0.8, -1.0];

  const tokenLogits: number[][] = [];
  for (let t = 0; t < T; t++) {
    const logits = Array.from({ length: numExperts }, (_, e) => (baseBias[e] ?? 0) + seededNormal(rng) * 0.5);
    tokenLogits.push(logits);
  }

  const expertCounts = Array(numExperts).fill(0);
  let routedAssignments: number[][] = [];

  let penalty = Array(numExperts).fill(0);
  for (let iter = 0; iter < 3; iter++) {
    expertCounts.fill(0);
    routedAssignments = [];

    for (let t = 0; t < T; t++) {
      const adjustedLogits = tokenLogits[t].map((logit, e) => (logit - penalty[e]) / routerTemp);
      const maxLogit = Math.max(...adjustedLogits);
      const exps = adjustedLogits.map((l) => Math.exp(l - maxLogit));
      const sumExp = exps.reduce((a, b) => a + b, 0);
      const probs = exps.map((e) => e / Math.max(1e-12, sumExp));

      const indexed = probs.map((p, idx) => ({ p, idx })).sort((a, b) => b.p - a.p);
      const chosen = indexed.slice(0, topK).map((item) => item.idx);
      routedAssignments.push(chosen);

      for (const e of chosen) {
        expertCounts[e]++;
      }
    }

    for (let e = 0; e < numExperts; e++) {
      const fe = expertCounts[e] / Math.max(1, T * topK);
      penalty[e] += auxAlpha * 3.5 * (fe - 1 / numExperts);
    }
  }

  const expertCapacity = Math.max(1, Math.ceil(((T * topK) / numExperts) * capacityFactor));

  let droppedTokens = 0;
  for (let e = 0; e < numExperts; e++) {
    if (expertCounts[e] > expertCapacity) {
      droppedTokens += expertCounts[e] - expertCapacity;
    }
  }
  const droppedPct = (droppedTokens / (T * topK)) * 100;

  let totalEntropy = 0;
  for (let t = 0; t < T; t++) {
    const adjustedLogits = tokenLogits[t].map((logit, e) => (logit - penalty[e]) / routerTemp);
    const maxLogit = Math.max(...adjustedLogits);
    const exps = adjustedLogits.map((l) => Math.exp(l - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / Math.max(1e-12, sumExp));

    let ent = 0;
    for (const p of probs) {
      if (p > 1e-12) ent -= p * Math.log(p);
    }
    totalEntropy += ent;
  }
  const avgEntropy = totalEntropy / T;
  const maxEntropy = Math.log(numExperts);
  const normalizedEntropy = maxEntropy > 0 ? avgEntropy / maxEntropy : 0;

  const avgProbs = Array(numExperts).fill(0);
  for (let t = 0; t < T; t++) {
    const adjustedLogits = tokenLogits[t].map((logit, e) => (logit - penalty[e]) / routerTemp);
    const maxLogit = Math.max(...adjustedLogits);
    const exps = adjustedLogits.map((l) => Math.exp(l - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / Math.max(1e-12, sumExp));
    for (let e = 0; e < numExperts; e++) avgProbs[e] += probs[e] / T;
  }
  const f_i = expertCounts.map((c) => c / Math.max(1, T * topK));
  let auxLossSum = 0;
  for (let e = 0; e < numExperts; e++) {
    auxLossSum += f_i[e] * avgProbs[e];
  }
  const auxLossValue = numExperts * auxLossSum;

  const routingHeatmap: number[][] = [];
  for (let t = 0; t < Math.min(10, T); t++) {
    const adjustedLogits = tokenLogits[t].map((logit, e) => (logit - penalty[e]) / routerTemp);
    const maxLogit = Math.max(...adjustedLogits);
    const exps = adjustedLogits.map((l) => Math.exp(l - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / Math.max(1e-12, sumExp));
    routingHeatmap.push(probs);
  }

  const activeFlopRatio = topK / numExperts;

  return {
    expertCounts,
    droppedTokens,
    droppedPct,
    normalizedEntropy,
    auxLossValue,
    routingHeatmap,
    activeFlopRatio
  };
}

export interface ServingPagedSpecPtqParams {
  batchSize?: number;
  blockSize?: number;
  usePagedKv?: boolean;
  acceptAlpha?: number;
  specLookaheadK?: number;
  draftCostRatio?: number;
  quantBits?: 4 | 8;
  useAwqScale?: boolean;
  loraRank?: number;
}

export interface ServingPagedSpecPtqResult {
  decodeArithIntensity: number;
  prefillArithIntensity: number;
  h100RidgePoint: number;
  requestLengths: number[];
  maxSeqLen: number;
  contiguousWastePct: number;
  pagedWastePct: number;
  activeWastePct: number;
  expectedTokens: number;
  specSpeedup: number;
  speedupCurve: Array<{ k: number; expectedTokens: number; speedup: number }>;
  naiveQuantMse: number;
  awqQuantMse: number;
  activeQuantMse: number;
  loraParamPct: number;
}

export function computeLlmServingPagedSpecPtq(params: ServingPagedSpecPtqParams = {}): ServingPagedSpecPtqResult {
  const batchSize = params.batchSize ?? 16;
  const blockSize = params.blockSize ?? 16;
  const usePagedKv = params.usePagedKv ?? true;
  const acceptAlpha = params.acceptAlpha ?? 0.75;
  const specLookaheadK = params.specLookaheadK ?? 4;
  const draftCostRatio = params.draftCostRatio ?? 0.1;
  const quantBits = params.quantBits ?? 4;
  const useAwqScale = params.useAwqScale ?? false;
  const loraRank = params.loraRank ?? 16;

  const decodeArithIntensity = batchSize;
  const prefillArithIntensity = 512;
  const h100RidgePoint = 295;

  const lengths = [180, 412, 95, 1340, 260, 720, 1540, 310];
  const maxSeqLen = 2048;
  const numReqs = lengths.length;

  const totalAllocatedContiguous = numReqs * maxSeqLen;
  const totalActualTokens = lengths.reduce((a, b) => a + b, 0);
  const contiguousWastePct = ((totalAllocatedContiguous - totalActualTokens) / totalAllocatedContiguous) * 100;

  let totalPagedAllocated = 0;
  for (const len of lengths) {
    const blocks = Math.ceil(len / blockSize);
    totalPagedAllocated += blocks * blockSize;
  }
  const pagedWastePct = ((totalPagedAllocated - totalActualTokens) / totalPagedAllocated) * 100;
  const activeWastePct = usePagedKv ? pagedWastePct : contiguousWastePct;

  let expectedTokens = 0;
  if (Math.abs(1 - acceptAlpha) < 1e-6) {
    expectedTokens = specLookaheadK + 1;
  } else {
    expectedTokens = (1 - Math.pow(acceptAlpha, specLookaheadK + 1)) / (1 - acceptAlpha);
  }
  const specSpeedup = expectedTokens / (1 + specLookaheadK * draftCostRatio);

  const speedupCurve: Array<{ k: number; expectedTokens: number; speedup: number }> = [];
  for (let k = 1; k <= 10; k++) {
    let expTok = 0;
    if (Math.abs(1 - acceptAlpha) < 1e-6) {
      expTok = k + 1;
    } else {
      expTok = (1 - Math.pow(acceptAlpha, k + 1)) / (1 - acceptAlpha);
    }
    const spd = expTok / (1 + k * draftCostRatio);
    speedupCurve.push({ k, expectedTokens: expTok, speedup: spd });
  }

  // Genuine symmetric per-tensor INT{bits} weight quantization with dynamic absMax scaling
  // and true AWQ salient-channel protection (scale channel 0 by s = 3.0 before quantizing,
  // divide activation channel 0 by s) with zero fake multipliers.
  const rng = createSeededRng(606);
  const numVectors = 24;
  const dimC = 16;
  const qMax = Math.pow(2, quantBits - 1) - 1;
  const quantizeTensorSym = (vec: number[]): number[] => {
    const absMax = Math.max(1e-8, ...vec.map((val) => Math.abs(val)));
    const step = absMax / qMax;
    return vec.map((val) => clamp(Math.round(val / step), -qMax, qMax) * step);
  };

  let totalNaiveMse = 0;
  let totalAwqMse = 0;
  for (let v = 0; v < numVectors; v++) {
    const x = Array.from({ length: dimC }, (_, i) => (i === 0 ? 12.0 : seededNormal(rng) * 0.4 + 1.0));
    const w = Array.from({ length: dimC }, (_, i) => (i === 0 ? seededNormal(rng) * 0.25 : seededNormal(rng) * 0.45));

    let y = 0;
    for (let i = 0; i < dimC; i++) y += w[i] * x[i];

    const qw = quantizeTensorSym(w);
    let yNaive = 0;
    for (let i = 0; i < dimC; i++) yNaive += qw[i] * x[i];
    totalNaiveMse += (yNaive - y) ** 2;

    const s = 3.0;
    const wScaled = w.map((val, i) => (i === 0 ? val * s : val));
    const xScaled = x.map((val, i) => (i === 0 ? val / s : val));
    const qwScaled = quantizeTensorSym(wScaled);
    let yAwq = 0;
    for (let i = 0; i < dimC; i++) yAwq += qwScaled[i] * xScaled[i];
    totalAwqMse += (yAwq - y) ** 2;
  }

  const naiveQuantMse = totalNaiveMse / numVectors;
  const awqQuantMse = totalAwqMse / numVectors;
  const activeQuantMse = useAwqScale ? awqQuantMse : naiveQuantMse;

  const dModel = 4096;
  const loraParamPct = ((2 * dModel * loraRank) / (dModel * dModel)) * 100;

  return {
    decodeArithIntensity,
    prefillArithIntensity,
    h100RidgePoint,
    requestLengths: lengths,
    maxSeqLen,
    contiguousWastePct,
    pagedWastePct,
    activeWastePct,
    expectedTokens,
    specSpeedup,
    speedupCurve,
    naiveQuantMse,
    awqQuantMse,
    activeQuantMse,
    loraParamPct
  };
}
