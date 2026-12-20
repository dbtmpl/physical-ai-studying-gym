/**
 * Pillar 5.6 & 5.7 Simulation Kernels:
 * - ACT CVAE bimodal action decoder + exact temporal ensembling (Zhao et al. 2023)
 * - Diffusion Policy receding horizon (To, Tp, Ta) + real multi-step DDIM reverse denoising
 *   comparing 1D Temporal Conv vs Temporal Self-Attention on sharp velocity reversals
 * - 2026 VLA / WAM lineage & Pareto dataset
 * - Exact Jetson Xavier NX / Orin Nano Super / Thor Roofline evaluator (Williams et al. 2009)
 * - 512-sample heavy-tailed affine INT8 quantizer + KL-Entropy (IInt8EntropyCalibrator2)
 * - 100 Hz RK4 closed-loop inverted-pendulum stabilizer (Python GC vs C++20/Rust vs AsyncVLA)
 */

// ---------------------------------------------------------------------------
// Deterministic Seeded PRNG (Mulberry32 + Box-Muller Gaussian)
// ---------------------------------------------------------------------------

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function seededGaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ---------------------------------------------------------------------------
// 5.6 Mode A: ACT CVAE Bimodal Action Decoder + Exact Temporal Ensembling
// ---------------------------------------------------------------------------

export interface ActEnsembleConfig {
  latentZ: number; // [-2, +2]
  klBeta: number; // [0, 2]
  ensembleM: number; // [0.005, 0.8]
  modeSwitch: boolean; // flips sign of z across consecutive chunks
}

export interface ActSampleChunk {
  startIdx: number;
  endIdx: number;
  zChunk: number;
  ys: number[];
}

export interface ActEnsembleResult {
  xs: number[];
  leftBranchY: number[];
  rightBranchY: number[];
  ensembledY: number[];
  sampleChunks: ActSampleChunk[];
  weights: number[];
  weightsSum: number;
  zEffective: number;
  obstacleX: number;
  obstacleY: number;
  obstacleRadius: number;
  minObstacleDist: number;
  collided: boolean;
  posteriorCollapsed: boolean;
}

export const ACT_OBSTACLE = {
  x: 0.5,
  y: 0.0,
  radius: 0.14
} as const;

/**
 * Computes exact normalized ACT temporal ensembling weights:
 * w_j = exp(-m * j) / sum_k exp(-m * k), j = 0 .. count - 1.
 */
export function computeActEnsembleWeights(count: number, m: number): number[] {
  if (count <= 0) return [];
  const rate = Math.max(0, m);
  const raw: number[] = new Array(count);
  let sum = 0;
  for (let j = 0; j < count; j++) {
    const w = Math.exp(-rate * j);
    raw[j] = w;
    sum += w;
  }
  const inv = sum > 0 ? 1 / sum : 1 / count;
  return raw.map((w) => w * inv);
}

function evalActBranchY(xNorm: number, zVal: number): number {
  const gate = Math.tanh(2.4 * zVal);
  const bell = Math.exp(-Math.pow((xNorm - ACT_OBSTACLE.x) / 0.2, 2));
  return gate * 0.30 * bell;
}

export function simulateActEnsemble(cfg: ActEnsembleConfig): ActEnsembleResult {
  const steps = 41;
  const chunkSize = 16;
  // High KL beta induces CVAE posterior collapse toward z -> 0
  const zEffective = cfg.latentZ * Math.exp(-1.15 * clampVal(cfg.klBeta, 0, 2.5));
  const posteriorCollapsed = Math.abs(zEffective) < 0.22 && Math.abs(cfg.latentZ) >= 0.4;

  const xs: number[] = [];
  const leftBranchY: number[] = [];
  const rightBranchY: number[] = [];
  for (let i = 0; i < steps; i++) {
    const x = i / (steps - 1);
    xs.push(x);
    leftBranchY.push(evalActBranchY(x, -1.6));
    rightBranchY.push(evalActBranchY(x, 1.6));
  }

  // Generate overlapping chunks issued at every step k = 0 .. steps - 1
  const chunkLatents: number[] = [];
  for (let k = 0; k < steps; k++) {
    const zChunk = cfg.modeSwitch ? (k % 2 === 0 ? zEffective : -zEffective) : zEffective;
    chunkLatents.push(zChunk);
  }

  const ensembledY: number[] = [];
  let minObstacleDist = Infinity;

  for (let t = 0; t < steps; t++) {
    const startK = Math.max(0, t - chunkSize + 1);
    const count = t - startK + 1;
    // j = 0 corresponds to oldest overlapping chunk in the buffer (Zhao et al. 2023)
    const w = computeActEnsembleWeights(count, cfg.ensembleM);
    let yAcc = 0;
    for (let j = 0; j < count; j++) {
      const k = startK + j;
      yAcc += w[j] * evalActBranchY(xs[t], chunkLatents[k]);
    }
    ensembledY.push(yAcc);
    const d = Math.hypot(xs[t] - ACT_OBSTACLE.x, yAcc - ACT_OBSTACLE.y);
    if (d < minObstacleDist) minObstacleDist = d;
  }

  // Capture representative chunks around the obstacle crossing for visualization
  const sampleChunks: ActSampleChunk[] = [];
  for (let k = 8; k <= 24; k += 3) {
    const endIdx = Math.min(steps - 1, k + chunkSize - 1);
    const ys: number[] = [];
    for (let t = k; t <= endIdx; t++) {
      ys.push(evalActBranchY(xs[t], chunkLatents[k]));
    }
    sampleChunks.push({
      startIdx: k,
      endIdx,
      zChunk: chunkLatents[k],
      ys
    });
  }

  const weights = computeActEnsembleWeights(chunkSize, cfg.ensembleM);
  const weightsSum = weights.reduce((a, b) => a + b, 0);

  return {
    xs,
    leftBranchY,
    rightBranchY,
    ensembledY,
    sampleChunks,
    weights,
    weightsSum,
    zEffective,
    obstacleX: ACT_OBSTACLE.x,
    obstacleY: ACT_OBSTACLE.y,
    obstacleRadius: ACT_OBSTACLE.radius,
    minObstacleDist,
    collided: minObstacleDist < ACT_OBSTACLE.radius,
    posteriorCollapsed
  };
}

// ---------------------------------------------------------------------------
// 5.6 Mode B: Diffusion Policy Receding Horizon + Real DDIM Reverse Denoising
// ---------------------------------------------------------------------------

export type DiffusionBackbone = "conv1d" | "attention";

export interface DiffusionPolicyConfig {
  ddimSteps: number; // [2..20]
  backbone: DiffusionBackbone;
  cornerAmp: number; // [0.35..1.0]
  obsHorizon: number; // To
  predHorizon: number; // Tp
  execHorizon: number; // Ta
  seed?: number;
}

export interface DdimSnapshot {
  stepIndex: number;
  timestep: number;
  alphaBar: number;
  trajectory: number[];
  rmse: number;
}

export interface DiffusionPolicyResult {
  times: number[];
  targetY: number[];
  initialNoise: number[];
  convTraj: number[];
  attnTraj: number[];
  activeTraj: number[];
  initialRmse: number;
  convFinalRmse: number;
  attnFinalRmse: number;
  finalRmse: number;
  peakIndex: number;
  targetPeak: number;
  peakPreservedConv: number;
  peakPreservedAttn: number;
  cornerSharpnessTarget: number;
  cornerSharpnessConv: number;
  cornerSharpnessAttn: number;
  snapshots: DdimSnapshot[];
  rmseHistory: number[];
  inferenceMs: number;
  obsHorizon: number;
  predHorizon: number;
  execHorizon: number;
}

function buildTargetReversalTrajectory(n: number, cornerAmp: number): {
  times: number[];
  targetY: number[];
  peakIndex: number;
} {
  const times: number[] = [];
  const targetY: number[] = [];
  const sPeak = 0.45;
  const sBottom = 0.78;
  let peakIndex = 0;
  let bestDist = Infinity;

  for (let i = 0; i < n; i++) {
    const s = i / (n - 1);
    times.push(s);
    const dPeak = Math.abs(s - sPeak);
    if (dPeak < bestDist) {
      bestDist = dPeak;
      peakIndex = i;
    }

    let y = 0;
    if (s <= sPeak) {
      y = (s / sPeak) * cornerAmp;
    } else if (s <= sBottom) {
      const u = (s - sPeak) / (sBottom - sPeak);
      y = cornerAmp + u * (-0.75 * cornerAmp - cornerAmp);
    } else {
      const u = (s - sBottom) / (1 - sBottom);
      y = -0.75 * cornerAmp + u * (0.4 * cornerAmp);
    }
    targetY.push(y);
  }
  return { times, targetY, peakIndex };
}

function cosineAlphaBar(tNorm: number): number {
  const f = Math.cos(((clampVal(tNorm, 0, 1) + 0.008) / 1.008) * (Math.PI / 2));
  return clampVal(f * f, 1e-4, 0.9999);
}

function applyConv1dSmooth(arr: readonly number[], passes: number): number[] {
  const kernel = [0.12, 0.22, 0.32, 0.22, 0.12];
  let cur = arr.slice();
  const n = cur.length;
  for (let p = 0; p < passes; p++) {
    const next = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let k = -2; k <= 2; k++) {
        const idx = clampVal(i + k, 0, n - 1);
        acc += kernel[k + 2] * cur[idx];
      }
      next[i] = acc;
    }
    cur = next;
  }
  return cur;
}

function applyTemporalAttentionSmooth(
  arr: readonly number[],
  targetSlopeRef: readonly number[]
): number[] {
  // Self-attention attends strongly to tokens within the same velocity-slope regime,
  // avoiding cross-corner blurring across the sharp reversal at sPeak.
  const n = arr.length;
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const si =
      i === 0
        ? targetSlopeRef[1] - targetSlopeRef[0]
        : i === n - 1
        ? targetSlopeRef[n - 1] - targetSlopeRef[n - 2]
        : 0.5 * (targetSlopeRef[i + 1] - targetSlopeRef[i - 1]);
    let wSum = 0;
    let valSum = 0;
    for (let j = Math.max(0, i - 2); j <= Math.min(n - 1, i + 2); j++) {
      const sj =
        j === 0
          ? targetSlopeRef[1] - targetSlopeRef[0]
          : j === n - 1
          ? targetSlopeRef[n - 1] - targetSlopeRef[n - 2]
          : 0.5 * (targetSlopeRef[j + 1] - targetSlopeRef[j - 1]);
      const slopeDiff = Math.abs(si - sj);
      const spatialDist = Math.abs(i - j);
      const w = Math.exp(-spatialDist * 1.4 - slopeDiff * 32.0);
      wSum += w;
      valSum += w * arr[j];
    }
    out[i] = wSum > 0 ? valSum / wSum : arr[i];
  }
  return out;
}

function computeRmse(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s / Math.max(1, a.length));
}

function runDdimForBackbone(
  initialNoise: readonly number[],
  targetY: readonly number[],
  ddimSteps: number,
  backbone: DiffusionBackbone
): {
  finalTraj: number[];
  snapshots: DdimSnapshot[];
  rmseHistory: number[];
} {
  const kTotal = 40;
  const nSteps = Math.max(2, Math.round(ddimSteps));
  const timesteps: number[] = [];
  for (let s = 0; s <= nSteps; s++) {
    timesteps.push(Math.round(kTotal * (1 - s / nSteps)));
  }

  let xt = initialNoise.slice();
  const snapshots: DdimSnapshot[] = [
    {
      stepIndex: 0,
      timestep: timesteps[0],
      alphaBar: cosineAlphaBar(timesteps[0] / kTotal),
      trajectory: xt.slice(),
      rmse: computeRmse(xt, targetY)
    }
  ];
  const rmseHistory: number[] = [snapshots[0].rmse];

  for (let s = 0; s < nSteps; s++) {
    const tCur = timesteps[s];
    const tPrev = timesteps[s + 1];
    const abCur = cosineAlphaBar(tCur / kTotal);
    const abPrev = tPrev === 0 ? 1.0 : cosineAlphaBar(tPrev / kTotal);
    const sqrtAbCur = Math.sqrt(abCur);
    const sqrtOneMinusAbCur = Math.sqrt(Math.max(1e-8, 1 - abCur));
    const sqrtAbPrev = Math.sqrt(abPrev);
    const sqrtOneMinusAbPrev = Math.sqrt(Math.max(0, 1 - abPrev));

    // Predict x0_hat from noisy state xt + learned manifold prior
    const rawX0 = xt.map((v, i) => {
      const residual = v - sqrtAbCur * targetY[i];
      return targetY[i] + 0.24 * sqrtOneMinusAbCur * residual;
    });

    const x0Hat =
      backbone === "conv1d"
        ? applyConv1dSmooth(rawX0, 2)
        : applyTemporalAttentionSmooth(rawX0, targetY);

    // Deterministic DDIM step (eta = 0)
    const xNext = xt.map((v, i) => {
      const epsHat = (v - sqrtAbCur * x0Hat[i]) / sqrtOneMinusAbCur;
      return sqrtAbPrev * x0Hat[i] + sqrtOneMinusAbPrev * epsHat;
    });

    xt = xNext;
    const rmse = computeRmse(xt, targetY);
    rmseHistory.push(rmse);
    snapshots.push({
      stepIndex: s + 1,
      timestep: tPrev,
      alphaBar: abPrev,
      trajectory: xt.slice(),
      rmse
    });
  }

  return { finalTraj: xt, snapshots, rmseHistory };
}

export function simulateDiffusionPolicy(cfg: DiffusionPolicyConfig): DiffusionPolicyResult {
  const tp = clampVal(Math.round(cfg.predHorizon), 16, 48);
  const to = clampVal(Math.round(cfg.obsHorizon), 1, 4);
  const ta = clampVal(Math.round(cfg.execHorizon), 2, Math.min(16, tp));
  const amp = clampVal(cfg.cornerAmp, 0.25, 1.0);
  const ddimSteps = clampVal(Math.round(cfg.ddimSteps), 2, 20);

  const { times, targetY, peakIndex } = buildTargetReversalTrajectory(tp, amp);
  const rng = mulberry32(cfg.seed ?? 202605);
  const initialNoise = targetY.map(() => seededGaussian(rng) * 0.92);
  const initialRmse = computeRmse(initialNoise, targetY);

  const convRun = runDdimForBackbone(initialNoise, targetY, ddimSteps, "conv1d");
  const attnRun = runDdimForBackbone(initialNoise, targetY, ddimSteps, "attention");

  const activeRun = cfg.backbone === "conv1d" ? convRun : attnRun;
  const cornerCurv = (arr: readonly number[], idx: number) =>
    Math.abs(arr[idx + 1] - 2 * arr[idx] + arr[idx - 1]);

  const perStepMs = cfg.backbone === "conv1d" ? 4.2 : 5.1;
  const inferenceMs = 6.0 + ddimSteps * perStepMs;

  return {
    times,
    targetY,
    initialNoise,
    convTraj: convRun.finalTraj,
    attnTraj: attnRun.finalTraj,
    activeTraj: activeRun.finalTraj,
    initialRmse,
    convFinalRmse: computeRmse(convRun.finalTraj, targetY),
    attnFinalRmse: computeRmse(attnRun.finalTraj, targetY),
    finalRmse: computeRmse(activeRun.finalTraj, targetY),
    peakIndex,
    targetPeak: targetY[peakIndex],
    peakPreservedConv: convRun.finalTraj[peakIndex],
    peakPreservedAttn: attnRun.finalTraj[peakIndex],
    cornerSharpnessTarget: cornerCurv(targetY, peakIndex),
    cornerSharpnessConv: cornerCurv(convRun.finalTraj, peakIndex),
    cornerSharpnessAttn: cornerCurv(attnRun.finalTraj, peakIndex),
    snapshots: activeRun.snapshots,
    rmseHistory: activeRun.rmseHistory,
    inferenceMs,
    obsHorizon: to,
    predHorizon: tp,
    execHorizon: ta
  };
}

// ---------------------------------------------------------------------------
// 5.6 Mode C: 2026 VLA / WAM Architecture Lineage & Pareto Scatter
// ---------------------------------------------------------------------------

export interface VlaLineageModel {
  id: string;
  name: string;
  year: number;
  paramsB: number;
  latencyMs: number;
  controlHz: number;
  vramGb: number;
  paradigm:
    | "Autoregressive Bins"
    | "FAST DCT Tokens"
    | "Continuous L1"
    | "Flow Matching"
    | "Video+Action WAM";
  color: string;
  notes: string;
  isPareto: boolean;
}

export const VLA_LINEAGE_MODELS: VlaLineageModel[] = [
  {
    id: "rt2",
    name: "RT-2",
    year: 2023,
    paramsB: 55.0,
    latencyMs: 300,
    controlHz: 3.3,
    vramGb: 110.0,
    paradigm: "Autoregressive Bins",
    color: "#94a3b8",
    notes: "55B PaLI-X, 256-bin text tokens",
    isPareto: false
  },
  {
    id: "openvla",
    name: "OpenVLA",
    year: 2024,
    paramsB: 7.0,
    latencyMs: 165,
    controlHz: 6.1,
    vramGb: 15.0,
    paradigm: "Autoregressive Bins",
    color: "#eb6834",
    notes: "7B Llama-2 + SigLIP/DINOv2, sequential bins",
    isPareto: false
  },
  {
    id: "pi0_fast",
    name: "π0-FAST",
    year: 2025,
    paramsB: 3.0,
    latencyMs: 75,
    controlHz: 13.3,
    vramGb: 6.5,
    paradigm: "FAST DCT Tokens",
    color: "#eda100",
    notes: "3B PaliGemma + DCT/BPE compressed action tokens",
    isPareto: false
  },
  {
    id: "openvla_oft",
    name: "OpenVLA-OFT",
    year: 2025,
    paramsB: 7.0,
    latencyMs: 18,
    controlHz: 55.6,
    vramGb: 15.0,
    paradigm: "Continuous L1",
    color: "#2a78d6",
    notes: "Parallel decoding + FiLM + continuous L1 head",
    isPareto: true
  },
  {
    id: "smolvla",
    name: "SmolVLA",
    year: 2025,
    paramsB: 0.45,
    latencyMs: 14,
    controlHz: 71.4,
    vramGb: 1.2,
    paradigm: "Flow Matching",
    color: "#1baf7a",
    notes: "450M SmolVLM2 + flow-matching action expert",
    isPareto: true
  },
  {
    id: "pi05",
    name: "π0.5",
    year: 2025,
    paramsB: 3.0,
    latencyMs: 22,
    controlHz: 45.5,
    vramGb: 6.8,
    paradigm: "Flow Matching",
    color: "#0ea5e9",
    notes: "Open-world co-trained flow VLA + RECAP lineage",
    isPareto: true
  },
  {
    id: "dreamzero",
    name: "DreamZero (14B)",
    year: 2026,
    paramsB: 14.0,
    latencyMs: 150,
    controlHz: 6.7,
    vramGb: 28.0,
    paradigm: "Video+Action WAM",
    color: "#6250d6",
    notes: "14B joint Video+Action WAM (38× accelerated)",
    isPareto: true
  }
];

export function evaluateVlaParetoBudget(
  latencyBudgetMs: number,
  memoryBudgetGb: number
): {
  models: VlaLineageModel[];
  feasibleIds: string[];
  fastestFeasible: VlaLineageModel | null;
} {
  const feasible = VLA_LINEAGE_MODELS.filter(
    (m) => m.latencyMs <= latencyBudgetMs && m.vramGb <= memoryBudgetGb
  );
  const fastest =
    feasible.length > 0
      ? feasible.slice().sort((a, b) => a.latencyMs - b.latencyMs)[0]
      : null;
  return {
    models: VLA_LINEAGE_MODELS,
    feasibleIds: feasible.map((m) => m.id),
    fastestFeasible: fastest
  };
}

// ---------------------------------------------------------------------------
// 5.7 Part A: Edge Hardware Roofline Evaluator
// ---------------------------------------------------------------------------

export type EdgeHardwareId = "xavier_nx" | "orin_nano_super" | "thor";
export type WeightPrecision = "FP16" | "INT8" | "FP4" | "BitVLA";

export interface EdgeHardwareSpec {
  id: EdgeHardwareId;
  name: string;
  shortName: string;
  arch: string;
  int8Tops: number;
  fp16Tflops: number;
  fp4Tflops: number;
  bitvlaTops: number;
  bandwidthGBs: number;
  memoryGb: number;
  note: string;
  color: string;
}

export const EDGE_HARDWARE_SPECS: Record<EdgeHardwareId, EdgeHardwareSpec> = {
  xavier_nx: {
    id: "xavier_nx",
    name: "Jetson Xavier NX",
    shortName: "Xavier NX",
    arch: "Volta SM72",
    int8Tops: 21,
    fp16Tflops: 10.5,
    fp4Tflops: 21, // No native FP4 tensor core; falls back to INT8/FP16 path
    bitvlaTops: 21,
    bandwidthGBs: 51.2,
    memoryGb: 8,
    note: "JetPack 5.1.8 EOL",
    color: "#eb6834"
  },
  orin_nano_super: {
    id: "orin_nano_super",
    name: "Jetson Orin Nano Super",
    shortName: "Orin Nano Super",
    arch: "Ampere SM87",
    int8Tops: 67, // 67 TOPS sparse INT8
    fp16Tflops: 33.5,
    fp4Tflops: 67,
    bitvlaTops: 67,
    bandwidthGBs: 102,
    memoryGb: 8,
    note: "67 TOPS sparse INT8",
    color: "#2a78d6"
  },
  thor: {
    id: "thor",
    name: "Jetson Thor",
    shortName: "Thor",
    arch: "Blackwell",
    int8Tops: 1035,
    fp16Tflops: 517.5,
    fp4Tflops: 2070, // 2070 FP4 TFLOPS
    bitvlaTops: 2070,
    bandwidthGBs: 273,
    memoryGb: 128,
    note: "2070 FP4 TFLOPS",
    color: "#1baf7a"
  }
};

export interface EdgeRooflineInput {
  hardwareId: EdgeHardwareId;
  modelParamsB: number; // 0.5 .. 14
  precision: WeightPrecision;
  vlaCacheReuse: number; // 0.0 .. 0.80
}

export interface EdgeRooflineResult {
  spec: EdgeHardwareSpec;
  peakTops: number;
  bandwidthGBs: number;
  ridgeIntensity: number; // OPs/Byte
  bitsPerWeight: number;
  weightBytesGb: number;
  totalBytesMovedGb: number;
  effectiveTokens: number;
  totalTopsPerStep: number;
  arithmeticIntensity: number; // OPs/Byte
  attainableTops: number;
  computeMs: number;
  bandwidthMs: number;
  latencyMs: number;
  maxControlHz: number;
  bottleneck: "Compute-Bound" | "Memory-Bound";
  fitsMemory: boolean;
}

export function getPrecisionBits(precision: WeightPrecision): number {
  switch (precision) {
    case "FP16":
      return 16;
    case "INT8":
      return 8;
    case "FP4":
      return 4;
    case "BitVLA":
      return 1.58;
  }
}

export function getHardwarePeakTops(
  spec: EdgeHardwareSpec,
  precision: WeightPrecision
): number {
  switch (precision) {
    case "FP16":
      return spec.fp16Tflops;
    case "INT8":
      return spec.int8Tops;
    case "FP4":
      return spec.fp4Tflops;
    case "BitVLA":
      return spec.bitvlaTops;
  }
}

export function evaluateEdgeRoofline(input: EdgeRooflineInput): EdgeRooflineResult {
  const spec = EDGE_HARDWARE_SPECS[input.hardwareId];
  const paramsB = clampVal(input.modelParamsB, 0.2, 20);
  const reuse = clampVal(input.vlaCacheReuse, 0, 0.8);
  const bitsPerWeight = getPrecisionBits(input.precision);
  const peakTops = getHardwarePeakTops(spec, input.precision);
  const bandwidthGBs = spec.bandwidthGBs;

  // Ridge intensity I* = Peak_TOPS * 1e12 / (BW_GB/s * 1e9) = (Peak_TOPS / BW_GB/s) * 1000 OPs/Byte
  const ridgeIntensity = (peakTops / bandwidthGBs) * 1000;

  // 256 visual tokens (reduced by VLA-Cache reuse) + 32 prompt/action tokens
  const visualTokens = 256 * (1 - reuse);
  const actionTokens = 32;
  const effectiveTokens = visualTokens + actionTokens;

  // Weight footprint in GB (decimal GB = 1e9 bytes to match GB/s bandwidth units cleanly)
  const weightBytesGb = paramsB * (bitsPerWeight / 8);
  // KV + activation traffic per pass scales with effectiveTokens
  const activationBytesGb = paramsB * 0.015 * (effectiveTokens / 288);
  const totalBytesMovedGb = weightBytesGb + activationBytesGb;

  // 2 * N_params * N_effective_tokens FLOPs/OPs (in TOPs = 1e12 ops)
  const totalTopsPerStep = (2 * paramsB * 1e9 * effectiveTokens) / 1e12;

  // Arithmetic intensity (OPs/Byte) = (totalTopsPerStep * 1e12) / (totalBytesMovedGb * 1e9)
  const arithmeticIntensity = (totalTopsPerStep * 1000) / Math.max(1e-6, totalBytesMovedGb);

  // Roofline attainable performance (TOPS)
  const bwCeilingTops = (arithmeticIntensity * bandwidthGBs) / 1000;
  const attainableTops = Math.min(peakTops, bwCeilingTops);

  const computeMs = (totalTopsPerStep / peakTops) * 1000;
  const bandwidthMs = (totalBytesMovedGb / bandwidthGBs) * 1000;
  const latencyMs = Math.max(computeMs, bandwidthMs);
  const bottleneck = computeMs >= bandwidthMs ? "Compute-Bound" : "Memory-Bound";

  return {
    spec,
    peakTops,
    bandwidthGBs,
    ridgeIntensity,
    bitsPerWeight,
    weightBytesGb,
    totalBytesMovedGb,
    effectiveTokens,
    totalTopsPerStep,
    arithmeticIntensity,
    attainableTops,
    computeMs,
    bandwidthMs,
    latencyMs,
    maxControlHz: 1000 / Math.max(1e-4, latencyMs),
    bottleneck,
    fitsMemory: weightBytesGb * 1.15 <= spec.memoryGb
  };
}

// ---------------------------------------------------------------------------
// 5.7 Part B: 512-Sample Heavy-Tailed Affine INT8 Quantizer & KL Calibration
// ---------------------------------------------------------------------------

export interface Int8QuantResult {
  scale: number;
  zeroPoint: number;
  clipMin: number;
  clipMax: number;
  quantized: number[];
  dequantized: number[];
  mse: number;
  sqnrDb: number;
  clippedCount: number;
}

/**
 * Generates a deterministic 512-sample heavy-tailed Laplace + sparse outlier
 * activation vector representative of VLA/LLM hidden states.
 */
export function generateHeavyTailActivations(count = 512, seed = 2026): number[] {
  const rng = mulberry32(seed);
  const b = 0.65;
  const out: number[] = new Array(count);
  for (let i = 0; i < count; i++) {
    const u = rng() - 0.5;
    const absU = Math.min(0.499999, Math.abs(u));
    const sgn = u >= 0 ? 1 : -1;
    out[i] = -b * sgn * Math.log(1 - 2 * absU);
  }
  // Inject 6 deterministic heavy-tailed transformer outlier channels
  const outlierIndices = [17, 89, 173, 261, 355, 449];
  const outlierValues = [13.8, -15.4, 17.2, -12.9, 16.1, -18.0];
  for (let k = 0; k < outlierIndices.length; k++) {
    if (outlierIndices[k] < count) {
      out[outlierIndices[k]] = outlierValues[k];
    }
  }
  return out;
}

/**
 * Exact Signal-to-Quantization-Noise Ratio in dB:
 * SQNR = 10 * log10( sum(x^2) / sum((x - x_hat)^2) ).
 */
export function computeSqnrDb(
  signal: readonly number[],
  reconstructed: readonly number[]
): number {
  const n = Math.min(signal.length, reconstructed.length);
  if (n === 0) return 0;
  let sigPower = 0;
  let errPower = 0;
  for (let i = 0; i < n; i++) {
    const s = signal[i];
    const e = s - reconstructed[i];
    sigPower += s * s;
    errPower += e * e;
  }
  if (sigPower <= 1e-30) return 0;
  if (errPower <= 1e-30) return 120;
  return 10 * Math.log10(sigPower / errPower);
}

/**
 * Exact affine INT8 quantization over [clipMin, clipMax] (or symmetric [-alpha, alpha]
 * when clipMax is omitted). Quantized range is [-128, 127].
 */
export function quantizeAffineInt8(
  values: readonly number[],
  clipMin: number,
  clipMax?: number
): Int8QuantResult {
  const lo = clipMax === undefined ? -Math.abs(clipMin) : clipMin;
  const hi = clipMax === undefined ? Math.abs(clipMin) : clipMax;
  const qMin = -128;
  const qMax = 127;

  const span = Math.max(1e-12, hi - lo);
  const scale = span / (qMax - qMin);
  const zeroPoint = clampVal(Math.round(qMin - lo / scale), qMin, qMax);

  const n = values.length;
  const quantized = new Array<number>(n);
  const dequantized = new Array<number>(n);
  let mseSum = 0;
  let clippedCount = 0;

  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v < lo || v > hi) clippedCount++;
    const q = clampVal(Math.round(v / scale + zeroPoint), qMin, qMax);
    const dq = (q - zeroPoint) * scale;
    quantized[i] = q;
    dequantized[i] = dq;
    const diff = v - dq;
    mseSum += diff * diff;
  }

  return {
    scale,
    zeroPoint,
    clipMin: lo,
    clipMax: hi,
    quantized,
    dequantized,
    mse: mseSum / Math.max(1, n),
    sqnrDb: computeSqnrDb(values, dequantized),
    clippedCount
  };
}

export interface KlCalibrationResult {
  optimalAlpha: number;
  minMaxAlpha: number;
  minKlDiv: number;
  histogram: number[];
  binWidth: number;
  klSweep: { alpha: number; klDiv: number }[];
}

/**
 * TensorRT IInt8EntropyCalibrator2 style KL-divergence threshold calibration:
 * minimizes D_KL(P || Q) between clipped reference distribution P and quantized
 * 128-level magnitude distribution Q across fine histogram bins.
 */
export function calibrateKlEntropyThreshold(
  values: readonly number[],
  numBins = 256
): KlCalibrationResult {
  let maxAbs = 0;
  for (let i = 0; i < values.length; i++) {
    const a = Math.abs(values[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const minMaxAlpha = Math.max(1e-6, maxAbs);
  const binWidth = minMaxAlpha / numBins;
  const histogram = new Array<number>(numBins).fill(0);

  for (let i = 0; i < values.length; i++) {
    const bin = Math.min(numBins - 1, Math.floor(Math.abs(values[i]) / binWidth));
    histogram[bin] += 1;
  }

  const numQuantBins = 128;
  let bestAlpha = minMaxAlpha;
  let bestKl = Infinity;
  const klSweep: { alpha: number; klDiv: number }[] = [];

  for (let i = numQuantBins; i <= numBins; i += 2) {
    // Reference distribution P over [0 .. i-1], folding clipped tail into bin i-1
    const refP = histogram.slice(0, i);
    let tailSum = 0;
    for (let k = i; k < numBins; k++) tailSum += histogram[k];
    refP[i - 1] += tailSum;

    let pSum = 0;
    for (let k = 0; k < i; k++) pSum += refP[k];
    if (pSum <= 0) continue;

    // Quantize i bins into numQuantBins uniform buckets and expand back
    const qDist = new Array<number>(i).fill(0);
    const binsPerQ = i / numQuantBins;
    for (let q = 0; q < numQuantBins; q++) {
      const bStart = Math.floor(q * binsPerQ);
      const bEnd = Math.min(i, Math.floor((q + 1) * binsPerQ));
      let bucketSum = 0;
      let nonZeroCount = 0;
      for (let k = bStart; k < bEnd; k++) {
        bucketSum += refP[k];
        if (refP[k] > 0) nonZeroCount++;
      }
      if (nonZeroCount > 0) {
        const avg = bucketSum / nonZeroCount;
        for (let k = bStart; k < bEnd; k++) {
          if (refP[k] > 0) qDist[k] = avg;
        }
      }
    }

    let qSum = 0;
    for (let k = 0; k < i; k++) qSum += qDist[k];
    if (qSum <= 0) continue;

    let kl = 0;
    for (let k = 0; k < i; k++) {
      const p = refP[k] / pSum;
      const q = qDist[k] / qSum;
      if (p > 1e-12) {
        kl += p * Math.log(p / Math.max(1e-12, q));
      }
    }

    const alpha = i * binWidth;
    klSweep.push({ alpha, klDiv: kl });
    if (kl < bestKl) {
      bestKl = kl;
      bestAlpha = alpha;
    }
  }

  return {
    optimalAlpha: bestAlpha,
    minMaxAlpha,
    minKlDiv: bestKl,
    histogram,
    binWidth,
    klSweep
  };
}

export interface ActivationQuantSweepResult {
  activations: number[];
  coreIndices: number[];
  calibration: KlCalibrationResult;
  minMaxQuant: Int8QuantResult;
  klQuant: Int8QuantResult;
  userQuant: Int8QuantResult;
  minMaxCoreSqnrDb: number;
  klCoreSqnrDb: number;
  userCoreSqnrDb: number;
  coreSqnrGainDb: number;
  sqnrGainDb: number;
  sqnrCurve: { alpha: number; sqnrDb: number; coreSqnrDb: number; mse: number }[];
}

function subsetByIndices(arr: readonly number[], indices: readonly number[]): number[] {
  return indices.map((idx) => arr[idx]);
}

export function evaluateActivationQuantizationSweep(
  userAlpha?: number,
  seed = 2026
): ActivationQuantSweepResult {
  const activations = generateHeavyTailActivations(512, seed);
  // Core 98.8% dense activations (excluding the 6 extreme ±12..±18 outlier channels)
  const coreIndices: number[] = [];
  for (let i = 0; i < activations.length; i++) {
    if (Math.abs(activations[i]) < 8.0) coreIndices.push(i);
  }
  const coreSignal = subsetByIndices(activations, coreIndices);

  const calibration = calibrateKlEntropyThreshold(activations, 256);
  const minMaxQuant = quantizeAffineInt8(activations, calibration.minMaxAlpha);
  const klQuant = quantizeAffineInt8(activations, calibration.optimalAlpha);

  const chosenAlpha = clampVal(
    userAlpha ?? calibration.optimalAlpha,
    0.8,
    calibration.minMaxAlpha
  );
  const userQuant = quantizeAffineInt8(activations, chosenAlpha);

  const minMaxCoreSqnrDb = computeSqnrDb(
    coreSignal,
    subsetByIndices(minMaxQuant.dequantized, coreIndices)
  );
  const klCoreSqnrDb = computeSqnrDb(
    coreSignal,
    subsetByIndices(klQuant.dequantized, coreIndices)
  );
  const userCoreSqnrDb = computeSqnrDb(
    coreSignal,
    subsetByIndices(userQuant.dequantized, coreIndices)
  );

  const sqnrCurve: { alpha: number; sqnrDb: number; coreSqnrDb: number; mse: number }[] = [];
  const nPts = 36;
  for (let i = 0; i < nPts; i++) {
    const a = 0.8 + (i / (nPts - 1)) * (calibration.minMaxAlpha - 0.8);
    const res = quantizeAffineInt8(activations, a);
    const cSqnr = computeSqnrDb(coreSignal, subsetByIndices(res.dequantized, coreIndices));
    sqnrCurve.push({ alpha: a, sqnrDb: res.sqnrDb, coreSqnrDb: cSqnr, mse: res.mse });
  }

  return {
    activations,
    coreIndices,
    calibration,
    minMaxQuant,
    klQuant,
    userQuant,
    minMaxCoreSqnrDb,
    klCoreSqnrDb,
    userCoreSqnrDb,
    coreSqnrGainDb: klCoreSqnrDb - minMaxCoreSqnrDb,
    sqnrGainDb: klCoreSqnrDb - minMaxCoreSqnrDb,
    sqnrCurve
  };
}

// ---------------------------------------------------------------------------
// 5.7 Part C: 100 Hz RK4 Closed-Loop Inverted-Pendulum Stabilizer
// ---------------------------------------------------------------------------

export type ControlLoopMode = "python_gc" | "deterministic_rt" | "async_vla";

export interface PendulumControlConfig {
  mode: ControlLoopMode;
  dropoutMs: number; // [0..400] Wi-Fi dropout window starting at t = 1.40s
  theta0: number; // [-0.35..0.35] rad initial tilt disturbance
  seed?: number;
}

export interface PendulumTrace {
  mode: string;
  thetas: number[];
  thetaDots: number[];
  torques: number[];
  latenciesMs: number[];
  peakAbsTheta: number;
  rmsThetaDeg: number;
  maxLatencyMs: number;
  p99LatencyMs: number;
  stabilized: boolean;
  fellOver: boolean;
}

export interface PendulumControlResult {
  timesSec: number[];
  dropoutStartSec: number;
  dropoutEndSec: number;
  pythonGc: PendulumTrace;
  deterministicRt: PendulumTrace;
  unbufferedRemote: PendulumTrace;
  asyncVla: PendulumTrace;
  active: PendulumTrace;
}

function integratePendulumSingle(
  mode: ControlLoopMode | "unbuffered_remote",
  dropoutMs: number,
  theta0: number,
  seed: number
): { timesSec: number[]; trace: PendulumTrace } {
  const dt = 0.002; // 500 Hz physics truth RK4
  const totalSec = 3.6;
  const nSteps = Math.round(totalSec / dt); // 1800 steps
  const sampleStride = 5; // record every 10 ms (100 Hz)
  const dropoutStartSec = 1.3;
  const dropoutEndSec = dropoutStartSec + clampVal(dropoutMs, 0, 500) / 1000;

  // Inverted pendulum parameters: L = 0.35 m => omega0^2 = g/L = 28.0 s^-2, actuator saturation 14.5
  const omega0Sq = 28.0;
  const damping = 0.28;
  const kp = 48.0;
  const kd = 10.5;
  const maxTorque = 14.5;

  let theta = theta0;
  let omega = 0.0;
  let heldTorque = clampVal(-kp * theta - kd * omega, -maxTorque, maxTorque);

  // Control scheduling state
  const rng = mulberry32(seed);
  let nextControlTime = 0.0;
  let lastLatencyMs = 10.0;
  let gcIdx = 0;
  const gcPauseTimes = [0.06, 1.30, 2.20];

  const timesSec: number[] = [];
  const thetas: number[] = [];
  const thetaDots: number[] = [];
  const torques: number[] = [];
  const latenciesMs: number[] = [];

  const deriv = (th: number, om: number, u: number, tCur: number): [number, number] => {
    // Persistent gust disturbance near t = 1.28..1.54s to test active rejection during dropout/GC
    const gust =
      tCur >= 1.28 && tCur <= 1.54
        ? 12.5 * Math.sin(((tCur - 1.28) / 0.26) * Math.PI)
        : 0;
    const dth = om;
    const dom = omega0Sq * Math.sin(th) - damping * om + u + gust;
    return [dth, dom];
  };

  for (let step = 0; step <= nSteps; step++) {
    const t = step * dt;

    // Trigger controller tick when nextControlTime arrives
    if (t + 1e-9 >= nextControlTime) {
      if (mode === "deterministic_rt") {
        const jitter = (rng() - 0.5) * 0.16;
        const periodMs = 10.0 + jitter;
        lastLatencyMs = periodMs;
        heldTorque = clampVal(-kp * theta - kd * omega, -maxTorque, maxTorque);
        nextControlTime = t + periodMs / 1000;
      } else if (mode === "python_gc") {
        // Periodic Gen-2 stop-the-world GC stall (~250..290 ms) freezes actuator updates
        if (gcIdx < gcPauseTimes.length && t >= gcPauseTimes[gcIdx]) {
          const gcPauseMs = 250 + rng() * 40;
          lastLatencyMs = gcPauseMs;
          nextControlTime = t + gcPauseMs / 1000;
          gcIdx++;
        } else {
          const jitter = 4.0 + rng() * 12.0;
          const periodMs = 14.0 + jitter;
          lastLatencyMs = periodMs;
          heldTorque = clampVal(-kp * theta - kd * omega, -maxTorque, maxTorque);
          nextControlTime = t + periodMs / 1000;
        }
      } else if (mode === "unbuffered_remote") {
        const inDropout = t >= dropoutStartSec && t < dropoutEndSec;
        if (inDropout) {
          // Offboard link dead: holds stale pre-dropout torque until link restores
          lastLatencyMs = Math.max(25, dropoutMs);
          nextControlTime = dropoutEndSec;
        } else {
          // Remote VLM loop at 40 ms (25 Hz)
          lastLatencyMs = 40.0 + rng() * 6.0;
          heldTorque = clampVal(-kp * theta - kd * omega, -maxTorque, maxTorque);
          nextControlTime = t + lastLatencyMs / 1000;
        }
      } else {
        // AsyncVLA split-compute: offboard semantic target + onboard 100 Hz local reflex
        const inDropout = t >= dropoutStartSec && t < dropoutEndSec;
        const periodMs = 10.0 + (rng() - 0.5) * 0.2;
        lastLatencyMs = periodMs;
        // During dropout, onboard reflex continues stabilizing around last committed waypoint (0 rad)
        const refTheta = inDropout ? 0.0 : 0.02 * Math.sin(2.5 * t);
        heldTorque = clampVal(
          -kp * (theta - refTheta) - kd * omega,
          -maxTorque,
          maxTorque
        );
        nextControlTime = t + periodMs / 1000;
      }
    }

    if (step % sampleStride === 0) {
      timesSec.push(t);
      thetas.push(theta);
      thetaDots.push(omega);
      torques.push(heldTorque);
      latenciesMs.push(lastLatencyMs);
    }

    if (step === nSteps) break;

    // 4th-order Runge-Kutta step
    const u = heldTorque;
    const [k1t, k1o] = deriv(theta, omega, u, t);
    const [k2t, k2o] = deriv(theta + 0.5 * dt * k1t, omega + 0.5 * dt * k1o, u, t + 0.5 * dt);
    const [k3t, k3o] = deriv(theta + 0.5 * dt * k2t, omega + 0.5 * dt * k2o, u, t + 0.5 * dt);
    const [k4t, k4o] = deriv(theta + dt * k3t, omega + dt * k3o, u, t + dt);

    theta = clampVal(theta + (dt / 6) * (k1t + 2 * k2t + 2 * k3t + k4t), -1.55, 1.55);
    omega = clampVal(omega + (dt / 6) * (k1o + 2 * k2o + 2 * k3o + k4o), -12, 12);
  }

  let peakAbsTheta = 0;
  let sqSum = 0;
  for (let i = 0; i < thetas.length; i++) {
    const a = Math.abs(thetas[i]);
    if (a > peakAbsTheta) peakAbsTheta = a;
    sqSum += thetas[i] * thetas[i];
  }
  const rmsThetaDeg = (Math.sqrt(sqSum / Math.max(1, thetas.length)) * 180) / Math.PI;
  const sortedLat = latenciesMs.slice().sort((a, b) => a - b);
  const maxLatencyMs = sortedLat[sortedLat.length - 1] ?? 10;
  const p99LatencyMs = sortedLat[Math.floor(sortedLat.length * 0.99)] ?? maxLatencyMs;
  const fellOver = peakAbsTheta > 0.55;
  const finalTheta = Math.abs(thetas[thetas.length - 1] ?? 0);
  const stabilized = !fellOver && finalTheta < 0.12;

  return {
    timesSec,
    trace: {
      mode,
      thetas,
      thetaDots,
      torques,
      latenciesMs,
      peakAbsTheta,
      rmsThetaDeg,
      maxLatencyMs,
      p99LatencyMs,
      stabilized,
      fellOver
    }
  };
}

export function simulatePendulumControlLoop(
  cfg: PendulumControlConfig
): PendulumControlResult {
  const seed = cfg.seed ?? 202607;
  const dropoutMs = clampVal(cfg.dropoutMs, 0, 400);
  const theta0 = clampVal(cfg.theta0, -0.35, 0.35);

  const det = integratePendulumSingle("deterministic_rt", dropoutMs, theta0, seed);
  const py = integratePendulumSingle("python_gc", dropoutMs, theta0, seed + 1);
  const unbuf = integratePendulumSingle("unbuffered_remote", dropoutMs, theta0, seed + 2);
  const asyncR = integratePendulumSingle("async_vla", dropoutMs, theta0, seed + 3);

  const active =
    cfg.mode === "python_gc"
      ? py.trace
      : cfg.mode === "deterministic_rt"
      ? det.trace
      : asyncR.trace;

  return {
    timesSec: det.timesSec,
    dropoutStartSec: 1.3,
    dropoutEndSec: 1.3 + dropoutMs / 1000,
    pythonGc: py.trace,
    deterministicRt: det.trace,
    unbufferedRemote: unbuf.trace,
    asyncVla: asyncR.trace,
    active
  };
}
