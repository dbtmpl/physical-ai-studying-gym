/**
 * Spatial Computer Vision, Open-Vocabulary Detection, Neural Fields & Generative Perception Simulation Kernels
 *
 * All solvers are deterministic and implement exact numerical algorithms for:
 * 1. DETR object queries (Hungarian matching) & DINOv2 self-distillation dynamics with centering.
 * 2. Potts/CRF graph cuts (ICM), SAM prompt disambiguation, and multi-frame memory bank tracking.
 * 3. Sparse voxel 3D submanifold convolutions vs dense MACs, Lift-Splat-Shoot (LSS) BEV ray unprojection, and LiDAR fusion.
 * 4. Generative perception Expected Information Gain (EIG), latent diffusion depth ensembles, and closed-loop world model policy bootstrap CI evaluation.
 */

import {
  type Matrix,
  createSeededRng,
  matrixMul,
  matrixTranspose,
  seededNormal,
  symmetricJacobiEigenvalues
} from "./mlTheoryCore";

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function binaryEntropy(p: number): number {
  if (p <= 1e-12 || p >= 1 - 1e-12) return 0;
  return - (p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
}

// ============================================================================
// 1. DETR, DINOv2 Open-Vocabulary & CLIP Visual Reasoning
// ============================================================================

export interface DetrDinoParams {
  nmsIouThresh?: number;
  crowdGap?: number;
  dinoCentering?: boolean;
  dinoTeacherTemp?: number;
  clipQueryIdx?: 0 | 1 | 2;
}

export interface DetrDinoResult {
  gtBoxes: [number, number, number, number][];
  nmsProposals: { box: [number, number, number, number]; score: number; kept: boolean; gtMatch: number }[];
  keptIndices: number[];
  suppressedIndices: number[];
  nmsDuplicates: number;
  nmsMissed: number;
  detrQueries: [number, number, number, number][];
  hungarianPairs: [number, number][];
  hungarianCost: number;
  costMatrix: Matrix;
  dinoTeacherEntropy: number;
  dinoMaxProb: number;
  dinoCenteringActive: boolean;
  dinoProbs: number[];
  clipQueryLabels: string[];
  clipHeatmap: number[][];
  clipMaxSim: number;
  clipMeanSim: number;
}

export function boxIoU(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = (a[2] - a[0]) * (a[3] - a[1]);
  const areaB = (b[2] - b[0]) * (b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function computeDetrDinoOpenVocab(params: DetrDinoParams = {}): DetrDinoResult {
  const nmsIouThresh = clamp(params.nmsIouThresh ?? 0.45, 0.1, 0.9);
  const crowdGap = clamp(params.crowdGap ?? 0.35, 0.05, 1.0);
  const dinoCentering = params.dinoCentering ?? true;
  const dinoTeacherTemp = clamp(params.dinoTeacherTemp ?? 0.04, 0.01, 0.2);

  // 1. Two crowded 2D GT boxes in [0, 1]^2
  const cx0 = 0.5 - 0.17 * crowdGap;
  const cx1 = 0.5 + 0.17 * crowdGap;
  const w = 0.26;
  const h = 0.44;
  const gtBoxes: [number, number, number, number][] = [
    [cx0 - w / 2, 0.48 - h / 2, cx0 + w / 2, 0.48 + h / 2],
    [cx1 - w / 2, 0.52 - h / 2, cx1 + w / 2, 0.52 + h / 2]
  ];

  // 2. 6 anchor proposals (3 around gt[0], 3 around gt[1])
  const rawProposals: { box: [number, number, number, number]; score: number; gtIdx: number }[] = [
    { box: [gtBoxes[0][0] + 0.02, gtBoxes[0][1] - 0.01, gtBoxes[0][2] + 0.02, gtBoxes[0][3] - 0.01], score: 0.94, gtIdx: 0 },
    { box: [gtBoxes[0][0] - 0.01, gtBoxes[0][1] + 0.02, gtBoxes[0][2] - 0.01, gtBoxes[0][3] + 0.02], score: 0.86, gtIdx: 0 },
    { box: [gtBoxes[0][0] + 0.05, gtBoxes[0][1] + 0.04, gtBoxes[0][2] + 0.05, gtBoxes[0][3] + 0.04], score: 0.72, gtIdx: 0 },
    { box: [gtBoxes[1][0] - 0.02, gtBoxes[1][1] + 0.01, gtBoxes[1][2] - 0.02, gtBoxes[1][3] + 0.01], score: 0.91, gtIdx: 1 },
    { box: [gtBoxes[1][0] + 0.01, gtBoxes[1][1] - 0.02, gtBoxes[1][2] + 0.01, gtBoxes[1][3] - 0.02], score: 0.83, gtIdx: 1 },
    { box: [gtBoxes[1][0] - 0.04, gtBoxes[1][1] - 0.03, gtBoxes[1][2] - 0.04, gtBoxes[1][3] - 0.03], score: 0.68, gtIdx: 1 }
  ];

  // Sort proposals by score descending
  const sortedIndices = [0, 1, 2, 3, 4, 5].sort((a, b) => rawProposals[b].score - rawProposals[a].score);
  const keptIndices: number[] = [];
  const suppressedIndices: number[] = [];
  const keptProps: { box: [number, number, number, number]; score: number; gtIdx: number }[] = [];

  for (const idx of sortedIndices) {
    const prop = rawProposals[idx];
    let suppress = false;
    for (const kept of keptProps) {
      if (boxIoU(prop.box, kept.box) >= nmsIouThresh) {
        suppress = true;
        break;
      }
    }
    if (suppress) {
      suppressedIndices.push(idx);
    } else {
      keptIndices.push(idx);
      keptProps.push(prop);
    }
  }

  // Count duplicates and missed GT
  const matchedGt = new Set<number>();
  let nmsDuplicates = 0;
  for (const kept of keptProps) {
    let bestGt = -1;
    let bestIoU = 0;
    for (let g = 0; g < gtBoxes.length; g++) {
      const iou = boxIoU(kept.box, gtBoxes[g]);
      if (iou > bestIoU) {
        bestIoU = iou;
        bestGt = g;
      }
    }
    if (bestIoU >= 0.5) {
      if (matchedGt.has(bestGt)) {
        nmsDuplicates++;
      } else {
        matchedGt.add(bestGt);
      }
    }
  }
  let nmsMissed = 0;
  for (let g = 0; g < gtBoxes.length; g++) {
    let maxIouFound = 0;
    for (const kept of keptProps) {
      maxIouFound = Math.max(maxIouFound, boxIoU(kept.box, gtBoxes[g]));
    }
    if (maxIouFound < 0.4) nmsMissed++;
  }

  const nmsProposals = rawProposals.map((p, i) => ({
    box: p.box,
    score: p.score,
    kept: keptIndices.includes(i),
    gtMatch: p.gtIdx
  }));

  // 3. 4 DETR object queries (2 tight, 2 background)
  const detrQueries: [number, number, number, number][] = [
    [gtBoxes[0][0] + 0.01, gtBoxes[0][1] + 0.01, gtBoxes[0][2] - 0.01, gtBoxes[0][3] - 0.01],
    [gtBoxes[1][0] + 0.01, gtBoxes[1][1] + 0.01, gtBoxes[1][2] - 0.01, gtBoxes[1][3] - 0.01],
    [0.1, 0.1, 0.3, 0.3],
    [0.7, 0.7, 0.9, 0.9]
  ];

  // Build 4x4 cost matrix C[q][t]
  const costMatrix: Matrix = [];
  const clsProb: number[][] = [
    [0.92, 0.05, 0.02, 0.01],
    [0.04, 0.89, 0.05, 0.02],
    [0.08, 0.10, 0.70, 0.12],
    [0.05, 0.06, 0.15, 0.74]
  ];

  for (let q = 0; q < 4; q++) {
    const row: number[] = [];
    for (let t = 0; t < 4; t++) {
      if (t < 2) {
        const iou = boxIoU(detrQueries[q], gtBoxes[t]);
        const l1 = Math.abs(detrQueries[q][0] - gtBoxes[t][0]) +
                   Math.abs(detrQueries[q][1] - gtBoxes[t][1]) +
                   Math.abs(detrQueries[q][2] - gtBoxes[t][2]) +
                   Math.abs(detrQueries[q][3] - gtBoxes[t][3]);
        const cVal = -clsProb[q][t] + 2.0 * (1 - iou) + 1.5 * l1;
        row.push(cVal);
      } else {
        const cVal = 0.4 * (1 - clsProb[q][t]);
        row.push(cVal);
      }
    }
    costMatrix.push(row);
  }

  // Solve exact minimum-cost 1-to-1 permutation over 4! = 24 permutations
  const perms = generatePermutations([0, 1, 2, 3]);
  let minCost = Infinity;
  let bestPerm: number[] = [0, 1, 2, 3];
  for (const p of perms) {
    let cost = 0;
    for (let q = 0; q < 4; q++) {
      cost += costMatrix[q][p[q]];
    }
    if (cost < minCost) {
      minCost = cost;
      bestPerm = p;
    }
  }
  const hungarianPairs: [number, number][] = bestPerm.map((targetIdx, queryIdx) => [queryIdx, targetIdx]);
  const hungarianCost = minCost;

  // 4. 12-step DINOv2 teacher-student self-distillation dynamics over K = 8 prototypes
  // Uses per-prototype EMA centering c_k <- m * c_k + (1 - m) * rawLogit_k.
  const K = 8;
  const bias: number[] = [2.6, 0.28, 0.24, 0.20, 0.16, 0.12, 0.08, 0.04];
  const cVector: number[] = new Array(K).fill(0);
  const emaMomentum = 0.55;
  let centeredLogits: number[] = new Array(K).fill(0);

  for (let step = 0; step < 12; step++) {
    const rawTeacherLogits: number[] = new Array(K);
    for (let k = 0; k < K; k++) {
      // Distinct per-view sample variations across the 12 teacher steps
      const sampleVar =
        0.022 * Math.sin(1.15 * (step + 1) + 0.95 * k) +
        0.014 * Math.cos(0.75 * step - 1.35 * k);
      rawTeacherLogits[k] = bias[k] + sampleVar;
      cVector[k] = emaMomentum * cVector[k] + (1 - emaMomentum) * rawTeacherLogits[k];
    }
    centeredLogits = dinoCentering
      ? rawTeacherLogits.map((l, k) => l - cVector[k])
      : rawTeacherLogits;
  }

  const maxLogit = Math.max(...centeredLogits);
  const tExp = centeredLogits.map((l) => {
    const scaled = (l - maxLogit) / dinoTeacherTemp;
    return Math.exp(clamp(scaled, -40, 40));
  });
  const tSum = tExp.reduce((a, b) => a + b, 0);
  const dinoProbs = tExp.map((v) => v / (tSum || 1));
  const dinoMaxProb = Math.max(...dinoProbs);
  let entropy = 0;
  for (const p of dinoProbs) {
    if (p > 1e-12) entropy -= p * Math.log2(p);
  }
  const dinoTeacherEntropy = entropy;

  // 5. 4x4 patch grid with 4D normalized visual embeddings for 3 semantic regions
  const clipQueryLabels = ["Road", "Vehicle", "Traffic Sign"];
  const textEmbs: number[][] = [
    [0.9, 0.1, 0.0, 0.0],
    [0.0, 0.8, 0.5, 0.1],
    [0.2, 0.1, 0.8, 0.2]
  ];
  for (let t = 0; t < 3; t++) {
    const norm = Math.sqrt(textEmbs[t].reduce((s, x) => s + x * x, 0)) || 1;
    for (let d = 0; d < 4; d++) textEmbs[t][d] /= norm;
  }

  const queryIdx = clamp(params.clipQueryIdx ?? 0, 0, 2);
  const targetText = textEmbs[queryIdx];

  const clipHeatmap: number[][] = [];
  let maxSim = -1;
  let totalSim = 0;
  let countCells = 0;

  for (let r = 0; r < 4; r++) {
    const row: number[] = [];
    for (let c = 0; c < 4; c++) {
      const patchEmb: number[] = [
        r < 2 ? 0.85 : 0.1,
        r >= 2 && c >= 1 && c <= 2 ? 0.75 : 0.1,
        r === 0 && c === 2 ? 0.80 : 0.05,
        0.2
      ];
      const pNorm = Math.sqrt(patchEmb.reduce((s, x) => s + x * x, 0)) || 1;
      for (let d = 0; d < 4; d++) patchEmb[d] /= pNorm;

      let sim = 0;
      for (let d = 0; d < 4; d++) sim += patchEmb[d] * targetText[d];
      row.push(sim);
      maxSim = Math.max(maxSim, sim);
      totalSim += sim;
      countCells++;
    }
    clipHeatmap.push(row);
  }

  return {
    gtBoxes,
    nmsProposals,
    keptIndices,
    suppressedIndices,
    nmsDuplicates,
    nmsMissed,
    detrQueries,
    hungarianPairs,
    hungarianCost,
    costMatrix,
    dinoTeacherEntropy,
    dinoMaxProb,
    dinoCenteringActive: dinoCentering,
    dinoProbs,
    clipQueryLabels,
    clipHeatmap,
    clipMaxSim: maxSim,
    clipMeanSim: totalSim / countCells
  };
}

function generatePermutations(arr: number[]): number[][] {
  if (arr.length <= 1) return [arr];
  const result: number[][] = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = [...arr.slice(0, i), ...arr.slice(i + 1)];
    for (const p of generatePermutations(rest)) {
      result.push([arr[i], ...p]);
    }
  }
  return result;
}

// ============================================================================
// 2. Potts / CRF Graph Cuts, SAM Disambiguation & Video Memory Bank
// ============================================================================

export interface PottsSamParams {
  pottsLambda?: number;
  bilateralSigma?: number;
  samHasNegClick?: boolean;
  memoryBankEnabled?: boolean;
  occlusionFrames?: number;
}

export interface PottsSamResult {
  gtMask: number[][];
  noisyLabels: number[][];
  refinedLabels: number[][];
  energyTrace: number[];
  initialEnergy: number;
  finalEnergy: number;
  initialIou: number;
  refinedIou: number;
  samMasks: { name: string; score: number; entropy: number }[];
  videoTrace: { frame: number; occluded: boolean; noMemIou: number; memBankIou: number }[];
}

export function computePottsMaskSamMemory(params: PottsSamParams = {}): PottsSamResult {
  const pottsLambda = clamp(params.pottsLambda ?? 1.6, 0.0, 5.0);
  const bilateralSigma = clamp(params.bilateralSigma ?? 0.25, 0.05, 1.0);
  const samHasNegClick = params.samHasNegClick ?? false;
  const memoryBankEnabled = params.memoryBankEnabled ?? true;
  const occlusionFrames = clamp(params.occlusionFrames ?? 3, 0, 6);

  const H = 10;
  const W = 10;

  const gtMask: number[][] = Array.from({ length: H }, (_, r) =>
    Array.from({ length: W }, (_, c) => (r >= 3 && r <= 6 && c >= 3 && c <= 6 ? 1 : 0))
  );

  const intensity: number[][] = Array.from({ length: H }, (_, r) =>
    Array.from({ length: W }, (_, c) => (gtMask[r][c] === 1 ? 0.85 : 0.2))
  );

  const rng = createSeededRng(42);
  const noisyLabels: number[][] = Array.from({ length: H }, (_, r) =>
    Array.from({ length: W }, (_, c) => {
      const truth = gtMask[r][c];
      return rng() < 0.18 ? 1 - truth : truth;
    })
  );
  // Unary observations come from the noisy pixelwise classifier (not clean GT),
  // so pottsLambda = 0 leaves speckles intact while bilateral Potts cleans them.
  const unaryObs: number[][] = noisyLabels.map((row) =>
    row.map((lbl) => (lbl === 1 ? 0.80 : 0.22))
  );

  const computeEnergy = (labels: number[][]): { total: number; unary: number; pairwise: number } => {
    let unary = 0;
    let pairwise = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const y = labels[r][c];
        const iVal = intensity[r][c];
        const obs = unaryObs[r][c];
        const psiU = y === 1 ? Math.pow(obs - 0.85, 2) : Math.pow(obs - 0.2, 2);
        unary += psiU;

        const neighbors = [[r + 1, c], [r, c + 1]];
        for (const [nr, nc] of neighbors) {
          if (nr < H && nc < W) {
            const yN = labels[nr][nc];
            if (y !== yN) {
              const diffI = iVal - intensity[nr][nc];
              const edgeWeight = Math.exp(-(diffI * diffI) / (2 * bilateralSigma * bilateralSigma));
              pairwise += pottsLambda * edgeWeight;
            }
          }
        }
      }
    }
    return { total: unary + pairwise, unary, pairwise };
  };

  const initialE = computeEnergy(noisyLabels);
  const initialIou = computeMaskIoU(noisyLabels, gtMask);
  const energyTrace: number[] = [initialE.total];

  let currentLabels = noisyLabels.map(row => [...row]);
  let prevEnergy = initialE.total;

  for (let sweep = 0; sweep < 5; sweep++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        currentLabels[r][c] = 0;
        const e0 = computeEnergy(currentLabels).total;
        currentLabels[r][c] = 1;
        const e1 = computeEnergy(currentLabels).total;
        currentLabels[r][c] = e0 < e1 ? 0 : 1;
      }
    }
    const eTrace = computeEnergy(currentLabels).total;
    prevEnergy = Math.min(prevEnergy, eTrace);
    energyTrace.push(prevEnergy);
  }

  const finalE = computeEnergy(currentLabels);
  const refinedIou = computeMaskIoU(currentLabels, gtMask);

  // Real synthetic SAM candidate masks over [0,1]^2: Sub-part, Whole Object, Full Background
  const masksGeom: { name: string; x0: number; y0: number; x1: number; y1: number; priorIoU: number }[] = [
    { name: "Sub-part", x0: 0.36, y0: 0.36, x1: 0.56, y1: 0.60, priorIoU: 0.78 },
    { name: "Whole Object", x0: 0.28, y0: 0.28, x1: 0.72, y1: 0.72, priorIoU: 0.84 },
    { name: "Full Background", x0: 0.05, y0: 0.05, x1: 0.95, y1: 0.95, priorIoU: 0.52 }
  ];
  const posClick: [number, number] = [0.48, 0.48];
  const negClick: [number, number] = [0.62, 0.48];
  const inside = (m: typeof masksGeom[number], pt: [number, number]) =>
    pt[0] >= m.x0 && pt[0] <= m.x1 && pt[1] >= m.y0 && pt[1] <= m.y1;

  // Point-inclusion log-likelihoods across candidate masks
  const maskLogits = masksGeom.map((m) => {
    const posLik = inside(m, posClick) ? 1.8 : -3.0;
    const negLik = samHasNegClick ? (inside(m, negClick) ? -3.4 : 1.4) : 0.0;
    return posLik + negLik + 0.8 * m.priorIoU;
  });
  const maxLogit = Math.max(...maskLogits);
  const expL = maskLogits.map((l) => Math.exp(l - maxLogit));
  const sumL = expL.reduce((a, b) => a + b, 0);
  const maskPost = expL.map((v) => v / sumL);
  const totalSamEntropy = -maskPost.reduce((s, p) => s + (p > 1e-12 ? p * Math.log2(p) : 0), 0);

  const samMasks = masksGeom.map((m, idx) => ({
    name: m.name,
    score: maskPost[idx],
    entropy: totalSamEntropy
  }));

  const videoTrace: { frame: number; occluded: boolean; noMemIou: number; memBankIou: number }[] = [];
  let noMemSim = 0.90;
  let memBankSim = 0.90;
  for (let f = 0; f < 12; f++) {
    const isOccluded = f >= 4 && f < 4 + occlusionFrames;
    if (isOccluded) {
      // Without memory bank, frame-to-frame template drifts on occluded noise
      noMemSim = Math.max(0.10, noMemSim * 0.55);
      // With memory bank, clean keyframe templates prevent drift
      memBankSim = memoryBankEnabled ? Math.max(0.28, memBankSim * 0.82) : noMemSim;
    } else if (f >= 4 + occlusionFrames) {
      // Post-occlusion: drifted single-frame tracker recovers slowly vs memory-bank re-ID jump
      noMemSim = Math.min(0.86, noMemSim + 0.14 * (0.86 - noMemSim));
      memBankSim = memoryBankEnabled ? Math.min(0.90, memBankSim + 0.65 * (0.90 - memBankSim)) : noMemSim;
    }
    videoTrace.push({ frame: f, occluded: isOccluded, noMemIou: noMemSim, memBankIou: memBankSim });
  }

  return {
    gtMask,
    noisyLabels,
    refinedLabels: currentLabels,
    energyTrace,
    initialEnergy: initialE.total,
    finalEnergy: finalE.total,
    initialIou,
    refinedIou,
    samMasks,
    videoTrace
  };
}

function computeMaskIoU(a: number[][], b: number[][]): number {
  let inter = 0;
  let union = 0;
  for (let r = 0; r < a.length; r++) {
    for (let c = 0; c < a[0].length; c++) {
      const va = a[r][c];
      const vb = b[r][c];
      if (va === 1 && vb === 1) inter++;
      if (va === 1 || vb === 1) union++;
    }
  }
  return union > 0 ? inter / union : 0;
}

// ============================================================================
// 3. Sparse Voxel Submanifold Convolutions & BEV Fusion
// ============================================================================

export interface SparseBevParams {
  gridSizeN?: number;
  surfaceOccupancyPct?: number;
  depthSigma?: number;
  lidarFusionWeight?: number;
  camFovDeg?: number;
}

export interface SparseBevResult {
  totalVoxels: number;
  activeVoxels: number;
  denseMacsM: number;
  sparseMacsM: number;
  speedupRatio: number;
  gtBev: number[][];
  camBev: number[][];
  lidarBev: number[][];
  fusedBev: number[][];
  camOnlyIou: number;
  fusedIou: number;
}

export function computeSparseVoxelBevOccupancy(params: SparseBevParams = {}): SparseBevResult {
  const N = clamp(params.gridSizeN ?? 32, 8, 64);
  const surfaceOccupancyPct = clamp(params.surfaceOccupancyPct ?? 4.0, 0.5, 25.0);
  const depthSigma = clamp(params.depthSigma ?? 1.2, 0.2, 4.0);
  const lidarFusionWeight = clamp(params.lidarFusionWeight ?? 0.5, 0.0, 1.0);
  const camFovDeg = clamp(params.camFovDeg ?? 70, 30, 120);

  const totalVoxels = N * N * N;
  const activeVoxels = Math.max(1, Math.round((totalVoxels * surfaceOccupancyPct) / 100));
  const cIn = 32;
  const cOut = 64;

  const denseMacsM = (totalVoxels * 27 * cIn * cOut) / 1e6;
  const avgActiveNbrs = clamp(9 + 18 * (surfaceOccupancyPct / 100), 1, 27);
  const sparseMacsM = (activeVoxels * avgActiveNbrs * cIn * cOut) / 1e6;
  const speedupRatio = denseMacsM / (sparseMacsM || 1);

  const bevSize = 12;
  // Two crisp obstacle blobs inside the camera frustum + one behind the first (occluded)
  const gtBev: number[][] = Array.from({ length: bevSize }, (_, r) =>
    Array.from({ length: bevSize }, (_, c) =>
      (r >= 6 && r <= 7 && c >= 4 && c <= 6) ||
      (r >= 2 && r <= 3 && c >= 4 && c <= 6) ||
      (r >= 4 && r <= 5 && c >= 8 && c <= 9)
        ? 1
        : 0
    )
  );

  const camBev: number[][] = Array.from({ length: bevSize }, () => Array(bevSize).fill(0));
  const lidarBev: number[][] = Array.from({ length: bevSize }, () => Array(bevSize).fill(0));

  // Lift-Splat-Shoot (LSS) camera frustum ray unprojection from ego vehicle at (5.5, 11.2)
  const egoX = 5.5;
  const egoY = 11.2;
  const halfFov = ((camFovDeg * 0.5) * Math.PI) / 180;
  const numCamRays = 20;
  const maxRange = 12.5;
  const dStep = 0.45;
  const nBins = Math.floor(maxRange / dStep);

  for (let ri = 0; ri < numCamRays; ri++) {
    const frac = numCamRays > 1 ? ri / (numCamRays - 1) : 0.5;
    // Ray points upward (-y direction) spanning [-halfFov, +halfFov]
    const theta = -halfFov + frac * 2 * halfFov;
    const dx = Math.sin(theta);
    const dy = -Math.cos(theta);

    // Find true first-hit distance along ray
    let hitDist = -1;
    for (let bi = 1; bi <= nBins; bi++) {
      const d = bi * dStep;
      const gx = Math.round(egoX + dx * d);
      const gy = Math.round(egoY + dy * d);
      if (gx < 0 || gx >= bevSize || gy < 0 || gy >= bevSize) break;
      if (gtBev[gy][gx] === 1) {
        hitDist = d;
        break;
      }
    }
    if (hitDist < 0) continue;

    // LSS discrete depth distribution p(d) propto exp(-(d - d*)^2 / (2 * depthSigma^2))
    const rawProbs: number[] = [];
    let pSum = 0;
    for (let bi = 1; bi <= nBins; bi++) {
      const d = bi * dStep;
      const w = Math.exp(-Math.pow(d - hitDist, 2) / (2 * depthSigma * depthSigma));
      rawProbs.push(w);
      pSum += w;
    }
    // Splat weighted occupancy probability into BEV grid cells (large depthSigma smears radially!)
    for (let bi = 1; bi <= nBins; bi++) {
      const d = bi * dStep;
      const gx = Math.round(egoX + dx * d);
      const gy = Math.round(egoY + dy * d);
      if (gx < 0 || gx >= bevSize || gy < 0 || gy >= bevSize) break;
      const pBin = rawProbs[bi - 1] / (pSum || 1);
      // Scale depth probability by effective radial spread so sharp sigma peaks
      // near 0.85-0.95 while wide sigma still exceeds threshold with radial smear.
      const scaled = clamp(pBin * (1.2 + 1.65 * depthSigma), 0, 1);
      camBev[gy][gx] = Math.max(camBev[gy][gx], scaled);
    }
  }

  // Multi-angle LiDAR 360-deg sparse range scan with occupancy ray-state tracking:
  // 1 = surface hit, -1 = observed free space before hit, 0 = unmeasured/occluded.
  const lidarState: number[][] = Array.from({ length: bevSize }, () => Array(bevSize).fill(0));
  const numLidarRays = 48;
  for (let li = 0; li < numLidarRays; li++) {
    const ang = (2 * Math.PI * li) / numLidarRays;
    const dx = Math.sin(ang);
    const dy = -Math.cos(ang);
    for (let bi = 1; bi <= nBins; bi++) {
      const d = bi * dStep;
      const gx = Math.round(egoX + dx * d);
      const gy = Math.round(egoY + dy * d);
      if (gx < 0 || gx >= bevSize || gy < 0 || gy >= bevSize) break;
      if (gtBev[gy][gx] === 1) {
        lidarBev[gy][gx] = 0.96;
        lidarState[gy][gx] = 1;
        // Slight penetration / grazing beam to adjacent voxel of the same object
        const gx2 = Math.round(egoX + dx * (d + 0.6));
        const gy2 = Math.round(egoY + dy * (d + 0.6));
        if (gx2 >= 0 && gx2 < bevSize && gy2 >= 0 && gy2 < bevSize && gtBev[gy2][gx2] === 1) {
          lidarBev[gy2][gx2] = Math.max(lidarBev[gy2][gx2], 0.88);
          lidarState[gy2][gx2] = 1;
        }
        break;
      } else if (lidarState[gy][gx] === 0) {
        lidarState[gy][gx] = -1;
      }
    }
  }

  const fusedBev: number[][] = Array.from({ length: bevSize }, (_, r) =>
    Array.from({ length: bevSize }, (_, c) => {
      if (lidarState[r][c] === 1) {
        return (1 - lidarFusionWeight) * camBev[r][c] + lidarFusionWeight * lidarBev[r][c];
      }
      if (lidarState[r][c] === -1) {
        // Free-space ray clearing suppresses radial camera smear in front of hits.
        return (1 - lidarFusionWeight) * camBev[r][c];
      }
      return camBev[r][c];
    })
  );

  const camBinary = camBev.map(row => row.map(v => (v > 0.4 ? 1 : 0)));
  const fusedBinary = fusedBev.map(row => row.map(v => (v > 0.4 ? 1 : 0)));

  const camOnlyIou = computeMaskIoU(camBinary, gtBev);
  const fusedIou = computeMaskIoU(fusedBinary, gtBev);

  return {
    totalVoxels,
    activeVoxels,
    denseMacsM,
    sparseMacsM,
    speedupRatio,
    gtBev,
    camBev,
    lidarBev,
    fusedBev,
    camOnlyIou,
    fusedIou
  };
}

// ============================================================================
// 4. Generative Perception EIG, Latent Diffusion Depth & World Model Policy Eval
// ============================================================================

export interface ActiveEigEvalParams {
  camAngleDeg?: number;
  numRays?: number;
  diffusionNoiseScale?: number;
  rolloutHorizon?: number;
  numEvalSeeds?: number;
}

export interface ActiveEigEvalResult {
  eigBits: number;
  bestAngleDeg: number;
  eigCurve: { angleDeg: number; eigBits: number }[];
  beliefMap: number[][];
  occluderMask: number[][];
  cameraPos: [number, number];
  depthTrue: number[];
  depthSamples: number[][];
  depthMean: number[];
  depthStd: number[];
  policyAOpen: number;
  policyBOpen: number;
  policyAClosed: number;
  policyBClosed: number;
  ciLow: number;
  ciHigh: number;
  rankReversed: boolean;
  horizonCurve: { h: number; openGap: number; closedGap: number }[];
}

export function computeGenerativePerceptionEigWorldEval(params: ActiveEigEvalParams = {}): ActiveEigEvalResult {
  const camAngleDeg = clamp(params.camAngleDeg ?? 20, 0, 360);
  const numRays = Math.round(clamp(params.numRays ?? 18, 8, 36));
  const diffusionNoiseScale = clamp(params.diffusionNoiseScale ?? 0.45, 0.05, 1.0);
  const rolloutHorizon = Math.round(clamp(params.rolloutHorizon ?? 12, 2, 24));
  const numEvalSeeds = Math.round(clamp(params.numEvalSeeds ?? 12, 4, 40));

  // 12x12 occupancy belief map: occluder wall blocks front view of unknown region (p = 0.5)
  const mapN = 12;
  const occluderMask: number[][] = Array.from({ length: mapN }, (_, r) =>
    Array.from({ length: mapN }, (_, c) => (r >= 4 && r <= 7 && c >= 5 && c <= 6 ? 1 : 0))
  );
  // Unknown pocket (p = 0.5 -> H = 1.0 bit) sits on the left/rear side of the occluder wall
  const beliefMap: number[][] = Array.from({ length: mapN }, (_, r) =>
    Array.from({ length: mapN }, (_, c) => {
      if (occluderMask[r][c] === 1) return 1.0;
      if (r >= 3 && r <= 8 && c >= 1 && c <= 4) return 0.5;
      return 0.05;
    })
  );

  const hUnknown = binaryEntropy(0.5);
  const hObserved = binaryEntropy(0.08);
  const rayEigAtAngle = (angDeg: number): { bits: number; camPos: [number, number] } => {
    const rad = (angDeg * Math.PI) / 180;
    const cx = 5.5 + 5.0 * Math.cos(rad);
    const cy = 5.5 + 5.0 * Math.sin(rad);
    const lookAng = Math.atan2(5.5 - cy, 5.5 - cx);
    const halfFov = (45 * Math.PI) / 180;
    const seen = new Set<number>();

    for (let ri = 0; ri < numRays; ri++) {
      const frac = numRays > 1 ? ri / (numRays - 1) : 0.5;
      const theta = lookAng - halfFov + frac * 2 * halfFov;
      const dx = Math.cos(theta);
      const dy = Math.sin(theta);
      for (let d = 0.4; d <= 12.0; d += 0.35) {
        const gx = Math.round(cx + dx * d);
        const gy = Math.round(cy + dy * d);
        if (gx < 0 || gx >= mapN || gy < 0 || gy >= mapN) break;
        if (occluderMask[gy][gx] === 1) break;
        if (beliefMap[gy][gx] > 0.25 && beliefMap[gy][gx] < 0.75) {
          seen.add(gy * mapN + gx);
        }
      }
    }
    return { bits: seen.size * (hUnknown - hObserved), camPos: [cx, cy] };
  };

  const eigCurve: { angleDeg: number; eigBits: number }[] = [];
  let bestAngleDeg = 0;
  let maxEig = -1;
  for (let ang = 0; ang < 360; ang += 10) {
    const res = rayEigAtAngle(ang);
    eigCurve.push({ angleDeg: ang, eigBits: res.bits });
    if (res.bits > maxEig) {
      maxEig = res.bits;
      bestAngleDeg = ang;
    }
  }
  const currentCam = rayEigAtAngle(camAngleDeg);

  const depthTrue: number[] = Array.from({ length: 20 }, (_, x) => (x < 10 ? 2.0 : 6.5));
  const rng = createSeededRng(777);
  const numSamples = 6;
  const depthSamples: number[][] = [];

  for (let s = 0; s < numSamples; s++) {
    const sample = depthTrue.map((trueZ, x) => {
      const noise = seededNormal(rng) * diffusionNoiseScale;
      const edgeBoost = x >= 9 && x <= 11 ? (s % 2 === 0 ? 1.8 : -1.8) : 0.0;
      return Math.max(0.5, trueZ + noise + edgeBoost);
    });
    depthSamples.push(sample);
  }

  const depthMean: number[] = [];
  const depthStd: number[] = [];
  for (let x = 0; x < 20; x++) {
    let sum = 0;
    for (let s = 0; s < numSamples; s++) sum += depthSamples[s][x];
    const mean = sum / numSamples;
    depthMean.push(mean);

    let varSum = 0;
    for (let s = 0; s < numSamples; s++) varSum += Math.pow(depthSamples[s][x] - mean, 2);
    const std = Math.sqrt(varSum / (numSamples - 1 || 1));
    depthStd.push(std);
  }

  // Real multi-seed open-loop vs closed-loop compounding-error rollout evaluation + paired bootstrap 95% CI
  const aOpenBase = 0.94;
  const bOpenBase = 0.86;
  const aErrRate = 0.085;
  const bErrRate = 0.032;

  const aOpenTrials: number[] = [];
  const bOpenTrials: number[] = [];
  const aClosedTrials: number[] = [];
  const bClosedTrials: number[] = [];
  const scoreDiffs: number[] = [];

  for (let seedIdx = 0; seedIdx < numEvalSeeds; seedIdx++) {
    const trialRng = createSeededRng(2000 + seedIdx);
    const nA = seededNormal(trialRng);
    const nB = seededNormal(trialRng);
    const aO = clamp(aOpenBase + nA * 0.03, 0, 1);
    const bO = clamp(bOpenBase + nB * 0.03, 0, 1);
    const aC = clamp(aO * Math.pow(1 - aErrRate, rolloutHorizon) + seededNormal(trialRng) * 0.05, 0, 1);
    const bC = clamp(bO * Math.pow(1 - bErrRate, rolloutHorizon) + seededNormal(trialRng) * 0.05, 0, 1);
    aOpenTrials.push(aO);
    bOpenTrials.push(bO);
    aClosedTrials.push(aC);
    bClosedTrials.push(bC);
    scoreDiffs.push(bC - aC);
  }

  const meanArr = (arr: number[]) => arr.reduce((s, x) => s + x, 0) / Math.max(1, arr.length);
  const policyAOpen = meanArr(aOpenTrials);
  const policyBOpen = meanArr(bOpenTrials);
  const policyAClosed = meanArr(aClosedTrials);
  const policyBClosed = meanArr(bClosedTrials);
  const rankReversed = policyAOpen > policyBOpen && policyAClosed < policyBClosed;

  const bootstrapRng = createSeededRng(101);
  const bootstrapMeans: number[] = [];
  for (let b = 0; b < 200; b++) {
    let bSum = 0;
    for (let i = 0; i < numEvalSeeds; i++) {
      const idx = Math.floor(bootstrapRng() * numEvalSeeds);
      bSum += scoreDiffs[idx];
    }
    bootstrapMeans.push(bSum / numEvalSeeds);
  }
  bootstrapMeans.sort((a, b) => a - b);
  const ciLow = bootstrapMeans[Math.floor(0.025 * 200)];
  const ciHigh = bootstrapMeans[Math.floor(0.975 * 200)];

  const horizonCurve: { h: number; openGap: number; closedGap: number }[] = [];
  for (let h = 2; h <= rolloutHorizon; h += 2) {
    const aAtH = aOpenBase * Math.pow(1 - aErrRate, h);
    const bAtH = bOpenBase * Math.pow(1 - bErrRate, h);
    horizonCurve.push({
      h,
      openGap: aOpenBase - bOpenBase,
      closedGap: bAtH - aAtH
    });
  }

  return {
    eigBits: currentCam.bits,
    bestAngleDeg,
    eigCurve,
    beliefMap,
    occluderMask,
    cameraPos: currentCam.camPos,
    depthTrue,
    depthSamples,
    depthMean,
    depthStd,
    policyAOpen,
    policyBOpen,
    policyAClosed,
    policyBClosed,
    ciLow,
    ciHigh,
    rankReversed,
    horizonCurve
  };
}

// ============================================================================
// 5. Epipolar Geometry, Optical Flow Aperture, Monocular SSI & 2-View Pointmap
// ============================================================================

export interface EpipolarFlowDepthParams {
  baselineM?: number;
  camYawDeg?: number;
  matchNoisePx?: number;
  outlierPct?: number;
  flowTexture?: "edge" | "corner";
  monocularScale?: number;
  monocularShift?: number;
}

export interface EpipolarSample {
  p1: Vec2;
  p2: Vec2;
  line2: Vec3;
  epiDistPx: number;
  isOutlier: boolean;
  ransacInlier: boolean;
  gtZ: number;
  estZ: number;
}

export interface FlowFieldCell {
  r: number;
  c: number;
  ix: number;
  iy: number;
  vx: number;
  vy: number;
}

export interface EpipolarFlowDepthResult {
  baselineM: number;
  camYawDeg: number;
  essentialMatrix: Matrix;
  fundamentalMatrix: Matrix;
  epipolarSamples: EpipolarSample[];
  triangulationDepthErrorM: number;
  theoreticalSigmaZ: number;
  ransacInlierRate: number;
  ransacInliersFound: number;
  trueInliersCount: number;
  flowTexture: "edge" | "corner";
  structureTensor: [[number, number], [number, number]];
  lambda1: number;
  lambda2: number;
  condRatio: number;
  apertureAmbiguous: boolean;
  flowTrue: Vec2;
  flowSolved: Vec2;
  flowField: FlowFieldCell[];
  dStar: number[];
  dPred: number[];
  dAligned: number[];
  naiveL1Error: number;
  ssiAlignedError: number;
  optScale: number;
  optShift: number;
  pointmapView1: Vec3[];
  pointmapView2Aligned: Vec3[];
  pointmapScaleRecovered: number;
  pointmapResidualM: number;
}

function skewMatrix(v: Vec3): Matrix {
  return [
    [0, -v[2], v[1]],
    [v[2], 0, -v[0]],
    [-v[1], v[0], 0]
  ];
}

function rotYMatrix(rad: number): Matrix {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [
    [c, 0, s],
    [0, 1, 0],
    [-s, 0, c]
  ];
}

function mat3VecMul(M: Matrix, v: Vec3): Vec3 {
  return [
    M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
    M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
    M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2]
  ];
}

function epipolarDistPx(p1: Vec2, p2: Vec2, F: Matrix): number {
  const line = mat3VecMul(F, [p1[0], p1[1], 1]);
  const denom = Math.sqrt(line[0] * line[0] + line[1] * line[1]);
  if (denom < 1e-12) return 1e6;
  const num = Math.abs(p2[0] * line[0] + p2[1] * line[1] + line[2]);
  return num / denom;
}

function triangulateNormalizedDLT(x1: Vec2, x2: Vec2, R: Matrix, t: Vec3): Vec3 {
  // P1 = [I | 0], P2 = [R | t]
  const rows: number[][] = [
    [x1[0] * 0 - 1, 0, x1[0] * 1, 0],
    [0, x1[1] * 0 - 1, x1[1] * 1, 0],
    [
      x2[0] * R[2][0] - R[0][0],
      x2[0] * R[2][1] - R[0][1],
      x2[0] * R[2][2] - R[0][2],
      x2[0] * t[2] - t[0]
    ],
    [
      x2[1] * R[2][0] - R[1][0],
      x2[1] * R[2][1] - R[1][1],
      x2[1] * R[2][2] - R[1][2],
      x2[1] * t[2] - t[1]
    ]
  ];

  // Normalize rows for balanced DLT conditioning
  for (let r = 0; r < 4; r++) {
    const n = Math.sqrt(rows[r].reduce((s, v) => s + v * v, 0)) || 1;
    for (let c = 0; c < 4; c++) rows[r][c] /= n;
  }

  const AtA = matrixMul(matrixTranspose(rows), rows);
  const { eigenvalues, eigenvectors } = symmetricJacobiEigenvalues(AtA, 100);
  let minIdx = 0;
  for (let i = 1; i < 4; i++) {
    if (eigenvalues[i] < eigenvalues[minIdx]) minIdx = i;
  }
  const w = eigenvectors[3][minIdx];
  const safeW = Math.abs(w) < 1e-10 ? 1e-10 : w;
  return [
    eigenvectors[0][minIdx] / safeW,
    eigenvectors[1][minIdx] / safeW,
    eigenvectors[2][minIdx] / safeW
  ];
}

function normalizePoints2D(pts: Vec2[]): { normPts: Vec2[]; T: Matrix } {
  const n = pts.length;
  let mx = 0;
  let my = 0;
  for (const [x, y] of pts) {
    mx += x;
    my += y;
  }
  mx /= n;
  my /= n;

  let meanDist = 0;
  for (const [x, y] of pts) {
    meanDist += Math.hypot(x - mx, y - my);
  }
  meanDist /= n;
  const s = meanDist > 1e-9 ? Math.SQRT2 / meanDist : 1;

  const normPts: Vec2[] = pts.map(([x, y]) => [(x - mx) * s, (y - my) * s]);
  const T: Matrix = [
    [s, 0, -s * mx],
    [0, s, -s * my],
    [0, 0, 1]
  ];
  return { normPts, T };
}

function estimateFundamental8Pt(pts1: Vec2[], pts2: Vec2[]): Matrix {
  const { normPts: n1, T: T1 } = normalizePoints2D(pts1);
  const { normPts: n2, T: T2 } = normalizePoints2D(pts2);

  const A: Matrix = n1.map(([u1, v1], i) => {
    const [u2, v2] = n2[i];
    return [u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, 1];
  });
  const AtA = matrixMul(matrixTranspose(A), A);
  const { eigenvalues, eigenvectors } = symmetricJacobiEigenvalues(AtA, 140);
  let minIdx = 0;
  for (let i = 1; i < 9; i++) {
    if (eigenvalues[i] < eigenvalues[minIdx]) minIdx = i;
  }
  const fVec = eigenvectors.map((row) => row[minIdx]);
  const Fnorm: Matrix = [
    [fVec[0], fVec[1], fVec[2]],
    [fVec[3], fVec[4], fVec[5]],
    [fVec[6], fVec[7], fVec[8]]
  ];
  const F = matrixMul(matrixTranspose(T2), matrixMul(Fnorm, T1));
  const fNorm = Math.sqrt(F.flat().reduce((s, v) => s + v * v, 0)) || 1;
  return F.map((row) => row.map((v) => v / fNorm));
}

function solveSim3Procrustes(source: Vec3[], target: Vec3[]): {
  scale: number;
  R: Matrix;
  t: Vec3;
  aligned: Vec3[];
  rmse: number;
} {
  const n = source.length;
  const muS: Vec3 = [0, 0, 0];
  const muT: Vec3 = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < 3; d++) {
      muS[d] += source[i][d];
      muT[d] += target[i][d];
    }
  }
  for (let d = 0; d < 3; d++) {
    muS[d] /= n;
    muT[d] /= n;
  }

  const sCentered: Vec3[] = source.map((p) => [p[0] - muS[0], p[1] - muS[1], p[2] - muS[2]]);
  const tCentered: Vec3[] = target.map((p) => [p[0] - muT[0], p[1] - muT[1], p[2] - muT[2]]);

  // M = sum sCentered * tCentered^T for Horn (1987) unit-quaternion maximization of sum t . (R s)
  const M: Matrix = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];
  let varS = 0;
  for (let i = 0; i < n; i++) {
    const s = sCentered[i];
    const t = tCentered[i];
    varS += s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        M[a][b] += s[a] * t[b];
      }
    }
  }

  const [mxx, mxy, mxz] = M[0];
  const [myx, myy, myz] = M[1];
  const [mzx, mzy, mzz] = M[2];

  const hornN: Matrix = [
    [mxx + myy + mzz, myz - mzy, mzx - mxz, mxy - myx],
    [myz - mzy, mxx - myy - mzz, mxy + myx, mzx + mxz],
    [mzx - mxz, mxy + myx, -mxx + myy - mzz, myz + mzy],
    [mxy - myx, mzx + mxz, myz + mzy, -mxx - myy + mzz]
  ];

  const { eigenvalues, eigenvectors } = symmetricJacobiEigenvalues(hornN, 100);
  let maxIdx = 0;
  for (let i = 1; i < 4; i++) {
    if (eigenvalues[i] > eigenvalues[maxIdx]) maxIdx = i;
  }
  const qw = eigenvectors[0][maxIdx];
  const qx = eigenvectors[1][maxIdx];
  const qy = eigenvectors[2][maxIdx];
  const qz = eigenvectors[3][maxIdx];

  const R: Matrix = [
    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]
  ];

  let dotSum = 0;
  for (let i = 0; i < n; i++) {
    const rs = mat3VecMul(R, sCentered[i]);
    dotSum += tCentered[i][0] * rs[0] + tCentered[i][1] * rs[1] + tCentered[i][2] * rs[2];
  }
  const scale = varS > 1e-12 ? Math.max(1e-6, dotSum / varS) : 1;
  const rMuS = mat3VecMul(R, muS);
  const t: Vec3 = [
    muT[0] - scale * rMuS[0],
    muT[1] - scale * rMuS[1],
    muT[2] - scale * rMuS[2]
  ];

  let sqErr = 0;
  const aligned: Vec3[] = source.map((p, i) => {
    const rp = mat3VecMul(R, p);
    const ap: Vec3 = [scale * rp[0] + t[0], scale * rp[1] + t[1], scale * rp[2] + t[2]];
    const dx = ap[0] - target[i][0];
    const dy = ap[1] - target[i][1];
    const dz = ap[2] - target[i][2];
    sqErr += dx * dx + dy * dy + dz * dz;
    return ap;
  });

  return { scale, R, t, aligned, rmse: Math.sqrt(sqErr / Math.max(1, n)) };
}

export function computeEpipolarFlowDepthPointmap(
  params: EpipolarFlowDepthParams = {}
): EpipolarFlowDepthResult {
  const baselineM = clamp(params.baselineM ?? 0.5, 0.05, 5.0);
  const camYawDeg = clamp(params.camYawDeg ?? 12, -45, 45);
  const matchNoisePx = clamp(params.matchNoisePx ?? 0.8, 0.0, 5.0);
  const outlierPct = clamp(params.outlierPct ?? 20, 0, 70);
  const flowTexture = params.flowTexture ?? "corner";
  const monocularScale = clamp(params.monocularScale ?? 1.6, 0.3, 3.0);
  const monocularShift = clamp(params.monocularShift ?? 2.2, -5.0, 8.0);

  // 1. Two-camera Epipolar Geometry, Triangulation & Deterministic 8-Point RANSAC
  const fPx = 600;
  const cx = 320;
  const cy = 240;
  const K: Matrix = [
    [fPx, 0, cx],
    [0, fPx, cy],
    [0, 0, 1]
  ];
  const KInv: Matrix = [
    [1 / fPx, 0, -cx / fPx],
    [0, 1 / fPx, -cy / fPx],
    [0, 0, 1]
  ];

  // Camera 2 located at (baselineM, 0, 0) rotated by camYawDeg:
  // P_cam2 = R * (P_world - C2) = R * P_world + t
  const yawRad = (camYawDeg * Math.PI) / 180;
  const R = rotYMatrix(-yawRad);
  const C2: Vec3 = [baselineM, 0, 0];
  const rC2 = mat3VecMul(R, C2);
  const t: Vec3 = [-rC2[0], -rC2[1], -rC2[2]];

  const essentialMatrix = matrixMul(skewMatrix(t), R);
  const fundamentalMatrix = matrixMul(matrixTranspose(KInv), matrixMul(essentialMatrix, KInv));

  const nPts = 30;
  const ptRng = createSeededRng(505);
  const nOutliers = Math.round((outlierPct / 100) * nPts);
  const outlierFlags: boolean[] = Array.from({ length: nPts }, (_, i) => i < nOutliers);
  // Deterministic shuffle of outlier positions so they are spread across the cloud
  for (let i = nPts - 1; i > 0; i--) {
    const j = Math.floor(ptRng() * (i + 1));
    const tmp = outlierFlags[i];
    outlierFlags[i] = outlierFlags[j];
    outlierFlags[j] = tmp;
  }

  const pts1: Vec2[] = [];
  const pts2: Vec2[] = [];
  const gtPoints3D: Vec3[] = [];
  const estDepths: number[] = [];

  let zSum = 0;
  let inlierAbsDepthErrSum = 0;
  let trueInliersCount = 0;

  for (let i = 0; i < nPts; i++) {
    const X = (ptRng() - 0.5) * 3.0 + baselineM * 0.5;
    const Y = (ptRng() - 0.5) * 2.0;
    const Z = 3.5 + ptRng() * 4.5;
    gtPoints3D.push([X, Y, Z]);
    zSum += Z;

    const p1: Vec2 = [fPx * (X / Z) + cx, fPx * (Y / Z) + cy];
    const pCam2 = mat3VecMul(R, [X, Y, Z]);
    const X2 = pCam2[0] + t[0];
    const Y2 = pCam2[1] + t[1];
    const Z2 = Math.max(0.5, pCam2[2] + t[2]);

    let u2 = fPx * (X2 / Z2) + cx + seededNormal(ptRng) * matchNoisePx;
    let v2 = fPx * (Y2 / Z2) + cy + seededNormal(ptRng) * matchNoisePx;

    if (outlierFlags[i]) {
      const shiftDir = i % 2 === 0 ? 1 : -1;
      u2 += shiftDir * (55 + ptRng() * 40);
      v2 += (i % 3 === 0 ? 1 : -1) * (48 + ptRng() * 35);
    }

    const p2: Vec2 = [u2, v2];
    pts1.push(p1);
    pts2.push(p2);

    const x1Norm: Vec2 = [(p1[0] - cx) / fPx, (p1[1] - cy) / fPx];
    const x2Norm: Vec2 = [(p2[0] - cx) / fPx, (p2[1] - cy) / fPx];
    const tri = triangulateNormalizedDLT(x1Norm, x2Norm, R, t);
    estDepths.push(tri[2]);

    if (!outlierFlags[i]) {
      inlierAbsDepthErrSum += Math.abs(tri[2] - Z);
      trueInliersCount++;
    }
  }

  const zMean = zSum / nPts;
  const theoreticalSigmaZ = (zMean * zMean * matchNoisePx) / (fPx * baselineM);
  const triangulationDepthErrorM =
    trueInliersCount > 0 ? inlierAbsDepthErrSum / trueInliersCount : theoreticalSigmaZ;

  // Deterministic 8-point RANSAC
  const ransacRng = createSeededRng(509);
  const inlierThreshPx = Math.max(3.0, 3.5 * matchNoisePx);
  let bestInlierMask: boolean[] = Array(nPts).fill(false);
  let bestCount = -1;
  const numTrials = 90;

  for (let trial = 0; trial < numTrials; trial++) {
    const picked: number[] = [];
    while (picked.length < 8) {
      const idx = Math.floor(ransacRng() * nPts);
      if (!picked.includes(idx)) picked.push(idx);
    }
    const sample1 = picked.map((idx) => pts1[idx]);
    const sample2 = picked.map((idx) => pts2[idx]);
    const Fcand = estimateFundamental8Pt(sample1, sample2);

    const mask: boolean[] = Array(nPts).fill(false);
    let count = 0;
    for (let i = 0; i < nPts; i++) {
      if (epipolarDistPx(pts1[i], pts2[i], Fcand) <= inlierThreshPx) {
        mask[i] = true;
        count++;
      }
    }
    if (count > bestCount) {
      bestCount = count;
      bestInlierMask = mask;
    }
  }

  let truePositivesRecovered = 0;
  let ransacInliersFound = 0;
  const epipolarSamples: EpipolarSample[] = [];
  for (let i = 0; i < nPts; i++) {
    if (bestInlierMask[i]) ransacInliersFound++;
    if (bestInlierMask[i] && !outlierFlags[i]) truePositivesRecovered++;
    const line2 = mat3VecMul(fundamentalMatrix, [pts1[i][0], pts1[i][1], 1]);
    epipolarSamples.push({
      p1: pts1[i],
      p2: pts2[i],
      line2,
      epiDistPx: epipolarDistPx(pts1[i], pts2[i], fundamentalMatrix),
      isOutlier: outlierFlags[i],
      ransacInlier: bestInlierMask[i],
      gtZ: gtPoints3D[i][2],
      estZ: estDepths[i]
    });
  }
  const ransacInlierRate = trueInliersCount > 0 ? truePositivesRecovered / trueInliersCount : 1;

  // 2. Lucas-Kanade Optical Flow & Aperture Problem (5x5 structure tensor)
  const patchVal = (x: number, y: number): number => {
    const sx = 0.5 * (1 + Math.tanh(1.8 * x));
    if (flowTexture === "edge") return sx;
    const sy = 0.5 * (1 + Math.tanh(1.8 * y));
    return sx * sy;
  };

  const flowTrue: Vec2 = [1.5, 1.0];
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  let bx = 0;
  let by = 0;
  const grads: { r: number; c: number; ix: number; iy: number; it: number }[] = [];

  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
      const x = c - 2;
      const y = r - 2;
      const ix = 0.5 * (patchVal(x + 1, y) - patchVal(x - 1, y));
      const iy = 0.5 * (patchVal(x, y + 1) - patchVal(x, y - 1));
      const it = -(ix * flowTrue[0] + iy * flowTrue[1]);
      sxx += ix * ix;
      sxy += ix * iy;
      syy += iy * iy;
      bx += ix * it;
      by += iy * it;
      grads.push({ r, c, ix, iy, it });
    }
  }

  const structureTensor: [[number, number], [number, number]] = [
    [sxx, sxy],
    [sxy, syy]
  ];
  const trace = sxx + syy;
  const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
  const lambda1 = 0.5 * (trace + disc);
  const lambda2 = Math.max(0, 0.5 * (trace - disc));
  const condRatio = lambda1 / Math.max(lambda2, 1e-12);
  const apertureAmbiguous = condRatio > 100 || lambda2 < 1e-4;

  let flowSolved: Vec2;
  if (!apertureAmbiguous) {
    const det = sxx * syy - sxy * sxy;
    flowSolved = [
      -(syy * bx - sxy * by) / det,
      -(-sxy * bx + sxx * by) / det
    ];
  } else {
    // Rank-1 normal flow projection along dominant eigenvector v1
    const v1x = Math.abs(sxy) > 1e-12 ? lambda1 - syy : sxx >= syy ? 1 : 0;
    const v1y = Math.abs(sxy) > 1e-12 ? sxy : sxx >= syy ? 0 : 1;
    const vNorm = Math.hypot(v1x, v1y) || 1;
    const ux = v1x / vNorm;
    const uy = v1y / vNorm;
    const proj = -(ux * bx + uy * by) / Math.max(lambda1, 1e-12);
    flowSolved = [proj * ux, proj * uy];
  }

  const flowField: FlowFieldCell[] = grads.map(({ r, c, ix, iy, it }) => {
    if (apertureAmbiguous) {
      const g2 = ix * ix + iy * iy;
      if (g2 < 1e-10) return { r, c, ix, iy, vx: 0, vy: 0 };
      return { r, c, ix, iy, vx: -(it / g2) * ix, vy: -(it / g2) * iy };
    }
    return { r, c, ix, iy, vx: flowSolved[0], vy: flowSolved[1] };
  });

  // 3. Monocular Depth MiDaS SSI Loss & 2-View DUSt3R Sim(3) Pointmap Alignment
  const dStar = [1.6, 2.1, 2.7, 3.3, 4.1, 4.9, 5.6, 6.2, 5.2, 4.0, 2.9, 2.2];
  const ssiRng = createSeededRng(512);
  const dPred = dStar.map(
    (d) => monocularScale * d + monocularShift + monocularScale * 0.008 * seededNormal(ssiRng)
  );

  const nDepth = dStar.length;
  const meanPred = dPred.reduce((s, v) => s + v, 0) / nDepth;
  const meanStar = dStar.reduce((s, v) => s + v, 0) / nDepth;
  let covPS = 0;
  let varP = 0;
  for (let i = 0; i < nDepth; i++) {
    const dp = dPred[i] - meanPred;
    const ds = dStar[i] - meanStar;
    covPS += dp * ds;
    varP += dp * dp;
  }
  const optScale = varP > 1e-12 ? covPS / varP : 1;
  const optShift = meanStar - optScale * meanPred;
  const dAligned = dPred.map((p) => optScale * p + optShift);

  let naiveL1Sum = 0;
  let ssiL1Sum = 0;
  for (let i = 0; i < nDepth; i++) {
    naiveL1Sum += Math.abs(dPred[i] - dStar[i]);
    ssiL1Sum += Math.abs(dAligned[i] - dStar[i]);
  }
  const naiveL1Error = naiveL1Sum / nDepth;
  const ssiAlignedError = ssiL1Sum / nDepth;

  // 2-View DUSt3R Pointmap Sim(3) Procrustes alignment
  const pointmapView1: Vec3[] = dStar.map((z, i) => [
    ((i % 4) - 1.5) * 0.65,
    (Math.floor(i / 4) - 1.0) * 0.55,
    z
  ]);
  const trueView2Scale = 1 / monocularScale;
  const RView2 = rotYMatrix(yawRad + 0.14);
  const tView2: Vec3 = [baselineM, -0.25, 0.45];
  const pointmapView2Raw: Vec3[] = pointmapView1.map((p) => {
    const rp = mat3VecMul(RView2, p);
    return [
      trueView2Scale * (rp[0] + tView2[0]) + trueView2Scale * 0.005 * seededNormal(ssiRng),
      trueView2Scale * (rp[1] + tView2[1]) + trueView2Scale * 0.005 * seededNormal(ssiRng),
      trueView2Scale * (rp[2] + tView2[2]) + trueView2Scale * 0.005 * seededNormal(ssiRng)
    ];
  });
  const procrustes = solveSim3Procrustes(pointmapView2Raw, pointmapView1);

  return {
    baselineM,
    camYawDeg,
    essentialMatrix,
    fundamentalMatrix,
    epipolarSamples,
    triangulationDepthErrorM,
    theoreticalSigmaZ,
    ransacInlierRate,
    ransacInliersFound,
    trueInliersCount,
    flowTexture,
    structureTensor,
    lambda1,
    lambda2,
    condRatio,
    apertureAmbiguous,
    flowTrue,
    flowSolved,
    flowField,
    dStar,
    dPred,
    dAligned,
    naiveL1Error,
    ssiAlignedError,
    optScale,
    optShift,
    pointmapView1,
    pointmapView2Aligned: procrustes.aligned,
    pointmapScaleRecovered: procrustes.scale,
    pointmapResidualM: procrustes.rmse
  };
}

// ============================================================================
// 6. PointNet Permutation Invariance, CenterPoint Heatmap & Box-MIL Projection
// ============================================================================

export interface PointNetCenterPointMilParams {
  permuteOrder?: number;
  numPoints?: number;
  boxYawDeg?: number;
  milSmoothWeight?: number;
}

export interface PointNetCenterPointMilResult {
  permuteOrder: number;
  points: Vec2[];
  canonicalPoints: Vec2[];
  mlpOutput: number[];
  pointNetOutput: number[];
  mlpOutputDrift: number;
  pointNetDrift: number;
  criticalPointIndices: number[];
  boxYawDeg: number;
  anchorBoxCorners: Vec2[];
  gtBoxCorners: Vec2[];
  anchorIoU: number;
  centerPointScore: number;
  centerHeatmap: number[][];
  iouCurve: { yawDeg: number; anchorIoU: number; centerScore: number }[];
  gtMask: number[][];
  predMask: number[][];
  boxFillMask: number[][];
  rowProj: number[];
  colProj: number[];
  rowProjGt: number[];
  colProjGt: number[];
  milProjectionLoss: number;
  milPairwiseLoss: number;
  milIoU: number;
  boxFillIoU: number;
}

function getBoxCorners(cx: number, cy: number, length: number, width: number, yawDeg: number): Vec2[] {
  const rad = (yawDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const hl = length * 0.5;
  const hw = width * 0.5;
  const local: Vec2[] = [
    [-hl, -hw],
    [hl, -hw],
    [hl, hw],
    [-hl, hw]
  ];
  return local.map(([lx, ly]) => [cx + c * lx - s * ly, cy + s * lx + c * ly]);
}

function polygonArea(poly: Vec2[]): number {
  if (poly.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    sum += x1 * y2 - x2 * y1;
  }
  return Math.abs(sum) * 0.5;
}

function clipConvexPolygon(subject: Vec2[], clipperCCW: Vec2[]): Vec2[] {
  let output = [...subject];
  for (let i = 0; i < clipperCCW.length; i++) {
    if (output.length === 0) break;
    const a = clipperCCW[i];
    const b = clipperCCW[(i + 1) % clipperCCW.length];
    const edgeDx = b[0] - a[0];
    const edgeDy = b[1] - a[1];
    const isInside = (p: Vec2) => edgeDx * (p[1] - a[1]) - edgeDy * (p[0] - a[0]) >= -1e-12;
    const intersect = (p1: Vec2, p2: Vec2): Vec2 => {
      const dpX = p2[0] - p1[0];
      const dpY = p2[1] - p1[1];
      const denom = edgeDx * dpY - edgeDy * dpX;
      if (Math.abs(denom) < 1e-12) return p2;
      const t = (edgeDx * (a[1] - p1[1]) - edgeDy * (a[0] - p1[0])) / -denom;
      return [p1[0] + t * dpX, p1[1] + t * dpY];
    };

    const input = output;
    output = [];
    for (let j = 0; j < input.length; j++) {
      const curr = input[j];
      const prev = input[(j + input.length - 1) % input.length];
      const currIn = isInside(curr);
      const prevIn = isInside(prev);
      if (currIn) {
        if (!prevIn) output.push(intersect(prev, curr));
        output.push(curr);
      } else if (prevIn) {
        output.push(intersect(prev, curr));
      }
    }
  }
  return output;
}

function rotatedRectIoU(cornersA: Vec2[], cornersB: Vec2[]): number {
  const areaA = polygonArea(cornersA);
  const areaB = polygonArea(cornersB);
  const interPoly = clipConvexPolygon(cornersA, cornersB);
  const interArea = polygonArea(interPoly);
  const union = areaA + areaB - interArea;
  return union > 1e-12 ? interArea / union : 0;
}

function buildPermutation(n: number, order: number): number[] {
  const id = Array.from({ length: n }, (_, i) => i);
  if (order === 0) return id;
  if (order === 1) return [...id].reverse();
  if (order === 2) {
    const shift = Math.max(1, Math.floor(n / 3));
    return id.map((_, i) => id[(i + shift) % n]);
  }
  if (order === 3) {
    const evens = id.filter((i) => i % 2 === 0);
    const odds = id.filter((i) => i % 2 === 1);
    return [...evens, ...odds];
  }
  const perm = [...id];
  const rng = createSeededRng(order === 4 ? 614 : 625);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  return perm;
}

export function computePointNetCenterPointMil(
  params: PointNetCenterPointMilParams = {}
): PointNetCenterPointMilResult {
  const permuteOrder = Math.round(clamp(params.permuteOrder ?? 0, 0, 5));
  const numPoints = Math.round(clamp(params.numPoints ?? 10, 6, 16));
  const boxYawDeg = clamp(params.boxYawDeg ?? 0, 0, 90);
  const milSmoothWeight = clamp(params.milSmoothWeight ?? 0.35, 0.0, 1.0);

  // 1. PointNet / Deep Sets Permutation Invariance on 2D L-bracket / chassis cloud
  const canonicalPoints: Vec2[] = Array.from({ length: numPoints }, (_, i) => {
    const t = i / Math.max(1, numPoints - 1);
    if (t <= 0.55) {
      const s = t / 0.55;
      return [-0.85 + 1.7 * s, -0.75 + 0.12 * Math.sin(4.2 * s)];
    }
    const s = (t - 0.55) / 0.45;
    return [-0.85 + 0.16 * Math.cos(3.1 * s), -0.55 + 1.45 * s];
  });

  const perm = buildPermutation(numPoints, permuteOrder);
  const points: Vec2[] = perm.map((idx) => canonicalPoints[idx]);

  // Order-sensitive flattened MLP: flat(X) -> hidden(8) -> out(3)
  const mlpRng = createSeededRng(601);
  const flatDim = numPoints * 2;
  const hiddenDim = 8;
  const outDim = 3;
  const w1Mlp: number[][] = Array.from({ length: hiddenDim }, () =>
    Array.from({ length: flatDim }, () => seededNormal(mlpRng) * 0.6)
  );
  const b1Mlp: number[] = Array.from({ length: hiddenDim }, () => seededNormal(mlpRng) * 0.15);
  const w2Mlp: number[][] = Array.from({ length: outDim }, () =>
    Array.from({ length: hiddenDim }, () => seededNormal(mlpRng) * 0.7)
  );

  const evalFlattenedMlp = (pts: Vec2[]): number[] => {
    const flat: number[] = [];
    for (const [x, y] of pts) {
      flat.push(x, y);
    }
    const h = w1Mlp.map((row, j) => {
      let s = b1Mlp[j];
      for (let m = 0; m < flatDim; m++) s += row[m] * flat[m];
      return Math.tanh(s);
    });
    return w2Mlp.map((row) => row.reduce((acc, w, j) => acc + w * h[j], 0));
  };

  // Symmetric PointNet / Deep Sets: rho(max_i phi(x_i))
  const pnRng = createSeededRng(602);
  const kFeat = 8;
  const wPhi: Vec2[] = Array.from({ length: kFeat }, () => [
    seededNormal(pnRng) * 1.1,
    seededNormal(pnRng) * 1.1
  ]);
  const bPhi: number[] = Array.from({ length: kFeat }, () => seededNormal(pnRng) * 0.25);
  const wRho: number[][] = Array.from({ length: outDim }, () =>
    Array.from({ length: kFeat }, () => seededNormal(pnRng) * 0.75)
  );

  const evalPointNet = (pts: Vec2[]): { output: number[]; criticalIndices: number[] } => {
    const pooled = new Array(kFeat).fill(-Infinity);
    const argmaxIdx = new Array(kFeat).fill(0);
    for (let i = 0; i < pts.length; i++) {
      const [x, y] = pts[i];
      for (let k = 0; k < kFeat; k++) {
        const feat = Math.tanh(wPhi[k][0] * x + wPhi[k][1] * y + bPhi[k]);
        if (feat > pooled[k]) {
          pooled[k] = feat;
          argmaxIdx[k] = i;
        }
      }
    }
    const output = wRho.map((row) => row.reduce((acc, w, k) => acc + w * pooled[k], 0));
    const uniqueCritical = Array.from(new Set(argmaxIdx)).sort((a, b) => a - b);
    return { output, criticalIndices: uniqueCritical };
  };

  const mlpCanon = evalFlattenedMlp(canonicalPoints);
  const mlpOutput = evalFlattenedMlp(points);
  const pnCanon = evalPointNet(canonicalPoints);
  const pnPerm = evalPointNet(points);

  const l2Diff = (a: number[], b: number[]): number =>
    Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) * (v - b[i]), 0));

  const mlpOutputDrift = l2Diff(mlpOutput, mlpCanon);
  const pointNetDrift = l2Diff(pnPerm.output, pnCanon.output);

  // 2. CenterPoint Anchor-Free Heatmap vs Oriented Anchor Box IoU Cliff
  const boxL = 4.4;
  const boxW = 1.8;
  const anchorBoxCorners = getBoxCorners(0, 0, boxL, boxW, 0);
  const gtBoxCorners = getBoxCorners(0, 0, boxL, boxW, boxYawDeg);
  const anchorIoU = rotatedRectIoU(anchorBoxCorners, gtBoxCorners);
  const centerPointScore = 1.0;

  // 7x7 isotropic 2D Gaussian CenterPoint heatmap over [-2.4, 2.4] m
  const heatSigma = 0.85;
  const centerHeatmap: number[][] = Array.from({ length: 7 }, (_, r) =>
    Array.from({ length: 7 }, (_, c) => {
      const gx = (c - 3) * 0.8;
      const gy = (r - 3) * 0.8;
      return Math.exp(-(gx * gx + gy * gy) / (2 * heatSigma * heatSigma));
    })
  );

  const iouCurve: { yawDeg: number; anchorIoU: number; centerScore: number }[] = [];
  for (let deg = 0; deg <= 90; deg += 15) {
    iouCurve.push({
      yawDeg: deg,
      anchorIoU: rotatedRectIoU(anchorBoxCorners, getBoxCorners(0, 0, boxL, boxW, deg)),
      centerScore: 1.0
    });
  }

  // 3. Box-Supervised MIL Crossing-Projection Loss (book3 Ch. 20)
  // 8x8 mask with tight box r in [1..6], c in [1..6] and irregular 16-pixel L-silhouette
  const gridN = 8;
  const gtMask: number[][] = Array.from({ length: gridN }, () => Array(gridN).fill(0));
  const gtCoords: [number, number][] = [
    [1, 1], [1, 2],
    [2, 1], [2, 2],
    [3, 2], [3, 3],
    [4, 2], [4, 3], [4, 4],
    [5, 3], [5, 4], [5, 5], [5, 6],
    [6, 4], [6, 5], [6, 6]
  ];
  for (const [r, c] of gtCoords) gtMask[r][c] = 1;

  const boxFillMask: number[][] = Array.from({ length: gridN }, (_, r) =>
    Array.from({ length: gridN }, (_, c) => (r >= 1 && r <= 6 && c >= 1 && c <= 6 ? 1 : 0))
  );
  const boxFillIoU = computeMaskIoU(boxFillMask, gtMask);

  const rowProjGt: number[] = gtMask.map((row) => Math.max(...row));
  const colProjGt: number[] = Array.from({ length: gridN }, (_, c) =>
    Math.max(...gtMask.map((row) => row[c]))
  );

  // Pairwise appearance intensities (boundary-aware BoxInst color affinity)
  const intensity: number[][] = gtMask.map((row, r) =>
    row.map((v, c) => (v === 1 ? 0.85 : 0.2) + 0.015 * Math.sin(r * 1.7 + c * 2.3))
  );
  const sigmaI = 0.14;
  const affinity = (r1: number, c1: number, r2: number, c2: number): number => {
    const diff = intensity[r1][c1] - intensity[r2][c2];
    return Math.exp(-(diff * diff) / (2 * sigmaI * sigmaI));
  };

  // Optimize logits inside box r in [1..6], c in [1..6] starting from uniform M = 0.5
  const logits: number[][] = Array.from({ length: gridN }, () => Array(gridN).fill(-12));
  for (let r = 1; r <= 6; r++) {
    for (let c = 1; c <= 6; c++) logits[r][c] = 0.0;
  }

  const sigmoid = (z: number) => 1 / (1 + Math.exp(-clamp(z, -20, 20)));
  const tau = 0.08;
  const lr = 0.65;
  let probs: number[][] = Array.from({ length: gridN }, () => Array(gridN).fill(0));

  for (let step = 0; step < 50; step++) {
    for (let r = 0; r < gridN; r++) {
      for (let c = 0; c < gridN; c++) {
        probs[r][c] = r >= 1 && r <= 6 && c >= 1 && c <= 6 ? sigmoid(logits[r][c]) : 0;
      }
    }

    const gradM: number[][] = Array.from({ length: gridN }, () => Array(gridN).fill(0));

    // Row-max MIL crossing projection gradients (smooth softmax-max over c in [1..6])
    for (let r = 1; r <= 6; r++) {
      const mRow = probs[r].slice(1, 7);
      const maxVal = Math.max(...mRow);
      const w = mRow.map((v) => Math.exp((v - maxVal) / tau));
      const wSum = w.reduce((s, v) => s + v, 0) || 1;
      const wNorm = w.map((v) => v / wSum);
      const rProj = clamp(wNorm.reduce((s, wi, idx) => s + wi * mRow[idx], 0), 1e-6, 1 - 1e-6);
      // BCE gradient d(-log(rProj)) / d(rProj) = -1 / rProj (since rowProjGt[r] === 1)
      const dLossDRow = -1 / rProj;
      for (let idx = 0; idx < 6; idx++) {
        const dProjDM = wNorm[idx] * (1 + (mRow[idx] - rProj) / tau);
        gradM[r][idx + 1] += dLossDRow * dProjDM;
      }
    }

    // Col-max MIL crossing projection gradients (smooth softmax-max over r in [1..6])
    for (let c = 1; c <= 6; c++) {
      const mCol = [1, 2, 3, 4, 5, 6].map((r) => probs[r][c]);
      const maxVal = Math.max(...mCol);
      const w = mCol.map((v) => Math.exp((v - maxVal) / tau));
      const wSum = w.reduce((s, v) => s + v, 0) || 1;
      const wNorm = w.map((v) => v / wSum);
      const cProj = clamp(wNorm.reduce((s, wi, idx) => s + wi * mCol[idx], 0), 1e-6, 1 - 1e-6);
      const dLossDCol = -1 / cProj;
      for (let idx = 0; idx < 6; idx++) {
        const dProjDM = wNorm[idx] * (1 + (mCol[idx] - cProj) / tau);
        gradM[idx + 1][c] += dLossDCol * dProjDM;
      }
    }

    // Pairwise BoxInst affinity smoothness term over 4-connected neighbors
    if (milSmoothWeight > 0) {
      const dirs = [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1]
      ];
      for (let r = 1; r <= 6; r++) {
        for (let c = 1; c <= 6; c++) {
          for (const [dr, dc] of dirs) {
            const nr = r + dr;
            const nc = c + dc;
            const wPq = affinity(r, c, nr, nc);
            gradM[r][c] += milSmoothWeight * 2.2 * wPq * (probs[r][c] - probs[nr][nc]);
          }
        }
      }
    }

    for (let r = 1; r <= 6; r++) {
      for (let c = 1; c <= 6; c++) {
        const p = probs[r][c];
        logits[r][c] = clamp(logits[r][c] - lr * gradM[r][c] * p * (1 - p), -8, 8);
      }
    }
  }

  // Final probability mask & exact row-max / col-max projection losses
  const predMask: number[][] = Array.from({ length: gridN }, (_, r) =>
    Array.from({ length: gridN }, (_, c) => (r >= 1 && r <= 6 && c >= 1 && c <= 6 ? sigmoid(logits[r][c]) : 0))
  );
  const rowProj = predMask.map((row) => Math.max(...row));
  const colProj = Array.from({ length: gridN }, (_, c) =>
    Math.max(...predMask.map((row) => row[c]))
  );

  // Exact Dice + BCE projection loss across rows and cols
  const projLoss1D = (proj: number[], target: number[]): number => {
    let bce = 0;
    let inter = 0;
    let sumP = 0;
    let sumT = 0;
    for (let i = 0; i < proj.length; i++) {
      const p = clamp(proj[i], 1e-6, 1 - 1e-6);
      const t = target[i];
      bce += -(t * Math.log(p) + (1 - t) * Math.log(1 - p));
      inter += p * t;
      sumP += p;
      sumT += t;
    }
    const dice = 1 - (2 * inter + 1e-6) / (sumP + sumT + 1e-6);
    return bce / proj.length + dice;
  };
  const milProjectionLoss = projLoss1D(rowProj, rowProjGt) + projLoss1D(colProj, colProjGt);

  let milPairwiseLoss = 0;
  for (let r = 1; r <= 6; r++) {
    for (let c = 1; c <= 6; c++) {
      if (r + 1 < gridN) {
        milPairwiseLoss += affinity(r, c, r + 1, c) * Math.pow(predMask[r][c] - predMask[r + 1][c], 2);
      }
      if (c + 1 < gridN) {
        milPairwiseLoss += affinity(r, c, r, c + 1) * Math.pow(predMask[r][c] - predMask[r][c + 1], 2);
      }
    }
  }

  const predBinary = predMask.map((row) => row.map((v) => (v >= 0.5 ? 1 : 0)));
  const milIoU = computeMaskIoU(predBinary, gtMask);

  return {
    permuteOrder,
    points,
    canonicalPoints,
    mlpOutput,
    pointNetOutput: pnPerm.output,
    mlpOutputDrift,
    pointNetDrift,
    criticalPointIndices: pnPerm.criticalIndices,
    boxYawDeg,
    anchorBoxCorners,
    gtBoxCorners,
    anchorIoU,
    centerPointScore,
    centerHeatmap,
    iouCurve,
    gtMask,
    predMask,
    boxFillMask,
    rowProj,
    colProj,
    rowProjGt,
    colProjGt,
    milProjectionLoss,
    milPairwiseLoss,
    milIoU,
    boxFillIoU
  };
}
