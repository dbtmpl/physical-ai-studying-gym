/**
 * Spatial Computer Vision, Open-Vocabulary Detection, Neural Fields & Generative Perception Simulation Kernels
 *
 * All solvers are deterministic and implement exact numerical algorithms for:
 * 1. DETR object queries (Hungarian matching) & DINOv2 self-distillation dynamics with centering.
 * 2. Potts/CRF graph cuts (ICM), SAM prompt disambiguation, and multi-frame memory bank tracking.
 * 3. Sparse voxel 3D submanifold convolutions vs dense MACs, Lift-Splat-Shoot (LSS) BEV ray unprojection, and LiDAR fusion.
 * 4. Generative perception Expected Information Gain (EIG), latent diffusion depth ensembles, and closed-loop world model policy bootstrap CI evaluation.
 */

import { type Matrix, createSeededRng, seededNormal } from "./mlTheoryCore";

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
  const K = 8;
  let cVector: number[] = new Array(K).fill(1.0 / K);
  let studentLogits: number[] = new Array(K).fill(0).map((_, i) => (i === 0 ? 2.5 : 0.2));
  let teacherLogits: number[] = [...studentLogits];

  for (let step = 0; step < 12; step++) {
    for (let k = 0; k < K; k++) {
      teacherLogits[k] = 0.9 * teacherLogits[k] + 0.1 * studentLogits[k];
    }
    if (dinoCentering) {
      const meanT = teacherLogits.reduce((a, b) => a + b, 0) / K;
      for (let k = 0; k < K; k++) {
        cVector[k] = 0.85 * cVector[k] + 0.15 * meanT;
        teacherLogits[k] -= cVector[k];
      }
    } else {
      studentLogits[0] += 0.8;
    }
    if (dinoCentering) {
      const noise = (step % 2 === 0 ? 0.2 : -0.2);
      studentLogits[step % K] += noise;
    }
  }

  const effectiveTemp = dinoCentering ? Math.max(dinoTeacherTemp, 0.15) : dinoTeacherTemp;
  const tExp = teacherLogits.map(l => {
    const scaled = l / effectiveTemp;
    return Math.exp(clamp(scaled, -40, 40));
  });
  const tSum = tExp.reduce((a, b) => a + b, 0);
  const tProbs = tExp.map(v => v / (tSum || 1));
  const dinoMaxProb = Math.max(...tProbs);
  let entropy = 0;
  for (const p of tProbs) {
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
