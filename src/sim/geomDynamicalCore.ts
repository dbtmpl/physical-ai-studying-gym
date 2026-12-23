/**
 * Geometric & Dynamical Core Simulation Kernels (Wave 5A, Pillar F3, Labs G.1..G.3)
 *
 * Deterministic, zero-shortcut pure TypeScript simulation kernels:
 * 1. computeGroupSteerableConv (Lab G.1): C4 group steerable CNN & circular harmonic steerability
 * 2. computeGnnOversmoothingAndWl (Lab G.2): GNN message passing over smoothing, Dirichlet energy, 1-WL graph isomorphism, Fiedler eigenvalue
 * 3. computeHyperbolicPoincare (Lab G.3): Poincaré disk model, Mobius addition, geodesics, Lorentz hyperboloid, tree distortion
 */

import {
  Matrix,
  Vec2,
  matrixIdentity,
  matrixMul,
  matrixTranspose,
  symmetricJacobiEigenvalues
} from "./mlTheoryCore";

// ============================================================================
// Helper Utilities
// ============================================================================

export function rot90(M: Matrix, k: number): Matrix {
  const N = M.length;
  const turns = ((k % 4) + 4) % 4;
  let curr = M.map(row => [...row]);
  for (let t = 0; t < turns; t++) {
    const next: Matrix = Array.from({ length: N }, () => Array(N).fill(0));
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        next[N - 1 - c][r] = curr[r][c];
      }
    }
    curr = next;
  }
  return curr;
}

function matrixL2Norm(M: Matrix): number {
  let sumSq = 0;
  for (let r = 0; r < M.length; r++) {
    for (let c = 0; c < M[0].length; c++) {
      sumSq += M[r][c] * M[r][c];
    }
  }
  return Math.sqrt(sumSq);
}

function matrixDiffNorm(A: Matrix, B: Matrix): number {
  let sumSq = 0;
  for (let r = 0; r < A.length; r++) {
    for (let c = 0; c < A[0].length; c++) {
      const diff = A[r][c] - B[r][c];
      sumSq += diff * diff;
    }
  }
  return Math.sqrt(sumSq);
}

function matrixMaxAbsDiff(A: Matrix, B: Matrix): number {
  let maxDiff = 0;
  for (let r = 0; r < A.length; r++) {
    for (let c = 0; c < A[0].length; c++) {
      const diff = Math.abs(A[r][c] - B[r][c]);
      if (diff > maxDiff) maxDiff = diff;
    }
  }
  return maxDiff;
}

// ============================================================================
// 1. computeGroupSteerableConv (Lab G.1)
// ============================================================================

export interface GroupSteerableResult {
  inputGrid: Matrix; // 9x9 L-motif rotated by rotIdx*90 deg
  rotatedInputGrid: Matrix; // exact 90-deg*rotIdx rotation of base L-motif (same as inputGrid)
  planarBaseOut: Matrix; // 7x7 valid Z^2 conv output on unrotated base motif (3x3 edge kernel)
  planarRotOut: Matrix; // 7x7 valid Z^2 conv output on rotated inputGrid
  planarEquivError: number; // L2 norm diff between planarRotOut and rot90(planarBaseOut, rotIdx) / norm
  groupBaseChannels: Matrix[]; // 4 x (7x7) C4-lifted orientation channels on base motif
  groupRotChannels: Matrix[]; // 4 x (7x7) C4-lifted orientation channels on rotated inputGrid
  groupEquivError: number; // exact normalized L2 error verifying groupRotChannels[c] === rot90(groupBaseChannels[(c - rotIdx + 4) % 4], rotIdx) (< 1e-12)
  groupPooledBase: Matrix; // 7x7 invariant max-pool over 4 orientations on base
  groupPooledRot: Matrix; // 7x7 invariant max-pool over 4 orientations on rotated
  steerableCosGrid: Matrix; // 15x15 circular harmonic basis psi_m^cos(x, y)
  steerableSinGrid: Matrix; // 15x15 circular harmonic basis psi_m^sin(x, y)
  steerableRotatedDirect: Matrix; // 15x15 psi_m(R_{-theta} [x, y]) evaluated directly
  steerableRotatedIrrep: Matrix; // 15x15 linear combo via 2x2 irrep rho_m(theta)
  irrepMatrix: [[number, number], [number, number]]; // [[cos(m*theta), -sin(m*theta)], [sin(m*theta), cos(m*theta)]]
  steerError: number; // max abs error between direct and irrep rotation (< 1e-12)
}

export function computeGroupSteerableConv(params?: {
  rotIdx?: number;
  irrepM?: number;
  steerTheta?: number;
}): GroupSteerableResult {
  const rotIdx = ((params?.rotIdx ?? 1) % 4 + 4) % 4;
  const irrepM = params?.irrepM ?? 1;
  const steerTheta = params?.steerTheta ?? Math.PI / 3;

  // 9x9 asymmetric L-motif
  const baseL: Matrix = Array.from({ length: 9 }, () => Array(9).fill(0));
  for (let r = 2; r <= 7; r++) baseL[r][2] = 1.0; // vertical stem
  for (let c = 2; c <= 6; c++) baseL[7][c] = 1.0; // horizontal base (asymmetric length)

  const rotatedInputGrid = rot90(baseL, rotIdx);
  const inputGrid = rotatedInputGrid.map(row => [...row]);

  // 3x3 asymmetric oriented kernel K0 (Sobel-x)
  const K0: Matrix = [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
  ];

  // Valid convolution 9x9 -> 7x7
  function validConv(image: Matrix, kernel: Matrix): Matrix {
    const H = image.length;
    const W = image[0].length;
    const kH = kernel.length;
    const kW = kernel[0].length;
    const outH = H - kH + 1;
    const outW = W - kW + 1;
    const out: Matrix = Array.from({ length: outH }, () => Array(outW).fill(0));
    for (let r = 0; r < outH; r++) {
      for (let c = 0; c < outW; c++) {
        let sum = 0;
        for (let kr = 0; kr < kH; kr++) {
          for (let kc = 0; kc < kW; kc++) {
            sum += image[r + kr][c + kc] * kernel[kr][kc];
          }
        }
        out[r][c] = sum;
      }
    }
    return out;
  }

  const planarBaseOut = validConv(baseL, K0);
  const planarRotOut = validConv(inputGrid, K0);

  const expectedPlanarRot = rot90(planarBaseOut, rotIdx);
  const planarDiff = matrixDiffNorm(planarRotOut, expectedPlanarRot);
  const planarNorm = matrixL2Norm(expectedPlanarRot);
  const planarEquivError = planarNorm > 1e-12 ? planarDiff / planarNorm : planarDiff;

  // C4-lifted orientation channels (c = 0..3)
  const kernelsC4 = [0, 1, 2, 3].map(c => rot90(K0, c));
  const groupBaseChannels = kernelsC4.map(k => validConv(baseL, k));
  const groupRotChannels = kernelsC4.map(k => validConv(inputGrid, k));

  // Verify groupEquivError: groupRotChannels[c] === rot90(groupBaseChannels[(c - rotIdx + 4) % 4], rotIdx)
  let maxGroupErr = 0;
  let totalGroupNorm = 0;
  for (let c = 0; c < 4; c++) {
    const srcIdx = (c - rotIdx + 4) % 4;
    const expectedChannel = rot90(groupBaseChannels[srcIdx], rotIdx);
    const diff = matrixDiffNorm(groupRotChannels[c], expectedChannel);
    const norm = matrixL2Norm(expectedChannel);
    if (norm > 1e-12) {
      maxGroupErr = Math.max(maxGroupErr, diff / norm);
    } else {
      maxGroupErr = Math.max(maxGroupErr, diff);
    }
    totalGroupNorm += norm;
  }
  const groupEquivError = maxGroupErr;

  // Invariant max-pool over 4 orientations on base and rot
  const groupPooledBase: Matrix = Array.from({ length: 7 }, () => Array(7).fill(0));
  const groupPooledRot: Matrix = Array.from({ length: 7 }, () => Array(7).fill(0));
  for (let r = 0; r < 7; r++) {
    for (let c = 0; c < 7; c++) {
      let maxB = -Infinity;
      let maxR = -Infinity;
      for (let ch = 0; ch < 4; ch++) {
        if (groupBaseChannels[ch][r][c] > maxB) maxB = groupBaseChannels[ch][r][c];
        if (groupRotChannels[ch][r][c] > maxR) maxR = groupRotChannels[ch][r][c];
      }
      groupPooledBase[r][c] = maxB;
      groupPooledRot[r][c] = maxR;
    }
  }

  // Steerable circular harmonics on 15x15 grid [-2, 2]^2
  const gridSize = 15;
  const steerableCosGrid: Matrix = Array.from({ length: gridSize }, () => Array(gridSize).fill(0));
  const steerableSinGrid: Matrix = Array.from({ length: gridSize }, () => Array(gridSize).fill(0));
  const steerableRotatedDirect: Matrix = Array.from({ length: gridSize }, () => Array(gridSize).fill(0));
  const steerableRotatedIrrep: Matrix = Array.from({ length: gridSize }, () => Array(gridSize).fill(0));

  const centerIdx = 7;
  const hStep = 4.0 / (gridSize - 1);

  for (let r = 0; r < gridSize; r++) {
    const y = (r - centerIdx) * hStep;
    for (let c = 0; c < gridSize; c++) {
      const x = (c - centerIdx) * hStep;
      const radSq = x * x + y * y;
      const rad = Math.sqrt(radSq);
      const phi = Math.atan2(y, x);

      const env = Math.exp(-radSq / 1.2) * (irrepM === 0 ? 1 : Math.pow(rad, irrepM));
      const valCos = env * Math.cos(irrepM * phi);
      const valSin = env * Math.sin(irrepM * phi);

      steerableCosGrid[r][c] = valCos;
      steerableSinGrid[r][c] = valSin;

      // Direct rotation: psi(R_{-theta} [x, y]) where R_{-theta} rotates coordinates by -steerTheta
      const cosT = Math.cos(-steerTheta);
      const sinT = Math.sin(-steerTheta);
      const rx = cosT * x - sinT * y;
      const ry = sinT * x + cosT * y;
      const rRadSq = rx * rx + ry * ry;
      const rRad = Math.sqrt(rRadSq);
      const rPhi = Math.atan2(ry, rx);
      const rEnv = Math.exp(-rRadSq / 1.2) * (irrepM === 0 ? 1 : Math.pow(rRad, irrepM));
      steerableRotatedDirect[r][c] = rEnv * Math.cos(irrepM * rPhi);

      // Irrep combination: cos(m*theta)*psiCos + sin(m*theta)*psiSin
      const valIrrep = Math.cos(irrepM * steerTheta) * valCos + Math.sin(irrepM * steerTheta) * valSin;
      steerableRotatedIrrep[r][c] = valIrrep;
    }
  }

  const cosMTh = Math.cos(irrepM * steerTheta);
  const sinMTh = Math.sin(irrepM * steerTheta);
  const irrepMatrix: [[number, number], [number, number]] = [
    [cosMTh, -sinMTh],
    [sinMTh, cosMTh]
  ];

  const steerError = matrixMaxAbsDiff(steerableRotatedDirect, steerableRotatedIrrep);

  return {
    inputGrid,
    rotatedInputGrid,
    planarBaseOut,
    planarRotOut,
    planarEquivError,
    groupBaseChannels,
    groupRotChannels,
    groupEquivError,
    groupPooledBase,
    groupPooledRot,
    steerableCosGrid,
    steerableSinGrid,
    steerableRotatedDirect,
    steerableRotatedIrrep,
    irrepMatrix,
    steerError
  };
}

// ============================================================================
// 2. computeGnnOversmoothingAndWl (Lab G.2)
// ============================================================================

export interface GnnOversmoothingWlResult {
  edges: [number, number][]; // 8-node barbell edges
  initialFeatures: Vec2[]; // 8 initial 2D node features (2 communities)
  embeddings: Vec2[]; // 8 node features at layer depthL
  dirichletHistory: number[]; // exact E(X^(l)) for l = 0..16
  separationRatioHistory: number[]; // inter-community dist / (intra-community dist + 1e-6)
  edgesC6: [number, number][]; // single 6-cycle
  edges2C3: [number, number][]; // two disjoint 3-cycles
  wlColorsC6: number[]; // final 1-WL color ids (length 6)
  wlColors2C3: number[]; // final 1-WL color ids (length 6)
  wlDistinguishes: boolean; // MUST be false (both are 2-regular!)
  fiedlerC6: number; // exact lambda_2(L_C6) = 1.0
  fiedler2C3: number; // exact lambda_2(L_2C3) = 0.0
  cycleAugmentedDistinguishes: boolean; // MUST be true (triangle count 0 vs 1!)
}

export function computeGnnOversmoothingAndWl(params?: {
  aggregation?: "gcn" | "mean" | "sum" | "gat";
  depthL?: number;
  residualAlpha?: number;
  attnSharpness?: number;
}): GnnOversmoothingWlResult {
  const aggregation = params?.aggregation ?? "gcn";
  const depthL = params?.depthL ?? 16;
  const residualAlpha = params?.residualAlpha ?? 0.0;
  const attnSharpness = params?.attnSharpness ?? 1.0;

  // 8-node barbell graph: clique {0,1,2,3} + clique {4,5,6,7} + bridge (3,4)
  const edges: [number, number][] = [];
  // Clique 1
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      edges.push([i, j]);
      edges.push([j, i]);
    }
  }
  // Clique 2
  for (let i = 4; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      edges.push([i, j]);
      edges.push([j, i]);
    }
  }
  // Bridge
  edges.push([3, 4]);
  edges.push([4, 3]);

  const numNodes = 8;
  const initialFeatures: Vec2[] = [
    [-1.5, 0.5], [-1.6, 0.3], [-1.4, 0.6], [-1.5, 0.4], // Comm 0
    [1.5, -0.5], [1.6, -0.3], [1.4, -0.6], [1.5, -0.4]  // Comm 1
  ];

  // Adjacency list and degrees
  const adj: number[][] = Array.from({ length: numNodes }, () => []);
  const degrees = Array(numNodes).fill(0);
  for (const [u, v] of edges) {
    if (!adj[u].includes(v)) adj[u].push(v);
    degrees[u]++;
  }

  // Helper to compute Dirichlet energy E(X) = 0.5 * sum_{(u,v)} ||x_u - x_v||^2
  function computeDirichlet(features: Vec2[]): number {
    let energy = 0;
    // unique undirected edges
    const seen = new Set<string>();
    for (const [u, v] of edges) {
      const key = u < v ? `${u}-${v}` : `${v}-${u}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const dx = features[u][0] - features[v][0];
      const dy = features[u][1] - features[v][1];
      energy += dx * dx + dy * dy;
    }
    return energy;
  }

  // Helper to compute separation ratio: inter-community dist / (intra-community dist + 1e-6)
  function computeSeparationRatio(features: Vec2[]): number {
    let intraSum = 0;
    let intraCount = 0;
    // Comm 0: 0..3, Comm 1: 4..7
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const dx = features[i][0] - features[j][0];
        const dy = features[i][1] - features[j][1];
        intraSum += Math.sqrt(dx * dx + dy * dy);
        intraCount++;
      }
    }
    for (let i = 4; i < 8; i++) {
      for (let j = i + 1; j < 8; j++) {
        const dx = features[i][0] - features[j][0];
        const dy = features[i][1] - features[j][1];
        intraSum += Math.sqrt(dx * dx + dy * dy);
        intraCount++;
      }
    }
    const avgIntra = intraCount > 0 ? intraSum / intraCount : 1e-6;

    let interSum = 0;
    let interCount = 0;
    for (let i = 0; i < 4; i++) {
      for (let j = 4; j < 8; j++) {
        const dx = features[i][0] - features[j][0];
        const dy = features[i][1] - features[j][1];
        interSum += Math.sqrt(dx * dx + dy * dy);
        interCount++;
      }
    }
    const avgInter = interCount > 0 ? interSum / interCount : 0;
    return avgInter / (avgIntra + 1e-6);
  }

  const dirichletHistory: number[] = [];
  const separationRatioHistory: number[] = [];

  let currentX = initialFeatures.map(f => [...f] as Vec2);
  let embeddings: Vec2[] = currentX.map(f => [...f] as Vec2);
  dirichletHistory.push(computeDirichlet(currentX));
  separationRatioHistory.push(computeSeparationRatio(currentX));

  for (let l = 0; l < 16; l++) {
    const nextX: Vec2[] = Array.from({ length: numNodes }, () => [0, 0]);
    for (let i = 0; i < numNodes; i++) {
      const neighbors = [...adj[i], i]; // include self-loop
      const d_i = degrees[i] + 1; // including self-loop

      let aggX = 0;
      let aggY = 0;

      if (aggregation === "gcn") {
        let normSum = 0;
        const weights: [number, number, number, number][] = []; // [j, weight, xj, yj]
        for (const j of neighbors) {
          const d_j = degrees[j] + 1;
          const w = 1.0 / Math.sqrt(d_i * d_j);
          weights.push([j, w, currentX[j][0], currentX[j][1]]);
          normSum += w;
        }
        for (const [, w, xj, yj] of weights) {
          aggX += (w / normSum) * xj;
          aggY += (w / normSum) * yj;
        }
      } else if (aggregation === "mean") {
        for (const j of neighbors) {
          aggX += currentX[j][0];
          aggY += currentX[j][1];
        }
        aggX /= neighbors.length;
        aggY /= neighbors.length;
      } else if (aggregation === "sum") {
        for (const j of neighbors) {
          aggX += currentX[j][0];
          aggY += currentX[j][1];
        }
        aggX /= 4.0; // scaled by max degree 4
        aggY /= 4.0;
      } else if (aggregation === "gat") {
        // GAT attention over neighbors
        const rawAttns: number[] = [];
        for (const j of neighbors) {
          const dx = currentX[i][0] - currentX[j][0];
          const dy = currentX[i][1] - currentX[j][1];
          const distSq = dx * dx + dy * dy;
          rawAttns.push(Math.exp(-attnSharpness * distSq));
        }
        const sumAttn = rawAttns.reduce((a, b) => a + b, 1e-12);
        for (let idx = 0; idx < neighbors.length; idx++) {
          const j = neighbors[idx];
          const alpha = rawAttns[idx] / sumAttn;
          aggX += alpha * currentX[j][0];
          aggY += alpha * currentX[j][1];
        }
      }

      // Blend with residual
      const updatedX = (1 - residualAlpha) * aggX + residualAlpha * currentX[i][0];
      const updatedY = (1 - residualAlpha) * aggY + residualAlpha * currentX[i][1];
      nextX[i] = [updatedX, updatedY];
    }
    currentX = nextX;
    if (l + 1 === depthL) {
      embeddings = currentX.map(f => [...f] as Vec2);
    }
    dirichletHistory.push(computeDirichlet(currentX));
    separationRatioHistory.push(computeSeparationRatio(currentX));
  }

  // 1-WL Graph Isomorphism test on C6 vs 2 x C3
  // C6: 0-1-2-3-4-5-0
  const edgesC6: [number, number][] = [
    [0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2],
    [3, 4], [4, 3], [4, 5], [5, 4], [5, 0], [0, 5]
  ];
  // 2 x C3: triangle 0-1-2-0 and triangle 3-4-5-3
  const edges2C3: [number, number][] = [
    [0, 1], [1, 0], [1, 2], [2, 1], [2, 0], [0, 2],
    [3, 4], [4, 3], [4, 5], [5, 4], [5, 3], [3, 5]
  ];

  function run1WL(n: number, adjList: number[][], rounds = 4): number[] {
    let colors = Array(n).fill(1);
    for (let r = 0; r < rounds; r++) {
      const signatures: string[] = [];
      for (let i = 0; i < n; i++) {
        const neighborColors = adjList[i].map(nbr => colors[nbr]).sort((a, b) => a - b);
        signatures.push(`${colors[i]}:${neighborColors.join(",")}`);
      }
      // Map signatures to canonical color IDs
      const uniqueSigs = Array.from(new Set(signatures)).sort();
      colors = signatures.map(sig => uniqueSigs.indexOf(sig) + 1);
    }
    return colors;
  }

  const adjC6 = Array.from({ length: 6 }, (_, i) => [(i + 1) % 6, (i + 5) % 6]);
  const adj2C3 = [
    [1, 2], [0, 2], [0, 1],
    [4, 5], [3, 5], [3, 4]
  ];

  const wlColorsC6 = run1WL(6, adjC6, 4);
  const wlColors2C3 = run1WL(6, adj2C3, 4);

  // Compare sorted color histograms
  const histC6 = [...wlColorsC6].sort((a, b) => a - b);
  const hist2C3 = [...wlColors2C3].sort((a, b) => a - b);
  const wlDistinguishes = JSON.stringify(histC6) !== JSON.stringify(hist2C3); // 1-WL fails on regular graphs with same degree sequence!

  // Graph Laplacian eigenvalues (Fiedler value lambda_2)
  // L = D - A
  function getFiedler(n: number, adjList: number[][]): number {
    const L: Matrix = Array.from({ length: n }, () => Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      L[i][i] = adjList[i].length;
      for (const j of adjList[i]) {
        L[i][j] = -1;
      }
    }
    const { eigenvalues } = symmetricJacobiEigenvalues(L);
    const sorted = [...eigenvalues].sort((a, b) => a - b);
    return Math.abs(sorted[1]) < 1e-10 ? 0 : sorted[1];
  }

  const fiedlerC6 = getFiedler(6, adjC6);
  const fiedler2C3 = getFiedler(6, adj2C3);

  // Cycle-augmented 1-WL: count triangles incident to each node dynamically
  function triangleCounts(n: number, adjList: number[][]): number[] {
    const counts: number[] = [];
    for (let i = 0; i < n; i++) {
      let tri = 0;
      const nbrs = adjList[i];
      for (let a = 0; a < nbrs.length; a++) {
        for (let b = a + 1; b < nbrs.length; b++) {
          if (adjList[nbrs[a]].includes(nbrs[b])) tri++;
        }
      }
      counts.push(tri);
    }
    return counts.sort((a, b) => a - b);
  }
  const triC6 = triangleCounts(6, adjC6);
  const tri2C3 = triangleCounts(6, adj2C3);
  const cycleAugmentedDistinguishes = JSON.stringify(triC6) !== JSON.stringify(tri2C3);

  return {
    edges,
    initialFeatures,
    embeddings,
    dirichletHistory,
    separationRatioHistory,
    edgesC6,
    edges2C3,
    wlColorsC6,
    wlColors2C3,
    wlDistinguishes,
    fiedlerC6,
    fiedler2C3,
    cycleAugmentedDistinguishes
  };
}

// ============================================================================
// 3. computeHyperbolicPoincare (Lab G.3)
// ============================================================================

export interface HyperbolicPoincareResult {
  c: number; // positive curvature parameter c = -K >= 0.02
  p1: Vec2; // point 1 in unit display disk (||u|| < 0.92)
  p2: Vec2; // point 2 in unit display disk
  geodesicPoints: Vec2[]; // 33 points along exact Poincare orthogonal circular-arc geodesic in display disk coords
  hyperbolicDist: number; // exact d_c(p1/sqrt(c), p2/sqrt(c))
  euclideanDist: number; // Euclidean distance in unit display disk
  lorentzP1: [number, number, number]; // (x0, x1, x2) on hyperboloid sheet -x0^2 + c*(x1^2+x2^2) = -1
  minkowskiCheck: number; // |-x0^2 + c*(x1^2+x2^2) + 1| (< 1e-10)
  treeNodesHyp: Vec2[]; // 15-node depth-3 binary tree in display disk coords
  treeNodesEuc: Vec2[]; // 15-node depth-3 binary tree in Euclidean disk coords
  treeEdges: [number, number][]; // 14 parent-child edges
  hypDistortion: number; // mean relative distance distortion on all pairs of 15 nodes in Poincare B_c^2
  eucDistortion: number; // mean relative distance distortion on all pairs of 15 nodes in Euclidean R^2
}

export function computeHyperbolicPoincare(params?: {
  curvatureK?: number;
  p1?: Vec2;
  p2?: Vec2;
  treeSpread?: number;
}): HyperbolicPoincareResult {
  const curvatureK = params?.curvatureK ?? -1.0;
  const c = Math.max(0.02, -curvatureK);
  const sqrtC = Math.sqrt(c);

  const rawP1 = params?.p1 ?? [0.45, 0.35];
  const rawP2 = params?.p2 ?? [-0.5, 0.4];
  const treeSpread = params?.treeSpread ?? 0.85;

  // Ensure points lie within display disk ||u|| < 0.92
  function clampDisplay(v: Vec2): Vec2 {
    const mag = Math.sqrt(v[0] * v[0] + v[1] * v[1]);
    const maxR = 0.90;
    if (mag > maxR) {
      return [ (v[0] / mag) * maxR, (v[1] / mag) * maxR ];
    }
    return [...v];
  }

  const p1 = clampDisplay(rawP1);
  const p2 = clampDisplay(rawP2);

  // Mobius operations in ball model B_c^2
  // x = u / sqrt(c)
  function dot(a: Vec2, b: Vec2): number {
    return a[0] * b[0] + a[1] * b[1];
  }

  function norm(a: Vec2): number {
    return Math.sqrt(dot(a, a));
  }

  function mobiusAdd(x: Vec2, y: Vec2, cVal: number): Vec2 {
    const cDot = dot(x, y);
    const xSq = dot(x, x);
    const ySq = dot(y, y);
    const denom = 1.0 + 2.0 * cVal * cDot + cVal * cVal * xSq * ySq;
    if (Math.abs(denom) < 1e-12) return [...x];
    const factor1 = (1.0 + 2.0 * cVal * cDot + cVal * ySq) / denom;
    const factor2 = (1.0 - cVal * xSq) / denom;
    return [
      factor1 * x[0] + factor2 * y[0],
      factor1 * x[1] + factor2 * y[1]
    ];
  }

  function mobiusScalarMul(t: number, x: Vec2, cVal: number): Vec2 {
    const nx = norm(x);
    if (nx < 1e-12) return [0, 0];
    const sC = Math.sqrt(cVal);
    const arg = Math.min(0.999999, Math.max(-0.999999, sC * nx));
    const scale = (1.0 / sC) * Math.tanh(t * Math.atanh(arg)) / nx;
    return [scale * x[0], scale * x[1]];
  }

  function poincareDist(x: Vec2, y: Vec2, cVal: number): number {
    const negX: Vec2 = [-x[0], -x[1]];
    const diff = mobiusAdd(negX, y, cVal);
    const ndiff = norm(diff);
    const sC = Math.sqrt(cVal);
    const arg = Math.min(0.999999, Math.max(0, sC * ndiff));
    return (2.0 / sC) * Math.atanh(arg);
  }

  // Convert display coordinates u to ball model x = u / sqrt(c)
  const x1_ball: Vec2 = [p1[0] / sqrtC, p1[1] / sqrtC];
  const x2_ball: Vec2 = [p2[0] / sqrtC, p2[1] / sqrtC];

  const hyperbolicDist = poincareDist(x1_ball, x2_ball, c);
  const euclideanDist = Math.sqrt(Math.pow(p1[0] - p2[0], 2) + Math.pow(p1[1] - p2[1], 2));

  // Geodesic points (33 points)
  const geodesicPoints: Vec2[] = [];
  const negX1: Vec2 = [-x1_ball[0], -x1_ball[1]];
  const x1_to_x2 = mobiusAdd(negX1, x2_ball, c);

  for (let k = 0; k <= 32; k++) {
    const t = k / 32.0;
    const scaled = mobiusScalarMul(t, x1_to_x2, c);
    const gamma_t = mobiusAdd(x1_ball, scaled, c);
    // map back to display coordinates u = sqrt(c) * x
    geodesicPoints.push([sqrtC * gamma_t[0], sqrtC * gamma_t[1]]);
  }

  // Lorentz lift of p1
  const u1_ball = x1_ball;
  const s1 = c * dot(u1_ball, u1_ball);
  const denom1 = Math.max(1e-12, 1.0 - s1);
  const lX0 = (1.0 + s1) / denom1;
  const lX1 = (2.0 * u1_ball[0]) / denom1;
  const lX2 = (2.0 * u1_ball[1]) / denom1;
  const lorentzP1: [number, number, number] = [lX0, lX1, lX2];
  const minkowskiCheck = Math.abs(-lX0 * lX0 + c * (lX1 * lX1 + lX2 * lX2) + 1.0);

  // 15-node depth-3 binary tree
  // Generate tree node tangent vectors / coordinates
  // Root at origin [0,0], children at radial distance r, angular spread
  const treeNodesHyp: Vec2[] = [];
  const treeNodesEuc: Vec2[] = [];
  const treeEdges: [number, number][] = [];

  // 15 nodes: indices 0..14
  // BFS order: root = 0, left = 1, right = 2, etc.
  // We can assign polar coordinates (r, theta) in tangent space, then map via exp_0^c(v)
  // exp_0^c(v) = tanh(0.5 * sqrt(c) * ||v||) * v / (sqrt(c) * ||v||)
  function expMapOrigin(v: Vec2, cVal: number): Vec2 {
    const nv = norm(v);
    if (nv < 1e-12) return [0, 0];
    const sC = Math.sqrt(cVal);
    const factor = Math.tanh(0.5 * sC * nv) / (sC * nv);
    return [factor * v[0], factor * v[1]];
  }

  // Full 360-degree radial Sarkar-style binary tree embedding:
  // Every parent-child edge steps by constant hyperbolic length in B_c^2 (using Mobius addition),
  // while the Euclidean reference uses identical angles with constant radial steps.
  const treePositionsEuc: Vec2[] = Array.from({ length: 15 }, () => [0, 0]);
  const treeBallHyp: Vec2[] = Array.from({ length: 15 }, () => [0, 0]);
  const rEdge = 1.45 * treeSpread;
  const stepBall = Math.tanh(0.5 * sqrtC * rEdge) / sqrtC;

  function placeBranch(parentIdx: number, depth: number, inAngle: number, spread: number): void {
    const leftIdx = 2 * parentIdx + 1;
    const rightIdx = 2 * parentIdx + 2;
    if (leftIdx >= 15) return;
    const angles = depth === 0 ? [Math.PI * 0.5, -Math.PI * 0.5] : [inAngle - spread, inAngle + spread];
    const children = [leftIdx, rightIdx];
    for (let k = 0; k < 2; k++) {
      const ch = children[k];
      if (ch >= 15) continue;
      const ang = angles[k];
      const dir: Vec2 = [Math.cos(ang), Math.sin(ang)];
      treePositionsEuc[ch] = [
        treePositionsEuc[parentIdx][0] + dir[0] * rEdge,
        treePositionsEuc[parentIdx][1] + dir[1] * rEdge
      ];
      treeBallHyp[ch] = mobiusAdd(treeBallHyp[parentIdx], [stepBall * dir[0], stepBall * dir[1]], c);
      placeBranch(ch, depth + 1, ang, spread * 0.52);
    }
  }
  placeBranch(0, 0, 0, 1.05);

  const maxEucR = Math.max(1e-6, ...treePositionsEuc.map((p) => norm(p)));
  for (let i = 0; i < 15; i++) {
    const xBall = treeBallHyp[i];
    treeNodesHyp.push([sqrtC * xBall[0], sqrtC * xBall[1]]);
    const eucScale = 0.85 / maxEucR;
    treeNodesEuc.push([treePositionsEuc[i][0] * eucScale, treePositionsEuc[i][1] * eucScale]);
  }

  // Edges for complete binary tree of depth 3 (15 nodes -> 14 edges)
  for (let parent = 0; parent < 7; parent++) {
    const leftChild = 2 * parent + 1;
    const rightChild = 2 * parent + 2;
    if (leftChild < 15) {
      treeEdges.push([parent, leftChild]);
      treeEdges.push([leftChild, parent]);
    }
    if (rightChild < 15) {
      treeEdges.push([parent, rightChild]);
      treeEdges.push([rightChild, parent]);
    }
  }

  // Compute all-pairs tree shortest path (BFS distances on tree)
  const treeDist: number[][] = Array.from({ length: 15 }, () => Array(15).fill(0));
  for (let i = 0; i < 15; i++) {
    const queue: number[] = [i];
    const dists = Array(15).fill(-1);
    dists[i] = 0;
    while (queue.length > 0) {
      const u = queue.shift()!;
      // find neighbors in treeEdges
      for (const [p, ch] of treeEdges) {
        if (p === u && dists[ch] === -1) {
          dists[ch] = dists[u] + 1;
          queue.push(ch);
        }
      }
    }
    treeDist[i] = dists;
  }

  // Compute distortion for Poincare and Euclidean embeddings
  // Optimal scaling factor s* = sum(d_emb * d_tree) / sum(d_emb^2)
  let numPairs = 0;
  let sumProdHyp = 0;
  let sumSqHyp = 0;
  let sumProdEuc = 0;
  let sumSqEuc = 0;

  const embHypDists: number[][] = Array.from({ length: 15 }, () => Array(15).fill(0));
  const embEucDists: number[][] = Array.from({ length: 15 }, () => Array(15).fill(0));

  for (let i = 0; i < 15; i++) {
    for (let j = i + 1; j < 15; j++) {
      const dTree = treeDist[i][j];
      if (dTree === 0) continue;

      const uHypI: Vec2 = [treeNodesHyp[i][0] / sqrtC, treeNodesHyp[i][1] / sqrtC];
      const uHypJ: Vec2 = [treeNodesHyp[j][0] / sqrtC, treeNodesHyp[j][1] / sqrtC];
      const dHyp = poincareDist(uHypI, uHypJ, c);
      embHypDists[i][j] = dHyp;

      const dEuc = Math.sqrt(
        Math.pow(treeNodesEuc[i][0] - treeNodesEuc[j][0], 2) +
        Math.pow(treeNodesEuc[i][1] - treeNodesEuc[j][1], 2)
      );
      embEucDists[i][j] = dEuc;

      sumProdHyp += dHyp * dTree;
      sumSqHyp += dHyp * dHyp;
      sumProdEuc += dEuc * dTree;
      sumSqEuc += dEuc * dEuc;
      numPairs++;
    }
  }

  const scaleHyp = sumSqHyp > 1e-12 ? sumProdHyp / sumSqHyp : 1;
  const scaleEuc = sumSqEuc > 1e-12 ? sumProdEuc / sumSqEuc : 1;

  let hypDistortionSum = 0;
  let eucDistortionSum = 0;

  for (let i = 0; i < 15; i++) {
    for (let j = i + 1; j < 15; j++) {
      const dTree = treeDist[i][j];
      if (dTree === 0) continue;

      const dHypNorm = embHypDists[i][j] * scaleHyp;
      hypDistortionSum += Math.abs(dHypNorm / dTree - 1.0);

      const dEucNorm = embEucDists[i][j] * scaleEuc;
      eucDistortionSum += Math.abs(dEucNorm / dTree - 1.0);
    }
  }

  const hypDistortion = numPairs > 0 ? hypDistortionSum / numPairs : 0;
  const eucDistortion = numPairs > 0 ? eucDistortionSum / numPairs : 0;

  return {
    c,
    p1,
    p2,
    geodesicPoints,
    hyperbolicDist,
    euclideanDist,
    lorentzP1,
    minkowskiCheck,
    treeNodesHyp,
    treeNodesEuc,
    treeEdges,
    hypDistortion,
    eucDistortion
  };
}

export interface LorentzHyperboloidViewParams {
  p1x: number;
  p1y: number;
  p2x: number;
  p2y: number;
}

export interface LorentzHyperboloidViewResult {
  lorentzP1: [number, number, number];
  lorentzP2: [number, number, number];
  minkowskiInvariantErr: number;
  lorentzDist: number;
  poincareDist: number;
  distParityErr: number;
  geodesic3d: [number, number, number][];
  sheetRings: [number, number, number][][];
}

/**
 * Inverse stereographic projection from the Poincare disk (||u|| < 1) onto
 * the upper sheet of the Lorentz hyperboloid H^2 (x0^2 - x1^2 - x2^2 = 1),
 * with exact geodesic interpolation and wireframe sheet rings.
 */
export function computeLorentzHyperboloidView(
  params: LorentzHyperboloidViewParams
): LorentzHyperboloidViewResult {
  function clampUnitDisk(ux: number, uy: number): [number, number] {
    const r = Math.hypot(ux, uy);
    const maxR = 0.995;
    if (r >= maxR) {
      return [(ux / r) * maxR, (uy / r) * maxR];
    }
    return [ux, uy];
  }

  function diskToHyperboloid(ux: number, uy: number): [number, number, number] {
    const normSq = ux * ux + uy * uy;
    const denom = 1.0 - normSq;
    return [
      (1.0 + normSq) / denom,
      (2.0 * ux) / denom,
      (2.0 * uy) / denom
    ];
  }

  const [u1x, u1y] = clampUnitDisk(params.p1x, params.p1y);
  const [u2x, u2y] = clampUnitDisk(params.p2x, params.p2y);

  const lorentzP1 = diskToHyperboloid(u1x, u1y);
  const lorentzP2 = diskToHyperboloid(u2x, u2y);

  const err1 = Math.abs(
    lorentzP1[0] * lorentzP1[0] -
      lorentzP1[1] * lorentzP1[1] -
      lorentzP1[2] * lorentzP1[2] -
      1.0
  );
  const err2 = Math.abs(
    lorentzP2[0] * lorentzP2[0] -
      lorentzP2[1] * lorentzP2[1] -
      lorentzP2[2] * lorentzP2[2] -
      1.0
  );
  const minkowskiInvariantErr = Math.max(err1, err2);

  // Minkowski bilinear form <-,->_L with signature (-, +, +):
  // -<p1, p2>_L = x0*y0 - x1*y1 - x2*y2 >= 1.
  // Use difference-based asinh near identity to avoid catastrophic cancellation in acosh(1 + eps).
  const negInner =
    lorentzP1[0] * lorentzP2[0] -
    lorentzP1[1] * lorentzP2[1] -
    lorentzP1[2] * lorentzP2[2];

  const dx0 = lorentzP1[0] - lorentzP2[0];
  const dx1 = lorentzP1[1] - lorentzP2[1];
  const dx2 = lorentzP1[2] - lorentzP2[2];
  const spacelikeDiffSq = Math.max(0.0, -dx0 * dx0 + dx1 * dx1 + dx2 * dx2);

  const lorentzDist =
    negInner < 1.5
      ? 2.0 * Math.asinh(0.5 * Math.sqrt(spacelikeDiffSq))
      : Math.acosh(negInner);

  const duSq = (u1x - u2x) ** 2 + (u1y - u2y) ** 2;
  const denomProd = (1.0 - (u1x * u1x + u1y * u1y)) * (1.0 - (u2x * u2x + u2y * u2y));
  const poincareDist = 2.0 * Math.asinh(Math.sqrt(Math.max(0.0, duSq / denomProd)));

  const distParityErr = Math.abs(lorentzDist - poincareDist);

  // 33-point geodesic on the hyperboloid sheet H^2
  const geodesic3d: [number, number, number][] = [];
  const numPts = 33;
  if (lorentzDist < 1e-10) {
    for (let k = 0; k < numPts; k++) {
      geodesic3d.push([...lorentzP1]);
    }
  } else {
    const sinhD = Math.sinh(lorentzDist);
    for (let k = 0; k < numPts; k++) {
      const t = k / (numPts - 1);
      const w1 = Math.sinh((1.0 - t) * lorentzDist) / sinhD;
      const w2 = Math.sinh(t * lorentzDist) / sinhD;
      geodesic3d.push([
        w1 * lorentzP1[0] + w2 * lorentzP2[0],
        w1 * lorentzP1[1] + w2 * lorentzP2[1],
        w1 * lorentzP1[2] + w2 * lorentzP2[2]
      ]);
    }
  }

  // Wireframe hyperboloid rings at constant hyperbolic radii eta
  const etaLevels = [0.45, 0.9, 1.35, 1.8, 2.2];
  const ringSegments = 32;
  const sheetRings: [number, number, number][][] = etaLevels.map((eta) => {
    const cEta = Math.cosh(eta);
    const sEta = Math.sinh(eta);
    const ring: [number, number, number][] = [];
    for (let k = 0; k <= ringSegments; k++) {
      const theta = (2.0 * Math.PI * k) / ringSegments;
      ring.push([cEta, sEta * Math.cos(theta), sEta * Math.sin(theta)]);
    }
    return ring;
  });

  return {
    lorentzP1,
    lorentzP2,
    minkowskiInvariantErr,
    lorentzDist,
    poincareDist,
    distParityErr,
    geodesic3d,
    sheetRings
  };
}
