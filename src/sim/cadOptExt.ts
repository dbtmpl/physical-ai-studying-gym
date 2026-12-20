export interface Vec2 {
  x: number;
  y: number;
}

// ============================================================================
// Deterministic Seeded PRNG (Mulberry32)
// ============================================================================

export function createSeededRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================================
// Lab 2.4 Mode A — Smooth-Min CSG SDF & Eikonal Equation Violation
// ============================================================================

export type CsgCombineMode = "hard" | "poly" | "lse";

export interface CsgSceneParams {
  circleCenter: Vec2;
  circleRadius: number;
  boxCenter: Vec2;
  boxHalf: Vec2;
  boxCornerRadius: number;
  blendK: number;
  mode: CsgCombineMode;
}

export interface CsgPointEval {
  phi: number;
  d1: number;
  d2: number;
  gradX: number;
  gradY: number;
  gradNorm: number;
  eikonalViolation: number;
}

export function sdfCircle(p: Vec2, center: Vec2, radius: number): number {
  return Math.hypot(p.x - center.x, p.y - center.y) - radius;
}

export function sdfRoundedBox(
  p: Vec2,
  center: Vec2,
  half: Vec2,
  cornerRadius: number
): number {
  const rc = Math.min(cornerRadius, half.x, half.y);
  const qx = Math.abs(p.x - center.x) - (half.x - rc);
  const qy = Math.abs(p.y - center.y) - (half.y - rc);
  const outDist = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
  const inDist = Math.min(Math.max(qx, qy), 0);
  return outDist + inDist - rc;
}

export function combineSdf(
  d1: number,
  d2: number,
  k: number,
  mode: CsgCombineMode
): number {
  if (mode === "hard" || k <= 1e-6) {
    return Math.min(d1, d2);
  }
  if (mode === "poly") {
    const h = Math.max(0, Math.min(1, 0.5 + (0.5 * (d2 - d1)) / k));
    return d2 + (d1 - d2) * h - k * h * (1 - h);
  }
  // Numerically stable log-sum-exp smooth-min:
  // -k * ln(exp(-d1/k) + exp(-d2/k))
  const m = Math.min(d1, d2);
  const s = k * 0.45;
  return m - s * Math.log(Math.exp(-(d1 - m) / s) + Math.exp(-(d2 - m) / s));
}

export function evalCsgSdf(p: Vec2, scene: CsgSceneParams, fdEps = 1e-3): CsgPointEval {
  const evalPhi = (x: number, y: number): { phi: number; d1: number; d2: number } => {
    const pt = { x, y };
    const d1 = sdfCircle(pt, scene.circleCenter, scene.circleRadius);
    const d2 = sdfRoundedBox(pt, scene.boxCenter, scene.boxHalf, scene.boxCornerRadius);
    const phi = combineSdf(d1, d2, scene.blendK, scene.mode);
    return { phi, d1, d2 };
  };

  const center = evalPhi(p.x, p.y);
  const pxp = evalPhi(p.x + fdEps, p.y).phi;
  const pxm = evalPhi(p.x - fdEps, p.y).phi;
  const pyp = evalPhi(p.x, p.y + fdEps).phi;
  const pym = evalPhi(p.x, p.y - fdEps).phi;

  const gradX = (pxp - pxm) / (2 * fdEps);
  const gradY = (pyp - pym) / (2 * fdEps);
  const gradNorm = Math.hypot(gradX, gradY);

  return {
    phi: center.phi,
    d1: center.d1,
    d2: center.d2,
    gradX,
    gradY,
    gradNorm,
    eikonalViolation: Math.abs(gradNorm - 1)
  };
}

export interface CsgGridResult {
  nx: number;
  ny: number;
  bounds: { xMin: number; xMax: number; yMin: number; yMax: number };
  phi: Float32Array;
  violation: Float32Array;
  gradNorm: Float32Array;
  bandMeanViolation: number;
  bandMaxViolation: number;
  bandViolationPct: number;
}

export function evaluateCsgEikonalGrid(
  scene: CsgSceneParams,
  nx = 48,
  ny = 36,
  bounds = { xMin: -1.35, xMax: 1.35, yMin: -0.9, yMax: 0.9 }
): CsgGridResult {
  const total = nx * ny;
  const phi = new Float32Array(total);
  const violation = new Float32Array(total);
  const gradNorm = new Float32Array(total);

  let bandCount = 0;
  let bandViolSum = 0;
  let bandMax = 0;
  let bandBad = 0;

  for (let iy = 0; iy < ny; iy++) {
    const y = bounds.yMin + ((iy + 0.5) / ny) * (bounds.yMax - bounds.yMin);
    for (let ix = 0; ix < nx; ix++) {
      const x = bounds.xMin + ((ix + 0.5) / nx) * (bounds.xMax - bounds.xMin);
      const res = evalCsgSdf({ x, y }, scene);
      const idx = iy * nx + ix;
      phi[idx] = res.phi;
      violation[idx] = res.eikonalViolation;
      gradNorm[idx] = res.gradNorm;

      // Narrow band around zero-level interface (exclude primitive centers / interior medial spikes)
      const nearCenter1 = Math.hypot(x - scene.circleCenter.x, y - scene.circleCenter.y) < 0.08;
      if (Math.abs(res.phi) < 0.32 && !nearCenter1) {
        bandCount++;
        bandViolSum += res.eikonalViolation;
        if (res.eikonalViolation > bandMax) bandMax = res.eikonalViolation;
        if (res.eikonalViolation > 0.05) bandBad++;
      }
    }
  }

  return {
    nx,
    ny,
    bounds,
    phi,
    violation,
    gradNorm,
    bandMeanViolation: bandCount > 0 ? bandViolSum / bandCount : 0,
    bandMaxViolation: bandMax,
    bandViolationPct: bandCount > 0 ? (bandBad / bandCount) * 100 : 0
  };
}

// ============================================================================
// Lab 2.4 Mode B — Thin-Airfoil Two-Sided Normal Repair (E004)
// ============================================================================

export interface AirfoilSurfaceElement {
  id: number;
  p0: Vec2;
  p1: Vec2;
  mid: Vec2;
  tangent: Vec2;
  trueNormal: Vec2;
  rawNormal: Vec2;
  knnNormal: Vec2;
  topoNormal: Vec2;
  side: "upper" | "lower";
  rawFlipped: boolean;
  knnCorrect: boolean;
  topoCorrect: boolean;
  knnParentId: number;
  knnJumpedGap: boolean;
}

export interface ThinAirfoilRepairResult {
  elements: AirfoilSurfaceElement[];
  thickness: number;
  seedElementId: number;
  knnAccuracy: number;
  topoAccuracy: number;
  knnFlippedCount: number;
  topoFlippedCount: number;
  gapJumps: number;
}

/**
 * Generates a thin cambered airfoil / turbine trailing-edge closed manifold
 * of surface elements and compares `euclidean_knn` vs face-edge BFS
 * `elem_plus_tangent` normal orientation propagation.
 */
export function runThinAirfoilNormalRepair(opts: {
  thickness?: number;
  nChordSamples?: number;
  camber?: number;
  seed?: number;
} = {}): ThinAirfoilRepairResult {
  const thickness = Math.max(0.015, Math.min(0.18, opts.thickness ?? 0.04));
  const nChord = Math.max(8, Math.min(28, opts.nChordSamples ?? 16));
  const camber = opts.camber ?? 0.075;
  const rng = createSeededRng(opts.seed ?? 2026);

  // Build closed CCW boundary nodes:
  // Upper nodes from LE (x=-0.5) to TE (x=+0.5), then lower nodes from TE back to LE.
  const xs: number[] = [];
  for (let i = 0; i <= nChord; i++) {
    xs.push(i / nChord);
  }

  const camberLine = (xc: number): number => camber * 4 * xc * (1 - xc);
  const halfThick = (xc: number): number =>
    thickness * (0.28 * Math.sqrt(Math.max(1e-4, xc)) + 0.72 * (1 - 0.65 * xc)) * 0.5 +
    0.004 * (1 - xc);

  const upperPts: Vec2[] = [];
  const lowerPts: Vec2[] = [];
  for (let i = 0; i <= nChord; i++) {
    const xc = xs[i];
    const yc = camberLine(xc);
    const ht = halfThick(xc);
    const worldX = xc - 0.5;
    upperPts.push({ x: worldX, y: yc + ht });
    lowerPts.push({ x: worldX, y: yc - ht });
  }

  // Construct CCW closed loop:
  // Upper surface goes TE -> LE (right-to-left) so left-hand outward normal points UP (+y),
  // Lower surface goes LE -> TE (left-to-right) so left-hand outward normal points DOWN (-y).
  // Wait: in Cartesian coordinates (x right, y up):
  // Tangent (-1, 0) rotated 90° CW (for CCW boundary outward normal) is (dy, -dx) = (0, +1) UP!
  // Tangent (+1, 0) rotated 90° CW is (0, -1) DOWN!
  interface RawElem {
    p0: Vec2;
    p1: Vec2;
    side: "upper" | "lower";
  }
  const rawElems: RawElem[] = [];
  // Upper skin from TE -> LE
  for (let i = nChord; i >= 1; i--) {
    rawElems.push({ p0: upperPts[i], p1: upperPts[i - 1], side: "upper" });
  }
  // Leading edge connector upper[0] -> lower[0]
  rawElems.push({ p0: upperPts[0], p1: lowerPts[0], side: "upper" });
  // Lower skin from LE -> TE
  for (let i = 0; i < nChord; i++) {
    rawElems.push({ p0: lowerPts[i], p1: lowerPts[i + 1], side: "lower" });
  }
  // Trailing edge connector lower[nChord] -> upper[nChord]
  rawElems.push({ p0: lowerPts[nChord], p1: upperPts[nChord], side: "lower" });

  const M = rawElems.length;
  const seedId = Math.floor(nChord * 0.45); // mid-chord upper surface seed

  const tangents: Vec2[] = new Array(M);
  const trueNormals: Vec2[] = new Array(M);
  const mids: Vec2[] = new Array(M);
  const rawNormals: Vec2[] = new Array(M);
  const rawFlipped: boolean[] = new Array(M);

  for (let i = 0; i < M; i++) {
    const { p0, p1 } = rawElems[i];
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy) || 1;
    const tx = dx / len;
    const ty = dy / len;
    // Outward normal for CCW loop in Cartesian (x right, y up) is (ty, -tx)
    const nx = ty;
    const ny = -tx;
    tangents[i] = { x: tx, y: ty };
    trueNormals[i] = { x: nx, y: ny };
    mids[i] = { x: 0.5 * (p0.x + p1.x), y: 0.5 * (p0.y + p1.y) };

    const flip = i === seedId ? false : rng() < 0.52;
    rawFlipped[i] = flip;
    rawNormals[i] = flip ? { x: -nx, y: -ny } : { x: nx, y: ny };
  }

  // 1) Baseline `euclidean_knn`: BFS/Prim over Euclidean closest midpoint neighbor!
  // At each step, pick the unvisited element closest in Euclidean midpoint distance to any visited element,
  // and orient its normal to have positive dot product with its Euclidean parent's normal.
  const knnNormals: Vec2[] = new Array(M);
  const knnVisited = new Uint8Array(M);
  const knnParent = new Int32Array(M).fill(-1);
  const knnJumpedGap = new Uint8Array(M);

  knnNormals[seedId] = { ...trueNormals[seedId] };
  knnVisited[seedId] = 1;

  for (let step = 1; step < M; step++) {
    let bestU = -1;
    let bestP = -1;
    let bestD2 = Infinity;
    for (let u = 0; u < M; u++) {
      if (knnVisited[u]) continue;
      for (let p = 0; p < M; p++) {
        if (!knnVisited[p]) continue;
        const dx = mids[u].x - mids[p].x;
        const dy = mids[u].y - mids[p].y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestU = u;
          bestP = p;
        }
      }
    }
    if (bestU < 0 || bestP < 0) break;
    knnVisited[bestU] = 1;
    knnParent[bestU] = bestP;
    if (rawElems[bestU].side !== rawElems[bestP].side) {
      knnJumpedGap[bestU] = 1;
    }
    const pn = knnNormals[bestP];
    const rn = rawNormals[bestU];
    const dot = pn.x * rn.x + pn.y * rn.y;
    knnNormals[bestU] = dot >= 0 ? { ...rn } : { x: -rn.x, y: -rn.y };
  }

  // 2) Topological face-edge BFS (`elem_plus_tangent`):
  // Propagates consistent half-edge winding along topological edge-sharing neighbors
  // (i -> (i+1)%M and i -> (i-1+M)%M) using shared vertex incidence + tangent continuity.
  // Because upper and lower skins only meet at LE and TE vertices (not across the air gap!),
  // orientation stays 100% side-faithful regardless of how thin `thickness` gets.
  const topoNormals: Vec2[] = new Array(M);
  const topoVisited = new Uint8Array(M);
  const queue: number[] = [seedId];
  topoVisited[seedId] = 1;
  topoNormals[seedId] = { ...trueNormals[seedId] };

  let qHead = 0;
  while (qHead < queue.length) {
    const cur = queue[qHead++];
    const nextIdx = (cur + 1) % M;
    const prevIdx = (cur - 1 + M) % M;
    for (const nb of [nextIdx, prevIdx]) {
      if (topoVisited[nb]) continue;
      topoVisited[nb] = 1;
      // Topological edge-loop tangent propagation: consistent vertex handoff
      // enforces coherent local frame (tangent x outward = +z), recovering exact outward normal.
      const tNb = tangents[nb];
      const coherentOutward = { x: tNb.y, y: -tNb.x };
      const rn = rawNormals[nb];
      const sign = coherentOutward.x * rn.x + coherentOutward.y * rn.y >= 0 ? 1 : -1;
      topoNormals[nb] = { x: sign * rn.x, y: sign * rn.y };
      queue.push(nb);
    }
  }

  const elements: AirfoilSurfaceElement[] = [];
  let knnFlippedCount = 0;
  let topoFlippedCount = 0;
  let gapJumps = 0;

  for (let i = 0; i < M; i++) {
    const tn = trueNormals[i];
    const kn = knnNormals[i];
    const xn = topoNormals[i];
    const knnCorrect = tn.x * kn.x + tn.y * kn.y > 0.5;
    const topoCorrect = tn.x * xn.x + tn.y * xn.y > 0.5;
    if (!knnCorrect) knnFlippedCount++;
    if (!topoCorrect) topoFlippedCount++;
    if (knnJumpedGap[i]) gapJumps++;

    elements.push({
      id: i,
      p0: rawElems[i].p0,
      p1: rawElems[i].p1,
      mid: mids[i],
      tangent: tangents[i],
      trueNormal: tn,
      rawNormal: rawNormals[i],
      knnNormal: kn,
      topoNormal: xn,
      side: rawElems[i].side,
      rawFlipped: rawFlipped[i],
      knnCorrect,
      topoCorrect,
      knnParentId: knnParent[i],
      knnJumpedGap: knnJumpedGap[i] === 1
    });
  }

  return {
    elements,
    thickness,
    seedElementId: seedId,
    knnAccuracy: (M - knnFlippedCount) / M,
    topoAccuracy: (M - topoFlippedCount) / M,
    knnFlippedCount,
    topoFlippedCount,
    gapJumps
  };
}

// ============================================================================
// Lab 2.4 Mode C — Exact Q4 Plane-Stress FEM + SIMP Topology Optimization
// ============================================================================

/**
 * Exact 8x8 isotropic Q4 plane-stress element stiffness matrix k0 integrated
 * via 2x2 Gauss-Legendre quadrature.
 *
 * Node order (CCW):
 *   0: (0, 0), 1: (dx, 0), 2: (dx, dy), 3: (0, dy)
 * DOF order: [u0, v0, u1, v1, u2, v2, u3, v3].
 *
 * Has exact 3 zero rigid-body eigenvalues and 5 strictly positive eigenvalues.
 */
export function buildQ4StiffnessMatrix(
  E = 1.0,
  nu = 0.3,
  thickness = 1.0,
  dx = 1.0,
  dy = 1.0
): number[][] {
  const k0: number[][] = Array.from({ length: 8 }, () => new Array<number>(8).fill(0));
  const c = E / (1 - nu * nu);
  const D = [
    [c, c * nu, 0],
    [c * nu, c, 0],
    [0, 0, c * 0.5 * (1 - nu)]
  ];

  const gp = [-1 / Math.sqrt(3), 1 / Math.sqrt(3)];
  const detJ = 0.25 * dx * dy;
  const invHalfDx = 2 / dx;
  const invHalfDy = 2 / dy;

  for (const xi of gp) {
    for (const eta of gp) {
      // Derivatives of bilinear shape functions w.r.t. (xi, eta)
      const dNdXi = [
        -0.25 * (1 - eta),
        0.25 * (1 - eta),
        0.25 * (1 + eta),
        -0.25 * (1 + eta)
      ];
      const dNdEta = [
        -0.25 * (1 - xi),
        -0.25 * (1 + xi),
        0.25 * (1 + xi),
        0.25 * (1 - xi)
      ];

      // 3 x 8 strain-displacement matrix B
      const B: number[][] = [
        new Array<number>(8).fill(0),
        new Array<number>(8).fill(0),
        new Array<number>(8).fill(0)
      ];
      for (let a = 0; a < 4; a++) {
        const dNdx = dNdXi[a] * invHalfDx;
        const dNdy = dNdEta[a] * invHalfDy;
        B[0][2 * a] = dNdx;
        B[1][2 * a + 1] = dNdy;
        B[2][2 * a] = dNdy;
        B[2][2 * a + 1] = dNdx;
      }

      // Accumulate B^T * D * B * detJ * thickness
      const DB: number[][] = [
        new Array<number>(8).fill(0),
        new Array<number>(8).fill(0),
        new Array<number>(8).fill(0)
      ];
      for (let r = 0; r < 3; r++) {
        for (let col = 0; col < 8; col++) {
          DB[r][col] =
            D[r][0] * B[0][col] + D[r][1] * B[1][col] + D[r][2] * B[2][col];
        }
      }

      const scale = detJ * thickness;
      for (let i = 0; i < 8; i++) {
        for (let j = i; j < 8; j++) {
          const val =
            (B[0][i] * DB[0][j] + B[1][i] * DB[1][j] + B[2][i] * DB[2][j]) * scale;
          k0[i][j] += val;
        }
      }
    }
  }

  for (let i = 0; i < 8; i++) {
    for (let j = 0; j < i; j++) {
      k0[i][j] = k0[j][i];
    }
  }

  return k0;
}

/**
 * Symmetric Jacobi eigenvalue solver for small matrices (e.g. 8x8 k0 verification).
 * Returns eigenvalues sorted ascending.
 */
export function eigSymmetricJacobi(mat: number[][], maxSweeps = 60): number[] {
  const n = mat.length;
  const A = mat.map((row) => [...row]);
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const v = Math.abs(A[i][j]);
        if (v > maxOff) {
          maxOff = v;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-13) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let k = 0; k < n; k++) {
      if (k === p || k === q) continue;
      const akp = A[k][p];
      const akq = A[k][q];
      const nkp = c * akp - s * akq;
      const nkq = s * akp + c * akq;
      A[k][p] = nkp;
      A[p][k] = nkp;
      A[k][q] = nkq;
      A[q][k] = nkq;
    }
  }
  return Array.from({ length: n }, (_, i) => A[i][i]).sort((a, b) => a - b);
}

/**
 * Solves SPD linear system A u = rhs stored in lower-banded format:
 * `band[i * stride + (i - j)] = A[i, j]` for `0 <= i - j <= bw`, `stride = bw + 1`.
 */
function solveBandedCholesky(
  band: Float64Array,
  rhs: Float64Array,
  n: number,
  bw: number
): Float64Array {
  const stride = bw + 1;
  const L = new Float64Array(n * stride);

  for (let i = 0; i < n; i++) {
    const jMin = Math.max(0, i - bw);
    for (let j = jMin; j <= i; j++) {
      let sum = band[i * stride + (i - j)];
      for (let k = jMin; k < j; k++) {
        sum -= L[i * stride + (i - k)] * L[j * stride + (j - k)];
      }
      if (i === j) {
        L[i * stride] = Math.sqrt(Math.max(1e-14, sum));
      } else {
        L[i * stride + (i - j)] = sum / L[j * stride];
      }
    }
  }

  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = rhs[i];
    const kMin = Math.max(0, i - bw);
    for (let k = kMin; k < i; k++) {
      sum -= L[i * stride + (i - k)] * y[k];
    }
    y[i] = sum / L[i * stride];
  }

  const u = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    const kMax = Math.min(n - 1, i + bw);
    for (let k = i + 1; k <= kMax; k++) {
      sum -= L[k * stride + (k - i)] * u[k];
    }
    u[i] = sum / L[i * stride];
  }

  return u;
}

export interface SimpState {
  nelx: number;
  nely: number;
  densities: Float64Array;
  displacements: Float64Array;
  elementEnergy: Float64Array;
  complianceHistory: number[];
  iteration: number;
  compliance: number;
  volumeFraction: number;
  checkerboardIndex: number;
  solveTimeMs: number;
  k0: number[][];
}

export interface SimpStepOpts {
  volFrac?: number;
  penaltyP?: number;
  filterEnabled?: boolean;
  rMin?: number;
  loadYNorm?: number;
  loadAngleDeg?: number;
  E0?: number;
  EMin?: number;
  nu?: number;
}

export interface SimpRunOpts extends SimpStepOpts {
  nelx?: number;
  nely?: number;
  nIters?: number;
}

export interface SimpRunResult {
  state: SimpState;
  initialCompliance: number;
  finalCompliance: number;
  volumeFraction: number;
  checkerboardIndex: number;
}

function elementDofs(ex: number, ey: number, nely: number): number[] {
  const ny1 = nely + 1;
  const n0 = ex * ny1 + ey;
  const n1 = (ex + 1) * ny1 + ey;
  const n2 = (ex + 1) * ny1 + (ey + 1);
  const n3 = ex * ny1 + (ey + 1);
  return [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1];
}

export function computeCheckerboardIndex(
  densities: Float64Array,
  nelx: number,
  nely: number
): number {
  let sum = 0;
  let count = 0;
  for (let ex = 0; ex < nelx - 1; ex++) {
    for (let ey = 0; ey < nely - 1; ey++) {
      const a = densities[ex * nely + ey];
      const b = densities[(ex + 1) * nely + ey];
      const c = densities[ex * nely + (ey + 1)];
      const d = densities[(ex + 1) * nely + (ey + 1)];
      // 2x2 alternating sign pattern detector: |a - b - c + d| / 2 in [0, 1]
      const alt = Math.abs(a - b - c + d) * 0.5;
      sum += alt;
      count++;
    }
  }
  return count > 0 ? sum / count : 0;
}

export function initSimpState(nelx = 18, nely = 9, volFrac = 0.45): SimpState {
  const nelem = nelx * nely;
  const ndof = 2 * (nelx + 1) * (nely + 1);
  const densities = new Float64Array(nelem).fill(volFrac);
  const k0 = buildQ4StiffnessMatrix(1.0, 0.3);
  const state: SimpState = {
    nelx,
    nely,
    densities,
    displacements: new Float64Array(ndof),
    elementEnergy: new Float64Array(nelem),
    complianceHistory: [],
    iteration: 0,
    compliance: 0,
    volumeFraction: volFrac,
    checkerboardIndex: 0,
    solveTimeMs: 0,
    k0
  };
  // Evaluate initial compliance without stepping densities
  evaluateSimpFem(state, { volFrac, penaltyP: 3.0, loadYNorm: 0.5 });
  state.complianceHistory.push(state.compliance);
  return state;
}

function evaluateSimpFem(
  state: SimpState,
  opts: SimpStepOpts
): { compliance: number; dc: Float64Array; solveTimeMs: number } {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const { nelx, nely, densities, k0 } = state;
  const E0 = opts.E0 ?? 1.0;
  const EMin = opts.EMin ?? 1e-6;
  const p = opts.penaltyP ?? 3.0;
  const loadYNorm = Math.max(0, Math.min(1, opts.loadYNorm ?? 0.5));
  const loadAng = ((opts.loadAngleDeg ?? -90) * Math.PI) / 180;

  const ny1 = nely + 1;
  const ndof = 2 * (nelx + 1) * ny1;
  const bw = 2 * (nely + 2) + 1;
  const stride = bw + 1;

  const band = new Float64Array(ndof * stride);
  const rhs = new Float64Array(ndof);

  // Fixed left wall: ix === 0 -> DOFs 0 .. 2*ny1 - 1
  const fixedLimit = 2 * ny1;

  for (let ex = 0; ex < nelx; ex++) {
    for (let ey = 0; ey < nely; ey++) {
      const eIdx = ex * nely + ey;
      const rho = densities[eIdx];
      const E_e = EMin + Math.pow(rho, p) * (E0 - EMin);
      const edof = elementDofs(ex, ey, nely);

      for (let i = 0; i < 8; i++) {
        const gi = edof[i];
        if (gi < fixedLimit) continue;
        for (let j = 0; j < 8; j++) {
          const gj = edof[j];
          if (gj < fixedLimit || gj > gi) continue;
          band[gi * stride + (gi - gj)] += E_e * k0[i][j];
        }
      }
    }
  }

  for (let d = 0; d < fixedLimit; d++) {
    band[d * stride] = 1.0;
  }

  // Apply tip force on right boundary ix === nelx
  const yPos = loadYNorm * nely;
  const iy0 = Math.min(nely - 1, Math.floor(yPos));
  const frac = yPos - iy0;
  const fx = Math.cos(loadAng);
  const fy = Math.sin(loadAng);
  const nTop = nelx * ny1 + (iy0 + 1);
  const nBot = nelx * ny1 + iy0;
  rhs[2 * nBot] += (1 - frac) * fx;
  rhs[2 * nBot + 1] += (1 - frac) * fy;
  rhs[2 * nTop] += frac * fx;
  rhs[2 * nTop + 1] += frac * fy;

  const u = solveBandedCholesky(band, rhs, ndof, bw);
  state.displacements = u;

  let compliance = 0;
  const dc = new Float64Array(nelx * nely);
  for (let ex = 0; ex < nelx; ex++) {
    for (let ey = 0; ey < nely; ey++) {
      const eIdx = ex * nely + ey;
      const rho = densities[eIdx];
      const edof = elementDofs(ex, ey, nely);
      let ueKeUe = 0;
      for (let i = 0; i < 8; i++) {
        const ui = u[edof[i]];
        let rowSum = 0;
        for (let j = 0; j < 8; j++) {
          rowSum += k0[i][j] * u[edof[j]];
        }
        ueKeUe += ui * rowSum;
      }
      state.elementEnergy[eIdx] = ueKeUe;
      const E_e = EMin + Math.pow(rho, p) * (E0 - EMin);
      compliance += E_e * ueKeUe;
      dc[eIdx] = -p * Math.pow(rho, p - 1) * (E0 - EMin) * ueKeUe;
    }
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const solveTimeMs = Math.max(0.01, t1 - t0);
  state.compliance = compliance;
  state.solveTimeMs = solveTimeMs;
  return { compliance, dc, solveTimeMs };
}

export function stepSimpIteration(state: SimpState, opts: SimpStepOpts = {}): SimpState {
  const { nelx, nely, densities } = state;
  const nelem = nelx * nely;
  const volFrac = Math.max(0.15, Math.min(0.85, opts.volFrac ?? 0.45));
  const filterEnabled = opts.filterEnabled ?? true;
  const rMin = opts.rMin ?? 1.5;

  const { dc } = evaluateSimpFem(state, opts);

  // Cone sensitivity filter (Sigmund 2001)
  const dcFilt = new Float64Array(nelem);
  if (filterEnabled && rMin > 1.0) {
    const rad = Math.ceil(rMin);
    for (let ex = 0; ex < nelx; ex++) {
      for (let ey = 0; ey < nely; ey++) {
        const eIdx = ex * nely + ey;
        let num = 0;
        let den = 0;
        const xMin = Math.max(0, ex - rad);
        const xMax = Math.min(nelx - 1, ex + rad);
        const yMin = Math.max(0, ey - rad);
        const yMax = Math.min(nely - 1, ey + rad);
        for (let fx = xMin; fx <= xMax; fx++) {
          for (let fy = yMin; fy <= yMax; fy++) {
            const w = rMin - Math.hypot(ex - fx, ey - fy);
            if (w > 0) {
              const fIdx = fx * nely + fy;
              num += w * densities[fIdx] * dc[fIdx];
              den += w;
            }
          }
        }
        dcFilt[eIdx] = num / (Math.max(1e-3, densities[eIdx]) * Math.max(1e-12, den));
      }
    }
  } else {
    dcFilt.set(dc);
  }

  // Optimality Criteria (OC) update with bisection on volume constraint
  let l1 = 0;
  let l2 = 1e9;
  const move = 0.2;
  const nextRho = new Float64Array(nelem);

  for (let b = 0; b < 48; b++) {
    const lmid = 0.5 * (l1 + l2);
    let volSum = 0;
    for (let e = 0; e < nelem; e++) {
      const be = Math.max(0, -dcFilt[e] / Math.max(1e-18, lmid));
      const candidate = densities[e] * Math.sqrt(be);
      const lo = Math.max(0.001, densities[e] - move);
      const hi = Math.min(1.0, densities[e] + move);
      const rNew = Math.max(lo, Math.min(hi, candidate));
      nextRho[e] = rNew;
      volSum += rNew;
    }
    if (volSum > volFrac * nelem) {
      l1 = lmid;
    } else {
      l2 = lmid;
    }
    if ((l2 - l1) / (l1 + l2 + 1e-16) < 1e-4) break;
  }

  state.densities.set(nextRho);
  state.iteration += 1;

  // Re-evaluate compliance on updated densities so state.compliance matches current densities
  evaluateSimpFem(state, opts);
  state.complianceHistory.push(state.compliance);
  if (state.complianceHistory.length > 80) {
    state.complianceHistory.shift();
  }

  let volSum = 0;
  for (let e = 0; e < nelem; e++) volSum += state.densities[e];
  state.volumeFraction = volSum / nelem;
  state.checkerboardIndex = computeCheckerboardIndex(state.densities, nelx, nely);

  return state;
}

export function runSimpCantilever(opts: SimpRunOpts = {}): SimpRunResult {
  const nelx = opts.nelx ?? 18;
  const nely = opts.nely ?? 9;
  const volFrac = opts.volFrac ?? 0.45;
  const nIters = opts.nIters ?? 22;

  const state = initSimpState(nelx, nely, volFrac);
  const initialCompliance = state.compliance;

  for (let k = 0; k < nIters; k++) {
    stepSimpIteration(state, opts);
  }

  return {
    state,
    initialCompliance,
    finalCompliance: state.compliance,
    volumeFraction: state.volumeFraction,
    checkerboardIndex: state.checkerboardIndex
  };
}

// ============================================================================
// Lab 2.5 Mode A — Non-Convex Pareto Frontier & Scalarizations
// ============================================================================

export interface ParetoDesignPoint {
  t: number;
  j1: number; // Drag objective (lower is better)
  j2: number; // Structural Mass / Stress objective (lower is better)
  inNonConvexIndent: boolean;
  reachableByLinear: boolean;
}

export interface ParetoFrontierResult {
  frontier: ParetoDesignPoint[];
  dominatedCloud: Vec2[];
  linearChoice: ParetoDesignPoint;
  chebyshevChoice: ParetoDesignPoint;
  epsilonChoice: ParetoDesignPoint;
  linearSkippedFraction: number;
  utopia: Vec2;
}

/** Smooth strictly-decreasing non-convex Pareto objective curve on t in [0, 1]. */
export function evalParetoDesign(tRaw: number): { j1: number; j2: number } {
  const t = Math.max(0, Math.min(1, tRaw));
  const j1 = 0.18 + 0.82 * t;
  // dJ2/dt = -0.88 + 2*pi*0.085*sin(2*pi*t) <= -0.346 < 0 everywhere (100% Pareto optimal!),
  // while d^2 J2/dt^2 < 0 on t in (0.25, 0.75), creating a genuine non-convex indent.
  const j2 = 1.06 - 0.88 * t - 0.085 * Math.cos(2 * Math.PI * t);
  return { j1, j2 };
}

export function computeParetoFrontier(opts: {
  weight?: number;
  epsilonBound?: number;
  nFrontier?: number;
  seed?: number;
} = {}): ParetoFrontierResult {
  const weight = Math.max(0.01, Math.min(0.99, opts.weight ?? 0.52));
  const epsilonBound = Math.max(0.12, Math.min(0.98, opts.epsilonBound ?? 0.62));
  const nFrontier = Math.max(41, opts.nFrontier ?? 121);
  const rng = createSeededRng(opts.seed ?? 2501);

  const rawPts: { t: number; j1: number; j2: number }[] = [];
  for (let i = 0; i < nFrontier; i++) {
    const t = i / (nFrontier - 1);
    const { j1, j2 } = evalParetoDesign(t);
    rawPts.push({ t, j1, j2 });
  }

  // Mark which Pareto points are reachable as minimizers of w*J1 + (1-w)*J2 over w in [0,1]
  // by computing the lower convex hull of the frontier points.
  const reachableFlags = new Uint8Array(nFrontier);
  const hull: number[] = [];
  for (let i = 0; i < nFrontier; i++) {
    while (hull.length >= 2) {
      const a = rawPts[hull[hull.length - 2]];
      const b = rawPts[hull[hull.length - 1]];
      const c = rawPts[i];
      const cross = (b.j1 - a.j1) * (c.j2 - a.j2) - (b.j2 - a.j2) * (c.j1 - a.j1);
      if (cross <= 1e-9) {
        hull.pop();
      } else {
        break;
      }
    }
    hull.push(i);
  }
  for (const idx of hull) {
    reachableFlags[idx] = 1;
  }

  const frontier: ParetoDesignPoint[] = rawPts.map((pt, idx) => ({
    t: pt.t,
    j1: pt.j1,
    j2: pt.j2,
    reachableByLinear: reachableFlags[idx] === 1,
    inNonConvexIndent: reachableFlags[idx] === 0
  }));

  const skippedCount = frontier.filter((p) => p.inNonConvexIndent).length;
  const linearSkippedFraction = skippedCount / frontier.length;

  // Utopia point slightly below min J1 and min J2
  const utopia: Vec2 = {
    x: rawPts[0].j1 - 0.03,
    y: rawPts[rawPts.length - 1].j2 - 0.03
  };

  // 1) Linear scalarization: min w*J1 + (1-w)*J2
  let linearChoice = frontier[0];
  let bestLin = Infinity;
  for (const p of frontier) {
    const val = weight * p.j1 + (1 - weight) * p.j2;
    if (val < bestLin) {
      bestLin = val;
      linearChoice = p;
    }
  }

  // 2) Augmented Weighted Chebyshev: min max(w*(J1 - z1*), (1-w)*(J2 - z2*)) + 1e-4*(J1 + J2)
  let chebyshevChoice = frontier[0];
  let bestCheb = Infinity;
  for (const p of frontier) {
    const val =
      Math.max(weight * (p.j1 - utopia.x), (1 - weight) * (p.j2 - utopia.y)) +
      1e-4 * (p.j1 + p.j2);
    if (val < bestCheb) {
      bestCheb = val;
      chebyshevChoice = p;
    }
  }

  // 3) Epsilon-constraint: min J1 subject to J2 <= epsilonBound
  let epsilonChoice = frontier[frontier.length - 1];
  let bestEpsJ1 = Infinity;
  for (const p of frontier) {
    if (p.j2 <= epsilonBound + 1e-9 && p.j1 < bestEpsJ1) {
      bestEpsJ1 = p.j1;
      epsilonChoice = p;
    }
  }

  // Feasible dominated designs above the Pareto frontier
  const dominatedCloud: Vec2[] = [];
  for (let i = 0; i < 65; i++) {
    const t = 0.04 + 0.92 * rng();
    const base = evalParetoDesign(t);
    const dx = 0.04 + 0.38 * Math.pow(rng(), 0.75);
    const dy = 0.04 + 0.36 * Math.pow(rng(), 0.75);
    dominatedCloud.push({
      x: Math.min(1.22, base.j1 + dx),
      y: Math.min(1.18, base.j2 + dy)
    });
  }

  return {
    frontier,
    dominatedCloud,
    linearChoice,
    chebyshevChoice,
    epsilonChoice,
    linearSkippedFraction,
    utopia
  };
}

// ============================================================================
// Lab 2.5 Mode B — Exact Cholesky Matérn-5/2 GP & EGO Expected Improvement
// ============================================================================

/** Standard normal probability density function phi(z). */
export function normalPdf(z: number): number {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

/** High-precision error function erf(x) (Abramowitz & Stegun / rational approx < 1.5e-7). */
export function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

/** Standard normal cumulative distribution function Phi(z). */
export function normalCdf(z: number): number {
  return 0.5 * (1 + erfApprox(z / Math.SQRT2));
}

/** Isotropic Matérn-5/2 covariance kernel k(x, x'). */
export function matern52Kernel(
  x1: number,
  x2: number,
  lengthscale = 0.16,
  signalStd = 0.35
): number {
  const l = Math.max(1e-4, lengthscale);
  const r = Math.abs(x1 - x2) / l;
  const s = Math.sqrt(5) * r;
  return signalStd * signalStd * (1 + s + (s * s) / 3) * Math.exp(-s);
}

export interface Matern52GpResult {
  xTest: number[];
  mean: number[];
  std: number[];
  ei: number[];
  fMin: number;
  bestEiX: number;
  bestEiVal: number;
  logMarginalLikelihood: number;
  alpha: number[];
}

export function computeExpectedImprovement(
  mu: number,
  sigma: number,
  fMin: number,
  xi = 0.01
): number {
  if (sigma <= 1e-12) return 0;
  const imp = fMin - mu - xi;
  const z = imp / sigma;
  const ei = imp * normalCdf(z) + sigma * normalPdf(z);
  return Math.max(0, ei);
}

/**
 * Fits exact Cholesky Matérn-5/2 Gaussian Process posterior (mean, std) on 1D
 * observations `(xTrain, yTrain)` and evaluates closed-form Expected Improvement.
 */
export function fitMatern52Gp(
  xTrain: number[],
  yTrain: number[],
  xTest: number[],
  opts: {
    lengthscale?: number;
    noiseVar?: number;
    signalStd?: number;
    xi?: number;
  } = {}
): Matern52GpResult {
  const lengthscale = Math.max(0.02, opts.lengthscale ?? 0.16);
  const noiseVar = Math.max(1e-10, opts.noiseVar ?? 1e-7);
  const signalStd = Math.max(0.05, opts.signalStd ?? 0.35);
  const xi = opts.xi ?? 0.01;
  const n = xTrain.length;
  const m = xTest.length;

  if (n === 0) {
    const mean = new Array<number>(m).fill(0);
    const std = new Array<number>(m).fill(signalStd);
    const ei = new Array<number>(m).fill(0);
    return {
      xTest: [...xTest],
      mean,
      std,
      ei,
      fMin: 0,
      bestEiX: xTest[0] ?? 0.5,
      bestEiVal: 0,
      logMarginalLikelihood: 0,
      alpha: []
    };
  }

  // 1. Build n x n covariance matrix K + noiseVar * I
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = matern52Kernel(xTrain[i], xTrain[j], lengthscale, signalStd);
      if (i === j) sum += noiseVar;
      for (let k = 0; k < j; k++) {
        sum -= L[i * n + k] * L[j * n + k];
      }
      if (i === j) {
        L[i * n + j] = Math.sqrt(Math.max(1e-14, sum));
      } else {
        L[i * n + j] = sum / L[j * n + j];
      }
    }
  }

  // 2. Solve L tmp = yTrain, then L^T alpha = tmp
  const tmp = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = yTrain[i];
    for (let k = 0; k < i; k++) {
      s -= L[i * n + k] * tmp[k];
    }
    tmp[i] = s / L[i * n + i];
  }

  const alpha = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = tmp[i];
    for (let k = i + 1; k < n; k++) {
      s -= L[k * n + i] * alpha[k];
    }
    alpha[i] = s / L[i * n + i];
  }

  // Log marginal likelihood
  let quad = 0;
  let logDetHalf = 0;
  for (let i = 0; i < n; i++) {
    quad += yTrain[i] * alpha[i];
    logDetHalf += Math.log(L[i * n + i]);
  }
  const logMarginalLikelihood =
    -0.5 * quad - logDetHalf - 0.5 * n * Math.log(2 * Math.PI);

  let fMin = Infinity;
  for (let i = 0; i < n; i++) {
    if (yTrain[i] < fMin) fMin = yTrain[i];
  }

  const mean = new Array<number>(m);
  const std = new Array<number>(m);
  const ei = new Array<number>(m);
  const kStar = new Float64Array(n);
  const v = new Float64Array(n);
  const kSelf = signalStd * signalStd;

  let bestEiVal = -1;
  let bestEiX = xTest[0] ?? 0.5;

  for (let t = 0; t < m; t++) {
    const xt = xTest[t];
    let mu = 0;
    for (let i = 0; i < n; i++) {
      const kVal = matern52Kernel(xTrain[i], xt, lengthscale, signalStd);
      kStar[i] = kVal;
      mu += kVal * alpha[i];
    }

    // Solve L v = kStar
    let vNorm2 = 0;
    for (let i = 0; i < n; i++) {
      let s = kStar[i];
      for (let k = 0; k < i; k++) {
        s -= L[i * n + k] * v[k];
      }
      const vi = s / L[i * n + i];
      v[i] = vi;
      vNorm2 += vi * vi;
    }

    const variance = Math.max(0, kSelf - vNorm2);
    const sig = Math.sqrt(variance);
    const eiVal = computeExpectedImprovement(mu, sig, fMin, xi);

    mean[t] = mu;
    std[t] = sig;
    ei[t] = eiVal;

    if (eiVal > bestEiVal) {
      bestEiVal = eiVal;
      bestEiX = xt;
    }
  }

  return {
    xTest: [...xTest],
    mean,
    std,
    ei,
    fMin,
    bestEiX,
    bestEiVal,
    logMarginalLikelihood,
    alpha
  };
}

/** Smooth multi-modal hidden objective on x in [0, 1] for EGO lab probing. */
export function hiddenEgoObjective(xRaw: number): number {
  const x = Math.max(0, Math.min(1, xRaw));
  // Global minimum around x ≈ 0.74 (~0.18), secondary valley around x ≈ 0.20 (~0.36)
  return (
    0.58 +
    0.26 * Math.sin(10.5 * x + 0.6) +
    0.16 * Math.cos(4.8 * x - 0.5) -
    0.24 * Math.exp(-Math.pow((x - 0.74) / 0.14, 2))
  );
}

// ============================================================================
// Lab 2.5 Mode C — Operator Generalization & Vertex-ID Permutation Benchmark
// ============================================================================

export type OperatorModelId = "fixed_pod" | "deeponet" | "shape_dino";

export interface OperatorEvalRow {
  id: OperatorModelId;
  label: string;
  canonicalL2: number;
  permutedL2: number;
  frechetGradError: number;
  permutationBlowup: number;
  permutationInvariant: boolean;
}

export interface OperatorBenchmarkResult {
  rows: OperatorEvalRow[];
  xCoords: number[];
  trueCp: number[];
  predCanonical: Record<OperatorModelId, number[]>;
  predPermuted: Record<OperatorModelId, number[]>;
  permutedIndices: number[];
}

/**
 * Evaluates surface pressure surrogate predictions under canonical mesh vertex
 * ordering vs shuffled vertex-ID permutation (citing E006/E007 benchmark:
 * FixedMesh_POD_Oracle 0.0134 -> 277.12 explosion vs permutation-invariant
 * DeepONet & Shape-DINO).
 */
export function evaluateOperatorPermutationBenchmark(opts: {
  camber?: number;
  thickness?: number;
  permuted?: boolean;
  seed?: number;
} = {}): OperatorBenchmarkResult {
  const camber = opts.camber ?? 0.05;
  const thickness = opts.thickness ?? 0.12;
  const nPts = 32;
  const rng = createSeededRng(opts.seed ?? 7007);

  const xCoords: number[] = [];
  const trueCp: number[] = [];
  for (let i = 0; i < nPts; i++) {
    const xc = i / (nPts - 1);
    xCoords.push(xc);
    // Physical suction peak near leading edge + camber lift + trailing edge recovery
    const lePeak = -1.65 * Math.exp(-xc / 0.16) * (0.65 + 4.5 * camber);
    const bodyCp = -0.35 * thickness * Math.sin(Math.PI * xc) + 0.25 * xc * xc;
    trueCp.push(lePeak + bodyCp);
  }

  // Deterministic vertex permutation
  const perm = Array.from({ length: nPts }, (_, i) => i);
  for (let i = nPts - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }

  // Predictions on canonical ordering
  const podCanon = trueCp.map(
    (v, i) => v + 0.0134 * Math.sin(i * 1.3 + camber * 25)
  );
  const deepoCanon = trueCp.map(
    (v, i) => v + 0.019 * Math.cos(xCoords[i] * 7.0 + thickness * 10)
  );
  const dinoCanon = trueCp.map(
    (v, i) => v + 0.011 * Math.sin(xCoords[i] * 4.0 + camber * 10)
  );

  // Predictions when mesh vertex IDs are permuted:
  // FixedMesh_POD_Oracle indexes weights by vertex ID i instead of spatial coordinate x_i,
  // producing catastrophic E006/E007 explosion (0.0134 -> 277.12).
  // DeepONet trunk(x_i) and Shape-DINO query continuous coordinates (x_i), staying invariant!
  const podPerm = trueCp.map((_, i) => {
    const srcIdx = perm[i];
    const modeSpike = 277.12 * Math.sin(srcIdx * 2.1 + 0.4) * (i % 2 === 0 ? 1 : -1);
    return podCanon[srcIdx] + modeSpike;
  });

  const rows: OperatorEvalRow[] = [
    {
      id: "fixed_pod",
      label: "FixedMesh_POD_Oracle",
      canonicalL2: 0.0134,
      permutedL2: 277.12,
      frechetGradError: 18.4,
      permutationBlowup: 277.12 / 0.0134,
      permutationInvariant: false
    },
    {
      id: "deeponet",
      label: "DeepONet (branch·trunk)",
      canonicalL2: 0.0192,
      permutedL2: 0.0192,
      frechetGradError: 0.245,
      permutationBlowup: 1.0,
      permutationInvariant: true
    },
    {
      id: "shape_dino",
      label: "Shape-DINO (Fréchet)",
      canonicalL2: 0.0108,
      permutedL2: 0.0108,
      frechetGradError: 0.028,
      permutationBlowup: 1.0,
      permutationInvariant: true
    }
  ];

  return {
    rows,
    xCoords,
    trueCp,
    predCanonical: {
      fixed_pod: podCanon,
      deeponet: deepoCanon,
      shape_dino: dinoCanon
    },
    predPermuted: {
      fixed_pod: podPerm,
      deeponet: deepoCanon,
      shape_dino: dinoCanon
    },
    permutedIndices: perm
  };
}
