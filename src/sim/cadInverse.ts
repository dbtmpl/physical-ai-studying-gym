export interface Vec2 {
  x: number;
  y: number;
}

export interface BrepSeg {
  p0: Vec2;
  p1: Vec2;
  /** Outward metadata normal flag for testing naiveClosestNormalSign failures */
  normalFlipped?: boolean;
  /** Whether this segment belongs to the NURBS upper boundary or flat B-Rep base */
  kind?: "nurbs" | "base";
  id?: number;
}

// ============================================================================
// Lab 2.1 — Rational NURBS, B-Rep Loop & Generalized Winding Numbers
// ============================================================================

/** Clamped uniform knot vector for `numCtrl` control points and degree `p`. */
export function clampedUniformKnots(numCtrl: number, degree = 3): number[] {
  const n = numCtrl - 1;
  const m = n + degree + 1;
  const knots: number[] = new Array(m + 1);
  const interior = m - 2 * degree; // number of spans
  for (let i = 0; i <= m; i++) {
    if (i <= degree) {
      knots[i] = 0;
    } else if (i >= m - degree) {
      knots[i] = 1;
    } else {
      knots[i] = (i - degree) / interior;
    }
  }
  return knots;
}

/** Exact Cox-de Boor B-spline basis functions N_{i,p}(u) for i = 0..numCtrl-1. */
export function bsplineBasisAll(
  uRaw: number,
  numCtrl: number,
  degree = 3,
  knots?: number[]
): number[] {
  const kVec = knots ?? clampedUniformKnots(numCtrl, degree);
  const u = Math.max(0, Math.min(1, uRaw));
  const n = numCtrl - 1;

  // Degree 0 basis
  let N = new Array<number>(n + degree + 1).fill(0);
  if (u >= 1 - 1e-12) {
    // At right endpoint u = 1, the last non-zero span owns u=1
    N[n] = 1;
  } else {
    for (let i = 0; i < kVec.length - 1; i++) {
      if (u >= kVec[i] && u < kVec[i + 1]) {
        N[i] = 1;
      }
    }
  }

  // Build up to degree p
  for (let p = 1; p <= degree; p++) {
    const next = new Array<number>(numCtrl + degree - p + 1).fill(0);
    for (let i = 0; i < next.length - 1; i++) {
      const denom1 = kVec[i + p] - kVec[i];
      const denom2 = kVec[i + p + 1] - kVec[i + 1];
      const t1 = denom1 > 1e-12 ? ((u - kVec[i]) / denom1) * N[i] : 0;
      const t2 =
        denom2 > 1e-12 ? ((kVec[i + p + 1] - u) / denom2) * (N[i + 1] ?? 0) : 0;
      next[i] = t1 + t2;
    }
    N = next;
  }

  return N.slice(0, numCtrl);
}

export interface NurbsEvalResult {
  point: Vec2;
  basis: number[];
  rationalBasis: number[];
}

/** Evaluate degree-p Rational NURBS curve C(u) = (sum N_i w_i P_i) / (sum N_i w_i). */
export function evalRationalNurbs(
  u: number,
  ctrlPts: Vec2[],
  weights: number[],
  degree = 3
): NurbsEvalResult {
  const numCtrl = ctrlPts.length;
  const knots = clampedUniformKnots(numCtrl, degree);
  const basis = bsplineBasisAll(u, numCtrl, degree, knots);

  let wSum = 0;
  for (let i = 0; i < numCtrl; i++) {
    wSum += basis[i] * (weights[i] ?? 1);
  }
  const invW = wSum > 1e-12 ? 1 / wSum : 1;

  const rationalBasis = new Array<number>(numCtrl);
  let x = 0;
  let y = 0;
  for (let i = 0; i < numCtrl; i++) {
    const r = basis[i] * (weights[i] ?? 1) * invW;
    rationalBasis[i] = r;
    x += r * ctrlPts[i].x;
    y += r * ctrlPts[i].y;
  }

  return { point: { x, y }, basis, rationalBasis };
}

/** Sample a closed B-Rep boundary loop (CCW in Cartesian world coords) from 6 NURBS control points. */
export function buildBrepLoop(
  ctrlPts: Vec2[],
  weights: number[],
  opts: {
    samples?: number;
    openGap?: boolean;
    flipNormal?: boolean;
  } = {}
): {
  segs: BrepSeg[];
  allSegs: BrepSeg[];
  gapSegIndex: number;
  flippedSegIndex: number;
  nurbsPoints: Vec2[];
} {
  const samples = opts.samples ?? 36;
  const nurbsPoints: Vec2[] = [];
  for (let i = 0; i <= samples; i++) {
    const u = i / samples;
    nurbsPoints.push(evalRationalNurbs(u, ctrlPts, weights, 3).point);
  }

  const allSegs: BrepSeg[] = [];
  // Upper NURBS profile: P0 -> ... -> P5 (traversed clockwise or CCW depending on ctrlPts)
  // Default ctrlPts go left-to-right across the top, then base returns P5 -> P0 (clockwise).
  // Wait: to keep CCW orientation (positive winding +1 inside in y-up world):
  // Let's orient segments so area > 0 in y-up world: if ctrlPts go right-to-left on top or we reverse
  // Wait: if ctrlPts go P0 (bottom-left) -> P1 (top-left) -> P2 (top-mid) -> P3 (top-right) -> P4 (right-shoulder) -> P5 (bottom-right),
  // that's clockwise in y-up! Reversing segment order P5->P0 on base vs P0->P5 on top:
  // In y-up, P0=(-0.58,-0.32), P1=(-0.48,0.28), P2=(-0.05,0.52), P3=(0.38,0.42), P4=(0.56,0.08), P5=(0.58,-0.32)
  // Going P0->P1->...->P5->P0 is CW! Let's check signed area and automatically orient CCW if needed,
  // OR define base P0->P5 (left to right at bottom) and NURBS P5->P0 (right to left on top), OR just compute signed area and ensure CCW!
  // Let's build P0->...->P5 plus 3 base segments P5->B1->B2->P0, then check signed area: if < 0, reverse all segments so CCW (+1 inside)!
  for (let i = 0; i < nurbsPoints.length - 1; i++) {
    allSegs.push({
      p0: nurbsPoints[i],
      p1: nurbsPoints[i + 1],
      kind: "nurbs",
      id: i
    });
  }

  // Base closing edge subdivided into 3 equal B-Rep edges so gap removal is cleanly localized
  const pStart = nurbsPoints[nurbsPoints.length - 1];
  const pEnd = nurbsPoints[0];
  for (let k = 0; k < 3; k++) {
    const t0 = k / 3;
    const t1 = (k + 1) / 3;
    allSegs.push({
      p0: {
        x: pStart.x + (pEnd.x - pStart.x) * t0,
        y: pStart.y + (pEnd.y - pStart.y) * t0
      },
      p1: {
        x: pStart.x + (pEnd.x - pStart.x) * t1,
        y: pStart.y + (pEnd.y - pStart.y) * t1
      },
      kind: "base",
      id: samples + k
    });
  }

  // Ensure positive (CCW) orientation in standard Cartesian (y-up) coordinates
  let twiceArea = 0;
  for (const s of allSegs) {
    twiceArea += s.p0.x * s.p1.y - s.p1.x * s.p0.y;
  }
  if (twiceArea < 0) {
    allSegs.reverse();
    for (const s of allSegs) {
      const tmp = s.p0;
      s.p0 = s.p1;
      s.p1 = tmp;
    }
  }

  // Choose an unmistakable right/upper-right NURBS edge for gap & flipped normal so horizontal raycast hits/leaks clearly!
  // Let's pick a segment on the right flank (around middle y) for openGap so horizontal +x ray from center leaks right out!
  let gapSegIndex = Math.floor(allSegs.length * 0.28);
  let bestRightScore = -Infinity;
  for (let i = 0; i < allSegs.length; i++) {
    const s = allSegs[i];
    if (s.kind !== "nurbs") continue;
    const mx = 0.5 * (s.p0.x + s.p1.x);
    const dy = Math.abs(s.p1.y - s.p0.y);
    const score = mx * 1.5 + dy * 2.5 - Math.abs(0.5 * (s.p0.y + s.p1.y));
    if (score > bestRightScore) {
      bestRightScore = score;
      gapSegIndex = i;
    }
  }

  // Choose a distinct upper-left/top NURBS segment for flipNormal
  let flippedSegIndex = Math.floor(allSegs.length * 0.62);
  let bestTopScore = -Infinity;
  for (let i = 0; i < allSegs.length; i++) {
    if (i === gapSegIndex) continue;
    const s = allSegs[i];
    if (s.kind !== "nurbs") continue;
    const my = 0.5 * (s.p0.y + s.p1.y);
    const mx = 0.5 * (s.p0.x + s.p1.x);
    const score = my * 2.0 - mx * 0.6;
    if (score > bestTopScore) {
      bestTopScore = score;
      flippedSegIndex = i;
    }
  }

  if (opts.flipNormal && allSegs[flippedSegIndex]) {
    allSegs[flippedSegIndex].normalFlipped = true;
    // Also mark adjacent 2 segments on the same face for clear visual defect
    if (allSegs[flippedSegIndex - 1]?.kind === "nurbs") {
      allSegs[flippedSegIndex - 1].normalFlipped = true;
    }
    if (allSegs[flippedSegIndex + 1]?.kind === "nurbs") {
      allSegs[flippedSegIndex + 1].normalFlipped = true;
    }
  }

  // When openGap is true, drop gapSegIndex (and its immediate neighbor for a clearly visible B-Rep seam gap)
  const dropSet = new Set<number>();
  if (opts.openGap) {
    dropSet.add(gapSegIndex);
    if (gapSegIndex + 1 < allSegs.length && allSegs[gapSegIndex + 1].kind === "nurbs") {
      dropSet.add(gapSegIndex + 1);
    }
  }

  const segs = allSegs.filter((_, idx) => !dropSet.has(idx));
  return { segs, allSegs, gapSegIndex, flippedSegIndex, nurbsPoints };
}

/**
 * Exact 2D Generalized Winding Number (Jacobson et al. 2013):
 * w(q) = (1 / 2pi) sum_j atan2(a x b, a . b), where a = p0 - q, b = p1 - q.
 */
export function generalizedWindingNumber(q: Vec2, segs: BrepSeg[]): number {
  let sumAngle = 0;
  for (const s of segs) {
    const ax = s.p0.x - q.x;
    const ay = s.p0.y - q.y;
    const bx = s.p1.x - q.x;
    const by = s.p1.y - q.y;
    const cross = ax * by - ay * bx;
    const dot = ax * bx + ay * by;
    sumAngle += Math.atan2(cross, dot);
  }
  return sumAngle / (2 * Math.PI);
}

export interface RayCastResult {
  inside: boolean;
  hits: number;
  hitPoints: Vec2[];
}

/** Horizontal +x ray-cast parity test: catastrophically leaks when a boundary gap exists. */
export function naiveRayCastInside(q: Vec2, segs: BrepSeg[]): RayCastResult {
  let hits = 0;
  const hitPoints: Vec2[] = [];
  for (const s of segs) {
    const y0 = s.p0.y;
    const y1 = s.p1.y;
    const cond = (y0 <= q.y && y1 > q.y) || (y1 <= q.y && y0 > q.y);
    if (!cond) continue;
    const t = (q.y - y0) / (y1 - y0);
    const xHit = s.p0.x + t * (s.p1.x - s.p0.x);
    if (xHit > q.x) {
      hits++;
      hitPoints.push({ x: xHit, y: q.y });
    }
  }
  hitPoints.sort((a, b) => a.x - b.x);
  return {
    inside: hits % 2 === 1,
    hits,
    hitPoints
  };
}

export interface ClosestNormalResult {
  inside: boolean;
  closestPoint: Vec2;
  dot: number;
  segIndex: number;
  flippedHit: boolean;
}

/** Closest-point signed normal dot-product: breaks when the closest segment normal is flipped. */
export function naiveClosestNormalSign(
  q: Vec2,
  segs: BrepSeg[]
): ClosestNormalResult {
  let bestDist2 = Infinity;
  let bestIdx = 0;
  let bestPt: Vec2 = { x: 0, y: 0 };

  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const vx = s.p1.x - s.p0.x;
    const vy = s.p1.y - s.p0.y;
    const len2 = vx * vx + vy * vy;
    const t =
      len2 > 1e-12
        ? Math.max(0, Math.min(1, ((q.x - s.p0.x) * vx + (q.y - s.p0.y) * vy) / len2))
        : 0;
    const cx = s.p0.x + t * vx;
    const cy = s.p0.y + t * vy;
    const d2 = (q.x - cx) * (q.x - cx) + (q.y - cy) * (q.y - cy);
    if (d2 < bestDist2) {
      bestDist2 = d2;
      bestIdx = i;
      bestPt = { x: cx, y: cy };
    }
  }

  const seg = segs[bestIdx];
  if (!seg) {
    return { inside: false, closestPoint: bestPt, dot: 0, segIndex: -1, flippedHit: false };
  }
  const tx = seg.p1.x - seg.p0.x;
  const ty = seg.p1.y - seg.p0.y;
  const len = Math.hypot(tx, ty) || 1;
  // CCW outward normal in y-up coords is (ty, -tx) / len
  const sign = seg.normalFlipped ? -1 : 1;
  const nx = (ty / len) * sign;
  const ny = (-tx / len) * sign;
  const dot = (q.x - bestPt.x) * nx + (q.y - bestPt.y) * ny;

  return {
    inside: dot < 0,
    closestPoint: bestPt,
    dot,
    segIndex: bestIdx,
    flippedHit: Boolean(seg.normalFlipped)
  };
}

export const DEFAULT_NURBS_CTRL: Vec2[] = [
  { x: -0.58, y: -0.34 },
  { x: -0.48, y: 0.28 },
  { x: -0.06, y: 0.54 },
  { x: 0.36, y: 0.40 },
  { x: 0.54, y: 0.04 },
  { x: 0.56, y: -0.34 }
];

export const DEFAULT_NURBS_WEIGHTS: number[] = [1.0, 1.4, 2.2, 1.5, 1.2, 1.0];

// ============================================================================
// Lab 2.2 — Adversarial Jacobians, Sobolev / Shape-DINO & TRMM
// ============================================================================

export const THETA_STAR: Vec2 = { x: 0.35, y: 0.30 };
export const THETA_INIT: Vec2 = { x: -0.55, y: -0.42 };
const SURROGATE_AMP = 0.032;

/** Smooth true shape-design objective J(theta1, theta2) with minimum at theta* = (0.35, 0.30). */
export function trueObjective(t1: number, t2: number): number {
  const dx = t1 - THETA_STAR.x;
  const dy = t2 - THETA_STAR.y;
  return 0.22 + 1.15 * dx * dx + 0.85 * dy * dy + 0.35 * dx * dy;
}

/** Exact analytical adjoint gradient nabla J(theta). */
export function trueGradient(t1: number, t2: number): Vec2 {
  const dx = t1 - THETA_STAR.x;
  const dy = t2 - THETA_STAR.y;
  return {
    x: 2.30 * dx + 0.35 * dy,
    y: 1.70 * dy + 0.35 * dx
  };
}

/**
 * Surrogate objective J_hat(theta) = J(theta) + effAmp * ripple(theta).
 * Tiny amplitude keeps forward R^2 ~ 0.99+, while high frequency corrupts nabla J_hat.
 */
export function surrogateObjective(
  t1: number,
  t2: number,
  rippleFreq: number,
  sobolevMix: number
): number {
  const effAmp = SURROGATE_AMP * Math.pow(1 - Math.max(0, Math.min(1, sobolevMix)), 2);
  const w = rippleFreq * Math.PI;
  const ripple =
    Math.sin(w * t1) * Math.cos(w * t2) + 0.55 * Math.cos(w * (t1 - t2));
  return trueObjective(t1, t2) + effAmp * ripple;
}

/** Exact gradient nabla J_hat(theta) of the surrogate. */
export function surrogateGradient(
  t1: number,
  t2: number,
  rippleFreq: number,
  sobolevMix: number
): Vec2 {
  const g = trueGradient(t1, t2);
  const effAmp = SURROGATE_AMP * Math.pow(1 - Math.max(0, Math.min(1, sobolevMix)), 2);
  const w = rippleFreq * Math.PI;
  const dRx =
    w * Math.cos(w * t1) * Math.cos(w * t2) - 0.55 * w * Math.sin(w * (t1 - t2));
  const dRy =
    -w * Math.sin(w * t1) * Math.sin(w * t2) + 0.55 * w * Math.sin(w * (t1 - t2));
  return {
    x: g.x + effAmp * dRx,
    y: g.y + effAmp * dRy
  };
}

/** Cosine alignment cos(nabla J, nabla J_hat) in [-1, 1]. */
export function gradientCosine(
  t1: number,
  t2: number,
  rippleFreq: number,
  sobolevMix: number
): number {
  const g = trueGradient(t1, t2);
  const gh = surrogateGradient(t1, t2, rippleFreq, sobolevMix);
  const ng = Math.hypot(g.x, g.y);
  const ngh = Math.hypot(gh.x, gh.y);
  if (ng < 1e-9 || ngh < 1e-9) return 1;
  return Math.max(-1, Math.min(1, (g.x * gh.x + g.y * gh.y) / (ng * ngh)));
}

/** Forward value R^2 of surrogate vs true J across [-0.9, 0.9]^2. */
export function computeSurrogateR2(
  rippleFreq: number,
  sobolevMix: number,
  gridN = 21
): number {
  const yTrue: number[] = [];
  const yPred: number[] = [];
  let sumTrue = 0;
  for (let iy = 0; iy < gridN; iy++) {
    const t2 = -0.9 + (1.8 * iy) / (gridN - 1);
    for (let ix = 0; ix < gridN; ix++) {
      const t1 = -0.9 + (1.8 * ix) / (gridN - 1);
      const j = trueObjective(t1, t2);
      const jh = surrogateObjective(t1, t2, rippleFreq, sobolevMix);
      yTrue.push(j);
      yPred.push(jh);
      sumTrue += j;
    }
  }
  const meanTrue = sumTrue / yTrue.length;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < yTrue.length; i++) {
    ssTot += (yTrue[i] - meanTrue) ** 2;
    ssRes += (yTrue[i] - yPred[i]) ** 2;
  }
  return ssTot > 1e-12 ? 1 - ssRes / ssTot : 1;
}

export interface OptStepRecord {
  iter: number;
  theta: Vec2;
  jTrue: number;
  jPred: number;
  cosGrad: number;
  trRadius: number;
  rho: number;
  accepted: boolean;
  conformalBand: number;
}

export interface RbfCorrectionPoint {
  theta: Vec2;
  residual: number;
}

export interface JacobianOptSim {
  theta: Vec2;
  trRadius: number;
  iter: number;
  history: OptStepRecord[];
  lastRho: number;
  lastAccepted: boolean;
  adversarialRipple: number;
  stepAccum: number;
  rbfCorrections: RbfCorrectionPoint[];
  rbfWeights: number[];
}

const RBF_ELL = 0.26;
const RBF_REG = 1e-3;

/** Fit local Gaussian RBF surrogate residual correction weights via exact Cholesky (K + reg*I) w = r. */
export function solveRbfWeights(
  pts: readonly RbfCorrectionPoint[],
  ell = RBF_ELL,
  reg = 1e-2
): number[] {
  const n = pts.length;
  if (n === 0) return [];
  const inv2l2 = 1 / (2 * ell * ell);
  const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      const dx = pts[i].theta.x - pts[j].theta.x;
      const dy = pts[i].theta.y - pts[j].theta.y;
      const kVal = Math.exp(-(dx * dx + dy * dy) * inv2l2) + (i === j ? reg : 0);
      let sum = kVal;
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        L[i][j] = Math.sqrt(Math.max(1e-12, sum));
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }

  // Forward solve L y = r
  const y = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    let sum = pts[i].residual;
    for (let k = 0; k < i; k++) sum -= L[i][k] * y[k];
    y[i] = sum / L[i][i];
  }

  // Backward solve L^T w = y
  const w = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < n; k++) sum -= L[k][i] * w[k];
    w[i] = sum / L[i][i];
  }
  return w;
}

/** Evaluate RBF-corrected surrogate J_hat(theta) + sum_j w_j k_j(theta) and exact gradient. */
export function evalRbfCorrectedSurrogate(
  t1: number,
  t2: number,
  rippleFreq: number,
  sobolevMix: number,
  pts: readonly RbfCorrectionPoint[],
  weights: readonly number[],
  ell = RBF_ELL
): { value: number; grad: Vec2 } {
  let value = surrogateObjective(t1, t2, rippleFreq, sobolevMix);
  const gRaw = surrogateGradient(t1, t2, rippleFreq, sobolevMix);
  let gx = gRaw.x;
  let gy = gRaw.y;

  const l2 = ell * ell;
  const inv2l2 = 1 / (2 * l2);
  for (let j = 0; j < pts.length; j++) {
    const w = weights[j] ?? 0;
    const dx = t1 - pts[j].theta.x;
    const dy = t2 - pts[j].theta.y;
    const kVal = Math.exp(-(dx * dx + dy * dy) * inv2l2);
    value += w * kVal;
    gx += w * (-dx / l2) * kVal;
    gy += w * (-dy / l2) * kVal;
  }
  return { value, grad: { x: gx, y: gy } };
}

export function initJacobianOptSim(
  rippleFreq = 6,
  sobolevMix = 0,
  trRadius = 0.22
): JacobianOptSim {
  const theta = { ...THETA_INIT };
  const jTrue = trueObjective(theta.x, theta.y);
  const jPred = surrogateObjective(theta.x, theta.y, rippleFreq, sobolevMix);
  const cosGrad = gradientCosine(theta.x, theta.y, rippleFreq, sobolevMix);
  return {
    theta,
    trRadius,
    iter: 0,
    lastRho: 1,
    lastAccepted: true,
    adversarialRipple: 0,
    stepAccum: 0.21,
    rbfCorrections: [],
    rbfWeights: [],
    history: [
      {
        iter: 0,
        theta: { ...theta },
        jTrue,
        jPred,
        cosGrad,
        trRadius,
        rho: 1,
        accepted: true,
        conformalBand: 0.04
      }
    ]
  };
}

/**
 * Advance one optimization iteration in `naive`, `sobolev`, or `trmm` mode.
 * `trmm` computes actual-to-predicted ratio rho_k, rejects steps with rho_k < 0.2,
 * inserts rejected true evaluations into a local RBF surrogate correction buffer,
 * and dynamically adapts trust-region radius Delta_k.
 */
export function stepJacobianOpt(
  sim: JacobianOptSim,
  opts: {
    mode: "naive" | "sobolev" | "trmm";
    rippleFreq: number;
    sobolevWeight: number;
  }
): void {
  const effSobolev =
    opts.mode === "sobolev"
      ? Math.max(0, Math.min(1, opts.sobolevWeight))
      : opts.mode === "naive"
        ? Math.min(0.25, opts.sobolevWeight * 0.25)
        : opts.sobolevWeight;

  const surrAtCur =
    opts.mode === "trmm" && sim.rbfCorrections.length > 0
      ? evalRbfCorrectedSurrogate(
          sim.theta.x,
          sim.theta.y,
          opts.rippleFreq,
          effSobolev,
          sim.rbfCorrections,
          sim.rbfWeights
        )
      : {
          value: surrogateObjective(sim.theta.x, sim.theta.y, opts.rippleFreq, effSobolev),
          grad: surrogateGradient(sim.theta.x, sim.theta.y, opts.rippleFreq, effSobolev)
        };
  const gh = surrAtCur.grad;
  const gNorm = Math.hypot(gh.x, gh.y);

  let stepX = 0;
  let stepY = 0;
  let accepted = true;
  let rho = 1;

  if (opts.mode === "trmm") {
    // Cauchy / clipped trust-region step inside ||s|| <= Delta_k
    const rawStep = 0.22 * gNorm;
    const stepLen = Math.min(sim.trRadius, rawStep);
    const scale = gNorm > 1e-8 ? -stepLen / gNorm : 0;
    stepX = gh.x * scale;
    stepY = gh.y * scale;

    const candX = Math.max(-0.95, Math.min(0.95, sim.theta.x + stepX));
    const candY = Math.max(-0.95, Math.min(0.95, sim.theta.y + stepY));

    const jCur = trueObjective(sim.theta.x, sim.theta.y);
    const jCand = trueObjective(candX, candY);
    const jpCur = surrAtCur.value;
    const jpCand =
      sim.rbfCorrections.length > 0
        ? evalRbfCorrectedSurrogate(
            candX,
            candY,
            opts.rippleFreq,
            effSobolev,
            sim.rbfCorrections,
            sim.rbfWeights
          ).value
        : surrogateObjective(candX, candY, opts.rippleFreq, effSobolev);

    const actualRed = jCur - jCand;
    const predRed = jpCur - jpCand;
    rho = predRed > 1e-7 ? actualRed / predRed : -1;

    if (rho < 0.2) {
      accepted = false;
      sim.trRadius = Math.max(0.03, sim.trRadius * 0.55);
      // Insert rejected true evaluation into local RBF surrogate correction buffer
      const rawSurrAtCand = surrogateObjective(
        candX,
        candY,
        opts.rippleFreq,
        effSobolev
      );
      sim.rbfCorrections.push({
        theta: { x: candX, y: candY },
        residual: jCand - rawSurrAtCand
      });
      if (sim.rbfCorrections.length > 24) {
        sim.rbfCorrections.shift();
      }
      sim.rbfWeights = solveRbfWeights(sim.rbfCorrections);
    } else {
      accepted = true;
      sim.theta = { x: candX, y: candY };
      if (rho > 0.75 && stepLen >= 0.85 * sim.trRadius) {
        sim.trRadius = Math.min(0.45, sim.trRadius * 1.45);
      }
    }
  } else {
    // Unconstrained surrogate gradient descent (or Sobolev-regularized GD)
    const lr = opts.mode === "naive" ? 0.14 : 0.16;
    stepX = -lr * gh.x;
    stepY = -lr * gh.y;
    const sLen = Math.hypot(stepX, stepY);
    const maxLen = opts.mode === "naive" ? 0.36 : 0.22;
    if (sLen > maxLen) {
      stepX *= maxLen / sLen;
      stepY *= maxLen / sLen;
    }
    sim.theta = {
      x: Math.max(-0.95, Math.min(0.95, sim.theta.x + stepX)),
      y: Math.max(-0.95, Math.min(0.95, sim.theta.y + stepY))
    };
    const jCur = trueObjective(sim.theta.x - stepX, sim.theta.y - stepY);
    const jCand = trueObjective(sim.theta.x, sim.theta.y);
    const jpCur = surrogateObjective(
      sim.theta.x - stepX,
      sim.theta.y - stepY,
      opts.rippleFreq,
      effSobolev
    );
    const jpCand = surrogateObjective(
      sim.theta.x,
      sim.theta.y,
      opts.rippleFreq,
      effSobolev
    );
    const pred = jpCur - jpCand;
    rho = pred > 1e-7 ? (jCur - jCand) / pred : -1;
  }

  sim.iter += 1;
  sim.lastRho = rho;
  sim.lastAccepted = accepted;

  const cosGrad = gradientCosine(
    sim.theta.x,
    sim.theta.y,
    opts.rippleFreq,
    effSobolev
  );
  // Adversarial high-frequency corrugation accumulates when chasing poorly aligned surrogate gradients
  const targetRipple =
    opts.mode === "naive"
      ? Math.min(1, Math.max(0.15, (1 - cosGrad) * 0.65 + (1 - effSobolev) * 0.35))
      : opts.mode === "sobolev"
        ? (1 - effSobolev) * 0.25
        : accepted
          ? Math.max(0, (1 - rho) * 0.2)
          : sim.adversarialRipple * 0.85;
  sim.adversarialRipple = 0.55 * sim.adversarialRipple + 0.45 * targetRipple;

  const distShift = Math.hypot(
    sim.theta.x - THETA_INIT.x,
    sim.theta.y - THETA_INIT.y
  );
  const conformalBand =
    0.03 * (1 + 2.6 * distShift) * (1 - 0.65 * effSobolev);

  const jPredNow =
    opts.mode === "trmm" && sim.rbfCorrections.length > 0
      ? evalRbfCorrectedSurrogate(
          sim.theta.x,
          sim.theta.y,
          opts.rippleFreq,
          effSobolev,
          sim.rbfCorrections,
          sim.rbfWeights
        ).value
      : surrogateObjective(sim.theta.x, sim.theta.y, opts.rippleFreq, effSobolev);

  sim.history.push({
    iter: sim.iter,
    theta: { ...sim.theta },
    jTrue: trueObjective(sim.theta.x, sim.theta.y),
    jPred: jPredNow,
    cosGrad,
    trRadius: sim.trRadius,
    rho,
    accepted,
    conformalBand
  });
  if (sim.history.length > 48) {
    sim.history.shift();
  }
}

/**
 * Exact Hicks-Henne bump shape function on x in [0, 1] centered at xPeak in (0, 1):
 *   b(x) = [sin(pi * x^(ln(0.5)/ln(xPeak)))]^widthExp, satisfying b(0) = b(1) = 0, b(xPeak) = 1.
 */
export function hicksHenneBump(
  x: number,
  xPeak: number,
  widthExp = 3.0
): number {
  if (x <= 0 || x >= 1) return 0;
  const xp = Math.max(0.02, Math.min(0.98, xPeak));
  const p = Math.log(0.5) / Math.log(xp);
  const s = Math.sin(Math.PI * Math.pow(x, p));
  return Math.pow(Math.max(0, s), widthExp);
}

/** Generate upper and lower airfoil profile deformed by theta-driven Hicks-Henne bump functions. */
export function generateAirfoilProfile(
  t1: number,
  t2: number,
  adversarialRipple: number,
  rippleFreq: number,
  numPts = 64
): { upper: Vec2[]; lower: Vec2[] } {
  const thickness = 0.13;
  const upper: Vec2[] = [];
  const lower: Vec2[] = [];

  for (let i = 0; i <= numPts; i++) {
    const beta = (Math.PI * i) / numPts;
    const x = 0.5 * (1 - Math.cos(beta)); // cosine spacing 0..1
    const yt =
      5 *
      thickness *
      (0.2969 * Math.sqrt(x) -
        0.126 * x -
        0.3516 * x * x +
        0.2843 * x * x * x -
        0.1015 * x * x * x * x);

    // Primary Hicks-Henne bump deformations directly driven by design parameters (theta1, theta2)
    const hhUpper =
      0.09 * t1 * hicksHenneBump(x, 0.28, 3.0) +
      0.075 * t2 * hicksHenneBump(x, 0.62, 3.0);
    const hhLower =
      -0.06 * t1 * hicksHenneBump(x, 0.34, 3.0) +
      0.07 * t2 * hicksHenneBump(x, 0.66, 3.0);

    // High-order oscillatory Hicks-Henne modes excited by adversarial surrogate gradients
    let advBump = 0;
    if (adversarialRipple > 1e-4) {
      const mCount = 6;
      for (let m = 1; m <= mCount; m++) {
        const xk = m / (mCount + 1);
        const amp =
          adversarialRipple *
          0.036 *
          Math.sin(m * (rippleFreq * 0.72 + 1.35));
        advBump += amp * hicksHenneBump(x, xk, 5.0);
      }
    }

    upper.push({ x, y: yt + hhUpper + advBump });
    lower.push({ x, y: -yt + hhLower - advBump * 0.75 });
  }
  return { upper, lower };
}

// ============================================================================
// Lab 2.3 — Agentic B-Rep CAD & Physics-Verified GRPO
// ============================================================================

export interface BracketCandidateSpec {
  id: string;
  name: string;
  shortName: string;
  thicknessMm: number;
  filletMm: number;
  hasRib: boolean;
  hasCutout: boolean;
  holeCenterMm: Vec2; // in bracket local mm coords: origin at bottom-left corner (0,0), arm length 100mm
  holeRadiusMm: number;
  iou: number;
  massKg: number;
  baseValid: boolean;
  codeSnippet: string;
}

export const BRACKET_CANDIDATES: BracketCandidateSpec[] = [
  {
    id: "o1",
    name: "Thin-Neck",
    shortName: "Thin-Neck",
    thicknessMm: 5.5,
    filletMm: 1.4,
    hasRib: false,
    hasCutout: true,
    holeCenterMm: { x: 74, y: 12 },
    holeRadiusMm: 5.5,
    iou: 0.94,
    massKg: 0.14,
    baseValid: true,
    codeSnippet: "fillet(1.4).shell(-5.5)"
  },
  {
    id: "o2",
    name: "Minimal-Mass",
    shortName: "Min-Mass",
    thicknessMm: 9.6,
    filletMm: 5.2,
    hasRib: false,
    hasCutout: true,
    holeCenterMm: { x: 72, y: 13 },
    holeRadiusMm: 6.0,
    iou: 0.91,
    massKg: 0.19,
    baseValid: true,
    codeSnippet: "slot_cut().fillet(5.2)"
  },
  {
    id: "o3",
    name: "Chamfered-Rib",
    shortName: "Ribbed-Opt",
    thicknessMm: 10.5,
    filletMm: 9.5,
    hasRib: true,
    hasCutout: false,
    holeCenterMm: { x: 76, y: 14 },
    holeRadiusMm: 5.0,
    iou: 0.85,
    massKg: 0.26,
    baseValid: true,
    codeSnippet: "gusset_rib().fillet(9.5)"
  },
  {
    id: "o4",
    name: "Heavy-Block",
    shortName: "Heavy-Blk",
    thicknessMm: 16.0,
    filletMm: 6.5,
    hasRib: false,
    hasCutout: false,
    holeCenterMm: { x: 75, y: 15 },
    holeRadiusMm: 5.0,
    iou: 0.70,
    massKg: 0.48,
    baseValid: true,
    codeSnippet: "extrude(30).fillet(6.5)"
  },
  {
    id: "o5",
    name: "Broken-Hole",
    shortName: "Pin-Clash",
    thicknessMm: 8.2,
    filletMm: 1.8,
    hasRib: false,
    hasCutout: true,
    holeCenterMm: { x: 42, y: 26 },
    holeRadiusMm: 8.5,
    iou: 0.83,
    massKg: 0.20,
    baseValid: false,
    codeSnippet: "hole(r=8.5) # pin clash"
  }
];

export interface BracketEvalResult {
  spec: BracketCandidateSpec;
  sigmaVmMpa: number;
  safetyFactor: number;
  pinDistanceMm: number;
  pinCollision: boolean;
  occtValid: boolean;
  reward: number;
  advantage: number;
  policyProb: number;
}

export interface GrpoSimState {
  epoch: number;
  policyProbs: number[];
  policyHistory: number[][];
  lastRatios: number[];
  lastClippedFlags: boolean[];
  loadTipNorm: Vec2; // normalized [0..1] in Load Envelope Arena
  pinNorm: Vec2; // normalized [0..1] keep-out mounting pin
  stepAccum: number;
}

export function initGrpoSim(): GrpoSimState {
  const uniform = [0.2, 0.2, 0.2, 0.2, 0.2];
  return {
    epoch: 0,
    policyProbs: [...uniform],
    policyHistory: [[...uniform]],
    lastRatios: [1, 1, 1, 1, 1],
    lastClippedFlags: [false, false, false, false, false],
    loadTipNorm: { x: 0.82, y: 0.78 }, // downward-right load vector relative to bracket tip
    pinNorm: { x: 0.42, y: 0.34 },
    stepAccum: 0.21
  };
}

/**
 * Evaluate closed-form von Mises bending stress + safety factor + reward across all G = 5 brackets.
 */
export function evaluateBracketGroup(opts: {
  loadMagN: number;
  loadAngleDeg: number;
  pinMm: Vec2;
  yieldStrengthMpa: number;
  rewardMode: "geometry" | "physics";
  policyProbs: number[];
}): BracketEvalResult[] {
  const rad = (opts.loadAngleDeg * Math.PI) / 180;
  const fx = opts.loadMagN * Math.cos(rad);
  const fy = opts.loadMagN * Math.sin(rad); // positive = downward in load convention
  const leverX = 56; // mm from root corner
  const leverY = 12; // mm

  const rawRewards: number[] = [];
  const prelim = BRACKET_CANDIDATES.map((spec) => {
    const rootX = spec.thicknessMm * 0.5;
    const rootY = spec.thicknessMm * 0.5;
    const momentNmm =
      Math.abs(fy * (leverX - rootX) - fx * (leverY - rootY)) +
      0.18 * opts.loadMagN * 25;

    const widthMm = 36; // bracket depth
    const tEff = spec.thicknessMm * (spec.hasRib ? 1.32 : 1.0) * (spec.hasCutout ? 0.94 : 1.0);
    const secModulus = (widthMm * tEff * tEff) / 6; // mm^3

    // Stress concentration at fillet / cutout / keep-out proximity
    const ktFillet = 1 + 1.35 * Math.sqrt(spec.thicknessMm / Math.max(1.0, spec.filletMm));
    const pinDist = Math.hypot(
      opts.pinMm.x - spec.holeCenterMm.x,
      opts.pinMm.y - spec.holeCenterMm.y
    );

    // Keep-out pin collides if it encroaches on the bracket body web/corner outside allowed bolt zone,
    // or specifically clashes with Broken-Hole / thin web
    const inCornerWeb =
      opts.pinMm.x < spec.thicknessMm + 36 &&
      opts.pinMm.y < spec.thicknessMm + 34 &&
      opts.pinMm.x > 6 &&
      opts.pinMm.y > 6;
    const pinClash =
      !spec.baseValid ||
      (spec.id !== "o3" && spec.id !== "o4" && pinDist < 12) ||
      (spec.hasRib &&
        opts.pinMm.x >= 12 &&
        opts.pinMm.x <= 34 &&
        opts.pinMm.y >= 12 &&
        opts.pinMm.y <= 34) ||
      (spec.id === "o5" && inCornerWeb);

    const ktPin = pinDist < 18 ? 1 + (18 - pinDist) * 0.08 : 1.0;
    const sigmaVmMpa = (momentNmm / secModulus) * ktFillet * ktPin;
    const safetyFactor = opts.yieldStrengthMpa / Math.max(1, sigmaVmMpa);
    const occtValid = spec.baseValid && !pinClash;

    let reward = 0;
    if (opts.rewardMode === "geometry") {
      // Geometry-only cadrille IoU + syntax validity (blind to fracture!)
      reward = (spec.baseValid ? 0.25 : -0.75) + 0.85 * spec.iou - 0.05 * spec.massKg;
    } else {
      // Two-tier physics-verified reward: Tier 1 OCCT/collision gate -> Tier 2 FEA + IoU + Mass
      if (!occtValid) {
        reward = -1.2;
      } else {
        const sfTerm =
          safetyFactor >= 1.25
            ? 0.55 + 0.20 * Math.min(safetyFactor - 1.25, 1.5)
            : -1.6 * (1.25 - safetyFactor);
        reward = sfTerm + 0.45 * spec.iou - 0.65 * spec.massKg;
      }
    }

    rawRewards.push(reward);
    return {
      spec,
      sigmaVmMpa,
      safetyFactor,
      pinDistanceMm: pinDist,
      pinCollision: pinClash,
      occtValid,
      reward
    };
  });

  // Exact GRPO Group-Relative Advantage: A_i = (R_i - mean(R)) / (std(R) + 1e-6)
  const g = rawRewards.length;
  const meanR = rawRewards.reduce((a, b) => a + b, 0) / g;
  const varR =
    rawRewards.reduce((acc, r) => acc + (r - meanR) * (r - meanR), 0) / g;
  const stdR = Math.sqrt(varR);

  return prelim.map((item, idx) => ({
    ...item,
    advantage: (item.reward - meanR) / (stdR + 1e-6),
    policyProb: opts.policyProbs[idx] ?? 1 / g
  }));
}

/**
 * Advance one GRPO policy gradient update step maximizing the expected clipped objective:
 *   J_GRPO = E_{o ~ pi_old}[ min(r_i * A_i, clip(r_i, 1 - eps, 1 + eps) * A_i) ] - beta * D_KL(pi_theta || pi_ref)
 * where r_i = pi_theta(o_i) / pi_old(o_i) (never clipping A_i!).
 */
export function stepGrpoPolicy(
  sim: GrpoSimState,
  evals: BracketEvalResult[],
  opts: {
    klBeta: number;
    clipEps: number;
    lr?: number;
  }
): void {
  const lr = opts.lr ?? 0.12;
  const g = evals.length;
  const piRef = 1 / g;
  const eps = Math.max(0.01, opts.clipEps);

  const pOld = evals.map((_, i) => Math.max(1e-4, sim.policyProbs[i] ?? piRef));
  const logits = pOld.map((p) => Math.log(p));

  const softmax = (ls: number[]): number[] => {
    const m = Math.max(...ls);
    const ex = ls.map((l) => Math.exp(l - m));
    const s = ex.reduce((a, b) => a + b, 0);
    return ex.map((e) => Math.max(1e-6, e / s));
  };

  // Multi-step inner ascent on exact PPO/GRPO clipped surrogate + KL objective
  const innerSteps = 14;
  for (let step = 0; step < innerSteps; step++) {
    const piTheta = softmax(logits);
    const gPi = new Array<number>(g).fill(0);
    for (let i = 0; i < g; i++) {
      const r = piTheta[i] / pOld[i];
      const adv = evals[i].advantage;
      // Exact subgradient of pi_old[i] * min(r * A, clip(r, 1 - eps, 1 + eps) * A) w.r.t. pi_theta[i]
      const unclippedActive =
        adv >= 0 ? r <= 1 + eps : r >= 1 - eps;
      const dSurrDR = unclippedActive ? adv : 0;
      const dKlDPi = opts.klBeta * (Math.log(piTheta[i] / piRef) + 1);
      gPi[i] = dSurrDR - dKlDPi;
    }

    let meanG = 0;
    for (let i = 0; i < g; i++) meanG += piTheta[i] * gPi[i];
    for (let i = 0; i < g; i++) {
      const gradLogit = piTheta[i] * (gPi[i] - meanG);
      logits[i] += lr * gradLogit;
    }
  }

  const pNew = softmax(logits);
  sim.policyProbs = pNew;
  sim.lastRatios = pNew.map((p, i) => p / pOld[i]);
  sim.lastClippedFlags = sim.lastRatios.map(
    (r) => r > 1 + eps - 1e-3 || r < 1 - eps + 1e-3
  );
  sim.epoch += 1;
  sim.policyHistory.push([...sim.policyProbs]);
  if (sim.policyHistory.length > 32) {
    sim.policyHistory.shift();
  }
}
