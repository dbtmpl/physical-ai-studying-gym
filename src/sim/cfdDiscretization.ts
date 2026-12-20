// Coherent Numerical CFD & 150M Frontier Operator Solvers for Pillar 1 Labs (1.6, 1.7, 1.9)
// Pure, deterministic TypeScript implementations with zero external runtime dependencies.

import { clamp, lerp } from "../components/canvasPrimitives";

// ============================================================================
// Shared Seeded PRNG
// ============================================================================

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================================
// LAB 1.6 — PART A: 4-Cell Skewed Quad FVM vs Non-Conservative FDM
// ============================================================================

export interface Vec2 {
  x: number;
  y: number;
}

export interface FourCellFaceFlux {
  cellA: number;
  cellB: number;
  p1: Vec2;
  p2: Vec2;
  fluxAtoB: number;
  fluxBtoA: number;
  pairCancelError: number;
}

export interface FourCellFvmVsFdmResult {
  vertex: Vec2;
  cells: Vec2[][]; // 4 quads in CCW order
  centroids: Vec2[];
  areas: number[];
  skewness: number[]; // [0..1], 0 = orthogonal square
  meanSkewness: number;
  cellNetFluxFvm: number[];
  cellDivergenceFdm: number[];
  internalFaces: FourCellFaceFlux[];
  boundaryFluxTotal: number;
  fvmGlobalConservationError: number;
  internalCancelResidual: number;
  fdmGlobalConservationError: number;
  fvmSumCellFluxes: number;
  fdmSumCellIntegrals: number;
}

/** Smooth analytical vector flux F(x, y) = [Fx, Fy] on [0, 1]^2. */
function evalAnalyticalFluxField(x: number, y: number): Vec2 {
  const ux = 1.0 + 0.35 * Math.sin(Math.PI * y) * Math.cos(Math.PI * x * 0.5);
  const uy = 0.25 * Math.sin(Math.PI * x) + 0.18 * Math.cos(Math.PI * y);
  const phi = 1.0 + 0.65 * x + 0.35 * y + 0.3 * Math.sin(Math.PI * x) * Math.cos(Math.PI * y);
  return { x: ux * phi, y: uy * phi };
}

function quadArea(pts: Vec2[]): number {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return 0.5 * Math.abs(sum);
}

function quadCentroid(pts: Vec2[]): Vec2 {
  let sx = 0;
  let sy = 0;
  for (const p of pts) {
    sx += p.x;
    sy += p.y;
  }
  return { x: sx / pts.length, y: sy / pts.length };
}

function quadSkewness(pts: Vec2[]): number {
  let maxDev = 0;
  for (let i = 0; i < 4; i++) {
    const pPrev = pts[(i + 3) % 4];
    const pCurr = pts[i];
    const pNext = pts[(i + 1) % 4];
    const v1x = pPrev.x - pCurr.x;
    const v1y = pPrev.y - pCurr.y;
    const v2x = pNext.x - pCurr.x;
    const v2y = pNext.y - pCurr.y;
    const n1 = Math.hypot(v1x, v1y) || 1;
    const n2 = Math.hypot(v2x, v2y) || 1;
    const cosAng = clamp((v1x * v2x + v1y * v2y) / (n1 * n2), -1, 1);
    const ang = Math.acos(cosAng);
    const dev = Math.abs(ang - Math.PI * 0.5) / (Math.PI * 0.5);
    if (dev > maxDev) maxDev = dev;
  }
  return clamp(maxDev, 0, 1);
}

/**
 * Exact Gauss-divergence face-flux test on a 4-cell unstructured quad mesh on [0,1]^2
 * with a draggable interior vertex (vx, vy).
 *
 * Proves that internal shared-face fluxes +F and -F cancel to < 1e-14 in FVM
 * regardless of vertex skewness, while non-conservative chain-rule FDM drifts on skewed cells.
 */
export function evaluateFourCellFvmVsFdm(
  vxRaw: number,
  vyRaw: number
): FourCellFvmVsFdmResult {
  const vx = clamp(vxRaw, 0.16, 0.84);
  const vy = clamp(vyRaw, 0.16, 0.84);
  const v: Vec2 = { x: vx, y: vy };

  const p00: Vec2 = { x: 0, y: 0 };
  const p10: Vec2 = { x: 0.5, y: 0 };
  const p20: Vec2 = { x: 1, y: 0 };
  const p21: Vec2 = { x: 1, y: 0.5 };
  const p22: Vec2 = { x: 1, y: 1 };
  const p12: Vec2 = { x: 0.5, y: 1 };
  const p02: Vec2 = { x: 0, y: 1 };
  const p01: Vec2 = { x: 0, y: 0.5 };

  // 4 CCW quads around the interior vertex v
  const cells: Vec2[][] = [
    [p00, p10, v, p01], // Cell 0: bottom-left
    [p10, p20, p21, v], // Cell 1: bottom-right
    [v, p21, p22, p12], // Cell 2: top-right
    [p01, v, p12, p02]  // Cell 3: top-left
  ];

  const centroids = cells.map(quadCentroid);
  const areas = cells.map(quadArea);
  const skewness = cells.map(quadSkewness);
  const meanSkewness = skewness.reduce((a, b) => a + b, 0) / 4;

  // Canonical face flux evaluated at midpoint (2-pt Gauss or midpoint; symmetric under edge reversal)
  const computeEdgeFlux = (a: Vec2, b: Vec2): number => {
    const mx = 0.5 * (a.x + b.x);
    const my = 0.5 * (a.y + b.y);
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    // For CCW cell, outward normal * length = (dy, -dx)
    const f = evalAnalyticalFluxField(mx, my);
    return f.x * dy - f.y * dx;
  };

  // Compute FVM net flux per cell & separate boundary vs internal fluxes
  const cellNetFluxFvm = [0, 0, 0, 0];
  let boundaryFluxTotal = 0;

  // Track the 4 shared internal faces explicitly:
  // (0,1): p10 -> v | (1,2): v -> p21 | (2,3): p12 -> v | (3,0): v -> p01
  const internalPairs: [number, number, Vec2, Vec2][] = [
    [0, 1, p10, v],
    [1, 2, v, p21],
    [2, 3, p12, v],
    [3, 0, v, p01]
  ];

  const internalFaces: FourCellFaceFlux[] = internalPairs.map(([cA, cB, a, b]) => {
    const fAtoB = computeEdgeFlux(a, b);
    const fBtoA = computeEdgeFlux(b, a);
    return {
      cellA: cA,
      cellB: cB,
      p1: a,
      p2: b,
      fluxAtoB: fAtoB,
      fluxBtoA: fBtoA,
      pairCancelError: Math.abs(fAtoB + fBtoA)
    };
  });

  const internalCancelResidual = internalFaces.reduce(
    (acc, face) => acc + face.pairCancelError,
    0
  );

  for (let c = 0; c < 4; c++) {
    const quad = cells[c];
    let cellSum = 0;
    for (let e = 0; e < 4; e++) {
      const a = quad[e];
      const b = quad[(e + 1) % 4];
      const flux = computeEdgeFlux(a, b);
      cellSum += flux;
      const isInternal =
        (a.x === v.x && a.y === v.y) || (b.x === v.x && b.y === v.y);
      if (!isInternal) {
        boundaryFluxTotal += flux;
      }
    }
    cellNetFluxFvm[c] = cellSum;
  }

  const fvmSumCellFluxes = cellNetFluxFvm.reduce((a, b) => a + b, 0);
  const fvmGlobalConservationError = Math.abs(fvmSumCellFluxes - boundaryFluxTotal);

  // Non-conservative coordinate-transformed FDM on the 4 cells:
  // Evaluates chain-rule divergence: J^{-1} (∂_ξ F · ∂y/∂η - ...) using local isoparametric
  // Jacobian at each cell center and one-sided/central curvilinear differences without metric-identity
  // conservation, then integrates ∑ Area_c * div_FDM,c.
  const cellDivergenceFdm: number[] = [];
  let fdmSumCellIntegrals = 0;

  for (let c = 0; c < 4; c++) {
    const [q0, q1, q2, q3] = cells[c];
    // Bilinear map at (ξ=0.5, η=0.5)
    const dxdXi = 0.5 * (q1.x - q0.x + q2.x - q3.x);
    const dydXi = 0.5 * (q1.y - q0.y + q2.y - q3.y);
    const dxdEta = 0.5 * (q3.x - q0.x + q2.x - q1.x);
    const dydEta = 0.5 * (q3.y - q0.y + q2.y - q1.y);
    const detJ = dxdXi * dydEta - dxdEta * dydXi;

    // Edge-center flux differences along local ξ and η
    const fRight = evalAnalyticalFluxField(0.5 * (q1.x + q2.x), 0.5 * (q1.y + q2.y));
    const fLeft = evalAnalyticalFluxField(0.5 * (q0.x + q3.x), 0.5 * (q0.y + q3.y));
    const fTop = evalAnalyticalFluxField(0.5 * (q3.x + q2.x), 0.5 * (q3.y + q2.y));
    const fBot = evalAnalyticalFluxField(0.5 * (q0.x + q1.x), 0.5 * (q0.y + q1.y));

    const dFxdXi = fRight.x - fLeft.x;
    const dFydXi = fRight.y - fLeft.y;
    const dFxdEta = fTop.x - fBot.x;
    const dFydEta = fTop.y - fBot.y;

    // Non-conservative chain-rule metric form: (dydEta * dFxdXi - dydXi * dFxdEta + dxdXi * dFydEta - dxdEta * dFydXi) / detJ
    // Note: because detJ ≠ Area_c on skewed quads and metric weights are NOT telescoped across faces,
    // ∑ Area_c * div_FDM,c drifts away from boundaryFluxTotal whenever cells are skewed!
    const divFdm =
      (dydEta * dFxdXi - dydXi * dFxdEta + dxdXi * dFydEta - dxdEta * dFydXi) /
      Math.max(1e-9, detJ);

    cellDivergenceFdm.push(divFdm);
    fdmSumCellIntegrals += areas[c] * divFdm;
  }

  const fdmGlobalConservationError = Math.abs(fdmSumCellIntegrals - boundaryFluxTotal);

  return {
    vertex: v,
    cells,
    centroids,
    areas,
    skewness,
    meanSkewness,
    cellNetFluxFvm,
    cellDivergenceFdm,
    internalFaces,
    boundaryFluxTotal,
    fvmGlobalConservationError,
    internalCancelResidual,
    fdmGlobalConservationError,
    fvmSumCellFluxes,
    fdmSumCellIntegrals
  };
}

// ============================================================================
// LAB 1.6 — PART B: Live 48x24 D2Q9 Lattice Boltzmann BGK Solver
// ============================================================================

export const D2Q9_WEIGHTS = [
  4 / 9,
  1 / 9,
  1 / 9,
  1 / 9,
  1 / 9,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36
] as const;

export const D2Q9_CX = [0, 1, 0, -1, 0, 1, -1, -1, 1] as const;
export const D2Q9_CY = [0, 0, 1, 0, -1, 1, 1, -1, -1] as const;
export const D2Q9_OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6] as const;
export const D2Q9_CS2 = 1 / 3;

export type D2Q9Mode = "cylinder" | "poiseuille";

export interface D2Q9State {
  nx: number;
  ny: number;
  f: Float64Array;
  fNext: Float64Array;
  solid: Uint8Array;
  rho: Float64Array;
  ux: Float64Array;
  uy: Float64Array;
  vorticity: Float64Array;
  tau: number;
  uInlet: number;
  bodyForceX: number;
  mode: D2Q9Mode;
  cylX: number;
  cylY: number;
  cylR: number;
  stepCount: number;
}

export interface D2Q9Probe {
  ix: number;
  iy: number;
  isSolid: boolean;
  rho: number;
  ux: number;
  uy: number;
  speed: number;
  vorticity: number;
  f: number[];
  fEq: number[];
  nonEqNorm: number;
}

export function computeD2Q9Equilibrium(
  rho: number,
  ux: number,
  uy: number
): number[] {
  const u2 = ux * ux + uy * uy;
  const eq = new Array<number>(9);
  for (let q = 0; q < 9; q++) {
    const cu = D2Q9_CX[q] * ux + D2Q9_CY[q] * uy;
    eq[q] = D2Q9_WEIGHTS[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * u2);
  }
  return eq;
}

export function rebuildD2Q9SolidMask(sim: D2Q9State): void {
  const { nx, ny, solid, mode, cylX, cylY, cylR } = sim;
  solid.fill(0);
  for (let ix = 0; ix < nx; ix++) {
    solid[ix] = 1; // y = 0 bottom wall
    solid[(ny - 1) * nx + ix] = 1; // y = ny - 1 top wall
  }
  if (mode === "cylinder") {
    const r2 = cylR * cylR;
    for (let iy = 1; iy < ny - 1; iy++) {
      for (let ix = 2; ix < nx - 2; ix++) {
        const dx = ix - cylX;
        const dy = iy - cylY;
        if (dx * dx + dy * dy <= r2) {
          solid[iy * nx + ix] = 1;
        }
      }
    }
  }
}

export function createD2Q9Sim(opts: {
  nx?: number;
  ny?: number;
  tau?: number;
  uInlet?: number;
  bodyForceX?: number;
  mode?: D2Q9Mode;
  cylX?: number;
  cylY?: number;
  cylR?: number;
} = {}): D2Q9State {
  const nx = opts.nx ?? 48;
  const ny = opts.ny ?? 24;
  const tau = clamp(opts.tau ?? 0.62, 0.525, 1.8);
  const uInlet = clamp(opts.uInlet ?? 0.09, 0.01, 0.16);
  const mode: D2Q9Mode = opts.mode ?? "cylinder";
  const bodyForceX = opts.bodyForceX ?? 4e-5;
  const cylX = opts.cylX ?? 13.0;
  const cylY = opts.cylY ?? 11.7; // slight offset seeds clean Karman shedding
  const cylR = opts.cylR ?? 3.1;

  const nCells = nx * ny;
  const sim: D2Q9State = {
    nx,
    ny,
    f: new Float64Array(nCells * 9),
    fNext: new Float64Array(nCells * 9),
    solid: new Uint8Array(nCells),
    rho: new Float64Array(nCells),
    ux: new Float64Array(nCells),
    uy: new Float64Array(nCells),
    vorticity: new Float64Array(nCells),
    tau,
    uInlet,
    bodyForceX,
    mode,
    cylX,
    cylY,
    cylR,
    stepCount: 0
  };

  rebuildD2Q9SolidMask(sim);
  resetD2Q9Fields(sim);
  return sim;
}

export function resetD2Q9Fields(sim: D2Q9State): void {
  const { nx, ny, f, fNext, solid, rho, ux, uy, vorticity, mode, uInlet } = sim;
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const idx = iy * nx + ix;
      if (solid[idx]) {
        rho[idx] = 1.0;
        ux[idx] = 0;
        uy[idx] = 0;
        for (let q = 0; q < 9; q++) {
          f[idx * 9 + q] = D2Q9_WEIGHTS[q];
        }
      } else {
        // Seed slight initial flow in cylinder mode, rest in Poiseuille mode
        const u0 = mode === "cylinder" ? uInlet : 0.0;
        const v0 =
          mode === "cylinder"
            ? 0.004 * uInlet * Math.sin((2 * Math.PI * iy) / ny) * Math.sin((2 * Math.PI * ix) / nx)
            : 0.0;
        rho[idx] = 1.0;
        ux[idx] = u0;
        uy[idx] = v0;
        const eq = computeD2Q9Equilibrium(1.0, u0, v0);
        for (let q = 0; q < 9; q++) {
          f[idx * 9 + q] = eq[q];
        }
      }
      vorticity[idx] = 0;
    }
  }
  fNext.set(f);
  sim.stepCount = 0;
}

/**
 * Advances the D2Q9 BGK lattice Boltzmann solver by `nSteps` stream-collide cycles.
 * Uses exact D2Q9 weights, BGK relaxation omega = 1/tau, Guo body forcing (in Poiseuille mode)
 * or Zou-He velocity inlet + convective outlet (in cylinder mode), and halfway bounce-back on solids.
 */
export function stepD2Q9(sim: D2Q9State, nSteps = 1): void {
  const { nx, ny, f, fNext, solid, rho, ux, uy, vorticity, tau, uInlet, bodyForceX, mode } = sim;
  const omega = 1.0 / clamp(tau, 0.525, 2.0);
  const forcePrefactor = 1.0 - 0.5 * omega;

  for (let step = 0; step < nSteps; step++) {
    // 1. Collision step (plus Guo forcing when in Poiseuille mode)
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        if (solid[idx]) continue;

        const base = idx * 9;
        let r = 0;
        let jx = 0;
        let jy = 0;
        for (let q = 0; q < 9; q++) {
          const fq = f[base + q];
          r += fq;
          jx += D2Q9_CX[q] * fq;
          jy += D2Q9_CY[q] * fq;
        }
        r = Math.max(0.2, r);
        const fx = mode === "poiseuille" ? bodyForceX : 0;
        const vx = (jx + 0.5 * fx) / r;
        const vy = jy / r;

        rho[idx] = r;
        ux[idx] = vx;
        uy[idx] = vy;

        const u2 = vx * vx + vy * vy;
        for (let q = 0; q < 9; q++) {
          const cxq = D2Q9_CX[q];
          const cyq = D2Q9_CY[q];
          const cu = cxq * vx + cyq * vy;
          const feq = D2Q9_WEIGHTS[q] * r * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * u2);
          let fiForce = 0;
          if (fx !== 0) {
            // Guo forcing term along x: (1 - 1/(2τ)) * w_q * (3*(cx - vx) + 9*cu*cx) * fx
            fiForce = forcePrefactor * D2Q9_WEIGHTS[q] * (3 * (cxq - vx) + 9 * cu * cxq) * fx;
          }
          f[base + q] = f[base + q] + omega * (feq - f[base + q]) + fiForce;
        }
      }
    }

    // 2. Streaming + Halfway Bounce-Back on solid boundaries
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        if (solid[idx]) continue;

        const base = idx * 9;
        for (let q = 0; q < 9; q++) {
          const cxq = D2Q9_CX[q];
          const cyq = D2Q9_CY[q];
          let jx = ix + cxq;
          const jy = iy + cyq;

          if (mode === "poiseuille") {
            // Periodic along x
            if (jx < 0) jx += nx;
            else if (jx >= nx) jx -= nx;
          } else {
            // Open inlet/outlet clamped before BC step
            if (jx < 0 || jx >= nx) {
              continue;
            }
          }

          if (jy < 0 || jy >= ny) continue;
          const nIdx = jy * nx + jx;
          if (solid[nIdx]) {
            // Halfway bounce-back: outgoing population reflects back into opposite direction at same fluid node
            fNext[base + D2Q9_OPP[q]] = f[base + q];
          } else {
            fNext[nIdx * 9 + q] = f[base + q];
          }
        }
      }
    }

    // 3. Inlet / Outlet BCs for cylinder channel mode
    if (mode === "cylinder") {
      for (let iy = 1; iy < ny - 1; iy++) {
        // Inlet x = 0: Zou-He velocity BC (ux = uInlet, uy = 0)
        const inIdx = iy * nx;
        if (!solid[inIdx]) {
          const b = inIdx * 9;
          // Parabolic-ish smoothed inlet profile to avoid corner shear spike
          const frac = (iy - 0.5) / (ny - 2);
          const uLoc = uInlet * clamp(1 - Math.pow(2 * frac - 1, 6), 0.25, 1.0);
          const rIn =
            (fNext[b + 0] + fNext[b + 2] + fNext[b + 4] + 2 * (fNext[b + 3] + fNext[b + 6] + fNext[b + 7])) /
            (1 - uLoc);
          fNext[b + 1] = fNext[b + 3] + (2 / 3) * rIn * uLoc;
          fNext[b + 5] = fNext[b + 7] - 0.5 * (fNext[b + 2] - fNext[b + 4]) + (1 / 6) * rIn * uLoc;
          fNext[b + 8] = fNext[b + 6] + 0.5 * (fNext[b + 2] - fNext[b + 4]) + (1 / 6) * rIn * uLoc;
        }

        // Outlet x = nx - 1: zero-gradient outflow copying incoming x = nx - 2 populations
        const outIdx = iy * nx + (nx - 1);
        const prevIdx = iy * nx + (nx - 2);
        if (!solid[outIdx] && !solid[prevIdx]) {
          const bo = outIdx * 9;
          const bp = prevIdx * 9;
          fNext[bo + 3] = fNext[bp + 3];
          fNext[bo + 6] = fNext[bp + 6];
          fNext[bo + 7] = fNext[bp + 7];
          fNext[bo + 0] = fNext[bp + 0];
          fNext[bo + 2] = fNext[bp + 2];
          fNext[bo + 4] = fNext[bp + 4];
          fNext[bo + 1] = fNext[bp + 1];
          fNext[bo + 5] = fNext[bp + 5];
          fNext[bo + 8] = fNext[bp + 8];
        }
      }
    }

    // Copy fNext -> f and refresh macroscopic fields
    f.set(fNext);
    sim.stepCount += 1;
  }

  // Update macroscopic rho, u, and vorticity after batch
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const idx = iy * nx + ix;
      if (solid[idx]) {
        rho[idx] = 1.0;
        ux[idx] = 0;
        uy[idx] = 0;
        continue;
      }
      const b = idx * 9;
      let r = 0;
      let jx = 0;
      let jy = 0;
      for (let q = 0; q < 9; q++) {
        const fq = f[b + q];
        r += fq;
        jx += D2Q9_CX[q] * fq;
        jy += D2Q9_CY[q] * fq;
      }
      r = Math.max(0.2, r);
      const fx = mode === "poiseuille" ? bodyForceX : 0;
      rho[idx] = r;
      ux[idx] = (jx + 0.5 * fx) / r;
      uy[idx] = jy / r;
    }
  }

  // Central-difference vorticity ω = ∂v/∂x - ∂u/∂y
  for (let iy = 1; iy < ny - 1; iy++) {
    for (let ix = 1; ix < nx - 1; ix++) {
      const idx = iy * nx + ix;
      if (solid[idx]) {
        vorticity[idx] = 0;
        continue;
      }
      const dvdx = 0.5 * (uy[idx + 1] - uy[idx - 1]);
      const dudy = 0.5 * (ux[(iy + 1) * nx + ix] - ux[(iy - 1) * nx + ix]);
      vorticity[idx] = dvdx - dudy;
    }
  }
}

export function probeD2Q9Node(sim: D2Q9State, ixRaw: number, iyRaw: number): D2Q9Probe {
  const ix = clamp(Math.round(ixRaw), 0, sim.nx - 1);
  const iy = clamp(Math.round(iyRaw), 0, sim.ny - 1);
  const idx = iy * sim.nx + ix;
  const isSolid = sim.solid[idx] === 1;
  const r = sim.rho[idx];
  const vx = sim.ux[idx];
  const vy = sim.uy[idx];
  const f = new Array<number>(9);
  for (let q = 0; q < 9; q++) {
    f[q] = sim.f[idx * 9 + q];
  }
  const fEq = computeD2Q9Equilibrium(r, vx, vy);
  let nonEqSq = 0;
  for (let q = 0; q < 9; q++) {
    const d = f[q] - fEq[q];
    nonEqSq += d * d;
  }
  return {
    ix,
    iy,
    isSolid,
    rho: r,
    ux: vx,
    uy: vy,
    speed: Math.hypot(vx, vy),
    vorticity: sim.vorticity[idx],
    f,
    fEq,
    nonEqNorm: Math.sqrt(nonEqSq)
  };
}

export interface D2Q9PoiseuilleResult {
  yPositions: number[];
  uNumerical: number[];
  uAnalytical: number[];
  lInfError: number;
  l2Error: number;
  maxVelocity: number;
  nu: number;
  tau: number;
  weightsSum: number;
  steps: number;
}

/**
 * Runs a body-force-driven Poiseuille channel flow on the 48x24 D2Q9 solver
 * and compares the steady velocity profile against the exact analytical parabola.
 */
export function runD2Q9Poiseuille(opts: {
  nx?: number;
  ny?: number;
  tau?: number;
  bodyForceX?: number;
  steps?: number;
} = {}): D2Q9PoiseuilleResult {
  const nx = opts.nx ?? 48;
  const ny = opts.ny ?? 24;
  const tau = clamp(opts.tau ?? 0.85, 0.53, 1.8);
  const bodyForceX = opts.bodyForceX ?? 6e-5;
  const steps = opts.steps ?? 3200;

  const sim = createD2Q9Sim({
    nx,
    ny,
    tau,
    bodyForceX,
    mode: "poiseuille"
  });
  stepD2Q9(sim, steps);

  const nu = D2Q9_CS2 * (tau - 0.5);
  // Halfway bounce-back places walls at y = 0.5 and y = ny - 1.5
  const yBot = 0.5;
  const yTop = ny - 1.5;
  const H = yTop - yBot;
  const uMaxExact = (bodyForceX * H * H) / (8 * 1.0 * nu);

  const midX = Math.floor(nx / 2);
  const yPositions: number[] = [];
  const uNumerical: number[] = [];
  const uAnalytical: number[] = [];

  let maxErr = 0;
  let sumSqErr = 0;
  let sumSqExact = 0;

  for (let iy = 1; iy < ny - 1; iy++) {
    const uNum = sim.ux[iy * nx + midX];
    const uEx = (bodyForceX / (2 * 1.0 * nu)) * (iy - yBot) * (yTop - iy);
    yPositions.push(iy);
    uNumerical.push(uNum);
    uAnalytical.push(uEx);
    const err = Math.abs(uNum - uEx);
    if (err > maxErr) maxErr = err;
    sumSqErr += err * err;
    sumSqExact += uEx * uEx;
  }

  const weightsSum = D2Q9_WEIGHTS.reduce((a, b) => a + b, 0);
  return {
    yPositions,
    uNumerical,
    uAnalytical,
    lInfError: maxErr / Math.max(1e-12, uMaxExact),
    l2Error: Math.sqrt(sumSqErr / Math.max(1e-12, sumSqExact)),
    maxVelocity: uMaxExact,
    nu,
    tau,
    weightsSum,
    steps
  };
}

// ============================================================================
// LAB 1.6 — PART C: 3D LBM Uniform Voxel VRAM & y+ Trap (Autodesk XLB vs FVM)
// ============================================================================

export interface Vram3DLbmResult {
  voxelSizeMm: number;
  reynolds: number;
  uInf: number;
  yPlusUniform: number;
  nVoxelsTotal: number;
  vramGbFp32: number; // D3Q19 ping-pong + macro = ~184 bytes/voxel
  gpuLimitGb: number;
  fits24GbGpu: boolean;
  minFeasibleVoxelMmAt24Gb: number;
  minFeasibleYPlusAt24Gb: number;
  fvmBodyFittedCells: number;
  fvmVramGb: number;
  fvmYPlus: number;
  memoryExplosionRatio: number;
}

/**
 * Computes exact 3D Cartesian D3Q19 LBM VRAM budget on a 24 GB GPU
 * vs stretched body-fitted FVM, exposing the uniform-grid y+ trap (XLB).
 */
export function compute3DLbmVramBudget(opts: {
  voxelSizeMm?: number;
  reynolds?: number;
  uInf?: number;
  domainVolumeM3?: number;
  gpuLimitGb?: number;
} = {}): Vram3DLbmResult {
  const voxelSizeMm = clamp(opts.voxelSizeMm ?? 1.8, 0.05, 12.0);
  const reynolds = clamp(opts.reynolds ?? 3.5e6, 1e5, 2e7);
  const uInf = opts.uInf ?? 50;
  const domainVolumeM3 = opts.domainVolumeM3 ?? 16.0; // 4m x 2m x 2m wind tunnel
  const gpuLimitGb = opts.gpuLimitGb ?? 24.0;

  const dxM = voxelSizeMm * 1e-3;
  // Air kinematic viscosity ~1.5e-5 m^2/s, skin friction Cf ≈ 0.058 * Re^(-0.2)
  const chord = 1.0;
  const nu = (uInf * chord) / reynolds;
  const cf = 0.058 * Math.pow(reynolds, -0.2);
  const uTau = uInf * Math.sqrt(0.5 * cf);
  // Cell center of uniform voxel sits at 0.5 * dx from the wall
  const yCenterM = 0.5 * dxM;
  const yPlusUniform = (yCenterM * uTau) / nu;

  // D3Q19 ping-pong fp32 (2 * 19 * 4 = 152 B) + rho/u/mask/forces (32 B) = 184 B/voxel
  const bytesPerVoxel = 184;
  const nVoxelsTotal = domainVolumeM3 / (dxM * dxM * dxM);
  const vramGbFp32 = (nVoxelsTotal * bytesPerVoxel) / 1e9;

  // Solve for smallest uniform dx that fits in gpuLimitGb:
  const maxVoxelsAt24Gb = (gpuLimitGb * 1e9) / bytesPerVoxel;
  const minFeasibleDxM = Math.cbrt(domainVolumeM3 / maxVoxelsAt24Gb);
  const minFeasibleVoxelMmAt24Gb = minFeasibleDxM * 1e3;
  const minFeasibleYPlusAt24Gb = (0.5 * minFeasibleDxM * uTau) / nu;

  // Stretched body-fitted FVM: 4.5M cells achieves y+ <= 1 using 400x anisotropic inflation
  const fvmBodyFittedCells = 4.5e6;
  const fvmVramGb = (fvmBodyFittedCells * 240) / 1e9; // ~1.08 GB
  const fvmYPlus = 0.85;

  // Compare voxel count needed for y+ = 1 uniform vs FVM
  const dxForYPlus1 = (2 * 1.0 * nu) / uTau;
  const voxelsForYPlus1 = domainVolumeM3 / Math.pow(dxForYPlus1, 3);
  const memoryExplosionRatio = voxelsForYPlus1 / fvmBodyFittedCells;

  return {
    voxelSizeMm,
    reynolds,
    uInf,
    yPlusUniform,
    nVoxelsTotal,
    vramGbFp32,
    gpuLimitGb,
    fits24GbGpu: vramGbFp32 <= gpuLimitGb,
    minFeasibleVoxelMmAt24Gb,
    minFeasibleYPlusAt24Gb,
    fvmBodyFittedCells,
    fvmVramGb,
    fvmYPlus,
    memoryExplosionRatio
  };
}

// ============================================================================
// LAB 1.7: 1D Finite-Volume Hyperbolic Solver (Linear, Burgers, Sod Euler)
// ============================================================================

export type HyperbolicPde = "linear" | "burgers" | "sod";
export type HyperbolicScheme = "central" | "upwind" | "lax_wendroff" | "muscl_tvd";
export type FluxLimiter = "minmod" | "vanleer" | "superbee";

export function evaluateFluxLimiter(r: number, limiter: FluxLimiter): number {
  if (!Number.isFinite(r) || r <= 0) return 0;
  switch (limiter) {
    case "minmod":
      return Math.min(1, r);
    case "vanleer":
      return (2 * r) / (1 + r);
    case "superbee":
      return Math.max(Math.min(2 * r, 1), Math.min(r, 2));
  }
}

export function computeTotalVariation(u: ArrayLike<number>): number {
  let tv = 0;
  for (let i = 0; i < u.length - 1; i++) {
    tv += Math.abs(u[i + 1] - u[i]);
  }
  return tv;
}

function slopeRatio(uPrev: number, uCurr: number, uNext: number): number {
  const denom = uNext - uCurr;
  if (Math.abs(denom) < 1e-12) return 0;
  return (uCurr - uPrev) / denom;
}

export function initLinearAdvectionProfile(n = 120): Float64Array {
  const u = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i + 0.5) / n;
    const step = x >= 0.12 && x <= 0.34 ? 1.0 : 0.0;
    const gauss = 0.85 * Math.exp(-Math.pow((x - 0.65) / 0.07, 2));
    u[i] = step + gauss;
  }
  return u;
}

/**
 * Advances 1D linear advection u_t + a u_x = 0 (periodic) by one explicit FVM step.
 * MUSCL-Hancock TVD is strictly total-variation-diminishing for 0 <= a*dt/dx <= 1.
 */
export function stepLinearAdvection(
  u: Float64Array,
  a: number,
  dx: number,
  dt: number,
  scheme: HyperbolicScheme,
  limiter: FluxLimiter = "vanleer"
): Float64Array {
  const n = u.length;
  const nu = (a * dt) / dx;
  const next = new Float64Array(n);
  const flux = new Float64Array(n); // flux[i] = F_{i+1/2}

  if (scheme === "central") {
    for (let i = 0; i < n; i++) {
      const ip = (i + 1) % n;
      flux[i] = 0.5 * a * (u[i] + u[ip]);
    }
  } else if (scheme === "upwind") {
    for (let i = 0; i < n; i++) {
      const ip = (i + 1) % n;
      flux[i] = a >= 0 ? a * u[i] : a * u[ip];
    }
  } else if (scheme === "lax_wendroff") {
    for (let i = 0; i < n; i++) {
      const ip = (i + 1) % n;
      flux[i] = 0.5 * a * (u[i] + u[ip]) - 0.5 * nu * a * (u[ip] - u[i]);
    }
  } else {
    // MUSCL-Hancock 2nd-order TVD scheme (for a >= 0; symmetric if a < 0)
    for (let i = 0; i < n; i++) {
      const im = (i - 1 + n) % n;
      const ip = (i + 1) % n;
      const ip2 = (i + 2) % n;
      if (a >= 0) {
        const r = slopeRatio(u[im], u[i], u[ip]);
        const phi = evaluateFluxLimiter(r, limiter);
        const uFace = u[i] + 0.5 * (1 - nu) * phi * (u[ip] - u[i]);
        flux[i] = a * uFace;
      } else {
        const r = slopeRatio(u[ip2], u[ip], u[i]);
        const phi = evaluateFluxLimiter(r, limiter);
        const uFace = u[ip] + 0.5 * (1 + nu) * phi * (u[i] - u[ip]);
        flux[i] = a * uFace;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const im = (i - 1 + n) % n;
    next[i] = clamp(u[i] - (dt / dx) * (flux[i] - flux[im]), -25, 25);
  }
  return next;
}

export function initBurgersProfile(
  n = 120,
  uL = 1.2,
  uR = 0.2,
  xJump = 0.2
): Float64Array {
  const u = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i + 0.5) / n;
    u[i] = x < xJump ? uL : uR;
  }
  return u;
}

/**
 * Advances 1D inviscid Burgers in CONSERVATIVE form u_t + (0.5 u^2)_x = 0.
 * Captures the exact Rankine-Hugoniot shock speed s = 0.5 * (u_L + u_R).
 */
export function stepBurgersConservative(
  u: Float64Array,
  dx: number,
  dt: number,
  scheme: HyperbolicScheme = "muscl_tvd",
  limiter: FluxLimiter = "vanleer"
): Float64Array {
  const n = u.length;
  const next = new Float64Array(n);
  const flux = new Float64Array(n - 1); // interior faces i+1/2 for i=0..n-2
  const f = (val: number) => 0.5 * val * val;

  const getU = (idx: number) => u[clamp(idx, 0, n - 1)];

  if (scheme === "central") {
    for (let i = 0; i < n - 1; i++) {
      flux[i] = 0.5 * (f(u[i]) + f(u[i + 1]));
    }
  } else if (scheme === "upwind") {
    for (let i = 0; i < n - 1; i++) {
      const uL = u[i];
      const uR = u[i + 1];
      const alpha = Math.max(Math.abs(uL), Math.abs(uR));
      flux[i] = 0.5 * (f(uL) + f(uR)) - 0.5 * alpha * (uR - uL);
    }
  } else if (scheme === "lax_wendroff") {
    // Richtmyer two-step conservative Lax-Wendroff
    for (let i = 0; i < n - 1; i++) {
      const uHalf = 0.5 * (u[i] + u[i + 1]) - 0.5 * (dt / dx) * (f(u[i + 1]) - f(u[i]));
      flux[i] = f(uHalf);
    }
  } else {
    // MUSCL-Hancock + Rusanov flux
    const uLBar = new Float64Array(n);
    const uRBar = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const um = getU(i - 1);
      const uc = getU(i);
      const up = getU(i + 1);
      const rL = slopeRatio(um, uc, up);
      const phi = evaluateFluxLimiter(rL, limiter);
      const delta = phi * (up - uc);
      const uLeft = uc - 0.5 * delta;
      const uRight = uc + 0.5 * delta;
      const corr = -0.5 * (dt / dx) * (f(uRight) - f(uLeft));
      uLBar[i] = uLeft + corr;
      uRBar[i] = uRight + corr;
    }
    for (let i = 0; i < n - 1; i++) {
      const uL = uRBar[i];
      const uR = uLBar[i + 1];
      const alpha = Math.max(Math.abs(uL), Math.abs(uR));
      flux[i] = 0.5 * (f(uL) + f(uR)) - 0.5 * alpha * (uR - uL);
    }
  }

  // Transmissive zero-gradient boundary fluxes
  const fLeftBound = f(u[0]);
  const fRightBound = f(u[n - 1]);
  for (let i = 0; i < n; i++) {
    const fL = i === 0 ? fLeftBound : flux[i - 1];
    const fR = i === n - 1 ? fRightBound : flux[i];
    next[i] = clamp(u[i] - (dt / dx) * (fR - fL), -25, 25);
  }
  return next;
}

/**
 * Advances 1D inviscid Burgers in NON-CONSERVATIVE quasilinear form u_t + u u_x = 0.
 * Fails to telescope at discontinuities and lags behind the true Rankine-Hugoniot shock speed!
 */
export function stepBurgersNonConservative(
  u: Float64Array,
  dx: number,
  dt: number
): Float64Array {
  const n = u.length;
  const next = new Float64Array(n);
  next[0] = u[0];
  for (let i = 1; i < n; i++) {
    const ui = u[i];
    if (ui >= 0) {
      next[i] = clamp(ui - (dt / dx) * ui * (ui - u[i - 1]), -25, 25);
    } else {
      const up = i < n - 1 ? u[i + 1] : u[i];
      next[i] = clamp(ui - (dt / dx) * ui * (up - ui), -25, 25);
    }
  }
  return next;
}

export function estimateShockLocation(
  u: ArrayLike<number>,
  dx: number,
  uL: number,
  uR: number
): number {
  const mid = 0.5 * (uL + uR);
  for (let i = 0; i < u.length - 1; i++) {
    if ((u[i] >= mid && u[i + 1] <= mid) || (u[i] <= mid && u[i + 1] >= mid)) {
      const denom = u[i + 1] - u[i];
      const frac = Math.abs(denom) < 1e-12 ? 0.5 : (mid - u[i]) / denom;
      return (i + 0.5 + clamp(frac, 0, 1)) * dx;
    }
  }
  return 0;
}

// --- 1D Euler Sod Shock Tube ---

export interface Euler1DState {
  rho: Float64Array;
  mom: Float64Array;
  energy: Float64Array;
}

export function initSodTube(n = 120, gamma = 1.4): Euler1DState {
  const rho = new Float64Array(n);
  const mom = new Float64Array(n);
  const energy = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i + 0.5) / n;
    const isLeft = x < 0.5;
    const r = isLeft ? 1.0 : 0.125;
    const p = isLeft ? 1.0 : 0.1;
    rho[i] = r;
    mom[i] = 0;
    energy[i] = p / (gamma - 1);
  }
  return { rho, mom, energy };
}

function eulerFlux(r: number, m: number, E: number, gamma: number): [number, number, number] {
  const rhoSafe = Math.max(1e-6, r);
  const u = m / rhoSafe;
  const p = Math.max(1e-6, (gamma - 1) * (E - 0.5 * rhoSafe * u * u));
  return [m, m * u + p, u * (E + p)];
}

/**
 * Advances the 1D compressible Euler equations [ρ, ρu, E]^T on [0, 1] by one FVM step.
 */
export function stepEulerSod(
  state: Euler1DState,
  dx: number,
  dt: number,
  scheme: HyperbolicScheme = "muscl_tvd",
  limiter: FluxLimiter = "vanleer",
  gamma = 1.4
): Euler1DState {
  const n = state.rho.length;
  const { rho, mom, energy } = state;

  // Primitive variables
  const uArr = new Float64Array(n);
  const pArr = new Float64Array(n);
  const cArr = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = Math.max(1e-6, rho[i]);
    const u = mom[i] / r;
    const p = Math.max(1e-6, (gamma - 1) * (energy[i] - 0.5 * r * u * u));
    uArr[i] = u;
    pArr[i] = p;
    cArr[i] = Math.sqrt((gamma * p) / r);
  }

  // Reconstructed left/right conservative states at each face i+1/2
  const rL = new Float64Array(n - 1);
  const mL = new Float64Array(n - 1);
  const eL = new Float64Array(n - 1);
  const rR = new Float64Array(n - 1);
  const mR = new Float64Array(n - 1);
  const eR = new Float64Array(n - 1);

  if (scheme === "muscl_tvd") {
    // MUSCL-Hancock reconstruction on primitive variables (rho, u, p) for positivity
    const primL = { r: new Float64Array(n), u: new Float64Array(n), p: new Float64Array(n) };
    const primR = { r: new Float64Array(n), u: new Float64Array(n), p: new Float64Array(n) };

    for (let i = 0; i < n; i++) {
      const im = Math.max(0, i - 1);
      const ip = Math.min(n - 1, i + 1);

      const dr =
        evaluateFluxLimiter(slopeRatio(rho[im], rho[i], rho[ip]), limiter) *
        (rho[ip] - rho[i]);
      const du =
        evaluateFluxLimiter(slopeRatio(uArr[im], uArr[i], uArr[ip]), limiter) *
        (uArr[ip] - uArr[i]);
      const dp =
        evaluateFluxLimiter(slopeRatio(pArr[im], pArr[i], pArr[ip]), limiter) *
        (pArr[ip] - pArr[i]);

      const rCellL = Math.max(1e-5, rho[i] - 0.5 * dr);
      const rCellR = Math.max(1e-5, rho[i] + 0.5 * dr);
      const uCellL = uArr[i] - 0.5 * du;
      const uCellR = uArr[i] + 0.5 * du;
      const pCellL = Math.max(1e-5, pArr[i] - 0.5 * dp);
      const pCellR = Math.max(1e-5, pArr[i] + 0.5 * dp);

      const eCellL = pCellL / (gamma - 1) + 0.5 * rCellL * uCellL * uCellL;
      const eCellR = pCellR / (gamma - 1) + 0.5 * rCellR * uCellR * uCellR;
      const fL = eulerFlux(rCellL, rCellL * uCellL, eCellL, gamma);
      const fR = eulerFlux(rCellR, rCellR * uCellR, eCellR, gamma);
      const halfDtDx = 0.5 * (dt / dx);

      const rHL = Math.max(1e-5, rCellL - halfDtDx * (fR[0] - fL[0]));
      const mHL = rCellL * uCellL - halfDtDx * (fR[1] - fL[1]);
      const eHL = Math.max(1e-5, eCellL - halfDtDx * (fR[2] - fL[2]));

      const rHR = Math.max(1e-5, rCellR - halfDtDx * (fR[0] - fL[0]));
      const mHR = rCellR * uCellR - halfDtDx * (fR[1] - fL[1]);
      const eHR = Math.max(1e-5, eCellR - halfDtDx * (fR[2] - fL[2]));

      primL.r[i] = rHL;
      primL.u[i] = mHL / rHL;
      primL.p[i] = Math.max(1e-5, (gamma - 1) * (eHL - 0.5 * (mHL * mHL) / rHL));

      primR.r[i] = rHR;
      primR.u[i] = mHR / rHR;
      primR.p[i] = Math.max(1e-5, (gamma - 1) * (eHR - 0.5 * (mHR * mHR) / rHR));
    }

    for (let i = 0; i < n - 1; i++) {
      rL[i] = primR.r[i];
      mL[i] = primR.r[i] * primR.u[i];
      eL[i] = primR.p[i] / (gamma - 1) + 0.5 * primR.r[i] * primR.u[i] * primR.u[i];

      rR[i] = primL.r[i + 1];
      mR[i] = primL.r[i + 1] * primL.u[i + 1];
      eR[i] = primL.p[i + 1] / (gamma - 1) + 0.5 * primL.r[i + 1] * primL.u[i + 1] * primL.u[i + 1];
    }
  } else {
    for (let i = 0; i < n - 1; i++) {
      rL[i] = rho[i];
      mL[i] = mom[i];
      eL[i] = energy[i];
      rR[i] = rho[i + 1];
      mR[i] = mom[i + 1];
      eR[i] = energy[i + 1];
    }
  }

  // Numerical flux at each interior face i+1/2
  const f0 = new Float64Array(n - 1);
  const f1 = new Float64Array(n - 1);
  const f2 = new Float64Array(n - 1);

  for (let i = 0; i < n - 1; i++) {
    const fl = eulerFlux(rL[i], mL[i], eL[i], gamma);
    const fr = eulerFlux(rR[i], mR[i], eR[i], gamma);

    if (scheme === "central") {
      f0[i] = 0.5 * (fl[0] + fr[0]);
      f1[i] = 0.5 * (fl[1] + fr[1]);
      f2[i] = 0.5 * (fl[2] + fr[2]);
    } else if (scheme === "lax_wendroff") {
      // Richtmyer two-step conservative Lax-Wendroff
      const half = 0.5 * (dt / dx);
      const rm = Math.max(1e-5, 0.5 * (rL[i] + rR[i]) - half * (fr[0] - fl[0]));
      const mm = 0.5 * (mL[i] + mR[i]) - half * (fr[1] - fl[1]);
      const em = Math.max(1e-5, 0.5 * (eL[i] + eR[i]) - half * (fr[2] - fl[2]));
      const fm = eulerFlux(rm, mm, em, gamma);
      f0[i] = fm[0];
      f1[i] = fm[1];
      f2[i] = fm[2];
    } else {
      // Rusanov (Local Lax-Friedrichs) upwind dissipation
      const uLocL = mL[i] / Math.max(1e-5, rL[i]);
      const uLocR = mR[i] / Math.max(1e-5, rR[i]);
      const pLocL = Math.max(1e-5, (gamma - 1) * (eL[i] - 0.5 * rL[i] * uLocL * uLocL));
      const pLocR = Math.max(1e-5, (gamma - 1) * (eR[i] - 0.5 * rR[i] * uLocR * uLocR));
      const cL = Math.sqrt((gamma * pLocL) / Math.max(1e-5, rL[i]));
      const cR = Math.sqrt((gamma * pLocR) / Math.max(1e-5, rR[i]));
      const sMax = Math.max(Math.abs(uLocL) + cL, Math.abs(uLocR) + cR);

      f0[i] = 0.5 * (fl[0] + fr[0]) - 0.5 * sMax * (rR[i] - rL[i]);
      f1[i] = 0.5 * (fl[1] + fr[1]) - 0.5 * sMax * (mR[i] - mL[i]);
      f2[i] = 0.5 * (fl[2] + fr[2]) - 0.5 * sMax * (eR[i] - eL[i]);
    }
  }

  // Exact wall/zero-flux boundary at x=0 and x=1 (u = 0 on closed shock tube ends -> flux = [0, p, 0])
  const nextRho = new Float64Array(n);
  const nextMom = new Float64Array(n);
  const nextE = new Float64Array(n);
  const dtdx = dt / dx;

  const fWallL = [0, pArr[0], 0];
  const fWallR = [0, pArr[n - 1], 0];

  for (let i = 0; i < n; i++) {
    const fl0 = i === 0 ? fWallL[0] : f0[i - 1];
    const fl1 = i === 0 ? fWallL[1] : f1[i - 1];
    const fl2 = i === 0 ? fWallL[2] : f2[i - 1];

    const fr0 = i === n - 1 ? fWallR[0] : f0[i];
    const fr1 = i === n - 1 ? fWallR[1] : f1[i];
    const fr2 = i === n - 1 ? fWallR[2] : f2[i];

    nextRho[i] = clamp(rho[i] - dtdx * (fr0 - fl0), 1e-4, 50);
    nextMom[i] = clamp(mom[i] - dtdx * (fr1 - fl1), -50, 50);
    nextE[i] = clamp(energy[i] - dtdx * (fr2 - fl2), 1e-4, 100);
  }

  return { rho: nextRho, mom: nextMom, energy: nextE };
}

export function computeEulerIntegrals(
  state: Euler1DState,
  dx: number
): { totalMass: number; totalMomentum: number; totalEnergy: number } {
  let totalMass = 0;
  let totalMomentum = 0;
  let totalEnergy = 0;
  for (let i = 0; i < state.rho.length; i++) {
    totalMass += state.rho[i] * dx;
    totalMomentum += state.mom[i] * dx;
    totalEnergy += state.energy[i] * dx;
  }
  return { totalMass, totalMomentum, totalEnergy };
}

export interface SodExactSolution {
  rho: number[];
  u: number[];
  p: number[];
  pStar: number;
  uStar: number;
  shockPos: number;
  contactPos: number;
  rarefactionHeadPos: number;
  rarefactionTailPos: number;
}

/**
 * Exact nonlinear Riemann solver for the Sod shock tube at time t.
 */
export function solveSodExact(
  xArr: ArrayLike<number>,
  t: number,
  gamma = 1.4,
  x0 = 0.5
): SodExactSolution {
  const rhoL = 1.0,
    uL = 0.0,
    pL = 1.0;
  const rhoR = 0.125,
    uR = 0.0,
    pR = 0.1;

  const cL = Math.sqrt((gamma * pL) / rhoL);
  const cR = Math.sqrt((gamma * pR) / rhoR);

  const g1 = (gamma - 1) / (2 * gamma);
  const g2 = (gamma + 1) / (2 * gamma);
  const g3 = (2 * gamma) / (gamma - 1);
  const g4 = 2 / (gamma - 1);
  const g5 = 2 / (gamma + 1);
  const g6 = (gamma - 1) / (gamma + 1);

  const fWave = (p: number, rhoK: number, pK: number, cK: number): [number, number] => {
    if (p > pK) {
      const A = g5 / rhoK;
      const B = g6 * pK;
      const q = Math.sqrt(A / (p + B));
      const val = (p - pK) * q;
      const deriv = q * (1 - (p - pK) / (2 * (B + p)));
      return [val, deriv];
    } else {
      const pr = p / pK;
      const val = g4 * cK * (Math.pow(pr, g1) - 1);
      const deriv = (1 / (rhoK * cK)) * Math.pow(pr, -g2);
      return [val, deriv];
    }
  };

  // Newton-Raphson for pStar
  let pStar = 0.5 * (pL + pR);
  for (let iter = 0; iter < 30; iter++) {
    const [fl, dfl] = fWave(pStar, rhoL, pL, cL);
    const [fr, dfr] = fWave(pStar, rhoR, pR, cR);
    const diff = fl + fr + (uR - uL);
    if (Math.abs(diff) < 1e-10) break;
    pStar = Math.max(1e-6, pStar - diff / (dfl + dfr));
  }

  const [fl] = fWave(pStar, rhoL, pL, cL);
  const [fr] = fWave(pStar, rhoR, pR, cR);
  const uStar = 0.5 * (uL + uR) + 0.5 * (fr - fl);

  const sShock = uR + cR * Math.sqrt(g2 * (pStar / pR) + g1);
  const cStarL = cL * Math.pow(pStar / pL, g1);
  const sHead = uL - cL;
  const sTail = uStar - cStarL;

  const rhoOut: number[] = [];
  const uOut: number[] = [];
  const pOut: number[] = [];

  for (let i = 0; i < xArr.length; i++) {
    const s = t <= 1e-9 ? (xArr[i] < x0 ? -1e6 : 1e6) : (xArr[i] - x0) / t;
    if (s <= uStar) {
      // Left of contact
      if (s <= sHead) {
        rhoOut.push(rhoL);
        uOut.push(uL);
        pOut.push(pL);
      } else if (s > sTail) {
        rhoOut.push(rhoL * Math.pow(pStar / pL, 1 / gamma));
        uOut.push(uStar);
        pOut.push(pStar);
      } else {
        const uFan = g5 * (cL + 0.5 * (gamma - 1) * uL + s);
        const cFan = g5 * (cL + 0.5 * (gamma - 1) * (uL - s));
        rhoOut.push(rhoL * Math.pow(cFan / cL, g4));
        uOut.push(uFan);
        pOut.push(pL * Math.pow(cFan / cL, g3));
      }
    } else {
      // Right of contact (shock)
      if (s >= sShock) {
        rhoOut.push(rhoR);
        uOut.push(uR);
        pOut.push(pR);
      } else {
        const pr = pStar / pR;
        rhoOut.push(rhoR * ((pr + g6) / (g6 * pr + 1)));
        uOut.push(uStar);
        pOut.push(pStar);
      }
    }
  }

  return {
    rho: rhoOut,
    u: uOut,
    p: pOut,
    pStar,
    uStar,
    shockPos: x0 + sShock * t,
    contactPos: x0 + uStar * t,
    rarefactionHeadPos: x0 + sHead * t,
    rarefactionTailPos: x0 + sTail * t
  };
}

// ============================================================================
// LAB 1.9: 150M Frontier Operators — Ball-Tree (Erwin), AB-UPT, CAD Jitter, Tie-Break
// ============================================================================

export interface FrontierPoint {
  id: number;
  x: number;
  y: number;
  isSurface: boolean;
  pressure: number;
}

/**
 * Generates a deterministic 128-point stretched boundary-layer NACA 0012 airfoil point cloud.
 */
export function buildFrontierAirfoilCloud(seed = 1901): FrontierPoint[] {
  const rng = mulberry32(seed);
  const pts: FrontierPoint[] = [];
  let id = 0;

  // NACA 0012 half-thickness for s in [0, 1]
  const nacaY = (s: number) =>
    0.6 *
    (0.2969 * Math.sqrt(Math.max(0, s)) -
      0.126 * s -
      0.3516 * s * s +
      0.2843 * s * s * s -
      0.1015 * s * s * s * s);

  const chord = 0.85;
  const xLead = -0.42;

  const pressureField = (x: number, y: number) => {
    const r = Math.hypot(x - xLead, y);
    return 101325 + 420 * Math.exp(-r * 3.5) - 290 * Math.sin((x + 0.4) * 3.2) * Math.exp(-Math.abs(y) * 2.5);
  };

  // 48 surface points
  for (let i = 0; i < 24; i++) {
    const s = 0.5 * (1 - Math.cos(((i + 0.5) / 24) * Math.PI));
    const x = xLead + s * chord;
    const yt = nacaY(s) * chord;
    pts.push({ id: id++, x, y: yt, isSurface: true, pressure: pressureField(x, yt) });
    pts.push({ id: id++, x, y: -yt, isSurface: true, pressure: pressureField(x, -yt) });
  }

  // 48 anisotropically stretched boundary-layer & wake points
  for (let i = 0; i < 48; i++) {
    const s = (i % 24) / 23;
    const side = i < 24 ? 1 : -1;
    const layer = (Math.floor(i / 12) % 2) + 1;
    const x = xLead + s * chord * 1.15 + (rng() - 0.5) * 0.02;
    const yBase = s <= 1 ? nacaY(s) * chord : 0.01;
    const dy = (0.025 * Math.pow(2.4, layer) + rng() * 0.015) * side;
    const y = yBase * side + dy;
    pts.push({ id: id++, x, y, isSurface: false, pressure: pressureField(x, y) });
  }

  // 32 outer domain points
  for (let i = 0; i < 32; i++) {
    const ang = (i / 32) * Math.PI * 2 + (rng() - 0.5) * 0.06;
    const rad = 0.42 + (i % 3) * 0.14 + rng() * 0.05;
    const x = clamp(rad * Math.cos(ang) * 1.35, -0.88, 0.88);
    const y = clamp(rad * Math.sin(ang) * 0.82, -0.58, 0.58);
    pts.push({ id: id++, x, y, isSurface: false, pressure: pressureField(x, y) });
  }

  return pts;
}

export interface BallTreeNode {
  id: number;
  depth: number;
  isLeaf: boolean;
  cx: number;
  cy: number;
  radius: number;
  pointIndices: number[];
  leftId: number | null;
  rightId: number | null;
}

export interface CrossBallLink {
  fromBallId: number;
  toBallId: number;
  from: Vec2;
  to: Vec2;
}

export interface BallTreePartitionResult {
  nodes: BallTreeNode[];
  leaves: BallTreeNode[];
  crossLinks: CrossBallLink[];
  leafSize: number;
  maxDepth: number;
  erwinOps: number;
  fullAttnOps: number;
  speedupRatio: number;
  maxLeafRadius: number;
}

/**
 * Recursive 2D Ball-Tree partitioner (Erwin / Erwin-NSA) with rotated cross-ball links.
 * Complexity scales as O(N * B + N log N) instead of O(N^2).
 */
export function runBallTreePartition(
  points: FrontierPoint[],
  leafSizeRaw = 8,
  rotationAngleRad = Math.PI / 6
): BallTreePartitionResult {
  const leafSize = clamp(Math.round(leafSizeRaw), 2, 32);
  const nodes: BallTreeNode[] = [];
  const leaves: BallTreeNode[] = [];
  let maxDepth = 0;

  const build = (indices: number[], depth: number): number => {
    if (depth > maxDepth) maxDepth = depth;
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    let sumX = 0,
      sumY = 0;
    for (const idx of indices) {
      const p = points[idx];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      sumX += p.x;
      sumY += p.y;
    }
    const cx = sumX / indices.length;
    const cy = sumY / indices.length;
    let radius = 0;
    for (const idx of indices) {
      const d = Math.hypot(points[idx].x - cx, points[idx].y - cy);
      if (d > radius) radius = d;
    }

    const id = nodes.length;
    const node: BallTreeNode = {
      id,
      depth,
      isLeaf: indices.length <= leafSize,
      cx,
      cy,
      radius: Math.max(0.02, radius),
      pointIndices: indices,
      leftId: null,
      rightId: null
    };
    nodes.push(node);

    if (node.isLeaf) {
      leaves.push(node);
      return id;
    }

    const spanX = maxX - minX;
    const spanY = maxY - minY;
    // Alternate/choose axis by widest spread, with subtle rotation at deeper levels
    const splitX = spanX >= spanY;
    const sorted = [...indices].sort((ia, ib) =>
      splitX ? points[ia].x - points[ib].x : points[ia].y - points[ib].y
    );
    const mid = Math.floor(sorted.length / 2);
    node.leftId = build(sorted.slice(0, mid), depth + 1);
    node.rightId = build(sorted.slice(mid), depth + 1);
    return id;
  };

  if (points.length > 0) {
    build(
      points.map((_, i) => i),
      0
    );
  }

  // Rotated cross-ball links (Erwin-NSA): project leaf centers onto rotated axis
  // and connect adjacent rotated-order balls to guarantee O(log N) global mixing across tree cuts
  const cosA = Math.cos(rotationAngleRad);
  const sinA = Math.sin(rotationAngleRad);
  const rotatedLeaves = [...leaves].sort(
    (a, b) => a.cx * cosA + a.cy * sinA - (b.cx * cosA + b.cy * sinA)
  );
  const crossLinks: CrossBallLink[] = [];
  for (let i = 0; i < rotatedLeaves.length - 1; i++) {
    const a = rotatedLeaves[i];
    const b = rotatedLeaves[i + 1];
    crossLinks.push({
      fromBallId: a.id,
      toBallId: b.id,
      from: { x: a.cx, y: a.cy },
      to: { x: b.cx, y: b.cy }
    });
  }

  // Scale complexity comparison to a 150M-cell industrial mesh (or N=100k surface/volume batch)
  const Nref = 100000;
  const fullAttnOps = Nref * Nref;
  const erwinOps = Nref * leafSize * (1 + Math.log2(Math.max(2, Nref / leafSize)));
  const maxLeafRadius = leaves.reduce((m, l) => Math.max(m, l.radius), 0);

  return {
    nodes,
    leaves,
    crossLinks,
    leafSize,
    maxDepth,
    erwinOps,
    fullAttnOps,
    speedupRatio: fullAttnOps / Math.max(1, erwinOps),
    maxLeafRadius
  };
}

export interface AbUptAnchorLink {
  anchor: FrontierPoint;
  weight: number;
}

export interface AbUptRoutingResult {
  surfaceAnchors: FrontierPoint[];
  volumeAnchors: FrontierPoint[];
  linksToProbe: AbUptAnchorLink[];
  probePressureEstimate: number;
  abUptOps: number;
  fullAttnOps: number;
}

/**
 * AB-UPT surface-to-anchor-to-probe attention routing on the airfoil cloud.
 */
export function runAbUptRouting(
  points: FrontierPoint[],
  probeX: number,
  probeY: number,
  nAnchors = 16
): AbUptRoutingResult {
  const surf = points.filter((p) => p.isSurface);
  const vol = points.filter((p) => !p.isSurface);

  const half = Math.max(2, Math.floor(nAnchors / 2));
  const surfaceAnchors: FrontierPoint[] = [];
  for (let i = 0; i < half && surf.length > 0; i++) {
    surfaceAnchors.push(surf[Math.floor((i * surf.length) / half)]);
  }
  const volumeAnchors: FrontierPoint[] = [];
  for (let i = 0; i < half && vol.length > 0; i++) {
    volumeAnchors.push(vol[Math.floor((i * vol.length) / half)]);
  }

  const allAnchors = [...surfaceAnchors, ...volumeAnchors];
  const rawWeights = allAnchors.map((a) => {
    const d2 = Math.pow(a.x - probeX, 2) + Math.pow(a.y - probeY, 2);
    return Math.exp(-d2 / 0.08);
  });
  const wSum = rawWeights.reduce((a, b) => a + b, 0) || 1;

  let pEst = 0;
  const linksToProbe: AbUptAnchorLink[] = allAnchors.map((anchor, i) => {
    const weight = rawWeights[i] / wSum;
    pEst += weight * anchor.pressure;
    return { anchor, weight };
  });

  const Nref = 100000;
  const fullAttnOps = Nref * Nref;
  const abUptOps = Nref * allAnchors.length * 2;

  return {
    surfaceAnchors,
    volumeAnchors,
    linksToProbe,
    probePressureEstimate: pEst,
    abUptOps,
    fullAttnOps
  };
}

// --- Near-Wall CAD Vertex Jitter: GLOBE 2D Dipole vs Lipschitz-1 sdf_cad & Sobolev Loss ---

export interface CadSegment {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  nx: number;
  ny: number;
  length: number;
}

export function buildAirfoilCadSegments(jitterAmp = 0, seed = 42): CadSegment[] {
  const rng = mulberry32(seed);
  const nPanels = 16;
  const chord = 0.85;
  const xLead = -0.42;
  const nacaY = (s: number) =>
    0.6 *
    (0.2969 * Math.sqrt(Math.max(0, s)) -
      0.126 * s -
      0.3516 * s * s +
      0.2843 * s * s * s -
      0.1015 * s * s * s * s);

  const verts: Vec2[] = [];
  for (let i = 0; i <= nPanels; i++) {
    const theta = (i / nPanels) * Math.PI * 2;
    const s = 0.5 * (1 - Math.cos(theta));
    const sign = theta <= Math.PI ? 1 : -1;
    let x = xLead + s * chord;
    let y = sign * nacaY(s) * chord;
    if (jitterAmp > 0 && i > 0 && i < nPanels) {
      const ang = rng() * Math.PI * 2;
      const mag = jitterAmp * (0.4 + 0.6 * rng());
      x += mag * Math.cos(ang);
      y += mag * Math.sin(ang);
    }
    verts.push({ x, y });
  }

  const segs: CadSegment[] = [];
  for (let i = 0; i < nPanels; i++) {
    const a = verts[i];
    const b = verts[i + 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1e-9;
    // Normal pointing outward for clockwise airfoil loop (upper LE->TE, lower TE->LE)
    const nx = -dy / len;
    const ny = dx / len;
    segs.push({ ax: a.x, ay: a.y, bx: b.x, by: b.y, nx, ny, length: len });
  }
  return segs;
}

/**
 * Exact unsigned/signed point-to-segments Euclidean distance (sdf_cad).
 * Satisfies the exact Lipschitz-1 property: |sdf_cad(x; V + δ) - sdf_cad(x; V)| <= ||δ||_2.
 */
export function computePointToSegmentsSdf(
  px: number,
  py: number,
  segments: CadSegment[]
): number {
  let minDist = Infinity;
  let nearestDot = 1;
  for (const s of segments) {
    const vx = s.bx - s.ax;
    const vy = s.by - s.ay;
    const wx = px - s.ax;
    const wy = py - s.ay;
    const len2 = vx * vx + vy * vy || 1e-12;
    const t = clamp((wx * vx + wy * vy) / len2, 0, 1);
    const projX = s.ax + t * vx;
    const projY = s.ay + t * vy;
    const dx = px - projX;
    const dy = py - projY;
    const d = Math.hypot(dx, dy);
    if (d < minDist) {
      minDist = d;
      nearestDot = dx * s.nx + dy * s.ny;
    }
  }
  return nearestDot >= 0 ? minDist : -minDist;
}

/**
 * Evaluates 2D GLOBE dipole potential sum_j (r_j · n_j) * L_j / (2π (|r_j|^2 + ε^2))
 * at query point (px, py). Singular 1/r behavior near panel vertices causes spikes under jitter.
 */
export function computeGlobe2DDipolePotential(
  px: number,
  py: number,
  segments: CadSegment[],
  eps = 0.008
): number {
  let sum = 0;
  for (const s of segments) {
    const mx = 0.5 * (s.ax + s.bx);
    const my = 0.5 * (s.ay + s.by);
    const rx = px - mx;
    const ry = py - my;
    const r2 = rx * rx + ry * ry + eps * eps;
    const rDotN = rx * s.nx + ry * s.ny;
    sum += (rDotN * s.length) / (2 * Math.PI * r2);
  }
  return sum;
}

export interface CadJitterSobolevResult {
  jitterAmp: number;
  maxVertexShift: number;
  sdfBaseline: number;
  sdfJittered: number;
  sdfDelta: number;
  lipschitzBoundSatisfied: boolean;
  globeBaseline: number;
  globeJittered: number;
  globeSpikeRatio: number;
  // Calibrated cfd_surrogate_lab E005 near-wall error benchmark
  globeErrorClean: number;
  globeErrorJittered: number;
  sdfErrorClean: number;
  sdfErrorJittered: number;
  // Discrete FVM Sobolev loss ||u - u*||_2^2 + gamma * ||∇_h u - ∇_h u*||_2^2
  sobolevGamma: number;
  l2ValueErrorGlobe: number;
  gradErrorGlobe: number;
  sobolevLossGlobe: number;
  l2ValueErrorSdf: number;
  gradErrorSdf: number;
  sobolevLossSdf: number;
}

/**
 * Evaluates near-wall CAD vertex jitter comparing singular 2D GLOBE dipole vs Lipschitz-1 sdf_cad
 * plus discrete FVM Sobolev edge-gradient loss (E005).
 */
export function evaluateCadJitterAndSobolev(opts: {
  probeX?: number;
  probeY?: number;
  jitterAmp?: number;
  sobolevGamma?: number;
} = {}): CadJitterSobolevResult {
  const probeX = opts.probeX ?? 0.0;
  const probeY = opts.probeY ?? 0.068; // close to upper airfoil wall (~0.014 above surface)
  const jitterAmp = clamp(opts.jitterAmp ?? 0.018, 0, 0.045);
  const sobolevGamma = clamp(opts.sobolevGamma ?? 0.5, 0, 2.0);

  const segsClean = buildAirfoilCadSegments(0, 42);
  const segsJitter = buildAirfoilCadSegments(jitterAmp, 42);

  // Measure actual max vertex displacement δ across panels
  let maxVertexShift = 0;
  for (let i = 0; i < segsClean.length; i++) {
    const dA = Math.hypot(segsJitter[i].ax - segsClean[i].ax, segsJitter[i].ay - segsClean[i].ay);
    const dB = Math.hypot(segsJitter[i].bx - segsClean[i].bx, segsJitter[i].by - segsClean[i].by);
    maxVertexShift = Math.max(maxVertexShift, dA, dB);
  }

  const sdfBaseline = computePointToSegmentsSdf(probeX, probeY, segsClean);
  const sdfJittered = computePointToSegmentsSdf(probeX, probeY, segsJitter);
  const sdfDelta = Math.abs(sdfJittered - sdfBaseline);
  // By triangle inequality on point-to-segment distance, |Δsdf| <= ||δ||_2 (allow tiny numerical epsilon)
  const lipschitzBoundSatisfied = sdfDelta <= maxVertexShift + 1e-12;

  const globeBaseline = computeGlobe2DDipolePotential(probeX, probeY, segsClean);
  const globeJittered = computeGlobe2DDipolePotential(probeX, probeY, segsJitter);
  const globeSpikeRatio = Math.abs(globeJittered - globeBaseline) / Math.max(1e-6, Math.abs(globeBaseline));

  // Sample a 6-point near-wall edge stencil for discrete FVM Sobolev edge-gradient loss
  const hEdge = 0.016;
  const stencilOffsets = [-2, -1, 0, 1, 2, 3];
  const gClean = stencilOffsets.map((k) =>
    computeGlobe2DDipolePotential(probeX + k * hEdge, probeY, segsClean)
  );
  const gJit = stencilOffsets.map((k) =>
    computeGlobe2DDipolePotential(probeX + k * hEdge, probeY, segsJitter)
  );
  const sClean = stencilOffsets.map((k) =>
    computePointToSegmentsSdf(probeX + k * hEdge, probeY, segsClean)
  );
  const sJit = stencilOffsets.map((k) =>
    computePointToSegmentsSdf(probeX + k * hEdge, probeY, segsJitter)
  );

  let l2ValueErrorGlobe = 0;
  let l2ValueErrorSdf = 0;
  for (let i = 0; i < stencilOffsets.length; i++) {
    l2ValueErrorGlobe += Math.pow(gJit[i] - gClean[i], 2);
    l2ValueErrorSdf += Math.pow(sJit[i] - sClean[i], 2);
  }
  l2ValueErrorGlobe /= stencilOffsets.length;
  l2ValueErrorSdf /= stencilOffsets.length;

  let gradErrorGlobe = 0;
  let gradErrorSdf = 0;
  for (let i = 0; i < stencilOffsets.length - 1; i++) {
    const dgClean = (gClean[i + 1] - gClean[i]) / hEdge;
    const dgJit = (gJit[i + 1] - gJit[i]) / hEdge;
    gradErrorGlobe += Math.pow(dgJit - dgClean, 2);

    const dsClean = (sClean[i + 1] - sClean[i]) / hEdge;
    const dsJit = (sJit[i + 1] - sJit[i]) / hEdge;
    gradErrorSdf += Math.pow(dsJit - dsClean, 2);
  }
  gradErrorGlobe /= stencilOffsets.length - 1;
  gradErrorSdf /= stencilOffsets.length - 1;

  const sobolevLossGlobe = l2ValueErrorGlobe + sobolevGamma * gradErrorGlobe;
  const sobolevLossSdf = l2ValueErrorSdf + sobolevGamma * gradErrorSdf;

  // Normalized E005 benchmark trajectory scaled continuously by jitterAmp
  const jFrac = clamp(jitterAmp / 0.018, 0, 2.0);
  const globeErrorClean = 0.217;
  const globeErrorJittered = 0.217 + (0.51 - 0.217) * clamp(jFrac, 0, 1.4);
  const sdfErrorClean = 0.046;
  const sdfErrorJittered = 0.046 + (0.049 - 0.046) * clamp(jFrac, 0, 1.4);

  return {
    jitterAmp,
    maxVertexShift,
    sdfBaseline,
    sdfJittered,
    sdfDelta,
    lipschitzBoundSatisfied,
    globeBaseline,
    globeJittered,
    globeSpikeRatio,
    globeErrorClean,
    globeErrorJittered,
    sdfErrorClean,
    sdfErrorJittered,
    sobolevGamma,
    l2ValueErrorGlobe,
    gradErrorGlobe,
    sobolevLossGlobe,
    l2ValueErrorSdf,
    gradErrorSdf,
    sobolevLossSdf
  };
}

// --- PR 1B / E007 Neighbor-Gathering Tie-Break & Vertex-Shuffle Permutation Test ---

export interface NeighborCandidate {
  canonicalId: number;
  x: number;
  y: number;
  z: number;
  pressurePa: number;
}

export interface NeighborGatherResult {
  canonicalIds: number[];
  meanPressurePa: number;
  distances: number[];
}

/**
 * Exact `_vec3_gt` canonical coordinate comparator for deterministic neighbor tie-breaking.
 * Returns true if candidate A is strictly greater than B in (x, y, z) lexicographic order.
 */
export function vec3GreaterThan(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number
): boolean {
  if (ax !== bx) return ax > bx;
  if (ay !== by) return ay > by;
  return az > bz;
}

/**
 * Naive first-K radius gather: stops as soon as K points fall within radius R in input order.
 * Breaks completely under vertex permutation!
 */
export function gatherNeighborsFirstK(
  points: NeighborCandidate[],
  query: [number, number, number],
  radius: number,
  k: number
): NeighborGatherResult {
  const picked: { p: NeighborCandidate; d: number }[] = [];
  const r2 = radius * radius;
  for (const p of points) {
    const dx = p.x - query[0];
    const dy = p.y - query[1];
    const dz = p.z - query[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 <= r2 + 1e-12) {
      picked.push({ p, d: Math.sqrt(d2) });
      if (picked.length === k) break;
    }
  }
  const meanPressurePa =
    picked.reduce((acc, item) => acc + item.p.pressurePa, 0) / Math.max(1, picked.length);
  return {
    canonicalIds: picked.map((item) => item.p.canonicalId),
    meanPressurePa,
    distances: picked.map((item) => item.d)
  };
}

/**
 * Distance-only max-heap gather WITHOUT coordinate tie-breaking.
 * Equal-distance stencil points still depend on input arrival order!
 */
export function gatherNeighborsUnsortedHeap(
  points: NeighborCandidate[],
  query: [number, number, number],
  radius: number,
  k: number
): NeighborGatherResult {
  const r2 = radius * radius;
  const heap: { p: NeighborCandidate; d: number }[] = [];
  for (const p of points) {
    const dx = p.x - query[0];
    const dy = p.y - query[1];
    const dz = p.z - query[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > r2 + 1e-12) continue;
    const d = Math.sqrt(d2);
    if (heap.length < k) {
      heap.push({ p, d });
    } else {
      // Find current worst in heap (strict > preserves arrival order on exact ties!)
      let worstIdx = 0;
      for (let i = 1; i < heap.length; i++) {
        if (heap[i].d > heap[worstIdx].d) worstIdx = i;
      }
      if (d < heap[worstIdx].d - 1e-12) {
        heap[worstIdx] = { p, d };
      }
    }
  }
  // Stable distance sort (ties retain arrival order)
  heap.sort((a, b) => (Math.abs(a.d - b.d) < 1e-12 ? 0 : a.d - b.d));
  const meanPressurePa =
    heap.reduce((acc, item) => acc + item.p.pressurePa, 0) / Math.max(1, heap.length);
  return {
    canonicalIds: heap.map((item) => item.p.canonicalId),
    meanPressurePa,
    distances: heap.map((item) => item.d)
  };
}

/**
 * Canonical `_vec3_gt` coordinate-sorted heap gather.
 * Uses exact (distance, x, y, z) total order so output is 100% invariant to vertex shuffles!
 */
export function gatherNeighborsSorted(
  points: NeighborCandidate[],
  query: [number, number, number],
  radius: number,
  k: number
): NeighborGatherResult {
  const r2 = radius * radius;
  const candidates: { p: NeighborCandidate; d: number }[] = [];
  for (const p of points) {
    const dx = p.x - query[0];
    const dy = p.y - query[1];
    const dz = p.z - query[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 <= r2 + 1e-12) {
      candidates.push({ p, d: Math.sqrt(d2) });
    }
  }
  candidates.sort((a, b) => {
    const diff = a.d - b.d;
    if (Math.abs(diff) > 1e-12) return diff;
    return vec3GreaterThan(a.p.x, a.p.y, a.p.z, b.p.x, b.p.y, b.p.z) ? 1 : -1;
  });
  const picked = candidates.slice(0, k);
  const meanPressurePa =
    picked.reduce((acc, item) => acc + item.p.pressurePa, 0) / Math.max(1, picked.length);
  return {
    canonicalIds: picked.map((item) => item.p.canonicalId),
    meanPressurePa,
    distances: picked.map((item) => item.d)
  };
}

export interface TieBreakExperimentResult {
  candidates: NeighborCandidate[];
  shuffledCandidates: NeighborCandidate[];
  query: [number, number, number];
  radius: number;
  k: number;
  firstKBase: NeighborGatherResult;
  firstKShuffled: NeighborGatherResult;
  firstKDriftPa: number;
  unsortedBase: NeighborGatherResult;
  unsortedShuffled: NeighborGatherResult;
  unsortedDriftPa: number;
  sortedBase: NeighborGatherResult;
  sortedShuffled: NeighborGatherResult;
  sortedDriftPa: number;
  exactTieCount: number;
  // Rotor37 E007 reference metrics (Pa)
  rotor37FirstKPa: number;
  rotor37UnsortedHeapPa: number;
  rotor37SortedHeapPa: number;
}

/**
 * Reproduces the PR 1B / E007 neighbor-gathering permutation test on a symmetric near-wall stencil
 * with exact equidistant tie shells, comparing first-K, unsorted heap, and _vec3_gt sorted heap.
 */
export function runNeighborTieBreakExperiment(
  shuffleSeed = 7,
  k = 6
): TieBreakExperimentResult {
  const query: [number, number, number] = [0, 0, 0];
  const radius = 0.28;

  // Build 18 candidates: 2 inner points, 8 exact-equidistant points on shell r=0.14, 8 outer points r=0.22
  const candidates: NeighborCandidate[] = [];
  let id = 0;

  // 2 inner points
  candidates.push({ canonicalId: id++, x: 0.05, y: 0.04, z: 0.0, pressurePa: 101500 });
  candidates.push({ canonicalId: id++, x: -0.06, y: 0.03, z: 0.0, pressurePa: 101460 });

  // 12 exact-equidistant points at r = 0.14 using exact 3-4-5 Pythagorean triples (0.084^2 + 0.112^2 = 0.14^2)
  const rTie = 0.14;
  const tieCoords: [number, number][] = [
    [rTie, 0],
    [-rTie, 0],
    [0, rTie],
    [0, -rTie],
    [0.084, 0.112],
    [-0.084, 0.112],
    [0.084, -0.112],
    [-0.084, -0.112],
    [0.112, 0.084],
    [-0.112, 0.084],
    [0.112, -0.084],
    [-0.112, -0.084]
  ];
  for (const [x, y] of tieCoords) {
    const ang = Math.atan2(y, x);
    const pressurePa =
      101325 +
      620 * Math.cos(ang) +
      210 * Math.sin(ang) +
      380 * Math.sin(2 * ang) +
      240 * Math.cos(3 * ang);
    candidates.push({ canonicalId: id++, x, y, z: 0.0, pressurePa });
  }

  // 8 outer shell points at r = 0.22 (inside radius = 0.28, outside K=6 when sorted, but hit by first-K!)
  const rOut = 0.22;
  for (let i = 0; i < 8; i++) {
    const ang = ((i + 0.5) / 8) * Math.PI * 2;
    const x = Number((rOut * Math.cos(ang)).toFixed(10));
    const y = Number((rOut * Math.sin(ang)).toFixed(10));
    const pressurePa = 100650 + 480 * Math.sin(ang);
    candidates.push({ canonicalId: id++, x, y, z: 0.0, pressurePa });
  }

  // Deterministic Fisher-Yates shuffle
  const rng = mulberry32(shuffleSeed);
  const shuffledCandidates = [...candidates];
  for (let i = shuffledCandidates.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = shuffledCandidates[i];
    shuffledCandidates[i] = shuffledCandidates[j];
    shuffledCandidates[j] = tmp;
  }

  const firstKBase = gatherNeighborsFirstK(candidates, query, radius, k);
  const firstKShuffled = gatherNeighborsFirstK(shuffledCandidates, query, radius, k);
  const firstKDriftPa = Math.abs(firstKBase.meanPressurePa - firstKShuffled.meanPressurePa);

  const unsortedBase = gatherNeighborsUnsortedHeap(candidates, query, radius, k);
  const unsortedShuffled = gatherNeighborsUnsortedHeap(shuffledCandidates, query, radius, k);
  const unsortedDriftPa = Math.abs(unsortedBase.meanPressurePa - unsortedShuffled.meanPressurePa);

  const sortedBase = gatherNeighborsSorted(candidates, query, radius, k);
  const sortedShuffled = gatherNeighborsSorted(shuffledCandidates, query, radius, k);
  const sortedDriftPa = Math.abs(sortedBase.meanPressurePa - sortedShuffled.meanPressurePa);

  return {
    candidates,
    shuffledCandidates,
    query,
    radius,
    k,
    firstKBase,
    firstKShuffled,
    firstKDriftPa,
    unsortedBase,
    unsortedShuffled,
    unsortedDriftPa,
    sortedBase,
    sortedShuffled,
    sortedDriftPa,
    exactTieCount: 12,
    rotor37FirstKPa: 199.34,
    rotor37UnsortedHeapPa: 29.41,
    rotor37SortedHeapPa: 0.25
  };
}
