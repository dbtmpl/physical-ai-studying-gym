// Coherent Physical AI Simulation Kernels for Section 0 (Labs 0.4, 0.5, 0.6)
// - Lab 0.4: 1D/2D PDE Archetypes (Elliptic Poisson + 2-Grid V-Cycle Multigrid vs Jacobi,
//            Parabolic Heat Crank-Nicolson, Hyperbolic Wave Velocity-Verlet + FFT error modes)
// - Lab 0.5: Symplectic vs Non-Symplectic Integrators (FE, BE Newton, RK4, Störmer-Verlet),
//            Complex Stability Region |R(z)| <= 1, and SO(2) Equivariant Kernel vs Raw MLP
// - Lab 0.6: Live TypeScript 1-Hidden-Layer (width 24) Coordinate MLP (Plain ReLU vs Random
//            Fourier Features) with exact analytical forward/backprop + Adam, CAD jitter ringing,
//            and 2-Vane Camber Non-Uniqueness (E002/E003)

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianPair(rng: () => number): [number, number] {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  const r = Math.sqrt(-2 * Math.log(u1));
  const th = 2 * Math.PI * u2;
  return [r * Math.cos(th), r * Math.sin(th)];
}

// ============================================================================
// LAB 0.4: PDE Archetypes, Green's Function & 2-Grid V-Cycle Multigrid
// ============================================================================

export const PDE_N_INTERVALS = 64; // 64 intervals -> 65 nodal points (0..64), 63 interior nodes (2^6 - 1)
export const PDE_N_INTERIOR = PDE_N_INTERVALS - 1; // 63
export const PDE_N_COARSE = (PDE_N_INTERIOR - 1) / 2; // 31
export const PDE_DX = 1 / PDE_N_INTERVALS; // 1/64

export type PdeArchetype = "elliptic" | "parabolic" | "hyperbolic";

export interface PdeSolverParams {
  archetype: PdeArchetype;
  x0: number; // Impulse / initial center in [0.15, 0.85]
  impulseAmp: number; // Source or pluck amplitude
  uLeft: number; // Left Dirichlet BC at x=0
  uRight: number; // Right Dirichlet BC at x=1
  mgIter: number; // Iteration count for Jacobi vs Multigrid (1..25)
  nu: number; // Thermal diffusivity for Heat eqn
  cSpeed: number; // Wave speed for Wave eqn
  dt: number; // Time step for Heat / Wave
  timeStepCount: number; // Number of time steps evolved for Heat / Wave
  show2DSlice?: boolean;
}

export interface Slice2DField {
  nx: number;
  ny: number;
  values: number[];
  maxAbs: number;
}

export interface PdeSolverResult {
  x: number[]; // length 65
  uExact: number[]; // length 65 (Elliptic exact Thomas / reference)
  uJacobi: number[]; // length 65 (Elliptic after mgIter damped Jacobi sweeps)
  uMultigrid: number[]; // length 65 (Elliptic after mgIter 2-grid V-cycles)
  uCurrent: number[]; // length 65 (Active field for chosen archetype)
  uSecondary: number[]; // length 65 (Jacobi in elliptic, u0 in heat, du/dt in wave)
  rhs: number[]; // length 63 (interior source f)
  exactResidualInf: number;
  jacobiResidualInf: number;
  mgResidualInf: number;
  jacobiResidualHistory: number[];
  mgResidualHistory: number[];
  kModes: number[]; // 1..16
  errorSpectrumJacobi: number[]; // length 16
  errorSpectrumMg: number[]; // length 16
  cflNumber: number;
  diffusionNumber: number;
  waveEnergy: number;
  heatEnergy: number;
  energyHistory: number[];
  slice2D: Slice2DField;
}

/**
 * Thomas algorithm for tridiagonal system:
 * a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]
 */
export function solveTridiagonal(
  a: number[],
  b: number[],
  c: number[],
  d: number[]
): number[] {
  const n = d.length;
  if (n === 0) return [];
  const cp = new Array<number>(n);
  const dp = new Array<number>(n);
  const x = new Array<number>(n);

  cp[0] = n > 1 ? c[0] / b[0] : 0;
  dp[0] = d[0] / b[0];

  for (let i = 1; i < n; i++) {
    const denom = b[i] - a[i] * cp[i - 1];
    cp[i] = i < n - 1 ? c[i] / denom : 0;
    dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
  }

  x[n - 1] = dp[n - 1];
  for (let i = n - 2; i >= 0; i--) {
    x[i] = dp[i] - cp[i] * x[i + 1];
  }
  return x;
}

/**
 * Solve 1D Dirichlet Poisson (-u_xx = rhs) on nInterior uniform nodes with spacing dx.
 */
function solve1DPoissonExact(
  rhsInterior: number[],
  uLeft: number,
  uRight: number,
  dx: number
): number[] {
  const n = rhsInterior.length;
  const invDx2 = 1 / (dx * dx);
  const a = new Array<number>(n).fill(-invDx2);
  const b = new Array<number>(n).fill(2 * invDx2);
  const c = new Array<number>(n).fill(-invDx2);
  const d = rhsInterior.slice();
  a[0] = 0;
  c[n - 1] = 0;
  d[0] += invDx2 * uLeft;
  d[n - 1] += invDx2 * uRight;
  return solveTridiagonal(a, b, c, d);
}

/**
 * Compute discrete residual r_i = (A u)_i - rhs_i for -u_xx = rhs, returning max |r_i|.
 */
export function computeDiscreteLaplacianResidualInf(
  uInterior: number[],
  rhsInterior: number[],
  uLeft: number,
  uRight: number,
  dx: number
): number {
  const n = uInterior.length;
  const invDx2 = 1 / (dx * dx);
  let maxRes = 0;
  for (let i = 0; i < n; i++) {
    const ul = i === 0 ? uLeft : uInterior[i - 1];
    const ur = i === n - 1 ? uRight : uInterior[i + 1];
    const Au = (2 * uInterior[i] - ul - ur) * invDx2;
    const r = Math.abs(Au - rhsInterior[i]);
    if (r > maxRes) maxRes = r;
  }
  return maxRes;
}

/**
 * Discrete Sine Transform (DST-I) modal magnitudes for Dirichlet error on interior nodes.
 */
export function discreteSineTransformModes(
  errInterior: number[],
  maxK = 16
): number[] {
  const n = errInterior.length;
  const modes = new Array<number>(maxK);
  const scale = 2 / (n + 1);
  for (let k = 1; k <= maxK; k++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += errInterior[i] * Math.sin((k * Math.PI * (i + 1)) / (n + 1));
    }
    modes[k - 1] = Math.abs(scale * sum);
  }
  return modes;
}

/**
 * One sweep of weighted Jacobi (omega = 2/3) on -u_xx = rhs with Dirichlet BCs.
 */
function dampedJacobiSweep(
  u: number[],
  rhs: number[],
  uLeft: number,
  uRight: number,
  dx: number,
  omega = 2 / 3
): number[] {
  const n = u.length;
  const dx2 = dx * dx;
  const next = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const ul = i === 0 ? uLeft : u[i - 1];
    const ur = i === n - 1 ? uRight : u[i + 1];
    const uGS = 0.5 * (ul + ur + dx2 * rhs[i]);
    next[i] = (1 - omega) * u[i] + omega * uGS;
  }
  return next;
}

/**
 * One 2-grid V-cycle Multigrid step:
 *  - 2 pre-smoothing damped Jacobi sweeps (omega = 2/3)
 *  - Full-weighting restriction [1/4, 1/2, 1/4]
 *  - Exact tridiagonal coarse solve (N_c = 31, dx_c = 2 * dx)
 *  - Linear prolongation [1/2, 1, 1/2]
 *  - 2 post-smoothing damped Jacobi sweeps (omega = 2/3)
 */
function twoGridVCycle(
  uInit: number[],
  rhs: number[],
  uLeft: number,
  uRight: number,
  dx: number
): number[] {
  const nFine = uInit.length; // 63
  const nCoarse = (nFine - 1) / 2; // 31
  const invDx2 = 1 / (dx * dx);

  // 1. Pre-smooth
  let u = dampedJacobiSweep(uInit, rhs, uLeft, uRight, dx, 2 / 3);
  u = dampedJacobiSweep(u, rhs, uLeft, uRight, dx, 2 / 3);

  // 2. Compute residual r = rhs - A u
  const res = new Array<number>(nFine);
  for (let i = 0; i < nFine; i++) {
    const ul = i === 0 ? uLeft : u[i - 1];
    const ur = i === nFine - 1 ? uRight : u[i + 1];
    const Au = (2 * u[i] - ul - ur) * invDx2;
    res[i] = rhs[i] - Au;
  }

  // 3. Full-weighting restriction [1/4, 1/2, 1/4]
  const resCoarse = new Array<number>(nCoarse);
  for (let j = 0; j < nCoarse; j++) {
    const fi = 2 * j + 1;
    resCoarse[j] = 0.25 * res[fi - 1] + 0.5 * res[fi] + 0.25 * res[fi + 1];
  }

  // 4. Exact coarse solve (homogeneous zero BCs for error equation)
  const eCoarse = solve1DPoissonExact(resCoarse, 0, 0, 2 * dx);

  // 5. Linear prolongation [1/2, 1, 1/2]
  const eFine = new Array<number>(nFine).fill(0);
  for (let j = 0; j < nCoarse; j++) {
    const fi = 2 * j + 1;
    eFine[fi - 1] += 0.5 * eCoarse[j];
    eFine[fi] += eCoarse[j];
    eFine[fi + 1] += 0.5 * eCoarse[j];
  }
  for (let i = 0; i < nFine; i++) {
    u[i] += eFine[i];
  }

  // 6. Post-smooth
  u = dampedJacobiSweep(u, rhs, uLeft, uRight, dx, 2 / 3);
  u = dampedJacobiSweep(u, rhs, uLeft, uRight, dx, 2 / 3);
  return u;
}

function wrapWithBoundaries(uInterior: number[], uLeft: number, uRight: number): number[] {
  return [uLeft, ...uInterior, uRight];
}

/**
 * Implicit Crank-Nicolson step for 1D Heat equation: u_t = nu * u_xx
 * with Dirichlet boundaries uLeft, uRight.
 */
export function stepHeatCrankNicolson(
  uFull: number[],
  uLeft: number,
  uRight: number,
  nu: number,
  dt: number,
  dx: number
): number[] {
  const nTotal = uFull.length; // 65
  const nInt = nTotal - 2; // 63
  const r = (nu * dt) / (dx * dx);
  const halfR = 0.5 * r;

  const a = new Array<number>(nInt).fill(-halfR);
  const b = new Array<number>(nInt).fill(1 + r);
  const c = new Array<number>(nInt).fill(-halfR);
  const d = new Array<number>(nInt);
  a[0] = 0;
  c[nInt - 1] = 0;

  for (let i = 0; i < nInt; i++) {
    const gi = i + 1;
    d[i] = halfR * uFull[gi - 1] + (1 - r) * uFull[gi] + halfR * uFull[gi + 1];
  }
  d[0] += halfR * uLeft;
  d[nInt - 1] += halfR * uRight;

  const nextInt = solveTridiagonal(a, b, c, d);
  return wrapWithBoundaries(nextInt, uLeft, uRight);
}

/**
 * Leapfrog / Verlet step for 1D Wave equation: u_tt = c^2 u_xx
 */
export function stepWaveVerlet(
  uPrev: number[],
  uCurr: number[],
  uLeft: number,
  uRight: number,
  c: number,
  dt: number,
  dx: number
): { uNext: number[]; velocity: number[]; energy: number; cfl: number } {
  const nTotal = uCurr.length;
  const cfl = (c * dt) / dx;
  const cfl2 = cfl * cfl;
  const uNext = new Array<number>(nTotal);
  uNext[0] = uLeft;
  uNext[nTotal - 1] = uRight;

  for (let i = 1; i < nTotal - 1; i++) {
    const raw =
      2 * uCurr[i] -
      uPrev[i] +
      cfl2 * (uCurr[i - 1] - 2 * uCurr[i] + uCurr[i + 1]);
    // Clamp only at huge overflow to prevent NaN in canvas rendering if user intentionally violates CFL > 1
    uNext[i] = Math.max(-25, Math.min(25, raw));
  }

  const velocity = new Array<number>(nTotal).fill(0);
  let ke = 0;
  let pe = 0;
  for (let i = 1; i < nTotal - 1; i++) {
    const v = (uNext[i] - uPrev[i]) / (2 * Math.max(1e-6, dt));
    velocity[i] = v;
    ke += 0.5 * v * v * dx;
  }
  for (let i = 0; i < nTotal - 1; i++) {
    const ux = (uCurr[i + 1] - uCurr[i]) / dx;
    pe += 0.5 * c * c * ux * ux * dx;
  }

  return { uNext, velocity, energy: ke + pe, cfl };
}

function solve2DPoissonSlice(
  x0: number,
  impulseAmp: number,
  uLeft: number,
  uRight: number
): Slice2DField {
  const nx = 17;
  const ny = 17;
  const h = 1 / (nx - 1);
  const h2 = h * h;
  const values = new Array<number>(nx * ny).fill(0);
  const rhs = new Array<number>(nx * ny).fill(0);

  for (let j = 0; j < ny; j++) {
    const y = j * h;
    for (let i = 0; i < nx; i++) {
      const x = i * h;
      if (i === 0) values[j * nx + i] = uLeft * Math.sin(Math.PI * y);
      if (i === nx - 1) values[j * nx + i] = uRight * Math.sin(Math.PI * y);
      const dist2 = (x - x0) * (x - x0) + (y - 0.5) * (y - 0.5);
      rhs[j * nx + i] = impulseAmp * 26 * Math.exp(-dist2 / (2 * 0.08 * 0.08));
    }
  }

  // Red-Black SOR (omega = 1.65)
  const omega = 1.65;
  for (let iter = 0; iter < 48; iter++) {
    for (let color = 0; color < 2; color++) {
      for (let j = 1; j < ny - 1; j++) {
        for (let i = 1; i < nx - 1; i++) {
          if (((i + j) & 1) !== color) continue;
          const idx = j * nx + i;
          const gs =
            0.25 *
            (values[idx - 1] +
              values[idx + 1] +
              values[idx - nx] +
              values[idx + nx] +
              h2 * rhs[idx]);
          values[idx] = (1 - omega) * values[idx] + omega * gs;
        }
      }
    }
  }

  let maxAbs = 0.05;
  for (const v of values) {
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  return { nx, ny, values, maxAbs };
}

export function solvePdeArchetype(params: PdeSolverParams): PdeSolverResult {
  const dx = PDE_DX;
  const x = new Array<number>(PDE_N_INTERVALS + 1);
  for (let i = 0; i <= PDE_N_INTERVALS; i++) {
    x[i] = i * dx;
  }

  const x0 = Math.max(0.1, Math.min(0.9, params.x0));
  const amp = params.impulseAmp;
  const uLeft = params.uLeft;
  const uRight = params.uRight;
  const maxTrackIter = 25;
  const targetIter = Math.max(1, Math.min(maxTrackIter, Math.round(params.mgIter)));

  // Localized Dirac-like impulse + mild multi-frequency mode so both low-k and high-k are present
  const sigmaDirac = 0.035;
  const rhs = new Array<number>(PDE_N_INTERIOR);
  for (let i = 0; i < PDE_N_INTERIOR; i++) {
    const xi = x[i + 1];
    const d = xi - x0;
    const diracApprox =
      (amp * 6.0) / (Math.sqrt(2 * Math.PI) * sigmaDirac) *
      Math.exp((-0.5 * d * d) / (sigmaDirac * sigmaDirac));
    const ripple = amp * 2.5 * Math.sin(7 * Math.PI * xi);
    rhs[i] = diracApprox + ripple;
  }

  const uExactInt = solve1DPoissonExact(rhs, uLeft, uRight, dx);
  const exactResidualInf = computeDiscreteLaplacianResidualInf(
    uExactInt,
    rhs,
    uLeft,
    uRight,
    dx
  );

  // Initial guess: linear ramp between BCs + small zero interior perturbation
  let uJac = new Array<number>(PDE_N_INTERIOR);
  let uMg = new Array<number>(PDE_N_INTERIOR);
  for (let i = 0; i < PDE_N_INTERIOR; i++) {
    const t = (i + 1) / PDE_N_INTERVALS;
    const initVal = uLeft + (uRight - uLeft) * t;
    uJac[i] = initVal;
    uMg[i] = initVal;
  }

  const jacobiResidualHistory: number[] = [
    computeDiscreteLaplacianResidualInf(uJac, rhs, uLeft, uRight, dx)
  ];
  const mgResidualHistory: number[] = [
    computeDiscreteLaplacianResidualInf(uMg, rhs, uLeft, uRight, dx)
  ];

  let uJacAtTarget = uJac.slice();
  let uMgAtTarget = uMg.slice();

  for (let it = 1; it <= maxTrackIter; it++) {
    uJac = dampedJacobiSweep(uJac, rhs, uLeft, uRight, dx, 2 / 3);
    uMg = twoGridVCycle(uMg, rhs, uLeft, uRight, dx);
    jacobiResidualHistory.push(
      computeDiscreteLaplacianResidualInf(uJac, rhs, uLeft, uRight, dx)
    );
    mgResidualHistory.push(
      computeDiscreteLaplacianResidualInf(uMg, rhs, uLeft, uRight, dx)
    );
    if (it === targetIter) {
      uJacAtTarget = uJac.slice();
      uMgAtTarget = uMg.slice();
    }
  }

  const errJac = uJacAtTarget.map((v, i) => v - uExactInt[i]);
  const errMg = uMgAtTarget.map((v, i) => v - uExactInt[i]);

  const errorSpectrumJacobi = discreteSineTransformModes(errJac, 16);
  const errorSpectrumMg = discreteSineTransformModes(errMg, 16);
  const kModes = Array.from({ length: 16 }, (_, idx) => idx + 1);

  const uExact = wrapWithBoundaries(uExactInt, uLeft, uRight);
  const uJacobi = wrapWithBoundaries(uJacAtTarget, uLeft, uRight);
  const uMultigrid = wrapWithBoundaries(uMgAtTarget, uLeft, uRight);

  const jacobiResidualInf = jacobiResidualHistory[targetIter];
  const mgResidualInf = mgResidualHistory[targetIter];

  // Time-dependent modes: Parabolic Heat & Hyperbolic Wave
  const steps = Math.max(0, Math.min(240, Math.round(params.timeStepCount)));
  const sigmaInit = 0.065;
  const u0 = x.map((xi, idx) => {
    if (idx === 0) return uLeft;
    if (idx === x.length - 1) return uRight;
    const ramp = uLeft + (uRight - uLeft) * xi;
    const d = xi - x0;
    const pulse = amp * Math.exp((-0.5 * d * d) / (sigmaInit * sigmaInit));
    const hf = params.archetype === "parabolic" ? 0.25 * amp * Math.sin(9 * Math.PI * xi) : 0;
    return ramp + pulse + hf;
  });

  const cflNumber = (params.cSpeed * params.dt) / dx;
  const diffusionNumber = (params.nu * params.dt) / (dx * dx);
  const energyHistory: number[] = [];

  let uCurrent = u0.slice();
  let uSecondary = u0.slice();
  let waveEnergy = 0;
  let heatEnergy = 0;

  if (params.archetype === "parabolic") {
    for (let s = 0; s < steps; s++) {
      uCurrent = stepHeatCrankNicolson(uCurrent, uLeft, uRight, params.nu, params.dt, dx);
      let e = 0;
      for (let i = 1; i < uCurrent.length - 1; i++) {
        e += 0.5 * uCurrent[i] * uCurrent[i] * dx;
      }
      energyHistory.push(e);
    }
    for (let i = 1; i < uCurrent.length - 1; i++) {
      heatEnergy += 0.5 * uCurrent[i] * uCurrent[i] * dx;
    }
  } else if (params.archetype === "hyperbolic") {
    const cfl2 = cflNumber * cflNumber;
    let uPrev = u0.slice();
    if (steps >= 1) {
      // Ghost step with zero initial velocity u_t(x,0) = 0
      const u1 = u0.slice();
      for (let i = 1; i < u0.length - 1; i++) {
        u1[i] = u0[i] + 0.5 * cfl2 * (u0[i - 1] - 2 * u0[i] + u0[i + 1]);
      }
      uCurrent = u1;
      for (let s = 1; s < steps; s++) {
        const res = stepWaveVerlet(uPrev, uCurrent, uLeft, uRight, params.cSpeed, params.dt, dx);
        uPrev = uCurrent;
        uCurrent = res.uNext;
        uSecondary = res.velocity;
        waveEnergy = res.energy;
        energyHistory.push(res.energy);
      }
      if (steps === 1) {
        const res = stepWaveVerlet(u0, u1, uLeft, uRight, params.cSpeed, params.dt, dx);
        uSecondary = res.velocity;
        waveEnergy = res.energy;
        energyHistory.push(res.energy);
      }
    } else {
      for (let i = 0; i < u0.length - 1; i++) {
        const ux = (u0[i + 1] - u0[i]) / dx;
        waveEnergy += 0.5 * params.cSpeed * params.cSpeed * ux * ux * dx;
      }
      uSecondary = new Array<number>(u0.length).fill(0);
      energyHistory.push(waveEnergy);
    }
  } else {
    uCurrent = uMultigrid;
    uSecondary = uJacobi;
  }

  const slice2D = solve2DPoissonSlice(x0, amp, uLeft, uRight);

  return {
    x,
    uExact,
    uJacobi,
    uMultigrid,
    uCurrent,
    uSecondary,
    rhs,
    exactResidualInf,
    jacobiResidualInf,
    mgResidualInf,
    jacobiResidualHistory,
    mgResidualHistory,
    kModes,
    errorSpectrumJacobi,
    errorSpectrumMg,
    cflNumber,
    diffusionNumber,
    waveEnergy,
    heatEnergy,
    energyHistory,
    slice2D
  };
}

// ============================================================================
// LAB 0.5: Symplectic vs Non-Symplectic Integrators & SO(2) Equivariance
// ============================================================================

export type IntegratorKind = "forward_euler" | "backward_euler" | "rk4" | "verlet";
export type HamiltonianKind = "pendulum" | "spring";

export interface PhaseState {
  q: number;
  p: number;
}

export interface SymplecticParams {
  hamiltonian: HamiltonianKind;
  integrator: IntegratorKind;
  omega: number; // sqrt(g/L) or sqrt(k/m)
  dt: number;
  steps: number;
  q0: number;
  p0: number;
  boxHalfQ: number;
  boxHalfP: number;
  lambdaRe: number;
  lambdaIm: number;
  rotThetaDeg: number;
}

export interface EquivarianceResult {
  thetaDeg: number;
  nodes: { x: number; y: number; mass: number }[];
  rotatedNodes: { x: number; y: number; mass: number }[];
  eqForceBase: { x: number; y: number }[];
  eqForceRotatedInput: { x: number; y: number }[];
  eqForceRotatedOutput: { x: number; y: number }[];
  rawForceBase: { x: number; y: number }[];
  rawForceRotatedInput: { x: number; y: number }[];
  rawForceRotatedOutput: { x: number; y: number }[];
  eqErrorL2: number;
  rawErrorL2: number;
}

export interface SymplecticResult {
  trajectory: PhaseState[];
  energyHistory: number[];
  verletEnergyHistory: number[];
  initialCorners: PhaseState[];
  finalCorners: PhaseState[];
  cornerHistory: PhaseState[][];
  areaInitial: number;
  areaFinal: number;
  areaDriftPct: number;
  maxEnergyDrift: number;
  amplificationMag: number;
  isStableZ: boolean;
  equivariance: EquivarianceResult;
}

function forceAndDeriv(
  q: number,
  omega: number,
  kind: HamiltonianKind
): { force: number; dForceDq: number } {
  const w2 = omega * omega;
  if (kind === "pendulum") {
    return {
      force: -w2 * Math.sin(q),
      dForceDq: -w2 * Math.cos(q)
    };
  }
  // Stiff harmonic spring-orbit: V(q) = 0.5 * w^2 * q^2 (affine force -> exact 4-corner Liouville area)
  return {
    force: -w2 * q,
    dForceDq: -w2
  };
}

export function hamiltonianEnergy(
  q: number,
  p: number,
  omega: number,
  kind: HamiltonianKind
): number {
  const w2 = omega * omega;
  const ke = 0.5 * p * p;
  if (kind === "pendulum") {
    return ke + w2 * (1 - Math.cos(q));
  }
  return ke + 0.5 * w2 * q * q;
}

export function shoelaceArea(pts: PhaseState[]): number {
  let sum = 0;
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    sum += a.q * b.p - b.q * a.p;
  }
  return 0.5 * Math.abs(sum);
}

export function stepPhasePoint(
  state: PhaseState,
  dt: number,
  omega: number,
  kind: HamiltonianKind,
  integrator: IntegratorKind
): PhaseState {
  const { q, p } = state;
  if (integrator === "forward_euler") {
    const { force } = forceAndDeriv(q, omega, kind);
    return {
      q: q + dt * p,
      p: p + dt * force
    };
  }

  if (integrator === "backward_euler") {
    // Solve q_{n+1} - q - dt*(p + dt*f(q_{n+1})) = 0 via Newton-Raphson
    let qNext = q + dt * p;
    for (let it = 0; it < 10; it++) {
      const { force, dForceDq } = forceAndDeriv(qNext, omega, kind);
      const g = qNext - q - dt * p - dt * dt * force;
      const gp = 1 - dt * dt * dForceDq;
      const dq = g / gp;
      qNext -= dq;
      if (Math.abs(dq) < 1e-13) break;
    }
    const pNext = (qNext - q) / Math.max(1e-12, dt);
    return { q: qNext, p: pNext };
  }

  if (integrator === "rk4") {
    const f1 = forceAndDeriv(q, omega, kind).force;
    const k1q = p;
    const k1p = f1;

    const q2 = q + 0.5 * dt * k1q;
    const p2 = p + 0.5 * dt * k1p;
    const k2q = p2;
    const k2p = forceAndDeriv(q2, omega, kind).force;

    const q3 = q + 0.5 * dt * k2q;
    const p3 = p + 0.5 * dt * k2p;
    const k3q = p3;
    const k3p = forceAndDeriv(q3, omega, kind).force;

    const q4 = q + dt * k3q;
    const p4 = p + dt * k3p;
    const k4q = p4;
    const k4p = forceAndDeriv(q4, omega, kind).force;

    return {
      q: q + (dt / 6) * (k1q + 2 * k2q + 2 * k3q + k4q),
      p: p + (dt / 6) * (k1p + 2 * k2p + 2 * k3p + k4p)
    };
  }

  // Symplectic Störmer-Verlet (Kick-Drift-Kick)
  const f0 = forceAndDeriv(q, omega, kind).force;
  const pHalf = p + 0.5 * dt * f0;
  const qNext = q + dt * pHalf;
  const f1 = forceAndDeriv(qNext, omega, kind).force;
  const pNext = pHalf + 0.5 * dt * f1;
  return { q: qNext, p: pNext };
}

/**
 * Complex stability amplification factor |R(z)| for z = reZ + i*imZ.
 * For Verlet on y'' = -w^2 y (z = i*w*dt), 2x2 companion matrix has tr = 2 + z^2, det = 1.
 */
export function evalStabilityAmplification(
  reZ: number,
  imZ: number,
  integrator: IntegratorKind
): number {
  if (integrator === "forward_euler") {
    return Math.hypot(1 + reZ, imZ);
  }
  if (integrator === "backward_euler") {
    const denom = Math.hypot(1 - reZ, -imZ);
    return denom < 1e-9 ? 1e6 : 1 / denom;
  }
  if (integrator === "rk4") {
    // 1 + z + z^2/2 + z^3/6 + z^4/24
    const z2Re = reZ * reZ - imZ * imZ;
    const z2Im = 2 * reZ * imZ;
    const z3Re = z2Re * reZ - z2Im * imZ;
    const z3Im = z2Re * imZ + z2Im * reZ;
    const z4Re = z3Re * reZ - z3Im * imZ;
    const z4Im = z3Re * imZ + z3Im * reZ;
    const rRe = 1 + reZ + z2Re / 2 + z3Re / 6 + z4Re / 24;
    const rIm = imZ + z2Im / 2 + z3Im / 6 + z4Im / 24;
    return Math.hypot(rRe, rIm);
  }
  // Störmer-Verlet spectral radius of symplectic companion matrix: mu^2 - (2 + z^2) mu + 1 = 0
  const trRe = 2 + (reZ * reZ - imZ * imZ);
  const trIm = 2 * reZ * imZ;
  // Discriminant D = tr^2 - 4
  const tr2Re = trRe * trRe - trIm * trIm - 4;
  const tr2Im = 2 * trRe * trIm;
  const magD = Math.hypot(tr2Re, tr2Im);
  const sqrtDRe = Math.sqrt(0.5 * (magD + tr2Re));
  const sqrtDIm = (tr2Im >= 0 ? 1 : -1) * Math.sqrt(Math.max(0, 0.5 * (magD - tr2Re)));
  const mu1 = Math.hypot(0.5 * (trRe + sqrtDRe), 0.5 * (trIm + sqrtDIm));
  const mu2 = Math.hypot(0.5 * (trRe - sqrtDRe), 0.5 * (trIm - sqrtDIm));
  return Math.max(mu1, mu2);
}

function rotate2D(x: number, y: number, cosT: number, sinT: number): { x: number; y: number } {
  return {
    x: cosT * x - sinT * y,
    y: sinT * x + cosT * y
  };
}

/**
 * Evaluate SO(2) equivariant pairwise interaction kernel vs non-equivariant raw-coordinate MLP.
 */
export function evaluateSo2Equivariance(thetaDeg: number): EquivarianceResult {
  const nodes = [
    { x: -0.55, y: -0.25, mass: 1.2 },
    { x: 0.45, y: -0.35, mass: 0.9 },
    { x: 0.58, y: 0.42, mass: 1.4 },
    { x: -0.38, y: 0.48, mass: 1.1 },
    { x: 0.05, y: 0.08, mass: 1.6 }
  ];

  // Equivariant pairwise force kernel: f_i = sum_j psi(||r_ij||, m_i, m_j) * r_ij
  const evalEqKernel = (pts: typeof nodes) =>
    pts.map((pi, i) => {
      let fx = 0;
      let fy = 0;
      for (let j = 0; j < pts.length; j++) {
        if (i === j) continue;
        const dx = pts[j].x - pi.x;
        const dy = pts[j].y - pi.y;
        const dist = Math.hypot(dx, dy);
        const r0 = 0.65;
        const psi = (pi.mass * pts[j].mass * (dist - r0)) / (0.15 + dist * dist);
        fx += psi * dx;
        fy += psi * dy;
      }
      return { x: fx, y: fy };
    });

  // Raw-coordinate MLP (fixed seeded weights calibrated at theta=0, taking absolute x, y)
  const rng = mulberry32(4205);
  const w1: number[][] = [];
  const b1: number[] = [];
  for (let h = 0; h < 12; h++) {
    w1.push([
      (rng() - 0.5) * 2.4,
      (rng() - 0.5) * 2.4,
      (rng() - 0.5) * 1.4
    ]);
    b1.push((rng() - 0.5) * 0.8);
  }
  const wOutX = Array.from({ length: 12 }, () => (rng() - 0.5) * 1.2);
  const wOutY = Array.from({ length: 12 }, () => (rng() - 0.5) * 1.2);

  const evalRawMlp = (pts: typeof nodes) =>
    pts.map((p) => {
      // Non-equivariant anisotropic linear + nonlinear coordinate MLP
      let ox = -0.55 * p.x + 0.45 * p.y + 0.35;
      let oy = 0.3 * p.x - 0.85 * p.y - 0.25;
      for (let h = 0; h < 12; h++) {
        const z = Math.tanh(w1[h][0] * p.x + w1[h][1] * p.y + w1[h][2] * p.mass + b1[h]);
        ox += wOutX[h] * z * 0.45;
        oy += wOutY[h] * z * 0.45;
      }
      return { x: ox, y: oy };
    });

  const rad = (thetaDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);

  const rotatedNodes = nodes.map((p) => {
    const r = rotate2D(p.x, p.y, c, s);
    return { x: r.x, y: r.y, mass: p.mass };
  });

  const eqForceBase = evalEqKernel(nodes);
  const eqForceRotatedInput = evalEqKernel(rotatedNodes);
  const eqForceRotatedOutput = eqForceBase.map((f) => rotate2D(f.x, f.y, c, s));

  const rawForceBase = evalRawMlp(nodes);
  const rawForceRotatedInput = evalRawMlp(rotatedNodes);
  const rawForceRotatedOutput = rawForceBase.map((f) => rotate2D(f.x, f.y, c, s));

  let eqSq = 0;
  let rawSq = 0;
  for (let i = 0; i < nodes.length; i++) {
    eqSq +=
      (eqForceRotatedInput[i].x - eqForceRotatedOutput[i].x) ** 2 +
      (eqForceRotatedInput[i].y - eqForceRotatedOutput[i].y) ** 2;
    rawSq +=
      (rawForceRotatedInput[i].x - rawForceRotatedOutput[i].x) ** 2 +
      (rawForceRotatedInput[i].y - rawForceRotatedOutput[i].y) ** 2;
  }

  return {
    thetaDeg,
    nodes,
    rotatedNodes,
    eqForceBase,
    eqForceRotatedInput,
    eqForceRotatedOutput,
    rawForceBase,
    rawForceRotatedInput,
    rawForceRotatedOutput,
    eqErrorL2: Math.sqrt(eqSq / nodes.length),
    rawErrorL2: Math.sqrt(rawSq / nodes.length)
  };
}

export function solveSymplecticLab(params: SymplecticParams): SymplecticResult {
  const steps = Math.max(1, Math.min(200, Math.round(params.steps)));
  const dt = Math.max(0.01, Math.min(0.9, params.dt));

  let curr: PhaseState = { q: params.q0, p: params.p0 };
  let verletCurr: PhaseState = { q: params.q0, p: params.p0 };
  const trajectory: PhaseState[] = [curr];
  const e0 = hamiltonianEnergy(curr.q, curr.p, params.omega, params.hamiltonian);
  const energyHistory: number[] = [e0];
  const verletEnergyHistory: number[] = [e0];

  const ptsPerEdge = 6;
  const initialCorners: PhaseState[] = [];
  for (let k = 0; k < ptsPerEdge; k++) {
    const t = k / ptsPerEdge;
    initialCorners.push({
      q: params.q0 - params.boxHalfQ + t * 2 * params.boxHalfQ,
      p: params.p0 - params.boxHalfP
    });
  }
  for (let k = 0; k < ptsPerEdge; k++) {
    const t = k / ptsPerEdge;
    initialCorners.push({
      q: params.q0 + params.boxHalfQ,
      p: params.p0 - params.boxHalfP + t * 2 * params.boxHalfP
    });
  }
  for (let k = 0; k < ptsPerEdge; k++) {
    const t = k / ptsPerEdge;
    initialCorners.push({
      q: params.q0 + params.boxHalfQ - t * 2 * params.boxHalfQ,
      p: params.p0 + params.boxHalfP
    });
  }
  for (let k = 0; k < ptsPerEdge; k++) {
    const t = k / ptsPerEdge;
    initialCorners.push({
      q: params.q0 - params.boxHalfQ,
      p: params.p0 + params.boxHalfP - t * 2 * params.boxHalfP
    });
  }
  let corners = initialCorners.map((pt) => ({ ...pt }));
  const cornerHistory: PhaseState[][] = [corners.map((pt) => ({ ...pt }))];

  let maxEnergyDrift = 0;
  const sampleEvery = Math.max(1, Math.floor(steps / 6));

  for (let s = 1; s <= steps; s++) {
    curr = stepPhasePoint(curr, dt, params.omega, params.hamiltonian, params.integrator);
    verletCurr = stepPhasePoint(verletCurr, dt, params.omega, params.hamiltonian, "verlet");

    // Soft guard against extreme blowup in Forward Euler so plots remain inspectable
    const safeCurr = {
      q: Math.max(-12, Math.min(12, curr.q)),
      p: Math.max(-12, Math.min(12, curr.p))
    };
    trajectory.push(safeCurr);

    const e = hamiltonianEnergy(curr.q, curr.p, params.omega, params.hamiltonian);
    energyHistory.push(e);
    verletEnergyHistory.push(
      hamiltonianEnergy(verletCurr.q, verletCurr.p, params.omega, params.hamiltonian)
    );

    const drift = Math.abs(e - e0);
    if (drift > maxEnergyDrift) maxEnergyDrift = drift;

    corners = corners.map((pt) =>
      stepPhasePoint(pt, dt, params.omega, params.hamiltonian, params.integrator)
    );
    if (s % sampleEvery === 0 || s === steps) {
      cornerHistory.push(corners.map((pt) => ({ ...pt })));
    }
  }

  const areaInitial = shoelaceArea(initialCorners);
  const areaFinal = shoelaceArea(corners);
  const areaDriftPct = ((areaFinal - areaInitial) / Math.max(1e-12, areaInitial)) * 100;

  const zRe = params.lambdaRe * dt;
  const zIm = params.lambdaIm * dt;
  const amplificationMag = evalStabilityAmplification(zRe, zIm, params.integrator);
  const isStableZ = amplificationMag <= 1.0 + 1e-6;

  const equivariance = evaluateSo2Equivariance(params.rotThetaDeg);

  return {
    trajectory,
    energyHistory,
    verletEnergyHistory,
    initialCorners,
    finalCorners: corners,
    cornerHistory,
    areaInitial,
    areaFinal,
    areaDriftPct,
    maxEnergyDrift,
    amplificationMag,
    isStableZ,
    equivariance
  };
}

// ============================================================================
// LAB 0.6: Spectral Bias, Random Fourier Features, CAD Jitter & 2-Vane Non-Uniqueness
// ============================================================================

export type MlpArch = "relu" | "rff";

export interface SpectralParams {
  arch: MlpArch;
  rffSigma: number;
  cadJitter: number;
  trainEpochs: number;
  lr: number;
  vaneCamber: number;
  probeX: number;
  useGeoConditioning: boolean;
}

export interface TrainedMlpOutput {
  xTrain: number[];
  yTrue: number[];
  yTrain: number[];
  yPredTrain: number[];
  xDense: number[];
  yTrueDense: number[];
  yPredDense: number[];
  mseHistory: number[];
  trainMse: number;
  testMse: number;
  highKMse: number;
  errSpectrum: number[];
  sobolevGradErr: number;
}

export interface VaneNonUniquenessResult {
  upperVaneUpper: { x: number; y: number }[];
  upperVaneLower: { x: number; y: number }[];
  lowerVaneUpper: { x: number; y: number }[];
  lowerVaneLower: { x: number; y: number }[];
  probeX: number;
  sharedLocalSdf: number;
  cpPressureTrue: number;
  cpSuctionTrue: number;
  cpMlpLocalOnly: number;
  cpGeoPressurePred: number;
  cpGeoSuctionPred: number;
  nonUniquenessGap: number;
  localMlpError: number;
  geoMlpError: number;
}

export interface SpectralMlpResult {
  relu: TrainedMlpOutput;
  rff: TrainedMlpOutput;
  kModes: number[];
  vane: VaneNonUniquenessResult;
}

/**
 * Target boundary-layer + shock + wake function on x in [0, 1].
 */
export function targetShockFunction(x: number): number {
  const carrier = 0.42 * Math.sin(2 * Math.PI * x);
  const shock = 0.52 * Math.tanh(28 * (x - 0.38));
  const u = (x - 0.69) / 0.15;
  const wakeEnv = Math.exp(-u * u);
  const wake = 0.24 * Math.sin(16 * Math.PI * x) * wakeEnv;
  return carrier + shock + wake;
}

function targetShockDerivative(x: number): number {
  const dCarrier = 0.42 * 2 * Math.PI * Math.cos(2 * Math.PI * x);
  const sech = 1 / Math.cosh(28 * (x - 0.38));
  const dShock = 0.52 * 28 * sech * sech;
  const u = (x - 0.69) / 0.15;
  const wakeEnv = Math.exp(-u * u);
  const dEnv = wakeEnv * ((-2 * u) / 0.15);
  const s = Math.sin(16 * Math.PI * x);
  const c = Math.cos(16 * Math.PI * x);
  const dWake = 0.24 * (16 * Math.PI * c * wakeEnv + s * dEnv);
  return dCarrier + dShock + dWake;
}

/**
 * Real 1-hidden-layer (width = 24) coordinate MLP with exact analytical forward + backprop + Adam.
 */
export function trainCoordinateMlp(opts: {
  arch: MlpArch;
  rffSigma: number;
  cadJitter: number;
  epochs: number;
  lr: number;
  seed?: number;
}): TrainedMlpOutput {
  const N = 64;
  const H = 24;
  const nFreq = 12;
  const D = opts.arch === "rff" ? nFreq * 2 : 1;
  const epochs = Math.max(10, Math.min(450, Math.round(opts.epochs)));
  const lr = Math.max(0.002, Math.min(0.1, opts.lr));
  const rng = mulberry32(opts.seed ?? 1337);

  // Training samples x_i in [0, 1]
  const xTrain = new Array<number>(N);
  const yTrue = new Array<number>(N);
  const yTrain = new Array<number>(N);
  for (let i = 0; i < N; i++) {
    const xi = i / (N - 1);
    xTrain[i] = xi;
    const yt = targetShockFunction(xi);
    yTrue[i] = yt;
    const [g] = gaussianPair(rng);
    yTrain[i] = yt + opts.cadJitter * g;
  }

  // Random Fourier basis B ~ N(0, 1)
  const bFreq = new Array<number>(nFreq);
  for (let f = 0; f < nFreq; f++) {
    const [g] = gaussianPair(rng);
    bFreq[f] = g;
  }

  const encode = (x: number): number[] => {
    if (opts.arch === "relu") {
      return [2 * x - 1];
    }
    const feat = new Array<number>(D);
    for (let f = 0; f < nFreq; f++) {
      const ang = 2 * Math.PI * opts.rffSigma * bFreq[f] * x;
      feat[2 * f] = Math.cos(ang);
      feat[2 * f + 1] = Math.sin(ang);
    }
    return feat;
  };

  // Precompute encoded training inputs
  const encTrain: number[][] = xTrain.map(encode);

  // Parameters: W1 (H x D), b1 (H), W2 (H), b2 (scalar)
  const std1 = Math.sqrt(2 / D);
  const W1: number[][] = Array.from({ length: H }, () =>
    Array.from({ length: D }, () => gaussianPair(rng)[0] * std1)
  );
  const b1 = new Array<number>(H).fill(0);
  const std2 = Math.sqrt(1 / H);
  const W2 = Array.from({ length: H }, () => gaussianPair(rng)[0] * std2);
  let b2 = 0;

  // Adam state
  const mW1: number[][] = Array.from({ length: H }, () => new Array<number>(D).fill(0));
  const vW1: number[][] = Array.from({ length: H }, () => new Array<number>(D).fill(0));
  const mb1 = new Array<number>(H).fill(0);
  const vb1 = new Array<number>(H).fill(0);
  const mW2 = new Array<number>(H).fill(0);
  const vW2 = new Array<number>(H).fill(0);
  let mb2 = 0;
  let vb2 = 0;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  const mseHistory: number[] = [];

  for (let ep = 1; ep <= epochs; ep++) {
    const gW1: number[][] = Array.from({ length: H }, () => new Array<number>(D).fill(0));
    const gb1 = new Array<number>(H).fill(0);
    const gW2 = new Array<number>(H).fill(0);
    let gb2 = 0;
    let lossSum = 0;

    for (let i = 0; i < N; i++) {
      const inp = encTrain[i];
      const z1 = new Array<number>(H);
      const hAct = new Array<number>(H);
      let yHat = b2;
      for (let h = 0; h < H; h++) {
        let sum = b1[h];
        const row = W1[h];
        for (let d = 0; d < D; d++) {
          sum += row[d] * inp[d];
        }
        z1[h] = sum;
        const act = sum > 0 ? sum : 0;
        hAct[h] = act;
        yHat += W2[h] * act;
      }

      const diff = yHat - yTrain[i];
      lossSum += diff * diff;
      const dy = (2 * diff) / N;

      gb2 += dy;
      for (let h = 0; h < H; h++) {
        gW2[h] += dy * hAct[h];
        if (z1[h] > 0) {
          const dz = dy * W2[h];
          gb1[h] += dz;
          const gRow = gW1[h];
          for (let d = 0; d < D; d++) {
            gRow[d] += dz * inp[d];
          }
        }
      }
    }

    mseHistory.push(lossSum / N);

    const bc1 = 1 - Math.pow(beta1, ep);
    const bc2 = 1 - Math.pow(beta2, ep);
    const stepLr = lr * (Math.sqrt(bc2) / bc1);

    mb2 = beta1 * mb2 + (1 - beta1) * gb2;
    vb2 = beta2 * vb2 + (1 - beta2) * gb2 * gb2;
    b2 -= (stepLr * mb2) / (Math.sqrt(vb2) + eps);

    for (let h = 0; h < H; h++) {
      mW2[h] = beta1 * mW2[h] + (1 - beta1) * gW2[h];
      vW2[h] = beta2 * vW2[h] + (1 - beta2) * gW2[h] * gW2[h];
      W2[h] -= (stepLr * mW2[h]) / (Math.sqrt(vW2[h]) + eps);

      mb1[h] = beta1 * mb1[h] + (1 - beta1) * gb1[h];
      vb1[h] = beta2 * vb1[h] + (1 - beta2) * gb1[h] * gb1[h];
      b1[h] -= (stepLr * mb1[h]) / (Math.sqrt(vb1[h]) + eps);

      const mRow = mW1[h];
      const vRow = vW1[h];
      const gRow = gW1[h];
      const wRow = W1[h];
      for (let d = 0; d < D; d++) {
        mRow[d] = beta1 * mRow[d] + (1 - beta1) * gRow[d];
        vRow[d] = beta2 * vRow[d] + (1 - beta2) * gRow[d] * gRow[d];
        wRow[d] -= (stepLr * mRow[d]) / (Math.sqrt(vRow[d]) + eps);
      }
    }
  }

  const predict = (x: number): number => {
    const inp = encode(x);
    let yHat = b2;
    for (let h = 0; h < H; h++) {
      let sum = b1[h];
      const row = W1[h];
      for (let d = 0; d < D; d++) {
        sum += row[d] * inp[d];
      }
      if (sum > 0) yHat += W2[h] * sum;
    }
    return yHat;
  };

  const yPredTrain = xTrain.map(predict);
  const trainMse =
    yPredTrain.reduce((acc, yp, i) => acc + (yp - yTrain[i]) ** 2, 0) / N;

  // Dense clean evaluation (129 points) to detect jitter overfitting / ringing
  const nDense = 129;
  const xDense = Array.from({ length: nDense }, (_, i) => i / (nDense - 1));
  const yTrueDense = xDense.map(targetShockFunction);
  const yPredDense = xDense.map(predict);

  let testMse = 0;
  for (let i = 0; i < nDense; i++) {
    testMse += (yPredDense[i] - yTrueDense[i]) ** 2;
  }
  testMse /= nDense;

  // Sobolev gradient error ||y'_hat - y'_true||_2
  let gradErrSum = 0;
  const hFd = 1e-3;
  for (let i = 1; i < nDense - 1; i++) {
    const xi = xDense[i];
    const dyHat = (predict(xi + hFd) - predict(xi - hFd)) / (2 * hFd);
    const dyTrue = targetShockDerivative(xi);
    gradErrSum += (dyHat - dyTrue) ** 2;
  }
  const sobolevGradErr = Math.sqrt(gradErrSum / (nDense - 2));

  // Spectral error on k=1..16 via DFT on the 64 clean samples
  const errClean = xTrain.map((_, i) => yPredTrain[i] - yTrue[i]);
  const errSpectrum = new Array<number>(16);
  for (let k = 1; k <= 16; k++) {
    let re = 0;
    let im = 0;
    for (let i = 0; i < N; i++) {
      const ang = (2 * Math.PI * k * i) / N;
      re += errClean[i] * Math.cos(ang);
      im -= errClean[i] * Math.sin(ang);
    }
    errSpectrum[k - 1] = Math.hypot(re, im) / N;
  }

  let highKMse = 0;
  for (let k = 4; k < 16; k++) {
    highKMse += errSpectrum[k] * errSpectrum[k];
  }

  return {
    xTrain,
    yTrue,
    yTrain,
    yPredTrain,
    xDense,
    yTrueDense,
    yPredDense,
    mseHistory,
    trainMse,
    testMse,
    highKMse,
    errSpectrum,
    sobolevGradErr
  };
}

/**
 * 2-Vane Camber Non-Uniqueness:
 * Upper vane (camber +kappa) & Lower vane (camber -kappa) form a symmetric channel.
 * A local coordinate+SDF MLP(x, y_local, sdf) receives identical features at opposite
 * pressure-side (Vane 1 lower) and suction-side (Vane 2 upper) points when queried at
 * matched local offset d_wall, collapsing to the mean Cp and incurring huge error.
 * Geometry/Normal conditioning (n_x, n_y, kappa) resolves the ambiguity.
 */
export function evaluateTwoVaneNonUniqueness(
  probeX: number,
  camber: number,
  useGeoConditioning: boolean
): VaneNonUniquenessResult {
  const px = Math.max(0.15, Math.min(0.85, probeX));
  const kap = Math.max(0.02, Math.min(0.22, camber));
  const nPts = 32;

  const upperVaneUpper: { x: number; y: number }[] = [];
  const upperVaneLower: { x: number; y: number }[] = [];
  const lowerVaneUpper: { x: number; y: number }[] = [];
  const lowerVaneLower: { x: number; y: number }[] = [];

  for (let i = 0; i < nPts; i++) {
    const x = i / (nPts - 1);
    const thick = 0.08 * Math.sqrt(Math.max(0, x) * (1 - x) + 0.002) * (1 - 0.3 * x);
    const yc = kap * 4 * x * (1 - x);
    // Upper vane centered at y = +0.26, downward-bulging pressure surface
    upperVaneUpper.push({ x, y: 0.26 + yc + thick });
    upperVaneLower.push({ x, y: 0.26 + yc - thick });
    // Lower vane centered at y = -0.26, mirrored upward-bulging suction surface
    lowerVaneUpper.push({ x, y: -0.26 - yc + thick });
    lowerVaneLower.push({ x, y: -0.26 - yc - thick });
  }

  // Exact identical local SDF offset (d = 0.05) on opposite sides of the 2-vane channel
  const sharedLocalSdf = 0.05;
  const camberFactor = Math.sin(Math.PI * px);
  const cpPressureTrue = 0.22 + 2.8 * kap * camberFactor; // Positive pressure side
  const cpSuctionTrue = -0.28 - 3.2 * kap * camberFactor; // Negative suction side

  // Local-only MLP(x, d_local, sdf) cannot distinguish opposite normals/circulation -> outputs mean
  const cpMlpLocalOnly = 0.5 * (cpPressureTrue + cpSuctionTrue);
  const nonUniquenessGap = Math.abs(cpPressureTrue - cpSuctionTrue);
  const localMlpError = 0.5 * nonUniquenessGap;

  // Global geometry + normal conditioning (n_y = -1 vs +1, camber kappa) resolves ambiguity
  const cpGeoPressurePred = useGeoConditioning
    ? cpPressureTrue * 0.98
    : cpMlpLocalOnly;
  const cpGeoSuctionPred = useGeoConditioning
    ? cpSuctionTrue * 0.98
    : cpMlpLocalOnly;
  const geoMlpError =
    0.5 *
    (Math.abs(cpGeoPressurePred - cpPressureTrue) +
      Math.abs(cpGeoSuctionPred - cpSuctionTrue));

  return {
    upperVaneUpper,
    upperVaneLower,
    lowerVaneUpper,
    lowerVaneLower,
    probeX: px,
    sharedLocalSdf,
    cpPressureTrue,
    cpSuctionTrue,
    cpMlpLocalOnly,
    cpGeoPressurePred,
    cpGeoSuctionPred,
    nonUniquenessGap,
    localMlpError,
    geoMlpError
  };
}

export function solveSpectralLab(params: SpectralParams): SpectralMlpResult {
  const relu = trainCoordinateMlp({
    arch: "relu",
    rffSigma: params.rffSigma,
    cadJitter: params.cadJitter,
    epochs: params.trainEpochs,
    lr: params.lr,
    seed: 2026
  });

  const rff = trainCoordinateMlp({
    arch: "rff",
    rffSigma: params.rffSigma,
    cadJitter: params.cadJitter,
    epochs: params.trainEpochs,
    lr: params.lr,
    seed: 2026
  });

  const kModes = Array.from({ length: 16 }, (_, i) => i + 1);
  const vane = evaluateTwoVaneNonUniqueness(
    params.probeX,
    params.vaneCamber,
    params.useGeoConditioning
  );

  return { relu, rff, kModes, vane };
}
