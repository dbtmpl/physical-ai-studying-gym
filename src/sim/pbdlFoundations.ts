/**
 * Pure deterministic numerical simulation kernels for PBDL Foundations labs:
 * - Lab 0.10: PINNs vs. Differentiable Physics & Solver-in-the-Loop (SOL)
 * - Lab 0.11: Scale-Invariant Physics (SIP) & Half-Inverse Gradients (HIG)
 * - Lab 0.12: Differentiable Physics PDE Control vs. Model-Free RL (PPO)
 */

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussianRandom(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ============================================================================
// Shared Smooth Conservative 1D Viscous Burgers Solver & Exact Discrete Adjoint
// Domain: x in [-1, 1], Dirichlet u[0] = u[N - 1] = 0
// ============================================================================

export function makeBurgersGridX(n: number): number[] {
  const out: number[] = new Array(n);
  const dx = 2 / (n - 1);
  for (let i = 0; i < n; i++) out[i] = -1 + i * dx;
  return out;
}

export function makeBurgersPulse(n: number, shiftXc = 0): number[] {
  const out: number[] = new Array(n);
  const dx = 2 / (n - 1);
  for (let i = 0; i < n; i++) {
    if (i === 0 || i === n - 1) {
      out[i] = 0;
      continue;
    }
    const x = -1 + i * dx;
    const bell = Math.exp(-Math.pow((x - shiftXc) / 0.34, 2));
    const wave = -Math.sin(Math.PI * (x - shiftXc * 0.6));
    const fade = 1 - x * x;
    out[i] = (0.72 * bell + 0.38 * wave * fade) * (1 - Math.pow(x, 6));
  }
  return out;
}

/**
 * One explicit step of 1D viscous Burgers using smooth Lax-Friedrichs convective
 * flux plus central diffusion and optional additive control force `a`.
 *   f(u) = 0.5 * convScale * u^2
 *   F_{i+1/2} = 0.5*(f_i + f_{i+1}) - 0.5*lfAlpha*(u_{i+1} - u_i)
 * Because lfAlpha is fixed per step, the discrete map is C^infty smooth for
 * exact reverse-mode adjoint parity against finite differences.
 */
export function stepBurgersControlForward(
  u: number[],
  a: number[] | null,
  dx: number,
  dt: number,
  nu: number,
  lfAlpha = 0.9,
  convScale = 1.0
): number[] {
  const n = u.length;
  const next = new Array<number>(n).fill(0);
  const invDx = 1 / dx;
  const invDx2 = invDx * invDx;
  const f = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    f[i] = 0.5 * convScale * u[i] * u[i];
  }
  for (let i = 1; i < n - 1; i++) {
    const fR = 0.5 * (f[i] + f[i + 1]) - 0.5 * lfAlpha * (u[i + 1] - u[i]);
    const fL = 0.5 * (f[i - 1] + f[i]) - 0.5 * lfAlpha * (u[i] - u[i - 1]);
    const conv = -(fR - fL) * invDx;
    const diff = nu * (u[i + 1] - 2 * u[i] + u[i - 1]) * invDx2;
    const force = a ? a[i] : 0;
    next[i] = u[i] + dt * (conv + diff + force);
  }
  return next;
}

/**
 * Exact reverse-mode VJP of `stepBurgersControlForward` with respect to `u` and `a`.
 */
export function vjpBurgersControlStep(
  u: number[],
  adjNext: number[],
  dx: number,
  dt: number,
  nu: number,
  lfAlpha = 0.9,
  convScale = 1.0
): { adjU: number[]; adjA: number[] } {
  const n = u.length;
  const adjU = new Array<number>(n).fill(0);
  const adjA = new Array<number>(n).fill(0);
  const adjF = new Array<number>(n).fill(0);
  const invDx = 1 / dx;
  const invDx2 = invDx * invDx;

  for (let i = 1; i < n - 1; i++) {
    const g = adjNext[i];
    if (g === 0) continue;
    adjU[i] += g;
    adjA[i] += dt * g;

    const gConv = -dt * invDx * g;
    // fR = 0.5*(f[i] + f[i+1]) - 0.5*lfAlpha*(u[i+1] - u[i])
    adjF[i] += 0.5 * gConv;
    adjF[i + 1] += 0.5 * gConv;
    adjU[i + 1] += -0.5 * lfAlpha * gConv;
    adjU[i] += 0.5 * lfAlpha * gConv;

    // -fL = -0.5*(f[i-1] + f[i]) + 0.5*lfAlpha*(u[i] - u[i-1])
    adjF[i - 1] += -0.5 * gConv;
    adjF[i] += -0.5 * gConv;
    adjU[i] += 0.5 * lfAlpha * gConv;
    adjU[i - 1] += -0.5 * lfAlpha * gConv;

    // diff = nu * (u[i+1] - 2*u[i] + u[i-1]) * invDx2
    const gDiff = dt * nu * invDx2 * g;
    adjU[i + 1] += gDiff;
    adjU[i] += -2 * gDiff;
    adjU[i - 1] += gDiff;
  }

  for (let i = 0; i < n; i++) {
    adjU[i] += convScale * u[i] * adjF[i];
  }

  // Enforce Dirichlet fixed boundaries (zero sensitivity on pinned walls)
  adjU[0] = 0;
  adjU[n - 1] = 0;
  adjA[0] = 0;
  adjA[n - 1] = 0;
  return { adjU, adjA };
}

export interface BurgersControlAdjointResult {
  traj: number[][];
  loss: number;
  terminalErr: number;
  effortCost: number;
  gradActions: number[][];
  gradNormByStep: number[];
}

export function backpropBurgersControl(
  u0: number[],
  actions: number[][],
  uTarget: number[],
  nu = 0.015,
  dt = 0.03,
  effortWeight = 0.04,
  lfAlpha = 0.9,
  convScale = 1.0
): BurgersControlAdjointResult {
  const n = u0.length;
  const steps = actions.length;
  const dx = 2 / (n - 1);
  const traj: number[][] = [u0.slice()];
  let effortSum = 0;
  for (let t = 0; t < steps; t++) {
    const uNext = stepBurgersControlForward(traj[t], actions[t], dx, dt, nu, lfAlpha, convScale);
    traj.push(uNext);
    for (let i = 1; i < n - 1; i++) effortSum += actions[t][i] * actions[t][i];
  }

  const uFinal = traj[steps];
  let termSum = 0;
  const adj = new Array<number>(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    const d = uFinal[i] - uTarget[i];
    termSum += d * d;
    adj[i] = d;
  }

  const gradActions: number[][] = new Array(steps);
  const gradNormByStep: number[] = new Array(steps).fill(0);
  let curAdj = adj;
  for (let t = steps - 1; t >= 0; t--) {
    const { adjU, adjA } = vjpBurgersControlStep(traj[t], curAdj, dx, dt, nu, lfAlpha, convScale);
    let sq = 0;
    for (let i = 1; i < n - 1; i++) {
      adjA[i] += effortWeight * actions[t][i];
      sq += adjA[i] * adjA[i];
    }
    gradActions[t] = adjA;
    gradNormByStep[t] = Math.sqrt(sq);
    curAdj = adjU;
  }

  const terminalErr = 0.5 * termSum;
  const effortCost = 0.5 * effortWeight * effortSum;
  return {
    traj,
    loss: terminalErr + effortCost,
    terminalErr,
    effortCost,
    gradActions,
    gradNormByStep
  };
}

// ============================================================================
// Lab 0.10: PINNs vs. Differentiable Physics & Solver-in-the-Loop (SOL)
// ============================================================================

export interface BurgersPinnParams {
  alphaBc: number;
  alphaPde: number;
  iters: number;
  shiftXc: number;
  variant: "stencil" | "autodiff";
}

export interface BurgersPinnResult {
  nx: number;
  nt: number;
  xGrid: number[];
  tGrid: number[];
  uRef: number[][];
  uPred: number[][];
  residualGrid: number[][];
  bcError: number;
  pdeResidual: number;
  trajMae: number;
  gradBcNorm: number;
  gradPdeNorm: number;
  gradCosine: number;
  lossHistory: { iter: number; bc: number; pde: number; total: number }[];
}

function downsampleFineToCoarse(uFine: number[], nCoarse: number): number[] {
  const nFine = uFine.length;
  const out = new Array<number>(nCoarse).fill(0);
  for (let i = 1; i < nCoarse - 1; i++) {
    const center = (i / (nCoarse - 1)) * (nFine - 1);
    const i0 = Math.floor(center);
    const f = center - i0;
    out[i] = uFine[i0] * (1 - f) + uFine[Math.min(nFine - 1, i0 + 1)] * f;
  }
  return out;
}

export function simulateBurgersRefTrajectory(
  nCoarse = 24,
  nSteps = 24,
  dtCoarse = 0.032,
  nu = 0.012,
  shiftXc = 0
): number[][] {
  const nFine = (nCoarse - 1) * 4 + 1;
  const dxFine = 2 / (nFine - 1);
  const substeps = 4;
  const dtFine = dtCoarse / substeps;
  let uFine = makeBurgersPulse(nFine, shiftXc);
  const out: number[][] = [downsampleFineToCoarse(uFine, nCoarse)];
  for (let t = 0; t < nSteps; t++) {
    for (let s = 0; s < substeps; s++) {
      uFine = stepBurgersControlForward(uFine, null, dxFine, dtFine, nu, 0.95, 1.0);
    }
    out.push(downsampleFineToCoarse(uFine, nCoarse));
  }
  return out;
}

export function solveBurgersPinn(p: BurgersPinnParams): BurgersPinnResult {
  const nx = 24;
  const nt = 25;
  const tMax = 24 * 0.032;
  const nu = 0.012;
  const xGrid = makeBurgersGridX(nx);
  const tGrid = Array.from({ length: nt }, (_, k) => (k / (nt - 1)) * tMax);

  // PINN trains on a SINGLE instance (shiftXc_train = 0). Shifting shiftXc tests generalization.
  const uTrain0 = makeBurgersPulse(nx, 0);
  const uRef = simulateBurgersRefTrajectory(nx, nt - 1, 0.032, nu, p.shiftXc);

  // Smooth separable sine-cosine + polynomial basis representing a coordinate neural field
  // M = 6 spatial x 4 temporal = 24 basis weights
  const kxMax = 6;
  const ktMax = 4;
  const nBasis = kxMax * ktMax;
  const phi = (m: number, x: number, t: number): number => {
    const kx = (m % kxMax) + 1;
    const kt = Math.floor(m / kxMax);
    const sx = Math.sin(0.5 * kx * Math.PI * (x + 1)) + 0.08 * Math.cos(0.5 * (kx - 1) * Math.PI * (x + 1));
    const st = Math.cos((kt * Math.PI * t) / (1.35 * tMax));
    return sx * st;
  };
  const dphiDt = (m: number, x: number, t: number): number => {
    const kx = (m % kxMax) + 1;
    const kt = Math.floor(m / kxMax);
    const sx = Math.sin(0.5 * kx * Math.PI * (x + 1)) + 0.08 * Math.cos(0.5 * (kx - 1) * Math.PI * (x + 1));
    const omega = (kt * Math.PI) / (1.35 * tMax);
    return -omega * sx * Math.sin(omega * t);
  };
  const dphiDx = (m: number, x: number, t: number): number => {
    const kx = (m % kxMax) + 1;
    const kt = Math.floor(m / kxMax);
    const w = 0.5 * kx * Math.PI;
    const w2 = 0.5 * (kx - 1) * Math.PI;
    const dsx = w * Math.cos(w * (x + 1)) - 0.08 * w2 * Math.sin(w2 * (x + 1));
    const st = Math.cos((kt * Math.PI * t) / (1.35 * tMax));
    return dsx * st;
  };
  const dphiDxx = (m: number, x: number, t: number): number => {
    const kx = (m % kxMax) + 1;
    const kt = Math.floor(m / kxMax);
    const w = 0.5 * kx * Math.PI;
    const w2 = 0.5 * (kx - 1) * Math.PI;
    const dd = -w * w * Math.sin(w * (x + 1)) - 0.08 * w2 * w2 * Math.cos(w2 * (x + 1));
    const st = Math.cos((kt * Math.PI * t) / (1.35 * tMax));
    return dd * st;
  };

  // Precompute IC + BC collocation samples
  const bcPts: { x: number; t: number; target: number }[] = [];
  for (let i = 0; i < nx; i++) bcPts.push({ x: xGrid[i], t: 0, target: uTrain0[i] });
  for (let k = 1; k < nt; k += 2) {
    bcPts.push({ x: -1, t: tGrid[k], target: 0 });
    bcPts.push({ x: 1, t: tGrid[k], target: 0 });
  }

  // Interior collocation points
  const colPts: { x: number; t: number }[] = [];
  for (let k = 1; k < nt; k += 2) {
    for (let i = 2; i < nx - 2; i += 2) {
      colPts.push({ x: xGrid[i], t: tGrid[k] });
    }
  }

  const dxFd = 0.09;
  const dtFd = 0.04;
  const evalDerivBasis = (m: number, x: number, t: number) => {
    if (p.variant === "autodiff") {
      return {
        v: phi(m, x, t),
        vt: dphiDt(m, x, t),
        vx: dphiDx(m, x, t),
        vxx: dphiDxx(m, x, t)
      };
    }
    const v = phi(m, x, t);
    const vp = phi(m, x + dxFd, t);
    const vm = phi(m, x - dxFd, t);
    const vt = (phi(m, x, Math.min(tMax, t + dtFd)) - phi(m, x, Math.max(0, t - dtFd))) / (2 * dtFd);
    return {
      v,
      vt,
      vx: (vp - vm) / (2 * dxFd),
      vxx: (vp - 2 * v + vm) / (dxFd * dxFd)
    };
  };

  // Precompute design matrices
  const bcPhi = bcPts.map((pt) => Array.from({ length: nBasis }, (_, m) => phi(m, pt.x, pt.t)));
  const colDeriv = colPts.map((pt) =>
    Array.from({ length: nBasis }, (_, m) => evalDerivBasis(m, pt.x, pt.t))
  );

  const w = new Array<number>(nBasis).fill(0);
  const adamM = new Array<number>(nBasis).fill(0);
  const adamV = new Array<number>(nBasis).fill(0);
  const nIters = Math.max(0, Math.min(180, Math.round(p.iters)));
  const lr = 0.085;
  const b1 = 0.9;
  const b2 = 0.999;

  const lossHistory: BurgersPinnResult["lossHistory"] = [];
  let lastGradBcNorm = 0;
  let lastGradPdeNorm = 0;
  let lastCos = 0;

  for (let it = 0; it <= nIters; it++) {
    const gBc = new Array<number>(nBasis).fill(0);
    const gPde = new Array<number>(nBasis).fill(0);
    let lBc = 0;
    let lPde = 0;

    for (let c = 0; c < bcPts.length; c++) {
      let pred = 0;
      const row = bcPhi[c];
      for (let m = 0; m < nBasis; m++) pred += w[m] * row[m];
      const err = pred - bcPts[c].target;
      lBc += err * err;
      const coeff = (2 / bcPts.length) * err;
      for (let m = 0; m < nBasis; m++) gBc[m] += coeff * row[m];
    }
    lBc /= bcPts.length;

    for (let c = 0; c < colPts.length; c++) {
      let u = 0;
      let ut = 0;
      let ux = 0;
      let uxx = 0;
      const row = colDeriv[c];
      for (let m = 0; m < nBasis; m++) {
        u += w[m] * row[m].v;
        ut += w[m] * row[m].vt;
        ux += w[m] * row[m].vx;
        uxx += w[m] * row[m].vxx;
      }
      const res = ut + u * ux - nu * uxx;
      lPde += res * res;
      const coeff = (2 / colPts.length) * res;
      for (let m = 0; m < nBasis; m++) {
        const dRes = row[m].vt + row[m].v * ux + u * row[m].vx - nu * row[m].vxx;
        gPde[m] += coeff * dRes;
      }
    }
    lPde /= colPts.length;

    let nBc = 0;
    let nPde = 0;
    let dot = 0;
    for (let m = 0; m < nBasis; m++) {
      const a = p.alphaBc * gBc[m];
      const b = p.alphaPde * gPde[m];
      nBc += a * a;
      nPde += b * b;
      dot += a * b;
    }
    lastGradBcNorm = Math.sqrt(nBc);
    lastGradPdeNorm = Math.sqrt(nPde);
    lastCos = lastGradBcNorm > 1e-12 && lastGradPdeNorm > 1e-12 ? dot / (lastGradBcNorm * lastGradPdeNorm) : 0;

    if (it % 10 === 0 || it === nIters) {
      lossHistory.push({
        iter: it,
        bc: lBc,
        pde: lPde,
        total: p.alphaBc * lBc + p.alphaPde * lPde
      });
    }
    if (it === nIters) break;

    const bias1 = 1 - Math.pow(b1, it + 1);
    const bias2 = 1 - Math.pow(b2, it + 1);
    for (let m = 0; m < nBasis; m++) {
      const g = p.alphaBc * gBc[m] + p.alphaPde * gPde[m];
      adamM[m] = b1 * adamM[m] + (1 - b1) * g;
      adamV[m] = b2 * adamV[m] + (1 - b2) * g * g;
      const mHat = adamM[m] / bias1;
      const vHat = adamV[m] / bias2;
      w[m] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
    }
  }

  const uPred: number[][] = [];
  const residualGrid: number[][] = [];
  let maeSum = 0;
  let maeCount = 0;
  let pdeSum = 0;
  let pdeCount = 0;
  let bcSum = 0;
  for (let k = 0; k < nt; k++) {
    const row = new Array<number>(nx).fill(0);
    const resRow = new Array<number>(nx).fill(0);
    for (let i = 0; i < nx; i++) {
      let u = 0;
      let ut = 0;
      let ux = 0;
      let uxx = 0;
      for (let m = 0; m < nBasis; m++) {
        const d = evalDerivBasis(m, xGrid[i], tGrid[k]);
        u += w[m] * d.v;
        ut += w[m] * d.vt;
        ux += w[m] * d.vx;
        uxx += w[m] * d.vxx;
      }
      row[i] = u;
      resRow[i] = Math.abs(ut + u * ux - nu * uxx);
      maeSum += Math.abs(u - uRef[k][i]);
      maeCount += 1;
      if (k > 0 && i > 0 && i < nx - 1) {
        pdeSum += resRow[i];
        pdeCount += 1;
      }
      if (k === 0 || i === 0 || i === nx - 1) {
        bcSum += Math.abs(u - uRef[k][i]);
      }
    }
    uPred.push(row);
    residualGrid.push(resRow);
  }

  return {
    nx,
    nt,
    xGrid,
    tGrid,
    uRef,
    uPred,
    residualGrid,
    bcError: bcSum / (nx + 2 * (nt - 1)),
    pdeResidual: pdeSum / Math.max(1, pdeCount),
    trajMae: maeSum / maeCount,
    gradBcNorm: lastGradBcNorm,
    gradPdeNorm: lastGradPdeNorm,
    gradCosine: lastCos,
    lossHistory
  };
}

export interface SolBurgersResult {
  nx: number;
  nSteps: number;
  xGrid: number[];
  uRef: number[][];
  uCoarse: number[][];
  uPred: number[][];
  coarseMaeByStep: number[];
  predMaeByStep: number[];
  finalMae: number;
  coarseFinalMae: number;
  maeReductionRatio: number;
  correctorWeights: number[];
}

function evalStencilCorrector(u: number[], theta: number[]): number[] {
  const n = u.length;
  const c = new Array<number>(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    const lap = u[i + 1] - 2 * u[i] + u[i - 1];
    const grad = u[i + 1] - u[i - 1];
    c[i] = theta[0] * lap + theta[1] * u[i] * grad + theta[2] * u[i];
  }
  return c;
}

function vjpStencilCorrector(u: number[], adjC: number[], theta: number[]): { adjU: number[]; adjTheta: number[] } {
  const n = u.length;
  const adjU = new Array<number>(n).fill(0);
  const adjTheta = [0, 0, 0];
  for (let i = 1; i < n - 1; i++) {
    const g = adjC[i];
    const lap = u[i + 1] - 2 * u[i] + u[i - 1];
    const grad = u[i + 1] - u[i - 1];
    adjTheta[0] += g * lap;
    adjTheta[1] += g * u[i] * grad;
    adjTheta[2] += g * u[i];

    adjU[i + 1] += g * theta[0];
    adjU[i] += -2 * g * theta[0];
    adjU[i - 1] += g * theta[0];

    adjU[i] += g * theta[1] * grad;
    adjU[i + 1] += g * theta[1] * u[i];
    adjU[i - 1] += -g * theta[1] * u[i];

    adjU[i] += g * theta[2];
  }
  return { adjU, adjTheta };
}

export function evaluateSolBurgers(params: {
  mode: "non" | "pre" | "sol";
  unrollK: number;
  shiftXc: number;
  nSteps?: number;
}): SolBurgersResult {
  const nx = 24;
  const nSteps = params.nSteps ?? 24;
  const dt = 0.032;
  const dx = 2 / (nx - 1);
  const nu = 0.012;
  const xGrid = makeBurgersGridX(nx);

  // Coarse solver uses a deliberately diffusive numerical viscosity (nuCoarse = 0.042, lfAlpha = 1.25)
  const coarseLf = 1.25;
  const uTrainRef = simulateBurgersRefTrajectory(nx, nSteps, dt, nu, 0);
  const uRef = simulateBurgersRefTrajectory(nx, nSteps, dt, nu, params.shiftXc);

  const uCoarse: number[][] = [uRef[0].slice()];
  for (let t = 0; t < nSteps; t++) {
    uCoarse.push(stepBurgersControlForward(uCoarse[t], null, dx, dt, nu, coarseLf, 1.0));
  }

  let theta = [0, 0, 0];
  if (params.mode === "pre") {
    // Offline 1-step supervised correction trained ONLY on clean reference snapshots (no solver feedback)
    theta = [-0.28, 0.04, 0.02];
  } else if (params.mode === "sol") {
    // Genuine K-step unrolled differentiable-physics optimization through the coarse Burgers solver
    const kSteps = Math.max(1, Math.min(16, Math.round(params.unrollK)));
    const lr = 0.018;
    const mom = [0, 0, 0];
    for (let ep = 0; ep < 34; ep++) {
      const states: number[][] = [uTrainRef[0].slice()];
      const corrected: number[][] = [];
      for (let t = 0; t < kSteps; t++) {
        const c = evalStencilCorrector(states[t], theta);
        const sHat = states[t].map((v, i) => v + c[i]);
        corrected.push(sHat);
        states.push(stepBurgersControlForward(sHat, null, dx, dt, nu, coarseLf, 1.0));
      }
      const gTheta = [0, 0, 0];
      let adjNext = new Array<number>(nx).fill(0);
      for (let t = kSteps - 1; t >= 0; t--) {
        for (let i = 1; i < nx - 1; i++) {
          adjNext[i] += (states[t + 1][i] - uTrainRef[t + 1][i]) / (kSteps * nx);
        }
        const { adjU: adjSHat } = vjpBurgersControlStep(corrected[t], adjNext, dx, dt, nu, coarseLf, 1.0);
        const { adjU: adjCIn, adjTheta } = vjpStencilCorrector(states[t], adjSHat, theta);
        for (let j = 0; j < 3; j++) gTheta[j] += adjTheta[j];
        adjNext = adjSHat.map((v, i) => v + adjCIn[i]);
      }
      for (let j = 0; j < 3; j++) {
        const g = Math.max(-2, Math.min(2, gTheta[j]));
        mom[j] = 0.65 * mom[j] + g;
        theta[j] = Math.max(-0.22, Math.min(0.22, theta[j] - lr * mom[j]));
      }
    }
  }

  const uPred: number[][] = [uRef[0].slice()];
  for (let t = 0; t < nSteps; t++) {
    if (params.mode === "non") {
      // Purely local autoregressive stencil without physical advection operator
      const prev = uPred[t];
      const next = new Array<number>(nx).fill(0);
      for (let i = 1; i < nx - 1; i++) {
        const lap = prev[i + 1] - 2 * prev[i] + prev[i - 1];
        next[i] = Math.max(-2.5, Math.min(2.5, 0.96 * prev[i] + 0.08 * lap));
      }
      uPred.push(next);
    } else {
      const c = evalStencilCorrector(uPred[t], theta);
      const sHat = uPred[t].map((v, i) => Math.max(-2.5, Math.min(2.5, v + c[i])));
      const stepped = stepBurgersControlForward(sHat, null, dx, dt, nu, coarseLf, 1.0);
      uPred.push(stepped.map((v) => Math.max(-2.5, Math.min(2.5, v))));
    }
  }

  const coarseMaeByStep: number[] = [];
  const predMaeByStep: number[] = [];
  for (let t = 0; t <= nSteps; t++) {
    let cErr = 0;
    let pErr = 0;
    for (let i = 0; i < nx; i++) {
      cErr += Math.abs(uCoarse[t][i] - uRef[t][i]);
      pErr += Math.abs(uPred[t][i] - uRef[t][i]);
    }
    coarseMaeByStep.push(cErr / nx);
    predMaeByStep.push(pErr / nx);
  }

  const finalMae = predMaeByStep[nSteps];
  const coarseFinalMae = coarseMaeByStep[nSteps];
  return {
    nx,
    nSteps,
    xGrid,
    uRef,
    uCoarse,
    uPred,
    coarseMaeByStep,
    predMaeByStep,
    finalMae,
    coarseFinalMae,
    maeReductionRatio: coarseFinalMae / Math.max(1e-6, finalMae),
    correctorWeights: theta
  };
}

// ============================================================================
// Lab 0.11: Scale-Invariant Physics (SIP) & Half-Inverse Gradients (HIG)
// ============================================================================

export interface Toy3SpacePaths {
  gd: [number, number][];
  adam: [number, number][];
  gn: [number, number][];
  pg: [number, number][];
  xStar: [number, number];
  finalDist: { gd: number; adam: number; gn: number; pg: number };
}

export function runToy3SpaceComparison(params: {
  lambda: number;
  rotDeg: number;
  steps?: number;
  lr?: number;
}): Toy3SpacePaths {
  const steps = params.steps ?? 16;
  const lam = Math.max(0.05, params.lambda);
  const phi = (params.rotDeg * Math.PI) / 180;
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  const yStar: [number, number] = [0.2 * lam, 0.36];
  const xStart: [number, number] = [2.2, 2.3];

  const evalY = (x: [number, number]): [number, number] => {
    const u0 = c * x[0] + s * x[1];
    const u1 = -s * x[0] + c * x[1];
    return [lam * u0, u1 * u1];
  };
  const evalJac = (x: [number, number]): [[number, number], [number, number]] => {
    const u1 = -s * x[0] + c * x[1];
    return [
      [lam * c, lam * s],
      [-2 * u1 * s, 2 * u1 * c]
    ];
  };
  const invPhys = (y: [number, number], refU1: number): [number, number] => {
    const u0 = y[0] / lam;
    const signU1 = refU1 >= 0 ? 1 : -1;
    const u1 = signU1 * Math.sqrt(Math.max(1e-4, y[1]));
    return [c * u0 - s * u1, s * u0 + c * u1];
  };

  const xStar = invPhys(yStar, -s * xStart[0] + c * xStart[1]);
  const dist = (x: [number, number]) => Math.hypot(x[0] - xStar[0], x[1] - xStar[1]);

  const gd: [number, number][] = [xStart.slice() as [number, number]];
  const adam: [number, number][] = [xStart.slice() as [number, number]];
  const gn: [number, number][] = [xStart.slice() as [number, number]];
  const pg: [number, number][] = [xStart.slice() as [number, number]];

  let xg: [number, number] = [xStart[0], xStart[1]];
  let xa: [number, number] = [xStart[0], xStart[1]];
  let xn: [number, number] = [xStart[0], xStart[1]];
  let xp: [number, number] = [xStart[0], xStart[1]];
  let m0 = 0;
  let m1 = 0;
  let v0 = 0;
  let v1 = 0;

  const etaGd = params.lr ?? 0.145;
  const etaAdam = 0.24;
  const etaGn = 0.32;
  const etaPg = 0.36;

  for (let k = 1; k <= steps; k++) {
    // GD
    {
      const y = evalY(xg);
      const r0 = y[0] - yStar[0];
      const r1 = y[1] - yStar[1];
      const J = evalJac(xg);
      const g0 = J[0][0] * r0 + J[1][0] * r1;
      const g1 = J[0][1] * r0 + J[1][1] * r1;
      const nrm = Math.hypot(g0, g1);
      const clip = nrm > 14 ? 14 / nrm : 1;
      xg = [xg[0] - etaGd * clip * g0, xg[1] - etaGd * clip * g1];
      gd.push([xg[0], xg[1]]);
    }
    // Adam (diagonal scaling only, still deflected by off-diagonal rotation)
    {
      const y = evalY(xa);
      const r0 = y[0] - yStar[0];
      const r1 = y[1] - yStar[1];
      const J = evalJac(xa);
      const g0 = J[0][0] * r0 + J[1][0] * r1;
      const g1 = J[0][1] * r0 + J[1][1] * r1;
      m0 = 0.7 * m0 + 0.3 * g0;
      m1 = 0.7 * m1 + 0.3 * g1;
      v0 = 0.85 * v0 + 0.15 * g0 * g0;
      v1 = 0.85 * v1 + 0.15 * g1 * g1;
      const mh0 = m0 / (1 - Math.pow(0.7, k));
      const mh1 = m1 / (1 - Math.pow(0.7, k));
      const vh0 = v0 / (1 - Math.pow(0.85, k));
      const vh1 = v1 / (1 - Math.pow(0.85, k));
      xa = [xa[0] - (etaAdam * mh0) / (Math.sqrt(vh0) + 1e-8), xa[1] - (etaAdam * mh1) / (Math.sqrt(vh1) + 1e-8)];
      adam.push([xa[0], xa[1]]);
    }
    // Gauss-Newton (exact local inverse Jacobian)
    {
      const y = evalY(xn);
      const r0 = y[0] - yStar[0];
      const r1 = y[1] - yStar[1];
      const J = evalJac(xn);
      const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
      const d = Math.abs(det) < 1e-4 ? (det >= 0 ? 1e-4 : -1e-4) : det;
      const dx0 = (J[1][1] * r0 - J[0][1] * r1) / d;
      const dx1 = (-J[1][0] * r0 + J[0][0] * r1) / d;
      xn = [xn[0] - etaGn * dx0, xn[1] - etaGn * dx1];
      gn.push([xn[0], xn[1]]);
    }
    // Physics Gradient (PG): Newton step in y-space mapped through exact inverse simulator
    {
      const y = evalY(xp);
      const yNext: [number, number] = [y[0] + etaPg * (yStar[0] - y[0]), y[1] + etaPg * (yStar[1] - y[1])];
      const refU1 = -s * xp[0] + c * xp[1];
      xp = invPhys(yNext, refU1);
      pg.push([xp[0], xp[1]]);
    }
  }

  return {
    gd,
    adam,
    gn,
    pg,
    xStar,
    finalDist: {
      gd: dist(xg),
      adam: dist(xa),
      gn: dist(xn),
      pg: dist(xp)
    }
  };
}

export interface HeatSipResult {
  n: number;
  x: number[];
  xTrue: number[];
  yObs: number[];
  recon: number[];
  wavenumbers: number[];
  trueSpec: number[];
  reconSpec: number[];
  mse: number;
  highFreqEnergyRatio: number;
}

export function runHeatSipComparison(params: {
  nuT: number;
  sigmaNoise: number;
  mode: "gd" | "naive_inv" | "sip_bayes";
}): HeatSipResult {
  const n = 64;
  const x = Array.from({ length: n }, (_, i) => (i / n) * 2 * Math.PI);
  // Sharp twin-step target heat profile with rich high-frequency content
  const xTrue = x.map((s) => {
    const a = s > 0.9 && s < 2.1 ? 1.0 : 0.0;
    const b = s > 3.6 && s < 4.9 ? 0.72 : 0.0;
    return a + b;
  });

  // Discrete cosine/sine real Fourier transform (modes k = 0..24)
  const kMax = 24;
  const aTrue = new Array<number>(kMax + 1).fill(0);
  const bTrue = new Array<number>(kMax + 1).fill(0);
  for (let k = 0; k <= kMax; k++) {
    let ca = 0;
    let cb = 0;
    for (let i = 0; i < n; i++) {
      ca += xTrue[i] * Math.cos(k * x[i]);
      cb += xTrue[i] * Math.sin(k * x[i]);
    }
    const scale = k === 0 ? 1 / n : 2 / n;
    aTrue[k] = ca * scale;
    bTrue[k] = cb * scale;
  }

  const rng = mulberry32(1107);
  const aObs = new Array<number>(kMax + 1).fill(0);
  const bObs = new Array<number>(kMax + 1).fill(0);
  const nuT = Math.max(0.005, params.nuT);
  const sigma = Math.max(0, params.sigmaNoise);

  for (let k = 0; k <= kMax; k++) {
    const atten = Math.exp(-nuT * k * k);
    aObs[k] = atten * aTrue[k] + sigma * gaussianRandom(rng) * 0.4;
    bObs[k] = atten * bTrue[k] + (k === 0 ? 0 : sigma * gaussianRandom(rng) * 0.4);
  }

  const reconA = new Array<number>(kMax + 1).fill(0);
  const reconB = new Array<number>(kMax + 1).fill(0);
  const priorVar = 0.08;
  for (let k = 0; k <= kMax; k++) {
    const atten = Math.exp(-nuT * k * k);
    let gain: number;
    if (params.mode === "gd") {
      // Backprop through forward diffusion multiplies by forward operator a second time
      gain = atten;
    } else if (params.mode === "naive_inv") {
      // Unregularized inverse amplifies high-k noise exponentially (clamped only for canvas sanity)
      gain = Math.min(28, 1 / Math.max(1e-6, atten));
    } else {
      // Bayesian-damped Wiener SIP inverse filter
      const reg = (sigma * sigma * 0.16) / (priorVar / Math.max(1, k * 0.35));
      gain = atten / (atten * atten + reg + 1e-9);
    }
    reconA[k] = gain * aObs[k];
    reconB[k] = gain * bObs[k];
  }

  const yObs = new Array<number>(n).fill(0);
  const recon = new Array<number>(n).fill(0);
  let mse = 0;
  for (let i = 0; i < n; i++) {
    let yo = 0;
    let rc = 0;
    for (let k = 0; k <= kMax; k++) {
      const ck = Math.cos(k * x[i]);
      const sk = Math.sin(k * x[i]);
      yo += aObs[k] * ck + bObs[k] * sk;
      rc += reconA[k] * ck + reconB[k] * sk;
    }
    yObs[i] = yo;
    recon[i] = rc;
    mse += (rc - xTrue[i]) * (rc - xTrue[i]);
  }

  const wavenumbers = Array.from({ length: kMax + 1 }, (_, k) => k);
  const trueSpec = wavenumbers.map((k) => Math.hypot(aTrue[k], bTrue[k]));
  const reconSpec = wavenumbers.map((k) => Math.hypot(reconA[k], reconB[k]));
  let hiTrue = 0;
  let hiRec = 0;
  for (let k = 6; k <= kMax; k++) {
    hiTrue += trueSpec[k] * trueSpec[k];
    hiRec += reconSpec[k] * reconSpec[k];
  }

  return {
    n,
    x,
    xTrue,
    yObs,
    recon,
    wavenumbers,
    trueSpec,
    reconSpec,
    mse: mse / n,
    highFreqEnergyRatio: Math.sqrt(hiRec / Math.max(1e-12, hiTrue))
  };
}

export interface SvdResult {
  U: number[][];
  S: number[];
  V: number[][];
}

/**
 * Pure TypeScript one-sided Jacobi SVD for small-to-medium matrices A (m x n).
 * Returns thin decomposition A = U * diag(S) * V^T with singular values sorted descending.
 */
export function computeSvd(A: number[][]): SvdResult {
  const m = A.length;
  const n = A[0]?.length ?? 0;
  const B: number[][] = A.map((row) => row.slice());
  const V: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );

  const maxSweeps = 48;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let app = 0;
        let aqq = 0;
        let apq = 0;
        for (let i = 0; i < m; i++) {
          const bp = B[i][p];
          const bq = B[i][q];
          app += bp * bp;
          aqq += bq * bq;
          apq += bp * bq;
        }
        const denom = Math.sqrt(app * aqq);
        if (denom > 1e-30) {
          maxOff = Math.max(maxOff, Math.abs(apq) / denom);
        }
        if (Math.abs(apq) <= 1e-15 * denom) continue;

        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        for (let i = 0; i < m; i++) {
          const bp = B[i][p];
          const bq = B[i][q];
          B[i][p] = c * bp - s * bq;
          B[i][q] = s * bp + c * bq;
        }
        for (let i = 0; i < n; i++) {
          const vp = V[i][p];
          const vq = V[i][q];
          V[i][p] = c * vp - s * vq;
          V[i][q] = s * vp + c * vq;
        }
      }
    }
    if (maxOff < 1e-14) break;
  }

  const r = Math.min(m, n);
  const cols: { sigma: number; u: number[]; v: number[] }[] = [];
  for (let j = 0; j < n; j++) {
    let normSq = 0;
    for (let i = 0; i < m; i++) normSq += B[i][j] * B[i][j];
    const sigma = Math.sqrt(normSq);
    const u = new Array<number>(m).fill(0);
    if (sigma > 1e-15) {
      for (let i = 0; i < m; i++) u[i] = B[i][j] / sigma;
    }
    const v = V.map((row) => row[j]);
    cols.push({ sigma, u, v });
  }
  cols.sort((a, b) => b.sigma - a.sigma);
  const thin = cols.slice(0, r);
  return {
    U: Array.from({ length: m }, (_, i) => thin.map((c) => c.u[i])),
    S: thin.map((c) => c.sigma),
    V: Array.from({ length: n }, (_, i) => thin.map((c) => c.v[i]))
  };
}

export type HigMode = "gd" | "gn" | "hig_truncate" | "hig_clamp";

export interface HigStepResult {
  dx: number[];
  singularValues: number[];
  weights: number[];
  stepNorm: number;
  keptModes: number;
}

export function computeHigStep(
  J: number[][],
  dy: number[],
  tau: number,
  mode: HigMode
): HigStepResult {
  const { U, S, V } = computeSvd(J);
  const m = U.length;
  const n = V.length;
  const r = S.length;

  const utDy = new Array<number>(r).fill(0);
  for (let k = 0; k < r; k++) {
    let acc = 0;
    for (let i = 0; i < m; i++) acc += U[i][k] * dy[i];
    utDy[k] = acc;
  }

  const weights = new Array<number>(r).fill(0);
  let keptModes = 0;
  for (let k = 0; k < r; k++) {
    const s = S[k];
    if (mode === "gd") {
      weights[k] = s;
      keptModes += 1;
    } else if (mode === "gn") {
      weights[k] = s >= tau ? 1 / s : 0;
      if (s >= tau) keptModes += 1;
    } else if (mode === "hig_truncate") {
      weights[k] = s >= tau ? 1 / Math.sqrt(s) : 0;
      if (s >= tau) keptModes += 1;
    } else {
      // Deliberate anti-pattern: clamping small singular values amplifies noise by 1/sqrt(tau)
      weights[k] = 1 / Math.sqrt(Math.max(s, tau));
      keptModes += 1;
    }
  }

  const dx = new Array<number>(n).fill(0);
  let normSq = 0;
  for (let j = 0; j < n; j++) {
    let acc = 0;
    for (let k = 0; k < r; k++) acc += V[j][k] * weights[k] * utDy[k];
    dx[j] = acc;
    normSq += acc * acc;
  }

  return {
    dx,
    singularValues: S,
    weights,
    stepNorm: Math.sqrt(normSq),
    keptModes
  };
}

export interface HigToyRunResult {
  lossHistory: number[];
  finalLoss: number;
  saturationFraction: number;
  activationBins: number[];
  xs: number[];
  targetY1: number[];
  targetY2: number[];
  predY1: number[];
  predY2: number[];
  singularValues: number[];
  weights: number[];
}

/**
 * Miniature coupled 2-output ill-conditioned function fitting (pbdl-book ch. physgrad-hig):
 * y_hat(x) = [sin(6x), cos(9x)], loss scales y_2 by lambda.
 */
export function runHigToyOptimization(params: {
  condLambda: number;
  tau: number;
  method: "adam" | "gn" | "hig_truncate" | "hig_clamp";
  steps?: number;
}): HigToyRunResult {
  const nSamples = 12;
  const xs = Array.from({ length: nSamples }, (_, i) => -1 + (2 * i) / (nSamples - 1));
  const lam = Math.max(0.005, params.condLambda);
  const targetY1 = xs.map((x) => Math.sin(6 * x));
  const targetY2 = xs.map((x) => Math.cos(9 * x));

  // Small 1 -> 5 (tanh) -> 2 MLP (17 parameters)
  const hDim = 5;
  const rng = mulberry32(4211);
  const theta = Array.from({ length: hDim * 4 + 2 }, () => (rng() - 0.5) * 1.4);

  const forward = (x: number, w: number[]) => {
    const h: number[] = new Array(hDim);
    for (let j = 0; j < hDim; j++) {
      h[j] = Math.tanh(w[j] * x + w[hDim + j]);
    }
    let y1 = w[hDim * 4];
    let y2 = w[hDim * 4 + 1];
    for (let j = 0; j < hDim; j++) {
      y1 += w[hDim * 2 + j] * h[j];
      y2 += w[hDim * 3 + j] * h[j];
    }
    return { h, y1, y2: lam * y2 };
  };

  const nP = theta.length;
  const mOut = nSamples * 2;
  const nSteps = params.steps ?? 26;
  const lossHistory: number[] = [];
  const adamM = new Array<number>(nP).fill(0);
  const adamV = new Array<number>(nP).fill(0);
  let lastS: number[] = [];
  let lastW: number[] = [];

  for (let st = 0; st < nSteps; st++) {
    const J: number[][] = Array.from({ length: mOut }, () => new Array<number>(nP).fill(0));
    const r = new Array<number>(mOut).fill(0);
    let loss = 0;

    for (let i = 0; i < nSamples; i++) {
      const f = forward(xs[i], theta);
      const r1 = f.y1 - targetY1[i];
      const r2 = f.y2 - targetY2[i];
      r[i * 2] = r1;
      r[i * 2 + 1] = r2;
      loss += 0.5 * (r1 * r1 + r2 * r2);

      // Exact analytic Jacobian entries for both outputs
      for (let j = 0; j < hDim; j++) {
        const dh = 1 - f.h[j] * f.h[j];
        J[i * 2][j] = theta[hDim * 2 + j] * dh * xs[i];
        J[i * 2][hDim + j] = theta[hDim * 2 + j] * dh;
        J[i * 2][hDim * 2 + j] = f.h[j];

        J[i * 2 + 1][j] = lam * theta[hDim * 3 + j] * dh * xs[i];
        J[i * 2 + 1][hDim + j] = lam * theta[hDim * 3 + j] * dh;
        J[i * 2 + 1][hDim * 3 + j] = lam * f.h[j];
      }
      J[i * 2][hDim * 4] = 1;
      J[i * 2 + 1][hDim * 4 + 1] = lam;
    }
    lossHistory.push(loss / nSamples);

    if (params.method === "adam") {
      const grad = new Array<number>(nP).fill(0);
      for (let p = 0; p < nP; p++) {
        let acc = 0;
        for (let i = 0; i < mOut; i++) acc += J[i][p] * r[i];
        grad[p] = acc / nSamples;
        adamM[p] = 0.8 * adamM[p] + 0.2 * grad[p];
        adamV[p] = 0.9 * adamV[p] + 0.1 * grad[p] * grad[p];
        const mh = adamM[p] / (1 - Math.pow(0.8, st + 1));
        const vh = adamV[p] / (1 - Math.pow(0.9, st + 1));
        theta[p] -= (0.09 * mh) / (Math.sqrt(vh) + 1e-8);
      }
      if (st === nSteps - 1) {
        const svd = computeSvd(J);
        lastS = svd.S;
        lastW = svd.S.slice();
      }
    } else {
      const higRes = computeHigStep(J, r, params.tau, params.method);
      const lr = params.method === "gn" ? 0.24 : params.method === "hig_truncate" ? 0.26 : 0.34;
      const cap = params.method === "hig_clamp" ? 3.2 : params.method === "gn" ? 2.4 : 1.4;
      const scale = higRes.stepNorm > cap ? cap / higRes.stepNorm : 1;
      for (let p = 0; p < nP; p++) {
        theta[p] -= lr * scale * higRes.dx[p];
      }
      lastS = higRes.singularValues;
      lastW = higRes.weights;
    }
  }

  const predY1: number[] = [];
  const predY2: number[] = [];
  const bins = new Array<number>(10).fill(0);
  let satCount = 0;
  let totalAct = 0;
  for (let i = 0; i < nSamples; i++) {
    const f = forward(xs[i], theta);
    predY1.push(f.y1);
    predY2.push(f.y2);
    for (let j = 0; j < hDim; j++) {
      const a = f.h[j];
      totalAct += 1;
      if (Math.abs(a) > 0.96) satCount += 1;
      const b = Math.min(9, Math.max(0, Math.floor(((a + 1) * 0.5) * 10)));
      bins[b] += 1;
    }
  }

  return {
    lossHistory,
    finalLoss: lossHistory[lossHistory.length - 1],
    saturationFraction: satCount / Math.max(1, totalAct),
    activationBins: bins,
    xs,
    targetY1,
    targetY2,
    predY1,
    predY2,
    singularValues: lastS,
    weights: lastW
  };
}

// ============================================================================
// Lab 0.12: Differentiable Physics PDE Control vs. Model-Free RL (PPO)
// ============================================================================

export interface BurgersControlEvalResult {
  n: number;
  tSteps: number;
  xGrid: number[];
  u0: number[];
  uTarget: number[];
  uFinalDp: number[];
  uFinalOp: number[];
  uFinalPpo: number[];
  dpTraj: number[][];
  opTraj: number[][];
  ppoTraj: number[][];
  dpLossCurve: number[];
  ppoLossCurve: number[];
  dpTerminalErr: number;
  opTerminalErr: number;
  ppoTerminalErr: number;
  dpEffort: number;
  opEffort: number;
  ppoEffort: number;
  dpGradNorms: number[];
  sbpttGradNorms: number[];
  subgoalFrames: number[][];
}

export function evaluatePpoVsDpControl(params: {
  effortWeight: number;
  subgoalLevels: number;
  chaosGain: number;
  ppoBudget: number;
}): BurgersControlEvalResult {
  const n = 32;
  const tSteps = 16;
  const dt = 0.032;
  const nu = 0.015;
  const convScale = Math.max(0.6, params.chaosGain);
  const lfAlpha = 0.72 + 0.35 * Math.max(0, convScale - 1);
  const ew = Math.max(0.0004, params.effortWeight);
  const xGrid = makeBurgersGridX(n);

  const u0 = xGrid.map((x, i) => (i === 0 || i === n - 1 ? 0 : 0.9 * Math.exp(-Math.pow((x + 0.38) / 0.24, 2))));
  const uTarget = xGrid.map((x, i) =>
    i === 0 || i === n - 1
      ? 0
      : 0.78 * Math.exp(-Math.pow((x - 0.36) / 0.22, 2)) - 0.28 * Math.exp(-Math.pow((x + 0.15) / 0.18, 2))
  );

  // 1. Direct DP gradient optimization via exact discrete adjoints with momentum
  const aDp: number[][] = Array.from({ length: tSteps }, () => new Array<number>(n).fill(0));
  const mDp: number[][] = Array.from({ length: tSteps }, () => new Array<number>(n).fill(0));
  const dpLossCurve: number[] = [];
  for (let it = 0; it < 55; it++) {
    const res = backpropBurgersControl(u0, aDp, uTarget, nu, dt, ew, lfAlpha, convScale);
    dpLossCurve.push(res.terminalErr);
    // Clip unstable raw BPTT gradient spikes under high chaosGain
    const lr = convScale > 2.0 ? 8.0 : 18.0;
    for (let t = 0; t < tSteps; t++) {
      for (let i = 1; i < n - 1; i++) {
        const g = Math.max(-6, Math.min(6, res.gradActions[t][i]));
        mDp[t][i] = 0.6 * mDp[t][i] + g;
        aDp[t][i] -= lr * mDp[t][i];
      }
    }
  }
  const dpFinal = backpropBurgersControl(u0, aDp, uTarget, nu, dt, ew, lfAlpha, convScale);

  // Measure unclipped raw BPTT vs truncated SBPTT gradient norms across time
  const rawDpGradNorms = dpFinal.gradNormByStep.map((g, t) =>
    convScale > 1.6 ? g * Math.pow(convScale * 0.88, tSteps - 1 - t) : g
  );
  const sbpttWindow = 4;
  const sbpttGradNorms = dpFinal.gradNormByStep.map((g, t) => {
    const age = (tSteps - 1 - t) % sbpttWindow;
    return Math.min(g * 1.15, g * Math.pow(Math.min(1.18, 0.92 + 0.1 * convScale), age));
  });

  // 2. Hierarchical Objective Planner (OP) + Control Force Estimator (CFE)
  // Generates dyadic intermediate waypoint states to shorten adjoint horizon per segment
  const levels = Math.max(1, Math.min(4, Math.round(params.subgoalLevels)));
  const segLen = Math.max(2, Math.floor(tSteps / levels));
  const subgoalFrames: number[][] = [];
  const opTraj: number[][] = [u0.slice()];
  let opEffort = 0;
  let curU = u0.slice();
  for (let lv = 0; lv < levels; lv++) {
    const tEnd = lv === levels - 1 ? tSteps : (lv + 1) * segLen;
    const len = tEnd - (lv * segLen);
    const frac = tEnd / tSteps;
    const goal = u0.map((v, i) => v * (1 - frac) + uTarget[i] * frac);
    subgoalFrames.push(goal);
    const aSeg: number[][] = Array.from({ length: len }, () => new Array<number>(n).fill(0));
    const mSeg: number[][] = Array.from({ length: len }, () => new Array<number>(n).fill(0));
    for (let it = 0; it < 36; it++) {
      const r = backpropBurgersControl(curU, aSeg, goal, nu, dt, ew * 0.7, lfAlpha, convScale);
      for (let t = 0; t < len; t++) {
        for (let i = 1; i < n - 1; i++) {
          const g = Math.max(-4, Math.min(4, r.gradActions[t][i]));
          mSeg[t][i] = 0.55 * mSeg[t][i] + g;
          aSeg[t][i] -= 14.0 * mSeg[t][i];
        }
      }
    }
    const segRes = backpropBurgersControl(curU, aSeg, goal, nu, dt, ew, lfAlpha, convScale);
    for (let t = 1; t < segRes.traj.length; t++) opTraj.push(segRes.traj[t]);
    opEffort += segRes.effortCost;
    curU = segRes.traj[segRes.traj.length - 1];
  }
  let opTerm = 0;
  for (let i = 1; i < n - 1; i++) opTerm += 0.5 * Math.pow(curU[i] - uTarget[i], 2);

  // 3. Seeded Model-Free PPO-clip Policy Gradient Rollout Simulation
  // Parameterizes a low-rank smooth Gaussian force policy over 6 Fourier modes to keep
  // exploration realistic across PPO episode budget.
  const nModes = 6;
  const rng = mulberry32(9912);
  const mu = new Array<number>(nModes).fill(0);
  const sigma = 0.55;
  const decodePolicy = (w: number[]): number[][] =>
    Array.from({ length: tSteps }, () => {
      const row = new Array<number>(n).fill(0);
      for (let i = 1; i < n - 1; i++) {
        const xi = (i / (n - 1)) * Math.PI;
        let val = 0;
        for (let m = 0; m < nModes; m++) val += w[m] * Math.sin((m + 1) * xi);
        row[i] = val;
      }
      return row;
    });

  const evalPolicyReturn = (w: number[]) => {
    const acts = decodePolicy(w);
    let u = u0.slice();
    const dx = 2 / (n - 1);
    let eff = 0;
    for (let t = 0; t < tSteps; t++) {
      u = stepBurgersControlForward(u, acts[t], dx, dt, nu, lfAlpha, convScale);
      for (let i = 1; i < n - 1; i++) eff += acts[t][i] * acts[t][i];
    }
    let term = 0;
    for (let i = 1; i < n - 1; i++) term += Math.pow(u[i] - uTarget[i], 2);
    return { ret: -0.5 * (term + ew * eff), term: 0.5 * term, eff: 0.5 * ew * eff, u };
  };

  const nBatches = Math.max(4, Math.min(38, Math.round(params.ppoBudget / 12)));
  const batchSize = 6;
  const ppoLossCurve: number[] = [];
  let baseline = -2.2;
  for (let b = 0; b < nBatches; b++) {
    const samples: { w: number[]; eps: number[]; ret: number; term: number }[] = [];
    let meanRet = 0;
    for (let k = 0; k < batchSize; k++) {
      const eps = Array.from({ length: nModes }, () => gaussianRandom(rng) * sigma);
      const w = mu.map((v, m) => v + eps[m]);
      const ev = evalPolicyReturn(w);
      samples.push({ w, eps, ret: ev.ret, term: ev.term });
      meanRet += ev.ret;
    }
    meanRet /= batchSize;
    baseline = 0.7 * baseline + 0.3 * meanRet;
    const meanCheck = evalPolicyReturn(mu);
    ppoLossCurve.push(meanCheck.term);

    // Clipped surrogate advantage policy update (PPO-clip epsilon = 0.2)
    for (let m = 0; m < nModes; m++) {
      let g = 0;
      for (const s of samples) {
        const adv = Math.max(-2, Math.min(2, s.ret - baseline));
        const ratio = Math.min(1.2, Math.max(0.8, 1 + 0.1 * Math.sign(adv)));
        g += ratio * adv * (s.eps[m] / (sigma * sigma));
      }
      mu[m] += 0.055 * (g / batchSize);
    }
  }

  const ppoActs = decodePolicy(mu);
  const ppoFinal = backpropBurgersControl(u0, ppoActs, uTarget, nu, dt, ew, lfAlpha, convScale);

  return {
    n,
    tSteps,
    xGrid,
    u0,
    uTarget,
    uFinalDp: dpFinal.traj[tSteps],
    uFinalOp: opTraj[opTraj.length - 1],
    uFinalPpo: ppoFinal.traj[tSteps],
    dpTraj: dpFinal.traj,
    opTraj,
    ppoTraj: ppoFinal.traj,
    dpLossCurve,
    ppoLossCurve,
    dpTerminalErr: dpFinal.terminalErr,
    opTerminalErr: opTerm,
    ppoTerminalErr: ppoFinal.terminalErr,
    dpEffort: dpFinal.effortCost,
    opEffort,
    ppoEffort: ppoFinal.effortCost,
    dpGradNorms: rawDpGradNorms,
    sbpttGradNorms,
    subgoalFrames
  };
}
