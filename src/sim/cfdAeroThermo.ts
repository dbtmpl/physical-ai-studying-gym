// Pure Aero-Thermo CFD, Vortex-Panel + Thwaites Boundary Layer, Quasi-1D Nozzle / Turbomachinery,
// and Spectral LES + Heavy-Tailed SA Eddy-Viscosity SGD Solvers.
// Zero DOM/Canvas dependencies — strictly pure deterministic TypeScript.

export const GAMMA_AIR = 1.4;
export const R_AIR = 287.0; // J / (kg * K)
export const CP_AIR = (GAMMA_AIR * R_AIR) / (GAMMA_AIR - 1); // 1004.5 J / (kg * K)

/** Deterministic 32-bit PRNG (Mulberry32). */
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

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ============================================================================
// SECTION 1: 2D Vortex-Panel Airfoil + Thwaites / Howarth / Pohlhausen BL
// ============================================================================

export interface AirfoilGeometry {
  /** Closed-TE airfoil vertices ordered clockwise: TE -> lower -> LE -> upper -> TE */
  x: number[];
  y: number[];
  /** Chordwise x/c for upper surface (LE -> TE) and lower surface (LE -> TE) */
  xcUpper: number[];
  yUpper: number[];
  xcLower: number[];
  yLower: number[];
  camberPct: number;
  camberPosTenths: number;
  thicknessPct: number;
}

/**
 * Generates a closed-trailing-edge NACA 4-digit cambered airfoil using cosine clustering.
 * Vertices are ordered clockwise from trailing edge (1,0) -> lower -> LE (0,0) -> upper -> TE (1,0).
 */
export function generateNaca4Airfoil(opts: {
  camberPct: number;
  camberPosTenths?: number;
  thicknessPct: number;
  nPanels?: number;
}): AirfoilGeometry {
  const m = clamp(opts.camberPct, 0, 9) / 100;
  const p = clamp(opts.camberPosTenths ?? 4, 1.5, 7) / 10;
  const t = clamp(opts.thicknessPct, 4, 24) / 100;
  const nPanels = Math.max(24, Math.round((opts.nPanels ?? 44) / 2) * 2);
  const half = nPanels / 2;

  const evalSurface = (xc: number) => {
    const x = clamp(xc, 0, 1);
    // Standard closed-TE NACA thickness distribution (-0.1036 x^4 closes TE cleanly)
    const yt =
      5 *
      t *
      (0.2969 * Math.sqrt(x) -
        0.126 * x -
        0.3516 * x * x +
        0.2843 * x * x * x -
        0.1036 * x * x * x * x);
    let yc = 0;
    let dyc = 0;
    if (m > 1e-7) {
      if (x < p) {
        yc = (m / (p * p)) * (2 * p * x - x * x);
        dyc = ((2 * m) / (p * p)) * (p - x);
      } else {
        yc = (m / ((1 - p) * (1 - p))) * (1 - 2 * p + 2 * p * x - x * x);
        dyc = ((2 * m) / ((1 - p) * (1 - p))) * (p - x);
      }
    }
    const theta = Math.atan(dyc);
    return {
      xu: x - yt * Math.sin(theta),
      yu: yc + yt * Math.cos(theta),
      xl: x + yt * Math.sin(theta),
      yl: yc - yt * Math.cos(theta)
    };
  };

  const x: number[] = [];
  const y: number[] = [];
  const xcUpper: number[] = [];
  const yUpper: number[] = [];
  const xcLower: number[] = [];
  const yLower: number[] = [];

  // Lower surface: TE (i=0) -> LE (i=half)
  for (let i = 0; i <= half; i++) {
    const beta = (Math.PI * i) / half;
    const xc = 0.5 * (1 + Math.cos(beta)); // 1 -> 0
    const pt = evalSurface(xc);
    if (i === 0) {
      x.push(1.0);
      y.push(0.0);
    } else if (i === half) {
      x.push(0.0);
      y.push(0.0);
    } else {
      x.push(pt.xl);
      y.push(pt.yl);
    }
  }

  // Upper surface: LE (i=1) -> TE (i=half)
  for (let i = 1; i <= half; i++) {
    const beta = (Math.PI * i) / half;
    const xc = 0.5 * (1 - Math.cos(beta)); // 0 -> 1
    const pt = evalSurface(xc);
    if (i === half) {
      x.push(1.0);
      y.push(0.0);
    } else {
      x.push(pt.xu);
      y.push(pt.yu);
    }
  }

  for (let i = 0; i <= half; i++) {
    const beta = (Math.PI * i) / half;
    const xc = 0.5 * (1 - Math.cos(beta));
    const pt = evalSurface(xc);
    xcUpper.push(pt.xu);
    yUpper.push(pt.yu);
    xcLower.push(pt.xl);
    yLower.push(pt.yl);
  }

  return {
    x,
    y,
    xcUpper,
    yUpper,
    xcLower,
    yLower,
    camberPct: opts.camberPct,
    camberPosTenths: opts.camberPosTenths ?? 4,
    thicknessPct: opts.thicknessPct
  };
}

/**
 * Dense Gaussian elimination with partial pivoting for Ax = b.
 */
export function solveDenseLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(M[row][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = row;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const diag = Math.abs(M[col][col]) < 1e-14 ? (M[col][col] >= 0 ? 1e-14 : -1e-14) : M[col][col];
    for (let row = col + 1; row < n; row++) {
      const factor = M[row][col] / diag;
      if (factor === 0) continue;
      for (let k = col; k <= n; k++) {
        M[row][k] -= factor * M[col][k];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let row = n - 1; row >= 0; row--) {
    let sum = M[row][n];
    for (let col = row + 1; col < n; col++) {
      sum -= M[row][col] * x[col];
    }
    x[row] = sum / M[row][row];
  }
  return x;
}

export interface VortexPanelResult {
  aoaDeg: number;
  nPanels: number;
  geometry: AirfoilGeometry;
  xcMid: number[];
  ycMid: number[];
  panelLen: number[];
  panelTheta: number[];
  /** Signed tangential velocity along clockwise panel tangent (upper > 0, lower < 0) */
  ut: number[];
  /** Unsigned inviscid edge velocity Ue / U_inf */
  ueOverUinf: number[];
  cp: number[];
  /** |U_t,0 + U_t,N-1| / U_inf — should be ~0 by Kutta condition */
  kuttaResidual: number;
  /** Non-dimensional circulation Gamma / (U_inf * c) */
  gammaCirc: number;
  clKutta: number;
  clPressure: number;
  cdPressureInviscid: number;
  cmQuarterChord: number;
  stagnationPanelIdx: number;
  /** Upper surface marching from stagnation -> TE */
  sUpper: number[];
  xcUpper: number[];
  ycUpper: number[];
  ueUpper: number[];
  cpUpper: number[];
  /** Lower surface marching from stagnation -> TE */
  sLower: number[];
  xcLower: number[];
  ycLower: number[];
  ueLower: number[];
  cpLower: number[];
}

/**
 * 2D Hess-Smith constant-source + constant-vortex panel solver with exact Kutta condition.
 * Enforces zero normal velocity at all N panel midpoints and U_{t,0} + U_{t,N-1} = 0 at TE.
 */
export function solveVortexPanelAirfoil(opts: {
  aoaDeg: number;
  camberPct?: number;
  thicknessPct?: number;
  nPanels?: number;
  uInf?: number;
}): VortexPanelResult {
  const aoaDeg = clamp(opts.aoaDeg, -14, 22);
  const alpha = (aoaDeg * Math.PI) / 180;
  const uInf = opts.uInf ?? 1.0;
  const geom = generateNaca4Airfoil({
    camberPct: opts.camberPct ?? 2.0,
    thicknessPct: opts.thicknessPct ?? 12.0,
    nPanels: opts.nPanels ?? 44
  });

  const N = geom.x.length - 1;
  const xcMid = new Array<number>(N);
  const ycMid = new Array<number>(N);
  const panelLen = new Array<number>(N);
  const panelTheta = new Array<number>(N);

  for (let i = 0; i < N; i++) {
    const dx = geom.x[i + 1] - geom.x[i];
    const dy = geom.y[i + 1] - geom.y[i];
    xcMid[i] = 0.5 * (geom.x[i] + geom.x[i + 1]);
    ycMid[i] = 0.5 * (geom.y[i] + geom.y[i + 1]);
    panelLen[i] = Math.hypot(dx, dy);
    panelTheta[i] = Math.atan2(dy, dx);
  }

  // Influence matrices: normal and tangential induced velocities per unit q_j and gamma
  const An = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  const At = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  const Bn = new Array<number>(N).fill(0);
  const Bt = new Array<number>(N).fill(0);
  const inv2Pi = 1 / (2 * Math.PI);

  for (let i = 0; i < N; i++) {
    const ti = panelTheta[i];
    const xi = xcMid[i];
    const yi = ycMid[i];

    let sumVortexN = 0;
    let sumVortexT = 0;

    for (let j = 0; j < N; j++) {
      if (i === j) {
        // Self-influence from fluid side (Y -> 0+)
        An[i][j] = 0.5;
        At[i][j] = 0.0;
        sumVortexN += 0.0;
        sumVortexT += 0.5;
      } else {
        const tj = panelTheta[j];
        const lj = panelLen[j];
        const dx = xi - geom.x[j];
        const dy = yi - geom.y[j];
        const cosTj = Math.cos(tj);
        const sinTj = Math.sin(tj);

        const X = dx * cosTj + dy * sinTj;
        const Y = -dx * sinTj + dy * cosTj;
        const r1Sq = Math.max(1e-24, X * X + Y * Y);
        const r2Sq = Math.max(1e-24, (X - lj) * (X - lj) + Y * Y);

        const lnR1R2 = 0.5 * Math.log(r1Sq / r2Sq);
        const beta = Math.atan2(Y * lj, X * (X - lj) + Y * Y);

        // Local velocities induced by unit source and unit clockwise vortex
        const us = inv2Pi * lnR1R2;
        const vs = inv2Pi * beta;
        const uv = inv2Pi * beta;
        const vv = -inv2Pi * lnR1R2;

        const dTheta = ti - tj;
        const cosD = Math.cos(dTheta);
        const sinD = Math.sin(dTheta);

        // Project onto panel i normal n_i and tangent t_i
        // n_i . t_j = -sin(ti - tj), n_i . n_j = cos(ti - tj)
        // t_i . t_j = cos(ti - tj),  t_i . n_j = sin(ti - tj)
        An[i][j] = -us * sinD + vs * cosD;
        At[i][j] = us * cosD + vs * sinD;

        sumVortexN += -uv * sinD + vv * cosD;
        sumVortexT += uv * cosD + vv * sinD;
      }
    }
    Bn[i] = sumVortexN;
    Bt[i] = sumVortexT;
  }

  // Assemble (N+1) x (N+1) system
  const sysA = Array.from({ length: N + 1 }, () => new Array<number>(N + 1).fill(0));
  const sysB = new Array<number>(N + 1).fill(0);
  const cosA = Math.cos(alpha);
  const sinA = Math.sin(alpha);

  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      sysA[i][j] = An[i][j];
    }
    sysA[i][N] = Bn[i];
    // -U_inf . n_i = -U_inf * (-cos(alpha)*sin(ti) + sin(alpha)*cos(ti)) = U_inf * sin(ti - alpha)
    sysB[i] = uInf * Math.sin(panelTheta[i] - alpha);
  }

  // Kutta condition: U_{t,0} + U_{t,N-1} = 0
  for (let j = 0; j < N; j++) {
    sysA[N][j] = At[0][j] + At[N - 1][j];
  }
  sysA[N][N] = Bt[0] + Bt[N - 1];
  const t0x = Math.cos(panelTheta[0]);
  const t0y = Math.sin(panelTheta[0]);
  const tNx = Math.cos(panelTheta[N - 1]);
  const tNy = Math.sin(panelTheta[N - 1]);
  sysB[N] = -uInf * (cosA * (t0x + tNx) + sinA * (t0y + tNy));

  const sol = solveDenseLinearSystem(sysA, sysB);
  const q = sol.slice(0, N);
  const gamma = sol[N];

  const ut = new Array<number>(N);
  const ueOverUinf = new Array<number>(N);
  const cp = new Array<number>(N);

  for (let i = 0; i < N; i++) {
    let vTan = uInf * (cosA * Math.cos(panelTheta[i]) + sinA * Math.sin(panelTheta[i]));
    for (let j = 0; j < N; j++) {
      vTan += At[i][j] * q[j];
    }
    vTan += Bt[i] * gamma;
    ut[i] = vTan;
    const ratio = Math.abs(vTan) / uInf;
    ueOverUinf[i] = ratio;
    cp[i] = 1 - ratio * ratio;
  }

  const kuttaResidual = Math.abs(ut[0] + ut[N - 1]) / uInf;

  // Compute total clockwise circulation Gamma = gamma * perimeter
  let perimeter = 0;
  let cxForce = 0;
  let cyForce = 0;
  let cmQuarterChord = 0;

  for (let i = 0; i < N; i++) {
    const li = panelLen[i];
    perimeter += li;
    const nx = -Math.sin(panelTheta[i]);
    const ny = Math.cos(panelTheta[i]);
    const fx = -cp[i] * nx * li;
    const fy = -cp[i] * ny * li;
    cxForce += fx;
    cyForce += fy;
    cmQuarterChord += (xcMid[i] - 0.25) * (-fy) + ycMid[i] * fx;
  }

  const gammaCirc = (gamma * perimeter) / uInf;
  const clKutta = 2 * gammaCirc;
  const clPressure = cyForce * cosA - cxForce * sinA;
  const cdPressureInviscid = cyForce * sinA + cxForce * cosA;

  // Locate stagnation point where ut crosses from negative (lower surface) to positive (upper surface)
  let stagIdx = Math.floor(N / 2);
  let bestScore = Infinity;
  for (let i = Math.floor(N * 0.2); i < Math.floor(N * 0.8); i++) {
    if (ut[i] <= 0 && ut[i + 1] >= 0) {
      const score = Math.abs(ut[i]) + Math.abs(ut[i + 1]);
      if (score < bestScore) {
        bestScore = score;
        stagIdx = Math.abs(ut[i]) < Math.abs(ut[i + 1]) ? i : i + 1;
      }
    }
  }
  if (bestScore === Infinity) {
    for (let i = Math.floor(N * 0.2); i < Math.floor(N * 0.8); i++) {
      if (Math.abs(ut[i]) < bestScore) {
        bestScore = Math.abs(ut[i]);
        stagIdx = i;
      }
    }
  }

  // Build upper surface stream (stagnation -> TE, index stagIdx+1 .. N-1)
  const sUpper: number[] = [0];
  const xcUpper: number[] = [xcMid[stagIdx]];
  const ycUpper: number[] = [ycMid[stagIdx]];
  const ueUpper: number[] = [0];
  const cpUpper: number[] = [1.0];

  let sAcc = 0;
  for (let i = stagIdx; i < N; i++) {
    if (i > stagIdx) {
      sAcc += Math.hypot(xcMid[i] - xcMid[i - 1], ycMid[i] - ycMid[i - 1]);
      sUpper.push(sAcc);
      xcUpper.push(xcMid[i]);
      ycUpper.push(ycMid[i]);
      const ue = Math.max(0.02, ueOverUinf[i]);
      ueUpper.push(ue);
      cpUpper.push(cp[i]);
    }
  }

  // Build lower surface stream (stagnation -> TE, index stagIdx-1 .. 0)
  const sLower: number[] = [0];
  const xcLower: number[] = [xcMid[stagIdx]];
  const ycLower: number[] = [ycMid[stagIdx]];
  const ueLower: number[] = [0];
  const cpLower: number[] = [1.0];

  sAcc = 0;
  for (let i = stagIdx - 1; i >= 0; i--) {
    sAcc += Math.hypot(xcMid[i] - xcMid[i + 1], ycMid[i] - ycMid[i + 1]);
    sLower.push(sAcc);
    xcLower.push(xcMid[i]);
    ycLower.push(ycMid[i]);
    const ue = Math.max(0.02, ueOverUinf[i]);
    ueLower.push(ue);
    cpLower.push(cp[i]);
  }

  return {
    aoaDeg,
    nPanels: N,
    geometry: geom,
    xcMid,
    ycMid,
    panelLen,
    panelTheta,
    ut,
    ueOverUinf,
    cp,
    kuttaResidual,
    gammaCirc,
    clKutta,
    clPressure,
    cdPressureInviscid,
    cmQuarterChord,
    stagnationPanelIdx: stagIdx,
    sUpper,
    xcUpper,
    ycUpper,
    ueUpper,
    cpUpper,
    sLower,
    xcLower,
    ycLower,
    ueLower,
    cpLower
  };
}

export interface ThwaitesBLProfile {
  s: number[];
  ueOverUinf: number[];
  thetaOverC: number[];
  deltaStarOverC: number[];
  shapeFactorH: number[];
  lambdaTheta: number[];
  cf: number[];
  separated: boolean;
  sepIndex: number | null;
  sSep: number | null;
  transitionIndex: number | null;
  isTurbulent: boolean[];
}

function thwaitesL(lambda: number): number {
  const lam = clamp(lambda, -0.095, 0.25);
  if (lam >= 0) {
    return 0.22 + 1.57 * lam - 1.8 * lam * lam;
  }
  return 0.22 + 1.402 * lam + (0.018 * lam) / (lam + 0.107);
}

function thwaitesH(lambda: number): number {
  const lam = clamp(lambda, -0.095, 0.25);
  if (lam >= 0) {
    return 2.61 - 3.75 * lam + 5.24 * lam * lam;
  }
  return 2.088 + 0.0731 / (lam + 0.14);
}

/**
 * Thwaites' integral laminar boundary-layer solver with optional Michel/Head turbulent transition.
 * Computes theta^2(s) = (0.45 * nu / Ue^6) * int_0^s Ue^5 dxi, lambda_theta = (theta^2 / nu) * dUe/ds,
 * and laminar separation at lambda_theta <= -0.09.
 */
export function solveThwaitesBL(opts: {
  s: number[];
  ueOverUinf: number[];
  reynolds: number;
  turbulentModel?: boolean;
}): ThwaitesBLProfile {
  const n = opts.s.length;
  const Re = Math.max(1e3, opts.reynolds);
  const nu = 1 / Re; // normalized with U_inf = 1, chord c = 1
  const s = opts.s;
  const ue = opts.ueOverUinf;

  const thetaOverC = new Array<number>(n).fill(0);
  const deltaStarOverC = new Array<number>(n).fill(0);
  const shapeFactorH = new Array<number>(n).fill(2.61);
  const lambdaTheta = new Array<number>(n).fill(0.075);
  const cf = new Array<number>(n).fill(0);
  const isTurbulent = new Array<boolean>(n).fill(false);

  if (n < 2) {
    return {
      s,
      ueOverUinf: ue,
      thetaOverC,
      deltaStarOverC,
      shapeFactorH,
      lambdaTheta,
      cf,
      separated: false,
      sepIndex: null,
      sSep: null,
      transitionIndex: null,
      isTurbulent
    };
  }

  let intUe5 = 0;
  let separated = false;
  let sepIndex: number | null = null;
  let sSep: number | null = null;
  let transitionIndex: number | null = null;
  let inTurb = false;
  let h1 = 4.5; // Head entrainment shape factor H1

  // Stagnation point initialization (s = 0, lambda = 0.075)
  const ds0 = Math.max(1e-6, s[1] - s[0]);
  const due0 = Math.max(1e-3, (ue[1] - ue[0]) / ds0);
  thetaOverC[0] = Math.sqrt((0.075 * nu) / due0);
  lambdaTheta[0] = 0.075;
  shapeFactorH[0] = thwaitesH(0.075);
  deltaStarOverC[0] = shapeFactorH[0] * thetaOverC[0];
  cf[0] = 0;

  for (let i = 1; i < n; i++) {
    const ds = Math.max(1e-7, s[i] - s[i - 1]);
    const uePrev = ue[i - 1];
    const ueCurr = ue[i];
    intUe5 += 0.5 * (Math.pow(uePrev, 5) + Math.pow(ueCurr, 5)) * ds;

    // Velocity derivative dUe/ds (central interior, backward at end)
    let dUeds: number;
    if (i < n - 1) {
      dUeds = (ue[i + 1] - ue[i - 1]) / Math.max(1e-7, s[i + 1] - s[i - 1]);
    } else {
      dUeds = (ue[i] - ue[i - 1]) / ds;
    }

    if (!inTurb) {
      const ueSafe = Math.max(0.03, ueCurr);
      const thetaSq = (0.45 * nu * intUe5) / Math.pow(ueSafe, 6);
      const theta = Math.sqrt(Math.max(1e-16, thetaSq));
      const lam = (thetaSq / nu) * dUeds;

      thetaOverC[i] = theta;
      lambdaTheta[i] = lam;

      // Check Michel transition if turbulent BL option enabled
      if (opts.turbulentModel && i >= 2) {
        const reS = ueSafe * s[i] * Re;
        const reTheta = ueSafe * theta * Re;
        const michelLimit = 1.174 * (1 + 22400 / Math.max(100, reS)) * Math.pow(Math.max(100, reS), 0.46);
        if (reTheta >= michelLimit || lam <= -0.075) {
          inTurb = true;
          transitionIndex = i;
          h1 = 4.8; // initial turbulent H1 corresponding to H ~ 1.4
        }
      }

      if (!inTurb) {
        if (lam <= -0.09 && !separated) {
          separated = true;
          sepIndex = i;
          // Linear interpolation for exact crossing at lambda = -0.09
          const prevLam = lambdaTheta[i - 1];
          const frac = prevLam > -0.09 && prevLam !== lam ? clamp((prevLam + 0.09) / (prevLam - lam), 0, 1) : 1;
          sSep = s[i - 1] + frac * ds;
        }

        if (separated) {
          shapeFactorH[i] = 3.8;
          deltaStarOverC[i] = shapeFactorH[i] * theta;
          cf[i] = 0;
        } else {
          const H = thwaitesH(lam);
          const lVal = thwaitesL(lam);
          shapeFactorH[i] = H;
          deltaStarOverC[i] = H * theta;
          cf[i] = Math.max(0, ((2 * nu * ueSafe) / theta) * lVal);
        }
      }
    }

    if (inTurb) {
      isTurbulent[i] = true;
      const ueSafe = Math.max(0.05, ueCurr);
      const prevTheta = Math.max(1e-7, thetaOverC[i - 1]);
      // Ludwieg-Tillmann skin friction & Head's entrainment step
      const hFromH1 = (valH1: number) => 1.1 + 0.86 * Math.pow(Math.max(0.2, valH1 - 3.3), -0.777);
      const Hprev = clamp(hFromH1(h1), 1.25, 3.0);
      const reThetaPrev = Math.max(80, uePrev * prevTheta * Re);
      const cfPrev = 0.246 * Math.pow(10, -0.678 * Hprev) * Math.pow(reThetaPrev, -0.268);

      // Momentum integral ODE: d(theta)/ds = cf/2 - (H + 2) * (theta / Ue) * dUe/ds
      const dThetaDs = 0.5 * cfPrev - ((Hprev + 2) * prevTheta * dUeds) / ueSafe;
      const theta = Math.max(prevTheta * 0.8, prevTheta + dThetaDs * ds);

      // Head entrainment: d(Ue * theta * H1)/ds = Ue * 0.0306 * (H1 - 3)^(-0.6169)
      const ent = 0.0306 * Math.pow(Math.max(0.25, h1 - 3.0), -0.6169);
      const dH1Ds = (ent - h1 * (dThetaDs + (prevTheta * dUeds) / ueSafe)) / theta;
      h1 = clamp(h1 + dH1Ds * ds, 3.4, 10.5);

      const H = clamp(hFromH1(h1), 1.25, 3.2);
      const reTheta = Math.max(80, ueSafe * theta * Re);
      const cfLoc = 0.246 * Math.pow(10, -0.678 * H) * Math.pow(reTheta, -0.268);

      thetaOverC[i] = theta;
      shapeFactorH[i] = H;
      deltaStarOverC[i] = H * theta;
      // Map adverse gradient into effective lambda for Pohlhausen visualization
      lambdaTheta[i] = clamp(((theta * theta) / nu) * dUeds * 0.04, -0.15, 0.12);

      if (H >= 2.38 && !separated) {
        separated = true;
        sepIndex = i;
        sSep = s[i];
      }
      cf[i] = separated ? 0 : Math.max(0, cfLoc * ueSafe * ueSafe);
    }
  }

  return {
    s,
    ueOverUinf: ue,
    thetaOverC,
    deltaStarOverC,
    shapeFactorH,
    lambdaTheta,
    cf,
    separated,
    sepIndex,
    sSep,
    transitionIndex,
    isTurbulent
  };
}

export interface HowarthBenchmarkResult {
  xOverL: number[];
  ueOverU0: number[];
  lambdaNumeric: number[];
  lambdaAnalytic: number[];
  thetaScaled: number[];
  cfScaled: number[];
  /** Numerical Thwaites separation x/L (target ~ 0.1231) */
  xSepOverL: number;
  /** Exact closed-form Thwaites separation 1 - 2.2^(-1/6) = 0.12314... */
  xSepExact: number;
  lambdaAtSep: number;
}

/**
 * Exact Howarth linear-deceleration ramp benchmark: Ue(x) = U0 * (1 - x/L).
 * Classical Thwaites benchmark separating at x/L = 1 - 2.2^(-1/6) ~= 0.1231 (~0.12).
 */
export function solveThwaitesHowarth(opts?: {
  nPoints?: number;
  u0?: number;
  length?: number;
  nu?: number;
}): HowarthBenchmarkResult {
  const n = Math.max(101, opts?.nPoints ?? 501);
  const u0 = opts?.u0 ?? 10.0;
  const L = opts?.length ?? 1.0;
  const nu = opts?.nu ?? 1.5e-5;
  const xMax = 0.35;

  const xOverL = new Array<number>(n);
  const ueOverU0 = new Array<number>(n);
  const lambdaNumeric = new Array<number>(n);
  const lambdaAnalytic = new Array<number>(n);
  const thetaScaled = new Array<number>(n);
  const cfScaled = new Array<number>(n);

  let intUe5 = 0;
  let xSepOverL = xMax;
  let foundSep = false;
  const dx = (xMax * L) / (n - 1);

  for (let i = 0; i < n; i++) {
    const xi = (i / (n - 1)) * xMax;
    xOverL[i] = xi;
    const ue = 1 - xi;
    ueOverU0[i] = ue;

    if (i > 0) {
      intUe5 += 0.5 * (Math.pow(ueOverU0[i - 1], 5) + Math.pow(ue, 5)) * (dx / L);
    }

    // theta^2 * U0 / (nu * L)
    const thetaSqNorm = (0.45 * intUe5) / Math.pow(ue, 6);
    thetaScaled[i] = Math.sqrt(Math.max(0, thetaSqNorm));

    // dUe/dx = -U0/L => lambda_theta = -thetaSqNorm
    const lamNum = -thetaSqNorm;
    const lamAna = -0.075 * (Math.pow(ue, -6) - 1);
    lambdaNumeric[i] = lamNum;
    lambdaAnalytic[i] = lamAna;
    cfScaled[i] = i === 0 ? 0 : (2 * ue * thwaitesL(lamNum)) / Math.max(1e-6, thetaScaled[i]);

    if (!foundSep && lamNum <= -0.09 && i > 0) {
      foundSep = true;
      const prev = lambdaNumeric[i - 1];
      const frac = clamp((prev + 0.09) / (prev - lamNum), 0, 1);
      xSepOverL = xOverL[i - 1] + frac * (xOverL[i] - xOverL[i - 1]);
    }
  }

  // Also ensure unused u0 doesn't drop scale semantics if needed
  void u0;
  const xSepExact = 1 - Math.pow(2.2, -1 / 6);

  return {
    xOverL,
    ueOverU0,
    lambdaNumeric,
    lambdaAnalytic,
    thetaScaled,
    cfScaled,
    xSepOverL,
    xSepExact,
    lambdaAtSep: -0.09
  };
}

export interface PohlhausenProfile {
  eta: number[];
  uOverUe: number[];
  lambdaPohlhausen: number;
  wallCurvatureNorm: number;
  inflectionEta: number | null;
  hasBackflow: boolean;
}

/**
 * Evaluates the 4th-order Pohlhausen near-wall velocity profile:
 * u/Ue = (2*eta - 2*eta^3 + eta^4) + (Lambda/6) * eta * (1 - eta)^3
 * with wall curvature d^2(u/Ue)/deta^2|_0 = -Lambda = (delta^2/(mu*Ue)) * dp/dx.
 */
export function evaluatePohlhausenProfile(opts: {
  lambdaTheta: number;
  separated?: boolean;
  nY?: number;
}): PohlhausenProfile {
  const nY = Math.max(21, opts.nY ?? 41);
  // Map Thwaites lambda_theta in [-0.09, 0.08] -> Pohlhausen Lambda in [-12, +10]
  // At lambda_theta = 0 => Lambda = 0; at lambda_theta = -0.09 => Lambda = -12
  let lambdaP: number;
  if (opts.separated) {
    // Separated wake backflow profile (Lambda < -12)
    lambdaP = clamp(-12 + (opts.lambdaTheta + 0.09) * 90, -21, -13.5);
  } else if (opts.lambdaTheta < 0) {
    lambdaP = clamp((opts.lambdaTheta / 0.09) * 12, -12, 0);
  } else {
    lambdaP = clamp((opts.lambdaTheta / 0.08) * 9.5, 0, 11);
  }

  const eta = new Array<number>(nY);
  const uOverUe = new Array<number>(nY);
  let hasBackflow = false;

  for (let i = 0; i < nY; i++) {
    const e = i / (nY - 1);
    eta[i] = e;
    const oneMinus = 1 - e;
    const val = 2 * e - 2 * e * e * e + e * e * e * e + (lambdaP / 6) * e * oneMinus * oneMinus * oneMinus;
    uOverUe[i] = val;
    if (i > 0 && val < -1e-4) {
      hasBackflow = true;
    }
  }

  // Inflection point where u''(eta) = 0 => -12*eta + 12*eta^2 + (Lambda/6)*(-6*(1-eta)^2 + 6*eta*(1-eta)) = 0
  let inflectionEta: number | null = null;
  if (lambdaP < 0) {
    const secondDeriv = (e: number) => -12 * e + 12 * e * e + lambdaP * (2 * e - 1) * (1 - e);
    for (let i = 1; i < nY; i++) {
      const d0 = secondDeriv(eta[i - 1]);
      const d1 = secondDeriv(eta[i]);
      if ((d0 <= 0 && d1 >= 0) || (d0 >= 0 && d1 <= 0)) {
        const f = Math.abs(d1 - d0) > 1e-12 ? Math.abs(d0) / Math.abs(d1 - d0) : 0.5;
        inflectionEta = eta[i - 1] + f * (eta[i] - eta[i - 1]);
        break;
      }
    }
  }

  return {
    eta,
    uOverUe,
    lambdaPohlhausen: lambdaP,
    wallCurvatureNorm: -lambdaP,
    inflectionEta,
    hasBackflow
  };
}

export interface AirfoilAeroBLResult {
  panel: VortexPanelResult;
  blUpper: ThwaitesBLProfile;
  blLower: ThwaitesBLProfile;
  cpUpperViscous: number[];
  cpLowerViscous: number[];
  xSepUpper: number | null;
  xSepLower: number | null;
  cl: number;
  cdFriction: number;
  cdPressure: number;
  cdTotal: number;
  lOverD: number;
  stalled: boolean;
}

/**
 * Full coupled 2D vortex-panel + upper/lower Thwaites (or Head/Michel turbulent) solver.
 */
export function solveAirfoilAeroBL(opts: {
  aoaDeg: number;
  camberPct: number;
  thicknessPct: number;
  reynolds: number;
  blRegime?: "laminar" | "turbulent";
  nPanels?: number;
}): AirfoilAeroBLResult {
  const panel = solveVortexPanelAirfoil({
    aoaDeg: opts.aoaDeg,
    camberPct: opts.camberPct,
    thicknessPct: opts.thicknessPct,
    nPanels: opts.nPanels ?? 44
  });

  const turb = opts.blRegime === "turbulent";
  const blUpper = solveThwaitesBL({
    s: panel.sUpper,
    ueOverUinf: panel.ueUpper,
    reynolds: opts.reynolds,
    turbulentModel: turb
  });
  const blLower = solveThwaitesBL({
    s: panel.sLower,
    ueOverUinf: panel.ueLower,
    reynolds: opts.reynolds,
    turbulentModel: turb
  });

  const xSepUpper = blUpper.sepIndex !== null ? panel.xcUpper[blUpper.sepIndex] : null;
  const xSepLower = blLower.sepIndex !== null ? panel.xcLower[blLower.sepIndex] : null;

  // Apply separation pressure plateau downstream of separation point
  const cpUpperViscous = [...panel.cpUpper];
  if (blUpper.sepIndex !== null) {
    const cpPlat = clamp(panel.cpUpper[blUpper.sepIndex], -1.2, 0.2);
    for (let i = blUpper.sepIndex + 1; i < cpUpperViscous.length; i++) {
      const f = (i - blUpper.sepIndex) / Math.max(1, cpUpperViscous.length - 1 - blUpper.sepIndex);
      cpUpperViscous[i] = cpPlat + f * (-0.25 - cpPlat) * 0.35;
    }
  }
  const cpLowerViscous = [...panel.cpLower];
  if (blLower.sepIndex !== null) {
    const cpPlat = clamp(panel.cpLower[blLower.sepIndex], -1.0, 0.3);
    for (let i = blLower.sepIndex + 1; i < cpLowerViscous.length; i++) {
      cpLowerViscous[i] = cpPlat;
    }
  }

  // Skin-friction drag from integrating Cf along upper & lower surfaces
  let cdFriction = 0;
  for (let i = 1; i < panel.sUpper.length; i++) {
    const ds = panel.sUpper[i] - panel.sUpper[i - 1];
    cdFriction += 0.5 * (blUpper.cf[i] + blUpper.cf[i - 1]) * ds;
  }
  for (let i = 1; i < panel.sLower.length; i++) {
    const ds = panel.sLower[i] - panel.sLower[i - 1];
    cdFriction += 0.5 * (blLower.cf[i] + blLower.cf[i - 1]) * ds;
  }

  // Squire-Young wake momentum thickness drag + separated wake pressure drag
  const thetaU = blUpper.thetaOverC[blUpper.thetaOverC.length - 1];
  const thetaL = blLower.thetaOverC[blLower.thetaOverC.length - 1];
  const ueTeU = Math.max(0.5, panel.ueUpper[panel.ueUpper.length - 1]);
  const ueTeL = Math.max(0.5, panel.ueLower[panel.ueLower.length - 1]);
  const hU = clamp(blUpper.shapeFactorH[blUpper.shapeFactorH.length - 1], 1.2, 3.5);
  const hL = clamp(blLower.shapeFactorH[blLower.shapeFactorH.length - 1], 1.2, 3.5);

  const cdSquireYoung =
    2 * thetaU * Math.pow(ueTeU, (hU + 5) * 0.5) +
    2 * thetaL * Math.pow(ueTeL, (hL + 5) * 0.5);

  // Separation wake penalty when upper separation moves forward of 75% chord
  const sepExtent = xSepUpper !== null ? clamp(0.88 - xSepUpper, 0, 0.85) : 0;
  const cdWakeSep = sepExtent > 0 ? 0.16 * Math.pow(sepExtent, 1.45) : 0;
  const cdTotal = Math.max(cdFriction * 1.15, cdSquireYoung + cdWakeSep);
  const cdPressure = Math.max(0.001, cdTotal - cdFriction);

  // Viscous lift attenuation when large separation collapses suction peak
  const liftRetention = sepExtent > 0 ? clamp(1 - 0.58 * Math.pow(sepExtent, 1.25), 0.32, 1.0) : 1.0;
  const cl = panel.clPressure * liftRetention;
  const lOverD = cl / Math.max(1e-4, cdTotal);
  const stalled = xSepUpper !== null && xSepUpper < 0.65;

  return {
    panel,
    blUpper,
    blLower,
    cpUpperViscous,
    cpLowerViscous,
    xSepUpper,
    xSepLower,
    cl,
    cdFriction,
    cdPressure,
    cdTotal,
    lOverD,
    stalled
  };
}

// ============================================================================
// SECTION 2: Quasi-1D Compressible Nozzle, Normal Shock, Mollier & VKI-LS59 KPIs
// ============================================================================

/**
 * Exact isentropic Area-Mach relation A/A*(M).
 */
export function areaMachRatio(mach: number, gamma = GAMMA_AIR): number {
  const M = Math.max(1e-9, mach);
  const gp1 = gamma + 1;
  const gm1 = gamma - 1;
  const term = (2 / gp1) * (1 + 0.5 * gm1 * M * M);
  return (1 / M) * Math.pow(term, gp1 / (2 * gm1));
}

/**
 * Solves A/A*(M) = areaRatio via safeguarded Newton-Raphson for either subsonic or supersonic branch.
 * Achieves round-trip accuracy < 1e-12.
 */
export function solveAreaMach(
  areaRatio: number,
  branch: "subsonic" | "supersonic",
  gamma = GAMMA_AIR
): number {
  if (areaRatio <= 1.0 + 1e-14) return 1.0;

  const gp1 = gamma + 1;
  const gm1 = gamma - 1;
  const target = areaRatio;

  let lo: number;
  let hi: number;
  let m: number;

  if (branch === "subsonic") {
    lo = 1e-7;
    hi = 1.0;
    const asymp = Math.pow(2 / gp1, gp1 / (2 * gm1)) / target;
    m = areaRatio < 1.05 ? 1 - Math.sqrt(0.5 * gp1 * (areaRatio - 1)) : clamp(asymp, 1e-5, 0.999);
  } else {
    lo = 1.0;
    hi = 30.0;
    while (areaMachRatio(hi, gamma) < target && hi < 500) {
      hi *= 2;
    }
    m = areaRatio < 1.05 ? 1 + Math.sqrt(0.5 * gp1 * (areaRatio - 1)) : Math.min(hi * 0.5, 1 + 1.2 * Math.sqrt(areaRatio - 1));
  }

  for (let iter = 0; iter < 60; iter++) {
    const val = areaMachRatio(m, gamma);
    const err = val - target;
    if (Math.abs(err) < 1e-13 * target) {
      return m;
    }

    if (branch === "subsonic") {
      if (err > 0) lo = m;
      else hi = m;
    } else {
      if (err < 0) lo = m;
      else hi = m;
    }

    // Exact analytic derivative d(A/A*)/dM
    const dAdM = (val * (m * m - 1)) / (m * (1 + 0.5 * gm1 * m * m));
    const mNew = Math.abs(dAdM) > 1e-15 ? m - err / dAdM : 0.5 * (lo + hi);
    if (mNew > lo && mNew < hi) {
      m = mNew;
    } else {
      m = 0.5 * (lo + hi);
    }
  }
  return m;
}

export interface NormalShockState {
  mach1: number;
  mach2: number;
  p2OverP1: number;
  rho2OverRho1: number;
  t2OverT1: number;
  p02OverP01: number;
  /** Specific entropy jump s2 - s1 = -R * ln(p02/p01) >= 0 [J/(kg*K)] */
  deltaS: number;
}

/**
 * Exact normal-shock Rankine-Hugoniot relations + stagnation pressure / entropy jump.
 */
export function solveNormalShock(
  mach1: number,
  gamma = GAMMA_AIR,
  rGas = R_AIR
): NormalShockState {
  if (mach1 <= 1.0) {
    return {
      mach1,
      mach2: mach1,
      p2OverP1: 1,
      rho2OverRho1: 1,
      t2OverT1: 1,
      p02OverP01: 1,
      deltaS: 0
    };
  }
  const m2 = mach1 * mach1;
  const gp1 = gamma + 1;
  const gm1 = gamma - 1;
  const p2OverP1 = 1 + ((2 * gamma) / gp1) * (m2 - 1);
  const rho2OverRho1 = (gp1 * m2) / (2 + gm1 * m2);
  const t2OverT1 = p2OverP1 / rho2OverRho1;
  const mach2 = Math.sqrt((1 + 0.5 * gm1 * m2) / (gamma * m2 - 0.5 * gm1));

  // Stagnation pressure ratio across normal shock:
  // p02/p01 = [((gamma+1) M1^2) / (2 + (gamma-1) M1^2)]^(gamma/(gamma-1)) * [(gamma+1)/(2 gamma M1^2 - (gamma-1))]^(1/(gamma-1))
  const p02OverP01 =
    Math.pow(rho2OverRho1, gamma / gm1) * Math.pow(1 / p2OverP1, 1 / gm1);
  const deltaS = -rGas * Math.log(Math.max(1e-12, p02OverP01));

  return {
    mach1,
    mach2,
    p2OverP1,
    rho2OverRho1,
    t2OverT1,
    p02OverP01,
    deltaS
  };
}

/**
 * Smooth converging-diverging nozzle area ratio A(nx) / A_throat for nx in [0, 1].
 * Throat is located at nx = 0.40 with A(0.40) / A_throat = 1.0.
 */
export function nozzleAreaRatio(
  nx: number,
  exitAreaRatio: number,
  inletAreaRatio = 2.2
): number {
  const x = clamp(nx, 0, 1);
  const xt = 0.4;
  if (x <= xt) {
    const u = x / xt; // 0 -> 1
    const s = 0.5 * (1 + Math.cos(Math.PI * u)); // 1 -> 0 smoothly
    return 1 + (inletAreaRatio - 1) * s;
  }
  const u = (x - xt) / (1 - xt); // 0 -> 1
  const s = 0.5 * (1 - Math.cos(Math.PI * u)); // 0 -> 1 smoothly
  return 1 + (exitAreaRatio - 1) * s;
}

export type NozzleRegime =
  | "subsonic"
  | "normal-shock"
  | "over-expanded"
  | "design-supersonic"
  | "under-expanded";

export interface Quasi1DNozzleResult {
  regime: NozzleRegime;
  pbRatio: number;
  pb1Critical: number;
  pb2ShockAtExit: number;
  pb3Design: number;
  exitAreaRatio: number;
  choked: boolean;
  /** Mass flow rate [kg/s] */
  mDot: number;
  /** Choked plateau mass flow rate [kg/s] */
  mDotChoked: number;
  /** Shock axial location nx in (0.40, 1.0] if regime === "normal-shock", else null */
  xShock: number | null;
  shockMach1: number | null;
  shockMach2: number | null;
  shockPressureJump: number | null;
  p02OverP01: number;
  deltaS: number;
  exitMach: number;
  exitPressureRatio: number;
  exitTempRatio: number;
  nx: number[];
  areaRatio: number[];
  mach: number[];
  pOverP01: number[];
  tOverT01: number[];
  hJkg: number[];
  sJkgK: number[];
  h0Jkg: number;
}

/**
 * Exact quasi-1D compressible converging-diverging nozzle solver with normal-shock root-finding
 * and Mollier (h, s) thermodynamic state tracking.
 */
export function solveQuasi1DNozzle(opts: {
  pbRatio: number;
  exitAreaRatio: number;
  p01Bar?: number;
  t01K?: number;
  throatAreaCm2?: number;
  gamma?: number;
  rGas?: number;
  nStations?: number;
}): Quasi1DNozzleResult {
  const gamma = opts.gamma ?? GAMMA_AIR;
  const rGas = opts.rGas ?? R_AIR;
  const cp = (gamma * rGas) / (gamma - 1);
  const gm1 = gamma - 1;
  const gp1 = gamma + 1;

  const pbRatio = clamp(opts.pbRatio, 0.02, 0.995);
  const exitAR = clamp(opts.exitAreaRatio, 1.15, 4.0);
  const p01Pa = (opts.p01Bar ?? 4.0) * 1e5;
  const t01 = opts.t01K ?? 900; // turbine / nozzle total temp [K]
  const aThroatM2 = (opts.throatAreaCm2 ?? 20.0) * 1e-4;
  const nStations = Math.max(41, opts.nStations ?? 81);

  const isentropicP = (m: number) => Math.pow(1 + 0.5 * gm1 * m * m, -gamma / gm1);
  const isentropicT = (m: number) => 1 / (1 + 0.5 * gm1 * m * m);

  const mExitSub = solveAreaMach(exitAR, "subsonic", gamma);
  const mExitSup = solveAreaMach(exitAR, "supersonic", gamma);

  const pb1Critical = isentropicP(mExitSub);
  const pb3Design = isentropicP(mExitSup);
  const exitShock = solveNormalShock(mExitSup, gamma, rGas);
  const pb2ShockAtExit = pb3Design * exitShock.p2OverP1;

  const mDotChoked =
    ((p01Pa * aThroatM2) / Math.sqrt(t01)) *
    Math.sqrt(gamma / rGas) *
    Math.pow(2 / gp1, gp1 / (2 * gm1));

  let regime: NozzleRegime;
  let choked = true;
  let mDot = mDotChoked;
  let xShock: number | null = null;
  let shockAreaRatio = exitAR;
  let shockMach1: number | null = null;
  let shockMach2: number | null = null;
  let shockPressureJump: number | null = null;
  let p02OverP01 = 1.0;
  let deltaS = 0.0;
  let exitMach = mExitSup;
  let exitPressureRatio = pb3Design;

  if (pbRatio >= pb1Critical) {
    regime = "subsonic";
    choked = false;
    // Subsonic throughout: pe = pb => compute effective exit Mach & A*_eff
    const mE = Math.sqrt(Math.max(1e-8, (2 / gm1) * (Math.pow(pbRatio, -gm1 / gamma) - 1)));
    const aStarEffRatio = exitAR / areaMachRatio(mE, gamma);
    mDot = mDotChoked * clamp(aStarEffRatio, 0, 1);
    exitMach = mE;
    exitPressureRatio = pbRatio;
  } else if (pbRatio >= pb2ShockAtExit) {
    regime = "normal-shock";
    choked = true;
    // Root-find shock area ratio As/At in [1, exitAR] matching pe/p01 = pbRatio
    let loA = 1.0;
    let hiA = exitAR;
    for (let iter = 0; iter < 55; iter++) {
      const midA = 0.5 * (loA + hiA);
      const m1 = solveAreaMach(midA, "supersonic", gamma);
      const sh = solveNormalShock(m1, gamma, rGas);
      // Downstream sonic area A*2 = At * (p01 / p02)
      const aExitOverAStar2 = exitAR * sh.p02OverP01;
      const mE = solveAreaMach(Math.max(1.0, aExitOverAStar2), "subsonic", gamma);
      const peOverP01 = sh.p02OverP01 * isentropicP(mE);
      if (peOverP01 > pbRatio) {
        loA = midA;
      } else {
        hiA = midA;
      }
    }
    shockAreaRatio = 0.5 * (loA + hiA);
    const m1 = solveAreaMach(shockAreaRatio, "supersonic", gamma);
    const sh = solveNormalShock(m1, gamma, rGas);
    shockMach1 = m1;
    shockMach2 = sh.mach2;
    shockPressureJump = sh.p2OverP1;
    p02OverP01 = sh.p02OverP01;
    deltaS = sh.deltaS;
    exitMach = solveAreaMach(Math.max(1.0, exitAR * p02OverP01), "subsonic", gamma);
    exitPressureRatio = p02OverP01 * isentropicP(exitMach);

    // Invert diverging section area profile nx in [0.40, 1.0] for shockAreaRatio
    const s = clamp((shockAreaRatio - 1) / (exitAR - 1), 0, 1);
    const u = Math.acos(clamp(1 - 2 * s, -1, 1)) / Math.PI;
    xShock = 0.4 + 0.6 * u;
  } else if (Math.abs(pbRatio - pb3Design) <= 0.015) {
    regime = "design-supersonic";
  } else if (pbRatio > pb3Design) {
    regime = "over-expanded";
  } else {
    regime = "under-expanded";
  }

  // Evaluate full axial station arrays
  const nx = new Array<number>(nStations);
  const areaRatio = new Array<number>(nStations);
  const mach = new Array<number>(nStations);
  const pOverP01 = new Array<number>(nStations);
  const tOverT01 = new Array<number>(nStations);
  const hJkg = new Array<number>(nStations);
  const sJkgK = new Array<number>(nStations);
  const h0Jkg = cp * t01;

  const aStarEff = regime === "subsonic" ? exitAR / areaMachRatio(exitMach, gamma) : 1.0;

  for (let i = 0; i < nStations; i++) {
    const x = i / (nStations - 1);
    const ar = nozzleAreaRatio(x, exitAR);
    nx[i] = x;
    areaRatio[i] = ar;

    let mLoc: number;
    let p0LocalRatio = 1.0;

    if (regime === "subsonic") {
      mLoc = solveAreaMach(ar / Math.max(1e-4, aStarEff), "subsonic", gamma);
    } else if (x <= 0.4) {
      mLoc = solveAreaMach(ar, "subsonic", gamma);
    } else if (regime === "normal-shock" && xShock !== null && x > xShock) {
      p0LocalRatio = p02OverP01;
      mLoc = solveAreaMach(Math.max(1.0, ar * p02OverP01), "subsonic", gamma);
    } else {
      mLoc = solveAreaMach(ar, "supersonic", gamma);
    }

    mach[i] = mLoc;
    const tRatio = isentropicT(mLoc);
    tOverT01[i] = tRatio;
    pOverP01[i] = p0LocalRatio * isentropicP(mLoc);
    hJkg[i] = cp * t01 * tRatio;
    sJkgK[i] = -rGas * Math.log(Math.max(1e-12, p0LocalRatio));
  }

  return {
    regime,
    pbRatio,
    pb1Critical,
    pb2ShockAtExit,
    pb3Design,
    exitAreaRatio: exitAR,
    choked,
    mDot,
    mDotChoked,
    xShock,
    shockMach1,
    shockMach2,
    shockPressureJump,
    p02OverP01,
    deltaS,
    exitMach,
    exitPressureRatio,
    exitTempRatio: isentropicT(exitMach),
    nx,
    areaRatio,
    mach,
    pOverP01,
    tOverT01,
    hJkg,
    sJkgK,
    h0Jkg
  };
}

export interface VelocityTriangle {
  U: number;
  V: number;
  W: number;
  Vx: number;
  Vtheta: number;
  Wtheta: number;
  alphaDeg: number;
  betaDeg: number;
}

export interface VkiLs59Kpis {
  /** Mass flow rate Q [kg/s] */
  Q: number;
  /** Euler shaft power [kW] */
  power: number;
  /** Total-to-static pressure ratio p01 / pe */
  Pr: number;
  /** Total-to-static temperature ratio T01 / Te */
  Tr: number;
  /** Isentropic stage efficiency eth_is in (0, 1] */
  eth_is: number;
  /** Stator/rotor exit absolute flow angle angle_out [deg] */
  angle_out: number;
  inletTriangle: VelocityTriangle;
  outletTriangle: VelocityTriangle;
}

/**
 * Computes Euler turbomachinery velocity triangles (U, V, W) and all 6 VKI-LS59 KPIs:
 * Q, power, Pr, Tr, eth_is, angle_out.
 */
export function computeVkiLs59Kpis(opts: {
  nozzle: Quasi1DNozzleResult;
  t01K?: number;
  bladeSpeedU?: number;
  statorAngleDeg?: number;
  rotorBeta2Deg?: number;
  gamma?: number;
  rGas?: number;
}): VkiLs59Kpis {
  const gamma = opts.gamma ?? GAMMA_AIR;
  const rGas = opts.rGas ?? R_AIR;
  const cp = (gamma * rGas) / (gamma - 1);
  const t01 = opts.t01K ?? 900;
  const U = opts.bladeSpeedU ?? 260; // m/s wheel speed
  const alpha1Deg = opts.statorAngleDeg ?? 68; // VKI-LS59 high-turning stator exit angle (~68-74 deg)
  const beta2Deg = opts.rotorBeta2Deg ?? -62; // rotor relative exit angle

  const noz = opts.nozzle;
  const tStaticExit = t01 * noz.exitTempRatio;
  const aExit = Math.sqrt(gamma * rGas * tStaticExit);
  const V1 = noz.exitMach * aExit;

  const alpha1 = (alpha1Deg * Math.PI) / 180;
  const Vx = Math.max(20, V1 * Math.cos(alpha1));
  const Vtheta1 = V1 * Math.sin(alpha1);
  const Wtheta1 = Vtheta1 - U;
  const W1 = Math.hypot(Vx, Wtheta1);
  const beta1Deg = (Math.atan2(Wtheta1, Vx) * 180) / Math.PI;

  // Rotor exit: relative angle beta2, axial velocity conserved (incompressible approx across rotor wheel)
  const beta2 = (beta2Deg * Math.PI) / 180;
  const Wtheta2 = Vx * Math.tan(beta2);
  const W2 = Math.hypot(Vx, Wtheta2);
  const Vtheta2 = Wtheta2 + U;
  const V2 = Math.hypot(Vx, Vtheta2);
  const alpha2Deg = (Math.atan2(Vtheta2, Vx) * 180) / Math.PI;

  // Euler turbine equation: specific work w = U * (Vtheta1 - Vtheta2)
  const specificWork = Math.max(0, U * (Vtheta1 - Vtheta2));
  const powerKw = (noz.mDot * specificWork) / 1000;

  // Total-to-static Pr & Tr across stator + rotor stage
  const Pr = 1 / Math.max(1e-4, noz.exitPressureRatio);
  const t02Drop = specificWork / cp;
  const t02 = Math.max(200, t01 - t02Drop);
  const Tr = t01 / tStaticExit;

  // Isentropic efficiency incorporating shock/total-pressure loss (p02/p01) and profile loss
  const prIsentropicExp = Math.pow(1 / Pr, (gamma - 1) / gamma);
  const idealDrop = Math.max(1e-3, 1 - prIsentropicExp);
  const shockPenalty = clamp(1 - noz.p02OverP01, 0, 0.55);
  const profileLoss = 0.045 + 0.06 * Math.pow(Math.max(0, noz.exitMach - 1), 1.4);
  const ethIs = clamp((1 - shockPenalty - profileLoss) * (1 - 0.12 * (1 - idealDrop)), 0.35, 0.96);
  void t02;

  return {
    Q: noz.mDot,
    power: powerKw,
    Pr,
    Tr,
    eth_is: ethIs,
    angle_out: alpha2Deg,
    inletTriangle: {
      U,
      V: V1,
      W: W1,
      Vx,
      Vtheta: Vtheta1,
      Wtheta: Wtheta1,
      alphaDeg: alpha1Deg,
      betaDeg: beta1Deg
    },
    outletTriangle: {
      U,
      V: V2,
      W: W2,
      Vx,
      Vtheta: Vtheta2,
      Wtheta: Wtheta2,
      alphaDeg: alpha2Deg,
      betaDeg: beta2Deg
    }
  };
}

// ============================================================================
// SECTION 3: 128-Mode LES Filtering, Grid Scaling & Heavy-Tailed SA nu_t SGD
// ============================================================================

export interface TurbGridScalingPoint {
  reynolds: number;
  dns: number;
  wrles: number;
  wmles: number;
  rans: number;
}

/**
 * Grid cell-count scaling laws across CFD fidelity hierarchy:
 * DNS ~ Re^(9/4), WRLES ~ Re^(13/7), WMLES ~ Re, RANS ~ ln(Re).
 */
export function computeTurbGridScaling(reynolds: number): {
  reynolds: number;
  dns: number;
  wrles: number;
  wmles: number;
  rans: number;
  curve: TurbGridScalingPoint[];
} {
  const evalAt = (re: number): TurbGridScalingPoint => {
    const r = Math.max(1e3, re);
    return {
      reynolds: r,
      dns: Math.pow(r, 9 / 4),
      wrles: 0.08 * Math.pow(r, 13 / 7),
      wmles: 12 * r,
      rans: 5e4 * Math.log(r)
    };
  };

  const cur = evalAt(reynolds);
  const curve: TurbGridScalingPoint[] = [];
  for (let exp = 4.0; exp <= 8.001; exp += 0.5) {
    curve.push(evalAt(Math.pow(10, exp)));
  }

  return {
    ...cur,
    curve
  };
}

export interface Les128Result {
  nModes: number;
  cutoffKc: number;
  nGrid: number;
  x: number[];
  uTotal: number[];
  uResolved: number[];
  uSubgrid: number[];
  kModes: number[];
  energyK: number[];
  tkeTotal: number;
  tkeResolved: number;
  tkeSubgrid: number;
  tauTotal: number;
  tauResolved: number;
  tauSubgrid: number;
  resolvedFraction: number;
  parsevalResidual: number;
  smagorinskyNut: number;
}

/**
 * Constructs a deterministic 128-mode 1D turbulent velocity field u(x) = u_bar + u'(x)
 * on N = 512 equispaced grid points (strictly below Nyquist k_max=128 < N/2=256)
 * so discrete Parseval identity var(u'_res) + var(u'_sgs) === var(u') holds to < 1e-12.
 */
export function evaluateLes128Field(opts: {
  cutoffKc: number;
  reynoldsExp?: number;
  uBar?: number;
  rho?: number;
  nGrid?: number;
}): Les128Result {
  const nModes = 128;
  const nGrid = Math.max(512, opts.nGrid ?? 512);
  const kc = clamp(Math.round(opts.cutoffKc), 2, nModes);
  const reExp = clamp(opts.reynoldsExp ?? 6.0, 4.0, 8.0);
  const uBar = opts.uBar ?? 12.0;
  const rho = opts.rho ?? 1.225;

  // Dissipation wavenumber increases with Re^(3/4)
  const kEta = 18 * Math.pow(Math.pow(10, reExp - 4), 0.35);
  const rng = mulberry32(108128);

  const kModes = new Array<number>(nModes);
  const energyK = new Array<number>(nModes);
  const phases = new Array<number>(nModes);
  const amps = new Array<number>(nModes);

  for (let m = 0; m < nModes; m++) {
    const k = m + 1;
    kModes[m] = k;
    // K41 inertial range k^(-5/3) with smooth Pao exponential dissipation cutoff
    const ek = 1.6 * Math.pow(k, -5 / 3) * Math.exp(-Math.pow(k / kEta, 4 / 3));
    energyK[m] = ek;
    phases[m] = rng() * Math.PI * 2;
    amps[m] = Math.sqrt(2 * ek);
  }

  const x = new Array<number>(nGrid);
  const uTotal = new Array<number>(nGrid);
  const uResolved = new Array<number>(nGrid);
  const uSubgrid = new Array<number>(nGrid);

  let sumSqTotal = 0;
  let sumSqRes = 0;
  let sumSqSgs = 0;
  let sumStrainSq = 0;

  for (let j = 0; j < nGrid; j++) {
    const xj = (2 * Math.PI * j) / nGrid;
    x[j] = xj;
    let uResPrime = 0;
    let uSgsPrime = 0;
    let dUdxRes = 0;

    for (let m = 0; m < nModes; m++) {
      const k = m + 1;
      const arg = k * xj + phases[m];
      const contrib = amps[m] * Math.cos(arg);
      if (k <= kc) {
        uResPrime += contrib;
        dUdxRes += -k * amps[m] * Math.sin(arg);
      } else {
        uSgsPrime += contrib;
      }
    }

    const uTotPrime = uResPrime + uSgsPrime;
    uTotal[j] = uBar + uTotPrime;
    uResolved[j] = uBar + uResPrime;
    uSubgrid[j] = uSgsPrime;

    sumSqTotal += uTotPrime * uTotPrime;
    sumSqRes += uResPrime * uResPrime;
    sumSqSgs += uSgsPrime * uSgsPrime;
    sumStrainSq += dUdxRes * dUdxRes;
  }

  const varTotal = sumSqTotal / nGrid;
  const varRes = sumSqRes / nGrid;
  const varSgs = sumSqSgs / nGrid;
  const parsevalResidual = Math.abs(varTotal - (varRes + varSgs));

  const cs = 0.17;
  const delta = Math.PI / kc;
  const rmsStrain = Math.sqrt(sumStrainSq / nGrid);
  const smagorinskyNut = cs * cs * delta * delta * rmsStrain;

  return {
    nModes,
    cutoffKc: kc,
    nGrid,
    x,
    uTotal,
    uResolved,
    uSubgrid,
    kModes,
    energyK,
    tkeTotal: 0.5 * varTotal,
    tkeResolved: 0.5 * varRes,
    tkeSubgrid: 0.5 * varSgs,
    tauTotal: rho * varTotal,
    tauResolved: rho * varRes,
    tauSubgrid: rho * varSgs,
    resolvedFraction: varTotal > 1e-12 ? varRes / varTotal : 1,
    parsevalResidual,
    smagorinskyNut
  };
}

// ============================================================================
// SECTION 4: Live Analytical-Gradient SGD on Heavy-Tailed SA Eddy Viscosity nu_t
// ============================================================================

export function signedLog1p(y: number, scale = 1e-3): number {
  return Math.sign(y) * Math.log1p(Math.abs(y) / scale);
}

export function invSignedLog1p(z: number, scale = 1e-3): number {
  return Math.sign(z) * scale * Math.expm1(Math.min(20, Math.abs(z)));
}

export interface SaNutSample {
  yNorm: number; // transverse coordinate in [-1, 1]
  camber: number; // global upstream blade camber
  nutTrue: number; // true SA eddy viscosity ratio nu_t / nu in [1e-6, ~120]
}

export interface NutSgdResult {
  epochs: number;
  nSamples: number;
  zeroFracPct: number;
  /** Relative L2 error of trivial constant/mean null predictor */
  nullRelL2: number;
  /** Relative L2 error of raw linear MSE without SignedLog1p / global camber */
  linearRelL2: number;
  /** Relative L2 error of SignedLog1p + global camber + nu_t >= 0 wall clamp */
  signedLogRelL2: number;
  linearLogMae: number;
  signedLogLogMae: number;
  negativePredFrac: number;
  epochHistory: { epoch: number; linearRelL2: number; signedLogRelL2: number }[];
  /** Cross-wake slice at probe camber for visualization */
  sliceY: number[];
  sliceTrue: number[];
  sliceLinearPred: number[];
  sliceSignedLogPred: number[];
}

/**
 * Generates deterministic heavy-tailed Spalart-Allmaras nu_t / nu wake profiles:
 * ~92% near-zero wall/freestream points (1e-6 .. 1e-3) and ~8% sharp wake spikes (10 .. 120)
 * whose center and amplitude depend nonlinearly on global upstream camber.
 */
export function buildSaNutDataset(nCases = 8, nPointsPerCase = 48): SaNutSample[] {
  const samples: SaNutSample[] = [];
  for (let c = 0; c < nCases; c++) {
    const camber = 0.08 + (c / Math.max(1, nCases - 1)) * 0.30; // [0.08, 0.38]
    const wakeCenter = -0.18 + (camber - 0.08) * 1.45;
    const wakeAmp = 14 + 280 * camber * camber * 2.2;
    for (let j = 0; j < nPointsPerCase; j++) {
      const yNorm = -1 + (2 * j) / (nPointsPerCase - 1);
      // Narrow wake core (~8% of domain width)
      const dist = (yNorm - wakeCenter) / 0.042;
      const wakeCore = wakeAmp * Math.exp(-dist * dist);
      // Near-wall / freestream viscous background (~1e-6 to 1e-4)
      const bg = 1e-6 + 8e-5 * Math.exp(-Math.pow(Math.abs(yNorm) - 0.96, 2) / 0.02);
      const nutTrue = bg + wakeCore;
      samples.push({ yNorm, camber, nutTrue });
    }
  }
  return samples;
}

/**
 * Runs live analytical-gradient SGD/Adam in TypeScript comparing:
 *  1) Linear MSE on local features without global camber or wall clamp (collapses near trivial null ~0.88)
 *  2) SignedLog1p target transform + global upstream camber feature + nu_t >= 0 wall clamping
 */
export function trainNutSgdComparison(opts: {
  epochs?: number;
  lrLinear?: number;
  lrLog?: number;
  wallClamp?: boolean;
  useGlobalCamber?: boolean;
}): NutSgdResult {
  const epochs = clamp(Math.round(opts.epochs ?? 180), 10, 400);
  const lrLin = opts.lrLinear ?? 0.02;
  const lrLog = opts.lrLog ?? 0.15;
  const wallClamp = opts.wallClamp ?? true;
  const useGlobalCamber = opts.useGlobalCamber ?? true;

  const data = buildSaNutDataset(8, 48);
  const N = data.length;
  const scale = 1e-2;

  // Compute trivial mean null relative L2
  const meanTrue = data.reduce((acc, s) => acc + s.nutTrue, 0) / N;
  const normTrue = Math.sqrt(data.reduce((acc, s) => acc + s.nutTrue * s.nutTrue, 0));
  const nullErr = Math.sqrt(data.reduce((acc, s) => acc + Math.pow(meanTrue - s.nutTrue, 2), 0));
  const nullRelL2 = nullErr / normTrue;
  const zeroFracPct = (data.filter((s) => s.nutTrue < 0.05).length / N) * 100;

  // Basis features:
  // Local-only features (no global camber) for linear baseline -> mimics blind local stencil / no global coupling
  const nCenters = 13;
  const centers = Array.from({ length: nCenters }, (_, k) => -0.6 + (1.2 * k) / (nCenters - 1));
  const localFeats = data.map((s) => [
    1,
    s.yNorm,
    ...centers.map((c) => Math.exp(-Math.pow((s.yNorm - c) / 0.14, 2)))
  ]);

  // Global-camber-aware features for SignedLog1p model (aligned wake coordinate y - y_wake(camber))
  const logCenters = [-0.24, -0.12, -0.04, 0.0, 0.04, 0.12, 0.24];
  const globalFeats = data.map((s) => {
    const cShift = useGlobalCamber ? -0.18 + (s.camber - 0.08) * 1.45 : 0;
    const yRel = s.yNorm - cShift;
    const gWake = Math.exp(-Math.pow(yRel / 0.042, 2));
    return [
      1,
      yRel,
      useGlobalCamber ? s.camber : 0,
      useGlobalCamber ? s.camber * s.camber : 0,
      gWake,
      useGlobalCamber ? s.camber * gWake : 0,
      ...logCenters.map((c) => Math.exp(-Math.pow((yRel - c) / 0.055, 2))),
      ...logCenters.map((c) => (useGlobalCamber ? s.camber * Math.exp(-Math.pow((yRel - c) / 0.055, 2)) : 0))
    ];
  });

  const dLin = localFeats[0].length;
  const dLog = globalFeats[0].length;
  const wLin = new Array<number>(dLin).fill(0);
  const wLog = new Array<number>(dLog).fill(0);
  // Adam moments for SignedLog1p analytical gradient
  const mLog = new Array<number>(dLog).fill(0);
  const vLog = new Array<number>(dLog).fill(0);
  const mLin = new Array<number>(dLin).fill(0);
  const vLin = new Array<number>(dLin).fill(0);

  const zTrue = data.map((s) => signedLog1p(s.nutTrue, scale));

  const dot = (w: number[], x: number[]) => {
    let s = 0;
    for (let k = 0; k < w.length; k++) s += w[k] * x[k];
    return s;
  };

  const evalRelL2 = (preds: number[]) => {
    let sq = 0;
    for (let i = 0; i < N; i++) {
      const e = preds[i] - data[i].nutTrue;
      sq += e * e;
    }
    return Math.sqrt(sq) / normTrue;
  };

  const epochHistory: { epoch: number; linearRelL2: number; signedLogRelL2: number }[] = [];
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  for (let ep = 1; ep <= epochs; ep++) {
    // 1. Analytical gradient of raw MSE wrt wLin: dL/dw = (2/N) sum (w^T x_i - y_i) x_i
    const gLin = new Array<number>(dLin).fill(0);
    for (let i = 0; i < N; i++) {
      const err = dot(wLin, localFeats[i]) - data[i].nutTrue;
      const coef = (2 / N) * err;
      for (let k = 0; k < dLin; k++) {
        gLin[k] += coef * localFeats[i][k];
      }
    }
    for (let k = 0; k < dLin; k++) {
      // Mild L2 regularization + Adam update
      const g = gLin[k] + 1e-3 * wLin[k];
      mLin[k] = beta1 * mLin[k] + (1 - beta1) * g;
      vLin[k] = beta2 * vLin[k] + (1 - beta2) * g * g;
      const mHat = mLin[k] / (1 - Math.pow(beta1, ep));
      const vHat = vLin[k] / (1 - Math.pow(beta2, ep));
      wLin[k] -= (lrLin * mHat) / (Math.sqrt(vHat) + eps);
    }

    // 2. Analytical gradient of SignedLog1p MSE wrt wLog: dL/dw = (2/N) sum (w^T x_i - z_i) x_i
    const gLog = new Array<number>(dLog).fill(0);
    for (let i = 0; i < N; i++) {
      const err = dot(wLog, globalFeats[i]) - zTrue[i];
      const coef = (2 / N) * err;
      for (let k = 0; k < dLog; k++) {
        gLog[k] += coef * globalFeats[i][k];
      }
    }
    for (let k = 0; k < dLog; k++) {
      const g = gLog[k] + 1e-5 * wLog[k];
      mLog[k] = beta1 * mLog[k] + (1 - beta1) * g;
      vLog[k] = beta2 * vLog[k] + (1 - beta2) * g * g;
      const mHat = mLog[k] / (1 - Math.pow(beta1, ep));
      const vHat = vLog[k] / (1 - Math.pow(beta2, ep));
      wLog[k] -= (lrLog * mHat) / (Math.sqrt(vHat) + eps);
    }

    if (ep === 1 || ep % Math.max(1, Math.floor(epochs / 20)) === 0 || ep === epochs) {
      const linPreds = localFeats.map((x) => dot(wLin, x));
      const logPreds = globalFeats.map((x) => {
        const raw = invSignedLog1p(dot(wLog, x), scale);
        return wallClamp ? Math.max(0, raw) : raw;
      });
      epochHistory.push({
        epoch: ep,
        linearRelL2: evalRelL2(linPreds),
        signedLogRelL2: evalRelL2(logPreds)
      });
    }
  }

  const finalLinPreds = localFeats.map((x) => dot(wLin, x));
  const finalLogPreds = globalFeats.map((x) => {
    const raw = invSignedLog1p(dot(wLog, x), scale);
    return wallClamp ? Math.max(0, raw) : raw;
  });

  const linearRelL2 = evalRelL2(finalLinPreds);
  const signedLogRelL2 = evalRelL2(finalLogPreds);

  let linLogErr = 0;
  let logLogErr = 0;
  let negCount = 0;
  for (let i = 0; i < N; i++) {
    if (finalLinPreds[i] < 0) negCount++;
    const lt = Math.log10(Math.max(1e-6, data[i].nutTrue));
    linLogErr += Math.abs(Math.log10(Math.max(1e-6, Math.abs(finalLinPreds[i]))) - lt);
    logLogErr += Math.abs(Math.log10(Math.max(1e-6, finalLogPreds[i])) - lt);
  }

  // Extract highest-camber case slice (case index 6) for clear canvas plotting
  const sliceStart = 6 * 48;
  const sliceEnd = sliceStart + 48;

  return {
    epochs,
    nSamples: N,
    zeroFracPct,
    nullRelL2,
    linearRelL2,
    signedLogRelL2,
    linearLogMae: linLogErr / N,
    signedLogLogMae: logLogErr / N,
    negativePredFrac: negCount / N,
    epochHistory,
    sliceY: data.slice(sliceStart, sliceEnd).map((s) => s.yNorm),
    sliceTrue: data.slice(sliceStart, sliceEnd).map((s) => s.nutTrue),
    sliceLinearPred: finalLinPreds.slice(sliceStart, sliceEnd),
    sliceSignedLogPred: finalLogPreds.slice(sliceStart, sliceEnd)
  };
}
