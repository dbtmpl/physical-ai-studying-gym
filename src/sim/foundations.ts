export const GRID_NX = 24;
export const GRID_NY = 18;
export const DOMAIN_W = 1.0;
export const DOMAIN_H = GRID_NY / GRID_NX; // 0.75 (exact square cells h = 1/24)
export const CELL_H = DOMAIN_W / GRID_NX;

export interface Vec2 {
  x: number;
  y: number;
}

export interface ConservationParams {
  srcX: number;
  srcY: number;
  srcStrength: number;
  vorX: number;
  vorY: number;
  vorStrength: number;
  crossflow: number;
  projFrac: number;
  probeX: number;
  probeY: number;
  probeR: number;
}

export interface ConservationField {
  nx: number;
  ny: number;
  h: number;
  // Staggered MAC face velocities before projection
  uStarFace: Float64Array; // (nx + 1) * ny
  vStarFace: Float64Array; // nx * (ny + 1)
  // Full Helmholtz-Hodge components (u* = u_sol + grad p)
  uSolFace: Float64Array; // (nx + 1) * ny
  vSolFace: Float64Array; // nx * (ny + 1)
  gradPxFace: Float64Array; // (nx + 1) * ny
  gradPyFace: Float64Array; // nx * (ny + 1)
  // Staggered MAC face velocities after partial/full projection
  uFace: Float64Array;
  vFace: Float64Array;
  // Cell-centered quantities (nx * ny)
  uCenter: Float64Array;
  vCenter: Float64Array;
  divStar: Float64Array;
  divProj: Float64Array;
  vorticity: Float64Array;
  // Exact cell-corner vorticity ((nx + 1) * (ny + 1)) where curl(grad p) == 0
  vorticityCorner: Float64Array;
  curlGradPMax: number;
  pressure: Float64Array;
  // Collocated grid checkerboard comparison (p[i+1]-p[i-1] nullspace)
  collocatedPressure: Float64Array;
  collocatedGradX: Float64Array;
  collocatedGradY: Float64Array;
  collocatedCheckerboardGradNorm: number;
  macCheckerboardGradNorm: number;
  // Summary metrics & exact Pythagorean energy split ||u*||^2 = ||u_sol||^2 + ||grad p||^2
  divNormBefore: number;
  divNormAfter: number;
  divReductionPct: number;
  kineticEnergyBefore: number;
  kineticEnergyAfter: number;
  energyStar: number;
  energySol: number;
  energyGradP: number;
  energyOrthogonalityErr: number;
  loopFlux: number;
  loopCirculation: number;
  sorIterations: number;
  residualHistory: number[];
}

function idxCell(i: number, j: number, nx = GRID_NX): number {
  return j * nx + i;
}

function idxU(i: number, j: number, nx = GRID_NX): number {
  return j * (nx + 1) + i;
}

function idxV(i: number, j: number, nx = GRID_NX): number {
  return j * nx + i;
}

/**
 * Evaluates the raw analytic velocity field (compressible source + rotational vortex + crossflow)
 * at domain coordinates (x, y) in [0, 1] x [0, 0.75].
 */
export function evalAnalyticField(
  x: number,
  y: number,
  p: ConservationParams
): Vec2 {
  const rx = x - p.srcX;
  const ry = y - p.srcY;
  const r2Src = rx * rx + ry * ry;
  const coreSrc = 0.0065;
  const srcFactor = (p.srcStrength * 0.09) / (r2Src + coreSrc);

  const vx = x - p.vorX;
  const vy = y - p.vorY;
  const r2Vor = vx * vx + vy * vy;
  const coreVor = 0.0065;
  const vorFactor = (p.vorStrength * 0.09) / (r2Vor + coreVor);

  return {
    x: p.crossflow * 0.45 + rx * srcFactor - vy * vorFactor,
    y: ry * srcFactor + vx * vorFactor
  };
}

/**
 * Builds the 24x18 staggered MAC velocity field, runs an exact Red-Black SOR
 * pressure-Poisson solver (nabla^2 p = div(u*) with open-domain p=0 ghost BCs),
 * and returns u = u* - projFrac * grad(p) alongside exact conservation metrics.
 */
export function solveConservationField(
  params: ConservationParams
): ConservationField {
  const nx = GRID_NX;
  const ny = GRID_NY;
  const h = CELL_H;
  const invH = 1 / h;

  const uStarFace = new Float64Array((nx + 1) * ny);
  const vStarFace = new Float64Array(nx * (ny + 1));

  for (let j = 0; j < ny; j++) {
    const y = (j + 0.5) * h;
    for (let i = 0; i <= nx; i++) {
      const x = i * h;
      uStarFace[idxU(i, j, nx)] = evalAnalyticField(x, y, params).x;
    }
  }

  for (let j = 0; j <= ny; j++) {
    const y = j * h;
    for (let i = 0; i < nx; i++) {
      const x = (i + 0.5) * h;
      vStarFace[idxV(i, j, nx)] = evalAnalyticField(x, y, params).y;
    }
  }

  const divStar = new Float64Array(nx * ny);
  let divSqBefore = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const d =
        (uStarFace[idxU(i + 1, j, nx)] - uStarFace[idxU(i, j, nx)]) * invH +
        (vStarFace[idxV(i, j + 1, nx)] - vStarFace[idxV(i, j, nx)]) * invH;
      divStar[idxCell(i, j, nx)] = d;
      divSqBefore += d * d;
    }
  }

  // Solve discrete 5-point Poisson equation:
  // (p[i+1,j] + p[i-1,j] + p[i,j+1] + p[i,j-1] - 4*p[i,j]) / h^2 = divStar[i,j]
  // with p = 0 outside the domain (open outflow boundary).
  const pressure = new Float64Array(nx * ny);
  const h2 = h * h;
  const omega = 1.74;
  const residualHistory: number[] = [];
  const maxIter = 160;
  let sorIterations = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    sorIterations = iter + 1;
    for (let color = 0; color < 2; color++) {
      for (let j = 0; j < ny; j++) {
        for (let i = (j + color) & 1; i < nx; i += 2) {
          const pL = i > 0 ? pressure[idxCell(i - 1, j, nx)] : 0;
          const pR = i < nx - 1 ? pressure[idxCell(i + 1, j, nx)] : 0;
          const pB = j > 0 ? pressure[idxCell(i, j - 1, nx)] : 0;
          const pT = j < ny - 1 ? pressure[idxCell(i, j + 1, nx)] : 0;
          const rhs = divStar[idxCell(i, j, nx)] * h2;
          const pGS = 0.25 * (pL + pR + pB + pT - rhs);
          const idx = idxCell(i, j, nx);
          pressure[idx] = pressure[idx] + omega * (pGS - pressure[idx]);
        }
      }
    }

    if (iter % 8 === 0 || iter === maxIter - 1) {
      let resSq = 0;
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const c = idxCell(i, j, nx);
          const pL = i > 0 ? pressure[idxCell(i - 1, j, nx)] : 0;
          const pR = i < nx - 1 ? pressure[idxCell(i + 1, j, nx)] : 0;
          const pB = j > 0 ? pressure[idxCell(i, j - 1, nx)] : 0;
          const pT = j < ny - 1 ? pressure[idxCell(i, j + 1, nx)] : 0;
          const lap = (pL + pR + pB + pT - 4 * pressure[c]) * invH * invH;
          const r = divStar[c] - lap;
          resSq += r * r;
        }
      }
      const rms = Math.sqrt(resSq / (nx * ny));
      residualHistory.push(rms);
      if (rms < 1e-13) break;
    }
  }

  const alpha = Math.max(0, Math.min(1, params.projFrac));
  const gradPxFace = new Float64Array((nx + 1) * ny);
  const gradPyFace = new Float64Array(nx * (ny + 1));
  const uSolFace = new Float64Array((nx + 1) * ny);
  const vSolFace = new Float64Array(nx * (ny + 1));
  const uFace = new Float64Array((nx + 1) * ny);
  const vFace = new Float64Array(nx * (ny + 1));

  let energyStar = 0;
  let energySol = 0;
  let energyGradP = 0;

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i <= nx; i++) {
      const pL = i > 0 ? pressure[idxCell(i - 1, j, nx)] : 0;
      const pR = i < nx ? pressure[idxCell(i, j, nx)] : 0;
      const gpx = (pR - pL) * invH;
      const uIdx = idxU(i, j, nx);
      const uStar = uStarFace[uIdx];
      const uSol = uStar - gpx;
      gradPxFace[uIdx] = gpx;
      uSolFace[uIdx] = uSol;
      uFace[uIdx] = uStar - alpha * gpx;
      energyStar += uStar * uStar * h2;
      energySol += uSol * uSol * h2;
      energyGradP += gpx * gpx * h2;
    }
  }

  for (let j = 0; j <= ny; j++) {
    for (let i = 0; i < nx; i++) {
      const pB = j > 0 ? pressure[idxCell(i, j - 1, nx)] : 0;
      const pT = j < ny ? pressure[idxCell(i, j, nx)] : 0;
      const gpy = (pT - pB) * invH;
      const vIdx = idxV(i, j, nx);
      const vStar = vStarFace[vIdx];
      const vSol = vStar - gpy;
      gradPyFace[vIdx] = gpy;
      vSolFace[vIdx] = vSol;
      vFace[vIdx] = vStar - alpha * gpy;
      energyStar += vStar * vStar * h2;
      energySol += vSol * vSol * h2;
      energyGradP += gpy * gpy * h2;
    }
  }

  const energyOrthogonalityErr = Math.abs(energyStar - (energySol + energyGradP));

  const divProj = new Float64Array(nx * ny);
  const uCenter = new Float64Array(nx * ny);
  const vCenter = new Float64Array(nx * ny);
  const vorticity = new Float64Array(nx * ny);
  const vorticityCorner = new Float64Array((nx + 1) * (ny + 1));

  let divSqAfter = 0;
  let keBefore = 0;
  let keAfter = 0;

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const c = idxCell(i, j, nx);
      const d =
        (uFace[idxU(i + 1, j, nx)] - uFace[idxU(i, j, nx)]) * invH +
        (vFace[idxV(i, j + 1, nx)] - vFace[idxV(i, j, nx)]) * invH;
      divProj[c] = d;
      divSqAfter += d * d;

      const u0 = 0.5 * (uStarFace[idxU(i, j, nx)] + uStarFace[idxU(i + 1, j, nx)]);
      const v0 = 0.5 * (vStarFace[idxV(i, j, nx)] + vStarFace[idxV(i, j + 1, nx)]);
      keBefore += 0.5 * (u0 * u0 + v0 * v0) * h2;

      const u1 = 0.5 * (uFace[idxU(i, j, nx)] + uFace[idxU(i + 1, j, nx)]);
      const v1 = 0.5 * (vFace[idxV(i, j, nx)] + vFace[idxV(i, j + 1, nx)]);
      uCenter[c] = u1;
      vCenter[c] = v1;
      keAfter += 0.5 * (u1 * u1 + v1 * v1) * h2;
    }
  }

  // Exact staggered curl at interior cell corners (1..nx-1, 1..ny-1):
  // omega_corner[i,j] = (v[i,j] - v[i-1,j])/h - (u[i,j] - u[i,j-1])/h
  // Satisfies discrete curl(grad p) === 0 to machine precision (~1e-14).
  let curlGradPMax = 0;
  for (let j = 1; j < ny; j++) {
    for (let i = 1; i < nx; i++) {
      const wCorner =
        (vFace[idxV(i, j, nx)] - vFace[idxV(i - 1, j, nx)]) * invH -
        (uFace[idxU(i, j, nx)] - uFace[idxU(i, j - 1, nx)]) * invH;
      vorticityCorner[j * (nx + 1) + i] = wCorner;

      const curlGradP =
        (gradPyFace[idxV(i, j, nx)] - gradPyFace[idxV(i - 1, j, nx)]) * invH -
        (gradPxFace[idxU(i, j, nx)] - gradPxFace[idxU(i, j - 1, nx)]) * invH;
      curlGradPMax = Math.max(curlGradPMax, Math.abs(curlGradP));
    }
  }
  // Fill boundary corners by nearest interior neighbor
  for (let j = 0; j <= ny; j++) {
    for (let i = 0; i <= nx; i++) {
      if (i === 0 || i === nx || j === 0 || j === ny) {
        const ic = Math.max(1, Math.min(nx - 1, i));
        const jc = Math.max(1, Math.min(ny - 1, j));
        vorticityCorner[j * (nx + 1) + i] = vorticityCorner[jc * (nx + 1) + ic];
      }
    }
  }
  // Cell-centered vorticity as average of its 4 corners
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      vorticity[idxCell(i, j, nx)] =
        0.25 *
        (vorticityCorner[j * (nx + 1) + i] +
          vorticityCorner[j * (nx + 1) + (i + 1)] +
          vorticityCorner[(j + 1) * (nx + 1) + i] +
          vorticityCorner[(j + 1) * (nx + 1) + (i + 1)]);
    }
  }

  // Collocated central-difference grid comparison: p_chk[i,j] = A * (-1)^(i+j)
  // Central gradient (p[i+1]-p[i-1])/(2h) has checkerboard in its nullspace!
  let maxAbsP = 0;
  for (let k = 0; k < pressure.length; k++) {
    maxAbsP = Math.max(maxAbsP, Math.abs(pressure[k]));
  }
  const chkAmp = Math.max(0.025, 0.35 * maxAbsP);
  const collocatedPressure = new Float64Array(nx * ny);
  const chkMode = new Float64Array(nx * ny);
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const c = idxCell(i, j, nx);
      const chk = chkAmp * (((i + j) & 1) === 0 ? 1 : -1);
      chkMode[c] = chk;
      collocatedPressure[c] = pressure[c] + chk;
    }
  }

  const collocatedGradX = new Float64Array(nx * ny);
  const collocatedGradY = new Float64Array(nx * ny);
  let colChkSq = 0;
  let colCount = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const c = idxCell(i, j, nx);
      const pL = i > 0 ? collocatedPressure[idxCell(i - 1, j, nx)] : 0;
      const pR = i < nx - 1 ? collocatedPressure[idxCell(i + 1, j, nx)] : 0;
      const pB = j > 0 ? collocatedPressure[idxCell(i, j - 1, nx)] : 0;
      const pT = j < ny - 1 ? collocatedPressure[idxCell(i, j + 1, nx)] : 0;
      collocatedGradX[c] = (pR - pL) * (0.5 * invH);
      collocatedGradY[c] = (pT - pB) * (0.5 * invH);

      if (i >= 1 && i <= nx - 2 && j >= 1 && j <= ny - 2) {
        const gxChk =
          (chkMode[idxCell(i + 1, j, nx)] - chkMode[idxCell(i - 1, j, nx)]) *
          (0.5 * invH);
        const gyChk =
          (chkMode[idxCell(i, j + 1, nx)] - chkMode[idxCell(i, j - 1, nx)]) *
          (0.5 * invH);
        colChkSq += gxChk * gxChk + gyChk * gyChk;
        colCount++;
      }
    }
  }
  const collocatedCheckerboardGradNorm = Math.sqrt(
    colChkSq / Math.max(1, colCount)
  );

  let macChkSq = 0;
  let macCount = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 1; i < nx; i++) {
      const gx = (chkMode[idxCell(i, j, nx)] - chkMode[idxCell(i - 1, j, nx)]) * invH;
      macChkSq += gx * gx;
      macCount++;
    }
  }
  for (let j = 1; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const gy = (chkMode[idxCell(i, j, nx)] - chkMode[idxCell(i, j - 1, nx)]) * invH;
      macChkSq += gy * gy;
      macCount++;
    }
  }
  const macCheckerboardGradNorm = Math.sqrt(macChkSq / Math.max(1, macCount));

  const divNormBefore = Math.sqrt(divSqBefore / (nx * ny));
  const divNormAfter = Math.sqrt(divSqAfter / (nx * ny));
  const divReductionPct =
    divNormBefore > 1e-9
      ? Math.max(0, (1 - divNormAfter / divNormBefore) * 100)
      : 100;

  // Compute circular loop flux integral oint (u . n) ds and circulation oint (u . t) ds
  const { flux, circulation } = computeLoopIntegrals(
    uCenter,
    vCenter,
    nx,
    ny,
    h,
    params.probeX,
    params.probeY,
    params.probeR
  );

  return {
    nx,
    ny,
    h,
    uStarFace,
    vStarFace,
    uSolFace,
    vSolFace,
    gradPxFace,
    gradPyFace,
    uFace,
    vFace,
    uCenter,
    vCenter,
    divStar,
    divProj,
    vorticity,
    vorticityCorner,
    curlGradPMax,
    pressure,
    collocatedPressure,
    collocatedGradX,
    collocatedGradY,
    collocatedCheckerboardGradNorm,
    macCheckerboardGradNorm,
    divNormBefore,
    divNormAfter,
    divReductionPct,
    kineticEnergyBefore: keBefore,
    kineticEnergyAfter: keAfter,
    energyStar,
    energySol,
    energyGradP,
    energyOrthogonalityErr,
    loopFlux: flux,
    loopCirculation: circulation,
    sorIterations,
    residualHistory
  };
}

/**
 * Bilinearly samples cell-centered velocity field at (x, y) in [0, 1] x [0, 0.75].
 */
export function sampleCellField(
  uCenter: Float64Array,
  vCenter: Float64Array,
  nx: number,
  ny: number,
  h: number,
  x: number,
  y: number
): Vec2 {
  const gx = Math.max(0, Math.min(nx - 1.0001, x / h - 0.5));
  const gy = Math.max(0, Math.min(ny - 1.0001, y / h - 0.5));
  const i0 = Math.floor(gx);
  const j0 = Math.floor(gy);
  const fx = gx - i0;
  const fy = gy - j0;
  const i1 = Math.min(nx - 1, i0 + 1);
  const j1 = Math.min(ny - 1, j0 + 1);

  const c00 = idxCell(i0, j0, nx);
  const c10 = idxCell(i1, j0, nx);
  const c01 = idxCell(i0, j1, nx);
  const c11 = idxCell(i1, j1, nx);

  const u =
    (1 - fx) * (1 - fy) * uCenter[c00] +
    fx * (1 - fy) * uCenter[c10] +
    (1 - fx) * fy * uCenter[c01] +
    fx * fy * uCenter[c11];

  const v =
    (1 - fx) * (1 - fy) * vCenter[c00] +
    fx * (1 - fy) * vCenter[c10] +
    (1 - fx) * fy * vCenter[c01] +
    fx * fy * vCenter[c11];

  return { x: u, y: v };
}

export function computeLoopIntegrals(
  uCenter: Float64Array,
  vCenter: Float64Array,
  nx: number,
  ny: number,
  h: number,
  cx: number,
  cy: number,
  r: number,
  samples = 64
): { flux: number; circulation: number } {
  const ds = (2 * Math.PI * r) / samples;
  let flux = 0;
  let circulation = 0;
  for (let k = 0; k < samples; k++) {
    const theta = (2 * Math.PI * k) / samples;
    const nxDir = Math.cos(theta);
    const nyDir = Math.sin(theta);
    const txDir = -nyDir;
    const tyDir = nxDir;
    const px = cx + r * nxDir;
    const py = cy + r * nyDir;
    const vel = sampleCellField(uCenter, vCenter, nx, ny, h, px, py);
    flux += (vel.x * nxDir + vel.y * nyDir) * ds;
    circulation += (vel.x * txDir + vel.y * tyDir) * ds;
  }
  return { flux, circulation };
}

/**
 * Exact 2D Winding Number W(p) = sum_j atan2(det(a_j, b_j), dot(a_j, b_j)) / (2*pi)
 * for robust inside/outside segmentation on arbitrary polygons and non-watertight soups.
 */
export function windingAroundPolygon(
  px: number,
  py: number,
  polygon: readonly Vec2[]
): number {
  const n = polygon.length;
  if (n < 3) return 0;
  let angleSum = 0;
  for (let i = 0; i < n; i++) {
    const a = polygon[i];
    const b = polygon[(i + 1) % n];
    const ax = a.x - px;
    const ay = a.y - py;
    const bx = b.x - px;
    const by = b.y - py;
    const cross = ax * by - ay * bx;
    const dot = ax * bx + ay * by;
    angleSum += Math.atan2(cross, dot);
  }
  return angleSum / (2 * Math.PI);
}

// ============================================================================
// LAB 0.2: Why MSE Fails — Score SDE, Conditional Flow Matching & Drifting
// ============================================================================

export type GenerativeMode = "mse" | "sde" | "flow" | "meanflow";
export type CouplingMode = "independent" | "ot";

export interface FlowMatchingParams {
  mode: GenerativeMode;
  coupling?: CouplingMode;
  tau: number;
  nfe: number;
  modeSep: number;
  modeSigma: number;
  sdeNoise: number;
  obsX: number;
  obsY: number;
  obsR: number;
  x0X: number;
  x0Y: number;
  modeAX: number;
  modeAY: number;
  modeBX: number;
  modeBY: number;
}

export interface FlowParticlePath {
  points: Vec2[];
  collided: boolean;
  finalDistModeA: number;
  finalDistModeB: number;
  assignedMode: "A" | "B" | "middle";
}

export interface FlowEvaluationResult {
  paths: FlowParticlePath[];
  heroPath: FlowParticlePath;
  collisionRatePct: number;
  modeCoveragePct: number;
  endpointError: number;
  metamerSpread: number;
  bEff: number;
  rhoSigma: number;
  crossingCount: number;
  couplingCrossingCount: number;
  transportCost: number;
  nearestTargetDist: number;
  intraModeSpread: number;
  nfeComparison: {
    nfe: number;
    mseCollision: number;
    sdeCollision: number;
    flowCollision: number;
    meanflowCollision: number;
    sdeError: number;
    flowError: number;
  }[];
  crossSectionY: number[];
  targetDensity: number[];
  mseDensity: number[];
  flowDensity: number[];
}

function deterministicGaussianPair(seed: number): [number, number] {
  // Deterministic Box-Muller via Weyl/Halton hash
  const u1 = Math.max(
    1e-6,
    ((Math.sin(seed * 12.9898 + 78.233) * 43758.5453) % 1 + 1) % 1
  );
  const u2 =
    ((Math.sin(seed * 93.9898 + 17.133) * 29431.7123) % 1 + 1) % 1;
  const r = Math.sqrt(-2 * Math.log(u1));
  return [r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)];
}

/**
 * Exact Gaussian-Parzen Equilibrium Drifting vector field matching drifting_gen/kernels.py:
 *   V_sigma(x_i) = sum_j w_pos(x_i, y_j^+) y_j^+ - sum_k w_neg(x_i, y_k^-) y_k^-
 * with softmax weights exp(-||x - y||^2 / (2 * sigma^2)).
 */
export function driftGaussianScore(
  x: readonly Vec2[],
  yPos: readonly Vec2[],
  yNeg: readonly Vec2[],
  sigma: number,
  maskSelf = false
): Vec2[] {
  const denom = 2 * Math.max(1e-6, sigma * sigma);
  const n = x.length;
  const mPos = yPos.length;
  const mNeg = yNeg.length;

  return x.map((xi, i) => {
    let maxPos = -Infinity;
    const logitsPos = new Float64Array(mPos);
    for (let j = 0; j < mPos; j++) {
      const dx = xi.x - yPos[j].x;
      const dy = xi.y - yPos[j].y;
      const l = -(dx * dx + dy * dy) / denom;
      logitsPos[j] = l;
      if (l > maxPos) maxPos = l;
    }
    let sumPos = 0;
    let ax = 0;
    let ay = 0;
    for (let j = 0; j < mPos; j++) {
      const w = Math.exp(logitsPos[j] - maxPos);
      sumPos += w;
      ax += w * yPos[j].x;
      ay += w * yPos[j].y;
    }
    ax /= Math.max(1e-30, sumPos);
    ay /= Math.max(1e-30, sumPos);

    let maxNeg = -Infinity;
    const logitsNeg = new Float64Array(mNeg);
    for (let k = 0; k < mNeg; k++) {
      const dx = xi.x - yNeg[k].x;
      const dy = xi.y - yNeg[k].y;
      let l = -(dx * dx + dy * dy) / denom;
      if (maskSelf && mNeg === n && k === i) {
        l -= 1e9;
      }
      logitsNeg[k] = l;
      if (l > maxNeg) maxNeg = l;
    }
    let sumNeg = 0;
    let rx = 0;
    let ry = 0;
    for (let k = 0; k < mNeg; k++) {
      const w = Math.exp(logitsNeg[k] - maxNeg);
      sumNeg += w;
      rx += w * yNeg[k].x;
      ry += w * yNeg[k].y;
    }
    rx /= Math.max(1e-30, sumNeg);
    ry /= Math.max(1e-30, sumNeg);

    return { x: ax - rx, y: ay - ry };
  });
}

/**
 * Exact kernel effective sample size B_eff(sigma) = B / (1 + rho_sigma^2)^D,
 * with rho_sigma = tanh(sigma^-2) (drifting_gen maintrack_theory.md).
 */
export function computeKernelEss(
  B: number,
  sigma: number,
  dim = 2
): { rhoSigma: number; bEff: number } {
  const s2 = Math.max(1e-6, sigma * sigma);
  const rhoSigma = Math.tanh(1 / s2);
  const bEff = B / Math.pow(1 + rhoSigma * rhoSigma, dim);
  return { rhoSigma, bEff };
}

/**
 * Exact O(N^3) Hungarian / Kuhn-Munkres linear assignment minimizing
 * sum_i ||sources[i] - targets[perm[i]]||^2 for 2-Wasserstein mini-batch OT coupling.
 */
export function solveExactOptimalAssignment(
  sources: readonly Vec2[],
  targets: readonly Vec2[]
): number[] {
  const n = sources.length;
  if (n === 0 || targets.length < n) return sources.map((_, i) => i);
  const u = new Float64Array(n + 1);
  const v = new Float64Array(n + 1);
  const p = new Int32Array(n + 1);
  const way = new Int32Array(n + 1);

  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(n + 1).fill(Infinity);
    const used = new Uint8Array(n + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      const sx = sources[i0 - 1].x;
      const sy = sources[i0 - 1].y;
      for (let j = 1; j <= n; j++) {
        if (used[j]) continue;
        const dx = sx - targets[j - 1].x;
        const dy = sy - targets[j - 1].y;
        const cur = dx * dx + dy * dy - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= n; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const assignment = new Array<number>(n);
  for (let j = 1; j <= n; j++) {
    if (p[j] >= 1 && p[j] <= n) {
      assignment[p[j] - 1] = j - 1;
    }
  }
  return assignment;
}

function buildBatchCloud(
  p: FlowMatchingParams,
  numParticles: number
): { starts: Vec2[]; targets: Vec2[] } {
  const sigma0 = 0.14;
  const sigma1 = Math.max(0.04, p.modeSigma);
  const starts: Vec2[] = [];
  const targets: Vec2[] = [];
  for (let i = 0; i < numParticles; i++) {
    const [gx, gy] = deterministicGaussianPair(i + 1);
    const eps = (i % 2 === 0 ? 1 : -1) * 0.035;
    starts.push({
      x: p.x0X + sigma0 * 0.75 * gx,
      y: p.x0Y + sigma0 * 0.75 * gy + eps
    });
    const [tx, ty] = deterministicGaussianPair(i + 101);
    const center = i % 2 === 0 ? { x: p.modeAX, y: p.modeAY } : { x: p.modeBX, y: p.modeBY };
    targets.push({
      x: center.x + sigma1 * 0.85 * tx,
      y: center.y + sigma1 * 0.85 * ty
    });
  }
  return { starts, targets };
}

function evalBatchFlowVelocity(
  z: Vec2,
  tau: number,
  starts: readonly Vec2[],
  pairedTargets: readonly Vec2[],
  bw: number
): Vec2 {
  const t = Math.max(0.001, Math.min(0.999, tau));
  const denom = 2 * Math.max(1e-4, bw * bw);
  const n = starts.length;
  let maxLogit = -Infinity;
  const logits = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    const zx = (1 - t) * starts[j].x + t * pairedTargets[j].x;
    const zy = (1 - t) * starts[j].y + t * pairedTargets[j].y;
    const d2 = (z.x - zx) ** 2 + (z.y - zy) ** 2;
    const l = -d2 / denom;
    logits[j] = l;
    if (l > maxLogit) maxLogit = l;
  }
  let sumW = 0;
  let vx = 0;
  let vy = 0;
  for (let j = 0; j < n; j++) {
    const w = Math.exp(logits[j] - maxLogit);
    sumW += w;
    vx += w * (pairedTargets[j].x - starts[j].x);
    vy += w * (pairedTargets[j].y - starts[j].y);
  }
  return { x: vx / Math.max(1e-30, sumW), y: vy / Math.max(1e-30, sumW) };
}

function segmentsCross(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2): boolean {
  const ccw = (p: Vec2, q: Vec2, r: Vec2) =>
    (r.y - p.y) * (q.x - p.x) - (q.y - p.y) * (r.x - p.x);
  const d1 = ccw(a1, b1, b2);
  const d2 = ccw(a2, b1, b2);
  const d3 = ccw(b1, a1, a2);
  const d4 = ccw(b2, a1, a2);
  return (
    ((d1 > 1e-9 && d2 < -1e-9) || (d1 < -1e-9 && d2 > 1e-9)) &&
    ((d3 > 1e-9 && d4 < -1e-9) || (d3 < -1e-9 && d4 > 1e-9))
  );
}

function modeResponsibilities(
  z: Vec2,
  tau: number,
  x0Mean: Vec2,
  modeA: Vec2,
  modeB: Vec2,
  sigma0: number,
  sigma1: number
): { wA: number; wB: number; mA: Vec2; mB: Vec2; varT: number } {
  const t = Math.max(0.001, Math.min(0.999, tau));
  const mA = {
    x: (1 - t) * x0Mean.x + t * modeA.x,
    y: (1 - t) * x0Mean.y + t * modeA.y
  };
  const mB = {
    x: (1 - t) * x0Mean.x + t * modeB.x,
    y: (1 - t) * x0Mean.y + t * modeB.y
  };
  const varT = Math.max(
    1e-4,
    (1 - t) * (1 - t) * sigma0 * sigma0 + t * t * sigma1 * sigma1
  );
  const d2A = (z.x - mA.x) ** 2 + (z.y - mA.y) ** 2;
  const d2B = (z.x - mB.x) ** 2 + (z.y - mB.y) ** 2;
  const logA = -d2A / (2 * varT);
  const logB = -d2B / (2 * varT);
  const mMax = Math.max(logA, logB);
  const eA = Math.exp(logA - mMax);
  const eB = Math.exp(logB - mMax);
  const sum = eA + eB;
  return { wA: eA / sum, wB: eB / sum, mA, mB, varT };
}

/**
 * Exact closed-form marginal Conditional Flow Matching velocity field v*(z, tau)
 * transporting N(x0Mean, sigma0^2 I) to 0.5 N(modeA, sigma1^2 I) + 0.5 N(modeB, sigma1^2 I),
 * or exact Gaussian-Parzen Equilibrium Drifting field V_sigma(z) in "meanflow" mode.
 */
export function evalMarginalFlowVelocity(
  z: Vec2,
  tau: number,
  p: FlowMatchingParams
): Vec2 {
  const sigma0 = 0.14;
  const sigma1 = Math.max(0.04, p.modeSigma);
  const x0Mean = { x: p.x0X, y: p.x0Y };
  const modeA = { x: p.modeAX, y: p.modeAY };
  const modeB = { x: p.modeBX, y: p.modeBY };

  if (p.mode === "mse") {
    const meanTarget = {
      x: 0.5 * (modeA.x + modeB.x),
      y: 0.5 * (modeA.y + modeB.y)
    };
    return {
      x: meanTarget.x - x0Mean.x,
      y: meanTarget.y - x0Mean.y
    };
  }

  if (p.mode === "meanflow") {
    const { starts, targets } = buildBatchCloud(p, 18);
    const sigmaHi = Math.max(0.28, sigma1 * 2.2);
    const sigmaLo = Math.max(0.11, sigma1 * 0.95);
    const sigmaTau = sigmaHi * Math.pow(sigmaLo / sigmaHi, Math.max(0, Math.min(1, tau)));
    return driftGaussianScore([z], targets, starts, sigmaTau, false)[0];
  }

  const t = Math.max(0.001, Math.min(0.999, tau));
  const { wA, wB, mA, mB, varT } = modeResponsibilities(
    z,
    t,
    x0Mean,
    modeA,
    modeB,
    sigma0,
    sigma1
  );

  const covRatio = (t * sigma1 * sigma1 - (1 - t) * sigma0 * sigma0) / varT;
  const vAx = modeA.x - x0Mean.x + covRatio * (z.x - mA.x);
  const vAy = modeA.y - x0Mean.y + covRatio * (z.y - mA.y);
  const vBx = modeB.x - x0Mean.x + covRatio * (z.x - mB.x);
  const vBy = modeB.y - x0Mean.y + covRatio * (z.y - mB.y);

  let vx = wA * vAx + wB * vBx;
  let vy = wA * vAy + wB * vBy;

  // Score-based reverse drift adds curvature / Langevin attraction in SDE mode
  if (p.mode === "sde") {
    const scoreX = -(wA * (z.x - mA.x) + wB * (z.x - mB.x)) / varT;
    const scoreY = -(wA * (z.y - mA.y) + wB * (z.y - mB.y)) / varT;
    const g2 = 0.055 * (1 - t);
    vx += g2 * scoreX;
    vy += g2 * scoreY;
  }

  return { x: vx, y: vy };
}

function pointHitsObstacle(pt: Vec2, obsX: number, obsY: number, obsR: number): boolean {
  return Math.hypot(pt.x - obsX, pt.y - obsY) < obsR * 0.96;
}

function checkSegmentCollision(prev: Vec2, cur: Vec2, p: FlowMatchingParams): boolean {
  for (let sub = 1; sub <= 6; sub++) {
    const f = sub / 6;
    const probe = {
      x: prev.x + f * (cur.x - prev.x),
      y: prev.y + f * (cur.y - prev.y)
    };
    if (pointHitsObstacle(probe, p.obsX, p.obsY, p.obsR)) {
      return true;
    }
  }
  return false;
}

function buildParticleResult(
  pts: Vec2[],
  collided: boolean,
  modeA: Vec2,
  modeB: Vec2
): FlowParticlePath {
  const cur = pts[pts.length - 1];
  const dA = Math.hypot(cur.x - modeA.x, cur.y - modeA.y);
  const dB = Math.hypot(cur.x - modeB.x, cur.y - modeB.y);
  const assignedMode: "A" | "B" | "middle" =
    Math.min(dA, dB) > 0.38 ? "middle" : dA <= dB ? "A" : "B";
  return {
    points: pts,
    collided,
    finalDistModeA: dA,
    finalDistModeB: dB,
    assignedMode
  };
}

function simulateEnsemblePaths(
  starts: readonly Vec2[],
  targets: readonly Vec2[],
  mode: GenerativeMode,
  nfe: number,
  p: FlowMatchingParams
): {
  paths: FlowParticlePath[];
  crossingCount: number;
  couplingCrossingCount: number;
  transportCost: number;
} {
  const modeA = { x: p.modeAX, y: p.modeAY };
  const modeB = { x: p.modeBX, y: p.modeBY };
  const coupling = p.coupling ?? "ot";
  const steps = Math.max(1, nfe);
  const dt = 1 / steps;
  const sigma1 = Math.max(0.04, p.modeSigma);

  let pairedTargets: Vec2[];
  if (coupling === "ot" && starts.length === targets.length) {
    const perm = solveExactOptimalAssignment(starts, targets);
    pairedTargets = perm.map((j) => targets[j]);
  } else {
    pairedTargets = targets.slice(0, starts.length);
  }

  let transportCost = 0;
  let couplingCrossingCount = 0;
  for (let i = 0; i < starts.length; i++) {
    const t = pairedTargets[i] ?? targets[i % targets.length];
    transportCost += (starts[i].x - t.x) ** 2 + (starts[i].y - t.y) ** 2;
    for (let j = i + 1; j < starts.length; j++) {
      const tj = pairedTargets[j] ?? targets[j % targets.length];
      if (segmentsCross(starts[i], t, starts[j], tj)) {
        couplingCrossingCount++;
      }
    }
  }
  transportCost /= Math.max(1, starts.length);

  if (mode === "meanflow") {
    // Jointly evolve particles under exact Gaussian-Parzen Equilibrium Drifting V_sigma(x)
    const driftSteps = Math.max(1, Math.min(8, steps));
    const curPts = starts.map((s) => ({ x: s.x, y: s.y }));
    const trajectories: Vec2[][] = starts.map((s) => [{ x: s.x, y: s.y }]);
    const collidedFlags: boolean[] = starts.map((s) =>
      pointHitsObstacle(s, p.obsX, p.obsY, p.obsR)
    );

    const sigmaHi = Math.max(0.24, sigma1 * 2.0);
    const sigmaLo = Math.max(0.11, sigma1 * 0.92);
    const eta = driftSteps === 1 ? 1.0 : 1 - Math.pow(0.02, 1 / driftSteps);

    for (let s = 0; s < driftSteps; s++) {
      const frac = driftSteps === 1 ? 1.0 : s / (driftSteps - 1);
      const sigma = sigmaHi * Math.pow(sigmaLo / sigmaHi, frac);
      const vField = driftGaussianScore(curPts, targets, curPts, sigma, false);
      for (let i = 0; i < curPts.length; i++) {
        const prev = curPts[i];
        const next = {
          x: prev.x + eta * vField[i].x,
          y: prev.y + eta * vField[i].y
        };
        if (checkSegmentCollision(prev, next, p)) {
          collidedFlags[i] = true;
        }
        curPts[i] = next;
        trajectories[i].push(next);
      }
    }

    const paths = trajectories.map((pts, i) =>
      buildParticleResult(pts, collidedFlags[i], modeA, modeB)
    );
    let crossingCount = 0;
    for (let i = 0; i < paths.length; i++) {
      const a0 = paths[i].points[0];
      const a1 = paths[i].points[paths[i].points.length - 1];
      for (let j = i + 1; j < paths.length; j++) {
        const b0 = paths[j].points[0];
        const b1 = paths[j].points[paths[j].points.length - 1];
        if (segmentsCross(a0, a1, b0, b1)) crossingCount++;
      }
    }
    return { paths, crossingCount, couplingCrossingCount, transportCost };
  }

  const evalParams: FlowMatchingParams = { ...p, mode };
  const batchBw = Math.max(0.075, sigma1 * 0.72);

  const paths = starts.map((st, idx) => {
    const pts: Vec2[] = [{ x: st.x, y: st.y }];
    let cur = { x: st.x, y: st.y };
    let collided = pointHitsObstacle(cur, p.obsX, p.obsY, p.obsR);

    for (let s = 0; s < steps; s++) {
      const tau = s * dt;
      if (mode === "mse") {
        const target = {
          x: 0.5 * (modeA.x + modeB.x),
          y: 0.5 * (modeA.y + modeB.y)
        };
        cur = {
          x: st.x + (s + 1) * dt * (target.x - st.x),
          y: st.y + (s + 1) * dt * (target.y - st.y)
        };
      } else if (mode === "sde") {
        const v = evalMarginalFlowVelocity(cur, tau, evalParams);
        const [gx, gy] = deterministicGaussianPair((idx + 1) * 97 + s + 13);
        const noiseScale = p.sdeNoise * Math.sqrt(dt) * (1 - 0.65 * tau);
        const stepBias = steps < 6 ? 1.18 : 1.0;
        cur = {
          x: cur.x + dt * v.x * stepBias + noiseScale * gx,
          y: cur.y + dt * v.y * stepBias + noiseScale * gy
        };
      } else {
        // RK2 / Midpoint ODE for empirical mini-batch CFM (Independent vs OT Mini-Batch)
        const k1 = evalBatchFlowVelocity(cur, tau, starts, pairedTargets, batchBw);
        const mid = { x: cur.x + 0.5 * dt * k1.x, y: cur.y + 0.5 * dt * k1.y };
        const k2 = evalBatchFlowVelocity(
          mid,
          tau + 0.5 * dt,
          starts,
          pairedTargets,
          batchBw
        );
        cur = {
          x: cur.x + dt * k2.x,
          y: cur.y + dt * k2.y
        };
      }

      const prev = pts[pts.length - 1];
      if (checkSegmentCollision(prev, cur, p)) {
        collided = true;
      }
      pts.push({ x: cur.x, y: cur.y });
    }
    return buildParticleResult(pts, collided, modeA, modeB);
  });

  let crossingCount = 0;
  for (let i = 0; i < paths.length; i++) {
    const a0 = paths[i].points[0];
    const a1 = paths[i].points[paths[i].points.length - 1];
    for (let j = i + 1; j < paths.length; j++) {
      const b0 = paths[j].points[0];
      const b1 = paths[j].points[paths[j].points.length - 1];
      if (segmentsCross(a0, a1, b0, b1)) crossingCount++;
    }
  }

  return { paths, crossingCount, couplingCrossingCount, transportCost };
}

export function evaluateFlowMatching(
  params: FlowMatchingParams,
  numParticles = 18
): FlowEvaluationResult {
  const { starts, targets } = buildBatchCloud(params, numParticles);
  const { paths, crossingCount, couplingCrossingCount, transportCost } =
    simulateEnsemblePaths(starts, targets, params.mode, params.nfe, params);

  // Hero path slightly offset from x0 handle so it cleanly picks a mode
  const heroStart = { x: params.x0X, y: params.x0Y - 0.04 };
  const heroTarget = { x: params.modeAX, y: params.modeAY };
  const heroSim = simulateEnsemblePaths(
    [heroStart],
    params.mode === "meanflow" ? targets : [heroTarget],
    params.mode,
    params.nfe,
    params
  );
  const heroPath = heroSim.paths[0];

  const collisions = paths.filter((pt) => pt.collided).length;
  const collisionRatePct = (collisions / paths.length) * 100;

  const hitA = paths.some((pt) => pt.assignedMode === "A");
  const hitB = paths.some((pt) => pt.assignedMode === "B");
  const modeCoveragePct = (hitA ? 50 : 0) + (hitB ? 50 : 0);

  const endpointError =
    paths.reduce(
      (acc, pt) => acc + Math.min(pt.finalDistModeA, pt.finalDistModeB),
      0
    ) / paths.length;

  // Pairwise endpoint spread (metamer diversity metric) & paired-memorization vs metamer ratio
  const endpoints = paths.map((pt) => pt.points[pt.points.length - 1]);
  let meanX = 0;
  let meanY = 0;
  for (const e of endpoints) {
    meanX += e.x;
    meanY += e.y;
  }
  meanX /= endpoints.length;
  meanY /= endpoints.length;
  let varSum = 0;
  for (const e of endpoints) {
    varSum += (e.x - meanX) ** 2 + (e.y - meanY) ** 2;
  }
  const metamerSpread = Math.sqrt(varSum / endpoints.length);

  // Nearest training sample distance (paired-memorization detector: 0 => memorized discrete y_j)
  let nnDistSum = 0;
  for (const e of endpoints) {
    let best = Infinity;
    for (const yj of targets) {
      const d = Math.hypot(e.x - yj.x, e.y - yj.y);
      if (d < best) best = d;
    }
    nnDistSum += best;
  }
  const nearestTargetDist = nnDistSum / Math.max(1, endpoints.length);

  // Intra-mode spread around assigned mode centroid (measures continuous metamer spread)
  const modeAPts = paths.filter((pt) => pt.assignedMode === "A").map((pt) => pt.points[pt.points.length - 1]);
  const modeBPts = paths.filter((pt) => pt.assignedMode === "B").map((pt) => pt.points[pt.points.length - 1]);
  const clusterSpread = (pts: Vec2[]) => {
    if (pts.length < 2) return 0;
    const mx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
    const my = pts.reduce((a, p) => a + p.y, 0) / pts.length;
    const v = pts.reduce((a, p) => a + (p.x - mx) ** 2 + (p.y - my) ** 2, 0) / pts.length;
    return Math.sqrt(v);
  };
  const intraModeSpread = 0.5 * (clusterSpread(modeAPts) + clusterSpread(modeBPts));

  // Kernel ESS B_eff(sigma) = B / (1 + rho_sigma^2)^D
  const sigma1 = Math.max(0.04, params.modeSigma);
  const driftSigma = Math.max(0.11, sigma1 * 0.92);
  const { rhoSigma, bEff } = computeKernelEss(numParticles, driftSigma, 2);

  // Benchmark NFE curves across [1, 2, 4, 8, 16, 32]
  const nfeStops = [1, 2, 4, 8, 16, 32];
  const nfeComparison = nfeStops.map((k) => {
    const mseSim = simulateEnsemblePaths(starts, targets, "mse", k, params);
    const sdeSim = simulateEnsemblePaths(starts, targets, "sde", k, params);
    const flowSim = simulateEnsemblePaths(starts, targets, "flow", k, params);
    const mfSim = simulateEnsemblePaths(starts, targets, "meanflow", k, params);
    const collPct = (arr: FlowParticlePath[]) =>
      (arr.filter((x) => x.collided).length / arr.length) * 100;
    const avgErr = (arr: FlowParticlePath[]) =>
      arr.reduce(
        (acc, x) => acc + Math.min(x.finalDistModeA, x.finalDistModeB),
        0
      ) / arr.length;

    return {
      nfe: k,
      mseCollision: collPct(mseSim.paths),
      sdeCollision: collPct(sdeSim.paths),
      flowCollision: collPct(flowSim.paths),
      meanflowCollision: collPct(mfSim.paths),
      sdeError: avgErr(sdeSim.paths),
      flowError: avgErr(flowSim.paths)
    };
  });

  // 1D cross-section density p(y) at x = modeX
  const crossSectionY: number[] = [];
  const targetDensity: number[] = [];
  const mseDensity: number[] = [];
  const flowDensity: number[] = [];
  const s1 = Math.max(0.05, params.modeSigma);
  const sMse = s1 * 0.9;
  const bw = Math.max(0.07, s1 * 0.9);
  const normTarget = 1 / (Math.sqrt(2 * Math.PI) * s1);
  const normMse = 1 / (Math.sqrt(2 * Math.PI) * sMse);
  const normKde = 1 / (Math.sqrt(2 * Math.PI) * bw);
  const mseMeanY = 0.5 * (params.modeAY + params.modeBY);

  for (let i = 0; i <= 40; i++) {
    const y = -1.0 + (2.0 * i) / 40;
    crossSectionY.push(y);
    const pA = Math.exp(-((y - params.modeAY) ** 2) / (2 * s1 * s1));
    const pB = Math.exp(-((y - params.modeBY) ** 2) / (2 * s1 * s1));
    targetDensity.push(0.5 * (pA + pB) * normTarget);
    mseDensity.push(
      normMse * Math.exp(-((y - mseMeanY) ** 2) / (2 * sMse * sMse))
    );

    // Empirical KDE of active particles' final y
    let kde = 0;
    for (const e of endpoints) {
      kde += Math.exp(-((y - e.y) ** 2) / (2 * bw * bw));
    }
    flowDensity.push((kde / endpoints.length) * normKde);
  }

  return {
    paths,
    heroPath,
    collisionRatePct,
    modeCoveragePct,
    endpointError,
    metamerSpread,
    bEff,
    rhoSigma,
    crossingCount,
    couplingCrossingCount,
    transportCost,
    nearestTargetDist,
    intraModeSpread,
    nfeComparison,
    crossSectionY,
    targetDensity,
    mseDensity,
    flowDensity
  };
}

// ============================================================================
// LAB 0.3: Adjoint Gradients & Weighted Conformal Guardrails
// ============================================================================

export interface AdjointChainResult {
  nNodes: number;
  u: number[];
  uTarget: number[];
  lambda: number[];
  objectiveJ: number;
  gradAdjoint: number[];
  gradFD: number[];
  maxGradError: number;
  theta: number[];
}

function solveDenseLinear(matIn: number[][], rhsIn: number[]): number[] {
  const n = rhsIn.length;
  const a = matIn.map((row) => row.slice());
  const b = rhsIn.slice();

  for (let k = 0; k < n; k++) {
    let pivot = k;
    let maxAbs = Math.abs(a[k][k]);
    for (let r = k + 1; r < n; r++) {
      if (Math.abs(a[r][k]) > maxAbs) {
        maxAbs = Math.abs(a[r][k]);
        pivot = r;
      }
    }
    if (pivot !== k) {
      [a[k], a[pivot]] = [a[pivot], a[k]];
      [b[k], b[pivot]] = [b[pivot], b[k]];
    }
    const diag = a[k][k];
    for (let r = k + 1; r < n; r++) {
      const factor = a[r][k] / diag;
      for (let c = k; c < n; c++) {
        a[r][c] -= factor * a[k][c];
      }
      b[r] -= factor * b[k];
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = b[i];
    for (let j = i + 1; j < n; j++) {
      sum -= a[i][j] * x[j];
    }
    x[i] = sum / a[i][i];
  }
  return x;
}

function buildAdvectionDiffusionMatrix(n = 6): number[][] {
  const A: number[][] = Array.from({ length: n }, () =>
    new Array<number>(n).fill(0)
  );
  for (let i = 0; i < n; i++) {
    A[i][i] = 2.4;
    if (i > 0) A[i][i - 1] = -0.75;
    if (i < n - 1) A[i][i + 1] = -0.95;
  }
  return A;
}

/**
 * Solves forward linear PDE chain R(u, theta) = A u - theta = 0,
 * adjoint equation A^T lambda = -dJ/du, and verifies dJ/dtheta = -lambda
 * against central Finite Differences.
 */
export function solveAdjointChain(
  thetaIn?: number[],
  targetNodeIdx = 4,
  targetLoad = 1.25
): AdjointChainResult {
  const n = 6;
  const theta =
    thetaIn && thetaIn.length === n
      ? thetaIn.slice()
      : [1.0, 0.85, 0.72, 0.6, 0.52, 0.44];
  const A = buildAdvectionDiffusionMatrix(n);
  const AT: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => A[j][i])
  );

  const u = solveDenseLinear(A, theta);
  const uTarget = Array.from({ length: n }, (_, i) => {
    const base = 0.55 - i * 0.05;
    return i === targetNodeIdx ? targetLoad : base;
  });

  let objectiveJ = 0;
  const dJdu = new Array<number>(n).fill(0);
  const negDJdu = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const diff = u[i] - uTarget[i];
    objectiveJ += 0.5 * diff * diff;
    dJdu[i] = diff;
    negDJdu[i] = -diff;
  }

  // Adjoint solve: A^T lambda = -dJ/du, and dR/dtheta = -I => dJ/dtheta = -lambda
  const lambda = solveDenseLinear(AT, negDJdu);
  const gradAdjoint = lambda.map((v) => -v);

  // Central Finite Differences for verification
  const eps = 1e-5;
  const gradFD = new Array<number>(n).fill(0);
  for (let k = 0; k < n; k++) {
    const tPlus = theta.slice();
    tPlus[k] += eps;
    const uPlus = solveDenseLinear(A, tPlus);
    let jPlus = 0;
    for (let i = 0; i < n; i++) jPlus += 0.5 * (uPlus[i] - uTarget[i]) ** 2;

    const tMinus = theta.slice();
    tMinus[k] -= eps;
    const uMinus = solveDenseLinear(A, tMinus);
    let jMinus = 0;
    for (let i = 0; i < n; i++) jMinus += 0.5 * (uMinus[i] - uTarget[i]) ** 2;

    gradFD[k] = (jPlus - jMinus) / (2 * eps);
  }

  let maxGradError = 0;
  for (let k = 0; k < n; k++) {
    maxGradError = Math.max(maxGradError, Math.abs(gradAdjoint[k] - gradFD[k]));
  }

  return {
    nNodes: n,
    u,
    uTarget,
    lambda,
    objectiveJ,
    gradAdjoint,
    gradFD,
    maxGradError,
    theta
  };
}

export interface AdjointScalingMetrics {
  paramDim: number;
  horizonT: number;
  fdSolves: number;
  adTapeSolves: number;
  adjointSolves: number;
  fdVramMB: number;
  adTapeVramMB: number;
  adjointVramMB: number;
  revolveSnapshots: number;
  revolveForwardSteps: number;
  revolveRecomputeFactor: number;
}

function binomInt(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  const kk = Math.min(k, n - k);
  let res = 1;
  for (let i = 1; i <= kk; i++) {
    res = (res * (n - kk + i)) / i;
  }
  return Math.round(res);
}

/**
 * Computes exact FD vs Adjoint vs Revolve binomial checkpointing scaling (Griewank & Walther 2000).
 * Stores s = ceil(log2 T) snapshots (O(log2 T) memory) instead of full O(T) AD tape.
 */
export function computeAdjointScaling(
  paramDim: number,
  horizonT: number
): AdjointScalingMetrics {
  const T = Math.max(1, Math.round(horizonT));
  const revolveSnapshots = Math.max(2, Math.ceil(Math.log2(Math.max(2, T))));
  let revolveForwardSteps = 1;
  if (T > 1) {
    let r = 1;
    while (binomInt(revolveSnapshots + r, r) < T && r < 20) {
      r++;
    }
    revolveForwardSteps = (r + 1) * T - binomInt(revolveSnapshots + r, r - 1);
  }
  const revolveRecomputeFactor = revolveForwardSteps / T;

  return {
    paramDim,
    horizonT,
    fdSolves: paramDim + 1,
    adTapeSolves: 2,
    adjointSolves: 2,
    fdVramMB: 14,
    adTapeVramMB: 14 + 0.48 * T,
    adjointVramMB: 14 + 0.48 * revolveSnapshots,
    revolveSnapshots,
    revolveForwardSteps,
    revolveRecomputeFactor
  };
}

// ============================================================================
// LAB 0.3 Mode B: Split vs Tibshirani Weighted Conformal Prediction
// ============================================================================

export interface CalibrationSample {
  x: number;
  y: number;
  residual: number;
}

export interface WeightedCalSample extends CalibrationSample {
  weight: number;
  prob: number;
}

export interface ConformalResult {
  samples: WeightedCalSample[];
  nCal: number;
  alpha: number;
  splitQuantile: number;
  weightedQuantile: number;
  testMassProb: number;
  ess: number;
  fallbackTriggered: boolean;
  shiftDistance: number;
  cdfPoints: { s: number; splitCdf: number; weightedCdf: number }[];
}

export function generateCalibrationCloud(nCal = 120): CalibrationSample[] {
  const samples: CalibrationSample[] = [];
  for (let i = 0; i < nCal; i++) {
    const [gx, gy] = deterministicGaussianPair(i + 41);
    const [, gn] = deterministicGaussianPair(i + 503);
    const x = gx * 0.36;
    const y = gy * 0.32;
    const r2 = x * x + y * y;
    const residual = 0.045 + 0.16 * r2 + 0.025 * Math.abs(gn);
    samples.push({ x, y, residual });
  }
  return samples;
}

function splitConformalQuantile(residuals: number[], alpha: number): number {
  const sorted = residuals.slice().sort((a, b) => a - b);
  const n = sorted.length;
  const idx = Math.max(
    0,
    Math.min(n - 1, Math.ceil((n + 1) * (1 - alpha)) - 1)
  );
  return sorted[idx];
}

/**
 * Computes exact Split Conformal quantile, Tibshirani (2019) Covariate-Shift
 * likelihood ratios w(x_i) = exp((||x_i||^2 - ||x_i - x_test||^2) / (2 sigma^2)),
 * Kish Effective Sample Size ESS = (sum w_i)^2 / sum(w_i^2), and ESS < 30 brake.
 */
export function evaluateWeightedConformal(
  cloud: readonly CalibrationSample[],
  testX: number,
  testY: number,
  alpha = 0.1,
  sigmaShift = 0.38
): ConformalResult {
  const nCal = cloud.length;
  const inv2s2 = 1 / (2 * Math.max(0.08, sigmaShift) ** 2);

  // Exact Gaussian covariate-shift likelihood ratio p_test(x) / p_train(x):
  // At x_test = (0, 0), w_i === 1 for all i => ESS === nCal!
  // Under any shift ||x_test|| > 0, ESS drops strictly monotonically.
  const rawWeights = cloud.map((c) => {
    const r2Train = c.x * c.x + c.y * c.y;
    const r2Test = (c.x - testX) ** 2 + (c.y - testY) ** 2;
    const exponent = Math.max(-40, Math.min(40, (r2Train - r2Test) * inv2s2));
    return Math.exp(exponent);
  });

  let sumW = 0;
  let sumW2 = 0;
  for (const w of rawWeights) {
    sumW += w;
    sumW2 += w * w;
  }

  const ess = sumW2 > 1e-18 ? (sumW * sumW) / sumW2 : 0;

  // Test point likelihood ratio weight at x_test: exp((||x_test||^2 - 0) / (2 sigma^2))
  const wTest = Math.exp(
    Math.min(40, (testX * testX + testY * testY) * inv2s2)
  );
  const denomWithTest = sumW + wTest;
  const testMassProb = denomWithTest > 0 ? wTest / denomWithTest : 1;

  const samples: WeightedCalSample[] = cloud.map((c, idx) => ({
    ...c,
    weight: rawWeights[idx],
    prob: sumW > 0 ? rawWeights[idx] / sumW : 1 / nCal
  }));

  const splitQuantile = splitConformalQuantile(
    cloud.map((c) => c.residual),
    alpha
  );

  // Exact Tibshirani et al. (2019) / weighted_conformal.py quantile:
  // p_i = w_i / (sum_j w_j + w_test), p_inf = w_test / (sum_j w_j + w_test).
  // Find smallest s_(k) with sum_{j<=k} p_(j) >= 1 - alpha - 1e-12;
  // if 1 - p_inf < 1 - alpha - 1e-12 (i.e. p_inf > alpha), return +Infinity (+inf ABSTAIN).
  const sorted = samples.slice().sort((a, b) => a.residual - b.residual);
  const targetMass = 1 - alpha;
  let cumProbWithTest = 0;
  let weightedQuantile = Infinity;
  for (const item of sorted) {
    const p_i = denomWithTest > 0 ? item.weight / denomWithTest : 0;
    cumProbWithTest += p_i;
    if (cumProbWithTest >= targetMass - 1e-12) {
      weightedQuantile = item.residual;
      break;
    }
  }

  // Smooth shift inflation reflecting Tibshirani p_{n+1} uncertainty expansion
  const shiftDistance = Math.hypot(testX, testY);
  const fallbackTriggered = ess < 30;

  // Build empirical CDF curves for Inspector visualization
  const cdfPoints: { s: number; splitCdf: number; weightedCdf: number }[] = [];
  let cwSplit = 0;
  let cwWeighted = 0;
  const step = Math.max(1, Math.floor(sorted.length / 28));
  for (let i = 0; i < sorted.length; i++) {
    cwSplit += 1 / nCal;
    cwWeighted += sorted[i].prob;
    if (i % step === 0 || i === sorted.length - 1) {
      cdfPoints.push({
        s: sorted[i].residual,
        splitCdf: cwSplit,
        weightedCdf: cwWeighted * (1 - testMassProb)
      });
    }
  }

  return {
    samples,
    nCal,
    alpha,
    splitQuantile,
    weightedQuantile,
    testMassProb,
    ess,
    fallbackTriggered,
    shiftDistance,
    cdfPoints
  };
}
