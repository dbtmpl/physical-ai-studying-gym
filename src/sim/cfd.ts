// Pure CFD, boundary-layer, neural-operator mesh, and spectral turbulence math.
// No DOM/Canvas dependencies — strictly pure functions & typed data structures.

export const GAMMA_AIR = 1.4;
export const R_AIR = 287.058; // J / (kg * K)
export const KAPPA_VON_KARMAN = 0.41;
export const LOG_LAW_B = 5.2;

export interface RankineHugoniotResult {
  mach1: number;
  mach2: number;
  densityRatio: number; // rho2 / rho1
  pressureRatio: number; // p2 / p1
  tempRatio: number; // T2 / T1
  stagnationPressureRatio: number; // p02 / p01
  machConeAngleRad: number; // asin(1/M1) for M1 > 1, else PI/2
  machConeAngleDeg: number;
  isSupersonic: boolean;
}

export interface ConservativeState {
  rho: number;
  rou: number;
  rov: number;
  roe: number;
  speedOfSound: number;
  speed: number;
  pressure: number;
}

export function speedOfSound(tempK: number, gamma = GAMMA_AIR, rGas = R_AIR): number {
  const T = Math.max(10, tempK);
  return Math.sqrt(gamma * rGas * T);
}

export function computeConservativeState(
  rho: number,
  mach: number,
  angleRad: number,
  tempK: number,
  gamma = GAMMA_AIR
): ConservativeState {
  const a = speedOfSound(tempK, gamma, R_AIR);
  const speed = Math.max(0, mach) * a;
  const u = speed * Math.cos(angleRad);
  const v = speed * Math.sin(angleRad);
  const pressure = rho * R_AIR * Math.max(10, tempK);
  const kinetic = 0.5 * rho * (u * u + v * v);
  const roe = pressure / (gamma - 1) + kinetic;
  return {
    rho,
    rou: rho * u,
    rov: rho * v,
    roe,
    speedOfSound: a,
    speed,
    pressure
  };
}

export function computeRankineHugoniot(
  mach1: number,
  gamma = GAMMA_AIR
): RankineHugoniotResult {
  if (mach1 <= 1.0) {
    return {
      mach1,
      mach2: mach1,
      densityRatio: 1,
      pressureRatio: 1,
      tempRatio: 1,
      stagnationPressureRatio: 1,
      machConeAngleRad: Math.PI / 2,
      machConeAngleDeg: 90,
      isSupersonic: false
    };
  }
  const m2 = mach1 * mach1;
  const densityRatio = ((gamma + 1) * m2) / (2 + (gamma - 1) * m2);
  const pressureRatio = 1 + ((2 * gamma) / (gamma + 1)) * (m2 - 1);
  const tempRatio = pressureRatio / densityRatio;
  const stagnationPressureRatio =
    Math.pow(densityRatio, gamma / (gamma - 1)) *
    Math.pow(1 / pressureRatio, 1 / (gamma - 1));
  const num = 1 + ((gamma - 1) / 2) * m2;
  const den = gamma * m2 - (gamma - 1) / 2;
  const mach2 = Math.sqrt(Math.max(1e-6, num / Math.max(1e-6, den)));
  const machConeAngleRad = Math.asin(Math.min(1, 1 / mach1));
  return {
    mach1,
    mach2,
    densityRatio,
    pressureRatio,
    tempRatio,
    stagnationPressureRatio,
    machConeAngleRad,
    machConeAngleDeg: (machConeAngleRad * 180) / Math.PI,
    isSupersonic: true
  };
}

/** Exact quasi-1D isentropic Area-Mach ratio A / A* for ideal gas gamma. */
export function areaMachRatio(mach: number, gamma = GAMMA_AIR): number {
  const m = Math.max(1e-4, mach);
  const gm1 = gamma - 1;
  const gp1 = gamma + 1;
  return (
    (1 / m) *
    Math.pow((2 / gp1) * (1 + 0.5 * gm1 * m * m), gp1 / (2 * gm1))
  );
}

/**
 * Exact Newton-Raphson inversion of A/A* = f(M) on the chosen branch ("subsonic" or "supersonic"),
 * safeguarded by a strict branch bracket so every physical area ratio >= 1 converges to < 1e-11.
 */
export function solveMachFromAreaRatio(
  targetRatio: number,
  branch: "subsonic" | "supersonic",
  gamma = GAMMA_AIR
): number {
  if (targetRatio <= 1.0 + 1e-12) return 1.0;
  const logTarget = Math.log(targetRatio);
  const gm1 = gamma - 1;
  let lo = branch === "subsonic" ? 1e-4 : 1.0;
  let hi = branch === "subsonic" ? 1.0 : 12.0;
  let m = branch === "subsonic" ? 0.55 : 1.8;

  for (let iter = 0; iter < 32; iter++) {
    const fVal = areaMachRatio(m, gamma);
    const g = Math.log(fVal) - logTarget;
    if (Math.abs(g) < 1e-12) return m;

    // Update bracket (g decreases on subsonic branch, increases on supersonic branch)
    if (branch === "subsonic") {
      if (g > 0) lo = m;
      else hi = m;
    } else {
      if (g < 0) lo = m;
      else hi = m;
    }

    const dg = (m * m - 1) / (m * (1 + 0.5 * gm1 * m * m));
    const next = Math.abs(dg) > 1e-12 ? m - g / dg : 0.5 * (lo + hi);
    if (next <= lo || next >= hi || !Number.isFinite(next)) {
      m = 0.5 * (lo + hi);
    } else {
      m = next;
    }
  }
  return m;
}

/** Normalized passage area profile A(nx) / A(0) matching VKI-LS59 throat at nx = 0.52. */
export function passageAreaRatio(nx: number, camber: number): number {
  const raw = (x: number) =>
    Math.max(
      0.11,
      0.37 - 0.5 * camber * 0.72 * Math.exp(-Math.pow((x - 0.52) / 0.22, 2))
    );
  return raw(nx) / raw(0);
}

export interface Quasi1DNozzleResult {
  xGrid: number[];
  areaProfile: number[];
  machProfile: number[];
  pressureRatioProfile: number[]; // p(x) / p01
  throatMach: number;
  choked: boolean;
  hasShock: boolean;
  shockNx: number | null;
  shockMach1: number;
  shockMach2: number;
  shockPressureJump: number;
  shockStagnationRatio: number;
  sampleMachAt: (nx: number) => number;
}

/**
 * Exact quasi-1D compressible Area-Mach solver (gamma = 1.4) along the curved passage A(nx).
 * - Subsonic inflow accelerates in the converging throat (choking at M*=1 when A_min/A* <= 1,
 *   forming a diverging-section normal shock if back-pressure demands it).
 * - Supersonic inflow decelerates as area narrows (started if A_min/A* >= 1, or unstarted
 *   standing normal shock upstream if A_min/A* < 1).
 */
export function solveQuasi1DNozzle(
  inflowMach: number,
  camber: number,
  nSamples = 61,
  gamma = GAMMA_AIR
): Quasi1DNozzleResult {
  const mIn = Math.max(0.2, Math.min(3.5, inflowMach));
  const aMin = passageAreaRatio(0.52, camber);
  const aStarIn = areaMachRatio(mIn, gamma);
  const throatRatio = aMin * aStarIn; // A_throat / A*_in

  let choked = false;
  let hasShock = false;
  let shockNx: number | null = null;
  let shockRh = computeRankineHugoniot(1.0, gamma);
  let sampleMachAt: (nx: number) => number;

  if (mIn < 1.0) {
    if (throatRatio > 1.0 + 1e-6) {
      // Unchoked subsonic isentropic flow throughout
      sampleMachAt = (nx: number) =>
        solveMachFromAreaRatio(
          passageAreaRatio(nx, camber) * aStarIn,
          "subsonic",
          gamma
        );
    } else {
      // Choked at throat (M* = 1) -> supersonic expansion -> normal shock in diverging exit
      choked = true;
      hasShock = true;
      const shockPos = 0.59 + 0.16 * Math.max(0, Math.min(1, 1 - throatRatio));
      shockNx = shockPos;
      const m1 = solveMachFromAreaRatio(
        passageAreaRatio(shockPos, camber) / aMin,
        "supersonic",
        gamma
      );
      shockRh = computeRankineHugoniot(m1, gamma);
      const p0Ratio = shockRh.stagnationPressureRatio;
      sampleMachAt = (nx: number) => {
        const aNorm = passageAreaRatio(nx, camber) / aMin;
        if (nx <= 0.52) {
          return solveMachFromAreaRatio(aNorm, "subsonic", gamma);
        }
        if (nx <= shockPos) {
          return solveMachFromAreaRatio(aNorm, "supersonic", gamma);
        }
        return solveMachFromAreaRatio(
          Math.max(1.0001, aNorm * p0Ratio),
          "subsonic",
          gamma
        );
      };
    }
  } else {
    // Supersonic inflow
    if (throatRatio >= 1.0 - 1e-6) {
      // Started supersonic converging-diverging passage: supersonic flow DECELERATES in converging throat!
      sampleMachAt = (nx: number) =>
        solveMachFromAreaRatio(
          passageAreaRatio(nx, camber) * aStarIn,
          "supersonic",
          gamma
        );
    } else {
      // Unstarted supersonic inlet (A_throat < A*_in): normal shock stands upstream where A*aStarIn > 1
      choked = true;
      hasShock = true;
      // Locate where A(nx)/A_in * aStarIn crosses 1.0 upstream of throat
      let lo = 0.0;
      let hi = 0.52;
      for (let it = 0; it < 24; it++) {
        const mid = 0.5 * (lo + hi);
        if (passageAreaRatio(mid, camber) * aStarIn > 1.0) lo = mid;
        else hi = mid;
      }
      const nxSonic = lo;
      const shockPos = Math.max(0.06, Math.min(0.44, 0.55 * nxSonic));
      shockNx = shockPos;
      const ratioAtShock = Math.max(
        1.002,
        passageAreaRatio(shockPos, camber) * aStarIn
      );
      const m1 = solveMachFromAreaRatio(ratioAtShock, "supersonic", gamma);
      shockRh = computeRankineHugoniot(m1, gamma);
      const aNormShock = passageAreaRatio(shockPos, camber) / aMin;
      const aStarPostRatio = areaMachRatio(shockRh.mach2, gamma); // A_shock / A*_2
      sampleMachAt = (nx: number) => {
        if (nx <= shockPos) {
          return solveMachFromAreaRatio(
            Math.max(1.001, passageAreaRatio(nx, camber) * aStarIn),
            "supersonic",
            gamma
          );
        }
        const aNorm = passageAreaRatio(nx, camber) / aMin;
        if (nx <= 0.52) {
          // Subsonic acceleration toward choked throat M = 1
          const target = Math.max(1.0, (aNorm / aNormShock) * aStarPostRatio);
          return solveMachFromAreaRatio(target, "subsonic", gamma);
        }
        return solveMachFromAreaRatio(Math.max(1.0, aNorm), "supersonic", gamma);
      };
    }
  }

  const xGrid: number[] = [];
  const areaProfile: number[] = [];
  const machProfile: number[] = [];
  const pressureRatioProfile: number[] = [];
  const pExp = -gamma / (gamma - 1);

  for (let i = 0; i < nSamples; i++) {
    const nx = i / Math.max(1, nSamples - 1);
    const m = sampleMachAt(nx);
    const p0Factor =
      hasShock && shockNx !== null && nx > shockNx
        ? shockRh.stagnationPressureRatio
        : 1.0;
    const pStat =
      p0Factor * Math.pow(1 + 0.5 * (gamma - 1) * m * m, pExp);
    xGrid.push(nx);
    areaProfile.push(passageAreaRatio(nx, camber));
    machProfile.push(m);
    pressureRatioProfile.push(pStat);
  }

  return {
    xGrid,
    areaProfile,
    machProfile,
    pressureRatioProfile,
    throatMach: sampleMachAt(0.52),
    choked,
    hasShock,
    shockNx,
    shockMach1: shockRh.mach1,
    shockMach2: shockRh.mach2,
    shockPressureJump: shockRh.pressureRatio,
    shockStagnationRatio: shockRh.stagnationPressureRatio,
    sampleMachAt
  };
}

export interface YPlusMetrics {
  cf: number;
  tauW: number;
  uTau: number;
  yMeters: number;
  yPlus: number;
  uPlus: number;
  regime: "viscous" | "buffer" | "log-law" | "under-resolved";
  strouhal: number;
  sheddingHz: number;
}

export function lawOfTheWallUPlus(yPlus: number): number {
  const yp = Math.max(1e-6, yPlus);
  if (yp <= 5) {
    return yp;
  }
  const logVal = (y: number) => Math.log(y) / KAPPA_VON_KARMAN + LOG_LAW_B;
  if (yp >= 30) {
    return logVal(yp);
  }
  // Smooth C1 cubic Hermite blend in log(y+) over [5, 30]
  const ln5 = Math.log(5);
  const ln30 = Math.log(30);
  const span = ln30 - ln5;
  const s = (Math.log(yp) - ln5) / span;
  const v0 = 5;
  const m0 = 5 * 1 * span; // d(u+)/d(ln y+) at y+=5 is 5
  const v1 = logVal(30);
  const m1 = (1 / KAPPA_VON_KARMAN) * span; // d(u+)/d(ln y+) at y+=30 is 1/kappa
  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = s3 - 2 * s2 + s;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = s3 - s2;
  return h00 * v0 + h10 * m0 + h01 * v1 + h11 * m1;
}

export function computeStrouhal(reynolds: number): number {
  const Re = Math.max(40, reynolds);
  const raw = 0.198 * (1 - 19.7 / Re);
  return Math.max(0.05, Math.min(0.2, raw));
}

export function computeYPlusMetrics(params: {
  yMicrons: number;
  reynolds: number;
  uInf: number;
  rho?: number;
  nu?: number;
  chordM?: number;
}): YPlusMetrics {
  const rho = params.rho ?? 1.225;
  const nu = params.nu ?? 1.5e-5;
  const chordM = params.chordM ?? 0.25;
  const Re = Math.max(1e3, params.reynolds);
  const cf = 0.0592 * Math.pow(Re, -0.2);
  const tauW = 0.5 * rho * params.uInf * params.uInf * cf;
  const uTau = Math.sqrt(Math.max(0, tauW / rho));
  const yMeters = Math.max(0, params.yMicrons) * 1e-6;
  const yPlus = (yMeters * uTau) / nu;
  const uPlus = lawOfTheWallUPlus(yPlus);

  let regime: YPlusMetrics["regime"];
  if (yPlus <= 5) {
    regime = "viscous";
  } else if (yPlus < 30) {
    regime = "buffer";
  } else if (yPlus <= 300) {
    regime = "log-law";
  } else {
    regime = "under-resolved";
  }

  const strouhal = computeStrouhal(Re);
  const sheddingHz = (strouhal * params.uInf) / Math.max(0.02, chordM * 0.18);

  return {
    cf,
    tauW,
    uTau,
    yMeters,
    yPlus,
    uPlus,
    regime,
    strouhal,
    sheddingHz
  };
}

export interface NutVsRoeProfile {
  bins: number[];
  logBins: number[]; // log10(nu_t [m^2/s]) bin centers in [-6, -2]
  roeHist: number[];
  nutHist: number[];
  roeShare: number[];
  nutShare: number[];
  nutMaxRatio: number;
}

/**
 * Generates normalized distribution histograms comparing bounded conservative energy (rho*E)
 * against real log-binned (10^-6 to 10^-2 m^2/s) Spalart-Allmaras boundary-layer/wake samples.
 */
export function computeNutVsRoeProfile(reynolds: number): NutVsRoeProfile {
  const nBins = 12;
  const logMin = -6.0;
  const logMax = -2.0;
  const logSpan = logMax - logMin;
  const bins = Array.from({ length: nBins }, (_, i) => (i + 0.5) / nBins);
  const logBins = Array.from(
    { length: nBins },
    (_, i) => logMin + ((i + 0.5) / nBins) * logSpan
  );
  const roeHist = new Array<number>(nBins).fill(0);
  const nutHist = new Array<number>(nBins).fill(0);

  const nu = 1.5e-5; // kinematic viscosity of air (m^2/s)
  const cv1 = 7.1;
  const cv1Cubed = cv1 * cv1 * cv1;
  const Re = Math.max(1e4, reynolds);
  const reScale = Math.pow(Re / 1e5, 0.38);

  const nSamples = 400;
  let maxRatio = 0;

  for (let s = 0; s < nSamples; s++) {
    const f = (s + 0.5) / nSamples;
    // Boundary layer wall-normal stations (log-spaced y+ from 1.5 to 3000) + outer wake
    const yPlus = Math.pow(10, 0.2 + f * 3.25);
    const wakeFactor = f > 0.72 ? 1.0 + 0.65 * Math.sin(((f - 0.72) / 0.28) * Math.PI) : 1.0;
    const chi = KAPPA_VON_KARMAN * yPlus * reScale * 0.28 * wakeFactor;
    const chi3 = chi * chi * chi;
    const fv1 = chi3 / (chi3 + cv1Cubed);
    const nutRatio = chi * fv1;
    maxRatio = Math.max(maxRatio, nutRatio);

    const nutPhys = Math.max(1e-6, Math.min(1e-2, nu * nutRatio));
    const logVal = Math.log10(nutPhys);
    const nBin = Math.max(
      0,
      Math.min(nBins - 1, Math.floor(((logVal - logMin) / logSpan) * nBins))
    );
    nutHist[nBin] += 1;

    // Conservative total energy rho*E normalized across [0, 1] from law-of-the-wall speed u+/U_e
    const uFrac = Math.min(1, lawOfTheWallUPlus(yPlus) / 24.0);
    const roeNorm = 0.42 + 0.36 * uFrac * uFrac;
    const rBin = Math.max(0, Math.min(nBins - 1, Math.floor(roeNorm * nBins)));
    roeHist[rBin] += 1;
  }

  const maxRoe = Math.max(...roeHist, 1e-6);
  const maxNut = Math.max(...nutHist, 1e-6);
  return {
    bins,
    logBins,
    roeHist: roeHist.map((v) => v / maxRoe),
    nutHist: nutHist.map((v) => v / maxNut),
    roeShare: roeHist.map((v) => v / nSamples),
    nutShare: nutHist.map((v) => v / nSamples),
    nutMaxRatio: maxRatio
  };
}

// ============================================================================
// LAB 1.2: Stretched Airfoil Mesh, BQWarp, MGN, Transolver, GLOBE Barnes-Hut
// ============================================================================

export interface MeshNode {
  id: number;
  x: number; // normalized [-1, 1]
  y: number; // normalized [-1, 1]
  wallDist: number;
  zone: "stagnation" | "suction" | "pressure" | "wake" | "farfield";
}

export interface CadFace {
  id: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  mx: number;
  my: number;
  nx: number;
  ny: number;
  length: number;
  strength: number;
}

export interface StretchedAirfoilMesh {
  nodes: MeshNode[];
  edges: [number, number][];
  adj: number[][];
  airfoilOutline: [number, number][];
  faces: CadFace[];
}

function naca0012Y(xc: number, camber = 0.045): number {
  const t = 0.14;
  const x = Math.max(0, Math.min(1, xc));
  const yt =
    5 *
    t *
    (0.2969 * Math.sqrt(x) -
      0.126 * x -
      0.3516 * x * x +
      0.2843 * x * x * x -
      0.1015 * x * x * x * x);
  const yc = camber * 4 * x * (1 - x);
  return yt + yc * 0.3;
}

function airfoilSurfacePoint(theta: number): { x: number; y: number } {
  // theta in [0, 2*PI): 0 = trailing edge, PI = leading edge
  const xc = 0.5 * (1 + Math.cos(theta));
  const t = 0.14;
  const yt =
    5 *
    t *
    (0.2969 * Math.sqrt(xc) -
      0.126 * xc -
      0.3516 * xc * xc +
      0.2843 * xc * xc * xc -
      0.1036 * xc * xc * xc * xc);
  const camber = 0.04 * 4 * xc * (1 - xc);
  const sign = theta <= Math.PI ? 1 : -1;
  // Place airfoil chord from x = -0.55 to x = +0.25 (chord = 0.80)
  const x = -0.55 + xc * 0.8;
  const y = camber + sign * yt;
  return { x, y };
}

export function buildStretchedAirfoilMesh(): StretchedAirfoilMesh {
  const nodes: MeshNode[] = [];
  const edges: [number, number][] = [];
  const nTheta = 24;
  // Exponentially stretched radial layers (~20x denser near wall than far-field)
  const radialDists = [0.012, 0.028, 0.058, 0.12, 0.24, 0.48];
  const airfoilOutline: [number, number][] = [];
  const faces: CadFace[] = [];

  for (let i = 0; i < nTheta; i++) {
    const th0 = (i / nTheta) * Math.PI * 2;
    const th1 = ((i + 1) / nTheta) * Math.PI * 2;
    const p0 = airfoilSurfacePoint(th0);
    const p1 = airfoilSurfacePoint(th1);
    airfoilOutline.push([p0.x, p0.y]);
    const mx = 0.5 * (p0.x + p1.x);
    const my = 0.5 * (p0.y + p1.y);
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy);
    // Outward unit normal for CCW boundary loop
    const nx = len > 1e-12 ? dy / len : 0;
    const ny = len > 1e-12 ? -dx / len : 1;
    const strength = 0.6 + 0.8 * Math.exp(-Math.pow((mx + 0.45) / 0.25, 2));
    faces.push({
      id: i,
      x1: p0.x,
      y1: p0.y,
      x2: p1.x,
      y2: p1.y,
      mx,
      my,
      nx,
      ny,
      length: len,
      strength
    });
  }

  // O-grid around airfoil: 6 layers * 20 theta = 120 nodes, plus 22 wake nodes = 142 nodes
  const ringThetaCount = 20;
  for (let rIdx = 0; rIdx < radialDists.length; rIdx++) {
    const d = radialDists[rIdx];
    for (let tIdx = 0; tIdx < ringThetaCount; tIdx++) {
      const th = (tIdx / ringThetaCount) * Math.PI * 2;
      const surf = airfoilSurfacePoint(th);
      // Outward normal approximation from center (-0.15, 0)
      const cx = -0.15;
      const cy = 0.01;
      const dx = surf.x - cx;
      const dy = surf.y - cy;
      const norm = Math.hypot(dx, dy) || 1;
      // Elliptic outer expansion
      const nx = (dx / norm) * (1 + rIdx * 0.14);
      const ny = (dy / norm) * (1 + rIdx * 0.26);
      const x = Math.max(-0.96, Math.min(0.96, surf.x + nx * d));
      const y = Math.max(-0.92, Math.min(0.92, surf.y + ny * d));

      let zone: MeshNode["zone"] = "farfield";
      if (d < 0.07) {
        if (x < -0.4) zone = "stagnation";
        else if (y >= 0) zone = "suction";
        else zone = "pressure";
      } else if (x > 0.22 && Math.abs(y) < 0.22) {
        zone = "wake";
      }

      const id = nodes.length;
      nodes.push({ id, x, y, wallDist: d, zone });

      // Connect circumferentially
      if (tIdx > 0) {
        edges.push([id - 1, id]);
      }
      if (tIdx === ringThetaCount - 1) {
        edges.push([id, id - (ringThetaCount - 1)]);
      }
      // Connect radially to previous ring
      if (rIdx > 0) {
        edges.push([id - ringThetaCount, id]);
      }
    }
  }

  // Add wake centerline & shear-layer nodes (x from 0.28 to 0.94)
  const wakeCols = 7;
  const wakeRows = [-0.14, 0, 0.14];
  const wakeStartIdx = nodes.length;
  for (let c = 0; c < wakeCols; c++) {
    const x = 0.29 + (c / (wakeCols - 1)) * 0.64;
    for (let r = 0; r < wakeRows.length; r++) {
      const y = wakeRows[r] * (1 + c * 0.14) + 0.015 * Math.sin(c * 1.1);
      const id = nodes.length;
      nodes.push({
        id,
        x,
        y,
        wallDist: Math.hypot(x - 0.25, y),
        zone: "wake"
      });
      if (r > 0) edges.push([id - 1, id]);
      if (c > 0) edges.push([id - wakeRows.length, id]);
    }
  }
  // Connect wake start to trailing edge ring nodes (tIdx 0 and 19)
  edges.push([0, wakeStartIdx + 1]);
  edges.push([1, wakeStartIdx + 2]);
  edges.push([ringThetaCount - 1, wakeStartIdx]);

  const adj: number[][] = Array.from({ length: nodes.length }, () => []);
  for (const [u, v] of edges) {
    adj[u].push(v);
    adj[v].push(u);
  }

  // Unused helper reference guard
  void naca0012Y;

  return { nodes, edges, adj, airfoilOutline, faces };
}

export interface BQWarpStencilResult {
  cellWidth: number;
  queryCell: [number, number];
  visitedCells: [number, number][];
  gatheredIndices: number[];
  candidateIndices: number[];
  biasVec: [number, number];
  biasMagnitude: number;
  meanNeighborDist: number;
  saturatedEarly: boolean;
}

/**
 * Exact 5x5 hash-grid stencil simulation demonstrating BQWarp's lexicographic
 * negative-octant saturation bug when cellWidth = 0.5 * radius vs a symmetric radial fix.
 */
export function runBQWarpStencil(
  nodes: MeshNode[],
  query: [number, number],
  radius: number,
  K: number,
  fixSymmetric: boolean
): BQWarpStencilResult {
  const cellWidth = Math.max(0.02, 0.5 * radius);
  const qx = query[0];
  const qy = query[1];
  const qCellX = Math.floor(qx / cellWidth);
  const qCellY = Math.floor(qy / cellWidth);

  // Bucket all nodes into hash map
  const buckets = new Map<string, number[]>();
  for (const n of nodes) {
    const cx = Math.floor(n.x / cellWidth);
    const cy = Math.floor(n.y / cellWidth);
    const key = `${cx},${cy}`;
    const arr = buckets.get(key);
    if (arr) arr.push(n.id);
    else buckets.set(key, [n.id]);
  }

  const visitedCells: [number, number][] = [];
  const candidateIndices: number[] = [];
  const gatheredIndices: number[] = [];
  let saturatedEarly = false;

  if (!fixSymmetric) {
    // Lexicographic scan (-2,-2) -> (+2,+2) breaking immediately at K neighbors
    outer: for (let dx = -2; dx <= 2; dx++) {
      for (let dy = -2; dy <= 2; dy++) {
        const cx = qCellX + dx;
        const cy = qCellY + dy;
        visitedCells.push([cx, cy]);
        const list = buckets.get(`${cx},${cy}`) ?? [];
        for (const id of list) {
          const d = Math.hypot(nodes[id].x - qx, nodes[id].y - qy);
          if (d <= radius) {
            candidateIndices.push(id);
            if (gatheredIndices.length < K) {
              gatheredIndices.push(id);
              if (gatheredIndices.length === K) {
                saturatedEarly = !(dx === 2 && dy === 2);
                break outer;
              }
            }
          }
        }
      }
    }
  } else {
    // Symmetric fix: inspect full 5x5 neighborhood and keep K closest uniformly
    const withDist: { id: number; d: number }[] = [];
    for (let dx = -2; dx <= 2; dx++) {
      for (let dy = -2; dy <= 2; dy++) {
        const cx = qCellX + dx;
        const cy = qCellY + dy;
        visitedCells.push([cx, cy]);
        const list = buckets.get(`${cx},${cy}`) ?? [];
        for (const id of list) {
          const d = Math.hypot(nodes[id].x - qx, nodes[id].y - qy);
          if (d <= radius) {
            candidateIndices.push(id);
            withDist.push({ id, d });
          }
        }
      }
    }
    withDist.sort((a, b) => a.d - b.d);
    for (let i = 0; i < Math.min(K, withDist.length); i++) {
      gatheredIndices.push(withDist[i].id);
    }
  }

  let sx = 0;
  let sy = 0;
  let distSum = 0;
  for (const id of gatheredIndices) {
    const dx = nodes[id].x - qx;
    const dy = nodes[id].y - qy;
    sx += dx;
    sy += dy;
    distSum += Math.hypot(dx, dy);
  }
  const cnt = gatheredIndices.length;
  const biasVec: [number, number] = cnt > 0 ? [sx / cnt, sy / cnt] : [0, 0];
  const biasMagnitude = Math.hypot(biasVec[0], biasVec[1]);
  const meanNeighborDist = cnt > 0 ? distSum / cnt : 0;

  return {
    cellWidth,
    queryCell: [qCellX, qCellY],
    visitedCells,
    gatheredIndices,
    candidateIndices,
    biasVec,
    biasMagnitude,
    meanNeighborDist,
    saturatedEarly
  };
}

export function computeKHop(
  adj: number[][],
  seedIdx: number,
  maxHops: number
): { hopDist: number[]; reachedCount: number } {
  const n = adj.length;
  const hopDist = new Array<number>(n).fill(-1);
  if (seedIdx < 0 || seedIdx >= n) return { hopDist, reachedCount: 0 };
  const queue: number[] = [seedIdx];
  hopDist[seedIdx] = 0;
  let head = 0;
  let reachedCount = 1;
  while (head < queue.length) {
    const u = queue[head++];
    const d = hopDist[u];
    if (d >= maxHops) continue;
    for (const v of adj[u]) {
      if (hopDist[v] === -1) {
        hopDist[v] = d + 1;
        reachedCount++;
        queue.push(v);
      }
    }
  }
  return { hopDist, reachedCount };
}

export function findNearestNode(nodes: MeshNode[], qx: number, qy: number): number {
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < nodes.length; i++) {
    const d = Math.hypot(nodes[i].x - qx, nodes[i].y - qy);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

export interface TransolverResult {
  M: number;
  dominantSlice: number[];
  weights: number[][];
  sliceCenters: [number, number][];
  sliceCounts: number[];
  complexityRatio: number; // N*M / N^2
}

export function computeTransolverSlices(
  nodes: MeshNode[],
  M: number
): TransolverResult {
  const slices = Math.max(2, Math.min(8, Math.round(M)));
  // Canonical physical feature prototypes in (x, y, wallDist)
  const protos: [number, number, number][] = [
    [-0.55, 0.02, 0.03], // Stagnation nose
    [-0.22, 0.14, 0.04], // Suction acceleration peak
    [-0.22, -0.11, 0.04], // Pressure surface
    [0.12, 0.05, 0.06], // Trailing recovery
    [0.58, 0.02, 0.35], // Near/far wake
    [-0.05, 0.45, 0.42], // Upper far-field
    [-0.05, -0.45, 0.42], // Lower far-field
    [0.35, -0.25, 0.35] // Lower wake/outer
  ];

  const weights: number[][] = [];
  const dominantSlice: number[] = [];
  const sliceCounts = new Array<number>(slices).fill(0);
  const sumX = new Array<number>(slices).fill(0);
  const sumY = new Array<number>(slices).fill(0);
  const sumW = new Array<number>(slices).fill(0);

  const temp = 0.085;
  for (const n of nodes) {
    const logits: number[] = [];
    let maxLogit = -Infinity;
    for (let s = 0; s < slices; s++) {
      const [px, py, pd] = protos[s];
      const dist2 =
        Math.pow(n.x - px, 2) +
        Math.pow(n.y - py, 2) +
        1.8 * Math.pow(n.wallDist - pd, 2);
      const l = -dist2 / temp;
      logits.push(l);
      if (l > maxLogit) maxLogit = l;
    }
    const exps = logits.map((l) => Math.exp(l - maxLogit));
    const denom = exps.reduce((a, b) => a + b, 0) || 1;
    const w = exps.map((e) => e / denom);
    weights.push(w);

    let bestS = 0;
    for (let s = 1; s < slices; s++) {
      if (w[s] > w[bestS]) bestS = s;
    }
    dominantSlice.push(bestS);
    sliceCounts[bestS]++;
    for (let s = 0; s < slices; s++) {
      sumX[s] += w[s] * n.x;
      sumY[s] += w[s] * n.y;
      sumW[s] += w[s];
    }
  }

  const sliceCenters: [number, number][] = Array.from({ length: slices }, (_, s) => [
    sumW[s] > 1e-4 ? sumX[s] / sumW[s] : protos[s][0],
    sumW[s] > 1e-4 ? sumY[s] / sumW[s] : protos[s][1]
  ]);

  return {
    M: slices,
    dominantSlice,
    weights,
    sliceCenters,
    sliceCounts,
    complexityRatio: slices / Math.max(1, nodes.length)
  };
}

export interface MultipoleCluster {
  id: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  cx: number;
  cy: number;
  size: number;
  dist: number;
  ratio: number; // size / dist
  isFarField: boolean;
  faceIndices: number[];
  totalStrength: number;
  dipoleX: number;
  dipoleY: number;
}

export interface GlobeBarnesHutResult {
  activeFaces: CadFace[];
  droppedFaceIds: number[];
  clusters: MultipoleCluster[];
  exactFaceInteractions: number[];
  multipoleInteractions: number[];
  totalKernelEvalCount: number;
  potentialValue: number;
  monopoleValue: number;
  dipoleValue: number;
  cleanPotentialValue: number;
  relativeCadError: number;
}

const GLOBE_SOFTENING_EPS = 0.02;
const GLOBE_DIPOLE_WEIGHT = 0.35;

/** 2D Laplace monopole Green's kernel G_mono(r) = -ln(sqrt(r^2 + eps^2)) / (2 pi). */
export function eval2dGreenMonopole(
  rx: number,
  ry: number,
  eps = GLOBE_SOFTENING_EPS
): number {
  const r = Math.sqrt(rx * rx + ry * ry + eps * eps);
  return -Math.log(r) / (2 * Math.PI);
}

/** 2D Laplace dipole Green's kernel G_dipole(r, n) = (r . n) / (2 pi (r^2 + eps^2)). */
export function eval2dGreenDipole(
  rx: number,
  ry: number,
  nx: number,
  ny: number,
  eps = GLOBE_SOFTENING_EPS
): number {
  const r2 = rx * rx + ry * ry + eps * eps;
  return (rx * nx + ry * ny) / (2 * Math.PI * r2);
}

function evalKernel(
  faces: CadFace[],
  qx: number,
  qy: number
): { total: number; mono: number; dipole: number } {
  let mono = 0;
  let dipole = 0;
  for (const f of faces) {
    const rx = qx - f.mx;
    const ry = qy - f.my;
    const w = f.strength * f.length;
    mono += w * eval2dGreenMonopole(rx, ry);
    dipole += w * eval2dGreenDipole(rx, ry, f.nx, f.ny);
  }
  return { total: mono + GLOBE_DIPOLE_WEIGHT * dipole, mono, dipole };
}

export function computeGlobeBarnesHut(
  faces: CadFace[],
  query: [number, number],
  thetaBH: number,
  dropFrac = 0
): GlobeBarnesHutResult {
  const qx = query[0];
  const qy = query[1];

  // Deterministic face drop for "dirty CAD" simulation
  const droppedFaceIds: number[] = [];
  const activeFaces: CadFace[] = [];
  const dropEvery = dropFrac > 0 ? Math.max(2, Math.round(1 / dropFrac)) : 0;
  for (let i = 0; i < faces.length; i++) {
    if (dropEvery > 0 && i % dropEvery === 1) {
      droppedFaceIds.push(faces[i].id);
    } else {
      activeFaces.push(faces[i]);
    }
  }

  // Partition into 6 spatial LBVH clusters around airfoil perimeter
  const nClusters = 6;
  const clusterSize = Math.max(1, Math.ceil(faces.length / nClusters));
  const clusters: MultipoleCluster[] = [];
  const exactFaceInteractions: number[] = [];
  const multipoleInteractions: number[] = [];

  for (let c = 0; c < nClusters; c++) {
    const slice = activeFaces.filter(
      (f) => Math.floor(f.id / clusterSize) === c
    );
    if (slice.length === 0) continue;

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let sx = 0;
    let sy = 0;
    let totalStrength = 0;
    let dipoleX = 0;
    let dipoleY = 0;
    for (const f of slice) {
      minX = Math.min(minX, f.x1, f.x2);
      minY = Math.min(minY, f.y1, f.y2);
      maxX = Math.max(maxX, f.x1, f.x2);
      maxY = Math.max(maxY, f.y1, f.y2);
      const w = f.strength * f.length;
      sx += f.mx * w;
      sy += f.my * w;
      totalStrength += w;
      dipoleX += w * f.nx;
      dipoleY += w * f.ny;
    }
    const cx = totalStrength > 0 ? sx / totalStrength : 0.5 * (minX + maxX);
    const cy = totalStrength > 0 ? sy / totalStrength : 0.5 * (minY + maxY);
    const size = Math.max(0.05, Math.hypot(maxX - minX, maxY - minY));
    const dist = Math.max(0.04, Math.hypot(qx - cx, qy - cy));
    const ratio = size / dist;
    const isFarField = ratio < thetaBH;

    const clusterIdx = clusters.length;
    clusters.push({
      id: clusterIdx,
      minX,
      minY,
      maxX,
      maxY,
      cx,
      cy,
      size,
      dist,
      ratio,
      isFarField,
      faceIndices: slice.map((f) => f.id),
      totalStrength,
      dipoleX,
      dipoleY
    });

    if (isFarField) {
      multipoleInteractions.push(clusterIdx);
    } else {
      for (const f of slice) {
        exactFaceInteractions.push(f.id);
      }
    }
  }

  let monopoleValue = 0;
  let dipoleValue = 0;
  for (const c of clusters) {
    if (c.isFarField) {
      const rx = qx - c.cx;
      const ry = qy - c.cy;
      monopoleValue += c.totalStrength * eval2dGreenMonopole(rx, ry);
      dipoleValue += eval2dGreenDipole(rx, ry, c.dipoleX, c.dipoleY);
    } else {
      for (const fid of c.faceIndices) {
        const f = faces[fid];
        const rx = qx - f.mx;
        const ry = qy - f.my;
        const w = f.strength * f.length;
        monopoleValue += w * eval2dGreenMonopole(rx, ry);
        dipoleValue += w * eval2dGreenDipole(rx, ry, f.nx, f.ny);
      }
    }
  }
  const potentialValue = monopoleValue + GLOBE_DIPOLE_WEIGHT * dipoleValue;

  const clean = evalKernel(faces, qx, qy);
  const cleanPotentialValue = clean.total;
  const relativeCadError =
    Math.abs(cleanPotentialValue) > 1e-6
      ? Math.abs(potentialValue - cleanPotentialValue) /
        Math.abs(cleanPotentialValue)
      : 0;

  return {
    activeFaces,
    droppedFaceIds,
    clusters,
    exactFaceInteractions,
    multipoleInteractions,
    totalKernelEvalCount:
      exactFaceInteractions.length + multipoleInteractions.length,
    potentialValue,
    monopoleValue,
    dipoleValue,
    cleanPotentialValue,
    relativeCadError
  };
}

// ============================================================================
// LAB 1.3: Generative Turbulence, Kolmogorov K41 Spectrum & PBFM Flow
// ============================================================================

export type TurbulenceModel = "dns" | "mse" | "fm_raw" | "pbfm";

export interface SpectralMode {
  kx: number;
  ky: number;
  k: number;
  shell: number;
  phase: number;
  omegaSpeed: number;
  basePsiAmp: number;
}

export interface TurbulenceFieldResult {
  gridN: number;
  vorticity: Float32Array;
  ux: Float32Array;
  uy: Float32Array;
  div: Float32Array;
  divL2: number;
  divMax: number;
  kBins: number[];
  energySpectrum: number[];
  kolmogorovRef: number[];
  spectralSlope: number; // linear regression slope in log10(E) vs log10(k) over inertial subrange
  totalFieldEnergy: number; // (1/N^2) sum (ux^2 + uy^2)
  totalSpectralEnergy: number; // sum_{all k} (|u_hat|^2 + |v_hat|^2), equals totalFieldEnergy by Parseval
}

interface DftTable {
  cos: Float64Array;
  sin: Float64Array;
  kMin: number;
}

const DFT_CACHE = new Map<number, DftTable>();

function getDftTable(N: number): DftTable {
  const existing = DFT_CACHE.get(N);
  if (existing) return existing;
  const kMin = -Math.floor(N / 2);
  const cos = new Float64Array(N * N);
  const sin = new Float64Array(N * N);
  const twoPiOverN = (2 * Math.PI) / N;
  for (let ki = 0; ki < N; ki++) {
    const k = kMin + ki;
    for (let x = 0; x < N; x++) {
      const ang = -k * twoPiOverN * x;
      cos[ki * N + x] = Math.cos(ang);
      sin[ki * N + x] = Math.sin(ang);
    }
  }
  const table = { cos, sin, kMin };
  DFT_CACHE.set(N, table);
  return table;
}

/**
 * Exact separable 2D Discrete Fourier Transform of (ux, uy) and radial shell sum E(k).
 * Satisfies Parseval's theorem identically: (1/N^2) sum |u_ij|^2 === sum_{all k} |u_hat(k)|^2.
 */
export function compute2DSpectrum(
  ux: ArrayLike<number>,
  uy: ArrayLike<number>,
  gridN: number,
  maxBin = 14
): {
  energySpectrum: number[];
  totalFieldEnergy: number;
  totalSpectralEnergy: number;
} {
  const N = gridN;
  const N2 = N * N;
  const { cos, sin, kMin } = getDftTable(N);
  const invN = 1 / N;

  let fieldEnergySum = 0;
  for (let i = 0; i < N2; i++) {
    fieldEnergySum += ux[i] * ux[i] + uy[i] * uy[i];
  }
  const totalFieldEnergy = fieldEnergySum / N2;

  // Pass 1: 1D DFT along x for each row y
  const rowURe = new Float64Array(N2);
  const rowUIm = new Float64Array(N2);
  const rowVRe = new Float64Array(N2);
  const rowVIm = new Float64Array(N2);

  for (let y = 0; y < N; y++) {
    const yOff = y * N;
    for (let kxi = 0; kxi < N; kxi++) {
      const kOff = kxi * N;
      let ur = 0;
      let ui = 0;
      let vr = 0;
      let vi = 0;
      for (let x = 0; x < N; x++) {
        const c = cos[kOff + x];
        const s = sin[kOff + x];
        const uVal = ux[yOff + x];
        const vVal = uy[yOff + x];
        ur += uVal * c;
        ui += uVal * s;
        vr += vVal * c;
        vi += vVal * s;
      }
      rowURe[yOff + kxi] = ur * invN;
      rowUIm[yOff + kxi] = ui * invN;
      rowVRe[yOff + kxi] = vr * invN;
      rowVIm[yOff + kxi] = vi * invN;
    }
  }

  // Pass 2: 1D DFT along y for each kx column
  const energySpectrum = new Array<number>(maxBin).fill(0);
  let totalSpectralEnergy = 0;

  for (let kyi = 0; kyi < N; kyi++) {
    const ky = kMin + kyi;
    const kyOff = kyi * N;
    for (let kxi = 0; kxi < N; kxi++) {
      const kx = kMin + kxi;
      let ur = 0;
      let ui = 0;
      let vr = 0;
      let vi = 0;
      for (let y = 0; y < N; y++) {
        const c = cos[kyOff + y];
        const s = sin[kyOff + y];
        const rIdx = y * N + kxi;
        const ruR = rowURe[rIdx];
        const ruI = rowUIm[rIdx];
        const rvR = rowVRe[rIdx];
        const rvI = rowVIm[rIdx];
        ur += ruR * c - ruI * s;
        ui += ruR * s + ruI * c;
        vr += rvR * c - rvI * s;
        vi += rvR * s + rvI * c;
      }
      const modeE = (ur * ur + ui * ui + vr * vr + vi * vi) * (invN * invN);
      totalSpectralEnergy += modeE;
      const shell = Math.round(Math.hypot(kx, ky));
      if (shell >= 1 && shell <= maxBin) {
        energySpectrum[shell - 1] += modeE;
      }
    }
  }

  return { energySpectrum, totalFieldEnergy, totalSpectralEnergy };
}

const TURB_MODES: SpectralMode[] = (() => {
  const modes: SpectralMode[] = [];
  // Deterministic PRNG
  let seed = 133742;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  // Sample integer wavevectors up to k = 15 across shells
  const shellCounts = new Array<number>(17).fill(0);
  const rawModes: Omit<SpectralMode, "basePsiAmp">[] = [];

  for (let kx = -14; kx <= 14; kx++) {
    for (let ky = 0; ky <= 14; ky++) {
      if (kx === 0 && ky === 0) continue;
      if (ky === 0 && kx < 0) continue; // avoid conjugate duplicate
      const k = Math.hypot(kx, ky);
      const shell = Math.round(k);
      if (shell < 1 || shell > 14) continue;
      // Keep ~3-5 representative modes per shell for 60fps smoothness
      if (shellCounts[shell] >= 4 && nextRand() > 0.25) continue;
      shellCounts[shell]++;
      rawModes.push({
        kx,
        ky,
        k,
        shell,
        phase: nextRand() * Math.PI * 2,
        omegaSpeed: (0.4 + 0.6 * nextRand()) * Math.pow(k, 0.45)
      });
    }
  }

  // Calibrate modal amplitude so binned shell energy E(k) = sum 0.5*(k*A)^2 = C_k * k^(-5/3)
  const C_K = 1.5;
  for (const m of rawModes) {
    const count = Math.max(1, shellCounts[m.shell]);
    const targetShellEnergy = C_K * Math.pow(m.shell, -5 / 3);
    const modeEnergy = targetShellEnergy / count;
    // modeEnergy = 0.5 * k^2 * A^2 => A = sqrt(2 * modeEnergy) / k
    const basePsiAmp = Math.sqrt(2 * modeEnergy) / m.k;
    modes.push({ ...m, basePsiAmp });
  }
  return modes;
})();

export function computeSpectralSlope(
  kBins: number[],
  spectrum: number[],
  kMin = 2,
  kMax = 12
): number {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < kBins.length; i++) {
    const k = kBins[i];
    const e = spectrum[i];
    if (k >= kMin && k <= kMax && e > 1e-12) {
      xs.push(Math.log10(k));
      ys.push(Math.log10(e));
    }
  }
  if (xs.length < 2) return -5 / 3;
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den > 1e-12 ? num / den : -5 / 3;
}

interface SpectralVecCoeffs {
  uC: number;
  uS: number;
  vC: number;
  vS: number;
}

function projectSpectralLeray(
  z: SpectralVecCoeffs,
  kx: number,
  ky: number,
  strength: number
): SpectralVecCoeffs {
  const k2 = kx * kx + ky * ky;
  if (k2 < 1e-12 || strength <= 0) return { ...z };
  const s = Math.min(1, Math.max(0, strength));
  const dotC = (kx * z.uC + ky * z.vC) / k2;
  const dotS = (kx * z.uS + ky * z.vS) / k2;
  return {
    uC: z.uC - s * kx * dotC,
    vC: z.vC - s * ky * dotC,
    uS: z.uS - s * kx * dotS,
    vS: z.vS - s * ky * dotS
  };
}

export function synthesizeTurbulenceField(params: {
  model: TurbulenceModel;
  nfe: number; // 1..8
  lambdaPhys: number; // 0..2
  time: number;
  shearCenter?: [number, number]; // [0..1, 0..1]
  shearStrength?: number;
  gridN?: number;
}): TurbulenceFieldResult {
  const gridN = params.gridN ?? 36;
  const N2 = gridN * gridN;
  const vorticity = new Float32Array(N2);
  const ux = new Float32Array(N2);
  const uy = new Float32Array(N2);
  const div = new Float32Array(N2);

  const nfe = Math.max(1, Math.min(8, Math.round(params.nfe)));
  const lambdaPhys = Math.max(0, Math.min(2, params.lambdaPhys));
  const shearCenter = params.shearCenter ?? [0.5, 0.5];
  const shearStrength = params.shearStrength ?? 0.35;

  const kBins = Array.from({ length: 14 }, (_, i) => i + 1);
  const kolmogorovRef = kBins.map((k) => 1.5 * Math.pow(k, -5 / 3));

  // Real discrete spectral synthesis / multi-step Heun ODE integration per mode
  const activeModes = TURB_MODES.map((m, idx) => {
    const theta0 = m.phase + params.time * m.omegaSpeed;
    // Target divergence-free K41 Fourier coefficients (u1 = ky * A, v1 = -kx * A)
    const u1C = m.ky * m.basePsiAmp;
    const v1C = -m.kx * m.basePsiAmp;
    const z1: SpectralVecCoeffs = { uC: u1C, uS: 0, vC: v1C, vS: 0 };

    let z: SpectralVecCoeffs;

    if (params.model === "dns") {
      z = z1;
    } else if (params.model === "mse") {
      // Explicit ensemble conditional expectation E[u | phase uncertainty delta_phi ~ N(0, (k/k_cut)^2)]
      const kCut = 3.8;
      const sigmaPhi = m.k / kCut;
      const M = 16;
      let sumUC = 0;
      let sumUS = 0;
      let sumVC = 0;
      let sumVS = 0;
      for (let e = 0; e < M; e++) {
        // Stratified normal quantiles for exact quadrature over random eddy phase shifts
        const u = (e + 0.5) / M;
        const tq = u < 0.5 ? Math.sqrt(-2 * Math.log(2 * u)) : Math.sqrt(-2 * Math.log(2 * (1 - u)));
        const zNorm =
          (u < 0.5 ? -1 : 1) *
          (tq - (2.515517 + 0.802853 * tq + 0.010328 * tq * tq) /
            (1 + 1.432788 * tq + 0.189269 * tq * tq + 0.001308 * tq * tq * tq));
        const dPhi = sigmaPhi * zNorm;
        const c = Math.cos(dPhi);
        const s = Math.sin(dPhi);
        sumUC += u1C * c;
        sumUS += -u1C * s;
        sumVC += v1C * c;
        sumVS += -v1C * s;
      }
      z = { uC: sumUC / M, uS: sumUS / M, vC: sumVC / M, vS: sumVS / M };
    } else {
      // Multi-step Heun spectral flow ODE integration from deterministic Gaussian prior z0 -> z1
      const h1 = Math.sin((idx + 1) * 12.9898 + 78.233) * 43758.5453;
      const h2 = Math.sin((idx + 1) * 93.9898 + 17.133) * 29431.7123;
      const n1 = ((h1 % 1) + 1) % 1 - 0.5;
      const n2 = ((h2 % 1) + 1) % 1 - 0.5;

      // Compressive initial prior perturbation + high-k score estimation noise
      const compAmp = m.basePsiAmp * (0.45 + 0.1 * m.k);
      const highKNoise = m.k >= 8 ? m.basePsiAmp * 1.15 : m.basePsiAmp * 0.25;
      let cur: SpectralVecCoeffs = {
        uC: u1C * (0.35 + 0.4 * n1) + m.kx * compAmp * (n1 >= 0 ? 1 : -1) + highKNoise * n2,
        uS: highKNoise * n1,
        vC: v1C * (0.35 + 0.4 * n1) + m.ky * compAmp * (n1 >= 0 ? 1 : -1) - highKNoise * n2,
        vS: highKNoise * n2
      };

      const isPbfm = params.model === "pbfm";
      const pdeGuide = isPbfm ? lambdaPhys : 0;
      const dt = 1 / nfe;

      const odeRhs = (st: SpectralVecCoeffs, t: number): SpectralVecCoeffs => {
        const rate = Math.min(1.85, (1.1 + 0.45 * pdeGuide) / (1 - t + 0.42));
        // Residual compressive drift decays under PDE guidance & higher t
        const compDrift = (1 - t) * (1 - Math.min(1, pdeGuide * 0.75)) * compAmp * 0.55;
        return {
          uC: rate * (z1.uC - st.uC) + m.kx * compDrift * (n1 >= 0 ? 1 : -1),
          uS: rate * (z1.uS - st.uS),
          vC: rate * (z1.vC - st.vC) + m.ky * compDrift * (n1 >= 0 ? 1 : -1),
          vS: rate * (z1.vS - st.vS)
        };
      };

      for (let s = 0; s < nfe; s++) {
        const t = s * dt;
        const k1 = odeRhs(cur, t);
        const pred: SpectralVecCoeffs = {
          uC: cur.uC + dt * k1.uC,
          uS: cur.uS + dt * k1.uS,
          vC: cur.vC + dt * k1.vC,
          vS: cur.vS + dt * k1.vS
        };
        const k2 = odeRhs(pred, t + dt);
        cur = {
          uC: cur.uC + 0.5 * dt * (k1.uC + k2.uC),
          uS: cur.uS + 0.5 * dt * (k1.uS + k2.uS),
          vC: cur.vC + 0.5 * dt * (k1.vC + k2.vC),
          vS: cur.vS + 0.5 * dt * (k1.vS + k2.vS)
        };
        if (isPbfm && pdeGuide > 0) {
          // Discrete spectral Leray projection: u_hat <- u_hat - k (k . u_hat) / |k|^2
          cur = projectSpectralLeray(cur, m.kx, m.ky, Math.min(1, pdeGuide * 0.9));
        }
      }
      if (isPbfm && pdeGuide >= 0.5) {
        cur = projectSpectralLeray(cur, m.kx, m.ky, 1.0);
      }
      z = cur;
    }

    return {
      ...m,
      theta0,
      uC: z.uC,
      uS: z.uS,
      vC: z.vC,
      vS: z.vS
    };
  });

  // Synthesize spatial grid on [0, 2*PI)^2
  const twoPi = Math.PI * 2;
  const scx = shearCenter[0] * twoPi;
  const scy = shearCenter[1] * twoPi;

  for (let iy = 0; iy < gridN; iy++) {
    const y = (iy / gridN) * twoPi;
    for (let ix = 0; ix < gridN; ix++) {
      const x = (ix / gridN) * twoPi;
      const idx = iy * gridN + ix;

      let uVal = 0;
      let vVal = 0;
      let wVal = 0;
      let dVal = 0;

      for (let mIdx = 0; mIdx < activeModes.length; mIdx++) {
        const m = activeModes[mIdx];
        const ang = m.kx * x + m.ky * y + m.theta0;
        const c = Math.cos(ang);
        const s = Math.sin(ang);

        uVal += m.uC * c + m.uS * s;
        vVal += m.vC * c + m.vS * s;
        // Exact analytical curl (dv/dx - du/dy) and divergence (du/dx + dv/dy)
        wVal += (-m.kx * m.vC + m.ky * m.uC) * s + (m.kx * m.vS - m.ky * m.uS) * c;
        dVal += (-m.kx * m.uC - m.ky * m.vC) * s + (m.kx * m.uS + m.ky * m.vS) * c;
      }

      // Localized large-scale shear eddy injection (solenoidal Gaussian vortex)
      if (shearStrength > 1e-4) {
        let dx = x - scx;
        let dy = y - scy;
        if (dx > Math.PI) dx -= twoPi;
        if (dx < -Math.PI) dx += twoPi;
        if (dy > Math.PI) dy -= twoPi;
        if (dy < -Math.PI) dy += twoPi;
        const r2 = dx * dx + dy * dy;
        const sigma2 = 0.65;
        const g = shearStrength * 1.4 * Math.exp(-r2 / (2 * sigma2));
        uVal += (-dy / sigma2) * g;
        vVal += (dx / sigma2) * g;
        wVal += ((2 - r2 / sigma2) / sigma2) * g;
      }

      ux[idx] = uVal;
      uy[idx] = vVal;
      vorticity[idx] = wVal;
      div[idx] = dVal;
    }
  }

  let sumSq = 0;
  let divMax = 0;
  for (let i = 0; i < N2; i++) {
    const ad = Math.abs(div[i]);
    sumSq += ad * ad;
    if (ad > divMax) divMax = ad;
  }
  const divL2 = Math.sqrt(sumSq / N2);

  // Actual 2D DFT / radial shell sum of the active velocity field (including Shear Eddy!)
  const { energySpectrum, totalFieldEnergy, totalSpectralEnergy } = compute2DSpectrum(
    ux,
    uy,
    gridN,
    14
  );
  const spectralSlope = computeSpectralSlope(kBins, energySpectrum, 2, 12);

  return {
    gridN,
    vorticity,
    ux,
    uy,
    div,
    divL2,
    divMax,
    kBins,
    energySpectrum,
    kolmogorovRef,
    spectralSlope,
    totalFieldEnergy,
    totalSpectralEnergy
  };
}

export function sampleTurbulenceAt(
  field: TurbulenceFieldResult,
  nx: number,
  ny: number
): { omega: number; speed: number; div: number; ux: number; uy: number } {
  const N = field.gridN;
  const fx = ((nx % 1) + 1) % 1;
  const fy = ((ny % 1) + 1) % 1;
  const gx = fx * N;
  const gy = fy * N;
  const x0 = Math.floor(gx) % N;
  const y0 = Math.floor(gy) % N;
  const x1 = (x0 + 1) % N;
  const y1 = (y0 + 1) % N;
  const tx = gx - Math.floor(gx);
  const ty = gy - Math.floor(gy);

  const bilerp = (arr: Float32Array) => {
    const v00 = arr[y0 * N + x0];
    const v10 = arr[y0 * N + x1];
    const v01 = arr[y1 * N + x0];
    const v11 = arr[y1 * N + x1];
    const a = v00 + (v10 - v00) * tx;
    const b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
  };

  const u = bilerp(field.ux);
  const v = bilerp(field.uy);
  return {
    omega: bilerp(field.vorticity),
    speed: Math.hypot(u, v),
    div: bilerp(field.div),
    ux: u,
    uy: v
  };
}
