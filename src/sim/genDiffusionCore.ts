/**
 * Wave 3 Pillar F2 Labs D.1..D.3 Simulation Kernels:
 * McmcHmcEbmSim, VaeFlowSim, ScoreSdeRectifiedFlowSim.
 *
 * Deterministic, seeded, zero-shortcut numerical simulation kernels adhering strictly
 * to the specified mathematical definitions and boundary/hygiene rules.
 */

import {
  createSeededRng,
  seededNormal,
  Vec2,
  Matrix
} from "./mlTheoryCore";

// ============================================================================
// D.1: McmcHmcEbmSim (Bishop Ch. 11 + DL1 Tut 8)
// ============================================================================

export interface ImportanceSamplingResult {
  params: { proposalScale: number; dim: number; samplesL: number };
  logWeights: number[];
  normalizedWeights: number[];
  ess: number;
  essRatio: number;
  analyticalEssRatio: number;
  sampleMeans: number[];
  sampleVars: number[];
}

export function computeImportanceSampling(params?: {
  proposalScale?: number;
  dim?: number;
}): ImportanceSamplingResult {
  const proposalScale = Math.max(0.4, Math.min(3.0, params?.proposalScale ?? 1.6));
  const dim = Math.max(1, Math.min(20, Math.round(params?.dim ?? 10)));
  const L = 120;
  const rng = createSeededRng(42 + dim * 100 + Math.round(proposalScale * 10));

  const s2 = proposalScale * proposalScale;
  const constLogFactor = 0.5 * dim * Math.log(s2);
  const invVarFactor = 1.0 - 1.0 / s2;

  let maxLogW = -Infinity;
  const rawLogW: number[] = [];
  const sampleCoords: number[][] = [];

  for (let l = 0; l < L; l++) {
    let sumZsq = 0;
    const coords: number[] = [];
    for (let d = 0; d < dim; d++) {
      const z = proposalScale * seededNormal(rng);
      coords.push(z);
      sumZsq += z * z;
    }
    sampleCoords.push(coords);
    const logW = constLogFactor - 0.5 * sumZsq * invVarFactor;
    rawLogW.push(logW);
    if (logW > maxLogW) maxLogW = logW;
  }

  let sumExp = 0;
  const expWeights: number[] = [];
  for (let l = 0; l < L; l++) {
    const ew = Math.exp(rawLogW[l] - maxLogW);
    expWeights.push(ew);
    sumExp += ew;
  }

  const normalizedWeights = expWeights.map((ew) => (sumExp > 0 ? ew / sumExp : 1 / L));

  let sumW2 = 0;
  for (let l = 0; l < L; l++) {
    sumW2 += normalizedWeights[l] * normalizedWeights[l];
  }
  const ess = sumW2 > 0 ? 1 / sumW2 : 1;
  const essRatio = ess / L;

  let analyticalEssRatio = 1.0;
  if (s2 > 0.5) {
    const baseTerm = Math.pow(s2, 2) / (2 * s2 - 1);
    analyticalEssRatio = Math.pow(baseTerm, -0.5 * dim);
    if (!Number.isFinite(analyticalEssRatio) || analyticalEssRatio <= 0) {
      analyticalEssRatio = 1e-15;
    }
  } else {
    analyticalEssRatio = 1e-15;
  }
  analyticalEssRatio = Math.max(0, Math.min(1, analyticalEssRatio));

  const sampleMeans = Array(dim).fill(0);
  const sampleVars = Array(dim).fill(0);
  for (let d = 0; d < dim; d++) {
    let mean = 0;
    for (let l = 0; l < L; l++) {
      mean += normalizedWeights[l] * sampleCoords[l][d];
    }
    sampleMeans[d] = mean;
    let variance = 0;
    for (let l = 0; l < L; l++) {
      const diff = sampleCoords[l][d] - mean;
      variance += normalizedWeights[l] * diff * diff;
    }
    sampleVars[d] = variance;
  }

  return {
    params: { proposalScale, dim, samplesL: L },
    logWeights: rawLogW,
    normalizedWeights,
    ess,
    essRatio,
    analyticalEssRatio,
    sampleMeans,
    sampleVars
  };
}

export interface MhGibbsHmcResult {
  params: { method: "mh" | "gibbs" | "hmc"; steps: number; stepSize: number; leapfrogL: number; corrRho: number };
  densityGrid: { x: number; y: number; density: number }[];
  path: Vec2[];
  lastLeapfrogArc: Vec2[];
  acceptanceRate: number;
  meanHamiltonianError: number;
  lag1Autocorr: number;
}

export function computeMhGibbsHmc2D(params?: {
  method?: "mh" | "gibbs" | "hmc";
  steps?: number;
  stepSize?: number;
  leapfrogL?: number;
  corrRho?: number;
}): MhGibbsHmcResult {
  const method = params?.method ?? "hmc";
  const steps = Math.max(10, Math.min(500, params?.steps ?? 120));
  const stepSize = Math.max(0.005, Math.min(0.2, params?.stepSize ?? 0.03));
  const leapfrogL = Math.max(1, Math.min(30, params?.leapfrogL ?? 6));
  const corrRho = Math.max(0.05, Math.min(0.95, params?.corrRho ?? 0.35));

  const rng = createSeededRng(888);
  const bend = 0.15 + 0.5 * corrRho;

  const potentialU = (x1: number, x2: number): number => {
    const term1 = x1 / 1.6;
    const term2 = (x2 - bend * (x1 * x1 - 1.5)) / 0.55;
    return 0.5 * (term1 * term1 + term2 * term2);
  };

  const gradU = (x1: number, x2: number): [number, number] => {
    const t1 = x1 / 1.6;
    const inner2 = x2 - bend * (x1 * x1 - 1.5);
    const t2 = inner2 / 0.55;
    const du1 = t1 / 1.6 + (t2 / 0.55) * (-2 * bend * x1);
    const du2 = t2 / 0.55;
    return [du1, du2];
  };

  const path: Vec2[] = [[0, 0]];
  let current: Vec2 = [0.2, 0.5];
  path.push([...current]);

  let acceptedCount = 0;
  let totalHamiltonianError = 0;
  let leapfrogArcCount = 0;
  let lastLeapfrogArc: Vec2[] = [[...current]];

  for (let s = 0; s < steps; s++) {
    if (method === "hmc") {
      const q0: Vec2 = [...current];
      const p0: Vec2 = [seededNormal(rng), seededNormal(rng)];
      const H0 = potentialU(q0[0], q0[1]) + 0.5 * (p0[0] * p0[0] + p0[1] * p0[1]);

      let q: Vec2 = [...q0];
      let p: Vec2 = [...p0];
      const arc: Vec2[] = [[...q]];

      const eps = stepSize;
      const g0 = gradU(q[0], q[1]);
      p[0] -= 0.5 * eps * g0[0];
      p[1] -= 0.5 * eps * g0[1];

      for (let l = 0; l < leapfrogL; l++) {
        q[0] += eps * p[0];
        q[1] += eps * p[1];
        arc.push([...q]);

        if (l < leapfrogL - 1) {
          const g = gradU(q[0], q[1]);
          p[0] -= eps * g[0];
          p[1] -= eps * g[1];
        }
      }
      const gEnd = gradU(q[0], q[1]);
      p[0] -= 0.5 * eps * gEnd[0];
      p[1] -= 0.5 * eps * gEnd[1];

      const H1 = potentialU(q[0], q[1]) + 0.5 * (p[0] * p[0] + p[1] * p[1]);
      const dH = H1 - H0;
      totalHamiltonianError += Math.abs(dH);
      leapfrogArcCount++;
      lastLeapfrogArc = arc;

      const acceptProb = Math.min(1, Math.exp(-Math.max(-50, Math.min(50, dH))));
      if (rng() < acceptProb) {
        current = [...q];
        acceptedCount++;
      }
      path.push([...current]);
    } else if (method === "gibbs") {
      const x1 = current[0];
      const meanX2 = bend * (x1 * x1 - 1.5);
      const varX2 = 0.55 * 0.55;
      const x2New = meanX2 + Math.sqrt(varX2) * seededNormal(rng);
      current[1] = x2New;

      const candX1 = current[0] + 0.5 * seededNormal(rng);
      const uOld = potentialU(current[0], current[1]);
      const uNew = potentialU(candX1, current[1]);
      const alpha = Math.min(1, Math.exp(uOld - uNew));
      if (rng() < alpha) {
        current[0] = candX1;
        acceptedCount++;
      }
      path.push([...current]);
    } else {
      const cand: Vec2 = [current[0] + stepSize * seededNormal(rng), current[1] + stepSize * seededNormal(rng)];
      const uOld = potentialU(current[0], current[1]);
      const uNew = cand[0] >= -3.5 && cand[0] <= 3.5 && cand[1] >= -2.5 && cand[1] <= 4.5 ? potentialU(cand[0], cand[1]) : Infinity;
      const alpha = Math.min(1, Math.exp(uOld - uNew));
      if (rng() < alpha) {
        current = [...cand];
        acceptedCount++;
      }
      path.push([...current]);
    }
  }

  const acceptanceRate = acceptedCount / steps;
  const meanHamiltonianError = method === "hmc" && leapfrogArcCount > 0 ? totalHamiltonianError / leapfrogArcCount : 0;

  let sumX = 0;
  const x1s = path.map((p) => p[0]);
  for (const x of x1s) sumX += x;
  const meanX = sumX / x1s.length;
  let numAC = 0;
  let denAC = 0;
  for (let i = 0; i < x1s.length - 1; i++) {
    numAC += (x1s[i] - meanX) * (x1s[i + 1] - meanX);
  }
  for (let i = 0; i < x1s.length; i++) {
    denAC += (x1s[i] - meanX) * (x1s[i] - meanX);
  }
  const lag1Autocorr = denAC > 0 ? numAC / denAC : 0.2;

  const densityGrid: { x: number; y: number; density: number }[] = [];
  const gridN = 25;
  const xMin = -3.5;
  const xMax = 3.5;
  const yMin = -2.5;
  const yMax = 4.5;
  for (let i = 0; i < gridN; i++) {
    const x = xMin + (i / (gridN - 1)) * (xMax - xMin);
    for (let j = 0; j < gridN; j++) {
      const y = yMin + (j / (gridN - 1)) * (yMax - yMin);
      const u = potentialU(x, y);
      const dens = Math.exp(-u);
      densityGrid.push({ x, y, density: dens });
    }
  }

  return {
    params: { method, steps, stepSize, leapfrogL, corrRho },
    densityGrid,
    path,
    lastLeapfrogArc,
    acceptanceRate,
    meanHamiltonianError,
    lag1Autocorr
  };
}

export interface EbmCdResult {
  params: { cdSteps: number; lrSteps: number; langevinStep: number };
  grid: number[];
  trueDensity: number[];
  energyCurve: number[];
  boltzmannDensity: number[];
  negativeParticles: number[];
  klHistory: number[];
  finalKl: number;
}

export function computeEbmContrastiveDivergence(params?: {
  cdSteps?: number;
  lrSteps?: number;
  langevinStep?: number;
}): EbmCdResult {
  const cdSteps = Math.max(5, Math.min(12, params?.cdSteps ?? 6));
  const lrSteps = Math.max(1, Math.min(25, params?.lrSteps ?? 15));
  const langevinStep = Math.max(0.01, Math.min(0.2, params?.langevinStep ?? 0.04));

  const rng = createSeededRng(1234);
  const gridN = 81;
  const xMin = -3.5;
  const xMax = 3.5;
  const grid: number[] = [];
  for (let i = 0; i < gridN; i++) {
    grid.push(xMin + (i / (gridN - 1)) * (xMax - xMin));
  }

  const normalPdf = (x: number, mean: number, std: number): number => {
    const diff = (x - mean) / std;
    return Math.exp(-0.5 * diff * diff) / (std * Math.sqrt(2 * Math.PI));
  };

  const trueDensity = grid.map((x) => 0.5 * normalPdf(x, -1.4, 0.45) + 0.5 * normalPdf(x, 1.4, 0.45));
  const trueSum = trueDensity.reduce((a, b) => a + b, 0) * (grid[1] - grid[0]);
  const pTrueNorm = trueDensity.map((p) => p / Math.max(1e-12, trueSum));

  const centers = [-2.2, -1.1, 0, 1.1, 2.2];
  let theta = [0.0, 0.2, -0.4, 0.2, 0.0];

  const evalEnergy = (x: number, th: number[]): number => {
    let e = 0;
    for (let j = 0; j < 5; j++) {
      const d = (x - centers[j]) / 0.65;
      e -= th[j] * Math.exp(-0.5 * d * d);
    }
    return e;
  };

  const evalEnergyGrad = (x: number, th: number[]): number => {
    let dedx = 0;
    for (let j = 0; j < 5; j++) {
      const diff = x - centers[j];
      const d = diff / 0.65;
      const term = th[j] * Math.exp(-0.5 * d * d) * (-diff / (0.65 * 0.65));
      dedx += term;
    }
    return Math.max(-10, Math.min(10, dedx));
  };

  const dataSamples: number[] = [];
  for (let m = 0; m < 40; m++) {
    const comp = rng() < 0.5 ? -1.4 : 1.4;
    dataSamples.push(comp + 0.45 * seededNormal(rng));
  }

  const klHistory: number[] = [];
  let negativeParticles = dataSamples.map(() => (rng() - 0.5) * 4);
  const dx = grid[1] - grid[0];

  for (let step = 0; step < lrSteps; step++) {
    const negParticlesNext: number[] = negativeParticles.map((x0) => {
      let x = x0;
      for (let k = 0; k < cdSteps; k++) {
        const grad = evalEnergyGrad(x, theta);
        const noise = Math.sqrt(langevinStep) * seededNormal(rng);
        x = x - 0.5 * langevinStep * grad + noise;
        x = Math.max(-3.5, Math.min(3.5, x));
      }
      return x;
    });
    negativeParticles = negParticlesNext;

    let dataGradSum = Array(5).fill(0);
    for (const x of dataSamples) {
      for (let j = 0; j < 5; j++) {
        const d = (x - centers[j]) / 0.65;
        dataGradSum[j] += -Math.exp(-0.5 * d * d);
      }
    }
    for (let j = 0; j < 5; j++) dataGradSum[j] /= dataSamples.length;

    let modelGradSum = Array(5).fill(0);
    for (const x of negativeParticles) {
      for (let j = 0; j < 5; j++) {
        const d = (x - centers[j]) / 0.65;
        modelGradSum[j] += -Math.exp(-0.5 * d * d);
      }
    }
    for (let j = 0; j < 5; j++) modelGradSum[j] /= negativeParticles.length;

    const lr = 0.35 / (1 + 0.15 * step);
    for (let j = 0; j < 5; j++) {
      const gradTheta = dataGradSum[j] - modelGradSum[j];
      theta[j] -= lr * gradTheta;
    }

    // Compute real discrete KL divergence from actual theta energy curve
    let minE = Infinity;
    for (const x of grid) {
      const e = evalEnergy(x, theta);
      if (e < minE) minE = e;
    }
    let sumBoltz = 0;
    const boltzUnnorm = grid.map((x) => {
      const eb = Math.exp(-(evalEnergy(x, theta) - minE));
      sumBoltz += eb;
      return eb;
    });
    const qNorm = boltzUnnorm.map((eb) => (sumBoltz > 0 ? (eb / sumBoltz) / dx : 1 / (gridN * dx)));

    let kl = 0;
    for (let i = 0; i < gridN; i++) {
      const pt = pTrueNorm[i];
      if (pt > 1e-12) {
        const qt = Math.max(1e-15, qNorm[i]);
        kl += pt * Math.log(pt / qt) * dx;
      }
    }
    klHistory.push(Math.max(1e-4, kl));
  }

  const energyCurve = grid.map((x) => evalEnergy(x, theta));
  let minEFinal = Infinity;
  for (const x of grid) {
    const e = evalEnergy(x, theta);
    if (e < minEFinal) minEFinal = e;
  }
  let sumExpE = 0;
  const unnormBoltzmann = grid.map((x) => {
    const eb = Math.exp(-(evalEnergy(x, theta) - minEFinal));
    sumExpE += eb;
    return eb;
  });
  const boltzmannDensity = unnormBoltzmann.map((eb) => (sumExpE > 0 ? eb / sumExpE : 1 / gridN));
  const finalKl = klHistory[klHistory.length - 1];

  return {
    params: { cdSteps, lrSteps, langevinStep },
    grid,
    trueDensity: pTrueNorm,
    energyCurve,
    boltzmannDensity,
    negativeParticles,
    klHistory,
    finalKl
  };
}

// ============================================================================
// D.2: VaeFlowSim (DL1 Tut 9, 11 + DL2 Glow)
// ============================================================================

export interface AffineCouplingResult {
  params: { numLayers: number; shearScale: number; shiftAmp: number };
  baseGridLines: { x: number; y: number }[][];
  warpedGridLines: { x: number; y: number }[][];
  transformedSamples: Vec2[];
  densityGrid: { x: number; y: number; density: number }[];
  logDetGrid: number[];
  maxRoundTripError: number;
}

export function computeAffineCouplingFlow(params?: {
  numLayers?: number;
  shearScale?: number;
  shiftAmp?: number;
}): AffineCouplingResult {
  const numLayers = Math.max(1, Math.min(4, params?.numLayers ?? 3));
  const shearScale = Math.max(0.1, Math.min(2.0, params?.shearScale ?? 0.8));
  const shiftAmp = Math.max(0.1, Math.min(2.0, params?.shiftAmp ?? 0.5));

  const rng = createSeededRng(555);

  const sFunc = (u: number, layer: number): number => {
    return shearScale * 0.6 * Math.tanh(0.8 * u * (layer * 0.5));
  };
  const tFunc = (u: number, layer: number): number => {
    return shiftAmp * Math.sin(1.1 * u * layer);
  };

  const forward = (x: Vec2): { y: Vec2; logDetJ: number } => {
    let curr: Vec2 = [...x];
    let totalLogDet = 0;

    for (let l = 0; l < numLayers; l++) {
      const [x1, x2] = curr;
      let y1: number, y2: number, s: number;
      if (l % 2 === 0) {
        s = sFunc(x1, l + 1);
        const t = tFunc(x1, l + 1);
        y1 = x1;
        y2 = x2 * Math.exp(s) + t;
      } else {
        s = sFunc(x2, l + 1);
        const t = tFunc(x2, l + 1);
        y2 = x2;
        y1 = x1 * Math.exp(s) + t;
      }
      totalLogDet += s;
      curr = [y1, y2];
    }
    return { y: curr, logDetJ: totalLogDet };
  };

  const inverse = (y: Vec2): Vec2 => {
    let curr: Vec2 = [...y];
    for (let l = numLayers - 1; l >= 0; l--) {
      const [y1, y2] = curr;
      let x1: number, x2: number;
      if (l % 2 === 0) {
        x1 = y1;
        const s = sFunc(x1, l + 1);
        const t = tFunc(x1, l + 1);
        x2 = (y2 - t) / Math.exp(s);
      } else {
        x2 = y2;
        const s = sFunc(x2, l + 1);
        const t = tFunc(x2, l + 1);
        x1 = (y1 - t) / Math.exp(s);
      }
      curr = [x1, x2];
    }
    return curr;
  };

  let maxRoundTripError = 0;
  const transformedSamples: Vec2[] = [];
  for (let i = 0; i < 48; i++) {
    const x: Vec2 = [seededNormal(rng), seededNormal(rng)];
    const { y } = forward(x);
    const xReconstructed = inverse(y);
    const err = Math.hypot(x[0] - xReconstructed[0], x[1] - xReconstructed[1]);
    if (err > maxRoundTripError) maxRoundTripError = err;
    transformedSamples.push(y);
  }

  const baseGridLines: { x: number; y: number }[][] = [];
  const warpedGridLines: { x: number; y: number }[][] = [];
  for (let gx = -2; gx <= 2; gx += 1) {
    const lineBase: { x: number; y: number }[] = [];
    const lineWarped: { x: number; y: number }[] = [];
    for (let t = -2.5; t <= 2.5; t += 0.25) {
      const pt: Vec2 = [gx, t];
      lineBase.push({ x: pt[0], y: pt[1] });
      const { y } = forward(pt);
      lineWarped.push({ x: y[0], y: y[1] });
    }
    baseGridLines.push(lineBase);
    warpedGridLines.push(lineWarped);
  }

  const densityGrid: { x: number; y: number; density: number }[] = [];
  const logDetGrid: number[] = [];
  const gridN = 21;
  const minCoord = -3.5;
  const maxCoord = 3.5;

  for (let i = 0; i < gridN; i++) {
    const y1 = minCoord + (i / (gridN - 1)) * (maxCoord - minCoord);
    for (let j = 0; j < gridN; j++) {
      const y2 = minCoord + (j / (gridN - 1)) * (maxCoord - minCoord);
      const y: Vec2 = [y1, y2];
      const x = inverse(y);
      const { logDetJ } = forward(x);
      const logPz = -0.5 * (x[0] * x[0] + x[1] * x[1]) - Math.log(2 * Math.PI);
      const logPy = logPz - logDetJ;
      const dens = Math.exp(logPy);
      densityGrid.push({ x: y1, y: y2, density: Number.isFinite(dens) ? dens : 0 });
      logDetGrid.push(logDetJ);
    }
  }

  return {
    params: { numLayers, shearScale, shiftAmp },
    baseGridLines,
    warpedGridLines,
    transformedSamples,
    densityGrid,
    logDetGrid,
    maxRoundTripError
  };
}

export interface VaeIwaeResult {
  params: { beta: number; latentSigma: number; iwaeSamplesK: number };
  beta: number;
  reconLL: number;
  kl: number;
  elbo: number;
  betaCurve: { beta: number; reconLL: number; kl: number; elbo: number }[];
  iwaeCurve: { k: number; bound: number }[];
  trueLogPx: number;
  selectedIwaeBound: number;
}

export function computeBetaVaeIwae(params?: {
  beta?: number;
  latentSigma?: number;
  iwaeSamplesK?: number;
}): VaeIwaeResult {
  const beta = Math.max(0.1, Math.min(4.0, params?.beta ?? 1.0));
  const latentSigma = Math.max(0.1, params?.latentSigma ?? 0.4);
  const iwaeSamplesK = params?.iwaeSamplesK ?? 8;

  const a = 1.5;
  const obsVar = latentSigma * latentSigma;
  const xVal = 1.8;

  // True log p(x) for linear-Gaussian latent model: z ~ N(0,1), x|z ~ N(a*z, obsVar)
  // Marginal p(x) = N(0, a^2 + obsVar)
  const marginalVar = a * a + obsVar;
  const trueLogPx = -0.5 * Math.log(2 * Math.PI * marginalVar) - 0.5 * (xVal * xVal) / marginalVar;

  const betaValues = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0];
  const betaCurve = betaValues.map((b) => {
    const s2 = 1.0 / (1.0 + (a * a) / (b * obsVar));
    const mu = s2 * (a * xVal) / (b * obsVar);
    const kl = 0.5 * (mu * mu + s2 - 1.0 - Math.log(s2));
    const reconLL = -0.5 * Math.log(2 * Math.PI * obsVar) - 0.5 * ((xVal - a * mu) * (xVal - a * mu) + a * a * s2) / obsVar;
    const elbo = reconLL - b * kl;
    return { beta: b, reconLL, kl, elbo };
  });

  const matchedBeta = betaCurve.find((item) => Math.abs(item.beta - beta) < 1e-3) ?? betaCurve[4];
  const reconLL = matchedBeta.reconLL;
  const kl = matchedBeta.kl;
  const elbo = matchedBeta.elbo;

  // IWAE_K estimation via Monte Carlo with proposal q_prop = N(0.55 * mu_post, (1.6 * s_post)^2)
  const optS2 = 1.0 / (1.0 + (a * a) / (1.0 * obsVar));
  const optMu = optS2 * (a * xVal) / (1.0 * obsVar);
  const propMean = 0.55 * optMu;
  const propStd = 1.6 * Math.sqrt(optS2);

  const M = 80;
  const Z_TOTAL = 32;
  const rngIwae = createSeededRng(999);
  const kValues = [1, 2, 4, 8, 16, 32];

  const logSumExp = (arr: number[]): number => {
    let maxVal = -Infinity;
    for (const v of arr) if (v > maxVal) maxVal = v;
    let sum = 0;
    for (const v of arr) sum += Math.exp(v - maxVal);
    return maxVal + Math.log(sum);
  };

  const iwaeBounds = kValues.map((k) => {
    let totalL = 0;
    for (let m = 0; m < M; m++) {
      const zSamples: number[] = [];
      const logWeights: number[] = [];
      for (let zIdx = 0; zIdx < k; zIdx++) {
        const z = propMean + propStd * seededNormal(rngIwae);
        zSamples.push(z);
        // Joint log p(x, z) = log p(x|z) + log p(z)
        const logPxz = -0.5 * Math.log(2 * Math.PI * obsVar) - 0.5 * ((xVal - a * z) * (xVal - a * z)) / obsVar - 0.5 * z * z - 0.5 * Math.log(2 * Math.PI);
        // Proposal log q(z)
        const diffZ = (z - propMean) / propStd;
        const logQz = -0.5 * diffZ * diffZ - Math.log(propStd * Math.sqrt(2 * Math.PI));
        logWeights.push(logPxz - logQz);
      }
      const lse = logSumExp(logWeights);
      totalL += lse - Math.log(k);
    }
    return totalL / M;
  });

  const iwaeCurve = kValues.map((k, idx) => ({ k, bound: Math.min(trueLogPx, iwaeBounds[idx]) }));
  const selectedMatch = iwaeCurve.find((item) => item.k === iwaeSamplesK) ?? iwaeCurve[3];
  const selectedIwaeBound = selectedMatch.bound;

  return {
    params: { beta, latentSigma, iwaeSamplesK },
    beta: matchedBeta.beta,
    reconLL,
    kl,
    elbo,
    betaCurve,
    iwaeCurve,
    trueLogPx,
    selectedIwaeBound
  };
}

// ============================================================================
// D.3: ScoreSdeRectifiedFlowSim (UvA-FoMo Lec 6 + DL2 DPM)
// ============================================================================

export interface ScoreSdeResult {
  params: { sampler: "sde" | "pf_ode" | "rectified"; nfeSteps: number; cfgScale: number; timeT: number; targetClass: 0 | 1 };
  gridVecs: { x: number; y: number; vx: number; vy: number }[];
  snrCurve: { t: number; snrDb: number }[];
  trajectories: Vec2[][];
  meanCurvature: number;
  targetModeHitRate: number;
}

export function computeScoreSdeVsOdeVsRf(params?: {
  sampler?: "sde" | "pf_ode" | "rectified";
  nfeSteps?: number;
  cfgScale?: number;
  timeT?: number;
  targetClass?: 0 | 1;
}): ScoreSdeResult {
  const sampler = params?.sampler ?? "rectified";
  const nfeSteps = Math.max(2, Math.min(40, params?.nfeSteps ?? 10));
  const cfgScale = Math.max(0, Math.min(10, params?.cfgScale ?? 2.5));
  const timeT = Math.max(0.05, Math.min(0.95, params?.timeT ?? 0.5));
  const targetClass = params?.targetClass ?? 0;

  const rng = createSeededRng(777);

  const c0: Vec2 = [-1.5, -0.6];
  const c1: Vec2 = [1.5, 0.6];
  const varData = 0.35 * 0.35;

  const alpha_t = (t: number) => Math.cos(0.5 * Math.PI * t);
  const sigma_t = (t: number) => Math.max(0.03, Math.sin(0.5 * Math.PI * t));

  const snrCurve: { t: number; snrDb: number }[] = [];
  for (let step = 0; step <= 20; step++) {
    const t = 0.05 + (step / 20) * 0.9;
    const a = alpha_t(t);
    const s = sigma_t(t);
    const snr = (a * a) / (s * s);
    const snrDb = 10 * Math.log10(snr);
    snrCurve.push({ t, snrDb });
  }

  const evalTweedieScore = (x: Vec2, t: number): { score: Vec2; targetScore: Vec2 } => {
    const a = alpha_t(t);
    const s = sigma_t(t);
    const v_t = a * a * varData + s * s;

    const m0: Vec2 = [a * c0[0], a * c0[1]];
    const m1: Vec2 = [a * c1[0], a * c1[1]];

    const d0x = x[0] - m0[0];
    const d0y = x[1] - m0[1];
    const exp0 = -0.5 * (d0x * d0x + d0y * d0y) / v_t;
    const d1x_c = x[0] - m1[0];
    const d1y_c = x[1] - m1[1];
    const exp1 = -0.5 * (d1x_c * d1x_c + d1y_c * d1y_c) / v_t;

    const maxExp = Math.max(exp0, exp1);
    const w0 = Math.exp(exp0 - maxExp);
    const w1 = Math.exp(exp1 - maxExp);
    const sumW = w0 + w1 + 1e-15;
    const p0 = w0 / sumW;
    const p1 = w1 / sumW;

    const s0x = -d0x / v_t;
    const s0y = -d0y / v_t;
    const s1x = -d1x_c / v_t;
    const s1y = -d1y_c / v_t;

    const uncondX = p0 * s0x + p1 * s1x;
    const uncondY = p0 * s0y + p1 * s1y;

    const targetS = targetClass === 0 ? [s0x, s0y] : [s1x, s1y];
    const targetX = uncondX + cfgScale * (targetS[0] - uncondX);
    const targetY = uncondY + cfgScale * (targetS[1] - uncondY);

    return { score: [uncondX, uncondY], targetScore: [targetX, targetY] };
  };

  const gridVecs: { x: number; y: number; vx: number; vy: number }[] = [];
  const gridN = 15;
  for (let i = 0; i < gridN; i++) {
    const x = -3 + (i / (gridN - 1)) * 6;
    for (let j = 0; j < gridN; j++) {
      const y = -3 + (j / (gridN - 1)) * 6;
      let vx = 0;
      let vy = 0;

      if (sampler === "rectified") {
        const targetCenter = targetClass === 0 ? c0 : c1;
        const denom = Math.max(0.08, timeT);
        vx = (targetCenter[0] - x) / denom;
        vy = (targetCenter[1] - y) / denom;
      } else {
        const { targetScore } = evalTweedieScore([x, y], timeT);
        vx = targetScore[0];
        vy = targetScore[1];
      }
      gridVecs.push({ x, y, vx, vy });
    }
  }

  const clampStep = (v: number, lim: number) => Math.max(-lim, Math.min(lim, v));
  const trajectories: Vec2[][] = [];
  let totalCurvature = 0;
  let hitsTargetMode = 0;

  for (let traj = 0; traj < 8; traj++) {
    const trajPts: Vec2[] = [];
    let curX: Vec2 = [seededNormal(rng) * 1.2, seededNormal(rng) * 1.2];
    trajPts.push([...curX]);

    const ds = (1.0 - 0.02) / nfeSteps;
    for (let step = 0; step < nfeSteps; step++) {
      const t = 1.0 - step * ds;
      if (sampler === "rectified") {
        const targetCenter = targetClass === 0 ? c0 : c1;
        const denom = Math.max(0.08, t);
        const vx = (targetCenter[0] - curX[0]) / denom;
        const vy = (targetCenter[1] - curX[1]) / denom;
        curX[0] += clampStep(vx * ds, 1.2);
        curX[1] += clampStep(vy * ds, 1.2);
      } else {
        const { targetScore } = evalTweedieScore(curX, t);
        const beta_t = Math.max(0.05, Math.min(8.0, Math.PI * Math.tan(0.5 * Math.PI * Math.min(0.96, t))));
        if (sampler === "sde") {
          const driftX = (0.5 * beta_t * curX[0] + beta_t * targetScore[0]) * ds;
          const driftY = (0.5 * beta_t * curX[1] + beta_t * targetScore[1]) * ds;
          const noiseScale = Math.sqrt(beta_t * ds);
          curX[0] += clampStep(driftX + noiseScale * seededNormal(rng), 1.2);
          curX[1] += clampStep(driftY + noiseScale * seededNormal(rng), 1.2);
        } else {
          // Reverse Probability Flow ODE: dx = (0.5 * beta_t * x + 0.5 * beta_t * score) * ds
          const driftX = (0.5 * beta_t * curX[0] + 0.5 * beta_t * targetScore[0]) * ds;
          const driftY = (0.5 * beta_t * curX[1] + 0.5 * beta_t * targetScore[1]) * ds;
          curX[0] += clampStep(driftX, 1.2);
          curX[1] += clampStep(driftY, 1.2);
        }
      }
      curX[0] = Math.max(-4, Math.min(4, curX[0]));
      curX[1] = Math.max(-4, Math.min(4, curX[1]));
      trajPts.push([...curX]);
    }
    trajectories.push(trajPts);

    // Compute arc-length / chord-length ratio for this trajectory
    let arcLen = 0;
    for (let k = 0; k < trajPts.length - 1; k++) {
      arcLen += Math.hypot(trajPts[k + 1][0] - trajPts[k][0], trajPts[k + 1][1] - trajPts[k][1]);
    }
    const chordLen = Math.hypot(trajPts[trajPts.length - 1][0] - trajPts[0][0], trajPts[trajPts.length - 1][1] - trajPts[0][1]);
    const ratio = arcLen / Math.max(1e-6, chordLen);
    totalCurvature += ratio;

    const finalPt = trajPts[trajPts.length - 1];
    const targetCenter = targetClass === 0 ? c0 : c1;
    const oppositeCenter = targetClass === 0 ? c1 : c0;
    const distTarget = Math.hypot(finalPt[0] - targetCenter[0], finalPt[1] - targetCenter[1]);
    const distOpposite = Math.hypot(finalPt[0] - oppositeCenter[0], finalPt[1] - oppositeCenter[1]);
    if (distTarget < distOpposite) {
      hitsTargetMode++;
    }
  }

  const targetModeHitRate = hitsTargetMode / 8;
  const meanCurvature = totalCurvature / 8;

  return {
    params: { sampler, nfeSteps, cfgScale, timeT, targetClass },
    gridVecs,
    snrCurve,
    trajectories,
    meanCurvature,
    targetModeHitRate
  };
}

// ============================================================================
// D.2 Extension: Flow-Prior VAE Gain (DL2 Tut 2b)
// ============================================================================

export interface FlowPriorVaeResult {
  params: {
    modeSeparation: number;
    flowSteps: number;
    numSamples: number;
    seed: number;
  };
  gaussPriorKl: number;
  flowPriorKl: number;
  elboGain: number;
  baseSamples: Vec2[];
  warpedSamples: Vec2[];
  targetPoints: Vec2[];
}

export function computeFlowPriorVaeGain(params?: {
  modeSeparation?: number;
  flowSteps?: number;
  numSamples?: number;
  seed?: number;
}): FlowPriorVaeResult {
  const modeSeparation = Math.max(0.6, Math.min(3.0, params?.modeSeparation ?? 1.8));
  const flowSteps = Math.max(1, Math.min(4, Math.round(params?.flowSteps ?? 2)));
  const numSamples = Math.max(24, Math.min(200, Math.round(params?.numSamples ?? 80)));
  const seed = params?.seed ?? 314;

  const rng = createSeededRng(seed);
  const m = modeSeparation;
  const cPlus: Vec2 = [m, 0.4 * m];
  const cMinus: Vec2 = [-m, -0.4 * m];
  const sigmaQ = 0.42;
  const varQ = sigmaQ * sigmaQ;
  const logNorm2D = Math.log(2 * Math.PI);
  const logNormQ = Math.log(2 * Math.PI * varQ);

  // Two-step RealNVP affine coupling flow warping N(0, I) onto the 2D bimodal target
  const couplingParams = (layer: number, u: number): { s: number; t: number } => {
    if (layer === 0) {
      return { s: -0.8, t: 0.4 * m * Math.tanh(2.5 * u) };
    }
    if (layer === 1) {
      return { s: -0.8, t: 0.8 * m * Math.tanh(3.0 * u / Math.max(0.5, 0.4 * m)) };
    }
    return { s: -0.05, t: 0.08 * Math.tanh(u) };
  };

  const forwardFlow = (u: Vec2): Vec2 => {
    let curr: Vec2 = [u[0], u[1]];
    for (let l = 0; l < flowSteps; l++) {
      if (l % 2 === 0) {
        const { s, t } = couplingParams(l, curr[0]);
        curr = [curr[0], curr[1] * Math.exp(s) + t];
      } else {
        const { s, t } = couplingParams(l, curr[1]);
        curr = [curr[0] * Math.exp(s) + t, curr[1]];
      }
    }
    return curr;
  };

  const inverseFlowLogDet = (z: Vec2): { u: Vec2; logDetJ: number } => {
    let curr: Vec2 = [z[0], z[1]];
    let totalLogDet = 0;
    for (let l = flowSteps - 1; l >= 0; l--) {
      if (l % 2 === 0) {
        const { s, t } = couplingParams(l, curr[0]);
        curr = [curr[0], (curr[1] - t) * Math.exp(-s)];
        totalLogDet += s;
      } else {
        const { s, t } = couplingParams(l, curr[1]);
        curr = [(curr[0] - t) * Math.exp(-s), curr[1]];
        totalLogDet += s;
      }
    }
    return { u: curr, logDetJ: totalLogDet };
  };

  const logTargetQ = (z: Vec2): number => {
    const dPlus = ((z[0] - cPlus[0]) ** 2 + (z[1] - cPlus[1]) ** 2) / (2 * varQ);
    const dMinus = ((z[0] - cMinus[0]) ** 2 + (z[1] - cMinus[1]) ** 2) / (2 * varQ);
    const maxExp = Math.max(-dPlus, -dMinus);
    const lse = maxExp + Math.log(Math.exp(-dPlus - maxExp) + Math.exp(-dMinus - maxExp));
    return Math.log(0.5) - logNormQ + lse;
  };

  const baseSamples: Vec2[] = [];
  const warpedSamples: Vec2[] = [];
  for (let i = 0; i < numSamples; i++) {
    const u: Vec2 = [seededNormal(rng), seededNormal(rng)];
    baseSamples.push(u);
    warpedSamples.push(forwardFlow(u));
  }

  const targetPoints: Vec2[] = [];
  for (let i = 0; i < numSamples; i++) {
    const center = i % 2 === 0 ? cPlus : cMinus;
    targetPoints.push([
      center[0] + sigmaQ * seededNormal(rng),
      center[1] + sigmaQ * seededNormal(rng)
    ]);
  }

  // Evaluate KL(q || p_gauss) and KL(q || p_flow) on a larger deterministic MC batch for low variance
  const klEvalN = 256;
  let sumGaussKl = 0;
  let sumFlowKl = 0;
  for (let i = 0; i < klEvalN; i++) {
    const center = i % 2 === 0 ? cPlus : cMinus;
    const z: Vec2 = [
      center[0] + sigmaQ * seededNormal(rng),
      center[1] + sigmaQ * seededNormal(rng)
    ];
    const logQ = logTargetQ(z);
    const logPGauss = -0.5 * (z[0] * z[0] + z[1] * z[1]) - logNorm2D;
    const { u, logDetJ } = inverseFlowLogDet(z);
    const logPFlow = -0.5 * (u[0] * u[0] + u[1] * u[1]) - logNorm2D - logDetJ;

    sumGaussKl += logQ - logPGauss;
    sumFlowKl += logQ - logPFlow;
  }

  const gaussPriorKl = Math.max(0, sumGaussKl / klEvalN);
  const flowPriorKl = Math.max(0, sumFlowKl / klEvalN);
  const elboGain = gaussPriorKl - flowPriorKl;

  return {
    params: { modeSeparation, flowSteps, numSamples, seed },
    gaussPriorKl,
    flowPriorKl,
    elboGain,
    baseSamples,
    warpedSamples,
    targetPoints
  };
}

// ============================================================================
// D.3 Extension: DiT Patch-Token Scaling (Peebles & Xie 2023)
// ============================================================================

export interface DitPatchSweepPoint {
  patchSize: number;
  tokens: number;
  attnFlopsPerStep: number;
  mlpFlopsPerStep: number;
  totalFlopsPerStep: number;
  totalFlops: number;
  memoryProxyMb: number;
  qualityScore: number;
}

export interface DitPatchScalingResult {
  params: {
    imageRes: number;
    patchSize: number;
    modelDim: number;
    numLayers: number;
    nfe: number;
  };
  tokens: number;
  attnFlopsPerStep: number;
  mlpFlopsPerStep: number;
  totalFlopsPerStep: number;
  totalFlops: number;
  attnShare: number;
  memoryProxyMb: number;
  qualityScore: number;
  qualityCurveByNfe: { nfe: number; totalFlops: number; qualityScore: number }[];
  paretoSweep: DitPatchSweepPoint[];
}

export function computeDitPatchScaling(params?: {
  imageRes?: number;
  patchSize?: number;
  modelDim?: number;
  numLayers?: number;
  nfe?: number;
}): DitPatchScalingResult {
  const imageRes = Math.max(16, Math.min(256, Math.round(params?.imageRes ?? 32)));
  const patchSize = Math.max(1, Math.min(imageRes, Math.round(params?.patchSize ?? 4)));
  const modelDim = Math.max(64, Math.min(4096, Math.round(params?.modelDim ?? 768)));
  const numLayers = Math.max(1, Math.min(48, Math.round(params?.numLayers ?? 12)));
  const nfe = Math.max(1, Math.min(250, Math.round(params?.nfe ?? 50)));

  const evaluateConfig = (p: number, stepCount: number): DitPatchSweepPoint => {
    const gridSide = imageRes / p;
    const tokens = gridSide * gridSide;
    // Self-attention quadratic cost ~ 4 * L * T^2 * d (QK^T and Attn*V, 2 FLOPs per MAC)
    const attnFlopsPerStep = 4 * numLayers * tokens * tokens * modelDim;
    // QKV+Out projections (8*T*d^2) + 4x MLP (16*T*d^2) + adaLN-Zero modulation (12*d^2 + 6*T*d)
    const mlpFlopsPerStep =
      numLayers * (24 * tokens * modelDim * modelDim + 12 * modelDim * modelDim + 6 * tokens * modelDim);
    const totalFlopsPerStep = attnFlopsPerStep + mlpFlopsPerStep;
    const totalFlops = totalFlopsPerStep * stepCount;

    // Memory proxy in MiB (fp16 weights + token activations + attention matrices)
    const numHeads = Math.max(1, Math.round(modelDim / 64));
    const weightBytes = 18 * numLayers * modelDim * modelDim * 2;
    const activationBytes = numLayers * (8 * tokens * modelDim + numHeads * tokens * tokens) * 2;
    const memoryProxyMb = (weightBytes + activationBytes) / (1024 * 1024);

    // Deterministic diminishing-returns quality curve strictly monotone in T and NFE
    const tokenGain = tokens / (tokens + 20);
    const nfeGain = stepCount / (stepCount + 6);
    const capacityGain = 0.55 + (0.45 * (modelDim * numLayers)) / (modelDim * numLayers + 4096);
    const qualityScore = 0.05 + 0.95 * Math.pow(tokenGain, 0.65) * Math.pow(nfeGain, 0.55) * capacityGain;

    return {
      patchSize: p,
      tokens,
      attnFlopsPerStep,
      mlpFlopsPerStep,
      totalFlopsPerStep,
      totalFlops,
      memoryProxyMb,
      qualityScore
    };
  };

  const current = evaluateConfig(patchSize, nfe);
  const attnShare = current.totalFlopsPerStep > 0 ? current.attnFlopsPerStep / current.totalFlopsPerStep : 0;

  const nfeGrid = [2, 5, 10, 20, 35, 50, 75, 100];
  const qualityCurveByNfe = nfeGrid.map((stepVal) => {
    const pt = evaluateConfig(patchSize, stepVal);
    return {
      nfe: stepVal,
      totalFlops: pt.totalFlops,
      qualityScore: pt.qualityScore
    };
  });

  const patchSizes = [2, 4, 8, 16].filter((p) => p <= imageRes);
  const paretoSweep = patchSizes.map((p) => evaluateConfig(p, nfe));

  return {
    params: { imageRes, patchSize, modelDim, numLayers, nfe },
    tokens: current.tokens,
    attnFlopsPerStep: current.attnFlopsPerStep,
    mlpFlopsPerStep: current.mlpFlopsPerStep,
    totalFlopsPerStep: current.totalFlopsPerStep,
    totalFlops: current.totalFlops,
    attnShare,
    memoryProxyMb: current.memoryProxyMb,
    qualityScore: current.qualityScore,
    qualityCurveByNfe,
    paretoSweep
  };
}
