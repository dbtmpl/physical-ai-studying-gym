/**
 * Discrete Sampling & Generative Modeling Simulation Kernels (Wave 4 Pillar F2 Labs D.4..D.6)
 *
 * Implements deterministic simulation models for:
 * D.4: Discrete Generation (Autoregressive vs Masked Diffusion & Vector Quantization VQ-VAE)
 * D.5: Gumbel-Softmax & Subset Sampling (Relaxed Simplex & Top-k Subset Sampling)
 * D.6: Sinkhorn-Knopp Optimal Transport & Birkhoff Polytope Balancing
 */

import { createSeededRng, seededNormal, Vec2, Matrix } from "./mlTheoryCore";

// ============================================================================
// D.4: Discrete Generation (Autoregressive vs Masked Diffusion & VQ Codebook)
// ============================================================================

export interface ArMaskedDiffusionResult {
  snapshots: number[][]; // tokens at each step, -1 = MASK
  stepConfidences: number[];
  grammarValidity: number; // fraction of adjacent unmasked transitions obeying (t_{i+1} - t_i) mod 4 === 1
  nfeStepsUsed: number;
  maskFractionHistory: number[];
}

export function computeArVsMaskedDiffusion(params?: {
  lengthL?: number;
  unmaskSteps?: number;
  temp?: number;
  mode?: "ar" | "masked_random" | "masked_confident";
  seed?: number;
}): ArMaskedDiffusionResult {
  const lengthL = Math.max(4, Math.min(16, Math.round(params?.lengthL ?? 12)));
  const unmaskSteps = Math.max(1, Math.min(lengthL, Math.round(params?.unmaskSteps ?? lengthL)));
  const temp = Math.max(0.01, params?.temp ?? 1.0);
  const mode = params?.mode ?? "masked_confident";
  const seed = params?.seed ?? 42;

  // Ground truth sequence generated following the grammar: t_{i+1} = (t_i + 1) mod 4
  const rng = createSeededRng(seed);
  const startToken = Math.floor(rng() * 4);
  const trueSequence: number[] = [];
  for (let i = 0; i < lengthL; i++) {
    trueSequence.push((startToken + i) % 4);
  }

  // Helper to compute grammar validity for any unmasked token array (-1 = MASK)
  const computeValidity = (tokens: number[]): number => {
    let validCount = 0;
    let totalPairs = 0;
    for (let i = 0; i < tokens.length - 1; i++) {
      if (tokens[i] !== -1 && tokens[i + 1] !== -1) {
        totalPairs++;
        if ((tokens[i + 1] - tokens[i] + 4) % 4 === 1) {
          validCount++;
        }
      }
    }
    return totalPairs > 0 ? validCount / totalPairs : 1.0;
  };

  const snapshots: number[][] = [];
  const stepConfidences: number[] = [];
  const maskFractionHistory: number[] = [];

  const current: number[] = Array(lengthL).fill(-1);
  // Anchor position 0 as shared boundary context across modes so coherent propagation is testable.
  current[0] = trueSequence[0];

  if (mode === "ar") {
    // Autoregressive left-to-right reveal
    const tokensPerStep = Math.max(1, Math.ceil((lengthL - 1) / unmaskSteps));
    let revealedCount = 1;

    // Initial snapshot (only anchor token 0 revealed)
    snapshots.push([...current]);
    maskFractionHistory.push((lengthL - 1) / lengthL);
    stepConfidences.push(1.0);

    while (revealedCount < lengthL) {
      const nextReveal = Math.min(lengthL, revealedCount + tokensPerStep);
      let stepConfSum = 0;
      let stepRevealed = 0;
      for (let i = revealedCount; i < nextReveal; i++) {
        // Conditioned on previous unmasked context
        const prevToken = current[i - 1];
        const expectedToken = (prevToken + 1) % 4;
        // Softmax confidence based on temperature
        const logits = [0, 0, 0, 0];
        logits[expectedToken] = 3.0 / temp;
        const maxLogit = Math.max(...logits);
        const expL = logits.map(l => Math.exp(l - maxLogit));
        const sumExp = expL.reduce((a, b) => a + b, 0);
        const probs = expL.map(e => e / sumExp);

        current[i] = expectedToken;
        stepConfSum += probs[expectedToken];
        stepRevealed++;
      }
      revealedCount = nextReveal;
      snapshots.push([...current]);
      const maskedCount = current.filter(t => t === -1).length;
      maskFractionHistory.push(maskedCount / lengthL);
      stepConfidences.push(stepRevealed > 0 ? stepConfSum / stepRevealed : 1.0);
    }
  } else if (mode === "masked_random") {
    // Absorbing MASK discrete diffusion with random unmasking order (no peeking at trueSequence)
    snapshots.push([...current]);
    maskFractionHistory.push((lengthL - 1) / lengthL);
    stepConfidences.push(1.0);

    const tokensPerStep = Math.max(1, Math.ceil((lengthL - 1) / unmaskSteps));
    let stepsRun = 0;

    while (current.includes(-1) && stepsRun < unmaskSteps) {
      const maskedIndices: number[] = [];
      for (let i = 0; i < lengthL; i++) {
        if (current[i] === -1) maskedIndices.push(i);
      }
      const toUnmaskCount = Math.min(tokensPerStep, maskedIndices.length);
      let stepConfSum = 0;
      for (let k = 0; k < toUnmaskCount; k++) {
        const idxRand = Math.floor(rng() * maskedIndices.length);
        const targetIdx = maskedIndices.splice(idxRand, 1)[0];

        const left = targetIdx > 0 ? current[targetIdx - 1] : -1;
        const right = targetIdx < lengthL - 1 ? current[targetIdx + 1] : -1;

        let chosenToken = 0;
        let conf = 0.25;
        if (left !== -1 && right !== -1) {
          chosenToken = (left + 1) % 4;
          conf = ((right - left + 4) % 4 === 2) ? 0.99 : 0.50;
        } else if (left !== -1) {
          chosenToken = (left + 1) % 4;
          conf = 0.90;
        } else if (right !== -1) {
          chosenToken = (right - 1 + 4) % 4;
          conf = 0.90;
        } else {
          // Isolated island: genuine phase ambiguity across {0, 1, 2, 3}
          chosenToken = Math.floor(rng() * 4);
          conf = 0.25;
        }

        current[targetIdx] = chosenToken;
        stepConfSum += conf;
      }
      stepsRun++;
      snapshots.push([...current]);
      const maskedCount = current.filter(t => t === -1).length;
      maskFractionHistory.push(maskedCount / lengthL);
      stepConfidences.push(toUnmaskCount > 0 ? stepConfSum / toUnmaskCount : 1.0);
    }
  } else {
    // Masked confident (MDLM / MaskGIT style: unmask highest-confidence neighbor-anchored positions first)
    snapshots.push([...current]);
    maskFractionHistory.push((lengthL - 1) / lengthL);
    stepConfidences.push(1.0);

    const tokensPerStep = Math.max(1, Math.ceil((lengthL - 1) / unmaskSteps));
    let stepsRun = 0;

    while (current.includes(-1) && stepsRun < unmaskSteps) {
      const confidences: { idx: number; token: number; conf: number }[] = [];
      for (let i = 0; i < lengthL; i++) {
        if (current[i] === -1) {
          const left = i > 0 ? current[i - 1] : -1;
          const right = i < lengthL - 1 ? current[i + 1] : -1;

          let token = 0;
          let conf = 0.25;
          if (left !== -1 && right !== -1) {
            token = (left + 1) % 4;
            conf = ((right - left + 4) % 4 === 2) ? 0.99 : 0.50;
          } else if (left !== -1) {
            token = (left + 1) % 4;
            conf = 0.92;
          } else if (right !== -1) {
            token = (right - 1 + 4) % 4;
            conf = 0.92;
          } else {
            token = Math.floor(rng() * 4);
            conf = 0.25;
          }
          confidences.push({ idx: i, token, conf });
        }
      }

      // Sort by confidence descending (tie-break left-to-right for deterministic propagation)
      confidences.sort((a, b) => (b.conf !== a.conf ? b.conf - a.conf : a.idx - b.idx));
      const toUnmask = confidences.slice(0, tokensPerStep);
      let stepConfSum = 0;
      for (const item of toUnmask) {
        current[item.idx] = item.token;
        stepConfSum += item.conf;
      }

      stepsRun++;
      snapshots.push([...current]);
      const maskedCount = current.filter(t => t === -1).length;
      maskFractionHistory.push(maskedCount / lengthL);
      stepConfidences.push(toUnmask.length > 0 ? stepConfSum / toUnmask.length : 1.0);
    }
  }

  const finalTokens = snapshots[snapshots.length - 1];
  const grammarValidity = computeValidity(finalTokens);

  return {
    snapshots,
    stepConfidences,
    grammarValidity,
    nfeStepsUsed: snapshots.length - 1,
    maskFractionHistory
  };
}

export interface VqCodebookResult {
  quantizationMse: number;
  commitmentLoss: number;
  activeCodes: number;
  perplexity: number;
  codebook: Vec2[];
  assignments: number[];
  latents: Vec2[];
  perplexityHistory: number[];
}

export function computeVqCodebook(params?: {
  commitmentBeta?: number;
  useEma?: boolean;
  deadReset?: boolean;
  steps?: number;
  seed?: number;
}): VqCodebookResult {
  const beta = params?.commitmentBeta ?? 0.25;
  const useEma = params?.useEma ?? false;
  const deadReset = params?.deadReset ?? false;
  const steps = Math.max(1, Math.min(50, Math.round(params?.steps ?? 20)));
  const seed = params?.seed ?? 123;

  const rng = createSeededRng(seed);
  const N = 60;
  const K = 8;

  // Generate 60 latents clustered around 3 true modes
  const modeCenters: Vec2[] = [[-1.4, -0.8], [0.0, 1.3], [1.4, -0.6]];
  const latents: Vec2[] = [];
  for (let i = 0; i < N; i++) {
    const mode = modeCenters[i % 3];
    latents.push([
      mode[0] + seededNormal(rng) * 0.25,
      mode[1] + seededNormal(rng) * 0.25
    ]);
  }

  // Initialize codebook poorly in the bottom-left corner [-3.0, -3.0] so naive VQ suffers dead-code collapse
  const codebook: Vec2[] = [];
  for (let k = 0; k < K; k++) {
    codebook.push([-2.8 + k * 0.05, -2.8 + k * 0.05]);
  }

  // EMA tracking state
  const clusterCounts = Array(K).fill(0);
  const clusterSums: Vec2[] = Array.from({ length: K }, () => [0, 0]);
  const decay = 0.85;

  let assignments: number[] = Array(N).fill(0);
  let quantizationMse = 0;
  let commitmentLoss = 0;
  let activeCodes = 0;
  let perplexity = 1.0;
  const perplexityHistory: number[] = [];

  for (let step = 0; step <= steps; step++) {
    clusterCounts.fill(0);
    for (let k = 0; k < K; k++) {
      clusterSums[k] = [0, 0];
    }

    let totalMse = 0;
    let totalCommitment = 0;
    const newAssignments: number[] = [];
    const counts = Array(K).fill(0);

    for (let i = 0; i < N; i++) {
      const z = latents[i];
      let bestDist = Infinity;
      let bestK = 0;
      for (let k = 0; k < K; k++) {
        const cb = codebook[k];
        const dist = (z[0] - cb[0]) ** 2 + (z[1] - cb[1]) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          bestK = k;
        }
      }
      newAssignments.push(bestK);
      counts[bestK]++;
      totalMse += bestDist;
      
      const cb = codebook[bestK];
      const commit = (z[0] - cb[0]) ** 2 + (z[1] - cb[1]) ** 2;
      totalCommitment += beta * commit;

      clusterCounts[bestK]++;
      clusterSums[bestK][0] += z[0];
      clusterSums[bestK][1] += z[1];

      if (!useEma) {
        // Gradient step pulling nearest codeword toward latent with learning rate 0.08
        const lr = 0.08;
        codebook[bestK][0] += lr * (z[0] - codebook[bestK][0]);
        codebook[bestK][1] += lr * (z[1] - codebook[bestK][1]);
      }
    }

    assignments = newAssignments;
    quantizationMse = totalMse / N;
    commitmentLoss = totalCommitment / N;

    if (useEma) {
      for (let k = 0; k < K; k++) {
        if (clusterCounts[k] > 0) {
          clusterSums[k][0] /= clusterCounts[k];
          clusterSums[k][1] /= clusterCounts[k];
          
          codebook[k][0] = decay * codebook[k][0] + (1 - decay) * clusterSums[k][0];
          codebook[k][1] = decay * codebook[k][1] + (1 - decay) * clusterSums[k][1];
        } else if (deadReset) {
          // Revive dead code with jittered active latent point
          const randLatent = latents[Math.floor(rng() * N)];
          codebook[k] = [randLatent[0] + seededNormal(rng) * 0.1, randLatent[1] + seededNormal(rng) * 0.1];
        }
      }
    } else if (deadReset) {
      // Check for dead codes and reset them
      for (let k = 0; k < K; k++) {
        if (counts[k] === 0) {
          const randLatent = latents[Math.floor(rng() * N)];
          codebook[k] = [randLatent[0] + seededNormal(rng) * 0.1, randLatent[1] + seededNormal(rng) * 0.1];
        }
      }
    }

    // Compute perplexity = exp(-sum p_k ln p_k)
    let entropy = 0;
    activeCodes = 0;
    for (let k = 0; k < K; k++) {
      if (counts[k] > 0) {
        activeCodes++;
        const pk = counts[k] / N;
        entropy -= pk * Math.log(pk);
      }
    }
    perplexity = Math.exp(entropy);
    perplexityHistory.push(perplexity);
  }

  return {
    quantizationMse,
    commitmentLoss,
    activeCodes,
    perplexity,
    codebook,
    assignments,
    latents,
    perplexityHistory
  };
}

// ============================================================================
// D.5: Gumbel-Softmax & Subset Sampling
// ============================================================================

export type Vec3 = [number, number, number];

export interface GumbelSimplexResult {
  simplexSamples: Vec3[];
  hardArgmaxCounts: [number, number, number];
  softmaxMean: Vec3;
  reinforceGradVar: number;
  gumbelGradVar: number;
  reinforceGradMean: Vec3;
  gumbelGradMean: Vec3;
  exactGrad: Vec3;
}

export function computeGumbelSimplex(params?: {
  logits?: Vec3;
  tau?: number;
  numSamples?: number;
  seed?: number;
}): GumbelSimplexResult {
  const logits: Vec3 = params?.logits ?? [1.2, 0.4, -0.8];
  const tau = Math.max(0.01, params?.tau ?? 1.0);
  const numSamples = Math.max(20, Math.min(200, Math.round(params?.numSamples ?? 60)));
  const seed = params?.seed ?? 456;

  const rng = createSeededRng(seed);
  const simplexSamples: Vec3[] = [];
  const hardArgmaxCounts: [number, number, number] = [0, 0, 0];
  const softmaxSum: Vec3 = [0, 0, 0];

  // Reward vector r = [1, 0, -1] for discrete expectation E_{z~Cat(theta)}[z . r]
  const reward: Vec3 = [1, 0, -1];
  const reinforceGrads: Vec3[] = [];
  const gumbelGrads: Vec3[] = [];

  // Exact gradient via categorical probabilities
  const maxL = Math.max(...logits);
  const expL = logits.map(l => Math.exp(l - maxL));
  const sumExp = expL.reduce((a, b) => a + b, 0);
  const theta = expL.map(e => e / sumExp) as Vec3;
  
  // d/d_logits ( sum theta_i * r_i )
  const exactGrad: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    let dSum = 0;
    for (let j = 0; j < 3; j++) {
      const dTheta_j_logits_i = (i === j ? theta[j] : 0) - theta[j] * theta[i];
      dSum += dTheta_j_logits_i * reward[j];
    }
    exactGrad[i] = dSum;
  }

  for (let s = 0; s < numSamples; s++) {
    // Draw Gumbel(0,1) triples g_k = -ln(-ln(u_k))
    const g: Vec3 = [0, 0, 0];
    const u1 = Math.max(1e-6, Math.min(1 - 1e-6, rng()));
    const u2 = Math.max(1e-6, Math.min(1 - 1e-6, rng()));
    const u3 = Math.max(1e-6, Math.min(1 - 1e-6, rng()));
    g[0] = -Math.log(-Math.log(u1));
    g[1] = -Math.log(-Math.log(u2));
    g[2] = -Math.log(-Math.log(u3));

    // Gumbel-Softmax with log-sum-exp shifted
    const shifted = logits.map((l, i) => (l + g[i]) / tau);
    const maxShift = Math.max(...shifted);
    const expS = shifted.map(v => Math.exp(v - maxShift));
    const sumS = expS.reduce((a, b) => a + b, 0);
    const y: Vec3 = [expS[0] / sumS, expS[1] / sumS, expS[2] / sumS];
    simplexSamples.push(y);

    softmaxSum[0] += y[0];
    softmaxSum[1] += y[1];
    softmaxSum[2] += y[2];

    // Hard argmax count
    let maxIdx = 0;
    let maxVal = shifted[0];
    for (let i = 1; i < 3; i++) {
      if (shifted[i] > maxVal) {
        maxVal = shifted[i];
        maxIdx = i;
      }
    }
    hardArgmaxCounts[maxIdx]++;

    // Monte Carlo gradient estimates for REINFORCE vs Gumbel-Softmax
    // Sample categorical z ~ theta
    const randCat = rng();
    let cum = 0;
    let sampledCat = 0;
    for (let i = 0; i < 3; i++) {
      cum += theta[i];
      if (randCat <= cum) {
        sampledCat = i;
        break;
      }
    }
    const sampleReturn = reward[sampledCat];
    // REINFORCE grad score function: (one_hot(sampledCat) - theta) * sampleReturn
    const rGrad: Vec3 = [
      ((sampledCat === 0 ? 1 : 0) - theta[0]) * sampleReturn,
      ((sampledCat === 1 ? 1 : 0) - theta[1]) * sampleReturn,
      ((sampledCat === 2 ? 1 : 0) - theta[2]) * sampleReturn
    ];
    reinforceGrads.push(rGrad);

    // Gumbel pathwise gradient d(y . r)/d(logits) = (y / tau) * (r - y . r)
    const dotYR = y[0] * reward[0] + y[1] * reward[1] + y[2] * reward[2];
    const gGrad: Vec3 = [
      (y[0] / tau) * (reward[0] - dotYR),
      (y[1] / tau) * (reward[1] - dotYR),
      (y[2] / tau) * (reward[2] - dotYR)
    ];
    gumbelGrads.push(gGrad);
  }

  const softmaxMean: Vec3 = [
    softmaxSum[0] / numSamples,
    softmaxSum[1] / numSamples,
    softmaxSum[2] / numSamples
  ];

  // Compute variance of gradients
  const meanRGrad: Vec3 = [
    reinforceGrads.reduce((a, b) => a + b[0], 0) / numSamples,
    reinforceGrads.reduce((a, b) => a + b[1], 0) / numSamples,
    reinforceGrads.reduce((a, b) => a + b[2], 0) / numSamples
  ];
  const meanGGrad: Vec3 = [
    gumbelGrads.reduce((a, b) => a + b[0], 0) / numSamples,
    gumbelGrads.reduce((a, b) => a + b[1], 0) / numSamples,
    gumbelGrads.reduce((a, b) => a + b[2], 0) / numSamples
  ];

  let varR = 0;
  let varG = 0;
  for (let s = 0; s < numSamples; s++) {
    varR += (reinforceGrads[s][0] - meanRGrad[0]) ** 2 + (reinforceGrads[s][1] - meanRGrad[1]) ** 2 + (reinforceGrads[s][2] - meanRGrad[2]) ** 2;
    varG += (gumbelGrads[s][0] - meanGGrad[0]) ** 2 + (gumbelGrads[s][1] - meanGGrad[1]) ** 2 + (gumbelGrads[s][2] - meanGGrad[2]) ** 2;
  }

  return {
    simplexSamples,
    hardArgmaxCounts,
    softmaxMean,
    reinforceGradVar: varR / numSamples,
    gumbelGradVar: varG / numSamples,
    reinforceGradMean: meanRGrad,
    gumbelGradMean: meanGGrad,
    exactGrad
  };
}

export interface TopKSubsetResult {
  itemScores: number[];
  relaxedInclusion: number[];
  exactHardMask: number[];
}

export function computeTopKSubsetSampling(params?: {
  scores?: number[];
  kSelect?: number;
  tau?: number;
}): TopKSubsetResult {
  const itemScores = params?.scores ?? [2.2, 1.8, 1.3, 0.9, 0.3, -0.2, -0.8, -1.4];
  const N = itemScores.length;
  const kSelect = Math.max(1, Math.min(N - 1, Math.round(params?.kSelect ?? 3)));
  const tau = Math.max(0.01, params?.tau ?? 0.5);

  // Iterative relaxed Gumbel-Top-k / continuous relaxation (Xie & Ermon 2019)
  const relaxedInclusion = Array(N).fill(0);
  const currentScores = [...itemScores];

  for (let step = 0; step < kSelect; step++) {
    const maxS = Math.max(...currentScores);
    const expS = currentScores.map(s => Math.exp((s - maxS) / tau));
    const sumExp = expS.reduce((a, b) => a + b, 0);
    const probPass = expS.map(e => e / sumExp);

    for (let i = 0; i < N; i++) {
      relaxedInclusion[i] += probPass[i] * (1 - relaxedInclusion[i]);
      currentScores[i] -= 10.0 * probPass[i];
    }
  }

  const posCount = relaxedInclusion.filter((v) => v > 0).length;
  if (kSelect >= N) {
    for (let i = 0; i < N; i++) relaxedInclusion[i] = 1;
  } else if (posCount === 0) {
    for (let i = 0; i < N; i++) relaxedInclusion[i] = kSelect / N;
  } else if (posCount <= kSelect) {
    const rem = kSelect - posCount;
    const zeroCount = N - posCount;
    for (let i = 0; i < N; i++) {
      relaxedInclusion[i] = relaxedInclusion[i] > 0 ? 1 : zeroCount > 0 ? rem / zeroCount : 0;
    }
  } else {
    let lo = 0;
    let hi = 1;
    const evalSum = (alpha: number) => {
      let s = 0;
      for (let i = 0; i < N; i++) {
        const val = alpha * relaxedInclusion[i];
        s += val >= 1 ? 1 : val <= 0 ? 0 : val;
      }
      return s;
    };
    while (evalSum(hi) < kSelect && hi < 1e300) {
      lo = hi;
      hi *= 2;
    }
    for (let iter = 0; iter < 50; iter++) {
      const mid = 0.5 * (lo + hi);
      const s = evalSum(mid);
      if (Math.abs(s - kSelect) < 1e-12) {
        lo = mid;
        hi = mid;
        break;
      }
      if (s < kSelect) lo = mid;
      else hi = mid;
    }
    const alpha = 0.5 * (lo + hi);
    for (let i = 0; i < N; i++) {
      relaxedInclusion[i] = Math.max(0, Math.min(1, alpha * relaxedInclusion[i]));
    }
  }

  const indexed = itemScores.map((s, i) => ({ s, i }));
  indexed.sort((a, b) => b.s - a.s);
  const exactHardMask = Array(N).fill(0);
  for (let i = 0; i < kSelect; i++) {
    exactHardMask[indexed[i].i] = 1;
  }

  return {
    itemScores,
    relaxedInclusion,
    exactHardMask
  };
}

// ============================================================================
// D.6: Sinkhorn-Knopp Optimal Transport & Birkhoff Polytope Balancing
// ============================================================================

export interface SinkhornResult {
  P: Matrix;
  pointSetA: Vec2[];
  pointSetB: Vec2[];
  costMatrix: Matrix;
  rowError: number;
  colError: number;
  marginalErrorHistory: number[];
  entropicCost: number;
  optPerm: number[];
  optCost: number;
  costGap: number;
}

export function computeSinkhornKnopp(params?: {
  tau?: number;
  iterations?: number;
  pointSetA?: Vec2[];
  pointSetB?: Vec2[];
}): SinkhornResult {
  const tau = Math.max(0.01, params?.tau ?? 0.25);
  const iterations = Math.max(1, Math.min(50, Math.round(params?.iterations ?? 25)));
  
  const A = params?.pointSetA ?? [
    [0.0, 0.0],
    [1.0, 0.2],
    [0.2, 1.0],
    [0.9, 0.9],
    [0.5, 0.5]
  ];
  const B = params?.pointSetB ?? [
    [0.1, 0.1],
    [0.9, 0.1],
    [0.1, 0.9],
    [0.8, 0.8],
    [0.5, 0.6]
  ];
  const N = A.length;

  const C: Matrix = Array.from({ length: N }, () => Array(N).fill(0));
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      C[i][j] = (A[i][0] - B[j][0]) ** 2 + (A[i][1] - B[j][1]) ** 2;
    }
  }

  const logK: Matrix = Array.from({ length: N }, ($, i) => Array(N).fill(0).map((_, j) => -C[i][j] / tau));
  const u = Array(N).fill(0);
  const v = Array(N).fill(0);
  const marginalErrorHistory: number[] = [];

  let rowError = 1.0;
  let colError = 1.0;

  for (let iter = 0; iter < iterations; iter++) {
    for (let i = 0; i < N; i++) {
      let maxLog = -Infinity;
      for (let j = 0; j < N; j++) {
        const val = logK[i][j] + v[j];
        if (val > maxLog) maxLog = val;
      }
      let sumExp = 0;
      for (let j = 0; j < N; j++) {
        sumExp += Math.exp(logK[i][j] + v[j] - maxLog);
      }
      u[i] = -maxLog - Math.log(sumExp);
    }

    for (let j = 0; j < N; j++) {
      let maxLog = -Infinity;
      for (let i = 0; i < N; i++) {
        const val = logK[i][j] + u[i];
        if (val > maxLog) maxLog = val;
      }
      let sumExp = 0;
      for (let i = 0; i < N; i++) {
        sumExp += Math.exp(logK[i][j] + u[i] - maxLog);
      }
      v[j] = -maxLog - Math.log(sumExp);
    }

    let maxR = 0;
    let maxC = 0;
    for (let i = 0; i < N; i++) {
      let rowSum = 0;
      for (let j = 0; j < N; j++) {
        const pij = Math.exp(u[i] + logK[i][j] + v[j]);
        rowSum += pij;
      }
      maxR = Math.max(maxR, Math.abs(rowSum - 1.0));
    }
    for (let j = 0; j < N; j++) {
      let colSum = 0;
      for (let i = 0; i < N; i++) {
        const pij = Math.exp(u[i] + logK[i][j] + v[j]);
        colSum += pij;
      }
      maxC = Math.max(maxC, Math.abs(colSum - 1.0));
    }

    rowError = maxR;
    colError = maxC;
    marginalErrorHistory.push(Math.max(rowError, colError));
  }

  const P: Matrix = Array.from({ length: N }, () => Array(N).fill(0));
  let entropicCost = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      P[i][j] = Math.exp(u[i] + logK[i][j] + v[j]);
      entropicCost += P[i][j] * C[i][j];
    }
  }

  const perms: number[][] = [];
  const permute = (arr: number[], m: number) => {
    if (m === arr.length) {
      perms.push([...arr]);
      return;
    }
    for (let i = m; i < arr.length; i++) {
      [arr[m], arr[i]] = [arr[i], arr[m]];
      permute(arr, m + 1);
      [arr[m], arr[i]] = [arr[i], arr[m]];
    }
  };
  const baseIndices = Array.from({ length: N }, (_, i) => i);
  permute([...baseIndices], 0);

  let optCost = Infinity;
  let optPerm = [...baseIndices];
  for (const p of perms) {
    let cost = 0;
    for (let i = 0; i < N; i++) {
      cost += C[i][p[i]];
    }
    if (cost < optCost) {
      optCost = cost;
      optPerm = p;
    }
  }

  const costGap = Math.max(0, entropicCost - optCost);

  return {
    P,
    pointSetA: A,
    pointSetB: B,
    costMatrix: C,
    rowError,
    colError,
    marginalErrorHistory,
    entropicCost,
    optPerm,
    optCost,
    costGap
  };
}

// ============================================================================
// D.7: NRI Discrete Graph Sampling (DL2/sampling/graphs.ipynb)
// ============================================================================

export interface NriDiscreteGraphResult {
  params: {
    temperature: number;
    klSparsityWeight: number;
    numRolloutSteps: number;
    noiseLevel: number;
    seed: number;
  };
  trueAdj: Matrix;
  edgeLogits: Matrix;
  edgeProbs: Matrix;
  sampledAdj: Matrix;
  trueTraj: Vec2[][];
  predTraj: Vec2[][];
  rolloutMse: number;
  edgeF1: number;
  sparsityPct: number;
  klLoss: number;
  fullyConnectedMse: number;
}

function solveLinear6x6(A: number[][], b: number[]): number[] {
  const n = 6;
  const M = A.map((row, r) => [...row, b[r]]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const diag = Math.abs(M[col][col]) > 1e-12 ? M[col][col] : 1e-12;
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }
  const x = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r][c] * x[c];
    }
    x[r] = sum / (Math.abs(M[r][r]) > 1e-12 ? M[r][r] : 1e-12);
  }
  return x;
}

export function computeNriDiscreteGraphSampling(params?: {
  temperature?: number;
  klSparsityWeight?: number;
  numRolloutSteps?: number;
  noiseLevel?: number;
  seed?: number;
}): NriDiscreteGraphResult {
  const temperature = Math.max(0.05, Math.min(5.0, params?.temperature ?? 0.5));
  const klSparsityWeight = Math.max(0.0, Math.min(2.0, params?.klSparsityWeight ?? 0.15));
  const numRolloutSteps = Math.max(10, Math.min(80, Math.round(params?.numRolloutSteps ?? 30)));
  const noiseLevel = Math.max(0.0, Math.min(1.0, params?.noiseLevel ?? 0.05));
  const seed = params?.seed ?? 42;

  const rng = createSeededRng(seed);
  const N = 4;
  const kSpring = 1.6;
  const restLen = 0.85;
  const dt = 0.05;

  // Ground-truth 4-particle chain adjacency A*: (0,1), (1,2), (2,3)
  const trueAdj: Matrix = [
    [0, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 1, 0]
  ];

  const fullyConnectedAdj: Matrix = [
    [0, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [1, 1, 1, 0]
  ];

  const pairs: [number, number][] = [
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 2],
    [1, 3],
    [2, 3]
  ];

  const springForce = (xi: Vec2, xj: Vec2): Vec2 => {
    const dx = xj[0] - xi[0];
    const dy = xj[1] - xi[1];
    const dist = Math.hypot(dx, dy);
    if (dist < 1e-8) return [0, 0];
    const fMag = (kSpring * (dist - restLen)) / dist;
    return [fMag * dx, fMag * dy];
  };

  const basePos: Vec2[] = [
    [-1.1, -0.35],
    [-0.35, 0.45],
    [0.4, -0.4],
    [1.15, 0.35]
  ];
  const baseVel: Vec2[] = [
    [0.25, 0.55],
    [-0.35, 0.25],
    [0.4, -0.3],
    [-0.25, -0.5]
  ];

  const initPos: Vec2[] = basePos.map((p) => [
    p[0] + 0.04 * seededNormal(rng),
    p[1] + 0.04 * seededNormal(rng)
  ]);
  const initVel: Vec2[] = baseVel.map((v) => [
    v[0] + 0.04 * seededNormal(rng),
    v[1] + 0.04 * seededNormal(rng)
  ]);

  const simulateRollout = (
    startPos: Vec2[],
    startVel: Vec2[],
    adj: Matrix,
    steps: number
  ): { posHist: Vec2[][]; velHist: Vec2[][] } => {
    const pos: Vec2[] = startPos.map((p) => [p[0], p[1]]);
    const vel: Vec2[] = startVel.map((v) => [v[0], v[1]]);
    const posHist: Vec2[][] = [pos.map((p) => [p[0], p[1]])];
    const velHist: Vec2[][] = [vel.map((v) => [v[0], v[1]])];

    for (let t = 0; t < steps; t++) {
      for (let i = 0; i < N; i++) {
        let fx = 0;
        let fy = 0;
        for (let j = 0; j < N; j++) {
          if (i !== j && adj[i][j] > 0) {
            const [fijx, fijy] = springForce(pos[i], pos[j]);
            fx += adj[i][j] * fijx;
            fy += adj[i][j] * fijy;
          }
        }
        vel[i][0] += dt * fx;
        vel[i][1] += dt * fy;
      }
      for (let i = 0; i < N; i++) {
        pos[i][0] += dt * vel[i][0];
        pos[i][1] += dt * vel[i][1];
      }
      posHist.push(pos.map((p) => [p[0], p[1]]));
      velHist.push(vel.map((v) => [v[0], v[1]]));
    }
    return { posHist, velHist };
  };

  // Observe an initial trajectory window to infer pairwise interaction logits
  const obsSteps = 24;
  const obsRollout = simulateRollout(initPos, initVel, trueAdj, obsSteps);
  const obsPos = obsRollout.posHist.map((step) =>
    step.map((p): Vec2 => [
      p[0] + 0.02 * noiseLevel * seededNormal(rng),
      p[1] + 0.02 * noiseLevel * seededNormal(rng)
    ])
  );
  const obsVel = obsRollout.velHist.map((step) =>
    step.map((v): Vec2 => [
      v[0] + 0.05 * noiseLevel * seededNormal(rng),
      v[1] + 0.05 * noiseLevel * seededNormal(rng)
    ])
  );

  // Encoder: estimate edge coupling weights via regularized normal equations over trajectory forces
  const G: number[][] = Array.from({ length: 6 }, () => Array(6).fill(0));
  const b: number[] = Array(6).fill(0);
  const ridge = 0.04 + 4.0 * noiseLevel * noiseLevel;

  for (let t = 0; t < obsSteps; t++) {
    for (let i = 0; i < N; i++) {
      const ax = (obsVel[t + 1][i][0] - obsVel[t][i][0]) / dt;
      const ay = (obsVel[t + 1][i][1] - obsVel[t][i][1]) / dt;

      const phiX = Array(6).fill(0);
      const phiY = Array(6).fill(0);
      for (let e = 0; e < 6; e++) {
        const [u, v] = pairs[e];
        if (u === i) {
          const [fx, fy] = springForce(obsPos[t][u], obsPos[t][v]);
          phiX[e] = fx;
          phiY[e] = fy;
        } else if (v === i) {
          const [fx, fy] = springForce(obsPos[t][v], obsPos[t][u]);
          phiX[e] = fx;
          phiY[e] = fy;
        }
      }

      for (let e1 = 0; e1 < 6; e1++) {
        b[e1] += phiX[e1] * ax + phiY[e1] * ay;
        for (let e2 = 0; e2 < 6; e2++) {
          G[e1][e2] += phiX[e1] * phiX[e2] + phiY[e1] * phiY[e2];
        }
      }
    }
  }
  for (let e = 0; e < 6; e++) {
    G[e][e] += ridge;
  }
  const inferredWeights = solveLinear6x6(G, b);

  const edgeLogits: Matrix = Array.from({ length: N }, () => Array(N).fill(0));
  const edgeProbs: Matrix = Array.from({ length: N }, () => Array(N).fill(0));
  const sampledAdj: Matrix = Array.from({ length: N }, () => Array(N).fill(0));

  const logitGain = 7.5 / (1.0 + 3.0 * noiseLevel);
  const sparsePriorProb = 0.15;
  let klSum = 0;
  let sampledMassSum = 0;

  const sigmoid = (z: number): number => {
    if (z >= 0) {
      const ez = Math.exp(-z);
      return 1 / (1 + ez);
    }
    const ez = Math.exp(z);
    return ez / (1 + ez);
  };

  for (let e = 0; e < 6; e++) {
    const [u, v] = pairs[e];
    const rawLogit = logitGain * (inferredWeights[e] - 0.5);
    const shiftedLogit = rawLogit - klSparsityWeight * 2.4;
    const prob = sigmoid(shiftedLogit);

    edgeLogits[u][v] = shiftedLogit;
    edgeLogits[v][u] = shiftedLogit;
    edgeProbs[u][v] = prob;
    edgeProbs[v][u] = prob;

    const qClamped = Math.max(1e-6, Math.min(1 - 1e-6, prob));
    klSum +=
      qClamped * Math.log(qClamped / sparsePriorProb) +
      (1 - qClamped) * Math.log((1 - qClamped) / (1 - sparsePriorProb));

    // Binary Gumbel-Softmax (Concrete) edge sample
    const u0 = Math.max(1e-6, Math.min(1 - 1e-6, rng()));
    const u1 = Math.max(1e-6, Math.min(1 - 1e-6, rng()));
    const g0 = -Math.log(-Math.log(u0));
    const g1 = -Math.log(-Math.log(u1));
    const sampleVal = sigmoid((shiftedLogit + g1 - g0) / temperature);

    sampledAdj[u][v] = sampleVal;
    sampledAdj[v][u] = sampleVal;
    sampledMassSum += sampleVal;
  }

  const klLoss = klSum / 6;
  const sparsityPct = (sampledMassSum / 6) * 100;

  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (let e = 0; e < 6; e++) {
    const [u, v] = pairs[e];
    const pred = sampledAdj[u][v] >= 0.5 ? 1 : 0;
    const truth = trueAdj[u][v];
    if (pred === 1 && truth === 1) tp++;
    else if (pred === 1 && truth === 0) fp++;
    else if (pred === 0 && truth === 1) fn++;
  }
  const denomF1 = 2 * tp + fp + fn;
  const edgeF1 = denomF1 > 0 ? (2 * tp) / denomF1 : 1.0;

  const trueSim = simulateRollout(initPos, initVel, trueAdj, numRolloutSteps);
  const predSim = simulateRollout(initPos, initVel, sampledAdj, numRolloutSteps);
  const fcSim = simulateRollout(initPos, initVel, fullyConnectedAdj, numRolloutSteps);

  const toParticleTraj = (posHist: Vec2[][]): Vec2[][] => {
    const out: Vec2[][] = Array.from({ length: N }, () => []);
    for (let t = 0; t < posHist.length; t++) {
      for (let i = 0; i < N; i++) {
        out[i].push([posHist[t][i][0], posHist[t][i][1]]);
      }
    }
    return out;
  };

  const computeTrajMse = (posA: Vec2[][], posB: Vec2[][]): number => {
    let sqErr = 0;
    let count = 0;
    for (let t = 1; t < posA.length; t++) {
      for (let i = 0; i < N; i++) {
        const dx = posA[t][i][0] - posB[t][i][0];
        const dy = posA[t][i][1] - posB[t][i][1];
        sqErr += dx * dx + dy * dy;
        count += 2;
      }
    }
    return count > 0 ? sqErr / count : 0;
  };

  const trueTraj = toParticleTraj(trueSim.posHist);
  const predTraj = toParticleTraj(predSim.posHist);
  const rolloutMse = computeTrajMse(predSim.posHist, trueSim.posHist);
  const fullyConnectedMse = computeTrajMse(fcSim.posHist, trueSim.posHist);

  return {
    params: { temperature, klSparsityWeight, numRolloutSteps, noiseLevel, seed },
    trueAdj,
    edgeLogits,
    edgeProbs,
    sampledAdj,
    trueTraj,
    predTraj,
    rolloutMse,
    edgeF1,
    sparsityPct,
    klLoss,
    fullyConnectedMse
  };
}
