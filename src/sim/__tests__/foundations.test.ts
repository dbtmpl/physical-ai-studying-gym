import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { FOUNDATIONS_LABS } from "../../labs/foundations";
import {
  computeAdjointScaling,
  computeKernelEss,
  driftGaussianScore,
  evaluateFlowMatching,
  evaluateWeightedConformal,
  generateCalibrationCloud,
  solveAdjointChain,
  solveConservationField,
  solveExactOptimalAssignment,
  windingAroundPolygon
} from "../foundations";

const ALLOWED_CITE_KEYS = new Set(Object.keys(CITATIONS));

describe("Section 0 Foundations — Conservation & Leray Projection (Lab 0.1)", () => {
  it("reduces L2 divergence by >95% under full Leray projection", () => {
    const res = solveConservationField({
      srcX: 0.35,
      srcY: 0.4,
      srcStrength: 1.6,
      vorX: 0.65,
      vorY: 0.35,
      vorStrength: 1.4,
      crossflow: 0.2,
      projFrac: 1.0,
      probeX: 0.35,
      probeY: 0.4,
      probeR: 0.14
    });

    expect(res.divNormBefore).toBeGreaterThan(0.5);
    expect(res.divReductionPct).toBeGreaterThan(95);
    expect(res.divNormAfter).toBeLessThan(res.divNormBefore * 0.05);
    // Loop flux enclosing the projected source should drop near zero
    expect(Math.abs(res.loopFlux)).toBeLessThan(0.05);

    // Exact Pythagorean Helmholtz-Hodge split: ||u*||^2 = ||u_sol||^2 + ||grad p||^2
    expect(res.energyOrthogonalityErr).toBeLessThan(1e-10);
    expect(res.energyStar).toBeCloseTo(res.energySol + res.energyGradP, 10);

    // Exact cell-corner discrete curl of discrete gradient === 0 to machine precision
    expect(res.curlGradPMax).toBeLessThan(1e-12);

    // Collocated central difference (p[i+1]-p[i-1])/(2h) misses (-1)^(i+j) checkerboard while MAC sees it
    expect(res.collocatedCheckerboardGradNorm).toBeLessThan(1e-12);
    expect(res.macCheckerboardGradNorm).toBeGreaterThan(1.0);
  });

  it("computes exact 2D winding number 1 inside and 0 outside a polygon", () => {
    const square = [
      { x: 0.2, y: 0.2 },
      { x: 0.6, y: 0.2 },
      { x: 0.6, y: 0.6 },
      { x: 0.2, y: 0.6 }
    ];
    expect(windingAroundPolygon(0.4, 0.4, square)).toBeCloseTo(1, 6);
    expect(windingAroundPolygon(0.05, 0.05, square)).toBeCloseTo(0, 6);
    expect(windingAroundPolygon(0.9, 0.4, square)).toBeCloseTo(0, 6);
  });
});

describe("Section 0 Foundations — Flow Matching vs MSE (Lab 0.2)", () => {
  it("routes Flow Matching particles to both modes with lower obstacle collision than MSE", () => {
    const base = {
      tau: 0.7,
      nfe: 12,
      modeSep: 1.28,
      modeSigma: 0.12,
      sdeNoise: 0.12,
      obsX: 0.0,
      obsY: 0.0,
      obsR: 0.26,
      x0X: -0.95,
      x0Y: 0.0,
      modeAX: 0.78,
      modeAY: -0.64,
      modeBX: 0.78,
      modeBY: 0.64
    };

    const mseRes = evaluateFlowMatching({ ...base, mode: "mse" }, 18);
    const flowRes = evaluateFlowMatching({ ...base, mode: "flow", coupling: "ot" }, 18);
    const indepRes = evaluateFlowMatching({ ...base, mode: "flow", coupling: "independent" }, 18);
    const driftRes = evaluateFlowMatching({ ...base, mode: "meanflow", nfe: 1 }, 18);

    expect(mseRes.collisionRatePct).toBeGreaterThan(80);
    expect(mseRes.modeCoveragePct).toBe(0);
    expect(flowRes.collisionRatePct).toBeLessThan(mseRes.collisionRatePct);
    expect(flowRes.collisionRatePct).toBeLessThan(15);
    expect(flowRes.modeCoveragePct).toBe(100);
    expect(flowRes.endpointError).toBeLessThan(mseRes.endpointError);

    // OT Mini-Batch assignment slashes chord crossings and minimizes W2^2 transport cost vs Independent
    expect(flowRes.couplingCrossingCount).toBeLessThan(indepRes.couplingCrossingCount * 0.4);
    expect(indepRes.couplingCrossingCount).toBeGreaterThan(40);
    expect(flowRes.crossingCount).toBeLessThan(indepRes.crossingCount);
    expect(flowRes.transportCost).toBeLessThan(indepRes.transportCost);

    // 1-step Gaussian-Parzen Drifting reaches both modes cleanly
    expect(driftRes.modeCoveragePct).toBe(100);
    expect(driftRes.collisionRatePct).toBeLessThan(20);
    expect(driftRes.intraModeSpread).toBeGreaterThan(0.01);

    // Exact Gaussian-Parzen Drifting formula parity & kernel ESS B_eff(sigma)
    const x = [{ x: 0.0, y: 0.0 }];
    const yPos = [{ x: 1.0, y: 0.0 }, { x: 0.0, y: 1.0 }];
    const yNeg = [{ x: 0.0, y: 0.0 }];
    const v = driftGaussianScore(x, yPos, yNeg, 0.5, false);
    expect(v[0].x).toBeCloseTo(0.5, 6);
    expect(v[0].y).toBeCloseTo(0.5, 6);

    const { rhoSigma, bEff } = computeKernelEss(18, 0.5, 2);
    expect(rhoSigma).toBeCloseTo(Math.tanh(4), 10);
    expect(bEff).toBeCloseTo(18 / Math.pow(1 + rhoSigma * rhoSigma, 2), 10);

    // Exact optimal assignment sanity check
    const perm = solveExactOptimalAssignment(
      [{ x: 0, y: 1 }, { x: 0, y: -1 }],
      [{ x: 1, y: -1 }, { x: 1, y: 1 }]
    );
    expect(perm).toEqual([1, 0]);
  });
});

describe("Section 0 Foundations — Adjoint Gradients & Weighted Conformal (Lab 0.3)", () => {
  it("matches Finite Differences to < 1e-4 and scales in O(1) solves", () => {
    const res = solveAdjointChain(undefined, 4, 1.45);
    expect(res.maxGradError).toBeLessThan(1e-4);
    for (let i = 0; i < res.nNodes; i++) {
      expect(Math.abs(res.gradAdjoint[i] - res.gradFD[i])).toBeLessThan(1e-4);
    }
    const scaling = computeAdjointScaling(1024, 200);
    expect(scaling.adjointSolves).toBe(2);
    expect(scaling.fdSolves).toBe(1025);

    // Revolve binomial checkpointing scales in O(log2 T) memory vs O(T) AD tape
    const scSmall = computeAdjointScaling(512, 32);
    const scLarge = computeAdjointScaling(512, 500);
    expect(scLarge.revolveSnapshots).toBe(Math.ceil(Math.log2(500)));
    expect(scLarge.adjointVramMB).toBeLessThan(scLarge.adTapeVramMB * 0.12);
    expect(scLarge.adjointVramMB - scSmall.adjointVramMB).toBeLessThan(5);
  });

  it("yields ESS = N at zero shift, matches split quantile, and returns +Infinity abstention under severe shift", () => {
    const cloud = generateCalibrationCloud(120);
    const shifts = [0, 0.2, 0.4, 0.6, 0.85, 1.1];
    const essValues = shifts.map((s) => {
      const r = evaluateWeightedConformal(cloud, s * 0.92, s * 0.39, 0.1, 0.35);
      return r;
    });

    expect(essValues[0].ess).toBeCloseTo(120, 6);
    expect(essValues[0].fallbackTriggered).toBe(false);
    // Zero shift: w_i = w_test = 1 => exact parity with splitConformalQuantile
    expect(essValues[0].weightedQuantile).toBeCloseTo(essValues[0].splitQuantile, 10);

    for (let i = 1; i < essValues.length; i++) {
      expect(essValues[i].ess).toBeLessThan(essValues[i - 1].ess);
    }
    expect(essValues[essValues.length - 1].ess).toBeLessThan(30);
    expect(essValues[essValues.length - 1].fallbackTriggered).toBe(true);
    // Severe covariate shift where p_inf > alpha must return Infinity (+inf ABSTAIN)
    expect(essValues[essValues.length - 1].testMassProb).toBeGreaterThan(0.1);
    expect(essValues[essValues.length - 1].weightedQuantile).toBe(Infinity);
  });
});

describe("Section 0 Labs — KaTeX LaTeX & Citation Integrity", () => {
  it("compiles all inline/display LaTeX with throwOnError: true and uses only allowed cite keys", () => {
    expect(FOUNDATIONS_LABS).toHaveLength(12);

    for (const lab of FOUNDATIONS_LABS) {
      for (const k of lab.landmarkPapers) {
        expect(ALLOWED_CITE_KEYS.has(k)).toBe(true);
      }

      for (const step of lab.steps) {
        for (const k of extractCiteKeys(step.body)) {
          expect(ALLOWED_CITE_KEYS.has(k)).toBe(true);
        }
        for (const blk of extractMathBlocks(step.body)) {
          expect(() =>
            katex.renderToString(blk.tex, {
              displayMode: blk.display,
              throwOnError: true
            })
          ).not.toThrow();
        }
      }

      for (const item of lab.diveDeeper) {
        for (const k of item.citations ?? []) {
          expect(ALLOWED_CITE_KEYS.has(k)).toBe(true);
        }
        for (const k of extractCiteKeys(item.markdown)) {
          expect(ALLOWED_CITE_KEYS.has(k)).toBe(true);
        }
        for (const blk of extractMathBlocks(item.markdown)) {
          expect(() =>
            katex.renderToString(blk.tex, {
              displayMode: blk.display,
              throwOnError: true
            })
          ).not.toThrow();
        }
        if (item.formula) {
          expect(() =>
            katex.renderToString(item.formula!, {
              displayMode: true,
              throwOnError: true
            })
          ).not.toThrow();
        }
      }
    }
  });
});
