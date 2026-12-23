import { describe, it, expect } from "vitest";
import {
  computeGroupSteerableConv,
  computeGnnOversmoothingAndWl,
  computeHyperbolicPoincare,
  rot90
} from "../geomDynamicalCore";

describe("Geometric & Dynamical Core Simulation Kernels (Wave 5A, Labs G.1..G.3)", () => {
  it("G.1 computeGroupSteerableConv verifies C4 steerability and circular harmonics", () => {
    const resRot1 = computeGroupSteerableConv({ rotIdx: 1, irrepM: 1, steerTheta: Math.PI / 4 });

    // groupEquivError must be < 1e-12
    expect(resRot1.groupEquivError).toBeLessThan(1e-12);

    // planarEquivError for rotIdx = 1 must be > 0.25 (asymmetric Sobel-x on L-motif)
    expect(resRot1.planarEquivError).toBeGreaterThan(0.25);

    // steerError between direct rotation and irrep combo must be < 1e-12
    expect(resRot1.steerError).toBeLessThan(1e-12);

    // Test different rotIdx values
    const resRot2 = computeGroupSteerableConv({ rotIdx: 2, irrepM: 2, steerTheta: Math.PI / 3 });
    expect(resRot2.groupEquivError).toBeLessThan(1e-12);
    expect(resRot2.steerError).toBeLessThan(1e-12);
  });

  it("G.2 computeGnnOversmoothingAndWl verifies Dirichlet energy decay, WL coloring, and Fiedler values", () => {
    // Standard GCN without residual (alpha = 0)
    const resGcn = computeGnnOversmoothingAndWl({
      aggregation: "gcn",
      depthL: 16,
      residualAlpha: 0.0
    });

    const initEnergy = resGcn.dirichletHistory[0];
    const finalEnergy = resGcn.dirichletHistory[16];
    // dirichletHistory[16] < dirichletHistory[0] * 0.25
    expect(finalEnergy).toBeLessThan(initEnergy * 0.25);

    // WL test: C6 and 2xC3 produce identical 1-WL histograms (wlDistinguishes === false)
    expect(resGcn.wlDistinguishes).toBe(false);

    // Fiedler values
    expect(resGcn.fiedlerC6).toBeCloseTo(1.0, 5);
    expect(resGcn.fiedler2C3).toBeCloseTo(0.0, 5);

    // Cycle augmented distinguishes
    expect(resGcn.cycleAugmentedDistinguishes).toBe(true);

    // Residual retention test (alpha = 0.5)
    const resResidual = computeGnnOversmoothingAndWl({
      aggregation: "gcn",
      depthL: 16,
      residualAlpha: 0.5
    });
    // Energy decays much slower with residual
    expect(resResidual.dirichletHistory[16]).toBeGreaterThan(resGcn.dirichletHistory[16]);
  });

  it("G.3 computeHyperbolicPoincare verifies Lorentz hyperboloid, tree distortion, and Euclidean limit", () => {
    const resHyp = computeHyperbolicPoincare({
      curvatureK: -1.0,
      p1: [0.45, 0.35],
      p2: [-0.5, 0.4]
    });

    // Minkowski check < 1e-10
    expect(resHyp.minkowskiCheck).toBeLessThan(1e-10);

    // hypDistortion < eucDistortion at curvatureK = -1.0
    expect(resHyp.hypDistortion).toBeLessThan(resHyp.eucDistortion);

    // Test curvatureK = -2.5
    const resHypDeep = computeHyperbolicPoincare({
      curvatureK: -2.5,
      p1: [0.4, 0.3],
      p2: [-0.4, 0.3]
    });
    expect(resHypDeep.minkowskiCheck).toBeLessThan(1e-10);
    expect(resHypDeep.hypDistortion).toBeLessThan(resHypDeep.eucDistortion);

    // Euclidean limit as c -> 0.02
    const resLimit = computeHyperbolicPoincare({
      curvatureK: -0.02,
      p1: [0.2, 0.2],
      p2: [-0.2, -0.2]
    });
    expect(resLimit.minkowskiCheck).toBeLessThan(1e-10);
  });
});
