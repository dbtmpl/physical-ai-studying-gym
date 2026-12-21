import { describe, expect, it } from "vitest";
import { PILLAR2_LABS } from "../../labs/pillar2";
import type { SafeRect } from "../../types/lab";
import {
  DEFAULT_NURBS_CTRL,
  DEFAULT_NURBS_WEIGHTS,
  bsplineBasisAll,
  buildBrepLoop,
  computeSurrogateR2,
  evalRbfCorrectedSurrogate,
  evalRationalNurbs,
  evaluateBracketGroup,
  generateAirfoilProfile,
  generalizedWindingNumber,
  gradientCosine,
  hicksHenneBump,
  initGrpoSim,
  initJacobianOptSim,
  naiveClosestNormalSign,
  naiveRayCastInside,
  stepGrpoPolicy,
  stepJacobianOpt,
  trueObjective,
  type Vec2
} from "../cadInverse";

/** 2D cross product (b - a) x (c - a) */
function cross2(a: Vec2, b: Vec2, c: Vec2): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

/** Monotone chain convex hull in 2D */
function convexHull(pts: Vec2[]): Vec2[] {
  const sorted = [...pts].sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  const lower: Vec2[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Vec2[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

function pointInConvexPoly(p: Vec2, hull: Vec2[], eps = 1e-6): boolean {
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    if (cross2(a, b, p) < -eps) return false;
  }
  return true;
}

describe("Lab 2.1 — Rational NURBS & Generalized Winding Numbers", () => {
  it("B-spline basis forms a non-negative partition of unity and NURBS stays inside control polygon convex hull", () => {
    const hull = convexHull(DEFAULT_NURBS_CTRL);
    const extremeWeights = [0.2, 4.8, 0.4, 3.5, 0.7, 2.5];

    for (let i = 0; i <= 40; i++) {
      const u = i / 40;
      const basis = bsplineBasisAll(u, DEFAULT_NURBS_CTRL.length, 3);
      const sum = basis.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1, 6);
      basis.forEach((b) => expect(b).toBeGreaterThanOrEqual(-1e-9));

      const res = evalRationalNurbs(u, DEFAULT_NURBS_CTRL, extremeWeights, 3);
      const rSum = res.rationalBasis.reduce((a, b) => a + b, 0);
      expect(rSum).toBeCloseTo(1, 6);
      expect(pointInConvexPoly(res.point, hull)).toBe(true);
    }
  });

  it("Generalized Winding Number gives ~1 inside and ~0 outside even with an open edge gap (while raycast leaks)", () => {
    const closed = buildBrepLoop(DEFAULT_NURBS_CTRL, DEFAULT_NURBS_WEIGHTS, {
      openGap: false,
      flipNormal: false
    });
    const qIn: Vec2 = { x: 0.0, y: 0.0 };
    const qOut: Vec2 = { x: 0.85, y: 0.75 };

    expect(generalizedWindingNumber(qIn, closed.segs)).toBeCloseTo(1.0, 5);
    expect(generalizedWindingNumber(qOut, closed.segs)).toBeCloseTo(0.0, 5);
    expect(naiveRayCastInside(qIn, closed.segs).inside).toBe(true);
    expect(naiveRayCastInside(qOut, closed.segs).inside).toBe(false);

    // Open a boundary gap on the right flank
    const gapped = buildBrepLoop(DEFAULT_NURBS_CTRL, DEFAULT_NURBS_WEIGHTS, {
      openGap: true,
      flipNormal: false
    });
    // Query right across from the gap along the horizontal ray
    const gapSeg = gapped.allSegs[gapped.gapSegIndex];
    const qLeak: Vec2 = { x: 0.0, y: 0.5 * (gapSeg.p0.y + gapSeg.p1.y) };

    const wLeak = generalizedWindingNumber(qLeak, gapped.segs);
    const wOut = generalizedWindingNumber(qOut, gapped.segs);
    expect(wLeak).toBeGreaterThan(0.8);
    expect(wLeak).toBeLessThan(1.05);
    expect(Math.abs(wOut)).toBeLessThan(0.08);

    // Horizontal ray-cast leaks out the open gap and wrongly classifies interior as outside!
    const rayLeak = naiveRayCastInside(qLeak, gapped.segs);
    expect(rayLeak.inside).toBe(false);
  });

  it("Closest-normal sign flips when a segment normal is inverted while GWN stays intact", () => {
    const flipped = buildBrepLoop(DEFAULT_NURBS_CTRL, DEFAULT_NURBS_WEIGHTS, {
      openGap: false,
      flipNormal: true
    });
    const fSeg = flipped.segs[flipped.flippedSegIndex];
    const midX = 0.5 * (fSeg.p0.x + fSeg.p1.x);
    const midY = 0.5 * (fSeg.p0.y + fSeg.p1.y);
    // Step slightly inward toward centroid (0, 0)
    const qNearFlipped: Vec2 = { x: midX * 0.88, y: midY * 0.88 };

    expect(generalizedWindingNumber(qNearFlipped, flipped.segs)).toBeCloseTo(1.0, 4);
    const cn = naiveClosestNormalSign(qNearFlipped, flipped.segs);
    expect(cn.flippedHit).toBe(true);
    expect(cn.inside).toBe(false);
  });
});

describe("Lab 2.2 — Adversarial Jacobians, Sobolev Alignment & TRMM", () => {
  it("Surrogate keeps R^2 > 0.95 while high-frequency ripple causes poor/negative gradient cosine alignment, restored by Sobolev weight", () => {
    const r2Noisy = computeSurrogateR2(8, 0);
    expect(r2Noisy).toBeGreaterThan(0.95);

    // Sample points in the basin and verify poor/negative cosine on noisy surrogate
    let minCos = 1;
    for (let ix = -4; ix <= 4; ix++) {
      for (let iy = -4; iy <= 4; iy++) {
        const c = gradientCosine(ix * 0.15, iy * 0.15, 8, 0);
        if (c < minCos) minCos = c;
      }
    }
    expect(minCos).toBeLessThan(0.0);

    // Sobolev / Shape-DINO Fréchet supervision restores alignment > 0.95
    for (let ix = -4; ix <= 4; ix++) {
      for (let iy = -4; iy <= 4; iy++) {
        const cSob = gradientCosine(ix * 0.15, iy * 0.15, 8, 0.95);
        expect(cSob).toBeGreaterThan(0.95);
      }
    }
  });

  it("TRMM rejects poor surrogate steps (rho < 0.2) and converges reliably compared to naive optimization", () => {
    const naive = initJacobianOptSim(8, 0, 0.22);
    const trmm = initJacobianOptSim(8, 0.55, 0.22);

    for (let i = 0; i < 18; i++) {
      stepJacobianOpt(naive, { mode: "naive", rippleFreq: 8, sobolevWeight: 0 });
      stepJacobianOpt(trmm, { mode: "trmm", rippleFreq: 8, sobolevWeight: 0.55 });
    }

    const jStart = trueObjective(-0.55, -0.42);
    const jTrmm = trueObjective(trmm.theta.x, trmm.theta.y);
    expect(jTrmm).toBeLessThan(jStart * 0.35);
    expect(jTrmm).toBeLessThan(trueObjective(naive.theta.x, naive.theta.y));
  });

  it("deforms airfoil via Hicks-Henne bumps driven by theta and grows TRMM RBF correction buffer on rejected steps", () => {
    expect(hicksHenneBump(0, 0.3)).toBe(0);
    expect(hicksHenneBump(1, 0.3)).toBe(0);
    expect(hicksHenneBump(0.28, 0.28, 3)).toBeCloseTo(1.0, 6);

    const afA = generateAirfoilProfile(-0.5, -0.3, 0, 8, 32);
    const afB = generateAirfoilProfile(0.4, 0.3, 0, 8, 32);
    // Mid-chord differs via Hicks-Henne theta deformation while leading/trailing edges stay pinned
    expect(afA.upper[0].y).toBeCloseTo(0, 8);
    expect(afB.upper[0].y).toBeCloseTo(0, 8);
    expect(afB.upper[afB.upper.length - 1].y).toBeCloseTo(afA.upper[afA.upper.length - 1].y, 10);
    expect(Math.abs(afB.upper[16].y - afA.upper[16].y)).toBeGreaterThan(0.02);

    // High-ripple TRMM with sobolevWeight=0 hits rejected steps and populates RBF buffer
    const trmmRbf = initJacobianOptSim(8, 0, 0.28);
    for (let i = 0; i < 12; i++) {
      stepJacobianOpt(trmmRbf, { mode: "trmm", rippleFreq: 8, sobolevWeight: 0 });
    }
    expect(trmmRbf.rbfCorrections.length).toBeGreaterThan(0);
    const pt = trmmRbf.rbfCorrections[0].theta;
    const corr = evalRbfCorrectedSurrogate(
      pt.x,
      pt.y,
      8,
      0,
      trmmRbf.rbfCorrections,
      trmmRbf.rbfWeights
    );
    expect(corr.value).toBeCloseTo(trueObjective(pt.x, pt.y), 2);
  });
});

describe("Lab 2.3 — Agentic B-Rep CAD & Physics-Verified GRPO", () => {
  it("GRPO advantages have mean ~ 0 and std ~ 1, and physics reward flips winner from fragile Thin-Neck to Chamfered-Rib", () => {
    const sim = initGrpoSim();
    const geomEvals = evaluateBracketGroup({
      loadMagN: 1100,
      loadAngleDeg: 75,
      pinMm: { x: 42, y: 24 },
      yieldStrengthMpa: 250,
      rewardMode: "geometry",
      policyProbs: sim.policyProbs
    });

    const advMeanGeom =
      geomEvals.reduce((acc, e) => acc + e.advantage, 0) / geomEvals.length;
    const advStdGeom = Math.sqrt(
      geomEvals.reduce((acc, e) => acc + (e.advantage - advMeanGeom) ** 2, 0) /
        geomEvals.length
    );
    expect(advMeanGeom).toBeCloseTo(0, 6);
    expect(advStdGeom).toBeCloseTo(1, 4);

    // Under geometry-only reward, Thin-Neck (o1) has highest advantage despite fracturing!
    const geomWinner = [...geomEvals].sort((a, b) => b.advantage - a.advantage)[0];
    expect(geomWinner.spec.id).toBe("o1");
    expect(geomWinner.safetyFactor).toBeLessThan(1.0);

    // Under physics-verified reward, Chamfered-Rib (o3) wins while Thin-Neck gets negative advantage
    const physEvals = evaluateBracketGroup({
      loadMagN: 1100,
      loadAngleDeg: 75,
      pinMm: { x: 42, y: 24 },
      yieldStrengthMpa: 250,
      rewardMode: "physics",
      policyProbs: sim.policyProbs
    });

    const advMeanPhys =
      physEvals.reduce((acc, e) => acc + e.advantage, 0) / physEvals.length;
    const advStdPhys = Math.sqrt(
      physEvals.reduce((acc, e) => acc + (e.advantage - advMeanPhys) ** 2, 0) /
        physEvals.length
    );
    expect(advMeanPhys).toBeCloseTo(0, 6);
    expect(advStdPhys).toBeCloseTo(1, 4);

    const physWinner = [...physEvals].sort((a, b) => b.advantage - a.advantage)[0];
    const thinNeckPhys = physEvals.find((e) => e.spec.id === "o1")!;
    expect(physWinner.spec.id).toBe("o3");
    expect(physWinner.safetyFactor).toBeGreaterThan(1.25);
    expect(thinNeckPhys.advantage).toBeLessThan(0);

    // Stepping GRPO shifts policy probability mass onto o3
    for (let k = 0; k < 6; k++) {
      const curEvals = evaluateBracketGroup({
        loadMagN: 1100,
        loadAngleDeg: 75,
        pinMm: { x: 42, y: 24 },
        yieldStrengthMpa: 250,
        rewardMode: "physics",
        policyProbs: sim.policyProbs
      });
      stepGrpoPolicy(sim, curEvals, { klBeta: 0.08, clipEps: 0.2 });
    }
    const sumProb = sim.policyProbs.reduce((a, b) => a + b, 0);
    expect(sumProb).toBeCloseTo(1, 6);
    expect(sim.policyProbs[2]).toBeGreaterThan(0.5);

    // Verify true probability ratio r_i = pi_theta / pi_old clipping at [1 - eps, 1 + eps]
    const tightClip = initGrpoSim();
    const looseClip = initGrpoSim();
    const evalsTight = evaluateBracketGroup({
      loadMagN: 1100,
      loadAngleDeg: 75,
      pinMm: { x: 42, y: 24 },
      yieldStrengthMpa: 250,
      rewardMode: "physics",
      policyProbs: tightClip.policyProbs
    });
    const evalsLoose = evaluateBracketGroup({
      loadMagN: 1100,
      loadAngleDeg: 75,
      pinMm: { x: 42, y: 24 },
      yieldStrengthMpa: 250,
      rewardMode: "physics",
      policyProbs: looseClip.policyProbs
    });
    stepGrpoPolicy(tightClip, evalsTight, { klBeta: 0.02, clipEps: 0.05 });
    stepGrpoPolicy(looseClip, evalsLoose, { klBeta: 0.02, clipEps: 0.35 });
    // With tight clipEps = 0.05, ratio r_3 is capped near 1.05, whereas clipEps = 0.35 allows much larger step
    expect(tightClip.lastRatios[2]).toBeLessThan(1.12);
    expect(looseClip.lastRatios[2]).toBeGreaterThan(tightClip.lastRatios[2] + 0.1);
  });
});

describe("PILLAR2_LABS bundle smoke test", () => {
  it("exports all 6 Pillar 2 labs with valid initSim, getHud, getHandles, and stepSim", () => {
    expect(PILLAR2_LABS).toHaveLength(6);
    expect(PILLAR2_LABS.map((l) => l.slug)).toEqual([
      "brep-nurbs-winding",
      "adversarial-jacobians-trmm",
      "agentic-cad-grpo",
      "sdf-eikonal-levelset-simp",
      "pareto-bayesian-opt-operators",
      "probabilistic-inverse-flows-smdp"
    ]);
    const safe: SafeRect = {
      x: 368,
      y: 76,
      w: 732,
      h: 740,
      cx: 734,
      cy: 446,
      fullW: 1440,
      fullH: 900
    };
    for (const lab of PILLAR2_LABS) {
      const sim = lab.initSim({ ...lab.defaultParams });
      const hud = lab.getHud(sim, { ...lab.defaultParams }, 0, 0);
      expect(hud.length).toBeGreaterThanOrEqual(3);
      const handles = lab.getHandles?.(safe, {
        sim,
        params: { ...lab.defaultParams },
        stepIndex: 0,
        time: 0,
        dt: 0.02,
        playing: false,
        hoveredHandle: null,
        activeHandle: null
      });
      expect(handles && handles.length).toBeGreaterThan(0);
      lab.stepSim?.(sim, 0.3, { ...lab.defaultParams }, 0.3);
    }
  });
});
