import { describe, expect, it } from "vitest";
import { PILLAR1_LABS } from "../../labs/pillar1";
import type { SafeRect } from "../../types/lab";
import {
  areaMachRatio,
  buildStretchedAirfoilMesh,
  computeConservativeState,
  computeGlobeBarnesHut,
  computeKHop,
  computeNutVsRoeProfile,
  computeRankineHugoniot,
  computeStrouhal,
  computeTransolverSlices,
  computeYPlusMetrics,
  eval2dGreenDipole,
  eval2dGreenMonopole,
  lawOfTheWallUPlus,
  runBQWarpStencil,
  sampleTurbulenceAt,
  solveMachFromAreaRatio,
  solveQuasi1DNozzle,
  synthesizeTurbulenceField
} from "../cfd";

describe("Compressible Navier-Stokes & Rankine-Hugoniot", () => {
  it("computes exact Rankine-Hugoniot normal shock jumps & stagnation pressure loss at Ma=2.0", () => {
    const rh = computeRankineHugoniot(2.0);
    expect(rh.isSupersonic).toBe(true);
    expect(rh.pressureRatio).toBeCloseTo(4.5, 4);
    expect(rh.densityRatio).toBeCloseTo(2.6667, 3);
    expect(rh.tempRatio).toBeCloseTo(1.6875, 3);
    expect(rh.stagnationPressureRatio).toBeCloseTo(0.7209, 3);
    expect(rh.mach2).toBeCloseTo(0.5774, 3);
    expect(rh.machConeAngleDeg).toBeCloseTo(30.0, 2);
  });

  it("inverts Area-Mach A/A* via Newton-Raphson and differentiates subsonic vs supersonic throat physics", () => {
    // Exact round-trip Area-Mach inversion on both branches
    const rSub = areaMachRatio(0.45);
    expect(solveMachFromAreaRatio(rSub, "subsonic")).toBeCloseTo(0.45, 9);
    const rSup = areaMachRatio(2.25);
    expect(solveMachFromAreaRatio(rSup, "supersonic")).toBeCloseTo(2.25, 9);

    // Unchoked subsonic inflow accelerates in converging throat without forming a shock
    const subNozzle = solveQuasi1DNozzle(0.55, 0.18, 61);
    expect(subNozzle.throatMach).toBeGreaterThan(0.55);
    expect(subNozzle.throatMach).toBeLessThan(1.0);
    expect(subNozzle.hasShock).toBe(false);

    // Choked subsonic inflow chokes at M*=1 and forms a normal shock in the diverging exit (Ma1 > 1)
    const chokedNozzle = solveQuasi1DNozzle(0.75, 0.22, 61);
    expect(chokedNozzle.choked).toBe(true);
    expect(chokedNozzle.throatMach).toBeCloseTo(1.0, 4);
    expect(chokedNozzle.hasShock).toBe(true);
    expect(chokedNozzle.shockNx!).toBeGreaterThan(0.52);
    expect(chokedNozzle.shockMach1).toBeGreaterThan(1.0);
    expect(chokedNozzle.shockPressureJump).toBeGreaterThan(1.0);

    // Started supersonic inflow DECELERATES as area narrows toward the throat!
    const supNozzle = solveQuasi1DNozzle(2.0, 0.20, 61);
    expect(supNozzle.hasShock).toBe(false);
    expect(supNozzle.throatMach).toBeLessThan(2.0);
    expect(supNozzle.throatMach).toBeGreaterThan(1.0);
  });

  it("returns identity across subsonic flow and valid conservative state", () => {
    const sub = computeRankineHugoniot(0.75);
    expect(sub.isSupersonic).toBe(false);
    expect(sub.pressureRatio).toBe(1);
    expect(sub.mach2).toBe(0.75);

    const state = computeConservativeState(1.225, 1.5, 0.2, 288.15);
    expect(state.speedOfSound).toBeCloseTo(340.29, 1);
    expect(state.roe).toBeGreaterThan(state.pressure / 0.4);
  });
});

describe("Boundary layer y+ & Von Karman Strouhal", () => {
  it("scales y+ linearly with wall height y and stays wall-resolved near 1 micron", () => {
    const m1 = computeYPlusMetrics({ yMicrons: 1, reynolds: 2e6, uInf: 80 });
    const m2 = computeYPlusMetrics({ yMicrons: 2, reynolds: 2e6, uInf: 80 });
    const mCoarse = computeYPlusMetrics({ yMicrons: 2500, reynolds: 2e6, uInf: 80 });

    expect(m1.yPlus).toBeLessThanOrEqual(1.0);
    expect(m1.regime).toBe("viscous");
    expect(m2.yPlus / m1.yPlus).toBeCloseTo(2.0, 6);
    expect(mCoarse.yPlus).toBeGreaterThan(300);
    expect(mCoarse.regime).toBe("under-resolved");
  });

  it("keeps law-of-the-wall u+(y+) monotonic across viscous, buffer, and log-law", () => {
    const samples = [0.5, 1, 5, 10, 15, 25, 30, 100, 500].map((y) =>
      lawOfTheWallUPlus(y)
    );
    for (let i = 1; i < samples.length; i++) {
      expect(samples[i]).toBeGreaterThan(samples[i - 1]);
    }
    expect(lawOfTheWallUPlus(3.2)).toBeCloseTo(3.2, 6);
    expect(lawOfTheWallUPlus(100)).toBeCloseTo(Math.log(100) / 0.41 + 5.2, 4);
  });

  it("caps Strouhal near 0.20 at high Re and shows heavy-tailed nu_t vs smooth rho*E", () => {
    expect(computeStrouhal(1e6)).toBeCloseTo(0.198, 3);
    expect(computeStrouhal(1e6)).toBeLessThanOrEqual(0.2);

    const prof = computeNutVsRoeProfile(1e6);
    expect(prof.roeHist[prof.roeHist.length - 1]).toBeLessThan(0.15);
    expect(prof.nutMaxRatio).toBeGreaterThan(100);
    expect(prof.logBins[0]).toBeGreaterThan(-6);
    expect(prof.logBins[prof.logBins.length - 1]).toBeLessThan(-2);
    expect(Math.max(...prof.nutHist)).toBeCloseTo(1.0, 6);
  });
});

describe("Neural Operators: BQWarp, MGN, Transolver, GLOBE", () => {
  const mesh = buildStretchedAirfoilMesh();

  it("demonstrates BQWarp negative-octant saturation bias on packed wall nodes vs symmetric fix", () => {
    expect(mesh.nodes.length).toBeGreaterThanOrEqual(130);
    // Query right inside packed upper suction boundary layer
    const query: [number, number] = [-0.22, 0.08];
    const buggy = runBQWarpStencil(mesh.nodes, query, 0.22, 10, false);
    const fixed = runBQWarpStencil(mesh.nodes, query, 0.22, 10, true);

    expect(buggy.gatheredIndices.length).toBe(10);
    expect(fixed.gatheredIndices.length).toBe(10);
    expect(buggy.saturatedEarly).toBe(true);
    // Lexicographic (-2,-2)->(+2,+2) early break pulls centroid negatively and increases bias
    expect(buggy.biasMagnitude).toBeGreaterThan(fixed.biasMagnitude);
    expect(buggy.meanNeighborDist).toBeGreaterThan(fixed.meanNeighborDist * 0.99);
  });

  it("computes k-hop MGN reachability, Transolver O(NM) slices, and GLOBE dirty-CAD resilience", () => {
    const hop1 = computeKHop(mesh.adj, 0, 1);
    const hop5 = computeKHop(mesh.adj, 0, 5);
    expect(hop5.reachedCount).toBeGreaterThan(hop1.reachedCount);

    const tr = computeTransolverSlices(mesh.nodes, 5);
    expect(tr.M).toBe(5);
    expect(tr.dominantSlice.length).toBe(mesh.nodes.length);
    expect(tr.complexityRatio).toBeLessThan(0.1);

    const cleanGlobe = computeGlobeBarnesHut(mesh.faces, [0.4, 0.3], 0.55, 0);
    const dirtyGlobe = computeGlobeBarnesHut(mesh.faces, [0.4, 0.3], 0.55, 0.15);
    expect(cleanGlobe.multipoleInteractions.length).toBeGreaterThan(0);
    expect(dirtyGlobe.droppedFaceIds.length).toBeGreaterThan(0);
    expect(dirtyGlobe.relativeCadError).toBeLessThan(0.35);

    // Exact 2D Laplace Green's monopole & dipole parity
    expect(eval2dGreenMonopole(0.6, 0.8, 0)).toBeCloseTo(0.0, 10);
    expect(eval2dGreenMonopole(0.3, 0.4, 0)).toBeCloseTo(-Math.log(0.5) / (2 * Math.PI), 10);
    expect(eval2dGreenDipole(0.3, 0.4, 1, 0, 0)).toBeCloseTo(0.3 / (2 * Math.PI * 0.25), 10);
  });
});

describe("Generative Turbulence & PBFM Spectra", () => {
  it("matches Kolmogorov -5/3 slope on DNS and shows spectral collapse on MSE", () => {
    const dns = synthesizeTurbulenceField({
      model: "dns",
      nfe: 4,
      lambdaPhys: 1,
      time: 0.4
    });
    const mse = synthesizeTurbulenceField({
      model: "mse",
      nfe: 4,
      lambdaPhys: 1,
      time: 0.4
    });

    expect(dns.spectralSlope).toBeCloseTo(-5 / 3, 1);
    expect(dns.divL2).toBeLessThan(1e-5);
    // MSE attenuates high-k modes causing much steeper spectral collapse
    expect(mse.spectralSlope).toBeLessThan(dns.spectralSlope - 1.0);
  });

  it("reduces divergence error and recovers inertial range in PBFM vs unconstrained FM", () => {
    const fmRaw = synthesizeTurbulenceField({
      model: "fm_raw",
      nfe: 2,
      lambdaPhys: 0.0,
      time: 0.7
    });
    const pbfm = synthesizeTurbulenceField({
      model: "pbfm",
      nfe: 2,
      lambdaPhys: 1.2,
      time: 0.7
    });

    expect(fmRaw.divL2).toBeGreaterThan(0.05);
    expect(pbfm.divL2).toBeLessThan(fmRaw.divL2 * 0.2);
    expect(Math.abs(pbfm.spectralSlope - -5 / 3)).toBeLessThan(0.35);

    // Parseval's theorem holds identically via 2D DFT even with dragged Shear Eddy
    expect(Math.abs(pbfm.totalFieldEnergy - pbfm.totalSpectralEnergy)).toBeLessThan(1e-10);
    const dragged = synthesizeTurbulenceField({
      model: "dns",
      nfe: 4,
      lambdaPhys: 1.0,
      time: 0.4,
      shearCenter: [0.22, 0.78],
      shearStrength: 0.75
    });
    const calm = synthesizeTurbulenceField({
      model: "dns",
      nfe: 4,
      lambdaPhys: 1.0,
      time: 0.4,
      shearCenter: [0.22, 0.78],
      shearStrength: 0.0
    });
    expect(Math.abs(dragged.totalFieldEnergy - dragged.totalSpectralEnergy)).toBeLessThan(1e-10);
    expect(dragged.energySpectrum[0]).toBeGreaterThan(calm.energySpectrum[0]);

    const probe = sampleTurbulenceAt(pbfm, 0.35, 0.62);
    expect(Number.isFinite(probe.omega)).toBe(true);
    expect(probe.speed).toBeGreaterThanOrEqual(0);
  });
});

describe("Pillar 1 Lab Definitions Lifecycle", () => {
  const safe: SafeRect = {
    x: 380,
    y: 80,
    w: 720,
    h: 720,
    cx: 740,
    cy: 440,
    fullW: 1440,
    fullH: 900
  };

  it("exports all 12 Pillar 1 labs with valid metadata and lifecycle methods", () => {
    expect(PILLAR1_LABS.map((l) => l.slug)).toEqual([
      "compressible-mach-yplus",
      "neural-operators-mesh",
      "generative-turbulence-pbfm",
      "airfoil-cp-cf-separation",
      "turbomachinery-thermo-kpis",
      "fvm-fdm-lbm-discretization",
      "upwinding-shocks-flux-limiters",
      "turbulence-hierarchy-nut-loss",
      "frontier-3d-operators-erwin-abupt",
      "lagrangian-particles-cconv-dfsph",
      "autoregressive-stability-acdm-metrics",
      "diffusion-graph-nets-bifurcation-w2"
    ]);
    expect(PILLAR1_LABS.map((l) => l.code)).toEqual([
      "1.1",
      "1.2",
      "1.3",
      "1.4",
      "1.5",
      "1.6",
      "1.7",
      "1.8",
      "1.9",
      "1.10",
      "1.11",
      "1.12"
    ]);

    for (const lab of PILLAR1_LABS) {
      expect(lab.pillarId).toBe("pillar1");
      expect(lab.steps).toHaveLength(4);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);

      const sim = lab.initSim(lab.defaultParams);
      lab.stepSim?.(sim, 0.016, lab.defaultParams, 0.016);
      const hud = lab.getHud(sim, lab.defaultParams, 0, 0.016);
      expect(hud.length).toBeGreaterThanOrEqual(3);

      const state = {
        sim,
        params: lab.defaultParams,
        stepIndex: 0,
        time: 0.016,
        dt: 0.016,
        playing: true,
        hoveredHandle: null,
        activeHandle: null
      };
      const handles = lab.getHandles?.(safe, state) ?? [];
      expect(handles.length).toBeGreaterThanOrEqual(1);
      for (const h of handles) {
        expect(h.x).toBeGreaterThanOrEqual(safe.x);
        expect(h.x).toBeLessThanOrEqual(safe.x + safe.w);
        expect(h.y).toBeGreaterThanOrEqual(safe.y);
        expect(h.y).toBeLessThanOrEqual(safe.y + safe.h);
        lab.onDrag?.(
          h.id,
          { x: h.x + 12, y: h.y - 8, dx: 12, dy: -8, safe, params: lab.defaultParams, time: 0.02 },
          sim
        );
      }
      lab.resetSim?.(sim, lab.defaultParams);
    }
  });
});
