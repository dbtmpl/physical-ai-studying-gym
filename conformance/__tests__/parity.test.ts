import { afterAll, describe, expect, it } from "vitest";
import refs from "../fixtures/references.json";

import {
  computeKernelEss,
  driftGaussianScore,
  evaluateWeightedConformal,
  type CalibrationSample,
  type Vec2
} from "../../src/sim/foundations";
import {
  hamiltonianEnergy,
  shoelaceArea,
  solvePdeArchetype,
  stepPhasePoint,
  type PhaseState
} from "../../src/sim/foundationsPdeMech";
import {
  buildCartPoleSystem,
  buildDoubleIntegratorSystem,
  computeCubeSphereRejection,
  computeRooflinePoint,
  GPU_SPECS,
  solveDare4x4
} from "../../src/sim/foundationsControlSys";
import {
  areaMachRatio,
  buildStretchedAirfoilMesh,
  computeGlobeBarnesHut,
  computeRankineHugoniot,
  eval2dGreenDipole,
  eval2dGreenMonopole,
  runBQWarpStencil,
  solveMachFromAreaRatio,
  type CadFace
} from "../../src/sim/cfd";
import { solveThwaitesHowarth } from "../../src/sim/cfdAeroThermo";
import {
  estimateShockLocation,
  initBurgersProfile,
  runD2Q9Poiseuille,
  solveSodExact,
  stepBurgersConservative
} from "../../src/sim/cfdDiscretization";
import {
  buildQ4StiffnessMatrix,
  computeExpectedImprovement,
  eigSymmetricJacobi,
  fitMatern52Gp
} from "../../src/sim/cadOptExt";
import {
  computeMohrCircle,
  computeWierzbickiCrush,
  runWaveChainIntegrators,
  solveCantileverQ4
} from "../../src/sim/solidSolversExt";
import {
  eulerZyxToMat3,
  quatSlerp,
  quatToMat3,
  rodriguesExp,
  runSe2Ekf,
  solvePoseGraphGn,
  type Quat,
  type Vec3
} from "../../src/sim/spatialSlamReps";
import {
  computeCattaneoMindlin,
  computeHertzContact,
  computeTwoLinkFk,
  computeTwoLinkMatrices,
  DEFAULT_TWO_LINK_PARAMS
} from "../../src/sim/manipulatorTactile";
import { computeSqnrDb, quantizeAffineInt8 } from "../../src/sim/policyLineageEdge";
import {
  backpropBurgersControl,
  computeHigStep,
  computeSvd
} from "../../src/sim/pbdlFoundations";
import {
  cconvCubicWindow,
  computeCconvForces,
  DEFAULT_REALNVP_LAYERS,
  forwardRealNvp,
  inverseRealNvp,
  mapBallToCube2D,
  wasserstein2_1d
} from "../../src/sim/pbdlCfdGen";

const observedErrors: { check: string; maxAbsErr: number; unit: string }[] = [];

function recordErr(check: string, maxAbsErr: number, unit = "abs"): number {
  observedErrors.push({ check, maxAbsErr, unit });
  return maxAbsErr;
}

function maxAbsDiff(a: readonly number[], b: readonly number[]): number {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    m = Math.max(m, Math.abs(a[i] - b[i]));
  }
  return m;
}

function maxMatDiff(a: readonly (readonly number[])[], b: readonly (readonly number[])[]): number {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    m = Math.max(m, maxAbsDiff(a[i], b[i]));
  }
  return m;
}

afterAll(() => {
  if (process.env.CONFORMANCE_REPORT === "1") {
    console.log("CONFORMANCE_METRICS_JSON:" + JSON.stringify(observedErrors));
  }
});

describe("Python Reference Conformance Suite — All 6 Pillars", () => {
  // -------------------------------------------------------------------------
  // 1. PhysicsNeMo PointwiseCalibrator
  // -------------------------------------------------------------------------
  describe("1. PhysicsNeMo PointwiseCalibrator (split conformal)", () => {
    it("matches split conformal quantile across (n_cal, alpha) cases (< 1e-12)", () => {
      let maxErr = 0;
      for (const c of refs.physicsnemo_conformal.cases) {
        const cloud: CalibrationSample[] = c.residuals.map((r) => ({
          x: 0,
          y: 0,
          residual: r
        }));
        const res = evaluateWeightedConformal(cloud, 0, 0, c.alpha, 0.38);
        maxErr = Math.max(
          maxErr,
          Math.abs(res.splitQuantile - c.q_hat),
          Math.abs(res.weightedQuantile - c.q_hat)
        );
        expect(Math.abs(res.splitQuantile - c.q_hat)).toBeLessThan(1e-12);
        expect(Math.abs(res.weightedQuantile - c.q_hat)).toBeLessThan(1e-12);
        expect(c.empirical_coverage).toBeGreaterThanOrEqual(1 - c.alpha - 0.05);
      }
      recordErr("physicsnemo_pointwise_conformal", maxErr);
    });
  });

  // -------------------------------------------------------------------------
  // 2. cfd_lab.weighted_conformal
  // -------------------------------------------------------------------------
  describe("2. cfd_lab.weighted_conformal (Tibshirani covariate shift)", () => {
    it("matches finite regime & +Infinity abstention regime (< 1e-11)", () => {
      const cloud: CalibrationSample[] = refs.weighted_conformal.cloud;
      let maxQErr = 0;
      let maxEssErr = 0;
      for (const c of refs.weighted_conformal.cases) {
        const res = evaluateWeightedConformal(cloud, c.test_x, c.test_y, c.alpha, c.sigma_shift);
        maxEssErr = Math.max(maxEssErr, Math.abs(res.ess - c.ess));
        expect(Math.abs(res.ess - c.ess)).toBeLessThan(1e-10);
        expect(Math.abs(res.testMassProb - c.test_mass_prob)).toBeLessThan(1e-12);
        expect(res.fallbackTriggered).toBe(c.fallback_triggered);
        if (c.is_inf) {
          expect(res.weightedQuantile).toBe(Infinity);
          expect(res.testMassProb).toBeGreaterThan(c.alpha);
        } else {
          expect(c.q_hat).not.toBeNull();
          const qErr = Math.abs(res.weightedQuantile - (c.q_hat as number));
          maxQErr = Math.max(maxQErr, qErr);
          expect(qErr).toBeLessThan(1e-11);
        }
      }
      recordErr("cfd_lab_weighted_conformal_q", maxQErr);
      recordErr("cfd_lab_weighted_conformal_ess", maxEssErr);
    });
  });

  // -------------------------------------------------------------------------
  // 3. cfd_lab.spatial_queries & NVIDIA Warp HashGrid
  // -------------------------------------------------------------------------
  describe("3. cfd_lab.spatial_queries & Warp HashGrid", () => {
    it("matches 5x5x5 vs 3x3x3 cube-sphere fill fractions & 1.728x rejection ratio (< 1e-12)", () => {
      const sq = refs.spatial_queries_warp;
      const res = computeCubeSphereRejection(sq.radius, 4000);
      const err = Math.max(
        Math.abs(res.fine5FillFrac - sq.fine5_fill_frac),
        Math.abs(res.coarse3FillFrac - sq.coarse3_fill_frac),
        Math.abs(res.rejectionRatio - sq.rejection_ratio)
      );
      recordErr("cube_sphere_rejection_ratio", err);
      expect(err).toBeLessThan(1e-12);
      expect(sq.stencil_half_fine5).toBe(2);
      expect(sq.stencil_half_coarse3).toBe(1);
    });

    it("exhibits negative-octant bias in Warp wp.HashGrid & cfd_lab UniformHashGrid128 & TS BQWarp", () => {
      const sq = refs.spatial_queries_warp;
      const warpDiff = maxAbsDiff(sq.warp_bias_3d, sq.cfd_lab_bias_3d);
      recordErr("warp_vs_cfd_lab_hashgrid_bias", warpDiff);
      expect(warpDiff).toBeLessThan(1e-7);
      for (const component of sq.warp_bias_3d) {
        expect(component).toBeLessThan(0);
      }

      const mesh = buildStretchedAirfoilMesh();
      const bqBiased = runBQWarpStencil(mesh.nodes, [-0.15, 0.02], 0.25, 8, false);
      const bqFixed = runBQWarpStencil(mesh.nodes, [-0.15, 0.02], 0.25, 8, true);
      expect(bqBiased.saturatedEarly).toBe(true);
      expect(bqFixed.biasMagnitude).toBeLessThan(bqBiased.biasMagnitude);
    });
  });

  // -------------------------------------------------------------------------
  // 4. cfd_lab.globe_flare_hybrid & 2D Laplace Green's kernels
  // -------------------------------------------------------------------------
  describe("4. cfd_lab.globe_flare_hybrid & 2D Laplace Green's kernels", () => {
    it("matches SymPy-derived 2D Laplace monopole, dipole & GLOBE potential (< 1e-12)", () => {
      const g = refs.cfd.globe;
      const faces = g.faces as CadFace[];
      const query: [number, number] = [g.query[0], g.query[1]];

      const res = computeGlobeBarnesHut(faces, query, 0, 0);
      const err = Math.max(
        Math.abs(res.monopoleValue - g.monopole_value),
        Math.abs(res.dipoleValue - g.dipole_value),
        Math.abs(res.potentialValue - g.potential_value)
      );
      recordErr("globe_2d_laplace_greens", err);
      expect(err).toBeLessThan(1e-12);

      expect(eval2dGreenMonopole(1, 0, 0)).toBeCloseTo(0, 12);
      expect(eval2dGreenDipole(1, 0, 1, 0, 0)).toBeCloseTo(1 / (2 * Math.PI), 12);
      expect(g.rotor37_ideal_gas_rt_rel_err).toBeLessThan(1e-5);
    });
  });

  // -------------------------------------------------------------------------
  // 5. drifting_gen.kernels
  // -------------------------------------------------------------------------
  describe("5. drifting_gen.kernels (Gaussian Parzen drift & B_eff)", () => {
    it("matches drifting_gen.kernels.drift_gaussian_score vector field (< 1e-12)", () => {
      const dg = refs.drifting_gen;
      const toVec2 = (arr: number[][]): Vec2[] => arr.map(([x, y]) => ({ x, y }));
      const x = toVec2(dg.x);
      const yPos = toVec2(dg.y_pos);
      const yNeg = toVec2(dg.y_neg);

      let maxErr = 0;
      for (const c of dg.cases) {
        const vTs = driftGaussianScore(x, yPos, yNeg, c.sigma, c.mask_self);
        const flatTs = vTs.flatMap((p) => [p.x, p.y]);
        const flatPy = c.v_field.flat();
        const err = maxAbsDiff(flatTs, flatPy);
        maxErr = Math.max(maxErr, err);
        expect(err).toBeLessThan(1e-12);
      }
      recordErr("drifting_gen_gaussian_score", maxErr);
    });

    it("matches drifting_gen B_eff(sigma) & rho_sigma = tanh(sigma^-2) (< 1e-12)", () => {
      let maxErr = 0;
      for (const c of refs.drifting_gen.ess_cases) {
        const res = computeKernelEss(c.B, c.sigma, c.dim);
        maxErr = Math.max(
          maxErr,
          Math.abs(res.rhoSigma - c.rho_sigma),
          Math.abs(res.bEff - c.b_eff)
        );
        expect(Math.abs(res.rhoSigma - c.rho_sigma)).toBeLessThan(1e-12);
        expect(Math.abs(res.bEff - c.b_eff)).toBeLessThan(1e-10);
      }
      recordErr("drifting_gen_kernel_ess", maxErr);
    });
  });

  // -------------------------------------------------------------------------
  // 6. SciPy / SymPy Foundations (0.4 - 0.9)
  // -------------------------------------------------------------------------
  describe("6. SciPy / SymPy Foundations (0.4 - 0.9)", () => {
    it("matches scipy.sparse.linalg.spsolve on 1D Dirichlet Poisson (< 1e-10)", () => {
      const p = refs.scipy_foundations.poisson_1d;
      const res = solvePdeArchetype({
        archetype: "elliptic",
        x0: p.x0,
        impulseAmp: p.impulse_amp,
        uLeft: p.u_left,
        uRight: p.u_right,
        mgIter: p.mg_iter,
        nu: 0.01,
        cSpeed: 1.0,
        dt: 0.01,
        timeStepCount: 10
      });
      const exactErr = maxAbsDiff(res.uExact, p.u_exact);
      const mgErr = maxAbsDiff(res.uMultigrid, p.u_exact);
      recordErr("scipy_poisson_1d_thomas", exactErr);
      recordErr("scipy_poisson_1d_mg20", mgErr);
      expect(exactErr).toBeLessThan(1e-10);
      expect(mgErr).toBeLessThan(1e-6);
    });

    it("matches scipy.integrate.solve_ivp(DOP853) on nonlinear pendulum (< 1e-4)", () => {
      const pend = refs.scipy_foundations.pendulum_dop853;
      let stVerlet: PhaseState = { q: pend.q0, p: pend.p0 };
      let stRk4: PhaseState = { q: pend.q0, p: pend.p0 };
      for (let i = 0; i < pend.steps; i++) {
        stVerlet = stepPhasePoint(stVerlet, pend.dt, pend.omega, "pendulum", "verlet");
        stRk4 = stepPhasePoint(stRk4, pend.dt, pend.omega, "pendulum", "rk4");
      }
      const rk4Err = Math.max(Math.abs(stRk4.q - pend.q_final), Math.abs(stRk4.p - pend.p_final));
      const verletErr = Math.max(Math.abs(stVerlet.q - pend.q_final), Math.abs(stVerlet.p - pend.p_final));
      const eVerlet = hamiltonianEnergy(stVerlet.q, stVerlet.p, pend.omega, "pendulum");
      const verletEnergyErr = Math.abs(eVerlet - pend.energy);

      recordErr("scipy_pendulum_rk4_vs_dop853", rk4Err);
      recordErr("scipy_pendulum_verlet_energy_osc", verletEnergyErr);

      expect(rk4Err).toBeLessThan(1e-7);
      expect(verletErr).toBeLessThan(2e-3);
      expect(verletEnergyErr).toBeLessThan(1e-3);

      let corners: PhaseState[] = [
        { q: 0.8, p: -0.2 },
        { q: 1.2, p: -0.2 },
        { q: 1.2, p: 0.2 },
        { q: 0.8, p: 0.2 }
      ];
      const area0 = shoelaceArea(corners);
      for (let i = 0; i < 100; i++) {
        corners = corners.map((c) => stepPhasePoint(c, 0.05, 2.0, "spring", "verlet"));
      }
      const areaErr = Math.abs(shoelaceArea(corners) - area0);
      recordErr("verlet_liouville_area_drift", areaErr);
      expect(areaErr).toBeLessThan(1e-12);
    });

    it("matches scipy.linalg.solve_discrete_are for 4x4 LQR (< 1e-8)", () => {
      const dareRef = refs.scipy_foundations.dare_4x4;
      const di = buildDoubleIntegratorSystem(dareRef.dt);
      const resDi = solveDare4x4(
        di.A,
        di.B,
        [
          [4, 0, 0, 0],
          [0, 4, 0, 0],
          [0, 0, 1.4, 0],
          [0, 0, 0, 1.4]
        ],
        [
          [0.5, 0],
          [0, 0.5]
        ]
      );
      const cp = buildCartPoleSystem(dareRef.dt);
      const resCp = solveDare4x4(
        cp.A,
        cp.B,
        [
          [2.0, 0, 0, 0],
          [0, 0.4, 0, 0],
          [0, 0, 12.0, 0],
          [0, 0, 0, 1.0]
        ],
        [[0.2]]
      );
      const err = Math.max(
        maxMatDiff(resDi.P, dareRef.double_integrator.P),
        maxMatDiff(resDi.K, dareRef.double_integrator.K),
        maxMatDiff(resCp.P, dareRef.cart_pole.P),
        maxMatDiff(resCp.K, dareRef.cart_pole.K)
      );
      recordErr("scipy_dare_4x4", err);
      expect(err).toBeLessThan(1e-8);
    });

    it("matches L4 and H100 Hardware Roofline ridge points (< 1e-9)", () => {
      const r = refs.scipy_foundations.roofline;
      const err = Math.max(
        Math.abs(GPU_SPECS.l4.ridgePoint - r.l4_ridge),
        Math.abs(GPU_SPECS.h100.ridgePoint - r.h100_ridge),
        Math.abs(computeRooflinePoint("l4", 100).attainableTflops - r.l4_at_100),
        Math.abs(computeRooflinePoint("h100", 500).attainableTflops - r.h100_at_500)
      );
      recordErr("hardware_roofline_ridge", err);
      expect(err).toBeLessThan(1e-9);
    });
  });

  // -------------------------------------------------------------------------
  // 7. SciPy / SymPy CFD (1.1 - 1.9)
  // -------------------------------------------------------------------------
  describe("7. SciPy / SymPy CFD (1.1 - 1.9)", () => {
    it("matches SymPy + brentq Area-Mach & Rankine-Hugoniot normal shock (< 1e-9)", () => {
      const comp = refs.cfd.compressible;
      let maxAmErr = 0;
      for (const c of comp.area_mach_cases) {
        const mSub = solveMachFromAreaRatio(c.target_ratio, "subsonic", comp.gamma);
        const mSup = solveMachFromAreaRatio(c.target_ratio, "supersonic", comp.gamma);
        maxAmErr = Math.max(
          maxAmErr,
          Math.abs(mSub - c.m_subsonic),
          Math.abs(mSup - c.m_supersonic),
          Math.abs(areaMachRatio(mSub, comp.gamma) - c.target_ratio),
          Math.abs(areaMachRatio(mSup, comp.gamma) - c.target_ratio)
        );
      }
      recordErr("sympy_brentq_area_mach", maxAmErr);
      expect(maxAmErr).toBeLessThan(1e-9);

      let maxRhErr = 0;
      for (const c of comp.rankine_hugoniot_cases) {
        const rh = computeRankineHugoniot(c.mach1, comp.gamma);
        maxRhErr = Math.max(
          maxRhErr,
          Math.abs(rh.mach2 - c.mach2),
          Math.abs(rh.densityRatio - c.density_ratio),
          Math.abs(rh.pressureRatio - c.pressure_ratio),
          Math.abs(rh.tempRatio - c.temp_ratio),
          Math.abs(rh.stagnationPressureRatio - c.stagnation_pressure_ratio)
        );
      }
      recordErr("sympy_rankine_hugoniot", maxRhErr);
      expect(maxRhErr).toBeLessThan(1e-9);
    });

    it("matches analytical Poiseuille parabola in D2Q9 LBM (L_inf < 0.025)", () => {
      const pois = refs.cfd.poiseuille_d2q9;
      const res = runD2Q9Poiseuille({
        nx: pois.nx,
        ny: pois.ny,
        tau: pois.tau,
        bodyForceX: pois.body_force_x,
        steps: pois.steps
      });
      const errNorm = maxAbsDiff(res.uNumerical, pois.u_analytical) / pois.u_max_exact;
      recordErr("d2q9_poiseuille_linf_norm", errNorm, "rel");
      expect(errNorm).toBeLessThan(0.025);
      expect(Math.abs(res.nu - pois.nu)).toBeLessThan(1e-12);
    });

    it("matches Burgers Rankine-Hugoniot shock speed & Sod exact Riemann (< 1e-5)", () => {
      const bg = refs.cfd.burgers;
      const n = 120;
      const dx = 1 / n;
      const dt = 0.004;
      const steps = Math.round(bg.t_final / dt);
      let u = initBurgersProfile(n, bg.u_L, bg.u_R, bg.x_jump);
      for (let s = 0; s < steps; s++) {
        u = stepBurgersConservative(u, dx, dt, "muscl_tvd", "vanleer");
      }
      const xShock = estimateShockLocation(u, dx, bg.u_L, bg.u_R);
      const burgersErr = Math.abs(xShock - bg.x_shock);
      recordErr("burgers_rh_shock_pos", burgersErr);
      expect(burgersErr).toBeLessThan(0.01);

      const sodRef = refs.cfd.sod_exact;
      const sodTs = solveSodExact(sodRef.x, sodRef.t, sodRef.gamma, 0.5);
      const sodErr = Math.max(
        Math.abs(sodTs.pStar - sodRef.p_star),
        Math.abs(sodTs.uStar - sodRef.u_star),
        Math.abs(sodTs.shockPos - sodRef.shock_pos),
        Math.abs(sodTs.contactPos - sodRef.contact_pos),
        maxAbsDiff(sodTs.rho, sodRef.rho),
        maxAbsDiff(sodTs.u, sodRef.u),
        maxAbsDiff(sodTs.p, sodRef.p)
      );
      recordErr("scipy_brentq_sod_exact", sodErr);
      expect(sodErr).toBeLessThan(1e-5);
    });

    it("matches scipy.integrate.quad Thwaites Howarth separation (< 0.005)", () => {
      const thRef = refs.cfd.thwaites_howarth;
      const res = solveThwaitesHowarth();
      const err = Math.abs(res.xSepOverL - thRef.x_sep_quad);
      recordErr("scipy_quad_thwaites_howarth", err);
      expect(err).toBeLessThan(0.005);
      expect(Math.abs(res.xSepExact - thRef.x_sep_closed)).toBeLessThan(1e-12);
    });
  });

  // -------------------------------------------------------------------------
  // 8. SciPy / sklearn CAD & Solid Mechanics (2.4 - 2.5, 3.4 - 3.6)
  // -------------------------------------------------------------------------
  describe("8. SciPy / sklearn CAD & Solid Mechanics", () => {
    it("matches Q4 stiffness matrix & numpy.linalg.eigvalsh (3 zero + 5 positive, < 1e-9)", () => {
      const q4 = refs.cad_solid.q4_stiffness;
      const kTs = buildQ4StiffnessMatrix(q4.E, q4.nu, q4.thickness, q4.dx, q4.dy);
      const kErr = maxMatDiff(kTs, q4.K0);
      const eigTs = eigSymmetricJacobi(kTs);
      const eigErr = maxAbsDiff(eigTs, q4.eigenvalues);
      recordErr("q4_stiffness_matrix", kErr);
      recordErr("q4_eigvalsh", eigErr);
      expect(kErr).toBeLessThan(1e-9);
      expect(eigErr).toBeLessThan(1e-8);
      expect(Math.abs(eigTs[0])).toBeLessThan(1e-8);
      expect(Math.abs(eigTs[1])).toBeLessThan(1e-8);
      expect(Math.abs(eigTs[2])).toBeLessThan(1e-8);
      expect(eigTs[3]).toBeGreaterThan(1e4);
    });

    it("matches sklearn Matérn-5/2 GP posterior (mu, std, LML) & Expected Improvement (< 1e-4)", () => {
      const gp = refs.cad_solid.matern52_gp;
      const res = fitMatern52Gp(gp.x_train, gp.y_train, gp.x_test, {
        lengthscale: gp.lengthscale,
        noiseVar: gp.noise_var,
        signalStd: gp.signal_std,
        xi: gp.xi
      });
      const muErr = maxAbsDiff(res.mean, gp.mean);
      const stdErr = maxAbsDiff(res.std, gp.std);
      const eiErr = maxAbsDiff(res.ei, gp.ei);
      const lmlErr = Math.abs(res.logMarginalLikelihood - gp.log_marginal_likelihood);
      recordErr("sklearn_matern52_gp_mu_std", Math.max(muErr, stdErr, lmlErr));
      recordErr("sklearn_matern52_ei", eiErr);

      expect(muErr).toBeLessThan(1e-6);
      expect(stdErr).toBeLessThan(1e-6);
      expect(eiErr).toBeLessThan(1e-4);
      expect(lmlErr).toBeLessThan(1e-6);

      const fMin = Math.min(...gp.y_train);
      const ei0 = computeExpectedImprovement(gp.mean[0], gp.std[0], fMin, gp.xi);
      expect(Math.abs(ei0 - gp.ei[0])).toBeLessThan(1e-6);
    });

    it("matches Mohr's Circle principal stresses & von Mises via eigvalsh (< 1e-9)", () => {
      const m = refs.cad_solid.mohr_circle;
      const res = computeMohrCircle({
        ...m.input,
        mode: "plane_strain"
      });
      const err = Math.max(
        Math.abs(res.sigma1 - m.sigma1),
        Math.abs(res.sigma2 - m.sigma2),
        Math.abs(res.center - m.center),
        Math.abs(res.radius - m.radius),
        Math.abs(res.sigmaN - m.sigma_n),
        Math.abs(res.tauN - m.tau_n),
        Math.abs(res.J2 - m.J2),
        Math.abs(res.vonMises - m.von_mises)
      );
      recordErr("mohr_circle_eigvalsh", err);
      expect(err).toBeLessThan(1e-9);
    });

    it("matches Timoshenko cantilever analytical deflection in SRI Q4 (< 0.12) & exposes Full locking", () => {
      const t = refs.cad_solid.timoshenko_cantilever;
      const res = solveCantileverQ4(t.input);
      expect(Math.abs(res.analyticalTipDeflection - t.analytical_tip_deflection)).toBeLessThan(1e-9);
      const relErrSri =
        Math.abs(res.sriQ4.tipDeflection - t.analytical_tip_deflection) / t.analytical_tip_deflection;
      recordErr("timoshenko_sri_q4_rel", relErrSri, "rel");
      expect(relErrSri).toBeLessThan(0.12);
      expect(res.lockingStiffnessRatio).toBeGreaterThan(5.0);
    });

    it("matches Wierzbicki-Abramowicz P_m, H, M_p, SEA (< 1e-9)", () => {
      const w = refs.cad_solid.wierzbicki_crush;
      const res = computeWierzbickiCrush(w.input);
      const err = Math.max(
        Math.abs(res.plasticMomentMp - w.plastic_moment_mp),
        Math.abs(res.foldHalfWavelengthH - w.fold_half_wavelength_h),
        Math.abs(res.meanCrushForceKn - w.mean_crush_force_kn),
        Math.abs(res.seaKjPerKg - w.sea_kj_per_kg)
      );
      recordErr("wierzbicki_abramowicz", err);
      expect(err).toBeLessThan(1e-9);
    });

    it("matches Newmark-beta (1/4, 1/2) 10-mass wave chain via scipy.linalg.solve_banded (< 1e-6)", () => {
      const nm = refs.cad_solid.wave_chain_newmark;
      const res = runWaveChainIntegrators(nm.input);
      const err = Math.max(
        Math.abs(res.newmark.initialEnergy - nm.initial_energy),
        Math.abs(res.newmark.finalEnergy - nm.final_energy),
        maxAbsDiff(res.newmark.uFinal, nm.u_final),
        maxAbsDiff(res.newmark.vFinal, nm.v_final)
      );
      recordErr("scipy_newmark_wave_chain", err);
      expect(err).toBeLessThan(1e-6);
    });
  });

  // -------------------------------------------------------------------------
  // 9. DeepMind MuJoCo + SciPy Robotics / Estimation / Control (4.4-4.5, 5.4-5.7)
  // -------------------------------------------------------------------------
  describe("9. MuJoCo + SciPy Robotics / Estimation / Control", () => {
    it("matches scipy.spatial.transform.Rotation (ZYX Euler, Rodrigues, SLERP) (< 1e-9)", () => {
      const rot = refs.robotics_edge.rotation_3d;
      const Rzyx = eulerZyxToMat3(rot.euler_zyx.phi, rot.euler_zyx.theta, rot.euler_zyx.psi);
      const Rrod = rodriguesExp(rot.rodrigues.phi as Vec3);
      const slerpTs = quatSlerp(
        rot.slerp.q0_wxyz as Quat,
        rot.slerp.q1_wxyz as Quat,
        rot.slerp.t,
        true
      );
      expect(slerpTs.flipped).toBe(true);
      const err = Math.max(
        maxMatDiff(Rzyx, rot.euler_zyx.R),
        maxMatDiff(Rrod, rot.rodrigues.R),
        maxMatDiff(quatToMat3(slerpTs.q), rot.slerp.R)
      );
      recordErr("scipy_rotation_euler_rodrigues_slerp", err);
      expect(err).toBeLessThan(1e-9);
    });

    it("matches SE(2) EKF Joseph-update & 16-pose Pose-Graph Gauss-Newton (< 1e-5)", () => {
      const ekfRef = refs.robotics_edge.se2_ekf;
      const ekfTs = runSe2Ekf();
      const last = ekfTs.steps[ekfTs.steps.length - 1];
      const ekfErr = Math.max(
        maxAbsDiff([last.estPose.x, last.estPose.y, last.estPose.theta], ekfRef.final_est_pose),
        maxMatDiff(last.P, ekfRef.final_P),
        Math.abs(ekfTs.rmsePosM - ekfRef.rmse_pos_m)
      );
      recordErr("se2_ekf_joseph", ekfErr);
      expect(ekfErr).toBeLessThan(1e-5);
      expect(ekfTs.rejectedCount).toBe(ekfRef.rejected_count);

      let pgErr = 0;
      for (const pgRef of refs.robotics_edge.pose_graph_gn) {
        const pgTs = solvePoseGraphGn({
          enableLoopClosure: true,
          enableFalseLoopEdge: pgRef.enable_false_loop_edge,
          useHuber: pgRef.use_huber,
          iterations: 10,
          seed: 4502
        });
        pgErr = Math.max(
          pgErr,
          Math.abs(pgTs.ateTrueM - pgRef.ate_true_m),
          maxAbsDiff(pgTs.estPoses.flatMap((p) => [p.x, p.y, p.theta]), pgRef.est_poses.flat())
        );
        expect(maxAbsDiff(pgTs.iterationCosts, pgRef.iteration_costs)).toBeLessThan(1e-4);
      }
      recordErr("scipy_pose_graph_gn_48dof", pgErr);
      expect(pgErr).toBeLessThan(1e-5);
    });

    it("matches DeepMind MuJoCo 2-link planar M(q), bias=C(q,qd)qd+g(q), and Jacobian J(q) (< 1e-6)", () => {
      let maxErr = 0;
      for (const c of refs.robotics_edge.mujoco_two_link) {
        const fk = computeTwoLinkFk(c.q1, c.q2, DEFAULT_TWO_LINK_PARAMS);
        const mats = computeTwoLinkMatrices(c.q1, c.q2, c.qd1, c.qd2, DEFAULT_TWO_LINK_PARAMS);
        maxErr = Math.max(
          maxErr,
          maxAbsDiff([fk.x, fk.y], c.ee_pos),
          maxMatDiff(mats.M, c.M),
          maxAbsDiff(mats.bias, c.bias),
          maxMatDiff(mats.J, c.J)
        );
      }
      recordErr("mujoco_two_link_dynamics", maxErr);
      expect(maxErr).toBeLessThan(1e-6);
    });

    it("matches Hertzian contact & Cattaneo-Mindlin partial slip (< 1e-9)", () => {
      const h = refs.robotics_edge.hertz_cattaneo_mindlin;
      const hertz = computeHertzContact({
        normalForceN: h.normal_force_n,
        radiusM: h.radius_m,
        effectiveModulusPa: h.effective_modulus_pa
      });
      const cm = computeCattaneoMindlin({
        normalForceN: h.normal_force_n,
        tangentialForceN: h.tangential_force_n,
        frictionMu: h.friction_mu,
        contactRadiusM: hertz.contactRadiusM,
        peakPressurePa: hertz.peakPressurePa
      });
      const geomErr = Math.max(
        Math.abs(hertz.contactRadiusM - h.contact_radius_m),
        Math.abs(hertz.indentationDepthM - h.indentation_depth_m),
        Math.abs(cm.stickRadiusM - h.stick_radius_m)
      );
      const stressErr = Math.max(
        Math.abs(hertz.peakPressurePa - h.peak_pressure_pa),
        Math.abs(cm.shearTractionAt(0.5 * cm.stickRadiusM) - h.shear_traction_at_half_c)
      );
      recordErr("hertz_cattaneo_mindlin_geom", geomErr);
      recordErr("hertz_cattaneo_mindlin_stress", stressErr);
      expect(geomErr).toBeLessThan(1e-9);
      expect(stressErr).toBeLessThan(1e-6);
    });

    it("matches NumPy affine INT8 quantizer & SQNR (dB) (< 1e-6)", () => {
      const q = refs.robotics_edge.int8_quantizer;
      const res = quantizeAffineInt8(q.values, q.clip_min, q.clip_max);
      expect(res.zeroPoint).toBe(q.zero_point);
      expect(res.clippedCount).toBe(q.clipped_count);
      const err = Math.max(
        Math.abs(res.scale - q.scale),
        Math.abs(res.mse - q.mse),
        Math.abs(res.sqnrDb - q.sqnr_db),
        Math.abs(computeSqnrDb(q.values, res.dequantized) - q.sqnr_db)
      );
      recordErr("numpy_affine_int8_sqnr", err);
      expect(err).toBeLessThan(1e-6);
    });
  });

  // -------------------------------------------------------------------------
  // 10. NumPy / SciPy PBDL Extensions (0.10 - 0.12, 1.10 - 1.12, 2.6)
  // -------------------------------------------------------------------------
  describe("10. NumPy / SciPy PBDL Extensions", () => {
    it("matches 1D Burgers forward rollout & 12-step reverse-mode adjoint vs NumPy FD (< 1e-12 / < 1e-7)", () => {
      const b = refs.pbdl.burgers_adjoint;
      const res = backpropBurgersControl(
        b.u0,
        b.actions,
        b.u_target,
        b.nu,
        b.dt,
        b.effort_weight,
        b.lf_alpha,
        b.conv_scale
      );
      const fwdErr = Math.max(
        maxAbsDiff(res.traj[b.t_steps], b.u_final),
        Math.abs(res.loss - b.loss)
      );
      let adjErr = 0;
      b.probes.forEach(([t, i]: number[], idx: number) => {
        adjErr = Math.max(adjErr, Math.abs(res.gradActions[t][i] - b.fd_grads[idx]));
      });
      recordErr("pbdl_burgers_fwd", fwdErr);
      recordErr("pbdl_burgers_adjoint_fd", adjErr);
      expect(fwdErr).toBeLessThan(1e-12);
      expect(adjErr).toBeLessThan(1e-7);
    });

    it("matches scipy.linalg.svd & Half-Inverse Gradient truncation vs clamping (< 1e-11)", () => {
      const h = refs.pbdl.hig_svd;
      const svd = computeSvd(h.J);
      const trunc = computeHigStep(h.J, h.dy, h.tau, "hig_truncate");
      const clamp = computeHigStep(h.J, h.dy, h.tau, "hig_clamp");
      const err = Math.max(
        maxAbsDiff(svd.S, h.singular_values),
        maxAbsDiff(trunc.dx, h.dx_trunc),
        maxAbsDiff(clamp.dx, h.dx_clamp)
      );
      recordErr("pbdl_scipy_hig_svd", err);
      expect(err).toBeLessThan(1e-11);
    });

    it("matches CConv cubic window, odd disk-to-square map & zero net momentum (< 1e-12)", () => {
      const c = refs.pbdl.cconv_momentum;
      const rSamples = [0.0, 0.08, 0.15, 0.22].map((r) => cconvCubicWindow(r, c.radius));
      const mapOut = c.map_probes.flatMap(([dx, dy]: number[]) => mapBallToCube2D(dx, dy, c.radius));
      const pts = c.particles.map(([x, y]: number[]) => ({ x, y, vx: 0, vy: 0, rho: 1 }));
      const forces = computeCconvForces(pts, c.radius, c.kernel, "antisymmetric");
      const err = Math.max(
        maxAbsDiff(rSamples, c.window_samples),
        maxAbsDiff(mapOut, c.map_outputs.flat()),
        maxAbsDiff(forces.fx, c.fx_anti),
        maxAbsDiff(forces.fy, c.fy_anti),
        Math.abs(forces.netMomentumErr - c.net_momentum_err)
      );
      recordErr("pbdl_cconv_momentum", err);
      expect(err).toBeLessThan(1e-12);
      expect(forces.netMomentumErr).toBeLessThan(1e-13);
    });

    it("matches 4-layer RealNVP bijection, log|det J| vs FD & 1D Wasserstein-2 (< 1e-12 / < 1e-8)", () => {
      const r = refs.pbdl.realnvp_w2;
      const z0 = r.z0 as [number, number];
      const fwd = forwardRealNvp(z0, DEFAULT_REALNVP_LAYERS);
      const inv = inverseRealNvp(fwd.x, DEFAULT_REALNVP_LAYERS);
      const rtErr = Math.hypot(inv.z[0] - z0[0], inv.z[1] - z0[1]);
      const ldErr = Math.abs(fwd.logAbsDetJ - r.log_abs_det_j_fd);
      const w2Err = Math.abs(wasserstein2_1d(r.w2_samples_a, r.w2_samples_b) - r.w2_exact);
      const exactErr = Math.max(
        maxAbsDiff(fwd.x, r.x0),
        Math.abs(fwd.logAbsDetJ - r.log_abs_det_j),
        rtErr,
        w2Err
      );
      recordErr("pbdl_realnvp_w2", exactErr);
      recordErr("pbdl_realnvp_logdet_fd", ldErr);
      expect(exactErr).toBeLessThan(1e-12);
      expect(ldErr).toBeLessThan(1e-8);
    });
  });
});
