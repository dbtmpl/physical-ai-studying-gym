import { describe, expect, it } from "vitest";
import {
  buildCovariance2D,
  buildCovariance3D,
  compositeAlphaOrdered,
  computeQuadraticDrift,
  computeTotalImuDrift,
  evaluateWorldModelMetrics,
  mat2Determinant,
  mat2Trace,
  projectGaussianEwa2D,
  projectPinhole,
  renderGaussianScanline1D,
  resolveNewtonGaussianContact,
  runLatentCemPlanner,
  se3FromCameraWorldPose,
  simulateVioTrajectory,
  stepNewtonCloudPhysics,
  transformPointSE3,
  type GaussianPrimitive2D,
  type Mat3
} from "../worldModels";

describe("4.1 SE(3) Projection & VIO Blackout Kinematics", () => {
  it("constructs orthonormal SO(3) rotation and exact pinhole projection", () => {
    const pose = se3FromCameraWorldPose([2, 1, 1.5], Math.PI / 6);
    const { R } = pose;
    // Check R^T R = I
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const dot = R[0][i] * R[0][j] + R[1][i] * R[1][j] + R[2][i] * R[2][j];
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 10);
      }
    }
    const pCam = transformPointSE3(pose, [2 + 3 * Math.cos(Math.PI / 6), 1 + 3 * Math.sin(Math.PI / 6), 1.5]);
    expect(pCam[0]).toBeCloseTo(0, 8);
    expect(pCam[1]).toBeCloseTo(0, 8);
    expect(pCam[2]).toBeCloseTo(3, 8);

    const proj = projectPinhole([0.6, -0.3, 3.0], 500, 320, 240);
    expect(proj.inFront).toBe(true);
    expect(proj.u).toBeCloseTo(500 * (0.6 / 3.0) + 320, 8);
    expect(proj.v).toBeCloseTo(500 * (-0.3 / 3.0) + 240, 8);
  });

  it("scales quadratic blackout drift strictly 4x when duration doubles (Δt -> 2Δt)", () => {
    const bias = 0.35;
    const d1 = computeQuadraticDrift(bias, 1.5);
    const d2 = computeQuadraticDrift(bias, 3.0);
    expect(d2 / d1).toBeCloseTo(4.0, 12);

    const simShort = simulateVioTrajectory({
      imuBias: 0.3,
      blackoutCenter: 5.0,
      blackoutLen: 1.6,
      conformalBrake: false,
      obstacle: { xMin: 5.6, xMax: 6.4, yMin: 1.6, yMax: 2.5 },
      numSteps: 200
    });
    const simDouble = simulateVioTrajectory({
      imuBias: 0.3,
      blackoutCenter: 5.0,
      blackoutLen: 3.2,
      conformalBrake: false,
      obstacle: { xMin: 5.6, xMax: 6.4, yMin: 1.6, yMax: 2.5 },
      numSteps: 200
    });

    expect(simDouble.peakDriftM / simShort.peakDriftM).toBeGreaterThan(3.9);
    expect(simDouble.peakDriftM / simShort.peakDriftM).toBeLessThan(4.05);
  });

  it("includes (1/6) g b_g dt^3 gyro gravity-tilt drift, keeps causal covariance independent of true bias, and detects underestimated Q inconsistency", () => {
    const ba = 0.2;
    const bg = 0.015;
    const dt = 3.0;
    const expectedTotal = 0.5 * ba * dt * dt + (1 / 6) * 9.81 * bg * dt * dt * dt;
    expect(computeTotalImuDrift(ba, bg, dt)).toBeCloseTo(expectedTotal, 10);

    const simLowBias = simulateVioTrajectory({
      imuBias: 0.1,
      gyroBiasRadS: 0.01,
      blackoutCenter: 5.0,
      blackoutLen: 3.0,
      conformalBrake: false,
      obstacle: { xMin: 5.6, xMax: 6.4, yMin: 1.6, yMax: 2.5 },
      numSteps: 150
    });
    const simHighBias = simulateVioTrajectory({
      imuBias: 0.55,
      gyroBiasRadS: 0.01,
      blackoutCenter: 5.0,
      blackoutLen: 3.0,
      conformalBrake: false,
      obstacle: { xMin: 5.6, xMax: 6.4, yMin: 1.6, yMax: 2.5 },
      numSteps: 150
    });

    // Strictly causal covariance P_{k+1} = F P_k F^T + Q must NOT read hidden true imuBias!
    expect(simHighBias.peakCov2SigmaM).toBeCloseTo(simLowBias.peakCov2SigmaM, 10);
    // Real EKF loop-closure update contracts error back near zero after blackout exit
    expect(simHighBias.samples[simHighBias.samples.length - 1].quadraticDriftM).toBeLessThan(0.05);

    const underQ = simulateVioTrajectory({
      imuBias: 0.45,
      gyroBiasRadS: 0.015,
      blackoutCenter: 5.0,
      blackoutLen: 3.2,
      conformalBrake: false,
      underestimatedQ: true,
      obstacle: { xMin: 5.6, xMax: 6.4, yMin: 1.6, yMax: 2.5 },
      numSteps: 150
    });
    expect(underQ.peakCov2SigmaM).toBeLessThan(simHighBias.peakCov2SigmaM * 0.5);
    expect(underQ.inconsistentSteps).toBeGreaterThan(10);
    expect(underQ.peakNees).toBeGreaterThan(5.99);
  });
});

describe("4.2 3DGS Covariance Factorization, EWA & Alpha Compositing", () => {
  it("keeps factored covariance Σ = R S S^T R^T strictly positive definite for any scale/angle", () => {
    const anglesDeg = [-135, -45, 0, 27, 90, 163];
    const scales: [number, number][] = [
      [0.12, 0.05],
      [1.8, 0.4],
      [0.02, 0.9]
    ];

    for (const deg of anglesDeg) {
      const rad = (deg * Math.PI) / 180;
      for (const [sx, sy] of scales) {
        const cov = buildCovariance2D(sx, sy, rad);
        expect(cov[0][1]).toBeCloseTo(cov[1][0], 12);
        const det = mat2Determinant(cov);
        const tr = mat2Trace(cov);
        expect(det).toBeGreaterThan(0);
        expect(tr).toBeGreaterThan(0);
        expect(det).toBeCloseTo(sx * sx * sy * sy, 10);
        expect(tr).toBeCloseTo(sx * sx + sy * sy, 10);
      }
    }

    const cov3 = buildCovariance3D([0.8, 0.3, 0.15], 0.7, -0.3);
    const I3: Mat3 = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ];
    const ewa2 = projectGaussianEwa2D(cov3, I3, [0.4, -0.2, 3.5], 400, 400);
    expect(mat2Determinant(ewa2)).toBeGreaterThan(0);
    expect(mat2Trace(ewa2)).toBeGreaterThan(0);
  });

  it("ensures alpha compositing weights sum to <= 1 and front-to-back depth order matters", () => {
    const frontRedFirst = compositeAlphaOrdered([
      { id: "red", depth: 2.0, alpha: 0.75, rgb: [230, 60, 60] },
      { id: "blue", depth: 4.0, alpha: 0.85, rgb: [40, 120, 220] }
    ]);
    const frontBlueFirst = compositeAlphaOrdered([
      { id: "red", depth: 5.0, alpha: 0.75, rgb: [230, 60, 60] },
      { id: "blue", depth: 2.0, alpha: 0.85, rgb: [40, 120, 220] }
    ]);

    expect(frontRedFirst.totalWeight).toBeLessThanOrEqual(1.0 + 1e-12);
    expect(frontRedFirst.totalWeight + frontRedFirst.finalTransmittance).toBeCloseTo(1.0, 10);
    // Front-to-back order strongly affects the final composited color
    expect(frontRedFirst.rgb[0]).toBeGreaterThan(frontBlueFirst.rgb[0] + 80);
    expect(frontBlueFirst.rgb[2]).toBeGreaterThan(frontRedFirst.rgb[2] + 80);

    const gaussians: GaussianPrimitive2D[] = [
      { id: "g1", label: "Blue", mean: [3.2, 0.0], scaleMajor: 0.45, scaleMinor: 0.22, angleDeg: 15, opacity: 0.85, rgb: [42, 120, 214], hex: "#2a78d6" },
      { id: "g2", label: "Orange", mean: [4.2, 0.1], scaleMajor: 0.5, scaleMinor: 0.25, angleDeg: -25, opacity: 0.8, rgb: [235, 104, 52], hex: "#eb6834" }
    ];
    const scanline = renderGaussianScanline1D(gaussians, [0, 0], 0, 24, 32);
    for (const px of scanline.pixels) {
      const wSum = px.contributions.reduce((acc, c) => acc + c.weight, 0);
      expect(wSum).toBeLessThanOrEqual(1.0 + 1e-12);
      expect(wSum + px.finalTransmittance).toBeCloseTo(1.0, 10);
    }
  });

  it("produces zero contact force in vanilla mode vs Newton push in coupled mode", () => {
    const ghost = resolveNewtonGaussianContact({
      probePos: [2.0, 0.0],
      probeRadius: 0.35,
      proxyPos: [2.3, 0.0],
      proxyRadius: 0.45,
      physicsCoupled: false
    });
    expect(ghost.inContact).toBe(true);
    expect(ghost.contactForceN).toBe(0);
    expect(ghost.deltaCloud).toEqual([0, 0]);

    const newton = resolveNewtonGaussianContact({
      probePos: [2.0, 0.0],
      probeRadius: 0.35,
      proxyPos: [2.3, 0.0],
      proxyRadius: 0.45,
      physicsCoupled: true
    });
    expect(newton.inContact).toBe(true);
    expect(newton.contactForceN).toBeGreaterThan(50);
    expect(newton.deltaCloud[0]).toBeCloseTo(0.5, 6);
  });

  it("uses damped Velocity-Verlet restitution (< 1) and Coulomb friction stopping without energy creation or spring-back", () => {
    // Cloud moving left at 2.0 m/s strikes stationary probe -> damped bounce loses kinetic energy
    const bounce = stepNewtonCloudPhysics({
      cloudOffset: [0, 0],
      cloudVel: [-2.0, 0],
      baseProxyCenter: [2.3, 0],
      probePos: [0.89, 0],
      probeVel: [0, 0],
      probeRadius: 0.38,
      proxyRadius: 1.05,
      physicsCoupled: true,
      dt: 0.016,
      restitution: 0.35
    });
    const speedAfter = Math.hypot(bounce.vel[0], bounce.vel[1]);
    expect(bounce.vel[0]).toBeGreaterThan(0); // bounced back right
    expect(speedAfter).toBeLessThan(2.0 * 0.4); // strictly dissipative (no energy creation)

    // Free sliding under tabletop Coulomb friction comes to complete rest and stays displaced (no spring-back)
    let state = { offset: [0.4, 0] as [number, number], vel: [1.5, 0] as [number, number] };
    for (let i = 0; i < 80; i++) {
      const next = stepNewtonCloudPhysics({
        cloudOffset: state.offset,
        cloudVel: state.vel,
        baseProxyCenter: [2.3, 0],
        probePos: [-3.0, 0],
        probeRadius: 0.38,
        proxyRadius: 1.05,
        physicsCoupled: true,
        dt: 0.016
      });
      state = { offset: next.offset, vel: next.vel };
    }
    expect(Math.hypot(state.vel[0], state.vel[1])).toBe(0);
    expect(state.offset[0]).toBeGreaterThan(0.55);
  });
});

describe("4.3 World Models: JEPA Collapse & Latent CEM MPC", () => {
  it("collapses latent variance sharply when EMA/stop-grad is disabled", () => {
    const healthy = evaluateWorldModelMetrics({
      family: "jepa",
      noiseLevel: 0.7,
      horizon: 10,
      disableEma: false
    });
    const collapsed = evaluateWorldModelMetrics({
      family: "jepa",
      noiseLevel: 0.7,
      horizon: 10,
      disableEma: true
    });

    expect(healthy.collapsed).toBe(false);
    expect(healthy.latentVariance).toBeGreaterThan(0.8);
    expect(collapsed.collapsed).toBe(true);
    expect(collapsed.latentVariance).toBeLessThan(0.05);
    expect(collapsed.physicalStateError).toBeGreaterThan(healthy.physicalStateError * 5);
  });

  it("reaches closer to goal via CEM MPC than random unoptimized rollouts", () => {
    const plan = runLatentCemPlanner({
      start: [1.2, 2.7],
      goal: [8.6, 2.8],
      obstacleCenter: [4.8, 2.75],
      obstacleRadius: 0.85,
      horizon: 12,
      family: "jepa",
      noiseLevel: 0.4,
      disableEma: false
    });

    expect(plan.collapsed).toBe(false);
    expect(plan.optimalDist).toBeLessThan(plan.randomBaselineDist);
    expect(plan.optimalDist).toBeLessThan(1.0);
    expect(plan.optimalPlan.hitObstacle).toBe(false);
  });

  it("supports MPPI softmax importance weighting (weights sum to 1) and discovers obstacle detour", () => {
    const mppi = runLatentCemPlanner({
      start: [1.2, 2.7],
      goal: [8.6, 2.8],
      obstacleCenter: [4.8, 2.75],
      obstacleRadius: 0.85,
      horizon: 12,
      family: "jepa",
      noiseLevel: 0.4,
      disableEma: false,
      planner: "mppi"
    });

    expect(mppi.planner).toBe("mppi");
    expect(mppi.mppiWeights).toBeDefined();
    const wSum = mppi.mppiWeights!.reduce((acc, w) => acc + w, 0);
    expect(wSum).toBeCloseTo(1.0, 10);
    expect(mppi.mppiWeights!.every((w) => w >= 0)).toBe(true);
    expect(mppi.optimalDist).toBeLessThan(1.0);
    expect(mppi.optimalPlan.hitObstacle).toBe(false);

    const rssm = evaluateWorldModelMetrics({ family: "rssm", noiseLevel: 0.75, horizon: 12, disableEma: false });
    const jepa = evaluateWorldModelMetrics({ family: "jepa", noiseLevel: 0.75, horizon: 12, disableEma: false });
    expect(jepa.subspaceSnr).toBeGreaterThan(rssm.subspaceSnr * 5);
    expect(jepa.aleatoricPixelWaste).toBeLessThan(rssm.aleatoricPixelWaste * 0.25);
  });
});
