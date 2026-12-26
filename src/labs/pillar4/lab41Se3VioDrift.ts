import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeFrustumRays,
  evaluateFlightPath,
  projectPinhole,
  se3FromCameraWorldPose,
  simulateVioTrajectory,
  transformPointSE3,
  type Vec3,
  type VioObstacleBox,
  type VioSimulationResult
} from "../../sim/worldModels";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

interface Landmark3D {
  id: string;
  pos: Vec3;
  color: string;
}

export interface Lab41Sim {
  blackoutCenter: number;
  blackoutLen: number;
  lastParamBlackoutLen: number;
  droneTime: number;
  obstacle: VioObstacleBox;
  landmarks: Landmark3D[];
  lastShowSensor: boolean;
  lastInner?: SafeRect;
}

const WORLD_X_MIN = 0.2;
const WORLD_X_MAX = 11.4;
const WORLD_Y_MIN = -2.2;
const WORLD_Y_MAX = 3.2;

function getEffectiveBlackoutLen(sim: Lab41Sim, params: LabParams): number {
  const paramLen = Number(params.blackoutLen ?? 2.4);
  if (Math.abs(paramLen - sim.lastParamBlackoutLen) > 1e-4) {
    sim.blackoutLen = paramLen;
    sim.lastParamBlackoutLen = paramLen;
  }
  return clamp(sim.blackoutLen, 0.5, 5.0);
}

function runVioFromState(sim: Lab41Sim, params: LabParams): VioSimulationResult {
  const imuBias = Number(params.imuBias ?? 0.26);
  const gyroBiasRadS = Number(params.gyroBias ?? 0.008);
  const blackoutLen = getEffectiveBlackoutLen(sim, params);
  const conformalBrake = Boolean(params.conformalBrake ?? true);
  const underestimatedQ = Boolean(params.underestimatedQ ?? false);
  return simulateVioTrajectory({
    imuBias,
    gyroBiasRadS,
    blackoutCenter: sim.blackoutCenter,
    blackoutLen,
    conformalBrake,
    underestimatedQ,
    obstacle: sim.obstacle,
    numSteps: 100
  });
}

function sampleAtTime(simRes: VioSimulationResult, t: number) {
  const idx = clamp(Math.round((t / 10.0) * (simRes.samples.length - 1)), 0, simRes.samples.length - 1);
  return simRes.samples[idx];
}

function computeArenaLayout(safe: SafeRect) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(120, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);
  return { x, y, w, h };
}

function approxArenaInner(arena: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = arena.h < 148;
  const isNarrowW = arena.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const x = arena.x + pad;
  const y = arena.y + headerH;
  const w = Math.max(40, arena.w - pad * 2);
  const h = Math.max(40, arena.h - headerH - pad);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: arena.w,
    fullH: arena.h
  };
}

function makeWorldMapper(inner: SafeRect, showSensor = true) {
  const reserveBot = showSensor
    ? clamp(Math.round(inner.h * 0.30), 62, 102)
    : 28;
  const mapX = inner.x + 8;
  const mapY = inner.y + 8;
  const mapW = Math.max(80, inner.w - 16);
  const mapH = Math.max(48, inner.h - reserveBot - 12);

  const worldSpanX = WORLD_X_MAX - WORLD_X_MIN;
  const worldSpanY = WORLD_Y_MAX - WORLD_Y_MIN;
  const scale = Math.min(mapW / worldSpanX, mapH / worldSpanY);
  const drawnW = worldSpanX * scale;
  const drawnH = worldSpanY * scale;
  const ox = mapX + (mapW - drawnW) * 0.5;
  const oy = mapY + (mapH - drawnH) * 0.5;

  const toPx = (wx: number, wy: number): [number, number] => [
    ox + (wx - WORLD_X_MIN) * scale,
    oy + (WORLD_Y_MAX - wy) * scale
  ];
  const toWorldX = (px: number): number =>
    clamp(WORLD_X_MIN + (px - ox) / scale, WORLD_X_MIN, WORLD_X_MAX);

  return { toPx, toWorldX, scale, mapRect: { x: ox, y: oy, w: drawnW, h: drawnH } };
}

const Lab41Inspector: React.FC<LabInspectorProps<Lab41Sim>> = ({ sim, params }) => {
  const vio = runVioFromState(sim, params);
  const cur = sampleAtTime(vio, sim.droneTime);

  const w = 280;
  const h = 136;
  const padL = 32;
  const padR = 12;
  const padT = 16;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxY = 4.5;
  const xOfT = (t: number) => padL + (t / 10.0) * plotW;
  const yOfErr = (e: number) => padT + plotH - clamp(e / maxY, 0, 1) * plotH;

  const quadPts = vio.samples
    .map((s) => `${xOfT(s.t).toFixed(1)},${yOfErr(s.quadraticDriftM).toFixed(1)}`)
    .join(" ");
  const accelPts = vio.samples
    .map((s) => `${xOfT(s.t).toFixed(1)},${yOfErr(s.accelOnlyDriftM).toFixed(1)}`)
    .join(" ");
  const covPts = vio.samples
    .map((s) => `${xOfT(s.t).toFixed(1)},${yOfErr(s.cov2SigmaM).toFixed(1)}`)
    .join(" ");
  const linPts = vio.samples
    .map((s) => `${xOfT(s.t).toFixed(1)},${yOfErr(s.linearRefM).toFixed(1)}`)
    .join(" ");

  const bx1 = xOfT(vio.blackoutStart);
  const bx2 = xOfT(vio.blackoutEnd);
  const cx = xOfT(cur.t);
  const cy = yOfErr(cur.quadraticDriftM);

  const clearColor = vio.brakeTriggered ? PALETTE.red : PALETTE.green;

  return React.createElement(
    "div",
    { className: "pe-inspector-body" },
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${w} ${h}`,
        style: { width: "100%", height: "auto", display: "block" }
      },
      React.createElement(
        "defs",
        null,
        React.createElement(
          "clipPath",
          { id: "lab41-drift-clip" },
          React.createElement("rect", { x: padL, y: padT, width: plotW, height: plotH })
        )
      ),
      React.createElement("rect", {
        x: padL,
        y: padT,
        width: plotW,
        height: plotH,
        rx: 4,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      React.createElement(
        "g",
        { clipPath: "url(#lab41-drift-clip)" },
        React.createElement("rect", {
          x: bx1,
          y: padT,
          width: Math.max(2, bx2 - bx1),
          height: plotH,
          fill: "rgba(227, 73, 72, 0.12)"
        }),
        React.createElement("line", {
          x1: padL,
          y1: yOfErr(2.2),
          x2: padL + plotW,
          y2: yOfErr(2.2),
          stroke: PALETTE.line,
          strokeDasharray: "3 3"
        }),
        React.createElement("polyline", {
          points: linPts,
          fill: "none",
          stroke: PALETTE.mute,
          strokeWidth: 1.3,
          strokeDasharray: "4 3"
        }),
        React.createElement("polyline", {
          points: accelPts,
          fill: "none",
          stroke: PALETTE.amber,
          strokeWidth: 1.3,
          strokeDasharray: "2 2"
        }),
        React.createElement("polyline", {
          points: covPts,
          fill: "none",
          stroke: vio.inconsistentSteps > 0 ? PALETTE.red : PALETTE.blue,
          strokeWidth: 1.5,
          strokeDasharray: "5 2"
        }),
        React.createElement("polyline", {
          points: quadPts,
          fill: "none",
          stroke: PALETTE.orange,
          strokeWidth: 2.2
        }),
        React.createElement("line", {
          x1: cx,
          y1: padT,
          x2: cx,
          y2: padT + plotH,
          stroke: PALETTE.blue,
          strokeWidth: 1.1,
          strokeDasharray: "2 2"
        }),
        React.createElement("circle", {
          cx,
          cy,
          r: 3.5,
          fill: PALETTE.red,
          stroke: "#ffffff",
          strokeWidth: 1.2
        })
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + 6, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end", fontFamily: "ui-monospace, monospace" },
        "4.5"
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: yOfErr(2.2) + 3, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end", fontFamily: "ui-monospace, monospace" },
        "2.2"
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + plotH, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end", fontFamily: "ui-monospace, monospace" },
        "0"
      ),
      React.createElement(
        "text",
        { x: padL, y: h - 7, fontSize: 8.5, fill: PALETTE.sub },
        "0s"
      ),
      React.createElement(
        "text",
        { x: (bx1 + bx2) * 0.5, y: padT + 10, fontSize: 8, fill: PALETTE.red, textAnchor: "middle", fontWeight: 600 },
        "Blackout"
      ),
      React.createElement(
        "text",
        { x: padL + plotW, y: h - 7, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        "10s"
      ),
      React.createElement(
        "text",
        { x: padL + 4, y: padT + 10, fontSize: 7.5, fill: PALETTE.orange, fontWeight: 600 },
        "Δp (½bₐt²+⅙gb_gt³) vs 2σ"
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          marginTop: 6,
          padding: "5px 9px",
          borderRadius: 8,
          background: vio.inconsistentSteps > 0 ? "rgba(227,73,72,0.08)" : "rgba(42,120,214,0.08)",
          border: `1px solid ${(vio.inconsistentSteps > 0 ? PALETTE.red : PALETTE.blue)}44`,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 10.5
        }
      },
      React.createElement(
        "span",
        { style: { fontWeight: 600, color: vio.inconsistentSteps > 0 ? PALETTE.red : PALETTE.blue } },
        vio.inconsistentSteps > 0 ? "OVERCONFIDENT Q (Δp > 2σ)" : "CAUSAL EKF CONSISTENT"
      ),
      React.createElement(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
        `NEES ${vio.peakNees.toFixed(1)}`
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          marginTop: 8,
          padding: "7px 10px",
          borderRadius: 8,
          background: vio.brakeTriggered ? "rgba(227,73,72,0.08)" : "rgba(27,175,122,0.08)",
          border: `1px solid ${clearColor}44`,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 11.5
        }
      },
      React.createElement(
        "span",
        { style: { fontWeight: 600, color: clearColor } },
        vio.brakeTriggered ? "SAFE HOVER BRAKE" : "CONFORMAL TUBE CLEAR"
      ),
      React.createElement(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
        `margin ${vio.minClearanceM.toFixed(2)} m`
      )
    )
  );
};

export const lab41Se3VioDrift: LabDefinition<Lab41Sim> = {
  slug: "se3-vio-drift",
  code: "4.1",
  pillarId: "pillar4",
  previewKind: "frustum",
  title: "SE(3) Projection, VIO & Blackout Drift",
  shortTitle: "SE(3) & VIO Drift",
  subtitle: "Rigid-body SE(3) pinhole reprojection, IMU bias quadratic drift ½bₐΔt², and conformal hover brakes.",
  tags: ["Physics Theory", "Robotics", "Foundational"],
  controlsSummary: "Drag Blackout Center, Δt Width, or Drone Pose; tune IMU bias, focal length, and conformal safety brake.",
  landmarkPapers: ["sola2017", "tibshirani2019", "asyncvla2026"],
  hasTransport: true,
  defaultParams: {
    imuBias: 0.26,
    gyroBias: 0.008,
    focalPx: 420,
    blackoutLen: 2.4,
    conformalBrake: true,
    underestimatedQ: false
  },
  controls: [
    {
      kind: "slider",
      key: "imuBias",
      label: "IMU Accel Bias (bₐ)",
      min: 0.02,
      max: 0.60,
      step: 0.02,
      unit: "m/s²"
    },
    {
      kind: "slider",
      key: "gyroBias",
      label: "Gyro Bias (b_g Tilt)",
      min: 0.0,
      max: 0.025,
      step: 0.002,
      unit: "rad/s",
      format: (v) => v.toFixed(3)
    },
    {
      kind: "slider",
      key: "focalPx",
      label: "Focal Length (f)",
      min: 200,
      max: 800,
      step: 20,
      unit: "px"
    },
    {
      kind: "slider",
      key: "blackoutLen",
      label: "Blackout Duration (Δt)",
      min: 0.5,
      max: 5.0,
      step: 0.1,
      unit: "s",
      format: (v) => v.toFixed(1)
    },
    {
      kind: "toggle",
      key: "conformalBrake",
      label: "Conformal Safety Tube Hover",
      onLabel: "Active",
      offLabel: "Off"
    },
    {
      kind: "toggle",
      key: "underestimatedQ",
      label: "Underestimated Q (Overconfident)",
      onLabel: "Overconfident (Small Q)",
      offLabel: "Calibrated Q"
    }
  ],
  presets: [
    {
      id: "nominal-vio",
      label: "Nominal Daylight VIO",
      description: "Low IMU bias with short blackout keeps causal covariance tight and clears the wall.",
      params: { imuBias: 0.08, gyroBias: 0.003, focalPx: 440, blackoutLen: 1.2, conformalBrake: true, underestimatedQ: false }
    },
    {
      id: "tunnel-blackout",
      label: "Long Blackout Explosion",
      description: "3.4 s blackout triggers quadratic + cubic gravity-tilt drift and Safe Hover Brake.",
      params: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: true, underestimatedQ: false }
    },
    {
      id: "overconfident-q",
      label: "Overconfident Q Failure",
      description: "Underestimated process noise Q shrinks 2σ tube below true drift, causing inconsistent NEES.",
      params: { imuBias: 0.36, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: true, underestimatedQ: true }
    },
    {
      id: "telephoto-narrow",
      label: "Telephoto Narrow FOV",
      description: "780 px focal length narrows frustum rays so landmarks exit the sensor strip early.",
      params: { imuBias: 0.22, gyroBias: 0.006, focalPx: 780, blackoutLen: 2.0, conformalBrake: true, underestimatedQ: false }
    }
  ],
  introPages: [
    {
      id: "intro-1-blindfold",
      kicker: "Kinematics & Sensors",
      title: "How Drones Keep Their Bearings When Cameras Go Dark",
      body: "Try walking blindfolded down a long hallway while counting your own steps. Even if every step feels straight, tiny biases in stride length and direction slowly bend your imagined path toward the wall. A quadrotor drone flying into a dark or dusty tunnel faces the exact same physical navigation puzzle once its camera can no longer see the room.\n\nLook at the top-down flight arena on screen right now, measured in meters across a 10-second flight. The dashed gray line is the drone's **real physical trajectory** curving smoothly from left to right. The solid colored path is the drone's **onboard position belief**, which stays locked in green while landmarks are visible and curves off course in red inside the shaded camera blackout corridor. Notice the crucial physical distinction: the real drone never teleports or magically swerves, because only its internal estimator belief is drifting away from reality. Next, we zoom in on how clear-daylight camera views keep that belief pinned down.",
      callout: "Dashed gray marks the real physical drone path, while solid red marks its onboard position belief curving off course during camera blackout.",
      presetPatch: {
        imuBias: 0.24,
        gyroBias: 0.008,
        focalPx: 420,
        blackoutLen: 2.4,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleLayers: ["arena", "blackout"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.50, ny: 0.44 }
    },
    {
      id: "intro-2-camera-strip",
      kicker: "Visual Anchors",
      title: "Camera Viewing Cones, Landmarks, and the Sensor Strip",
      body: "Slide 1 showed how quickly an onboard position estimate wanders once vision disappears. To understand how navigation stays accurate in daylight, we look at the fixed visual anchors surrounding the corridor. A **landmark** is a recognizable, stationary 3D feature in the world, such as a doorway corner or wall marker, drawn here as the colored diamonds `L1` through `L6`.\n\nThe dashed blue wedge extending ahead of the drone is its camera's **field of view**, or `FOV`, meaning the angular slice of space the lens can capture at one instant. Below the corridor sits a horizontal **1D pinhole sensor strip**, which acts like a single row of camera pixels. Whenever a straight sightline from a diamond passes inside the blue wedge, a matching colored dot lights up on the sensor strip. Why do we need these dots? Because tracking how fixed landmarks slide across pixel rows lets the drone measure both its position and its heading continuously. Next, we see the exact coordinate geometry that turns 3D world diamonds into 1D pixel locations.",
      callout: "Only stationary landmarks inside the blue viewing wedge project onto colored pixel dots along the bottom pinhole sensor strip.",
      presetPatch: {
        imuBias: 0.1,
        gyroBias: 0.004,
        focalPx: 420,
        blackoutLen: 1.0,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleLayers: ["arena", "sensor"],
      focusHandles: [],
      hudIndices: [4, 0],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-3-se3-frame",
      kicker: "Camera Geometry",
      title: "SE(3) Coordinate Frames and Telephoto Anchor Loss",
      body: "Slide 2 showed sightlines landing as dots on the bottom pixel strip, but the drone must compute those pixel coordinates from its own moving body pose. A **rigid 3D pose** in $SE(3)$ combines a 3D rotation matrix $R_{cw}$ and a 3D translation shift $\\mathbf{t}_{cw}$ that rewrite any world landmark $\\mathbf{p}_w$ into the camera's local frame $\\mathbf{p}_c = (x_c, y_c, z_c)$. Here $x_c$ measures sideways offset in meters and $z_c$ measures forward depth in front of the lens.\n\nA **pinhole camera model** projects that ray onto horizontal pixel coordinate $u = f (x_c / z_c) + c_x$, where $f$ is the lens **focal length** in pixels and $c_x$ is the image center pixel. Why is focal length such an interesting design tradeoff? Raising focal length zooms in on distant detail in front of the nose, just like a telephoto lens on a handheld camera. On screen right now, that longer lens narrows the blue viewing cone so outer anchors like `L5` fall completely outside the strip, leaving far fewer visual references to lock down heading. Next, we see what happens when every visual anchor vanishes at once.",
      callout: "A longer focal length zooms in on the center yet narrows the viewing cone, pushing outer landmarks like L5 off the sensor strip.",
      presetPatch: {
        imuBias: 0.1,
        gyroBias: 0.004,
        focalPx: 640,
        blackoutLen: 1.0,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleLayers: ["arena", "sensor"],
      focusHandles: [],
      hudIndices: [4, 0],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.52, ny: 0.56 }
    },
    {
      id: "intro-4-imu-accel-gyro",
      kicker: "Inertial Dead Reckoning",
      title: "Accelerometer Bias and Quadratic Blackout Drift",
      body: "Cameras typically run at `30` frames per second and fail completely in smoke, glare, or dark tunnels. To bridge the gaps between frames, drones carry an **inertial measurement unit**, or `IMU`, a tiny chip running at `200` to `1000` Hz. It pairs an **accelerometer** (which senses linear pushes in $\\text{m/s}^2$) with a **gyroscope** (which senses spin rate in $\\text{rad/s}$). Combining camera landmarks with fast inertial readings is called **visual-inertial odometry**, or `VIO`.\n\nInside the red blackout corridor on screen, the sensor strip goes blank and the drone relies purely on **dead reckoning**, meaning it updates position by adding up raw inertial measurements alone. Real silicon accelerometers always carry a small constant offset called **accelerometer bias** $b_a$, which feels to the estimator like a steady phantom push. Integrating a constant fake push once creates a linearly growing velocity error $b_a \\Delta t$, and integrating that velocity error again bends position error quadratically as $\\frac{1}{2} b_a \\Delta t^2$. Because time $\\Delta t$ is squared, doubling a blackout quadruples position drift. Next, we uncover an even faster drift mechanism hidden inside the gyroscope.",
      callout: "Constant accelerometer bias acts like a phantom push, so doubling blackout time quadruples pure accelerometer position drift.",
      presetPatch: {
        imuBias: 0.30,
        gyroBias: 0.0,
        focalPx: 420,
        blackoutLen: 2.6,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleLayers: ["arena", "sensor", "blackout"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
    },
    {
      id: "intro-5-gravity-tilt",
      kicker: "Gravity-Tilt Coupling",
      title: "Why Tiny Gyroscope Bias Creates Cubic Drift",
      body: "Slide 4 isolated accelerometer bias $b_a$, which already grew quadratically with blackout time $\\Delta t$. Surprisingly, an almost imperceptible **gyroscope bias** $b_g$ (measured in radians per second of false spin) is often far deadlier over multi-second blackouts. Why does a tiny spin offset bend position so violently? Because an accelerometer physically senses specific force, meaning it cannot distinguish sideways acceleration from Earth's gravity pull ($g \\approx 9.81\\text{ m/s}^2$) unless the drone knows exactly which way is down.\n\nWhen gyroscope bias $b_g$ goes uncorrected without camera horizons, the drone's estimated tilt angle drifts linearly as $b_g \\Delta t$. Subtracting gravity along that slightly tilted direction leaks a growing horizontal phantom acceleration equal to $g b_g \\Delta t$. Integrating that ramp twice into velocity and position creates **cubic drift** equal to $\\frac{1}{6} g b_g \\Delta t^3$. Doubling a dark tunnel multiplies that tilt-induced position error by `8x`, bending the red path sharply upward on screen. Next, we see how an estimator tracks how uncertain its belief has become and brakes before hitting a wall.",
      callout: "Tilt error leaks Earth's gravity horizontally into position as a cubic curve, so doubling blackout duration multiplies gyro-induced drift by 8x.",
      presetPatch: {
        imuBias: 0.30,
        gyroBias: 0.012,
        focalPx: 420,
        blackoutLen: 3.0,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleLayers: ["arena", "sensor", "blackout"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
    },
    {
      id: "intro-6-eskf-nees",
      kicker: "Uncertainty & Safety",
      title: "ESKF 2σ Ellipses, NEES Honesty, and Conformal Hover Brakes",
      body: "During real flight, a drone never gets to peek at the dashed gray truth curve, so it must estimate its own uncertainty causally from sensor specs alone. An **Error-State Kalman Filter**, or `ESKF`, tracks a 7-number vector of small position, velocity, tilt, and bias errors alongside a covariance matrix $P$ driven by assumed sensor process noise $Q$. On screen, those orange and green ovals show the filter's $2\\sigma$ **uncertainty ellipses**, marking where a Gaussian model expects `95%` of true positions to lie.\n\nHow do engineers audit whether those bubbles tell the truth? In bench tests with ground truth, we compute **Normalized Estimation Error Squared**, or `NEES`, which divides squared true position error by predicted variance $P_{pp}$. Unlike `NIS` (which checks live camera residuals without ground truth), 2D `NEES` should stay below the `95%` chi-squared ceiling of `5.99` when $Q$ is honest. Because real gusts and sensor shifts can still break Gaussian assumptions near solid obstacles, **split-conformal calibration** multiplies the filter's spread $\\hat{\\sigma}_t$ by an empirical quantile $q_{1-\\alpha}$ from held-out flight logs. The resulting dashed blue rings expand around the drone and trigger a **Safe Hover Brake** before touching `WALL`, connecting straight to conformal safety layers in [Lab 0.3](#lab=adjoints-and-conformal). Now you will take the controls across all four stages.",
      callout: "Honest ESKF ellipses keep NEES below 5.99, while dashed blue conformal rings inflate them into a finite-sample collision shield around WALL.",
      presetPatch: {
        imuBias: 0.34,
        gyroBias: 0.012,
        focalPx: 420,
        blackoutLen: 3.0,
        conformalBrake: true,
        underestimatedQ: false
      },
      visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
      focusHandles: [],
      hudIndices: [2, 3, 5],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.54, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "se3-frames",
      title: "SE(3) Camera Frames & Pinhole FOV",
      body: "We begin in clear daylight before any visual blackout occurs, linking straight back to the camera geometry from Slides 2 and 3. Right now, a rigid $SE(3)$ coordinate transform rotates and shifts each stationary 3D diamond landmark into the drone's moving lens frame, and pinhole projection maps those rays onto pixel dots along the bottom sensor strip.\n\nWith the starting wide-angle lens, peripheral landmarks along both walls remain safely inside the blue viewing wedge, giving strong angular leverage against heading drift. Explore what happens when you switch toward a narrow telephoto lens: zoom in until the viewing cone tightens enough to push outer landmark `L5` completely off the sensor strip, and watch the horizontal `FOV` readout shrink on the HUD.",
      tryPrompt:
        "Narrow the camera lens toward a telephoto viewing cone (or scrub the **Drone** handle along the corridor) until peripheral landmark `L5` drops completely off the bottom pinhole sensor strip.",
      presetPatch: {
        imuBias: 0.1,
        gyroBias: 0.004,
        focalPx: 320,
        blackoutLen: 1.0,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleControls: ["focalPx"],
      visibleLayers: ["arena", "sensor"],
      focusHandles: ["drone"],
      hudIndices: [4, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.16, nx: 0.52, ny: 0.58 },
      goal: {
        prompt: "Zoom the lens into a narrow telephoto field of view so peripheral landmark L5 exits the pinhole sensor strip.",
        hint: "Increase the focal length slider to tighten the blue camera wedge until the rightmost edge landmark leaves the pixel strip.",
        check: (_sim, params) => Number(params.focalPx ?? 320) >= 640,
        progressText: (_sim, params) => {
          const f = Number(params.focalPx ?? 320);
          const fov = ((Math.atan(160 / f) * 180) / Math.PI) * 2;
          return `f = ${f.toFixed(0)} px · FOV ${fov.toFixed(0)}° · ${f >= 640 ? "L5 out of FOV" : "L5 still inside wide cone"}`;
        },
        insight:
          "A longer focal length magnifies center pixels at the cost of narrowing the field of view and losing peripheral landmarks that constrain rotation."
      },
      takeaway:
        "Rigid SE(3) transforms map 3D landmarks into the camera frame, where a longer focal length narrows FOV and sacrifices edge anchors.",
      whyExplanation:
        "You just tested the geometric tradeoff in pinhole projection $u = f (x_c / z_c) + c_x$. Scaling up $f$ spreads small angles across more pixels, which improves center resolution yet shrinks the angular cone that fits onto a fixed-width sensor. Losing wide-angle edge features like `L5` weakens rotation observability during fast maneuvers, explaining why VIO drones usually prefer wide-angle global-shutter lenses.",
      formalization: {
        label: "SE(3) Transform & Pinhole Projection",
        formula:
          "\\mathbf{p}_c = R_{cw}\\mathbf{p}_w + \\mathbf{t}_{cw}, \\qquad u = f\\frac{x_c}{z_c} + c_x",
        note: "World-to-camera pose $(R_{cw}, \\mathbf{t}_{cw}) \\in SE(3)$ moves landmarks in front of the lens ($z_c > 0$) before focal length $f$ scales the ray angle onto pixel $u$.",
        citations: ["sola2017"]
      }
    },
    {
      id: "blackout-quadratic",
      title: "Visual Blackout: Quadratic + Cubic IMU Drift",
      bridgePages: [
        {
          id: "bridge-fov-to-blackout",
          kicker: "Concept Bridge",
          title: "What Happens When All Visual Landmarks Vanish?",
          body: "Step 1 showed how shrinking the viewing cone drops individual outer landmarks. Now consider the extreme case where smoke, glare, or an unlit tunnel removes every visual landmark at once for several seconds. With zero pixel updates arriving, the drone's estimator must integrate raw inertial readings blind.\n\nWhy does blind flight degrade so much faster than steady linear pacing? First, constant accelerometer bias $b_a$ acts like an unmeasured steady push, so double-integrating it bends position error quadratically as $\\frac{1}{2} b_a \\Delta t^2$. Second, tiny gyroscope bias $b_g$ tilts the drone's gravity estimate linearly, leaking Earth's gravity $g$ horizontally into cubic position error $\\frac{1}{6} g b_g \\Delta t^3$. Because blackout time $\\Delta t$ is squared and cubed, modest extensions in darkness trigger explosive belief drift.",
          callout: "Doubling blackout duration quadruples accelerometer-bias error and multiplies gyro gravity-tilt drift by 8x.",
          presetPatch: { imuBias: 0.28, gyroBias: 0.01, focalPx: 420, blackoutLen: 2.2, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
        }
      ],
      body: "Building on Step 1's daylight lock, the drone now enters the shaded red blackout zone where the bottom sensor strip goes dark and navigation falls back on blind inertial dead reckoning. Right now, the short darkness window keeps total position drift modest, so the red estimated path bends only slightly away from the dashed gray physical path.\n\nRemember that the drone itself still flies along the dashed gray line; only its onboard position belief curves away under double-integrated accelerometer bias $b_a$ and gravity-leaking gyroscope tilt $b_g$. Use the blackout and IMU bias controls (or drag the blackout handles directly on the arena) to create a severe blind-flight regime where runaway nonlinear drift pushes **Peak Total Drift** above `1.20 m`, and compare the steep curve in the Inspector against a linear reference.",
      tryPrompt:
        "Worsen the blind-flight conditions by extending the camera blackout or increasing inertial sensor biases until nonlinear dead reckoning drives **Peak Total Drift** past `1.20 m`.",
      presetPatch: {
        imuBias: 0.28,
        gyroBias: 0.01,
        focalPx: 420,
        blackoutLen: 1.6,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleControls: ["imuBias", "gyroBias", "blackoutLen"],
      visibleLayers: ["arena", "sensor", "blackout"],
      focusHandles: ["blackoutWidth", "blackoutCenter", "drone"],
      hudIndices: [1, 2, 0],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.52, ny: 0.42 },
      goal: {
        prompt: "Induce severe nonlinear dead-reckoning drift during camera loss so Peak Total Drift reaches at least `1.20 m`.",
        hint: "Lengthen the blackout corridor or raise the accelerometer and gyroscope bias controls so squared and cubed time terms bend the red belief curve sharply.",
        check: (sim, params) => runVioFromState(sim, params).peakDriftM >= 1.2,
        progressText: (sim, params) =>
          `Peak drift = ${runVioFromState(sim, params).peakDriftM.toFixed(2)} / 1.20 m`,
        insight:
          "Double-integrating accelerometer bias grows quadratically with time, while gyroscope tilt leaks Earth's gravity horizontally into cubic position drift."
      },
      takeaway:
        "During visual blackouts, accelerometer bias produces quadratic position drift while gyroscope bias leaks gravity into cubic drift.",
      whyExplanation:
        "You just observed why unaided silicon IMUs cannot navigate dark tunnels for long. Integrating a constant acceleration offset twice multiplies error by $\\Delta t^2$, and integrating an uncalibrated tilt angle leaks $9.81\\text{ m/s}^2$ of gravity sideways as $\\Delta t^3$. That nonlinear explosion explains why visual updates or loop closures must arrive frequently enough to re-anchor both position and horizon tilt.",
      formalization: {
        label: "Pure-IMU Blackout Drift Scaling",
        formula:
          "\\Delta p(\\Delta t) = \\frac{1}{2}\\,b_a\\,\\Delta t^2 + \\frac{1}{6}\\,g\\,b_g\\,\\Delta t^3",
        note: "Doubling blackout duration $\\Delta t$ quadruples accelerometer-bias error and multiplies gyroscope gravity-leak drift by $8\\times$.",
        citations: ["sola2017"]
      }
    },
    {
      id: "eskf-covariance-nees",
      title: "Causal 7×7 ESKF Covariance vs Overconfident Q",
      bridgePages: [
        {
          id: "bridge-drift-to-eskf-1",
          kicker: "Concept Bridge (1 of 2)",
          title: "Why Filters Track Uncertainty Without Ground Truth",
          body: "Step 2 showed blind inertial belief curving rapidly away from the dashed gray truth path. In real flight, however, no drone has a magic ground-truth wire showing how far its estimate has wandered. Instead, a 7-state **Error-State Kalman Filter**, or `ESKF`, tracks tiny perturbations in position, velocity, tilt, and bias alongside a covariance matrix $P$ that represents its honest self-doubt.\n\nAt every inertial tick, the filter propagates that uncertainty forward using state-transition matrix $F$ and assumed sensor process noise $Q$ via $P_{k+1} = F P_k F^\\top + Q$. That propagation causes the orange $2\\sigma$ uncertainty ellipses on screen to swell steadily across the dark corridor. The moment the drone leaves the tunnel and spots familiar landmarks again, a numerically stable **Joseph-form Kalman update** contracts $P$ back down to tight green bubbles.",
          callout: "Notice how causal 2σ bubbles swell across the dark corridor without seeing ground truth, then snap tight when landmarks return.",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance"],
          focusHandles: [],
          hudIndices: [5, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
        },
        {
          id: "bridge-drift-to-eskf-2",
          kicker: "Concept Bridge (2 of 2)",
          title: "Testing Filter Honesty With NEES (and Why It Differs From NIS)",
          body: "Propagating covariance $P$ only keeps a robot safe if the filter's assumed noise model $Q$ matches reality. If an engineer tunes $Q$ too optimistically to make plots look clean, the filter becomes silently overconfident and stops trusting new camera fixes. How do we test filter honesty mathematically?\n\nIn offline simulation or motion-capture tests where true position is known, we compute **Normalized Estimation Error Squared**, or `NEES`, defined as $\\delta \\mathbf{p}^\\top P_{pp}^{-1} \\delta \\mathbf{p}$, which divides squared true position error by the filter's own predicted variance $P_{pp}$. Do not confuse `NEES` with `NIS` (Normalized Innovation Squared), which checks live camera measurement surprises $\\nu$ against innovation covariance $S$ without needing ground truth. For 2D position at `95%` confidence, a chi-squared variable with 2 degrees of freedom stays below `5.99`; values far above `5.99` expose a dangerously overconfident filter.",
          callout: "NIS audits live measurement residuals against S, while NEES audits true state error against P_pp with a 95% ceiling of 5.99.",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance"],
          focusHandles: [],
          hudIndices: [5, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
        }
      ],
      body: "Right now, the causal `ESKF` uses a calibrated process-noise model $Q$, so its expanding orange $2\\sigma$ uncertainty ovals honestly enclose the drifting red estimate and keep **Peak NEES** safely below the `5.99` chi-squared consistency ceiling. Notice how the ovals contract back into tight green circles the instant landmarks reappear outside the tunnel.\n\nNow test what happens when an engineer misconfigures the filter by assuming the IMU is far cleaner than it really is. Switch the estimator into an overconfident noise regime so its predicted $2\\sigma$ bubbles shrink inside the actual blackout drift and drive **Peak NEES** above the `5.99` consistency bound, then check your diagnosis with the Concept Check.",
      tryPrompt:
        "Break filter calibration by mis-specifying the process-noise model so the $2\\sigma$ ellipse underestimates real blackout drift and pushes **Peak NEES** above `5.99`, then answer the Concept Check.",
      presetPatch: {
        imuBias: 0.34,
        gyroBias: 0.012,
        focalPx: 420,
        blackoutLen: 3.0,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleControls: ["underestimatedQ", "blackoutLen"],
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      focusHandles: ["blackoutCenter", "drone"],
      hudIndices: [5, 2, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: false,
      camera: { scale: 1.15, nx: 0.52, ny: 0.42 },
      goal: {
        prompt: "Induce ESKF overconfidence during the blackout so true drift escapes the 2σ envelope and drives Peak NEES above `5.99`.",
        hint: "Change the process-noise setting from calibrated to underestimated so the filter predicts unrealistically small uncertainty bubbles.",
        check: (sim, params) =>
          Boolean(params.underestimatedQ) && runVioFromState(sim, params).inconsistentSteps > 0,
        progressText: (sim, params) => {
          const vio = runVioFromState(sim, params);
          return `Filter Q: ${params.underestimatedQ ? "Overconfident" : "Calibrated"} · Peak NEES ${vio.peakNees.toFixed(1)} (95% bound 5.99)`;
        },
        insight:
          "Underestimating process noise Q makes the 2σ ellipse falsely narrow, hiding real inertial drift and violating statistical consistency."
      },
      microCheck: {
        question:
          "During a dark corridor flight, a drone's ESKF reports a tiny $2\\sigma$ bubble while its true position has drifted $1.4\\text{ m}$ off course, producing $\\text{NEES} = 19.4$. What went wrong inside the estimator?",
        options: [
          "The pinhole camera focal length grew too large and inverted landmark depth.",
          "Assumed process noise $Q$ was set too small, making predicted covariance $P_{pp}$ falsely tight so real inertial drift escaped the $2\\sigma$ bound.",
          "The Joseph-form measurement update ran continuously inside the blackout and zeroed accelerometer bias $b_a$.",
          "Earth's gravity flipped sign inside the tunnel and canceled the quadratic bias term."
        ],
        correctIndex: 1,
        hint: "Compare how assumed sensor noise $Q$ enters the covariance update $P_{k+1} = F P_k F^\\top + Q$ against the true error in the numerator of NEES.",
        explanation:
          "A causal ESKF predicts its own uncertainty purely from $P_{k+1} = F P_k F^\\top + Q$ without seeing ground truth. When $Q$ is smaller than actual sensor bias and random walk, $P_{pp}$ stays artificially small while true error $\\delta \\mathbf{p}$ grows, spiking $\\text{NEES} = \\delta \\mathbf{p}^\\top P_{pp}^{-1} \\delta \\mathbf{p}$ far past `5.99`."
      },
      takeaway:
        "Underestimating ESKF process noise Q causes filter overconfidence (NEES > 5.99), letting real drift escape outside the 2σ bubble.",
      whyExplanation:
        "You just uncovered why a visually neat covariance curve can be hazardous in robotics. Making $Q$ artificially tiny starved the propagation equation $P_{k+1} = F P_k F^\\top + Q$ of uncertainty growth, so the filter claimed high confidence even as the red estimate wandered far from the dashed truth curve. Honest $Q$ tuning and visual relocalization updates are essential before using uncertainty for collision avoidance.",
      formalization: {
        label: "Causal 7×7 ESKF Propagation & NEES",
        formula:
          "P_{k+1} = F P_k F^\\top + Q, \\qquad \\text{NEES}_k = \\delta\\mathbf{p}_k^\\top P_{pp,k}^{-1}\\delta\\mathbf{p}_k",
        note: "With calibrated $Q$, 2D position NEES stays below the $95\\%$ $\\chi^2_2$ ceiling ($5.99$), and Joseph-form visual updates contract $P$ safely upon relocalization.",
        citations: ["sola2017"]
      }
    },
    {
      id: "conformal-tubes",
      title: "Conformal Safety Tubes & Safe Hover Brake",
      bridgePages: [
        {
          id: "bridge-eskf-to-conformal",
          kicker: "Concept Bridge",
          title: "From Parametric Ellipses to Distribution-Free Safety Shields",
          body: "Step 3 audited whether a Gaussian `ESKF` keeps its $2\\sigma$ ellipses honest under modeled sensor noise. Even a carefully calibrated Kalman filter, however, assumes tidy bell-curve errors, whereas real drones hit wind gusts, frame drops, and thermal bias spikes near solid obstacles. Relying on a raw parametric ellipse right beside a concrete wall leaves zero protection against heavy-tailed surprises.\n\n**Split-conformal calibration** solves this without assuming Gaussian errors. Engineers replay a held-out calibration dataset of real flights and measure the empirical multiplier $q_{1-\\alpha}$ needed so that at least fraction $1 - \\alpha$ of true position errors stay inside $q_{1-\\alpha} \\hat{\\sigma}_t$ (for example, `95%` coverage at risk level $\\alpha = 0.05$). Drawing those inflated dashed blue rings around the drone turns **Tube Margin** into a principled collision shield.",
          callout: "Inflating ESKF spread by an empirical split-conformal quantile turns Tube Margin into a distribution-free collision trigger.",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
          focusHandles: [],
          hudIndices: [0, 3, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.40 }
        }
      ],
      body: "Right now, the drone enters a long dark corridor right beside `WALL` with calibrated `ESKF` uncertainty active, yet the conformal hover shield is turned off. Because nothing arrests the flight when the uncertainty envelope expands toward the concrete obstacle, the blind estimate drifts dangerously close to `WALL`.\n\nPut the distribution-free safety layer from the Concept Bridge into action. Engage the calibrated safety-tube shield so that the inflated dashed blue conformal ring detects wall intrusion early and commands **SAFE HOVER BRAKE** before impact. Notice how combining honest `ESKF` propagation with conformal calibration links physical sensor kinematics directly to the safety guarantees studied in [Lab 0.3](#lab=adjoints-and-conformal) and [Lab 4.5](#lab=ekf-factor-graph-slam).",
      tryPrompt:
        "Engage the distribution-free safety envelope so the inflated dashed blue uncertainty ring detects intrusion on `WALL` and triggers **SAFE HOVER BRAKE** before collision.",
      presetPatch: {
        imuBias: 0.34,
        gyroBias: 0.012,
        focalPx: 420,
        blackoutLen: 3.4,
        conformalBrake: false,
        underestimatedQ: false
      },
      visibleControls: ["conformalBrake", "blackoutLen", "imuBias"],
      visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
      focusHandles: ["blackoutCenter", "blackoutWidth", "drone"],
      hudIndices: [0, 3, 2, 5],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.56, ny: 0.40 },
      goal: {
        prompt: "Protect the blind drone with an active conformal safety envelope so the controller commands SAFE HOVER BRAKE before wall impact.",
        hint: "Turn on the conformal safety tube hover control while the blackout is long enough for the inflated dashed blue ring to reach the wall boundary.",
        check: (sim, params) =>
          Boolean(params.conformalBrake) && runVioFromState(sim, params).brakeTriggered,
        progressText: (sim, params) => {
          const vio = runVioFromState(sim, params);
          return `Brake shield: ${params.conformalBrake ? "Active" : "Off"} · Margin ${vio.minClearanceM.toFixed(2)} m · ${vio.brakeTriggered ? "SAFE HOVER BRAKE" : "Wall unprotected"}`;
        },
        insight:
          "Inflating causal ESKF uncertainty with a split-conformal quantile ensures the safety tube intercepts obstacles early and commands a hover stop."
      },
      takeaway:
        "Conformal safety tubes inflate ESKF uncertainty with distribution-free quantiles so drones hover-brake before collision.",
      whyExplanation:
        "You just closed the loop from raw inertial drift to guaranteed obstacle avoidance. Multiplying the causal filter's standard deviation $\\hat{\\sigma}_t$ by the calibration quantile $q_{1-\\alpha}$ builds a finite-sample error envelope that does not depend on ideal Gaussian noise. The moment that inflated ring touches `WALL`, the controller arrests forward motion and holds position safely until visual tracking recovers.",
      formalization: {
        label: "Split-Conformal Safety Tube",
        formula:
          "\\mathbb{P}\\big(\\|\\mathbf{p}_{\\text{true}} - \\hat{\\mathbf{p}}\\| \\le q_{1-\\alpha}\\,\\hat{\\sigma}_t\\big) \\ge 1 - \\alpha",
        note: "Scaling causal $\\hat{\\sigma}_t$ by empirical calibration quantile $q_{1-\\alpha}$ delivers finite-sample coverage guarantees for real-time edge VIO.",
        citations: ["tibshirani2019", "asyncvla2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab41-q1",
      kicker: "Concept Check",
      title: "Effect of Focal Length on Camera FOV",
      question:
        "A quadrotor swaps its wide-angle camera lens for a telephoto lens with double the focal length $f$ while keeping the same pixel sensor width. How do the horizontal field of view and outer visual landmarks respond?",
      options: [
        "The viewing cone widens and brings additional hallway walls onto the sensor strip.",
        "The viewing cone stays identical because focal length only adjusts pixel brightness.",
        "The viewing cone narrows, magnifying central detail while pushing peripheral landmarks off the sensor strip.",
        "Depth $z_c$ flips sign so forward landmarks project behind the optical center."
      ],
      correctIndex: 2,
      hint: "Think about how $\\arctan(\\text{half-width} / f)$ behaves when you double $f$ in the denominator.",
      explanation:
        "In pinhole projection $u = f(x_c / z_c) + c_x$, doubling $f$ magnifies off-axis angles twice as far from center $c_x$. That shrinks the horizontal field of view and pushes outer landmarks like `L5` past the sensor edges, reducing angular leverage against yaw drift.",
      presetPatch: { imuBias: 0.1, gyroBias: 0.004, focalPx: 660, blackoutLen: 1.0, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.56 }
    },
    {
      id: "lab41-q2",
      kicker: "Concept Check",
      title: "Scaling of IMU Drift During a Blackout",
      question:
        "A drone flies blind through a tunnel twice as long in duration ($2\\Delta t$ instead of $\\Delta t$) with constant accelerometer bias $b_a$ and gyroscope bias $b_g$. By what factors do the accelerometer-bias and gyro gravity-tilt position errors grow?",
      options: [
        "Accelerometer-bias drift grows by `4x` and gyroscope gravity-tilt drift grows by `8x`.",
        "Both error terms grow linearly by `2x` because biases are constant.",
        "Accelerometer-bias drift grows by `2x` and gyroscope drift grows by `4x`.",
        "Both stay unchanged because constant biases cancel out across symmetric time intervals."
      ],
      correctIndex: 0,
      hint: "Substitute $2\\Delta t$ into the quadratic $\\frac{1}{2} b_a \\Delta t^2$ term and the cubic $\\frac{1}{6} g b_g \\Delta t^3$ term separately.",
      explanation:
        "Double-integrating constant acceleration offset scales as $(2\\Delta t)^2 = 4\\Delta t^2$. Meanwhile, gyroscope bias tilts the horizon linearly, leaking gravity into horizontal acceleration and integrating twice more to scale as $(2\\Delta t)^3 = 8\\Delta t^3$.",
      presetPatch: { imuBias: 0.28, gyroBias: 0.01, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
    },
    {
      id: "lab41-q3",
      kicker: "Concept Check",
      title: "Diagnosing Filter Overconfidence via NEES",
      question:
        "In a motion-capture bench test of a 2D VIO position estimator, the `95%` chi-squared consistency threshold for `NEES` is `5.99`, yet the filter logs $\\text{NEES} = 18.0$ inside a tunnel. What does this diagnostic reveal?",
      options: [
        "The filter is overly cautious and its $2\\sigma$ uncertainty ovals are unnecessarily huge.",
        "The camera tracked too many redundant landmarks at the same instant.",
        "Gravity dropped to zero inside the tunnel, shrinking accelerometer variance.",
        "The filter is dangerously overconfident: true position error sits far outside its predicted covariance ellipse $P_{pp}$."
      ],
      correctIndex: 3,
      hint: "Check the ratio $\\delta \\mathbf{p}^\\top P_{pp}^{-1} \\delta \\mathbf{p}$: what happens when true error is large while predicted variance $P_{pp}$ is tiny?",
      explanation:
        "A value of `NEES = 18.0` far exceeds the `5.99` bound because actual squared position error $\\|\\delta \\mathbf{p}\\|^2$ vastly outstrips the variance $P_{pp}$ claimed by the filter. This classic overconfidence typically results from underestimating IMU process noise $Q$.",
      presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: true },
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
    },
    {
      id: "lab41-q4",
      kicker: "Concept Check",
      title: "What Restores ESKF Uncertainty After Blackout",
      question:
        "Right after the drone exits the red blackout corridor, the swollen orange `ESKF` covariance ovals snap back into tight green circles. Which physical and algorithmic event causes that contraction?",
      options: [
        "Assumed process noise $Q$ turns negative in daylight to subtract prior variance.",
        "Re-observing known 3D landmarks triggers a Joseph-form Kalman measurement update that bounds accumulated drift and contracts $P$.",
        "Sunlight resets silicon accelerometer and gyroscope hardware biases instantaneously to zero.",
        "The safety brake pauses simulation time so covariance stops integrating."
      ],
      correctIndex: 1,
      hint: "Contrast pure inertial prediction inside the tunnel against sensor fusion once camera sightlines reappear.",
      explanation:
        "During darkness, only prediction $P_{k+1} = F P_k F^\\top + Q$ runs, so uncertainty grows monotonically. Once landmarks re-enter the camera `FOV`, the Joseph-form visual measurement update fuses pixel residuals to correct the pose belief and shrink $P$.",
      presetPatch: { imuBias: 0.3, gyroBias: 0.01, focalPx: 420, blackoutLen: 2.4, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.46 }
    },
    {
      id: "lab41-q5",
      kicker: "Concept Check",
      title: "Purpose of Split-Conformal Safety Tubes",
      question:
        "Even with a well-tuned `ESKF`, engineers multiply the filter's causal spread $\\hat{\\sigma}_t$ by a split-conformal quantile $q_{1-\\alpha}$ before checking clearance to `WALL`. What practical guarantee does that inflation add?",
      options: [
        "It physically removes all accelerometer and gyroscope bias from the IMU chip.",
        "It eliminates aerodynamic drag so the drone stops instantaneously from any speed.",
        "It provides finite-sample, distribution-free probabilistic coverage so the safety ring catches non-Gaussian drift outliers and triggers an early hover brake.",
        "It lets the drone fly indefinitely in total darkness without ever seeing landmarks."
      ],
      correctIndex: 2,
      hint: "Look at what $\\mathbb{P}(\\|\\mathbf{p}_{\\text{true}} - \\hat{\\mathbf{p}}\\| \\le q_{1-\\alpha} \\hat{\\sigma}_t) \\ge 1 - \\alpha$ guarantees without assuming Gaussian errors.",
      explanation:
        "Parametric Kalman ellipses assume neat Gaussian noise that real gusts or bias shifts can violate. Split-conformal calibration uses held-out flight logs to choose $q_{1-\\alpha}$ so true errors remain inside the dashed blue ring with at least $1 - \\alpha$ finite-sample probability, triggering hover braking safely before impact.",
      presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: true, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.42 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-blindfold",
      slideId: "intro-1-blindfold",
      title: "True Physical Kinematics vs Onboard Belief Drift",
      category: "theory",
      markdown: "In state estimation, the physical vehicle evolves smoothly according to Newtonian rigid-body dynamics $(\\mathbf{p}_t, \\mathbf{v}_t, R_t)$, while the onboard computer maintains a separate belief $(\\hat{\\mathbf{p}}_t, \\hat{\\mathbf{v}}_t, \\hat{R}_t)$. When exteroceptive sensing drops out, open-loop integration accumulates estimation error $\\delta \\mathbf{p}_t = \\mathbf{p}_t - \\hat{\\mathbf{p}}_t$ even when the physical platform executes a clean trajectory. Separating physical reality from estimator belief prevents confusing software drift with physical actuator faults [@sola2017; @barfoot2017].",
      formula: "\\delta\\mathbf{p}_t = \\mathbf{p}_{\\text{true}}(t) - \\hat{\\mathbf{p}}(t), \\qquad \\mathbf{p}_{\\text{true}}(t) \\text{ continuous}",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-intro-2-camera-strip",
      slideId: "intro-2-camera-strip",
      title: "Perspective Sightlines and Bearing-Only Observability",
      category: "theory",
      markdown: "A monocular pinhole camera measures unit bearing rays rather than direct metric range. A single frame of a stationary landmark restricts camera position to a ray, while observing multiple spread-out landmarks across successive viewpoints triangulates both 3D translation and orientation. Wide angular separation across the horizontal sensor strip improves the geometric conditioning of the bundle-adjustment Jacobian, shrinking rotation and translation uncertainty simultaneously [@barfoot2017].",
      formula: "\\mathbf{r}_i = \\frac{\\mathbf{p}_{c,i}}{\\|\\mathbf{p}_{c,i}\\|_2}, \\qquad \\text{FOV}_h = 2\\arctan\\!\\left(\\frac{W_{\\text{px}}}{2f}\\right)",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-3-se3-frame",
      slideId: "intro-3-se3-frame",
      title: "SE(3) World-to-Camera Inversion and Pinhole Scaling",
      category: "theory",
      markdown: "Given a camera pose $(R_{wc}, \\mathbf{C}_w) \\in SE(3)$ expressing camera orientation and optical center in world coordinates, the inverse rigid transform mapping a world landmark $\\mathbf{p}_w$ into camera axes is $R_{cw} = R_{wc}^\\top$ and $\\mathbf{t}_{cw} = -R_{cw}\\mathbf{C}_w$. Points strictly ahead of the optical plane ($z_c > 0$) project onto normalized plane coordinates $x_c / z_c$ before focal length $f$ scales them into pixel offsets around principal point $c_x$ [@sola2017].",
      formula: "\\mathbf{p}_c = R_{wc}^\\top(\\mathbf{p}_w - \\mathbf{C}_w), \\qquad u = f\\frac{x_c}{z_c} + c_x",
      citations: ["sola2017"]
    },
    {
      id: "dd-intro-4-imu-accel-gyro",
      slideId: "intro-4-imu-accel-gyro",
      title: "Accelerometer Bias Integration and IMU Preintegration",
      category: "architecture",
      markdown: "A MEMS accelerometer measures specific force $\\tilde{\\mathbf{a}}_m = R^\\top(\\mathbf{a}_w - \\mathbf{g}_w) + \\mathbf{b}_a + \\boldsymbol{\\eta}_a$, where slowly varying bias $\\mathbf{b}_a$ evolves as a random walk and $\\boldsymbol{\\eta}_a$ is white measurement noise. During blind integration over duration $\\Delta t$, an uncompensated bias offset integrates once into velocity error $\\mathbf{b}_a \\Delta t$ and twice into quadratic position drift $\\frac{1}{2}\\mathbf{b}_a \\Delta t^2$. Modern VIO pipelines bundle hundreds of high-rate IMU ticks into compact preintegrated factors between camera keyframes [@forster2017imu; @sola2017].",
      formula: "\\Delta\\mathbf{v}_{a}(\\Delta t) = \\mathbf{b}_a\\Delta t, \\qquad \\Delta\\mathbf{p}_{a}(\\Delta t) = \\frac{1}{2}\\mathbf{b}_a\\Delta t^2",
      citations: ["forster2017imu", "sola2017"]
    },
    {
      id: "dd-intro-5-gravity-tilt",
      slideId: "intro-5-gravity-tilt",
      title: "Gyroscope Tilt Error and Gravity Leakage Coupling",
      category: "theory",
      markdown: "Because an accelerometer senses total acceleration minus gravity, removing $\\mathbf{g}_w$ requires knowing body attitude $R_t$ accurately. A constant gyroscope bias $\\mathbf{b}_g$ causes roll or pitch attitude error to grow linearly as $\\delta\\boldsymbol{\\theta}(t) \\approx \\mathbf{b}_g t$. Applying that small-angle skew rotation $[\\delta\\boldsymbol{\\theta}]_\\times$ to gravity leaks horizontal fake acceleration $\\delta\\mathbf{a}(t) \\approx -\\mathbf{g}_w \\times (\\mathbf{b}_g t)$, whose double integral grows cubically as $\\frac{1}{6} g b_g t^3$ and dominates long blackouts [@sola2017; @forster2017imu].",
      formula: "\\delta\\mathbf{a}_g(t) \\approx [\\mathbf{g}_w]_\\times \\mathbf{b}_g t \\implies \\delta\\mathbf{p}_g(\\Delta t) = \\frac{1}{6}[\\mathbf{g}_w]_\\times \\mathbf{b}_g \\Delta t^3",
      citations: ["sola2017", "forster2017imu"]
    },
    {
      id: "dd-intro-6-eskf-nees",
      slideId: "intro-6-eskf-nees",
      title: "Error-State Formulation and Finite-Sample Conformal Wrappers",
      category: "systems",
      markdown: "Factoring state into a nonlinear nominal trajectory plus a small linear error vector $\\delta\\mathbf{x} = [\\delta\\mathbf{p}, \\delta\\mathbf{v}, \\delta\\boldsymbol{\\theta}, \\delta\\mathbf{b}_a, \\delta\\mathbf{b}_g]^\\top$ keeps attitude updates minimal and near zero, where small-angle linearizations stay accurate. Wrapping the resulting causal spread $\\hat{\\sigma}_t$ with an empirical split-conformal quantile $q_{1-\\alpha}$ from held-out flights replaces fragile Gaussian tail assumptions with distribution-free coverage bounds for obstacle avoidance [@sola2017; @tibshirani2019].",
      formula: "r_{\\text{tube}}(t) = q_{1-\\alpha}\\,\\hat{\\sigma}_t, \\qquad \\mathbb{P}(\\|\\delta\\mathbf{p}_t\\| \\le r_{\\text{tube}}(t)) \\ge 1 - \\alpha",
      citations: ["sola2017", "tibshirani2019"]
    },
    {
      id: "dd-se3-frames",
      slideId: "se3-frames",
      title: "Focal Length, Angular Resolution, and Feature Track Lifetimes",
      category: "systems",
      markdown: "Selecting a camera focal length for visual-inertial odometry balances two competing error sources. Larger $f$ reduces per-pixel bearing quantization error $\\sigma_\\theta \\approx \\sigma_{\\text{px}} / f$, sharpening depth triangulation near the optical axis. However, shrinking $\\text{FOV} = 2\\arctan(W / (2f))$ cuts feature track lifetimes during yaw turns and lowers the number of wide-baseline landmarks, which degrades rotation observability and increases blackout risk [@sola2017; @barfoot2017].",
      formula: "\\sigma_{\\theta} \\approx \\frac{\\sigma_{\\text{px}}}{f}, \\qquad \\text{FOV}_h = 2\\arctan\\!\\left(\\frac{W_{\\text{px}}}{2f}\\right)",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-bridge-fov-to-blackout",
      slideId: "bridge-fov-to-blackout",
      title: "Why Dead Reckoning Diverges Super-Linearly Without Exteroception",
      category: "theory",
      markdown: "In pure inertial dead reckoning, the continuous-time error kinematics form a cascade of integrators: gyroscope bias integrates into attitude error, attitude error couples through gravity into velocity error, and velocity integrates into position error. Each integration multiplies time scaling by another factor of $\\Delta t$, creating a polynomial hierarchy ($t, t^2, t^3$) that guarantees open-loop position variance grows without bound until external landmarks or loop closures observe position directly [@forster2017imu; @barfoot2017].",
      formula: "\\dot{\\delta\\mathbf{p}} = \\delta\\mathbf{v}, \\quad \\dot{\\delta\\mathbf{v}} = -R[\\mathbf{a}_m - \\mathbf{b}_a]_\\times\\delta\\boldsymbol{\\theta} - R\\delta\\mathbf{b}_a",
      citations: ["forster2017imu", "barfoot2017"]
    },
    {
      id: "dd-blackout-quadratic",
      slideId: "blackout-quadratic",
      title: "Crossover Time Between Accelerometer and Gyroscope Drift",
      category: "theory",
      markdown: "Comparing the quadratic accelerometer bias term $\\frac{1}{2} b_a \\Delta t^2$ against the cubic gyroscope gravity-tilt term $\\frac{1}{6} g b_g \\Delta t^3$ reveals a characteristic crossover time $\\Delta t^* = 3 b_a / (g b_g)$. For short blackouts below $\\Delta t^*$, accelerometer bias dominates position drift; beyond $\\Delta t^*$, tiny gyroscope bias takes over rapidly because $g \\approx 9.81\\text{ m/s}^2$ amplifies every milliradian of horizon tilt [@sola2017; @forster2017imu].",
      formula: "\\Delta p(\\Delta t) = \\frac{1}{2} b_a \\Delta t^2 + \\frac{1}{6} g b_g \\Delta t^3, \\qquad \\Delta t^* = \\frac{3 b_a}{g b_g}",
      citations: ["sola2017", "forster2017imu"]
    },
    {
      id: "dd-bridge-drift-to-eskf-1",
      slideId: "bridge-drift-to-eskf-1",
      title: "Joseph-Form Covariance Update for Numerical Stability",
      category: "systems",
      markdown: "During visual relocalization after a blackout, subtracting $K H P$ directly in floating point can lose symmetry or produce tiny negative eigenvalues in $P$ when measurement noise $R$ is small. Production ESKF implementations use the **Joseph stabilized form** $P^+ = (I - K H) P^- (I - K H)^\\top + K R K^\\top$, which sums two symmetric positive-semidefinite quadratic forms so $P^+$ remains strictly valid across thousands of high-rate updates [@kalman1960filter; @sola2017].",
      formula: "P^+ = (I - KH)P^-(I - KH)^\\top + K R K^\\top",
      citations: ["kalman1960filter", "sola2017"]
    },
    {
      id: "dd-bridge-drift-to-eskf-2",
      slideId: "bridge-drift-to-eskf-2",
      title: "NEES vs NIS Chi-Squared Consistency Diagnostics",
      category: "theory",
      markdown: "Two quadratic forms audit Kalman filter consistency from complementary angles. **NEES** ($\\delta\\mathbf{x}^\\top P^{-1} \\delta\\mathbf{x}$) evaluates true estimation error against state covariance $P$ during offline validation with ground truth, following a $\\chi^2_d$ distribution for $d$-dimensional state slices ($\\chi^2_2(0.95) \\approx 5.99$). **NIS** ($\\boldsymbol{\\nu}^\\top S^{-1} \\boldsymbol{\\nu}$) tests live measurement innovations $\\boldsymbol{\\nu} = \\mathbf{z} - h(\\hat{\\mathbf{x}})$ against innovation covariance $S = H P H^\\top + R$, enabling online outlier rejection without ground truth [@barfoot2017; @kalman1960filter].",
      formula: "\\text{NEES} = \\delta\\mathbf{p}^\\top P_{pp}^{-1}\\delta\\mathbf{p} \\sim \\chi^2_2, \\qquad \\text{NIS} = \\boldsymbol{\\nu}^\\top S^{-1}\\boldsymbol{\\nu}",
      citations: ["barfoot2017", "kalman1960filter"]
    },
    {
      id: "dd-eskf-covariance-nees",
      slideId: "eskf-covariance-nees",
      title: "Why Underestimated Process Noise Q Causes Filter Divergence",
      category: "architecture",
      markdown: "Setting process noise $Q$ smaller than real unmodeled IMU bias drift causes predicted covariance $P^-$ to grow too slowly. Because Kalman gain $K = P^- H^\\top (H P^- H^\\top + R)^{-1}$ scales with $P^-$, an overconfident filter shrinks $K$ and partially ignores fresh camera landmarks when tracking returns. That vicious cycle keeps NEES elevated past `5.99` and can trigger catastrophic divergence in cluttered flight corridors [@sola2017; @barfoot2017].",
      formula: "K = P^- H^\\top (H P^- H^\\top + R)^{-1}, \\qquad Q_{\\text{too small}} \\implies K \\text{ under-corrects}",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-bridge-eskf-to-conformal",
      slideId: "bridge-eskf-to-conformal",
      title: "Normalized Nonconformity Scores for Split-Conformal Tubes",
      category: "theory",
      markdown: "To calibrate a time-varying uncertainty tube without Gaussian assumptions, split-conformal prediction defines a scale-normalized nonconformity score $s_i = \\|\\mathbf{p}_{\\text{true},i} - \\hat{\\mathbf{p}}_i\\|_2 / \\hat{\\sigma}_i$ on $n$ held-out calibration trajectories. Taking the $\\lceil (n+1)(1-\\alpha) \\rceil / n$ empirical quantile $q_{1-\\alpha}$ guarantees marginal coverage $\\ge 1 - \\alpha$ under exchangeability, while weighted conformal variants extend protection to covariate shift [@vovk2005; @angelopoulos2021; @tibshirani2019].",
      formula: "s_i = \\frac{\\|\\mathbf{p}_{\\text{true},i} - \\hat{\\mathbf{p}}_i\\|_2}{\\hat{\\sigma}_i}, \\qquad q_{1-\\alpha} = \\operatorname{Quantile}\\!\\left(\\frac{\\lceil(n+1)(1-\\alpha)\\rceil}{n};\\{s_i\\}\\right)",
      citations: ["vovk2005", "angelopoulos2021", "tibshirani2019"]
    },
    {
      id: "dd-conformal-tubes",
      slideId: "conformal-tubes",
      title: "Low-Power Edge VIO Threads and Asynchronous Safety Monitors",
      category: "systems",
      markdown: "Production aerial and legged robots decouple high-rate inertial state propagation (`200` to `1000` Hz in lock-free C++20 or Rust threads) from slower `30` Hz visual keyframe optimization and asynchronous high-level vision-language-action policies. Running the conformal clearance check directly inside the fast real-time estimation thread guarantees deterministic braking latency before an expanding uncertainty tube contacts nearby obstacles [@asyncvla2026; @tibshirani2019].",
      formula: "d_{\\text{margin}}(t) = \\operatorname{dist}(\\hat{\\mathbf{p}}_t, \\mathcal{O}_{\\text{wall}}) - q_{1-\\alpha}\\,\\hat{\\sigma}_t \\le 0 \\implies \\text{Brake}",
      citations: ["asyncvla2026", "tibshirani2019"]
    }
  ],
  initSim: (params): Lab41Sim => ({
    blackoutCenter: 5.1,
    blackoutLen: Number(params.blackoutLen ?? 2.4),
    lastParamBlackoutLen: Number(params.blackoutLen ?? 2.4),
    droneTime: 1.4,
    obstacle: { xMin: 5.55, xMax: 7.05, yMin: 1.48, yMax: 2.62 },
    landmarks: [
      { id: "L1", pos: [2.2, 2.1, 0.3], color: PALETTE.blue },
      { id: "L2", pos: [3.9, -1.4, -0.2], color: PALETTE.purple },
      { id: "L3", pos: [5.4, 2.4, 0.4], color: PALETTE.green },
      { id: "L4", pos: [7.6, -1.3, 0.1], color: PALETTE.orange },
      { id: "L5", pos: [9.1, 2.0, -0.3], color: PALETTE.blue },
      { id: "L6", pos: [10.6, -0.8, 0.2], color: PALETTE.purple }
    ],
    lastShowSensor: true
  }),
  resetSim: (sim, params) => {
    sim.blackoutCenter = 5.1;
    sim.blackoutLen = Number(params.blackoutLen ?? 2.4);
    sim.lastParamBlackoutLen = sim.blackoutLen;
    sim.droneTime = 1.4;
  },
  stepSim: (sim, dt, params) => {
    if (dt <= 0) return;
    const vio = runVioFromState(sim, params);
    if (vio.brakeTriggered && vio.brakeTime !== null && sim.droneTime >= vio.brakeTime) {
      sim.droneTime = vio.brakeTime;
      return;
    }
    sim.droneTime += dt * 1.15;
    if (sim.droneTime > 9.8) sim.droneTime = 0.2;
  },
  getHud: (sim, params): HudMetric[] => {
    const vio = runVioFromState(sim, params);
    const cur = sampleAtTime(vio, sim.droneTime);
    const focalPx = Number(params.focalPx ?? 420);
    const halfFovDeg = ((Math.atan(160 / focalPx) * 180) / Math.PI) * 2;
    return [
      {
        label: "Mode",
        value: vio.brakeTriggered ? "SAFE BRAKE" : cur.inBlackout ? "IMU BLIND" : "VIO LOCK",
        tone: vio.brakeTriggered ? "red" : cur.inBlackout ? "orange" : "green"
      },
      {
        label: "Drift Δp",
        value: cur.quadraticDriftM.toFixed(2),
        unit: "m",
        tone: cur.quadraticDriftM > 0.5 ? "red" : "blue"
      },
      {
        label: "Peak Total Drift",
        value: vio.peakDriftM.toFixed(2),
        unit: "m",
        tone: "orange"
      },
      {
        label: "Tube Margin",
        value: vio.minClearanceM.toFixed(2),
        unit: "m",
        tone: vio.minClearanceM <= 0 ? "red" : "green"
      },
      {
        label: "FOV",
        value: halfFovDeg.toFixed(0),
        unit: "°",
        tone: "purple"
      },
      {
        label: "Peak NEES",
        value: vio.peakNees.toFixed(1),
        tone: vio.inconsistentSteps > 0 ? "red" : "blue"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    const arena = computeArenaLayout(safe);
    const inner =
      state.sim.lastInner &&
      Math.abs(state.sim.lastInner.fullW - arena.w) < 2 &&
      Math.abs(state.sim.lastInner.fullH - arena.h) < 2
        ? state.sim.lastInner
        : approxArenaInner(arena);
    const showSensor = hasLayer(state, "sensor");
    state.sim.lastShowSensor = showSensor;
    const { toPx } = makeWorldMapper(inner, showSensor);
    const vio = runVioFromState(state.sim, state.params);
    const cur = sampleAtTime(vio, state.sim.droneTime);

    const centerPos = evaluateFlightPath((vio.blackoutStart + vio.blackoutEnd) * 0.5).pos;
    const endPos = evaluateFlightPath(vio.blackoutEnd).pos;

    const [bcx] = toPx(centerPos[0], centerPos[1]);
    const [bex] = toPx(endPos[0], endPos[1]);
    const [dx, dy] = toPx(cur.truePos[0], cur.truePos[1]);

    const showBlackout = hasLayer(state, "blackout");
    const candidates: DragHandle[] = [
      ...(showBlackout
        ? [
            {
              id: "blackoutCenter",
              x: bcx,
              y: inner.y + 24,
              radius: 8,
              label: "Blackout Zone"
            },
            {
              id: "blackoutWidth",
              x: bex,
              y: inner.y + 48,
              radius: 7,
              label: `Δt=${(vio.blackoutEnd - vio.blackoutStart).toFixed(1)}s`
            }
          ]
        : []),
      {
        id: "drone",
        x: dx,
        y: dy,
        radius: 9,
        label: `Drone t=${cur.t.toFixed(1)}s`
      }
    ];
    return candidates.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const arena = computeArenaLayout(ctx.safe);
    const inner = sim.lastInner ?? approxArenaInner(arena);
    const { toWorldX } = makeWorldMapper(inner, sim.lastShowSensor);
    const wx = toWorldX(ctx.x);
    const tApprox = clamp((wx - 0.8) / 1.02, 0.2, 9.8);

    if (handleId === "blackoutCenter") {
      sim.blackoutCenter = clamp(tApprox, 1.0, 9.0);
    } else if (handleId === "blackoutWidth") {
      const newHalf = clamp(Math.abs(tApprox - sim.blackoutCenter), 0.25, 2.5);
      sim.blackoutLen = newHalf * 2;
    } else if (handleId === "drone") {
      sim.droneTime = tApprox;
    }
  },
  draw: (ctx, safe, state) => {
    const showSensor = hasLayer(state, "sensor");
    const showBlackout = hasLayer(state, "blackout");
    const showCov = hasLayer(state, "covariance");
    const showObstacle = hasLayer(state, "obstacle");
    state.sim.lastShowSensor = showSensor;

    const arena = computeArenaLayout(safe);
    const panelTitle = showBlackout
      ? "SE(3) Pinhole Projection & VIO Blackout Arena"
      : showSensor
      ? "SE(3) Camera Frame & Pinhole FOV Projection"
      : "Drone Trajectory & Blackout Drift";
    const panelSub = showBlackout
      ? "p_c = R_cw p_w + t_cw · Δp = ½bₐΔt² + ⅙gb_gΔt³"
      : showSensor
      ? "p_c = R_cw p_w + t_cw · u = f(x_c/z_c) + c_x"
      : "Dashed gray = real path · Solid = onboard belief";
    const inner = drawPanelFrame(
      ctx,
      arena.x,
      arena.y,
      arena.w,
      arena.h,
      panelTitle,
      panelSub,
      PALETTE.green
    );
    state.sim.lastInner = inner;

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const { toPx, scale, mapRect } = makeWorldMapper(inner, showSensor);
    const vio = runVioFromState(state.sim, state.params);
    const cur = sampleAtTime(vio, state.sim.droneTime);
    const focalPx = Number(state.params.focalPx ?? 420);
    const conformalBrake = Boolean(state.params.conformalBrake ?? true);
    const effectiveBlackout = showBlackout && cur.inBlackout;

    drawRoundedBox(ctx, mapRect.x, mapRect.y, mapRect.w, mapRect.h, 8, {
      fill: "#fcfdff",
      stroke: PALETTE.line,
      lineWidth: 1
    });

    if (showBlackout) {
      const bStartPos = evaluateFlightPath(vio.blackoutStart).pos;
      const bEndPos = evaluateFlightPath(vio.blackoutEnd).pos;
      const [bx1] = toPx(bStartPos[0], 0);
      const [bx2] = toPx(bEndPos[0], 0);
      ctx.save();
      ctx.fillStyle = "rgba(227, 73, 72, 0.085)";
      ctx.fillRect(bx1, mapRect.y + 1, Math.max(4, bx2 - bx1), mapRect.h - 2);
      ctx.strokeStyle = "rgba(227, 73, 72, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(bx1, mapRect.y + 1);
      ctx.lineTo(bx1, mapRect.y + mapRect.h - 1);
      ctx.moveTo(bx2, mapRect.y + 1);
      ctx.lineTo(bx2, mapRect.y + mapRect.h - 1);
      ctx.stroke();
      ctx.restore();
    }

    if (showObstacle) {
      const obs = state.sim.obstacle;
      const [ox1, oy1] = toPx(obs.xMin, obs.yMax);
      const [ox2, oy2] = toPx(obs.xMax, obs.yMin);
      drawRoundedBox(ctx, ox1, oy1, ox2 - ox1, oy2 - oy1, 5, {
        fill: vio.brakeTriggered ? "rgba(227, 73, 72, 0.16)" : "rgba(51, 65, 85, 0.12)",
        stroke: vio.brakeTriggered ? PALETTE.red : PALETTE.slate,
        lineWidth: 1.6
      });
      ctx.save();
      ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = vio.brakeTriggered ? PALETTE.red : PALETTE.slate;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("WALL", (ox1 + ox2) * 0.5, (oy1 + oy2) * 0.5);
      ctx.restore();
    }

    if (showCov) {
      for (let i = 0; i < vio.samples.length; i += 8) {
        const s = vio.samples[i];
        const [ex, ey] = toPx(s.estPos[0], s.estPos[1]);
        const r2s = clamp(s.cov2SigmaM * scale, 2, 70);
        const rTube = clamp(s.safetyTubeM * scale, 3, 90);

        ctx.save();
        ctx.beginPath();
        ctx.ellipse(ex, ey, r2s * 0.72, r2s, 0.15, 0, Math.PI * 2);
        ctx.fillStyle = s.inBlackout ? "rgba(235, 104, 52, 0.11)" : "rgba(27, 175, 122, 0.09)";
        ctx.fill();
        ctx.strokeStyle =
          vio.inconsistentSteps > 0 && s.inBlackout
            ? "rgba(227, 73, 72, 0.65)"
            : s.inBlackout
            ? "rgba(235, 104, 52, 0.45)"
            : "rgba(27, 175, 122, 0.35)";
        ctx.lineWidth = 1;
        ctx.stroke();

        if (showObstacle && conformalBrake && (s.inBlackout || i % 16 === 0)) {
          ctx.beginPath();
          ctx.ellipse(ex, ey, rTube * 0.76, rTube, 0.15, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(42, 120, 214, 0.35)";
          ctx.setLineDash([3, 3]);
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    ctx.save();
    ctx.beginPath();
    vio.samples.forEach((s, i) => {
      const [px, py] = toPx(s.truePos[0], s.truePos[1]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = showBlackout ? PALETTE.mute : PALETTE.green;
    ctx.lineWidth = showBlackout ? 1.6 : 2.1;
    if (showBlackout) ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.restore();

    if (showBlackout) {
      for (let i = 1; i < vio.samples.length; i++) {
        const a = vio.samples[i - 1];
        const b = vio.samples[i];
        const [ax, ay] = toPx(a.estPos[0], a.estPos[1]);
        const [bx, by] = toPx(b.estPos[0], b.estPos[1]);
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.strokeStyle = b.inBlackout ? PALETTE.red : PALETTE.green;
        ctx.lineWidth = b.inBlackout ? 2.6 : 2.1;
        ctx.stroke();
        ctx.restore();
      }
    }

    const camPose = se3FromCameraWorldPose([cur.truePos[0], cur.truePos[1], 0], cur.trueYaw);
    const estCamPose = se3FromCameraWorldPose([cur.estPos[0], cur.estPos[1], 0], cur.estYaw);
    const frustum = computeFrustumRays(cur.truePos[0], cur.truePos[1], cur.trueYaw, focalPx, 160, 4.0);
    const [cxPx, cyPx] = toPx(cur.truePos[0], cur.truePos[1]);
    const [lxPx, lyPx] = toPx(frustum.leftEnd[0], frustum.leftEnd[1]);
    const [rxPx, ryPx] = toPx(frustum.rightEnd[0], frustum.rightEnd[1]);

    if (showBlackout && Math.hypot(cur.estPos[0] - cur.truePos[0], cur.estPos[1] - cur.truePos[1]) > 0.04) {
      const estFrustum = computeFrustumRays(cur.estPos[0], cur.estPos[1], cur.estYaw, focalPx, 160, 3.8);
      const [ecx, ecy] = toPx(cur.estPos[0], cur.estPos[1]);
      const [elx, ely] = toPx(estFrustum.leftEnd[0], estFrustum.leftEnd[1]);
      const [erx, ery] = toPx(estFrustum.rightEnd[0], estFrustum.rightEnd[1]);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(ecx, ecy);
      ctx.lineTo(elx, ely);
      ctx.lineTo(erx, ery);
      ctx.closePath();
      ctx.strokeStyle = "rgba(235, 104, 52, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.restore();
    }

    if (showSensor) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cxPx, cyPx);
      ctx.lineTo(lxPx, lyPx);
      ctx.lineTo(rxPx, ryPx);
      ctx.closePath();
      ctx.fillStyle = effectiveBlackout ? "rgba(227, 73, 72, 0.08)" : "rgba(42, 120, 214, 0.10)";
      ctx.fill();
      ctx.strokeStyle = effectiveBlackout ? PALETTE.red : PALETTE.blue;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }

    const projectedList: {
      id: string;
      uNorm: number;
      estUNorm: number | null;
      color: string;
      depth: number;
    }[] = [];

    if (showSensor) {
      for (const lm of state.sim.landmarks) {
        const [px, py] = toPx(lm.pos[0], lm.pos[1]);
        const pCam = transformPointSE3(camPose, lm.pos);
        const proj = projectPinhole(pCam, focalPx, 0, 0, 160);
        const pEstCam = transformPointSE3(estCamPose, lm.pos);
        const estProj = projectPinhole(pEstCam, focalPx, 0, 0, 160);
        const visible = proj.inFront && proj.inFov && !effectiveBlackout;

        if (proj.inFront && proj.inFov) {
          projectedList.push({
            id: lm.id,
            uNorm: clamp(proj.u / 160, -1, 1),
            estUNorm: showBlackout && estProj.inFront ? clamp(estProj.u / 160, -1.15, 1.15) : null,
            color: lm.color,
            depth: proj.depth
          });
        }

        if (visible) {
          drawDashedLeader(ctx, cxPx, cyPx, px, py, lm.color);
        }

        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = visible ? lm.color : "#ffffff";
        ctx.strokeStyle = lm.color;
        ctx.lineWidth = 1.8;
        ctx.fillRect(-4.5, -4.5, 9, 9);
        ctx.strokeRect(-4.5, -4.5, 9, 9);
        ctx.restore();

        ctx.save();
        ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText(lm.id, px, py - 10);
        ctx.restore();
      }
    }

    if (showObstacle) {
      const [exCur, eyCur] = toPx(cur.estPos[0], cur.estPos[1]);
      const rTubeCur = clamp(cur.safetyTubeM * scale, 4, 95);
      ctx.save();
      ctx.beginPath();
      ctx.arc(exCur, eyCur, rTubeCur, 0, Math.PI * 2);
      ctx.strokeStyle = vio.brakeTriggered ? PALETTE.red : PALETTE.blue;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }

    if (showBlackout) {
      const [exCur, eyCur] = toPx(cur.estPos[0], cur.estPos[1]);
      if (Math.hypot(exCur - cxPx, eyCur - cyPx) > 4) {
        drawArrow(ctx, cxPx, cyPx, exCur, eyCur, {
          color: PALETTE.orange,
          lineWidth: 1.8,
          headLen: 6
        });
      }
    }

    const stripY = mapRect.y + mapRect.h + 8;
    const stripH = clamp(inner.y + inner.h - stripY - 2, 48, 86);
    const stripW = Math.min(340, inner.w - 8);
    const stripX = inner.x + inner.w - stripW - 4;

    if (showSensor) {
      drawRoundedBox(ctx, stripX, stripY, stripW, stripH, 10, {
        fill: effectiveBlackout ? "rgba(254, 242, 242, 0.96)" : "#ffffff",
        stroke: effectiveBlackout ? PALETTE.red : PALETTE.line,
        lineWidth: 1.4
      });

      ctx.save();
      ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = effectiveBlackout ? PALETTE.red : PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        effectiveBlackout ? "SENSOR STRIP · TRACKING LOST" : "PINHOLE SENSOR u = f(x_c/z_c) + c_x",
        stripX + 10,
        stripY + 12,
        Math.max(60, stripW - 20)
      );

      const barX = stripX + 14;
      const barW = Math.max(40, stripW - 28);
      const barY = stripY + stripH * 0.64;

      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(barX, barY);
      ctx.lineTo(barX + barW, barY);
      ctx.moveTo(barX + barW * 0.5, barY - 7);
      ctx.lineTo(barX + barW * 0.5, barY + 7);
      ctx.stroke();

      if (effectiveBlackout) {
        for (let s = 0; s < 5; s++) {
          ctx.strokeStyle = "rgba(227, 73, 72, 0.35)";
          ctx.lineWidth = 3;
          const sx = barX + 18 + s * ((barW - 56) / 4);
          ctx.beginPath();
          ctx.moveTo(sx, barY - 4 + (s % 2) * 8);
          ctx.lineTo(sx + 24, barY - 4 + (s % 2) * 8);
          ctx.stroke();
        }
        drawPillLabel(ctx, "IMU DEAD RECKONING", stripX + stripW * 0.5, barY, {
          color: PALETTE.red,
          border: PALETTE.red,
          bounds: { x: stripX, y: stripY, w: stripW, h: stripH }
        });
      } else {
        for (const p of projectedList) {
          const px = barX + (p.uNorm * 0.5 + 0.5) * barW;
          if (p.estUNorm !== null) {
            const epx = clamp(barX + (p.estUNorm * 0.5 + 0.5) * barW, barX, barX + barW);
            if (Math.abs(epx - px) > 2) {
              ctx.save();
              ctx.strokeStyle = PALETTE.orange;
              ctx.lineWidth = 1.3;
              ctx.setLineDash([2, 2]);
              ctx.beginPath();
              ctx.moveTo(px, barY);
              ctx.lineTo(epx, barY);
              ctx.stroke();
              ctx.setLineDash([]);
              ctx.beginPath();
              ctx.arc(epx, barY, 4.5, 0, Math.PI * 2);
              ctx.fillStyle = "#ffffff";
              ctx.fill();
              ctx.strokeStyle = PALETTE.orange;
              ctx.lineWidth = 1.5;
              ctx.stroke();
              ctx.restore();
            }
          }
          ctx.fillStyle = p.color;
          ctx.beginPath();
          ctx.arc(px, barY, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.2;
          ctx.stroke();
          ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.fillStyle = PALETTE.ink;
          ctx.textAlign = "center";
          ctx.fillText(p.id, px, barY - 11);
        }
        if (projectedList.length === 0) {
          ctx.font = '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.fillStyle = PALETTE.mute;
          ctx.textAlign = "center";
          ctx.fillText("No landmarks in FOV", barX + barW * 0.5, barY - 11);
        }
      }
      ctx.restore();
    }

    const statusText = showObstacle && vio.brakeTriggered
      ? "SAFE HOVER BRAKE"
      : showCov && vio.inconsistentSteps > 0
      ? "OVERCONFIDENT Q (NEES > 5.99)"
      : effectiveBlackout
      ? "TRACKING LOST · IMU DRIFT"
      : "VISUAL-INERTIAL LOCK";
    const statusColor = showObstacle && vio.brakeTriggered
      ? PALETTE.red
      : showCov && vio.inconsistentSteps > 0
      ? PALETTE.red
      : effectiveBlackout
      ? PALETTE.orange
      : PALETTE.green;

    const halfFovDeg = ((Math.atan(160 / focalPx) * 180) / Math.PI) * 2;
    const subPill = !showBlackout
      ? `FOV = ${halfFovDeg.toFixed(0)}° · ${projectedList.length} in view`
      : showCov
      ? `Peak Δp = ${vio.peakDriftM.toFixed(2)}m · NEES ${vio.peakNees.toFixed(1)}`
      : `Δp = ${cur.quadraticDriftM.toFixed(2)}m · Peak ${vio.peakDriftM.toFixed(2)}m`;

    if (!showSensor) {
      drawBadge(ctx, `${statusText} · ${subPill}`, inner.cx, inner.y + inner.h - 11, statusColor, {
        bounds: inner
      });
    } else if (stripX - inner.x > 165) {
      drawBadge(ctx, statusText, inner.x + 98, stripY + 16, statusColor, { bounds: inner });
      drawPillLabel(ctx, subPill, inner.x + 98, stripY + 42, { color: PALETTE.sub, bounds: inner });
    } else {
      drawBadge(ctx, statusText, mapRect.x + mapRect.w * 0.5, mapRect.y + mapRect.h - 13, statusColor, { bounds: mapRect });
    }

    ctx.restore();

    const handles = lab41Se3VioDrift.getHandles!(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "drone"
          ? PALETTE.blue
          : h.id === "blackoutCenter"
          ? PALETTE.red
          : PALETTE.orange;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY: h.id === "drone" ? 20 : -18,
        bounds: inner
      });
    }
  },
  Inspector: Lab41Inspector
};
