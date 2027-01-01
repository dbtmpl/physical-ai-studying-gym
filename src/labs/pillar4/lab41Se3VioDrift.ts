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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: SE(3) & VIO Drift",
      body: "Try walking blindfolded down a hallway while counting strides. Even tiny errors in step length or heading steadily curve your imagined path toward the wall. In this lab, you will explore how flying robots track their 3D position and orientation using cameras and motion sensors, why blind flight drifts so violently when vision cuts out, and how statistical safety shields stop collisions before they happen.",
      callout: "Rigid-body SE(3) pinhole reprojection, IMU bias quadratic drift ½bₐΔt², and conformal hover brakes.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-blindfold",
      kicker: "Kinematics & Sensors",
      title: "How Drones Keep Their Bearings When Cameras Go Dark",
      body: "Look at the top-down flight arena on screen right now, measured in meters across a 10-second flight. The dashed gray curve shows the drone's **real physical path** cruising smoothly from left to right. The solid line shows the drone's **onboard belief** of where it is: green when wall landmarks are visible, then curving off course in red inside the shaded camera blackout zone.\n\nNotice a crucial distinction between real physics and an estimator artifact. The physical drone never swerves or teleports; only its internal belief $\\hat{\\mathbf{p}}(t)$ separates from true position $\\mathbf{p}_{\\text{true}}(t)$ by a drift vector $\\delta\\mathbf{p}(t) = \\mathbf{p}_{\\text{true}}(t) - \\hat{\\mathbf{p}}(t)$. Next, we zoom in on how clear-daylight camera sightlines keep that drift pinned near zero.",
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
      body: "Slide 1 showed how quickly an onboard belief wanders once vision disappears. In daylight, a camera keeps drift $\\delta\\mathbf{p}(t)$ near zero by locking onto stationary 3D world features, such as doorway corners or wall markers. We call these fixed anchors **landmarks**, drawn here as colored diamonds `L1` through `L6`.\n\nThe dashed blue wedge ahead of the drone marks the slice of the room its lens can see at once. Below the corridor sits a **1D pinhole sensor strip** representing one horizontal row of camera pixels. Whenever a straight sightline from a diamond falls inside the blue wedge, a matching colored dot lights up on the strip.\n\nThat horizontal viewing span is called the **field of view**, or `FOV`. For a sensor of pixel width $W_{\\text{px}}$ and lens focal length $f$ in pixels, geometry gives $\\text{FOV}_h = 2\\arctan(W_{\\text{px}} / (2f))$. Notice the intuition: a wider angle captures more spread-out sightlines, giving the drone stronger geometric leverage on both sideways motion and heading. Next, we compute exactly where each 3D diamond lands on that 1D pixel strip.",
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
      body: "Slide 2 showed sightlines lighting up colored dots on the bottom pixel strip. To predict where a landmark should appear, we first rewrite its fixed room coordinates $\\mathbf{p}_w$ from the moving drone's point of view. That change of perspective combines a 3D rotation matrix $R_{cw}$ with a translation vector $\\mathbf{t}_{cw}$ via $\\mathbf{p}_c = R_{cw}\\mathbf{p}_w + \\mathbf{t}_{cw} = (x_c, y_c, z_c)$. Mathematicians group all such rigid 3D motions into the space $SE(3)$, where $x_c$ is sideways offset and $z_c > 0$ is forward depth in meters.\n\nNext, a **pinhole camera model** flattens that 3D ray onto horizontal pixel coordinate $u = f (x_c / z_c) + c_x$, where $f$ is focal length in pixels and $c_x$ is the strip center. Do a quick gut check: a landmark straight ahead has $x_c = 0$, so it always lands at center pixel $c_x$; move it sideways or closer ($z_c$ smaller) and it shifts toward the strip edge.\n\nRaising $f$ magnifies central detail like a telephoto lens, yet shrinks $\\text{FOV}_h$ across the fixed sensor width. On screen right now, that narrower blue cone pushes outer anchor `L5` completely off the strip, weakening leverage against yaw drift. Next, we see what happens when every visual anchor vanishes at once.",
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
      body: "Cameras typically run at `30` frames per second and go blind in smoke, glare, or dark tunnels. To bridge gaps between frames, drones carry a fast motion chip running at `200` to `1000` Hz. It pairs an **accelerometer** (measuring linear acceleration in $\\text{m/s}^2$) with a **gyroscope** (measuring spin rate in $\\text{rad/s}$), together called an **inertial measurement unit**, or `IMU`. Fusing camera landmarks with `IMU` readings is called **visual-inertial odometry**, or `VIO`.\n\nInside the red blackout corridor on screen, the sensor strip goes blank and the estimator falls back on blind **dead reckoning**, integrating raw inertial readings alone. Real silicon accelerometers always carry a small hardware offset called **accelerometer bias** $b_a$ (in $\\text{m/s}^2$), which fools the estimator like a steady phantom push.\n\nIntegrating that constant push once builds linear velocity error $b_a \\Delta t$. Integrating velocity again bends position error quadratically as $\\Delta p_a(\\Delta t) = \\frac{1}{2} b_a \\Delta t^2$. Check the scaling: at $\\Delta t = 0$ drift is zero, while doubling blackout time quadruples position error! Next, we uncover an even faster drift hidden inside the gyroscope.",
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
      body: "Slide 4 showed that accelerometer bias $b_a$ bends position error quadratically with blackout time $\\Delta t$. Surprisingly, a tiny hardware **gyroscope bias** $b_g$ (measured in $\\text{rad/s}$ of false spin) is often far deadlier over multi-second blackouts.\n\nWhy does a tiny spin error wreck horizontal position? Because an accelerometer physically senses specific force, it cannot tell sideways acceleration apart from Earth's gravity ($g \\approx 9.81\\text{ m/s}^2$) without knowing which way is truly down. Without camera landmarks to anchor the horizon, estimated tilt drifts linearly as $b_g \\Delta t$. Subtracting gravity along that tilted axis leaks a growing phantom sideways acceleration of $g b_g \\Delta t$.\n\nIntegrating that linear ramp twice into velocity and position creates **cubic drift** $\\Delta p_g(\\Delta t) = \\frac{1}{6} g b_g \\Delta t^3$. Gut-check the exponent: doubling darkness duration multiplies this estimator artifact by `8x`, bending the red belief path sharply upward on screen. Next, we see how the drone tracks its own uncertainty and brakes before hitting a wall.",
      callout: "Tilt error leaks Earth's gravity horizontally into position as a cubic curve, so doubling blackout duration multiplies gyro-induced drift by 8x.",
      manimVideo: {
        src: "manim/lab41_se3_gravity_tilt_drift_3d.mp4",
        caption: "During a camera blackout, unanchored gyro bias tilts the drone's estimated 3D frame by b_g Δt, leaking Earth's vertical gravity horizontally as g·b_g·Δt and curving position belief into cubic (1/6) g·b_g·Δt³ drift."
      },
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
      body: "During real flight, a drone never sees the dashed gray truth curve, so it must estimate its own self-doubt from sensor noise specs alone. An **Error-State Kalman Filter**, or `ESKF`, tracks small errors in position, velocity, tilt, and bias alongside a covariance matrix $P$. At each tick, it grows that uncertainty via $P_{k+1} = F P_k F^\\top + Q$, where $F$ propagates past errors forward and $Q$ adds assumed sensor noise. On screen, orange and green ovals mark the filter's $2\\sigma$ **uncertainty ellipses**, enclosing `95%` of Gaussian error.\n\nHow do engineers verify in lab tests that those ovals tell the truth? They compute **Normalized Estimation Error Squared**, $\\text{NEES} = \\delta\\mathbf{p}^\\top P_{pp}^{-1}\\delta\\mathbf{p}$, which divides squared true error by predicted variance $P_{pp}$ (unlike live `NIS`, which checks camera residuals without ground truth). For 2D position, an honest $Q$ keeps `NEES` below the `95%` $\\chi^2_2$ ceiling of `5.99`.\n\nBecause wind gusts and bias jumps still break tidy bell curves near obstacles, **split-conformal calibration** scales causal spread $\\hat{\\sigma}_t$ by an empirical quantile $q_{1-\\alpha}$ from held-out flights. The resulting dashed blue rings trigger a **Safe Hover Brake** before touching `WALL` (as in [Lab 0.3](#lab=adjoints-and-conformal)). Now you will test all four stages directly.",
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
      body: "We begin in clear daylight before any blackout occurs, connecting directly to the $SE(3)$ camera projection from Slides 2 and 3. At the baseline lens setting ($f = 320\\text{ px}$), the wide blue viewing cone captures peripheral landmarks along both walls. Every colored dot, including `L5`, sits comfortably on the bottom 1D pinhole sensor strip.\n\nA camera engineer argues that magnifying distant objects ahead of the nose cannot push stationary landmarks like `L5` off the sensor, because pixel strip width $W_{\\text{px}}$ never changes. Test that claim directly on the live viewing cone and sensor strip to see whether an optical regime exists where `L5` exits the field of view completely.",
      tryPrompt:
        "Falsify the engineer's constant-coverage claim by finding a lens regime where peripheral landmark `L5` drops completely off the bottom pinhole sensor strip (you may also scrub the **Drone** handle).",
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
        prompt: "Falsify the constant-coverage claim by finding an optical regime where peripheral landmark L5 exits the pinhole sensor strip.",
        hint: "In pinhole projection $u = f(x_c / z_c) + c_x$, what happens to the projected pixel distance $|u - c_x|$ of an off-axis landmark when focal length $f$ grows on a fixed-width sensor?",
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
        "Rigid SE(3) transforms map 3D landmarks into the camera frame, where longer focal length improves center angular resolution at the cost of narrower FOV and edge-anchor loss.",
      whyExplanation:
        "You just refuted the constant-coverage claim using pinhole geometry $u = f(x_c / z_c) + c_x$. Scaling up focal length $f$ spreads small angles across more pixels, sharpening bearing resolution $\\sigma_\\theta \\approx \\sigma_{\\text{px}} / f$ near the nose. At the same time, it shrinks horizontal field of view $\\text{FOV}_h = 2\\arctan(W_{\\text{px}} / (2f))$ and pushes wide-angle anchors like `L5` past the strip edge. Because outer landmarks give the strongest leverage against yaw drift, `VIO` drones trade telephoto zoom for wide-angle global-shutter lenses.",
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
          body: "Step 1 showed how narrowing the viewing cone drops individual outer landmarks. Now consider the extreme case where smoke, glare, or an unlit tunnel erases every visual landmark at once. With zero pixel updates arriving, the drone's estimator must integrate raw inertial readings blind.\n\nWhy does blind flight degrade so much faster than a steady linear pace? First, constant accelerometer bias $b_a$ acts like a phantom push, so integrating it twice grows position error quadratically as $\\frac{1}{2} b_a \\Delta t^2$. Second, tiny gyroscope bias $b_g$ tilts the horizon linearly, leaking Earth's gravity $g$ horizontally into cubic drift $\\frac{1}{6} g b_g \\Delta t^3$. Next, you will put a linear drift assumption to the test inside the blackout corridor.",
          callout: "Doubling blackout duration quadruples accelerometer-bias error and multiplies gyro gravity-tilt drift by 8x.",
          presetPatch: { imuBias: 0.28, gyroBias: 0.01, focalPx: 420, blackoutLen: 2.2, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
        }
      ],
      body: "Building on Step 1's daylight lock, the drone now enters the shaded red blackout corridor where the sensor strip goes blank and navigation falls back on inertial dead reckoning. At the starting baseline (`1.6 s` darkness, `0.28 m/s²` accel bias, `0.010 rad/s` gyro bias), **Peak Total Drift** stays modest and the red belief curve barely parts from the dashed gray physical path.\n\nA mission planner extrapolates linearly from this short tunnel. They claim that because both sensor biases are tiny numbers, dead-reckoning error will stay safely below `1.20 m` even under harsher blind-flight regimes. Falsify that linear claim on the arena (remembering that only the onboard belief drifts while the real drone stays on the dashed gray curve) by reaching **Peak Total Drift** of at least `1.20 m`.",
      tryPrompt:
        "Falsify the mission planner's sub-meter linear extrapolation by finding a blind-flight regime where **Peak Total Drift** reaches at least `1.20 m`.",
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
        prompt: "Falsify the sub-meter drift claim during visual blackout by driving Peak Total Drift to at least `1.20 m`.",
        hint: "In $\\Delta p(\\Delta t) = \\frac{1}{2} b_a \\Delta t^2 + \\frac{1}{6} g b_g \\Delta t^3$, which quantities amplify the squared and cubed powers of blackout duration $\\Delta t$ far past a linear bound?",
        check: (sim, params) => runVioFromState(sim, params).peakDriftM >= 1.2,
        progressText: (sim, params) =>
          `Peak drift = ${runVioFromState(sim, params).peakDriftM.toFixed(2)} / 1.20 m`,
        insight:
          "Double-integrating accelerometer bias grows quadratically with time, while gyroscope tilt leaks Earth's gravity horizontally into cubic position drift."
      },
      takeaway:
        "During visual blackouts, accelerometer bias produces quadratic position drift while gyroscope bias leaks gravity into cubic drift.",
      whyExplanation:
        "You just refuted linear drift extrapolation on unaided silicon IMUs. Integrating constant accelerometer bias $b_a$ twice scales error as $\\frac{1}{2} b_a \\Delta t^2$, while uncalibrated gyroscope bias $b_g$ tilts the horizon linearly and leaks $g = 9.81\\text{ m/s}^2$ sideways as $\\frac{1}{6} g b_g \\Delta t^3$. Safe drone navigation therefore faces a clear hardware-versus-algorithm tradeoff: tactical-grade IMUs shrink $b_a, b_g$ at steep cost and weight, whereas frequent visual updates or downward optical flow cap $\\Delta t$ before the cubic term explodes.",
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
          body: "Step 2 showed blind inertial belief curving rapidly away from the dashed gray truth path. In real flight, no drone has a magic ground-truth wire showing how far its estimate has wandered. Instead, a 7-state **Error-State Kalman Filter**, or `ESKF`, tracks tiny perturbations in position, velocity, tilt, and bias alongside a covariance matrix $P$ representing honest self-doubt.\n\nAt every inertial tick, the filter grows that uncertainty via $P_{k+1} = F P_k F^\\top + Q$, where $F$ propagates past errors and $Q$ adds assumed sensor noise. That propagation makes the orange $2\\sigma$ uncertainty ellipses swell across the dark corridor. The moment landmarks return, a numerically stable **Joseph-form Kalman update** snaps $P$ back down to tight green bubbles. Next, we see how engineers test whether those bubbles tell the truth.",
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
          body: "Propagating covariance $P$ only keeps a robot safe if assumed sensor noise $Q$ matches reality. Suppose an engineer shrinks $Q$ optimistically so the uncertainty plots look neat and tight. That naive trick makes the filter silently overconfident and causes it to ignore new camera fixes when vision returns.\n\nTo catch that failure in motion-capture tests where truth is known, we compute **Normalized Estimation Error Squared**, or `NEES`: $\\delta \\mathbf{p}^\\top P_{pp}^{-1} \\delta \\mathbf{p}$. Notice what this ratio measures: squared true position error divided by the filter's own predicted variance $P_{pp}$. (Unlike live `NIS`, which checks camera measurement surprises $\\boldsymbol{\\nu}$ against innovation covariance $S$ without ground truth.) For 2D position at `95%` confidence, a chi-squared variable stays below `5.99`; values far above `5.99` expose dangerous overconfidence. Next, you will test a common filter-tuning misconception directly.",
          callout: "NIS audits live measurement residuals against S, while NEES audits true state error against P_pp with a 95% ceiling of 5.99.",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance"],
          focusHandles: [],
          hudIndices: [5, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
        }
      ],
      body: "At the baseline setting, the causal `ESKF` uses a calibrated process-noise model $Q$, so its expanding orange $2\\sigma$ uncertainty ovals honestly enclose the drifting red estimate and keep **Peak NEES** safely below the `5.99` chi-squared ceiling before snapping back to green upon visual relocalization.\n\nA teammate sees those wide orange ellipses inside the tunnel and claims that tightening the filter's assumed IMU noise makes the drone's navigation estimate cleaner and statistically tighter. Test whether that claim holds or actually destroys statistical consistency by finding a blackout regime where **Peak NEES** climbs above `5.99`, then answer the Concept Check.",
      tryPrompt:
        "Test the teammate's tighter-ellipse claim by reaching a statistically inconsistent blackout regime where **Peak NEES** exceeds `5.99`, then complete the Concept Check.",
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
        prompt: "Falsify the tighter-ellipse claim by reaching an inconsistent blackout regime where Peak NEES exceeds `5.99`.",
        hint: "In $P_{k+1} = F P_k F^\\top + Q$, how does shrinking the filter's assumed process noise $Q$ affect predicted variance $P_{pp}$ relative to true drift $\\delta\\mathbf{p}$ inside $\\text{NEES} = \\delta\\mathbf{p}^\\top P_{pp}^{-1}\\delta\\mathbf{p}$?",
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
          "In a 2D motion-capture test, a drone drifts $\\|\\delta\\mathbf{p}\\| = 1.4\\text{ m}$ inside a dark tunnel while its isotropic `ESKF` predicts $\\hat{\\sigma} = 0.35\\text{ m}$, giving $\\text{NEES} = 1.4^2 / 0.35^2 = 16.0 > 5.99$. A colleague says this high `NEES` means the filter is too conservative and proposes lowering $Q$ further. What is the flaw in their proposal?",
        options: [
          "Lowering $Q$ shrinks predicted covariance $P_{pp}$ even further, which divides by a smaller variance and drives $\\text{NEES}$ even higher while blinding the filter to real drift.",
          "High `NEES` proves the Kalman gain $K$ was too large during the blackout, so lowering $Q$ stabilizes visual updates.",
          "Lowering $Q$ physically reduces silicon accelerometer bias $b_a$ inside the tunnel so $\\|\\delta\\mathbf{p}\\|$ drops to zero.",
          "Because `NEES` measures live camera innovations without ground truth, changing $Q$ cannot affect it."
        ],
        correctIndex: 0,
        hint: "In $\\text{NEES} = \\delta\\mathbf{p}^\\top P_{pp}^{-1} \\delta\\mathbf{p}$, does predicted variance $P_{pp}$ sit in the numerator or the denominator, and does changing $Q$ alter true physical drift $\\delta\\mathbf{p}$?",
        explanation:
          "True drift $\\delta\\mathbf{p}$ comes from hardware IMU biases and does not shrink when you change software parameter $Q$. Because $P_{pp}$ sits in the inverse ($P_{pp}^{-1}$) inside `NEES`, lowering $Q$ makes $P_{pp}$ even smaller, inflating `NEES` further and shrinking Kalman gain $K$ when landmarks finally return."
      },
      takeaway:
        "Underestimating ESKF process noise Q causes filter overconfidence (NEES > 5.99), letting real drift escape outside the 2σ bubble.",
      whyExplanation:
        "You just refuted the claim that tighter ellipses mean better navigation. Shrinking assumed process noise $Q$ starved $P_{k+1} = F P_k F^\\top + Q$ without changing actual IMU drift $\\delta\\mathbf{p}$, so true error broke outside the $2\\sigma$ oval and drove `NEES` past `5.99`. Worse, an artificially tiny $P^-$ lowers Kalman gain $K$ when visual tracking returns, causing the filter to under-correct. Honest $Q$ tuning trades sleek-looking plots for calibrated self-doubt.",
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
          body: "Step 3 audited whether a Gaussian `ESKF` keeps its $2\\sigma$ ellipses honest under modeled sensor noise. Even a calibrated Kalman filter, however, assumes tidy bell-curve errors. Real drones still face wind gusts, frame drops, and thermal bias jumps near concrete walls, where raw parametric ellipses leave no safety buffer against heavy-tailed surprises.\n\n**Split-conformal calibration** builds a safety shield without assuming Gaussian noise. Engineers replay a held-out set of real flights and find the empirical multiplier $q_{1-\\alpha}$ needed so at least fraction $1 - \\alpha$ of true errors stay inside $q_{1-\\alpha} \\hat{\\sigma}_t$ (such as `95%` coverage at risk level $\\alpha = 0.05$). Next, you will test whether raw calibrated ellipses alone keep a blind drone safely away from `WALL`.",
          callout: "Inflating ESKF spread by an empirical split-conformal quantile turns Tube Margin into a distribution-free collision trigger.",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
          focusHandles: [],
          hudIndices: [0, 3, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.40 }
        }
      ],
      body: "On screen right now, the drone enters a `3.4 s` dark corridor right beside `WALL` with calibrated `ESKF` ellipses active, yet no hover braking triggers and the drifting estimate passes dangerously close to the obstacle. An operations lead claims that a well-calibrated parametric `ESKF` is already sufficient for obstacle safety without any distribution-free conformal shield.\n\nTest how clearance monitoring changes when a split-conformal safety envelope supervises the blind corridor, and achieve a protected flight state where the controller commands **SAFE HOVER BRAKE** before `WALL` impact. This links physical sensor kinematics directly to the distribution-free safety layers in [Lab 0.3](#lab=adjoints-and-conformal) and factor-graph localization in [Lab 4.5](#lab=ekf-factor-graph-slam).",
      tryPrompt:
        "Establish a distribution-free protected flight regime beside `WALL` that detects envelope intrusion early and commands **SAFE HOVER BRAKE** before impact.",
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
        prompt: "Reach a protected flight regime where the safety controller commands SAFE HOVER BRAKE before WALL impact.",
        hint: "When raw Gaussian $2\\sigma$ ellipses do not arrest motion near `WALL`, what happens to **Tube Margin** once an empirical split-conformal ring $q_{1-\\alpha}\\hat{\\sigma}_t$ actively guards the obstacle boundary?",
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
        "You just closed the loop from raw inertial drift to finite-sample collision avoidance. Scaling the causal filter's spread $\\hat{\\sigma}_t$ by calibration quantile $q_{1-\\alpha}$ builds an error envelope that holds with probability $\\ge 1 - \\alpha$ without assuming Gaussian tails, arresting forward motion the moment the dashed blue ring touches `WALL`. The honest engineering tradeoff is conservatism: stricter risk levels $\\alpha$ widen $q_{1-\\alpha}$ and trigger earlier hover stops, trading corridor throughput for guaranteed safety margin.",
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
        "A quadrotor swaps its wide-angle lens ($f = 320\\text{ px}$) for a telephoto lens ($f = 640\\text{ px}$) on the same fixed-width sensor strip. A teammate argues this strictly improves VIO yaw estimation because bearing resolution per pixel doubles. What is the geometric flaw in their claim?",
      options: [
        "Doubling $f$ doubles the viewing cone angle $\\text{FOV}_h$, flooding the tracker with blurry distant landmarks.",
        "Doubling $f$ leaves $\\text{FOV}_h$ unchanged because horizontal field of view depends only on landmark depth $z_c$.",
        "Doubling $f$ magnifies off-axis angles $f(x_c / z_c)$ twice as far from center $c_x$, narrowing $\\text{FOV}_h$ and pushing wide-angle peripheral anchors off the sensor strip.",
        "Doubling $f$ increases accelerometer bias $b_a$ proportionally during camera blackouts."
      ],
      correctIndex: 2,
      hint: "In $\\text{FOV}_h = 2\\arctan(W_{\\text{px}} / (2f))$, how does doubling $f$ in the denominator affect the widest ray angle that still lands on the sensor?",
      explanation:
        "Although larger $f$ improves central bearing precision $\\sigma_\\theta \\approx \\sigma_{\\text{px}} / f$, it halves the maximum tangent $W_{\\text{px}}/(2f)$ that fits on the strip. Outer landmarks like `L5` drop out of view, shortening feature track lifetimes and weakening angular leverage against yaw drift.",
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
        "Accelerometer-bias drift grows by `2x` and gyroscope gravity-tilt drift grows by `4x`.",
        "Both error terms grow by `4x` because both enter position through double integration of acceleration.",
        "Accelerometer-bias drift grows by `4x` and gyroscope gravity-tilt drift grows by `2x`."
      ],
      correctIndex: 0,
      hint: "What happens when you replace $\\Delta t$ with $2\\Delta t$ in $\\frac{1}{2} b_a \\Delta t^2$ versus $\\frac{1}{6} g b_g \\Delta t^3$?",
      explanation:
        "Double-integrating constant acceleration offset scales quadratically as $(2\\Delta t)^2 = 4\\Delta t^2$. Meanwhile, gyroscope bias tilts the horizon linearly ($b_g \\Delta t$), leaking gravity into a linearly growing horizontal acceleration whose double integral scales cubically as $(2\\Delta t)^3 = 8\\Delta t^3$.",
      presetPatch: { imuBias: 0.28, gyroBias: 0.01, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
    },
    {
      id: "lab41-q3",
      kicker: "Concept Check",
      title: "Diagnosing Filter Overconfidence via NEES",
      question:
        "In a motion-capture bench test of a 2D VIO estimator, the `95%` $\\chi^2_2$ consistency threshold is `5.99`, yet the filter logs $\\text{NEES} = 18.0$ inside a tunnel. What does this diagnostic reveal, and why can it not be measured online during real flight?",
      options: [
        "The filter is overly conservative ($Q$ too large), and `NEES` requires a live camera innovation $\\boldsymbol{\\nu}$ that vanishes in tunnels.",
        "The camera tracked too many redundant landmarks at once, inflating innovation covariance $S$ past `5.99`.",
        "The filter's measurement noise $R$ was set too high, and `NEES` requires knowing the exact focal length $f$.",
        "The filter is dangerously overconfident (true drift $\\delta\\mathbf{p}$ far exceeds predicted variance $P_{pp}$), and computing `NEES` requires ground-truth position unavailable in real flight."
      ],
      correctIndex: 3,
      hint: "Which two quantities enter $\\text{NEES} = \\delta\\mathbf{p}^\\top P_{pp}^{-1} \\delta\\mathbf{p}$, and which one is hidden from an onboard drone during real missions?",
      explanation:
        "A `NEES` of `18.0` far exceeds `5.99` because squared true error $\\|\\delta\\mathbf{p}\\|^2$ vastly outstrips predicted variance $P_{pp}$, exposing an underestimated process-noise model $Q$. Because true error $\\delta\\mathbf{p} = \\mathbf{p}_{\\text{true}} - \\hat{\\mathbf{p}}$ requires ground truth, `NEES` is an offline bench audit while online flight relies on `NIS`.",
      presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: true },
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
    },
    {
      id: "lab41-q4",
      kicker: "Concept Check",
      title: "Relocalization Updates and the Cost of Overconfident Q",
      question:
        "Exiting a dark tunnel, a calibrated `ESKF` snaps its swollen orange $2\\sigma$ ovals back to tight green circles via a Joseph-form update. Why does an overconfident filter (with underestimated $Q$) recover much more poorly at that exact relocalization moment?",
      options: [
        "Because process noise $Q$ enters the Joseph update with a negative sign that inflates $P^+$ on relocalization.",
        "Because its artificially tiny predicted covariance $P^-$ produces a tiny Kalman gain $K = P^- H^\\top (H P^- H^\\top + R)^{-1}$, causing the filter to under-trust fresh landmark fixes.",
        "Because underestimating $Q$ disables the pinhole camera projection equation $u = f(x_c / z_c) + c_x$.",
        "Because an overconfident filter cannot compute the inverse of a `2x2` position covariance block."
      ],
      correctIndex: 1,
      hint: "Inspect the Kalman gain $K = P^- H^\\top (H P^- H^\\top + R)^{-1}$: what happens to $K$ when the filter claims its prior covariance $P^-$ is tiny compared to measurement noise $R$?",
      explanation:
        "During darkness, only prediction $P_{k+1} = F P_k F^\\top + Q$ runs. When landmarks reappear, Kalman gain $K$ weighs prior doubt $P^-$ against camera noise $R$: if underestimated $Q$ kept $P^-$ artificially small, $K$ shrinks and the estimator stubbornly clings to its drifted dead-reckoning belief instead of snapping onto the visual fix.",
      presetPatch: { imuBias: 0.3, gyroBias: 0.01, focalPx: 420, blackoutLen: 2.4, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.46 }
    },
    {
      id: "lab41-q5",
      kicker: "Concept Check",
      title: "Guarantee and Limits of Split-Conformal Safety Tubes",
      question:
        "From held-out flight logs, an engineer calibrates a `95%` split-conformal multiplier $q_{0.95} = 2.6$ to form safety radius $r_t = 2.6\\,\\hat{\\sigma}_t$ around the drone. If causal spread reaches $\\hat{\\sigma}_t = 0.30\\text{ m}$ at distance `0.72 m` from `WALL`, what should the brake monitor do, and what assumption underpins this coverage guarantee?",
      options: [
        "Keep flying because raw $2\\sigma = 0.60\\text{ m} < 0.72\\text{ m}$; conformal guarantees require strictly Gaussian IMU errors.",
        "Command **SAFE HOVER BRAKE** because $r_t = 0.78\\text{ m} > 0.72\\text{ m}$, guaranteeing `100%` collision immunity even under arbitrarily harsh unseen storm shifts.",
        "Command **SAFE HOVER BRAKE** because $r_t = 2.6 \\times 0.30 = 0.78\\text{ m} > 0.72\\text{ m}$, delivering finite-sample distribution-free $\\ge 95\\%$ coverage when test flights are exchangeable with calibration logs.",
        "Disable `ESKF` propagation so $\\hat{\\sigma}_t$ freezes at `0.30 m` until the drone passes `WALL`."
      ],
      correctIndex: 2,
      hint: "Compute $r_t = q_{0.95} \\hat{\\sigma}_t$ against the `0.72 m` clearance to `WALL`, and recall what distributional assumption split-conformal prediction replaces Gaussianity with?",
      explanation:
        "The conformal safety radius is $r_t = 2.6 \\times 0.30 = 0.78\\text{ m}$, which exceeds the `0.72 m` wall clearance and triggers **SAFE HOVER BRAKE**. Split-conformal calibration drops Gaussian tail assumptions in favor of finite-sample coverage $\\ge 1 - \\alpha$, provided test conditions remain exchangeable with (or importance-weighted against) the calibration flight distribution.",
      presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: true, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.42 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-blindfold",
      slideIds: ["intro-0-overview", "intro-1-blindfold"],
      title: "True Physical Kinematics vs Onboard Belief Drift and VIO Unobservability",
      category: "theory",
      markdown: "In state estimation, the physical vehicle evolves smoothly on $SE(3) \\times \\mathbb{R}^3$ via Newtonian kinematics $(\\mathbf{p}_t, \\mathbf{v}_t, R_t)$, whereas the onboard estimator propagates a separate belief $(\\hat{\\mathbf{p}}_t, \\hat{\\mathbf{v}}_t, \\hat{R}_t)$ whose open-loop error $\\delta\\mathbf{p}_t = \\mathbf{p}_t - \\hat{\\mathbf{p}}_t$ diverges whenever exteroceptive measurements drop out. Even with continuous vision and IMU fusion, nonlinear observability analysis proves visual-inertial odometry retains four globally unobservable gauge directions (3D global position and yaw about the gravity vector), while roll, pitch, and metric scale become observable only under non-degenerate acceleration excitation [@sola2017; @barfoot2017].",
      formula: "\\delta\\mathbf{p}_t = \\mathbf{p}_{\\text{true}}(t) - \\hat{\\mathbf{p}}(t), \\qquad \\dim\\ker(\\mathcal{O}_{\\text{VIO}}) = 4 \\;(\\mathbf{p}_w, \\psi)",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-intro-2-camera-strip",
      slideId: "intro-2-camera-strip",
      title: "Perspective Sightlines, Bearing-Only Triangulation, and Scale Observability",
      category: "theory",
      markdown: "A monocular pinhole camera measures unit bearing rays $\\mathbf{r}_i = \\mathbf{p}_{c,i}/\\|\\mathbf{p}_{c,i}\\|_2$ rather than metric range, so a single frame leaves depth completely unobservable and pure monocular VO suffers a global scale ambiguity. Triangulating stationary landmarks across baseline motion recovers relative pose and depth up to scale, while wide angular separation across the horizontal sensor strip improves the singular values of the reprojection Jacobian $J_\\pi$, decoupling yaw rotation from sideways translation and preventing degenerate pure-rotation drift [@barfoot2017].",
      formula: "\\mathbf{r}_i = \\frac{\\mathbf{p}_{c,i}}{\\|\\mathbf{p}_{c,i}\\|_2}, \\qquad \\text{FOV}_h = 2\\arctan\\!\\left(\\frac{W_{\\text{px}}}{2f}\\right)",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-3-se3-frame",
      slideId: "intro-3-se3-frame",
      title: "SE(3) World-to-Camera Inversion, Cheirality, and Reprojection Jacobian",
      category: "theory",
      markdown: "Given camera pose $T_{wc} = (R_{wc}, \\mathbf{C}_w) \\in SE(3)$, inverting the block matrix yields $R_{cw} = R_{wc}^\\top$ and $\\mathbf{t}_{cw} = -R_{wc}^\\top\\mathbf{C}_w$, mapping world points to $\\mathbf{p}_c = R_{wc}^\\top(\\mathbf{p}_w - \\mathbf{C}_w)$. Perspective projection $u = f(x_c / z_c) + c_x$ is defined only under the cheirality condition $z_c > 0$; as $z_c \\to 0^+$, the projection Jacobian $\\partial u / \\partial \\mathbf{p}_c = [f/z_c, 0, -f x_c / z_c^2]$ diverges, which is why front-end VIO rejects near-plane features and parameterizes distant landmarks with inverse depth $\\rho = 1/z_c$ [@sola2017; @barfoot2017].",
      formula: "\\mathbf{p}_c = R_{wc}^\\top(\\mathbf{p}_w - \\mathbf{C}_w), \\qquad \\frac{\\partial u}{\\partial \\mathbf{p}_c} = \\begin{bmatrix} f/z_c & 0 & -f x_c / z_c^2 \\end{bmatrix}",
      citations: ["sola2017", "barfoot2017"]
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
