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
      body: "Walk blindfolded down a dark hallway counting paces, and tiny missteps bend your imagined path toward the wall. A quadrotor drone faces the same puzzle inside a dimly lit tunnel where cameras lose all visual features. On screen right now, the dashed gray line is the drone's **real physical flight path**, while the solid colored path is its **onboard position belief** curving off course inside the red blackout zone. The drone never teleports; its internal *belief* drifts.",
      callout: "Dashed gray shows the true drone trajectory; solid red shows onboard position belief bending during camera blackout.",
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
      body: "In clear daylight, the drone stays anchored by tracking fixed 3D **landmarks** (the colored diamond markers `L1..L6` along the corridor). The blue dashed wedge in front of the drone is its camera's **field of view (`FOV`)**, and the bar at the bottom is its **1D pinhole camera sensor strip**. Every dot on that bottom strip shows where a straight sightline from a diamond hits the camera's pixel row.",
      callout: "Only diamonds inside the blue FOV wedge appear as colored dots along the bottom pinhole sensor strip.",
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
      body: "To predict which pixel each landmark hits, the drone transforms world points into its moving camera frame using **`SE(3)`** (rigid 3D rotation `R_cw` plus shift `t_cw`), giving camera coordinates `(x_c, z_c)` ahead of the lens. A pinhole lens then maps each ray to pixel `u = f (x_c / z_c) + c_x`, where `f` is **focal length** and `c_x` is image center. Zooming in (`f = 640 px`) magnifies center detail yet narrows the blue cone, dropping edge landmarks like `L5` off the strip.",
      callout: "Higher focal length f narrows the viewing cone so peripheral landmarks exit the sensor strip sooner.",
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
      body: "Between camera frames, an **inertial measurement unit (`IMU`)** runs at 200 to 1000 Hz using two chips: an **accelerometer** (linear pushes) and a **gyroscope** (spin rate). Fusing camera frames with IMU motion is called **visual-inertial odometry (`VIO`)**. Inside a dark tunnel, the drone relies on pure **dead reckoning** from the IMU. Even a tiny constant accelerometer bias `b_a` acts like a phantom push: velocity drifts as `b_a · Δt`, and integrating speed into position bends error quadratically as `½ b_a Δt²` (doubling `Δt` quadruples drift).",
      callout: "Doubling blackout duration Δt quadruples position drift caused by constant accelerometer bias bₐ.",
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
      body: "Gyroscope bias `b_g` is even deadlier because accelerometers cannot separate sideways acceleration from tilted gravity. A small spin offset `b_g` slowly tilts the drone's imagined horizon by angle `b_g · Δt`, leaking Earth's gravity (`g ≈ 9.81 m/s²`) horizontally as a growing fake acceleration (`g b_g Δt`). Integrating twice more produces **cubic position drift (`⅙ g b_g Δt³`)**, so doubling blackout time multiplies tilt error by **`8×`**.",
      callout: "Compare pure accel drift (t²) against total drift with gyro gravity-tilt (t³): doubling Δt multiplies tilt error 8×.",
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
      body: "Without ground truth in flight, a 7-state **Error-State Kalman Filter (`ESKF`)** tracks small errors around IMU integration to grow **`2σ` ellipses** (95% uncertainty bubbles) from assumed noise `Q`. We audit filter honesty using **`NEES`** (Normalized Estimation Error Squared: true squared position error divided by predicted variance `P_pp`, distinct from sensor-residual `NIS`), which stays below `5.99` (the 2D 95% chi-squared ceiling) if `Q` is honest. Multiplying `σ_t` by a **split-conformal quantile `q_{1-α}`** draws dashed blue rings that trigger a safe hover brake before `WALL` impact.",
      callout: "Dashed blue conformal tubes wrap calibrated 2σ bubbles to trigger an early hover brake clear of WALL.",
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
      body: "We begin in clear daylight before any visual blackout occurs. A rigid `SE(3)` transform maps each 3D diamond landmark into the drone's camera frame, and pinhole projection scales its angle by focal length `f` onto the bottom sensor strip. Raise **Focal Length (f)** past `640 px` to narrow the blue viewing cone and watch peripheral landmark `L5` drop off the strip.",
      tryPrompt:
        "Raise **Focal Length (f)** from `320 px` past `640 px` (or drag the **Drone** handle) until peripheral landmark `L5` exits the sensor strip.",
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
        prompt: "Raise Focal Length (f) to ≥ 640 px so peripheral landmark L5 exits the FOV strip",
        check: (_sim, params) => Number(params.focalPx ?? 320) >= 640,
        progressText: (_sim, params) => {
          const f = Number(params.focalPx ?? 320);
          const fov = ((Math.atan(160 / f) * 180) / Math.PI) * 2;
          return `f = ${f.toFixed(0)} / 640 px · FOV ${fov.toFixed(0)}°`;
        },
        insight:
          "Narrowing the field of view drops peripheral features sooner, leaving fewer visual anchors for pose tracking."
      },
      takeaway:
        "Rigid SE(3) transforms map 3D landmarks into the camera frame, where larger focal length narrows FOV and drops edge features.",
      whyExplanation:
        "Zooming in with a longer focal length narrowed the camera's field of view and pushed outer landmarks off the image sensor. In real-world navigation, narrower lenses sacrifice peripheral visual anchors, making pose tracking much more fragile during fast turns.",
      formalization: {
        label: "SE(3) Transform & Pinhole Projection",
        formula:
          "\\mathbf{p}_c = R_{cw}\\mathbf{p}_w + \\mathbf{t}_{cw}, \\qquad u = f\\frac{x_c}{z_c} + c_x",
        note: "World-to-camera pose $(R_{cw}, \\mathbf{t}_{cw}) \\in SE(3)$ brings landmarks in front of the lens ($z_c > 0$) before scaling by focal length $f$ [@sola2017].",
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
          body: "Step 1 showed how camera landmarks pin position cleanly when visible. Now suppose dust, glare, or an unlit tunnel blocks every feature for several seconds. With zero camera updates, the drone must double-integrate raw accelerometer readings (constant bias b_a creates ½ b_a Δt² drift) and integrate gyroscope readings (bias b_g tilts gravity g into ⅙ g b_g Δt³ horizontal error). Because time is squared and cubed, blind drift explodes far faster than linear pacing.",
          callout: "Doubling blackout duration Δt quadruples accel-bias error and multiplies gyro gravity-leak drift by 8x.",
          presetPatch: { imuBias: 0.28, gyroBias: 0.01, focalPx: 420, blackoutLen: 2.2, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
        }
      ],
      body: "Step 1 showed how clear-daylight landmarks lock position down. Now the drone flies straight into the red shaded blackout corridor where every camera feature vanishes and onboard navigation falls back on blind **IMU** (inertial measurement unit) dead reckoning. Double-integrating constant accelerometer bias `b_a` adds quadratic error (`½ b_a Δt²`), while gyroscope bias `b_g` tilts Earth's gravity `g` into cubic horizontal drift (`⅙ g b_g Δt³`). Widen **Blackout Duration (Δt)** or raise biases until **Peak Total Drift** exceeds `1.20 m`.",
      tryPrompt:
        "Widen **Blackout Duration (Δt)** to `≥ 3.2 s` or tune **IMU Accel Bias** / **Gyro Bias** until peak drift reaches `≥ 1.20 m`.",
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
        prompt: "Widen blackout or raise biases until Peak Total Drift reaches ≥ 1.20 m",
        check: (sim, params) => runVioFromState(sim, params).peakDriftM >= 1.2,
        progressText: (sim, params) =>
          `Peak drift = ${runVioFromState(sim, params).peakDriftM.toFixed(2)} / 1.20 m`,
        insight:
          "Double-integrating accel bias grows quadratically (t²), while gyro tilt leaks gravity into horizontal acceleration cubically (t³)."
      },
      takeaway:
        "During visual blackouts, accel bias creates quadratic position drift while gyro bias tilts gravity into cubic drift.",
      whyExplanation:
        "Widening the blackout proved that pure inertial dead reckoning does not drift at a steady pace; it curves away faster every second. Double-integrating accelerometer bias bends position quadratically, while tiny gyroscope tilt errors leak gravity into horizontal acceleration cubically, making long blind flights impossible without visual updates.",
      formalization: {
        label: "Pure-IMU Blackout Drift Scaling",
        formula:
          "\\Delta p(\\Delta t) = \\frac{1}{2}\\,b_a\\,\\Delta t^2 + \\frac{1}{6}\\,g\\,b_g\\,\\Delta t^3",
        note: "Doubling blackout time $\\Delta t$ quadruples accelerometer bias drift and multiplies gyro gravity-tilt drift by $8\\times$ [@sola2017].",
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
          body: "In flight, a drone cannot see the dashed true path, so it tracks a 7-element error vector (position, velocity, and tilt/bias offsets) inside an Error-State Kalman Filter (ESKF). Each step propagates uncertainty matrix P using transition matrix F and assumed process noise Q via P_{k+1} = F P_k Fᵀ + Q, swelling the 2σ ellipses inside the blackout. Once landmarks reappear outside the tunnel, a Joseph-form Kalman measurement update contracts P again.",
          callout: "Notice how 2σ bubbles grow steadily across the blackout tunnel and snap tight again as soon as landmarks return.",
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
          body: "How do engineers verify that predicted covariance P tells the truth? In offline bench tests with ground truth, we compute NEES (Normalized Estimation Error Squared): squared true state error δpᵀ P_pp⁻¹ δp, which differs from NIS (Normalized Innovation Squared, which tests live camera measurement residuals ν against S without needing ground truth). For 2D position at 95% confidence (chi-squared with 2 degrees of freedom), calibrated NEES stays below 5.99.",
          callout: "NIS checks measurement surprise against S; NEES checks true state error δp against P_pp (95% bound = 5.99).",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance"],
          focusHandles: [],
          hudIndices: [5, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
        }
      ],
      body: "Seeing that runaway drift, we now test whether the filter knows how uncertain it really is. A causal Error-State Kalman Filter (`ESKF`) grows `2σ` ellipses using assumed process noise `Q` and contracts them via Joseph-form visual updates once landmarks return. Toggle **Underestimated Q** to shrink `Q` and watch `NEES` spike past the `95%` consistency ceiling (`5.99`).",
      tryPrompt:
        "Toggle **Underestimated Q** to **Overconfident (Small Q)**, compare the `2σ` ellipse against true drift, and answer the Concept Check.",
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
        prompt: "Toggle Underestimated Q to Overconfident (Small Q) to trigger NEES > 5.99 inconsistency",
        check: (sim, params) =>
          Boolean(params.underestimatedQ) && runVioFromState(sim, params).inconsistentSteps > 0,
        progressText: (sim, params) => {
          const vio = runVioFromState(sim, params);
          return `Q: ${params.underestimatedQ ? "Overconfident" : "Calibrated"} · Peak NEES ${vio.peakNees.toFixed(1)} (target > 5.99)`;
        },
        insight:
          "When assumed Q is too small, the 2σ ellipse underestimates real bias drift and the filter becomes dangerously overconfident."
      },
      microCheck: {
        question:
          "Why does underestimating process noise Q break ESKF safety during a blackout?",
        options: [
          "It disables the pinhole camera focal length permanently.",
          "Its 2σ covariance envelope shrinks inside the true drift (NEES > 5.99), hiding real position error.",
          "It forces accelerometer bias bₐ to zero automatically.",
          "It turns gravity upward so drift cancels itself out."
        ],
        correctIndex: 1,
        hint: "Compare the 2σ ellipse radius around the red path against the gap between the true dashed curve and the red estimated curve.",
        explanation:
          "A causal ESKF propagates $P_{k+1} = F P_k F^\\top + Q$ without seeing ground truth; shrinking $Q$ makes the filter falsely certain while true error escapes $2\\sigma$."
      },
      takeaway:
        "Underestimating ESKF process noise Q causes filter overconfidence (NEES > 5.99), letting true drift escape the 2σ bound.",
      whyExplanation:
        "Shrinking process noise Q triggered NEES > 5.99 because the true drift escaped outside the overly tight 2σ bubbles, proving filter overconfidence. Only re-observing landmarks outside the tunnel triggers a Joseph-form Kalman update that legitimately shrinks P back down.",
      formalization: {
        label: "Causal 7×7 ESKF Propagation & NEES",
        formula:
          "P_{k+1} = F P_k F^\\top + Q, \\qquad \\text{NEES}_k = \\delta\\mathbf{p}_k^\\top P_{pp,k}^{-1}\\delta\\mathbf{p}_k",
        note: "Under calibrated $Q$, 2D position NEES stays below the $95\\%$ $\\chi^2_2$ threshold ($5.99$); Joseph-form visual updates contract $P$ on relocalization [@sola2017].",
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
          body: "Even a well-tuned ESKF assumes neat Gaussian noise, which real vibrations or sudden gusts can violate near a solid obstacle. Split-conformal calibration solves this empirically: on a held-out calibration flight log, we measure the multiplier q_{1-α} needed so fraction (1 − α) of true errors stay inside q_{1-α} · σ̂_t (at risk level α = 5%, 95% coverage). Wrapping those inflated dashed blue rings around the drone turns Tube Margin (minClearanceM) into a reliable collision monitor.",
          callout: "When the inflated dashed blue conformal tube touches WALL, the controller triggers SAFE HOVER BRAKE early.",
          presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: false, underestimatedQ: false },
          visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
          focusHandles: [],
          hudIndices: [0, 3, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.40 }
        }
      ],
      body: "Step 3 checked whether our **ESKF** keeps its Gaussian **`2σ` ellipses** (95% bell-curve bubbles from noise `Q`) honest against drift. Real gusts and vibrations trigger non-Gaussian outliers that break neat ellipses near obstacles. **Split-conformal calibration** measures an empirical quantile `q_{1-α}` on held-out logs (`1 − α` coverage) and wraps each bubble in the wider dashed blue ring. Activate **Conformal Safety Tube Hover** so this inflated tube touches `WALL` early and triggers safe hover braking before collision.",
      tryPrompt:
        "Toggle **Conformal Safety Tube Hover** to **Active** so the inflated tube detects wall intrusion and triggers **SAFE HOVER BRAKE**.",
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
        prompt: "Activate Conformal Safety Tube Hover so the drone triggers SAFE HOVER BRAKE before wall impact",
        check: (sim, params) =>
          Boolean(params.conformalBrake) && runVioFromState(sim, params).brakeTriggered,
        progressText: (sim, params) => {
          const vio = runVioFromState(sim, params);
          return `Brake: ${params.conformalBrake ? "Active" : "Off"} · Margin ${vio.minClearanceM.toFixed(2)} m · ${vio.brakeTriggered ? "SAFE HOVER BRAKE ✓" : "Enable brake to protect"}`;
        },
        insight:
          "Inflating 2σ ellipses by a split-conformal quantile guarantees collision clearance triggers a hover brake before impact."
      },
      takeaway:
        "Conformal safety tubes inflate ESKF uncertainty with distribution-free quantiles to trigger a guaranteed hover brake before collision.",
      whyExplanation:
        "Activating the conformal safety tube inflated the filter's uncertainty bubbles enough to cover finite-sample calibration errors and trigger an early hover brake before reaching the wall. Autonomous flight controllers rely on calibrated safety envelopes like this to guarantee collision-free navigation during temporary sensor dropouts.",
      formalization: {
        label: "Split-Conformal Safety Tube",
        formula:
          "\\mathbb{P}\\big(\\|\\mathbf{p}_{\\text{true}} - \\hat{\\mathbf{p}}\\| \\le q_{1-\\alpha}\\,\\hat{\\sigma}_t\\big) \\ge 1 - \\alpha",
        note: "Multiplying causal $\\hat{\\sigma}_t$ by the empirical quantile $q_{1-\\alpha}$ gives finite-sample coverage guarantees for real-time edge VIO [@tibshirani2019; @asyncvla2026].",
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
        "In a pinhole camera model u = f * (x_c / z_c) + c_x, what happens to the field of view (FOV) and peripheral landmarks when you double focal length f?",
      options: [
        "FOV widens and brings extra peripheral landmarks into view.",
        "FOV stays identical because focal length only shifts brightness.",
        "FOV narrows, zooming in and pushing peripheral landmarks off the sensor strip.",
        "Depth z_c flips sign so landmarks move behind the camera."
      ],
      correctIndex: 2,
      hint: "Compute how atan(half_sensor_width / f) changes as f gets larger.",
      explanation:
        "Doubling focal length f narrows the horizontal viewing cone, dropping edge landmarks like L5 that help constrain rotation and drift.",
      presetPatch: { imuBias: 0.1, gyroBias: 0.004, focalPx: 660, blackoutLen: 1.0, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.56 }
    },
    {
      id: "lab41-q2",
      kicker: "Concept Check",
      title: "Scaling of IMU Drift During a Blackout",
      question:
        "During a pure-IMU visual blackout, if blackout duration Δt doubles, by what factors do accelerometer-bias drift (0.5*b_a*Δt^2) and gyro gravity-tilt drift ((1/6)*g*b_g*Δt^3) grow?",
      options: [
        "Accel drift grows 4x and gyro gravity-tilt drift grows 8x.",
        "Both grow linearly by 2x.",
        "Accel drift grows 2x and gyro drift grows 4x.",
        "Neither grows because bias cancels automatically over time."
      ],
      correctIndex: 0,
      hint: "Plug 2 * Δt into Δt^2 and Δt^3 separately.",
      explanation:
        "Double-integrating constant acceleration bias grows as (2)^2 = 4x, while integrating tilt error that leaks gravity into horizontal motion grows as (2)^3 = 8x.",
      presetPatch: { imuBias: 0.28, gyroBias: 0.01, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.44 }
    },
    {
      id: "lab41-q3",
      kicker: "Concept Check",
      title: "Diagnosing Filter Overconfidence via NEES",
      question:
        "For 2D position estimation, the 95% chi-squared consistency bound on NEES is 5.99. What does NEES = 18.0 during a blackout indicate?",
      options: [
        "The filter is overly conservative and its uncertainty bubbles are too large.",
        "The camera has detected too many visual landmarks.",
        "Gravity dropped to zero inside the blackout zone.",
        "The filter is dangerously overconfident: true drift lies far outside its predicted covariance ellipse."
      ],
      correctIndex: 3,
      hint: "Check the numerator (squared position error) divided by predicted variance P_pp inside NEES.",
      explanation:
        "Large NEES occurs when actual position error far exceeds the covariance ellipse radius P_pp, typically caused by underestimating process noise Q.",
      presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.0, conformalBrake: false, underestimatedQ: true },
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.42 }
    },
    {
      id: "lab41-q4",
      kicker: "Concept Check",
      title: "What Restores ESKF Uncertainty After Blackout",
      question:
        "Why do the green and orange ESKF covariance ellipses suddenly shrink once the drone exits the red blackout zone?",
      options: [
        "Process noise Q turns negative outside the tunnel.",
        "Re-observing visual landmarks supplies a measurement update (Joseph-form correction) that collapses accumulated drift uncertainty.",
        "IMU biases reset instantaneously to zero when cameras see light.",
        "The safety brake freezes time so uncertainty stops growing."
      ],
      correctIndex: 1,
      hint: "Compare pure IMU prediction inside the blackout with landmark fusion right after leaving it.",
      explanation:
        "Re-acquiring known 3D landmarks triggers a Kalman measurement update that bounds both position error and estimated covariance P.",
      presetPatch: { imuBias: 0.3, gyroBias: 0.01, focalPx: 420, blackoutLen: 2.4, conformalBrake: false, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout", "covariance"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.46 }
    },
    {
      id: "lab41-q5",
      kicker: "Concept Check",
      title: "Purpose of Split-Conformal Safety Tubes",
      question:
        "What guarantee does multiplying causal filter spread σ_t by an empirical split-conformal quantile q_{1-α} provide near an obstacle?",
      options: [
        "It eliminates all accelerometer and gyroscope biases permanently.",
        "It guarantees zero flight drag inside indoor corridors.",
        "It yields finite-sample probabilistic coverage so the inflated dashed blue ring catches true error and triggers a hover brake before wall impact.",
        "It allows flying indefinitely without ever looking at camera frames."
      ],
      correctIndex: 2,
      hint: "Read P(||p_true - p_hat|| <= q_{1-α} * σ_t) >= 1 - α.",
      explanation:
        "Split-conformal calibration inflates raw filter spread into a distribution-free safety envelope so safety monitors brake conservatively before collision.",
      presetPatch: { imuBias: 0.34, gyroBias: 0.012, focalPx: 420, blackoutLen: 3.4, conformalBrake: true, underestimatedQ: false },
      visibleLayers: ["arena", "sensor", "blackout", "covariance", "obstacle"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.42 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-se3-pinhole",
      title: "SE(3) Kinematics & Pinhole Camera Model",
      category: "theory",
      markdown: "A rigid camera pose $(R_{wc}, \\mathbf{C}_w) \\in SE(3)$ maps world coordinates via the inverse transform $R_{cw} = R_{wc}^\\top$, $\\mathbf{t}_{cw} = -R_{cw}\\mathbf{C}_w$. Points with $z_c > 0$ project onto normalized image coordinates $(x_c/z_c, y_c/z_c)$ scaled by focal length $f$.",
      formula: "\\mathbf{p}_c = R_{cw}\\mathbf{p}_w + \\mathbf{t}_{cw}, \\qquad u = f\\frac{x_c}{z_c} + c_x",
      citations: ["sola2017"]
    },
    {
      id: "dd-eskf-drift",
      title: "Error-State Kalman Filter & Quadratic Drift",
      category: "architecture",
      markdown: "In an Error-State Kalman Filter (ESKF), nominal state integrates raw IMU readings while error covariance propagates causally via $P_{k+1} = F P_k F^\\top + Q$. Without visual corrections, accelerometer bias $b_a$ and gyro gravity-tilt bias $b_g$ produce quadratic and cubic position error growth.",
      formula: "\\Delta p(\\Delta t) = \\frac{1}{2}\\,b_a\\,\\Delta t^2 + \\frac{1}{6}\\,g\\,b_g\\,\\Delta t^3, \\qquad P_{k+1} = F P_k F^\\top + Q",
      citations: ["sola2017"]
    },
    {
      id: "dd-edge-conformal",
      title: "Low-Power C++20/Rust Edge VIO & Tubes",
      category: "systems",
      markdown: "Production drone/humanoid stacks run tightly coupled IMU pre-integration at 200 to 1000 Hz in memory-safe C++20/Rust threads alongside asynchronous 30 Hz keyframe optimization, wrapping covariance ellipses with weighted conformal quantiles for guaranteed collision avoidance under sensor shift.",
      formula: "\\mathbb{P}\\big(\\|\\mathbf{p}_{\\text{true}} - \\hat{\\mathbf{p}}\\| \\le q_{1-\\alpha}\\,\\hat{\\sigma}_t\\big) \\ge 1 - \\alpha",
      citations: ["tibshirani2019", "asyncvla2026"]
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
