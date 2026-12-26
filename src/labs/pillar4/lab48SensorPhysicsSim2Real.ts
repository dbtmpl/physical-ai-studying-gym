import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  viridis
} from "../../components/canvasPrimitives";
import {
  computeExtrinsicGroundOffset,
  computeStereoDepthUncertainty,
  runSim2RealClosedLoop,
  simulateRollingShutterCorridor,
  type Sim2RealMode
} from "../../sim/worldModelSensors";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export type Lab48Mode = "sensors" | "sysid";

export interface Lab48Sim {
  yawRateRadS: number;
  lastParamYawRate: number;
  readoutTimeMs: number;
  lastParamReadoutMs: number;
  stereoDepthZ: number;
  lastParamDepthZ: number;
  stereoBaselineB: number;
  lastParamBaselineB: number;
  trueInvMass: number;
  lastParamInvMass: number;
  trueDamping: number;
  lastParamDamping: number;
  forgettingFactor: number;
  lastParamLambda: number;
  lastLayout?: {
    left: { x: number; y: number; w: number; h: number };
    right: { x: number; y: number; w: number; h: number };
    showLeft: boolean;
    showRight: boolean;
    li?: SafeRect;
    ri?: SafeRect;
  };
}

function syncFromParams(sim: Lab48Sim, params: LabParams) {
  const pYaw = Number(params.yawRateRadS ?? 1.8);
  if (Math.abs(pYaw - sim.lastParamYawRate) > 1e-4) {
    sim.yawRateRadS = pYaw;
    sim.lastParamYawRate = pYaw;
  }
  const pRead = Number(params.readoutTimeMs ?? 28);
  if (Math.abs(pRead - sim.lastParamReadoutMs) > 1e-4) {
    sim.readoutTimeMs = pRead;
    sim.lastParamReadoutMs = pRead;
  }
  const pZ = Number(params.stereoDepthZ ?? 6.5);
  if (Math.abs(pZ - sim.lastParamDepthZ) > 1e-4) {
    sim.stereoDepthZ = pZ;
    sim.lastParamDepthZ = pZ;
  }
  const pB = Number(params.stereoBaselineB ?? 0.12);
  if (Math.abs(pB - sim.lastParamBaselineB) > 1e-4) {
    sim.stereoBaselineB = pB;
    sim.lastParamBaselineB = pB;
  }
  const pM = Number(params.trueInvMass ?? 0.65);
  if (Math.abs(pM - sim.lastParamInvMass) > 1e-4) {
    sim.trueInvMass = pM;
    sim.lastParamInvMass = pM;
  }
  const pD = Number(params.trueDamping ?? 0.55);
  if (Math.abs(pD - sim.lastParamDamping) > 1e-4) {
    sim.trueDamping = pD;
    sim.lastParamDamping = pD;
  }
  const pL = Number(params.forgettingFactor ?? 0.985);
  if (Math.abs(pL - sim.lastParamLambda) > 1e-4) {
    sim.forgettingFactor = pL;
    sim.lastParamLambda = pL;
  }
}

function computeTwoPanelLayout(safe: SafeRect, showLeft = true, showRight = true) {
  const res = computeResponsiveTwoPanels(safe, showLeft, showRight, {
    leftFrac: 0.52,
    topFrac: 0.52,
    minSideBySideW: 580
  });
  return {
    left: res.left,
    right: res.right,
    showLeft,
    showRight
  };
}

function computePanelInner(panel: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = panel.h < 148;
  const isNarrowW = panel.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const innerX = panel.x + pad;
  const innerY = panel.y + headerH;
  const innerW = Math.max(20, panel.w - pad * 2);
  const innerH = Math.max(20, panel.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: panel.w,
    fullH: panel.h
  };
}

function heatmapBounds(ri: SafeRect) {
  return {
    hx: ri.x + 42,
    hy: ri.y + 16,
    hw: Math.max(52, ri.w - 88),
    hh: Math.max(40, ri.h - 40)
  };
}

function paramPlaneBounds(ri: SafeRect) {
  return {
    px: ri.x + 42,
    py: ri.y + 18,
    pw: Math.max(52, ri.w - 56),
    ph: Math.max(40, ri.h - 46)
  };
}

const Lab48Inspector: React.FC<LabInspectorProps<Lab48Sim>> = ({ sim, params }) => {
  syncFromParams(sim, params);
  const mode = String(params.mode ?? "sensors") as Lab48Mode;

  const w = 280;
  const h = 152;
  const padL = 88;
  const padR = 48;
  const barW = w - padL - padR;

  let header = "";
  let rows: { label: string; val: number; max: number; text: string; color: string }[] = [];
  let footer = "";
  let footerColor: string = PALETTE.sub;

  if (mode === "sensors") {
    const rs = simulateRollingShutterCorridor({
      yawRateRadS: sim.yawRateRadS,
      readoutTimeMs: sim.readoutTimeMs
    });
    const sigmaZ = computeStereoDepthUncertainty(sim.stereoDepthZ, sim.stereoBaselineB);
    const ext = computeExtrinsicGroundOffset({
      pitchErrDeg: Number(params.pitchErrDeg ?? 2.2),
      yawErrDeg: Number(params.yawErrDeg ?? 1.8)
    });
    header = `Sensor Distortion Diagnostics (t_read=${sim.readoutTimeMs.toFixed(0)} ms)`;
    rows = [
      {
        label: "Shutter Shear",
        val: rs.maxShearPx,
        max: 45,
        text: `${rs.maxShearPx.toFixed(1)} px`,
        color: rs.maxShearPx > 12 ? PALETTE.red : PALETTE.green
      },
      {
        label: "Stereo σ_z",
        val: sigmaZ,
        max: 0.6,
        text: `${(sigmaZ * 100).toFixed(1)} cm`,
        color: sigmaZ > 0.12 ? PALETTE.orange : PALETTE.blue
      },
      {
        label: "Extrinsic Err",
        val: ext.phantomErrorM,
        max: 1.5,
        text: `${ext.phantomErrorM.toFixed(2)} m`,
        color: ext.phantomErrorM > 0.35 ? PALETTE.red : PALETTE.purple
      },
      {
        label: "Sweep Angle",
        val: rs.horizonShearDeg,
        max: 8.0,
        text: `${rs.horizonShearDeg.toFixed(2)}°`,
        color: PALETTE.amber
      }
    ];
    footer =
      sim.readoutTimeMs < 0.5 || Math.abs(sim.yawRateRadS) < 0.05
        ? "Global-shutter limit: 0 px row shear!"
        : `T(v) skew: ${rs.maxShearPx.toFixed(1)} px · σ_z scales as z²/(fB)`;
    footerColor = rs.maxShearPx > 15 ? PALETTE.red : PALETTE.blue;
  } else {
    const cl = runSim2RealClosedLoop({
      trueInvMass: sim.trueInvMass,
      trueDamping: sim.trueDamping,
      forgettingFactor: sim.forgettingFactor,
      measNoise: Number(params.measNoise ?? 0.02)
    });
    header = `Sim-to-Real Tracking RMSE (θ*=[${cl.thetaTrue[0].toFixed(2)}, ${cl.thetaTrue[1].toFixed(2)}])`;
    rows = [
      {
        label: "Open Replay",
        val: cl.rmseOpenReplay,
        max: 1.5,
        text: `${cl.rmseOpenReplay.toFixed(3)} m`,
        color: PALETTE.mute
      },
      {
        label: "Narrow DR",
        val: cl.rmseNarrowDr,
        max: 1.5,
        text: `${cl.rmseNarrowDr.toFixed(2)} m`,
        color: PALETTE.red
      },
      {
        label: "Wide DR",
        val: cl.rmseWideDr,
        max: 1.5,
        text: `${cl.rmseWideDr.toFixed(2)} m`,
        color: PALETTE.amber
      },
      {
        label: "RLS SysID",
        val: cl.rmseRlsSysId,
        max: 1.5,
        text: `${cl.rmseRlsSysId.toFixed(3)} m`,
        color: PALETTE.green
      }
    ];
    footer = `RLS θ̂=[${cl.finalThetaHat[0].toFixed(2)}, ${cl.finalThetaHat[1].toFixed(2)}] · |Δθ|=${cl.finalParamError.toFixed(3)}`;
    footerColor = cl.converged ? PALETTE.green : PALETTE.orange;
  }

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
        "text",
        { x: 2, y: 12, fontSize: 8.5, fill: PALETTE.sub, fontWeight: 600 },
        header
      ),
      ...rows.map((r, idx) => {
        const y = 24 + idx * 24;
        const fillW = clamp(r.val / r.max, 0, 1) * barW;
        return React.createElement(
          "g",
          { key: r.label },
          React.createElement(
            "text",
            { x: 2, y: y + 10, fontSize: 9, fill: PALETTE.ink, fontWeight: 600 },
            r.label
          ),
          React.createElement("rect", {
            x: padL,
            y: y + 2,
            width: barW,
            height: 11,
            rx: 4,
            fill: "#f1f5f9",
            stroke: PALETTE.line
          }),
          React.createElement("rect", {
            x: padL,
            y: y + 2,
            width: r.val <= 0 ? 0 : Math.max(3, fillW),
            height: 11,
            rx: 4,
            fill: r.color
          }),
          React.createElement(
            "text",
            {
              x: w - 2,
              y: y + 10,
              fontSize: 8,
              fill: PALETTE.ink,
              textAnchor: "end",
              fontFamily: "ui-monospace, monospace"
            },
            r.text
          )
        );
      }),
      React.createElement(
        "text",
        {
          x: 2,
          y: 136,
          fontSize: 8,
          fill: footerColor,
          fontWeight: 700,
          fontFamily: "ui-monospace, monospace"
        },
        footer
      )
    )
  );
};

export const lab48SensorPhysicsSim2Real: LabDefinition<Lab48Sim> = {
  slug: "sensor-physics-sim-to-real",
  code: "4.8",
  pillarId: "pillar4",
  previewKind: "shutter",
  title: "Sensor Physics & Closed-Loop Sim-to-Real",
  shortTitle: "Sensor Physics & Sim-to-Real",
  subtitle:
    "SE(3) rolling-shutter skew, stereo z²/(fB) depth uncertainty, extrinsic shifts, and live RLS online SysID.",
  tags: ["Robotics", "Physics Theory", "2026 Frontier", "Foundational"],
  controlsSummary:
    "Switch between Sensor Physics (Shutter/Stereo/Extrinsics) and Closed-Loop RLS SysID; drag canvas rails, stereo probe, or true plant θ*.",
  landmarkPapers: ["barfoot2017", "robot3dgs2026", "forster2017imu", "phystwin2025"],
  hasTransport: true,
  defaultParams: {
    mode: "sensors",
    yawRateRadS: 1.8,
    readoutTimeMs: 28,
    stereoDepthZ: 6.5,
    stereoBaselineB: 0.12,
    pitchErrDeg: 2.2,
    yawErrDeg: 1.8,
    trueInvMass: 0.65,
    trueDamping: 0.55,
    forgettingFactor: 0.985,
    measNoise: 0.02,
    focusPolicy: "rls_sysid"
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab Module",
      options: [
        { value: "sensors", label: "Shutter / Stereo / Extrinsics" },
        { value: "sysid", label: "Open-Loop vs DR & RLS SysID" }
      ]
    },
    {
      kind: "slider",
      key: "yawRateRadS",
      label: "Camera Yaw Rate (ω_y)",
      min: -3.0,
      max: 3.0,
      step: 0.1,
      unit: "rad/s",
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sensors"
    },
    {
      kind: "slider",
      key: "readoutTimeMs",
      label: "Rolling Readout (t_read)",
      min: 0,
      max: 40,
      step: 1,
      unit: "ms",
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sensors"
    },
    {
      kind: "slider",
      key: "stereoBaselineB",
      label: "Stereo Baseline (B)",
      min: 0.05,
      max: 0.35,
      step: 0.01,
      unit: "m",
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sensors"
    },
    {
      kind: "slider",
      key: "pitchErrDeg",
      label: "Extrinsic Pitch Error (Δθ)",
      min: -5.0,
      max: 5.0,
      step: 0.2,
      unit: "°",
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sensors"
    },
    {
      kind: "slider",
      key: "yawErrDeg",
      label: "Extrinsic Yaw Error (Δψ)",
      min: -6.0,
      max: 6.0,
      step: 0.2,
      unit: "°",
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sensors"
    },
    {
      kind: "slider",
      key: "forgettingFactor",
      label: "RLS Forgetting Factor (λ)",
      min: 0.9,
      max: 1.0,
      step: 0.005,
      format: (v) => v.toFixed(3),
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sysid"
    },
    {
      kind: "segment",
      key: "focusPolicy",
      label: "Highlighted Policy",
      options: [
        { value: "open_loop_replay", label: "Open Replay" },
        { value: "narrow_dr", label: "Narrow DR" },
        { value: "wide_dr", label: "Wide DR" },
        { value: "rls_sysid", label: "RLS SysID" }
      ],
      visibleWhen: (p) => String(p.mode ?? "sensors") === "sysid"
    }
  ],
  presets: [
    {
      id: "cmos-rolling-skew",
      label: "CMOS Rolling-Shutter Skew",
      description:
        "Fast yaw motion (2.4 rad/s) across a 32 ms CMOS readout shears vertical corridor pillars and adds extrinsic offset.",
      params: {
        mode: "sensors",
        yawRateRadS: 2.4,
        readoutTimeMs: 32,
        stereoDepthZ: 8.0,
        stereoBaselineB: 0.1,
        pitchErrDeg: 3.0,
        yawErrDeg: 2.4
      }
    },
    {
      id: "global-shutter-wide",
      label: "Global Shutter + Wide Stereo",
      description:
        "Setting t_read = 0 ms eliminates row shear, while widening baseline B to 0.28 m slashes stereo depth uncertainty.",
      params: {
        mode: "sensors",
        yawRateRadS: 2.4,
        readoutTimeMs: 0,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.28,
        pitchErrDeg: 0,
        yawErrDeg: 0
      }
    },
    {
      id: "rls-beats-dr",
      label: "Open-Loop Illusion vs RLS SysID",
      description:
        "Narrow DR oscillates under heavy true plant; Wide DR lags; Live RLS identifies θ* online and locks onto target.",
      params: {
        mode: "sysid",
        trueInvMass: 0.6,
        trueDamping: 0.6,
        forgettingFactor: 0.985,
        focusPolicy: "rls_sysid"
      }
    }
  ],
  introPages: [
    {
      id: "intro-1-rolling-shutter",
      kicker: "CMOS Shutter Physics",
      title: "Why Spinning CMOS Cameras Bend Straight Corridor Pillars",
      body: "An ideal **global shutter** camera freezes every pixel at the exact same instant (the straight dashed gray pillars). Real low-cost **CMOS** phone and robot cameras instead use a **rolling shutter**: an electronic sweep scans pixels row by row from top to bottom over **readout time `t_read`** (the green scanline bar). Whenever the camera turns fast at yaw rate `ω_y`, lower rows expose at a rotated `SE(3)` pose (`T(v) = T_0 exp((v/H) t_read ξ^)`), bending vertical walls diagonally orange.",
      callout: "Orange skewed pillars are a real CMOS row-scan phenomenon; setting t_read = 0 ms recovers the global-shutter reference.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 2.2,
        readoutTimeMs: 30,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 0,
        yawErrDeg: 0,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleLayers: ["shutter"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-stereo-triangulation",
      kicker: "Stereo Triangulation",
      title: "Why Stereo Depth Uncertainty Explodes as z² / (fB)",
      body: "Now switch to the **stereo depth heatmap**. A stereo camera pairs two lenses spaced **baseline `B`** apart: closer objects jump farther in pixels (**disparity `d = fB / z`**). Because distance `z = fB / d` divides by disparity, tiny sub-pixel matching jitter `σ_d` inflates depth noise quadratically: **`σ_z = (z² / (fB)) σ_d`**. The **viridis** heatmap colors depth error from dark purple (accurate) to bright yellow (noisy), while the white curve plots `σ_z` (`0..50 cm` on the right axis) across range `z` for your active `B`.",
      callout: "Doubling distance z quadruples depth error σ_z; widening camera baseline B shrinks it linearly.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 7.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 0,
        yawErrDeg: 0,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleLayers: ["stereo"],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-extrinsics",
      kicker: "Camera Calibration",
      title: "Intrinsics vs Extrinsic Mount Tilts on Grazing Rays",
      body: "Even with a perfect lens, engineers separate **intrinsics** (internal focal length `f` and pixel center) from **extrinsics** (how the camera is bolted onto the robot body: pitch tilt `Δθ` and yaw twist `Δψ`). Look at the blue true floor point versus the red arrow inside the dark corridor view: a small `2°` to `3°` pitch tilt swings shallow **grazing rays** across the floor by decimeters, planting systematic bias into obstacle maps.",
      callout: "Tiny extrinsic mount tilts shift shallow ground rays far farther than steep downward rays.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 2.2,
        readoutTimeMs: 30,
        stereoDepthZ: 8.0,
        stereoBaselineB: 0.10,
        pitchErrDeg: 3.0,
        yawErrDeg: 2.4,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleLayers: ["shutter", "stereo"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-open-vs-closed",
      kicker: "Sim-to-Real Gap",
      title: "Why Open-Loop Replay Hides Closed-Loop Crashes",
      body: "Now move from camera geometry to **physical dynamics mismatch**. Our robot **plant** (the physical body driven by motor command `u` and speed `v`) obeys Newton's law with drag: `v̇ = θ₁ u − θ₂ v`, where `θ₁ = 1/m` (inverse mass) and `θ₂ = c/m` (damping). Evaluating a controller on recorded logs (**open-loop replay**, gray dashed) is like judging a driver by watching yesterday's video: errors reset every frame, hiding real crashes when closed-loop feedback acts on a heavier robot (`θ* ≠ θ_prior`).",
      callout: "Open-loop replay reports illusory near-zero RMSE because logged frames reset errors every tick.",
      presetPatch: {
        mode: "sysid",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.2,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "open_loop_replay"
      },
      visibleLayers: ["trajectories"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-domain-rand",
      kicker: "Domain Randomization",
      title: "Why Narrow DR Oscillates and Wide DR Lags Behind",
      body: "**Domain Randomization (`DR`)** hedges against unknown hardware by training one fixed controller across randomized simulated masses and damping around prior `θ_prior`. Look at the red **Narrow DR** curve: tuned tightly to a lighter simulated robot, it over-steers and oscillates wildly on the heavier physical plant. Widening the training range (**Wide DR**, amber) stabilizes motion yet forces one sluggish compromise across all payloads.",
      callout: "Fixed randomization faces a sharp tradeoff: Narrow DR rings violently under mismatch, while Wide DR lags behind.",
      presetPatch: {
        mode: "sysid",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.2,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "narrow_dr"
      },
      visibleLayers: ["trajectories"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-rls-sysid",
      kicker: "Adaptive Control",
      title: "Closing the Gap Online With Recursive Least-Squares SysID",
      body: "Instead of compromising with one fixed gain, **online System Identification (`RLS`)** watches real acceleration residuals tick by tick and updates `θ̂_k = [1/m, c/m]` recursively without storing old logs. A **forgetting factor `λ`** (`0.985` gives an effective memory window of `1 / (1 − λ) ≈ 67` steps) discounts stale data so payload shifts track rapidly. On the right plane (`θ₁ = 1/m` horizontal, `θ₂ = c/m` vertical), the green spiral races from the red `θ_prior` onto purple `θ*`, cutting tracking **RMSE** below wide DR.",
      callout: "RLS adapts parameters online in ~67 ticks, locking the green trajectory cleanly onto the dashed black reference.",
      presetPatch: {
        mode: "sysid",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.2,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleLayers: ["trajectories", "paramPlane"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.48 }
    }
  ],
  steps: [
    {
      id: "step-rolling-shutter",
      title: "SE(3) Rolling-Shutter Pillar Skew",
      body: "We begin inside a CMOS camera viewing straight corridor pillars. Unlike a global shutter freezing the whole frame at once, a rolling shutter scans rows sequentially along the green sweep line, advancing each row's `SE(3)` pose via twist `ξ` (`T(v) = T_0 exp((v/H) t_read ξ^)`, just like Lab `4.4`). Raise **Camera Yaw Rate (ω_y)** past `1.8 rad/s` to skew verticals orange, then test `t_read = 0 ms`.",
      tryPrompt:
        "Raise **Camera Yaw Rate (ω_y)** to `1.8+ rad/s` (or drag the **ω** handle) to bend the pillars, then test `t_read = 0 ms`.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 0.0,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 0.0,
        yawErrDeg: 0.0,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleControls: ["yawRateRadS", "readoutTimeMs"],
      visibleLayers: ["shutter"],
      canvasStage: "shutter-only",
      focusHandles: ["yawRate", "readoutMs"],
      hudIndices: [0, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Raise **Camera Yaw Rate** to `ω_y ≥ 1.8 rad/s` (with `t_read > 0`) to observe strong rolling-shutter skew.",
        check: (sim, params) => {
          syncFromParams(sim, params);
          return (
            sim.yawRateRadS >= 1.8 &&
            sim.readoutTimeMs > 0 &&
            simulateRollingShutterCorridor({
              yawRateRadS: sim.yawRateRadS,
              readoutTimeMs: sim.readoutTimeMs
            }).maxShearPx > 12
          );
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const rs = simulateRollingShutterCorridor({
            yawRateRadS: sim.yawRateRadS,
            readoutTimeMs: sim.readoutTimeMs
          });
          return `ω_y=${sim.yawRateRadS.toFixed(1)}/1.8 rad/s · Shear=${rs.maxShearPx.toFixed(1)} px`;
        }
      },
      takeaway: "Rolling-shutter scanlines expose at sequential SE(3) poses, bending straight verticals during fast camera yaw.",
      whyExplanation:
        "Spinning the camera while rows scanned sequentially bent vertical corridor pillars into skewed curves because bottom lines were exposed at a later pose than top lines. Modeling continuous-time motion or switching to global shutter keeps visual odometry from mistaking motion skew for curved walls.",
      formalization: {
        label: "Formalize: Continuous-Time SE(3) Rolling Shutter",
        formula: "T(v) = T_0 \\exp\\!\\left(\\frac{v}{H}\\, t_{\\text{read}}\\, \\xi^\\wedge\\right), \\qquad u(v) = f_x \\frac{X_{\\text{cam}}(v)}{Z_{\\text{cam}}(v)} + c_x",
        note: "Each scanline $v \\in [0, H]$ advances along body twist $\\xi \\in \\mathfrak{se}(3)$ during CMOS readout [@barfoot2017; @forster2017imu; @robot3dgs2026].",
        citations: ["barfoot2017", "forster2017imu", "robot3dgs2026"]
      }
    },
    {
      id: "step-stereo-extrinsics",
      title: "Stereo z²/(fB) Uncertainty & Extrinsic Offset",
      bridgePages: [
        {
          id: "bridge-shutter-to-stereo",
          kicker: "Concept Bridge",
          title: "From Temporal Readout Skew to Geometric Depth & Mount Error",
          body: "Step 1 isolated time-dependent bending inside a single moving camera. Next, two geometric errors affect even frozen rigs: stereo triangulation maps disparity d = fB / z to range z, so matching noise σ_d gives depth error σ_z = (z² / (fB)) σ_d (the white 0..50 cm curve overlaid on the right viridis heatmap). Meanwhile, extrinsic mount tilts (pitch Δθ and yaw Δψ) swing shallow grazing floor rays by decimeters along the red arrow.",
          callout: "Wider baseline B reduces far-range depth noise linearly; zeroing Δθ and Δψ removes systematic ground bias.",
          presetPatch: {
            mode: "sensors",
            yawRateRadS: 1.8,
            readoutTimeMs: 28,
            stereoDepthZ: 6.5,
            stereoBaselineB: 0.12,
            pitchErrDeg: 2.2,
            yawErrDeg: 1.8,
            trueInvMass: 0.65,
            trueDamping: 0.55,
            forgettingFactor: 0.985,
            measNoise: 0.02,
            focusPolicy: "rls_sysid"
          },
          visibleLayers: ["shutter", "stereo"],
          canvasStage: "stereo-extrinsics",
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Even frozen rigs face two geometric errors. Stereo depth uncertainty **`σ_z = (z² / (fB)) σ_d`** grows with range squared and shrinks with camera **baseline `B`** (lens spacing; `f` focal length, `σ_d` disparity noise). On the right viridis heatmap, horizontal axis is depth **`z` (`1..12 m`)**, vertical is **`B` (`0.05..0.35 m`)**, purple (low) to yellow (high), with the white `σ_z` curve read on the right `0..50 cm` axis. On the left, extrinsic pitch/yaw errors **`Δθ`/`Δψ`** push ground hits along the red arrow. Widen **B >= 0.24 m** and zero **Δθ**.",
      tryPrompt:
        "Drag **Stereo Probe** across the `(z, B)` heatmap, then widen **Stereo Baseline (B)** to `0.24+ m` and zero **Extrinsic Pitch Error**.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.2,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleControls: ["stereoBaselineB", "pitchErrDeg", "yawErrDeg"],
      visibleLayers: ["shutter", "stereo"],
      canvasStage: "stereo-extrinsics",
      focusHandles: ["stereoProbe"],
      hudIndices: [1, 2, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Widen **Stereo Baseline** to `B ≥ 0.24 m` and calibrate **Extrinsic Pitch Error** within `±0.6°`.",
        check: (sim, params) => {
          syncFromParams(sim, params);
          return sim.stereoBaselineB >= 0.24 && Math.abs(Number(params.pitchErrDeg ?? 2.2)) <= 0.6;
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const sz = computeStereoDepthUncertainty(sim.stereoDepthZ, sim.stereoBaselineB);
          return `B=${sim.stereoBaselineB.toFixed(2)}/0.24 m · |Δθ|=${Math.abs(Number(params.pitchErrDeg ?? 2.2)).toFixed(1)}° · σ_z=${(sz * 100).toFixed(1)} cm`;
        }
      },
      microCheck: {
        question:
          "If a stereo camera's range to an object doubles from z = 3 m to z = 6 m (at fixed focal length f, baseline B, and disparity noise σ_d), how does depth uncertainty σ_z change?",
        options: [
          "It stays constant",
          "It doubles (2×)",
          "It quadruples (4×) due to the z² scaling",
          "It decreases by half"
        ],
        correctIndex: 2,
        hint: "Because disparity is d = fB / z, differentiating gives |dz/dd| = z² / (fB). Try moving Stereo Probe from z = 3 m to z = 6 m!",
        explanation:
          "Because disparity $d = f B / z$, differentiating gives $|dz/dd| = z^2 / (f B)$, so doubling distance $z$ quadruples depth error $\\sigma_z$ [@barfoot2017]."
      },
      takeaway: "Stereo depth uncertainty scales quadratically as z²/(fB), while degree-scale pitch bias yields large ground projection errors.",
      whyExplanation:
        "Widening the stereo baseline and zeroing the extrinsic pitch tilt slashed both long-range depth uncertainty and phantom ground-projection offsets. Because stereo error grows with the square of distance and grazing rays magnify tiny mounting angles, careful hardware calibration is foundational for real-world navigation.",
      formalization: {
        label: "Formalize: Stereo Triangulation & Extrinsic Sensitivity",
        formula: "\\sigma_z = \\frac{z^2}{f B}\\,\\sigma_d, \\qquad z_{\\text{proj}} = \\frac{h_{\\text{cam}}}{\\tan(\\theta_0 - \\Delta\\theta)}",
        note: "Grazing ground rays amplify small mounting pitch offsets $\\Delta\\theta$, while disparity noise scales quadratically with range $z$ [@barfoot2017; @robot3dgs2026].",
        citations: ["barfoot2017", "robot3dgs2026"]
      }
    },
    {
      id: "step-open-loop-illusion",
      title: "Open-Loop Replay Illusion vs Closed-Loop DR",
      bridgePages: [
        {
          id: "bridge-sensors-to-sysid",
          kicker: "Concept Bridge",
          title: "From Static Sensor Errors to Closed-Loop Dynamics Mismatch",
          body: "Steps 1 and 2 examined camera errors before control begins. Now step into the feedback loop for a physical plant v̇ = θ₁ u − θ₂ v (motor input u, velocity v, inverse mass θ₁ = 1/m, damping θ₂ = c/m). Under open-loop replay against logged frames, tracking errors never feed back into future ticks, creating an illusory near-zero RMSE. On a heavier real robot (θ* ≠ θ_prior), Narrow DR oscillates while Wide DR lags behind.",
          callout: "Switch away from Open Replay to see closed-loop feedback errors compound across Narrow DR and Wide DR.",
          presetPatch: {
            mode: "sysid",
            yawRateRadS: 1.8,
            readoutTimeMs: 28,
            stereoDepthZ: 6.5,
            stereoBaselineB: 0.12,
            pitchErrDeg: 2.2,
            yawErrDeg: 1.8,
            trueInvMass: 0.65,
            trueDamping: 0.55,
            forgettingFactor: 0.985,
            measNoise: 0.02,
            focusPolicy: "open_loop_replay"
          },
          visibleLayers: ["trajectories"],
          canvasStage: "sysid-replay",
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Leaving camera geometry behind, we test **dynamics mismatch** on a robot plant obeying `v̇ = θ₁ u − θ₂ v` (motor push `u`, velocity `v`, inverse mass `θ₁ = 1/m`, damping `θ₂ = c/m`). **Open-loop replay** (gray dashed) hides crashes because errors reset to logged ground truth every tick. On a heavier real plant (`θ* = [0.65, 0.55]`), red **Narrow DR** (domain randomization) oscillates and amber **Wide DR** lags in tracking **RMSE** (root-mean-square error). Switch **Highlighted Policy** to Narrow or Wide DR to expose the closed-loop gap.",
      tryPrompt:
        "Switch **Highlighted Policy** from **Open Replay** to **Narrow DR** or **Wide DR** to inspect true closed-loop tracking.",
      presetPatch: {
        mode: "sysid",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.2,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "open_loop_replay"
      },
      visibleControls: ["focusPolicy"],
      visibleLayers: ["trajectories"],
      canvasStage: "sysid-replay",
      focusHandles: [],
      hudIndices: [0, 1, 2],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Switch **Highlighted Policy** to **Narrow DR** or **Wide DR** to expose the closed-loop sim-to-real gap.",
        check: (_sim, params) => {
          const f = String(params.focusPolicy ?? "open_loop_replay");
          return f === "narrow_dr" || f === "wide_dr";
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const cl = runSim2RealClosedLoop({
            trueInvMass: sim.trueInvMass,
            trueDamping: sim.trueDamping,
            forgettingFactor: sim.forgettingFactor,
            measNoise: Number(params.measNoise ?? 0.02)
          });
          return `Focus=${String(params.focusPolicy)} · Narrow=${cl.rmseNarrowDr.toFixed(2)} m · Wide=${cl.rmseWideDr.toFixed(2)} m`;
        }
      },
      takeaway: "Open-loop dataset replay hides compounding dynamics errors that destabilize Narrow DR and slow down Wide DR.",
      whyExplanation:
        "Switching away from offline dataset replay revealed how small plant mismatches compound over closed-loop feedback steps, making narrow randomization oscillate and wide randomization lag sluggishly. Offline validation hides sim-to-real instabilities that only emerge when a policy's own errors alter its next observation.",
      formalization: {
        label: "Formalize: Closed-Loop Plant Mismatch",
        formula: "\\dot{v} = \\theta_1 u - \\theta_2 v, \\qquad \\theta_{\\text{prior}} = [1.75, 0.12] \\ne \\theta^* = [0.65, 0.55]",
        note: "Aggressive feedforward gains calibrated on a lighter prior over-excite the heavier physical plant under feedback [@phystwin2025].",
        citations: ["phystwin2025"]
      }
    },
    {
      id: "step-rls-online-sysid",
      title: "Live Recursive Least-Squares Online SysID",
      bridgePages: [
        {
          id: "bridge-dr-to-rls",
          kicker: "Concept Bridge",
          title: "From Fixed Randomization to Live One-Tick Parameter Updates",
          body: "Rather than settling for sluggish Wide DR, Recursive Least-Squares (RLS) learns the true plant parameters θ* on the fly. At each tick k, it packs the known command and speed into regressor vector φ_k = [u_k, −v_k]ᵀ, reads measured acceleration y_k, computes gain K_k from parameter uncertainty matrix P_{k-1} and forgetting factor λ, and nudges θ̂_k toward θ* along the green spiral on the right (1/m, c/m) plane.",
          callout: "Watch the green spiral race from the wrong red prior θ₀ straight onto your draggable θ* target.",
          presetPatch: {
            mode: "sysid",
            yawRateRadS: 1.8,
            readoutTimeMs: 28,
            stereoDepthZ: 6.5,
            stereoBaselineB: 0.12,
            pitchErrDeg: 2.2,
            yawErrDeg: 1.8,
            trueInvMass: 0.65,
            trueDamping: 0.55,
            forgettingFactor: 0.985,
            measNoise: 0.02,
            focusPolicy: "wide_dr"
          },
          visibleLayers: ["trajectories", "paramPlane"],
          canvasStage: "sysid-rls",
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Conservative **domain randomization (`DR`)** locks one compromise policy across all masses, forcing Narrow DR to ring or Wide DR to lag sluggishly. Online **Recursive Least-Squares (`RLS`)** instead updates inverse mass **`θ₁ = 1/m`** and damping ratio **`θ₂ = c/m`** every tick from live acceleration tracking residuals, weighted by forgetting factor `λ` (memory window `1 / (1 − λ)`). Watch the green spiral converge from red prior `θ₀` onto purple true plant `θ*` on the right `(1/m, c/m)` plane. Enable **RLS SysID** and drag **θ* (True)** to track live.",
      tryPrompt:
        "Switch **Highlighted Policy** to **RLS SysID**, tune **RLS Forgetting Factor (λ)**, and drag **θ* (True)** to watch `θ̂_k` track it.",
      presetPatch: {
        mode: "sysid",
        yawRateRadS: 1.8,
        readoutTimeMs: 28,
        stereoDepthZ: 6.5,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.2,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "wide_dr"
      },
      visibleControls: ["focusPolicy", "forgettingFactor"],
      visibleLayers: ["trajectories", "paramPlane"],
      canvasStage: "sysid-rls",
      focusHandles: ["truePlant", "forgetting"],
      hudIndices: [2, 3, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Enable **RLS SysID** (`rls_sysid`) and keep converged (`|θ̂ - θ*| < 0.15`) even as you shift **θ***.",
        check: (sim, params) => {
          syncFromParams(sim, params);
          const cl = runSim2RealClosedLoop({
            trueInvMass: sim.trueInvMass,
            trueDamping: sim.trueDamping,
            forgettingFactor: sim.forgettingFactor,
            measNoise: Number(params.measNoise ?? 0.02)
          });
          return String(params.focusPolicy ?? "") === "rls_sysid" && cl.converged && cl.finalParamError < 0.15;
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const cl = runSim2RealClosedLoop({
            trueInvMass: sim.trueInvMass,
            trueDamping: sim.trueDamping,
            forgettingFactor: sim.forgettingFactor,
            measNoise: Number(params.measNoise ?? 0.02)
          });
          return `Policy=${String(params.focusPolicy)} · |Δθ|=${cl.finalParamError.toFixed(3)} · RLS=${cl.rmseRlsSysId.toFixed(3)} m`;
        }
      },
      takeaway: "Online Recursive Least-Squares identifies real plant parameters in milliseconds, outperforming both Narrow and Wide DR.",
      whyExplanation:
        "Enabling online Recursive Least-Squares allowed the controller to infer the robot's true mass and damping directly from live acceleration residuals and lock onto the reference trajectory. Online system identification closes the dynamics sim-to-real gap rapidly without sacrificing responsiveness to overly conservative randomization.",
      formalization: {
        label: "Formalize: Recursive Least-Squares (RLS) Update",
        formula: "K_k = \\frac{P_{k-1}\\phi_k}{\\lambda + \\phi_k^\\top P_{k-1}\\phi_k}, \\qquad \\hat{\\theta}_k = \\hat{\\theta}_{k-1} + K_k(y_k - \\phi_k^\\top \\hat{\\theta}_{k-1})",
        note: "Exponential forgetting $\\lambda \\in (0, 1]$ gives effective window $1/(1-\\lambda) \\approx 67$ ticks at $\\lambda=0.985$, adapting $\\hat{\\theta}_k$ rapidly to physical shifts [@phystwin2025; @barfoot2017].",
        citations: ["phystwin2025", "barfoot2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab48-q1",
      kicker: "Concept Check",
      title: "Cause of Rolling-Shutter Pillar Skew",
      question:
        "Why do straight vertical corridor pillars curve diagonally inside a fast-yawing CMOS rolling-shutter camera?",
      options: [
        "Focal length shrinks automatically on lower pixel rows.",
        "Each horizontal scanline exposes sequentially at a slightly later SE(3) camera pose along the yaw motion.",
        "Stereo baseline B drops to zero during horizontal rotation.",
        "Global shutter cameras always curve straight lines into parabolas."
      ],
      correctIndex: 1,
      hint: "Look at the moving green scanline sweep and the pose function T(v) = T_0 exp((v/H) t_read ξ^).",
      explanation:
        "Because rows top to bottom expose at different timestamps while the camera spins, bottom rows project from a rotated SE(3) pose relative to top rows.",
      presetPatch: { mode: "sensors", yawRateRadS: 2.2, readoutTimeMs: 30, stereoDepthZ: 6.5, stereoBaselineB: 0.12, pitchErrDeg: 0, yawErrDeg: 0, trueInvMass: 0.65, trueDamping: 0.55, forgettingFactor: 0.985, measNoise: 0.02, focusPolicy: "rls_sysid" },
      visibleLayers: ["shutter"],
      canvasStage: "shutter-only",
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab48-q2",
      kicker: "Concept Check",
      title: "Reducing Far-Range Stereo Depth Uncertainty",
      question:
        "From σ_z = (z² / (fB)) * σ_d, which hardware change cuts depth error σ_z in half at a fixed range z = 6 m?",
      options: [
        "Halving the stereo baseline B between the two lenses.",
        "Increasing sensor readout time t_read from 0 ms to 30 ms.",
        "Doubling the stereo baseline B (or focal length f) between the two cameras.",
        "Adding a 2-degree mounting pitch error Δθ."
      ],
      correctIndex: 2,
      hint: "Look at which hardware parameters sit in the denominator of σ_z = (z² / (fB)) * σ_d.",
      explanation:
        "Baseline B and focal length f sit in the denominator; doubling B widens triangulation parallax and cuts range uncertainty σ_z by 2x.",
      presetPatch: { mode: "sensors", yawRateRadS: 1.8, readoutTimeMs: 28, stereoDepthZ: 6.5, stereoBaselineB: 0.24, pitchErrDeg: 0.5, yawErrDeg: 0.5, trueInvMass: 0.65, trueDamping: 0.55, forgettingFactor: 0.985, measNoise: 0.02, focusPolicy: "rls_sysid" },
      visibleLayers: ["shutter", "stereo"],
      canvasStage: "stereo-extrinsics",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab48-q3",
      kicker: "Concept Check",
      title: "The Open-Loop Replay Illusion",
      question:
        "Why can a policy look nearly error-free during offline open-loop dataset replay yet oscillate or crash on the real robot?",
      options: [
        "Real robots always double camera focal length during replay.",
        "Offline datasets have zero sensor noise or rolling-shutter bias.",
        "Open-loop replay disables gravity on the physical hardware.",
        "In open-loop replay, state resets to the logged ground truth every step, hiding how tiny dynamics mismatches compound under closed-loop feedback."
      ],
      correctIndex: 3,
      hint: "Contrast predicting one step from a clean logged state against feeding your own drifted output back as the next input.",
      explanation:
        "Under closed-loop control, action and plant mismatches feed into future states step after step, destabilizing Narrow DR policies that looked crisp offline.",
      presetPatch: { mode: "sysid", yawRateRadS: 1.8, readoutTimeMs: 28, stereoDepthZ: 6.5, stereoBaselineB: 0.12, pitchErrDeg: 2.2, yawErrDeg: 1.8, trueInvMass: 0.65, trueDamping: 0.55, forgettingFactor: 0.985, measNoise: 0.02, focusPolicy: "narrow_dr" },
      visibleLayers: ["trajectories"],
      canvasStage: "sysid-replay",
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab48-q4",
      kicker: "Concept Check",
      title: "Tradeoff of Wide Domain Randomization",
      question:
        "If an engineer cranks Domain Randomization very wide to stay safe across unknown heavy and light payloads, what performance penalty appears?",
      options: [
        "The single fixed policy becomes overly conservative and sluggish, lagging behind fast reference trajectories.",
        "Exact plant parameters θ* are identified instantaneously on step 1.",
        "Rolling-shutter skew disappears from CMOS sensors.",
        "Closed-loop feedback automatically shuts off."
      ],
      correctIndex: 0,
      hint: "Compare the sluggish Wide DR curve against the crisp green RLS SysID curve on the left plot.",
      explanation:
        "Without online adaptation, Wide DR must optimize one compromise controller for all possible masses, sacrificing agility and tracking sharpness.",
      presetPatch: { mode: "sysid", yawRateRadS: 1.8, readoutTimeMs: 28, stereoDepthZ: 6.5, stereoBaselineB: 0.12, pitchErrDeg: 2.2, yawErrDeg: 1.8, trueInvMass: 0.65, trueDamping: 0.55, forgettingFactor: 0.985, measNoise: 0.02, focusPolicy: "wide_dr" },
      visibleLayers: ["trajectories", "paramPlane"],
      canvasStage: "sysid-rls",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab48-q5",
      kicker: "Concept Check",
      title: "Role of Forgetting Factor λ in RLS SysID",
      question:
        "In Recursive Least-Squares online SysID with forgetting factor λ in (0, 1], what happens if λ is set slightly below 1 (e.g., 0.985) instead of 1.0?",
      options: [
        "The estimator freezes at its wrong initial red prior forever.",
        "Older residuals decay exponentially so θ̂_k tracks sudden real-world payload or damping shifts rapidly.",
        "The Kalman gain K_k becomes identically zero.",
        "Measurement noise variance σ_d grows quadratically with time."
      ],
      correctIndex: 1,
      hint: "Notice λ sits in the denominator of K_k = P_{k-1} φ_k / (λ + φ_kᵀ P_{k-1} φ_k), weighting recent data over old data.",
      explanation:
        "Exponential forgetting discounts stale observations, allowing online RLS to stay nimble whenever true mass or damping changes mid-mission.",
      presetPatch: { mode: "sysid", yawRateRadS: 1.8, readoutTimeMs: 28, stereoDepthZ: 6.5, stereoBaselineB: 0.12, pitchErrDeg: 2.2, yawErrDeg: 1.8, trueInvMass: 0.65, trueDamping: 0.55, forgettingFactor: 0.985, measNoise: 0.02, focusPolicy: "rls_sysid" },
      visibleLayers: ["trajectories", "paramPlane"],
      canvasStage: "sysid-rls",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-rolling-se3",
      title: "Continuous-Time SE(3) Rolling-Shutter Projection",
      category: "theory",
      markdown:
        "Modeling scanline $v \\in [0, H]$ along a constant body twist $\\xi \\in \\mathfrak{se}(3)$ via $T(v) = T_0 \\exp\\!\\left(\\frac{v}{H} t_{\\text{read}} \\xi^\\wedge\\right)$ connects Lie-group state estimation [@barfoot2017] [@forster2017imu] directly to CMOS image distortion and 3DGS sim-to-real rendering [@robot3dgs2026].",
      formula: "u(v) = f_x \\frac{X_{\\text{cam}}(v)}{Z_{\\text{cam}}(v)} + c_x, \\qquad T(v) = T_0 \\exp\\!\\left(\\frac{v}{H} t_{\\text{read}}\\, \\xi^\\wedge\\right)",
      citations: ["barfoot2017", "forster2017imu", "robot3dgs2026"]
    },
    {
      id: "dd-stereo-sigma",
      title: "Stereo Triangulation Uncertainty & Extrinsic Sensitivity",
      category: "systems",
      markdown:
        "Sub-pixel stereo matching error $\\sigma_d$ maps nonlinearly into metric depth uncertainty $\\sigma_z = \\frac{z^2}{f B}\\sigma_d$, while small uncalibrated mounting errors $(\\Delta\\theta, \\Delta\\psi)$ amplify range errors on shallow grazing ground rays.",
      formula: "\\sigma_z = \\frac{z^2}{f B}\\,\\sigma_d, \\qquad z_{\\text{proj}} = \\frac{h_{\\text{cam}}}{\\tan(\\theta_0 - \\Delta\\theta)}",
      citations: ["barfoot2017", "robot3dgs2026"]
    },
    {
      id: "dd-rls-sysid",
      title: "Recursive Least-Squares (RLS) Online SysID",
      category: "architecture",
      markdown:
        "For linear-in-parameters dynamics $y_{\\text{meas}} = \\phi_k^\\top \\theta_{\\text{true}} + \\nu_k$, RLS with forgetting factor $\\lambda \\in (0, 1]$ recursively minimizes exponentially weighted prediction error, bridging the closed-loop sim-to-real gap faster than wide Domain Randomization [@phystwin2025].",
      formula: "K_k = \\frac{P_{k-1}\\phi_k}{\\lambda + \\phi_k^\\top P_{k-1}\\phi_k}, \\qquad \\hat{\\theta}_k = \\hat{\\theta}_{k-1} + K_k(y_k - \\phi_k^\\top \\hat{\\theta}_{k-1})",
      citations: ["phystwin2025", "barfoot2017"]
    }
  ],
  initSim: (params): Lab48Sim => ({
    yawRateRadS: Number(params.yawRateRadS ?? 1.8),
    lastParamYawRate: Number(params.yawRateRadS ?? 1.8),
    readoutTimeMs: Number(params.readoutTimeMs ?? 28),
    lastParamReadoutMs: Number(params.readoutTimeMs ?? 28),
    stereoDepthZ: Number(params.stereoDepthZ ?? 6.5),
    lastParamDepthZ: Number(params.stereoDepthZ ?? 6.5),
    stereoBaselineB: Number(params.stereoBaselineB ?? 0.12),
    lastParamBaselineB: Number(params.stereoBaselineB ?? 0.12),
    trueInvMass: Number(params.trueInvMass ?? 0.65),
    lastParamInvMass: Number(params.trueInvMass ?? 0.65),
    trueDamping: Number(params.trueDamping ?? 0.55),
    lastParamDamping: Number(params.trueDamping ?? 0.55),
    forgettingFactor: Number(params.forgettingFactor ?? 0.985),
    lastParamLambda: Number(params.forgettingFactor ?? 0.985)
  }),
  resetSim: (sim, params) => {
    Object.assign(sim, lab48SensorPhysicsSim2Real.initSim(params));
  },
  stepSim: (_sim, _dt, params) => {
    syncFromParams(_sim, params);
  },
  getHud: (sim, params): HudMetric[] => {
    syncFromParams(sim, params);
    const mode = String(params.mode ?? "sensors") as Lab48Mode;

    if (mode === "sensors") {
      const rs = simulateRollingShutterCorridor({
        yawRateRadS: sim.yawRateRadS,
        readoutTimeMs: sim.readoutTimeMs
      });
      const sigmaZ = computeStereoDepthUncertainty(sim.stereoDepthZ, sim.stereoBaselineB);
      const ext = computeExtrinsicGroundOffset({
        pitchErrDeg: Number(params.pitchErrDeg ?? 2.2),
        yawErrDeg: Number(params.yawErrDeg ?? 1.8)
      });

      return [
        {
          label: "Row Shear",
          value: `${rs.maxShearPx.toFixed(1)}`,
          unit: "px",
          tone: rs.maxShearPx > 12 ? "red" : "green"
        },
        {
          label: "Stereo σ_z",
          value: `${(sigmaZ * 100).toFixed(1)}`,
          unit: "cm",
          tone: sigmaZ > 0.12 ? "orange" : "blue"
        },
        {
          label: "Extrinsic Err",
          value: `${ext.phantomErrorM.toFixed(2)}`,
          unit: "m",
          tone: ext.phantomErrorM > 0.35 ? "red" : "purple"
        },
        {
          label: "ω·t_read",
          value: `${rs.horizonShearDeg.toFixed(2)}°`,
          tone: "amber"
        }
      ];
    }

    const cl = runSim2RealClosedLoop({
      trueInvMass: sim.trueInvMass,
      trueDamping: sim.trueDamping,
      forgettingFactor: sim.forgettingFactor,
      measNoise: Number(params.measNoise ?? 0.02)
    });

    return [
      {
        label: "Open Replay",
        value: `${cl.rmseOpenReplay.toFixed(3)}`,
        unit: "m (illusory)",
        tone: "ink"
      },
      {
        label: "Narrow DR",
        value: `${cl.rmseNarrowDr.toFixed(2)}`,
        unit: "m",
        tone: "red"
      },
      {
        label: "Wide DR",
        value: `${cl.rmseWideDr.toFixed(2)}`,
        unit: "m",
        tone: "amber"
      },
      {
        label: "RLS SysID",
        value: `${cl.rmseRlsSysId.toFixed(3)}`,
        unit: "m",
        tone: "green"
      },
      {
        label: "|θ̂ - θ*|",
        value: `${cl.finalParamError.toFixed(3)}`,
        tone: cl.converged ? "green" : "orange"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    syncFromParams(state.sim, state.params);
    const mode = String(state.params.mode ?? "sensors") as Lab48Mode;

    const showLeft = mode === "sensors" ? hasLayer(state, "shutter") : hasLayer(state, "trajectories");
    const showRight = mode === "sensors" ? hasLayer(state, "stereo") : hasLayer(state, "paramPlane");
    const layout = computeTwoPanelLayout(safe, showLeft, showRight);
    const prev = state.sim.lastLayout;
    const li =
      prev?.li &&
      Math.abs(prev.li.fullW - layout.left.w) < 2 &&
      Math.abs(prev.li.fullH - layout.left.h) < 2
        ? prev.li
        : computePanelInner(layout.left);
    const ri =
      prev?.ri &&
      Math.abs(prev.ri.fullW - layout.right.w) < 2 &&
      Math.abs(prev.ri.fullH - layout.right.h) < 2
        ? prev.ri
        : computePanelInner(layout.right);
    state.sim.lastLayout = { ...layout, li, ri };

    if (mode === "sensors") {
      const out: DragHandle[] = [];
      if (showLeft) {
        const yRailX0 = li.x + 20;
        const yRailX1 = li.x + li.w - 20;
        const yRailY = li.y + li.h - 32;
        const yawFrac = clamp((state.sim.yawRateRadS + 3.0) / 6.0, 0, 1);

        const rRailY = li.y + li.h - 10;
        const readFrac = clamp(state.sim.readoutTimeMs / 40, 0, 1);

        if (isHandleFocused(state, "yawRate")) {
          out.push({
            id: "yawRate",
            x: yRailX0 + yawFrac * (yRailX1 - yRailX0),
            y: yRailY,
            radius: 7,
            label: `ω=${state.sim.yawRateRadS.toFixed(1)}`
          });
        }
        if (isHandleFocused(state, "readoutMs")) {
          out.push({
            id: "readoutMs",
            x: yRailX0 + readFrac * (yRailX1 - yRailX0),
            y: rRailY,
            radius: 7,
            label: `t=${Math.round(state.sim.readoutTimeMs)}ms`
          });
        }
      }

      if (showRight && isHandleFocused(state, "stereoProbe")) {
        const hb = heatmapBounds(ri);
        const zFrac = clamp((state.sim.stereoDepthZ - 1.0) / 11.0, 0, 1);
        const bFrac = clamp((state.sim.stereoBaselineB - 0.05) / 0.3, 0, 1);
        out.push({
          id: "stereoProbe",
          x: hb.hx + zFrac * hb.hw,
          y: hb.hy + (1 - bFrac) * hb.hh,
          radius: 8,
          label: `z=${state.sim.stereoDepthZ.toFixed(1)}m`
        });
      }

      return out;
    }

    const out: DragHandle[] = [];
    if (showLeft && isHandleFocused(state, "forgetting")) {
      const lRailX0 = li.x + 24;
      const lRailX1 = li.x + li.w - 20;
      const lRailY = li.y + li.h - 12;
      const lamFrac = clamp((state.sim.forgettingFactor - 0.9) / 0.1, 0, 1);
      out.push({
        id: "forgetting",
        x: lRailX0 + lamFrac * (lRailX1 - lRailX0),
        y: lRailY,
        radius: 8,
        label: `λ=${state.sim.forgettingFactor.toFixed(3)}`
      });
    }

    if (showRight && isHandleFocused(state, "truePlant")) {
      const pb = paramPlaneBounds(ri);
      const mFrac = clamp((state.sim.trueInvMass - 0.35) / 1.65, 0, 1);
      const dFrac = clamp((state.sim.trueDamping - 0.1) / 1.2, 0, 1);
      out.push({
        id: "truePlant",
        x: pb.px + mFrac * pb.pw,
        y: pb.py + (1 - dFrac) * pb.ph,
        radius: 9,
        label: "θ* (True)"
      });
    }

    return out;
  },
  onDrag: (handleId, ctx, sim) => {
    const layout = sim.lastLayout ?? computeTwoPanelLayout(ctx.safe, true, true);
    const li = sim.lastLayout?.li ?? computePanelInner(layout.left);
    const ri = sim.lastLayout?.ri ?? computePanelInner(layout.right);

    if (handleId === "yawRate") {
      const yRailX0 = li.x + 20;
      const yRailX1 = li.x + li.w - 20;
      const frac = clamp((ctx.x - yRailX0) / Math.max(20, yRailX1 - yRailX0), 0, 1);
      sim.yawRateRadS = -3.0 + Math.round(frac * 60) * 0.1;
    } else if (handleId === "readoutMs") {
      const yRailX0 = li.x + 20;
      const yRailX1 = li.x + li.w - 20;
      const frac = clamp((ctx.x - yRailX0) / Math.max(20, yRailX1 - yRailX0), 0, 1);
      sim.readoutTimeMs = Math.round(frac * 40);
    } else if (handleId === "stereoProbe") {
      const hb = heatmapBounds(ri);
      const zFrac = clamp((ctx.x - hb.hx) / hb.hw, 0, 1);
      const bFrac = clamp(1 - (ctx.y - hb.hy) / hb.hh, 0, 1);
      sim.stereoDepthZ = 1.0 + Math.round(zFrac * 22) * 0.5;
      sim.stereoBaselineB = 0.05 + Math.round(bFrac * 30) * 0.01;
    } else if (handleId === "forgetting") {
      const lRailX0 = li.x + 24;
      const lRailX1 = li.x + li.w - 20;
      const frac = clamp((ctx.x - lRailX0) / Math.max(20, lRailX1 - lRailX0), 0, 1);
      sim.forgettingFactor = 0.9 + Math.round(frac * 20) * 0.005;
    } else if (handleId === "truePlant") {
      const pb = paramPlaneBounds(ri);
      const mFrac = clamp((ctx.x - pb.px) / pb.pw, 0, 1);
      const dFrac = clamp(1 - (ctx.y - pb.py) / pb.ph, 0, 1);
      sim.trueInvMass = 0.35 + Math.round(mFrac * 33) * 0.05;
      sim.trueDamping = 0.1 + Math.round(dFrac * 24) * 0.05;
    }
  },
  draw: (ctx, safe, state) => {
    syncFromParams(state.sim, state.params);
    const mode = String(state.params.mode ?? "sensors") as Lab48Mode;
    const showLeft = mode === "sensors" ? hasLayer(state, "shutter") : hasLayer(state, "trajectories");
    const showRight = mode === "sensors" ? hasLayer(state, "stereo") : hasLayer(state, "paramPlane");
    const layout = computeTwoPanelLayout(safe, showLeft, showRight);
    const { left, right } = layout;
    let liBox: SafeRect | undefined;
    let riBox: SafeRect | undefined;

    if (mode === "sensors") {
      const rs = simulateRollingShutterCorridor({
        yawRateRadS: state.sim.yawRateRadS,
        readoutTimeMs: state.sim.readoutTimeMs
      });
      const ext = computeExtrinsicGroundOffset({
        pitchErrDeg: Number(state.params.pitchErrDeg ?? 2.2),
        yawErrDeg: Number(state.params.yawErrDeg ?? 1.8)
      });

      if (showLeft) {
        const showSensorRails = isHandleFocused(state, "yawRate") || isHandleFocused(state, "readoutMs");
        const li = drawPanelFrame(
          ctx,
          left.x,
          left.y,
          left.w,
          left.h,
          showRight ? "Rolling Shutter T(v)=T₀exp((v/H)ξ^) & Extrinsics" : "SE(3) CMOS Rolling-Shutter Camera Projection",
          `Shear ${rs.maxShearPx.toFixed(1)} px`,
          PALETTE.green
        );
        liBox = li;

        ctx.save();
        ctx.beginPath();
        ctx.rect(li.x, li.y, li.w, li.h);
        ctx.clip();

        const camW = Math.max(40, li.w - 12);
        const camH = Math.max(44, li.h - (showSensorRails ? 56 : 8));
        const camX = li.x + 6;
        const camY = li.y + 4;

        drawRoundedBox(ctx, camX, camY, camW, camH, 8, {
          fill: "#0f172a",
          stroke: PALETTE.slate,
          lineWidth: 1.4
        });

        const scanFrac = state.playing ? (state.time * 0.7) % 1 : 0.48;
        const scanY = camY + scanFrac * camH;
        ctx.save();
        ctx.strokeStyle = "rgba(27, 175, 122, 0.45)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(camX + 4, scanY);
        ctx.lineTo(camX + camW - 4, scanY);
        ctx.stroke();

        const toCamPx = (u: number, v: number): [number, number] => [
          camX + (u / 640) * camW,
          camY + (v / 480) * camH
        ];
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(camX + 8, camY + camH * 0.5);
        ctx.lineTo(camX + camW - 8, camY + camH * 0.5);
        ctx.stroke();

        for (const pillar of rs.pillars) {
          ctx.beginPath();
          pillar.samples.forEach((s, idx) => {
            const [px, py] = toCamPx(s.uGlobal, s.v);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.beginPath();
          pillar.samples.forEach((s, idx) => {
            const [px, py] = toCamPx(s.uShutter, s.v);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = rs.maxShearPx > 12 ? PALETTE.orange : PALETTE.green;
          ctx.lineWidth = 2.6;
          ctx.stroke();
        }

        if (showRight || ext.phantomErrorM > 0.03) {
          const [gNomX, gNomY] = toCamPx(320, 405);
          const [gMisX, gMisY] = toCamPx(
            clamp(320 + ext.miscalibratedGround[0] * 65, 40, 600),
            clamp(405 - (ext.miscalibratedGround[1] - 4.5) * 32, 260, 455)
          );
          ctx.fillStyle = PALETTE.blue;
          ctx.beginPath();
          ctx.arc(gNomX, gNomY, 4.5, 0, Math.PI * 2);
          ctx.fill();

          if (ext.phantomErrorM > 0.03) {
            drawArrow(ctx, gNomX, gNomY, gMisX, gMisY, {
              color: PALETTE.red,
              lineWidth: 1.8,
              headLen: 6
            });
            ctx.fillStyle = PALETTE.red;
            ctx.beginPath();
            ctx.arc(gMisX, gMisY, 4.5, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();

        if (showRight) {
          drawBadge(
            ctx,
            `Extrinsic Shift: ${ext.phantomErrorM.toFixed(2)} m`,
            camX + camW - 72,
            camY + 13,
            ext.phantomErrorM > 0.35 ? PALETTE.red : PALETTE.blue,
            { bounds: { x: camX, y: camY, w: camW, h: camH } }
          );
        } else {
          drawBadge(
            ctx,
            rs.maxShearPx < 0.5 ? "Global Shutter (0 px shear)" : `Rolling Shear: ${rs.maxShearPx.toFixed(1)} px`,
            camX + camW - 92,
            camY + 13,
            rs.maxShearPx > 12 ? PALETTE.orange : PALETTE.green,
            { bounds: { x: camX, y: camY, w: camW, h: camH } }
          );
        }

        if (showSensorRails) {
          const yRailX0 = li.x + 20;
          const yRailX1 = li.x + li.w - 20;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 3.5;
          ctx.lineCap = "round";
          ctx.beginPath();
          if (isHandleFocused(state, "yawRate")) {
            ctx.moveTo(yRailX0, li.y + li.h - 32);
            ctx.lineTo(yRailX1, li.y + li.h - 32);
          }
          if (isHandleFocused(state, "readoutMs")) {
            ctx.moveTo(yRailX0, li.y + li.h - 10);
            ctx.lineTo(yRailX1, li.y + li.h - 10);
          }
          ctx.stroke();
        }
        ctx.restore();
      }

      if (showRight) {
        const sigmaZ = computeStereoDepthUncertainty(
          state.sim.stereoDepthZ,
          state.sim.stereoBaselineB
        );
        const ri = drawPanelFrame(
          ctx,
          right.x,
          right.y,
          right.w,
          right.h,
          "Stereo Uncertainty σ_z = (z² / fB) σ_d",
          `σ_z=${(sigmaZ * 100).toFixed(1)} cm @ z=${state.sim.stereoDepthZ.toFixed(1)} m`,
          PALETTE.blue
        );
        riBox = ri;

        ctx.save();
        ctx.beginPath();
        ctx.rect(ri.x, ri.y, ri.w, ri.h);
        ctx.clip();

        const hb = heatmapBounds(ri);
        const cols = 22;
        const rowsN = 16;
        const cellW = hb.hw / cols;
        const cellH = hb.hh / rowsN;

        for (let r = 0; r < rowsN; r++) {
          const bFrac = 1 - (r + 0.5) / rowsN;
          const B = 0.05 + bFrac * 0.3;
          for (let c = 0; c < cols; c++) {
            const zFrac = (c + 0.5) / cols;
            const z = 1.0 + zFrac * 11.0;
            const sz = computeStereoDepthUncertainty(z, B);
            const t = clamp(Math.log10(sz * 100 + 0.5) / Math.log10(65), 0, 1);
            ctx.fillStyle = viridis(t, 0.92);
            ctx.fillRect(
              hb.hx + c * cellW,
              hb.hy + r * cellH,
              Math.ceil(cellW),
              Math.ceil(cellH)
            );
          }
        }

        // White z^2 curve for selected baseline B (plotted against right-hand 0..50 cm axis)
        ctx.beginPath();
        for (let c = 0; c <= 30; c++) {
          const zFrac = c / 30;
          const z = 1.0 + zFrac * 11.0;
          const sz = computeStereoDepthUncertainty(z, state.sim.stereoBaselineB);
          const px = hb.hx + zFrac * hb.hw;
          const py = hb.hy + hb.hh - clamp(sz / 0.5, 0, 1) * hb.hh;
          if (c === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.2;
        ctx.stroke();

        // Left axis (Baseline B) & bottom axis (Depth z)
        ctx.font = '600 9px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText("Depth z (1 → 12 m)", hb.hx + hb.hw * 0.5, hb.hy + hb.hh + 14);
        ctx.textAlign = "right";
        ctx.fillText("B=0.35m", hb.hx - 4, hb.hy + 8);
        ctx.fillText("B=0.05m", hb.hx - 4, hb.hy + hb.hh - 2);

        // Right-hand white curve secondary axis (σ_z 0..50 cm for active B)
        const rxAxis = hb.hx + hb.hw + 4;
        ctx.textAlign = "left";
        ctx.fillStyle = PALETTE.ink;
        ctx.font = '700 8.5px ui-monospace, monospace';
        ctx.fillText("σ_z 50cm", rxAxis, hb.hy + 8, Math.max(24, ri.x + ri.w - rxAxis));
        ctx.fillStyle = PALETTE.sub;
        ctx.font = '600 8.5px ui-monospace, monospace';
        ctx.fillText("25cm", rxAxis, hb.hy + hb.hh * 0.5 + 3);
        ctx.fillText("0 cm", rxAxis, hb.hy + hb.hh - 2);
        ctx.restore();
      }
    } else {
      const cl = runSim2RealClosedLoop({
        trueInvMass: state.sim.trueInvMass,
        trueDamping: state.sim.trueDamping,
        forgettingFactor: state.sim.forgettingFactor,
        measNoise: Number(state.params.measNoise ?? 0.02)
      });
      const focus = String(state.params.focusPolicy ?? "rls_sysid") as Sim2RealMode;

      if (showLeft) {
        const showForgetRail = isHandleFocused(state, "forgetting");
        const li = drawPanelFrame(
          ctx,
          left.x,
          left.y,
          left.w,
          left.h,
          "Open-Loop Replay vs Closed-Loop DR & RLS SysID",
          `RLS RMSE ${cl.rmseRlsSysId.toFixed(3)} m vs Narrow DR ${cl.rmseNarrowDr.toFixed(2)} m`,
          PALETTE.green
        );
        liBox = li;

        ctx.save();
        ctx.beginPath();
        ctx.rect(li.x, li.y, li.w, li.h);
        ctx.clip();

        const pillsH = drawPillRow(
          ctx,
          [
            { text: "-- Ref", color: PALETTE.ink, border: PALETTE.line },
            { text: "Narrow DR", color: PALETTE.red, border: PALETTE.red + "55" },
            { text: "Wide DR", color: PALETTE.amber, border: PALETTE.amber + "55" },
            { text: "RLS SysID", color: PALETTE.green, border: PALETTE.green + "55" }
          ],
          li.x,
          li.y + 10,
          li.w,
          { align: "center", rowH: 19, gapX: 5 }
        );

        const railBandH = showForgetRail ? 28 : 6;
        const gx = li.x + 34;
        const gy = li.y + pillsH + 8;
        const gw = Math.max(40, li.w - 44);
        const ch = Math.max(36, li.y + li.h - gy - railBandH - 4);
        const yRange = 2.2;

        ctx.strokeStyle = PALETTE.soft;
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
          const y = gy + (g / 4) * ch;
          ctx.beginPath();
          ctx.moveTo(gx, y);
          ctx.lineTo(gx + gw, y);
          ctx.stroke();
        }
        const zeroY = gy + ch * 0.5;
        ctx.strokeStyle = PALETTE.line;
        ctx.beginPath();
        ctx.moveTo(gx, zeroY);
        ctx.lineTo(gx + gw, zeroY);
        ctx.stroke();

        ctx.font = '500 8px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText("+2.2m", gx - 4, gy + 6);
        if (ch >= 42) {
          ctx.fillText("0", gx - 4, zeroY + 3);
        }
        ctx.fillText("-2.2m", gx - 4, gy + ch + 2);

        const plotSeries = (
          getter: (pt: (typeof cl.trace)[number]) => number,
          color: string,
          width: number,
          dash?: number[]
        ) => {
          ctx.beginPath();
          cl.trace.forEach((pt, idx) => {
            const px = gx + (idx / Math.max(1, cl.trace.length - 1)) * gw;
            const py = zeroY - clamp(getter(pt) / yRange, -1, 1) * (ch * 0.48);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          if (dash) ctx.setLineDash(dash);
          ctx.stroke();
          ctx.setLineDash([]);
        };

        plotSeries((p) => p.yRef, PALETTE.ink, 1.8, [5, 3]);
        plotSeries(
          (p) => p.yOpenReplay,
          PALETTE.mute,
          focus === "open_loop_replay" ? 2.8 : 1.3,
          [2, 2]
        );
        plotSeries((p) => p.yNarrowDr, PALETTE.red, focus === "narrow_dr" ? 3.0 : 1.6);
        plotSeries((p) => p.yWideDr, PALETTE.amber, focus === "wide_dr" ? 3.0 : 1.6);
        plotSeries((p) => p.yRlsSysId, PALETTE.green, focus === "rls_sysid" ? 3.2 : 1.8);

        const cursorFrac = (state.time * 0.25) % 1;
        const curIdx = Math.min(cl.trace.length - 1, Math.floor(cursorFrac * cl.trace.length));
        const curPt = cl.trace[curIdx];
        const curX = gx + (curIdx / Math.max(1, cl.trace.length - 1)) * gw;
        ctx.strokeStyle = "rgba(15, 23, 42, 0.22)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(curX, gy);
        ctx.lineTo(curX, gy + ch);
        ctx.stroke();

        const dotY = zeroY - clamp(curPt.yRlsSysId / yRange, -1, 1) * (ch * 0.48);
        ctx.fillStyle = PALETTE.green;
        ctx.beginPath();
        ctx.arc(curX, dotY, 4.5, 0, Math.PI * 2);
        ctx.fill();

        if (showForgetRail) {
          const lRailX0 = li.x + 24;
          const lRailX1 = li.x + li.w - 20;
          const lRailY = li.y + li.h - 12;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(lRailX0, lRailY);
          ctx.lineTo(lRailX1, lRailY);
          ctx.stroke();
        }
        ctx.restore();
      }

      if (showRight) {
        const ri = drawPanelFrame(
          ctx,
          right.x,
          right.y,
          right.w,
          right.h,
          "Online RLS Parameter Convergence θ̂ → θ*",
          `|Δθ|=${cl.finalParamError.toFixed(3)}`,
          PALETTE.purple
        );
        riBox = ri;

        ctx.save();
        ctx.beginPath();
        ctx.rect(ri.x, ri.y, ri.w, ri.h);
        ctx.clip();

        const pb = paramPlaneBounds(ri);
        const toParamPx = (th0: number, th1: number): [number, number] => [
          pb.px + clamp((th0 - 0.35) / 1.65, 0, 1) * pb.pw,
          pb.py + (1 - clamp((th1 - 0.1) / 1.2, 0, 1)) * pb.ph
        ];

        ctx.strokeStyle = PALETTE.soft;
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
          const x = pb.px + (g / 4) * pb.pw;
          const y = pb.py + (g / 4) * pb.ph;
          ctx.beginPath();
          ctx.moveTo(x, pb.py);
          ctx.lineTo(x, pb.py + pb.ph);
          ctx.moveTo(pb.px, y);
          ctx.lineTo(pb.px + pb.pw, y);
          ctx.stroke();
        }
        ctx.strokeStyle = PALETTE.sub;
        ctx.beginPath();
        ctx.moveTo(pb.px, pb.py);
        ctx.lineTo(pb.px, pb.py + pb.ph);
        ctx.lineTo(pb.px + pb.pw, pb.py + pb.ph);
        ctx.stroke();

        ctx.beginPath();
        cl.trace.forEach((pt, idx) => {
          const [x, y] = toParamPx(pt.thetaHat0, pt.thetaHat1);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.4;
        ctx.stroke();

        const [p0x, p0y] = toParamPx(cl.thetaPrior[0], cl.thetaPrior[1]);
        ctx.fillStyle = PALETTE.red;
        ctx.beginPath();
        ctx.arc(p0x, p0y, 5, 0, Math.PI * 2);
        ctx.fill();

        const [f0x, f0y] = toParamPx(cl.finalThetaHat[0], cl.finalThetaHat[1]);
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(f0x, f0y, 7, 0, Math.PI * 2);
        ctx.stroke();

        ctx.font = '600 9px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText("θ₁ = 1/m (Inv. Mass)", pb.px + pb.pw * 0.5, pb.py + pb.ph + 14);

        // Missing y-axis label θ₂ = c/m (Damping)
        ctx.save();
        ctx.translate(ri.x + 12, pb.py + pb.ph * 0.5);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("θ₂ = c/m (Damping)", 0, 0, Math.max(40, pb.ph));
        ctx.restore();

        drawBadge(ctx, "θ₀ Prior", p0x, p0y + 15, PALETTE.red, { bounds: ri });
        drawBadge(ctx, "θ̂_final", f0x, f0y - 16, PALETTE.green, { bounds: ri });
        ctx.restore();
      }
    }

    state.sim.lastLayout = { ...layout, li: liBox, ri: riBox };

    const handles = lab48SensorPhysicsSim2Real.getHandles!(safe, state);
    for (const h of handles) {
      const hBounds =
        h.id === "yawRate" || h.id === "readoutMs" || h.id === "forgetting"
          ? liBox ?? left
          : riBox ?? right;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "truePlant" ? PALETTE.purple : PALETTE.blue,
        labelOffsetY: h.id === "yawRate" ? -15 : h.id === "readoutMs" ? -14 : -16,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab48Inspector
};
