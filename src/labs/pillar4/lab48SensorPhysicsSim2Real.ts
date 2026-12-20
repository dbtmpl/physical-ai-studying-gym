import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  const pad = 16;
  const gap = 12;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(180, safe.h - pad * 2);

  if (showLeft && !showRight) {
    const full = { x, y, w, h };
    return { left: full, right: full, showLeft, showRight };
  }
  if (!showLeft && showRight) {
    const full = { x, y, w, h };
    return { left: full, right: full, showLeft, showRight };
  }

  const stacked = safe.w < 580 || safe.w < safe.h * 0.95;
  if (stacked) {
    const topH = Math.max(100, Math.floor((h - gap) * 0.52));
    const botH = Math.max(96, h - gap - topH);
    return {
      left: { x, y, w, h: topH },
      right: { x, y: y + topH + gap, w, h: botH },
      showLeft,
      showRight
    };
  }

  const leftW = Math.floor((w - gap) * 0.52);
  const rightW = w - gap - leftW;
  return {
    left: { x, y, w: leftW, h },
    right: { x: x + leftW + gap, y, w: rightW, h },
    showLeft,
    showRight
  };
}

function computePanelInner(panel: { x: number; y: number; w: number; h: number }): SafeRect {
  const pad = 12;
  const innerX = panel.x + pad;
  const innerY = panel.y + 36;
  const innerW = Math.max(20, panel.w - pad * 2);
  const innerH = Math.max(20, panel.h - 36 - pad);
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
    hx: ri.x + 34,
    hy: ri.y + 18,
    hw: Math.max(80, ri.w - 50),
    hh: Math.max(80, ri.h - 62)
  };
}

function paramPlaneBounds(ri: SafeRect) {
  return {
    px: ri.x + 38,
    py: ri.y + 20,
    pw: Math.max(80, ri.w - 54),
    ph: Math.max(80, ri.h - 66)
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
            width: Math.max(3, fillW),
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
      id: "intro-hook",
      kicker: "Camera & Depth Physics",
      title: "Why Real Cameras and Depth Rigs Deviate From Ideal Geometry",
      body: "Ideal pinhole simulators snap every pixel at once with exact depth. On screen, the left view shows vertical pillars skewed orange as a **CMOS rolling shutter** reads rows sequentially during fast camera yaw, while the right heatmap maps stereo depth error from **disparity `d = fB / z`** (pixel shift between two lenses spaced `B` apart). These skew, `z²/(fB)` noise, and mount tilts are **real-world hardware phenomena**.",
      callout: "Compare bent rolling-shutter pillars on the left against quadratic stereo depth uncertainty on the right.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 2.2,
        readoutTimeMs: 30,
        stereoDepthZ: 7.0,
        stereoBaselineB: 0.12,
        pitchErrDeg: 2.4,
        yawErrDeg: 1.8,
        trueInvMass: 0.65,
        trueDamping: 0.55,
        forgettingFactor: 0.985,
        measNoise: 0.02,
        focusPolicy: "rls_sysid"
      },
      visibleLayers: ["shutter", "stereo"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-visual-guide-sensors",
      kicker: "Optical & Mount Artifacts",
      title: "Reading Rolling Scanlines and Stereo Uncertainty Heatmaps",
      body: "Inside the dark camera view, dashed gray lines show upright global-shutter pillars while solid orange curves show how sequential row readout time t_read skews vertical lines during yaw rate ω_y. The red floor arrow tracks ground-target shift from mounting pitch error Δθ. On the right, stereo error σ_z = (z² / (fB)) σ_d brightens rapidly at far range z and narrow baseline B.",
      callout: "Doubling range z quadruples stereo depth uncertainty σ_z; wider camera baselines B shrink it linearly.",
      presetPatch: {
        mode: "sensors",
        yawRateRadS: 2.4,
        readoutTimeMs: 32,
        stereoDepthZ: 8.5,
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
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.72, ny: 0.48 }
    },
    {
      id: "intro-open-loop",
      kicker: "Sim-to-Real Gap",
      title: "Why Open-Loop Replay Hides Closed-Loop Crashes",
      body: "Testing a controller on recorded logs (**open-loop replay**) hides trouble because errors reset every frame. On a heavier real robot (`θ* ≠ θ_prior`), errors feed back into actions. **Domain Randomization (`DR`)** hedges by training across randomized mass/friction ranges: narrow DR oscillates wildly under mismatch, while overly wide DR plays safe and lags sluggishly.",
      callout: "Offline log metrics hide feedback instabilities that only show up during real closed-loop control.",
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
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-visual-guide-sysid",
      kicker: "Adaptive Control",
      title: "Closing the Gap With Live Recursive Least-Squares SysID",
      body: "Instead of guessing one fixed range forever, **Recursive Least-Squares (`RLS`)** estimates true mass and damping `θ̂_k` live from motion residuals every tick. Its **forgetting factor `λ`** (`0.985` fades old ticks after ~67 steps) lets the green path on the right plane spiral quickly from the wrong red prior straight onto `θ*`, tracking crisply without wide-DR lag.",
      callout: "Online RLS SysID adapts to true physical mass and damping in milliseconds without conservative wide-DR lag.",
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
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.48 }
    }
  ],
  steps: [
    {
      id: "step-rolling-shutter",
      title: "SE(3) Rolling-Shutter Pillar Skew",
      body: "We start our sensor-physics arc inside a single CMOS camera viewing straight corridor pillars. Unlike a global shutter freezing the whole frame at once, a rolling shutter scans rows top to bottom as the green sweep line moves down. Raise Yaw Rate to 1.8+ rad/s so later scanlines expose at a rotated SE(3) pose, skewing verticals orange.",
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
          body: "Step 1 isolated time-dependent bending inside a single moving camera. Next, two geometric errors affect even frozen cameras: stereo triangulation maps disparity d = fB / z to range z, so differentiating gives depth error σ_z = (z² / (fB)) σ_d that grows with the square of distance! Meanwhile, a small mounting pitch offset Δθ rotates grazing ground rays sharply across the floor, shifting perceived target positions by decimeters.",
          callout: "Wider baseline B reduces far-range depth noise linearly; precise extrinsic calibration eliminates systematic ground bias.",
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
      body: "Beyond motion skew in one image, depth perception brings two further geometric sensitivities. Stereo triangulation turns sub-pixel matching jitter `σ_d` into depth error growing quadratically with range `z`, while mounting pitch tilt `Δθ` shifts ground targets along the red arrow. Drag **Stereo Probe** across the heatmap, widen **Baseline B >= 0.24 m**, and zero pitch bias.",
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
      visibleControls: ["stereoBaselineB", "pitchErrDeg"],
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
          body: "Steps 1 and 2 examined camera errors before control begins. Now step into the feedback loop itself: when a policy is replayed open-loop against logged frames, tracking errors never feed back into future states, creating a false sense of accuracy. Put that same policy onto a heavier real robot with different mass and damping (θ* ≠ θ_prior): Narrow Domain Randomization (DR) over-steers and oscillates, while Wide DR plays it overly safe and lags behind.",
          callout: "Switch away from Open Replay to see feedback errors compound across Narrow DR and Wide DR.",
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
      body: "Now see how physical and sensor mismatches combine when policies move from offline logs into closed-loop control. Open-loop replay looks accurate because errors never feed back, whereas a heavier real plant (`θ* = [0.65, 0.55]`) causes **Narrow DR** to oscillate and **Wide DR** to lag. Switch **Highlighted Policy** to Narrow or Wide DR to inspect the closed-loop gap.",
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
      body: "Instead of trading speed for wide domain randomization, a controller can identify true physical dynamics online. Recursive Least-Squares (`RLS`) updates its inverse-mass and damping estimate `θ̂_k` at every tick from live residuals, spiraling along the green path on the right plane from the red prior toward `θ*`. Enable **RLS SysID** and drag `θ*` to watch both tracking and estimates lock on.",
      tryPrompt:
        "Switch **Highlighted Policy** to **RLS SysID**, tune **RLS Forgetting Factor (λ)**, and drag **θ* (True)** to watch $\\hat{\\theta}_k$ track it.",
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
        note: "Exponential forgetting $\\lambda \\in (0, 1]$ adapts $\\hat{\\theta}_k$ rapidly to physical plant shifts [@phystwin2025; @barfoot2017].",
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

    if (mode === "sensors") {
      const showLeft = hasLayer(state, "shutter");
      const showRight = hasLayer(state, "stereo");
      const layout = computeTwoPanelLayout(safe, showLeft, showRight);
      state.sim.lastLayout = layout;
      const li = computePanelInner(layout.left);
      const ri = computePanelInner(layout.right);
      const out: DragHandle[] = [];

      if (showLeft) {
        const yRailX0 = li.x + 24;
        const yRailX1 = li.x + li.w - 24;
        const yRailY = li.y + li.h - 36;
        const yawFrac = clamp((state.sim.yawRateRadS + 3.0) / 6.0, 0, 1);

        const rRailY = li.y + li.h - 14;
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

    // Mode B: sysid
    const showLeft = hasLayer(state, "trajectories");
    const showRight = hasLayer(state, "paramPlane");
    const layout = computeTwoPanelLayout(safe, showLeft, showRight);
    state.sim.lastLayout = layout;
    const li = computePanelInner(layout.left);
    const ri = computePanelInner(layout.right);
    const out: DragHandle[] = [];

    if (showLeft && isHandleFocused(state, "forgetting")) {
      const lRailX0 = li.x + 28;
      const lRailX1 = li.x + li.w - 24;
      const lRailY = li.y + li.h - 18;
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
    const li = computePanelInner(layout.left);
    const ri = computePanelInner(layout.right);

    if (handleId === "yawRate") {
      const yRailX0 = li.x + 24;
      const yRailX1 = li.x + li.w - 24;
      const frac = clamp((ctx.x - yRailX0) / Math.max(20, yRailX1 - yRailX0), 0, 1);
      sim.yawRateRadS = -3.0 + Math.round(frac * 60) * 0.1;
    } else if (handleId === "readoutMs") {
      const yRailX0 = li.x + 24;
      const yRailX1 = li.x + li.w - 24;
      const frac = clamp((ctx.x - yRailX0) / Math.max(20, yRailX1 - yRailX0), 0, 1);
      sim.readoutTimeMs = Math.round(frac * 40);
    } else if (handleId === "stereoProbe") {
      const hb = heatmapBounds(ri);
      const zFrac = clamp((ctx.x - hb.hx) / hb.hw, 0, 1);
      const bFrac = clamp(1 - (ctx.y - hb.hy) / hb.hh, 0, 1);
      sim.stereoDepthZ = 1.0 + Math.round(zFrac * 22) * 0.5;
      sim.stereoBaselineB = 0.05 + Math.round(bFrac * 30) * 0.01;
    } else if (handleId === "forgetting") {
      const lRailX0 = li.x + 28;
      const lRailX1 = li.x + li.w - 24;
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

    if (mode === "sensors") {
      const showLeft = hasLayer(state, "shutter");
      const showRight = hasLayer(state, "stereo");
      const layout = computeTwoPanelLayout(safe, showLeft, showRight);
      state.sim.lastLayout = layout;
      const { left, right } = layout;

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
        // Left Panel: Rolling-Shutter Corridor + Extrinsic Phantom Offset Inset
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

        const camW = li.w - 16;
        const camH = Math.max(100, li.h - (showSensorRails ? 68 : 16));
        const camX = li.x + 8;
        const camY = li.y + 4;

        drawRoundedBox(ctx, camX, camY, camW, camH, 8, {
          fill: "#0f172a",
          stroke: PALETTE.slate,
          lineWidth: 1.4
        });

        // Animated scanline sweep bar
        const scanFrac = state.playing ? (state.time * 0.7) % 1 : 0.48;
        const scanY = camY + scanFrac * camH;
        ctx.save();
        ctx.strokeStyle = "rgba(27, 175, 122, 0.45)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(camX + 4, scanY);
        ctx.lineTo(camX + camW - 4, scanY);
        ctx.stroke();

        // Horizon & vanishing lines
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

        // Corridor pillars: dashed Global Shutter vs solid Rolling Shutter curve
        for (const pillar of rs.pillars) {
          // Global shutter reference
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

          // Rolling shutter sheared pillar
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

        // Ground-plane phantom extrinsic target projection inside camera floor (only when stereo/extrinsics visible or nonzero)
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
            camY + 14,
            ext.phantomErrorM > 0.35 ? PALETTE.red : PALETTE.blue
          );
        } else {
          drawBadge(
            ctx,
            rs.maxShearPx < 0.5 ? "Global Shutter (0 px shear)" : `Rolling Shear: ${rs.maxShearPx.toFixed(1)} px`,
            camX + camW - 92,
            camY + 14,
            rs.maxShearPx > 12 ? PALETTE.orange : PALETTE.green
          );
        }

        if (showSensorRails) {
          const yRailX0 = li.x + 24;
          const yRailX1 = li.x + li.w - 24;
          ctx.save();
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 3.5;
          ctx.lineCap = "round";
          ctx.beginPath();
          if (isHandleFocused(state, "yawRate")) {
            ctx.moveTo(yRailX0, li.y + li.h - 36);
            ctx.lineTo(yRailX1, li.y + li.h - 36);
          }
          if (isHandleFocused(state, "readoutMs")) {
            ctx.moveTo(yRailX0, li.y + li.h - 14);
            ctx.lineTo(yRailX1, li.y + li.h - 14);
          }
          ctx.stroke();
          ctx.restore();
        }
      }

      if (showRight) {
        // Right Panel: Stereo Depth Uncertainty Heatmap sigma_z = (z^2 / fB) sigma_d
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

        const hb = heatmapBounds(ri);
        const cols = 22;
        const rowsN = 16;
        const cellW = hb.hw / cols;
        const cellH = hb.hh / rowsN;

        ctx.save();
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

        // Overlay current z^2 curve for selected baseline B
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

        // Axis labels
        ctx.font = '600 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText("Depth z (1 → 12 m)", hb.hx + hb.hw * 0.5, hb.hy + hb.hh + 15);
        ctx.textAlign = "left";
        ctx.fillText("B=0.35m", ri.x + 2, hb.hy + 8);
        ctx.fillText("B=0.05m", ri.x + 2, hb.hy + hb.hh - 4);
        ctx.restore();
      }
    } else {
      // Mode B: Open-Loop Replay vs Closed-Loop DR & Live RLS Online SysID
      const showLeft = hasLayer(state, "trajectories");
      const showRight = hasLayer(state, "paramPlane");
      const layout = computeTwoPanelLayout(safe, showLeft, showRight);
      state.sim.lastLayout = layout;
      const { left, right } = layout;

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

        const gx = li.x + 30;
        const gy = li.y + 24;
        const gw = li.w - 44;
        const ch = li.h - (showForgetRail ? 68 : 34);
        const yRange = 2.2;

        ctx.save();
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

        // Animated live cursor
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
        ctx.restore();

        drawPillLabel(ctx, "-- Ref", li.x + 32, li.y + 8, { color: PALETTE.ink });
        drawPillLabel(ctx, "Narrow DR", li.x + 98, li.y + 8, {
          color: PALETTE.red,
          border: PALETTE.red + "55"
        });
        drawPillLabel(ctx, "Wide DR", li.x + 172, li.y + 8, {
          color: PALETTE.amber,
          border: PALETTE.amber + "55"
        });
        drawPillLabel(ctx, "RLS SysID", li.x + li.w - 44, li.y + 8, {
          color: PALETTE.green,
          border: PALETTE.green + "55"
        });

        if (showForgetRail) {
          const lRailX0 = li.x + 28;
          const lRailX1 = li.x + li.w - 24;
          const lRailY = li.y + li.h - 18;
          ctx.save();
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(lRailX0, lRailY);
          ctx.lineTo(lRailX1, lRailY);
          ctx.stroke();
          ctx.restore();
        }
      }

      if (showRight) {
        // Right Panel: RLS Parameter Convergence in (1/m, c/m) Space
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

        const pb = paramPlaneBounds(ri);
        const toParamPx = (th0: number, th1: number): [number, number] => [
          pb.px + clamp((th0 - 0.35) / 1.65, 0, 1) * pb.pw,
          pb.py + (1 - clamp((th1 - 0.1) / 1.2, 0, 1)) * pb.ph
        ];

        ctx.save();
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

        // Plot RLS trajectory in parameter space
        ctx.beginPath();
        cl.trace.forEach((pt, idx) => {
          const [x, y] = toParamPx(pt.thetaHat0, pt.thetaHat1);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.4;
        ctx.stroke();

        // Prior dot
        const [p0x, p0y] = toParamPx(cl.thetaPrior[0], cl.thetaPrior[1]);
        ctx.fillStyle = PALETTE.red;
        ctx.beginPath();
        ctx.arc(p0x, p0y, 5, 0, Math.PI * 2);
        ctx.fill();

        // Final RLS estimate ring
        const [f0x, f0y] = toParamPx(cl.finalThetaHat[0], cl.finalThetaHat[1]);
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(f0x, f0y, 7, 0, Math.PI * 2);
        ctx.stroke();

        ctx.font = '600 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText("θ₁ = 1/m (Inv. Mass)", pb.px + pb.pw * 0.5, pb.py + pb.ph + 16);
        ctx.restore();

        drawBadge(ctx, "θ₀ Prior", p0x, p0y + 15, PALETTE.red);
        drawBadge(ctx, "θ̂_final", f0x, f0y - 16, PALETTE.green);
      }
    }

    // Draw Drag Handles
    const handles = lab48SensorPhysicsSim2Real.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "truePlant" ? PALETTE.purple : PALETTE.blue,
        labelOffsetY: h.id === "yawRate" ? -16 : h.id === "readoutMs" ? -15 : -18
      });
    }
  },
  Inspector: Lab48Inspector
};
