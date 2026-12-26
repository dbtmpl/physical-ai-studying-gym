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
      body: "Ever film a passing train or spinning fan on your smartphone and watch straight vertical poles lean diagonally like rubber? That distortion is a real physical hardware phenomenon inside low-cost **CMOS** cameras called a **rolling shutter**. An ideal **global shutter** freezes every pixel across the entire sensor at the exact same instant, keeping the dashed gray corridor pillars straight. A rolling shutter instead sweeps an electronic readout line row by row from top to bottom over a **readout time** $t_{\\text{read}}$ in milliseconds (the green moving scanline on screen).\n\nWhenever a drone or mobile robot turns quickly at **yaw rate** $\\omega_y$ (radians per second), lower pixel rows expose milliseconds later than top rows, at a rotated 3D rigid-body pose $T(v) = T_0 \\exp((v/H)\\,t_{\\text{read}}\\,\\xi^\\wedge)$ in $SE(3)$. Because each scanline $v$ out of image height $H$ views the hallway from a slightly different angle, straight pillars shear diagonally orange. If a visual odometry pipeline assumes global shutter, it mistakes camera motion for curved walls. Next, we examine a second hardware physics limit that appears even when a stereo rig stands completely still.",
      callout: "Diagonal orange pillars are real CMOS row-scan skew; dropping readout time to $t_{\\text{read}} = 0\\text{ ms}$ recovers the straight global-shutter reference.",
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
      body: "Slide 1 traced motion-driven skew inside a single moving CMOS sensor. Even on a completely frozen robot, measuring distance with a **stereo camera** obeys an unforgiving geometric law. A stereo rig places two identical lenses of focal length $f$ side by side separated by a **baseline** $B$ in meters, just like your two eyes. Nearby objects shift noticeably between left and right images, producing a large pixel **disparity** $d = fB / z$, whereas faraway objects barely shift at all.\n\nBecause recovering depth $z = fB / d$ divides by a tiny disparity at long range, any small sub-pixel matching jitter $\\sigma_d$ gets magnified quadratically: $\\sigma_z = (z^2 / (fB))\\,\\sigma_d$. On screen right now, the **viridis heatmap** maps depth uncertainty across distance $z$ ($1$ to $12\\text{ m}$ horizontally) and baseline $B$ ($0.05$ to $0.35\\text{ m}$ vertically), from dark purple (accurate) to bright yellow (noisy). The white curve plots $\\sigma_z$ in centimeters on the right axis ($0$ to $50\\text{ cm}$) for your active baseline $B$: doubling distance quadruples error, while widening baseline $B$ shrinks error linearly. Next, we see how tiny mechanical mounting tilts corrupt ground maps.",
      callout: "Stereo depth error grows as $z^2/(fB)$: doubling distance quadruples noise, whereas widening camera baseline $B$ cuts error linearly.",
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
      body: "Slides 1 and 2 showed shutter timing and stereo baseline physics. Even with a pristine global-shutter sensor and wide stereo lenses, a robot must calibrate two separate sets of camera numbers. **Intrinsics** describe internal optics (focal length $f$ and pixel center). **Extrinsics** describe how the camera housing is physically bolted onto the robot chassis, including pitch tilt error $\\Delta\\theta$ and yaw twist error $\\Delta\\psi$ in degrees.\n\nWhy do tiny bolt-hole tolerances matter so much? Look at the blue true ground contact point and the red shifted arrow inside the left corridor view. When a robot looks far ahead along the floor, light rays strike the ground at a shallow **grazing angle** $\\theta_0$. Tilting a forward-looking camera up or down by just $2^\\circ$ to $3^\\circ$ slides the projected floor point across the corridor by decimeters ($z_{\\text{proj}} = h_{\\text{cam}} / \\tan(\\theta_0 - \\Delta\\theta)$), injecting systematic phantom obstacle shifts into navigation maps. Next, we move from sensor geometry to closed-loop physical dynamics mismatch.",
      callout: "Small extrinsic mounting tilts swing shallow grazing ground rays by decimeters, creating systematic map bias.",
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
      body: "Slides 1 through 3 diagnosed real camera physics before a controller ever issues a command. Now we switch views to the **dynamics sim-to-real gap**. Our robot **plant** (the physical chassis driven by motor force $u$ and moving at velocity $v$) obeys Newton's second law with viscous drag: $\\dot{v} = \\theta_1 u - \\theta_2 v$. Here $\\theta_1 = 1/m$ is inverse mass and $\\theta_2 = c/m$ is the damping-to-mass ratio, so a heavier, stickier real robot has true parameters $\\theta^*$ quite different from the simulator prior $\\theta_{\\text{prior}}$.\n\nLook at the dashed gray **Open Replay** trajectory tracking the black reference almost effortlessly. **Open-loop replay** tests a policy on pre-recorded dataset frames where the state resets to logged ground truth at every tick, like judging a race driver by pausing and resetting their car to the center of the lane every tenth of a second. That benchmark artifact reports an illusory near-zero **RMSE** (root-mean-square tracking error) while completely hiding the instability that erupts once a real policy drives its own next state. Next, we inspect what happens in true closed-loop control under Domain Randomization.",
      callout: "Open-loop dataset replay resets state every tick, producing illusory low RMSE that hides real closed-loop failures.",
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
      body: "Slide 4 exposed why offline open-loop replay is dangerously misleading. Once the controller runs in **closed loop**, every small acceleration mismatch changes the robot's future velocity and position, feeding back into the next control command. The classic sim-to-real defense is **Domain Randomization** (DR): train a single fixed controller across randomized simulated masses and friction values centered on prior $\\theta_{\\text{prior}}$.\n\nLook at the two fixed DR curves on screen now. Red **Narrow DR** was trained tightly around a lighter simulated robot, so its aggressive gains over-excite the heavier physical robot and ring into dangerous oscillations. Widening the randomization range (**Wide DR**, amber) tames those oscillations so the robot stays stable, yet forces one cautious, sluggish compromise across every possible payload, leaving noticeable lag behind fast reference maneuvers. Next, we see how identifying the real robot's parameters online breaks this tradeoff.",
      callout: "Fixed randomization faces a sharp dilemma: Narrow DR rings under heavy mismatch, while Wide DR sacrifices agility and lags.",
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
      body: "Slide 5 showed why any single fixed controller must trade off responsiveness against robustness when hardware mass or drag is unknown. Instead of freezing one compromise policy, **online System Identification** uses **Recursive Least-Squares** (RLS) to measure actual acceleration tick by tick and update its estimate $\\hat{\\theta}_k = [1/m, c/m]$ in microseconds without storing old logs. A **forgetting factor** $\\lambda$ (for example $\\lambda = 0.985$, giving an effective memory window of $1/(1 - \\lambda) \\approx 67$ ticks) exponentially discounts stale history so the estimator adapts rapidly whenever the robot picks up a new payload.\n\nLook at the right parameter plane ($\\theta_1 = 1/m$ horizontal, $\\theta_2 = c/m$ vertical): the green trajectory spirals briskly from the wrong red prior $\\theta_{\\text{prior}}$ straight onto the purple true plant $\\theta^*$. On the left, the green **RLS SysID** controller locks crisply onto the dashed black reference, beating both Narrow DR and Wide DR. Next, you take direct control of both sensor physics and online system identification.",
      callout: "RLS updates $\\hat{\\theta}_k$ online within roughly 67 ticks, spiraling from red prior $\\theta_{\\text{prior}}$ straight onto true plant $\\theta^*$.",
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
      body: "We begin inside a moving CMOS camera viewing straight corridor pillars from Slide 1. Right now, the camera is stationary ($\\omega_y = 0$), so even though electronic row readout takes $28\\text{ ms}$, every scanline sees the same pose and the green pillars align cleanly with the dashed gray global-shutter reference.\n\nNow spin the camera rapidly in the positive yaw direction while rolling-shutter readout stays active, using either the yaw slider or the canvas rail handle. Watch each scanline $v$ advance along the continuous $SE(3)$ twist $T(v) = T_0 \\exp((v/H)\\,t_{\\text{read}}\\,\\xi^\\wedge)$ until vertical walls shear diagonally orange past $12\\text{ px}$ of distortion. Once you see the skew, try sliding readout time down to zero to confirm that an instantaneous global shutter eliminates row shear even at high spin rates.",
      tryPrompt:
        "Spin the rolling-shutter camera rapidly in the positive yaw direction while row readout is active so corridor pillars cross into the red/orange shear regime ($> 12\\text{ px}$), then inspect the zero-readout global-shutter limit.",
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
        prompt: "Induce severe positive-yaw CMOS rolling-shutter distortion so corridor pillar shear crosses into the red distortion zone (`Row Shear > 12 px`) while readout remains nonzero.",
        hint: "Keep Rolling Readout above 0 ms and increase Camera Yaw Rate in the positive direction until Row Shear exceeds 12 px.",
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
      takeaway: "Rolling-shutter scanlines expose at sequential $SE(3)$ poses, shearing straight verticals during fast camera yaw.",
      whyExplanation:
        "You just reproduced continuous-time $SE(3)$ rolling-shutter distortion directly from row-by-row CMOS readout physics. Because bottom scanlines capture the hallway milliseconds after top scanlines during rapid yaw, straight vertical walls project as slanted curves unless the perception pipeline models continuous pose twists or upgrades to a global-shutter sensor.",
      formalization: {
        label: "Formalize: Continuous-Time SE(3) Rolling Shutter",
        formula: "T(v) = T_0 \\exp\\!\\left(\\frac{v}{H}\\, t_{\\text{read}}\\, \\xi^\\wedge\\right), \\qquad u(v) = f_x \\frac{X_{\\text{cam}}(v)}{Z_{\\text{cam}}(v)} + c_x",
        note: "Each scanline $v \\in [0, H]$ advances along body twist $\\xi \\in \\mathfrak{se}(3)$ during electronic CMOS readout.",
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
          body: "Step 1 isolated time-dependent bending caused by sequential scanline readout during fast yaw. Now we bring in two geometric hardware errors from Slides 2 and 3 that strike even when a camera rig is completely stationary. On the right **viridis heatmap**, horizontal axis is target range $z$ ($1$ to $12\\text{ m}$) and vertical axis is stereo lens separation $B$ ($0.05$ to $0.35\\text{ m}$), with the white curve plotting depth uncertainty $\\sigma_z = (z^2 / (fB))\\,\\sigma_d$ on the right $0$ to $50\\text{ cm}$ scale.\n\nMeanwhile, on the left corridor view, uncalibrated **extrinsic mount tilts** (pitch error $\\Delta\\theta$ and yaw twist $\\Delta\\psi$) deflect shallow grazing floor rays along the red offset arrow. Next, you will probe the heatmap and upgrade both hardware geometry and mount calibration together.",
          callout: "Widening lens baseline $B$ lowers far-range depth uncertainty linearly, while zeroing $\\Delta\\theta$ eliminates grazing ground bias.",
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
      body: "Right now, the stereo rig starts with a narrow lens separation ($B = 0.12\\text{ m}$) and an uncalibrated mounting pitch offset ($\\Delta\\theta = 2.2^\\circ$), creating both high long-range depth uncertainty $\\sigma_z$ and a large red ground-projection shift on the left. Drag **Stereo Probe** across the right $(z, B)$ viridis heatmap to feel how sharply depth noise shoots upward into yellow territory as target distance $z$ doubles.\n\nNext, perform a combined hardware and calibration upgrade: widen the stereo camera baseline into the wide-baseline regime to slash far-range triangulation noise, and calibrate the vertical extrinsic mounting pitch error close to zero so the red grazing-ray bias collapses back onto the true blue ground point.",
      tryPrompt:
        "Probe the $(z, B)$ heatmap with **Stereo Probe**, then widen the stereo lens separation substantially and calibrate extrinsic vertical pitch error near zero.",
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
        prompt: "Upgrade the stereo rig into a wide-baseline configuration that cuts far-range $\\sigma_z$ in half AND calibrate vertical extrinsic pitch tilt close to zero.",
        hint: "Double the Stereo Baseline (B) from its 0.12 m starting value (to at least 0.24 m) and bring Extrinsic Pitch Error (Δθ) within about half a degree of zero.",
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
          "A delivery robot's stereo camera tracks a pedestrian who walks from $z = 3\\text{ m}$ to $z = 6\\text{ m}$ away at fixed focal length $f$, baseline $B$, and sub-pixel disparity noise $\\sigma_d$. How does metric depth uncertainty $\\sigma_z$ change?",
        options: [
          "It stays constant because lens focal length $f$ and baseline $B$ did not change.",
          "It doubles ($2\\times$) in proportion to distance $z$.",
          "It quadruples ($4\\times$) because stereo triangulation uncertainty scales quadratically as $z^2/(fB)$.",
          "It drops by half because the pedestrian subtends fewer pixels."
        ],
        correctIndex: 2,
        hint: "Differentiate $z = fB / d$ with respect to disparity $d$, or compare $\\sigma_z$ with Stereo Probe at $z = 3\\text{ m}$ versus $z = 6\\text{ m}$.",
        explanation:
          "Since $d = fB/z$, error propagation gives $|dz/dd| = fB/d^2 = z^2/(fB)$. Doubling range $z$ therefore multiplies depth uncertainty $\\sigma_z$ by $2^2 = 4\\times$, which is why autonomous vehicles require wider baselines or lidar at highway ranges."
      },
      takeaway: "Stereo depth uncertainty scales quadratically as $z^2/(fB)$, while tiny mounting pitch tilts create decimeter ground offsets.",
      whyExplanation:
        "You just resolved both geometric calibration bottlenecks of stereo perception. Doubling the stereo baseline $B$ widened triangulation parallax and cut $\\sigma_z$ in half across every range, while zeroing mounting pitch error $\\Delta\\theta$ prevented shallow grazing rays from projecting obstacles decimeters away from their true floor coordinates.",
      formalization: {
        label: "Formalize: Stereo Triangulation & Extrinsic Sensitivity",
        formula: "\\sigma_z = \\frac{z^2}{f B}\\,\\sigma_d, \\qquad z_{\\text{proj}} = \\frac{h_{\\text{cam}}}{\\tan(\\theta_0 - \\Delta\\theta)}",
        note: "Grazing ground rays amplify small mounting pitch offsets $\\Delta\\theta$, while sub-pixel disparity noise scales quadratically with range $z$.",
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
          body: "Steps 1 and 2 fixed camera physics and calibration before control commands ever reach the motors. Now we step inside the closed feedback loop for a physical robot obeying $\\dot{v} = \\theta_1 u - \\theta_2 v$, where $u$ is motor force, $v$ is speed, $\\theta_1 = 1/m$ is inverse mass, and $\\theta_2 = c/m$ is damping. On screen right now, the real robot is heavier and higher-damping ($\\theta^* = [0.65, 0.55]$) than the lightweight simulator prior ($\\theta_{\\text{prior}} = [1.75, 0.12]$).\n\nUnder offline **Open Replay** (dashed gray), errors reset to recorded ground truth at every tick, producing a misleadingly tiny RMSE. Only when you switch to a live closed-loop policy do the real dynamics mismatches accumulate across **Narrow DR** and **Wide DR**.",
          callout: "Leave offline Open Replay behind to watch real closed-loop dynamics mismatch split Narrow DR from Wide DR.",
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
      body: "Look at the deceptively calm gray dashed **Open Replay** curve currently highlighted on screen: its HUD RMSE reads near zero because offline replay resets the robot's state back to logged ground truth at every single tick, erasing compounding dynamics errors.\n\nIn real deployment, the robot's own mistaken acceleration shifts its next velocity and position inside a feedback loop. Step out of the offline replay illusion by inspecting one of the fixed **Domain Randomization** policies in closed loop on this heavier physical plant ($\\theta^* = [0.65, 0.55]$), and compare how **Narrow DR** rings with aggressive overshoot while **Wide DR** stays damped at the cost of sluggish tracking lag.",
      tryPrompt:
        "Leave offline open-loop replay and inspect a real closed-loop domain-randomized policy to expose how plant mismatch causes either aggressive ringing or sluggish lag.",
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
        prompt: "Step out of the offline open-loop replay illusion and evaluate a fixed closed-loop Domain Randomization policy on the mismatched heavy robot.",
        hint: "Use the Highlighted Policy selector to switch from Open Replay to either Narrow DR or Wide DR and watch the closed-loop RMSE jump.",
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
      takeaway: "Offline open-loop replay hides compounding closed-loop dynamics errors that destabilize Narrow DR and slow down Wide DR.",
      whyExplanation:
        "You just uncovered the closed-loop covariate shift that separates offline benchmarks from physical deployment. Once actions actually drive the heavier robot plant $\\theta^* \\neq \\theta_{\\text{prior}}$, unreset tracking errors compound step after step, exposing ringing under narrow randomization and sluggish lag under wide randomization.",
      formalization: {
        label: "Formalize: Closed-Loop Plant Mismatch",
        formula: "\\dot{v} = \\theta_1 u - \\theta_2 v, \\qquad \\theta_{\\text{prior}} = [1.75, 0.12] \\neq \\theta^* = [0.65, 0.55]",
        note: "Aggressive feedforward gains calibrated on a lighter simulated prior over-excite the heavier physical plant under closed-loop feedback.",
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
          body: "Step 3 showed the unavoidable ceiling of fixed Domain Randomization: Narrow DR rings and Wide DR lags behind fast maneuvers. Instead of freezing one conservative controller forever, **Recursive Least-Squares** (RLS) identifies the robot's true parameters $\\theta^* = [1/m, c/m]$ online during execution.\n\nAt every control tick $k$, RLS packs the applied motor command and measured velocity into the regressor vector $\\phi_k = [u_k, -v_k]^\\top$, reads measured acceleration $y_k$, and computes an adaptive gain $K_k$ from parameter covariance $P_{k-1}$ and exponential forgetting factor $\\lambda$. On the right $(1/m, c/m)$ plane, watch the green spiral race from the wrong red prior $\\theta_0$ straight onto the purple true plant $\\theta^*$.",
          callout: "Watch the green RLS spiral converge from the wrong red prior $\\theta_0$ straight onto your draggable purple plant $\\theta^*$.",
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
      body: "Right now, cautious **Wide DR** is active and visibly lags the black reference curve because it cannot adapt to the heavier physical payload. Online **Recursive Least-Squares** (RLS) breaks that tradeoff by inferring inverse mass $\\theta_1 = 1/m$ and damping ratio $\\theta_2 = c/m$ directly from live acceleration residuals $y_k - \\phi_k^\\top \\hat{\\theta}_{k-1}$, weighted by exponential forgetting factor $\\lambda$ (effective memory window $1/(1 - \\lambda)$ ticks).\n\nDeploy adaptive online system identification so the controller locks onto the reference trajectory and keeps parameter estimation error $|\\hat{\\theta} - \\theta^*|$ tightly below $0.15$. Then drag the purple **θ* (True)** handle around the right $(1/m, c/m)$ plane and tune forgetting factor $\\lambda$ to watch the green spiral re-acquire new payloads and damping shifts live.",
      tryPrompt:
        "Deploy adaptive online system identification to lock parameter error under $0.15$, then drag **θ* (True)** and explore forgetting factor $\\lambda$ to watch live payload tracking.",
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
        prompt: "Activate live online system identification so the adaptive controller converges cleanly onto the physical plant ($|\\hat{\\theta} - \\theta^*| < 0.15$) even when you shift **θ***.",
        hint: "Switch Highlighted Policy from Wide DR to RLS SysID and keep the forgetting factor in a responsive, noise-tolerant range so |θ̂ - θ*| stays below 0.15.",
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
      takeaway: "Online Recursive Least-Squares identifies real mass and damping in milliseconds, outperforming both Narrow and Wide DR.",
      whyExplanation:
        "You just closed the closed-loop dynamics sim-to-real gap via online Recursive Least-Squares. Updating $\\hat{\\theta}_k$ directly from measured acceleration innovations $y_k - \\phi_k^\\top \\hat{\\theta}_{k-1}$ let the controller recover crisp feedforward gains matched to the true payload without suffering either Narrow DR ringing or Wide DR lag.",
      formalization: {
        label: "Formalize: Recursive Least-Squares (RLS) Update",
        formula: "K_k = \\frac{P_{k-1}\\phi_k}{\\lambda + \\phi_k^\\top P_{k-1}\\phi_k}, \\qquad \\hat{\\theta}_k = \\hat{\\theta}_{k-1} + K_k(y_k - \\phi_k^\\top \\hat{\\theta}_{k-1})",
        note: "Exponential forgetting $\\lambda \\in (0, 1]$ creates an effective memory window of $1/(1-\\lambda) \\approx 67$ ticks at $\\lambda = 0.985$, adapting $\\hat{\\theta}_k$ rapidly to payload shifts.",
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
        "A fast-yawing quadrotor equipped with an inexpensive CMOS camera flies past straight vertical corridor pillars, yet the recorded image shows every pillar leaning diagonally. What physical mechanism causes this skew?",
      options: [
        "Camera focal length $f$ automatically shrinks on lower pixel rows during high-speed turns.",
        "Each horizontal scanline $v$ exposes sequentially at a later timestamp and rotated $SE(3)$ pose $T(v) = T_0 \\exp((v/H)\\,t_{\\text{read}}\\,\\xi^\\wedge)$.",
        "Stereo baseline $B$ drops to zero whenever angular velocity $\\omega_y$ is nonzero.",
        "Global-shutter sensors always project vertical lines as slanted parabolas."
      ],
      correctIndex: 1,
      hint: "Trace how the green scanline sweeps top to bottom over $t_{\\text{read}}$ milliseconds while the camera rotates.",
      explanation:
        "A rolling shutter exposes pixel rows sequentially rather than simultaneously. While the camera yaws, bottom scanlines project the corridor from a rotated $SE(3)$ pose relative to top scanlines, shearing vertical pillars diagonally.",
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
        "From stereo triangulation uncertainty $\\sigma_z = (z^2 / (fB))\\,\\sigma_d$, which hardware change cuts depth error $\\sigma_z$ cleanly in half for an obstacle at fixed range $z = 6\\text{ m}$?",
      options: [
        "Cutting the stereo lens baseline $B$ in half to make the camera housing narrower.",
        "Increasing electronic rolling-shutter readout time $t_{\\text{read}}$ from $0\\text{ ms}$ to $30\\text{ ms}$.",
        "Doubling the stereo baseline $B$ (or focal length $f$) between the two lenses.",
        "Tilting the camera mount downward by an uncalibrated pitch error $\\Delta\\theta = 2^\\circ$."
      ],
      correctIndex: 2,
      hint: "Check which camera parameters appear in the denominator of $\\sigma_z = (z^2 / (fB))\\,\\sigma_d$.",
      explanation:
        "Baseline $B$ and focal length $f$ sit directly in the denominator of $\\sigma_z$. Doubling $B$ doubles pixel disparity at any fixed depth $z$, cutting range uncertainty in half.",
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
        "A visuomotor policy achieves near-zero tracking error on offline dataset replay, yet oscillates wildly the moment it runs on the physical robot. Why did offline validation miss this failure?",
      options: [
        "Physical cameras always double their focal length whenever a policy leaves offline replay.",
        "Offline datasets contain strictly zero stereo noise or rolling-shutter distortion.",
        "Offline replay disables gravity on the robot's rigid-body dynamics.",
        "Open-loop replay resets the state to logged ground truth every tick, preventing small dynamics mismatches from feeding back and compounding across steps."
      ],
      correctIndex: 3,
      hint: "Contrast predicting one step from a clean logged state against feeding your own drifted state back as the next control input.",
      explanation:
        "In closed-loop control, plant mismatch $\\theta^* \\neq \\theta_{\\text{prior}}$ shifts the next velocity and position, causing feedback errors to compound into oscillations that one-step open-loop replay completely masks.",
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
        "To prevent Narrow DR from oscillating on heavy payloads, a robotics engineer widens Domain Randomization dramatically across all possible masses and dampings. What unavoidable tradeoff appears?",
      options: [
        "A single non-adaptive policy must act conservatively across every possible plant, producing sluggish lag behind fast reference trajectories.",
        "The fixed controller automatically identifies exact plant parameters $\\theta^*$ on step 1.",
        "Wide Domain Randomization eliminates CMOS rolling-shutter skew on moving cameras.",
        "Closed-loop feedback automatically turns off once randomization becomes wide."
      ],
      correctIndex: 0,
      hint: "Compare the amber Wide DR tracking curve against the crisp green RLS SysID curve on the left plot.",
      explanation:
        "Without online adaptation, Wide DR optimizes one compromise control law over a broad parameter box, trading away responsiveness and agility to remain stable at the worst-case extreme.",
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
        "In online Recursive Least-Squares system identification, why do engineers set the forgetting factor slightly below $1$ (such as $\\lambda = 0.985$) instead of $\\lambda = 1.0$ when a robot picks up and drops payloads mid-mission?",
      options: [
        "Because $\\lambda < 1$ freezes $\\hat{\\theta}_k$ permanently at the wrong simulator prior.",
        "Because exponential forgetting discounts stale pre-grasp data with an effective window of $1/(1 - \\lambda)$ ticks, letting $\\hat{\\theta}_k$ track sudden mass and damping shifts rapidly.",
        "Because setting $\\lambda = 0.985$ forces the RLS gain $K_k$ identically to zero.",
        "Because $\\lambda < 1$ makes stereo depth noise grow quadratically with time."
      ],
      correctIndex: 1,
      hint: "Remember how $\\lambda$ enters the RLS covariance update $P_k = (P_{k-1} - K_k \\phi_k^\\top P_{k-1})/\\lambda$ and prevents $P_k$ from shrinking to zero forever.",
      explanation:
        "When $\\lambda = 1.0$, parameter covariance $P_k$ eventually shrinks toward zero and the estimator stops listening to new data. Choosing $\\lambda \\approx 0.985$ maintains an effective window of roughly 67 ticks so RLS tracks physical payload changes swiftly.",
      presetPatch: { mode: "sysid", yawRateRadS: 1.8, readoutTimeMs: 28, stereoDepthZ: 6.5, stereoBaselineB: 0.12, pitchErrDeg: 2.2, yawErrDeg: 1.8, trueInvMass: 0.65, trueDamping: 0.55, forgettingFactor: 0.985, measNoise: 0.02, focusPolicy: "rls_sysid" },
      visibleLayers: ["trajectories", "paramPlane"],
      canvasStage: "sysid-rls",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-rolling-shutter",
      slideId: "intro-1-rolling-shutter",
      title: "Continuous-Time SE(3) Rolling-Shutter Projection Model",
      category: "theory",
      markdown:
        "Under constant body twist $\\xi = (\\mathbf{v}, \\boldsymbol{\\omega}) \\in \\mathfrak{se}(3)$ during frame readout, scanline $v \\in [0, H]$ observes the world from camera pose $T(v) = T_0 \\exp\\!\\left(\\frac{v}{H} t_{\\text{read}} \\xi^\\wedge\\right)$ [@barfoot2017; @forster2017imu]. Projecting a static 3D vertical pillar through $T(v)$ yields row-dependent horizontal image shifts $u(v)$ proportional to $\\omega_y t_{\\text{read}} f_x$. High-speed VIO and sim-to-real 3DGS renderers either interpolate continuous spline trajectories across scanlines or use global-shutter CMOS sensors [@robot3dgs2026].",
      formula: "T(v) = T_0 \\exp\\!\\left(\\frac{v}{H} t_{\\text{read}}\\, \\xi^\\wedge\\right), \\qquad u(v) = f_x \\frac{X_{\\text{cam}}(v)}{Z_{\\text{cam}}(v)} + c_x",
      citations: ["barfoot2017", "forster2017imu", "robot3dgs2026"]
    },
    {
      id: "dd-intro-2-stereo-triangulation",
      slideId: "intro-2-stereo-triangulation",
      title: "Error Propagation of Stereo Disparity Into Quadratic Depth Noise",
      category: "theory",
      markdown:
        "For rectified parallel stereo cameras with focal length $f$ (in pixels) and baseline $B$ (in meters), horizontal pixel disparity satisfies $d = fB/z$, so metric depth is $z(d) = fB/d$. First-order variance propagation yields $\\sigma_z = |\\partial z / \\partial d|\\,\\sigma_d = (fB/d^2)\\,\\sigma_d = (z^2 / (fB))\\,\\sigma_d$ [@barfoot2017]. Because uncertainty grows quadratically with range $z$, doubling $z$ quadruples noise, forcing autonomous cars to use wider baselines ($B \\ge 0.3\\text{ m}$) or fuse active lidar/radar beyond $20\\text{ m}$.",
      formula: "d = \\frac{f B}{z} \\implies \\sigma_z = \\left|\\frac{dz}{dd}\\right|\\sigma_d = \\frac{z^2}{f B}\\,\\sigma_d",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-3-extrinsics",
      slideId: "intro-3-extrinsics",
      title: "Grazing-Ray Jacobian Sensitivity to Extrinsic Pitch Bias",
      category: "systems",
      markdown:
        "A camera mounted at height $h_{\\text{cam}}$ viewing a floor point at shallow depression angle $\\theta_0$ projects ground distance as $z_{\\text{proj}} = h_{\\text{cam}} / \\tan(\\theta_0 - \\Delta\\theta)$. Differentiating with respect to pitch error $\\Delta\\theta$ gives $|\\partial z_{\\text{proj}} / \\partial \\Delta\\theta| = h_{\\text{cam}} / \\sin^2(\\theta_0) \\approx z^2 / h_{\\text{cam}}$ for small $\\theta_0$ [@barfoot2017; @robot3dgs2026]. Just like stereo depth error, grazing-ray extrinsic sensitivity scales as $z^2$, making sub-degree hand-eye and IMU-camera calibration mandatory for safe navigation.",
      formula: "z_{\\text{proj}} = \\frac{h_{\\text{cam}}}{\\tan(\\theta_0 - \\Delta\\theta)}, \\qquad \\left|\\frac{\\partial z_{\\text{proj}}}{\\partial \\Delta\\theta}\\right| = \\frac{h_{\\text{cam}}}{\\sin^2\\theta_0}",
      citations: ["barfoot2017", "robot3dgs2026"]
    },
    {
      id: "dd-intro-4-open-vs-closed",
      slideId: "intro-4-open-vs-closed",
      title: "Covariate Shift and Compounding Error in Closed-Loop Control",
      category: "theory",
      markdown:
        "In open-loop dataset replay, a policy receives ground-truth states $s_t^*$ at every step and incurs only one-step error $\\varepsilon$. Under closed-loop execution, small control or dynamics errors shift the robot into out-of-distribution states $s_t \\neq s_t^*$, where policy errors compound quadratically with horizon $O(H^2 \\varepsilon)$ [@ross2011dagger]. For feedback controllers tuned on a mismatched plant prior $\\theta_{\\text{prior}} \\neq \\theta^*$, phase lag and excessive proportional gain can even flip closed-loop poles unstable.",
      formula: "\\dot{v} = \\theta_1 u - \\theta_2 v, \\qquad \\text{Open-loop: } O(\\varepsilon) \\quad\\text{vs}\\quad \\text{Closed-loop: } O(H^2 \\varepsilon)",
      citations: ["ross2011dagger", "phystwin2025"]
    },
    {
      id: "dd-intro-5-domain-rand",
      slideId: "intro-5-domain-rand",
      title: "Minimax Conservatism of Non-Adaptive Domain Randomization",
      category: "architecture",
      markdown:
        "Domain Randomization trains a single memoryless policy $\\pi(u \\mid s)$ to minimize expected cost over a prior distribution $p(\\theta)$ spanning uncertain masses and friction coefficients. When $p(\\theta)$ is too narrow, out-of-support hardware triggers gain overshoot and oscillation. When $p(\\theta)$ is widened to guarantee stability across all extremes, the Bayes-optimal non-adaptive policy approaches a conservative minimax gain that under-actuates heavy plants and lags fast references [@phystwin2025].",
      formula: "\\pi^*_{\\text{DR}} = \\arg\\min_\\pi \\mathbb{E}_{\\theta \\sim p(\\theta)}\\!\\left[J(\\pi, \\theta)\\right]",
      citations: ["phystwin2025"]
    },
    {
      id: "dd-intro-6-rls-sysid",
      slideId: "intro-6-rls-sysid",
      title: "Exponentially Weighted Recursive Least-Squares Derivation",
      category: "theory",
      markdown:
        "For linear-in-parameters dynamics $y_k = \\phi_k^\\top \\theta^* + \\nu_k$, exponentially weighted least squares minimizes $\\sum_{i=1}^k \\lambda^{k-i}(y_i - \\phi_i^\\top \\theta)^2$. Applying the Sherman-Morrison matrix inversion lemma converts the batch normal equations into $O(d^2)$ online updates for gain $K_k$, estimate $\\hat{\\theta}_k$, and inverse information matrix $P_k$ [@barfoot2017; @phystwin2025]. Setting $\\lambda \\in (0.95, 0.995)$ yields an effective memory window of $N_{\\text{eff}} = 1/(1 - \\lambda)$ ticks.",
      formula: "P_k = \\frac{1}{\\lambda}\\left(I - K_k \\phi_k^\\top\\right)P_{k-1}, \\qquad N_{\\text{eff}} = \\frac{1}{1 - \\lambda}",
      citations: ["barfoot2017", "phystwin2025"]
    },
    {
      id: "dd-step-rolling-shutter",
      slideId: "step-rolling-shutter",
      title: "Rolling-Shutter Compensation via IMU Preintegration",
      category: "systems",
      markdown:
        "Because modern smartphones and drones read CMOS rows sequentially over $15\\text{–}33\\text{ ms}$ while an onboard IMU samples angular velocity $\\boldsymbol{\\omega}(t)$ at $200\\text{–}1000\\text{ Hz}$, visual-inertial odometry can integrate the gyro across each scanline timestamp $t(v) = t_0 + (v/H) t_{\\text{read}}$ to unwarp rolling-shutter features back to a single reference pose [@forster2017imu; @sola2017]. Failing to time-sync the IMU and camera shutter leaves residual shear proportional to $\\omega_y \\Delta t_{\\text{offset}}$.",
      formula: "\\Delta R(v) = \\exp\\!\\left(\\int_{t_0}^{t_0 + (v/H)t_{\\text{read}}} \\boldsymbol{\\omega}(\\tau)^\\wedge\\,d\\tau\\right)",
      citations: ["forster2017imu", "sola2017"]
    },
    {
      id: "dd-bridge-shutter-to-stereo",
      slideId: "bridge-shutter-to-stereo",
      title: "Joint Intrinsic, Stereo, and Hand-Eye Calibration",
      category: "systems",
      markdown:
        "Real robotics rigs calibrate intrinsics ($f_x, f_y, c_x, c_y$, lens distortion), stereo baseline $B$, and camera-to-body extrinsics $T_{\\text{body,cam}} \\in SE(3)$ jointly using bundle adjustment over calibration targets or self-calibration during motion [@barfoot2017]. Thermal expansion and hard landings slowly shift mounting angles $(\\Delta\\theta, \\Delta\\psi)$, which is why industrial fleets run continuous online extrinsic refinement alongside SLAM.",
      formula: "\\mathbf{p}_{\\text{world}} = T_{\\text{world,body}}\\,T_{\\text{body,cam}}(\\Delta\\theta, \\Delta\\psi)\\,\\mathbf{p}_{\\text{cam}}",
      citations: ["barfoot2017", "robot3dgs2026"]
    },
    {
      id: "dd-step-stereo-extrinsics",
      slideId: "step-stereo-extrinsics",
      title: "Baseline Tradeoffs: Near-Field Blind Zone vs Far-Field Accuracy",
      category: "architecture",
      markdown:
        "Although widening stereo baseline $B$ cuts far-range uncertainty $\\sigma_z = (z^2/(fB))\\sigma_d$ linearly, it introduces two practical tradeoffs: the overlapping field of view between left and right lenses shrinks at close range (creating a near-field blind zone), and wider baselines increase occlusion mismatches around sharp foreground edges [@barfoot2017]. Manipulation wrists therefore use narrow baselines ($5\\text{–}12\\text{ cm}$) for close grasping, while outdoor mobile bases use wide baselines ($25\\text{–}55\\text{ cm}$).",
      formula: "z_{\\min} = \\frac{f B}{d_{\\max}}, \\qquad \\sigma_z(z) = \\frac{z^2}{f B}\\,\\sigma_d",
      citations: ["barfoot2017", "robot3dgs2026"]
    },
    {
      id: "dd-bridge-sensors-to-sysid",
      slideId: "bridge-sensors-to-sysid",
      title: "Why Closed-Loop Sim-to-Real Requires Coupled Perception and Dynamics",
      category: "architecture",
      markdown:
        "Sensor distortion and dynamics mismatch reinforce each other in real deployment: rolling-shutter skew and extrinsic pitch bias inject delayed or biased state estimates $\\hat{s}_t$ into the controller, while plant parameter errors $\\theta^* \\neq \\theta_{\\text{prior}}$ amplify how strongly those estimation errors excite structural resonances [@robot3dgs2026; @phystwin2025]. Closing the full sim-to-real gap therefore demands accurate sensor rendering during training paired with closed-loop system identification at test time.",
      formula: "u_t = \\pi(\\hat{s}_t), \\qquad \\hat{s}_t = s_t + \\mathbf{e}_{\\text{sensor}}, \\qquad s_{t+1} = f(s_t, u_t; \\theta^*)",
      citations: ["robot3dgs2026", "phystwin2025"]
    },
    {
      id: "dd-step-open-loop-illusion",
      slideId: "step-open-loop-illusion",
      title: "Closed-Loop Stability Margins Under Mass and Damping Shifts",
      category: "theory",
      markdown:
        "For a second-order tracking loop around $\\dot{v} = \\theta_1 u - \\theta_2 v$ with proportional-derivative gains $(k_p, k_d)$, replacing the light prior $\\theta_{1,\\text{prior}} = 1/m_{\\text{prior}}$ with a heavier true mass $m^* > m_{\\text{prior}}$ drops the effective damping ratio $\\zeta \\propto (\\theta_2 + \\theta_1 k_d) / (2\\sqrt{\\theta_1 k_p})$ whenever feedforward gains over-command acceleration. That explains why Narrow DR exhibits underdamped ringing on heavy hardware while looking flawless on one-step open-loop replay [@phystwin2025; @ross2011dagger].",
      formula: "\\ddot{e} + (\\theta_2 + \\theta_1 k_d)\\dot{e} + \\theta_1 k_p\\, e = \\text{mismatch forcing}",
      citations: ["phystwin2025", "ross2011dagger"]
    },
    {
      id: "dd-bridge-dr-to-rls",
      slideId: "bridge-dr-to-rls",
      title: "Persistent Excitation and Identifiability of Mass vs Damping",
      category: "theory",
      markdown:
        "Online RLS can uniquely separate inverse mass $\\theta_1 = 1/m$ from damping $\\theta_2 = c/m$ only when the regressor vectors $\\phi_k = [u_k, -v_k]^\\top$ span all directions of $\\mathbb{R}^2$ over time, a condition called **persistent excitation**. If a robot stands still ($u_k = 0, v_k = 0$) or cruises at strictly constant velocity, $\\sum \\phi_k \\phi_k^\\top$ becomes rank-deficient and $\\hat{\\theta}_k$ cannot distinguish mass from drag until acceleration maneuvers excite both components [@barfoot2017; @phystwin2025].",
      formula: "\\sum_{k=t}^{t+W} \\phi_k \\phi_k^\\top \\succeq \\alpha I \\succ 0 \\quad\\text{(persistent excitation)}",
      citations: ["barfoot2017", "phystwin2025"]
    },
    {
      id: "dd-step-rls-online-sysid",
      slideId: "step-rls-online-sysid",
      title: "Forgetting-Factor Tuning: Tracking Agility vs Noise Rejection",
      category: "systems",
      markdown:
        "Choosing the RLS forgetting factor $\\lambda \\in (0, 1]$ balances adaptation speed against sensor noise rejection. As $\\lambda \\to 1$, the effective averaging window $1/(1 - \\lambda)$ grows wide, smoothing measurement noise $\\nu_k$ nicely while becoming sluggish to sudden payload pickups (and risking covariance wind-up if excitation stops). Lowering $\\lambda$ (e.g., $0.92$) reacts almost immediately to parameter jumps at the cost of higher estimate variance $\\operatorname{Cov}(\\hat{\\theta}_k) \\propto (1 - \\lambda)\\sigma_\\nu^2$ [@barfoot2017; @phystwin2025].",
      formula: "K_k = \\frac{P_{k-1}\\phi_k}{\\lambda + \\phi_k^\\top P_{k-1}\\phi_k}, \\qquad \\hat{\\theta}_k = \\hat{\\theta}_{k-1} + K_k\\!\\left(y_k - \\phi_k^\\top \\hat{\\theta}_{k-1}\\right)",
      citations: ["barfoot2017", "phystwin2025"]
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
