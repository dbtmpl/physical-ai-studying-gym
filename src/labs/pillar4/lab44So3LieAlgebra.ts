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
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  eulerZyxJacobian,
  eulerZyxToMat3,
  mat3Vec,
  quatFromAxisAngle,
  quatSlerp,
  runSe3PointCloudAlignment,
  type Mat3,
  type Quat,
  type Vec3
} from "../../sim/spatialSlamReps";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export interface Lab44Sim {
  pitchDeg: number;
  lastParamPitchDeg: number;
  slerpT: number;
  lastParamSlerpT: number;
  alignIter: number;
  lastParamAlignIter: number;
  /** Cached alignment run for default target twist */
  alignment: ReturnType<typeof runSe3PointCloudAlignment>;
  /** Exact track bounds from last getHandles/draw pass so onDrag matches layout */
  trackGeom: {
    pitchX0: number;
    pitchW: number;
    slerpX0: number;
    slerpW: number;
    iterX0: number;
    iterW: number;
    leftInner?: SafeRect;
    rightInner?: SafeRect;
  };
}

function syncSimFromParams(sim: Lab44Sim, params: LabParams) {
  const pPitch = Number(params.pitchDeg ?? 35);
  if (Math.abs(pPitch - sim.lastParamPitchDeg) > 1e-4) {
    sim.pitchDeg = pPitch;
    sim.lastParamPitchDeg = pPitch;
  }
  const pT = Number(params.slerpT ?? 0.5);
  if (Math.abs(pT - sim.lastParamSlerpT) > 1e-4) {
    sim.slerpT = pT;
    sim.lastParamSlerpT = pT;
  }
  const pIter = Number(params.alignIter ?? 5);
  if (Math.abs(pIter - sim.lastParamAlignIter) > 1e-4) {
    sim.alignIter = Math.round(pIter);
    sim.lastParamAlignIter = pIter;
  }
}

function approxPanelInner(box: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const innerX = box.x + pad;
  const innerY = box.y + headerH;
  const innerW = Math.max(20, box.w - pad * 2);
  const innerH = Math.max(20, box.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: box.w,
    fullH: box.h
  };
}

function computeLeftGimbalGeom(lInner: SafeRect, showSlerp: boolean) {
  const horizontalCompact = showSlerp && lInner.h < 165 && lInner.w >= 240;
  if (horizontalCompact) {
    const leftColW = Math.round(lInner.w * 0.46);
    const topBadgeH = 20;
    const gCx = lInner.x + leftColW * 0.5;
    const availH = Math.max(28, lInner.h - topBadgeH);
    const gCy = lInner.y + topBadgeH + availH * 0.5;
    const gScale = clamp(Math.min(leftColW * 0.36, availH * 0.44), 16, 56);
    const omitPitchTrack = true;
    const slerpBoxX = lInner.x + leftColW + 6;
    const slerpBoxW = Math.max(90, lInner.w - leftColW - 8);
    const slerpBoxH = Math.max(54, lInner.h - 4);
    const slerpBoxY = lInner.y + (lInner.h - slerpBoxH) * 0.5;
    const arcR = 13;
    const diagW = arcR * 2 + 24;
    const arcCx = slerpBoxX + slerpBoxW - arcR - 13;
    const arcCy = slerpBoxY + slerpBoxH * 0.52;
    const leftAreaW = Math.max(44, slerpBoxW - diagW - 6);
    const slerpX0 = slerpBoxX + 7;
    const slerpW = Math.max(32, leftAreaW - 10);
    const slerpTrackY = slerpBoxY + slerpBoxH - 11;
    const trackX0 = lInner.x + 6;
    const trackW = Math.max(40, leftColW - 12);
    const pitchTrackY = lInner.y + lInner.h - 8;

    return {
      horizontalCompact: true,
      leftColW,
      badgeCx: gCx,
      slerpBandH: slerpBoxH,
      omitPitchTrack,
      pitchTrackH: 0,
      topBadgeH,
      availH,
      gCx,
      gCy,
      gScale,
      trackX0,
      trackW,
      pitchTrackY,
      slerpBoxX,
      slerpBoxW,
      slerpBoxY,
      slerpBoxH,
      arcR,
      arcCx,
      arcCy,
      leftAreaW,
      slerpX0,
      slerpW,
      slerpTrackY
    };
  }

  const slerpBandH = showSlerp ? (lInner.h < 220 ? 58 : 76) : 0;
  const omitPitchTrack = lInner.h < 180 && showSlerp;
  const pitchTrackH = omitPitchTrack ? 0 : 34;
  const topBadgeH = 24;
  const availH = Math.max(40, lInner.h - topBadgeH - slerpBandH - pitchTrackH);
  const gCx = lInner.cx;
  const gCy = lInner.y + topBadgeH + availH * 0.5;
  const gScale = clamp(Math.min(lInner.w * 0.28, availH * 0.44), 22, 118);

  const trackX0 = lInner.x + 6;
  const trackW = Math.max(40, lInner.w - 12);
  const pitchTrackY = lInner.y + lInner.h - slerpBandH - (showSlerp ? 18 : 10);

  const slerpBoxX = lInner.x + 2;
  const slerpBoxW = Math.max(60, lInner.w - 4);
  const slerpBoxY = lInner.y + lInner.h - slerpBandH;
  const slerpBoxH = Math.max(44, slerpBandH - 2);
  const arcR = slerpBoxH < 64 ? 14 : 20;
  const diagW = arcR * 2 + 28;
  const arcCx = slerpBoxX + slerpBoxW - arcR - 14;
  const arcCy = slerpBoxY + slerpBoxH * 0.5;

  const leftAreaW = Math.max(40, slerpBoxW - diagW - 10);
  const slerpX0 = slerpBoxX + 8;
  const slerpW = Math.max(36, leftAreaW - 12);
  const slerpTrackY = slerpBoxY + slerpBoxH - 13;

  return {
    horizontalCompact: false,
    leftColW: lInner.w,
    badgeCx: lInner.cx,
    slerpBandH,
    omitPitchTrack,
    pitchTrackH,
    topBadgeH,
    availH,
    gCx,
    gCy,
    gScale,
    trackX0,
    trackW,
    pitchTrackY,
    slerpBoxX,
    slerpBoxW,
    slerpBoxY,
    slerpBoxH,
    arcR,
    arcCx,
    arcCy,
    leftAreaW,
    slerpX0,
    slerpW,
    slerpTrackY
  };
}

function computeRightAlignGeom(rInner: SafeRect) {
  const compactR = rInner.h < 160;
  const iterBandH = compactR ? 23 : 30;
  const iterTrackY = rInner.y + rInner.h - (compactR ? 8 : 11);
  const rTrackX0 = rInner.x + 6;
  const rTrackW = Math.max(40, rInner.w - 12);
  return { iterBandH, iterTrackY, rTrackX0, rTrackW };
}

function projectIso(p: Vec3, cx: number, cy: number, scale: number): [number, number] {
  const sx = (p[0] - p[1]) * 0.866;
  const sy = (p[0] + p[1]) * 0.38 - p[2] * 0.88;
  return [cx + sx * scale, cy + sy * scale];
}

function computeSlerpState(t: number, shortestArc: boolean) {
  const q0: Quat = quatFromAxisAngle([0, 0, 1], 0.35);
  // Flip sign of q1 to put it in the antipodal hemisphere (q0 . q1 < 0)
  const q1Pos = quatFromAxisAngle([0.2, 0.9, 0.35], 1.15);
  const q1: Quat = [-q1Pos[0], -q1Pos[1], -q1Pos[2], -q1Pos[3]];
  return quatSlerp(q0, q1, clamp(t, 0, 1), shortestArc);
}

const Lab44Inspector: React.FC<LabInspectorProps<Lab44Sim>> = ({ sim, params }) => {
  syncSimFromParams(sim, params);
  const rollRad = (Number(params.rollDeg ?? 25) * Math.PI) / 180;
  const pitchRad = (sim.pitchDeg * Math.PI) / 180;
  const jac = eulerZyxJacobian(rollRad, pitchRad);
  const iter = clamp(Math.round(sim.alignIter), 0, sim.alignment.lieGnHistory.length - 1);
  const euc = sim.alignment.euclideanHistory[iter];
  const lie = sim.alignment.lieGnHistory[iter];

  const w = 280;
  const h = 142;
  const padL = 34;
  const padR = 12;
  const padT = 18;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxIter = sim.alignment.lieGnHistory.length - 1;
  const maxRms = Math.max(1.2, sim.alignment.euclideanHistory[0].rmsErr * 1.08);

  const xOf = (k: number) => padL + (k / maxIter) * plotW;
  const yOf = (err: number) => padT + plotH - clamp(err / maxRms, 0, 1) * plotH;

  const eucPts = sim.alignment.euclideanHistory
    .map((s) => `${xOf(s.iter).toFixed(1)},${yOf(s.rmsErr).toFixed(1)}`)
    .join(" ");
  const liePts = sim.alignment.lieGnHistory
    .map((s) => `${xOf(s.iter).toFixed(1)},${yOf(s.rmsErr).toFixed(1)}`)
    .join(" ");

  const gimbalLocked = Math.abs(jac.det) < 0.14;

  return React.createElement(
    "div",
    { className: "pe-inspector-body" },
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${w} ${h}`,
        style: { width: "100%", height: "auto", display: "block" }
      },
      React.createElement("rect", {
        x: padL,
        y: padT,
        width: plotW,
        height: plotH,
        rx: 4,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT + plotH * 0.5,
        x2: padL + plotW,
        y2: padT + plotH * 0.5,
        stroke: PALETTE.line,
        strokeDasharray: "3 3"
      }),
      React.createElement("polyline", {
        points: eucPts,
        fill: "none",
        stroke: PALETTE.orange,
        strokeWidth: 2,
        strokeDasharray: "4 3"
      }),
      React.createElement("polyline", {
        points: liePts,
        fill: "none",
        stroke: PALETTE.green,
        strokeWidth: 2.3
      }),
      React.createElement("line", {
        x1: xOf(iter),
        y1: padT,
        x2: xOf(iter),
        y2: padT + plotH,
        stroke: PALETTE.blue,
        strokeWidth: 1.2,
        strokeDasharray: "2 2"
      }),
      React.createElement("circle", {
        cx: xOf(iter),
        cy: yOf(euc.rmsErr),
        r: 3.3,
        fill: PALETTE.orange,
        stroke: "#ffffff",
        strokeWidth: 1.1
      }),
      React.createElement("circle", {
        cx: xOf(iter),
        cy: yOf(lie.rmsErr),
        r: 3.6,
        fill: PALETTE.green,
        stroke: "#ffffff",
        strokeWidth: 1.1
      }),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + 7, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        maxRms.toFixed(1)
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + plotH, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        "0"
      ),
      React.createElement(
        "text",
        { x: padL, y: h - 7, fontSize: 8.5, fill: PALETTE.sub },
        "iter 0"
      ),
      React.createElement(
        "text",
        { x: padL + plotW, y: h - 7, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        `iter ${maxIter}`
      ),
      React.createElement(
        "text",
        { x: padL + 6, y: padT + 11, fontSize: 8, fill: PALETTE.green, fontWeight: 600 },
        "se(3) GN vs Euclidean 3×3 GD"
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          marginTop: 8,
          padding: "7px 10px",
          borderRadius: 8,
          background: gimbalLocked ? "rgba(227,73,72,0.08)" : "rgba(42,120,214,0.08)",
          border: `1px solid ${(gimbalLocked ? PALETTE.red : PALETTE.blue) + "44"}`,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 11
        }
      },
      React.createElement(
        "span",
        { style: { fontWeight: 600, color: gimbalLocked ? PALETTE.red : PALETTE.blue } },
        gimbalLocked ? "GIMBAL LOCK (det E ≈ 0)" : `det E(φ,θ) = ${jac.det.toFixed(3)}`
      ),
      React.createElement(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
        `||RᵀR−I|| ${lie.orthoErr.toExponential(1)}`
      )
    )
  );
};

export const lab44So3LieAlgebra: LabDefinition<Lab44Sim> = {
  slug: "so3-quaternions-lie-algebra",
  code: "4.4",
  pillarId: "pillar4",
  previewKind: "gimbal",
  title: "SO(3), Quaternions & se(3) Lie Algebra",
  shortTitle: "SO(3) & Lie Algebra",
  subtitle: "Euler gimbal-lock Jacobian det E = cos θ, quaternion SLERP double-cover, Rodrigues exp, and se(3) Gauss-Newton.",
  tags: ["Physics Theory", "Robotics", "Foundational"],
  controlsSummary: "Drag Pitch θ, SLERP t, or Alignment Iter handles; toggle Shortest-Arc Hemisphere check and tune Euler angles.",
  landmarkPapers: ["sola2017", "barfoot2017", "lynch2017"],
  hasTransport: true,
  defaultParams: {
    pitchDeg: 35,
    rollDeg: 25,
    yawDeg: 40,
    shortestArc: true,
    slerpT: 0.5,
    alignIter: 5
  },
  controls: [
    {
      kind: "slider",
      key: "pitchDeg",
      label: "Pitch Angle (θ)",
      min: -90,
      max: 90,
      step: 1,
      unit: "°"
    },
    {
      kind: "slider",
      key: "rollDeg",
      label: "Roll Angle (φ)",
      min: -180,
      max: 180,
      step: 5,
      unit: "°"
    },
    {
      kind: "slider",
      key: "yawDeg",
      label: "Yaw Angle (ψ)",
      min: -180,
      max: 180,
      step: 5,
      unit: "°"
    },
    {
      kind: "toggle",
      key: "shortestArc",
      label: "SLERP Shortest-Arc (q·q'<0 Flip)",
      onLabel: "Shortest",
      offLabel: "Naive 2× Cover"
    },
    {
      kind: "slider",
      key: "slerpT",
      label: "SLERP Parameter (t)",
      min: 0,
      max: 1,
      step: 0.02,
      format: (v) => v.toFixed(2)
    },
    {
      kind: "slider",
      key: "alignIter",
      label: "Alignment Iteration (k)",
      min: 0,
      max: 12,
      step: 1
    }
  ],
  presets: [
    {
      id: "nominal-so3",
      label: "Nominal se(3) Alignment",
      description: "Off-singularity pitch with shortest-arc SLERP and crisp se(3) Gauss-Newton convergence.",
      params: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 }
    },
    {
      id: "gimbal-lock",
      label: "θ = 90° Gimbal Lock",
      description: "Pitch hits +90°, collapsing det E(φ,θ) = cos θ to 0 and aligning roll and yaw gimbals.",
      params: { pitchDeg: 90, rollDeg: 20, yawDeg: 45, shortestArc: true, slerpT: 0.5, alignIter: 5 }
    },
    {
      id: "double-cover-detour",
      label: "Quaternion Double-Cover Detour",
      description: "Disabling the q₀·q₁ < 0 flip sends SLERP around the long >200° arc on S³.",
      params: { pitchDeg: 28, rollDeg: 15, yawDeg: -30, shortestArc: false, slerpT: 0.48, alignIter: 2 }
    }
  ],
  introPages: [
    {
      id: "intro-1-why-rotations",
      kicker: "3D Rotation Geometry",
      title: "Why 3D Orientations Do Not Behave Like Flat Numbers",
      body: "Keeping a drone camera level, steering a robot wrist into a socket, pointing a spacecraft star tracker, and tumbling boxes in a 3D physics engine all depend on rotating rigid objects cleanly. Try a quick desk test with your phone held flat: pitch 90° forward then roll 90° right, then reset and reverse the order (roll right first, pitch forward second). You land in two completely different orientations, meaning 3D rotations are **non-commutative** (order matters). Valid rigid rotations form **`SO(3)`**, the curved family of `3×3` matrices `R` that preserve lengths and right angles (`RᵀR = I`, `det R = +1`).",
      callout: "On screen now is one 3D orientation frame carried inside three nested hinge rings.",
      presetPatch: {
        pitchDeg: 0,
        rollDeg: 0,
        yawDeg: 0,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 5
      },
      visibleLayers: ["gimbal"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-euler-gimbals",
      kicker: "Euler Angles",
      title: "Nested Gimbal Rings and Intrinsic ZYX Order",
      body: "To turn an object in 3D, engineers naturally start with three intuitive **Euler angles**: **yaw `ψ`** (the outer blue ring turning left or right), **pitch `θ`** (the middle amber ring tipping the nose up or down), and **roll `φ`** (the inner green ring banking the wings). Think of the rings as mechanical hinges mounted inside one another like a camera stabilizer. Turning the outer blue yaw ring carries the amber pitch hinge along with it, and tilting pitch carries the green roll hinge. Applying yaw, then pitch, then roll around each moved ring is called **intrinsic `ZYX`** order.",
      callout: "Blue yaw carries amber pitch, which carries green roll and the red-green-blue body axes.",
      presetPatch: {
        pitchDeg: 25,
        rollDeg: 20,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 5
      },
      visibleLayers: ["gimbal"],
      focusHandles: [],
      hudIndices: [0, 5],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-gimbal-lock",
      kicker: "Coordinate Singularity",
      title: "Pitch ±90° Gimbal Lock: Mechanical Collapse and Software Failure",
      body: "Tilt the middle amber pitch ring straight up toward `θ = +90°`, and watch the inner green roll ring swing until it lies flat against the outer blue yaw ring. Both rings now spin the body axes around the exact same vertical line, so turning roll and turning yaw produce the same motion and one steering axis vanishes (**gimbal lock**). A real drone or wrist never physically jams in 3D space, yet its control software does: gyroscopes measure body spin `ω_b`, and converting `ω_b` into angle speeds requires inverting the **Euler-rate Jacobian `E`**. Because `det E = cos θ`, hitting `θ = ±90°` forces software to divide by zero (`κ(E) -> ∞`).",
      callout: "Gimbal lock is a coordinate singularity in software (det E = cos 90° = 0), not a physical jam.",
      presetPatch: {
        pitchDeg: 88,
        rollDeg: 20,
        yawDeg: 45,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 5
      },
      visibleLayers: ["gimbal"],
      focusHandles: [],
      hudIndices: [0, 5],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-4-quaternions-double-cover",
      kicker: "Unit Quaternions",
      title: "Why Four Numbers With Half-Angles Eliminate Poles",
      body: "Just as longitude and latitude pinch at Earth's North Pole (2 numbers on a sphere), 3 Euler angles pinch at `θ = ±90°`. Robotics removes poles by storing orientations as **unit quaternions**: four numbers `q = (cos(α/2), sin(α/2) n̂)` with length `||q|| = 1` on the 4D unit sphere **`S³`**, where `n̂` is the spin axis and `α` is the turn angle. Using the half-angle `α/2` creates one signature twist: spinning a full `360°` returns the body to the same physical pose, yet adds `180°` to `α/2`, flipping every sign to **`−q`**. Because `q` and `−q` represent the exact same 3D orientation, quaternions form a **2-to-1 double cover**.",
      callout: "Adding a 4th coordinate on S³ removes gimbal lock while pairing every pose with opposite signs q and −q.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.25,
        alignIter: 5
      },
      visibleLayers: ["gimbal", "slerp"],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.50, ny: 0.56 }
    },
    {
      id: "intro-5-slerp-geodesic",
      kicker: "Quaternion Geodesics",
      title: "Constant-Speed SLERP and the Opposite-Sign Detour",
      body: "When a robot wrist or camera transitions smoothly from start pose `q₀` to goal pose `q₁`, **SLERP** (Spherical Linear Interpolation) moves at constant angular speed along a **geodesic**, the shortest curved route across `S³` (like a great-circle flight path over Earth). Look at the `S³` cross-section circle inside the bottom box: `q₁` and `−q₁` sit on opposite sides of the sphere for the exact same goal orientation. When the dot product `q₀ · q₁ < 0`, naive SLERP follows the orange long arc around the back side (`>180°` whipping). Negating `q₁ -> −q₁` snaps onto the direct purple `<180°` geodesic.",
      callout: "Watch the S³ circle: orange traces the >180° detour around the sphere, while purple takes the direct arc.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: false,
        slerpT: 0.45,
        alignIter: 5
      },
      visibleLayers: ["gimbal", "slerp"],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.56 }
    },
    {
      id: "intro-6-alignment-shear",
      kicker: "Pose Alignment",
      title: "Matching 6 Landmark Corners: Why Flat Matrix GD Shears",
      body: "Now switch to a second 3D problem: a camera or scanner tracks 6 known corners on a rigid box (the dashed gray target wireframe) and must solve for the best rigid 3D pose `(R, t)` in **`SE(3)`** (rotation plus position shift). We score mismatch with **RMS error** (average corner gap in meters). If flat gradient descent treats the `3×3` matrix `R` as 9 independent numbers (`R⁹`), subtracting a flat update violates `RᵀR = I` (measured by `||MᵀM − I|| > 0`). That off-manifold drift visibly **shears and squashes the orange wireframe** like rubber.",
      callout: "Nonzero ||MᵀM − I|| means the orange matrix left SO(3) and distorted a rigid solid.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 1
      },
      visibleLayers: ["align"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-7-se3-rodrigues",
      kicker: "Lie-Algebra Updates",
      title: "6-DoF Tangent Twists se(3) and Rodrigues' Exponential Map",
      body: "Instead of editing 9 constrained matrix entries directly, Lie-algebra optimization describes a small rigid nudge as 6 unconstrained numbers `δξ`: 3 small spin angles `φ` plus 3 small shifts `ρ`, called a **twist** in the flat **tangent space `se(3)`**. **Rodrigues' exponential map `exp(δξ^)`** (where `^` / `[φ]_×` packs 3 angles into a skew-symmetric cross-product matrix, using a **Taylor series** near `θ -> 0` so `sin θ / θ` never divides by zero) wraps that nudge cleanly back onto `SE(3)`. Multiplying `T <- exp(δξ^) T` lets **Gauss-Newton** snap the green wireframe onto the target in ~5 steps with `||RᵀR − I|| ≈ 10⁻¹³`.",
      callout: "Green se(3) Gauss-Newton converges in ~5 rigid steps while preserving machine-precision orthogonality.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 4
      },
      visibleLayers: ["align"],
      focusHandles: [],
      hudIndices: [2, 3, 4],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
    }
  ],
  steps: [
    {
      id: "euler-gimbal-lock",
      title: "ZYX Euler Gimbal Lock (det E = cos θ)",
      body: "We begin with **intrinsic `ZYX` Euler angles**, drawn as three nested rings turning around each moved hinge: outer blue yaw (`ψ`), middle amber pitch (`θ`), and inner green roll (`φ`). Gyroscopes measure body spin `ω_b`, and software converts `ω_b` into angle speeds by inverting the **Euler-rate Jacobian `E`**, whose determinant is **`det E = cos θ`**. A real 3D object never physically jams, yet at `θ = ±90°` roll folds onto yaw and `cos θ -> 0` causes software angle rates to blow up. Drag **Pitch Angle (θ)** past `85°` to trigger this coordinate singularity.",
      tryPrompt:
        "Push **Pitch Angle (θ)** to `≥ 85°` (via slider or canvas handle) until the rings lock and `det E → 0`.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 20,
        yawDeg: 45,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 5
      },
      visibleControls: ["pitchDeg", "rollDeg", "yawDeg"],
      visibleLayers: ["gimbal"],
      focusHandles: ["gimbalPitch"],
      hudIndices: [0, 5],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.16, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Push Pitch Angle (θ) to ≥ 85° to collapse det E toward zero",
        check: (sim, params) => {
          syncSimFromParams(sim, params);
          return Math.abs(sim.pitchDeg) >= 85;
        },
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          const jac = eulerZyxJacobian(
            (Number(params.rollDeg ?? 20) * Math.PI) / 180,
            (sim.pitchDeg * Math.PI) / 180
          );
          return `θ = ${sim.pitchDeg.toFixed(0)}° (target ≥ 85°) · det E = ${jac.det.toFixed(3)}`;
        },
        insight:
          "At θ = ±90°, the Euler-rate Jacobian loses rank so roll and yaw spin about the same world axis."
      },
      takeaway:
        "Euler angles suffer gimbal lock at θ = ±90° where det E = cos θ collapses to zero.",
      whyExplanation:
        "Pushing pitch past 85 degrees tilted the inner green roll ring flat onto the outer blue yaw ring, collapsing det E = cos θ toward zero. While the physical drone never mechanically jams, flight software trying to invert E divides by cos θ ≈ 0, causing condition number κ(E) and commanded angle speeds to blow up.",
      formalization: {
        label: "ZYX Euler-Rate Jacobian",
        formula:
          "\\boldsymbol{\\omega}_b = E(\\phi,\\theta)\\begin{bmatrix}\\dot{\\phi}\\\\\\dot{\\theta}\\\\\\dot{\\psi}\\end{bmatrix}, \\qquad \\det E(\\phi,\\theta) = \\cos\\theta",
        note: "Inverting $E$ scales yaw and roll rates by $\\sec\\theta$, driving condition number $\\kappa(E) \\to \\infty$ at $\\theta = \\pm 90^\\circ$ [@lynch2017].",
        citations: ["lynch2017"]
      }
    },
    {
      id: "quaternion-slerp",
      title: "Quaternion Double-Cover & Shortest-Arc SLERP",
      bridgePages: [
        {
          id: "bridge-euler-to-quat-1",
          kicker: "Concept Bridge (1 of 2)",
          title: "Why 4 Numbers With Half-Angles Remove Gimbal Lock",
          body: "Step 1 showed 3 Euler angles pinching at θ = ±90° because software must invert det E = cos θ. Lifting orientation onto a 4D unit quaternion q = (cos(α/2), sin(α/2) n̂) on the hypersphere S³ (mathematically the group SU(2)) eliminates every pole singularity. Because rotating by +360° shifts the half-angle α/2 by 180°, opposite pairs q and −q always encode the exact same 3D orientation (a 2-to-1 double cover).",
          callout: "Every 3D pose corresponds to two antipodal twin points q and −q on the 4D sphere S³.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.25, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp"],
          focusHandles: [],
          hudIndices: [1, 0],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.56 }
        },
        {
          id: "bridge-quat-to-slerp",
          kicker: "Concept Bridge (2 of 2)",
          title: "Constant-Speed SLERP and the Hemisphere Sign Check",
          body: "Spherical Linear Interpolation (SLERP) moves a robot wrist at constant angular speed along a great-circle geodesic across S³ from q₀ to goal q₁. If q₀ · q₁ < 0, the dot product warns that q₁ sits in the far hemisphere, so naive SLERP follows the orange >180° detour around the back of the sphere shown on the bottom-right diagram. Flipping q₁ to −q₁ leaves the physical goal untouched while snapping onto the short purple arc.",
          callout: "Always check q₀ · q₁ < 0 before interpolating so SLERP takes the direct <180° geodesic.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp"],
          focusHandles: [],
          hudIndices: [1, 0],
          autoPlay: true,
          camera: { scale: 1.12, nx: 0.50, ny: 0.56 }
        }
      ],
      body: "To escape Euler gimbal lock, robotics stores orientations as **unit quaternions** `q = (cos(α/2), sin(α/2) n̂)` (`||q|| = 1`) on the 4D unit sphere **`S³`** (`n̂` spin axis, `α` turn angle). Because half-angle `α/2` shifts by `180°` after a full `360°` turn, opposite antipodal points **`q` and `−q`** represent the exact same 3D pose (a **2-to-1 double cover**). When dot product `q₀ · q₁ < 0`, naive **`SLERP`** (Spherical Linear Interpolation) spins the orange `>180°` long arc. Toggle **SLERP Shortest-Arc** on to negate `q₁` and snap onto the direct purple `<180°` geodesic.",
      tryPrompt:
        "Toggle **SLERP Shortest-Arc** to **Shortest** and scrub **SLERP Parameter (t)** to inspect the short purple geodesic.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: false,
        slerpT: 0.45,
        alignIter: 5
      },
      visibleControls: ["shortestArc", "slerpT"],
      visibleLayers: ["gimbal", "slerp"],
      focusHandles: ["slerpT", "gimbalPitch"],
      hudIndices: [1, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.56 },
      goal: {
        prompt: "Enable SLERP Shortest-Arc to eliminate the >180° double-cover detour",
        check: (_sim, params) => Boolean(params.shortestArc),
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          const s = computeSlerpState(sim.slerpT, Boolean(params.shortestArc));
          return `SLERP Arc = ${s.pathAngleDeg.toFixed(0)}° (${params.shortestArc ? "Shortest Geodesic ✓" : "Long >180° Detour"})`;
        },
        insight:
          "Negating q₁ whenever q₀ · q₁ < 0 maps the endpoint into the same hemisphere before spherical interpolation."
      },
      takeaway:
        "Unit quaternions double-cover SO(3), requiring a sign flip when q₀ · q₁ < 0 to ensure shortest-arc SLERP.",
      whyExplanation:
        "Turning on shortest-arc checking flipped the antipodal quaternion sign so spherical interpolation followed the direct purple geodesic on S³ instead of spinning more than 180 degrees around the back side. Smooth robot motion planning relies on this hemisphere check so joints never whip backward unexpectedly.",
      formalization: {
        label: "SU(2) Double Cover & SLERP Geodesic",
        formula:
          "R(\\mathbf{q}) = R(-\\mathbf{q}), \\qquad \\mathbf{q}(t) = \\frac{\\sin((1-t)\\Omega)}{\\sin\\Omega}\\mathbf{q}_0 + \\frac{\\sin(t\\Omega)}{\\sin\\Omega}\\mathbf{q}_1",
        note: "Enforcing $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 \\ge 0$ guarantees $\\Omega \\le \\pi/2$ and a constant-speed geodesic under $180^\\circ$ [@sola2017].",
        citations: ["sola2017"]
      }
    },
    {
      id: "se3-gauss-newton",
      title: "6-Pt Alignment: Euclidean Shear vs se(3) GN",
      bridgePages: [
        {
          id: "bridge-slerp-to-lie",
          kicker: "Concept Bridge",
          title: "From Two-Pose Interpolation to Iterative 3D Alignment",
          body: "SLERP blends between two known orientations, whereas aligning a camera or LiDAR scan onto 6 noisy 3D landmark points requires iterative optimization over SE(3). Flat Euclidean gradient descent updates the 3×3 rotation matrix with additive steps M − η∇L, breaking orthogonality (RᵀR ≠ I) unless you run an expensive SVD projection cleanup after every step. Instead, damped Gauss-Newton solves (JᵀJ + λI)δξ = −Jᵀe for a tiny 6-DoF twist step δξ in tangent space se(3) and wraps it rigidly via T ← exp(δξ^) T.",
          callout: "Watch orthogonality error ||MᵀM − I|| grow on the orange Euclidean wireframe while green se(3) stays near 10⁻¹³.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 1 },
          visibleLayers: ["align"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "Beyond blending two poses, aligning a 6-corner box onto the dashed gray target demands iterative optimization over rigid poses **`SE(3)`**. Flat **`R⁹` gradient descent** treats a `3×3` rotation matrix as nine loose numbers; additive steps leave `SO(3)` (`||MᵀM − I|| > 0`) and visibly shear the orange wireframe like rubber. By contrast, **`se(3)` Lie-algebra Gauss-Newton** solves for a minimal 6-number tangent twist `δξ` and wraps it rigidly via `exp(δξ^) T`. Step **Alignment Iteration (k)** to `>= 5` to watch the green wireframe converge with zero shear.",
      tryPrompt:
        "Step **Alignment Iteration (k)** from `0` to `≥ 5`, compare the orange sheared wireframe vs green rigid fit, and answer the Concept Check.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 0
      },
      visibleControls: ["alignIter"],
      visibleLayers: ["align"],
      focusHandles: ["alignIter"],
      hudIndices: [2, 3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.16, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Step Alignment Iteration (k) from 0 to ≥ 5 to converge se(3) Gauss-Newton",
        check: (sim, params) => {
          syncSimFromParams(sim, params);
          return sim.alignIter >= 5;
        },
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          const lie = sim.alignment.lieGnHistory[clamp(sim.alignIter, 0, 12)];
          return `k = ${sim.alignIter} / 5 · se(3) RMS = ${lie.rmsErr.toFixed(3)} m`;
        },
        insight:
          "Each multiplicative update exp(δξ^) T stays on SE(3) with machine-precision orthogonality ||RᵀR−I|| < 10⁻¹³."
      },
      microCheck: {
        question:
          "Why does Euclidean gradient descent in 9-number matrix space (R⁹) visibly shear the 6-point wireframe?",
        options: [
          "Because R⁹ is a flat space where additive steps leave the curved SO(3) manifold (RᵀR ≠ I).",
          "Because Rodrigues' exponential formula divides by zero at iteration k = 5.",
          "Because ZYX Euler yaw is locked permanently at 40°.",
          "Because translation vectors change the determinant of rigid rotations."
        ],
        correctIndex: 0,
        hint: "Check the orange pill metric ||MᵀM−I|| on the panel: what does nonzero ||MᵀM−I|| mean geometrically for a rotation matrix?",
        explanation:
          "Additive updates $M_{k+1} = M_k - \\eta\\nabla L$ leave the orthogonal manifold $SO(3)$, introducing scaling and shear, whereas $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge)T_k$ stays strictly rigid [@barfoot2017]."
      },
      takeaway:
        "Left-perturbation Gauss-Newton on se(3) preserves exact orthogonality while converging in ~5 iterations without SVD projection.",
      whyExplanation:
        "Stepping through the alignment iterations solved the 6-point registration problem using tangent-space twists, keeping the green wireframe strictly rigid while converging in five steps. By contrast, flat Euclidean updates leave the rotation manifold and visibly shear the object.",
      formalization: {
        label: "Rodrigues Exp & se(3) Gauss-Newton",
        formula:
          "\\exp([\\boldsymbol{\\phi}]_\\times) = I + \\frac{\\sin\\theta}{\\theta}[\\boldsymbol{\\phi}]_\\times + \\frac{1-\\cos\\theta}{\\theta^2}[\\boldsymbol{\\phi}]_\\times^2, \\qquad T_{k+1} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge)\\,T_k",
        note: "Solving $(J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}$ with Taylor series as $\\theta \\to 0$ keeps $\\|R^\\top R - I\\|_F < 10^{-13}$ [@barfoot2017; @sola2017].",
        citations: ["barfoot2017", "sola2017"]
      }
    },
    {
      id: "so3-synthesis",
      title: "Full Lie-Group Kinematics Synthesis",
      bridgePages: [
        {
          id: "bridge-lie-to-synthesis",
          kicker: "Concept Bridge",
          title: "Putting All Three Representations Inside One Robotics Stack",
          body: "In real SLAM, drones, and robot arms, these three views form one cohesive pipeline. Euler angles stay only as human-facing readouts, because unit quaternions store global orientation without poles, SLERP blends smooth trajectories between waypoints, and se(3) tangent twists optimize sensor alignments with zero shear. Putting both panels side by side shows why each representation owns its job.",
          callout: "Even when the left Euler gimbal locks at θ ≥ 85°, SLERP and se(3) optimization stay completely smooth.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp", "align"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Combine all three tools inside one live robotics stack. Driving middle pitch `θ >= 85°` collapses only the Euler-angle readout (`det E -> 0`), demonstrating gimbal-lock immunity in manifold math. Meanwhile, keeping **Shortest-Arc SLERP** active (`q₀ · q₁ >= 0`) locks onto the constant-speed purple `<180°` geodesic on `S³`, and converged **`se(3)` Gauss-Newton (`k >= 5`)** maintains rigid orthogonal alignment (`||RᵀR − I|| ≈ 10⁻¹³`) with zero shearing. Push **Pitch Angle (θ)** past `85°` while keeping both active.",
      tryPrompt:
        "Drive **Pitch Angle (θ)** into gimbal lock (`≥ 85°`) while keeping **Shortest-Arc SLERP** active and **k ≥ 5**.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 5
      },
      visibleControls: ["pitchDeg", "shortestArc", "alignIter"],
      visibleLayers: ["gimbal", "slerp", "align"],
      focusHandles: ["gimbalPitch", "slerpT", "alignIter"],
      hudIndices: [0, 1, 2, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Push Pitch θ ≥ 85° while keeping Shortest-Arc SLERP active and Alignment k ≥ 5",
        check: (sim, params) => {
          syncSimFromParams(sim, params);
          return Math.abs(sim.pitchDeg) >= 85 && Boolean(params.shortestArc) && sim.alignIter >= 5;
        },
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          return `θ = ${sim.pitchDeg.toFixed(0)}°/85° · Shortest: ${params.shortestArc ? "Yes" : "No"} · k = ${sim.alignIter}/5`;
        },
        insight:
          "While Euler coordinates collapse at θ = ±90°, quaternions and se(3) exponential maps stay globally smooth and orthogonal."
      },
      takeaway:
        "Robotics stacks avoid Euler singularities by using unit quaternions for interpolation and se(3) Lie algebra for optimization.",
      whyExplanation:
        "Driving the Euler gimbals into lock while quaternion interpolation and tangent-space alignment stayed completely smooth shows why modern SLAM and manipulation pipelines separate global manifold state from local tangent updates. This architecture guarantees singularity-free tracking and exact rigid-body geometry.",
      formalization: {
        label: "Manifold-Safe State Estimation & Control",
        formula:
          "SE(3) \\ni T = \\begin{bmatrix} R & \\mathbf{t} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}, \\qquad \\delta\\mathbf{x} \\in \\mathfrak{se}(3) \\cong \\mathbb{R}^6",
        note: "Separating global manifold state ($SO(3)/S^3$) from minimal 6-DoF tangent updates ($\\mathfrak{se}(3)$) powers modern SLAM and trajectory optimization [@sola2017; @barfoot2017].",
        citations: ["sola2017", "barfoot2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab44-q1",
      kicker: "Concept Check",
      title: "Cause of ZYX Euler Gimbal Lock",
      question:
        "What happens physically and algebraically to an intrinsic ZYX Euler gimbal system when middle pitch θ reaches ±90°?",
      options: [
        "All three rings shrink to zero radius simultaneously.",
        "The inner roll and outer yaw axes align onto the same world axis, collapsing det E = cos θ to zero.",
        "Unit quaternion norm jumps from 1 to infinity.",
        "Rodrigues' map turns rotations into pure translations."
      ],
      correctIndex: 1,
      hint: "Evaluate det E(φ, θ) = cos θ at θ = 90° and picture the inner and outer rings.",
      explanation:
        "At pitch ±90°, yaw and roll become collinear so two parameters spin the same axis, making E singular and losing one independent rate axis.",
      presetPatch: { pitchDeg: 88, rollDeg: 20, yawDeg: 45, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["gimbal"],
      camera: { scale: 1.16, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q2",
      kicker: "Concept Check",
      title: "Quaternion Double-Cover Antipodal Pairs",
      question:
        "If two unit quaternions satisfy q₁ = −q₀ on the 4D hypersphere S³, how do their 3D rotation matrices R(q₀) and R(q₁) compare?",
      options: [
        "They are 180° opposite rotations facing backward.",
        "R(q₁) is the transpose inverse of R(q₀).",
        "They represent the exact same physical 3D orientation (double cover of SO(3)).",
        "R(q₁) doubles all edge lengths of a rigid body."
      ],
      correctIndex: 2,
      hint: "Recall the identity R(q) = R(−q).",
      explanation:
        "Quaternions map 2-to-1 onto SO(3), so q and −q encode the exact same physical rotation; checking q₀ · q₁ >= 0 prevents long >180° SLERP detours.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["gimbal", "slerp"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.56 }
    },
    {
      id: "lab44-q3",
      kicker: "Concept Check",
      title: "Why Multiplicative se(3) Steps Stay Rigid",
      question:
        "Why does updating pose via T_{k+1} = exp(δξ^) T_k avoid shearing the 3D wireframe across Gauss-Newton iterations?",
      options: [
        "It replaces the 3D wireframe with a 2D pinhole image.",
        "It resets the rotation matrix to the identity matrix after every step.",
        "It solves a 9D Euclidean step and divides by the largest entry.",
        "The exponential map sends every tangent twist δξ directly onto the curved SE(3) manifold, keeping R orthogonal (RᵀR = I)."
      ],
      correctIndex: 3,
      hint: "Compare additive matrix updates M - η∇L against multiplicative exp(δξ^) T.",
      explanation:
        "Rodrigues' exponential map guarantees every step stays inside SO(3)/SE(3), preserving distances and right angles to machine precision.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["align"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q4",
      kicker: "Concept Check",
      title: "Minimal Degrees of Freedom of se(3)",
      question:
        "How many independent parameters make up a local 3D rigid-body twist update δξ in the Lie algebra se(3)?",
      options: [
        "6 parameters: 3 rotational axis-angle components plus 3 translational components.",
        "12 parameters: every entry of the top 3x4 pose matrix.",
        "9 parameters: all entries of the 3x3 rotation matrix.",
        "4 parameters: one unit quaternion scalar and vector."
      ],
      correctIndex: 0,
      hint: "Count the independent rigid motions of a free body in 3D space (roll/pitch/yaw + x/y/z).",
      explanation:
        "SE(3) is a 6-dimensional manifold, so its tangent algebra se(3) uses exactly 6 unconstrained coordinates without redundant orthogonality penalties.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 3 },
      visibleLayers: ["align"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q5",
      kicker: "Concept Check",
      title: "Choosing Quaternion Sign Before SLERP",
      question:
        "Before interpolating between q₀ and q₁ with SLERP, you compute dot product q₀ · q₁ = −0.65. What should you do next?",
      options: [
        "Discard SLERP and switch to ZYX Euler angles at θ = 90°.",
        "Replace q₁ with −q₁ so the dot product becomes +0.65 and interpolation follows the shortest geodesic arc.",
        "Scale q₁ by 10 so the dot product increases.",
        "Average q₀ + q₁ without normalizing."
      ],
      correctIndex: 1,
      hint: "Remember q₁ and −q₁ represent the exact same physical orientation in opposite hemispheres of S³.",
      explanation:
        "Negating q₁ flips it into the same hemisphere as q₀ without changing its physical orientation, forcing Ω <= π/2 and eliminating >180° spinning.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
      visibleLayers: ["gimbal", "slerp"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.56 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-euler-jacobian",
      title: "Exact ZYX Euler-Rate Jacobian & Gimbal Singularity",
      category: "theory",
      markdown: "Accumulating intrinsic ZYX angular velocities into the body frame yields $\\boldsymbol{\\omega}_b = E(\\phi,\\theta)[\\dot{\\phi},\\dot{\\theta},\\dot{\\psi}]^\\top$. Because $\\det E(\\phi,\\theta) = \\cos\\theta$, inverting $E$ scales yaw/roll rates by $\\sec\\theta$ and diverges at $\\theta = \\pm 90^\\circ$ [@lynch2017].",
      formula: "E(\\phi,\\theta) = \\begin{bmatrix} 1 & 0 & -\\sin\\theta \\\\ 0 & \\cos\\phi & \\sin\\phi\\cos\\theta \\\\ 0 & -\\sin\\phi & \\cos\\phi\\cos\\theta \\end{bmatrix}, \\quad \\det E = \\cos\\theta",
      citations: ["lynch2017"]
    },
    {
      id: "dd-quat-slerp",
      title: "Rodrigues Map & Double-Cover Quaternion SLERP",
      category: "architecture",
      markdown: "Mapping $\\mathfrak{so}(3) \\to SO(3)$ via Rodrigues' formula avoids singularities while preserving $R^\\top R = I$ and $\\det R = +1$ [@sola2017]. On $S^3$, SLERP interpolates constant-angular-velocity geodesics after enforcing $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 \\ge 0$ to select the shortest hemisphere.",
      formula: "\\exp([\\boldsymbol{\\phi}]_\\times) = I + \\frac{\\sin\\theta}{\\theta}[\\boldsymbol{\\phi}]_\\times + \\frac{1-\\cos\\theta}{\\theta^2}[\\boldsymbol{\\phi}]_\\times^2, \\quad \\mathbf{q}(t) = \\frac{\\sin((1-t)\\Omega)}{\\sin\\Omega}\\mathbf{q}_0 + \\frac{\\sin(t\\Omega)}{\\sin\\Omega}\\mathbf{q}_1",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-se3-gn",
      title: "se(3) Left-Perturbation Gauss-Newton on Point Clouds",
      category: "systems",
      markdown: "Applying a left twist perturbation $T \\leftarrow \\exp(\\delta\\boldsymbol{\\xi}^\\wedge)T$ linearizes $\\mathbf{e}_i = R\\mathbf{p}_i + \\mathbf{t} - \\mathbf{q}_i$ with exact $3\\times 6$ Jacobian $J_i = [I_3,\\,-[\\hat{\\mathbf{q}}_i]_\\times]$. Solving $(J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}$ stays strictly on $SE(3)$ without SVD projection [@barfoot2017].",
      formula: "T_{k+1} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge)\\,T_k, \\qquad J_i = \\begin{bmatrix} I_3 & -[R_k\\mathbf{p}_i + \\mathbf{t}_k]_\\times \\end{bmatrix}",
      citations: ["barfoot2017", "sola2017"]
    }
  ],
  initSim: (params): Lab44Sim => ({
    pitchDeg: Number(params.pitchDeg ?? 35),
    lastParamPitchDeg: Number(params.pitchDeg ?? 35),
    slerpT: Number(params.slerpT ?? 0.5),
    lastParamSlerpT: Number(params.slerpT ?? 0.5),
    alignIter: Math.round(Number(params.alignIter ?? 5)),
    lastParamAlignIter: Number(params.alignIter ?? 5),
    alignment: runSe3PointCloudAlignment({ iterations: 12 }),
    trackGeom: {
      pitchX0: 30,
      pitchW: 200,
      slerpX0: 36,
      slerpW: 188,
      iterX0: 30,
      iterW: 200
    }
  }),
  resetSim: (sim, params) => {
    sim.pitchDeg = Number(params.pitchDeg ?? 35);
    sim.lastParamPitchDeg = sim.pitchDeg;
    sim.slerpT = Number(params.slerpT ?? 0.5);
    sim.lastParamSlerpT = sim.slerpT;
    sim.alignIter = Math.round(Number(params.alignIter ?? 5));
    sim.lastParamAlignIter = sim.alignIter;
  },
  stepSim: (sim, dt, params) => {
    syncSimFromParams(sim, params);
    if (dt <= 0) return;
    sim.slerpT += dt * 0.35;
    if (sim.slerpT > 1) sim.slerpT = 0;
  },
  getHud: (sim, params): HudMetric[] => {
    syncSimFromParams(sim, params);
    const rollRad = (Number(params.rollDeg ?? 25) * Math.PI) / 180;
    const pitchRad = (sim.pitchDeg * Math.PI) / 180;
    const jac = eulerZyxJacobian(rollRad, pitchRad);
    const slerp = computeSlerpState(sim.slerpT, Boolean(params.shortestArc ?? true));
    const iter = clamp(Math.round(sim.alignIter), 0, sim.alignment.lieGnHistory.length - 1);
    const lie = sim.alignment.lieGnHistory[iter];
    const euc = sim.alignment.euclideanHistory[iter];
    return [
      {
        label: "det E(φ,θ)",
        value: jac.det.toFixed(3),
        tone: Math.abs(jac.det) < 0.14 ? "red" : "blue"
      },
      {
        label: "SLERP Arc",
        value: slerp.pathAngleDeg.toFixed(0),
        unit: "°",
        tone: slerp.pathAngleDeg > 180 ? "orange" : "purple"
      },
      {
        label: "se(3) RMS",
        value: lie.rmsErr.toFixed(3),
        unit: "m",
        tone: lie.rmsErr < 0.05 ? "green" : "blue"
      },
      {
        label: "Euc ||MᵀM−I||",
        value: euc.orthoErr.toFixed(3),
        tone: euc.orthoErr > 0.1 ? "red" : "amber"
      },
      {
        label: "se(3) ||RᵀR−I||",
        value: lie.orthoErr.toExponential(1),
        tone: "green"
      },
      {
        label: "Cond κ(E)",
        value: jac.condNumber > 99 ? ">99" : jac.condNumber.toFixed(1),
        tone: Math.abs(jac.det) < 0.14 ? "red" : "blue"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    syncSimFromParams(state.sim, state.params);
    const showGimbal = hasLayer(state, "gimbal");
    const showSlerp = hasLayer(state, "slerp");
    const showAlign = hasLayer(state, "align");
    const { left, right } = computeResponsiveTwoPanels(safe, showGimbal, showAlign, {
      leftFrac: 0.5,
      topFrac: 0.5,
      minSideBySideW: 580
    });

    const lInner = state.sim.trackGeom.leftInner &&
      Math.abs(state.sim.trackGeom.leftInner.fullW - left.w) < 2 &&
      Math.abs(state.sim.trackGeom.leftInner.fullH - left.h) < 2
      ? state.sim.trackGeom.leftInner
      : approxPanelInner(left);
    const rInner = state.sim.trackGeom.rightInner &&
      Math.abs(state.sim.trackGeom.rightInner.fullW - right.w) < 2 &&
      Math.abs(state.sim.trackGeom.rightInner.fullH - right.h) < 2
      ? state.sim.trackGeom.rightInner
      : approxPanelInner(right);

    const lGeom = computeLeftGimbalGeom(lInner, showSlerp);
    const rGeom = computeRightAlignGeom(rInner);

    const pitchFrac = (state.sim.pitchDeg + 90) / 180;
    const slerpX = lGeom.slerpX0 + clamp(state.sim.slerpT, 0, 1) * lGeom.slerpW;
    const iterFrac = clamp(state.sim.alignIter, 0, 12) / 12;

    state.sim.trackGeom.pitchX0 = lGeom.trackX0;
    state.sim.trackGeom.pitchW = lGeom.trackW;
    state.sim.trackGeom.slerpX0 = lGeom.slerpX0;
    state.sim.trackGeom.slerpW = lGeom.slerpW;
    state.sim.trackGeom.iterX0 = rGeom.rTrackX0;
    state.sim.trackGeom.iterW = rGeom.rTrackW;

    const candidates: DragHandle[] = [];
    if (showGimbal && !lGeom.omitPitchTrack) {
      candidates.push({
        id: "gimbalPitch",
        x: lGeom.trackX0 + clamp(pitchFrac, 0, 1) * lGeom.trackW,
        y: lGeom.pitchTrackY,
        radius: 8,
        label: `θ=${state.sim.pitchDeg.toFixed(0)}°`
      });
    }
    if (showGimbal && showSlerp) {
      candidates.push({
        id: "slerpT",
        x: slerpX,
        y: lGeom.slerpTrackY,
        radius: 8,
        label: `t=${state.sim.slerpT.toFixed(2)}`
      });
    }
    if (showAlign) {
      candidates.push({
        id: "alignIter",
        x: rGeom.rTrackX0 + iterFrac * rGeom.rTrackW,
        y: rGeom.iterTrackY,
        radius: 8,
        label: `k=${Math.round(state.sim.alignIter)}/12`
      });
    }
    return candidates.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const g = sim.trackGeom;
    if (handleId === "gimbalPitch") {
      const frac = clamp((ctx.x - g.pitchX0) / Math.max(40, g.pitchW), 0, 1);
      sim.pitchDeg = Math.round(-90 + frac * 180);
    } else if (handleId === "slerpT") {
      sim.slerpT = clamp((ctx.x - g.slerpX0) / Math.max(36, g.slerpW), 0, 1);
    } else if (handleId === "alignIter") {
      const frac = clamp((ctx.x - g.iterX0) / Math.max(40, g.iterW), 0, 1);
      sim.alignIter = Math.round(frac * 12);
    }
  },
  draw: (ctx, safe, state) => {
    syncSimFromParams(state.sim, state.params);
    const showGimbal = hasLayer(state, "gimbal");
    const showSlerp = hasLayer(state, "slerp");
    const showAlign = hasLayer(state, "align");
    const { left, right } = computeResponsiveTwoPanels(safe, showGimbal, showAlign, {
      leftFrac: 0.5,
      topFrac: 0.5,
      minSideBySideW: 580
    });
    const rollRad = (Number(state.params.rollDeg ?? 25) * Math.PI) / 180;
    const pitchRad = (state.sim.pitchDeg * Math.PI) / 180;
    const yawRad = (Number(state.params.yawDeg ?? 40) * Math.PI) / 180;
    const shortestArc = Boolean(state.params.shortestArc ?? true);

    let lInnerBox: SafeRect | undefined;
    let rInnerBox: SafeRect | undefined;

    // LEFT PANEL: 3D Isometric Gimbal (+ SLERP Hemisphere Arc when revealed)
    if (showGimbal) {
      const lInner = drawPanelFrame(
        ctx,
        left.x,
        left.y,
        left.w,
        left.h,
        showSlerp ? "3D ZYX Gimbal & Quaternion SLERP" : "3D Intrinsic ZYX Euler Gimbal",
        showSlerp ? "det E = cos θ · S³ double cover" : "ω_b = E(φ,θ)[φ̇, θ̇, ψ̇]ᵀ · det E = cos θ",
        PALETTE.blue
      );
      lInnerBox = lInner;
      state.sim.trackGeom.leftInner = lInner;

      const jac = eulerZyxJacobian(rollRad, pitchRad);
      const gimbalLocked = Math.abs(jac.det) < 0.14;
      const g = computeLeftGimbalGeom(lInner, showSlerp);

      ctx.save();
      ctx.beginPath();
      ctx.rect(lInner.x, lInner.y, lInner.w, lInner.h);
      ctx.clip();

      const draw3dRing = (
        R: Mat3,
        normalAxis: "x" | "y" | "z",
        radius: number,
        color: string,
        lw: number,
        dash?: number[]
      ) => {
        ctx.save();
        ctx.beginPath();
        const segs = 44;
        for (let i = 0; i <= segs; i++) {
          const a = (i / segs) * Math.PI * 2;
          let local: Vec3;
          if (normalAxis === "z") local = [Math.cos(a) * radius, Math.sin(a) * radius, 0];
          else if (normalAxis === "y") local = [Math.cos(a) * radius, 0, Math.sin(a) * radius];
          else local = [0, Math.cos(a) * radius, Math.sin(a) * radius];
          const world = mat3Vec(R, local);
          const [px, py] = projectIso(world, g.gCx, g.gCy, g.gScale);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.stroke();
        ctx.restore();
      };

      const Rz = eulerZyxToMat3(0, 0, yawRad);
      const Rzy = eulerZyxToMat3(0, pitchRad, yawRad);
      const Rzyx = eulerZyxToMat3(rollRad, pitchRad, yawRad);

      draw3dRing(Rz, "z", 1.0, PALETTE.blue, 2.2);
      draw3dRing(Rzy, "y", 0.84, PALETTE.amber, 2.2);
      draw3dRing(Rzyx, "x", 0.68, gimbalLocked ? PALETTE.red : PALETTE.green, gimbalLocked ? 2.8 : 2.2);

      const axes: { v: Vec3; color: string }[] = [
        { v: [0.58, 0, 0], color: PALETTE.red },
        { v: [0, 0.58, 0], color: PALETTE.green },
        { v: [0, 0, 0.58], color: PALETTE.blue }
      ];
      for (const ax of axes) {
        const tip = mat3Vec(Rzyx, ax.v);
        const [tx, ty] = projectIso(tip, g.gCx, g.gCy, g.gScale);
        drawArrow(ctx, g.gCx, g.gCy, tx, ty, { color: ax.color, lineWidth: 2.1, headLen: 6 });
      }

      drawBadge(
        ctx,
        gimbalLocked
          ? g.horizontalCompact
            ? `LOCK! det E=${jac.det.toFixed(2)}`
            : `GIMBAL LOCK! det E = ${jac.det.toFixed(3)}`
          : g.horizontalCompact
          ? `det E=${jac.det.toFixed(2)}`
          : `det E = ${jac.det.toFixed(3)} · κ = ${jac.condNumber > 99 ? ">99" : jac.condNumber.toFixed(1)}`,
        g.badgeCx,
        lInner.y + 10,
        gimbalLocked ? PALETTE.red : PALETTE.blue,
        {
          bounds: {
            x: lInner.x,
            y: lInner.y,
            w: g.horizontalCompact ? g.leftColW : lInner.w,
            h: lInner.h
          }
        }
      );

      // Pitch slider track on canvas (omitted on compact mobile when SLERP box is shown)
      if (!g.omitPitchTrack) {
        ctx.save();
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(g.trackX0, g.pitchTrackY);
        ctx.lineTo(g.trackX0 + g.trackW, g.pitchTrackY);
        ctx.stroke();
        ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "left";
        ctx.fillText("Pitch θ (−90°..+90°)", g.trackX0, g.pitchTrackY - 12);
        ctx.restore();
      }

      // SLERP Hemisphere visualization box + Always-Visible S³ Great-Circle Diagram
      if (showSlerp) {
        drawRoundedBox(ctx, g.slerpBoxX, g.slerpBoxY, g.slerpBoxW, g.slerpBoxH, 8, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1
        });

        const slerp = computeSlerpState(state.sim.slerpT, shortestArc);
        const isLong = slerp.pathAngleDeg > 180;
        const activeColor = isLong ? PALETTE.orange : PALETTE.purple;

        ctx.save();
        ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = activeColor;
        ctx.textAlign = "left";
        const slerpTitle = g.leftAreaW < 185
          ? (isLong ? `SLERP >180° (${slerp.pathAngleDeg.toFixed(0)}°)` : `SLERP <180° (${slerp.pathAngleDeg.toFixed(0)}°)`)
          : slerp.flipped
          ? `SLERP Shortest-Arc (q₁ flipped · ${slerp.pathAngleDeg.toFixed(0)}°)`
          : `SLERP ${shortestArc ? "Geodesic" : "Long Double-Cover"} (${slerp.pathAngleDeg.toFixed(0)}°)`;
        ctx.fillText(slerpTitle, g.slerpX0, g.slerpBoxY + 13, Math.max(40, g.leftAreaW - 8));

        ctx.strokeStyle = activeColor;
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(g.slerpX0, g.slerpTrackY);
        ctx.lineTo(g.slerpX0 + g.slerpW, g.slerpTrackY);
        ctx.stroke();

        // Compact 2D cross-section of S³ showing q₀, q₁, −q₁, short vs long arcs
        const a0 = -Math.PI * 0.78;
        const aShort = -Math.PI * 0.22;
        const aLong = aShort + Math.PI;
        const p0x = g.arcCx + Math.cos(a0) * g.arcR;
        const p0y = g.arcCy + Math.sin(a0) * g.arcR;
        const pSx = g.arcCx + Math.cos(aShort) * g.arcR;
        const pSy = g.arcCy + Math.sin(aShort) * g.arcR;
        const pLx = g.arcCx + Math.cos(aLong) * g.arcR;
        const pLy = g.arcCy + Math.sin(aLong) * g.arcR;

        // S³ circle
        ctx.beginPath();
        ctx.arc(g.arcCx, g.arcCy, g.arcR, 0, Math.PI * 2);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        // Antipodal axis q₁ <-> −q₁
        ctx.save();
        ctx.setLineDash([2, 2]);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.7)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pSx, pSy);
        ctx.lineTo(pLx, pLy);
        ctx.stroke();
        ctx.restore();

        // Background dashed short (<180° purple) and long (>180° orange) guide arcs
        ctx.save();
        ctx.setLineDash([2.5, 2]);
        ctx.beginPath();
        ctx.arc(g.arcCx, g.arcCy, g.arcR, a0, aShort, false);
        ctx.strokeStyle = "rgba(98, 80, 214, 0.35)";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(g.arcCx, g.arcCy, g.arcR, a0, aLong, true);
        ctx.strokeStyle = "rgba(235, 104, 52, 0.35)";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();

        // Active path arc + moving q(t) marker
        const tVal = clamp(state.sim.slerpT, 0, 1);
        const aCur = isLong
          ? a0 - (Math.PI * 2 - (aShort - a0) - Math.PI) * tVal
          : a0 + (aShort - a0) * tVal;
        ctx.beginPath();
        ctx.arc(g.arcCx, g.arcCy, g.arcR, a0, aCur, isLong);
        ctx.strokeStyle = activeColor;
        ctx.lineWidth = 2.4;
        ctx.stroke();

        const qtX = g.arcCx + Math.cos(aCur) * g.arcR;
        const qtY = g.arcCy + Math.sin(aCur) * g.arcR;
        ctx.fillStyle = activeColor;
        ctx.beginPath();
        ctx.arc(qtX, qtY, 3.2, 0, Math.PI * 2);
        ctx.fill();

        // Endpoint dots & labels (q₀, −q₁, q₁)
        const drawNode = (px: number, py: number, color: string, label: string, dx: number, dy: number) => {
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(px, py, 2.4, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = '600 8px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.textAlign = dx < 0 ? "right" : "left";
          ctx.textBaseline = "middle";
          ctx.fillText(label, px + dx, py + dy);
        };
        drawNode(p0x, p0y, PALETTE.blue, "q₀", -4, -3);
        drawNode(pSx, pSy, PALETTE.purple, "−q₁", 4, -3);
        drawNode(pLx, pLy, PALETTE.orange, "q₁", 4, 3);
        ctx.restore();
      }
      ctx.restore();
    }

    // RIGHT PANEL: 6-Point SE(3) Alignment (Euclidean GD vs se(3) GN)
    if (showAlign) {
      const rInner = drawPanelFrame(
        ctx,
        right.x,
        right.y,
        right.w,
        right.h,
        "6-Pt 3D Alignment: Euc GD vs se(3) GN",
        "T ← exp(δξ^)T · cos θ≈1",
        PALETTE.green
      );
      rInnerBox = rInner;
      state.sim.trackGeom.rightInner = rInner;

      const iter = clamp(Math.round(state.sim.alignIter), 0, state.sim.alignment.lieGnHistory.length - 1);
      const eucState = state.sim.alignment.euclideanHistory[iter];
      const lieState = state.sim.alignment.lieGnHistory[iter];
      const tgtPts = state.sim.alignment.targetPoints;
      const rg = computeRightAlignGeom(rInner);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rInner.x, rInner.y, rInner.w, rInner.h);
      ctx.clip();

      const pillsH = drawPillRow(
        ctx,
        [
          {
            text: `Euc GD ||MᵀM−I||=${eucState.orthoErr.toFixed(2)}`,
            color: PALETTE.orange,
            border: PALETTE.orange + "66"
          },
          {
            text: `se(3) GN RMS=${lieState.rmsErr.toFixed(3)}m`,
            color: PALETTE.green,
            border: PALETTE.green + "66"
          }
        ],
        rInner.x,
        rInner.y + 10,
        rInner.w,
        { align: "center", rowH: 20, gapX: 6 }
      );

      // Compact wireframe legend row (omitted on very short stacked mobile panels)
      const showLegendRow = rInner.h >= 140;
      const legendY = rInner.y + pillsH + 8;
      const legendH = showLegendRow ? 14 : 0;
      if (showLegendRow) {
        ctx.save();
        ctx.font = '600 8.8px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = PALETTE.sub;
        const legendText =
          rInner.w < 250
            ? "Gray=Target · Orange=Euc · Green=se(3)"
            : "Gray dash=Target · Orange=Euc GD · Green=se(3) GN";
        ctx.fillText(legendText, rInner.cx, legendY + 4, Math.max(40, rInner.w - 8));
        ctx.restore();
      }

      const topUsed = pillsH + (showLegendRow ? 8 + legendH : 6);
      const availAlignH = Math.max(24, rInner.h - topUsed - rg.iterBandH);
      const aCx = rInner.cx;
      const aCy = rInner.y + topUsed + availAlignH * 0.5;
      const aScale = clamp(Math.min(rInner.w * 0.21, availAlignH * 0.40), 13, 102);

      const edges: [number, number][] = [
        [0, 1],
        [1, 2],
        [2, 5],
        [5, 3],
        [3, 4],
        [4, 0],
        [0, 2],
        [3, 5],
        [1, 5]
      ];

      const drawWireframe = (
        pts: Vec3[],
        color: string,
        lw: number,
        dash?: number[],
        dotRadius = 3.2
      ) => {
        ctx.save();
        const proj = pts.map((p) => projectIso(p, aCx, aCy, aScale));
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        for (const [i, j] of edges) {
          ctx.moveTo(proj[i][0], proj[i][1]);
          ctx.lineTo(proj[j][0], proj[j][1]);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = color;
        for (const [px, py] of proj) {
          ctx.beginPath();
          ctx.arc(px, py, dotRadius, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      };

      drawWireframe(tgtPts, PALETTE.mute, 1.5, [4, 3], 2.5);
      drawWireframe(eucState.transformedPoints, PALETTE.orange, 2.0, [3, 2], 3.0);
      drawWireframe(lieState.transformedPoints, PALETTE.green, 2.4, undefined, 3.6);

      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(rg.rTrackX0, rg.iterTrackY);
      ctx.lineTo(rg.rTrackX0 + rg.rTrackW, rg.iterTrackY);
      ctx.stroke();
      ctx.restore();
      ctx.restore();
    }

    // Handles
    const handles = lab44So3LieAlgebra.getHandles!(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "gimbalPitch"
          ? PALETTE.blue
          : h.id === "slerpT"
          ? PALETTE.purple
          : PALETTE.green;
      const hBounds = h.id === "alignIter" ? rInnerBox ?? right : lInnerBox ?? left;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY: -17,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab44Inspector
};
