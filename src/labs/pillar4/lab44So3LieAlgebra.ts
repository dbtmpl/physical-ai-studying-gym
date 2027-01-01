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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: SO(3) & Lie Algebra",
      body: "Hold your phone flat, pitch it `90°` downward, and then roll it `90°` right. Now reset and reverse the order: roll first, then pitch. It ends up pointing in a completely different direction! Unlike flat numbers where $3 + 5 = 5 + 3$, 3D rotations are **non-commutative** ($R_1 R_2 \\neq R_2 R_1$). In this lab, you will explore why 3D orientations live on a curved space, why familiar pilot angles jam at the poles, how four-number quaternions fix that trap, and how Lie-algebra twists align 3D scans without distorting rigid objects.",
      callout: "Euler gimbal-lock Jacobian det E = cos θ, quaternion SLERP double-cover, Rodrigues exp, and se(3) Gauss-Newton.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-why-rotations",
      kicker: "3D Rotation Geometry",
      title: "Why 3D Orientations Do Not Behave Like Flat Numbers",
      body: "Look at the live 3D frame on screen right now: red, green, and blue body arrows sit centered at zero rotation inside three nested hinge rings. Whether you are aiming a spacecraft star tracker, stabilizing a drone camera, or steering a robotic wrist, every valid rigid orientation must preserve lengths and right angles ($R^\\top R = I$) without mirror-flipping the object ($\\det R = +1$).\n\nMathematicians collect all `3x3` matrices meeting those two rules into the **Special Orthogonal group** $SO(3)$. Without honoring $SO(3)$, naive numerical updates warp rigid hardware into skewed rubber. Next, we turn this frame using three familiar angles.",
      callout: "On screen now is a single rigid 3D body frame (red, green, blue arrows) suspended at zero rotation inside three nested gimbal rings.",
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
      body: "Slide 1 showed that rigid 3D orientations live on the curved group $SO(3)$ rather than a flat number line. To dial in any 3D attitude with three intuitive knobs, aerospace and robotics start with **Euler angles**: **yaw** $\\psi$ (outer blue ring turning left or right), **pitch** $\\theta$ (middle amber ring tipping the nose up or down), and **roll** $\\phi$ (inner green ring banking the wings).\n\nPicture those three rings as nested hinges mounted inside one another like a camera stabilizer. Turning the outer blue yaw ring carries the amber pitch hinge along with it. Tilting pitch then carries inner green roll and the red-green-blue body arrows.\n\nWritten in **intrinsic ZYX** order, the combined rotation is $R_{\\text{ZYX}}(\\psi, \\theta, \\phi) = R_z(\\psi) R_y(\\theta) R_x(\\phi)$. While wonderfully readable for human pilots, nesting three hinges hides a severe mathematical trap that we trigger on the next slide.",
      callout: "Outer blue yaw carries middle amber pitch, which carries inner green roll and the body's red-green-blue axes.",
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
      body: "Slide 2 showed nested Euler rings moving smoothly at gentle tilt angles. Now tip the middle amber pitch ring straight upward toward $\\theta = +90^\\circ$ and watch the rings on screen. The inner green roll ring swings until it lies flat right on top of the outer blue yaw ring, turning red to signal **gimbal lock**. Both rings now spin the body around the exact same vertical axis, so one steering direction disappears.\n\nNotice a vital physics-versus-software distinction: a real aircraft, spacecraft, or robot wrist never physically jams in empty 3D space when pointing straight up! Gimbal lock is strictly a **coordinate singularity** in our angle math.\n\nOnboard gyroscopes measure body spin $\\boldsymbol{\\omega}_b$. Converting $\\boldsymbol{\\omega}_b$ into Euler-angle speeds requires inverting the **Euler-rate Jacobian** $E(\\phi, \\theta)$, whose determinant is $\\det E = \\cos\\theta$. Gut-check the limit: at level flight ($\\theta = 0^\\circ$), $\\cos 0^\\circ = 1$ is healthy; at $\\theta = \\pm 90^\\circ$, $\\cos 90^\\circ = 0$ forces flight software to divide by zero, sending condition number $\\kappa(E) \\to \\infty$. Next, we eliminate poles forever by adding one extra coordinate.",
      callout: "Real aircraft never jam in 3D space: gimbal lock is a coordinate singularity where det E = cos θ collapses to zero.",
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
      body: "Just as two map coordinates (latitude and longitude) inevitably pinch at Earth's North and South Poles, any three-angle chart of 3D rotation must pinch somewhere, as Slide 3 proved at $\\theta = \\pm 90^\\circ$. Aerospace and robotics eliminate singularities permanently by storing orientation with four numbers instead of three, called a **unit quaternion**.\n\nA unit quaternion $\\mathbf{q} = (\\cos(\\alpha / 2),\\, \\sin(\\alpha / 2)\\,\\hat{\\mathbf{n}})$ encodes a spin by angle $\\alpha$ around unit axis $\\hat{\\mathbf{n}}$ and always has unit length $\\|\\mathbf{q}\\| = 1$, placing it on the 4D unit sphere $S^3$.\n\nGut-check that half-angle $\\alpha / 2$ at two extremes. At zero spin ($\\alpha = 0^\\circ$), $\\mathbf{q} = (1, 0, 0, 0)$. After a full $360^\\circ$ turn, the physical body returns to its starting pose, yet $\\alpha / 2 = 180^\\circ$ flips every sign to $-\\mathbf{q} = (-1, 0, 0, 0)$! Because $\\mathbf{q}$ and $-\\mathbf{q}$ always describe the exact same physical 3D pose, unit quaternions form a **2-to-1 double cover** of $SO(3)$. Next, we see how those twin points affect smooth interpolation.",
      callout: "Lifting 3D rotations onto four unit-length coordinates on S³ removes gimbal lock while pairing every pose with opposite twins q and −q.",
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
      body: "Slide 4 revealed that every physical 3D orientation lives at two opposite points $\\mathbf{q}$ and $-\\mathbf{q}$ on the 4D sphere $S^3$. To glide a camera gimbal or robot wrist smoothly from start $\\mathbf{q}_0$ to goal $\\mathbf{q}_1$ at constant angular speed along a great-circle **geodesic** on $S^3$, we use **Spherical Linear Interpolation**, or `SLERP`: $\\mathbf{q}(t) = \\frac{\\sin((1-t)\\Omega)}{\\sin\\Omega}\\mathbf{q}_0 + \\frac{\\sin(t\\Omega)}{\\sin\\Omega}\\mathbf{q}_1$, where $\\Omega = \\arccos(\\mathbf{q}_0 \\cdot \\mathbf{q}_1)$ is the half-angle gap. Check the endpoints: $t = 0$ lands cleanly on $\\mathbf{q}_0$, and $t = 1$ lands on $\\mathbf{q}_1$.\n\nNow look at the circular $S^3$ cross-section inside the lower box on screen. Both orange $\\mathbf{q}_1$ and purple $-\\mathbf{q}_1$ represent the exact same physical goal pose on opposite sides of the sphere.\n\nWhenever $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$, naive `SLERP` walks the orange long arc around the back side, whipping the wrist past $180^\\circ$! Negating $\\mathbf{q}_1 \\mapsto -\\mathbf{q}_1$ leaves the physical goal untouched while snapping onto the direct purple $<180^\\circ$ geodesic. Next, we move from blending two known poses to solving 3D point-cloud registration.",
      callout: "On the S³ circle, orange traces the >180° double-cover detour around the back side while purple takes the direct shortest geodesic.",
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
      body: "Slides 1 through 5 studied orientations alone. Now we tackle a classic 3D perception problem: a camera or LiDAR scanner detects 6 known corners on a rigid box (the dashed gray target wireframe on screen) and must solve for the full rigid 3D pose $(R, \\mathbf{t})$ in $SE(3)$ (rotation plus 3D translation) that aligns them. We track remaining mismatch with **RMS error**, the root-mean-square corner gap in meters.\n\nTry the naive optimization approach first: treat the `3x3` rotation matrix $R$ as 9 ordinary numbers in flat space $\\mathbb{R}^9$ and run standard gradient descent, $M - \\eta \\nabla L$. Because $SO(3)$ is a curved surface inside $\\mathbb{R}^9$, a straight additive step immediately leaves the manifold and breaks $R^\\top R = I$.\n\nLook at the orange wireframe on screen and its nonzero orthogonality error $\\left\\|M^\\top M - I\\right\\| > 0$. That numerical off-manifold artifact visibly **shears and squashes a rigid solid like soft rubber**! Next, we see how Lie-algebra twists keep every update strictly rigid.",
      callout: "Nonzero ||MᵀM − I|| proves the orange Euclidean matrix left SO(3), shearing and squashing a rigid wireframe.",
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
      body: "Slide 6 showed flat 9-number matrix steps shearing the orange wireframe right off $SO(3)$. How does modern SLAM optimize rigid 3D poses without distorting geometry? Instead of nudging 9 constrained matrix entries, we express a tiny rigid motion with 6 unconstrained numbers $\\delta\\boldsymbol{\\xi}$: 3 tiny spin angles $\\boldsymbol{\\phi}$ and 3 tiny shifts $\\boldsymbol{\\rho}$. Together, they form a **twist** in the flat **tangent space** $\\mathfrak{se}(3)$.\n\nTo wrap that flat 6-number nudge cleanly back onto the curved group $SE(3)$, we apply **Rodrigues' exponential map** $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge)$. The hat operator packs the 3 spin angles into a skew-symmetric cross-product matrix $[\\boldsymbol{\\phi}]_\\times$ (switching to a smooth Taylor series near $\\theta \\to 0$ so $\\sin\\theta / \\theta$ never divides by zero).\n\nUpdating multiplicatively via $T \\leftarrow \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T$ keeps every step strictly rigid. On screen, green **Gauss-Newton** locks onto the dashed target in roughly 5 steps with orthogonality error $\\|R^\\top R - I\\| \\approx 10^{-13}$. Now you will test all four ideas hands-on.",
      callout: "Green se(3) Gauss-Newton locks onto the dashed target in ~5 rigid updates while preserving orthogonality to machine precision.",
      manimVideo: {
        src: "manim/lab44_so3_tangent_rodrigues_3d.mp4",
        caption: "Flat additive matrix steps M − η∇L shoot off the curved rotation manifold and shear rigid bodies, whereas Rodrigues' exponential map exp([φ]×) wraps 3-vector tangent twists cleanly onto rigid geodesic arcs."
      },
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
      body: "We begin with the **intrinsic ZYX Euler gimbal** from Slides 2 and 3: outer blue yaw ($\\psi$), middle amber pitch ($\\theta$), and inner green roll ($\\phi$). At baseline ($\\theta = 35^\\circ$, $\\phi = 20^\\circ$, $\\psi = 45^\\circ$), all three hinge axes point in well-separated directions and the Euler-rate determinant $\\det E = \\cos\\theta \\approx 0.819$ stays nonsingular.\n\nA student inspects the three angle sliders and claims that setting **Roll** or **Yaw** to $\\pm 90^\\circ$ triggers gimbal lock just as easily as changing pitch, or that spinning roll can unlock a singular attitude. Test that claim across the three angles to find which coordinate actually collapses $\\det E(\\phi, \\theta)$ near zero and sends condition number $\\kappa(E)$ skyward.",
      tryPrompt:
        "Test the student's claim across the three ZYX Euler angles to find the attitude regime where two gimbal axes become collinear and $\\det E$ collapses near zero.",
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
        prompt: "Reach the ZYX Euler coordinate singularity regime where roll and yaw axes align and det E collapses near zero.",
        hint: "In $\\det E(\\phi, \\theta) = \\cos\\theta$, which of the three angles $(\\phi, \\theta, \\psi)$ actually controls the determinant, and near what value does $\\cos\\theta$ vanish?",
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
          return `θ = ${sim.pitchDeg.toFixed(0)}° · det E = ${jac.det.toFixed(3)} · ${Math.abs(sim.pitchDeg) >= 85 ? "Gimbal lock reached" : "Explore singularity angle"}`;
        },
        insight:
          "At pitch ±90°, the Euler-rate Jacobian loses rank so roll and yaw spin around the exact same world axis."
      },
      takeaway:
        "Intrinsic ZYX Euler angles suffer a coordinate singularity at θ = ±90° where det E = cos θ collapses to zero.",
      whyExplanation:
        "You just refuted the student's claim and pinpointed the algebraic root of ZYX gimbal lock. Neither roll $\\phi$ nor yaw $\\psi$ enters $\\det E(\\phi, \\theta) = \\cos\\theta$; only tipping the middle pitch ring to $\\theta = \\pm 90^\\circ$ aligns the inner roll axis with the outer yaw axis and drives $\\det E \\to 0$ and $\\kappa(E) \\sim |\\sec\\theta| \\to \\infty$. Real aircraft never jam in 3D space, so Euler angles remain useful only for cockpit readouts near level flight while autopilots switch to quaternions.",
      formalization: {
        label: "ZYX Euler-Rate Jacobian",
        formula:
          "\\boldsymbol{\\omega}_b = E(\\phi,\\theta)\\begin{bmatrix}\\dot{\\phi}\\\\\\dot{\\theta}\\\\\\dot{\\psi}\\end{bmatrix}, \\qquad \\det E(\\phi,\\theta) = \\cos\\theta",
        note: "Inverting $E$ scales roll and yaw rates by $\\sec\\theta$, driving condition number $\\kappa(E) \\to \\infty$ at $\\theta = \\pm 90^\\circ$.",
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
          body: "Step 1 showed three Euler angles pinching at $\\theta = \\pm 90^\\circ$ where $\\det E = \\cos\\theta$ hits zero. Just as you cannot flatten a globe onto a single rectangular sheet without pinching the poles, no 3-parameter angle chart covers all of $SO(3)$ smoothly. Robotics avoids singularities permanently by lifting orientation onto a 4D **unit quaternion** $\\mathbf{q} = (\\cos(\\alpha / 2),\\, \\sin(\\alpha / 2)\\,\\hat{\\mathbf{n}})$ living on the unit hypersphere $S^3$ (the Lie group $SU(2)$).\n\nBecause the half-angle $\\alpha / 2$ advances by $180^\\circ$ whenever the physical body completes a full $360^\\circ$ turn, negating every component gives the exact same physical rotation: $R(\\mathbf{q}) = R(-\\mathbf{q})$. That **2-to-1 double cover** eliminates gimbal lock everywhere, while introducing one simple sign check when interpolating. Next, we see what happens on $S^3$ when two endpoints sit in opposite hemispheres.",
          callout: "Every 3D orientation maps to two opposite antipodal twins q and −q on the 4D unit sphere S³.",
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
          body: "Now watch what that antipodal twin pair does during motion planning. **Spherical Linear Interpolation**, or `SLERP`, smoothly guides a robot wrist or camera from start pose $\\mathbf{q}_0$ to goal pose $\\mathbf{q}_1$ at constant angular speed along a great-circle geodesic across $S^3$.\n\nWhen the dot product $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$, the goal quaternion sits in the opposite hemisphere of $S^3$. Look at the circular diagram inside the bottom box: naive `SLERP` walks the long orange arc around the back side of the sphere, spinning more than $180^\\circ$ unnecessarily! Next, you will put a common misconception about great-circle `SLERP` arcs to the test.",
          callout: "Always check q₀ · q₁ < 0 before SLERP so motion follows the direct <180° geodesic rather than whipping backward.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp"],
          focusHandles: [],
          hudIndices: [1, 0],
          autoPlay: true,
          camera: { scale: 1.12, nx: 0.50, ny: 0.56 }
        }
      ],
      body: "On screen right now, the lower `SLERP` panel interpolates from $\\mathbf{q}_0$ to an antipodal goal representation $\\mathbf{q}_1$ with $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$, tracing the orange arc past $180^\\circ$ around the back side of the $S^3$ circle.\n\nA graphics developer argues that because `SLERP` always travels along a great circle of $S^3$, an arc exceeding $180^\\circ$ must mean the physical start and goal orientations are genuinely more than $180^\\circ$ apart. Falsify that claim by finding the interpolator setting that reaches the exact same physical goal pose along a `<180°` geodesic, then scrub interpolation progress $t$ to audit constant-speed motion.",
      tryPrompt:
        "Falsify the developer's claim by putting `SLERP` onto the `<180°` geodesic to the same physical goal pose, then scrub parameter $t$ to inspect constant-speed motion.",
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
        prompt: "Eliminate the >180° double-cover detour so quaternion interpolation follows the direct <180° geodesic on S³.",
        hint: "Since $\\mathbf{q}_1$ and $-\\mathbf{q}_1$ represent the exact same physical 3D rotation, how does checking the sign of $\\mathbf{q}_0 \\cdot \\mathbf{q}_1$ change the half-angle $\\Omega = \\arccos(\\mathbf{q}_0 \\cdot \\mathbf{q}_1)$?",
        check: (_sim, params) => Boolean(params.shortestArc),
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          const s = computeSlerpState(sim.slerpT, Boolean(params.shortestArc));
          return `SLERP Arc = ${s.pathAngleDeg.toFixed(0)}° (${params.shortestArc ? "Shortest Geodesic" : "Long >180° Detour"})`;
        },
        insight:
          "Negating q₁ whenever q₀ · q₁ < 0 maps the endpoint into the same hemisphere of S³ without altering its physical 3D orientation."
      },
      takeaway:
        "Unit quaternions double-cover SO(3), requiring a sign flip whenever q₀ · q₁ < 0 to guarantee shortest-arc SLERP.",
      whyExplanation:
        "You just refuted the developer's claim and resolved the classic double-cover unwinding bug. Because $R(\\mathbf{q}_1) = R(-\\mathbf{q}_1)$, negating $\\mathbf{q}_1$ whenever $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$ moves the target into the same hemisphere of $S^3$ without changing the physical goal, forcing half-angle $\\Omega \\le \\pi/2$ and total physical spin $2\\Omega \\le 180^\\circ$. The engineering tradeoff is minimal bookkeeping: quaternions eliminate gimbal lock with only 4 floats, requiring only hemisphere sign checks and periodic renormalization $\\|\\mathbf{q}\\| = 1$.",
      formalization: {
        label: "SU(2) Double Cover & SLERP Geodesic",
        formula:
          "R(\\mathbf{q}) = R(-\\mathbf{q}), \\qquad \\mathbf{q}(t) = \\frac{\\sin((1-t)\\Omega)}{\\sin\\Omega}\\mathbf{q}_0 + \\frac{\\sin(t\\Omega)}{\\sin\\Omega}\\mathbf{q}_1",
        note: "Enforcing $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 \\ge 0$ guarantees $\\Omega \\le \\pi/2$ and a constant-speed geodesic under $180^\\circ$.",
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
          body: "Step 2 used unit quaternions to blend smoothly between two known orientations. Real SLAM, LiDAR registration, and camera tracking face a harder inverse problem: finding the rigid 3D pose $T = (R, \\mathbf{t}) \\in SE(3)$ that aligns 6 measured 3D landmarks onto a target wireframe.\n\nIf flat Euclidean gradient descent edits the 9 entries of $R$ additively via $M - \\eta \\nabla L$, every step leaves the curved $SO(3)$ surface ($R^\\top R \\neq I$), shearing the orange wireframe like soft rubber unless you pay for an extra SVD projection cleanup. **Lie-algebra Gauss-Newton** instead solves $(J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}$ for a minimal 6-number tangent twist $\\delta\\boldsymbol{\\xi} \\in \\mathfrak{se}(3)$ and applies it multiplicatively via $T \\leftarrow \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T$, staying strictly rigid at every step. Next, you will put a flat-matrix alignment claim to the test across iterations.",
          callout: "Watch orange Euclidean orthogonality error ||MᵀM − I|| climb while green se(3) stays rigid to machine precision.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 1 },
          visibleLayers: ["align"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "At iteration $k = 0$ on screen right now, both the orange flat-matrix solver and the green $\\mathfrak{se}(3)$ Lie-algebra solver begin at the exact same rigid starting box far from the dashed gray 6-corner target.\n\nA developer claims that because both optimizers minimize the identical 6-corner `RMS` distance to a rigid target box, both will converge cleanly onto the target without distorting the box's shape. Step the registration solver into convergence to test whether additive $\\mathbb{R}^9$ updates actually preserve rigidity compared to multiplicative $\\mathfrak{se}(3)$ Gauss-Newton, then complete the Concept Check.",
      tryPrompt:
        "Test the developer's claim by advancing the 6-point pose solver until $\\mathfrak{se}(3)$ Gauss-Newton converges onto the dashed target, auditing orthogonality error $\\|M^\\top M - I\\|$ vs $\\|R^\\top R - I\\|$, and answering the Concept Check.",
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
        prompt: "Advance the 6-point pose solver until green se(3) Gauss-Newton reaches tight convergence on the target wireframe.",
        hint: "As iteration $k$ advances past zero, how do `se(3) RMS` and orthogonality residual $\\|M^\\top M - I\\|$ evolve for additive $\\mathbb{R}^9$ steps versus multiplicative $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T_k$ steps?",
        check: (sim, params) => {
          syncSimFromParams(sim, params);
          return sim.alignIter >= 5;
        },
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          const lie = sim.alignment.lieGnHistory[clamp(sim.alignIter, 0, 12)];
          return `Iter k = ${sim.alignIter} · se(3) RMS = ${lie.rmsErr.toFixed(3)} m · ${sim.alignIter >= 5 ? "Converged rigidly" : "Advance solver"}`;
        },
        insight:
          "Each multiplicative tangent update exp(δξ^) T stays exactly on SE(3), achieving rapid Gauss-Newton convergence with ||RᵀR − I|| < 10⁻¹³."
      },
      microCheck: {
        question:
          "During 6-point 3D box alignment, flat Euclidean gradient descent over the 9 entries of $R$ visibly skews and squashes the orange wireframe ($\\|M^\\top M - I\\| > 0$). Why does that distortion appear even though the target box is perfectly rigid?",
        options: [
          "Because $SO(3)$ is a curved submanifold inside $\\mathbb{R}^9$, so subtracting an additive gradient $M_k - \\eta G$ moves along a straight chord off the manifold and violates $M^\\top M = I$.",
          "Because the gradient step size $\\eta$ was slightly too small; taking more additive steps automatically restores $M^\\top M = I$ without projection.",
          "Because translating the box by $\\mathbf{t}$ alters the singular values of the `3x3` rotation block $M$.",
          "Because the target wireframe sits near ZYX pitch $\\theta = 90^\\circ$, forcing $M$ to lose rank."
        ],
        correctIndex: 0,
        hint: "Expand $(M_k - \\eta G)^\\top (M_k - \\eta G)$ when $M_k^\\top M_k = I$: do the cross-terms and $\\eta^2 G^\\top G$ vanish for an arbitrary gradient matrix $G$?",
        explanation:
          "Orthogonal matrices form a curved manifold, not a linear subspace, so $(M_k - \\eta G)^\\top (M_k - \\eta G) = I - \\eta(M_k^\\top G + G^\\top M_k) + \\eta^2 G^\\top G \\neq I$ introduces non-unit singular values (scale and shear). Multiplicative updates $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T_k$ stay closed on $SE(3)$ to machine precision."
      },
      takeaway:
        "Left-perturbation Gauss-Newton on se(3) converges in a few iterations while preserving machine-precision rigidity without SVD projection.",
      whyExplanation:
        "You just refuted the flat-matrix alignment claim directly on the 6-corner box. Additive gradient steps in $\\mathbb{R}^9$ leave the curved $SO(3)$ manifold immediately, introducing shear and scale error $\\|M^\\top M - I\\| > 0$ unless repaired with expensive SVD polar projection. Linearizing in the minimal 6-DoF tangent space $\\mathfrak{se}(3)$ and wrapping each step via Rodrigues' exponential map gives rapid Gauss-Newton convergence with $\\|R^\\top R - I\\| < 10^{-13}$, trading simple vector subtraction for Lie-group exponential arithmetic.",
      formalization: {
        label: "Rodrigues Exp & se(3) Gauss-Newton",
        formula:
          "\\exp([\\boldsymbol{\\phi}]_\\times) = I + \\frac{\\sin\\theta}{\\theta}[\\boldsymbol{\\phi}]_\\times + \\frac{1-\\cos\\theta}{\\theta^2}[\\boldsymbol{\\phi}]_\\times^2, \\qquad T_{k+1} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge)\\,T_k",
        note: "Solving $(J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}$ with a small-angle Taylor expansion as $\\theta \\to 0$ keeps $\\|R^\\top R - I\\|_F < 10^{-13}$.",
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
          body: "Steps 1 through 3 examined Euler angles, unit quaternions, and $\\mathfrak{se}(3)$ tangent twists one at a time. Inside a real drone autopilot, humanoid controller, or SLAM backend (such as [Lab 4.5](#lab=ekf-factor-graph-slam)), all three representations work together as one clean division of labor.\n\nEuler angles survive solely as human-readable cockpit readouts, never inside the core math loop. Unit quaternions store global 3D attitude globally without poles and drive smooth shortest-arc `SLERP` between waypoints, while 6-DoF $\\mathfrak{se}(3)$ Lie-algebra twists power fast, shear-free sensor alignment and state estimation. Next, you will place both panels side by side to stress-test whether an Euler singularity can disrupt the manifold pipelines.",
          callout: "Even when the left Euler readout locks near vertical pitch, quaternion SLERP and right-hand se(3) alignment stay completely smooth.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp", "align"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Both panels now run side by side: the ZYX Euler gimbal and $S^3$ quaternion `SLERP` diagram on the left, and the 6-point rigid alignment solver on the right, starting at a nonsingular attitude ($\\theta = 35^\\circ$).\n\nA skeptical engineer worries that when an aircraft or robotic wrist enters an Euler singularity, the entire estimation stack, including quaternion interpolation and $\\mathfrak{se}(3)$ pose alignment, must stall or lose orthogonality too. Stress-test that claim by driving the left Euler chart into gimbal lock while auditing whether shortest-arc `SLERP` and converged $\\mathfrak{se}(3)$ alignment remain smooth and orthogonal, preparing you directly for factor-graph SLAM in [Lab 4.5](#lab=ekf-factor-graph-slam).",
      tryPrompt:
        "Stress-test the engineer's claim by driving the left Euler chart into gimbal lock while verifying whether shortest-arc `SLERP` and converged $\\mathfrak{se}(3)$ alignment stay unaffected.",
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
        prompt: "Reach an Euler gimbal-lock attitude on the left while maintaining shortest-arc SLERP and converged rigid se(3) alignment.",
        hint: "When the Euler-rate determinant $\\det E(\\phi, \\theta) = \\cos\\theta$ collapses near zero, do the $S^3$ quaternion geodesic angle or the $\\mathfrak{se}(3)$ orthogonality error $\\|R^\\top R - I\\|$ depend on Euler pitch?",
        check: (sim, params) => {
          syncSimFromParams(sim, params);
          return Math.abs(sim.pitchDeg) >= 85 && Boolean(params.shortestArc) && sim.alignIter >= 5;
        },
        progressText: (sim, params) => {
          syncSimFromParams(sim, params);
          return `Pitch θ = ${sim.pitchDeg.toFixed(0)}° · Shortest-Arc: ${params.shortestArc ? "Active" : "Off"} · se(3) k = ${sim.alignIter}`;
        },
        insight:
          "While Euler coordinates collapse at θ = ±90°, unit quaternions and se(3) exponential updates remain globally smooth and strictly orthogonal."
      },
      takeaway:
        "Modern robotics stacks keep global state on SO(3)/S³ and compute local updates in se(3) so Euler poles never break control or SLAM.",
      whyExplanation:
        "You just refuted the engineer's worry and proved manifold immunity across the full kinematics stack. Even as $\\det E = \\cos\\theta$ vanishes on the Euler display, unit quaternions glide smoothly along $S^3$ geodesics and $\\mathfrak{se}(3)$ Gauss-Newton holds $\\|R^\\top R - I\\| \\approx 10^{-13}$. Decoupling global $SO(3)/S^3$ state from minimal 6-DoF tangent steps eliminates singularities everywhere, at the modest engineering cost of implementing $\\boxplus / \\boxminus$ manifold operators and quaternion sign hygiene.",
      formalization: {
        label: "Manifold-Safe State Estimation & Control",
        formula:
          "SE(3) \\ni T = \\begin{bmatrix} R & \\mathbf{t} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}, \\qquad \\delta\\mathbf{x} \\in \\mathfrak{se}(3) \\cong \\mathbb{R}^6",
        note: "Separating global manifold state ($SO(3)/S^3$) from minimal 6-DoF tangent updates ($\\mathfrak{se}(3)$) powers modern SLAM, drones, and manipulation.",
        citations: ["sola2017", "barfoot2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab44-q1",
      kicker: "Concept Check",
      title: "Cause and Scaling of ZYX Euler Gimbal Lock",
      question:
        "An aerobatic quadrotor pitches from $\\theta = 60^\\circ$ ($\\cos 60^\\circ = 0.5$) up to $\\theta = 89^\\circ$ ($\\cos 89^\\circ \\approx 0.0175$) while running a legacy intrinsic ZYX Euler autopilot. What happens physically versus mathematically inside $E(\\phi, \\theta)^{-1}$?",
      options: [
        "The drone's roll and yaw motors physically lock up in midair, while $\\det E = \\cos\\theta$ approaches $+1$.",
        "The physical drone stays free to rotate in all 3D directions, yet inner roll and outer yaw nearly align, shrinking $\\det E$ by ~`29x` and magnifying inverted angle rates ($\\propto \\sec\\theta$) by ~`29x`.",
        "Switching from ZYX to extrinsic XYZ order removes the $\\theta = \\pm 90^\\circ$ singularity completely for all 3-angle charts.",
        "Only changing roll angle $\\phi$ to `0°` restores $\\det E(\\phi, 89^\\circ) = 1.0$."
      ],
      correctIndex: 1,
      hint: "Compare $\\det E(\\phi, \\theta) = \\cos\\theta$ and its inverse scaling $\\sec\\theta = 1/\\cos\\theta$ at $\\theta = 60^\\circ$ versus $\\theta = 89^\\circ$: does $\\phi$ appear in $\\det E$?",
      explanation:
        "A real drone never jams in empty space. Because $\\det E(\\phi, \\theta) = \\cos\\theta$ is independent of $\\phi$, pitching from $60^\\circ$ to $89^\\circ$ shrinks $\\cos\\theta$ from `0.5` to `0.0175` (nearly `29x` smaller), blowing up $\\sec\\theta$ rates and condition number $\\kappa(E)$ identically regardless of roll.",
      presetPatch: { pitchDeg: 88, rollDeg: 20, yawDeg: 45, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["gimbal"],
      camera: { scale: 1.16, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q2",
      kicker: "Concept Check",
      title: "Quaternion Double-Cover Antipodal Pairs in Pose Regression",
      question:
        "A neural policy predicts unit quaternion $\\hat{\\mathbf{q}} = -\\mathbf{q}_{\\text{true}}$ for a robot wrist target $\\mathbf{q}_{\\text{true}}$. A teammate inspects naive MSE loss $\\|\\hat{\\mathbf{q}} - \\mathbf{q}_{\\text{true}}\\|_2^2 = 4.0$ and concludes the wrist points $180^\\circ$ backward. What is the flaw in their conclusion?",
      options: [
        "The wrist actually points $90^\\circ$ sideways because quaternion half-angles double on conversion.",
        "$R(-\\mathbf{q})$ is the inverse transpose $R(\\mathbf{q})^\\top$, reversing only the roll axis.",
        "Because $R(\\mathbf{q})$ is quadratic in quaternion entries, $R(-\\mathbf{q}) = R(\\mathbf{q})$ represents the exact same physical 3D orientation (the 2-to-1 double cover of $SO(3)$), so naive MSE penalizes a zero physical error.",
        "Negating a unit quaternion flips handedness to $\\det R = -1$, making it an invalid reflection."
      ],
      correctIndex: 2,
      hint: "In the sandwich product $\\mathbf{v}' = \\mathbf{q} \\otimes (0, \\mathbf{v}) \\otimes \\mathbf{q}^*$, what happens when you replace $\\mathbf{q}$ with $-\\mathbf{q}$?",
      explanation:
        "Because every entry of $R(\\mathbf{q})$ multiplies pairs of quaternion components ($q_i q_j$), $(-1)^2 = +1$ gives $R(-\\mathbf{q}) = R(\\mathbf{q})$. Naive Euclidean MSE treats identical physical poses $\\mathbf{q}$ and $-\\mathbf{q}$ as maximally far apart, which is why pose networks use sign-invariant geodesic loss $2\\arccos(|\\hat{\\mathbf{q}} \\cdot \\mathbf{q}|)$.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["gimbal", "slerp"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.56 }
    },
    {
      id: "lab44-q3",
      kicker: "Concept Check",
      title: "Why Multiplicative se(3) Steps Stay Rigid",
      question:
        "During 6-point pose registration, why does the multiplicative update $T_{k+1} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T_k$ preserve $\\|R^\\top R - I\\| < 10^{-13}$ without SVD projection while additive matrix descent $M_k - \\eta G$ shears the wireframe?",
      options: [
        "Because $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge)$ resets $T_{k+1}$ close to the identity matrix after every iteration.",
        "Because additive descent uses a 6-DoF Jacobian whereas Gauss-Newton optimizes all 12 entries of the `3x4` pose matrix independently.",
        "Because scaling $M_k - \\eta G$ by its Frobenius norm automatically restores $M^\\top M = I$ without changing singular values.",
        "Because Rodrigues' exponential map sends every tangent twist $\\delta\\boldsymbol{\\xi} \\in \\mathfrak{se}(3)$ strictly onto $SE(3)$, and group closure guarantees the product of two rigid transforms remains strictly orthogonal ($R^\\top R = I$, $\\det R = +1$)."
      ],
      correctIndex: 3,
      hint: "Is $SE(3)$ closed under matrix addition $T_1 + T_2$, or under matrix multiplication $T_1 T_2$?",
      explanation:
        "The Lie group $SE(3)$ is closed under multiplication, not addition. Additive chords $M_k - \\eta G$ leave $SO(3)$ and distort singular values, whereas $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge) \\in SE(3)$ keeps every product $T_{k+1}$ strictly rigid to floating-point precision.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["align"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q4",
      kicker: "Concept Check",
      title: "Minimal Degrees of Freedom of se(3) and Covariance Rank",
      question:
        "Why do production SLAM backends (`GTSAM`, `Ceres`, `g2o`) store a `6x6` pose covariance matrix in tangent space $\\mathfrak{se}(3)$ instead of a `12x12` covariance over the top `3x4` pose matrix entries?",
      options: [
        "Because $SE(3)$ is a 6-dimensional manifold (3 rotations + 3 translations), so $\\mathfrak{se}(3) \\cong \\mathbb{R}^6$ gives minimal unconstrained coordinates with full-rank positive-definite `6x6` covariance, whereas 12 matrix entries carry 6 redundant orthogonality constraints.",
        "Because a `12x12` matrix cannot be inverted numerically in `64-bit` floating point.",
        "Because $\\mathfrak{se}(3)$ drops 3D translation and models only the 6 independent entries of a symmetric `3x3` rotation matrix.",
        "Because unit quaternions have 6 entries once time derivatives are appended."
      ],
      correctIndex: 0,
      hint: "How many independent degrees of freedom does a rigid body have in 3D space, and what happens to the rank of a covariance matrix over 12 constrained matrix entries?",
      explanation:
        "A `3x3` rotation matrix satisfies 6 nonlinear orthogonality constraints ($R^\\top R = I$), leaving only 3 rotational plus 3 translational degrees of freedom. Expressing uncertainty in the 6D tangent space $\\mathfrak{se}(3)$ avoids singular rank-deficient `12x12` covariances.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 3 },
      visibleLayers: ["align"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q5",
      kicker: "Concept Check",
      title: "Computing Naive vs Shortest-Arc SLERP Rotation Angle",
      question:
        "A wrist controller prepares to run `SLERP` from $\\mathbf{q}_0$ to $\\mathbf{q}_1$ and measures dot product $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 = -0.50$ (recall $\\arccos(-0.5) = 120^\\circ$ and $\\arccos(+0.5) = 60^\\circ$). What physical spin angle does naive `SLERP` execute versus shortest-arc `SLERP` after negating $\\mathbf{q}_1 \\mapsto -\\mathbf{q}_1$?",
      options: [
        "Naive `SLERP` spins `120°`, while negating $\\mathbf{q}_1$ spins `60°` to the opposite backward orientation.",
        "Naive `SLERP` spins `240°` around the long double-cover arc ($2 \\times 120^\\circ$), while negating $\\mathbf{q}_1$ makes $\\mathbf{q}_0 \\cdot (-\\mathbf{q}_1) = +0.50$ and reaches the exact same physical pose in `120°` ($2 \\times 60^\\circ$).",
        "Both spin `120°`, because `SLERP` automatically ignores the sign of $\\mathbf{q}_0 \\cdot \\mathbf{q}_1$.",
        "Naive `SLERP` spins `180°`, while negating $\\mathbf{q}_1$ shrinks the angle to `0°`."
      ],
      correctIndex: 1,
      hint: "Because quaternions store half-angles ($\\Omega = \\alpha / 2$), what is the full physical rotation $2\\Omega = 2\\arccos(\\mathbf{q}_0 \\cdot \\mathbf{q}_1)$ before versus after flipping $\\mathbf{q}_1$ to $-\\mathbf{q}_1$?",
      explanation:
        "On $S^3$, half-angle $\\Omega = \\arccos(-0.5) = 120^\\circ$ corresponds to a wasteful $2\\Omega = 240^\\circ$ physical spin! Flipping $\\mathbf{q}_1 \\mapsto -\\mathbf{q}_1$ keeps the exact same 3D orientation while flipping the dot product to $+0.50$, cutting half-angle to $\\Omega = 60^\\circ$ and physical rotation to $2\\Omega = 120^\\circ$.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
      visibleLayers: ["gimbal", "slerp"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.56 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-why-rotations",
      slideIds: ["intro-0-overview", "intro-1-why-rotations"],
      title: "Group Structure and Non-Commutativity of SO(3)",
      category: "theory",
      markdown: "The Special Orthogonal group $SO(3) = \\{R \\in \\mathbb{R}^{3\\times 3} : R^\\top R = I,\\, \\det R = +1\\}$ is a smooth 3-dimensional Lie group. Its 6 orthogonality constraints reduce 9 matrix entries to 3 independent degrees of freedom, while $\\det R = +1$ excludes mirror reflections. Unlike 3D translation ($\\mathbb{R}^3$), matrix multiplication on $SO(3)$ is non-commutative ($R_1 R_2 \\neq R_2 R_1$ in general), which makes finite 3D rotations path-dependent [@lynch2017; @barfoot2017].",
      formula: "SO(3) = \\{R \\in \\mathbb{R}^{3\\times 3} \\mid R^\\top R = I,\\; \\det R = +1\\}, \\qquad R_1 R_2 \\neq R_2 R_1",
      citations: ["lynch2017", "barfoot2017"]
    },
    {
      id: "dd-intro-2-euler-gimbals",
      slideId: "intro-2-euler-gimbals",
      title: "Intrinsic ZYX vs Extrinsic XYZ Rotation Composition",
      category: "theory",
      markdown: "In the **intrinsic ZYX** convention used across aerospace and robotics, successive rotations occur about the body's newly moved axes: first yaw $\\psi$ about $Z$, then pitch $\\theta$ about moved $Y'$, then roll $\\phi$ about moved $X''$. Algebraically, right-multiplying intrinsic body rotations $R = R_z(\\psi) R_y(\\theta) R_x(\\phi)$ is mathematically identical to applying the same three angles in reversed **extrinsic XYZ** order around fixed world axes [@lynch2017].",
      formula: "R_{\\text{ZYX}}(\\psi, \\theta, \\phi) = R_z(\\psi)\\,R_y(\\theta)\\,R_x(\\phi)",
      citations: ["lynch2017"]
    },
    {
      id: "dd-intro-3-gimbal-lock",
      slideId: "intro-3-gimbal-lock",
      title: "Exact ZYX Euler-Rate Jacobian and Condition Number Blowup",
      category: "theory",
      markdown: "Projecting each nested gimbal's angular velocity into the body frame produces the linear map $\\boldsymbol{\\omega}_b = E(\\phi, \\theta)[\\dot{\\phi}, \\dot{\\theta}, \\dot{\\psi}]^\\top$. Computing the determinant gives $\\det E(\\phi, \\theta) = \\cos\\theta$ identically for all roll angles $\\phi$. Inverting $E$ introduces $\\sec\\theta = 1 / \\cos\\theta$ and $\\tan\\theta$ entries that diverge at $\\theta = \\pm 90^\\circ$, explaining why Euler-angle ODE integrators fail near vertical climbs [@lynch2017; @barfoot2017].",
      formula: "E(\\phi,\\theta) = \\begin{bmatrix} 1 & 0 & -\\sin\\theta \\\\ 0 & \\cos\\phi & \\sin\\phi\\cos\\theta \\\\ 0 & -\\sin\\phi & \\cos\\phi\\cos\\theta \\end{bmatrix}, \\qquad \\det E = \\cos\\theta",
      citations: ["lynch2017", "barfoot2017"]
    },
    {
      id: "dd-intro-4-quaternions-double-cover",
      slideId: "intro-4-quaternions-double-cover",
      title: "Unit Quaternions as the SU(2) Universal Double Cover of SO(3)",
      category: "theory",
      markdown: "Unit quaternions $\\mathbf{q} = (q_w, \\mathbf{q}_v) \\in S^3$ satisfy $q_w^2 + \\|\\mathbf{q}_v\\|^2 = 1$ and compose via the Hamilton product, isomorphic to $SU(2)$. Rotating a 3D vector $\\mathbf{v}$ acts by sandwiching $\\mathbf{v}' = \\mathbf{q} \\otimes (0, \\mathbf{v}) \\otimes \\mathbf{q}^*$. Because both $\\mathbf{q}$ and $\\mathbf{q}^*$ appear once, negating $\\mathbf{q} \\mapsto -\\mathbf{q}$ multiplies by $(-1)^2 = +1$, proving that $S^3 \\to SO(3)$ is a smooth, globally singularity-free 2-to-1 covering map [@sola2017].",
      formula: "\\mathbf{q} = \\begin{bmatrix} \\cos(\\alpha/2) \\\\ \\sin(\\alpha/2)\\,\\hat{\\mathbf{n}} \\end{bmatrix} \\in S^3, \\qquad \\mathbf{v}' = \\mathbf{q} \\otimes \\mathbf{v} \\otimes \\mathbf{q}^*",
      citations: ["sola2017"]
    },
    {
      id: "dd-intro-5-slerp-geodesic",
      slideId: "intro-5-slerp-geodesic",
      title: "Geodesic Derivation of SLERP and Constant Angular Velocity",
      category: "architecture",
      markdown: "Linearly averaging two quaternions and normalizing (NLERP) traces the right great-circle arc on $S^3$ yet speeds up in the middle of large turns. **SLERP** instead follows the exact Lie-group geodesic $\\mathbf{q}(t) = \\mathbf{q}_0 \\otimes (\\mathbf{q}_0^* \\otimes \\mathbf{q}_1)^t$, which simplifies to the sine-weighted blend using half-angle $\\Omega = \\arccos(\\mathbf{q}_0 \\cdot \\mathbf{q}_1)$. Enforcing $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 \\ge 0$ restricts $\\Omega \\in [0, \\pi/2]$, guaranteeing physical rotation $2\\Omega \\le \\pi$ at constant angular speed [@sola2017].",
      formula: "\\mathbf{q}(t) = \\frac{\\sin((1-t)\\Omega)}{\\sin\\Omega}\\mathbf{q}_0 + \\frac{\\sin(t\\Omega)}{\\sin\\Omega}\\mathbf{q}_1, \\qquad \\Omega = \\arccos(|\\mathbf{q}_0 \\cdot \\mathbf{q}_1|)",
      citations: ["sola2017"]
    },
    {
      id: "dd-intro-6-alignment-shear",
      slideId: "intro-6-alignment-shear",
      title: "Why Flat Euclidean Matrix Updates Leave SO(3) and Shear Geometry",
      category: "theory",
      markdown: "Because $SO(3)$ is a curved submanifold inside $\\mathbb{R}^{3\\times 3}$, adding a nonzero gradient step $M_{k+1} = M_k - \\eta \\nabla_M L$ moves straight along a chord off the manifold. Even if $M_k^\\top M_k = I$, the updated matrix satisfies $M_{k+1}^\\top M_{k+1} = I - \\eta(M_k^\\top G + G^\\top M_k) + \\eta^2 G^\\top G \\neq I$, introducing non-unit singular values that stretch and shear rigid bodies unless projected back via costly SVD polar decomposition [@barfoot2017].",
      formula: "M_{k+1} = M_k - \\eta G \\implies \\|M_{k+1}^\\top M_{k+1} - I\\|_F > 0 \\;\\text{(off-manifold shear)}",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-7-se3-rodrigues",
      slideId: "intro-7-se3-rodrigues",
      title: "Closed-Form SE(3) Exponential Map and Left Jacobian V(φ)",
      category: "theory",
      markdown: "A 6-DoF twist $\\boldsymbol{\\xi} = [\\boldsymbol{\\rho}; \\boldsymbol{\\phi}] \\in \\mathfrak{se}(3)$ lifts to a `4x4` matrix $\\boldsymbol{\\xi}^\\wedge$ whose matrix exponential yields both rotation $R = \\exp([\\boldsymbol{\\phi}]_\\times)$ via Rodrigues' formula and coupled translation $\\mathbf{t} = V(\\boldsymbol{\\phi})\\boldsymbol{\\rho}$, where left Jacobian $V(\\boldsymbol{\\phi}) = I + \\frac{1-\\cos\\theta}{\\theta^2}[\\boldsymbol{\\phi}]_\\times + \\frac{\\theta-\\sin\\theta}{\\theta^3}[\\boldsymbol{\\phi}]_\\times^2$. Near $\\theta = \\|\\boldsymbol{\\phi}\\| \\to 0$, truncating the Taylor series avoids `0/0` cancellation while preserving exact rigidity [@barfoot2017; @sola2017].",
      formula: "\\exp(\\boldsymbol{\\xi}^\\wedge) = \\begin{bmatrix} \\exp([\\boldsymbol{\\phi}]_\\times) & V(\\boldsymbol{\\phi})\\boldsymbol{\\rho} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix} \\in SE(3)",
      citations: ["barfoot2017", "sola2017"]
    },
    {
      id: "dd-euler-gimbal-lock",
      slideId: "euler-gimbal-lock",
      title: "Topological Obstruction (Hairy Ball & Non-Homeomorphism of SO(3))",
      category: "theory",
      markdown: "Gimbal lock is not a flaw specific to ZYX order; all 12 Euler and Tait-Bryan conventions suffer a rank-dropping singularity somewhere. Topologically, $SO(3)$ is diffeomorphic to real projective 3-space $\\mathbb{R}P^3$, which cannot be covered by any single global smooth 3-coordinate chart without singularities. Switching to a 4-parameter unit quaternion (on $S^3$) or a `3x3` rotation matrix resolves this global obstruction cleanly [@lynch2017; @barfoot2017].",
      formula: "\\kappa(E(\\phi, \\theta)) \\sim |\\sec\\theta| \\xrightarrow{\\theta \\to \\pm 90^\\circ} \\infty, \\qquad SO(3) \\cong \\mathbb{R}P^3",
      citations: ["lynch2017", "barfoot2017"]
    },
    {
      id: "dd-bridge-euler-to-quat-1",
      slideId: "bridge-euler-to-quat-1",
      title: "Quaternion Kinematics ODE and Renormalization Hygiene",
      category: "systems",
      markdown: "Unlike Euler angles whose rate equation divides by $\\cos\\theta$, the unit-quaternion time derivative $\\dot{\\mathbf{q}} = \\frac{1}{2}\\mathbf{q} \\otimes (0, \\boldsymbol{\\omega}_b)$ is completely linear, smooth, and singularity-free across all 3D attitudes. In embedded flight firmware running at `1000 Hz`, finite floating-point integration slowly drifts $\\|\\mathbf{q}\\|$ away from `1`, so engineers either integrate via $\\mathbf{q}_{k+1} = \\mathbf{q}_k \\otimes \\exp(\\frac{1}{2}\\boldsymbol{\\omega}_b \\Delta t)$ or renormalize $\\mathbf{q} \\leftarrow \\mathbf{q}/\\|\\mathbf{q}\\|$ every tick [@sola2017].",
      formula: "\\dot{\\mathbf{q}} = \\frac{1}{2}\\,\\mathbf{q} \\otimes \\begin{bmatrix} 0 \\\\ \\boldsymbol{\\omega}_b \\end{bmatrix}, \\qquad \\mathbf{q}_{k+1} = \\mathbf{q}_k \\otimes \\exp\\!\\left(\\frac{1}{2}\\boldsymbol{\\omega}_b\\Delta t\\right)",
      citations: ["sola2017"]
    },
    {
      id: "dd-bridge-quat-to-slerp",
      slideId: "bridge-quat-to-slerp",
      title: "Small-Angle Fallbacks and Numerical Stability in SLERP",
      category: "systems",
      markdown: "Evaluating $\\sin((1-t)\\Omega)/\\sin\\Omega$ directly when two orientations are nearly identical ($\\mathbf{q}_0 \\cdot \\mathbf{q}_1 > 0.9995$, so $\\Omega \\approx 0$) suffers `0/0` floating-point cancellation. Production robotics and graphics libraries first negate $\\mathbf{q}_1$ if $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$, and then fall back seamlessly to normalized linear interpolation (NLERP) whenever $|\\mathbf{q}_0 \\cdot \\mathbf{q}_1| > 0.9995$, matching exact SLERP to machine precision [@sola2017].",
      formula: "\\mathbf{q}(t) \\approx \\frac{(1-t)\\mathbf{q}_0 + t\\mathbf{q}_1}{\\|(1-t)\\mathbf{q}_0 + t\\mathbf{q}_1\\|_2} \\quad (\\text{when } \\mathbf{q}_0 \\cdot \\mathbf{q}_1 > 0.9995)",
      citations: ["sola2017"]
    },
    {
      id: "dd-quaternion-slerp",
      slideId: "quaternion-slerp",
      title: "Double-Cover Discontinuities in Neural Pose Regression and Control",
      category: "architecture",
      markdown: "The antipodal equivalence $\\mathbf{q} \\sim -\\mathbf{q}$ affects not only `SLERP` but also neural network pose regression and PD attitude controllers. Training an MLP with naive $\\|\\hat{\\mathbf{q}} - \\mathbf{q}\\|_2^2$ loss penalizes identical physical poses with opposite signs; using geodesic loss $1 - |\\hat{\\mathbf{q}} \\cdot \\mathbf{q}|$ or continuous 6D Gram-Schmidt rotation representations eliminates unwinding glitches in both learned policies and classical controllers [@sola2017; @barfoot2017].",
      formula: "\\mathcal{L}_{\\text{geo}}(\\hat{\\mathbf{q}}, \\mathbf{q}) = 2\\arccos(|\\hat{\\mathbf{q}} \\cdot \\mathbf{q}|) \\in [0, \\pi]",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-bridge-slerp-to-lie",
      slideId: "bridge-slerp-to-lie",
      title: "Left vs Right Perturbation Conventions on SE(3)",
      category: "theory",
      markdown: "On-manifold optimization can inject a tiny twist $\\delta\\boldsymbol{\\xi} \\in \\mathfrak{se}(3)$ either on the left ($T \\leftarrow \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T$, perturbing in the world frame) or on the right ($T \\leftarrow T \\exp(\\delta\\boldsymbol{\\xi}^\\wedge)$, perturbing in the local body frame). Both conventions stay strictly on $SE(3)$ and converge to the exact same optimum, while differing only by the $6\\times 6$ Adjoint matrix $\\operatorname{Ad}(T)$ relating world and body tangent frames [@barfoot2017; @sola2017].",
      formula: "T_{\\text{left}} = \\exp(\\delta\\boldsymbol{\\xi}_w^\\wedge)T = T\\exp(\\delta\\boldsymbol{\\xi}_b^\\wedge), \\qquad \\delta\\boldsymbol{\\xi}_w = \\operatorname{Ad}(T)\\,\\delta\\boldsymbol{\\xi}_b",
      citations: ["barfoot2017", "sola2017"]
    },
    {
      id: "dd-se3-gauss-newton",
      slideId: "se3-gauss-newton",
      title: "Exact 3x6 Point-Cloud Jacobian for Left-Perturbation Gauss-Newton",
      category: "systems",
      markdown: "Let $\\hat{\\mathbf{q}}_i = R_k \\mathbf{p}_i + \\mathbf{t}_k$ be transformed landmark $i$ and $\\mathbf{e}_i = \\hat{\\mathbf{q}}_i - \\mathbf{q}_i$ be its 3D residual. Applying a first-order left perturbation $(I + [\\delta\\boldsymbol{\\phi}]_\\times)\\hat{\\mathbf{q}}_i + \\delta\\boldsymbol{\\rho}$ yields the exact `3x6` analytical Jacobian $J_i = [I_3,\\; -[\\hat{\\mathbf{q}}_i]_\\times]$ via the cross-product flip $\\delta\\boldsymbol{\\phi} \\times \\hat{\\mathbf{q}}_i = -[\\hat{\\mathbf{q}}_i]_\\times \\delta\\boldsymbol{\\phi}$. Solving $(J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}$ via Levenberg-Marquardt converges quadratically in ~5 iterations [@barfoot2017].",
      formula: "J_i = \\frac{\\partial \\mathbf{e}_i}{\\partial \\delta\\boldsymbol{\\xi}} = \\begin{bmatrix} I_3 & -[R_k\\mathbf{p}_i + \\mathbf{t}_k]_\\times \\end{bmatrix}, \\qquad (J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-bridge-lie-to-synthesis",
      slideId: "bridge-lie-to-synthesis",
      title: "Boxplus and Boxminus Operators in Production SLAM Backends",
      category: "architecture",
      markdown: "Modern factor-graph solvers (`GTSAM`, `Ceres`, `g2o`, `Theseus`) abstract manifold geometry behind two universal operators: **boxplus** ($T \\boxplus \\delta\\boldsymbol{\\xi} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T$) to apply a tangent step, and **boxminus** ($T_2 \\boxminus T_1 = \\log(T_2 T_1^{-1})^\\vee$) to measure residual distance between two poses in $\\mathbb{R}^6$. Writing nonlinear least squares with $\\boxplus / \\boxminus$ makes the exact same Gauss-Newton solver handle rotations, 3D poses, and robot joints seamlessly [@sola2017; @barfoot2017].",
      formula: "T \\boxplus \\delta\\boldsymbol{\\xi} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge)T, \\qquad T_2 \\boxminus T_1 = \\log(T_2 T_1^{-1})^\\vee \\in \\mathbb{R}^6",
      citations: ["sola2017", "barfoot2017"]
    },
    {
      id: "dd-so3-synthesis",
      slideId: "so3-synthesis",
      title: "End-to-End Manifold Separation in Flight Controllers and Factor-Graph SLAM",
      category: "systems",
      markdown: "Separating global state storage ($S^3$ unit quaternions or $SE(3)$ transforms) from minimal tangent-space updates ($\\mathfrak{so}(3) / \\mathfrak{se}(3)$) solves all three pathologies simultaneously: zero gimbal-lock singularities at $\\theta = \\pm 90^\\circ$, shortest-arc geodesic interpolation via hemisphere sign checks, and exact $6\\times 6$ covariance propagation without rank-deficient `9x9` matrix constraints. This architecture underpins every modern ESKF, VIO pipeline, and bundle-adjustment engine [@sola2017; @barfoot2017; @lynch2017].",
      formula: "SE(3) \\ni T = \\begin{bmatrix} R(\\mathbf{q}) & \\mathbf{t} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}, \\qquad P_{\\xi} \\in \\mathbb{R}^{6\\times 6} \\succ 0",
      citations: ["sola2017", "barfoot2017", "lynch2017"]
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
        const aShort = -Math.PI * 0.44;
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
