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
      body: "Try a quick physical experiment with your phone held flat in front of you. Pitch the top edge `90°` downward and then roll `90°` to your right. Now reset and swap the order: roll `90°` right first and pitch `90°` downward second. Your phone lands pointing in a completely different direction! Unlike flat 3D positions where moving east then north matches north then east, 3D rotations are **non-commutative**, meaning order changes the outcome.\n\nPointing a spacecraft star tracker, stabilizing a quadrotor camera, or rotating a robotic wrist all require tracking rigid 3D orientations cleanly. Mathematically, valid 3D rotations form the curved space $SO(3)$ (the **Special Orthogonal group**): the family of `3x3` matrices $R$ that preserve all lengths and right angles ($R^\\top R = I$ and $\\det R = +1$). Look at the live 3D frame on screen right now, where red, green, and blue body arrows sit centered inside three nested hinge rings at rest. Next, we see how engineers turn that frame using three intuitive angles.",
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
      body: "Slide 1 showed that rigid 3D orientations live in the curved space $SO(3)$ rather than a flat line of numbers. To describe any orientation with three familiar dials, engineers start with **Euler angles**: **yaw** $\\psi$ (the outer blue ring turning left or right), **pitch** $\\theta$ (the middle amber ring tipping the nose up or down), and **roll** $\\phi$ (the inner green ring banking the wings).\n\nPicture those three rings as mechanical hinges mounted inside one another like a camera stabilizer. Turning the outer blue yaw ring carries the amber pitch hinge along with it, and tilting the amber pitch ring carries the inner green roll hinge and the red-green-blue body arrows. Applying yaw, then pitch, then roll around each moved ring is called **intrinsic ZYX** order. It is wonderfully readable for pilots and designers, yet nesting hinges hides a surprising mathematical trap that we trigger on the next slide.",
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
      body: "Slide 2 showed how nested Euler rings behave smoothly at gentle tilt angles. Now tilt the middle amber pitch ring straight upward toward $\\theta = +90^\\circ$ and look closely at the rings on screen: the inner green roll ring swings until it lies flat right on top of the outer blue yaw ring, turning red to signal **gimbal lock**. Both rings now spin the body around the exact same vertical line, so turning roll and turning yaw produce identical motion and one steering direction vanishes.\n\nNotice a crucial physics-versus-software distinction: a real aircraft, spacecraft, or robot wrist never physically jams in empty 3D space when pointing straight up! Gimbal lock is strictly a **coordinate singularity** in our angle math. Onboard gyroscopes measure body spin $\\boldsymbol{\\omega}_b$, and converting $\\boldsymbol{\\omega}_b$ into Euler-angle speeds requires inverting the **Euler-rate Jacobian** $E(\\phi, \\theta)$. Because $\\det E = \\cos\\theta$, reaching $\\theta = \\pm 90^\\circ$ forces flight software to divide by zero, sending condition number $\\kappa(E) \\to \\infty$. Next, we eliminate poles forever by adding one extra coordinate.",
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
      body: "Just as two map numbers (latitude and longitude) inevitably pinch at Earth's North and South Poles, any three-angle parameterization of 3D rotation must pinch somewhere, as Slide 3 proved at $\\theta = \\pm 90^\\circ$. Aerospace and robotics eliminate singularities permanently by representing orientation with **unit quaternions**, using four numbers instead of three.\n\nA unit quaternion $\\mathbf{q} = (\\cos(\\alpha / 2),\\, \\sin(\\alpha / 2)\\,\\hat{\\mathbf{n}})$ encodes a spin by angle $\\alpha$ around unit axis $\\hat{\\mathbf{n}}$ and always has length $\\|\\mathbf{q}\\| = 1$, placing it on the 4D unit sphere $S^3$. Why does the formula use the half-angle $\\alpha / 2$? That half-angle creates one remarkable geometric twist: turning a full $360^\\circ$ brings the physical body back to its starting orientation, yet adds $180^\\circ$ to $\\alpha / 2$, flipping every sign to $-\\mathbf{q}$. Because $\\mathbf{q}$ and $-\\mathbf{q}$ always describe the exact same physical 3D pose, unit quaternions form a **2-to-1 double cover** of $SO(3)$. Next, we see how that twin-point geometry affects smooth interpolation.",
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
      body: "Slide 4 revealed that every physical 3D orientation lives at two opposite points $\\mathbf{q}$ and $-\\mathbf{q}$ on the 4D sphere $S^3$. Now suppose a camera gimbal or robotic wrist must swing smoothly from start orientation $\\mathbf{q}_0$ to goal orientation $\\mathbf{q}_1$. **Spherical Linear Interpolation**, or `SLERP`, glides at constant angular speed along a **geodesic**, meaning the shortest great-circle arc across the surface of $S^3$.\n\nLook at the circular $S^3$ cross-section inside the lower box on screen right now. Both orange $\\mathbf{q}_1$ and purple $-\\mathbf{q}_1$ mark the exact same physical goal pose on opposite sides of the sphere. Whenever the dot product $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$, the target sits in the far hemisphere, so naive `SLERP` traces the orange long arc around the back of the sphere, whipping the wrist past $180^\\circ$! Negating $\\mathbf{q}_1 \\mapsto -\\mathbf{q}_1$ leaves the physical goal untouched while snapping onto the direct purple $<180^\\circ$ geodesic. Next, we move from blending two known poses to solving an optimization problem over 3D point clouds.",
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
      body: "Slides 1 through 5 studied orientations alone, and now we switch to a classic 3D perception problem: a camera or LiDAR scanner sees 6 known corners on a rigid box (the dashed gray target wireframe on screen) and must solve for the full rigid 3D pose $(R, \\mathbf{t})$ in $SE(3)$ (rotation plus 3D translation) that aligns them. We measure remaining mismatch with **RMS error**, the root-mean-square corner gap in meters.\n\nWhat breaks if we run standard flat gradient descent directly on the 9 entries of the `3x3` rotation matrix $R$? Treating $R$ as 9 independent numbers in flat space $\\mathbb{R}^9$ allows an additive step $M - \\eta \\nabla L$ to step off the curved $SO(3)$ surface, violating $R^\\top R = I$. Look at the orange wireframe and its nonzero orthogonality error $\\|M^\\top M - I\\| > 0$: that off-manifold step visibly **shears and squashes a rigid solid like soft rubber**! Next, we see how Lie-algebra twists keep every update strictly rigid.",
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
      body: "Slide 6 showed flat 9-number matrix steps shearing the orange wireframe right off $SO(3)$. How does modern SLAM optimize rigid 3D poses without distorting geometry? Instead of nudging 9 constrained matrix entries, we describe a tiny rigid motion using 6 unconstrained numbers $\\delta\\boldsymbol{\\xi}$: 3 tiny spin angles $\\boldsymbol{\\phi}$ and 3 tiny shifts $\\boldsymbol{\\rho}$, called a **twist** in the flat **tangent space** $\\mathfrak{se}(3)$.\n\nTo wrap that flat 6-number nudge cleanly back onto the curved group $SE(3)$, we apply **Rodrigues' exponential map** $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge)$, where the hat operator packs the 3 angles into a skew-symmetric cross-product matrix $[\\boldsymbol{\\phi}]_\\times$ (switching to a smooth Taylor series near $\\theta \\to 0$ so $\\sin\\theta / \\theta$ never divides by zero). Updating multiplicatively via $T \\leftarrow \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T$ lets **Gauss-Newton** lock the green wireframe cleanly onto the target in roughly 5 steps with orthogonality error $\\|R^\\top R - I\\| \\approx 10^{-13}$. Now you will test all four ideas hands-on.",
      callout: "Green se(3) Gauss-Newton locks onto the dashed target in ~5 rigid updates while preserving orthogonality to machine precision.",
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
      body: "We start with the **intrinsic ZYX Euler gimbal** from Slides 2 and 3: outer blue yaw ($\\psi$), middle amber pitch ($\\theta$), and inner green roll ($\\phi$). Right now, the body sits at a mild pitch where all three hinge axes point in well-separated directions and the Euler-rate Jacobian determinant $\\det E = \\cos\\theta$ stays comfortably away from zero.\n\nRemember that a real aircraft or robot wrist never physically jams in 3D space, yet flight software converting gyroscope body spin $\\boldsymbol{\\omega}_b$ into Euler angle rates must invert $E(\\phi, \\theta)$. Pitch the aircraft nose toward straight vertical until the inner green roll ring folds flat onto the outer blue yaw ring, collapsing $\\det E$ near zero and driving condition number $\\kappa(E)$ skyward.",
      tryPrompt:
        "Tilt the middle amber pitch ring toward vertical (using the slider or the canvas pitch handle) until the inner roll and outer yaw gimbals align into **gimbal lock** and $\\det E$ collapses near zero.",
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
        prompt: "Pitch the gimbal into the vertical singularity regime where roll aligns with yaw and det E collapses near zero.",
        hint: "Move the Pitch Angle slider or drag the canvas pitch handle near plus or minus ninety degrees until the inner ring turns red and signals gimbal lock.",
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
          return `θ = ${sim.pitchDeg.toFixed(0)}° · det E = ${jac.det.toFixed(3)} · ${Math.abs(sim.pitchDeg) >= 85 ? "Gimbal lock reached" : "Tilt closer to vertical"}`;
        },
        insight:
          "At pitch ±90°, the Euler-rate Jacobian loses rank so roll and yaw spin around the exact same world axis."
      },
      takeaway:
        "Intrinsic ZYX Euler angles suffer a coordinate singularity at θ = ±90° where det E = cos θ collapses to zero.",
      whyExplanation:
        "You just triggered the algebraic core of gimbal lock. Tilting the middle pitch ring vertical made the inner roll axis collinear with the outer yaw axis, collapsing $\\det E = \\cos\\theta \\to 0$. Although the physical body remains free to turn in any 3D direction, software inverting $E$ divides by $\\cos\\theta \\approx 0$, blowing up condition number $\\kappa(E)$ and commanded angle speeds.",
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
          body: "Step 1 showed three Euler angles pinching at $\\theta = \\pm 90^\\circ$ where $\\det E = \\cos\\theta$ hits zero. Just as you cannot flatten a globe onto a single rectangular sheet without pinching the poles, no 3-parameter angle chart covers all of $SO(3)$ smoothly. Robotics avoids singularities permanently by lifting orientation onto a 4D **unit quaternion** $\\mathbf{q} = (\\cos(\\alpha / 2),\\, \\sin(\\alpha / 2)\\,\\hat{\\mathbf{n}})$ living on the unit hypersphere $S^3$ (the Lie group $SU(2)$).\n\nBecause the half-angle $\\alpha / 2$ advances by $180^\\circ$ whenever the physical body completes a full $360^\\circ$ turn, negating every component gives the exact same physical rotation: $R(\\mathbf{q}) = R(-\\mathbf{q})$. That **2-to-1 double cover** eliminates gimbal lock everywhere, while introducing one simple sign check when interpolating.",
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
          body: "Now watch what that antipodal twin pair does during motion planning. **Spherical Linear Interpolation**, or `SLERP`, smoothly guides a robot wrist or camera from start pose $\\mathbf{q}_0$ to goal pose $\\mathbf{q}_1$ at constant angular speed along a great-circle geodesic across $S^3$.\n\nWhen the dot product $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$, the goal quaternion sits in the opposite hemisphere of $S^3$. Look at the circular diagram inside the bottom box: naive `SLERP` walks the long orange arc around the back side of the sphere, spinning more than $180^\\circ$ unnecessarily! Checking the dot product and replacing $\\mathbf{q}_1$ with $-\\mathbf{q}_1$ preserves the exact physical goal while snapping interpolation onto the direct purple shortest arc.",
          callout: "Always check q₀ · q₁ < 0 before SLERP so motion follows the direct <180° geodesic rather than whipping backward.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp"],
          focusHandles: [],
          hudIndices: [1, 0],
          autoPlay: true,
          camera: { scale: 1.12, nx: 0.50, ny: 0.56 }
        }
      ],
      body: "On screen right now, the bottom `SLERP` box is running naive double-cover interpolation between $\\mathbf{q}_0$ and an antipodal target $\\mathbf{q}_1$ with $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$. Notice the orange arc wrapping more than $180^\\circ$ around the back side of the $S^3$ circle and the HUD reporting a wasteful long rotation angle.\n\nFix this double-cover detour so the interpolator enforces the same-hemisphere sign flip and glides cleanly along the direct purple `<180°` geodesic, then scrub the interpolation progress handle to watch constant-speed motion between $\\mathbf{q}_0$ and $-\\mathbf{q}_1$.",
      tryPrompt:
        "Eliminate the greater-than-$180^\\circ$ double-cover spin so `SLERP` follows the direct purple geodesic on $S^3$, then scrub the interpolation parameter $t$ to inspect constant-speed motion.",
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
        prompt: "Eliminate the >180° double-cover detour so quaternion interpolation follows the shortest geodesic arc on S³.",
        hint: "Turn on the shortest-arc hemisphere check so endpoints with negative dot product are negated before SLERP, turning the active arc purple.",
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
        "You just resolved the classic double-cover bug in 3D animation and robotics. Because $\\mathbf{q}_1$ and $-\\mathbf{q}_1$ encode the exact same physical orientation, negating $\\mathbf{q}_1$ whenever $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 < 0$ forces the half-angle $\\Omega \\le \\pi / 2$ so the physical rotation stays under $180^\\circ$ and robot joints never whip unexpectedly around the long way.",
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
          body: "Step 2 used unit quaternions to blend smoothly between two known orientations. Real SLAM, LiDAR registration, and camera tracking face a harder inverse problem: finding the rigid 3D pose $T = (R, \\mathbf{t}) \\in SE(3)$ that aligns 6 measured 3D landmarks onto a target wireframe.\n\nIf flat Euclidean gradient descent edits the 9 entries of $R$ additively via $M - \\eta \\nabla L$, every step leaves the curved $SO(3)$ surface ($R^\\top R \\neq I$), shearing the orange wireframe like soft rubber unless you pay for an extra SVD projection cleanup. **Lie-algebra Gauss-Newton** instead solves $(J^\\top J + \\lambda I)\\delta\\boldsymbol{\\xi} = -J^\\top \\mathbf{e}$ for a minimal 6-number tangent twist $\\delta\\boldsymbol{\\xi} \\in \\mathfrak{se}(3)$ and applies it multiplicatively via $T \\leftarrow \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T$, staying strictly rigid at every step.",
          callout: "Watch orange Euclidean orthogonality error ||MᵀM − I|| climb while green se(3) stays rigid to machine precision.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 1 },
          visibleLayers: ["align"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "On screen right now at iteration zero, both the orange flat-matrix solver and the green $\\mathfrak{se}(3)$ Lie-algebra solver start far from the dashed gray 6-corner target box. Recall from Slide 6 that flat gradient descent treats a `3x3` rotation matrix as nine unconstrained numbers in $\\mathbb{R}^9$, whereas Lie-algebra Gauss-Newton computes 6-DoF tangent twists wrapped onto $SE(3)$ with Rodrigues' exponential map.\n\nStep the iterative alignment solver forward until the green rigid wireframe locks crisply onto the gray dashed target corners while keeping $\\|R^\\top R - I\\| \\approx 10^{-13}$. Compare that rigid convergence against the visibly distorted orange wireframe and check your diagnosis in the Concept Check.",
      tryPrompt:
        "Advance the iterative 6-point pose solver (using the slider or canvas iteration handle) until green $\\mathfrak{se}(3)$ Gauss-Newton converges rigidly onto the dashed target, compare it against the sheared orange fit, and answer the Concept Check.",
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
        prompt: "Iterate the 6-point registration solver until green se(3) Gauss-Newton converges tightly onto the target wireframe with zero shear.",
        hint: "Advance the Alignment Iteration control or drag the bottom canvas track through several Gauss-Newton steps until se(3) RMS drops close to zero.",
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
          "During 6-point 3D box alignment, flat Euclidean gradient descent over the 9 matrix entries of $R$ visibly skews and shrinks the orange wireframe, raising $\\|M^\\top M - I\\|$ above zero. Why does that distortion happen?",
        options: [
          "Because $\\mathbb{R}^9$ is a flat space where subtracting a gradient step leaves the curved orthogonal manifold $SO(3)$, breaking $R^\\top R = I$.",
          "Because Rodrigues' exponential map always divides by zero once alignment reaches iteration 5.",
          "Because intrinsic ZYX Euler yaw locks permanently at `40°`.",
          "Because adding a 3D translation vector $\\mathbf{t}$ changes the determinant of a rigid rotation matrix."
        ],
        correctIndex: 0,
        hint: "Ask what geometric property $R^\\top R = I$ enforces on edge lengths and right angles, and whether subtracting two rotation matrices stays orthogonal.",
        explanation:
          "Orthogonal matrices form a curved manifold, not a flat vector space, so additive updates $M_{k+1} = M_k - \\eta \\nabla L$ violate $M^\\top M = I$ and introduce scaling and shear. Multiplicative updates $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T_k$ map tangent twists strictly back onto $SE(3)$."
      },
      takeaway:
        "Left-perturbation Gauss-Newton on se(3) converges in a few iterations while preserving machine-precision rigidity without SVD projection.",
      whyExplanation:
        "You just solved a nonlinear 3D registration problem directly on the Lie group $SE(3)$. Linearizing errors in the 6-dimensional tangent algebra $\\mathfrak{se}(3)$ gave Gauss-Newton rapid quadratic convergence, while wrapping each step with Rodrigues' exponential map preserved exact lengths and right angles ($\\|R^\\top R - I\\| < 10^{-13}$) where flat matrix steps sheared the box.",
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
          body: "Steps 1 through 3 examined Euler angles, unit quaternions, and $\\mathfrak{se}(3)$ tangent twists one at a time. Inside a real drone autopilot, humanoid controller, or SLAM backend (such as [Lab 4.5](#lab=ekf-factor-graph-slam)), all three representations work together as one clean division of labor.\n\nEuler angles survive solely as human-readable cockpit readouts, never inside the core math loop. Unit quaternions store global 3D attitude globally without poles and drive smooth shortest-arc `SLERP` between waypoints, while 6-DoF $\\mathfrak{se}(3)$ Lie-algebra twists power fast, shear-free sensor alignment and state estimation. Next, you will place both panels side by side to prove manifold immunity directly.",
          callout: "Even when the left Euler readout locks near vertical pitch, quaternion SLERP and right-hand se(3) alignment stay completely smooth.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp", "align"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Both panels are now live side by side so you can verify the complete robotics architecture in one view. On the left sit the Euler gimbal rings and the $S^3$ quaternion `SLERP` hemisphere box; on the right sits the 6-point rigid alignment solver comparing sheared Euclidean updates against rigid $\\mathfrak{se}(3)$ Gauss-Newton.\n\nDemonstrate why modern state estimators decouple global manifold representation from local tangent optimization: drive the left Euler gimbal straight into vertical gimbal lock while keeping shortest-arc quaternion interpolation active and the right-hand $\\mathfrak{se}(3)$ wireframe rigidly converged on target. Notice how $\\det E$ crashes on the Euler chart while both manifold pipelines stay completely smooth and orthogonal, preparing you directly for factor-graph SLAM in [Lab 4.5](#lab=ekf-factor-graph-slam).",
      tryPrompt:
        "Drive the left Euler gimbal into vertical **gimbal lock** while verifying that **Shortest-Arc SLERP** stays active on $S^3$ and green **se(3) Gauss-Newton** remains rigidly converged on the right panel.",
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
        prompt: "Demonstrate manifold immunity by driving the Euler gimbal into vertical lock while keeping shortest-arc SLERP and converged se(3) alignment active.",
        hint: "Tilt Pitch Angle near plus or minus ninety degrees so the left gimbal locks, while leaving shortest-arc SLERP enabled and the alignment solver converged on target.",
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
        "You just proved visually why production navigation stacks ban Euler angles from internal estimators and optimizers. Even as $\\det E = \\cos\\theta$ vanishes on the Euler display, unit quaternions interpolate smoothly along $S^3$ geodesics and $\\mathfrak{se}(3)$ Gauss-Newton maintains exact rigidity ($\\|R^\\top R - I\\| \\approx 10^{-13}$), guaranteeing singularity-free 3D estimation across every attitude.",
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
      title: "Cause of ZYX Euler Gimbal Lock",
      question:
        "An aerobatic quadrotor pitches nose-up to $\\theta = +90^\\circ$ while running a legacy intrinsic ZYX Euler autopilot. What happens physically to the drone versus mathematically inside its Euler-rate Jacobian $E(\\phi, \\theta)$?",
      options: [
        "All three physical axes freeze in space while $\\det E$ jumps to $+1$.",
        "The physical drone stays free to rotate in 3D, yet roll and yaw align onto one axis in the angle chart, collapsing $\\det E = \\cos\\theta$ to zero.",
        "Unit quaternion norm $\\|\\mathbf{q}\\|$ diverges to infinity at vertical pitch.",
        "Rodrigues' exponential map converts rotations into pure linear translations."
      ],
      correctIndex: 1,
      hint: "Separate real 3D rigid-body motion from the coordinate determinant $\\det E(\\phi, \\theta) = \\cos\\theta$ at $\\theta = 90^\\circ$.",
      explanation:
        "A real drone never mechanically jams in open air. Instead, gimbal lock is a coordinate singularity where inner roll and outer yaw become collinear at $\\theta = \\pm 90^\\circ$, making $\\det E = \\cos\\theta = 0$ so $E^{-1}$ blows up.",
      presetPatch: { pitchDeg: 88, rollDeg: 20, yawDeg: 45, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["gimbal"],
      camera: { scale: 1.16, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q2",
      kicker: "Concept Check",
      title: "Quaternion Double-Cover Antipodal Pairs",
      question:
        "Two unit quaternions on the 4D hypersphere $S^3$ satisfy $\\mathbf{q}_1 = -\\mathbf{q}_0$. When converted to `3x3` rotation matrices, how do $R(\\mathbf{q}_0)$ and $R(\\mathbf{q}_1)$ compare?",
      options: [
        "They point $180^\\circ$ backward in opposite physical directions.",
        "$R(\\mathbf{q}_1)$ is the inverse transpose $R(\\mathbf{q}_0)^\\top$.",
        "They are completely identical matrices representing the exact same physical 3D orientation (the 2-to-1 double cover of $SO(3)$).",
        "$R(\\mathbf{q}_1)$ reflects handedness so $\\det R = -1$."
      ],
      correctIndex: 2,
      hint: "Remember how every entry of $R(\\mathbf{q})$ is quadratic in the components of $\\mathbf{q}$, so flipping all signs cancels.",
      explanation:
        "Because converting a unit quaternion to a rotation matrix multiplies pairs of quaternion components ($q_i q_j$), negating $\\mathbf{q} \\mapsto -\\mathbf{q}$ leaves every entry unchanged: $R(\\mathbf{q}) = R(-\\mathbf{q})$.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["gimbal", "slerp"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.56 }
    },
    {
      id: "lab44-q3",
      kicker: "Concept Check",
      title: "Why Multiplicative se(3) Steps Stay Rigid",
      question:
        "During 6-point pose registration, why does the multiplicative update $T_{k+1} = \\exp(\\delta\\boldsymbol{\\xi}^\\wedge) T_k$ keep the wireframe strictly rigid across iterations while flat matrix descent shears it?",
      options: [
        "It projects the 3D box onto a 2D pinhole strip so 3D shear is invisible.",
        "It resets the rotation matrix back to the identity matrix after every iteration.",
        "It takes a 9D Euclidean step and rescales the matrix by its largest entry.",
        "Rodrigues' exponential map sends every 6-DoF tangent twist $\\delta\\boldsymbol{\\xi}$ onto the group $SE(3)$, and multiplying two elements of $SE(3)$ stays strictly orthogonal ($R^\\top R = I$)."
      ],
      correctIndex: 3,
      hint: "Compare subtracting a gradient in flat $\\mathbb{R}^9$ against group multiplication of two valid rigid transforms in $SE(3)$.",
      explanation:
        "Because $\\exp(\\delta\\boldsymbol{\\xi}^\\wedge) \\in SE(3)$ and $SE(3)$ is closed under matrix multiplication, $T_{k+1}$ preserves lengths, right angles, and $\\det R = +1$ to machine precision without needing SVD cleanup.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 5 },
      visibleLayers: ["align"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q4",
      kicker: "Concept Check",
      title: "Minimal Degrees of Freedom of se(3)",
      question:
        "A Gauss-Newton solver linearizes a rigid 3D pose update as a tangent twist $\\delta\\boldsymbol{\\xi} \\in \\mathfrak{se}(3)$. How many independent unconstrained numbers make up $\\delta\\boldsymbol{\\xi}$?",
      options: [
        "6 numbers: 3 rotational axis-angle components plus 3 translational components, matching the 6 degrees of freedom of a rigid body in 3D.",
        "12 numbers: every entry of the top `3x4` pose matrix block.",
        "9 numbers: all entries of the `3x3` rotation matrix alone.",
        "4 numbers: one unit quaternion scalar plus its three vector entries."
      ],
      correctIndex: 0,
      hint: "Count the independent ways a rigid camera or spacecraft can move locally in 3D space (rotations plus translations).",
      explanation:
        "The Lie group $SE(3)$ is a 6-dimensional manifold (3 rotational and 3 translational degrees of freedom), so its tangent algebra $\\mathfrak{se}(3) \\cong \\mathbb{R}^6$ uses exactly 6 unconstrained coordinates with zero redundant constraints.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 3 },
      visibleLayers: ["align"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab44-q5",
      kicker: "Concept Check",
      title: "Choosing Quaternion Sign Before SLERP",
      question:
        "A robot wrist controller prepares to run `SLERP` from current orientation $\\mathbf{q}_0$ to target orientation $\\mathbf{q}_1$ and measures dot product $\\mathbf{q}_0 \\cdot \\mathbf{q}_1 = -0.65$. What must the controller do before interpolating?",
      options: [
        "Abandon quaternions and convert both poses into ZYX Euler angles at $\\theta = 90^\\circ$.",
        "Negate $\\mathbf{q}_1 \\mapsto -\\mathbf{q}_1$ so the dot product becomes $+0.65$ and `SLERP` follows the direct shortest geodesic under $180^\\circ$.",
        "Multiply $\\mathbf{q}_1$ by `10` so the dot product grows in magnitude.",
        "Linearly add $\\mathbf{q}_0 + \\mathbf{q}_1$ without normalizing to unit length."
      ],
      correctIndex: 1,
      hint: "Recall that $\\mathbf{q}_1$ and $-\\mathbf{q}_1$ represent the exact same physical orientation in opposite hemispheres of $S^3$.",
      explanation:
        "A negative dot product means $\\mathbf{q}_1$ lies in the far hemisphere of $S^3$, causing naive `SLERP` to take the long $>180^\\circ$ arc. Negating $\\mathbf{q}_1$ preserves the physical goal pose while making $\\mathbf{q}_0 \\cdot (-\\mathbf{q}_1) = +0.65 > 0$ so interpolation takes the shortest path.",
      presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
      visibleLayers: ["gimbal", "slerp"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.56 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-why-rotations",
      slideId: "intro-1-why-rotations",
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
