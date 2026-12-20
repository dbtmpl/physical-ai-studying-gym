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
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  eulerZyxJacobian,
  eulerZyxToMat3,
  mat3Vec,
  quatFromAxisAngle,
  quatSlerp,
  rodriguesExp,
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
  /** Exact track bounds from last getHandles/draw pass so onDrag matches full-width vs split layout */
  trackGeom: {
    pitchX0: number;
    pitchW: number;
    slerpX0: number;
    slerpW: number;
    iterX0: number;
    iterW: number;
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

function computeLayout(safe: SafeRect, showGimbal = true, showAlign = true) {
  const pad = 16;
  const gap = 12;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(180, safe.h - pad * 2);
  if (showGimbal && !showAlign) {
    return {
      left: { x, y, w, h },
      right: { x, y, w, h }
    };
  }
  if (!showGimbal && showAlign) {
    return {
      left: { x, y, w, h },
      right: { x, y, w, h }
    };
  }
  if (safe.w < 580 || safe.w < safe.h * 0.95) {
    const topH = Math.max(100, Math.floor((h - gap) * 0.5));
    const botH = Math.max(100, h - gap - topH);
    return {
      left: { x, y, w, h: topH },
      right: { x, y: y + topH + gap, w, h: botH }
    };
  }
  const leftW = Math.floor((w - gap) * 0.5);
  const rightW = w - gap - leftW;
  return {
    left: { x, y, w: leftW, h },
    right: { x: x + leftW + gap, y, w: rightW, h }
  };
}

function projectIso(p: Vec3, cx: number, cy: number, scale: number): [number, number] {
  // Clean isometric projection: +x right-down, +y left-down, +z up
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
      id: "intro-hook",
      kicker: "3D Rotation Geometry",
      title: "Why Rigid Bodies and 3D Cameras Need Manifold Rotations",
      body: "An aircraft pitching straight up, a robotic wrist turning around a bolt, and a camera tracking a room all rotate in 3D space. Unlike ordinary flat coordinates (x, y, z), rotations form the curved non-commutative Lie group SO(3) (orthogonal 3x3 matrices with RᵀR = I and det R = +1). Standard angle triplets can jam two axes together mid-maneuver, and flat matrix steps shear solid bodies out of shape.",
      callout: "Compare nested Euler gimbal rings on the left against rigid 3D point-cloud alignment on the right.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 5
      },
      visibleLayers: ["gimbal", "align"],
      focusHandles: [],
      hudIndices: [2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-gimbal",
      kicker: "Euler Singularities",
      title: "Intrinsic ZYX Rings and Pitch ±90° Gimbal Lock",
      body: "The three nested colored rings on the left show intrinsic yaw (ψ), pitch (θ), and roll (φ) gimbals spinning a body frame. When middle pitch θ hits ±90°, the inner roll ring folds onto the outer yaw ring so `det E = cos θ` collapses to zero: a **3-angle coordinate-chart math singularity** (a real rigid aircraft or wrist NEVER physically locks up in 3D space!).",
      callout: "At θ = ±90°, Euler angles lose an entire independent degree of rotational control.",
      presetPatch: {
        pitchDeg: 86,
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
      id: "intro-quaternion",
      kicker: "Quaternion Hypersphere",
      title: "Unit Quaternions, Double-Cover, and Shortest-Arc SLERP",
      body: "Unit quaternions (4D unit vectors on hypersphere S³) never suffer gimbal lock. However, they double-cover SO(3): antipodal vectors q and -q encode the exact same 3D orientation! If q₀ · q₁ < 0, naive Spherical Linear Interpolation (SLERP) spins the long way around (>180°). Flipping one endpoint sign guarantees the direct purple geodesic arc.",
      callout: "Checking q₀ · q₁ >= 0 keeps interpolated robot wrist motion smooth along the shortest rotation arc.",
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
      id: "intro-visual-guide",
      kicker: "Lie-Algebra Optimization",
      title: "Rigid se(3) Tangent Updates vs Euclidean Matrix Shear",
      body: "To align a 3D wireframe onto dashed gray target points, naive gradient descent treats a 3x3 rotation matrix as 9 independent flat numbers and leaves SO(3): the **sheared rubber-like orange wireframe (`||MᵀM − I|| > 0`) is an off-manifold math artifact**. On-manifold Gauss-Newton takes a small 6-DoF twist step `δξ` in tangent space `se(3)` and wraps it back via Rodrigues' exponential map `exp(δξ^)`, keeping the green wireframe strictly rigid.",
      callout: "Keeping updates on the curved SE(3) manifold preserves exact lengths and right angles to machine precision.",
      presetPatch: {
        pitchDeg: 35,
        rollDeg: 25,
        yawDeg: 40,
        shortestArc: true,
        slerpT: 0.5,
        alignIter: 2
      },
      visibleLayers: ["align"],
      focusHandles: [],
      hudIndices: [2, 3, 4],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    }
  ],
  steps: [
    {
      id: "euler-gimbal-lock",
      title: "ZYX Euler Gimbal Lock (det E = cos θ)",
      body: "We start our rotation arc with intrinsic `ZYX` Euler angles, drawn as three nested rings spinning a body frame. As middle pitch `θ` approaches `90°`, the Euler-rate Jacobian loses rank and `det E = cos θ` collapses toward zero. Drag **Pitch Angle (θ)** past `85°` to watch the inner roll ring fold onto the outer yaw ring.",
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
        "Pushing pitch to 85 degrees or higher forced the inner roll ring onto the exact same plane as the outer yaw ring, collapsing the Jacobian determinant toward zero. In flight controllers and robot arms, hitting gimbal lock makes angular velocities explode and loses an independent axis of control.",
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
          id: "bridge-euler-to-quat",
          kicker: "Concept Bridge",
          title: "Eliminating Gimbal Lock With 4D Unit Quaternions",
          body: "Step 1 exposed Euler angles collapsing whenever pitch hits ±90°. Lifting orientation onto a 4D unit quaternion q on hypersphere S³ removes every coordinate singularity. One quirk remains: antipodal pairs q and -q describe the exact same physical pose (a 2-to-1 double cover). Always checking q₀ · q₁ < 0 and negating q₁ forces SLERP along the shortest geodesic arc under 180°.",
          callout: "Without the dot-product sign check, a robot wrist smoothly takes a pointless >180° spin around the back of the circle.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: false, slerpT: 0.45, alignIter: 5 },
          visibleLayers: ["gimbal", "slerp"],
          focusHandles: [],
          hudIndices: [1, 0],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.56 }
        }
      ],
      body: "To escape gimbal lock, 3D kinematics uses unit quaternions on the 4D hypersphere `S³`. Because antipodal pairs `q` and `−q` represent the exact same orientation, naive interpolation spins the long way around (`>180°`). Toggle **Shortest-Arc** on to negate `q₁` when `q₀ · q₁ < 0` and snap to the direct purple geodesic.",
      tryPrompt:
        "Toggle **SLERP Shortest-Arc** to **Shortest** and scrub **SLERP Parameter (t)** to snap onto the short geodesic.",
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
        "Turning on shortest-arc checking flipped the antipodal quaternion sign so spherical interpolation took the direct geodesic path instead of spinning more than 180 degrees around the long way. Smooth robot motion planning depends on this hemisphere check so joints never whip backward unexpectedly.",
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
          title: "Optimizing Rigid 3D Poses Inside the se(3) Tangent Space",
          body: "Interpolating between two poses uses SLERP; fitting an unknown 3D pose to matched points requires iterative optimization. A flat Euclidean gradient step adds ΔM directly to a 3x3 matrix, breaking orthogonality (RᵀR ≠ I) and visibly shearing the wireframe. Lie algebra solves this by taking a tiny 6-vector twist step δξ (3 rotation + 3 translation) in tangent space se(3) and multiplying by exp(δξ^), guaranteed by Rodrigues' formula to stay strictly rigid.",
          callout: "Watch orthogonality error ||MᵀM − I|| blow up on the orange Euclidean wireframe while green se(3) stays near 10⁻¹³.",
          presetPatch: { pitchDeg: 35, rollDeg: 25, yawDeg: 40, shortestArc: true, slerpT: 0.5, alignIter: 1 },
          visibleLayers: ["align"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "Now move from interpolating two orientations to fitting a full 3D pose from 6 point correspondences. Treating a rotation matrix as nine flat Euclidean numbers lets gradient steps leave `SO(3)`, visibly shearing the orange wireframe out of shape. Step `k` from `0` to `>= 5` to compare that distortion against green Gauss-Newton updates in the 6D `se(3)` tangent space.",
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
          "Why does Euclidean gradient descent in $\\mathbb{R}^9$ visibly shear the 6-point wireframe?",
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
        "Stepping through the alignment iterations proved that optimizing in tangent twist coordinates keeps the wireframe completely rigid while snapping onto the target in five steps. By contrast, flat Euclidean updates leave the rotation manifold and visibly shear the object.",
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
      body: "Bring all three geometric views together to see how state-estimation pipelines combine them in practice. Global poses live safely on unit quaternions or `SO(3)` matrices to avoid Euler singularities, while local optimizer steps happen in tangent twist coordinates `se(3)`. Drive the left gimbal rings into lock while keeping `SLERP` geodesic and the right wireframe strictly rigid.",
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
        "Seeing Euler rings lock up while quaternion interpolation and tangent-space alignment stayed completely smooth shows why modern SLAM and manipulation stacks separate global manifold state from local tangent updates. This structure guarantees singularity-free tracking and exact rigid-body geometry.",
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
    const { left, right } = computeLayout(safe, showGimbal, showAlign);

    const lInnerX = left.x + 14;
    const lInnerW = Math.max(40, left.w - 28);
    const pitchTrackY = showSlerp ? left.y + left.h - 108 : left.y + left.h - 32;
    const pitchFrac = (state.sim.pitchDeg + 90) / 180;

    const slerpX0 = lInnerX + 6;
    const slerpW = Math.max(40, lInnerW - 12);
    const slerpTrackY = left.y + left.h - 32;
    const slerpX = slerpX0 + clamp(state.sim.slerpT, 0, 1) * slerpW;

    const rInnerX = right.x + 16;
    const rInnerW = Math.max(40, right.w - 32);
    const iterTrackY = right.y + right.h - 32;
    const iterFrac = clamp(state.sim.alignIter, 0, 12) / 12;

    state.sim.trackGeom = {
      pitchX0: lInnerX,
      pitchW: lInnerW,
      slerpX0,
      slerpW,
      iterX0: rInnerX,
      iterW: rInnerW
    };

    const candidates: DragHandle[] = [];
    if (showGimbal) {
      candidates.push({
        id: "gimbalPitch",
        x: lInnerX + clamp(pitchFrac, 0, 1) * lInnerW,
        y: pitchTrackY,
        radius: 8,
        label: `θ=${state.sim.pitchDeg.toFixed(0)}°`
      });
    }
    if (showGimbal && showSlerp) {
      candidates.push({
        id: "slerpT",
        x: slerpX,
        y: slerpTrackY,
        radius: 8,
        label: `t=${state.sim.slerpT.toFixed(2)}`
      });
    }
    if (showAlign) {
      candidates.push({
        id: "alignIter",
        x: rInnerX + iterFrac * rInnerW,
        y: iterTrackY,
        radius: 8,
        label: `k=${Math.round(state.sim.alignIter)}`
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
      sim.slerpT = clamp((ctx.x - g.slerpX0) / Math.max(40, g.slerpW), 0, 1);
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
    const { left, right } = computeLayout(safe, showGimbal, showAlign);
    const rollRad = (Number(state.params.rollDeg ?? 25) * Math.PI) / 180;
    const pitchRad = (state.sim.pitchDeg * Math.PI) / 180;
    const yawRad = (Number(state.params.yawDeg ?? 40) * Math.PI) / 180;
    const shortestArc = Boolean(state.params.shortestArc ?? true);

    // ------------------------------------------------------------------------
    // LEFT PANEL: 3D Isometric Gimbal (+ SLERP Hemisphere Arc when revealed)
    // ------------------------------------------------------------------------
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

      const jac = eulerZyxJacobian(rollRad, pitchRad);
      const gimbalLocked = Math.abs(jac.det) < 0.14;

      const gCx = lInner.cx;
      const gCy = showSlerp
        ? lInner.y + Math.max(76, (lInner.h - 130) * 0.46)
        : lInner.y + Math.max(88, (lInner.h - 56) * 0.48);
      const gScale = showSlerp
        ? clamp(Math.min(lInner.w * 0.28, (lInner.h - 135) * 0.48), 42, 108)
        : clamp(Math.min(lInner.w * 0.24, (lInner.h - 68) * 0.45), 52, 128);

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
          const [px, py] = projectIso(world, gCx, gCy, gScale);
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

      const axes: { v: Vec3; color: string; lbl: string }[] = [
        { v: [0.58, 0, 0], color: PALETTE.red, lbl: "x" },
        { v: [0, 0.58, 0], color: PALETTE.green, lbl: "y" },
        { v: [0, 0, 0.58], color: PALETTE.blue, lbl: "z" }
      ];
      for (const ax of axes) {
        const tip = mat3Vec(Rzyx, ax.v);
        const [tx, ty] = projectIso(tip, gCx, gCy, gScale);
        drawArrow(ctx, gCx, gCy, tx, ty, { color: ax.color, lineWidth: 2.1, headLen: 6 });
      }

      drawBadge(
        ctx,
        gimbalLocked
          ? `GIMBAL LOCK! det E = ${jac.det.toFixed(3)}`
          : `det E = ${jac.det.toFixed(3)} · κ = ${jac.condNumber > 99 ? ">99" : jac.condNumber.toFixed(1)}`,
        lInner.cx,
        lInner.y + 12,
        gimbalLocked ? PALETTE.red : PALETTE.blue
      );

      // Pitch slider track on canvas
      const pitchTrackY = showSlerp ? left.y + left.h - 108 : left.y + left.h - 32;
      const trackX0 = left.x + 14;
      const trackW = Math.max(40, left.w - 28);
      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(trackX0, pitchTrackY);
      ctx.lineTo(trackX0 + trackW, pitchTrackY);
      ctx.stroke();
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText("Pitch θ (−90°..+90°)", trackX0, pitchTrackY - 14);
      ctx.restore();

      // SLERP Hemisphere visualization box at bottom of left panel
      if (showSlerp) {
        const slerpBoxY = left.y + left.h - 86;
        const slerpBoxH = 74;
        drawRoundedBox(ctx, trackX0 - 2, slerpBoxY, trackW + 4, slerpBoxH, 8, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1
        });

        const slerp = computeSlerpState(state.sim.slerpT, shortestArc);
        ctx.save();
        ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = slerp.pathAngleDeg > 180 ? PALETTE.orange : PALETTE.purple;
        ctx.textAlign = "left";
        ctx.fillText(
          slerp.flipped
            ? `SLERP Shortest-Arc (q₁ flipped · ${slerp.pathAngleDeg.toFixed(0)}°)`
            : `SLERP ${shortestArc ? "Geodesic" : "Long Double-Cover"} (${slerp.pathAngleDeg.toFixed(0)}°)`,
          trackX0 + 8,
          slerpBoxY + 14
        );

        const slerpTrackY = left.y + left.h - 32;
        ctx.strokeStyle = slerp.pathAngleDeg > 180 ? PALETTE.orange : PALETTE.purple;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(trackX0 + 6, slerpTrackY);
        ctx.lineTo(trackX0 + trackW - 6, slerpTrackY);
        ctx.stroke();

        // Compact S³ great-circle indicator on top-right of SLERP box when full-width
        if (!showAlign && trackW > 240) {
          const arcCx = trackX0 + trackW - 44;
          const arcCy = slerpBoxY + 28;
          const arcR = 16;
          ctx.beginPath();
          ctx.arc(arcCx, arcCy, arcR, 0, Math.PI * 2);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 1.2;
          ctx.stroke();

          // Highlight active path arc (short < 180° vs long > 240° detour)
          const a0 = -Math.PI * 0.78;
          const span = (slerp.pathAngleDeg * Math.PI) / 180;
          ctx.beginPath();
          ctx.arc(arcCx, arcCy, arcR, a0, a0 + (slerp.pathAngleDeg > 180 ? -span : span), slerp.pathAngleDeg > 180);
          ctx.strokeStyle = slerp.pathAngleDeg > 180 ? PALETTE.orange : PALETTE.purple;
          ctx.lineWidth = 2.4;
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    // ------------------------------------------------------------------------
    // RIGHT PANEL: 6-Point SE(3) Alignment (Euclidean GD vs se(3) GN)
    // ------------------------------------------------------------------------
    if (showAlign) {
      const rInner = drawPanelFrame(
        ctx,
        right.x,
        right.y,
        right.w,
        right.h,
        "6-Pt 3D Alignment: Euc GD vs se(3) GN",
        "T ← exp(δξ^) T",
        PALETTE.green
      );

      const iter = clamp(Math.round(state.sim.alignIter), 0, state.sim.alignment.lieGnHistory.length - 1);
      const eucState = state.sim.alignment.euclideanHistory[iter];
      const lieState = state.sim.alignment.lieGnHistory[iter];
      const tgtPts = state.sim.alignment.targetPoints;

      const aCx = rInner.cx;
      const aCy = rInner.y + Math.max(82, (rInner.h - 90) * 0.48);
      const aScale = clamp(Math.min(rInner.w * 0.22, (rInner.h - 92) * 0.36), 34, 102);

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

      drawPillLabel(
        ctx,
        `Euc GD ||MᵀM−I||=${eucState.orthoErr.toFixed(2)}`,
        rInner.x + rInner.w * 0.28,
        rInner.y + 12,
        { color: PALETTE.orange, border: PALETTE.orange + "66" }
      );
      drawPillLabel(
        ctx,
        `se(3) GN RMS=${lieState.rmsErr.toFixed(3)}m`,
        rInner.x + rInner.w * 0.75,
        rInner.y + 12,
        { color: PALETTE.green, border: PALETTE.green + "66" }
      );

      const rotEx = rodriguesExp([0.0001, 0, 0]);
      const expTrace = ((rotEx[0][0] + rotEx[1][1] + rotEx[2][2] - 1) * 0.5).toFixed(6);

      const iterTrackY = right.y + right.h - 32;
      const rTrackX0 = right.x + 16;
      const rTrackW = Math.max(40, right.w - 32);
      ctx.save();
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(
        `GN Step k=${iter}/12 · Taylor cos θ≈${expTrace}`,
        rTrackX0,
        iterTrackY - 36
      );
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(rTrackX0, iterTrackY);
      ctx.lineTo(rTrackX0 + rTrackW, iterTrackY);
      ctx.stroke();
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
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY: -17
      });
    }
  },
  Inspector: Lab44Inspector
};
