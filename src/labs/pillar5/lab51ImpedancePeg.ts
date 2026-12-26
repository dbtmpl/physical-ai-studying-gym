import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  PointerCtx,
  SafeRect
} from "../../types/lab";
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
  inverseKinematics2Link,
  jacobian2Link,
  jointTorquesFromForce,
  simulatePegInHole,
  type PegImpedanceResult
} from "../../sim/embodiedVla";

export interface PegSimState {
  progress: number; // 0..1 insertion stroke
  holdTimer: number;
  wristDx: number; // meters offset dragged by user
  wristDy: number;
  offsetMm: number;
  lastParamOffsetMm: number;
  lastEval: PegImpedanceResult;
}

function syncOffsetFromParams(sim: PegSimState, params: LabParams): number {
  const pOff = Number(params.offsetMm ?? 2.2);
  if (Math.abs(pOff - sim.lastParamOffsetMm) > 1e-6) {
    sim.offsetMm = pOff;
    sim.lastParamOffsetMm = pOff;
  }
  return sim.offsetMm;
}

function evaluatePegAndArm(sim: PegSimState, params: LabParams) {
  const offsetMm = syncOffsetFromParams(sim, params);
  const kx = Number(params.kx ?? 160);
  const kz = Number(params.kz ?? 950);
  const friction = Number(params.friction ?? 0.22);

  const peg = simulatePegInHole({ offsetMm, kx, kz, friction }, sim.progress);
  sim.lastEval = peg;

  // Map peg tip trajectory into 2-link arm workspace (meters relative to shoulder)
  const nominalWristX = 0.44 + sim.wristDx;
  const nominalWristY = 0.16 + sim.wristDy - (peg.finalDepthMm / 1000) * 2.2;
  const ik = inverseKinematics2Link(nominalWristX, nominalWristY, 0.42, 0.38, true);
  const J = jacobian2Link(ik.q1, ik.q2, 0.42, 0.38);

  // External reaction force on end-effector (opposes insertion: -fx lateral, +fz upward)
  const fxExt = -peg.fxN;
  const fyExt = peg.fzN;
  const torques = jointTorquesFromForce(J, fxExt, fyExt);

  return { peg, ik, J, torques, offsetMm, kx, kz, friction };
}

const PegInspector: React.FC<LabInspectorProps<PegSimState>> = ({ sim, params }) => {
  const { peg, torques } = evaluatePegAndArm(sim, params);
  const W = 276;
  const H = 132;
  const padL = 32;
  const padR = 12;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxZ = 36;
  const maxF = 350;

  const toX = (z: number) => padL + (clamp(z, 0, maxZ) / maxZ) * plotW;
  const toY = (f: number) => padT + plotH - (clamp(f, 0, maxF) / maxF) * plotH;

  const pathD = peg.curve
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${toX(pt.zMm).toFixed(1)} ${toY(pt.forceN).toFixed(1)}`)
    .join(" ");

  const jamY = toY(peg.safetyThresholdN);
  const curZ = peg.finalDepthMm;
  const curX = toX(curZ);
  const curY = toY(peg.currentForceN);
  const strokeColor = peg.jammed ? PALETTE.red : PALETTE.green;

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
      "Insertion Depth z vs Contact Force ||F_ext||"
    ),
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      // 100 N Jam limit dashed line
      React.createElement("line", {
        x1: padL,
        y1: jamY,
        x2: W - padR,
        y2: jamY,
        stroke: PALETTE.red,
        strokeWidth: 1.2,
        strokeDasharray: "4 3"
      }),
      React.createElement(
        "text",
        {
          x: W - padR - 2,
          y: jamY - 4,
          textAnchor: "end",
          fontSize: 9,
          fontWeight: 700,
          fill: PALETTE.red
        },
        "100 N Safety Jam Limit"
      ),
      // Axes
      React.createElement("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + plotH,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT + plotH,
        x2: W - padR,
        y2: padT + plotH,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      // Y labels
      React.createElement(
        "text",
        { x: padL - 4, y: padT + 4, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "350N"
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + plotH, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "0"
      ),
      // X labels
      React.createElement(
        "text",
        { x: padL, y: H - 7, textAnchor: "start", fontSize: 8.5, fill: PALETTE.sub },
        "0 mm"
      ),
      React.createElement(
        "text",
        { x: W - padR, y: H - 7, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "36 mm"
      ),
      // Curve
      React.createElement("path", {
        d: pathD,
        fill: "none",
        stroke: strokeColor,
        strokeWidth: 2.2,
        strokeLinecap: "round"
      }),
      // Current marker
      React.createElement("circle", {
        cx: curX,
        cy: curY,
        r: 4.5,
        fill: "#ffffff",
        stroke: strokeColor,
        strokeWidth: 2.2
      })
    ),
    // Joint Torque Bars (τ = J^T F)
    React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "5px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
        "Joint Torques τ = Jᵀ(q) F_ext"
      ),
      ...[
        { label: "Shoulder τ₁", val: torques.tau1, maxAbs: 120, color: PALETTE.blue },
        { label: "Elbow τ₂", val: torques.tau2, maxAbs: 70, color: PALETTE.purple }
      ].map((row, idx) => {
        const isZero = Math.abs(row.val) < 1e-3;
        const halfPct = isZero ? 0 : clamp((Math.abs(row.val) / row.maxAbs) * 50, 0, 50);
        const leftPct = row.val >= 0 ? 50 : 50 - halfPct;
        return React.createElement(
          "div",
          { key: idx, style: { display: "flex", alignItems: "center", gap: "8px", fontSize: "10.5px" } },
          React.createElement("span", { style: { width: "74px", color: PALETTE.ink, fontWeight: 600 } }, row.label),
          React.createElement(
            "div",
            {
              style: {
                position: "relative",
                flex: 1,
                height: "8px",
                background: PALETTE.soft,
                borderRadius: "4px",
                overflow: "hidden"
              }
            },
            React.createElement("div", {
              style: {
                position: "absolute",
                left: "50%",
                top: 0,
                bottom: 0,
                width: "1px",
                background: PALETTE.mute
              }
            }),
            React.createElement("div", {
              style: {
                position: "absolute",
                left: `${leftPct}%`,
                top: 0,
                width: `${halfPct}%`,
                height: "100%",
                background: row.color,
                borderRadius: "2px"
              }
            })
          ),
          React.createElement(
            "span",
            { style: { width: "54px", textAlign: "right", fontFamily: "monospace", fontWeight: 600 } },
            `${row.val.toFixed(1)} N·m`
          )
        );
      })
    )
  );
};

export const lab51ImpedancePeg: LabDefinition<PegSimState> = {
  slug: "impedance-peg-in-hole",
  code: "5.1",
  pillarId: "pillar5",
  title: "Impedance Control & Peg-in-Hole Physics",
  shortTitle: "Impedance & CompVLA",
  subtitle:
    "2-link planar Jacobian τ = JᵀF, chamfer friction cones, and Hogan variable impedance compliance vs stiff VLA jamming.",
  tags: ["Physics Theory", "Robotics", "2026 Frontier"],
  previewKind: "peg",
  controlsSummary: "Drag Socket Offset ε_x & Wrist Target · Tune K_x, K_z, μ",
  landmarkPapers: ["hogan1985", "compvla2026", "fact2026"],
  hasTransport: true,
  defaultParams: {
    kx: 160,
    kz: 950,
    friction: 0.22,
    offsetMm: 2.2
  },
  controls: [
    {
      kind: "slider",
      key: "kx",
      label: "Lateral Stiffness K_x",
      min: 50,
      max: 4000,
      step: 25,
      unit: "N/m"
    },
    {
      kind: "slider",
      key: "kz",
      label: "Axial Stiffness K_z",
      min: 100,
      max: 2500,
      step: 25,
      unit: "N/m"
    },
    {
      kind: "slider",
      key: "friction",
      label: "Friction μ",
      min: 0.05,
      max: 0.55,
      step: 0.01
    },
    {
      kind: "slider",
      key: "offsetMm",
      label: "Socket Offset ε_x",
      min: 0,
      max: 5.0,
      step: 0.1,
      unit: "mm"
    }
  ],
  presets: [
    {
      id: "stiff-vla",
      label: "Stiff Vision-Only VLA",
      description: "High lateral gain K_x=3400 N/m locks on 2.2 mm chamfer error and spikes > 150 N.",
      params: { kx: 3400, kz: 1800, friction: 0.22, offsetMm: 2.2 }
    },
    {
      id: "compvla",
      label: "CompVLA Compliant",
      description: "Soft lateral K_x=140 N/m yields smoothly down the chamfer into the bore.",
      params: { kx: 140, kz: 950, friction: 0.22, offsetMm: 2.2 }
    },
    {
      id: "high-friction-jam",
      label: "High-Friction Jam",
      description: "Excessive μ=0.48 breaches the friction cone and wedges even moderate compliance.",
      params: { kx: 480, kz: 1300, friction: 0.48, offsetMm: 2.4 }
    }
  ],
  introPages: [
    {
      id: "intro-1-rigid-jam",
      kicker: "Contact & Impedance",
      title: "Why Rigid Position Control Jams on Millimeter Contact",
      body: "Try sliding a wooden peg into a tight hole with your eyes closed: lock your wrist rigid and a tiny `2 mm` miss jams solid against the rim. On screen right now is a 2-link robot arm pressing a peg into a socket with an angled bevel (**chamfer**) around its opening, under stiff position gains (`K_x = 3200 N/m`, `K_z = 1800 N/m`). Notice how the narrow orange oval around the peg tip and the red force arrow spike past `100 N` into a hard jam.",
      callout: "Rigid high-gain control turns a 2 mm vision offset ε_x into a >100 N mechanical jam.",
      presetPatch: { kx: 3200, kz: 1800, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.55, ny: 0.54 }
    },
    {
      id: "intro-2-soft-yield",
      kicker: "Passive & Active Yield",
      title: "Letting the Chamfer Guide a Soft Sideways Wrist",
      body: "Now watch the exact same `2.2 mm` miss when sideways stiffness drops to `K_x = 140 N/m` while downward push stays firm (`K_z = 950 N/m`). Early factories achieved this with passive spring-loaded **Remote Center of Compliance (`RCC`)** wrists that flexed sideways on contact. That directional softness (**anisotropic** stiffness: soft horizontally, firm vertically) lets the angled chamfer steer the peg smoothly into the bore.",
      callout: "Soft sideways compliance turns the same 2 mm misalignment into a clean sub-5 N slide.",
      presetPatch: { kx: 140, kz: 950, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.55, ny: 0.54 }
    },
    {
      id: "intro-3-jacobian",
      kicker: "Static Mechanics",
      title: "Mapping Wrist Forces Back to Shoulder and Elbow Torques",
      body: "Because robot motors sit back at the shoulder (`q₁`) and elbow (`q₂`) rather than inside the fingertip, software must convert any desired **Cartesian** tip force `F_ext` into motor torques `τ` (measured in newton-meters `N·m`, force times lever arm). Moving joints by `dq` shifts the wrist by `dx = J(q) dq` via the posture-dependent **geometric Jacobian** `J(q)`. Equating mechanical virtual work (`τᵀ dq = F_extᵀ dx`) yields `τ = Jᵀ(q) F_ext`, drawn by the blue and purple joint torque arcs.",
      callout: "Changing joint posture reshapes Jacobian lever arms, shifting how one tip force loads each motor.",
      presetPatch: { kx: 1800, kz: 950, friction: 0.22, offsetMm: 2.5 },
      visibleLayers: ["arm"],
      focusHandles: [],
      hudIndices: [4, 2],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.52 }
    },
    {
      id: "intro-4-impedance",
      kicker: "Hogan Impedance Control",
      title: "Reading the Anisotropic Compliance Ellipse",
      body: "Instead of rigid position tracking, **Hogan Cartesian impedance** commands the wrist like a programmable spring-damper: `F = K(x_d - x) + D(v_d - v)`, where `x_d` and `v_d` are target pose and velocity, `K` sets spring stiffness, and damping `D` absorbs bounce. The dashed oval around the peg tip is a **compliance ellipse** (radius proportional to `1/√K`): wide green sideways means soft yield, while narrow orange means stiff resistance.",
      callout: "Wide compliance ellipse axes indicate soft directions (low K); narrow axes indicate rigid resistance (high K).",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    },
    {
      id: "intro-5-friction-cone",
      kicker: "Contact Friction Limit",
      title: "The Coulomb Friction Cone and Surface Grip μ",
      body: "Soft springs alone cannot slide past rough surfaces. In the top-right inset card, the **Coulomb friction cone** compares normal wall force `F_n` (pressing into the surface) against tangential drag `F_t` (resisting motion along it), bounded by friction coefficient `μ` (`|F_t| < μ |F_n|`) and cone half-angle `θ_cone = arctan μ`. When the push vector leans inside the green cone, the peg glides; when high `μ` pushes it outside, friction locks the peg.",
      callout: "Staying inside the friction cone guarantees sliding; crossing its boundary triggers a stick or wedge lock.",
      presetPatch: { kx: 420, kz: 1200, friction: 0.48, offsetMm: 2.4 },
      visibleLayers: ["arm", "peg", "cone"],
      focusHandles: [],
      hudIndices: [1, 3],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.58, ny: 0.50 }
    },
    {
      id: "intro-6-compvla-fact",
      kicker: "2026 Force-Aware VLAs",
      title: "Preview: Adaptive Compliance and Wrench-History VLAs",
      body: "Next in Lab 5.2 we will build Vision-Language-Action (**`VLA`**) robot policies that turn camera images and text into motion chunks via **flow denoising** (iteratively refining random noise into smooth trajectories). In tight assembly, **CompVLA** predicts directional stiffness `(K_x, K_z)` online so the wrist softens right before contact. **FACT** feeds high-rate **wrist wrench** history (recent 6D force and torque readings `F_{t-H:t}`) into that flow loop to keep forces under `5 N`.",
      callout: "Pairing online stiffness shaping (CompVLA) with wrist wrench history (FACT) prevents contact jams.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.56, ny: 0.52 }
    }
  ],
  steps: [
    {
      id: "jacobian-virtual-work",
      title: "Geometric Jacobian & Joint Torque Mapping",
      body: "Before tuning compliance at the peg tip, we map tip forces back to the arm's joint motors. A geometric Jacobian `J(q)` links shoulder/elbow velocities `(q̇₁, q̇₂)` to tip velocity (`dx = J dq`), and virtual work proves its transpose `τ = Jᵀ(q) F_ext` converts Cartesian wrist force into motor torques (`N·m`). Drag **Wrist Target** to bend the elbow and watch blue and purple torque arcs redistribute.",
      tryPrompt:
        "Drag the blue Wrist Target handle around the workspace to bend the elbow and watch shoulder and elbow torques redistribute.",
      presetPatch: { kx: 1800, kz: 950, friction: 0.22, offsetMm: 2.5 },
      visibleControls: ["offsetMm"],
      visibleLayers: ["arm"],
      focusHandles: ["wrist"],
      hudIndices: [4, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.52, ny: 0.52 },
      goal: {
        prompt: "Drag the Wrist Target at least 6 cm to shift the shoulder-to-elbow torque ratio",
        check: (sim) => Math.hypot(sim.wristDx, sim.wristDy) >= 0.06,
        progressText: (sim, params) => {
          const dispCm = Math.hypot(sim.wristDx, sim.wristDy) * 100;
          const { torques } = evaluatePegAndArm(sim, params);
          const ratio = Math.abs(torques.tau1) / Math.max(0.2, Math.abs(torques.tau2));
          return `Wrist Δ = ${dispCm.toFixed(1)} / 6.0 cm · |τ₁/τ₂| = ${ratio.toFixed(2)}`;
        },
        insight:
          "Changing posture alters the Jacobian lever arms, redistributing how a single tip force loads each joint."
      },
      whyExplanation:
        "Moving the wrist changed the geometric lever arms connecting the end-effector to the shoulder and elbow joints, shifting how the same tip force loads each motor. Torque-controlled manipulators rely on this posture-dependent mapping to convert desired wrist wrenches into safe motor commands without overloading one joint.",
      takeaway:
        "End-effector contact forces map to joint torques through the transpose of the posture-dependent Jacobian.",
      formalization: {
        label: "Virtual Work & Jacobian Transpose",
        formula: "\\tau = J^\\top(q)\\, F_{\\text{ext}}, \\qquad \\tau^\\top \\dot{q} = F_{\\text{ext}}^\\top \\dot{x}",
        note: "Equating mechanical virtual work across joint space $q = (q_1, q_2)^\\top$ and Cartesian space $x$ maps contact wrenches to motor torques without free-body decomposition [@hogan1985].",
        citations: ["hogan1985"]
      }
    },
    {
      id: "stiff-vla-jam",
      title: "Why Stiff Vision-Only VLAs Jam",
      bridgePages: [
        {
          id: "bridge-jac-to-impedance",
          kicker: "Concept Bridge",
          title: "Turning Free-Space Torques Into Directional Wrist Springs",
          body: "Step 1 showed how Jᵀ(q) translates any Cartesian force into joint motor torques. Now plug Hogan's virtual spring-damper F = K(x_d − x) + D(v_d − v) into that law! When vision predicts a target slightly off-center (2.2 mm), stiff sideways gain K_x fights the angled chamfer violently and spikes contact force past 100 N. Softening K_x turns that rigid collision into a gentle self-centering slide.",
          callout: "Keep K_x soft sideways to absorb calibration error while keeping axial K_z firm enough to seat the peg.",
          presetPatch: { kx: 2400, kz: 1600, friction: 0.22, offsetMm: 2.2 },
          visibleLayers: ["arm", "peg"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
        }
      ],
      body: "Now that joint torques reflect tip forces, we insert the chamfered peg into the socket to see how stiffness shapes contact. Lateral stiffness `K_x` controls how strongly the wrist resists sideways deflection when hitting the angled rim. Under rigid orange gains, the `2.2 mm` offset wedges the peg and drives the red force arrow past `100 N`. Lower `K_x <= 400 N/m` to glide home.",
      tryPrompt:
        "Lower Lateral Stiffness K_x to 400 N/m or below so the wrist yields laterally down the chamfer into the bore.",
      presetPatch: { kx: 2600, kz: 1600, friction: 0.22, offsetMm: 2.2 },
      visibleControls: ["kx", "offsetMm"],
      visibleLayers: ["arm", "peg"],
      focusHandles: ["socket", "wrist"],
      hudIndices: [0, 1, 2, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.16, nx: 0.58, ny: 0.56 },
      goal: {
        prompt: "Lower Lateral Stiffness K_x ≤ 400 N/m to clear the chamfer jam",
        check: (sim, params) => {
          const { peg, kx } = evaluatePegAndArm(sim, params);
          return kx <= 400 && !peg.jammed;
        },
        progressText: (sim, params) => {
          const { peg, kx } = evaluatePegAndArm(sim, params);
          return `K_x = ${kx} N/m (target ≤ 400) · Peak F = ${peg.peakForceN.toFixed(0)} N`;
        },
        insight:
          "Soft lateral stiffness converts a geometric misalignment into gentle sliding instead of a hard collision."
      },
      whyExplanation:
        "Softening the sideways stiffness let the peg yield laterally along the angled chamfer instead of fighting the rigid socket wall. That single mechanical adjustment keeps contact forces well below the 100 N safety limit, illustrating Hogan's impedance principle for robust contact assembly.",
      takeaway:
        "Lowering lateral stiffness prevents rigid chamfer wedging when millimeter calibration errors occur.",
      formalization: {
        label: "Hogan Cartesian Impedance Law",
        formula: "F = K(x_d - x) + D(\\dot{x}_d - \\dot{x}), \\qquad K = \\operatorname{diag}(K_x, K_z)",
        note: "An anisotropic compliance ellipse ($1/\\sqrt{K}$, wide laterally for soft $K_x$ and narrow axially for firm $K_z$) absorbs chamfer misalignment before forces exceed $100\\,\\text{N}$ [@hogan1985].",
        citations: ["hogan1985"]
      }
    },
    {
      id: "friction-cone-wedge",
      title: "Coulomb Friction Cone Wedging Limit",
      bridgePages: [
        {
          id: "bridge-impedance-to-cone",
          kicker: "Concept Bridge",
          title: "Why Surface Friction Sets a Hard Limit on Passive Springs",
          body: "Step 2 showed that lowering sideways spring gain K_x lets a peg glide smoothly down an angled chamfer. Once the peg enters the hole, however, tiny tilt torques create two-point rim wedging where opposite corners pinch diagonally against the bore walls. The new top-right Coulomb friction cone card visualizes |F_t| < μ |F_n|: if friction μ climbs too high, tangential drag overpowers the downward push and locks the peg.",
          callout: "Raise μ toward 0.45 next to watch the force vector break out of the sliding cone into a two-point wedge lock.",
          presetPatch: { kx: 420, kz: 1200, friction: 0.22, offsetMm: 2.4 },
          visibleLayers: ["arm", "peg", "cone"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.60, ny: 0.48 }
        }
      ],
      body: "Even with soft lateral compliance from Step 2, surface friction `μ` sets a hard physical boundary on sliding. The Coulomb friction cone (`θ_cone = arctan μ`) bounds the steepest force angle that glides down a wall before tangential drag locks the part. Look at the top-right cone inset: push `μ >= 0.45` until two-point rim contact turns the peg red.",
      tryPrompt:
        "Push Friction μ up to 0.45 or higher to breach the friction cone and trigger a wedge lock, then answer the Concept Check.",
      presetPatch: { kx: 420, kz: 1200, friction: 0.22, offsetMm: 2.4 },
      visibleControls: ["friction", "kx", "offsetMm"],
      visibleLayers: ["arm", "peg", "cone"],
      focusHandles: ["socket"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.08, nx: 0.60, ny: 0.48 },
      goal: {
        prompt: "Raise Friction μ ≥ 0.45 to breach the sliding cone and wedge the peg",
        check: (sim, params) => {
          const { peg, friction } = evaluatePegAndArm(sim, params);
          return friction >= 0.45 && peg.jammed;
        },
        progressText: (sim, params) => {
          const { peg, friction } = evaluatePegAndArm(sim, params);
          return `μ = ${friction.toFixed(2)} / 0.45 · ${peg.jammed ? "WEDGE LOCKED ✓" : "Sliding cleanly"}`;
        },
        insight:
          "High surface friction turns lateral wall contact into an unyielding axial brake that jams insertion."
      },
      whyExplanation:
        "Raising surface friction widened the sticking boundary until tangential drag overpowered the downward insertion force and pinned the peg between opposing walls. In real factories, dry rubber or scratched metal creates the exact same wedge lock, proving passive compliance alone cannot unstick a bound part without active force feedback.",
      microCheck: {
        question:
          "During a misaligned peg-in-hole insertion, why does high friction μ ≥ 0.45 wedge the peg even under moderate compliance?",
        options: [
          "Tangential friction drag exceeds the chamfer sliding cone, locking opposite bore edges under tilt moments",
          "High friction forces the manipulator Jacobian J(q) to become singular",
          "Increasing μ shrinks the lateral compliance ellipse radius along K_x",
          "High friction reverses gravity along the vertical insertion axis"
        ],
        correctIndex: 0,
        hint: "Watch the Friction Cone inset card: compare the resultant force angle against the cone boundary |F_t| = μ |F_n|.",
        explanation:
          "Sliding along the chamfer requires |F_t| < μ |F_n|; once μ is large enough that tangential resistance balances the downward drive, two-point rim contact locks the peg."
      },
      takeaway:
        "Breaching the Coulomb friction cone locks the peg in two-point wedging even when compliance is moderate.",
      formalization: {
        label: "Coulomb Friction Cone & Sliding Condition",
        formula: "|F_t| < \\mu\\, |F_n|, \\qquad \\theta_{\\text{cone}} = \\arctan(\\mu)",
        note: "When contact forces fall outside the chamfer sliding cone or trigger two-point bore pinning, passive stiffness cannot unstick the peg without force-history feedback [@hogan1985; @fact2026].",
        citations: ["hogan1985", "fact2026"]
      }
    },
    {
      id: "fact-compvla",
      title: "CompVLA Compliance & FACT Force-Flow",
      bridgePages: [
        {
          id: "bridge-wedge-to-compvla",
          kicker: "Concept Bridge",
          title: "Teaching Vision-Language-Action Policies to Modulate Stiffness",
          body: "Passive fixed gains always compromise: stiff enough for free-space speed, yet too rigid for contact. Two 2026 architectures close this gap directly inside the policy. CompVLA outputs variable stiffness targets (x_d, K_x, K_z) so the wrist softens right before touching a chamfer. FACT feeds recent wrist wrench history F_{t-H:t} into flow denoising so the arm backs off or twists cleanly before forces spike.",
          callout: "Tune both K_x and K_z down next to turn a violent >100 N collision into a smooth sub-5 N insertion.",
          presetPatch: { kx: 1600, kz: 1500, friction: 0.22, offsetMm: 2.2 },
          visibleLayers: ["arm", "peg", "cone"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.56, ny: 0.52 }
        }
      ],
      body: "Those three mechanical limits (joint leverage, lateral stiffness, and friction cones) explain why rigid vision-only policies fail in assembly. **CompVLA** predicts variable stiffness online to soften sideways contact, while **FACT** conditions flow denoising on wrist wrench history. Tune `K_x <= 220 N/m` and `K_z <= 1200 N/m` for a green sub-`5 N` slide.",
      tryPrompt:
        "Tune K_x ≤ 220 N/m and moderate K_z ≤ 1200 N/m so the compliant peg clears the chamfer and slides cleanly under 5 N.",
      presetPatch: { kx: 2200, kz: 1600, friction: 0.22, offsetMm: 2.2 },
      visibleControls: ["kx", "kz", "offsetMm"],
      visibleLayers: ["arm", "peg", "cone"],
      focusHandles: ["socket", "wrist"],
      hudIndices: [0, 2, 1, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 },
      goal: {
        prompt: "Tune K_x ≤ 220 N/m and K_z ≤ 1200 N/m for clean sliding (< 5 N)",
        check: (sim, params) => {
          const { peg, kx, kz } = evaluatePegAndArm(sim, params);
          return kx <= 220 && kz <= 1200 && !peg.jammed && peg.finalDepthMm >= 13 && peg.currentForceN < 5;
        },
        progressText: (sim, params) => {
          const { peg, kx, kz } = evaluatePegAndArm(sim, params);
          return `K_x=${kx}, K_z=${kz} · z=${peg.finalDepthMm.toFixed(0)}mm · Live F=${peg.currentForceN.toFixed(1)} N`;
        },
        insight:
          "Paired compliance shaping and force-aware flow schedules turn violent impacts into sub-5 N insertions."
      },
      whyExplanation:
        "Balancing low lateral stiffness with controlled downward stiffness let the peg center itself softly before sliding deep into the bore at under 5 N. Frontier 2026 robotics models combine this adaptive stiffness shaping with force-history flow conditioning so fine assembly works reliably despite visual noise.",
      takeaway:
        "CompVLA adapts anisotropic stiffness online, while FACT adds force-history conditioning and late-step flow precision.",
      formalization: {
        label: "Variable Compliance Policy Output (CompVLA & FACT)",
        formula: "\\pi_\\theta(o_t, F_{t-H:t}) \\mapsto (x_d, K_x, K_z), \\qquad \\tau = J^\\top(q)\\!\\left[K(x_d - x) + D(\\dot{x}_d - \\dot{x})\\right]",
        note: "CompVLA [@compvla2026] softens $K_x$ upon chamfer contact, whereas FACT [@fact2026] conditions flow denoising on high-rate wrist wrench history near flow completion $\\tau \\to 1$ (explored in Lab 5.2).",
        citations: ["compvla2026", "fact2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab51-q1",
      kicker: "Concept Check",
      title: "Virtual Work and the Transpose Jacobian",
      question:
        "How does a torque-controlled 2-link robot convert a desired Cartesian contact force F_ext at the peg tip into shoulder and elbow motor torques τ?",
      options: [
        "Multiply by the Jacobian inverse: τ = J⁻¹(q) F_ext.",
        "Multiply by the Jacobian transpose: τ = Jᵀ(q) F_ext, derived from virtual work τᵀ dq = F_extᵀ dx.",
        "Divide F_ext equally across both joints regardless of posture.",
        "Set motor torques strictly proportional to lateral stiffness K_x."
      ],
      correctIndex: 1,
      hint: "Equate joint-space power τᵀ dq with tip-space power F_extᵀ (J dq).",
      explanation:
        "By conservation of virtual mechanical work, τ = Jᵀ(q) F_ext maps end-effector wrenches directly into posture-dependent joint torques.",
      presetPatch: { kx: 1800, kz: 950, friction: 0.22, offsetMm: 2.5 },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab51-q2",
      kicker: "Concept Check",
      title: "Why Anisotropic Stiffness Beats Rigid Position Gains",
      question:
        "When inserting a chamfered peg with a 2 mm vision error, which stiffness profile prevents violent rim jamming while still pushing downward into the bore?",
      options: [
        "Very stiff sideways (K_x = 3400 N/m) and zero downward stiffness (K_z = 0).",
        "Infinite stiffness in every direction to overpower the socket wall.",
        "Soft laterally (low K_x) so the wrist yields down the chamfer, and moderately firm axially (K_z) to seat the peg.",
        "Zero stiffness in all axes so the peg drops under gravity only."
      ],
      correctIndex: 2,
      hint: "Compare which direction absorbs misalignment error versus which drives insertion depth.",
      explanation:
        "Low lateral stiffness K_x converts positional offset into gentle self-centering sliding along the chamfer without spiking contact force past 100 N.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    },
    {
      id: "lab51-q3",
      kicker: "Concept Check",
      title: "Coulomb Friction Cone Sliding Threshold",
      question:
        "What half-angle θ_cone defines the Coulomb friction cone where contact forces can slide without locking?",
      options: [
        "θ_cone = 90° independent of material roughness.",
        "θ_cone = sin(μ).",
        "θ_cone = 1 / μ.",
        "θ_cone = arctan(μ), bounding tangential force by |F_t| < μ |F_n|."
      ],
      correctIndex: 3,
      hint: "Take the ratio |F_t| / |F_n| = tan(θ_cone) at the sliding limit μ.",
      explanation:
        "When force angle exceeds arctan(μ), tangential friction matches or beats the normal-weighted limit, transitioning into sticking or two-point wedge lock.",
      presetPatch: { kx: 420, kz: 1200, friction: 0.48, offsetMm: 2.4 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.08, nx: 0.6, ny: 0.48 }
    },
    {
      id: "lab51-q4",
      kicker: "Concept Check",
      title: "Why Pure Vision VLAs Struggle With Tight Assembly",
      question:
        "Why does a vision-only VLA commanding stiff position targets often jam or fault motor breakers during peg-in-hole insertion?",
      options: [
        "Even a 2 mm camera error multiplied by high stiffness K_x creates >100 N reaction spikes before visual frames can react.",
        "Vision encoders ignore all vertical insertion depth.",
        "Rigid position controllers always have μ = 0.",
        "Cameras cannot observe chamfered sockets from above."
      ],
      correctIndex: 0,
      hint: "Compute F = K_x * Δx for K_x = 3400 N/m and Δx = 0.002 m.",
      explanation:
        "High stiffness turns tiny calibration or perception noise into severe contact impulses far faster than low-rate visual feedback loops can correct.",
      presetPatch: { kx: 3400, kz: 1800, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.16, nx: 0.6, ny: 0.52 }
    },
    {
      id: "lab51-q5",
      kicker: "Concept Check",
      title: "How CompVLA and FACT Complement Each Other",
      question:
        "How do CompVLA and FACT extend standard VLAs to handle contact-rich insertion robustly?",
      options: [
        "Both remove the robot arm's force sensors and double position stiffness.",
        "CompVLA adapts anisotropic stiffness gains (K_x, K_z) online, while FACT conditions flow-matching denoising on recent wrist wrench history.",
        "CompVLA replaces flow matching with 256-bin discrete joint tokens.",
        "FACT disables lateral motion whenever friction exceeds 0.1."
      ],
      correctIndex: 1,
      hint: "Check the two inputs and outputs inside π_θ(o_t, F_{t-H:t}) -> (x_d, K_x, K_z).",
      explanation:
        "Modulating impedance stiffness softens unexpected impacts mechanically while force-history conditioning lets the policy sense and undo wedging immediately.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-jacobian-virtual",
      title: "Kinematic Jacobian & Virtual Work",
      category: "theory",
      markdown:
        "For a 2-link planar arm with link lengths $l_1, l_2$ and joint angles $q_1, q_2$, the end-effector position $p(q) = [l_1 c_1 + l_2 c_{12},\; l_1 s_1 + l_2 s_{12}]^\\top$ differentiates to $\\dot{p} = J(q)\\dot{q}$. Equating virtual mechanical work $\\delta W = \\tau^\\top \\delta q = F_{\\text{ext}}^\\top \\delta p = F_{\\text{ext}}^\\top J(q) \\delta q$ for arbitrary $\\delta q$ proves $\\tau = J^\\top(q) F_{\\text{ext}}$ without needing link-by-link free-body diagrams.",
      formula:
        "J(q) = \\begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\\\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \\end{bmatrix}, \\qquad \\tau = J^\\top(q) F_{\\text{ext}}",
      citations: ["hogan1985"]
    },
    {
      id: "dd-stiff-vs-impedance",
      title: "Stiff PD vs Impedance Equations",
      category: "theory",
      markdown:
        "In contact-rich assembly, a rigid position controller drives contact forces to $F \\approx K_{\\text{env}} \\Delta x$, which easily exceeds $150\\,\\text{N}$ for millimeter-scale errors. Hogan's Cartesian impedance law specifies the desired dynamic relation between motion error and interaction wrench, placing a programmable anisotropic stiffness tensor $K = \\operatorname{diag}(K_x, K_z)$ in series with the environment.",
      formula:
        "\\tau = J^\\top(q)\\!\\left[K(x_d - x) + D(\\dot{x}_d - \\dot{x})\\right], \\qquad |F_t| < \\mu |F_n| \\;(\\text{sliding condition})",
      citations: ["hogan1985"]
    },
    {
      id: "dd-fact-compvla",
      title: "CompVLA & FACT (CoRL 2026)",
      category: "systems",
      markdown:
        "**CompVLA** (CoRL 2026) [@compvla2026] augments VLA policies with explicit **variable compliance stiffness prediction** $(K_x, K_z)$, softening lateral impedance on chamfer contact while keeping free-space tracking crisp. Separately, **FACT** (CoRL 2026 Spotlight) [@fact2026] diagnoses why standard flow VLAs fail on millimeter insertions: (1) **precision flow-noise-schedule mismatch** that washes out sub-millimeter corrections late in denoising, and (2) **missing force-history conditioning**, resolved by feeding high-rate wrist wrench history into a force-aware flow schedule.",
      citations: ["compvla2026", "fact2026"]
    }
  ],
  initSim(params: LabParams): PegSimState {
    const offsetMm = Number(params.offsetMm ?? 2.2);
    const sim: PegSimState = {
      progress: 0.45,
      holdTimer: 0,
      wristDx: 0,
      wristDy: 0,
      offsetMm,
      lastParamOffsetMm: offsetMm,
      lastEval: simulatePegInHole({
        offsetMm,
        kx: Number(params.kx ?? 160),
        kz: Number(params.kz ?? 950),
        friction: Number(params.friction ?? 0.22)
      }, 0.45)
    };
    return sim;
  },
  resetSim(sim: PegSimState, params: LabParams) {
    sim.progress = 0.45;
    sim.holdTimer = 0;
    sim.wristDx = 0;
    sim.wristDy = 0;
    sim.offsetMm = Number(params.offsetMm ?? 2.2);
    sim.lastParamOffsetMm = sim.offsetMm;
  },
  stepSim(sim: PegSimState, dt: number, params: LabParams) {
    if (dt <= 0) return;
    const peg = simulatePegInHole(
      {
        offsetMm: syncOffsetFromParams(sim, params),
        kx: Number(params.kx ?? 160),
        kz: Number(params.kz ?? 950),
        friction: Number(params.friction ?? 0.22)
      },
      sim.progress
    );

    // Pause briefly at full insertion or jam before cycling smoothly
    if (sim.progress < 1) {
      const rate = peg.jammed && sim.progress > 0.36 ? 0.28 : 0.34;
      sim.progress = Math.min(1, sim.progress + dt * rate);
    } else {
      sim.holdTimer += dt;
      if (sim.holdTimer > 1.1) {
        sim.progress = 0.02;
        sim.holdTimer = 0;
      }
    }
  },
  getHud(sim: PegSimState, params: LabParams): HudMetric[] {
    const { peg, torques, offsetMm } = evaluatePegAndArm(sim, params);
    const forceTone = peg.currentForceN > 100 ? "red" : peg.currentForceN > 45 ? "amber" : "green";
    return [
      {
        label: "Status",
        value: peg.statusLabel,
        tone: peg.jammed ? "red" : "green"
      },
      {
        label: "Peak F_ext",
        value: peg.peakForceN.toFixed(1),
        unit: "N",
        tone: peg.peakForceN > 100 ? "red" : "blue"
      },
      {
        label: "Live F_ext",
        value: peg.currentForceN.toFixed(1),
        unit: "N",
        tone: forceTone
      },
      {
        label: "Offset ε_x",
        value: offsetMm.toFixed(1),
        unit: "mm",
        tone: "ink"
      },
      {
        label: "Torques τ₁,τ₂",
        value: `${torques.tau1.toFixed(1)} / ${torques.tau2.toFixed(1)}`,
        unit: "N·m",
        tone: "purple"
      }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
    const headerReserve = safe.h < 164 ? 24 : 36;
    const innerX = safe.x + pad + (safe.w < 460 ? 10 : 12);
    const innerY = safe.y + pad + headerReserve;
    const innerW = Math.max(120, safe.w - pad * 2 - (safe.w < 460 ? 20 : 24));
    const innerH = Math.max(120, safe.h - pad * 2 - headerReserve - pad);

    const showPeg = hasLayer(state, "peg");
    const { ik, offsetMm } = evaluatePegAndArm(state.sim, state.params);

    const scale = showPeg
      ? Math.min(innerW / 1.05, innerH / 0.85)
      : Math.min(innerW / 0.92, innerH / 0.72);
    const shoulderPx = innerX + innerW * (showPeg ? 0.22 : 0.28);
    const shoulderPy = innerY + innerH * (showPeg ? 0.42 : 0.56);
    const wristPx = shoulderPx + ik.x * scale;
    const wristPy = shoulderPy - ik.y * scale;

    const socketBaseX = shoulderPx + 0.44 * scale;
    const socketBaseY = innerY + innerH * 0.64;
    const offsetSpanPx = innerW < 360 ? 28 : 44;
    const offsetPx = (offsetMm / 5.0) * offsetSpanPx;

    const allHandles: DragHandle[] = [
      {
        id: "wrist",
        x: clamp(wristPx, innerX + 20, innerX + innerW - 20),
        y: clamp(wristPy, innerY + 20, innerY + innerH - 20),
        radius: 8,
        label: "Wrist Target"
      }
    ];

    if (showPeg) {
      allHandles.push({
        id: "socket",
        x: clamp(socketBaseX + offsetPx, innerX + 28, innerX + innerW - 28),
        y: clamp(socketBaseY + (innerH < 240 ? 54 : 84), innerY + 24, innerY + innerH - 18),
        radius: 8,
        label: `Offset ε_x=${offsetMm.toFixed(1)}mm`
      });
    }

    return allHandles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: PegSimState) {
    const pad = ctx.safe.w < 460 || ctx.safe.h < 340 ? 8 : 16;
    const headerReserve = ctx.safe.h < 164 ? 24 : 36;
    const innerW = Math.max(120, ctx.safe.w - pad * 2 - (ctx.safe.w < 460 ? 20 : 24));
    const innerH = Math.max(120, ctx.safe.h - pad * 2 - headerReserve - pad);
    const scale = Math.min(innerW / 1.05, innerH / 0.85);
    const offsetSpanPx = innerW < 360 ? 28 : 44;

    if (handleId === "wrist") {
      sim.wristDx = clamp(sim.wristDx + ctx.dx / scale, -0.14, 0.14);
      sim.wristDy = clamp(sim.wristDy - ctx.dy / scale, -0.14, 0.14);
    } else if (handleId === "socket") {
      const nextMm = sim.offsetMm + (ctx.dx / offsetSpanPx) * 5.0;
      sim.offsetMm = clamp(Math.round(nextMm * 10) / 10, 0, 5.0);
    }
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const showPeg = hasLayer(state, "peg");
    const showCone = hasLayer(state, "cone");
    const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
    const inner = drawPanelFrame(
      ctx,
      safe.x + pad,
      safe.y + pad,
      safe.w - pad * 2,
      safe.h - pad * 2,
      showPeg
        ? "Impedance Control & Chamfered Peg-in-Hole"
        : "2-Link Planar Arm · Jacobian Torque Mapping",
      "τ = Jᵀ(q) F_ext · Hogan (1985)",
      showPeg ? PALETTE.red : PALETTE.blue
    );

    const { peg, ik, torques, offsetMm, kx, kz, friction } = evaluatePegAndArm(
      state.sim,
      state.params
    );

    const wrenchScale = Math.min(1.0, safe.w / 500);
    const innerBounds = { x: inner.x + 4, y: inner.y + 4, w: Math.max(80, inner.w - 8), h: Math.max(60, inner.h - 8) };
    const scale = showPeg
      ? Math.min(inner.w / 1.05, inner.h / 0.85)
      : Math.min(inner.w / 0.92, inner.h / 0.72);
    const shoulderX = inner.x + inner.w * (showPeg ? 0.22 : 0.28);
    const shoulderY = inner.y + inner.h * (showPeg ? 0.42 : 0.56);

    const elbowX = shoulderX + ik.elbowX * scale;
    const elbowY = shoulderY - ik.elbowY * scale;
    const wristX = shoulderX + ik.x * scale;
    const wristY = shoulderY - ik.y * scale;

    // 1. Draw 2-Link Planar Robotic Arm (Shoulder -> Elbow -> Wrist)
    ctx.save();
    // Base pedestal
    drawRoundedBox(ctx, shoulderX - 24, shoulderY + 12, 48, 22, 6, {
      fill: PALETTE.soft,
      stroke: PALETTE.slate,
      lineWidth: 1.5
    });
    ctx.beginPath();
    ctx.moveTo(shoulderX - 34, shoulderY + 34);
    ctx.lineTo(shoulderX + 34, shoulderY + 34);
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Link 1 & Link 2 drafting tubes
    const drawLink = (x1: number, y1: number, x2: number, y2: number, w: number, fill: string) => {
      const ang = Math.atan2(y2 - y1, x2 - x1);
      const len = Math.hypot(x2 - x1, y2 - y1);
      ctx.save();
      ctx.translate(x1, y1);
      ctx.rotate(ang);
      drawRoundedBox(ctx, -w * 0.45, -w * 0.5, len + w * 0.9, w, w * 0.45, {
        fill,
        stroke: PALETTE.ink,
        lineWidth: 1.8,
        shadow: true
      });
      // Centerline
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(len, 0);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.22)";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    };

    drawLink(shoulderX, shoulderY, elbowX, elbowY, inner.w < 380 ? 14 : 18, "#f8fafc");
    drawLink(elbowX, elbowY, wristX, wristY, inner.w < 380 ? 11 : 14, "#ffffff");

    // Joint torque arc helper
    const drawTorqueArc = (
      jx: number,
      jy: number,
      tau: number,
      r: number,
      color: string,
      label: string,
      labelDy: number
    ) => {
      if (Math.abs(tau) >= 1e-3) {
        const mag = clamp(Math.abs(tau) / 70, 0.04, 1);
        const dir = tau >= 0 ? 1 : -1;
        const start = -Math.PI * 0.5;
        const end = start + dir * mag * Math.PI * 1.45;
        ctx.save();
        ctx.beginPath();
        ctx.arc(jx, jy, r, start, end, dir < 0);
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.stroke();
        ctx.restore();
      }

      drawPillLabel(ctx, label, jx, jy + labelDy, {
        color,
        border: `${color}55`,
        font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
        bounds: innerBounds
      });
    };

    // Joints
    [
      [shoulderX, shoulderY, 9],
      [elbowX, elbowY, 7.5]
    ].forEach(([jx, jy, jr]) => {
      ctx.beginPath();
      ctx.arc(jx, jy, jr, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.white;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    });

    drawTorqueArc(
      shoulderX,
      shoulderY,
      torques.tau1,
      20,
      PALETTE.blue,
      `τ₁=${torques.tau1.toFixed(1)} N·m`,
      -34
    );
    drawTorqueArc(
      elbowX,
      elbowY,
      torques.tau2,
      17,
      PALETTE.purple,
      `τ₂=${torques.tau2.toFixed(1)} N·m`,
      -28
    );

    // 2. Socket + Chamfered Peg Assembly (or Wrist F_ext vector only in Step 1)
    if (!showPeg) {
      const fMag = Math.max(1, peg.currentForceN);
      const fScale = clamp(fMag / 2.2, 26, 82) * wrenchScale;
      const fxDir = -peg.fxN / fMag;
      const fzDir = -peg.fzN / fMag;
      drawArrow(
        ctx,
        wristX,
        wristY,
        wristX + fxDir * fScale,
        wristY + fzDir * fScale,
        { color: PALETTE.red, lineWidth: 2.6, headLen: 9 }
      );
      drawPillLabel(
        ctx,
        `F_ext=${peg.currentForceN.toFixed(0)} N`,
        wristX + fxDir * fScale + 40 * wrenchScale,
        wristY + fzDir * fScale,
        { color: PALETTE.red, border: PALETTE.red, bg: "#fef2f2", bounds: innerBounds }
      );
      drawBadge(
        ctx,
        `q₁=${((ik.q1 * 180) / Math.PI).toFixed(0)}° · q₂=${((ik.q2 * 180) / Math.PI).toFixed(0)}°`,
        inner.x + inner.w - 72,
        inner.y + 16,
        PALETTE.blue,
        { bounds: innerBounds }
      );
    } else {
      const offsetSpanPx = inner.w < 360 ? 28 : 44;
      const socketCenterX = shoulderX + 0.44 * scale + (offsetMm / 5.0) * offsetSpanPx;
      const socketTopY = inner.y + inner.h * 0.64;
      const holeHalfW = inner.w < 360 ? 11 : 14;
      const chamferW = inner.w < 360 ? 11 : 14;
      const chamferH = inner.w < 360 ? 11 : 14;
      const boreDepth = inner.h < 240 ? 46 : 68;

      // Leader from Wrist to Gripper / Peg Carriage
      const pegCenterNominalX = shoulderX + 0.44 * scale;
      const deflectPx = (peg.pegDeflectionMm / 5.0) * offsetSpanPx;
      const pegX = pegCenterNominalX + deflectPx;
      const depthPx = (peg.finalDepthMm / 36.0) * (inner.h < 240 ? 40 : 58);
      const pegTipY = socketTopY - 12 + depthPx;
      const pegH = inner.h < 240 ? 48 : 68;
      const pegW = inner.w < 360 ? 20 : 24;

      drawDashedLeader(ctx, wristX, wristY, pegX, pegTipY - pegH - 12, PALETTE.slate);

      // Gripper + compliant lateral spring indicator
      drawRoundedBox(ctx, pegX - 18, pegTipY - pegH - 14, 36, 14, 4, {
        fill: PALETTE.slate,
        stroke: PALETTE.ink,
        lineWidth: 1.5
      });

      // Steel chamfered peg
      ctx.beginPath();
      ctx.moveTo(pegX - pegW * 0.5, pegTipY - pegH);
      ctx.lineTo(pegX + pegW * 0.5, pegTipY - pegH);
      ctx.lineTo(pegX + pegW * 0.5, pegTipY - 6);
      ctx.lineTo(pegX + pegW * 0.5 - 5, pegTipY);
      ctx.lineTo(pegX - pegW * 0.5 + 5, pegTipY);
      ctx.lineTo(pegX - pegW * 0.5, pegTipY - 6);
      ctx.closePath();
      ctx.fillStyle = peg.jammed ? "rgba(227, 73, 72, 0.16)" : "rgba(42, 120, 214, 0.14)";
      ctx.fill();
      ctx.strokeStyle = peg.jammed ? PALETTE.red : PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Steel chamfered socket block
      const blockHalf = inner.w < 360 ? 48 : 68;
      ctx.beginPath();
      ctx.moveTo(socketCenterX - blockHalf, socketTopY);
      ctx.lineTo(socketCenterX - holeHalfW - chamferW, socketTopY);
      ctx.lineTo(socketCenterX - holeHalfW, socketTopY + chamferH);
      ctx.lineTo(socketCenterX - holeHalfW, socketTopY + boreDepth);
      ctx.lineTo(socketCenterX + holeHalfW, socketTopY + boreDepth);
      ctx.lineTo(socketCenterX + holeHalfW, socketTopY + chamferH);
      ctx.lineTo(socketCenterX + holeHalfW + chamferW, socketTopY);
      ctx.lineTo(socketCenterX + blockHalf, socketTopY);
      ctx.lineTo(socketCenterX + blockHalf, socketTopY + boreDepth + 14);
      ctx.lineTo(socketCenterX - blockHalf, socketTopY + boreDepth + 14);
      ctx.closePath();
      ctx.fillStyle = "#f1f5f9";
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.stroke();

      // 3. Anisotropic Compliance Ellipse (1/sqrt(K): wide = soft, narrow = stiff) centered around peg tip
      const compRx = clamp(Math.sqrt(1200 / kx) * 20 * wrenchScale, 7, 44);
      const compRz = clamp(Math.sqrt(1200 / kz) * 20 * wrenchScale, 8, 34);
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(pegX, pegTipY - 18, compRx, compRz, 0, 0, Math.PI * 2);
      ctx.fillStyle = kx < 500 ? "rgba(27, 175, 122, 0.14)" : "rgba(235, 104, 52, 0.14)";
      ctx.fill();
      ctx.strokeStyle = kx < 500 ? PALETTE.green : PALETTE.orange;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();

      drawPillLabel(
        ctx,
        `K_x=${kx} · K_z=${kz}`,
        pegX,
        pegTipY - pegH - 28,
        {
          color: kx < 500 ? PALETTE.green : PALETTE.orange,
          border: kx < 500 ? `${PALETTE.green}55` : `${PALETTE.orange}55`,
          bounds: innerBounds
        }
      );

      // 4. Contact force arrow F_ext (scaled for mobile < 500px so it never overlaps peg subplot)
      if (peg.currentForceN > 1.5) {
        const fScale = clamp(peg.currentForceN / 2.6, 16, 72) * wrenchScale;
        const fxDir = -peg.fxN / (peg.currentForceN + 1e-4);
        const fzDir = -peg.fzN / (peg.currentForceN + 1e-4);
        const fColor = peg.jammed || peg.currentForceN > 100 ? PALETTE.red : PALETTE.green;
        drawArrow(
          ctx,
          pegX,
          pegTipY,
          pegX + fxDir * fScale,
          pegTipY + fzDir * fScale,
          { color: fColor, lineWidth: 2.6, headLen: 9 * Math.max(0.75, wrenchScale) }
        );
        drawPillLabel(
          ctx,
          `${peg.statusLabel} · ${peg.currentForceN.toFixed(0)}N`,
          pegX + 58 * wrenchScale,
          pegTipY - 14,
          {
            color: fColor,
            border: fColor,
            bg: peg.jammed ? "#fef2f2" : "#f0fdf4",
            bounds: innerBounds
          }
        );
      } else {
        drawBadge(ctx, "CLEAN ENTRY · <2 N", pegX + 56 * wrenchScale, pegTipY - 14, PALETTE.green, {
          bounds: innerBounds
        });
      }
    }

    // 5. Friction Cone Inset Card (top-right inside inner)
    if (showCone) {
      const compactCone = inner.w < 380 || inner.h < 240;
      const coneW = compactCone ? Math.min(126, Math.floor(inner.w * 0.44)) : 148;
      const coneH = compactCone ? 84 : 104;
      const coneX = inner.x + inner.w - coneW - 4;
      const coneY = inner.y + 4;
      drawRoundedBox(ctx, coneX, coneY, coneW, coneH, 10, {
        fill: "rgba(255, 255, 255, 0.94)",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });
      const apexX = coneX + coneW * 0.5;
      const apexY = coneY + coneH - 16;
      const halfConeAng = Math.atan(friction);
      const rayLen = compactCone ? 38 : 54;
      ctx.save();
      // Cone fill
      ctx.beginPath();
      ctx.moveTo(apexX, apexY);
      ctx.lineTo(apexX - Math.sin(halfConeAng) * rayLen, apexY - Math.cos(halfConeAng) * rayLen);
      ctx.lineTo(apexX + Math.sin(halfConeAng) * rayLen, apexY - Math.cos(halfConeAng) * rayLen);
      ctx.closePath();
      ctx.fillStyle = peg.jammed ? "rgba(227, 73, 72, 0.14)" : "rgba(27, 175, 122, 0.14)";
      ctx.fill();
      ctx.strokeStyle = peg.jammed ? PALETTE.red : PALETTE.green;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Resultant vector inside/outside cone
      const vecAng = peg.jammed ? halfConeAng * 1.42 : halfConeAng * 0.58;
      drawArrow(
        ctx,
        apexX,
        apexY,
        apexX + Math.sin(vecAng) * (rayLen * 0.88),
        apexY - Math.cos(vecAng) * (rayLen * 0.88),
        { color: peg.jammed ? PALETTE.red : PALETTE.ink, lineWidth: 2, headLen: 7 }
      );
      ctx.font = compactCone
        ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText(`Cone (μ=${friction.toFixed(2)})`, apexX, coneY + 13);
      ctx.fillStyle = peg.jammed ? PALETTE.red : PALETTE.green;
      ctx.fillText(peg.jammed ? "WEDGE LOCKED" : "|F_t|<μ|F_n| SLIDE", apexX, coneY + coneH - 6);
      ctx.restore();
    }

    // 6. Drag Handles
    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "wrist" ? PALETTE.blue : PALETTE.orange,
        labelOffsetY: h.id === "socket" ? 20 : -18,
        bounds: innerBounds
      });
    }
    ctx.restore();
  }
};
