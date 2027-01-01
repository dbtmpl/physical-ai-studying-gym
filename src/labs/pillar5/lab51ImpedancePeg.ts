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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Impedance & CompVLA",
      body: "Inserting a peg into a tight hole looks effortless to human hands, yet it is one of the hardest everyday tasks for a robot. In this lab, you will explore how a two-link robot arm guides a vertical peg into a metal socket, why rigid position tracking jams violently on tiny millimeter misses, and how directional softness and force feedback clear the jam.",
      callout: "2-link planar Jacobian τ = JᵀF, chamfer friction cones, and Hogan variable impedance compliance vs stiff VLA jamming.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-rigid-jam",
      kicker: "Contact & Impedance",
      title: "Why Rigid Position Control Jams on Millimeter Contact",
      body: "Picture trying to slide a wooden peg into a tight socket with your eyes closed and your wrist locked stiff. Even a `2 mm` miss bangs straight into the angled guide bevel at the socket's mouth, called a **chamfer**. On screen right now, the robot arm holds a stiff sideways grip while pushing downward with a `2.2 mm` vision offset.\n\nA stiff position controller acts like a hard horizontal spring: the sideways pushback grows in direct proportion to both the horizontal error $\\varepsilon_x$ and the sideways spring strength $K_x$ (measured in newtons per meter, `N/m`). In symbols, $F_x = K_x \\varepsilon_x$, while vertical stiffness $K_z$ drives the downward push. Quick gut check: at `0 mm` error, sideways pushback is `0 N`, yet at `2.2 mm` with rigid gain $K_x = 3200\\,\\text{N/m}$, the wrist fights the steel wall so hard that contact force rockets past the `100 N` safety limit. That red force arrow and narrow orange oval reveal a **controller artifact** from rigid gains fighting real wall geometry. Next, we see how softening just one direction clears the jam.",
      callout:
        "Rigid high-gain control turns a 2.2 mm vision offset into a hard mechanical jam past the 100 N safety limit.",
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
      body: "Slide 1 showed a stiff robot wrist jamming on a `2.2 mm` miss because it refused to flex sideways. A naive fix might be to make the whole arm limp in every direction. Yet if vertical stiffness drops too low, the peg stalls on the rim and never seats into the hole.\n\nInstead, keep the exact same `2.2 mm` offset, but make the wrist soft horizontally ($K_x = 140\\,\\text{N/m}$) while staying firm vertically ($K_z = 950\\,\\text{N/m}$). Packing those two directional gains into a diagonal stiffness matrix $K = \\operatorname{diag}(K_x, K_z)$ with $K_x \\ll K_z$ gives the wrist **anisotropic stiffness** (different springiness along perpendicular axes).\n\nWatch what happens on screen now. When the peg touches the angled chamfer, the wall's sideways reaction easily nudges the soft horizontal spring toward the bore center. Meanwhile, the firm downward spring keeps advancing the peg smoothly into the socket. Early factories built this trick mechanically using spring-loaded **Remote Center of Compliance (RCC)** wrists. Modern torque-controlled arms recreate that exact sideways give in software, turning a `100+ N` collision into a sub-`5 N` glide. Next, we trace how tip forces map back to the arm's shoulder and elbow motors.",
      callout:
        "Directional softness (K_x ≪ K_z) turns the exact same 2.2 mm miss into a clean sub-5 N slide.",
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
      body: "Slide 2 asked the peg tip to push softly sideways and firmly downward. Real robot motors do not sit inside the fingertip, though. They sit back at the shoulder joint (angle $q_1$) and the elbow joint (angle $q_2$).\n\nTo create a desired tip force $F_{\\text{ext}}$ in **Cartesian space** (ordinary horizontal and vertical coordinates), the controller must choose matching motor twists called **torques** $\\tau$, measured in newton-meters (`N·m`, force times lever arm). How do tip pushes translate into motor twists? Start with tiny motions: a posture-dependent table of lever arms links tiny joint angle nudges $dq$ to tiny tip shifts $dx$ via $dx = J(q)\\,dq$. We call this posture-dependent matrix the **geometric Jacobian** $J(q)$.\n\nBy conservation of energy, the mechanical work done by the motors ($\\tau^\\top dq$) must equal the work done at the wrist ($F_{\\text{ext}}^\\top dx$). Substituting $dx = J(q)\\,dq$ yields the compact transpose rule $\\tau = J^\\top(q)\\,F_{\\text{ext}}$. Gut check: if a force pushes straight through a joint pivot, its lever arm is `0` and that motor feels `0 N·m`. Look at the blue shoulder arc and purple elbow arc on screen: bending or stretching the arm reshapes those lever arms, shifting how one tip force divides across the two motors. Next, we use this torque map to build a programmable wrist spring.",
      callout:
        "Changing arm posture reshapes the Jacobian lever arms, shifting how one tip force divides across the shoulder and elbow motors.",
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
      body: "Slide 3 showed how the Jacobian transpose converts any desired tip force into shoulder and elbow motor torques. Now we need a clean rule for choosing that tip force during contact. Imagine wiring a virtual spring and a virtual shock absorber between the peg's current state $(x, v)$ and its target $(x_d, v_d)$.\n\nThe spring pulls back proportionally to position error $x_d - x$ with stiffness $K$, while the shock absorber resists velocity error $v_d - v$ with **damping** $D$ so the wrist settles without bouncing. Written compactly, $F = K(x_d - x) + D(v_d - v)$. Quick gut check: when the peg reaches its target at rest ($x = x_d$ and $v = v_d$), the force drops cleanly to `0 N`. Robotics calls this programmable spring-damper law **Hogan Cartesian impedance control**.\n\nLook at the dashed oval drawn around the peg tip on screen. Its radius along each axis scales as $1/\\sqrt{K}$, so a large radius means easy yielding and a narrow radius means stiff resistance. We call this visual map the **compliance ellipse**. A wide green horizontal oval tells you at a glance that the wrist will give way gently against a chamfer wall, whereas a narrow orange oval warns of rigid jamming. Next, we see when rough surface friction defeats even a soft wrist.",
      callout:
        "A wide compliance ellipse axis marks a soft yielding direction (low stiffness), while a narrow axis marks rigid resistance (high stiffness).",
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
      title: "The Coulomb Friction Cone and Surface Grip",
      body: "Slide 4 showed how a wide horizontal compliance ellipse lets the peg yield sideways. Yet real contact physics sets a hard limit on passive springs whenever surfaces are rough. Think of trying to slide a heavy dresser drawer that gets slightly cocked sideways: pushing harder straight in only locks it tighter.\n\nWhenever a peg presses against a bore wall, the contact force splits into two perpendicular parts: a **normal force** $F_n$ pressing straight into the wall, and a **tangential drag** $F_t$ resisting sliding along the wall. Dry sliding obeys **Coulomb friction**, which locks the surfaces together whenever drag reaches $|F_t| = \\mu |F_n|$, where $\\mu$ is the dimensionless **friction coefficient**. Quick gut check: on frictionless ice ($\\mu = 0$), tangential drag vanishes completely; as $\\mu$ grows, the wall grips harder for the exact same normal push.\n\nCheck the inset card in the top right. The shaded wedge is the **Coulomb friction cone**, with half-angle $\\theta_{\\text{cone}} = \\arctan(\\mu)$. As long as the push vector stays inside the green sliding zone, the peg glides downward. When roughness $\\mu$ rises to `0.48`, opposite corners of the tilted peg pinch both walls in a real physical **two-point wedge lock**, halting motion even with a soft wrist. Next, we see how 2026 policies combine compliance with force sensing.",
      callout:
        "Forces inside the friction cone slide smoothly; crossing the cone boundary triggers real physical sticking or two-point wedging.",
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
      body: "Slides 1 through 5 exposed the core dilemma of robotic assembly. A robot wants stiff gains in open air for crisp speed, soft sideways compliance on chamfer contact, and instant awareness when rough friction begins to wedge. Modern **Vision-Language-Action (VLA)** policies (built from the ground up in Lab 5.2) map camera images and task text into smooth motion chunks via **flow denoising**, refining random noise step by step into motor trajectories.\n\nTwo 2026 breakthroughs bridge camera-based policies with real contact mechanics. First, **CompVLA** trains the policy to predict directional stiffness targets $(K_x, K_z)$ right alongside position targets, so the wrist softens automatically just before touching a chamfer. Second, **FACT** feeds a fast rolling window of recent **wrist wrench** readings (6D forces and torques $F_{t-H:t}$) directly into the flow loop. By feeling incipient wedging in real time, the arm adjusts subtly and keeps contact forces below `5 N`. Next, you will take control of the arm posture, stiffness, and friction yourself.",
      callout:
        "Combining online stiffness shaping (CompVLA) with high-rate wrist force history (FACT) keeps tight assembly smooth and jam-free.",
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
      body: "Before adjusting wrist compliance at the peg tip, let us test how tip contact forces travel back into the arm's two motors. On screen right now, the two-link arm holds its starting posture with blue shoulder torque $\\tau_1$ and purple elbow torque $\\tau_2$ drawn as curved arcs around each joint, governed by $\\tau = J^\\top(q)\\,F_{\\text{ext}}$ in `N·m`.\n\nA student watches those two torque arcs and makes a bold conjecture. They claim that for a fixed tip contact force $F_{\\text{ext}}$, the shoulder-to-elbow torque ratio $|\\tau_1 / \\tau_2|$ stays roughly constant everywhere in the workspace because the same two rigid links carry the load. Test that conjecture by moving the arm into a substantially different posture across the canvas.",
      tryPrompt:
        "Falsify or verify the constant torque-ratio conjecture by moving the **Wrist Target** into a substantially different arm posture and comparing $|\\tau_1 / \\tau_2|$.",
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
        prompt: "Test the constant torque-ratio claim by moving the wrist into a substantially different posture across the workspace.",
        hint: "How do the perpendicular lever arms in $J^\\top(q)$ from the shoulder and elbow pivots to the peg tip change when you reposition the Wrist Target handle into a more bent or extended pose?",
        check: (sim) => Math.hypot(sim.wristDx, sim.wristDy) >= 0.06,
        progressText: (sim, params) => {
          const dispCm = Math.hypot(sim.wristDx, sim.wristDy) * 100;
          const { torques } = evaluatePegAndArm(sim, params);
          const ratio = Math.abs(torques.tau1) / Math.max(0.2, Math.abs(torques.tau2));
          return `Wrist shift = ${dispCm.toFixed(1)} cm · |τ₁/τ₂| = ${ratio.toFixed(2)}`;
        },
        insight:
          "Changing posture alters the Jacobian lever arms, redistributing how a single tip force loads each joint."
      },
      whyExplanation:
        "You just refuted the constant torque-ratio conjecture via $\\tau = J^\\top(q)\\,F_{\\text{ext}}$. Repositioning the wrist changed joint angles $(q_1, q_2)$ and reshaped the perpendicular lever arms from each pivot to the force's line of action. As those lever arms shifted, load moved dramatically between the shoulder and elbow motors. Real `1 kHz` torque controllers recompute $J^\\top(q)$ every tick, balancing workspace reach against single-motor current limits.",
      takeaway:
        "End-effector contact forces map to joint torques through the transpose of the posture-dependent geometric Jacobian.",
      formalization: {
        label: "Virtual Work & Jacobian Transpose",
        formula: "\\tau = J^\\top(q)\\, F_{\\text{ext}}, \\qquad \\tau^\\top \\dot{q} = F_{\\text{ext}}^\\top \\dot{x}",
        note: "Equating mechanical virtual work across joint space $q = (q_1, q_2)^\\top$ and Cartesian space $x$ maps contact wrenches to motor torques without link-by-link free-body decomposition.",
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
          body: "Step 1 proved that $J^\\top(q)$ converts any desired tip force into motor torques at the shoulder and elbow. Now we connect that torque map to real contact insertion using **Hogan Cartesian impedance**, $F = K(x_d - x) + D(v_d - v)$. Instead of demanding an exact position no matter how hard the wall pushes back, impedance makes the wrist act like a directional spring-damper.\n\nLook at the peg and chamfered socket now visible on screen. Even a tiny `2.2 mm` vision error makes the peg hit the angled rim first, where rigid sideways stiffness drives contact force past `100 N`. Next, you will test whether an arm can clear a misaligned chamfer safely without fixing the camera offset.",
          callout:
            "Hogan impedance turns rigid position tracking into a programmable directional spring-damper at the peg tip.",
          presetPatch: { kx: 2400, kz: 1600, friction: 0.22, offsetMm: 2.2 },
          visibleLayers: ["arm", "peg"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
        }
      ],
      body: "On screen right now, a vision-only VLA faces a realistic `2.2 mm` camera calibration offset against the chamfered socket while sideways resistance starts rigid ($K_x = 2600\\,\\text{N/m}$). Notice the narrow orange compliance oval and the red force arrow slamming past the `100 N` safety breaker into a hard jam.\n\nAn assembly engineer inspects the jam and argues that without physically re-centering the socket to `0.0 mm`, no stiffness adjustment can prevent the peg from locking on the angled rim. Keeping a nonzero misalignment on the socket, test whether you can falsify their claim and achieve a jam-free insertion.",
      tryPrompt:
        "Falsify the engineer's claim on the misaligned socket by finding an impedance regime that clears the chamfer jam without moving the offset to zero.",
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
        prompt: "Eliminate the chamfer jam on the misaligned peg so the wrist clears the bevel safely without zeroing the socket offset.",
        hint: "On a chamfer with horizontal error $\\varepsilon_x$, how does the lateral restoring spring force $K_x \\varepsilon_x$ and compliance ellipse width $1/\\sqrt{K_x}$ respond when you change lateral resistance?",
        check: (sim, params) => {
          const { peg, kx } = evaluatePegAndArm(sim, params);
          return kx <= 400 && !peg.jammed;
        },
        progressText: (sim, params) => {
          const { peg, kx } = evaluatePegAndArm(sim, params);
          return `K_x = ${kx} N/m · Peak F = ${peg.peakForceN.toFixed(0)} N · ${peg.jammed ? "JAMMED" : "CLEAR"}`;
        },
        insight:
          "Soft lateral stiffness converts a geometric misalignment into gentle sliding instead of a hard collision."
      },
      whyExplanation:
        "You just refuted the zero-offset requirement via Hogan's directional compliance law. Lowering lateral stiffness $K_x$ widened the horizontal compliance ellipse radius ($1/\\sqrt{K_x}$) and cut the opposing spring pushback $K_x \\varepsilon_x$. That allowed the chamfer's normal reaction to guide the peg smoothly into the bore well below `100 N`. The engineering tradeoff is looser free-space tracking, which is why modern policies soften stiffness only upon contact.",
      takeaway:
        "Lowering lateral stiffness prevents rigid chamfer wedging when millimeter calibration errors occur.",
      formalization: {
        label: "Hogan Cartesian Impedance Law",
        formula: "F = K(x_d - x) + D(\\dot{x}_d - \\dot{x}), \\qquad K = \\operatorname{diag}(K_x, K_z)",
        note: "An anisotropic compliance ellipse ($1/\\sqrt{K}$, wide laterally for soft $K_x$ and narrow axially for firm $K_z$) absorbs chamfer misalignment before contact forces exceed $100\\,\\text{N}$.",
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
          body: "Step 2 showed that softening sideways stiffness lets a peg glide smoothly down a chamfer. You might wonder whether soft passive springs alone can solve every insertion task regardless of surface condition. Real contact physics introduces a hard friction barrier once the peg tilts slightly inside the bore.\n\nWhen opposite corners of the peg pinch opposite bore walls simultaneously (**two-point wedging**), tangential drag fights the downward push. The top-right inset card now plots the **Coulomb friction cone** $|F_t| < \\mu |F_n|$ with half-angle $\\theta_{\\text{cone}} = \\arctan(\\mu)$. Next, test whether passive compliance stays reliable when surface roughness changes.",
          callout:
            "The top-right Coulomb friction cone marks the real physical boundary between smooth wall sliding and two-point wedging.",
          presetPatch: { kx: 420, kz: 1200, friction: 0.22, offsetMm: 2.4 },
          visibleLayers: ["arm", "peg", "cone"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.60, ny: 0.48 }
        }
      ],
      body: "At the starting baseline, moderate lateral compliance ($K_x = 420\\,\\text{N/m}$) slides cleanly down the `2.4 mm` offset because surface friction sits low ($\\mu = 0.22$) and the contact vector stays inside the green sliding interior of the top-right **Friction Cone** card.\n\nSeeing this clean insertion, a colleague concludes that once lateral compliance is tuned moderately soft, the passive wrist will never jam regardless of how rough or scratched the metal bore becomes. Test their claim by finding a surface-friction regime that breaches the sliding cone and locks the peg in a red wedge jam, then answer the Concept Check.",
      tryPrompt:
        "Falsify the colleague's passive-spring claim by finding a surface-friction regime that breaches the sliding cone and locks the peg in a red wedge jam, then complete the Concept Check.",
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
        prompt: "Falsify the passive-spring guarantee by reaching a rough-surface regime that breaches the friction cone into a two-point wedge lock.",
        hint: "In $|F_t| < \\mu |F_n|$ and $\\theta_{\\text{cone}} = \\arctan(\\mu)$, how does raising surface roughness $\\mu$ shift the sticking boundary relative to the contact vector?",
        check: (sim, params) => {
          const { peg, friction } = evaluatePegAndArm(sim, params);
          return friction >= 0.45 && peg.jammed;
        },
        progressText: (sim, params) => {
          const { peg, friction } = evaluatePegAndArm(sim, params);
          return `μ = ${friction.toFixed(2)} · Cone θ = ${(Math.atan(friction) * 180 / Math.PI).toFixed(1)}° · ${peg.jammed ? "WEDGE LOCKED ✓" : "Sliding cleanly"}`;
        },
        insight:
          "High surface friction turns lateral wall contact into an unyielding axial brake that jams insertion."
      },
      whyExplanation:
        "You just refuted the universal passive-spring claim by triggering real **two-point wedging** governed by the Coulomb cone $|F_t| \\le \\mu |F_n|$. Raising roughness $\\mu$ widened $\\theta_{\\text{cone}} = \\arctan(\\mu)$ until opposing rim drag completely balanced downward thrust. Because pushing harder scales normal pinch and tangential drag by the same factor, freeing a wedged part requires active force sensing and corrective wiggle rather than passive springs.",
      microCheck: {
        question:
          "A compliant robot arm inserts a slightly tilted metal peg into a dry, scratched bore with high friction $\\mu$, and the peg locks partway down. A technician suggests doubling the downward axial push force $F_z$ to break the lock. What is the physical flaw in their suggestion?",
        options: [
          "Tangential static drag scales proportionally with normal wall force ($|F_t| \\le \\mu |F_n|$), so doubling downward push doubles opposing rim pinch and locks the wedge tighter instead of sliding.",
          "Doubling axial force forces the 2-link geometric Jacobian $J(q)$ to become mathematically singular regardless of elbow angle.",
          "High friction automatically shrinks the lateral compliance ellipse axis $1/\\sqrt{K_x}$ inside the impedance software.",
          "Dry Coulomb friction reverses the sign of the chamfer normal vector once $F_z$ exceeds `50 N`."
        ],
        correctIndex: 0,
        hint: "If doubling downward push doubles normal pinch $F_n$ at both opposing bore corners, how does the maximum opposing static drag $\\mu F_n$ scale at the same time?",
        explanation:
          "During two-point wedging, the contact force vector lies inside the self-locking friction cone $\\theta_{\\text{cone}} = \\arctan(\\mu)$. Pushing harder multiplies both normal force $F_n$ and static friction drag $\\mu F_n$ by the exact same factor, tightening the lock until active wrench feedback relieves the tilt."
      },
      takeaway:
        "Breaching the Coulomb friction cone locks the peg in two-point wedging even when compliance is moderate.",
      formalization: {
        label: "Coulomb Friction Cone & Sliding Condition",
        formula: "|F_t| < \\mu\\, |F_n|, \\qquad \\theta_{\\text{cone}} = \\arctan(\\mu)",
        note: "When contact forces fall outside the chamfer sliding cone or trigger two-point bore pinning, passive stiffness cannot unstick the peg without active force-history feedback.",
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
          body: "Steps 1 through 3 uncovered why a single fixed set of position gains always fails somewhere: stiff gains track fast in open air but jam on millimeter contact, while blind passive springs still lock on rough walls. Two 2026 policy architectures resolve this directly inside learned robot controllers.\n\n**CompVLA** predicts directional stiffness targets $(K_x, K_z)$ online alongside target pose $x_d$, softening the wrist right before contact. **FACT** pairs that compliance with a rolling window of wrist wrench history $F_{t-H:t}$ fed into flow denoising so sub-millimeter corrections keep contact forces below `5 N`. Next, you will test how both stiffness axes interact inside that delicate operating window.",
          callout:
            "Online stiffness shaping (CompVLA) and force-history conditioning (FACT) turn harsh impacts into gentle sub-5 N insertions.",
          presetPatch: { kx: 1600, kz: 1500, friction: 0.22, offsetMm: 2.2 },
          visibleLayers: ["arm", "peg", "cone"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.56, ny: 0.52 }
        }
      ],
      body: "On screen right now, both lateral and axial stiffness start rigid (`2200 N/m` and `1600 N/m`) against a `2.2 mm` socket offset, jamming past `100 N`. Act as a **CompVLA + FACT** controller tuning the diagonal impedance matrix $K = \\operatorname{diag}(K_x, K_z)$ right before chamfer contact.\n\nA junior engineer claims that once sideways resistance is softened enough to clear the chamfer, axial stiffness $K_z$ has no effect on live bore contact force and can remain maximally rigid. Test that claim while finding a compliant window that seats the peg deeply (`>= 13 mm`) and holds live contact force cleanly under `5 N`.",
      tryPrompt:
        "Test the engineer's axial-stiffness claim by finding an impedance operating window on the misaligned peg that seats deeply (`>= 13 mm`) with jam-free live contact force below `5 N`.",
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
        prompt: "Achieve a deep (`>= 13 mm`), jam-free insertion on the misaligned socket while holding live contact force strictly below `5 N`.",
        hint: "If soft $K_x$ clears the chamfer yet live contact force still exceeds `5 N`, how does rigid axial $K_z$ affect downward wall loading and bore drag?",
        check: (sim, params) => {
          const { peg, kx, kz } = evaluatePegAndArm(sim, params);
          return kx <= 220 && kz <= 1200 && !peg.jammed && peg.finalDepthMm >= 13 && peg.currentForceN < 5;
        },
        progressText: (sim, params) => {
          const { peg, kx, kz } = evaluatePegAndArm(sim, params);
          return `K_x=${kx}, K_z=${kz} N/m · Depth=${peg.finalDepthMm.toFixed(0)} mm · Live F=${peg.currentForceN.toFixed(1)} N`;
        },
        insight:
          "Paired compliance shaping and force-aware flow schedules turn violent impacts into sub-5 N insertions."
      },
      whyExplanation:
        "You just refuted the single-axis claim and located the exact anisotropic impedance window CompVLA schedules online. Softening $K_x$ let the chamfer self-center the `2.2 mm` error, while moderating $K_z$ kept downward wall loading and bore drag low enough to stay under `5 N`. The engineering tradeoff is slower insertion speed when $K_z$ drops too far, so CompVLA and FACT adapt both gains dynamically from live wrench history.",
      takeaway:
        "CompVLA adapts anisotropic stiffness online, while FACT adds force-history conditioning and late-step flow precision.",
      formalization: {
        label: "Variable Compliance Policy Output (CompVLA & FACT)",
        formula: "\\pi_\\theta(o_t, F_{t-H:t}) \\mapsto (x_d, K_x, K_z), \\qquad \\tau = J^\\top(q)\\!\\left[K(x_d - x) + D(\\dot{x}_d - \\dot{x})\\right]",
        note: "CompVLA softens lateral stiffness $K_x$ upon chamfer contact, whereas FACT conditions flow denoising on high-rate wrist wrench history near flow completion $\\tau \\to 1$ (explored in Lab 5.2).",
        citations: ["compvla2026", "fact2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab51-q1",
      kicker: "Concept Check",
      title: "Virtual Work vs Jacobian Inverse in Static Contact",
      question:
        "A robotics intern needs the motor torques $\\tau$ required to push a peg downward with Cartesian force $F_{\\text{ext}}$. Remembering that $\\dot{x} = J(q)\\dot{q}$, they propose computing $\\tau = J^{-1}(q)\\,F_{\\text{ext}}$. What is the mathematical flaw in their formula?",
      options: [
        "They forgot to multiply $J^{-1}(q)$ by the lateral stiffness $K_x$ before inverting.",
        "Virtual work conservation $\\tau^\\top dq = F_{\\text{ext}}^\\top J(q)\\,dq$ proves $\\tau = J^\\top(q)\\,F_{\\text{ext}}$; using $J^{-1}$ mis-scales lever arms and even blows up at kinematic singularities where $J^\\top$ remains completely well-defined.",
        "Joint torques $\\tau$ are independent of posture angles $q$ whenever the peg is stationary.",
        "Cartesian forces map through $J(q)$ directly without transpose or inverse because $J(q)$ is always symmetric."
      ],
      correctIndex: 1,
      hint: "Equate infinitesimal mechanical work in joint space ($\\tau^\\top dq$) with Cartesian work ($F_{\\text{ext}}^\\top dx = F_{\\text{ext}}^\\top J(q)\\,dq$): which matrix operation acts on $F_{\\text{ext}}$?",
      explanation:
        "Because $\\tau^\\top dq = (J^\\top(q) F_{\\text{ext}})^\\top dq$ for every virtual displacement $dq$, static force-torque duality uses the transpose $J^\\top(q)$, never the inverse $J^{-1}(q)$. Unlike $J^{-1}$, $J^\\top(q)$ stays finite even at singular outstretched poses.",
      presetPatch: { kx: 1800, kz: 950, friction: 0.22, offsetMm: 2.5 },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab51-q2",
      kicker: "Concept Check",
      title: "Scaling the Compliance Ellipse and Chamfer Load",
      question:
        "During chamfer contact at fixed offset $\\varepsilon_x = 2.0\\,\\text{mm}$, CompVLA lowers lateral stiffness $K_x$ by a factor of `16x`, from `3200 N/m` down to `200 N/m`. How do the horizontal compliance ellipse semi-axis $r_x = 1/\\sqrt{K_x}$ and static lateral spring force $F_x = K_x \\varepsilon_x$ each respond?",
      options: [
        "Semi-axis $r_x$ grows `16x` wider while lateral spring force $F_x$ drops by `4x`.",
        "Both semi-axis $r_x$ and lateral spring force $F_x$ drop by `16x` together.",
        "Semi-axis $r_x$ widens by `4x` ($\\sqrt{16} = 4$), while static lateral spring resistance $F_x$ drops by `16x` (from `6.4 N` to `0.4 N`).",
        "Semi-axis $r_x$ stays unchanged because ellipse geometry depends only on elbow angle $q_2$."
      ],
      correctIndex: 2,
      hint: "When $K_x$ drops by `16x`, what happens to $1/\\sqrt{K_x / 16}$ for the compliance ellipse radius versus $(K_x / 16)\\varepsilon_x$ for the restoring force?",
      explanation:
        "Because unit-energy compliance radius scales as $1/\\sqrt{K_x}$, cutting $K_x$ by `16x` widens the horizontal ellipse by $\\sqrt{16} = 4\\times$. Meanwhile, the linear spring force $F_x = K_x \\varepsilon_x$ drops directly by `16x`, letting the chamfer center the peg gently.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    },
    {
      id: "lab51-q3",
      kicker: "Concept Check",
      title: "Evaluating the Coulomb Friction Cone Boundary",
      question:
        "A peg contacts a chamfer wall with friction coefficient $\\mu = 0.50$, exerting normal load $F_n = 40\\,\\text{N}$ and tangential push $F_t = 22\\,\\text{N}$. Does the contact stick or slide, and what is the cone half-angle $\\theta_{\\text{cone}}$?",
      options: [
        "It sticks firmly because $\\mu = 0.50$ gives cone angle $45^\\circ$ and static drag limit `40 N`.",
        "It sticks firmly because tangential force `22 N` is smaller than normal force `40 N`.",
        "It slides only if lateral stiffness $K_x$ exceeds `3000 N/m`.",
        "It slides cleanly because $|F_t| = 22\\,\\text{N}$ exceeds the static drag ceiling $\\mu F_n = 20\\,\\text{N}$, lying outside $\\theta_{\\text{cone}} = \\arctan(0.50) \\approx 26.6^\\circ$."
      ],
      correctIndex: 3,
      hint: "Compare tangential push $|F_t| = 22\\,\\text{N}$ against the Coulomb sticking limit $\\mu |F_n| = 0.50 \\times 40\\,\\text{N}$; which side of $\\theta_{\\text{cone}} = \\arctan(\\mu)$ is sliding?",
      explanation:
        "Maximum static friction drag is $\\mu F_n = 0.50 \\times 40 = 20\\,\\text{N}$ (cone half-angle $\\arctan(0.50) \\approx 26.6^\\circ$). Because applied tangential pull `22 N` exceeds `20 N`, the force vector exits the sticking cone and slides along the wall.",
      presetPatch: { kx: 420, kz: 1200, friction: 0.48, offsetMm: 2.4 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.08, nx: 0.6, ny: 0.48 }
    },
    {
      id: "lab51-q4",
      kicker: "Concept Check",
      title: "Why Higher Position Gains Worsen 15 Hz Vision Jams",
      question:
        "A `15 Hz` vision-only VLA jams on a `2 mm` chamfer offset at $K_x = 1700\\,\\text{N/m}$. An engineer proposes doubling lateral stiffness to $K_x = 3400\\,\\text{N/m}$ so the controller corrects visual offsets twice as aggressively. Why does this make safety trips worse?",
      options: [
        "Doubling $K_x$ doubles the effective contact stiffness $K_{\\text{eff}} = (K_x^{-1} + K_{\\text{env}}^{-1})^{-1}$ against rigid steel, building `> 100 N` collision spikes in milliseconds before the next `67 ms` camera frame arrives.",
        "Raising $K_x$ lowers the surface friction coefficient $\\mu$ until the peg slips backward out of the gripper.",
        "A `15 Hz` camera cannot observe a peg once $K_x$ exceeds `2000 N/m`.",
        "Higher lateral stiffness makes the Jacobian transpose $J^\\top(q)$ non-invertible."
      ],
      correctIndex: 0,
      hint: "How fast does a stiff spring hitting a rigid steel rim build a `> 100 N` contact spike compared to the `67 ms` gap between `15 Hz` camera frames?",
      explanation:
        "Because steel sockets have $K_{\\text{env}} \\gg K_x$, doubling $K_x$ nearly doubles impact stiffness and drives contact spikes past `100 N` in milliseconds, far faster than a `15 Hz` (`67 ms`) visual loop can detect the jam.",
      presetPatch: { kx: 3400, kz: 1800, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.16, nx: 0.6, ny: 0.52 }
    },
    {
      id: "lab51-q5",
      kicker: "Concept Check",
      title: "Linking Online Compliance (CompVLA) and Wrench Flow (FACT)",
      question:
        "Suppose a robot already runs CompVLA to soften $(K_x, K_z)$ right before chamfer contact, yet encounters an unexpectedly dry, high-friction bore ($\\mu = 0.48$) that begins two-point wedging. Why does pairing CompVLA with FACT's wrist-wrench history solve what compliance alone misses?",
      options: [
        "FACT raises lateral stiffness $K_x$ back to `4000 N/m` so the arm shears through the bore wall.",
        "CompVLA prevents rigid chamfer impacts by lowering $K_x$ proactively, while FACT feeds recent wrist wrench history $F_{t-H:t}$ into late-step flow denoising so the policy detects rising pinch torques and actively wiggles free of the wedge.",
        "FACT eliminates the Coulomb friction cone mathematically by quantizing actions into `256` discrete bins.",
        "CompVLA and FACT disable the `1 kHz` Jacobian transpose loop so motors run open-loop."
      ],
      correctIndex: 1,
      hint: "Recall from Step 3 why fixed passive compliance alone cannot escape a two-point wedge lock: what extra sensory signal lets FACT adapt active motion mid-insertion?",
      explanation:
        "Soft passive stiffness absorbs initial chamfer error (CompVLA), but once high friction closes the passive sliding cone into two-point wedging, active high-rate wrist wrench feedback (FACT) is required to detect incipient lockup and steer corrective sub-millimeter release motions.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-51-intro-1",
      slideIds: ["intro-0-overview", "intro-1-rigid-jam"],
      title: "Series Stiffness, Millimeter Force Spikes, and Discrete Stability Limits",
      category: "theory",
      markdown:
        "When a stiff position-controlled robot contacts a rigid metal chamfer, the robot controller stiffness $K_x$ acts in series with the structural environment stiffness $K_{\\text{env}}$, giving effective contact stiffness $K_{\\text{eff}} = (K_x^{-1} + K_{\\text{env}}^{-1})^{-1}$. Because steel sockets have $K_{\\text{env}} \\gg K_x$, a stiff gain like $K_x = 3200\\,\\text{N/m}$ multiplied by a `2.2 mm` vision calibration error creates harsh lateral contact loads that amplify across chamfer geometry past `100 N` in milliseconds. Moreover, in discrete-time control at period $\\Delta t$, Colgate's passivity bound restricts virtual stiffness by $K_x < \\frac{2B}{\\Delta t}$ (where $B$ is physical viscous damping); exceeding it injects active energy during rigid contact and causes violent contact chatter.",
      formula: "F_{\\text{contact}} = K_{\\text{eff}}\\,\\Delta x = \\frac{K_x K_{\\text{env}}}{K_x + K_{\\text{env}}}\\,\\Delta x, \\qquad K_{\\text{max}} \\lesssim \\frac{2 B_{\\text{phys}}}{\\Delta t}",
      citations: ["hogan1985", "fact2026"]
    },
    {
      id: "dd-51-intro-2",
      slideId: "intro-2-soft-yield",
      title: "Remote Center of Compliance (RCC) vs Active Anisotropic Yield",
      category: "systems",
      markdown:
        "Classical assembly lines solved chamfer jamming mechanically using a **Remote Center of Compliance (RCC)** wrist whose angled elastomer shear pads locate the virtual elastic pivot directly at the peg tip. Lateral chamfer forces then translate the peg sideways without inducing wedging tilt moments. Modern torque-controlled manipulators replicate this exact anisotropic stiffness matrix $K = \\operatorname{diag}(K_x, K_z)$ in software, allowing the compliance center and stiffness ratios to change dynamically between tasks.",
      formula: "K_{\\text{aniso}} = R(\\theta)\\begin{bmatrix} K_x & 0 \\\\ 0 & K_z \\end{bmatrix}R(\\theta)^\\top, \\qquad K_x \\ll K_z",
      citations: ["hogan1985", "lynch2017"]
    },
    {
      id: "dd-51-intro-3",
      slideId: "intro-3-jacobian",
      title: "Derivation of Static Torque-Force Duality via Virtual Work",
      category: "theory",
      markdown:
        "For a 2-link planar arm with link lengths $l_1, l_2$ and angles $q = (q_1, q_2)^\\top$, forward kinematics $p(q) = [l_1 c_1 + l_2 c_{12},\\; l_1 s_1 + l_2 s_{12}]^\\top$ differentiates to $\\delta p = J(q)\\,\\delta q$. By the principle of virtual work, infinitesimal joint work $\\tau^\\top \\delta q$ must equal Cartesian contact work $F_{\\text{ext}}^\\top \\delta p = F_{\\text{ext}}^\\top J(q)\\,\\delta q$ for all admissible $\\delta q$. Canceling arbitrary $\\delta q$ proves $\\tau = J^\\top(q)\\,F_{\\text{ext}}$ without tedious link-by-link free-body diagrams.",
      formula: "J(q) = \\begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\\\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \\end{bmatrix}, \\qquad \\tau = J^\\top(q)\\,F_{\\text{ext}}",
      citations: ["hogan1985", "lynch2017"]
    },
    {
      id: "dd-51-intro-4",
      slideId: "intro-4-impedance",
      title: "Hogan Impedance Control and the Compliance Ellipse",
      category: "theory",
      markdown:
        "Rather than commanding pure position or pure force (which fails when switching between free space and rigid walls), **Hogan impedance control** [@hogan1985] regulates the dynamic port impedance mapping motion error to interaction force. For diagonal stiffness $K = \\operatorname{diag}(K_x, K_z)$, unit stored spring energy $\\frac{1}{2}\\Delta x^\\top K\\,\\Delta x = \\frac{1}{2}$ defines the **compliance ellipse** with semi-axes $1/\\sqrt{K_x}$ and $1/\\sqrt{K_z}$. Critical damping $D_i = 2\\sqrt{m_i K_i}$ suppresses bounce upon impact.",
      formula: "F = K(x_d - x) + D(\\dot{x}_d - \\dot{x}), \\qquad \\Delta x^\\top K\\,\\Delta x = 1 \\implies r_i = \\frac{1}{\\sqrt{K_i}}",
      citations: ["hogan1985", "siciliano2009"]
    },
    {
      id: "dd-51-intro-5",
      slideId: "intro-5-friction-cone",
      title: "Coulomb Friction Cone and Two-Point Bore Wedging",
      category: "theory",
      markdown:
        "In nonsmooth contact mechanics [@acary2008], dry sliding requires the contact wrench to stay strictly outside the sticking boundary of the **Coulomb friction cone**, $|F_t| < \\mu |F_n|$, with half-angle $\\theta_{\\text{cone}} = \\arctan(\\mu)$. When a peg enters a clearance bore at a slight tilt angle, simultaneous two-point contact at opposite corners can align both friction cones so their sum contains the zero line of action. In that **wedged** state, pushing harder axially only magnifies normal and tangential clamping forces in lockstep.",
      formula: "\\mathcal{C}_\\mu = \\{(F_t, F_n) : |F_t| \\le \\mu F_n,\\; F_n \\ge 0\\}, \\qquad \\theta_{\\text{cone}} = \\arctan(\\mu)",
      citations: ["acary2008", "lynch2017"]
    },
    {
      id: "dd-51-intro-6",
      slideId: "intro-6-compvla-fact",
      title: "Variable Compliance VLAs (CompVLA) and Force-History Flow (FACT)",
      category: "architecture",
      markdown:
        "Standard vision-only VLAs output stiff kinematic waypoints and suffer brittle contact jams. **CompVLA** [@compvla2026] extends the action head to output continuous impedance stiffness schedules $(K_x, K_z)$ jointly with target poses, keeping free-space reaches crisp while softening lateral impedance right before contact. **FACT** [@fact2026] identifies two complementary failure causes in flow VLAs: late-step denoising noise schedules that wash out sub-millimeter corrections and missing high-rate wrist wrench history $F_{t-H:t}$.",
      formula: "\\pi_\\theta(o_t, F_{t-H:t}) \\mapsto \\big(x_{d,t:t+H},\\; K_{x,t:t+H},\\; K_{z,t:t+H}\\big)",
      citations: ["compvla2026", "fact2026", "pi0_2024"]
    },
    {
      id: "dd-51-step-1",
      slideId: "jacobian-virtual-work",
      title: "Posture-Dependent Actuator Saturation Under Fixed Tip Wrenches",
      category: "systems",
      markdown:
        "Because $\\tau = J^\\top(q)\\,F_{\\text{ext}}$ depends directly on posture angles $(q_1, q_2)$, a fixed `50 N` insertion force can stay comfortably inside motor torque limits in a bent mid-workspace pose yet saturate the shoulder actuator when the arm extends horizontally. Torque-controlled manipulators also add gravity compensation $g(q)$ (studied in Lab 5.4) so motor current limits reflect total load $\\tau_{\\text{cmd}} = J^\\top(q)\\,F_{\\text{imp}} + \\hat{g}(q)$.",
      formula: "\\tau_{\\text{cmd}} = J^\\top(q)\\,F_{\\text{imp}} + \\hat{g}(q), \\qquad |\\tau_i| \\le \\tau_{i,\\max}",
      citations: ["hogan1985", "siciliano2009"]
    },
    {
      id: "dd-51-bridge-2",
      slideId: "bridge-jac-to-impedance",
      title: "Passivity Guarantee of Cartesian Spring-Damper Mapping",
      category: "theory",
      markdown:
        "Mapping a passive Cartesian spring-damper $F = K(x_d - x) - D\\dot{x}$ through the exact Jacobian transpose $\\tau = J^\\top(q)\\,F$ preserves **strict physical passivity** with respect to any passive environment wall. The stored potential energy $V(x) = \\frac{1}{2}(x_d - x)^\\top K (x_d - x)$ decreases monotonically via damping power $-\\dot{x}^\\top D \\dot{x} \\le 0$, preventing unstable contact chatter even when touching infinitely rigid steel sockets.",
      formula: "\\dot{V}(x) = -\\dot{x}^\\top D \\dot{x} - \\dot{x}^\\top F_{\\text{env}} \\le -\\dot{x}^\\top F_{\\text{env}}",
      citations: ["hogan1985", "lynch2017"]
    },
    {
      id: "dd-51-step-2",
      slideId: "stiff-vla-jam",
      title: "Chamfer Self-Centering Condition Under Anisotropic Stiffness",
      category: "theory",
      markdown:
        "When a peg contacts a chamfer inclined at angle $\\phi$ from the vertical axis, the surface normal force has horizontal centering component $F_n \\cos\\phi$ and vertical opposition $F_n \\sin\\phi$. For the peg to slide inward smoothly without stalling, the downward axial force must overcome both the vertical normal projection and tangential friction drag along the slope, while soft lateral stiffness $K_x$ minimizes the opposing restoring spring force $K_x \\varepsilon_x$.",
      formula: "F_z > F_x \\frac{\\sin\\phi + \\mu\\cos\\phi}{\\cos\\phi - \\mu\\sin\\phi}, \\qquad F_x \\approx K_x \\varepsilon_x",
      citations: ["hogan1985", "acary2008"]
    },
    {
      id: "dd-51-bridge-3",
      slideId: "bridge-impedance-to-cone",
      title: "Distinguishing Jamming vs Wedging in Peg-in-Hole Mechanics",
      category: "theory",
      markdown:
        "In classical assembly mechanics, **jamming** occurs when the applied external force and moment fall outside the sliding region of the friction cone, so re-aiming the push frees the peg immediately. **Wedging** is far more severe: when insertion depth $l$ is small compared to bore clearance and friction $\\mu$ is high ($l < \\mu d_{\\text{peg}}$), elastic deformation stores opposing wall forces that remain locked even if the robot releases its downward push.",
      formula: "\\text{Wedging risk when } \\frac{l}{d_{\\text{peg}}} < \\mu \\quad (\\text{two-point rim lock})",
      citations: ["lynch2017", "acary2008"]
    },
    {
      id: "dd-51-step-3",
      slideId: "friction-cone-wedge",
      title: "Why High Friction Defeats Open-Loop Passive Compliance",
      category: "systems",
      markdown:
        "Once surface friction $\\mu$ exceeds the chamfer tangent limit ($\\mu \\ge \\cot\\phi$ on the bevel, or $\\mu > l/d_{\\text{peg}}$ inside the bore), the passive sliding cone closes completely. At that point, no fixed open-loop spring stiffness can unstick the peg without active exploratory motion such as micro-dithering, rotational search, or wrist-wrench feedback that reverses the pinching moment before re-advancing.",
      formula: "\\mu \\ge \\cot\\phi \\implies \\text{chamfer self-locking regardless of } F_z > 0",
      citations: ["acary2008", "fact2026"]
    },
    {
      id: "dd-51-bridge-4",
      slideId: "bridge-wedge-to-compvla",
      title: "Dual-Rate Architecture: Slow Vision Semantics + Fast Impedance Inner Loop",
      category: "systems",
      markdown:
        "Practical contact-rich VLA stacks separate control into two synchronized timescales. The neural policy (**CompVLA** [@compvla2026] or **FACT** [@fact2026]) runs at `20` to `50 Hz`, predicting smooth action chunks $(x_d, K_x, K_z)$ conditioned on cameras and recent force history. Underneath, a deterministic `1 kHz` C++/Rust impedance loop evaluates $\\tau = J^\\top(q)[K(x_d - x) + D(\\dot{x}_d - \\dot{x})]$ every millisecond so unexpected collisions yield immediately without waiting for the next neural forward pass.",
      formula: "\\tau_{1\\text{kHz}}(t) = J^\\top(q_t)\\!\\left[K_{\\text{VLA}}(x_{d,t} - x_t) + D_{\\text{VLA}}(\\dot{x}_{d,t} - \\dot{x}_t)\\right]",
      citations: ["compvla2026", "fact2026", "hogan1985"]
    },
    {
      id: "dd-51-step-4",
      slideId: "fact-compvla",
      title: "Precision Flow Schedules and Late-Step Wrench Conditioning in FACT",
      category: "architecture",
      markdown:
        "In standard conditional flow matching, uniform noise schedules spend most capacity on coarse macro-trajectories, leaving sub-millimeter contact alignment under-trained near $\\tau \\to 1$. **FACT** [@fact2026] skews sampling weight toward late denoising steps ($\\tau \\approx 1$) and injects encoded `100` to `500 Hz` wrist force-torque histories $F_{t-H:t}$ directly into the action expert. Combined with **CompVLA**'s [@compvla2026] online stiffness shaping, tight industrial insertions stay cleanly below `5 N`.",
      formula: "\\mathcal{L}_{\\text{FACT}} = \\mathbb{E}_{\\tau \\sim p_{\\text{late}}(\\tau)}\\!\\left[\\left\\|v_\\theta(A_t^\\tau, o_t, F_{t-H:t}, \\tau) - (A_t^1 - A_t^0)\\right\\|^2\\right]",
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
