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
      body: "Try sliding a wooden peg into a tight socket with your eyes closed. If you lock your wrist completely stiff, even a `2 mm` alignment miss bangs straight into the rim and stops cold. On screen right now, a two-link robot arm pushes a vertical peg downward into a metal socket whose mouth has an angled bevel called a **chamfer**. That angled ramp is designed to guide slightly off-center parts inward.\n\nWatch what happens under rigid position gains: lateral stiffness $K_x = 3200\\,\\text{N/m}$ (sideways pushback per meter of error) and axial stiffness $K_z = 1800\\,\\text{N/m}$ (downward pushback per meter of error). Because the controller refuses to yield sideways, a `2.2 mm` vision offset $\\varepsilon_x$ fights the steel wall directly. Notice the narrow orange oval around the peg tip and the red contact force arrow spiking past the `100 N` safety limit into a hard jam. This spike is a controller artifact caused by rigid gains fighting real wall geometry, and next we see how directional softness solves it.",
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
      body: "Slide 1 showed a stiff robot wrist jamming on a `2.2 mm` miss because it refused to flex sideways. Now keep the exact same `2.2 mm` offset, but soften sideways resistance to $K_x = 140\\,\\text{N/m}$ while keeping downward push firm at $K_z = 950\\,\\text{N/m}$. Using different stiffness along different axes is called **anisotropic stiffness**: soft horizontally, firm vertically.\n\nWhy does that directional split work so well? When the peg touches the angled chamfer, the ramp gently nudges the soft sideways wrist toward the hole center while the firm downward spring keeps pressing the peg deeper into the bore. Early assembly factories built this trick mechanically using spring-loaded **Remote Center of Compliance (RCC)** wrists. Modern torque-controlled robots reproduce that soft sideways feel purely in software, turning a violent collision into a smooth sub-`5 N` glide. Next, we trace how tip forces map back to the arm's shoulder and elbow motors.",
      callout:
        "Directional softness (soft sideways, firm downward) turns the exact same 2.2 mm miss into a clean sub-5 N slide.",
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
      body: "Slide 2 asked the peg tip to push softly sideways and firmly downward. Real robot motors do not sit inside the fingertip; they sit back at the shoulder joint (angle $q_1$) and the elbow joint (angle $q_2$). To create a desired tip force $F_{\\text{ext}}$ in **Cartesian space** (ordinary horizontal and vertical coordinates), the controller must compute the matching motor twists called **torques** $\\tau$, measured in newton-meters (`N·m`, force multiplied by lever arm).\n\nA posture-dependent matrix called the **geometric Jacobian** $J(q)$ links tiny joint angle changes $dq$ to tip movement via $dx = J(q)\\,dq$. Because mechanical work done by the motors ($\\tau^\\top dq$) must equal work done at the wrist ($F_{\\text{ext}}^\\top dx$), we obtain the exact transpose mapping $\\tau = J^\\top(q)\\,F_{\\text{ext}}$. Look at the blue shoulder arc and purple elbow arc on screen: bending or stretching the arm changes those lever arms, redistributing how one tip force loads each motor. Next, we use this torque map to build a programmable wrist spring.",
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
      body: "Slide 3 showed how the Jacobian transpose turns any desired tip force into shoulder and elbow motor torques. Now we decide what tip force to ask for during contact. **Hogan Cartesian impedance control** makes the robot wrist behave like a programmable spring and shock absorber: $F = K(x_d - x) + D(v_d - v)$. Here $x_d$ and $v_d$ are target position and velocity, stiffness $K$ acts like a spring pulling toward the target, and **damping** $D$ absorbs bounce so the wrist settles cleanly without ringing.\n\nLook at the dashed oval drawn around the peg tip on screen. That shape is the **compliance ellipse**, whose radius along each axis scales as $1/\\sqrt{K}$ (large radius means easy yielding, small radius means stiff resistance). A wide green horizontal oval tells you at a glance that the wrist will give way gently against a chamfer wall, whereas a narrow orange oval warns of rigid jamming. Next, we examine when surface roughness defeats even a soft wrist.",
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
      body: "Slide 4 showed how a wide horizontal compliance ellipse lets the peg yield sideways. Yet real contact physics sets a hard limit on passive springs whenever surfaces are rough. Pushing a peg against a bore wall creates two perpendicular components: **normal force** $F_n$ pressing straight into the wall, and **tangential drag** $F_t$ resisting sliding along the wall. Dry sliding obeys **Coulomb friction**, which locks the surfaces together whenever drag reaches $|F_t| = \\mu |F_n|$, where $\\mu$ is the dimensionless **friction coefficient**.\n\nCheck the new inset card in the top right. The shaded wedge is the **Coulomb friction cone**, whose half-angle is $\\theta_{\\text{cone}} = \\arctan(\\mu)$. As long as the resultant push vector stays cleanly inside the green zone, the peg glides downward. When surface roughness $\\mu$ rises to `0.48`, opposite corners of the tilted peg pinch against both bore walls in a real physical **two-point wedge lock**, stopping motion even with a compliant wrist. Next, we see how 2026 robot policies adapt to both compliance and wedging.",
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
      body: "Slides 1 through 5 exposed the core dilemma of robotic assembly: a robot wants stiff gains in open air for crisp speed, soft sideways compliance on chamfer contact, and instant awareness when rough friction begins to wedge. Modern **Vision-Language-Action (VLA)** policies (which we build from the ground up in Lab 5.2) map camera images and task text into smooth motion chunks via **flow denoising**, iteratively refining random noise into motor trajectories.\n\nTwo 2026 breakthroughs bridge camera-based policies with real contact mechanics. **CompVLA** teaches the policy to predict directional stiffness targets $(K_x, K_z)$ alongside position targets so the wrist softens automatically right before touching a chamfer. **FACT** feeds a fast rolling window of recent **wrist wrench** readings (6D forces and torques $F_{t-H:t}$) directly into the flow loop so the arm feels incipient wedging and keeps contact forces below `5 N`. Next, you will take control of the arm, stiffness, and friction yourself.",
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
      body: "Before adjusting wrist compliance at the peg tip, let us verify how tip contact forces travel back into the arm's two motors. On screen right now, the socket sits fixed while the two-link arm holds a posture with blue shoulder torque $\\tau_1$ and purple elbow torque $\\tau_2$ drawn as curved arcs around each joint. Remember from Slide 3 that the **geometric Jacobian** $J(q)$ relates joint speeds to tip speeds, and virtual work proves its transpose $\\tau = J^\\top(q)\\,F_{\\text{ext}}$ converts tip force into joint torques measured in `N·m`.\n\nBecause the entries of $J(q)$ depend on joint angles $(q_1, q_2)$, the exact same tip force loads the shoulder and elbow very differently when the arm bends versus stretches. Grab the blue **Wrist Target** handle directly on the canvas and reposition the wrist well away from its starting spot to reshape the elbow posture and shift the torque ratio between the two joints.",
      tryPrompt:
        "Drag the blue **Wrist Target** handle to a noticeably different arm posture and watch the blue shoulder and purple elbow torque arcs redistribute the same tip load.",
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
        prompt: "Reposition the wrist into a substantially different posture so the Jacobian lever arms shift the shoulder-to-elbow torque ratio.",
        hint: "Grab the blue Wrist Target handle near the peg tip and pull it several centimeters across the workspace to bend or extend the elbow.",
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
        "You just tested the static torque-force duality $\\tau = J^\\top(q)\\,F_{\\text{ext}}$ across different arm geometries. Pulling the wrist to a new configuration altered the perpendicular lever arms from each joint axis to the contact force line of action, which redistributed the load between the shoulder and elbow actuators. Real torque-controlled manipulators evaluate this matrix at `1 kHz` so software can command safe Cartesian forces without tripping a single joint's current limit.",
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
          body: "Step 1 proved that $J^\\top(q)$ converts any desired tip force into motor torques at the shoulder and elbow. Now we connect that torque map to real contact insertion by plugging in **Hogan Cartesian impedance**, $F = K(x_d - x) + D(v_d - v)$. Instead of demanding an exact position no matter how hard the wall pushes back, impedance makes the wrist act like a directional spring-damper.\n\nLook at the peg and chamfered socket now visible on screen. Even a tiny `2.2 mm` vision error makes the peg hit the angled rim first. When sideways spring stiffness $K_x$ is rigid, the wrist fights the steel ramp violently and drives contact force past `100 N`. Softening sideways stiffness lets the angled bevel steer the peg smoothly into the bore while the downward spring seats it home.",
          callout:
            "Keep sideways stiffness soft enough to absorb calibration error while keeping downward stiffness firm enough to seat the peg.",
          presetPatch: { kx: 2400, kz: 1600, friction: 0.22, offsetMm: 2.2 },
          visibleLayers: ["arm", "peg"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
        }
      ],
      body: "Now let us observe the classic failure mode of stiff vision-only policies on millimeter contact. The peg starts with a realistic `2.2 mm` camera calibration offset against the chamfered socket while sideways resistance $K_x$ is set rigidly high. Watch the narrow orange compliance oval and the red force arrow spike past the `100 N` safety limit as the wrist refuses to yield horizontally.\n\nYour goal is to clear this chamfer jam without moving the socket to zero error. Adjust the wrist's sideways compliance so the angled chamfer can self-center the peg gently into the bore and turn the status indicator green.",
      tryPrompt:
        "Clear the chamfer jam on the misaligned peg by making the wrist compliant in the direction that absorbs sideways error, and watch the compliance ellipse widen into green.",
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
        prompt: "Eliminate the chamfer jam on the misaligned peg so the wrist yields laterally into a clean, safe insertion.",
        hint: "Keep the socket offset nonzero and reduce Lateral Stiffness until the horizontal axis of the compliance ellipse widens and peak force drops well below 100 N.",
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
        "You just solved Hogan's directional compliance tradeoff on a real chamfered insertion. Reducing horizontal stiffness widened the lateral axis of the compliance ellipse ($1/\\sqrt{K_x}$), allowing the wall's angled reaction force to deflect the peg sideways toward the bore centerline instead of building a destructive collision spike. That mechanical yielding keeps peak contact force far below the `100 N` breaker limit even under millimeter visual noise.",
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
          body: "Step 2 showed that softening sideways stiffness lets a peg glide smoothly down a chamfer. You might wonder whether soft springs alone can solve every insertion task. Unfortunately, real contact physics introduces a hard friction barrier once the peg tilts slightly inside the bore.\n\nWhen opposite corners of the peg touch opposite bore walls simultaneously, a condition called **two-point wedging**, tangential surface drag fights the downward insertion force. The new inset card in the top right plots the **Coulomb friction cone** $|F_t| < \\mu |F_n|$ with half-angle $\\theta_{\\text{cone}} = \\arctan(\\mu)$. If surface roughness $\\mu$ climbs too high, friction overpowers the downward push and locks the peg solid no matter how neatly you tuned the passive springs.",
          callout:
            "Watch the top-right Coulomb friction cone: when rough surfaces push the contact force vector outside the sliding cone, passive compliance locks in a two-point wedge.",
          presetPatch: { kx: 420, kz: 1200, friction: 0.22, offsetMm: 2.4 },
          visibleLayers: ["arm", "peg", "cone"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.60, ny: 0.48 }
        }
      ],
      body: "Step 2 cleared the chamfer jam by softening the sideways wrist spring. Here we keep moderate compliance active and test the real physical boundary imposed by surface roughness $\\mu$. Look at the top-right **Friction Cone** card: the green interior marks force angles where sliding wins, while crossing the boundary $|F_t| = \\mu |F_n|$ transitions into sticking and two-point rim wedging.\n\nExplore how surface grip changes contact stability. Increase surface roughness until tangential drag breaches the sliding cone and locks the peg into a red wedge jam, then answer the Concept Check below.",
      tryPrompt:
        "Push the contact into a rough-surface regime where tangential drag breaches the sliding cone and triggers a red wedge lock, then complete the Concept Check.",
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
        prompt: "Create a high-friction contact regime that breaches the sliding cone and triggers a two-point wedge lock.",
        hint: "Watch the top-right Friction Cone card and increase the Friction slider until the contact vector crosses into the sticking region and the peg jams red.",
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
        "You just reproduced real two-point wedging governed by the Coulomb friction cone $|F_t| \\le \\mu |F_n|$. Increasing the roughness coefficient widened the sticking cone until tangential drag against opposing bore walls balanced the downward push completely. Because pushing harder only increases normal wall pressure and drag proportionally, passive springs alone cannot unstick a wedged part without active force sensing and corrective wiggle.",
      microCheck: {
        question:
          "A compliant robot arm inserts a slightly tilted metal peg into a dry, scratched bore with high friction $\\mu$, and the peg suddenly locks partway down. Why does simply pushing downward harder fail to free a two-point wedge lock?",
        options: [
          "Tangential drag grows proportionally with wall normal force ($|F_t| = \\mu |F_n|$), so extra downward push tightens the opposing rim pinch instead of sliding past the friction cone.",
          "High surface friction forces the 2-link geometric Jacobian $J(q)$ to become mathematically singular regardless of elbow angle.",
          "Increasing $\\mu$ automatically narrows the lateral compliance ellipse axis $1/\\sqrt{K_x}$ inside the impedance controller.",
          "Dry Coulomb friction reverses the direction of the chamfer normal force so gravity pushes the peg upward."
        ],
        correctIndex: 0,
        hint: "Compare how both the normal pinch force and the opposing tangential friction drag scale when you push harder on a tilted peg.",
        explanation:
          "During two-point wedging, the contact force angle lies inside the sticking boundary governed by $\\theta_{\\text{cone}} = \\arctan(\\mu)$. Pushing harder raises both normal force $F_n$ and maximum static drag $\\mu F_n$ together, locking the peg tighter until the controller senses the wrench and relieves the tilt."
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
          body: "Steps 1 through 3 uncovered why a single fixed set of position gains always fails somewhere: stiff gains track fast in open air but jam on millimeter contact, while blind passive springs still lock on rough walls. Two 2026 policy architectures solve this directly inside learned robot controllers.\n\n**CompVLA** predicts directional stiffness targets $(K_x, K_z)$ online right alongside the target pose $x_d$, softening the wrist immediately before touching a chamfer. **FACT** pairs that compliance with a rolling window of recent wrist wrench readings $F_{t-H:t}$ fed straight into the flow-matching policy, allowing tiny sub-millimeter corrections that keep contact forces below `5 N`. Next, you will find that balanced low-force operating window yourself.",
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
      body: "Now bring all three physical principles together: Jacobian torque mapping, directional impedance, and friction-aware contact force limits. Right now, both lateral and axial stiffness start high on a `2.2 mm` misalignment, causing violent jamming forces well above `100 N`.\n\nAct as a **CompVLA + FACT** controller tuning the wrist's impedance tensor $K = \\operatorname{diag}(K_x, K_z)$ right before chamfer contact. Shape both the sideways and downward stiffnesses so the peg centers itself softly, slides deep into the bore, and holds live contact force cleanly under `5 N`.",
      tryPrompt:
        "Shape both lateral and axial wrist stiffness so the misaligned peg clears the chamfer, seats deeply into the bore, and keeps live contact force below `5 N`.",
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
        prompt: "Achieve a deep, jam-free compliant insertion that keeps live contact force below `5 N`.",
        hint: "Make lateral stiffness very soft so the chamfer self-centers easily, and dial down axial stiffness from rigid levels so downward wall drag stays gentle.",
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
        "You just tuned the exact anisotropic impedance sweet spot that CompVLA learns to predict online. Very soft lateral stiffness allowed the chamfer to guide the peg smoothly into alignment, while moderating axial stiffness kept normal wall pressure and friction drag low enough to sustain sub-`5 N` insertion forces deep in the bore. Pairing this variable stiffness with FACT's wrist-wrench history gives modern VLAs human-like delicacy on tight tolerances.",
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
      title: "Virtual Work and the Transpose Jacobian",
      question:
        "A torque-controlled 2-link arm must exert a specific Cartesian contact force $F_{\\text{ext}}$ at its peg tip. Which formula converts that tip force into shoulder and elbow motor torques $\\tau$, and why?",
      options: [
        "Multiply by the Jacobian inverse, $\\tau = J^{-1}(q)\\,F_{\\text{ext}}$, because force scales inversely with link length.",
        "Multiply by the Jacobian transpose, $\\tau = J^\\top(q)\\,F_{\\text{ext}}$, derived from equating virtual work $\\tau^\\top dq = F_{\\text{ext}}^\\top dx$.",
        "Split $F_{\\text{ext}}$ equally between both motors because joint geometry cancels out in static contact.",
        "Multiply the tip force by lateral stiffness $K_x$ directly so both motors apply identical torque."
      ],
      correctIndex: 1,
      hint: "Equate mechanical power in joint space ($\\tau^\\top dq$) with power in Cartesian tip space ($F_{\\text{ext}}^\\top J(q)\\,dq$).",
      explanation:
        "Conservation of virtual mechanical work requires $\\tau^\\top dq = F_{\\text{ext}}^\\top dx = F_{\\text{ext}}^\\top J(q)\\,dq$ for every small displacement $dq$, which proves $\\tau = J^\\top(q)\\,F_{\\text{ext}}$.",
      presetPatch: { kx: 1800, kz: 950, friction: 0.22, offsetMm: 2.5 },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab51-q2",
      kicker: "Concept Check",
      title: "Why Anisotropic Stiffness Beats Rigid Position Gains",
      question:
        "Your robot inserts a chamfered metal connector with a `2 mm` camera calibration offset. Which Cartesian stiffness profile prevents violent rim jamming while still seating the part firmly?",
      options: [
        "Very stiff sideways ($K_x = 3400\\,\\text{N/m}$) and zero downward stiffness ($K_z = 0$) so the peg cannot bend.",
        "Maximally stiff in both horizontal and vertical directions so the motors overpower the socket chamfer.",
        "Soft laterally (low $K_x$) so the chamfer self-centers the wrist, paired with moderate axial stiffness ($K_z$) to push cleanly into the bore.",
        "Zero stiffness along every axis so gravity alone guides the connector without active control."
      ],
      correctIndex: 2,
      hint: "Separate the direction that must absorb alignment error from the direction that drives insertion depth.",
      explanation:
        "Anisotropic impedance keeps the horizontal compliance ellipse wide (low $K_x$) so the angled chamfer deflects the peg softly toward center without spiking forces past `100 N`, while firm axial $K_z$ drives smooth seating.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    },
    {
      id: "lab51-q3",
      kicker: "Concept Check",
      title: "Coulomb Friction Cone Sliding Threshold",
      question:
        "A peg pushes against a socket wall with normal force $F_n$ and tangential force $F_t$ on a surface with friction coefficient $\\mu$. What cone half-angle $\\theta_{\\text{cone}}$ marks the boundary between smooth sliding and sticking?",
      options: [
        "$\\theta_{\\text{cone}} = 90^\\circ$, independent of surface roughness $\\mu$.",
        "$\\theta_{\\text{cone}} = \\arcsin(\\mu)$, because tangential drag never depends on normal load.",
        "$\\theta_{\\text{cone}} = 1/\\mu$, making rougher surfaces easier to slide along.",
        "$\\theta_{\\text{cone}} = \\arctan(\\mu)$, corresponding to the Coulomb sliding limit $|F_t| < \\mu |F_n|$."
      ],
      correctIndex: 3,
      hint: "Evaluate the ratio of tangential force to normal force, $\\tan(\\theta_{\\text{cone}}) = |F_t|/|F_n|$, right at the sticking threshold.",
      explanation:
        "Because Coulomb friction caps static tangential resistance at $|F_t| = \\mu |F_n|$, the angle of the resultant contact force from the wall normal satisfies $\\tan(\\theta_{\\text{cone}}) = \\mu$, giving $\\theta_{\\text{cone}} = \\arctan(\\mu)$.",
      presetPatch: { kx: 420, kz: 1200, friction: 0.48, offsetMm: 2.4 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.08, nx: 0.6, ny: 0.48 }
    },
    {
      id: "lab51-q4",
      kicker: "Concept Check",
      title: "Why Pure Vision VLAs Struggle With Tight Assembly",
      question:
        "A vision-only VLA runs at `15 Hz` and commands stiff position targets ($K_x = 3400\\,\\text{N/m}$) during tight peg-in-hole assembly. Why does it frequently trip motor safety limits on a `2 mm` camera error?",
      options: [
        "High stiffness multiplies even a `2 mm` offset into massive contact force spikes faster than low-rate visual frames can observe and correct the jam.",
        "Camera encoders only measure horizontal pixel shifts and cannot estimate vertical insertion depth.",
        "Stiff position controllers drive the surface friction coefficient $\\mu$ to zero, causing uncontrolled acceleration.",
        "Vision policies cannot compute the Jacobian transpose $J^\\top(q)$ once the elbow bends."
      ],
      correctIndex: 0,
      hint: "Think about how fast contact force climbs when a rigid spring hits steel versus how long one camera frame takes to arrive.",
      explanation:
        "Rigid walls have huge physical stiffness, so a stiff position controller facing a `2 mm` calibration miss generates violent reaction spikes (`> 100 N`) in milliseconds, long before a visual feedback loop sees any pixel displacement.",
      presetPatch: { kx: 3400, kz: 1800, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.16, nx: 0.6, ny: 0.52 }
    },
    {
      id: "lab51-q5",
      kicker: "Concept Check",
      title: "How CompVLA and FACT Complement Each Other",
      question:
        "How do the 2026 architectures CompVLA and FACT work together to turn brittle vision-only policies into reliable sub-`5 N` assembly controllers?",
      options: [
        "Both remove wrist force sensors and double lateral position gains to push straight through chamfers.",
        "CompVLA adapts directional stiffness gains $(K_x, K_z)$ online before contact, while FACT conditions flow-matching denoising on recent wrist wrench history $F_{t-H:t}$.",
        "CompVLA discretizes continuous torques into `256` text tokens while FACT replaces impedance with open-loop replay.",
        "FACT locks lateral motion whenever friction $\\mu$ exceeds `0.1` so the peg only moves vertically."
      ],
      correctIndex: 1,
      hint: "Compare what extra output CompVLA predicts with what extra sensory history FACT feeds into the flow policy.",
      explanation:
        "CompVLA shapes mechanical compliance proactively by predicting $(K_x, K_z)$ alongside target pose, while FACT feeds high-rate wrist force/torque history into flow denoising so the arm senses and resolves wedging immediately.",
      presetPatch: { kx: 220, kz: 1000, friction: 0.22, offsetMm: 2.2 },
      visibleLayers: ["arm", "peg", "cone"],
      camera: { scale: 1.14, nx: 0.56, ny: 0.54 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-51-intro-1",
      slideId: "intro-1-rigid-jam",
      title: "Series Stiffness and Millimeter Contact Force Spikes",
      category: "theory",
      markdown:
        "When a stiff position-controlled robot contacts a rigid metal chamfer, the robot controller stiffness $K_x$ acts in series with the structural environment stiffness $K_{\\text{env}}$. The effective contact stiffness is $K_{\\text{eff}} = (K_x^{-1} + K_{\\text{env}}^{-1})^{-1}$. Because steel sockets have $K_{\\text{env}} \\gg K_x$, a stiff gain like $K_x = 3200\\,\\text{N/m}$ multiplied by a `2.2 mm` vision calibration error produces severe lateral contact loads, which combine with chamfer wedging geometry to blow past `100 N` safety limits in milliseconds.",
      formula: "F_{\\text{contact}} = K_{\\text{eff}}\\,\\Delta x = \\frac{K_x K_{\\text{env}}}{K_x + K_{\\text{env}}}\\,\\Delta x",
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
