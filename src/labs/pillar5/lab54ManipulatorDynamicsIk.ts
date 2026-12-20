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
  DEFAULT_THREE_LINK_LENGTHS,
  DEFAULT_TWO_LINK_PARAMS,
  computeComputedTorqueControl,
  computeManipulability2Link,
  computeNullSpace3Link,
  computeThreeLinkFk,
  computeTwoLinkFk,
  computeTwoLinkMatrices,
  solveDlsIk2Link,
  stepTwoLinkRk4,
  wrapAngle,
  type TwoLinkState,
  type Vec2,
  type Vec3
} from "../../sim/manipulatorTactile";

export type ManipulatorMode = "dynamics" | "ik" | "nullspace";

export interface ManipulatorTracePoint {
  t: number;
  trackErr: number;
  tau1: number;
  tau2: number;
}

export interface ManipulatorSimState {
  // 2-link state
  arm: TwoLinkState;
  // 3-link redundant state
  q3: Vec3;
  // Target anchor (m)
  targetX: number;
  targetY: number;
  // External wrench at EE (N)
  fExtX: number;
  fExtY: number;
  // Null-space preferred elbow bias point (m)
  postureX: number;
  postureY: number;
  // Latest diagnostics
  lastTau: Vec2;
  lastDlsNorm: number;
  lastExactInvNorm: number;
  lastNullEeResidual: number;
  lastNullQdNorm: number;
  history: ManipulatorTracePoint[];
  lastMode: string;
}

function getLayout(safe: SafeRect) {
  const pad = 16;
  const innerX = safe.x + pad + 12;
  const innerY = safe.y + pad + 36;
  const innerW = Math.max(200, safe.w - pad * 2 - 24);
  const innerH = Math.max(200, safe.h - pad * 2 - 48);

  const maxReach = DEFAULT_TWO_LINK_PARAMS.l1 + DEFAULT_TWO_LINK_PARAMS.l2; // 0.83 m
  const scale = Math.min((innerW * 0.48) / maxReach, (innerH * 0.44) / maxReach);
  const shoulderX = innerX + innerW * 0.38;
  const shoulderY = innerY + innerH * 0.56;

  return { innerX, innerY, innerW, innerH, shoulderX, shoulderY, scale, maxReach };
}

function analytic2LinkIk(tx: number, ty: number, elbowDown = true): Vec2 {
  const { l1, l2 } = DEFAULT_TWO_LINK_PARAMS;
  const rRaw = Math.hypot(tx, ty);
  const rMin = Math.abs(l1 - l2) + 0.02;
  const rMax = l1 + l2 - 0.004;
  const r = clamp(rRaw, rMin, rMax);
  const s = rRaw > 1e-6 ? r / rRaw : 1;
  const x = rRaw > 1e-6 ? tx * s : r;
  const y = rRaw > 1e-6 ? ty * s : 0;

  const cosQ2 = clamp((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1);
  const sinMag = Math.sqrt(Math.max(0, 1 - cosQ2 * cosQ2));
  const q2 = elbowDown ? Math.atan2(sinMag, cosQ2) : -Math.atan2(sinMag, cosQ2);
  const k1 = l1 + l2 * Math.cos(q2);
  const k2 = l2 * Math.sin(q2);
  const q1 = Math.atan2(y, x) - Math.atan2(k2, k1);
  return [q1, q2];
}

function desiredTrajectoryAt(sim: ManipulatorSimState, time: number, mode: ManipulatorMode): {
  xd: number;
  yd: number;
  qd: Vec2;
  qdd: Vec2;
  qTarget: Vec2;
} {
  if (mode !== "dynamics") {
    const qTarget = analytic2LinkIk(sim.targetX, sim.targetY, true);
    return { xd: sim.targetX, yd: sim.targetY, qd: [0, 0], qdd: [0, 0], qTarget };
  }

  // Smooth orbital excitation around the target anchor so C(q,qd)qd & M_12 coupling are active
  const ax = 0.11;
  const ay = 0.08;
  const w = 2.1;
  const xd = sim.targetX + ax * Math.cos(w * time);
  const yd = sim.targetY + ay * Math.sin(w * time);
  const qTarget = analytic2LinkIk(xd, yd, true);

  // Numerical central-difference desired joint velocity & acceleration for exact feedforward
  const eps = 1e-3;
  const qPlus = analytic2LinkIk(
    sim.targetX + ax * Math.cos(w * (time + eps)),
    sim.targetY + ay * Math.sin(w * (time + eps)),
    true
  );
  const qMinus = analytic2LinkIk(
    sim.targetX + ax * Math.cos(w * (time - eps)),
    sim.targetY + ay * Math.sin(w * (time - eps)),
    true
  );
  const qd: Vec2 = [
    wrapAngle(qPlus[0] - qMinus[0]) / (2 * eps),
    wrapAngle(qPlus[1] - qMinus[1]) / (2 * eps)
  ];
  const qdd: Vec2 = [
    (wrapAngle(qPlus[0] - qTarget[0]) + wrapAngle(qMinus[0] - qTarget[0])) / (eps * eps),
    (wrapAngle(qPlus[1] - qTarget[1]) + wrapAngle(qMinus[1] - qTarget[1])) / (eps * eps)
  ];

  return { xd, yd, qd, qdd, qTarget };
}

function getNullSpaceDrive(sim: ManipulatorSimState, time: number): Vec3 {
  const angleBias = Math.atan2(sim.postureY, sim.postureX);
  const qPref: Vec3 = [
    angleBias + 0.55 * Math.sin(time * 1.15),
    -0.85 - 0.55 * Math.cos(time * 1.15),
    0.75 + 0.35 * Math.sin(time * 0.8)
  ];
  return [
    2.4 * wrapAngle(qPref[0] - sim.q3[0]),
    2.4 * wrapAngle(qPref[1] - sim.q3[1]),
    2.4 * wrapAngle(qPref[2] - sim.q3[2])
  ];
}

const ManipulatorInspector: React.FC<LabInspectorProps<ManipulatorSimState>> = ({
  sim,
  params,
  time
}) => {
  const mode = String(params.mode ?? "dynamics") as ManipulatorMode;
  const lambda = Number(params.dampingLambda ?? 0.08);

  if (mode === "ik") {
    // Compare ||J^{-1} e|| vs ||J^T (J J^T + lambda^2 I)^{-1} e|| across q2 -> 0
    const W = 276;
    const H = 148;
    const padL = 36;
    const padR = 12;
    const padT = 16;
    const padB = 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 12;

    const invPts: string[] = [];
    const dlsPts: string[] = [];
    for (let i = 0; i <= 40; i++) {
      const q2Val = 0.015 + (i / 40) * 1.15;
      const res = solveDlsIk2Link(0.35, q2Val, 0.84, 0.25, lambda, DEFAULT_TWO_LINK_PARAMS, 1);
      const px = padL + ((1.165 - q2Val) / 1.15) * plotW;
      const yInv = padT + plotH - (clamp(res.dqExactInvNorm, 0, maxY) / maxY) * plotH;
      const yDls = padT + plotH - (clamp(res.dqDlsNorm, 0, maxY) / maxY) * plotH;
      invPts.push(`${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${yInv.toFixed(1)}`);
      dlsPts.push(`${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${yDls.toFixed(1)}`);
    }

    const q2Now = clamp(Math.abs(sim.arm.q2), 0.015, 1.165);
    const curX = padL + ((1.165 - q2Now) / 1.15) * plotW;
    const manip = computeManipulability2Link(sim.arm.q1, sim.arm.q2);

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "10px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
        "Singularity Gain: Exact ||J⁻¹ e|| vs DLS (λ=" + lambda.toFixed(3) + ")"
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
        React.createElement("line", {
          x1: curX,
          y1: padT,
          x2: curX,
          y2: padT + plotH,
          stroke: PALETTE.slate,
          strokeWidth: 1.2,
          strokeDasharray: "3 3"
        }),
        React.createElement("path", {
          d: invPts.join(" "),
          fill: "none",
          stroke: PALETTE.red,
          strokeWidth: 2,
          strokeDasharray: "4 3"
        }),
        React.createElement("path", {
          d: dlsPts.join(" "),
          fill: "none",
          stroke: PALETTE.blue,
          strokeWidth: 2.4
        }),
        React.createElement(
          "text",
          { x: padL + 4, y: padT + 10, fontSize: 9, fontWeight: 700, fill: PALETTE.red },
          "Exact J⁻¹ (blows up)"
        ),
        React.createElement(
          "text",
          { x: padL + 4, y: padT + 22, fontSize: 9, fontWeight: 700, fill: PALETTE.blue },
          "DLS Jᵀ(JJᵀ+λ²I)⁻¹ (bounded)"
        ),
        React.createElement(
          "text",
          { x: padL, y: H - 7, fontSize: 8.5, fill: PALETTE.sub },
          "q₂ = 66°"
        ),
        React.createElement(
          "text",
          { x: W - padR, y: H - 7, textAnchor: "end", fontSize: 8.5, fill: PALETTE.red },
          "q₂ → 0° (Singular)"
        )
      ),
      React.createElement(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: "6px",
            fontSize: "10.5px",
            fontFamily: "monospace"
          }
        },
        React.createElement(
          "div",
          {
            style: {
              padding: "6px 8px",
              borderRadius: "8px",
              background: "#f8fafc",
              border: `1px solid ${PALETTE.line}`
            }
          },
          `σ₁=${manip.sigma1.toFixed(3)} σ₂=${manip.sigma2.toFixed(3)}`
        ),
        React.createElement(
          "div",
          {
            style: {
              padding: "6px 8px",
              borderRadius: "8px",
              background: "#f8fafc",
              border: `1px solid ${PALETTE.line}`
            }
          },
          `w=|det J|=${manip.yoshikawaIndex.toFixed(3)}`
        )
      )
    );
  }

  if (mode === "nullspace") {
    const qd0 = getNullSpaceDrive(sim, time);
    const ns = computeNullSpace3Link(sim.q3, qd0, DEFAULT_THREE_LINK_LENGTHS, [0, 0], 0);
    const qd0Norm = Math.hypot(qd0[0], qd0[1], qd0[2]);
    const qdNullNorm = Math.hypot(ns.qdNull[0], ns.qdNull[1], ns.qdNull[2]);

    const rows = [
      { label: "Input ||q̇₀||", val: qd0Norm, max: 5, color: PALETTE.slate, unit: "rad/s" },
      {
        label: "Null ||(I-J⁺J)q̇₀||",
        val: qdNullNorm,
        max: 5,
        color: PALETTE.purple,
        unit: "rad/s"
      },
      {
        label: "EE Drift ||J q̇_null||",
        val: ns.eeResidualNorm,
        max: 0.05,
        color: PALETTE.green,
        unit: "m/s"
      }
    ];

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
        "3-Link Null-Space Projection N = I₃ − J⁺J"
      ),
      ...rows.map((row, idx) =>
        React.createElement(
          "div",
          { key: idx, style: { display: "flex", alignItems: "center", gap: "8px", fontSize: "10.5px" } },
          React.createElement(
            "span",
            { style: { width: "112px", color: PALETTE.ink, fontWeight: 600 } },
            row.label
          ),
          React.createElement(
            "div",
            {
              style: {
                flex: 1,
                height: "8px",
                background: PALETTE.soft,
                borderRadius: "4px",
                overflow: "hidden"
              }
            },
            React.createElement("div", {
              style: {
                width: `${clamp((row.val / row.max) * 100, 1.5, 100)}%`,
                height: "100%",
                background: row.color,
                borderRadius: "4px"
              }
            })
          ),
          React.createElement(
            "span",
            { style: { width: "70px", textAlign: "right", fontFamily: "monospace", fontWeight: 600 } },
            `${row.val < 1e-3 ? row.val.toExponential(1) : row.val.toFixed(2)} ${row.unit}`
          )
        )
      ),
      React.createElement(
        "div",
        {
          style: {
            fontSize: "10px",
            color: PALETTE.sub,
            background: "#f8fafc",
            borderRadius: "8px",
            padding: "8px",
            border: `1px solid ${PALETTE.line}`,
            fontFamily: "monospace"
          }
        },
        `q = [${sim.q3.map((v) => ((v * 180) / Math.PI).toFixed(0) + "°").join(", ")}]`
      )
    );
  }

  // Dynamics mode: Live tracking error & M(q) matrix inspector
  const W = 276;
  const H = 128;
  const padL = 34;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const hist = sim.history;
  const maxErr = 0.25;

  const pathD =
    hist.length > 1
      ? hist
          .map((pt, i) => {
            const px = padL + (i / Math.max(1, hist.length - 1)) * plotW;
            const py = padT + plotH - (clamp(pt.trackErr, 0, maxErr) / maxErr) * plotH;
            return `${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`;
          })
          .join(" ")
      : `M ${padL} ${padT + plotH}`;

  const mats = computeTwoLinkMatrices(sim.arm.q1, sim.arm.q2, sim.arm.qd1, sim.arm.qd2);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
      "Cartesian Tracking Error ||x_d − x|| (m)"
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
      React.createElement("path", {
        d: pathD,
        fill: "none",
        stroke: PALETTE.blue,
        strokeWidth: 2.2
      }),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + 4, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "0.25m"
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + plotH, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "0"
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          padding: "7px 9px",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`,
          fontFamily: "monospace",
          fontSize: "9.2px",
          color: PALETTE.ink
        }
      },
      `M(q) = [[${mats.M[0][0].toFixed(2)}, ${mats.M[0][1].toFixed(2)}], [${mats.M[1][0].toFixed(2)}, ${mats.M[1][1].toFixed(2)}]] kg·m²`
    )
  );
};

export const lab54ManipulatorDynamicsIk: LabDefinition<ManipulatorSimState> = {
  slug: "manipulator-dynamics-dls-ik",
  code: "5.4",
  pillarId: "pillar5",
  title: "Manipulator Dynamics, Manipulability & DLS IK",
  shortTitle: "Manipulator Dynamics & IK",
  subtitle:
    "RK4 Euler-Lagrange M(q)q̈ + C(q,q̇)q̇ + g(q), computed-torque ablation, Yoshikawa SVD ellipsoids, DLS IK & 3-link null-space.",
  tags: ["Physics Theory", "Robotics", "Foundational"],
  previewKind: "manipulator",
  controlsSummary: "Drag Target / Wrench / Posture · Ablate ĝ, Ĉ, M₁₂ · Tune DLS λ",
  landmarkPapers: ["lynch2017", "siciliano2009", "hogan1985"],
  hasTransport: true,
  defaultParams: {
    mode: "dynamics",
    dampingLambda: 0.08,
    kp: 64,
    useGravityComp: true,
    useCoriolisComp: true,
    useOffDiagM12: true
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab Mode",
      options: [
        { value: "dynamics", label: "2-Link Dynamics" },
        { value: "ik", label: "DLS vs J⁻¹ IK" },
        { value: "nullspace", label: "3-Link Null-Space" }
      ]
    },
    {
      kind: "slider",
      key: "dampingLambda",
      label: "DLS Damping λ",
      min: 0.005,
      max: 0.35,
      step: 0.005,
      visibleWhen: (p) => p.mode === "ik"
    },
    {
      kind: "slider",
      key: "kp",
      label: "Computed-Torque Gain K_p",
      min: 10,
      max: 140,
      step: 5,
      unit: "s⁻²",
      visibleWhen: (p) => p.mode === "dynamics"
    },
    {
      kind: "toggle",
      key: "useGravityComp",
      label: "Gravity Comp ĝ(q)",
      visibleWhen: (p) => p.mode === "dynamics"
    },
    {
      kind: "toggle",
      key: "useCoriolisComp",
      label: "Coriolis Comp Ĉ(q,q̇)q̇",
      visibleWhen: (p) => p.mode === "dynamics"
    },
    {
      kind: "toggle",
      key: "useOffDiagM12",
      label: "Inertial Coupling M₁₂",
      visibleWhen: (p) => p.mode === "dynamics"
    }
  ],
  presets: [
    {
      id: "full-computed-torque",
      label: "Full Computed Torque",
      description:
        "All dynamic model terms (ĝ, Ĉ, M₁₂) active: exact feedback linearization tracks the orbital reference smoothly.",
      params: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      }
    },
    {
      id: "missing-gravity-m12",
      label: "No Gravity / Coupling Comp",
      description:
        "Disables ĝ(q) and M₁₂ inertial coupling so the arm droops under gravity and exhibits cross-joint oscillation.",
      params: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 45,
        useGravityComp: false,
        useCoriolisComp: false,
        useOffDiagM12: false
      }
    },
    {
      id: "singularity-dls",
      label: "Singularity & DLS IK",
      description:
        "Target pushed near full extension (q₂ → 0) where J⁻¹ blows up while DLS Jᵀ(JJᵀ + λ²I)⁻¹ stays smooth and bounded.",
      params: {
        mode: "ik",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      }
    },
    {
      id: "redundant-nullspace",
      label: "3-Link Redundant Null-Space",
      description:
        "3-DOF planar arm continuously reconfigures internal elbow posture via (I − J⁺J)q̇₀ while keeping the end-effector pinned.",
      params: {
        mode: "nullspace",
        dampingLambda: 0.05,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      }
    }
  ],
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Manipulator Mechanics",
      title: "Why Fast Robot Arms Need Physics Inside Their Controllers",
      body: "Swinging a heavy robotic arm smoothly along a curved path looks effortless only when the controller anticipates gravity, centrifugal swing, and how moving the elbow tugs on the shoulder. Without those physical terms, even high-gain motors droop, overshoot, and fight themselves.",
      callout: "Model-based torque cancellation turns coupled nonlinear links into a crisp, predictable follower.",
      presetPatch: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleLayers: ["arm"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.52, ny: 0.48 }
    },
    {
      id: "intro-2-visual",
      kicker: "Visual Guide",
      title: "Reading Reach Rings & Speed vs. Force Ellipses",
      body: "The dashed circles mark the arm's outer and inner workspace limits, while the green dot traces the moving target orbit. At the wrist, the dashed blue oval shows where the tip can move fastest, and the solid orange oval shows where the links brace hardest to push.",
      callout: "As the arm nears full stretch, the blue speed ellipse flattens while the orange force ellipse elongates along the links.",
      presetPatch: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 75,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleLayers: ["arm", "ellipsoid"],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: true,
      camera: { scale: 1.20, nx: 0.55, ny: 0.46 }
    }
  ],
  steps: [
    {
      id: "lagrangian-dynamics",
      title: "RK4 Euler-Lagrange Gravity & M₁₂ Coupling",
      body: "We begin by examining how multi-link inertia and gravity pull on a moving robot arm before solving kinematics. Computed-torque control uses an inverse dynamics model to cancel gravity and inertial coupling so feedback gains only clean up tiny errors. Watch the arm follow the green dot around the dashed blue orbit, then disable gravity compensation to see it sag below the path.",
      tryPrompt:
        "Toggle Gravity Comp ĝ(q) OFF (and try toggling Inertial Coupling M₁₂ OFF) to observe gravitational sag and cross-joint tracking error.",
      presetPatch: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleControls: ["useGravityComp", "useOffDiagM12", "useCoriolisComp"],
      visibleLayers: ["arm"],
      focusHandles: ["target", "fext"],
      hudIndices: [0, 3, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Toggle Gravity Comp ĝ(q) OFF to expose uncompensated gravitational sag",
        check: (_sim, params) => !Boolean(params.useGravityComp),
        progressText: (sim, params) => {
          const gravOn = Boolean(params.useGravityComp);
          const m12On = Boolean(params.useOffDiagM12);
          const fk = computeTwoLinkFk(sim.arm.q1, sim.arm.q2);
          const errMm = Math.hypot(sim.targetX - fk.x, sim.targetY - fk.y) * 1000;
          return `ĝ(q): ${gravOn ? "ON" : "OFF ✓"} · M₁₂: ${m12On ? "ON" : "OFF"} · Tip Δ ≈ ${errMm.toFixed(0)} mm`;
        },
        insight:
          "Computed-torque control cancels nonlinear gravity, Coriolis, and inertial coupling to yield decoupled linear error dynamics."
      },
      whyExplanation:
        "Disabling gravity compensation left the links sagging beneath the green reference dot because feedback error alone had to hold up the arm's weight. High-speed robot controllers rely on inverse dynamics models so trajectory tracking stays crisp without needing dangerously stiff motor gains.",
      takeaway:
        "Canceling gravity and off-diagonal inertial coupling linearizes two-link manipulator tracking; ablating them causes sag and oscillation.",
      formalization: {
        label: "Euler-Lagrange & Computed Torque",
        formula: "M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau + J^\\top(q) F_{\\text{ext}}",
        note: "Feeding $\\tau = \\hat{M}(q)(\\ddot{q}_d + K_d\\dot{e} + K_p e) + \\hat{C}(q,\\dot{q})\\dot{q} + \\hat{g}(q)$ reduces closed-loop error to $\\ddot{e} + K_d\\dot{e} + K_p e = 0$ [@lynch2017; @siciliano2009].",
        citations: ["lynch2017", "siciliano2009"]
      }
    },
    {
      id: "manipulability-ellipsoids",
      title: "SVD Yoshikawa Velocity vs Force Duality",
      body: "Even with exact torque compensation, posture restricts how fast an arm moves or how hard it pushes in each direction. Manipulability ellipsoids plot Jacobian singular values as orthogonal speed and force ovals at the wrist. Pull Target x_d toward the outer ring to watch the dashed blue speed oval flatten while the solid orange force oval elongates.",
      tryPrompt:
        "Drag Target x_d outward toward the outer workspace circle (r ≥ 0.70 m) to flatten the velocity ellipsoid, then answer the Concept Check.",
      presetPatch: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleControls: ["kp"],
      visibleLayers: ["arm", "ellipsoid"],
      focusHandles: ["target"],
      hudIndices: [1, 2, 0],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.15, nx: 0.54, ny: 0.48 },
      goal: {
        prompt: "Drag Target x_d outward toward full extension (r ≥ 0.70 m)",
        check: (sim) => Math.hypot(sim.targetX, sim.targetY) >= 0.70,
        progressText: (sim) => {
          const r = Math.hypot(sim.targetX, sim.targetY);
          const manip = computeManipulability2Link(sim.arm.q1, sim.arm.q2);
          return `Reach r = ${r.toFixed(2)} / 0.70 m · κ(J) = ${manip.conditionNumber.toFixed(1)}`;
        },
        insight:
          "Velocity and force capabilities are orthogonal duals: directions with zero kinematic motion transmit arbitrarily high structural force."
      },
      whyExplanation:
        "Pulling the target toward the outer ring straightened the elbow, collapsing radial tip speed while aligning maximum structural push along the outstretched links. Trajectory planners monitor this condition number so robots avoid awkward poses where fine movements lose responsiveness.",
      microCheck: {
        question:
          "As a 2-link arm stretches toward full extension (q2 -> 0), what happens to its Yoshikawa velocity and force manipulability ellipsoids?",
        options: [
          "The velocity ellipsoid collapses radially (sigma_min -> 0) while the force ellipsoid elongates along the radial direction (1/sigma_min -> infinity)",
          "Both velocity and force ellipsoids expand into equal isotropic circles",
          "The velocity ellipsoid aligns purely radially and manipulability w = |det J| reaches its maximum"
        ],
        correctIndex: 0,
        hint: "Watch the dashed blue velocity ellipse vs solid orange force ellipse as you pull Target x_d toward the outer circle.",
        explanation:
          "At full extension q2 = 0, no joint velocity can move the tip radially (sigma_2 -> 0), so radial velocity capability vanishes while radial structural force transmission 1/sigma_2 grows large."
      },
      takeaway:
        "Velocity and force manipulability ellipsoids share principal axes with reciprocal semi-axes (σᵢ vs 1/σᵢ).",
      formalization: {
        label: "SVD Velocity & Force Ellipsoids",
        formula: "J = U \\Sigma V^\\top, \\qquad v^\\top(JJ^\\top)^{-1}v \\le 1 \\;(\\sigma_i), \\qquad F^\\top(JJ^\\top)F \\le 1 \\;(1/\\sigma_i)",
        note: "Yoshikawa's manipulability index $w = \\sqrt{\\det(JJ^\\top)} = \\sigma_1 \\sigma_2$ vanishes at full extension $q_2 = 0$ [@lynch2017].",
        citations: ["lynch2017"]
      }
    },
    {
      id: "dls-vs-pinv-ik",
      title: "Singularity Blowup vs Damped Least-Squares IK",
      body: "That collapsing speed oval creates a numerical trap whenever an inverse kinematics solver tries to track an out-of-reach target. Exact Jacobian inversion divides radial error by a near-zero singular value, commanding unbounded joint spikes. Damped Least-Squares adds a small regularizer λ to cap joint steps; raise λ on the slider to clear the red blowup badge on the canvas.",
      tryPrompt:
        "Raise DLS Damping λ from 0.01 to 0.08 or higher (and drag Target x_d beyond the outer ring) to keep joint steps bounded.",
      presetPatch: {
        mode: "ik",
        dampingLambda: 0.01,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleControls: ["dampingLambda"],
      visibleLayers: ["arm", "ellipsoid", "ik"],
      focusHandles: ["target"],
      hudIndices: [0, 2, 3, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.56, ny: 0.50 },
      goal: {
        prompt: "Raise DLS Damping λ ≥ 0.08 to regularize the singularity step",
        check: (_sim, params) => Number(params.dampingLambda ?? 0.01) >= 0.08,
        progressText: (sim, params) => {
          const lam = Number(params.dampingLambda ?? 0.01);
          return `λ = ${lam.toFixed(3)} / 0.080 · ||Δq_dls|| = ${sim.lastDlsNorm.toFixed(3)} vs ||Δq_inv|| = ${sim.lastExactInvNorm > 99 ? ">99" : sim.lastExactInvNorm.toFixed(2)}`;
        },
        insight:
          "Damping replaces 1/σᵢ with σᵢ/(σᵢ² + λ²), cutting off singular amplification while preserving smooth tracking."
      },
      whyExplanation:
        "Increasing the damping factor capped the joint step size even as exact matrix inversion blew up near full extension. Real-time inverse kinematics solvers in teleoperation and industrial arms rely on this damping so slightly out-of-reach targets never command violent joint snaps.",
      takeaway:
        "Damped Least-Squares caps joint velocity near singularities by filtering 1/σᵢ through σᵢ/(σᵢ² + λ²).",
      formalization: {
        label: "Damped Least-Squares (Levenberg-Marquardt) IK",
        formula: "\\Delta q_{\\text{dls}} = J^\\top (J J^\\top + \\lambda^2 I)^{-1} e = \\sum_{i=1}^2 \\frac{\\sigma_i}{\\sigma_i^2 + \\lambda^2} (u_i^\\top e)\\, v_i",
        note: "Minimizing $\\|J\\Delta q - e\\|^2 + \\lambda^2\\|\\Delta q\\|^2$ guarantees $\\|\\Delta q_{\\text{dls}}\\| \\le \\|e\\|/(2\\lambda)$ across kinematic singularities [@siciliano2009; @lynch2017].",
        citations: ["siciliano2009", "lynch2017"]
      }
    },
    {
      id: "redundant-nullspace",
      title: "3-Link Redundant Null-Space Self-Motion",
      body: "Finally, adding a third link gives more joints than tip coordinates, unlocking internal posture control without disturbing the task. A null-space projector filters elbow preferences through the Jacobian kernel so they create zero end-effector velocity. Drag the purple Posture Bias handle to swing the elbow along the purple arrow while the wrist stays pinned.",
      tryPrompt:
        "Drag the purple Posture Bias q̇₀ handle at least 12 cm around the workspace and watch the elbow reconfigure around the pinned tip.",
      presetPatch: {
        mode: "nullspace",
        dampingLambda: 0.05,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleControls: ["mode"],
      visibleLayers: ["arm", "ellipsoid", "ik", "nullspace"],
      focusHandles: ["posture", "target"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 },
      goal: {
        prompt: "Drag Posture Bias q̇₀ ≥ 12 cm to steer null-space elbow motion with zero tip drift",
        check: (sim) => Math.hypot(sim.postureX - 0.26, sim.postureY - 0.36) >= 0.12,
        progressText: (sim) => {
          const dispCm = Math.hypot(sim.postureX - 0.26, sim.postureY - 0.36) * 100;
          return `Posture Δ = ${dispCm.toFixed(1)} / 12.0 cm · ||J q̇_null|| = ${sim.lastNullEeResidual.toExponential(1)}`;
        },
        insight:
          "Because (I − J⁺J) projects orthogonally onto the kernel of J, secondary posture tasks create zero end-effector velocity."
      },
      whyExplanation:
        "Dragging the posture target swung the intermediate joints into a new configuration while the orthogonal projector kept the tip velocity effectively zero. Seven-DOF robot arms and humanoids use this exact null-space split to dodge obstacles with their elbows without disturbing a delicate grasp.",
      takeaway:
        "Orthogonal null-space projection (I − J⁺J) enables obstacle avoidance and posture control without disturbing the pinned end-effector.",
      formalization: {
        label: "Redundant Null-Space Projector",
        formula: "\\dot{q} = J^+ \\dot{x}_d + (I - J^+ J)\\dot{q}_0, \\qquad J(I - J^+ J)\\dot{q}_0 = 0",
        note: "With $n = 3$ joints and $m = 2$ task coordinates, the 1D kernel $\\mathcal{N}(J)$ supports continuous internal self-motion [@hogan1985; @lynch2017].",
        citations: ["hogan1985", "lynch2017"]
      }
    }
  ],
  diveDeeper: [
    {
      id: "dd-euler-lagrange",
      title: "Euler-Lagrange Manipulator Equations & Skew-Symmetry",
      category: "theory",
      markdown:
        "From the Lagrangian $\\mathcal{L} = \\frac{1}{2}\\dot{q}^\\top M(q)\\dot{q} - V(q)$, Christoffel symbols of the first kind yield a Coriolis matrix $C(q, \\dot{q})$ such that $\\dot{M}(q) - 2 C(q, \\dot{q})$ is **strictly skew-symmetric**, directly proving passivity ($\\dot{E} = \\dot{q}^\\top \\tau$). Canceling $\\hat{C}\\dot{q} + \\hat{g}$ and multiplying by $\\hat{M}$ linearizes the plant.",
      formula:
        "M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau + J^\\top(q)F_{\\text{ext}}, \\qquad v^\\top (\\dot{M} - 2C) v = 0",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-dls-manipulability",
      title: "SVD Manipulability & Damped Least-Squares IK",
      category: "theory",
      markdown:
        "By the SVD $J = \\sum_{i=1}^2 \\sigma_i u_i v_i^\\top$, the DLS step minimizes $\\|J\\Delta q - e\\|^2 + \\lambda^2\\|\\Delta q\\|^2$, replacing $1/\\sigma_i$ with the smooth filter $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$ that vanishes cleanly as $\\sigma_i \\to 0$ instead of blowing up.",
      formula:
        "\\Delta q_{\\text{dls}} = J^\\top (J J^\\top + \\lambda^2 I)^{-1} e = \\sum_{i=1}^2 \\frac{\\sigma_i}{\\sigma_i^2 + \\lambda^2} (u_i^\\top e) v_i",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "dd-nullspace-control",
      title: "Task-Prioritized Null-Space Projection",
      category: "architecture",
      markdown:
        "In redundant manipulators ($n > m$), impedance or operational-space task torques/velocities are combined with secondary posture, joint-limit, or obstacle-avoidance objectives via the orthogonal null-space projector $I - J^+ J$ [@hogan1985; @lynch2017].",
      formula:
        "\\dot{q} = J^+ \\dot{x}_d + (I - J^+ J)\\dot{q}_0, \\qquad J (I - J^+ J)\\dot{q}_0 = 0",
      citations: ["hogan1985", "lynch2017"]
    }
  ],
  initSim(params: LabParams): ManipulatorSimState {
    const targetX = 0.52;
    const targetY = 0.24;
    const q0 = analytic2LinkIk(targetX, targetY, true);
    return {
      arm: { q1: q0[0], q2: q0[1], qd1: 0, qd2: 0 },
      q3: [0.65, -1.15, 0.85],
      targetX,
      targetY,
      fExtX: 0,
      fExtY: 0,
      postureX: 0.26,
      postureY: 0.36,
      lastTau: [0, 0],
      lastDlsNorm: 0,
      lastExactInvNorm: 0,
      lastNullEeResidual: 0,
      lastNullQdNorm: 0,
      history: [],
      lastMode: String(params.mode ?? "dynamics")
    };
  },
  resetSim(sim: ManipulatorSimState, params: LabParams) {
    const mode = String(params.mode ?? "dynamics") as ManipulatorMode;
    sim.targetX = mode === "ik" ? 0.81 : mode === "nullspace" ? 0.48 : 0.52;
    sim.targetY = mode === "ik" ? 0.12 : mode === "nullspace" ? 0.18 : 0.24;
    if (mode === "ik") {
      sim.arm = { q1: 0.1, q2: 0.08, qd1: 0, qd2: 0 };
      const res = solveDlsIk2Link(
        sim.arm.q1,
        sim.arm.q2,
        sim.targetX,
        sim.targetY,
        Number(params.dampingLambda ?? 0.08),
        DEFAULT_TWO_LINK_PARAMS,
        1
      );
      sim.lastDlsNorm = res.dqDlsNorm;
      sim.lastExactInvNorm = res.dqExactInvNorm;
    } else {
      const q0 = analytic2LinkIk(sim.targetX, sim.targetY, true);
      sim.arm = { q1: q0[0], q2: q0[1], qd1: 0, qd2: 0 };
      sim.lastDlsNorm = 0;
      sim.lastExactInvNorm = 0;
    }
    sim.q3 = [0.65, -1.15, 0.85];
    sim.fExtX = 0;
    sim.fExtY = 0;
    sim.postureX = 0.26;
    sim.postureY = 0.36;
    sim.history = [];
    sim.lastMode = mode;
  },
  stepSim(sim: ManipulatorSimState, dt: number, params: LabParams, time: number) {
    const mode = String(params.mode ?? "dynamics") as ManipulatorMode;
    if (mode !== sim.lastMode) {
      sim.lastMode = mode;
      if (mode === "ik") {
        sim.targetX = 0.81;
        sim.targetY = 0.12;
        sim.arm = { q1: 0.1, q2: 0.08, qd1: 0, qd2: 0 };
      } else if (mode === "dynamics") {
        sim.targetX = 0.5;
        sim.targetY = 0.22;
      } else if (mode === "nullspace") {
        sim.targetX = 0.48;
        sim.targetY = 0.18;
      }
    }

    const safeDt = clamp(dt, 0, 0.04);
    if (safeDt <= 0) return;

    if (mode === "dynamics") {
      const kp = Number(params.kp ?? 64);
      const kd = 2 * Math.sqrt(kp);
      const ablate = {
        useGravityComp: Boolean(params.useGravityComp ?? true),
        useCoriolisComp: Boolean(params.useCoriolisComp ?? true),
        useOffDiagM12: Boolean(params.useOffDiagM12 ?? true)
      };

      const traj = desiredTrajectoryAt(sim, time, mode);
      let latestTau: Vec2 = [0, 0];
      const next = stepTwoLinkRk4(
        sim.arm,
        safeDt,
        (s) => {
          const out = computeComputedTorqueControl(
            s,
            traj.qTarget,
            traj.qd,
            traj.qdd,
            kp,
            kd,
            ablate,
            DEFAULT_TWO_LINK_PARAMS,
            95
          );
          latestTau = out.tau;
          return out.tau;
        },
        [sim.fExtX, sim.fExtY],
        DEFAULT_TWO_LINK_PARAMS,
        4,
        0.15
      );
      sim.arm = { q1: next.q1, q2: next.q2, qd1: next.qd1, qd2: next.qd2 };
      sim.lastTau = latestTau;

      const fk = computeTwoLinkFk(sim.arm.q1, sim.arm.q2);
      const err = Math.hypot(traj.xd - fk.x, traj.yd - fk.y);
      sim.history.push({ t: time, trackErr: err, tau1: latestTau[0], tau2: latestTau[1] });
      if (sim.history.length > 90) sim.history.shift();
    } else if (mode === "ik") {
      const lambda = Number(params.dampingLambda ?? 0.08);
      const res = solveDlsIk2Link(
        sim.arm.q1,
        sim.arm.q2,
        sim.targetX,
        sim.targetY,
        lambda,
        DEFAULT_TWO_LINK_PARAMS,
        8,
        0.45
      );
      sim.arm = { q1: res.q1, q2: res.q2, qd1: 0, qd2: 0 };
      sim.lastDlsNorm = res.dqDlsNorm;
      sim.lastExactInvNorm = res.dqExactInvNorm;
    } else {
      // 3-link null-space self-motion while pinning EE on (targetX, targetY)
      const fk = computeThreeLinkFk(sim.q3, DEFAULT_THREE_LINK_LENGTHS);
      const taskVel: Vec2 = [
        8.5 * (sim.targetX - fk.x),
        8.5 * (sim.targetY - fk.y)
      ];
      const qd0 = getNullSpaceDrive(sim, time);
      const ns = computeNullSpace3Link(
        sim.q3,
        qd0,
        DEFAULT_THREE_LINK_LENGTHS,
        taskVel,
        0
      );
      const qdTotal: Vec3 = [
        ns.qdTask[0] + ns.qdNull[0],
        ns.qdTask[1] + ns.qdNull[1],
        ns.qdTask[2] + ns.qdNull[2]
      ];
      sim.q3 = [
        wrapAngle(sim.q3[0] + qdTotal[0] * safeDt),
        wrapAngle(sim.q3[1] + qdTotal[1] * safeDt),
        wrapAngle(sim.q3[2] + qdTotal[2] * safeDt)
      ];
      sim.lastNullEeResidual = ns.eeResidualNorm;
      sim.lastNullQdNorm = Math.hypot(ns.qdNull[0], ns.qdNull[1], ns.qdNull[2]);
    }
  },
  getHud(sim: ManipulatorSimState, params: LabParams, _stepIndex: number, time: number): HudMetric[] {
    const mode = String(params.mode ?? "dynamics") as ManipulatorMode;
    if (mode === "ik") {
      const lambda = Number(params.dampingLambda ?? 0.08);
      const res = solveDlsIk2Link(
        sim.arm.q1,
        sim.arm.q2,
        sim.targetX,
        sim.targetY,
        lambda,
        DEFAULT_TWO_LINK_PARAMS,
        1
      );
      const manip = computeManipulability2Link(sim.arm.q1, sim.arm.q2);
      const nearSing = manip.yoshikawaIndex < 0.04;
      return [
        { label: "IK Mode", value: nearSing ? "NEAR SINGULAR" : "WELL-POSED", tone: nearSing ? "amber" : "green" },
        { label: "Manip w", value: manip.yoshikawaIndex.toFixed(3), unit: "m²", tone: "blue" },
        {
          label: "||Δq_inv|| (J⁻¹)",
          value: Number.isFinite(res.dqExactInvNorm)
            ? res.dqExactInvNorm > 99
              ? ">99"
              : res.dqExactInvNorm.toFixed(2)
            : "∞",
          unit: "rad",
          tone: res.dqExactInvNorm > 2 ? "red" : "ink"
        },
        {
          label: "||Δq_dls||",
          value: res.dqDlsNorm.toFixed(3),
          unit: "rad",
          tone: "green"
        },
        {
          label: "Cond κ(J)",
          value: manip.conditionNumber > 99 ? ">99" : manip.conditionNumber.toFixed(1),
          tone: manip.conditionNumber > 15 ? "orange" : "purple"
        }
      ];
    }

    if (mode === "nullspace") {
      const fk = computeThreeLinkFk(sim.q3, DEFAULT_THREE_LINK_LENGTHS);
      const eeErr = Math.hypot(sim.targetX - fk.x, sim.targetY - fk.y);
      return [
        { label: "DOF Split", value: "3 Joints → 2D", tone: "purple" },
        { label: "||q̇_null||", value: sim.lastNullQdNorm.toFixed(2), unit: "rad/s", tone: "blue" },
        {
          label: "||J q̇_null||",
          value: sim.lastNullEeResidual.toExponential(1),
          unit: "m/s",
          tone: "green"
        },
        { label: "EE Pin Err", value: (eeErr * 1000).toFixed(2), unit: "mm", tone: "ink" }
      ];
    }

    const manip = computeManipulability2Link(sim.arm.q1, sim.arm.q2);
    const fk = computeTwoLinkFk(sim.arm.q1, sim.arm.q2);
    const traj = desiredTrajectoryAt(sim, time, mode);
    const trackErr = Math.hypot(traj.xd - fk.x, traj.yd - fk.y);
    const mats = computeTwoLinkMatrices(sim.arm.q1, sim.arm.q2, sim.arm.qd1, sim.arm.qd2);
    return [
      { label: "Track Err", value: (trackErr * 1000).toFixed(1), unit: "mm", tone: trackErr > 0.06 ? "red" : "green" },
      { label: "Manip w", value: manip.yoshikawaIndex.toFixed(3), unit: "m²", tone: "blue" },
      { label: "Cond κ(J)", value: manip.conditionNumber.toFixed(1), tone: "purple" },
      {
        label: "Torques τ₁,τ₂",
        value: `${sim.lastTau[0].toFixed(1)} / ${sim.lastTau[1].toFixed(1)}`,
        unit: "N·m",
        tone: "orange"
      },
      { label: "Energy E", value: mats.totalEnergy.toFixed(2), unit: "J", tone: "ink" }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const mode = String(state.params.mode ?? "dynamics") as ManipulatorMode;
    const { innerX, innerY, innerW, innerH, shoulderX, shoulderY, scale } = getLayout(safe);
    const clampX = (x: number) => clamp(x, innerX + 20, innerX + innerW - 20);
    const clampY = (y: number) => clamp(y, innerY + 20, innerY + innerH - 20);

    const targetPx = clampX(shoulderX + state.sim.targetX * scale);
    const targetPy = clampY(shoulderY - state.sim.targetY * scale);

    if (mode === "nullspace") {
      const allHandles: DragHandle[] = [
        { id: "target", x: targetPx, y: targetPy, radius: 8, label: "Pinned Target" },
        {
          id: "posture",
          x: clampX(shoulderX + state.sim.postureX * scale),
          y: clampY(shoulderY - state.sim.postureY * scale),
          radius: 8,
          label: "Posture Bias q̇₀"
        }
      ];
      return allHandles.filter((h) => isHandleFocused(state, h.id));
    }

    const fk = computeTwoLinkFk(state.sim.arm.q1, state.sim.arm.q2);
    const eeX = shoulderX + fk.x * scale;
    const eeY = shoulderY - fk.y * scale;
    const fScale = 2.8;
    const zeroFext = Math.hypot(state.sim.fExtX, state.sim.fExtY) < 0.5;
    const fTipX = clampX(zeroFext ? eeX + 26 : eeX + state.sim.fExtX * fScale);
    const fTipY = clampY(zeroFext ? eeY + 24 : eeY - state.sim.fExtY * fScale);

    const allHandles: DragHandle[] = [
      { id: "target", x: targetPx, y: targetPy, radius: 8, label: "Target x_d" },
      { id: "fext", x: fTipX, y: fTipY, radius: 7, label: "Wrench F_ext" }
    ];
    return allHandles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: ManipulatorSimState) {
    const { shoulderX, shoulderY, scale } = getLayout(ctx.safe);
    const wx = (ctx.x - shoulderX) / scale;
    const wy = (shoulderY - ctx.y) / scale;

    if (handleId === "target") {
      sim.targetX = clamp(wx, -0.95, 1.05);
      sim.targetY = clamp(wy, -0.78, 0.88);
    } else if (handleId === "posture") {
      sim.postureX = clamp(wx, -0.8, 0.8);
      sim.postureY = clamp(wy, -0.7, 0.7);
    } else if (handleId === "fext") {
      const fk = computeTwoLinkFk(sim.arm.q1, sim.arm.q2);
      const fScale = 2.8;
      const fx = ((ctx.x - (shoulderX + fk.x * scale)) / fScale);
      const fy = (((shoulderY - fk.y * scale) - ctx.y) / fScale);
      sim.fExtX = clamp(fx, -40, 40);
      sim.fExtY = clamp(fy, -40, 40);
    }
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const mode = String(state.params.mode ?? "dynamics") as ManipulatorMode;
    const subtitle =
      mode === "dynamics"
        ? "RK4 Euler-Lagrange · Computed Torque"
        : mode === "ik"
          ? "DLS Jᵀ(JJᵀ+λ²I)⁻¹ vs Exact J⁻¹"
          : "3-Link Null-Space (I − J⁺J)q̇₀";

    const pad = 16;
    drawPanelFrame(
      ctx,
      safe.x + pad,
      safe.y + pad,
      safe.w - pad * 2,
      safe.h - pad * 2,
      "Manipulator Dynamics, Manipulability & DLS IK",
      subtitle,
      PALETTE.blue
    );

    const { innerX, innerY, innerW, innerH, shoulderX, shoulderY, scale, maxReach } =
      getLayout(safe);

    ctx.save();
    // Workspace boundary circles
    ctx.beginPath();
    ctx.arc(shoulderX, shoulderY, maxReach * scale, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(15, 23, 42, 0.14)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 4]);
    ctx.stroke();

    const rMin =
      mode === "nullspace"
        ? 0.04
        : Math.abs(DEFAULT_TWO_LINK_PARAMS.l1 - DEFAULT_TWO_LINK_PARAMS.l2);
    ctx.beginPath();
    ctx.arc(shoulderX, shoulderY, rMin * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Base pedestal
    drawRoundedBox(ctx, shoulderX - 22, shoulderY + 10, 44, 18, 5, {
      fill: PALETTE.soft,
      stroke: PALETTE.slate,
      lineWidth: 1.5
    });

    const drawLinkTube = (x1: number, y1: number, x2: number, y2: number, w: number, fill: string) => {
      const ang = Math.atan2(y2 - y1, x2 - x1);
      const len = Math.hypot(x2 - x1, y2 - y1);
      ctx.save();
      ctx.translate(x1, y1);
      ctx.rotate(ang);
      drawRoundedBox(ctx, -w * 0.45, -w * 0.5, len + w * 0.9, w, w * 0.45, {
        fill,
        stroke: PALETTE.ink,
        lineWidth: 1.7,
        shadow: true
      });
      ctx.restore();
    };

    const drawJoint = (x: number, y: number, r: number) => {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.white;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.stroke();
    };

    if (mode === "nullspace") {
      const fk3 = computeThreeLinkFk(state.sim.q3, DEFAULT_THREE_LINK_LENGTHS);
      const pts = fk3.joints.map(([jx, jy]) => [shoulderX + jx * scale, shoulderY - jy * scale]);
      drawLinkTube(pts[0][0], pts[0][1], pts[1][0], pts[1][1], 16, "#f8fafc");
      drawLinkTube(pts[1][0], pts[1][1], pts[2][0], pts[2][1], 13, "#ffffff");
      drawLinkTube(pts[2][0], pts[2][1], pts[3][0], pts[3][1], 10, "#eef2ff");
      drawJoint(pts[0][0], pts[0][1], 8.5);
      drawJoint(pts[1][0], pts[1][1], 7);
      drawJoint(pts[2][0], pts[2][1], 6);

      // Show null-space posture velocity vector on Elbow 1
      const qd0 = getNullSpaceDrive(state.sim, state.time);
      const ns = computeNullSpace3Link(state.sim.q3, qd0, DEFAULT_THREE_LINK_LENGTHS, [0, 0], 0);
      const l1 = DEFAULT_THREE_LINK_LENGTHS[0];
      const v1x = -l1 * Math.sin(state.sim.q3[0]) * ns.qdNull[0];
      const v1y = l1 * Math.cos(state.sim.q3[0]) * ns.qdNull[0];
      drawArrow(
        ctx,
        pts[1][0],
        pts[1][1],
        pts[1][0] + v1x * 48,
        pts[1][1] - v1y * 48,
        { color: PALETTE.purple, lineWidth: 2.4, headLen: 8 }
      );
      drawPillLabel(ctx, "Self-Motion (I−J⁺J)q̇₀", pts[1][0], pts[1][1] - 24, {
        color: PALETTE.purple,
        border: `${PALETTE.purple}66`
      });
    } else {
      const fk = computeTwoLinkFk(state.sim.arm.q1, state.sim.arm.q2);
      const elbowPx = shoulderX + fk.elbowX * scale;
      const elbowPy = shoulderY - fk.elbowY * scale;
      const eePx = shoulderX + fk.x * scale;
      const eePy = shoulderY - fk.y * scale;

      if (mode === "dynamics") {
        // Draw desired orbital reference path & live moving desired pose ghost
        const traj = desiredTrajectoryAt(state.sim, state.time, mode);
        ctx.beginPath();
        for (let k = 0; k <= 40; k++) {
          const th = (k / 40) * Math.PI * 2;
          const ox = shoulderX + (state.sim.targetX + 0.11 * Math.cos(th)) * scale;
          const oy = shoulderY - (state.sim.targetY + 0.08 * Math.sin(th)) * scale;
          if (k === 0) ctx.moveTo(ox, oy);
          else ctx.lineTo(ox, oy);
        }
        ctx.strokeStyle = "rgba(42, 120, 214, 0.28)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        const refX = shoulderX + traj.xd * scale;
        const refY = shoulderY - traj.yd * scale;
        ctx.beginPath();
        ctx.arc(refX, refY, 5, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.green;
        ctx.fill();
      }

      drawLinkTube(shoulderX, shoulderY, elbowPx, elbowPy, 17, "#f8fafc");
      drawLinkTube(elbowPx, elbowPy, eePx, eePy, 13, "#ffffff");
      drawJoint(shoulderX, shoulderY, 8.5);
      drawJoint(elbowPx, elbowPy, 7);

      // Yoshikawa Velocity (blue) & Force (orange) Manipulability Ellipsoids at EE
      const showEllipsoid = hasLayer(state, "ellipsoid");
      if (showEllipsoid) {
        const manip = computeManipulability2Link(state.sim.arm.q1, state.sim.arm.q2);
        const vScale = 64;
        const fScaleEll = 14;
        ctx.save();
        ctx.translate(eePx, eePy);
        // Canvas y is flipped (-y), so negate principalAngleRad
        ctx.rotate(-manip.principalAngleRad);

        // Velocity ellipsoid
        ctx.beginPath();
        ctx.ellipse(
          0,
          0,
          clamp(manip.sigma1 * vScale, 3, 96),
          clamp(manip.sigma2 * vScale, 3, 96),
          0,
          0,
          Math.PI * 2
        );
        ctx.fillStyle = "rgba(42, 120, 214, 0.13)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.stroke();

        // Force ellipsoid (dual: major/minor flipped)
        ctx.beginPath();
        ctx.ellipse(
          0,
          0,
          clamp(manip.forceAxis1 * fScaleEll, 4, 88),
          clamp(manip.forceAxis2 * fScaleEll, 4, 88),
          0,
          0,
          Math.PI * 2
        );
        ctx.fillStyle = "rgba(235, 104, 52, 0.12)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([]);
        ctx.stroke();
        ctx.restore();
      }

      // External force arrow (or dashed leader when F_ext == 0 & handle focused)
      if (Math.hypot(state.sim.fExtX, state.sim.fExtY) > 1.5) {
        drawArrow(
          ctx,
          eePx,
          eePy,
          eePx + state.sim.fExtX * 2.8,
          eePy - state.sim.fExtY * 2.8,
          { color: PALETTE.red, lineWidth: 2.3, headLen: 8 }
        );
      } else if (isHandleFocused(state, "fext")) {
        drawDashedLeader(ctx, eePx, eePy, eePx + 26, eePy + 24, PALETTE.red);
      }

      // In IK mode, show exact J^{-1} blowup ghost vector vs smooth DLS step
      if (mode === "ik") {
        const lambda = Number(state.params.dampingLambda ?? 0.08);
        const res = solveDlsIk2Link(
          state.sim.arm.q1,
          state.sim.arm.q2,
          state.sim.targetX,
          state.sim.targetY,
          lambda,
          DEFAULT_TWO_LINK_PARAMS,
          1
        );
        const txPx = shoulderX + state.sim.targetX * scale;
        const tyPx = shoulderY - state.sim.targetY * scale;
        drawDashedLeader(ctx, eePx, eePy, txPx, tyPx, PALETTE.slate);

        if (res.dqExactInvNorm > 1.2) {
          drawBadge(
            ctx,
            `J⁻¹ BLOWUP: ||Δq||=${res.dqExactInvNorm > 99 ? ">99" : res.dqExactInvNorm.toFixed(1)} rad`,
            eePx,
            eePy - 36,
            PALETTE.red
          );
        }
      }
    }

    // Top-right compact legend card inside inner
    const showEllipsoidLegend = mode !== "nullspace" && hasLayer(state, "ellipsoid");
    const cardW = 196;
    const cardH =
      mode === "nullspace"
        ? 68
        : mode === "dynamics"
          ? showEllipsoidLegend
            ? 84
            : 40
          : 68;
    const cardX = innerX + innerW - cardW;
    const cardY = innerY;
    drawRoundedBox(ctx, cardX, cardY, cardW, cardH, 10, {
      fill: "rgba(255, 255, 255, 0.94)",
      stroke: PALETTE.line,
      lineWidth: 1.2
    });
    ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    if (mode === "nullspace") {
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText("● Purple: Null-Space q̇_null", cardX + 10, cardY + 22);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("● ||J q̇_null|| ≈ 0 (Pinned)", cardX + 10, cardY + 44);
    } else if (mode === "dynamics" && !showEllipsoidLegend) {
      const offFlags = [
        !state.params.useGravityComp ? "ĝ OFF" : null,
        !state.params.useCoriolisComp ? "Ĉ OFF" : null,
        !state.params.useOffDiagM12 ? "M₁₂ OFF" : null
      ].filter(Boolean);
      ctx.fillStyle = offFlags.length > 0 ? PALETTE.red : PALETTE.green;
      ctx.fillText(
        offFlags.length > 0 ? `Ablated: ${offFlags.join(" · ")}` : "Full Inverse Dynamics",
        cardX + 10,
        cardY + 20
      );
    } else {
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("◌ Blue: Velocity Ellipsoid", cardX + 10, cardY + 18);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("○ Orange: Force Ellipsoid", cardX + 10, cardY + 38);
      if (mode === "dynamics") {
        const offFlags = [
          !state.params.useGravityComp ? "ĝ OFF" : null,
          !state.params.useCoriolisComp ? "Ĉ OFF" : null,
          !state.params.useOffDiagM12 ? "M₁₂ OFF" : null
        ].filter(Boolean);
        ctx.fillStyle = offFlags.length > 0 ? PALETTE.red : PALETTE.green;
        ctx.fillText(
          offFlags.length > 0 ? `Ablated: ${offFlags.join(" · ")}` : "Full Inverse Dynamics",
          cardX + 10,
          cardY + 62
        );
      } else {
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`λ = ${Number(state.params.dampingLambda ?? 0.08).toFixed(3)}`, cardX + 10, cardY + 56);
      }
    }

    // Drag handles
    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent:
          h.id === "target"
            ? PALETTE.blue
            : h.id === "posture"
              ? PALETTE.purple
              : PALETTE.red,
        labelOffsetY: h.id === "fext" ? 24 : h.id === "target" ? -24 : -18
      });
    }
    ctx.restore();
  },
  Inspector: ManipulatorInspector
};
