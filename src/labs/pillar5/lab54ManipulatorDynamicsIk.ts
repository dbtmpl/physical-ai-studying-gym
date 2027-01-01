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
  drawPillRow,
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
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const headerH = safe.h < 180 ? 22 : 34;
  const innerPad = safe.h < 180 || safe.w < 460 ? 10 : 12;
  const innerX = safe.x + pad + innerPad;
  const innerY = safe.y + pad + headerH;
  const innerW = Math.max(140, safe.w - pad * 2 - innerPad * 2);
  const innerH = Math.max(120, safe.h - pad * 2 - headerH - innerPad);

  const legendReserve = innerW < 420 ? 40 : 28;
  const armY = innerY + legendReserve;
  const armH = Math.max(80, innerH - legendReserve);

  const maxReach = DEFAULT_TWO_LINK_PARAMS.l1 + DEFAULT_TWO_LINK_PARAMS.l2; // 0.83 m
  const scale = Math.min((innerW * 0.44) / maxReach, (armH * 0.45) / maxReach);
  const shoulderX = innerX + innerW * 0.42;
  const shoulderY = armY + armH * 0.54;

  return {
    pad,
    innerX,
    innerY,
    innerW,
    innerH,
    armY,
    armH,
    legendReserve,
    shoulderX,
    shoulderY,
    scale,
    maxReach
  };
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
        React.createElement(
          "text",
          {
            x: padL - 4,
            y: padT + 6,
            textAnchor: "end",
            fontSize: 8.5,
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          "12"
        ),
        React.createElement(
          "text",
          {
            x: padL - 4,
            y: padT + plotH * 0.5 + 3,
            textAnchor: "end",
            fontSize: 8.5,
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          "6"
        ),
        React.createElement(
          "text",
          {
            x: padL - 4,
            y: padT + plotH + 2,
            textAnchor: "end",
            fontSize: 8.5,
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          "0"
        ),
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
      { label: "Input ||q̇₀||", val: qd0Norm, max: 14, color: PALETTE.slate, unit: "rad/s" },
      {
        label: "Null ||(I-J⁺J)q̇₀||",
        val: qdNullNorm,
        max: 14,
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
                width: `${row.val < 1e-6 ? 0 : clamp((row.val / row.max) * 100, 0, 100)}%`,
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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Manipulator Dynamics & IK",
      body: "Swing a heavy gallon jug briskly at arm's length and you feel three physical forces at once: gravity pulling down, your forearm kicking back against your shoulder, and a sideways whip whenever you swing fast. In this lab, you will explore how a multi-link mechanical arm moves under those exact forces, how posture trades speed for bracing strength, why straight-arm reaches break naive inverse kinematics, and how extra joints unlock free elbow motion.",
      callout: "RK4 Euler-Lagrange M(q)q̈ + C(q,q̇)q̇ + g(q), computed-torque ablation, Yoshikawa SVD ellipsoids, DLS IK & 3-link null-space.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-arm-forces",
      kicker: "Manipulator Mechanics",
      title: "Gravity Sag, Joint Coupling, and Velocity Whip in Fast Arms",
      body: "On screen right now, a two-link arm simulated with 4th-order Runge-Kutta (**RK4**) tries to trace a dashed blue circle around the green reference dot. Because the controller only uses simple springs without canceling link physics, the arm sags visibly below the dot and wobbles as it swings.\n\nClassical mechanics packs all three real physical effects into one compact balance called the **Euler-Lagrange equation**: $M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau$. Here $q = (q_1, q_2)$ are shoulder and elbow angles, $\\dot{q}$ and $\\ddot{q}$ are joint speeds and accelerations, and $\\tau$ are motor torques. Quick gut check: at rest ($\\dot{q} = \\ddot{q} = 0$), inertia $M(q)$ and Coriolis whip $C(q,\\dot{q})\\dot{q}$ drop to `0`, leaving pure gravity sag $g(q)$. Next, we cancel all three forces directly using inverse dynamics.",
      callout:
        "Real multi-link arms experience gravity sag, cross-joint inertia kicks, and Coriolis velocity whip whenever links move fast.",
      presetPatch: {
        mode: "dynamics",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: false,
        useCoriolisComp: false,
        useOffDiagM12: false
      },
      visibleLayers: ["arm"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-computed-torque",
      kicker: "Inverse Dynamics Control",
      title: "Canceling Nonlinear Physics With Computed-Torque Control",
      body: "Slide 1 showed the two-link arm sagging below its circular orbit when simple feedback springs fought gravity and link coupling alone. A naive fix is to crank spring stiffness $K_p$ sky-high, yet extreme gains amplify sensor noise and make real joints buzz violently.\n\nInstead, we use an internal physics model to predict gravity $\\hat{g}(q)$, Coriolis whip $\\hat{C}(q,\\dot{q})\\dot{q}$, and cross-joint inertia $\\hat{M}(q)$ ahead of time, then add those exact counter-torques right into the motor command. Engineers call this **computed-torque control** (or inverse dynamics).\n\nWatch the screen now that those nonlinear terms cancel out. The tangled two-link mechanics collapse into a clean, independent spring-damper acting on tracking error $e$: $\\ddot{e} + K_d \\dot{e} + K_p e = 0$, where $K_p$ pulls error to zero and $K_d$ damps bounce. Quick gut check: when error and velocity error both hit `0`, the tip stays locked cleanly on the green dot without extreme gains. Next, we ask how the arm's posture itself limits speed and strength.",
      callout:
        "Feedforward inverse dynamics cancels gravity, inertia coupling, and Coriolis whip, turning a coupled arm into a clean linear tracker.",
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
      hudIndices: [0, 3, 4],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-svd-ellipsoids",
      kicker: "Manipulability Duality",
      title: "Bicycle Gears at the Wrist: Velocity vs Force Ellipses",
      body: "Slide 2 showed how inverse dynamics cancels internal link forces. Yet even with ideal motors, mechanical geometry strictly limits what any posture can do. Think of bicycle gears: a high gear gives fast wheel speed with weak hill-climbing push, while a low gear gives huge pushing force at slow speed, because mechanical power balances via $\\tau^\\top \\dot{q} = F^\\top v$.\n\nFactoring the arm's Jacobian with **Singular Value Decomposition (SVD)** ($J = U\\Sigma V^\\top$) finds two perpendicular wrist directions whose speed gains are the singular values $\\sigma_1$ and $\\sigma_2$. Look at the two overlapping ovals around the wrist on screen. The dashed blue **velocity ellipse** has radii $\\sigma_i$, pointing where the tip zips fastest. The solid orange **force ellipse** has reciprocal radii $1/\\sigma_i$, pointing where the arm braces hardest.\n\nTwo quick numbers summarize that posture geometry: the **Yoshikawa manipulability index** $w = \\sigma_1 \\sigma_2$ measures overall agility area, while the **condition number** $\\kappa(J) = \\sigma_{\\max}/\\sigma_{\\min}$ flags directional imbalance. Quick gut check: a round circle has $\\kappa = 1$ (equal speed every way), while a flat straight arm sends $\\kappa \\to \\infty$. Next, we see what happens to inverse kinematics at that straight-arm lock.",
      callout:
        "Speed and force are exact geometric duals: directions with tiny velocity gain σᵢ transmit huge structural force 1/σᵢ.",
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
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.54, ny: 0.46 }
    },
    {
      id: "intro-4-singularity",
      kicker: "Kinematic Singularities",
      title: "Why Exact Inverse Kinematics Blows Up at Full Reach",
      body: "Slide 3 revealed the dashed blue velocity ellipse flattening as the elbow straightens. Now switch to the **Inverse Kinematics (IK)** view, where software computes tiny joint-angle steps $\\Delta q$ that close a small tip offset $e$. When the target sits near or beyond the outer reach circle, the elbow straightens ($q_2 \\to 0$) and both links line up like a locked broomstick.\n\nIn that straight-arm **kinematic singularity**, no joint rotation can push the fingertip radially outward, so radial speed gain vanishes ($\\sigma_{\\min} \\to 0$). Try the naive solver first: invert the Jacobian directly via $\\Delta q = J^{-1} e$. Because inverting divides radial error by near-zero $\\sigma_{\\min}$, the solver commands an explosive **IK division-by-zero spike** ($\\|\\Delta q\\| \\to \\infty$). Notice this blowup is a pure **numerical software artifact**, not real physical motion, because a physical arm simply stops at full reach. Next, we tame that spike cleanly.",
      callout:
        "At straight-arm singularities (σ_min -> 0), exact inversion J⁻¹ divides by near-zero and commands explosive numerical joint spikes.",
      presetPatch: {
        mode: "ik",
        dampingLambda: 0.01,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleLayers: ["arm", "ellipsoid", "ik"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.54, ny: 0.48 }
    },
    {
      id: "intro-5-dls",
      kicker: "Regularized IK",
      title: "Taming Singularity Spikes With Damped Least-Squares (DLS)",
      body: "Slide 4 showed exact inversion $J^{-1} e$ blowing up whenever the arm straightens near its outer reach boundary. How do we stop the solver from commanding absurdly huge joint jumps for tiny gains in reach? Add a small speed penalty $\\lambda^2 \\|\\Delta q\\|^2$ alongside the target error and minimize their sum: $\\|J\\Delta q - e\\|^2 + \\lambda^2 \\|\\Delta q\\|^2$. Numerical analysts call this **Damped Least-Squares (DLS)** (or Levenberg-Marquardt regularization).\n\nUnpack what that single penalty term does along each singular direction. Instead of multiplying error by unbounded $1/\\sigma_i$, DLS scales each direction by the smooth filter $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$. Quick gut check: far from a singularity ($\\sigma_i \\gg \\lambda$), the filter behaves just like $1/\\sigma_i$; right at the straight-arm lock ($\\sigma_i \\to 0$), it glides calmly back to `0`, never exceeding a peak ceiling of $1/(2\\lambda)$. On screen, raising $\\lambda$ trades a touch of reach lag for smooth, motor-safe commands everywhere. Next, we add a third link to unlock free internal elbow motion.",
      callout:
        "DLS regularization replaces unbounded 1/σᵢ with bounded σᵢ / (σᵢ² + λ²), keeping joint speeds smooth right across singularities.",
      presetPatch: {
        mode: "ik",
        dampingLambda: 0.08,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleLayers: ["arm", "ellipsoid", "ik"],
      focusHandles: [],
      hudIndices: [2, 3, 4],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.54, ny: 0.48 }
    },
    {
      id: "intro-6-nullspace",
      kicker: "Redundant Arms",
      title: "Fingertip on the Desk: Moving the Elbow Around a Pinned Hand",
      body: "Press your index fingertip firmly onto a desk and swing your elbow up and down without letting the fingertip budge. A two-link planar arm has only two joints ($n = 2$) for two 2D tip coordinates ($m = 2$), leaving zero spare freedom. Adding a third link ($n = 3 > m = 2$) unlocks **kinematic redundancy**: infinitely many elbow poses hold the fingertip on the exact same spot.\n\nThe joint velocities that leave the fingertip completely motionless ($J\\dot{q}_{\\text{null}} = 0$) form the Jacobian's **null space**. Using the minimum-norm **pseudoinverse** $J^+$ for the primary tip task, we can strip any unwanted tip motion out of a secondary elbow preference $\\dot{q}_0$ with the orthogonal projector $(I - J^+ J)$. Quick gut check: multiplying on the left by $J$ gives $J(I - J^+ J) = J - (JJ^+)J = 0$, proving zero fingertip drift. Watch the three-link arm on screen swing its elbow smoothly while the tip stays pinned. Next, you will test all four mechanics tools yourself.",
      callout:
        "Null-space projection (I - J⁺J) lets redundant elbows dodge obstacles cleanly while keeping the pinned fingertip motionless.",
      presetPatch: {
        mode: "nullspace",
        dampingLambda: 0.05,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleLayers: ["arm", "nullspace"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.48, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "lagrangian-dynamics",
      title: "RK4 Euler-Lagrange Gravity & M12 Coupling",
      body: "On screen right now, our `RK4`-integrated two-link arm tracks the green orbital dot cleanly because all three computed-torque feedforward terms ($\\hat{g}(q)$, $\\hat{C}(q,\\dot{q})\\dot{q}$, and off-diagonal inertia $M_{12}$) actively cancel the Euler-Lagrange plant $M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau$.\n\nA controls student sees the crisp tracking at proportional gain $K_p = 64\\,\\text{s}^{-2}$ and argues that PD spring-damper feedback alone is already strong enough to hold zero static sag, making feedforward cancellation redundant. Falsify their claim by ablating the feedforward physics model to expose uncompensated gravitational droop beneath the reference orbit.",
      tryPrompt:
        "Falsify the PD-only claim by ablating the controller's inverse-dynamics feedforward model until uncompensated link weight causes steady sag beneath the green orbit.",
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
        prompt: "Falsify PD-only sufficiency by exposing steady gravitational droop beneath the orbital reference.",
        hint: "In $M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau$, which feedforward term prevents link weight from creating a permanent static droop $e_{\\text{ss}} = (M K_p)^{-1} g(q)$?",
        check: (_sim, params) => !Boolean(params.useGravityComp),
        progressText: (sim, params) => {
          const gravOn = Boolean(params.useGravityComp);
          const m12On = Boolean(params.useOffDiagM12);
          const fk = computeTwoLinkFk(sim.arm.q1, sim.arm.q2);
          const errMm = Math.hypot(sim.targetX - fk.x, sim.targetY - fk.y) * 1000;
          return `Gravity Comp: ${gravOn ? "ON" : "OFF ✓"} · M₁₂: ${m12On ? "ON" : "OFF"} · Tip Err ≈ ${errMm.toFixed(0)} mm`;
        },
        insight:
          "Computed-torque control cancels nonlinear gravity, Coriolis, and inertial coupling to yield decoupled linear error dynamics."
      },
      whyExplanation:
        "You just refuted the PD-only claim on a multi-link arm. Without gravity feedforward $\\hat{g}(q)$, equilibrium requires $M(q)K_p e_{\\text{ss}} = g(q)$, forcing a permanent downward sag inversely proportional to $K_p$ (and disabling $M_{12}$ adds cross-joint oscillation). Accurate inverse-dynamics cancellation achieves decoupled linear tracking without pushing $K_p$ into sensor-noise instability, at the tradeoff of requiring calibrated link masses.",
      takeaway:
        "Canceling gravity and off-diagonal inertial coupling linearizes two-link manipulator tracking; ablating them causes sag and oscillation.",
      formalization: {
        label: "Euler-Lagrange & Computed Torque",
        formula: "M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau + J^\\top(q) F_{\\text{ext}}",
        note: "Feeding $\\tau = \\hat{M}(q)(\\ddot{q}_d + K_d\\dot{e} + K_p e) + \\hat{C}(q,\\dot{q})\\dot{q} + \\hat{g}(q)$ reduces closed-loop tracking error to $\\ddot{e} + K_d\\dot{e} + K_p e = 0$.",
        citations: ["lynch2017", "siciliano2009"]
      }
    },
    {
      id: "manipulability-ellipsoids",
      title: "SVD Yoshikawa Velocity vs Force Duality",
      bridgePages: [
        {
          id: "bridge-dyn-to-svd",
          kicker: "Concept Bridge",
          title: "Seeing Posture Limits With SVD Manipulability Ellipsoids",
          body: "Step 1 canceled internal gravity and inertia forces. Now we add the **SVD manipulability ellipsoids** at the wrist to see how posture geometry constrains speed and bracing force. Factoring $J = U\\Sigma V^\\top$ produces two perpendicular ovals: the dashed blue **velocity ellipse** (semi-axes $\\sigma_i$) and the solid orange **force ellipse** (reciprocal semi-axes $1/\\sigma_i$).\n\nTheir area and aspect ratio are summarized by Yoshikawa agility $w = \\sigma_1 \\sigma_2$ and condition number $\\kappa(J) = \\sigma_{\\max}/\\sigma_{\\min}$. Next, test how stretching the arm across its workspace reshapes both ovals.",
          callout:
            "SVD manipulability ellipsoids plot velocity capability σᵢ and reciprocal bracing force 1/σᵢ along the same principal wrist axes.",
          presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
          visibleLayers: ["arm", "ellipsoid"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.54, ny: 0.48 }
        }
      ],
      body: "On screen right now, the bent mid-workspace posture keeps both the dashed blue speed oval and the solid orange force oval well-rounded, with a low condition number $\\kappa(J)$ and healthy Yoshikawa agility $w = \\sigma_1 \\sigma_2$.\n\nA colleague looking at the arm claims that reaching outward toward full extension maximizes mechanical agility $w$ and radial tip speed because the lever arm from shoulder to fingertip is longest there. Falsify their claim by moving the **Target** handle into the posture where radial speed collapses and $\\kappa(J)$ spikes, then complete the Concept Check.",
      tryPrompt:
        "Falsify the maximum-reach agility claim by moving the **Target** handle into the near-singular reach regime where radial velocity flattens and $\\kappa(J)$ spikes, then complete the Concept Check.",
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
        prompt: "Falsify maximum-reach agility by reaching a near-extended posture where the velocity ellipse flattens radially and κ(J) spikes.",
        hint: "Where in the workspace do the two links become nearly collinear so $\\det J(q) = l_1 l_2 \\sin(q_2)$ and radial velocity gain $\\sigma_{\\min}$ approach zero?",
        check: (sim) => Math.hypot(sim.targetX, sim.targetY) >= 0.70,
        progressText: (sim) => {
          const r = Math.hypot(sim.targetX, sim.targetY);
          const manip = computeManipulability2Link(sim.arm.q1, sim.arm.q2);
          return `Reach r = ${r.toFixed(2)} m · w = ${manip.yoshikawaIndex.toFixed(3)} · κ(J) = ${manip.conditionNumber.toFixed(1)}`;
        },
        insight:
          "Velocity and force capabilities are orthogonal duals: directions with zero kinematic motion transmit arbitrarily high structural force."
      },
      whyExplanation:
        "You just refuted the maximum-reach agility claim via SVD manipulability duality. As the elbow straightens ($q_2 \\to 0$), both link levers align radially so $\\det J = l_1 l_2 \\sin(q_2) \\to 0$: radial velocity capacity vanishes ($\\sigma_2 \\to 0$) while structural bracing along the bone axis grows huge ($1/\\sigma_2 \\to \\infty$). Planners avoid this boundary whenever omni-directional dexterity matters, even though outstretched postures excel at static radial pressing.",
      microCheck: {
        question:
          "A heavy industrial arm stretches near full extension ($q_2 \\to 0$) to press a bearing straight along its outstretched links. An engineer claims the arm can now accelerate the bearing radially faster than in a bent pose because the orange force ellipsoid is huge radially. What is the flaw in their claim?",
        options: [
          "The velocity and force ellipsoids have reciprocal semi-axes ($\\sigma_i$ vs $1/\\sigma_i$): huge radial bracing $1/\\sigma_{\\min}$ occurs precisely because radial kinematic speed $\\sigma_{\\min}$ has collapsed toward zero.",
          "Both velocity and force ellipsoids expand into identical isotropic circles at $q_2 = 0$.",
          "Yoshikawa manipulability $w = \\sigma_1 \\sigma_2$ reaches its maximum at $q_2 = 0$, preventing radial forces.",
          "Both ellipsoids shrink identically to zero area when the links straighten."
        ],
        correctIndex: 0,
        hint: "If the radial semi-axis of the force ellipsoid scales as $1/\\sigma_2$ while the radial semi-axis of the velocity ellipsoid scales as $\\sigma_2$, can both be large at the same time?",
        explanation:
          "Mechanical power conservation makes velocity gain $\\sigma_i$ and static force gain $1/\\sigma_i$ exact reciprocals along every principal axis. At $q_2 \\to 0$, radial loads pass straight into the shoulder bearing ($1/\\sigma_2 \\to \\infty$) specifically because no joint speed can move the tip radially ($\\sigma_2 \\to 0$)."
      },
      takeaway:
        "Velocity and force manipulability ellipsoids share principal axes with reciprocal semi-axes (σᵢ vs 1/σᵢ).",
      formalization: {
        label: "SVD Velocity & Force Ellipsoids",
        formula: "J = U \\Sigma V^\\top, \\qquad v^\\top(JJ^\\top)^{-1}v \\le 1 \\;(\\sigma_i), \\qquad F^\\top(JJ^\\top)F \\le 1 \\;(1/\\sigma_i)",
        note: "Yoshikawa's manipulability index $w = \\sqrt{\\det(JJ^\\top)} = \\sigma_1 \\sigma_2$ vanishes at full extension $q_2 = 0$.",
        citations: ["lynch2017"]
      }
    },
    {
      id: "dls-vs-pinv-ik",
      title: "Singularity Blowup vs Damped Least-Squares IK",
      bridgePages: [
        {
          id: "bridge-svd-to-dls",
          kicker: "Concept Bridge",
          title: "Preventing Division by Zero in Inverse Kinematics",
          body: "Step 2 showed radial speed gain $\\sigma_{\\min}$ vanishing at full reach. Now switch to the **DLS vs Exact IK** mode to see how that singular posture breaks naive **inverse kinematics (IK)** solvers computing $\\Delta q = J^{-1} e$: dividing radial error by near-zero $\\sigma_{\\min}$ causes an explosive numerical command spike.\n\n**Damped Least-Squares (DLS)** instead minimizes $\\|J\\Delta q - e\\|^2 + \\lambda^2\\|\\Delta q\\|^2$, replacing $1/\\sigma_i$ with $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$ capped at $1/(2\\lambda)$. Next, test whether linear regularization can smoothly bound steps right across the singularity.",
          callout:
            "DLS regularization turns unbounded 1/σᵢ singularity spikes into smooth bounded joint commands across the workspace edge.",
          presetPatch: { mode: "ik", dampingLambda: 0.02, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
          visibleLayers: ["arm", "ellipsoid", "ik"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.56, ny: 0.50 }
        }
      ],
      body: "On screen right now, the target sits near the outer reach limit with very light regularization ($\\lambda = 0.01$), so exact-$J^{-1}$ shoots off scale while joint steps spike sharply. Remember this blowup is a **numerical solver artifact** from inverting a near-singular Jacobian rather than physical motion.\n\nA programmer argues that near a straight-arm singularity, any linear differential IK update will still produce excessive joint spikes unless you add hard ad-hoc velocity clipping. Falsify their claim by finding a smooth DLS regularization regime that keeps joint steps motor-safe even when you pull **Target** outside the outer reach circle.",
      tryPrompt:
        "Falsify the ad-hoc-clipping claim by finding a smooth DLS regularization regime that caps near-singular joint steps cleanly, even beyond the outer reach circle.",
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
        prompt: "Regularize the near-singular IK solver smoothly so joint steps remain motor-safe across full reach.",
        hint: "In the DLS singular filter $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$, whose peak value is $1/(2\\lambda)$, how does changing $\\lambda$ lower the maximum gain ceiling near $\\sigma_2 \\to 0$?",
        check: (_sim, params) => Number(params.dampingLambda ?? 0.01) >= 0.08,
        progressText: (sim, params) => {
          const lam = Number(params.dampingLambda ?? 0.01);
          return `λ = ${lam.toFixed(3)} · ||Δq_dls|| = ${sim.lastDlsNorm.toFixed(3)} vs ||Δq_inv|| = ${sim.lastExactInvNorm > 99 ? ">99" : sim.lastExactInvNorm.toFixed(2)}`;
        },
        insight:
          "Damping replaces 1/σᵢ with σᵢ/(σᵢ² + λ²), cutting off singular amplification while preserving smooth tracking."
      },
      whyExplanation:
        "You just stabilized singular differential IK smoothly via Levenberg-Marquardt regularization. Raising $\\lambda$ lowered the maximum singular gain ceiling $1/(2\\lambda)$ and sent the radial singular gain smoothly to `0` at $q_2 = 0$, pointing the arm steadily toward unreachable targets without chatter. The tradeoff is slightly slower tracking away from singularities, which production solvers address via adaptive $\\lambda(\\sigma_{\\min})$.",
      takeaway:
        "Damped Least-Squares caps joint velocity near singularities by filtering 1/σᵢ through σᵢ/(σᵢ² + λ²).",
      formalization: {
        label: "Damped Least-Squares (Levenberg-Marquardt) IK",
        formula: "\\Delta q_{\\text{dls}} = J^\\top (J J^\\top + \\lambda^2 I)^{-1} e = \\sum_{i=1}^2 \\frac{\\sigma_i}{\\sigma_i^2 + \\lambda^2} (u_i^\\top e)\\, v_i",
        note: "Minimizing $\\|J\\Delta q - e\\|^2 + \\lambda^2\\|\\Delta q\\|^2$ guarantees $\\|\\Delta q_{\\text{dls}}\\| \\le \\|e\\|/(2\\lambda)$ across kinematic singularities.",
        citations: ["siciliano2009", "lynch2017"]
      }
    },
    {
      id: "redundant-nullspace",
      title: "3-Link Redundant Null-Space Self-Motion",
      bridgePages: [
        {
          id: "bridge-dls-to-nullspace",
          kicker: "Concept Bridge",
          title: "Using Extra Joints for Elbow Posture Without Moving the Tip",
          body: "Steps 1 through 3 worked with a two-link arm reaching a 2D point $(x, y)$, leaving zero spare degrees of freedom. Now we add a third link ($n = 3$ joints for $m = 2$ tip coordinates), unlocking **kinematic redundancy**: infinitely many arm shapes can hold the fingertip on the exact same spot.\n\nUsing the `3x3` identity matrix $I_3$ and the Jacobian pseudoinverse $J^+$, the orthogonal **null-space projector** $(I_3 - J^+ J)$ maps any secondary posture velocity $\\dot{q}_0$ straight into the kernel of $J$, guaranteeing $J(I_3 - J^+ J)\\dot{q}_0 = 0$. Next, test whether large internal elbow motions disturb a pinned fingertip.",
          callout:
            "Orthogonal projection (I₃ - J⁺J) turns extra joints into obstacle-dodging self-motion with zero fingertip disturbance.",
          presetPatch: { mode: "nullspace", dampingLambda: 0.05, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
          visibleLayers: ["arm", "nullspace"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.48, ny: 0.50 }
        }
      ],
      body: "On screen right now, the three-link redundant arm holds its fingertip pinned on the green target while its intermediate joints remain free along the 1D kernel of $J$. Notice the inspector readout tracking null-space speed $\\|(I_3 - J^+ J)\\dot{q}_0\\|$ alongside end-effector residual $\\|J\\dot{q}_{\\text{null}}\\|$.\n\nA junior engineer claims that driving the elbow hard toward a distant posture preference $\\dot{q}_0$ will inevitably pull the pinned fingertip off target because all three links are mechanically chained together. Test that claim across the workspace using the purple **Posture Bias** handle while monitoring end-effector residual $\\|J\\dot{q}_{\\text{null}}\\|$.",
      tryPrompt:
        "Test the tip-disturbance claim by driving the redundant elbow into a substantially different posture via **Posture Bias** while monitoring whether $\\|J\\dot{q}_{\\text{null}}\\|$ stays near zero.",
      presetPatch: {
        mode: "nullspace",
        dampingLambda: 0.05,
        kp: 64,
        useGravityComp: true,
        useCoriolisComp: true,
        useOffDiagM12: true
      },
      visibleControls: ["mode"],
      visibleLayers: ["arm", "nullspace"],
      focusHandles: ["posture", "target"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 },
      goal: {
        prompt: "Test null-space decoupling by reconfiguring the redundant elbow substantially across the workspace while keeping the fingertip pinned.",
        hint: "If $\\dot{q}_{\\text{null}} = (I_3 - J^+ J)\\dot{q}_0$ lies strictly in the kernel of $J$, what happens to $\\|J\\dot{q}_{\\text{null}}\\|$ when you reposition the purple Posture Bias handle far from its starting spot?",
        check: (sim) => Math.hypot(sim.postureX - 0.26, sim.postureY - 0.36) >= 0.12,
        progressText: (sim) => {
          const dispCm = Math.hypot(sim.postureX - 0.26, sim.postureY - 0.36) * 100;
          return `Posture shift = ${dispCm.toFixed(1)} cm · ||J q̇_null|| = ${sim.lastNullEeResidual.toExponential(1)} m/s`;
        },
        insight:
          "Because (I − J⁺J) projects orthogonally onto the kernel of J, secondary posture tasks create zero end-effector velocity."
      },
      whyExplanation:
        "You just refuted the tip-disturbance claim through orthogonal kernel projection. Because $J(I_3 - J^+ J) = J - (J J^+)J = 0$, every surviving component of your posture drive canceled out identically at the fingertip, keeping $\\|J\\dot{q}_{\\text{null}}\\| \\approx 0$ even across large elbow sweeps. On heavy dynamic arms, torque-level decoupling further requires weighting by $M^{-1}$ to cancel inertial coupling.",
      takeaway:
        "Orthogonal null-space projection (I − J⁺J) enables obstacle avoidance and posture control without disturbing the pinned end-effector.",
      formalization: {
        label: "Redundant Null-Space Projector",
        formula: "\\dot{q} = J^+ \\dot{x}_d + (I - J^+ J)\\dot{q}_0, \\qquad J(I - J^+ J)\\dot{q}_0 = 0",
        note: "With $n = 3$ joints and $m = 2$ task coordinates, the 1D kernel $\\mathcal{N}(J)$ supports continuous internal self-motion.",
        citations: ["hogan1985", "lynch2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab54-q1",
      kicker: "Concept Check",
      title: "Steady-State Gravity Droop vs Computed-Torque Linearization",
      question:
        "A two-link arm holds a fixed horizontal target without gravity compensation ($\\hat{g}(q) = 0$) and settles with a `24 mm` downward sag at $K_p = 40\\,\\text{s}^{-2}$. If you double proportional gain to $K_p = 80\\,\\text{s}^{-2}$ (still without $\\hat{g}$) versus enabling exact computed-torque feedforward, how does static sag respond?",
      options: [
        "Doubling $K_p$ eliminates static sag completely to `0 mm` even without gravity feedforward.",
        "Doubling $K_p$ only halves steady-state sag ($e_{\\text{ss}} = (M K_p)^{-1} g(q) \\to 12\\,\\text{mm}$), whereas exact computed-torque cancels $g(q)$ identically to yield $\\ddot{e} + K_d\\dot{e} + K_p e = 0$ with `0 mm` sag.",
        "Doubling $K_p$ doubles downward sag to `48 mm` because inertia $M(q)$ grows with $K_p$.",
        "Enabling computed-torque reduces motor holding torque to `0 N·m` while lifting the arm."
      ],
      correctIndex: 1,
      hint: "In static equilibrium without $\\hat{g}(q)$, $M(q)K_p e_{\\text{ss}} = g(q)$: can any finite $K_p$ drive $e_{\\text{ss}}$ all the way to zero?",
      explanation:
        "Without gravity feedforward, PD springs must carry link weight through nonzero steady-state error $e_{\\text{ss}} \\propto 1/K_p$, so doubling $K_p$ only halves the droop. Exact computed-torque supplies $\\hat{g}(q)$ directly and drives static error to zero cleanly.",
      presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab54-q2",
      kicker: "Concept Check",
      title: "Evaluating Yoshikawa Manipulability Across Elbow Angles",
      question:
        "For a two-link planar arm with link lengths $l_1 = l_2 = 0.50\\,\\text{m}$, the Jacobian determinant is $\\det J(q) = l_1 l_2 \\sin(q_2)$. How does Yoshikawa manipulability $w = |\\det J(q)| = \\sigma_1 \\sigma_2$ compare at $q_2 = 90^\\circ$ versus full extension $q_2 = 0^\\circ$?",
      options: [
        "$w$ peaks at $q_2 = 0^\\circ$ (`0.25 m²`) and collapses to `0` at $q_2 = 90^\\circ$.",
        "$w$ equals `0.25 m²` at every elbow angle because link lengths $l_1$ and $l_2$ never change.",
        "$w$ reaches its maximum `0.25 m²` at $q_2 = 90^\\circ$ ($\\sin 90^\\circ = 1$) and collapses to `0` at $q_2 = 0^\\circ$ ($\\sin 0^\\circ = 0$), where the Jacobian loses rank.",
        "$w$ turns negative at $q_2 = 0^\\circ$, reversing motor rotation direction."
      ],
      correctIndex: 2,
      hint: "Plug $l_1 = l_2 = 0.50\\,\\text{m}$ into $|l_1 l_2 \\sin(q_2)|$ for $q_2 = 90^\\circ$ and $q_2 = 0^\\circ$: where does $\\sin(q_2)$ peak versus vanish?",
      explanation:
        "Since $w = |l_1 l_2 \\sin(q_2)| = 0.25|\\sin(q_2)|$, manipulability peaks at the right-angle posture $q_2 = 90^\\circ$ (`0.25 m²`) and vanishes at $q_2 = 0^\\circ$ where both links are collinear and $\\sigma_2 = 0$.",
      presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm", "ellipsoid"],
      camera: { scale: 1.15, nx: 0.54, ny: 0.48 }
    },
    {
      id: "lab54-q3",
      kicker: "Concept Check",
      title: "Computing the Damped Least-Squares Peak Gain Bound",
      question:
        "A manipulator IK solver uses Damped Least-Squares with $\\lambda = 0.10$ on a target error of norm $\\|e\\| = 0.04\\,\\text{m}$. What is the maximum possible singular amplification $\\max_{\\sigma \\ge 0} \\sigma / (\\sigma^2 + \\lambda^2)$ and the resulting upper bound on joint step norm $\\|\\Delta q_{\\text{dls}}\\|$?",
      options: [
        "Maximum gain is $\\infty$ at $\\sigma = 0$, so $\\|\\Delta q_{\\text{dls}}\\|$ is still unbounded.",
        "Maximum gain is $1/\\lambda^2 = 100$, bounding step norm by `4.0 rad`.",
        "Maximum gain is $\\lambda = 0.10$, bounding step norm by `0.004 rad`.",
        "Maximum gain occurs at $\\sigma = \\lambda$ with value $1/(2\\lambda) = 5.0$, strictly capping $\\|\\Delta q_{\\text{dls}}\\| \\le \\|e\\|/(2\\lambda) = 0.20\\,\\text{rad}$ even across $\\sigma = 0$."
      ],
      correctIndex: 3,
      hint: "From $\\sigma^2 + \\lambda^2 \\ge 2\\sigma\\lambda$, what is the maximum possible value of $\\sigma / (\\sigma^2 + \\lambda^2)$ at $\\lambda = 0.10$, and what step norm results for $\\|e\\| = 0.04$?",
      explanation:
        "Because $(\\sigma - \\lambda)^2 \\ge 0 \\implies \\sigma / (\\sigma^2 + \\lambda^2) \\le 1/(2\\lambda)$, setting $\\lambda = 0.10$ caps singular gain at `5.0` (peaking at $\\sigma = 0.10$ and falling to `0` at $\\sigma = 0$), guaranteeing $\\|\\Delta q_{\\text{dls}}\\| \\le 0.04 \\times 5 = 0.20\\,\\text{rad}$.",
      presetPatch: { mode: "ik", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm", "ellipsoid", "ik"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.5 }
    },
    {
      id: "lab54-q4",
      kicker: "Concept Check",
      title: "Kinematic vs Dynamic Null-Space Decoupling",
      question:
        "On a three-link redundant arm, the kinematic projector $(I_3 - J^+ J)\\dot{q}_0$ guarantees identically zero end-effector velocity ($J\\dot{q}_{\\text{null}} = 0$). Why can applying an unweighted secondary torque $(I_3 - J^\\top (J^+)^\\top)\\tau_0$ on a heavy dynamic arm still accelerate the fingertip slightly?",
      options: [
        "Because off-diagonal inertia $M(q)$ couples elbow torques into end-effector accelerations unless the null-space projector uses the inertia-weighted dynamically consistent pseudoinverse $\\bar{J} = M^{-1}J^\\top(JM^{-1}J^\\top)^{-1}$.",
        "Because $J(I_3 - J^+ J)$ only equals zero when the arm is fully outstretched at $q_2 = 0$.",
        "Because a three-link planar arm has $n = 3$ joints and therefore zero null-space dimension.",
        "Because gravity $g(q)$ makes the Jacobian $J(q)$ non-differentiable."
      ],
      correctIndex: 0,
      hint: "Recall from Step 1 how accelerations depend on $M^{-1}(q)\\tau$: does unweighted $J^\\top(J^+)^\\top$ account for the mass matrix $M(q)$?",
      explanation:
        "At the velocity level, $J(I_3 - J^+ J) = 0$ holds purely geometrically. At the torque level, $\\ddot{x} = J M^{-1}\\tau + \\dot{J}\\dot{q}$, so eliminating tip acceleration from secondary torques requires the dynamically consistent pseudoinverse weighted by $M^{-1}$.",
      presetPatch: { mode: "nullspace", dampingLambda: 0.05, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm", "ellipsoid", "ik", "nullspace"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab54-q5",
      kicker: "Concept Check",
      title: "Diagnosing Cross-Joint Oscillation From Omitted M12",
      question:
        "A controller designer simplifies the `2x2` mass matrix $M(q)$ by zeroing its off-diagonal entry $M_{12}(q)$, claiming each motor only accelerates its own link. During a rapid elbow swing ($|\\ddot{q}_2|$ large), what physical disturbance exposes the flaw in their diagonal approximation?",
      options: [
        "The arm stops responding to gravity $g(q)$ while stationary.",
        "Accelerating the forearm transmits an unmodeled inertial reaction torque $M_{12}(q)\\ddot{q}_2$ onto the shoulder pivot (and vice versa), exciting cross-joint tracking oscillation.",
        "The Jacobian singular value $\\sigma_{\\min}$ drops identically to zero.",
        "The damping penalty $\\lambda$ inside DLS inverse kinematics automatically turns negative."
      ],
      correctIndex: 1,
      hint: "Write out the first row of $M(q)\\ddot{q}$: which term multiplies elbow acceleration $\\ddot{q}_2$ inside the shoulder torque equation $\\tau_1$?",
      explanation:
        "In $\\tau_1 = M_{11}\\ddot{q}_1 + M_{12}\\ddot{q}_2 + \\dots$, swinging the distal link accelerates its mass around the shoulder axis. Omitting $M_{12}(q)$ leaves that real inertial kick uncompensated, inducing cross-joint wobble during fast maneuvers.",
      presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: false },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-54-intro-1",
      slideIds: ["intro-0-overview", "intro-1-arm-forces"],
      title: "Euler-Lagrange Derivation and Skew-Symmetry Passivity",
      category: "theory",
      markdown:
        "Starting from kinetic minus potential energy $\\mathcal{L}(q, \\dot{q}) = \\frac{1}{2}\\dot{q}^\\top M(q)\\dot{q} - V(q)$, the Euler-Lagrange equations generate the inertia matrix $M(q)$, gravity vector $g(q) = \\nabla_q V(q)$, and Christoffel-symbol Coriolis matrix $C(q, \\dot{q})$ [@lynch2017]. Crucially, $\\dot{M}(q) - 2C(q, \\dot{q})$ is strictly skew-symmetric ($v^\\top(\\dot{M} - 2C)v = 0$), proving physical passivity: total mechanical energy changes solely through actuator work $\\dot{E} = \\dot{q}^\\top \\tau$.",
      formula: "M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau + J^\\top(q)F_{\\text{ext}}, \\qquad v^\\top(\\dot{M} - 2C)v = 0",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-54-intro-2",
      slideId: "intro-2-computed-torque",
      title: "Feedback Linearization and Critical Damping in Computed Torque",
      category: "theory",
      markdown:
        "Computed-torque control performs exact **feedback linearization** of multi-body dynamics [@siciliano2009]. Choosing $\\tau = \\hat{M}(q)(\\ddot{q}_d + K_d \\dot{e} + K_p e) + \\hat{C}(q,\\dot{q})\\dot{q} + \\hat{g}(q)$ with $e = q_d - q$ cancels plant nonlinearities when model estimates match reality. Setting $K_d = 2\\sqrt{K_p}$ places both closed-loop poles at $-\\sqrt{K_p}$ for critically damped convergence without overshoot.",
      formula: "\\tau = \\hat{M}(q)(\\ddot{q}_d + K_d\\dot{e} + K_p e) + \\hat{C}(q,\\dot{q})\\dot{q} + \\hat{g}(q) \\implies \\ddot{e} + K_d\\dot{e} + K_p e = 0",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "dd-54-intro-3",
      slideId: "intro-3-svd-ellipsoids",
      title: "SVD Derivation of Velocity and Force Manipulability Ellipsoids",
      category: "theory",
      markdown:
        "Mapping the unit joint-velocity sphere $\\|\\dot{q}\\|_2^2 = 1$ through $\\dot{x} = J\\dot{q}$ yields the **velocity manipulability ellipsoid** $\\dot{x}^\\top (JJ^\\top)^{-1}\\dot{x} = 1$, whose principal axes lie along columns of $U$ with radii $\\sigma_i$ [@lynch2017]. Mapping the unit joint-torque sphere $\\|\\tau\\|_2^2 = 1$ through static duality $\\tau = J^\\top F$ yields the reciprocal **force ellipsoid** $F^\\top(JJ^\\top)F = 1$ with identical axes $U$ and reciprocal radii $1/\\sigma_i$.",
      formula: "J = U\\Sigma V^\\top \\implies \\dot{x}^\\top(JJ^\\top)^{-1}\\dot{x} = 1 \\;(\\sigma_i), \\qquad F^\\top(JJ^\\top)F = 1 \\;(1/\\sigma_i)",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-54-intro-4",
      slideId: "intro-4-singularity",
      title: "Rank Loss and 1/σ_min Amplification at Workspace Boundaries",
      category: "theory",
      markdown:
        "For a two-link planar manipulator, the Jacobian determinant simplifies analytically to $\\det J(q) = l_1 l_2 \\sin(q_2)$. Whenever $q_2 = 0$ (full extension) or $q_2 = \\pm\\pi$ (folded back), $\\det J = 0$ and the smaller singular value vanishes ($\\sigma_2 = 0$). Evaluating $\\Delta q = J^{-1} e = \\sum_i \\sigma_i^{-1}(u_i^\\top e) v_i$ divides any nonzero radial error component $u_2^\\top e$ by zero, creating an unbounded numerical command spike.",
      formula: "\\det J(q) = l_1 l_2 \\sin(q_2), \\qquad \\Delta q_{\\text{inv}} = \\sum_{i=1}^2 \\frac{1}{\\sigma_i}(u_i^\\top e)\\,v_i",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-54-intro-5",
      slideId: "intro-5-dls",
      title: "Tikhonov / Levenberg-Marquardt Regularization for Singularity-Robust IK",
      category: "theory",
      markdown:
        "Setting the gradient of $\\frac{1}{2}\\|J\\Delta q - e\\|^2 + \\frac{1}{2}\\lambda^2\\|\\Delta q\\|^2$ to zero yields $(J^\\top J + \\lambda^2 I)\\Delta q = J^\\top e$, which by the matrix push-through identity equals $J^\\top(JJ^\\top + \\lambda^2 I)^{-1} e$ [@siciliano2009]. In SVD coordinates, each mode's gain becomes $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$, which satisfies $\\sigma_i / (\\sigma_i^2 + \\lambda^2) \\le 1/(2\\lambda)$ for every $\\sigma_i \\ge 0$ and drops smoothly to `0` at exact singularities.",
      formula: "\\Delta q_{\\text{dls}} = J^\\top(JJ^\\top + \\lambda^2 I)^{-1} e = \\sum_{i=1}^2 \\frac{\\sigma_i}{\\sigma_i^2 + \\lambda^2}(u_i^\\top e)\\,v_i",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "dd-54-intro-6",
      slideId: "intro-6-nullspace",
      title: "Moore-Penrose Pseudoinverse and Orthogonal Kernel Decomposition",
      category: "architecture",
      markdown:
        "For a redundant manipulator with $n > m$ and full row-rank Jacobian $J \\in \\mathbb{R}^{m\\times n}$, the right Moore-Penrose pseudoinverse $J^+ = J^\\top(JJ^\\top)^{-1}$ computes the minimum-norm joint velocity achieving $\\dot{x}_d$. The complementary matrix $N = I_n - J^+ J$ is symmetric and idempotent ($N^2 = N$, $JN = 0$), decomposing joint-velocity space orthogonally into task space $\\mathcal{R}(J^\\top)$ and self-motion kernel $\\mathcal{N}(J)$ [@hogan1985; @lynch2017].",
      formula: "J^+ = J^\\top(JJ^\\top)^{-1}, \\qquad N = I_n - J^+ J, \\qquad J N = 0, \\quad N^2 = N",
      citations: ["hogan1985", "lynch2017"]
    },
    {
      id: "dd-54-step-1",
      slideId: "lagrangian-dynamics",
      title: "RK4 Integration Stability and Steady-State Gravity Droop",
      category: "systems",
      markdown:
        "Integrating the coupled second-order manipulator ODE with 4th-order Runge-Kutta (**RK4**) [@hairer2006] preserves energy accuracy across fast orbital trajectories where simple explicit Euler diverges. When gravity feedforward $\\hat{g}(q)$ is disabled, static equilibrium requires $M(q) K_p e_{\\text{ss}} = g(q)$, explaining why tracking error settles at a nonzero downward droop inversely proportional to proportional gain $K_p$.",
      formula: "e_{\\text{ss}} = \\left(M(q) K_p\\right)^{-1} g(q) \\quad (\\text{when } \\hat{g}(q) = 0)",
      citations: ["hairer2006", "lynch2017"]
    },
    {
      id: "dd-54-bridge-2",
      slideId: "bridge-dyn-to-svd",
      title: "Isotropic Postures vs Condition Number Explosion",
      category: "theory",
      markdown:
        "A manipulator achieves an **isotropic posture** when $\\sigma_1 = \\sigma_2$, giving condition number $\\kappa(J) = \\sigma_{\\max}/\\sigma_{\\min} = 1$ and circular velocity and force ellipses. Near workspace edges, $\\kappa(J)$ diverges as $1/|\\sin(q_2)|$. Motion planners often add a manipulability gradient term $\\nabla_q w(q)$ to keep industrial and surgical manipulators away from poorly conditioned poses [@lynch2017].",
      formula: "\\kappa(J) = \\frac{\\sigma_{\\max}(J)}{\\sigma_{\\min}(J)} \\ge 1, \\qquad w(q) = \\sqrt{\\det(J(q)J^\\top(q))} = \\sigma_1 \\sigma_2",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-54-step-2",
      slideId: "manipulability-ellipsoids",
      title: "Dynamic Manipulability vs Pure Kinematic Ellipsoids",
      category: "theory",
      markdown:
        "Kinematic ellipsoids reflect pure geometry via $J(q)$, whereas heavy high-speed arms also care about acceleration capacity under unit joint torques. Incorporating the mass matrix produces the **dynamic manipulability ellipsoid** governed by $J M^{-1} M^{-\\top} J^\\top$, capturing how heavy link inertia resists tip acceleration differently along each direction [@siciliano2009].",
      formula: "\\ddot{x} = J M^{-1}\\tau \\implies \\ddot{x}^\\top\\!\\left(J M^{-1} M^{-\\top} J^\\top\\right)^{-1}\\!\\ddot{x} \\le 1",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "dd-54-bridge-3",
      slideId: "bridge-svd-to-dls",
      title: "Selective Damping Near Singularities vs Uniform Damping Lag",
      category: "systems",
      markdown:
        "Choosing a large constant damping factor $\\lambda$ protects singularities cleanly but slows down tracking even in well-conditioned mid-workspace poses where $\\sigma_i \\gg \\lambda$. Production IK libraries therefore use **adaptive damping**, setting $\\lambda = 0$ whenever $\\sigma_{\\min} > \\sigma_{\\text{thresh}}$ and ramping $\\lambda^2 = \\lambda_{\\max}^2(1 - (\\sigma_{\\min}/\\sigma_{\\text{thresh}})^2)$ smoothly inside the singular neighborhood [@siciliano2009].",
      formula: "\\lambda^2(\\sigma_{\\min}) = \\lambda_{\\max}^2\\max\\!\\left(0,\\; 1 - \\frac{\\sigma_{\\min}^2}{\\sigma_{\\text{thresh}}^2}\\right)",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "dd-54-step-3",
      slideId: "dls-vs-pinv-ik",
      title: "Out-of-Reach Targets and Steady-State DLS Projection",
      category: "theory",
      markdown:
        "When a teleoperator drags a target outside the outer reach sphere ($\\|x_d\\| > l_1 + l_2$), the radial error $u_2^\\top e$ can never reach zero. Under exact $J^{-1}$, radial commands oscillate violently across the boundary. Under **DLS**, as $q_2 \\to 0$, the radial gain $\\sigma_2/(\\sigma_2^2 + \\lambda^2) \\to 0$ cleanly while the tangential gain $\\sigma_1/(\\sigma_1^2 + \\lambda^2)$ stays active, automatically pointing the arm straight toward the unreachable target without chatter [@lynch2017].",
      formula: "\\lim_{\\sigma_2 \\to 0} \\frac{\\sigma_2}{\\sigma_2^2 + \\lambda^2} = 0, \\qquad \\frac{\\sigma_1}{\\sigma_1^2 + \\lambda^2} > 0",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-54-bridge-4",
      slideId: "bridge-dls-to-nullspace",
      title: "Dynamically Consistent Null-Space Projection in Torque Control",
      category: "architecture",
      markdown:
        "At the kinematic velocity level, the unweighted projector $I - J^+ J$ keeps $\\dot{x}$ undisturbed. At the torque/acceleration level on real heavy arms, secondary elbow torques can still accelerate the tip through off-diagonal inertia $M(q)$ unless weighted by the inertia matrix via the **dynamically consistent pseudoinverse** $\\bar{J} = M^{-1} J^\\top (J M^{-1} J^\\top)^{-1}$ [@hogan1985; @siciliano2009].",
      formula: "\\tau = J^\\top F_{\\text{task}} + \\left(I - J^\\top \\bar{J}^\\top\\right)\\tau_0, \\qquad \\bar{J} = M^{-1}J^\\top(JM^{-1}J^\\top)^{-1}",
      citations: ["hogan1985", "siciliano2009"]
    },
    {
      id: "dd-54-step-4",
      slideId: "redundant-nullspace",
      title: "Multi-Task Priority Stacks for 7-DOF Arms and Humanoids",
      category: "architecture",
      markdown:
        "Whole-body humanoid and 7-DOF manipulator controllers chain null-space projectors hierarchically: Task 1 holds the end-effector pose ($\\dot{q}_1 = J_1^+ \\dot{x}_1$), Task 2 dodges obstacles inside $N_1 = I - J_1^+ J_1$, and Task 3 centers joints away from mechanical stops inside $N_2$. Strict priority ensures lower-priority posture preferences never compromise primary grasp safety [@lynch2017; @siciliano2009].",
      formula: "\\dot{q} = J_1^+ \\dot{x}_1 + N_1(J_2 N_1)^+(\\dot{x}_2 - J_2 J_1^+ \\dot{x}_1) + N_2 \\dot{q}_3",
      citations: ["lynch2017", "siciliano2009"]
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
    const { innerX, innerW, armY, armH, shoulderX, shoulderY, scale } = getLayout(safe);
    const clampX = (x: number) => clamp(x, innerX + 18, innerX + innerW - 18);
    const clampY = (y: number) => clamp(y, armY + 14, armY + armH - 16);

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
    const fTipY = clampY(zeroFext ? eeY + 26 : eeY - state.sim.fExtY * fScale);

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

    const { pad, innerX, innerY, innerW, innerH, armY, armH, shoulderX, shoulderY, scale, maxReach } =
      getLayout(safe);
    const inner = drawPanelFrame(
      ctx,
      safe.x + pad,
      safe.y + pad,
      safe.w - pad * 2,
      safe.h - pad * 2,
      "Manipulator Dynamics, Manipulability & DLS IK",
      subtitle,
      PALETTE.blue
    );

    const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(80, inner.w - 4), h: Math.max(80, inner.h - 4) };
    const armBounds = { x: innerX + 2, y: armY + 2, w: Math.max(80, innerW - 4), h: Math.max(60, armH - 4) };

    ctx.save();
    // Workspace boundary circles (inside armArea strictly below top-left pill strip)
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
        border: `${PALETTE.purple}66`,
        bounds: armBounds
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
        const vScale = Math.min(64, scale * 0.34);
        const fScaleEll = Math.min(14, scale * 0.075);
        ctx.save();
        ctx.translate(eePx, eePy);
        ctx.rotate(-manip.principalAngleRad);

        // Velocity ellipsoid
        ctx.beginPath();
        ctx.ellipse(
          0,
          0,
          clamp(manip.sigma1 * vScale, 3, 92),
          clamp(manip.sigma2 * vScale, 3, 92),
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
          clamp(manip.forceAxis1 * fScaleEll, 4, 84),
          clamp(manip.forceAxis2 * fScaleEll, 4, 84),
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
        drawDashedLeader(ctx, eePx, eePy, eePx + 26, eePy + 26, PALETTE.red);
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
            `J⁻¹ BLOWUP: ||Δq||=${res.dqExactInvNorm > 99 ? ">99" : res.dqExactInvNorm.toFixed(1)}`,
            eePx,
            eePy - 34,
            PALETTE.red,
            { bounds: armBounds }
          );
        }
      }
    }

    // Top-left inset pill row inside inner (strictly above arm workspace, never overlapping handles)
    const showEllipsoidLegend = mode !== "nullspace" && hasLayer(state, "ellipsoid");
    const statusPills: { text: string; color?: string; border?: string; bg?: string }[] = [];
    if (mode === "nullspace") {
      statusPills.push({
        text: "Null-Space q̇_null",
        color: PALETTE.purple,
        border: `${PALETTE.purple}55`,
        bg: "#ffffff"
      });
      statusPills.push({
        text: "||J q̇_null|| ≈ 0",
        color: PALETTE.green,
        border: `${PALETTE.green}55`,
        bg: "#ffffff"
      });
    } else {
      if (showEllipsoidLegend) {
        statusPills.push({
          text: "◌ Velocity (σᵢ)",
          color: PALETTE.blue,
          border: `${PALETTE.blue}55`,
          bg: "#ffffff"
        });
        statusPills.push({
          text: "○ Force (1/σᵢ)",
          color: PALETTE.orange,
          border: `${PALETTE.orange}55`,
          bg: "#ffffff"
        });
      }
      if (mode === "dynamics") {
        const offFlags = [
          !state.params.useGravityComp ? "ĝ OFF" : null,
          !state.params.useCoriolisComp ? "Ĉ OFF" : null,
          !state.params.useOffDiagM12 ? "M₁₂ OFF" : null
        ].filter(Boolean);
        statusPills.push({
          text: offFlags.length > 0 ? `Ablated: ${offFlags.join(" · ")}` : "Full Inverse Dynamics",
          color: offFlags.length > 0 ? PALETTE.red : PALETTE.green,
          border: offFlags.length > 0 ? `${PALETTE.red}55` : `${PALETTE.green}55`,
          bg: offFlags.length > 0 ? "#fef2f2" : "#f0fdf4"
        });
      } else {
        statusPills.push({
          text: `DLS λ=${Number(state.params.dampingLambda ?? 0.08).toFixed(3)}`,
          color: PALETTE.sub,
          border: PALETTE.line,
          bg: "#ffffff"
        });
      }
    }
    drawPillRow(ctx, statusPills, inner.x + 4, inner.y + 10, Math.max(80, inner.w - 8), {
      align: "left",
      font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
      rowH: 18
    });

    // Drag handles (dynamic non-colliding offsets between Target x_d and Wrench F_ext)
    const handles = this.getHandles!(safe, state);
    const targetH = handles.find((h) => h.id === "target");
    const fextH = handles.find((h) => h.id === "fext");
    const closePair = targetH && fextH && Math.hypot(targetH.x - fextH.x, targetH.y - fextH.y) < 95;
    for (const h of handles) {
      let labelOffsetY = h.id === "fext" ? 20 : h.id === "target" ? -20 : -18;
      if (closePair && targetH && fextH) {
        if (h.id === "fext") labelOffsetY = fextH.y >= targetH.y ? 20 : -20;
        if (h.id === "target") labelOffsetY = fextH.y >= targetH.y ? -20 : 20;
      }
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent:
          h.id === "target"
            ? PALETTE.blue
            : h.id === "posture"
              ? PALETTE.purple
              : PALETTE.red,
        labelOffsetY,
        bounds: armBounds
      });
    }
    void innerBounds;
    ctx.restore();
  },
  Inspector: ManipulatorInspector
};
