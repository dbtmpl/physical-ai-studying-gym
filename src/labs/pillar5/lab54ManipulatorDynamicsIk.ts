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
      id: "intro-1-arm-forces",
      kicker: "Manipulator Mechanics",
      title: "Gravity Sag, Joint Coupling, and Velocity Whip in Fast Arms",
      body: "Hold a full gallon of milk straight out at arm's length and your shoulder immediately fights gravity. Now swing your forearm briskly and feel your upper arm kick backward in reaction. Multi-link mechanical arms obey these exact real physical effects, governed by the **Euler-Lagrange equation** $M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau$, where $q = (q_1, q_2)$ are shoulder and elbow angles, $\\dot{q}$ and $\\ddot{q}$ are joint speeds and accelerations, and $\\tau$ are motor torques.\n\nOn screen right now, a two-link arm simulated with 4th-order Runge-Kutta (**RK4**) tries to trace a dashed blue circular orbit around the green reference dot. Because gravity torque $g(q)$, cross-joint inertial coupling $M_{12}$ (elbow acceleration kicking the shoulder), and Coriolis velocity whip $C(q,\\dot{q})\\dot{q}$ are left uncompensated, the arm droops visibly below the green dot and wobbles. Next, we cancel those three physical forces directly using inverse dynamics.",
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
      body: "Slide 1 showed the two-link arm sagging below its target orbit when feedback springs alone fought gravity and link coupling. Now turn on **computed-torque control**: using an internal physics model, the controller predicts gravity $\\hat{g}(q)$, Coriolis whip $\\hat{C}(q,\\dot{q})\\dot{q}$, and inertia $\\hat{M}(q)$ ahead of time and adds those exact counter-torques directly into the motor command.\n\nWatch what happens on screen as soon as those nonlinear terms cancel out. The complex coupled two-link dynamics collapse into a simple, independent spring-damper acting on tracking error $e$: $\\ddot{e} + K_d \\dot{e} + K_p e = 0$, where $K_p$ sets restoring stiffness and $K_d$ damps bounce. The tip now locks smoothly onto the green dot without needing dangerously rigid gains. Next, we ask how the arm's posture itself limits speed and strength.",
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
      body: "Slide 2 showed how inverse dynamics cancels internal link forces. Yet even with ideal motors, mechanical geometry strictly limits what a given posture can achieve, just like bicycle gears trading high wheel speed for steep hill-climbing torque ($\\tau^\\top \\dot{q} = F^\\top v$). Factoring the arm's Jacobian with **Singular Value Decomposition (SVD)** ($J = U\\Sigma V^\\top$) finds two perpendicular wrist axes whose mechanical speed gains are the singular values $\\sigma_1$ and $\\sigma_2$.\n\nLook at the two overlapping ovals drawn around the wrist on screen. The dashed blue **velocity ellipse** has radii $\\sigma_i$, pointing along directions where the tip moves quickly. The solid orange **force ellipse** has reciprocal radii $1/\\sigma_i$, pointing along directions where the arm braces strongly against loads. The **Yoshikawa manipulability index** $w = \\sigma_1 \\sigma_2$ scores overall agility area, while the **condition number** $\\kappa(J) = \\sigma_{\\max}/\\sigma_{\\min}$ warns when the arm nears a flat straight-line lock. Next, we see what happens to inverse kinematics at that lock.",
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
      body: "Slide 3 revealed the dashed blue velocity ellipse flattening as the elbow straightens. Now switch to the **Inverse Kinematics (IK)** view, where software computes joint-angle steps $\\Delta q$ that pull the wrist across a small target offset $e$. When the target sits near or beyond the arm's outer reach circle, the elbow angle approaches zero ($q_2 \\to 0$) and both links line up straight.\n\nIn that straight-arm **kinematic singularity**, no combination of joint speeds can push the fingertip radially outward, so radial speed gain collapses ($\\sigma_{\\min} \\to 0$). A naive exact solver computes $\\Delta q = J^{-1} e$, dividing radial error by near-zero $\\sigma_{\\min}$ and commanding an explosive **IK division-by-zero spike** ($\\|\\Delta q\\| \\to \\infty$). Notice this blowup is a pure numerical software artifact rather than real physical motion, because a real arm simply reaches its geometric stop. Next, we tame that spike cleanly.",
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
      body: "Slide 4 showed exact inversion $J^{-1} e$ blowing up whenever the arm straightens near its outer reach boundary. **Damped Least-Squares (DLS)**, also known as Levenberg-Marquardt regularization, resolves this software singularity by balancing target accuracy against joint-speed restraint inside one objective: minimize $\\|J\\Delta q - e\\|^2 + \\lambda^2 \\|\\Delta q\\|^2$, where $\\lambda > 0$ is the damping penalty.\n\nWhy does that single term work so gracefully? Instead of multiplying error by unbounded $1/\\sigma_i$, DLS filters every singular direction by $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$. That smooth gain peaks at $1/(2\\lambda)$ and glides calmly back to `0` as $\\sigma_i \\to 0$. On screen, raising $\\lambda$ trades a tiny bit of reach lag for smooth, motor-safe joint commands everywhere. Next, we add a third link to unlock internal posture freedom.",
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
      body: "Press your index fingertip firmly onto a table and swing your elbow up and down. Your fingertip stays locked on one spot while your arm continuously reconfigures. A two-link planar arm has just two joints ($n = 2$) for two 2D tip coordinates ($m = 2$), leaving zero spare freedom. Adding a third link ($n = 3 > m = 2$) creates **kinematic redundancy**: infinitely many joint poses place the tip on the exact same point.\n\nThe set of joint speeds that leave the fingertip completely motionless ($J\\dot{q}_{\\text{null}} = 0$) is the Jacobian's **null space**. Using the minimum-norm **pseudoinverse** $J^+$ for the primary tip task, the orthogonal projector $(I - J^+ J)$ strips out any fingertip motion from a secondary elbow preference $\\dot{q}_0$. Watch the three-link arm on screen swing its elbow smoothly while the tip stays pinned. Next, you will test all four mechanics tools interactively.",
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
      body: "Let us test the full Euler-Lagrange dynamics $M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau$ on our live `RK4`-integrated two-link arm. Right now, all three computed-torque feedforward terms are active: gravity compensation $\\hat{g}(q)$, off-diagonal inertial coupling $M_{12}$ (elbow accelerations kicking the shoulder), and Coriolis velocity whip $\\hat{C}(q,\\dot{q})\\dot{q}$. Because every nonlinear force is canceled ahead of time, the arm tracks the green orbital reference dot cleanly.\n\nUse the compensation toggles to ablate the controller's internal physics model and expose raw gravitational sag beneath the reference orbit (try disabling cross-joint inertial coupling too to compare oscillation).",
      tryPrompt:
        "Disable gravity compensation (and experiment with disabling inertial coupling) to observe how uncompensated link weight causes static droop and cross-joint wobble.",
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
        prompt: "Expose uncompensated gravitational sag beneath the orbital reference by removing gravity feedforward.",
        hint: "Turn off the Gravity Comp toggle while watching the arm drop below the green reference dot and the tracking error rise.",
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
        "You just demonstrated why pure feedback springs droop under real link mass. Removing gravity feedforward forced the proportional spring term $K_p e$ to hold up the weight of both steel links on its own, which requires a permanent downward steady-state sag error $e = g(q)/K_p$. Adding accurate inverse-dynamics feedforward cancels link weight and coupling cleanly without cranking feedback gains to unstable levels.",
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
          body: "Step 1 canceled internal gravity and inertia forces. Now we add the **SVD manipulability ellipsoids** at the wrist to see how posture geometry constrains speed and bracing force. Factoring $J = U\\Sigma V^\\top$ produces two perpendicular ovals: the dashed blue **velocity ellipse** (semi-axes $\\sigma_i$) shows how fast the tip moves, while the solid orange **force ellipse** (semi-axes $1/\\sigma_i$) shows how hard the arm can push.\n\nNotice their exact inverse relationship: whenever you straighten the elbow toward the outer reach boundary, radial velocity capability collapses ($\\sigma_{\\min} \\to 0$), Yoshikawa agility $w = \\sigma_1 \\sigma_2$ shrinks toward zero, and radial structural bracing spikes like a locked straight strut. Next, reshape those ovals yourself.",
          callout:
            "Watch dashed blue speed flatten and solid orange bracing elongate as the arm stretches toward full extension.",
          presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
          visibleLayers: ["arm", "ellipsoid"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.54, ny: 0.48 }
        }
      ],
      body: "On screen right now, the bent elbow sits comfortably inside the mid-workspace, keeping both the dashed blue speed oval and the solid orange force oval well-rounded and keeping condition number $\\kappa(J) = \\sigma_{\\max}/\\sigma_{\\min}$ low. Remember from Slide 3 that mechanical power conservation makes velocity gain $\\sigma_i$ and static force gain $1/\\sigma_i$ exact reciprocals along every principal axis.\n\nDrag the **Target** handle outward toward the arm's outer reach circle so the elbow nearly straightens, watching the blue velocity ellipse flatten into a thin ribbon while the orange force ellipse stretches sharply outward. Then complete the Concept Check.",
      tryPrompt:
        "Pull the **Target** handle outward toward full arm extension to flatten the dashed blue velocity ellipse and stretch the solid orange force ellipse, then complete the Concept Check.",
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
        prompt: "Stretch the arm near its outer workspace boundary so the velocity ellipsoid flattens radially and condition number κ(J) spikes.",
        hint: "Grab the Target handle on the canvas and drag it outward near the dashed outer reach circle until the elbow nearly straightens.",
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
        "You just observed the geometric velocity-force duality of serial manipulators in action. Straightening the elbow aligned both link levers radially, killing radial tip velocity ($\\sigma_2 \\to 0$) while channeling radial reaction forces straight through the link bones into the shoulder bearing ($1/\\sigma_2 \\to \\infty$). Planners track Yoshikawa index $w$ and condition number $\\kappa(J)$ to avoid losing dexterity near workspace edges.",
      microCheck: {
        question:
          "A heavy industrial arm reaches outward toward full extension ($q_2 \\to 0$) to press a bearing straight along the line of its outstretched links. How do its Yoshikawa velocity and force ellipsoids behave in that posture?",
        options: [
          "The velocity ellipsoid flattens radially ($\\sigma_{\\min} \\to 0$) while the force ellipsoid elongates sharply radially ($1/\\sigma_{\\min} \\to \\infty$).",
          "Both velocity and force ellipsoids expand into identical isotropic circles of equal radius.",
          "The velocity ellipsoid reaches maximum radial length while Yoshikawa manipulability $w = \\sigma_1 \\sigma_2$ peaks.",
          "Both velocity and force ellipsoids shrink uniformly to zero area at the same rate."
        ],
        correctIndex: 0,
        hint: "Compare the thin dashed blue oval against the elongated solid orange oval when both links line up near the outer reach circle.",
        explanation:
          "At full extension $q_2 = 0$, no joint velocity produces radial tip speed ($\\sigma_2 \\to 0$), flattening the velocity ellipse into a tangential line while reciprocal structural force capacity $1/\\sigma_2$ grows huge along the outstretched links."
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
          body: "Step 2 showed radial speed gain $\\sigma_{\\min}$ vanishing as the arm approaches full reach. Now switch to the **DLS vs Exact IK** mode to see how that singular posture breaks naive **inverse kinematics (IK)** solvers that compute joint steps via $\\Delta q = J^{-1} e$. Dividing radial target error by near-zero $\\sigma_{\\min}$ causes an explosive numerical joint-speed spike.\n\n**Damped Least-Squares (DLS)** fixes this software artifact by minimizing $\\|J\\Delta q - e\\|^2 + \\lambda^2\\|\\Delta q\\|^2$. That damping penalty $\\lambda$ replaces $1/\\sigma_i$ with the smooth bounded filter $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$, guaranteeing that joint commands never exceed $\\|e\\|/(2\\lambda)$ even right on top of a singularity.",
          callout:
            "DLS damping turns unbounded 1/σᵢ singularity spikes into smooth bounded joint commands across the entire workspace edge.",
          presetPatch: { mode: "ik", dampingLambda: 0.02, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
          visibleLayers: ["arm", "ellipsoid", "ik"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.56, ny: 0.50 }
        }
      ],
      body: "On screen right now, the target sits near the outer reach limit with very light regularization, so the red exact-$J^{-1}$ curve in the inspector shoots vertically off the chart while joint step norms spike violently. Remember that this spike is a numerical solver artifact caused by inverting a near-singular Jacobian.\n\nIncrease the **DLS Damping** regularization enough to cap the singularity step smoothly and keep joint velocities motor-safe even when you drag the **Target** handle past the outer reach circle.",
      tryPrompt:
        "Increase **DLS Damping** enough to regularize the near-singular IK step smoothly, and drag **Target** beyond the outer reach circle to confirm joint commands stay bounded.",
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
        prompt: "Regularize the near-singular IK solver with sufficient DLS damping so joint steps stay smooth and bounded.",
        hint: "Raise the DLS Damping slider while comparing the bounded blue DLS curve against the exploding red exact-inverse curve.",
        check: (_sim, params) => Number(params.dampingLambda ?? 0.01) >= 0.08,
        progressText: (sim, params) => {
          const lam = Number(params.dampingLambda ?? 0.01);
          return `λ = ${lam.toFixed(3)} · ||Δq_dls|| = ${sim.lastDlsNorm.toFixed(3)} vs ||Δq_inv|| = ${sim.lastExactInvNorm > 99 ? ">99" : sim.lastExactInvNorm.toFixed(2)}`;
        },
        insight:
          "Damping replaces 1/σᵢ with σᵢ/(σᵢ² + λ²), cutting off singular amplification while preserving smooth tracking."
      },
      whyExplanation:
        "You just applied Levenberg-Marquardt regularization to stabilize differential inverse kinematics. Raising $\\lambda$ lowered the maximum singular gain ceiling $1/(2\\lambda)$, preventing near-zero radial singular values from commanding impossible motor snaps while keeping tangential tracking crisp whenever the target crosses outside physical reach.",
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
          body: "Steps 1 through 3 worked with a two-link arm reaching a 2D point $(x, y)$, leaving zero spare degrees of freedom. Now we add a third link ($n = 3$ joints for $m = 2$ tip coordinates), unlocking **kinematic redundancy**: infinitely many arm shapes can hold the fingertip on the exact same spot.\n\nUsing the `3x3` identity matrix $I_3$ and the Jacobian pseudoinverse $J^+$, the orthogonal **null-space projector** $(I_3 - J^+ J)$ maps any secondary posture velocity $\\dot{q}_0$ straight into the kernel of $J$, guaranteeing $J(I_3 - J^+ J)\\dot{q}_0 = 0$. Next, steer that internal self-motion yourself while watching fingertip drift remain virtually zero.",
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
      body: "On screen right now, the three-link redundant arm keeps its fingertip pinned tightly on the green target while its intermediate joints remain free along the 1D null space of $J$. Notice in the inspector that null-space joint motion $\\|(I_3 - J^+ J)\\dot{q}_0\\|$ is actively swinging the elbow even as the end-effector residual $\\|J\\dot{q}_{\\text{null}}\\|$ stays essentially zero.\n\nGrab the purple **Posture Bias** handle on the canvas and steer it substantially across the workspace to swing the elbow into a new configuration while confirming the pinned fingertip never drifts.",
      tryPrompt:
        "Drag the purple **Posture Bias** handle across the workspace to reconfigure the redundant elbow posture and verify that fingertip drift stays essentially zero.",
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
        prompt: "Steer the redundant arm's internal elbow posture substantially across the workspace while keeping the end-effector pinned.",
        hint: "Grab the purple Posture Bias handle and drag it well away from its starting location while watching ||J q̇_null|| remain near zero.",
        check: (sim) => Math.hypot(sim.postureX - 0.26, sim.postureY - 0.36) >= 0.12,
        progressText: (sim) => {
          const dispCm = Math.hypot(sim.postureX - 0.26, sim.postureY - 0.36) * 100;
          return `Posture shift = ${dispCm.toFixed(1)} cm · ||J q̇_null|| = ${sim.lastNullEeResidual.toExponential(1)} m/s`;
        },
        insight:
          "Because (I − J⁺J) projects orthogonally onto the kernel of J, secondary posture tasks create zero end-effector velocity."
      },
      whyExplanation:
        "You just exploited kinematic redundancy via task-prioritized null-space projection. Because $J(I_3 - J^+ J) = J - (J J^+)J = 0$, every component of your posture command survived only along joint directions that cancel out at the fingertip. Industrial 7-DOF arms and humanoid robots use this exact projection to dodge nearby obstacles, stay clear of joint stops, and keep camera views unobstructed without disturbing a delicate grasp.",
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
      title: "Why Computed-Torque Control Cancels Gravity and Coupling",
      question:
        "A manipulator controller applies exact computed-torque feedforward $\\tau = M(q)(\\ddot{q}_d + K_d \\dot{e} + K_p e) + C(q,\\dot{q})\\dot{q} + g(q)$ to the Euler-Lagrange plant $M(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau$. What closed-loop error equation results?",
      options: [
        "Nonlinear downward sag proportional to payload mass.",
        "Decoupled linear error dynamics $\\ddot{e} + K_d \\dot{e} + K_p e = 0$ that track cleanly without excessive feedback gains.",
        "Unbounded oscillation whenever the elbow bends past `90°`.",
        "Zero torque demand on every motor while lifting heavy vertical loads."
      ],
      correctIndex: 1,
      hint: "Substitute the computed-torque law into the Euler-Lagrange equation and cancel matching $g(q)$ and $C\\dot{q}$ terms.",
      explanation:
        "Exact cancellation removes gravity sag, Coriolis whip, and cross-joint inertia coupling, leaving $M(q)(\\ddot{e} + K_d \\dot{e} + K_p e) = 0$; since $M(q)$ is positive-definite, every joint obeys crisp decoupled linear tracking.",
      presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab54-q2",
      kicker: "Concept Check",
      title: "Yoshikawa Manipulability Index at Full Extension",
      question:
        "What happens to Yoshikawa's manipulability index $w = \\sqrt{\\det(JJ^\\top)} = \\sigma_1 \\sigma_2$ as a two-link planar arm stretches completely straight ($q_2 = 0$)?",
      options: [
        "It reaches its global maximum because lever arms are longest.",
        "It equals `1.0` regardless of link lengths or joint angles.",
        "It collapses to zero because $\\sigma_2 \\to 0$, reflecting complete loss of radial tip velocity.",
        "It turns negative and reverses the sign of motor torques."
      ],
      correctIndex: 2,
      hint: "Compute the area of the dashed blue velocity ellipse as it flattens into a thin tangential line.",
      explanation:
        "At full extension $q_2 = 0$, the two columns of $J(q)$ become collinear, dropping Jacobian rank from `2` to `1` and forcing $\\sigma_2 = 0$ and $w = \\sigma_1 \\sigma_2 = 0$.",
      presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm", "ellipsoid"],
      camera: { scale: 1.15, nx: 0.54, ny: 0.48 }
    },
    {
      id: "lab54-q3",
      kicker: "Concept Check",
      title: "Upper Bound on Damped Least-Squares IK Steps",
      question:
        "How does Damped Least-Squares (DLS) inverse kinematics prevent explosive $1/\\sigma_i$ velocity commands near a straight-arm singularity?",
      options: [
        "It zeroes out the target error vector $e$ whenever $\\sigma_i < 1$.",
        "It multiplies singular values by $\\lambda^2$ to amplify joint motion across singularities.",
        "It hard-locks the elbow angle at $q_2 = 90^\\circ$ whenever the target moves outward.",
        "It replaces $1/\\sigma_i$ with the smooth filter $\\sigma_i / (\\sigma_i^2 + \\lambda^2)$, capping step norm by $\\|\\Delta q_{\\text{dls}}\\| \\le \\|e\\|/(2\\lambda)$ even at $\\sigma_i = 0$."
      ],
      correctIndex: 3,
      hint: "Evaluate the maximum of $f(\\sigma) = \\sigma / (\\sigma^2 + \\lambda^2)$ for $\\sigma \\ge 0$ and check its limit as $\\sigma \\to 0$.",
      explanation:
        "Since $\\sigma^2 + \\lambda^2 \\ge 2\\sigma\\lambda$, the damped filter $\\sigma/(\\sigma^2 + \\lambda^2)$ never exceeds $1/(2\\lambda)$ and smoothly vanishes as $\\sigma \\to 0$, removing division-by-zero spikes completely.",
      presetPatch: { mode: "ik", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm", "ellipsoid", "ik"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.5 }
    },
    {
      id: "lab54-q4",
      kicker: "Concept Check",
      title: "Effect of Orthogonal Null-Space Projection",
      question:
        "A three-link redundant planar arm holds its fingertip stationary on a work surface while executing a secondary posture command $(I_3 - J^+ J)\\dot{q}_0$. What end-effector velocity does that secondary term create?",
      options: [
        "Identically zero end-effector velocity, because $J(I_3 - J^+ J)\\dot{q}_0 = 0$.",
        "Maximum radial velocity straight along the outstretched arm.",
        "Twice the primary task tracking velocity $J\\dot{q}$.",
        "Steady rotational drift around the base shoulder joint."
      ],
      correctIndex: 0,
      hint: "Multiply the projected joint velocity on the left by $J$ and use the pseudoinverse identity $J J^+ J = J$.",
      explanation:
        "Multiplying on the left by $J$ yields $J(I_3 - J^+ J)\\dot{q}_0 = (J - J J^+ J)\\dot{q}_0 = 0$, proving that null-space self-motion reconfigures the elbow without disturbing the pinned tip.",
      presetPatch: { mode: "nullspace", dampingLambda: 0.05, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: true },
      visibleLayers: ["arm", "ellipsoid", "ik", "nullspace"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab54-q5",
      kicker: "Concept Check",
      title: "Why Off-Diagonal Inertia M12 Matters",
      question:
        "What real physical coupling is encoded by the off-diagonal inertia entry $M_{12}(q)$ inside a two-link manipulator's mass matrix $M(q)$?",
      options: [
        "Aerodynamic air drag acting only on the distal fingertip.",
        "Cross-joint inertial coupling: accelerating the elbow exerts a reaction torque back on the shoulder joint (and vice versa).",
        "Static Coulomb friction between a peg and a chamfered socket.",
        "The Levenberg-Marquardt damping parameter $\\lambda$ used in inverse kinematics."
      ],
      correctIndex: 1,
      hint: "Expand the first row of $M(q)\\ddot{q} = [M_{11}\\ddot{q}_1 + M_{12}\\ddot{q}_2;\\; M_{12}\\ddot{q}_1 + M_{22}\\ddot{q}_2]$.",
      explanation:
        "Because accelerating link 2 swings its center of mass around the shoulder pivot, $M_{12}(q)$ couples $\\ddot{q}_2$ directly into shoulder torque $\\tau_1$. Omitting $M_{12}$ induces cross-joint oscillation during rapid maneuvers.",
      presetPatch: { mode: "dynamics", dampingLambda: 0.08, kp: 64, useGravityComp: true, useCoriolisComp: true, useOffDiagM12: false },
      visibleLayers: ["arm"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-54-intro-1",
      slideId: "intro-1-arm-forces",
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
