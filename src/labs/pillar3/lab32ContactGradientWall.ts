import React from "react";
import {
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  PALETTE
} from "../../components/canvasPrimitives";
import {
  BOUNCE_LAUNCH_ORIGIN,
  computeBounceGradient,
  runBounceDescent,
  sampleBounceLandscape,
  simulateBounce,
  type BounceEstimatorKind,
  type BounceHitMode,
  type BounceParams
} from "../../sim/contactCrash";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const h = React.createElement;

export interface Lab32Sim {
  thetaDeg: number;
  ledgeX: number;
  ledgeY: number;
  ledgeW: number;
  targetX: number;
  animPhase: number;
  lastShowObjective: boolean;
}

function toBounceParams(sim: Lab32Sim, params: LabParams): BounceParams {
  return {
    thetaDeg: sim.thetaDeg,
    v0: Number(params.v0 ?? 8.6),
    ledgeX: sim.ledgeX,
    ledgeY: sim.ledgeY,
    ledgeW: sim.ledgeW,
    targetX: sim.targetX,
    kPen: Number(params.kPen ?? 140),
    smoothSigmaDeg: Number(params.smoothSigma ?? 2.5)
  };
}

function formatHitMode(m: BounceHitMode): string {
  return m === "wall" ? "Wall" : m === "ledge-top" ? "Ledge Top" : "Clear Floor";
}

function getLayout(safe: SafeRect, showObjective = true) {
  const layout = computeResponsiveTwoPanels(safe, true, showObjective, {
    pad: 14,
    gap: 10,
    leftFrac: 0.54,
    topFrac: 0.52,
    minSideBySideW: 540
  });
  return {
    left: layout.left,
    right: layout.right,
    stacked: layout.stacked
  };
}

function arenaMapper(inner: SafeRect) {
  const xMin = 0;
  const xMax = 8.4;
  const yMin = -0.35;
  const yMax = 4.2;
  const toPx = (wx: number, wy: number): [number, number] => [
    inner.x + ((wx - xMin) / (xMax - xMin)) * inner.w,
    inner.y + inner.h - ((wy - yMin) / (yMax - yMin)) * inner.h
  ];
  const toWorld = (px: number, py: number): [number, number] => [
    xMin + ((px - inner.x) / Math.max(1, inner.w)) * (xMax - xMin),
    yMin + ((inner.y + inner.h - py) / Math.max(1, inner.h)) * (yMax - yMin)
  ];
  return { toPx, toWorld, xMin, xMax, yMin, yMax };
}

const ESTIMATOR_COLOR: Record<BounceEstimatorKind, string> = {
  hard: PALETTE.red,
  penalty: PALETTE.blue,
  smooth: PALETTE.green,
  implicit: PALETTE.purple
};

const Lab32Inspector: React.FC<LabInspectorProps<Lab32Sim>> = ({ sim, params, bump }) => {
  const est = String(params.estimator ?? "smooth") as BounceEstimatorKind;
  const bp = toBounceParams(sim, params);

  const hardHist = runBounceDescent(bp, "hard", 10, 0.75);
  const activeHist = runBounceDescent(bp, est, 10, 0.75);

  const all4: { key: BounceEstimatorKind; label: string; grad: number }[] = (
    ["hard", "penalty", "smooth", "implicit"] as BounceEstimatorKind[]
  ).map((k) => ({
    key: k,
    label: k === "hard" ? "Hard AD" : k === "penalty" ? "Penalty" : k === "smooth" ? "Smooth" : "Implicit",
    grad: computeBounceGradient(bp, k).grad
  }));

  const maxLoss = 25;
  const W = 276;
  const H = 112;
  const px0 = 28;
  const py0 = H - 20;
  const pw = W - 40;
  const ph = H - 38;

  const toPath = (hist: { iter: number; loss: number }[]) =>
    hist
      .map((s, i) => {
        const x = px0 + (s.iter / Math.max(1, hist.length - 1)) * pw;
        const y = py0 - clamp(s.loss / maxLoss, 0, 1) * ph;
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");

  const maxGrad = 25;

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    h(
      "svg",
      { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto", display: "block" } },
      h(
        "defs",
        null,
        h(
          "clipPath",
          { id: "lab32-loss-clip" },
          h("rect", { x: px0, y: 18, width: pw, height: ph })
        )
      ),
      h("rect", {
        x: 1,
        y: 1,
        width: W - 2,
        height: H - 2,
        rx: 8,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h(
        "text",
        { x: 10, y: 14, fontSize: 9.5, fontWeight: 700, fill: PALETTE.ink },
        "SysID Descent: J(θ_k) vs Step k"
      ),
      h("line", { x1: px0, y1: py0, x2: px0 + pw, y2: py0, stroke: PALETTE.line }),
      h("line", { x1: px0, y1: 18, x2: px0, y2: py0, stroke: PALETTE.line }),
      h(
        "text",
        {
          x: px0 - 4,
          y: 22,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "25"
      ),
      h(
        "text",
        {
          x: px0 - 4,
          y: 18 + ph * 0.5 + 3,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "12.5"
      ),
      h(
        "text",
        {
          x: px0 - 4,
          y: py0 + 2,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "0"
      ),
      h(
        "g",
        { clipPath: "url(#lab32-loss-clip)" },
        h("path", {
          d: toPath(hardHist),
          fill: "none",
          stroke: PALETTE.red,
          strokeWidth: 1.5,
          strokeDasharray: "4 2"
        }),
        h("path", {
          d: toPath(activeHist),
          fill: "none",
          stroke: ESTIMATOR_COLOR[est],
          strokeWidth: 2.2
        })
      ),
      h(
        "text",
        { x: W - 10, y: 14, textAnchor: "end", fontSize: 8.5, fill: PALETTE.red },
        "dashed: Hard AD"
      )
    ),
    h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 4 } },
      h(
        "div",
        { style: { fontSize: 10.5, fontWeight: 600, color: PALETTE.sub } },
        "Estimator |dJ/dθ| at current angle"
      ),
      ...all4.map((item) => {
        const mag = Math.abs(item.grad);
        const pct = mag <= 1e-6 ? 0 : clamp((Math.min(25, mag) / maxGrad) * 100, 0, 100);
        return h(
          "div",
          {
            key: item.key,
            style: {
              display: "grid",
              gridTemplateColumns: "62px 1fr 48px",
              alignItems: "center",
              gap: 6,
              fontSize: 10.5
            }
          },
          h(
            "span",
            {
              style: {
                fontWeight: item.key === est ? 700 : 500,
                color: item.key === est ? ESTIMATOR_COLOR[item.key] : PALETTE.sub
              }
            },
            item.label
          ),
          h(
            "div",
            {
              style: {
                height: 6,
                background: PALETTE.soft,
                borderRadius: 99,
                overflow: "hidden"
              }
            },
            h("div", {
              style: {
                width: `${pct}%`,
                height: "100%",
                background: ESTIMATOR_COLOR[item.key]
              }
            })
          ),
          h(
            "span",
            {
              style: {
                textAlign: "right",
                fontFamily: "ui-monospace, monospace",
                fontSize: 10,
                color: PALETTE.ink
              }
            },
            mag > 99 ? ">99" : mag.toFixed(2)
          )
        );
      }),
      h(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "62px 1fr 48px",
            alignItems: "center",
            gap: 6,
            fontSize: 8.5,
            fontFamily: "ui-monospace, monospace",
            color: PALETTE.sub
          }
        },
        h("span", null),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", null, "0"),
          h("span", null, "12.5"),
          h("span", null, "25")
        ),
        h("span", null)
      )
    ),
    h(
      "button",
      {
        type: "button",
        className: "pe-ghost-btn",
        onClick: () => {
          const g = computeBounceGradient(bp, est);
          const step = clamp(-0.85 * g.grad, -4.5, 4.5);
          sim.thetaDeg = clamp(sim.thetaDeg + step, 14, 76);
          bump?.();
        }
      },
      `Take 1 ${est.toUpperCase()} GD Step`
    )
  );
};

export const lab32ContactGradientWall: LabDefinition<Lab32Sim> = {
  slug: "contact-gradient-wall",
  code: "3.2",
  pillarId: "pillar3",
  title: "The Discontinuous Contact Gradient Wall",
  shortTitle: "Contact Gradients",
  subtitle:
    "Why naive hard-contact autodiff (wp.Tape) stalls or explodes at grazing bounces, and how smoothing & implicit KKT restore descent.",
  tags: ["Physics Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "bounce",
  controlsSummary:
    "Drag Launch Aim θ, Ledge Corner obstacle, and Target Flag directly on the Bounce Arena.",
  landmarkPapers: ["warp2022", "todorov2012mujoco", "hu2020difftaichi", "acary2008"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-robotics-hook",
      kicker: "Robot Throwing & SysID",
      title: "Why Gradient Optimizers Hit a Wall at Grazing Collisions",
      body: "Suppose a robot arm learns to toss a ball onto the orange target flag behind a stepped ledge, or runs **System Identification (SysID)** (tuning mass, speed, or friction from observed bounces) using gradient descent (`θ_{k+1} = θ_k - α · dJ/dθ`). On screen, the ball arcs toward the ledge while dashed ghost paths sample slightly higher angles. Near the sharp corner, a tiny change in launch angle `θ` triggers a **real physical jump** from bouncing backward off the vertical wall to skimming onto the top deck.",
      callout: "The ball bounces backward off the ledge face while dashed perturbed paths peek over the corner.",
      presetPatch: {
        estimator: "smooth",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.44, ny: 0.56 }
    },
    {
      id: "intro-2-tape-ad",
      kicker: "Autodiff Mechanics",
      title: "How Pathwise Autodiff (wp.Tape) Records Only One Branch",
      body: "Differentiable physics engines such as NVIDIA Warp record every executed math operation onto a computation tape (`wp.Tape`) during the forward simulation, then run the chain rule backward. When a collision branch reads `if gap <= 0: bounce_wall() else: fly_over()`, the tape differentiates **only the branch that actually ran**. If the ball hits the wall by 1 millimeter, the recorded tape has zero gradient information from the missed ledge top above it.",
      callout: "Pathwise autodiff differentiates strictly inside the active collision branch and stays blind to nearby missed surfaces.",
      presetPatch: {
        estimator: "hard",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.1, nx: 0.48, ny: 0.52 }
    },
    {
      id: "intro-3-cliff-guide",
      kicker: "Visual Guide",
      title: "Reading the Loss Curve and the Red Contact Cliff",
      body: "On the right, the plot charts landing-error loss `J(θ) = (x_land - x_target)²` across launch angles `θ`. The red dashed line marks the **Contact Cliff** `θ_c`, where the contact mode flips (`1{g ≤ 0}` jumps discontinuously, giving a formal **Dirac delta `δ`** spike only on that exact measure-zero ray). Left of `θ_c`, aiming slightly higher hits higher up the wall or rebounds slightly shorter, so Hard AD slopes point flat or wrong-way deeper into the wall.",
      callout: "Crossing grazing ray θ_c flips the active face and jumps x_land by meters; left of θ_c, Hard AD sees a deceptive local slope.",
      presetPatch: {
        estimator: "hard",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena", "objective"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-penalty-smooth",
      kicker: "Bridging Cliffs",
      title: "Penalty Springs vs Randomized Gaussian Smoothing",
      body: "How do solvers get usable slopes across corners? **Penalty softening** replaces hard walls with a spring `F = max(0, -k_pen · g)` (`k_pen` = spring stiffness): soft springs round the cliff yet make bounces mushy, while cranking `k_pen` high brings the sharp cliff right back. **Randomized Gaussian smoothing** samples perturbed angles `θ + δ` (`δ ~ N(0, σ²)`) and computes the Stein average `𝔼[δ · J(θ + δ)] / σ²`: positive nudges `δ` that hop the corner and lower `J` pull the average angle rightward.",
      callout: "Penalty springs trade rigid sharpness for soft mush; Gaussian smoothing averages jittered rollouts to see over the ledge.",
      presetPatch: {
        estimator: "smooth",
        kPen: 90,
        smoothSigma: 3.4,
        v0: 8.6
      },
      visibleLayers: ["arena", "objective"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.02, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-kkt",
      kicker: "Equilibrium Sensitivity",
      title: "Implicit KKT Sensitivity & Continuous Time-of-Impact",
      body: "Near the target, blurring `J(θ)` with wide noise `σ` hides the exact minimum. **Implicit KKT** (Karush-Kuhn-Tucker) differentiation solves the rigid contact equilibrium `R(u, θ) = 0` (where `u` is the velocity and contact-impulse state) and applies the chain rule `∂R/∂u · ∂u/∂θ + ∂R/∂θ = 0` directly: `∂u/∂θ = -(∂R/∂u)⁻¹ (∂R/∂θ)`. Paired with continuous time-of-impact (`TOI`) event interpolation (as in `DiffTaichi`), this gives crisp rigid gradients once across the cliff.",
      callout: "Use smoothing to cross macro cliffs globally, then switch to implicit KKT sensitivity for sharp non-penetrating convergence.",
      presetPatch: {
        estimator: "implicit",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena", "objective"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.52, ny: 0.5 }
    }
  ],
  defaultParams: {
    estimator: "smooth",
    kPen: 140,
    smoothSigma: 2.5,
    v0: 8.6
  },
  controls: [
    {
      kind: "segment",
      key: "estimator",
      label: "Gradient Estimator",
      options: [
        { value: "hard", label: "Hard AD" },
        { value: "penalty", label: "Penalty" },
        { value: "smooth", label: "Smooth" },
        { value: "implicit", label: "Implicit KKT" }
      ]
    },
    {
      kind: "slider",
      key: "kPen",
      label: "Penalty Stiffness k_pen",
      min: 40,
      max: 400,
      step: 10,
      unit: "N/m",
      visibleWhen: (p) => String(p.estimator ?? "smooth") === "penalty"
    },
    {
      kind: "slider",
      key: "smoothSigma",
      label: "Gaussian Smoothing σ",
      min: 0.8,
      max: 6.0,
      step: 0.2,
      unit: "°",
      visibleWhen: (p) => String(p.estimator ?? "smooth") === "smooth"
    },
    {
      kind: "slider",
      key: "v0",
      label: "Launch Speed v₀",
      min: 6.5,
      max: 11.0,
      step: 0.1,
      unit: "m/s"
    }
  ],
  presets: [
    {
      id: "wall-trap",
      label: "Wall-Trap Deadzone (Hard AD)",
      description: "Ball bounces off vertical ledge face; Hard AD sees zero path across cliff.",
      params: { estimator: "hard", v0: 8.6 }
    },
    {
      id: "smooth-bridge",
      label: "Randomized Smoothing Bridge",
      description: "Gaussian perturbations sample across the grazing corner to pull θ up.",
      params: { estimator: "smooth", smoothSigma: 2.8, v0: 8.6 }
    },
    {
      id: "penalty-soft",
      label: "Compliant Penalty Softening",
      description: "Soft spring-damper contact rounds the cliff at the cost of mushy bounce.",
      params: { estimator: "penalty", kPen: 90, v0: 8.6 }
    },
    {
      id: "implicit-kkt",
      label: "Implicit KKT Sensitivity",
      description: "Active-set complementarity Jacobian -(∂R/∂u)⁻¹(∂R/∂θ) across 0 ≤ λ_n ⊥ g ≥ 0.",
      params: { estimator: "implicit", v0: 8.6 }
    }
  ],
  initSim: (params) => {
    const sim: Lab32Sim = {
      thetaDeg: 22.5,
      ledgeX: 2.6,
      ledgeY: 1.25,
      ledgeW: 1.0,
      targetX: 5.5,
      animPhase: 0,
      lastShowObjective: true
    };
    lab32ContactGradientWall.resetSim!(sim, params);
    return sim;
  },
  resetSim: (sim, params) => {
    sim.ledgeX = 2.6;
    sim.ledgeY = 1.25;
    sim.ledgeW = 1.0;
    sim.targetX = 5.5;
    sim.thetaDeg =
      params.estimator === "hard"
        ? 21.0
        : params.estimator === "implicit"
        ? 31.0
        : 22.5;
    sim.animPhase = 0;
  },
  stepSim: (sim, dt) => {
    if (dt <= 0) return;
    sim.animPhase = (sim.animPhase + dt * 0.55) % 1;
  },
  getHud: (sim, params) => {
    const est = String(params.estimator ?? "smooth") as BounceEstimatorKind;
    const bp = toBounceParams(sim, params);
    const res = computeBounceGradient(bp, est);
    return [
      { label: "Launch θ", value: sim.thetaDeg.toFixed(1), unit: "°", tone: "blue" },
      { label: "Landing x", value: res.xLand.toFixed(2), unit: "m", tone: "ink" },
      { label: "Loss J(θ)", value: res.loss.toFixed(2), tone: res.loss > 4 ? "red" : "green" },
      {
        label: "dJ / dθ",
        value: Math.abs(res.grad) > 99 ? ">99" : res.grad.toFixed(2),
        tone:
          est === "hard" && Math.abs(res.grad) < 0.08
            ? "red"
            : est === "smooth"
            ? "green"
            : "purple"
      },
      { label: "Contact Mode", value: formatHitMode(res.hitMode), tone: "orange" }
    ];
  },
  getHandles: (safe, state) => {
    const showObjective = hasLayer(state, "objective");
    state.sim.lastShowObjective = showObjective;
    const lay = getLayout(safe, showObjective);
    const headerH = lay.left.h < 148 ? 22 : lay.left.w < 460 ? 32 : 34;
    const leftInner: SafeRect = {
      x: lay.left.x + 12,
      y: lay.left.y + headerH,
      w: Math.max(40, lay.left.w - 24),
      h: Math.max(40, lay.left.h - headerH - 12),
      cx: lay.left.x + lay.left.w * 0.5,
      cy: lay.left.y + headerH + (lay.left.h - headerH - 12) * 0.5,
      fullW: lay.left.w,
      fullH: lay.left.h
    };
    const map = arenaMapper(leftInner);
    const rad = (state.sim.thetaDeg * Math.PI) / 180;
    const aimLen = 1.25;
    const [ax, ay] = map.toPx(
      BOUNCE_LAUNCH_ORIGIN.x + aimLen * Math.cos(rad),
      BOUNCE_LAUNCH_ORIGIN.y + aimLen * Math.sin(rad)
    );
    const [lx, ly] = map.toPx(state.sim.ledgeX, state.sim.ledgeY);
    const [tx, ty] = map.toPx(state.sim.targetX, 0);

    const allHandles: DragHandle[] = [
      {
        id: "aim_theta",
        x: clamp(ax, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(ay, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8,
        label: `θ=${state.sim.thetaDeg.toFixed(1)}°`
      },
      {
        id: "ledge_corner",
        x: clamp(lx, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(ly, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8,
        label: "Ledge Corner"
      },
      {
        id: "target_flag",
        x: clamp(tx, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(ty, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8,
        label: `Target ${state.sim.targetX.toFixed(1)}m`
      }
    ];
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const lay = getLayout(ctx.safe, sim.lastShowObjective);
    const headerH = lay.left.h < 148 ? 22 : lay.left.w < 460 ? 32 : 34;
    const leftInner: SafeRect = {
      x: lay.left.x + 12,
      y: lay.left.y + headerH,
      w: Math.max(40, lay.left.w - 24),
      h: Math.max(40, lay.left.h - headerH - 12),
      cx: lay.left.x + lay.left.w * 0.5,
      cy: lay.left.y + headerH + (lay.left.h - headerH - 12) * 0.5,
      fullW: lay.left.w,
      fullH: lay.left.h
    };
    const map = arenaMapper(leftInner);
    const [wx, wy] = map.toWorld(ctx.x, ctx.y);

    if (handleId === "aim_theta") {
      const dx = Math.max(0.05, wx - BOUNCE_LAUNCH_ORIGIN.x);
      const dy = wy - BOUNCE_LAUNCH_ORIGIN.y;
      const deg = (Math.atan2(dy, dx) * 180) / Math.PI;
      sim.thetaDeg = clamp(deg, 14, 76);
    } else if (handleId === "ledge_corner") {
      sim.ledgeX = clamp(wx, 1.5, 4.6);
      sim.ledgeY = clamp(wy, 0.4, 2.2);
    } else if (handleId === "target_flag") {
      sim.targetX = clamp(wx, 1.2, 7.8);
    }
  },
  draw: (ctx, safe, state) => {
    const showObjective = hasLayer(state, "objective");
    state.sim.lastShowObjective = showObjective;
    const lay = getLayout(safe, showObjective);
    const est = String(state.params.estimator ?? "smooth") as BounceEstimatorKind;
    const estColor = ESTIMATOR_COLOR[est];
    const bp = toBounceParams(state.sim, state.params);
    const gradRes = computeBounceGradient(bp, est);

    // 1. Left Panel: Bounce Arena
    const arenaInner = drawPanelFrame(
      ctx,
      lay.left.x,
      lay.left.y,
      lay.left.w,
      lay.left.h,
      "2D Contact Bounce Arena",
      `Mode: ${formatHitMode(gradRes.hitMode)} · x_land = ${gradRes.xLand.toFixed(2)} m`,
      estColor
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(arenaInner.x, arenaInner.y, arenaInner.w, arenaInner.h);
    ctx.clip();

    const map = arenaMapper(arenaInner);
    const [flX0, flY0] = map.toPx(map.xMin, 0);
    const [flX1] = map.toPx(map.xMax, 0);

    // Floor slab
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(arenaInner.x, flY0, arenaInner.w, arenaInner.y + arenaInner.h - flY0);
    ctx.beginPath();
    ctx.moveTo(flX0, flY0);
    ctx.lineTo(flX1, flY0);
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Raised Ledge obstacle
    const [lgX0, lgTopY] = map.toPx(state.sim.ledgeX, state.sim.ledgeY);
    const [lgX1] = map.toPx(state.sim.ledgeX + state.sim.ledgeW, 0);
    drawRoundedBox(ctx, lgX0, lgTopY, lgX1 - lgX0, flY0 - lgTopY, 3, {
      fill: "#e2e8f0",
      stroke: PALETTE.slate,
      lineWidth: 1.8
    });

    // Ghost trajectories for smoothing / penalty / implicit samples
    if (gradRes.ghostThetas.length > 0) {
      ctx.save();
      ctx.strokeStyle = estColor;
      ctx.globalAlpha = 0.24;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      for (const gt of gradRes.ghostThetas) {
        const gTrace = simulateBounce({ ...bp, thetaDeg: gt }, est === "penalty", true);
        if (gTrace.points.length > 1) {
          ctx.beginPath();
          gTrace.points.forEach((pt, idx) => {
            const [px, py] = map.toPx(pt.x, pt.y);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Active main trajectory
    const trace = simulateBounce(bp, est === "penalty", true);
    if (trace.points.length > 1) {
      ctx.beginPath();
      trace.points.forEach((pt, idx) => {
        const [px, py] = map.toPx(pt.x, pt.y);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = estColor;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Animated projectile ball along trace
      const ballIdx = Math.min(
        trace.points.length - 1,
        Math.floor(state.sim.animPhase * (trace.points.length - 1))
      );
      const bPt = trace.points[ballIdx];
      const [bx, by] = map.toPx(bPt.x, bPt.y);
      ctx.beginPath();
      ctx.arc(bx, by, 6, 0, Math.PI * 2);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.strokeStyle = estColor;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    // Launcher pivot & aim ray
    const [ox, oy] = map.toPx(BOUNCE_LAUNCH_ORIGIN.x, BOUNCE_LAUNCH_ORIGIN.y);
    const rad = (state.sim.thetaDeg * Math.PI) / 180;
    const [ax, ay] = map.toPx(
      BOUNCE_LAUNCH_ORIGIN.x + 1.25 * Math.cos(rad),
      BOUNCE_LAUNCH_ORIGIN.y + 1.25 * Math.sin(rad)
    );
    drawArrow(ctx, ox, oy, ax, ay, { color: PALETTE.ink, lineWidth: 2 });
    ctx.beginPath();
    ctx.arc(ox, oy, 5, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.ink;
    ctx.fill();

    // Target flag + landing marker + error span
    const [tx, ty] = map.toPx(state.sim.targetX, 0);
    const [lx, ly] = map.toPx(trace.xLand, 0);
    ctx.strokeStyle = PALETTE.orange;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx, ty - 28);
    ctx.stroke();
    ctx.fillStyle = PALETTE.orange;
    ctx.beginPath();
    ctx.moveTo(tx, ty - 28);
    ctx.lineTo(tx + 14, ty - 22);
    ctx.lineTo(tx, ty - 16);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.arc(lx, ly, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = estColor;
    ctx.fill();

    if (Math.abs(lx - tx) > 8) {
      ctx.save();
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(lx, flY0 + 10);
      ctx.lineTo(tx, flY0 + 10);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();

    // 2. Right Panel: Objective Curve J(θ)
    if (showObjective) {
      const estTitle =
        est === "hard"
          ? "Hard AD"
          : est === "penalty"
          ? "Penalty"
          : est === "smooth"
          ? "Smooth"
          : "Implicit KKT";
      const objInner = drawPanelFrame(
        ctx,
        lay.right.x,
        lay.right.y,
        lay.right.w,
        lay.right.h,
        "Objective J(θ) = (x_land - target)²",
        estTitle,
        estColor
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(objInner.x, objInner.y, objInner.w, objInner.h);
      ctx.clip();

      const hardCurve = sampleBounceLandscape(bp, 120, false);
      const softCurve =
        est === "penalty" ? sampleBounceLandscape(bp, 120, true) : null;

      const maxJ = 30;

      // Legend pills tucked cleanly along the top safe row
      const legendPills: { text: string; color: string; border: string }[] = [
        { text: "Hard J(θ)", color: PALETTE.slate, border: PALETTE.line },
        ...(est === "penalty"
          ? [{ text: "Penalty", color: PALETTE.blue, border: PALETTE.blue }]
          : est === "smooth"
          ? [{ text: "Smooth J_σ", color: PALETTE.green, border: PALETTE.green }]
          : est === "implicit"
          ? [{ text: "Implicit KKT", color: PALETTE.purple, border: PALETTE.purple }]
          : []),
        { text: `θ = ${state.sim.thetaDeg.toFixed(1)}°`, color: PALETTE.ink, border: PALETTE.line }
      ];
      const legendH = drawPillRow(ctx, legendPills, objInner.x + 6, objInner.y + 10, objInner.w - 12, {
        align: "right",
        rowH: 19
      });

      const plotL = objInner.x + 30;
      const plotR = objInner.x + objInner.w - 12;
      const plotT = objInner.y + Math.max(26, legendH + 10);
      const plotB = objInner.y + objInner.h - 22;
      const toPlot = (thetaDeg: number, loss: number): [number, number] => [
        plotL + ((thetaDeg - 14) / (76 - 14)) * Math.max(10, plotR - plotL),
        plotB - clamp(loss / maxJ, 0, 1) * Math.max(10, plotB - plotT)
      ];

      // Grid axes & numeric ticks
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotL, plotB);
      ctx.lineTo(plotR, plotB);
      ctx.moveTo(plotL, plotT);
      ctx.lineTo(plotL, plotB);
      ctx.stroke();

      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(maxJ.toFixed(0), plotL - 4, plotT + 4);
      ctx.fillText((maxJ * 0.5).toFixed(0), plotL - 4, (plotT + plotB) * 0.5);
      ctx.fillText("0", plotL - 4, plotB);

      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      ctx.fillText("14°", plotL, plotB + 4);
      ctx.textAlign = "center";
      ctx.fillText("45°", (plotL + plotR) * 0.5, plotB + 4);
      ctx.textAlign = "right";
      ctx.fillText("76°", plotR, plotB + 4);

      // Plot hard-contact curve and detect cliffs
      let cliffTheta = 0;
      let maxJump = 0;

      ctx.beginPath();
      hardCurve.forEach((pt, idx) => {
        const [px, py] = toPlot(pt.thetaDeg, pt.loss);
        if (idx === 0) ctx.moveTo(px, py);
        else {
          const dJ = Math.abs(pt.loss - hardCurve[idx - 1].loss);
          if (dJ > maxJump) {
            maxJump = dJ;
            cliffTheta = 0.5 * (pt.thetaDeg + hardCurve[idx - 1].thetaDeg);
          }
          ctx.lineTo(px, py);
        }
      });
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      // Soft / Smoothed curve overlay
      if (softCurve) {
        ctx.beginPath();
        softCurve.forEach((pt, idx) => {
          const [px, py] = toPlot(pt.thetaDeg, pt.loss);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2;
        ctx.stroke();
      } else if (est === "smooth") {
        ctx.beginPath();
        hardCurve.forEach((pt, idx) => {
          const sm = computeBounceGradient({ ...bp, thetaDeg: pt.thetaDeg }, "smooth");
          const [px, py] = toPlot(pt.thetaDeg, sm.loss);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Highlight grazing cliff discontinuity
      if (maxJump > 1.5) {
        const [cxCliff] = toPlot(cliffTheta, 0);
        ctx.save();
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(cxCliff, plotT);
        ctx.lineTo(cxCliff, plotB);
        ctx.stroke();
        ctx.restore();
        drawPillLabel(
          ctx,
          "Contact Cliff θ_c",
          clamp(cxCliff, plotL + 52, plotR - 52),
          plotT + 10,
          { color: PALETTE.red, border: PALETTE.red, bounds: objInner }
        );
      }

      // Current θ dot + gradient descent arrow
      const [curX, curY] = toPlot(state.sim.thetaDeg, gradRes.loss);
      ctx.beginPath();
      ctx.arc(curX, curY, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = estColor;
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Tangent descent arrow (-grad along θ)
      const dirPx = clamp(-gradRes.grad * 5.5, -52, 52);
      if (Math.abs(dirPx) > 4) {
        drawArrow(ctx, curX, curY, clamp(curX + dirPx, plotL, plotR), curY, {
          color: estColor,
          lineWidth: 2.2
        });
      } else {
        const stallY = Math.min(plotB - 12, maxJump > 1.5 ? plotT + 33 : plotT + 14);
        drawPillLabel(ctx, "Grad ≈ 0 (Stalled!)", plotL + 6, stallY, {
          align: "left",
          color: PALETTE.red,
          border: PALETTE.red,
          bounds: { x: plotL, y: plotT, w: Math.max(80, plotR - plotL), h: Math.max(24, plotB - plotT) }
        });
      }

      ctx.restore();
    }

    // Draw interactive handles on top
    const handles = lab32ContactGradientWall.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent:
          hd.id === "target_flag"
            ? PALETTE.orange
            : hd.id === "ledge_corner"
            ? PALETTE.slate
            : estColor,
        bounds: arenaInner
      });
    }
  },
  Inspector: Lab32Inspector,
  steps: [
    {
      id: "grazing-cliffs",
      title: "Grazing Bounces Create Cliffs",
      body: "Differentiable simulation asks a smooth question: if you nudge launch angle `θ` by a tiny amount, how smoothly does the landing position `x_land` shift? At a **grazing corner**, that **trajectory sensitivity** shatters. One fraction of a degree below the corner hits the vertical ledge wall and rebounds backward; one fraction above skips cleanly onto the top deck, jumping `x_land` by meters and carving a vertical **gradient cliff** into the objective. Drag the black **Launch Aim** arrow upward past the gray corner until the red arc lands on top.",
      tryPrompt:
        "Drag **Launch Aim** upward past the ledge corner until the ball skips onto the top face instead of bouncing back.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.4 },
      visibleControls: ["v0"],
      visibleLayers: ["arena"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 1, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Launch Aim above the grazing cliff so the ball clears the vertical wall face",
        check: (sim, params) => {
          const res = computeBounceGradient(toBounceParams(sim, params), "hard");
          return res.hitMode !== "wall" && sim.thetaDeg >= 26;
        },
        progressText: (sim, params) => {
          const res = computeBounceGradient(toBounceParams(sim, params), "hard");
          return `θ = ${sim.thetaDeg.toFixed(1)}° · Mode: ${formatHitMode(res.hitMode)} · x_land = ${res.xLand.toFixed(2)} m`;
        },
        insight:
          "Crossing the grazing ray angle switches the active contact mode discontinuously, jumping x_land by several meters."
      },
      takeaway:
        "Discrete active-set switching at grazing obstacle corners cuts vertical cliffs into physical simulation objectives.",
      whyExplanation:
        "Sweeping across the ledge corner showed that a fraction of a degree can switch which surface gets hit and shift the landing point by meters. In differentiable robotics and inverse design, these sudden contact-mode switches shatter smoothness and create blind spots for naive gradient optimizers.",
      camera: { scale: 1.12, nx: 0.44, ny: 0.54 },
      formalization: {
        label: "Formalize Grazing Mode-Switch Discontinuity",
        formula:
          "J(\\theta) = \\big(x_{\\text{land}}(\\theta) - x_{\\text{target}}\\big)^2, \\qquad \\Delta x_{\\text{land}}(\\theta_c^+) \\gg 0",
        note: "A vanishingly small angular change across the corner ray $\\theta_c$ toggles between wall reflection and ledge-top bounce, creating a jump discontinuity in $J(\\theta)$.",
        citations: ["warp2022"]
      }
    },
    {
      id: "why-hard-ad-stalls",
      title: "Why Hard Contact AD Stalls",
      bridgePages: [
        {
          id: "bridge-arena-to-loss",
          kicker: "Concept Bridge",
          title: "Opening the Landing-Error Objective Landscape J(θ)",
          body: "Step 1 showed the ball jumping meters across the ledge corner in physical space. Now the right panel opens the **landing-error landscape** `J(θ) = (x_land - x_target)²` across launch angles `14°..76°`. The red dashed line marks the **Contact Cliff** `θ_c`, and the **Grad ≈ 0 (Stalled!)** badge appears whenever the local slope `dJ/dθ` vanishes or points deeper into the wall.",
          callout: "Stuck left of Contact Cliff θ_c, Hard AD sees a near-flat or wrong-way slope and stalls against the wall.",
          presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "You just watched the landing spot jump meters across the ledge corner, and now the right-hand loss plot exposes what the optimizer sees. Pathwise **autodiff (AD)** differentiates strictly inside the specific collision branch recorded at your current angle (`if gap <= 0`), staying blind to missed surfaces just millimeters away. Stuck left of the red dashed **Contact Cliff `θ_c`**, the red dot hits a flat or wrong-way slope and triggers **Grad ≈ 0 (Stalled!)**.",
      tryPrompt:
        "Inspect the red **Contact Cliff θ_c** and stalled slope at θ = 21°, then answer the Concept Check.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "v0"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      microCheck: {
        question:
          "Why does exact reverse-mode AD (wp.Tape) fail to optimize launch angle across a grazing obstacle corner?",
        options: [
          "Autodiff ignores gravity during backward integration",
          "Recorded tape derivatives miss the knife-edge contact-switching boundary and stall or spike away from it",
          "Objective landscapes for quadratic losses have no curvature",
          "Explicit Euler cannot propagate gradients backwards"
        ],
        correctIndex: 1,
        hint: "Look at the Objective J(θ) curve on the right: Hard AD only sees the slope on its own side of the red dashed cliff.",
        explanation:
          "Exact pathwise AD differentiates only within a fixed contact mode (such as recorded Warp tapes). Across a grazing boundary, contact switches abruptly, leaving flat or wrong-way basins on one side and an infinite spike right on the knife-edge cliff."
      },
      takeaway:
        "Pathwise reverse-mode autodiff differentiates within one fixed collision sequence and cannot see across discrete contact cliffs.",
      whyExplanation:
        "Inspecting the objective curve proved why standard reverse-mode autodiff stalls: recorded computation tapes differentiate only the collisions that actually occurred, ignoring nearby impacts that barely missed. Without gradients across mode boundaries, gradient-based policy learning gets stuck pushing into the wall.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Pathwise AD vs Branch Indicator",
        formula:
          "\\frac{d}{d\\theta} \\mathbf{1}\\{g(\\theta) \\le 0\\} = -\\delta(g(\\theta))\\,\\frac{\\partial g}{\\partial \\theta}",
        note: "Recorded tapes like `wp.Tape` differentiate arithmetic kernels along the active branch only, missing contacts that almost occurred.",
        citations: ["warp2022", "todorov2012mujoco"]
      }
    },
    {
      id: "penalty-vs-smoothing",
      title: "Penalty Softening vs Randomized Smoothing",
      bridgePages: [
        {
          id: "bridge-ad-to-smoothing",
          kicker: "Concept Bridge",
          title: "Comparing Soft Penalty Springs Against Gaussian Smoothing",
          body: "Step 2 showed that exact reverse-mode AD gets trapped inside the current contact branch with zero awareness of the ledge top just millimeters away. Two ways bridge across `θ_c`: **Penalty softening** replaces the hard wall with a spring `F = max(0, -k_pen · g)` (softening the cliff at low `k_pen`, at the cost of mushy sinking), while **Randomized Gaussian smoothing** averages jittered ghost paths `θ + δ` (`𝔼[δ · J(θ + δ)] / σ²`) so upper trajectories pull the aim over the ledge.",
          callout: "Test Penalty (low k_pen) vs Smooth (ghost rollouts) to see how each carries gradients past the cliff.",
          presetPatch: { estimator: "smooth", kPen: 90, smoothSigma: 3.4, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Because exact autodiff stalls behind the cliff, we now compare **Penalty** softening against **Smooth** Gaussian perturbations. First switch to **Penalty** and notice how a soft spring (`k_pen = 90 N/m`) rounds the blue `J(θ)` curve while letting the ball sink softly into the wall. Then switch back to **Smooth** and raise spread `σ` so dashed green ghost arcs hop the corner and slope downhill.",
      tryPrompt:
        "First inspect **Penalty** at k_pen = 90 N/m to see mushy softening, then switch to **Smooth** and raise **σ ≥ 3.8°** (or steer **Launch Aim** onto the ledge).",
      presetPatch: { estimator: "smooth", kPen: 90, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "smoothSigma", "kPen"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Gaussian Smoothing σ ≥ 3.8° (or steer Launch Aim to Loss J < 4.0) to bridge the cliff",
        check: (sim, params) => {
          const estNow = String(params.estimator ?? "smooth") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return Number(params.smoothSigma ?? 2.5) >= 3.8 || res.loss < 4.0;
        },
        progressText: (sim, params) => {
          const sig = Number(params.smoothSigma ?? 2.5);
          const estNow = String(params.estimator ?? "smooth") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return `σ = ${sig.toFixed(1)}° / 3.8° · dJ/dθ = ${res.grad.toFixed(2)} · J = ${res.loss.toFixed(2)}`;
        },
        insight:
          "Perturbed ghost rollouts across the corner supply a nonzero descent gradient even while the mean launch still hits the wall."
      },
      takeaway:
        "Penalty springs soften contact at the cost of penetration, while Gaussian smoothing averages perturbed rollouts to cross cliffs.",
      whyExplanation:
        "Comparing Penalty and Smooth showed why soft springs distort rigid impacts whereas Gaussian smoothing preserves hard wall physics while sampling ghost trajectories across the corner. Modern differentiable simulators and reinforcement-learning critics rely on this randomized smoothing trick to escape flat contact traps before fine-tuning.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Stein Randomized Smoothing",
        formula:
          "\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\frac{1}{\\sigma^2}\\,\\mathbb{E}_{\\delta \\sim \\mathcal{N}(0,\\sigma^2 I)}\\!\\left[\\delta\\, J(\\theta + \\delta)\\right]",
        note: "Zero-order Stein smoothing pairs naturally with continuous collision time-of-impact interpolation in `DiffTaichi` to cross discrete barriers.",
        citations: ["hu2020difftaichi"]
      }
    },
    {
      id: "implicit-kkt",
      title: "Implicit KKT & DiffTaichi / Newton",
      bridgePages: [
        {
          id: "bridge-smooth-to-kkt",
          kicker: "Concept Bridge",
          title: "Trading Blurry Smoothing for Exact Equilibrium Gradients",
          body: "Smoothing and soft penalty springs help cross macro cliffs, yet they pay a price near the goal: wide Gaussian jitter blurs the minimum, while soft springs let the ball sink into the floor. **Implicit KKT** differentiation applies the chain rule `∂R/∂u · ∂u/∂θ + ∂R/∂θ = 0` directly to the rigid contact residual `R(u, θ) = 0` (where `u` is the velocity/impulse vector), returning crisp piecewise-exact slopes `∂u/∂θ = -(∂R/∂u)⁻¹(∂R/∂θ)` with zero overlap.",
          callout: "Use smoothing to hop across global cliffs, then switch to implicit KKT sensitivity for sharp final convergence.",
          presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Randomized smoothing gets us over the cliff, yet noisy averages or soft penalty springs blur fine aiming near the target. Implicit Karush-Kuhn-Tucker (KKT) differentiation computes the exact slope of the rigid contact equilibrium directly without mushy spring penetration. Toggle between Penalty and Implicit KKT, then drag the launch arrow to land cleanly at the orange target flag.",
      tryPrompt:
        "Drag **Launch Aim** (or switch between **Implicit KKT** and **Penalty** with **k_pen**) to land within 0.35 m of the orange **Target** flag.",
      presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "kPen", "v0"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta", "target_flag", "ledge_corner"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Steer Launch Aim so the bounce lands within 0.35 m of the Target flag",
        check: (sim, params) => {
          const estNow = String(params.estimator ?? "implicit") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return Math.abs(res.xLand - sim.targetX) <= 0.35;
        },
        progressText: (sim, params) => {
          const estNow = String(params.estimator ?? "implicit") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return `|x_land - target| = ${Math.abs(res.xLand - sim.targetX).toFixed(2)} m (goal ≤ 0.35 m)`;
        },
        insight:
          "Active-set KKT sensitivity gives crisp piecewise-exact gradients for rapid final convergence without soft-spring artifacts."
      },
      takeaway:
        "Implicit KKT differentiation computes exact active-set gradients without compliant spring distortion, complementing coarse smoothing.",
      whyExplanation:
        "Switching to implicit KKT sensitivity delivered exact gradients along the active bounce without mushy spring penetration, guiding the ball straight onto the target flag. Combining coarse smoothing to cross cliffs with implicit equilibrium differentiation lets Physical AI solve stiff contact planning accurately.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Active-Set KKT Sensitivity",
        formula:
          "\\frac{\\partial u}{\\partial \\theta} = -\\left(\\frac{\\partial R}{\\partial u}\\right)^{-1} \\frac{\\partial R}{\\partial \\theta}, \\qquad 0 \\le \\lambda_n \\perp g(q) \\ge 0",
        note: "Applying the implicit function theorem to the complementarity residual $R(u, \\theta) = 0$ yields sharp local gradients in `Warp` and `DiffTaichi`.",
        citations: ["hu2020difftaichi", "warp2022", "acary2008"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab32-q1",
      kicker: "Concept Check",
      title: "Origin of the Grazing Contact Cliff",
      question:
        "Why does the landing-error objective J(θ) jump discontinuously as launch angle θ crosses a sharp ledge corner?",
      options: [
        "Gravity reverses sign directly above horizontal ledges.",
        "Numerical rounding errors double at integer degree values.",
        "A tiny angle shift flips the active contact face between vertical wall reflection and ledge-top bounce, jumping x_land by meters.",
        "Ball radius shrinks to zero whenever velocity becomes horizontal."
      ],
      correctIndex: 2,
      hint: "Compare where the ball lands just below the corner ray versus just above it.",
      explanation:
        "Crossing the grazing corner ray θ_c toggles a discrete contact mode switch (wall vs top deck), cutting a vertical jump cliff into J(θ).",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q2",
      kicker: "Concept Check",
      title: "Why Hard Contact AD Misses Unhit Surfaces",
      question:
        "What causes reverse-mode tape autodiff (such as wp.Tape) to stall when the launch aim hits the vertical wall left of the cliff?",
      options: [
        "The tape differentiates only the executed collision branch, so it receives zero gradient information from the ledge top the ball missed.",
        "Reverse-mode autodiff cannot differentiate quadratic landing error losses.",
        "Autodiff sets launch speed v₀ to zero automatically on every wall bounce.",
        "Backward passes always point uphill toward higher loss values."
      ],
      correctIndex: 0,
      hint: "Remember what an 'if gap <= 0' statement looks like on a recorded computation tape.",
      explanation:
        "Pathwise AD differentiates strictly along the active collision sequence, missing measure-zero branch transitions and producing flat or wrong-way local slopes.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q3",
      kicker: "Concept Check",
      title: "Tradeoff of Penalty Softening",
      question:
        "If you replace a rigid obstacle with a soft penalty spring (low k_pen) to make bounces differentiable, what physical artifact do you introduce?",
      options: [
        "Trajectories turn strictly straight with zero gravitational curve.",
        "Exact contact mode switching becomes even sharper than hard contact.",
        "The optimizer instantly jumps straight to the global optimum without evaluating loss.",
        "Unphysical mushy penetration and distorted bounce dynamics compared to rigid contact."
      ],
      correctIndex: 3,
      hint: "Think about what a weak spring floor does when a fast ball presses into it.",
      explanation:
        "Low-stiffness penalty springs smooth gradients by letting bodies sink into obstacles, whereas overly stiff springs recover sharp, ill-conditioned cliffs.",
      presetPatch: { estimator: "penalty", kPen: 70, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q4",
      kicker: "Concept Check",
      title: "How Randomized Smoothing Escapes Cliffs",
      question:
        "How does Gaussian randomized smoothing produce a downhill gradient while the mean trajectory still slams into the wall?",
      options: [
        "It deletes the vertical wall during backward evaluation.",
        "Perturbed ghost samples with angle θ + δ hop across the corner onto the ledge, averaging both sides into a nonzero descent slope.",
        "It switches the objective function to ignore landing position x_land.",
        "It forces all contacts to stick permanently with infinite friction."
      ],
      correctIndex: 1,
      hint: "Watch the dashed green ghost trajectories when Gaussian σ ≥ 3.5°.",
      explanation:
        "Stein zero-order smoothing averages J(θ + δ) weighted by perturbation δ, letting trajectories that clear the corner pull the mean angle over the cliff.",
      presetPatch: { estimator: "smooth", kPen: 140, smoothSigma: 4.0, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q5",
      kicker: "Concept Check",
      title: "Two-Stage Smoothing + Implicit KKT Workflow",
      question:
        "Why do differentiable robotics pipelines often pair coarse randomized smoothing with implicit KKT differentiation?",
      options: [
        "Implicit KKT replaces the need for physical laws like gravity.",
        "Smoothing only works in 1D, while KKT only works when collisions never occur.",
        "Smoothing bridges across discontinuous contact cliffs globally, and implicit KKT delivers sharp, non-penetrating equilibrium gradients for fine local convergence.",
        "Both estimators return identical biased slopes at every launch angle."
      ],
      correctIndex: 2,
      hint: "Compare each method's strengths far from the corner versus right near the target flag.",
      explanation:
        "Using zero-order smoothing to cross macro mode switches and active-set implicit KKT differentiation for local polishing combines global reach with rigid accuracy.",
      presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-warp-tape",
      title: "Why wp.Tape Breaks on Discrete Collisions",
      category: "systems",
      markdown:
        "NVIDIA Warp (`wp.Tape`) [@warp2022] records every arithmetic kernel executed during a forward rollout and replays adjoints in reverse. When a discrete `if gap < 0:` branch flips at a grazing collision, the forward branch flag is non-differentiable, yielding zero sensitivity to contacts that *almost* happened and unbounded spikes at exact grazing incidence [@todorov2012mujoco].",
      formula:
        "\\frac{d}{d\\theta} \\mathbf{1}\\{g(\\theta) \\le 0\\} = -\\delta(g(\\theta)) \\frac{\\partial g}{\\partial \\theta}",
      citations: ["warp2022", "todorov2012mujoco"]
    },
    {
      id: "dd-difftaichi-smooth",
      title: "DiffTaichi & Smooth / KKT Differentiable Sim",
      category: "theory",
      markdown:
        "DiffTaichi [@hu2020difftaichi] demonstrated that continuous collision resolution (time-of-impact interpolation) eliminates sub-step jitter gradients, while randomized Gaussian smoothing (zero-order Stein gradient) and implicit KKT regularization smooth macro-scale mode switches across corners and edges.",
      formula:
        "\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\frac{1}{\\sigma^2}\\,\\mathbb{E}_{\\delta \\sim \\mathcal{N}(0,\\sigma^2 I)}\\!\\left[\\delta\\, J(\\theta + \\delta)\\right]",
      citations: ["hu2020difftaichi"]
    },
    {
      id: "dd-sysid-contact",
      title: "Real-World SysID & Robot Contact Optimization",
      category: "architecture",
      markdown:
        "In manipulation and locomotion SysID, friction coefficients $\\mu$, restitution, and contact geometries create piecewise-smooth complementarity manifolds [@acary2008]. Combining coarse Gaussian/batched smoothing to escape flat basins with local implicit KKT refinement achieves both global jump traversal and crisp final convergence.",
      citations: ["acary2008"]
    }
  ]
};
