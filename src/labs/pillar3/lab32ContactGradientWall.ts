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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Contact Gradients",
      body: "Imagine teaching a robot arm to toss a ball onto the orange target flag behind a raised ledge, or running **System Identification (SysID)** to infer unknown mass and friction from real video bounces. In this lab, you will explore why standard differentiable physics gets completely stuck at grazing collisions, and how engineers bridge those cliffs using soft springs, Gaussian smoothing, and implicit KKT equilibrium slopes.",
      callout: "Why naive hard-contact autodiff (wp.Tape) stalls or explodes at grazing bounces, and how smoothing & implicit KKT restore descent.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-robotics-hook",
      kicker: "Robot Throwing & SysID",
      title: "Why Gradient Optimizers Hit a Wall at Grazing Collisions",
      body: "Normally, an optimizer tunes launch angle $\\theta$ by walking downhill along the landing-error slope via **gradient descent**, $\\theta_{k+1} = \\theta_k - \\alpha\\,dJ/d\\theta$.\n\nLook at the arena on screen right now. The solid arc bounces backward off the gray vertical ledge face while faint dashed ghost arcs test slightly higher angles. Near that sharp top corner, a tiny nudge in $\\theta$ triggers a **real physical jump**: the ball stops bouncing backward and instead skims cleanly over onto the upper deck, shifting its landing spot by meters. Next, we see why standard automatic differentiation gets blinded by that corner.",
      callout: "The ball rebounds backward off the vertical ledge face while dashed perturbed paths peek over the sharp top corner.",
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
      body: "Slide 1 showed a real physical jump at the ledge corner. To compute $dJ/d\\theta$ automatically, differentiable physics engines like NVIDIA Warp log every math operation from a forward run onto a tape (`wp.Tape`) and replay the chain rule backward. This technique is **pathwise reverse-mode automatic differentiation (AD)**.\n\nWhy does that fail at hard collisions? Inside the contact solver sits an `if` branch: `if gap <= 0: bounce_wall() else: fly_over()`. The recorded tape differentiates **strictly along the single branch that actually executed**.\n\nIf the ball hits the vertical wall even one millimeter below the corner, the `fly_over()` branch never runs on the tape. The backward pass gets zero gradient clue that a much better landing waits right above the ledge. Next, we open the loss curve to see that cliff directly.",
      callout: "Pathwise autodiff differentiates strictly along the collision branch that occurred and stays blind to nearby missed surfaces.",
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
      body: "Slide 2 explained why a recorded tape sees only its own collision branch. Now the right panel opens the **landing-error landscape** $J(\\theta) = (x_{\\text{land}} - x_{\\text{target}})^2$ across launch angles $\\theta$ from `14°` to `76°`. The red vertical dashed line marks the **Contact Cliff** $\\theta_c$, the exact grazing ray switching from wall rebound to upper-deck bounce.\n\nSwitching a hard contact indicator $\\mathbf{1}\\{g \\le 0\\}$ across $\\theta_c$ cuts a vertical cliff into $J(\\theta)$, whose formal derivative is an infinite **Dirac delta** spike at one zero-width angle. Everywhere left of $\\theta_c$, Hard AD sees only the smooth wall-bounce slope, which points flat or pushes the aim deeper into the wall.\n\nThat stalled descent is an **autodiff optimization artifact** caused by non-differentiable branching. Next, we compare two classic ways to build a bridge across the cliff.",
      callout: "Crossing grazing ray $\\theta_c$ jumps landing position $x_{\\text{land}}$ by meters; left of $\\theta_c$, Hard AD sees a deceptive local slope.",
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
      body: "Slide 3 showed Hard AD stranded on the wrong side of Contact Cliff $\\theta_c$. How can an optimizer sense the valley waiting over the ledge? First, try **penalty softening**: replace the rigid wall with a spring force $F = \\max(0, -k_{\\text{pen}} g)$, where $k_{\\text{pen}}$ is stiffness in `N/m`. Gut-check both limits: low $k_{\\text{pen}}$ rounds the cliff into a gentle ramp yet makes walls mushy and sinkable; high $k_{\\text{pen}}$ restores crisp bounces yet brings the sharp cliff right back.\n\nA second strategy keeps the rigid wall intact and blurs the *angle* instead. **Randomized Gaussian smoothing** launches a cloud of jittered ghost angles $\\theta + \\delta$ (Gaussian noise of width $\\sigma$) and averages them with Stein's formula:\n\n$\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\frac{1}{\\sigma^2}\\,\\mathbb{E}[\\delta\\,J(\\theta + \\delta)]$\n\nWhenever upward ghost arcs hop the corner and drop $J$, they tug the smoothed slope cleanly rightward across the cliff. Next, we see how to sharpen aiming once the ball clears the corner.",
      callout: "Penalty springs trade rigid bounce accuracy for soft mush; Gaussian smoothing averages jittered rollouts to sense over the ledge.",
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
      body: "Slide 4 used Gaussian jitter to carry gradients over the macro cliff. Once you are safely past the corner near the flag, however, wide smoothing blurs the sharp bottom of the target valley.\n\nTo get crisp rigid slopes with zero soft-spring sinking, modern differentiable engines use **Implicit Karush-Kuhn-Tucker (KKT)** sensitivity. Instead of differentiating through hundreds of solver iterations, write rigid contact balance as an equilibrium residual $R(u, \\theta) = 0$ (where $u$ bundles velocity and contact impulse) and apply the implicit function theorem directly:\n\n$\\frac{\\partial u}{\\partial \\theta} = -\\left(\\frac{\\partial R}{\\partial u}\\right)^{-1}\\frac{\\partial R}{\\partial \\theta}$\n\nPaired with **continuous time-of-impact (`TOI`)** interpolation so bounces happen at exact sub-step instants rather than grid ticks, this delivers sharp non-penetrating gradients. Next, you will test all four estimators directly on the bounce arena.",
      callout: "Use randomized smoothing to cross macro cliffs globally, then switch to implicit KKT sensitivity for sharp rigid convergence.",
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
      body: "Differentiable simulation relies on **trajectory sensitivity**: how smoothly landing position $x_{\\text{land}}(\\theta)$ responds to small changes in launch angle $\\theta$. Right now, the ball launches at `21.0°`, bounces backward off the gray vertical ledge face, and lands far short of the orange target flag.\n\nA student assumes that because projectile gravity and rigid reflection are simple deterministic laws, $x_{\\text{land}}(\\theta)$ must vary smoothly and continuously as launch angle $\\theta$ sweeps upward.\n\nTest that continuity assumption across the gray obstacle geometry to discover where a real physical mode jump occurs.",
      tryPrompt:
        "Falsify the continuous-landing assumption by finding the grazing transition where the ball stops rebounding off the vertical wall and enters a new flight mode.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.4 },
      visibleControls: ["v0"],
      visibleLayers: ["arena"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 1, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Cross the grazing contact transition so the ball exits wall-rebound mode onto a new landing regime.",
        hint: "Which sharp geometric feature on the gray ledge separates trajectories that strike the vertical face from trajectories that clear onto the upper deck?",
        check: (sim, params) => {
          const res = computeBounceGradient(toBounceParams(sim, params), "hard");
          return res.hitMode !== "wall" && sim.thetaDeg >= 26;
        },
        progressText: (sim, params) => {
          const res = computeBounceGradient(toBounceParams(sim, params), "hard");
          return `θ = ${sim.thetaDeg.toFixed(1)}° · Mode: ${formatHitMode(res.hitMode)} · x_land = ${res.xLand.toFixed(2)} m`;
        },
        insight:
          "Crossing the grazing corner angle switches the active contact face discontinuously, jumping $x_{\\text{land}}$ by several meters."
      },
      takeaway:
        "Discrete active-set switching at grazing obstacle corners cuts vertical cliffs into physical simulation objectives.",
      whyExplanation:
        "You just exposed a genuine geometric discontinuity in rigid-body mechanics, independent of any numerical solver or neural network. Sweeping across the grazing ray $\\theta_c$ flipped the active surface normal by `90°` (from horizontal wall reflection to vertical deck bounce), jumping $x_{\\text{land}}(\\theta)$ by meters over a tiny angle nudge.\n\nNext, we plot that jump on the loss curve $J(\\theta)$ to see why exact pathwise autodiff gets trapped behind it.",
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
          body: "Step 1 showed the ball jumping meters across the ledge corner in physical space. Now the right panel opens the **landing-error landscape** $J(\\theta) = (x_{\\text{land}} - x_{\\text{target}})^2$ across all launch angles from `14°` to `76°`, so you can see the exact terrain a gradient optimizer climbs or descends.\n\nThe red vertical dashed line pinpoints the **Contact Cliff** $\\theta_c$. Whenever the local derivative $dJ/d\\theta$ vanishes or traps the optimizer on the wrong side of that cliff, the red **Grad ≈ 0 (Stalled!)** badge lights up. Next, inspect how Hard AD behaves at this trapped starting angle.",
          callout: "Stuck left of Contact Cliff $\\theta_c$, Hard AD sees a near-flat or wrong-way local slope and stalls against the wall.",
          presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the right panel, the full landing-error curve $J(\\theta)$ clearly reveals a deep low-loss valley just to the right of the red dashed **Contact Cliff** $\\theta_c$. Yet at the red operating point on the left ($\\theta = 21.0^\\circ$), exact pathwise reverse-mode **autodiff (AD)** reports a stalled gradient.\n\nA robotics engineer notices the stalled gradient and proposes shrinking the forward timestep $\\Delta t$ by `100x` so the computation tape (`wp.Tape`) captures the wall bounce with far higher accuracy, expecting descent to then climb over the cliff.\n\nExamine where $\\theta$ sits relative to $\\theta_c$ and diagnose the root cause in the Concept Check.",
      tryPrompt:
        "Inspect why exact pathwise autodiff stalls on the wall side of the **Contact Cliff** $\\theta_c$ despite the low-loss valley visible just across it, then answer the Concept Check.",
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
          "A differentiable engine runs `wp.Tape` at $\\theta = 21.0^\\circ$, hitting the vertical wall a few degrees below the grazing corner $\\theta_c$. An engineer proposes shrinking the forward timestep $\\Delta t$ by `100x` to get a cleaner derivative that pulls the throw over the corner. What is the flaw in their fix?",
        options: [
          "Shrinking $\\Delta t$ violates the explicit CFL condition for rigid-body gravity.",
          "Refining $\\Delta t$ only differentiates the active wall-rebound branch more accurately; the recorded tape still never executes the missed ledge-top branch and receives zero slope across the cliff.",
          "Smaller timesteps turn the Dirac delta at $\\theta_c$ into a wide Gaussian ramp covering $\\theta = 21.0^\\circ$.",
          "Reverse-mode tape memory truncates quadratic losses whenever rollout steps increase."
        ],
        correctIndex: 1,
        hint: "Does refining the forward timestep at $\\theta = 21.0^\\circ$ change which side of the conditional contact branch (`if gap <= 0`) actually executes on the tape?",
        explanation:
          "Exact pathwise AD differentiates strictly along the collision sequence executed during the forward rollout. At $\\theta = 21.0^\\circ$, the ball never contacts the ledge top regardless of $\\Delta t$, so the tape remains completely blind to the low-loss basin across $\\theta_c$."
      },
      takeaway:
        "Pathwise reverse-mode autodiff differentiates within one fixed collision sequence and cannot see across discrete contact cliffs.",
      whyExplanation:
        "You just diagnosed the contact gradient wall. Because a computation tape replays adjoints strictly along the branch that executed, missed contacts contribute zero derivative signal everywhere off the measure-zero boundary $\\theta_c$, creating an autodiff optimization trap. Escaping that basin requires either softening contact physics or averaging perturbed trajectories across the cliff.",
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
          body: "Step 2 showed exact autodiff trapped behind the wall with zero awareness of the open deck above. Two major strategies bridge across the cliff $\\theta_c$. **Penalty softening** replaces the rigid wall with a compliant spring $F = \\max(0, -k_{\\text{pen}} g)$, rounding the cliff when stiffness $k_{\\text{pen}}$ is low at the cost of mushy sinking.\n\n**Randomized Gaussian smoothing** keeps rigid contact intact and instead averages a bundle of jittered ghost rollouts $\\theta + \\delta$ using the Stein formula $\\mathbb{E}[\\delta\\,J(\\theta + \\delta)] / \\sigma^2$. Whenever upper ghost arcs hop the corner and drop the loss, they tug the average slope downhill. Next, compare both strategies directly on the canvas.",
          callout: "Compare soft Penalty springs against Smooth ghost rollouts to see how each carries descent gradients past the cliff.",
          presetPatch: { estimator: "smooth", kPen: 90, smoothSigma: 3.4, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "At the starting launch angle ($\\theta = 22.5^\\circ$), the mean ball still bounces backward off the vertical wall. With **Smooth** perturbation spread $\\sigma = 2.5^\\circ$, only a narrow fringe of dashed green ghost arcs reaches near the top corner.\n\nA colleague claims that because randomized smoothing keeps rigid non-penetrating walls, it cannot supply a strong downhill slope while the mean throw still hits the wall, leaving soft **Penalty** springs as the only way to round the cliff.\n\nCompare **Penalty** compliance against **Smooth** ghost sampling, and test whether you can bridge the cliff toward the low-loss valley.",
      tryPrompt:
        "Compare **Penalty** softening against **Smooth** ghost rollouts to falsify the claim that rigid-wall sampling cannot bridge across the grazing cliff.",
      presetPatch: { estimator: "smooth", kPen: 90, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "smoothSigma", "kPen"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Establish a smoothing regime (or trajectory clearing the corner) that bridges the grazing cliff toward low loss.",
        hint: "In Stein's estimator $\\sigma^{-2}\\mathbb{E}[\\delta\\,J(\\theta + \\delta)]$, how wide must the perturbation cloud $\\theta + \\delta$ reach relative to the angular gap $\\theta_c - \\theta$ so ghost rollouts sample the low-loss valley?",
        check: (sim, params) => {
          const estNow = String(params.estimator ?? "smooth") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return Number(params.smoothSigma ?? 2.5) >= 3.8 || res.loss < 4.0;
        },
        progressText: (sim, params) => {
          const sig = Number(params.smoothSigma ?? 2.5);
          const estNow = String(params.estimator ?? "smooth") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return `σ = ${sig.toFixed(1)}° · dJ/dθ = ${res.grad.toFixed(2)} · J = ${res.loss.toFixed(2)}`;
        },
        insight:
          "Perturbed ghost rollouts across the corner supply a nonzero descent gradient even while the mean launch still hits the wall."
      },
      takeaway:
        "Penalty springs soften contact at the cost of penetration, while Gaussian smoothing averages perturbed rollouts to cross cliffs.",
      whyExplanation:
        "You just refuted the claim and contrasted the two core cliff-bridging tradeoffs. Soft penalty springs inject physical bias by letting the ball sink into mushy walls. Randomized Gaussian smoothing keeps exact rigid bounces on every rollout and borrows slope from ghost samples that clear $\\theta_c$.\n\nThe honest tradeoff of smoothing is $O(\\sigma^2)$ optimization bias and Monte Carlo variance, which is why we next switch to exact equilibrium sensitivity once past the cliff.",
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
          body: "Step 3 showed how wide Gaussian smoothing hops across the contact cliff, yet wide noise carries an honest drawback near the goal: averaging over a broad range of angles blurs out the sharp bottom of the loss valley. Soft penalty springs also distort the final landing spot by letting the ball sink into the floor.\n\n**Implicit KKT** differentiation solves both problems once you are on the right side of the cliff. By differentiating the rigid contact equilibrium $R(u, \\theta) = 0$ directly through the implicit function theorem, it produces piecewise-exact slopes $\\partial u / \\partial \\theta = -(\\partial R / \\partial u)^{-1}(\\partial R / \\partial \\theta)$ with zero penetration. Next, put those sharp gradients to work inside the target basin.",
          callout: "Use smoothing to hop across global cliffs, then switch to implicit KKT sensitivity for sharp final convergence.",
          presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Now the ball starts at $\\theta = 31.0^\\circ$, safely on the right side of the Contact Cliff where purple **Implicit KKT** provides exact equilibrium sensitivity without soft-spring penetration, yet its landing marker still misses the orange target flag.\n\nAn engineer asks whether wide smoothing noise or soft penalty compliance is still needed once you enter the right-hand contact basin, or whether exact active-set equilibrium slopes alone point directly to the rigid landing optimum.\n\nTest that directly by converging the landing point within `0.35 m` of the orange target flag.",
      tryPrompt:
        "Verify that active-set **Implicit KKT** sensitivity guides a rigid non-penetrating trajectory squarely onto the orange target flag (within `0.35 m`).",
      presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "kPen", "v0"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta", "target_flag", "ledge_corner"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Converge the rigid bounce trajectory to land within `0.35 m` of the orange target flag.",
        hint: "What does the sign of the purple equilibrium derivative $dJ / d\\theta$ at your current launch angle tell you about which side of the valley minimum $\\theta$ lies on?",
        check: (sim, params) => {
          const estNow = String(params.estimator ?? "implicit") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return Math.abs(res.xLand - sim.targetX) <= 0.35;
        },
        progressText: (sim, params) => {
          const estNow = String(params.estimator ?? "implicit") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return `|x_land - target| = ${Math.abs(res.xLand - sim.targetX).toFixed(2)} m`;
        },
        insight:
          "Active-set KKT sensitivity gives crisp piecewise-exact gradients for rapid final convergence without soft-spring artifacts."
      },
      takeaway:
        "Implicit KKT differentiation computes exact active-set gradients without compliant spring distortion, complementing coarse smoothing.",
      whyExplanation:
        "You just completed the two-stage differentiable contact workflow used in robotics and SysID. Coarse randomized smoothing bridges global grazing cliffs, and implicit KKT differentiation $\\partial u / \\partial \\theta = -(\\partial R / \\partial u)^{-1}(\\partial R / \\partial \\theta)$ then converges sharply onto the exact rigid minimum with zero penetration bias.\n\nThe honest tradeoff is that implicit KKT requires solving a linear sensitivity system over the active set and still cannot escape if initialized on the wrong side of a cliff. Next, Lab 3.3 examines how neural crash models handle contact across millions of deformable shell elements.",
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
      title: "Real Grazing Bifurcation vs Numerical Artifact",
      question:
        "As launch angle $\\theta$ sweeps across a sharp ledge corner $\\theta_c$, landing error $J(\\theta)$ jumps vertically by several meters. A student argues this cliff is purely a numerical discretization artifact that will smooth away as integration timestep $\\Delta t \\to 0$. What is the flaw in their claim?",
      options: [
        "Shrinking $\\Delta t$ amplifies floating-point cancellation across the bounce.",
        "Continuous-time projectile physics has no unique solution once gravity acts.",
        "The cliff is a genuine physical grazing bifurcation: crossing $\\theta_c$ switches the active contact normal by `90°` between wall rebound and ledge-top bounce even in exact continuous time.",
        "The quadratic loss $(x_{\\text{land}} - x_{\\text{target}})^2$ is itself discontinuous even when $x_{\\text{land}}(\\theta)$ is smooth."
      ],
      correctIndex: 2,
      hint: "In exact continuous-time rigid mechanics, where does the ball land for $\\theta = \\theta_c - 10^{-9}$ versus $\\theta = \\theta_c + 10^{-9}$?",
      explanation:
        "Even with exact continuous-time trajectories, an infinitesimally lower ray reflects backward off the vertical wall while a higher ray skims onto the horizontal top deck. The jump discontinuity in $J(\\theta)$ is real hybrid-system geometry, not timestep noise.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q2",
      kicker: "Concept Check",
      title: "Continuous Time-of-Impact vs Unhit Contact Branches",
      question:
        "A team enables continuous time-of-impact (`TOI`) sub-step interpolation inside a pathwise tape engine (`wp.Tape`) and evaluates the gradient at $\\theta = 20^\\circ$, where the ball hits the vertical wall `5°` below the corner. Why does `TOI` still fail to lift the throw over the ledge?",
      options: [
        "`TOI` computes exact sub-step impact-timing derivatives along collisions that *actually occur*, yet cannot generate gradient signal from the unhit ledge-top branch across $\\theta_c$.",
        "`TOI` disables reverse-mode backpropagation whenever a ball rebounds backward.",
        "`TOI` converts rigid contact into an infinitely soft penalty spring with zero wall slope.",
        "`TOI` only computes gradients with respect to launch speed $v_0$, never angle $\\theta$."
      ],
      correctIndex: 0,
      hint: "Does interpolating the exact sub-step instant of the wall collision reveal what would happen if the ball missed the wall entirely?",
      explanation:
        "Continuous `TOI` eliminates discrete-tick timing aliasing on active impacts, restoring exact local slopes within a contact mode. It remains strictly local to the executed branch and still stalls on the trapped side of a grazing cliff.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q3",
      kicker: "Concept Check",
      title: "Stiffness Scaling Tradeoff in Penalty Contact",
      question:
        "An engineer replaces a rigid ledge with a penalty spring $F = \\max(0, -k_{\\text{pen}} g)$ and then raises $k_{\\text{pen}}$ by `100x` to eliminate mushy wall penetration. What coupled optimization problem returns as $k_{\\text{pen}}$ grows large?",
      options: [
        "The ball passes completely through the ledge without feeling any repulsive force.",
        "Randomized Gaussian smoothing becomes required even for smooth unconstrained throws.",
        "The landing error becomes convex with a single global minimum across all angles.",
        "The rounded ramp narrows back into an ill-conditioned steep cliff whose exploding local gradients destabilize fixed-step descent and explicit integration."
      ],
      correctIndex: 3,
      hint: "As $k_{\\text{pen}} \\to \\infty$, what does the compliant penalty landscape $J_{\\text{pen}}(\\theta)$ converge toward around the corner $\\theta_c$?",
      explanation:
        "Penalty contact trades physical fidelity against gradient conditioning: low $k_{\\text{pen}}$ gives smooth slopes with unphysical sinking, while raising $k_{\\text{pen}}$ restores rigid accuracy at the cost of a razor-sharp cliff and stiff differential equations.",
      presetPatch: { estimator: "penalty", kPen: 70, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q4",
      kicker: "Concept Check",
      title: "Smoothing Radius vs Distance to the Contact Cliff",
      question:
        "In Stein randomized smoothing $\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\sigma^{-2}\\mathbb{E}[\\delta\\,J(\\theta + \\delta)]$, suppose $\\theta$ sits `4°` left of Contact Cliff $\\theta_c$ and an engineer shrinks smoothing width to $\\sigma = 0.5^\\circ$ (an `8-sigma` gap). What happens to the estimated descent gradient?",
      options: [
        "It grows `8x` stronger rightward because dividing by smaller $\\sigma^2$ amplifies the signal.",
        "Virtually zero perturbed samples cross the `8-sigma` gap onto the ledge top, so the estimator collapses back into the trapped wall-side gradient.",
        "It converges immediately to the exact implicit KKT gradient over the ledge top.",
        "It flips sign and automatically reflects the ball off the target flag."
      ],
      correctIndex: 1,
      hint: "For $\\delta \\sim \\mathcal{N}(0, (0.5^\\circ)^2)$, what is the probability that a jittered trajectory $\\theta + \\delta$ reaches `4°` (`8` standard deviations) across the cliff?",
      explanation:
        "Gaussian smoothing only senses across a cliff when $\\sigma$ is comparable to the distance $|\\theta_c - \\theta|$. At `8` standard deviations away, crossing probability is effectively zero, so all samples rebound off the wall and the cliff bridge vanishes.",
      presetPatch: { estimator: "smooth", kPen: 140, smoothSigma: 4.0, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q5",
      kicker: "Concept Check",
      title: "Why Wide Smoothing Biases Final Convergence Near a Cliff",
      question:
        "Even with infinite parallel GPU samples (zero Monte Carlo variance), why does optimizing a wide Gaussian-smoothed objective $\\tilde{J}_\\sigma(\\theta)$ with $\\sigma = 5^\\circ$ fail to land precisely on the true rigid optimum near a cliff edge?",
      options: [
        "Because Stein's lemma only holds when the underlying function $J(\\theta)$ is globally convex.",
        "Because Gaussian smoothing introduces mushy spring penetration into every sample rollout.",
        "Because convolving an asymmetric valley beside a high cliff shifts the smoothed minimum $\\theta^*_{\\text{smooth}}$ away from the cliff by $O(\\sigma^2)$, requiring annealing or switching to implicit KKT.",
        "Because implicit KKT and Gaussian smoothing always share the exact same stationary point."
      ],
      correctIndex: 2,
      hint: "If one side of the true rigid minimum sits right next to a tall wall-bounce cliff, how does averaging $J(\\theta + \\delta)$ symmetrically over $\\pm 5^\\circ$ pull the apparent minimum?",
      explanation:
        "Even with zero sampling variance, Gaussian convolution carries $O(\\sigma^2)$ smoothing bias: high-loss samples falling off the nearby cliff push the smoothed minimum away from the edge. Annealing $\\sigma \\to 0$ or switching to implicit KKT removes that bias for exact rigid convergence.",
      presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideIds: ["intro-0-overview", "intro-1-robotics-hook"],
      title: "Hybrid Dynamical Systems and Grazing Bifurcations",
      category: "theory",
      markdown:
        "Contact-rich mechanics forms a **hybrid dynamical system** whose continuous ODEs switch whenever state trajectories cross a guard manifold $g(q) = 0$ [@acary2008]. At a **grazing impact** ($g = 0$ and $\\dot{g} = 0$), trajectories meet a corner or edge tangentially, so arbitrarily close initial angles enter different contact sequences and fail Lipschitz continuity. This physical discontinuity exists before any numerical integrator or neural surrogate is chosen.",
      formula: "g(q(t^*)) = 0, \\qquad \\dot{g}(q(t^*)) = 0 \\implies \\text{grazing bifurcation}",
      citations: ["acary2008"]
    },
    {
      id: "dd-intro-2-tape",
      slideId: "intro-2-tape-ad",
      title: "Why Tape-Based Reverse AD (wp.Tape) Misses Unhit Branches",
      category: "systems",
      markdown:
        "GPU differentiable engines like NVIDIA Warp (`wp.Tape`) [@warp2022] record every arithmetic kernel launched during the forward rollout and replay adjoints in reverse, trading $O(T)$ checkpoint memory for $O(1)$-parameter-cost gradients. Conditional branches such as `if gap <= 0:` execute only one side per thread, so the tape computes exact derivatives along the active contact sequence while remaining blind to contacts that *almost* occurred [@todorov2012mujoco].",
      formula: "\\frac{dJ}{d\\theta}\\Big|_{\\text{tape}} = \\sum_{k \\in \\text{active branch}} \\frac{\\partial J}{\\partial u_k}\\frac{\\partial u_k}{\\partial \\theta}",
      citations: ["warp2022", "todorov2012mujoco"]
    },
    {
      id: "dd-intro-3-cliff",
      slideId: "intro-3-cliff-guide",
      title: "Distributional Derivatives and Measure-Zero Dirac Deltas",
      category: "theory",
      markdown:
        "Differentiating a step indicator $\\mathbf{1}\\{g(\\theta) \\le 0\\}$ in the sense of distributions yields $-\\delta(g(\\theta))\\,\\partial g / \\partial\\theta$, which is zero everywhere except on the measure-zero switching boundary $\\theta_c$ where it is unbounded [@acary2008]. Consequently, any pointwise pathwise derivative sampled away from $\\theta_c$ misses the jump magnitude $\\Delta J$ completely, causing first-order optimizers to stall in suboptimal basins.",
      formula: "\\frac{d}{d\\theta}\\mathbf{1}\\{g(\\theta) \\le 0\\} = -\\delta(g(\\theta))\\frac{\\partial g}{\\partial \\theta}",
      citations: ["acary2008"]
    },
    {
      id: "dd-intro-4-smooth",
      slideId: "intro-4-penalty-smooth",
      title: "Stein's Lemma and Variance of Zero-Order Contact Smoothing",
      category: "theory",
      markdown:
        "Convolving a discontinuous objective $J(\\theta)$ with a Gaussian kernel $\\mathcal{N}(0, \\sigma^2 I)$ creates an everywhere-smooth surrogate $\\tilde{J}_\\sigma(\\theta) = \\mathbb{E}_\\delta[J(\\theta + \\delta)]$. By Stein's lemma, its exact gradient is $\\sigma^{-2}\\mathbb{E}[\\delta\\,J(\\theta + \\delta)]$, which requires zero backward tape through contact [@hu2020difftaichi]. In high dimensions, practitioners pair antithetic sampling ($\\pm\\delta$) and control variates to keep Monte Carlo variance low.",
      formula: "\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\frac{1}{2\\sigma^2}\\,\\mathbb{E}_{\\delta}\\!\\left[\\delta\\big(J(\\theta + \\delta) - J(\\theta - \\delta)\\big)\\right]",
      citations: ["hu2020difftaichi"]
    },
    {
      id: "dd-intro-5-kkt",
      slideId: "intro-5-kkt",
      title: "Implicit KKT Differentiation and Continuous Time-of-Impact",
      category: "architecture",
      markdown:
        "Rather than backpropagating through iterative LCP loops, implicit differentiation applies the implicit function theorem to the converged KKT optimality conditions $R(u^*, \\theta) = 0$ [@acary2008]. As shown in DiffTaichi [@hu2020difftaichi], pairing implicit sensitivity with **continuous time-of-impact (`TOI`)** sub-step interpolation removes discrete timestep aliasing so gradients remain exact even at coarse frame rates.",
      formula: "\\frac{\\partial R}{\\partial u}\\frac{\\partial u}{\\partial \\theta} + \\frac{\\partial R}{\\partial \\theta} = 0 \\implies \\frac{\\partial u}{\\partial \\theta} = -\\left(\\frac{\\partial R}{\\partial u}\\right)^{-1}\\frac{\\partial R}{\\partial \\theta}",
      citations: ["hu2020difftaichi", "acary2008"]
    },
    {
      id: "dd-step-1-grazing",
      slideId: "grazing-cliffs",
      title: "Saltation Matrices Across Smooth vs Grazing Impacts",
      category: "theory",
      markdown:
        "For a transverse (non-grazing) impact where $\\dot{g} < 0$, trajectory sensitivities transform across the impact instant via a well-defined **saltation matrix** $S$ linking pre-impact and post-impact tangent vectors [@acary2008]. At a grazing corner, $\\dot{g} \\to 0$ sits in the denominator of $S$, causing sensitivity entries to diverge and confirming that the jump cliff is a true geometric singularity.",
      formula: "S = I + \\frac{(f^+ - f^-)\\,\\nabla g^T}{\\nabla g^T f^-}",
      citations: ["acary2008"]
    },
    {
      id: "dd-bridge-1-loss",
      slideId: "bridge-arena-to-loss",
      title: "Non-Convex Contact Basins in Trajectory Optimization",
      category: "architecture",
      markdown:
        "Even a quadratic task loss $J(\\theta) = (x_{\\text{land}} - x_{\\text{target}})^2$ becomes piecewise-smooth and non-convex once rigid obstacles partition launch space into distinct contact modes [@todorov2012mujoco]. Each contact sequence creates its own local basin; gradient-only methods initialized in the wrong basin converge to a local minimum against the wall unless global search or smoothing moves them across $\\theta_c$.",
      formula: "J(\\theta) = \\sum_{m \\in \\text{modes}} \\mathbf{1}\\{\\theta \\in \\Omega_m\\}\\,J_m(\\theta)",
      citations: ["todorov2012mujoco"]
    },
    {
      id: "dd-step-2-stalls",
      slideId: "why-hard-ad-stalls",
      title: "Sub-Step Aliasing vs Grazing Blindness in Hard Simulators",
      category: "systems",
      markdown:
        "Fixed-step rigid simulators without continuous `TOI` interpolation trigger collisions only at discrete ticks $t_k = k\\Delta t$ [@hu2020difftaichi]. When a tiny parameter change leaves tick index $k$ unchanged, tape derivatives lose $\\partial t_{\\text{impact}} / \\partial\\theta$ even on flat walls [@warp2022]. Crucially, enabling `TOI` fixes timing aliasing for active collisions yet still leaves pathwise AD blind to unhit surfaces across grazing corners.",
      formula: "t_{\\text{impact}} = t_k + \\frac{g(t_k)}{g(t_k) - g(t_{k+1})}\\Delta t",
      citations: ["hu2020difftaichi", "warp2022"]
    },
    {
      id: "dd-bridge-2-smoothing",
      slideId: "bridge-ad-to-smoothing",
      title: "Bias-Variance Tradeoff: Penalty Softening vs Randomized Smoothing",
      category: "architecture",
      markdown:
        "Soft penalty contact injects **physical bias** by modifying the dynamics to allow overlap $g < 0$, which shrinks as stiffness $k_{\\text{pen}} \\to \\infty$ at the cost of stiff ill-conditioning [@todorov2012mujoco]. Randomized smoothing keeps the physical simulator unbiased on every sample, trading **optimization bias** of order $O(\\sigma^2)$ against Monte Carlo gradient variance that decreases as $1/\\sqrt{N}$ across parallel GPU rollouts [@warp2022].",
      formula: "\\tilde{J}_\\sigma(\\theta) = J(\\theta) + \\frac{\\sigma^2}{2}\\Delta J(\\theta) + O(\\sigma^4)",
      citations: ["todorov2012mujoco", "warp2022"]
    },
    {
      id: "dd-step-3-smoothing",
      slideId: "penalty-vs-smoothing",
      title: "Parallel GPU Rollouts and First-Order vs Zero-Order Hybrid Gradients",
      category: "systems",
      markdown:
        "Modern GPU engines such as Warp [@warp2022] simulate thousands of jittered contact rollouts simultaneously, making zero-order Stein smoothing cheap in low-dimensional control and SysID spaces. When parameter dimension grows large, hybrid estimators (**first-order randomized smoothing**) average pathwise AD gradients across perturbed trajectories to combine low variance with cliff traversal [@hu2020difftaichi].",
      formula: "\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\mathbb{E}_{\\delta \\sim \\mathcal{N}(0,\\sigma^2 I)}\\!\\left[\\nabla_\\theta J(\\theta + \\delta)\\right]",
      citations: ["warp2022", "hu2020difftaichi"]
    },
    {
      id: "dd-bridge-3-kkt",
      slideId: "bridge-smooth-to-kkt",
      title: "Smoothing Schedules and Continuation Methods in Contact Control",
      category: "architecture",
      markdown:
        "Because wide smoothing width $\\sigma$ shifts the apparent minimum away from the true rigid optimum, contact-rich trajectory optimization uses **continuation schedules** [@todorov2012mujoco]. The optimizer begins with large $\\sigma$ (or soft contact compliance) to cross global cliffs and discover the right contact sequence, then anneals $\\sigma \\to 0$ or switches to implicit KKT differentiation for crisp final accuracy.",
      formula: "\\sigma_k = \\sigma_0\\,\\gamma^k \\to 0, \\qquad \\theta^*_{\\text{smooth}}(\\sigma_k) \\to \\theta^*_{\\text{rigid}}",
      citations: ["todorov2012mujoco"]
    },
    {
      id: "dd-step-4-kkt",
      slideId: "implicit-kkt",
      title: "Real-World SysID and Differentiable Manipulation Pipelines",
      category: "systems",
      markdown:
        "In robotic manipulation and locomotion SysID, unknown friction $\\mu$, restitution, and contact geometry live on piecewise-smooth complementarity manifolds [@acary2008]. Combining coarse batched smoothing to escape flat wall traps with implicit KKT sensitivity over the active contact set achieves both global mode discovery and millimeter-accurate convergence in Warp and MuJoCo [@warp2022; @todorov2012mujoco].",
      formula: "\\frac{d\\mathcal{L}}{d\\theta} = \\frac{\\partial \\mathcal{L}}{\\partial \\theta} - \\left(\\frac{\\partial \\mathcal{L}}{\\partial u}\\right)\\left(\\frac{\\partial R}{\\partial u}\\right)^{-1}\\frac{\\partial R}{\\partial \\theta}",
      citations: ["acary2008", "warp2022", "todorov2012mujoco"]
    }
  ]
};
