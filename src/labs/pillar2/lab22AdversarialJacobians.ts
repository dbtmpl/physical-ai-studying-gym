import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  THETA_INIT,
  THETA_STAR,
  computeSurrogateR2,
  evalRbfCorrectedSurrogate,
  generateAirfoilProfile,
  gradientCosine,
  initJacobianOptSim,
  stepJacobianOpt,
  surrogateGradient,
  surrogateObjective,
  trueGradient,
  trueObjective,
  type JacobianOptSim,
  type Vec2
} from "../../sim/cadInverse";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

interface SplitLayout {
  leftPanel: SafeRect;
  leftInner: SafeRect;
  rightPanel: SafeRect;
  rightInner: SafeRect;
  plotBox: { x: number; y: number; size: number };
  stacked: boolean;
  compact: boolean;
}

const lastShowAirfoilMap = new WeakMap<JacobianOptSim, boolean>();

function computeLayout(safe: SafeRect, showAirfoil = true): SplitLayout {
  const compact = safe.h < 500 || safe.w < 460;
  const two = computeResponsiveTwoPanels(safe, showAirfoil, true, {
    pad: compact ? 8 : 14,
    gap: compact ? 8 : 12,
    leftFrac: 0.43,
    topFrac: safe.h < 420 ? 0.44 : 0.45,
    minSideBySideW: 560
  });

  const toRect = (b: { x: number; y: number; w: number; h: number }): SafeRect => ({
    x: b.x,
    y: b.y,
    w: b.w,
    h: b.h,
    cx: b.x + b.w * 0.5,
    cy: b.y + b.h * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  });

  const makeInner = (b: { x: number; y: number; w: number; h: number }): SafeRect => {
    const fPad = b.w < 460 || b.h < 148 ? 8 : 12;
    const hH = b.h < 148 ? 22 : b.w < 460 ? 32 : 34;
    const ix = b.x + fPad;
    const iy = b.y + hH;
    const iw = Math.max(40, b.w - fPad * 2);
    const ih = Math.max(36, b.h - hH - fPad);
    return {
      x: ix,
      y: iy,
      w: iw,
      h: ih,
      cx: ix + iw * 0.5,
      cy: iy + ih * 0.5,
      fullW: safe.fullW,
      fullH: safe.fullH
    };
  };

  const leftPanel = toRect(two.left);
  const rightPanel = toRect(two.right);
  const leftInner = showAirfoil ? makeInner(two.left) : leftPanel;
  const rightInner = makeInner(two.right);

  const legendReserve = compact ? 16 : 22;
  const size = Math.max(48, Math.min(rightInner.w - 8, rightInner.h - legendReserve));
  const plotBox = {
    x: rightInner.cx - size * 0.5,
    y: rightInner.y + Math.max(2, (rightInner.h - legendReserve - size) * 0.5),
    size
  };

  return {
    leftPanel,
    leftInner,
    rightPanel,
    rightInner,
    plotBox,
    stacked: two.stacked,
    compact
  };
}

function getEffectiveSobolev(params: LabParams): number {
  const mode = String(params.mode ?? "naive");
  const w = Number(params.sobolevWeight ?? 0);
  if (mode === "sobolev") return Math.max(0, Math.min(1, w));
  if (mode === "naive") return Math.min(0.25, w * 0.25);
  return w;
}

function thetaToScreen(t: Vec2, L: SplitLayout): Vec2 {
  const u = (t.x + 1.0) / 2.0; // [-1, 1] -> [0, 1]
  const v = (1.0 - t.y) / 2.0;
  return {
    x: L.plotBox.x + u * L.plotBox.size,
    y: L.plotBox.y + v * L.plotBox.size
  };
}

function screenToTheta(sx: number, sy: number, L: SplitLayout): Vec2 {
  const u = (sx - L.plotBox.x) / L.plotBox.size;
  const v = (sy - L.plotBox.y) / L.plotBox.size;
  return {
    x: Math.max(-0.92, Math.min(0.92, u * 2.0 - 1.0)),
    y: Math.max(-0.92, Math.min(0.92, 1.0 - v * 2.0))
  };
}

const AdversarialJacobianInspector: React.FC<LabInspectorProps<JacobianOptSim>> = ({
  sim,
  params
}) => {
  const rippleFreq = Number(params.rippleFreq ?? 8);
  const effSob = getEffectiveSobolev(params);
  const r2 = computeSurrogateR2(rippleFreq, effSob);
  const cosG = gradientCosine(sim.theta.x, sim.theta.y, rippleFreq, effSob);
  const angleDeg = (Math.acos(Math.max(-1, Math.min(1, cosG))) * 180) / Math.PI;

  const hist = sim.history;
  const W = 272;
  const H = 114;
  const padL = 28;
  const padR = 10;
  const padT = 12;
  const padB = 18;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const maxJ = Math.max(
    1.8,
    ...hist.map((h) => Math.max(h.jTrue, h.jPred))
  );
  const minJ = 0.0;
  const denom = Math.max(1, hist.length - 1);

  const truePath = hist
    .map((h, i) => {
      const x = padL + (i / denom) * pw;
      const y = padT + (1 - (h.jTrue - minJ) / (maxJ - minJ)) * ph;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const predPath = hist
    .map((h, i) => {
      const x = padL + (i / denom) * pw;
      const y = padT + (1 - (h.jPred - minJ) / (maxJ - minJ)) * ph;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const last = hist[hist.length - 1];
  const e = React.createElement;

  return e(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    e(
      "div",
      { style: { display: "flex", justifyContent: "space-between", fontSize: 11 } },
      e("span", { style: { fontWeight: 600, color: PALETTE.sub } }, "Convergence: True J vs Surrogate Ĵ"),
      e("span", { style: { fontFamily: "monospace", color: PALETTE.mute } }, `iter ${sim.iter}`)
    ),
    e(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: 8,
          border: "1px solid #e2e8f0"
        }
      },
      e("line", { x1: padL, y1: padT + ph, x2: padL + pw, y2: padT + ph, stroke: "#cbd5e1" }),
      e("line", { x1: padL, y1: padT, x2: padL, y2: padT + ph, stroke: "#cbd5e1" }),
      e("text", { x: 3, y: padT + 8, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, maxJ.toFixed(1)),
      e("text", { x: 3, y: padT + ph, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "0.0"),
      e("line", { x1: padL, y1: H - 7, x2: padL + 10, y2: H - 7, stroke: PALETTE.blue, strokeWidth: "2" }),
      e("text", { x: padL + 14, y: H - 4, fontSize: "8", fill: PALETTE.blue, fontFamily: "monospace" }, "True J(θ)"),
      e("line", { x1: padL + 74, y1: H - 7, x2: padL + 84, y2: H - 7, stroke: PALETTE.orange, strokeWidth: "1.6", strokeDasharray: "3 2" }),
      e("text", { x: padL + 88, y: H - 4, fontSize: "8", fill: PALETTE.orange, fontFamily: "monospace" }, "Surrogate Ĵ(θ)"),
      predPath
        ? e("path", {
            d: predPath,
            fill: "none",
            stroke: PALETTE.orange,
            strokeWidth: "1.6",
            strokeDasharray: "4 2"
          })
        : null,
      truePath
        ? e("path", { d: truePath, fill: "none", stroke: PALETTE.blue, strokeWidth: "2.2" })
        : null
    ),
    e(
      "div",
      {
        style: {
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 6,
          fontSize: 11,
          fontFamily: "monospace"
        }
      },
      e(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: 8,
            background: "#f8fafc",
            border: "1px solid #e2e8f0"
          }
        },
        e("div", { style: { color: PALETTE.sub, fontSize: 10 } }, "Forward R²"),
        e("div", { style: { fontWeight: 700, color: PALETTE.blue } }, r2.toFixed(4))
      ),
      e(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: 8,
            background: cosG < 0.5 ? "#fef2f2" : "#f0fdf4",
            border: `1px solid ${cosG < 0.5 ? "#fecaca" : "#bbf7d0"}`
          }
        },
        e("div", { style: { color: PALETTE.sub, fontSize: 10 } }, "cos(∇J, ∇Ĵ)"),
        e(
          "div",
          {
            style: {
              fontWeight: 700,
              color: cosG < 0.5 ? PALETTE.red : PALETTE.green
            }
          },
          `${cosG.toFixed(2)} (${angleDeg.toFixed(0)}°)`
        )
      )
    ),
    e(
      "div",
      {
        style: {
          padding: "6px 8px",
          borderRadius: 8,
          background: "#f8fafc",
          border: "1px solid #e2e8f0",
          fontSize: 10.5,
          fontFamily: "monospace",
          display: "flex",
          justifyContent: "space-between"
        }
      },
      e("span", null, "Δ", e("sub", null, "k"), ": ", e("b", null, sim.trRadius.toFixed(2))),
      e(
        "span",
        null,
        "ρ",
        e("sub", null, "k"),
        ": ",
        e(
          "b",
          { style: { color: sim.lastAccepted ? PALETTE.green : PALETTE.red } },
          `${sim.lastRho.toFixed(2)} ${sim.lastAccepted ? "ACC" : "REJ"}`
        )
      ),
      e("span", null, "RBF: ", e("b", null, String(sim.rbfCorrections.length))),
      e("span", null, "±q", e("sub", null, "CPC"), ": ", e("b", null, (last?.conformalBand ?? 0.04).toFixed(2)))
    )
  );
};

export const lab22AdversarialJacobians: LabDefinition<JacobianOptSim> = {
  slug: "adversarial-jacobians-trmm",
  code: "2.2",
  pillarId: "pillar2",
  title: "Adversarial Jacobians, Shape-DINO & TRMM",
  shortTitle: "Jacobians & TRMM",
  subtitle:
    "Why R² = 0.99 surrogates spawn jagged adversarial shapes, and how Sobolev Fréchet loss + Trust-Region Management fix inverse design.",
  tags: ["Physics Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "contour",
  controlsSummary: "Drag θ_k · Mode (Naive / Sobolev / TRMM) · Play / Step",
  landmarkPapers: [
    "czarnecki2017",
    "shapedino2026",
    "gano2026",
    "alexandrov1998",
    "prinster2026cpc"
  ],
  hasTransport: true,
  defaultParams: {
    mode: "naive",
    sobolevWeight: 0.0,
    rippleFreq: 8,
    trRadius: 0.22
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Inverse Design Optimizer",
      options: [
        { value: "naive", label: "Naive ∇Ĵ" },
        { value: "sobolev", label: "Sobolev / DINO" },
        { value: "trmm", label: "TRMM Safe" }
      ]
    },
    {
      kind: "slider",
      key: "sobolevWeight",
      label: "Sobolev / Fréchet Loss",
      min: 0,
      max: 1,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "naive") !== "naive"
    },
    {
      kind: "slider",
      key: "rippleFreq",
      label: "Surrogate Ripple Freq",
      min: 2,
      max: 10,
      step: 1
    },
    {
      kind: "slider",
      key: "trRadius",
      label: "Initial Trust Radius Δ₀",
      min: 0.06,
      max: 0.42,
      step: 0.02,
      visibleWhen: (p) => String(p.mode ?? "naive") === "trmm"
    }
  ],
  presets: [
    {
      id: "naive-trap",
      label: "Naive R²=0.99 Trap",
      description:
        "High-frequency surrogate ripple tricks unconstrained gradient descent into adversarial geometry.",
      params: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 8,
        trRadius: 0.22
      }
    },
    {
      id: "sobolev-dino",
      label: "Shape-DINO / GANO",
      description:
        "Sobolev H¹ / Fréchet derivative supervision kills gradient ripples and aligns ∇Ĵ with ∇J.",
      params: {
        mode: "sobolev",
        sobolevWeight: 0.95,
        rippleFreq: 8,
        trRadius: 0.22
      }
    },
    {
      id: "trmm-safe",
      label: "TRMM + Conformal Shift",
      description:
        "Trust-Region Model Management verifies every step with ρ_k and adapts Δ_k under distribution shift.",
      params: {
        mode: "trmm",
        sobolevWeight: 0.45,
        rippleFreq: 8,
        trRadius: 0.24
      }
    }
  ],
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Jacobians & TRMM",
      body: "Simulating airflow over a single airplane wing in a full fluid solver can take hours. Yet finding the lowest-drag shape means testing thousands of wing candidates. In this lab, you will explore how engineers replace slow solvers with fast neural networks, why a `99%`-accurate network can still steer an optimizer into jagged useless wings, and how to fix that trap.",
      callout: "Why R² = 0.99 surrogates spawn jagged adversarial shapes, and how Sobolev Fréchet loss + Trust-Region Management fix inverse design.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-surrogate-airfoil",
      kicker: "Why Physical AI Cares",
      title: "Gradient-Based Wing Design With Neural Surrogates",
      body: "To speed up design, we train a fast **neural surrogate** $\\hat{J}(\\theta)$ to predict true physical drag $J(\\theta)$ from shape knobs $\\theta = (\\theta_1, \\theta_2)$. Once trained, an optimizer walks downhill on the surrogate using small steps $\\theta_{k+1} = \\theta_k - \\alpha \\nabla_\\theta \\hat{J}(\\theta_k)$, where $\\alpha > 0$ is the step size.\n\nLook at both panels on screen right now. On the left, two smooth **Hicks-Henne shape bumps** morph the wing's mid-section while keeping its nose and tail pinned, with dashed green marking the true target wing $\\theta^*$. On the right is the 2D drag map over $(\\theta_1, \\theta_2)$: blue shading shows smooth true drag $J(\\theta)$, while orange contours trace the neural surrogate $\\hat{J}(\\theta)$. Next, we uncover a hidden trap inside even a `99%`-accurate surrogate.",
      callout: "Left shows the live airfoil shaped by $(\\theta_1, \\theta_2)$; right compares smooth true physics $J(\\theta)$ against wavy surrogate contours $\\hat{J}(\\theta)$.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 6,
        trRadius: 0.22
      },
      visibleLayers: ["landscape", "airfoil"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-r2-trap",
      kicker: "The R² Accuracy Trap",
      title: "Why High-Accuracy Surrogates Spawn Jagged Wings",
      body: "Slide 1 overlaid wavy orange surrogate contours $\\hat{J}(\\theta)$ atop the smooth blue basin of true drag $J(\\theta)$. Standard machine learning benchmarks grade surrogates with **forward** $R^2 = 1 - \\operatorname{MSE}(\\hat{J}, J) / \\operatorname{Var}(J)$, where `1.0` means perfect value prediction. Check the HUD readout: forward $R^2$ sits above `0.99`.\n\nSo why does a `99%`-accurate surrogate still mislead gradient descent? Picture laying a thin corrugated sheet of tin over a smooth hillside. The tiny ripples of height $\\varepsilon = 0.03$ barely change the hill's elevation, so value error stays minuscule ($O(\\varepsilon^2)$) and $R^2$ stays above `0.99`.\n\nNow take the slope. Differentiating $\\hat{J}(\\theta) = J(\\theta) + \\varepsilon \\sin(\\omega\\pi\\theta)$ pulls the ripple frequency $\\omega$ straight out front:\n\n$\\nabla\\hat{J}(\\theta) = \\nabla J(\\theta) + \\varepsilon\\omega\\pi\\cos(\\omega\\pi\\theta)$\n\nDo a quick gut check: at $\\omega = 1$, the slope error is tiny; at $\\omega = 10$, the ripple slope is ten times steeper and can completely drown out the true hillside! That **neural surrogate artifact** corrupts the input Jacobian $\\nabla\\hat{J}$ even when value accuracy looks spotless. Next, we measure that slope mismatch with live descent arrows.",
      callout: "Tiny high-frequency ripples barely nudge forward $R^2$, yet differentiation multiplies their slope error by frequency $\\omega\\pi$.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 8,
        trRadius: 0.22
      },
      visibleLayers: ["landscape"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-arrows",
      kicker: "Gradient Alignment",
      title: "Misaligned Arrows Turn Smooth Wings Into High-Drag Ripples",
      body: "Slide 2 showed how differentiation multiplies tiny value ripples by frequency $\\omega\\pi$. Look at the two descent arrows anchored at design $\\theta_k$ on the right panel: green $-\\nabla J$ points downhill on true aerodynamic drag toward $\\theta^*$, while orange $-\\nabla\\hat{J}$ points where the neural surrogate steers the optimizer.\n\nTo score how well those two arrows agree, we compute their **gradient cosine similarity** $\\cos(\\nabla J, \\nabla\\hat{J}) = (\\nabla J \\cdot \\nabla\\hat{J}) / (\\|\\nabla J\\|\\,\\|\\nabla\\hat{J}\\|)$. Gut-check the landmarks: `+1` means exact alignment, `0` means stepping sideways, and negative values mean climbing uphill on true drag!\n\nWhenever $\\cos(\\nabla J, \\nabla\\hat{J})$ plunges below `0.5`, unconstrained descent dives into fake surrogate valleys and sculpts the red corrugated airfoil on the left. Keep artifact and physics separate: the corrugations are a surrogate blind-spot artifact, yet in real airflow wavy wing skins trigger physical boundary-layer separation and huge drag spikes. Next, we crush these ripples during training.",
      callout: "When $\\cos(\\nabla J, \\nabla\\hat{J})$ plunges below $0.5$, the orange arrow steers into wavy, high-drag adversarial airfoils.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 9,
        trRadius: 0.22
      },
      visibleLayers: ["landscape", "airfoil"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-sobolev",
      kicker: "Derivative Supervision",
      title: "Fixing Ripples With Sobolev Training, Shape-DINO, and GANO",
      body: "Slide 3 proved that matching drag values alone lets high-frequency slope errors survive. The fix is wonderfully direct: train the neural network to match both the hill's height and its slope at the same time. Adding a slope-error term weighted by $\\lambda_{\\text{Sob}} \\ge 0$ gives **Sobolev training** (in the $H^1$ norm):\n\n$\\mathcal{L}_{H^1} = \\|\\hat{J}(\\theta) - J(\\theta)\\|_2^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J}(\\theta) - \\nabla_\\theta J(\\theta)\\|_2^2$\n\nWhy does that extra term crush ripples so fast? Because squaring the slope error multiplies every ripple of frequency $\\omega$ by $\\omega^2$. At $\\omega = 10$, the derivative loss hits high-frequency wiggles `100` times harder than value loss does.\n\nWhere do true slope labels $\\nabla_\\theta J$ come from? **Adjoint solvers** compute exact sensitivities to all $D$ shape knobs in one reverse solve (costing $O(1)$ solves instead of $D + 1$ finite differences), and modern 3D models like **Shape-DINO** and **GANO** extend this to infinite-dimensional **Fréchet shape derivatives**. On screen, supervising slopes flattens the orange contours, snaps the orange arrow onto green $-\\nabla J$, and restores a smooth blue wing. Next, we handle cases where adjoint labels are unavailable.",
      callout: "Supervising slopes alongside values weights ripple errors by $\\omega^2$, flattening contours and snapping $-\\nabla\\hat{J}$ onto $-\\nabla J$.",
      presetPatch: {
        mode: "sobolev",
        sobolevWeight: 0.9,
        rippleFreq: 8,
        trRadius: 0.22
      },
      visibleLayers: ["landscape", "airfoil"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-trmm-cpc",
      kicker: "Runtime Guardrails",
      title: "Trust-Region Model Management and Conformal Shift",
      body: "Slide 4 cured ripples at training time with adjoint labels. Yet exact adjoints are often unavailable, and optimization naturally pushes $\\theta_k$ into **out-of-distribution (OOD)** shapes far from the training set where any surrogate starts guessing.\n\nTo stay safe at runtime, **Trust-Region Model Management (TRMM)** puts the optimizer on a leash. Each candidate step $s_k$ must stay inside the dashed purple **trust-region circle** $\\|s_k\\| \\le \\Delta_k$. We then check real physics at $\\theta_k + s_k$ and compute the **agreement ratio** $\\rho_k = (J(\\theta_k) - J(\\theta_k + s_k)) / (\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k))$: real drag drop divided by promised drag drop.\n\nGut-check $\\rho_k$: near `1.0`, the surrogate told the truth (accept the purple dot); below `0.2`, real physics delivered less than `20%` of the promise. TRMM then rejects the move (red `X`), shrinks leash radius $\\Delta_k$, and patches $\\hat{J}$ locally with a smooth **Radial Basis Function (RBF)** bump anchored at that true solve. Meanwhile, the bottom-left bar tracks a **weighted conformal uncertainty band** $\\pm q_{\\text{CPC}}$ that widens from purple into amber as shift $\\|\\theta_k - \\theta_0\\|$ grows. Next, you will put all four mechanisms to the test.",
      callout: "Purple dots accept verified improvements; red X markers reject false surrogate valleys and anchor local RBF residual repairs.",
      presetPatch: {
        mode: "trmm",
        sobolevWeight: 0.45,
        rippleFreq: 8,
        trRadius: 0.24
      },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "r2-lies",
      title: "Why R² = 0.99 Lies to Optimizers",
      body: "On screen right now, the 2D surrogate landscape starts with gentle low-frequency error (`R² > 0.99`). As a result, the orange surrogate descent arrow $-\\nabla\\hat{J}$ closely tracks green true physics $-\\nabla J$, with cosine similarity near `1.0`.\n\nA benchmark team inspects this readout and argues that any neural surrogate holding forward $R^2 > 0.99$ across the design space must provide trustworthy descent directions for gradient-based optimization.\n\nTest their claim on the live landscape by finding a surrogate regime where forward $R^2$ remains above `0.99` even as $-\\nabla\\hat{J}$ rotates sharply away from $-\\nabla J$.",
      tryPrompt:
        "Falsify the high-R² sufficiency claim by finding a surrogate regime where forward R² stays above 0.99 while the orange descent arrow twists away from green true physics.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 2,
        trRadius: 0.22
      },
      visibleControls: ["rippleFreq"],
      visibleLayers: ["landscape"],
      focusHandles: ["theta"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the high-R² reliability claim by exposing severe gradient misalignment while forward R² stays above 0.99",
        hint: "In $\\hat{J}(\\theta) = J(\\theta) + \\varepsilon\\sin(\\omega\\pi\\theta)$, which parameter multiplies straight into the derivative $\\nabla\\hat{J}$ without appreciably hurting average squared value error?",
        check: (_sim, params) => Number(params.rippleFreq ?? 2) >= 8,
        progressText: (sim, params) => {
          const freq = Number(params.rippleFreq ?? 2);
          const eff = getEffectiveSobolev(params);
          const r2 = computeSurrogateR2(freq, eff);
          const cosG = gradientCosine(sim.theta.x, sim.theta.y, freq, eff);
          return `Ripple ω = ${freq} · R² = ${r2.toFixed(3)} · cos(∇J, ∇Ĵ) = ${cosG.toFixed(2)}`;
        },
        insight:
          "Differentiating tiny oscillatory errors amplifies their amplitude by frequency $\\omega$, rotating descent directions without hurting $R^2$."
      },
      whyExplanation:
        "You just refuted the benchmark team's claim. Raising spatial ripple frequency $\\omega$ leaves the average squared value error $\\varepsilon^2 / 2$ virtually unchanged, so forward $R^2$ stays above `0.99`.\n\nDifferentiation, however, multiplies ripple amplitude $\\varepsilon$ by wavenumber $\\omega\\pi$, lifting derivative error energy by $\\omega^2\\pi^2$. Once $\\varepsilon\\omega\\pi$ rivals $\\|\\nabla J\\|$, the surrogate arrow spins sideways or even uphill. The engineering lesson is clear: value-only test metrics never certify a surrogate for inverse design.",
      takeaway:
        "Forward R² measures only L² value error and stays blind to high-frequency ripples whose Jacobian errors grow linearly with wavenumber ω.",
      formalization: {
        label: "Jacobian Error Amplification",
        formula:
          "\\hat{J}(\\theta) = J(\\theta) + \\varepsilon\\sin(\\omega\\pi\\theta) \\implies \\|\\nabla\\hat{J}(\\theta) - \\nabla J(\\theta)\\| \\sim \\varepsilon\\omega\\pi",
        note: "Forward $L^2$ error ignores spatial frequency $\\omega$, whereas taking derivatives multiplies tiny value ripples by $\\omega$.",
        citations: ["czarnecki2017"]
      }
    },
    {
      id: "adversarial-geom",
      title: "Hicks-Henne Deformation & Adversarial Ripples",
      bridgePages: [
        {
          id: "bridge-landscape-to-airfoil",
          kicker: "Concept Bridge",
          title: "Connecting Design Coordinates to a Live Airfoil Shape",
          body: "Step 1 exposed how high-frequency surrogate ripples rotate descent arrows on the abstract $(\\theta_1, \\theta_2)$ cost map. Now the left panel reveals the physical airplane wing controlled by those exact two coordinates.\n\nEach coordinate scales a smooth **Hicks-Henne bump function** $b_k(x) = [\\sin(\\pi x^{\\ln(0.5)/\\ln x_k})]^w$, which adjusts mid-chord thickness around peak $x_k \\in (0, 1)$ while pinning the nose ($x = 0$) and tail ($x = 1$). Linking parameter space to geometry lets us watch what happens to a real wing when an optimizer trusts a noisy neural Jacobian. Next, explore this corrugated landscape to see how misaligned arrows create physical shape failure.",
          callout: "The dashed green outline marks the target optimal wing $\\theta^*$; the solid outline shows your live surrogate-driven shape.",
          presetPatch: {
            mode: "naive",
            sobolevWeight: 0.0,
            rippleFreq: 10,
            trRadius: 0.22
          },
          visibleLayers: ["landscape", "airfoil"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the surrogate carries high-frequency ripples while the left panel renders the wing built from our two Hicks-Henne parameters $\\theta_k$. Notice that the airfoil turns red and corrugated wherever the orange surrogate arrow diverges from green true physics.\n\nA newcomer sees those wavy bumps and wonders whether the optimizer discovered a clever golf-ball-like drag-reduction trick in real airflow, or whether the waves are purely a neural blind-spot artifact.\n\nDrag handle $\\theta_k$ across different regions of the contour map to see where $\\cos(\\nabla J, \\nabla\\hat{J})$ collapses or turns negative, then diagnose the failure in the Concept Check.",
      tryPrompt:
        "Explore design handle θ_k across the contour landscape to locate regions where gradient alignment flips negative and corrugates the wing, then answer the Concept Check.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 10,
        trRadius: 0.22
      },
      visibleControls: ["rippleFreq"],
      visibleLayers: ["landscape", "airfoil"],
      focusHandles: ["theta"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "At a candidate wing $\\theta_k$ where forward surrogate $R^2 = 0.995$, an optimizer records $\\cos(\\nabla J, \\nabla\\hat{J}) = -0.35$ and sculpts wavy surface ripples. A teammate claims that because $R^2 = 0.995$, true aerodynamic drag $J(\\theta)$ must still be decreasing along $-\\nabla\\hat{J}$. What is the flaw in their claim?",
        options: [
          "Negative gradient cosine means $-\\nabla\\hat{J}$ points at an obtuse angle to $-\\nabla J$, so descending the surrogate's $\\varepsilon\\omega\\pi$ ripple valleys actually climbs uphill on true drag $J(\\theta)$ while creating unphysical surface waves.",
          "Forward $R^2 = 0.995$ guarantees true drag decreases, and the waves arise only because Hicks-Henne bumps are discontinuous at the nose.",
          "Cosine similarity of $-0.35$ merely means the optimizer stepped `35%` slower toward the true optimum $\\theta^*$.",
          "Negative cosine similarity occurs only when the true physics landscape $J(\\theta)$ is non-differentiable."
        ],
        correctIndex: 0,
        hint: "What is the sign of the directional derivative $\\nabla J \\cdot (-\\nabla\\hat{J})$ when $\\cos(\\nabla J, \\nabla\\hat{J}) = -0.35 < 0$?",
        explanation:
          "For a small step $\\theta_{k+1} = \\theta_k - \\alpha\\nabla\\hat{J}$, the first-order change in true drag is $\\Delta J \\approx -\\alpha \\nabla J \\cdot \\nabla\\hat{J} = -\\alpha\\|\\nabla J\\|\\|\\nabla\\hat{J}\\|\\cos(\\nabla J, \\nabla\\hat{J})$. When the cosine is negative, $\\Delta J > 0$: the optimizer actively increases real aerodynamic drag while chasing fake surrogate valleys."
      },
      whyExplanation:
        "You just linked negative gradient cosine similarity directly to adversarial wing geometry. Whenever $\\cos(\\nabla J, \\nabla\\hat{J}) < 0$, taking a small downhill step on $\\hat{J}$ produces $\\Delta J > 0$ on true drag.\n\nInstead of discovering aerodynamic magic, the optimizer actively exploits high-frequency surrogate blind spots and pumps corrugated waves into the wing skin. In real airflow, those corrugations trigger boundary-layer separation and drive drag sharply upward.",
      takeaway:
        "When surrogate ripple slopes drive $\\cos(\\nabla J, \\nabla\\hat{J}) < 0$, unconstrained gradient descent climbs uphill on true physics drag while sculpting adversarial wing corrugations.",
      formalization: {
        label: "Hicks-Henne Bump Parameterization",
        formula:
          "b_k(x) = \\left[\\sin\\!\\left(\\pi x^{\\ln(0.5)/\\ln x_k}\\right)\\right]^w, \\quad x \\in (0, 1)",
        note: "Here $x_k \\in (0, 1)$ sets the bump peak location along the chord and exponent $w$ controls bump sharpness; endpoints $x=0,1$ stay fixed while misaligned surrogate gradients excite mid-chord oscillations.",
        citations: ["czarnecki2017"]
      }
    },
    {
      id: "sobolev-dino-gano",
      title: "Sobolev, Shape-DINO & GANO Gradient Alignment",
      body: "Step 2 showed how value-only surrogates sculpt corrugated wings. Now we enter the derivative-supervised training view from Slide 4, starting at zero derivative weight where orange contours still wobble and the red wing stays corrugated.\n\nA skeptic argues that matching scalar drag values tightly is already enough, and that adding a derivative penalty cannot selectively damp high-frequency ripples any better than standard $L^2$ loss.\n\nPut that skepticism to the test by exploring derivative supervision until the surrogate contours smooth out, the orange descent arrow realigns with green $-\\nabla J$, and the wing recovers its smooth blue profile.",
      tryPrompt:
        "Test the skeptic's claim by restoring strong gradient alignment between the surrogate and true physics so adversarial wing corrugations vanish.",
      presetPatch: {
        mode: "sobolev",
        sobolevWeight: 0.0,
        rippleFreq: 8,
        trRadius: 0.22
      },
      visibleControls: ["sobolevWeight", "rippleFreq"],
      visibleLayers: ["landscape", "airfoil"],
      focusHandles: ["theta"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Restore strong gradient alignment between the surrogate and true physics so adversarial wing ripples disappear",
        hint: "In $\\mathcal{L}_{H^1} = \\|\\hat{J} - J\\|_2^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J} - \\nabla_\\theta J\\|_2^2$, which weight directly penalizes the $\\omega^2$-amplified slope mismatch?",
        check: (_sim, params) => Number(params.sobolevWeight ?? 0) >= 0.6,
        progressText: (sim, params) => {
          const w = Number(params.sobolevWeight ?? 0);
          const cosG = gradientCosine(
            sim.theta.x,
            sim.theta.y,
            Number(params.rippleFreq ?? 8),
            getEffectiveSobolev(params)
          );
          return `Sobolev weight λ = ${w.toFixed(2)} · cos(∇J, ∇Ĵ) = ${cosG.toFixed(2)}`;
        },
        insight:
          "Penalizing Jacobian errors during training suppresses high-frequency ripples and aligns surrogate descent with true adjoints."
      },
      whyExplanation:
        "You just refuted the skeptic's claim via Sobolev $H^1$ supervision. Because the slope residual $\\|\\nabla_\\theta\\hat{J} - \\nabla_\\theta J\\|_2^2$ weights each error frequency by $\\omega^2\\pi^2$, raising $\\lambda_{\\text{Sob}}$ selectively crushes high-frequency wiggles that $L^2$ value loss ignores, snapping $-\\nabla\\hat{J}$ onto true adjoint descent $-\\nabla J$.\n\nThe practical tradeoff is dataset cost: Sobolev, Shape-DINO, and GANO training require adjoint PDE solvers (or differentiable physics backends) to supply exact derivative labels alongside scalar drag values.",
      takeaway:
        "Sobolev and Fréchet derivative supervision penalizes ripple modes by ω² to align surrogate descent with true adjoints, at the cost of requiring derivative labels during training.",
      formalization: {
        label: "Sobolev H¹ & Fréchet Derivative Loss",
        formula:
          "\\mathcal{L}_{H^1} = \\|\\hat{J}(\\theta) - J(\\theta)\\|_2^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J}(\\theta) - \\nabla_\\theta J(\\theta)\\|_2^2",
        note: "Supervising input Jacobians or infinite-dimensional Fréchet shape derivatives drives $\\cos(\\nabla J, \\nabla\\hat{J}) \\to 1$.",
        citations: ["czarnecki2017", "shapedino2026", "gano2026"]
      }
    },
    {
      id: "trmm-conformal",
      title: "TRMM RBF Correction & Conformal Radius",
      bridgePages: [
        {
          id: "bridge-sobolev-to-trmm",
          kicker: "Concept Bridge",
          title: "Staying Safe When Exact Adjoint Labels Are Scarce",
          body: "Step 3 suppressed ripples at training time using derivative labels. In many industrial solvers, exact adjoints are unavailable, and optimization deliberately pushes $\\theta_k$ outside its training cloud where even well-trained surrogates lose fidelity.\n\n**Trust-Region Model Management (TRMM)** protects runtime optimization by confining each trial step $s_k$ inside the dashed purple circle $\\|s_k\\| \\le \\Delta_k$ and verifying real drag reduction via $\\rho_k = (J(\\theta_k) - J(\\theta_k + s_k)) / (\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k))$. Rejected moves ($\\rho_k < 0.2$) shrink $\\Delta_k$ and patch the surrogate locally with smooth Gaussian RBF bumps, while weighted conformal band $\\pm q_{\\text{CPC}}$ tracks OOD drift. Next, test how the starting trust radius interacts with rejections on an imperfect surrogate.",
          callout: "Purple dots mark accepted physics wins; red X markers reject misleading steps and anchor local RBF surrogate repairs.",
          presetPatch: {
            mode: "trmm",
            sobolevWeight: 0.25,
            rippleFreq: 8,
            trRadius: 0.28
          },
          visibleLayers: ["landscape", "airfoil", "trmm"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, TRMM runs on an imperfect surrogate with weak derivative supervision and default starting trust circle $\\Delta_0 = 0.28$. Meanwhile, the bottom-left conformal shift bar monitors $\\pm q_{\\text{CPC}}$ as $\\theta_k$ drifts away from $\\theta_0$.\n\nAn engineer argues that with a rippled surrogate, changing the starting trust-region scale is pointless because an inaccurate model will either stall immediately or keep stepping into false valleys.\n\nPut that claim to the test by exploring a different initial trust-region scale across multiple verified iterations and watching how red rejections, radius adaptation, and local RBF patches steer $\\theta_k$ toward $\\theta^*$.",
      tryPrompt:
        "Test an alternative initial trust-region scale across multiple verified TRMM iterations to evaluate whether an imperfect surrogate stalls or adapts toward θ*.",
      presetPatch: {
        mode: "trmm",
        sobolevWeight: 0.25,
        rippleFreq: 8,
        trRadius: 0.28
      },
      visibleControls: ["trRadius", "sobolevWeight", "mode"],
      visibleLayers: ["landscape", "airfoil", "trmm"],
      focusHandles: ["theta"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Evaluate an alternative starting trust-region scale over at least three verified TRMM iterations",
        hint: "How does changing the initial search circle $\\Delta_0$ alter the first trial step $s_k$, and what happens to $\\Delta_k$ and the local surrogate contours whenever $\\rho_k < 0.2$?",
        check: (sim, params) =>
          sim.iter >= 3 && Math.abs(Number(params.trRadius ?? 0.28) - 0.28) >= 0.02,
        progressText: (sim, params) =>
          `TRMM steps: ${sim.iter} · Start radius Δ₀ = ${Number(params.trRadius ?? 0.28).toFixed(2)} · RBF repairs = ${sim.rbfCorrections.length}`,
        insight:
          "Rejecting inaccurate surrogate steps shrinks $\\Delta_k$ and fits a local RBF residual so the next step tracks true $J(\\theta)$."
      },
      whyExplanation:
        "You just saw why TRMM neither stalls permanently nor chases false valleys on an imperfect surrogate. Whenever a trial move inside $\\Delta_k$ fails physics verification ($\\rho_k < 0.2$), TRMM rejects the step, contracts $\\Delta_k$, and recycles that true solve into a local Gaussian RBF residual patch so the surrogate matches reality right where it erred.\n\nMeanwhile, $\\pm q_{\\text{CPC}}$ widens honestly as shift $\\|\\theta_k - \\theta_0\\|$ grows. The engineering tradeoff is paying one true-solver verification per outer step in exchange for provable first-order convergence.",
      takeaway:
        "TRMM combines physics-verified acceptance ratios, adaptive trust radii, and local RBF repairs to guarantee safe convergence at the cost of one true solve per outer step.",
      formalization: {
        label: "Trust-Region Ratio & Conformal Shift",
        formula:
          "\\rho_k = \\frac{J(\\theta_k) - J(\\theta_k + s_k)}{\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)}, \\quad \\text{reject if } \\rho_k < \\eta_1 = 0.2",
        note: "Rejected evaluations feed a local Gaussian RBF surrogate correction while weighted conformal bounds widen under out-of-distribution drift.",
        citations: ["alexandrov1998", "prinster2026cpc", "tibshirani2019"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab22-q1-omega-amplification",
      title: "Spectral Scaling of Surrogate Jacobian Error",
      question:
        "A surrogate carries error $e(\\theta) = \\varepsilon \\sin(\\omega\\pi\\theta)$ with fixed amplitude $\\varepsilon = 0.02$. If spatial wavenumber $\\omega$ triples from $3$ to $9$, how do the mean-squared value error $\\|e\\|_{L^2}^2$ and the mean-squared gradient error $\\|\\nabla e\\|_{L^2}^2$ each change?",
      options: [
        "Both value error and gradient error increase by a factor of `9x`.",
        "Value error stays unchanged at $\\varepsilon^2 / 2$, whereas gradient error multiplies by `9x` because $\\|\\nabla e\\|_{L^2}^2 \\propto \\omega^2 \\varepsilon^2$.",
        "Value error shrinks by `3x` while gradient error increases by `3x`.",
        "Both stay unchanged because the peak amplitude $\\varepsilon = 0.02$ never changed."
      ],
      correctIndex: 1,
      hint: "Compute $\\frac{d}{d\\theta}[\\varepsilon\\sin(\\omega\\pi\\theta)]$ and then square both the value error and the slope error: what power of $\\omega$ appears in each?",
      explanation:
        "Averaged over full periods, $\\langle e^2 \\rangle = \\varepsilon^2 / 2$ is completely independent of $\\omega$, keeping forward $R^2$ unchanged. Differentiating gives $\\nabla e = \\varepsilon\\omega\\pi\\cos(\\omega\\pi\\theta)$, whose squared error scales as $\\omega^2$: tripling $\\omega$ multiplies $\\|\\nabla e\\|_{L^2}^2$ by $3^2 = 9$.",
      presetPatch: { mode: "naive", sobolevWeight: 0.0, rippleFreq: 8, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab22-q2-cosine-sign",
      title: "First-Order Drag Change Under Negative Cosine",
      question:
        "At airfoil design $\\theta_k$, true gradient magnitude is $\\|\\nabla J\\| = 1.0$, surrogate gradient magnitude is $\\|\\nabla\\hat{J}\\| = 1.0$, and $\\cos(\\nabla J, \\nabla\\hat{J}) = -0.40$. For a small unconstrained descent step $\\theta_{k+1} = \\theta_k - \\alpha\\nabla\\hat{J}$ with $\\alpha = 0.05$, what happens to true drag $J$ and surrogate drag $\\hat{J}$?",
      options: [
        "Both true drag $J$ and surrogate drag $\\hat{J}$ decrease by approximately $0.05$.",
        "True drag $J$ stays unchanged because the step is orthogonal to the drag contours.",
        "Surrogate drag $\\hat{J}$ drops by roughly $0.05$, while true drag $J$ increases by roughly $+0.02$ (stepping uphill against real physics).",
        "Surrogate drag $\\hat{J}$ rises by $+0.05$, while true drag $J$ drops by $-0.02$."
      ],
      correctIndex: 2,
      hint: "Evaluate the two first-order expansions $\\Delta\\hat{J} \\approx -\\alpha\\|\\nabla\\hat{J}\\|^2$ and $\\Delta J \\approx -\\alpha \\nabla J \\cdot \\nabla\\hat{J}$ using $\\cos(\\nabla J, \\nabla\\hat{J}) = -0.40$?",
      explanation:
        "Stepping along $-\\nabla\\hat{J}$ always decreases the surrogate ($\\Delta\\hat{J} \\approx -0.05 \\times 1^2 = -0.05$). On true physics, $\\Delta J \\approx -0.05 \\times (1)(1)(-0.40) = +0.02 > 0$, meaning the optimizer climbs uphill on real drag while believing it improved.",
      presetPatch: { mode: "naive", sobolevWeight: 0.0, rippleFreq: 10, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab22-q3-sobolev-loss",
      title: "Adjoint Scaling vs Finite Differences for Sobolev Labels",
      question:
        "An aerospace team parameterizes a 3D wing with $D = 200$ shape variables and wants exact gradient labels $\\nabla_\\theta J$ to train a Sobolev/Shape-DINO surrogate. A colleague argues that generating derivative labels must cost `201` CFD solves per training wing. What is wrong with their cost estimate?",
      options: [
        "Sobolev training requires only `2` finite-difference perturbations regardless of dimension $D$.",
        "Sobolev training computes true labels $\\nabla_\\theta J$ by differentiating the neural surrogate itself with zero CFD solves.",
        "Forward $R^2$ automatically supplies exact input gradients once $D > 100$.",
        "Solving one linear adjoint PDE per wing returns the entire $200$-component gradient $\\nabla_\\theta J$ at cost independent of $D$, roughly `1x` to `2x` a forward CFD solve instead of `201x`."
      ],
      correctIndex: 3,
      hint: "In $\\nabla_\\theta J = \\partial J/\\partial\\theta - \\psi^T (\\partial R/\\partial\\theta)$, how many times must the linear adjoint system for $\\psi$ be solved for a single scalar objective $J$?",
      explanation:
        "Finite differences scale as $D + 1 = 201$ solves per wing, which is intractable in high dimensions. The adjoint method solves a single linear system $(\\partial R/\\partial u)^T \\psi = (\\partial J/\\partial u)^T$ for one scalar cost $J$, yielding all $D$ shape sensitivities in $O(1)$ PDE solves.",
      presetPatch: { mode: "sobolev", sobolevWeight: 0.9, rippleFreq: 8, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab22-q4-trmm-rho",
      title: "Evaluating TRMM Agreement Ratio ρ_k",
      question:
        "During TRMM optimization, the surrogate predicts drag will fall from $\\hat{J}(\\theta_k) = 0.80$ to $\\hat{J}(\\theta_k + s_k) = 0.60$, while the true CFD solver reports $J(\\theta_k) = 0.80$ and $J(\\theta_k + s_k) = 0.78$. With acceptance threshold $\\eta_1 = 0.2$, what is $\\rho_k$ and how does TRMM respond?",
      options: [
        "$\\rho_k = 0.02 / 0.20 = 0.10 < 0.2$, so TRMM rejects the step, contracts $\\Delta_k$, and anchors a local RBF residual correction at $\\theta_k + s_k$ so that true CFD evaluation is not wasted.",
        "$\\rho_k = 0.10 > 0$, so TRMM accepts the step and expands $\\Delta_k$ because true drag still decreased slightly.",
        "$\\rho_k = 0.20 / 0.02 = 10.0$, so TRMM doubles $\\Delta_k$ immediately.",
        "$\\rho_k = 0.10 < 0.2$, so TRMM discards the true CFD solve completely and takes the exact same step again."
      ],
      correctIndex: 0,
      hint: "Compute the ratio of actual reduction $J(\\theta_k) - J(\\theta_k + s_k)$ to predicted reduction $\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)$ and compare against $\\eta_1 = 0.2$?",
      explanation:
        "Actual reduction is $0.80 - 0.78 = 0.02$ against predicted reduction $0.80 - 0.60 = 0.20$, giving $\\rho_k = 0.10 < 0.2$. Because the surrogate overstated gain by `10x`, TRMM rejects the move, shrinks $\\Delta_k$, and incorporates $J(\\theta_k + s_k) = 0.78$ into a local Gaussian RBF residual patch.",
      presetPatch: { mode: "trmm", sobolevWeight: 0.35, rippleFreq: 8, trRadius: 0.24 },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      hudIndices: [1, 2]
    },
    {
      id: "lab22-q5-conformal-ood",
      title: "Why Standard Conformal Calibration Fails Under Optimization Drift",
      question:
        "Why does TRMM pair its trust region with **weighted** conformal bounds ($\\pm q_{\\text{CPC}}$) rather than standard unweighted split conformal calibration during closed-loop inverse design?",
      options: [
        "Standard split conformal bounds cannot be evaluated on two-dimensional parameter spaces.",
        "Inverse optimization deliberately pushes $\\theta_k$ away from the training distribution, violating exchangeability; density-ratio reweighting widens $\\pm q_{\\text{CPC}}$ dynamically as shift $\\|\\theta_k - \\theta_0\\|$ grows.",
        "Weighted conformal calibration guarantees forward $R^2$ stays above `0.999` even outside the training domain.",
        "Standard split conformal bounds shrink to zero whenever true physics verification is enabled."
      ],
      correctIndex: 1,
      hint: "What statistical assumption between calibration and test points is broken as soon as an optimizer actively searches for novel low-drag shapes away from $\\theta_0$?",
      explanation:
        "Standard split conformal prediction guarantees coverage only when test and calibration points are exchangeable. Because inverse optimization actively steers $\\theta_k$ into novel out-of-distribution shapes, weighted conformal prediction reweights calibration residuals under covariate shift so $\\pm q_{\\text{CPC}}$ widens honestly as shift increases.",
      presetPatch: { mode: "trmm", sobolevWeight: 0.45, rippleFreq: 8, trRadius: 0.24 },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-22-intro-1",
      slideIds: ["intro-0-overview", "intro-1-surrogate-airfoil"],
      title: "PDE-Constrained Inverse Design & First-Order Consistency Requirements",
      category: "systems",
      formula: "\\theta^* = \\arg\\min_{\\theta \\in \\Theta} J(u(\\theta), \\theta) \\quad \\text{s.t.} \\quad R(u(\\theta), \\theta) = 0",
      markdown:
        "In PDE-constrained aerodynamic shape optimization, evaluating drag $J(u(\\theta), \\theta)$ requires solving a nonlinear state equation $R(u, \\theta) = 0$ (such as RANS Navier-Stokes) on a morphed mesh [@giles2000]. Replacing $J$ with an autodiff neural surrogate $\\hat{J}(\\theta)$ cuts evaluation latency from hours to milliseconds, yet classical surrogate-optimization theory [@alexandrov1998] proves that converging to a true Karush-Kuhn-Tucker stationary point of $J$ requires **first-order consistency** ($\\hat{J}(\\theta_k) = J(\\theta_k)$ and $\\nabla\\hat{J}(\\theta_k) = \\nabla J(\\theta_k)$), not merely low average $L^2$ test error.",
      citations: ["giles2000", "alexandrov1998"]
    },
    {
      id: "dd-22-intro-2",
      slideId: "intro-2-r2-trap",
      title: "Spectral Amplification: Unboundedness of the Differentiation Operator in L²",
      category: "theory",
      formula: "\\hat{J}(\\theta) = J(\\theta) + \\varepsilon\\sin(\\omega\\pi\\theta) \\implies \\frac{\\|\\nabla(\\hat{J} - J)\\|_{L^2}}{\\|\\hat{J} - J\\|_{L^2}} = \\omega\\pi \\xrightarrow{\\omega \\to \\infty} \\infty",
      markdown:
        "In functional analysis, differentiation $\\nabla : L^2 \\to L^2$ is an unbounded linear operator: arbitrarily small $L^2$ perturbations can produce arbitrarily large gradient perturbations [@czarnecki2017]. For residual $e(\\theta) = \\varepsilon\\sin(\\omega\\pi\\theta)$, the $L^2$ norm stays fixed at $\\varepsilon/\\sqrt{2}$ (leaving $R^2 > 0.99$ when $\\varepsilon = 0.03$), while the $H^1$ semi-norm scales linearly as $\\omega\\pi\\varepsilon/\\sqrt{2}$. At $\\omega = 8$, peak slope error $\\varepsilon\\omega\\pi \\approx 0.75$ swamps $\\|\\nabla J\\|$ near the optimum, explaining why neural networks with low $L^2$ error still fail under input differentiation.",
      citations: ["czarnecki2017"]
    },
    {
      id: "dd-22-intro-3",
      slideId: "intro-3-arrows",
      title: "Adversarial Geometry as Input-Space Optimization Against Surrogate Blind Spots",
      category: "architecture",
      formula: "\\Delta J = J(\\theta_k - \\alpha\\nabla\\hat{J}) - J(\\theta_k) = -\\alpha\\|\\nabla J\\|\\,\\|\\nabla\\hat{J}\\|\\cos(\\nabla J, \\nabla\\hat{J}) + O(\\alpha^2)",
      markdown:
        "Optimizing a continuous design $\\theta$ directly against an unregularized neural surrogate is mathematically identical to generating adversarial examples in computer vision: gradient descent actively seeks high-wavenumber directions where $\\hat{J}(\\theta)$ underestimates true physics cost [@czarnecki2017; @shapedino2026]. Whenever $\\cos(\\nabla J, \\nabla\\hat{J}) < 0$, the first-order Taylor term flips strictly positive ($\\Delta J > 0$), so every step that lowers surrogate loss climbs uphill on real aerodynamic drag while exciting unmanufacturable surface corrugations.",
      citations: ["czarnecki2017", "shapedino2026"]
    },
    {
      id: "dd-22-intro-4",
      slideId: "intro-4-sobolev",
      title: "Sobolev H¹ Norms, Shape-DINO & Hilbert-Schmidt Fréchet Operator Losses",
      category: "architecture",
      formula: "\\mathcal{L}_{H^1} = \\|\\hat{J} - J\\|_{L^2}^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J} - \\nabla_\\theta J\\|_{L^2}^2, \\qquad \\|D\\mathcal{G}_\\theta - D\\mathcal{G}\\|_{\\text{HS}}^2 = \\sum_{m=1}^r \\|(D\\mathcal{G}_\\theta - D\\mathcal{G})v_m\\|^2",
      markdown:
        "Sobolev training [@czarnecki2017] supervises exact input Jacobians supplied by adjoint PDE solvers [@giles2000], penalizing Fourier error modes by $1 + \\lambda_{\\text{Sob}}\\omega^2\\pi^2$. Scaling to high-dimensional 3D meshes and B-Rep deformations makes forming full dense Jacobians prohibitive; Shape-DINO [@shapedino2026] and GANO [@gano2026] therefore project the infinite-dimensional Fréchet shape derivative $D\\mathcal{G}$ onto leading reduced-basis or eigen-deformation modes $v_m$ and match them in the Hilbert-Schmidt norm, cutting shape-gradient error dramatically while keeping training memory tractable.",
      citations: ["czarnecki2017", "giles2000", "shapedino2026", "gano2026"]
    },
    {
      id: "dd-22-intro-5",
      slideId: "intro-5-trmm-cpc",
      title: "Global Convergence of TRMM & Likelihood-Weighted Conformal Coverage",
      category: "systems",
      formula: "\\rho_k = \\frac{J(\\theta_k) - J(\\theta_k + s_k)}{\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)}, \\qquad \\Delta_{k+1} = \\begin{cases} \\gamma_{\\text{dec}} \\Delta_k & \\rho_k < \\eta_1 \\\\ \\gamma_{\\text{inc}} \\Delta_k & \\rho_k > \\eta_2 \\end{cases}",
      markdown:
        "Alexandrov's Trust-Region Model Management theorem [@alexandrov1998] guarantees global convergence ($\\liminf_k \\|\\nabla J(\\theta_k)\\| = 0$) with an approximate surrogate provided each step satisfies a Cauchy fraction of predicted decrease and the model is restored to first-order consistency whenever $\\rho_k < \\eta_1$. Because optimization trajectories violate i.i.d. exchangeability, pairing TRMM with weighted conformal calibration [@tibshirani2019] and Conformal Policy Control [@prinster2026cpc] reweights residuals by covariate-shift density ratios so uncertainty bounds widen honestly before surrogate extrapolation causes unsafe steps.",
      citations: ["alexandrov1998", "tibshirani2019", "prinster2026cpc"]
    },
    {
      id: "dd-22-step-1",
      slideId: "r2-lies",
      title: "Sobolev H¹ Energy Decomposition & Pre-Deployment Gradient Audits",
      category: "theory",
      formula: "\\|e\\|_{H^1}^2 = \\|e\\|_{L^2}^2 + \\|\\nabla e\\|_{L^2}^2 = \\frac{\\varepsilon^2}{2}\\big(1 + \\omega^2\\pi^2\\big)",
      markdown:
        "Decomposing the squared $H^1$ Sobolev norm of $e(\\theta) = \\varepsilon\\sin(\\omega\\pi\\theta)$ shows why $R^2$ is structurally blind to inverse-design failure: the value energy stays fixed at $\\varepsilon^2/2$ while derivative energy scales as $\\omega^2\\pi^2\\varepsilon^2/2$. In production Physical AI pipelines, auditing held-out gradient cosine similarity $\\cos(\\nabla J, \\nabla\\hat{J})$ and relative Jacobian Frobenius error against a small set of adjoint solves catches ripple pathologies before expensive closed-loop optimization ever launches [@czarnecki2017].",
      citations: ["czarnecki2017"]
    },
    {
      id: "dd-22-bridge-2",
      slideId: "bridge-landscape-to-airfoil",
      title: "Hicks-Henne Basis Conditioning & Physical Boundary-Layer Sensitivity",
      category: "theory",
      formula: "y(x) = y_{\\text{base}}(x) + \\sum_{k=1}^m \\theta_k \\left[\\sin\\!\\left(\\pi x^{\\ln(0.5)/\\ln x_k}\\right)\\right]^w, \\qquad b_k(0) = b_k(1) = 0",
      markdown:
        "Hicks-Henne bump functions vanish smoothly at $x = 0$ and $x = 1$ so leading and trailing edges stay watertight during aerodynamic shape morphing [@giles2000]. However, as bump count $m$ grows, adjacent peaks overlap strongly and the shape Gram matrix becomes ill-conditioned, letting noisy surrogate gradients excite alternating positive-negative bump weights. Physically, even millimeter-scale skin waviness induces adverse local pressure gradients that trip premature boundary-layer transition and separation drag.",
      citations: ["giles2000"]
    },
    {
      id: "dd-22-step-2",
      slideId: "adversarial-geom",
      title: "Why Naive Tikhonov Parameter Regularization Biases Optima vs Sobolev/TRMM",
      category: "systems",
      formula: "\\theta_{\\text{reg}}^* = \\arg\\min_\\theta \\; \\hat{J}(\\theta) + \\alpha_{\\text{reg}}\\|\\theta - \\theta_0\\|_2^2 \\neq \\theta^*",
      markdown:
        "A common workaround for adversarial corrugated shapes is adding a heavy Tikhonov penalty $\\alpha_{\\text{reg}}\\|\\theta - \\theta_0\\|_2^2$ or hard box limits around the baseline wing. While this suppresses ripples by preventing large excursions, it shifts the stationary condition to $\\nabla\\hat{J} + 2\\alpha_{\\text{reg}}(\\theta - \\theta_0) = 0$, permanently biasing designs away from the true low-drag optimum $\\theta^*$. Supervising derivatives via Sobolev/Fréchet losses [@czarnecki2017; @shapedino2026] or verifying steps with TRMM [@alexandrov1998] eliminates adversarial ripples while preserving unbiased convergence to $\\theta^*$.",
      citations: ["czarnecki2017", "shapedino2026", "alexandrov1998"]
    },
    {
      id: "dd-22-step-3",
      slideId: "sobolev-dino-gano",
      title: "Derivation of the Discrete Adjoint System & Dimension-Independent Cost",
      category: "architecture",
      formula: "\\frac{dJ}{d\\theta} = \\frac{\\partial J}{\\partial \\theta} - \\psi^T \\frac{\\partial R}{\\partial \\theta}, \\qquad \\left(\\frac{\\partial R}{\\partial u}\\right)^T \\psi = \\left(\\frac{\\partial J}{\\partial u}\\right)^T",
      markdown:
        "Differentiating the constraint $R(u(\\theta), \\theta) = 0$ gives $(\\partial R/\\partial u)(du/d\\theta) = -\\partial R/\\partial\\theta$; substituting $du/d\\theta$ into $dJ/d\\theta = \\partial J/\\partial\\theta + (\\partial J/\\partial u)(du/d\\theta)$ and factoring out the transposed linear solve yields the adjoint equation for Lagrange multiplier $\\psi$ [@giles2000]. Because $\\psi$ depends only on the scalar output $J$ and not on parameter dimension $D$, one adjoint solve supplies all $D$ gradient components simultaneously, making Sobolev and Fréchet operator datasets [@shapedino2026; @gano2026] vastly more sample-efficient per PDE solve than value-only training.",
      citations: ["giles2000", "shapedino2026", "gano2026"]
    },
    {
      id: "dd-22-bridge-4",
      slideId: "bridge-sobolev-to-trmm",
      title: "Gaussian RBF Residual Patching & Zero-/First-Order Model Consistency",
      category: "systems",
      formula: "\\hat{J}_{\\text{corr}}(\\theta) = \\hat{J}(\\theta) + \\sum_{m=1}^M c_m \\exp\\!\\left(-\\frac{\\|\\theta - \\theta^{(m)}\\|_2^2}{2\\ell^2}\\right), \\qquad \\Phi c = r",
      markdown:
        "Whenever TRMM rejects a candidate point $\\theta^{(m)}$, solving the small $M \\times M$ positive-definite Gram system $\\Phi c = r$ (where $r_m = J(\\theta^{(m)}) - \\hat{J}(\\theta^{(m)})$) fits a smooth Gaussian RBF residual correction that enforces exact zero-order consistency $\\hat{J}_{\\text{corr}}(\\theta^{(m)}) = J(\\theta^{(m)})$ [@alexandrov1998]. Choosing kernel lengthscale $\\ell$ comparable to $\\Delta_k$ repairs local surrogate curvature without corrupting global predictions, while adding small diagonal ridge jitter stabilizes $\\Phi$ when rejected iterates cluster tightly.",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-22-step-4",
      slideId: "trmm-conformal",
      title: "Weighted Conformal Prediction Under Closed-Loop Covariate Shift",
      category: "theory",
      formula: "w_i(\\theta) \\propto \\frac{p_{\\text{test}}(\\theta_i)}{p_{\\text{train}}(\\theta_i)}, \\qquad q_{\\text{CPC}}(\\theta) = \\operatorname{Quantile}_{1-\\alpha}\\!\\left(\\sum_{i=1}^n \\tilde{w}_i(\\theta)\\delta_{s_i} + \\tilde{w}_{n+1}(\\theta)\\delta_\\infty\\right)",
      markdown:
        "Standard split conformal prediction [@angelopoulos2021] loses its $1 - \\alpha$ coverage guarantee as soon as an optimizer pushes $\\theta_k$ away from the training distribution. Tibshirani et al. [@tibshirani2019] restored finite-sample coverage under covariate shift by reweighting calibration residuals $s_i = |J_i - \\hat{J}_i|$ by likelihood ratios $w_i(\\theta)$, and Conformal Policy Control [@prinster2026cpc] extends this to closed-loop decision policies. Notice the point mass $\\tilde{w}_{n+1}(\\theta)\\delta_\\infty$: once $\\theta_k$ drifts far enough out of distribution that $\\tilde{w}_{n+1} > \\alpha$, the quantile jumps cleanly to $\\infty$, forcing a true physics solve.",
      citations: ["angelopoulos2021", "tibshirani2019", "prinster2026cpc"]
    }
  ],
  initSim(params): JacobianOptSim {
    return initJacobianOptSim(
      Number(params.rippleFreq ?? 8),
      getEffectiveSobolev(params),
      Number(params.trRadius ?? 0.22)
    );
  },
  resetSim(sim, params) {
    const fresh = initJacobianOptSim(
      Number(params.rippleFreq ?? 8),
      getEffectiveSobolev(params),
      Number(params.trRadius ?? 0.22)
    );
    Object.assign(sim, fresh);
  },
  stepSim(sim, dt, params) {
    sim.stepAccum += dt;
    if (sim.stepAccum < 0.22) return;
    sim.stepAccum = 0;

    const mode = String(params.mode ?? "naive") as "naive" | "sobolev" | "trmm";
    const rippleFreq = Number(params.rippleFreq ?? 8);
    const sobolevWeight = Number(params.sobolevWeight ?? 0);
    stepJacobianOpt(sim, { mode, rippleFreq, sobolevWeight });
  },
  getHud(sim, params) {
    const mode = String(params.mode ?? "naive");
    const rippleFreq = Number(params.rippleFreq ?? 8);
    const effSob = getEffectiveSobolev(params);
    const r2 = computeSurrogateR2(rippleFreq, effSob);
    const cosG = gradientCosine(sim.theta.x, sim.theta.y, rippleFreq, effSob);
    const jTrue = trueObjective(sim.theta.x, sim.theta.y);
    const jPred =
      mode === "trmm" && sim.rbfCorrections.length > 0
        ? evalRbfCorrectedSurrogate(
            sim.theta.x,
            sim.theta.y,
            rippleFreq,
            effSob,
            sim.rbfCorrections,
            sim.rbfWeights
          ).value
        : surrogateObjective(sim.theta.x, sim.theta.y, rippleFreq, effSob);

    return [
      {
        label: "Forward R²",
        value: r2.toFixed(3),
        tone: "blue"
      },
      {
        label: "Grad cos(∇J,∇Ĵ)",
        value: cosG.toFixed(2),
        tone: cosG < 0.5 ? "red" : "green"
      },
      {
        label: "True J(θ)",
        value: jTrue.toFixed(3),
        tone: jTrue < 0.45 ? "green" : "ink"
      },
      {
        label: "Surrogate Ĵ",
        value: jPred.toFixed(3),
        tone: "orange"
      }
    ];
  },
  draw(ctx, safe, state) {
    const { sim, params, hoveredHandle, activeHandle } = state;
    if (sim.iter === 0) {
      sim.trRadius = Number(params.trRadius ?? 0.22);
    }
    const showAirfoil = hasLayer(state, "airfoil");
    lastShowAirfoilMap.set(sim, showAirfoil);
    const L = computeLayout(safe, showAirfoil);
    const mode = String(params.mode ?? "naive");
    const rippleFreq = Number(params.rippleFreq ?? 8);
    const effSob = getEffectiveSobolev(params);

    if (showAirfoil) {
      // 1. Left Panel: Airfoil / Duct Geometry
      const cosNow = gradientCosine(sim.theta.x, sim.theta.y, rippleFreq, effSob);
      const liveRipple =
        sim.iter > 0
          ? sim.adversarialRipple
          : mode === "naive"
            ? Math.min(1, Math.max(0.28, (1 - cosNow) * 0.65 + (1 - effSob) * 0.35))
            : Math.max(0, (1 - effSob) * 0.22);
      const isAdversarial = liveRipple > 0.25 && effSob < 0.6;
      drawPanelFrame(
        ctx,
        L.leftPanel.x,
        L.leftPanel.y,
        L.leftPanel.w,
        L.leftPanel.h,
        L.leftPanel.w < 420 ? "Airfoil Profile" : "Inverse-Designed Airfoil Profile",
        isAdversarial ? "CORRUGATED" : "SMOOTH",
        isAdversarial ? PALETTE.red : PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(L.leftInner.x, L.leftInner.y, L.leftInner.w, L.leftInner.h);
      ctx.clip();

      const compactLeft = L.leftInner.h < 125;
      const infoH = compactLeft ? Math.min(48, L.leftInner.h * 0.44) : Math.min(82, L.leftInner.h * 0.36);
      const infoY = L.leftInner.y + L.leftInner.h - infoH - 2;
      const afAreaH = Math.max(32, infoY - L.leftInner.y - 4);
      const afCx = L.leftInner.x + L.leftInner.w * 0.08;
      const afW = L.leftInner.w * 0.84;
      const afCy = L.leftInner.y + afAreaH * 0.56;
      const afScaleY = Math.min(afAreaH * 1.1, L.leftInner.h * 0.48);

      // Target optimal silhouette theta*
      const optAf = generateAirfoilProfile(THETA_STAR.x, THETA_STAR.y, 0, rippleFreq, 56);
      ctx.beginPath();
      optAf.upper.forEach((p, idx) => {
        const sx = afCx + p.x * afW;
        const sy = afCy - p.y * afScaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      for (let i = optAf.lower.length - 1; i >= 0; i--) {
        const p = optAf.lower[i];
        ctx.lineTo(afCx + p.x * afW, afCy - p.y * afScaleY);
      }
      ctx.closePath();
      ctx.strokeStyle = "rgba(27, 175, 122, 0.55)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Current design airfoil
      const curAf = generateAirfoilProfile(
        sim.theta.x,
        sim.theta.y,
        liveRipple,
        rippleFreq,
        72
      );
      ctx.beginPath();
      curAf.upper.forEach((p, idx) => {
        const sx = afCx + p.x * afW;
        const sy = afCy - p.y * afScaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      for (let i = curAf.lower.length - 1; i >= 0; i--) {
        const p = curAf.lower[i];
        ctx.lineTo(afCx + p.x * afW, afCy - p.y * afScaleY);
      }
      ctx.closePath();
      ctx.fillStyle = isAdversarial
        ? "rgba(227, 73, 72, 0.16)"
        : "rgba(42, 120, 214, 0.16)";
      ctx.fill();
      ctx.strokeStyle = isAdversarial ? PALETTE.red : PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Labels inside left panel (bottom card, non-overlapping)
      drawRoundedBox(ctx, L.leftInner.x + 2, infoY, L.leftInner.w - 4, infoH, 8, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      const lastRec = sim.history[sim.history.length - 1];
      const qCpc = lastRec?.conformalBand ?? 0.04;
      const shiftDist = Math.hypot(
        sim.theta.x - THETA_INIT.x,
        sim.theta.y - THETA_INIT.y
      );

      ctx.font = compactLeft
        ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textBaseline = "middle";

      if (compactLeft) {
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          `θ=(${sim.theta.x.toFixed(2)},${sim.theta.y.toFixed(2)})  Shift ${shiftDist.toFixed(2)}`,
          L.leftInner.x + 10,
          infoY + 13,
          L.leftInner.w * 0.62
        );
        ctx.fillStyle = qCpc > 0.09 ? PALETTE.amber : PALETTE.purple;
        ctx.textAlign = "right";
        ctx.fillText(
          `CPC ±${qCpc.toFixed(2)}`,
          L.leftInner.x + L.leftInner.w - 10,
          infoY + 13
        );
      } else {
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          `θ_k=(${sim.theta.x.toFixed(2)},${sim.theta.y.toFixed(2)})`,
          L.leftInner.x + 10,
          infoY + 15,
          L.leftInner.w * 0.52
        );
        ctx.fillStyle = PALETTE.green;
        ctx.textAlign = "right";
        ctx.fillText(
          `θ*=(${THETA_STAR.x.toFixed(2)},${THETA_STAR.y.toFixed(2)})`,
          L.leftInner.x + L.leftInner.w - 10,
          infoY + 15,
          L.leftInner.w * 0.44
        );
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "left";
        ctx.fillText(
          `Shift ||θ−θ₀||=${shiftDist.toFixed(2)} · CPC ±${qCpc.toFixed(2)}`,
          L.leftInner.x + 10,
          infoY + 34,
          L.leftInner.w - 20
        );
      }

      // Conformal shift bar with 0..0.16 scale and 0.09 warning tick
      const barX = L.leftInner.x + 10;
      const barW = Math.max(40, L.leftInner.w - 20);
      const barY = infoY + infoH - (compactLeft ? 18 : 24);
      drawRoundedBox(ctx, barX, barY, barW, 5, 2.5, { fill: "#e2e8f0" });
      drawRoundedBox(
        ctx,
        barX,
        barY,
        Math.min(barW, barW * (qCpc / 0.16)),
        5,
        2.5,
        { fill: qCpc > 0.09 ? PALETTE.amber : PALETTE.purple }
      );
      const warnX = barX + barW * (0.09 / 0.16);
      ctx.strokeStyle = PALETTE.amber;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(warnX, barY - 2);
      ctx.lineTo(warnX, barY + 7);
      ctx.stroke();

      ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "left";
      ctx.fillText("0", barX, barY + 12);
      ctx.fillStyle = PALETTE.amber;
      ctx.textAlign = "center";
      ctx.fillText("0.09 warn", warnX, barY + 12);
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.fillText("0.16", barX + barW, barY + 12);
      ctx.restore();
    }

    // 2. Right Panel: 2D Contour Landscape & Gradients
    drawPanelFrame(
      ctx,
      L.rightPanel.x,
      L.rightPanel.y,
      L.rightPanel.w,
      L.rightPanel.h,
      L.rightPanel.w < 420 ? "Design J(θ) vs Surrogate Ĵ(θ)" : "Design Landscape J(θ) vs Surrogate Ĵ(θ)",
      mode.toUpperCase(),
      PALETTE.purple
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(L.rightInner.x, L.rightInner.y, L.rightInner.w, L.rightInner.h);
    ctx.clip();

    // Background true J basin heatmap + orange surrogate iso-contours
    const gn = L.compact ? 24 : 32;
    const cell = L.plotBox.size / gn;
    const jHatGrid = new Float32Array((gn + 1) * (gn + 1));

    for (let iy = 0; iy < gn; iy++) {
      for (let ix = 0; ix < gn; ix++) {
        const t1 = -1 + (2 * (ix + 0.5)) / gn;
        const t2 = 1 - (2 * (iy + 0.5)) / gn;
        const jVal = trueObjective(t1, t2);
        const norm = Math.max(0, Math.min(1, (jVal - 0.22) / 2.2));
        ctx.fillStyle = `rgba(42, 120, 214, ${(0.04 + norm * 0.18).toFixed(3)})`;
        ctx.fillRect(
          L.plotBox.x + ix * cell,
          L.plotBox.y + iy * cell,
          cell + 0.6,
          cell + 0.6
        );
      }
    }

    // Evaluate J_hat (with RBF local residual correction when TRMM has rejected points) on vertices
    const useRbf = mode === "trmm" && sim.rbfCorrections.length > 0;
    for (let iy = 0; iy <= gn; iy++) {
      const t2 = 1 - (2 * iy) / gn;
      for (let ix = 0; ix <= gn; ix++) {
        const t1 = -1 + (2 * ix) / gn;
        jHatGrid[iy * (gn + 1) + ix] = useRbf
          ? evalRbfCorrectedSurrogate(
              t1,
              t2,
              rippleFreq,
              effSob,
              sim.rbfCorrections,
              sim.rbfWeights
            ).value
          : surrogateObjective(t1, t2, rippleFreq, effSob);
      }
    }
    const levels = L.compact ? [0.4, 0.85, 1.5] : [0.35, 0.55, 0.85, 1.25, 1.75];
    ctx.beginPath();
    ctx.strokeStyle = "rgba(235, 104, 52, 0.42)";
    ctx.lineWidth = 1.1;
    for (const lvl of levels) {
      for (let iy = 0; iy < gn; iy++) {
        for (let ix = 0; ix < gn; ix++) {
          const v00 = jHatGrid[iy * (gn + 1) + ix] - lvl;
          const v10 = jHatGrid[iy * (gn + 1) + ix + 1] - lvl;
          const v11 = jHatGrid[(iy + 1) * (gn + 1) + ix + 1] - lvl;
          const v01 = jHatGrid[(iy + 1) * (gn + 1) + ix] - lvl;
          const pts: Vec2[] = [];
          const x0 = L.plotBox.x + ix * cell;
          const y0 = L.plotBox.y + iy * cell;
          const edge = (va: number, vb: number, ax: number, ay: number, bx: number, by: number) => {
            if ((va >= 0 && vb < 0) || (va < 0 && vb >= 0)) {
              const t = va / (va - vb);
              pts.push({ x: ax + t * (bx - ax), y: ay + t * (by - ay) });
            }
          };
          edge(v00, v10, x0, y0, x0 + cell, y0);
          edge(v10, v11, x0 + cell, y0, x0 + cell, y0 + cell);
          edge(v11, v01, x0 + cell, y0 + cell, x0, y0 + cell);
          edge(v01, v00, x0, y0 + cell, x0, y0);
          if (pts.length >= 2) {
            ctx.moveTo(pts[0].x, pts[0].y);
            ctx.lineTo(pts[1].x, pts[1].y);
          }
        }
      }
    }
    ctx.stroke();

    // Plot border
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(L.plotBox.x, L.plotBox.y, L.plotBox.size, L.plotBox.size);

    const plotBounds = { x: L.plotBox.x, y: L.plotBox.y, w: L.plotBox.size, h: L.plotBox.size };

    // Optimum theta* marker
    const optScr = thetaToScreen(THETA_STAR, L);
    ctx.beginPath();
    ctx.arc(optScr.x, optScr.y, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.green;
    ctx.fill();
    drawPillLabel(ctx, "θ*", optScr.x + 18, optScr.y - 12, {
      color: PALETTE.green,
      border: PALETTE.green + "55",
      bounds: plotBounds
    });

    // Optimization trajectory trail
    if (sim.history.length > 1) {
      ctx.beginPath();
      sim.history.forEach((h, i) => {
        const p = thetaToScreen(h.theta, L);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.strokeStyle = "rgba(98, 80, 214, 0.72)";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      sim.history.forEach((h) => {
        const p = thetaToScreen(h.theta, L);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = h.accepted ? PALETTE.purple : PALETTE.red;
        ctx.fill();
      });
    }

    const curScr = thetaToScreen(sim.theta, L);

    // TRMM trust-region circle Delta_k
    if (mode === "trmm") {
      const rPx = (sim.trRadius / 2.0) * L.plotBox.size;
      ctx.save();
      ctx.beginPath();
      ctx.arc(curScr.x, curScr.y, rPx, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(98, 80, 214, 0.08)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.restore();
      drawPillLabel(
        ctx,
        `Δ=${sim.trRadius.toFixed(2)}`,
        curScr.x,
        Math.max(L.plotBox.y + 12, curScr.y - rPx - 10),
        {
          color: PALETTE.purple,
          border: PALETTE.purple + "55",
          bounds: plotBounds
        }
      );
    }

    // Rejected RBF surrogate correction anchor points in TRMM mode
    if (mode === "trmm" && sim.rbfCorrections.length > 0) {
      ctx.save();
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.6;
      for (const rbfPt of sim.rbfCorrections) {
        const rp = thetaToScreen(rbfPt.theta, L);
        ctx.beginPath();
        ctx.moveTo(rp.x - 4, rp.y - 4);
        ctx.lineTo(rp.x + 4, rp.y + 4);
        ctx.moveTo(rp.x + 4, rp.y - 4);
        ctx.lineTo(rp.x - 4, rp.y + 4);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Descent direction arrows: -nabla J (Green) and -nabla J_hat (Orange)
    const gTrue = trueGradient(sim.theta.x, sim.theta.y);
    const gSurr = useRbf
      ? evalRbfCorrectedSurrogate(
          sim.theta.x,
          sim.theta.y,
          rippleFreq,
          effSob,
          sim.rbfCorrections,
          sim.rbfWeights
        ).grad
      : surrogateGradient(sim.theta.x, sim.theta.y, rippleFreq, effSob);
    const arrowLen = Math.min(48, L.plotBox.size * 0.19);

    const drawGradArrow = (g: Vec2, color: string, label: string, offsetSign: number) => {
      const n = Math.hypot(g.x, g.y) || 1;
      // Screen y is inverted relative to theta_2
      const dx = (-g.x / n) * arrowLen;
      const dy = (g.y / n) * arrowLen;
      drawArrow(ctx, curScr.x, curScr.y, curScr.x + dx, curScr.y + dy, {
        color,
        lineWidth: 2.3,
        headLen: 7.5
      });
      drawPillLabel(
        ctx,
        label,
        curScr.x + dx * 1.15,
        curScr.y + dy * 1.15 + offsetSign * 10,
        {
          color,
          border: color + "55",
          font: L.compact ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace' : undefined,
          bounds: plotBounds
        }
      );
    };

    drawGradArrow(gTrue, PALETTE.green, "-∇J", -1);
    drawGradArrow(gSurr, PALETTE.orange, "-∇Ĵ", 1);

    // Draggable handle at theta_k
    if (isHandleFocused(state, "theta")) {
      drawDragHandle(
        ctx,
        {
          id: "theta",
          x: curScr.x,
          y: curScr.y,
          radius: L.compact ? 7.5 : 8.5,
          label: "θ_k"
        },
        {
          hovered: hoveredHandle === "theta",
          active: activeHandle === "theta",
          accent: PALETTE.purple,
          labelOffsetY: 18,
          bounds: plotBounds
        }
      );
    }

    // Compact legend below plotBox (never overlapping curves)
    const legendY = L.plotBox.y + L.plotBox.size + 10;
    if (legendY + 6 <= L.rightInner.y + L.rightInner.h) {
      drawPillLabel(
        ctx,
        mode === "trmm"
          ? "Blue=True J · Orange=Ĵ · ✕=Rejected (ρ<0.2) RBF"
          : "Blue=True J(θ) · Orange=Surrogate Ĵ(θ)",
        L.rightInner.cx,
        legendY,
        {
          font: '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          color: PALETTE.sub,
          bg: "#f8fafc",
          border: PALETTE.line,
          bounds: L.rightInner
        }
      );
    }

    ctx.restore();
  },
  getHandles(safe, state) {
    if (!isHandleFocused(state, "theta")) return [];
    const showAirfoil = hasLayer(state, "airfoil");
    const L = computeLayout(safe, showAirfoil);
    const p = thetaToScreen(state.sim.theta, L);
    return [{ id: "theta", x: p.x, y: p.y, radius: 9 }];
  },
  onDrag(handleId, ctx, sim) {
    if (handleId !== "theta") return;
    const showAirfoil = lastShowAirfoilMap.get(sim) ?? true;
    const L = computeLayout(ctx.safe, showAirfoil);
    sim.theta = screenToTheta(ctx.x, ctx.y, L);
  },
  Inspector: AdversarialJacobianInspector
};
