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
      id: "intro-1-surrogate-airfoil",
      kicker: "Why Physical AI Cares",
      title: "Gradient-Based Wing Design With Neural Surrogates",
      body: "Testing a single airplane wing shape in a wind tunnel or full fluid-dynamics simulator can take hours. To explore thousands of shapes in seconds, engineers train a **neural surrogate** $\\hat{J}(\\theta)$, a fast neural network that approximates the expensive physics cost $J(\\theta)$ from shape parameters $\\theta$. Once trained, we want to slide downhill on $\\hat{J}(\\theta)$ toward the lowest-drag design.\n\nLook at the two panels on screen right now. On the left, two smooth **Hicks-Henne shape bumps** parameterized by $\\theta = (\\theta_1, \\theta_2)$ gently curve the mid-section of the wing while keeping its nose and tail pinned; the dashed green silhouette shows the ideal target wing $\\theta^*$. On the right is the 2D design cost landscape over $(\\theta_1, \\theta_2)$, where smooth blue shading shows true physics drag $J(\\theta)$ and orange contour lines trace the neural surrogate $\\hat{J}(\\theta)$. To steer $\\theta_k$ downhill, an optimizer reads the surrogate's **Jacobian** $\\nabla \\hat{J}$, the slope vector showing how tiny parameter nudges change predicted drag. Next, we uncover a shocking trap hidden inside even a `99%`-accurate surrogate.",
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
      body: "Slide 1 showed the smooth blue basin of true aerodynamic drag $J(\\theta)$ underneath wavy orange surrogate contours $\\hat{J}(\\theta)$. On a benchmark table, engineers usually judge a surrogate using **forward** $R^2$, where `1.0` means perfect predictions and `0.0` means guessing the flat average. Look at the HUD readout: forward $R^2$ still sits above `0.99`, so this surrogate looks almost flawless!\n\nWhy does a `0.99` surrogate still fail inside an optimizer? Suppose the neural network carries a tiny oscillatory wiggle of amplitude $\\varepsilon = 0.03$ and spatial frequency $\\omega$, like $\\varepsilon \\sin(\\omega \\pi \\theta)$. Squaring that tiny bump barely nudges average value error, keeping $R^2 > 0.99$. Yet taking a derivative pulls the frequency $\\omega \\pi$ out front, magnifying the slope error to $\\varepsilon \\omega \\pi$. That creates a **neural surrogate artifact**: tiny ripples invisible to value accuracy spin the surrogate's slope completely off-course. Next, we measure that slope mismatch directly with arrows.",
      callout: "Tiny high-frequency ripples barely change forward $R^2$, yet differentiation multiplies their slope error by frequency $\\omega\\pi$.",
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
      body: "Slide 2 revealed how high-frequency ripples corrupt surrogate slopes even when forward $R^2$ looks nearly perfect. Look at the two descent arrows anchored at $\\theta_k$ on the right panel: green $-\\nabla J$ points along true physics downhill toward $\\theta^*$, while orange $-\\nabla \\hat{J}$ points where the neural surrogate tells the optimizer to step.\n\nWe measure how well those two arrows agree using **cosine similarity** $\\cos(\\nabla J, \\nabla \\hat{J})$: `+1` means identical direction, `0` means sideways, and negative values mean stepping uphill against real physics! When cosine similarity plunges below `0.5`, unconstrained gradient descent exploits fake valleys inside the surrogate and sculpts a corrugated red airfoil on the left panel. In real airflow, wavy corrugations trigger boundary-layer separation, huge drag spikes, and skins impossible to machine. Next, we fix these ripples directly during neural network training.",
      callout: "When $\\cos(\\nabla J, \\nabla \\hat{J})$ plunges below $0.5$, the orange arrow steers into wavy, high-drag adversarial airfoils.",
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
      body: "Slide 3 showed why supervising only scalar drag values lets high-frequency ripples survive inside a neural surrogate. How can we teach the network to match true physics slopes as well? **Sobolev training** (using the $H^1$ norm) adds a second penalty term to the training loss that directly compares the surrogate's input gradient $\\nabla_\\theta \\hat{J}$ against the true physics gradient $\\nabla_\\theta J$, weighted by strength $\\lambda_{\\text{Sob}}$.\n\nThose true gradients come cheaply from **adjoint solvers**, which compute exact sensitivities to every shape knob in a single reverse physics pass at roughly the cost of one forward run. Modern 2026 architectures scale this idea to full 3D shapes: **Shape-DINO** and **GANO** supervise **Fréchet shape derivatives**, teaching the operator how the entire surface pressure field shifts under any smooth nudge of the wing. Notice on screen how supervising slopes flattens the wavy orange contours, snaps the orange arrow onto the green arrow, and smooths the airfoil back into blue. Next, we ask what happens when exact adjoint labels are unavailable.",
      callout: "Supervising slopes alongside values flattens surrogate ripples and snaps the orange arrow onto green true physics.",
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
      body: "Slide 4 cured gradient ripples at training time using adjoint slope labels. What if exact adjoints are unavailable, or what if optimization pushes the wing far away from its training shapes into unfamiliar **out-of-distribution** territory? **Trust-Region Model Management (TRMM)** protects optimization at runtime. It restricts every candidate step $s_k$ inside the dashed purple **trust-region circle** of radius $\\Delta_k$, runs the true physics solver at the candidate point, and computes the **agreement ratio** $\\rho_k = \\Delta J_{\\text{true}} / \\Delta \\hat{J}_{\\text{pred}}$ comparing real improvement to predicted improvement.\n\nIf real physics delivers less than `20%` of what the surrogate promised ($\\rho_k < 0.2$), TRMM rejects the step (red `X`), shrinks radius $\\Delta_k$, and patches $\\hat{J}$ locally with a smooth **Radial Basis Function (RBF)** bell curve anchored at that true evaluation. Meanwhile, the bottom-left bar tracks a **weighted conformal uncertainty band** $\\pm q_{\\text{CPC}}$ that widens from purple into amber as design shift $\\|\\theta - \\theta_0\\|$ grows, warning engineers honestly when surrogate reliability drops. Next, you will take the controls to test every mechanism yourself.",
      callout: "Green and purple dots accept verified improvements; red X markers reject false surrogate valleys and add local RBF repairs.",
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
      body: "Let us test the accuracy trap from Slide 2 directly on the 2D cost landscape. Right now, the surrogate contours are smooth and the orange surrogate arrow $-\\nabla \\hat{J}$ closely tracks the green true-physics descent arrow $-\\nabla J$, with cosine similarity near `1.0`.\n\nRemember that forward $R^2$ only averages squared value errors, so it stays blind to tiny fast ripples $\\varepsilon \\sin(\\omega \\pi \\theta)$ whose slope error grows proportionally to frequency $\\omega$. Increase the surrogate's ripple frequency until the orange arrow twists sharply away from green true physics while forward $R^2$ still reads above `0.99`.",
      tryPrompt:
        "Push the surrogate into a high-ripple regime where forward R² stays above 0.99 while the orange descent arrow twists away from the green true-physics arrow.",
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
        prompt: "Expose gradient collapse at high ripple frequency while forward R² remains above 0.99",
        hint: "Increase the Surrogate Ripple Freq slider toward the upper end of its range and watch the orange arrow rotate away from the green arrow.",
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
        "You just exposed why value-only metrics like forward $R^2$ fool gradient-based optimizers. Raising the spatial frequency $\\omega$ of tiny neural ripples leaves average squared value error practically untouched, so $R^2$ stays above `0.99`. Taking the derivative multiplies that tiny amplitude $\\varepsilon$ by $\\omega\\pi$, swamping the true physics gradient and spinning the orange arrow off-course.",
      takeaway:
        "High-frequency surrogate ripples preserve R² above 0.99 while rotating input gradients far away from true physics descent.",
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
          body: "In Step 1, you watched high-frequency ripples spin the orange surrogate gradient arrow on the 2D parameter map. Now the left panel reveals the physical airplane wing controlled by those exact two coordinates $\\theta = (\\theta_1, \\theta_2)$. Each coordinate scales a smooth **Hicks-Henne bump function** $b_k(x)$, a bell-shaped curve along the wing chord that smoothly adjusts mid-wing thickness while keeping the leading nose and trailing tail pinned.\n\nWhy is this geometry connection so important? When an unconstrained optimizer trusts a corrugated surrogate Jacobian, it does not merely pick a slightly suboptimal number; it actively sculpts fake high-frequency waves into the wing skin, turning the profile red and wavy. Next, drag $\\theta_k$ across the landscape to see where those adversarial corrugations strike hardest.",
          callout: "The dashed green outline marks the target optimal wing $\\theta^*$; the solid blue or red outline shows your live surrogate-driven shape.",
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
      body: "On screen right now, the surrogate carries rapid ripples across the $(\\theta_1, \\theta_2)$ landscape while the left panel displays the resulting airfoil profile built from two Hicks-Henne bumps. Notice how the orange surrogate arrow points sharply away from the green true-physics arrow across much of the map, turning the airfoil red and corrugated.\n\nRemember to separate physical cause from neural artifact: real air does not want a wavy wing, because wavy skins trigger boundary-layer separation and high drag. The waves appear purely because the optimizer exploits blind-spot ripples in $\\hat{J}(\\theta)$. Drag the purple handle $\\theta_k$ around the landscape to observe where $\\cos(\\nabla J, \\nabla \\hat{J})$ collapses or flips negative, then answer the Concept Check.",
      tryPrompt:
        "Drag the design handle across the contour map to find regions where gradient alignment breaks down and corrugates the airfoil, then answer the Concept Check.",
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
          "A neural drag surrogate scores forward $R^2 = 0.995$ on held-out airfoils, yet gradient-based shape optimization turns smooth wings into corrugated wavy shapes. What causes this failure?",
        options: [
          "Forward $R^2$ measures only average value error, whereas tiny oscillatory ripples of amplitude $\\varepsilon$ create slope errors of order $\\varepsilon\\omega$ that misdirect descent into fake surrogate valleys.",
          "Gradient descent cannot optimize smooth two-dimensional convex landscapes without second-order Hessians.",
          "A score of $R^2 = 0.995$ means the training set contained only flat plates with zero thickness.",
          "Hicks-Henne bump functions always create discontinuous jagged steps at the leading and trailing edges."
        ],
        correctIndex: 0,
        hint: "Apply the chain rule to a tiny oscillatory error $\\varepsilon \\sin(\\omega\\pi\\theta)$ and compare its value size against its slope size.",
        explanation:
          "Value norms ($L^2$ and $R^2$) stay blind to rapid small-amplitude oscillations. Differentiating $\\varepsilon \\sin(\\omega\\pi\\theta)$ multiplies the error amplitude by $\\omega\\pi$, allowing surrogate blind spots to dominate the descent direction and sculpt corrugated adversarial wings."
      },
      whyExplanation:
        "You just linked abstract Jacobian noise to physical adversarial geometry. Wherever high-frequency ripples rotate the surrogate gradient away from true physics, gradient descent happily chases spurious surrogate valleys and excites wavy wing corrugations instead of converging toward the smooth green optimal wing $\\theta^*$.",
      takeaway:
        "Unconstrained gradient descent exploits surrogate blind spots, turning smooth airfoils into jagged adversarial shapes.",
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
      body: "Step 2 showed why training only on scalar drag values invites adversarial corrugations. Now we test the training-time cure from Slide 4: **Sobolev supervision** in the $H^1$ norm (and its infinite-dimensional operator extensions in **Shape-DINO** and **GANO**), which penalize mismatch between surrogate slopes $\\nabla_\\theta \\hat{J}$ and true adjoint sensitivities $\\nabla_\\theta J$ directly during training.\n\nRight now, derivative supervision is turned down to zero, so the orange contours still wobble and the orange arrow disagrees with green true physics. Increase the derivative supervision weight until the high-frequency contour ripples flatten out, the orange descent arrow snaps cleanly onto the green true-physics arrow, and the red corrugated wing smooths back into a clean blue airfoil.",
      tryPrompt:
        "Increase derivative supervision until the wavy orange contours flatten, gradient cosine alignment recovers, and the airfoil smooths back out.",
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
        prompt: "Restore strong gradient alignment between the surrogate and true physics so adversarial ripples vanish",
        hint: "Raise the Sobolev / Fréchet Loss slider steadily while watching the orange arrow snap onto the green arrow and the red wing turn smooth blue.",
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
        "You just cured adversarial ripples at training time using Sobolev $H^1$ supervision. Adding a penalty on $\\|\\nabla_\\theta \\hat{J} - \\nabla_\\theta J\\|_2^2$ explicitly punishes high-frequency oscillations proportional to $\\omega^2$, flattening fake valleys so the surrogate descent direction matches the true physics adjoint across the design space.",
      takeaway:
        "Sobolev and Fréchet derivative supervision kills gradient ripples and aligns surrogate steps with the true PDE adjoint.",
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
          body: "Step 3 suppressed ripples during training by supervising true adjoint derivatives. In many real engineering problems, however, exact adjoints are expensive to implement, or optimization pushes the design $\\theta_k$ far outside its training distribution where any neural surrogate loses accuracy.\n\n**Trust-Region Model Management (TRMM)** solves this at runtime by bounding every candidate step $s_k$ inside the dashed purple circle $\\|s_k\\| \\le \\Delta_k$ and verifying it against the true physics solver through ratio $\\rho_k = \\Delta J_{\\text{true}} / \\Delta \\hat{J}_{\\text{pred}}$. Whenever $\\rho_k < 0.2$, TRMM rejects the step (red `X`), shrinks $\\Delta_k$, and fits a local **Radial Basis Function (RBF)** bell-curve correction to repair $\\hat{J}$ right at that spot. At the same time, the bottom-left conformal band $\\pm q_{\\text{CPC}}$ widens automatically under out-of-distribution shift. Next, tune the trust region and watch verified steps unfold.",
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
      body: "Now test runtime safety with an imperfect surrogate whose derivative supervision is weak. The dashed purple circle around $\\theta_k$ shows the active trust radius $\\Delta_k$. On each iteration, TRMM steps inside that circle, evaluates true physics $J(\\theta_k + s_k)$, and checks the agreement ratio $\\rho_k$: poor steps trigger a red `X` rejection, shrink $\\Delta_k$, and add a local RBF correction that warps the orange surrogate toward reality.\n\nMeanwhile, watch the conformal uncertainty bar at the bottom of the left panel: as $\\theta_k$ moves farther from the starting distribution $\\theta_0$, weighted conformal band $\\pm q_{\\text{CPC}}$ widens and turns amber past the warning tick. Change the starting trust radius to test a tighter or wider search circle and let TRMM complete several physics-verified steps toward $\\theta^*$.",
      tryPrompt:
        "Adjust the starting trust-region circle size and let TRMM run through several verified steps, watching red rejections trigger local RBF repairs.",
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
        prompt: "Test a new starting trust radius and complete several TRMM physics-verified iterations",
        hint: "Move the Initial Trust Radius slider away from its default value (either smaller or larger) and let the optimizer run for at least three steps.",
        check: (sim, params) =>
          sim.iter >= 3 && Math.abs(Number(params.trRadius ?? 0.28) - 0.28) >= 0.02,
        progressText: (sim, params) =>
          `TRMM steps: ${sim.iter} · Start radius Δ₀ = ${Number(params.trRadius ?? 0.28).toFixed(2)} · RBF repairs = ${sim.rbfCorrections.length}`,
        insight:
          "Rejecting inaccurate surrogate steps shrinks $\\Delta_k$ and fits a local RBF residual so the next step tracks true $J(\\theta)$."
      },
      whyExplanation:
        "You just watched TRMM guarantee safe progress despite an imperfect surrogate. Checking every proposed step against the true physics ratio $\\rho_k$ blocks misleading moves from being accepted, while shrinking $\\Delta_k$ and anchoring local RBF residual patches repairs the surrogate around rejected points so subsequent steps converge reliably toward $\\theta^*$.",
      takeaway:
        "Trust-region verification plus local RBF residual corrections guarantee convergence even under imperfect surrogates.",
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
      title: "Why High-Frequency Ripples Break Gradients",
      question:
        "A surrogate adds a small sinusoidal error $\\varepsilon \\sin(\\omega\\pi\\theta)$ with amplitude $\\varepsilon = 0.02$, leaving forward $R^2$ nearly unchanged. If spatial frequency $\\omega$ doubles from $4$ to $8$, what happens to the peak gradient error $\\|\\nabla\\hat{J} - \\nabla J\\|$?",
      options: [
        "It shrinks in half because rapid oscillations cancel out over each parameter step.",
        "It doubles as well, because differentiating $\\sin(\\omega\\pi\\theta)$ multiplies amplitude $\\varepsilon$ by frequency $\\omega\\pi$.",
        "It stays fixed at $0.02$ because the maximum height of the sine wave never changed.",
        "It drops straight to zero everywhere inside the trust region."
      ],
      correctIndex: 1,
      hint: "Differentiate $\\varepsilon \\sin(\\omega\\pi\\theta)$ with respect to $\\theta$ using the chain rule.",
      explanation:
        "By the chain rule, $\\frac{d}{d\\theta}[\\varepsilon\\sin(\\omega\\pi\\theta)] = \\varepsilon\\omega\\pi\\cos(\\omega\\pi\\theta)$. Doubling frequency $\\omega$ doubles the slope error even when value error remains tiny, explaining why high-$R^2$ surrogates still produce corrupted gradients.",
      presetPatch: { mode: "naive", sobolevWeight: 0.0, rippleFreq: 8, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab22-q2-cosine-sign",
      title: "Reading Gradient Cosine Similarity",
      question:
        "During airfoil shape optimization, you inspect the HUD and see $\\cos(\\nabla J, \\nabla \\hat{J}) = -0.40$. What is a small step along the surrogate descent arrow $-\\nabla\\hat{J}$ physically doing?",
      options: [
        "Moving cleanly along the steepest true-physics descent path toward $\\theta^*$.",
        "Gliding tangent to a constant-drag contour with zero change in true drag.",
        "Stepping partially uphill against true physics, actively increasing real aerodynamic drag while the surrogate thinks drag fell.",
        "Triggering Sobolev $H^1$ regularization automatically on the next iteration."
      ],
      correctIndex: 2,
      hint: "Recall what a negative dot product means for the angle between two vectors: is it acute, right, or obtuse ($> 90^\\circ$)?",
      explanation:
        "A negative cosine similarity means the surrogate gradient forms an obtuse angle ($> 90^\\circ$) with the true gradient. Following $-\\nabla\\hat{J}$ moves uphill on true drag $J(\\theta)$ while exploiting a fake downward dip in $\\hat{J}(\\theta)$.",
      presetPatch: { mode: "naive", sobolevWeight: 0.0, rippleFreq: 10, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab22-q3-sobolev-loss",
      title: "What Sobolev H¹ Training Supervises",
      question:
        "What extra physical supervision does Sobolev $H^1$ training (and Fréchet operator training in Shape-DINO and GANO) add beyond ordinary mean-squared error on drag values?",
      options: [
        "A penalty forcing the predicted drag to stay constant across all airfoil shapes.",
        "Random Gaussian blur added to the Hicks-Henne control points during inference.",
        "A hard stop halting gradient descent before the trust radius shrinks.",
        "Direct supervision on input or shape derivatives, matching surrogate slopes $\\nabla_\\theta\\hat{J}$ against true adjoint sensitivities $\\nabla_\\theta J$."
      ],
      correctIndex: 3,
      hint: "Look at the second term $\\lambda_{\\text{Sob}} \\|\\nabla_\\theta\\hat{J} - \\nabla_\\theta J\\|_2^2$ added to the standard value loss.",
      explanation:
        "Penalizing derivative mismatch suppresses high-frequency ripple modes directly in proportion to $\\omega^2$, aligning surrogate slopes with exact PDE adjoints and keeping inverse-designed wings smooth.",
      presetPatch: { mode: "sobolev", sobolevWeight: 0.9, rippleFreq: 8, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab22-q4-trmm-rho",
      title: "TRMM Acceptance Ratio ρ_k",
      question:
        "In Trust-Region Model Management, a candidate move $s_k$ yields agreement ratio $\\rho_k = (J(\\theta_k) - J(\\theta_k + s_k)) / (\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)) = 0.05 < 0.2$. What does TRMM do next?",
      options: [
        "It rejects the step, shrinks the trust radius $\\Delta_k$, and adds a local RBF residual patch at $\\theta_k + s_k$ to repair the surrogate.",
        "It accepts the step and doubles $\\Delta_k$ because the surrogate predicted a large drop.",
        "It disables true physics verification permanently and switches to naive surrogate descent.",
        "It replaces the true solver evaluation with the surrogate prediction $\\hat{J}(\\theta_k + s_k)$."
      ],
      correctIndex: 0,
      hint: "A tiny or negative $\\rho_k$ means real physics delivered less than $20\\%$ of the surrogate's promised improvement.",
      explanation:
        "When $\\rho_k < \\eta_1 = 0.2$, the surrogate is untrustworthy at that step scale. TRMM rejects the candidate move, contracts $\\Delta_k$ toward safer ground, and uses the already-computed true physics value to fit a local RBF correction.",
      presetPatch: { mode: "trmm", sobolevWeight: 0.35, rippleFreq: 8, trRadius: 0.24 },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      hudIndices: [1, 2]
    },
    {
      id: "lab22-q5-conformal-ood",
      title: "Role of Conformal Band Under Design Shift",
      question:
        "Why does TRMM pair its trust region with a weighted conformal uncertainty band ($\\pm q_{\\text{CPC}}$) during closed-loop inverse shape optimization?",
      options: [
        "To eliminate all wind-tunnel or high-fidelity CFD verification runs permanently.",
        "Because optimization deliberately steers $\\theta_k$ into novel out-of-distribution shapes, so $\\pm q_{\\text{CPC}}$ widens honest error bounds dynamically as covariate shift grows.",
        "To force forward $R^2$ to equal $1.000$ across every unexplored wing geometry.",
        "To constrain Hicks-Henne bumps to symmetric flat plates with zero camber."
      ],
      correctIndex: 1,
      hint: "Think about what happens to the distance $\\|\\theta_k - \\theta_0\\|$ between the evolving optimal shape and the original training dataset.",
      explanation:
        "Inverse design actively seeks extreme high-performance shapes outside the training cloud. Weighted conformal calibration reweights calibration residuals under covariate shift and widens $\\pm q_{\\text{CPC}}$ automatically to signal growing surrogate uncertainty.",
      presetPatch: { mode: "trmm", sobolevWeight: 0.45, rippleFreq: 8, trRadius: 0.24 },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-22-intro-1",
      slideId: "intro-1-surrogate-airfoil",
      title: "Surrogate-Assisted Aerodynamic Inverse Design & Adjoints",
      category: "systems",
      formula: "\\theta^* = \\arg\\min_{\\theta \\in \\Theta} J(\\theta), \\qquad \\theta_{k+1} = \\theta_k - \\alpha \\nabla_\\theta \\hat{J}(\\theta_k)",
      markdown:
        "In PDE-constrained aerodynamic shape optimization, evaluating drag $J(\\theta)$ requires solving the Navier-Stokes equations on a deformed mesh. Neural surrogates $\\hat{J}(\\theta)$ accelerate forward evaluation by orders of magnitude, enabling rapid gradient-based optimization via automatic differentiation. However, the ultimate goal of inverse design is not low forward test loss on fixed datasets, but trustworthy optimization trajectories toward true optima $\\theta^*$ [@giles2000; @alexandrov1998].",
      citations: ["giles2000", "alexandrov1998"]
    },
    {
      id: "dd-22-intro-2",
      slideId: "intro-2-r2-trap",
      title: "Derivation: Spectral Amplification of Surrogate Jacobian Error",
      category: "theory",
      formula: "\\hat{J}(\\theta) = J(\\theta) + \\varepsilon\\sin(\\omega\\pi\\theta) \\implies \\nabla\\hat{J}(\\theta) = \\nabla J(\\theta) + \\varepsilon\\omega\\pi\\cos(\\omega\\pi\\theta)",
      markdown:
        "Under the standard $L^2$ norm (and hence $R^2$), a high-frequency residual $\\varepsilon\\sin(\\omega\\pi\\theta)$ contributes only $O(\\varepsilon^2)$ to mean squared error regardless of $\\omega$. Taking the spatial gradient multiplies the error by wavenumber $\\omega\\pi$, lifting the $H^1$ semi-norm error by $\\omega^2$. Thus $\\varepsilon = 0.03$ with $\\omega = 8$ maintains $R^2 > 0.99$ while producing gradient errors $\\varepsilon\\omega\\pi \\approx 0.75$ that exceed $\\|\\nabla J\\|$ near the optimum [@czarnecki2017].",
      citations: ["czarnecki2017"]
    },
    {
      id: "dd-22-intro-3",
      slideId: "intro-3-arrows",
      title: "Adversarial Examples in Continuous Engineering Design Spaces",
      category: "architecture",
      formula: "\\cos(\\nabla J, \\nabla\\hat{J}) = \\frac{\\nabla J \\cdot \\nabla\\hat{J}}{\\|\\nabla J\\|\\,\\|\\nabla\\hat{J}\\|} < 0 \\implies J(\\theta_k - \\eta\\nabla\\hat{J}) > J(\\theta_k)",
      markdown:
        "Differentiating through an unregularized neural surrogate mirrors adversarial example generation in computer vision: the optimizer deliberately perturbs inputs along high-frequency directions where the neural model underestimates cost. Whenever $\\cos(\\nabla J, \\nabla\\hat{J}) < 0$, descending $\\hat{J}$ strictly ascends true physics drag $J$, exciting spurious high-frequency surface modes that cause real boundary-layer stall [@czarnecki2017; @shapedino2026].",
      citations: ["czarnecki2017", "shapedino2026"]
    },
    {
      id: "dd-22-intro-4",
      slideId: "intro-4-sobolev",
      title: "Sobolev Training, Shape-DINO & GANO Fréchet Derivatives",
      category: "architecture",
      formula: "\\mathcal{L}_{H^1} = \\|\\hat{J}(\\theta) - J(\\theta)\\|_2^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J}(\\theta) - \\nabla_\\theta J(\\theta)\\|_2^2",
      markdown:
        "Sobolev training [@czarnecki2017] supervises both function values and input Jacobians using exact adjoint sensitivities [@giles2000]. Extending this to infinite-dimensional function spaces, Shape-DINO [@shapedino2026] pairs self-supervised 3D/B-Rep shape latents with derivative-informed neural operator losses, while GANO [@gano2026] supervises Fréchet shape derivatives directly so neural operators remain smooth and physically faithful across morphing geometries.",
      citations: ["czarnecki2017", "giles2000", "shapedino2026", "gano2026"]
    },
    {
      id: "dd-22-intro-5",
      slideId: "intro-5-trmm-cpc",
      title: "Trust-Region Model Management & Weighted Conformal Shift",
      category: "systems",
      formula: "\\rho_k = \\frac{J(\\theta_k) - J(\\theta_k + s_k)}{\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)}, \\qquad \\Delta_{k+1} = \\begin{cases} \\gamma_{\\text{dec}} \\Delta_k & \\rho_k < \\eta_1 \\\\ \\gamma_{\\text{inc}} \\Delta_k & \\rho_k > \\eta_2 \\end{cases}",
      markdown:
        "TRMM [@alexandrov1998] proves first-order global convergence to the true PDE optimum using approximate surrogates, provided the surrogate matches value and gradient locally (first-order consistency) or is corrected when $\\rho_k < \\eta_1$. Because optimization drives $\\theta_k$ out of distribution, weighted conformal prediction [@tibshirani2019] and Conformal Policy Control [@prinster2026cpc] reweight calibration residuals by density ratios to maintain valid finite-sample coverage under covariate shift.",
      citations: ["alexandrov1998", "tibshirani2019", "prinster2026cpc"]
    },
    {
      id: "dd-22-step-1",
      slideId: "r2-lies",
      title: "Why L² Benchmarks Are Blind to Sobolev H¹ Norm Explosions",
      category: "theory",
      formula: "\\|e\\|_{H^1}^2 = \\|e\\|_{L^2}^2 + \\|\\nabla e\\|_{L^2}^2 = \\frac{\\varepsilon^2}{2}\\big(1 + \\omega^2\\pi^2\\big)",
      markdown:
        "Evaluating the $H^1$ Sobolev norm of a sinusoidal surrogate error $e(\\theta) = \\varepsilon\\sin(\\omega\\pi\\theta)$ exposes why $R^2$ fails as an optimization readiness metric: the $L^2$ term stays fixed at $\\varepsilon^2/2$, while the derivative energy $\\|\\nabla e\\|_{L^2}^2$ scales quadratically as $\\omega^2\\pi^2\\varepsilon^2/2$. Measuring gradient cosine similarity or relative Jacobian error on a held-out adjoint test set is therefore essential before deploying any surrogate inside an inverse-design loop [@czarnecki2017].",
      citations: ["czarnecki2017"]
    },
    {
      id: "dd-22-bridge-2",
      slideId: "bridge-landscape-to-airfoil",
      title: "Hicks-Henne Bump Functions & Boundary-Pinning Constraints",
      category: "theory",
      formula: "y(x) = y_{\\text{base}}(x) + \\sum_{k=1}^m \\theta_k \\left[\\sin\\!\\left(\\pi x^{\\ln(0.5)/\\ln x_k}\\right)\\right]^w",
      markdown:
        "Hicks-Henne bump functions are widely used in transonic wing optimization because each basis function $b_k(x)$ vanishes smoothly at the leading edge $x=0$ and trailing edge $x=1$, preventing open-tail CAD defects while giving localized control around peak chord position $x_k$. However, adding higher-frequency modes or oscillating parameter vectors $\\theta$ under noisy surrogate gradients creates physical waviness that triggers early laminar-to-turbulent transition and separation drag [@giles2000].",
      citations: ["giles2000"]
    },
    {
      id: "dd-22-step-2",
      slideId: "adversarial-geom",
      title: "Regularizing Inverse Design Against Surrogate Blind Spots",
      category: "systems",
      formula: "\\min_\\theta \\; \\hat{J}(\\theta) + \\alpha_{\\text{reg}}\\|\\theta - \\theta_0\\|_2^2 \\quad \\text{vs.} \\quad \\text{Sobolev / TRMM}",
      markdown:
        "A common naive workaround for corrugated inverse designs is adding heavy Tikhonov smoothing or $L^2$ parameter penalties $\\alpha_{\\text{reg}}\\|\\theta - \\theta_0\\|^2$ to stop the optimizer from moving far. While that hides corrugations, it also biases the solution away from the true physical optimum $\\theta^*$. Supervising true derivatives via Sobolev/Fréchet training [@czarnecki2017; @shapedino2026] or verifying steps with TRMM [@alexandrov1998] eliminates adversarial shapes without sacrificing optimal performance.",
      citations: ["czarnecki2017", "shapedino2026", "alexandrov1998"]
    },
    {
      id: "dd-22-step-3",
      slideId: "sobolev-dino-gano",
      title: "Computational Cost of Adjoint Sensitivity Labels for Sobolev Training",
      category: "architecture",
      formula: "\\nabla_\\theta J = \\frac{\\partial J}{\\partial \\theta} - \\psi^T \\frac{\\partial R}{\\partial \\theta}, \\qquad \\left(\\frac{\\partial R}{\\partial u}\\right)^T \\psi = \\left(\\frac{\\partial J}{\\partial u}\\right)^T",
      markdown:
        "Computing finite-difference gradients over $D$ design variables requires $D+1$ expensive PDE solves, making high-dimensional derivative labels intractable. The discrete or continuous adjoint method [@giles2000] solves one linear adjoint equation for Lagrange multiplier $\\psi$, returning the entire gradient vector $\\nabla_\\theta J \\in \\mathbb{R}^D$ at cost independent of $D$. Pairing adjoint datasets with Sobolev/Fréchet operator losses [@shapedino2026; @gano2026] yields far higher sample efficiency than value-only training.",
      citations: ["giles2000", "shapedino2026", "gano2026"]
    },
    {
      id: "dd-22-bridge-4",
      slideId: "bridge-sobolev-to-trmm",
      title: "Local Radial Basis Function (RBF) Residual Patching",
      category: "systems",
      formula: "\\hat{J}_{\\text{corr}}(\\theta) = \\hat{J}(\\theta) + \\sum_{m=1}^M c_m \\exp\\!\\left(-\\frac{\\|\\theta - \\theta^{(m)}\\|_2^2}{2\\ell^2}\\right)",
      markdown:
        "When TRMM rejects a candidate step at $\\theta^{(m)}$, the expensive true physics evaluation $J(\\theta^{(m)})$ is not wasted. Fitting a smooth Gaussian RBF residual $r(\\theta) = J(\\theta) - \\hat{J}(\\theta)$ over recent true evaluations enforces exact interpolation $\\hat{J}_{\\text{corr}}(\\theta^{(m)}) = J(\\theta^{(m)})$ locally while leaving distant regions undisturbed [@alexandrov1998]. This immediately bends the local surrogate contours toward reality before the next inner trust-region subproblem solves.",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-22-step-4",
      slideId: "trmm-conformal",
      title: "Weighted Conformal Calibration Under Closed-Loop Covariate Shift",
      category: "theory",
      formula: "w_i(\\theta) \\propto \\frac{p_{\\text{test}}(\\theta_i)}{p_{\\text{train}}(\\theta_i)}, \\qquad q_{\\text{CPC}}(\\theta) = \\operatorname{Quantile}_{1-\\alpha}\\!\\left(\\sum_i \\tilde{w}_i(\\theta)\\delta_{s_i} + \\tilde{w}_{n+1}(\\theta)\\delta_\\infty\\right)",
      markdown:
        "Standard split conformal prediction [@angelopoulos2021] assumes exchangeable test and calibration draws, an assumption violated as soon as an optimizer pushes $\\theta_k$ away from the training distribution. Weighted conformal prediction [@tibshirani2019] and Conformal Policy Control [@prinster2026cpc] reweight calibration residuals by likelihood ratios (or shift-distance kernels), widening the uncertainty band $\\pm q_{\\text{CPC}}$ dynamically as $\\|\\theta_k - \\theta_0\\|$ grows so safety gates tighten instead of failing silently.",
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
