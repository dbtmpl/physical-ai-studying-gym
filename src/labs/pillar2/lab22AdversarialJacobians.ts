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
      body: "Running a full wind-tunnel or fluid-dynamics simulation takes hours per shape, so engineers train a **neural surrogate** `Ĵ(θ)` (a fast neural approximation replacing the expensive physics solver) to optimize wings quickly. On the left, two **Hicks-Henne shape bumps** `θ = (θ₁, θ₂)` nudge the mid-chord wing smoothly while keeping nose and tail fixed; on the right is the design cost landscape `J(θ₁, θ₂)` toward target `θ*`. To descend toward `θ*`, optimizers read the surrogate's **Jacobian** `∇Ĵ` (the vector of first partial derivatives mapping parameter tweaks `θ` to predicted cost changes).",
      callout: "Left shows the live airfoil shaped by (θ₁, θ₂); right compares smooth true physics J(θ) against jagged surrogate contours Ĵ(θ).",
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
      title: "Why High-Accuracy Surrogates (R² = 0.99) Spawn Jagged Wings",
      body: "Look closely at the 2D landscape right now: smooth blue true physics contours surround optimal star `θ*`, while orange neural surrogate contours `Ĵ(θ)` wobble with tiny ripples `ε sin(ωπθ)`. Standard **forward `R²`** (`1.0` = exact fit, `0.0` = flat mean) averages squared value errors across the domain, so a tiny ripple `ε = 0.03` leaves `R² > 0.99`. Yet taking derivatives multiplies that amplitude by frequency `ωπ` (`‖∇Ĵ − ∇J‖ ~ εωπ`), creating an **adversarial optimizer artifact** that spins gradients off-course.",
      callout: "Tiny high-frequency ripples barely change forward R² yet multiply slope errors by ωπ.",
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
      body: "Compare the green true descent arrow (`−∇J`) against the orange surrogate arrow (`−∇Ĵ`) using **cosine similarity** `cos(∇J, ∇Ĵ) = (∇J · ∇Ĵ) / (‖∇J‖ ‖∇Ĵ‖)`: `+1` means identical direction, `0` perpendicular, and negative means pointing uphill! When `cos` drops below `0.5`, unconstrained optimization chases fake surrogate valleys and excites wavy red wing corrugations. In real airflow, corrugated surfaces trigger boundary-layer drag spikes, early flow separation, and unmachinable skins.",
      callout: "When cos(∇J, ∇Ĵ) plunges below 0.5, the orange arrow steers into wavy, high-drag adversarial airfoils.",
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
      title: "Fixing Ripples With Sobolev H¹, Shape-DINO, and GANO",
      body: "To kill slope ripples at training time, **Sobolev `H¹` loss** pairs ordinary `L²` value error with first-derivative slope error (`λ_Sob ‖∇_θ Ĵ − ∇_θ J‖₂²`), trained against exact **adjoint sensitivities** (gradients computed in one reverse physics pass at roughly the cost of one forward simulation). Modern operator architectures go further: **Shape-DINO** (self-supervised 3D/B-Rep shape representations) and **GANO** (geometry-aware neural operators) supervise **Fréchet shape derivatives** (how the entire pressure field responds to a tiny smooth nudge anywhere on the wing).",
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
      title: "Trust-Region Model Management (TRMM) and Conformal Shift",
      body: "When exact derivative labels are unavailable, **Trust-Region Model Management (TRMM)** bounds every candidate step `s_k` inside a dashed purple circle (`‖s_k‖ ≤ Δ_k`) and checks actual-to-predicted improvement `ρ_k = ΔJ_true / ΔĴ_pred`. If `ρ_k < η₁ = 0.2`, TRMM rejects the step (red `X`), shrinks `Δ_k`, and adds a **Radial Basis Function (RBF)** residual (a smooth bell-curve patch centered on the true evaluation). Meanwhile, **weighted conformal prediction `±q_CPC`** reweights past errors as **covariate shift** `‖θ − θ₀‖` grows out-of-distribution, widening the amber/purple error bar automatically.",
      callout: "Green dots accept verified improvements; red X markers reject false surrogate valleys and fit local RBF repairs.",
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
      body: "Start by testing why a high-R² surrogate still breaks gradient-based design. Forward R² checks only average value accuracy, missing tiny ripples ε sin(ωπθ) whose derivative scales up by ω: ‖∇Ĵ − ∇J‖ ~ εωπ. Compare the green true-physics descent arrow (−∇J) against the orange surrogate arrow (−∇Ĵ). Raise Surrogate Ripple Freq ω ≥ 8 to watch cos(∇J, ∇Ĵ) collapse while R² stays > 0.99.",
      tryPrompt:
        "Raise Surrogate Ripple Freq to ≥ 8 and watch cos(∇J, ∇Ĵ) collapse while Forward R² stays above 0.99.",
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
        prompt: "Raise Surrogate Ripple Freq to ≥ 8 to expose gradient collapse at R² > 0.99",
        check: (_sim, params) => Number(params.rippleFreq ?? 2) >= 8,
        progressText: (sim, params) => {
          const freq = Number(params.rippleFreq ?? 2);
          const eff = getEffectiveSobolev(params);
          const r2 = computeSurrogateR2(freq, eff);
          const cosG = gradientCosine(sim.theta.x, sim.theta.y, freq, eff);
          return `ω = ${freq} / 8 · R² = ${r2.toFixed(3)} · cos(∇J,∇Ĵ) = ${cosG.toFixed(2)}`;
        },
        insight:
          "Differentiating tiny oscillatory errors amplifies their amplitude by frequency ω, rotating descent directions without hurting R²."
      },
      whyExplanation:
        "Cranking up ripple frequency ω barely dents forward R², yet the orange surrogate arrow spins violently away from the green true-physics slope because differentiation multiplies tiny error amplitude ε by ω.",
      takeaway:
        "High-frequency surrogate ripples preserve R² > 0.99 while rotating input gradients by more than 80°.",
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
          title: "Connecting Design Coordinates θ to a Live Airfoil Shape",
          body: "In Step 1, you watched high-frequency ripples spin the surrogate gradient arrow `−∇Ĵ` on the 2D landscape. Now the left panel reveals the physical airfoil controlled by `θ = (θ₁, θ₂)` via **Hicks-Henne bump functions** `b_k(x)` (smooth bell curves peaking at chord positions `x_k` with sharpness `w`, keeping nose and tail pinned). Whenever misaligned surrogate gradients excite high-frequency bumps, the wing turns red and corrugated, causing flow separation and drag spikes.",
          callout: "Green dashed outline marks target optimal wing θ*; blue or red solid outline shows your live surrogate-driven shape.",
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
      body: "Now tie the 2D design coordinates `θ = (θ₁, θ₂)` directly to the airfoil profile on the left panel, where `θ₁` and `θ₂` scale two smooth Hicks-Henne bump functions along the chord. Whenever surrogate Jacobian ripples rotate the orange slope arrow (`−∇Ĵ`) away from the green true-physics slope (`−∇J`), the optimizer follows fake valleys and excites wavy red wing corrugations instead of converging cleanly onto the dashed green target wing `θ*`. Drag `θ_k` across the contour landscape to watch the airfoil distort where `cos(∇J, ∇Ĵ)` breaks down, then answer the Concept Check.",
      tryPrompt:
        "Drag θ_k across the contour landscape to see the airfoil ripple where cos(∇J, ∇Ĵ) breaks down, then answer the Concept Check.",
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
          "Why does a surrogate with forward R² = 0.995 still produce corrugated shapes during gradient-based optimization?",
        options: [
          "R² only measures value accuracy, whereas high-frequency ripples of amplitude ε create gradient errors of order ε·ω that misdirect the optimizer.",
          "Adam cannot optimize smooth two-dimensional quadratic functions.",
          "R² = 0.995 means 99.5% of the training shapes were duplicates.",
          "Hicks-Henne bumps always create sharp discontinuities at the trailing edge."
        ],
        correctIndex: 0,
        hint: "Think about what differentiation does to a small sin(ωθ) ripple: how does the derivative scale with frequency ω?",
        explanation:
          "Value norms (L²) ignore oscillatory derivatives. Differentiating a tiny ripple multiplies its amplitude by frequency ω, dominating the true gradient."
      },
      whyExplanation:
        "Misaligned surrogate gradients drive optimizers into fake local valleys that exploit surrogate blind spots, sculpting corrugated unflyable wing ripples instead of approaching the dashed green optimal shape θ*.",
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
      body: "To eliminate the corrugated airfoils from Step 2, **Sobolev `H¹` training** (Czarnecki et al., 2017) and **Fréchet derivative operator losses** (Shape-DINO and GANO) supervise slopes directly alongside values using true **adjoint sensitivities** (one reverse physics pass giving exact `∇_θ J` for all design variables). Raise **Sobolev / Fréchet Loss `λ`** from `0.00` to `≥ 0.60` and watch the orange `−∇Ĵ` arrow snap onto green `−∇J` while the red ripples smooth back toward the target wing.",
      tryPrompt:
        "Raise Sobolev / Fréchet Loss from 0.00 to ≥ 0.60 and watch the orange -∇Ĵ arrow snap onto the green -∇J arrow.",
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
        prompt: "Raise Sobolev / Fréchet Loss to ≥ 0.60 to restore cos(∇J, ∇Ĵ) alignment",
        check: (_sim, params) => Number(params.sobolevWeight ?? 0) >= 0.6,
        progressText: (sim, params) => {
          const w = Number(params.sobolevWeight ?? 0);
          const cosG = gradientCosine(
            sim.theta.x,
            sim.theta.y,
            Number(params.rippleFreq ?? 8),
            getEffectiveSobolev(params)
          );
          return `Sobolev λ = ${w.toFixed(2)} / 0.60 · cos(∇J,∇Ĵ) = ${cosG.toFixed(2)}`;
        },
        insight:
          "Penalizing Jacobian errors during training suppresses high-frequency ripples and aligns surrogate descent with true adjoints."
      },
      whyExplanation:
        "Penalizing Jacobian mismatch flattens high-frequency surrogate ripples directly, driving cos(∇J, ∇Ĵ) toward 1 and aligning optimization steps cleanly with the true physics adjoint.",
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
          body: "Step 3 fixed ripples at training time using derivative labels. When exact adjoints are scarce or `θ_k` drifts out-of-distribution, **Trust-Region Model Management (TRMM)** (Alexandrov et al., 1998) caps each candidate step `s_k` inside a dashed purple circle (`‖s_k‖ ≤ Δ_k`) and tests `ρ_k = ΔJ_true / ΔĴ_pred`. If `ρ_k < η₁ = 0.2`, TRMM rejects the step (red `X`), shrinks `Δ_k`, and adds a smooth **RBF** bell-curve residual to repair `Ĵ` locally while weighted conformal band `±q_CPC` widens under shift.",
          callout: "Green dots accept verified physics wins; red X markers reject false steps and feed the local RBF repair buffer.",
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
      body: "Set **Initial Trust Radius `Δ₀`** (starting size of the dashed purple step-limit circle) at least `±0.02` away from `0.28` and let TRMM run through `≥ 3` verified iterations. On each move, the agreement ratio `ρ_k = ΔJ_true / ΔĴ_pred` compares actual physics drop to surrogate prediction: whenever `ρ_k < 0.2`, TRMM rejects the step (red `X`), shrinks radius `Δ_k`, and adds a local **RBF** bell-curve repair centered on the true evaluation. Watch the left panel's split-conformal band **`±q_CPC`** widen from purple into amber past `0.09` as covariate shift `‖θ − θ₀‖` grows.",
      tryPrompt:
        "Adjust Initial Trust Radius Δ₀ (away from 0.28 by ≥ 0.02) and let TRMM run through ≥ 3 verified steps.",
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
        prompt: "Adjust Initial Trust Radius Δ₀ (by ≥ 0.02 from 0.28) and run TRMM through ≥ 3 verified steps",
        check: (sim, params) =>
          sim.iter >= 3 && Math.abs(Number(params.trRadius ?? 0.28) - 0.28) >= 0.02,
        progressText: (sim, params) =>
          `Iter ${sim.iter}/3 · Δ₀=${Number(params.trRadius ?? 0.28).toFixed(2)} (adjust ≥0.02) · RBF=${sim.rbfCorrections.length}`,
        insight:
          "Rejecting inaccurate surrogate steps shrinks Δ_k and fits a local RBF residual so the next step tracks true J(θ)."
      },
      whyExplanation:
        "Checking every candidate move against the true solver (ρ_k) ensures no misleading surrogate step ever gets accepted. Rejected moves shrink the trust radius and add local RBF corrections, guaranteeing steady convergence even with an imperfect surrogate.",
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
        "Suppose a surrogate adds tiny noise ε sin(ωπθ) with ε = 0.02 (barely changing R²). If ripple frequency ω doubles from 4 to 8, what happens to the derivative error magnitude ‖∇Ĵ − ∇J‖?",
      options: [
        "It shrinks in half because sine waves average out faster",
        "It doubles as well, because differentiating multiplies amplitude ε by frequency ω",
        "It stays fixed at exactly 0.02 regardless of ω",
        "It drops straight to zero at θ* = (0, 0)"
      ],
      correctIndex: 1,
      hint: "Differentiate ε sin(ωπθ) with respect to θ using the chain rule.",
      explanation:
        "The chain rule gives d/dθ [ε sin(ωπθ)] = εωπ cos(ωπθ). Thus gradient error scales linearly with frequency ω, allowing invisible value bumps to overwhelm true physics slopes.",
      presetPatch: { mode: "naive", sobolevWeight: 0.0, rippleFreq: 8, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab22-q2-cosine-sign",
      title: "Reading Gradient Cosine Similarity",
      question:
        "If cos(∇J, ∇Ĵ) reads −0.40 during optimization, what is the orange surrogate arrow −∇Ĵ physically doing relative to true physics descent −∇J?",
      options: [
        "Pointing in the exact same optimal direction toward target θ*",
        "Moving perpendicular along a constant-objective contour",
        "Pointing partially uphill against true physics, actively worsening the real design",
        "Switching automatically to Sobolev H¹ training"
      ],
      correctIndex: 2,
      hint: "Recall cosine similarity: +1 = same direction, 0 = orthogonal, negative = obtuse angle (> 90°).",
      explanation:
        "A negative cosine similarity means the angle between surrogate and true gradients exceeds 90°. Stepping along −∇Ĵ increases the true objective J(θ) while falsely thinking performance improved.",
      presetPatch: { mode: "naive", sobolevWeight: 0.0, rippleFreq: 10, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab22-q3-sobolev-loss",
      title: "What Sobolev H¹ Training Supervises",
      question:
        "What extra signal does Sobolev H¹ loss add beyond ordinary pointwise MSE value loss?",
      options: [
        "Only the constant average drag across the entire dataset",
        "Random Gaussian pixel blur on airfoil images",
        "A hard ceiling stopping Adam after 5 epochs",
        "Error in input/shape derivatives (Jacobians or Fréchet derivatives), forcing surrogate slopes ∇Ĵ to match true adjoint slopes ∇J"
      ],
      correctIndex: 3,
      hint: "Inspect the second term λ_Sob ‖∇_θ Ĵ − ∇_θ J‖₂² in the Sobolev objective.",
      explanation:
        "Penalizing derivative discrepancies suppresses oscillatory ripple modes directly during training, pushing cos(∇J, ∇Ĵ) toward 1 and keeping inverse-designed geometries smooth.",
      presetPatch: { mode: "sobolev", sobolevWeight: 0.9, rippleFreq: 8, trRadius: 0.22 },
      visibleLayers: ["landscape", "airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab22-q4-trmm-rho",
      title: "TRMM Acceptance Ratio ρ_k",
      question:
        "In Trust-Region Model Management, the actual-to-predicted improvement ratio is ρ_k = (J(θ_k) − J(θ_k + s_k)) / (Ĵ(θ_k) − Ĵ(θ_k + s_k)). What happens if ρ_k < 0.2?",
      options: [
        "The step is rejected, trust radius Δ_k shrinks, and the true evaluation feeds a local RBF residual correction to repair the surrogate",
        "The trust radius Δ_k doubles immediately to leap farther",
        "The true physics check is disabled permanently",
        "The surrogate overwrites the true solver's value with Ĵ"
      ],
      correctIndex: 0,
      hint: "A tiny or negative ρ_k means the surrogate over-promised improvement that real physics failed to deliver.",
      explanation:
        "When actual physics delivers under 20% of predicted improvement (or goes uphill), TRMM rejects the bad step, shrinks Δ_k to stay closer to trusted ground, and fits a local RBF correction at the newly evaluated point.",
      presetPatch: { mode: "trmm", sobolevWeight: 0.35, rippleFreq: 8, trRadius: 0.24 },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      hudIndices: [1, 2]
    },
    {
      id: "lab22-q5-conformal-ood",
      title: "Role of Conformal Band ±q_CPC Under Design Shift",
      question:
        "Why does TRMM pair its trust region with weighted conformal prediction (±q_CPC) during inverse design?",
      options: [
        "To eliminate all wind-tunnel verification runs permanently",
        "Because optimization pushes θ into unfamiliar out-of-distribution shapes, so ±q_CPC widens honest uncertainty bands dynamically as covariate shift grows",
        "To guarantee Forward R² equals 1.000 everywhere",
        "To convert Hicks-Henne bumps into straight flat plates"
      ],
      correctIndex: 1,
      hint: "Think about how far θ_k travels away from the original training distribution during optimization.",
      explanation:
        "Optimization deliberately seeks extreme novel shapes far from the training set. Weighted conformal calibration detects distribution shift and widens ±q_CPC automatically to warn when surrogate predictions lose reliability.",
      presetPatch: { mode: "trmm", sobolevWeight: 0.45, rippleFreq: 8, trRadius: 0.24 },
      visibleLayers: ["landscape", "airfoil", "trmm"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "jacobian-pathology",
      title: "Derivation: Surrogate Jacobian Amplification",
      category: "theory",
      formula: "\\hat{J}(\\theta) = J(\\theta) + \\varepsilon\\sin(\\omega\\pi\\theta) \\implies \\nabla\\hat{J}(\\theta) = \\nabla J(\\theta) + \\varepsilon\\omega\\pi\\cos(\\omega\\pi\\theta)",
      markdown:
        "Even when $\\varepsilon = 0.03$ yields $R^2 > 0.99$, choosing $\\omega = 8$ produces gradient error $\\varepsilon\\omega\\pi \\approx 0.75$, exceeding $\\|\\nabla J\\|$ near the optimum. Without derivative regularization or step verification, gradient descent chases spurious local minima of $\\hat{J}$.",
      citations: ["czarnecki2017"]
    },
    {
      id: "sobolev-shapedino-gano",
      title: "Sobolev Training, Shape-DINO & GANO Fréchet Derivatives",
      category: "architecture",
      formula: "\\mathcal{L}_{H^1} = \\|\\hat{J}(\\theta) - J(\\theta)\\|_2^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J}(\\theta) - \\nabla_\\theta J(\\theta)\\|_2^2",
      markdown:
        "Sobolev training [@czarnecki2017] directly penalizes input-gradient errors whenever adjoint sensitivities are available. [@shapedino2026] extends this philosophy to self-supervised 3D/B-Rep shape representations for aerodynamic design, while [@gano2026] supervises the infinite-dimensional Fréchet derivative of neural operators to eliminate adversarial mesh/shape modes.",
      citations: ["czarnecki2017", "shapedino2026", "gano2026"]
    },
    {
      id: "trmm-cpc",
      title: "Trust-Region Model Management & Conformal Shift",
      category: "systems",
      formula: "\\rho_k = \\frac{J(\\theta_k) - J(\\theta_k + s_k)}{\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)}, \\quad \\text{reject if } \\rho_k < \\eta_1 = 0.2",
      markdown:
        "TRMM [@alexandrov1998] guarantees first-order convergence to the true PDE optimum using only approximate surrogates, shrinking $\\Delta_k$ whenever the surrogate over-promises improvement. Under closed-loop optimization shift, weighted conformal calibration [@tibshirani2019] and Conformal Policy Control [@prinster2026cpc] adapt safety/error bounds dynamically as designs drift out-of-distribution.",
      citations: ["alexandrov1998", "prinster2026cpc", "tibshirani2019"]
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
