import React from "react";
import {
  PALETTE,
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
}

const lastShowAirfoilMap = new WeakMap<JacobianOptSim, boolean>();

function computeLayout(safe: SafeRect, showAirfoil = true): SplitLayout {
  const pad = 16;
  const ix = safe.x + pad;
  const iy = safe.y + pad;
  const iw = Math.max(180, safe.w - pad * 2);
  const ih = Math.max(180, safe.h - pad * 2);

  const stacked = showAirfoil && (safe.w < 560 || safe.w < safe.h * 0.95);
  if (stacked) {
    const gap = 10;
    const topH = Math.max(96, Math.round((ih - gap) * 0.44));
    const botH = Math.max(110, ih - topH - gap);
    const leftPanel: SafeRect = {
      x: ix,
      y: iy,
      w: iw,
      h: topH,
      cx: ix + iw * 0.5,
      cy: iy + topH * 0.5,
      fullW: safe.fullW,
      fullH: safe.fullH
    };
    const leftInner: SafeRect = {
      x: ix + 12,
      y: iy + 36,
      w: Math.max(40, iw - 24),
      h: Math.max(40, topH - 46),
      cx: ix + iw * 0.5,
      cy: iy + 36 + Math.max(40, topH - 46) * 0.5,
      fullW: safe.fullW,
      fullH: safe.fullH
    };
    const ry = iy + topH + gap;
    const rightPanel: SafeRect = {
      x: ix,
      y: ry,
      w: iw,
      h: botH,
      cx: ix + iw * 0.5,
      cy: ry + botH * 0.5,
      fullW: safe.fullW,
      fullH: safe.fullH
    };
    const rightInner: SafeRect = {
      x: ix + 12,
      y: ry + 36,
      w: Math.max(40, iw - 24),
      h: Math.max(40, botH - 46),
      cx: ix + iw * 0.5,
      cy: ry + 36 + Math.max(40, botH - 46) * 0.5,
      fullW: safe.fullW,
      fullH: safe.fullH
    };
    const size = Math.max(60, Math.min(rightInner.w - 8, rightInner.h - 20));
    return {
      leftPanel,
      leftInner,
      rightPanel,
      rightInner,
      plotBox: { x: rightInner.cx - size * 0.5, y: rightInner.cy - size * 0.5 + 4, size }
    };
  }

  const gap = showAirfoil ? Math.max(12, Math.round(iw * 0.03)) : 0;
  const leftW = showAirfoil ? Math.round(iw * 0.42) : 0;
  const rightW = iw - leftW - gap;

  const leftPanel: SafeRect = {
    x: ix,
    y: iy,
    w: leftW,
    h: ih,
    cx: ix + leftW * 0.5,
    cy: iy + ih * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const leftInner: SafeRect = {
    x: ix + 12,
    y: iy + 36,
    w: Math.max(40, leftW - 24),
    h: Math.max(40, ih - 48),
    cx: ix + leftW * 0.5,
    cy: iy + 36 + Math.max(40, ih - 48) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const rx = ix + leftW + gap;
  const rightPanel: SafeRect = {
    x: rx,
    y: iy,
    w: rightW,
    h: ih,
    cx: rx + rightW * 0.5,
    cy: iy + ih * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const rightInner: SafeRect = {
    x: rx + 12,
    y: iy + 36,
    w: Math.max(40, rightW - 24),
    h: Math.max(40, ih - 48),
    cx: rx + rightW * 0.5,
    cy: iy + 36 + Math.max(40, ih - 48) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const size = Math.min(rightInner.w - 8, rightInner.h - 24);
  const plotBox = {
    x: rightInner.cx - size * 0.5,
    y: rightInner.cy - size * 0.5 + 4,
    size
  };

  return { leftPanel, leftInner, rightPanel, rightInner, plotBox };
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
      id: "intro-1-hook",
      kicker: "Why Physical AI Cares",
      title: "Why High-Scoring AI Surrogates Spawn Jagged Wings",
      body: "Engineers replace slow wind-tunnel simulations with fast neural surrogates to optimize wing and duct shapes in seconds. Even when a surrogate scores 99% accuracy on random test shapes, an optimizer can exploit invisible ripples to sculpt corrugated, unflyable geometry.",
      callout: "Accurate predictions on average never guarantee smooth gradients when an optimizer starts hunting for peaks.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 8,
        trRadius: 0.22
      },
      visibleLayers: ["airfoil"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.25, ny: 0.44 }
    },
    {
      id: "intro-2-arrows",
      kicker: "Visual Guide",
      title: "True Physics Slopes vs Surrogate Ripples",
      body: "The blue shaded basin shows the true physics objective centered on the green target star, while the jagged orange contour lines belong to the AI surrogate. Watch the green arrow (true physics direction) pull steadily toward the target while the orange surrogate arrow spins off course.",
      callout: "When the orange arrow diverges from the green arrow, gradient descent chases fake surrogate valleys.",
      presetPatch: {
        mode: "naive",
        sobolevWeight: 0.0,
        rippleFreq: 9,
        trRadius: 0.22
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-trmm",
      kicker: "Visual Guide",
      title: "Safe Steps Inside a Verification Trust Circle",
      body: "Turning on trust-region management draws a dashed purple circle around the current design to limit how far any surrogate step can jump. Whenever a step fails real physics verification, a red X marks the spot and locally bends the surrogate back toward reality.",
      callout: "Derivative supervision aligns the arrows while trust regions catch and correct lingering surrogate errors.",
      presetPatch: {
        mode: "trmm",
        sobolevWeight: 0.55,
        rippleFreq: 8,
        trRadius: 0.24
      },
      visibleLayers: ["airfoil"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "r2-lies",
      title: "Why R² = 0.99 Lies to Optimizers",
      body: "We begin by exposing why high test accuracy still misleads gradient-based shape optimizers. Forward $R^2$ checks only objective values, missing tiny ripples whose slopes amplify by frequency $\\omega$. On the right plot, compare the green true arrow $-\\nabla J$ with the orange surrogate arrow $-\\nabla\\hat{J}$. Raise ripple frequency to watch them split.",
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
        "Cranking up the ripple frequency barely touches the forward R² score, yet the orange surrogate arrow whips violently away from the green true-physics arrow. Taking a derivative multiplies tiny high-frequency value errors by their frequency, turning harmless-looking bumps into huge false slopes. In Physical AI inverse design, this explains why high test-set accuracy alone never guarantees a surrogate is safe to optimize against.",
      takeaway:
        "High-frequency surrogate ripples preserve R² > 0.99 while rotating input gradients by more than 80°.",
      formalization: {
        label: "Jacobian Error Amplification",
        formula:
          "\\hat{J}(\\theta) = J(\\theta) + \\varepsilon\\sin(\\omega\\pi\\theta) \\implies \\|\\nabla\\hat{J}(\\theta) - \\nabla J(\\theta)\\| \\sim \\varepsilon\\omega\\pi",
        note: "Forward $L^2$ error ignores spatial frequency $\\omega$, whereas taking derivatives multiplies tiny value ripples by $\\omega$ [@czarnecki2017].",
        citations: ["czarnecki2017"]
      }
    },
    {
      id: "adversarial-geom",
      title: "Hicks-Henne Deformation & Adversarial Ripples",
      body: "Next, we connect that gradient rotation from the previous step to physical wing geometry. Hicks-Henne bumps are smooth basis functions parameterized by $(\\theta_1, \\theta_2)$ that deform an airfoil without moving its ends. In the newly revealed left panel, misaligned surrogate arrows excite mid-chord waves, turning the blue wing red and corrugated.",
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
          "R² = 0.995 means 99.5% of the training shapes were duplicates."
        ],
        correctIndex: 0,
        hint: "Think about what differentiation does to a small sin(ωθ) ripple: how does the derivative scale with frequency ω?",
        explanation:
          "Value norms (L²) ignore oscillatory derivatives. Differentiating a tiny ripple multiplies its amplitude by frequency ω, dominating the true gradient."
      },
      whyExplanation:
        "Dragging the design point across high-ripple zones shows the left airfoil panel wrinkling whenever the orange and green arrows point in different directions. Unconstrained gradient descent exploits those false surrogate valleys, exciting oscillatory shape modes that look good only to the flawed model. Real aerodynamic and structural workflows must guard against these adversarial shapes before sending designs to manufacturing.",
      takeaway:
        "Unconstrained gradient descent exploits surrogate blind spots, turning smooth airfoils into jagged adversarial shapes.",
      formalization: {
        label: "Hicks-Henne Bump Parameterization",
        formula:
          "b_k(x) = \\left[\\sin\\!\\left(\\pi x^{\\ln(0.5)/\\ln x_k}\\right)\\right]^w, \\quad x \\in (0, 1)",
        note: "Smooth bump bases keep leading and trailing edges fixed while letting misaligned surrogate gradients excite high-order mid-chord oscillations.",
        citations: ["czarnecki2017"]
      }
    },
    {
      id: "sobolev-dino-gano",
      title: "Sobolev, Shape-DINO & GANO Gradient Alignment",
      body: "To eliminate the corrugated wings we just observed, our first remedy trains the surrogate to match slopes as well as values. Sobolev $H^1$ training [@czarnecki2017] and Fréchet operator losses [@shapedino2026; @gano2026] directly penalize input-gradient mismatch. Raise the Sobolev weight to watch the orange arrow lock onto green and smooth the left airfoil.",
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
        "Raising the Sobolev derivative weight forces the neural surrogate to match the true physics slopes during training, not just the final objective values. As the orange arrow snaps onto the green arrow, the jagged contour ripples flatten out and the airfoil recovers a smooth aerodynamic silhouette. Modern 2026 operator architectures like Shape-DINO and GANO use this exact derivative supervision to keep inverse design stable.",
      takeaway:
        "Sobolev and Fréchet derivative supervision kills gradient ripples and aligns surrogate steps with the true PDE adjoint.",
      formalization: {
        label: "Sobolev H¹ & Fréchet Derivative Loss",
        formula:
          "\\mathcal{L}_{H^1} = \\|\\hat{J}(\\theta) - J(\\theta)\\|_2^2 + \\lambda_{\\text{Sob}}\\|\\nabla_\\theta\\hat{J}(\\theta) - \\nabla_\\theta J(\\theta)\\|_2^2",
        note: "Supervising input Jacobians or infinite-dimensional Fréchet shape derivatives drives $\\cos(\\nabla J, \\nabla\\hat{J}) \\to 1$ [@czarnecki2017; @shapedino2026; @gano2026].",
        citations: ["czarnecki2017", "shapedino2026", "gano2026"]
      }
    },
    {
      id: "trmm-conformal",
      title: "TRMM RBF Correction & Conformal Radius",
      body: "When full derivative labels from the previous step are scarce, runtime verification keeps optimization safe. Trust-Region Model Management [@alexandrov1998] bounds moves inside the purple circle $\\Delta_k$ and checks real improvement $\\rho_k$. Rejected steps drop red X anchors [@prinster2026cpc] on the canvas to bend orange surrogate contours back toward reality.",
      tryPrompt:
        "Watch TRMM run (or tune Initial Trust Radius Δ₀ and press Play/Step) until ≥ 3 steps verify ρ_k and populate the RBF buffer.",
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
        prompt: "Tune Initial Trust Radius Δ₀ (or run TRMM) through ≥ 3 verified steps",
        check: (sim, params) =>
          sim.iter >= 3 && Math.abs(Number(params.trRadius ?? 0.28) - 0.28) >= 0.02,
        progressText: (sim, params) =>
          `Iter ${sim.iter}/3 · Δ₀=${Number(params.trRadius ?? 0.28).toFixed(2)} (adjust slider) · RBF=${sim.rbfCorrections.length}`,
        insight:
          "Rejecting inaccurate surrogate steps shrinks Δ_k and fits a local RBF residual so the next step tracks true J(θ)."
      },
      whyExplanation:
        "Trust-region management checks every proposed surrogate step against the true physics solver and rejects any move where real improvement falls short. Each rejected trial shrinks the purple trust circle and adds a local correction point that bends the surrogate back toward reality. Combining these safety checks with conformal drift bounds lets engineers optimize reliably even when exact adjoint gradients are too expensive to compute everywhere.",
      takeaway:
        "Trust-region verification plus local RBF residual corrections guarantee convergence even under imperfect surrogates.",
      formalization: {
        label: "Trust-Region Ratio & Conformal Shift",
        formula:
          "\\rho_k = \\frac{J(\\theta_k) - J(\\theta_k + s_k)}{\\hat{J}(\\theta_k) - \\hat{J}(\\theta_k + s_k)}, \\quad \\text{reject if } \\rho_k < \\eta_1 = 0.2",
        note: "Rejected evaluations feed a local Gaussian RBF surrogate correction while weighted conformal bounds widen under out-of-distribution drift [@alexandrov1998; @prinster2026cpc; @tibshirani2019].",
        citations: ["alexandrov1998", "prinster2026cpc", "tibshirani2019"]
      }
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
    const rippleFreq = Number(params.rippleFreq ?? 8);
    const effSob = getEffectiveSobolev(params);
    const r2 = computeSurrogateR2(rippleFreq, effSob);
    const cosG = gradientCosine(sim.theta.x, sim.theta.y, rippleFreq, effSob);
    const jTrue = trueObjective(sim.theta.x, sim.theta.y);
    const jPred = surrogateObjective(sim.theta.x, sim.theta.y, rippleFreq, effSob);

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
        "Inverse-Designed Airfoil Profile",
        isAdversarial ? "CORRUGATED" : "SMOOTH",
        isAdversarial ? PALETTE.red : PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(L.leftInner.x, L.leftInner.y, L.leftInner.w, L.leftInner.h);
      ctx.clip();

      const afCx = L.leftInner.x + L.leftInner.w * 0.08;
      const afW = L.leftInner.w * 0.84;
      const afCy = L.leftInner.y + L.leftInner.h * 0.36;
      const afScaleY = L.leftInner.h * 0.52;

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
      const infoY = L.leftInner.y + L.leftInner.h * 0.64;
      const infoH = L.leftInner.h * 0.34;
      drawRoundedBox(ctx, L.leftInner.x + 2, infoY, L.leftInner.w - 4, infoH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      const lastRec = sim.history[sim.history.length - 1];
      const qCpc = lastRec?.conformalBand ?? 0.04;
      const shiftDist = Math.hypot(
        sim.theta.x - THETA_INIT.x,
        sim.theta.y - THETA_INIT.y
      );

      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        `θ_k = (${sim.theta.x.toFixed(2)}, ${sim.theta.y.toFixed(2)})`,
        L.leftInner.x + 12,
        infoY + 18
      );

      ctx.fillStyle = PALETTE.green;
      ctx.fillText(
        `Target θ* = (${THETA_STAR.x.toFixed(2)}, ${THETA_STAR.y.toFixed(2)})`,
        L.leftInner.x + 12,
        infoY + 36
      );

      // Conformal shift bar
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `Shift ||θ−θ₀||=${shiftDist.toFixed(2)}  CPC ±${qCpc.toFixed(2)}`,
        L.leftInner.x + 12,
        infoY + 56
      );
      const barX = L.leftInner.x + 12;
      const barW = L.leftInner.w - 28;
      const barY = infoY + infoH - 16;
      drawRoundedBox(ctx, barX, barY, barW, 6, 3, { fill: "#e2e8f0" });
      drawRoundedBox(
        ctx,
        barX,
        barY,
        Math.min(barW, barW * (qCpc / 0.16)),
        6,
        3,
        { fill: qCpc > 0.09 ? PALETTE.amber : PALETTE.purple }
      );
      ctx.restore();
    }

    // 2. Right Panel: 2D Contour Landscape & Gradients
    drawPanelFrame(
      ctx,
      L.rightPanel.x,
      L.rightPanel.y,
      L.rightPanel.w,
      L.rightPanel.h,
      "Design Landscape J(θ) vs Surrogate Ĵ(θ)",
      mode.toUpperCase(),
      PALETTE.purple
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(L.plotBox.x, L.plotBox.y, L.plotBox.size, L.plotBox.size);
    ctx.clip();

    // Background true J basin heatmap + orange surrogate iso-contours
    const gn = 32;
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
    const levels = [0.35, 0.55, 0.85, 1.25, 1.75];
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

    // Optimum theta* marker
    const optScr = thetaToScreen(THETA_STAR, L);
    ctx.beginPath();
    ctx.arc(optScr.x, optScr.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.green;
    ctx.fill();
    drawPillLabel(ctx, "θ*", optScr.x + 18, optScr.y - 12, {
      color: PALETTE.green,
      border: PALETTE.green + "55"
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
        Math.max(L.plotBox.y + 14, curScr.y - rPx - 10),
        {
          color: PALETTE.purple,
          border: PALETTE.purple + "55"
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
    const arrowLen = Math.min(54, L.plotBox.size * 0.17);

    const drawGradArrow = (g: Vec2, color: string, label: string, offsetSign: number) => {
      const n = Math.hypot(g.x, g.y) || 1;
      // Screen y is inverted relative to theta_2
      const dx = (-g.x / n) * arrowLen;
      const dy = (g.y / n) * arrowLen;
      drawArrow(ctx, curScr.x, curScr.y, curScr.x + dx, curScr.y + dy, {
        color,
        lineWidth: 2.4,
        headLen: 8
      });
      drawPillLabel(
        ctx,
        label,
        curScr.x + dx * 1.15,
        curScr.y + dy * 1.15 + offsetSign * 10,
        {
          color,
          border: color + "55"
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
          radius: 8.5,
          label: "θ_k"
        },
        {
          hovered: hoveredHandle === "theta",
          active: activeHandle === "theta",
          accent: PALETTE.purple,
          labelOffsetY: 18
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
