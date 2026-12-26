import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";
import {
  computeBayesianLinearRegression,
  computeBiasVariance,
  computeLaplaceLogistic,
  createSeededRng,
  seededNormal
} from "../../sim/mlTheoryCore";

export interface LabM3Sim {
  view: "bv" | "evidence" | "laplace";
  capacityM: number;
  noiseStd: number;
  alpha: number;
  beta: number;
  showModerated: boolean;
  animTime: number;
  _lastParams: {
    view: string;
    capacityM: number;
    noiseStd: number;
    alpha: number;
    beta: number;
    showModerated: boolean;
  };
}

function readView(raw: unknown): "bv" | "evidence" | "laplace" {
  return raw === "evidence" || raw === "laplace" ? raw : "bv";
}

function syncSimFromParams(sim: LabM3Sim, params: LabParams): void {
  const nextView = readView(params.view ?? sim._lastParams.view);
  if (nextView !== sim._lastParams.view) {
    sim.view = nextView;
    sim._lastParams.view = nextView;
  }
  const nextM = clamp(Math.round(Number(params.capacityM ?? sim._lastParams.capacityM)), 1, 12);
  if (nextM !== sim._lastParams.capacityM) {
    sim.capacityM = nextM;
    sim._lastParams.capacityM = nextM;
  }
  const nextNoise = clamp(Number(params.noiseStd ?? sim._lastParams.noiseStd), 0.05, 0.5);
  if (Math.abs(nextNoise - sim._lastParams.noiseStd) > 1e-9) {
    sim.noiseStd = nextNoise;
    sim._lastParams.noiseStd = nextNoise;
  }
  const nextAlpha = clamp(Number(params.alpha ?? sim._lastParams.alpha), 0.01, 4.0);
  if (Math.abs(nextAlpha - sim._lastParams.alpha) > 1e-9) {
    sim.alpha = nextAlpha;
    sim._lastParams.alpha = nextAlpha;
  }
  const nextBeta = clamp(Number(params.beta ?? sim._lastParams.beta), 4.0, 50.0);
  if (Math.abs(nextBeta - sim._lastParams.beta) > 1e-9) {
    sim.beta = nextBeta;
    sim._lastParams.beta = nextBeta;
  }
  const nextMod = Boolean(params.showModerated ?? sim._lastParams.showModerated);
  if (nextMod !== sim._lastParams.showModerated) {
    sim.showModerated = nextMod;
    sim._lastParams.showModerated = nextMod;
  }
}

function getDeterministicBvDataset(noiseStd: number): { xTrain: number[]; tTrain: number[] } {
  const rng = createSeededRng(42);
  const nPts = 16;
  const xTrain = Array.from({ length: nPts }, (_, i) => (i + 0.5) / nPts + (rng() - 0.5) * 0.03);
  const tTrain = xTrain.map((x) => Math.sin(2 * Math.PI * x) + seededNormal(rng) * noiseStd);
  return { xTrain, tTrain };
}

interface M3PanelGeom {
  leftPanel: SafeRect;
  rightPanel: SafeRect;
  bvTrack: { x: number; y: number; w: number };
  evPlot: { x: number; y: number; w: number; h: number };
  lapTrack: { x: number; y: number; w: number };
}

function approxInnerSafe(box: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  let pad = 12;
  let headerH = 34;
  if (isCompactH) {
    const isUltra = box.h < 120;
    pad = isUltra ? 6 : 8;
    headerH = isUltra ? 19 : 22;
  } else if (isNarrowW) {
    pad = 10;
    headerH = 30;
  }
  const innerX = box.x + pad;
  const innerY = box.y + headerH;
  const innerW = Math.max(20, box.w - pad * 2);
  const innerH = Math.max(20, box.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: box.w,
    fullH: box.h
  };
}

function computeM3Geom(safe: SafeRect, leftOverride?: SafeRect, rightOverride?: SafeRect): M3PanelGeom {
  const split = computeResponsiveTwoPanels(safe, true, true, {
    pad: 8,
    gap: 10,
    leftFrac: 0.52,
    topFrac: 0.52,
    minSideBySideW: 460
  });
  const leftPanel = leftOverride ?? approxInnerSafe(split.left);
  const rightPanel = rightOverride ?? approxInnerSafe(split.right);

  const bvPadX = clamp(leftPanel.w * 0.08, 14, 28);
  const bvTrack = {
    x: leftPanel.x + bvPadX,
    y: leftPanel.y + leftPanel.h - 14,
    w: Math.max(40, leftPanel.w - bvPadX * 2)
  };

  const evPadX = clamp(rightPanel.w * 0.09, 24, 30);
  const evPadTop = clamp(rightPanel.h * 0.12, 14, 24);
  const evPadBot = clamp(rightPanel.h * 0.16, 20, 28);
  const evPlot = {
    x: rightPanel.x + evPadX,
    y: rightPanel.y + evPadTop,
    w: Math.max(40, rightPanel.w - evPadX * 1.5),
    h: Math.max(30, rightPanel.h - evPadTop - evPadBot)
  };

  const lapPadX = clamp(rightPanel.w * 0.1, 14, 28);
  const lapTrack = {
    x: rightPanel.x + lapPadX,
    y: rightPanel.y + rightPanel.h - 14,
    w: Math.max(40, rightPanel.w - lapPadX * 2)
  };

  return { leftPanel, rightPanel, bvTrack, evPlot, lapTrack };
}

function drawCompactLegend(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  maxW: number,
  items: { label: string; color: string; kind: "line" | "dashed" | "dot" | "band" }[]
): void {
  ctx.save();
  ctx.font = "600 9.5px Inter, ui-sans-serif, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  let cursorX = x;
  const centerY = y + 8;

  for (const item of items) {
    const labelW = ctx.measureText(item.label).width;
    const itemW = 16 + labelW + 10;
    if (cursorX + itemW - 8 > x + maxW) break;

    if (item.kind === "dot") {
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(cursorX + 6, centerY, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 0.8;
      ctx.stroke();
    } else if (item.kind === "band") {
      ctx.fillStyle = "rgba(42, 120, 214, 0.22)";
      ctx.fillRect(cursorX, centerY - 4, 12, 8);
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 1;
      ctx.strokeRect(cursorX, centerY - 4, 12, 8);
    } else {
      ctx.strokeStyle = item.color;
      ctx.lineWidth = item.kind === "line" ? 2.2 : 1.6;
      if (item.kind === "dashed") ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(cursorX, centerY);
      ctx.lineTo(cursorX + 12, centerY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = PALETTE.sub;
    ctx.fillText(item.label, cursorX + 15, centerY);
    cursorX += itemW;
  }
  ctx.restore();
}

export const labM3EvidenceLaplace: LabDefinition<LabM3Sim> = {
  slug: "bias-variance-evidence-laplace",
  code: "M.3",
  pillarId: "ml_theory",
  title: "Bias-Variance Tradeoff, Model Evidence & Laplace Approximation",
  shortTitle: "Evidence & Laplace",
  subtitle: "Decomposing generalisation error into bias and variance, computing MacKay Occam factors for Bayesian model selection, and approximating non-Gaussian posteriors.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "laplace-evidence",
  controlsSummary: "Explore ensemble bias-variance decomposition, Bayesian linear regression evidence peaks, and Laplace probit moderation on logistic classification.",
  landmarkPapers: ["bishop2006prml", "mackay1992evidence"],

  defaultParams: {
    view: "bv",
    capacityM: 4,
    noiseStd: 0.2,
    alpha: 0.1,
    beta: 25.0,
    showModerated: true
  },

  initSim: (params: LabParams): LabM3Sim => {
    const view = readView(params.view ?? "bv");
    const capacityM = clamp(Math.round(Number(params.capacityM ?? 4)), 1, 12);
    const noiseStd = clamp(Number(params.noiseStd ?? 0.2), 0.05, 0.5);
    const alpha = clamp(Number(params.alpha ?? 0.1), 0.01, 4.0);
    const beta = clamp(Number(params.beta ?? 25.0), 4.0, 50.0);
    const showModerated = Boolean(params.showModerated ?? true);
    return {
      view,
      capacityM,
      noiseStd,
      alpha,
      beta,
      showModerated,
      animTime: 0,
      _lastParams: { view, capacityM, noiseStd, alpha, beta, showModerated }
    };
  },

  stepSim: (sim: LabM3Sim, dt: number, params: LabParams) => {
    syncSimFromParams(sim, params);
    sim.animTime += dt;
  },

  presets: [
    {
      id: "bv-underfit",
      label: "Underfit Polynomial M=1",
      description: "High bias, low variance linear polynomial failing to capture sinusoidal curvature.",
      params: { view: "bv", capacityM: 1, noiseStd: 0.2 }
    },
    {
      id: "bv-optimal",
      label: "Optimal Capacity M=3",
      description: "Sweet spot balancing squared bias against predictive variance for minimum MSE.",
      params: { view: "bv", capacityM: 3, noiseStd: 0.2 }
    },
    {
      id: "bv-overfit",
      label: "Overfit Polynomial M=10",
      description: "Zero bias, extreme variance fitting noise fluctuations erratically.",
      params: { view: "bv", capacityM: 10, noiseStd: 0.2 }
    },
    {
      id: "evidence-occam",
      label: "MacKay Evidence Peak M*",
      description: "Bayesian model evidence balancing data fit against Occam complexity penalty at optimal capacity.",
      params: { view: "evidence", capacityM: 3, alpha: 0.1, beta: 25.0 }
    },
    {
      id: "laplace-probit",
      label: "Laplace Probit Moderation",
      description: "Integrating over weight uncertainty softens overconfident logistic predictions far from data.",
      params: { view: "laplace", alpha: 0.5, showModerated: true }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { label: "Bias-Var", value: "bv" },
        { label: "Evidence", value: "evidence" },
        { label: "Laplace", value: "laplace" }
      ]
    },
    {
      kind: "slider",
      key: "capacityM",
      label: "Polynomial Capacity M",
      min: 1,
      max: 12,
      step: 1,
      visibleWhen: (p: LabParams) => p.view === "bv"
    },
    {
      kind: "slider",
      key: "noiseStd",
      label: "Noise Std",
      min: 0.05,
      max: 0.5,
      step: 0.02,
      visibleWhen: (p: LabParams) => p.view === "bv"
    },
    {
      kind: "slider",
      key: "capacityM",
      label: "Basis Count M",
      min: 1,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => p.view === "evidence"
    },
    {
      kind: "slider",
      key: "alpha",
      label: "Prior Precision",
      min: 0.01,
      max: 2.0,
      step: 0.02,
      visibleWhen: (p: LabParams) => p.view === "evidence"
    },
    {
      kind: "slider",
      key: "beta",
      label: "Noise Precision",
      min: 4.0,
      max: 50.0,
      step: 2.0,
      visibleWhen: (p: LabParams) => p.view === "evidence"
    },
    {
      kind: "slider",
      key: "alpha",
      label: "Prior Precision",
      min: 0.05,
      max: 4.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "laplace"
    },
    {
      kind: "toggle",
      key: "showModerated",
      label: "Probit Moderation",
      onLabel: "Moderated",
      offLabel: "Unmoderated",
      visibleWhen: (p: LabParams) => p.view === "laplace"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Curve Fitting Dilemma",
      title: "1. The Curve Fitting Puzzle",
      body: "Imagine calibrating a robotic arm sensor from sixteen noisy bench measurements of a smooth periodic signal. Too simple a curve misses the oscillation entirely, while an overly flexible polynomial chases every random jitter. On the left panel, you see sixteen orange noisy observations, six thin blue and coral fits drawn from repeated datasets, the dashed true sine wave, and the thick amber ensemble mean. On the right panel, four bars split total test error into orange squared bias, purple variance, blue noise, and green total MSE (mean squared error).",
      callout: "Polynomial capacity $M$ sets the highest power $x^M$ of the fitted curve, letting you sweep from a straight line ($M=1$) to a wiggly degree-$12$ curve.",
      presetPatch: { view: "bv", capacityM: 2, noiseStd: 0.25 }
    },
    {
      id: "intro-2",
      kicker: "Error Decomposition",
      title: "2. Bias, Variance & Noise",
      body: "Expected test error breaks cleanly into three parts: **Squared Bias** measures how far the thick amber average curve misses the true sine wave across many datasets (underfitting). **Variance** measures how wildly individual blue and coral fits swing when random measurement noise changes (overfitting). **Irreducible Noise** $\\sigma_n^2$ is the hardware jitter that even the true sine wave cannot avoid. Raising polynomial capacity $M$ bends the curve closer to truth (cutting squared bias) while freeing it to chase noise (raising variance).",
      callout: "At capacity $M=3$, the orange bias bar and purple variance bar balance near minimum green total MSE.",
      presetPatch: { view: "bv", capacityM: 3, noiseStd: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bayesian Evidence",
      title: "3. Bayesian Model Evidence & Occam's Razor",
      body: "Recall that **precision** means inverse variance ($1/\\sigma^2$): high precision signals tight confidence. Here **prior precision** $\\alpha = 1/\\sigma_w^2$ acts like weight decay pulling polynomial weights toward zero, while **noise precision** $\\beta = 1/\\sigma_n^2$ measures sensor cleanliness. Rather than splitting out a validation set, **Bayesian model evidence** averages data likelihood over all weights allowed by the prior. Extra unneeded parameters dilute that prior probability mass, creating an automatic **Occam factor** that peaks at an intermediate capacity $M^*$ (at $M^* = 6$ for this dataset and noise level).",
      callout: "Look at the right panel: the green marginal likelihood curve rewards good fits while punishing needless complexity.",
      presetPatch: { view: "evidence", capacityM: 3, alpha: 0.1, beta: 25.0 }
    },
    {
      id: "intro-4",
      kicker: "Laplace Approximation",
      title: "4. Laplace Approximation for Non-Gaussian Posteriors",
      body: "Now switch from curve fitting to 2D binary classification separating blue and orange clusters. Logistic regression maps a linear score (logit) $a = w^\\top \\phi(x)$ (with features $\\phi(x) = [1, x_1, x_2]^\\top$) through the S-shaped **logistic sigmoid** $\\sigma(a) = 1/(1 + e^{-a})$ into a probability. Because that likelihood is non-Gaussian, the exact weight posterior resists closed-form integration. The **Laplace approximation** locates the peak **Maximum A Posteriori** mode $w_{\\mathrm{MAP}}$ and fits a local Gaussian using the curvature matrix (**Hessian** $H$), yielding weight covariance $S_N = H^{-1}$ drawn as the purple ellipse.",
      callout: "The left grid plots predicted class probability across 2D space, while the right ellipse displays uncertainty around the mode $w_{\\mathrm{MAP}}$.",
      presetPatch: { view: "laplace", alpha: 0.5, showModerated: true }
    },
    {
      id: "intro-5",
      kicker: "Probit Moderation",
      title: "5. Probit Moderation & Predictive Certainty",
      body: "Plugging only the single peak weight $w_{\\mathrm{MAP}}$ into $\\sigma(w_{\\mathrm{MAP}}^\\top \\phi(x))$ grows falsely confident (near $99.9\\%$) far from both clusters. That happens because the linear logit grows without bound as distance increases. Averaging over the Gaussian weight uncertainty $S_N$ fixes this by scaling the logit down with **probit moderation** $\\kappa(s^2) = (1 + \\pi s^2 / 8)^{-1/2}$, where $s^2 = \\phi(x)^\\top S_N \\phi(x)$ is the projected logit variance. Where training data are sparse, $s^2$ balloons, $\\kappa$ shrinks, and distant probabilities pull smoothly back toward `0.50`.",
      callout: "Look at the outer corners of the left grid: probit moderation softens extreme colors back toward neutral uncertainty.",
      presetPatch: { view: "laplace", alpha: 2.0, showModerated: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Decomposing Bias and Variance",
      body: "Right now polynomial capacity sits at $M = 4$. Use the **Polynomial Capacity M** slider (or drag the blue dot along the track beneath the left plot) to test $M = 1$ and $M = 10$ first. At $M = 1$ a straight line misses the sine wave (huge orange Bias² bar), whereas at $M = 10$ the translucent fits swing wildly across datasets (huge purple Variance bar). Then dial capacity $M$ to $3$ to watch total green MSE hit its sweet spot.",
      tryPrompt: "Test $M = 1$ and $M = 10$ briefly, then settle on capacity $M = 3$ (at noise std $0.2$) in the Bias-Var view.",
      whyExplanation: "A degree-$1$ line lacks the curvature to bend twice like a sine wave, locking in irreducible model bias. Degree-$10$ polynomials have enough wiggles to chase random sensor errors across every draw, exploding ensemble variance. At $M = 3$, cubic bending matches the S-curve smoothly without memorizing noise.",
      takeaway: "Total generalization error hits its minimum where falling squared bias crosses rising predictive variance.",
      visibleControls: ["view", "capacityM", "noiseStd"],
      visibleLayers: ["bv-curves", "bv-bars"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Set capacity $M$ to $3$ in the Bias-Var view to balance squared bias and variance.",
        check: (sim: LabM3Sim) => sim.capacityM === 3 && sim.view === "bv"
      },
      formalization: {
        label: "Bias-Variance Decomposition",
        formula: "E[(y - \\hat{y})^2] = (E[\\hat{y}] - y)^2 + E[(\\hat{y} - E[\\hat{y}])^2] + \\sigma_n^2",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-2",
      title: "Bayesian Evidence and Occam's Razor",
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Bridge to Bayesian Selection",
          title: "From Empirical Error to Model Evidence",
          body: "Cross-validation estimates test error by holding out part of your dataset and retraining across candidate capacities. **Bayesian model evidence** takes a different route by scoring the marginal probability of training data averaged over all prior weight vectors. Along with evidence, we track the **effective parameter count** $\\gamma = \\sum_i \\lambda_i / (\\alpha + \\lambda_i)$. Each ratio counts whether a direction is pinned down by data eigenvalue $\\lambda_i$ or held near zero by prior precision $\\alpha$.",
          callout: "Review [Lab M.2](#lab=gaussian-precision-exponential-family) for precision hyperparameter updates."
        }
      ],
      body: "Right now you are still in the Bias-Var view evaluating error across repeated datasets. Switch **Simulation View** to **Evidence** to see Bayesian linear regression on fifteen noisy observations with a shaded $\\pm 2\\sigma$ band on the left. On the right, examine the green marginal likelihood curve across basis counts $M = 1$ through $10$. Notice the circled peak $M^*$ alongside the `Gamma DoF` readout in the HUD.",
      tryPrompt: "Switch to the Evidence view and locate the green marginal likelihood peak at $M^*$ alongside `Gamma DoF` ($\\gamma$).",
      whyExplanation: "Integrating over the weight space turns prior volume into an automatic complexity tax: models larger than $M^*$ scatter probability mass over directions the observations never need. Comparing data eigenvalues $\\lambda_i$ against prior precision $\\alpha$ lets $\\gamma$ measure genuinely active degrees of freedom instead of raw parameter count.",
      takeaway: "Model evidence implements an automatic Occam's razor that penalizes unneeded parameter volume without a held-out split.",
      visibleControls: ["view", "capacityM", "alpha", "beta"],
      visibleLayers: ["evidence-curve", "fit-band"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Switch to the Evidence view and observe the marginal likelihood peak at $M^*$.",
        check: (sim: LabM3Sim) => sim.view === "evidence"
      },
      formalization: {
        label: "MacKay Evidence Approximation",
        formula: "p(t | \\alpha, \\beta, M) \\approx p(t | w_{\\mathrm{MAP}}) \\cdot \\frac{(2\\pi)^{M/2} |H|^{-1/2}}{(2\\pi)^{N/2} \\alpha^{-M/2}}",
        citations: ["mackay1992evidence", "bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Hyperparameter Tuning with Precision",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Hyperparameters",
          title: "Tuning Prior and Noise Precisions",
          body: "Instead of running grid searches over regularization and sensor noise, MacKay's evidence framework treats **prior precision** $\\alpha$ and **noise precision** $\\beta$ as continuous knobs optimized on the log-evidence surface. Remember how **effective parameter count** $\\gamma = \\sum_i \\lambda_i / (\\alpha + \\lambda_i)$ links both knobs. Each eigenvalue $\\lambda_i$ of $\\beta\\Phi^\\top\\Phi$ scales directly with $\\beta$. Cleaner sensors boost $\\lambda_i$ relative to $\\alpha$, letting the data pin down more parameters.",
          callout: "Compare with [Lab 0.6](#lab=spectral-bias-fourier-features) for spectral frequency regularization."
        }
      ],
      body: "In the Evidence view, noise precision currently defaults to $\\beta = 25$ (noise std $0.20$), while prior precision $\\alpha$ pulls weights toward zero. First watch how shifting **Prior Precision** changes $\\gamma$ and smooths the curve. Next raise **Noise Precision** $\\beta$ to $30$ or higher to represent cleaner measurements. Watch the shaded blue $\\pm 2\\sigma$ uncertainty tube contract around the orange points as the evidence curve responds.",
      tryPrompt: "Raise Noise Precision $\\beta$ to at least $30$ in the Evidence view and inspect the narrowed $\\pm 2\\sigma$ band and updated $\\gamma$.",
      whyExplanation: "Total predictive variance equals $1/\\beta + \\phi(x)^\\top S_N \\phi(x)$, so lifting $\\beta$ above $30$ shrinks the irreducible noise contribution immediately. Because data curvature $\\beta\\Phi^\\top\\Phi$ scales up with $\\beta$, more eigenvalues $\\lambda_i$ outgrow $\\alpha$, pulling $\\gamma$ upward and shifting the green Occam peak.",
      takeaway: "Raising noise precision $\\beta$ tightens predictive uncertainty and raises $\\gamma$ as cleaner data dominate the prior precision $\\alpha$.",
      visibleControls: ["view", "alpha", "beta"],
      visibleLayers: ["evidence-curve"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Raise Noise Precision $\\beta$ to $30$ or above in the Evidence view.",
        check: (sim: LabM3Sim) => sim.view === "evidence" && sim.beta >= 30.0
      },
      microCheck: {
        question: "What does increasing prior precision $\\alpha$ do to model weights?",
        options: [
          "It forces weights closer to zero, penalizing large magnitudes.",
          "It increases observational noise standard deviation $\\sigma_n$.",
          "It expands posterior covariance $S_N$ indefinitely.",
          "It maximizes marginal likelihood without any complexity penalty."
        ],
        correctIndex: 0,
        hint: "Higher $\\alpha$ corresponds to a tighter zero-mean Gaussian prior on weights.",
        explanation: "Prior precision $\\alpha = 1/\\sigma_w^2$ narrows the zero-mean Gaussian prior, pulling weight magnitudes toward zero like probabilistic weight decay."
      },
      formalization: {
        label: "Effective Parameter Count",
        formula: "\\gamma = \\sum_{i=1}^{M} \\frac{\\lambda_i}{\\alpha + \\lambda_i}",
        citations: ["mackay1992evidence", "bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Laplace Approximation and Probit Moderation",
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Bridge to Laplace Approximations",
          title: "Intractable Posteriors and Hessian Curvature",
          body: "Unlike linear regression, logistic classification passes weights through the nonlinear sigmoid $\\sigma(a)$, so its posterior has no closed-form integral. The **Laplace approximation** replaces that tilted posterior with a local Gaussian centered at the mode $w_{\\mathrm{MAP}}$. It uses the negative log-posterior **Hessian** $H$ as the precision matrix $S_N^{-1}$. That quadratic expansion unlocks calibrated predictions by propagating weight uncertainty $S_N$ into every new query point.",
          callout: "Watch the `Far Gap` pill on the right measure how strongly moderation cools overconfident outer corners."
        }
      ],
      body: "Switch **Simulation View** to **Laplace** to inspect the blue and orange 2D clusters on the left alongside the purple weight covariance ellipse $S_N$ on the right. Toggle **Probit Moderation** off (`Unmoderated`) and back on (`Moderated`). Pay close attention to the outer corners far from both data clusters. You can also drag the purple $\\alpha$ track on the right to see tighter prior precision shrink the ellipse and narrow the `Far Gap` pill.",
      tryPrompt: "Switch to the Laplace view with Probit Moderation turned on and compare the far-from-data corners against Unmoderated.",
      whyExplanation: "Away from training observations, the feature norm grows and projected logit variance $s^2 = \\phi(x)^\\top S_N \\phi(x)$ expands rapidly. Dampening the logit by $\\kappa(s^2) = (1 + \\pi s^2 / 8)^{-1/2}$ stops the sigmoid from saturating blindly, washing saturated outer colors back toward uncertain `0.50` gray.",
      takeaway: "Pairing the Laplace Hessian covariance $S_N$ with probit moderation prevents overconfident predictions far from training data.",
      visibleControls: ["view", "alpha", "showModerated"],
      visibleLayers: ["laplace-grid", "weight-ellipse"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Switch to the Laplace view with Probit Moderation enabled.",
        check: (sim: LabM3Sim) => sim.view === "laplace" && sim.showModerated
      },
      formalization: {
        label: "Laplace Probit Moderation",
        formula: "\\sigma(\\kappa(s^2) \\mu_a), \\quad \\kappa(s^2) = \\left(1 + \\frac{\\pi s^2}{8}\\right)^{-1/2}",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Bias-Variance Decomposition",
      question: "In the expected squared error decomposition, what happens to predictive variance as polynomial capacity $M$ increases?",
      options: [
        "Variance decreases monotonically to zero.",
        "Variance remains constant regardless of capacity.",
        "Variance increases as flexible models become highly sensitive to training data noise.",
        "Variance peaks at $M=1$ and drops to zero for high $M$."
      ],
      correctIndex: 2,
      hint: "Think about how high-degree polynomials fluctuate wildly when fit to different noisy datasets.",
      explanation: "Flexible high-capacity models fit idiosyncratic noise samples in each dataset, causing high variance across different training draws."
    },
    {
      id: "q2",
      title: "MacKay Evidence Peak",
      question: "Why does the Bayesian model evidence curve exhibit a distinct peak at an intermediate capacity $M^*$?",
      options: [
        "Because training error always increases with capacity.",
        "Because evidence balances data fit against the Occam factor penalty for unwarranted parameter dimensionality.",
        "Because noise precision $\\beta$ drops to zero at $M^*$.",
        "Because cross-validation accuracy is constrained by dataset size."
      ],
      correctIndex: 1,
      hint: "Consider Occam's razor: simpler models concentrate prior mass tightly, while overly complex models waste volume.",
      explanation: "MacKay evidence incorporates an Occam factor penalizing parameter volume; capacity too low underfits data, while capacity too high incurs severe complexity volume penalties."
    },
    {
      id: "q3",
      title: "Effective Parameter Count",
      question: "What does the effective parameter count $\\gamma$ measure in Bayesian linear regression?",
      options: [
        "The total number of basis functions $M$ specified in code.",
        "The signal-to-noise ratio $\\sigma_n$ over $\\alpha$.",
        "The log determinant of the Hessian matrix.",
        "The number of parameters well determined by the data rather than bounded solely by the prior."
      ],
      correctIndex: 3,
      hint: "Examine the eigenvalue ratio $\\lambda_i / (\\alpha + \\lambda_i)$.",
      explanation: "Each eigenvalue contribution $\\lambda_i / (\\alpha + \\lambda_i)$ measures how strongly that parameter direction is determined by data relative to the prior."
    },
    {
      id: "q4",
      title: "Laplace Approximation Hessian",
      question: "In the Laplace approximation, what role does the Hessian matrix evaluated at $w_{\\mathrm{MAP}}$ play?",
      options: [
        "It defines the inverse covariance (precision) matrix $S_N^{-1}$ of the Gaussian posterior over weights.",
        "It sets the prior precision hyperparameter $\\alpha$.",
        "It computes the exact marginal likelihood without Gaussian approximation.",
        "It measures the irreducible observation noise standard deviation $\\sigma_n$."
      ],
      correctIndex: 0,
      hint: "Recall the second-order Taylor expansion of the log posterior around its mode.",
      explanation: "The negative Hessian of the log posterior evaluated at $w_{\\mathrm{MAP}}$ serves as the precision matrix $S_N^{-1}$ for the Laplace Gaussian posterior."
    },
    {
      id: "q5",
      title: "Probit Moderation in Logistic Regression",
      question: "Why does probit moderation under the Laplace approximation pull logistic classification probabilities toward $0.5$ far from data?",
      options: [
        "To enforce stronger weight decay regularization during optimization.",
        "To correct for imbalanced class priors $\\pi_1$.",
        "To eliminate the irreducible observation noise floor.",
        "To account for epistemic weight uncertainty by dampening the effective activation via $\\kappa(s^2)$."
      ],
      correctIndex: 3,
      hint: "Consider what happens to predictive certainty when projected weight variance $s^2$ grows large.",
      explanation: "Weight uncertainty $s^2$ scales down the logit mean via $\\kappa(s^2)$, softening overconfident predictions in regions where training observations are sparse."
    }
  ],

  diveDeeper: [
    {
      id: "dive-bv",
      title: "Exact Bias-Variance Proof for Squared Error",
      category: "theory",
      markdown: "Starting from expected squared error over datasets $D$, $\\mathbb{E}_D[(y(x;D) - t(x))^2]$ where $t(x) = f(x) + \\varepsilon$ with $\\mathbb{E}[\\varepsilon]=0$ and $\\mathrm{Var}[\\varepsilon]=\\sigma_n^2$, adding and subtracting the ensemble mean prediction $\\bar{y}(x) = \\mathbb{E}_D[y(x;D)]$ eliminates the cross-term and yields $\\mathrm{Bias}^2 + \\mathrm{Variance} + \\sigma_n^2$.",
      formula: "E[(y - t)^2] = (E[y] - f)^2 + E[(y - E[y])^2] + \\sigma_n^2",
      citations: ["bishop2006prml"]
    },
    {
      id: "dive-mac",
      title: "MacKay Occam Factor & Effective Parameters",
      category: "theory",
      markdown: "MacKay's evidence framework approximates the marginal likelihood by integrating over parameter space with a Gaussian Laplace approximation around $w_{\\mathrm{MAP}}$. The Occam factor $[\\alpha / (2\\pi)]^{M/2} |H|^{-1/2}$ measures the ratio of posterior volume to prior volume accessible to the $M$ parameters, while $\\gamma$ counts directions governed by the data.",
      formula: "p(t|M) \\approx p(t|w_{\\mathrm{MAP}}) p(w_{\\mathrm{MAP}}) (2\\pi)^{M/2} |H|^{-1/2}",
      citations: ["mackay1992evidence", "bishop2006prml"]
    },
    {
      id: "dive-probit",
      title: "Probit Moderation Derivation",
      category: "theory",
      markdown: "For logistic regression, computing the marginal predictive distribution requires integrating $\\sigma(w^T \\phi)$ against the Gaussian weight posterior $\\mathcal{N}(w \\mid w_{\\mathrm{MAP}}, S_N)$. Approximating the logistic sigmoid by a scaled probit function turns this convolution into $\\sigma(\\kappa(s^2)\\mu_a)$ where $\\mu_a = w_{\\mathrm{MAP}}^T \\phi$ and $s^2 = \\phi^T S_N \\phi$.",
      formula: "\\int \\sigma(w^T \\phi) N(w | \\mu_w, S_N) dw \\approx \\sigma(\\kappa(s^2) \\mu_w^T \\phi)",
      citations: ["bishop2006prml"]
    }
  ],

  getHud: (sim: LabM3Sim, params: LabParams) => {
    syncSimFromParams(sim, params);
    if (sim.view === "bv") {
      const bv = computeBiasVariance({ capacityM: sim.capacityM, noiseStd: sim.noiseStd });
      return [
        { label: "Capacity M", value: `${sim.capacityM}`, tone: "blue" },
        { label: "Bias²", value: bv.bias2.toFixed(3), tone: "orange" },
        { label: "Variance", value: bv.variance.toFixed(3), tone: "purple" },
        { label: "Total MSE", value: bv.totalMse.toFixed(3), tone: "green" }
      ];
    } else if (sim.view === "evidence") {
      const blr = computeBayesianLinearRegression({ capacityM: sim.capacityM, alpha: sim.alpha, beta: sim.beta });
      return [
        { label: "Capacity M", value: `${sim.capacityM}`, tone: "blue" },
        { label: "Log Evidence", value: blr.logEvidence.toFixed(1), tone: "green" },
        { label: "Gamma DoF", value: blr.gamma.toFixed(1), tone: "purple" },
        { label: "Noise Beta", value: sim.beta.toFixed(0), tone: "orange" }
      ];
    } else {
      const lap = computeLaplaceLogistic({ alpha: sim.alpha });
      return [
        { label: "Min Eigenval", value: lap.minEigenvalue.toFixed(2), tone: "purple" },
        { label: "Moderated", value: sim.showModerated ? "Yes" : "No", tone: "blue" },
        { label: "Uncertainty Gap", value: lap.uncertaintyGapAvg.toFixed(3), tone: "orange" },
        { label: "Far Gap", value: lap.farModerationGap.toFixed(3), tone: "green" }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM3Sim>): DragHandle[] => {
    syncSimFromParams(state.sim, state.params);
    const sim = state.sim;
    const geom = computeM3Geom(safe);

    if (sim.view === "bv") {
      const t = (clamp(sim.capacityM, 1, 12) - 1) / 11;
      return [
        {
          id: "handle-main",
          x: geom.bvTrack.x + t * geom.bvTrack.w,
          y: geom.bvTrack.y,
          radius: 12,
          label: `Capacity M=${sim.capacityM}`
        }
      ];
    } else if (sim.view === "evidence") {
      const blr = computeBayesianLinearRegression({ capacityM: sim.capacityM, alpha: sim.alpha, beta: sim.beta });
      const evs = blr.evidenceVsM;
      const finiteEvs = evs.filter((e) => Number.isFinite(e.evidence)).map((e) => e.evidence);
      const minEv = finiteEvs.length ? Math.min(...finiteEvs) : -20;
      const maxEv = finiteEvs.length ? Math.max(...finiteEvs) : 0;
      const evSpan = Math.max(10, maxEv - minEv);
      const idx = clamp(sim.capacityM - 1, 0, evs.length - 1);
      const ev = evs[idx];
      const normEv = clamp((ev.evidence - minEv) / evSpan, 0, 1);
      return [
        {
          id: "handle-main",
          x: geom.evPlot.x + (idx / Math.max(1, evs.length - 1)) * geom.evPlot.w,
          y: geom.evPlot.y + geom.evPlot.h - normEv * geom.evPlot.h,
          radius: 12,
          label: `Basis M=${sim.capacityM}`
        }
      ];
    } else {
      const t = (clamp(sim.alpha, 0.05, 4.0) - 0.05) / 3.95;
      return [
        {
          id: "handle-main",
          x: geom.lapTrack.x + t * geom.lapTrack.w,
          y: geom.lapTrack.y,
          radius: 12,
          label: `Prior α=${sim.alpha.toFixed(2)}`
        }
      ];
    }
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM3Sim) => {
    if (handleId !== "handle-main") return;
    const geom = computeM3Geom(ctx.safe);

    if (sim.view === "bv") {
      const t = clamp((ctx.x - geom.bvTrack.x) / Math.max(1, geom.bvTrack.w), 0, 1);
      const nextM = clamp(Math.round(1 + t * 11), 1, 12);
      sim.capacityM = nextM;
      ctx.setParam?.("capacityM", nextM);
    } else if (sim.view === "evidence") {
      const t = clamp((ctx.x - geom.evPlot.x) / Math.max(1, geom.evPlot.w), 0, 1);
      const nextM = clamp(Math.round(1 + t * 9), 1, 10);
      sim.capacityM = nextM;
      ctx.setParam?.("capacityM", nextM);
    } else {
      const t = clamp((ctx.x - geom.lapTrack.x) / Math.max(1, geom.lapTrack.w), 0, 1);
      const nextAlpha = Math.round((0.05 + t * 3.95) * 20) / 20;
      sim.alpha = clamp(nextAlpha, 0.05, 4.0);
      ctx.setParam?.("alpha", sim.alpha);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM3Sim>) => {
    syncSimFromParams(state.sim, state.params);
    const sim = state.sim;
    const split = computeResponsiveTwoPanels(safe, true, true, {
      pad: 8,
      gap: 10,
      leftFrac: 0.52,
      topFrac: 0.52,
      minSideBySideW: 460
    });

    const left = drawPanelFrame(
      ctx,
      split.left.x,
      split.left.y,
      split.left.w,
      split.left.h,
      sim.view === "bv"
        ? "Bias-Variance Ensemble"
        : sim.view === "evidence"
          ? "Bayesian Fit & Uncertainty"
          : "Laplace Decision Contours",
      undefined,
      PALETTE.blue
    );

    const right = drawPanelFrame(
      ctx,
      split.right.x,
      split.right.y,
      split.right.w,
      split.right.h,
      sim.view === "bv"
        ? "Error Decomposition"
        : sim.view === "evidence"
          ? "Occam Peak M* & Gamma"
          : "Weight Covariance Ellipse",
      undefined,
      PALETTE.purple
    );

    const geom = computeM3Geom(safe, left, right);

    if (sim.view === "bv") {
      const bv = computeBiasVariance({ capacityM: sim.capacityM, noiseStd: sim.noiseStd });
      const { xTrain, tTrain } = getDeterministicBvDataset(sim.noiseStd);

      // Left Panel: True sin curve + sample fits + noisy obs + mean fit + capacity handle
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const legendH = 20;
      drawCompactLegend(ctx, left.x + 6, left.y + 2, left.w - 12, [
        { label: "True sin", color: PALETTE.ink, kind: "dashed" },
        { label: "Sample fits", color: PALETTE.blue, kind: "line" },
        { label: "Mean fit", color: PALETTE.amber, kind: "line" },
        { label: "Obs", color: PALETTE.orange, kind: "dot" }
      ]);

      const padX = clamp(left.w * 0.06, 12, 24);
      const trackReserve = 28;
      const pLeft = {
        x: left.x + padX,
        y: left.y + legendH + 4,
        w: Math.max(40, left.w - padX * 2),
        h: Math.max(30, left.h - legendH - trackReserve - 6)
      };

      const yToPx = (yVal: number) => pLeft.y + pLeft.h * 0.5 - (yVal / 2.1) * (pLeft.h * 0.48);

      // Subtle axis grid
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const xCoord = pLeft.x + (i / 4) * pLeft.w;
        ctx.beginPath();
        ctx.moveTo(xCoord, pLeft.y);
        ctx.lineTo(xCoord, pLeft.y + pLeft.h);
        ctx.stroke();
      }
      for (let j = 0; j <= 4; j++) {
        const yCoord = pLeft.y + (j / 4) * pLeft.h;
        ctx.beginPath();
        ctx.moveTo(pLeft.x, yCoord);
        ctx.lineTo(pLeft.x + pLeft.w, yCoord);
        ctx.stroke();
      }

      // Clip curves strictly inside pLeft plot area
      ctx.save();
      ctx.beginPath();
      ctx.rect(pLeft.x, pLeft.y, pLeft.w, pLeft.h);
      ctx.clip();

      // Individual dataset fits (translucent blue/coral)
      bv.individualCurves.forEach((curve, idx) => {
        ctx.strokeStyle = idx % 2 === 0 ? "rgba(42, 120, 214, 0.28)" : "rgba(227, 73, 72, 0.24)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        curve.forEach((yVal, i) => {
          const t = i / Math.max(1, curve.length - 1);
          const px = pLeft.x + t * pLeft.w;
          const py = yToPx(yVal);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });

      // True sin(2 pi x) curve over x in [0, 1]
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const t = i / 100;
        const yVal = Math.sin(2 * Math.PI * t);
        const px = pLeft.x + t * pLeft.w;
        const py = yToPx(yVal);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Mean prediction curve (bold amber)
      ctx.strokeStyle = PALETTE.amber;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      bv.meanPred.forEach((yVal, i) => {
        const t = i / Math.max(1, bv.meanPred.length - 1);
        const px = pLeft.x + t * pLeft.w;
        const py = yToPx(yVal);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Noisy sinusoidal training observation scatter points
      xTrain.forEach((xt, i) => {
        const px = pLeft.x + clamp(xt, 0, 1) * pLeft.w;
        const py = yToPx(tTrain[i]);
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      });

      ctx.restore(); // unclip pLeft

      // Interactive Capacity M track & drag handle at bottom of left panel
      const tr = geom.bvTrack;
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(tr.x, tr.y);
      ctx.lineTo(tr.x + tr.w, tr.y);
      ctx.stroke();

      const tM = (clamp(sim.capacityM, 1, 12) - 1) / 11;
      const hx = tr.x + tM * tr.w;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(tr.x, tr.y);
      ctx.lineTo(hx, tr.y);
      ctx.stroke();
      ctx.lineCap = "butt";

      drawDragHandle(
        ctx,
        { id: "handle-main", x: hx, y: tr.y, radius: 10 },
        {
          accent: isHandleFocused(state, "handle-main") ? PALETTE.amber : PALETTE.blue,
          hovered: state.hoveredHandle === "handle-main",
          active: state.activeHandle === "handle-main"
        }
      );

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`M=${sim.capacityM}`, tr.x + tr.w, tr.y - 11);

      ctx.restore(); // unclip left

      // Right Panel: Error Bar Chart (Bias², Variance, Noise, Total MSE)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rPadL = 28;
      const rPadR = clamp(right.w * 0.05, 10, 18);
      const rPadTop = clamp(right.h * 0.14, 18, 26);
      const rPadBot = clamp(right.h * 0.16, 20, 28);
      const pRight = {
        x: right.x + rPadL,
        y: right.y + rPadTop,
        w: Math.max(40, right.w - rPadL - rPadR),
        h: Math.max(30, right.h - rPadTop - rPadBot)
      };

      const barW = clamp(pRight.w / 5.5, 16, 48);
      const maxVal = Math.max(0.36, bv.noiseFloor * 3.0);

      // Horizontal reference lines & numeric y-axis ticks
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 2; g++) {
        const gy = pRight.y + pRight.h - (g / 2) * pRight.h;
        ctx.beginPath();
        ctx.moveTo(pRight.x, gy);
        ctx.lineTo(pRight.x + pRight.w, gy);
        ctx.stroke();
      }

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const bvTicks = pRight.h < 38 ? [0, maxVal] : [0, maxVal * 0.5, maxVal];
      for (const tv of bvTicks) {
        const gy = pRight.y + pRight.h - (tv / maxVal) * pRight.h;
        ctx.fillText(tv === 0 ? "0" : tv.toFixed(2), pRight.x - 4, gy);
      }

      const drawBar = (xCenter: number, val: number, color: string, label: string) => {
        const capped = val > maxVal;
        const barH = val <= 1e-6 ? 0 : Math.min(pRight.h, Math.max(1.5, (val / maxVal) * pRight.h));
        const bx = xCenter - barW / 2;
        const by = pRight.y + pRight.h - barH;
        if (barH > 0) {
          ctx.fillStyle = color;
          ctx.fillRect(bx, by, barW, barH);
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 1;
          ctx.strokeRect(bx, by, barW, barH);

          if (capped) {
            ctx.strokeStyle = PALETTE.ink;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(bx, by + 2);
            ctx.lineTo(xCenter, by - 2);
            ctx.lineTo(bx + barW, by + 2);
            ctx.stroke();
          }
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "600 10px Inter, ui-sans-serif, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(label, xCenter, pRight.y + pRight.h + 13);
        ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        const valText = capped ? `${val.toFixed(2)}↑` : val.toFixed(3);
        ctx.fillText(valText, xCenter, Math.max(right.y + 10, by - 6));
      };

      drawBar(pRight.x + pRight.w * 0.14, bv.bias2, PALETTE.orange, "Bias²");
      drawBar(pRight.x + pRight.w * 0.38, bv.variance, PALETTE.purple, "Variance");
      drawBar(pRight.x + pRight.w * 0.62, bv.noiseFloor, PALETTE.blue, "Noise");
      drawBar(pRight.x + pRight.w * 0.86, bv.totalMse, PALETTE.green, "Total MSE");

      ctx.restore();
    } else if (sim.view === "evidence") {
      const blr = computeBayesianLinearRegression({ capacityM: sim.capacityM, alpha: sim.alpha, beta: sim.beta });

      // Left Panel: Bayesian Linear Regression fit + uncertainty band
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const legendH = 20;
      drawCompactLegend(ctx, left.x + 6, left.y + 2, left.w - 12, [
        { label: "True sin", color: PALETTE.ink, kind: "dashed" },
        { label: "Post. mean", color: PALETTE.blue, kind: "line" },
        { label: "±2σ", color: PALETTE.blue, kind: "band" },
        { label: "Obs", color: PALETTE.orange, kind: "dot" }
      ]);

      const padX = clamp(left.w * 0.06, 12, 24);
      const padBot = clamp(left.h * 0.08, 10, 18);
      const pLeft = {
        x: left.x + padX,
        y: left.y + legendH + 4,
        w: Math.max(40, left.w - padX * 2),
        h: Math.max(30, left.h - legendH - padBot - 4)
      };

      const yToPx = (yVal: number) => pLeft.y + pLeft.h * 0.5 - (yVal / 2.2) * (pLeft.h * 0.48);

      // Grid
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const gx = pLeft.x + (i / 4) * pLeft.w;
        ctx.beginPath();
        ctx.moveTo(gx, pLeft.y);
        ctx.lineTo(gx, pLeft.y + pLeft.h);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.moveTo(pLeft.x, yToPx(0));
      ctx.lineTo(pLeft.x + pLeft.w, yToPx(0));
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      ctx.rect(pLeft.x, pLeft.y, pLeft.w, pLeft.h);
      ctx.clip();

      // True sin(2 pi x) curve on [0, 1]
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const t = i / 100;
        const yVal = Math.sin(2 * Math.PI * t);
        const px = pLeft.x + t * pLeft.w;
        const py = yToPx(yVal);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Uncertainty band (+- 2 std)
      ctx.fillStyle = "rgba(42, 120, 214, 0.16)";
      ctx.beginPath();
      blr.predictiveMean.forEach((mu, i) => {
        const t = i / Math.max(1, blr.predictiveMean.length - 1);
        const std = blr.predictiveStd[i] ?? 0;
        const px = pLeft.x + t * pLeft.w;
        const py = yToPx(mu + 2 * std);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      for (let i = blr.predictiveMean.length - 1; i >= 0; i--) {
        const t = i / Math.max(1, blr.predictiveMean.length - 1);
        const std = blr.predictiveStd[i] ?? 0;
        const px = pLeft.x + t * pLeft.w;
        const py = yToPx(blr.predictiveMean[i] - 2 * std);
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();

      // Predictive mean
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      blr.predictiveMean.forEach((mu, i) => {
        const t = i / Math.max(1, blr.predictiveMean.length - 1);
        const px = pLeft.x + t * pLeft.w;
        const py = yToPx(mu);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Train points on [0, 1]
      blr.xTrain.forEach((xt, idx) => {
        const tt = blr.tTrain[idx];
        const px = pLeft.x + clamp(xt, 0, 1) * pLeft.w;
        const py = yToPx(tt);
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      });

      ctx.restore(); // unclip pLeft
      ctx.restore(); // unclip left

      // Right Panel: Evidence vs M curve highlighting M* and interactive M handle
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const pRight = geom.evPlot;
      const evs = blr.evidenceVsM;
      const finiteEvs = evs.filter((e) => Number.isFinite(e.evidence)).map((e) => e.evidence);
      const minEv = finiteEvs.length ? Math.min(...finiteEvs) : -20;
      const maxEv = finiteEvs.length ? Math.max(...finiteEvs) : 0;
      const evSpan = Math.max(10, maxEv - minEv);
      const bestEvItem = evs.reduce((best, cur) => (cur.evidence > best.evidence ? cur : best), evs[0]);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 0; i < evs.length; i++) {
        const px = pRight.x + (i / Math.max(1, evs.length - 1)) * pRight.w;
        ctx.beginPath();
        ctx.moveTo(px, pRight.y);
        ctx.lineTo(px, pRight.y + pRight.h);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.moveTo(pRight.x, pRight.y + pRight.h);
      ctx.lineTo(pRight.x + pRight.w, pRight.y + pRight.h);
      ctx.stroke();

      // Compact numeric y-axis ticks
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const evYMax = minEv + evSpan;
      const evMid = minEv + evSpan * 0.5;
      const evTicks =
        pRight.h < 40
          ? [
              { val: minEv, label: minEv.toFixed(0) },
              { val: evYMax, label: evYMax.toFixed(0) }
            ]
          : [
              { val: minEv, label: minEv.toFixed(0) },
              { val: evMid, label: evMid.toFixed(0) },
              { val: evYMax, label: evYMax.toFixed(0) }
            ];
      for (const tk of evTicks) {
        const normEv = clamp((tk.val - minEv) / evSpan, 0, 1);
        const py = pRight.y + pRight.h - normEv * pRight.h;
        ctx.fillText(tk.label, pRight.x - 4, py);
      }

      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      evs.forEach((ev, idx) => {
        const px = pRight.x + (idx / Math.max(1, evs.length - 1)) * pRight.w;
        const normEv = clamp((ev.evidence - minEv) / evSpan, 0, 1);
        const py = pRight.y + pRight.h - normEv * pRight.h;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const compactLabels = pRight.w < 240;
      evs.forEach((ev, idx) => {
        const px = pRight.x + (idx / Math.max(1, evs.length - 1)) * pRight.w;
        const normEv = clamp((ev.evidence - minEv) / evSpan, 0, 1);
        const py = pRight.y + pRight.h - normEv * pRight.h;
        const isCurrent = ev.m === sim.capacityM;
        const isBest = ev.m === bestEvItem.m;

        if (isBest) {
          ctx.strokeStyle = PALETTE.green;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, 8, 0, 2 * Math.PI);
          ctx.stroke();
          ctx.fillStyle = PALETTE.green;
          ctx.font = "700 9.5px Inter, ui-sans-serif, system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`M*=${ev.m}`, px, Math.max(right.y + 9, py - 11));
        }

        if (isCurrent) {
          const flipBelow = py < pRight.y + pRight.h * 0.45;
          drawDragHandle(
            ctx,
            { id: "handle-main", x: px, y: py, radius: right.h < 90 ? 8 : 10, label: `Basis M=${sim.capacityM}` },
            {
              accent: isHandleFocused(state, "handle-main") ? PALETTE.amber : PALETTE.blue,
              hovered: state.hoveredHandle === "handle-main",
              active: state.activeHandle === "handle-main",
              labelOffsetY: flipBelow ? 18 : -20,
              bounds: {
                x: right.x,
                y: right.y,
                w: right.w,
                h: Math.max(36, pRight.y + pRight.h - right.y + 4)
              }
            }
          );
        } else {
          ctx.fillStyle = isBest ? PALETTE.green : PALETTE.sub;
          ctx.beginPath();
          ctx.arc(px, py, 4, 0, 2 * Math.PI);
          ctx.fill();
        }

        ctx.fillStyle = isCurrent ? PALETTE.blue : PALETTE.ink;
        ctx.font = isCurrent ? "700 9.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(compactLabels ? `${ev.m}` : `M${ev.m}`, px, pRight.y + pRight.h + 13);
      });

      ctx.restore();
    } else {
      const lap = computeLaplaceLogistic({ alpha: sim.alpha });

      // Left Panel: Logistic Decision Grid & Probit Moderation Contours
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const headerStrip = 22;
      drawPillRow(
        ctx,
        [
          { text: sim.showModerated ? "Probit Moderated" : "Unmoderated Plugin", color: sim.showModerated ? PALETTE.blue : PALETTE.orange },
          { text: `Prior α=${sim.alpha.toFixed(2)}` }
        ],
        left.x + 6,
        left.y + 2,
        Math.max(60, left.w - 12),
        { align: "left" }
      );

      const padX = clamp(left.w * 0.06, 10, 22);
      const padBot = clamp(left.h * 0.06, 8, 16);
      const pLeft = {
        x: left.x + padX,
        y: left.y + headerStrip + 4,
        w: Math.max(40, left.w - padX * 2),
        h: Math.max(30, left.h - headerStrip - padBot - 4)
      };

      const gridRes = 21;
      const cellW = pLeft.w / (gridRes - 1);
      const cellH = pLeft.h / (gridRes - 1);

      ctx.save();
      ctx.beginPath();
      ctx.rect(pLeft.x, pLeft.y, pLeft.w, pLeft.h);
      ctx.clip();

      lap.grid.forEach((pt) => {
        const px = pLeft.x + ((pt.x + 3) / 6) * pLeft.w;
        const py = pLeft.y + pLeft.h - ((pt.y + 3) / 6) * pLeft.h;
        const pVal = sim.showModerated ? pt.pLap : pt.pPlug;
        const r = Math.round(235 * (1 - pVal) + 42 * pVal);
        const g = Math.round(104 * (1 - pVal) + 120 * pVal);
        const b = Math.round(52 * (1 - pVal) + 214 * pVal);
        const cert = Math.abs(pVal - 0.5) * 2;
        const alphaCell = 0.08 + cert * 0.34;
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alphaCell.toFixed(3)})`;
        ctx.fillRect(px - cellW / 2, py - cellH / 2, cellW + 1, cellH + 1);
      });

      // Dataset scatter
      lap.dataset.forEach((d) => {
        const px = pLeft.x + ((d.x[0] + 3) / 6) * pLeft.w;
        const py = pLeft.y + pLeft.h - ((d.x[1] + 3) / 6) * pLeft.h;
        ctx.fillStyle = d.y === 1 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, 5.2, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });

      ctx.restore(); // unclip pLeft
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(pLeft.x, pLeft.y, pLeft.w, pLeft.h);
      ctx.restore(); // unclip left

      // Right Panel: 2D Weight Covariance Ellipse & Prior Alpha Handle
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      drawPillRow(
        ctx,
        [
          { text: `λₘᵢₙ: ${lap.minEigenvalue.toFixed(2)}` },
          { text: `Far Gap: ${lap.farModerationGap.toFixed(3)}` }
        ],
        right.x + 6,
        right.y + 2,
        Math.max(60, right.w - 12),
        { align: "left" }
      );

      const rPadX = clamp(right.w * 0.08, 12, 24);
      const trackReserve = 28;
      const pRight = {
        x: right.x + rPadX,
        y: right.y + 26,
        w: Math.max(40, right.w - rPadX * 2),
        h: Math.max(30, right.h - 26 - trackReserve - 4)
      };

      const mapX = pRight.x + pRight.w / 2;
      const mapY = pRight.y + pRight.h / 2;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pRight.x, mapY);
      ctx.lineTo(pRight.x + pRight.w, mapY);
      ctx.moveTo(mapX, pRight.y);
      ctx.lineTo(mapX, pRight.y + pRight.h);
      ctx.stroke();

      // Fixed world-space scale around MAP center (w1, w2) so increasing alpha visibly shrinks the ellipse
      const wMap1 = lap.wMap[1] ?? 0;
      const wMap2 = lap.wMap[2] ?? 0;
      const maxExtent = 2.6;
      const scalePx = (Math.min(pRight.w, pRight.h) * 0.38) / maxExtent;

      // Compact -2, 0, +2 axis ticks
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      const tickStepPx = 2 * scalePx;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("-2", mapX - tickStepPx, mapY + 3);
      ctx.fillText("+2", mapX + tickStepPx, mapY + 3);
      if (tickStepPx >= 28) {
        ctx.fillText("0", mapX + 6, mapY + 3);
      }
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("+2", mapX - 4, mapY - tickStepPx);
      ctx.fillText("-2", mapX - 4, mapY + tickStepPx);

      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.5;
      ctx.fillStyle = "rgba(98, 80, 214, 0.14)";
      ctx.beginPath();
      lap.weightEllipse.forEach((we, idx) => {
        const px = mapX + (we[0] - wMap1) * scalePx;
        const py = mapY - (we[1] - wMap2) * scalePx;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // MAP center point
      ctx.fillStyle = PALETTE.purple;
      ctx.beginPath();
      ctx.arc(mapX, mapY, 5.5, 0, 2 * Math.PI);
      ctx.fill();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "600 9.5px Inter, ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`MAP (${wMap1.toFixed(2)}, ${wMap2.toFixed(2)})`, pRight.x + 2, pRight.y + 10);

      // Interactive Prior Alpha track & handle at bottom of right panel
      const tr = geom.lapTrack;
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(tr.x, tr.y);
      ctx.lineTo(tr.x + tr.w, tr.y);
      ctx.stroke();

      const tA = (clamp(sim.alpha, 0.05, 4.0) - 0.05) / 3.95;
      const hx = tr.x + tA * tr.w;
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(tr.x, tr.y);
      ctx.lineTo(hx, tr.y);
      ctx.stroke();
      ctx.lineCap = "butt";

      drawDragHandle(
        ctx,
        { id: "handle-main", x: hx, y: tr.y, radius: 10 },
        {
          accent: isHandleFocused(state, "handle-main") ? PALETTE.amber : PALETTE.purple,
          hovered: state.hoveredHandle === "handle-main",
          active: state.activeHandle === "handle-main"
        }
      );

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`α=${sim.alpha.toFixed(2)}`, tr.x + tr.w, tr.y - 11);

      ctx.restore();
    }
  },

  Inspector: ({ sim, setParam }: LabInspectorProps<LabM3Sim>) => {
    return React.createElement(
      "div",
      { style: { padding: "12px", background: PALETTE.soft, borderRadius: "8px", fontSize: "13px" } },
      React.createElement("div", { style: { fontWeight: "bold", marginBottom: "8px", color: PALETTE.ink } }, "Lab M.3 Quick Inspector"),
      React.createElement("div", { style: { color: PALETTE.sub, marginBottom: "6px" } }, `Current View: ${sim.view.toUpperCase()}`),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px", marginTop: "8px" } },
        React.createElement(
          "button",
          {
            onClick: () => setParam("view", "bv"),
            style: { flex: 1, padding: "6px", background: sim.view === "bv" ? PALETTE.blue : PALETTE.white, color: sim.view === "bv" ? "#fff" : PALETTE.ink, border: `1px solid ${PALETTE.line}`, borderRadius: "4px", cursor: "pointer" }
          },
          "Bias-Var"
        ),
        React.createElement(
          "button",
          {
            onClick: () => setParam("view", "evidence"),
            style: { flex: 1, padding: "6px", background: sim.view === "evidence" ? PALETTE.blue : PALETTE.white, color: sim.view === "evidence" ? "#fff" : PALETTE.ink, border: `1px solid ${PALETTE.line}`, borderRadius: "4px", cursor: "pointer" }
          },
          "Evidence"
        ),
        React.createElement(
          "button",
          {
            onClick: () => setParam("view", "laplace"),
            style: { flex: 1, padding: "6px", background: sim.view === "laplace" ? PALETTE.blue : PALETTE.white, color: sim.view === "laplace" ? "#fff" : PALETTE.ink, border: `1px solid ${PALETTE.line}`, borderRadius: "4px", cursor: "pointer" }
          },
          "Laplace"
        )
      )
    );
  }
};
