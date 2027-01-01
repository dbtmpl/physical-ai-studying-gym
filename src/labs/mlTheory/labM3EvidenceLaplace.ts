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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Evidence & Laplace",
      body: "Every machine learning model faces a fundamental tension: how complex should it be? In this lab, you will explore why overly simple models miss real patterns, why overly flexible models memorize random noise, how Bayesian evidence chooses complexity automatically without a validation split, and how Laplace approximations keep classifiers honest far from training data.",
      callout: "Decomposing generalisation error into bias and variance, computing MacKay Occam factors for Bayesian model selection, and approximating non-Gaussian posteriors.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Curve Fitting Dilemma",
      title: "1. The Curve-Fitting Puzzle: Too Rigid vs. Too Wiggly",
      body: "Start with a concrete bench test: calibrating a robotic arm sensor from sixteen noisy readings of a smooth sine wave. If you fit a flat line, it misses the wave completely. If you fit a wildly flexible polynomial with many bends, it chases every single random measurement glitch instead of the true motion. We dial that flexibility using **polynomial capacity** $M$, the highest power $x^M$ allowed in our curve.\n\nLook at the left panel right now. Sixteen orange dots mark noisy readings around the dashed black true sine wave. Six thin blue and coral curves show models fit to different random noise draws of the same experiment, and the thick amber curve is their average. On the right panel, four bars split total test **mean squared error (MSE)** (green) into orange squared bias, purple variance, and blue sensor noise. Next, we unpack what each bar measures.",
      callout: "Polynomial capacity $M$ sets the highest power $x^M$ in the model, sweeping from a stiff straight line ($M = 1$) to a highly wiggly degree-`12` curve.",
      presetPatch: { view: "bv", capacityM: 2, noiseStd: 0.25 }
    },
    {
      id: "intro-2",
      kicker: "Error Decomposition",
      title: "2. Splitting Error into Bias, Variance, and Noise",
      body: "Slide 1 showed four bars tracking expected test error across fresh noisy experiments. Notice how total test MSE breaks cleanly into three additive pieces: $\\mathbb{E}[(y - \\hat{y})^2] = (\\mathbb{E}[\\hat{y}] - f)^2 + \\mathbb{E}[(\\hat{y} - \\mathbb{E}[\\hat{y}])^2] + \\sigma_n^2$, where $f(x)$ is the true sine wave and $\\hat{y}(x)$ is a fitted curve.\n\nUnpack each term in plain words. The first term, **Squared Bias** (orange bar), measures how far the thick amber average curve misses $f(x)$ because the model is too stiff (**underfitting**). The second term, **Variance** (purple bar), measures how wildly individual blue and coral fits swing around their average when the model chases random noise (**overfitting**). Both are model-capacity artifacts.\n\nThe third term, **irreducible noise** $\\sigma_n^2$ (blue bar), is physical sensor jitter squared, where $\\sigma_n$ is the noise standard deviation. Gut-check the limit: even if you knew the exact true sine wave ($\\text{bias} = 0$, $\\text{variance} = 0$), test error still cannot drop below $\\sigma_n^2$. Raising $M$ cuts bias while inflating variance, forming a U-shaped green Total MSE curve. At $M = 3$ on screen now, those two forces balance near the sweet spot. Next, we ask how Bayesian inference picks capacity using only one training set.",
      callout: "At $M = 3$, orange squared bias and purple variance reach a balanced sweet spot that drives the green Total MSE bar near its minimum.",
      presetPatch: { view: "bv", capacityM: 3, noiseStd: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bayesian Evidence",
      title: "3. Bayesian Model Evidence and Occam's Razor",
      body: "Slides 1 and 2 picked capacity by averaging across many synthetic datasets. In real robotics, you rarely get extra datasets, and holding out a validation split wastes precious measurements. How can we choose complexity from one dataset alone?\n\nBayesian linear regression places a Gaussian prior $p(w \\mid \\alpha) = \\mathcal{N}(0, \\alpha^{-1} I)$ over the weights using two **precisions** (inverse variances $1/\\sigma^2$, [Lab M.2](#lab=gaussian-precision-exponential-family)). Here **prior precision** $\\alpha = 1/\\sigma_w^2$ shrinks large weights like weight decay, while **noise precision** $\\beta = 1/\\sigma_n^2$ measures sensor cleanliness.\n\nInstead of scoring just one best weight vector, we average the data likelihood over every weight vector allowed by the prior: $p(t \\mid \\alpha, \\beta, M) = \\int p(t \\mid w, \\beta)\\,p(w \\mid \\alpha)\\,dw$. This integral is called **Bayesian model evidence**. Too-simple models miss the orange points. Overly complex models spread fixed unit prior probability across a huge space of wiggly bad curves, paying an automatic **Occam factor** volume tax. On the right, the green log-evidence curve peaks cleanly at intermediate capacity $M^*$ (`6`), while the left plots the blue posterior mean and $\\pm 2\\sigma$ uncertainty ribbon. Next, we move to classification, where exact integrals break down.",
      callout: "On the right panel, the green marginal likelihood curve peaks at intermediate capacity $M^*$, balancing data fit against the automatic Occam complexity penalty.",
      presetPatch: { view: "evidence", capacityM: 3, alpha: 0.1, beta: 25.0 }
    },
    {
      id: "intro-4",
      kicker: "Laplace Approximation",
      title: "4. Laplace Approximation for Non-Gaussian Posteriors",
      body: "Slide 3 computed model evidence in closed form because linear regression pairs a Gaussian prior with Gaussian noise. Now switch to binary classification between a blue cluster and an orange cluster. Logistic regression computes a linear score $a = w^\\top \\phi(x)$ (called the **logit**, with augmented features $\\phi(x) = [1, x_1, x_2]^\\top$) and squashes it into a probability using the **logistic sigmoid** $\\sigma(a) = 1 / (1 + e^{-a})$.\n\nLet's gut-check that S-curve: at $a = 0$, $\\sigma(0) = 0.5$ (a 50/50 toss-up); large positive $a$ approaches `1`, while large negative $a$ approaches `0`. Why does that S-curve break our exact formulas? Multiplying a Gaussian prior by sigmoid likelihoods creates a skewed, non-Gaussian weight posterior with no closed-form integral.\n\nTo rescue tractable inference, we use a two-step Gaussian fit called the **Laplace approximation**. First, find the peak of the posterior, known as the **Maximum A Posteriori (MAP)** mode $w_{\\mathrm{MAP}}$. Second, measure the local curvature (**Hessian** $H$) of the negative log-posterior right at that peak and wrap a Gaussian around it with covariance $S_N = H^{-1}$. That produces the purple weight ellipse on the right panel. Next, we see why propagating $S_N$ matters far away from training data.",
      callout: "The left grid maps predicted class probability across 2D input space, while the right purple ellipse shows local Gaussian weight uncertainty $S_N$ around $w_{\\mathrm{MAP}}$.",
      presetPatch: { view: "laplace", alpha: 0.5, showModerated: true },
      manimVideo: {
        src: "manim/labM3_laplace_skewed_posterior.mp4",
        caption:
          "Multiplying a Gaussian prior by logistic sigmoid likelihoods carves an asymmetric 3D weight posterior, which the Laplace approximation fits locally using peak Hessian curvature at the MAP mode."
      }
    },
    {
      id: "intro-5",
      kicker: "Probit Moderation",
      title: "5. Probit Moderation: Softening Overconfident Outer Corners",
      body: "Slide 4 wrapped the logistic weight posterior in a local Gaussian centered at $w_{\\mathrm{MAP}}$ with covariance $S_N$. The naive shortcut ignores $S_N$ completely and plugs only the single point estimate $w_{\\mathrm{MAP}}$ into $\\sigma(w_{\\mathrm{MAP}}^\\top \\phi(x))$. Why is that shortcut dangerous for safety-critical robots?\n\nAs a test point moves far away from both blue and orange clusters, the linear score $w_{\\mathrm{MAP}}^\\top \\phi(x)$ grows huge. That forces the sigmoid near `99.9%` confidence in empty space where the model has never seen a single example, a severe plug-in estimation artifact.\n\nAveraging over the purple weight ellipse $S_N$ fixes that false certainty through **probit moderation**. At any query $x$, the projected logit variance $s^2 = \\phi(x)^\\top S_N \\phi(x)$ measures how much the linear score wobbles when weights vary inside $S_N$. We dampen the mean logit by $\\kappa(s^2) = (1 + \\pi s^2 / 8)^{-1/2}$. Gut-check both limits: where $s^2 = 0$, $\\kappa = 1$ (no change); far from data where $s^2$ grows huge, $\\kappa$ shrinks toward `0`, pulling outer corners smoothly back toward uncertain `0.50` gray. Next, you will take the controls across all three views.",
      callout: "Watch the outer corners of the left grid soften toward neutral uncertainty as probit moderation dampens logits where projected weight variance $s^2$ grows large.",
      presetPatch: { view: "laplace", alpha: 2.0, showModerated: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Decomposing Bias and Variance",
      body: "Start in the **Bias-Var** view at baseline capacity $M = 4$ and noise $\\sigma_n = 0.20$. On the left, sixteen noisy orange readings surround the dashed sine wave alongside six dataset fits and their thick amber average. On the right, the green Total MSE bar sums orange squared bias, purple variance, and the fixed blue sensor noise floor.\n\nAn engineer notices that raising polynomial capacity $M$ drives training error toward zero and conjectures that maximizing $M$ will also minimize expected test MSE across fresh noisy trials. Test that conjecture across low and high degrees, then locate the unique intermediate capacity that actually minimizes the green Total MSE bar.",
      tryPrompt: "Falsify the higher-capacity-is-always-better claim in the Bias-Var view and locate the intermediate polynomial degree that minimizes the green Total MSE bar.",
      whyExplanation: "You just refuted the maximum-capacity claim and located the bias-variance sweet spot directly on the error chart. A straight degree-`1` line lacks the curvature to bend through a full sine wave, locking in large orange squared bias. Very high-degree polynomials have enough freedom to memorize each dataset's random noise, making individual fits swing wildly and exploding purple variance.\n\nAt degree `3`, cubic curvature captures the S-wave smoothly while keeping variance small. That balance minimizes green total test MSE above the fixed hardware noise floor $\\sigma_n^2$.",
      takeaway: "Total generalization error hits its minimum where falling squared bias crosses rising predictive variance.",
      visibleControls: ["view", "capacityM", "noiseStd"],
      visibleLayers: ["bv-curves", "bv-bars"],
      focusHandles: ["handle-main"],
      microCheck: {
        question:
          "While calibrating a robotic arm sensor, you increase polynomial degree from $M = 3$ to $M = 10$ and observe training error drop nearly to zero while test error across fresh trials jumps sharply. Which component of the bias-variance-noise decomposition caused that jump?",
        options: [
          "Irreducible sensor noise $\\sigma_n^2$, because higher-degree polynomials inject physical noise into the hardware.",
          "Squared bias, because extra powers of $x$ prevent the average curve from matching the sine wave.",
          "Predictive variance, because excess flexibility lets each fit chase idiosyncratic random noise in its own training draw.",
          "Both squared bias and irreducible noise simultaneously."
        ],
        correctIndex: 2,
        hint: "When capacity $M$ jumps from `3` to `10` at fixed hardware noise $\\sigma_n$, how does the spread among the six individual fits behave relative to their amber ensemble mean?",
        explanation:
          "Irreducible noise $\\sigma_n^2$ depends strictly on hardware, and squared bias falls as polynomial flexibility increases. The jump in test error comes from **predictive variance**: overly flexible curves bend differently for every noisy training draw."
      },
      goal: {
        prompt: "Locate the sweet-spot polynomial degree in the Bias-Var view that minimizes the green Total MSE bar.",
        hint: "As capacity changes, orange Squared Bias and purple Variance move in opposite directions; at which intermediate degree does their sum reach its lowest point?",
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
          title: "Scoring Model Complexity Without a Validation Split",
          body: "In Step 1, we found the best polynomial degree by averaging across many synthetic datasets. In real robotics experiments, you usually hold only one small dataset, and carving out a validation split throws away precious readings. **Bayesian model evidence** solves this by averaging the probability of the training targets over every weight vector allowed by the Gaussian prior.\n\nBayesian regression also reports the **effective parameter count** $\\gamma = \\sum_i \\lambda_i / (\\alpha + \\lambda_i)$. Here each $\\lambda_i$ measures how strongly the data pin down weight direction $i$, and $\\alpha$ is prior precision. Directions tightly constrained by data contribute nearly `1` to $\\gamma$, while unconstrained directions stay near `0`, showing how many parameters the data truly support.",
          callout: "Review [Lab M.2](#lab=gaussian-precision-exponential-family) to see how inverse-variance precision blocks encode posterior certainty."
        }
      ],
      body: "You are still looking at the repeated-dataset ensemble in the Bias-Var view. A colleague argues that without a held-out validation split, any score computed strictly on the training set must reward maximum capacity (`M = 10`) because extra basis functions only shrink training residuals.\n\nTest that claim by opening the **Evidence** view to evaluate Bayesian linear regression on a single fifteen-point dataset. Inspect the green marginal log-evidence curve across basis counts `1` through `10` alongside `Gamma DoF` ($\\gamma$) to see whether evidence climbs monotonically to `M = 10` or peaks at an intermediate Occam capacity $M^*$.",
      tryPrompt: "Open the Evidence view to test whether single-dataset Bayesian model evidence rewards maximum capacity `M = 10` or peaks at an intermediate Occam capacity $M^*$.",
      whyExplanation: "You just refuted the single-dataset monotonicity claim by switching from empirical ensemble averaging to analytical Bayesian model selection. Integrating the likelihood over the Gaussian weight prior turns unneeded parameter volume into an automatic complexity tax.\n\nAdding basis functions beyond $M^*$ dilutes fixed prior probability mass across wiggly curves that miss the observations. Comparing data curvature eigenvalues $\\lambda_i$ against prior precision $\\alpha$ lets $\\gamma$ count genuinely data-determined parameters rather than raw basis count.",
      takeaway: "Model evidence implements an automatic Occam's razor that penalizes unneeded parameter volume without a held-out split.",
      visibleControls: ["view", "capacityM", "alpha", "beta"],
      visibleLayers: ["evidence-curve", "fit-band"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Open the Evidence view to test whether Bayesian model evidence peaks at an intermediate Occam capacity $M^*$ instead of `M = 10`.",
        hint: "Which Simulation View replaces repeated synthetic datasets with a single-dataset Bayesian marginal log-evidence curve and `Gamma DoF` readout?",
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
          title: "How Prior and Noise Precisions Govern Effective Parameters",
          body: "Step 2 showed that model evidence picks an intermediate basis count $M^*$ automatically. Even better, MacKay's evidence framework tunes **prior precision** $\\alpha$ (regularization strength) and **noise precision** $\\beta = 1 / \\sigma_n^2$ (sensor cleanliness) directly on the log-evidence surface instead of running costly grid searches.\n\nNotice how both knobs meet inside the **effective parameter count** $\\gamma = \\sum_i \\lambda_i / (\\alpha + \\lambda_i)$. Each eigenvalue $\\lambda_i$ of the data precision matrix $\\beta \\Phi^\\top \\Phi$ scales directly with $\\beta$. When hardware noise drops and $\\beta$ rises, data eigenvalues outgrow $\\alpha$, letting the observations pin down more effective parameters and shrinking predictive error bars.",
          callout: "Compare prior precision smoothing with spectral frequency regularization in [Lab 0.6](#lab=spectral-bias-fourier-features)."
        }
      ],
      body: "In the **Evidence** view's baseline ($\\alpha = 0.10$, $\\beta = 25$), moderate sensor noise leaves a wide shaded $\\pm 2\\sigma$ uncertainty ribbon around the blue curve while `Gamma DoF` ($\\gamma$) sits well below the raw basis count.\n\nA teammate argues that upgrading to a cleaner, lower-noise bench sensor can shrink the irreducible noise floor $1 / \\beta$, yet cannot change `Gamma DoF` because the number of points $N$ and basis count $M$ never changed. Falsify that fixed-$\\gamma$ claim in the Evidence view by moving into a cleaner sensor regime and checking how both the $\\pm 2\\sigma$ tube and `Gamma DoF` respond.",
      tryPrompt: "Falsify the fixed-$\\gamma$ claim in the Evidence view by testing a cleaner, lower-noise sensor regime and checking how the $\\pm 2\\sigma$ band and `Gamma DoF` respond.",
      whyExplanation: "You just refuted the fixed-$\\gamma$ claim and saw measurement precision govern both predictive uncertainty and effective capacity. Total predictive variance equals $1 / \\beta + \\phi(x)^\\top S_N \\phi(x)$, so raising noise precision $\\beta$ shrinks the irreducible observation floor $1 / \\beta$ right away.\n\nAt the same time, scaling up the data Hessian $\\beta \\Phi^\\top \\Phi$ boosts every eigenvalue $\\lambda_i = \\beta \\tilde{\\lambda}_i$ relative to $\\alpha$. Cleaner readings overpower the prior along more directions, lifting `Gamma DoF` upward.",
      takeaway: "Raising noise precision $\\beta$ tightens predictive uncertainty and raises $\\gamma$ as cleaner data dominate the prior precision $\\alpha$.",
      visibleControls: ["view", "alpha", "beta"],
      visibleLayers: ["evidence-curve"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Test a cleaner, lower-noise sensor regime in the Evidence view where higher measurement precision contracts the $\\pm 2\\sigma$ band and lifts `Gamma DoF`.",
        hint: "Because noise precision is inverse noise variance ($\\beta = 1/\\sigma_n^2$) and scales data curvature as $\\lambda_i = \\beta \\tilde{\\lambda}_i$, how does a cleaner sensor change $\\beta$ and each ratio $\\lambda_i / (\\alpha + \\lambda_i)$ in the Evidence view?",
        check: (sim: LabM3Sim) => sim.view === "evidence" && sim.beta >= 30.0
      },
      microCheck: {
        question: "In Bayesian linear regression with weight prior $\\mathcal{N}(0, \\alpha^{-1} I)$, a teammate quadruples prior precision $\\alpha$ while holding sensor noise precision $\\beta$ fixed, claiming the tighter prior will let the data determine more effective parameters $\\gamma$. What is the flaw in their claim?",
        options: [
          "Higher $\\alpha = 1/\\sigma_w^2$ narrows the prior around zero and sits in the denominator of $\\gamma = \\sum_i \\lambda_i / (\\alpha + \\lambda_i)$, shrinking weights and lowering $\\gamma$.",
          "Higher $\\alpha$ doubles the physical sensor noise standard deviation $\\sigma_n$ immediately.",
          "Higher $\\alpha$ expands the posterior weight covariance $S_N$ without bound in every direction.",
          "Prior precision $\\alpha$ cancels out completely from $\\gamma$ whenever $\\beta > 1$."
        ],
        correctIndex: 0,
        hint: "Where does prior precision $\\alpha = 1/\\sigma_w^2$ appear inside each term $\\lambda_i / (\\alpha + \\lambda_i)$ of $\\gamma$, and what happens to that fraction when $\\alpha$ grows `4x`?",
        explanation:
          "Higher prior precision $\\alpha = 1/\\sigma_w^2$ narrows the zero-mean Gaussian prior, acting as stronger probabilistic weight decay. Because $\\alpha$ sits in the denominator of $\\lambda_i / (\\alpha + \\lambda_i)$, quadrupling $\\alpha$ lowers $\\gamma$ as the prior dominates more parameter directions."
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
          title: "Quadratic Curvature Around the Logistic Mode",
          body: "Steps 2 and 3 relied on exact Gaussian algebra because linear regression has a quadratic log-likelihood. Once we move to binary classification, logistic regression passes the linear score $a = w^\\top \\phi(x)$ through the nonlinear sigmoid $\\sigma(a)$, breaking closed-form posterior integration.\n\nThe **Laplace approximation** bridges that gap in two steps: find the posterior peak $w_{\\mathrm{MAP}}$, then compute the second-derivative curvature matrix (**Hessian** $H$) right at that peak. Treating $H$ as inverse covariance $S_N^{-1}$ wraps a local Gaussian around the mode, letting us propagate weight uncertainty $S_N$ into every query via probit moderation.",
          callout: "The `Far Gap` metric on the right panel quantifies how much probit moderation cools confidence in empty outer corners."
        }
      ],
      body: "A robotics engineer deploys a 2D logistic classifier using only the point estimate $w_{\\mathrm{MAP}}$. They argue that integrating over the Laplace weight covariance $S_N$ via probit moderation is wasted compute, claiming it cannot matter because the `0.50` decision boundary does not move.\n\nOpen the **Laplace** view to test that claim across the 2D input grid beside the purple weight ellipse $S_N$. Compare unmoderated plug-in confidence against probit-moderated confidence in the four outer corners far from both clusters, and leave uncertainty-aware probit moderation active.",
      tryPrompt: "Open the Laplace view to test whether an unchanged `0.50` boundary means plug-in MAP and probit moderation behave identically in far outer corners, leaving moderation active.",
      whyExplanation: "You just refuted the wasted-compute claim and saw why propagating weight uncertainty prevents reckless out-of-distribution confidence. Although $\\kappa(s^2) > 0$ leaves the exact `0.50` line where $\\mu_a = 0$ untouched, feature norm $\\|\\phi(x)\\|$ grows large far away from both clusters.\n\nThat expands projected logit variance $s^2 = \\phi(x)^\\top S_N \\phi(x)$. Scaling the mean logit by $\\kappa(s^2) = (1 + \\pi s^2 / 8)^{-1/2}$ keeps the sigmoid from saturating blindly, pulling distant probabilities back toward uncertain `0.50` at the tradeoff of slightly softer confidence near cluster edges.",
      takeaway: "Pairing the Laplace Hessian covariance $S_N$ with probit moderation prevents overconfident predictions far from training data.",
      visibleControls: ["view", "alpha", "showModerated"],
      visibleLayers: ["laplace-grid", "weight-ellipse"],
      focusHandles: ["handle-main"],
      goal: {
        prompt: "Open the Laplace view with probit moderation active to compare plug-in MAP overconfidence against moderated far-corner probabilities.",
        hint: "Which Simulation View displays the 2D logistic classification grid and Laplace weight ellipse $S_N$, and which toggle setting enables uncertainty damping $\\kappa(s^2)$ in the outer corners?",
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
      title: "Noise Scaling vs. High-Capacity Variance",
      question: "Suppose you double the physical sensor noise standard deviation $\\sigma_n$ from `0.15` to `0.30` while fitting polynomials to a smooth sine wave. How does the irreducible noise floor $\\sigma_n^2$ scale, and why does jumping to degree $M = 10$ make total test MSE even worse?",
      options: [
        "The irreducible floor doubles (`2x`), and jumping to $M = 10$ eliminates it by interpolating every noisy point.",
        "The irreducible floor stays constant because polynomial degree absorbs hardware noise.",
        "The irreducible floor quadruples (`4x`) as $\\sigma_n^2$, and jumping to $M = 10$ adds exploding predictive variance as each fit memorizes idiosyncratic noise draws.",
        "The irreducible floor drops to zero while squared bias turns negative at $M = 10$."
      ],
      correctIndex: 2,
      hint: "How does $\\sigma_n^2$ scale when $\\sigma_n$ doubles, and which of the three MSE bars grows when a degree-`10` curve chases random noise in each training draw?",
      explanation:
        "Doubling $\\sigma_n$ quadruples irreducible variance $\\sigma_n^2$, which no model can beat. Raising capacity to $M = 10$ reduces training error to near zero only by fitting each draw's random jitter, inflating predictive variance and driving total test MSE sharply upward."
    },
    {
      id: "q2",
      title: "Flaw in Monotonic Evidence Reasoning",
      question: "A researcher notes that every degree-`3` polynomial is a special case of a degree-`10` polynomial (with higher weights set to zero) and argues that Bayesian model evidence $p(t \\mid \\alpha, \\beta, M)$ can never decrease when moving from $M = 3$ to $M = 10$. What is the flaw in their argument?",
      options: [
        "Because degree-`10` polynomials always achieve strictly worse training MSE than degree-`3` polynomials.",
        "Because model evidence averages likelihood over the entire prior; adding unused dimensions spreads unit prior probability mass thinly over bad curves, incurring the Occam volume penalty.",
        "Because noise precision $\\beta$ is forced to zero whenever $M$ exceeds $M^*$.",
        "Because Bayesian evidence automatically deletes half the training points whenever $M > 5$."
      ],
      correctIndex: 1,
      hint: "Does Bayesian model evidence take the maximum over weight space (like training likelihood) or the average over unit prior mass, and what happens to density in the good region when extra unused dimensions are added?",
      explanation:
        "Maximum likelihood is monotonic in nested models, but marginal likelihood integrates over the prior. Spreading total probability `1` over extra unnecessary weight dimensions shrinks the prior density assigned to good cubic curves, creating MacKay's automatic Occam penalty."
    },
    {
      id: "q3",
      title: "Effective Parameter Count Under SNR Scaling",
      question: "In Bayesian linear regression with $M = 10$ basis functions, prior precision $\\alpha = 1$, and data Hessian eigenvalues $\\lambda_i = \\beta \\tilde{\\lambda}_i$, suppose three eigenvalues satisfy $\\lambda_i = 99$ while the other seven satisfy $\\lambda_i = 0.01$. Approximately what is the effective parameter count $\\gamma = \\sum_i \\lambda_i / (\\alpha + \\lambda_i)$, and what does it mean?",
      options: [
        "$\\gamma \\approx 10.0$, because every basis function always counts as one full parameter.",
        "$\\gamma \\approx 0.03$, because $\\alpha = 1$ forces all ten weights strictly to zero.",
        "$\\gamma \\approx 7.0$, because the seven small eigenvalues dominate the denominator.",
        "$\\gamma \\approx 3.04$, showing that roughly `3` directions are tightly pinned by the observations while `7` directions are held near zero by the prior."
      ],
      correctIndex: 3,
      hint: "Compute $99 / (1 + 99)$ for each of the three well-determined modes and $0.01 / (1 + 0.01)$ for each of the seven weak modes; what is their sum?",
      explanation:
        "Each well-determined mode contributes $99 / 100 = 0.99$ (`2.97` total) while each prior-dominated mode contributes $0.01 / 1.01 \\approx 0.01$ (`0.07` total), summing to $\\gamma \\approx 3.04$ data-determined parameters out of `10`."
    },
    {
      id: "q4",
      title: "Laplace Curvature and Weight Ellipse Scaling",
      question: "Two logistic regression datasets yield the exact same MAP mode $w_{\\mathrm{MAP}}$, but Dataset B has `4x` the negative log-posterior Hessian curvature ($H_B = 4 H_A$) at the peak. How do the semi-axis radii (standard deviations) of the Laplace Gaussian weight ellipse compare?",
      options: [
        "Dataset B's ellipse radii shrink by a factor of `2` ($1/\\sqrt{4}$), because $S_N = H^{-1}$ scales inversely with curvature and radii scale as $\\sqrt{S_N}$.",
        "Dataset B's ellipse radii grow `4x` larger because higher curvature widens uncertainty.",
        "Dataset B's ellipse radii shrink by a factor of `4` because radii are linear in $H^{-1}$.",
        "Both ellipses have identical radii because they share the same peak $w_{\\mathrm{MAP}}$."
      ],
      correctIndex: 0,
      hint: "If covariance is $S_N = H^{-1}$, how does covariance scale when $H$ quadruples, and how do standard-deviation ellipse radii scale with covariance?",
      explanation:
        "Under the Laplace approximation, $S_N = H^{-1}$. Quadrupling the curvature Hessian $H$ cuts posterior variance $S_N$ by `4x`, which shrinks the standard-deviation semi-axes of the purple weight ellipse by $\\sqrt{4} = 2\\times$."
    },
    {
      id: "q5",
      title: "Probit Moderation: Decision Boundary vs. Outer Confidence",
      question: "A mobile robot using Laplace Bayesian logistic regression encounters an out-of-distribution input $x$ far from both clusters where mean logit is $\\mu_a = 10$ and projected logit variance is $s^2 = 120 / \\pi$. A teammate claims probit moderation shifts the `0.50` decision boundary and pushes this point's probability to `99.99%`. What actually happens?",
      options: [
        "Probit moderation shifts the `0.50` boundary far away and keeps confidence above `99.99%`.",
        "Probit moderation flips the sign of $\\mu_a$ from $+10$ to $-10$, predicting the opposite class.",
        "Probit moderation deletes the Laplace weight covariance $S_N$ whenever $\\mu_a > 5$.",
        "The `0.50` boundary where $\\mu_a = 0$ never moves, while $\\kappa(s^2) = (1 + 15)^{-1/2} = 0.25$ damps the effective logit from `10` down to `2.5`, cooling overconfidence."
      ],
      correctIndex: 3,
      hint: "Evaluate $\\kappa(s^2) = (1 + \\pi s^2 / 8)^{-1/2}$ at $s^2 = 120/\\pi$ and check whether multiplying $\\mu_a$ by a strictly positive scalar $\\kappa(s^2) > 0$ can ever change where $\\mu_a = 0$?",
      explanation:
        "Because $\\kappa(s^2) > 0$ everywhere, $\\sigma(\\kappa(s^2)\\mu_a) = 0.50$ still occurs strictly at $\\mu_a = 0$, leaving the `0.50` boundary invariant. At $s^2 = 120/\\pi$, $\\kappa = (1 + 15)^{-1/2} = 1/4$, shrinking the logit from `10` to `2.5` (`92.4%` instead of `99.995%`) and cooling far-corner false certainty."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Polynomial Design Matrices and Conditioning of Vandermonde Systems",
      category: "systems",
      markdown:
        "Fitting a degree-$M$ polynomial $\\hat{y}(x) = \\sum_{j=0}^M w_j x^j$ solves least squares with the Vandermonde design matrix $\\Phi_{ij} = x_i^j$. As capacity $M$ climbs past `8`, adjacent monomial columns $x^j$ and $x^{j+1}$ become nearly collinear on $[0, 1]$, driving the condition number of $\\Phi^\\top \\Phi$ exponentially skyward (exceeding $10^{12}$ by $M = 12$). Practical solvers use orthogonal bases (Legendre or Chebyshev polynomials) or QR/SVD factorization plus ridge damping $\\alpha I$ to prevent catastrophic floating-point cancellation.",
      formula: "\\hat{w} = \\left(\\Phi^\\top \\Phi + \\lambda I\\right)^{-1} \\Phi^\\top t, \\quad \\Phi_{ij} = x_i^j",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Exact Algebraic Proof of the Bias-Variance-Noise Decomposition",
      category: "theory",
      markdown:
        "Let $t(x) = f(x) + \\varepsilon$ with $\\mathbb{E}[\\varepsilon] = 0$ and $\\operatorname{Var}[\\varepsilon] = \\sigma_n^2$, and let $\\bar{y}(x) = \\mathbb{E}_\\mathcal{D}[y(x;\\mathcal{D})]$ be the ensemble mean across independent noisy datasets $\\mathcal{D}$. Expanding $\\mathbb{E}_{\\mathcal{D},\\varepsilon}[(y - t)^2]$ by adding and subtracting both $f(x)$ and $\\bar{y}(x)$ makes every cross-term vanish by linearity of expectation and independence of test noise $\\varepsilon$, leaving exact squared bias plus predictive variance plus irreducible noise.",
      formula: "\\mathbb{E}_{\\mathcal{D},\\varepsilon}\\!\\left[(y(x;\\mathcal{D}) - t)^2\\right] = \\left(\\bar{y}(x) - f(x)\\right)^2 + \\mathbb{E}_\\mathcal{D}\\!\\left[(y(x;\\mathcal{D}) - \\bar{y}(x))^2\\right] + \\sigma_n^2",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Exact Log Marginal Likelihood and MacKay's Occam Factor",
      category: "theory",
      markdown:
        "For Gaussian weight prior $p(w \\mid \\alpha) = \\mathcal{N}(0, \\alpha^{-1} I)$ and Gaussian noise likelihood $p(t \\mid w, \\beta) = \\mathcal{N}(\\Phi w, \\beta^{-1} I)$, integrating out $w$ analytically yields the exact log evidence $\\ln p(t \\mid \\alpha, \\beta, M)$. Its complexity terms $\\frac{M}{2}\\ln\\alpha - \\frac{1}{2}\\ln|A|$ (where $A = \\alpha I + \\beta \\Phi^\\top \\Phi$) measure the log ratio of posterior volume to prior volume, automatically penalizing models whose extra basis functions are not justified by reduced residual error.",
      formula: "\\ln p(t \\mid \\alpha, \\beta) = \\frac{M}{2}\\ln\\alpha + \\frac{N}{2}\\ln\\beta - E(m_N) - \\frac{1}{2}\\ln|A| - \\frac{N}{2}\\ln(2\\pi)",
      citations: ["mackay1992evidence", "bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Newton-Raphson IRLS Optimization for Logistic MAP and Hessian",
      category: "systems",
      markdown:
        "Because the regularized negative log-posterior of logistic regression is strictly convex for any $\\alpha > 0$, Newton-Raphson updates converge quadratically to the unique mode $w_{\\mathrm{MAP}}$. At each step, the Hessian takes the weighted Gram form $H = \\alpha I + \\Phi^\\top R \\Phi$, where $R_{nn} = y_n(1 - y_n)$ and $y_n = \\sigma(w^\\top \\phi_n)$. Notice the unregularized pathology: if $\\alpha = 0$ on linearly separable data, $\\|w_{\\mathrm{MAP}}\\| \\to \\infty$ and $y_n(1 - y_n) \\to 0$, making the data Hessian singular unless prior precision $\\alpha I$ anchors $H$ for $S_N = H^{-1}$.",
      formula: "H = -\\nabla\\nabla \\ln p(w \\mid t) = \\alpha I + \\sum_{n=1}^N y_n(1 - y_n)\\,\\phi_n \\phi_n^\\top",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Probit-Logistic Convolution Derivation of Kappa Moderation",
      category: "theory",
      markdown:
        "To compute the Bayesian predictive probability $p(C_1 \\mid x, \\mathcal{D}) = \\int \\sigma(a)\\,\\mathcal{N}(a \\mid \\mu_a, s^2)\\,da$ where $\\mu_a = w_{\\mathrm{MAP}}^\\top \\phi(x)$ and $s^2 = \\phi(x)^\\top S_N \\phi(x)$, we approximate the logistic sigmoid $\\sigma(a)$ by the cumulative normal (probit) function $\\Phi(\\lambda a)$ with $\\lambda^2 = \\pi / 8$ matched at the origin. Because the convolution of a probit with a Gaussian is another probit in closed form, transforming back yields $\\sigma(\\kappa(s^2)\\mu_a)$ with $\\kappa(s^2) = (1 + \\pi s^2 / 8)^{-1/2}$.",
      formula: "\\int \\sigma(a)\\,\\mathcal{N}(a \\mid \\mu_a, s^2)\\,da \\approx \\sigma\\!\\left(\\kappa(s^2)\\mu_a\\right), \\quad \\kappa(s^2) = \\left(1 + \\frac{\\pi s^2}{8}\\right)^{-1/2}",
      citations: ["bishop2006prml", "mackay1992evidence"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Regularization as an Alternative Axis of the Bias-Variance Tradeoff",
      category: "architecture",
      markdown:
        "Sweeping discrete polynomial degree $M$ is only one way to navigate bias and variance. In modern deep learning and kernel regression, practitioners often keep high raw capacity $M$ and control effective complexity continuously via L2 weight decay (prior precision $\\alpha$) or early stopping. Double descent in overparameterized networks extends this picture further, yet in classical low-data physical calibration the U-shaped bias-variance curve governs generalization directly.",
      formula: "\\hat{w}_{\\text{ridge}} = \\arg\\min_w \\left\\{\\frac{1}{2}\\|t - \\Phi w\\|^2 + \\frac{\\lambda}{2}\\|w\\|^2\\right\\}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Evidence Approximation vs. K-Fold Cross-Validation Tradeoffs",
      category: "systems",
      markdown:
        "K-fold cross-validation makes minimal distributional assumptions but requires retraining $K$ times per hyperparameter grid point and scales poorly when tuning dozens of regularization knobs (such as ARD precisions in [Lab M.4](#lab=kernels-svm-duality-ard-gp)). Maximizing Bayesian log-evidence uses `100%` of the training data in a single pass and supports gradient or fixed-point optimization over many continuous hyperparameters, at the cost of assuming the model family and noise likelihood are well specified.",
      formula: "p(\\mathcal{D} \\mid \\mathcal{M}_k) = \\int p(\\mathcal{D} \\mid w, \\mathcal{M}_k)\\,p(w \\mid \\mathcal{M}_k)\\,dw",
      citations: ["mackay1992evidence", "bishop2006prml"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Why Bayesian Predictive Variance Grows Outside the Data Domain",
      category: "theory",
      markdown:
        "In Bayesian linear regression, the posterior predictive distribution at a new point $x$ is Gaussian with mean $m_N^\\top \\phi(x)$ and variance $\\sigma_N^2(x) = \\beta^{-1} + \\phi(x)^\\top S_N \\phi(x)$. The first term $\\beta^{-1} = \\sigma_n^2$ represents irreducible **aleatoric** sensor noise, while the quadratic form $\\phi(x)^\\top S_N \\phi(x)$ represents **epistemic** parameter uncertainty that expands wherever observations are sparse or polynomial features grow large.",
      formula: "\\sigma_N^2(x) = \\frac{1}{\\beta} + \\phi(x)^\\top S_N \\phi(x), \\quad S_N = \\left(\\alpha I + \\beta \\Phi^\\top \\Phi\\right)^{-1}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "MacKay Fixed-Point Updates for Empirical Bayes (Type-II ML)",
      category: "theory",
      markdown:
        "Setting the derivatives of log-evidence $\\ln p(t \\mid \\alpha, \\beta)$ with respect to $\\alpha$ and $\\beta$ to zero yields MacKay's elegant fixed-point equations: $\\alpha_{\\text{new}} = \\gamma / \\|m_N\\|^2$ and $1 / \\beta_{\\text{new}} = \\|t - \\Phi m_N\\|^2 / (N - \\gamma)$. Notice how $\\gamma$ replaces the raw parameter count $M$ inside the unbiased noise variance denominator $(N - \\gamma)$, automatically correcting for the degrees of freedom absorbed by the prior.",
      formula: "\\alpha = \\frac{\\gamma}{m_N^\\top m_N}, \\quad \\frac{1}{\\beta} = \\frac{1}{N - \\gamma}\\sum_{n=1}^N \\left(t_n - m_N^\\top \\phi(x_n)\\right)^2",
      citations: ["mackay1992evidence", "bishop2006prml"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Eigenvalue Spectrum Sensitivity of Gamma Under Sensor Upgrades",
      category: "systems",
      markdown:
        "Let $\\tilde{\\lambda}_i$ be the eigenvalues of the unscaled feature Gram matrix $\\Phi^\\top \\Phi$, so the data precision eigenvalues are $\\lambda_i = \\beta \\tilde{\\lambda}_i$. Each mode's contribution to $\\gamma$ is $\\beta \\tilde{\\lambda}_i / (\\alpha + \\beta \\tilde{\\lambda}_i) = \\tilde{\\lambda}_i / (\\alpha / \\beta + \\tilde{\\lambda}_i)$, showing that effective complexity depends solely on the signal-to-noise regularization ratio $\\alpha / \\beta = \\sigma_n^2 / \\sigma_w^2$. Upgrading to a lower-noise sensor lowers $\\alpha / \\beta$ and unlocks finer modes.",
      formula: "\\gamma = \\sum_{i=1}^M \\frac{\\beta \\tilde{\\lambda}_i}{\\alpha + \\beta \\tilde{\\lambda}_i} = \\sum_{i=1}^M \\frac{\\tilde{\\lambda}_i}{(\\alpha / \\beta) + \\tilde{\\lambda}_i}",
      citations: ["mackay1992evidence", "tancik2020fourier"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "When the Laplace Gaussian Approximation Succeeds or Breaks Down",
      category: "theory",
      markdown:
        "Laplace approximation is locally exact around unimodal, log-concave posteriors such as Bayesian logistic regression and converges asymptotically to the true posterior as sample size $N \\to \\infty$ (Bernstein-von Mises theorem). However, because it inspects only local curvature at one peak $w_{\\mathrm{MAP}}$, it misses skewness, heavy tails, and multiple separated modes in deep neural networks, motivating variational inference, EP, and MCMC in [Lab M.10](#lab=variational-inference-ep-sparse-gp).",
      formula: "q_{\\text{Laplace}}(w) = \\mathcal{N}\\!\\left(w \\mid w_{\\mathrm{MAP}},\\; H^{-1}\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Decision Boundary Invariance vs. Iso-Probability Contour Spreading",
      category: "architecture",
      markdown:
        "Notice a subtle geometric property of probit moderation: because $\\kappa(s^2) > 0$ everywhere, the exact `0.50` decision boundary where $\\mu_a = w_{\\mathrm{MAP}}^\\top \\phi(x) = 0$ does not move at all! What changes dramatically are the confidence contours ($p = 0.7, 0.9, 0.99$), which fan outward into wide uncertainty wedges away from the data. When paired with an asymmetric Bayes reject cost $\\lambda$ from [Lab M.1](#lab=bayes-decision-kl-divergence), that spreading causes the robot to safely abstain on out-of-distribution inputs.",
      formula: "\\sigma\\!\\left(\\kappa(s^2)\\mu_a\\right) = \\frac{1}{2} \\iff \\mu_a = w_{\\mathrm{MAP}}^\\top \\phi(x) = 0",
      citations: ["bishop2006prml", "angelopoulos2021"]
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
