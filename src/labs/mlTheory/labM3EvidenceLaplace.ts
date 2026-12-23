import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame
} from "../../components/canvasPrimitives";
import type {
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect,
  DragHandle
} from "../../types/lab";
import {
  computeBiasVariance,
  computeBayesianLinearRegression,
  computeLaplaceLogistic,
  type EvidenceLaplaceParams,
  type BiasVarianceResult,
  type BayesianLinearRegressionResult,
  type LaplaceLogisticResult,
  type Vec2
} from "../../sim/mlTheoryCore";

export interface LabM3Sim {
  view: "bv" | "evidence" | "laplace";
  capacityM: number;
  noiseStd: number;
  alpha: number;
  beta: number;
  showModerated: boolean;
  animTime: number;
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
  controlsSummary: "Explore ensemble bias-variance decomposition, Bayesian linear regression evidence peaks for M*, and Laplace probit moderation on logistic classification.",
  landmarkPapers: ["bishop2006prml", "mackay1992evidence"],

  defaultParams: {
    view: "bv",
    capacityM: 4,
    noiseStd: 0.2,
    alpha: 0.1,
    beta: 25.0,
    showModerated: true
  },

  initSim: (params: LabParams): LabM3Sim => ({
    view: (params.view as any) || "bv",
    capacityM: Number(params.capacityM ?? 4),
    noiseStd: Number(params.noiseStd ?? 0.2),
    alpha: Number(params.alpha ?? 0.1),
    beta: Number(params.beta ?? 25.0),
    showModerated: Boolean(params.showModerated ?? true),
    animTime: 0
  }),

  stepSim: (sim: LabM3Sim, dt: number, params: LabParams) => {
    sim.view = (params.view as any) || sim.view;
    sim.capacityM = Number(params.capacityM ?? sim.capacityM);
    sim.noiseStd = Number(params.noiseStd ?? sim.noiseStd);
    sim.alpha = Number(params.alpha ?? sim.alpha);
    sim.beta = Number(params.beta ?? sim.beta);
    sim.showModerated = Boolean(params.showModerated ?? sim.showModerated);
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
      description: "Bayesian model evidence balancing data fit against Occam complexity penalty at optimal M.",
      params: { view: "evidence", capacityM: 3, alpha: 0.1, beta: 25.0 }
    },
    {
      id: "laplace-probit",
      label: "Laplace Probit Moderation",
      description: "Bishop Eq. 4.153 probit moderation smoothing logistic plugin confidence far from data.",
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
      label: "Noise Std sigma_n",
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
      label: "Prior Precision alpha",
      min: 0.01,
      max: 2.0,
      step: 0.02,
      visibleWhen: (p: LabParams) => p.view === "evidence"
    },
    {
      kind: "slider",
      key: "beta",
      label: "Noise Precision beta",
      min: 4.0,
      max: 50.0,
      step: 2.0,
      visibleWhen: (p: LabParams) => p.view === "evidence"
    },
    {
      kind: "slider",
      key: "alpha",
      label: "Prior Precision alpha",
      min: 0.05,
      max: 4.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "laplace"
    },
    {
      kind: "toggle",
      key: "showModerated",
      label: "Probit Moderation pLap",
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
      body: "When fitting noisy observational data with polynomial models, choosing model complexity is critical. Too simple leads to high bias and systematic underfitting; too complex leads to wild oscillations and extreme variance. Understanding this tradeoff is fundamental to all machine learning architecture design.",
      callout: "Right now on screen, you see noisy sinusoidal training observations alongside the ensemble mean prediction curve.",
      presetPatch: { view: "bv", capacityM: 2, noiseStd: 0.25 }
    },
    {
      id: "intro-2",
      kicker: "Error Decomposition",
      title: "2. Bias, Variance & Noise",
      body: "Expected squared generalisation error decomposes exactly into three distinct terms: Bias squared, Variance, and irreducible Noise floor.",
      callout: "Observe the stacked bar chart on the right showing the exact contributions of bias squared and variance.",
      presetPatch: { view: "bv", capacityM: 3, noiseStd: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bayesian Evidence",
      title: "3. Bayesian Model Evidence & Occam's Razor",
      body: "Rather than relying on cross-validation, Bayesian evidence evaluates the marginal likelihood of data given a model. The Occam factor automatically penalizes overly complex models without requiring held-out validation sets.",
      callout: "Switching to the evidence view reveals how marginal likelihood peaks at an optimal capacity M*.",
      presetPatch: { view: "evidence", capacityM: 3, alpha: 0.1, beta: 25.0 }
    },
    {
      id: "intro-4",
      kicker: "Laplace Approximation",
      title: "4. Laplace Approximation for Non-Gaussian Posteriors",
      body: "When posteriors are analytically intractable, such as in logistic regression, the Laplace approximation fits a Gaussian around the maximum a posteriori estimate using the Hessian matrix of second derivatives.",
      callout: "The Laplace view displays 2D probability contours and weight posterior covariance ellipses.",
      presetPatch: { view: "laplace", alpha: 0.5, showModerated: true }
    },
    {
      id: "intro-5",
      kicker: "Probit Moderation",
      title: "5. Probit Moderation & Predictive Certainty",
      body: "In logistic classification, plugging in the MAP weight vector overconfidently pushes decision probabilities to zero or one far from data. Bishop Eq. 4.153 derives the probit moderation factor which pulls predictive probabilities back toward 0.5 under high epistemic uncertainty.",
      callout: "Toggle between unmoderated plugin and probit-moderated prediction probability contours.",
      presetPatch: { view: "laplace", alpha: 2.0, showModerated: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Decomposing Bias and Variance",
      body: "Adjust polynomial capacity M from 1 to 12. Notice how M=1 yields high bias squared while M=10 produces near-zero bias but massive variance across datasets. The optimal MSE occurs at intermediate capacity M=3.",
      tryPrompt: "Increase polynomial capacity M from 1 to 10 and observe how variance surges while bias squared drops.",
      whyExplanation: "Flexible models can fit arbitrary noise patterns, trading systematic underfitting errors for high sample sensitivity.",
      takeaway: "Total generalisation error is minimised where the sum of squared bias and variance reaches its inflection point.",
      visibleControls: ["view", "capacityM", "noiseStd"],
      visibleLayers: ["bv-curves", "bv-bars"],
      focusHandles: ["handle-bv"],
      goal: {
        prompt: "Set capacity M to 3 and noise std to 0.2 to achieve balanced bias and variance.",
        check: (sim: LabM3Sim) => sim.capacityM === 3 && sim.view === "bv"
      },
      formalization: {
        label: "Bias-Variance Decomposition",
        formula: "E[(y - \\hat{y})^2] = (E[\\hat{y}] - y)^2 + E[(\\hat{y} - E[\\hat{y}])^2] + \\sigma^2",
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
          title: "From Empirical Risk to Model Evidence",
          body: "While cross-validation evaluates test error empirically, Bayesian evidence computes the marginal probability of the training dataset integrated over all parameter values.",
          callout: "Review [Lab M.2](#lab=gaussian-precision-exponential-family) for precision hyperparameter updates."
        }
      ],
      body: "Switch to the evidence view. Notice how evidence curve rises with capacity M until hitting an optimal peak M*, after which complexity penalties outweigh data fit gains. The effective parameter count gamma reflects degrees of freedom actually constrained by data.",
      tryPrompt: "Switch to evidence view and observe how evidence peaks at M* while gamma tracks effective parameter constraints.",
      whyExplanation: "Bayesian integration automatically penalizes redundant parameters that do not improve marginal likelihood.",
      takeaway: "Model evidence implements automatic Occam's razor penalising unwarranted parameter dimensionality.",
      visibleControls: ["view", "capacityM", "alpha", "beta"],
      visibleLayers: ["evidence-curve", "fit-band"],
      focusHandles: ["handle-evidence"],
      goal: {
        prompt: "Switch to the evidence view and observe the marginal likelihood peak at M*.",
        check: (sim: LabM3Sim) => sim.view === "evidence"
      },
      formalization: {
        label: "MacKay Evidence Approximation",
        formula: "p(t | \\alpha, \\beta, M) \\approx p(t | w_{MAP}) \\cdot \\frac{(2\\pi)^{M/2} |H|^{-1/2}}{(2\\pi)^{N/2} \\alpha^{-M/2}}",
        citations: ["mackay1992evidence", "bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Hyperparameter Tuning with alpha and beta",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Hyperparameters",
          title: "Optimizing Precision Hyperparameters",
          body: "Maximising evidence with respect to prior precision alpha and noise precision beta yields self-consistent re-estimation equations without manual validation sweeps.",
          callout: "Compare with [Lab 0.6](#lab=spectral-bias-fourier-features) for spectral frequency regularization."
        }
      ],
      body: "Adjust alpha and beta in the evidence view. Notice how shifting noise precision beta rescales predictive uncertainty bands and alters the marginal likelihood peak location.",
      tryPrompt: "Adjust prior precision alpha and noise precision beta to see how evidence curves shift.",
      whyExplanation: "Hyperparameter optimization via evidence maximization balances prior regularization strength against observational noise.",
      takeaway: "Evidence maximization provides rigorous objective functions for tuning continuous hyperparameters.",
      visibleControls: ["view", "alpha", "beta"],
      visibleLayers: ["evidence-curve"],
      focusHandles: ["handle-beta"],
      goal: {
        prompt: "Adjust noise precision beta above 30 in the evidence view.",
        check: (sim: LabM3Sim) => sim.view === "evidence" && sim.beta >= 30.0
      },
      microCheck: {
        question: "What does increasing prior precision alpha do to model weights?",
        options: [
          "It forces weights closer to zero, penalizing large magnitudes.",
          "It increases noise variance sigma_n.",
          "It expands posterior covariance S_N.",
          "It maximizes marginal likelihood without penalty."
        ],
        correctIndex: 0,
        hint: "Higher alpha corresponds to a tighter zero-mean Gaussian prior on weights.",
        explanation: "Prior precision alpha penalizes large weight magnitudes, acting as a probabilistic weight decay regularizer."
      },
      formalization: {
        label: "Effective Parameter Count gamma",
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
          body: "Non-Gaussian likelihoods like logistic regression prevent analytical integration. The Laplace approximation builds a Gaussian centered at the MAP weight vector using the Hessian matrix.",
          callout: "Examine posterior covariance ellipse S_N and probit moderation."
        }
      ],
      body: "Switch to the Laplace view. Toggle between unmoderated and probit-moderated prediction contours. Notice how probit moderation expands uncertainty far from training data, preventing overconfident classifier predictions.",
      tryPrompt: "Switch to Laplace view, toggle probit moderation, and observe the uncertainty gap readout.",
      whyExplanation: "Integrating over weight uncertainty dampens logistic sigmoids in regions devoid of training observations.",
      takeaway: "Laplace approximation with probit moderation yields robust uncertainty estimates in non-Gaussian models.",
      visibleControls: ["view", "alpha", "showModerated"],
      visibleLayers: ["laplace-grid", "weight-ellipse"],
      focusHandles: ["handle-laplace"],
      goal: {
        prompt: "Enable probit moderation in the Laplace view.",
        check: (sim: LabM3Sim) => sim.view === "laplace" && sim.showModerated
      },
      formalization: {
        label: "Bishop Probit Moderation",
        formula: "\\sigma(\\kappa(s^2) \\mu_a), \\quad \\kappa(s^2) = \\left(1 + \\frac{\\pi s^2}{8}\\right)^{-1/2}",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Bias-Variance Decomposition",
      question: "In the expected squared error decomposition, what happens to variance as model capacity M increases?",
      options: [
        "Variance decreases monotonically to zero.",
        "Variance remains constant regardless of capacity.",
        "Variance increases as flexible models become highly sensitive to training data noise.",
        "Variance peaks at M=1 and drops to zero for high M."
      ],
      correctIndex: 2,
      hint: "Think about how high-degree polynomials fluctuate wildly when fit to different noisy datasets.",
      explanation: "Flexible high-capacity models fit idiosyncratic noise samples in each dataset, causing high variance across different training draws."
    },
    {
      id: "q2",
      title: "MacKay Evidence Peak",
      question: "Why does the Bayesian model evidence curve exhibit a distinct peak at an intermediate capacity M*?",
      options: [
        "Because evidence balances data fit against the Occam factor penalty for unwarranted parameter dimensionality.",
        "Because training error always increases with capacity.",
        "Because noise precision beta drops to zero at M*.",
        "Because cross-validation accuracy is constrained by dataset size."
      ],
      correctIndex: 0,
      hint: "Consider Occam's razor: simpler models are more probable a priori, but complex models fit data better.",
      explanation: "MacKay evidence incorporates an Occam factor penalizing parameter volume; capacity too low underfits data, while capacity too high incurs severe complexity volume penalties."
    },
    {
      id: "q3",
      title: "Effective Parameter Count gamma",
      question: "What does the effective parameter count gamma measure in Bayesian linear regression?",
      options: [
        "The total number of basis functions M specified in code.",
        "The signal-to-noise ratio sigma_n over alpha.",
        "The log determinant of the Hessian matrix.",
        "The number of parameters actually constrained by the data rather than prior bounds."
      ],
      correctIndex: 3,
      hint: "Examine the eigenvalue ratio lambda_i / (alpha + lambda_i).",
      explanation: "Each eigenvalue contribution lambda_i / (alpha + lambda_i) measures how strongly that parameter is determined by data relative to the prior."
    },
    {
      id: "q4",
      title: "Laplace Approximation Hessian",
      question: "In the Laplace approximation, what role does the Hessian matrix evaluated at the MAP weights play?",
      options: [
        "It defines the inverse covariance (precision) matrix of the Gaussian posterior over weights.",
        "It determines the prior precision alpha.",
        "It computes the exact marginal likelihood without quadrature.",
        "It measures the irreducible noise variance sigma_n."
      ],
      correctIndex: 0,
      hint: "Remember second-order Taylor expansion of log posterior around the mode.",
      explanation: "The negative Hessian of the log posterior evaluated at w_MAP serves as the precision matrix S_N^{-1} for the Laplace Gaussian posterior."
    },
    {
      id: "q5",
      title: "Probit Moderation in Logistic Regression",
      question: "Why does Bishop Eq. 4.153 probit moderation pull logistic classification probabilities toward 0.5 far from data?",
      options: [
        "To enforce weight decay regularization.",
        "To correct for biased class priors pi_1.",
        "To eliminate the irreducible noise floor.",
        "To account for epistemic weight uncertainty by dampening the effective input activation."
      ],
      correctIndex: 3,
      hint: "Consider what happens to predictive certainty when weight variance s^2 is large.",
      explanation: "Weight uncertainty s^2 scales down the input activation via kappa(s^2), softening overconfident predictions in regions where data is sparse."
    }
  ],

  diveDeeper: [
    {
      id: "dive-bv",
      title: "Exact Bias-Variance Proof for Squared Error",
      category: "theory",
      markdown: "Starting from expected squared error over datasets D: E_D[(y(x;D) - t(x))^2], where t(x) = f(x) + epsilon with E[epsilon]=0 and Var[epsilon]=sigma^2. Adding and subtracting expected prediction E_D[y(x;D)] yields:\n\nE_D[(y - t)^2] = E_D[(y - E[y] + E[y] - f - epsilon)^2]\n= (E[y] - f)^2 + E_D[(y - E[y])^2] + E[epsilon^2]\n\nThis cleanly separates into Bias^2, Variance, and Irreducible Noise.",
      formula: "E[(y - t)^2] = (E[y] - f)^2 + E[(y - E[y])^2] + \\sigma^2",
      citations: ["bishop2006prml"]
    },
    {
      id: "dive-mac",
      title: "MacKay Occam Factor & Eigen-spectrum gamma",
      category: "theory",
      markdown: "MacKay's evidence framework approximates marginal likelihood by integrating over parameter space using a Gaussian Laplace approximation around w_MAP. The Occam factor [alpha / (2 pi)]^(M/2) |H|^-1/2 measures the ratio of posterior volume to prior volume accessible to parameters.",
      formula: "p(t|M) \\approx p(t|w_{MAP}) p(w_{MAP}) (2\\pi)^{M/2} |H|^{-1/2}",
      citations: ["mackay1992evidence", "bishop2006prml"]
    },
    {
      id: "dive-probit",
      title: "Probit Moderation Derivation kappa(s^2)",
      category: "theory",
      markdown: "For logistic regression, the marginal predictive distribution requires integrating sigmoid(w^T phi) over posterior Gaussian N(w | w_MAP, S_N). Approximating the integral via probit convolution replaces sigmoid(mu_a) with sigmoid(kappa(s^2) mu_a) where s^2 = phi^T S_N phi.",
      formula: "\\int \\sigma(w^T \\phi) N(w | \\mu_w, S_N) dw \\approx \\sigma(\\kappa(s^2) \\mu_w^T \\phi)",
      citations: ["bishop2006prml"]
    }
  ],

  getHud: (sim: LabM3Sim, params: LabParams) => {
    if (sim.view === "bv") {
      const bv = computeBiasVariance({ capacityM: sim.capacityM, noiseStd: sim.noiseStd });
      return [
        { label: "Capacity M", value: `${sim.capacityM}`, tone: "blue" },
        { label: "Bias^2", value: bv.bias2.toFixed(3), tone: "orange" },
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
    return [
      { id: "handle-main", x: safe.cx, y: safe.cy, radius: 12, label: "M.3 Stage" }
    ];
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM3Sim) => {
    if (handleId !== "handle-main") return;
    if (sim.view === "laplace") {
      const nextAlpha = clamp(sim.alpha + ctx.dx * 0.01, 0.05, 4.0);
      sim.alpha = nextAlpha;
    } else {
      const nextM = clamp(Math.round(sim.capacityM + ctx.dx * 0.05), 1, sim.view === "bv" ? 12 : 10);
      sim.capacityM = nextM;
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM3Sim>) => {
    const sim = state.sim;
    const split = computeResponsiveTwoPanels(safe, true, true, {
      pad: 6,
      gap: 10,
      leftFrac: 0.52,
      topFrac: 0.52,
      minSideBySideW: 460
    });

    const leftFrame = split.left;
    const rightFrame = split.right;

    const left = drawPanelFrame(
      ctx,
      leftFrame.x,
      leftFrame.y,
      leftFrame.w,
      leftFrame.h,
      sim.view === "bv" ? "Bias-Variance Decomposition" : sim.view === "evidence" ? "Bayesian Regression & Evidence Curve" : "Laplace Probit Moderation Contours"
    );

    const right = drawPanelFrame(
      ctx,
      rightFrame.x,
      rightFrame.y,
      rightFrame.w,
      rightFrame.h,
      sim.view === "bv" ? "Error Decomposition Bar Chart" : sim.view === "evidence" ? "Occam Peak M* & Gamma" : "Weight Posterior Covariance S_N"
    );

    if (sim.view === "bv") {
      const bv = computeBiasVariance({ capacityM: sim.capacityM, noiseStd: sim.noiseStd });

      // Left Panel: True sin curve + individual fitted curves + mean pred
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const pLeft = { x: left.x + 30, y: left.y + 30, w: left.w - 60, h: left.h - 60 };
      // Axis grid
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

      // True sin(2 pi x) curve
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const t = i / 100;
        const xVal = -1 + t * 2;
        const yVal = Math.sin(2 * Math.PI * xVal);
        const px = pLeft.x + t * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - (yVal / 2) * (pLeft.h / 2);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Individual dataset fits (translucent blue/coral)
      bv.individualCurves.slice(0, 15).forEach((curve, idx) => {
        ctx.strokeStyle = idx % 2 === 0 ? "rgba(59, 130, 246, 0.25)" : "rgba(239, 68, 68, 0.25)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        curve.forEach((yVal, i) => {
          const t = i / (curve.length - 1);
          const px = pLeft.x + t * pLeft.w;
          const py = pLeft.y + pLeft.h / 2 - (yVal / 2) * (pLeft.h / 2);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });

      // Mean prediction curve (bold amber)
      ctx.strokeStyle = PALETTE.amber;
      ctx.lineWidth = 3;
      ctx.beginPath();
      bv.meanPred.forEach((yVal, i) => {
        const t = i / (bv.meanPred.length - 1);
        const px = pLeft.x + t * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - (yVal / 2) * (pLeft.h / 2);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      ctx.restore();

      // Right Panel: Stacked Error Bar Chart (Bias^2, Variance, Noise Floor, Total MSE)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const pRight = { x: right.x + 30, y: right.y + 30, w: right.w - 60, h: right.h - 60 };
      const barW = pRight.w / 5;
      const maxVal = Math.max(0.8, bv.totalMse * 1.2);

      const drawBar = (xCenter: number, val: number, color: string, label: string) => {
        const barH = (val / maxVal) * pRight.h;
        const bx = xCenter - barW / 2;
        const by = pRight.y + pRight.h - barH;
        ctx.fillStyle = color;
        ctx.fillRect(bx, by, barW, barH);
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, barW, barH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(label, xCenter, pRight.y + pRight.h + 18);
        ctx.fillText(val.toFixed(3), xCenter, by - 6);
      };

      drawBar(pRight.x + pRight.w * 0.15, bv.bias2, PALETTE.orange, "Bias^2");
      drawBar(pRight.x + pRight.w * 0.40, bv.variance, PALETTE.purple, "Variance");
      drawBar(pRight.x + pRight.w * 0.65, bv.noiseFloor, PALETTE.blue, "Noise");
      drawBar(pRight.x + pRight.w * 0.90, bv.totalMse, PALETTE.green, "Total MSE");

      ctx.restore();

    } else if (sim.view === "evidence") {
      const blr = computeBayesianLinearRegression({ capacityM: sim.capacityM, alpha: sim.alpha, beta: sim.beta });

      // Left Panel: Bayesian Linear Regression fit + uncertainty band
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const pLeft = { x: left.x + 30, y: left.y + 30, w: left.w - 60, h: left.h - 60 };

      // True curve
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const t = i / 100;
        const xVal = -1 + t * 2;
        const yVal = Math.sin(2 * Math.PI * xVal);
        const px = pLeft.x + t * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - (yVal / 2.5) * (pLeft.h / 2);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Uncertainty band (+- 2 std)
      ctx.fillStyle = "rgba(59, 130, 246, 0.15)";
      ctx.beginPath();
      blr.predictiveMean.forEach((mu, i) => {
        const t = i / (blr.predictiveMean.length - 1);
        const std = blr.predictiveStd[i];
        const px = pLeft.x + t * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - ((mu + 2 * std) / 2.5) * (pLeft.h / 2);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      for (let i = blr.predictiveMean.length - 1; i >= 0; i--) {
        const t = i / (blr.predictiveMean.length - 1);
        const std = blr.predictiveStd[i];
        const px = pLeft.x + t * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - ((blr.predictiveMean[i] - 2 * std) / 2.5) * (pLeft.h / 2);
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();

      // Predictive mean
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      blr.predictiveMean.forEach((mu, i) => {
        const t = i / (blr.predictiveMean.length - 1);
        const px = pLeft.x + t * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - (mu / 2.5) * (pLeft.h / 2);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Train points
      blr.xTrain.forEach((xt, idx) => {
        const tt = blr.tTrain[idx];
        const px = pLeft.x + ((xt + 1) / 2) * pLeft.w;
        const py = pLeft.y + pLeft.h / 2 - (tt / 2.5) * (pLeft.h / 2);
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      ctx.restore();

      // Right Panel: Evidence vs M curve highlighting M*
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const pRight = { x: right.x + 30, y: right.y + 30, w: right.w - 60, h: right.h - 60 };
      const evs = blr.evidenceVsM;
      const minEv = Math.min(...evs.map((e) => e.evidence));
      const maxEv = Math.max(...evs.map((e) => e.evidence));
      const evSpan = Math.max(10, maxEv - minEv);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 1; i <= 10; i++) {
        const px = pRight.x + ((i - 1) / 9) * pRight.w;
        ctx.beginPath();
        ctx.moveTo(px, pRight.y);
        ctx.lineTo(px, pRight.y + pRight.h);
        ctx.stroke();
      }

      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      evs.forEach((ev, idx) => {
        const px = pRight.x + (idx / (evs.length - 1)) * pRight.w;
        const normEv = (ev.evidence - minEv) / evSpan;
        const py = pRight.y + pRight.h - normEv * pRight.h;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Highlight current M and peak M*
      evs.forEach((ev, idx) => {
        const px = pRight.x + (idx / (evs.length - 1)) * pRight.w;
        const normEv = (ev.evidence - minEv) / evSpan;
        const py = pRight.y + pRight.h - normEv * pRight.h;

        ctx.fillStyle = ev.m === sim.capacityM ? PALETTE.blue : PALETTE.sub;
        ctx.beginPath();
        ctx.arc(px, py, ev.m === sim.capacityM ? 7 : 4, 0, 2 * Math.PI);
        ctx.fill();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "10px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`M${ev.m}`, px, pRight.y + pRight.h + 16);
      });

      ctx.restore();

    } else {
      const lap = computeLaplaceLogistic({ alpha: sim.alpha });

      // Left Panel: Logistic Decision Grid & Probit Moderation Contours
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const pLeft = { x: left.x + 30, y: left.y + 30, w: left.w - 60, h: left.h - 60 };
      const gridRes = 21;
      const cellW = pLeft.w / (gridRes - 1);
      const cellH = pLeft.h / (gridRes - 1);

      lap.grid.forEach((pt) => {
        const px = pLeft.x + ((pt.x + 3) / 6) * pLeft.w;
        const py = pLeft.y + pLeft.h - ((pt.y + 3) / 6) * pLeft.h;
        const pVal = sim.showModerated ? pt.pLap : pt.pPlug;
        const r = Math.round(255 * (1 - pVal));
        const g = 100;
        const b = Math.round(255 * pVal);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.35)`;
        ctx.fillRect(px - cellW / 2, py - cellH / 2, cellW + 1, cellH + 1);
      });

      // Dataset scatter
      lap.dataset.forEach((d) => {
        const px = pLeft.x + ((d.x[0] + 3) / 6) * pLeft.w;
        const py = pLeft.y + pLeft.h - ((d.x[1] + 3) / 6) * pLeft.h;
        ctx.fillStyle = d.y === 1 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, 6, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });

      ctx.restore();

      // Right Panel: 2D Weight Covariance Ellipse S_N & Readouts
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const pRight = { x: right.x + 30, y: right.y + 30, w: right.w - 60, h: right.h - 60 };

      // Center crosshair for MAP weights (w1, w2)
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

      // Weight Ellipse S_N
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.5;
      ctx.fillStyle = "rgba(147, 51, 234, 0.1)";
      ctx.beginPath();
      lap.weightEllipse.forEach((we, idx) => {
        const px = mapX + we[0] * 40;
        const py = mapY - we[1] * 40;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // MAP center point
      ctx.fillStyle = PALETTE.purple;
      ctx.beginPath();
      ctx.arc(mapX, mapY, 6, 0, 2 * Math.PI);
      ctx.fill();

      // Readouts
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "12px sans-serif";
      ctx.fillText(`Min Eigenvalue: ${lap.minEigenvalue.toFixed(3)}`, pRight.x, pRight.y + 15);
      ctx.fillText(`Far Moderation Gap: ${lap.farModerationGap.toFixed(3)}`, pRight.x, pRight.y + 35);
      ctx.fillText(`Avg Uncertainty Gap: ${lap.uncertaintyGapAvg.toFixed(3)}`, pRight.x, pRight.y + 55);

      ctx.restore();
    }
  },

  Inspector: ({ sim, params, setParam }: LabInspectorProps<LabM3Sim>) => {
    return React.createElement(
      "div",
      { style: { padding: "12px", background: PALETTE.soft, borderRadius: "8px", fontSize: "13px" } },
      React.createElement("div", { style: { fontWeight: "bold", marginBottom: "8px", color: PALETTE.ink } }, "Lab M.3 Quick Inspector"),
      React.createElement("div", { style: { color: PALETTE.sub, marginBottom: "6px" } }, `Current View: ${sim.view.toUpperCase()}`),
      React.createElement("div", { style: { display: "flex", gap: "6px", marginTop: "8px" } },
        React.createElement("button", {
          onClick: () => setParam("view", "bv"),
          style: { flex: 1, padding: "6px", background: sim.view === "bv" ? PALETTE.blue : PALETTE.white, color: sim.view === "bv" ? "#fff" : PALETTE.ink, border: `1px solid ${PALETTE.line}`, borderRadius: "4px", cursor: "pointer" }
        }, "Bias-Var"),
        React.createElement("button", {
          onClick: () => setParam("view", "evidence"),
          style: { flex: 1, padding: "6px", background: sim.view === "evidence" ? PALETTE.blue : PALETTE.white, color: sim.view === "evidence" ? "#fff" : PALETTE.ink, border: `1px solid ${PALETTE.line}`, borderRadius: "4px", cursor: "pointer" }
        }, "Evidence"),
        React.createElement("button", {
          onClick: () => setParam("view", "laplace"),
          style: { flex: 1, padding: "6px", background: sim.view === "laplace" ? PALETTE.blue : PALETTE.white, color: sim.view === "laplace" ? "#fff" : PALETTE.ink, border: `1px solid ${PALETTE.line}`, borderRadius: "4px", cursor: "pointer" }
        }, "Laplace")
      )
    );
  }
};
