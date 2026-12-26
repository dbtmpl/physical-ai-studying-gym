import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame
} from "../../components/canvasPrimitives";
import {
  computeMdnInverse,
  computeBnnVsEnsembleOod
} from "../../sim/mlTheoryPartB";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export interface LabM7Sim {
  view: "mdn" | "ood";
  numComponents: 1 | 3;
  noise: number;
  ensembleSize: number;
  klWeight: number;
  animTime: number;
}

function getPanelPad(box: { w: number; h: number }): number {
  if (box.h < 148) return box.h < 120 ? 6 : 8;
  if (box.w < 460) return 10;
  return 12;
}

interface M7HandleLayout {
  handle: DragHandle;
  trackX0: number;
  trackX1: number;
  trackY: number;
  trackSpan: number;
}

function getM7HandleLayout(
  panelBox: { x: number; y: number; w: number; h: number },
  sim: LabM7Sim
): M7HandleLayout {
  const pad = getPanelPad(panelBox);
  const isCompact = panelBox.h < 165;
  const r = isCompact ? 7 : 10;
  const innerBottom = panelBox.y + panelBox.h - pad;
  const handleY = innerBottom - r - 2;
  const cx = panelBox.x + panelBox.w * 0.5;
  const trackHalfW = Math.min(84, Math.max(36, (panelBox.w - pad * 2) * 0.3));
  const trackX0 = cx - trackHalfW;
  const trackX1 = cx + trackHalfW;
  const trackSpan = Math.max(20, trackX1 - trackX0);

  if (sim.view === "mdn") {
    const t = clamp((sim.noise - 0.02) / (0.12 - 0.02), 0, 1);
    return {
      handle: {
        id: "noiseHandle",
        x: trackX0 + t * trackSpan,
        y: handleY,
        radius: r,
        label: `Noise ${sim.noise.toFixed(2)}`
      },
      trackX0,
      trackX1,
      trackY: handleY,
      trackSpan
    };
  }

  const t = clamp((sim.ensembleSize - 1) / (8 - 1), 0, 1);
  return {
    handle: {
      id: "ensembleHandle",
      x: trackX0 + t * trackSpan,
      y: handleY,
      radius: r,
      label: `Ensemble M=${sim.ensembleSize}`
    },
    trackX0,
    trackX1,
    trackY: handleY,
    trackSpan
  };
}

export const labM7MdnBnnEnsembles: LabDefinition<LabM7Sim> = {
  slug: "mdn-bnn-bayes-by-backprop-ensembles",
  code: "M.7",
  pillarId: "ml_theory",
  title: "Mixture Density Networks, Deep Ensembles & Bayesian Neural Networks",
  shortTitle: "MDNs & BNNs",
  subtitle: "Resolving ambiguous inverse problems with Mixture Density Networks, and separating aleatoric from epistemic uncertainty with Deep Ensembles and Bayes-by-Backprop.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "bnn-mdn",
  controlsSummary: "Compare unimodal MSE collapse against 3-component Mixture Density Networks on inverse S-curves, and analyze ensemble epistemic uncertainty versus BNN KL regularization.",
  landmarkPapers: ["bishop2006prml", "lippe2025uvadlc"],

  defaultParams: {
    view: "mdn",
    numComponents: 1,
    noise: 0.05,
    ensembleSize: 5,
    klWeight: 0.1
  },

  initSim: (params: LabParams): LabM7Sim => ({
    view: params.view === "ood" ? "ood" : "mdn",
    numComponents: Number(params.numComponents ?? 3) === 1 ? 1 : 3,
    noise: clamp(Number(params.noise ?? 0.05), 0.02, 0.12),
    ensembleSize: clamp(Math.round(Number(params.ensembleSize ?? 5)), 1, 8),
    klWeight: clamp(Number(params.klWeight ?? 0.1), 0.02, 0.5),
    animTime: 0
  }),

  stepSim: (sim: LabM7Sim, dt: number, params: LabParams) => {
    sim.view = params.view === "ood" ? "ood" : "mdn";
    sim.numComponents = Number(params.numComponents ?? sim.numComponents) === 1 ? 1 : 3;
    sim.noise = clamp(Number(params.noise ?? sim.noise), 0.02, 0.12);
    sim.ensembleSize = clamp(Math.round(Number(params.ensembleSize ?? sim.ensembleSize)), 1, 8);
    sim.klWeight = clamp(Number(params.klWeight ?? sim.klWeight), 0.02, 0.5);
    sim.animTime += dt;
  },

  presets: [
    {
      id: "mdn-unimodal",
      label: "Unimodal MSE Collapse",
      description: "Standard MSE regression forces the conditional mean through the center of the bimodal S-curve loop.",
      params: { view: "mdn", numComponents: 1, noise: 0.05 }
    },
    {
      id: "mdn-mixture",
      label: "3-Component MDN",
      description: "Mixture Density Network learns distinct means, component weights, and variances for multivalued inverse mapping.",
      params: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "ensemble-ood",
      label: "Deep Ensemble OOD Gap",
      description: "Deep ensemble members diverge inside the unobserved split-cluster gap, blooming epistemic variance.",
      params: { view: "ood", ensembleSize: 6, klWeight: 0.1 }
    },
    {
      id: "bnn-variational",
      label: "BNN Bayes-by-Backprop",
      description: "Variational inference weight distribution yielding analytical predictive variance via covariance propagation.",
      params: { view: "ood", ensembleSize: 8, klWeight: 0.25 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "MDN Inverse S-Curve", value: "mdn" },
        { label: "Ensemble & BNN OOD", value: "ood" }
      ]
    },
    {
      kind: "segment",
      key: "numComponents",
      label: "MDN Components",
      options: [
        { label: "K = 1 (MSE)", value: "1" },
        { label: "K = 3 (MDN)", value: "3" }
      ],
      visibleWhen: (p) => p.view !== "ood"
    },
    {
      kind: "slider",
      key: "noise",
      label: "Observation Noise",
      min: 0.02,
      max: 0.12,
      step: 0.01,
      visibleWhen: (p) => p.view !== "ood"
    },
    {
      kind: "slider",
      key: "ensembleSize",
      label: "Ensemble Members",
      min: 1,
      max: 8,
      step: 1,
      visibleWhen: (p) => p.view === "ood"
    },
    {
      kind: "slider",
      key: "klWeight",
      label: "BNN KL Weight",
      min: 0.02,
      max: 0.5,
      step: 0.02,
      visibleWhen: (p) => p.view === "ood"
    }
  ],

  introPages: [
    {
      id: "intro-robotics",
      kicker: "Ambiguous Inverse Mappings",
      title: "Robot Arms, Steering & Ambiguous Inverses",
      body: "A robot arm can reach the same target pose with a left-elbow or right-elbow posture, making the forward map $t \\to x$ unique while the **inverse problem** $x \\to t$ is one-to-many (**multimodal**). Averaging opposing actions crashes into obstacles, a challenge also tackled in [Lab 0.2](#lab=flow-matching-vs-mse) and [Lab 2.6](#lab=probabilistic-inverse-flows-smdp). On the left panel, 45 amber S-curve dots show up to three valid branches $t$ per middle input $x$, overlaid by purple density $p(t \\mid x)$ and colored branch curves. On the right, **geometric-mean likelihood** $\\exp(-\\mathrm{NLL})$ bars rank $K=1$ against $K=3$ (higher is better).",
      callout: "One observation maps to multiple valid robot actions.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "intro-scurve",
      kicker: "The Folded Manifold",
      title: "The Multivalued S-Curve Challenge",
      body: "Standard **Mean Squared Error (MSE)** regression is equivalent to fitting a single Gaussian ($K = 1$) with fixed variance around one predicted curve. Because squared error is minimized by the conditional mean $\\mathbb{E}[t \\mid x]$, the red curve slices straight through the empty forbidden space between the upper and lower S-curve folds. To score the full predicted distribution rather than just a line, we use **Negative Log-Likelihood (NLL)** $= -\\frac{1}{N}\\sum_{n=1}^{N} \\ln p(t_n \\mid x_n)$, measuring average surprise on true points (lower is better). Forcing $K = 1$ smears wide blue density across empty space, lowering its $\\exp(-\\mathrm{NLL})$ bar.",
      callout: "Unimodal regression fails when targets branch into multiple valid modes.",
      presetPatch: { view: "mdn", numComponents: 1, noise: 0.05 }
    },
    {
      id: "intro-mdn",
      kicker: "Mixture Density Networks",
      title: "Mixture Density Networks (MDNs)",
      body: "A **Mixture Density Network (MDN)** fixes unimodal collapse by outputting parameters for $K = 3$ Gaussian components conditioned on input $x$. First, **mixing (gating) weights** $\\pi_k(x) \\in [0, 1]$ sum to 1 via a softmax layer, giving the probability that branch $k$ is active at $x$. Second, **branch means** $\\mu_k(x)$ place the colored curves directly on the lower, middle, and upper folds of the S-curve. Third, **branch standard deviations** $\\sigma_k(x)$ control local spread around observed points. Sampling one active branch yields a valid, collision-free motion rather than a dangerous average.",
      callout: "Parametric Gaussian mixtures solve multivalued inverse regression.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "intro-aleatoric",
      kicker: "Uncertainty Decomposition",
      title: "Aleatoric vs. Epistemic Uncertainty",
      body: "Shift to safety monitoring on a split-cluster dataset: 18 red training points sit on the left and right edges while the central **out-of-distribution (OOD) gap** $[-0.8, 0.8]$ holds zero observations. Two distinct kinds of doubt arise here. **Aleatoric uncertainty** (Latin *alea*, dice) is irreducible sensor or process noise present even inside dense data clusters, forming a flat baseline floor of 0.05 on the right panel. **Epistemic uncertainty** (Greek *episteme*, knowledge) is model ignorance caused by missing data; it spikes inside $[-0.8, 0.8]$ and shrinks whenever you collect observations there.",
      callout: "Distinguishing inherent sensor noise from model ignorance in data gaps.",
      presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.1 }
    },
    {
      id: "intro-bnn",
      kicker: "Deep Ensembles & BNNs",
      title: "Deep Ensembles & Bayes-by-Backprop",
      body: "This lab contrasts two practical ways neural networks expose epistemic doubt inside the OOD gap. **Deep Ensembles** train $M$ independent networks from different random initializations and bootstrap samples: thin purple curves hug the red clusters yet fan apart across $[-0.8, 0.8]$, spiking their purple sample variance on the right. **Bayes-by-Backprop** builds a variational **Bayesian Neural Network (BNN)** that learns a Gaussian mean and variance per weight in one model. Its loss balances data fit against a **KL prior penalty** $D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta))$, producing the dashed amber predictive variance curve.",
      callout: "Pragmatic deep uncertainty quantification for physical AI safety.",
      presetPatch: { view: "ood", ensembleSize: 8, klWeight: 0.1 }
    }
  ],

  steps: [
    {
      id: "mdn-collapse",
      title: "Unimodal MSE Collapse",
      body: "Start from the 3-component mixture hugging all three folds of the amber S-curve, with tight purple density around every cluster of points. Switch MDN Components from K = 3 to K = 1 to force standard MSE regression. Watch the left panel collapse to a single red curve slicing straight through empty forbidden space inside a wide blue density band. On the right panel, compare the two $\\exp(-\\mathrm{NLL})$ bars to see how much likelihood is lost by forcing one Gaussian onto three branches.",
      tryPrompt: "Switch to K = 1 unimodal regression and inspect the likelihood bar drop.",
      takeaway: "Unimodal regression averages conflicting target modes into invalid intermediate predictions.",
      whyExplanation: "Restricting the model to $K = 1$ forces minimization of squared error, whose unique optimum is the conditional mean $\\mathbb{E}[t \\mid x]$. Because the residual variance must span all three vertical folds at once, Gaussian density spreads thin over empty space and drives mean NLL upward, shrinking $\\exp(-\\mathrm{NLL})$.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture-k3",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Switch to K = 1 unimodal regression and inspect the unimodal collapse.",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 1
      },
      bridgePages: [
        {
          id: "bridge-mdn",
          kicker: "Inverse Ambiguity",
          title: "Preparing for MDN Mixture Modeling",
          body: "A single Gaussian cannot place sharp probability mass on disconnected vertical branches simultaneously, so minimizing MSE forces its mean into empty space and inflates its variance. To represent one-to-many inverse mappings, a Mixture Density Network replaces the scalar prediction with $K = 3$ Gaussian components. Each head supplies a branch center $\\mu_k(x)$, a local standard deviation $\\sigma_k(x)$, and a gating weight $\\pi_k(x)$ summing to 1 via softmax. Together they form a multimodal conditional density $p(t \\mid x)$ from which a robot can sample one valid motion cleanly.",
          callout: "Moving from single-mode averaging to multi-modal mixture estimation."
        }
      ],
      formalization: {
        label: "Conditional Mixture Density",
        formula: "p(t \\mid x) = \\sum_{k=1}^K \\pi_k(x) \\mathcal{N}(t \\mid \\mu_k(x), \\sigma_k^2(x))",
        note: "Mixture Density Networks combine feature extractors with component mixing weights, means, and variances.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does standard MSE regression fail on multivalued inverse problems?",
        options: [
          "It averages competing target modes into an invalid middle prediction.",
          "It requires too many neural network layers.",
          "It ignores input feature scaling.",
          "It is restricted to linear transformations."
        ],
        correctIndex: 0,
        explanation: "Least-squares regression estimates the conditional mean, which fails when the conditional distribution is multimodal.",
        hint: "Consider what happens when you average two opposite steering angles."
      }
    },
    {
      id: "mdn-mixture",
      title: "Mixture Density Networks (K=3)",
      body: "From the collapsed unimodal blue fit, switch MDN Components back to K = 3 to allocate three Gaussian components across the S-curve. On the left panel, observe how the red, blue, and green branch curves lock onto the lower, middle, and upper folds while purple density concentrates tightly around the amber observations. You can also drag the Noise handle beneath the plot to see how added observation noise softens both curves. Notice on the right panel that the purple K = 3 likelihood bar climbs well above K = 1.",
      tryPrompt: "Select K = 3 components to fit the S-curve branches.",
      takeaway: "MDN components track distinct inverse branches with much higher conditional likelihood.",
      whyExplanation: "Maximizing the three-component mixture log-likelihood via expectation maximization lets each linear-mean head specialize on one fold of the S-curve with its own small learned variance $\\sigma_k^2$. Concentrating probability mass onto occupied regions eliminates wasted density inside the gaps, sharply reducing NLL and raising $\\exp(-\\mathrm{NLL})$.",
      presetPatch: { view: "mdn", numComponents: 1, noise: 0.05 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Select K = 3 components to fit the S-curve branches.",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 3
      },
      bridgePages: [
        {
          id: "bridge-ood",
          kicker: "Epistemic Uncertainty",
          title: "Transitioning to Out-of-Distribution Uncertainty",
          body: "Mixture Density Networks solve multimodal aleatoric spread wherever training data is plentiful, allowing policies to pick distinct valid maneuvers. Safety-critical robots, however, also encounter unfamiliar states far outside the training set where even a rich mixture can make overconfident guesses. Next, we swap the S-curve for a split-cluster regression task with an empty central OOD gap $[-0.8, 0.8]$. Instead of tracking multiple branches, we measure model disagreement (epistemic uncertainty) so a planner knows when to slow down or fall back.",
          callout: "Stepping from inverse manifolds to OOD epistemic variance.",
          presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.1 }
        }
      ],
      formalization: {
        label: "MDN Negative Log-Likelihood Loss",
        formula: "\\mathcal{L}_{\\mathrm{MDN}} = -\\sum_{n=1}^N \\ln \\sum_{k=1}^K \\pi_k(x_n) \\mathcal{N}(t_n \\mid \\mu_k(x_n), \\sigma_k^2(x_n))",
        note: "The negative log-likelihood objective trains mixture weights, means, and variances jointly.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What do the mixing coefficients $\\pi_k(x)$ represent in an MDN?",
        options: [
          "The prior probability of component k independent of x.",
          "The input noise variance.",
          "The conditional probability or weight of each Gaussian component given input x.",
          "The regularization penalty weight."
        ],
        correctIndex: 2,
        explanation: "Mixing coefficients sum to 1 for each input x and represent the relative probability weight of each mixture component.",
        hint: "Think of them as gating probabilities conditioned on x."
      }
    },
    {
      id: "ensemble-ood",
      title: "Deep Ensembles in OOD Gaps",
      body: "Switch View Mode to Ensemble & BNN OOD to inspect the split-cluster task, where 18 red training points sit on the outer edges and the shaded amber interval $[-0.8, 0.8]$ is completely empty. Raise Ensemble Members to at least 4 using the slider or the horizontal handle below the left plot. Each thin purple curve is one independently initialized basis network; they agree tightly on the red dots yet fan apart across the empty gap. On the right panel, the solid purple epistemic variance curve spikes sharply inside $[-0.8, 0.8]$.",
      tryPrompt: "Switch to Ensemble & BNN OOD view and set ensemble members to 4 or more.",
      takeaway: "Deep ensemble member predictions diverge inside the OOD gap, exposing epistemic uncertainty.",
      whyExplanation: "Each ensemble member receives a different random prior draw and bootstrap resample of the 18 observations, so data constrains all members together only near the left and right clusters. Inside the unobserved interval $[-0.8, 0.8]$, random priors dominate and member outputs diverge, ballooning sample variance $\\sigma^2_{\\mathrm{ep}}(x)$.",
      presetPatch: { view: "mdn", numComponents: 3, ensembleSize: 2, klWeight: 0.02 },
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["ensembleBand", "memberPreds", "oodGap"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Switch to Ensemble & BNN OOD view and set ensemble size to 4 or more.",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.ensembleSize >= 4
      },
      formalization: {
        label: "Ensemble Epistemic Variance",
        formula: "\\sigma^2_{\\mathrm{ep}}(x) = \\frac{1}{M - 1} \\sum_{m=1}^M \\left( \\hat{y}_m(x) - \\bar{y}(x) \\right)^2",
        note: "Epistemic uncertainty is quantified by the sample variance across M independently trained ensemble members.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      }
    },
    {
      id: "bnn-kl",
      title: "Bayes-by-Backprop & KL Prior",
      body: "Stay in the Ensemble & BNN OOD view, where the right panel compares solid purple ensemble variance against the dashed amber Bayes-by-Backprop predictive variance. Notice how both curves sit near the low irreducible aleatoric baseline (0.05) on the left and right training clusters while rising inside $[-0.8, 0.8]$. Increase the BNN KL Weight slider above 0.05 to strengthen the Gaussian prior penalty $D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta))$. Watch the dashed amber curve adjust its peak across the gap as data fit trades off against prior regularization.",
      tryPrompt: "Raise the BNN KL weight slider above 0.05.",
      takeaway: "Variational BNNs propagate weight posterior covariance into analytical predictive uncertainty.",
      whyExplanation: "In variational Bayes-by-Backprop, the KL weight adds prior precision to the feature information matrix $\\Phi^\\top \\Phi$, shrinking posterior weight covariance $\\Sigma_\\theta$ in poorly constrained directions. Propagating $\\Sigma_\\theta$ into predictive variance $\\sigma^2_{\\mathrm{al}}(1 + \\phi(x)^\\top \\Sigma_\\theta \\phi(x))$ controls how strongly BNN uncertainty reacts across unobserved OOD gaps.",
      presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.02 },
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["bnnVar", "aleatoricVar"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Raise the BNN KL weight slider above 0.05.",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.klWeight > 0.05
      },
      formalization: {
        label: "Variational ELBO Objective",
        formula: "\\mathcal{L}_{\\mathrm{VB}} = \\mathbb{D}_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta)) - \\sum_{n=1}^N \\ln p(y_n \\mid x_n, \\theta)",
        note: "The evidence lower bound balances data fit against weight compression via KL divergence.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "MSE Failure in Inverses",
      question: "Why do standard neural networks trained with MSE fail on multivalued inverse problems?",
      options: [
        "They run out of memory during backpropagation.",
        "They predict the conditional expectation (mean), which lies between valid branches.",
        "They cannot accept multi-dimensional inputs.",
        "They always overfit training noise."
      ],
      correctIndex: 1,
      hint: "Think about averaging two valid opposing actions.",
      explanation: "Least-squares regression yields the conditional expectation, which lands in empty space on folded manifolds."
    },
    {
      id: "q2",
      title: "MDN Mixing Coefficients",
      question: "What is the primary role of Mixture Density Network component weights $\\pi_k(x)$?",
      options: [
        "To scale the input features before the hidden layers.",
        "To regularize network weights against overfitting.",
        "To weight the relative contribution of each Gaussian density conditioned on input x.",
        "To determine the learning rate schedule."
      ],
      correctIndex: 2,
      hint: "They sum to 1 for each input x.",
      explanation: "Mixing coefficients act as input-dependent gating probabilities for each Gaussian component."
    },
    {
      id: "q3",
      title: "Ensemble Epistemic Variance",
      question: "How do Deep Ensembles quantify epistemic uncertainty?",
      options: [
        "By measuring the variance across predictions from independently initialized network members.",
        "By calculating the second derivative of the loss function (Hessian).",
        "By adding Gaussian noise to every training target.",
        "By tuning dropout probability during inference."
      ],
      correctIndex: 0,
      hint: "Compare predictions across multiple random seeds.",
      explanation: "Ensemble variance measures model disagreement (epistemic uncertainty) across independently trained members."
    },
    {
      id: "q4",
      title: "Aleatoric vs Epistemic",
      question: "What distinguishes aleatoric uncertainty from epistemic uncertainty?",
      options: [
        "Aleatoric uncertainty is caused by a lack of training data, while epistemic uncertainty is measurement noise.",
        "There is no mathematical distinction between them.",
        "Aleatoric uncertainty only occurs in linear models.",
        "Aleatoric uncertainty is irreducible observation noise, while epistemic uncertainty reflects model ignorance and shrinks with more data."
      ],
      correctIndex: 3,
      hint: "One is noise in the sensor; the other is ignorance in the model.",
      explanation: "Aleatoric uncertainty is inherent data noise; epistemic uncertainty stems from unobserved regions and lack of data."
    },
    {
      id: "q5",
      title: "Bayes-by-Backprop KL",
      question: "In Bayes-by-Backprop, what does the KL divergence term penalize?",
      options: [
        "Large output prediction errors on test data.",
        "Deviation of the variational weight posterior from the prior distribution.",
        "Excessive training time per epoch.",
        "Non-linear activation functions in hidden layers."
      ],
      correctIndex: 1,
      hint: "Compare q(theta) against p(theta).",
      explanation: "The KL term regularizes the variational weight posterior away from the prior distribution."
    }
  ],

  diveDeeper: [
    {
      id: "dd1",
      title: "Bishop's Mixture Density Networks (PRML Chapter 5)",
      category: "theory",
      markdown: "Christopher Bishop's foundational formulation of MDNs solved inverse kinematics and ambiguous regression by replacing the final linear output layer with mixture parameters for parametric density estimation.",
      formula: "p(t \\mid x) = \\sum_k \\pi_k(x) \\mathcal{N}(t \\mid \\mu_k(x), \\sigma_k^2(x))",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd2",
      title: "Deep Ensembles vs. Bayesian Neural Networks",
      category: "architecture",
      markdown: "Lakshminarayanan et al. (2017) demonstrated that simple deep ensembles often outperform complex approximate Bayesian methods in calibration and out-of-distribution detection robustness while requiring minimal hyperparameter tuning.",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd3",
      title: "Uncertainty Estimation in Probabilistic Robotics",
      category: "systems",
      markdown: "In physical AI and autonomous systems, distinguishing aleatoric sensor noise from epistemic map ignorance is vital for safe exploration, active learning, and deciding when to hand control back to a fallback planner.",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    }
  ],

  getHud: (sim: LabM7Sim): HudMetric[] => {
    const resMdn = computeMdnInverse({ numComponents: sim.numComponents, noise: sim.noise });
    const resOod = computeBnnVsEnsembleOod({ ensembleSize: sim.ensembleSize, klWeight: sim.klWeight });
    if (sim.view === "mdn") {
      return [
        { label: "Components", value: `${sim.numComponents}`, unit: "K", tone: "blue" },
        { label: "Noise", value: `${sim.noise.toFixed(2)}`, tone: "amber" },
        { label: "Mean NLL", value: `${resMdn.nll.toFixed(2)}`, tone: "purple" }
      ];
    }
    return [
      { label: "Ensemble", value: `${sim.ensembleSize}`, unit: "members", tone: "blue" },
      { label: "KL Weight", value: `${sim.klWeight.toFixed(2)}`, tone: "purple" },
      { label: "Gap Epist.", value: `${resOod.gapEpistemicMean.toFixed(2)}`, tone: "amber" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM7Sim>) => {
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      sim.view === "mdn" ? "MDN Conditional Density & S-Curve" : "Deep Ensemble OOD Uncertainty",
      undefined,
      PALETTE.blue
    );

    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      sim.view === "mdn" ? "Likelihood & Branch Fit" : "Aleatoric vs Epistemic Variance",
      undefined,
      PALETTE.purple
    );

    const handleLayout = getM7HandleLayout(panels.left, sim);

    if (sim.view === "mdn") {
      renderMdnView(ctx, left, right, sim, handleLayout, state);
    } else {
      renderOodView(ctx, left, right, sim, handleLayout, state);
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM7Sim>): DragHandle[] => {
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [getM7HandleLayout(panels.left, state.sim).handle];
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM7Sim) => {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true);
    const layout = getM7HandleLayout(panels.left, sim);
    if (handleId === "noiseHandle") {
      sim.noise = clamp(sim.noise + (ctx.dx / layout.trackSpan) * (0.12 - 0.02), 0.02, 0.12);
      ctx.setParam?.("noise", Number(sim.noise.toFixed(2)));
    } else if (handleId === "ensembleHandle") {
      const nextFloat = clamp(sim.ensembleSize + (ctx.dx / layout.trackSpan) * (8 - 1), 1, 8);
      sim.ensembleSize = clamp(Math.round(nextFloat), 1, 8);
      ctx.setParam?.("ensembleSize", sim.ensembleSize);
    }
  },

  Inspector: (props: LabInspectorProps<LabM7Sim>) => {
    const sim = props.sim;
    const resMdn = computeMdnInverse({ numComponents: sim.numComponents, noise: sim.noise });
    const resOod = computeBnnVsEnsembleOod({ ensembleSize: sim.ensembleSize, klWeight: sim.klWeight });

    return React.createElement(
      "div",
      { style: { padding: "16px", color: PALETTE.ink, fontFamily: "sans-serif" } },
      React.createElement("h3", { style: { margin: "0 0 8px 0", fontSize: "15px" } }, "ML Theory Inspector: MDNs & BNNs"),
      React.createElement(
        "div",
        { style: { fontSize: "13px", lineHeight: "1.6" } },
        sim.view === "mdn"
          ? React.createElement(
              React.Fragment,
              null,
              React.createElement("p", null, `Current View: MDN Inverse S-Curve (K = ${sim.numComponents})`),
              React.createElement("p", null, `Observation Noise: ${sim.noise.toFixed(3)}`),
              React.createElement("p", null, `Mean Negative Log-Likelihood (NLL): ${resMdn.nll.toFixed(3)}`),
              React.createElement("p", null, `Geometric Mean Likelihood exp(-NLL): ${Math.exp(-resMdn.nll).toFixed(3)}`),
              React.createElement("p", null, "MDNs resolve multivalued inverse mappings by parameterizing mixture weights, component means, and variances.")
            )
          : React.createElement(
              React.Fragment,
              null,
              React.createElement("p", null, `Current View: Deep Ensembles & BNN OOD (M = ${resOod.ensembleSize})`),
              React.createElement("p", null, `KL Prior Weight: ${resOod.klWeight.toFixed(3)}`),
              React.createElement("p", null, `OOD Gap Epistemic Mean: ${resOod.gapEpistemicMean.toFixed(3)}`),
              React.createElement("p", null, `In-Data Epistemic Mean: ${resOod.inDataEpistemicMean.toFixed(3)}`),
              React.createElement("p", null, "Epistemic variance blooms inside unobserved gaps while aleatoric noise remains flat.")
            )
      )
    );
  }
};

function renderMdnView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabM7Sim,
  handleLayout: M7HandleLayout,
  state: LabRenderState<LabM7Sim>
) {
  const res = computeMdnInverse({ numComponents: sim.numComponents, noise: sim.noise });
  const handle = handleLayout.handle;
  const hRad = handle.radius ?? 8;
  const labelOffsetY = -(hRad + 12);
  const footerTop = handle.y + labelOffsetY - 12;

  const lx = left.x + 6;
  const ly = left.y + 4;
  const lw = Math.max(40, left.w - 12);
  const lh = Math.max(36, footerTop - ly);

  // Left plot clipped cleanly above the dedicated handle footer
  ctx.save();
  ctx.beginPath();
  ctx.rect(lx, ly, lw, lh);
  ctx.clip();

  const gridSz = res.gridX.length;
  const cellW = lw / gridSz;
  const cellH = lh / gridSz;

  let maxDens = 1e-6;
  for (let ix = 0; ix < gridSz; ix++) {
    for (let it = 0; it < gridSz; it++) {
      if (res.densityGrid[ix][it] > maxDens) maxDens = res.densityGrid[ix][it];
    }
  }

  for (let ix = 0; ix < gridSz; ix++) {
    const gx = res.gridX[ix];
    const sx = lx + gx * lw;
    for (let it = 0; it < gridSz; it++) {
      const gt = res.gridT[it];
      const sy = ly + lh - gt * lh;
      const dens = res.densityGrid[ix][it];
      const intensity = clamp(dens / maxDens, 0, 1);

      ctx.fillStyle = sim.numComponents === 1
        ? `rgba(37, 99, 235, ${intensity * 0.5})`
        : `rgba(124, 58, 237, ${intensity * 0.6})`;
      ctx.fillRect(sx, sy - cellH, cellW + 1, cellH + 1);
    }
  }

  ctx.fillStyle = PALETTE.amber;
  for (const pt of res.points) {
    const px = lx + pt.x * lw;
    const py = ly + lh - pt.t * lh;
    ctx.beginPath();
    ctx.arc(px, py, 2.8, 0, Math.PI * 2);
    ctx.fill();
  }

  const K = sim.numComponents;
  for (let k = 0; k < K; k++) {
    ctx.strokeStyle = k === 0 ? PALETTE.red : k === 1 ? PALETTE.blue : PALETTE.green;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < gridSz; i++) {
      const gx = res.gridX[i];
      const mu = res.means[i][k];
      const sx = lx + gx * lw;
      const sy = ly + lh - mu * lh;
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
  }
  ctx.restore();

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(lx, ly, lw, lh);

  // Dedicated handle track + drag handle strictly below plot rect
  ctx.save();
  ctx.beginPath();
  ctx.rect(left.x, left.y, left.w, left.h);
  ctx.clip();
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(handleLayout.trackX0, handleLayout.trackY);
  ctx.lineTo(handleLayout.trackX1, handleLayout.trackY);
  ctx.stroke();

  drawDragHandle(ctx, handle, {
    hovered: state.hoveredHandle === handle.id,
    active: state.activeHandle === handle.id,
    accent: PALETTE.amber,
    labelOffsetY,
    bounds: left
  });
  ctx.restore();

  // Right panel: Geometric Mean Likelihood exp(-NLL) comparison
  ctx.save();
  ctx.beginPath();
  ctx.rect(right.x, right.y, right.w, right.h);
  ctx.clip();

  const isCompactR = right.h < 140;
  const rx = right.x + (isCompactR ? 4 : 8);
  const ry = right.y + (isCompactR ? 2 : 6);
  const rw = Math.max(80, right.w - (isCompactR ? 8 : 16));
  const rh = Math.max(48, right.h - (isCompactR ? 4 : 12));

  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(rx, ry, rw, rh);

  ctx.fillStyle = PALETTE.sub;
  ctx.font = isCompactR ? "600 9px sans-serif" : "600 10px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("exp(-NLL) Likelihood (higher = better)", rx + rw * 0.5, ry + 5);

  const res1 = computeMdnInverse({ numComponents: 1, noise: sim.noise });
  const res3 = computeMdnInverse({ numComponents: 3, noise: sim.noise });

  const lik1 = Math.exp(-res1.nll);
  const lik3 = Math.exp(-res3.nll);
  const maxLik = 4.2;

  const plotTop = ry + (isCompactR ? 20 : 28);
  const plotBot = ry + rh - (isCompactR ? 18 : 24);
  const plotH = Math.max(16, plotBot - plotTop);
  const plotLeft = rx + 22;
  const plotRight = rx + rw - 10;
  const plotW = Math.max(40, plotRight - plotLeft);

  ctx.strokeStyle = PALETTE.mute;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(plotLeft, plotTop);
  ctx.lineTo(plotLeft, plotBot);
  ctx.lineTo(plotRight, plotBot);
  ctx.stroke();

  ctx.fillStyle = PALETTE.mute;
  ctx.font = "8px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const mdnTicks = plotH < 38 ? [0, 4] : [0, 2, 4];
  for (const tv of mdnTicks) {
    const ty = plotBot - (tv / maxLik) * plotH;
    ctx.fillText(String(tv), plotLeft - 4, ty);
  }

  const barGap = clamp(plotW * 0.14, 14, 44);
  const barW = clamp(Math.floor((plotW - 8 - barGap) / 2), 28, 76);
  const startX = plotLeft + (plotW - (barW * 2 + barGap)) * 0.5;

  const bars = [
    {
      k: 1 as const,
      label: `K=1 (NLL ${res1.nll.toFixed(2)})`,
      shortLabel: "K=1 (MSE)",
      val: lik1,
      color: PALETTE.blue
    },
    {
      k: 3 as const,
      label: `K=3 (NLL ${res3.nll.toFixed(2)})`,
      shortLabel: "K=3 (MDN)",
      val: lik3,
      color: PALETTE.purple
    }
  ];

  bars.forEach((b, idx) => {
    const bx = startX + idx * (barW + barGap);
    const capped = b.val > maxLik;
    const bH = b.val <= 1e-6 ? 0 : Math.min(Math.max(6, plotH - 12), Math.max(1.5, (b.val / maxLik) * plotH));
    const by = plotBot - bH;
    const isActive = sim.numComponents === b.k;

    if (bH > 0) {
      ctx.fillStyle = b.color;
      ctx.globalAlpha = isActive ? 0.95 : 0.6;
      ctx.fillRect(bx, by, barW, bH);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = isActive ? PALETTE.ink : PALETTE.sub;
      ctx.lineWidth = isActive ? 1.8 : 1;
      ctx.strokeRect(bx, by, barW, bH);

      if (capped) {
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(bx, by + 2);
        ctx.lineTo(bx + barW * 0.5, by - 2);
        ctx.lineTo(bx + barW, by + 2);
        ctx.stroke();
      }
    }

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompactR ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    const valText = capped ? `${b.val.toFixed(1)}↑` : b.val.toFixed(2);
    ctx.fillText(valText, bx + barW * 0.5, Math.max(plotTop + 10, by - 2));

    ctx.font = isCompactR ? "9px sans-serif" : "10px sans-serif";
    ctx.textBaseline = "middle";
    const xLabel = rw < 240 ? b.shortLabel : b.label;
    ctx.fillText(xLabel, bx + barW * 0.5, plotBot + (isCompactR ? 9 : 12));
  });

  ctx.restore();
}

function renderOodView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabM7Sim,
  handleLayout: M7HandleLayout,
  state: LabRenderState<LabM7Sim>
) {
  const res = computeBnnVsEnsembleOod({ ensembleSize: sim.ensembleSize, klWeight: sim.klWeight });
  const handle = handleLayout.handle;
  const hRad = handle.radius ?? 8;
  const labelOffsetY = -(hRad + 12);
  const footerTop = handle.y + labelOffsetY - 12;

  const lx = left.x + 6;
  const ly = left.y + 4;
  const lw = Math.max(40, left.w - 12);
  const lh = Math.max(36, footerTop - ly);

  const xMin = -3.0;
  const xMax = 3.0;
  let maxAbs = 0;
  for (let i = 0; i < res.gridX.length; i++) {
    const bound = Math.abs(res.ensembleMean[i]) + 2 * Math.sqrt(Math.max(0, res.totalVar[i]));
    if (bound > maxAbs) maxAbs = bound;
  }
  for (let i = 0; i < res.trainY.length; i++) {
    const ay = Math.abs(res.trainY[i]);
    if (ay > maxAbs) maxAbs = ay;
  }
  const yBound = clamp(Math.max(2.1, maxAbs * 1.1), 2.1, 4.5);
  const yMin = -yBound;
  const yMax = yBound;

  const toScreenX = (x: number) => lx + ((x - xMin) / (xMax - xMin)) * lw;
  const toScreenY = (y: number) => ly + lh - ((y - yMin) / (yMax - yMin)) * lh;

  ctx.save();
  ctx.beginPath();
  ctx.rect(lx, ly, lw, lh);
  ctx.clip();

  // Shaded OOD gap band [-0.8, 0.8]
  ctx.fillStyle = "rgba(245, 158, 11, 0.12)";
  const gx1 = toScreenX(-0.8);
  const gx2 = toScreenX(0.8);
  ctx.fillRect(gx1, ly, gx2 - gx1, lh);

  // Total variance ribbon (aleatoric + epistemic)
  ctx.fillStyle = "rgba(37, 99, 235, 0.15)";
  ctx.beginPath();
  for (let i = 0; i < res.gridX.length; i++) {
    const sx = toScreenX(res.gridX[i]);
    const mean = res.ensembleMean[i];
    const totalStd = Math.sqrt(res.totalVar[i]);
    const sy = toScreenY(mean + 2 * totalStd);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  for (let i = res.gridX.length - 1; i >= 0; i--) {
    const sx = toScreenX(res.gridX[i]);
    const mean = res.ensembleMean[i];
    const totalStd = Math.sqrt(res.totalVar[i]);
    const sy = toScreenY(mean - 2 * totalStd);
    ctx.lineTo(sx, sy);
  }
  ctx.closePath();
  ctx.fill();

  // Individual member curves
  for (let m = 0; m < res.memberPreds.length; m++) {
    ctx.strokeStyle = "rgba(124, 58, 237, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < res.gridX.length; i++) {
      const sx = toScreenX(res.gridX[i]);
      const sy = toScreenY(res.memberPreds[m][i]);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
  }

  // Bold ensemble mean
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < res.gridX.length; i++) {
    const sx = toScreenX(res.gridX[i]);
    const sy = toScreenY(res.ensembleMean[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Training data points
  ctx.fillStyle = PALETTE.red;
  for (let i = 0; i < res.trainX.length; i++) {
    const sx = toScreenX(res.trainX[i]);
    const sy = toScreenY(res.trainY[i]);
    ctx.beginPath();
    ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(lx, ly, lw, lh);

  // Dedicated handle track + drag handle strictly below plot rect
  ctx.save();
  ctx.beginPath();
  ctx.rect(left.x, left.y, left.w, left.h);
  ctx.clip();
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(handleLayout.trackX0, handleLayout.trackY);
  ctx.lineTo(handleLayout.trackX1, handleLayout.trackY);
  ctx.stroke();

  drawDragHandle(ctx, handle, {
    hovered: state.hoveredHandle === handle.id,
    active: state.activeHandle === handle.id,
    accent: PALETTE.blue,
    labelOffsetY,
    bounds: left
  });
  ctx.restore();

  // Right panel: Variance profile curves with dynamic scaling & clipping
  ctx.save();
  ctx.beginPath();
  ctx.rect(right.x, right.y, right.w, right.h);
  ctx.clip();

  const isCompactR = right.h < 140;
  const rx = right.x + (isCompactR ? 4 : 8);
  const ry = right.y + (isCompactR ? 2 : 6);
  const rw = Math.max(80, right.w - (isCompactR ? 8 : 16));
  const rh = Math.max(48, right.h - (isCompactR ? 4 : 12));

  ctx.fillStyle = PALETTE.soft;
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(rx, ry, rw, rh);

  const legendH = isCompactR ? 17 : 22;
  const axisH = isCompactR ? 14 : 18;
  const plotX = rx + 26;
  const plotY = ry + legendH;
  const plotW = Math.max(40, rw - 34);
  const plotH = Math.max(24, rh - legendH - axisH);
  const plotBot = plotY + plotH;

  // Compact top legend + OOD stats row strictly above plotY
  ctx.font = isCompactR ? "600 8.8px sans-serif" : "600 10px sans-serif";
  ctx.textBaseline = "middle";
  const legendY = ry + legendH * 0.5;
  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.purple;
  ctx.fillText("Ens. Var.", rx + 8, legendY);
  ctx.fillStyle = PALETTE.amber;
  ctx.fillText("BNN Var.", rx + (isCompactR ? 58 : 68), legendY);

  ctx.textAlign = "right";
  ctx.fillStyle = PALETTE.ink;
  ctx.fillText(
    `Gap:${res.gapEpistemicMean.toFixed(2)}  In:${res.inDataEpistemicMean.toFixed(2)}`,
    rx + rw - 8,
    legendY
  );

  // Fixed vertical axis so klWeight and ensembleSize changes stay visually comparable
  const yMaxR = 0.85;

  const toRightScreenX = (x: number) => plotX + ((x - xMin) / (xMax - xMin)) * plotW;
  const toRightScreenY = (y: number) => plotBot - (y / yMaxR) * plotH;

  // Left y-axis numeric ticks
  ctx.fillStyle = PALETTE.mute;
  ctx.font = "8px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const oodTicks = plotH < 40 ? [0, 0.8] : [0, 0.4, 0.8];
  for (const tv of oodTicks) {
    ctx.fillText(tv === 0 ? "0" : tv.toFixed(1), plotX - 4, toRightScreenY(tv));
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(plotX, plotY, plotW, plotH);
  ctx.clip();

  // Shaded OOD gap band [-0.8, 0.8]
  ctx.fillStyle = "rgba(245, 158, 11, 0.12)";
  const rgx1 = toRightScreenX(-0.8);
  const rgx2 = toRightScreenX(0.8);
  ctx.fillRect(rgx1, plotY, rgx2 - rgx1, plotH);

  // Baseline
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(plotX, plotBot);
  ctx.lineTo(plotX + plotW, plotBot);
  ctx.stroke();

  // Flat aleatoric noise floor dashed line
  const aleatoricVal = res.aleatoricVar[0] ?? 0.05;
  const aleatoricY = toRightScreenY(aleatoricVal);
  ctx.strokeStyle = PALETTE.mute;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(plotX, aleatoricY);
  ctx.lineTo(plotX + plotW, aleatoricY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = PALETTE.mute;
  ctx.font = "8px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`floor ${aleatoricVal.toFixed(2)}`, plotX + plotW - 4, aleatoricY - 2);

  // Plot Total Ensemble Variance (aleatoric + epistemic, solid purple)
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i < res.gridX.length; i++) {
    const sx = toRightScreenX(res.gridX[i]);
    const sy = toRightScreenY(res.aleatoricVar[i] + res.epistemicVar[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Plot BNN Predictive Variance (dashed amber)
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  for (let i = 0; i < res.gridX.length; i++) {
    const sx = toRightScreenX(res.gridX[i]);
    const sy = toRightScreenY(res.bnnPredictiveVar[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  ctx.fillStyle = PALETTE.sub;
  ctx.font = isCompactR ? "8.5px sans-serif" : "9.5px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("OOD Gap [-0.8, 0.8]", rx + rw * 0.5, plotBot + axisH * 0.5);

  ctx.restore();
}
