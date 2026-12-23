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
  computeBnnVsEnsembleOod,
  type MdnResult,
  type BnnEnsembleResult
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
    view: (params.view as any) || "mdn",
    numComponents: Number(params.numComponents ?? 3) === 1 ? 1 : 3,
    noise: Number(params.noise ?? 0.05),
    ensembleSize: Math.round(Number(params.ensembleSize ?? 5)),
    klWeight: Number(params.klWeight ?? 0.1),
    animTime: 0
  }),

  stepSim: (sim: LabM7Sim, dt: number, params: LabParams) => {
    sim.view = (params.view as any) || sim.view;
    sim.numComponents = Number(params.numComponents ?? sim.numComponents) === 1 ? 1 : 3;
    sim.noise = Number(params.noise ?? sim.noise);
    sim.ensembleSize = Math.round(Number(params.ensembleSize ?? sim.ensembleSize));
    sim.klWeight = Number(params.klWeight ?? sim.klWeight);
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
      ]
    },
    {
      kind: "slider",
      key: "noise",
      label: "Observation Noise",
      min: 0.02,
      max: 0.12,
      step: 0.01
    },
    {
      kind: "slider",
      key: "ensembleSize",
      label: "Ensemble Members",
      min: 1,
      max: 8,
      step: 1
    },
    {
      kind: "slider",
      key: "klWeight",
      label: "BNN KL Weight",
      min: 0.02,
      max: 0.5,
      step: 0.02
    }
  ],

  introPages: [
    {
      id: "intro-robotics",
      kicker: "Ambiguous Inverse Mappings",
      title: "Robot Arms, Steering & Ambiguous Inverses",
      body: "Consider an articulated robot arm or a steering controller where multiple joint angles produce the exact same end-effector position. Standard Mean Squared Error (MSE) regression averages conflicting targets, predicting a catastrophic middle path that hits obstacles. In [Lab 0.2](#lab=flow-matching-vs-mse) and [Lab 2.6](#lab=probabilistic-inverse-flows-smdp), we examine how probabilistic models capture multi-modal distributions.",
      callout: "One observation maps to multiple valid robot actions.",
      presetPatch: { view: "mdn", numComponents: 3 }
    },
    {
      id: "intro-scurve",
      kicker: "The Folded Manifold",
      title: "The Multivalued S-Curve Challenge",
      body: "On the right panel, you see a synthetic inverse S-curve dataset where input x is a nonlinear multivalued function of target t. A standard Gaussian with K=1 collapses to the mean, yielding high negative log-likelihood (NLL).",
      callout: "Unimodal regression fails when targets branch into multiple valid modes.",
      presetPatch: { view: "mdn", numComponents: 1 }
    },
    {
      id: "intro-mdn",
      kicker: "Mixture Density Networks",
      title: "Mixture Density Networks (MDNs)",
      body: "By modeling the output density as a mixture of Gaussian distributions whose weights \(\pi_k(x)\), means \(\mu_k(x)\), and variances \(\sigma_k^2(x)\) are parameterized by a neural network, the MDN accurately captures every branch of the inverse mapping.",
      callout: "Bishop's parametric mixture model solves multivalued inverse regression.",
      presetPatch: { view: "mdn", numComponents: 3 }
    },
    {
      id: "intro-aleatoric",
      kicker: "Uncertainty Decomposition",
      title: "Aleatoric vs. Epistemic Uncertainty",
      body: "Shifting to the OOD view, we contrast split-cluster training data with unobserved regions. Aleatoric uncertainty captures irreducible observation noise, while epistemic uncertainty measures model disagreement and parameter uncertainty.",
      callout: "Distinguishing inherent sensor noise from model ignorance in data gaps.",
      presetPatch: { view: "ood", ensembleSize: 5 }
    },
    {
      id: "intro-bnn",
      kicker: "Deep Ensembles & BNNs",
      title: "Deep Ensembles & Bayes-by-Backprop",
      body: "Deep ensembles train multiple randomized initializations to capture epistemic variance, while Bayes-by-Backprop maintains explicit variational posterior weights. Both bloom uncertainty precisely inside unobserved data gaps.",
      callout: "Pragmatic deep uncertainty quantification for physical AI safety.",
      presetPatch: { view: "ood", ensembleSize: 8, klWeight: 0.1 }
    }
  ],

  steps: [
    {
      id: "mdn-collapse",
      title: "Unimodal MSE Collapse",
      body: "Witness single Gaussian regression fail on multivalued data. Minimizing squared error on a conditional distribution with multiple valid targets forces the regressor to output the conditional expectation. In inverse problems like robotics or vision, this expectation lands in empty space between valid branches.",
      tryPrompt: "Switch to K = 1 unimodal regression and observe the high NLL penalty on the S-curve.",
      takeaway: "Unimodal regression averages conflicting target modes into invalid intermediate predictions.",
      whyExplanation: "Minimizing squared error on a conditional distribution with multiple valid targets forces the regressor to output the conditional expectation. In inverse problems like robotics or vision, this expectation lands in empty space between valid branches.",
      presetPatch: { view: "mdn", numComponents: 3 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture-k3",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Switch to K = 1 unimodal regression and observe the high NLL penalty on the S-curve.",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 1
      },
      bridgePages: [
        {
          id: "bridge-mdn",
          title: "Preparing for MDN Mixture Modeling",
          body: "Now let's unlock full conditional density estimation with Mixture Density Networks.",
          callout: "Moving from single-mode averaging to multi-modal mixture estimation."
        }
      ],
      formalization: {
        label: "Conditional Mixture Density",
        formula: "p(t|x) = \\sum_{k=1}^K \\pi_k(x) \\mathcal{N}(t | \\mu_k(x), \\sigma_k^2(x))",
        note: "Mixture Density Networks combine neural feature extractors with component mixing coefficients, means, and variances.",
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
      body: "Fit explicit component means and mixture weights. By maximizing log-likelihood over a mixture of Gaussian kernels, the network learns separate curves for each branch of the S-shaped manifold, dropping NLL significantly and providing complete predictive distributions across all input domains.",
      tryPrompt: "Select K = 3 components to fit the S-curve branches and minimize NLL.",
      takeaway: "MDN components track distinct inverse branches with low negative log-likelihood.",
      whyExplanation: "By maximizing log-likelihood over a mixture of Gaussian kernels, the network learns separate curves for each branch of the S-shaped manifold, dropping NLL significantly and providing complete predictive distributions.",
      presetPatch: { view: "mdn", numComponents: 3 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Select K = 3 components to fit the S-curve branches and minimize NLL.",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 3 && sim.noise > 0.08
      },
      bridgePages: [
        {
          id: "bridge-ood",
          title: "Transitioning to Out-of-Distribution Uncertainty",
          body: "Having resolved multivalued mappings, we now examine uncertainty estimation in unobserved domains.",
          callout: "Stepping from inverse manifolds to OOD epistemic variance."
        }
      ],
      formalization: {
        label: "MDN Negative Log-Likelihood Loss",
        formula: "\\mathcal{L}_{MDN} = -\\sum_{n=1}^N \\ln \\sum_{k=1}^K \\pi_k(x_n) \\mathcal{N}(t_n | \\mu_k(x_n), \\sigma_k^2(x_n))",
        note: "The negative log-likelihood loss function trains mixture parameters via gradient descent.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What do the mixing coefficients \(\pi_k(x)\) represent in an MDN?",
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
      body: "Observe ensemble member divergence in unobserved regions. Different random initializations and data bootstrapping cause independent neural networks to extrapolate arbitrarily outside training clusters. Measuring variance across ensemble members yields a robust estimate of epistemic uncertainty.",
      tryPrompt: "Switch to the Ensemble & BNN OOD view and adjust ensemble size to inspect OOD epistemic variance.",
      takeaway: "Deep ensemble member predictions diverge inside the OOD gap, exposing epistemic uncertainty.",
      whyExplanation: "Different random initializations and data bootstrapping cause independent neural networks to extrapolate arbitrarily outside training clusters. Measuring variance across ensemble members yields a robust estimate of epistemic uncertainty.",
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["ensembleBand", "memberPreds", "oodGap"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Switch to the Ensemble & BNN OOD view and adjust ensemble size to inspect OOD epistemic variance.",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.ensembleSize >= 4
      },
      formalization: {
        label: "Ensemble Epistemic Variance",
        formula: "\\sigma^2_{epistemic}(x) = \\frac{1}{M} \\sum_{m=1}^M \\left( \\hat{y}_m(x) - \\bar{y}(x) \\right)^2",
        note: "Epistemic uncertainty is quantified by the sample variance across an ensemble of M independently trained networks.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      }
    },
    {
      id: "bnn-kl",
      title: "Bayes-by-Backprop & KL Prior",
      body: "Regularize weight posteriors with variational inference. Bayes-by-Backprop optimizes a variational posterior over network weights by combining data likelihood with a KL divergence penalty against a Gaussian prior, matching ensemble epistemic behavior with a single forward-backward pass.",
      tryPrompt: "Tune the BNN KL weight slider to observe how prior regularization affects predictive variance.",
      takeaway: "Variational BNNs propagate weight posterior covariance into analytical predictive uncertainty.",
      whyExplanation: "Bayes-by-Backprop optimizes a variational posterior over network weights by combining data likelihood with a KL divergence penalty against a Gaussian prior, matching ensemble epistemic behavior with a single forward-backward pass.",
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["bnnVar", "aleatoricVar"],
      focusHandles: ["klHandle"],
      goal: {
        prompt: "Tune the BNN KL weight slider to observe how prior regularization affects predictive variance.",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.klWeight > 0.05
      },
      formalization: {
        label: "Variational ELBO Objective",
        formula: "\\mathcal{L}_{VB} = \\mathbb{D}_{KL}(q(\\theta | \\theta) \\parallel p(\\theta)) - \\sum_{n=1}^N \\ln p(y_n | x_n, \\theta)",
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
      question: "What is the primary role of Mixture Density Network component weights \(\pi_k(x)\)?",
      options: [
        "To scale the input features before the hidden layers.",
        "To weight the relative contribution of each Gaussian density conditioned on input x.",
        "To regularize network weights against overfitting.",
        "To determine the learning rate schedule."
      ],
      correctIndex: 1,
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
        "Aleatoric uncertainty is irreducible observation noise, while epistemic uncertainty reflects model ignorance and can be reduced with more data.",
        "There is no mathematical distinction between them.",
        "Aleatoric uncertainty only occurs in linear models."
      ],
      correctIndex: 1,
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
      markdown: "Christopher Bishop's foundational formulation of MDNs solved the notorious problem of inverse kinematics and ambiguous regression by replacing the final linear output layer with mixture parameters for parametric density estimation.",
      formula: "p(t|x) = \\sum_k \\pi_k(x) \\mathcal{N}(t | \\mu_k(x), \\sigma_k^2(x))",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd2",
      title: "Deep Ensembles vs. Bayesian Neural Networks",
      category: "architecture",
      markdown: "Lakshminarayanan et al. (2017) demonstrated that simple deep ensembles often outperform complex approximate Bayesian methods in calibration and out-of-detection robustness while requiring minimal hyperparameter tuning.",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd3",
      title: "Uncertainty Estimation in Probabilistic Robotics",
      category: "systems",
      markdown: "In physical AI and autonomous systems, distinguishing aleatoric sensor noise from epistemic map ignorance is vital for safe exploration and active learning.",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    }
  ],

  getHud: (sim: LabM7Sim, params: LabParams, stepIndex: number, time: number): HudMetric[] => {
    const resMdn = computeMdnInverse({ numComponents: sim.numComponents, noise: sim.noise });
    const resOod = computeBnnVsEnsembleOod({ ensembleSize: sim.ensembleSize, klWeight: sim.klWeight });
    if (sim.view === "mdn") {
      return [
        { label: "Components", value: `${sim.numComponents}`, unit: "K", tone: "blue" },
        { label: "Noise", value: `${sim.noise.toFixed(2)}`, tone: "amber" },
        { label: "Mean NLL", value: `${resMdn.nll.toFixed(2)}`, tone: "purple" }
      ];
    } else {
      return [
        { label: "Ensemble", value: `${sim.ensembleSize}`, unit: "members", tone: "blue" },
        { label: "KL Weight", value: `${sim.klWeight.toFixed(2)}`, tone: "purple" },
        { label: "Gap Epist.", value: `${resOod.gapEpistemicMean.toFixed(2)}`, tone: "amber" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM7Sim>) => {
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, sim.view === "mdn" ? "MDN Conditional Density & S-Curve" : "Deep Ensemble OOD Uncertainty", undefined, PALETTE.blue);

    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, sim.view === "mdn" ? "Negative Log-Likelihood & Branch Weights" : "Aleatoric vs Epistemic Variance Profile", undefined, PALETTE.purple);

    if (sim.view === "mdn") {
      renderMdnView(ctx, left, right, sim);
    } else {
      renderOodView(ctx, left, right, sim);
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM7Sim>): DragHandle[] => {
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = panels.left;
    if (sim.view === "mdn") {
      return [
        {
          id: "noiseHandle",
          x: left.x + left.w * 0.5,
          y: left.y + left.h * 0.85,
          radius: 12,
          label: "Noise"
        }
      ];
    } else {
      return [
        {
          id: "ensembleHandle",
          x: left.x + left.w * 0.5,
          y: left.y + left.h * 0.85,
          radius: 12,
          label: "Ensemble"
        }
      ];
    }
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM7Sim) => {
    if (handleId === "noiseHandle") {
      sim.noise = clamp(sim.noise + ctx.dx * 0.001, 0.02, 0.12);
    } else if (handleId === "ensembleHandle") {
      sim.ensembleSize = clamp(Math.round(sim.ensembleSize + ctx.dx * 0.05), 1, 8);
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
              React.createElement("p", null, "MDNs resolve multivalued inverse mappings by parameterizing mixture weights, component means, and variances.")
            )
          : React.createElement(
              React.Fragment,
              null,
              React.createElement("p", null, `Current View: Deep Ensembles & BNN OOD (M = ${resOod.ensembleSize})`),
              React.createElement("p", null, `KL Prior Weight: ${resOod.klWeight.toFixed(3)}`),
              React.createElement("p", null, `OOD Gap Epistemic Mean: ${resOod.gapEpistemicMean.toFixed(3)}`),
              React.createElement("p", null, `In-Data Epistemic Mean: ${resOod.inDataEpistemicMean.toFixed(3)}`),
              React.createElement("p", null, "Epistemic variance correctly blooms inside unobserved gaps while aleatoric noise remains flat.")
            )
      )
    );
  }
};

function renderMdnView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabM7Sim
) {
  const res = computeMdnInverse({ numComponents: sim.numComponents, noise: sim.noise });

  const lx = left.x + 8;
  const ly = left.y + 8;
  const lw = left.w - 16;
  const lh = left.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(lx, ly, lw, lh);

  const gridSz = res.gridX.length;
  const cellW = lw / gridSz;
  const cellH = lh / gridSz;

  // Draw density heatmap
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

  // Draw points
  ctx.fillStyle = PALETTE.amber;
  for (const pt of res.points) {
    const px = lx + pt.x * lw;
    const py = ly + lh - pt.t * lh;
    ctx.beginPath();
    ctx.arc(px, py, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Draw fitted means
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

  // Right panel: NLL Bar Comparison
  const rx = right.x + 8;
  const ry = right.y + 8;
  const rw = right.w - 16;
  const rh = right.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(rx, ry, rw, rh);

  const res1 = computeMdnInverse({ numComponents: 1, noise: sim.noise });
  const res3 = computeMdnInverse({ numComponents: 3, noise: sim.noise });

  const bars = [
    { label: "K = 1 (MSE NLL)", val: res1.nll, color: PALETTE.blue },
    { label: "K = 3 (MDN NLL)", val: res3.nll, color: PALETTE.purple }
  ];

  const barW = Math.max(24, rw / 3);
  bars.forEach((b, idx) => {
    const bx = rx + 30 + idx * (barW + 40);
    const maxVal = Math.max(3.0, b.val * 1.3);
    const bH = clamp((b.val / maxVal) * (rh - 60), 10, rh - 60);
    const by = ry + rh - 40 - bH;

    ctx.fillStyle = b.color;
    ctx.fillRect(bx, by, barW, bH);

    ctx.fillStyle = PALETTE.ink;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(b.label, bx + barW * 0.5, ry + rh - 20);
    ctx.fillText(b.val.toFixed(3), bx + barW * 0.5, by - 6);
  });

  // Drag handle indicator
  const hx = left.x + left.w * 0.5;
  const hy = left.y + left.h - 20;
  drawDragHandle(ctx, { id: "noiseHandle", x: hx, y: hy, radius: 10, label: "Noise" }, { hovered: false, active: false, accent: PALETTE.amber });
}

function renderOodView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabM7Sim
) {
  const res = computeBnnVsEnsembleOod({ ensembleSize: sim.ensembleSize, klWeight: sim.klWeight });

  const lx = left.x + 8;
  const ly = left.y + 8;
  const lw = left.w - 16;
  const lh = left.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(lx, ly, lw, lh);

  const xMin = -3.0;
  const xMax = 3.0;
  const yMin = -2.0;
  const yMax = 2.0;

  const toScreenX = (x: number) => lx + ((x - xMin) / (xMax - xMin)) * lw;
  const toScreenY = (y: number) => ly + lh - ((y - yMin) / (yMax - yMin)) * lh;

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
    ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Right panel: Variance profile curves
  const rx = right.x + 8;
  const ry = right.y + 8;
  const rw = right.w - 16;
  const rh = right.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(rx, ry, rw, rh);

  const toRightScreenX = (x: number) => rx + ((x - xMin) / (xMax - xMin)) * rw;
  const toRightScreenY = (y: number) => ry + rh - (y / 0.6) * rh;

  // Plot Epistemic Variance
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < res.gridX.length; i++) {
    const sx = toRightScreenX(res.gridX[i]);
    const sy = toRightScreenY(res.epistemicVar[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Plot BNN Predictive Variance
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

  // Legend / stats text
  ctx.fillStyle = PALETTE.ink;
  ctx.font = "11px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`Gap Epistemic: ${res.gapEpistemicMean.toFixed(3)} | In-Data Epistemic: ${res.inDataEpistemicMean.toFixed(3)}`, rx + 12, ry + 20);

  // Drag handle indicator
  const hx = left.x + left.w * 0.5;
  const hy = left.y + left.h - 20;
  drawDragHandle(ctx, { id: "ensembleHandle", x: hx, y: hy, radius: 10, label: "Ensemble" }, { hovered: false, active: false, accent: PALETTE.blue });
}
