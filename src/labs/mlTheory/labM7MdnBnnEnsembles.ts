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
      title: "1. Robot Arms, Steering & Ambiguous Inverses",
      body: "Imagine reaching across a table to touch a coffee mug while a pillar stands in the middle: you can bend your elbow to the left or to the right and still reach the exact same spot. Moving from joint angle $t$ to hand position $x$ has one unique outcome, yet going backward from target $x$ to joint angle $t$ is an **inverse problem** with multiple valid answers (**multimodal**). Averaging a left-elbow bend with a right-elbow bend drives the arm straight into the pillar, a neural-modeling artifact we also study in [Lab 0.2](#lab=flow-matching-vs-mse) and [Lab 2.6](#lab=probabilistic-inverse-flows-smdp).\n\nLook at the left panel right now: 45 amber dots trace a folded S-curve where every middle horizontal coordinate $x$ matches up to three valid vertical actions $t$. Overlaid purple shading maps the predicted conditional density $p(t \\mid x)$, while red, blue, and green curves trace the three branches. On the right panel, the two vertical bars compare **geometric-mean likelihood** $\\exp(-\\mathrm{NLL})$ for a single bell ($K = 1$) against a three-bell mixture ($K = 3$), where taller bars mean a tighter fit. Next, we see why ordinary squared-error regression collapses right into the empty gap.",
      callout: "One target position can admit several valid robot motions, so a single average action can collide with obstacles.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "intro-scurve",
      kicker: "The Folded Manifold",
      title: "2. Why Ordinary MSE Regression Collapses Into Empty Space",
      body: "Slide 1 showed an S-curve where one horizontal input $x$ admits three distinct vertical targets $t$. What goes wrong if we train a standard neural network with **Mean Squared Error (MSE)** loss? Minimizing squared error is mathematically identical to fitting a single Gaussian bell curve ($K = 1$) around one predicted value per input. Because the single number minimizing average squared distance to three branches is their **conditional mean** $\\mathbb{E}[t \\mid x]$, the red curve slices straight through the forbidden empty region between the upper and lower amber folds.\n\nTo grade an entire probability distribution rather than a single line, we use **Negative Log-Likelihood (NLL)**, the average surprise $-\\ln p(t_n \\mid x_n)$ charged across all $N$ true points (lower NLL is better, so taller $\\exp(-\\mathrm{NLL})$ bars on the right are better). Forced to cover all three folds with one bell, $K = 1$ smears dilute blue probability over empty space and earns a short likelihood bar. Next, we replace that single bell with a flexible mixture.",
      callout: "MSE regression is locked to the conditional mean, which lands in empty forbidden space whenever targets branch.",
      presetPatch: { view: "mdn", numComponents: 1, noise: 0.05 }
    },
    {
      id: "intro-mdn",
      kicker: "Mixture Density Networks",
      title: "3. Representing Multiple Branches With Mixture Density Networks",
      body: "Slide 2 showed why a single Gaussian cannot hug disconnected branches at the same time. A **Mixture Density Network (MDN)** fixes unimodal collapse by having the neural network output the parameters of $K = 3$ separate Gaussian bells for every input $x$. Think of it as predicting a menu of candidate motions along with how likely each candidate is.\n\nEach branch $k$ has three learned numbers conditioned on $x$. First, a **mixing (gating) weight** $\\pi_k(x) \\in [0, 1]$, normalized by a softmax layer so all weights sum to `1`, gives the probability that branch $k$ is active at $x$. Second, a **branch mean** $\\mu_k(x)$ places the red, blue, and green curves directly onto the lower, middle, and upper S-curve folds. Third, a **branch standard deviation** $\\sigma_k(x)$ measures local scatter around each fold. Sampling one active component yields a valid, collision-free motion and drives the purple $K = 3$ likelihood bar much higher. Next, we leave crowded data behind and ask how a model recognizes regions it has never seen.",
      callout: "Predicting input-dependent weights, centers, and widths lets an MDN represent every valid branch without averaging them.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "intro-aleatoric",
      kicker: "Uncertainty Decomposition",
      title: "4. Separating Sensor Noise From Model Ignorance",
      body: "Slides 1 through 3 handled ambiguity inside dense data, yet safety-critical robots also enter unfamiliar territory with zero training examples. Switch your eye to the split-cluster plot on the left: 18 red observations sit on the outer edges while the shaded central **out-of-distribution (OOD) gap** $[-0.8, 0.8]$ contains no training points at all. Good safety monitors must separate two completely different kinds of doubt.\n\n**Aleatoric uncertainty** (from Latin *alea*, meaning dice) is irreducible measurement noise built into the physical sensor or environment. Even if you collect millions of readings on the red clusters, that noise never disappears, forming the flat baseline floor of `0.05` on the right panel. **Epistemic uncertainty** (from Greek *episteme*, meaning knowledge) is model ignorance caused by missing data; it stays tiny near the red dots, blooms sharply across the empty gap $[-0.8, 0.8]$, and shrinks whenever new measurements arrive there. Next, we compare two practical neural architectures that expose epistemic doubt.",
      callout: "Aleatoric noise stays flat even inside dense data, whereas epistemic ignorance spikes inside unobserved gaps.",
      presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.1 }
    },
    {
      id: "intro-bnn",
      kicker: "Deep Ensembles & BNNs",
      title: "5. Deep Ensembles vs. Bayes-by-Backprop",
      body: "Slide 4 defined epistemic uncertainty as model ignorance inside data gaps. How do real deep-learning systems actually compute it? This lab compares two widely deployed approaches on the split-cluster problem. **Deep Ensembles** train $M$ separate neural networks from different random initial weights and bootstrap data resamples. On the left panel, thin purple member curves all agree tightly on the red clusters where data pins them down, yet they fan apart wildly inside $[-0.8, 0.8]$, producing the tall solid purple variance spike on the right.\n\n**Bayes-by-Backprop** instead keeps a single variational **Bayesian Neural Network (BNN)** that learns a Gaussian mean and variance for every weight $\\theta$. Its training objective balances fitting the data against a **KL prior penalty** $D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta))$ that pulls poorly constrained weights back toward a smooth prior, yielding the dashed amber predictive variance curve. Deep Ensembles are simple and strong in practice at $M$-times the training cost, while BNNs compress uncertainty into one network at the cost of a factorized weight approximation. Next, you will take control of both views.",
      callout: "Ensemble disagreement and variational weight variance both spike inside the OOD gap while hugging the aleatoric floor on data.",
      presetPatch: { view: "ood", ensembleSize: 8, klWeight: 0.1 }
    }
  ],

  steps: [
    {
      id: "mdn-collapse",
      title: "Unimodal MSE Collapse",
      body: "Begin with the three-component MDN hugging all three folds of the amber S-curve, concentrating dark purple density right onto the observations while keeping the right-hand likelihood bar tall. Notice what happens when we strip away multi-branch modeling and force the network to behave like an ordinary squared-error regressor.\n\nUse the MDN Components control to collapse the model down to a single Gaussian branch, and observe both panels at once. On the left, watch the three clean branch curves vanish into a single red line slicing through empty space inside a wide, washed-out blue band. On the right, compare the two $\\exp(-\\mathrm{NLL})$ bars to see how severely unimodal averaging degrades conditional likelihood.",
      tryPrompt: "Collapse the mixture model down to a single unimodal regressor and inspect how the mean curve cuts through empty space while likelihood drops.",
      takeaway: "Unimodal MSE regression averages competing target modes into invalid intermediate predictions.",
      whyExplanation: "You just triggered unimodal averaging collapse, the exact neural-modeling failure mode of squared-error regression on inverse problems. Restricting the head to one Gaussian forces it to predict the conditional expectation $\\mathbb{E}[t \\mid x]$ across all three folds simultaneously, which lands in forbidden empty space and inflates variance so wide that mean negative log-likelihood rises sharply.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture-k3",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Trigger unimodal MSE collapse on the folded S-curve so a single mean curve slices through empty space and likelihood drops.",
        hint: "Change the MDN Components toggle from the multi-branch mixture option to the single-component MSE option.",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 1
      },
      bridgePages: [
        {
          id: "bridge-mdn",
          kicker: "Inverse Ambiguity",
          title: "Preparing for MDN Mixture Modeling",
          body: "Before touching the controls, connect the geometry of the folded S-curve to the loss function we minimize. When a single observation $x$ can come from three disconnected vertical branches, one Gaussian bell has no way to place sharp probability on all three at once. Minimizing squared error therefore compromises by placing its mean right in the empty middle and blowing up its variance to reach the outer dots.\n\nA **Mixture Density Network** breaks that compromise by outputting $K = 3$ conditional Gaussians, each with its own center $\\mu_k(x)$, spread $\\sigma_k(x)$, and softmax gating probability $\\pi_k(x)$. Together they carve sharp probability mass onto every valid fold while leaving forbidden gaps near zero. Next, you will intentionally collapse the mixture down to one component to see the damage firsthand.",
          callout: "Comparing one Gaussian against three reveals why multimodal heads are essential for ambiguous inverse problems."
        }
      ],
      formalization: {
        label: "Conditional Mixture Density",
        formula: "p(t \\mid x) = \\sum_{k=1}^K \\pi_k(x) \\mathcal{N}(t \\mid \\mu_k(x), \\sigma_k^2(x))",
        note: "Mixture Density Networks pair a neural encoder with input-dependent mixing weights, branch means, and branch variances.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A self-driving policy learns from demonstrations that pass symmetrically left (`-1 rad`) or right (`+1 rad`) around a parked truck. Why does training a standard MSE neural network cause a head-on collision?",
        options: [
          "Minimizing MSE predicts the conditional mean (`0 rad`), averaging two safe branches straight into the obstacle between them",
          "MSE neural networks cannot represent nonlinear functions of camera inputs",
          "MSE loss automatically ignores positive steering angles whenever noise is nonzero",
          "MSE optimization forces the predicted variance to collapse to zero on multimodal targets"
        ],
        correctIndex: 0,
        explanation: "Squared error is minimized by the conditional expectation $\\mathbb{E}[t \\mid x]$. Averaging `-1 rad` and `+1 rad` produces `0 rad`, placing the prediction directly in the empty collision zone between the two safe maneuvers.",
        hint: "Ask which single number minimizes average squared distance to `-1` and `+1`."
      }
    },
    {
      id: "mdn-mixture",
      title: "Mixture Density Networks (K=3)",
      body: "In Step 1, you saw the single red MSE line slice helplessly through the empty middle of the S-curve while the likelihood bar plunged. Now repair that collapse by restoring a multi-component mixture head so the model can track all three folds simultaneously.\n\nSwitch the component selector to enable multiple conditional Gaussians, and optionally drag the `Noise` handle beneath the left plot to watch how sensor jitter softens the density bands. Notice how the red, blue, and green mean curves lock onto the lower, middle, and upper branches while dark purple density withdraws from empty space and lifts the $\\exp(-\\mathrm{NLL})$ bar sharply upward.",
      tryPrompt: "Replace unimodal regression with a multi-component mixture density so separate branch curves track all three S-curve folds and lift conditional likelihood.",
      takeaway: "Multi-component MDNs track distinct inverse branches cleanly and achieve far higher conditional likelihood than MSE.",
      whyExplanation: "Maximizing the three-component mixture log-likelihood lets each branch head specialize on a single fold of the S-curve with its own tight learned standard deviation $\\sigma_k(x)$. Pulling probability mass out of empty regions and concentrating it onto the occupied amber folds slashes negative log-likelihood and raises $\\exp(-\\mathrm{NLL})$ dramatically.",
      presetPatch: { view: "mdn", numComponents: 1, noise: 0.05 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Resolve the multivalued S-curve with a multimodal mixture density so separate curves hug all three folds and likelihood climbs.",
        hint: "Use the MDN Components selector to switch from the unimodal MSE setting to the multi-component MDN setting.",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 3
      },
      formalization: {
        label: "MDN Negative Log-Likelihood Loss",
        formula: "\\mathcal{L}_{\\mathrm{MDN}} = -\\sum_{n=1}^N \\ln \\sum_{k=1}^K \\pi_k(x_n) \\mathcal{N}(t_n \\mid \\mu_k(x_n), \\sigma_k^2(x_n))",
        note: "Minimizing mixture negative log-likelihood trains gating weights, means, and variances jointly without averaging modes.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "At an input $x$ near the far left edge of the S-curve, only the lower branch exists while the upper two folds disappear. How does a trained 3-component MDN suppress the two unused branches at that $x$?",
        options: [
          "It permanently deletes two output heads from the neural network architecture",
          "It inflates the observation noise parameter globally across the entire input domain",
          "Its input-dependent softmax gating weights $\\pi_k(x)$ assign near `1` to the active lower branch and near `0` to the two absent branches",
          "It sets all three branch means $\\mu_k(x)$ to zero outside the middle interval"
        ],
        correctIndex: 2,
        explanation: "Because mixing coefficients $\\pi_k(x)$ depend on $x$ through a softmax layer, the network smoothly shifts probability weight onto whichever branches actually exist at each input location.",
        hint: "Think about which MDN output acts as an input-dependent gate that sums to 1 at every x."
      }
    },
    {
      id: "ensemble-ood",
      title: "Deep Ensembles in OOD Gaps",
      body: "Now switch from the S-curve into the `Ensemble & BNN OOD` view to examine epistemic uncertainty on the split-cluster dataset. Eighteen red training points constrain the outer edges, leaving the shaded amber center $[-0.8, 0.8]$ completely empty. With very few ensemble members active initially, sample disagreement across the gap looks sparse and noisy.\n\nUse the Ensemble Members slider or drag the horizontal handle beneath the left panel to train a fuller ensemble of independently initialized networks. Watch how all thin purple curves agree tightly on the red observations while fanning apart dramatically across the empty gap, lifting the solid purple epistemic variance curve far above the flat `0.05` aleatoric baseline on the right panel.",
      tryPrompt: "Switch to the Ensemble & BNN OOD view and grow the deep ensemble until member disagreement clearly blooms across the empty central gap.",
      takeaway: "Independently initialized deep ensemble members agree on observed data yet diverge inside OOD gaps, exposing epistemic uncertainty.",
      whyExplanation: "Each ensemble member starts from a distinct random weight prior and bootstrap sample of the 18 training points. Data pins all members together near the left and right clusters, keeping in-distribution disagreement tiny; inside the unobserved interval $[-0.8, 0.8]$, different random priors pull the curves apart and inflate the empirical variance $\\sigma^2_{\\mathrm{ep}}(x)$.",
      presetPatch: { view: "mdn", numComponents: 3, ensembleSize: 2, klWeight: 0.02 },
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["ensembleBand", "memberPreds", "oodGap"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Inspect the split-cluster OOD gap with a multi-member deep ensemble large enough to reveal clear epistemic divergence across the empty center.",
        hint: "First switch View Mode to Ensemble & BNN OOD, then raise Ensemble Members using the slider or bottom handle until several purple curves fan apart in the gap.",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.ensembleSize >= 4
      },
      bridgePages: [
        {
          id: "bridge-ood",
          kicker: "Epistemic Uncertainty",
          title: "Transitioning to Out-of-Distribution Uncertainty",
          body: "In Steps 1 and 2, Mixture Density Networks conquered multimodal ambiguity wherever training data were plentiful. Real autonomous systems face a second, equally dangerous failure mode: encountering unfamiliar states far outside the training distribution where even a rich mixture can make overconfident guesses.\n\nNext, we swap the S-curve for a split-cluster regression problem whose central interval $[-0.8, 0.8]$ contains zero observations. Instead of tracking multiple branches inside data, we will measure **epistemic uncertainty**, model disagreement that alerts a robot planner to slow down or defer control inside unseen regions. Notice on screen how the flat baseline captures irreducible sensor noise while the central peak reflects missing knowledge.",
          callout: "Moving from multimodal data scatter to epistemic disagreement inside an empty out-of-distribution gap.",
          presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.1 }
        }
      ],
      formalization: {
        label: "Ensemble Epistemic Variance",
        formula: "\\sigma^2_{\\mathrm{ep}}(x) = \\frac{1}{M - 1} \\sum_{m=1}^M \\left( \\hat{y}_m(x) - \\bar{y}(x) \\right)^2",
        note: "Epistemic uncertainty is measured by the sample variance across M independently trained ensemble members.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      }
    },
    {
      id: "bnn-kl",
      title: "Bayes-by-Backprop & KL Prior",
      body: "In Step 3, you saw how a Deep Ensemble exposes epistemic doubt by training multiple separate networks. Stay in the `Ensemble & BNN OOD` view and look at the right panel, where the dashed amber curve shows a single **Bayes-by-Backprop** variational network competing directly against the solid purple ensemble variance.\n\nRight now, the KL prior penalty sits near its floor, giving the variational posterior almost no pull toward the prior distribution $p(\\theta)$. Strengthen the BNN KL Weight control and watch how the dashed amber peak across the shaded OOD gap reshapes relative to the flat `0.05` aleatoric floor and the purple ensemble curve. Notice how tuning the prior weight trades data fidelity against smoothness and prior precision.",
      tryPrompt: "Strengthen the variational KL prior penalty on the Bayesian neural network and observe how its dashed amber variance curve reshapes across the OOD gap.",
      takeaway: "Variational BNNs trade data fit against prior KL regularization, propagating weight covariance into analytical predictive variance.",
      whyExplanation: "In variational Bayes-by-Backprop, strengthening the KL weight adds prior precision to the feature information matrix $\\Phi^\\top \\Phi$, regularizing the posterior weight covariance $\\Sigma_\\theta$ along directions unsupported by training data. Propagating $\\Sigma_\\theta$ into predictive variance $\\sigma^2_{\\mathrm{al}}(1 + \\phi(x)^\\top \\Sigma_\\theta \\phi(x))$ directly governs how conservatively the BNN flags uncertainty inside the OOD gap.",
      presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.02 },
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["bnnVar", "aleatoricVar"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Strengthen the BNN prior penalty past its minimal baseline so variational KL regularization visibly shapes the dashed amber OOD variance peak.",
        hint: "Stay in Ensemble & BNN OOD view and move the BNN KL Weight slider rightward while watching the dashed amber curve on the right panel.",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.klWeight > 0.05
      },
      formalization: {
        label: "Variational ELBO Objective",
        formula: "\\mathcal{L}_{\\mathrm{VB}} = D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta)) - \\sum_{n=1}^N \\mathbb{E}_{q_\\phi}[\\ln p(y_n \\mid x_n, \\theta)]",
        note: "Minimizing variational free energy balances expected data log-likelihood against KL complexity from the weight prior.",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "MSE Failure in Inverse Kinematics",
      question: "A robotic manipulator dataset contains both elbow-up (`+60 deg`) and elbow-down (`-60 deg`) joint solutions for the same hand target $x$. What does a standard MSE-trained network predict at $x$?",
      options: [
        "It randomly samples either `+60 deg` or `-60 deg` with equal probability",
        "It predicts the conditional mean (`0 deg`), landing straight in the invalid empty space between both valid postures",
        "It automatically fits two separate Gaussian peaks once the network has two hidden layers",
        "It refuses to output a prediction until epistemic uncertainty is estimated"
      ],
      correctIndex: 1,
      hint: "Remember what summary statistic minimizes expected squared distance to a multimodal conditional distribution.",
      explanation: "Least-squares regression is uniquely minimized by the conditional expectation $\\mathbb{E}[t \\mid x]$. Averaging `+60 deg` and `-60 deg` yields `0 deg`, an invalid posture that misses the target completely."
    },
    {
      id: "q2",
      title: "MDN Softmax Gating Weights",
      question: "How does a Mixture Density Network decide which of its $K$ Gaussian branches should dominate at a given input location $x$?",
      options: [
        "It fixes constant global prior weights independent of $x$ before training begins",
        "It drops any component whose standard deviation falls below the sensor noise floor",
        "It outputs input-dependent mixing coefficients $\\pi_k(x)$ through a softmax head so they stay nonnegative and sum to `1` at every $x$",
        "It runs k-means clustering at test time to pick the closest training point"
      ],
      correctIndex: 2,
      hint: "Look at the dependence on $x$ inside $p(t \\mid x) = \\sum_k \\pi_k(x) \\mathcal{N}(t \\mid \\mu_k(x), \\sigma_k^2(x))$.",
      explanation: "Mixing coefficients $\\pi_k(x)$ are predicted by the neural network as a function of $x$ and normalized via softmax, allowing branches to switch on or off smoothly across input space."
    },
    {
      id: "q3",
      title: "Why Ensembles Spike in OOD Gaps",
      question: "Why do Deep Ensemble members agree closely on the outer training clusters yet fan apart inside the empty central gap $[-0.8, 0.8]$?",
      options: [
        "Training data pins all members together near observed points, while distinct random initializations and resamples cause predictions to diverge where no observations constrain them",
        "Deep Ensembles explicitly add a hard-coded bump of variance inside $[-0.8, 0.8]$ during evaluation",
        "Each member uses a completely different test input $x$ whenever the query leaves the training clusters",
        "Ensemble members always disagree everywhere, including directly on top of noiseless training data"
      ],
      correctIndex: 0,
      hint: "Compare what constrains independently initialized networks inside data clusters versus inside an empty gap.",
      explanation: "Data supervision forces all $M$ independently initialized networks to match the observations near the clusters. In unobserved gaps, there is no data penalty to align them, so random priors drive member divergence and epistemic variance."
    },
    {
      id: "q4",
      title: "Collecting More Data in an OOD Gap",
      question: "Suppose an autonomous robot drives into the empty gap $[-0.8, 0.8]$ and collects `500` new noisy measurements using the same sensor. How do aleatoric and epistemic uncertainty inside $[-0.8, 0.8]$ change?",
      options: [
        "Aleatoric uncertainty drops to zero while epistemic uncertainty stays at its OOD peak",
        "Both aleatoric and epistemic uncertainty drop to zero because `500` samples remove all randomness",
        "Neither uncertainty changes because sensor noise and model ignorance are fixed at initialization",
        "Epistemic uncertainty shrinks sharply as data constrains the model, while aleatoric uncertainty remains at the irreducible sensor noise floor"
      ],
      correctIndex: 3,
      hint: "Recall which uncertainty comes from missing knowledge and which comes from inherent sensor randomness.",
      explanation: "Collecting data inside the gap eliminates model ignorance, collapsing epistemic variance toward zero. Inherent sensor jitter is aleatoric and cannot be reduced simply by gathering more readings from the same noisy sensor."
    },
    {
      id: "q5",
      title: "Role of the KL Term in Bayes-by-Backprop",
      question: "In the variational Bayes-by-Backprop loss $\\mathcal{L}_{\\mathrm{VB}} = D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta)) - \\sum_n \\mathbb{E}_{q_\\phi}[\\ln p(y_n \\mid x_n, \\theta)]$, what happens if you set the KL term weight to zero?",
      options: [
        "The network becomes an exact full-covariance Bayesian posterior with zero approximation error",
        "The weight variances can collapse toward deterministic point estimates with no prior pull, losing Bayesian regularization",
        "The model automatically converts into a $K = 3$ Mixture Density Network",
        "Aleatoric observation noise drops identically to zero across the entire domain"
      ],
      correctIndex: 1,
      hint: "Ask what stops $q_\\phi(\\theta)$ from shrinking to a delta spike on the maximum-likelihood weights when the KL penalty disappears.",
      explanation: "Without the KL penalty anchoring $q_\\phi(\\theta)$ to prior $p(\\theta)$, minimizing expected negative log-likelihood alone pushes weight variances toward zero around a point estimate, erasing prior regularization and epistemic calibration."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-robotics",
      slideId: "intro-robotics",
      title: "Why Forward Kinematics Is Single-Valued While Inverse Kinematics Branches",
      category: "architecture",
      markdown: "Many physical forward maps $x = f(t)$, such as mapping robot joint angles $t$ to end-effector coordinates $x$, are smooth many-to-one functions. Inverting $f$ folds the graph back over itself, producing a multi-valued conditional distribution $p(t \\mid x)$ with distinct modes (elbow-up vs elbow-down, pass-left vs pass-right). Point regressors collapse these modes, whereas parametric mixtures (MDNs), normalizing flows ([Lab 2.6](#lab=probabilistic-inverse-flows-smdp)), and flow matching ([Lab 0.2](#lab=flow-matching-vs-mse)) preserve the full multimodal conditional law.",
      formula: "p(t \\mid x) = \\frac{p(x \\mid t)\\,p(t)}{\\int p(x \\mid t')\\,p(t')\\,dt'}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-scurve",
      slideId: "intro-scurve",
      title: "Proof That Squared Error Minimizers Equal the Conditional Mean",
      category: "theory",
      markdown: "Expanding expected squared error around the conditional expectation $\\bar{t}(x) = \\mathbb{E}[t \\mid x]$ yields $\\mathbb{E}[(y(x) - t)^2] = \\mathbb{E}[(y(x) - \\bar{t}(x))^2] + \\mathbb{E}[(\\bar{t}(x) - t)^2]$. The second term is irreducible conditional variance, so the unique global minimizer is $y^*(x) = \\mathbb{E}[t \\mid x]$. Equivalently, minimizing MSE corresponds to maximum likelihood under a single homoscedastic Gaussian $p(t \\mid x) = \\mathcal{N}(t \\mid y(x), \\sigma^2)$, explaining why $K = 1$ averages across empty space and inflates NLL.",
      formula: "\\arg\\min_y \\mathbb{E}_{x,t}\\!\\left[(y(x) - t)^2\\right] = \\mathbb{E}[t \\mid x]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-mdn",
      slideId: "intro-mdn",
      title: "Parameterization and Numerical Stability of MDN Output Heads",
      category: "architecture",
      markdown: "Christopher Bishop's Mixture Density Network maps a shared hidden vector $h(x)$ to three constrained parameter groups: mixing logits $z_k^\\pi$ passed through $\\operatorname{softmax}$ so $\\sum_k \\pi_k(x) = 1$, unconstrained means $\\mu_k(x) = z_k^\\mu$, and positive standard deviations $\\sigma_k(x) = \\exp(z_k^\\sigma)$ (or softplus with a small floor $\\epsilon$ to prevent variance collapse onto single points). Training evaluates $-\\ln \\sum_k \\pi_k \\mathcal{N}(t \\mid \\mu_k, \\sigma_k^2)$ via `logsumexp` to avoid underflow in the tails.",
      formula: "\\pi_k(x) = \\frac{e^{z_k^\\pi}}{\\sum_j e^{z_j^\\pi}}, \\quad \\sigma_k(x) = \\exp(z_k^\\sigma), \\quad \\mu_k(x) = z_k^\\mu",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-aleatoric",
      slideId: "intro-aleatoric",
      title: "Law of Total Variance: Decomposing Aleatoric and Epistemic Uncertainty",
      category: "theory",
      markdown: "Given a posterior distribution $p(\\theta \\mid \\mathcal{D})$ over model parameters and a noisy predictive likelihood $p(y \\mid x, \\theta)$ with mean $\\mu_\\theta(x)$ and observation variance $\\sigma^2_\\theta(x)$, the law of total variance splits total predictive variance cleanly into two additive parts: $\\operatorname{Var}(y \\mid x, \\mathcal{D}) = \\mathbb{E}_\\theta[\\sigma^2_\\theta(x)] + \\operatorname{Var}_\\theta(\\mu_\\theta(x))$. The first term is expected irreducible aleatoric noise; the second is epistemic variance across plausible models, which shrinks toward zero as data $\\mathcal{D}$ grows dense around $x$.",
      formula: "\\operatorname{Var}(y \\mid x, \\mathcal{D}) = \\underbrace{\\mathbb{E}_\\theta[\\sigma_\\theta^2(x)]}_{\\text{Aleatoric}} + \\underbrace{\\operatorname{Var}_\\theta(\\mu_\\theta(x))}_{\\text{Epistemic}}",
      citations: ["gal2016mcdropout", "snoek2026uvafomo"]
    },
    {
      id: "dd-intro-bnn",
      slideId: "intro-bnn",
      title: "Deep Ensembles vs Variational BNNs: Multi-Modal vs Local Posterior Coverage",
      category: "systems",
      markdown: "Deep Ensembles approximate the parameter posterior with $M$ point masses located in distinct basins of the non-convex loss landscape, whereas mean-field Bayes-by-Backprop fits a single unimodal Gaussian around one local mode. Empirically, exploring multiple loss basins gives ensembles strong out-of-distribution calibration with minimal tuning, at the systems cost of storing and running $M$ models in parallel. Variational BNNs store only $2\\times$ parameters (means and log-variances) and propagate uncertainty analytically or via Monte Carlo forward passes.",
      formula: "p(y \\mid x, \\mathcal{D}) \\approx \\frac{1}{M} \\sum_{m=1}^M p(y \\mid x, \\theta_m) \\quad \\text{vs.} \\quad \\int p(y \\mid x, \\theta)\\, q_\\phi(\\theta)\\, d\\theta",
      citations: ["lippe2025uvadlc", "snoek2026uvafomo"]
    },
    {
      id: "dd-bridge-mdn",
      slideId: "bridge-mdn",
      title: "Conditional Moments of a Gaussian Mixture Distribution",
      category: "theory",
      markdown: "Even after training a $K$-component MDN, taking its overall expectation $\\mathbb{E}[t \\mid x] = \\sum_k \\pi_k(x)\\mu_k(x)$ still averages across branches and falls back into the forbidden gap! That is why downstream controllers must either pick the highest-probability mode $\\arg\\max_k \\pi_k(x)$ or draw a sample from one active component rather than computing the global mean. Meanwhile, the mixture's total variance combines within-branch scatter $\\sum_k \\pi_k \\sigma_k^2$ with between-branch separation $\\sum_k \\pi_k \\|\\mu_k - \\bar{\\mu}\\|^2$.",
      formula: "\\operatorname{Var}(t \\mid x) = \\sum_{k=1}^K \\pi_k(x)\\sigma_k^2(x) + \\sum_{k=1}^K \\pi_k(x)\\left(\\mu_k(x) - \\bar{\\mu}(x)\\right)^2",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-mdn-collapse",
      slideId: "mdn-collapse",
      title: "Geometric Mean Likelihood exp(-NLL) and Cross-Entropy Bits",
      category: "theory",
      markdown: "Because negative log-likelihood $\\mathrm{NLL} = -\\frac{1}{N} \\sum_{n=1}^N \\ln p(t_n \\mid x_n)$ is an average log-density, exponentiating its negative yields $\\exp(-\\mathrm{NLL}) = \\left(\\prod_{n=1}^N p(t_n \\mid x_n)\\right)^{1/N}$, the geometric mean predictive density assigned to true targets. Note that for continuous probability densities, $p(t_n \\mid x_n)$ can exceed `1.0` when variance is tight, making NLL negative and $\\exp(-\\mathrm{NLL}) > 1$. When $K = 1$ smears density across the S-curve gap, peak density falls sharply and $\\exp(-\\mathrm{NLL})$ drops.",
      formula: "\\exp(-\\mathrm{NLL}) = \\left(\\prod_{n=1}^N p(t_n \\mid x_n)\\right)^{1/N}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-mdn-mixture",
      slideId: "mdn-mixture",
      title: "Mode Collapse Pitfalls and Training Tricks for MDNs",
      category: "systems",
      markdown: "Training deep MDNs with raw gradient descent can suffer from **component collapse**, where one component's gating weight $\\pi_k(x)$ wins everywhere while unused components starve of gradients, or from **variance singularity**, where $\\sigma_k(x) \\to 0$ on an isolated datum. Standard remedies include initializing component biases spread across target space, clamping $\\sigma_k(x) \\ge \\sigma_{\\min}$, adding gentle entropy regularization on $\\pi_k(x)$, or using EM-style responsibility updates as in [Lab M.6](#lab=em-variational-inference-ppca).",
      formula: "\\frac{\\partial \\mathcal{L}_{\\mathrm{MDN}}}{\\partial \\mu_k(x_n)} = \\gamma_{nk} \\frac{\\mu_k(x_n) - t_n}{\\sigma_k^2(x_n)}",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-ood",
      slideId: "bridge-ood",
      title: "Why Calibrated Epistemic Detection Enables Safe Robotic Fallbacks",
      category: "systems",
      markdown: "In autonomous driving and manipulation, mistaking high epistemic ignorance for low-risk certainty leads to silent catastrophic failures outside the training distribution. Pairing calibrated epistemic uncertainty from ensembles or BNNs with Bayesian abstention thresholds ([Lab M.1](#lab=bayes-decision-kl-divergence)) or distribution-free conformal sets ([Lab 0.3](#lab=adjoints-and-conformal)) allows a planner to slow down, request human intervention, or trigger a verified fallback controller whenever test states enter an OOD gap.",
      formula: "\\sigma_{\\mathrm{ep}}(x_*) > \\tau_{\\mathrm{safe}} \\implies \\text{defer to fallback planner}",
      citations: ["snoek2026uvafomo", "lippe2025uvadlc"]
    },
    {
      id: "dd-ensemble-ood",
      slideId: "ensemble-ood",
      title: "Randomized Prior Functions and Ensemble Diversity in Data Gaps",
      category: "architecture",
      markdown: "With standard L2 weight decay alone, deep ensemble members can sometimes collapse toward similar smooth interpolations inside narrow gaps. Adding an untrainable randomized prior function $f_m(x) = g_{\\theta_m}(x) + p_m(x)$ (Osband et al.) or bootstrap resampling guarantees genuine functional diversity wherever training data is absent, ensuring the sample variance across $M$ members tracks true Bayesian posterior spread much more faithfully as $M$ grows from `2` to `8`.",
      formula: "\\bar{y}(x) = \\frac{1}{M}\\sum_{m=1}^M \\hat{y}_m(x), \\quad \\sigma^2_{\\mathrm{ep}}(x) = \\frac{1}{M-1}\\sum_{m=1}^M (\\hat{y}_m(x) - \\bar{y}(x))^2",
      citations: ["lippe2025uvadlc", "snoek2026uvafomo"]
    },
    {
      id: "dd-bnn-kl",
      slideId: "bnn-kl",
      title: "Reparameterization Trick and Closed-Form Covariance Propagation in BNNs",
      category: "theory",
      markdown: "Bayes-by-Backprop optimizes variational parameters $\\phi = (\\mu, \\rho)$ of $q_\\phi(\\theta) = \\mathcal{N}(\\mu, \\operatorname{diag}(\\sigma^2))$ with $\\sigma = \\ln(1 + e^\\rho)$ using the local reparameterization trick $\\theta = \\mu + \\sigma \\odot \\varepsilon$, $\\varepsilon \\sim \\mathcal{N}(0, I)$, so gradients pass cleanly through random draws. For last-layer or basis-function BNNs with feature vector $\\phi(x)$ and prior precision $\\lambda_{\\mathrm{KL}}$, posterior covariance $\\Sigma_\\theta = (\\sigma_{\\mathrm{al}}^{-2} \\Phi^\\top \\Phi + \\lambda_{\\mathrm{KL}} I)^{-1}$ yields analytical predictive variance $\\sigma^2_{\\mathrm{al}} + \\phi(x)^\\top \\Sigma_\\theta \\phi(x)$.",
      formula: "\\Sigma_\\theta = \\left(\\sigma_{\\mathrm{al}}^{-2}\\Phi^\\top \\Phi + \\lambda_{\\mathrm{KL}} I\\right)^{-1}, \\quad \\operatorname{Var}(y_* \\mid x_*) = \\sigma_{\\mathrm{al}}^2 + \\phi(x_*)^\\top \\Sigma_\\theta \\phi(x_*)",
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
