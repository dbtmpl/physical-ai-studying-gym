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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: MDNs & BNNs",
      body: "Standard neural networks predict one single average answer and often sound confident even when they have no idea what is happening. In this lab, you will explore two critical upgrades for safe machine learning: Mixture Density Networks that represent multiple valid robot actions at once, and Deep Ensembles plus Bayesian Neural Networks that flag unfamiliar out-of-distribution gaps.",
      callout: "Resolving ambiguous inverse problems with Mixture Density Networks, and separating aleatoric from epistemic uncertainty with Deep Ensembles and Bayes-by-Backprop.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-robotics",
      kicker: "Ambiguous Inverse Mappings",
      title: "1. Robot Arms, Steering & Ambiguous Inverses",
      body: "Start with a familiar reach across a table around a central pillar. You can bend your elbow left or right and still grab the exact same coffee mug. Going forward from joint angle $t$ to hand position $x$ has one unique outcome. Going backward from target $x$ to joint angle $t$ is an **inverse problem** with multiple valid solutions (**multimodal**). Averaging a left bend with a right bend sends the arm straight into the pillar, a modeling artifact we also see in [Lab 0.2](#lab=flow-matching-vs-mse) and [Lab 2.6](#lab=probabilistic-inverse-flows-smdp).\n\nLook at the left panel right now. Here 45 amber dots trace a folded S-curve where each middle coordinate $x$ matches up to three valid actions $t$. Purple shading maps the predicted density $p(t \\mid x)$, while red, blue, and green curves trace the three branches. On the right, two vertical bars compare **geometric-mean likelihood** $\\exp(-\\mathrm{NLL})$ for a single bell ($K = 1$) against a three-bell mixture ($K = 3$), where taller bars mean a better fit. Next, we see why ordinary squared error collapses into the empty gap.",
      callout: "One target position can admit several valid robot motions, so a single average action can collide with obstacles.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "intro-scurve",
      kicker: "The Folded Manifold",
      title: "2. Why Ordinary MSE Regression Collapses Into Empty Space",
      body: "Slide 1 showed an S-curve where one horizontal input $x$ admits three distinct vertical targets $t$. What happens if we try the simplest approach and train a standard network with **Mean Squared Error (MSE)** loss?\n\nMinimizing squared error is identical to fitting a single Gaussian bell ($K = 1$) around one predicted value per input. The single number that minimizes average squared distance to three branches is their **conditional mean** $\\mathbb{E}[t \\mid x]$. Gut-check a quick symmetric example: if valid steering angles are `-1` and `+1`, their average is `0`, steering straight into the obstacle. On screen now, the red curve slices straight through the forbidden empty region between the amber folds.\n\nTo score an entire probability distribution instead of one line, we minimize **Negative Log-Likelihood (NLL)**, $\\mathrm{NLL} = -\\frac{1}{N}\\sum_{n=1}^N \\ln p(t_n \\mid x_n)$, which measures average surprise over all $N$ observations (lower NLL is better, so taller $\\exp(-\\mathrm{NLL})$ bars are better). Forced to cover all three folds with one bell, $K = 1$ smears dilute blue probability over empty space and earns a short likelihood bar. Next, we swap that single bell for a flexible mixture.",
      callout: "MSE regression is locked to the conditional mean, which lands in empty forbidden space whenever targets branch.",
      presetPatch: { view: "mdn", numComponents: 1, noise: 0.05 }
    },
    {
      id: "intro-mdn",
      kicker: "Mixture Density Networks",
      title: "3. Representing Multiple Branches With Mixture Density Networks",
      body: "Slide 2 showed why one Gaussian bell cannot hug three disconnected branches at once. To fix unimodal collapse, we let the network output a menu of $K = 3$ conditional Gaussians per input, $p(t \\mid x) = \\sum_{k=1}^K \\pi_k(x)\\,\\mathcal{N}(t \\mid \\mu_k(x), \\sigma_k^2(x))$. This architecture is called a **Mixture Density Network (MDN)**.\n\nUnpack the three learned outputs for each branch $k$ at input $x$. First, a **mixing (gating) weight** $\\pi_k(x) \\in [0, 1]$, normalized by softmax so $\\sum_k \\pi_k(x) = 1$, gives the probability that branch $k$ is active. Second, a **branch mean** $\\mu_k(x)$ places the red, blue, and green curves directly onto the lower, middle, and upper S-curve folds. Third, a **branch standard deviation** $\\sigma_k(x)$ tracks local scatter around each fold.\n\nGut-check the far left edge where only one fold exists: softmax smoothly drives the two absent gates $\\pi_k(x)$ near `0` and puts nearly `1` on the active fold. Sampling one active branch yields a valid, collision-free action and drives the purple $K = 3$ likelihood bar much higher. Next, we leave crowded data behind and ask how models recognize unfamiliar territory.",
      callout: "Predicting input-dependent weights, centers, and widths lets an MDN represent every valid branch without averaging them.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 }
    },
    {
      id: "intro-aleatoric",
      kicker: "Uncertainty Decomposition",
      title: "4. Separating Sensor Noise From Model Ignorance",
      body: "Slides 1 through 3 handled ambiguity inside crowded data, yet robots also enter unfamiliar regions with zero training examples. Look at the split-cluster plot on the left: 18 red dots sit on the outer flanks, while the shaded central **out-of-distribution (OOD) gap** $[-0.8, 0.8]$ holds no training points at all. By the law of total variance, total predictive variance splits cleanly into two parts: $\\operatorname{Var}(y \\mid x, \\mathcal{D}) = \\sigma^2_{\\mathrm{al}}(x) + \\sigma^2_{\\mathrm{ep}}(x)$.\n\nFirst is **aleatoric uncertainty** $\\sigma^2_{\\mathrm{al}}$ (from Latin *alea*, meaning dice). This is irreducible physical jitter built into the sensor or environment. Even collecting a million readings on the red clusters never removes it, leaving the flat `0.05` floor on the right panel.\n\nSecond is **epistemic uncertainty** $\\sigma^2_{\\mathrm{ep}}$ (from Greek *episteme*, meaning knowledge). This is model ignorance caused by missing data. Notice the contrast: epistemic variance stays tiny near the red dots, blooms sharply across the empty gap $[-0.8, 0.8]$, and shrinks whenever new readings arrive there. Next, we compare two practical neural methods that expose this epistemic doubt.",
      callout: "Aleatoric noise stays flat even inside dense data, whereas epistemic ignorance spikes inside unobserved gaps.",
      presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.1 }
    },
    {
      id: "intro-bnn",
      kicker: "Deep Ensembles & BNNs",
      title: "5. Deep Ensembles vs. Bayes-by-Backprop",
      body: "Slide 4 separated irreducible sensor noise from model ignorance inside data gaps. How do real deep-learning systems actually measure that ignorance? This lab compares two widely used methods on the split-cluster problem.\n\nThe first approach, **Deep Ensembles**, trains $M$ separate neural networks from different random initial weights and bootstrap data draws. On the left panel, thin purple member curves agree tightly on the red clusters where data pins them down, yet fan apart across $[-0.8, 0.8]$. Their disagreement creates the tall solid purple variance spike on the right.\n\nThe second approach, **Bayes-by-Backprop**, keeps one single variational **Bayesian Neural Network (BNN)** that learns a Gaussian mean and variance for every weight $\\theta$. Training balances data fit against a **KL prior penalty** $D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta))$ that pulls unconstrained weights toward a smooth prior, producing the dashed amber curve. Deep Ensembles are simple and strong at $M$-times the training cost, while BNNs compress uncertainty into one network via a factorized weight approximation. Next, take control of both views.",
      callout: "Ensemble disagreement and variational weight variance both spike inside the OOD gap while hugging the aleatoric floor on data.",
      presetPatch: { view: "ood", ensembleSize: 8, klWeight: 0.1 }
    }
  ],

  steps: [
    {
      id: "mdn-collapse",
      title: "Unimodal MSE Collapse",
      body: "Begin with the three-component MDN hugging all three folds of the amber S-curve. Dark purple density sits squarely on the observations, keeping the right-hand $\\exp(-\\mathrm{NLL})$ likelihood bar tall.\n\nA teammate argues that three mixture heads are unnecessary complexity for a 1D curve, claiming a single-component MSE regressor will still follow the amber dots closely without much loss in likelihood. Test that claim directly on the folded S-curve to see where a unimodal model actually puts its prediction and probability mass.",
      tryPrompt: "Test the unimodal sufficiency claim on the folded S-curve by comparing what happens when the density head is restricted to a single Gaussian regressor.",
      takeaway: "Unimodal MSE regression averages competing target modes into invalid intermediate predictions inside empty space.",
      whyExplanation: "You just falsified the unimodal claim and triggered mode-averaging collapse, a classic neural-modeling artifact on inverse problems. Restricting the head to $K = 1$ forces the network to predict the single conditional mean $\\mathbb{E}[t \\mid x]$ across all three folds at once.\n\nThat average line slices straight through empty space between the folds. To reach the outer dots with one bell, the model must inflate its variance wildly, plunging $\\exp(-\\mathrm{NLL})$ sharply downward.",
      presetPatch: { view: "mdn", numComponents: 3, noise: 0.05 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture-k3",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Expose unimodal MSE collapse on the folded S-curve so a single mean curve cuts through empty space and conditional likelihood drops.",
        hint: "Minimizing ordinary Mean Squared Error corresponds to fitting how many Gaussian components $K$ per input $x$, and what happens to the three branches under that restriction?",
        check: (sim: LabM7Sim) => sim.view === "mdn" && sim.numComponents === 1
      },
      bridgePages: [
        {
          id: "bridge-mdn",
          kicker: "Inverse Ambiguity",
          title: "Preparing for MDN Mixture Modeling",
          body: "Before touching the controls, connect the folded S-curve to the loss function we minimize. When one input $x$ maps to three disconnected vertical branches, a single Gaussian bell cannot place sharp probability on all three at once. Minimizing squared error compromises by putting its mean in the empty middle and stretching its width to cover the outer dots.\n\nA **Mixture Density Network** breaks that compromise by predicting $K = 3$ conditional Gaussians, each with its own center $\\mu_k(x)$, width $\\sigma_k(x)$, and softmax gate $\\pi_k(x)$. Together they concentrate sharp probability onto every valid fold while leaving forbidden gaps near zero. Next, test the single-component limit to see the collapse firsthand.",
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
        question: "A self-driving policy learns from demonstrations that pass symmetrically left (`-1 rad`) or right (`+1 rad`) around a parked truck. An engineer argues that doubling the network depth will fix an MSE-trained policy so it picks one safe side. Why will deeper MSE still crash?",
        options: [
          "Regardless of network capacity, the exact global minimizer of MSE is the conditional expectation $\\mathbb{E}[t \\mid x] = 0\\text{ rad}$, driving straight into the truck between the two safe paths",
          "Deeper MSE networks suffer vanishing gradients whenever steering angles are symmetric around zero",
          "MSE loss automatically drops negative steering demonstrations whenever observation noise is nonzero",
          "Deeper MSE models shrink predicted variance to zero and memorize only the left turn"
        ],
        correctIndex: 0,
        explanation: "Because $\\mathbb{E}[(y(x) - t)^2]$ is minimized globally by $y^*(x) = \\mathbb{E}[t \\mid x]$ regardless of architecture capacity, averaging `-1 rad` and `+1 rad` still yields `0 rad`. Fixing mode averaging requires a multimodal head (MDN, flow matching, or diffusion), not extra hidden layers.",
        hint: "Does adding more neural layers change which single number minimizes average squared distance to `-1` and `+1`?"
      }
    },
    {
      id: "mdn-mixture",
      title: "Mixture Density Networks (K=3)",
      body: "In Step 1, the single red MSE line sliced helplessly through the empty middle of the S-curve while diluted blue density dragged the $\\exp(-\\mathrm{NLL})$ bar down. A unimodal regressor simply cannot place sharp probability on three separated folds at the same time.\n\nTo give a robot arm valid, collision-free inverse-kinematics targets across this entire folded manifold, restore a multi-branch conditional density head that tracks all three folds cleanly and lifts conditional likelihood sharply above the unimodal baseline.",
      tryPrompt: "Resolve the multivalued S-curve with a multimodal conditional density head so separate branches hug all three folds and conditional likelihood climbs.",
      takeaway: "Multi-component MDNs track distinct inverse branches cleanly and achieve far higher conditional likelihood than MSE.",
      whyExplanation: "Maximizing the three-component mixture log-likelihood lets each branch specialize on one S-curve fold with its own tight learned standard deviation $\\sigma_k(x)$ and softmax gate $\\pi_k(x)$.\n\nPulling probability mass out of empty gaps onto occupied amber folds slashes NLL and raises $\\exp(-\\mathrm{NLL})$ dramatically. Keep in mind the practical tradeoff: training MDNs in production requires variance floors and `logsumexp` stability to prevent component collapse.",
      presetPatch: { view: "mdn", numComponents: 1, noise: 0.05 },
      visibleControls: ["view", "numComponents", "noise"],
      canvasStage: "mixture",
      visibleLayers: ["density", "points", "means"],
      focusHandles: ["noiseHandle"],
      goal: {
        prompt: "Eliminate unimodal collapse so distinct branches track all three S-curve folds and conditional likelihood climbs.",
        hint: "How many distinct vertical target branches $t$ coexist for a single horizontal input $x$ in the middle of the S-curve, and how many Gaussian components must $p(t \\mid x)$ predict to avoid averaging them?",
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
          "It prunes the two unused output heads permanently during training",
          "It inflates the observation noise parameter globally across the entire input domain",
          "Its input-dependent softmax gating weights $\\pi_k(x)$ assign near `1` to the active lower branch and near `0` to the two absent branches",
          "It sets the unused branch means $\\mu_k(x)$ equal to zero outside the middle interval"
        ],
        correctIndex: 2,
        explanation: "Because mixing coefficients $\\pi_k(x)$ depend on $x$ through a softmax layer, the network smoothly shifts probability weight onto whichever branches actually exist at each input location without changing architecture.",
        hint: "Which MDN output parameter acts as an input-dependent probability gate that sums to `1` at every $x$?"
      }
    },
    {
      id: "ensemble-ood",
      title: "Deep Ensembles in OOD Gaps",
      body: "Having handled multimodal ambiguity inside dense data, move now to the split-cluster **out-of-distribution (OOD)** problem. Here 18 red dots occupy the outer flanks while the shaded center $[-0.8, 0.8]$ holds zero training points. A tiny two-member ensemble starts with noisy, unreliable disagreement across that empty center.\n\nA colleague claims that two independently initialized networks are already enough to measure reliable epistemic uncertainty inside $[-0.8, 0.8]$, arguing that extra members barely change the variance profile. Switch into the OOD uncertainty view and test whether a richer multi-member ensemble reveals a crisp contrast between tight in-data agreement and strong OOD divergence.",
      tryPrompt: "Switch to the Ensemble & BNN OOD view and test a richer multi-member ensemble to reveal clear epistemic divergence across the empty central gap.",
      takeaway: "Independently initialized deep ensemble members agree on observed data yet diverge inside OOD gaps, exposing epistemic uncertainty.",
      whyExplanation: "Each ensemble member starts from a distinct random initialization and bootstrap draw of the 18 training points. Data pins all members tightly together near the outer clusters, keeping in-distribution disagreement small.\n\nInside the unobserved interval $[-0.8, 0.8]$, different random priors pull member curves apart and stabilize the sample variance $\\sigma^2_{\\mathrm{ep}}(x)$ well above the `0.05` aleatoric floor, at the systems tradeoff of $M$-times training and inference cost.",
      presetPatch: { view: "mdn", numComponents: 3, ensembleSize: 2, klWeight: 0.02 },
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["ensembleBand", "memberPreds", "oodGap"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Inspect the split-cluster OOD gap with a sufficiently rich deep ensemble to expose clear epistemic divergence across the empty center.",
        hint: "Why does a two-member sample produce a noisy estimate of $\\sigma^2_{\\mathrm{ep}}(x) = \\frac{1}{M-1}\\sum_{m=1}^M (\\hat{y}_m(x) - \\bar{y}(x))^2$, and which view and ensemble richness stabilize disagreement inside $[-0.8, 0.8]$?",
        check: (sim: LabM7Sim) => sim.view === "ood" && sim.ensembleSize >= 4
      },
      bridgePages: [
        {
          id: "bridge-ood",
          kicker: "Epistemic Uncertainty",
          title: "Transitioning to Out-of-Distribution Uncertainty",
          body: "In Steps 1 and 2, Mixture Density Networks conquered multimodal ambiguity wherever training data were plentiful. Autonomous systems face a second, equally dangerous failure mode: entering unfamiliar states far outside the training distribution where even a rich mixture can make overconfident guesses.\n\nNext, we swap the S-curve for a split-cluster problem whose central interval $[-0.8, 0.8]$ contains zero observations. Instead of tracking multiple branches inside data, we will measure **epistemic uncertainty**, model disagreement that warns a planner to slow down or defer control inside unseen gaps. Notice on screen how the flat baseline tracks sensor noise while the central peak reflects missing knowledge.",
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
      body: "In Step 3, you saw a Deep Ensemble expose epistemic doubt across $[-0.8, 0.8]$ using multiple separate networks. Stay in `Ensemble & BNN OOD` view and compare the solid purple ensemble curve against the dashed amber curve of a single **Bayes-by-Backprop** variational network whose prior KL penalty currently sits near its floor (`0.02`).\n\nA student inspects $\\mathcal{L}_{\\mathrm{VB}} = D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta)) - \\sum_n \\mathbb{E}_{q_\\phi}[\\ln p(y_n \\mid x_n, \\theta)]$ and claims that keeping the KL prior weight as close to zero as possible is always superior because it maximizes data fit without prior bias. Test how moving away from that minimal prior penalty reshapes the BNN's dashed amber predictive variance across the OOD gap.",
      tryPrompt: "Test the minimal-KL claim by probing stronger variational prior regularization and observing how the BNN's dashed amber predictive variance responds across the OOD gap.",
      takeaway: "Variational BNNs trade data fidelity against prior KL regularization, propagating posterior weight covariance into analytical predictive variance.",
      whyExplanation: "In variational Bayes-by-Backprop, the KL weight controls prior precision $\\lambda_{\\mathrm{KL}}$ inside posterior covariance $\\Sigma_\\theta = (\\sigma_{\\mathrm{al}}^{-2}\\Phi^\\top \\Phi + \\lambda_{\\mathrm{KL}} I)^{-1}$. Propagating $\\Sigma_\\theta$ into predictive variance $\\sigma^2_{\\mathrm{al}} + \\phi(x)^\\top \\Sigma_\\theta \\phi(x)$ governs how conservatively the BNN flags unseen regions.\n\nVanishing KL collapses toward overconfident MLE point weights, while excessive KL underfits the observations. Tuning this tradeoff lets one network carry calibrated uncertainty without training $M$ separate copies.",
      presetPatch: { view: "ood", ensembleSize: 5, klWeight: 0.02 },
      visibleControls: ["view", "ensembleSize", "klWeight"],
      visibleLayers: ["bnnVar", "aleatoricVar"],
      focusHandles: ["ensembleHandle"],
      goal: {
        prompt: "Move the variational BNN away from its near-zero prior baseline so KL regularization visibly shapes the dashed amber OOD variance peak.",
        hint: "In $\\Sigma_\\theta = (\\sigma_{\\mathrm{al}}^{-2}\\Phi^\\top \\Phi + \\lambda_{\\mathrm{KL}} I)^{-1}$, how does strengthening the prior weight $\\lambda_{\\mathrm{KL}}$ regularize feature directions unsupported by data inside the OOD gap?",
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
      title: "Global Mean vs Mode Selection in an MDN",
      question: "You train a 2-component MDN on symmetric elbow-up (`+60 deg`) and elbow-down (`-60 deg`) robot solutions, and it fits both modes cleanly with $\\pi_1(x) = \\pi_2(x) = 0.5$. A teammate then commands the arm using the MDN's expected value $\\mathbb{E}[t \\mid x] = \\sum_k \\pi_k(x)\\mu_k(x)$. What happens and why?",
      options: [
        "The arm randomly picks either `+60 deg` or `-60 deg`, reaching the target cleanly",
        "Taking the global expectation averages the two branches back to `0 deg`, recreating the exact invalid-gap failure of MSE regression",
        "The softmax weights automatically set one branch to `1.0` whenever an expectation is evaluated",
        "The predicted variance $\\sigma_k(x)$ shifts the mean onto the closer of the two valid branches"
      ],
      correctIndex: 1,
      hint: "What value does $0.5(+60^\\circ) + 0.5(-60^\\circ)$ produce, and should a robot controller average mixture modes or pick one active component?",
      explanation: "Even a perfectly trained multimodal MDN still has global expectation $\\sum_k \\pi_k \\mu_k = 0^\\circ$ right inside the forbidden gap. Controllers must select the dominant mode $\\arg\\max_k \\pi_k(x)$ or sample from one active component instead of averaging branches."
    },
    {
      id: "q2",
      title: "MDN Variance Floors and Parameterization",
      question: "When building a Mixture Density Network output head, why do engineers parameterize branch scales via $\\sigma_k(x) = \\operatorname{softplus}(z_k^\\sigma) + \\sigma_{\\min}$ instead of raw unconstrained linear outputs?",
      options: [
        "To force all $K$ Gaussian components to share one identical homoscedastic variance",
        "To guarantee that $\\sum_{k=1}^K \\sigma_k(x) = 1$ at every input coordinate $x$",
        "To enforce strict positivity and prevent variance singularity where one component collapses onto a single data point ($\\sigma_k \\to 0$) and drives NLL to $-\\infty$",
        "To make mixture negative log-likelihood strictly convex in all network weights"
      ],
      correctIndex: 2,
      hint: "What happens to $\\mathcal{N}(t_n \\mid \\mu_k, \\sigma_k^2) = (2\\pi \\sigma_k^2)^{-1/2} \\exp(-(t_n - \\mu_k)^2/(2\\sigma_k^2))$ if $\\mu_k = t_n$ and $\\sigma_k \\to 0^+$?",
      explanation: "A Gaussian density evaluated right at its own center scales as $1/\\sigma_k \\to +\\infty$ as $\\sigma_k \\to 0^+$. Without a positive parameterization and minimum variance floor $\\sigma_{\\min}$, gradient descent can collapse a single component onto an isolated datum and blow up gradients."
    },
    {
      id: "q3",
      title: "Deep Ensembles vs Mean-Field BNNs",
      question: "Why do Deep Ensembles often deliver stronger out-of-distribution uncertainty detection than a single mean-field Bayes-by-Backprop BNN on non-convex neural networks, and what systems price do they pay?",
      options: [
        "Ensembles sample $M$ distinct basins of the non-convex loss landscape rather than fitting one unimodal factorized Gaussian around a single local mode, at the cost of $M$-times training and inference compute",
        "Ensembles eliminate aleatoric observation noise completely, whereas BNNs can only measure aleatoric jitter",
        "Ensembles compute exact analytical Cholesky posteriors over all layers, whereas BNNs require zero prior regularization",
        "BNNs cannot change predictive variance inside OOD gaps, whereas ensembles add a fixed constant variance everywhere"
      ],
      correctIndex: 0,
      hint: "How does multi-basin posterior coverage across $M$ independent models compare against one factorized Gaussian $q_\\phi(\\theta)$ centered at a single local mode?",
      explanation: "Independently initialized ensemble members land in distinct functional basins that agree on observed data yet diverge strongly in OOD gaps. Mean-field BNNs store only $2\\times$ parameters instead of $M\\times$, but their unimodal factorized weight approximation captures only local mode uncertainty."
    },
    {
      id: "q4",
      title: "Collecting More Data in an OOD Gap",
      question: "Suppose an autonomous robot drives into the empty gap $[-0.8, 0.8]$ and collects `500` new noisy measurements using the exact same sensor. How do aleatoric and epistemic uncertainty inside $[-0.8, 0.8]$ respond?",
      options: [
        "Aleatoric uncertainty drops toward zero while epistemic uncertainty stays pinned at its OOD peak",
        "Both aleatoric and epistemic uncertainty collapse to zero because `500` samples average out all randomness",
        "Neither uncertainty changes because both sensor noise and model priors are frozen before deployment",
        "Epistemic uncertainty shrinks sharply as observations constrain the models, while aleatoric uncertainty remains at the irreducible sensor noise floor"
      ],
      correctIndex: 3,
      hint: "Which component of $\\operatorname{Var}(y \\mid x, \\mathcal{D}) = \\sigma^2_{\\mathrm{al}}(x) + \\sigma^2_{\\mathrm{ep}}(x)$ comes from missing knowledge versus inherent sensor randomness?",
      explanation: "Gathering observations inside $[-0.8, 0.8]$ pins all ensemble members and posterior weights together, collapsing epistemic variance toward zero. Inherent sensor jitter is aleatoric and stays at the physical noise floor regardless of sample count."
    },
    {
      id: "q5",
      title: "Zero KL Weight Failure Mode in BNNs",
      question: "In Bayes-by-Backprop $\\mathcal{L}_{\\mathrm{VB}} = \\beta\\, D_{\\mathrm{KL}}(q_\\phi(\\theta) \\parallel p(\\theta)) - \\sum_n \\mathbb{E}_{q_\\phi}[\\ln p(y_n \\mid x_n, \\theta)]$, a student sets $\\beta = 0$ claiming it removes prior bias. What happens to the variational posterior $q_\\phi(\\theta)$?",
      options: [
        "It converges to the exact full-covariance Bayesian posterior with zero variational gap",
        "Without prior KL pull, minimizing expected negative log-likelihood shrinks weight variances toward zero around a deterministic MLE point estimate, destroying epistemic uncertainty",
        "It automatically spreads weight variance uniformly across all OOD gaps",
        "It doubles the aleatoric observation noise floor across the entire domain"
      ],
      correctIndex: 1,
      hint: "If $\\beta = 0$, what stops $q_\\phi(\\theta)$ from collapsing into a Dirac spike right on the maximum-likelihood weights $\\hat{\\theta}_{\\mathrm{MLE}}$?",
      explanation: "With $\\beta = 0$, expected data log-likelihood is maximized by putting `100%` of probability mass onto the single highest-likelihood weight vector $\\hat{\\theta}_{\\mathrm{MLE}}$. Weight variances collapse toward zero and epistemic OOD calibration vanishes."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-robotics",
      slideIds: ["intro-0-overview", "intro-robotics"],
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
