import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow
} from "../../components/canvasPrimitives";
import {
  computeDecisionKl,
  type DecisionKlResult
} from "../../sim/mlTheoryCore";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export interface LabM1Sim {
  view: "kl" | "bayes" | "mi";
  muQ: number;
  sigmaQ: number;
  lambdaReject: number;
  l12: number;
  l21: number;
  pi1: number;
  rho: number;
  animTime: number;
  lastParamView: string;
  lastParamMuQ: number;
  lastParamSigmaQ: number;
  lastParamLambdaReject: number;
  lastParamL12: number;
  lastParamL21: number;
  lastParamPi1: number;
  lastParamRho: number;
  cachedKlKey?: string;
  cachedKlLeftInner?: SafeRect;
}

const M1_PANEL_OPTS = {
  pad: 6,
  gap: 10,
  leftFrac: 0.55,
  topFrac: 0.55,
  minSideBySideW: 460
} as const;

const KL_LEFT_TITLE = "Bimodal Target vs Gaussian";

function syncSimWithParams(sim: LabM1Sim, params: LabParams) {
  const pView = String(params.view ?? "kl") as LabM1Sim["view"];
  if (pView !== sim.lastParamView) {
    sim.view = pView;
    sim.lastParamView = pView;
  }
  const pMuQ = Number(params.muQ ?? 0.0);
  if (Math.abs(pMuQ - sim.lastParamMuQ) > 1e-6) {
    sim.muQ = clamp(pMuQ, -3.0, 3.0);
    sim.lastParamMuQ = pMuQ;
  }
  const pSigmaQ = Number(params.sigmaQ ?? 1.25);
  if (Math.abs(pSigmaQ - sim.lastParamSigmaQ) > 1e-6) {
    sim.sigmaQ = clamp(pSigmaQ, 0.2, 2.5);
    sim.lastParamSigmaQ = pSigmaQ;
  }
  const pLambda = Number(params.lambdaReject ?? 0.02);
  if (Math.abs(pLambda - sim.lastParamLambdaReject) > 1e-6) {
    sim.lambdaReject = clamp(pLambda, 0.01, 0.8);
    sim.lastParamLambdaReject = pLambda;
  }
  const pL12 = Number(params.l12 ?? 1.0);
  if (Math.abs(pL12 - sim.lastParamL12) > 1e-6) {
    sim.l12 = clamp(pL12, 0.5, 5.0);
    sim.lastParamL12 = pL12;
  }
  const pL21 = Number(params.l21 ?? 1.0);
  if (Math.abs(pL21 - sim.lastParamL21) > 1e-6) {
    sim.l21 = pL21;
    sim.lastParamL21 = pL21;
  }
  const pPi1 = Number(params.pi1 ?? 0.5);
  if (Math.abs(pPi1 - sim.lastParamPi1) > 1e-6) {
    sim.pi1 = pPi1;
    sim.lastParamPi1 = pPi1;
  }
  const pRho = Number(params.rho ?? 0.1);
  if (Math.abs(pRho - sim.lastParamRho) > 1e-6) {
    sim.rho = clamp(pRho, -0.95, 0.95);
    sim.lastParamRho = pRho;
  }
}

function approxPanelInner(box: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = box.h < 148;
  const isUltraCompact = box.h < 120;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? (isUltraCompact ? 6 : 8) : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? (isUltraCompact ? 19 : 22) : isNarrowW ? 30 : 34;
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

function getKlLeftInner(safe: SafeRect, sim?: LabM1Sim): SafeRect {
  const split = computeResponsiveTwoPanels(safe, true, true, M1_PANEL_OPTS);
  const key = `${split.left.x.toFixed(1)},${split.left.y.toFixed(1)},${split.left.w.toFixed(1)},${split.left.h.toFixed(1)}`;
  if (sim && sim.cachedKlKey === key && sim.cachedKlLeftInner) {
    return sim.cachedKlLeftInner;
  }
  return approxPanelInner(split.left);
}

function getKlPlotBox(leftInner: SafeRect) {
  const topBand = leftInner.h < 100 ? 20 : 24;
  const botBand = leftInner.h < 100 ? 12 : 16;
  const px = leftInner.x + 8;
  const py = leftInner.y + topBand;
  const pw = Math.max(30, leftInner.w - 16);
  const ph = Math.max(28, leftInner.h - topBand - botBand);
  return { px, py, pw, ph };
}

function computeKlHandle(leftInner: SafeRect, muQ: number): DragHandle {
  const { px, py, pw, ph } = getKlPlotBox(leftInner);
  const xMin = -6.0;
  const xMax = 6.0;
  const yMax = 0.55;
  const hx = px + ((muQ - xMin) / (xMax - xMin)) * pw;
  const hy = py + ph - (0.35 / yMax) * ph;
  return {
    id: "muQHandle",
    x: clamp(hx, px + 8, px + pw - 8),
    y: clamp(hy, py + 10, py + ph - 10),
    radius: 11,
    label: "Mean μq"
  };
}

export const labM1DecisionKl: LabDefinition<LabM1Sim> = {
  slug: "bayes-decision-kl-divergence",
  code: "M.1",
  pillarId: "ml_theory",
  title: "Bayesian Decision Theory, Entropy & KL Divergence",
  shortTitle: "Bayes Risk & KL",
  subtitle:
    "Why asymmetric costs create abstention zones, why entropy counts surprise, and why forward vs reverse KL split on bimodal data.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "kl-bayes",
  controlsSummary:
    "Explore forward vs reverse KL fitting on bimodal targets, Bayesian asymmetric decision risks with reject options, and 2D Gaussian mutual information.",
  landmarkPapers: ["bishop2006prml"],

  defaultParams: {
    view: "kl",
    muQ: 0.0,
    sigmaQ: 1.25,
    lambdaReject: 0.02,
    l12: 1.0,
    l21: 1.0,
    pi1: 0.5,
    rho: 0.1
  },

  initSim: (params: LabParams): LabM1Sim => {
    const view = String(params.view ?? "kl") as LabM1Sim["view"];
    const muQ = Number(params.muQ ?? 0.0);
    const sigmaQ = Number(params.sigmaQ ?? 1.25);
    const lambdaReject = Number(params.lambdaReject ?? 0.02);
    const l12 = Number(params.l12 ?? 1.0);
    const l21 = Number(params.l21 ?? 1.0);
    const pi1 = Number(params.pi1 ?? 0.5);
    const rho = Number(params.rho ?? 0.1);
    return {
      view,
      muQ,
      sigmaQ,
      lambdaReject,
      l12,
      l21,
      pi1,
      rho,
      animTime: 0,
      lastParamView: view,
      lastParamMuQ: muQ,
      lastParamSigmaQ: sigmaQ,
      lastParamLambdaReject: lambdaReject,
      lastParamL12: l12,
      lastParamL21: l21,
      lastParamPi1: pi1,
      lastParamRho: rho
    };
  },

  stepSim: (sim: LabM1Sim, dt: number, params: LabParams) => {
    syncSimWithParams(sim, params);
    sim.animTime += dt;
  },

  resetSim: (sim: LabM1Sim, params: LabParams) => {
    const fresh = labM1DecisionKl.initSim(params);
    Object.assign(sim, fresh);
  },

  presets: [
    {
      id: "kl-moment",
      label: "Forward KL (Moment Match)",
      description:
        "Fit a single Gaussian q to a bimodal target p by matching its global mean and variance.",
      params: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "kl-reverse",
      label: "Reverse KL (Mode Seeking)",
      description:
        "Lock onto one dominant mode of a bimodal target p, avoiding zero-density valleys.",
      params: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "bayes-symmetric",
      label: "Symmetric Bayes Risk",
      description:
        "Equal misclassification costs yielding a clean central decision boundary.",
      params: { view: "bayes", l12: 1.0, l21: 1.0, lambdaReject: 0.05, pi1: 0.5 }
    },
    {
      id: "bayes-reject",
      label: "Asymmetric Cost & Abstention",
      description:
        "High false-negative cost plus an explicit reject cost creating an abstention margin.",
      params: { view: "bayes", l12: 3.5, l21: 1.0, lambdaReject: 0.28, pi1: 0.5 }
    },
    {
      id: "mi-correlated",
      label: "2D Mutual Information",
      description:
        "Explore how high correlation shrinks conditional entropy and raises mutual information.",
      params: { view: "mi", rho: 0.85 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { label: "KL Fit", value: "kl" },
        { label: "Bayes & Reject", value: "bayes" },
        { label: "Mutual Info", value: "mi" }
      ]
    },
    {
      kind: "slider",
      key: "muQ",
      label: "Approximation Mean μq",
      min: -3.0,
      max: 3.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "kl") === "kl"
    },
    {
      kind: "slider",
      key: "sigmaQ",
      label: "Approximation Scale σq",
      min: 0.2,
      max: 2.5,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "kl") === "kl"
    },
    {
      kind: "slider",
      key: "lambdaReject",
      label: "Reject Cost λ",
      min: 0.01,
      max: 0.8,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "kl") === "bayes"
    },
    {
      kind: "slider",
      key: "l12",
      label: "Cost L(C1|C2)",
      min: 0.5,
      max: 5.0,
      step: 0.25,
      visibleWhen: (p: LabParams) => String(p.view ?? "kl") === "bayes"
    },
    {
      kind: "slider",
      key: "rho",
      label: "Correlation ρ",
      min: -0.95,
      max: 0.95,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "kl") === "mi"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Clinical Diagnostic Stakes",
      title: "1. The Medical Decision Dilemma",
      body: "Imagine a screening test for a life-threatening condition: a false negative leaves a patient untreated, while a false positive triggers an invasive biopsy. Right now, the canvas plots both class posterior curves $p(C_1 \\mid x)$ (blue) and $p(C_2 \\mid x)$ (red) over shaded decision zones, with a dashed amber threshold $1 - \\lambda$ carving out a central abstention band where the classifier refuses to guess.",
      callout:
        "Bayesian decision theory combines posterior probabilities with asymmetric loss costs $L_{ij}$ and an abstention margin.",
      presetPatch: { view: "bayes", l12: 2.5, l21: 1.0, lambdaReject: 0.18 }
    },
    {
      id: "intro-2",
      kicker: "Information Surprise",
      title: "2. Information Surprise & Shannon Entropy",
      body: "Shannon entropy $H[p] = -\\int p(x)\\ln p(x)\\,dx$ quantifies the expected surprise of a probability distribution $p(x)$ and sets the fundamental lower bound on lossless code length. On the right bar chart, $H[p]$ remains fixed for the bimodal target $p(x)$ shown on the left, while the cross-entropy $H(p,q)$ grows whenever your model $q(x)$ assigns low density to true peaks.",
      callout:
        "Notice how cross-entropy $H(p,q)$ always equals target entropy $H[p]$ plus a non-negative divergence penalty.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "intro-3",
      kicker: "Divergence Asymmetry",
      title: "3. Forward vs Reverse KL Divergence",
      body: "When fitting a unimodal Gaussian $q(x)$ to a bimodal target $p(x)$, the direction of Kullback-Leibler divergence changes everything. Forward KL $KL(p\\|q)$ averages under $p(x)$, heavily penalizing regions where $p$ is large and $q$ is small (mass-covering). Reverse KL $KL(q\\|p)$ averages under $q(x)$, penalizing $q$ wherever $p$ vanishes (mode-seeking).",
      callout:
        "The left panel shows bimodal $p(x)$ (blue), your live $q(x)$ (amber), and the moment-matched fit $q^*(x)$ (dashed purple).",
      presetPatch: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "intro-4",
      kicker: "Abstention Options",
      title: "4. Asymmetric Loss & The Reject Option",
      body: "In safety-critical autonomy and clinical triage, forcing a hard binary label when posterior confidence is ambiguous can be catastrophic. Raising the false-negative penalty $L_{12}$ shifts the boundary toward the safer class, and choosing a reject cost $\\lambda$ creates an amber abstention zone wherever $\\max_k p(C_k \\mid x) < 1 - \\lambda$.",
      callout:
        "Whenever both posteriors fall below the dashed $1 - \\lambda$ line, abstaining minimizes expected Bayes risk.",
      presetPatch: { view: "bayes", l12: 3.5, l21: 1.0, lambdaReject: 0.28 }
    },
    {
      id: "intro-5",
      kicker: "Mutual Information",
      title: "5. Joint Entropy & Mutual Information",
      body: "Mutual information $I(X;Y) = H[X] - H[X \\mid Y]$ measures how much uncertainty about variable $X$ disappears once you observe $Y$. For a correlated 2D Gaussian, the covariance ellipse on screen narrows diagonally as $|\\rho|$ increases, driving conditional entropy down and mutual information up according to $I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)$.",
      callout:
        "Tighter diagonal correlation collapses conditional uncertainty and raises mutual information toward infinity.",
      presetPatch: { view: "mi", rho: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore Forward vs Reverse KL Fit",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.25 },
      body: "Drag the amber Mean $\\mu_q$ handle across the bimodal target $p(x)$ or move the $\\mu_q$ and $\\sigma_q$ sliders. Watch the bar chart on the right: when $q(x)$ centers between both peaks and covers both tails, forward $KL(p\\|q)$ stays moderate, whereas sliding $\\mu_q$ onto one peak sharply reduces reverse $KL(q\\|p)$ while spiking forward $KL(p\\|q)$.",
      tryPrompt:
        "Slide or drag $\\mu_q$ to at least $1.0$ to lock onto the right mode and compare $KL(p\\|q)$ vs $KL(q\\|p)$.",
      whyExplanation:
        "Moving $\\mu_q \\ge 1.0$ centers $q(x)$ on one mode of $p(x)$, so $q(x)$ no longer places probability mass in the low-density central valley. That drops reverse $KL(q\\|p)$ while leaving the left mode uncovered, which visibly drives the forward $KL(p\\|q)$ bar upward.",
      takeaway:
        "Forward KL covers all modes to avoid infinite surprise, whereas reverse KL collapses onto a single high-density mode.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["kl-target", "gaussian-approx"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Adjust $\\mu_q \\ge 1.0$ to observe reverse mode-seeking behavior.",
        check: (sim) => sim.view === "kl" && sim.muQ >= 1.0
      },
      microCheck: {
        question:
          "What does forward KL divergence $KL(p\\|q)$ penalize heavily when $q$ is unimodal and $p$ is bimodal?",
        options: [
          "Regions where $q$ has non-zero density but $p$ is near zero.",
          "Regions where target density $p(x)$ is high but $q(x)$ is near zero.",
          "The mean difference between $p$ and $q$ without regard to variance.",
          "The integral of $q$ over the entire real line."
        ],
        correctIndex: 1,
        hint: "Forward KL weights the log-ratio by target density $p(x)$.",
        explanation:
          "Forward KL takes an expectation under $p(x)$, so any region where $p(x)$ is large and $q(x)$ is tiny produces a massive positive penalty $\\ln(p/q)$."
      },
      formalization: {
        label: "KL Divergence Asymmetry",
        formula: "KL(p\\|q) = \\int p(x) \\ln \\frac{p(x)}{q(x)}\\,dx \\neq KL(q\\|p)",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-2",
      title: "Cross-Entropy and Density Matching",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.25 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Bridge to Cross-Entropy",
          title: "From KL Divergence to Cross-Entropy Loss",
          body: "Because $KL(p\\|q) = H(p,q) - H[p]$ and the true data entropy $H[p]$ does not depend on the model parameters, minimizing forward KL divergence with respect to $q$ is identical to minimizing cross-entropy $H(p,q)$. Every maximum-likelihood classifier optimizes this exact objective.",
          callout:
            "Explore [Lab 0.2](#lab=flow-matching-vs-mse) to see density matching in continuous generative flows."
        }
      ],
      body: "Compare the blue $H[p]$ bar with the purple cross-entropy $H(p,q)$ bar as you tighten the approximation scale $\\sigma_q$ below $0.6$. A narrow central Gaussian leaves both outer modes of $p(x)$ unguarded in the tails, causing cross-entropy $H(p,q)$ and forward $KL(p\\|q)$ to surge well above the irreducible entropy floor $H[p]$.",
      tryPrompt:
        "Reduce the approximation scale $\\sigma_q$ below $0.6$ to observe tail under-coverage inflating cross-entropy.",
      whyExplanation:
        "Shrinking $\\sigma_q < 0.6$ concentrates $q(x)$ tightly around $\\mu_q$, stripping probability mass from the outer modes of $p(x)$. On the right chart, $H[p]$ stays anchored while both $KL(p\\|q)$ and cross-entropy $H(p,q) = H[p] + KL(p\\|q)$ jump sharply.",
      takeaway:
        "Cross-entropy equals intrinsic target entropy plus forward KL divergence, so tail under-coverage inflates training loss.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["entropy-bars"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Set approximation scale $\\sigma_q < 0.6$ to observe cross-entropy inflation.",
        check: (sim) => sim.view === "kl" && sim.sigmaQ < 0.6
      },
      formalization: {
        label: "Cross-Entropy Identity",
        formula: "H(p,q) = H[p] + KL(p\\|q)",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Asymmetric Bayes Risk & Abstention",
      presetPatch: { view: "bayes", l12: 1.0, l21: 1.0, lambdaReject: 0.02, pi1: 0.5 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Decision Bounds",
          title: "Asymmetric Costs and Conformal Refusals",
          body: "While density estimation aligns probability curves, Bayesian decision theory maps posteriors to actions under asymmetric consequence matrices $L_{ij}$. In safety-critical robotics, abstaining when posterior confidence drops mirrors conformal prediction refusal sets.",
          callout:
            "Explore [Lab 0.3](#lab=adjoints-and-conformal) for conformal prediction sets and robust adjoint bounds."
        }
      ],
      body: "Switch to the Bayes & Reject view and raise both the false-negative cost $L(C_1 \\mid C_2)$ and the reject cost $\\lambda$. As $L(C_1 \\mid C_2)$ rises, the decision boundary shifts leftward to protect the high-cost class, and an amber abstention zone opens wherever both posterior curves fall below the dashed $1 - \\lambda$ threshold.",
      tryPrompt:
        "Increase cost $L(C_1 \\mid C_2) \\ge 1.5$ and set reject cost $\\lambda > 0.1$ to activate a visible abstention band.",
      whyExplanation:
        "Raising $L(C_1 \\mid C_2)$ makes misclassifying class $C_2$ far more expensive, shifting the minimum-risk boundary toward class $C_1$. Raising $\\lambda > 0.1$ lowers the dashed confidence ceiling $1 - \\lambda$ below the crossing point of $p(C_1 \\mid x)$ and $p(C_2 \\mid x)$, opening the shaded amber reject band.",
      takeaway:
        "Asymmetric costs shift the decision threshold, while a reject option prevents costly errors by abstaining under uncertainty.",
      visibleControls: ["view", "l12", "lambdaReject"],
      visibleLayers: ["bayes-posteriors", "abstention-zones"],
      focusHandles: [],
      goal: {
        prompt: "Set cost $L(C_1 \\mid C_2) \\ge 1.5$ and reject cost $\\lambda > 0.1$ to open an abstention zone.",
        check: (sim) => sim.view === "bayes" && sim.l12 >= 1.5 && sim.lambdaReject > 0.1
      },
      microCheck: {
        question:
          "When does an abstention reject zone activate in Bayesian decision theory with reject threshold $\\lambda$?",
        options: [
          "When both posterior class probabilities exceed $0.9$.",
          "When the maximum posterior probability falls below $1 - \\lambda$.",
          "When the loss matrix is completely symmetric.",
          "When prior probabilities are uniform."
        ],
        correctIndex: 1,
        hint: "Compare the highest posterior probability against $1 - \\lambda$.",
        explanation:
          "With a symmetric $0$-$1$ base loss and reject cost $\\lambda$, abstaining incurs lower expected risk than either class decision whenever $\\max_k p(C_k \\mid x) < 1 - \\lambda$."
      },
      formalization: {
        label: "Bayes Decision Rule with Reject",
        formula: "R(\\alpha_i \\mid x) = \\sum_j L_{ij}\\, p(C_j \\mid x), \\quad \\max_k p(C_k \\mid x) < 1 - \\lambda",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Mutual Information in Correlated Spaces",
      presetPatch: { view: "mi", rho: 0.1 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Bridge to Multivariate Information",
          title: "Differential Entropy and Correlation",
          body: "Information theory extends smoothly from one-dimensional densities to joint continuous spaces. Mutual information $I(X;Y)$ measures shared statistical dependence, linking differential entropy reductions directly to the correlation coefficient $\\rho$ in bivariate Gaussians.",
          callout:
            "Inspect how correlation squeezes the 2D covariance ellipse into a tight diagonal ridge."
        }
      ],
      body: "Switch to the Mutual Info view and sweep correlation $\\rho$ from near zero above $0.7$. At $\\rho = 0$, the joint covariance contour is nearly circular and knowing $Y$ tells you nothing about $X$; as $\\rho$ climbs toward $0.95$, the ellipse tilts and collapses along the diagonal, causing mutual information $I(X;Y)$ to rise logarithmically.",
      tryPrompt:
        "Increase correlation $|\\rho| \\ge 0.7$ to collapse conditional uncertainty and boost mutual information.",
      whyExplanation:
        "Increasing $|\\rho| \\ge 0.7$ concentrates joint probability mass along a diagonal axis on the canvas, shrinking conditional variance $\\sigma_{X\\mid Y}^2 = \\sigma_X^2(1 - \\rho^2)$. Because $I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)$, the flattened ellipse directly corresponds to higher mutual information.",
      takeaway:
        "Stronger correlation collapses conditional entropy along the diagonal, increasing mutual information logarithmically.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["correlation-ellipse"],
      focusHandles: [],
      goal: {
        prompt: "Set correlation magnitude $|\\rho| \\ge 0.7$ to observe high mutual information.",
        check: (sim) => sim.view === "mi" && Math.abs(sim.rho) >= 0.7
      },
      formalization: {
        label: "Gaussian Mutual Information",
        formula: "I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "KL Divergence Asymmetry",
      question:
        "Why is Kullback-Leibler divergence asymmetric, so that $KL(p\\|q) \\neq KL(q\\|p)$ in general?",
      options: [
        "Because differential entropy is always non-negative.",
        "Because forward KL weights log-errors by target density $p(x)$, whereas reverse KL weights them by approximating density $q(x)$.",
        "Because cross-entropy is symmetric under coordinate reflection.",
        "Because continuous probabilities must integrate to one."
      ],
      correctIndex: 1,
      hint: "Examine which distribution supplies the outer expectation weight in each integral.",
      explanation:
        "Forward KL $KL(p\\|q)$ integrates under $p(x)$, penalizing regions where $p$ is high and $q$ is near zero (mass-covering). Reverse KL $KL(q\\|p)$ integrates under $q(x)$, penalizing regions where $q$ is high and $p$ is near zero (mode-seeking)."
    },
    {
      id: "q2",
      title: "Abstention Reject Option",
      question:
        "What is the primary operational purpose of introducing a reject cost $\\lambda$ in Bayesian decision theory?",
      options: [
        "To speed up covariance matrix inversion during training.",
        "To normalize posterior probabilities so they sum to $1.0$.",
        "To establish an explicit abstention zone where low-confidence predictions are deferred.",
        "To eliminate prior class probability biases."
      ],
      correctIndex: 2,
      hint: "Think about high-stakes classification when posterior probabilities hover near $0.5$.",
      explanation:
        "The reject option introduces a threshold where choosing either class carries higher expected risk than $\\lambda$, preventing confident errors in ambiguous boundary regions."
    },
    {
      id: "q3",
      title: "Cross-Entropy Identity",
      question:
        "How does cross-entropy $H(p,q)$ relate to Shannon entropy $H[p]$ and forward KL divergence $KL(p\\|q)$?",
      options: [
        "$H(p,q) = H[p] + KL(p\\|q)$",
        "$H(p,q) = KL(p\\|q) - H[p]$",
        "$H(p,q) = H[p] \\cdot KL(p\\|q)$",
        "$H(p,q) = \\frac{1}{2}(H[p] + KL(p\\|q))$"
      ],
      correctIndex: 0,
      hint: "Cross-entropy equals the true target entropy plus a non-negative divergence penalty.",
      explanation:
        "Expanding $-\\int p(x)\\ln q(x)\\,dx$ yields $-\\int p(x)\\ln p(x)\\,dx + \\int p(x)\\ln(p(x)/q(x))\\,dx = H[p] + KL(p\\|q)$."
    },
    {
      id: "q4",
      title: "Mutual Information Limit",
      question:
        "For a bivariate Gaussian distribution with correlation coefficient $\\rho$, what happens to mutual information $I(X;Y)$ as $|\\rho|$ approaches $1$?",
      options: [
        "It approaches zero.",
        "It approaches negative infinity.",
        "It approaches positive infinity.",
        "It remains constant at $1.0$."
      ],
      correctIndex: 2,
      hint: "Evaluate $-\\frac{1}{2}\\ln(1 - \\rho^2)$ as $1 - \\rho^2$ shrinks toward zero.",
      explanation:
        "As $|\\rho| \\to 1$, $1 - \\rho^2 \\to 0^+$, so $-\\frac{1}{2}\\ln(1 - \\rho^2) \\to +\\infty$ because observing $Y$ eliminates nearly all conditional uncertainty about $X$."
    },
    {
      id: "q5",
      title: "Reject-Option Decision Boundary",
      question:
        "In a two-class Bayes classifier with $0$-$1$ misclassification loss and reject cost $\\lambda = 0.25$, when should the classifier abstain rather than assign a class?",
      options: [
        "Whenever both class likelihoods are strictly positive.",
        "Whenever the prior probability of class 1 equals $0.5$.",
        "Whenever the class conditional variances are unequal.",
        "Whenever the maximum posterior probability $\\max_k p(C_k \\mid x)$ falls below $0.75$."
      ],
      correctIndex: 3,
      hint: "Compare expected $0$-$1$ error $1 - \\max_k p(C_k \\mid x)$ against the reject cost $\\lambda = 0.25$.",
      explanation:
        "Predicting the higher-posterior class incurs expected $0$-$1$ loss $1 - \\max_k p(C_k \\mid x)$. Abstaining is optimal whenever $1 - \\max_k p(C_k \\mid x) > \\lambda$, which equals $\\max_k p(C_k \\mid x) < 1 - 0.25 = 0.75$."
    }
  ],

  diveDeeper: [
    {
      id: "gibbs-inequality",
      title: "Gibbs Inequality & Non-Negativity Proof",
      category: "theory",
      markdown:
        "Applying Jensen's inequality to the strictly convex function $f(u) = -\\ln u$ shows that $KL(p\\|q) \\ge 0$ with equality if and only if $p(x) = q(x)$ almost everywhere. This guarantees that cross-entropy $H(p,q)$ is always bounded below by the true distribution's entropy $H[p]$.",
      formula: "KL(p\\|q) \\geq 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "bayes-risk-derivation",
      title: "Asymmetric Bayes Risk Derivation",
      category: "theory",
      markdown:
        "Minimizing overall expected risk requires weighting each posterior probability $p(C_j \\mid x)$ by the consequence matrix entry $L_{ij}$. When false negatives carry a much larger penalty $L_{12}$ than false positives $L_{21}$, the optimal decision threshold shifts away from the symmetric $0.5$ midpoint.",
      formula: "R(\\alpha_i \\mid x) = \\sum_j L_{ij} p(C_j \\mid x)",
      citations: ["bishop2006prml"]
    },
    {
      id: "differential-entropy",
      title: "Differential Entropy vs Discrete Entropy",
      category: "theory",
      markdown:
        "Unlike discrete Shannon entropy, continuous differential entropy $h[p]$ can become negative when a density concentrates within a narrow interval and shifts under coordinate rescaling. Relative entropy $KL(p\\|q)$, however, remains invariant under smooth invertible coordinate transformations.",
      formula: "h[p] = -\\int p(x) \\ln p(x)\\,dx",
      citations: ["bishop2006prml"]
    }
  ],

  Inspector: ({ sim, params }: LabInspectorProps<LabM1Sim>) => {
    syncSimWithParams(sim, params);
    const h = React.createElement;
    const res = computeDecisionKl({
      muQ: sim.muQ,
      sigmaQ: sim.sigmaQ,
      lambda: sim.lambdaReject,
      L12: sim.l12,
      L21: sim.l21,
      pi1: sim.pi1,
      rho: sim.rho
    });
    const isKl = sim.view === "kl";
    const isBayes = sim.view === "bayes";

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8, fontSize: 11, color: PALETTE.ink } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontWeight: 600, color: PALETTE.sub } },
        h("span", null, isKl ? "KL Divergence Metric" : isBayes ? "Bayes Risk & Reject" : "Mutual Information"),
        h("span", { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.blue } }, `View: ${sim.view.toUpperCase()}`)
      ),
      h(
        "div",
        {
          style: {
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`,
            borderRadius: 6,
            padding: 8,
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6
          }
        },
        isKl
          ? [
              h("div", { key: "m1", style: { color: PALETTE.mute } }, "Mean μq"),
              h("div", { key: "m2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.muQ.toFixed(2)),
              h("div", { key: "s1", style: { color: PALETTE.mute } }, "Scale σq"),
              h("div", { key: "s2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.sigmaQ.toFixed(2)),
              h("div", { key: "kl1", style: { color: PALETTE.mute } }, "KL(p||q)"),
              h("div", { key: "kl2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.klPQ.toFixed(3)),
              h("div", { key: "klq1", style: { color: PALETTE.mute } }, "KL(q||p)"),
              h("div", { key: "klq2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.klQP.toFixed(3))
            ]
          : isBayes
          ? [
              h("div", { key: "b1", style: { color: PALETTE.mute } }, "Bayes Risk"),
              h("div", { key: "b2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.bayes.bayesRisk.toFixed(3)),
              h("div", { key: "r1", style: { color: PALETTE.mute } }, "Abstain Frac"),
              h("div", { key: "r2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, (res.bayes.abstentionFraction * 100).toFixed(1) + "%"),
              h("div", { key: "p1", style: { color: PALETTE.mute } }, "Reject λ"),
              h("div", { key: "p2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.lambdaReject.toFixed(2))
            ]
          : [
              h("div", { key: "i1", style: { color: PALETTE.mute } }, "Correlation ρ"),
              h("div", { key: "i2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.rho.toFixed(2)),
              h("div", { key: "mi1", style: { color: PALETTE.mute } }, "Mutual Info I"),
              h("div", { key: "mi2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.mutualInfo.toFixed(3))
            ]
      )
    );
  },

  getHud: (sim: LabM1Sim, params: LabParams) => {
    syncSimWithParams(sim, params);
    const res = computeDecisionKl({
      muQ: sim.muQ,
      sigmaQ: sim.sigmaQ,
      lambda: sim.lambdaReject,
      L12: sim.l12,
      L21: sim.l21,
      pi1: sim.pi1,
      rho: sim.rho
    });
    if (sim.view === "kl") {
      return [
        { label: "View", value: "KL Fit", tone: "blue" as const },
        { label: "Mean μq", value: sim.muQ.toFixed(2), tone: "amber" as const },
        { label: "Scale σq", value: sim.sigmaQ.toFixed(2), tone: "purple" as const },
        { label: "KL(p||q)", value: res.klPQ.toFixed(2), tone: "orange" as const }
      ];
    } else if (sim.view === "bayes") {
      return [
        { label: "View", value: "Bayes", tone: "blue" as const },
        { label: "Risk", value: res.bayes.bayesRisk.toFixed(2), tone: "red" as const },
        { label: "Abstain", value: (res.bayes.abstentionFraction * 100).toFixed(0) + "%", tone: "amber" as const }
      ];
    } else {
      return [
        { label: "View", value: "Mutual Info", tone: "blue" as const },
        { label: "Corr ρ", value: sim.rho.toFixed(2), tone: "purple" as const },
        { label: "Mutual Info", value: res.mutualInfo.toFixed(2), tone: "green" as const }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM1Sim>): DragHandle[] => {
    const sim = state.sim;
    syncSimWithParams(sim, state.params);
    if (sim.view !== "kl") {
      return [];
    }
    const leftInner = getKlLeftInner(safe, sim);
    return [computeKlHandle(leftInner, sim.muQ)];
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM1Sim) => {
    if (handleId === "muQHandle" && sim.view === "kl") {
      const leftInner = getKlLeftInner(ctx.safe, sim);
      const { px, pw } = getKlPlotBox(leftInner);
      const xMin = -6.0;
      const xMax = 6.0;
      const rawMu = xMin + ((ctx.x - px) / Math.max(1, pw)) * (xMax - xMin);
      const nextMu = Math.round(clamp(rawMu, -3.0, 3.0) * 20) / 20;
      sim.muQ = nextMu;
      ctx.setParam?.("muQ", nextMu);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM1Sim>) => {
    const sim = state.sim;
    syncSimWithParams(sim, state.params);

    ctx.fillStyle = PALETTE.white;
    ctx.fillRect(safe.x, safe.y, safe.w, safe.h);

    const hasTwoPanels = sim.view === "kl";
    const split = computeResponsiveTwoPanels(safe, hasTwoPanels, hasTwoPanels, M1_PANEL_OPTS);

    const leftFrame = split.left;
    const rightFrame = split.right;

    const res = computeDecisionKl({
      muQ: sim.muQ,
      sigmaQ: sim.sigmaQ,
      lambda: sim.lambdaReject,
      L12: sim.l12,
      L21: sim.l21,
      pi1: sim.pi1,
      rho: sim.rho
    });

    const leftInner = drawPanelFrame(
      ctx,
      leftFrame.x,
      leftFrame.y,
      leftFrame.w,
      leftFrame.h,
      sim.view === "kl"
        ? KL_LEFT_TITLE
        : sim.view === "bayes"
        ? "Posterior Risks & Abstention Zone"
        : "2D Gaussian Mutual Information"
    );

    if (hasTwoPanels) {
      sim.cachedKlKey = `${leftFrame.x.toFixed(1)},${leftFrame.y.toFixed(1)},${leftFrame.w.toFixed(1)},${leftFrame.h.toFixed(1)}`;
      sim.cachedKlLeftInner = leftInner;
    }

    let rightInner: SafeRect | null = null;
    if (hasTwoPanels && rightFrame) {
      rightInner = drawPanelFrame(
        ctx,
        rightFrame.x,
        rightFrame.y,
        rightFrame.w,
        rightFrame.h,
        "Entropy & Divergence Comparison"
      );
    }

    if (sim.view === "kl") {
      renderKlView(ctx, leftInner, rightInner, res, sim, state);
    } else if (sim.view === "bayes") {
      renderBayesView(ctx, leftInner, res, sim);
    } else {
      renderMiView(ctx, leftInner, res, sim);
    }
  }
};

function renderKlView(
  ctx: CanvasRenderingContext2D,
  leftInner: SafeRect,
  rightInner: SafeRect | null,
  res: DecisionKlResult,
  sim: LabM1Sim,
  state: LabRenderState<LabM1Sim>
) {
  drawPillRow(
    ctx,
    [
      { text: "p(x)", color: PALETTE.blue },
      { text: "q(x)", color: PALETTE.amber },
      { text: "q*(x)", color: PALETTE.purple }
    ],
    leftInner.x + 6,
    leftInner.y + 3,
    Math.max(40, leftInner.w - 12),
    { align: "right" }
  );

  const { px, py, pw, ph } = getKlPlotBox(leftInner);

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const xMin = -6.0;
  const xMax = 6.0;
  const yMin = 0.0;
  const yMax = 0.55;

  const toScreenX = (x: number) => px + ((x - xMin) / (xMax - xMin)) * pw;
  const toScreenY = (y: number) => py + ph - ((y - yMin) / (yMax - yMin)) * ph;

  ctx.save();
  ctx.beginPath();
  ctx.rect(px, py, pw, ph);
  ctx.clip();

  // Plot p(x) solid blue
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const sx = toScreenX(res.grid[i]);
    const sy = toScreenY(res.p[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Plot q(x) solid amber
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const sx = toScreenX(res.grid[i]);
    const sy = toScreenY(res.q[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Dashed moment-matched reference curve (muStar, sigmaStar)
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const x = res.grid[i];
    const sig = Math.max(0.1, res.sigmaStar);
    const qStar =
      Math.exp(-Math.pow(x - res.muStar, 2) / (2 * sig * sig)) /
      (sig * Math.sqrt(2 * Math.PI));
    const sx = toScreenX(x);
    const sy = toScreenY(qStar);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  // X-axis tick labels
  ctx.fillStyle = PALETTE.mute;
  ctx.font = "9px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const xv of [-4, 0, 4]) {
    ctx.fillText(String(xv), toScreenX(xv), py + ph + 2);
  }

  // Single authoritative handle matching getHandles()
  const handle = computeKlHandle(leftInner, sim.muQ);
  const isHovered = state.hoveredHandle === handle.id;
  const isActive = state.activeHandle === handle.id;
  drawDragHandle(ctx, handle, {
    hovered: isHovered,
    active: isActive,
    accent: PALETTE.amber,
    bounds: leftInner
  });

  if (rightInner) {
    const padX = Math.min(8, rightInner.w * 0.04);
    const rx = rightInner.x + padX;
    const ry = rightInner.y + 4;
    const rw = Math.max(40, rightInner.w - padX * 2);
    const rh = Math.max(32, rightInner.h - 8);

    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(rx, ry, rw, rh);

    const bars = [
      { label: "H[p]", val: res.entropyP, color: PALETTE.blue },
      { label: "H(p,q)", val: res.crossEntropy, color: PALETTE.purple },
      { label: "KL(p||q)", val: res.klPQ, color: PALETTE.amber },
      { label: "KL(q||p)", val: res.klQP, color: PALETTE.green }
    ];

    const sideMargin = Math.min(14, rw * 0.06);
    const barGap = Math.min(10, Math.max(4, rw * 0.03));
    const barW = Math.max(12, (rw - sideMargin * 2 - barGap * (bars.length - 1)) / bars.length);
    const labelBand = rh < 80 ? 15 : 20;
    const topBand = rh < 80 ? 14 : 18;
    const maxBarH = Math.max(10, rh - labelBand - topBand);
    const globalMax = Math.max(3.0, ...bars.map((b) => b.val * 1.15));

    ctx.save();
    ctx.beginPath();
    ctx.rect(rx, ry, rw, rh);
    ctx.clip();

    bars.forEach((b, idx) => {
      const bx = rx + sideMargin + idx * (barW + barGap);
      const bH = clamp((b.val / globalMax) * maxBarH, 4, maxBarH);
      const by = ry + rh - labelBand - bH;

      ctx.fillStyle = b.color;
      ctx.fillRect(bx, by, barW, bH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rh < 80 ? "8.5px ui-monospace, monospace" : "9.5px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(b.label, bx + barW * 0.5, ry + rh - labelBand * 0.5);
      ctx.fillText(b.val.toFixed(2), bx + barW * 0.5, Math.max(ry + 7, by - 7));
    });

    ctx.restore();
  }
}

function renderBayesView(
  ctx: CanvasRenderingContext2D,
  frame: SafeRect,
  res: DecisionKlResult,
  sim: LabM1Sim
) {
  const pillsH = drawPillRow(
    ctx,
    [
      { text: "p(C1|x)", color: PALETTE.blue },
      { text: "p(C2|x)", color: PALETTE.red },
      { text: `Reject 1-λ=${(1 - sim.lambdaReject).toFixed(2)}`, color: PALETTE.amber },
      { text: `Risk ${res.bayes.bayesRisk.toFixed(2)}`, color: PALETTE.ink }
    ],
    frame.x + 6,
    frame.y + 3,
    Math.max(40, frame.w - 12),
    { align: "right" }
  );

  const px = frame.x + 8;
  const py = frame.y + pillsH + 6;
  const pw = Math.max(40, frame.w - 16);
  const ph = Math.max(30, frame.h - pillsH - 20);

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const xMin = -6.0;
  const xMax = 6.0;
  const toScreenX = (x: number) => px + ((x - xMin) / (xMax - xMin)) * pw;
  const toScreenY = (y: number) => py + ph - clamp(y, 0, 1) * ph;

  ctx.save();
  ctx.beginPath();
  ctx.rect(px, py, pw, ph);
  ctx.clip();

  // Shaded decision zones
  for (let i = 0; i < res.grid.length - 1; i++) {
    const sx1 = toScreenX(res.grid[i]);
    const sx2 = toScreenX(res.grid[i + 1]);
    const dec = res.bayes.decision[i];
    ctx.fillStyle =
      dec === 0
        ? "rgba(42, 120, 214, 0.11)"
        : dec === 1
        ? "rgba(227, 73, 72, 0.11)"
        : "rgba(237, 161, 0, 0.18)";
    ctx.fillRect(sx1, py, Math.max(1, sx2 - sx1 + 0.5), ph);
  }

  // Plot pC1 and pC2
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const sx = toScreenX(res.grid[i]);
    const sy = toScreenY(res.bayes.pC1[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  ctx.strokeStyle = PALETTE.red;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const sx = toScreenX(res.grid[i]);
    const sy = toScreenY(res.bayes.pC2[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Reject threshold line at 1 - lambda
  const rejectY = toScreenY(1.0 - sim.lambdaReject);
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 1.75;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(px, rejectY);
  ctx.lineTo(px + pw, rejectY);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  ctx.fillStyle = PALETTE.mute;
  ctx.font = "9px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const xv of [-4, 0, 4]) {
    ctx.fillText(String(xv), toScreenX(xv), py + ph + 2);
  }
}

function renderMiView(
  ctx: CanvasRenderingContext2D,
  frame: SafeRect,
  res: DecisionKlResult,
  sim: LabM1Sim
) {
  const pillsH = drawPillRow(
    ctx,
    [
      { text: `Corr ρ: ${sim.rho.toFixed(2)}`, color: PALETTE.purple },
      { text: `I(X;Y): ${res.mutualInfo.toFixed(2)}`, color: PALETTE.green }
    ],
    frame.x + 6,
    frame.y + 3,
    Math.max(40, frame.w - 12),
    { align: "center" }
  );

  const px = frame.x + 8;
  const py = frame.y + pillsH + 6;
  const pw = Math.max(40, frame.w - 16);
  const ph = Math.max(30, frame.h - pillsH - 12);

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const cx = px + pw * 0.5;
  const cy = py + ph * 0.5;
  // Ensure rotated major radius stays well inside [px, py, pw, ph]
  const scaleR = Math.min(pw, ph) * 0.24;

  ctx.save();
  ctx.beginPath();
  ctx.rect(px, py, pw, ph);
  ctx.clip();

  // Subtle coordinate axes
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px + 8, cy);
  ctx.lineTo(px + pw - 8, cy);
  ctx.moveTo(cx, py + 8);
  ctx.lineTo(cx, py + ph - 8);
  ctx.stroke();

  ctx.translate(cx, cy);
  const angle = (sim.rho >= 0 ? -Math.PI / 4 : Math.PI / 4) * Math.min(1, Math.abs(sim.rho) * 1.4);
  ctx.rotate(angle);

  const majorR = scaleR * (1.05 + Math.abs(sim.rho) * 0.65);
  const minorR = scaleR * Math.max(0.18, 1.05 - Math.abs(sim.rho) * 0.82);

  ctx.fillStyle = "rgba(98, 80, 214, 0.12)";
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.ellipse(0, 0, majorR, minorR, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.restore();
}
