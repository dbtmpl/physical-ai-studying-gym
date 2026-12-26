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
  cachedKlPillsH?: number;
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
  const pLambda = Number(params.lambdaReject ?? 0.55);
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

function getKlYMax(sigmaQ: number, sigmaStar = 1.58): number {
  const qPeak = 1 / (Math.max(0.2, sigmaQ) * Math.sqrt(2 * Math.PI));
  const starPeak = 1 / (Math.max(0.2, sigmaStar) * Math.sqrt(2 * Math.PI));
  return clamp(Math.max(0.55, qPeak * 1.14, starPeak * 1.14), 0.55, 2.3);
}

function getKlPlotBox(leftInner: SafeRect, pillsH = 20) {
  const topBand = Math.max(24, pillsH + 6);
  const botBand = 18;
  const leftAxisW = 28;
  const px = leftInner.x + leftAxisW;
  const py = leftInner.y + topBand;
  const pw = Math.max(30, leftInner.w - leftAxisW - 8);
  const ph = Math.max(32, leftInner.h - topBand - botBand);
  return { px, py, pw, ph };
}

function computeKlHandle(leftInner: SafeRect, muQ: number, sigmaQ = 1.25, pillsH = 20): DragHandle {
  const { px, py, pw, ph } = getKlPlotBox(leftInner, pillsH);
  const xMin = -6.0;
  const xMax = 6.0;
  const yMax = getKlYMax(sigmaQ);
  const hVal = clamp(
    (1 / (Math.max(0.2, sigmaQ) * Math.sqrt(2 * Math.PI))) * 0.68,
    yMax * 0.28,
    yMax * 0.78
  );
  const hx = px + ((muQ - xMin) / (xMax - xMin)) * pw;
  const hy = py + ph - (hVal / yMax) * ph;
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
    lambdaReject: 0.55,
    l12: 1.0,
    l21: 1.0,
    pi1: 0.5,
    rho: 0.1
  },

  initSim: (params: LabParams): LabM1Sim => {
    const view = String(params.view ?? "kl") as LabM1Sim["view"];
    const muQ = Number(params.muQ ?? 0.0);
    const sigmaQ = Number(params.sigmaQ ?? 1.25);
    const lambdaReject = Number(params.lambdaReject ?? 0.55);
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
        "Equal misclassification costs yielding a clean central decision boundary with deferral inactive.",
      params: { view: "bayes", l12: 1.0, l21: 1.0, lambdaReject: 0.55, pi1: 0.5 }
    },
    {
      id: "bayes-reject",
      label: "Asymmetric Cost & Abstention",
      description:
        "High false-negative cost plus an explicit reject cost creating an abstention margin.",
      params: { view: "bayes", l12: 3.0, l21: 1.0, lambdaReject: 0.25, pi1: 0.5 }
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
      label: "False-Neg Cost L12",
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
      kicker: "Information Basics",
      title: "1. Surprise and Shannon Entropy",
      body: "Seeing the sun rise each morning carries almost no surprise, whereas a sudden rare storm alert carries a great deal. Information theory scores an outcome with probability $p(x)$ by its **surprise** $-\\ln p(x)$: common events give small numbers and rare events give large ones. Averaging that surprise over all outcomes produces **Shannon entropy** $H[p] = -\\int p(x)\\ln p(x)\\,dx$, which is nature's unavoidable average surprise (and minimum average code length in nats) for draws from $p$. On the left panel, solid blue $p(x)$ shows a two-peaked (bimodal) target distribution with peaks at $x = -1.5$ and $x = 1.5$. On the right panel, the blue $H[p]$ bar records that fixed baseline uncertainty.",
      callout:
        "Because $H[p]$ depends only on the true target distribution $p(x)$, no choice of model curve can push that blue bar lower.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "intro-2",
      kicker: "Model Mismatch",
      title: "2. How Entropy Connects to Cross-Entropy and KL Divergence",
      body: "Now suppose we fit that two-peaked reality $p(x)$ with a simpler single bell curve $q(x)$, drawn in solid amber with center $\\mu_q$ and spread $\\sigma_q$. When nature draws from $p(x)$ while our model scores surprise using $q(x)$, we pay **cross-entropy** $H(p,q) = -\\int p(x)\\ln q(x)\\,dx$, the purple bar on the right. Subtracting baseline entropy yields **Kullback-Leibler (KL) divergence** $KL(p \\parallel q) = H(p,q) - H[p]$, the amber bar of avoidable extra surprise caused by $q$ differing from $p$. Since $H[p]$ never moves, minimizing cross-entropy equals minimizing $KL(p \\parallel q)$.",
      callout:
        "Watch the right chart verify $H(p,q) = H[p] + KL(p \\parallel q)$ as the purple bar always sits exactly $KL(p \\parallel q)$ above blue $H[p]$.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 0.55 }
    },
    {
      id: "intro-3",
      kicker: "Divergence Asymmetry",
      title: "3. Forward Mass-Covering vs. Reverse Mode-Seeking KL",
      body: "Crucially, KL divergence is not symmetric: $KL(p \\parallel q) \\neq KL(q \\parallel p)$ because each direction averages over a different curve. **Forward KL** $KL(p \\parallel q)$ (amber bar) averages over reality $p(x)$: leaving either true peak uncovered makes $\\ln(p/q)$ explode, forcing a **mass-covering** spread across both peaks like the dashed purple moment-matched fit $q^*(x)$. **Reverse KL** $KL(q \\parallel p)$ (green bar) averages over model draws $q(x)$: putting mass in the empty valley around $x = 0$ where $p(x)$ is tiny draws a steep penalty. That drives amber $q(x)$ to collapse onto one peak in **mode-seeking** fashion.",
      callout:
        "Compare the low green $KL(q \\parallel p)$ bar when amber $q(x)$ hugs the right peak against the elevated amber $KL(p \\parallel q)$ bar.",
      presetPatch: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "intro-4",
      kicker: "High-Stakes Decisions",
      title: "4. From Probabilities to Actions: Asymmetric Loss L12 and Deferral",
      body: "Accurate probabilities only solve half the problem when errors carry unequal harm. Given biomarker score $x$, blue $p(C_1 \\mid x)$ is the chance of **Healthy** ($C_1$) and red $p(C_2 \\mid x)$ is the chance of **Disease** ($C_2$). Missing Disease incurs **false-negative cost** $L_{12} = L(C_1 \\mid C_2)$, while a false alarm costs $L_{21} = 1$ (an extra biopsy). Specialist review adds fixed **reject (deferral) cost** $\\lambda$. Class risks are $R_1(x) = L_{12} p(C_2 \\mid x)$ and $R_2(x) = L_{21} p(C_1 \\mid x)$, opening the amber deferral zone wherever $\\lambda < \\min(R_1(x), R_2(x))$.",
      callout:
        "For symmetric $0$-$1$ loss ($L_{12} = L_{21} = 1$), deferral simplifies to $\\max_k p(C_k \\mid x) < 1 - \\lambda$, matching the dashed amber reference line.",
      presetPatch: { view: "bayes", l12: 3.0, l21: 1.0, lambdaReject: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Shared Information",
      title: "5. Mutual Information: KL Divergence Against Independence",
      body: "Entropy and KL divergence extend cleanly to two continuous sensor variables $(X, Y)$ linked by linear correlation coefficient $\\rho \\in (-1, 1)$. **Mutual information** $I(X;Y) = H[X] - H[X \\mid Y] = KL(p(x,y) \\parallel p(x)p(y))$ measures how much uncertainty about $X$ disappears once you read $Y$, or equivalently how far the joint density sits from complete independence. The tilted purple contour shows the 2D Gaussian spread: at $\\rho = 0$ it is circular and $I(X;Y) = 0$. As $|\\rho|$ approaches $1$, the ellipse narrows into a diagonal ridge and $I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)$ grows rapidly.",
      callout:
        "Notice how tight diagonal correlation shrinks the conditional spread of $X$ given $Y$, pushing the green $I(X;Y)$ pill upward.",
      presetPatch: { view: "mi", rho: 0.80 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore Forward vs Reverse KL Fit",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.25 },
      body: "Amber $q(x)$ starts at $\\mu_q = 0$, straddling the low-density valley between the two blue peaks at $x = -1.5$ and $x = 1.5$. That center choice keeps forward $KL(p \\parallel q)$ moderate while forcing amber $q(x)$ to waste probability over empty space. Drag the amber Mean $\\mu_q$ handle on the plot (or slide the $\\mu_q$ slider) rightward past $1.0$ to seat $q(x)$ directly over the right peak. Compare the amber $KL(p \\parallel q)$ bar with the green $KL(q \\parallel p)$ bar as the model abandons the left peak.",
      tryPrompt:
        "Drag or slide Mean $\\mu_q$ to at least $1.0$ so $q(x)$ locks onto the right peak, then watch the green and amber KL bars split.",
      whyExplanation:
        "Because reverse KL weights $\\ln(q/p)$ by $q(x)$, vacating the empty valley around $x = 0$ trims wasted model mass and lowers the green bar. Meanwhile, forward KL weights $\\ln(p/q)$ by true density $p(x)$, so starving the uncovered peak at $x = -1.5$ makes that log-ratio blow up and drives the amber bar skyward.",
      takeaway:
        "Forward KL spreads across every true peak to avoid infinite surprise, whereas reverse KL locks onto a single high-density mode.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["kl-target", "gaussian-approx"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Adjust Mean $\\mu_q \\ge 1.0$ to trigger reverse mode-seeking behavior.",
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
          body: "When we train a classifier or generative model with maximum likelihood, we adjust $q(x)$ to push down **cross-entropy** $H(p,q) = H[p] + KL(p \\parallel q)$. Notice that the blue bar $H[p]$ stacks underneath the amber bar $KL(p \\parallel q)$ to form the purple bar $H(p,q)$. Since true data entropy $H[p]$ is fixed by nature and ignores model weights, every drop in cross-entropy comes strictly from cutting the avoidable KL gap. That turns an abstract information bound into the everyday objective minimized across modern machine learning.",
          callout:
            "Explore [Lab 0.2](#lab=flow-matching-vs-mse) to see density matching in continuous generative flows."
        }
      ],
      body: "Here $\\sigma_q = 1.25$ still spans both peaks of $p(x)$ near $x = -1.5$ and $x = 1.5$. That keeps the purple $H(p,q)$ bar fairly close to the blue $H[p]$ baseline. Now tighten the **Approximation Scale** $\\sigma_q$ slider below $0.6$ while leaving $\\mu_q$ near the middle. A skinny bell starves both outer peaks of density, so watch the purple cross-entropy bar surge far above the unmoving blue entropy floor.",
      tryPrompt:
        "Reduce Approximation Scale $\\sigma_q$ below $0.6$ to starve the outer peaks and watch purple $H(p,q)$ surge.",
      whyExplanation:
        "A Gaussian log-density falls off quadratically as $-(x - \\mu_q)^2 / (2\\sigma_q^2)$, so halving $\\sigma_q$ multiplies the surprise charged at both outer peaks at $\\pm 1.5$ by four. Blue $H[p]$ depends only on $p(x)$ and stays pinned, so every bit of that extra tail surprise flows directly into amber $KL(p \\parallel q)$ and purple $H(p,q)$.",
      takeaway:
        "Cross-entropy equals fixed target entropy plus forward KL divergence, so under-covering true tails inflates training loss.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["entropy-bars"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Set Approximation Scale $\\sigma_q < 0.6$ to observe cross-entropy inflation.",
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
      presetPatch: { view: "bayes", l12: 1.0, l21: 1.0, lambdaReject: 0.55, pi1: 0.5 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Decision Bounds",
          title: "Expected Bayes Risks and Deferral",
          body: "Fitting accurate posteriors $p(C_1 \\mid x)$ (Healthy) and $p(C_2 \\mid x)$ (Disease) tells us what is likely, yet acting requires weighing the cost of each mistake. Predicting Healthy carries expected risk $R_1(x) = L_{12} p(C_2 \\mid x)$, while predicting Disease carries $R_2(x) = L_{21} p(C_1 \\mid x)$ with $L_{21} = 1$. Introducing a specialist review option adds a third action with fixed deferral cost $\\lambda$. The optimal Bayes rule picks whichever of $R_1(x)$, $R_2(x)$, or $\\lambda$ is smallest at every biomarker score $x$.",
          callout:
            "Explore [Lab 0.3](#lab=adjoints-and-conformal) for conformal prediction sets and robust adjoint bounds."
        }
      ],
      body: "Right now this symmetric baseline sets false-negative cost $L_{12} = 1.0$ and reject cost $\\lambda = 0.55$. Because even a coin-flip point gives guessing risk $0.50 < 0.55$, deferral never pays off and there is zero amber band on screen. Raise **False-Neg Cost L12** to at least $2.5$ so missing a sick patient hurts far more than a false alarm, watching the red Disease zone expand leftward. Then lower **Reject Cost** $\\lambda$ to $0.30$ or below to make specialist review cheap enough to open an amber abstention band in the uncertain middle.",
      tryPrompt:
        "Raise False-Neg Cost L12 $\\ge 2.5$ and lower Reject Cost $\\lambda \\le 0.30$ to shift the boundary leftward and open deferral.",
      whyExplanation:
        "Multiplying $p(C_2 \\mid x)$ by $L_{12} \\ge 2.5$ inflates $R_1(x)$ everywhere Disease has non-negligible odds, so the crossover $R_1(x) = R_2(x)$ shifts leftward into lower biomarker scores. Cutting $\\lambda \\le 0.30$ drops deferral cost below $\\min(R_1(x), R_2(x))$ around that crossover, carving out the shaded amber zone where abstaining beats either guess.",
      takeaway:
        "Asymmetric false-negative costs push the decision boundary leftward to guard against missed disease, while low deferral cost $\\lambda$ creates an abstention zone.",
      visibleControls: ["view", "l12", "lambdaReject"],
      visibleLayers: ["bayes-posteriors", "abstention-zones"],
      focusHandles: [],
      goal: {
        prompt: "Set False-Neg Cost L12 $\\ge 2.5$ and Reject Cost $\\lambda \\le 0.30$ to open an abstention band.",
        check: (sim) => sim.view === "bayes" && sim.l12 >= 2.5 && sim.lambdaReject <= 0.30
      },
      microCheck: {
        question:
          "When does an abstention reject zone activate in general Bayesian decision theory with class risks $R_1(x), R_2(x)$ and reject cost $\\lambda$?",
        options: [
          "When both posterior class probabilities exceed $0.9$.",
          "When $\\lambda < \\min(R_1(x), R_2(x))$ (which simplifies to $\\max_k p(C_k \\mid x) < 1 - \\lambda$ under symmetric $0$-$1$ loss).",
          "When the loss matrix is completely symmetric.",
          "When prior probabilities are uniform."
        ],
        correctIndex: 1,
        hint: "Deferring beats guessing whenever its fixed cost $\\lambda$ is strictly lower than the smaller expected class risk.",
        explanation:
          "The Bayes rule chooses the lowest-risk action, so it defers whenever $\\lambda < \\min(R_1(x), R_2(x))$. In the special symmetric $0$-$1$ case ($L_{12} = L_{21} = 1$), $\\min(R_1, R_2) = 1 - \\max_k p(C_k \\mid x)$, giving $\\max_k p(C_k \\mid x) < 1 - \\lambda$."
      },
      formalization: {
        label: "Bayes Decision Rule with Reject",
        formula: "R(\\alpha_i \\mid x) = \\sum_j L_{ij}\\, p(C_j \\mid x), \\quad \\lambda < \\min(R_1(x), R_2(x))",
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
          title: "From 1D Entropy to 2D Sensor Correlation",
          body: "So far we measured surprise and KL divergence along a single axis $x$. In robotics and perception, we routinely track paired variables $(X, Y)$ such as two nearby sensors whose joint Gaussian distribution depends on linear correlation $\\rho$. Applying KL divergence between the true joint density $p(x,y)$ and the independent product $p(x)p(y)$ produces **mutual information** $I(X;Y) = H[X] - H[X \\mid Y]$. It counts exactly how much uncertainty about $X$ vanishes once we observe $Y$.",
          callout:
            "Watch the nearly circular contour at $\\rho = 0.1$ collapse into a narrow diagonal ridge as $|\\rho|$ increases."
        }
      ],
      body: "In the Mutual Info view, $\\rho = 0.1$ draws an almost round purple contour. Learning vertical coordinate $Y$ barely narrows where horizontal coordinate $X$ can land, keeping $I(X;Y)$ near zero. Drag the **Correlation** $\\rho$ slider so its magnitude reaches at least $0.7$ (toward $0.95$ or $-0.95$). Watch the contour tilt and squeeze along the diagonal while the green $I(X;Y)$ pill climbs steeply.",
      tryPrompt:
        "Push Correlation $\\rho$ so $|\\rho| \\ge 0.7$ and compare the squeezed diagonal ridge against the green $I(X;Y)$ pill.",
      whyExplanation:
        "In a bivariate Gaussian, observing $Y$ shrinks the conditional variance of $X$ by the exact factor $1 - \\rho^2$. Pushing $|\\rho|$ above $0.7$ cuts remaining spread more than in half, and plugging that shrinking factor into $I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)$ causes mutual information to climb steeply toward infinity as $|\\rho| \\to 1$.",
      takeaway:
        "Stronger correlation shrinks conditional variance by $1 - \\rho^2$, raising mutual information logarithmically.",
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
        "What is the primary operational purpose of introducing a reject (deferral) cost $\\lambda$ in Bayesian decision theory with unequal costs like $L_{12}$?",
      options: [
        "To speed up covariance matrix inversion during training.",
        "To normalize posterior probabilities so they sum to $1.0$.",
        "To open an abstention zone wherever deferring ($\\lambda$) carries lower expected risk than guessing either class.",
        "To eliminate prior class probability biases."
      ],
      correctIndex: 2,
      hint: "Compare the fixed deferral cost $\\lambda$ against the expected risks $R_1(x)$ and $R_2(x)$.",
      explanation:
        "The reject option introduces a third action with fixed cost $\\lambda$. Whenever $\\lambda < \\min(R_1(x), R_2(x))$, deferring to a specialist achieves strictly lower expected risk than guessing either Healthy ($C_1$) or Disease ($C_2$)."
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
        "In a two-class Bayes classifier with symmetric $0$-$1$ loss ($L_{12} = L_{21} = 1$) and reject cost $\\lambda = 0.25$, when should the classifier abstain rather than assign a class?",
      options: [
        "Whenever both class likelihoods are strictly positive.",
        "Whenever the prior probability of class 1 equals $0.5$.",
        "Whenever the class conditional variances are unequal.",
        "Whenever the maximum posterior probability $\\max_k p(C_k \\mid x)$ falls below $0.75$."
      ],
      correctIndex: 3,
      hint: "Compare expected $0$-$1$ error $1 - \\max_k p(C_k \\mid x)$ against the reject cost $\\lambda = 0.25$.",
      explanation:
        "Under symmetric $0$-$1$ loss, predicting the higher-posterior class incurs expected risk $1 - \\max_k p(C_k \\mid x)$. Abstaining beats either class whenever $\\lambda < 1 - \\max_k p(C_k \\mid x)$, which equals $\\max_k p(C_k \\mid x) < 1 - 0.25 = 0.75$."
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
    return [computeKlHandle(leftInner, sim.muQ, sim.sigmaQ, sim.cachedKlPillsH ?? 20)];
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM1Sim) => {
    if (handleId === "muQHandle" && sim.view === "kl") {
      const leftInner = getKlLeftInner(ctx.safe, sim);
      const { px, pw } = getKlPlotBox(leftInner, sim.cachedKlPillsH ?? 20);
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
  const pillsH = drawPillRow(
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
  sim.cachedKlPillsH = pillsH;

  const { px, py, pw, ph } = getKlPlotBox(leftInner, pillsH);

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const xMin = -6.0;
  const xMax = 6.0;
  const yMin = 0.0;
  const yMax = getKlYMax(sim.sigmaQ, res.sigmaStar);

  const toScreenX = (x: number) => px + ((x - xMin) / (xMax - xMin)) * pw;
  const toScreenY = (y: number) => py + ph - ((y - yMin) / (yMax - yMin)) * ph;

  // Subtle horizontal gridlines and y-axis ticks
  ctx.save();
  ctx.font = "8.5px ui-monospace, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.strokeStyle = PALETTE.soft;
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of [0, 0.5, 1]) {
    const val = yMax * frac;
    const gy = toScreenY(val);
    if (frac > 0 && frac < 1) {
      ctx.beginPath();
      ctx.moveTo(px, gy);
      ctx.lineTo(px + pw, gy);
      ctx.stroke();
    }
    ctx.fillText(frac === 0 ? "0" : val.toFixed(2), px - 4, clamp(gy, py + 4, py + ph - 3));
  }
  ctx.restore();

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
  const handle = computeKlHandle(leftInner, sim.muQ, sim.sigmaQ, pillsH);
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
    const axisGutter = 24;
    const plotX = rx + axisGutter;
    const plotW = Math.max(40, rw - axisGutter);

    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX, ry, plotW, rh);

    const bars = [
      { label: "H[p]", val: res.entropyP, color: PALETTE.blue },
      { label: "H(p,q)", val: res.crossEntropy, color: PALETTE.purple },
      { label: "KL(p||q)", val: res.klPQ, color: PALETTE.amber },
      { label: "KL(q||p)", val: res.klQP, color: PALETTE.green }
    ];

    const NICE_CEILINGS = [3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 45, 60];
    const rawMaxVal = Math.max(2.6, ...bars.map((b) => Math.max(0, b.val) * 1.16));
    const yAxisMax =
      NICE_CEILINGS.find((c) => c >= rawMaxVal) ?? Math.ceil(rawMaxVal / 10) * 10;

    const sideMargin = Math.min(12, plotW * 0.03);
    const barGap = Math.min(10, Math.max(4, plotW * 0.03));
    const barW = Math.max(12, (plotW - sideMargin * 2 - barGap * (bars.length - 1)) / bars.length);
    const slotW = barW + barGap;
    const labelBand = rh < 80 ? 18 : 22;
    const topBand = rh < 80 ? 16 : 22;
    const maxBarH = Math.max(10, rh - labelBand - topBand);
    const baseY = ry + rh - labelBand;

    let yTicks: number[];
    if (rh < 95 || maxBarH < 72) {
      yTicks =
        maxBarH < 36
          ? [0, yAxisMax]
          : [0, Math.round((yAxisMax / 2) * 10) / 10, yAxisMax];
    } else {
      const step =
        yAxisMax <= 4
          ? 1
          : yAxisMax <= 10
          ? 2
          : yAxisMax <= 16
          ? 4
          : yAxisMax <= 30
          ? 5
          : yAxisMax <= 45
          ? 10
          : 15;
      yTicks = [];
      for (let v = 0; v < yAxisMax; v += step) yTicks.push(v);
      if (yTicks[yTicks.length - 1] !== yAxisMax) yTicks.push(yAxisMax);
    }

    // Left-side y-axis tick marks and numeric labels
    ctx.fillStyle = PALETTE.mute;
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.font = "8px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tv of yTicks) {
      const ty = baseY - (tv / yAxisMax) * maxBarH;
      ctx.beginPath();
      ctx.moveTo(plotX - 2.5, ty);
      ctx.lineTo(plotX, ty);
      ctx.stroke();
      ctx.fillText(String(tv), plotX - 4, clamp(ty, ry + 5, baseY));
    }

    // Explicit unit label ("nats") on the y-axis scale
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.font = "8px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.mute;
    ctx.fillText("nats", plotX + 4, ry + 3);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, ry, plotW, rh);
    ctx.clip();

    // Moving horizontal gridlines synced to dynamic yAxisMax
    ctx.strokeStyle = PALETTE.soft;
    ctx.lineWidth = 1;
    for (const tv of yTicks) {
      if (tv === 0) continue;
      const gy = baseY - (tv / yAxisMax) * maxBarH;
      ctx.beginPath();
      ctx.moveTo(plotX + 1, gy);
      ctx.lineTo(plotX + plotW - 1, gy);
      ctx.stroke();
    }

    // Subtle dashed blue baseline pinned at H[p] (1.88 nats)
    const hpY = baseY - clamp(res.entropyP / yAxisMax, 0, 1) * maxBarH;
    ctx.save();
    ctx.strokeStyle = PALETTE.blue;
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(plotX + 2, hpY);
    ctx.lineTo(plotX + plotW - 2, hpY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    bars.forEach((b, idx) => {
      const bx = plotX + sideMargin + idx * (barW + barGap);
      const ratio = clamp(Math.max(0, b.val) / yAxisMax, 0, 1);
      const bH = b.val <= 1e-6 ? 0 : Math.max(1.5, ratio * maxBarH);
      const by = baseY - bH;

      if (bH > 0) {
        ctx.fillStyle = b.color;
        ctx.fillRect(bx, by, barW, bH);

        if (b.label === "H(p,q)" && hpY > by + 1 && hpY < baseY - 1) {
          ctx.strokeStyle = PALETTE.white;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(bx + 1, hpY);
          ctx.lineTo(bx + barW - 1, hpY);
          ctx.stroke();
        }
      }

      ctx.fillStyle = PALETTE.ink;
      const barFont =
        slotW < 42 ? "7.5px ui-monospace, monospace" : rh < 80 || plotW < 230 ? "8.5px ui-monospace, monospace" : "9.5px ui-monospace, monospace";
      ctx.font = barFont;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(b.label, bx + barW * 0.5, ry + rh - labelBand * 0.5);
      ctx.fillText(b.val.toFixed(2), bx + barW * 0.5, Math.max(ry + 11, by - 7));
    });

    ctx.restore();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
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
      { text: `Defer λ=${sim.lambdaReject.toFixed(2)}`, color: PALETTE.amber },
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

  // Symmetric 0-1 reference line at clamp(1 - lambda, 0, 1)
  const rejectY = toScreenY(clamp(1.0 - sim.lambdaReject, 0, 1));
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
  const angle = Math.abs(sim.rho) < 1e-6 ? 0 : sim.rho > 0 ? -Math.PI / 4 : Math.PI / 4;
  ctx.rotate(angle);

  const majorR = scaleR * 1.15 * Math.sqrt(1 + Math.abs(sim.rho));
  const minorR = scaleR * 1.15 * Math.sqrt(Math.max(0.04, 1 - Math.abs(sim.rho)));

  ctx.fillStyle = "rgba(98, 80, 214, 0.12)";
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.ellipse(0, 0, majorR, minorR, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.restore();
}
