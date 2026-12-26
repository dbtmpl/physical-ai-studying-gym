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
      title: "1. Surprise, Message Length, and Shannon Entropy",
      body: "Imagine checking the weather forecast every morning. Hearing that a normal sunny day arrived feels unsurprising, while hearing a sudden tornado warning carries huge surprise. Information theory turns that feeling into a number using **surprise**, written as $-\\ln p(x)$ for an event with probability $p(x)$. Common events get small surprise numbers, and rare events get large surprise numbers.\n\nWhy does that matter in practice? Suppose you send weather reports using a compact code that gives short labels to common events and long labels to rare events. The shortest possible average label length is **Shannon entropy** $H[p]$, nature's unavoidable average surprise for draws from $p(x)$. We measure it here in **nats**, the natural-logarithm unit of surprise where one nat equals about `1.44` binary yes/no **bits**. On the left, solid blue $p(x)$ shows a two-peaked target curve with peaks at $x = -1.5$ and $x = 1.5$. On the right, the blue $H[p]$ bar sits at `1.88` nats on a labeled y-axis. Because $H[p]$ depends only on reality $p(x)$, watch the y-axis numbers rescale whenever taller bars appear on the next slides while blue $H[p]$ stays anchored at `1.88` nats.",
      callout:
        "Because $H[p]$ depends only on the true distribution $p(x)$, changing your model never lowers nature's `1.88` nat baseline. Always read the y-axis ticks in nats if the chart zooms out.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "intro-2",
      kicker: "Model Mismatch",
      title: "2. From Entropy to Cross-Entropy and KL Divergence",
      body: "Slide 1 measured the unavoidable surprise built into reality $p(x)$ itself. In machine learning, we rarely know $p(x)$ directly. Instead, we fit a simpler model curve $q(x)$ to mimic it. On the left, solid amber $q(x)$ is a single bell curve whose center is $\\mu_q$ and whose width is $\\sigma_q$. It tries to represent a two-peaked reality using only one peak.\n\nWhat happens when reality generates outcomes from $p(x)$ while our model charges surprise using $q(x)$? Our average surprise becomes **cross-entropy** $H(p,q)$, shown by the purple bar on the right. Subtracting the fixed blue baseline $H[p]$ leaves **Kullback-Leibler (KL) divergence**, $KL(p \\parallel q) = H(p,q) - H[p]$, shown as the amber bar. That amber bar counts the avoidable extra surprise caused purely by mismatch between $q$ and $p$. Because we cannot change nature's $H[p]$, shrinking cross-entropy during neural network training is identical to shrinking $KL(p \\parallel q)$. Next, we will see why flipping the order of $p$ and $q$ produces completely different model fits.",
      callout:
        "Check the right bar chart: purple $H(p,q)$ always equals blue $H[p]$ plus amber $KL(p \\parallel q)$, because the dynamic y-axis rescales without clipping any bar.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 0.55 }
    },
    {
      id: "intro-3",
      kicker: "Divergence Asymmetry",
      title: "3. Forward Mass-Covering vs. Reverse Mode-Seeking KL",
      body: "Slide 2 showed that $KL(p \\parallel q)$ measures extra surprise when averaging over real data $p(x)$. Surprisingly, KL divergence is not symmetric: $KL(p \\parallel q)$ does not equal $KL(q \\parallel p)$ because each direction averages over a different curve. **Forward KL** $KL(p \\parallel q)$ (amber bar) averages over reality $p(x)$. If amber $q(x)$ leaves either blue peak uncovered, $\\ln(p/q)$ grows huge and forces a **mass-covering** fit that stretches across both peaks like dashed purple $q^*(x)$.\n\n**Reverse KL** $KL(q \\parallel p)$ (green bar) flips the perspective and averages over samples drawn from our model $q(x)$. Placing model probability in the empty valley around $x = 0$, where true density $p(x)$ is tiny, triggers a steep penalty. That drives amber $q(x)$ to collapse tightly onto one peak in **mode-seeking** style. This split matters everywhere in Physical AI: imitation learning trained with forward KL can average across two valid paths and hit the obstacle between them, whereas reverse KL commits cleanly to one path at the risk of forgetting the other. Next, we leave pure curve fitting and ask how imperfect probabilities should guide real actions.",
      callout:
        "Notice the y-axis zooming out to hold the tall amber $KL(p \\parallel q)$ bar when $q(x)$ sits on the right peak. Blue $H[p]$ looks shorter on screen only because the scale grew, yet its value stays fixed at `1.88` nats.",
      presetPatch: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "intro-4",
      kicker: "High-Stakes Decisions",
      title: "4. From Probabilities to Actions: Asymmetric Loss L12 and Deferral",
      body: "Slides 1 through 3 focused on estimating probabilities $q(x)$ that match reality $p(x)$. In medicine, autonomous driving, and robotics, good probabilities are only half the job because we still must choose an action when mistakes cause unequal harm. Consider a diagnostic test with biomarker score $x$ and two possible true states. **Class** $C_1$ (blue curve) represents a **Healthy** patient, and **Class** $C_2$ (red curve) represents a patient with **Disease**. Predicting Healthy ($C_1$) when the patient truly has Disease ($C_2$) is a **false negative**, assigned penalty $L_{12}$ because illness goes untreated. Predicting Disease ($C_2$) when the patient is Healthy ($C_1$) is a **false alarm**, assigned baseline cost $L_{21} = 1$ for an extra follow-up test.\n\nTo pick the safest action at score $x$, we compute each choice's **expected risk**, multiplying mistake penalty by the chance of that mistake. Saying Healthy risks $R_1(x) = L_{12}\\,p(C_2 \\mid x)$, while saying Disease risks $R_2(x) = L_{21}\\,p(C_1 \\mid x)$. We also add a third option: defer uncertain cases to a human specialist at fixed **reject cost** $\\lambda$. Whenever waiting costs less than either guess, the amber abstention band turns on. That simple rule connects probability theory directly to real-world safety layers such as conformal prediction in later labs, and next we extend entropy to pairs of correlated sensors.",
      callout:
        "When false-negative and false-alarm costs are equal ($L_{12} = L_{21} = 1$), deferral activates wherever the higher class probability drops below $1 - \\lambda$ (the dashed amber line).",
      presetPatch: { view: "bayes", l12: 3.0, l21: 1.0, lambdaReject: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Shared Information",
      title: "5. Mutual Information: KL Divergence Against Independence",
      body: "Slides 1 through 3 measured surprise along one variable $x$, and Slide 4 turned beliefs into safe actions. Real robots and scientific instruments read many sensors at once, so we need a way to quantify how strongly two signals $X$ and $Y$ inform each other. Their linear coupling is captured by the **correlation coefficient** $\\rho$, which lies between $-1$ and $+1$. **Mutual information** $I(X;Y)$ measures how much average uncertainty about $X$ disappears once we observe $Y$.\n\nHere is why it connects straight back to Slide 2: mutual information is simply the KL divergence between the true joint density $p(x,y)$ and the independent product $p(x)p(y)$. On screen, the tilted purple contour outlines a 2D bell shape. When $\\rho = 0$, the contour is a circle, meaning reading $Y$ tells you nothing about $X$ and $I(X;Y) = 0$. As $|\\rho|$ approaches `1`, the ellipse squeezes into a sharp diagonal ridge and $I(X;Y)$ climbs rapidly, telling designers which sensors are redundant versus complementary. Next, you will take the controls yourself across all three views.",
      callout:
        "Watch how tight diagonal coupling narrows the vertical spread of $X$ at any fixed $Y$, lifting the green $I(X;Y)$ readout in nats.",
      presetPatch: { view: "mi", rho: 0.80 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore Forward vs Reverse KL Fit",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.25 },
      body: "Now let us test the asymmetry from Slide 3 directly on the live plot. Amber $q(x)$ starts centered in the empty valley between the two blue peaks at $x = -1.5$ and $x = 1.5$. That compromise keeps forward $KL(p \\parallel q)$ moderate while forcing $q(x)$ to place probability over space where reality barely exists. On the right, read the y-axis scale in nats carefully as you explore: whenever the tallest bar grows, the axis zooms out so every bar stays unclipped.\n\nRemember that a **mode-seeking** fit focuses on one dense true peak instead of hedging across both. Use the amber Mean handle on the plot or the slider below to move $q(x)$ until it behaves like a mode-seeking fit locked onto the right peak. Watch amber $KL(p \\parallel q)$, green $KL(q \\parallel p)$, and the y-axis ticks respond while blue $H[p]$ remains anchored at `1.88` nats.",
      tryPrompt:
        "Reposition the bell curve $q(x)$ so it acts as a mode-seeking fit centered on the right peak rather than straddling the empty valley, then watch the two KL bars diverge.",
      whyExplanation:
        "You just demonstrated KL divergence asymmetry directly on a bimodal target. Moving the Gaussian onto the right peak cuts wasted model mass inside the empty valley around $x = 0$, keeping reverse $KL(q \\parallel p)$ low because it weights errors by $q(x)$. Meanwhile, forward $KL(p \\parallel q)$ weights errors by reality $p(x)$, so leaving the left peak at $x = -1.5$ uncovered drives the amber bar skyward and forces the y-axis scale in nats to zoom out while blue $H[p]$ stays at `1.88` nats.",
      takeaway:
        "Forward KL stretches across every true peak to avoid massive uncovered surprise, whereas reverse KL commits to one dense peak and ignores the other.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["kl-target", "gaussian-approx"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Create a mode-seeking fit committed to the right data mode so forward KL far exceeds reverse KL.",
        hint: "Look at where the positive blue peak sits along the horizontal axis and move the amber bell center away from the empty middle valley toward that peak.",
        check: (sim) => sim.view === "kl" && sim.muQ >= 1.0
      },
      microCheck: {
        question:
          "An autonomous robot learns from human demonstrations that pass either left or right around a pillar. Why can training a unimodal Gaussian policy with forward KL $KL(p \\parallel q)$ cause a crash?",
        options: [
          "Forward KL refuses to place any probability on the left or right trajectories.",
          "Forward KL tries to cover both separated peaks with one bell curve, placing peak probability directly in the obstacle valley between them.",
          "Forward KL minimizes the exact same objective as reverse KL when the target is bimodal.",
          "Forward KL lowers nature's Shannon entropy $H[p]$ until the obstacle disappears."
        ],
        correctIndex: 1,
        hint: "Ask where a single bell curve must sit to keep probability nonzero over two symmetric modes.",
        explanation:
          "Because forward KL averages $\\ln(p/q)$ under true demonstrations $p$, leaving either branch uncovered causes a huge penalty. A single Gaussian compromises by spanning the gap and centering its mass directly on the low-density obstacle valley between the two safe paths."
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
          title: "Why Training Loss Equals Entropy Plus Forward KL",
          body: "In Step 1, you saw shifting the center of $q(x)$ separate forward KL from reverse KL. Now connect that geometry to how neural networks actually train. When we minimize negative log-likelihood (called **cross-entropy loss**) on real data, we never compute nature's unknown entropy $H[p]$ directly. Instead, we minimize purple $H(p,q)$.\n\nBecause $H(p,q) = H[p] + KL(p \\parallel q)$, the purple bar on the right always equals the fixed blue floor (`1.88` nats) stacked under the amber mismatch bar. Every bit of loss reduction during training therefore comes strictly from narrowing the amber KL gap. Next, you will see what happens to cross-entropy loss when a centered model becomes overly confident and ignores the outer peaks.",
          callout:
            "Explore [Lab 0.2](#lab=flow-matching-vs-mse) to see why matching continuous distributions beats single-point MSE averaging."
        }
      ],
      body: "Right now, amber $q(x)$ sits centered between the peaks with a broad enough spread to touch both blue modes. That keeps purple cross-entropy $H(p,q)$ close to `2.12` nats, only slightly above the `1.88` nat entropy floor.\n\nWhat happens when a model becomes overconfident around the center and starves the outer tails of probability? Keep the model centered and change its spread until under-covering both peaks inflates cross-entropy $H(p,q)$ well above `4.0` nats. Watch the y-axis ticks in nats rescale smoothly so you can compare the soaring purple bar against the unchanged `1.88` nat blue baseline.",
      tryPrompt:
        "Keep the bell curve centered and make it overly confident so tail starvation drives cross-entropy $H(p,q)$ above `4.0` nats while $H[p]$ stays at `1.88` nats.",
      whyExplanation:
        "You just triggered **tail starvation**, the exact failure that makes overconfident classifiers suffer exploding cross-entropy loss. A Gaussian log-density falls quadratically away from its center, so narrowing the spread sharply multiplies the surprise charged at both outer peaks at $x = \\pm 1.5$. Blue $H[p]$ stays locked at `1.88` nats because true data never changed, so every extra nat of tail surprise pours straight into amber $KL(p \\parallel q)$ and purple $H(p,q)$.",
      takeaway:
        "An overconfident model that starves true data tails pays a steep cross-entropy penalty while nature's entropy floor never budges.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["entropy-bars"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Trigger severe tail starvation with a centered curve so cross-entropy exceeds `4.0` nats.",
        hint: "Leave the center near zero and tighten the Gaussian spread until both outer blue peaks sit far outside the amber bell.",
        check: (sim) => sim.view === "kl" && sim.sigmaQ < 0.6
      },
      microCheck: {
        question:
          "While tuning the model in Step 2, the blue $H[p]$ bar visibly shrank in pixel height on your screen even though its numeric value stayed at `1.88` nats. Why did that happen?",
        options: [
          "Narrowing $q(x)$ slightly reduced the randomness of the true data distribution $p(x)$.",
          "The right chart automatically zoomed out its y-axis scale in nats so taller purple and amber bars stayed unclipped.",
          "Shannon entropy depends inversely on the model variance $\\sigma_q^2$.",
          "Cross-entropy transferred probability mass out of $H[p]$ and into $KL(q \\parallel p)$."
        ],
        correctIndex: 1,
        hint: "Compare the numeric tick labels on the left edge of the bar chart before and after narrowing the model.",
        explanation:
          "Entropy $H[p]$ depends strictly on the fixed target $p(x)$, so its true value remains `1.88` nats. When tail starvation drives $H(p,q)$ upward, the y-axis ceiling expands so no bar clips, causing `1.88` nats to occupy a smaller fraction of the taller axis."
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
          title: "Turning Class Probabilities Into Safe Actions",
          body: "In Steps 1 and 2, we saw how cross-entropy and KL divergence push a model toward accurate probabilities. Now we switch to the **Bayes & Reject** view to solve the next problem: choosing an action when mistakes carry unequal harm. Blue $p(C_1 \\mid x)$ is the posterior probability of **Healthy** ($C_1$), and red $p(C_2 \\mid x)$ is the posterior probability of **Disease** ($C_2$).\n\nSaying Healthy risks $R_1(x) = L_{12}\\,p(C_2 \\mid x)$, where $L_{12}$ is the penalty for missing Disease. Saying Disease risks $R_2(x) = L_{21}\\,p(C_1 \\mid x)$, where a false alarm costs $L_{21} = 1$. Asking a human specialist costs a fixed **reject cost** $\\lambda$. The optimal Bayes rule compares all three numbers at every score $x$ and chooses whichever action yields the smallest expected cost.",
          callout:
            "Explore [Lab 0.3](#lab=adjoints-and-conformal) to see how conformal prediction builds distribution-free uncertainty sets for safe deferral."
        }
      ],
      body: "Notice the symmetric starting point on screen: missing Disease and raising a false alarm both cost `1.0`, while calling a specialist costs `0.55`. Even at the uncertain 50/50 crossing point, guessing only risks `0.50`, which is cheaper than `0.55`. As a result, no amber abstention zone appears.\n\nImagine deploying this model in a clinic where missing Disease is far worse than an extra scan, and a specialist review is cheap enough to protect borderline patients. Use the controls in this view to configure a safety-critical rule: make missing Disease carry a strongly asymmetric penalty (at least two and a half times a false alarm) AND make specialist review cheap enough to carve out an active amber deferral band around the shifted crossing point.",
      tryPrompt:
        "Configure a safety-critical classifier where missing Disease carries a severe penalty relative to a false alarm and specialist review opens an active amber abstention zone.",
      whyExplanation:
        "You just derived both halves of asymmetric Bayesian decision theory visually. Inflating the false-negative cost $L_{12}$ multiplies the risk of saying Healthy everywhere Disease is plausible, shifting the decision boundary leftward to catch more sick patients. Making the deferral cost $\\lambda$ cheaper than guessing near the crossover drops $\\lambda$ below $\\min(R_1(x), R_2(x))$, carving out the amber band where abstaining beats either class prediction.",
      takeaway:
        "Unequal mistake costs shift where you switch decisions, while an affordable deferral option opens an abstention zone around ambiguous inputs.",
      visibleControls: ["view", "l12", "lambdaReject"],
      visibleLayers: ["bayes-posteriors", "abstention-zones"],
      focusHandles: [],
      goal: {
        prompt: "Protect against missed Disease with a strongly asymmetric penalty (at least `2.5x` a false alarm) and open a visible amber deferral band.",
        hint: "Increase the false-negative penalty so the red Disease region expands leftward, then make the specialist reject cost cheaper than the risk of guessing at the crossover.",
        check: (sim) => sim.view === "bayes" && sim.l12 >= 2.5 && sim.lambdaReject <= 0.30
      },
      microCheck: {
        question:
          "When does an abstention reject zone activate in general Bayesian decision theory with class risks $R_1(x), R_2(x)$ and reject cost $\\lambda$?",
        options: [
          "Whenever both posterior probabilities rise above `0.9` simultaneously.",
          "Whenever $\\lambda < \\min(R_1(x), R_2(x))$, because calling the specialist is strictly cheaper than committing to either class.",
          "Only when the loss matrix is completely symmetric ($L_{12} = L_{21}$).",
          "Whenever class priors are uniform regardless of error costs."
        ],
        correctIndex: 1,
        hint: "The Bayes rule picks the action with the lowest expected risk among three options: Healthy, Disease, or Defer.",
        explanation:
          "At each input $x$, the Bayes rule compares $R_1(x)$, $R_2(x)$, and $\\lambda$. Deferring wins whenever $\\lambda < \\min(R_1(x), R_2(x))$. In the symmetric `0`-`1` case ($L_{12} = L_{21} = 1$), that simplifies to $\\max_k p(C_k \\mid x) < 1 - \\lambda$."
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
          title: "From One Variable to Two Coupled Sensors",
          body: "Steps 1 through 3 examined single-variable surprise, cross-entropy loss, and asymmetric actions. Real robots combine pairs of sensors $(X, Y)$ such as an accelerometer and a velocity gauge whose errors often move together. Mutual information $I(X;Y)$ reuses KL divergence from Slide 2 in two dimensions: it compares the true joint distribution $p(x,y)$ against the independent product $p(x)p(y)$.\n\nIf knowing $Y$ changes nothing about $X$, the two contours match and $I(X;Y) = 0$. If $Y$ tightly predicts $X$, conditional uncertainty collapses and $I(X;Y)$ grows large. In the next step, watch the 2D Gaussian contour reshape as linear coupling strengthens.",
          callout:
            "Remember that mutual information cares about the strength of linear coupling $|\\rho|$, not whether the two variables move together or oppositely."
        }
      ],
      body: "On screen right now, the linear correlation is nearly zero, so the purple ellipse is almost a circle. Knowing the vertical sensor reading $Y$ barely narrows down the horizontal reading $X$, keeping mutual information $I(X;Y)$ near `0.005` nats.\n\nUse the correlation control to build a strongly coupled sensor pair (either positive or negative coupling works equally well) so that observing $Y$ eliminates more than half of the conditional variance of $X$ and lifts mutual information above `0.33` nats. Notice how the ellipse squeezes tightly along a diagonal line as shared information climbs.",
      tryPrompt:
        "Create a strongly coupled sensor pair (either positive or negative) whose diagonal contour pushes mutual information $I(X;Y)$ above `0.33` nats.",
      whyExplanation:
        "You just saw why mutual information depends only on coupling magnitude $|\\rho|$ and grows steeply near perfect alignment. In a 2D Gaussian, observing $Y$ shrinks the remaining variance of $X$ by the exact factor $1 - \\rho^2$. Once more than half of that variance disappears, the logarithmic formula $-\\frac{1}{2}\\ln(1 - \\rho^2)$ rises rapidly above `0.33` nats whether the diagonal tilts upward (positive correlation) or downward (negative correlation).",
      takeaway:
        "Strong positive or negative correlation shrinks conditional variance by $1 - \\rho^2$, causing mutual information to climb steeply toward infinity.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["correlation-ellipse"],
      focusHandles: [],
      goal: {
        prompt: "Couple the two sensors strongly enough (positive or negative) that $I(X;Y)$ exceeds `0.33` nats.",
        hint: "Try moving the correlation control far toward either end of its range and watch the ellipse tilt into a narrow diagonal ridge.",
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
        "Why does swapping the arguments of KL divergence produce two different behaviors, $KL(p \\parallel q) \\neq KL(q \\parallel p)$, on a two-peaked target?",
      options: [
        "Because continuous probability densities can take negative values in the tails.",
        "Because forward KL averages $\\ln(p/q)$ under reality $p(x)$ (penalizing uncovered true peaks), while reverse KL averages under model $q(x)$ (penalizing mass placed in empty valleys).",
        "Because Shannon entropy $H[p]$ changes sign when you reverse the integration order.",
        "Because reverse KL ignores the variance of the approximating Gaussian $q(x)$."
      ],
      correctIndex: 1,
      hint: "Look at which curve multiplies the log-ratio inside each integral.",
      explanation:
        "Forward KL integrates with respect to true density $p(x)$, so missing any true peak yields a massive penalty and encourages mass-covering fits. Reverse KL integrates with respect to model $q(x)$, penalizing model mass where $p(x)$ is tiny and encouraging mode-seeking fits."
    },
    {
      id: "q2",
      title: "Why Entropy Floor Stays Fixed",
      question:
        "In the KL bar chart, you narrow the model bell curve $q(x)$ until the blue $H[p]$ bar looks much shorter on screen. What actually happened to the value of $H[p]$?",
      options: [
        "It decreased because a narrower model reduces nature's uncertainty.",
        "It turned negative once cross-entropy crossed `4.0` nats.",
        "It stayed fixed at `1.88` nats while the dynamic y-axis zoomed out to fit taller mismatch bars.",
        "It shifted entirely into mutual information $I(X;Y)$."
      ],
      correctIndex: 2,
      hint: "Check whether the formula for $H[p]$ contains $q(x)$ anywhere, and notice the numeric y-axis ticks.",
      explanation:
        "Shannon entropy $H[p] = -\\int p(x)\\ln p(x)\\,dx$ depends solely on reality $p(x)$, so it stays constant at `1.88` nats. Tall cross-entropy bars cause the y-axis ceiling in nats to scale upward, making `1.88` nats appear visually shorter against a larger axis."
    },
    {
      id: "q3",
      title: "Cross-Entropy Decomposition",
      question:
        "When training a model with cross-entropy loss $H(p,q)$, why does minimizing $H(p,q)$ automatically minimize forward KL divergence $KL(p \\parallel q)$?",
      options: [
        "Because $H(p,q) = H[p] + KL(p \\parallel q)$ and nature's entropy $H[p]$ does not depend on model parameters.",
        "Because $H(p,q) = KL(p \\parallel q) - H[p]$ and $H[p]$ is always zero.",
        "Because minimizing cross-entropy drives $KL(q \\parallel p)$ to infinity.",
        "Because cross-entropy ignores both peaks when data is bimodal."
      ],
      correctIndex: 0,
      hint: "Split $-\\int p(x)\\ln q(x)\\,dx$ by adding and subtracting $\\ln p(x)$.",
      explanation:
        "Cross-entropy decomposes identically into $H[p] + KL(p \\parallel q)$. Because $H[p]$ is independent of model weights, its gradient is zero, so every improvement in cross-entropy strictly reduces forward KL divergence."
    },
    {
      id: "q4",
      title: "Negative Correlation and Mutual Information",
      question:
        "Suppose two sensors have correlation $\\rho = -0.85$ instead of $\\rho = +0.85$. How does mutual information $I(X;Y)$ compare between the two cases?",
      options: [
        "It becomes negative because the slope of the diagonal is negative.",
        "It drops to zero because opposite movements cancel out.",
        "It is identical and strictly positive, because both couplings shrink conditional variance by the same factor $1 - \\rho^2$.",
        "It doubles because negative correlation stores twice as many bits per nat."
      ],
      correctIndex: 2,
      hint: "Check how the sign of $\\rho$ enters $-\\frac{1}{2}\\ln(1 - \\rho^2)$.",
      explanation:
        "Mutual information measures how much knowing $Y$ shrinks uncertainty about $X$. Squaring $\\rho$ removes the sign, so $\\rho = -0.85$ and $\\rho = +0.85$ produce the exact same strictly positive value of $I(X;Y)$."
    },
    {
      id: "q5",
      title: "Asymmetric Cost and Deferral",
      question:
        "In a medical screening test with Healthy ($C_1$) and Disease ($C_2$), suppose missing Disease costs $L_{12} = 4$ while a false alarm costs $L_{21} = 1$, and specialist deferral costs $\\lambda = 0.25$. At a score where $p(C_2 \\mid x) = 0.20$ and $p(C_1 \\mid x) = 0.80$, which Bayes action minimizes expected risk?",
      options: [
        "Predict Healthy ($C_1$) immediately because `0.80` is the higher probability.",
        "Predict Disease ($C_2$) directly because its expected risk is `0.80`, beating Healthy.",
        "Never defer, because deferral only applies when both posteriors equal `0.50`.",
        "Defer to the specialist, because $R_1 = 4(0.20) = 0.80$ and $R_2 = 1(0.80) = 0.80$, both far higher than $\\lambda = 0.25$."
      ],
      correctIndex: 3,
      hint: "Compute the three expected costs $R_1(x) = L_{12} p(C_2 \\mid x)$, $R_2(x) = L_{21} p(C_1 \\mid x)$, and $\\lambda$, then choose the smallest.",
      explanation:
        "Even though Healthy looks `80%` likely, saying Healthy carries risk $R_1 = 4 \\times 0.20 = 0.80$ and saying Disease carries risk $R_2 = 1 \\times 0.80 = 0.80$. Specialist review costs only $\\lambda = 0.25$, so abstaining cuts expected risk by more than a factor of three."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Source Coding Theorem, Nats vs Bits, and Differential Entropy",
      category: "theory",
      markdown:
        "Shannon's source coding theorem proves that no prefix-free code can achieve an expected length shorter than the entropy of the source in the chosen log base. Using natural logarithms measures surprise in **nats**, whereas base-2 logarithms measure **bits**, with $1\\text{ nat} = 1/\\ln 2 \\approx 1.4427\\text{ bits}$. For continuous densities $p(x)$, **differential entropy** replaces the sum with an integral; unlike discrete entropy, $h[p]$ can become negative for very sharp densities and shifts by $+\\ln|a|$ under coordinate rescaling $x \\mapsto ax$. In this lab's bimodal mixture, $h[p] \\approx 1.878\\text{ nats}$.",
      formula: "h[p] = -\\int p(x)\\ln p(x)\\,dx = H_2[p]\\cdot\\ln 2",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Gibbs Inequality and Non-Negativity of Forward KL",
      category: "theory",
      markdown:
        "Expanding cross-entropy by adding and subtracting $\\ln p(x)$ gives $H(p,q) = H[p] + KL(p \\parallel q)$. Because $f(u) = -\\ln u$ is strictly convex, Jensen's inequality guarantees **Gibbs' inequality**: $KL(p \\parallel q) \\ge 0$ with equality if and only if $p(x) = q(x)$ almost everywhere. Unlike differential entropy $h[p]$, relative entropy $KL(p \\parallel q)$ is invariant under smooth invertible coordinate changes, because the Jacobian determinants in the numerator and denominator cancel cleanly.",
      formula: "KL(p\\|q) = -\\int p(x)\\ln\\frac{q(x)}{p(x)}\\,dx \\ge -\\ln\\int p(x)\\frac{q(x)}{p(x)}\\,dx = 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Moment Projection (M-Projection) vs Information Projection (I-Projection)",
      category: "theory",
      markdown:
        "Minimizing forward KL over an exponential family (such as a Gaussian) yields the **moment projection** (M-projection), whose stationary equations force the model's mean and covariance to match the true distribution's exact moments $\\mu^*, \\Sigma^*$. Minimizing reverse KL yields the **information projection** (I-projection), as used in mean-field variational inference; it has multiple local optima on multimodal targets, each locking onto a single mode to keep $q(x)$ near zero wherever $p(x) \\approx 0$.",
      formula: "\\arg\\min_{q\\in\\mathcal{Q}} KL(p\\|q) \\text{ matches moments; } \\arg\\min_{q\\in\\mathcal{Q}} KL(q\\|p) \\text{ locks modes}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Optimal Bayes Decision Rule and Asymmetric Abstention",
      category: "theory",
      markdown:
        "With zero diagonal loss ($L_{11} = L_{22} = 0$), expected risk for predicting Healthy ($C_1$) is $R_1(x) = L_{12} p(C_2 \\mid x)$ and for predicting Disease ($C_2$) is $R_2(x) = L_{21} p(C_1 \\mid x)$. Without abstention, the decision boundary shifts from $p(C_2 \\mid x) = 0.5$ to $p(C_2 \\mid x) = L_{21}/(L_{12} + L_{21})$. Adding a fixed deferral action with cost $\\lambda$ partitions the input space into three optimal regions determined by $\\arg\\min\\{R_1(x), R_2(x), \\lambda\\}$. Note that if $\\lambda \\ge L_{12}L_{21}/(L_{12} + L_{21})$, the abstention band vanishes completely.",
      formula: "p_{\\text{cross}}(C_2\\mid x) = \\frac{L_{21}}{L_{12}+L_{21}}, \\quad \\lambda_{\\max} = \\frac{L_{12}L_{21}}{L_{12}+L_{21}}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Joint Differential Entropy and Gaussian Mutual Information",
      category: "theory",
      markdown:
        "For any jointly distributed continuous variables $(X, Y)$, mutual information equals $h[X] + h[Y] - h[X,Y] = KL(p(x,y) \\parallel p(x)p(y))$. For a bivariate Gaussian with standard deviations $\\sigma_X, \\sigma_Y$ and correlation $\\rho$, the determinant of the covariance matrix is $\\sigma_X^2 \\sigma_Y^2 (1 - \\rho^2)$. Plugging this determinant into the Gaussian entropy formula cancels $\\sigma_X, \\sigma_Y$, and $2\\pi e$ identically, proving that $I(X;Y)$ depends purely on $\\rho$ and is invariant to marginal rescaling.",
      formula: "I(X;Y) = \\frac{1}{2}\\ln\\frac{\\det\\Sigma_X\\,\\det\\Sigma_Y}{\\det\\Sigma_{XY}} = -\\frac{1}{2}\\ln(1-\\rho^2)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Why Multimodal Policies Fail Under Forward KL Regression",
      category: "architecture",
      markdown:
        "In behavioral cloning with Gaussian outputs, maximizing log-likelihood minimizes empirical forward KL $KL(p_{\\text{demo}} \\parallel q_\\theta)$. When demonstrations split equally between passing left and right of an obstacle, the unique Gaussian M-projection averages the two branches and assigns maximum density to the collision zone at $x = 0$. Modern robotics resolves this by replacing unimodal Gaussians with mixture density networks, diffusion policies, or flow matching (Labs `0.2` and `M.7`), which represent multiple modes without averaging them away.",
      formula: "\\nabla_\\theta KL(p\\|q_\\theta) = -\\mathbb{E}_{x\\sim p}\\!\\left[\\nabla_\\theta \\ln q_\\theta(x)\\right]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Maximum Likelihood Estimation as Empirical Forward KL Minimization",
      category: "theory",
      markdown:
        "Given $N$ independent samples $x_1, \\dots, x_N$ drawn from $p(x)$, the average negative log-likelihood $-\\frac{1}{N}\\sum_{i=1}^N \\ln q_\\theta(x_i)$ converges by the law of large numbers to the cross-entropy $H(p, q_\\theta) = H[p] + KL(p \\parallel q_\\theta)$. Dropping the parameter-independent term $H[p]$ shows that MLE implicitly minimizes forward KL even when $p(x)$ is completely unknown. This equivalence holds for every cross-entropy classifier and autoregressive language model.",
      formula: "\\hat{\\theta}_{\\text{MLE}} = \\arg\\min_\\theta \\left(-\\frac{1}{N}\\sum_{i=1}^N \\ln q_\\theta(x_i)\\right) \\approx \\arg\\min_\\theta KL(p\\|q_\\theta)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Quadratic Tail Penalties and Dynamic Scale Stability",
      category: "systems",
      markdown:
        "A Gaussian log-density contains the quadratic penalty $-(x - \\mu_q)^2/(2\\sigma_q^2)$, so shrinking $\\sigma_q$ by a factor of two quadruples the cross-entropy penalty at both bimodal peaks near $x = \\pm 1.5$. On finite floating-point hardware, overconfident models also risk numerical underflow unless computed in log-space (`logsumexp`). In the canvas bar chart, selecting nice integer y-axis ceilings (`[3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 45, 60]`) keeps $H(p,q) = H[p] + KL(p \\parallel q)$ visually unclipped while displaying the active scale in nats.",
      formula: "-\\ln q(x) = \\frac{1}{2}\\ln(2\\pi\\sigma_q^2) + \\frac{(x - \\mu_q)^2}{2\\sigma_q^2}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Posterior Calibration vs Decision Threshold Tuning",
      category: "systems",
      markdown:
        "Separating probability estimation from the loss matrix $L_{ij}$ is a key architectural principle in safety-critical ML. You train one calibrated classifier to estimate $p(C_j \\mid x)$ accurately, and then you adjust action thresholds and deferral cost $\\lambda$ downstream as clinical costs or robot operating conditions change without retraining the neural backbone. If you instead bake class weights directly into the loss during training, the raw network outputs no longer represent true calibrated posteriors.",
      formula: "\\alpha^*(x) = \\arg\\min_{i \\in \\{1, 2, \\text{defer}\\}} R(\\alpha_i \\mid x)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Width of the Asymmetric Deferral Interval",
      category: "theory",
      markdown:
        "Because $p(C_1 \\mid x) + p(C_2 \\mid x) = 1$, the lower boundary of the abstention band occurs where $R_1(x) = \\lambda$, giving $p(C_2 \\mid x) = \\lambda / L_{12}$. The upper boundary occurs where $R_2(x) = \\lambda$, giving $p(C_1 \\mid x) = \\lambda / L_{21}$, or $p(C_2 \\mid x) = 1 - \\lambda / L_{21}$. Consequently, raising $L_{12}$ moves the lower threshold sharply toward zero to catch even unlikely disease cases, while keeping $L_{21} = 1$ holds the upper threshold fixed at $1 - \\lambda$.",
      formula: "\\frac{\\lambda}{L_{12}} < p(C_2\\mid x) < 1 - \\frac{\\lambda}{L_{21}}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Data Processing Inequality and Mutual Information Bounds",
      category: "theory",
      markdown:
        "If variables form a Markov chain $X \\to Y \\to Z$ (for instance, true scene state $X$, camera image $Y$, and compressed representation $Z$), the **data processing inequality** proves that $I(X;Z) \\le I(X;Y)$. No deterministic or noisy post-processing can create new mutual information about $X$ that was not already captured by the sensor $Y$. This fundamental bound explains why information bottleneck methods and sensor placement matter before training larger models.",
      formula: "X \\to Y \\to Z \\implies I(X;Z) \\le I(X;Y)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Divergence as Redundancy Goes to Perfect Linear Coupling",
      category: "systems",
      markdown:
        "Unlike a discrete variable whose mutual information is capped by $\\min(H[X], H[Y])$, continuous Gaussian mutual information grows without bound as $|\\rho| \\to 1$ because knowing $Y$ pins $X$ to an arbitrarily thin slice of the real line. In real hardware, finite sensor quantization noise $\\epsilon$ prevents exact zero conditional variance, capping achievable mutual information at $\\approx \\frac{1}{2}\\ln(\\text{SNR} + 1)$ nats (the Shannon-Hartley channel capacity law).",
      formula: "\\text{Var}(X \\mid Y=y) = \\sigma_X^2 (1 - \\rho^2), \\quad \\lim_{|\\rho|\\to 1^-} I(X;Y) = +\\infty",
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
