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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Bayes Risk & KL",
      body: "Machine learning models and autonomous robots constantly juggle uncertainty, make high-stakes choices, and combine noisy sensors. In this lab, you will explore how information theory measures uncertainty, how different mismatch penalties reshape a model's fit, how asymmetric costs turn beliefs into safe actions, and how coupled sensors share information. Everything you learn here sets the mathematical foundation for training losses and safety layers.",
      callout: "Why asymmetric costs create abstention zones, why entropy counts surprise, and why forward vs reverse KL split on bimodal data.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Information Basics",
      title: "1. Surprise, Coding Length, and Shannon Entropy",
      body: "Start with a simple question: how do we put a number on surprise? A routine sunny forecast tells you almost nothing new, while a sudden rare storm alert carries huge surprise. For any outcome $x$ with probability $p(x)$, we define its **surprise** as $I(x) = -\\ln p(x)$. Let's gut-check that formula: a certain event ($p = 1$) gives $-\\ln(1) = 0$ surprise, while a rare event with tiny $p$ gives a large positive number.\n\nNow take the average surprise across all outcomes, weighted by how often each outcome actually happens: $H[p] = -\\int p(x)\\ln p(x)\\,dx$. Information theorists call this average **Shannon entropy**. Using the natural logarithm $\\ln$ measures entropy in **nats** instead of binary **bits**, where $1\\text{ nat} = 1/\\ln 2 \\approx 1.44\\text{ bits}$.\n\nOn the left plot, the two-peaked blue curve $p(x)$ (centered at $x = -1.5$ and $x = 1.5$) represents reality. Its entropy is fixed at $H[p] = 1.88\\text{ nats}$, shown by the blue bar on the right. Because this floor belongs to nature itself, no model can push total prediction surprise below `1.88` nats. Next, we introduce an imperfect model $q(x)$ and measure the extra surprise stacked above that floor.",
      callout:
        "Because $H[p]$ depends solely on the true data distribution $p(x)$, no choice of model parameters can push total prediction loss below nature's `1.88` nat floor.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "intro-2",
      kicker: "Model Mismatch",
      title: "2. From Entropy to Cross-Entropy and KL Divergence",
      body: "Slide 1 measured the unavoidable `1.88` nat surprise built into reality $p(x)$ itself. In practice, we rarely know the true distribution $p(x)$. Instead, we train a simpler model curve $q(x)$ to mimic it. On the left, the solid amber curve $q(x)$ is a single bell centered at mean $\\mu_q$ with width $\\sigma_q$, trying to imitate a two-peaked reality with only one peak.\n\nSuppose reality draws outcomes from $p(x)$, while our model assigns surprise $-\\ln q(x)$ using its own imperfect beliefs. Averaging our model's surprise over real outcomes gives $H(p,q) = -\\int p(x)\\ln q(x)\\,dx$, called **cross-entropy** and shown as the purple bar on the right. Notice what happens when you subtract nature's fixed blue floor $H[p]$ from purple $H(p,q)$.\n\nThe leftover piece, $KL(p \\parallel q) = H(p,q) - H[p] = \\int p(x)\\ln(p(x)/q(x))\\,dx$, is the **Kullback-Leibler (KL) divergence**, drawn as the amber bar. Do a quick gut check: if $q(x)$ matches $p(x)$ everywhere, then $\\ln(p/q) = \\ln(1) = 0$, so the amber mismatch bar vanishes and $H(p,q)$ hits the blue floor. Because nature's entropy ignores model weights ($\\nabla_\\theta H[p] = 0$), minimizing cross-entropy during training is identical to shrinking $KL(p \\parallel q)$. Next, we flip the order of $p$ and $q$ and see why the fit changes dramatically.",
      callout:
        "On the right chart, purple $H(p,q)$ always equals the fixed blue floor $H[p]$ stacked beneath the avoidable amber mismatch penalty $KL(p \\parallel q)$.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 0.55 }
    },
    {
      id: "intro-3",
      kicker: "Divergence Asymmetry",
      title: "3. Forward Mass-Covering vs. Reverse Mode-Seeking KL",
      body: "Slide 2 measured extra surprise by averaging over real data $p(x)$. You might naturally assume that comparing $p$ to $q$ gives the same mismatch as comparing $q$ to $p$, just like distance between two cities. That intuition breaks here: KL divergence is asymmetric, meaning $KL(p \\parallel q) \\neq KL(q \\parallel p)$, because each direction averages over a different curve.\n\nWhen we average over reality $p(x)$, we get **forward KL**, $KL(p \\parallel q) = \\int p(x)\\ln(p(x)/q(x))\\,dx$ (amber bar). Wherever real data exists ($p > 0$), letting model density $q$ drop near zero sends $\\ln(p/q)$ shooting upward. To avoid that huge penalty, a single bell must stretch across both peaks like dashed purple $q^*(x)$, a behavior called **mass-covering**.\n\nFlipping the order averages over model draws $q(x)$ instead, giving **reverse KL**, $KL(q \\parallel p) = \\int q(x)\\ln(q(x)/p(x))\\,dx$ (green bar). Now placing model mass inside the empty valley at $x = 0$, where $p(x)$ is tiny, draws a steep penalty. The model avoids that valley by locking tightly onto a single peak, a behavior called **mode-seeking**.\n\nThis modeling choice matters directly in Physical AI. An imitation policy trained with forward KL can average across two safe paths around a pillar and steer straight into the obstacle, a classic objective artifact. Reverse KL commits cleanly to one safe path, at the cost of ignoring the other. Next, we turn accurate probabilities into safe actions when mistakes carry unequal harm.",
      callout:
        "When amber $q(x)$ commits to the right peak, reverse $KL(q \\parallel p)$ (green) stays low while forward $KL(p \\parallel q)$ (amber) surges past `10` nats because the left peak at $x = -1.5$ goes uncovered.",
      presetPatch: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "intro-4",
      kicker: "High-Stakes Decisions",
      title: "4. From Probabilities to Actions: Asymmetric Loss L12 and Deferral",
      body: "Slides 1 through 3 focused on estimating probabilities $q(x)$ that match reality $p(x)$. In medicine, autonomous driving, and robotics, good probabilities are only half the job because we still must choose an action. Picture a diagnostic test with biomarker score $x$ and two true states: **Class** $C_1$ (blue curve $p(C_1 \\mid x)$) means **Healthy**, and **Class** $C_2$ (red curve $p(C_2 \\mid x)$) means **Disease**.\n\nThe simplest rule you might try is picking whichever class exceeds `50%`. Why does that naive rule fail in a clinic? Calling a sick patient Healthy is a **false negative** with severe penalty $L_{12}$ because illness goes untreated. Calling a healthy patient sick is a **false alarm** with baseline cost $L_{21} = 1$ for an extra follow-up scan.\n\nTo pick the safest action at score $x$, we multiply each mistake's penalty by its probability to get **expected risk**. Saying Healthy risks $R_1(x) = L_{12}\\,p(C_2 \\mid x)$, while saying Disease risks $R_2(x) = L_{21}\\,p(C_1 \\mid x)$. Gut-check the symmetric limit: when $L_{12} = L_{21} = 1$, comparing risks reduces cleanly to picking the more likely class.\n\nWe also add a third safety action: defer uncertain cases to a human specialist at fixed **reject cost** $\\lambda$. Whenever $\\lambda < \\min(R_1(x), R_2(x))$, the amber abstention band activates because asking for help beats either guess. Next, we extend entropy from one variable to pairs of coupled sensors.",
      callout:
        "When false-negative and false-alarm costs are equal ($L_{12} = L_{21} = 1$), deferral simplifies to $\\max_k p(C_k \\mid x) < 1 - \\lambda$ (the dashed amber reference line).",
      presetPatch: { view: "bayes", l12: 3.0, l21: 1.0, lambdaReject: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Shared Information",
      title: "5. Mutual Information: KL Divergence Against Independence",
      body: "Slides 1 through 3 measured surprise along one variable $x$, and Slide 4 turned beliefs into safe actions. Real robots combine multiple sensors at once, so we need a clean way to measure how much one signal $Y$ tells us about another signal $X$. How much does average uncertainty about $X$ shrink once we observe $Y$?\n\nWriting that drop as $I(X;Y) = H[X] - H[X \\mid Y]$ gives us **mutual information**. Remarkably, this connects straight back to Slide 2: mutual information is just the KL divergence between the true joint density $p(x,y)$ and the independent product $p(x)p(y)$, written $I(X;Y) = KL(p(x,y) \\parallel p(x)p(y))$. It measures how far two sensors sit from pure independence.\n\nOn screen now, the purple contour shows a 2D Gaussian whose linear coupling is summarized by the **correlation coefficient** $\\rho \\in (-1, 1)$. For a 2D Gaussian, the marginal widths cancel out cleanly and leave $I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)$. Let's gut-check both ends: at $\\rho = 0$, the contour is circular and $-\\frac{1}{2}\\ln(1) = 0$ nats of shared info. As $|\\rho|$ approaches `1`, the ellipse squeezes into a diagonal ridge and green $I(X;Y)$ climbs steeply, telling engineers which sensors are redundant versus complementary. Next, you will test all three views yourself.",
      callout:
        "Tight diagonal coupling shrinks the conditional spread of $X$ given $Y$ by $1 - \\rho^2$, raising the green $I(X;Y)$ readout in nats.",
      presetPatch: { view: "mi", rho: 0.80 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore Forward vs Reverse KL Fit",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.25 },
      body: "Slide 3 contrasted forward and reverse KL on our two-peaked target $p(x)$ with modes at $x = -1.5$ and $x = 1.5$. At the starting symmetric fit ($\\mu_q = 0$, $\\sigma_q = 1.25$), amber $KL(p \\parallel q) \\approx 0.25\\text{ nats}$ and green $KL(q \\parallel p) \\approx 0.24\\text{ nats}$ look nearly identical.\n\nA student sees those matching bars and claims that forward and reverse KL stay roughly equal even when $q(x)$ commits to a single peak of $p(x)$. Test that claim on the positive half-axis ($x > 0$) by exploring what happens when $q(x)$ moves from the empty valley onto the positive data mode.",
      tryPrompt:
        "Falsify the symmetry conjecture on the positive half-axis by committing $q(x)$ to the right-hand mode of $p(x)$.",
      whyExplanation:
        "You just refuted the symmetry conjecture on a bimodal target. Moving the Gaussian center toward the right peak ($x = 1.5$) clears model mass out of the empty valley near $x = 0$. Because reverse $KL(q \\parallel p) = \\int q(x)\\ln(q(x)/p(x))\\,dx$ weights errors by $q(x)$, evacuating the valley keeps the green bar modest.\n\nForward $KL(p \\parallel q) = \\int p(x)\\ln(p(x)/q(x))\\,dx$ weights errors by reality $p(x)$ instead. Leaving the left peak at $x = -1.5$ uncovered drives $\\ln(p/q)$ sharply upward, spiking the amber bar while $H[p]$ remains locked at `1.88` nats.",
      takeaway:
        "Forward KL stretches across every true peak to avoid massive uncovered surprise, whereas reverse KL commits to one dense peak at the expense of leaving other modes uncovered.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["kl-target", "gaussian-approx"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Commit $q(x)$ to the positive data mode so forward $KL(p \\parallel q)$ clearly separates above reverse $KL(q \\parallel p)$.",
        hint: "Where on the positive $x$-axis does true density $p(x)$ peak, and what happens to $\\ln(p(x)/q(x))$ at the opposite peak $x = -1.5$ when $q(x)$ moves there?",
        progressText: (_sim, params) => {
          const r = computeDecisionKl({
            muQ: Number(params.muQ ?? 0),
            sigmaQ: Number(params.sigmaQ ?? 1.25),
            lambda: Number(params.lambdaReject ?? 0.55),
            L12: Number(params.l12 ?? 1),
            L21: Number(params.l21 ?? 1),
            pi1: Number(params.pi1 ?? 0.5),
            rho: Number(params.rho ?? 0.1)
          });
          return `KL(p||q) ${r.klPQ.toFixed(2)} vs KL(q||p) ${r.klQP.toFixed(2)} nats`;
        },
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
        hint: "Where must a single Gaussian place its peak to keep probability nonzero over both $x = -1.5$ and $x = +1.5$ simultaneously?",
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
          body: "In Step 1, shifting the center of $q(x)$ separated forward KL from reverse KL. Now connect that geometry to how neural networks actually train. When we minimize negative log-likelihood (**cross-entropy loss**) on real data, we never know nature's true entropy $H[p]$. Instead, we simply minimize purple $H(p,q)$.\n\nBecause $H(p,q) = H[p] + KL(p \\parallel q)$, the purple bar on the right always stacks the amber mismatch bar directly on top of the fixed `1.88` nat blue floor. Every drop in training loss therefore comes strictly from shrinking the amber KL gap. Next, you will test whether matching the true mean alone is enough to keep cross-entropy small.",
          callout:
            "Explore [Lab 0.2](#lab=flow-matching-vs-mse) to see why matching continuous distributions beats single-point MSE averaging."
        }
      ],
      body: "Right now, amber $q(x)$ starts centered at $\\mu_q = 0$, matching the exact mean of the symmetric target $p(x)$. Its cross-entropy sits at $H(p,q) \\approx 2.12\\text{ nats}$, only `0.24` nats above the `1.88` nat entropy floor.\n\nAn engineer inspects this baseline and argues that keeping an unbiased mean ($\\mu_q = 0$) guarantees cross-entropy $H(p,q)$ will stay safely near the `1.88` nat floor. Keeping the model unbiased near $\\mu_q \\approx 0$, test whether you can falsify their claim and drive cross-entropy past `4.0` nats.",
      tryPrompt:
        "Keeping the model unbiased near $\\mu_q \\approx 0$, falsify the engineer's claim by finding a configuration where cross-entropy $H(p,q)$ exceeds `4.0` nats.",
      whyExplanation:
        "You just uncovered **tail starvation**, the exact mechanism that makes overconfident models suffer exploding cross-entropy even with zero mean error. A Gaussian's negative log-density is $-\\ln q(x) = \\frac{1}{2}\\ln(2\\pi\\sigma_q^2) + (x - \\mu_q)^2 / (2\\sigma_q^2)$.\n\nNotice how the quadratic penalty grows inversely with variance $\\sigma_q^2$. Shrinking $\\sigma_q$ sharply multiplies the surprise charged at both outer modes $x = \\pm 1.5$, pouring every extra nat straight into amber $KL(p \\parallel q)$ and purple $H(p,q)$ while $H[p]$ stays fixed at `1.88` nats.",
      takeaway:
        "Matching the true mean does not protect against tail starvation: an overconfident variance explodes cross-entropy quadratically at uncovered data modes.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["entropy-bars"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Falsify the unbiased-mean claim near $\\mu_q \\approx 0$ by reaching $H(p,q) > 4.0$ nats.",
        hint: "If $\\mu_q$ stays at zero while true data lives at $x = \\pm 1.5$, how does changing the concentration of $q(x)$ affect $-\\ln q(\\pm 1.5)$?",
        progressText: (_sim, params) => {
          const r = computeDecisionKl({
            muQ: Number(params.muQ ?? 0),
            sigmaQ: Number(params.sigmaQ ?? 1.25),
            lambda: Number(params.lambdaReject ?? 0.55),
            L12: Number(params.l12 ?? 1),
            L21: Number(params.l21 ?? 1),
            pi1: Number(params.pi1 ?? 0.5),
            rho: Number(params.rho ?? 0.1)
          });
          return `H(p,q) = ${r.crossEntropy.toFixed(2)} nats (H[p] ${r.entropyP.toFixed(2)})`;
        },
        check: (sim) => sim.view === "kl" && sim.sigmaQ < 0.6
      },
      microCheck: {
        question:
          "With $\\mu_q = 0$ fixed, suppose you halve the Gaussian scale $\\sigma_q$ from $1.0$ to $0.5$. How does the quadratic mismatch penalty $(x - \\mu_q)^2 / (2\\sigma_q^2)$ inside $-\\ln q(x)$ change at the two data modes $x = \\pm 1.5$?",
        options: [
          "It doubles (2x), because scale $\\sigma_q$ appears linearly in the denominator.",
          "It quadruples (4x), because the quadratic term scales with precision $1/\\sigma_q^2$.",
          "It stays unchanged, because the model mean $\\mu_q = 0$ still equals the true mean $\\mathbb{E}_p[x] = 0$.",
          "It grows only by $\\ln 2 \\approx 0.69$ nats from the normalization term."
        ],
        correctIndex: 1,
        hint: "Check the exponent on $\\sigma_q$ in the denominator of $(x - \\mu_q)^2 / (2\\sigma_q^2)$ when $\\sigma_q$ is replaced by $\\sigma_q / 2$.",
        explanation:
          "Replacing $\\sigma_q$ with $\\sigma_q / 2$ divides the variance $\\sigma_q^2$ by four, multiplying the quadratic penalty $(x - \\mu_q)^2 / (2\\sigma_q^2)$ by exactly four at both $x = -1.5$ and $x = +1.5$ (from `1.125` nats to `4.50` nats). The normalization term $\\frac{1}{2}\\ln(2\\pi\\sigma_q^2)$ drops by only $\\ln 2 \\approx 0.69$ nats, so tail starvation overwhelms it."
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
          body: "In Steps 1 and 2, cross-entropy and KL divergence taught us how to fit accurate probabilities. Now we switch to the **Bayes & Reject** view to solve the next problem: choosing an action when mistakes cause unequal harm. Blue $p(C_1 \\mid x)$ is the posterior probability of **Healthy** ($C_1$), and red $p(C_2 \\mid x)$ is the posterior probability of **Disease** ($C_2$).\n\nSaying Healthy risks $R_1(x) = L_{12}\\,p(C_2 \\mid x)$, where $L_{12}$ is the penalty for missing Disease. Saying Disease risks $R_2(x) = L_{21}\\,p(C_1 \\mid x)$, where a false alarm costs $L_{21} = 1$. Deferring to a human specialist costs a fixed **reject cost** $\\lambda$. At every score $x$, the optimal Bayes rule compares all three numbers and picks whichever action has the smallest expected cost.",
          callout:
            "Explore [Lab 0.3](#lab=adjoints-and-conformal) to see how conformal prediction builds distribution-free uncertainty sets for safe deferral."
        }
      ],
      body: "Look at the symmetric baseline on screen right now. Missing Disease and raising a false alarm both cost `1.0`, while specialist deferral costs `0.55`. At the 50/50 crossing point, guessing either class risks only `0.50`, which is cheaper than `0.55`, so no amber abstention zone appears.\n\nNow imagine a clinical screening deployment where missing Disease is at least `2.5` times as harmful as a false alarm. The safety team wants a rule that honors that severe harm ratio while routing borderline cases to a human specialist. Find a cost configuration that satisfies the harm ratio and opens an active amber deferral band.",
      tryPrompt:
        "Satisfy the clinical harm ratio (missing Disease penalized at least `2.5x` a false alarm) and open an active amber abstention zone around the boundary.",
      whyExplanation:
        "You just combined both levers of asymmetric Bayesian decision theory. Multiplying $p(C_2 \\mid x)$ by $L_{12} \\ge 2.5$ raises the risk $R_1(x)$ of calling a patient Healthy. That shifts the decision crossover $R_1(x) = R_2(x)$ leftward to lower biomarker scores, catching more sick patients at the tradeoff of extra follow-up tests.\n\nBringing deferral cost $\\lambda$ strictly below $\\min(R_1(x), R_2(x))$ around that shifted crossover carves out the amber zone. Inside that band, waiting for a specialist costs less than risking either guess.",
      takeaway:
        "Asymmetric costs shift the decision crossover toward the costlier mistake, while deferral activates only when its fixed cost undercuts both class risks.",
      visibleControls: ["view", "l12", "lambdaReject"],
      visibleLayers: ["bayes-posteriors", "abstention-zones"],
      focusHandles: [],
      goal: {
        prompt: "Enforce at least a `2.5x` false-negative harm ratio and establish an active amber deferral band.",
        hint: "Where do $R_1(x) = L_{12}p(C_2 \\mid x)$ and $R_2(x) = L_{21}p(C_1 \\mid x)$ intersect when $L_{12} \\ge 2.5$, and what must be true of $\\lambda$ relative to $\\min(R_1(x), R_2(x))$ at that intersection?",
        check: (sim) => sim.view === "bayes" && sim.l12 >= 2.5 && sim.lambdaReject <= 0.30
      },
      microCheck: {
        question:
          "Suppose missing Disease costs $L_{12} = 3$ and a false alarm costs $L_{21} = 1$. A clinician sets specialist deferral cost to $\\lambda = 0.80$, reasoning that because $0.80 < 1.0$, borderline patients should still be deferred. Why does the amber abstention zone vanish completely across all scores $x$?",
        options: [
          "Because the reject option is mathematically undefined whenever $L_{12} \\neq L_{21}$.",
          "Because the class risks $R_1(x) = 3p(C_2 \\mid x)$ and $R_2(x) = 1 - p(C_2 \\mid x)$ intersect at $p(C_2 \\mid x) = 0.25$, where peak guessing risk $\\min(R_1, R_2)$ is only $0.75 < 0.80$.",
          "Because $p(C_1 \\mid x)$ and $p(C_2 \\mid x)$ never add up to $1.0$ under asymmetric loss.",
          "Because deferral activates only when $\\lambda$ exceeds the maximum loss entry $L_{12}$."
        ],
        correctIndex: 1,
        hint: "Solve $3p = 1 - p$ to find the highest value that $\\min(R_1(x), R_2(x))$ can ever reach, and compare it to $\\lambda = 0.80$.",
        explanation:
          "Deferral wins only where $\\lambda < \\min(R_1(x), R_2(x))$. The maximum possible value of $\\min(R_1, R_2)$ occurs at the risk crossover $3p = 1 - p$, giving $p = 0.25$ and $\\lambda_{\\max} = L_{12}L_{21}/(L_{12}+L_{21}) = 3/4 = 0.75$. Since $\\lambda = 0.80 > 0.75$, guessing is strictly cheaper at every score $x$."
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
          body: "Steps 1 through 3 examined single-variable surprise, cross-entropy loss, and asymmetric actions. Real robots combine pairs of sensors $(X, Y)$, such as an accelerometer and a velocity gauge whose errors often move together. Mutual information $I(X;Y)$ reuses KL divergence from Slide 2 in two dimensions: it compares the true joint distribution $p(x,y)$ against the independent product $p(x)p(y)$.\n\nIf knowing $Y$ changes nothing about $X$, the two contours match and $I(X;Y) = 0$. If $Y$ tightly predicts $X$, conditional uncertainty collapses and $I(X;Y)$ climbs steeply. Next, we put a common misconception about the sign of correlation to the test.",
          callout:
            "At $\\rho = 0$, the joint density factors as $p(x,y) = p(x)p(y)$, giving circular contours and zero shared information."
        }
      ],
      body: "On screen right now, correlation sits near zero ($\\rho = 0.1$), drawing a nearly circular purple contour with mutual information $I(X;Y) \\approx 0.005\\text{ nats}$. Knowing the vertical reading $Y$ barely narrows down the horizontal reading $X$.\n\nA colleague claims that anti-correlated sensors ($\\rho < 0$, moving in opposite directions) cancel out each other's fluctuations and therefore carry less mutual information than positively correlated sensors. Test their claim on the live contour while finding a coupling regime where observing $Y$ eliminates roughly half of the conditional variance of $X$ ($I(X;Y) > 0.33\\text{ nats}$).",
      tryPrompt:
        "Test whether anti-correlated sensors lose shared information, and reach a regime where observing $Y$ cuts conditional variance roughly in half ($I(X;Y) > 0.33$ nats).",
      whyExplanation:
        "Your experiment refutes the colleague's claim: anti-correlation does not cancel shared information. In a bivariate Gaussian, observing $Y$ shrinks conditional variance by the exact factor $1 - \\rho^2$, so squaring $\\rho$ erases its sign completely.\n\nOnce $\\rho^2 \\ge 0.49$ ($|\\rho| \\ge 0.7$), more than half of the conditional variance disappears. As a result, $I(X;Y) = -\\frac{1}{2}\\ln(1 - \\rho^2)$ climbs above `0.33` nats equally for upward-tilted ($\\rho > 0$) and downward-tilted ($\\rho < 0$) ridges.",
      takeaway:
        "Because conditional variance shrinks by $1 - \\rho^2$, mutual information depends only on coupling strength $|\\rho|$ and treats positive and negative correlation identically.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["correlation-ellipse"],
      focusHandles: [],
      goal: {
        prompt: "Reach a strong coupling regime (positive or negative) where $I(X;Y) > 0.33$ nats.",
        hint: "In a bivariate Gaussian, conditional variance is $\\operatorname{Var}(X \\mid Y) = \\sigma_X^2(1 - \\rho^2)$; how does that expression treat $-\\rho$ versus $+\\rho$?",
        progressText: (_sim, params) => {
          const rho = Number(params.rho ?? 0.1);
          const mi = -0.5 * Math.log(Math.max(1e-6, 1 - rho * rho));
          return `I(X;Y) = ${mi.toFixed(3)} nats`;
        },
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
      title: "M-Projection vs I-Projection",
      question:
        "A variational inference model fits one Gaussian $q(x)$ to a symmetric bimodal posterior $p(x)$ with peaks at $x = -2$ and $x = +2$. Someone claims switching from reverse KL $KL(q \\parallel p)$ to forward KL $KL(p \\parallel q)$ will make the fitted Gaussian hug one mode more tightly. What is the flaw in their claim?",
      options: [
        "Both directions have the exact same unique optimum centered on $x = +2$.",
        "Forward KL averages $\\ln(p/q)$ under true $p(x)$, so leaving either peak uncovered creates an extreme penalty and forces a wide mass-covering Gaussian centered in the valley at $x = 0$.",
        "Reverse KL penalizes uncovered true modes more harshly than forward KL.",
        "Forward KL collapses variance $\\sigma_q^2$ toward zero whenever $p(x)$ has multiple peaks."
      ],
      correctIndex: 1,
      hint: "Which distribution multiplies the log-ratio in forward KL, and what happens if $q(x)$ approaches zero at $x = -2$?",
      explanation:
        "Forward KL (M-projection) weights $\\ln(p/q)$ by $p(x)$, penalizing regions where true posterior mass is high and $q(x)$ is tiny; it matches global moments by spanning both peaks around $x = 0$. Reverse KL (I-projection) weights by $q(x)$, penalizing model mass in the empty valley and hugging one peak tightly."
    },
    {
      id: "q2",
      title: "Comparing Models Without Knowing H[p]",
      question:
        "You evaluate two density models $q_A$ and $q_B$ on held-out draws from an unknown distribution $p(x)$, measuring empirical cross-entropies $H(p, q_A) = 2.40$ nats and $H(p, q_B) = 1.95$ nats. A teammate argues you cannot know how much closer $q_B$ is to $p$ in forward KL divergence without first knowing $H[p]$. What is wrong with their argument?",
      options: [
        "Because $H(p,q) = H[p] + KL(p \\parallel q)$ shares the identical unknown $H[p]$ for both models, subtracting cancels $H[p]$ and proves $q_B$ lowers $KL(p \\parallel q)$ by exactly `0.45` nats.",
        "Because $H[p]$ equals zero for every continuous distribution, cross-entropy always equals $KL(p \\parallel q)$.",
        "Because cross-entropy depends on $q_A$ and $q_B$ only through their means, not their variances.",
        "Because forward KL is bounded above by $1.0$ nat, so $H(p, q_A) = 2.40$ already violates Gibbs' inequality."
      ],
      correctIndex: 0,
      hint: "Write $H(p, q_A) - H(p, q_B)$ using the decomposition $H(p,q) = H[p] + KL(p \\parallel q)$ and observe what cancels.",
      explanation:
        "Both models are evaluated against the exact same true source $p(x)$, so $H(p, q_A) - H(p, q_B) = (H[p] + KL(p \\parallel q_A)) - (H[p] + KL(p \\parallel q_B)) = KL(p \\parallel q_A) - KL(p \\parallel q_B) = 0.45$ nats. Nature's unknown entropy cancels identically when comparing candidate models."
    },
    {
      id: "q3",
      title: "Unit Rescaling: Entropy vs KL",
      question:
        "Suppose you convert a continuous sensor coordinate $x$ from meters to millimeters ($y = 1000\\,x$). How do continuous differential entropy $h[p]$ and forward KL divergence $KL(p \\parallel q)$ each respond to that change of units?",
      options: [
        "Both $h[p]$ and $KL(p \\parallel q)$ remain completely unchanged.",
        "Both $h[p]$ and $KL(p \\parallel q)$ increase by $+\\ln 1000 \\approx 6.91$ nats.",
        "Differential entropy shifts by $+\\ln 1000 \\approx 6.91$ nats, while $KL(p \\parallel q)$ stays strictly invariant because the Jacobian factors cancel inside $\\ln(p/q)$.",
        "Differential entropy decreases by $-\\ln 1000$, while $KL(p \\parallel q)$ multiplies by $1000$."
      ],
      correctIndex: 2,
      hint: "Under $y = ax$, transformed densities scale as $p_Y(y) = p_X(y/a)/|a|$ and $q_Y(y) = q_X(y/a)/|a|$; which formula cancels $|a|$?",
      explanation:
        "Scaling by $a = 1000$ divides both densities by $1000$, shifting $h[p_Y] = h[p_X] + \\ln 1000$ (making $h[p]$ unit-dependent and potentially negative). Inside $KL(p_Y \\parallel q_Y)$, the $1/1000$ factors appear in both numerator and denominator of $p_Y / q_Y$ and cancel identically."
    },
    {
      id: "q4",
      title: "Anti-Correlation and Conditional Variance",
      question:
        "Two sensors $X$ and $Y$ are jointly Gaussian with correlation $\\rho = -0.85$ instead of $\\rho = +0.85$. How do the remaining conditional variance $\\operatorname{Var}(X \\mid Y)$ and mutual information $I(X;Y)$ compare between the two cases?",
      options: [
        "Mutual information turns negative because the joint ellipse tilts downward.",
        "Mutual information drops to zero because opposite movements cancel out.",
        "Both cases are identical: each eliminates `72.25%` of the variance of $X$ (leaving $1 - \\rho^2 = 0.2775$) and yields the exact same strictly positive $I(X;Y)$.",
        "Negative correlation halves $I(X;Y)$ because sign information is lost."
      ],
      correctIndex: 2,
      hint: "Evaluate $1 - \\rho^2$ and $-\\frac{1}{2}\\ln(1 - \\rho^2)$ at $\\rho = -0.85$ versus $\\rho = +0.85$.",
      explanation:
        "Mutual information measures uncertainty reduction, not the sign of the slope. Because $(-0.85)^2 = (+0.85)^2 = 0.7225$, both couplings leave $27.75\\%$ of the conditional variance and produce the exact same strictly positive $I(X;Y) \\approx 0.641$ nats."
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
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Why Surprise Uses -ln p(x), Kraft's Bound, and Differential Entropy",
      category: "theory",
      markdown:
        "Requiring surprise $I(p)$ to be continuous, decreasing in $p$, and additive for independent events ($p(x,y) = p(x)p(y) \\implies I(xy) = I(x) + I(y)$) uniquely forces Cauchy's logarithmic solution $I(p) = -c\\ln p$. Choosing $c = 1$ gives **nats**, whereas $c = 1/\\ln 2$ gives **bits** ($1\\text{ nat} \\approx 1.4427\\text{ bits}$). For discrete sources, Kraft's and Jensen's inequalities guarantee prefix-free lengths $\\ell(x) = \\lceil -\\log_2 p(x) \\rceil$ achieve average length within $1$ bit of $H_2[p]$. For continuous densities binned at width $\\Delta x$, $H_\\Delta[p] \\approx h[p] - \\ln \\Delta x$; dropping the divergent $-\\ln \\Delta x$ offset means differential entropy $h[p]$ can be negative (e.g., Uniform on $[0, 1/2]$ has $h = -\\ln 2$) and shifts by $+\\ln|a|$ under $y = ax$.",
      formula: "H_{\\Delta}[p] \\approx -\\int p(x)\\ln p(x)\\,dx - \\ln \\Delta x = h[p] - \\ln \\Delta x",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Gibbs Inequality, Strict Convexity, and Coordinate Invariance",
      category: "theory",
      markdown:
        "Expanding cross-entropy by adding and subtracting $\\ln p(x)$ gives $H(p,q) = H[p] + KL(p \\parallel q)$. Because $f(u) = -\\ln u$ is strictly convex ($f''(u) = 1/u^2 > 0$), Jensen's inequality proves **Gibbs' inequality**: $KL(p \\parallel q) \\ge 0$ with equality if and only if $p(x) = q(x)$ almost everywhere. Unlike differential entropy $h[p]$, relative entropy is strictly invariant under smooth invertible coordinate maps $y = g(x)$, because the Jacobian factor $|\\det J_g^{-1}|$ cancels identically between numerator and denominator of $p_Y(y)/q_Y(y)$.",
      formula: "KL(p\\|q) = -\\int p(x)\\ln\\frac{q(x)}{p(x)}\\,dx \\ge -\\ln\\int p(x)\\frac{q(x)}{p(x)}\\,dx = 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Moment Projection (M-Projection) vs Information Projection (I-Projection)",
      category: "theory",
      markdown:
        "Minimizing forward KL over an exponential family $q(x) = h(x)\\exp(\\eta^\\top T(x) - A(\\eta))$ sets the gradient $\\nabla_\\eta KL(p \\parallel q) = \\mathbb{E}_q[T(x)] - \\mathbb{E}_p[T(x)] = 0$. This **moment projection** (M-projection) is strictly convex in $\\eta$ with a unique global optimum matching exact mean and covariance $\\mu^*, \\Sigma^*$. By contrast, reverse KL (**information projection**, I-projection) yields a non-convex objective in mean-field variational inference with multiple local optima on multimodal targets, each collapsing onto a single mode to preserve zero mass wherever $p(x) \\approx 0$.",
      formula: "\\nabla_\\eta KL(p\\|q_\\eta) = \\mathbb{E}_{q_\\eta}[T(x)] - \\mathbb{E}_p[T(x)] = 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Optimal Bayes Decision Rule and Peak Guessing Risk",
      category: "theory",
      markdown:
        "With zero diagonal loss ($L_{11} = L_{22} = 0$), expected risk for predicting Healthy ($C_1$) is $R_1(x) = L_{12} p(C_2 \\mid x)$ and for Disease ($C_2$) is $R_2(x) = L_{21} p(C_1 \\mid x)$. Without deferral, the optimal boundary occurs at $R_1 = R_2$, shifting the threshold from $0.5$ to $p(C_2 \\mid x) = L_{21}/(L_{12} + L_{21})$. Because $\\min(R_1, R_2)$ is piecewise linear and peaks at that crossover, adding fixed deferral cost $\\lambda$ opens an abstention band if and only if $\\lambda < \\lambda_{\\max} = L_{12}L_{21}/(L_{12} + L_{21})$.",
      formula: "p_{\\text{cross}}(C_2\\mid x) = \\frac{L_{21}}{L_{12}+L_{21}}, \\quad \\lambda_{\\max} = \\frac{L_{12}L_{21}}{L_{12}+L_{21}}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Joint Differential Entropy and Gaussian Mutual Information",
      category: "theory",
      markdown:
        "For any jointly distributed continuous pair $(X, Y)$, mutual information equals $h[X] + h[Y] - h[X,Y] = KL(p(x,y) \\parallel p(x)p(y))$, so the coordinate-scaling offsets cancel and $I(X;Y) \\ge 0$ is invariant to invertible per-axis rescaling (even nonlinear monotonic transforms). For a bivariate Gaussian with marginal variances $\\sigma_X^2, \\sigma_Y^2$ and correlation $\\rho$, $\\det \\Sigma_{XY} = \\sigma_X^2\\sigma_Y^2(1 - \\rho^2)$, canceling $\\sigma_X, \\sigma_Y$, and $2\\pi e$ identically inside the determinant ratio.",
      formula: "I(X;Y) = \\frac{1}{2}\\ln\\frac{\\det\\Sigma_X\\,\\det\\Sigma_Y}{\\det\\Sigma_{XY}} = -\\frac{1}{2}\\ln(1-\\rho^2)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Why Multimodal Policies Fail Under Forward KL Regression",
      category: "architecture",
      markdown:
        "In behavioral cloning with unimodal Gaussian heads, maximizing log-likelihood minimizes empirical forward KL $KL(p_{\\text{demo}} \\parallel q_\\theta)$. When demonstrations split equally between passing left and right of an obstacle, the unique Gaussian M-projection averages the two branches and assigns maximum density to the collision zone at $x = 0$. Replacing unimodal Gaussians with mixture density networks, diffusion policies, or flow matching (Labs `0.2` and `M.7`) restores multimodal expressivity without averaging valid modes into hazards.",
      formula: "\\nabla_\\theta KL(p\\|q_\\theta) = -\\mathbb{E}_{x\\sim p}\\!\\left[\\nabla_\\theta \\ln q_\\theta(x)\\right]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Maximum Likelihood Estimation as Empirical Forward KL Minimization",
      category: "theory",
      markdown:
        "Given $N$ independent samples $x_1, \\dots, x_N$ drawn from $p(x)$, the average negative log-likelihood $-\\frac{1}{N}\\sum_{i=1}^N \\ln q_\\theta(x_i)$ converges by the law of large numbers to the cross-entropy $H(p, q_\\theta) = H[p] + KL(p \\parallel q_\\theta)$. Because $H[p]$ has zero gradient with respect to $\\theta$, MLE implicitly minimizes forward KL even without knowing $p(x)$. Notice also that the same constant $H[p]$ cancels when comparing two models via $H(p, q_A) - H(p, q_B)$ on a shared held-out set.",
      formula: "\\hat{\\theta}_{\\text{MLE}} = \\arg\\min_\\theta \\left(-\\frac{1}{N}\\sum_{i=1}^N \\ln q_\\theta(x_i)\\right) \\approx \\arg\\min_\\theta KL(p\\|q_\\theta)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Log-Space Stability, Variance Floors, and Heavy-Tail Robustness",
      category: "systems",
      markdown:
        "A Gaussian log-density contains the quadratic precision penalty $(x - \\mu_q)^2 / (2\\sigma_q^2)$, so shrinking $\\sigma_q$ by a factor of two quadruples the cross-entropy loss on outer points while the gradient $\\partial(-\\ln q)/\\partial \\mu_q = -(x - \\mu_q)/\\sigma_q^2$ explodes quadratically as $\\sigma_q \\to 0$. In IEEE-754 floating point, computing $q(x)$ directly before taking `log` silently underflows to `0` (`-Infinity` loss) once $|x - \\mu_q|/\\sigma_q > 38$ in float64 (or `~13` in float32). Production probabilistic networks therefore evaluate log-densities directly, normalize mixtures via `logsumexp`, and enforce minimum variance floors or Student-t tails (Lab `M.2`).",
      formula: "-\\ln q(x) = \\frac{1}{2}\\ln(2\\pi\\sigma_q^2) + \\frac{(x - \\mu_q)^2}{2\\sigma_q^2}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Posterior Calibration vs Decision Threshold Tuning",
      category: "systems",
      markdown:
        "Separating probability estimation from the loss matrix $L_{ij}$ is a core systems pattern in safety-critical ML. You train one properly scored, calibrated model to estimate true posteriors $p(C_j \\mid x)$ (via cross-entropy or Brier loss), and then tune decision thresholds and deferral cost $\\lambda$ downstream whenever clinical costs or operating conditions change without retraining the backbone. Baking asymmetric weights directly into the training loss distorts raw logits away from calibrated probabilities, making post-hoc deferral thresholds invalid unless recalibrated.",
      formula: "\\alpha^*(x) = \\arg\\min_{i \\in \\{1, 2, \\text{defer}\\}} R(\\alpha_i \\mid x)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Closed-Form Width of the Asymmetric Deferral Interval",
      category: "theory",
      markdown:
        "Using $p(C_1 \\mid x) + p(C_2 \\mid x) = 1$, the lower boundary of the abstention band satisfies $R_1(x) = \\lambda$, giving $p(C_2 \\mid x) = \\lambda / L_{12}$. The upper boundary satisfies $R_2(x) = \\lambda$, giving $p(C_1 \\mid x) = \\lambda / L_{21}$, or $p(C_2 \\mid x) = 1 - \\lambda / L_{21}$. The interval is non-empty if and only if $\\lambda / L_{12} < 1 - \\lambda / L_{21}$, which rearranges directly to $\\lambda < L_{12}L_{21}/(L_{12} + L_{21})$. Raising $L_{12}$ drags the lower boundary steeply toward zero to catch unlikely disease cases while leaving the upper boundary anchored at $1 - \\lambda / L_{21}$.",
      formula: "\\frac{\\lambda}{L_{12}} < p(C_2\\mid x) < 1 - \\frac{\\lambda}{L_{21}}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Data Processing Inequality and Information Bottlenecks",
      category: "theory",
      markdown:
        "Whenever variables form a Markov chain $X \\to Y \\to Z$ (for instance, true scene state $X$, camera image $Y$, and learned representation $Z$), the **data processing inequality** proves $I(X;Z) \\le I(X;Y)$, with equality if and only if $Z$ is a sufficient statistic of $Y$ for $X$. No downstream neural layer or deterministic post-processing can create mutual information about $X$ that was already discarded by the sensor $Y$. This makes sensor geometry and compression bottlenecks primary design constraints before scaling model capacity.",
      formula: "X \\to Y \\to Z \\implies I(X;Z) \\le I(X;Y)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Unbounded Continuous Mutual Information vs Channel Capacity",
      category: "systems",
      markdown:
        "Unlike discrete variables whose mutual information is capped by $\\min(H[X], H[Y])$, continuous Gaussian mutual information diverges to $+\\infty$ as $|\\rho| \\to 1$ because knowing $Y$ constrains $X$ to an arbitrarily thin slice of $\\mathbb{R}$. In real hardware, independent thermal and quantization noise $\\epsilon$ of variance $\\sigma_\\epsilon^2$ prevents exact zero conditional variance; writing $Y = X + \\epsilon$ gives $\\rho^2 = \\text{SNR}/(\\text{SNR} + 1)$ and recovers the Shannon-Hartley capacity limit $I(X;Y) = \\frac{1}{2}\\ln(1 + \\text{SNR})$ nats per sample.",
      formula: "\\text{Var}(X \\mid Y=y) = \\sigma_X^2 (1 - \\rho^2), \\quad I(X; X+\\epsilon) = \\frac{1}{2}\\ln(1 + \\text{SNR})",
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
