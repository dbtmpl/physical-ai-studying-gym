import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  computeResponsiveTwoPanels
} from "../../components/canvasPrimitives";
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
import {
  computePartitionedGaussian,
  computeStudentTVsGaussian,
  computeBetaBernoulli
} from "../../sim/mlTheoryCore";

export interface LabM2Sim {
  rho: number;
  x2Val: number;
  sigma1: number;
  sigma2: number;
  xOut: number;
  nu: number;
  alpha0: number;
  beta0: number;
  trialsN: number;
  headsM: number;
  activeView: string;
  lastParamView: string;
  lastParamRho: number;
  lastParamX2Val: number;
  lastParamSigma1: number;
  lastParamSigma2: number;
  lastParamXOut: number;
  lastParamNu: number;
  lastParamAlpha0: number;
  lastParamBeta0: number;
  lastParamTrialsN: number;
  lastParamHeadsM: number;
  cachedLeftKey?: string;
  cachedLeftInner?: SafeRect;
}

const M2_PANEL_OPTS = {
  leftFrac: 0.52,
  topFrac: 0.52
} as const;

function syncSimWithParams(sim: LabM2Sim, params: LabParams) {
  const pView = String(params.view ?? "schur");
  if (pView !== sim.lastParamView) {
    sim.activeView = pView;
    sim.lastParamView = pView;
  }
  const pRho = Number(params.rho ?? 0.1);
  if (Math.abs(pRho - sim.lastParamRho) > 1e-6) {
    sim.rho = clamp(pRho, -0.9, 0.9);
    sim.lastParamRho = pRho;
  }
  const pX2 = Number(params.x2Val ?? 0.0);
  if (Math.abs(pX2 - sim.lastParamX2Val) > 1e-6) {
    sim.x2Val = clamp(pX2, -3.0, 3.0);
    sim.lastParamX2Val = pX2;
  }
  const pS1 = Number(params.sigma1 ?? 1.0);
  if (Math.abs(pS1 - sim.lastParamSigma1) > 1e-6) {
    sim.sigma1 = clamp(pS1, 0.5, 2.0);
    sim.lastParamSigma1 = pS1;
  }
  const pS2 = Number(params.sigma2 ?? 1.0);
  if (Math.abs(pS2 - sim.lastParamSigma2) > 1e-6) {
    sim.sigma2 = clamp(pS2, 0.5, 2.0);
    sim.lastParamSigma2 = pS2;
  }
  const pOut = Number(params.xOut ?? 1.0);
  if (Math.abs(pOut - sim.lastParamXOut) > 1e-6) {
    sim.xOut = clamp(pOut, 0.0, 12.0);
    sim.lastParamXOut = pOut;
  }
  const pNu = Number(params.nu ?? 15.0);
  if (Math.abs(pNu - sim.lastParamNu) > 1e-6) {
    sim.nu = clamp(pNu, 1.0, 30.0);
    sim.lastParamNu = pNu;
  }
  const pA0 = Number(params.alpha0 ?? 2.0);
  if (Math.abs(pA0 - sim.lastParamAlpha0) > 1e-6) {
    sim.alpha0 = clamp(pA0, 0.5, 10.0);
    sim.lastParamAlpha0 = pA0;
  }
  const pB0 = Number(params.beta0 ?? 2.0);
  if (Math.abs(pB0 - sim.lastParamBeta0) > 1e-6) {
    sim.beta0 = clamp(pB0, 0.5, 10.0);
    sim.lastParamBeta0 = pB0;
  }
  const pN = Math.round(Number(params.trialsN ?? 5));
  if (pN !== sim.lastParamTrialsN) {
    sim.trialsN = clamp(pN, 1, 80);
    sim.lastParamTrialsN = pN;
  }
  const pM = Math.round(Number(params.headsM ?? 2));
  if (pM !== sim.lastParamHeadsM) {
    sim.headsM = pM;
    sim.lastParamHeadsM = pM;
  }
  sim.headsM = clamp(Math.round(sim.headsM), 0, sim.trialsN);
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

function getLeftInner(safe: SafeRect, sim: LabM2Sim): SafeRect {
  const panels = computeResponsiveTwoPanels(safe, true, true, M2_PANEL_OPTS);
  const key = `${sim.activeView}|${panels.left.x.toFixed(1)},${panels.left.y.toFixed(1)},${panels.left.w.toFixed(1)},${panels.left.h.toFixed(1)}`;
  if (sim.cachedLeftKey === key && sim.cachedLeftInner) {
    return sim.cachedLeftInner;
  }
  return approxPanelInner(panels.left);
}

function getSchurLeftGeom(lp: SafeRect, sim: LabM2Sim) {
  const handleRailW = 36;
  const cx = lp.x + Math.max(40, (lp.w - handleRailW) * 0.5);
  const cy = lp.y + lp.h * 0.5;
  const maxExtent = Math.max(3.2, 2.15 * Math.max(sim.sigma1, sim.sigma2));
  const availHalfW = Math.max(28, (lp.w - handleRailW - 18) * 0.5);
  const availHalfH = Math.max(22, (lp.h - 20) * 0.5);
  const scale = Math.min(availHalfW / maxExtent, availHalfH / maxExtent);
  const handleX = lp.x + lp.w - 20;
  const sliceY = cy - sim.x2Val * scale;
  const clampedSliceY = clamp(sliceY, lp.y + 14, lp.y + lp.h - 14);
  return { cx, cy, scale, handleX, sliceY, clampedSliceY, handleRailW };
}

function getStudentLeftPlotBox(lp: SafeRect) {
  const topBand = lp.h < 100 ? 20 : 24;
  const botBand = lp.h < 100 ? 12 : 16;
  const plotX = lp.x + 28;
  const plotY = lp.y + topBand;
  const plotW = Math.max(40, lp.w - 36);
  const plotH = Math.max(26, lp.h - topBand - botBand);
  return { plotX, plotY, plotW, plotH };
}

function getStudentToPlotX(plotX: number, plotW: number, gridMin: number, gridMax: number) {
  const span = Math.max(1e-6, gridMax - gridMin);
  return (x: number) => plotX + ((x - gridMin) / span) * plotW;
}

export const labM2GaussianExpFam: LabDefinition<LabM2Sim> = {
  slug: "gaussian-precision-exponential-family",
  code: "M.2",
  pillarId: "ml_theory",
  title: "Multivariate Gaussians, Schur Precision & Exponential Families",
  shortTitle: "Gaussians & Precision",
  subtitle:
    "How slicing a 2D Gaussian shrinks uncertainty via Schur precision, why Student-t shrugs off outliers, and how Beta priors update cleanly with data.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "gaussian-schur",
  controlsSummary:
    "Explore 2D Gaussian conditional slicing, Schur precision complement, Student-t robustness vs outliers, and Beta-Bernoulli conjugate sequential updating.",
  landmarkPapers: ["bishop2006prml"],

  defaultParams: {
    view: "schur",
    rho: 0.1,
    x2Val: 0.0,
    sigma1: 1.0,
    sigma2: 1.0,
    xOut: 1.0,
    nu: 15.0,
    alpha0: 2.0,
    beta0: 2.0,
    trialsN: 5,
    headsM: 2
  },

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { value: "schur", label: "Schur Precision" },
        { value: "student", label: "Student-t Robust" },
        { value: "beta", label: "Beta-Bernoulli" }
      ]
    },
    {
      kind: "slider",
      key: "rho",
      label: "Correlation ρ",
      min: -0.9,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "x2Val",
      label: "Slice x2 Value",
      min: -3.0,
      max: 3.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "sigma1",
      label: "Marginal Std σ1",
      min: 0.5,
      max: 2.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "sigma2",
      label: "Marginal Std σ2",
      min: 0.5,
      max: 2.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "xOut",
      label: "Outlier Position",
      min: 0.0,
      max: 12.0,
      step: 0.5,
      visibleWhen: (p) => String(p.view ?? "schur") === "student"
    },
    {
      kind: "slider",
      key: "nu",
      label: "Student-t d.o.f. ν",
      min: 1.0,
      max: 30.0,
      step: 1.0,
      visibleWhen: (p) => String(p.view ?? "schur") === "student"
    },
    {
      kind: "slider",
      key: "alpha0",
      label: "Beta Prior α0",
      min: 0.5,
      max: 10.0,
      step: 0.5,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    },
    {
      kind: "slider",
      key: "beta0",
      label: "Beta Prior β0",
      min: 0.5,
      max: 10.0,
      step: 0.5,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    },
    {
      kind: "slider",
      key: "trialsN",
      label: "Trial Count N",
      min: 1,
      max: 80,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    },
    {
      kind: "slider",
      key: "headsM",
      label: "Successes m",
      min: 0,
      max: 80,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    }
  ],

  presets: [
    {
      id: "schur-correlated",
      label: "Correlated Schur Slice",
      description:
        "Examine conditional variance reduction in a strongly correlated 2D Gaussian.",
      params: { view: "schur", rho: 0.8, x2Val: 1.0, sigma1: 1.0, sigma2: 1.0 }
    },
    {
      id: "student-outlier",
      label: "Student-t Outlier Rejection",
      description:
        "Compare Gaussian MLE vulnerability with heavy-tailed Student-t robustness.",
      params: { view: "student", xOut: 8.0, nu: 3.0 }
    },
    {
      id: "beta-posterior",
      label: "Beta Posterior Updating",
      description:
        "Sequential Bayesian updating of a conjugate Beta prior with Binomial trials.",
      params: { view: "beta", alpha0: 2.0, beta0: 2.0, trialsN: 30, headsM: 22 }
    }
  ],

  initSim: (params: LabParams): LabM2Sim => {
    const activeView = String(params.view ?? "schur");
    const rho = Number(params.rho ?? 0.1);
    const x2Val = Number(params.x2Val ?? 0.0);
    const sigma1 = Number(params.sigma1 ?? 1.0);
    const sigma2 = Number(params.sigma2 ?? 1.0);
    const xOut = Number(params.xOut ?? 1.0);
    const nu = Number(params.nu ?? 15.0);
    const alpha0 = Number(params.alpha0 ?? 2.0);
    const beta0 = Number(params.beta0 ?? 2.0);
    const trialsN = Math.round(Number(params.trialsN ?? 5));
    const headsM = clamp(Math.round(Number(params.headsM ?? 2)), 0, trialsN);

    return {
      rho,
      x2Val,
      sigma1,
      sigma2,
      xOut,
      nu,
      alpha0,
      beta0,
      trialsN,
      headsM,
      activeView,
      lastParamView: activeView,
      lastParamRho: rho,
      lastParamX2Val: x2Val,
      lastParamSigma1: sigma1,
      lastParamSigma2: sigma2,
      lastParamXOut: xOut,
      lastParamNu: nu,
      lastParamAlpha0: alpha0,
      lastParamBeta0: beta0,
      lastParamTrialsN: trialsN,
      lastParamHeadsM: headsM
    };
  },

  stepSim: (sim: LabM2Sim, _dt: number, params: LabParams) => {
    syncSimWithParams(sim, params);
  },

  resetSim: (sim: LabM2Sim, params: LabParams) => {
    const fresh = labM2GaussianExpFam.initSim(params);
    Object.assign(sim, fresh);
  },

  getHud: (sim: LabM2Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const view = sim.activeView;
    if (view === "schur") {
      const part = computePartitionedGaussian({
        rho: sim.rho,
        x2Val: sim.x2Val,
        sigma1: sim.sigma1,
        sigma2: sim.sigma2
      });
      return [
        { label: "View", value: "Schur Precision", tone: "blue" },
        { label: "Corr ρ", value: sim.rho.toFixed(2), tone: "ink" },
        { label: "Slice x2", value: sim.x2Val.toFixed(2), tone: "orange" },
        { label: "Cond Var", value: part.conditional.variance.toFixed(3), tone: "purple" },
        { label: "Schur Prec", value: part.conditional.schurPrecisionVar.toFixed(3), tone: "blue" }
      ];
    } else if (view === "student") {
      const stud = computeStudentTVsGaussian({
        xOut: sim.xOut,
        nu: sim.nu
      });
      return [
        { label: "View", value: "Student-t Robust", tone: "blue" },
        { label: "Outlier x", value: sim.xOut.toFixed(1), tone: "red" },
        { label: "DoF ν", value: sim.nu.toFixed(0), tone: "purple" },
        { label: "Gauss Mean", value: stud.gaussianMle.mean.toFixed(2), tone: "orange" },
        { label: "Student Est", value: stud.studentRobust.mu.toFixed(2), tone: "green" }
      ];
    } else {
      const betaRes = computeBetaBernoulli({
        alpha0: sim.alpha0,
        beta0: sim.beta0,
        trialsN: sim.trialsN,
        headsM: sim.headsM
      });
      return [
        { label: "View", value: "Beta Bernoulli", tone: "blue" },
        { label: "Trials N", value: String(betaRes.trialsN), tone: "ink" },
        { label: "Success m", value: String(betaRes.headsM), tone: "green" },
        { label: "MLE m/N", value: betaRes.mle.toFixed(3), tone: "orange" },
        { label: "Post Mean", value: betaRes.posteriorMean.toFixed(3), tone: "purple" }
      ];
    }
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Two Sensors Puzzle",
      title: "1. Two Correlated Sensors: Marginal vs. Conditional Belief",
      body: "Imagine a delivery drone trying to hold steady altitude in gusty wind using two noisy sensors. A barometer tracks altitude error $x_1$, and an inertial sensor tracks vertical drift $x_2$. Before reading the inertial sensor, our belief about altitude error $x_1$ is the **marginal distribution** $p(x_1)$, which simply averages over every possible value of $x_2$. Once we read an exact number for $x_2$, our updated belief narrows into the **conditional distribution** $p(x_1 \\mid x_2)$, read as the probability of $x_1$ given $x_2$.\n\nWhy does this distinction matter in practice? Without conditioning, a robot wastes half its sensor suite and keeps wide uncertainty even when a second gauge holds strong clues. On the left panel, the solid blue loop marks one standard deviation ($1\\sigma$) and the dashed gray loop marks two standard deviations ($2\\sigma$) of the joint 2D bell curve, crossed by the dashed orange horizontal slice at $x_2$. On the right panel, dashed gray $p(x_1)$ and solid purple $p(x_1 \\mid x_2)$ overlap completely right now because correlation $\\rho = 0$, meaning the two sensors move independently. Next, we tilt the ellipse to see how coupling turns a reading of $x_2$ into sharper certainty about $x_1$.",
      callout:
        "At zero correlation ($\\rho = 0$), the joint contours are symmetric circles and reading $x_2$ reveals nothing about $x_1$, so purple $p(x_1 \\mid x_2)$ matches dashed gray $p(x_1)$ identically.",
      presetPatch: { view: "schur", rho: 0.0, x2Val: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Precision & Schur",
      title: "2. Precision Matrices and the Schur Complement",
      body: "Slide 1 showed that independent sensors cannot help each other. Now the correlation is $\\rho = 0.7$, tilting the blue and gray joint ellipses along a diagonal ridge. Whenever two sensors move together, slicing at $x_2 = 1.0$ shifts our best guess for $x_1$ rightward and squeezes the solid purple conditional curve taller and narrower than the dashed gray marginal curve. To measure that sharpness cleanly, statisticians define **precision** as inverse variance, written $1 / \\sigma^2$, where a narrow, confident bell curve has high precision and a wide, uncertain curve has low precision.\n\nWhy do robotics engineers prefer the **precision matrix** $\\Lambda = \\Sigma^{-1}$ (the inverse of the joint covariance matrix $\\Sigma$) over covariance itself? In Simultaneous Localization and Mapping (SLAM), a robot links thousands of poses and landmarks, making covariance $\\Sigma$ completely dense while exact zeros in $\\Lambda$ record which variables have no direct physical link. When we condition on $x_2$, the remaining precision of $x_1$ equals the upper-left block $\\Lambda_{11}$, whose inverse is the **Schur complement** $\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21}$. That algebra shrinks conditional variance by the exact factor $1 - \\rho^2$. Next, we see what happens when a single bad sensor spike breaks ordinary Gaussian assumptions.",
      callout:
        "Compare the right-hand curves at $\\rho = 0.7$: conditioning on $x_2 = 1.0$ shifts solid purple $p(x_1 \\mid x_2)$ rightward and shrinks its variance below dashed gray $p(x_1)$.",
      presetPatch: { view: "schur", rho: 0.7, x2Val: 1.0 }
    },
    {
      id: "intro-3",
      kicker: "Heavy Tails",
      title: "3. Heavy Tails: Why Student-t Shrugs Off Outliers",
      body: "Slides 1 and 2 assumed sensor errors follow clean Gaussian bell curves, which works well until real hardware glitches. A lidar beam bouncing off wet glass or a GPS signal echoing off a tall building can inject one wild outlier measurement $x_{\\text{out}}$, shown by the red drag handle on the left plot. Standard Gaussian **maximum likelihood estimation (MLE)** chooses the center that minimizes squared distances $(x - \\mu)^2$. Because errors are squared, a single spike at distance `9` pulls `81` times harder than a clean blue point at distance `1`, dragging the dashed orange Gaussian curve far away from the true cluster.\n\nHow do we keep one bad reading from hijacking our state estimate without hand-coding brittle deletion thresholds? We swap the Gaussian for a **Student-t distribution**, a bell curve with heavier outer wings controlled by a knob called **degrees of freedom** $\\nu$. Large $\\nu$ looks almost Gaussian, while small $\\nu$ gives thick polynomial tails that treat rare wild spikes as plausible glitches instead of emergencies. During fitting via **Expectation-Maximization (EM)**, each point gets an automatic trust weight $w_i$ between `0` and `1`; distant outliers receive tiny weight $w_{\\text{out}}$ near zero, keeping the solid green Student-t curve locked onto the clean blue dots. Next, we turn to updating beliefs online without storing every past sample.",
      callout:
        "On the right readout at $\\nu = 3$, the outlier earns a tiny EM trust weight $w_{\\text{out}}$, leaving the green Student-t mean anchored while the orange Gaussian mean drifts rightward.",
      presetPatch: { view: "student", xOut: 9.0, nu: 3.0 }
    },
    {
      id: "intro-4",
      kicker: "Exponential Families",
      title: "4. Exponential Families, Sufficient Statistics, and Beta Priors",
      body: "Slide 3 handled corrupted readings in a fixed batch of data. Now imagine an autonomous drone checking a radio link `100` times per second to estimate its true success probability $\\theta$ between `0` and `1`. Storing millions of raw pass-or-fail logs on an embedded microcontroller would quickly exhaust memory. **Exponential family** distributions solve this problem by compressing an entire dataset into a tiny fixed-size summary called **sufficient statistics** $u(x)$, such as simply counting $m$ successes out of $N$ trials.\n\nWhy is this family mathematically remarkable? Every member shares one template $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$, where the **log-partition function** $A(\\theta)$ normalizes the density and acts as a moment machine: its first derivative gives the mean of $u(x)$, and its second derivative gives its covariance. Even better, pairing Bernoulli pass-or-fail trials with a **conjugate Beta prior** $\\mathrm{Beta}(\\alpha_0, \\beta_0)$ means the prior and posterior belong to the exact same family. Think of $\\alpha_0$ and $\\beta_0$ as starting pseudo-counts of virtual successes and failures; after $m$ real successes and $N - m$ failures, the updated purple posterior on the right is simply $\\mathrm{Beta}(\\alpha_0 + m, \\beta_0 + N - m)$ with zero numerical integration. Next, we unite all three tools before you take the controls.",
      callout:
        "With `20` trials and `14` successes, the purple posterior Beta density on the right sharpens tightly around the dashed orange empirical rate $m/N = 0.70$.",
      presetPatch: { view: "beta", alpha0: 2.0, beta0: 2.0, trialsN: 20, headsM: 14 }
    },
    {
      id: "intro-5",
      kicker: "Connected Toolkit",
      title: "5. One Connected Toolkit for Online State Estimation",
      body: "Notice how Slides 1 through 4 fit together into the practical backbone of probabilistic robotics and machine learning. First, **Gaussian conditioning and Schur precision** let a robot fuse correlated sensors and eliminate observed variables inside sparse SLAM factor graphs without inverting giant dense covariance matrices. Second, **heavy-tailed Student-t models** act as a built-in shock absorber so a single multipath spike or sensor dropout cannot pull the fused estimate off course.\n\nThird, **exponential family conjugacy** replaces unbounded history buffers with constant-memory counter updates, a pattern that reappears whenever we track online sensor reliability or Bayesian linear weights in [Lab M.3](#lab=bias-variance-evidence-laplace). On screen now, strong positive correlation ($\\rho = 0.8$) and a high slice ($x_2 = 1.5$) shift and sharpen the purple conditional curve dramatically. In the four hands-on steps ahead, you will test each of these three mechanisms yourself and measure how quickly uncertainty responds.",
      callout:
        "Every curve, Schur precision readout, outlier EM weight $w_{\\text{out}}$, and Beta posterior updates analytically as you drag the canvas handles and tune controls.",
      presetPatch: { view: "schur", rho: 0.8, x2Val: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Slice the Correlated 2D Gaussian",
      presetPatch: { view: "schur", rho: 0.1, x2Val: 0.0, sigma1: 1.0, sigma2: 1.0 },
      body: "Let us put Slide 1's sensor-fusion idea to work directly on the live plot. Right now the two sensors are barely coupled, so the blue $1\\sigma$ and gray $2\\sigma$ contours are almost round and the orange horizontal slice sits right through zero. Because $x_2$ gives almost no information about $x_1$, the solid purple conditional curve on the right nearly overlaps the dashed gray marginal curve.\n\nTo turn $x_2$ into a strong positive clue for $x_1$, tilt the joint ellipse upward to the right using the correlation control, then slide the orange `x2` handle upward into the positive half of the plane. Watch the purple dot track the center of the tilted ridge while the solid purple curve shifts cleanly rightward and rises taller than the dashed gray marginal bell.",
      tryPrompt:
        "Create a strongly positively correlated joint Gaussian and take a positive horizontal slice so the purple conditional curve shifts rightward and visibly narrows below the dashed marginal curve.",
      whyExplanation:
        "You just performed conditional Gaussian sensor fusion in two dimensions. Positive correlation tilts the joint density along an upward diagonal ridge, so measuring a high value of $x_2$ rules out negative values of $x_1$ and slides the conditional peak to $\\mu_{1\\mid 2} = \\rho(\\sigma_1 / \\sigma_2) x_2$. At the same time, conditional variance shrinks by $1 - \\rho^2$, making the solid purple density strictly narrower and taller than the dashed marginal $p(x_1)$.",
      takeaway:
        "Conditioning on a positively correlated measurement shifts the posterior mean along the tilted ridge and shrinks variance strictly below the marginal spread.",
      visibleControls: ["view", "rho", "x2Val"],
      visibleLayers: ["ellipse", "sliceLine"],
      focusHandles: ["x2Handle"],
      microCheck: {
        question:
          "Suppose two drone altitude sensors have strong positive correlation $\\rho = 0.8$, and you slide the measured horizontal slice $x_2$ from $0.0$ up to $+2.0$. How does the conditional variance $\\operatorname{Var}(x_1 \\mid x_2)$ change?",
        options: [
          "It grows larger because $+2.0$ lies farther out in the tail of the ellipse.",
          "It stays completely unchanged, because Gaussian conditional variance depends on $\\sigma_1$ and $\\rho$ rather than the slice height $x_2$.",
          "It drops to zero as soon as $x_2$ leaves the $1\\sigma$ contour.",
          "It doubles to match the marginal variance of $x_2$."
        ],
        correctIndex: 1,
        hint: "Inspect the purple curve's width (not its horizontal position) as you drag the orange slice handle up and down at fixed $\\rho$.",
        explanation:
          "In a multivariate Gaussian, $\\operatorname{Var}(x_1 \\mid x_2) = \\sigma_1^2(1 - \\rho^2)$ is completely independent of the observed value $x_2$. Changing $x_2$ shifts the conditional mean $\\mu_{1\\mid 2}$, while the slice width stays constant everywhere."
      },
      goal: {
        prompt: "Establish strong positive sensor correlation and slice well into the positive $x_2$ region so the conditional bell shifts rightward and narrows below the marginal.",
        hint: "Increase Correlation ρ until the blue ellipse tilts clearly upward to the right, then drag the orange x2 handle well above the horizontal axis.",
        check: (sim) => {
          const part = computePartitionedGaussian({
            rho: sim.rho,
            x2Val: sim.x2Val,
            sigma1: sim.sigma1,
            sigma2: sim.sigma2
          });
          return (
            sim.activeView === "schur" &&
            sim.rho > 0.45 &&
            sim.x2Val > 0.8 &&
            part.conditional.variance < part.marginal.variance
          );
        }
      },
      formalization: {
        label: "Conditional Gaussian",
        formula:
          "p(x_1 \\mid x_2) = \\mathcal{N}(\\mu_1 + \\Sigma_{12}\\Sigma_{22}^{-1}(x_2 - \\mu_2),\\; \\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-2",
      title: "Schur Precision & Sparsity",
      presetPatch: { view: "schur", rho: 0.25, x2Val: 1.0, sigma1: 1.0, sigma2: 1.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Bridge to Robotics",
          title: "Why SLAM Prefers Precision Matrices Over Covariance",
          body: "In Step 1, you saw how a single correlated observation narrows uncertainty along a slice. Now scale that picture up to a mobile robot mapping thousands of hallway landmarks. The joint **covariance matrix** $\\Sigma$ quickly fills with nonzero entries because every pose shares indirect error through the chain of past steps, making direct inversion slow and memory-heavy.\n\nSwitching to the **precision matrix** $\\Lambda = \\Sigma^{-1}$ (inverse covariance) flips the computational story completely. Two variables that never interact directly have an exact zero in $\\Lambda$, keeping the matrix sparse even across huge maps. When a SLAM optimizer marginalizes out landmarks or conditions on measurements, it uses the **Schur complement** $\\Lambda_{11} = (\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})^{-1}$ to preserve exact conditional precision without inverting dense blocks.",
          callout:
            "Explore [Lab 4.5](#lab=ekf-factor-graph-slam) to see sparse precision matrices power real-time factor-graph SLAM."
        }
      ],
      body: "Right now correlation is mild, so the solid purple conditional curve on the right is only slightly taller than the dashed gray marginal curve, and the `Var` pill sits close to `0.94`. Remember from Slide 2 that conditional variance equals $\\sigma_1^2(1 - \\rho^2)$, which depends on the square of correlation rather than its sign.\n\nDrive the two sensors into a tightly coupled regime (either strongly positive or strongly negative coupling works equally well) so conditioning eliminates more than `60%` of the marginal variance of $x_1$. You can also experiment with the marginal spread sliders $\\sigma_1$ and $\\sigma_2$ to see how base sensor noise scales the joint ellipse while the Schur precision block $\\Lambda_{11}$ climbs sharply.",
      tryPrompt:
        "Couple the two sensors tightly (positively or negatively) so Schur conditioning eliminates more than `60%` of the marginal variance of $x_1$.",
      whyExplanation:
        "You just demonstrated how strong correlation collapses conditional variance and spikes diagonal Schur precision. Because $\\operatorname{Var}(x_1 \\mid x_2) = \\sigma_1^2(1 - \\rho^2)$ squares $\\rho$, either strong positive or strong negative coupling removes over `60%` of the marginal variance regardless of slice height $x_2$. Taking the reciprocal drives the conditional precision block $\\Lambda_{11}$ sharply upward, which is the exact algebraic gain exploited during factor-graph elimination.",
      takeaway:
        "Precision matrix diagonal blocks equal conditional inverse covariances determined exactly by the Schur complement.",
      visibleControls: ["view", "rho", "sigma1", "sigma2"],
      visibleLayers: ["precisionMatrix", "conditionalPdf"],
      focusHandles: ["x2Handle"],
      goal: {
        prompt: "Create a tightly coupled sensor pair (positive or negative) that cuts conditional variance by more than `60%` relative to the marginal variance.",
        hint: "Push Correlation ρ far toward either the positive or negative end of its range and watch the purple conditional peak sharpen as conditional variance drops below 0.40 of marginal variance.",
        check: (sim) => {
          const part = computePartitionedGaussian({
            rho: sim.rho,
            x2Val: sim.x2Val,
            sigma1: sim.sigma1,
            sigma2: sim.sigma2
          });
          return (
            sim.activeView === "schur" &&
            Math.abs(sim.rho) >= 0.78 &&
            part.conditional.schurPrecisionVar > 0
          );
        }
      },
      formalization: {
        label: "Schur Complement",
        formula:
          "\\Lambda_{11} = \\left( \\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21} \\right)^{-1}",
        citations: ["bishop2006prml", "dellaert2017fg"]
      }
    },
    {
      id: "step-3",
      title: "Student-t Outlier Rejection",
      presetPatch: { view: "student", xOut: 1.0, nu: 15.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Heavy Tails",
          title: "When One Bad Sensor Spike Breaks Squared Error",
          body: "Steps 1 and 2 worked inside the clean Gaussian world, where errors decay exponentially fast in the tails. On real robots, lidar beams reflect off glass doors and GPS receivers catch canyon multipath echoes, creating gross outliers far outside normal noise. Under Gaussian maximum likelihood, the penalty grows with the square of the residual error, so one corrupted reading acts like a giant lever dragging the entire estimate away from the true cluster.\n\nA **Student-t** model replaces rigid exponential tails with flexible polynomial tails by imagining each measurement comes from a Gaussian whose precision is drawn randomly from a Gamma distribution. During Expectation-Maximization (EM) fitting, the algorithm computes an automatic trust weight $w_i$ for every reading. Clean readings keep weights near `1`, while distant outliers quietly drop toward `0` without needing hand-tuned rejection rules.",
          callout:
            "Watch `Outlier EM Weight w` on the right panel fall toward zero as heavy tails down-weight a distant corrupted reading."
        }
      ],
      body: "On the **Student-t Robust** view, the red outlier dot currently sits harmlessly beside the blue clean cluster, and high degrees of freedom keep the solid green Student-t curve looking nearly identical to the dashed orange Gaussian curve. That calm baseline hides how fragile Gaussian estimation becomes the moment a hardware glitch strikes.\n\nStress-test both estimators by dragging the red **Out** handle far out into the right tail to simulate a severe multipath glitch, then switch the Student-t model into a genuinely heavy-tailed regime. Compare the drifting, flattened orange Gaussian curve against the steady green Student-t peak, and check how `Shift S` stays tiny while `Shift G` grows large.",
      tryPrompt:
        "Drag the red outlier far into the right tail and configure a heavy-tailed Student-t regime so the green Student-t mean resists the drift that hijacks the orange Gaussian mean.",
      whyExplanation:
        "You just triggered heavy-tailed outlier rejection via EM reweighting. Moving the corrupted point far from the clean cluster multiplies its quadratic pull on the Gaussian MLE mean, inflating `Shift G` and flattening the orange curve. Lowering degrees of freedom $\\nu$ activates heavy polynomial tails so the EM trust weight $w_i = (\\nu + 1) / (\\nu + d_i^2)$ collapses toward zero for the distant residual $d_i$, keeping the green Student-t location locked on the clean blue points.",
      takeaway:
        "Heavy-tailed Student-t estimation automatically down-weights extreme outliers via EM responsibility weights instead of letting squared errors hijack the mean.",
      visibleControls: ["view", "xOut", "nu"],
      visibleLayers: ["studentPdf", "outlierPoints"],
      focusHandles: ["outlierHandle"],
      microCheck: {
        question:
          "A self-driving car's rangefinder returns nine clean readings near `0.0 m` and one wet-glass reflection at `10.0 m`. Why does fitting a low-$\\nu$ Student-t location model beat a standard Gaussian MLE here?",
        options: [
          "Heavy polynomial tails cause EM to assign a tiny precision weight $w_{\\text{out}}$ to the distant residual, capping its leverage on the estimated center.",
          "Student-t automatically deletes every positive measurement before computing the sample mean.",
          "Gaussian MLE refuses to converge whenever any reading exceeds one standard deviation.",
          "Student-t reduces the degrees of freedom to zero so the variance becomes strictly zero."
        ],
        correctIndex: 0,
        hint: "Compare how fast Gaussian squared error grows with distance versus how Student-t EM weights scale with $1 / (\\nu + d_i^2)$.",
        explanation:
          "As an infinite scale mixture of Gaussians, a low-$\\nu$ Student-t model computes EM trust weights $w_i = (\\nu + 1) / (\\nu + d_i^2)$. For the distant `10.0 m` reflection, $d_i^2$ is huge, driving $w_{\\text{out}}$ near zero so the glitch cannot hijack the mean."
      },
      goal: {
        prompt: "Create a severe far-tail outlier glitch and switch into a heavy-tailed Student-t regime where the green Student-t shift stays dramatically smaller than the orange Gaussian shift.",
        hint: "Drag the red Out handle far to the right past the clean blue cluster, then lower Student-t d.o.f. ν into the heavy-tailed low-ν regime.",
        check: (sim) => {
          const stud = computeStudentTVsGaussian({ xOut: sim.xOut, nu: sim.nu });
          return (
            sim.activeView === "student" &&
            sim.xOut >= 8.5 &&
            sim.nu <= 3.5 &&
            stud.meanShiftStudent < stud.meanShiftGaussian
          );
        }
      },
      formalization: {
        label: "Student-t Scale Mixture",
        formula:
          "\\mathrm{St}(x \\mid \\mu, \\sigma^2, \\nu) = \\int_0^\\infty \\mathcal{N}\\!\\left(x \\mid \\mu, \\frac{\\sigma^2}{u}\\right) \\mathrm{Gam}\\!\\left(u \\mid \\frac{\\nu}{2}, \\frac{\\nu}{2}\\right) du",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Beta-Bernoulli Conjugate Priors",
      presetPatch: { view: "beta", alpha0: 2.0, beta0: 2.0, trialsN: 5, headsM: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Bridge to Exponential Families",
          title: "Constant-Memory Belief Updates via Exponential Families",
          body: "Step 3 used iterative EM to tame outliers in continuous measurements. Now return to online binary telemetry: how can an embedded sensor update its belief about an unknown failure rate $\\theta$ forever using only two numbers in RAM? The answer lies in the **exponential family** canonical form $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$.\n\nIn this family, the **log-partition function** $A(\\theta)$ acts as a cumulant generator whose gradient yields expected sufficient statistics $\\mathbb{E}[u(x)]$ and whose Hessian yields their covariance. Pairing a Bernoulli likelihood with its **conjugate Beta prior** keeps the posterior inside the exact same Beta family, so Bayesian updating needs zero numerical integration and simply adds new counts $m$ and $N - m$ onto the prior pseudo-counts $\\alpha_0$ and $\\beta_0$.",
          callout:
            "Compare this online precision growth with Bayesian linear regression in [Lab M.3](#lab=bias-variance-evidence-laplace) and KL mismatch in [Lab M.1](#lab=bayes-decision-kl-divergence)."
        }
      ],
      body: "On the **Beta-Bernoulli** view, only a handful of trials have arrived so far, leaving the purple posterior curve on the right nearly as wide as the gray prior curve on the left. With so little evidence, the prior pseudo-counts still pull the purple `Post Mean` noticeably away from the dashed orange empirical rate $m/N$.\n\nSimulate a long stream of incoming binary telemetry by accumulating a large batch of trials, and explore shifting the observed success count or prior pseudo-count $\\alpha_0$. Watch the purple posterior density narrow dramatically around the dashed orange MLE line as real data overwhelm the starting prior.",
      tryPrompt:
        "Accumulate a large stream of binary trials in the Beta-Bernoulli view so incoming sufficient statistics overwhelm the prior and tightly concentrate the purple posterior around the orange MLE line.",
      whyExplanation:
        "You just observed Bayesian consistency in closed form through exponential-family conjugacy. Each new Bernoulli observation adds `1` directly to either $\\alpha_N = \\alpha_0 + m$ or $\\beta_N = \\beta_0 + N - m$, so total effective evidence $\\alpha_N + \\beta_N$ grows linearly with $N$. Because Beta posterior variance shrinks roughly as $1 / N$, accumulating dozens of trials squeezes the purple density into a sharp spike centered right on the empirical frequency $m / N$.",
      takeaway:
        "Sufficient statistics accumulate by closed-form addition in exponential family conjugate updating, shrinking posterior variance as $N$ grows.",
      visibleControls: ["view", "alpha0", "trialsN", "headsM"],
      visibleLayers: ["priorPdf", "posteriorPdf"],
      focusHandles: [],
      goal: {
        prompt: "Collect enough binary trials in the Beta-Bernoulli view to overwhelm the prior and sharply concentrate the purple posterior bell around the empirical MLE rate.",
        hint: "Stay in the Beta-Bernoulli view and increase Trial Count N into the dozens while watching the purple posterior density peak narrow around the dashed orange MLE line.",
        check: (sim) => {
          const betaRes = computeBetaBernoulli({
            alpha0: sim.alpha0,
            beta0: sim.beta0,
            trialsN: sim.trialsN,
            headsM: sim.headsM
          });
          return (
            sim.activeView === "beta" &&
            betaRes.trialsN >= 40 &&
            betaRes.posteriorVariance < 0.1
          );
        }
      },
      formalization: {
        label: "Beta Posterior Update",
        formula: "p(\\theta \\mid m, N) = \\mathrm{Beta}(\\alpha_0 + m,\\; \\beta_0 + N - m)",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Conditional Variance vs. Marginal Variance",
      question:
        "A drone fuses a barometer $x_1$ and an inertial sensor $x_2$ modeled as a bivariate Gaussian with correlation $\\rho = -0.75$. After observing $x_2$, how does the conditional variance $\\operatorname{Var}(x_1 \\mid x_2)$ compare to the marginal variance $\\operatorname{Var}(x_1)$?",
      options: [
        "It increases because negative correlation adds opposing sensor noise.",
        "It is strictly smaller by the factor $1 - \\rho^2$, because knowing a correlated variable removes uncertainty regardless of the sign of $\\rho$.",
        "It stays identical whenever the observed slice equals $x_2 = 0$.",
        "It drops to zero as soon as $x_2$ is measured exactly."
      ],
      correctIndex: 1,
      hint: "Check how $\\rho$ enters the conditional variance formula $\\Sigma_{11}(1 - \\rho^2)$.",
      explanation:
        "For any jointly Gaussian pair, $\\operatorname{Var}(x_1 \\mid x_2) = \\Sigma_{11}(1 - \\rho^2)$. Because $\\rho$ is squared, $\\rho = -0.75$ cuts uncertainty by $56.25\\%$ just like $+0.75$, regardless of the slice value $x_2$."
    },
    {
      id: "q2",
      title: "Why SLAM Uses Precision Matrices",
      question:
        "In a large robot SLAM problem with thousands of poses and landmarks, why do solvers store and eliminate the precision matrix $\\Lambda = \\Sigma^{-1}$ using the Schur complement instead of maintaining the full covariance matrix $\\Sigma$?",
      options: [
        "Because covariance matrices are always singular and cannot be stored in floating point.",
        "Because precision matrices force all correlation coefficients $\\rho$ to equal zero.",
        "Because covariance matrices eliminate the need for Gaussian assumptions.",
        "Because exact zeros in $\\Lambda$ encode conditional independence (keeping $\\Lambda$ sparse), and the Schur complement yields exact conditional precision blocks $\\Lambda_{11}$."
      ],
      correctIndex: 3,
      hint: "Contrast marginal correlations in $\\Sigma$ against direct factor connections in $\\Lambda = \\Sigma^{-1}$.",
      explanation:
        "Two distant robot poses are marginally correlated through the trajectory chain (making $\\Sigma$ dense), yet conditionally independent given intermediate poses (leaving exact zeros in $\\Lambda$). Block inversion via the Schur complement preserves sparsity while computing exact conditional precisions $\\Lambda_{11} = (\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})^{-1}$."
    },
    {
      id: "q3",
      title: "Student-t Outlier Resistance",
      question:
        "A lidar rangefinder stream contains one gross multipath reflection far from a tight cluster of clean readings. Why does a low-$\\nu$ Student-t model remain accurate while Gaussian MLE shifts sharply?",
      options: [
        "Student-t has heavy polynomial tails that act as a scale mixture of Gaussians, assigning small EM trust weights $w_{\\text{out}}$ to distant residuals.",
        "Student-t drops every observation whose distance from zero exceeds $\\nu$.",
        "Gaussian MLE assumes infinite variance, which makes the sample mean drift randomly.",
        "Student-t replaces all residuals with their absolute sign before averaging."
      ],
      correctIndex: 0,
      hint: "Compare quadratic squared-error leverage against EM responsibility weight $w_i = (\\nu + 1)/(\\nu + d_i^2)$.",
      explanation:
        "Gaussian negative log-likelihood grows quadratically with error, giving distant outliers unbounded leverage. Student-t's heavy polynomial tails down-weight distant residuals via $w_i = (\\nu + 1) / (\\nu + d_i^2)$, keeping the estimated location anchored on the clean cluster."
    },
    {
      id: "q4",
      title: "Constant-Memory Conjugate Updating",
      question:
        "An embedded flight controller monitors radio packet drops over millions of binary trials using a Beta-Bernoulli model. Why can it compute the exact Bayesian posterior in constant memory?",
      options: [
        "Because it runs Monte Carlo sampling over a sliding window of ten packets.",
        "Because Beta priors discard all data after the first hundred trials.",
        "Because conjugacy compresses the entire history into additive sufficient statistics ($m$ successes and $N - m$ failures) added directly to $\\alpha_0$ and $\\beta_0$.",
        "Because Bernoulli probabilities are always symmetric around `0.5`."
      ],
      correctIndex: 2,
      hint: "Look at what information from $N$ binary trials actually enters $\\mathrm{Beta}(\\alpha_0 + m, \\beta_0 + N - m)$.",
      explanation:
        "Under a conjugate Beta prior, the exact posterior depends on the entire data stream only through the two scalar sufficient statistics $m$ and $N - m$, updating in $O(1)$ time and memory via $\\alpha_N = \\alpha_0 + m$ and $\\beta_N = \\beta_0 + N - m$."
    },
    {
      id: "q5",
      title: "Log-Partition Cumulant Generator",
      question:
        "In an exponential family density $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$, what do the first and second derivatives of the log-partition function $A(\\theta)$ with respect to natural parameter $\\theta$ produce?",
      options: [
        "The prior pseudo-counts $\\alpha_0$ and $\\beta_0$ of the conjugate family.",
        "The mean $\\mathbb{E}[u(x)]$ and covariance $\\operatorname{Cov}[u(x)]$ of the sufficient statistics.",
        "The degrees of freedom $\\nu$ and outlier weight $w_{\\text{out}}$ of a Student-t mixture.",
        "The exact zero entries of the sample covariance matrix $\\Sigma$."
      ],
      correctIndex: 1,
      hint: "Differentiate $A(\\theta) = \\ln \\int h(x)\\exp(\\theta^\\top u(x))\\,dx$ once and twice with respect to $\\theta$.",
      explanation:
        "Because $A(\\theta)$ is the log normalizing constant, differentiating once yields $\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)]$, and differentiating twice yields the positive semi-definite Hessian $\\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)]$, which also proves $A(\\theta)$ is convex."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Partitioned Bivariate Gaussian Density and Marginalization",
      category: "theory",
      markdown:
        "For a jointly Gaussian vector $x = (x_1, x_2)^\\top$ with mean $\\mu = (\\mu_1, \\mu_2)^\\top$ and covariance blocks $\\Sigma_{11} = \\sigma_1^2$, $\\Sigma_{22} = \\sigma_2^2$, $\\Sigma_{12} = \\rho\\sigma_1\\sigma_2$, integrating out $x_2$ simply drops the second coordinate block and returns $p(x_1) = \\mathcal{N}(\\mu_1, \\Sigma_{11})$. Completing the square in $x_1$ at fixed $x_2$ reveals that the conditional mean is linear in $x_2$ while conditional variance shrinks by $1 - \\rho^2$ independently of $x_2$.",
      formula: "p(x_1 \\mid x_2) = \\mathcal{N}\\!\\left(\\mu_1 + \\rho\\frac{\\sigma_1}{\\sigma_2}(x_2 - \\mu_2),\\; \\sigma_1^2(1 - \\rho^2)\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Block Matrix Inversion and the Schur Complement Identity",
      category: "theory",
      markdown:
        "Writing a partitioned Gaussian exponent $-\\frac{1}{2}(x - \\mu)^\\top \\Lambda (x - \\mu)$ in terms of the precision matrix $\\Lambda = \\Sigma^{-1}$ immediately shows that conditioning on $x_2$ freezes the quadratic term in $x_1$ to $-\\frac{1}{2} x_1^\\top \\Lambda_{11} x_1$. Comparing coefficients with the covariance form proves the block inversion identity $\\Lambda_{11} = (\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})^{-1}$, where $S = \\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21}$ is the Schur complement of $\\Sigma_{22}$.",
      formula: "\\Lambda_{11} = S^{-1} = \\left(\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21}\\right)^{-1}",
      citations: ["bishop2006prml", "barfoot2017"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Student-t as an Infinite Scale Mixture of Gaussians",
      category: "theory",
      markdown:
        "The Student-t density arises by placing a Gamma prior $\\mathrm{Gam}(u \\mid \\nu/2, \\nu/2)$ on a latent precision multiplier $u$ inside $\\mathcal{N}(x \\mid \\mu, \\sigma^2 / u)$ and integrating $u$ out analytically. Because the integral blends sharp and wide Gaussians at every scale, its density decays algebraically as $|x - \\mu|^{-(\\nu + 1)}$ rather than exponentially as $\\exp(-x^2/2\\sigma^2)$. As $\\nu \\to \\infty$, the Gamma prior concentrates at $u = 1$ and recovers the ordinary Gaussian.",
      formula: "\\mathrm{St}(x \\mid \\mu, \\sigma^2, \\nu) \\propto \\left(1 + \\frac{(x - \\mu)^2}{\\nu \\sigma^2}\\right)^{-(\\nu + 1)/2}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Canonical Exponential Family Form and Cumulant Generating Property",
      category: "theory",
      markdown:
        "Every exponential family density has the form $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$ with log-partition function $A(\\theta) = \\ln \\int h(x)\\exp(\\theta^\\top u(x))\\,dx$. Differentiating under the integral sign gives $\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)]$ and $\\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)] \\succeq 0$. This convexity guarantees that maximum likelihood estimation has a unique global optimum where model expectations match empirical sufficient statistics.",
      formula: "\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)], \\quad \\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)] \\succeq 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Unifying Gaussian Filtering, Robust Kernels, and Conjugate Tracking",
      category: "systems",
      markdown:
        "Production state estimators combine all three mechanisms in one pipeline: sparse Cholesky or Schur elimination updates the Gaussian pose-landmark precision matrix, iteratively reweighted least squares (IRLS) derived from Student-t or Huber M-estimators down-weights corrupted lidar and GPS residuals on every Gauss-Newton step, and conjugate Beta or Dirichlet counters track online sensor health and loop-closure reliability in constant memory.",
      formula: "\\Delta x = -\\left(J^\\top W J + \\Lambda_{\\text{prior}}\\right)^{-1} J^\\top W r",
      citations: ["barfoot2017", "dellaert2017fg"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Linear Minimum Mean-Square Error Interpretation of Gaussian Slicing",
      category: "theory",
      markdown:
        "In a bivariate Gaussian, the conditional expectation $\\mathbb{E}[x_1 \\mid x_2] = \\mu_1 + \\Sigma_{12}\\Sigma_{22}^{-1}(x_2 - \\mu_2)$ is strictly linear in $x_2$ and equals the optimal minimum mean-square error (MMSE) predictor. The matrix gain $K = \\Sigma_{12}\\Sigma_{22}^{-1}$ is literally the static **Kalman gain** from [Lab R.1](#lab=hmm-forward-backward-kalman-rts), projecting the innovation $(x_2 - \\mu_2)$ onto the hidden state $x_1$ while subtracting $K\\Sigma_{21}$ from the prior covariance.",
      formula: "K = \\Sigma_{12}\\Sigma_{22}^{-1}, \\quad \\Sigma_{1\\mid 2} = \\Sigma_{11} - K\\Sigma_{21}",
      citations: ["bishop2006prml", "kalman1960filter"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Markov Blankets and Conditional Independence Zeros in Precision Matrices",
      category: "architecture",
      markdown:
        "For any jointly Gaussian distribution, $\\Lambda_{ij} = 0$ holds if and only if $x_i$ and $x_j$ are conditionally independent given all remaining variables $x_{\\setminus\\{i,j\\}}$. In factor-graph SLAM, each odometry or landmark factor adds a tiny local Hessian block $J_k^\\top \\Omega_k J_k$ to $\\Lambda$, keeping $\\Lambda$ overwhelmingly sparse even though marginal covariance $\\Sigma = \\Lambda^{-1}$ is completely full. Sparse Cholesky and Schur variable ordering exploit those zeros to achieve near-linear runtime.",
      formula: "\\Lambda_{ij} = 0 \\iff x_i \\perp\\!\\!\\!\\perp x_j \\mid x_{\\setminus \\{i,j\\}}",
      citations: ["dellaert2017fg", "bishop2006prml"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Why Precision Grows Without Bound as Correlation Approaches One",
      category: "systems",
      markdown:
        "Because $\\Lambda_{11} = [\\sigma_1^2(1 - \\rho^2)]^{-1}$, conditional precision explodes toward $+\\infty$ as $|\\rho| \\to 1^-$. On finite-precision floating-point hardware, near-collinear sensors ($|\\rho| > 0.999$) make the covariance matrix $\\Sigma$ severely ill-conditioned, with condition number scaling as $(1 + |\\rho|)/(1 - |\\rho|)$. Square-root information filters (QR factorization of the precision factor $R$ where $\\Lambda = R^\\top R$) halve the effective condition number and prevent numerical loss of positive definiteness.",
      formula: "\\kappa(\\Sigma) \\approx \\frac{1 + |\\rho|}{1 - |\\rho|}, \\quad \\Lambda_{11} = \\frac{1}{\\sigma_1^2(1 - \\rho^2)}",
      citations: ["barfoot2017", "dellaert2017fg"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Redescending Influence Functions in Robust M-Estimation",
      category: "theory",
      markdown:
        "An estimator's sensitivity to an outlier at position $x$ is measured by its **influence function**, proportional to the derivative of the negative log-likelihood $\\psi(r) = \\partial(-\\ln p)/\\partial r$. For a Gaussian, $\\psi(r) = r/\\sigma^2$ grows linearly without bound as $|r| \\to \\infty$. For a Student-t density, $\\psi(r) = (\\nu + 1)r / (\\nu\\sigma^2 + r^2)$ is **redescending**: its pull peaks at $|r| = \\sqrt{\\nu}\\,\\sigma$ and decays back to zero as $|r| \\to \\infty$, letting extreme glitches exert vanishing influence.",
      formula: "\\psi_{\\text{St}}(r) = \\frac{(\\nu + 1) r}{\\nu\\sigma^2 + r^2} \\xrightarrow{|r|\\to\\infty} 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Expectation-Maximization (EM) Updates for the Student-t Model",
      category: "systems",
      markdown:
        "Treating each observation's latent precision multiplier $u_i$ as missing data yields a clean two-step EM loop. In the E-step, the posterior expectation of $u_i$ equals $w_i = (\\nu + 1) / (\\nu + (x_i - \\mu)^2 / \\sigma^2)$, automatically shrinking toward zero for large squared residuals. In the M-step, $\\mu$ and $\\sigma^2$ update via weighted averages using $w_i$, equivalent to iteratively reweighted least squares (IRLS) with monotone log-likelihood ascent.",
      formula: "w_i = \\frac{\\nu + 1}{\\nu + (x_i - \\mu)^2 / \\sigma^2}, \\quad \\mu_{\\text{new}} = \\frac{\\sum_i w_i x_i}{\\sum_i w_i}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Pitman-Koopman-Darmois Theorem and Conjugate Prior Structure",
      category: "theory",
      markdown:
        "The Pitman-Koopman-Darmois theorem states that among smooth distributions whose support does not depend on $\\theta$, only exponential families admit fixed-dimension sufficient statistics for arbitrary sample sizes $N$. Placing the canonical conjugate prior $p(\\theta \\mid \\chi_0, \\nu_0) \\propto \\exp(\\theta^\\top \\chi_0 - \\nu_0 A(\\theta))$ guarantees that multiplying by $N$ likelihood terms simply adds $\\sum_{n=1}^N u(x_n)$ to $\\chi_0$ and $N$ to $\\nu_0$, keeping the posterior algebraically closed.",
      formula: "p(\\theta \\mid \\mathcal{D}) \\propto \\exp\\!\\left(\\theta^\\top\\Big(\\chi_0 + \\sum_{n=1}^N u(x_n)\\Big) - (\\nu_0 + N) A(\\theta)\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Bayesian Shrinkage, Posterior Mean Interpolation, and Variance Scaling",
      category: "systems",
      markdown:
        "The posterior mean of $\\mathrm{Beta}(\\alpha_0 + m, \\beta_0 + N - m)$ is an exact convex combination of the prior mean $\\mu_0 = \\alpha_0 / (\\alpha_0 + \\beta_0)$ and the sample MLE $\\hat{\\theta}_{\\text{MLE}} = m / N$, weighted by effective sample counts $(\\alpha_0 + \\beta_0)$ versus $N$. Even when $m = 0$ or $m = N$ on small batches, the prior pseudo-counts prevent zero-probability collapse (Laplace smoothing), while posterior variance $\\alpha_N\\beta_N / [(\\alpha_N + \\beta_N)^2(\\alpha_N + \\beta_N + 1)]$ decays at rate $\\mathcal{O}(1/N)$.",
      formula: "\\mathbb{E}[\\theta \\mid \\mathcal{D}] = \\frac{\\alpha_0 + \\beta_0}{\\alpha_0 + \\beta_0 + N}\\,\\mu_0 + \\frac{N}{\\alpha_0 + \\beta_0 + N}\\,\\frac{m}{N}",
      citations: ["bishop2006prml"]
    }
  ],

  Inspector: ({ sim, params }: LabInspectorProps<LabM2Sim>) => {
    syncSimWithParams(sim, params);
    const view = sim.activeView;
    const part = computePartitionedGaussian({
      rho: sim.rho,
      x2Val: sim.x2Val,
      sigma1: sim.sigma1,
      sigma2: sim.sigma2
    });
    const stud = computeStudentTVsGaussian({ xOut: sim.xOut, nu: sim.nu });
    const betaRes = computeBetaBernoulli({
      alpha0: sim.alpha0,
      beta0: sim.beta0,
      trialsN: sim.trialsN,
      headsM: sim.headsM
    });

    return React.createElement(
      "div",
      { style: { padding: 12, fontSize: 12, color: PALETTE.ink, fontFamily: "sans-serif" } },
      [
        React.createElement(
          "div",
          { key: "title", style: { fontWeight: 700, marginBottom: 8, fontSize: 13 } },
          "Matrix & Exponential Family Inspector"
        ),
        view === "schur" &&
          React.createElement(
            "div",
            { key: "schur-box", style: { background: PALETTE.soft, padding: 8, borderRadius: 6 } },
            [
              React.createElement(
                "div",
                { key: "s1", style: { fontWeight: 600, marginBottom: 4 } },
                "Partitioned Covariance Σ & Precision Λ"
              ),
              React.createElement(
                "div",
                { key: "matrix", style: { fontFamily: "monospace", fontSize: 11, lineHeight: 1.4 } },
                [
                  `Det = ${
                    part.sigma[0][0] * part.sigma[1][1] - part.sigma[0][1] * part.sigma[1][0] !== 0
                      ? "Valid"
                      : "Singular"
                  }`,
                  React.createElement("br", { key: "b1" }),
                  `Λ[0][0] = ${part.precision[0][0].toFixed(3)}`,
                  React.createElement("br", { key: "b2" }),
                  `Var(x1|x2) = 1/Λ[0][0] = ${part.conditional.schurPrecisionVar.toFixed(3)}`
                ]
              )
            ]
          ),
        view === "student" &&
          React.createElement(
            "div",
            { key: "student-box", style: { background: PALETTE.soft, padding: 8, borderRadius: 6 } },
            [
              React.createElement(
                "div",
                { key: "st1", style: { fontWeight: 600, marginBottom: 4 } },
                "Student-t Robust Scale Mixture"
              ),
              React.createElement(
                "div",
                { key: "stxt", style: { fontFamily: "monospace", fontSize: 11, lineHeight: 1.4 } },
                [
                  `Degrees of Freedom ν = ${stud.studentRobust.nu}`,
                  React.createElement("br", { key: "sb1" }),
                  `Outlier Position = ${stud.outlierVal.toFixed(1)}`,
                  React.createElement("br", { key: "sb2" }),
                  `Outlier EM Weight = ${stud.wOutlier.toFixed(3)}`
                ]
              )
            ]
          ),
        view === "beta" &&
          React.createElement(
            "div",
            { key: "beta-box", style: { background: PALETTE.soft, padding: 8, borderRadius: 6 } },
            [
              React.createElement(
                "div",
                { key: "bt1", style: { fontWeight: 600, marginBottom: 4 } },
                "Beta-Bernoulli Conjugate Update"
              ),
              React.createElement(
                "div",
                { key: "bttxt", style: { fontFamily: "monospace", fontSize: 11, lineHeight: 1.4 } },
                [
                  `Prior: Beta(α0=${betaRes.alpha0.toFixed(1)}, β0=${betaRes.beta0.toFixed(1)})`,
                  React.createElement("br", { key: "bb1" }),
                  `Data: N=${betaRes.trialsN}, m=${betaRes.headsM}`,
                  React.createElement("br", { key: "bb2" }),
                  `Posterior: Beta(${betaRes.alphaN.toFixed(1)}, ${betaRes.betaN.toFixed(1)})`
                ]
              )
            ]
          )
      ]
    );
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM2Sim>) => {
    const sim = state.sim;
    syncSimWithParams(sim, state.params);
    const view = sim.activeView;
    const panels = computeResponsiveTwoPanels(safe, true, true, M2_PANEL_OPTS);

    ctx.fillStyle = PALETTE.white;
    ctx.fillRect(safe.x, safe.y, safe.w, safe.h);

    if (view === "schur") {
      const part = computePartitionedGaussian({
        rho: sim.rho,
        x2Val: sim.x2Val,
        sigma1: sim.sigma1,
        sigma2: sim.sigma2
      });

      const lp = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "2D Joint Gaussian & Slice"
      );
      sim.cachedLeftKey = `schur|${panels.left.x.toFixed(1)},${panels.left.y.toFixed(1)},${panels.left.w.toFixed(1)},${panels.left.h.toFixed(1)}`;
      sim.cachedLeftInner = lp;

      const { cx, cy, scale, handleX, sliceY, clampedSliceY } = getSchurLeftGeom(lp, sim);

      ctx.save();
      ctx.beginPath();
      ctx.rect(lp.x, lp.y, lp.w, lp.h);
      ctx.clip();

      // Grid axes inside left plot area
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lp.x + 8, cy);
      ctx.lineTo(lp.x + lp.w - 30, cy);
      ctx.moveTo(cx, lp.y + 8);
      ctx.lineTo(cx, lp.y + lp.h - 8);
      ctx.stroke();

      // 1-sigma and 2-sigma ellipses
      for (const [ell, col, dash] of [
        [part.ellipse1Sigma, PALETTE.blue, false],
        [part.ellipse2Sigma, PALETTE.mute, true]
      ] as const) {
        ctx.strokeStyle = col;
        ctx.lineWidth = dash ? 1.25 : 2.2;
        ctx.setLineDash(dash ? [4, 4] : []);
        ctx.beginPath();
        ell.forEach(([x1, x2], idx) => {
          const sx = cx + x1 * scale;
          const sy = cy - x2 * scale;
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Horizontal slice line at x2Val
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(lp.x + 8, clampedSliceY);
      ctx.lineTo(handleX, clampedSliceY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Conditional mean intersection marker
      const condScreenX = cx + part.conditional.mean * scale;
      if (sliceY >= lp.y && sliceY <= lp.y + lp.h) {
        ctx.fillStyle = PALETTE.purple;
        ctx.beginPath();
        ctx.arc(condScreenX, clampedSliceY, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.restore();

      const isFocused = state.hoveredHandle === "x2Handle" || state.activeHandle === "x2Handle";
      drawDragHandle(
        ctx,
        { id: "x2Handle", x: handleX, y: clampedSliceY, radius: 11, label: "x2" },
        { hovered: isFocused, active: state.activeHandle === "x2Handle", accent: PALETTE.orange, bounds: lp }
      );

      // Right Panel: Marginal vs Conditional Slice
      const rp = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Marginal vs Conditional"
      );

      const pillsH = drawPillRow(
        ctx,
        [
          { text: "Dash p(x1)", color: PALETTE.slate },
          { text: "Solid p(x1|x2)", color: PALETTE.purple },
          { text: `Var: ${part.conditional.variance.toFixed(2)}`, color: PALETTE.purple },
          { text: `Schur: ${part.conditional.schurPrecisionVar.toFixed(2)}`, color: PALETTE.blue }
        ],
        rp.x + 6,
        rp.y + 3,
        Math.max(40, rp.w - 12),
        { align: "right" }
      );

      const plotX = rp.x + 28;
      const plotY = rp.y + pillsH + 6;
      const plotW = Math.max(40, rp.w - 36);
      const plotH = Math.max(26, rp.h - pillsH - 20);
      const baseY = plotY + plotH;

      const gMin = part.grid1[0];
      const gMax = part.grid1[part.grid1.length - 1];
      const gSpan = Math.max(1e-6, gMax - gMin);
      const toPlotX = (x: number) => plotX + ((x - gMin) / gSpan) * plotW;
      const maxPdf = Math.max(1.05, (1 / (Math.max(0.3, sim.sigma1) * Math.sqrt(2 * Math.PI))) * 2.4);
      const toPlotY = (pdfVal: number) => baseY - (pdfVal / maxPdf) * (plotH - 4);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const schurTicks = plotH < 38 ? [0, maxPdf] : [0, maxPdf * 0.5, maxPdf];
      for (const tv of schurTicks) {
        const label = tv === 0 ? "0" : tv.toFixed(2);
        ctx.fillText(label, plotX - 4, toPlotY(tv));
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      // Conditional mean vertical guide
      const condMeanX = toPlotX(part.conditional.mean);
      ctx.strokeStyle = "rgba(98, 80, 214, 0.35)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(condMeanX, plotY + 2);
      ctx.lineTo(condMeanX, baseY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Conditional slice p(x1 | x2) (solid purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      part.grid1.forEach((x1, idx) => {
        const sx = toPlotX(x1);
        const sy = toPlotY(part.conditionalPdf[idx]);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Marginal p(x1) curve (dashed slate, drawn over solid so overlap at rho=0 remains distinct)
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.9;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      part.grid1.forEach((x1, idx) => {
        const sx = toPlotX(x1);
        const sy = toPlotY(part.marginalPdf[idx]);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "9px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(gMin.toFixed(1), plotX + 10, baseY + 2);
      ctx.fillText("0.0", toPlotX(0), baseY + 2);
      ctx.fillText(gMax.toFixed(1), plotX + plotW - 10, baseY + 2);
    } else if (view === "student") {
      const stud = computeStudentTVsGaussian({
        xOut: sim.xOut,
        nu: sim.nu
      });

      const lp = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Robust Curves & Outlier"
      );
      sim.cachedLeftKey = `student|${panels.left.x.toFixed(1)},${panels.left.y.toFixed(1)},${panels.left.w.toFixed(1)},${panels.left.h.toFixed(1)}`;
      sim.cachedLeftInner = lp;

      drawPillRow(
        ctx,
        [
          { text: "Dash Gauss", color: PALETTE.orange },
          { text: "Solid Student-t", color: PALETTE.green }
        ],
        lp.x + 6,
        lp.y + 3,
        Math.max(40, lp.w - 12),
        { align: "right" }
      );

      const { plotX, plotY, plotW, plotH } = getStudentLeftPlotBox(lp);
      const baseY = plotY + plotH;
      const gMin = stud.grid[0];
      const gMax = stud.grid[stud.grid.length - 1];
      const toPlotX = getStudentToPlotX(plotX, plotW, gMin, gMax);
      const maxPdf = 0.55;
      const toPlotY = (pdfVal: number) => baseY - (pdfVal / maxPdf) * (plotH - 4);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const studTicks =
        plotH < 40
          ? [
              { val: 0, label: "0" },
              { val: 0.5, label: "0.50" }
            ]
          : [
              { val: 0, label: "0" },
              { val: 0.25, label: "0.25" },
              { val: 0.5, label: "0.50" }
            ];
      for (const tk of studTicks) {
        ctx.fillText(tk.label, plotX - 4, toPlotY(tk.val));
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      // Clean points along baseline
      ctx.fillStyle = PALETTE.blue;
      stud.cleanPoints.forEach((p) => {
        const sx = toPlotX(p);
        ctx.beginPath();
        ctx.arc(sx, baseY - 5, 3.5, 0, 2 * Math.PI);
        ctx.fill();
      });

      // Gaussian PDF (orange dashed)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      stud.grid.forEach((x, idx) => {
        const sx = toPlotX(x);
        const sy = toPlotY(stud.gaussianPdf[idx]);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Student-t PDF (green solid)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      stud.grid.forEach((x, idx) => {
        const sx = toPlotX(x);
        const sy = toPlotY(stud.studentPdf[idx]);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "9px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("-4", toPlotX(-4) + 6, baseY + 2);
      ctx.fillText("0", toPlotX(0), baseY + 2);
      ctx.fillText("6", toPlotX(6), baseY + 2);
      ctx.fillText("14", toPlotX(14) - 8, baseY + 2);

      // Outlier drag handle
      const outX = clamp(toPlotX(stud.outlierVal), plotX + 10, plotX + plotW - 10);
      const outY = baseY - 14;
      const isOutFocused =
        state.hoveredHandle === "outlierHandle" || state.activeHandle === "outlierHandle";
      drawDragHandle(
        ctx,
        { id: "outlierHandle", x: outX, y: outY, radius: 11, label: "Out" },
        {
          hovered: isOutFocused,
          active: state.activeHandle === "outlierHandle",
          accent: PALETTE.red,
          bounds: lp
        }
      );

      // Right Panel: Estimates & EM Weight
      const rp = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Robustness & EM Weights"
      );

      const pillsH = drawPillRow(
        ctx,
        [
          { text: `Shift G: ${stud.meanShiftGaussian.toFixed(2)}`, color: PALETTE.orange },
          { text: `Shift S: ${stud.meanShiftStudent.toFixed(2)}`, color: PALETTE.green }
        ],
        rp.x + 6,
        rp.y + 3,
        Math.max(40, rp.w - 12),
        { align: "center" }
      );

      const bodyTop = rp.y + pillsH + 8;
      const bodyH = Math.max(30, rp.h - pillsH - 12);
      const rcx = rp.x + rp.w * 0.5;
      const lines = [
        { label: `Gauss MLE Mean: ${stud.gaussianMle.mean.toFixed(2)}`, color: PALETTE.orange },
        { label: `Student-t Mean: ${stud.studentRobust.mu.toFixed(2)}`, color: PALETTE.green },
        { label: `Outlier EM Weight w: ${stud.wOutlier.toFixed(3)}`, color: PALETTE.purple }
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(rp.x, bodyTop, rp.w, bodyH);
      ctx.clip();

      const fs = bodyH < 56 || rp.w < 220 ? 10 : 11.5;
      ctx.font = `600 ${fs}px Inter, ui-sans-serif, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const stepY = bodyH / lines.length;
      lines.forEach((line, idx) => {
        ctx.fillStyle = line.color;
        ctx.fillText(line.label, rcx, bodyTop + stepY * (idx + 0.5));
      });
      ctx.restore();
    } else {
      const betaRes = computeBetaBernoulli({
        alpha0: sim.alpha0,
        beta0: sim.beta0,
        trialsN: sim.trialsN,
        headsM: sim.headsM
      });

      // Left Panel: Prior & Likelihood
      const lp = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Prior & Likelihood"
      );

      const leftPillsH = drawPillRow(
        ctx,
        [
          { text: "Prior Beta", color: PALETTE.slate },
          { text: "Likelihood", color: PALETTE.orange }
        ],
        lp.x + 6,
        lp.y + 3,
        Math.max(40, lp.w - 12),
        { align: "right" }
      );

      const lPlotX = lp.x + 10;
      const lPlotY = lp.y + leftPillsH + 6;
      const lPlotW = Math.max(40, lp.w - 20);
      const lPlotH = Math.max(26, lp.h - leftPillsH - 20);
      const lBaseY = lPlotY + lPlotH;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(lPlotX, lPlotY, lPlotW, lPlotH);

      const maxPrior = Math.max(...betaRes.priorPdf, 1.0) * 1.1;
      const maxLik = Math.max(...betaRes.likelihoodShape, 1e-6) * 1.1;

      ctx.save();
      ctx.beginPath();
      ctx.rect(lPlotX, lPlotY, lPlotW, lPlotH);
      ctx.clip();

      // Prior PDF (slate)
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 2;
      ctx.beginPath();
      betaRes.grid.forEach((th, idx) => {
        const sx = lPlotX + th * lPlotW;
        const sy = lBaseY - clamp(betaRes.priorPdf[idx] / maxPrior, 0, 1) * (lPlotH - 4);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Likelihood shape (orange)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      betaRes.grid.forEach((th, idx) => {
        const sx = lPlotX + th * lPlotW;
        const sy = lBaseY - clamp(betaRes.likelihoodShape[idx] / maxLik, 0, 1) * (lPlotH - 4);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "9px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("0.0", lPlotX + 8, lBaseY + 2);
      ctx.fillText("0.5", lPlotX + lPlotW * 0.5, lBaseY + 2);
      ctx.fillText("1.0", lPlotX + lPlotW - 8, lBaseY + 2);

      // Right Panel: Posterior Beta
      const rp = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Posterior Beta"
      );

      const rightPillsH = drawPillRow(
        ctx,
        [
          { text: `Post Mean: ${betaRes.posteriorMean.toFixed(2)}`, color: PALETTE.purple },
          { text: `MLE: ${betaRes.mle.toFixed(2)}`, color: PALETTE.orange }
        ],
        rp.x + 6,
        rp.y + 3,
        Math.max(40, rp.w - 12),
        { align: "right" }
      );

      const rPlotX = rp.x + 28;
      const rPlotY = rp.y + rightPillsH + 6;
      const rPlotW = Math.max(40, rp.w - 36);
      const rPlotH = Math.max(26, rp.h - rightPillsH - 20);
      const rBaseY = rPlotY + rPlotH;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rPlotX, rPlotY, rPlotW, rPlotH);

      const maxPost = 8.5;
      const peakPost = Math.max(...betaRes.posteriorPdf);
      const betaCapped = peakPost > maxPost;

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const betaTicks =
        rPlotH < 38
          ? [
              { val: 0, label: "0" },
              { val: 8.5, label: betaCapped ? "8.5↑" : "8.5" }
            ]
          : [
              { val: 0, label: "0" },
              { val: 4.25, label: "4.25" },
              { val: 8.5, label: betaCapped ? "8.5↑" : "8.5" }
            ];
      for (const tk of betaTicks) {
        const ty = rBaseY - (tk.val / maxPost) * (rPlotH - 4);
        ctx.fillText(tk.label, rPlotX - 4, ty);
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(rPlotX, rPlotY, rPlotW, rPlotH);
      ctx.clip();

      // MLE dashed marker
      const mleX = rPlotX + betaRes.mle * rPlotW;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(mleX, rPlotY + 2);
      ctx.lineTo(mleX, rBaseY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Posterior PDF (purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      betaRes.grid.forEach((th, idx) => {
        const sx = rPlotX + th * rPlotW;
        const sy = rBaseY - (betaRes.posteriorPdf[idx] / maxPost) * (rPlotH - 4);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "9px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("0.0", rPlotX + 8, rBaseY + 2);
      ctx.fillText("0.5", rPlotX + rPlotW * 0.5, rBaseY + 2);
      ctx.fillText("1.0", rPlotX + rPlotW - 8, rBaseY + 2);
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM2Sim>): DragHandle[] => {
    const sim = state.sim;
    syncSimWithParams(sim, state.params);
    const view = sim.activeView;
    const handles: DragHandle[] = [];

    if (view === "schur") {
      const lp = getLeftInner(safe, sim);
      const { handleX, clampedSliceY } = getSchurLeftGeom(lp, sim);
      handles.push({
        id: "x2Handle",
        x: handleX,
        y: clampedSliceY,
        radius: 11,
        label: "x2"
      });
    } else if (view === "student") {
      const lp = getLeftInner(safe, sim);
      const { plotX, plotY, plotW, plotH } = getStudentLeftPlotBox(lp);
      const baseY = plotY + plotH;
      const toPlotX = getStudentToPlotX(plotX, plotW, -4, 14);
      const outX = clamp(toPlotX(sim.xOut), plotX + 10, plotX + plotW - 10);
      handles.push({
        id: "outlierHandle",
        x: outX,
        y: baseY - 14,
        radius: 11,
        label: "Out"
      });
    }

    return handles;
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM2Sim) => {
    if (handleId === "x2Handle" && sim.activeView === "schur") {
      const lp = getLeftInner(ctx.safe, sim);
      const { cy, scale } = getSchurLeftGeom(lp, sim);
      const rawX2 = (cy - ctx.y) / Math.max(1e-6, scale);
      const nextX2 = Math.round(clamp(rawX2, -3.0, 3.0) * 10) / 10;
      sim.x2Val = nextX2;
      ctx.setParam?.("x2Val", nextX2);
    } else if (handleId === "outlierHandle" && sim.activeView === "student") {
      const lp = getLeftInner(ctx.safe, sim);
      const { plotX, plotW } = getStudentLeftPlotBox(lp);
      const gMin = -4;
      const gMax = 14;
      const rawOut = gMin + ((ctx.x - plotX) / Math.max(1, plotW)) * (gMax - gMin);
      const nextOut = Math.round(clamp(rawOut, 0.0, 12.0) * 2) / 2;
      sim.xOut = nextOut;
      ctx.setParam?.("xOut", nextOut);
    }
  }
};
