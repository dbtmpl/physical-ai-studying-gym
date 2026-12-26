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
      title: "Barometer & Altimeter Sensor Fusion",
      body: "Suppose a drone fuses two noisy sensors: a barometer measuring altitude error $x_1$ and a vertical inertial measurement unit (IMU) tracking vertical drift $x_2$. Before reading $x_2$, our uncertainty about $x_1$ is the **marginal distribution** $p(x_1)$, drawn as the dashed grey curve on the right. Once we measure $x_2$ (the dashed orange horizontal slice line on the left), our updated belief becomes the **conditional distribution** $p(x_1 \\mid x_2)$, drawn in solid purple. The left panel shows joint Gaussian contours ($1\\sigma$ solid blue, $2\\sigma$ dashed grey); at correlation $\\rho = 0$, both right-hand curves overlap identically.",
      callout:
        "When $\\rho = 0$, knowing $x_2$ reveals nothing about $x_1$, so $p(x_1 \\mid x_2)$ matches $p(x_1)$; nonzero $\\rho$ tilts the ellipse and narrows the purple curve.",
      presetPatch: { view: "schur", rho: 0.0, x2Val: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Precision & Schur",
      title: "Precision Matrices & Schur Complements",
      body: "Statisticians define **precision** as inverse variance ($1/\\text{variance}$): sharp certainty means high precision, while wide spread means low precision. In Simultaneous Localization and Mapping (SLAM), factor graphs connect robot poses and landmarks using the **precision matrix** $\\Lambda = \\Sigma^{-1}$, because exact zero entries in $\\Lambda$ reveal conditional independence even when covariance $\\Sigma$ is dense. Conditioning on $x_2$ isolates the upper-left precision block $\\Lambda_{11} = (\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})^{-1}$ via the **Schur complement**. That shrinks conditional variance to $\\Sigma_{11}(1 - \\rho^2)$.",
      callout:
        "At $\\rho = 0.7$, compare the taller, shifted solid purple $p(x_1 \\mid x_2)$ curve against the wider dashed grey marginal $p(x_1)$.",
      presetPatch: { view: "schur", rho: 0.7, x2Val: 1.0 }
    },
    {
      id: "intro-3",
      kicker: "Heavy Tails",
      title: "Student-t Robustness vs Outlier Spikes",
      body: "Real lidar and GPS streams occasionally spit out a wild glitch $x_{\\text{out}}$, shown by the red drag handle. Standard Gaussian maximum likelihood estimation (MLE) minimizes squared residuals $(x - \\mu)^2$, so an outlier at distance $9$ pulls $81$ times harder than a point at distance $1$, dragging the dashed orange curve off the blue clean cluster. The heavy-tailed **Student-t** distribution fixes this with degrees of freedom $\\nu$: small $\\nu \\le 3$ yields fat power-law tails, while $\\nu \\to \\infty$ recovers a Gaussian. Inside Expectation-Maximization (EM), each point receives a trust weight $w_i \\in (0,1]$ that drops $w_{\\text{out}} \\to 0$.",
      callout:
        "Look at the right panel: with $\\nu = 3$ and the outlier at $9.0$, the green Student-t estimate stays anchored while the orange Gaussian mean shifts rightward.",
      presetPatch: { view: "student", xOut: 9.0, nu: 3.0 }
    },
    {
      id: "intro-4",
      kicker: "Exponential Families",
      title: "Conjugate Priors & Log-Partition Cumulants",
      body: "A drone logging sensor dropouts at $100$ Hz cannot keep every past reading in memory to refit probabilities. **Exponential family** densities $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$ compress $N$ readings into fixed-size **sufficient statistics** $u(x)$, such as success count $m$ in $N$ trials. The **log-partition (cumulant) function** $A(\\theta)$ generates moments: $\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)]$ and $\\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)]$. Pairing Bernoulli trials with a **conjugate Beta prior** $\\mathrm{Beta}(\\alpha_0, \\beta_0)$ updates simply to $\\mathrm{Beta}(\\alpha_0 + m, \\beta_0 + N - m)$.",
      callout:
        "On the right panel, $20$ trials with $14$ successes sharpen the purple posterior Beta density tightly around the dashed orange MLE rate $m/N = 0.70$.",
      presetPatch: { view: "beta", alpha0: 2.0, beta0: 2.0, trialsN: 20, headsM: 14 }
    },
    {
      id: "intro-5",
      kicker: "Connected Toolkit",
      title: "Three Pillars of Practical Probabilistic Inference",
      body: "Together, these three ideas form the daily backbone of robot state estimation. First, **Schur conditioning** turns joint correlation into sharper predictions and lets SLAM factor graphs eliminate variables in sparse precision form. Second, **heavy-tailed Student-t weights** keep a single corrupted lidar return or GPS multipath spike from wrecking your fused state estimate. Third, **exponential family conjugacy** lets online beliefs update in constant memory by adding fresh sufficient statistics as new telemetry arrives. In the next four steps, you will stress-test each mechanism directly.",
      callout:
        "Every curve, precision block $\\Lambda_{11}$, EM weight $w_{\\text{out}}$, and Beta posterior updates analytically as you drag handles or tune sliders.",
      presetPatch: { view: "schur", rho: 0.8, x2Val: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Slice the 2D Gaussian",
      presetPatch: { view: "schur", rho: 0.1, x2Val: 0.0, sigma1: 1.0, sigma2: 1.0 },
      body: "Right now correlation sits near zero ($\\rho = 0.1$) and the orange slice sits at $x_2 = 0$. That leaves the ellipses almost round, so the solid purple conditional curve nearly overlaps the dashed grey marginal curve. To see how one sensor narrows another, raise **Correlation** $\\rho$ above $0.45$ so the contours tilt diagonally. Then drag the orange `x2` slice handle upward past $0.8$ (or use the Slice x2 slider) to watch the conditional mean $\\mu_{1\\mid 2}$ glide rightward along the ridge.",
      tryPrompt:
        "Raise Correlation $\\rho > 0.45$ and drag the orange slice handle above $x_2 = 0.8$.",
      whyExplanation:
        "Nonzero $\\rho$ couples the barometer and IMU variables along a tilted axis, so observing $x_2 > 0.8$ rules out much of the ellipse. Mathematically, the peak shifts to $\\mu_{1\\mid 2} = \\rho(\\sigma_1/\\sigma_2)x_2$ while conditional variance shrinks by $1 - \\rho^2$, making the purple curve both narrower and taller than the dashed marginal.",
      takeaway:
        "Conditioning on a correlated measurement shifts the posterior mean and reduces uncertainty strictly below the marginal variance.",
      visibleControls: ["view", "rho", "x2Val"],
      visibleLayers: ["ellipse", "sliceLine"],
      focusHandles: ["x2Handle"],
      goal: {
        prompt: "Set Correlation $\\rho > 0.45$ and drag the slice handle above $x_2 = 0.8$.",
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
          title: "Precision Matrix Sparsity in SLAM",
          body: "Full-pose covariance matrices $\\Sigma$ become dense as a robot maps thousands of landmarks, making repeated inversion costly. Switching to the **precision matrix** $\\Lambda = \\Sigma^{-1}$ (inverse covariance) restores sparsity. Exact zero entries in $\\Lambda$ encode conditional independence between distant poses, letting solvers skip irrelevant pairs. Each elimination step applies the **Schur complement** $\\Lambda_{11} = (\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})^{-1}$ to fold out observed variables cleanly.",
          callout:
            "Explore [Lab 4.5](#lab=ekf-factor-graph-slam) to see factor graph precision structures in mobile robotics."
        }
      ],
      body: "Starting at mild correlation $\\rho = 0.25$ and slice $x_2 = 1.0$, the purple conditional bell is only slightly sharper than the dashed grey marginal bell. Push correlation magnitude $|\\rho|$ to $0.78$ or higher. Optionally test adjusting marginal spreads $\\sigma_1$ and $\\sigma_2$ to see how base sensor widths scale the ellipse. Watch the `Schur` pill and the purple peak as conditional variance collapses and inverse-variance precision $\\Lambda_{11} = 1 / \\operatorname{Var}(x_1 \\mid x_2)$ climbs rapidly.",
      tryPrompt:
        "Push Correlation magnitude $|\\rho| \\ge 0.78$ to watch conditional variance collapse via the Schur complement.",
      whyExplanation:
        "Because $\\operatorname{Var}(x_1 \\mid x_2) = \\sigma_1^2(1 - \\rho^2)$, raising $|\\rho|$ past $0.78$ cuts remaining variance by more than $60\\%$ regardless of the slice height $x_2$. Taking its reciprocal boosts the diagonal precision block $\\Lambda_{11}$ directly, showing how tightly correlated pairs squeeze conditional uncertainty in factor graphs.",
      takeaway:
        "Precision matrix diagonal blocks equal conditional inverse covariances determined exactly by the Schur complement.",
      visibleControls: ["view", "rho", "sigma1", "sigma2"],
      visibleLayers: ["precisionMatrix", "conditionalPdf"],
      focusHandles: ["x2Handle"],
      goal: {
        prompt: "Increase Correlation magnitude $|\\rho| \\ge 0.78$.",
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
        citations: ["bishop2006prml"]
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
          title: "Robust Estimation Under Corrupted Data",
          body: "Laser rangefinders (lidar) and motion sensors (IMUs) occasionally throw extreme multi-path reflections far outside normal measurement noise. Gaussian negative log-likelihood grows quadratically with error. So a single bad reading acts like a huge lever pulling the MLE mean away from the true cluster. Heavy-tailed **Student-t** models treat each point as coming from a Gaussian with random precision scale, automatically bounding outlier leverage without hand-tuned deletion rules.",
          callout:
            "Watch the `Outlier EM Weight w` readout drop toward zero as you lower degrees of freedom $\\nu$."
        }
      ],
      body: "On the Student-t Robust view, the red outlier dot currently sits near the blue clean cluster at $1.0$. High degrees of freedom $\\nu = 15$ make the green Student-t curve nearly identical to the dashed orange Gaussian curve. Drag the red **Out** handle rightward to at least $8.5$ and lower **Student-t d.o.f.** $\\nu$ to $3.5$ or below. Compare the drifting, widened orange Gaussian curve against the green Student-t density, and check how small `Shift S` stays relative to `Shift G`.",
      tryPrompt:
        "Switch to Student-t Robust, drag the red outlier handle to $\\ge 8.5$, and lower degrees of freedom $\\nu \\le 3.5$.",
      whyExplanation:
        "Lowering $\\nu \\le 3.5$ replaces fast-decaying Gaussian tails with polynomial tails that expect rare extreme spikes. In each EM iteration, the responsibility weight $w_i = (\\nu + 1) / (\\nu + d_i^2)$ divides by squared residual distance $d_i^2$, so the distant red spike earns near-zero weight $w_{\\text{out}}$ and stops hijacking the green mean.",
      takeaway:
        "Heavy-tailed Student-t estimation automatically down-weights extreme outliers via EM responsibility weights instead of letting squared errors hijack the mean.",
      visibleControls: ["view", "xOut", "nu"],
      visibleLayers: ["studentPdf", "outlierPoints"],
      focusHandles: ["outlierHandle"],
      microCheck: {
        question:
          "Why does the Student-t distribution provide robustness against outlier measurements compared to standard Gaussian MLE?",
        options: [
          "It has heavy polynomial tails that down-weight distant outliers via EM responsibility weights.",
          "It automatically deletes every measurement located on the positive half-axis.",
          "It forces the scale parameter to equal zero whenever noise appears.",
          "It replaces all observations with uniform random samples."
        ],
        correctIndex: 0,
        hint: "Compare exponential Gaussian tail decay with polynomial Student-t tail decay.",
        explanation:
          "Student-t heavy tails act as an infinite scale mixture of Gaussians, assigning small EM responsibility weights $w_{\\text{out}}$ to distant residuals so outliers cannot hijack the location estimate."
      },
      goal: {
        prompt: "Switch to Student-t Robust, set outlier position $\\ge 8.5$, and set $\\nu \\le 3.5$.",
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
          title: "Conjugate Updating & Log-Partition Cumulants",
          body: "In any **exponential family** $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$, the log-partition function $A(\\theta)$ generates moments by differentiation. Its gradient $\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)]$ gives expected sufficient statistics, and its Hessian $\\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)]$ gives their covariance. **Conjugate priors** match that exact exponential shape. Bayesian updating then needs no numerical integration and simply adds new counts $m$ and $N - m$ to prior pseudo-counts $\\alpha_0$ and $\\beta_0$.",
          callout:
            "Link forward to [Lab M.1](#lab=bayes-decision-kl-divergence) for Bayesian decision theory and KL divergence."
        }
      ],
      body: "On the Beta-Bernoulli view, only $N = 5$ trials with $m = 2$ successes have arrived. The purple posterior curve on the right therefore remains nearly as broad as the grey prior $\\mathrm{Beta}(2, 2)$ on the left. Raise **Trial Count N** to at least $40$, and try shifting **Successes m** or prior strength **Beta Prior** $\\alpha_0$ (with $\\beta_0$ held at $2.0$). Watch the posterior sharpen rapidly while the purple `Post Mean` pulls toward the dashed orange empirical MLE line at $m/N$.",
      tryPrompt:
        "Switch to Beta-Bernoulli and raise Trial Count $N \\ge 40$ to concentrate the posterior Beta density.",
      whyExplanation:
        "Because every new trial adds $1$ directly to either $\\alpha_N = \\alpha_0 + m$ or $\\beta_N = \\beta_0 + N - m$, total pseudo-count $\\alpha_N + \\beta_N$ grows linearly with $N$. The posterior variance shrinks roughly as $1/N$, pulling the purple peak tightly around the orange sample frequency $m/N$ once $N$ reaches $40$.",
      takeaway:
        "Sufficient statistics accumulate by closed-form addition in exponential family conjugate updating, shrinking posterior variance as $N$ grows.",
      visibleControls: ["view", "alpha0", "trialsN", "headsM"],
      visibleLayers: ["priorPdf", "posteriorPdf"],
      focusHandles: [],
      goal: {
        prompt: "Switch to Beta-Bernoulli and set Trial Count $N \\ge 40$.",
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
      title: "Conditional Variance vs Marginal Variance",
      question:
        "In a bivariate Gaussian distribution with positive correlation $\\rho > 0$, how does the conditional variance $\\operatorname{Var}(x_1 \\mid x_2)$ compare to the marginal variance $\\operatorname{Var}(x_1)$?",
      options: [
        "Conditional variance is always equal to marginal variance.",
        "Conditional variance is strictly smaller than marginal variance.",
        "Conditional variance is strictly larger than marginal variance.",
        "Conditional variance becomes zero regardless of correlation."
      ],
      correctIndex: 1,
      hint: "Conditioning on correlated observations removes uncertainty proportional to $\\rho^2$.",
      explanation:
        "The conditional variance is $\\operatorname{Var}(x_1 \\mid x_2) = \\Sigma_{11}(1 - \\rho^2)$. Whenever $\\rho \\neq 0$, $1 - \\rho^2 < 1$, so conditional variance is strictly smaller than marginal variance $\\Sigma_{11}$."
    },
    {
      id: "q2",
      title: "Schur Complement Role",
      question:
        "What is the primary role of the Schur complement when inverting block covariance matrices in Gaussian factor graphs?",
      options: [
        "It converts non-linear trajectories into linear ordinary differential equations.",
        "It guarantees positive semi-definiteness without matrix decomposition.",
        "It eliminates all cross-terms between sensor states instantly.",
        "It provides exact blockwise inversion and conditional precision blocks."
      ],
      correctIndex: 3,
      hint: "Think about block matrix inversion and conditional inverse covariance $\\Lambda_{11}$.",
      explanation:
        "The Schur complement arises directly in block matrix inversion, giving exact conditional precisions $\\Lambda_{11} = (\\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})^{-1}$ and marginal covariances in factor graphs."
    },
    {
      id: "q3",
      title: "Student-t Outlier Resistance",
      question:
        "Why are Student-t location models more robust to gross measurement outliers than standard Gaussian MLE?",
      options: [
        "Student-t distributions have heavy tails that assign higher relative likelihood to distant residuals and down-weight them via EM weights.",
        "Student-t models automatically discard all negative data points.",
        "Gaussian models have infinite variance, making them numerically unstable.",
        "Student-t models enforce strict sparsity on the data vector."
      ],
      correctIndex: 0,
      hint: "Consider tail decay rates (exponential quadratic vs polynomial power-law).",
      explanation:
        "Heavy polynomial tails prevent distant outliers from exerting unbounded quadratic leverage on the location estimate, down-weighting outliers via small EM weights $w_{\\text{out}}$."
    },
    {
      id: "q4",
      title: "Conjugate Prior Updating",
      question:
        "What makes Beta-Bernoulli conjugate updating computationally efficient for sequential data streams?",
      options: [
        "It requires full MCMC sampling for every incoming data point.",
        "It stores every historical data point in memory indefinitely.",
        "Hyperparameters update via closed-form addition of sufficient statistics ($m$ and $N - m$) without numerical integration.",
        "It relies exclusively on neural network backpropagation."
      ],
      correctIndex: 2,
      hint: "Look at how $\\alpha_0$ and $\\beta_0$ combine with successes $m$ and failures $N - m$.",
      explanation:
        "Conjugate priors yield closed-form algebraic updates where incoming sufficient statistics simply add to prior hyperparameters: $\\alpha_N = \\alpha_0 + m$ and $\\beta_N = \\beta_0 + N - m$."
    },
    {
      id: "q5",
      title: "Exponential Family Log-Partition Cumulants",
      question:
        "What is a key property of the log-partition (cumulant) function $A(\\theta)$ in exponential family distributions $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$?",
      options: [
        "It is always constant and independent of the natural parameters $\\theta$.",
        "Its first derivative yields the expected sufficient statistics $\\mathbb{E}[u(x)]$, and its second derivative yields $\\operatorname{Cov}[u(x)]$.",
        "It forces all probability mass to concentrate at zero.",
        "It computes the exact determinant of the data matrix directly."
      ],
      correctIndex: 1,
      hint: "Derivatives of the log-partition function generate cumulants of the sufficient statistics.",
      explanation:
        "Differentiating $A(\\theta) = \\ln \\int h(x)\\exp(\\theta^\\top u(x))\\,dx$ gives $\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)]$ and Hessian $\\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)]$."
    }
  ],

  diveDeeper: [
    {
      id: "schur-proof",
      title: "Schur Complement & Block Matrix Inversion",
      category: "theory",
      markdown:
        "Partitioning a joint covariance matrix $\\Sigma$ into blocks $\\Sigma_{11}, \\Sigma_{12}, \\Sigma_{21}, \\Sigma_{22}$ yields a blockwise inverse precision matrix $\\Lambda = \\Sigma^{-1}$. The Schur complement $S = \\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21}$ appears directly as $\\Lambda_{11} = S^{-1}$, enabling sparse factor graph message passing in SLAM.",
      citations: ["bishop2006prml"]
    },
    {
      id: "student-mixture",
      title: "Student-t as an Infinite Gaussian Scale Mixture",
      category: "theory",
      markdown:
        "The Student-t distribution equals an infinite scale mixture of Gaussians whose precision scale $u$ follows a Gamma prior $\\mathrm{Gam}(u \\mid \\nu/2, \\nu/2)$. Integrating out $u$ produces heavy polynomial tails; in EM updates, the expected weight $w_i = \\mathbb{E}[u_i]$ down-weights corrupted outlier points.",
      citations: ["bishop2006prml"]
    },
    {
      id: "exp-family",
      title: "Exponential Family Canonical Form & Cumulants",
      category: "theory",
      markdown:
        "Exponential family distributions take the canonical form $p(x \\mid \\theta) = h(x)\\exp(\\theta^\\top u(x) - A(\\theta))$. The log-partition function $A(\\theta)$ acts as a cumulant generator: $\\nabla_\\theta A(\\theta) = \\mathbb{E}[u(x)]$ and $\\nabla_\\theta^2 A(\\theta) = \\operatorname{Cov}[u(x)]$, guaranteeing convexity and closed-form conjugate updates.",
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
