import React from "react";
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
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeViVsEp2D } from "../../sim/mlTheoryPartB";
import { computeSparseGpAndClassification } from "../../sim/mlTheoryCore";

export interface LabM10Sim {
  view: "vi_ep" | "sparse_gp" | "gpc";
  rho: number;
  numInducingM: number;
  inducingSpread: number;
  lengthScale: number;
  gpNoise: number;
  gpcScale: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "vi_ep",
  rho: 0.75,
  numInducingM: 4,
  inducingSpread: 1.6,
  lengthScale: 0.85,
  gpNoise: 0.15,
  gpcScale: 2.5
};

function toSimParams(params: LabParams): LabM10Sim {
  const viewRaw = String(params.view ?? "vi_ep");
  const view: "vi_ep" | "sparse_gp" | "gpc" =
    viewRaw === "sparse_gp" || viewRaw === "gpc" ? viewRaw : "vi_ep";
  const rho = clamp(Number(params.rho ?? 0.75), -0.9, 0.9);
  const numInducingM = Math.round(clamp(Number(params.numInducingM ?? 4), 2, 14));
  const inducingSpread = clamp(Number(params.inducingSpread ?? 1.6), 0.5, 3.0);
  const lengthScale = clamp(Number(params.lengthScale ?? 0.85), 0.25, 2.5);
  const gpNoise = clamp(Number(params.gpNoise ?? 0.15), 0.02, 0.6);
  const gpcScale = clamp(Number(params.gpcScale ?? 2.5), 0.3, 6.0);
  const lastParamsKey = `${view}|${rho.toFixed(2)}|${numInducingM}|${inducingSpread.toFixed(2)}|${lengthScale.toFixed(2)}|${gpNoise.toFixed(2)}|${gpcScale.toFixed(2)}`;
  return {
    view,
    rho,
    numInducingM,
    inducingSpread,
    lengthScale,
    gpNoise,
    gpcScale,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabM10Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getPanelTrackGeometry(
  panel: { x: number; y: number; w: number; h: number },
  rightCompactSide = false
) {
  const isCompactH = panel.h < 148;
  const pad = isCompactH ? (panel.h < 120 ? 6 : 8) : panel.w < 460 ? 10 : 12;
  const useSide = rightCompactSide && isCompactH && panel.w >= 260;
  const x0 = useSide ? panel.x + panel.w * 0.60 : panel.x + pad + 24;
  const x1 = useSide ? panel.x + panel.w - pad - 12 : panel.x + panel.w - pad - 24;
  const y = panel.y + panel.h - pad - (useSide ? 8 : 10);
  return { x0, x1, span: Math.max(20, x1 - x0), y, useSide };
}

function drawSliderRail(
  ctx: CanvasRenderingContext2D,
  x0: number,
  x1: number,
  y: number,
  t: number,
  accent: string
): void {
  ctx.save();
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x1, y);
  ctx.stroke();

  ctx.strokeStyle = accent;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x0 + clamp(t, 0, 1) * (x1 - x0), y);
  ctx.stroke();
  ctx.restore();
}

const LabM10Inspector: React.FC<LabInspectorProps<LabM10Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Approximate Inference View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { id: "vi_ep", label: "VI vs EP" },
          { id: "sparse_gp", label: "Sparse GP" },
          { id: "gpc", label: "GP Classif" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.id,
              onClick: () => setParam("view", v.id),
              style: {
                flex: 1,
                padding: "6px 8px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.view === v.id ? PALETTE.blue : PALETTE.soft,
                color: p.view === v.id ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.label
          )
        )
      )
    ),
    p.view === "vi_ep" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Mean-Field VI vs. EP Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Target Correlation: ${p.rho.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: -0.9,
            max: 0.9,
            step: 0.05,
            value: p.rho,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("rho", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "sparse_gp" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Sparse Inducing-Point GP Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Inducing Points M: ${p.numInducingM}`),
          React.createElement("input", {
            type: "range",
            min: 2,
            max: 14,
            step: 1,
            value: p.numInducingM,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numInducingM", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Inducing Spread: ${p.inducingSpread.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.5,
            max: 3.0,
            step: 0.1,
            value: p.inducingSpread,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("inducingSpread", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Kernel Lengthscale: ${p.lengthScale.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.25,
            max: 2.5,
            step: 0.05,
            value: p.lengthScale,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("lengthScale", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "gpc" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Laplace GP Classification Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Latent Signal Scale: ${p.gpcScale.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.3,
            max: 6.0,
            step: 0.1,
            value: p.gpcScale,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("gpcScale", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Kernel Lengthscale: ${p.lengthScale.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.25,
            max: 2.5,
            step: 0.05,
            value: p.lengthScale,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("lengthScale", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      )
  );
};

export const labM10VariationalEpSparseGp: LabDefinition<LabM10Sim> = {
  slug: "variational-inference-ep-sparse-gp",
  code: "M.10",
  title: "Mean-Field VI vs. EP, Sparse GPs & GP Classification",
  shortTitle: "VI, EP & Sparse GPs",
  subtitle: "Factorized Mean-Field VI versus moment-matching Expectation Propagation, inducing-point sparse GP scaling, and Laplace binary GP classification.",
  pillarId: "ml_theory",
  tags: ["ML Theory", "Foundational"],
  previewKind: "sparse-gp",
  controlsSummary: "Compare mode-seeking Mean-Field VI against mass-covering EP, vary inducing point count and coverage in Sparse GPs, and tune latent signal scale in Laplace GP classification.",
  landmarkPapers: ["bishop2006prml", "titsias2009variational", "rasmussen2006gp"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabM10Sim => toSimParams(params),
  resetSim: (sim: LabM10Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Inference View",
      options: [
        { value: "vi_ep", label: "VI vs EP" },
        { value: "sparse_gp", label: "Sparse GP" },
        { value: "gpc", label: "GP Classif" }
      ]
    },
    {
      kind: "slider",
      key: "rho",
      label: "Target Correlation",
      min: -0.9,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "vi_ep") === "vi_ep"
    },
    {
      kind: "slider",
      key: "numInducingM",
      label: "Inducing Points M",
      min: 2,
      max: 14,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "vi_ep") === "sparse_gp"
    },
    {
      kind: "slider",
      key: "inducingSpread",
      label: "Inducing Spread",
      min: 0.5,
      max: 3.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "vi_ep") === "sparse_gp"
    },
    {
      kind: "slider",
      key: "gpcScale",
      label: "Latent Signal Scale",
      min: 0.3,
      max: 6.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "vi_ep") === "gpc"
    },
    {
      kind: "slider",
      key: "lengthScale",
      label: "Kernel Lengthscale",
      min: 0.25,
      max: 2.5,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "vi_ep") !== "vi_ep"
    }
  ],

  presets: [
    {
      id: "vi-ep-correlated",
      label: "Correlated VI vs. EP",
      description: "High correlation showing VI mode-seeking variance collapse versus EP moment matching.",
      params: { view: "vi_ep", rho: 0.82 }
    },
    {
      id: "sparse-gp-tight",
      label: "Sparse GP (M=10)",
      description: "Ten well-spread inducing points closely matching the exact GP posterior at a fraction of cubic cost.",
      params: { view: "sparse_gp", numInducingM: 10, inducingSpread: 2.8, lengthScale: 0.85 }
    },
    {
      id: "gpc-sharp",
      label: "Laplace GP Classification",
      description: "High signal scale separating positive and negative classes with probit uncertainty moderation.",
      params: { view: "gpc", lengthScale: 0.85, gpcScale: 4.2 }
    }
  ],

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: VI, EP & Sparse GPs",
      body: "Exact Bayesian inference works beautifully on toy problems, yet real robots face high-dimensional coupled states, massive datasets, and non-Gaussian likelihoods where exact integrals break down. In this lab, you will explore three scalable approximation engines: comparing Variational Inference against Expectation Propagation on correlated beliefs, breaking the cubic Gaussian Process bottleneck with sparse inducing points, and handling binary classification with Laplace GP moderation.",
      callout: "Factorized Mean-Field VI versus moment-matching Expectation Propagation, inducing-point sparse GP scaling, and Laplace binary GP classification.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Approximate Inference",
      title: "1. Factorized Variational Inference vs. Expectation Propagation",
      body: "Start with a mobile robot estimating two coupled hidden errors at once, such as steering drift and tire slip. Storing the exact joint belief $p(z_1, z_2 \\mid x)$ gets intractable in high dimensions, so we approximate it with a **factorized distribution** $q(z) = q_1(z_1)\\,q_2(z_2)$ that assumes zero correlation. On the left panel right now, the dark tilted ellipse is the true correlated belief $p(z)$, while both axis-aligned circles are factorized fits that cannot tilt diagonally.\n\nBecause of KL divergence asymmetry from [Lab M.1](#lab=bayes-decision-kl-divergence), two classic engines fit very different circles to the exact same ellipse. **Mean-Field Variational Inference (VI, solid orange circle)** minimizes mode-seeking **exclusive KL** $D_{\\mathrm{KL}}(q \\parallel p)$, avoiding empty space where $p(z)$ is tiny. **Expectation Propagation (EP, dashed teal circle)** minimizes mass-covering **inclusive KL** $D_{\\mathrm{KL}}(p \\parallel q)$, matching the true marginal mean and variance. Next, push correlation stronger to see them split apart.",
      callout: "Exclusive KL forces factorized VI to hug the narrow inner waist, whereas inclusive KL keeps EP spread across the full target.",
      presetPatch: { view: "vi_ep", rho: 0.75 }
    },
    {
      id: "intro-2",
      kicker: "Divergence Asymmetry",
      title: "2. Strong Correlation Exposes Mean-Field Variance Collapse",
      body: "Slide 1 compared both KL objectives on a moderately tilted ellipse. Now push correlation strongly negative to $\\rho = -0.85$ so the dark target squeezes into a narrow diagonal ridge from top-left to bottom-right. Neither the orange VI circle nor the teal EP circle can rotate off-axis to match that tilt.\n\nWatch what happens to the solid orange VI circle. If it kept the true marginal variance of `1.0`, it would spill probability into the empty top-right and bottom-left corners where $p(z_1, z_2)$ is near zero. Exclusive KL $D_{\\mathrm{KL}}(q \\parallel p)$ charges a huge penalty for empty-corner spillover, forcing VI into **variance collapse**.\n\nSpecifically, VI shrinks its variance down to the narrow conditional slice $1 - \\rho^2$ (matching inverse conditional precision $1 / \\Lambda_{ii}$ from [Lab M.2](#lab=gaussian-precision-exponential-family)). Gut-check the numbers: at $\\rho = 0$, $1 - 0 = 1$ (no collapse); at $\\rho = -0.85$, VI variance drops to `0.28`, while dashed teal EP holds full variance `1.0`. Spotting this approximation artifact stops you from trusting overconfident VI error bars on coupled sensors. Next, we use variational ideas to scale Gaussian Processes.",
      callout: "Strong coupling forces factorized VI to collapse to conditional variance $1 - \\rho^2$ while EP preserves true marginal variance `1.0`.",
      presetPatch: { view: "vi_ep", rho: -0.85 }
    },
    {
      id: "intro-3",
      kicker: "Sparse Gaussian Processes",
      title: "3. Breaking the Cubic Gaussian Process Bottleneck",
      body: "Slides 1 and 2 approximated finite correlated vectors; now we approximate an entire continuous function posterior. Recall from [Lab M.4](#lab=kernels-svm-duality-ard-gp) that an exact **Gaussian Process (GP)** builds an $N \\times N$ similarity matrix $K_{NN}$ over all $N$ training points and factors it in $\\mathcal{O}(N^3)$ time. That cubic wall explodes fast: multiplying dataset size by `10` multiplies runtime by `1,000`.\n\nHow do we avoid linking every raw point to every other raw point? Route all $N$ observations (`N = 16` here) through a small set of $M \\ll N$ summary anchor stations, shown as orange diamonds at pseudo-inputs $Z$ with latent heights $u$. We call these anchors **inducing points**, and the resulting model a **Variational Sparse GP**.\n\nThis bottleneck trick cuts factorization cost from $\\mathcal{O}(N^3)$ down to $\\mathcal{O}(N M^2)$ plus an $\\mathcal{O}(M^3)$ anchor solve, compared on the right cost bars. With only 4 cramped diamonds on screen right now, the blue sparse mean misses the outer dots. Next, we see how anchor count and coverage restore exactness.",
      callout: "Routing $N$ observations through $M$ inducing anchor points cuts GP compute from cubic $\\mathcal{O}(N^3)$ down to $\\mathcal{O}(N M^2)$.",
      presetPatch: { view: "sparse_gp", numInducingM: 4, inducingSpread: 1.4, lengthScale: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "Inducing Coverage",
      title: "4. Matching Exact Posteriors With Low-Rank Nystrom Anchors",
      body: "Slide 3 showed a 4-anchor sparse GP missing the outer edges of the dashed exact GP curve. How does a sparse GP predict from its $M$ orange diamonds? It swaps the dense $N \\times N$ matrix $K_{NN}$ for the rank-$M$ **Nystrom low-rank covariance** $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$. Here $K_{NM}$ measures data-to-anchor similarity and $K_{MM}$ measures anchor-to-anchor similarity, so observations communicate strictly through the $M$ anchors.\n\nWhy not just plug $Q_{NN}$ straight into the GP likelihood and optimize $Z$ freely? That naive approach can overfit noisy observations. Titsias fixed this with a collapsed variational lower bound (echoing the ELBO in [Lab M.6](#lab=em-variational-inference-ppca)): $\\mathcal{L}_{\\mathrm{VFE}} = \\ln \\mathcal{N}(y \\mid 0, Q_{NN} + \\sigma^2 I) - \\frac{1}{2\\sigma^2}\\operatorname{Tr}(K_{NN} - Q_{NN})$, where $\\sigma^2$ is observation noise variance.\n\nGut-check that extra **trace penalty**: whenever the $M$ anchors capture all data variance ($Q_{NN} = K_{NN}$), the trace drops to `0` and the exact GP is recovered. Spreading $M = 10$ diamonds across `[-2.8, 2.8]` locks the blue sparse GP onto the dashed exact GP at a fraction of cubic cost. Next, we move to binary classification.",
      callout: "Well-spread inducing points drive the Nystrom trace residual down so the sparse GP closely tracks the exact posterior.",
      presetPatch: { view: "sparse_gp", numInducingM: 10, inducingSpread: 2.8, lengthScale: 0.85 }
    },
    {
      id: "intro-5",
      kicker: "Non-Gaussian Likelihoods",
      title: "5. Laplace Approximation and Probit Moderation for GP Classification",
      body: "Slides 3 and 4 solved continuous GP regression where Gaussian noise keeps posteriors closed-form. What happens when a robot classifies discrete binary labels $y \\in \\{-1, +1\\}$ (blue and red dots on the left)? An unobserved continuous **latent logit function** $f(x)$ (right panel) passes through a logistic sigmoid $\\sigma(f(x))$ to produce class probabilities, breaking exact Gaussian conjugacy.\n\nWe rescue tractable inference by combining the kernel prior from [Lab M.4](#lab=kernels-svm-duality-ard-gp) with Laplace curvature from [Lab M.3](#lab=bias-variance-evidence-laplace). First, **Newton steps** find the unique MAP mode $\\hat{f}(x)$. Second, we wrap it in a local Gaussian whose curvature uses diagonal likelihood weights $W_{ii} = \\pi_i(1 - \\pi_i)$ (where $\\pi_i = \\sigma(\\hat{f}(x_i))$), drawing the purple $\\pm 2\\sigma$ band on the right.\n\nAveraging the sigmoid over that latent variance $\\sigma_*^2$ gives **probit moderation**: $p(y_* = +1 \\mid x_*) \\approx \\sigma(\\mu_* / \\sqrt{1 + \\frac{\\pi}{8}\\sigma_*^2})$. Gut-check the gap limit: when $\\sigma_*^2$ grows large in unvisited regions, the denominator grows and cools overconfident predictions gently toward `0.5`. Next, explore all three inference engines firsthand.",
      callout: "Laplace GP classification wraps the MAP logit curve in a Gaussian band and moderates probabilities toward `0.5` in uncertain gaps.",
      presetPatch: { view: "gpc", lengthScale: 0.85, gpcScale: 2.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Mean-Field VI vs. Expectation Propagation",
      body: "Put the factorized KL asymmetry from Slides 1 and 2 to the test in `VI vs EP` view. At the starting mild correlation ($\\rho = 0.40$), the dark target ellipse is only gently tilted. Solid orange **Mean-Field VI** (variance `0.84`) and dashed teal **EP** (variance `1.00`) sit fairly close together.\n\nA teammate sees this mild baseline and claims that factorized Mean-Field VI stays within `20%` of the true marginal variance at any coupling strength, adding that negative correlation cancels the mismatch. Falsify both parts of their claim by probing a strongly coupled diagonal belief (positive or negative) and comparing how VI and EP variances diverge.",
      tryPrompt: "Falsify the near-match conjecture by probing a strongly coupled diagonal target (positive or negative) where Mean-Field VI suffers severe variance collapse while EP holds full spread.",
      whyExplanation: "You just falsified both claims and triggered mean-field variance collapse. Because a factorized density $q(z) = \\prod_i q_i(z_i)$ cannot rotate diagonally, minimizing exclusive KL $D_{\\mathrm{KL}}(q \\parallel p)$ avoids empty off-axis corners by shrinking VI marginal variance to $1 / \\Lambda_{ii} = 1 - \\rho^2$ equally for $+\\rho$ and $-\\rho$.\n\nMinimizing inclusive KL $D_{\\mathrm{KL}}(p \\parallel q)$ keeps EP variance anchored at `1.0`. Notice the engineering tradeoff: VI guarantees monotone ELBO ascent, whereas EP preserves global spread yet can occasionally oscillate or hit negative site variances.",
      takeaway: "Mode-seeking Mean-Field VI collapses to conditional variance $1 - \\rho^2$ on strongly correlated targets, whereas moment-matching EP preserves marginal spread.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["targetEllipse", "viEllipse", "epEllipse"],
      focusHandles: ["m10-rho"],
      presetPatch: { view: "vi_ep", rho: 0.4 },
      goal: {
        prompt: "Reach a strongly coupled target regime (positive or negative) where factorized Mean-Field VI collapses far inside dashed teal EP.",
        hint: "Because factorized VI learns inverse diagonal precision $1 / \\Lambda_{ii} = 1 - \\rho^2$, how strong must $|\\rho|$ become for VI variance to fall below `0.40`, and does the sign of $\\rho$ change $1 - \\rho^2$?",
        check: (sim: LabM10Sim) => sim.view === "vi_ep" && Math.abs(sim.rho) >= 0.8
      },
      formalization: {
        label: "VI vs. EP KL Objectives",
        formula: "D_{\\text{KL}}(q \\parallel p) \\quad \\text{(VI, mode-seeking)} \\qquad \\text{vs.} \\qquad D_{\\text{KL}}(p \\parallel q) \\quad \\text{(EP, moment-matching)}",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "A drone's joint posterior over pitch angle and horizontal velocity is strongly correlated ($\\rho = 0.9$). If you approximate it with a factorized Mean-Field VI Gaussian $q(z_1)q(z_2)$, why can the resulting uncertainty bounds become dangerously overconfident?",
        options: [
          "Expectation Propagation forces every factorized coordinate to have zero mean",
          "Minimizing exclusive KL $D_{\\mathrm{KL}}(q \\parallel p)$ avoids empty off-axis corners by shrinking each axis variance to $1 - \\rho^2 = 0.19$ instead of `1.0`",
          "Minimizing inclusive KL $D_{\\mathrm{KL}}(p \\parallel q)$ shrinks variance below conditional precision",
          "Mean-Field VI relies on exact Cholesky matrix inversion that drops all off-diagonal uncertainty"
        ],
        correctIndex: 1,
        hint: "If an axis-aligned circle must fit inside a thin 45-degree ellipse without spilling probability into empty corners, what variance $1 - \\rho^2$ does it settle on at $\\rho = 0.9$?",
        explanation: "Exclusive KL penalizes placing $q$ mass where true density $p$ is tiny, forcing factorized VI to match narrow conditional slices ($1 - \\rho^2 = 0.19$) rather than true marginal variance (`1.0`)."
      }
    },
    {
      id: "step-2",
      title: "Sparse Inducing-Point GP Scaling",
      body: "Now test how inducing-point rank trades approximation error against cubic compute in `Sparse GP` view. Starting with only `M = 3` orange inducing diamonds across `N = 16` dots, the solid blue sparse GP cuts corners across the dashed exact GP with high `RMSE vs Exact`, while its $\\mathcal{O}(N M^2)$ cost bar stays tiny beside $\\mathcal{O}(N^3)$.\n\nA skeptical engineer argues that a low-rank inducing GP cannot closely track the exact GP posterior unless you set $M$ all the way to the full dataset size $N = 16$. Test that claim by finding a compact inducing basis strictly smaller than $N$ where the sparse GP locks tightly onto the exact GP curve.",
      tryPrompt: "Test the full-rank claim by finding a compact inducing-point basis ($M < N$) that locks the blue sparse GP onto the dashed exact GP posterior.",
      visibleControls: ["view", "numInducingM", "lengthScale"],
      visibleLayers: ["exactGp", "sparseGp", "inducing"],
      focusHandles: ["m10-inducing-m"],
      presetPatch: { view: "sparse_gp", numInducingM: 3, inducingSpread: 2.4, lengthScale: 0.85 },
      bridgePages: [
        {
          id: "bridge-sparse-gp",
          kicker: "Bridge: Variational Free Energy for GPs",
          title: "From Finite Latents to Inducing Pseudo-Inputs",
          body: "In Step 1, variational inference placed a tractable distribution $q(z)$ over a finite vector of latent variables. Sparse Gaussian Processes lift that exact idea to infinite-dimensional functions by placing a Gaussian over $M$ inducing heights $u$ anchored at pseudo-inputs $Z$.\n\nConditioning the dataset on those $M$ anchors replaces dense $K_{NN}$ with the rank-$M$ **Nystrom matrix** $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$. Titsias's variational bound then subtracts the diagonal trace residual $\\operatorname{Tr}(K_{NN} - Q_{NN}) / (2\\sigma^2)$ to account for variance missed between anchors. Next, test how anchor count governs error.",
          callout: "Even a modest inducing basis captures smooth kernel variations accurately once anchors resolve the kernel lengthscale.",
          presetPatch: { view: "sparse_gp", numInducingM: 3, inducingSpread: 1.4, lengthScale: 0.85 }
        }
      ],
      whyExplanation: "You just refuted the full-rank claim on smooth kernels. Because a smooth RBF kernel has a small effective dimensionality $d_{\\mathrm{eff}} = \\operatorname{Tr}(K_{NN}(K_{NN} + \\sigma^2 I)^{-1}) \\ll N$, expanding the rank-$M$ Nystrom matrix $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$ captures the leading eigenmodes and drives RMSE near zero well before $M = N$.\n\nThis cuts $\\mathcal{O}(N^3)$ down to $\\mathcal{O}(N M^2 + M^3)$, at the tradeoff that larger $M$ still grows compute quadratically.",
      takeaway: "Adding inducing points drives sparse GP error rapidly toward zero while cutting cubic $\\mathcal{O}(N^3)$ compute down to $\\mathcal{O}(N M^2)$.",
      goal: {
        prompt: "Reach a compact inducing-point regime ($M < N$) where the blue sparse GP tracks the exact GP posterior closely and RMSE collapses.",
        hint: "How many evenly spaced inducing anchors are needed for the rank-$M$ Nystrom matrix $Q_{NN}$ to capture the smooth wiggles of an $\\ell = 0.85$ RBF kernel without reaching $M = 16$?",
        check: (sim: LabM10Sim) => sim.view === "sparse_gp" && sim.numInducingM >= 9
      },
      formalization: {
        label: "Titsias Sparse Variational Lower Bound",
        formula: "\\mathcal{L}_{\\text{sparse}} = \\ln \\mathcal{N}(y \\mid 0, Q_{NN} + \\sigma^2 I) - \\frac{1}{2\\sigma^2} \\operatorname{Tr}(K_{NN} - Q_{NN})",
        citations: ["titsias2009variational", "rasmussen2006gp"]
      },
      microCheck: {
        question: "A robotic terrain mapper has $N = 10{,}000$ elevation readings and summarizes them with $M = 100$ inducing points. How does the inducing-point factorization reduce computational complexity compared to an exact GP?",
        options: [
          "From $\\mathcal{O}(N^2)$ down to $\\mathcal{O}(M)$ by dropping all kernel evaluations",
          "From $\\mathcal{O}(N^3)$ down to $\\mathcal{O}(M^4)$ using fourth-order tensor projections",
          "From $\\mathcal{O}(N^3)$ down to $\\mathcal{O}(N M^2)$ matrix multiplications plus an $\\mathcal{O}(M^3)$ anchor Cholesky solve",
          "From $\\mathcal{O}(N \\ln N)$ down to $\\mathcal{O}(M \\ln M)$ via fast Fourier transforms"
        ],
        correctIndex: 2,
        hint: "What is the operation count of forming $K_{MN} K_{NM}$ ($M \\times N$ times $N \\times M$) and factoring the $M \\times M$ matrix $K_{MM}$?",
        explanation: "Routing $N$ observations through $M \\ll N$ inducing anchors eliminates inverting the $N \\times N$ matrix, replacing $\\mathcal{O}(N^3)$ with $\\mathcal{O}(N M^2)$ projections plus an $\\mathcal{O}(M^3)$ Cholesky factorization."
      }
    },
    {
      id: "step-3",
      title: "Inducing Point Coverage and Placement",
      body: "Step 2 showed that a modest anchor count tracks smooth curves well, yet anchor count alone fails when placement is cramped. Right now `M = 8` inducing diamonds are active, but all eight bunch tightly inside `[-0.8, 0.8]` while the `16` observations span `[-2.85, 2.85]`. Near the outer edges, the blue sparse mean droops toward `0` and its uncertainty band swells toward the prior right on top of measured dots.\n\nA student blames that outer droop on having too few anchors (`M = 8`) and argues you must add more points to fix it. Holding `M = 8` fixed, test whether redistributing the spatial support of the existing anchors eliminates outer prior reversion and slashes `RMSE vs Exact`.",
      tryPrompt: "Holding `M = 8` fixed, test whether redistributing the spatial coverage of the existing inducing anchors eliminates outer prior reversion.",
      visibleControls: ["view", "numInducingM", "inducingSpread", "lengthScale"],
      visibleLayers: ["exactGp", "sparseGp", "inducing"],
      focusHandles: ["m10-spread"],
      presetPatch: { view: "sparse_gp", numInducingM: 8, inducingSpread: 0.8, lengthScale: 0.85 },
      bridgePages: [
        {
          id: "bridge-inducing-coverage",
          kicker: "Bridge: Spatial Support of Pseudo-Inputs",
          title: "Why Anchor Placement Matters as Much as Count",
          body: "In Step 2, evenly spread anchors matched the exact GP smoothly once $M$ was large enough. Why can a sparse GP still fail badly with many anchors if they are poorly placed? Under an RBF kernel, each orange inducing diamond acts like a local sensor whose reach extends only a couple of **kernel lengthscales** $\\ell$.\n\nFor any query $x_*$ sitting many lengthscales away from every inducing location in $Z$, cross-covariance $k(x_*, Z)$ decays rapidly to zero. Because all training information flows strictly through the inducing values $u$, the model forgets outer dots completely, causing the sparse mean to droop back to `0` and variance to swell toward the prior. Next, test spatial coverage live.",
          callout: "Outer observations stay invisible to a sparse GP until inducing points span within roughly a lengthscale of the boundaries.",
          presetPatch: { view: "sparse_gp", numInducingM: 8, inducingSpread: 0.7, lengthScale: 0.85 }
        }
      ],
      whyExplanation: "You just proved that pseudo-input placement $Z$ is just as decisive as anchor count $M$. Distributing the `8` anchors across `[-2.85, 2.85]` brings every outer dot within roughly one kernel lengthscale $\\ell$ of an anchor, restoring nonzero cross-covariances $k(x_*, Z)$, shrinking diagonal residuals $K_{ii} - Q_{ii}$, and removing artificial prior reversion.\n\nIn high dimensions where uniform grids fail, SVGP initializes $Z$ via k-means or pivoted Cholesky and optimizes $Z$ by gradient ascent on the ELBO.",
      takeaway: "Inducing points must cover the full spatial support of the data; clustered anchors revert to the prior in uncovered regions.",
      goal: {
        prompt: "Eliminate outer prior reversion with the existing inducing points so the sparse GP tracks the outer training observations cleanly.",
        hint: "Under an RBF kernel with $\\ell = 0.85$, why does $k(x_*, Z)$ vanish when outer dots sit several lengthscales outside the inducing span, and what geometric change restores similarity at the edges?",
        check: (sim: LabM10Sim) => sim.view === "sparse_gp" && sim.inducingSpread >= 2.6
      },
      formalization: {
        label: "Nystrom Low-Rank Kernel Approximation",
        formula: "Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}, \\qquad \\Lambda_{ii} = K_{ii} - Q_{ii} + \\sigma^2",
        citations: ["titsias2009variational"]
      },
      microCheck: {
        question: "A sparse GP uses `M = 20` inducing points under an RBF kernel with lengthscale `0.5`, but all `20` anchors accidentally cluster inside `[-0.5, 0.5]` while test queries arrive near `x = 2.5`. What happens to predictions near `x = 2.5`?",
        options: [
          "Cross-covariance $k(x_*, Z)$ vanishes far from the anchors, so the predictive mean reverts to the prior mean and variance swells toward the prior variance",
          "Having `20` anchors guarantees the sparse GP interpolates outer training points even more tightly than an exact GP",
          "The predictive variance collapses artificially to zero because no inducing point sits nearby",
          "Inference complexity jumps back to $\\mathcal{O}(N^3)$ whenever test points leave the inducing cluster"
        ],
        correctIndex: 0,
        hint: "How close to zero is the RBF similarity $\\exp(-(x_* - z_m)^2 / (2\\ell^2))$ when $|x_* - z_m| \\ge 2.0$ and $\\ell = 0.5$?",
        explanation: "Four lengthscales away from every inducing point, $e^{-8} \\approx 0.0003$, so $k(x_*, Z) \\approx 0$. Because observations communicate exclusively through $Z$, predictions forget outer data and revert straight back to the uninformed prior."
      }
    },
    {
      id: "step-4",
      title: "Laplace Binary GP Classification",
      body: "Finally, enter `GP Classif` view to tackle non-Gaussian binary classification. Blue dots (`+1`) and red dots (`-1`) sit on the left, while Newton optimization fits the MAP **latent logit function** $\\hat{f}(x)$ and its purple $\\pm 2\\sigma$ Laplace uncertainty band on the right. At this modest prior signal scale (`1.2`), the GP prior pulls $\\hat{f}(x)$ strongly toward zero, leaving the green class probability curve soft.\n\nA colleague claims that changing the prior kernel amplitude in Laplace GP classification merely rescales the vertical latent logits without sharpening class probabilities or altering marginal likelihood. Test that claim by exploring a high-signal prior regime and inspecting how both the green probability transition and probit moderation respond.",
      tryPrompt: "Test the scale-invariance claim by probing a strong latent prior amplitude regime where class probabilities sharpen cleanly across the labeled clusters.",
      visibleControls: ["view", "gpcScale", "lengthScale"],
      visibleLayers: ["gpcProb", "gpcLatent"],
      focusHandles: ["m10-gpc-scale"],
      presetPatch: { view: "gpc", lengthScale: 0.85, gpcScale: 1.2 },
      bridgePages: [
        {
          id: "bridge-gpc",
          kicker: "Bridge: Non-Gaussian Likelihoods",
          title: "Gaussian Posterior Approximation Over Latent Logits",
          body: "Steps 2 and 3 handled continuous regression where Gaussian noise keeps posteriors closed-form. In binary classification, multiplying a Gaussian GP prior over latent logits $f(x)$ by a logistic sigmoid likelihood breaks exact conjugacy.\n\n**Laplace GP classification** solves this in two clean stages: Newton steps find the peak posterior curve $\\hat{f}$ where the gradient vanishes, and a local Gaussian $\\mathcal{N}(\\hat{f}, (K^{-1} + W)^{-1})$ matches log-posterior curvature using diagonal weights $W_{ii} = \\pi_i(1 - \\pi_i)$. Integrating the sigmoid against this Gaussian yields **probit moderation**, softening extreme predictions whenever latent variance $\\sigma_*^2$ grows. Next, test prior-scale sensitivity live.",
          callout: "Laplace curvature wraps the MAP logit curve in a Gaussian band whose variance automatically tempers class probabilities.",
          presetPatch: { view: "gpc", lengthScale: 0.85, gpcScale: 1.0 }
        }
      ],
      whyExplanation: "You just refuted scale invariance in Laplace GP classification. Raising the prior amplitude $s^2 K$ weakens the quadratic prior penalty $\\frac{1}{2} f^\\top (s^2 K)^{-1} f$ pulling $\\hat{f}(x)$ toward zero, letting Newton steps push logits to larger magnitudes over labeled clusters and sharpen the $p = 0.5$ crossing.\n\nMeanwhile, probit moderation $\\sigma(\\mu_* / \\sqrt{1 + \\pi \\sigma_*^2 / 8})$ cools probabilities back toward `0.5` wherever latent variance $\\sigma_*^2$ expands, balancing sharp in-cluster confidence against honest gap uncertainty.",
      takeaway: "Laplace GP classification fits a Gaussian around the MAP latent logits and moderates class confidence using latent variance.",
      goal: {
        prompt: "Reach a strong latent prior-scale regime where class probabilities transition sharply between near zero and near one across the labeled clusters.",
        hint: "In the MAP condition $t - \\pi = (s^2 K)^{-1} \\hat{f}$, how does raising prior amplitude $s^2$ relax the pull toward $\\hat{f} = 0$ and sharpen $\\sigma(\\hat{f})$ across labeled clusters?",
        check: (sim: LabM10Sim) => sim.view === "gpc" && sim.gpcScale >= 4.0
      },
      formalization: {
        label: "Laplace GP Predictive Probit Moderation",
        formula: "p(y_* = +1 \\mid X, y, x_*) \\approx \\sigma\\!\\left(\\frac{\\mu_*}{\\sqrt{1 + \\frac{\\pi}{8}\\sigma_*^2}}\\right)",
        citations: ["rasmussen2006gp", "bishop2006prml"]
      },
      microCheck: {
        question: "At an unfamiliar test point far from labeled clusters, a Laplace GP classifier has latent mean $\\mu_* = 3.0$ and large latent variance $\\sigma_*^2 = 16.0$. How does probit moderation differ from naive plug-in prediction $\\sigma(\\mu_*)$?",
        options: [
          "Probit moderation snaps the probability immediately to `1.0` whenever $\\mu_* > 0$",
          "Probit moderation multiplies $\\mu_*$ by $\\sigma_*$, making predictions more extreme in data gaps",
          "Probit moderation ignores $\\mu_*$ completely and always returns the training class frequency",
          "Probit moderation divides $\\mu_*$ by $\\sqrt{1 + \\pi \\sigma_*^2 / 8}$, pulling the overconfident plug-in probability back toward `0.5`"
        ],
        correctIndex: 3,
        hint: "When $\\sigma_*^2 = 16.0$, how large does the denominator $\\sqrt{1 + \\pi \\sigma_*^2 / 8}$ become inside $\\sigma(\\mu_* / \\sqrt{1 + \\pi \\sigma_*^2 / 8})$?",
        explanation: "Plug-in $\\sigma(3.0) \\approx 0.95$ ignores uncertainty completely. Dividing by $\\sqrt{1 + 2\\pi} \\approx 2.70$ attenuates the effective logit to `1.11` ($p \\approx 0.75$), calibrating confidence honestly in uncertain regions."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Choosing VI vs EP for Safety-Critical Bounds",
      question: "An engineer approximating a strongly correlated robot state posterior wants conservative uncertainty bounds that never underestimate marginal tail spread, so they pick factorized Mean-Field VI over EP because VI maximizes a rigorous lower bound. What is the flaw in their choice?",
      options: [
        "Mean-Field VI minimizes exclusive $D_{\\mathrm{KL}}(q \\parallel p)$, which avoids empty corners by severely underestimating marginal variance, whereas inclusive $D_{\\mathrm{KL}}(p \\parallel q)$ in EP preserves global moment spread",
        "Mean-Field VI minimizes inclusive $D_{\\mathrm{KL}}(p \\parallel q)$ and therefore inflates variance far beyond EP",
        "Both VI and EP minimize symmetric Jensen-Shannon divergence and yield identical marginal variances",
        "EP works only on uncorrelated diagonal posteriors and cannot represent coupled variables"
      ],
      correctIndex: 0,
      hint: "Which KL direction penalizes $q > 0$ where $p \\approx 0$ (shrinking variance inward) versus $p > 0$ where $q \\approx 0$ (covering the full tails)?",
      explanation: "Although VI gives a tractable monotone ELBO, its exclusive objective $D_{\\mathrm{KL}}(q \\parallel p)$ collapses factorized variance to $1/\\Lambda_{ii} = 1 - \\rho^2$. EP's inclusive objective $D_{\\mathrm{KL}}(p \\parallel q)$ matches global moments and avoids underestimating marginal spread."
    },
    {
      id: "q2",
      title: "Exact Variance of Factorized VI",
      question: "For a standardized 2D Gaussian with unit marginal variances and correlation $\\rho = -0.80$, what marginal variance does factorized Mean-Field VI learn along each axis?",
      options: [
        "`1.00`, matching the true marginal variance regardless of $\\rho$",
        "`1.64`, expanding to $1 + \\rho^2$ to cover the tilted corners",
        "`0.36`, collapsing to the conditional slice variance $1 - \\rho^2$",
        "`0.80`, matching the correlation magnitude $|\\rho|$ directly"
      ],
      correctIndex: 2,
      hint: "What do you get when you evaluate inverse diagonal precision $1 / \\Lambda_{ii} = 1 - \\rho^2$ at $\\rho = -0.80$?",
      explanation: "Factorized Mean-Field VI matches inverse conditional precision $1 / \\Lambda_{ii} = 1 - \\rho^2$. Plugging in $\\rho = -0.80$ gives $1 - 0.64 = 0.36$, severely underestimating the true marginal variance of `1.00`."
    },
    {
      id: "q3",
      title: "Scaling Factor of Sparse vs Exact GPs",
      question: "A terrain mapper runs a variational sparse GP on $N = 1{,}000$ points with $M = 50$ inducing anchors at $\\mathcal{O}(N M^2)$ cost. If the dataset grows `10x` to $N = 10{,}000$ while function smoothness keeps $M = 50$ sufficient, how do sparse GP and exact $\\mathcal{O}(N^3)$ GP runtimes each scale?",
      options: [
        "Both sparse GP and exact GP slow down by `100x` because kernel matrices are quadratic in $N$",
        "Sparse GP grows linearly by `10x` while exact GP explodes cubically by `1,000x`",
        "Sparse GP stays completely constant (`1x`) while exact GP grows by `100x`",
        "Sparse GP grows cubically by `1,000x` unless $M$ is also divided by `10`"
      ],
      correctIndex: 1,
      hint: "Compare how $N M^2$ versus $N^3$ scales when $N$ multiplies by `10` while $M$ stays constant?",
      explanation: "With fixed $M = 50$, routing $N$ points through the rank-$M$ Nystrom matrix $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$ scales linearly in $N$ (`10x`), whereas factoring the dense $N \\times N$ exact matrix $K_{NN}$ scales cubically as $10^3 = 1{,}000\\times$."
    },
    {
      id: "q4",
      title: "Failure Mode of Clustered Inducing Points",
      question: "Suppose all $M = 10$ inducing points of a sparse GP cluster tightly near $x = 0$ while training data span $[-3, 3]$. What happens to the sparse GP's predictions near $x = \\pm 2.5$?",
      options: [
        "The exact GP posterior starts oscillating uncontrollably at the boundaries",
        "Sparse GP runtime climbs back above $\\mathcal{O}(N^3)$ to compensate for missing anchors",
        "Titsias's trace penalty forces the inducing points automatically onto $x = \\pm 2.5$ without optimization",
        "Cross-covariances $k(x_*, Z)$ vanish near $\\pm 2.5$, so predictions forget outer data and revert toward the uninformed prior"
      ],
      correctIndex: 3,
      hint: "How much RBF kernel similarity remains between $x_* = 2.5$ and inducing anchors bunched tightly at $x = 0$?",
      explanation: "Because sparse GP observations communicate exclusively through the inducing set $Z$, test regions far outside $Z$ have $k(x_*, Z) \\approx 0$, causing the mean to droop toward `0` and variance to inflate back to the prior."
    },
    {
      id: "q5",
      title: "Probit Moderation at Zero vs Large Latent Mean",
      question: "At two uncertain test points where a Laplace GP classifier has large latent variance $\\sigma_*^2 = 25$, Point A has latent mean $\\mu_* = 0.0$ and Point B has $\\mu_* = 4.0$. How does probit moderation $\\sigma(\\mu_* / \\sqrt{1 + \\pi \\sigma_*^2 / 8})$ change each prediction relative to naive plug-in $\\sigma(\\mu_*)$?",
      options: [
        "It pushes both Point A and Point B strictly closer to `1.0` because variance is positive",
        "Point A stays exact at `0.50`, whereas Point B's overconfident plug-in probability (`0.98`) is tempered sharply down to roughly `0.77`",
        "It shifts Point A away from `0.50` while leaving Point B unchanged at `0.98`",
        "It forces both Point A and Point B identically to `0.50` whenever $\\sigma_*^2 > 10$"
      ],
      correctIndex: 1,
      hint: "When you evaluate $\\mu_* / \\sqrt{1 + \\pi(25)/8} \\approx \\mu_* / 3.29$ at $\\mu_* = 0.0$ versus $\\mu_* = 4.0$, which probability shifts?",
      explanation: "Dividing $\\mu_* = 0.0$ by `3.29` leaves `0.0` (`p = 0.50`) unchanged because the decision boundary is symmetric. Dividing $\\mu_* = 4.0$ by `3.29` drops the effective logit to `1.22`, pulling naive plug-in $\\sigma(4.0) \\approx 0.98$ honestly down to $\\sigma(1.22) \\approx 0.77$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Coordinate Ascent Variational Inference (CAVI) Update Rule",
      category: "theory",
      markdown: "Restricting the variational family to completely factorized densities $q(z) = \\prod_{j=1}^D q_j(z_j)$ and maximizing the Evidence Lower Bound $\\mathcal{L}(q) = \\mathbb{E}_q[\\ln p(x, z)] - \\mathbb{E}_q[\\ln q(z)]$ with respect to one factor $q_j$ while holding all other factors $q_{-j}$ fixed yields the universal CAVI stationary equation $\\ln q_j^*(z_j) = \\mathbb{E}_{q_{-j}}[\\ln p(x, z)] + \\text{const}$. Iterating over $j = 1, \\dots, D$ climbs the ELBO monotonically, generalizing the exact E-step of [Lab M.6](#lab=em-variational-inference-ppca).",
      formula: "q_j^*(z_j) \\propto \\exp\\!\\left(\\mathbb{E}_{q_{-j}}[\\ln p(x, z)]\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Exact Derivation of Mean-Field Variance 1 - rho^2 vs EP Moment Matching",
      category: "theory",
      markdown: "For a zero-mean 2D Gaussian with covariance $\\Sigma = \\begin{pmatrix} 1 & \\rho \\\\ \\rho & 1 \\end{pmatrix}$, the precision matrix is $\\Lambda = \\Sigma^{-1} = \\frac{1}{1 - \\rho^2}\\begin{pmatrix} 1 & -\\rho \\\\ -\\rho & 1 \\end{pmatrix}$. Substituting $\\ln p(z) = -\\frac{1}{2} z^\\top \\Lambda z + c$ into the CAVI update gives $\\ln q_1^*(z_1) = -\\frac{1}{2} \\Lambda_{11} z_1^2 + c'$, so VI learns variance $1/\\Lambda_{11} = 1 - \\rho^2$. In contrast, minimizing inclusive KL $D_{\\mathrm{KL}}(p \\parallel q)$ over an exponential family matches sufficient statistics directly, setting EP's variance equal to $\\Sigma_{11} = 1$.",
      formula: "\\sigma_{\\mathrm{VI},i}^2 = \\frac{1}{\\Lambda_{ii}} = 1 - \\rho^2, \\qquad \\sigma_{\\mathrm{EP},i}^2 = \\Sigma_{ii} = 1",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Inducing Variables and Conditional Independence in Sparse GPs",
      category: "architecture",
      markdown: "Given latent function values $f$ at $N$ training inputs $X$ and $M$ inducing values $u$ at pseudo-inputs $Z$, the joint Gaussian prior factorizes as $p(f, u) = p(f \\mid u)\\,p(u)$ with conditional mean $\\mathbb{E}[f \\mid u] = K_{NM} K_{MM}^{-1} u$ and conditional covariance $\\tilde{K} = K_{NN} - Q_{NN}$. Approximating the posterior as $q(f, u) = p(f \\mid u)\\,q(u)$ lets the exact prior conditional propagate information from $u$ to every test point $f_*$ in $\\mathcal{O}(M^2)$ test time after an $\\mathcal{O}(N M^2)$ training pass.",
      formula: "p(f \\mid u) = \\mathcal{N}\\!\\left(K_{NM} K_{MM}^{-1} u,\\; K_{NN} - K_{NM} K_{MM}^{-1} K_{MN}\\right)",
      citations: ["titsias2009variational", "rasmussen2006gp"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Why Titsias's Trace Term Prevents Inducing-Point Overfitting",
      category: "theory",
      markdown: "Earlier sparse approximations such as FITC treated inducing locations $Z$ as extra model hyperparameters, which could overfit noisy targets by clamping pseudo-inputs directly onto outliers and collapsing noise variance $\\sigma^2$. Titsias (2009) proved that treating $Z$ as variational parameters adds the exact nonnegative penalty $-\\frac{1}{2\\sigma^2}\\operatorname{Tr}(K_{NN} - Q_{NN})$ to the collapsed ELBO. Maximizing this bound simultaneously improves data fit and minimizes the Nystrom matrix approximation error.",
      formula: "\\mathcal{L}_{\\mathrm{VFE}}(Z) = \\ln \\mathcal{N}(y \\mid 0, Q_{NN} + \\sigma^2 I) - \\frac{1}{2\\sigma^2} \\operatorname{Tr}(K_{NN} - Q_{NN}) \\le \\ln p(y)",
      citations: ["titsias2009variational"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Numerically Stable Newton Iterations for Laplace GP Classification",
      category: "systems",
      markdown: "Directly inverting the kernel matrix $K$ inside the Laplace Hessian $K^{-1} + W$ is numerically unstable whenever $K$ is near-singular. Rasmussen and Williams avoid $K^{-1}$ completely by factoring the symmetric positive-definite matrix $B = I + W^{1/2} K W^{1/2}$ via Cholesky decomposition $L L^\\top = B$. Because $W_{ii} = \\pi_i(1 - \\pi_i) > 0$, all eigenvalues of $B$ are strictly $\\ge 1$, guaranteeing rock-solid conditioning for both Newton updates and the Laplace log marginal likelihood.",
      formula: "B = I + W^{1/2} K W^{1/2} = L L^\\top, \\qquad (K^{-1} + W)^{-1} = K - K W^{1/2} B^{-1} W^{1/2} K",
      citations: ["rasmussen2006gp", "bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Message Passing and Local Moment Projections in Expectation Propagation",
      category: "architecture",
      markdown: "Global inclusive KL $D_{\\mathrm{KL}}(p \\parallel q)$ is usually intractable in one shot because it requires expectations under the exact target $p$. Expectation Propagation solves it iteratively when $p(z) \\propto \\prod_i t_i(z)$ factorizes into local sites: at each step it removes one site approximation $\\tilde{t}_i$ to form the cavity $q^{\\setminus i}$, forms the tilted hybrid $q^{\\setminus i} t_i$, projects onto the Gaussian family by matching mean and variance, and updates $\\tilde{t}_i$. Unlike VI, EP is not guaranteed to converge monotonically and can occasionally produce negative site variances.",
      formula: "q^{\\mathrm{new}}(z) = \\arg\\min_{q \\in \\mathcal{Q}} D_{\\mathrm{KL}}\\big(q^{\\setminus i}(z)\\,t_i(z) \\parallel q(z)\\big)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-sparse-gp",
      slideId: "bridge-sparse-gp",
      title: "Optimal Collapsed Variational Posterior Over Inducing Values u",
      category: "theory",
      markdown: "For Gaussian observation noise, Titsias analytically eliminated the variational distribution $q(u)$ from the ELBO before optimizing $Z$ and kernel hyperparameters. The exact optimal $q^*(u)$ is Gaussian with covariance $\\Sigma_u = K_{MM} (K_{MM} + \\sigma^{-2} K_{MN} K_{NM})^{-1} K_{MM}$ and mean $\\mu_u = \\sigma^{-2} \\Sigma_u K_{MM}^{-1} K_{MN} y$. When observations are non-Gaussian or datasets have millions of points, Hensman et al. (SVGP) keep $q(u)$ explicit and optimize the uncollapsed bound via mini-batch stochastic gradients.",
      formula: "q^*(u) = \\mathcal{N}\\!\\left(\\sigma^{-2} K_{MM} \\Sigma_A K_{MN} y,\\; K_{MM} \\Sigma_A K_{MM}\\right), \\quad \\Sigma_A = \\left(K_{MM} + \\sigma^{-2} K_{MN} K_{NM}\\right)^{-1}",
      citations: ["titsias2009variational", "rasmussen2006gp"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Effective Degrees of Freedom and Choosing M in Sparse GPs",
      category: "systems",
      markdown: "How many inducing points $M$ does a smooth regression problem actually need? The answer is governed by the **effective dimensionality** $d_{\\mathrm{eff}} = \\operatorname{Tr}(K_{NN}(K_{NN} + \\sigma^2 I)^{-1})$, which counts how many kernel eigenvalues exceed the noise floor $\\sigma^2$. Burt et al. proved that once $M$ grows modestly beyond $d_{\\mathrm{eff}} \\ln N$, the KL divergence between the variational sparse GP and the exact GP posterior decays rapidly toward zero, explaining why the RMSE bar collapses well before $M = N$.",
      formula: "d_{\\mathrm{eff}} = \\operatorname{Tr}\\!\\left(K_{NN}(K_{NN} + \\sigma^2 I)^{-1}\\right) = \\sum_{i=1}^N \\frac{\\lambda_i}{\\lambda_i + \\sigma^2}",
      citations: ["titsias2009variational", "rasmussen2006gp"]
    },
    {
      id: "dd-bridge-inducing-coverage",
      slideId: "bridge-inducing-coverage",
      title: "Spectral Reach of RBF Kernels and Nystrom Eigenvalue Truncation",
      category: "theory",
      markdown: "Under a stationary squared-exponential kernel $k(x, x') = \\sigma_f^2 \\exp(-\\|x - x'\\|^2 / (2\\ell^2))$, kernel similarity drops to $e^{-2} \\approx 0.135$ at distance $2\\ell$ and $e^{-4.5} \\approx 0.011$ at distance $3\\ell$. Consequently, any training datum lying more than a few lengthscales from the nearest inducing point contributes a near-zero row to $K_{NM}$, forcing $Q_{ii} = k(x_i, Z) K_{MM}^{-1} k(Z, x_i) \\approx 0$ and leaving the diagonal trace penalty $K_{ii} - Q_{ii}$ at its full prior variance.",
      formula: "Q_{ii} = k(x_i, Z)\\,K_{MM}^{-1}\\,k(Z, x_i) \\le K_{ii}, \\quad \\lim_{\\mathrm{dist}(x_i, Z) \\to \\infty} Q_{ii} = 0",
      citations: ["titsias2009variational", "rasmussen2006gp"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Initializing and Optimizing Inducing Locations Z in High Dimensions",
      category: "systems",
      markdown: "In 1D, spacing inducing points uniformly across the input domain suffices; in high-dimensional robotic state spaces, grid placement suffers the curse of dimensionality. Practical SVGP implementations initialize $Z$ via k-means centroids or greedy pivoted Cholesky selection on the training set, then refine $Z$ continuously via gradient ascent on the variational lower bound so anchors automatically migrate toward high-curvature and densely sampled regions.",
      formula: "\\nabla_Z \\mathcal{L}_{\\mathrm{VFE}}(Z) = \\frac{\\partial}{\\partial Z}\\left[\\ln \\mathcal{N}(y \\mid 0, Q_{NN} + \\sigma^2 I) - \\frac{1}{2\\sigma^2}\\operatorname{Tr}(K_{NN} - Q_{NN})\\right]",
      citations: ["titsias2009variational"]
    },
    {
      id: "dd-bridge-gpc",
      slideId: "bridge-gpc",
      title: "Concavity of Logistic GP Log-Posterior and Unique MAP Mode",
      category: "theory",
      markdown: "For binary classification with logistic likelihood $p(y_i \\mid f_i) = \\sigma(y_i f_i)$ and zero-mean Gaussian prior $p(f) = \\mathcal{N}(0, K)$, the log-posterior is $\\Psi(f) = \\sum_i \\ln \\sigma(y_i f_i) - \\frac{1}{2} f^\\top K^{-1} f + c$. Its Hessian $\\nabla^2 \\Psi(f) = -K^{-1} - W$ is strictly negative definite everywhere because $K^{-1} \\succ 0$ and $W_{ii} = \\pi_i(1 - \\pi_i) > 0$. Strict concavity guarantees a unique global MAP mode $\\hat{f}$ with quadratic Newton convergence, extending [Lab M.3](#lab=bias-variance-evidence-laplace) to nonparametric kernels.",
      formula: "\\nabla \\Psi(f) = t - \\pi - K^{-1} f = 0, \\qquad \\nabla^2 \\Psi(f) = -(K^{-1} + W) \\prec 0",
      citations: ["rasmussen2006gp", "mackay1992evidence"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "MacKay's Probit Approximation to the Sigmoid-Gaussian Integral",
      category: "theory",
      markdown: "Exact Bayesian prediction in GP classification integrates the logistic sigmoid against the Gaussian predictive latent distribution: $p(y_* = +1 \\mid x_*) = \\int \\sigma(f_*)\\,\\mathcal{N}(f_* \\mid \\mu_*, \\sigma_*^2)\\,df_*$. While the logistic integral has no closed form, matching the sigmoid's slope at zero to the cumulative Gaussian probit $\\Phi(\\lambda f)$ with $\\lambda = \\sqrt{\\pi/8}$ yields the exact Gaussian convolution $\\Phi(\\lambda \\mu_* / \\sqrt{1 + \\lambda^2 \\sigma_*^2}) \\approx \\sigma(\\mu_* / \\sqrt{1 + \\pi \\sigma_*^2 / 8})$, preserving calibrated uncertainty far from data.",
      formula: "\\int \\sigma(f_*)\\,\\mathcal{N}(f_* \\mid \\mu_*, \\sigma_*^2)\\,df_* \\approx \\sigma\\!\\left(\\frac{\\mu_*}{\\sqrt{1 + \\frac{\\pi}{8}\\sigma_*^2}}\\right)",
      citations: ["mackay1992evidence", "bishop2006prml", "rasmussen2006gp"]
    }
  ],

  getHud(sim: LabM10Sim, params: LabParams): HudMetric[] {
    syncSimWithParams(sim, params);
    if (sim.view === "vi_ep") {
      const viRes = computeViVsEp2D({ rho: sim.rho });
      return [
        { label: "Target Rho", value: sim.rho.toFixed(2), tone: "ink" },
        { label: "VI Variance", value: viRes.viVar.toFixed(2), tone: "orange" },
        { label: "EP Variance", value: viRes.epVar.toFixed(2), tone: "green" },
        { label: "KL Gap", value: viRes.klViQP.toFixed(2), tone: "purple" }
      ];
    }
    const gpRes = computeSparseGpAndClassification({
      numInducingM: sim.numInducingM,
      inducingSpread: sim.inducingSpread,
      lengthScale: sim.lengthScale,
      gpNoise: sim.gpNoise,
      gpcScale: sim.gpcScale
    });
    if (sim.view === "sparse_gp") {
      const speedup = gpRes.sparseGp.costExact / Math.max(1, gpRes.sparseGp.costSparse);
      return [
        { label: "Inducing M", value: `${sim.numInducingM}`, tone: "orange" },
        { label: "Sparse RMSE", value: gpRes.sparseGp.rmseVsExact.toFixed(3), tone: "blue" },
        { label: "Op Speedup", value: `${speedup.toFixed(1)}x`, tone: "green" },
        { label: "Spread", value: sim.inducingSpread.toFixed(1), tone: "purple" }
      ];
    }
    const maxVar = Math.max(...gpRes.gpc.predVar);
    return [
      { label: "Logit Scale", value: sim.gpcScale.toFixed(2), tone: "purple" },
      { label: "Lengthscale", value: sim.lengthScale.toFixed(2), tone: "blue" },
      { label: "Log Marg Lik", value: gpRes.gpc.logMarginalLikelihood.toFixed(2), tone: "green" },
      { label: "Peak Latent Var", value: maxVar.toFixed(2), tone: "orange" }
    ];
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM10Sim>) {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });

    const titleLeft =
      sim.view === "vi_ep"
        ? "Factorized VI vs. EP Contours"
        : sim.view === "sparse_gp"
        ? "Sparse Inducing-Point GP"
        : "Laplace GP Binary Classification";
    const titleRight =
      sim.view === "vi_ep"
        ? "Variance & KL Comparison"
        : sim.view === "sparse_gp"
        ? "Compute O(N M^2) vs O(N^3) & RMSE"
        : "Latent Function f(x) & +/- 2 sigma";

    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, titleLeft, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, titleRight, undefined, PALETTE.purple);

    const compactL = left.h < 135 || left.w < 260;
    const compactR = right.h < 135 || right.w < 260;

    if (sim.view === "vi_ep") {
      const viRes = computeViVsEp2D({ rho: sim.rho });

      const topReserve = compactL ? 4 : 24;
      const botReserve = 28;
      const sidePad = compactL ? 12 : 20;
      const plotX = left.x + sidePad;
      const plotY = left.y + topReserve;
      const plotW = Math.max(40, left.w - sidePad * 2);
      const plotH = Math.max(32, left.h - topReserve - botReserve);

      const range = 2.4;
      const toPlot = (pt: [number, number]): [number, number] => [
        plotX + ((pt[0] + range) / (2 * range)) * plotW,
        plotY + plotH - ((pt[1] + range) / (2 * range)) * plotH
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = -2; g <= 2; g += 1) {
        const [gx] = toPlot([g, -range]);
        const [, gy] = toPlot([-range, g]);
        ctx.beginPath();
        ctx.moveTo(gx, plotY);
        ctx.lineTo(gx, plotY + plotH);
        ctx.moveTo(plotX, gy);
        ctx.lineTo(plotX + plotW, gy);
        ctx.stroke();
      }

      const drawContour = (pts: [number, number][], color: string, lw: number, dash?: number[]) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const [cx, cy] = toPlot(pt);
          if (idx === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      };

      drawContour(viRes.epEllipse, PALETTE.green, 2.5, [6, 3]);
      drawContour(viRes.viEllipse, PALETTE.orange, 2.6);
      drawContour(viRes.targetEllipse, PALETTE.ink, 2.8);
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      if (!compactL) {
        drawPillRow(
          ctx,
          [
            { text: "Target p(z)", color: PALETTE.ink },
            { text: `VI: ${viRes.viVar.toFixed(2)}`, color: PALETTE.orange },
            { text: `EP: ${viRes.epVar.toFixed(2)}`, color: PALETTE.green }
          ],
          left.x + 8,
          left.y + 2,
          Math.max(60, left.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const track = getPanelTrackGeometry(panels.left);
      drawSliderRail(ctx, track.x0, track.x1, track.y, (sim.rho + 0.9) / 1.8, PALETTE.orange);

      // Right panel: Variance & KL Bars (clean horizontal layout guaranteed overlap-free)
      ctx.save();
      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const maxKl = Math.max(1.2, viRes.klViQP);
      const rows = [
        { label: `VI Variance: ${viRes.viVar.toFixed(2)}`, frac: viRes.viVar, color: PALETTE.orange },
        { label: `EP Variance: ${viRes.epVar.toFixed(2)}`, frac: viRes.epVar, color: PALETTE.green },
        { label: `KL(q || p) VI: ${viRes.klViQP.toFixed(2)}`, frac: viRes.klViQP / maxKl, color: PALETTE.purple },
        { label: `KL(p || q) EP: ${viRes.klEpPQ.toFixed(2)}`, frac: viRes.klEpPQ / maxKl, color: PALETTE.blue }
      ];
      const rowStep = clamp((right.h - 12) / rows.length, 22, 46);
      const barH = compactR ? 8 : 12;
      ctx.font = compactR ? "600 9.5px Inter, sans-serif" : "600 11px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";

      rows.forEach((row, idx) => {
        const labelY = right.y + 16 + idx * rowStep;
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(row.label, rx, labelY);
        const by = labelY + 3;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, by, rw, barH);
        ctx.fillStyle = row.color;
        ctx.fillRect(rx, by, row.frac <= 1e-6 ? 0 : Math.max(3, clamp(row.frac, 0, 1) * rw), barH);
      });
      ctx.restore();
    } else if (sim.view === "sparse_gp") {
      const { sparseGp } = computeSparseGpAndClassification({
        numInducingM: sim.numInducingM,
        inducingSpread: sim.inducingSpread,
        lengthScale: sim.lengthScale,
        gpNoise: sim.gpNoise,
        gpcScale: sim.gpcScale
      });

      let minY = -2.2;
      let maxY = 2.2;
      for (let i = 0; i < sparseGp.grid.length; i++) {
        minY = Math.min(
          minY,
          sparseGp.exactMean[i] - 2 * sparseGp.exactStd[i],
          sparseGp.sparseMean[i] - 2 * sparseGp.sparseStd[i]
        );
        maxY = Math.max(
          maxY,
          sparseGp.exactMean[i] + 2 * sparseGp.exactStd[i],
          sparseGp.sparseMean[i] + 2 * sparseGp.sparseStd[i]
        );
      }
      const padSpanY = Math.max(0.4, (maxY - minY) * 0.08);
      minY -= padSpanY;
      maxY += padSpanY;

      const topReserve = compactL ? 4 : 24;
      const botReserve = 28;
      const sidePad = compactL ? 10 : 16;
      const plotX = left.x + sidePad;
      const plotY = left.y + topReserve;
      const plotW = Math.max(40, left.w - sidePad * 2);
      const plotH = Math.max(32, left.h - topReserve - botReserve);

      const toX = (xv: number) => plotX + ((xv + 3) / 6) * plotW;
      const toY = (yv: number) =>
        plotY + plotH - ((yv - minY) / Math.max(1e-6, maxY - minY)) * plotH;

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      // Zero line
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      const yZero = toY(0);
      ctx.beginPath();
      ctx.moveTo(plotX, yZero);
      ctx.lineTo(plotX + plotW, yZero);
      ctx.stroke();

      // Exact GP +/- 2 sigma band
      ctx.fillStyle = "rgba(51, 65, 85, 0.12)";
      ctx.beginPath();
      sparseGp.grid.forEach((xg, i) => {
        const px = toX(xg);
        const py = toY(sparseGp.exactMean[i] + 2 * sparseGp.exactStd[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      for (let i = sparseGp.grid.length - 1; i >= 0; i--) {
        ctx.lineTo(toX(sparseGp.grid[i]), toY(sparseGp.exactMean[i] - 2 * sparseGp.exactStd[i]));
      }
      ctx.closePath();
      ctx.fill();

      // Sparse GP +/- 2 sigma band
      ctx.fillStyle = "rgba(42, 120, 214, 0.22)";
      ctx.beginPath();
      sparseGp.grid.forEach((xg, i) => {
        const px = toX(xg);
        const py = toY(sparseGp.sparseMean[i] + 2 * sparseGp.sparseStd[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      for (let i = sparseGp.grid.length - 1; i >= 0; i--) {
        ctx.lineTo(toX(sparseGp.grid[i]), toY(sparseGp.sparseMean[i] - 2 * sparseGp.sparseStd[i]));
      }
      ctx.closePath();
      ctx.fill();

      // Exact GP mean (dashed dark)
      ctx.save();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      sparseGp.grid.forEach((xg, i) => {
        const px = toX(xg);
        const py = toY(sparseGp.exactMean[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();

      // Sparse GP mean (solid blue)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      sparseGp.grid.forEach((xg, i) => {
        const px = toX(xg);
        const py = toY(sparseGp.sparseMean[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Inducing points along bottom edge of plot
      for (const xu of sparseGp.xInducing) {
        const ix = toX(xu);
        ctx.strokeStyle = "rgba(235, 104, 52, 0.30)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(ix, plotY);
        ctx.lineTo(ix, plotY + plotH);
        ctx.stroke();

        const iy = plotY + plotH - 6;
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.moveTo(ix, iy - 5);
        ctx.lineTo(ix + 4.5, iy);
        ctx.lineTo(ix, iy + 5);
        ctx.lineTo(ix - 4.5, iy);
        ctx.closePath();
        ctx.fill();
      }

      // Training points
      for (let i = 0; i < sparseGp.xTrain.length; i++) {
        const px = toX(sparseGp.xTrain[i]);
        const py = toY(sparseGp.yTrain[i]);
        ctx.fillStyle = PALETTE.ink;
        ctx.beginPath();
        ctx.arc(px, py, compactL ? 2.8 : 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      if (!compactL) {
        drawPillRow(
          ctx,
          [
            { text: "Exact GP", color: PALETTE.ink },
            { text: `Sparse M=${sim.numInducingM}`, color: PALETTE.blue },
            { text: "Inducing Z", color: PALETTE.orange }
          ],
          left.x + 8,
          left.y + 2,
          Math.max(60, left.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const leftTrack = getPanelTrackGeometry(panels.left);
      drawSliderRail(
        ctx,
        leftTrack.x0,
        leftTrack.x1,
        leftTrack.y,
        (sim.numInducingM - 2) / 12,
        PALETTE.blue
      );

      // Right panel: Compute Cost O(N^3) vs O(N M^2) & RMSE
      ctx.save();
      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const maxCost = Math.max(sparseGp.costExact, sparseGp.costSparse);
      const rmseScale = clamp(sparseGp.rmseVsExact / 0.8, 0, 1);
      const rightRows = [
        {
          label: `Exact O(N^3): ${sparseGp.costExact}`,
          frac: sparseGp.costExact / maxCost,
          color: PALETTE.slate
        },
        {
          label: `Sparse O(N M^2): ${sparseGp.costSparse}`,
          frac: sparseGp.costSparse / maxCost,
          color: PALETTE.blue
        },
        {
          label: `RMSE vs Exact: ${sparseGp.rmseVsExact.toFixed(3)}`,
          frac: rmseScale,
          color: sparseGp.rmseVsExact < 0.08 ? PALETTE.green : PALETTE.orange
        }
      ];

      if (compactR) {
        const rowStep = clamp((right.h - 36) / rightRows.length, 12, 20);
        const labelW = Math.min(165, rw * 0.58);
        const barX = rx + labelW + 8;
        const barW = Math.max(24, rw - labelW - 8);
        ctx.font = "600 9px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        rightRows.forEach((row, idx) => {
          const cy = right.y + 8 + idx * rowStep;
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(row.label, rx, cy);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(barX, cy - 4, barW, 8);
          ctx.fillStyle = row.color;
          ctx.fillRect(barX, cy - 4, row.frac <= 1e-6 ? 0 : Math.max(3, clamp(row.frac, 0, 1) * barW), 8);
        });
      } else {
        const botReserveR = 32;
        const rowStep = clamp((right.h - botReserveR - 8) / rightRows.length, 24, 46);
        const barH = 12;
        ctx.font = "600 11px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";

        rightRows.forEach((row, idx) => {
          const labelY = right.y + 16 + idx * rowStep;
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(row.label, rx, labelY);
          const by = labelY + 3;
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rx, by, rw, barH);
          ctx.fillStyle = row.color;
          ctx.fillRect(rx, by, row.frac <= 1e-6 ? 0 : Math.max(3, clamp(row.frac, 0, 1) * rw), barH);
        });
      }
      ctx.restore();

      const rightTrack = getPanelTrackGeometry(panels.right, true);
      drawSliderRail(
        ctx,
        rightTrack.x0,
        rightTrack.x1,
        rightTrack.y,
        (sim.inducingSpread - 0.5) / 2.5,
        PALETTE.orange
      );
    } else {
      // View: "gpc" -> Laplace Binary GP Classification
      const { gpc } = computeSparseGpAndClassification({
        numInducingM: sim.numInducingM,
        inducingSpread: sim.inducingSpread,
        lengthScale: sim.lengthScale,
        gpNoise: sim.gpNoise,
        gpcScale: sim.gpcScale
      });

      // Left panel: Class probability p(y = +1 | x) in [0, 1]
      const topReserveL = compactL ? 4 : 24;
      const botReserveL = 28;
      const sidePadL = compactL ? 28 : 34;
      const rightPadL = compactL ? 10 : 16;
      const plotX = left.x + sidePadL;
      const plotY = left.y + topReserveL;
      const plotW = Math.max(40, left.w - sidePadL - rightPadL);
      const plotH = Math.max(32, left.h - topReserveL - botReserveL);

      const toProbX = (xv: number) => plotX + ((xv + 3) / 6) * plotW;
      const toProbY = (pv: number) => plotY + plotH - clamp(pv, 0, 1) * plotH;

      ctx.save();
      ctx.font = compactL ? "9px ui-monospace, monospace" : "10px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tick of [0, 0.5, 1]) {
        const ty = toProbY(tick);
        ctx.fillText(tick.toFixed(1), plotX - 5, ty);
      }

      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      // Decision boundary p = 0.5
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      const yHalf = toProbY(0.5);
      ctx.beginPath();
      ctx.moveTo(plotX, yHalf);
      ctx.lineTo(plotX + plotW, yHalf);
      ctx.stroke();
      ctx.setLineDash([]);

      // Predictive probability curve
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      gpc.grid.forEach((xg, i) => {
        const px = toProbX(xg);
        const py = toProbY(gpc.predProb[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Binary training observations at y=0.94 (+1) and y=0.06 (-1)
      for (let i = 0; i < gpc.xTrain.length; i++) {
        const isPos = gpc.yTrain[i] > 0;
        const px = toProbX(gpc.xTrain[i]);
        const py = toProbY(isPos ? 0.94 : 0.06);
        ctx.fillStyle = isPos ? PALETTE.blue : PALETTE.red;
        ctx.beginPath();
        ctx.arc(px, py, compactL ? 3.5 : 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      if (!compactL) {
        drawPillRow(
          ctx,
          [
            { text: "p(y=+1|x)", color: PALETTE.green },
            { text: "Class +1", color: PALETTE.blue },
            { text: "Class -1", color: PALETTE.red }
          ],
          left.x + 8,
          left.y + 2,
          Math.max(60, left.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const leftTrack = getPanelTrackGeometry(panels.left);
      drawSliderRail(
        ctx,
        leftTrack.x0,
        leftTrack.x1,
        leftTrack.y,
        (sim.gpcScale - 0.3) / 5.7,
        PALETTE.purple
      );

      // Right panel: Latent Function f(x) & +/- 2 sigma band
      let minF = -3.2;
      let maxF = 3.2;
      for (let i = 0; i < gpc.grid.length; i++) {
        const sd = Math.sqrt(Math.max(0, gpc.predVar[i]));
        minF = Math.min(minF, gpc.predMean[i] - 2 * sd);
        maxF = Math.max(maxF, gpc.predMean[i] + 2 * sd);
      }
      const padF = Math.max(0.4, (maxF - minF) * 0.08);
      minF -= padF;
      maxF += padF;

      const rPadL = compactR ? 30 : 38;
      const rPadR = compactR ? 10 : 16;
      const rPadT = compactR ? 8 : 18;
      const rPadB = compactR ? 16 : 24;
      const rPlotX = right.x + rPadL;
      const rPlotY = right.y + rPadT;
      const rPlotW = Math.max(40, right.w - rPadL - rPadR);
      const rPlotH = Math.max(32, right.h - rPadT - rPadB);

      const toLatX = (xv: number) => rPlotX + ((xv + 3) / 6) * rPlotW;
      const toLatY = (fv: number) =>
        rPlotY + rPlotH - ((fv - minF) / Math.max(1e-6, maxF - minF)) * rPlotH;

      ctx.save();
      ctx.font = compactR ? "9px ui-monospace, monospace" : "10px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tv of [minF, 0, maxF]) {
        const ty = toLatY(tv);
        ctx.fillText(tv.toFixed(1), rPlotX - 5, ty);
      }

      ctx.beginPath();
      ctx.rect(rPlotX, rPlotY, rPlotW, rPlotH);
      ctx.clip();

      const yLatZero = toLatY(0);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rPlotX, yLatZero);
      ctx.lineTo(rPlotX + rPlotW, yLatZero);
      ctx.stroke();

      // +/- 2 sigma band
      ctx.fillStyle = "rgba(98, 80, 214, 0.20)";
      ctx.beginPath();
      gpc.grid.forEach((xg, i) => {
        const sd = Math.sqrt(Math.max(0, gpc.predVar[i]));
        const px = toLatX(xg);
        const py = toLatY(gpc.predMean[i] + 2 * sd);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      for (let i = gpc.grid.length - 1; i >= 0; i--) {
        const sd = Math.sqrt(Math.max(0, gpc.predVar[i]));
        ctx.lineTo(toLatX(gpc.grid[i]), toLatY(gpc.predMean[i] - 2 * sd));
      }
      ctx.closePath();
      ctx.fill();

      // Latent mean curve
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      gpc.grid.forEach((xg, i) => {
        const px = toLatX(xg);
        const py = toLatY(gpc.predMean[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Laplace mode fHat markers
      for (let i = 0; i < gpc.xTrain.length; i++) {
        const px = toLatX(gpc.xTrain[i]);
        const py = toLatY(gpc.fHat[i]);
        ctx.fillStyle = gpc.yTrain[i] > 0 ? PALETTE.blue : PALETTE.red;
        ctx.beginPath();
        ctx.arc(px, py, compactR ? 3 : 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rPlotX, rPlotY, rPlotW, rPlotH);

      if (!compactR) {
        drawPillLabel(ctx, `LML ${gpc.logMarginalLikelihood.toFixed(2)}`, rPlotX + rPlotW - 6, rPlotY + 14, {
          align: "right",
          color: PALETTE.purple,
          border: PALETTE.purple,
          bounds: { x: rPlotX, y: rPlotY, w: rPlotW, h: rPlotH }
        });
      }
    }

    const handles = labM10VariationalEpSparseGp.getHandles
      ? labM10VariationalEpSparseGp.getHandles(safe, state)
      : [];
    const rightTrackDraw = getPanelTrackGeometry(panels.right, sim.view === "sparse_gp");
    for (const h of handles) {
      const boundBox =
        h.id === "m10-spread"
          ? rightTrackDraw.useSide
            ? { x: rightTrackDraw.x0 - 8, y: right.y, w: right.x + right.w - (rightTrackDraw.x0 - 8), h: right.h }
            : right
          : left;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id || isHandleFocused(state, h.id),
        active: state.activeHandle === h.id,
        accent: h.id === "m10-gpc-scale" ? PALETTE.purple : h.id === "m10-spread" || h.id === "m10-rho" ? PALETTE.orange : PALETTE.blue,
        labelOffsetY: h.id === "m10-spread" && rightTrackDraw.useSide ? -19 : undefined,
        bounds: boundBox
      });
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM10Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });
    const leftTrack = getPanelTrackGeometry(panels.left);
    const rightTrack = getPanelTrackGeometry(panels.right, sim.view === "sparse_gp");

    if (sim.view === "vi_ep") {
      const t = (sim.rho + 0.9) / 1.8;
      return [
        {
          id: "m10-rho",
          x: leftTrack.x0 + clamp(t, 0, 1) * leftTrack.span,
          y: leftTrack.y,
          radius: 10,
          label: "Corr Rho"
        }
      ];
    }
    if (sim.view === "sparse_gp") {
      const tM = (sim.numInducingM - 2) / 12;
      const tSpread = (sim.inducingSpread - 0.5) / 2.5;
      return [
        {
          id: "m10-inducing-m",
          x: leftTrack.x0 + clamp(tM, 0, 1) * leftTrack.span,
          y: leftTrack.y,
          radius: 10,
          label: "Inducing M"
        },
        {
          id: "m10-spread",
          x: rightTrack.x0 + clamp(tSpread, 0, 1) * rightTrack.span,
          y: rightTrack.y,
          radius: 10,
          label: "Spread"
        }
      ];
    }
    const tScale = (sim.gpcScale - 0.3) / 5.7;
    return [
      {
        id: "m10-gpc-scale",
        x: leftTrack.x0 + clamp(tScale, 0, 1) * leftTrack.span,
        y: leftTrack.y,
        radius: 10,
        label: "Logit Scale"
      }
    ];
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM10Sim) {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });
    const leftTrack = getPanelTrackGeometry(panels.left);
    const rightTrack = getPanelTrackGeometry(panels.right, sim.view === "sparse_gp");

    if (handleId === "m10-rho") {
      const relX = clamp((ctx.x - leftTrack.x0) / leftTrack.span, 0, 1);
      const val = Number((-0.9 + relX * 1.8).toFixed(2));
      sim.rho = val;
      ctx.setParam?.("rho", val);
    } else if (handleId === "m10-inducing-m") {
      const relX = clamp((ctx.x - leftTrack.x0) / leftTrack.span, 0, 1);
      const val = Math.round(2 + relX * 12);
      sim.numInducingM = val;
      ctx.setParam?.("numInducingM", val);
    } else if (handleId === "m10-spread") {
      const relX = clamp((ctx.x - rightTrack.x0) / rightTrack.span, 0, 1);
      const val = Number((0.5 + relX * 2.5).toFixed(1));
      sim.inducingSpread = val;
      ctx.setParam?.("inducingSpread", val);
    } else if (handleId === "m10-gpc-scale") {
      const relX = clamp((ctx.x - leftTrack.x0) / leftTrack.span, 0, 1);
      const val = Number((0.3 + relX * 5.7).toFixed(1));
      sim.gpcScale = val;
      ctx.setParam?.("gpcScale", val);
    }
  },

  Inspector: LabM10Inspector
};
