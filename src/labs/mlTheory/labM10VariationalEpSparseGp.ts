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
      id: "intro-1",
      kicker: "Approximate Inference",
      title: "1. Factorized VI vs. Expectation Propagation",
      body: "Robot posteriors $p(z \\mid x)$ are intractable to store densely, so we use a **factorized approximation** $q(z) = \\prod_i q_i(z_i)$ with zero off-diagonal tilt. By the Kullback-Leibler (KL) asymmetry in [Lab M.1](#lab=bayes-decision-kl-divergence), two objectives diverge sharply. **Mean-Field Variational Inference (VI, orange circle)** minimizes mode-seeking **exclusive KL** $D_{\\mathrm{KL}}(q \\parallel p)$. **Expectation Propagation (EP, teal circle)** minimizes mass-covering **inclusive KL** $D_{\\mathrm{KL}}(p \\parallel q)$ by matching global mean and variance moments.",
      callout: "Exclusive KL forces factorized VI to hug the narrow conditional width, whereas inclusive KL keeps EP spread across the target support.",
      presetPatch: { view: "vi_ep", rho: 0.75 }
    },
    {
      id: "intro-2",
      kicker: "Divergence Asymmetry",
      title: "2. Correlation Exposes Variance Collapse",
      body: "At correlation $\\rho = -0.85$, the dark ellipse tilts top-left to bottom-right while both factorized circles remain axis-aligned. Stretching the orange VI circle to variance `1.0` spills probability into empty top-right and bottom-left corners where $p(z_1, z_2)$ is tiny. That triggers a massive exclusive KL $D_{\\mathrm{KL}}(q \\parallel p)$ penalty, causing **variance collapse**. VI shrinks to conditional slice width $1 - \\rho^2$ (matching $1 / \\Lambda_{ii}$ in [Lab M.2](#lab=gaussian-precision-exponential-family)), while EP keeps variance `1.0`.",
      callout: "Watch the orange VI contour shrink inward as correlation strengthens while the teal EP contour holds its radius.",
      presetPatch: { view: "vi_ep", rho: -0.85 }
    },
    {
      id: "intro-3",
      kicker: "Sparse Gaussian Processes",
      title: "3. Breaking the Cubic GP Bottleneck",
      body: "Exact Gaussian Process (GP) regression ([Lab M.4](#lab=kernels-svm-duality-ard-gp)) factors an $N \\times N$ covariance matrix $K_{NN}$ in $\\mathcal{O}(N^3)$ time. That cubic cost quickly stalls large trajectory datasets. **Variational Sparse GPs** summarize $N$ training dots (`N = 16`) through $M \\ll N$ **inducing points** (orange diamonds at pseudo-inputs $Z$ with latent values $u$). Acting as anchor sensors, they cut factorization cost to $\\mathcal{O}(N M^2)$ plus an $\\mathcal{O}(M^3)$ solve, shown on the right cost bars.",
      callout: "With only 4 poorly spread inducing points, the blue sparse GP misses outer observations.",
      presetPatch: { view: "sparse_gp", numInducingM: 4, inducingSpread: 1.4, lengthScale: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "Inducing Coverage",
      title: "4. Matching Exact Posteriors with M Pseudo-Inputs",
      body: "Sparse GPs replace $K_{NN}$ with the **Nystrom low-rank covariance** $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$. Here $K_{NM}$ compares training points to the $M$ inducing diamonds, and $K_{MM}$ is the anchor-to-anchor kernel matrix, so data communicate only through those anchors. Titsias adds a **trace penalty** $\\operatorname{Tr}(K_{NN} - Q_{NN}) / (2\\sigma^2)$ (with noise variance $\\sigma^2$) for missed diagonal variance. Spreading $M = 10$ anchors across $[-2.8, 2.8]$ matches the dashed exact GP closely at low cost.",
      callout: "Both inducing count and spatial spread govern sparse GP approximation accuracy.",
      presetPatch: { view: "sparse_gp", numInducingM: 10, inducingSpread: 2.8, lengthScale: 0.85 }
    },
    {
      id: "intro-5",
      kicker: "Non-Gaussian Likelihoods",
      title: "5. Laplace Approximation for GP Classification",
      body: "GP classification fuses the function prior ([Lab M.4](#lab=kernels-svm-duality-ard-gp)) with Laplace curvature ([Lab M.3](#lab=bias-variance-evidence-laplace)). Binary labels $y \\in \\{-1, +1\\}$ pass an unobserved **latent logit function** $f(x)$ (right panel) through a logistic sigmoid $\\sigma(f(x))$. **Newton steps** find the maximum a posteriori (MAP) peak $\\hat{f}(x)$ and diagonal curvature $W$ ($W_{ii} = \\pi_i(1 - \\pi_i)$, $\\pi_i = \\sigma(\\hat{f}(x_i))$). Fitting a Gaussian over $f$ enables **probit moderation**, pulling probabilities back toward `0.5` far from data.",
      callout: "The left panel plots calibrated class probabilities while the right panel displays latent mean and $\\pm 2\\sigma$ bands.",
      presetPatch: { view: "gpc", lengthScale: 0.85, gpcScale: 2.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Mean-Field VI vs. Expectation Propagation",
      body: "Right now Target Correlation sits at a modest `0.40`, so the dark tilted Gaussian ellipse stays fairly round and both the solid orange VI circle and dashed teal EP circle still look close. On the right panel, the four horizontal bars track marginal variance alongside both KL divergences, $D_{\\mathrm{KL}}(q \\parallel p)$ for VI and $D_{\\mathrm{KL}}(p \\parallel q)$ for EP. Push Target Correlation to `0.80` or beyond (or `-0.80` or lower) using the slider or bottom `Corr Rho` handle. Watch the orange circle collapse inward as the target stretches diagonally while the teal circle stays steady.",
      tryPrompt: "Push Target Correlation to at least 0.80 (or -0.80) using the slider or handle to observe stark variance underestimation.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["targetEllipse", "viEllipse", "epEllipse"],
      focusHandles: ["m10-rho"],
      presetPatch: { view: "vi_ep", rho: 0.4 },
      whyExplanation: "Because $q(z) = \\prod_i q_i(z_i)$ cannot rotate off-axis, exclusive KL $D_{\\mathrm{KL}}(q \\parallel p)$ avoids empty corners by shrinking VI variance to $1 / \\Lambda_{ii} = 1 - \\rho^2$. Inclusive KL $D_{\\mathrm{KL}}(p \\parallel q)$ penalizes missing true target mass instead, keeping EP variance at `1.0`.",
      takeaway: "Mode-seeking Mean-Field VI underestimates marginal variance on correlated targets, whereas EP preserves global dispersion.",
      goal: {
        prompt: "Set Target Correlation magnitude to 0.80 or greater.",
        check: (sim: LabM10Sim) => sim.view === "vi_ep" && Math.abs(sim.rho) >= 0.8
      },
      formalization: {
        label: "VI vs. EP KL Objectives",
        formula: "D_{\\text{KL}}(q \\parallel p) \\quad \\text{(VI, mode-seeking)} \\qquad \\text{vs.} \\qquad D_{\\text{KL}}(p \\parallel q) \\quad \\text{(EP, moment-matching)}",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Why does factorized Mean-Field VI underestimate marginal variance when latent variables are strongly correlated?",
        options: [
          "Expectation Propagation enforces a zero-mean constraint on every factor",
          "Factorized q(z) = prod q_i(z_i) under exclusive KL avoids low-density tails of p, collapsing variance to 1 - rho^2",
          "Inclusive KL penalizes over-dispersion by shrinking variance below conditional precision",
          "Mean-Field VI uses exact Cholesky sampling rather than deterministic optimization"
        ],
        correctIndex: 1,
        hint: "Think about how a diagonal ellipse fits inside a tightly tilted ellipse without spilling into empty corners.",
        explanation: "Minimizing exclusive KL(q || p) over factorized q(z) = prod_i q_i(z_i) matches inverse conditional precisions rather than marginal variances, yielding variance 1 - rho^2."
      }
    },
    {
      id: "step-2",
      title: "Sparse Inducing-Point GP Scaling",
      body: "Now examine how anchor count controls accuracy and compute in `Sparse GP` view. The preset starts with just `M = 3` orange inducing diamonds spanning `[-2.4, 2.4]`, leaving wide gaps between anchors so the blue sparse GP curve diverges noticeably from the dashed exact GP mean and gray $\\pm 2\\sigma$ band. On the right panel, the root-mean-square error (`RMSE vs Exact`) bar sits high while the blue $\\mathcal{O}(N M^2)$ cost bar stays tiny compared to $\\mathcal{O}(N^3)$. Raise Inducing Points M to `9` or more and watch the RMSE bar drop rapidly as the curves lock together.",
      tryPrompt: "Increase Inducing Points M to 9 or more and watch the RMSE against the exact GP drop rapidly.",
      visibleControls: ["view", "numInducingM", "lengthScale"],
      visibleLayers: ["exactGp", "sparseGp", "inducing"],
      focusHandles: ["m10-inducing-m"],
      presetPatch: { view: "sparse_gp", numInducingM: 3, inducingSpread: 2.4, lengthScale: 0.85 },
      bridgePages: [
        {
          id: "bridge-sparse-gp",
          kicker: "Bridge: Variational Free Energy for GPs",
          title: "From Finite Latents to Inducing Pseudo-Inputs",
          body: "Just as VI introduces a factorized density $q(z)$ over finite latent variables, sparse GPs place a Gaussian over $M$ inducing values $u$ at pseudo-inputs $Z$. Conditioning on $u$ replaces dense $K_{NN}$ with the rank-$M$ **Nystrom matrix** $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$. Titsias's objective then subtracts the trace residual $\\operatorname{Tr}(K_{NN} - Q_{NN}) / (2\\sigma^2)$. That penalty accounts for variance missed by the $M$ anchors.",
          callout: "Even moderate $M$ captures smooth variations when the kernel lengthscale spans nearby points.",
          presetPatch: { view: "sparse_gp", numInducingM: 3, inducingSpread: 1.4, lengthScale: 0.85 }
        }
      ],
      whyExplanation: "Each extra diamond enriches the rank-$M$ basis $Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}$, letting it reproduce finer kernel eigenmodes. Factoring an $M \\times M$ Cholesky matrix avoids inverting $K_{NN}$, cutting compute from $\\mathcal{O}(N^3)$ to $\\mathcal{O}(N M^2)$ while shrinking the residual trace.",
      takeaway: "Inducing points reduce GP inference complexity from O(N^3) to O(N M^2) while driving posterior RMSE toward zero as M grows.",
      goal: {
        prompt: "Set Inducing Points M to 9 or more.",
        check: (sim: LabM10Sim) => sim.view === "sparse_gp" && sim.numInducingM >= 9
      },
      formalization: {
        label: "Titsias Sparse Variational Lower Bound",
        formula: "\\mathcal{L}_{\\text{sparse}} = \\ln \\mathcal{N}(y \\mid 0, Q_{NN} + \\sigma^2 I) - \\frac{1}{2\\sigma^2} \\operatorname{Tr}(K_{NN} - Q_{NN})",
        citations: ["titsias2009variational", "rasmussen2006gp"]
      },
      microCheck: {
        question: "How does introducing M inducing pseudo-inputs reduce exact GP inference cost for N training points?",
        options: [
          "From O(N^2) down to O(M)",
          "From O(N^3) down to O(M^4)",
          "From O(N^3) down to O(N M^2)",
          "From O(N log N) down to O(M log M)"
        ],
        correctIndex: 2,
        hint: "Forming K_mn Lambda^{-1} K_nm costs O(N M^2), and Cholesky of an M x M matrix costs O(M^3).",
        explanation: "Using M << N inducing points avoids inverting an N x N matrix, replacing O(N^3) with O(N M^2) matrix products and an O(M^3) factorization."
      }
    },
    {
      id: "step-3",
      title: "Inducing Point Coverage and Placement",
      body: "Count alone cannot guarantee accuracy if the anchors cluster tightly together. Here you have `M = 8` inducing diamonds, yet their spread is cramped to `0.8` near the origin while the `16` training points reach out across `[-2.85, 2.85]`. Look at the outer edges of the left plot where $|x| > 1$: the blue sparse mean flattens back toward zero and its uncertainty swells toward the uninformed prior, driving `RMSE vs Exact` sharply higher. Widen Inducing Spread to `2.6` or more using the slider or right-panel `Spread` handle to cover the full dataset span.",
      tryPrompt: "Widen Inducing Spread to 2.6 or higher (using the slider or right-panel Spread handle) so inducing points cover the full domain.",
      visibleControls: ["view", "numInducingM", "inducingSpread", "lengthScale"],
      visibleLayers: ["exactGp", "sparseGp", "inducing"],
      focusHandles: ["m10-spread"],
      presetPatch: { view: "sparse_gp", numInducingM: 8, inducingSpread: 0.8, lengthScale: 0.85 },
      bridgePages: [
        {
          id: "bridge-inducing-coverage",
          kicker: "Bridge: Spatial Support of Pseudo-Inputs",
          title: "Why Placement Matters as Much as Count",
          body: "Each inducing diamond acts like a knot sensor whose reach spans roughly a couple of **kernel lengthscales** $\\ell$. For any test input $x_*$ far outside the pseudo-input set $Z$, cross-covariance $k(x_*, Z)$ shrinks toward zero. Conditionally independent of $u$, predictions forget outer data points. The sparse mean then reverts to `0`, and variance swells toward the uninformed prior.",
          callout: "Watch how outer observations remain ignored until inducing spread reaches the edges of the training interval.",
          presetPatch: { view: "sparse_gp", numInducingM: 8, inducingSpread: 0.7, lengthScale: 0.85 }
        }
      ],
      whyExplanation: "Spreading the diamonds outward brings every boundary datum within roughly one lengthscale $\\ell$ of an anchor, restoring non-zero cross-covariances $k(x_*, Z)$ across $[-2.85, 2.85]$. That drives down the diagonal Nystrom residual $K_{ii} - Q_{ii}$ at the edges, eliminating prior reversion and pulling the blue mean back onto the exact dashed curve.",
      takeaway: "Inducing points must span the support of the data; clustered inducing points revert to the prior in uncovered regions.",
      goal: {
        prompt: "Increase Inducing Spread to 2.6 or more.",
        check: (sim: LabM10Sim) => sim.view === "sparse_gp" && sim.inducingSpread >= 2.6
      },
      formalization: {
        label: "Nystrom Low-Rank Kernel Approximation",
        formula: "Q_{NN} = K_{NM} K_{MM}^{-1} K_{MN}, \\qquad \\Lambda_{ii} = K_{ii} - Q_{ii} + \\sigma^2",
        citations: ["titsias2009variational"]
      },
      microCheck: {
        question: "What happens to the sparse GP posterior in regions far outside the inducing-point span?",
        options: [
          "The sparse mean reverts toward the prior mean and variance inflates toward the prior variance",
          "The sparse mean interpolates the exact GP even more tightly",
          "The predictive variance collapses artificially to zero",
          "Computational cost jumps back to O(N^3)"
        ],
        correctIndex: 0,
        hint: "What is k(x_*, Z) when x_* is many lengthscales away from every inducing point in Z?",
        explanation: "When test inputs lie far from all inducing points, cross-covariances k(x_*, Z) vanish, so the predictive mean returns to 0 and variance approaches the prior."
      }
    },
    {
      id: "step-4",
      title: "Laplace Binary GP Classification",
      body: "Now switch into `GP Classif` view, where blue dots (`+1`) and red dots (`-1`) replace continuous regression targets. The right panel plots the unobserved **latent logit function** $\\hat{f}(x)$ from Newton steps with its purple $\\pm 2\\sigma$ band. The left panel maps that Gaussian latent into a calibrated green curve $p(y_* = +1 \\mid x_*)$ across test inputs $x_*$. Raise Latent Signal Scale from `1.2` to `4.0` or higher to sharpen transitions between the two classes.",
      tryPrompt: "Raise Latent Signal Scale to 4.0 or higher to sharpen the latent logits and drive class probabilities closer to 0 and 1.",
      visibleControls: ["view", "gpcScale", "lengthScale"],
      visibleLayers: ["gpcProb", "gpcLatent"],
      focusHandles: ["m10-gpc-scale"],
      presetPatch: { view: "gpc", lengthScale: 0.85, gpcScale: 1.2 },
      bridgePages: [
        {
          id: "bridge-gpc",
          kicker: "Bridge: Non-Gaussian Likelihoods",
          title: "Gaussian Posterior Approximation Over Latent Logits",
          body: "Unlike regression, binary classification has no closed-form GP posterior because the logistic sigmoid multiplies a Gaussian prior over logits $f$. Newton iterations find the MAP mode $\\hat{f}$ where the log-posterior gradient vanishes. The Laplace approximation then fits $\\mathcal{N}(\\hat{f}, (K^{-1} + W)^{-1})$ using diagonal likelihood curvature $W_{ii} = \\pi_i(1 - \\pi_i)$. Averaging the sigmoid over this Gaussian yields **probit moderation**, softening extreme predictions whenever latent variance $\\sigma_*^2$ grows.",
          callout: "Notice how latent uncertainty moderates extreme probabilities toward 0.5 near domain boundaries.",
          presetPatch: { view: "gpc", lengthScale: 0.85, gpcScale: 1.0 }
        }
      ],
      whyExplanation: "Scaling up prior variance $s^2 K$ frees the MAP logit curve $\\hat{f}(x)$ to reach larger positive and negative amplitudes over the labeled clusters, tightening the transition slope across $p = 0.5$. Even so, dividing the latent predictive mean $\\mu_*$ by $\\sqrt{1 + \\pi \\sigma_*^2 / 8}$ automatically attenuates confidence in uncertain gaps and keeps probabilities strictly calibrated in $(0, 1)$.",
      takeaway: "Laplace GP classification approximates the latent posterior as Gaussian and moderates predictive probabilities by latent variance.",
      goal: {
        prompt: "Set Latent Signal Scale to 4.0 or higher.",
        check: (sim: LabM10Sim) => sim.view === "gpc" && sim.gpcScale >= 4.0
      },
      formalization: {
        label: "Laplace GP Predictive Probit Moderation",
        formula: "p(y_* = +1 \\mid X, y, x_*) \\approx \\sigma\\!\\left(\\frac{\\mu_*}{\\sqrt{1 + \\frac{\\pi}{8}\\sigma_*^2}}\\right)",
        citations: ["rasmussen2006gp", "bishop2006prml"]
      },
      microCheck: {
        question: "How does probit moderation affect GP classification probabilities when latent predictive variance is large?",
        options: [
          "It snaps probabilities discontinuously to 0 or 1",
          "It increases logit magnitude proportionally to standard deviation",
          "It forces all predictive probabilities to equal the training class prior",
          "It attenuates the logit by sqrt(1 + pi sigma_*^2 / 8), pulling probabilities toward 0.5"
        ],
        correctIndex: 3,
        hint: "Check the denominator of the moderated sigmoid argument when sigma_*^2 grows.",
        explanation: "Integrating a sigmoid against a Gaussian with variance sigma_*^2 scales down the effective slope by (1 + pi sigma_*^2 / 8)^{-1/2}, moderating overconfident predictions."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "KL Direction in VI vs. EP",
      question: "Which statement accurately contrasts Mean-Field Variational Inference and Expectation Propagation?",
      options: [
        "VI minimizes exclusive KL(q || p) yielding mode-seeking behavior, while EP minimizes inclusive KL(p || q) yielding mass-covering behavior",
        "VI minimizes inclusive KL(p || q) while EP minimizes exclusive KL(q || p)",
        "Both VI and EP minimize symmetric Jensen-Shannon divergence",
        "EP requires Monte Carlo sampling whereas VI uses only exact conjugates"
      ],
      correctIndex: 0,
      hint: "Recall which divergence penalizes q > 0 where p = 0 versus p > 0 where q = 0.",
      explanation: "Exclusive KL(q || p) forces q to zero wherever p is small (mode-seeking), whereas inclusive KL(p || q) forces q to cover all regions where p has mass (moment-matching)."
    },
    {
      id: "q2",
      title: "Mean-Field Variance Collapse",
      question: "For a standardized 2D Gaussian with correlation rho, what marginal variance does a factorized Mean-Field VI approximation learn?",
      options: [
        "1.0 regardless of correlation",
        "1 + rho^2",
        "1 - rho^2",
        "rho / 2"
      ],
      correctIndex: 2,
      hint: "Mean-field matches conditional precision Lambda_ii = 1 / (1 - rho^2).",
      explanation: "Minimizing KL(q || p) matches the inverse conditional precision of the target Gaussian, giving marginal variance 1 / Lambda_ii = 1 - rho^2."
    },
    {
      id: "q3",
      title: "Sparse GP Complexity",
      question: "Why does variational inducing-point GP approximation achieve O(N M^2) complexity instead of O(N^3)?",
      options: [
        "It discards the kernel matrix and trains a linear regression model",
        "It routes N training points through M inducing points via a rank-M Nystrom covariance Q_NN",
        "It assumes all N training observations are noiseless",
        "It runs Expectation Propagation separately on every single data point"
      ],
      correctIndex: 1,
      hint: "Look at the dimensions of K_NM (N x M) and K_MM (M x M).",
      explanation: "Factoring the covariance through M inducing pseudo-inputs turns the N x N matrix inversion into O(N M^2) projections plus an O(M^3) Cholesky solve."
    },
    {
      id: "q4",
      title: "Inducing Point Spread",
      question: "If M inducing points are tightly bunched around x = 0 while training data span [-3, 3], what fails in the sparse GP?",
      options: [
        "The exact GP curve oscillates uncontrollably",
        "The computational cost rises above O(N^3)",
        "The logistic likelihood becomes non-differentiable",
        "Predictions outside the inducing cluster revert toward the prior and miss boundary data"
      ],
      correctIndex: 3,
      hint: "Points far from all inducing locations have near-zero kernel similarity with Z.",
      explanation: "Without inducing points near the domain boundaries, cross-covariances K_*M vanish there, causing the sparse approximation to ignore outer observations."
    },
    {
      id: "q5",
      title: "Probit Moderation in GP Classification",
      question: "In Laplace binary GP classification, why do we divide the latent mean mu_* by sqrt(1 + pi sigma_*^2 / 8) inside the sigmoid?",
      options: [
        "To eliminate the need for Newton optimization of the mode f-hat",
        "To approximate the integral of the logistic sigmoid over the Gaussian latent posterior variance",
        "To enforce hard margin separation on non-separable points",
        "To convert binary labels {-1, +1} into continuous regression targets"
      ],
      correctIndex: 1,
      hint: "A plug-in sigmoid(mu_*) ignores predictive uncertainty sigma_*^2.",
      explanation: "Averaging a sigmoid over a Gaussian distribution of logits is well approximated by scaling the mean by (1 + pi sigma_*^2 / 8)^{-1/2}, softening uncertain predictions."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Asymmetric KL Divergences in VI and EP",
      category: "theory",
      markdown: "Building on the KL divergence asymmetry introduced in [Lab M.1](#lab=bayes-decision-kl-divergence) and the ELBO coordinate ascent of [Lab M.6](#lab=em-variational-inference-ppca), Mean-Field VI minimizes $D_{\\text{KL}}(q \\parallel p)$ over factorized densities $q(z) = \\prod_i q_i(z_i)$, yielding mode-seeking variance $1 - \\rho^2$. Expectation Propagation instead iteratively projects local site factors under $D_{\\text{KL}}(p \\parallel q)$ to match global moments.",
      formula: "q_j^*(z_j) \\propto \\exp\\!\\left(\\mathbb{E}_{q_{-j}}[\\ln p(x, z)]\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-2",
      title: "Variational Free Energy for Sparse Gaussian Processes",
      category: "architecture",
      markdown: "Unlike exact Cholesky GPs in [Lab M.4](#lab=kernels-svm-duality-ard-gp), Titsias (2009) treats inducing point locations $Z$ as variational parameters rather than extra model parameters, maximizing a rigorous lower bound on the exact log marginal likelihood that includes the trace residual penalty $\\operatorname{Tr}(K_{NN} - Q_{NN})$ to prevent overfitting.",
      formula: "\\mathcal{L}_{\\text{VFE}} = \\ln \\mathcal{N}(y \\mid 0, Q_{NN} + \\sigma^2 I) - \\frac{1}{2\\sigma^2} \\operatorname{Tr}(K_{NN} - Q_{NN})",
      citations: ["titsias2009variational", "rasmussen2006gp"]
    },
    {
      id: "dd-3",
      title: "Laplace Approximation and Probit Moderation in Classification",
      category: "systems",
      markdown: "Extending the Laplace logistic framework of [Lab M.3](#lab=bias-variance-evidence-laplace) to nonparametric kernels, Newton's method finds the mode $\\hat{f}$ using diagonal likelihood curvature $W_{ii} = \\pi_i (1 - \\pi_i)$, and the numerically stable matrix $B = I + W^{1/2} K W^{1/2}$ yields both the posterior covariance and marginal likelihood.",
      formula: "\\nabla \\Psi(f) = t - \\pi - K^{-1} f = 0, \\qquad B = I + W^{1/2} K W^{1/2}",
      citations: ["rasmussen2006gp", "bishop2006prml"]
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
