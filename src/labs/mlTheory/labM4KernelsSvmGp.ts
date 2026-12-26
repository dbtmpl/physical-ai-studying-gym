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
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeDualSvm,
  computeGpRegression,
  computeRvmArd,
  type KernelsSvmGpParams
} from "../../sim/mlTheoryCore";

export interface LabM4Sim {
  view: "svm" | "rvm" | "gp";
  kernelType: "linear" | "poly" | "rbf";
  C: number;
  ell: number;
  gpKernel: "rbf" | "matern52" | "periodic";
  signalVar: number;
  sigmaN: number;
  activeLayer: "score" | "margin" | "uncertainty" | "all";
  trainPoints: { x: number; y: number }[];
  _lastParams: {
    view: string;
    kernelType: string;
    C: number;
    ell: number;
    gpKernel: string;
    signalVar: number;
    sigmaN: number;
  };
}

const DEFAULT_PARAMS: LabParams = {
  view: "svm",
  kernelType: "rbf",
  C: 2.0,
  ell: 0.8,
  gpKernel: "rbf",
  signalVar: 1.0,
  sigmaN: 0.05,
  activeLayer: "all"
};

const DEFAULT_TRAIN_POINTS = [
  { x: -2.0, y: 0.9 },
  { x: -1.2, y: 0.1 },
  { x: -0.5, y: -0.4 },
  { x: 0.2, y: 0.2 },
  { x: 1.0, y: 0.8 },
  { x: 1.8, y: -0.5 }
];

function readView(raw: unknown): "svm" | "rvm" | "gp" {
  return raw === "rvm" || raw === "gp" ? raw : "svm";
}

function readSvmKernel(raw: unknown): "linear" | "poly" | "rbf" {
  return raw === "linear" || raw === "poly" ? raw : "rbf";
}

function readGpKernel(raw: unknown): "rbf" | "matern52" | "periodic" {
  return raw === "matern52" || raw === "periodic" ? raw : "rbf";
}

function syncSimFromParams(sim: LabM4Sim, params: LabParams): void {
  const nextView = readView(params.view ?? sim._lastParams.view);
  if (nextView !== sim._lastParams.view) {
    sim.view = nextView;
    sim._lastParams.view = nextView;
  }
  const nextK = readSvmKernel(params.kernelType ?? sim._lastParams.kernelType);
  if (nextK !== sim._lastParams.kernelType) {
    sim.kernelType = nextK;
    sim._lastParams.kernelType = nextK;
  }
  const nextC = clamp(Number(params.C ?? sim._lastParams.C), 0.2, 30.0);
  if (Math.abs(nextC - sim._lastParams.C) > 1e-9) {
    sim.C = nextC;
    sim._lastParams.C = nextC;
  }
  const nextEll = clamp(Number(params.ell ?? sim._lastParams.ell), 0.25, 2.5);
  if (Math.abs(nextEll - sim._lastParams.ell) > 1e-9) {
    sim.ell = nextEll;
    sim._lastParams.ell = nextEll;
  }
  const nextGpK = readGpKernel(params.gpKernel ?? sim._lastParams.gpKernel);
  if (nextGpK !== sim._lastParams.gpKernel) {
    sim.gpKernel = nextGpK;
    sim._lastParams.gpKernel = nextGpK;
  }
  const nextSv = clamp(Number(params.signalVar ?? sim._lastParams.signalVar), 0.2, 2.5);
  if (Math.abs(nextSv - sim._lastParams.signalVar) > 1e-9) {
    sim.signalVar = nextSv;
    sim._lastParams.signalVar = nextSv;
  }
  const nextSn = clamp(Number(params.sigmaN ?? sim._lastParams.sigmaN), 0.005, 0.5);
  if (Math.abs(nextSn - sim._lastParams.sigmaN) > 1e-9) {
    sim.sigmaN = nextSn;
    sim._lastParams.sigmaN = nextSn;
  }
}

function simToCoreParams(sim: LabM4Sim): KernelsSvmGpParams & { gpKernel: "rbf" | "matern52" | "periodic" } {
  return {
    kernelType: sim.kernelType,
    gpKernel: sim.gpKernel,
    C: clamp(sim.C, 0.2, 30.0),
    ell: clamp(sim.ell, 0.25, 2.5),
    sigmaN: clamp(sim.sigmaN, 0.005, 0.5),
    signalVar: clamp(sim.signalVar, 0.2, 2.5)
  };
}

function approxInnerSafe(box: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  let pad = 12;
  let headerH = 34;
  if (isCompactH) {
    const isUltra = box.h < 120;
    pad = isUltra ? 6 : 8;
    headerH = isUltra ? 19 : 22;
  } else if (isNarrowW) {
    pad = 10;
    headerH = 30;
  }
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

interface M4PanelGeom {
  leftPanel: SafeRect;
  rightPanel: SafeRect;
  svmBarPlot: { x: number; y: number; w: number; h: number };
  rvmTrack: { x: number; y: number; w: number };
  gpLeftPlot: { x: number; y: number; w: number; h: number };
}

function computeM4Geom(safe: SafeRect, leftOverride?: SafeRect, rightOverride?: SafeRect): M4PanelGeom {
  const panels = computeResponsiveTwoPanels(safe, true, true, {
    pad: 10,
    gap: 10,
    leftFrac: 0.52,
    topFrac: 0.52,
    minSideBySideW: 460
  });
  const leftPanel = leftOverride ?? approxInnerSafe(panels.left);
  const rightPanel = rightOverride ?? approxInnerSafe(panels.right);

  const svmBarPlot = {
    x: rightPanel.x + 34,
    y: rightPanel.y + 18,
    w: Math.max(40, rightPanel.w - 46),
    h: Math.max(30, rightPanel.h - 44)
  };

  const rvmPadX = clamp(leftPanel.w * 0.08, 14, 26);
  const rvmTrack = {
    x: leftPanel.x + rvmPadX,
    y: leftPanel.y + leftPanel.h - 14,
    w: Math.max(40, leftPanel.w - rvmPadX * 2)
  };

  const gpPillH = 26;
  const gpPadX = clamp(leftPanel.w * 0.05, 8, 18);
  const gpPadBot = 18;
  const gpLeftPlot = {
    x: leftPanel.x + gpPadX,
    y: leftPanel.y + gpPillH + 4,
    w: Math.max(40, leftPanel.w - gpPadX * 2),
    h: Math.max(30, leftPanel.h - gpPillH - gpPadBot - 4)
  };

  return { leftPanel, rightPanel, svmBarPlot, rvmTrack, gpLeftPlot };
}

function gpYToPx(yVal: number, plot: { y: number; h: number }): number {
  return plot.y + plot.h * 0.5 - (yVal / 2.2) * (plot.h * 0.45);
}

function gpPxToY(py: number, plot: { y: number; h: number }): number {
  return ((plot.y + plot.h * 0.5 - py) / (plot.h * 0.45)) * 2.2;
}

const LabM4Inspector: React.FC<LabInspectorProps<LabM4Sim>> = ({ params, setParam }) => {
  const view = readView(params.view ?? "svm");
  const kernelType = readSvmKernel(params.kernelType ?? "rbf");
  const gpKernel = readGpKernel(params.gpKernel ?? "rbf");
  const cVal = clamp(Number(params.C ?? 2.0), 0.2, 30.0);
  const ellVal = clamp(Number(params.ell ?? 0.8), 0.25, 2.5);
  const signalVarVal = clamp(Number(params.signalVar ?? 1.0), 0.2, 2.5);
  const sigmaNVal = clamp(Number(params.sigmaN ?? 0.05), 0.005, 0.5);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Simulation View Mode"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        ["svm", "rvm", "gp"].map((v) =>
          React.createElement(
            "button",
            {
              key: v,
              onClick: () => setParam("view", v),
              style: {
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: view === v ? PALETTE.blue : PALETTE.soft,
                color: view === v ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.toUpperCase()
          )
        )
      )
    ),
    view === "svm" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "SVM Parameters"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Kernel Type: ${kernelType}`),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            ["linear", "poly", "rbf"].map((k) =>
              React.createElement(
                "button",
                {
                  key: k,
                  onClick: () => setParam("kernelType", k),
                  style: {
                    padding: "4px 10px",
                    borderRadius: "4px",
                    fontSize: "11px",
                    cursor: "pointer",
                    background: kernelType === k ? PALETTE.orange : PALETTE.soft,
                    color: kernelType === k ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                k.toUpperCase()
              )
            )
          )
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Penalty C: ${cVal.toFixed(1)}`),
          React.createElement("input", {
            type: "range",
            min: 0.2,
            max: 30.0,
            step: 0.2,
            value: cVal,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("C", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    view === "rvm" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "RVM ARD Parameters"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Lengthscale: ${ellVal.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.25,
            max: 2.5,
            step: 0.05,
            value: ellVal,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("ell", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    view === "gp" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Gaussian Process Parameters"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `GP Kernel: ${gpKernel}`),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            [
              { value: "rbf", label: "RBF" },
              { value: "matern52", label: "Matérn" },
              { value: "periodic", label: "Periodic" }
            ].map((k) =>
              React.createElement(
                "button",
                {
                  key: k.value,
                  onClick: () => setParam("gpKernel", k.value),
                  style: {
                    padding: "4px 10px",
                    borderRadius: "4px",
                    fontSize: "11px",
                    cursor: "pointer",
                    background: gpKernel === k.value ? PALETTE.blue : PALETTE.soft,
                    color: gpKernel === k.value ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                k.label
              )
            )
          )
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Lengthscale: ${ellVal.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.25,
            max: 2.5,
            step: 0.05,
            value: ellVal,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("ell", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Signal Variance: ${signalVarVal.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.2,
            max: 2.5,
            step: 0.05,
            value: signalVarVal,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("signalVar", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Noise Std: ${sigmaNVal.toFixed(3)}`),
          React.createElement("input", {
            type: "range",
            min: 0.005,
            max: 0.5,
            step: 0.005,
            value: sigmaNVal,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sigmaN", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      )
  );
};

export const labM4KernelsSvmGp: LabDefinition<LabM4Sim> = {
  slug: "kernels-svm-duality-ard-gp",
  code: "M.4",
  pillarId: "ml_theory",
  title: "Kernels, Dual Soft-Margin SVM, RVM/ARD & Gaussian Processes",
  shortTitle: "SVMs, ARD & GPs",
  subtitle: "How the kernel trick bends decision boundaries, how KKT duality selects sparse support vectors, how ARD prunes redundant weights, and how Gaussian Processes place exact uncertainty tubes over functions.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "kernel-gp",
  controlsSummary: "Tune penalty C, kernel type, lengthscale, and Gaussian Process hyperparameters",
  landmarkPapers: ["bishop2006prml", "cortes1995svm", "tipping2001rvm", "rasmussen2006gp"],

  defaultParams: {
    ...DEFAULT_PARAMS
  },
  controls: [
    { kind: "segment", key: "view", label: "View", options: [{ value: "svm", label: "SVM" }, { value: "rvm", label: "RVM" }, { value: "gp", label: "GP" }] },
    { kind: "segment", key: "kernelType", label: "Kernel", options: [{ value: "linear", label: "Linear" }, { value: "poly", label: "Poly" }, { value: "rbf", label: "RBF" }], visibleWhen: (p: LabParams) => p.view === "svm" },
    { kind: "slider", key: "C", label: "Penalty C", min: 0.2, max: 30.0, step: 0.2, visibleWhen: (p: LabParams) => p.view === "svm" },
    { kind: "slider", key: "ell", label: "Lengthscale", min: 0.25, max: 2.5, step: 0.05 },
    { kind: "segment", key: "gpKernel", label: "GP Kernel", options: [{ value: "rbf", label: "RBF" }, { value: "matern52", label: "Matérn" }, { value: "periodic", label: "Periodic" }], visibleWhen: (p: LabParams) => p.view === "gp" },
    { kind: "slider", key: "signalVar", label: "Signal Var", min: 0.2, max: 2.5, step: 0.05, visibleWhen: (p: LabParams) => p.view === "gp" },
    { kind: "slider", key: "sigmaN", label: "Noise Sigma", min: 0.005, max: 0.5, step: 0.005, visibleWhen: (p: LabParams) => p.view === "gp" }
  ],
  presets: [
    {
      id: "preset-svm-rbf",
      label: "SVM RBF Margin",
      description: "Non-linear RBF classification margin",
      params: { view: "svm", kernelType: "rbf", C: 5.0 }
    },
    {
      id: "preset-rvm-ard",
      label: "RVM ARD Sparsity",
      description: "Automatic relevance determination sparse regression",
      params: { view: "rvm", ell: 1.0 }
    },
    {
      id: "preset-gp-cholesky",
      label: "GP Posterior Tube",
      description: "Exact Cholesky Gaussian Process regression",
      params: { view: "gp", gpKernel: "rbf", ell: 1.0 }
    }
  ],

  initSim: (params: LabParams): LabM4Sim => {
    const view = readView(params.view ?? "svm");
    const kernelType = readSvmKernel(params.kernelType ?? "rbf");
    const C = clamp(Number(params.C ?? 2.0), 0.2, 30.0);
    const ell = clamp(Number(params.ell ?? 0.8), 0.25, 2.5);
    const gpKernel = readGpKernel(params.gpKernel ?? "rbf");
    const signalVar = clamp(Number(params.signalVar ?? 1.0), 0.2, 2.5);
    const sigmaN = clamp(Number(params.sigmaN ?? 0.05), 0.005, 0.5);
    return {
      view,
      kernelType,
      C,
      ell,
      gpKernel,
      signalVar,
      sigmaN,
      activeLayer: "all",
      trainPoints: DEFAULT_TRAIN_POINTS.map((pt) => ({ ...pt })),
      _lastParams: { view, kernelType, C, ell, gpKernel, signalVar, sigmaN }
    };
  },

  stepSim: (sim: LabM4Sim, _dt: number, params: LabParams) => {
    syncSimFromParams(sim, params);
  },

  introPages: [
    {
      id: "intro-svm-street",
      kicker: "Widest Safe Street",
      title: "Widest Safe Street and Support Vectors",
      body: "Imagine teaching a warehouse robot to separate safe grasps from unstable ones in a cluttered bin. Many curves can split the classes, so a Support Vector Machine (SVM) carves out the widest empty **margin street**, with curbs at $f(x) = +1$ and $f(x) = -1$. On the left $21 \\times 21$ heatmap, blue dots are safe grasps, orange dots are unstable, and the dark strip traces the boundary $f(x) = 0$. On the right, each bar shows a **dual multiplier** (Lagrange weight) $\\alpha_i$ turning the boundary into a weighted vote over examples. Comfortable interior points get $\\alpha_i = 0$, so only circled **support vectors** ($\\alpha_i > 0$) hold up the street.",
      callout: "On the left, circled support vectors prop up the margin street ($f(x) = \\pm 1$); on the right, every non-support point has dual weight $\\alpha_i = 0$.",
      presetPatch: { view: "svm", C: 5.0 },
      visibleLayers: ["margin"],
      canvasStage: "svm-intro"
    },
    {
      id: "intro-kernel-trick",
      kicker: "Mercer Kernels",
      title: "Mercer Kernels and The Kernel Trick",
      body: "Real sensor clusters often curve, so a straight line fails in raw coordinates. Lifting inputs via a nonlinear map $\\phi(x)$ lets a flat boundary separate them, yet explicit high-dimensional coordinates can be prohibitively costly. Because the dual SVM only needs pairwise dot products $\\phi(x)^\\top \\phi(x')$, a **Mercer kernel** $k(x, x')$ (a symmetric, positive semi-definite similarity rule) computes that product directly: the **kernel trick**. For example, the Radial Basis Function (RBF) Gaussian bump $\\exp(-\\|x - x'\\|^2 / 2\\ell^2)$ bends boundaries smoothly; its **lengthscale** $\\ell$ sets reach, so smaller $\\ell$ yields tight local islands.",
      callout: "Mercer kernels evaluate high-dimensional dot products $\\phi(x)^\\top \\phi(x')$ directly, and smaller RBF lengthscale $\\ell$ sharpens local similarity islands.",
      presetPatch: { view: "svm", kernelType: "rbf", ell: 1.0 },
      visibleLayers: ["score"],
      canvasStage: "kernel-intro"
    },
    {
      id: "intro-kkt-duality",
      kicker: "Dual Multipliers",
      title: "KKT Duality and Dual Multipliers",
      body: "Noisy robot sensors often produce overlapping classes where zero-error separation is impossible or overfits outliers. A **soft-margin penalty** $C$ allows controlled margin errors while capping every dual weight inside $0 \\le \\alpha_i \\le C$, drawn as the dashed orange ceiling on the right. At the optimum, **Karush-Kuhn-Tucker (KKT) complementary slackness** sorts all $12$ samples into three buckets. Safe points far outside the street take $\\alpha_i = 0$ (gray bars). Margin support vectors right on the curb $f(x_i) = \\pm 1$ take $0 < \\alpha_i < C$ (dark rings, blue bars). Points inside the street or misclassified hit the ceiling $\\alpha_i = C$ (amber rings, orange bars).",
      callout: "KKT complementary slackness sorts every point into three buckets: safe ($\\alpha_i = 0$), on the curb ($0 < \\alpha_i < C$), or slack/bound ($\\alpha_i = C$).",
      presetPatch: { view: "svm", C: 2.0 },
      visibleLayers: ["margin"],
      canvasStage: "kkt-intro"
    },
    {
      id: "intro-rvm-ard",
      kicker: "Relevance Vectors",
      title: "Relevance Vector Machines and ARD Sparsity",
      body: "SVMs lack calibrated probabilities, and their support vector count often grows with dataset size. A **Relevance Vector Machine (RVM)** assigns each kernel bump (plus a bias term) an independent Gaussian prior **precision** $\\alpha_i = 1 / \\sigma_{w_i}^2$, reusing $\\alpha_i$ for prior tightness rather than an SVM dual weight. Maximizing Bayesian model evidence drives **Automatic Relevance Determination (ARD)**: redundant precisions shoot past $10^4$ toward infinity (orange bars), shrinking those weights to zero. Only a handful of blue **relevance vectors** survive on the left, producing a sparse curve with a calibrated $\\pm 2\\sigma$ uncertainty band.",
      callout: "ARD drives uninformative weight precisions past $10^4$ toward infinity, pruning redundant kernel bumps so only a few blue relevance vectors remain.",
      presetPatch: { view: "rvm", ell: 1.0 },
      visibleLayers: ["uncertainty"],
      canvasStage: "rvm-intro"
    },
    {
      id: "intro-gp-tube",
      kicker: "Cholesky GP",
      title: "Gaussian Processes and Uncertainty Tubes",
      body: "A **Gaussian Process (GP)** models functions directly: any $N$ evaluations share a covariance matrix $K_{ij} = k(x_i, x_j)$. Adding observation noise $\\sigma_n$ lets **Cholesky factorization** $K + \\sigma_n^2 I = L L^\\top$ act as a stable triangular square root instead of raw matrix inversion, at cubic $O(N^3)$ cost for $N$ points ([Lab M.3](#lab=bias-variance-evidence-laplace)). Conditioning gives the posterior mean and a $\\pm 2\\sigma$ **epistemic uncertainty** ribbon that pinches near data and swells in gaps. On the right, three correlated function draws show plausible curves inside that tube ([Lab 2.5](#lab=pareto-bayesian-opt-operators)).",
      callout: "Exact Cholesky factorization ($O(N^3)$ cost) avoids raw matrix inversion and outputs calibrated $\\pm 2\\sigma$ uncertainty tubes plus correlated sample paths.",
      presetPatch: { view: "gp", gpKernel: "rbf", ell: 1.0 },
      visibleLayers: ["uncertainty"],
      canvasStage: "gp-intro"
    }
  ],

  steps: [
    {
      id: "step-svm-duality",
      title: "Dual Soft-Margin SVM & KKT Support Vectors",
      body: "Start on the left $21 \\times 21$ heatmap showing two diagonally separated classes, with dark rings on curb support vectors ($f(x) = \\pm 1$) and amber rings on bound vectors hitting the ceiling. On the right **Dual Multipliers** chart, each gray bar has $\\alpha_i = 0$, blue bars sit strictly between $0$ and $C$, and orange bars saturate at the dashed penalty line $C$. Your goal is to penalize margin violations more strictly by raising penalty $C$ to at least $10.0$. Drag the orange handle right inside the bar chart or move the Penalty C slider, and watch the bound bars, dark rings, and street width adjust in real time.",
      tryPrompt: "Increase penalty parameter $C$ to $10.0$ or higher and watch the dual multiplier ceiling and support vectors respond.",
      whyExplanation: "Raising box limit $C$ tightens the soft-margin penalty on slack errors in the quadratic dual problem. Because fewer points are allowed to sit at the upper bound, the solver reassigns nonzero Lagrange weights to only the closest boundary examples, shrinking the separating margin gutter so the decision surface adheres tightly to the training clusters.",
      takeaway: "Support vector sparsity arises directly from KKT complementary slackness, restricting the classifier to critical boundary examples.",
      visibleControls: ["C", "kernelType"],
      focusHandles: ["m4-stage"],
      goal: {
        prompt: "Tune penalty parameter $C$ to a value $\\ge 10.0$.",
        check: (sim: LabM4Sim, params: LabParams) => Math.max(sim.C, Number(params.C ?? sim.C)) >= 10.0,
        progressText: (sim: LabM4Sim) => `C = ${sim.C.toFixed(1)}`
      },
      bridgePages: [
        {
          id: "bridge-svm-rbf",
          kicker: "Concept Bridge",
          title: "Transitioning to Kernel Similarity Bumps",
          body: "So far, you tuned how strictly the soft-margin penalty $C$ polices violations against the margin street. Linear dividers fail when safe and unsafe robot states wrap around each other in curved regions. Next, we swap inner products for a **Mercer kernel** so the same dual solver operates in a richer nonlinear space without listing high-dimensional coordinates explicitly. Specifically, the Radial Basis Function (RBF) places a smooth Gaussian similarity bump around every training point, letting local neighborhoods vote on the boundary shape. Adjusting its **lengthscale** $\\ell$ directly controls how wide each similarity bump reaches across the $21 \\times 21$ plane.",
          callout: "Mercer kernels replace explicit feature vectors with pairwise inner products."
        }
      ],
      formalization: {
        label: "Dual SVM Objective",
        formula: "L_D = \\sum_{n} \\alpha_n - \\frac{1}{2} \\sum_{n,m} \\alpha_n \\alpha_m t_n t_m k(x_n, x_m)",
        note: "Dual optimization problem subject to box constraints $0 \\le \\alpha_n \\le C$ and KKT complementary slackness.",
        citations: ["cortes1995svm", "bishop2006prml"]
      }
    },
    {
      id: "step-rbf-kernel",
      title: "Non-Linear RBF Kernels & Lengthscale",
      body: "Confirm the Kernel selector is set to RBF, then explore how the **lengthscale** $\\ell$ reshapes the left $21 \\times 21$ decision plane. A very short $\\ell$ concentrates each point's Gaussian bump into a sharp local peak, carving isolated decision islands around single samples and risking overfitting. A larger $\\ell$ widens every bump so neighboring points blend together into smoother, broader margin contours across the cluster gap. Slide Lengthscale up to at least $1.00$ and compare how many circled support vectors remain active as the boundary relaxes.",
      tryPrompt: "Use the RBF kernel and increase lengthscale $\\ell$ to at least $1.0$.",
      whyExplanation: "Increasing $\\ell$ flattens the exponential decay inside $k(x, x') = \\exp(-\\|x - x'\\|^2 / 2\\ell^2)$, coupling distant training coordinates smoothly across the plane. Localized probability pockets merge into one sweeping separation band, which trades away fine-grained memorization in favor of lower variance across unseen test queries.",
      takeaway: "Kernel lengthscale directly trades off smooth global decision boundaries against local fitting flexibility.",
      visibleControls: ["kernelType", "ell"],
      microCheck: {
        question: "What does decreasing kernel lengthscale $\\ell$ do to decision boundaries?",
        options: [
          "Creates localized islands around individual points",
          "Makes the decision boundary perfectly linear",
          "Drives all dual multipliers to zero",
          "Removes noise from the dataset"
        ],
        correctIndex: 0,
        hint: "Smaller lengthscale sharpens similarity peaks locally.",
        explanation: "Decreasing $\\ell$ concentrates kernel similarity around each point, forming localized decision islands."
      },
      goal: {
        prompt: "Select the RBF kernel and set lengthscale $\\ell \\ge 1.0$.",
        check: (sim: LabM4Sim, params: LabParams) =>
          readSvmKernel(params.kernelType ?? sim.kernelType) === "rbf" && Math.max(sim.ell, Number(params.ell ?? sim.ell)) >= 1.0,
        progressText: (sim: LabM4Sim) => `ell = ${sim.ell.toFixed(2)}`
      },
      bridgePages: [
        {
          id: "bridge-rbf-rvm",
          kicker: "Concept Bridge",
          title: "Pivoting from Geometric Margin to Probabilistic ARD",
          body: "With kernelized SVMs, you can bend decision boundaries into almost any curved shape using the RBF similarity bump. However, SVMs still carry two practical limits in physical AI: they output uncalibrated scores instead of true probabilities, and their active support vectors often grow linearly with dataset size. To address both limits, we pivot from quadratic margin optimization to a Bayesian model called the **Relevance Vector Machine (RVM)**. Instead of capping weights with a penalty $C$, the RVM places an individual Gaussian prior precision over every basis function and lets marginal likelihood prune irrelevant centers automatically.",
          callout: "ARD replaces box constraints with hierarchical Gaussian precisions."
        }
      ],
      formalization: {
        label: "RBF Kernel Definition",
        formula: "k(x, x') = \\exp\\left(-\\frac{\\|x - x'\\|^2}{2\\ell^2}\\right)",
        note: "Radial Basis Function kernel governing localized feature space inner products.",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-rvm-ard",
      title: "Relevance Vector Machine & Weight Pruning",
      body: "Switch the View selector to RVM to trade geometric margins for probabilistic regression over $15$ noisy sine observations. On the left panel, the solid blue line tracks the predictive mean, the shaded blue ribbon marks $\\pm 2\\sigma$ uncertainty, and circled blue dots mark surviving **relevance vectors** while muted gray dots were discarded. On the right **ARD Precisions** chart, bars above the dashed orange threshold have diverged past $10^4$, shutting off those redundant basis bumps without needing a penalty $C$. Switch to RVM and then slide Lengthscale to watch the active set count and pruned percentage update.",
      tryPrompt: "Switch to the RVM view and inspect how ARD prunes redundant basis functions.",
      whyExplanation: "Maximizing the Bayesian marginal likelihood naturally balances data fit against model complexity (the Occam factor). For redundant kernel centers, raising prior precision $\\alpha_i = 1 / \\sigma_{w_i}^2$ toward infinity shrinks their posterior weight variance to zero and increases evidence, yielding far sparser basis sets than comparable SVM fits.",
      takeaway: "Hierarchical Gaussian priors automatically eliminate redundant basis functions during marginal likelihood maximization.",
      visibleControls: ["view", "ell"],
      focusHandles: ["m4-stage"],
      goal: {
        prompt: "Switch the simulation view to RVM.",
        check: (sim: LabM4Sim, params: LabParams) => readView(params.view ?? sim.view) === "rvm",
        progressText: (sim: LabM4Sim) => `view = ${sim.view}`
      },
      bridgePages: [
        {
          id: "bridge-rvm-gp",
          kicker: "Concept Bridge",
          title: "Pivoting to Nonparametric Function-Space Priors",
          body: "The RVM gave us calibrated uncertainty and extreme sparsity by weighting a finite dictionary of kernel bumps centered on the training data. Yet a subtle flaw remains: predictive uncertainty can shrink unrealistically far outside the training cluster because only a few basis functions survive. **Gaussian Processes (GPs)** eliminate that limitation by placing a joint Gaussian prior directly over infinite-dimensional functions using a kernel covariance matrix $K_{ij} = k(x_i, x_j)$. You can even choose kernel smoothness: infinitely smooth **RBF**, twice-differentiable **Matérn** for rougher physical dynamics, or **Periodic** for repeating cycles.",
          callout: "GPs condition directly on function values across continuous space."
        }
      ],
      formalization: {
        label: "RVM Hierarchical Prior",
        formula: "p(t|w, \\sigma^2) = \\mathcal{N}(t | \\Phi w, \\sigma^2 I)",
        note: "RVM hierarchical prior structure yielding automatic relevance determination.",
        citations: ["tipping2001rvm"]
      }
    },
    {
      id: "step-gp-regression",
      title: "Gaussian Process Regression & Cholesky Posterior",
      body: "Switch the View selector to GP to see nonparametric function-space inference over six draggable observations. On the left **GP Posterior Tube** panel, the solid blue curve traces the exact mean and the shaded ribbon spans $\\pm 2\\sigma$ uncertainty, pinching near each dot and ballooning across wide gaps where data is missing. Try dragging any observation vertically, then toggle between RBF (smooth), Matérn (rougher physical bends), and Periodic (repeating cycles) kernels while tuning Noise Sigma $\\sigma_n$. On the right **Posterior Samples** panel, watch three correlated curves bend together whenever a data point moves.",
      tryPrompt: "Switch to the GP view and drag any observation point vertically or switch GP kernels.",
      whyExplanation: "Conditioning a multivariate Gaussian on observed targets removes epistemic ambiguity at each measured coordinate, collapsing predictive variance down to the observation noise floor while leaving unvisited regions governed by the prior variance. Solving $K + \\sigma_n^2 I = L L^\\top$ via Cholesky updates both the analytical mean and correlated sample draws in $O(N^3)$ time.",
      takeaway: "Exact Cholesky GP regression yields analytical posterior distributions with calibrated uncertainty bounds over function space.",
      visibleControls: ["view", "gpKernel", "ell", "sigmaN"],
      focusHandles: ["gp-pt-2"],
      goal: {
        prompt: "Switch the simulation view to GP.",
        check: (sim: LabM4Sim, params: LabParams) => readView(params.view ?? sim.view) === "gp",
        progressText: (sim: LabM4Sim) => `view = ${sim.view}`
      },
      bridgePages: [
        {
          id: "bridge-gp-conclusion",
          kicker: "Concept Bridge",
          title: "Conclusion & Foundation for Bayesian Optimization",
          body: "Across this lab, you followed one unifying thread: pairwise kernel similarity $k(x, x')$ powers sparse SVM margin classifiers, evidence-pruned RVMs, and full Bayesian Gaussian Process posteriors. Notice how the $\\pm 2\\sigma$ epistemic uncertainty tube tells a robot not just what it predicts, but exactly where its knowledge runs thin. In physical AI, that variance drives sample-efficient exploration: choosing the next experiment or robot grasp where uncertainty and predicted reward combine best. You are now ready to plug GP surrogate tubes directly into acquisition functions for Bayesian Optimization in [Lab 2.5](#lab=pareto-bayesian-opt-operators).",
          callout: "Uncertainty tubes drive acquisition functions in active search."
        }
      ],
      formalization: {
        label: "GP Predictive Posterior",
        formula: "f_* | X, y, X_* \\sim \\mathcal{N}(K_* K_y^{-1} y, K_{**} - K_* K_y^{-1} K_*^T)",
        note: "Exact GP predictive posterior mean and covariance computed via Cholesky decomposition.",
        citations: ["rasmussen2006gp"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Support Vector Definition",
      question: "What defines support vectors in a soft-margin dual SVM?",
      options: [
        "Points lying strictly inside the safe region with zero dual multiplier",
        "Points with positive dual multipliers lying on or violating the margin",
        "Points located infinitely far from the separating hyperplane",
        "Points whose labels are randomly flipped during training"
      ],
      correctIndex: 1,
      hint: "KKT conditions dictate that only margin and slack points have non-zero multipliers.",
      explanation: "Support vectors are precisely the training points with non-zero Lagrange multipliers, governing the optimal hyperplane."
    },
    {
      id: "q2",
      title: "Kernel Trick Mechanics",
      question: "What is the primary role of Mercer kernels in kernelized learning?",
      options: [
        "Implicitly evaluating inner products in high-dimensional feature spaces without coordinate expansion",
        "Explicitly computing high-dimensional coordinate vectors for every sample",
        "Accelerating matrix inversions by setting off-diagonal elements to zero",
        "Converting discrete labels into continuous regression targets"
      ],
      correctIndex: 0,
      hint: "Think about the kernel trick avoiding explicit high-dimensional feature mapping.",
      explanation: "Mercer kernels compute similarity in reproducing kernel Hilbert spaces implicitly, bypassing costly explicit feature transformations."
    },
    {
      id: "q3",
      title: "ARD Weight Pruning",
      question: "How does Automatic Relevance Determination (ARD) achieve sparsity in RVMs?",
      options: [
        "By setting all basis weights equal to 1.0",
        "By randomly dropping 50% of training data",
        "By driving precision parameters of redundant basis functions to infinity, nullifying their weights",
        "By clipping output values between -1 and +1"
      ],
      correctIndex: 2,
      hint: "Examine how infinite precision affects posterior weight variance.",
      explanation: "In RVMs with ARD priors, marginal likelihood maximization drives most weight precisions to infinity, pruning redundant basis functions."
    },
    {
      id: "q4",
      title: "GP Uncertainty Collapse",
      question: "Why does the uncertainty tube in Gaussian Process regression collapse near data points?",
      options: [
        "Because noise variance is added to diagonal elements",
        "Because the kernel function becomes zero everywhere",
        "Because Cholesky decomposition forces all off-diagonal covariances to zero",
        "Because conditioning on observed targets reduces epistemic uncertainty to observation noise levels"
      ],
      correctIndex: 3,
      hint: "Conditioning on observations resolves function value ambiguity at training locations.",
      explanation: "Conditioning a multivariate Gaussian on observed data eliminates function variance at those exact locations, leaving only observational noise."
    },
    {
      id: "q5",
      title: "Cholesky Complexity",
      question: "What is the primary computational bottleneck of exact Gaussian Process regression for $N$ training points?",
      options: [
        "Cubic cost of Cholesky factorization of the $N \\times N$ covariance matrix",
        "Linear storage for model weights",
        "Quadratic training data loading time",
        "Exponential combinatorial search over feature subsets"
      ],
      correctIndex: 0,
      hint: "Look at matrix factorization cost for $N \\times N$ covariance matrices.",
      explanation: "Exact GP training requires Cholesky decomposition of an $N \\times N$ covariance matrix, scaling as cubic time complexity."
    }
  ],

  diveDeeper: [
    {
      id: "dd-mercer-kkt",
      title: "Mercer's Theorem & Dual KKT Derivation",
      category: "theory",
      markdown: "Mercer's theorem guarantees that any continuous, symmetric, positive semi-definite kernel function expands as an inner product in a Hilbert space. Formulating the primal soft-margin SVM Lagrangian with slack variables and dual multipliers $\\alpha_n$ yields KKT complementary slackness conditions that explain why support vector sparsity emerges naturally.",
      formula: "k(x, x') = \\sum_i \\phi_i(x) \\phi_i(x')",
      citations: ["cortes1995svm", "bishop2006prml"]
    },
    {
      id: "dd-rvm-vs-svm",
      title: "Why RVMs Achieve Sparser Solutions than SVMs",
      category: "theory",
      markdown: "While SVM support vector counts typically scale linearly with dataset size $N$, RVMs assign independent zero-mean Gaussian priors over each weight governed by individual precision hyperparameters $\\alpha_i$. Maximizing the marginal likelihood drives most precisions $\\alpha_i$ toward infinity, pruning redundant basis functions entirely.",
      formula: "p(w|\\alpha) = \\prod_i \\mathcal{N}(0, \\alpha_i^{-1})",
      citations: ["tipping2001rvm", "bishop2006prml"]
    },
    {
      id: "dd-gp-cholesky",
      title: "GP Cholesky Cost, Kernel Smoothness & Differentiability",
      category: "systems",
      markdown: "Exact GP regression solves linear systems via Cholesky decomposition $LL^T = K + \\sigma_n^2 I$, requiring $O(N^3)$ compute and $O(N^2)$ memory. Kernel choice directly controls sample path smoothness: the RBF kernel produces infinitely differentiable paths, whereas Matérn-$5/2$ kernels yield twice mean-square differentiable paths.",
      formula: "L L^T = K + \\sigma_n^2 I",
      citations: ["rasmussen2006gp"]
    }
  ],

  getHud: (sim: LabM4Sim, params: LabParams): HudMetric[] => {
    syncSimFromParams(sim, params);
    const p = simToCoreParams(sim);
    if (sim.view === "svm") {
      const svmRes = computeDualSvm(p);
      return [
        { label: "Active View", value: "SVM Dual", tone: "blue" },
        { label: "Kernel", value: sim.kernelType.toUpperCase(), tone: "purple" },
        { label: "Penalty C", value: sim.C.toFixed(1), tone: "orange" },
        { label: "Support Vecs", value: `${svmRes.supportVectorIndices.length}`, tone: "green" },
        { label: "Margin", value: svmRes.marginWidth.toFixed(2), tone: "ink" }
      ];
    } else if (sim.view === "rvm") {
      const rvmRes = computeRvmArd(p);
      return [
        { label: "Active View", value: "RVM ARD", tone: "blue" },
        { label: "Lengthscale", value: sim.ell.toFixed(2), tone: "purple" },
        { label: "Relevance", value: `${rvmRes.activeMask.filter(Boolean).length}`, tone: "green" },
        { label: "Pruned %", value: `${(rvmRes.prunedFraction * 100).toFixed(0)}%`, tone: "orange" },
        { label: "LML Status", value: "Optimal", tone: "ink" }
      ];
    } else {
      const gpRes = computeGpRegression({ ...p, kernelType: sim.gpKernel, trainPoints: sim.trainPoints });
      const gpLabel = sim.gpKernel === "matern52" ? "Matérn" : sim.gpKernel === "periodic" ? "Periodic" : "RBF";
      return [
        { label: "Active View", value: "GP Cholesky", tone: "blue" },
        { label: "GP Kernel", value: gpLabel, tone: "purple" },
        { label: "Train Pts", value: `${sim.trainPoints.length}`, tone: "ink" },
        { label: "Signal Var", value: sim.signalVar.toFixed(2), tone: "orange" },
        { label: "LML Score", value: gpRes.logMarginalLikelihood.toFixed(1), tone: "green" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM4Sim>) => {
    syncSimFromParams(state.sim, state.params);
    const sim = state.sim;
    const p = simToCoreParams(sim);
    const view = sim.view;

    const panels = computeResponsiveTwoPanels(safe, true, true, {
      pad: 10,
      gap: 10,
      leftFrac: 0.52,
      topFrac: 0.52,
      minSideBySideW: 460
    });
    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      view === "svm" ? "Dual SVM Margin" : view === "rvm" ? "RVM Mean & Bounds" : "GP Posterior Tube",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      view === "svm" ? "Dual Multipliers" : view === "rvm" ? "ARD Precisions" : "Posterior Samples",
      undefined,
      PALETTE.purple
    );

    const geom = computeM4Geom(safe, left, right);

    if (view === "svm") {
      const svmRes = computeDualSvm(p);

      // Left Panel: Smooth 21x21 kernel heatmap + margin gutter + support vectors
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const pillH = 26;
      drawPillRow(
        ctx,
        [
          { text: `Kernel: ${sim.kernelType.toUpperCase()}` },
          { text: `C: ${sim.C.toFixed(1)}` },
          { text: `Margin: ${svmRes.marginWidth.toFixed(2)}` }
        ],
        left.x + 4,
        left.y + (left.h < 120 ? 2 : 11),
        Math.max(60, left.w - 8),
        { align: "left" }
      );

      const padX = clamp(left.w * 0.05, 8, 16);
      const padBot = 18;
      const plotL = {
        x: left.x + padX,
        y: left.y + pillH + 2,
        w: Math.max(40, left.w - padX * 2),
        h: Math.max(30, left.h - pillH - padBot - 2)
      };

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotL.x, plotL.y, plotL.w, plotL.h);
      ctx.clip();

      const gridRes = 21;
      const cellW = plotL.w / gridRes;
      const cellH = plotL.h / gridRes;
      for (let gx = 0; gx < gridRes; gx++) {
        for (let gy = 0; gy < gridRes; gy++) {
          // decisionGrid is ordered outer i (x) then inner j (y) from -2.5 to +2.5
          const gridIdx = gx * gridRes + gy;
          const score = svmRes.decisionGrid[gridIdx]?.score ?? 0;
          const cx = plotL.x + gx * cellW;
          const cy = plotL.y + plotL.h - (gy + 1) * cellH;

          const prob = 0.5 + 0.5 * Math.tanh(score * 0.9);
          const r = Math.round(235 * (1 - prob) + 42 * prob);
          const g = Math.round(115 * (1 - prob) + 125 * prob);
          const b = Math.round(58 * (1 - prob) + 214 * prob);
          const inMargin = Math.abs(score) <= 1.0;
          const onBoundary = Math.abs(score) <= 0.16;
          const alphaCell = onBoundary ? 0.52 : inMargin ? 0.14 + 0.14 * Math.abs(score) : 0.24 + 0.22 * Math.abs(prob - 0.5) * 2;

          ctx.fillStyle = onBoundary ? "rgba(15, 23, 42, 0.24)" : `rgba(${r}, ${g}, ${b}, ${alphaCell.toFixed(3)})`;
          ctx.fillRect(cx, cy, cellW + 0.6, cellH + 0.6);

          if (Math.abs(Math.abs(score) - 1.0) <= 0.14) {
            ctx.strokeStyle = "rgba(15, 23, 42, 0.16)";
            ctx.lineWidth = 0.8;
            ctx.strokeRect(cx + 0.5, cy + 0.5, cellW - 1, cellH - 1);
          }
        }
      }

      // Subtle axes through origin
      const zeroX = plotL.x + plotL.w * 0.5;
      const zeroY = plotL.y + plotL.h * 0.5;
      ctx.strokeStyle = "rgba(15, 23, 42, 0.14)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(plotL.x, zeroY);
      ctx.lineTo(plotL.x + plotL.w, zeroY);
      ctx.moveTo(zeroX, plotL.y);
      ctx.lineTo(zeroX, plotL.y + plotL.h);
      ctx.stroke();
      ctx.setLineDash([]);

      // Training points & SV rings
      svmRes.dataset.forEach((pt, i) => {
        const px = plotL.x + ((pt.x[0] + 2.5) / 5) * plotL.w;
        const py = plotL.y + (1 - (pt.x[1] + 2.5) / 5) * plotL.h;
        const isSupport = svmRes.supportVectorIndices.includes(i);
        const isMarginSv = svmRes.marginSupportIndices.includes(i);
        const isBound = isSupport && !isMarginSv;

        ctx.fillStyle = pt.y > 0 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, isSupport ? 6.2 : 4.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        if (isSupport) {
          ctx.strokeStyle = isBound ? PALETTE.amber : PALETTE.ink;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, 9.5, 0, 2 * Math.PI);
          ctx.stroke();
        }
      });

      ctx.restore(); // unclip plotL
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotL.x, plotL.y, plotL.w, plotL.h);

      // Compact bottom legend inside left panel
      ctx.font = "600 9px Inter, ui-sans-serif, system-ui, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText("Dark ring: Margin SV  |  Amber ring: Bound SV", plotL.x + 2, left.y + left.h - 5);
      ctx.restore(); // unclip left

      // Right Panel: Dual Multipliers bar chart with y-axis ticks, 0..C bound line, sample index labels, and C drag handle
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const plotR = geom.svmBarPlot;
      const cMax = Math.max(0.2, sim.C);

      // Gridlines & Y-axis ticks (0, C/2, C)
      ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const ticks = [0, 0.5, 1.0];
      ticks.forEach((frac) => {
        const ty = plotR.y + plotR.h - frac * plotR.h;
        const val = frac * cMax;
        ctx.strokeStyle = frac === 1.0 ? PALETTE.orange : PALETTE.line;
        ctx.lineWidth = frac === 1.0 ? 1.5 : 1;
        if (frac === 1.0) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(plotR.x, ty);
        ctx.lineTo(plotR.x + plotR.w, ty);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = frac === 1.0 ? PALETTE.orange : PALETTE.sub;
        ctx.fillText(val.toFixed(1), plotR.x - 5, ty);
      });

      // C bound label
      ctx.fillStyle = PALETTE.orange;
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`Box Bound C = ${cMax.toFixed(1)}`, plotR.x + 4, Math.max(right.y + 8, plotR.y - 9));

      // Bars
      const nBars = svmRes.dataset.length;
      const slotW = plotR.w / Math.max(1, nBars);
      const barW = Math.max(4, slotW - 4);
      const showEveryOther = slotW < 18;

      svmRes.dataset.forEach((_, i) => {
        const aVal = svmRes.alphas[i] ?? 0;
        const normH = clamp(aVal / cMax, 0, 1);
        const barH = normH * plotR.h;
        const bx = plotR.x + i * slotW + (slotW - barW) * 0.5;
        const by = plotR.y + plotR.h - barH;
        const isSv = svmRes.supportVectorIndices.includes(i);
        const isMarginSv = svmRes.marginSupportIndices.includes(i);

        ctx.fillStyle = !isSv ? PALETTE.mute : isMarginSv ? PALETTE.blue : PALETTE.orange;
        ctx.fillRect(bx, by, barW, Math.max(1.5, barH));

        if (!showEveryOther || i % 2 === 0) {
          ctx.fillStyle = isSv ? PALETTE.ink : PALETTE.sub;
          ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(`${i + 1}`, bx + barW * 0.5, plotR.y + plotR.h + 5);
        }
      });

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "600 9px Inter, ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("Sample Index i", plotR.x + plotR.w * 0.5, plotR.y + plotR.h + 16);

      // Interactive C handle positioned cleanly inside the bar plot area
      const tC = clamp((sim.C - 0.2) / 29.8, 0, 1);
      const handleX = plotR.x + tC * plotR.w;
      const handleY = plotR.y + plotR.h * 0.62;
      drawDragHandle(
        ctx,
        {
          id: "m4-stage",
          x: handleX,
          y: handleY,
          radius: right.h < 90 ? 8 : 10,
          label: `Penalty C=${sim.C.toFixed(1)}`
        },
        {
          accent: isHandleFocused(state, "m4-stage") ? PALETTE.amber : PALETTE.orange,
          hovered: state.hoveredHandle === "m4-stage",
          active: state.activeHandle === "m4-stage",
          labelOffsetY: plotR.h < 60 ? -16 : undefined,
          bounds: plotR
        }
      );

      ctx.restore();
    } else if (view === "rvm") {
      const rvmRes = computeRvmArd(p);

      // Left Panel: RVM fit + uncertainty band + relevance vectors + ell drag handle
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const pillH = 26;
      drawPillRow(
        ctx,
        [
          { text: `Lengthscale: ${sim.ell.toFixed(2)}` },
          { text: `Relevance: ${rvmRes.activeMask.filter(Boolean).length}` },
          { text: `Pruned: ${(rvmRes.prunedFraction * 100).toFixed(0)}%` }
        ],
        left.x + 4,
        left.y + (left.h < 120 ? 2 : 11),
        Math.max(60, left.w - 8),
        { align: "left" }
      );

      const padX = clamp(left.w * 0.05, 8, 16);
      const trackReserve = 28;
      const plotL = {
        x: left.x + padX,
        y: left.y + pillH + 2,
        w: Math.max(40, left.w - padX * 2),
        h: Math.max(30, left.h - pillH - trackReserve - 4)
      };

      const yToPx = (val: number) => plotL.y + plotL.h * 0.5 - (val / 1.8) * (plotL.h * 0.45);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotL.x, plotL.y, plotL.w, plotL.h);
      ctx.clip();

      // Grid
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotL.x, yToPx(0));
      ctx.lineTo(plotL.x + plotL.w, yToPx(0));
      ctx.stroke();

      // +- 2 sigma band
      ctx.fillStyle = "rgba(42, 120, 214, 0.14)";
      ctx.beginPath();
      const upperBand = rvmRes.predictiveMean.map((m, i) => m + 2 * (rvmRes.predictiveStd[i] ?? 0.1));
      const lowerBand = rvmRes.predictiveMean.map((m, i) => m - 2 * (rvmRes.predictiveStd[i] ?? 0.1));

      upperBand.forEach((ub, i) => {
        const x = plotL.x + (i / Math.max(1, upperBand.length - 1)) * plotL.w;
        const y = yToPx(ub);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = lowerBand.length - 1; i >= 0; i--) {
        const lb = lowerBand[i];
        const x = plotL.x + (i / Math.max(1, lowerBand.length - 1)) * plotL.w;
        const y = yToPx(lb);
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();

      // Predictive mean
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      rvmRes.predictiveMean.forEach((m, i) => {
        const x = plotL.x + (i / Math.max(1, rvmRes.predictiveMean.length - 1)) * plotL.w;
        const y = yToPx(m);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Training points & relevance vectors
      rvmRes.xTrain.forEach((xt, j) => {
        const tt = rvmRes.tTrain[j];
        const isActive = Boolean(rvmRes.activeMask[j + 1]);
        const rx = plotL.x + ((xt + 1) / 2) * plotL.w;
        const ry = yToPx(tt);

        ctx.fillStyle = isActive ? PALETTE.blue : PALETTE.mute;
        ctx.beginPath();
        ctx.arc(rx, ry, isActive ? 5.5 : 3.5, 0, 2 * Math.PI);
        ctx.fill();

        if (isActive) {
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(rx, ry, 8.5, 0, 2 * Math.PI);
          ctx.stroke();
        }
      });

      ctx.restore(); // unclip plotL

      // Lengthscale drag track & handle
      const tr = geom.rvmTrack;
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(tr.x, tr.y);
      ctx.lineTo(tr.x + tr.w, tr.y);
      ctx.stroke();

      const tEll = clamp((sim.ell - 0.25) / 2.25, 0, 1);
      const hx = tr.x + tEll * tr.w;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(tr.x, tr.y);
      ctx.lineTo(hx, tr.y);
      ctx.stroke();
      ctx.lineCap = "butt";

      drawDragHandle(
        ctx,
        { id: "m4-stage", x: hx, y: tr.y, radius: 10 },
        {
          accent: isHandleFocused(state, "m4-stage") ? PALETTE.amber : PALETTE.blue,
          hovered: state.hoveredHandle === "m4-stage",
          active: state.activeHandle === "m4-stage"
        }
      );

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`ℓ=${sim.ell.toFixed(2)}`, tr.x + tr.w, tr.y - 11);

      ctx.restore(); // unclip left

      // Right Panel: ARD Precisions bar chart
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const plotR = {
        x: right.x + 28,
        y: right.y + 18,
        w: Math.max(40, right.w - 40),
        h: Math.max(30, right.h - 42)
      };

      // Pruned threshold line (10^4)
      const threshY = plotR.y + plotR.h * 0.22;
      const threshH = plotR.y + plotR.h - threshY;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(plotR.x, threshY);
      ctx.lineTo(plotR.x + plotR.w, threshY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.orange;
      ctx.font = "600 9px Inter, ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Pruned (αᵢ > 10⁴)", plotR.x + 2, Math.max(right.y + 9, threshY - 5));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotR.x, plotR.y + plotR.h);
      ctx.lineTo(plotR.x + plotR.w, plotR.y + plotR.h);
      ctx.stroke();

      // Compact log10 y-axis ticks across [-2, 4]
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const rvmTicks =
        threshH * 0.5 < 18
          ? [
              { y: plotR.y + plotR.h, label: "10⁻²" },
              { y: threshY, label: "10⁴" }
            ]
          : [
              { y: plotR.y + plotR.h, label: "10⁻²" },
              { y: plotR.y + plotR.h - threshH * 0.5, label: "10¹" },
              { y: threshY, label: "10⁴" }
            ];
      for (const tk of rvmTicks) {
        ctx.fillText(tk.label, plotR.x - 4, tk.y);
      }

      const nAlpha = rvmRes.finalAlphas.length;
      const rSlotW = plotR.w / Math.max(1, nAlpha);
      const rBarW = Math.max(4, rSlotW - 4);
      const skipLabels = rSlotW < 18;

      rvmRes.finalAlphas.forEach((prec, i) => {
        const isPruned = prec > 1e4;
        const logT = clamp((Math.log10(Math.max(1e-2, prec)) + 2) / 6, 0, 1);
        const barH = isPruned ? plotR.h * 0.9 : Math.max(2, logT * threshH);
        const bx = plotR.x + i * rSlotW + (rSlotW - rBarW) * 0.5;
        const by = plotR.y + plotR.h - barH;

        ctx.fillStyle = isPruned ? PALETTE.orange : PALETTE.blue;
        ctx.fillRect(bx, by, rBarW, barH);

        if (!skipLabels || i % 2 === 0) {
          ctx.fillStyle = isPruned ? PALETTE.sub : PALETTE.ink;
          ctx.font = "500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.textAlign = "center";
          ctx.fillText(i === 0 ? "b" : `${i}`, bx + rBarW * 0.5, plotR.y + plotR.h + 12);
        }
      });

      ctx.restore();
    } else {
      const gpRes = computeGpRegression({ ...p, kernelType: sim.gpKernel, trainPoints: sim.trainPoints });
      const gpLabel = sim.gpKernel === "matern52" ? "Matérn" : sim.gpKernel === "periodic" ? "Periodic" : "RBF";

      // Left Panel: GP Posterior Mean & ±2σ Uncertainty Tube
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      drawPillRow(
        ctx,
        [
          { text: `Kernel: ${gpLabel}` },
          { text: `Lengthscale: ${sim.ell.toFixed(2)}` },
          { text: `Noise σ: ${sim.sigmaN.toFixed(3)}` }
        ],
        left.x + 4,
        left.y + (left.h < 120 ? 2 : 11),
        Math.max(60, left.w - 8),
        { align: "left" }
      );

      const plotL = geom.gpLeftPlot;

      // Grid & zero axis
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const gx = plotL.x + (i / 4) * plotL.w;
        ctx.beginPath();
        ctx.moveTo(gx, plotL.y);
        ctx.lineTo(gx, plotL.y + plotL.h);
        ctx.stroke();

        const xTick = (-3 + i * 1.5).toFixed(i % 2 === 0 ? 0 : 1);
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.fillText(xTick, gx, plotL.y + plotL.h + 12);
      }
      ctx.beginPath();
      ctx.moveTo(plotL.x, gpYToPx(0, plotL));
      ctx.lineTo(plotL.x + plotL.w, gpYToPx(0, plotL));
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotL.x, plotL.y, plotL.w, plotL.h);
      ctx.clip();

      const upper = gpRes.posteriorMean.map((m, i) => m + 2 * (gpRes.posteriorStd[i] ?? 0.1));
      const lower = gpRes.posteriorMean.map((m, i) => m - 2 * (gpRes.posteriorStd[i] ?? 0.1));

      ctx.fillStyle = "rgba(42, 120, 214, 0.16)";
      ctx.beginPath();
      upper.forEach((ub, i) => {
        const x = plotL.x + ((gpRes.grid[i] + 3) / 6) * plotL.w;
        const y = gpYToPx(ub, plotL);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = lower.length - 1; i >= 0; i--) {
        const lb = lower[i];
        const x = plotL.x + ((gpRes.grid[i] + 3) / 6) * plotL.w;
        const y = gpYToPx(lb, plotL);
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      gpRes.posteriorMean.forEach((m, i) => {
        const x = plotL.x + ((gpRes.grid[i] + 3) / 6) * plotL.w;
        const y = gpYToPx(m, plotL);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      sim.trainPoints.forEach((pt, i) => {
        const hx = plotL.x + ((pt.x + 3) / 6) * plotL.w;
        const hy = gpYToPx(pt.y, plotL);
        const focused = isHandleFocused(state, `gp-pt-${i}`);

        drawDragHandle(
          ctx,
          { id: `gp-pt-${i}`, x: hx, y: hy, radius: 10 },
          {
            accent: focused ? PALETTE.amber : PALETTE.blue,
            hovered: state.hoveredHandle === `gp-pt-${i}`,
            active: state.activeHandle === `gp-pt-${i}`
          }
        );
      });

      ctx.restore(); // unclip plotL
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotL.x, plotL.y, plotL.w, plotL.h);
      ctx.restore(); // unclip left

      // Right Panel: 3 smooth correlated GP posterior sample curves
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const sampleColors = [PALETTE.blue, PALETTE.orange, PALETTE.green];
      drawPillRow(
        ctx,
        [
          { text: "Sample 1", color: PALETTE.blue },
          { text: "Sample 2", color: PALETTE.orange },
          { text: "Sample 3", color: PALETTE.green }
        ],
        right.x + 4,
        right.y + (right.h < 120 ? 2 : 11),
        Math.max(60, right.w - 8),
        { align: "left" }
      );

      const rPadX = clamp(right.w * 0.05, 8, 16);
      const plotR = {
        x: right.x + rPadX,
        y: right.y + 28,
        w: Math.max(40, right.w - rPadX * 2),
        h: Math.max(30, right.h - 38)
      };

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotR.x, gpYToPx(0, plotR));
      ctx.lineTo(plotR.x + plotR.w, gpYToPx(0, plotR));
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotR.x, plotR.y, plotR.w, plotR.h);
      ctx.clip();

      gpRes.samples.forEach((samplePath, sIdx) => {
        ctx.strokeStyle = sampleColors[sIdx % sampleColors.length];
        ctx.lineWidth = 2;
        ctx.beginPath();
        samplePath.forEach((val, i) => {
          const x = plotR.x + (i / Math.max(1, samplePath.length - 1)) * plotR.w;
          const y = gpYToPx(val, plotR);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });

      ctx.restore(); // unclip plotR
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotR.x, plotR.y, plotR.w, plotR.h);
      ctx.restore(); // unclip right
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM4Sim>): DragHandle[] => {
    syncSimFromParams(state.sim, state.params);
    const sim = state.sim;
    const geom = computeM4Geom(safe);
    const handles: DragHandle[] = [];

    if (sim.view === "gp") {
      sim.trainPoints.forEach((pt, i) => {
        const hx = geom.gpLeftPlot.x + ((pt.x + 3) / 6) * geom.gpLeftPlot.w;
        const hy = gpYToPx(pt.y, geom.gpLeftPlot);
        handles.push({
          id: `gp-pt-${i}`,
          x: hx,
          y: hy,
          radius: 11,
          label: `Point ${i + 1}`
        });
      });
    } else if (sim.view === "svm") {
      const tC = clamp((sim.C - 0.2) / 29.8, 0, 1);
      handles.push({
        id: "m4-stage",
        x: geom.svmBarPlot.x + tC * geom.svmBarPlot.w,
        y: geom.svmBarPlot.y + geom.svmBarPlot.h * 0.62,
        radius: geom.rightPanel.h < 90 ? 8 : 12,
        label: `Penalty C=${sim.C.toFixed(1)}`
      });
    } else {
      const tEll = clamp((sim.ell - 0.25) / 2.25, 0, 1);
      handles.push({
        id: "m4-stage",
        x: geom.rvmTrack.x + tEll * geom.rvmTrack.w,
        y: geom.rvmTrack.y,
        radius: 12,
        label: `Lengthscale ${sim.ell.toFixed(2)}`
      });
    }
    return handles;
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM4Sim) {
    const geom = computeM4Geom(ctx.safe);

    if (handleId.startsWith("gp-pt-")) {
      const idx = parseInt(handleId.replace("gp-pt-", ""), 10);
      if (isNaN(idx) || idx < 0 || idx >= sim.trainPoints.length) return;
      const newY = clamp(gpPxToY(ctx.y, geom.gpLeftPlot), -1.4, 1.4);
      sim.trainPoints[idx] = { ...sim.trainPoints[idx], y: newY };
      return;
    }

    if (handleId !== "m4-stage") return;

    if (sim.view === "svm") {
      const tC = clamp((ctx.x - geom.svmBarPlot.x) / Math.max(1, geom.svmBarPlot.w), 0, 1);
      const nextC = clamp(Math.round((0.2 + tC * 29.8) * 5) / 5, 0.2, 30.0);
      sim.C = nextC;
      ctx.setParam?.("C", nextC);
    } else if (sim.view === "rvm") {
      const tEll = clamp((ctx.x - geom.rvmTrack.x) / Math.max(1, geom.rvmTrack.w), 0, 1);
      const nextEll = clamp(Math.round((0.25 + tEll * 2.25) * 20) / 20, 0.25, 2.5);
      sim.ell = nextEll;
      ctx.setParam?.("ell", nextEll);
    }
  },

  Inspector: LabM4Inspector
};
