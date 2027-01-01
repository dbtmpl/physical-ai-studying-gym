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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: SVMs, ARD & GPs",
      body: "How do you separate safe robot actions from unsafe ones when data curves in complex ways, and how do you know when a model is guessing? In this lab, you will see how one geometric idea, a pairwise similarity kernel, powers three major tools: Support Vector Machines for widest-margin boundaries, Relevance Vector Machines for ultra-sparse Bayesian fits, and Gaussian Processes for exact uncertainty tubes.",
      callout: "How the kernel trick bends decision boundaries, how KKT duality selects sparse support vectors, how ARD prunes redundant weights, and how Gaussian Processes place exact uncertainty tubes over functions.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-svm-street",
      kicker: "Widest Safe Street",
      title: "1. The Widest Safe Street and Support Vectors",
      body: "Start with a warehouse robot separating safe object grasps (blue dots) from unstable ones (orange dots). Many dividing lines $f(x) = w^\\top x + b = 0$ split the two groups, yet a line grazing right beside one point leaves zero room for sensor noise. Instead, we carve out the widest empty safety corridor, called the **margin street**, with curbs at $f(x) = \\pm 1$ and width $2 / \\|w\\|$. Maximizing that width is identical to minimizing $\\frac{1}{2}\\|w\\|^2$, the core of a **Support Vector Machine (SVM)**.\n\nLook at the left $21 \\times 21$ score map: the dark strip traces $f(x) = 0$. On the right bar chart, each bar shows a **dual multiplier** $\\alpha_i \\ge 0$, the vote weight of point $i$ inside $f(x) = \\sum_i \\alpha_i t_i k(x, x_i) + b$. Comfortable points outside the street get zero vote ($\\alpha_i = 0$) and can be deleted without moving the boundary. Only circled **support vectors** ($\\alpha_i > 0$) prop up the street. Next, we bend that street around curved data.",
      callout: "On the left, circled support vectors hold up the margin street ($f(x) = \\pm 1$, width $2/\\|w\\|$); on the right, every comfortable interior example has dual weight $\\alpha_i = 0$.",
      presetPatch: { view: "svm", C: 5.0 },
      visibleLayers: ["margin"],
      canvasStage: "svm-intro"
    },
    {
      id: "intro-kernel-trick",
      kicker: "Mercer Kernels",
      title: "2. Mercer Kernels and the Kernel Trick",
      body: "Slide 1 built the widest safe street between two groups, yet real robot sensor clusters rarely split along a straight line. The naive fix lifts every input $x$ into a huge feature vector $\\phi(x)$ where a flat boundary works. Why does that break? Computing huge or infinite feature vectors explicitly quickly exhausts memory and runtime.\n\nNotice a remarkable shortcut: the dual SVM only ever asks for pairwise dot products $\\phi(x)^\\top \\phi(x')$, never the lifted coordinates themselves. A symmetric, positive semi-definite similarity rule $k(x, x')$ computes that exact dot product in one cheap formula, a shortcut called the **kernel trick** using a **Mercer kernel**.\n\nOn screen now, the **Radial Basis Function (RBF)** kernel $k(x, x') = \\exp(-\\|x - x'\\|^2 / (2\\ell^2))$ places a smooth Gaussian similarity hill around each example. Its **lengthscale** $\\ell$ sets how far each hill reaches. Let's gut-check both ends: when $x = x'$, similarity equals $e^0 = 1$; when $\\ell$ is tiny, each hill shrinks into an isolated needle, while large $\\ell$ blends points into sweeping contours. Next, we handle noisy overlapping classes.",
      callout: "Mercer kernels compute high-dimensional dot products $\\phi(x)^\\top \\phi(x')$ implicitly, while RBF lengthscale $\\ell$ controls whether boundaries form tight islands or sweeping curves.",
      presetPatch: { view: "svm", kernelType: "rbf", ell: 1.0 },
      visibleLayers: ["score"],
      canvasStage: "kernel-intro",
      manimVideo: {
        src: "manim/labM4_kernel_paraboloid_lift.mp4",
        caption:
          "Lifting non-separable 2D concentric point rings onto a 3D feature paraboloid lets a flat linear hyperplane slice them cleanly and project back down as a nonlinear circular margin."
      }
    },
    {
      id: "intro-kkt-duality",
      kicker: "Dual Multipliers",
      title: "3. Soft-Margin Penalty C and KKT Dual Multipliers",
      body: "Slides 1 and 2 assumed every training point sits cleanly on the right side of the street. Real sensor readings contain noise and overlap. Insisting on zero training errors either fails completely or twists the boundary wildly around one mislabeled dot.\n\nTo allow controlled exceptions, we give each point a nonnegative **margin slack** $\\xi_i \\ge 0$ and charge a **soft-margin penalty** $C$, minimizing $\\frac{1}{2}\\|w\\|^2 + C\\sum_i \\xi_i$. In the dual view, that caps every point's vote inside $0 \\le \\alpha_i \\le C$, drawn as the dashed orange ceiling on the right bar chart.\n\nAt the optimum, two balance rules called **Karush-Kuhn-Tucker (KKT) complementary slackness**, $\\alpha_i[t_i f(x_i) - 1 + \\xi_i] = 0$ and $(C - \\alpha_i)\\xi_i = 0$, sort all `12` points into three exact buckets. Safe points outside the street take $\\alpha_i = 0$ (muted gray bars). True **margin support vectors** right on the curb $f(x_i) = \\pm 1$ take $0 < \\alpha_i < C$ (dark rings, blue bars). Points slipping inside the street hit the ceiling $\\alpha_i = C$ (amber rings, orange bars). Next, we move from geometric margins to Bayesian probabilities.",
      callout: "KKT complementary slackness partitions every sample into three exact regimes: safe ($\\alpha_i = 0$), curb support vector ($0 < \\alpha_i < C$), or bound/slack vector ($\\alpha_i = C$).",
      presetPatch: { view: "svm", C: 2.0 },
      visibleLayers: ["margin"],
      canvasStage: "kkt-intro"
    },
    {
      id: "intro-rvm-ard",
      kicker: "Relevance Vectors",
      title: "4. Relevance Vector Machines and Automatic Pruning",
      body: "SVMs deliver sparse boundaries, yet they leave two gaps for safety-critical robots: they output raw margin scores instead of calibrated uncertainty, and their support vector count often grows with dataset size. To fix both, we borrow Bayesian model evidence from [Lab M.3](#lab=bias-variance-evidence-laplace) and build a **Relevance Vector Machine (RVM)**.\n\nInstead of one global penalty, an RVM assigns every kernel bump (plus a bias weight `b`) its own independent Gaussian prior **precision** $\\alpha_i = 1 / \\sigma_{w_i}^2$. Watch the notation carefully: here $\\alpha_i$ means prior tightness on weight $i$, not an SVM dual vote.\n\nWhy does giving every bump its own precision create extreme sparsity? Maximizing marginal likelihood pushes redundant basis precisions past $10^4$ toward infinity (orange bars on the right chart). Gut-check that limit: infinite precision means prior variance $\\sigma_{w_i}^2 = 1/\\alpha_i \\to 0$, pinning redundant weights cleanly to zero. This mechanism is called **Automatic Relevance Determination (ARD)**, leaving only a few circled blue **relevance vectors** and a calibrated $\\pm 2\\sigma$ uncertainty ribbon on the left. Next, we step into nonparametric function space.",
      callout: "ARD pushes uninformative weight precisions past $10^4$ (orange bars), pruning redundant kernel centers so only a sparse handful of circled blue relevance vectors remain.",
      presetPatch: { view: "rvm", ell: 1.0 },
      visibleLayers: ["uncertainty"],
      canvasStage: "rvm-intro"
    },
    {
      id: "intro-gp-tube",
      kicker: "Cholesky GP",
      title: "5. Gaussian Processes and Exact Uncertainty Tubes",
      body: "Slide 4 pruned a finite set of kernel bumps to get a sparse probabilistic curve. Yet finite-basis models hide a subtle artifact: far outside the data, all remaining bumps fade toward zero, making uncertainty shrink unrealistically right where the model knows the least. A **Gaussian Process (GP)** removes that finite-basis limit by placing a joint Gaussian prior directly over entire continuous functions.\n\nFor any $N$ inputs, the kernel builds an $N \\times N$ covariance matrix $K_{ij} = k(x_i, x_j)$. Adding sensor noise variance $\\sigma_n^2$ along the diagonal gives $K + \\sigma_n^2 I$. Instead of unstable raw matrix inversion, we factor it into a lower-triangular square root $L L^\\top$ via **Cholesky decomposition**, which costs $O(N^3)$ operations for $N$ points.\n\nConditioning on the six blue dots yields the left panel's exact posterior mean and shaded $\\pm 2\\sigma$ **epistemic uncertainty** tube. Notice how it pinches tight at every measured dot and blooms honestly across wide unmeasured gaps. On the right, three colored curves show plausible functions sampled from that posterior, the exact engine behind Bayesian Optimization in [Lab 2.5](#lab=pareto-bayesian-opt-operators). Next, take the controls across all three views.",
      callout: "Exact Cholesky factorization ($O(N^3)$ cost) avoids raw matrix inversion, outputting calibrated $\\pm 2\\sigma$ uncertainty tubes on the left and correlated function draws on the right.",
      presetPatch: { view: "gp", gpKernel: "rbf", ell: 1.0 },
      visibleLayers: ["uncertainty"],
      canvasStage: "gp-intro"
    }
  ],

  steps: [
    {
      id: "step-svm-duality",
      title: "Dual Soft-Margin SVM & KKT Support Vectors",
      presetPatch: { view: "svm", kernelType: "rbf", C: 0.35, ell: 0.8 },
      body: "Begin in the **SVM** view at a loose baseline ($C = 0.35$, $\\ell = 0.8$). On the left $21 \\times 21$ score map, almost every training point wears an amber bound ring inside the margin gutter. On the right **Dual Multipliers** chart, nearly every bar hits the low dashed orange ceiling $C$.\n\nSeeing almost every sample pinned at the ceiling here, a student concludes that soft-margin SVMs lose sparsity altogether and always turn nearly the whole dataset into bound vectors. Falsify that claim by moving the classifier into a strict violation-penalty regime ($C \\ge 10$) and examining how bound saturation and the margin street respond.",
      tryPrompt: "Falsify the student's non-sparsity claim in the SVM view by reaching a strict high-penalty regime where margin violations become costly and bound saturation lifts.",
      whyExplanation: "You just refuted the non-sparsity claim and tuned the main bias-variance lever of soft-margin KKT duality. Raising the box limit $C$ makes every margin violation far more costly inside $\\frac{1}{2}\\|w\\|^2 + C\\sum_n \\xi_n$, forcing the solver to shrink slack variables and narrow the margin street.\n\nFar fewer examples stay pinned at the upper bound $\\alpha_i = C$. Only the closest boundary examples keep active nonzero weights to hold up the curved decision surface, at the tradeoff of higher sensitivity to mislabeled points.",
      takeaway: "Support vector sparsity arises directly from KKT complementary slackness, restricting the classifier to critical boundary examples.",
      visibleControls: ["C", "kernelType"],
      focusHandles: ["m4-stage"],
      goal: {
        prompt: "Reach a strict high-penalty SVM regime where margin violations are heavily penalized and fewer points saturate at the box ceiling.",
        hint: "In the soft-margin objective $\\frac{1}{2}\\|w\\|^2 + C\\sum_n \\xi_n$ and box constraint $0 \\le \\alpha_n \\le C$, what happens to slack $\\xi_n$ and the multiplier ceiling when violations are heavily penalized?",
        check: (sim: LabM4Sim, params: LabParams) => Math.max(sim.C, Number(params.C ?? sim.C)) >= 10.0,
        progressText: (sim: LabM4Sim) => `C = ${sim.C.toFixed(1)}`
      },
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
      bridgePages: [
        {
          id: "bridge-svm-rbf",
          kicker: "Concept Bridge",
          title: "From Margin Streets to Smooth Similarity Bumps",
          body: "In Step 1, you controlled how strictly the box ceiling $C$ polices violations against the margin street. Even with a strict penalty, a plain linear dot product can only draw flat straight boundaries, which fail whenever safe and unsafe robot states curve around each other.\n\nNext, we keep the exact same KKT dual machinery and inspect how the **Mercer kernel** reshapes geometry without ever computing high-dimensional feature vectors. Under the **Radial Basis Function (RBF)** kernel, every training sample radiates a smooth Gaussian similarity bump across the $21 \\times 21$ plane, and **lengthscale** $\\ell$ sets how far each local neighborhood reaches.",
          callout: "Mercer kernels replace explicit high-dimensional coordinates with pairwise similarity evaluations $k(x, x')$."
        }
      ],
      body: "Stay on the **RBF** kernel at baseline lengthscale $\\ell = 0.8$ on the left $21 \\times 21$ plane. Each training point radiates a Gaussian similarity hill $k(x, x') = \\exp(-\\|x - x'\\|^2 / (2\\ell^2))$ whose reach is set by $\\ell$.\n\nA teammate tests a very small lengthscale and sees `100%` training separation as tight decision islands wrap snugly around every dot, arguing that shrinking bandwidth always yields a better classifier. Test that narrow-bandwidth claim on the live plane, then find a smooth global margin regime where isolated local pockets merge cleanly across the cluster gap.",
      tryPrompt: "Test the narrow-bandwidth claim on the RBF kernel by contrasting isolated local pockets against a smooth global margin band across the cluster gap.",
      whyExplanation: "You just navigated the geometric smoothness tradeoff of RBF kernels and refuted the narrow-bandwidth claim. Tiny $\\ell$ memorizes training dots inside isolated islands that fail on unseen points in the gaps.\n\nWidening lengthscale $\\ell$ slows the exponential decay inside $\\exp(-\\|x - x'\\|^2 / (2\\ell^2))$. Distant training points share similarity smoothly across the plane, merging local pockets into one broad separation corridor with lower generalization variance.",
      takeaway: "Kernel lengthscale directly trades off smooth global decision boundaries against local fitting flexibility.",
      visibleControls: ["kernelType", "ell"],
      microCheck: {
        question: "A robotic grasp classifier uses an RBF kernel SVM and achieves `100%` training accuracy, yet misclassifies nearly every new grasp sitting a few centimeters away from the training points. What happens mathematically when lengthscale $\\ell$ is set far too small?",
        options: [
          "Each point's similarity bump shrinks into a tiny needle, carving isolated decision islands around training dots that fail to generalize into the gaps.",
          "The RBF kernel reduces mathematically to a rigid straight-line classifier.",
          "All dual multipliers $\\alpha_i$ collapse identically to zero so no boundary exists.",
          "Observation noise disappears completely from the training set."
        ],
        correctIndex: 0,
        hint: "How quickly does $\\exp(-\\|x - x_i\\|^2 / (2\\ell^2))$ decay to zero just outside training point $x_i$ when $\\ell$ is tiny?",
        explanation:
          "When $\\ell$ is very small, $k(x, x_i)$ drops nearly to zero just outside each training point, forming tight localized islands around training samples while leaving gaps poorly predicted."
      },
      goal: {
        prompt: "Keep the RBF kernel active and find a lengthscale regime that merges local decision pockets into a smooth global margin band.",
        hint: "In $k(x, x') = \\exp(-\\|x - x'\\|^2 / (2\\ell^2))$, how does changing $\\ell$ affect how far each point's Gaussian similarity hill reaches across the gap between clusters?",
        check: (sim: LabM4Sim, params: LabParams) =>
          readSvmKernel(params.kernelType ?? sim.kernelType) === "rbf" && Math.max(sim.ell, Number(params.ell ?? sim.ell)) >= 1.0,
        progressText: (sim: LabM4Sim) => `ell = ${sim.ell.toFixed(2)}`
      },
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
      bridgePages: [
        {
          id: "bridge-rbf-rvm",
          kicker: "Concept Bridge",
          title: "From Geometric Margins to Probabilistic Relevance",
          body: "In Steps 1 and 2, the kernelized SVM bent smooth boundaries around nonlinear clusters while keeping only support vectors active. Yet SVMs still carry two real limitations: they output uncalibrated distance scores instead of true uncertainty bands, and their support vector count tends to grow with dataset size.\n\nTo address both gaps, we pivot from margin optimization to a sparse Bayesian model called the **Relevance Vector Machine (RVM)**. Rather than capping votes with a box penalty $C$, the RVM assigns an independent Gaussian prior precision $\\alpha_i = 1 / \\sigma_{w_i}^2$ to every basis center and lets Bayesian marginal likelihood prune unneeded bumps automatically.",
          callout: "Automatic Relevance Determination replaces geometric box constraints with hierarchical Gaussian weight precisions."
        }
      ],
      body: "In Steps 1 and 2, the SVM achieved sparsity only through a hinge-loss box constraint $0 \\le \\alpha_i \\le C$. A colleague argues that a Bayesian linear kernel model with smooth Gaussian weight priors can never drive redundant weights cleanly to zero unless you add an explicit L1 penalty or box constraint.\n\nTest and falsify that claim by opening the **RVM** view on `15` noisy sine observations. Inspect the **ARD Precisions** chart beside the circled blue **relevance vectors** on the left, and explore how changing lengthscale $\\ell$ shifts the active surviving set.",
      tryPrompt: "Open the RVM view to falsify the claim that Gaussian priors cannot induce exact sparsity, and inspect how ARD precisions separate active relevance vectors from pruned centers.",
      whyExplanation: "You just refuted the no-Gaussian-sparsity claim and watched Bayesian Occam's razor perform automatic basis pruning. Maximizing marginal log-likelihood rewards compact models that explain observations without wasting prior volume.\n\nFor any redundant kernel center, pushing its prior precision $\\alpha_i = 1 / \\sigma_{w_i}^2$ toward infinity collapses its posterior weight variance to zero and raises model evidence. That typically leaves far fewer active centers than an SVM, at the tradeoff of slower non-convex marginal likelihood optimization.",
      takeaway: "Hierarchical Gaussian priors automatically eliminate redundant basis functions during marginal likelihood maximization.",
      visibleControls: ["view", "ell"],
      focusHandles: ["m4-stage"],
      microCheck: {
        question: "On the RVM ARD Precisions bar chart, why do orange bars that shoot past $10^4$ correspond to deleted basis functions rather than heavily weighted ones?",
        options: [
          "Because in an RVM, $\\alpha_i = 1 / \\sigma_{w_i}^2$ is a prior precision (inverse variance), so huge $\\alpha_i$ forces weight $w_i$'s variance to zero and pins $w_i = 0$.",
          "Because the RVM flips the sign of every bar above $10^4$ into negative probability.",
          "Because $\\alpha_i$ is an SVM dual multiplier hitting the upper box constraint $C$.",
          "Because high precision removes the observation noise term $\\sigma^2$ from the likelihood."
        ],
        correctIndex: 0,
        hint: "In an RVM, is $\\alpha_i$ an SVM dual vote weight or the inverse prior variance $1 / \\sigma_{w_i}^2$ of a zero-mean Gaussian weight $w_i$?",
        explanation:
          "Unlike SVM dual weights where large $\\alpha_i$ means strong influence, in an RVM $\\alpha_i$ is the inverse prior variance of weight $w_i$. Driving $\\alpha_i \\to \\infty$ shrinks $\\sigma_{w_i}^2 \\to 0$, pinning $w_i$ strictly to zero and pruning that basis center."
      },
      goal: {
        prompt: "Open the RVM view to observe Automatic Relevance Determination pruning redundant basis centers down to sparse relevance vectors.",
        hint: "Which View replaces geometric SVM margins with Bayesian ARD sparse regression where per-weight precisions $\\alpha_i = 1 / \\sigma_{w_i}^2$ can diverge?",
        check: (sim: LabM4Sim, params: LabParams) => readView(params.view ?? sim.view) === "rvm",
        progressText: (sim: LabM4Sim) => `view = ${sim.view}`
      },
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
      bridgePages: [
        {
          id: "bridge-rvm-gp",
          kicker: "Concept Bridge",
          title: "From Sparse Basis Centers to Function-Space Priors",
          body: "In Step 3, the RVM delivered calibrated error bars and extreme sparsity using only a handful of kernel bumps. Yet finite-basis models hide a subtle edge-case artifact: far outside the training cluster, all remaining bumps decay toward zero, which can make RVM uncertainty shrink right where the model knows the least.\n\n**Gaussian Processes (GPs)** eliminate that artifact by placing a joint Gaussian prior directly over infinite-dimensional functions using the kernel covariance matrix $K_{ij} = k(x_i, x_j)$. Choosing the kernel encodes physical smoothness directly: infinitely smooth **RBF**, twice-differentiable **Matérn** for rougher mechanics, or **Periodic** for repeating cycles.",
          callout: "Gaussian Processes condition directly on function values across continuous space, reverting honestly to prior variance far from data."
        },
        {
          id: "bridge-gp-conclusion",
          kicker: "Concept Bridge",
          title: "One Unifying Kernel Thread Toward Bayesian Optimization",
          body: "Zoom out and notice how one mathematical building block unites all three views of this lab: the positive semi-definite kernel $k(x, x')$ powers sparse dual SVMs, evidence-pruned RVMs, and exact nonparametric Gaussian Processes. Each brings an honest tradeoff: SVMs give fast geometric margins without calibrated variance, RVMs give extreme test-time sparsity, and GPs give exact out-of-distribution uncertainty tubes at $O(N^3)$ Cholesky cost.\n\nIn Physical AI, that expanding $\\pm 2\\sigma$ epistemic uncertainty tube tells an engineer or robot where its model is guessing versus knowing. Next, test exact GP conditioning live before plugging GP surrogates into Bayesian Optimization in [Lab 2.5](#lab=pareto-bayesian-opt-operators) and scaling past $O(N^3)$ via Sparse GPs in [Lab M.10](#lab=variational-inference-ep-sparse-gp).",
          callout: "GP uncertainty tubes balance exploration and exploitation inside Bayesian Optimization acquisition functions."
        }
      ],
      body: "Step 3 showed that finite-basis RVMs can lose epistemic variance far from their surviving kernel centers. A skeptic wonders whether any kernel model can simultaneously pinch uncertainty tight down to the noise floor at measured points, expand honestly back to prior variance across unmeasured gaps, and bend correlated function samples instantaneously when one measurement moves.\n\nOpen the **GP** view to test exact Cholesky function-space conditioning on six draggable observations, and compare how **RBF**, **Matérn**, and **Periodic** kernels reshape both the $\\pm 2\\sigma$ tube and the three posterior draws.",
      tryPrompt: "Open the GP view to test how exact Cholesky conditioning behaves at observations versus wide gaps, dragging an observation and comparing RBF, Matérn, and Periodic kernels.",
      whyExplanation: "You just experienced exact Bayesian conditioning directly in function space. Measuring a target pins down the joint Gaussian at that coordinate, collapsing epistemic variance down to the observation noise floor $\\sigma_n^2$ while leaving unvisited gaps governed by the kernel prior variance $k(x_*, x_*)$.\n\nFactoring $K + \\sigma_n^2 I = L L^\\top$ via Cholesky updates both the analytical tube and correlated posterior sample paths cleanly in $O(N^3)$ time, at the tradeoff that very large $N$ requires sparse inducing approximations.",
      takeaway: "Exact Cholesky GP regression yields analytical posterior distributions with calibrated uncertainty bounds over function space.",
      visibleControls: ["view", "gpKernel", "ell", "sigmaN"],
      focusHandles: ["gp-pt-2"],
      goal: {
        prompt: "Open the GP view to examine exact Cholesky posterior uncertainty tubes and correlated function draws.",
        hint: "Which View replaces finite-basis weight priors with nonparametric function-space inference powered by Cholesky factorization of $K + \\sigma_n^2 I$?",
        check: (sim: LabM4Sim, params: LabParams) => readView(params.view ?? sim.view) === "gp",
        progressText: (sim: LabM4Sim) => `view = ${sim.view}`
      },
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
      title: "KKT Support Vector Deletion Test",
      question: "In a soft-margin dual SVM with box penalty $C$, you delete one training point sitting safely outside the margin street ($\\alpha_i = 0$) and retrain from scratch, then repeat the test by deleting a curb support vector ($0 < \\alpha_j < C$). How does the optimal boundary respond in each case?",
      options: [
        "Both deletions collapse the margin street completely because every sample is required to define the hyperplane.",
        "Deleting the $\\alpha_i = 0$ point leaves the optimal boundary completely unchanged, whereas deleting the active curb support vector ($0 < \\alpha_j < C$) shifts the boundary.",
        "Deleting the $\\alpha_i = 0$ point doubles all remaining multipliers, while deleting the curb vector has no effect.",
        "Neither deletion moves the boundary as long as the RBF lengthscale $\\ell$ stays fixed."
      ],
      correctIndex: 1,
      hint: "Inspect the dual decision function $f(x) = \\sum_n \\alpha_n t_n k(x, x_n) + b$: which terms contribute zero weight versus nonzero weight to $f(x)$?",
      explanation:
        "By KKT complementary slackness, comfortable points strictly outside the margin street satisfy $\\alpha_i = 0$ and drop out of $f(x)$ identically, so removing them does not change the solution. Removing an active curb support vector ($\\alpha_j > 0$) removes a binding constraint and shifts the margin street."
    },
    {
      id: "q2",
      title: "Why Mercer Positive Semi-Definiteness Matters",
      question: "An engineer invents a custom symmetric similarity function $k(x, x')$ whose Gram matrix on a dataset has a negative eigenvalue $\\lambda_{\\min} = -0.5$, and plugs it into a dual SVM and a Gaussian Process. What breaks mathematically?",
      options: [
        "The kernel fails Mercer's positive semi-definite condition: it no longer corresponds to a valid inner product $\\phi(x)^\\top \\phi(x')$, the dual SVM QP becomes non-convex, and GP covariance can predict negative variance.",
        "The kernel automatically converts into an infinite-dimensional RBF feature map with extra accuracy.",
        "Negative eigenvalues only slow down computation by a constant factor without affecting convexity or variances.",
        "The Cholesky factor $L$ simply drops negative eigenvalues and returns exact Bayesian posteriors."
      ],
      correctIndex: 0,
      hint: "What mathematical guarantee does positive semi-definiteness ($c^\\top K c \\ge 0$) enforce for both the SVM quadratic objective and a GP's predictive variance $c^\\top K c$?",
      explanation:
        "Mercer's theorem requires $K \\succeq 0$ so $k(x, x') = \\langle \\phi(x), \\phi(x') \\rangle_{\\mathcal{H}}$ is a valid inner product and covariance matrix. A negative eigenvalue makes the dual SVM QP non-convex (potentially unbounded) and causes Cholesky factorization $LL^\\top$ to fail because covariance matrices cannot have negative variance directions."
    },
    {
      id: "q3",
      title: "SVM Dual Multiplier vs. RVM Prior Precision",
      question: "A student sees $\\alpha_i = 10^5$ for basis center $i$ in an RVM ARD chart and compares it to a large dual multiplier $\\alpha_i$ in an SVM, concluding that point $i$ dominates the RVM's prediction. What is the flaw in their comparison?",
      options: [
        "RVM precisions are always capped at `1.0`, so $\\alpha_i = 10^5$ is an overflow error.",
        "Both symbols actually mean the exact same thing, so point $i$ truly dominates both models.",
        "In an SVM, large $\\alpha_i$ means strong vote weight, whereas in an RVM, $\\alpha_i = 1 / \\sigma_{w_i}^2$ is an inverse prior variance: sending $\\alpha_i \\to \\infty$ shrinks weight $w_i$ to zero and prunes basis $i$.",
        "In an RVM, $\\alpha_i$ is the RBF kernel lengthscale rather than a weight parameter."
      ],
      correctIndex: 2,
      hint: "What happens to the variance $\\sigma_{w_i}^2 = 1 / \\alpha_i$ of a zero-mean Gaussian weight $w_i \\sim \\mathcal{N}(0, \\alpha_i^{-1})$ when precision $\\alpha_i$ shoots past $10^4$?",
      explanation:
        "Although both models use the Greek letter $\\alpha_i$, their meanings are opposite: SVM $\\alpha_i$ is a dual vote weight, whereas RVM $\\alpha_i = 1 / \\sigma_{w_i}^2$ is a Gaussian prior precision. Huge $\\alpha_i$ collapses $\\sigma_{w_i}^2 \\to 0$, pinning $w_i = 0$ and pruning that center."
    },
    {
      id: "q4",
      title: "Out-of-Distribution Variance: RVM vs. Stationary GP",
      question: "Consider an unexplored query point $x_*$ far away from all training data where stationary RBF similarity decays to $k_* \\approx 0$. How does a stationary Gaussian Process's predictive variance compare to a finite-basis RVM's variance there?",
      options: [
        "The GP variance collapses to zero while the RVM variance explodes to infinity.",
        "Both models return zero variance because $k_* = 0$ deletes all uncertainty.",
        "The GP ignores signal variance $\\sigma_f^2$ and returns only $\\sigma_n^2$ everywhere.",
        "The stationary GP honestly reverts to full prior variance $k(x_*, x_*) - 0 = \\sigma_f^2$, whereas a finite-basis RVM's localized bumps $\\phi(x_*) \\to 0$ can cause $\\phi(x_*)^\\top S_N \\phi(x_*)$ to shrink paradoxically toward zero."
      ],
      correctIndex: 3,
      hint: "Evaluate both $\\sigma_{\\text{GP}}^2(x_*) = k(x_*, x_*) - k_*^\\top K_y^{-1} k_*$ and $\\sigma_{\\text{RVM}}^2(x_*) = \\phi(x_*)^\\top S_N \\phi(x_*)$ in the limit where $x_*$ moves infinitely far from the data; which one stays positive?",
      explanation:
        "Far from data, $k_* \\to 0$, so a stationary GP's variance $k(x_*, x_*) - k_*^\\top K_y^{-1} k_*$ climbs cleanly back to its prior variance $\\sigma_f^2$. In a finite-basis RVM with localized bumps, $\\phi(x_*) \\to 0$ makes epistemic variance $\\phi(x_*)^\\top S_N \\phi(x_*)$ collapse falsely toward zero."
    },
    {
      id: "q5",
      title: "Exact GP Compute and Memory Scaling",
      question: "A robotics team scales an exact Cholesky Gaussian Process from $N = 1{,}000$ trajectory points to $N = 10{,}000$ points (`10x` more data). Roughly how do the required Gram-matrix memory and Cholesky factorization compute scale?",
      options: [
        "Memory grows by `100x` ($O(N^2)$) and Cholesky compute grows by `1,000x` ($O(N^3)$), motivating sparse inducing-point GPs.",
        "Both memory and compute grow linearly by `10x` ($O(N)$).",
        "Memory grows by `10x` while compute grows exponentially as $O(2^N)$.",
        "Compute stays constant because Cholesky factorization runs only on the support vectors."
      ],
      correctIndex: 0,
      hint: "If dense matrix storage scales as $N^2$ and triangular Cholesky factorization scales as $N^3$, what are $10^2$ and $10^3$ when $N$ increases tenfold?",
      explanation:
        "Exact GP inference stores the dense $N \\times N$ covariance matrix ($O(N^2)$, so `10x` data means `100x` memory) and factors $K + \\sigma_n^2 I = LL^\\top$ in $\\frac{1}{3}N^3$ flops ($O(N^3)$, so `10x` data means `1,000x` compute), motivating $O(NM^2)$ Sparse GPs."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-svm-street",
      slideIds: ["intro-0-overview", "intro-svm-street"],
      title: "Maximum-Margin Geometry and Primal Quadratic Programming",
      category: "theory",
      markdown:
        "For a linear decision surface $f(x) = w^\\top x + b = 0$ scaled so the closest points satisfy $t_n(w^\\top x_n + b) = 1$, the perpendicular geometric width between the two curbs $f(x) = +1$ and $f(x) = -1$ equals exactly $2 / \\|w\\|$. Maximizing the safe street width is therefore identical to minimizing the strictly convex quadratic objective $\\frac{1}{2}\\|w\\|^2$ subject to linear margin constraints, guaranteeing a unique global optimum with no local minima.",
      formula: "\\min_{w, b} \\frac{1}{2}\\|w\\|^2 \\quad \\text{s.t.} \\quad t_n(w^\\top x_n + b) \\ge 1, \\quad \\text{margin} = \\frac{2}{\\|w\\|}",
      citations: ["cortes1995svm", "bishop2006prml"]
    },
    {
      id: "dd-intro-kernel-trick",
      slideId: "intro-kernel-trick",
      title: "Mercer's Theorem and Reproducing Kernel Hilbert Spaces",
      category: "theory",
      markdown:
        "Mercer's theorem proves that any continuous, symmetric function $k(x, x')$ whose Gram matrix $K_{nm} = k(x_n, x_m)$ is positive semi-definite for every finite point set decomposes as an inner product $\\sum_j \\lambda_j \\psi_j(x)\\psi_j(x')$ in a Reproducing Kernel Hilbert Space (RKHS). If a candidate similarity violates positive semi-definiteness (having a negative eigenvalue), the dual SVM QP loses convexity and GP covariance matrices become invalid; for RBF, Taylor expansion of $\\exp(x^\\top x' / \\ell^2)$ reveals an infinite polynomial basis with factorially decaying weights.",
      formula: "k(x, x') = \\langle \\phi(x), \\phi(x') \\rangle_{\\mathcal{H}}, \\quad \\sum_{n,m} c_n c_m k(x_n, x_m) \\ge 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-kkt-duality",
      slideId: "intro-kkt-duality",
      title: "Soft-Margin Slack Variables and Exact KKT Complementary Slackness",
      category: "theory",
      markdown:
        "Introducing nonnegative slack variables $\\xi_n \\ge 0$ relaxes the margin constraint to $t_n f(x_n) \\ge 1 - \\xi_n$ with primal objective $\\frac{1}{2}\\|w\\|^2 + C\\sum_n \\xi_n$. Forming the Lagrangian with multipliers $\\alpha_n \\ge 0$ and $\\mu_n \\ge 0$ enforces $\\alpha_n + \\mu_n = C$, which produces the box constraint $0 \\le \\alpha_n \\le C$. Complementary slackness $\\alpha_n[t_n f(x_n) - 1 + \\xi_n] = 0$ and $(C - \\alpha_n)\\xi_n = 0$ cleanly separates safe points ($\\alpha_n = 0$), curb vectors ($0 < \\alpha_n < C, \\xi_n = 0$), and slack/bound vectors ($\\alpha_n = C, \\xi_n \\ge 0$).",
      formula: "\\alpha_n\\!\\left(t_n f(x_n) - 1 + \\xi_n\\right) = 0, \\quad (C - \\alpha_n)\\xi_n = 0, \\quad 0 \\le \\alpha_n \\le C",
      citations: ["cortes1995svm", "bishop2006prml"]
    },
    {
      id: "dd-intro-rvm-ard",
      slideId: "intro-rvm-ard",
      title: "Type-II Marginal Likelihood and Why RVMs Are Sparser Than SVMs",
      category: "theory",
      markdown:
        "An RVM places independent Gaussian priors $p(w \\mid \\alpha) = \\prod_i \\mathcal{N}(w_i \\mid 0, \\alpha_i^{-1})$ over kernel basis weights and maximizes the marginal log-likelihood $\\ln p(t \\mid \\alpha, \\beta)$ over the precision vector $\\alpha$. Unlike SVMs, whose support vectors sit near the decision boundary and scale linearly with $N$ under noisy overlap, RVM relevance vectors represent prototypical centers that summarize the data distribution, typically pruning `70%` to `95%` of candidate basis functions.",
      formula: "p(w \\mid \\alpha) = \\prod_{i=0}^{N} \\mathcal{N}\\!\\left(w_i \\mid 0, \\alpha_i^{-1}\\right), \\quad \\alpha_i^{\\text{new}} = \\frac{\\gamma_i}{m_i^2}",
      citations: ["tipping2001rvm", "bishop2006prml"]
    },
    {
      id: "dd-intro-gp-tube",
      slideId: "intro-gp-tube",
      title: "Cholesky Factorization vs. Raw Matrix Inversion in Exact GP Inference",
      category: "systems",
      markdown:
        "Explicitly forming $K_y^{-1} = (K + \\sigma_n^2 I)^{-1}$ is numerically unstable and twice as slow as computing the lower-triangular Cholesky factor $L L^\\top = K + \\sigma_n^2 I$ ($\\frac{1}{3}N^3$ flops). Once $L$ is factored (adding tiny diagonal jitter $\\epsilon I \\approx 10^{-6} I$ when $\\sigma_n \\approx 0$ to prevent floating-point breakdown on closely spaced inputs), solving two triangular systems gives $\\alpha = L^{-\\top}(L^{-1} y)$ for $\\mu_* = k_*^\\top \\alpha$ and $v = L^{-1} k_*$ for $\\sigma_*^2 = k_{**} - v^\\top v$, while $\\ln |K_y| = 2\\sum_i \\ln L_{ii}$ follows for free.",
      formula: "L L^\\top = K + \\sigma_n^2 I, \\quad \\mu_* = k_*^\\top \\alpha, \\quad \\sigma_*^2 = k_{**} - \\|L^{-1} k_*\\|^2",
      citations: ["rasmussen2006gp"]
    },
    {
      id: "dd-step-svm-duality",
      slideId: "step-svm-duality",
      title: "Sequential Minimal Optimization (SMO) and Dual Box Constraints",
      category: "systems",
      markdown:
        "Solving the dual quadratic program over $N$ multipliers $\\alpha_n$ subject to $0 \\le \\alpha_n \\le C$ and the equality constraint $\\sum_n \\alpha_n t_n = 0$ is handled in practice by Platt's Sequential Minimal Optimization (SMO). SMO picks two multipliers $(\\alpha_i, \\alpha_j)$ per step, solves their 1D constrained subproblem analytically, and clips the update inside the feasible box $[L, H] \\subseteq [0, C]$, avoiding large dense quadratic-programming solvers.",
      formula: "\\max_{\\alpha} \\sum_{n=1}^N \\alpha_n - \\frac{1}{2}\\sum_{n,m} \\alpha_n \\alpha_m t_n t_m k(x_n, x_m) \\quad \\text{s.t. } \\sum_n \\alpha_n t_n = 0",
      citations: ["cortes1995svm", "bishop2006prml"]
    },
    {
      id: "dd-bridge-svm-rbf",
      slideId: "bridge-svm-rbf",
      title: "Comparing Linear, Polynomial, and RBF Kernel Inductive Biases",
      category: "architecture",
      markdown:
        "Every kernel embeds a distinct geometric assumption about smoothness and extrapolation. The linear kernel $x^\\top x'$ restricts $f(x)$ to global hyperplanes; the polynomial kernel $(x^\\top x' + c)^d$ captures global feature interactions up to degree $d$ but can explode far from the origin; the stationary RBF kernel depends only on Euclidean distance $\\|x - x'\\|$, making it translation- and rotation-invariant while reverting smoothly toward zero outside the data.",
      formula: "k_{\\text{lin}}(x,x') = x^\\top x', \\quad k_{\\text{poly}}(x,x') = (x^\\top x' + c)^d, \\quad k_{\\text{RBF}}(x,x') = e^{-\\|x-x'\\|^2/(2\\ell^2)}",
      citations: ["bishop2006prml", "rasmussen2006gp"]
    },
    {
      id: "dd-step-rbf-kernel",
      slideId: "step-rbf-kernel",
      title: "Lengthscale Bandwidth and Spectral Frequency Cutoff of RBF Kernels",
      category: "theory",
      markdown:
        "By Bochner's theorem, the Fourier transform of the RBF kernel is itself a Gaussian spectral density proportional to $\\exp(-\\ell^2 \\omega^2 / 2)$. Shrinking lengthscale $\\ell$ widens the allowed frequency spectrum $\\omega$, letting the SVM carve rapid high-frequency spatial pockets around individual samples. Increasing $\\ell$ acts as a steep low-pass filter in frequency space, smoothing away fine local wiggles in favor of broad low-variance margins.",
      formula: "S(\\omega) = (2\\pi \\ell^2)^{d/2} \\exp\\!\\left(-\\frac{\\ell^2 \\|\\omega\\|^2}{2}\\right)",
      citations: ["rasmussen2006gp", "tancik2020fourier"]
    },
    {
      id: "dd-bridge-rbf-rvm",
      slideId: "bridge-rbf-rvm",
      title: "Why SVMs Lack Native Probabilities and How Platt Scaling Approximates Them",
      category: "architecture",
      markdown:
        "Because the hinge loss $\\max(0, 1 - t f(x))$ is not a proper log-likelihood scoring rule, raw SVM margins $f(x)$ do not correspond directly to posterior probabilities $p(C_1 \\mid x)$. Practitioners often bolt on post-hoc Platt scaling $\\sigma(A f(x) + B)$ on a held-out calibration set, whereas RVMs and GP classifiers build a full likelihood model from the start so posterior uncertainty propagates natively without an extra calibration split.",
      formula: "\\mathcal{L}_{\\text{hinge}}(t, f) = \\max(0, 1 - t f(x))",
      citations: ["bishop2006prml", "tipping2001rvm"]
    },
    {
      id: "dd-step-rvm-ard",
      slideId: "step-rvm-ard",
      title: "Tipping's Fast Sequential Sparse Bayesian Learning Criterion",
      category: "systems",
      markdown:
        "Instead of inverting the full $N \\times N$ Hessian at every ARD step, Tipping's fast sequential algorithm tracks two scalars per candidate basis function: the sparsity factor $s_i$ and quality factor $q_i$. A basis function deserves to stay active if and only if $q_i^2 > s_i$; otherwise its optimal precision diverges to $+\\infty$ in a single closed-form step, accelerating RVM training from $O(N^3)$ down to $O(N M^2)$ where $M \\ll N$ is the tiny active set.",
      formula: "\\alpha_i^* = \\begin{cases} \\dfrac{s_i^2}{q_i^2 - s_i} & \\text{if } q_i^2 > s_i \\\\[4pt] \\infty & \\text{if } q_i^2 \\le s_i \\end{cases}",
      citations: ["tipping2001rvm"]
    },
    {
      id: "dd-bridge-rvm-gp",
      slideId: "bridge-rvm-gp",
      title: "Weight-Space vs. Function-Space Duality and Out-of-Distribution Variance",
      category: "theory",
      markdown:
        "A finite-basis Bayesian linear model $f(x) = \\phi(x)^\\top w$ with $w \\sim \\mathcal{N}(0, A^{-1})$ induces the degenerate kernel $k(x, x') = \\phi(x)^\\top A^{-1} \\phi(x')$. When $\\phi(x)$ consists of a few localized RVM bumps, $\\phi(x) \\to 0$ far outside the training set, making predictive variance $\\phi(x)^\\top S_N \\phi(x)$ shrink paradoxically toward zero in unexplored territory. A full stationary GP keeps $k(x_*, x_*) = \\sigma_f^2 > 0$ everywhere so out-of-distribution variance returns cleanly to the prior.",
      formula: "\\operatorname{Var}_{\\text{GP}}(f_*) = \\sigma_f^2 - k_*^\\top K_y^{-1} k_* \\xrightarrow{\\|x_*\\|\\to\\infty} \\sigma_f^2",
      citations: ["rasmussen2006gp", "bishop2006prml"]
    },
    {
      id: "dd-step-gp-regression",
      slideId: "step-gp-regression",
      title: "Kernel Smoothness Classes: RBF, Matérn-5/2, and Periodic Sample Paths",
      category: "theory",
      markdown:
        "In a Gaussian Process, sample path differentiability is controlled by how smooth $k(r)$ is at distance $r = 0$. The RBF kernel is infinitely differentiable ($C^\\infty$), often smoother than real contact-rich mechanics; the Matérn-$5/2$ kernel $(1 + \\sqrt{5}r/\\ell + 5r^2/(3\\ell^2))\\exp(-\\sqrt{5}r/\\ell)$ yields twice mean-square differentiable paths matching acceleration-continuous physics; and the Periodic kernel $\\exp(-2\\sin^2(\\pi r / p)/\\ell^2)$ enforces exact cyclical repetition.",
      formula: "k_{5/2}(r) = \\sigma_f^2\\left(1 + \\frac{\\sqrt{5}r}{\\ell} + \\frac{5r^2}{3\\ell^2}\\right)\\exp\\!\\left(-\\frac{\\sqrt{5}r}{\\ell}\\right)",
      citations: ["rasmussen2006gp"]
    },
    {
      id: "dd-bridge-gp-conclusion",
      slideId: "bridge-gp-conclusion",
      title: "Scaling GPs Beyond O(N^3): Acquisition Functions and Inducing Points",
      category: "systems",
      markdown:
        "Exact GP surrogates power sample-efficient Bayesian Optimization ([Lab 2.5](#lab=pareto-bayesian-opt-operators)) via acquisition scores like Upper Confidence Bound $\\mu(x) + \\beta^{1/2}\\sigma(x)$ or Expected Improvement, where the expanding $\\sigma(x)$ tube drives exploration into unvisited regions. When dataset sizes exceed a few thousand samples, variational inducing-point Sparse GPs ([Lab M.10](#lab=variational-inference-ep-sparse-gp)) summarize $N$ observations through $M \\ll N$ pseudo-inputs, cutting cost from $O(N^3)$ to $O(N M^2)$.",
      formula: "\\alpha_{\\text{UCB}}(x) = \\mu_*(x) + \\kappa\\,\\sigma_*(x), \\quad \\text{Sparse GP cost} = \\mathcal{O}(N M^2 + M^3)",
      citations: ["jones1998ego", "titsias2009variational", "rasmussen2006gp"]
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
