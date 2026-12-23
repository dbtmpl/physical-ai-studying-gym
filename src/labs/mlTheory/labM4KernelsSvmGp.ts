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
  computeRvmArd,
  computeGpRegression,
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
}

const DEFAULT_PARAMS: LabParams = {
  view: "svm",
  kernelType: "rbf",
  C: 5.0,
  ell: 1.0,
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

function toSimParams(params: LabParams): KernelsSvmGpParams {
  const viewRaw = String(params.view ?? "svm");
  const view = viewRaw === "rvm" || viewRaw === "gp" ? viewRaw : "svm";
  const kernelRaw = String(params.kernelType ?? "rbf");
  const kernelType = kernelRaw === "linear" || kernelRaw === "poly" ? kernelRaw : "rbf";
  const gpRaw = String(params.gpKernel ?? "rbf");
  const gpKernel = gpRaw === "matern52" || gpRaw === "periodic" ? gpRaw : "rbf";
  const layerRaw = String(params.activeLayer ?? "all");
  const activeLayer = layerRaw === "score" || layerRaw === "margin" || layerRaw === "uncertainty" ? layerRaw : "all";

  return {
    kernelType,
    C: clamp(Number(params.C ?? 5.0), 0.2, 30.0),
    ell: clamp(Number(params.ell ?? 1.0), 0.25, 2.5),
    sigmaN: clamp(Number(params.sigmaN ?? 0.05), 0.005, 0.5),
    signalVar: clamp(Number(params.signalVar ?? 1.0), 0.2, 2.5)
  };
}

const LabM4Inspector: React.FC<LabInspectorProps<LabM4Sim>> = ({ sim, params, setParam }) => {
  const p = toSimParams(params);
  const view = String(params.view ?? "svm");
  const gpKernel = String(params.gpKernel ?? "rbf");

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
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Kernel Type: ${p.kernelType}`),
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
                    background: p.kernelType === k ? PALETTE.orange : PALETTE.soft,
                    color: p.kernelType === k ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                k
              )
            )
          )
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Penalty C: ${(p.C ?? 5.0).toFixed(1)}`),
          React.createElement("input", {
            type: "range",
            min: 0.2,
            max: 30.0,
            step: 0.2,
            value: p.C ?? 5.0,
            onChange: (e: any) => setParam("C", parseFloat(e.target.value)),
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
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Lengthscale ell: ${(p.ell ?? 1.0).toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.3,
            max: 1.8,
            step: 0.05,
            value: p.ell ?? 1.0,
            onChange: (e: any) => setParam("ell", parseFloat(e.target.value)),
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
            ["rbf", "matern52", "periodic"].map((k) =>
              React.createElement(
                "button",
                {
                  key: k,
                  onClick: () => setParam("gpKernel", k),
                  style: {
                    padding: "4px 10px",
                    borderRadius: "4px",
                    fontSize: "11px",
                    cursor: "pointer",
                    background: gpKernel === k ? PALETTE.blue : PALETTE.soft,
                    color: gpKernel === k ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                k
              )
            )
          )
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Lengthscale ell: ${(p.ell ?? 1.0).toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.25,
            max: 2.5,
            step: 0.05,
            value: p.ell ?? 1.0,
            onChange: (e: any) => setParam("ell", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Noise sigmaN: ${(p.sigmaN ?? 0.05).toFixed(3)}`),
          React.createElement("input", {
            type: "range",
            min: 0.005,
            max: 0.5,
            step: 0.005,
            value: p.sigmaN ?? 0.05,
            onChange: (e: any) => setParam("sigmaN", parseFloat(e.target.value)),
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
  controlsSummary: "Tune C, kernel type, lengthscale ell & Gaussian Process hyperparameters",
  landmarkPapers: ["bishop2006prml", "cortes1995svm", "tipping2001rvm", "rasmussen2006gp"],

  defaultParams: {
    ...DEFAULT_PARAMS,
    C: 2.0,
    ell: 0.8
  },
  controls: [
    { kind: "segment", key: "view", label: "View", options: [{ value: "svm", label: "SVM" }, { value: "rvm", label: "RVM" }, { value: "gp", label: "GP" }] },
    { kind: "segment", key: "kernelType", label: "Kernel", options: [{ value: "linear", label: "Linear" }, { value: "poly", label: "Poly" }, { value: "rbf", label: "RBF" }] },
    { kind: "slider", key: "C", label: "Penalty C", min: 0.2, max: 30.0, step: 0.2 },
    { kind: "slider", key: "ell", label: "Lengthscale", min: 0.25, max: 2.5, step: 0.05 },
    { kind: "segment", key: "gpKernel", label: "GP Kernel", options: [{ value: "rbf", label: "RBF" }, { value: "matern52", label: "Matérn" }, { value: "periodic", label: "Periodic" }] },
    { kind: "slider", key: "signalVar", label: "Signal Var", min: 0.2, max: 2.5, step: 0.05 },
    { kind: "slider", key: "sigmaN", label: "Noise Sigma", min: 0.005, max: 0.5, step: 0.005 }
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

  initSim: (): LabM4Sim => ({
    view: "svm",
    kernelType: "rbf",
    C: 5.0,
    ell: 1.0,
    gpKernel: "rbf",
    signalVar: 1.0,
    sigmaN: 0.05,
    activeLayer: "all",
    trainPoints: [...DEFAULT_TRAIN_POINTS]
  }),

  introPages: [
    {
      id: "intro-svm-street",
      kicker: "Widest Safe Street",
      title: "Widest Safe Street and Support Vectors",
      body: "Separating data cleanly with maximal margin and identifying critical boundary points. When classifying data clusters, infinitely many linear boundaries can separate classes. The Support Vector Machine solves this by constructing the widest safe street (margin) between classes. Only a small subset of points lying right on the margin boundary or absorbing slack penalties dictate the final classifier. Explore how margin width adapts to penalty parameter C right now.",
      callout: "Maximal margin separation relies entirely on critical bounding samples.",
      presetPatch: { view: "svm", C: 5.0 },
      visibleLayers: ["margin"],
      canvasStage: "svm-intro"
    },
    {
      id: "intro-kernel-trick",
      kicker: "Mercer Kernels",
      title: "Mercer Kernels and The Kernel Trick",
      body: "Lifting non-linearly separable inputs into high-dimensional Hilbert spaces implicitly. Real-world data is rarely linearly separable in raw coordinates. By applying Mercer kernels like RBF or polynomials, inner products are evaluated in high-dimensional feature spaces without ever computing explicit coordinate transformations. This allows linear separating hyperplanes in feature space to manifest as non-linear, bending decision boundaries in input space.",
      callout: "Kernels compute high-dimensional feature inner products implicitly.",
      presetPatch: { view: "svm", kernelType: "rbf", ell: 1.0 },
      visibleLayers: ["score"],
      canvasStage: "kernel-intro"
    },
    {
      id: "intro-kkt-duality",
      kicker: "Dual Multipliers",
      title: "KKT Duality and Dual Multipliers",
      body: "Primal-dual formulation and complementary slackness for sparse representations. Maximizing the margin leads to a quadratic programming dual problem over Lagrange multipliers alpha. Karush-Kuhn-Tucker conditions enforce that multipliers are strictly zero for interior points, positive for margin support vectors, and exactly bounded by C for slack outliers. This dual formulation guarantees extreme sparsity compared to standard parametric regressions.",
      callout: "KKT complementary slackness guarantees model sparsity.",
      presetPatch: { view: "svm", C: 2.0 },
      visibleLayers: ["margin"],
      canvasStage: "kkt-intro"
    },
    {
      id: "intro-rvm-ard",
      kicker: "Relevance Vectors",
      title: "Relevance Vector Machines and ARD Sparsity",
      body: "Bayesian sparse kernel models via Automatic Relevance Determination. While SVMs retain support vectors scaling with dataset size, the Relevance Vector Machine places hierarchical Gaussian priors over weights, invoking Automatic Relevance Determination. Most weight precisions alpha_i shoot toward infinity during marginal likelihood maximization, pruning redundant kernel centers until only a sparse handful of relevance vectors remain.",
      callout: "ARD hierarchical priors eliminate redundant basis functions.",
      presetPatch: { view: "rvm", ell: 1.0 },
      visibleLayers: ["uncertainty"],
      canvasStage: "rvm-intro"
    },
    {
      id: "intro-gp-tube",
      kicker: "Cholesky GP",
      title: "Gaussian Processes and Uncertainty Tubes",
      body: "Nonparametric function-space priors with exact Cholesky posterior covariance. Gaussian Processes define distributions over functions where any finite subset of points is jointly Gaussian. Using kernel covariance matrices and exact Cholesky factorization, GP regression computes posterior mean predictions mu(x) and exact plus-minus 2 sigma uncertainty tubes ([Lab M.3](#lab=bias-variance-evidence-laplace)) that collapse at training observations and bloom in unobserved gaps ([Lab 2.5](#lab=pareto-bayesian-opt-operators)).",
      callout: "Exact Cholesky covariance provides rigorous epistemic uncertainty.",
      presetPatch: { view: "gp", gpKernel: "rbf", ell: 1.0 },
      visibleLayers: ["uncertainty"],
      canvasStage: "gp-intro"
    }
  ],

  steps: [
    {
      id: "step-svm-duality",
      title: "Dual Soft-Margin SVM & KKT Support Vectors",
      body: "In this step, observe the 2D classification plane with decision score heatmaps and bold decision boundaries. Margin support vectors sit on the gutter lines f(x) = plus-minus 1, while slack outliers sit at box bound alpha_n = C. Tune C and switch kernels to watch the margin width adapt.",
      tryPrompt: "Tune penalty parameter C and observe how margin support vectors shift.",
      whyExplanation: "Understanding soft-margin duality and KKT conditions reveals why SVMs resist overfitting and why only boundary points determine generalization.",
      takeaway: "Support vector sparsity arises directly from KKT complementary slackness, restricting the model to critical boundary examples.",
      visibleControls: ["C", "kernelType"],
      goal: {
        prompt: "Tune penalty parameter C to a value >= 10.0.",
        check: (_sim: LabM4Sim, params: LabParams) => Number(params.C ?? 5.0) >= 10.0,
        progressText: (_sim: LabM4Sim, params: LabParams) => `C = ${Number(params.C ?? 5.0).toFixed(1)}`
      },
      bridgePages: [
        {
          id: "bridge-svm-rbf",
          kicker: "Concept Bridge",
          title: "Transitioning to Kernel Similarity Bumps",
          body: "Having examined geometric margins and support vectors in input space, we now bridge to how Mercer kernels compute localized similarity bumps, allowing complex non-linear separation.",
          callout: "Mercer kernels replace explicit feature vectors with pairwise inner products."
        }
      ],
      formalization: {
        label: "Dual SVM Objective",
        formula: "L_D = \\sum_{n} \\alpha_n - \\frac{1}{2} \\sum_{n,m} \\alpha_n \\alpha_m t_n t_m k(x_n, x_m)",
        note: "Dual optimization problem subject to box constraints and KKT complementary slackness [@cortes1995svm; @bishop2006prml].",
        citations: ["cortes1995svm", "bishop2006prml"]
      }
    },
    {
      id: "step-rbf-kernel",
      title: "Non-Linear RBF Kernels & Lengthscale",
      body: "Switch to the RBF kernel and adjust the lengthscale ell. A small lengthscale creates localized islands around individual points, while a larger lengthscale produces smooth global boundaries. Watch how kernel similarity peaks decay with Euclidean distance.",
      tryPrompt: "Switch to RBF kernel and adjust lengthscale ell.",
      whyExplanation: "Lengthscale ell controls the spatial reach of kernel similarity bumps, determining model capacity and smoothness.",
      takeaway: "Kernel bandwidth directly trades off function smoothness against local fitting flexibility.",
      visibleControls: ["kernelType", "ell"],
      microCheck: {
        question: "What does decreasing kernel lengthscale ell do to decision boundaries?",
        options: [
          "Creates localized islands around individual points",
          "Makes the decision boundary perfectly linear",
          "Drives all dual multipliers to zero",
          "Removes noise from the dataset"
        ],
        correctIndex: 0,
        hint: "Smaller lengthscale sharpens similarity peaks locally.",
        explanation: "Decreasing ell concentrates kernel similarity, creating localized decision islands around points."
      },
      goal: {
        prompt: "Switch to RBF kernel and set ell >= 1.0.",
        check: (_sim: LabM4Sim, params: LabParams) => String(params.kernelType ?? "rbf") === "rbf" && Number(params.ell ?? 1.0) >= 1.0,
        progressText: (_sim: LabM4Sim, params: LabParams) => `ell = ${Number(params.ell ?? 1.0).toFixed(2)}`
      },
      bridgePages: [
        {
          id: "bridge-rbf-rvm",
          kicker: "Concept Bridge",
          title: "Pivoting from Geometric Margin to Probabilistic ARD",
          body: "While SVMs enforce geometric margins via quadratic programming, Bayesian kernel models like RVMs achieve extreme sparsity using Automatic Relevance Determination.",
          callout: "ARD replaces box constraints with hierarchical Gaussian precisions."
        }
      ],
      formalization: {
        label: "RBF Kernel Definition",
        formula: "k(x, x') = \\exp\\left(-\\frac{\\|x - x'\\|^2}{2\\ell^2}\\right)",
        note: "Radial Basis Function kernel governing localized feature space inner products [@bishop2006prml].",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-rvm-ard",
      title: "Relevance Vector Machine & Weight Pruning",
      body: "Switch to the RVM view. The top panel shows the predictive mean and uncertainty band over noisy sine data, highlighting retained relevance vectors. The bottom bar chart shows precision values alpha_i shooting toward infinity for pruned centers, achieving over 50% sparsity.",
      tryPrompt: "Switch to RVM view and inspect relevance vector sparsity.",
      whyExplanation: "ARD provides a fully probabilistic alternative to SVMs, eliminating the need to cross-validate penalty parameter C.",
      takeaway: "Hierarchical Gaussian priors automatically eliminate redundant basis functions during marginal likelihood maximization.",
      visibleControls: ["view", "ell"],
      goal: {
        prompt: "Switch view to rvm.",
        check: (_sim: LabM4Sim, params: LabParams) => String(params.view ?? "svm") === "rvm",
        progressText: (_sim: LabM4Sim, params: LabParams) => `view = ${String(params.view ?? "svm")}`
      },
      bridgePages: [
        {
          id: "bridge-rvm-gp",
          kicker: "Concept Bridge",
          title: "Pivoting to Nonparametric Function-Space Priors",
          body: "Having explored parametric kernel sparsity in RVMs, we now transition to Gaussian Processes, which place exact distributions directly over functions using Cholesky covariance.",
          callout: "GPs condition directly on function values across continuous space."
        }
      ],
      formalization: {
        label: "RVM Hierarchical Prior",
        formula: "p(t|w, \\sigma^2) = \\mathcal{N}(t | \\Phi w, \\sigma^2 I)",
        note: "RVM hierarchical prior structure yielding automatic relevance determination [@tipping2001rvm].",
        citations: ["tipping2001rvm"]
      }
    },
    {
      id: "step-gp-regression",
      title: "Gaussian Process Regression & Cholesky Posterior",
      body: "In the Gaussian Process view, drag any training observation vertically to see real-time Cholesky re-solves. Observe how the plus-minus 2 sigma uncertainty tube collapses tightly near observations and blooms in unobserved gaps, accompanied by 3 smooth correlated function draws.",
      tryPrompt: "Switch to GP view and drag training points vertically.",
      whyExplanation: "Gaussian Processes provide rigorous epistemic uncertainty quantification essential for safe robotics and Bayesian Optimization ([Lab 2.5](#lab=pareto-bayesian-opt-operators)).",
      takeaway: "Exact Cholesky GP regression yields analytical posterior distributions with precise uncertainty bounds over function space.",
      visibleControls: ["view", "gpKernel", "signalVar", "sigmaN"],
      goal: {
        prompt: "Switch view to gp.",
        check: (_sim: LabM4Sim, params: LabParams) => String(params.view ?? "svm") === "gp",
        progressText: (_sim: LabM4Sim, params: LabParams) => `view = ${String(params.view ?? "svm")}`
      },
      bridgePages: [
        {
          id: "bridge-gp-conclusion",
          kicker: "Concept Bridge",
          title: "Conclusion & Foundation for Bayesian Optimization",
          body: "Having mastered kernel duality, ARD sparsity, and GP uncertainty, you are fully prepared for active learning and Bayesian Optimization operators.",
          callout: "Uncertainty tubes drive acquisition functions in active search."
        }
      ],
      formalization: {
        label: "GP Predictive Posterior",
        formula: "f_* | X, y, X_* \\sim \\mathcal{N}(K_* K_y^{-1} y, K_{**} - K_* K_y^{-1} K_*^T)",
        note: "Exact GP predictive posterior mean and covariance via Cholesky decomposition [@rasmussen2006gp].",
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
        "Points lying inside the decision boundary with zero dual multiplier",
        "Points with positive dual multipliers lying on or inside the margin",
        "Points located infinitely far from the separating hyperplane",
        "Points whose labels are randomly flipped during training"
      ],
      correctIndex: 1,
      hint: "KKT conditions dictate that only boundary and slack points have non-zero multipliers.",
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
        "By setting all weights equal to 1.0",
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
      question: "What is the primary computational bottleneck of exact Gaussian Process regression for N training points?",
      options: [
        "Cubic cost of Cholesky factorization of the covariance matrix",
        "Linear storage for model weights",
        "Quadratic training data loading time",
        "Exponential combinatorial search over feature subsets"
      ],
      correctIndex: 0,
      hint: "Look at matrix factorization cost for N x N covariance matrices.",
      explanation: "Exact GP training requires Cholesky decomposition of an N x N covariance matrix, scaling as cubic time complexity."
    }
  ],

  diveDeeper: [
    {
      id: "dd-mercer-kkt",
      title: "Mercer's Theorem & Dual KKT Derivation",
      category: "theory",
      markdown: "Mercer's theorem guarantees that any continuous, symmetric, positive semi-definite kernel function can be expanded as an inner product in a Hilbert space. By formulating the primal soft-margin SVM Lagrangian with slack variables and dual multipliers, KKT complementary slackness conditions reveal why sparsity emerges naturally.",
      formula: "k(x, x') = \\sum_i \\phi_i(x) \\phi_i(x')",
      citations: ["cortes1995svm", "bishop2006prml"]
    },
    {
      id: "dd-rvm-vs-svm",
      title: "Why RVMs Achieve Sparser Solutions than SVMs",
      category: "theory",
      markdown: "While SVM support vector counts typically scale linearly with dataset size N, RVMs utilize independent Gaussian priors over each weight with individual precision hyperparameters. Maximizing the marginal likelihood over precisions causes most values to diverge to infinity, effectively pruning those basis functions entirely.",
      formula: "p(w|\\alpha) = \\prod_i \\mathcal{N}(0, \\alpha_i^{-1})",
      citations: ["tipping2001rvm", "bishop2006prml"]
    },
    {
      id: "dd-gp-cholesky",
      title: "GP Cholesky Cost, Kernel Smoothness & Differentiability",
      category: "systems",
      markdown: "Exact GP regression requires solving linear systems via Cholesky decomposition, demanding cubic compute and quadratic storage. Furthermore, kernel choice dictates sample path properties: the RBF kernel yields infinitely differentiable smooth paths, whereas Matérn kernels yield k-times differentiable paths.",
      formula: "L L^T = K + \\sigma_n^2 I",
      citations: ["rasmussen2006gp"]
    }
  ],

  getHud: (sim: LabM4Sim, params: LabParams, stepIndex: number, time: number): HudMetric[] => {
    const p = toSimParams(params);
    const view = String(params.view ?? "svm");
    if (view === "svm") {
      const svmRes = computeDualSvm(p);
      return [
        { label: "Active View", value: "SVM Dual" },
        { label: "Kernel", value: (p.kernelType ?? "rbf").toUpperCase() },
        { label: "Penalty C", value: (p.C ?? 5.0).toFixed(1) },
        { label: "Support Vecs", value: `${svmRes.supportVectorIndices.length}` },
        { label: "Margin", value: svmRes.marginWidth.toFixed(2) }
      ];
    } else if (view === "rvm") {
      const rvmRes = computeRvmArd(p);
      return [
        { label: "Active View", value: "RVM ARD" },
        { label: "Lengthscale", value: (p.ell ?? 1.0).toFixed(2) },
        { label: "Relevance", value: `${rvmRes.activeMask.filter(Boolean).length}` },
        { label: "Pruned %", value: `${(rvmRes.prunedFraction * 100).toFixed(0)}%` },
        { label: "LML Status", value: "Optimal" }
      ];
    } else {
      const gpRes = computeGpRegression({ ...p, trainPoints: sim.trainPoints });
      return [
        { label: "Active View", value: "GP Cholesky" },
        { label: "GP Kernel", value: p.kernelType ?? "rbf" },
        { label: "Train Pts", value: `${sim.trainPoints.length}` },
        { label: "Signal Var", value: (p.signalVar ?? 1.0).toFixed(2) },
        { label: "LML Score", value: gpRes.logMarginalLikelihood.toFixed(1) }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM4Sim>) => {
    const sim = state.sim;
    const params = state.params;
    const p = toSimParams(params);
    const view = String(params.view ?? "svm");
    ctx.clearRect(safe.x, safe.y, safe.w, safe.h);

    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, view === "svm" ? "Dual SVM Classification & Margin" : view === "rvm" ? "RVM Predictive Mean & Relevance Vectors" : "GP Posterior Mean & Uncertainty Tube", undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, view === "svm" ? "Dual Multipliers Alpha" : view === "rvm" ? "ARD Precisions Alphas" : "Correlated Function Draws (Samples)", undefined, PALETTE.purple);

    const pLeft = left;
    const pRight = right;

    if (view === "svm") {
      const svmRes = computeDualSvm(p);

      const gridRes = 21;
      const cellW = pLeft.w / gridRes;
      const cellH = pLeft.h / gridRes;
      for (let gy = 0; gy < gridRes; gy++) {
        for (let gx = 0; gx < gridRes; gx++) {
          const gridIdx = gy * gridRes + gx;
          const score = svmRes.decisionGrid[gridIdx]?.score ?? 0;
          const cx = pLeft.x + (gx + 0.5) * cellW;
          const cy = pLeft.y + (gy + 0.5) * cellH;

          let cellColor = score > 0 ? "rgba(42, 120, 214, 0.12)" : "rgba(235, 104, 52, 0.12)";
          if (Math.abs(score) <= 0.18) {
            cellColor = "rgba(15, 23, 42, 0.25)";
          } else if (Math.abs(score) <= 1.0) {
            cellColor = score > 0 ? "rgba(42, 120, 214, 0.22)" : "rgba(235, 104, 52, 0.22)";
          }

          ctx.fillStyle = cellColor;
          ctx.fillRect(cx - cellW * 0.5, cy - cellH * 0.5, cellW, cellH);
        }
      }

      svmRes.dataset.forEach((pt: { x: [number, number]; y: number }, i: number) => {
        const px = pLeft.x + ((pt.x[0] + 2.5) / 5) * pLeft.w;
        const py = pLeft.y + (1 - (pt.x[1] + 2.5) / 5) * pLeft.h;
        const isSupport = svmRes.supportVectorIndices.includes(i);
        const boundSupportIndices = svmRes.supportVectorIndices.filter(idx => !svmRes.marginSupportIndices.includes(idx));
        const isBound = boundSupportIndices.includes(i);

        ctx.fillStyle = pt.y > 0 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, isSupport ? 8 : 5, 0, 2 * Math.PI);
        ctx.fill();

        if (isSupport) {
          ctx.strokeStyle = isBound ? PALETTE.orange : PALETTE.ink;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, 11, 0, 2 * Math.PI);
          ctx.stroke();
        }
      });

      const barW = (pRight.w - 40) / svmRes.dataset.length;
      svmRes.dataset.forEach((_, i) => {
        const aVal = svmRes.alphas[i];
        const barH = (aVal / Math.max(0.01, p.C ?? 5.0)) * (pRight.h - 60);
        const bx = pRight.x + 20 + i * barW;
        const by = pRight.y + pRight.h - 30 - barH;

        ctx.fillStyle = svmRes.supportVectorIndices.includes(i) ? PALETTE.blue : PALETTE.mute;
        ctx.fillRect(bx + 2, by, barW - 4, barH);
      });

      drawPillRow(
        ctx,
        [
          { text: `Kernel: ${p.kernelType}` },
          { text: `C: ${(p.C ?? 5.0).toFixed(1)}` },
          { text: `Margin: ${svmRes.marginWidth.toFixed(2)}` }
        ],
        pLeft.x + 12,
        pLeft.y + 8,
        Math.max(60, pLeft.w - 24),
        { align: "left" }
      );
    } else if (view === "rvm") {
      const rvmRes = computeRvmArd(p);

      ctx.fillStyle = "rgba(42, 120, 214, 0.12)";
      ctx.beginPath();
      const upperBand = rvmRes.predictiveMean.map((m, i) => m + 2 * (rvmRes.predictiveStd[i] ?? 0.1));
      const lowerBand = rvmRes.predictiveMean.map((m, i) => m - 2 * (rvmRes.predictiveStd[i] ?? 0.1));

      upperBand.forEach((ub, i) => {
        const x = pLeft.x + (i / (upperBand.length - 1)) * pLeft.w;
        const y = pLeft.y + pLeft.h * 0.5 - ub * 60;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = lowerBand.length - 1; i >= 0; i--) {
        const lb = lowerBand[i];
        const x = pLeft.x + (i / (lowerBand.length - 1)) * pLeft.w;
        const y = pLeft.y + pLeft.h * 0.5 - lb * 60;
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      rvmRes.predictiveMean.forEach((m, i) => {
        const x = pLeft.x + (i / (rvmRes.predictiveMean.length - 1)) * pLeft.w;
        const y = pLeft.y + pLeft.h * 0.5 - m * 60;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      rvmRes.xTrain.forEach((xt: number, j: number) => {
        const tt = rvmRes.tTrain[j];
        const isActive = Boolean(rvmRes.activeMask[j + 1]);
        const rx = pLeft.x + ((xt + 1) / 2) * pLeft.w;
        const ry = pLeft.y + pLeft.h * 0.5 - tt * 60;

        ctx.fillStyle = isActive ? PALETTE.blue : PALETTE.mute;
        ctx.beginPath();
        ctx.arc(rx, ry, isActive ? 7 : 4, 0, 2 * Math.PI);
        ctx.fill();

        if (isActive) {
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(rx, ry, 10, 0, 2 * Math.PI);
          ctx.stroke();
        }
      });

      const rBarW = (pRight.w - 40) / rvmRes.finalAlphas.length;
      rvmRes.finalAlphas.forEach((prec, i) => {
        const isPruned = prec > 1000;
        const barH = isPruned ? pRight.h - 50 : 25;
        const bx = pRight.x + 20 + i * rBarW;
        const by = pRight.y + pRight.h - 30 - barH;

        ctx.fillStyle = isPruned ? PALETTE.orange : PALETTE.blue;
        ctx.fillRect(bx + 2, by, rBarW - 4, barH);
      });

      drawPillRow(
        ctx,
        [
          { text: `Lengthscale: ${(p.ell ?? 1.0).toFixed(2)}` },
          { text: `Relevance: ${rvmRes.activeMask.filter(Boolean).length}` },
          { text: `Pruned: ${(rvmRes.prunedFraction * 100).toFixed(0)}%` }
        ],
        pLeft.x + 12,
        pLeft.y + 8,
        Math.max(60, pLeft.w - 24),
        { align: "left" }
      );
    } else {
      const gpRes = computeGpRegression({ ...p, trainPoints: sim.trainPoints });

      ctx.fillStyle = "rgba(42, 120, 214, 0.15)";
      ctx.beginPath();
      const upper = gpRes.posteriorMean.map((m, i) => m + 2 * (gpRes.posteriorStd[i] ?? 0.1));
      const lower = gpRes.posteriorMean.map((m, i) => m - 2 * (gpRes.posteriorStd[i] ?? 0.1));

      upper.forEach((ub, i) => {
        const x = pLeft.x + ((gpRes.grid[i] + 3) / 6) * pLeft.w;
        const y = pLeft.y + pLeft.h * 0.5 - ub * 70;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = lower.length - 1; i >= 0; i--) {
        const lb = lower[i];
        const x = pLeft.x + ((gpRes.grid[i] + 3) / 6) * pLeft.w;
        const y = pLeft.y + pLeft.h * 0.5 - lb * 70;
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      gpRes.posteriorMean.forEach((m, i) => {
        const x = pLeft.x + ((gpRes.grid[i] + 3) / 6) * pLeft.w;
        const y = pLeft.y + pLeft.h * 0.5 - m * 70;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      sim.trainPoints.forEach((pt: { x: number; y: number }, i: number) => {
        const hx = pLeft.x + ((pt.x + 3) / 6) * pLeft.w;
        const hy = pLeft.y + pLeft.h * 0.5 - pt.y * 70;
        const isFocused = isHandleFocused(state, `gp-pt-${i}`);

        drawDragHandle(ctx, { id: `gp-pt-${i}`, x: hx, y: hy, radius: 12 }, {
          accent: isFocused ? PALETTE.blue : PALETTE.mute,
          hovered: state.hoveredHandle === `gp-pt-${i}`,
          active: state.activeHandle === `gp-pt-${i}`
        });
      });

      const sampleColors = [PALETTE.blue, PALETTE.orange, PALETTE.ink];
      gpRes.samples.forEach((samplePath, sIdx) => {
        ctx.strokeStyle = sampleColors[sIdx % sampleColors.length];
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        samplePath.forEach((val, i) => {
          const x = pRight.x + (i / (samplePath.length - 1)) * pRight.w;
          const y = pRight.y + pRight.h * 0.5 - val * 65;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });

      drawPillRow(
        ctx,
        [
          { text: `Kernel: ${p.kernelType}` },
          { text: `Lengthscale: ${(p.ell ?? 1.0).toFixed(2)}` },
          { text: `Noise sigma: ${(p.sigmaN ?? 0.05).toFixed(3)}` }
        ],
        pLeft.x + 12,
        pLeft.y + 8,
        Math.max(60, pLeft.w - 24),
        { align: "left" }
      );
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM4Sim>): DragHandle[] => {
    const view = String(state.params.view ?? "svm");
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const pLeft = panels.left;
    const handles: DragHandle[] = [];

    if (view === "gp") {
      state.sim.trainPoints.forEach((pt: { x: number; y: number }, i: number) => {
        const hx = pLeft.x + (pt.x * 0.5 + 0.5) * pLeft.w;
        const hy = pLeft.y + pLeft.h * 0.5 - pt.y * 70;
        handles.push({
          id: `gp-pt-${i}`,
          x: hx,
          y: hy,
          radius: 12,
          label: `Point ${i + 1}`
        });
      });
    } else {
      handles.push({
        id: "m4-stage",
        x: pLeft.x + pLeft.w * 0.5,
        y: pLeft.y + pLeft.h * 0.5,
        radius: 12,
        label: "M.4 Stage"
      });
    }
    return handles;
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM4Sim) {
    if (!handleId.startsWith("gp-pt-")) return;
    const idx = parseInt(handleId.replace("gp-pt-", ""), 10);
    if (isNaN(idx) || idx < 0 || idx >= sim.trainPoints.length) return;

    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const pLeft = panels.left;
    const newY = clamp((pLeft.y + pLeft.h * 0.5 - ctx.y) / 70, -0.9, 0.9);
    sim.trainPoints[idx] = { ...sim.trainPoints[idx], y: newY };
  },

  Inspector: LabM4Inspector
};

