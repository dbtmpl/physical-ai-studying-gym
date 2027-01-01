import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeProtoNetAndMaml } from "../../sim/rlMetaLlmCore";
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

export interface LabR3Sim {
  view: "protonet" | "maml";
  supportSpread: number;
  queryX: number;
  queryY: number;
  innerLr: number;
  innerSteps: number;
  useSecondOrder: boolean;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "protonet",
  supportSpread: 0.45,
  queryX: 0.15,
  queryY: 0.2,
  innerLr: 0.25,
  innerSteps: 2,
  useSecondOrder: true
};

const PROTO_DOMAIN_MIN = -2.6;
const PROTO_DOMAIN_MAX = 2.6;
const PROTO_DOMAIN_SPAN = PROTO_DOMAIN_MAX - PROTO_DOMAIN_MIN;

function toSimParams(params: LabParams): LabR3Sim {
  const viewRaw = String(params.view ?? "protonet");
  const view: "protonet" | "maml" = viewRaw === "maml" ? "maml" : "protonet";
  const supportSpread = clamp(Number(params.supportSpread ?? 0.45), 0.15, 0.95);
  const queryX = clamp(Number(params.queryX ?? 0.15), -1.8, 1.8);
  const queryY = clamp(Number(params.queryY ?? 0.2), -1.8, 1.8);
  const innerLr = clamp(Number(params.innerLr ?? 0.25), 0.05, 0.35);
  const innerSteps = clamp(Math.round(Number(params.innerSteps ?? 2)), 1, 5);
  const useSecondOrder = Boolean(params.useSecondOrder ?? true);

  const lastParamsKey = `${view}|${supportSpread.toFixed(3)}|${queryX.toFixed(3)}|${queryY.toFixed(3)}|${innerLr.toFixed(3)}|${innerSteps}|${useSecondOrder}`;
  return {
    view,
    supportSpread,
    queryX,
    queryY,
    innerLr,
    innerSteps,
    useSecondOrder,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabR3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getInnerPlotRect(inner: { x: number; y: number; w: number; h: number }) {
  const padX = inner.w < 260 ? 6 : 12;
  const topPad = inner.h < 140 ? 2 : 8;
  const botPad = inner.h < 140 ? 2 : 10;
  return {
    plotX: inner.x + padX,
    plotY: inner.y + topPad,
    plotW: Math.max(40, inner.w - padX * 2),
    plotH: Math.max(36, inner.h - topPad - botPad)
  };
}

function estimateInnerBox(panel: { x: number; y: number; w: number; h: number }) {
  const headerH = panel.h < 148 ? (panel.h < 120 ? 19 : 22) : panel.w < 460 ? 30 : 34;
  const pad = panel.h < 148 ? (panel.h < 120 ? 6 : 8) : panel.w < 460 ? 10 : 12;
  return {
    x: panel.x + pad,
    y: panel.y + headerH,
    w: Math.max(40, panel.w - pad * 2),
    h: Math.max(36, panel.h - headerH - pad)
  };
}

const LabR3Inspector: React.FC<LabInspectorProps<LabR3Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "protonet", label: "ProtoNet View" },
        { key: "maml", label: "MAML View" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 10px",
              borderRadius: "6px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.view === v.key ? PALETTE.blue : PALETTE.soft,
              color: p.view === v.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          v.label
        )
      )
    ),
    p.view === "protonet"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Support Spread: ${p.supportSpread.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.15,
              max: 0.95,
              step: 0.05,
              value: p.supportSpread,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("supportSpread", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Query X Pos: ${p.queryX.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: -1.8,
              max: 1.8,
              step: 0.05,
              value: p.queryX,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("queryX", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Query Y Pos: ${p.queryY.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: -1.8,
              max: 1.8,
              step: 0.05,
              value: p.queryY,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("queryY", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Inner LR: ${p.innerLr.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 0.35,
              step: 0.02,
              value: p.innerLr,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("innerLr", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Inner Steps: ${p.innerSteps}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 5,
              step: 1,
              value: p.innerSteps,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("innerSteps", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", gap: "8px" } },
            React.createElement("input", {
              type: "checkbox",
              checked: p.useSecondOrder,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("useSecondOrder", e.target.checked),
              id: "sec-order-chk"
            }),
            React.createElement("label", { htmlFor: "sec-order-chk", style: { color: PALETTE.ink, cursor: "pointer" } }, "Use Second-Order Hessian")
          )
        )
  );
};

export const labR3MetaProtoNetMaml: LabDefinition<LabR3Sim> = {
  slug: "meta-learning-protonet-maml-bilevel",
  code: "R.3",
  pillarId: "rl_sequential",
  title: "Meta-Learning: ProtoNets, MAML & Bilevel Adaptation",
  shortTitle: "ProtoNets & MAML",
  subtitle: "Explore few-shot metric spaces with Prototypical Networks and gradient-based bilevel meta-learning with MAML.",
  tags: ["ML Theory", "ML Architecture", "Foundational"],
  previewKind: "meta-maml",
  controlsSummary: "Toggle between Prototypical Networks and MAML views, tune support cluster spread, query coordinates, inner learning rates, and second-order Hessians.",
  landmarkPapers: ["snell2017protonet", "finn2017maml", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabR3Sim => toSimParams(params),
  resetSim: (sim: LabR3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "proto-tight",
      label: "Proto Tight Clusters",
      description: "Compact support clusters with clear Voronoi decision boundaries and high classification confidence.",
      params: { view: "protonet", supportSpread: 0.2, queryX: 0.15, queryY: 0.2 }
    },
    {
      id: "proto-noisy",
      label: "Proto Noisy Overlap",
      description: "Wide support dispersion causing overlapping Voronoi basins and ambiguous query classification.",
      params: { view: "protonet", supportSpread: 0.85, queryX: -0.3, queryY: 0.1 }
    },
    {
      id: "maml-second-order",
      label: "MAML Second Order",
      description: "Bilevel optimization leveraging exact Hessian vector products for rapid task adaptation.",
      params: { view: "maml", innerSteps: 2, useSecondOrder: true, innerLr: 0.25 }
    },
    {
      id: "maml-fomaml",
      label: "FOMAML First Order",
      description: "First-order MAML approximation dropping second-order Hessian terms for faster scaling.",
      params: { view: "maml", innerSteps: 3, useSecondOrder: false, innerLr: 0.2 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "ProtoNets", value: "protonet" },
        { label: "MAML Bilevel", value: "maml" }
      ]
    },
    {
      kind: "slider",
      key: "supportSpread",
      label: "Support Spread",
      min: 0.15,
      max: 0.95,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "protonet") === "protonet"
    },
    {
      kind: "slider",
      key: "queryX",
      label: "Query X Pos",
      min: -1.8,
      max: 1.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "protonet") === "protonet"
    },
    {
      kind: "slider",
      key: "queryY",
      label: "Query Y Pos",
      min: -1.8,
      max: 1.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "protonet") === "protonet"
    },
    {
      kind: "slider",
      key: "innerLr",
      label: "Inner LR",
      min: 0.05,
      max: 0.35,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "protonet") === "maml"
    },
    {
      kind: "slider",
      key: "innerSteps",
      label: "Inner Steps",
      min: 1,
      max: 5,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "protonet") === "maml"
    },
    {
      kind: "toggle",
      key: "useSecondOrder",
      label: "Second-Order Hessian",
      onLabel: "Exact H-Vector",
      offLabel: "FOMAML",
      visibleWhen: (p: LabParams) => String(p.view ?? "protonet") === "maml"
    }
  ],

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: ProtoNets & MAML",
      body: "Imagine a search-and-rescue robot entering an unfamiliar canyon where it must recognize three brand-new terrain hazards after seeing only four labeled snapshots of each. Standard neural networks need thousands of examples per class and crumble on just four. In this lab, you will explore **meta-learning** (\"learning to learn\"): first classifying new categories with zero weight updates via **Prototypical Networks**, then optimizing shared starting weights for rapid gradient adaptation via **MAML**.",
      callout: "Explore few-shot metric spaces with Prototypical Networks and gradient-based bilevel meta-learning with MAML.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Few-Shot Episodes",
      title: "1. Learning to Classify from Four Snapshots",
      body: "Instead of memorizing one fixed dataset, meta-learning rehearses across many tiny **episodes** that mimic an $N$-way $K$-shot test (`3`-way `4`-shot here: `3` classes with `4` labeled examples each). The labeled snapshots form the **support set** (colored dots on the left: blue Class 0, green Class 1, red Class 2), while the unlabeled test item is the **query point** (the draggable orange star).\n\nShaded regions mark class ownership around white-centered diamond centers, and right bars show predicted probabilities summing to `100%` (`78.7%` for Class 2 right now). Extending Bayesian generalization from [Lab M.3](#lab=bias-variance-evidence-laplace), next we see how Prototypical Networks classify that star instantly.",
      callout: "Episodic training prepares a model for few-shot deployment by practicing on tiny support-and-query tasks.",
      presetPatch: { view: "protonet", supportSpread: 0.45, queryX: 0.15, queryY: 0.2 }
    },
    {
      id: "intro-2",
      kicker: "Metric Prototyping",
      title: "2. Prototypical Networks & Voronoi Partitions",
      body: "Slide 1 laid out four support snapshots for each of three classes beside one unlabeled orange query star. **Prototypical Networks (`ProtoNets`)** classify that star immediately without retraining weights. First, for each class $k$, the network averages its $K$ support embeddings into one representative point $c_k = \\frac{1}{K}\\sum_{j=1}^K x_{k,j}$, drawn as a white-centered diamond called a **class prototype**.\n\nNext, `ProtoNets` score the query embedding $x_q$ by negative squared Euclidean distance through a **softmax**: $p(y = k \\mid x_q) = \\frac{\\exp(-\\|x_q - c_k\\|^2)}{\\sum_{k'} \\exp(-\\|x_q - c_{k'}\\|^2)}$. Gut-check the geometry: sitting right on prototype $c_k$ gives distance `0` (maximum score $\\exp(0) = 1$), while moving farther away decays exponentially.\n\nAt `(-0.5, -0.5)` inside the compact blue cluster, proximity gives Class 0 `88.9%` probability (`5.3%` Class 1, `5.8%` Class 2). The colored zones form a **Voronoi partition**, splitting the plane along straight perpendicular bisectors into cells closest to each prototype. Next, we tackle control tasks that require updating parameters directly.",
      callout: "Averaging each class's support examples into one prototype turns few-shot classification into nearest-centroid geometry.",
      presetPatch: { view: "protonet", supportSpread: 0.2, queryX: -0.5, queryY: -0.5 }
    },
    {
      id: "intro-3",
      kicker: "Task Anisotropy",
      title: "3. Why Joint Average Initialization Fails",
      body: "Slides 1 and 2 handled few-shot classification by averaging embeddings without changing weights. Robotics control often needs fast parameter adaptation $\\theta$ to new payload masses or friction instead. In this newly switched **MAML Bilevel** view, the left `[-2, 2]` parameter box holds three task optima $\\theta_i^*$ (`Task 0` blue, `Task 1` green, `Task 2` red), while right bars compare post-adaptation loss.\n\nTry the naive approach first: **joint pretraining** ($\\min_\\theta \\sum_i \\mathcal{L}_i(\\theta)$), which learns one compromise vector minimizing average static loss. Why does that compromise adapt so poorly here? Each task forms an **anisotropic valley**, steep along one axis and flat along another like a narrow canyon.\n\nMinimizing static average loss parks weights where steep axes tug against each other. Follow the orange dashed paths on screen: after `1` gradient step from that compromise, every task stalls far from its colored target, leaving high `Joint Adapted Loss`. Next, MAML optimizes the start point specifically for fast adaptation.",
      callout: "Pooling conflicting tasks into one average parameter setting balances average loss rather than optimizing fast adaptability.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: false, innerLr: 0.1 }
    },
    {
      id: "intro-4",
      kicker: "Bilevel Optimization",
      title: "4. Model-Agnostic Meta-Learning (MAML)",
      body: "Slide 3 showed why a static compromise start adapts slowly inside conflicting task valleys. **Model-Agnostic Meta-Learning (`MAML`)** reframes the goal as a **bilevel (two-loop) optimization**: instead of asking which weights $\\theta$ score well right now, `MAML` asks which $\\theta$ lands closest to every task's optimum *after* $K$ gradient steps.\n\nIn the **inner loop**, each task $i$ starts from shared purple `Meta Init` $\\theta$ and takes $K$ fast steps on its support loss with inner step size $\\alpha$: $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$. In the **outer loop**, `MAML` minimizes post-adaptation query loss $\\min_\\theta \\sum_i \\mathcal{L}_i^{\\mathrm{qry}}(\\theta_i')$ across all tasks. (Gut check: at $\\alpha = 0$ or $K = 0$, the inner step disappears and `MAML` collapses back to naive joint pretraining!)\n\nOn screen now, solid blue `MAML` paths leave purple `Meta Init` and dive straight toward all three targets, cutting adapted loss to less than half of the orange dashed joint paths. Next, we inspect the curvature hidden inside that outer update.",
      callout: "MAML places the shared purple Meta Init point where just a few inner steps carry weights directly into every task optimum.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: true, innerLr: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Hessian Approximations",
      title: "5. Second-Order Hessians vs FOMAML",
      body: "Slide 4 updated purple `Meta Init` $\\theta$ to cut query loss *after* an inner step $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$. Because $\\theta_i'$ itself contains a gradient of $\\theta$, differentiating back to $\\theta$ by the chain rule introduces a **Hessian curvature factor**: $\\nabla_\\theta \\mathcal{L}_i^{\\mathrm{qry}}(\\theta_i') = \\nabla_{\\theta_i'} \\mathcal{L}_i^{\\mathrm{qry}}(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$, where $\\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}}$ is the second-derivative matrix measuring how sharply each bowl bends.\n\nThis creates a sharp accuracy-versus-compute tradeoff. **Exact Second-Order MAML** keeps this curvature factor via fast Hessian-vector products, guiding `Meta Init` accurately across steep anisotropic valleys.\n\n**First-Order MAML (`FOMAML`)** drops the Hessian term ($I - \\alpha \\nabla^2 \\mathcal{L} \\approx I$) to save memory and runtime, risking a shifted start on asymmetric bowls. This fast adaptation connects directly to policy learning in [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic), and now you will test both methods yourself.",
      callout: "Exact second-order MAML accounts for how shifting $\\theta$ twists the inner gradient, while FOMAML drops curvature for speed.",
      presetPatch: { view: "maml", innerSteps: 3, useSecondOrder: false, innerLr: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Tighten ProtoNet Support Dispersion",
      body: "Slides 1 and 2 showed how ProtoNets average `4` support snapshots per class into white-centered diamond prototypes (`C0 Proto`, `C1 Proto`, `C2 Proto`). Right now at wide cluster dispersion (`Support Spread = 0.85`), those four support points scatter widely, pulling each diamond away from its true class center (an estimator sampling artifact, even though the underlying true class centers have not moved).\n\nA colleague argues that averaging `4` support points per class is already enough to cancel intra-class noise, so changing cluster dispersion barely alters prototype positions or Voronoi boundaries. Test that claim on the live 2D embedding map by finding a compact support regime where prototype jitter disappears and Voronoi cells stabilize.",
      tryPrompt: "Test whether averaging `4` noisy shots suffices by finding a compact support-cluster regime in ProtoNet view where prototype jitter vanishes and Voronoi boundaries stabilize.",
      presetPatch: { view: "protonet", supportSpread: 0.85, queryX: 0.15, queryY: 0.2 },
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "You just refuted the colleague's claim by observing finite-sample prototype variance. Because each diamond centroid averages only $K = 4$ noisy support vectors, its covariance equals $\\frac{\\sigma^2}{4} I$, so large intra-class spread $\\sigma$ visibly jitters centroids and tilts the perpendicular-bisector Voronoi walls. Compressing the support clusters pulls every diamond back onto its true class center and stabilizes query predictions. In real episodic training, the neural encoder is trained precisely to minimize this intra-class spread $\\sigma$.",
      takeaway: "Compact support clusters shrink prototype estimation variance as sigma squared over K, stabilizing Voronoi boundaries and few-shot query probabilities.",
      goal: {
        prompt: "Establish compact, stable support clusters in ProtoNet view so prototype centroids lock onto their true class centers.",
        hint: "If each prototype $c_k$ is the sample mean of $K = 4$ points with noise variance $\\sigma^2$, how does centroid covariance $\\frac{\\sigma^2}{4}I$ respond when intra-class spread $\\sigma$ changes?",
        check: (sim: LabR3Sim) => sim.view === "protonet" && sim.supportSpread <= 0.3,
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `Support Spread = ${sim.supportSpread.toFixed(2)}, Top Prob = ${(Math.max(...res.queryProbs) * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Prototypical Distance Softmax",
        formula: "p(y = k \\mid x) = \\frac{\\exp(-\\|x - c_k\\|^2)}{\\sum_{k'} \\exp(-\\|x - c_{k'}\\|^2)}",
        citations: ["snell2017protonet", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Under fixed isotropic embedding noise $\\sigma^2$, suppose a field robot collects $K = 16$ labeled snapshots per hazard class instead of $K = 4$. How do the expected squared prototype error $\\mathbb{E}[\\|c_k - \\mu_k\\|^2]$ and typical (RMS) centroid drift change?",
        options: [
          "Expected squared error stays constant because noise $\\sigma^2$ did not change.",
          "Expected squared error drops by `16x`, and RMS centroid drift drops by `4x`.",
          "Expected squared error drops by `4x` (scaling as $d\\sigma^2 / K$), so RMS centroid drift halves (`2x` tighter).",
          "Expected squared error doubles because averaging more points accumulates rounding drift."
        ],
        correctIndex: 2,
        hint: "Compare $d\\sigma^2 / K$ and its square root $\\sqrt{d}\\,\\sigma / \\sqrt{K}$ at $K = 4$ versus $K = 16$; what factor changes?",
        explanation: "Sample-mean variance scales inversely with shot count $K$: quadrupling $K$ from `4` to `16` divides $\\mathbb{E}[\\|c_k - \\mu_k\\|^2] = d\\sigma^2 / K$ by `4`, which cuts the root-mean-square Euclidean distance drift in half ($1/\\sqrt{4} = 1/2$)."
      }
    },
    {
      id: "step-2",
      title: "Voronoi Basin Crossing & Query Confidence",
      body: "Step 1 stabilized the class prototypes. Right now the orange Query star sits almost on the straight Voronoi border between blue Class 0 and green Class 1, producing a nearly tied prediction (`Class 0: 41.2%`, `Class 1: 43.1%`, `Class 2: 15.7%`).\n\nA student inspects that near-50/50 split and claims that because softmax is smooth, moving the query point across the bisector into the blue Class 0 cell will shift confidence only gently by a few percentage points. Test that claim on the live Voronoi plane by placing the query embedding deeply inside the blue Class 0 basin and watching how quickly Class 0 confidence concentrates past `90%`.",
      tryPrompt: "Test how rapidly softmax confidence shifts across a Voronoi boundary by placing the query point deeply inside the blue Class 0 basin.",
      presetPatch: { view: "protonet", supportSpread: 0.25, queryX: 0.15, queryY: -0.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Voronoi Geometry",
          title: "Why Squared Distance Creates Straight Decision Walls",
          body: "In Step 1, you saw straight walls separating the blue, green, and red regions. Why are those boundaries flat lines instead of curved circles when the formula uses *squared* distances? Set the squared distances to two prototypes equal: $\\|x - c_1\\|^2 = \\|x - c_2\\|^2$.\n\nExpanding both sides yields $\\|x\\|^2 - 2 c_1^T x + \\|c_1\\|^2 = \\|x\\|^2 - 2 c_2^T x + \\|c_2\\|^2$. The quadratic $\\|x\\|^2$ terms cancel out identically, leaving the linear hyperplane $2(c_2 - c_1)^T x = \\|c_2\\|^2 - \\|c_1\\|^2$ (the perpendicular bisector between $c_1$ and $c_2$). Next, test how steeply softmax probabilities change when a query crosses that flat wall.",
          callout: "Expanding squared Euclidean distances cancels the quadratic term, leaving straight perpendicular-bisector Voronoi walls."
        }
      ],
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "You just crossed a linear Voronoi bisector and saw exponential softmax sharpening refute the gentle-shift claim. Because ProtoNet logits equal negative squared distances $-\\|x_q - c_k\\|^2$, moving into the Class 0 cell shrinks the Class 0 penalty while inflating the squared penalties to Class 1 and Class 2. Exponentiating that widening logit gap concentrates over `90%` probability onto Class 0 rapidly. The calibration tradeoff is overconfidence: inflating embedding norms scales squared distances quadratically and can make out-of-distribution queries look deceptively certain.",
      takeaway: "Crossing a straight Voronoi bisector widens squared-distance margins, rapidly concentrating softmax probability onto the nearest prototype.",
      goal: {
        prompt: "Reposition the orange Query star deeply inside the blue Class 0 Voronoi basin so Class 0 decisively dominates the prediction.",
        hint: "In $p(y = 0 \\mid x_q) \\propto \\exp(-\\|x_q - c_0\\|^2)$, where in the 2D plane is the squared distance $\\|x_q - c_0\\|^2$ minimized relative to $c_1$ and $c_2$?",
        check: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return sim.view === "protonet" && sim.queryX <= -0.75 && res.queryProbs[0] > 0.55;
        },
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `Class 0 Prob = ${(res.queryProbs[0] * 100).toFixed(1)}%, Class 1 = ${(res.queryProbs[1] * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Voronoi Partition",
        formula: "V_k = \\{x : \\|x - c_k\\|^2 \\le \\|x - c_{k'}\\|^2 \\ \\forall k'\\}",
        citations: ["snell2017protonet", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Suppose an engineer scales every embedding vector (both prototypes $c_k$ and query $x_q$) up by a constant factor of `2x`. A teammate claims both the Voronoi boundaries and the softmax probabilities must stay unchanged because all angles and relative positions are preserved. What actually happens?",
        options: [
          "The straight Voronoi boundaries bend into circles because squared distances are nonlinear.",
          "The Voronoi boundaries stay identical, but every squared distance $\\|2 x_q - 2 c_k\\|^2$ quadruples (`4x`), acting like dividing softmax temperature by `4` and making predictions much sharper.",
          "Both boundaries and softmax probabilities stay strictly unchanged because softmax is scale-invariant.",
          "Probabilities become flatter (closer to uniform `33%`) because larger distances shrink all logits."
        ],
        correctIndex: 1,
        hint: "Compare $-\\|2 x_q - 2 c_k\\|^2$ with $-\\|x_q - c_k\\|^2 / \\tau$; what effective temperature $\\tau$ does scaling embeddings by `2` introduce?",
        explanation: "Because $\\|2 x_q - 2 c_k\\|^2 = 4\\|x_q - c_k\\|^2$, the nearest prototype does not change (so Voronoi walls stay identical), but all logit differences multiply by `4` (equivalent to temperature $\\tau = 1/4$), driving softmax probabilities much closer to `0%` and `100%`."
      }
    },
    {
      id: "step-3",
      title: "Multi-Step Inner Adaptation in MAML",
      body: "Steps 1 and 2 adapted by recomputing centroids without updating weights. Now examine gradient-based adaptation in **MAML Bilevel** view across three conflicting anisotropic task optima (`Task 0` blue, `Task 1` green, `Task 2` red). At `1` inner step, blue MAML paths (`MAML Adapted Loss = 0.274`) beat orange dashed joint pretraining (`Joint Adapted Loss = 0.559`), yet all three blue paths still stop partway to their colored targets.\n\nA teammate conjectures that because both methods use the same inner learning rate (`0.25`), changing the inner-step budget will let joint pretraining catch up to MAML while leaving purple `Meta Init` (`Meta Dist = 0.89`) fixed in place. Test both parts of their conjecture until `MAML Adapted Loss` drops below `0.06`.",
      tryPrompt: "Test the teammate's conjecture in MAML Bilevel view by finding an inner-loop adaptation regime where MAML Adapted Loss drops below `0.06` and checking whether Joint Adapted Loss catches up.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: true, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bilevel Adaptation",
          title: "Optimizing a Starting Point for Fast Gradient Steps",
          body: "In Steps 1 and 2, ProtoNets adapted by recomputing centroids without changing network weights. When tasks have different dynamics or objectives, we instead update weights via gradient descent. Naive multi-task pretraining parks weights at the curvature-weighted average $\\theta_{\\mathrm{joint}} = (\\sum_i H_i)^{-1} \\sum_i H_i \\theta_i^*$, leaving shallow directions far from every optimum.\n\n**MAML** solves a **bilevel objective**: its outer loop positions purple `Meta Init` $\\theta$ specifically so that $K$ inner support steps $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$ land near every task's optimum simultaneously. Next, test how changing the inner-step budget alters both adapted losses and the optimal location of `Meta Init`.",
          callout: "MAML aligns the shared starting point with your exact inner-step budget rather than minimizing static pre-adaptation loss."
        }
      ],
      visibleControls: ["view", "innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "You just refuted both parts of the teammate's conjecture. Giving the inner loop `3` or more steps multiplies each task's error contraction $M_i = (I - \\alpha H_i)^K$, driving `MAML Adapted Loss` below `0.06` (`0.059` at `3` steps) while still beating `Joint Adapted Loss` (`0.130`) by more than two-to-one. Moreover, purple `Meta Init` does NOT stay fixed: because the outer optimum solves $(\\sum_i M_i^T H_i M_i)^{-1} \\sum_i M_i^T H_i M_i \\theta_i^*$, changing $K$ changes $M_i$ and shifts `Meta Dist` inward from `0.89` to `0.47`. The compute tradeoff is storing $K$ unrolled activation graphs in memory during meta-training.",
      takeaway: "Changing the inner step budget reshapes the bilevel contraction matrix M, shifting Meta Init inward and keeping MAML sharply ahead of joint pretraining.",
      goal: {
        prompt: "Reach an inner-loop adaptation regime in MAML Bilevel view where MAML Adapted Loss drops below `0.06` while still beating Joint Adapted Loss.",
        hint: "How does changing the number of inner gradient steps $K$ affect the contraction factor $M_i = (I - \\alpha H_i)^K$ and the outer loop's optimal placement of `Meta Init`?",
        check: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return sim.view === "maml" && sim.innerSteps >= 3 && res.mamlAdaptedLoss < res.jointAdaptedLoss;
        },
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `MAML Loss = ${res.mamlAdaptedLoss.toFixed(3)}, Joint Loss = ${res.jointAdaptedLoss.toFixed(3)}, Meta Dist = ${res.metaInitDistance.toFixed(2)}`;
        }
      },
      formalization: {
        label: "MAML Inner Update",
        formula: "\\theta'_i = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)",
        citations: ["finn2017maml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A quadratic task has steepest curvature eigenvalue $\\lambda_{\\max}(H_i) = 10$ and shallow eigenvalue $\\lambda_{\\min}(H_i) = 1$. An engineer sets MAML's inner step size to $\\alpha = 0.25$ to speed up progress along the shallow axis. Why does inner adaptation blow up along the steep axis?",
        options: [
          "Because $\\alpha = 0.25$ is smaller than $1 / \\lambda_{\\min} = 1.0$, stalling gradient descent.",
          "Because the steep-axis contraction factor $1 - \\alpha \\lambda_{\\max} = 1 - 2.5 = -1.5$ violates $|1 - \\alpha \\lambda_{\\max}| < 1$, causing inner steps to overshoot and diverge exponentially.",
          "Because quadratic bowls require negative learning rates whenever $\\lambda_{\\max} > 1$.",
          "Because MAML's outer loop automatically clamps $\\alpha$ to zero if $\\lambda_{\\max} > \\lambda_{\\min}$."
        ],
        correctIndex: 1,
        hint: "Evaluate the eigenvalue $1 - \\alpha \\lambda_{\\max}$ of the inner update matrix $(I - \\alpha H_i)$ at $\\alpha = 0.25$ and $\\lambda_{\\max} = 10$; is its magnitude less than `1`?",
        explanation: "Gradient descent on a quadratic bowl converges along every eigenvector only when $0 < \\alpha < 2 / \\lambda_{\\max}(H_i) = 0.20$. At $\\alpha = 0.25$, error along the steep eigenvector multiplies by $-1.5$ every inner step, exploding instead of contracting."
      }
    },
    {
      id: "step-4",
      title: "Second-Order Curvature vs FOMAML",
      body: "Step 3 showed how purple `Meta Init` moves as the inner step budget changes. Now test *how* the outer loop differentiates through those inner steps. Right now the solver runs in first-order **FOMAML** mode (`2` inner steps, `Meta Dist = 0.89`), ignoring second-derivative curvature inside the outer meta-gradient.\n\nA colleague claims that on smooth quadratic valleys, dropping the Hessian factor $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$ only changes training speed and still converges to the exact same stationary `Meta Init` coordinates as exact second-order MAML. Test their claim in **MAML Bilevel** view and observe whether `Meta Init` stays put or relocates.",
      tryPrompt: "Falsify the colleague's stationary-point claim in MAML Bilevel view by switching to exact second-order curvature and checking whether Meta Init relocates.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: false, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Bilevel Gradients",
          title: "Hessian-Vector Products vs FOMAML",
          body: "When the outer loop differentiates query loss $\\mathcal{L}_i^{\\mathrm{qry}}(\\theta_i')$ back with respect to starting weights $\\theta$, the chain rule produces $\\nabla_{\\theta_i'} \\mathcal{L}_i^{\\mathrm{qry}} \\cdot (I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$. That second-derivative matrix $\\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}}$ is the **Hessian** of the inner loss, capturing how steep or flat the valley bends along each parameter axis.\n\n**Exact Second-Order MAML** evaluates that matrix-vector product directly via automatic-differentiation **Hessian-vector products** ($O(d)$ memory rather than $O(d^2)$), while **FOMAML** drops the Hessian term entirely. Next, test whether dropping curvature leaves the stationary `Meta Init` point untouched on anisotropic valleys.",
          callout: "Second-order MAML uses Hessian-vector products to capture inner-loop curvature, whereas FOMAML trades curvature fidelity for speed."
        }
      ],
      visibleControls: ["innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "You just refuted the claim that FOMAML shares the exact same stationary point as second-order MAML. On rotated anisotropic quadratic bowls, exact MAML solves $\\sum_i M_i^T H_i M_i (\\theta - \\theta_i^*) = 0$, whereas FOMAML drops the left Jacobian factor $M_i^T$ and solves $\\sum_i H_i M_i (\\theta - \\theta_i^*) = 0$. Restoring exact Hessian-vector curvature re-weights steep versus flat axes properly and pulls purple `Meta Init` cleanly inward from `Meta Dist = 0.89` to `0.75`. The engineering tradeoff is compute and activation-graph VRAM, which is why FOMAML remains popular on giant neural backbones with gentle curvature.",
      takeaway: "Exact second-order meta-gradients capture inner-loop loss curvature through Hessian-vector products, fixing the stationary-point bias of FOMAML on anisotropic tasks.",
      goal: {
        prompt: "Test exact second-order bilevel meta-gradients in MAML Bilevel view to see how inner curvature shifts Meta Init.",
        hint: "In the outer meta-gradient $\\nabla_{\\theta_i'} \\mathcal{L}_i^{\\mathrm{qry}}(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$, which control restores the dropped second-derivative curvature factor?",
        check: (sim: LabR3Sim) => sim.view === "maml" && sim.useSecondOrder === true,
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `Mode: ${sim.useSecondOrder ? "Exact H-Vector" : "FOMAML"}, Meta Dist = ${res.metaInitDistance.toFixed(2)}`;
        }
      },
      formalization: {
        label: "MAML Outer Meta-Gradient",
        formula: "\\nabla_\\theta \\mathcal{L}_i^{\\mathrm{qry}}(\\theta'_i) = \\nabla_{\\theta'_i} \\mathcal{L}_i^{\\mathrm{qry}} \\left( I - \\alpha \\nabla^2_{\\theta} \\mathcal{L}_i^{\\mathrm{sup}} \\right)",
        citations: ["finn2017maml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Suppose all tasks happen to share the exact same *isotropic* Hessian $H_i = c I$ (identical circular bowls). How do the stationary points of exact MAML ($\\sum_i M_i^T H_i M_i(\\theta - \\theta_i^*) = 0$) and FOMAML ($\\sum_i H_i M_i(\\theta - \\theta_i^*) = 0$) compare in that special case?",
        options: [
          "They still diverge strongly because FOMAML never updates $\\theta$ at all.",
          "They coincide identically at the unweighted mean $\\frac{1}{N}\\sum_i \\theta_i^*$, because $H_i = cI$ and $M_i = (1 - \\alpha c)^K I$ are shared scalar multiples of $I$ that factor out of both equations.",
          "Exact MAML collapses to zero while FOMAML diverges to infinity.",
          "FOMAML achieves strictly lower adapted loss than exact MAML on circular bowls."
        ],
        correctIndex: 1,
        hint: "Substitute $H_i = c I$ and $M_i = (1 - \\alpha c)^K I$ into both stationary equations; what happens to the scalar prefactors when you divide them out?",
        explanation: "When every task has the same isotropic curvature $cI$, the matrices $M_i^T H_i M_i = c(1-\\alpha c)^{2K} I$ and $H_i M_i = c(1-\\alpha c)^K I$ are identical scalar multiples across all tasks and cancel out, leaving $\\theta^* = \\frac{1}{N}\\sum_i \\theta_i^*$ for both. FOMAML bias appears specifically when tasks have different or rotated anisotropic curvatures."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Why Outer Loops Must Score Disjoint Query Sets",
      kicker: "Few-Shot Setup",
      question: "A developer simplifies MAML by evaluating the outer meta-loss on the exact same `4`-shot support set $\\mathcal{S}_i$ used in the inner loop instead of holding out a separate query set $\\mathcal{Q}_i$. What failure does this shortcut introduce?",
      options: [
        "The inner gradient $\\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}$ becomes identically zero.",
        "The Hessian matrix becomes strictly diagonal so FOMAML and MAML become identical.",
        "The outer loop rewards memorizing and overfitting the tiny `4`-shot support sample rather than generalizing to unseen test items from task $\\mathcal{T}_i$.",
        "The model loses the ability to take more than one inner gradient step."
      ],
      correctIndex: 2,
      hint: "If you measure post-adaptation success on the same `4` examples you just fit in the inner loop, does memorizing noise look good or bad to the outer optimizer?",
      explanation: "Separating $\\mathcal{S}_i$ from $\\mathcal{Q}_i$ forces the outer update to optimize genuine few-shot generalization. Scoring on $\\mathcal{S}_i$ rewards adapting aggressively to support noise rather than learning transferable initialization or embeddings."
    },
    {
      id: "quiz-2",
      title: "Numerical ProtoNet Softmax Probability Ratio",
      kicker: "Prototypical Networks",
      question: "In 2D embedding space, Class 0 has prototype $c_0 = (0, 0)$ and Class 1 has prototype $c_1 = (2, 0)$. For a query point at $x_q = (0, 1)$, what is the ProtoNet probability ratio $p(y = 0 \\mid x_q) / p(y = 1 \\mid x_q)$?",
      options: [
        "$e^4 \\approx 54.6$, because $\\|x_q - c_0\\|^2 = 1$ and $\\|x_q - c_1\\|^2 = 5$, giving $\\exp(-1) / \\exp(-5) = e^4$.",
        "$5$, because the ratio of squared distances is $5 / 1$.",
        "$e^2 \\approx 7.39$, because the Euclidean distance difference is $\\sqrt{5} - 1 \\approx 1.24$.",
        "$1$, because both prototypes lie on the horizontal axis $y = 0$."
      ],
      correctIndex: 0,
      hint: "Compute squared distances $\\|x_q - c_0\\|^2$ and $\\|x_q - c_1\\|^2$, then form $\\exp(-\\|x_q - c_0\\|^2) / \\exp(-\\|x_q - c_1\\|^2)$; what exponent remains?",
      explanation: "Here $\\|(0,1) - (0,0)\\|^2 = 1$ and $\\|(0,1) - (2,0)\\|^2 = 4 + 1 = 5$. Because the shared softmax denominator cancels in the ratio, $p(y=0 \\mid x_q) / p(y=1 \\mid x_q) = \\exp(-1) / \\exp(-5) = e^4 \\approx 54.6$."
    },
    {
      id: "quiz-3",
      title: "ProtoNet as a Dynamic Linear Classifier",
      kicker: "Metric Spaces",
      question: "Expanding the ProtoNet logit $-\\|x - c_k\\|^2 = -\\|x\\|^2 + 2 c_k^T x - \\|c_k\\|^2$ lets you drop $-\\|x\\|^2$ inside the softmax. What equivalent linear classifier weights $w_k$ and bias $b_k$ does a ProtoNet synthesize on the fly from prototype $c_k$?",
      options: [
        "$w_k = c_k$ and $b_k = 0$",
        "$w_k = -c_k$ and $b_k = +\\|c_k\\|^2$",
        "$w_k = 2 c_k$ and $b_k = +\\|c_k\\|^2$",
        "$w_k = 2 c_k$ and $b_k = -\\|c_k\\|^2$"
      ],
      correctIndex: 3,
      hint: "Matching $2 c_k^T x - \\|c_k\\|^2$ directly against the standard linear logit form $w_k^T x + b_k$, what coefficient multiplies $x$ and what sign sits in front of $\\|c_k\\|^2$?",
      explanation: "Since $-\\|x\\|^2$ is identical across all classes $k$, it cancels in the softmax ratio, leaving $w_k^T x + b_k$ with $w_k = 2 c_k$ and $b_k = -\\|c_k\\|^2$. That proves ProtoNets construct a flat-hyperplane linear head directly from support centroids."
    },
    {
      id: "quiz-4",
      title: "Steep vs Flat Axes in Quadratic MAML",
      kicker: "Optimization",
      question: "Comparing joint pretraining $\\theta_{\\mathrm{joint}} = (\\sum_i H_i)^{-1} \\sum_i H_i \\theta_i^*$ with exact MAML $\\theta_{\\mathrm{MAML}}^* = (\\sum_i M_i^T H_i M_i)^{-1} \\sum_i M_i^T H_i M_i \\theta_i^*$ (where $M_i = (I - \\alpha H_i)^K$), why does MAML place *less* relative weight on steep curvature directions than joint pretraining?",
      options: [
        "Because MAML sets the inner step size $\\alpha = 0$ along every steep axis.",
        "Because inner gradient steps already shrink steep-eigenvector error strongly via $(1 - \\alpha \\lambda_{\\max})^K$, so $M_i^T H_i M_i$ shifts outer priority onto the slow, flat directions that $K$ inner steps cannot traverse quickly.",
        "Because $M_i^T H_i M_i$ has strictly larger eigenvalues than $H_i$ along steep axes.",
        "Because joint pretraining ignores task Hessians $H_i$ completely."
      ],
      correctIndex: 1,
      hint: "For a steep eigenvalue $\\lambda_{\\max}$ versus a flat eigenvalue $\\lambda_{\\min}$, which direction gets shrunk more aggressively by $(1 - \\alpha \\lambda)^K$ during the inner loop?",
      explanation: "Inner gradient descent rapidly eliminates error along steep directions (small $|1 - \\alpha \\lambda_{\\max}|^K$), whereas flat directions barely move ($|1 - \\alpha \\lambda_{\\min}|^K \\approx 1$). Weighting tasks by $M_i^T H_i M_i$ therefore positions `Meta Init` close to optima along the slow flat axes and lets inner steps handle the steep ones."
    },
    {
      id: "quiz-5",
      title: "Memory & Compute Scaling of Second-Order MAML",
      kicker: "Complexity",
      question: "A colleague refuses to try exact second-order MAML on a `10`-million-parameter robot policy ($d = 10^7$), claiming it requires storing a $d \\times d = 10^{14}$-entry Hessian matrix in GPU memory. What is accurate and what is flawed in their concern?",
      options: [
        "They are completely right: exact MAML must materialize the full $O(d^2)$ Hessian matrix explicitly.",
        "Reverse-mode autodiff computes Hessian-vector products in $O(d)$ memory per step, yet unrolling $K$ inner steps still stores $K$ intermediate activation graphs in VRAM ($O(K d)$), which is the real scaling bottleneck motivating FOMAML.",
        "Exact second-order MAML uses strictly less VRAM than FOMAML because Hessian products compress activations.",
        "Neither memory nor compute grows with inner step count $K$ in exact MAML."
      ],
      correctIndex: 1,
      hint: "How does reverse-mode autodiff evaluate $v^T \\nabla^2 \\mathcal{L} = \\nabla(v^T \\nabla \\mathcal{L})$ without forming the full $d \\times d$ matrix, and what still grows with $K$?",
      explanation: "Pearlmutter's trick / reverse-mode autodiff computes Hessian-vector products in $O(d)$ memory without ever forming the $d \\times d$ matrix. However, backpropagating through $K$ unrolled inner steps retains $K$ copies of intermediate activations and computation graphs, which is why FOMAML or implicit MAML is used on huge models."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "N-Way K-Shot Episodic Distribution & Support-Query Split",
      category: "theory",
      markdown:
        "In episodic meta-learning, tasks $\\mathcal{T}_i \\sim p(\\mathcal{T})$ are sampled so each episode contains $N$ classes with $K$ labeled support pairs $\\mathcal{S}_i = \\{(x_j, y_j)\\}_{j=1}^{NK}$ and a disjoint query set $\\mathcal{Q}_i$. Separating $\\mathcal{S}_i$ from $\\mathcal{Q}_i$ prevents the meta-learner from merely memorizing support labels and instead forces every outer update to reward genuine few-shot generalization to unseen query inputs.",
      formula: "\\min_\\phi \\; \\mathbb{E}_{\\mathcal{T}_i \\sim p(\\mathcal{T})}\\!\\left[\\mathcal{L}\\!\\left(\\mathcal{Q}_i;\\, \\mathrm{Adapt}_\\phi(\\mathcal{S}_i)\\right)\\right]",
      citations: ["snell2017protonet", "finn2017maml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Bregman Divergences & Exponential-Family View of ProtoNets",
      category: "theory",
      markdown:
        "Snell et al. (2017) proved that using squared Euclidean distance in ProtoNets is not arbitrary: squared Euclidean distance is a **regular Bregman divergence**, for which the cluster mean $c_k = \\frac{1}{|\\mathcal{S}_k|}\\sum_{x \\in \\mathcal{S}_k} f_\\phi(x)$ is the unique point minimizing total intra-class divergence. This makes ProtoNets mathematically equivalent to performing density estimation with isotropic unit-variance Gaussians per class in embedding space and classifying via Bayes' rule.",
      formula: "c_k = \\frac{1}{|\\mathcal{S}_k|} \\sum_{(x_i, y_i) \\in \\mathcal{S}_k} f_\\phi(x_i), \\quad p(y=k \\mid x) \\propto \\exp\\!\\left(-\\|f_\\phi(x) - c_k\\|^2\\right)",
      citations: ["snell2017protonet", "bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Anisotropic Quadratic Tasks & Multi-Task Compromise Bias",
      category: "theory",
      markdown:
        "Consider quadratic tasks $\\mathcal{L}_i(\\theta) = \\frac{1}{2}(\\theta - \\theta_i^*)^T H_i (\\theta - \\theta_i^*)$ where each symmetric positive-definite Hessian $H_i$ has wildly different eigenvalues along orthogonal axes. Joint pretraining minimizes $\\sum_i \\mathcal{L}_i(\\theta)$, giving the curvature-weighted average $\\theta_{\\mathrm{joint}} = (\\sum_i H_i)^{-1} \\sum_i H_i \\theta_i^*$. Steep directions pull $\\theta_{\\mathrm{joint}}$ heavily, while shallow directions barely budge, leaving slow-curvature axes stranded far from $\\theta_i^*$ after a few gradient steps.",
      formula: "\\theta_{\\mathrm{joint}} = \\left(\\sum_i H_i\\right)^{-1} \\sum_i H_i \\theta_i^*",
      citations: ["finn2017maml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Closed-Form Bilevel Optimum for Quadratic MAML",
      category: "architecture",
      markdown:
        "After $K$ inner gradient steps with step size $\\alpha$ on quadratic task $i$, the residual error shrinks by the contraction matrix $M_i = (I - \\alpha H_i)^K$, so $\\theta_i' - \\theta_i^* = M_i (\\theta - \\theta_i^*)$. Minimizing total post-adaptation loss $\\frac{1}{2} \\sum_i (\\theta - \\theta_i^*)^T M_i^T H_i M_i (\\theta - \\theta_i^*)$ replaces each task's effective weight from $H_i$ to $M_i^T H_i M_i$. Because $M_i$ already shrinks steep eigenvectors strongly, MAML automatically shifts weight onto the *flat* directions that inner steps cannot traverse quickly.",
      formula: "\\theta_{\\mathrm{MAML}}^* = \\left(\\sum_i M_i^T H_i M_i\\right)^{-1} \\sum_i M_i^T H_i M_i \\theta_i^*, \\quad M_i = (I - \\alpha H_i)^K",
      citations: ["finn2017maml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Exact Hessian-Vector Products & Reverse-Mode Overhead",
      category: "systems",
      markdown:
        "Computing the full $d \\times d$ Hessian $\\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}}$ explicitly would require $O(d^2)$ memory, impossible for million-parameter networks. Instead, reverse-mode autodiff evaluates the **Hessian-vector product** $v^T \\nabla_\\theta^2 \\mathcal{L} = \\nabla_\\theta (v^T \\nabla_\\theta \\mathcal{L})$ in $O(d)$ memory and roughly double the runtime of a normal backward pass. Still, backpropagating through $K$ inner steps stores $K$ intermediate activation graphs in GPU VRAM, motivating FOMAML or implicit MAML on huge models.",
      formula: "v^T \\nabla_\\theta^2 \\mathcal{L}(\\theta) = \\nabla_\\theta \\!\\left(v^T \\nabla_\\theta \\mathcal{L}(\\theta)\\right)",
      citations: ["finn2017maml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Finite-Sample Prototype Variance & Shot Scaling (1/K)",
      category: "theory",
      markdown:
        "If support embeddings for class $k$ have true mean $\\mu_k$ and isotropic noise variance $\\sigma^2$, the sample prototype $c_k = \\frac{1}{K}\\sum_{j=1}^K x_{k,j}$ has covariance $\\frac{\\sigma^2}{K} I$. Increasing shots $K$ shrinks centroid error as $1/\\sqrt{K}$, while noisy features or tiny $K$ inflate prototype drift. Training the encoder $f_\\phi$ episodically explicitly teaches the backbone to collapse intra-class spread $\\sigma$ while pushing inter-class centroids apart.",
      formula: "\\mathrm{Cov}(c_k) = \\frac{\\sigma^2}{K} I, \\quad \\mathbb{E}\\!\\left[\\|c_k - \\mu_k\\|^2\\right] = \\frac{d\\,\\sigma^2}{K}",
      citations: ["snell2017protonet"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "ProtoNet Equivalence to Dynamic Linear Classifiers",
      category: "architecture",
      markdown:
        "Expanding the negative squared Euclidean logit $-\\|x - c_k\\|^2 = -\\|x\\|^2 + 2 c_k^T x - \\|c_k\\|^2$ shows that the shared $-\\|x\\|^2$ term cancels across all classes inside the softmax denominator. Thus a ProtoNet is algebraically identical to a standard linear softmax head $w_k^T x + b_k$ whose weight vector is $w_k = 2 c_k$ and bias is $b_k = -\\|c_k\\|^2$, synthesized instantaneously from the support set without gradient descent.",
      formula: "-\\|x - c_k\\|^2 \\equiv w_k^T x + b_k, \\quad w_k = 2c_k, \\quad b_k = -\\|c_k\\|^2",
      citations: ["snell2017protonet", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Temperature Scaling, Distance Scale & Softmax Calibration",
      category: "systems",
      markdown:
        "Because ProtoNet logits scale quadratically with embedding norm ($\\|s x - s c_k\\|^2 = s^2 \\|x - c_k\\|^2$), multiplying all embeddings by a scalar $s$ sharpens or flattens output probabilities identically to dividing by softmax temperature $\\tau = 1 / s^2$. In real few-shot systems, cosine distance with a learned temperature scale $\\tau$ often replaces raw Euclidean distance to prevent embedding norms from exploding and causing overconfident miscalibration on out-of-distribution queries.",
      formula: "p(y = k \\mid x) = \\frac{\\exp\\!\\left(-\\|x - c_k\\|^2 / \\tau\\right)}{\\sum_{k'} \\exp\\!\\left(-\\|x - c_{k'}\\|^2 / \\tau\\right)}",
      citations: ["snell2017protonet", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Feature Reuse vs Rapid Learning in MAML Representations",
      category: "architecture",
      markdown:
        "Empirical analyses of deep MAML models reveal two complementary mechanisms: early layers primarily learn high-quality reusable features that barely move during inner steps (**Almost No Inner Loop / ANIL**), while the final linear head and top layers do almost all rapid task-specific adaptation. On low-dimensional control and physics-adaptation tasks like our 2D parameter landscape, however, full parameter movement across every axis remains essential.",
      formula: "\\theta = (\\theta_{\\mathrm{body}},\\, \\theta_{\\mathrm{head}}), \\quad \\theta_{\\mathrm{head}, i}' = \\theta_{\\mathrm{head}} - \\alpha \\nabla_{\\theta_{\\mathrm{head}}} \\mathcal{L}_i^{\\mathrm{sup}}",
      citations: ["finn2017maml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Inner Step-Size Stability & Test-Time Training Connections",
      category: "systems",
      markdown:
        "Inner gradient descent converges cleanly on task $i$ only when $\\alpha < 2 / \\lambda_{\\max}(H_i)$, where $\\lambda_{\\max}(H_i)$ is the steepest curvature eigenvalue. If $\\alpha$ is too large, inner steps overshoot and oscillate; if $\\alpha$ is too small, $K$ steps barely move. Modern **Test-Time Training (TTT)** layers generalize this exact MAML inner-loop idea into sequence models, treating each token's hidden state as fast weights updated via self-supervised inner gradient steps during inference.",
      formula: "\\|I - \\alpha H_i\\|_2 < 1 \\iff 0 < \\alpha < \\frac{2}{\\lambda_{\\max}(H_i)}",
      citations: ["finn2017maml", "sun2024ttt"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Multi-Step Chain Rule Through K Unrolled Gradient Steps",
      category: "theory",
      markdown:
        "Unrolling $K$ inner steps $\\theta^{(k)} = \\theta^{(k-1)} - \\alpha \\nabla \\mathcal{L}_i(\\theta^{(k-1)})$ makes the exact Jacobian $\\frac{\\partial \\theta^{(K)}}{\\partial \\theta^{(0)}}$ equal to a product of $K$ curvature matrices $\\prod_{k=0}^{K-1} (I - \\alpha \\nabla^2 \\mathcal{L}_i(\\theta^{(k)}))$. FOMAML replaces that entire product with the identity $I$, evaluating $\\nabla_{\\theta^{(K)}} \\mathcal{L}_i^{\\mathrm{qry}}$ directly as the outer gradient. When $K$ grows large, exact products can also suffer vanishing or exploding meta-gradients, motivating learned per-layer inner step sizes.",
      formula: "\\frac{\\partial \\theta^{(K)}}{\\partial \\theta^{(0)}} = \\prod_{k=0}^{K-1} \\left(I - \\alpha \\nabla^2 \\mathcal{L}_i^{\\mathrm{sup}}(\\theta^{(k)})\\right)",
      citations: ["finn2017maml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Why FOMAML Stationary Points Differ From Exact MAML",
      category: "theory",
      markdown:
        "On our quadratic benchmark, exact MAML solves $\\sum_i M_i^T H_i M_i (\\theta - \\theta_i^*) = 0$, whereas FOMAML drops the left $M_i^T$ Jacobian factor and solves $\\sum_i H_i M_i (\\theta - \\theta_i^*) = 0$. Whenever task Hessians $H_i$ are anisotropic and rotated differently across tasks, $H_i M_i$ and $M_i^T H_i M_i$ weigh steep versus flat axes differently, shifting the stationary meta-initialization visibly (`0.89` under FOMAML vs `0.75` under exact second-order MAML at `2` steps).",
      formula: "\\text{Exact: } \\sum_i M_i^T H_i M_i (\\theta - \\theta_i^*) = 0 \\quad \\text{vs.} \\quad \\text{FOMAML: } \\sum_i H_i M_i (\\theta - \\theta_i^*) = 0",
      citations: ["finn2017maml"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabR3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    if (sim.view === "protonet") {
      const innerLeft = estimateInnerBox(panels.left);
      const { plotX, plotY, plotW, plotH } = getInnerPlotRect(innerLeft);
      const hx = plotX + ((sim.queryX - PROTO_DOMAIN_MIN) / PROTO_DOMAIN_SPAN) * plotW;
      const hy = plotY + ((PROTO_DOMAIN_MAX - sim.queryY) / PROTO_DOMAIN_SPAN) * plotH;
      return [
        {
          id: "query-handle",
          x: clamp(hx, plotX + 8, plotX + plotW - 8),
          y: clamp(hy, plotY + 8, plotY + plotH - 8),
          radius: 11,
          label: ""
        }
      ];
    } else {
      const left = panels.left;
      return [
        {
          id: "maml-handle",
          x: clamp(left.x + left.w - 42, left.x + 28, left.x + left.w - 18),
          y: clamp(left.y + left.h - 14, left.y + 32, left.y + left.h - 12),
          radius: 10,
          label: "drag inner lr"
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR3Sim) => {
    if (handleId === "query-handle") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const innerLeft = estimateInnerBox(panels.left);
      const { plotX, plotY, plotW, plotH } = getInnerPlotRect(innerLeft);
      const rawX = PROTO_DOMAIN_MIN + ((pointer.x - plotX) / Math.max(20, plotW)) * PROTO_DOMAIN_SPAN;
      const rawY = PROTO_DOMAIN_MAX - ((pointer.y - plotY) / Math.max(20, plotH)) * PROTO_DOMAIN_SPAN;
      const nextX = Number(clamp(rawX, -1.8, 1.8).toFixed(2));
      const nextY = Number(clamp(rawY, -1.8, 1.8).toFixed(2));
      sim.queryX = nextX;
      sim.queryY = nextY;
      pointer.setParam?.("queryX", nextX);
      pointer.setParam?.("queryY", nextY);
    } else if (handleId === "maml-handle") {
      const nextLr = Number(clamp(sim.innerLr + pointer.dx * 0.004, 0.05, 0.35).toFixed(3));
      sim.innerLr = nextLr;
      pointer.setParam?.("innerLr", Number(nextLr.toFixed(2)));
    }
    sim.lastParamsKey = `${sim.view}|${sim.supportSpread.toFixed(3)}|${sim.queryX.toFixed(3)}|${sim.queryY.toFixed(3)}|${sim.innerLr.toFixed(3)}|${sim.innerSteps}|${sim.useSecondOrder}`;
  },

  getHud: (sim: LabR3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeProtoNetAndMaml(sim);
    if (sim.view === "protonet") {
      return [
        { label: "View", value: "ProtoNet", tone: "blue" },
        { label: "Spread", value: sim.supportSpread.toFixed(2), tone: "ink" },
        { label: "Query X", value: sim.queryX.toFixed(2), tone: "orange" },
        { label: "Class 0 P", value: `${(res.queryProbs[0] * 100).toFixed(1)}%`, tone: "purple" }
      ];
    } else {
      return [
        { label: "View", value: "MAML", tone: "purple" },
        { label: "Inner Steps", value: String(sim.innerSteps), tone: "ink" },
        { label: "Joint Loss", value: res.jointAdaptedLoss.toFixed(2), tone: "orange" },
        { label: "MAML Loss", value: res.mamlAdaptedLoss.toFixed(2), tone: "green" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabR3Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeProtoNetAndMaml(sim);

    if (sim.view === "protonet") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "ProtoNet Support & Voronoi", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Query Probabilities", undefined, PALETTE.purple);
      const isCompact = left.w < 350 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: Voronoi grid & support clusters & prototypes & query star
      const { plotX, plotY, plotW, plotH } = getInnerPlotRect(left);

      ctx.save();
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);

      // Clip everything inside the Voronoi plot box [-2.6, 2.6]^2
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const toScreen = (vx: number, vy: number): [number, number] => {
        const sx = plotX + ((vx - PROTO_DOMAIN_MIN) / PROTO_DOMAIN_SPAN) * plotW;
        const sy = plotY + ((PROTO_DOMAIN_MAX - vy) / PROTO_DOMAIN_SPAN) * plotH;
        return [sx, sy];
      };

      // Compute exact nearest prototype per tile across [-2.6, 2.6]^2
      const tileN = 22;
      const tileW = plotW / tileN;
      const tileH = plotH / tileN;
      const vorColors = ["rgba(59, 130, 246, 0.11)", "rgba(16, 185, 129, 0.11)", "rgba(239, 68, 68, 0.11)"];
      for (let tr = 0; tr < tileN; tr++) {
        const wy = PROTO_DOMAIN_MAX - ((tr + 0.5) / tileN) * PROTO_DOMAIN_SPAN;
        for (let tc = 0; tc < tileN; tc++) {
          const wx = PROTO_DOMAIN_MIN + ((tc + 0.5) / tileN) * PROTO_DOMAIN_SPAN;
          let bestCls = 0;
          let bestDistSq = Infinity;
          for (let c = 0; c < res.prototypes.length; c++) {
            const dx = wx - res.prototypes[c][0];
            const dy = wy - res.prototypes[c][1];
            const d2 = dx * dx + dy * dy;
            if (d2 < bestDistSq) {
              bestDistSq = d2;
              bestCls = c;
            }
          }
          ctx.fillStyle = vorColors[bestCls] ?? vorColors[0];
          ctx.fillRect(plotX + tc * tileW, plotY + tr * tileH, tileW + 0.6, tileH + 0.6);
        }
      }

      // Support points + Prototype diamonds + labels (clipped inside Voronoi box)
      const classColors = [PALETTE.blue, PALETTE.green, PALETTE.red];
      for (let c = 0; c < 3; c++) {
        const pts = res.supportPoints[c];
        ctx.fillStyle = classColors[c];
        for (const pt of pts) {
          const [sx, sy] = toScreen(pt[0], pt[1]);
          ctx.beginPath();
          ctx.arc(sx, sy, isCompact ? 3.2 : 4, 0, Math.PI * 2);
          ctx.fill();
        }
        const proto = res.prototypes[c];
        const [psx, psy] = toScreen(proto[0], proto[1]);
        const dSize = isCompact ? 5.5 : 7;
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = classColors[c];
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(psx, psy - dSize);
        ctx.lineTo(psx + dSize, psy);
        ctx.lineTo(psx, psy + dSize);
        ctx.lineTo(psx - dSize, psy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        const labelText = isCompact ? `C${c}` : `C${c} Proto`;
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "600 8.5px sans-serif" : "600 10px sans-serif";
        ctx.textBaseline = "middle";
        const placeLeft = psx > plotX + plotW * 0.62 || (c === 2 && plotH < 100);
        ctx.textAlign = placeLeft ? "right" : "left";
        const lxRaw = placeLeft ? psx - dSize - 4 : psx + dSize + 4;
        const lx = clamp(lxRaw, plotX + 4, plotX + plotW - 4);
        const ly = clamp(psy, plotY + 9, plotY + plotH - 9);
        ctx.fillText(labelText, lx, ly);
      }

      // Query star
      const [qsx, qsy] = toScreen(sim.queryX, sim.queryY);
      ctx.fillStyle = PALETTE.orange;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < 5; i++) {
        const angle = (i * 4 * Math.PI) / 5 - Math.PI / 2;
        const rOuter = isCompact ? 6.5 : 8;
        const rInner = isCompact ? 2.8 : 3.5;
        const xOuter = qsx + rOuter * Math.cos(angle);
        const yOuter = qsy + rOuter * Math.sin(angle);
        const xInner = qsx + rInner * Math.cos(angle + Math.PI / 5);
        const yInner = qsy + rInner * Math.sin(angle + Math.PI / 5);
        if (i === 0) ctx.moveTo(xOuter, yOuter);
        else ctx.lineTo(xOuter, yOuter);
        ctx.lineTo(xInner, yInner);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 9px sans-serif" : "600 10px sans-serif";
      const qLabelLeft = qsx > plotX + plotW * 0.72;
      ctx.textAlign = qLabelLeft ? "right" : "left";
      ctx.textBaseline = "middle";
      const p1 = res.prototypes[1] ? toScreen(res.prototypes[1][0], res.prototypes[1][1]) : null;
      const nearP1 = p1 !== null && Math.hypot(qsx - p1[0], qsy - p1[1]) < 40;
      const qLabelY = nearP1
        ? (qsy >= p1![1] ? qsy + 14 : qsy - 14)
        : (qsy < plotY + plotH * 0.58 ? qsy + 10 : qsy - 10);
      ctx.fillText(
        "Query",
        clamp(qLabelLeft ? qsx - 10 : qsx + 10, plotX + 4, plotX + plotW - 4),
        clamp(qLabelY, plotY + 9, plotY + plotH - 9)
      );
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);
      ctx.restore();

      // Right panel: 3 horizontal probability bars bounded inside right inner rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const availH = Math.max(40, right.h - 8);
      const titleH = isRightCompact ? 16 : 22;
      const showFooter = availH >= 150;
      const footerH = showFooter ? 18 : 0;
      const slotH = clamp(Math.floor((availH - titleH - footerH) / 3), 18, 38);
      const barH = clamp(Math.floor(slotH * 0.36), 5, 13);

      let ry = right.y + (isRightCompact ? 12 : 16);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Query Class Probabilities", rx, ry);
      ry += titleH - 4;

      const probs = res.queryProbs;
      for (let c = 0; c < 3; c++) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.4));
        const barY = labelY + 3;
        const pWidth = Math.max(3, Math.min(rw, probs[c] * rw));

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(`Class ${c}`, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(`${(probs[c] * 100).toFixed(1)}%`, rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = classColors[c];
        ctx.fillRect(rx, barY, pWidth, barH);

        ry += slotH;
      }

      if (showFooter) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("Softmax over negative squared distance", rx, ry + 10);
      }
      ctx.restore();
    } else {
      // MAML View
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "MAML Parameter Space [-2, 2]", undefined, PALETTE.purple);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Bilevel Loss & Distance", undefined, PALETTE.blue);
      const isCompact = left.w < 350 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: 2D parameter space clipped strictly inside plot box
      const { plotX, plotY, plotW, plotH } = getInnerPlotRect(left);

      ctx.save();
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(plotX, plotY, plotW, plotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const toScreenMaml = (vx: number, vy: number): [number, number] => {
        const sx = plotX + ((vx + 2.0) / 4.0) * plotW;
        const sy = plotY + ((2.0 - vy) / 4.0) * plotH;
        return [sx, sy];
      };

      const taskOptima: [number, number][] = [[-1.2, 0.8], [1.3, 0.7], [0.0, -1.2]];
      const taskColors = [PALETTE.blue, PALETTE.green, PALETTE.red];
      for (let t = 0; t < 3; t++) {
        const [tsx, tsy] = toScreenMaml(taskOptima[t][0], taskOptima[t][1]);
        ctx.fillStyle = taskColors[t];
        ctx.beginPath();
        ctx.arc(tsx, tsy, isCompact ? 4.5 : 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "600 8.5px sans-serif" : "600 10px sans-serif";
        ctx.textAlign = t === 1 ? "right" : "left";
        ctx.textBaseline = "middle";
        const labelX = clamp(t === 1 ? tsx - 8 : tsx + 8, plotX + 4, plotX + plotW - 4);
        ctx.fillText(isCompact ? `T${t}` : `Task ${t}`, labelX, clamp(tsy, plotY + 9, plotY + plotH - 9));
      }

      // Joint trajectories (orange dashed)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      for (const traj of res.jointTrajectories) {
        if (traj.length < 2) continue;
        ctx.beginPath();
        const [startx, starty] = toScreenMaml(traj[0][0], traj[0][1]);
        ctx.moveTo(startx, starty);
        for (let i = 1; i < traj.length; i++) {
          const [nx, ny] = toScreenMaml(traj[i][0], traj[i][1]);
          ctx.lineTo(nx, ny);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // MAML trajectories (blue solid)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      for (const traj of res.mamlTrajectories) {
        if (traj.length < 2) continue;
        ctx.beginPath();
        const [startx, starty] = toScreenMaml(traj[0][0], traj[0][1]);
        ctx.moveTo(startx, starty);
        for (let i = 1; i < traj.length; i++) {
          const [nx, ny] = toScreenMaml(traj[i][0], traj[i][1]);
          ctx.lineTo(nx, ny);
        }
        ctx.stroke();
      }

      // Meta init point
      const metaInitPt = res.mamlTrajectories[0]?.[0] ?? [0.0, 0.0];
      const [mix, miy] = toScreenMaml(metaInitPt[0], metaInitPt[1]);
      ctx.fillStyle = PALETTE.purple;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(mix, miy, isCompact ? 5 : 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 8.5px sans-serif" : "600 10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(isCompact ? "Init" : "Meta Init", mix, clamp(miy - 9, plotY + 11, plotY + plotH - 4));
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);
      ctx.restore();

      // Right panel: Comparison bars bounded inside right inner rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const availH = Math.max(40, right.h - 8);
      const titleH = isRightCompact ? 16 : 22;
      const showFooter = availH >= 132;
      const footerH = showFooter ? 32 : 0;
      const slotH = clamp(Math.floor((availH - titleH - footerH) / 2), 20, 40);
      const barH = clamp(Math.floor(slotH * 0.36), 5, 13);

      let ry = right.y + (isRightCompact ? 12 : 16);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Adapted Loss Comparison", rx, ry);
      ry += titleH - 4;

      const maxLoss = 4.0;
      const lossBars = [
        { label: "Joint Adapted Loss", val: res.jointAdaptedLoss, color: PALETTE.orange },
        { label: "MAML Adapted Loss", val: res.mamlAdaptedLoss, color: PALETTE.blue }
      ];

      for (const lb of lossBars) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.4));
        const barY = labelY + 3;
        const bw = lb.val <= 1e-9 ? 0 : Math.min(rw, clamp(lb.val / maxLoss, 0, 1) * rw);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(lb.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(`${lb.val.toFixed(2)}${lb.val > maxLoss ? " \u2191" : ""}`, rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        if (bw > 0) {
          ctx.fillStyle = lb.color;
          ctx.fillRect(rx, barY, bw, barH);
        }

        ry += slotH;
      }

      if (showFooter) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(`Meta Dist: ${res.metaInitDistance.toFixed(2)} | Steps: ${sim.innerSteps}`, rx, ry + 11);
        ctx.fillText(`Mode: ${sim.useSecondOrder ? "Exact Second-Order" : "FOMAML First-Order"}`, rx, ry + 25);
      }
      ctx.restore();
    }

    const handles = labR3MetaProtoNetMaml.getHandles
      ? labR3MetaProtoNetMaml.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabR3Inspector
};
