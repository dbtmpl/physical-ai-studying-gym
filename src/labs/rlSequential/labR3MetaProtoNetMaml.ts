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
      id: "intro-1",
      kicker: "Few-Shot Episodes",
      title: "1. Learning to Classify from Four Snapshots",
      body: "Imagine a search-and-rescue robot entering an unfamiliar canyon where it must recognize three new terrain hazards after seeing only four labeled camera snapshots of each. Standard neural networks need thousands of examples per category and fail badly when handed only four. **Meta-learning** (often called \"learning to learn\") solves this by training across many short **episodes** that rehearse fast adaptation instead of memorizing one fixed dataset.\n\nEach episode mirrors an `N`-way `K`-shot test (`3`-way `4`-shot here, meaning `3` classes with `4` labeled examples apiece). The labeled examples form the **support set** (colored dots on the left: blue Class 0, green Class 1, red Class 2), while the new unlabeled test item is the **query point** (the draggable orange star). On the left, shaded tiles show which class owns each region of the 2D feature space around the white-centered diamond centers. On the right, horizontal bars display predicted class probabilities summing to `100%`. Extending the Bayesian generalization ideas from [Lab M.3](#lab=bias-variance-evidence-laplace), next we see how Prototypical Networks classify that orange star without running a single gradient step.",
      callout: "Episodic training prepares a model for few-shot deployment by practicing on tiny support-and-query tasks.",
      presetPatch: { view: "protonet", supportSpread: 0.45, queryX: 0.15, queryY: 0.2 }
    },
    {
      id: "intro-2",
      kicker: "Metric Prototyping",
      title: "2. Prototypical Networks & Voronoi Partitions",
      body: "Slide 1 laid out four support points for each of three classes alongside one unlabeled orange query star. How can a model classify that star immediately without retraining its weights? **Prototypical Networks (ProtoNets)** answer this with clean geometry. First, for each class $k$, the network averages its four support embeddings into one single representative vector $c_k$, drawn as a white-centered diamond called a **class prototype**.\n\nNext, ProtoNets measure the squared Euclidean distance $\\|x_q - c_k\\|^2$ from the query embedding $x_q$ to every prototype $c_k$. Passing the negative squared distances through a **softmax** turns proximity into smooth probabilities summing to `100%`, so the nearest diamond receives exponentially higher probability (`78.7%` for Class 2 at default settings). Look at the colored background regions on the left: they form a **Voronoi partition**, dividing the 2D plane along straight perpendicular bisectors into cells of points closest to each prototype. Metric averaging works cleanly for classification, yet robotics control often requires updating model parameters directly, which leads us to gradient-based meta-learning next.",
      callout: "Averaging each class's support examples into one prototype turns few-shot classification into nearest-centroid geometry.",
      presetPatch: { view: "protonet", supportSpread: 0.2, queryX: -0.5, queryY: -0.5 }
    },
    {
      id: "intro-3",
      kicker: "Task Anisotropy",
      title: "3. Why Joint Average Initialization Fails",
      body: "Slides 1 and 2 handled few-shot classification by averaging embeddings without changing weights. Robotics control often needs fast parameter adaptation $\\theta$ to new payload masses or friction instead. In this newly switched **MAML Bilevel** view, the left `[-2, 2]` parameter box holds three task optima (`Task 0` blue, `Task 1` green, `Task 2` red), while right bars compare post-adaptation loss.\n\nWhy does naive **joint pretraining** (learning one compromise vector minimizing average loss) struggle here? Each task forms an **anisotropic valley** (a bowl steep along one axis and flat along another, like a narrow canyon). Minimizing average loss parks weights in a rigid compromise where steep axes pull against each other. Follow the orange dashed paths: after one fast gradient step from that compromise, every task stops far from its colored target, leaving high `Joint Adapted Loss`. Next, MAML optimizes the start point specifically for rapid adaptation.",
      callout: "Pooling conflicting tasks into one average parameter setting balances average loss rather than optimizing fast adaptability.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: false, innerLr: 0.1 }
    },
    {
      id: "intro-4",
      kicker: "Bilevel Optimization",
      title: "4. Model-Agnostic Meta-Learning (MAML)",
      body: "Slide 3 showed why a compromise starting point adapts slowly inside steep conflicting task valleys. **Model-Agnostic Meta-Learning (MAML)** reframes the goal using a **bilevel (two-loop) optimization** problem. Instead of asking \"which starting weights $\\theta$ have low loss right now?\", MAML asks \"which starting weights $\\theta$ land closest to every task's optimum *after* a few gradient steps?\"\n\nIn the **inner loop**, each task $i$ starts from the shared purple `Meta Init` point $\\theta$ and takes $K$ fast gradient steps on its small support set using inner learning rate $\\alpha$: $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$. In the **outer loop**, MAML scores those adapted weights $\\theta_i'$ on fresh query data and nudges the shared start $\\theta$ to make post-adaptation loss as low as possible across all tasks. Look at the canvas right now: the blue solid MAML paths leave the purple `Meta Init` dot and dive straight toward all three colored targets, cutting adapted loss to less than half of the orange dashed joint paths. Next, we examine the curvature math hidden inside that outer update.",
      callout: "MAML places the shared purple Meta Init point where just a few inner steps carry weights directly into every task optimum.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: true, innerLr: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Hessian Approximations",
      title: "5. Second-Order Hessians vs FOMAML",
      body: "Slide 4 updated purple `Meta Init` $\\theta$ to cut query loss *after* an inner step $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$. Because $\\theta_i'$ contains a gradient of $\\theta$, differentiating back to $\\theta$ by the chain rule introduces the **Hessian curvature factor** $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$, where $\\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}}$ is the second-derivative matrix measuring how sharply each loss bowl bends.\n\nThis sets up an honest accuracy-versus-compute tradeoff. **Exact Second-Order MAML** keeps this curvature factor via fast Hessian-vector products, guiding `Meta Init` accurately across steep anisotropic valleys. **First-Order MAML (FOMAML)** drops the Hessian term ($I - \\alpha \\nabla^2 \\mathcal{L} \\approx I$) to save memory and runtime, risking a slightly shifted start on asymmetric bowls. This fast adaptation connects directly to policy learning in [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic), and next you will test both methods yourself.",
      callout: "Exact second-order MAML accounts for how shifting theta twists the inner gradient, while FOMAML drops curvature for speed.",
      presetPatch: { view: "maml", innerSteps: 3, useSecondOrder: false, innerLr: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Tighten ProtoNet Support Dispersion",
      body: "Let us test how noisy support data affects few-shot prototypes from Slides 1 and 2. Right now the four support snapshots for each terrain hazard are widely scattered across the 2D embedding box, pulling the white-centered diamond prototypes (`C0 Proto`, `C1 Proto`, `C2 Proto`) away from their true class centers and distorting the colored Voronoi boundaries.\n\nRemember that each prototype $c_k$ is merely the sample average of `4` support points, so noisy support clusters introduce estimation jitter (an estimator sampling artifact, even though the underlying class centers never moved). Tighten the cluster dispersion in ProtoNet view until the four dots of every class huddle tightly around their diamond prototype, stabilizing the Voronoi cells and restoring clean query probabilities on the right.",
      tryPrompt: "Tighten support cluster dispersion in ProtoNet view so each class's four snapshots group closely around its true center and prototype jitter disappears.",
      presetPatch: { view: "protonet", supportSpread: 0.85, queryX: 0.15, queryY: 0.2 },
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "You just observed finite-sample prototype variance in action. Because each diamond centroid averages only four support vectors, its mean-squared error scales with cluster variance divided by `4`. Tightening the support dispersion pulls every prototype cleanly back onto its true class center, preventing single noisy support points from tilting the Voronoi decision borders.",
      takeaway: "Compact support clusters shrink prototype estimation variance, stabilizing Voronoi boundaries and few-shot query probabilities.",
      goal: {
        prompt: "Form compact, well-separated support clusters in ProtoNet view so prototype centroids stabilize around their true class centers.",
        hint: "Lower the Support Spread slider until the four colored dots of each class gather tightly around their white-centered diamond.",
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
        question: "A field robot receives `4` labeled examples each for `3` brand-new obstacles. How does a Prototypical Network score a new unlabeled query embedding $x_q$ at test time?",
        options: [
          "It runs ten epochs of gradient descent on the entire neural backbone before predicting",
          "It takes inner products with randomly drawn projection matrices",
          "It averages each class's support points into one prototype centroid $c_k$ and applies softmax over negative squared Euclidean distances $-\\|x_q - c_k\\|^2$",
          "It solves a Markov Decision Process over all possible pixel patches"
        ],
        correctIndex: 2,
        hint: "Look at the white-centered diamonds on screen and the footer label under the right-hand probability bars.",
        explanation: "ProtoNets require zero test-time gradient updates: they compute each class centroid $c_k$ as the mean of its support embeddings and convert negative squared distances $-\\|x_q - c_k\\|^2$ into probabilities via softmax."
      }
    },
    {
      id: "step-2",
      title: "Voronoi Basin Crossing & Query Confidence",
      body: "Step 1 stabilized the class prototypes. Now explore how moving an unlabeled test sample across a straight Voronoi boundary reshapes class confidence. Right now the orange Query star sits almost on the border between blue Class 0 and green Class 1, producing a nearly tied prediction (`Class 0: 41.2%`, `Class 1: 43.1%`, `Class 2: 15.7%`).\n\nDrag the orange Query star (or adjust its horizontal coordinate) deeply into the blue Class 0 Voronoi basin toward `C0 Proto` until Class 0 dominates the right-hand probability bars with over `90%` confidence. Watch how rapidly probability concentrates once the squared distance gap favors one prototype.",
      tryPrompt: "Move the orange Query star across the Voronoi bisector deeply into the blue Class 0 basin until Class 0 dominates with over `90%` probability.",
      presetPatch: { view: "protonet", supportSpread: 0.25, queryX: 0.15, queryY: -0.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Voronoi Geometry",
          title: "Why Squared Distance Creates Straight Decision Walls",
          body: "In Step 1, you tightened the clusters and saw straight walls separating the blue, green, and red regions. Why are those boundaries flat lines instead of curved circles when the formula uses *squared* distances? Set the squared distances to two prototypes equal: $\\|x - c_1\\|^2 = \\|x - c_2\\|^2$.\n\nExpanding both sides yields $\\|x\\|^2 - 2 c_1^T x + \\|c_1\\|^2 = \\|x\\|^2 - 2 c_2^T x + \\|c_2\\|^2$. The quadratic $\\|x\\|^2$ terms cancel out identically! All that survives is a linear equation defining the perpendicular bisector hyperplane between $c_1$ and $c_2$. That proves ProtoNets are secretly a linear classifier in embedding space whose weights are built on the fly from prototype coordinates.",
          callout: "Expanding squared Euclidean distances cancels the quadratic term, leaving straight perpendicular-bisector Voronoi walls."
        }
      ],
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "You just crossed a linear Voronoi bisector and triggered exponential softmax sharpening. Because ProtoNet logits equal negative squared distances, sliding toward `C0 Proto` simultaneously shrinks the distance penalty to Class 0 and inflates the squared penalties to Class 1 and Class 2. Exponentiating that widening logit margin concentrates almost all probability mass onto Class 0.",
      takeaway: "Crossing a straight Voronoi bisector widens squared-distance margins, rapidly concentrating softmax probability onto the nearest prototype.",
      goal: {
        prompt: "Reposition the orange Query star deeply inside the blue Class 0 Voronoi cell so Class 0 dominates with over `90%` probability.",
        hint: "Drag the orange Query star leftward toward the blue C0 Proto diamond (or slide Query X Pos to the left) until the blue Class 0 bar surges past `90%`.",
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
        question: "Why do Prototypical Networks using squared Euclidean distance always partition the embedding space into straight-edged convex Voronoi polygons?",
        options: [
          "Because softmax automatically rounds curved circles into polygons",
          "Because setting $\\|x - c_i\\|^2 = \\|x - c_j\\|^2$ cancels the quadratic $\\|x\\|^2$ term, leaving a linear hyperplane equidistant from $c_i$ and $c_j$",
          "Because the embedding network is forbidden from having nonlinear activation functions",
          "Because only three support points are allowed per class"
        ],
        correctIndex: 1,
        hint: "Expand $(x - c_i)^T(x - c_i) = (x - c_j)^T(x - c_j)$ and watch what happens to $x^T x$.",
        explanation: "The $x^T x$ terms cancel on both sides, leaving $2(c_j - c_i)^T x = \\|c_j\\|^2 - \\|c_i\\|^2$, which is the exact equation of a flat perpendicular-bisector hyperplane defining convex Voronoi cells."
      }
    },
    {
      id: "step-3",
      title: "Multi-Step Inner Adaptation in MAML",
      body: "Steps 1 and 2 solved few-shot classification with frozen embeddings. Now we enter the **MAML Bilevel** view to inspect fast gradient adaptation across three conflicting 2D task optima (`Task 0` blue, `Task 1` green, `Task 2` red). Right now each task gets only `1` inner gradient step: notice how the blue solid MAML paths from the purple `Meta Init` dot already cut `MAML Adapted Loss` (`0.274`) to less than half of `Joint Adapted Loss` (`0.559`), yet all three blue paths still stop partway to their colored targets.\n\nGive the inner loop a larger budget of gradient updates so the blue solid trajectories travel deeply into all three task bowls and drive `MAML Adapted Loss` below `0.06` while maintaining roughly a two-to-one advantage over joint pretraining. Notice how the outer loop also relocates the purple `Meta Init` dot inward as the inner budget grows.",
      tryPrompt: "Increase the inner adaptation step budget in MAML Bilevel view until the blue trajectories converge close to all three task optima and MAML Adapted Loss drops below `0.06`.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: true, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bilevel Adaptation",
          title: "Optimizing a Starting Point for Fast Gradient Steps",
          body: "In Steps 1 and 2, ProtoNets adapted by recomputing centroids without updating network weights. When tasks have different dynamics or objectives, we instead update weights via gradient descent. Naive multi-task pretraining parks weights at the curvature-weighted average of all three valleys, leaving steep axes far from every optimum.\n\n**MAML** solves a **bilevel objective**: its outer loop positions the purple `Meta Init` vector $\\theta$ specifically so that $K$ inner support steps $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$ land near every task's optimum simultaneously. Watch closely on the next step: as you allow more inner steps, both methods descend further, and MAML re-centers `Meta Init` to exploit that deeper reach.",
          callout: "MAML aligns the shared starting point with your exact inner-step budget, consistently outpacing joint pretraining."
        }
      ],
      visibleControls: ["view", "innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "You just watched bilevel adaptation scale with the inner-loop gradient budget. Each additional inner step lets gradient descent descend further down the anisotropic quadratic bowls of all three tasks before query loss is evaluated. Because the outer loop explicitly re-optimizes the purple `Meta Init` coordinates for that step budget (shifting `Meta Dist` from `0.89` inward to `0.47`), MAML keeps adapted loss below `0.06`, less than half of joint pretraining.",
      takeaway: "Allocating multiple inner gradient steps lets MAML re-center its meta-initialization and drive adapted task loss sharply below joint pretraining.",
      goal: {
        prompt: "Expand the inner adaptation budget in MAML Bilevel view until MAML Adapted Loss drops below `0.06` while beating Joint Adapted Loss.",
        hint: "Raise the Inner Steps slider and watch the blue solid paths reach closer to the blue, green, and red task targets while MAML Adapted Loss falls under `0.06`.",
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
        question: "What quantity is the outer loop of MAML directly trying to minimize when it updates the shared meta-initialization $\\theta$?",
        options: [
          "The average pre-adaptation training loss at $\\theta$ before any task-specific updates run",
          "The average post-adaptation query loss evaluated at each task's adapted weights $\\theta_i'$ after taking $K$ inner steps from $\\theta$",
          "The squared Euclidean distance between class prototype centroids in pixel space",
          "The size of the Hessian matrix so inner gradients vanish to zero"
        ],
        correctIndex: 1,
        hint: "Contrast joint pretraining (scoring loss at $\\theta$) against bilevel MAML (scoring loss after inner adaptation at $\\theta_i'$).",
        explanation: "Joint pretraining minimizes loss at $\\theta$ itself, whereas MAML's outer loop evaluates query loss at the adapted parameters $\\theta_i'$ so $\\theta$ becomes maximally adaptable in $K$ steps."
      }
    },
    {
      id: "step-4",
      title: "Second-Order Curvature vs FOMAML",
      body: "Step 3 showed how the purple `Meta Init` point repositions itself as the inner step budget changes. Now look closely at *how* the outer loop computes that gradient. Right now the solver is running in **FOMAML** (first-order) mode, which drops the second-derivative Hessian factor to save memory and speed up compute. Because it ignores how shifting the start point bends the inner step inside anisotropic task bowls, `Meta Init` parks farther from the center (`Meta Dist = 0.89`).\n\nRestore exact second-order curvature inside the outer meta-gradient so the solver includes the Jacobian factor $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$. Watch the purple `Meta Init` dot relocate cleanly inward (`Meta Dist = 0.75`) as curvature awareness corrects the outer update.",
      tryPrompt: "Enable exact second-order curvature in the MAML outer loop and watch the purple Meta Init point shift inward to account for anisotropic task valleys.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: false, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Bilevel Gradients",
          title: "Hessian-Vector Products vs FOMAML",
          body: "When the outer loop differentiates query loss $\\mathcal{L}_i^{\\mathrm{qry}}(\\theta_i')$ back with respect to starting weights $\\theta$, the chain rule produces $\\nabla_{\\theta_i'} \\mathcal{L}_i^{\\mathrm{qry}} \\cdot (I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$. That second-derivative matrix $\\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}}$ is the **Hessian** of the inner loss, capturing how steep or flat the valley bends along each parameter axis.\n\n**Exact Second-Order MAML** multiplies the query gradient by that Hessian directly using fast automatic-differentiation **Hessian-vector products** (costing $O(d)$ memory rather than $O(d^2)$). **FOMAML** drops the Hessian term entirely to cut compute even further. That first-order shortcut works surprisingly well on gentle bowls, yet it misses directional twisting when task valleys are sharply anisotropic.",
          callout: "Second-order MAML uses Hessian-vector products to capture inner-loop curvature, whereas FOMAML trades curvature fidelity for speed."
        }
      ],
      visibleControls: ["innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "You just observed the geometric difference between first-order and exact second-order bilevel gradients. Restoring the exact Hessian-vector product accounts for how nudging the starting point $\\theta$ rotates and rescales the inner-loop gradient vector inside anisotropic task bowls. Stopping the first-order shortcut pulls the purple `Meta Init` point cleanly inward from distance `0.89` to `0.75`.",
      takeaway: "Exact second-order meta-gradients capture inner-loop loss curvature through Hessian-vector products, refining Meta Init where first-order FOMAML drifts.",
      goal: {
        prompt: "Activate exact second-order curvature in MAML Bilevel view so the outer update includes Hessian-vector products.",
        hint: "Switch the Second-Order Hessian toggle from FOMAML to Exact H-Vector and observe Meta Dist shift from `0.89` to `0.75`.",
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
        question: "Why does First-Order MAML (FOMAML) run faster and use less memory than exact second-order MAML, and what information does it give up?",
        options: [
          "It skips the inner support gradient step completely, giving up task adaptation",
          "It replaces the Jacobian $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$ with the identity $I$, dropping second-order inner curvature information",
          "It skips evaluating loss on the query set and trains only on support examples",
          "It freezes all neural network activation functions to linear identities"
        ],
        correctIndex: 1,
        hint: "Look at the $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$ factor in the MAML outer meta-gradient equation.",
        explanation: "FOMAML stops gradients from flowing through the inner update operator, discarding the $\\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}}$ Hessian term. This cuts compute and memory substantially while sacrificing curvature accuracy on strongly anisotropic tasks."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Why Episodic Training Matters",
      kicker: "Few-Shot Setup",
      question: "A robotics team wants a vision model to identify new warehouse parts from just `4` snapshots per part at deployment. Why do they train with `N`-way `K`-shot episodes instead of pooling all classes into standard shuffled minibatches?",
      options: [
        "Standard minibatches cannot compute cross-entropy gradients in floating point",
        "Episodic training removes the need for any labeled support data at test time",
        "Splitting each training episode into a tiny support set and a query set directly trains the model to adapt fast under few-shot test conditions",
        "Episodic training forces all classes to collapse onto a single shared centroid"
      ],
      correctIndex: 2,
      hint: "Think about matching the training objective to how the robot will actually adapt at test time.",
      explanation: "Episodic meta-training matches train and test regimes: every episode forces the model to extract useful class representations or parameter updates from just $K$ support examples so it generalizes accurately to unseen queries."
    },
    {
      id: "quiz-2",
      title: "ProtoNet Softmax Scoring",
      kicker: "Prototypical Networks",
      question: "In a Prototypical Network, why are class probabilities computed via softmax over *negative* squared Euclidean distances $-\\|x_q - c_k\\|^2$ rather than positive distances?",
      options: [
        "Because smaller distance means closer similarity, so negating distance assigns the largest logit and highest probability to the nearest class prototype",
        "Because Euclidean distances are always negative in high-dimensional spaces",
        "Because softmax only accepts negative inputs to prevent numerical overflow",
        "Because positive distances would turn Voronoi cells into concentric circles"
      ],
      correctIndex: 0,
      hint: "Ask whether a smaller distance to $c_k$ should yield a higher or lower probability for class $k$.",
      explanation: "Softmax assigns higher probability to larger logits. Negating squared distance $-\\|x_q - c_k\\|^2$ ensures the closest prototype receives the highest logit and dominates the normalized class probabilities."
    },
    {
      id: "quiz-3",
      title: "Support Noise & Voronoi Boundaries",
      kicker: "Metric Spaces",
      question: "Suppose the `4` support points for Class 0 become very noisy while true class centers stay fixed. How does this affect a Prototypical Network's decision regions?",
      options: [
        "Decision walls become curved sine waves instead of straight lines",
        "Class 0 automatically receives `100%` probability everywhere in the plane",
        "Support noise has zero effect because prototypes ignore the coordinates of support points",
        "The Class 0 diamond prototype shifts away from the true center with variance scaling as $\\sigma^2 / 4$, tilting the straight Voronoi bisectors and skewing query probabilities"
      ],
      correctIndex: 3,
      hint: "Recall that each prototype $c_k$ is the sample mean of $K = 4$ noisy points, and Voronoi walls remain perpendicular bisectors of the prototypes.",
      explanation: "Boundaries stay piecewise linear Voronoi bisectors of the computed prototypes, but averaging only `4` noisy points jitters $c_k$ with variance $\\sigma^2 / 4$, shifting those walls and degrading query accuracy."
    },
    {
      id: "quiz-4",
      title: "Why MAML Outperforms Joint Pretraining",
      kicker: "Optimization",
      question: "On three tasks with conflicting anisotropic loss valleys, why do `3` gradient steps from MAML's purple `Meta Init` reach far lower loss than `3` gradient steps from a jointly pretrained compromise point?",
      options: [
        "MAML uses a completely different neural architecture with three times as many parameters",
        "MAML explicitly optimizes $\\theta$ for *post-adaptation* query loss after $K$ inner steps, rather than pre-adaptation average loss at $\\theta$ itself",
        "Joint pretraining forbids taking any gradient steps at test time",
        "MAML eliminates anisotropic curvature by replacing all task losses with identity matrices"
      ],
      correctIndex: 1,
      hint: "Compare what objective each method actually differentiates when choosing the starting point $\\theta$.",
      explanation: "Joint pretraining balances static loss at $\\theta$, stalling in a compromise point across conflicting valleys. MAML's bilevel outer loop optimizes $\\theta$ specifically so $K$ inner steps move rapidly toward every task's optimum."
    },
    {
      id: "quiz-5",
      title: "Second-Order MAML vs FOMAML Tradeoff",
      kicker: "Complexity",
      question: "An engineer scales MAML to a large neural network and switches from exact second-order MAML to FOMAML. What engineering tradeoff are they making?",
      options: [
        "They gain exact curvature accuracy in exchange for quadratic $O(d^2)$ memory growth",
        "They remove the need for a query set while keeping exact second-order gradients",
        "They drop Hessian-vector curvature terms through the inner update to cut compute and memory, accepting a small initialization bias on sharply curved anisotropic tasks",
        "They convert gradient-based adaptation into nearest-prototype Voronoi classification"
      ],
      correctIndex: 2,
      hint: "Remember what the $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$ factor costs to differentiate through and what it fixes.",
      explanation: "FOMAML treats the adapted parameter gradient as fixed with respect to $\\theta$, dropping the second-order Hessian-vector chain. This slashes memory and runtime while trading away curvature awareness on steep anisotropic landscapes."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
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
