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
      title: "Learning to Classify from Four Snapshots",
      body: "A field robot sees three new terrain hazards with only four labeled examples each. **Meta-learning** (\"learning to learn\") trains across short **episodes** that mirror `N`-way `K`-shot testing (`3`-way `4`-shot here). Each episode pairs a labeled **support set** (`4` points per class) with an unlabeled **query point** (orange star). Left shows blue, green, and red clusters, diamond prototypes, and Voronoi cells; right shows class probabilities. This extends uncertainty ideas from [Lab M.3](#lab=bias-variance-evidence-laplace).",
      callout: "Episodic training mirrors few-shot deployment by splitting each task into support and query sets.",
      presetPatch: { view: "protonet", supportSpread: 0.45, queryX: 0.15, queryY: 0.2 }
    },
    {
      id: "intro-2",
      kicker: "Metric Prototyping",
      title: "Prototypical Networks & Voronoi Partitions",
      body: "**Prototypical Networks (ProtoNets)** solve few-shot episodes without extra gradient updates at test time. For each class $k$, the model averages its four support embeddings into one white-centered diamond **class prototype** $c_k$. It then classifies any query point $x_q$ by applying a **softmax** over negative squared Euclidean distances $-\\|x_q - c_k\\|^2$, so closer prototypes receive exponentially higher probability (`78.7%` for Class 2 at default settings). The shaded regions mark the **Voronoi partition**, assigning every point in space to its nearest prototype centroid.",
      callout: "Averaging each support class into one prototype turns classification into nearest-centroid distance.",
      presetPatch: { view: "protonet", supportSpread: 0.2, queryX: -0.5, queryY: -0.5 }
    },
    {
      id: "intro-3",
      kicker: "Task Anisotropy",
      title: "Why Joint Average Initialization Fails",
      body: "Metric averaging works for classification, yet robotics tasks often require adapting model parameters directly to new physics or goals. A naive approach pools all tasks together and optimizes one shared compromise initialization that minimizes their average loss. When tasks have **anisotropic valleys** (bowls that are steep along one axis and shallow along another) pointing toward conflicting optima (`Task 0` blue, `Task 1` green, `Task 2` red), that joint average stalls in a rigid middle ground. As the orange dashed trajectories show, a few fast gradient steps from the compromise point still leave large task loss.",
      callout: "Standard joint pretraining balances conflicting losses instead of optimizing for rapid adaptation.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: false, innerLr: 0.1 }
    },
    {
      id: "intro-4",
      kicker: "Bilevel Optimization",
      title: "Model-Agnostic Meta-Learning (MAML)",
      body: "**MAML** optimizes a **bilevel (two-loop) objective** for fast adaptation. In the **inner loop**, each task takes $K$ fast support steps ($K \\ge 3$ in our test) from a shared **meta-initialization** $\\theta$: $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$. In the **outer loop**, MAML updates $\\theta$ to minimize post-adaptation query loss across all tasks. Blue solid paths depart from the purple `Meta Init` dot and converge much faster than orange dashed joint paths.",
      callout: "MAML optimizes the starting point theta so just a few inner steps land close to every task optimum.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: true, innerLr: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Hessian Approximations",
      title: "Second-Order Hessians vs FOMAML",
      body: "Differentiating through $\\theta_i'$ invokes the **Hessian curvature factor** $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$ via the chain rule. **Exact Hessian-Vector MAML** retains this second-derivative term to navigate steep anisotropic valleys accurately. **First-Order MAML (FOMAML)** drops the Hessian for speed and lower memory, risking a shifted initialization. This bilevel loop links directly to policy adaptation in [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic).",
      callout: "Keeping the Hessian aligns the outer update with inner-loop curvature, while FOMAML trades it for speed.",
      presetPatch: { view: "maml", innerSteps: 3, useSecondOrder: false, innerLr: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Tighten ProtoNet Support Dispersion",
      body: "Why does noisy support data blur few-shot decisions even when class centers stay fixed? Right now Support Spread is wide (`0.85`), scattering the four labeled points of each class across the 2D box and pulling the diamond prototypes off their true centers. The right panel translates squared distance from the orange query star directly into softmax probabilities (`Class 0: 3.9%`, `Class 1: 2.7%`, `Class 2: 93.3%`). Lower Support Spread to `0.30` or below to cluster each hazard tightly around its center and stabilize the Voronoi borders.",
      tryPrompt: "Lower Support Spread to 0.30 or below in ProtoNet view.",
      presetPatch: { view: "protonet", supportSpread: 0.85, queryX: 0.15, queryY: 0.2 },
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "Each prototype is the sample mean of only four support examples, so its estimation variance scales with the spread squared divided by `4`. Tightening dispersion pulls the diamond centroids back toward their true class means, stopping random support outliers from skewing the nearest-centroid partition.",
      takeaway: "Low support dispersion sharpens prototypical classification confidence.",
      goal: {
        prompt: "Lower Support Spread to 0.30 or lower in ProtoNet view.",
        check: (sim: LabR3Sim) => sim.view === "protonet" && sim.supportSpread <= 0.3,
        progressText: (sim: LabR3Sim) => `Support spread = ${sim.supportSpread.toFixed(2)} (target <= 0.30)`
      },
      formalization: {
        label: "Prototypical Distance Softmax",
        formula: "p(y=k|x) = \\frac{\\exp(-\\|x - c_k\\|^2)}{\\sum_{k'} \\exp(-\\|x - c_{k'}\\|^2)}",
        citations: ["snell2017protonet", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "How does a Prototypical Network classify a new query point?",
        options: [
          "By passing the query through a deep transformer backbone without prototypes",
          "By computing the inner product against random projection weights",
          "By applying softmax over negative squared Euclidean distances to class prototype centroids",
          "By running reinforcement learning rollout trajectories"
        ],
        correctIndex: 2,
        explanation: "ProtoNets classify queries based on distance to mean class embeddings in the learned metric space."
      }
    },
    {
      id: "step-2",
      title: "Shift Query Position for Class 0 Confidence",
      body: "Knowing where a query lands relative to the class prototypes determines how confident the classifier is. Currently the orange star sits near the border between blue Class 0 and green Class 1 at `(0.15, -0.40)`, leaving probabilities nearly tied (`41.2%` vs `43.1%`, with `15.7%` on Class 2). Drag the orange star left or slide Query X Pos to `-0.75` or below so it enters the blue Class 0 Voronoi basin. Watch the Class 0 probability bar surge past `55%` (reaching `92.9%` at `-0.75`) as squared distance favors `C0 Proto`.",
      tryPrompt: "Shift Query X Pos to -0.75 or below so Class 0 probability exceeds 55%.",
      presetPatch: { view: "protonet", supportSpread: 0.25, queryX: 0.15, queryY: -0.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Voronoi Geometry",
          title: "Decision Boundaries in Metric Space",
          body: "Why are the walls between colored Voronoi cells completely straight lines rather than curved circles? Set the squared distances to two prototypes equal: $\\|x - c_1\\|^2 = \\|x - c_2\\|^2$. Expanding both sides gives $\\|x\\|^2 - 2c_1^T x + \\|c_1\\|^2 = \\|x\\|^2 - 2c_2^T x + \\|c_2\\|^2$, and the quadratic $\\|x\\|^2$ terms cancel out identically! That leaves a linear perpendicular-bisector hyperplane splitting the space into convex Voronoi cells where distance differences shift softmax probabilities exponentially.",
          callout: "Drag the query star across the straight bisector to flip class confidence rapidly."
        }
      ],
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "Because the softmax logits equal negative squared distances, sliding left toward `C0 Proto` simultaneously shrinks its penalty and enlarges the squared penalties to Class 1 and Class 2. Once across the perpendicular bisector, exponentiating that growing logit gap concentrates probability mass sharply onto Class 0.",
      takeaway: "Query classification reflects relative proximity to class prototype vectors.",
      goal: {
        prompt: "Shift Query X Pos to -0.75 or lower in ProtoNet view.",
        check: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return sim.view === "protonet" && sim.queryX <= -0.75 && res.queryProbs[0] > 0.55;
        },
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `Query X = ${sim.queryX.toFixed(2)}, Class 0 Prob = ${(res.queryProbs[0] * 100).toFixed(1)}% (target > 55%)`;
        }
      },
      formalization: {
        label: "Voronoi Partition",
        formula: "V_k = \\{x : \\|x - c_k\\|^2 \\le \\|x - c_{k'}\\|^2 \\ \\forall k'\\}",
        citations: ["snell2017protonet", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What shape do decision boundaries take in a Prototypical Network embedding space?",
        options: [
          "Concentric fractal spirals",
          "Random disjoint point clouds",
          "Linear Voronoi tessellations formed by equidistant hyperplanes between prototypes",
          "Periodic sine waves"
        ],
        correctIndex: 2,
        explanation: "Squared Euclidean distance comparison creates piecewise linear Voronoi partition boundaries."
      }
    },
    {
      id: "step-3",
      title: "Raise Inner Adaptation Steps in MAML",
      body: "Switching from metric classification to gradient adaptation tests how far a few steps can carry a shared starting point. In the MAML Bilevel view, the left panel maps 2D parameter space with three task optima (`Task 0` blue, `Task 1` green, `Task 2` red), orange dashed joint paths, and blue solid MAML paths from the purple `Meta Init` dot. With only `1` inner step, `MAML Adapted Loss` (`0.274`) already halves `Joint Adapted Loss` (`0.559`). Raise Inner Steps to `3` or higher so both curves descend further and MAML drops to `0.059` versus `0.130` for joint pretraining.",
      tryPrompt: "Raise Inner Steps to 3 or higher in MAML Bilevel view.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: true, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bilevel Adaptation",
          title: "Adapting in Few Gradient Steps",
          body: "Multi-task pretraining parks weights at the curvature-weighted average of all three bowls, leaving steep task axes far away. MAML optimizes a **bilevel objective** instead. Its outer loop moves the purple `Meta Init` point so $K$ inner steps $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$ land near every task optimum at once. Raising `Inner Steps` lets both methods progress further, while MAML pulls `Meta Init` inward (`0.89` to `0.48`) for sharply lower loss.",
          callout: "Watch the blue solid MAML paths reach task optima much faster than orange dashed joint paths."
        }
      ],
      visibleControls: ["view", "innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "Each extra inner step lets gradient descent travel further down the curved quadratic bowls of all three tasks before query loss is scored. Because the outer loop explicitly re-optimizes the shared start point for that exact step budget, MAML stays roughly twice as accurate as the fixed joint average.",
      takeaway: "Multi-step inner adaptation enables rapid task-specific fine-tuning.",
      goal: {
        prompt: "Raise Inner Steps to 3 or higher in MAML Bilevel view.",
        check: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return sim.view === "maml" && sim.innerSteps >= 3 && res.mamlAdaptedLoss < res.jointAdaptedLoss;
        },
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `Inner steps = ${sim.innerSteps}, MAML Loss = ${res.mamlAdaptedLoss.toFixed(2)}, Joint Loss = ${res.jointAdaptedLoss.toFixed(2)}`;
        }
      },
      formalization: {
        label: "MAML Inner Update",
        formula: "\\theta'_i = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)",
        citations: ["finn2017maml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the primary objective of the MAML outer loop?",
        options: [
          "To maximize the training loss on all tasks simultaneously",
          "To optimize the meta-initialization parameters for rapid adaptation after inner steps",
          "To compute exact class prototype centroids",
          "To eliminate all gradient updates entirely"
        ],
        correctIndex: 1,
        explanation: "The outer loop evaluates loss on query sets after inner adaptation, updating $\\theta$ for fast few-shot transfer."
      }
    },
    {
      id: "step-4",
      title: "Enable Second-Order Hessian Meta-Gradient",
      body: "Differentiating back through an inner gradient step exposes how sensitive that update is to local loss curvature. Right now Second-Order Hessian is set to `FOMAML`, which ignores second derivatives and parks `Meta Init` further from the center (`Meta Dist = 0.89`, `MAML Loss = 0.10` at `2` steps). Large neural models sometimes accept this shortcut to save memory and compute. Toggle Second-Order Hessian to `Exact H-Vector` so the outer loop restores the curvature factor $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$, shifting `Meta Init` visibly inward to `0.75`.",
      tryPrompt: "Toggle Second-Order Hessian to Exact H-Vector in MAML view.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: false, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Bilevel Gradients",
          title: "Hessian-Vector Products vs FOMAML",
          body: "Differentiating query loss back through an inner step $\\theta_i' = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_i^{\\mathrm{sup}}(\\theta)$ introduces the Jacobian factor $(I - \\alpha \\nabla_\\theta^2 \\mathcal{L}_i^{\\mathrm{sup}})$. **Exact Hessian-Vector MAML** applies that matrix to the query gradient without storing a full Hessian. **FOMAML** drops the Hessian term entirely to cut compute and memory. That shortcut works on gentle bowls but misses steep anisotropic curvature where valleys bend.",
          callout: "Toggle Exact H-Vector to watch the purple Meta Init dot shift under curvature correction."
        }
      ],
      visibleControls: ["innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "Restoring the exact Hessian-vector product accounts for how shifting the starting point twists the inner-loop gradient vector itself across anisotropic task axes. As a result, the outer loop stops treating adapted directions as fixed and relocates `Meta Init` cleanly from distance `0.89` to `0.75`.",
      takeaway: "Second-order meta-gradients capture task curvature for optimal initialization.",
      goal: {
        prompt: "Toggle Second-Order Hessian to Exact H-Vector in MAML view.",
        check: (sim: LabR3Sim) => sim.view === "maml" && sim.useSecondOrder === true,
        progressText: (sim: LabR3Sim) => `Second-order Hessian: ${sim.useSecondOrder ? "Exact H-Vector" : "FOMAML"}`
      },
      formalization: {
        label: "MAML Outer Meta-Gradient",
        formula: "\\nabla_\\theta \\mathcal{L}_i^{\\mathrm{qry}}(\\theta'_i) = \\nabla_{\\theta'_i} \\mathcal{L}_i^{\\mathrm{qry}} \\left( I - \\alpha \\nabla^2_{\\theta} \\mathcal{L}_i^{\\mathrm{sup}} \\right)",
        citations: ["finn2017maml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What does First-Order MAML (FOMAML) omit to save computation?",
        options: [
          "The inner adaptation step itself",
          "The second-order Hessian terms of the inner objective",
          "The query set loss evaluation",
          "The model activation functions"
        ],
        correctIndex: 1,
        explanation: "FOMAML drops the Hessian term $\\nabla^2_{\\theta} \\mathcal{L}$ during backpropagation through the inner update."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Episodic Training",
      kicker: "Few-Shot Setup",
      question: "Why does meta-learning use episodic training tasks rather than standard batch training?",
      options: [
        "To ensure every batch has identical class distributions",
        "To bypass neural network backpropagation completely",
        "To simulate few-shot test conditions during training by splitting episodes into support and query sets",
        "To reduce dataset sizes to a single image"
      ],
      correctIndex: 2,
      hint: "Episodic tasks mirror the N-way K-shot evaluation protocol.",
      explanation: "Episodic training trains models to adapt rapidly from a small support set to query targets, matching downstream few-shot usage."
    },
    {
      id: "quiz-2",
      title: "ProtoNet Distance Metric",
      kicker: "Prototypical Networks",
      question: "How are query probabilities computed from prototype centroids in Prototypical Networks?",
      options: [
        "Softmax over negative squared Euclidean distances to prototype vectors",
        "Cosine similarity without softmax normalization",
        "Matrix multiplication with learned dense weights",
        "Decision tree threshold splits"
      ],
      correctIndex: 0,
      hint: "Euclidean distance squared forms negative logits.",
      explanation: "Prototypical Networks apply softmax over $-||x - c_k||^2$, assigning high probability to the closest prototype."
    },
    {
      id: "quiz-3",
      title: "Voronoi Partition Geometry",
      kicker: "Metric Spaces",
      question: "What geometric property characterizes the decision boundaries of a ProtoNet with fixed prototypes?",
      options: [
        "Concentric circles around the origin",
        "Parallel horizontal stripes",
        "Random bezier curves",
        "Voronoi tessellations formed by perpendicular bisectors between prototypes"
      ],
      correctIndex: 3,
      hint: "Equidistant points form linear bisectors.",
      explanation: "Points equidistant to two prototype centroids form linear bisector hyperplanes creating Voronoi cells."
    },
    {
      id: "quiz-4",
      title: "MAML Bilevel Objective",
      kicker: "Optimization",
      question: "What makes MAML a bilevel optimization problem?",
      options: [
        "It uses two separate neural network architectures simultaneously",
        "The outer loop optimizes meta-parameters while the inner loop adapts task parameters on support data",
        "It trains on two datasets at alternating time steps",
        "It requires two GPUs to run forward passes"
      ],
      correctIndex: 1,
      hint: "Inner adaptation feeds into outer evaluation.",
      explanation: "Bilevel structure involves an inner gradient optimization on $\\theta'$ nested inside an outer meta-initialization update on $\\theta$."
    },
    {
      id: "quiz-5",
      title: "FOMAML Approximation",
      kicker: "Complexity",
      question: "What is the primary computational benefit of First-Order MAML (FOMAML) over second-order MAML?",
      options: [
        "It eliminates the need for any gradient steps",
        "It reduces model parameter count to zero",
        "It avoids computing costly Hessian-vector products by dropping second-order derivative chains",
        "It guarantees convergence in a single iteration"
      ],
      correctIndex: 2,
      hint: "Second-order derivatives involve Hessian computations.",
      explanation: "FOMAML approximates meta-gradients by ignoring second-order Hessian terms, significantly reducing memory and compute overhead."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Prototypical Networks for Few-Shot Learning",
      category: "theory",
      markdown: "Snell, Swersky, and Zemel (2017) demonstrated that few-shot classification can be solved effectively by computing Euclidean distance to class prototype representations in a learned embedding space.",
      formula: "p(y=c|x) = \\frac{\\exp(-||f_\\phi(x) - c_c||^2)}{\\sum_{c'} \\exp(-||f_\\phi(x) - c_{c'}||^2)}",
      citations: ["snell2017protonet"]
    },
    {
      id: "dd-2",
      title: "Model-Agnostic Meta-Learning for Fast Adaptation",
      category: "architecture",
      markdown: "Finn, Abbeel, and Levine (2017) introduced MAML as a gradient-based meta-learning algorithm compatible with any model trained via gradient descent, optimizing initial parameters for rapid few-shot transfer.",
      formula: "\\min_\\theta \\sum_{i} \\mathcal{L}_{T_i}(f_{\\theta - \\alpha \\nabla_\\theta \\mathcal{L}_{T_i}(f_\\theta)})",
      citations: ["finn2017maml"]
    },
    {
      id: "dd-3",
      title: "Advanced Meta-Learning & Bilevel Systems",
      category: "systems",
      markdown: "UvA Deep Learning Tutorials cover comprehensive meta-learning paradigms, contrasting metric-based Prototypical Networks with optimization-based MAML and amortized adaptation architectures.",
      formula: "\\nabla_\\theta \\mathcal{L}_{\\text{meta}} = \\sum_t \\nabla_{\\theta'_t} \\mathcal{L}_{\\text{query}} \\nabla_\\theta \\theta'_t",
      citations: ["lippe2025uvadlc"]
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
