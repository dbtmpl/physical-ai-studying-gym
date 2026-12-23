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

function toSimParams(params: LabParams): LabR3Sim {
  const viewRaw = String(params.view ?? "protonet");
  const view: "protonet" | "maml" = viewRaw === "maml" ? "maml" : "protonet";
  const supportSpread = clamp(Number(params.supportSpread ?? 0.45), 0.15, 0.95);
  const queryX = clamp(Number(params.queryX ?? 0.15), -1.8, 1.8);
  const queryY = clamp(Number(params.queryY ?? 0.2), -1.8, 1.8);
  const innerLr = clamp(Number(params.innerLr ?? 0.25), 0.05, 0.35);
  const innerSteps = clamp(Math.round(Number(params.innerSteps ?? 2)), 1, 5);
  const useSecondOrder = Boolean(params.useSecondOrder ?? true);

  const lastParamsKey = `${view}|${supportSpread.toFixed(3)}|${queryX.toFixed(2)}|${queryY.toFixed(2)}|${innerLr.toFixed(2)}|${innerSteps}|${useSecondOrder}`;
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
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Query X: ${p.queryX.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: -1.8,
              max: 1.8,
              step: 0.05,
              value: p.queryX,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("queryX", parseFloat(e.target.value)),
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
      title: "Learning to Learn from Sparse Data",
      body: "Standard neural networks require thousands of examples to generalize. Meta-learning trains models on distributions of tasks, dividing each episode into a support set for rapid adaptation and a query set for evaluating generalization. This builds upon foundational concepts covered in [Lab M.3](#lab=bias-variance-evidence-laplace).",
      callout: "Episodes split tasks into support adaptation and query evaluation sets.",
      presetPatch: { view: "protonet", supportSpread: 0.45, queryX: 0.15, queryY: 0.2 }
    },
    {
      id: "intro-2",
      kicker: "Metric Prototyping",
      title: "Prototypical Networks & Voronoi Partitions",
      body: "Prototypical Networks compute a class prototype as the mean embedding of its support samples. Query points are classified by computing squared Euclidean distances to each prototype, inducing crisp Voronoi decision boundaries across the embedding space.",
      callout: "Prototypes define class centroids for distance-based softmax classification.",
      presetPatch: { view: "protonet", supportSpread: 0.2, queryX: -0.5, queryY: -0.5 }
    },
    {
      id: "intro-3",
      kicker: "Task Anisotropy",
      title: "Why Joint Average Initialization Fails",
      body: "When tasks require opposing directions in parameter space, training a single joint initialization via standard average gradient descent lands in suboptimal compromise valleys that require too many gradient steps to adapt.",
      callout: "Compromise initializations create high adaptation resistance across diverse tasks.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: false, innerLr: 0.1 }
    },
    {
      id: "intro-4",
      kicker: "Bilevel Optimization",
      title: "Model-Agnostic Meta-Learning (MAML)",
      body: "MAML optimizes a meta-initialization vector such that a small number of gradient descent steps on task support data yields maximal performance on task query data. This bilevel objective trains the model specifically for fast adaptability.",
      callout: "The outer loop optimizes initial parameters for rapid inner-loop adaptation.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: true, innerLr: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Hessian Approximations",
      title: "Second-Order Hessians vs FOMAML",
      body: "Exact bilevel differentiation requires computing Hessian matrices of the inner adaptation loss with respect to meta-parameters. First-Order MAML (FOMAML) drops these second-order terms for computational efficiency, connecting closely with sequential control ideas in [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic).",
      callout: "FOMAML approximates meta-gradients by ignoring second-order Jacobian chains.",
      presetPatch: { view: "maml", innerSteps: 3, useSecondOrder: false, innerLr: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Tighten ProtoNet Support Dispersion",
      body: "In the Prototypical Networks view, the left panel displays support points for three classes, diamond prototype centroids, and a movable query star. The right panel plots posterior classification probabilities. Tighten supportSpread from its wide starting value down to 0.30 or below to witness clustering clarity.",
      tryPrompt: "Lower Support Spread to 0.30 or below in ProtoNet view.",
      presetPatch: { view: "protonet", supportSpread: 0.85, queryX: 0.15, queryY: 0.2 },
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "Narrower support clusters reduce intra-class variance, sharpening prototype centroids and separating Voronoi partition boundaries.",
      takeaway: "Low support dispersion sharpens prototypical classification confidence.",
      goal: {
        prompt: "Lower Support Spread to 0.30 or lower in ProtoNet view.",
        check: (sim: LabR3Sim) => sim.view === "protonet" && sim.supportSpread <= 0.3,
        progressText: (sim: LabR3Sim) => `supportSpread = ${sim.supportSpread.toFixed(2)} (target <= 0.30)`
      },
      formalization: {
        label: "Prototypical Distance Softmax",
        formula: "p(y=c|x) = \\frac{\\exp(-||x - c_k||^2)}{\\sum_{k'} \\exp(-||x - c_{k'}||^2)}",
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
      body: "Drag the query star in the left panel or adjust Query X slider to the left (<= -0.75) towards Class 0. Observe how the Class 0 probability bar in the right panel surges above 0.55 as the query crosses the Voronoi boundary.",
      tryPrompt: "Shift Query X to -0.75 or below so Class 0 probability exceeds 0.55.",
      presetPatch: { view: "protonet", supportSpread: 0.25, queryX: 0.15, queryY: 0.2 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Voronoi Geometry",
          title: "Decision Boundaries in Metric Space",
          body: "Equidistant hyperplanes form convex Voronoi cells around each prototype centroid.",
          callout: "Watch query probabilities update instantly as you cross cell borders."
        }
      ],
      visibleControls: ["supportSpread", "queryX"],
      visibleLayers: ["protonet"],
      focusHandles: ["query-handle"],
      whyExplanation: "Moving closer to a prototype centroid diminishes squared Euclidean distance, exponentially dominating the softmax denominator.",
      takeaway: "Query classification reflects relative proximity to class prototype vectors.",
      goal: {
        prompt: "Shift Query X to -0.75 or lower in ProtoNet view.",
        check: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return sim.view === "protonet" && sim.queryX <= -0.75 && res.queryProbs[0] > 0.55;
        },
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `queryX = ${sim.queryX.toFixed(2)}, Class 0 Prob = ${(res.queryProbs[0] * 100).toFixed(1)}% (target > 55%)`;
        }
      },
      formalization: {
        label: "Voronoi Partition",
        formula: "V_c = \\{x : ||x - c_c|| \\le ||x - c_{c'}|| \\ \\forall c'\\}",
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
      body: "Switch to the MAML Bilevel view. The left panel shows 2D parameter space with three task optima dots, joint compromise trajectories (orange dashed), and MAML trajectories (blue solid). Raise innerSteps from 1 to 3 or higher so MAML adapted loss drops below joint adapted loss.",
      tryPrompt: "Switch to MAML view and raise Inner Steps to 3 or higher.",
      presetPatch: { view: "maml", innerSteps: 1, useSecondOrder: true, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bilevel Adaptation",
          title: "Adapting in Few Gradient Steps",
          body: "MAML optimizes initialization parameters so a few gradient updates steer the model directly to task-specific optima.",
          callout: "Compare the blue MAML trajectories against orange joint compromise paths."
        }
      ],
      visibleControls: ["innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "More inner adaptation steps allow the adapted parameters to traverse further down task loss surfaces from the meta-initialization point.",
      takeaway: "Multi-step inner adaptation enables rapid task-specific fine-tuning.",
      goal: {
        prompt: "Raise Inner Steps to 3 or higher in MAML view.",
        check: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return sim.view === "maml" && sim.innerSteps >= 3 && res.mamlAdaptedLoss < res.jointAdaptedLoss;
        },
        progressText: (sim: LabR3Sim) => {
          const res = computeProtoNetAndMaml(sim);
          return `innerSteps = ${sim.innerSteps}, MAML Loss = ${res.mamlAdaptedLoss.toFixed(2)}, Joint Loss = ${res.jointAdaptedLoss.toFixed(2)}`;
        }
      },
      formalization: {
        label: "MAML Inner Update",
        formula: "\\theta'_i = \\theta - \\alpha \\nabla_\\theta \\mathcal{L}_{T_i}(f_\\theta)",
        citations: ["finn2017maml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the primary objective of the MAML outer loop?",
        options: [
          "To maximize the training loss on all tasks simultaneously",
          "To optimize the meta-initialization parameters $\\theta$ for rapid adaptation after inner steps",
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
      body: "Toggle Second-Order Hessian from false (FOMAML) to true in the MAML view. Notice how exact Hessian-vector products accurately account for how the inner gradient direction changes with respect to meta-parameters.",
      tryPrompt: "Toggle Second-Order Hessian to true in MAML view.",
      presetPatch: { view: "maml", innerSteps: 2, useSecondOrder: false, innerLr: 0.25 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Bilevel Gradients",
          title: "Hessian-Vector Products vs FOMAML",
          body: "Second-order MAML differentiates through the inner gradient update, capturing curvature via Jacobian-vector products.",
          callout: "Observe the trajectory refinement when second-order Hessians are active."
        }
      ],
      visibleControls: ["innerSteps", "innerLr", "useSecondOrder"],
      visibleLayers: ["maml"],
      focusHandles: ["maml-handle"],
      whyExplanation: "Ignoring second-order Hessian terms in FOMAML introduces approximation error when task loss surfaces have high curvature.",
      takeaway: "Second-order meta-gradients capture task curvature for optimal initialization.",
      goal: {
        prompt: "Toggle Second-Order Hessian to true in MAML view.",
        check: (sim: LabR3Sim) => sim.view === "maml" && sim.useSecondOrder === true,
        progressText: (sim: LabR3Sim) => `useSecondOrder = ${sim.useSecondOrder}`
      },
      formalization: {
        label: "MAML Outer Meta-Gradient",
        formula: "\\nabla_\\theta \\mathcal{L}_{T_i}(f_{\\theta'_i}) = \\nabla_{\\theta'_i} \\mathcal{L}_{T_i} \\left( I - \\alpha \\nabla^2_{\\theta} \\mathcal{L}_{T_i} \\right)",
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
        "The outer loop optimizes meta-parameters $\\theta$ while the inner loop adapts parameters $\\theta'$ on task support data",
        "It trains on two datasets at alternating time steps",
        "It requires two GPUs to run forward passes"
      ],
      correctIndex: 1,
      hint: "Inner adaptation feeds into outer evaluation.",
      explanation: "Bilevel structure involves an inner gradient optimization nested inside an outer meta-initialization update."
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
      const left = panels.left;
      const plotX = left.x + 16;
      const plotY = left.y + 48;
      const plotW = left.w - 32;
      const plotH = left.h - 62;
      const hx = plotX + ((sim.queryX + 1.8) / 3.6) * plotW;
      const hy = plotY + ((1.8 - sim.queryY) / 3.6) * plotH;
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
          x: left.x + left.w - 48,
          y: left.y + left.h - 14,
          radius: 10,
          label: "drag inner lr"
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR3Sim) => {
    if (handleId === "query-handle") {
      sim.queryX = clamp(sim.queryX + pointer.dx * 0.02, -1.8, 1.8);
      sim.queryY = clamp(sim.queryY + pointer.dy * 0.02, -1.8, 1.8);
    } else if (handleId === "maml-handle") {
      sim.innerLr = clamp(sim.innerLr + pointer.dx * 0.005, 0.05, 0.35);
    }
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
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: Voronoi grid & support clusters & prototypes & query star
      ctx.save();
      const plotX = left.x + 16;
      const plotY = left.y + 26;
      const plotW = left.w - 32;
      const plotH = left.h - 40;

      // Background grid box
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const toScreen = (vx: number, vy: number): [number, number] => {
        const sx = plotX + (vx + 1.8) / 3.6 * plotW;
        const sy = plotY + (1.8 - vy) / 3.6 * plotH;
        return [sx, sy];
      };

      // Draw soft Voronoi background tint from kernel voronoiGrid
      const vGrid = res.voronoiGrid;
      const gRows = vGrid.length;
      const gCols = vGrid[0]?.length ?? 14;
      const cellW = plotW / gCols;
      const cellH = plotH / gRows;
      const vorColors = ["rgba(59, 130, 246, 0.10)", "rgba(16, 185, 129, 0.10)", "rgba(239, 68, 68, 0.10)"];
      for (let r = 0; r < gRows; r++) {
        for (let c = 0; c < gCols; c++) {
          ctx.fillStyle = vorColors[vGrid[r][c]] ?? vorColors[0];
          ctx.fillRect(plotX + c * cellW, plotY + r * cellH, cellW + 0.5, cellH + 0.5);
        }
      }

      // Draw support points
      const classColors = [PALETTE.blue, PALETTE.green, PALETTE.red];
      for (let c = 0; c < 3; c++) {
        const pts = res.supportPoints[c];
        ctx.fillStyle = classColors[c];
        for (const pt of pts) {
          const [sx, sy] = toScreen(pt[0], pt[1]);
          ctx.beginPath();
          ctx.arc(sx, sy, 4, 0, Math.PI * 2);
          ctx.fill();
        }
        // Prototype diamond
        const proto = res.prototypes[c];
        const [psx, psy] = toScreen(proto[0], proto[1]);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = classColors[c];
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(psx, psy - 7);
        ctx.lineTo(psx + 7, psy);
        ctx.lineTo(psx, psy + 7);
        ctx.lineTo(psx - 7, psy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = c === 1 ? "right" : "left";
        ctx.textBaseline = "alphabetic";
        const pxLabel = c === 1 ? psx - 10 : psx + 10;
        ctx.fillText(isCompact ? `C${c}` : `C${c} Proto`, pxLabel, psy + 3);
      }

      // Query star
      const [qsx, qsy] = toScreen(res.prototypes ? sim.queryX : 0, res.prototypes ? sim.queryY : 0);
      ctx.fillStyle = PALETTE.orange;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      // Draw star
      for (let i = 0; i < 5; i++) {
        const angle = (i * 4 * Math.PI) / 5 - Math.PI / 2;
        const rOuter = 8;
        const rInner = 3.5;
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
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Query", qsx + 10, qsy - 4);
      ctx.restore();

      // Right panel: 3 horizontal probability bars
      ctx.save();
      const rx = right.x + 16;
      let ry = right.y + 28;
      const rw = Math.max(80, right.w - 32);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Query Class Probabilities", rx, ry);
      ry += isCompact ? 18 : 24;

      const probs = res.queryProbs;
      for (let c = 0; c < 3; c++) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "10px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`Class ${c}`, rx, ry);

        const barY = ry + 4;
        const barH = 14;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);

        const pWidth = Math.max(2, Math.min(rw, probs[c] * rw));
        ctx.fillStyle = classColors[c];
        ctx.fillRect(rx, barY, pWidth, barH);

        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "right";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`${(probs[c] * 100).toFixed(1)}%`, rx + rw, barY - 2);

        ry += isCompact ? 32 : 38;
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      if (ry + 14 < right.y + right.h) {
        ctx.fillText("Softmax over -||x - proto||^2", rx, ry);
      }
      ctx.restore();

    } else {
      // MAML View
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "MAML Parameter Space [-2, 2]", undefined, PALETTE.purple);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Bilevel Loss & Distance", undefined, PALETTE.blue);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 2D parameter space
      ctx.save();
      const plotX = left.x + 16;
      const plotY = left.y + 26;
      const plotW = left.w - 32;
      const plotH = left.h - 40;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const toScreenMaml = (vx: number, vy: number): [number, number] => {
        const sx = plotX + (vx + 2.0) / 4.0 * plotW;
        const sy = plotY + (2.0 - vy) / 4.0 * plotH;
        return [sx, sy];
      };

      // Draw task optima dots matching kernel taskOptima
      const taskOptima: [number, number][] = [[-1.2, 0.8], [1.3, 0.7], [0.0, -1.2]];
      const taskColors = [PALETTE.blue, PALETTE.green, PALETTE.red];
      for (let t = 0; t < 3; t++) {
        const [tsx, tsy] = toScreenMaml(taskOptima[t][0], taskOptima[t][1]);
        ctx.fillStyle = taskColors[t];
        ctx.beginPath();
        ctx.arc(tsx, tsy, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = t === 1 ? "right" : "left";
        ctx.textBaseline = "alphabetic";
        const labelX = t === 1 ? tsx - 8 : tsx + 8;
        ctx.fillText(isCompact ? `T${t}` : `Task ${t}`, labelX, tsy + 3);
      }

      // Draw joint trajectories (orange dashed)
      const jointTrajs = res.jointTrajectories;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      for (const traj of jointTrajs) {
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

      // Draw maml trajectories (blue solid)
      const mamlTrajs = res.mamlTrajectories;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      for (const traj of mamlTrajs) {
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

      // Meta init point from actual computed trajectory start
      const metaInitPt = res.mamlTrajectories[0]?.[0] ?? [0.0, 0.0];
      const [mix, miy] = toScreenMaml(metaInitPt[0], metaInitPt[1]);
      ctx.fillStyle = PALETTE.purple;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(mix, miy, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(isCompact ? "Init" : "Meta Init theta", mix, miy - 10);
      ctx.restore();

      // Right panel: Comparison bars for adapted loss and meta init distance
      ctx.save();
      const rx = right.x + 16;
      let ry = right.y + 28;
      const rw = Math.max(80, right.w - 32);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Adapted Loss Comparison", rx, ry);
      ry += isCompact ? 18 : 24;

      const maxLoss = Math.max(2.5, res.jointAdaptedLoss, res.mamlAdaptedLoss);
      const jLossW = Math.max(4, Math.min(rw, (res.jointAdaptedLoss / maxLoss) * rw));
      const mLossW = Math.max(4, Math.min(rw, (res.mamlAdaptedLoss / maxLoss) * rw));

      // Joint Loss Bar
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rx, ry, jLossW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Joint Adapted Loss: ${res.jointAdaptedLoss.toFixed(2)}`, rx, ry - 3);
      ry += isCompact ? 28 : 34;

      // MAML Loss Bar
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, mLossW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`MAML Adapted Loss: ${res.mamlAdaptedLoss.toFixed(2)}`, rx, ry - 3);
      ry += isCompact ? 28 : 34;

      // Meta Init Distance & Inner LR
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Meta Init Distance: ${res.metaInitDistance.toFixed(2)}`, rx, ry);
      }
      ry += isCompact ? 16 : 20;
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Inner LR alpha: ${sim.innerLr.toFixed(2)} | Steps: ${sim.innerSteps}`, rx, ry);
      }
      ry += isCompact ? 16 : 20;
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Second Order Hessian: ${sim.useSecondOrder ? "Enabled (Exact)" : "Disabled (FOMAML)"}`, rx, ry);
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
