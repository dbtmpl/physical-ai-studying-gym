import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeChinchillaScalingAndMup } from "../../sim/rlMetaLlmCore";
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

export interface LabL2Sim {
  view: "isoflop" | "mup_emergence";
  log10Flops: number;
  paramTokenRatioScale: number;
  baseLr: number;
  useMuP: boolean;
  taskStepsK: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "isoflop",
  log10Flops: 21.0,
  paramTokenRatioScale: 1.8,
  baseLr: 0.025,
  useMuP: false,
  taskStepsK: 4
};

function toSimParams(params: LabParams): LabL2Sim {
  const viewRaw = String(params.view ?? "isoflop");
  const view: "isoflop" | "mup_emergence" = viewRaw === "mup_emergence" ? "mup_emergence" : "isoflop";
  const log10Flops = clamp(Number(params.log10Flops ?? 21.0), 19.0, 23.5);
  const paramTokenRatioScale = clamp(Number(params.paramTokenRatioScale ?? 1.8), 0.2, 5.0);
  const baseLr = clamp(Number(params.baseLr ?? 0.025), 0.005, 0.06);
  const useMuP = Boolean(params.useMuP ?? false);
  const taskStepsK = clamp(Math.round(Number(params.taskStepsK ?? 4)), 1, 10);

  const lastParamsKey = `${view}|${log10Flops.toFixed(2)}|${paramTokenRatioScale.toFixed(2)}|${baseLr.toFixed(3)}|${useMuP ? 1 : 0}|${taskStepsK}`;
  return { view, log10Flops, paramTokenRatioScale, baseLr, useMuP, taskStepsK, lastParamsKey };
}

function syncSimWithParams(sim: LabL2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL2Inspector: React.FC<LabInspectorProps<LabL2Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "isoflop", label: "IsoFLOP Frontier" },
        { key: "mup_emergence", label: "muP & Emergence" }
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
    p.view === "isoflop"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Log10 FLOPs: ${p.log10Flops.toFixed(1)}`),
            React.createElement("input", {
              type: "range",
              min: 19.0,
              max: 23.5,
              step: 0.5,
              value: p.log10Flops,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("log10Flops", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Token/Param Ratio Scale: ${p.paramTokenRatioScale.toFixed(2)}x`),
            React.createElement("input", {
              type: "range",
              min: 0.2,
              max: 5.0,
              step: 0.1,
              value: p.paramTokenRatioScale,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("paramTokenRatioScale", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Base Learning Rate: ${p.baseLr.toFixed(3)}`),
            React.createElement("input", {
              type: "range",
              min: 0.005,
              max: 0.06,
              step: 0.005,
              value: p.baseLr,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("baseLr", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
            React.createElement("label", { style: { color: PALETTE.ink, fontWeight: 600 } }, "Maximal Update Param (muP)"),
            React.createElement("input", {
              type: "checkbox",
              checked: p.useMuP,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("useMuP", e.target.checked),
              style: { width: "18px", height: "18px", cursor: "pointer" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Task Complexity K: ${p.taskStepsK}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 10,
              step: 1,
              value: p.taskStepsK,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("taskStepsK", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labL2ChinchillaScalingMup: LabDefinition<LabL2Sim> = {
  slug: "chinchilla-scaling-laws-mup-emergence",
  code: "L.2",
  pillarId: "pillar6_llm",
  title: "Scaling Laws, Chinchilla Compute-Optimal Frontiers & muP",
  shortTitle: "Scaling Laws & muP",
  subtitle: "Explore compute-optimal parameter-token allocation frontiers, Kaplan vs Chinchilla laws, and Maximal Update Parametrization transfer.",
  tags: ["LLMs & FMs", "ML Theory", "Foundational"],
  previewKind: "scaling-chinchilla",
  controlsSummary: "Switch between IsoFLOP frontier and muP width/emergence views, tune FLOP budget, token ratio, learning rate, muP toggle, and task complexity.",
  landmarkPapers: ["kaplan2020scaling", "hoffmann2022chinchilla", "yang2022mup"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL2Sim => toSimParams(params),
  resetSim: (sim: LabL2Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "overparam-kaplan",
      label: "Overparameterized Kaplan",
      description: "Traditional Kaplan allocation overindexing parameters relative to data under a fixed FLOP budget.",
      params: { view: "isoflop", log10Flops: 22.0, paramTokenRatioScale: 3.5, baseLr: 0.025, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "chinchilla-opt",
      label: "Chinchilla Optimal",
      description: "Compute-optimal allocation balancing parameters and tokens evenly around 20 tokens per parameter.",
      params: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 1.0, baseLr: 0.025, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "sp-unstable",
      label: "SP Unstable Width",
      description: "Standard Parametrization at width 4096 showing hyperparameter divergence at high learning rate.",
      params: { view: "mup_emergence", log10Flops: 21.0, paramTokenRatioScale: 1.0, baseLr: 0.04, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "mup-transfer",
      label: "muP Stable Transfer",
      description: "Maximal Update Parametrization maintaining stable feature learning and zero-shot LR transfer at width 4096.",
      params: { view: "mup_emergence", log10Flops: 21.0, paramTokenRatioScale: 1.0, baseLr: 0.04, useMuP: true, taskStepsK: 6 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Analysis View",
      options: [
        { label: "IsoFLOP Frontier", value: "isoflop" },
        { label: "muP & Emergence", value: "mup_emergence" }
      ]
    },
    {
      kind: "slider",
      key: "log10Flops",
      label: "Log10 FLOP Budget C",
      min: 19.0,
      max: 23.5,
      step: 0.5,
      visibleWhen: (p: LabParams) => String(p.view ?? "isoflop") === "isoflop"
    },
    {
      kind: "slider",
      key: "paramTokenRatioScale",
      label: "Token/Param Ratio Scale",
      min: 0.2,
      max: 5.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "isoflop") === "isoflop"
    },
    {
      kind: "slider",
      key: "baseLr",
      label: "Base Learning Rate",
      min: 0.005,
      max: 0.06,
      step: 0.005,
      visibleWhen: (p: LabParams) => String(p.view ?? "isoflop") === "mup_emergence"
    },
    {
      kind: "toggle",
      key: "useMuP",
      label: "Maximal Update Param (muP)",
      onLabel: "muP Enabled",
      offLabel: "Standard Param (SP)",
      visibleWhen: (p: LabParams) => String(p.view ?? "isoflop") === "mup_emergence"
    },
    {
      kind: "slider",
      key: "taskStepsK",
      label: "Task Complexity K",
      min: 1,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "isoflop") === "mup_emergence"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Training Budget",
      title: "The 6ND FLOP Accounting Principle",
      body: "Training a Transformer with $N$ non-embedding parameters on $D$ tokens requires approximately $C \\approx 6ND$ floating-point operations. For a fixed compute budget $C$, scaling parameters and tokens requires navigating an isoFLOP trade-off curve.",
      callout: "Compute budget couples parameter count $N$ and token count $D$ tightly.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 1.0 }
    },
    {
      id: "intro-2",
      kicker: "Scaling Laws",
      title: "Kaplan vs Chinchilla Optimal Frontiers",
      body: "Kaplan et al. (2020) suggested allocating compute mostly to parameters rather than tokens. Hoffmann et al. (2022) at DeepMind showed models were heavily overparameterized and under-trained, establishing the compute-optimal ratio of ~20 tokens per parameter.",
      callout: "Chinchilla proved optimal scaling allocates parameters and tokens in equal proportion.",
      presetPatch: { view: "isoflop", log10Flops: 22.0, paramTokenRatioScale: 2.8 }
    },
    {
      id: "intro-3",
      kicker: "Hyperparameters",
      title: "The Width Scaling Problem in Standard Parametrization",
      body: "In Standard Parametrization (SP), optimal learning rates shrink as model width grows, requiring expensive hyperparameter re-tuning when scaling up from small test models to giant frontier architectures.",
      callout: "SP learning rates drift with width, breaking hyperparameter transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false }
    },
    {
      id: "intro-4",
      kicker: "Feature Learning",
      title: "Maximal Update Parametrization (muP)",
      body: "Yang et al. (2022) developed muP to ensure that feature representations evolve stably across all layers as width goes to infinity. This allows optimal learning rates tuned on small models to transfer zero-shot to arbitrarily wide models.",
      callout: "muP guarantees stable feature learning and zero-shot LR transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true }
    },
    {
      id: "intro-5",
      kicker: "Capabilities",
      title: "Smooth Loss vs Discontinuous Emergence",
      body: "While cross-entropy loss decays smoothly as a power law of compute, downstream exact-match performance often exhibits sharp knee-like emergence on complex reasoning tasks [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder).",
      callout: "Smooth cross-entropy loss exponentiates into abrupt capability jumps.",
      presetPatch: { view: "mup_emergence", taskStepsK: 6, useMuP: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Reaching the Chinchilla Optimal Frontier",
      body: "In the IsoFLOP view, the left panel plots validation loss against model parameter size $N$ for a fixed training FLOP budget. The green dot marks the Chinchilla compute-optimal minimum, while the orange dot tracks your allocation governed by the Token/Param Ratio Scale. Move the ratio scale down toward 1.0 so your loss matches the optimal minimum.",
      tryPrompt: "Move paramTokenRatioScale down into [0.85, 1.15] so userLoss hits the Chinchilla minimum.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 3.5 },
      visibleControls: ["log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Allocating too many parameters leaves too few training tokens, raising cross-entropy loss above the compute-optimal curve.",
      takeaway: "Compute-optimal training balances parameters and data tokens at approximately 20 tokens per parameter.",
      goal: {
        prompt: "Move Token/Param Ratio Scale into [0.85, 1.15] in IsoFLOP view.",
        check: (sim: LabL2Sim) => sim.view === "isoflop" && sim.paramTokenRatioScale >= 0.85 && sim.paramTokenRatioScale <= 1.15,
        progressText: (sim: LabL2Sim) => `Ratio Scale = ${sim.paramTokenRatioScale.toFixed(2)}x (target 0.85..1.15)`
      },
      formalization: {
        label: "Chinchilla Power Law",
        formula: "L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}",
        citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
      },
      microCheck: {
        question: "According to Hoffmann et al. (2022), approximately how many tokens per parameter should a compute-optimal LLM receive?",
        options: [
          "2 tokens per parameter",
          "20 tokens per parameter",
          "200 tokens per parameter",
          "2000 tokens per parameter"
        ],
        correctIndex: 1,
        explanation: "Chinchilla scaling analysis established an optimal ratio of roughly 20 tokens per model parameter for standard autoregressive LLMs."
      }
    },
    {
      id: "step-2",
      title: "Outperforming Kaplan at Scale",
      body: "The right panel compares optimal loss against the older Kaplan allocation and your current allocation. Raise the Log10 FLOP budget from 19.5 up to 22.0 or higher. Observe how the gap between compute-optimal loss and Kaplan's overparameterized loss widens significantly at scale.",
      tryPrompt: "Raise log10Flops from 19.5 to >= 22.0 to observe optimalLoss < kaplanLoss widening.",
      presetPatch: { view: "isoflop", log10Flops: 19.5, paramTokenRatioScale: 1.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Budget Scaling",
          title: "Why Kaplan Overestimated Parameter Scaling",
          body: "Kaplan et al. under-trained their models because they held learning rate schedules fixed and restricted token counts, leading them to recommend larger models with fewer tokens.",
          callout: "Watch the loss divergence grow at higher FLOP budgets."
        }
      ],
      visibleControls: ["log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation: "At large compute budgets, under-training penalizes oversized models severely, making Chinchilla allocation essential.",
      takeaway: "Compute-optimal allocations yield substantial loss reductions over legacy scaling laws as budgets increase.",
      goal: {
        prompt: "Raise Log10 FLOP Budget to 22.0 or higher in IsoFLOP view.",
        check: (sim: LabL2Sim) => sim.view === "isoflop" && sim.log10Flops >= 22.0,
        progressText: (sim: LabL2Sim) => `Log10 FLOPs = ${sim.log10Flops.toFixed(1)} (target >= 22.0)`
      },
      formalization: {
        label: "Optimal Allocations",
        formula: "N \\propto C^a, \\quad D \\propto C^b, \\quad a \\approx 0.5, \\ b \\approx 0.5",
        citations: ["hoffmann2022chinchilla"]
      },
      microCheck: {
        question: "Why did Kaplan et al. (2020) recommend larger parameter counts than Chinchilla for the same compute budget?",
        options: [
          "They used optimal learning rate schedules for every model size",
          "Their models were under-trained on too few tokens",
          "They accounted for inference hardware memory bandwidth",
          "They used Maximal Update Parametrization"
        ],
        correctIndex: 1,
        explanation: "Kaplan models were under-trained; when models are trained to convergence across varied token counts, the optimal token-to-param ratio rises to ~20."
      }
    },
    {
      id: "step-3",
      title: "Stabilizing Width with muP",
      body: "Switch to the muP & Emergence view. The left panel plots validation loss across model widths up to 4096. With Standard Parametrization (SP) at a high learning rate (baseLr: 0.04), wide models diverge. Toggle Maximal Update Parametrization (useMuP = true) to stabilize feature learning across width.",
      tryPrompt: "Enable useMuP = true with baseLr: 0.04 to stabilize width 4096 learning.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hyperparameter Transfer",
          title: "The Promise of muP",
          body: "Without muP, scaling model width requires re-tuning learning rates from scratch. muP scales weight initializations and feature learning rates so optimal hyperparameters transfer from small proxies to giant models.",
          callout: "Toggle muP to eliminate divergence in wide networks."
        }
      ],
      visibleControls: ["baseLr", "useMuP", "taskStepsK"],
      visibleLayers: ["mup"],
      focusHandles: ["sim-handle"],
      whyExplanation: "muP scales hidden-to-hidden and input-to-hidden learning rates inversely with width so feature updates remain bounded as width approaches infinity.",
      takeaway: "Maximal Update Parametrization enables zero-shot hyperparameter transfer across arbitrary model widths.",
      goal: {
        prompt: "Enable muP in muP & Emergence view.",
        check: (sim: LabL2Sim) => sim.view === "mup_emergence" && sim.useMuP === true,
        progressText: (sim: LabL2Sim) => `useMuP = ${sim.useMuP ? "Enabled" : "Disabled"}`
      },
      formalization: {
        label: "muP Feature Scaling",
        formula: "\\Delta W \\propto \\frac{1}{\\sqrt{width}}, \\quad \\eta_{\\text{embed}} \\propto \\text{width}^0",
        citations: ["yang2022mup"]
      },
      microCheck: {
        question: "What is the primary benefit of Maximal Update Parametrization (muP)?",
        options: [
          "It reduces training FLOPs by half",
          "It allows learning rates tuned on small models to transfer zero-shot to arbitrarily wide models",
          "It eliminates the need for activation functions",
          "It forces token-to-parameter ratios to equal 20"
        ],
        correctIndex: 1,
        explanation: "muP ensures feature learning stability as width goes to infinity, enabling zero-shot transfer of optimal learning rates."
      }
    },
    {
      id: "step-4",
      title: "Sharpening Emergence Knees",
      body: "The right panel plots smooth token prediction accuracy alongside discontinuous exact-match accuracy across compute scales. Raise Task Complexity K from 1 to 6 or higher to observe how multi-step reasoning creates a sharp phase transition knee in exact-match performance.",
      tryPrompt: "Raise taskStepsK from 1 to >= 6 to sharpen the exact-match emergence knee.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 1 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Capabilities",
          title: "Mirage vs Real Emergence",
          body: "Recent analyses show that apparent emergent abilities can depend on nonlinear evaluation metrics. Raising task complexity sharpens true algorithmic phase transitions.",
          callout: "Watch the exact-match curve shift into a sharp emergence knee."
        }
      ],
      visibleControls: ["taskStepsK", "useMuP"],
      visibleLayers: ["emergence"],
      focusHandles: ["sim-handle"],
      whyExplanation: "When a task requires composing multiple sequential sub-operations, accuracy compounds nonlinearly, producing sharp capability emergence.",
      takeaway: "Exact-match metrics exhibit sharp capability knees even when underlying cross-entropy loss decays smoothly.",
      goal: {
        prompt: "Raise Task Complexity K to 6 or higher in muP & Emergence view.",
        check: (sim: LabL2Sim) => sim.view === "mup_emergence" && sim.taskStepsK >= 6,
        progressText: (sim: LabL2Sim) => `Task Complexity K = ${sim.taskStepsK} (target >= 6)`
      },
      formalization: {
        label: "Nonlinear Emergence",
        formula: "\\text{ExactMatch} = (\\text{TokenAcc})^K",
        citations: ["kaplan2020scaling", "yang2022mup"]
      },
      microCheck: {
        question: "Why do downstream exact-match metrics often show sharp 'emergent' capability jumps while cross-entropy loss decays smoothly?",
        options: [
          "Because cross-entropy loss is measured on different tokens",
          "Because nonlinear metrics exponentiate token-level probabilities into multi-step success criteria",
          "Because hardware precision drops at large scales",
          "Because muP artificially accelerates learning"
        ],
        correctIndex: 1,
        explanation: "Multiplying probabilities across sequential reasoning steps transforms smooth power-law token accuracy into a sharp sigmoidal knee."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "FLOP Accounting",
      kicker: "Compute Budgets",
      question: "What is the standard approximation for training a Transformer with $N$ non-embedding parameters on $D$ tokens?",
      options: [
        "$C \\approx 2ND$",
        "$C \\approx 4ND$",
        "$C \\approx 6ND$",
        "$C \\approx 12ND$"
      ],
      correctIndex: 2,
      hint: "Count forward activations and backward weight gradients.",
      explanation: "Standard transformer training accounts for ~2 FLOPs/param per token in the forward pass and ~4 FLOPs/param in the backward pass, totaling $6ND$ FLOPs."
    },
    {
      id: "quiz-2",
      title: "Scaling Exponents",
      kicker: "Kaplan vs Chinchilla",
      question: "How do Kaplan et al. (2020) and Hoffmann et al. (2022) differ in their optimal compute allocation recommendations?",
      options: [
        "Kaplan recommended allocating more compute to tokens, while Chinchilla recommended more parameters",
        "Kaplan recommended allocating more compute to parameters, while Chinchilla showed parameters and tokens should scale equally",
        "Both agreed on exactly 10 tokens per parameter",
        "Kaplan used muP while Chinchilla used Standard Parametrization"
      ],
      correctIndex: 1,
      hint: "Kaplan favored large models; Chinchilla balanced data and parameters.",
      explanation: "Kaplan suggested $N \\propto C^{0.73}, D \\propto C^{0.27}$, whereas Chinchilla showed equal exponents $a \\approx 0.5, b \\approx 0.5$ (~20 tokens/param)."
    },
    {
      id: "quiz-3",
      title: "IsoFLOP Allocation",
      kicker: "Frontiers",
      question: "What does an IsoFLOP curve plot?",
      options: [
        "Model parameter count against training time in hours",
        "Validation loss against parameter size $N$ (or token count $D$) under a fixed compute budget $C$",
        "Learning rate against model width",
        "Exact-match accuracy against parameter count"
      ],
      correctIndex: 1,
      hint: "IsoFLOP means constant FLOP budget while trading off $N$ and $D$.",
      explanation: "An IsoFLOP curve fixes total compute $C = 6ND$ and evaluates loss across different splits of $N$ and $D$ to find the compute-optimal minimum."
    },
    {
      id: "quiz-4",
      title: "muP Transfer",
      kicker: "Maximal Update",
      question: "What makes Maximal Update Parametrization (muP) superior to Standard Parametrization when scaling model width?",
      options: [
        "It eliminates the need for GPU memory caching",
        "It doubles training throughput",
        "It guarantees zero validation loss",
        "It keeps feature learning stable at infinite width, allowing zero-shot learning rate transfer"
      ],
      correctIndex: 3,
      hint: "Think about tuning learning rates for 100B parameter models.",
      explanation: "muP ensures feature updates remain stable as width grows, avoiding the costly re-tuning of learning rates required by Standard Parametrization."
    },
    {
      id: "quiz-5",
      title: "Emergence Metrics",
      kicker: "Capabilities",
      question: "Which factor heavily influences whether a capability appears 'emergent' versus smoothly gradual?",
      options: [
        "The choice of evaluation metric nonlinearity (such as exact-match over multi-step tasks)",
        "The batch size used during pre-training",
        "The number of attention heads in the first layer",
        "The optimizer weight decay coefficient"
      ],
      correctIndex: 0,
      hint: "Consider how token accuracy compounds into multi-step task success.",
      explanation: "Nonlinear evaluation metrics like exact-match score transform smooth token-level power laws into sharp emergent capability knees."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Chinchilla Compute-Optimal Scaling Derivation",
      category: "theory",
      markdown: "Hoffmann et al. (2022) parameterized validation loss as $L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}$. Minimizing $L$ subject to $6ND = C$ yields optimal allocation power laws $N \\propto C^a$ and $D \\propto C^b$.",
      formula: "a = \\frac{\\beta}{\\alpha + \\beta}, \\quad b = \\frac{\\alpha}{\\alpha + \\beta}",
      citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
    },
    {
      id: "dd-2",
      title: "Maximal Update Parametrization Mechanics",
      category: "architecture",
      markdown: "Yang et al. (2022) proved that tensor programs in feature-learning parametrization require specific parameter-wise learning rate scalings (e.g. $1/\\text{width}$ for hidden weights and $\\text{width}^0$ for embeddings) to maintain non-trivial feature evolution at infinite width.",
      formula: "\\eta_W = \\Theta(\\text{width}^{-1}), \\quad \\eta_{\\text{embed}} = \\Theta(1)",
      citations: ["yang2022mup"]
    },
    {
      id: "dd-3",
      title: "Task Complexity & Emergent Abilities",
      category: "systems",
      markdown: "Complex reasoning tasks evaluated via exact-match string comparison compound error probabilities across steps, turning smooth cross-entropy trends into sharp phase transition curves.",
      formula: "P(\\text{success}) = \\prod_{t=1}^K P(\\text{step}_t)",
      citations: ["kaplan2020scaling", "yang2022mup"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL2Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 12,
        radius: 9,
        label: "drag budget/lr"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL2Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "isoflop") {
        sim.paramTokenRatioScale = clamp(sim.paramTokenRatioScale + pointer.dx * 0.005, 0.2, 5.0);
        sim.log10Flops = clamp(sim.log10Flops + pointer.dy * 0.002, 19.0, 23.5);
      } else {
        sim.baseLr = clamp(sim.baseLr + pointer.dx * 0.0005, 0.005, 0.06);
        sim.taskStepsK = clamp(Math.round(sim.taskStepsK + pointer.dy * 0.02), 1, 10);
      }
    }
  },

  getHud: (sim: LabL2Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const result = computeChinchillaScalingAndMup({
      log10Flops: sim.log10Flops,
      paramTokenRatioScale: sim.paramTokenRatioScale,
      baseLr: sim.baseLr,
      useMuP: sim.useMuP,
      taskStepsK: sim.taskStepsK
    });

    if (sim.view === "isoflop") {
      return [
        { label: "Opt Loss", value: result.optimalLoss.toFixed(3), tone: "green" },
        { label: "User Loss", value: result.userLoss.toFixed(3), tone: "orange" },
        { label: "Opt N", value: `${(result.optimalN / 1e9).toFixed(2)}B`, tone: "blue" },
        { label: "Opt D", value: `${(result.optimalD / 1e9).toFixed(2)}B`, tone: "purple" }
      ];
    } else {
      const wPoint = result.widthCurve[result.widthCurve.length - 1];
      return [
        { label: "Width 4096 Loss", value: (sim.useMuP ? wPoint.mupLoss : wPoint.spLoss).toFixed(3), tone: sim.useMuP ? "blue" : "red" },
        { label: "muP Mode", value: sim.useMuP ? "Enabled" : "Disabled", tone: sim.useMuP ? "green" : "orange" },
        { label: "Base LR", value: sim.baseLr.toFixed(3), tone: "ink" },
        { label: "Task K", value: String(sim.taskStepsK), tone: "purple" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL2Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const result = computeChinchillaScalingAndMup({
      log10Flops: sim.log10Flops,
      paramTokenRatioScale: sim.paramTokenRatioScale,
      baseLr: sim.baseLr,
      useMuP: sim.useMuP,
      taskStepsK: sim.taskStepsK
    });

    if (sim.view === "isoflop") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `IsoFLOP Curve (10^${sim.log10Flops.toFixed(1)} FLOPs)`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Loss Comparison & Allocation", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: IsoFLOP curve plot
      ctx.save();
      const plotX = left.x + 44;
      const plotY = left.y + 36;
      const plotW = Math.max(80, left.w - 64);
      const plotH = Math.max(60, left.h - 70);

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const curve = result.isoFlopCurve;
      if (curve.length > 1) {
        const minN = Math.log10(curve[0].N);
        const maxN = Math.log10(curve[curve.length - 1].N);
        const losses = curve.map((c) => c.loss);
        const minL = Math.min(...losses) - 0.05;
        const maxL = Math.max(...losses) + 0.05;

        // Draw curve
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < curve.length; i++) {
          const c = curve[i];
          const nx = clamp(Math.log10(c.N), minN, maxN);
          const px = plotX + ((nx - minN) / (maxN - minN)) * plotW;
          const py = plotY + plotH - ((c.loss - minL) / (maxL - minL)) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Optimal minimum dot (green)
        const optN = clamp(Math.log10(result.optimalN), minN, maxN);
        const optPx = plotX + ((optN - minN) / (maxN - minN)) * plotW;
        const optPy = plotY + plotH - ((result.optimalLoss - minL) / (maxL - minL)) * plotH;
        ctx.fillStyle = PALETTE.green;
        ctx.beginPath();
        ctx.arc(optPx, optPy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // User allocation dot (orange)
        const userN = clamp(Math.log10(result.userN), minN, maxN);
        const userPx = plotX + ((userN - minN) / (maxN - minN)) * plotW;
        const userPy = plotY + plotH - ((result.userLoss - minL) / (maxL - minL)) * plotH;
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(userPx, userPy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Axis labels
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(`Log N: min`, plotX, plotY + plotH + 14);
        ctx.textAlign = "right";
        ctx.fillText(`max`, plotX + plotW, plotY + plotH + 14);
      }

      // Right panel: Horizontal comparison bars
      const rx = right.x + 16;
      let ry = right.y + 24;
      const rw = Math.max(80, right.w - 32);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText("Validation Loss Comparison", rx, ry);
      ry += 18;

      const maxLossVal = Math.max(result.optimalLoss, result.userLoss, result.kaplanLoss) * 1.1;
      const bars = [
        { label: "Optimal Loss", val: result.optimalLoss, color: PALETTE.green },
        { label: "User Loss", val: result.userLoss, color: PALETTE.orange },
        { label: "Kaplan Loss", val: result.kaplanLoss, color: PALETTE.amber }
      ];

      for (const b of bars) {
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "10px sans-serif";
        ctx.fillText(`${b.label}: ${b.val.toFixed(3)}`, rx, ry);
        ry += 12;

        const bw = clamp((b.val / maxLossVal) * rw, 4, rw);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, 12);
        ctx.fillStyle = b.color;
        ctx.fillRect(rx, ry, bw, 12);
        ry += 20;
      }

      ry += 4;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      const optNB = (result.optimalN / 1e9).toFixed(2);
      const optDB = (result.optimalD / 1e9).toFixed(2);
      ctx.fillText(isCompact ? `Opt N:${optNB}B D:${optDB}B` : `Optimal N: ${optNB}B params | D: ${optDB}B tokens`, rx, ry);
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `muP Width Scaling (LR: ${sim.baseLr.toFixed(3)})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, `Capability Emergence (K=${sim.taskStepsK})`, undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: widthCurve (spLoss red dashed vs mupLoss blue solid)
      ctx.save();
      const plotX = left.x + 44;
      const plotY = left.y + 36;
      const plotW = Math.max(80, left.w - 64);
      const plotH = Math.max(60, left.h - 70);

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const wCurve = result.widthCurve;
      if (wCurve.length > 1) {
        const minW = wCurve[0].width;
        const maxW = wCurve[wCurve.length - 1].width;
        const allLosses = wCurve.flatMap((c) => [c.spLoss, c.mupLoss]);
        const minL = Math.min(...allLosses) - 0.05;
        const maxL = Math.max(...allLosses) + 0.05;

        // SP Loss (red)
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = 0; i < wCurve.length; i++) {
          const c = wCurve[i];
          const px = plotX + ((c.width - minW) / (maxW - minW)) * plotW;
          const py = plotY + plotH - ((c.spLoss - minL) / (maxL - minL)) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // muP Loss (blue)
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < wCurve.length; i++) {
          const c = wCurve[i];
          const px = plotX + ((c.width - minW) / (maxW - minW)) * plotW;
          const py = plotY + plotH - ((c.mupLoss - minL) / (maxL - minL)) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(isCompact ? "SP(R) vs muP(B)" : "SP (red dashed) vs muP (blue solid)", plotX, plotY - 6);
        ctx.fillText("Width 128", plotX, plotY + plotH + 14);
        ctx.textAlign = "right";
        ctx.fillText("4096", plotX + plotW, plotY + plotH + 14);
      }

      // Right panel: emergenceCurve (tokenAcc green vs exactMatchAcc purple)
      const eCurve = result.emergenceCurve;
      if (eCurve.length > 1) {
        const plotX2 = right.x + 44;
        const plotY2 = right.y + 36;
        const plotW2 = Math.max(80, right.w - 64);
        const plotH2 = Math.max(60, right.h - 70);

        ctx.fillStyle = "#ffffff";
        ctx.fillRect(plotX2, plotY2, plotW2, plotH2);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.strokeRect(plotX2, plotY2, plotW2, plotH2);

        const minC = eCurve[0].log10C;
        const maxC = eCurve[eCurve.length - 1].log10C;

        // Token Acc (green)
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < eCurve.length; i++) {
          const c = eCurve[i];
          const px = plotX2 + ((c.log10C - minC) / (maxC - minC)) * plotW2;
          const py = plotY2 + plotH2 - c.tokenAcc * plotH2;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Exact Match Acc (purple)
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < eCurve.length; i++) {
          const c = eCurve[i];
          const px = plotX2 + ((c.log10C - minC) / (maxC - minC)) * plotW2;
          const py = plotY2 + plotH2 - c.exactMatchAcc * plotH2;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(isCompact ? "Tok(G) vs Exact(P)" : "Token Acc (green) vs Exact (purple)", plotX2, plotY2 - 6);
        ctx.fillText("Log C 18", plotX2, plotY2 + plotH2 + 14);
        ctx.textAlign = "right";
        ctx.fillText("24", plotX2 + plotW2, plotY2 + plotH2 + 14);
      }
      ctx.restore();
    }

    const handles = labL2ChinchillaScalingMup.getHandles
      ? labL2ChinchillaScalingMup.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL2Inspector
};
