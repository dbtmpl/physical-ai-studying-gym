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

function parseView(raw: unknown): "isoflop" | "mup_emergence" {
  return String(raw ?? "isoflop") === "mup_emergence" ? "mup_emergence" : "isoflop";
}

function buildParamsKey(s: Omit<LabL2Sim, "lastParamsKey">): string {
  return `${s.view}|${s.log10Flops.toFixed(2)}|${s.paramTokenRatioScale.toFixed(2)}|${s.baseLr.toFixed(
    3
  )}|${s.useMuP ? 1 : 0}|${s.taskStepsK}`;
}

function toSimParams(params: LabParams): LabL2Sim {
  const view = parseView(params.view);
  const log10Flops = clamp(Number(params.log10Flops ?? 21.0), 19.0, 23.5);
  const paramTokenRatioScale = clamp(Number(params.paramTokenRatioScale ?? 1.8), 0.2, 5.0);
  const baseLr = clamp(Number(params.baseLr ?? 0.025), 0.005, 0.06);
  const useMuP = Boolean(params.useMuP ?? false);
  const taskStepsK = clamp(Math.round(Number(params.taskStepsK ?? 4)), 1, 10);

  const base = { view, log10Flops, paramTokenRatioScale, baseLr, useMuP, taskStepsK };
  return { ...base, lastParamsKey: buildParamsKey(base) };
}

function syncSimWithParams(sim: LabL2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getTrackBounds(panel: { x: number; y: number; w: number; h: number }): {
  trackX: number;
  trackW: number;
  handleY: number;
} {
  const padX = panel.w < 240 ? 22 : 30;
  const trackX = panel.x + padX;
  const trackW = Math.max(48, panel.w - padX * 2);
  const handleY = panel.y + panel.h - 11;
  return { trackX, trackW, handleY };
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
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Log10 FLOP Budget C: ${p.log10Flops.toFixed(1)}`
            ),
            React.createElement("input", {
              type: "range",
              min: 19.0,
              max: 23.5,
              step: 0.5,
              value: p.log10Flops,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("log10Flops", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Token/Param Ratio Scale: ${p.paramTokenRatioScale.toFixed(2)}x`
            ),
            React.createElement("input", {
              type: "range",
              min: 0.2,
              max: 5.0,
              step: 0.1,
              value: p.paramTokenRatioScale,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("paramTokenRatioScale", parseFloat(e.target.value)),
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
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Base Learning Rate: ${p.baseLr.toFixed(3)}`
            ),
            React.createElement("input", {
              type: "range",
              min: 0.005,
              max: 0.06,
              step: 0.005,
              value: p.baseLr,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("baseLr", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
            React.createElement(
              "label",
              { style: { color: PALETTE.ink, fontWeight: 600 } },
              "Maximal Update Param (muP)"
            ),
            React.createElement("input", {
              type: "checkbox",
              checked: p.useMuP,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("useMuP", e.target.checked),
              style: { width: "18px", height: "18px", cursor: "pointer" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Task Complexity K: ${p.taskStepsK}`
            ),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 10,
              step: 1,
              value: p.taskStepsK,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("taskStepsK", parseInt(e.target.value, 10)),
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
  subtitle:
    "Explore compute-optimal parameter-token allocation frontiers, Kaplan vs Chinchilla laws, and Maximal Update Parametrization transfer.",
  tags: ["LLMs & FMs", "ML Theory", "Foundational"],
  previewKind: "scaling-chinchilla",
  controlsSummary:
    "Switch between IsoFLOP frontier and muP width/emergence views, tune FLOP budget, token ratio, learning rate, muP toggle, and task complexity.",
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
      description:
        "Traditional Kaplan allocation overindexing parameters relative to data under a fixed FLOP budget.",
      params: {
        view: "isoflop",
        log10Flops: 22.0,
        paramTokenRatioScale: 3.5,
        baseLr: 0.025,
        useMuP: false,
        taskStepsK: 4
      }
    },
    {
      id: "chinchilla-opt",
      label: "Chinchilla Optimal",
      description:
        "Compute-optimal allocation balancing parameters and tokens evenly around 20 tokens per parameter.",
      params: {
        view: "isoflop",
        log10Flops: 21.0,
        paramTokenRatioScale: 1.0,
        baseLr: 0.025,
        useMuP: false,
        taskStepsK: 4
      }
    },
    {
      id: "sp-unstable",
      label: "SP Unstable Width",
      description:
        "Standard Parametrization at width 4096 showing hyperparameter divergence at high learning rate.",
      params: {
        view: "mup_emergence",
        log10Flops: 21.0,
        paramTokenRatioScale: 1.0,
        baseLr: 0.04,
        useMuP: false,
        taskStepsK: 4
      }
    },
    {
      id: "mup-transfer",
      label: "muP Stable Transfer",
      description:
        "Maximal Update Parametrization maintaining stable feature learning and zero-shot LR transfer at width 4096.",
      params: {
        view: "mup_emergence",
        log10Flops: 21.0,
        paramTokenRatioScale: 1.0,
        baseLr: 0.04,
        useMuP: true,
        taskStepsK: 6
      }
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
      visibleWhen: (p: LabParams) => parseView(p.view) === "isoflop"
    },
    {
      kind: "slider",
      key: "paramTokenRatioScale",
      label: "Token/Param Ratio Scale",
      min: 0.2,
      max: 5.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => parseView(p.view) === "isoflop"
    },
    {
      kind: "slider",
      key: "baseLr",
      label: "Base Learning Rate",
      min: 0.005,
      max: 0.06,
      step: 0.005,
      visibleWhen: (p: LabParams) => parseView(p.view) === "mup_emergence"
    },
    {
      kind: "toggle",
      key: "useMuP",
      label: "Maximal Update Param (muP)",
      onLabel: "muP Enabled",
      offLabel: "Standard Param (SP)",
      visibleWhen: (p: LabParams) => parseView(p.view) === "mup_emergence"
    },
    {
      kind: "slider",
      key: "taskStepsK",
      label: "Task Complexity K",
      min: 1,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => parseView(p.view) === "mup_emergence"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Compute Budget Trade-Off",
      title: "Bigger Brain or More Reading Under Fixed FLOPs?",
      body: "Suppose you hold a fixed GPU cluster budget of $10^{21}$ floating-point operations: should you train a massive parameter brain on brief text, or a leaner model reading far more tokens? Because training cost obeys $C \\approx 6ND$, parameters $N$ and tokens $D$ compete directly. On screen right now, the left panel plots the blue isoFLOP U-curve with a green compute-optimal minimum dot and an orange current-allocation dot, while the right panel stacks green, orange, and amber loss bars above a bottom draggable handle.",
      callout: "A fixed compute budget $C \\approx 6ND$ locks model size and data volume in a tight trade-off.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 2.5 }
    },
    {
      id: "intro-2",
      kicker: "Scaling Laws",
      title: "Kaplan vs Chinchilla Optimal Frontiers",
      body: "Kaplan et al. (2020) suggested allocating compute mostly to parameter count rather than training tokens. Hoffmann et al. (2022) proved those models were heavily under-trained, establishing the compute-optimal Chinchilla frontier of roughly 20 tokens per parameter.",
      callout: "Chinchilla proved optimal scaling grows parameters and tokens in equal proportion.",
      presetPatch: { view: "isoflop", log10Flops: 22.0, paramTokenRatioScale: 2.8 }
    },
    {
      id: "intro-3",
      kicker: "Hyperparameters",
      title: "The Width Scaling Problem in Standard Parametrization",
      body: "In Standard Parametrization (SP), the stable learning rate shrinks as model width grows. Hyperparameters tuned on a small proxy network cause activations and gradients to diverge when transferred directly to a width-4096 frontier architecture.",
      callout: "SP optimal learning rates drift with width, breaking hyperparameter transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "intro-4",
      kicker: "Feature Learning",
      title: "Maximal Update Parametrization (muP)",
      body: "Yang et al. (2022) derived Maximal Update Parametrization (muP) so that feature updates remain bounded across all hidden layers as width grows toward infinity. Learning rates tuned on small models transfer zero-shot to wide models.",
      callout: "muP guarantees stable feature learning and zero-shot learning rate transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 4 }
    },
    {
      id: "intro-5",
      kicker: "Capabilities",
      title: "Smooth Loss vs Discontinuous Emergence",
      body: "While cross-entropy loss decays smoothly as a power law of compute, downstream exact-match accuracy over $K$-step tasks often exhibits sharp capability knees, bridging the decoder blocks of [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) to frontier scaling.",
      callout: "Smooth cross-entropy loss compounds into abrupt multi-step capability jumps.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Reaching the Chinchilla Optimal Frontier",
      body: "In the IsoFLOP Frontier view, the left panel plots validation loss against model parameter size $N$ for a fixed compute budget $C = 10^{21}$ FLOPs. The green dot marks the Chinchilla compute-optimal minimum, while the orange dot tracks your current allocation. Lower the Token/Param Ratio Scale toward $1.0$ until your orange dot lands on the green minimum.",
      tryPrompt:
        "Move Token/Param Ratio Scale down into [0.85, 1.15] so your loss meets the Chinchilla minimum.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 3.5 },
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Spending too much compute on parameters starves the model of training tokens $D$, raising validation loss strictly above the compute-optimal minimum on the isoFLOP curve.",
      takeaway:
        "Compute-optimal training balances parameters and data tokens at approximately 20 tokens per parameter.",
      goal: {
        prompt: "Move Token/Param Ratio Scale into [0.85, 1.15] in the IsoFLOP Frontier view.",
        check: (sim: LabL2Sim) =>
          sim.view === "isoflop" &&
          sim.paramTokenRatioScale >= 0.85 &&
          sim.paramTokenRatioScale <= 1.15,
        progressText: (sim: LabL2Sim) =>
          `Ratio Scale = ${sim.paramTokenRatioScale.toFixed(2)}x (target 0.85 to 1.15)`
      },
      formalization: {
        label: "Chinchilla Power Law",
        formula: "L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}",
        citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
      },
      microCheck: {
        question:
          "According to Hoffmann et al. (2022), approximately how many tokens per parameter should a compute-optimal LLM receive?",
        options: [
          "2 tokens per parameter",
          "20 tokens per parameter",
          "200 tokens per parameter",
          "2000 tokens per parameter"
        ],
        correctIndex: 1,
        explanation:
          "Chinchilla scaling analysis established an optimal ratio of roughly 20 training tokens per model parameter."
      }
    },
    {
      id: "step-2",
      title: "Outperforming Kaplan at Scale",
      body: "The right panel compares Chinchilla optimal loss against the older Kaplan allocation and your active run. Starting from compute budget $10^{19.5}$ FLOPs, raise the Log10 FLOP Budget C up to $22.0$ or higher. Watch the gap between compute-optimal loss and Kaplan's overparameterized loss widen steadily as total compute grows.",
      tryPrompt:
        "Raise Log10 FLOP Budget C from 19.5 to 22.0 or higher to see optimal vs Kaplan divergence.",
      presetPatch: { view: "isoflop", log10Flops: 19.5, paramTokenRatioScale: 1.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Budget Scaling",
          title: "Why Kaplan Overestimated Parameter Scaling",
          body: "Kaplan et al. kept learning-rate schedules fixed and evaluated models before full cosine decay, making larger networks look artificially stronger at short token counts. Once learning rates decay properly at every compute scale, tokens and parameters must scale equally ($N \\propto C^{0.5}, D \\propto C^{0.5}$).",
          callout: "Watch the loss gap between Chinchilla and Kaplan widen at higher FLOP budgets."
        }
      ],
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Because Kaplan scaling allocates too much compute to parameter count ($N \\propto C^{0.73}$), its token deficit worsens at large budgets, producing a growing loss penalty over Chinchilla.",
      takeaway:
        "Compute-optimal allocations yield substantial loss reductions over legacy scaling laws as compute budgets scale up.",
      goal: {
        prompt: "Raise Log10 FLOP Budget C to 22.0 or higher in the IsoFLOP Frontier view.",
        check: (sim: LabL2Sim) => sim.view === "isoflop" && sim.log10Flops >= 22.0,
        progressText: (sim: LabL2Sim) =>
          `Compute Budget = 10^${sim.log10Flops.toFixed(1)} FLOPs (target >= 22.0)`
      },
      formalization: {
        label: "Optimal Allocations",
        formula: "N \\propto C^a, \\quad D \\propto C^b, \\quad a \\approx 0.5, \\ b \\approx 0.5",
        citations: ["hoffmann2022chinchilla"]
      },
      microCheck: {
        question:
          "Why did Kaplan et al. (2020) recommend larger parameter counts than Chinchilla for the same compute budget?",
        options: [
          "They used optimal learning rate schedules for every model size",
          "Their models were under-trained on too few tokens",
          "They accounted for inference hardware memory bandwidth",
          "They used Maximal Update Parametrization"
        ],
        correctIndex: 1,
        explanation:
          "Kaplan runs were under-trained; training every scale with full cosine learning-rate schedules shifts the optimal ratio to ~20 tokens per parameter."
      }
    },
    {
      id: "step-3",
      title: "Stabilizing Width with muP",
      body: "Switch to the muP & Emergence view. The left panel charts validation loss across model widths from 128 to 4096. Under Standard Parametrization (SP, red dashed curve) at base learning rate $0.04$, wide networks diverge past width 1024. Toggle Maximal Update Parametrization (muP) on to keep feature learning stable at width 4096.",
      tryPrompt:
        "Enable Maximal Update Param (muP) at Base Learning Rate 0.04 to stabilize width 4096.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hyperparameter Transfer",
          title: "Zero-Shot Learning Rate Transfer Across Width",
          body: "Tuning a 70B-parameter model via grid search is prohibitively expensive. Standard Parametrization fails because hidden-layer updates blow up relative to embedding outputs as width grows. muP scales initialization variances and per-layer learning rates inversely with width so the optimal learning rate stays identical from width 128 to 4096.",
          callout: "Toggle muP on to eliminate divergence in wide networks."
        }
      ],
      visibleControls: ["view", "baseLr", "useMuP", "taskStepsK"],
      visibleLayers: ["mup"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "muP scales hidden-to-hidden learning rates inversely with model width so per-layer feature updates stay constant in magnitude, preventing blow-up at large widths.",
      takeaway:
        "Maximal Update Parametrization enables zero-shot hyperparameter transfer across arbitrary model widths.",
      goal: {
        prompt: "Enable Maximal Update Param (muP) in the muP & Emergence view.",
        check: (sim: LabL2Sim) => sim.view === "mup_emergence" && sim.useMuP === true,
        progressText: (sim: LabL2Sim) =>
          `Parametrization = ${sim.useMuP ? "muP Enabled" : "Standard (SP)"}`
      },
      formalization: {
        label: "muP Feature Scaling",
        formula: "\\Delta W \\propto \\frac{1}{\\text{width}}, \\quad \\eta_{\\text{embed}} \\propto 1",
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
        explanation:
          "muP maintains stable feature learning as width approaches infinity, enabling zero-shot transfer of optimal learning rates."
      }
    },
    {
      id: "step-4",
      title: "Sharpening Emergence Knees",
      body: "The right panel plots per-token accuracy (green) alongside $K$-step exact-match accuracy (purple) across compute scales. At $K = 1$, both metrics coincide. Raise Task Complexity $K$ from $1$ up to $6$ or higher to see how chaining sequential sub-steps bends smooth token improvements into a sharp capability emergence knee.",
      tryPrompt:
        "Raise Task Complexity K from 1 to 6 or higher to sharpen the exact-match emergence knee.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 1 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Capabilities",
          title: "Smooth Per-Token Loss vs Nonlinear Task Metrics",
          body: "Whether an ability appears emergent often depends on how success is scored. Even when single-token accuracy rises smoothly with compute, requiring all $K$ intermediate reasoning tokens to be exact raises success to the $K$-th power, keeping exact-match near zero until token reliability crosses a critical threshold.",
          callout: "Watch the purple exact-match curve separate into a sharp emergence knee."
        }
      ],
      visibleControls: ["view", "taskStepsK", "useMuP", "baseLr"],
      visibleLayers: ["emergence"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Composing $K$ sequential decisions multiplies per-step success probabilities as $p^K$, suppressing exact-match accuracy at low compute before surging sharply at higher compute.",
      takeaway:
        "Exact-match metrics exhibit sharp capability knees even when underlying cross-entropy loss decays smoothly.",
      goal: {
        prompt: "Raise Task Complexity K to 6 or higher in the muP & Emergence view.",
        check: (sim: LabL2Sim) => sim.view === "mup_emergence" && sim.taskStepsK >= 6,
        progressText: (sim: LabL2Sim) => `Task Complexity K = ${sim.taskStepsK} (target >= 6)`
      },
      formalization: {
        label: "Nonlinear Emergence",
        formula: "\\text{ExactMatch} = (\\text{TokenAcc})^K",
        citations: ["kaplan2020scaling", "yang2022mup"]
      },
      microCheck: {
        question:
          "Why do downstream exact-match metrics often show sharp emergent capability jumps while cross-entropy loss decays smoothly?",
        options: [
          "Because cross-entropy loss is measured on different tokens",
          "Because nonlinear metrics exponentiate token-level probabilities into multi-step success criteria",
          "Because hardware precision drops at large scales",
          "Because muP artificially accelerates learning"
        ],
        correctIndex: 1,
        explanation:
          "Multiplying probabilities across $K$ sequential reasoning steps converts smooth token-level power laws into a sharp sigmoidal knee."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "FLOP Accounting",
      kicker: "Compute Budgets",
      question:
        "What is the standard approximation for training a Transformer with $N$ non-embedding parameters on $D$ tokens?",
      options: ["C ≈ 2ND", "C ≈ 4ND", "C ≈ 6ND", "C ≈ 12ND"],
      correctIndex: 2,
      hint: "Count ~2 FLOPs/param in the forward pass and ~4 FLOPs/param in the backward pass.",
      explanation:
        "Standard transformer training uses roughly 2 FLOPs per parameter per token forward and 4 FLOPs backward, totaling $C \\approx 6ND$ FLOPs."
    },
    {
      id: "quiz-2",
      title: "Scaling Exponents",
      kicker: "Kaplan vs Chinchilla",
      question:
        "How do Kaplan et al. (2020) and Hoffmann et al. (2022) differ in their optimal compute allocation recommendations?",
      options: [
        "Kaplan recommended allocating more compute to tokens, while Chinchilla recommended more parameters",
        "Kaplan recommended allocating more compute to parameters, while Chinchilla showed parameters and tokens should scale equally",
        "Both agreed on exactly 10 tokens per parameter",
        "Kaplan used muP while Chinchilla used Standard Parametrization"
      ],
      correctIndex: 1,
      hint: "Kaplan favored large models; Chinchilla balanced data and parameters evenly.",
      explanation:
        "Kaplan suggested $N \\propto C^{0.73}$ and $D \\propto C^{0.27}$, whereas Chinchilla showed balanced exponents $a \\approx 0.5, b \\approx 0.5$ (~20 tokens/param)."
    },
    {
      id: "quiz-3",
      title: "IsoFLOP Allocation",
      kicker: "Frontiers",
      question: "What does an IsoFLOP curve plot?",
      options: [
        "Validation loss against parameter size N (or token count D) under a fixed compute budget C",
        "Model parameter count against training time in hours",
        "Learning rate against model width",
        "Exact-match accuracy against parameter count"
      ],
      correctIndex: 0,
      hint: "IsoFLOP means constant FLOP budget while trading off $N$ and $D$.",
      explanation:
        "An IsoFLOP curve holds total compute $C = 6ND$ constant and sweeps splits between $N$ and $D$ to locate the compute-optimal minimum."
    },
    {
      id: "quiz-4",
      title: "muP Transfer",
      kicker: "Maximal Update",
      question:
        "What makes Maximal Update Parametrization (muP) superior to Standard Parametrization when scaling model width?",
      options: [
        "It eliminates the need for GPU memory caching",
        "It doubles training throughput",
        "It guarantees zero validation loss",
        "It keeps feature learning stable at infinite width, allowing zero-shot learning rate transfer"
      ],
      correctIndex: 3,
      hint: "Think about tuning learning rates on a small proxy before scaling to 100B parameters.",
      explanation:
        "muP keeps per-layer feature updates stable as width grows, eliminating the expensive learning-rate re-tuning needed under Standard Parametrization."
    },
    {
      id: "quiz-5",
      title: "Emergence Metrics",
      kicker: "Capabilities",
      question:
        "Which factor heavily influences whether a capability appears emergent versus smoothly gradual?",
      options: [
        "The batch size used during pre-training",
        "The choice of nonlinear evaluation metric such as multi-step exact-match accuracy",
        "The number of attention heads in the first layer",
        "The optimizer weight decay coefficient"
      ],
      correctIndex: 1,
      hint: "Consider how token accuracy compounds into multi-step task success.",
      explanation:
        "Nonlinear evaluation metrics like exact-match accuracy compound token probabilities across steps, turning smooth loss curves into sharp capability knees."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Chinchilla Compute-Optimal Scaling Derivation",
      category: "theory",
      markdown:
        "Hoffmann et al. (2022) [@hoffmann2022chinchilla] parameterized validation loss as $L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}$, extending Kaplan et al. (2020) [@kaplan2020scaling]. Minimizing $L$ subject to $6ND = C$ yields optimal power laws $N \\propto C^a$ and $D \\propto C^b$.",
      formula: "a = \\frac{\\beta}{\\alpha + \\beta}, \\quad b = \\frac{\\alpha}{\\alpha + \\beta}",
      citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
    },
    {
      id: "dd-2",
      title: "Maximal Update Parametrization Mechanics",
      category: "architecture",
      markdown:
        "Yang et al. (2022) [@yang2022mup] proved that feature-learning tensor programs require parameter-wise learning rate scalings ($1/\\text{width}$ for hidden weights and $\\Theta(1)$ for embeddings) to preserve non-trivial feature evolution at infinite width.",
      formula: "\\eta_W = \\Theta(\\text{width}^{-1}), \\quad \\eta_{\\text{embed}} = \\Theta(1)",
      citations: ["yang2022mup"]
    },
    {
      id: "dd-3",
      title: "Task Complexity & Emergent Abilities",
      category: "systems",
      markdown:
        "Complex reasoning tasks evaluated via exact-match string comparison compound error probabilities across $K$ steps, turning smooth power-law token accuracy into sharp phase-transition knees [@kaplan2020scaling; @yang2022mup].",
      formula: "P(\\text{success}) = \\prod_{t=1}^K P(\\text{step}_t)",
      citations: ["kaplan2020scaling", "yang2022mup"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL2Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const { trackX, trackW, handleY } = getTrackBounds(panels.left);
    const t =
      state.sim.view === "isoflop"
        ? clamp((state.sim.paramTokenRatioScale - 0.2) / (5.0 - 0.2), 0, 1)
        : clamp((state.sim.baseLr - 0.005) / (0.06 - 0.005), 0, 1);
    return [
      {
        id: "sim-handle",
        x: trackX + t * trackW,
        y: handleY,
        radius: 10,
        label:
          state.sim.view === "isoflop"
            ? `ratio: ${state.sim.paramTokenRatioScale.toFixed(2)}x`
            : `LR: ${state.sim.baseLr.toFixed(3)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL2Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const { trackX, trackW } = getTrackBounds(panels.left);
    const t = clamp((pointer.x - trackX) / trackW, 0, 1);

    if (sim.view === "isoflop") {
      const nextRatio = clamp(Math.round((0.2 + t * 4.8) * 10) / 10, 0.2, 5.0);
      sim.paramTokenRatioScale = nextRatio;
      pointer.setParam?.("paramTokenRatioScale", nextRatio);
    } else {
      const nextLr = clamp(Math.round((0.005 + t * 0.055) / 0.005) * 0.005, 0.005, 0.06);
      sim.baseLr = Number(nextLr.toFixed(3));
      pointer.setParam?.("baseLr", sim.baseLr);
    }
    sim.lastParamsKey = buildParamsKey(sim);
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
        { label: "Optimal Loss", value: result.optimalLoss.toFixed(3), tone: "green" },
        { label: "Current Loss", value: result.userLoss.toFixed(3), tone: "orange" },
        { label: "Optimal Params", value: `${(result.optimalN / 1e9).toFixed(2)}B`, tone: "blue" },
        { label: "Optimal Tokens", value: `${(result.optimalD / 1e9).toFixed(2)}B`, tone: "purple" }
      ];
    }

    const wPoint = result.widthCurve[result.widthCurve.length - 1];
    return [
      {
        label: "Width 4096 Loss",
        value: (sim.useMuP ? wPoint.mupLoss : wPoint.spLoss).toFixed(3),
        tone: sim.useMuP ? "blue" : "red"
      },
      {
        label: "Parametrization",
        value: sim.useMuP ? "muP On" : "SP (Off)",
        tone: sim.useMuP ? "green" : "orange"
      },
      { label: "Base Learn Rate", value: sim.baseLr.toFixed(3), tone: "ink" },
      { label: "Task Steps K", value: String(sim.taskStepsK), tone: "purple" }
    ];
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
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `IsoFLOP Curve (10^${sim.log10Flops.toFixed(1)} FLOPs)`,
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Loss Comparison & Allocation",
        undefined,
        PALETTE.purple
      );
      const isLeftCompact = left.w < 260 || left.h < 185;
      const isRightCompact = right.w < 260 || right.h < 185;

      // Left panel: IsoFLOP curve plot clipped inside left
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const ultraCompactLeft = left.h < 92;
      const plotX = left.x + (isLeftCompact ? 34 : 42);
      const plotY = left.y + (ultraCompactLeft ? 14 : isLeftCompact ? 15 : 26);
      const plotW = Math.max(70, left.w - (isLeftCompact ? 44 : 56));
      const plotH = Math.max(24, left.h - (ultraCompactLeft ? 46 : isLeftCompact ? 58 : 78));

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
        const allLosses = [...losses, result.optimalLoss, result.userLoss];
        const rawMinL = Math.min(...allLosses);
        const rawMaxL = Math.max(...allLosses);
        const lSpan = Math.max(0.08, rawMaxL - rawMinL);
        const minL = rawMinL - lSpan * 0.14;
        const maxL = rawMaxL + lSpan * 0.16;

        ctx.save();
        ctx.beginPath();
        ctx.rect(plotX, plotY, plotW, plotH);
        ctx.clip();

        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2.2;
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

        // Current allocation dot (orange)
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

        ctx.restore();

        // Legend & axis ticks
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.font = isLeftCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillStyle = PALETTE.green;
        ctx.fillText("Optimal", plotX, plotY - 5);
        ctx.fillStyle = PALETTE.orange;
        ctx.fillText("Current", plotX + (isLeftCompact ? 42 : 48), plotY - 5);

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(maxL.toFixed(1), plotX - 4, plotY + 7);
        ctx.fillText(minL.toFixed(1), plotX - 4, plotY + plotH);

        if (ultraCompactLeft) {
          ctx.textAlign = "right";
          ctx.fillText(`10^${minN.toFixed(1)}..${maxN.toFixed(1)}`, plotX + plotW, plotY - 5);
        } else {
          ctx.textAlign = "left";
          ctx.fillText(`10^${minN.toFixed(1)}`, plotX, plotY + plotH + 9);
          ctx.textAlign = "right";
          ctx.fillText(`10^${maxN.toFixed(1)} params`, plotX + plotW, plotY + plotH + 9);
        }
      }

      const { trackX, trackW, handleY } = getTrackBounds(panels.left);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX, handleY);
      ctx.lineTo(trackX + trackW, handleY);
      ctx.stroke();
      ctx.restore();

      // Right panel: Responsive horizontal comparison bars clipped inside right
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(80, right.w - 24);
      const ultraCompact = right.h < 92;
      const padTop = ultraCompact ? 9 : isRightCompact ? 11 : 18;
      const headerStep = ultraCompact ? 11 : isRightCompact ? 13 : 18;
      const footerH = ultraCompact ? 11 : isRightCompact ? 13 : 16;
      const availBarsH = Math.max(36, right.h - padTop - headerStep - footerH - 2);
      const rowStep = clamp(Math.floor(availBarsH / 3), 12, 36);
      const inlineBars = rowStep < 19;
      const barH = inlineBars ? clamp(rowStep - 4, 6, 9) : clamp(Math.floor(rowStep * 0.38), 6, 12);

      let ry = right.y + padTop;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = ultraCompact ? "bold 9px sans-serif" : isRightCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText("Validation Loss Comparison", rx, ry);
      ry += headerStep;

      const maxLossVal = Math.max(result.optimalLoss, result.userLoss, result.kaplanLoss) * 1.1;
      const bars = [
        { label: "Optimal Loss", short: "Opt", val: result.optimalLoss, color: PALETTE.green },
        { label: "Current Loss", short: "Cur", val: result.userLoss, color: PALETTE.orange },
        { label: "Kaplan Loss", short: "Kap", val: result.kaplanLoss, color: PALETTE.amber }
      ];

      for (const b of bars) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = ultraCompact ? "8.5px sans-serif" : isRightCompact ? "9px sans-serif" : "10px sans-serif";
        if (inlineBars) {
          const labelW = clamp(Math.floor(rw * 0.36), 62, 92);
          const barWMax = Math.max(32, rw - labelW - 6);
          const bw = clamp((b.val / maxLossVal) * barWMax, 4, barWMax);
          ctx.fillText(`${b.short}: ${b.val.toFixed(3)}`, rx, ry);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rx + labelW + 4, ry - barH + 1, barWMax, barH);
          ctx.fillStyle = b.color;
          ctx.fillRect(rx + labelW + 4, ry - barH + 1, bw, barH);
        } else {
          ctx.fillText(`${b.label}: ${b.val.toFixed(3)}`, rx, ry);
          const bw = clamp((b.val / maxLossVal) * rw, 4, rw);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rx, ry + 3, rw, barH);
          ctx.fillStyle = b.color;
          ctx.fillRect(rx, ry + 3, bw, barH);
        }
        ry += rowStep;
      }

      const optNB = (result.optimalN / 1e9).toFixed(2);
      const optDB = (result.optimalD / 1e9).toFixed(2);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = ultraCompact ? "8.5px sans-serif" : isRightCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        isRightCompact
          ? `Opt N: ${optNB}B | D: ${optDB}B`
          : `Optimal N: ${optNB}B params | D: ${optDB}B tokens`,
        rx,
        Math.min(ry + 2, right.y + right.h - 2)
      );
      ctx.restore();
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `muP Width Scaling (LR: ${sim.baseLr.toFixed(3)})`,
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        `Capability Emergence (K=${sim.taskStepsK})`,
        undefined,
        PALETTE.purple
      );
      const isLeftCompact = left.w < 260 || left.h < 185;
      const isRightCompact = right.w < 260 || right.h < 185;

      // Left panel: widthCurve (SP red dashed vs muP blue solid) with auto-scaled log-Y headroom
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const ultraCompactLeft = left.h < 92;
      const plotX = left.x + (isLeftCompact ? 34 : 42);
      const plotY = left.y + (ultraCompactLeft ? 14 : isLeftCompact ? 15 : 26);
      const plotW = Math.max(70, left.w - (isLeftCompact ? 44 : 56));
      const plotH = Math.max(24, left.h - (ultraCompactLeft ? 46 : isLeftCompact ? 58 : 78));

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const wCurve = result.widthCurve;
      if (wCurve.length > 1) {
        const minLogW = Math.log2(wCurve[0].width);
        const maxLogW = Math.log2(wCurve[wCurve.length - 1].width);
        const allLogLosses = wCurve.flatMap((c) => [
          Math.log(Math.max(0.5, c.spLoss)),
          Math.log(Math.max(0.5, c.mupLoss))
        ]);
        const rawMinLog = Math.min(...allLogLosses);
        const rawMaxLog = Math.max(...allLogLosses);
        const logSpan = Math.max(0.25, rawMaxLog - rawMinLog);
        const minLogL = rawMinLog - logSpan * 0.16;
        const maxLogL = rawMaxLog + logSpan * 0.24;

        const mapX = (w: number) =>
          plotX + ((Math.log2(w) - minLogW) / (maxLogW - minLogW)) * plotW;
        const mapY = (loss: number) => {
          const ll = Math.log(Math.max(0.5, loss));
          return plotY + plotH - ((ll - minLogL) / (maxLogL - minLogL)) * plotH;
        };

        ctx.save();
        ctx.beginPath();
        ctx.rect(plotX, plotY, plotW, plotH);
        ctx.clip();

        // Optional divergence threshold indicator when SP diverges at >= 11.9
        const spDiverged = wCurve.some((c) => c.spLoss >= 11.9);
        if (spDiverged) {
          const divY = mapY(12.0);
          ctx.strokeStyle = "rgba(227, 73, 72, 0.25)";
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(plotX, divY);
          ctx.lineTo(plotX + plotW, divY);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = PALETTE.red;
          ctx.font = ultraCompactLeft ? "8px sans-serif" : "8.5px sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "top";
          ctx.fillText(
            ultraCompactLeft ? "SP div (>=12)" : "SP diverged (>=12)",
            plotX + plotW - 4,
            divY + 2
          );
        }

        // SP Loss (red dashed)
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = sim.useMuP ? 1.8 : 2.3;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        for (let i = 0; i < wCurve.length; i++) {
          const px = mapX(wCurve[i].width);
          const py = mapY(wCurve[i].spLoss);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // muP Loss (blue solid)
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = sim.useMuP ? 2.4 : 1.8;
        ctx.beginPath();
        for (let i = 0; i < wCurve.length; i++) {
          const px = mapX(wCurve[i].width);
          const py = mapY(wCurve[i].mupLoss);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Highlight active parametrization endpoints
        const lastPt = wCurve[wCurve.length - 1];
        const activeY = mapY(sim.useMuP ? lastPt.mupLoss : lastPt.spLoss);
        ctx.fillStyle = sim.useMuP ? PALETTE.blue : PALETTE.red;
        ctx.beginPath();
        ctx.arc(mapX(lastPt.width) - 2, activeY, 3.8, 0, Math.PI * 2);
        ctx.fill();

        ctx.restore();

        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.font = isLeftCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillStyle = PALETTE.red;
        ctx.fillText("SP (dashed)", plotX, plotY - 5);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText("muP (solid)", plotX + (isLeftCompact ? 56 : 64), plotY - 5);

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(Math.exp(maxLogL).toFixed(1), plotX - 4, plotY + 7);
        ctx.fillText(Math.exp(minLogL).toFixed(1), plotX - 4, plotY + plotH);

        if (ultraCompactLeft) {
          ctx.textAlign = "right";
          ctx.fillText("W 128..4096", plotX + plotW, plotY - 5);
        } else {
          ctx.textAlign = "left";
          ctx.fillText("Width 128", plotX, plotY + plotH + 9);
          ctx.textAlign = "right";
          ctx.fillText("4096", plotX + plotW, plotY + plotH + 9);
        }
      }

      const { trackX, trackW, handleY } = getTrackBounds(panels.left);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX, handleY);
      ctx.lineTo(trackX + trackW, handleY);
      ctx.stroke();
      ctx.restore();

      // Right panel: emergenceCurve (Token Acc green vs Exact Match purple)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const eCurve = result.emergenceCurve;
      if (eCurve.length > 1) {
        const plotX2 = right.x + (isRightCompact ? 34 : 42);
        const plotY2 = right.y + (isRightCompact ? 18 : 26);
        const plotW2 = Math.max(70, right.w - (isRightCompact ? 44 : 56));
        const plotH2 = Math.max(46, right.h - (isRightCompact ? 38 : 48));

        ctx.fillStyle = "#ffffff";
        ctx.fillRect(plotX2, plotY2, plotW2, plotH2);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.strokeRect(plotX2, plotY2, plotW2, plotH2);

        const minC = eCurve[0].log10C;
        const maxC = eCurve[eCurve.length - 1].log10C;
        const coincide = sim.taskStepsK === 1;

        ctx.save();
        ctx.beginPath();
        ctx.rect(plotX2, plotY2, plotW2, plotH2);
        ctx.clip();

        // Token Acc (solid green)
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        for (let i = 0; i < eCurve.length; i++) {
          const c = eCurve[i];
          const px = plotX2 + ((c.log10C - minC) / (maxC - minC)) * plotW2;
          const py = plotY2 + plotH2 - c.tokenAcc * plotH2;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Exact Match Acc (purple; when K=1 draw dashed with slight stroke offset so both stay visible)
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2.2;
        ctx.setLineDash(coincide ? [6, 4] : []);
        ctx.beginPath();
        for (let i = 0; i < eCurve.length; i++) {
          const c = eCurve[i];
          const px = plotX2 + ((c.log10C - minC) / (maxC - minC)) * plotW2;
          const rawPy = plotY2 + plotH2 - c.exactMatchAcc * plotH2;
          const py = coincide ? clamp(rawPy + 1.5, plotY2 + 1, plotY2 + plotH2 - 1) : rawPy;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        if (coincide) {
          ctx.fillStyle = "rgba(98, 80, 214, 0.08)";
          ctx.fillRect(plotX2 + 4, plotY2 + 4, Math.min(plotW2 - 8, isRightCompact ? 132 : 186), 16);
          ctx.fillStyle = PALETTE.purple;
          ctx.font = isRightCompact ? "8px sans-serif" : "9px sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(
            isRightCompact ? "K=1: Exact = Token Acc" : "K=1: Exact Match = Token Acc (coincide)",
            plotX2 + 8,
            plotY2 + 12
          );
        }

        ctx.restore();

        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillStyle = PALETTE.green;
        ctx.fillText("Token Acc", plotX2, plotY2 - 5);
        ctx.fillStyle = PALETTE.purple;
        ctx.fillText(
          coincide ? "Exact (dashed, =Tok)" : `Exact (K=${sim.taskStepsK})`,
          plotX2 + (isRightCompact ? 50 : 58),
          plotY2 - 5
        );

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText("1.0", plotX2 - 4, plotY2 + 7);
        ctx.fillText("0.0", plotX2 - 4, plotY2 + plotH2);

        ctx.textAlign = "left";
        ctx.fillText("Log C 18", plotX2, plotY2 + plotH2 + 11);
        ctx.textAlign = "right";
        ctx.fillText("24", plotX2 + plotW2, plotY2 + plotH2 + 11);
      }
      ctx.restore();
    }

    const handles = labL2ChinchillaScalingMup.getHandles
      ? labL2ChinchillaScalingMup.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        labelOffsetY: -18,
        bounds: panels.left
      });
    }
  },

  Inspector: LabL2Inspector
};
