import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeSubquadraticSsmAndDeltanet } from "../../sim/llmSystemsArchCore";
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

export interface LabL4Sim {
  view: "selective" | "complexity_delta";
  stateDimN: number;
  selectiveStrength: number;
  assocPairs: number;
  dModel: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "selective",
  stateDimN: 16,
  selectiveStrength: 0.8,
  assocPairs: 6,
  dModel: 512
};

function toSimParams(params: LabParams): LabL4Sim {
  const viewRaw = String(params.view ?? "selective");
  const view: "selective" | "complexity_delta" = viewRaw === "complexity_delta" ? "complexity_delta" : "selective";
  const stateDimN = clamp(Math.round(Number(params.stateDimN ?? 16)), 4, 64);
  const selectiveStrength = clamp(Number(params.selectiveStrength ?? 0.8), 0.0, 1.0);
  const assocPairs = clamp(Math.round(Number(params.assocPairs ?? 6)), 2, 10);
  const dModel = clamp(Math.round(Number(params.dModel ?? 512)), 256, 1024);
  const lastParamsKey = `${view}|${stateDimN}|${selectiveStrength.toFixed(2)}|${assocPairs}|${dModel}`;
  return { view, stateDimN, selectiveStrength, assocPairs, dModel, lastParamsKey };
}

function syncSimWithParams(sim: LabL4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL4Inspector: React.FC<LabInspectorProps<LabL4Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "selective", label: "Selective SSM" },
        { key: "complexity_delta", label: "Complexity & DeltaNet" }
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
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Selective Strength: ${p.selectiveStrength.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 1.0,
        step: 0.1,
        value: p.selectiveStrength,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("selectiveStrength", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `State Dim N: ${p.stateDimN}`),
      React.createElement("input", {
        type: "range",
        min: 4,
        max: 64,
        step: 4,
        value: p.stateDimN,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("stateDimN", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Association Pairs: ${p.assocPairs}`),
      React.createElement("input", {
        type: "range",
        min: 2,
        max: 10,
        step: 1,
        value: p.assocPairs,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("assocPairs", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    )
  );
};

export const labL4SubquadraticSsmMambaDeltanet: LabDefinition<LabL4Sim> = {
  slug: "subquadratic-ssm-mamba-deltanet-ttt",
  code: "L.4",
  pillarId: "pillar6_llm",
  title: "Linear Attention, Selective SSMs (Mamba), DeltaNet & Test-Time Training",
  shortTitle: "Mamba, SSM & DeltaNet",
  subtitle: "Explore subquadratic recurrent architectures, input-selective SSM gating, error-correcting DeltaNet rules, and test-time training fast weights.",
  tags: ["LLMs & FMs", "ML Architecture", "2026 Frontier"],
  previewKind: "ssm-mamba",
  controlsSummary: "Switch between selective SSM retention traces and subquadratic complexity vs DeltaNet memory views. Tune selective strength, state dimension N, and association pairs.",
  landmarkPapers: ["gu2023mamba", "yang2024deltanet", "vaswani2017attention"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL4Sim => toSimParams(params),
  resetSim: (sim: LabL4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "lti-forgetting",
      label: "LTI Forgetting",
      description: "Fixed linear time-invariant SSM forgetting crucial spikes due to constant decay.",
      params: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, dModel: 512 }
    },
    {
      id: "mamba-selective",
      label: "Mamba Selective",
      description: "Input-dependent selective gating locking onto salient spikes and filtering distractors.",
      params: { view: "selective", stateDimN: 16, selectiveStrength: 0.8, assocPairs: 6, dModel: 512 }
    },
    {
      id: "delta-low-load",
      label: "Delta Low Load",
      description: "Linear attention vs DeltaNet memory load with few association pairs.",
      params: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 2, dModel: 512 }
    },
    {
      id: "delta-overwrite",
      label: "Delta Overwrite",
      description: "Repeated key overwrite test where DeltaNet corrects memory errors outperforming linear attention.",
      params: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, dModel: 512 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "Selective SSM", value: "selective" },
        { label: "Complexity & Delta", value: "complexity_delta" }
      ]
    },
    {
      kind: "slider",
      key: "selectiveStrength",
      label: "Selective Strength",
      min: 0.0,
      max: 1.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "selective") === "selective"
    },
    {
      kind: "slider",
      key: "stateDimN",
      label: "State Dim N",
      min: 4,
      max: 64,
      step: 4,
      visibleWhen: (p: LabParams) => String(p.view ?? "selective") === "complexity_delta"
    },
    {
      kind: "slider",
      key: "assocPairs",
      label: "Assoc Pairs",
      min: 2,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "selective") === "complexity_delta"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Quadratic Wall",
      title: "The Quadratic KV-Cache Bottleneck",
      body: "Standard transformer attention scales quadratically $O(L^2 d)$ in sequence length because every token attends to all past tokens. For hundred-thousand-token contexts, KV-cache memory and latency become prohibitive.",
      callout: "Quadratic attention memory explodes on long-context horizons.",
      presetPatch: { view: "complexity_delta", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6 }
    },
    {
      id: "intro-2",
      kicker: "State-Space Models",
      title: "Continuous LTI Recurrence & Zero-Order Hold",
      body: "State-space models project inputs through continuous ordinary differential equations discretized via zero-order hold. While linear time-invariant (LTI) systems run in linear time $O(L)$, fixed decay parameters cannot filter irrelevant context or latch specific information.",
      callout: "LTI state recurrence runs in linear time but lacks input selectivity.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6 }
    },
    {
      id: "intro-3",
      kicker: "Mamba Selectivity",
      title: "Input-Dependent Gating & Distractor Filtering",
      body: "Mamba introduces input-dependent selection where parameters $\\Delta$, $B$, and $C$ depend dynamically on the input token. Salient tokens trigger wide gate latches while distractor tokens decay instantly.",
      callout: "Input-dependent $\\Delta$ gates lock onto salient tokens and clear noise.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.8, assocPairs: 6 }
    },
    {
      id: "intro-4",
      kicker: "DeltaNet Correction",
      title: "Outer-Product Crosstalk vs Delta Rule Error Correction",
      body: "Linear attention accumulates key-value outer products $S = \\sum v k^T$, suffering from crosstalk when keys repeat. DeltaNet applies the delta rule $S_t = S_{t-1} + (v_t - S_{t-1} k_t) k_t^T$, actively overwriting outdated memories.",
      callout: "Delta rules correct memory crosstalk and prevent associative saturation.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6 }
    },
    {
      id: "intro-5",
      kicker: "Test-Time Training",
      title: "Fast Weights & Hybrid Transformer-SSM Architectures",
      body: "Modern frontier architectures combine linear RNN layers with local attention windows and test-time training (TTT) fast weights, achieving transformer-grade in-context learning with linear sequence complexity.",
      callout: "Hybrid recurrent and attention layers unite speed with expressive recall.",
      presetPatch: { view: "complexity_delta", stateDimN: 64, selectiveStrength: 0.8, assocPairs: 8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Enable Selective Gating to Reduce Retention Error",
      body: "In the Selective SSM view, the left panel compares target salient pulses (green dashed) against fixed LTI state traces (orange) and selective Mamba state traces (blue). Start at selectiveStrength 0.0 where LTI forgets spikes, then raise selectiveStrength to 0.8 or higher so selectiveRetentionErr drops below ltiRetentionErr.",
      tryPrompt: "Raise Selective Strength to 0.8 or higher in Selective SSM view.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6 },
      visibleControls: ["selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Fixed LTI decay washes out sharp input pulses, whereas selective gating dynamically adjusts transition parameters to retain salient information.",
      takeaway: "Input-dependent selection enables state-space models to retain crucial context while dropping distractors.",
      goal: {
        prompt: "Raise Selective Strength to 0.8 or higher in Selective SSM view.",
        check: (sim: LabL4Sim) => {
          const res = computeSubquadraticSsmAndDeltanet({ selectiveStrength: sim.selectiveStrength, stateDimN: sim.stateDimN, assocPairs: sim.assocPairs });
          return sim.view === "selective" && sim.selectiveStrength >= 0.8 && res.selectiveRetentionErr < res.ltiRetentionErr;
        },
        progressText: (sim: LabL4Sim) => {
          const res = computeSubquadraticSsmAndDeltanet({ selectiveStrength: sim.selectiveStrength, stateDimN: sim.stateDimN, assocPairs: sim.assocPairs });
          return `Strength = ${sim.selectiveStrength.toFixed(1)} (selErr: ${res.selectiveRetentionErr.toFixed(3)} < ltiErr: ${res.ltiRetentionErr.toFixed(3)})`;
        }
      },
      formalization: {
        label: "Selective SSM Recurrence",
        formula: "h_t = \\exp(-\\Delta_t A) h_{t-1} + \\Delta_t B x_t",
        citations: ["gu2023mamba"]
      },
      microCheck: {
        question: "Why do standard LTI state-space models struggle to filter distractor tokens?",
        options: [
          "Their state dimension N is always too large",
          "Their decay matrices are fixed and cannot adapt dynamically to input token semantics",
          "They require quadratic memory scaling",
          "They only operate on image patches"
        ],
        correctIndex: 1,
        explanation: "LTI models use constant parameters that decay all history uniformly, unable to latch onto important tokens or flush noise."
      }
    },
    {
      id: "step-2",
      title: "Scale State Dimension N to Shift Crossover Sequence Length",
      body: "Switch to the Complexity & Delta view. The left panel plots attention FLOPs (red dashed) vs SSM FLOPs (blue solid) across sequence lengths. Raise stateDimN from 4 to 32 or higher and observe how the crossover sequence length shifts rightward as state capacity increases.",
      tryPrompt: "Raise State Dim N to 32 or higher in Complexity view.",
      presetPatch: { view: "complexity_delta", stateDimN: 4, selectiveStrength: 0.8, assocPairs: 6 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "FLOP Crossover",
          title: "Balancing State Capacity and Computational Speed",
          body: "Increasing state dimension N expands recurrence capacity but increases per-step SSM floating-point operations.",
          callout: "Watch the crossover sequence length shift rightward."
        }
      ],
      visibleControls: ["stateDimN"],
      visibleLayers: ["complexity"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Larger state dimension N increases the matrix multiplication workload per token in SSMs, pushing the sequence length crossover point higher.",
      takeaway: "Subquadratic recurrence complexity shines at long sequence lengths depending on state dimension.",
      goal: {
        prompt: "Raise State Dim N to 32 or higher in Complexity & Delta view.",
        check: (sim: LabL4Sim) => sim.view === "complexity_delta" && sim.stateDimN >= 32,
        progressText: (sim: LabL4Sim) => `stateDimN = ${sim.stateDimN} (target >= 32)`
      },
      formalization: {
        label: "SSM Computational Complexity",
        formula: "\\mathcal{O}(L \\cdot d_{\\text{model}} \\cdot N)",
        citations: ["gu2023mamba"]
      },
      microCheck: {
        question: "What is the asymptotic sequence length complexity of recurrent SSMs compared to standard attention?",
        options: [
          "SSM is $\\mathcal{O}(L^2)$ and attention is $\\mathcal{O}(L)$",
          "Both are $\\mathcal{O}(L^2)$",
          "SSM is $\\mathcal{O}(L)$ linear while attention is $\\mathcal{O}(L^2)$ quadratic",
          "Both are $\\mathcal{O}(1)$ constant"
        ],
        correctIndex: 2,
        explanation: "Recurrent SSMs process each token in constant recurrent steps yielding linear $\\mathcal{O}(L)$ complexity, whereas attention computes pairwise interactions in $\\mathcal{O}(L^2)$."
      }
    },
    {
      id: "step-3",
      title: "Trigger DeltaNet Overwrite to Lower Association Recall Error",
      body: "The right panel in Complexity & Delta view compares linear attention recall MSE (orange) against DeltaNet recall MSE (green) when keys repeat in associative recall. Raise assocPairs from 2 to 6 or higher to trigger repeated-key overwrites where DeltaNet successfully corrects crosstalk and achieves lower recall error than linear attention.",
      tryPrompt: "Raise Association Pairs to 6 or higher to test memory overwriting.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Assoc Recall",
          title: "Overcoming Outer-Product Crosstalk",
          body: "Linear attention sums outer products without erasing stale entries, causing retrieval confusion when keys repeat.",
          callout: "DeltaNet uses error-correcting delta updates to overwrite stale associations."
        }
      ],
      visibleControls: ["assocPairs"],
      visibleLayers: ["delta"],
      focusHandles: ["sim-handle"],
      whyExplanation: "When association keys repeat, linear attention accumulates conflicting values into the same matrix, whereas DeltaNet's error term subtracts prior projections before writing.",
      takeaway: "DeltaNet error-correcting updates resolve memory crosstalk in associative recall tasks.",
      goal: {
        prompt: "Raise Association Pairs to 6 or higher in Complexity & Delta view.",
        check: (sim: LabL4Sim) => {
          const res = computeSubquadraticSsmAndDeltanet({ selectiveStrength: sim.selectiveStrength, stateDimN: sim.stateDimN, assocPairs: sim.assocPairs });
          return sim.view === "complexity_delta" && sim.assocPairs >= 6 && res.deltaNetRecallMse < res.linearRecallMse;
        },
        progressText: (sim: LabL4Sim) => {
          const res = computeSubquadraticSsmAndDeltanet({ selectiveStrength: sim.selectiveStrength, stateDimN: sim.stateDimN, assocPairs: sim.assocPairs });
          return `Pairs = ${sim.assocPairs} (deltaMSE: ${res.deltaNetRecallMse.toFixed(3)} < linMSE: ${res.linearRecallMse.toFixed(3)})`;
        }
      },
      formalization: {
        label: "DeltaNet Update Rule",
        formula: "S_t = S_{t-1} + (v_t - S_{t-1} k_t) k_t^T",
        citations: ["yang2024deltanet"]
      },
      microCheck: {
        question: "Why does standard linear attention suffer from retrieval errors when association keys repeat?",
        options: [
          "It lacks a feedforward network",
          "It accumulates outer products additively without erasing outdated associations for recurring keys",
          "It requires negative sequence lengths",
          "It uses zero-order hold discretization"
        ],
        correctIndex: 1,
        explanation: "Pure additive outer products $S = \\sum v k^T$ sum conflicting values for the same key, whereas DeltaNet subtracts existing predictions before writing."
      }
    },
    {
      id: "step-4",
      title: "Achieve High Selective Retention Precision",
      body: "Return to the Selective SSM view. Set selectiveStrength to 1.0 to achieve maximal input selectivity and confirm that the selective retention error falls below 0.10.",
      tryPrompt: "Set Selective Strength to 1.0 in Selective SSM view.",
      presetPatch: { view: "selective", stateDimN: 32, selectiveStrength: 0.2, assocPairs: 6 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Precision Gate",
          title: "Maximal Input Selectivity",
          body: "Tuning selective strength to its maximum ensures salient inputs dominate state updates while noise is completely filtered.",
          callout: "Verify retention error drops below 0.10."
        }
      ],
      visibleControls: ["selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Maximal selective strength opens gating channels wide for salient pulses while keeping decay extremely tight during quiescent periods.",
      takeaway: "High-precision selectivity enables state-space models to track sparse signals across long horizons.",
      goal: {
        prompt: "Set Selective Strength to 1.0 in Selective SSM view.",
        check: (sim: LabL4Sim) => {
          const res = computeSubquadraticSsmAndDeltanet({ selectiveStrength: sim.selectiveStrength, stateDimN: sim.stateDimN, assocPairs: sim.assocPairs });
          return sim.view === "selective" && sim.selectiveStrength >= 0.99 && res.selectiveRetentionErr < 0.10;
        },
        progressText: (sim: LabL4Sim) => {
          const res = computeSubquadraticSsmAndDeltanet({ selectiveStrength: sim.selectiveStrength, stateDimN: sim.stateDimN, assocPairs: sim.assocPairs });
          return `Strength = ${sim.selectiveStrength.toFixed(1)} (err: ${res.selectiveRetentionErr.toFixed(3)} < 0.10)`;
        }
      },
      formalization: {
        label: "Selective Retention Error",
        formula: "\\mathcal{E}_{\\text{sel}} = \\frac{1}{T} \\sum_{t=1}^T (h_t - y_t)^2 < 0.10",
        citations: ["gu2023mamba"]
      },
      microCheck: {
        question: "What is the primary operational effect of maximum selective strength in Mamba layers?",
        options: [
          "It forces the model to behave like a quadratic transformer",
          "It sharpens input-dependent gating so salient tokens are captured with minimal retention error",
          "It eliminates state dimension N",
          "It sets all KV-cache bytes to zero"
        ],
        correctIndex: 1,
        explanation: "High selective strength optimizes gating parameters to capture salient target pulses precisely."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Quadratic vs Linear Scaling",
      kicker: "Complexity",
      question: "Why do standard transformers scale quadratically $\\mathcal{O}(L^2)$ with sequence length?",
      options: [
        "Because embedding dimensions grow exponentially with depth",
        "Because every query token computes attention weights against all key tokens across the sequence",
        "Because zero-order hold discretization requires quadratic time",
        "Because feedforward layers have quadratic hidden sizes"
      ],
      correctIndex: 1,
      hint: "Consider the pairwise attention matrix multiplication.",
      explanation: "Standard attention computes an $L \\times L$ score matrix between all query and key tokens, resulting in $\\mathcal{O}(L^2)$ time and memory."
    },
    {
      id: "quiz-2",
      title: "State-Space Discretization",
      kicker: "SSM Recurrence",
      question: "How are continuous-time ordinary differential equations in state-space models transformed for digital hardware?",
      options: [
        "Via Taylor series truncation without time steps",
        "By converting them into quadratic attention matrices",
        "Through stochastic gradient descent",
        "Using zero-order hold (ZOH) discretization to yield discrete recurrence matrices"
      ],
      correctIndex: 3,
      hint: "Look at the ZOH exponential transition formula.",
      explanation: "SSMs discretize continuous ODE parameters using zero-order hold to obtain recurrent step matrices $A_d$ and $B_d$."
    },
    {
      id: "quiz-3",
      title: "Mamba Selectivity",
      kicker: "Gate Mechanisms",
      question: "What fundamental limitation of Linear Time-Invariant (LTI) SSMs does Mamba solve through selectivity?",
      options: [
        "Inability to filter out irrelevant distractor tokens or content-based reasoning",
        "Inability to process more than 16 tokens",
        "Excessive memory consumption in recurrent hidden states",
        "Lack of GPU parallelization during training"
      ],
      correctIndex: 0,
      hint: "Think about constant decay vs input-dependent gating.",
      explanation: "LTI systems apply fixed decay uniformly, whereas Mamba makes parameters input-dependent to selectively remember or forget information."
    },
    {
      id: "quiz-4",
      title: "DeltaNet vs Linear Attention",
      kicker: "Delta Rule",
      question: "What is the key algorithmic improvement of DeltaNet over pure linear attention?",
      options: [
        "It eliminates all hidden states entirely",
        "It uses quadratic attention layers for every second block",
        "It applies the delta rule update to subtract existing projections before writing, avoiding outer-product crosstalk",
        "It restricts sequence length to 512 tokens"
      ],
      correctIndex: 2,
      hint: "Consider what happens when association keys repeat.",
      explanation: "DeltaNet incorporates an error term $(v_t - S_{t-1} k_t)$ in its update rule to overwrite stale associations and prevent crosstalk."
    },
    {
      id: "quiz-5",
      title: "Test-Time Training & Hybrid Models",
      kicker: "2026 Frontier",
      question: "What is the main architectural rationale behind hybrid Transformer-SSM and Test-Time Training models?",
      options: [
        "To replace all GPUs with CPU clusters",
        "To combine linear-time recurrent memory efficiency with transformer-grade in-context recall and local attention",
        "To remove activation functions completely",
        "To restrict models to single-turn tasks"
      ],
      correctIndex: 1,
      hint: "Hybrid models blend recurrent speed with attention precision.",
      explanation: "Hybrid architectures pair subquadratic recurrent layers with local attention or fast weights to achieve linear complexity without sacrificing recall."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
      category: "architecture",
      markdown: "Gu and Dao (2023) introduced Mamba, combining input-dependent state-space parameters with a hardware-aware recurrent scan algorithm to achieve transformer-grade performance with linear sequence complexity.",
      formula: "h_t = \\bar{A}_t h_{t-1} + \\bar{B}_t x_t",
      citations: ["gu2023mamba"]
    },
    {
      id: "dd-2",
      title: "DeltaNet: Fast In-Context Learning with Error-Correcting Recurrent Memory",
      category: "theory",
      markdown: "Yang et al. (2024) formulated DeltaNet, substituting additive outer-product key-value memory with the delta rule update to eliminate associative crosstalk and improve retrieval precision.",
      formula: "S_t = S_{t-1} + (v_t - S_{t-1} k_t) k_t^T",
      citations: ["yang2024deltanet"]
    },
    {
      id: "dd-3",
      title: "Subquadratic Systems & Hardware-Aware Scans",
      category: "systems",
      markdown: "Hardware-aware parallel associative scans and SRAM-resident recurrent state loops enable Mamba and DeltaNet to bypass GPU high-bandwidth memory bottlenecks during training and inference.",
      formula: "\\mathcal{O}(L \\cdot d_{\\text{model}} \\cdot N)",
      citations: ["gu2023mamba", "yang2024deltanet", "vaswani2017attention"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 12,
        radius: 10,
        label: "drag gate/load"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL4Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "selective") {
        sim.selectiveStrength = clamp(sim.selectiveStrength + pointer.dx * 0.005, 0.0, 1.0);
      } else {
        sim.stateDimN = clamp(Math.round(sim.stateDimN + pointer.dx * 0.1), 4, 64);
      }
    }
  },

  getHud: (sim: LabL4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeSubquadraticSsmAndDeltanet({
      selectiveStrength: sim.selectiveStrength,
      stateDimN: sim.stateDimN,
      assocPairs: sim.assocPairs,
      dModel: sim.dModel
    });
    return [
      { label: "View", value: sim.view === "selective" ? "Selective" : "DeltaNet", tone: "blue" },
      { label: "Sel Strength", value: sim.selectiveStrength.toFixed(1), tone: "green" },
      { label: "State Dim N", value: String(sim.stateDimN), tone: "purple" },
      { label: "Crossover L", value: String(res.crossoverSeqLen), tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL4Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeSubquadraticSsmAndDeltanet({
      selectiveStrength: sim.selectiveStrength,
      stateDimN: sim.stateDimN,
      assocPairs: sim.assocPairs,
      dModel: sim.dModel
    });

    // Ensure reset text baselines and alignment
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "selective") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Selective State-Space Traces", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Gate Bars & Retention Error", undefined, PALETTE.green);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: targetTrace (green dashed), ltiStateTrace (orange), selectiveStateTrace (blue)
      const topLegendY = left.y + 18;
      ctx.save();
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Target", left.x + 12, topLegendY);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("LTI State", left.x + 60, topLegendY);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Selective", left.x + 124, topLegendY);

      const plotY = left.y + 36;
      const plotH = Math.max(60, left.h - 48);
      const plotW = Math.max(80, left.w - 24);
      const plotX = left.x + 12;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const T = res.targetTrace.length;
      const dx = plotW / (T - 1);

      // Draw target trace (green dashed)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const px = plotX + t * dx;
        const val = res.targetTrace[t];
        const py = plotY + plotH * 0.5 - val * (plotH * 0.35);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw LTI state trace (orange)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const px = plotX + t * dx;
        const val = res.ltiStateTrace[t];
        const py = plotY + plotH * 0.5 - val * (plotH * 0.35);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Draw selective state trace (blue)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const px = plotX + t * dx;
        const val = res.selectiveStateTrace[t];
        const py = plotY + plotH * 0.5 - val * (plotH * 0.35);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // Right panel: deltaGateTrace bars + retention error comparison
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + 22;

      ctx.save();
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Delta Gate Trace (Strength: ${sim.selectiveStrength.toFixed(1)})`, rx, ry);
      ry += 16;

      const rightBarTop = ry;
      const rightFooterH = isCompact ? 38 : 44;
      const gatePlotH = Math.max(24, right.h - (rightBarTop - right.y) - rightFooterH - 8);
      const colW = Math.max(4, (rw - 12) / T);
      for (let t = 0; t < T; t++) {
        const gateVal = res.deltaGateTrace[t];
        const barH = Math.max(2, gatePlotH * clamp(gateVal / 2.5, 0.05, 1.0));
        const bx = rx + t * colW;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, rightBarTop, Math.max(2, colW - 2), gatePlotH);
        ctx.fillStyle = gateVal > 0.5 ? PALETTE.blue : PALETTE.sub;
        ctx.fillRect(bx, rightBarTop + gatePlotH - barH, Math.max(2, colW - 2), barH);
      }

      ry = rightBarTop + gatePlotH + 16;
      ctx.fillStyle = PALETTE.orange;
      ctx.font = isCompact ? "9px sans-serif" : "11px sans-serif";
      ctx.fillText(`LTI MSE: ${res.ltiRetentionErr.toFixed(4)}`, rx, ry);
      ry += isCompact ? 13 : 16;
      ctx.fillStyle = PALETTE.green;
      ctx.fillText(`Selective MSE: ${res.selectiveRetentionErr.toFixed(4)}`, rx, ry);
      ctx.restore();

    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "FLOPs: Attention vs SSM", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "DeltaNet vs Linear Recall", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: log-scale attnFlopsCurve (red dashed) vs ssmFlopsCurve (blue solid) across seqLens
      const topLegendY = left.y + 18;
      ctx.save();
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Attn O(L^2)", left.x + 12, topLegendY);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`SSM O(L, N=${sim.stateDimN})`, left.x + 92, topLegendY);

      const plotY = left.y + 36;
      const plotH = Math.max(60, left.h - 52);
      const plotW = Math.max(80, left.w - 24);
      const plotX = left.x + 12;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const lens = res.seqLens;
      const numPts = lens.length;
      const dx = plotW / (numPts - 1);

      const maxFlops = Math.max(...res.attnFlopsCurve);
      const minFlops = Math.min(...res.ssmFlopsCurve.filter(f => f > 0)) || 1e3;
      const logMax = Math.log10(maxFlops);
      const logMin = Math.log10(minFlops);
      const logSpan = Math.max(1, logMax - logMin);

      const getPy = (val: number) => {
        const clampedVal = Math.max(minFlops, Math.min(maxFlops, val));
        const lVal = Math.log10(clampedVal);
        const norm = (lVal - logMin) / logSpan;
        return plotY + plotH - norm * plotH;
      };

      // Attn FLOPs (red dashed)
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < numPts; i++) {
        const px = plotX + i * dx;
        const py = getPy(res.attnFlopsCurve[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // SSM FLOPs (blue solid)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < numPts; i++) {
        const px = plotX + i * dx;
        const py = getPy(res.ssmFlopsCurve[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Crossover L: ${res.crossoverSeqLen}`, plotX + 4, plotY + 16);
      ctx.restore();

      // Right panel: linearRecallMse (orange) vs deltaNetRecallMse (green) horizontal bars + summary
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + 22;

      ctx.save();
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Associative Recall (Pairs: ${sim.assocPairs})`, rx, ry);
      ry += 20;

      const maxMse = Math.max(0.5, res.linearRecallMse, res.deltaNetRecallMse);
      const linW = Math.max(4, rw * clamp(res.linearRecallMse / maxMse, 0.05, 1.0));
      const dnW = Math.max(4, rw * clamp(res.deltaNetRecallMse / maxMse, 0.05, 1.0));

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText("Linear Attention MSE", rx, ry);
      ry += 14;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rx, ry, linW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(res.linearRecallMse.toFixed(3), rx + linW + 6, ry + 11);
      ry += 26;

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("DeltaNet MSE", rx, ry);
      ry += 14;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, ry, dnW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(res.deltaNetRecallMse.toFixed(3), rx + dnW + 6, ry + 11);
      ry += 30;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText("Delta rule updates correct outer-product", rx, ry);
      ry += 15;
      ctx.fillText("crossover crosstalk in associative memory.", rx, ry);
      ctx.restore();
    }

    const handles = labL4SubquadraticSsmMambaDeltanet.getHandles
      ? labL4SubquadraticSsmMambaDeltanet.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL4Inspector
};
