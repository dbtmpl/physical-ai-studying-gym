import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused,
  type PanelBox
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
  view: "selective" | "complexity_delta" | "ttt";
  stateDimN: number;
  selectiveStrength: number;
  assocPairs: number;
  tttInnerLr: number;
  dModel: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "complexity_delta",
  stateDimN: 16,
  selectiveStrength: 0.8,
  assocPairs: 6,
  tttInnerLr: 0.35,
  dModel: 512
};

function buildParamsKey(sim: Omit<LabL4Sim, "lastParamsKey">): string {
  return `${sim.view}|${sim.stateDimN}|${sim.selectiveStrength.toFixed(2)}|${sim.assocPairs}|${sim.tttInnerLr.toFixed(2)}|${sim.dModel}`;
}

function toSimParams(params: LabParams): LabL4Sim {
  const viewRaw = String(params.view ?? "complexity_delta");
  const view: "selective" | "complexity_delta" | "ttt" =
    viewRaw === "selective" ? "selective" : viewRaw === "ttt" ? "ttt" : "complexity_delta";
  const stateDimN = clamp(Math.round(Number(params.stateDimN ?? 16) / 4) * 4, 4, 64);
  const selectiveStrength = clamp(Math.round(Number(params.selectiveStrength ?? 0.8) * 10) / 10, 0.0, 1.0);
  const assocPairs = clamp(Math.round(Number(params.assocPairs ?? 6)), 2, 10);
  const tttInnerLr = clamp(Math.round(Number(params.tttInnerLr ?? 0.35) * 20) / 20, 0.0, 2.5);
  const dModel = clamp(Math.round(Number(params.dModel ?? 512)), 256, 1024);
  const base = { view, stateDimN, selectiveStrength, assocPairs, tttInnerLr, dModel };
  return { ...base, lastParamsKey: buildParamsKey(base) };
}

function syncSimWithParams(sim: LabL4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function evalSim(sim: LabL4Sim) {
  return computeSubquadraticSsmAndDeltanet({
    selectiveStrength: sim.selectiveStrength,
    stateDimN: sim.stateDimN,
    assocPairs: sim.assocPairs,
    tttInnerLr: sim.tttInnerLr,
    dModel: sim.dModel
  });
}

function estimatePanelInnerRect(panel: PanelBox): SafeRect {
  const isCompactH = panel.h < 148;
  const isUltraCompact = panel.h < 120;
  const pad = isCompactH ? (isUltraCompact ? 6 : 8) : panel.w < 460 ? 10 : 12;
  const headerH = isCompactH ? (isUltraCompact ? 19 : 22) : panel.w < 460 ? 30 : 34;
  const ix = panel.x + pad;
  const iy = panel.y + headerH + 2;
  const iw = Math.max(20, panel.w - pad * 2);
  const ih = Math.max(20, panel.h - headerH - pad - 2);
  return {
    x: ix,
    y: iy,
    w: iw,
    h: ih,
    cx: ix + iw * 0.5,
    cy: iy + ih * 0.5,
    fullW: panel.w,
    fullH: panel.h
  };
}

function getHandleTrackGeom(leftInner: SafeRect) {
  if (leftInner.h < 150 && leftInner.w >= 240) {
    const trackW = clamp(Math.floor(leftInner.w * 0.24), 56, 86);
    const trackX = leftInner.x + leftInner.w - trackW - 14;
    const trackY = leftInner.y + leftInner.h - 14;
    return { trackX, trackW, trackY, isCompact: true, sideMounted: true };
  }
  const isCompact = leftInner.w < 260 || leftInner.h < 150;
  const sidePad = isCompact ? 14 : 20;
  const trackX = leftInner.x + sidePad;
  const trackW = Math.max(60, leftInner.w - sidePad * 2);
  const trackY = leftInner.y + leftInner.h - (isCompact ? 11 : 14);
  return { trackX, trackW, trackY, isCompact, sideMounted: false };
}

const LabL4Inspector: React.FC<LabInspectorProps<LabL4Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "4px" } },
      [
        { key: "selective", label: "Selective SSM" },
        { key: "complexity_delta", label: "Complexity & Delta" },
        { key: "ttt", label: "Test-Time Training" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 6px",
              borderRadius: "6px",
              fontSize: "10.5px",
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Selective Strength: ${p.selectiveStrength.toFixed(1)}`),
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
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Inner Learning Rate: ${p.tttInnerLr.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 2.5,
        step: 0.05,
        value: p.tttInnerLr,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("tttInnerLr", parseFloat(e.target.value)),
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
  controlsSummary: "Switch between Selective SSM, Complexity & DeltaNet, and Test-Time Training views, and tune selective strength, state dimension N, association pairs, and inner learning rate.",
  landmarkPapers: ["gu2023mamba", "yang2024deltanet", "sun2024ttt", "vaswani2017attention"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL4Sim => toSimParams(params),
  resetSim: (sim: LabL4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "lti-forgetting",
      label: "LTI Forgetting",
      description: "Fixed linear time-invariant state space forgetting crucial pulses due to constant decay.",
      params: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35, dModel: 512 }
    },
    {
      id: "mamba-selective",
      label: "Mamba Selective",
      description: "Input-dependent selective gating locking onto salient pulses and filtering distractors.",
      params: { view: "selective", stateDimN: 16, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35, dModel: 512 }
    },
    {
      id: "delta-overwrite",
      label: "Delta Overwrite",
      description: "Repeated-key overwrite test where DeltaNet corrects memory errors far below linear attention.",
      params: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35, dModel: 512 }
    },
    {
      id: "ttt-inner-loop",
      label: "TTT Fast Weights",
      description: "Test-time training inner gradient descent adapting fast weights across token steps.",
      params: { view: "ttt", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.8, dModel: 512 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Architecture View",
      options: [
        { label: "Selective SSM", value: "selective" },
        { label: "Complexity & Delta", value: "complexity_delta" },
        { label: "Test-Time Training", value: "ttt" }
      ]
    },
    {
      kind: "slider",
      key: "selectiveStrength",
      label: "Selective Strength",
      min: 0.0,
      max: 1.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "complexity_delta") === "selective"
    },
    {
      kind: "slider",
      key: "stateDimN",
      label: "State Dim N",
      min: 4,
      max: 64,
      step: 4,
      visibleWhen: (p: LabParams) => String(p.view ?? "complexity_delta") === "complexity_delta"
    },
    {
      kind: "slider",
      key: "assocPairs",
      label: "Assoc Pairs",
      min: 2,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "complexity_delta") !== "selective"
    },
    {
      kind: "slider",
      key: "tttInnerLr",
      label: "Inner Learning Rate",
      min: 0.0,
      max: 2.5,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "complexity_delta") === "ttt"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "The Sequence Memory Wall",
      title: "Escaping the Quadratic Key-Value Cache",
      body: "Standard transformers from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) compare every new query against every past token, so compute grows quadratically as $O(L^2 d)$ and the key-value cache balloons across 100k-token contexts. On screen right now, the left panel plots log-scale FLOPs across sequence length, comparing quadratic attention (red dashed) against linear state-space recurrence (blue solid) with a draggable state-size slider below. The right panel contrasts associative recall error between additive linear attention (orange) and DeltaNet (green).",
      callout: "Recurrent fixed-size states run in O(L) time, avoiding the quadratic key-value bottleneck.",
      presetPatch: { view: "complexity_delta", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-2",
      kicker: "State-Space Models",
      title: "Fixed Decay Forgets Sparse Signals",
      body: "Linear time-invariant (LTI) state-space models compress history into a single state vector updated via zero-order hold discretization. On the left panel now, the orange LTI trace blurs and forgets the green dashed target pulses because a constant decay rate treats every incoming token identically, drowning sharp cues in background noise.",
      callout: "Fixed-decay LTI recurrence runs in linear time but washes out sparse target pulses.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-3",
      kicker: "Mamba Selectivity",
      title: "Input-Dependent Gating Locks Onto Salient Tokens",
      body: "Mamba solves LTI amnesia by making step size $\\Delta$, input projection $B$, and output projection $C$ depend on the current token. Salient pulses widen the blue gate bars on the right so new values latch into state, while distractor tokens close the gate so stored context persists cleanly across long stretches.",
      callout: "Input-dependent gating lets selective state-space models remember cues and ignore noise.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "DeltaNet Correction",
      title: "Erasing Stale Memories with the Delta Rule",
      body: "Plain linear attention sums key-value outer products $S = \\sum v k^T$, causing crosstalk whenever the same key is updated with a new value. DeltaNet uses an error-correcting delta rule $S_t = S_{t-1} + \\beta (v_t - S_{t-1} k_t) k_t^T$ to subtract the stale prediction before writing, cutting associative recall error dramatically.",
      callout: "Delta updates actively overwrite stale key-value bindings instead of accumulating crosstalk.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-5",
      kicker: "Test-Time Training",
      title: "Hidden States as Fast-Weight Neural Networks",
      body: "Test-Time Training (TTT) goes one step further: the hidden state itself is a fast-weight matrix $W_t$ trained at inference time via inner gradient descent on a self-supervised reconstruction loss. On screen now, the left curve tracks pre-update loss (orange) vs post-update error (green) across token steps, while the right curve shows recall MSE across inner learning rates.",
      callout: "TTT turns sequence compression into online inner-loop gradient descent over fast weights.",
      presetPatch: { view: "ttt", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Enable Selective Gating to Reduce Retention Error",
      body: "In the Selective SSM view, the left panel compares target pulses (green dashed) against a fixed LTI trace (orange) and a selective Mamba trace (blue). Starting with selective strength at zero, the blue trace overlaps the blurry orange LTI baseline. Raise Selective Strength to 0.8 or higher so the gate bars open on salient pulses and selective retention MSE drops below LTI MSE.",
      tryPrompt: "Raise Selective Strength to 0.8 or higher in the Selective SSM view.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 },
      visibleControls: ["view", "selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation: "We solved the LTI forgetting failure where constant decay smears sparse signals. Input-dependent gating expands the transition step on salient tokens and shrinks it on distractors, preserving target memory across time.",
      takeaway: "Input-dependent selection lets recurrent state spaces retain sparse target cues while filtering out noise.",
      goal: {
        prompt: "Raise Selective Strength to 0.8 or higher so selective MSE falls below LTI MSE.",
        check: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return sim.view === "selective" && sim.selectiveStrength >= 0.8 && res.selectiveRetentionErr < res.ltiRetentionErr;
        },
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `Strength = ${sim.selectiveStrength.toFixed(1)} (Sel MSE: ${res.selectiveRetentionErr.toFixed(3)} vs LTI: ${res.ltiRetentionErr.toFixed(3)})`;
        }
      },
      formalization: {
        label: "Selective SSM Recurrence",
        formula: "h_t = \\exp(-\\Delta_t A) h_{t-1} + \\Delta_t B_t x_t",
        citations: ["gu2023mamba"]
      },
      microCheck: {
        question: "Why do fixed LTI state-space models struggle to track sparse salient tokens amid noise?",
        options: [
          "Their hidden state dimension is infinite",
          "Their decay step is constant and cannot adapt to token content",
          "They require quadratic attention matrices",
          "They only process fixed 8-token windows"
        ],
        correctIndex: 1,
        explanation: "Because LTI parameters never change with the input, every token decays the state at the same rate instead of latching onto salient cues."
      }
    },
    {
      id: "step-2",
      title: "Scale State Dimension N to Shift the FLOP Crossover",
      body: "Switch to the Complexity & Delta view. The left panel plots attention FLOPs (red dashed) against state-space FLOPs (blue solid) on a log scale across sequence lengths. Starting from state dimension N = 4, raise State Dim N to 32 or higher and watch the blue curve shift upward, moving the sequence-length crossover point rightward as recurrent state capacity grows.",
      tryPrompt: "Switch to Complexity & Delta view and raise State Dim N to 32 or higher.",
      presetPatch: { view: "complexity_delta", stateDimN: 4, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "FLOP Crossover",
          title: "Trading State Capacity for Crossover Length",
          body: "In Step 1 we saw how selective gating protects memory quality; now we inspect compute cost as context grows. A state-space layer processes each token in linear time proportional to state dimension N, whereas standard attention pays quadratic cost in sequence length L. Larger N boosts memory capacity at the price of a higher per-token constant.",
          callout: "Watch the crossover sequence length shift rightward as State Dim N grows."
        }
      ],
      visibleControls: ["view", "stateDimN"],
      visibleLayers: ["complexity"],
      focusHandles: ["sim-handle"],
      whyExplanation: "We quantified the compute crossover between quadratic attention and linear recurrence. Increasing state dimension N multiplies the per-token recurrent projection cost, shifting the break-even sequence length higher.",
      takeaway: "Linear recurrence beats quadratic attention beyond a crossover length set by the state dimension.",
      goal: {
        prompt: "Raise State Dim N to 32 or higher in the Complexity & Delta view.",
        check: (sim: LabL4Sim) => sim.view === "complexity_delta" && sim.stateDimN >= 32,
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `N = ${sim.stateDimN} (Crossover L = ${res.crossoverSeqLen})`;
        }
      },
      formalization: {
        label: "SSM vs Attention Complexity",
        formula: "\\text{FLOPs}_{\\text{SSM}} = \\mathcal{O}(L \\cdot d \\cdot N), \\quad \\text{FLOPs}_{\\text{Attn}} = \\mathcal{O}(L^2 \\cdot d)",
        citations: ["gu2023mamba", "vaswani2017attention"]
      },
      microCheck: {
        question: "How does recurrent state-space compute scale with sequence length L compared to full attention?",
        options: [
          "State space is O(L^2) and attention is O(L)",
          "Both scale as O(L^2)",
          "State space scales linearly O(L) while attention scales quadratically O(L^2)",
          "Both stay constant O(1) for all lengths"
        ],
        correctIndex: 2,
        explanation: "Recurrent state updates perform fixed work per token for O(L) total scaling, whereas attention pairs every query with every key for O(L^2)."
      }
    },
    {
      id: "step-3",
      title: "Trigger Repeated-Key Overwrites in DeltaNet",
      body: "Look at the right panel in Complexity & Delta view, which compares associative recall error between additive linear attention (orange) and DeltaNet (green). With only 2 association pairs, keys never collide and both errors stay small. Raise Assoc Pairs to 6 or higher so keys repeat with new values, exposing additive crosstalk while DeltaNet keeps error low.",
      tryPrompt: "Raise Assoc Pairs to 6 or higher in the Complexity & Delta view.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 2, tttInnerLr: 0.35 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Associative Recall",
          title: "Why Additive Memory Breaks on Key Overwrites",
          body: "Standard linear attention writes each key-value pair by summing outer products into a matrix, never erasing prior values when a key reappears. DeltaNet first queries the matrix to predict the old value, then adds only the residual error, cleanly overwriting stale bindings without quadratic attention.",
          callout: "Delta updates prevent outer-product crosstalk when recurring keys are reassigned."
        }
      ],
      visibleControls: ["assocPairs", "view"],
      visibleLayers: ["delta"],
      focusHandles: ["sim-handle"],
      whyExplanation: "We revealed why naive linear attention fails associative overwrites. Additive outer products sum conflicting values onto the same key direction, whereas the delta rule subtracts the prior projection before writing.",
      takeaway: "Error-correcting delta updates eliminate stale-key crosstalk inside fixed-size recurrent memory.",
      goal: {
        prompt: "Raise Assoc Pairs to 6 or higher so repeated keys trigger DeltaNet error correction.",
        check: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return sim.view === "complexity_delta" && sim.assocPairs >= 6 && res.deltaNetRecallMse < res.linearRecallMse;
        },
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `Pairs = ${sim.assocPairs} (DeltaNet MSE: ${res.deltaNetRecallMse.toFixed(3)} vs Linear: ${res.linearRecallMse.toFixed(3)})`;
        }
      },
      formalization: {
        label: "DeltaNet Update Rule",
        formula: "S_t = S_{t-1} + \\beta (v_t - S_{t-1} k_t) k_t^T",
        citations: ["yang2024deltanet"]
      },
      microCheck: {
        question: "Why does pure linear attention suffer high retrieval error when association keys repeat with updated values?",
        options: [
          "It discards all hidden state every step",
          "It sums outer products additively without subtracting stale predictions",
          "It requires negative sequence lengths",
          "It uses zero-order hold discretization"
        ],
        correctIndex: 1,
        explanation: "Summing outer products leaves old values embedded in the matrix, whereas DeltaNet subtracts S_{t-1} k_t before writing the new target."
      }
    },
    {
      id: "step-4",
      title: "Adapt Fast Weights with Test-Time Training",
      body: "Switch to the Test-Time Training view. Here the hidden state is a nonlinear fast-weight matrix updated by one inner gradient step on each incoming key-value token. At inner learning rate 0.0, fast weights never adapt and recall error stays high. Tune Inner Learning Rate into the sweet spot (around 0.6 to 1.2) so post-step errors collapse and recall MSE drops below 0.025 without overshooting.",
      tryPrompt: "Switch to Test-Time Training view and tune Inner Learning Rate so recall MSE drops below 0.025.",
      presetPatch: { view: "ttt", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.0 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Test-Time Training",
          title: "Turning Sequence State Into an Inner-Loop Learner",
          body: "DeltaNet performs a single linear error correction per step, which can be viewed as one step of gradient descent on a quadratic loss. Test-Time Training (TTT) generalizes this idea by making the recurrent hidden state a nonlinear fast-weight network that takes inner-loop gradient steps on every token stream, trading sensitivity to the inner learning rate for richer expressive capacity.",
          callout: "Watch post-update step error plunge inside the inner learning-rate sweet spot."
        }
      ],
      visibleControls: ["view", "tttInnerLr", "assocPairs"],
      visibleLayers: ["ttt"],
      focusHandles: ["sim-handle"],
      whyExplanation: "We connected delta updates to online gradient optimization. When the inner learning rate is zero, fast weights freeze; inside the stable basin, each step cuts token loss sharply, while too large a step overshoots and raises recall error.",
      takeaway: "Test-Time Training turns recurrent memory into online fast-weight gradient descent with an optimal inner step size.",
      goal: {
        prompt: "Tune Inner Learning Rate in Test-Time Training view so fast-weight recall MSE drops below 0.025.",
        check: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return sim.view === "ttt" && res.tttRecallErr < 0.025;
        },
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `Inner LR = ${sim.tttInnerLr.toFixed(2)}, Recall MSE = ${res.tttRecallErr.toFixed(4)} (target < 0.025)`;
        }
      },
      formalization: {
        label: "TTT Fast-Weight Inner Update",
        formula: "W_{t+1} = W_t - \\eta_{\\text{in}} \\nabla_W \\frac{1}{2} \\|\\tanh(W_t k_t) - v_t\\|^2",
        citations: ["sun2024ttt"]
      },
      microCheck: {
        question: "What happens in a Test-Time Training layer if the inner learning rate is pushed too high?",
        options: [
          "The hidden state converts into a fixed LTI filter",
          "Inner gradient steps overshoot the fast-weight minimum and recall error climbs back up",
          "Sequence complexity turns quadratic O(L^2)",
          "Association pairs are deleted from the input stream"
        ],
        correctIndex: 1,
        explanation: "Just like outer-loop SGD, an excessive inner learning rate causes fast-weight updates to overshoot on each token, degrading associative recall."
      }
    },
    {
      id: "step-5",
      title: "Achieve Precision Selective Retention",
      body: "Return to the Selective SSM view starting from weak selectivity (0.2). Raise Selective Strength to 1.0 to verify that full input-dependent gating drives the blue selective state trace tightly onto the green target pulses and pushes selective retention MSE below 0.10.",
      tryPrompt: "Switch to Selective SSM view and set Selective Strength to 1.0.",
      presetPatch: { view: "selective", stateDimN: 32, selectiveStrength: 0.2, assocPairs: 6, tttInnerLr: 0.8 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Precision Gating",
          title: "Closing the Gap to Exact Pulse Retention",
          body: "Having seen how linear delta rules and nonlinear TTT fast weights resolve key-value interference, we return to scalar pulse gating to confirm how high selectivity isolates signal from background clutter.",
          callout: "Confirm selective retention error drops below 0.10 at maximum selectivity."
        }
      ],
      visibleControls: ["view", "selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation: "At full selectivity, the input gate opens wide on salient cues and closes tightly during quiescent noise intervals, minimizing mean-squared retention error against the ground-truth pulse train.",
      takeaway: "Strong input selectivity lets recurrent state spaces hold sparse information accurately across noisy horizons.",
      goal: {
        prompt: "Set Selective Strength to 1.0 in Selective SSM view so selective MSE is below 0.10.",
        check: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return sim.view === "selective" && sim.selectiveStrength >= 0.99 && res.selectiveRetentionErr < 0.10;
        },
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `Strength = ${sim.selectiveStrength.toFixed(1)}, Sel MSE = ${res.selectiveRetentionErr.toFixed(4)}`;
        }
      },
      formalization: {
        label: "Selective Retention Error",
        formula: "\\mathcal{E}_{\\text{sel}} = \\frac{1}{T} \\sum_{t=1}^T (h_t - y_t)^2 < 0.10",
        citations: ["gu2023mamba"]
      },
      microCheck: {
        question: "What happens to the gate step size during distractor tokens at maximum selectivity?",
        options: [
          "It grows infinitely large to erase all past state",
          "It shrinks near zero so noise does not overwrite the stored signal",
          "It switches the layer to full quadratic softmax",
          "It doubles the model parameter count"
        ],
        correctIndex: 1,
        explanation: "A tiny gate step during noise keeps exp(-Delta) near 1, preserving the previously latched target value untouched."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Quadratic vs Linear Scaling",
      kicker: "Complexity",
      question: "Why do standard attention layers scale quadratically $O(L^2)$ with sequence length?",
      options: [
        "Embedding dimensions double at every decoder layer",
        "Every query token scores against all past key tokens across the sequence",
        "Zero-order hold discretization requires quadratic matrix inversion",
        "Feedforward MLPs multiply sequence tokens pairwise"
      ],
      correctIndex: 1,
      hint: "Consider the dimensions of the query-key attention score matrix.",
      explanation: "Computing pairwise dot products between L queries and L keys produces an L x L matrix, yielding O(L^2) time and KV-cache growth."
    },
    {
      id: "quiz-2",
      title: "State-Space Discretization",
      kicker: "SSM Recurrence",
      question: "How are continuous state-space equations converted into discrete step-by-step recurrences?",
      options: [
        "By truncating Taylor series with zero step size",
        "By expanding them into quadratic attention maps",
        "By running outer-loop SGD during every forward pass",
        "By applying zero-order hold (ZOH) discretization to produce step matrices"
      ],
      correctIndex: 3,
      hint: "Recall the exponential matrix mapping used for piecewise-constant inputs.",
      explanation: "Zero-order hold discretization turns continuous dynamics dx/dt = Ax + Bu into discrete recurrent updates h_t = A_d h_{t-1} + B_d x_t."
    },
    {
      id: "quiz-3",
      title: "Mamba Selectivity",
      kicker: "Gating",
      question: "What fundamental weakness of fixed LTI state-space models does Mamba fix with selectivity?",
      options: [
        "Inability to filter distractors or latch onto content-specific tokens",
        "Inability to run on sequences longer than 16 tokens",
        "Excessive quadratic KV-cache memory growth",
        "Lack of parallelizable scan structure during inference"
      ],
      correctIndex: 0,
      hint: "Compare constant decay rates against input-dependent gates.",
      explanation: "Constant LTI decay blurs all tokens uniformly, while input-dependent Delta, B, and C projections let Mamba selectively retain or drop content."
    },
    {
      id: "quiz-4",
      title: "DeltaNet Error Correction",
      kicker: "Delta Rule",
      question: "How does DeltaNet improve associative recall over pure additive linear attention?",
      options: [
        "It eliminates all recurrent matrix states",
        "It runs full softmax attention on every odd token",
        "It subtracts the current state's prediction before writing the new value, erasing stale bindings",
        "It caps context length at 512 tokens"
      ],
      correctIndex: 2,
      hint: "Look at the (v_t - S_{t-1} k_t) residual term in the update.",
      explanation: "By subtracting S_{t-1} k_t before adding the new outer product, DeltaNet overwrites outdated key-value associations cleanly."
    },
    {
      id: "quiz-5",
      title: "Test-Time Training Fast Weights",
      kicker: "2026 Frontier",
      question: "How does a Test-Time Training (TTT) layer update its hidden state as tokens arrive?",
      options: [
        "It freezes all weights and stores raw key-value tensors indefinitely",
        "It treats the hidden state as fast weights updated via inner-loop gradient descent on each token",
        "It drops every second token to halve sequence length",
        "It replaces activation functions with lookup tables"
      ],
      correctIndex: 1,
      hint: "Think about what the inner learning rate controls in the TTT view.",
      explanation: "TTT turns the hidden state into a small parametric model whose weights update via gradient steps on a self-supervised loss at test time."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
      category: "architecture",
      markdown: "Gu and Dao (2023) introduced Mamba, parameterizing SSM step sizes and projections as functions of the input token and pairing them with a hardware-aware parallel scan to achieve transformer-quality modeling in linear time.",
      formula: "h_t = \\bar{A}_t h_{t-1} + \\bar{B}_t x_t",
      citations: ["gu2023mamba"]
    },
    {
      id: "dd-2",
      title: "DeltaNet: Parallelizing Linear Transformers with the Delta Rule",
      category: "theory",
      markdown: "Yang et al. (2024) formulated chunkwise parallel DeltaNet, replacing additive outer-product accumulation with error-correcting delta updates to eliminate associative crosstalk on repeated keys.",
      formula: "S_t = S_{t-1} + \\beta_t (v_t - S_{t-1} k_t) k_t^T",
      citations: ["yang2024deltanet"]
    },
    {
      id: "dd-3",
      title: "Learning to (Learn at Test Time): Expressive Hidden States",
      category: "architecture",
      markdown: "Sun et al. (2025) showed that making the recurrent hidden state a nonlinear machine learning model updated by inner-loop gradient descent unifies linear RNNs with expressive in-context compression across long sequences.",
      formula: "W_t = W_{t-1} - \\eta_{\\text{in}} \\nabla_W \\ell(W_{t-1}; x_t)",
      citations: ["sun2024ttt", "vaswani2017attention"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftInner = estimatePanelInnerRect(panels.left);
    const { trackX, trackW, trackY } = getHandleTrackGeom(leftInner);
    const sim = state.sim;

    let frac = 0.5;
    let label = "drag";
    if (sim.view === "selective") {
      frac = clamp(sim.selectiveStrength, 0, 1);
      label = `Sel=${sim.selectiveStrength.toFixed(1)}`;
    } else if (sim.view === "complexity_delta") {
      frac = clamp((sim.stateDimN - 4) / 60, 0, 1);
      label = `N=${sim.stateDimN}`;
    } else {
      frac = clamp(sim.tttInnerLr / 2.5, 0, 1);
      label = `LR=${sim.tttInnerLr.toFixed(2)}`;
    }

    return [
      {
        id: "sim-handle",
        x: trackX + frac * trackW,
        y: trackY,
        radius: 8,
        label
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL4Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftInner = estimatePanelInnerRect(panels.left);
    const { trackX, trackW } = getHandleTrackGeom(leftInner);
    const frac = clamp((pointer.x - trackX) / Math.max(1, trackW), 0, 1);

    if (sim.view === "selective") {
      const nextSel = clamp(Math.round(frac * 10) / 10, 0.0, 1.0);
      sim.selectiveStrength = nextSel;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("selectiveStrength", nextSel);
    } else if (sim.view === "complexity_delta") {
      const nextN = clamp(Math.round((4 + frac * 60) / 4) * 4, 4, 64);
      sim.stateDimN = nextN;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("stateDimN", nextN);
    } else {
      const nextLr = clamp(Math.round(frac * 2.5 * 20) / 20, 0.0, 2.5);
      sim.tttInnerLr = nextLr;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("tttInnerLr", nextLr);
    }
  },

  getHud: (sim: LabL4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = evalSim(sim);
    if (sim.view === "ttt") {
      return [
        { label: "View", value: "TTT", tone: "purple" },
        { label: "Inner LR", value: sim.tttInnerLr.toFixed(2), tone: "blue" },
        { label: "TTT MSE", value: res.tttRecallErr.toFixed(3), tone: res.tttRecallErr < 0.025 ? "green" : "orange" },
        { label: "Linear MSE", value: res.linearRecallMse.toFixed(3), tone: "red" }
      ];
    }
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
    const res = evalSim(sim);

    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "selective") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Selective State-Space Traces",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Gate Bars & Retention Error",
        undefined,
        PALETTE.green
      );
      const isCompact = left.w < 280 || left.h < 150;
      const trackGeom = getHandleTrackGeom(estimatePanelInnerRect(panels.left));

      // Left panel: clipped plot + dedicated handle track below plot border
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padX = isCompact ? 8 : 12;
      const topLegendY = left.y + (isCompact ? 11 : 15);
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Target", left.x + padX, topLegendY);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("LTI State", left.x + padX + 48, topLegendY);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Selective", left.x + padX + 108, topLegendY);

      const handleZoneH = trackGeom.sideMounted ? 4 : isCompact ? 22 : 28;
      const plotX = left.x + padX;
      const plotY = left.y + (isCompact ? 16 : 22);
      const plotRight = trackGeom.sideMounted ? trackGeom.trackX - 16 : left.x + left.w - padX;
      const plotW = Math.max(60, plotRight - plotX);
      const plotH = Math.max(36, left.h - (plotY - left.y) - handleZoneH - 4);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const T = res.targetTrace.length;
      const dx = plotW / Math.max(1, T - 1);

      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const px = plotX + t * dx;
        const py = plotY + plotH * 0.5 - res.targetTrace[t] * (plotH * 0.35);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const px = plotX + t * dx;
        const py = plotY + plotH * 0.5 - res.ltiStateTrace[t] * (plotH * 0.35);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const px = plotX + t * dx;
        const py = plotY + plotH * 0.5 - res.selectiveStateTrace[t] * (plotH * 0.35);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // Handle track cleanly below plot box
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(trackGeom.trackX, trackGeom.trackY);
      ctx.lineTo(trackGeom.trackX + trackGeom.trackW, trackGeom.trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: clipped deltaGateTrace bars + retention MSE readout
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rCompact = right.h < 145 || right.w < 260;
      const rx = right.x + (rCompact ? 8 : 14);
      const rw = Math.max(60, right.w - (rCompact ? 16 : 28));
      const titleY = right.y + (rCompact ? 11 : 16);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Gate Trace (Strength: ${sim.selectiveStrength.toFixed(1)})`, rx, titleY);

      const barTop = right.y + (rCompact ? 17 : 26);
      const footerH = rCompact ? 26 : 36;
      const gatePlotH = Math.max(20, right.h - (barTop - right.y) - footerH - 4);
      const colStep = rw / T;
      const colW = Math.max(2, colStep - 2);
      for (let t = 0; t < T; t++) {
        const gateVal = res.deltaGateTrace[t];
        const barH = Math.max(2, gatePlotH * clamp(gateVal / 2.5, 0.05, 1.0));
        const bx = rx + t * colStep;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, barTop, colW, gatePlotH);
        ctx.fillStyle = gateVal > 0.5 ? PALETTE.blue : PALETTE.sub;
        ctx.fillRect(bx, barTop + gatePlotH - barH, colW, barH);
      }

      const errY1 = Math.min(right.y + right.h - (rCompact ? 14 : 20), barTop + gatePlotH + (rCompact ? 11 : 15));
      const errY2 = Math.min(right.y + right.h - (rCompact ? 4 : 6), errY1 + (rCompact ? 11 : 14));
      ctx.font = rCompact ? "9px sans-serif" : "10.5px sans-serif";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText(`LTI Retention MSE: ${res.ltiRetentionErr.toFixed(4)}`, rx, errY1);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText(`Selective MSE: ${res.selectiveRetentionErr.toFixed(4)}`, rx, errY2);
      ctx.restore();
    } else if (sim.view === "complexity_delta") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "FLOPs: Attention vs SSM",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "DeltaNet vs Linear Recall",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 280 || left.h < 150;
      const trackGeom = getHandleTrackGeom(estimatePanelInnerRect(panels.left));

      // Left panel: log-scale attnFlopsCurve vs ssmFlopsCurve
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padX = isCompact ? 8 : 12;
      const topLegendY = left.y + (isCompact ? 11 : 15);
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Attn O(L^2)", left.x + padX, topLegendY);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`SSM O(L, N=${sim.stateDimN})`, left.x + padX + 76, topLegendY);

      const handleZoneH = trackGeom.sideMounted ? 4 : isCompact ? 22 : 28;
      const plotX = left.x + padX;
      const plotY = left.y + (isCompact ? 16 : 22);
      const plotRight = trackGeom.sideMounted ? trackGeom.trackX - 16 : left.x + left.w - padX;
      const plotW = Math.max(60, plotRight - plotX);
      const plotH = Math.max(36, left.h - (plotY - left.y) - handleZoneH - 4);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const lens = res.seqLens;
      const numPts = lens.length;
      const dx = plotW / Math.max(1, numPts - 1);

      const maxFlops = Math.max(...res.attnFlopsCurve);
      const minFlops = Math.min(...res.ssmFlopsCurve.filter((f) => f > 0)) || 1e3;
      const logMax = Math.log10(maxFlops);
      const logMin = Math.log10(minFlops);
      const logSpan = Math.max(1, logMax - logMin);

      const getPy = (val: number) => {
        const clampedVal = Math.max(minFlops, Math.min(maxFlops, val));
        const lVal = Math.log10(clampedVal);
        const norm = (lVal - logMin) / logSpan;
        return plotY + plotH - 4 - norm * Math.max(10, plotH - 8);
      };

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
      ctx.fillText(`Crossover L: ${res.crossoverSeqLen}`, plotX + 6, plotY + (isCompact ? 12 : 15));
      ctx.restore();

      // Handle track cleanly below plot box
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(trackGeom.trackX, trackGeom.trackY);
      ctx.lineTo(trackGeom.trackX + trackGeom.trackW, trackGeom.trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: clipped associative recall bars + guarded footer strictly inside right
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rCompact = right.h < 145 || right.w < 260;
      const rx = right.x + (rCompact ? 8 : 14);
      const rw = Math.max(60, right.w - (rCompact ? 16 : 28));
      const valColW = rCompact ? 38 : 44;
      const barTrackW = Math.max(40, rw - valColW - 6);

      const titleY = right.y + (rCompact ? 11 : 16);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Associative Recall (Pairs: ${sim.assocPairs})`, rx, titleY);

      const maxMse = Math.max(0.25, res.linearRecallMse, res.deltaNetRecallMse);
      const linW = Math.max(3, barTrackW * clamp(res.linearRecallMse / maxMse, 0.04, 1.0));
      const dnW = Math.max(3, barTrackW * clamp(res.deltaNetRecallMse / maxMse, 0.04, 1.0));

      const barsTop = right.y + (rCompact ? 20 : 30);
      const showFooterNote = right.h >= 112;
      const footerReserve = showFooterNote ? (rCompact ? 16 : 28) : 4;
      const availBarsH = Math.max(34, right.y + right.h - barsTop - footerReserve);
      const barPitch = Math.min(rCompact ? 26 : 42, availBarsH / 2);
      const barH = clamp(Math.floor(barPitch * 0.42), 7, 14);

      // Bar 1: Linear Attention MSE
      ctx.fillStyle = PALETTE.sub;
      ctx.font = rCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText("Linear Attention MSE", rx, barsTop + (rCompact ? 7 : 9));
      const b1Y = barsTop + (rCompact ? 10 : 14);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, b1Y, barTrackW, barH);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rx, b1Y, linW, barH);
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "right";
      ctx.fillText(res.linearRecallMse.toFixed(3), rx + rw, b1Y + barH - 1);

      // Bar 2: DeltaNet MSE
      const b2Top = barsTop + barPitch;
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("DeltaNet MSE", rx, b2Top + (rCompact ? 7 : 9));
      const b2Y = b2Top + (rCompact ? 10 : 14);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, b2Y, barTrackW, barH);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, b2Y, dnW, barH);
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "right";
      ctx.fillText(res.deltaNetRecallMse.toFixed(3), rx + rw, b2Y + barH - 1);
      ctx.textAlign = "left";

      if (showFooterNote) {
        const noteY = Math.min(right.y + right.h - 5, b2Top + barPitch + (rCompact ? 8 : 12));
        ctx.fillStyle = PALETTE.sub;
        ctx.font = rCompact ? "8.5px sans-serif" : "10px sans-serif";
        ctx.fillText("Delta rule erases stale bindings on key repeats.", rx, noteY);
      }

      ctx.restore();
    } else {
      // TTT view
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "TTT Inner-Loop Loss & Step Error",
        undefined,
        PALETTE.purple
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Recall Error vs Inner Learning Rate",
        undefined,
        PALETTE.blue
      );
      const isCompact = left.w < 280 || left.h < 150;
      const trackGeom = getHandleTrackGeom(estimatePanelInnerRect(panels.left));

      // Left panel: pre-update tttLossTrace (orange dashed) vs post-update tttStepErrors (green solid)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padX = isCompact ? 8 : 12;
      const topLegendY = left.y + (isCompact ? 11 : 15);
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Pre-Update Loss", left.x + padX, topLegendY);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Post-Step Err", left.x + padX + (isCompact ? 88 : 102), topLegendY);

      const handleZoneH = trackGeom.sideMounted ? 4 : isCompact ? 22 : 28;
      const plotX = left.x + padX;
      const plotY = left.y + (isCompact ? 16 : 22);
      const plotRight = trackGeom.sideMounted ? trackGeom.trackX - 16 : left.x + left.w - padX;
      const plotW = Math.max(60, plotRight - plotX);
      const plotH = Math.max(36, left.h - (plotY - left.y) - handleZoneH - 4);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const nSteps = Math.max(1, res.tttLossTrace.length);
      const maxLoss = Math.max(0.25, ...res.tttLossTrace, ...res.tttStepErrors);
      const stepDx = plotW / Math.max(1, nSteps - 1);
      const mapY = (v: number) => plotY + plotH - 5 - clamp(v / maxLoss, 0, 1) * Math.max(10, plotH - 12);

      // Pre-update loss trace (orange dashed)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < nSteps; i++) {
        const px = plotX + (nSteps === 1 ? plotW * 0.5 : i * stepDx);
        const py = mapY(res.tttLossTrace[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Post-step error trace (green solid + dots)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < nSteps; i++) {
        const px = plotX + (nSteps === 1 ? plotW * 0.5 : i * stepDx);
        const py = mapY(res.tttStepErrors[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      for (let i = 0; i < nSteps; i++) {
        const px = plotX + (nSteps === 1 ? plotW * 0.5 : i * stepDx);
        const py = mapY(res.tttStepErrors[i]);
        ctx.fillStyle = PALETTE.green;
        ctx.beginPath();
        ctx.arc(px, py, isCompact ? 2.4 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillText(`Token Steps 1..${nSteps} | Inner LR=${sim.tttInnerLr.toFixed(2)}`, plotX + 6, plotY + (isCompact ? 11 : 14));
      ctx.restore();

      // Dedicated bottom handle track
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(trackGeom.trackX, trackGeom.trackY);
      ctx.lineTo(trackGeom.trackX + trackGeom.trackW, trackGeom.trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: Recall error sweep across inner learning rates + live marker + safe footer
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rCompact = right.h < 145 || right.w < 260;
      const rx = right.x + (rCompact ? 8 : 14);
      const rw = Math.max(60, right.w - (rCompact ? 16 : 28));
      const lrGrid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5];
      const errCurve = lrGrid.map((lr) =>
        computeSubquadraticSsmAndDeltanet({
          selectiveStrength: sim.selectiveStrength,
          stateDimN: sim.stateDimN,
          assocPairs: sim.assocPairs,
          tttInnerLr: lr,
          dModel: sim.dModel
        }).tttRecallErr
      );

      const maxCurveErr = Math.max(0.12, ...errCurve, res.tttRecallErr);
      const headerY = right.y + (rCompact ? 11 : 15);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 9px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText(
        `TTT Recall MSE: ${res.tttRecallErr.toFixed(4)} (Lin: ${res.linearRecallMse.toFixed(3)})`,
        rx,
        headerY
      );

      const cPlotY = right.y + (rCompact ? 16 : 24);
      const footerH = rCompact ? 15 : 22;
      const cPlotH = Math.max(30, right.y + right.h - cPlotY - footerH - 4);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(rx, cPlotY, rw, cPlotH);
      ctx.strokeRect(rx, cPlotY, rw, cPlotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rx, cPlotY, rw, cPlotH);
      ctx.clip();

      const mapCurveY = (v: number) => cPlotY + cPlotH - 5 - clamp(v / maxCurveErr, 0, 1) * Math.max(8, cPlotH - 12);

      // 0.025 target threshold line
      const threshY = mapCurveY(0.025);
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(rx, threshY);
      ctx.lineTo(rx + rw, threshY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Recall error curve (purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < lrGrid.length; i++) {
        const px = rx + (lrGrid[i] / 2.5) * rw;
        const py = mapCurveY(errCurve[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Live dot
      const dotX = rx + clamp(sim.tttInnerLr / 2.5, 0, 1) * rw;
      const dotY = mapCurveY(res.tttRecallErr);
      ctx.fillStyle = res.tttRecallErr < 0.025 ? PALETTE.green : PALETTE.red;
      ctx.beginPath();
      ctx.arc(dotX, dotY, rCompact ? 3.5 : 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();

      const footY = Math.min(right.y + right.h - 4, cPlotY + cPlotH + (rCompact ? 11 : 15));
      ctx.fillStyle = PALETTE.sub;
      ctx.font = rCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillText("Inner LR: 0.0 -> 2.5 (green line = 0.025 target)", rx, footY);
      ctx.restore();
    }

    const handles = labL4SubquadraticSsmMambaDeltanet.getHandles
      ? labL4SubquadraticSsmMambaDeltanet.getHandles(safe, state)
      : [];
    const leftInner = estimatePanelInnerRect(panels.left);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        labelOffsetY: -20,
        bounds: leftInner
      });
    }
  },

  Inspector: LabL4Inspector
};
