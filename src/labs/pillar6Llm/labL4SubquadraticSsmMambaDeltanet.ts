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
    p.view === "selective"
      ? React.createElement(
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
        )
      : null,
    p.view === "complexity_delta"
      ? React.createElement(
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
        )
      : null,
    p.view !== "selective"
      ? React.createElement(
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
      : null,
    p.view === "ttt"
      ? React.createElement(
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
      : null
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
      body: "Imagine taking notes on a thousand-page novel: a standard Transformer from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) photocopies every previous page onto your desk and re-reads the entire stack for every new word. Because every query scores against every earlier key across sequence length $L$ and model width $d$, attention compute climbs quadratically as $\\mathcal{O}(L^2 d)$ while its **key-value (KV) cache** grows linearly with context. **State-Space Models (SSMs)** take a different path, compressing past context into one fixed-size notebook of **state dimension** $N$, cutting compute to linear $\\mathcal{O}(L N d)$ with constant inference memory.\n\nOn the left panel (\"FLOPs: Attention vs SSM\"), the vertical log axis (`10³` to `10⁹` FLOPs) compares red dashed quadratic attention against solid blue linear SSM cost across sequence length, with a state-dimension handle underneath. On the right panel (\"DeltaNet vs Linear Recall\"), horizontal bars preview associative recall error (mean squared error, **MSE**, lower is better) for orange additive linear attention versus green DeltaNet. Next, we test whether a fixed-size state can actually hold onto rare clues buried inside noise.",
      callout:
        "Replacing a growing KV cache with a fixed-size recurrent state of dimension $N$ cuts sequence compute from $\\mathcal{O}(L^2 d)$ to linear $\\mathcal{O}(L N d)$.",
      presetPatch: { view: "complexity_delta", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-2",
      kicker: "State-Space Models",
      title: "Fixed Decay Forgets Sparse Signals",
      body: "Slide 1 showed that fixed-size states run in fast linear time, yet compressing an entire document into finite memory creates a retention problem. We now switch to the **Selective SSM** view. A classic **Linear Time-Invariant (LTI)** state-space model evolves a hidden memory vector $h$ from input signal $x$ using a continuous differential equation $\\dot{h} = A h + B x$ with fixed transition matrices $A$ and $B$. Applying **zero-order hold (ZOH)** discretization holds each token constant across one fixed time step $\\Delta$, producing a constant-decay recurrence $h_t = \\bar{A} h_{t-1} + \\bar{B} x_t$.\n\nLook at the left panel (\"Selective State-Space Traces\"): green dashed **Target** pulses show rare cues that must be remembered, solid orange shows the fixed **LTI State**, and solid blue shows the **Selective** trace, with a selectivity handle below. On the right panel, vertical gate bars show write step $\\Delta_t$ over time above MSE readouts. Because fixed LTI decay treats important pulses and random noise identically, the orange trace blurs every pulse (`LTI MSE 0.685`), and at zero selectivity the blue trace lags even harder (`0.905`). Slide 3 shows how content-aware gating fixes this.",
      callout:
        "Fixed-decay LTI recurrences run in linear time but cannot distinguish sparse target cues from intervening background noise.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-3",
      kicker: "Mamba Selectivity",
      title: "Input-Dependent Gating Locks Onto Salient Tokens",
      body: "Slide 2 exposed the trap of constant decay: decay quickly and you forget old cues, decay slowly and background noise swamps your memory. **Mamba** breaks that trap with a **Selective SSM** that turns discretization step $\\Delta_t$, input map $B_t$, and output map $C_t$ into learned functions of the current token $x_t$. Think of $\\Delta_t$ as a smart door latch on your memory.\n\nWhen a salient target pulse arrives, the model emits a large step $\\Delta_t$, turning the right-panel gate bar tall and blue so the fresh value writes straight into hidden state $h_t$. When noisy distractor tokens pass by, $\\Delta_t$ collapses close to zero (short gray bars), keeping $\\exp(-\\Delta_t A) \\approx 1$ so stored memory stays locked untouched. Compare the left panel now at selective strength `0.8`: the solid blue trace snaps cleanly onto the green dashed targets, cutting **Selective MSE** from `0.905` down to `0.113`. Next, we test an even harder fixed-memory puzzle: overwriting an old key-value fact when its value changes.",
      callout:
        "Predicting $\\Delta_t$, $B_t$, and $C_t$ from each token lets Mamba latch onto salient cues while freezing memory across distractors.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "DeltaNet Correction",
      title: "Erasing Stale Memories with the Delta Rule",
      body: "Slide 3 let a selective state ignore noise, yet real reasoning also requires **associative recall**: binding a key $k_t$ to a value $v_t$ inside a fixed matrix memory $S_t$ and cleanly updating that entry if the same key reappears with a new value. Returning to the **Complexity & Delta** view, inspect the right panel (\"DeltaNet vs Linear Recall\") at `6` association pairs.\n\nPure additive **linear attention** updates memory by summing outer products, $S_t = S_{t-1} + v_t k_t^\\top$. When a recurring key brings a new value, adding it on top of the stale entry leaves both blended together (**crosstalk**), pushing orange **Linear Attention MSE** up to `0.141`. **DeltaNet** resolves crosstalk using the error-correcting **delta rule**: $S_t = S_{t-1} + \\beta_t (v_t - S_{t-1} k_t) k_t^\\top$. Querying its own stale prediction $S_{t-1} k_t$ first lets it subtract the outdated value and write only the residual correction scaled by step $\\beta_t$, slashing green **DeltaNet MSE** to `0.014`. Next, Slide 5 reveals that this delta update is secretly online gradient descent.",
      callout:
        "Subtracting the stale prediction $S_{t-1} k_t$ before writing lets DeltaNet overwrite recurring keys without outer-product crosstalk.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-5",
      kicker: "Test-Time Training",
      title: "Hidden States as Fast-Weight Neural Networks",
      body: "Look closely at Slide 4's delta correction $(v_t - S_{t-1} k_t) k_t^\\top$: it equals one gradient-descent step minimizing the squared error $\\frac{1}{2}\\|W k_t - v_t\\|^2$. **Test-Time Training (TTT)** turns that bridge into a general architecture by replacing a passive vector or linear matrix state with a small nonlinear **fast-weight** neural network $W_t$. As tokens stream past at test time, the layer runs an inner-loop gradient step with **inner learning rate** $\\eta_{\\text{in}}$ on every token to compress context straight into $W_t$.\n\nWe now switch to the **Test-Time Training** view. On the left panel (\"TTT Inner-Loop Loss & Step Error\"), orange dashed **Pre-Update Loss** plunges to solid green **Post-Step Err** dots as $W_t$ adapts across token steps, with an inner learning-rate handle below. On the right panel (\"Recall Error vs Inner Learning Rate\"), the purple sweep maps recall MSE across learning rates `0.0` to `2.5` against a green dashed `0.025` target line; at `0.80` inside the stable basin, the green dot lands at `0.015`. Next, take the controls to test selectivity, crossover scaling, delta overwrites, and fast-weight optimization yourself.",
      callout:
        "TTT turns recurrent sequence compression into online inner-loop gradient descent over nonlinear fast weights.",
      presetPatch: { view: "ttt", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Enable Selective Gating to Reduce Retention Error",
      body: "In the **Selective SSM** view, the left panel compares green dashed target pulses against the fixed **LTI State** (orange, `MSE 0.685`) and the **Selective** Mamba trace (blue). Starting with zero selectivity, the blue trace barely reacts to salient pulses (`MSE 0.905`) because its discretization step $\\Delta_t$ stays flat regardless of token content.\n\nWatch the right panel's gate bars as you make the recurrence content-selective: tall blue bars should open wide whenever a salient cue arrives, while short gray bars lock memory shut across distractors. Strengthen input-dependent gating until the blue trace tracks the green pulses cleanly and Selective MSE falls well below the orange LTI baseline.",
      tryPrompt:
        "Strengthen input-dependent gating so blue gate bars open sharply on salient pulses and pull Selective MSE well below the orange LTI baseline.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 },
      visibleControls: ["view", "selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just broke the fixed-decay bottleneck of classical linear time-invariant state spaces. An immutable decay rate blurs sparse signals and clutter identically, whereas content-dependent gating widens discretization steps $\\Delta_t$ on salient tokens to latch new values and shrinks $\\Delta_t$ near zero on distractors so existing memory remains intact.",
      takeaway:
        "Content-selective discretization lets a fixed-size state latch onto sparse target pulses while ignoring intervening noise.",
      goal: {
        prompt:
          "Outperform the fixed LTI baseline with strong content-selective gating so sparse pulses latch cleanly and Selective MSE drops well below LTI MSE.",
        hint: "Raise Selective Strength toward the upper end of its range (`>= 0.8`) using the slider or bottom-left handle and watch blue gate spikes appear on salient steps.",
        check: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return sim.view === "selective" && sim.selectiveStrength >= 0.8 && res.selectiveRetentionErr < res.ltiRetentionErr;
        },
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `Strength = ${sim.selectiveStrength.toFixed(1)}, Sel MSE = ${res.selectiveRetentionErr.toFixed(3)} vs LTI = ${res.ltiRetentionErr.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Selective SSM Recurrence",
        formula: "h_t = \\exp(-\\Delta_t A) h_{t-1} + \\Delta_t B_t x_t",
        citations: ["gu2023mamba"]
      },
      microCheck: {
        question:
          "Why does a fixed Linear Time-Invariant (LTI) state-space model struggle when important information pulses appear sparsely amid long stretches of irrelevant tokens?",
        options: [
          "Because its hidden state dimension grows quadratically with sequence length.",
          "Because its transition matrix and step size are constant across time, forcing the same decay rate on both salient cues and irrelevant noise.",
          "Because LTI models cannot process sequences longer than 16 tokens.",
          "Because zero-order hold discretization erases all inputs before layer one."
        ],
        correctIndex: 1,
        hint: "Ask whether constant $\\bar{A}$ can simultaneously remember across long silence and jump instantly on a sudden cue.",
        explanation:
          "Fixed LTI parameters cannot inspect token content. Fast decay lets the state respond to new pulses but forgets them during noise, while slow decay blurs pulses into the background."
      }
    },
    {
      id: "step-2",
      title: "Scale State Dimension N to Shift the FLOP Crossover",
      body: "In the **Complexity & Delta** view, the left log-scale plot traces FLOPs across sequence lengths `512` to `32,768` for quadratic attention (red dashed) versus an SSM (blue solid) at model width $d = 512$. Starting with a tiny recurrent state (`N = 4`), the blue SSM line sits far beneath red attention because updating only 4 state channels per feature is ultra-cheap (`275M` FLOPs at length `512`), though a tiny state limits memory capacity.\n\nExpand the recurrent state capacity substantially to see the compute-versus-memory trade-off live. Watch the solid blue SSM line lift upward across every sequence length (`319M` FLOPs at `N = 32`), narrowing the short-context gap while still keeping its linear slope far below quadratic attention at long horizons (on this sampled grid at $d = 512$, attention already exceeds SSM at `512` tokens, so the crossover readout stays at `512`).",
      tryPrompt:
        "Expand the recurrent state capacity into a high-capacity regime and observe how higher per-token state work lifts the blue linear FLOP curve closer to quadratic attention.",
      presetPatch: { view: "complexity_delta", stateDimN: 4, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "FLOP Crossover",
          title: "Trading State Capacity for Crossover Length",
          body: "Step 1 showed how input-selective gating lets a compact state retain sparse cues amid clutter. Now we compare raw arithmetic cost as sequence length $L$ grows. Self-attention scores every query against every key in $\\mathcal{O}(L^2 d)$ FLOPs, whereas an SSM updates $N$ state channels per feature in $\\mathcal{O}(L N d)$ FLOPs.\n\nNotice the genuine architectural trade-off: enlarging **state dimension** $N$ gives the recurrent layer more memory capacity to store complex history, yet it raises the per-token linear slope and pushes the theoretical break-even length rightward. Next, inspect that shift on the log-FLOP chart.",
          callout:
            "Enlarging state dimension $N$ boosts recurrent memory capacity while lifting the linear $\\mathcal{O}(L N d)$ FLOP curve."
        }
      ],
      visibleControls: ["view", "stateDimN"],
      visibleLayers: ["complexity"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just observed the linear-vs-quadratic scaling trade-off governed by state width $N$. Because SSM compute scales as $\\mathcal{O}(L N d)$ rather than $\\mathcal{O}(L^2 d)$, widening $N$ shifts the blue curve vertically upward by a constant factor on a log plot without changing its linear slope, trading modest extra short-context FLOPs for richer long-range memory capacity.",
      takeaway:
        "State dimension $N$ sets the per-token linear cost of an SSM, trading short-context FLOPs for greater fixed-state memory capacity.",
      goal: {
        prompt:
          "Expand the recurrent state into the upper half of its capacity range to observe how per-token linear SSM FLOPs climb closer to quadratic attention.",
        hint: "Drag the bottom-left handle or increase State Dim N from `4` up to at least `32` and watch the solid blue SSM line shift upward.",
        check: (sim: LabL4Sim) => sim.view === "complexity_delta" && sim.stateDimN >= 32,
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `State Dim N = ${sim.stateDimN} (Crossover L = ${res.crossoverSeqLen})`;
        }
      },
      formalization: {
        label: "SSM vs Attention Complexity",
        formula: "\\text{FLOPs}_{\\text{SSM}} = \\mathcal{O}(L \\cdot d \\cdot N), \\quad \\text{FLOPs}_{\\text{Attn}} = \\mathcal{O}(L^2 \\cdot d)",
        citations: ["gu2023mamba", "vaswani2017attention"]
      },
      microCheck: {
        question:
          "If you double sequence length $L$ from `8,192` to `16,384` tokens while holding width $d$ and state dimension $N$ fixed, how do full attention FLOPs and SSM FLOPs each respond?",
        options: [
          "Attention FLOPs double (`2x`) while SSM FLOPs quadruple (`4x`).",
          "Both attention FLOPs and SSM FLOPs quadruple (`4x`).",
          "Attention FLOPs quadruple (`4x`) because of $\\mathcal{O}(L^2)$ scaling, while SSM FLOPs only double (`2x`) because of $\\mathcal{O}(L)$ scaling.",
          "Neither changes because both use a fixed-size state."
        ],
        correctIndex: 2,
        hint: "Substitute $2L$ into $L^2$ versus $L$.",
        explanation:
          "Doubling $L$ multiplies quadratic attention cost $(2L)^2 = 4L^2$ by `4x`, whereas linear recurrent state updates scale directly with token count $(2L)$ for only `2x` total work."
      }
    },
    {
      id: "step-3",
      title: "Trigger Repeated-Key Overwrites in DeltaNet",
      body: "Focus on the right panel in the **Complexity & Delta** view, which compares associative recall MSE for additive **Linear Attention** (orange bar) against error-correcting **DeltaNet** (green bar). With only `2` association pairs in the stream, keys never collide or repeat, so both methods keep tiny errors (`0.021` vs `0.018`).\n\nIncrease the associative recall workload until keys reappear later with updated values. Watch additive outer products pile conflicting values onto the same key directions, spiking the orange Linear Attention bar past `0.14` MSE while DeltaNet erases stale predictions and holds the green bar near `0.014`.",
      tryPrompt:
        "Increase the associative binding stream until repeated-key overwrites cause heavy crosstalk in orange linear attention while green DeltaNet stays sharply accurate.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 2, tttInnerLr: 0.35 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Associative Recall",
          title: "Why Additive Memory Breaks on Key Overwrites",
          body: "Step 2 established why linear recurrence beats attention on compute at long contexts. Yet storing an entire prompt inside a fixed-size matrix $S_t$ introduces a memory interference failure during **associative recall**. Suppose a document first binds key $k_1$ to value $v_1$, and later updates that exact same key $k_1$ to a new value $v_2$.\n\nPure additive linear attention simply sums both outer products ($S_t = S_{t-1} + v_t k_t^\\top$), leaving $v_1$ and $v_2$ superimposed along $k_1$ so retrieval returns a blurred mixture. **DeltaNet** prevents this crosstalk by reading its current prediction $S_{t-1} k_t$, subtracting the stale value, and writing only the clean residual error.",
          callout:
            "Querying and subtracting stale predictions before writing prevents outer-product crosstalk on recurring keys."
        }
      ],
      visibleControls: ["assocPairs", "view"],
      visibleLayers: ["delta"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just separated additive outer-product memory from error-correcting delta memory. Pure summation works cleanly only when keys remain orthogonal and never repeat. Once keys reappear with new values, the delta term $(v_t - S_{t-1} k_t) k_t^\\top$ projects out the stale component along $k_t$ before writing the fresh binding, keeping recall error an order of magnitude lower inside the exact same matrix size.",
      takeaway:
        "DeltaNet eliminates stale-key crosstalk inside fixed-size recurrent memory by subtracting current predictions before writing updates.",
      goal: {
        prompt:
          "Create a repeated-key overwrite workload where additive linear attention suffers heavy crosstalk while DeltaNet maintains low associative recall error.",
        hint: "Raise Assoc Pairs until recurring keys reappear with updated values (`>= 6` pairs) and compare the rising orange bar against the low green bar.",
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
        question:
          "Suppose unit-norm key $k$ was previously stored with value $v_{\\text{old}}$ inside matrix $S$, so $S k = v_{\\text{old}}$. With step $\\beta = 1$, what does DeltaNet's update $S_{\\text{new}} = S + (v_{\\text{new}} - S k) k^\\top$ return when queried with $k$?",
        options: [
          "It returns the sum $v_{\\text{old}} + v_{\\text{new}}$, doubling the magnitude.",
          "It returns exact $v_{\\text{new}}$, because $(S + (v_{\\text{new}} - S k) k^\\top) k = S k + v_{\\text{new}} - S k = v_{\\text{new}}$.",
          "It returns exact zero because the matrix is wiped clean.",
          "It returns $v_{\\text{old}}$ unchanged because $k^\\top k = 0$."
        ],
        correctIndex: 1,
        hint: "Multiply $S_{\\text{new}}$ on the right by $k$ and use $k^\\top k = 1$.",
        explanation:
          "Multiplying out $S_{\\text{new}} k = S k + (v_{\\text{new}} - S k)(k^\\top k) = S k + v_{\\text{new}} - S k = v_{\\text{new}}$ proves that the delta update cleanly overwrites the stale entry along direction $k$."
      }
    },
    {
      id: "step-4",
      title: "Adapt Fast Weights with Test-Time Training",
      body: "In the **Test-Time Training** view, the hidden state is a small nonlinear fast-weight network $\\tanh(W_t k_t)$ that learns online from each streaming token across `6` association pairs. Starting at zero inner learning rate, fast weights stay frozen: orange dashed **Pre-Update Loss** and green **Post-Step Err** overlap on the left panel, leaving recall MSE stuck at `0.055` above the green dashed `0.025` target line on the right.\n\nTune the inner-loop step size into the stable valley of the purple right-panel curve so green post-step error drops sharply below pre-update loss and recall MSE clears `0.025`. Watch out for the right side of the curve too: pushing the step size too high causes gradient overshoot and drives the red dot back upward.",
      tryPrompt:
        "Tune the inner-loop fast-weight optimizer into its stable convergence basin so TTT Recall MSE drops below the green dashed `0.025` target without overshooting.",
      presetPatch: { view: "ttt", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.0 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Test-Time Training",
          title: "Turning Sequence State Into an Inner-Loop Learner",
          body: "Step 3 showed how DeltaNet subtracts stale predictions via $(v_t - S_{t-1} k_t) k_t^\\top$. Notice the deeper connection: that exact expression is the negative gradient of the quadratic loss $\\frac{1}{2}\\|W k_t - v_t\\|^2$ with respect to matrix $W$. **Test-Time Training (TTT)** generalizes this insight by turning the hidden state into a small nonlinear fast-weight model, here $\\tanh(W_t k_t)$, trained by gradient descent as tokens arrive.\n\nEach token triggers an inner optimization step scaled by **inner learning rate** $\\eta_{\\text{in}}$. Just like ordinary neural training, zero step size freezes memory, a well-tuned step descends smoothly into a low-error basin, and an oversized step bounces past the minimum.",
          callout:
            "Viewing hidden state as online gradient descent reveals a classic sweet spot between frozen weights and step-size overshoot."
        }
      ],
      visibleControls: ["view", "tttInnerLr", "assocPairs"],
      visibleLayers: ["ttt"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just tuned an online fast-weight optimizer running inside a sequence layer's hidden state. At zero step size, the network cannot absorb incoming key-value bindings; inside the stable valley (`~0.6` to `1.2`), inner gradient descent rapidly compresses each pair into $W_t$ and drives recall MSE near `0.015`; beyond `2.0`, oversized updates overshoot the loss valley and destabilize recall.",
      takeaway:
        "Test-Time Training reframes recurrent hidden state updates as online fast-weight gradient descent governed by inner step-size stability.",
      goal: {
        prompt:
          "Locate the stable fast-weight convergence basin so TTT Recall MSE drops below the `0.025` target line without overshooting.",
        hint: "Raise Inner Learning Rate from `0.0` into the valley of the purple right-panel curve (around `0.6` to `1.2`), stopping before high rates push the dot back up.",
        check: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return sim.view === "ttt" && res.tttRecallErr < 0.025;
        },
        progressText: (sim: LabL4Sim) => {
          const res = evalSim(sim);
          return `Inner LR = ${sim.tttInnerLr.toFixed(2)}, Recall MSE = ${res.tttRecallErr.toFixed(4)}`;
        }
      },
      formalization: {
        label: "TTT Fast-Weight Inner Update",
        formula: "W_{t+1} = W_t - \\eta_{\\text{in}} \\nabla_W \\frac{1}{2} \\|\\tanh(W_t k_t) - v_t\\|^2",
        citations: ["sun2024ttt"]
      },
      microCheck: {
        question:
          "In a Test-Time Training (TTT) layer, why does pushing the inner learning rate $\\eta_{\\text{in}}$ too high degrade associative recall just like an unstable outer training run?",
        options: [
          "Because a high inner learning rate converts the layer back into a fixed LTI recurrence.",
          "Because oversized inner gradient steps overshoot the fast-weight loss minimum on each token, oscillating and corrupting stored bindings.",
          "Because inner learning rate multiplies sequence complexity from $\\mathcal{O}(L)$ to $\\mathcal{O}(L^2)$.",
          "Because high inner rates delete the input token embeddings permanently."
        ],
        correctIndex: 1,
        hint: "Remember how gradient descent behaves when the step size exceeds $2 / L_{\\text{smooth}}$ for a smooth loss.",
        explanation:
          "Because each token applies a gradient-descent step to fast weights $W_t$, pushing $\\eta_{\\text{in}}$ past the stability threshold causes updates to overshoot the minimum and bounce violently, increasing recall error."
      }
    },
    {
      id: "step-5",
      title: "Achieve Precision Selective Retention",
      body: "Return to the **Selective SSM** view starting from weak selectivity (`0.2`), where the blue trace captures only sluggish fragments of each green dashed pulse (`MSE 0.590` vs LTI `0.685`). Inspect the right panel: middling gate bars let intervening distractor tokens leak continuously into the stored state, eroding every captured pulse.\n\nPush the dynamic latch to precision gating where salient pulses open blue bars to maximum height while distractor tokens clamp gray bars nearly shut (`~0.02`). Confirm that the blue selective curve snaps cleanly onto the green target pulses and cuts Selective MSE below `0.10`.",
      tryPrompt:
        "Eliminate distractor bleed completely so blue salient gates open fully while gray distractor bars clamp near zero, driving Selective MSE below `0.10`.",
      presetPatch: { view: "selective", stateDimN: 32, selectiveStrength: 0.2, assocPairs: 6, tttInnerLr: 0.8 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Precision Gating",
          title: "Closing the Gap to Exact Pulse Retention",
          body: "Across Steps 1 through 4, we traced subquadratic sequence modeling from constant-decay LTI filters through selective Mamba gates, error-correcting DeltaNet overwrites, and nonlinear TTT fast weights. Every architecture tackles the same core challenge: compressing arbitrarily long context into fixed-size memory without blurring sparse facts or letting keys collide.\n\nTo close the lab, return to the **Selective SSM** view and push scalar pulse gating to its sharp precision limit. Watching middling leaky gates sharpen into near-binary latches completes the picture of how subquadratic layers preserve crisp signals across noisy horizons.",
          callout:
            "Sharp near-binary gating clamps distractor steps near zero so stored cues survive long noisy stretches cleanly."
        }
      ],
      visibleControls: ["view", "selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just drove continuous selective discretization into its sharp near-binary latch regime. Large $\\Delta_t$ writes on salient pulses overwrite the hidden state almost instantaneously, while vanishingly small $\\Delta_t$ during distractors holds $\\exp(-\\Delta_t A)$ near unity so intervening noise leaves stored memory virtually untouched, pulling MSE to `0.028`.",
      takeaway:
        "Near-binary input selectivity turns a continuous state-space recurrence into a precision memory latch resilient to long stretches of noise.",
      goal: {
        prompt:
          "Achieve precision latch retention where distractor bleed vanishes and Selective MSE drops below `0.10`.",
        hint: "Push Selective Strength all the way to its maximum (`1.0`) so gray distractor gate bars collapse near zero while salient pulses open fully.",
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
        question:
          "At maximum selectivity during a long stream of irrelevant distractor tokens, what happens to $\\Delta_t$ and the discrete decay factor $\\bar{A}_t = \\exp(-\\Delta_t A)$?",
        options: [
          "$\\Delta_t$ grows very large so $\\bar{A}_t \\to 0$, wiping past memory clean on every noise token.",
          "$\\Delta_t$ shrinks near zero so $\\bar{A}_t \\to 1$, preserving the previously latched target value untouched.",
          "$\\Delta_t$ turns negative so the hidden state grows exponentially without bound.",
          "The layer switches automatically to quadratic softmax attention."
        ],
        correctIndex: 1,
        hint: "Evaluate $\\exp(-\\Delta_t A)$ as $\\Delta_t \\to 0^+$.",
        explanation:
          "As $\\Delta_t \\to 0^+$ on distractors, $\\bar{A}_t = \\exp(-\\Delta_t A) \\to 1$ and $\\bar{B}_t x_t \\to 0$, so $h_t \\approx h_{t-1}$ holds the previously stored cue intact."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Quadratic vs Linear Scaling",
      kicker: "Complexity",
      question:
        "Why does standard Transformer self-attention scale quadratically $\\mathcal{O}(L^2 d)$ in compute with sequence length $L$, whereas SSMs scale linearly $\\mathcal{O}(L N d)$?",
      options: [
        "Because Transformer embedding dimensions double at every decoder layer.",
        "Because attention scores every query against all past keys (`L x L` interactions), whereas an SSM updates a fixed $N$-dimensional state per token.",
        "Because zero-order hold discretization requires inverting an $L \\times L$ matrix.",
        "Because feed-forward SwiGLU blocks multiply every pair of tokens together."
      ],
      correctIndex: 1,
      hint: "Compare the size of the pairwise query-key score matrix against a fixed-size recurrent state update.",
      explanation:
        "Self-attention compares all $L$ queries against all $L$ keys ($\\mathcal{O}(L^2)$ pairs) and stores a growing KV cache, while an SSM performs constant $\\mathcal{O}(N d)$ work per token to update a fixed-size state."
    },
    {
      id: "quiz-2",
      title: "State-Space Discretization",
      kicker: "SSM Recurrence",
      question:
        "How does a state-space model convert a continuous linear ODE $\\dot{h} = A h + B x$ into discrete token-by-token updates $h_t = \\bar{A} h_{t-1} + \\bar{B} x_t$?",
      options: [
        "By setting step size $\\Delta$ to zero so $h_t$ never moves.",
        "By expanding the ODE into a full $L \\times L$ softmax attention table.",
        "By running outer-loop AdamW backpropagation on every token during inference.",
        "By applying zero-order hold (ZOH) discretization over step size $\\Delta$ to compute matrix exponentials $\\bar{A}$ and $\\bar{B}$."
      ],
      correctIndex: 3,
      hint: "Recall the discretization rule that holds each input token constant across one interval $\\Delta$.",
      explanation:
        "Zero-order hold discretization integrates $\\dot{h} = A h + B x$ assuming constant input over interval $\\Delta$, yielding $\\bar{A} = \\exp(\\Delta A)$ and $\\bar{B} = (\\Delta A)^{-1}(\\exp(\\Delta A) - I)\\Delta B$."
    },
    {
      id: "quiz-3",
      title: "Mamba Selectivity",
      kicker: "Gating",
      question:
        "What key limitation of classical Linear Time-Invariant (LTI) SSMs does Mamba overcome by making $\\Delta_t, B_t, C_t$ functions of the current token $x_t$?",
      options: [
        "Inability to selectively latch onto sparse salient tokens and ignore intervening distractors based on content.",
        "Inability to run on sequences longer than `512` tokens.",
        "Quadratic $\\mathcal{O}(L^2)$ KV-cache memory growth during decoding.",
        "Inability to use linear projections before activation functions."
      ],
      correctIndex: 0,
      hint: "Compare a constant time-invariant decay rate against an input-controlled gate.",
      explanation:
        "Time-invariant recurrences apply the exact same decay to cues and noise alike. Making $\\Delta_t, B_t, C_t$ depend on $x_t$ lets Mamba open writes on salient tokens and freeze state across distractors."
    },
    {
      id: "quiz-4",
      title: "DeltaNet Error Correction",
      kicker: "Delta Rule",
      question:
        "Why does DeltaNet dramatically outperform pure additive linear attention ($S_t = S_{t-1} + v_t k_t^\\top$) when a long sequence reassigns new values to recurring keys?",
      options: [
        "Because DeltaNet discards all recurrent matrices and falls back to full softmax attention.",
        "Because DeltaNet drops every second token so keys never repeat.",
        "Because DeltaNet first queries its current prediction $S_{t-1} k_t$ and subtracts it before writing the new value, erasing stale crosstalk.",
        "Because DeltaNet freezes its memory matrix after the first two association pairs."
      ],
      correctIndex: 2,
      hint: "Inspect what the residual term $(v_t - S_{t-1} k_t)$ does along key direction $k_t$.",
      explanation:
        "Additive linear attention piles stale and fresh values onto the same key direction. DeltaNet's residual $(v_t - S_{t-1} k_t) k_t^\\top$ projects out the obsolete entry before storing the updated value."
    },
    {
      id: "quiz-5",
      title: "Test-Time Training Fast Weights",
      kicker: "2026 Frontier",
      question:
        "How does a Test-Time Training (TTT) layer unify recurrent sequence compression with online machine learning?",
      options: [
        "It freezes all hidden states and stores raw key-value tensors indefinitely in HBM.",
        "It treats the recurrent hidden state itself as a small fast-weight model updated by inner-loop gradient descent on every incoming token.",
        "It trains a separate Transformer from scratch on the full pre-training dataset for each query.",
        "It replaces all matrix multiplies with static lookup tables indexed by token ID."
      ],
      correctIndex: 1,
      hint: "Recall what the inner learning rate $\\eta_{\\text{in}}$ controls in the TTT update equation.",
      explanation:
        "TTT makes the hidden state a parametric fast-weight network $W_t$ updated via inner-loop gradient descent on a self-supervised reconstruction loss at every token step."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Quadratic Attention vs Linear Recurrent Compute and Memory",
      category: "systems",
      markdown:
        "Full causal self-attention incurs $\\mathcal{O}(L^2 d)$ prefill FLOPs and requires storing a KV cache of size $\\mathcal{O}(L d)$ per layer during autoregressive decoding [@vaswani2017attention; @dao2022flashattn]. State-Space Models (SSMs) and linear RNNs compress the entire prefix into a fixed-size state of dimension $N$ per channel (or $d_k \\times d_v$ matrix state), achieving $\\mathcal{O}(L N d)$ prefill FLOPs and $\\mathcal{O}(1)$ per-token decode memory independent of context length $L$ [@gu2023mamba]. The trade-off is finite state capacity: an SSM cannot perform lossless verbatim copying of arbitrary long strings once information exceeds its state bits.",
      formula: "\\mathrm{Mem}_{\\text{Attn}}(L) = \\mathcal{O}(L d), \\quad \\mathrm{Mem}_{\\text{SSM}}(L) = \\mathcal{O}(N d) = \\mathcal{O}(1) \\text{ in } L",
      citations: ["vaswani2017attention", "dao2022flashattn", "gu2023mamba"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Continuous Linear State Spaces and Zero-Order Hold (ZOH)",
      category: "theory",
      markdown:
        "Linear state-space models descend directly from classical control and Kalman filtering [@kalman1960filter]: a continuous state $h(t) \\in \\mathbb{R}^N$ obeys $\\dot{h}(t) = A h(t) + B x(t)$ with readout $y(t) = C h(t)$. Assuming $x(t)$ stays piecewise constant over step $\\Delta$ (zero-order hold) yields exact discrete matrices $\\bar{A} = \\exp(\\Delta A)$ and $\\bar{B} = (\\Delta A)^{-1}(\\exp(\\Delta A) - I)\\Delta B$ [@gu2023mamba]. Because LTI matrices are constant over time, training can equivalently run as a fast global FFT convolution $y = x * K$, yet time-invariance makes content-based filtering impossible.",
      formula: "\\bar{A} = \\exp(\\Delta A), \\quad \\bar{B} = (\\Delta A)^{-1}\\bigl(\\exp(\\Delta A) - I\\bigr)\\Delta B",
      citations: ["kalman1960filter", "gu2023mamba"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Mamba Selective Scans and Hardware-Aware SRAM Fusion",
      category: "architecture",
      markdown:
        "Making $\\Delta_t, B_t, C_t$ functions of token $x_t$ breaks global FFT convolution because the transition kernel changes at every step [@gu2023mamba]. Gu and Dao (2023) recovered fast parallel training by expressing the linear recurrence as an associative prefix scan (Blelloch scan in $\\mathcal{O}(\\log L)$ parallel depth) and fusing discretization, scan, and output projection inside GPU on-chip SRAM so the expanded $N$-dimensional state never materializes in slow HBM, echoing FlashAttention's IO-aware design [@dao2022flashattn].",
      formula: "\\Delta_t = \\mathrm{softplus}(s_\\Delta(x_t)), \\quad B_t = s_B(x_t), \\quad C_t = s_C(x_t), \\quad h_t = \\bar{A}_t h_{t-1} + \\bar{B}_t x_t",
      citations: ["gu2023mamba", "dao2022flashattn"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "DeltaNet Householder Transitions and Chunkwise Parallelism",
      category: "theory",
      markdown:
        "Rewriting the delta rule as $S_t = S_{t-1}(I - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top$ reveals a generalized Householder transition matrix $(I - \\beta_t k_t k_t^\\top)$ that erases prior memory strictly along key direction $k_t$ while preserving orthogonal keys untouched [@yang2024deltanet]. Yang et al. (2024) used the WY representation of products of Householder matrices to formulate a **chunkwise parallel** algorithm, executing dense tensor-core matrix multiplies inside chunks of size `64` while passing recurrent states across chunks in linear time.",
      formula: "S_t = S_{t-1}\\!\\left(I - \\beta_t k_t k_t^\\top\\right) + \\beta_t v_t k_t^\\top, \\quad \\|k_t\\|_2 = 1",
      citations: ["yang2024deltanet"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Test-Time Training (TTT-Linear and TTT-MLP) Dual Form",
      category: "architecture",
      markdown:
        "Sun et al. (2025) proved that linear attention and DeltaNet are special cases of **TTT-Linear** where the inner model is a linear map $f(k; W) = W k$ trained on self-supervised reconstruction loss $\\ell(W; x_t) = \\frac{1}{2}\\|f(\\theta_K x_t; W) - \\theta_V x_t\\|^2$ [@sun2024ttt]. Replacing the linear map with a 2-layer MLP (**TTT-MLP**) dramatically expands associative capacity per byte of hidden state, while mini-batch inner updates (computing gradients in parallel across chunks of tokens) keep GPU tensor cores highly utilized during training.",
      formula: "W_t = W_{t-1} - \\eta_{\\text{in}} \\nabla_W \\ell(W_{t-1}; x_t), \\quad z_t = f(\\theta_Q x_t; W_t)",
      citations: ["sun2024ttt", "yang2024deltanet"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Relationship Between Selective SSM Gating and Classical RNN Gates",
      category: "theory",
      markdown:
        "When $A = -1$ and $B_t = 1$ in a scalar selective SSM, ZOH discretization yields $\\bar{A}_t = e^{-\\Delta_t}$ and $\\bar{B}_t = 1 - e^{-\\Delta_t}$, giving $h_t = (1 - g_t) h_{t-1} + g_t x_t$ with input gate $g_t = 1 - e^{-\\Delta_t} \\in (0, 1)$ [@gu2023mamba]. Selective discretization therefore generalizes classic GRU/LSTM gating into continuous-time dynamics with diagonal multi-scale decay eigenvalues $A_i < 0$, allowing different channels to retain cues over short, medium, and very long horizons simultaneously.",
      formula: "g_t = 1 - \\exp(-\\Delta_t) \\implies h_t = (1 - g_t) h_{t-1} + g_t x_t \\quad (A = -1)",
      citations: ["gu2023mamba"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Hybrid Attention-SSM Backbones for Best-of-Both Scaling",
      category: "architecture",
      markdown:
        "Because SSMs excel at linear-time compression while softmax attention excels at exact zero-compression retrieval (such as needle-in-a-haystack verbatim copying), modern frontier long-context models frequently build **hybrid architectures** (interleaving roughly `3` to `7` Mamba or DeltaNet layers per `1` full GQA attention layer) [@gu2023mamba; @yang2024deltanet]. Hybrid stacks slash total KV-cache memory by `4x` to `8x` on top of GQA while recovering exact multi-hop retrieval across hundreds of thousands of tokens.",
      formula: "\\text{Hybrid Layer Ratio} \\approx 7\\text{ SSM/DeltaNet} : 1\\text{ Full GQA Attention}",
      citations: ["gu2023mamba", "yang2024deltanet", "vaswani2017attention"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "State Expansion Tradeoffs: Mamba-1 vs Mamba-2 (SSD) Tensor Cores",
      category: "systems",
      markdown:
        "Increasing state dimension $N$ (from `16` to `64` or `128`) expands memory capacity linearly in $N$, yet elementwise scans in Mamba-1 cannot use matrix-multiply tensor cores directly [@gu2023mamba]. Structured State Space Duality (Mamba-2) constrained $A_t$ to scalar-times-identity per head so chunked SSM computation turns into dense tensor-core GEMMs equivalent to masked linear attention, enabling `N = 64..256` with high GPU MFU while preserving $\\mathcal{O}(L)$ scaling.",
      formula: "Y_{\\text{chunk}} = (L_{\\text{mask}} \\odot C B^\\top) X + C_{\\text{decay}} H_{\\text{prev}}",
      citations: ["gu2023mamba", "dao2022flashattn"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Key Orthogonality, Capacity Bounds, and Superposition in Linear Memory",
      category: "theory",
      markdown:
        "A linear associative matrix $S \\in \\mathbb{R}^{d_v \\times d_k}$ has at most $d_k$ orthogonal key directions; storing $K > d_k$ distinct bindings forces non-orthogonal keys to interfere via nonzero inner products $k_i^\\top k_j \\neq 0$ [@yang2024deltanet]. Even when $K \\le d_k$, additive updates $S_t = S_{t-1} + v_t k_t^\\top$ fail immediately whenever the same key repeats with a new value because $k_i^\\top k_i = 1$ adds full old-value error. DeltaNet cancels self-overlap exactly and reduces off-diagonal crosstalk when paired with $\\ell_2$-normalized keys.",
      formula: "S_{\\text{lin}} k_i = v_i^{\\text{old}} + v_i^{\\text{new}} + \\sum_{j \\neq i} v_j (k_j^\\top k_i)",
      citations: ["yang2024deltanet"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Gated DeltaNet: Combining Decay Forgetting with Selective Overwrite",
      category: "architecture",
      markdown:
        "Pure DeltaNet ($\\alpha_t = 1$) overwrites one key direction $k_t$ at a time cleanly, yet cannot quickly clear the entire memory matrix when a document switches topics abruptly. Adding a Mamba-style scalar decay gate $\\alpha_t \\in (0, 1)$ gives **Gated DeltaNet**, $S_t = S_{t-1}(\\alpha_t I - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top$, uniting rapid global forgetting (when $\\alpha_t$ drops) with surgical single-key overwrites (via $\\beta_t$) inside one chunkwise-parallel kernel [@yang2024deltanet; @gu2023mamba].",
      formula: "S_t = S_{t-1}\\!\\left(\\alpha_t I - \\beta_t k_t k_t^\\top\\right) + \\beta_t v_t k_t^\\top",
      citations: ["yang2024deltanet", "gu2023mamba"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Fast Weights, Meta-Learning, and Bi-Level Optimization in TTT",
      category: "theory",
      markdown:
        "Training a TTT model is a classic bi-level (meta-learning) problem [@sun2024ttt]. In the **inner loop** (at both training and test time), fast weights $W_t$ adapt online to each sequence by minimizing self-supervised reconstruction loss with step $\\eta_{\\text{in}}$. In the **outer loop** (during pre-training), backpropagation differentiates through the entire inner gradient trajectory to optimize the initial fast weights $W_0$, projections $\\theta_K, \\theta_V, \\theta_Q$, and learned token-wise inner learning-rate schedule $\\eta_{\\text{in}}(x_t)$.",
      formula: "\\min_{\\theta, W_0} \\; \\mathbb{E}_{x_{1:L}}\\left[\\sum_{t=1}^{L} \\mathcal{L}_{\\text{LM}}\\bigl(f(\\theta_Q x_t; W_t(\\theta, W_0))\\bigr)\\right]",
      citations: ["sun2024ttt"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Step-Size Stability Condition for Nonlinear Fast-Weight Updates",
      category: "theory",
      markdown:
        "For squared loss $\\ell(W) = \\frac{1}{2}\\|\\tanh(W k_t) - v_t\\|^2$, gradient descent with step size $\\eta_{\\text{in}}$ contracts error only while $\\eta_{\\text{in}} < 2 / L_{\\text{lip}}$, where the local smoothness constant $L_{\\text{lip}}$ depends on $\\|k_t\\|_2^2$ and the squared slope $\\mathrm{sech}^4(W k_t) \\le 1$ [@sun2024ttt]. When keys are unit-normalized, the stable basin peaks near $\\eta_{\\text{in}} \\approx 0.8..1.2$, whereas $\\eta_{\\text{in}} > 2.0$ violates the contraction bound and causes oscillating overshoot. Production TTT layers normalize keys and predict bounded token-wise $\\eta_{\\text{in}}(x_t)$ via a sigmoid gate.",
      formula: "\\nabla_W \\ell(W) = \\Bigl((\\tanh(W k_t) - v_t) \\odot \\mathrm{sech}^2(W k_t)\\Bigr) k_t^\\top, \\quad 0 < \\eta_{\\text{in}} < \\frac{2}{L_{\\text{lip}}}",
      citations: ["sun2024ttt"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "State-Space Eigenvalue Initialization (HiPPO and Diagonal Real Decay)",
      category: "theory",
      markdown:
        "Continuous SSM stability requires every eigenvalue of $A$ to have strictly negative real part ($\\mathrm{Re}(\\lambda_i(A)) < 0$) so $\\exp(\\Delta_t A)$ decays rather than explodes over long sequences [@gu2023mamba]. Early S4 models derived structured HiPPO matrices to project history onto orthogonal Legendre polynomials; Mamba simplified $A$ to a strictly negative diagonal parameterized as $A = -\\exp(A_{\\log})$, guaranteeing bounded exponential decay across every channel while enabling fast elementwise selective scans.",
      formula: "A = -\\exp(A_{\\log}) < 0 \\implies 0 < \\bar{A}_t = \\exp(\\Delta_t A) < 1 \\;\\forall \\Delta_t > 0",
      citations: ["gu2023mamba", "kalman1960filter"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Numerical Conditioning Near Zero-Step Latches in BF16",
      category: "systems",
      markdown:
        "At extreme selectivity where distractor step size $\\Delta_t \\approx 0.02$ and salient step size $\\Delta_t \\approx 2.0$, computing $\\exp(-\\Delta_t A)$ in low-precision BF16 risks rounding small decay updates to exact `1.0` or causing cancellation in the ZOH factor $(\\exp(\\Delta_t A) - 1)/(\\Delta_t A)$ [@gu2023mamba]. High-performance Mamba kernels therefore keep recurrent hidden states $h_t$ and discretization parameters $A, \\Delta_t$ in FP32 registers inside SRAM, casting back to BF16 only after projecting $C_t h_t$ to the output.",
      formula: "\\bar{B}_t \\approx \\Delta_t B_t \\;(\\text{Euler/ZOH limit as } \\Delta_t \\to 0), \\quad h_t \\in \\mathrm{FP32}",
      citations: ["gu2023mamba"]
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
        const barH = gateVal <= 1e-6 ? 0 : Math.max(2, gatePlotH * clamp(gateVal / 2.5, 0, 1.0));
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
      const plotPadL = isCompact ? 26 : 32;
      const topLegendY = left.y + (isCompact ? 11 : 15);
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Attn O(L^2)", left.x + plotPadL, topLegendY);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`SSM O(L, N=${sim.stateDimN})`, left.x + plotPadL + 76, topLegendY);

      const handleZoneH = trackGeom.sideMounted ? 4 : isCompact ? 42 : 46;
      const plotX = left.x + plotPadL;
      const plotY = left.y + (isCompact ? 16 : 22);
      const plotRight = trackGeom.sideMounted ? trackGeom.trackX - 16 : left.x + left.w - padX;
      const plotW = Math.max(60, plotRight - plotX);
      const plotH = Math.max(36, left.h - (plotY - left.y) - handleZoneH - 4);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const logMin = 3.0;
      const logMax = 9.6;
      const logSpan = logMax - logMin;

      const getPy = (val: number) => {
        const lVal = clamp(Math.log10(Math.max(1, val)), logMin, logMax);
        const norm = (lVal - logMin) / logSpan;
        return plotY + plotH - 4 - norm * Math.max(10, plotH - 8);
      };

      const yTickDefs = plotH >= 46
        ? [
            { exp: 3, label: "10³" },
            { exp: 6, label: "10⁶" },
            { exp: 9, label: "10⁹" }
          ]
        : [
            { exp: 3, label: "10³" },
            { exp: 9, label: "10⁹" }
          ];
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tk of yTickDefs) {
        const ty = getPy(Math.pow(10, tk.exp));
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(plotX, ty);
        ctx.lineTo(plotX + plotW, ty);
        ctx.stroke();
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(tk.label, plotX - 4, ty);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const lens = res.seqLens;
      const numPts = lens.length;
      const dx = plotW / Math.max(1, numPts - 1);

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
      const linW = res.linearRecallMse <= 1e-6 ? 0 : Math.max(2, barTrackW * clamp(res.linearRecallMse / maxMse, 0, 1.0));
      const dnW = res.deltaNetRecallMse <= 1e-6 ? 0 : Math.max(2, barTrackW * clamp(res.deltaNetRecallMse / maxMse, 0, 1.0));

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
      const plotPadL = isCompact ? 24 : 28;
      const topLegendY = left.y + (isCompact ? 11 : 15);
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Pre-Update Loss", left.x + plotPadL, topLegendY);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Post-Step Err", left.x + plotPadL + (isCompact ? 88 : 102), topLegendY);

      const handleZoneH = trackGeom.sideMounted ? 4 : isCompact ? 42 : 46;
      const plotX = left.x + plotPadL;
      const plotY = left.y + (isCompact ? 16 : 22);
      const plotRight = trackGeom.sideMounted ? trackGeom.trackX - 16 : left.x + left.w - padX;
      const plotW = Math.max(60, plotRight - plotX);
      const plotH = Math.max(36, left.h - (plotY - left.y) - handleZoneH - 4);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const nSteps = Math.max(1, res.tttLossTrace.length);
      const maxLoss = 1.0;
      const stepDx = plotW / Math.max(1, nSteps - 1);
      const mapY = (v: number) => plotY + plotH - 5 - clamp(v / maxLoss, 0, 1) * Math.max(10, plotH - 12);

      ctx.font = "8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const lossTicks = plotH >= 46 ? [0, 0.5, 1.0] : [0, 1.0];
      for (const lv of lossTicks) {
        const ty = mapY(lv);
        ctx.fillText(lv.toFixed(1), plotX - 4, ty);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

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
      const rx = right.x + (rCompact ? 28 : 34);
      const rw = Math.max(60, right.w - (rCompact ? 36 : 48));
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

      const maxCurveErr = 0.45;
      const headerY = right.y + (rCompact ? 11 : 15);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 9px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText(
        `TTT Recall MSE: ${res.tttRecallErr.toFixed(4)} (Lin: ${res.linearRecallMse.toFixed(3)})`,
        right.x + (rCompact ? 8 : 14),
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

      const mapCurveY = (v: number) => cPlotY + cPlotH - 5 - clamp(v / maxCurveErr, 0, 1) * Math.max(8, cPlotH - 12);

      ctx.font = "8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const errTicks = cPlotH >= 44 ? [0, 0.2, 0.45] : [0, 0.45];
      for (const ev of errTicks) {
        const ty = mapCurveY(ev);
        ctx.fillText(ev === 0.45 ? "0.45" : ev.toFixed(1), rx - 4, ty);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      ctx.save();
      ctx.beginPath();
      ctx.rect(rx, cPlotY, rw, cPlotH);
      ctx.clip();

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
