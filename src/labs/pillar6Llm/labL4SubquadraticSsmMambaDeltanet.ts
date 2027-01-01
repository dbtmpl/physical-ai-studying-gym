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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Mamba, SSM & DeltaNet",
      body: "Reading a long codebase, a whole book, or hours of robot telemetry pushes standard Transformers against a steep cost wall. In this lab, you will explore the subquadratic architectures built to break that wall: fixed-size state-space models, Mamba's selective memory gates, DeltaNet's error-correcting overwrites, and Test-Time Training fast weights.",
      callout: "Explore subquadratic recurrent architectures, input-selective SSM gating, error-correcting DeltaNet rules, and test-time training fast weights.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "The Sequence Memory Wall",
      title: "Escaping the Quadratic Key-Value Cache",
      body: "Picture taking notes on a thousand-page novel. A standard Transformer from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) photocopies every earlier page onto your desk and re-reads the entire stack for every new word. Scoring every query against every past key across sequence length $L$ and width $d$ drives compute up quadratically as $\\mathcal{O}(L^2 d)$, while its **key-value (KV) cache** grows linearly with length. **State-Space Models (SSMs)** take a leaner route: they compress past context into one fixed-size notebook of **state dimension** $N$, cutting compute to linear $\\mathcal{O}(L N d)$ with constant inference memory.\n\nOn the left panel (\"FLOPs: Attention vs SSM\"), the log vertical axis (`10³` to `10⁹` FLOPs) compares red dashed quadratic attention against solid blue linear SSM cost across sequence length, with a state-dimension handle below. Quick gut check: doubling $L$ quadruples attention FLOPs (`4x`), but only doubles SSM FLOPs (`2x`). On the right (\"DeltaNet vs Linear Recall\"), bars preview associative recall error (mean squared error, **MSE**, lower is better) for orange linear attention versus green DeltaNet. Next, we test whether a fixed-size state can actually hold onto rare clues buried inside noise.",
      callout:
        "Replacing a growing KV cache with a fixed-size recurrent state of dimension $N$ cuts sequence compute from $\\mathcal{O}(L^2 d)$ to linear $\\mathcal{O}(L N d)$.",
      presetPatch: { view: "complexity_delta", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-2",
      kicker: "State-Space Models",
      title: "Fixed Decay Forgets Sparse Signals",
      body: "Slide 1 showed that fixed-size states run in fast linear time, yet squeezing a long document into finite memory creates a retention dilemma. We now switch to the **Selective SSM** view. A classic **Linear Time-Invariant (LTI)** state-space model updates a hidden memory vector $h$ from input $x$ via a continuous differential equation $\\dot{h} = A h + B x$ with fixed matrices $A$ and $B$. Holding each token constant across one fixed step $\\Delta$ (**zero-order hold**, ZOH) yields a constant-decay recurrence: $h_t = \\bar{A} h_{t-1} + \\bar{B} x_t$.\n\nLook at the left panel (\"Selective State-Space Traces\"): green dashed **Target** pulses mark rare clues to remember, solid orange tracks the fixed **LTI State**, and solid blue tracks the **Selective** trace, with a selectivity handle below. On the right, vertical gate bars show write step $\\Delta_t$ over time above MSE readouts.\n\nWhy does the orange LTI trace struggle here? Because its decay is fixed forever, it cannot tell a rare clue apart from random clutter. Decay fast and you forget old clues; decay slowly and background noise blurs fresh clues. That trap leaves **LTI MSE** stuck at `0.685`, and at zero selectivity the blue trace lags even harder (`0.905`). Slide 3 shows how content-aware gating breaks this dilemma.",
      callout:
        "Fixed-decay LTI recurrences run in linear time but cannot distinguish sparse target cues from intervening background noise.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-3",
      kicker: "Mamba Selectivity",
      title: "Input-Dependent Gating Locks Onto Salient Tokens",
      body: "Slide 2 exposed the fixed-decay trap: one constant fade rate cannot simultaneously write fast on rare clues and hold steady across long stretches of noise. How do you fix a door that swings open equally for friends and junk mail? Put a content-aware latch on it. **Mamba** builds that latch into a **Selective SSM**, predicting the step size $\\Delta_t$, input map $B_t$, and output map $C_t$ directly from the current token $x_t$.\n\nPacking that into one recurrence gives $h_t = \\exp(-\\Delta_t A) h_{t-1} + \\Delta_t B_t x_t$. Do a quick limiting-case gut check on $\\Delta_t$. When a salient target pulse arrives, the model predicts a large $\\Delta_t$ (tall blue bar on the right), opening the door so fresh signal writes straight into $h_t$. When noisy distractors pass by, $\\Delta_t \\to 0$ (short gray bars), so $\\exp(-\\Delta_t A) \\to 1$ and $\\Delta_t B_t x_t \\to 0$, locking old memory untouched.\n\nCompare the left panel now at selective strength `0.8`: the solid blue trace snaps cleanly onto the green dashed pulses, slashing **Selective MSE** from `0.905` down to `0.113`. Next, we test an even tougher fixed-memory puzzle: overwriting an old key-value fact when its value changes.",
      callout:
        "Predicting $\\Delta_t$, $B_t$, and $C_t$ from each token lets Mamba latch onto salient cues while freezing memory across distractors.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "DeltaNet Correction",
      title: "Erasing Stale Memories with the Delta Rule",
      body: "Slide 3 let a selective state ignore noise, yet real reasoning also needs **associative recall**: binding a key $k_t$ to a value $v_t$ inside a fixed matrix memory $S_t$, then updating that entry cleanly if the same key returns with a new value. Returning to the **Complexity & Delta** view, inspect the right panel (\"DeltaNet vs Linear Recall\") at `6` association pairs.\n\nTry the naive approach first: pure additive **linear attention** simply adds each new outer product on top of the old matrix, $S_t = S_{t-1} + v_t k_t^\\top$. If key $k$ previously stored $v_{\\text{old}}$ and later gets updated to $v_{\\text{new}}$, adding both leaves them blended together (**crosstalk**). That interference drives orange **Linear Attention MSE** up to `0.141`.\n\nHow do you write over a sticky note cleanly? Erase what is already written before writing the new value. **DeltaNet** queries its own stale prediction $S_{t-1} k_t$, subtracts it from $v_t$, and writes only the residual error scaled by step $\\beta_t$: $S_t = S_{t-1} + \\beta_t (v_t - S_{t-1} k_t) k_t^\\top$ (the **delta rule**). Gut check: for a unit-norm key ($k_t^\\top k_t = 1$) at $\\beta_t = 1$, querying $S_t k_t$ cancels $S_{t-1} k_t$ and returns exact $v_t$, slashing green **DeltaNet MSE** to `0.014`. Next, Slide 5 reveals that this delta rule is secretly online gradient descent.",
      callout:
        "Subtracting the stale prediction $S_{t-1} k_t$ before writing lets DeltaNet overwrite recurring keys without outer-product crosstalk.",
      presetPatch: { view: "complexity_delta", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 }
    },
    {
      id: "intro-5",
      kicker: "Test-Time Training",
      title: "Hidden States as Fast-Weight Neural Networks",
      body: "Look closely at Slide 4's delta correction $(v_t - S_{t-1} k_t) k_t^\\top$: it is literally one gradient-descent step shrinking squared error $\\frac{1}{2}\\|W k_t - v_t\\|^2$. That sparks a wild idea: why stop at a linear matrix memory? **Test-Time Training (TTT)** replaces the passive hidden state with a tiny nonlinear **fast-weight** neural network $W_t$ that trains itself online as tokens stream past.\n\nOn every token, the layer runs one inner gradient step: $W_{t+1} = W_t - \\eta_{\\text{in}} \\nabla_W \\frac{1}{2}\\|\\tanh(W_t k_t) - v_t\\|^2$, governed by an **inner learning rate** $\\eta_{\\text{in}}$. Gut check: at $\\eta_{\\text{in}} = 0$ the fast weights stay frozen; at a well-tuned rate they descend smoothly into a low-error basin; if $\\eta_{\\text{in}}$ is too huge they overshoot and bounce.\n\nWe now switch to the **Test-Time Training** view. On the left (\"TTT Inner-Loop Loss & Step Error\"), orange dashed **Pre-Update Loss** drops to solid green **Post-Step Err** dots as $W_t$ adapts across tokens, with an inner learning-rate handle below. On the right (\"Recall Error vs Inner Learning Rate\"), the purple curve sweeps recall MSE from `0.0` to `2.5` against a green dashed `0.025` target line; at `0.80`, the green dot sits comfortably at `0.015`. Next, take the controls to test selectivity, scaling, delta overwrites, and fast-weight optimization yourself.",
      callout:
        "TTT turns recurrent sequence compression into online inner-loop gradient descent over nonlinear fast weights.",
      presetPatch: { view: "ttt", stateDimN: 32, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Enable Selective Gating to Reduce Retention Error",
      body: "In the **Selective SSM** view, the left panel compares green dashed target pulses against the fixed **LTI State** (orange, `MSE 0.685`) and the **Selective** Mamba trace (blue). Starting at zero selectivity, the blue trace lags even worse than the fixed filter (`MSE 0.905`) because its discretization step $\\Delta_t$ stays flat regardless of token content.\n\nA skeptic points to that `0.905` baseline and claims that any fixed-size recurrent state inevitably blurs sparse cues across noisy intervals, so a selective SSM can never beat the constant-decay LTI baseline. Falsify that claim by finding a content-gating regime where sparse pulses latch cleanly and Selective MSE beats the orange LTI baseline by a wide margin.",
      tryPrompt:
        "Falsify the skeptic's claim by finding a content-selective gating regime where sparse pulses latch cleanly and Selective MSE beats the orange LTI baseline by a wide margin.",
      presetPatch: { view: "selective", stateDimN: 16, selectiveStrength: 0.0, assocPairs: 6, tttInnerLr: 0.35 },
      visibleControls: ["view", "selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the skeptic and broke the fixed-decay bottleneck of classical LTI state spaces. An immutable decay rate smears sparse signals and clutter identically, whereas strong content-dependent gating widens discretization steps $\\Delta_t$ on salient tokens (tall blue gate bars) to latch new values and shrinks $\\Delta_t$ near zero on distractors (short gray bars) so existing memory stays intact. The systems tradeoff is that input-dependent $\\Delta_t, B_t, C_t$ break FFT convolution during training, requiring an IO-aware parallel associative prefix scan in SRAM.",
      takeaway:
        "Content-selective discretization lets a fixed-size state latch onto sparse target pulses while ignoring intervening noise.",
      goal: {
        prompt:
          "Outperform the fixed LTI baseline (`0.685`) by finding a strong content-selective gating regime where sparse pulses latch cleanly.",
        hint: "In $h_t = \\exp(-\\Delta_t A) h_{t-1} + \\Delta_t B_t x_t$, what contrast between salient-token $\\Delta_t$ and distractor-token $\\Delta_t$ lets the state jump on rare cues without leaking during silence?",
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
          "Why does a fixed Linear Time-Invariant (LTI) state-space model struggle when rare salient information pulses appear amid long stretches of irrelevant tokens?",
        options: [
          "Because its hidden state dimension grows quadratically with sequence length $L$.",
          "Because its transition matrix and step size are constant across time, forcing the same decay rate on both salient cues and irrelevant noise.",
          "Because LTI recurrences cannot be trained in parallel via fast FFT convolution.",
          "Because zero-order hold discretization sets $\\bar{A} = 0$ on every token."
        ],
        correctIndex: 1,
        hint: "Can a single time-invariant decay factor $\\bar{A}$ simultaneously write instantly on a rare cue and preserve memory unchanged across long noise?",
        explanation:
          "Fixed LTI parameters cannot inspect token content. Fast decay responds quickly to new pulses but forgets them across noise, while slow decay preserves old state only by blurring fresh pulses into background clutter."
      }
    },
    {
      id: "step-2",
      title: "Scale State Dimension N to Shift the FLOP Crossover",
      body: "In the **Complexity & Delta** view, the left log-scale plot traces FLOPs across sequence lengths `512` to `32,768` for quadratic attention (red dashed) versus an SSM (blue solid) at model width $d = 512$. Starting with a tiny recurrent state (`N = 4`), the blue SSM curve sits far beneath red attention (`275M` FLOPs at length `512`) because updating only `4` state channels per feature is ultra-cheap, though a tiny state severely caps memory capacity.\n\nA colleague claims that enlarging recurrent state dimension $N$ into a high-capacity regime ($N \\ge 32$) will bend the SSM's log-log slope upward until it grows quadratically like attention. Test that claim in the upper half of the state-capacity range and inspect how the blue SSM curve actually shifts relative to red attention.",
      tryPrompt:
        "Test the slope-change claim in the upper half of the state-capacity range ($N \\ge 32$) and inspect how higher state capacity shifts the blue SSM curve relative to quadratic attention.",
      presetPatch: { view: "complexity_delta", stateDimN: 4, selectiveStrength: 0.8, assocPairs: 6, tttInnerLr: 0.35 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "FLOP Crossover",
          title: "Trading State Capacity for Crossover Length",
          body: "Step 1 showed how input-selective gating lets a compact state retain sparse cues amid clutter. Now we compare raw arithmetic cost as sequence length $L$ grows. Self-attention scores every query against every key in $\\mathcal{O}(L^2 d)$ FLOPs, whereas an SSM updates $N$ state channels per feature in $\\mathcal{O}(L N d)$ FLOPs.\n\nNotice the genuine architectural trade-off: enlarging **state dimension** $N$ gives the recurrent layer more memory capacity to store complex history, yet it raises the per-token linear prefactor and pushes the theoretical break-even length rightward. Next, inspect that shift on the log-FLOP chart.",
          callout:
            "Enlarging state dimension $N$ boosts recurrent memory capacity while lifting the linear $\\mathcal{O}(L N d)$ FLOP curve."
        }
      ],
      visibleControls: ["view", "stateDimN"],
      visibleLayers: ["complexity"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the slope-change claim and separated vertical prefactor scaling from asymptotic sequence slope. Taking logarithms of $\\mathrm{FLOPs}_{\\text{SSM}} \\propto L N d$ yields $\\log L + \\log(N d)$, so enlarging $N$ to `32` or `64` shifts the blue line vertically upward by a constant offset (`319M` FLOPs at `N = 32`) while keeping its linear slope strictly parallel and far below red quadratic $\\mathcal{O}(L^2 d)$ at long contexts. The systems tradeoff is SRAM pressure and short-context FLOPs, which motivated Mamba-2's tensor-core structured state space duality.",
      takeaway:
        "State dimension $N$ sets the per-token linear prefactor of an SSM, trading short-context FLOPs for greater fixed-state memory capacity without changing linear $\\mathcal{O}(L)$ slope.",
      goal: {
        prompt:
          "Test a high-capacity recurrent state ($N \\ge 32$) to observe how per-token SSM FLOPs shift vertically while preserving linear $\\mathcal{O}(L)$ slope.",
        hint: "In $\\log(c L N d) = \\log L + \\log(c N d)$, does enlarging state dimension $N$ into the upper half of its range change the slope with respect to $\\log L$ or only the vertical intercept?",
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
          "Both attention FLOPs and SSM FLOPs quadruple (`4x`) because both must read all tokens.",
          "Attention FLOPs quadruple (`4x`) because of $\\mathcal{O}(L^2)$ scaling, while SSM FLOPs only double (`2x`) because of $\\mathcal{O}(L)$ scaling.",
          "Attention FLOPs double (`2x`) while SSM FLOPs remain constant (`1x`)."
        ],
        correctIndex: 2,
        hint: "What factors emerge when you replace $L$ with $2L$ inside $L^2 d$ versus $L N d$?",
        explanation:
          "Doubling $L$ multiplies quadratic attention cost $(2L)^2 d = 4 L^2 d$ by `4x`, whereas linear recurrent state updates scale directly with token count $(2L) N d$ for only `2x` total compute."
      }
    },
    {
      id: "step-3",
      title: "Trigger Repeated-Key Overwrites in DeltaNet",
      body: "Focus on the right panel in the **Complexity & Delta** view, which compares associative recall MSE for additive **Linear Attention** (orange bar) against error-correcting **DeltaNet** (green bar). Starting with just `2` association pairs in the stream, both methods stay sharply accurate (`0.021` vs `0.018`).\n\nSeeing those nearly tied bars, a researcher argues that simple additive linear attention ($S_t = S_{t-1} + v_t k_t^\\top$) matches DeltaNet in associative recall and does not need the extra error-correction projection. Falsify that claim by testing a denser association stream where keys reappear with updated values, separating additive crosstalk from delta-rule accuracy.",
      tryPrompt:
        "Falsify the 'additive linear attention matches DeltaNet' claim by finding a repeated-key workload where additive recall degrades sharply while DeltaNet stays accurate.",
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
        "You just refuted the equivalence claim and separated additive outer-product memory from error-correcting delta memory. Pure summation works cleanly only when keys remain orthogonal and never repeat; once `6` or more pairs trigger repeated-key updates, additive outer products pile stale and fresh values onto the same key direction (spiking orange MSE past `0.14`), whereas DeltaNet's $(v_t - S_{t-1} k_t) k_t^\\top$ projects out the stale component first (holding green MSE near `0.014`). The tradeoff is global forgetting: pure DeltaNet updates one key direction cleanly but benefits from adding a scalar decay gate (Gated DeltaNet) to clear memory on abrupt topic shifts.",
      takeaway:
        "DeltaNet eliminates stale-key crosstalk inside fixed-size recurrent memory by subtracting current predictions before writing updates.",
      goal: {
        prompt:
          "Create a repeated-key overwrite workload where additive linear attention suffers heavy crosstalk while DeltaNet maintains low recall MSE.",
        hint: "When a denser stream causes keys to reappear with new values, what does additive $S + v_{\\text{new}} k^\\top$ return for $S_{\\text{new}} k$ compared with DeltaNet's residual write?",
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
          "It returns the blended sum $v_{\\text{old}} + v_{\\text{new}}$, doubling the retrieval error.",
          "It returns exact $v_{\\text{new}}$, because $(S + (v_{\\text{new}} - S k) k^\\top) k = S k + v_{\\text{new}} - S k = v_{\\text{new}}$.",
          "It returns the difference $v_{\\text{new}} - v_{\\text{old}}$, leaving a negative bias.",
          "It returns $v_{\\text{old}}$ unchanged because $k^\\top k = 0$ for unit-norm keys."
        ],
        correctIndex: 1,
        hint: "What do you get when you distribute $S_{\\text{new}} k = S k + (v_{\\text{new}} - S k)(k^\\top k)$ using $k^\\top k = 1$?",
        explanation:
          "Multiplying out $S_{\\text{new}} k = S k + (v_{\\text{new}} - S k)(k^\\top k) = S k + v_{\\text{new}} - S k = v_{\\text{new}}$ proves that the Householder-style delta update cleanly erases $v_{\\text{old}}$ along direction $k$ before writing $v_{\\text{new}}$."
      }
    },
    {
      id: "step-4",
      title: "Adapt Fast Weights with Test-Time Training",
      body: "In the **Test-Time Training** view, the hidden state is a nonlinear fast-weight network $\\tanh(W_t k_t)$ learning online across `6` association pairs. Starting at zero inner learning rate, fast weights stay frozen: orange dashed **Pre-Update Loss** and green **Post-Step Err** overlap on the left, leaving recall MSE stuck at `0.055` above the green dashed `0.025` target line on the right.\n\nA teammate sees that `0.0` is too slow and conjectures that larger inner learning rates always adapt fast weights faster and push recall MSE monotonically lower. Test that conjecture across the right-panel sweep and locate the stable convergence basin where TTT Recall MSE clears `0.025`.",
      tryPrompt:
        "Test whether larger inner learning rates always reduce recall error, and locate the stable convergence basin where TTT Recall MSE drops below `0.025`.",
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
        "You just refuted the monotonic-step-size conjecture and tuned an online fast-weight optimizer inside a sequence layer's hidden state. At zero step size, $W_t$ cannot absorb incoming bindings (`0.055` MSE); inside the stable valley (`~0.6` to `1.2`), inner gradient descent compresses each pair into $W_t$ and drives recall MSE near `0.015`; past `2.0`, oversized updates violate the contraction bound $\\eta_{\\text{in}} < 2/L_{\\text{lip}}$ and overshoot the loss valley. Production TTT layers therefore normalize keys and predict bounded token-wise inner rates via a sigmoid gate.",
      takeaway:
        "Test-Time Training reframes recurrent hidden state updates as online fast-weight gradient descent governed by inner step-size stability.",
      goal: {
        prompt:
          "Locate the stable fast-weight convergence basin where TTT Recall MSE falls below the `0.025` target line.",
        hint: "Just like outer-loop gradient descent on a smooth loss, why does recall error drop at moderate $\\eta_{\\text{in}}$ yet climb back upward once $\\eta_{\\text{in}}$ exceeds $2 / L_{\\text{lip}}$?",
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
          "Because inner learning rate changes sequence complexity from $\\mathcal{O}(L)$ to $\\mathcal{O}(L^2)$.",
          "Because large $\\eta_{\\text{in}}$ drives $\\tanh(W_t k_t)$ into exact linearity so capacity vanishes."
        ],
        correctIndex: 1,
        hint: "What happens to gradient descent on an $L_{\\text{lip}}$-smooth objective when step size $\\eta_{\\text{in}}$ exceeds $2 / L_{\\text{lip}}$?",
        explanation:
          "Because each token applies an online gradient step to fast weights $W_t$, exceeding the smoothness stability bound $\\eta_{\\text{in}} < 2/L_{\\text{lip}}$ causes updates to overshoot the minimum and oscillate, corrupting previously stored key-value bindings."
      }
    },
    {
      id: "step-5",
      title: "Achieve Precision Selective Retention",
      body: "Return to the **Selective SSM** view starting from weak selectivity (`0.2`), where the blue trace captures only sluggish fragments of each green dashed pulse (`MSE 0.590` vs LTI `0.685`). Inspect the right panel: middling gate bars let intervening distractor tokens leak continuously into the stored state, eroding every captured pulse.\n\nAn engineer argues that because every recurrent step still runs an exponential filter $\\exp(-\\Delta_t A)$, a scalar selective SSM can never drive retention error below `0.10` across long distractor stretches. Falsify that claim by finding the precision gating regime where distractor bleed vanishes and Selective MSE drops below `0.10`.",
      tryPrompt:
        "Falsify the `0.10` retention floor by finding the precision gating regime where distractor bleed vanishes and Selective MSE drops below `0.10`.",
      presetPatch: { view: "selective", stateDimN: 32, selectiveStrength: 0.2, assocPairs: 6, tttInnerLr: 0.8 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Precision Gating",
          title: "Closing the Gap to Exact Pulse Retention",
          body: "Across Steps 1 through 4, we traced subquadratic sequence modeling from constant-decay LTI filters through selective Mamba gates, error-correcting DeltaNet overwrites, and nonlinear TTT fast weights. Every architecture tackles the same core challenge: compressing arbitrarily long context into fixed-size memory without blurring sparse facts or letting keys collide.\n\nTo close the lab, return to the **Selective SSM** view and test how sharply scalar pulse gating can approach an exact memory latch across long noisy horizons.",
          callout:
            "Sharp near-binary gating clamps distractor steps near zero so stored cues survive long noisy stretches cleanly."
        }
      ],
      visibleControls: ["view", "selectiveStrength"],
      visibleLayers: ["selective"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the `0.10` retention floor by driving continuous selective discretization into its sharp near-binary latch regime. Large $\\Delta_t$ writes on salient pulses overwrite the hidden state almost instantaneously, while vanishingly small $\\Delta_t$ (`~0.02`) during distractors holds $\\exp(-\\Delta_t A)$ near unity so intervening noise leaves stored memory virtually untouched, pulling MSE to `0.028`. The numerical caveat is precision: separating $\\Delta_t$ across two orders of magnitude in BF16 risks rounding tiny decays to exact `1.0`, so production Mamba kernels accumulate recurrent states in FP32 SRAM registers.",
      takeaway:
        "Near-binary input selectivity turns a continuous state-space recurrence into a precision memory latch resilient to long stretches of noise.",
      goal: {
        prompt:
          "Achieve precision latch retention where distractor bleed vanishes and Selective MSE drops below `0.10`.",
        hint: "What happens to $\\exp(-\\Delta_t A)$ on irrelevant tokens as $\\Delta_t \\to 0^+$ while salient pulses keep $\\Delta_t$ large, and how sharp must selectivity become to break `0.10` MSE?",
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
          "At maximum selectivity during a long stream of irrelevant distractor tokens, what happens to $\\Delta_t$ and the discrete decay factor $\\bar{A}_t = \\exp(-\\Delta_t A)$ (with $A > 0$)?",
        options: [
          "$\\Delta_t$ grows very large so $\\bar{A}_t \\to 0$, wiping past memory clean on every noise token.",
          "$\\Delta_t$ shrinks near zero so $\\bar{A}_t \\to 1$, preserving the previously latched target value untouched.",
          "$\\Delta_t$ turns negative so $\\bar{A}_t > 1$, amplifying the stored pulse exponentially.",
          "$\\bar{A}_t$ stays fixed at `0.5` while $B_t$ grows linearly with sequence length."
        ],
        correctIndex: 1,
        hint: "What limit do $\\exp(-\\Delta_t A)$ and $\\Delta_t B_t x_t$ approach as $\\Delta_t \\to 0^+$?",
        explanation:
          "As $\\Delta_t \\to 0^+$ on distractors, $\\bar{A}_t = \\exp(-\\Delta_t A) \\to 1$ and $\\bar{B}_t x_t \\to 0$, so $h_t \\approx h_{t-1}$ latches the previously stored cue intact."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "8x Context Scaling Comparison",
      kicker: "Complexity",
      question:
        "A deployment stretches context length from `4k` to `32k` tokens (`8x` longer) at fixed width $d$ and state dimension $N$. How do full self-attention prefill FLOPs and decode KV-cache memory scale compared with a fixed-state SSM?",
      options: [
        "Both attention and SSM FLOPs grow `8x`, while both decode memories grow `8x`.",
        "Attention prefill FLOPs grow `64x` ($8^2$) and its KV cache grows `8x`, whereas SSM prefill FLOPs grow `8x` and its decode state memory stays constant (`1x`).",
        "Attention prefill FLOPs grow `8x` and KV cache grows `64x`, whereas SSM FLOPs grow `64x`.",
        "Attention FLOPs grow `64x` while both attention and SSM keep constant `1x` decode memory."
      ],
      correctIndex: 1,
      hint: "What multipliers appear when replacing $L$ by $8L$ inside $\\mathcal{O}(L^2 d)$ and $\\mathcal{O}(L d)$ for attention versus $\\mathcal{O}(L N d)$ and $\\mathcal{O}(N d)$ for an SSM?",
      explanation:
        "Multiplying sequence length $L$ by `8` multiplies quadratic attention compute by $8^2 = 64\\times$ and linear KV-cache memory by `8x`. An SSM performs constant $\\mathcal{O}(N d)$ work per token, so prefill FLOPs rise only `8x` and decode state stays constant (`1x`)."
    },
    {
      id: "quiz-2",
      title: "Why Selectivity Breaks FFT Convolution",
      kicker: "SSM Recurrence",
      question:
        "A student notes that LTI state-space models train in parallel via fast FFT convolution and claims Mamba keeps the exact same FFT convolution speedup after making $\\Delta_t, B_t, C_t$ functions of $x_t$. What is the flaw in their claim?",
      options: [
        "LTI models cannot use FFT convolution because ZOH discretization is nonlinear.",
        "Making $\\Delta_t$ input-dependent forces $A$ to have positive eigenvalues, preventing parallel execution.",
        "Mamba runs FFT convolution only during autoregressive decoding, not during training.",
        "Input-dependent $\\Delta_t, B_t, C_t$ break time-invariance so no single convolution kernel exists; Mamba instead recovers parallel training via an associative prefix scan fused in GPU SRAM."
      ],
      correctIndex: 3,
      hint: "Does a convolution kernel $K[t - s]$ still exist when the transition matrices $\\bar{A}_t, \\bar{B}_t$ change at every token $t$?",
      explanation:
        "Global FFT convolution relies on time-invariance ($\\bar{A}, \\bar{B}$ constant across $t$). Because Mamba varies $\\Delta_t, B_t, C_t$ with each token $x_t$, it replaces FFT convolution with a hardware-aware parallel associative scan ($\\mathcal{O}(\\log L)$ depth) fused inside SRAM."
    },
    {
      id: "quiz-3",
      title: "Why Hybrid SSM-Attention Stacks Persist",
      kicker: "Gating",
      question:
        "Even with near-binary selective gating ($g_t = 1 - e^{-\\Delta_t}$) that eliminates distractor bleed, why do frontier long-context models often interleave occasional full GQA attention layers into a Mamba or DeltaNet backbone?",
      options: [
        "Because a fixed-size $N$-dimensional recurrent state has bounded information capacity and cannot perform lossless verbatim copying of arbitrary long strings once context exceeds state bits.",
        "Because selective SSMs cannot process sequences longer than `32,768` tokens without exploding.",
        "Because full attention uses less decode HBM memory than a fixed recurrent state.",
        "Because selective SSMs require at least one attention layer to discretize $\\dot{h} = A h + B x$."
      ],
      correctIndex: 0,
      hint: "What happens to a fixed-size state $\\mathcal{O}(N d)$ versus a growing KV cache $\\mathcal{O}(L d)$ when a prompt requires lossless verbatim recall of more bits than the state holds?",
      explanation:
        "Fixed-size recurrent states achieve $\\mathcal{O}(1)$ decode memory by compressing history, which imposes a hard capacity ceiling on verbatim multi-hop recall. Interleaving roughly `1` full GQA attention layer per `3` to `7` SSM/DeltaNet layers gives high retrieval fidelity alongside dramatic KV-cache savings."
    },
    {
      id: "quiz-4",
      title: "DeltaNet vs Additive Overwrite Algebra",
      kicker: "Delta Rule",
      question:
        "Two orthogonal unit keys $k_1, k_2$ are stored in linear matrix memory $S$ with values $v_1^{\\text{old}}, v_2$. Later, $k_1$ reappears with a brand-new value $v_1^{\\text{new}}$. With $\\beta = 1$, what does querying $S_{\\text{new}} k_1$ return under additive linear attention versus DeltaNet?",
      options: [
        "Both return exact $v_1^{\\text{new}}$ because $k_1$ and $k_2$ are orthogonal.",
        "Additive linear attention returns $v_1^{\\text{new}}$, while DeltaNet erases both $v_1$ and $v_2$.",
        "Additive linear attention returns the corrupted sum $v_1^{\\text{old}} + v_1^{\\text{new}}$, whereas DeltaNet subtracts $S k_1 = v_1^{\\text{old}}$ first and returns exact $v_1^{\\text{new}}$ while leaving $S k_2 = v_2$ untouched.",
        "Additive linear attention returns $v_1^{\\text{old}}$ unchanged, whereas DeltaNet returns the average $\\frac{1}{2}(v_1^{\\text{old}} + v_1^{\\text{new}})$."
      ],
      correctIndex: 2,
      hint: "What do $(S + v_1^{\\text{new}} k_1^\\top) k_1$ and $(S + (v_1^{\\text{new}} - S k_1) k_1^\\top) k_1$ each simplify to when $S k_1 = v_1^{\\text{old}}$ and $k_1^\\top k_2 = 0$?",
      explanation:
        "Even for orthogonal keys, additive updates produce $(S + v_1^{\\text{new}} k_1^\\top) k_1 = v_1^{\\text{old}} + v_1^{\\text{new}}$ (self-overlap crosstalk). DeltaNet's Householder transition $(I - k_1 k_1^\\top)$ erases $v_1^{\\text{old}}$ strictly along $k_1$ without disturbing orthogonal $k_2$, returning exact $v_1^{\\text{new}}$."
    },
    {
      id: "quiz-5",
      title: "TTT Inner-Loop Stability Flaw",
      kicker: "2026 Frontier",
      question:
        "An engineer inspects TTT's test-time fast-weight rule $W_{t+1} = W_t - \\eta_{\\text{in}} \\nabla_W \\ell(W_t; x_t)$ and argues that raising $\\eta_{\\text{in}}$ always compresses streaming tokens more accurately into $W_t$. What breaks once $\\eta_{\\text{in}}$ crosses the smoothness threshold $2/L_{\\text{lip}}$?",
      options: [
        "Fast weights freeze permanently at $W_0$ because $\\tanh$ derivatives become identically one.",
        "Inner gradient steps overshoot the local loss valley on every token, causing $W_t$ to oscillate and corrupt previously compressed key-value bindings.",
        "Test-Time Training automatically degrades from $\\mathcal{O}(L)$ linear compute to $\\mathcal{O}(L^2)$ quadratic compute.",
        "Outer-loop pre-training can no longer backpropagate through $W_0$."
      ],
      correctIndex: 1,
      hint: "Since TTT runs online gradient descent at every token, what does classic convex/smooth optimization predict when step size exceeds $2 / L_{\\text{lip}}$?",
      explanation:
        "Because TTT treats the hidden state as a fast-weight network optimized by online gradient descent, step sizes above $2/L_{\\text{lip}}$ violate the contraction condition and overshoot the minimum, bouncing recall MSE back upward just like an unstable outer learning rate."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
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
