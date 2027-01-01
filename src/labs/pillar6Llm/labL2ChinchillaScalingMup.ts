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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Scaling Laws & muP",
      body: "Training a frontier language model can cost millions of dollars in GPU time, so guessing model size or learning rates by trial and error is fatal. In this lab, you will explore the scaling laws that turn training from guesswork into a predictable science: how to split a fixed compute budget between model size and data, how to transfer learning rates across width without re-tuning, and why smooth loss curves can still look like sudden capability leaps.",
      callout: "Explore compute-optimal parameter-token allocation frontiers, Kaplan vs Chinchilla laws, and Maximal Update Parametrization transfer.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Compute Budget Trade-Off",
      title: "Bigger Brain or More Reading Under Fixed FLOPs?",
      body: "Start with an everyday trade-off. Imagine you have 100 hours to study for an exam: should you build a massive stack of flashcards you barely read, or a leaner deck you master deeply? Training faces that exact constraint under a fixed **FLOP budget** $C$ (where one **FLOP** is a single floating-point multiply or add). Each trainable weight (**parameter**) costs about `2` FLOPs per token forward and `4` FLOPs backward, locking $N$ parameters and $D$ training tokens into $C \\approx 6ND$.\n\nHold $C$ fixed at $10^{21}$ FLOPs and sweep every split between $N$ and $D$ along an **isoFLOP** (\"equal compute\") curve. Validation loss obeys $L(N,D) = E + A/N^\\alpha + B/D^\\beta$ above an irreducible language entropy floor $E$. On the left, the blue U-shaped curve plots loss against log parameter count $N$, with a green dot at the optimal bottom, an orange dot at your current split, and a draggable ratio handle below. Gut check: if $N$ is tiny, $A/N^\\alpha$ blows up on the left wall (underfitting); if $N$ is huge, $D = C/(6N)$ shrinks so $B/D^\\beta$ climbs the right wall (token starvation). On the right, bars compare green **Optimal**, orange **Current**, and amber **Kaplan** losses, setting up Slide 2.",
      callout:
        "Because training cost obeys $C \\approx 6ND$, a fixed FLOP budget locks model size $N$ and token count $D$ onto a U-shaped validation-loss frontier.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 2.5 }
    },
    {
      id: "intro-2",
      kicker: "Scaling Laws",
      title: "Kaplan vs Chinchilla Optimal Frontiers",
      body: "Slide 1 showed that every fixed compute budget $C$ has one sweet-spot balance between parameters $N$ and training tokens $D$. Now we scale the budget tenfold to $C = 10^{22}$ FLOPs and ask how that green optimal dot shifts. Minimizing $L(N,D) = E + A/N^\\alpha + B/D^\\beta$ under $C = 6ND$ gives power laws $N \\propto C^a$ and $D \\propto C^b$ with $a + b = 1$.\n\nEarly work by Kaplan et al. (2020) urged spending most extra compute on bigger models ($N \\propto C^{0.73}, D \\propto C^{0.27}$). Why did they overestimate model size? They tested every model on the same fixed learning-rate schedule, stopping smaller runs before their cosine decay finished. That experimental artifact made giant, undertrained models look artificially efficient.\n\nHoffmann et al. (2022) matched cosine decay strictly to each run's length and uncovered **Chinchilla scaling**: grow parameters and tokens roughly equally ($N \\propto C^{0.5}, D \\propto C^{0.5}$, near `20` tokens per parameter). At $10^{22}$ FLOPs, our smooth curve picks `5.16B` params and `322.97B` tokens. Look at the right bars: amber Kaplan loss sits `0.078` above green Optimal, wasting compute on undertrained weights. Next, we see why widening layers breaks standard learning-rate rules.",
      callout:
        "Matching cosine decay to each run length shifts compute-optimal scaling from parameter-heavy ($C^{0.73}$) to balanced $N$ and $D$ ($C^{0.5}$).",
      presetPatch: { view: "isoflop", log10Flops: 22.0, paramTokenRatioScale: 2.8 }
    },
    {
      id: "intro-3",
      kicker: "Hyperparameters",
      title: "Why Standard Parametrization Breaks at Width 4096",
      body: "Slides 1 and 2 balanced model size $N$ against tokens $D$, yet training still crashes if your learning rate is wrong. Sweeping learning rates directly on a giant model burns millions, so teams tune on a tiny width-128 proxy first and hope the best rate transfers. Under **Standard Parametrization (SP)**, every layer keeps the same shared learning rate $\\eta$ no matter how wide the layer grows.\n\nWe now switch to **muP & Emergence**. On the left, the horizontal axis doubles layer width $n$ from `128` to `4096`, while the vertical log axis plots validation loss at base learning rate `0.04`, with a learning-rate handle below. Watch the red dashed **SP** curve shoot upward as width grows. Why does a calm learning rate at width `128` explode at width `4096`?\n\nThink of $n$ people all pushing a heavy cart in the same direction: doubling the crowd doubles the total shove. Inside a wide matrix multiply, each neuron sums $n$ aligned weight-update terms, inflating feature changes as $\\Delta h_{\\text{SP}} = (\\Delta W)x = \\Theta(\\eta n)$. Loss climbs from `2.22` at width `128` to `3.06` at `1024`, then slams past the red `>=12` divergence ceiling at `2048` and `4096`. Because SP's safe rate drifts with width, proxy tuning fails; Slide 4 fixes that drift.",
      callout:
        "Under Standard Parametrization, wider layers sum more incoming terms and blow up feature updates, breaking learning-rate transfer across width.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "intro-4",
      kicker: "Feature Learning",
      title: "Maximal Update Parametrization (muP)",
      body: "Slide 3 showed why a learning rate tuned on a tiny width-128 proxy blows up at width `4096`: summing $n$ aligned terms inside a wider layer multiplies the effective shove by $n$. How do we keep every neuron's feature update at the exact same steady size regardless of width? Simply divide each hidden layer's weight update by its width ($1/\\mathrm{width}$), while keeping input embedding learning rates fixed at $\\Theta(1)$ (since embeddings pick one row per token, never summing $n$ hidden channels).\n\nThat width-aware coordinate rule is called **Maximal Update Parametrization (muP)**. Quick gut check: when width doubles from `128` to `256`, twice as many terms enter the sum, and each hidden step is half as large, so the two factors cancel to steady $\\mathcal{O}(1)$ feature learning. Neurons neither explode nor freeze.\n\nLook at the solid blue **muP** curve on the left panel at the exact same `0.04` learning rate where red SP diverged. Loss drops cleanly by `0.05` with every width doubling, from `2.10` at width `128` down to `1.85` at width `4096`. Teams can tune hyperparameters once on a cheap proxy and transfer zero-shot to full scale. Next, Slide 5 looks at the right panel to see why smooth loss gains can look like sudden capability jumps.",
      callout:
        "Scaling hidden updates by $1/\\mathrm{width}$ keeps feature learning $\\mathcal{O}(1)$ across width, enabling zero-shot learning-rate transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 4 }
    },
    {
      id: "intro-5",
      kicker: "Capabilities",
      title: "Smooth Loss vs Discontinuous Emergence Cliffs",
      body: "Across Slides 1 through 4, validation **cross-entropy loss** (average next-token surprise) improved smoothly with compute and width. Why, then, do language models sometimes score near zero on a benchmark until a sudden \"emergent\" leap appears at huge scale? On the right panel (\"Capability Emergence\"), accuracy runs from `0.0` to `1.0` across log compute ($10^{18}$ to $10^{24}$ FLOPs). Solid green tracks single-token accuracy $p$, while purple tracks $K$-step exact-match accuracy (here $K = 6$).\n\nNotice the split between smooth model learning and an evaluation-metric artifact. Solid green single-token accuracy $p$ rises steadily with no sudden phase transition inside the weights. Multi-step exact-match benchmarks, however, award credit only if all $K$ dependent steps succeed, multiplying probabilities into $p^K$.\n\nDo a quick gut check at $K = 6$: lifting $p$ smoothly from `0.50` to `0.85` catapults $p^6$ from `1.6%` to `37.7%`, a `24x` jump! That compounding makes purple hug zero below $10^{21}$ FLOPs before bending steeply upward. Linking [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.3](#lab=distributed-5d-parallelism-zero-fsdp), you now take the controls to test each law yourself.",
      callout:
        "Multiplying smooth single-token accuracy $p$ across $K$ dependent steps turns gradual loss improvements into sharp $p^K$ emergence cliffs.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Reaching the Chinchilla Optimal Frontier",
      body: "You are in the **IsoFLOP Frontier** view at a fixed compute budget of $C = 10^{21}$ FLOPs, where $C \\approx 6ND$ locks model size $N$ and training tokens $D$ into a direct trade-off. The left blue U-curve traces validation loss across parameter counts, marking the compute-optimal valley floor with the green dot (`1.82B` params, `91.36B` tokens, loss `2.329`), while your orange run sits up the right slope at `3.50x` ratio scale (loss `2.376`).\n\nA teammate sees the higher orange loss and insists that bigger models always learn better representations, suggesting you push even further right along the curve to lower validation loss. Put that intuition to the test under this fixed FLOP budget and locate the allocation where the orange run meets the green Chinchilla minimum.",
      tryPrompt:
        "Test the 'bigger model is always better' claim under this fixed FLOP budget and locate the parameter-token balance where the orange run settles onto the green Chinchilla minimum.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 3.5 },
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the 'bigger is always better' intuition under fixed training compute. Along the right slope of the U-curve, inflating parameters $N$ forces training tokens $D = C/(6N)$ down so sharply that the finite-data penalty $B/D^\\beta$ swamps the capacity gain in $A/N^\\alpha$. Rebalancing toward the valley floor equalizes marginal loss reduction per FLOP across weights and tokens. The practical caveat is inference economics: when a model will serve billions of queries, teams intentionally move left of this valley, over-training a smaller model on far more tokens to cut serving latency.",
      takeaway:
        "Compute-optimal training balances parameters and training tokens evenly around the valley floor of the isoFLOP curve.",
      goal: {
        prompt:
          "Eliminate token-starvation waste by locating the balanced parameter-token split where the orange run meets the green compute-optimal valley.",
        hint: "When $C = 6ND$ is fixed and the orange dot sits on the right-hand parameter-heavy slope, how does rebalancing $N$ back toward the valley change training tokens $D = C/(6N)$?",
        check: (sim: LabL2Sim) =>
          sim.view === "isoflop" &&
          sim.paramTokenRatioScale >= 0.85 &&
          sim.paramTokenRatioScale <= 1.15,
        progressText: (sim: LabL2Sim) =>
          `Ratio Scale = ${sim.paramTokenRatioScale.toFixed(2)}x`
      },
      formalization: {
        label: "Chinchilla Power Law",
        formula: "L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}",
        citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
      },
      microCheck: {
        question:
          "A lab doubles its training compute budget $C$ from $10^{21}$ to $2 \\times 10^{21}$ FLOPs and follows Chinchilla compute-optimal scaling ($a \\approx 0.5, b \\approx 0.5$). How should it scale parameters $N$ and tokens $D$?",
        options: [
          "Double parameters $N$ (`2x`) while keeping training tokens $D$ fixed.",
          "Multiply both parameters $N$ and training tokens $D$ by roughly $\\sqrt{2} \\approx 1.41\\times$.",
          "Multiply $N$ by $2^{0.73} \\approx 1.66\\times$ and $D$ by $2^{0.27} \\approx 1.21\\times$.",
          "Keep parameters $N$ fixed and double training tokens $D$ (`2x`)."
        ],
        correctIndex: 1,
        hint: "When $N \\propto C^{0.5}$ and $D \\propto C^{0.5}$, by what factor does each quantity multiply when $C$ becomes $2C$?",
        explanation:
          "Under balanced Chinchilla exponents ($a \\approx 0.5, b \\approx 0.5$), doubling $C$ scales both $N$ and $D$ by $2^{0.5} \\approx 1.41\\times$ (so $6ND$ doubles cleanly while keeping the optimal tokens-per-parameter ratio intact). Option 3 is legacy Kaplan scaling."
      }
    },
    {
      id: "step-2",
      title: "Outperforming Kaplan at Scale",
      body: "Step 1 matched the optimal ratio at one budget; now examine why small-scale experiments hid the cost of legacy scaling laws. At $C = 10^{19.5}$ FLOPs on the right bar chart, green **Optimal Loss** (`2.776`) and amber **Kaplan Loss** (`2.781`) are almost indistinguishable, separated by just `0.005`.\n\nSeeing that tiny `0.005` gap, an advisor argues that legacy Kaplan scaling ($N \\propto C^{0.73}$) is close enough to Chinchilla at any realistic scale and not worth changing for larger runs. Test that claim across orders of magnitude of compute to find the scale regime where Kaplan's loss penalty exceeds `0.07` above Chinchilla Optimal.",
      tryPrompt:
        "Falsify the 'Kaplan is close enough' claim by finding a compute regime where legacy Kaplan scaling incurs more than a `0.07` loss penalty above Chinchilla Optimal.",
      presetPatch: { view: "isoflop", log10Flops: 19.5, paramTokenRatioScale: 1.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Budget Scaling",
          title: "Why Kaplan Overestimated Parameter Scaling",
          body: "In Step 1, you saw how drifting off the valley floor at fixed compute wastes FLOPs. Why, then, did Kaplan et al. (2020) originally advise putting far more compute into parameters ($N \\propto C^{0.73}$) than tokens ($D \\propto C^{0.27}$)? Their study used one fixed step horizon and learning-rate schedule, measuring smaller models before full cosine decay finished.\n\nThat schedule mismatch penalized smaller models and tilted the fitted curve toward oversized networks. When Hoffmann et al. (2022) matched cosine decay strictly to every budget, parameters and tokens scaled equally ($N \\propto C^{0.5}, D \\propto C^{0.5}$). At tiny budgets both recipes look nearly identical, yet across orders of magnitude of compute, Kaplan's token shortage compounds fast.",
          callout:
            "As total FLOPs climb across decades, Kaplan's parameter-heavy exponent ($0.73$) leaves models increasingly token-starved."
        }
      ],
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the 'close enough' claim by watching a modest exponent bias compound into a major frontier-scale penalty. Because Kaplan allocates parameters as $C^{0.73}$ instead of $C^{0.50}$, every extra order of magnitude in compute starves the model of tokens by another factor of $10^{0.23} \\approx 1.7\\times$. That compounding data deficit opens a gap exceeding `0.078` loss units at $10^{22}$ FLOPs and `0.105` at $10^{23.5}$ FLOPs, translating into massive wasted cluster spend.",
      takeaway:
        "Even a small scaling-exponent bias compounds into large validation-loss waste when extrapolated to frontier compute budgets.",
      goal: {
        prompt:
          "Find a compute regime where legacy Kaplan scaling incurs at least a `0.07` validation-loss penalty over Chinchilla Optimal.",
        hint: "Because Kaplan puts $N \\propto C^{0.73}$ while Chinchilla puts $N \\propto C^{0.50}$, does the ratio $N_{\\text{Kaplan}} / N_{\\text{Chinchilla}} \\propto C^{0.23}$ shrink or widen across higher orders of magnitude of compute $C$?",
        check: (sim: LabL2Sim) => sim.view === "isoflop" && sim.log10Flops >= 22.0,
        progressText: (sim: LabL2Sim) =>
          `Compute Budget = 10^${sim.log10Flops.toFixed(1)} FLOPs`
      },
      formalization: {
        label: "Optimal Allocations",
        formula: "N \\propto C^a, \\quad D \\propto C^b, \\quad a \\approx 0.5, \\ b \\approx 0.5",
        citations: ["hoffmann2022chinchilla"]
      },
      microCheck: {
        question:
          "Why did modern inference-heavy open models (such as 8B models trained on 15T tokens) intentionally train far past the Chinchilla `20` tokens-per-parameter frontier?",
        options: [
          "Because Chinchilla scaling breaks down mathematically once a model exceeds `1B` parameters.",
          "Because Chinchilla minimizes pre-training compute alone, whereas over-training a smaller model amortizes extra training FLOPs to slash ongoing inference serving costs.",
          "Because training on more tokens shrinks the irreducible entropy floor $E$ of natural language.",
          "Because cosine learning-rate decay only converges when $D / N > 1000$."
        ],
        correctIndex: 1,
        hint: "When minimizing total lifecycle cost $6ND_{\\text{train}} + 2ND_{\\text{inf}}$ over billions of queries, how does serving cost shift the optimal model size $N$?",
        explanation:
          "Chinchilla optimizes validation loss per pre-training FLOP alone. When a model will serve trillions of inference tokens ($D_{\\text{inf}} \\gg D_{\\text{train}}$), spending extra pre-training FLOPs on a smaller model yields dramatic lifetime serving savings."
      }
    },
    {
      id: "step-3",
      title: "Stabilizing Width with muP",
      body: "In the **muP & Emergence** view, inspect the left panel tracking validation loss across layer widths `128` to `4096` at base learning rate `0.04`. Under **Standard Parametrization (SP, red dashed curve)**, loss starts calmly at width `128` (`2.22`), climbs to `3.06` at width `1024`, and explodes past the red `>=12` divergence ceiling at widths `2048` and `4096`.\n\nAn engineer concludes that `0.04` is fundamentally too large a learning rate for any width-4096 network and insists you must slash and re-sweep the base learning rate at every new width. Refute that claim at this exact same `0.04` proxy learning rate so validation loss decreases monotonically all the way to width `4096`.",
      tryPrompt:
        "Refute the claim that `0.04` cannot train a width-4096 network: keep the proxy learning rate stable so validation loss decreases monotonically from width `128` to `4096`.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hyperparameter Transfer",
          title: "Zero-Shot Learning Rate Transfer Across Width",
          body: "Steps 1 and 2 balanced model size against data tokens, yet scaling up width still fails if your learning rate explodes. Under **Standard Parametrization (SP)**, wider hidden layers sum more incoming terms per neuron, inflating feature updates unless you manually re-tune a smaller learning rate at every scale.\n\n**Maximal Update Parametrization (muP)** removes that guesswork by scaling hidden initialization variances and hidden learning rates as $1/\\mathrm{width}$ while keeping embedding learning rates at $\\Theta(1)$. That holds per-layer feature updates at $\\mathcal{O}(1)$ across every width, so a learning rate tuned on a tiny width-128 proxy transfers zero-shot to width `4096`.",
          callout:
            "Width-aware $1/\\mathrm{width}$ hidden scaling holds feature updates steady so small-proxy learning rates transfer zero-shot."
        }
      ],
      visibleControls: ["view", "baseLr", "useMuP", "taskStepsK"],
      visibleLayers: ["mup"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the re-sweeping claim across a 32x jump in model width. Scaling hidden weight updates inversely with layer width ($1/n$) cancels the $n$-term fan-in sum inside every matrix multiplication, keeping representation updates at $\\Theta(1)$ and turning red SP divergence (`>=12`) into steady blue improvement from `2.10` down to `1.85` at the exact same `0.04` base learning rate. The engineering tradeoff is strict implementation discipline: forgetting even one scaling rule (such as readout or $1/d_k$ attention scaling) silently breaks transfer, so teams run multi-width coordinate checks first.",
      takeaway:
        "Maximal Update Parametrization keeps feature updates width-invariant so learning rates tuned on tiny proxies transfer zero-shot.",
      goal: {
        prompt:
          "Keep the width-128 proxy learning rate transferable so width-4096 validation loss improves monotonically below width-128 loss.",
        hint: "If SP diverges because hidden updates sum $n$ incoming terms as $\\Theta(\\eta n)$, which parametrization cancels that fan-in factor automatically without changing the base learning rate?",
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
        question:
          "Under Maximal Update Parametrization (muP) with Adam, you tune a base learning rate on a width-512 proxy and then quadruple layer width to `2048`. How should the hidden-layer and embedding learning rates scale?",
        options: [
          "The hidden-layer learning rate scales down by $1/4$ automatically while the embedding learning rate stays constant at $\\Theta(1)$.",
          "Both embedding and hidden-layer learning rates scale down by $1/\\sqrt{4} = 1/2$ to match standard Xavier variance.",
          "Both embedding and hidden-layer learning rates scale up by $4\\times$ to fill the wider matrices.",
          "The hidden-layer learning rate stays fixed while the embedding learning rate scales down by $1/4$."
        ],
        correctIndex: 0,
        hint: "Which layer type sums $n$ incoming hidden channels in $(\\Delta W) x$, and which layer maps a sparse one-hot token index?",
        explanation:
          "Hidden matrices multiply width-$n$ vectors, so Adam updates $\\Delta W$ sum $n$ aligned coordinates and require $\\eta_{\\text{hid}} \\propto 1/n$ (`1/4` when width quadruples). Input embeddings select one row per token regardless of width, so $\\eta_{\\text{emb}} = \\Theta(1)$ stays unchanged."
      }
    },
    {
      id: "step-4",
      title: "Sharpening Emergence Knees",
      body: "Focus on the right panel of the **muP & Emergence** view, which plots smooth single-token accuracy $p$ (solid green) against $K$-step exact-match accuracy (purple) across compute from $10^{18}$ to $10^{24}$ FLOPs. Starting at a single-step task (`K = 1`), the purple curve lies directly atop the green curve (`48.0%` at $10^{21}$ FLOPs).\n\nA commentator argues that a smooth, predictable single-token learning curve can never generate a sudden benchmark 'emergence knee' where accuracy stays near `1%` at $10^{21}$ FLOPs before shooting upward at frontier scale. Falsify that claim without altering the underlying green learning curve, finding a task-horizon regime that carves out a dramatic upward emergence cliff.",
      tryPrompt:
        "Falsify the 'smooth loss cannot produce sharp knees' claim by finding a multi-step task regime where low-compute exact match collapses near `1%` at $10^{21}$ FLOPs before bending steeply upward.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 1 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Capabilities",
          title: "Smooth Per-Token Loss vs Nonlinear Task Metrics",
          body: "Steps 1 through 3 showed that validation loss improves smoothly when compute and width scale properly. Why, then, do benchmark plots often sit flat near zero before jumping suddenly at large scale? Often the cliff comes from the scoring rule rather than a hidden phase transition inside the weights.\n\nSingle-token accuracy $p$ climbs steadily with compute. Yet an exact-match benchmark demands that every step in a $K$-step chain succeed, multiplying accuracy into $p^K$. Moving smoothly from `p = 0.50` to `p = 0.85` at `K = 6` turns `1.6%` into `37.7%`, carving a sharp knee purely from compounding.",
          callout:
            "Compounding smooth per-token reliability across $K$ dependent steps creates sharp $p^K$ knees on exact-match benchmarks."
        }
      ],
      visibleControls: ["view", "taskStepsK", "useMuP", "baseLr"],
      visibleLayers: ["emergence"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the commentator's claim without touching the model's smooth learning curve at all. Raising any fractional probability $p < 1$ to a larger exponent $K$ crushes modest low-compute accuracy tightly toward zero (`0.48^6 ≈ 1.2%` at $10^{21}$ FLOPs), then rebounds steeply once smooth scaling pushes $p$ near `0.85..0.95`. The practical caveat is that not every jump is purely metric-driven (circuit formation like induction heads also creates rapid gains), so eval teams track continuous log-likelihood alongside exact match.",
      takeaway:
        "Multi-step exact-match metrics produce sharp capability cliffs even when underlying cross-entropy loss decays smoothly.",
      goal: {
        prompt:
          "Carve out a sharp emergence knee where multi-step exact-match accuracy collapses near `1%` at $10^{21}$ FLOPs despite smooth green token progress.",
        hint: "If single-step accuracy sits at $p = 0.48$ at $10^{21}$ FLOPs, how many consecutive all-or-nothing steps $K$ make $p^K$ plunge near `1%` while higher-compute $p = 0.85$ still rebounds sharply?",
        check: (sim: LabL2Sim) => sim.view === "mup_emergence" && sim.taskStepsK >= 6,
        progressText: (sim: LabL2Sim) => `Task Steps K = ${sim.taskStepsK}`
      },
      formalization: {
        label: "Nonlinear Emergence",
        formula: "\\text{ExactMatch} = (\\text{TokenAcc})^K",
        citations: ["kaplan2020scaling", "yang2022mup"]
      },
      microCheck: {
        question:
          "A model's per-token accuracy improves smoothly from `0.60` to `0.90` across a compute sweep. Why does an 8-step exact-match coding benchmark suddenly leap from `1.7%` to `43.0%`?",
        options: [
          "Because cross-entropy loss experienced a discontinuous phase transition to zero at that parameter count.",
          "Because requiring all `8` sequential steps to succeed raises token accuracy to the 8th power ($0.6^8 \\approx 0.017$ vs $0.9^8 \\approx 0.430$).",
          "Because exact-match scoring averages token accuracy linearly across steps rather than multiplying probabilities.",
          "Because switching from SP to muP multiplies downstream benchmark accuracy by `25x`."
        ],
        correctIndex: 1,
        hint: "What do $0.6^8$ and $0.9^8$ evaluate to when every step in an 8-step chain must succeed?",
        explanation:
          "Exponentiating per-step reliability $p$ to $p^8$ suppresses modest accuracy (`0.6^8 = 1.7%`) near zero and amplifies smooth gains once $p$ approaches one (`0.9^8 = 43.0%`), turning continuous progress into a `25x` benchmark cliff."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "FLOP Accounting Error",
      kicker: "Compute Budgets",
      question:
        "A team plans to train a `10B`-parameter dense Transformer on `200B` tokens and estimates $C \\approx 4ND = 8 \\times 10^{21}$ FLOPs (counting `2` FLOPs/param forward and `2` FLOPs/param backward). What did they omit, and what is the true approximate compute budget?",
      options: [
        "They overcounted: dense Transformers need only `2ND` FLOPs (`4e21`), because backward reuses forward products.",
        "Their estimate of `4ND` (`8e21`) is exact because AdamW optimizer updates are negligible.",
        "They omitted the second backward matrix multiply (backprop computes both activation gradients and weight gradients, totaling `4` FLOPs/param backward + `2` forward = `6ND`), so true cost is $1.2 \\times 10^{22}$ FLOPs.",
        "They omitted AdamW momentum FLOPs, which add `6ND` on top of backprop for `10ND` total."
      ],
      correctIndex: 2,
      hint: "For each weight matrix $W$ in $y = xW$, how many equal-sized matrix multiplies are required during backpropagation to compute both $\\delta x$ and $\\delta W$?",
      explanation:
        "Forward propagation spends `2` FLOPs per weight per token (one multiply + one add). Backpropagation requires two GEMMs of equal size, one for activation gradients ($\\delta x = \\delta y W^\\top$) and one for weight gradients ($\\delta W = x^\\top \\delta y$), adding `4` FLOPs for a total of $C \\approx 6ND = 1.2 \\times 10^{22}$ FLOPs."
    },
    {
      id: "quiz-2",
      title: "Kaplan Schedule Artifact",
      kicker: "Kaplan vs Chinchilla",
      question:
        "What experimental confound led Kaplan et al. (2020) to fit parameter-heavy scaling ($N \\propto C^{0.73}$) compared with Hoffmann et al.'s balanced Chinchilla law ($N \\propto C^{0.50}, D \\propto C^{0.50}$)?",
      options: [
        "Kaplan trained with Standard Parametrization while Chinchilla used Maximal Update Parametrization.",
        "Kaplan evaluated runs under a fixed learning-rate decay horizon, measuring smaller models before cosine decay finished and making oversized models look artificially stronger.",
        "Kaplan counted attention sequence FLOPs ($6 n_{\\text{layer}} d L D$) while Chinchilla dropped them.",
        "Chinchilla trained exclusively on synthetic tokens with lower irreducible entropy $E$."
      ],
      correctIndex: 1,
      hint: "In cosine learning-rate decay, what happens to validation loss during the final `15%` to `20%` of steps when a smaller model is evaluated mid-schedule instead of at full decay?",
      explanation:
        "Evaluating smaller models along a single long fixed decay curve stopped them while their learning rate was still high, inflating their validation loss. Matching cosine decay strictly to each run's token budget restored symmetric $N \\propto C^{0.5}, D \\propto C^{0.5}$ scaling."
    },
    {
      id: "quiz-3",
      title: "IsoFLOP Perturbation",
      kicker: "Frontiers",
      question:
        "Under a fixed compute budget $C = 6ND$, a team quadruples model size $N$ (`4x`) above the Chinchilla optimum without increasing $C$. How does token count $D$ respond, and which term in $L(N,D) = E + A/N^\\alpha + B/D^\\beta$ drives validation loss upward?",
      options: [
        "Token count $D$ shrinks by `4x`, causing the finite-data penalty $B/D^\\beta$ to surge faster than capacity error $A/N^\\alpha$ falls.",
        "Token count $D$ shrinks by `2x`, leaving both $A/N^\\alpha$ and $B/D^\\beta$ balanced.",
        "Irreducible entropy floor $E$ rises proportionally with $N$, lifting the entire curve.",
        "Capacity error $A/N^\\alpha$ diverges upward whenever $N$ exceeds the optimal point."
      ],
      correctIndex: 0,
      hint: "If $6ND = C$ is constant and $N$ becomes $4N$, what happens to $D = C/(6N)$ and to the two power-law terms $A/N^\\alpha$ and $B/D^\\beta$?",
      explanation:
        "Holding $6ND = C$ fixed means quadrupling $N$ cuts $D$ to one quarter. Moving up the right wall of the isoFLOP U-curve lowers $A/N^\\alpha$ modestly while starving weights of tokens so $B/D^\\beta$ climbs steeply."
    },
    {
      id: "quiz-4",
      title: "muP vs SP and NTK Limits",
      kicker: "Maximal Update",
      question:
        "To stop width-4096 divergence, an engineer shrinks hidden updates into the Neural Tangent Kernel (NTK) regime so activations stay bounded, yet wider networks stop improving learned representations. Why does muP succeed where both SP and NTK fail?",
      options: [
        "muP freezes embedding weights while raising hidden learning rates proportionally to width.",
        "muP scales all layers identically by $1/\\sqrt{\\mathrm{width}}$, matching NTK updates at every layer.",
        "muP eliminates backpropagation through hidden layers once width exceeds `1024`.",
        "SP blows up updates as $\\Theta(\\eta n)$ and NTK freezes features as $\\Theta(n^{-1/2}) \\to 0$, whereas muP scales hidden variance and learning rate as $1/n$ to keep feature learning $\\Theta(1)$ across width."
      ],
      correctIndex: 3,
      hint: "How does the order of hidden representation change $\\|\\Delta h\\|_{\\text{rms}}$ behave as width $n \\to \\infty$ under SP, NTK, and muP?",
      explanation:
        "SP suffers $\\Theta(\\eta n)$ blowup as fan-in grows, while NTK keeps activations bounded only by forcing representation drift $\\Theta(n^{-1/2}) \\to 0$ (a static linear kernel). muP uniquely maintains $\\Theta(1)$ feature learning across width so proxy learning rates transfer zero-shot."
    },
    {
      id: "quiz-5",
      title: "Hidden Progress Under Exact Match",
      kicker: "Capabilities",
      question:
        "Across three small compute scales, a lab observes `0.0%` exact match on a 10-step math benchmark and concludes scaling has stalled, even though continuous token cross-entropy shows per-step accuracy rose smoothly from `0.50` to `0.65`. Why did exact match miss that progress?",
      options: [
        "Because cross-entropy loss decreases only on training data and never correlates with multi-step accuracy.",
        "Because compounding across `10` steps maps `0.50` to $0.50^{10} \\approx 0.1\\%$ and `0.65` to $0.65^{10} \\approx 1.3\\%$, keeping both scores near zero until higher compute lifts $p$ closer to `1`.",
        "Because `10`-step exact match requires a different optimizer once validation loss crosses `2.0`.",
        "Because exact match ignores the first `9` steps and evaluates only the final token."
      ],
      correctIndex: 1,
      hint: "What do $0.50^{10}$ and $0.65^{10}$ evaluate to on an all-or-nothing 10-step score?",
      explanation:
        "Even a substantial jump from `0.50` to `0.65` per step yields only `0.1%` to `1.3%` under $p^{10}$, easily rounding to `0%` on a small eval set. Tracking continuous log-likelihood or Brier proxies exposes steady power-law gains long before exact match lifts off."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "FLOP Accounting (C = 6ND) and Attention Sequence Correction",
      category: "systems",
      markdown:
        "For a dense decoder-only Transformer with $N$ non-embedding parameters, each matrix multiplication of weight $W \\in \\mathbb{R}^{d_{\\text{in}} \\times d_{\\text{out}}}$ performs $2 d_{\\text{in}} d_{\\text{out}}$ FLOPs per token in the forward pass (one multiply plus one add per entry). Backpropagation requires two GEMMs of equal size, one for input gradients ($\\delta x = \\delta y W^\\top$) and one for weight gradients ($\\delta W = x^\\top \\delta y$), adding $4$ FLOPs per weight for a total of $6ND$ across $D$ tokens [@kaplan2020scaling; @hoffmann2022chinchilla]. At very long sequence lengths $L$, self-attention contributes an extra $6 L_{\\text{layers}} d_{\\text{model}} L D$ term that becomes non-negligible once $L \\gg 12 d_{\\text{model}}$.",
      formula: "C_{\\text{train}} \\approx 6 N D + 6 n_{\\text{layer}} d_{\\text{model}} L D",
      citations: ["kaplan2020scaling", "hoffmann2022chinchilla"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Chinchilla Parametric Frontier and Lagrange Optimization",
      category: "theory",
      markdown:
        "Hoffmann et al. (2022) modeled validation cross-entropy as an irreducible entropy floor $E$ plus finite-capacity and finite-data power-law terms: $L(N, D) = E + A N^{-\\alpha} + B D^{-\\beta}$ [@hoffmann2022chinchilla]. Minimizing $L(N, D)$ subject to the fixed compute constraint $6ND = C$ via Lagrange multipliers sets $\\alpha A N^{-\\alpha} = \\beta B D^{-\\beta}$, yielding closed-form optimal exponents $a = \\beta / (\\alpha + \\beta)$ and $b = \\alpha / (\\alpha + \\beta)$. Their Approach 3 parametric fit found $\\alpha \\approx 0.34, \\beta \\approx 0.28$, giving balanced scaling $N^* \\propto C^{0.45..0.50}$ and $D^* \\propto C^{0.50..0.55}$ instead of Kaplan's $0.73 / 0.27$ split [@kaplan2020scaling].",
      formula: "N^*(C) = G\\left(\\frac{C}{6}\\right)^a, \\quad D^*(C) = G^{-1}\\left(\\frac{C}{6}\\right)^b, \\quad a = \\frac{\\beta}{\\alpha + \\beta}, \\; b = \\frac{\\alpha}{\\alpha + \\beta}",
      citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Why Standard Parametrization Diverges or Freezes at Large Width",
      category: "theory",
      markdown:
        "In Standard Parametrization (SP), hidden weights are initialized with variance $\\Theta(1/n)$ where $n$ is layer width, while Adam applies a width-independent step size $\\eta$. On step 1, each coordinate of $\\Delta W$ has magnitude $\\Theta(\\eta)$, so multiplying $\\Delta W x$ sums $n$ aligned terms whose inner product grows as $\\Theta(\\eta n)$ [@yang2022mup]. Keeping $\\eta$ fixed as $n \\to \\infty$ therefore causes activations to blow up linearly in width, while shrinking $\\eta$ naively to stabilize hidden layers under-trains input embeddings and readout weights.",
      formula: "\\Delta h_{\\text{SP}} = (\\Delta W) x = \\Theta(\\eta \\cdot n) \\xrightarrow{n \\to \\infty} \\infty \\;\\text{for fixed } \\eta",
      citations: ["yang2022mup"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Tensor Programs V and Maximal Update Parametrization (muP)",
      category: "architecture",
      markdown:
        "Yang et al. (2022) proved using Tensor Programs that a unique parametrization (up to global constants) achieves maximal non-trivial feature learning in the infinite-width limit: input embeddings use $\\Theta(1)$ initialization and $\\Theta(1)$ Adam learning rate, hidden weights use $\\Theta(1/n)$ variance and $\\Theta(1/n)$ Adam learning rate, and output unembedding weights use $\\Theta(1/n)$ variance (or zero init) with $\\Theta(1/n)$ learning rate [@yang2022mup]. Attention logits must also scale as $1/d_k$ rather than $1/\\sqrt{d_k}$ under strict infinite-head-width muP so attention scores remain $\\Theta(1)$ as $d_k$ grows.",
      formula: "\\mathrm{Var}(W_{\\text{hid}}) = \\Theta(n^{-1}), \\quad \\eta_{\\text{hid}}^{\\text{Adam}} = \\Theta(n^{-1}), \\quad \\eta_{\\text{emb}}^{\\text{Adam}} = \\Theta(1)",
      citations: ["yang2022mup"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Emergent Cliffs as Metric Nonlinearities vs Test-Time Compute",
      category: "systems",
      markdown:
        "When an autoregressive model predicts each step of a $K$-step chain with smooth power-law error $\\epsilon(C) \\propto C^{-\\gamma}$, exact-match accuracy behaves like $(1 - \\epsilon(C))^K \\approx \\exp(-K\\epsilon(C))$, which stays close to zero while $K\\epsilon(C) \\gg 1$ and rises sharply once $K\\epsilon(C) \\lesssim 1$ [@kaplan2020scaling]. Modern reasoning systems also trade pre-training compute for test-time compute (verification, search, and chain-of-thought sampling), shifting the effective capability curve without increasing parameter count [@snell2024ttc].",
      formula: "P_{\\text{exact}}(C) = \\prod_{t=1}^{K} p_t(C) \\approx \\exp\\!\\left(-K\\,(1 - p(C))\\right)",
      citations: ["kaplan2020scaling", "snell2024ttc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "IsoFLOP Curvature and Sensitivity Near the Chinchilla Minimum",
      category: "theory",
      markdown:
        "Near the compute-optimal minimum $N^*(C)$, the first derivative of $L(N, C/(6N))$ with respect to $\\ln N$ vanishes, so validation loss rises quadratically with small log-ratio perturbations: $\\Delta L \\propto (\\ln(N / N^*))^2$ [@hoffmann2022chinchilla]. This flat basin around `[0.85x, 1.15x]` explains why practitioners can adjust model size slightly for hardware tile divisibility or inference latency without paying a steep training-loss penalty, whereas extreme `3x` to `5x` misallocations incur significant wasted FLOPs.",
      formula: "\\left.\\frac{d L}{d\\ln N}\\right|_{N^*} = 0, \\quad \\Delta L \\approx \\frac{1}{2}\\alpha\\beta\\left(\\frac{A}{(N^*)^\\alpha} + \\frac{B}{(D^*)^\\beta}\\right)\\left(\\ln\\frac{N}{N^*}\\right)^2",
      citations: ["hoffmann2022chinchilla"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Cosine Learning-Rate Schedules and Chinchilla Re-Fitting",
      category: "systems",
      markdown:
        "In cosine learning-rate decay, the final `15%` to `20%` of training steps drive a sharp drop in validation loss as weight updates settle into narrow minima. When Kaplan et al. (2020) sliced early checkpoints out of a single long decay curve, those checkpoints still had high learning rates and artificially elevated loss [@kaplan2020scaling]. Hoffmann et al. (2022) demonstrated across three independent estimation methods (envelope of full-decay runs, IsoFLOP parabolic fits, and joint parametric regression) that matching decay horizon to compute budget consistently restores symmetric $N \\propto C^{0.5}, D \\propto C^{0.5}$ scaling [@hoffmann2022chinchilla].",
      formula: "\\eta(t) = \\eta_{\\min} + \\frac{1}{2}(\\eta_{\\max} - \\eta_{\\min})\\left(1 + \\cos\\frac{\\pi t}{T_{\\text{budget}}}\\right)",
      citations: ["kaplan2020scaling", "hoffmann2022chinchilla"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Inference-Optimal Overtraining Beyond the Chinchilla Frontier",
      category: "systems",
      markdown:
        "Chinchilla scaling minimizes loss for a fixed pre-training budget $C_{\\text{train}}$ alone [@hoffmann2022chinchilla]. When total lifecycle cost includes serving $D_{\\text{inf}}$ inference tokens ($C_{\\text{total}} \\approx 6ND_{\\text{train}} + 2ND_{\\text{inf}}$), the economically optimal model shrinks significantly and trains on `100` to `2000+` tokens per parameter. Over-training a compact 8B model well past its Chinchilla point costs more FLOPs once during pre-training but saves orders of magnitude in ongoing GPU serving costs.",
      formula: "C_{\\text{lifecycle}} \\approx 6 N D_{\\text{train}} + 2 N D_{\\text{inf}} \\implies D_{\\text{train}}^* \\gg 20 N \\;\\text{when } D_{\\text{inf}} \\gg D_{\\text{train}}",
      citations: ["hoffmann2022chinchilla", "kaplan2020scaling"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Coordinate Checks for Verifying muP Implementations",
      category: "systems",
      markdown:
        "Even a single forgotten scaling factor (such as an unscaled readout layer or residual multiplier) breaks muP transfer silently. Yang et al. (2022) introduced the **coordinate check** diagnostic: train tiny networks of widths `64, 128, 256, 512, 1024` for 5 to 10 steps and plot the mean absolute activation $\\mathbb{E}[|h_l|]$ of every layer against width [@yang2022mup]. Under a bug-free muP implementation, every layer's curve sits flat horizontally across widths; any upward or downward slope immediately pinpoints the mis-scaled parameter group before launching a costly run.",
      formula: "\\mathbb{E}\\bigl[|h_l(t)|\\bigr] = \\Theta(1) \\;\\text{and}\\; \\mathbb{E}\\bigl[|\\Delta h_l(t)|\\bigr] = \\Theta(1) \\;\\forall l, t",
      citations: ["yang2022mup"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Feature Learning Limit vs Neural Tangent Kernel (NTK) Limit",
      category: "theory",
      markdown:
        "Not every stable infinite-width limit is useful for deep learning. Under NTK parametrization, activations stay bounded as width grows, yet hidden representations move only $\\mathcal{O}(n^{-1/2})$ from initialization, reducing the deep network to a fixed linear kernel that cannot learn new features or transfer pre-trained embeddings [@yang2022mup]. muP uniquely achieves stability without freezing features, guaranteeing $\\Theta(1)$ representation updates at every width so wider models strictly outperform narrower ones at the same base learning rate.",
      formula: "\\|\\Delta h_{\\text{NTK}}\\|_{\\text{rms}} = \\Theta(n^{-1/2}) \\to 0, \\quad \\|\\Delta h_{\\mu\\text{P}}\\|_{\\text{rms}} = \\Theta(1)",
      citations: ["yang2022mup"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Brier Score, Log-Likelihood, and Smooth Proxy Diagnostics",
      category: "theory",
      markdown:
        "Because discrete exact-match benchmarks hide progress whenever $p^K \\approx 0$, evaluation engineers pair all-or-nothing tasks with smooth continuous metrics such as token cross-entropy, Brier score, or pass-at-$k$ probability of the correct reasoning chain [@kaplan2020scaling]. Tracking continuous log-probability of the gold answer reveals steady power-law gains several orders of magnitude of compute before exact-match accuracy visibly lifts off the floor, enabling reliable capability forecasting before spending cluster budgets.",
      formula: "\\log P_{\\text{exact}}(C) = \\sum_{t=1}^{K} \\log p_t(C) = -K \\cdot H_{\\text{step}}(C)",
      citations: ["kaplan2020scaling", "snell2024ttc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Correlated Reasoning Errors and Pass@k Recovery",
      category: "architecture",
      markdown:
        "Our simulator models independent steps via $p^K$, which gives a crisp lower-bound intuition for compounding failure. In real autoregressive reasoning, an early mistake often corrupts every subsequent token, making step errors positively correlated. Test-time compute methods such as majority voting, tree search, or verifier-guided reranking counter $p^K$ decay by drawing $M$ independent rollouts, boosting success probability to $1 - (1 - p^K)^M$ even when single-pass accuracy is modest [@snell2024ttc; @kaplan2020scaling].",
      formula: "P(\\text{pass}@M) = 1 - \\left(1 - p^K\\right)^M",
      citations: ["snell2024ttc", "kaplan2020scaling"]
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

      const maxLossVal = Math.max(4.5, result.kaplanLoss * 1.35);
      const bars = [
        { label: "Optimal Loss", short: "Opt", val: result.optimalLoss, color: PALETTE.green },
        { label: "Current Loss", short: "Cur", val: result.userLoss, color: PALETTE.orange },
        { label: "Kaplan Loss", short: "Kap", val: result.kaplanLoss, color: PALETTE.amber }
      ];

      for (const b of bars) {
        const isCapped = b.val > maxLossVal;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = ultraCompact ? "8.5px sans-serif" : isRightCompact ? "9px sans-serif" : "10px sans-serif";
        if (inlineBars) {
          const labelW = clamp(Math.floor(rw * 0.36), 62, 92);
          const barWMax = Math.max(32, rw - labelW - 6);
          const bw = b.val <= 1e-6 ? 0 : clamp((b.val / maxLossVal) * barWMax, 4, barWMax);
          ctx.fillText(`${b.short}: ${b.val.toFixed(3)}${isCapped ? " ↑" : ""}`, rx, ry);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rx + labelW + 4, ry - barH + 1, barWMax, barH);
          ctx.fillStyle = b.color;
          ctx.fillRect(rx + labelW + 4, ry - barH + 1, bw, barH);
          if (isCapped) {
            ctx.fillStyle = PALETTE.red;
            ctx.fillRect(rx + labelW + 4 + barWMax - 3, ry - barH + 1, 3, barH);
          }
        } else {
          ctx.fillText(`${b.label}: ${b.val.toFixed(3)}${isCapped ? " ↑" : ""}`, rx, ry);
          const bw = b.val <= 1e-6 ? 0 : clamp((b.val / maxLossVal) * rw, 4, rw);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rx, ry + 3, rw, barH);
          ctx.fillStyle = b.color;
          ctx.fillRect(rx, ry + 3, bw, barH);
          if (isCapped) {
            ctx.fillStyle = PALETTE.red;
            ctx.fillRect(rx + rw - 3, ry + 3, 3, barH);
          }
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
