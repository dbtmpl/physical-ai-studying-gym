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
      body: "Imagine studying for a high-stakes exam with only 100 hours on the clock: should you build a giant stack of flashcards you barely have time to read, or smaller notes you master deeply? Training a language model faces the exact same choice under a fixed **FLOP budget** $C$, where one **FLOP** is a single floating-point multiply or add on a GPU. Each trainable weight (**parameter**) costs roughly `2` FLOPs per token in the forward pass and `4` FLOPs in the backward pass, giving $C \\approx 6ND$ for $N$ parameters and $D$ training tokens.\n\nAn **isoFLOP** (\"equal compute\") curve holds $C$ fixed (here $10^{21}$ FLOPs) and sweeps every split between $N$ and $D$. On the left panel, the blue U-shaped curve plots validation loss (vertical axis, lower is better) against log parameter count $N$ (horizontal axis), with a green dot at the optimal minimum, an orange dot at your current split, and a draggable ratio handle below. Tiny models underfit on the left wall while oversized models starve for tokens on the right wall. On the right panel, horizontal bars compare green **Optimal Loss**, orange **Current Loss**, and amber legacy **Kaplan Loss**, setting up Slide 2's comparison of scaling laws.",
      callout:
        "Because training cost obeys $C \\approx 6ND$, a fixed FLOP budget locks model size $N$ and token count $D$ onto a U-shaped validation-loss frontier.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 2.5 }
    },
    {
      id: "intro-2",
      kicker: "Scaling Laws",
      title: "Kaplan vs Chinchilla Optimal Frontiers",
      body: "Slide 1 showed that every fixed compute budget $C$ has one sweet-spot split between model size $N$ and training data $D$. Now we scale the budget tenfold to $C = 10^{22}$ FLOPs and ask how that green optimal dot moves. A **scaling law** predicts the best allocation as power laws $N \\propto C^a$ and $D \\propto C^b$, where exponents $a$ and $b$ add up to one.\n\nEarly work by Kaplan et al. (2020) urged spending most extra compute on parameters ($N \\propto C^{0.73}, D \\propto C^{0.27}$). Why did they overestimate model size? They ran every experiment on a fixed learning-rate schedule, measuring smaller models before their cosine decay had finished, an experimental artifact that made giant undertrained models look artificially efficient. Hoffmann et al. (2022) matched cosine decay strictly to each run's length and discovered **Chinchilla scaling**: grow parameters and tokens roughly equally ($N \\propto C^{0.5}, D \\propto C^{0.5}$, near `20` tokens per parameter, with our smooth parametric curve choosing `5.16B` params and `322.97B` tokens at $10^{22}$ FLOPs). Look at the right bars: amber Kaplan loss sits `0.078` above green Optimal, wasting compute on undertrained weights. Next, we see why making a model wider also breaks standard learning-rate rules.",
      callout:
        "Matching cosine decay to each run length shifts compute-optimal scaling from parameter-heavy ($C^{0.73}$) to balanced $N$ and $D$ ($C^{0.5}$).",
      presetPatch: { view: "isoflop", log10Flops: 22.0, paramTokenRatioScale: 2.8 }
    },
    {
      id: "intro-3",
      kicker: "Hyperparameters",
      title: "Why Standard Parametrization Breaks at Width 4096",
      body: "Slides 1 and 2 showed how to choose parameter count $N$ and tokens $D$, yet training still fails if you pick the wrong learning rate. Sweeping learning rates directly on a massive frontier model would burn millions of dollars, so engineers test learning rates on a tiny width-128 proxy network first. **Standard Parametrization (SP)** is the default deep-learning rule that initializes weights and applies one shared learning rate regardless of how wide each layer becomes.\n\nWe now switch to the **muP & Emergence** view. On the left panel, the horizontal axis doubles layer width from `128` to `4096` while the vertical log axis plots validation loss at fixed base learning rate `0.04`, with a draggable learning-rate handle below. Why does the red dashed **SP** curve shoot upward? As layer width grows, each neuron sums more incoming products, inflating feature updates until the effective step size explodes. Loss climbs from `2.22` at width `128` to `3.06` at width `1024`, then slams past the red `>=12` divergence ceiling at widths `2048` and `4096`. Because SP's safe learning rate drifts as width changes, small-proxy tuning fails to transfer. Slide 4 shows how to fix that drift cleanly.",
      callout:
        "Under Standard Parametrization, wider layers sum more incoming terms and blow up feature updates, breaking learning-rate transfer across width.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "intro-4",
      kicker: "Feature Learning",
      title: "Maximal Update Parametrization (muP)",
      body: "Slide 3 exposed why a learning rate tuned on a tiny width-128 proxy diverges when copied to width `4096` under Standard Parametrization. **Maximal Update Parametrization (muP)** solves width drift with a width-aware coordinate rule so every neuron's activations evolve at the same steady magnitude at any layer width. Instead of keeping one fixed recipe, muP scales hidden-layer initialization variances and hidden-layer learning rates inversely with width ($1/\\mathrm{width}$), while holding input embedding learning rates constant at $\\Theta(1)$.\n\nWhy does that simple rescaling work so well? Dividing hidden weight updates by width cancels the extra fan-in terms summed inside matrix multiplies, keeping per-layer feature changes at steady order $\\mathcal{O}(1)$ (neither exploding nor freezing as width grows). Look at the solid blue **muP** curve on the left panel at the exact same `0.04` learning rate where red SP diverged: loss drops steadily by `0.05` with every width doubling, from `2.10` at width `128` down to `1.85` at width `4096`. Teams can tune hyperparameters once on a cheap proxy and transfer zero-shot to full scale. Next, Slide 5 looks at the right panel to see why smooth loss gains can look like sudden capability jumps.",
      callout:
        "Scaling hidden updates by $1/\\mathrm{width}$ keeps feature learning $\\mathcal{O}(1)$ across width, enabling zero-shot learning-rate transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 4 }
    },
    {
      id: "intro-5",
      kicker: "Capabilities",
      title: "Smooth Loss vs Discontinuous Emergence Cliffs",
      body: "Across Slides 1 through 4, validation **cross-entropy loss** (average next-token surprise) improved smoothly with compute and width. Why, then, do large language models sometimes look completely broken on a benchmark until a sudden \"emergent\" jump appears at huge scale? Look at the right panel (\"Capability Emergence\"), which plots accuracy from `0.0` to `1.0` across log compute from $10^{18}$ to $10^{24}$ FLOPs: solid green tracks single-token accuracy $p$, while purple tracks $K$-step exact-match accuracy (here $K = 6$).\n\nNotice the distinction between smooth model improvement and an evaluation-metric artifact. Single-token accuracy $p$ climbs steadily along the green curve with no sudden phase transition inside the weights. Multi-step exact-match benchmarks, however, award credit only when every single step in a $K$-step reasoning chain is correct, multiplying probabilities into $p^K$. Lifting $p$ smoothly from `0.50` to `0.85` catapults $p^6$ from `1.6%` to `37.7%`, making the purple curve hug zero below $10^{21}$ FLOPs before bending sharply upward. Together with [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.3](#lab=distributed-5d-parallelism-zero-fsdp), this links architecture, compute planning, and evaluation. Now take the controls to explore each scaling law directly.",
      callout:
        "Multiplying smooth single-token accuracy $p$ across $K$ dependent steps turns gradual loss improvements into sharp $p^K$ emergence cliffs.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Reaching the Chinchilla Optimal Frontier",
      body: "You are in the IsoFLOP Frontier view at a fixed compute budget of $C = 10^{21}$ FLOPs, where $C \\approx 6ND$ forces model size $N$ and training tokens $D$ to trade off directly. The left blue U-curve traces validation loss across parameter counts, marking the compute-optimal valley floor with the green dot (`1.82B` params, `91.36B` tokens, loss `2.329`).\n\nRight now, your orange run sits far up the right flank (`3.50x` too many parameters for its data allowance), leaving its weights token-starved and lifting validation loss to `2.376`. Use the ratio slider or the bottom-left handle to shift compute back from parameters into training tokens until the orange dot settles cleanly onto the green Chinchilla minimum.",
      tryPrompt:
        "Rebalance parameters and training tokens under this fixed compute budget so the orange run settles onto the green Chinchilla minimum.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 3.5 },
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just located the compute-optimal point on an isoFLOP frontier. Along either slope of the U-curve, marginal returns go out of balance: shrinking parameters too far hits a capacity ceiling on the left, while building an oversized model starves it of tokens on the right. Balancing both terms equalizes marginal loss reduction per FLOP spent on weights versus data.",
      takeaway:
        "Compute-optimal training balances parameters and training tokens evenly around the valley floor of the isoFLOP curve.",
      goal: {
        prompt:
          "Eliminate token-starvation waste by moving the orange current run into the green compute-optimal valley.",
        hint: "Your model currently has far too many parameters for its fixed FLOP budget; lower the Token/Param Ratio Scale toward `1.0x` so the orange dot meets the green dot.",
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
          "Double parameters $N$ while keeping training tokens $D$ completely fixed.",
          "Multiply both parameters $N$ and training tokens $D$ by roughly $\\sqrt{2} \\approx 1.41\\times$.",
          "Keep parameters $N$ fixed and quadruple training tokens $D$.",
          "Halve parameters $N$ so the ratio stays below `2` tokens per parameter."
        ],
        correctIndex: 1,
        hint: "Check how $C = 6ND$ behaves when $N \\propto C^{0.5}$ and $D \\propto C^{0.5}$.",
        explanation:
          "Under balanced Chinchilla exponents ($a \\approx 0.5, b \\approx 0.5$), doubling $C$ scales both $N$ and $D$ by $2^{0.5} \\approx 1.41\\times$, preserving their optimal token-to-parameter ratio."
      }
    },
    {
      id: "step-2",
      title: "Outperforming Kaplan at Scale",
      body: "Step 1 matched the optimal ratio at one budget; now see why small experiments hid the cost of legacy scaling laws. At $C = 10^{19.5}$ FLOPs on the right bar chart, green **Optimal Loss** (`2.776`) and amber **Kaplan Loss** (`2.781`) are almost indistinguishable, separated by just `0.005`. That tiny gap explains why modest-scale sweeps easily missed how costly parameter-heavy rules become.\n\nKeep your allocation balanced and expand the compute budget upward into the frontier regime. Watch how the amber Kaplan bar pulls steadily further past the green Optimal bar as every decade of compute widens Kaplan's token deficit.",
      tryPrompt:
        "Scale the total FLOP budget into the frontier regime so the validation-loss penalty of legacy Kaplan scaling grows clearly larger than `0.07` above Chinchilla Optimal.",
      presetPatch: { view: "isoflop", log10Flops: 19.5, paramTokenRatioScale: 1.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Budget Scaling",
          title: "Why Kaplan Overestimated Parameter Scaling",
          body: "In Step 1 you saw how moving off the valley floor at fixed compute wastes FLOPs. Why, then, did Kaplan et al. (2020) originally recommend putting far more compute into parameters ($N \\propto C^{0.73}$) than tokens ($D \\propto C^{0.27}$)? Their study trained models under a fixed step horizon and learning-rate schedule, evaluating smaller models before full cosine decay finished.\n\nThat schedule mismatch penalized smaller models and tilted the fitted curve toward oversized networks. When Hoffmann et al. (2022) matched cosine decay strictly to every compute budget, parameters and tokens scaled symmetrically ($N \\propto C^{0.5}, D \\propto C^{0.5}$). At tiny budgets both recipes look similar, yet as compute grows by orders of magnitude, Kaplan's token shortage compounds rapidly.",
          callout:
            "As total FLOPs climb across decades, Kaplan's parameter-heavy exponent ($0.73$) leaves models increasingly token-starved."
        }
      ],
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just watched a small exponent error compound into a major frontier-scale penalty. Because Kaplan allocates parameters as $C^{0.73}$ instead of $C^{0.50}$, every extra order of magnitude in compute starves the model of tokens by another factor of $10^{0.23} \\approx 1.7\\times$. That widening data deficit opens a gap exceeding `0.078` loss units at $10^{22}$ FLOPs and `0.105` at $10^{23.5}$ FLOPs.",
      takeaway:
        "Even a small scaling-exponent bias compounds into large validation-loss waste when extrapolated to frontier compute budgets.",
      goal: {
        prompt:
          "Scale the compute budget into the frontier regime where legacy Kaplan scaling incurs at least a `0.07` validation-loss penalty over Chinchilla Optimal.",
        hint: "Raise the Log10 FLOP Budget C slider by several orders of magnitude and compare the green Optimal Loss bar against the amber Kaplan Loss bar.",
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
          "Why did modern inference-heavy open models (such as 7B to 8B models trained on 15T tokens) intentionally train far past the Chinchilla `20` tokens-per-parameter frontier?",
        options: [
          "Because Chinchilla scaling breaks down whenever a model exceeds 1B parameters.",
          "Because Chinchilla minimizes training compute alone, whereas over-training a smaller model reduces long-term inference serving cost.",
          "Because training past 20 tokens per parameter reduces training FLOPs to zero.",
          "Because Kaplan scaling proved that smaller models cannot use cosine decay."
        ],
        correctIndex: 1,
        hint: "Distinguish one-time pre-training FLOPs from millions of downstream inference queries.",
        explanation:
          "Chinchilla optimizes validation loss per training FLOP. When a model will serve billions of inference requests, teams deliberately spend extra training FLOPs on more tokens so a smaller, cheaper-to-serve model reaches high quality."
      }
    },
    {
      id: "step-3",
      title: "Stabilizing Width with muP",
      body: "In the **muP & Emergence** view, inspect the left panel tracking validation loss across layer widths `128` to `4096` at base learning rate `0.04`. Notice why tuning on a cheap width-128 proxy misleads under **Standard Parametrization (SP, red dashed curve)**: loss starts calmly at `2.22`, deteriorates to `3.06` at width `1024`, and explodes past the red `>=12` divergence ceiling at widths `2048` and `4096`.\n\nInstead of shrinking the learning rate by guesswork at every new width, we want the proxy learning rate itself to stay optimal all the way to width `4096`. Change the parametrization rule so hidden updates rescale cleanly with layer width and solid blue loss decreases smoothly as the network widens.",
      tryPrompt:
        "Eliminate wide-layer divergence at this aggressive proxy learning rate so validation loss decreases monotonically from width `128` to width `4096`.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hyperparameter Transfer",
          title: "Zero-Shot Learning Rate Transfer Across Width",
          body: "Steps 1 and 2 balanced model size against data tokens, yet scaling up width still fails if your learning rate blows up. Under **Standard Parametrization (SP)**, widening a hidden layer increases the number of terms summed by each neuron, inflating feature updates unless you manually re-tune a smaller learning rate at every scale.\n\n**Maximal Update Parametrization (muP)** removes that trial-and-error cost by scaling hidden-layer initialization variances and hidden learning rates as $1/\\mathrm{width}$ while keeping embedding learning rates at $\\Theta(1)$. That holds per-layer feature updates at $\\mathcal{O}(1)$ across every width so a learning rate tuned on a tiny width-128 proxy transfers zero-shot to width `4096`.",
          callout:
            "Width-aware $1/\\mathrm{width}$ hidden scaling holds feature updates steady so small-proxy learning rates transfer zero-shot."
        }
      ],
      visibleControls: ["view", "baseLr", "useMuP", "taskStepsK"],
      visibleLayers: ["mup"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just unlocked zero-shot hyperparameter transfer across a 32x jump in model width. Scaling hidden weight steps inversely with layer width cancels the extra fan-in sum inside every matrix multiplication. As a result, feature evolution stays invariant to layer size, turning red SP divergence (`>=12`) into steady blue improvement from `2.10` down to `1.85`.",
      takeaway:
        "Maximal Update Parametrization keeps feature updates width-invariant so learning rates tuned on tiny proxies transfer zero-shot.",
      goal: {
        prompt:
          "Stabilize wide-network training at the proxy learning rate so width-4096 loss improves below width-128 loss instead of diverging.",
        hint: "Switch the parametrization toggle from Standard Parametrization to width-aware Maximal Update Parametrization.",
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
          "Under Maximal Update Parametrization (muP) with Adam, what happens to the optimal hidden-layer learning rate if you quadruple layer width from `512` to `2048`?",
        options: [
          "The hidden-layer learning rate scales down by $1/4$ automatically via muP rules, while the base proxy learning rate stays unchanged.",
          "Both embedding and hidden-layer learning rates must quadruple to match the wider matrix.",
          "The optimal base learning rate drops to zero so weights stop updating.",
          "Hidden-layer initialization variance must increase by a factor of `16`."
        ],
        correctIndex: 0,
        hint: "Recall how muP separates a shared base hyperparameter from per-layer $1/\\mathrm{width}$ scaling factors.",
        explanation:
          "In muP, you keep the tuned base learning rate fixed from the small proxy and automatically scale hidden-layer step sizes by $1/\\mathrm{width}$, cutting hidden LR by $4\\times$ when width quadruples so feature updates remain $\\mathcal{O}(1)$."
      }
    },
    {
      id: "step-4",
      title: "Sharpening Emergence Knees",
      body: "Focus on the right panel of the **muP & Emergence** view, which plots smooth single-token accuracy $p$ (solid green) against $K$-step exact-match accuracy (purple) across compute from $10^{18}$ to $10^{24}$ FLOPs. Right now, the task requires only one step (`K = 1`), so the dashed purple curve lies directly on top of the green curve (`48.0%` at $10^{21}$ FLOPs).\n\nWhy do real reasoning benchmarks suddenly appear to \"wake up\" only at frontier scale even when training loss falls smoothly? Increase the multi-step reasoning chain length until compounding per-step errors flatten low-compute exact match near zero (`~1%` at $10^{21}$ FLOPs) and carve out a dramatic upward emergence knee at high compute.",
      tryPrompt:
        "Extend the multi-step reasoning chain length until compounding probabilities pull the purple exact-match curve far below green token accuracy and create a steep emergence knee.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 1 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Capabilities",
          title: "Smooth Per-Token Loss vs Nonlinear Task Metrics",
          body: "Steps 1 through 3 showed that validation loss improves smoothly and predictably when compute and width are scaled properly. Why, then, do benchmark plots often show flat zero scores followed by sudden \"emergent\" leaps? Often the surprise comes from the scoring rule rather than a hidden discontinuity inside the model.\n\nCross-entropy loss and single-token reliability $p$ improve steadily with compute. Yet an exact-match benchmark demands that every single step in a $K$-step reasoning chain be right, multiplying success into $p^K$. Moving smoothly from `p = 0.50` to `p = 0.85` at `K = 6` turns `1.6%` into `37.7%`, producing a sharp knee purely from compounding.",
          callout:
            "Compounding smooth per-token reliability across $K$ dependent steps creates sharp $p^K$ knees on exact-match benchmarks."
        }
      ],
      visibleControls: ["view", "taskStepsK", "useMuP", "baseLr"],
      visibleLayers: ["emergence"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just reproduced an apparent emergence cliff without changing the model's smooth learning curve at all. Raising any fractional probability $p < 1$ to a larger power $K$ crushes modest low-compute accuracy near zero. Once smooth power-law scaling lifts token reliability into a high-confidence regime, $p^K$ rebounds steeply, mimicking a discontinuous phase transition.",
      takeaway:
        "Multi-step exact-match metrics produce sharp capability cliffs even when underlying cross-entropy loss decays smoothly.",
      goal: {
        prompt:
          "Create a long multi-step reasoning chain where compounding errors suppress low-compute exact match near zero and form a sharp emergence knee.",
        hint: "Raise Task Complexity K until at least six dependent steps must all succeed in sequence, pulling the purple curve cleanly away from green token accuracy.",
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
          "Because cross-entropy loss jumped discontinuously to zero at that exact parameter count.",
          "Because requiring all `8` sequential steps to succeed raises token accuracy to the 8th power ($0.6^8 \\approx 0.017$ vs $0.9^8 \\approx 0.430$).",
          "Because muP disables gradients on the first 7 steps below $10^{22}$ FLOPs.",
          "Because GPU floating-point rounding snaps probabilities below `0.65` to exact zero."
        ],
        correctIndex: 1,
        hint: "Evaluate $0.6^8$ versus $0.9^8$ to see how exponentiation amplifies smooth gains.",
        explanation:
          "Exponentiating per-step reliability $p$ to $p^K$ compresses low scores tightly toward zero and amplifies gains once $p$ approaches one, creating a sharp cliff from smooth underlying progress."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "FLOP Accounting",
      kicker: "Compute Budgets",
      question:
        "Why does standard dense Transformer training cost roughly $C \\approx 6ND$ floating-point operations for $N$ parameters and $D$ tokens?",
      options: [
        "Because forward and backward passes each use `1` FLOP per parameter per token, totaling `2ND`.",
        "Because forward propagation uses `2` FLOPs per weight (multiply-add) and the backward pass uses `2` more, totaling `4ND`.",
        "Because each token costs about `2` FLOPs per parameter in the forward pass and `4` FLOPs in the backward pass (input and weight gradients), totaling `6ND`.",
        "Because AdamW optimizer updates dominate compute at `12` FLOPs per parameter per token."
      ],
      correctIndex: 2,
      hint: "Add multiply-add FLOPs for the forward pass plus both activation-gradient and weight-gradient matrix multiplies in backward.",
      explanation:
        "Each weight executes one multiply and one add (`2` FLOPs) per token forward, and twice as many (`4` FLOPs) during backpropagation to compute both activation gradients and weight gradients, totaling $C \\approx 6ND$."
    },
    {
      id: "quiz-2",
      title: "Scaling Exponents",
      kicker: "Kaplan vs Chinchilla",
      question:
        "What experimental flaw led Kaplan et al. (2020) to recommend parameter-heavy scaling ($N \\propto C^{0.73}$) compared with Chinchilla's balanced law ($N \\propto C^{0.50}, D \\propto C^{0.50}$)?",
      options: [
        "Kaplan trained exclusively on images rather than text tokens.",
        "Kaplan evaluated runs under a fixed learning-rate schedule before smaller models finished cosine decay, making oversized models look artificially stronger.",
        "Kaplan used Maximal Update Parametrization while Chinchilla used Standard Parametrization.",
        "Chinchilla omitted all embedding parameters from its compute budget."
      ],
      correctIndex: 1,
      hint: "Think about what happens to a smaller model's validation loss if its learning rate has not yet decayed to zero.",
      explanation:
        "Because Kaplan et al. did not match cosine decay length to each compute budget, smaller models were evaluated mid-decay. Matching cosine schedules shifted the compute-optimal rule to roughly equal scaling of $N$ and $D$."
    },
    {
      id: "quiz-3",
      title: "IsoFLOP Allocation",
      kicker: "Frontiers",
      question:
        "On a single IsoFLOP curve holding compute $C$ constant, why does validation loss rise sharply on both the far left and the far right?",
      options: [
        "Too few parameters on the left cause capacity underfitting, while too many parameters on the right starve the model of training tokens.",
        "Left-side runs exceed GPU HBM capacity while right-side runs exceed network bandwidth.",
        "Learning rates automatically diverge whenever parameters fall below `1B`.",
        "Exact-match accuracy forces every IsoFLOP curve to be strictly parabolic regardless of data."
      ],
      correctIndex: 0,
      hint: "Trace what happens to $D = C / (6N)$ as you push $N$ toward very small versus very large values.",
      explanation:
        "Holding $C = 6ND$ constant means tiny $N$ lacks capacity to fit the distribution ($A/N^\\alpha$ dominates), while huge $N$ shrinks $D$ so weights are severely undertrained ($B/D^\\beta$ dominates)."
    },
    {
      id: "quiz-4",
      title: "muP Transfer",
      kicker: "Maximal Update",
      question:
        "How does Maximal Update Parametrization (muP) eliminate expensive full-scale learning-rate sweeps when widening a Transformer?",
      options: [
        "It cuts total training FLOPs in half by skipping backpropagation through hidden layers.",
        "It forces every wide layer to stay frozen at its random initialization (NTK kernel regime).",
        "It guarantees zero validation loss on any dataset once width passes `2048`.",
        "It scales hidden initialization variances and hidden learning rates inversely with width so feature updates stay $\\mathcal{O}(1)$ and proxy learning rates transfer zero-shot."
      ],
      correctIndex: 3,
      hint: "Think about what causes updates to blow up as wider hidden vectors sum more inputs.",
      explanation:
        "Scaling hidden weight updates by $1/\\mathrm{width}$ cancels fan-in growth and preserves width-invariant feature learning, allowing a learning rate tuned on a tiny proxy to transfer directly to giant widths."
    },
    {
      id: "quiz-5",
      title: "Emergence Metrics",
      kicker: "Capabilities",
      question:
        "When evaluating frontier LLMs across compute scales, why can a capability look absent below $10^{21}$ FLOPs and then jump steeply even though cross-entropy loss decays smoothly?",
      options: [
        "Because batch size doubles automatically past $10^{21}$ FLOPs.",
        "Because nonlinear all-or-nothing metrics like $K$-step exact match raise smooth per-step accuracy $p$ to the $K$-th power, creating a steep knee.",
        "Because AdamW turns off weight decay once validation loss drops below `2.0`.",
        "Because attention head dimension switches from `64` to `128` mid-run."
      ],
      correctIndex: 1,
      hint: "Compare how smooth $p$ behaves against $p^K$ when $K = 6$ or $K = 10$.",
      explanation:
        "All-or-nothing multi-step metrics compound token-level probabilities as $p^K$, suppressing low-compute scores near zero and amplifying gradual reliability gains into a sharp upward knee."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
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
