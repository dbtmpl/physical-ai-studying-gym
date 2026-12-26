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
      body: "With a fixed budget of $C = 10^{21}$ floating-point operations (FLOPs), should you train a huge model briefly or a smaller one on more text? Each parameter uses roughly `2` FLOPs per token forward (multiply plus add) and `4` backward (input and weight gradients), totaling $C \\approx 6ND$ for $N$ parameters and $D$ tokens. An isoFLOP (\"equal compute budget\") curve sweeps splits of $N$ and $D$ at fixed $C$. On the left blue U-curve, small models underfit and token-starved large ones undertrain, putting the orange run above the green minimum. The right panel stacks green, orange, and amber bars above a draggable handle.",
      callout: "Training cost $C \\approx 6ND$ locks model size $N$ and data tokens $D$ into a fixed budget trade-off.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 2.5 }
    },
    {
      id: "intro-2",
      kicker: "Scaling Laws",
      title: "Kaplan vs Chinchilla Optimal Frontiers",
      body: "Kaplan et al. (2020) urged spending most new compute on parameters ($N \\propto C^{0.73}$, $D \\propto C^{0.27}$) because fixed schedules stopped runs before full cosine decay. Hoffmann et al. (2022) matched cosine decay to each run length and found Chinchilla scaling: grow $N$ and $D$ roughly equally ($N \\propto C^{0.5}$, $D \\propto C^{0.5}$). While their empirical rule suggests about `20` tokens per parameter, this simulator evaluates their smooth parametric fit (`5.16B` params, `322.97B` tokens at $10^{22}$ FLOPs). Compare the right bars: amber Kaplan loss sits `0.078` above green Optimal, wasting compute on undertrained weights.",
      callout: "Matched cosine decay shifts compute-optimal scaling from parameter-heavy to balanced $N$ and $D$.",
      presetPatch: { view: "isoflop", log10Flops: 22.0, paramTokenRatioScale: 2.8 }
    },
    {
      id: "intro-3",
      kicker: "Hyperparameters",
      title: "Why Standard Parametrization Breaks at Width 4096",
      body: "Tuning learning rates directly on giant frontier models is far too expensive, so teams sweep tiny width-128 proxies first. Under Standard Parametrization (SP, red dashed curve), weight scaling ignores how many neurons each layer sums. As width grows from 128 to 4096, wider sums inflate feature updates until the effective step size explodes. At base learning rate `0.04`, SP climbs from `2.22` (width 128) to `3.06` (width 1024) and diverges past width 1024 to the `>=12` ceiling. Because the safe learning rate shrinks as width doubles, SP prevents direct hyperparameter transfer.",
      callout: "Under SP, summing wider hidden vectors destabilizes updates and breaks learning-rate transfer.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 }
    },
    {
      id: "intro-4",
      kicker: "Feature Learning",
      title: "Maximal Update Parametrization (muP)",
      body: "Yang et al. (2022) solved width drift with Maximal Update Parametrization (muP, solid blue curve). Scaling hidden initialization variances and hidden-layer learning rates as $1/\\mathrm{width}$, while keeping embedding rates at $\\Theta(1)$, holds per-layer feature updates at $\\mathcal{O}(1)$ regardless of width. Here $\\mathcal{O}(1)$ means update magnitude stays flat instead of growing or vanishing as width climbs. Notice blue loss drops by `0.05` each doubling, from `2.10` (width 128) to `1.85` (width 4096) at fixed learning rate `0.04`. Tune once on a tiny proxy and transfer zero-shot to full scale.",
      callout: "muP keeps per-layer feature updates $\\mathcal{O}(1)$ so tuned learning rates transfer zero-shot.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 4 }
    },
    {
      id: "intro-5",
      kicker: "Capabilities",
      title: "Smooth Loss vs Discontinuous Emergence Cliffs",
      body: "Cross-entropy loss (surprise per next token) decays smoothly as compute rises, driving a steady green per-token accuracy curve $p$. Benchmarks, however, often score $K$-step exact match, requiring every step in a chain to be right. Multiplying independent step probabilities drops success to $p^K$, creating sharp emergence cliffs (for example, `0.5^6 = 1.6%` leaps to `0.85^6 = 37.7%`). At $K = 6$ on the right, purple exact match stays near zero below $10^{21}$ FLOPs before bending sharply upward. Together with [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder), this links decoder design directly to frontier capability scaling.",
      callout: "Compounding smooth token accuracy $p$ across $K$ steps produces sharp $p^K$ emergence cliffs.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Reaching the Chinchilla Optimal Frontier",
      body: "Start in the IsoFLOP Frontier view at a fixed budget of $C = 10^{21}$ FLOPs, where $C \\approx 6ND$ forces parameters $N$ and tokens $D$ to trade off directly. The left blue U-curve traces validation loss across model sizes, marking the compute-optimal minimum with the green dot (`1.82B` params, `91.36B` tokens, loss `2.329`). Your orange dot sits far to the right at `3.50x` the optimal parameter count, starving the model of tokens and lifting loss to `2.376`. Lower the Token/Param Ratio Scale slider (or drag the bottom-left handle) back toward `1.00` to shrink $N$ and return those FLOPs to training data. Stop inside `[0.85, 1.15]` so the orange dot lands cleanly on the green minimum.",
      tryPrompt:
        "Move Token/Param Ratio Scale down into [0.85, 1.15] so your loss meets the Chinchilla minimum.",
      presetPatch: { view: "isoflop", log10Flops: 21.0, paramTokenRatioScale: 3.5 },
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Moving along either flank of the isoFLOP parabola wastes compute: under-sized networks hit a capacity bottleneck on the left, while oversized runs exhaust their token allowance on the right. Balancing marginal returns from extra weights and extra data minimizes cross-entropy.",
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
      body: "Now compare the green Optimal Loss bar against the amber Kaplan Loss bar on the right while staying at ratio `1.00`. At $C = 10^{19.5}$ FLOPs, the two allocations barely separate: Optimal sits at `2.776` while Kaplan sits at `2.781`, a tiny gap of just `0.005`. That explains why small-scale studies easily missed the penalty of over-allocating parameters. Raise the Log10 FLOP Budget C slider from `19.5` up to `22.0` or higher to watch the cost compound at frontier scale. At `10^22` FLOPs, Kaplan climbs `0.078` above Optimal (`2.217` vs `2.139`), and by `10^23.5` the gap widens to `0.105`.",
      tryPrompt:
        "Raise Log10 FLOP Budget C from 19.5 to 22.0 or higher to see optimal vs Kaplan divergence.",
      presetPatch: { view: "isoflop", log10Flops: 19.5, paramTokenRatioScale: 1.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Budget Scaling",
          title: "Why Kaplan Overestimated Parameter Scaling",
          body: "Why did Kaplan et al. (2020) overestimate how big models should be? They ran every experiment with a fixed training horizon and learning-rate schedule, measuring validation loss before smaller models had completed cosine decay. Under that handicap, large networks appeared artificially efficient at low token counts, producing the skewed exponent $N \\propto C^{0.73}$ ($D \\propto C^{0.27}$). When Hoffmann et al. (2022) tuned cosine decay strictly to each run's compute budget, parameters and tokens balanced evenly ($N \\propto C^{0.5}, D \\propto C^{0.5}$), lowering loss at every large scale.",
          callout: "Watch the loss gap between Chinchilla and Kaplan widen at higher FLOP budgets."
        }
      ],
      visibleControls: ["view", "log10Flops", "paramTokenRatioScale"],
      visibleLayers: ["isoflop"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Because Kaplan's parameter exponent ($0.73$) exceeds Chinchilla's balanced scaling ($\\approx 0.50$), every decade of added compute leaves Kaplan runs progressively more token-starved. That widening data deficit magnifies the validation-loss gap on the right bar chart.",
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
      body: "Switch to the muP & Emergence view, where the left panel tracks validation loss across widths `128` to `4096` at base learning rate `0.04`. Notice why tuning on a width-128 proxy misleads under Standard Parametrization (SP, red dashed curve): loss starts calmly at `2.22`, rises to `3.06` at width `1024`, then explodes past the `>=12` divergence ceiling at widths `2048` and `4096`. Flip Maximal Update Param (muP) on to rescale hidden updates inversely with width. Watch the solid blue muP curve hold steady across the entire plot, improving from `2.10` at width `128` down to `1.85` at width `4096`. That confirms the proxy learning rate transfers cleanly without re-tuning.",
      tryPrompt:
        "Enable Maximal Update Param (muP) at Base Learning Rate 0.04 to stabilize width 4096.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: false, taskStepsK: 4 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hyperparameter Transfer",
          title: "Zero-Shot Learning Rate Transfer Across Width",
          body: "Balancing parameters and tokens solves half of scaling; you still need a stable learning rate without costly full-width sweeps. Under Standard Parametrization (SP), hidden layers sum more inputs as width grows, blowing up updates unless you shrink the learning rate by hand. Maximal Update Parametrization (muP) scales hidden initialization variances and hidden learning rates as $1/\\mathrm{width}$, keeping embedding rates at $\\Theta(1)$. That holds per-layer feature updates $\\mathcal{O}(1)$ across every hidden dimension. Thus the learning rate tuned on a tiny width-128 proxy transfers zero-shot to width 4096.",
          callout: "Toggle muP on to eliminate divergence in wide networks."
        }
      ],
      visibleControls: ["view", "baseLr", "useMuP", "taskStepsK"],
      visibleLayers: ["mup"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Rescaling hidden weight steps by $1/\\mathrm{width}$ cancels the extra fan-in dimensions summed during matrix multiplication. This maintains uniform feature evolution independent of layer size, eliminating the divergence seen along the dashed red SP trajectory.",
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
      body: "Focus on the right panel of the muP & Emergence view, which plots smooth per-token accuracy $p$ (green) against $K$-step exact-match accuracy (purple) from $10^{18}$ to $10^{24}$ FLOPs. Starting at `K = 1`, the dashed purple curve lies directly on top of green because a one-step task requires only a single right answer (`48.0%` at $10^{21}$). Why do benchmarks suddenly seem to \"wake up\" at scale? Raise Task Complexity K from `1` up to `6` or higher to chain multiple dependent predictions together. Watch the purple curve drop flat near zero (`1.2%` at $10^{21}$) before bending steeply upward toward `21.7%` at $10^{24}$, driven entirely by $p^K$ compounding.",
      tryPrompt:
        "Raise Task Complexity K from 1 to 6 or higher to sharpen the exact-match emergence knee.",
      presetPatch: { view: "mup_emergence", baseLr: 0.04, useMuP: true, taskStepsK: 1 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Capabilities",
          title: "Smooth Per-Token Loss vs Nonlinear Task Metrics",
          body: "Debates about sudden \"emergent abilities\" in large language models often hinge on the scoring rule rather than a hidden discontinuity inside the weights. Cross-entropy loss and single-token accuracy $p$ improve smoothly as compute rises across orders of magnitude. Yet exact-match tasks require every single step in a $K$-step reasoning chain to be right, multiplying success probabilities into $p^K$. Even modest step-level gains create dramatic cliffs once $K$ is large: moving from `p = 0.50` to `p = 0.85` at `K = 6` lifts exact match from `1.6%` to `37.7%`.",
          callout: "Watch the purple exact-match curve separate into a sharp emergence knee."
        }
      ],
      visibleControls: ["view", "taskStepsK", "useMuP", "baseLr"],
      visibleLayers: ["emergence"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Raising any fractional probability $p$ below one to a larger exponent $K$ compresses low-compute scores aggressively toward zero. Once smooth power-law scaling lifts token reliability high enough, the compounded metric rebounds rapidly, mimicking a phase transition.",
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
