import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeSparseMoeRouting } from "../../sim/llmSystemsArchCore";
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

export interface LabL5Sim {
  view: "counts" | "heatmap";
  numExperts: number;
  topK: number;
  auxAlpha: number;
  capacityFactor: number;
  routerTemp: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "counts",
  numExperts: 8,
  topK: 2,
  auxAlpha: 0.0,
  capacityFactor: 1.25,
  routerTemp: 1.0
};

function toSimParams(params: LabParams): LabL5Sim {
  const viewRaw = String(params.view ?? "counts");
  const view: "counts" | "heatmap" = viewRaw === "heatmap" ? "heatmap" : "counts";
  const numExperts = Number(params.numExperts ?? 8) === 4 ? 4 : 8;
  const topK = Number(params.topK ?? 2) === 1 ? 1 : 2;
  const auxAlpha = clamp(Number(params.auxAlpha ?? 0.0), 0.0, 1.0);
  const capacityFactor = clamp(Number(params.capacityFactor ?? 1.25), 0.75, 2.0);
  const routerTemp = clamp(Number(params.routerTemp ?? 1.0), 0.3, 2.5);
  const lastParamsKey = `${view}|${numExperts}|${topK}|${auxAlpha.toFixed(2)}|${capacityFactor.toFixed(2)}|${routerTemp.toFixed(2)}`;
  return { view, numExperts, topK, auxAlpha, capacityFactor, routerTemp, lastParamsKey };
}

function syncSimWithParams(sim: LabL5Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL5Inspector: React.FC<LabInspectorProps<LabL5Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "counts", label: "Counts & Gauges" },
        { key: "heatmap", label: "Routing Heatmap" }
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
      { style: { display: "flex", gap: "6px" } },
      [
        { key: 4, label: "4 Experts" },
        { key: 8, label: "8 Experts" }
      ].map((n) =>
        React.createElement(
          "button",
          {
            key: n.key,
            onClick: () => setParam("numExperts", n.key),
            style: {
              flex: 1,
              padding: "5px 8px",
              borderRadius: "6px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.numExperts === n.key ? PALETTE.purple : PALETTE.soft,
              color: p.numExperts === n.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          n.label
        )
      )
    ),
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: 1, label: "Top-1 (Switch)" },
        { key: 2, label: "Top-2 MoE" }
      ].map((k) =>
        React.createElement(
          "button",
          {
            key: k.key,
            onClick: () => setParam("topK", k.key),
            style: {
              flex: 1,
              padding: "5px 8px",
              borderRadius: "6px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.topK === k.key ? PALETTE.orange : PALETTE.soft,
              color: p.topK === k.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          k.label
        )
      )
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Aux Load Alpha: ${p.auxAlpha.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 1.0,
        step: 0.1,
        value: p.auxAlpha,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("auxAlpha", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Capacity Factor: ${p.capacityFactor.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.75,
        max: 2.0,
        step: 0.25,
        value: p.capacityFactor,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("capacityFactor", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Router Temperature: ${p.routerTemp.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.3,
        max: 2.5,
        step: 0.1,
        value: p.routerTemp,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("routerTemp", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labL5SparseMoeRoutingHybrids: LabDefinition<LabL5Sim> = {
  slug: "sparse-moe-routing-hybrids",
  code: "L.5",
  pillarId: "pillar6_llm",
  title: "Sparse Mixture-of-Experts, Load Balancing & Hybrid Layers",
  shortTitle: "Sparse MoE & Routing",
  subtitle: "Explore conditional computation, Switch Transformer load-balancing auxiliary loss, expert capacity buffers, and routing entropy.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "moe-router",
  controlsSummary: "Tune auxiliary load alpha, capacity factor, top-k selection, and router temperature across bar counts and heatmaps.",
  landmarkPapers: ["fedus2022switch", "hoffmann2022chinchilla", "jang2017gumbel"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL5Sim => toSimParams(params),
  resetSim: (sim: LabL5Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "moe-collapse",
      label: "Routing Collapse",
      description: "Unbalanced router assigns nearly all tokens to a single expert, creating severe imbalance and high drop rate.",
      params: { view: "counts", numExperts: 8, topK: 2, auxAlpha: 0.0, capacityFactor: 0.75, routerTemp: 0.5 }
    },
    {
      id: "moe-balanced",
      label: "Balanced Routing",
      description: "Auxiliary load balancing enforces equal expert utilization and near-zero dropped tokens.",
      params: { view: "counts", numExperts: 8, topK: 2, auxAlpha: 0.8, capacityFactor: 1.5, routerTemp: 1.0 }
    },
    {
      id: "moe-switch-top1",
      label: "Switch Top-1 MoE",
      description: "Top-1 routing halves active FLOPs per token while maintaining high model capacity.",
      params: { view: "counts", numExperts: 8, topK: 1, auxAlpha: 0.2, capacityFactor: 1.25, routerTemp: 1.0 }
    },
    {
      id: "moe-tight-cap",
      label: "Tight Capacity Buffer",
      description: "Restricted capacity factor squeezes expert buffers and triggers token dropping.",
      params: { view: "counts", numExperts: 8, topK: 2, auxAlpha: 0.1, capacityFactor: 0.75, routerTemp: 1.2 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Counts & Gauges", value: "counts" },
        { label: "Routing Heatmap", value: "heatmap" }
      ]
    },
    {
      kind: "slider",
      key: "auxAlpha",
      label: "Aux Load Alpha",
      min: 0.0,
      max: 1.0,
      step: 0.1
    },
    {
      kind: "segment",
      key: "topK",
      label: "Top-K Routing",
      options: [
        { label: "Top-1", value: "1" },
        { label: "Top-2", value: "2" }
      ]
    },
    {
      kind: "slider",
      key: "capacityFactor",
      label: "Capacity Factor",
      min: 0.75,
      max: 2.0,
      step: 0.25
    },
    {
      kind: "slider",
      key: "routerTemp",
      label: "Router Temperature",
      min: 0.3,
      max: 2.5,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "counts") === "heatmap"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Conditional Computation",
      title: "Decoupling Model Parameters from FLOPs",
      body: "Standard dense transformers activate every parameter for every token. Mixture-of-Experts route each token to a sparse subset of expert FFN blocks, scaling parameter count massively while keeping active FLOPs per token constant.",
      callout: "Scale parameters without paying full compute costs per token.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 }
    },
    {
      id: "intro-2",
      kicker: "Token Gating",
      title: "Top-K Token-to-Expert Routing",
      body: "A lightweight router network computes softmax routing probabilities over available experts. Selecting the top-$k$ highest scoring experts per token ensures sparsity and efficient hardware utilization.",
      callout: "Top-k gating routes tokens to specialized feed-forward subnetworks.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 1 }
    },
    {
      id: "intro-3",
      kicker: "Routing Pathology",
      title: "The Routing Collapse Feedback Loop",
      body: "Without intervention, routers suffer from self-reinforcing feedback loops where early gradients favor a few popular experts. Other experts starve, wasting capacity and degrading model representation quality.",
      callout: "Unbalanced routers lead to dead experts and routing collapse.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 0.75, topK: 2 }
    },
    {
      id: "intro-4",
      kicker: "Auxiliary Loss",
      title: "Switch Transformer Load-Balancing Loss",
      body: "To prevent collapse, Switch Transformers add an auxiliary loss proportional to the dot product of routing probability $P_i$ and fraction of tokens $f_i$ dispatched to each expert: $\\mathcal{L}_{aux} = N \\sum_i f_i P_i$.",
      callout: "Auxiliary loss penalizes skewed routing distributions and forces uniform load.",
      presetPatch: { view: "counts", auxAlpha: 0.8, capacityFactor: 1.5, topK: 2 }
    },
    {
      id: "intro-5",
      kicker: "Hardware Buffers",
      title: "Expert Capacity & Hybrid Architectures",
      body: "Hardware execution requires fixed buffer allocations per expert. When tokens exceed capacity factor, overflow tokens are dropped. Modern architectures combine attention, SSMs, and MoE layers as examined in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder).",
      callout: "Capacity buffers prevent hardware memory overflow during sparse routing.",
      presetPatch: { view: "heatmap", routerTemp: 1.5, capacityFactor: 1.5, topK: 2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Curing Routing Collapse with Auxiliary Loss",
      body: "In counts view with zero auxiliary alpha ($\\text{auxAlpha} = 0.0$), tokens cluster entirely onto a few experts (E0 and E1), leaving higher experts starved and lowering routing entropy. Raise auxiliary alpha to $0.7$ or higher to force load balancing across all experts and boost normalized entropy.",
      tryPrompt: "Raise Aux Load Alpha to 0.7 or higher to distribute tokens evenly.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 },
      visibleControls: ["auxAlpha"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Adding the load balancing auxiliary loss penalizes uneven token assignments, encouraging the router to utilize all available expert capacity.",
      takeaway: "Auxiliary load balancing prevents router collapse and revives dead experts.",
      goal: {
        prompt: "Raise auxAlpha to 0.7 or higher in Counts view.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.auxAlpha >= 0.7,
        progressText: (sim: LabL5Sim) => `auxAlpha = ${sim.auxAlpha.toFixed(2)} (target >= 0.7)`
      },
      formalization: {
        label: "Switch Load-Balancing Loss",
        formula: "\\mathcal{L}_{aux} = N \\sum_{i=1}^N f_i P_i",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "What is the primary consequence of routing collapse in a Mixture-of-Experts model?",
        options: [
          "All expert weights become identical",
          "Most tokens are routed to a tiny subset of experts while others starve",
          "Active FLOPs per token double automatically",
          "Token dropping is eliminated entirely"
        ],
        correctIndex: 1,
        explanation: "Routing collapse occurs when the router favors a few dominant experts, leaving the rest underutilized."
      }
    },
    {
      id: "step-2",
      title: "Switch Routing Top-1 FLOP Reduction",
      body: "Switch Transformers replace top-2 routing with top-1 routing to halve the routing overhead and active FFN FLOPs per token. Starting at top-2, switch the top-k control to top-1 and observe activeFlopRatio drop from $0.25$ to $0.125$.",
      tryPrompt: "Switch Top-K Routing from Top-2 to Top-1.",
      presetPatch: { view: "counts", topK: 2, auxAlpha: 0.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Sparsity",
          title: "Halving Compute via Top-1 Gating",
          body: "Selecting a single expert per token reduces computational load while retaining expansive parameter capacity.",
          callout: "Notice the active FLOP ratio drop when moving to Top-1."
        }
      ],
      visibleControls: ["topK"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Top-1 routing dispatches each token to exactly one expert, cutting active arithmetic intensity in half compared to top-2.",
      takeaway: "Top-1 Switch routing maximizes computational efficiency in sparse models.",
      goal: {
        prompt: "Set Top-K Routing to Top-1 in Counts view.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.topK === 1,
        progressText: (sim: LabL5Sim) => `topK = ${sim.topK} (target = 1)`
      },
      formalization: {
        label: "Active FLOP Ratio",
        formula: "\\text{FlopRatio} = \\frac{k \\cdot \\text{FFN}}{\\text{Dense FFN}}",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "Why do Switch Transformers favor top-1 routing over top-2 routing?",
        options: [
          "It completely eliminates the need for normalization layers",
          "It halves active FFN FLOPs per token while preserving large parameter counts",
          "It prevents any possibility of token dropping",
          "It makes routing probabilities deterministic"
        ],
        correctIndex: 1,
        explanation: "Top-1 routing dispatches only one expert per token, reducing active compute per token by half."
      }
    },
    {
      id: "step-3",
      title: "Expert Capacity Buffers and Dropped Tokens",
      body: "When routing is uneven or capacity factors are tight, tokens exceeding an expert's buffer are dropped and bypassed. Starting at capacity factor $0.75$, raise capacity factor to $1.5$ or higher and watch droppedPct fall below $5\\%$.",
      tryPrompt: "Raise Capacity Factor to 1.5 or higher to eliminate dropped tokens.",
      presetPatch: { view: "counts", capacityFactor: 0.75, auxAlpha: 0.1 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Buffers",
          title: "Preventing Token Dropping via Capacity Factors",
          body: "Hardware accelerator memory buffers require fixed sizing. Generous capacity factors accommodate surge traffic without dropping tokens.",
          callout: "Raise capacity factor until dropped percentage falls below 5 percent."
        }
      ],
      visibleControls: ["capacityFactor"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Increasing capacity factor widens each expert's processing queue, ensuring tokens are computed rather than discarded.",
      takeaway: "Adequate capacity buffers preserve token representations in sparse routing.",
      goal: {
        prompt: "Raise capacity factor to 1.5 or higher so droppedPct < 5.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.capacityFactor >= 1.5,
        progressText: (sim: LabL5Sim) => `capacity = ${sim.capacityFactor.toFixed(2)} (target >= 1.5)`
      },
      formalization: {
        label: "Expert Capacity Formula",
        formula: "C = \\frac{\\text{Tokens} \\cdot k}{N} \\cdot \\text{CapacityFactor}",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "What occurs when a token arrives at an expert whose buffer is full?",
        options: [
          "The expert memory expands dynamically without limit",
          "The token is dropped and bypassed through a residual connection",
          "The batch size is automatically doubled",
          "The router re-routes the token to the CPU"
        ],
        correctIndex: 1,
        explanation: "Tokens exceeding fixed expert capacity buffers are dropped and bypassed to maintain static tensor shapes."
      }
    },
    {
      id: "step-4",
      title: "Smoothing Router Temperatures in Heatmap View",
      body: "Switch to the Routing Heatmap view. At cold router temperature $\\tau = 0.3$, gating decisions are overly peaked and discrete. Raise router temperature to $1.5$ or higher to smooth softmax gating distributions across experts.",
      tryPrompt: "Switch to Routing Heatmap view and raise Router Temperature to 1.5 or higher.",
      presetPatch: { view: "heatmap", routerTemp: 0.3, numExperts: 8 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Heatmaps",
          title: "Visualizing Token-to-Expert Gating",
          body: "Heatmaps illustrate which tokens activate which experts across sequence steps.",
          callout: "Warm router temperature to smooth gating weights."
        }
      ],
      visibleControls: ["view", "routerTemp"],
      visibleLayers: ["heatmap"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Higher router temperatures soften probability distributions, encouraging gradient flow during early training phases.",
      takeaway: "Router temperature controls the entropy and sharpness of expert selection.",
      goal: {
        prompt: "Raise routerTemp to 1.5 or higher in Heatmap view.",
        check: (sim: LabL5Sim) => sim.view === "heatmap" && sim.routerTemp >= 1.5,
        progressText: (sim: LabL5Sim) => `routerTemp = ${sim.routerTemp.toFixed(2)} (target >= 1.5)`
      },
      formalization: {
        label: "Temperature-Scaled Softmax",
        formula: "P_i = \\frac{\\exp(s_i / T)}{\\sum_j \\exp(s_j / T)}",
        citations: ["jang2017gumbel"]
      },
      microCheck: {
        question: "What is the effect of increasing router temperature $T$ in the softmax gating function?",
        options: [
          "It makes expert selection infinitely sharp and binary",
          "It smooths probability distributions across multiple experts",
          "It forces all tokens to drop",
          "It disables auxiliary loss calculation"
        ],
        correctIndex: 1,
        explanation: "Higher temperatures flatten the softmax distribution, distributing routing probability more smoothly across experts."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Conditional Computation",
      kicker: "MoE Basics",
      question: "What is the primary architectural benefit of Mixture-of-Experts transformer layers?",
      options: [
        "They reduce total model parameter count to zero",
        "They eliminate the need for self-attention mechanisms",
        "They scale total model capacity massively while keeping active FLOPs per token constant",
        "They require no auxiliary loss functions"
      ],
      correctIndex: 2,
      hint: "Consider how sparse activation keeps compute low as parameter count grows.",
      explanation: "MoE decouples total parameter count from compute per token by activating only a sparse subset of experts."
    },
    {
      id: "quiz-2",
      title: "Switch Auxiliary Loss",
      kicker: "Load Balancing",
      question: "How does the Switch Transformer auxiliary loss prevent routing collapse?",
      options: [
        "By rewarding routers that assign all tokens to a single expert",
        "By penalizing skewed distributions where few experts receive most tokens",
        "By disabling gradient backpropagation through the router",
        "By fixing expert capacity factor to zero"
      ],
      correctIndex: 1,
      hint: "Auxiliary loss encourages uniform token load across experts.",
      explanation: "The loss term $N \\sum f_i P_i$ penalizes imbalance, driving the router toward uniform utilization."
    },
    {
      id: "quiz-3",
      title: "Expert Capacity",
      kicker: "Hardware Buffers",
      question: "What purpose does the expert capacity factor serve in hardware implementations?",
      options: [
        "It allocates fixed tensor buffer sizes to prevent memory overflow during parallel dispatch",
        "It determines the learning rate for expert weights",
        "It controls the number of attention heads in the decoder",
        "It measures sequence length"
      ],
      correctIndex: 0,
      hint: "Think about static tensor buffer limits on parallel accelerators.",
      explanation: "Fixed tensor shapes on accelerators require buffer limits governed by the capacity factor."
    },
    {
      id: "quiz-4",
      title: "Top-1 vs Top-2",
      kicker: "Efficiency",
      question: "What is the primary trade-off when moving from top-2 gating to top-1 Switch gating?",
      options: [
        "Higher active compute per token in exchange for lower parameter count",
        "Elimination of token dropping",
        "Infinite routing entropy",
        "Halved active FLOPs per token with potential representation trade-offs"
      ],
      correctIndex: 3,
      hint: "Compare activating one expert versus two experts per token.",
      explanation: "Top-1 routing cuts active FLOPs in half compared to top-2, trading off multi-expert combinations."
    },
    {
      id: "quiz-5",
      title: "Router Temperature",
      kicker: "Gating",
      question: "How does tuning router temperature affect the softmax gating distribution?",
      options: [
        "Temperature has no effect on softmax outputs",
        "Low temperature distributes probability evenly",
        "Higher temperature creates uniform, smooth gating weights while low temperature peaks decisions",
        "High temperature triggers routing collapse"
      ],
      correctIndex: 2,
      hint: "Dividing logits by a larger temperature softens softmax contrast.",
      explanation: "Temperature scales logit magnitudes before softmax, controlling entropy and sharpness."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Switch Transformers: Scaling to Trillion Parameter Models",
      category: "architecture",
      markdown: "Fedus, Zoph, and Shazeer (2022) demonstrated simplified sparse expert routing with top-1 gating and load-balancing auxiliary loss, scaling models efficiently to over a trillion parameters.",
      formula: "\\mathcal{L}_{aux} = N \\sum_{i=1}^N f_i P_i",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-2",
      title: "Chinchilla Scaling & Compute-Optimal MoE",
      category: "theory",
      markdown: "Hoffmann et al. (2022) established compute-optimal training frontiers, showing how sparse MoE architectures allocate parameter counts and token budgets efficiently.",
      formula: "C \\approx 6 \\cdot N \\cdot D",
      citations: ["hoffmann2022chinchilla"]
    },
    {
      id: "dd-3",
      title: "Categorical Reparameterization & Gumbel Gating",
      category: "systems",
      markdown: "Jang et al. (2017) formulated continuous relaxations for discrete routing choices, enabling stable gradient-based optimization in hybrid architectures.",
      formula: "y_i = \\frac{\\exp((s_i + g_i)/\\tau)}{\\sum_j \\exp((s_j + g_j)/\\tau)}",
      citations: ["jang2017gumbel"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL5Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 12,
        radius: 10,
        label: "drag alpha/cap"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL5Sim) => {
    if (handleId === "sim-handle") {
      sim.auxAlpha = clamp(sim.auxAlpha + pointer.dx * 0.005, 0.0, 1.0);
      sim.capacityFactor = clamp(sim.capacityFactor + pointer.dy * 0.005, 0.75, 2.0);
    }
  },

  getHud: (sim: LabL5Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeSparseMoeRouting({
      numExperts: sim.numExperts,
      topK: sim.topK,
      auxAlpha: sim.auxAlpha,
      capacityFactor: sim.capacityFactor,
      routerTemp: sim.routerTemp
    });
    return [
      { label: "Drop %", value: `${res.droppedPct.toFixed(1)}%`, tone: res.droppedPct > 5 ? "red" : "green" },
      { label: "Entropy", value: res.normalizedEntropy.toFixed(2), tone: "blue" },
      { label: "Flop Ratio", value: res.activeFlopRatio.toFixed(3), tone: "purple" },
      { label: "Aux Loss", value: res.auxLossValue.toFixed(3), tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL5Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeSparseMoeRouting({
      numExperts: sim.numExperts,
      topK: sim.topK,
      auxAlpha: sim.auxAlpha,
      capacityFactor: sim.capacityFactor,
      routerTemp: sim.routerTemp
    });

    if (sim.view === "counts") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Expert Token Counts (E0..E${sim.numExperts - 1})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Routing Metrics & Aux Loss", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      ctx.save();
      const padX = 16;
      const topPad = 24;
      const botPad = 28;
      const chartW = Math.max(80, left.w - padX * 2);
      const chartH = Math.max(60, left.h - topPad - botPad);
      const startX = left.x + padX;
      const startY = left.y + topPad;

      const maxCount = Math.max(20, ...res.expertCounts);
      const barW = Math.max(6, chartW / sim.numExperts - 6);

      // Capacity line
      const capacityLimit = (32 * sim.topK / sim.numExperts) * sim.capacityFactor;
      const capY = startY + chartH - (capacityLimit / maxCount) * chartH;

      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(startX, capY);
      ctx.lineTo(startX + chartW, capY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.red;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`Cap: ${capacityLimit.toFixed(1)}`, startX + chartW, Math.max(left.y + 12, capY - 4));

      for (let e = 0; e < sim.numExperts; e++) {
        const count = res.expertCounts[e];
        const bH = (count / maxCount) * chartH;
        const bx = startX + e * (chartW / sim.numExperts) + 3;
        const by = startY + chartH - bH;

        ctx.fillStyle = count > capacityLimit ? PALETTE.red : PALETTE.blue;
        ctx.fillRect(bx, by, barW, bH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`E${e}`, bx + barW * 0.5, startY + chartH + 14);
      }

      // Right panel gauges
      const rx = right.x + 16;
      let ry = right.y + 24;
      const rw = Math.max(80, right.w - 32);

      const metrics = [
        { label: `Normalized Entropy: ${res.normalizedEntropy.toFixed(2)}`, val: res.normalizedEntropy, color: PALETTE.blue },
        { label: `Dropped Tokens: ${res.droppedPct.toFixed(1)}%`, val: res.droppedPct / 100, color: res.droppedPct > 5 ? PALETTE.red : PALETTE.green },
        { label: `Active Flop Ratio: ${res.activeFlopRatio.toFixed(3)}`, val: res.activeFlopRatio * 2, color: PALETTE.purple },
        { label: `Aux Loss Value: ${res.auxLossValue.toFixed(3)}`, val: clamp(res.auxLossValue, 0, 1), color: PALETTE.orange }
      ];

      for (const m of metrics) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.label, rx, ry);
        ry += 14;

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, 10);
        ctx.fillStyle = m.color;
        ctx.fillRect(rx, ry, rw * clamp(m.val, 0, 1), 10);
        ry += isCompact ? 24 : 30;
      }
      ctx.restore();
    } else {
      const left = drawPanelFieldSafely(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Routing Heatmap (Tokens x Experts)", undefined, PALETTE.blue, res.routingHeatmap, sim.numExperts);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Entropy & Aux Summary", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      const rx = right.x + 16;
      let ry = right.y + 24;

      ctx.save();
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Router Temp: ${sim.routerTemp.toFixed(2)}`, rx, ry);
      ry += 18;
      ctx.fillText(`Normalized Entropy: ${res.normalizedEntropy.toFixed(2)}`, rx, ry);
      ry += 18;
      ctx.fillText(`Dropped Pct: ${res.droppedPct.toFixed(1)}%`, rx, ry);
      ry += 18;
      ctx.fillText(`Aux Loss: ${res.auxLossValue.toFixed(3)}`, rx, ry);

      ry += 24;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText("Heatmap rows = tokens T0..T9", rx, ry);
      ry += 14;
      ctx.fillText("Cols = experts E0..E7", rx, ry);
      ctx.restore();
    }

    const handles = labL5SparseMoeRoutingHybrids.getHandles
      ? labL5SparseMoeRoutingHybrids.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL5Inspector
};

function drawPanelFieldSafely(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  title: string,
  badge: string | undefined,
  themeColor: string,
  heatmap: number[][],
  numExperts: number
): SafeRect {
  const panel = drawPanelFrame(ctx, x, y, w, h, title, badge, themeColor);
  const isCompact = panel.w < 260 || panel.h < 220;

  ctx.save();
  const padX = 14;
  const padY = 24;
  const gridW = Math.max(60, panel.w - padX * 2);
  const gridH = Math.max(60, panel.h - padY - 20);
  const startX = panel.x + padX;
  const startY = panel.y + padY;

  const rows = heatmap.length;
  const cols = numExperts;
  const cellW = gridW / cols;
  const cellH = gridH / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const val = clamp(heatmap[r]?.[c] ?? 0, 0, 1);
      const cx = startX + c * cellW;
      const cy = startY + r * cellH;

      ctx.fillStyle = `rgba(59, 130, 246, ${0.15 + val * 0.85})`;
      ctx.fillRect(cx, cy, cellW - 1, cellH - 1);
    }
  }

  // Column headers E0..
  ctx.fillStyle = PALETTE.ink;
  ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
  ctx.textAlign = "center";
  for (let c = 0; c < cols; c++) {
    ctx.fillText(`E${c}`, startX + c * cellW + cellW * 0.5, startY + gridH + 12);
  }
  ctx.restore();

  return panel;
}
