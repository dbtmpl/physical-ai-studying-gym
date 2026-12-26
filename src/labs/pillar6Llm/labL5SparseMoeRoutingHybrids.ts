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
  view: "counts" | "heatmap" | "hybrid";
  numExperts: number;
  topK: number;
  auxAlpha: number;
  capacityFactor: number;
  routerTemp: number;
  hybridAttnRatio: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "counts",
  numExperts: 8,
  topK: 2,
  auxAlpha: 0.0,
  capacityFactor: 1.25,
  routerTemp: 1.0,
  hybridAttnRatio: 0.25
};

function buildParamsKey(s: Omit<LabL5Sim, "lastParamsKey">): string {
  return `${s.view}|${s.numExperts}|${s.topK}|${s.auxAlpha.toFixed(2)}|${s.capacityFactor.toFixed(2)}|${s.routerTemp.toFixed(2)}|${s.hybridAttnRatio.toFixed(3)}`;
}

function toSimParams(params: LabParams): LabL5Sim {
  const viewRaw = String(params.view ?? "counts");
  const view: "counts" | "heatmap" | "hybrid" =
    viewRaw === "heatmap" ? "heatmap" : viewRaw === "hybrid" ? "hybrid" : "counts";
  const numExperts = Number(params.numExperts ?? 8) === 4 ? 4 : 8;
  const topK = Number(params.topK ?? 2) === 1 ? 1 : 2;
  const auxAlpha = clamp(Number(params.auxAlpha ?? 0.0), 0.0, 1.0);
  const capacityFactor = clamp(Number(params.capacityFactor ?? 1.25), 0.75, 2.0);
  const routerTemp = clamp(Number(params.routerTemp ?? 1.0), 0.3, 2.5);
  const hybridAttnRatio = clamp(Number(params.hybridAttnRatio ?? 0.25), 0.0, 1.0);
  const base = { view, numExperts, topK, auxAlpha, capacityFactor, routerTemp, hybridAttnRatio };
  return { ...base, lastParamsKey: buildParamsKey(base) };
}

function syncSimWithParams(sim: LabL5Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getHandleLayout(
  panel: PanelBox,
  view: LabL5Sim["view"]
): { x: number; y: number; sideMounted: boolean; sideW: number; labelOffsetY: number } {
  const sideMounted = panel.h < 180 && panel.w >= 240;
  if (sideMounted) {
    const sideW =
      view === "counts"
        ? clamp(Math.floor(panel.w * 0.42), 118, 152)
        : clamp(Math.floor(panel.w * 0.25), 74, 96);
    return {
      x: panel.x + panel.w - sideW * 0.5 - 6,
      y: panel.y + panel.h - 18,
      sideMounted: true,
      sideW,
      labelOffsetY: -22
    };
  }
  return {
    x: panel.x + panel.w * 0.5,
    y: panel.y + panel.h - 11,
    sideMounted: false,
    sideW: 0,
    labelOffsetY: -20
  };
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
        { key: "counts", label: "Counts" },
        { key: "heatmap", label: "Heatmap" },
        { key: "hybrid", label: "Hybrid" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 8px",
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
    p.view !== "hybrid"
      ? React.createElement(
          "div",
          null,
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
          )
        )
      : null,
    p.view === "counts"
      ? React.createElement(
          "div",
          null,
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
          )
        )
      : null,
    p.view === "counts"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Load-Balance Alpha: ${p.auxAlpha.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.0,
            max: 1.0,
            step: 0.1,
            value: p.auxAlpha,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("auxAlpha", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "counts"
      ? React.createElement(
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
        )
      : null,
    p.view === "heatmap"
      ? React.createElement(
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
      : null,
    p.view === "hybrid"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Attention Layer Share: ${Math.round(p.hybridAttnRatio * 100)}%`),
          React.createElement("input", {
            type: "range",
            min: 0.0,
            max: 1.0,
            step: 0.125,
            value: p.hybridAttnRatio,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("hybridAttnRatio", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null
  );
};

export const labL5SparseMoeRoutingHybrids: LabDefinition<LabL5Sim> = {
  slug: "sparse-moe-routing-hybrids",
  code: "L.5",
  pillarId: "pillar6_llm",
  title: "Sparse Mixture-of-Experts, Load Balancing & Hybrid Layers",
  shortTitle: "Sparse MoE & Hybrids",
  subtitle: "Explore conditional computation, Switch load-balancing loss, expert capacity buffers, gating entropy, and attention-SSM hybrid memory tradeoffs.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "moe-router",
  controlsSummary: "Tune load-balance alpha, capacity factor, experts per token, router temperature, and attention layer share across expert counts, heatmaps, and hybrid tradeoffs.",
  landmarkPapers: ["fedus2022switch", "hoffmann2022chinchilla", "gu2023mamba"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL5Sim => toSimParams(params),
  resetSim: (sim: LabL5Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "moe-collapse",
      label: "Routing Collapse",
      description: "Unbalanced router funnels every token to the first two experts, starving the other six and dropping over 80% of slots.",
      params: { view: "counts", numExperts: 8, topK: 2, auxAlpha: 0.0, capacityFactor: 0.75, routerTemp: 0.5, hybridAttnRatio: 0.25 }
    },
    {
      id: "moe-balanced",
      label: "Balanced Routing",
      description: "Auxiliary load balancing enforces equal expert utilization and near-zero dropped tokens.",
      params: { view: "counts", numExperts: 8, topK: 2, auxAlpha: 0.8, capacityFactor: 1.5, routerTemp: 1.0, hybridAttnRatio: 0.25 }
    },
    {
      id: "moe-switch-top1",
      label: "Switch Top-1 MoE",
      description: "Top-1 routing halves active FLOPs per token while maintaining high parameter capacity.",
      params: { view: "counts", numExperts: 8, topK: 1, auxAlpha: 0.2, capacityFactor: 1.25, routerTemp: 1.0, hybridAttnRatio: 0.25 }
    },
    {
      id: "moe-hybrid-quarter",
      label: "25% Attn Hybrid",
      description: "Interleaves 1 attention layer per 3 state-space layers to cut 128K KV cache by 75% while retaining long recall.",
      params: { view: "hybrid", numExperts: 8, topK: 2, auxAlpha: 0.8, capacityFactor: 1.5, routerTemp: 1.0, hybridAttnRatio: 0.25 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Counts & Gauges", value: "counts" },
        { label: "Routing Heatmap", value: "heatmap" },
        { label: "Attn-SSM Hybrid", value: "hybrid" }
      ]
    },
    {
      kind: "slider",
      key: "auxAlpha",
      label: "Load-Balance Alpha",
      min: 0.0,
      max: 1.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "counts") === "counts"
    },
    {
      kind: "segment",
      key: "topK",
      label: "Experts per Token",
      options: [
        { label: "Top-1", value: "1" },
        { label: "Top-2", value: "2" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "counts") === "counts"
    },
    {
      kind: "slider",
      key: "capacityFactor",
      label: "Capacity Factor",
      min: 0.75,
      max: 2.0,
      step: 0.25,
      visibleWhen: (p: LabParams) => String(p.view ?? "counts") === "counts"
    },
    {
      kind: "slider",
      key: "routerTemp",
      label: "Router Temperature",
      min: 0.3,
      max: 2.5,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "counts") === "heatmap"
    },
    {
      kind: "slider",
      key: "hybridAttnRatio",
      label: "Attention Layer Share",
      min: 0.0,
      max: 1.0,
      step: 0.125,
      format: (v: number) => `${Math.round(v * 100)}%`,
      visibleWhen: (p: LabParams) => String(p.view ?? "counts") === "hybrid"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Conditional Computation",
      title: "Routing Tokens Through a Team of Specialists",
      body: "Imagine an emergency triage desk with eight specialist doctors (`E0` through `E7`): sending every patient to all eight doctors grinds the clinic to a halt. A sparse Mixture-of-Experts (`MoE`) layer replaces one dense Feed-Forward Network (`FFN`) with eight specialists scored by a lightweight softmax router, running only one or two experts per token. On the left (or top) panel, blue bars plot token counts across `E0` through `E7` against a dashed red capacity line (`Cap`), turning red on overflow. The right (or bottom) panel shows normalized entropy, dropped tokens, active floating-point operation (`FLOP`) ratio, and auxiliary loss above the drag handle.",
      callout: "Scale total parameters freely while activating only a sparse subset of experts per token.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 }
    },
    {
      id: "intro-2",
      kicker: "Token Gating",
      title: "Top-K Token-to-Expert Routing",
      body: "How does a token choose its specialists inside an MoE block? A compact linear gate scores all eight experts and turns those scores into probabilities via softmax. Executing only the top $k$ experts concentrates compute on the most relevant subnetworks while leaving idle experts untouched. Right now, Switch **Top-1** gating runs only `0.125` (`1/8`) of a dense eight-expert FFN per token, whereas **Top-2** runs `0.250` (`2/8`) and blends two specialists. Either way, total stored knowledge scales with all eight experts.",
      callout: "Selecting Top-1 instead of Top-2 halves active feed-forward compute per token.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 1 }
    },
    {
      id: "intro-3",
      kicker: "Routing Pathology",
      title: "The Routing Collapse Feedback Loop",
      body: "Why can't we simply let the router pick freely during training? Left unchecked, sparse routers fall into a rich-get-richer feedback loop called routing collapse: whichever experts win early tokens receive more gradient updates, improve faster, and capture even more tokens. On the left panel with load-balance weight at `0.0` and tight capacity (`Cap: 6.0`), `E0` and `E1` swallow all 32 tokens each, overflow past the dashed red line, and drop `81.3%` of slots. Meanwhile `E2` through `E7` sit completely starved at zero, crushing normalized entropy to `0.28`.",
      callout: "Unbalanced routers waste model capacity and trigger severe token dropping.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 0.75, topK: 2 }
    },
    {
      id: "intro-4",
      kicker: "Auxiliary Loss",
      title: "Switch Transformer Load-Balancing Loss",
      body: "To break routing collapse, Switch Transformers add a differentiable auxiliary loss: $\\alpha N \\sum_{i=1}^{N} f_i P_i$. Here $N = 8$ is the expert count and $\\alpha$ weights the penalty. Multiplying the hard dispatched fraction $f_i$ (the non-differentiable `argmax` or top-k count share) by the differentiable mean router probability $P_i$ supplies smooth gradients that push overloaded experts down and lift starved ones. At load-balance alpha `0.8`, tokens spread across experts and normalized entropy climbs to `0.95`.",
      callout: "Raising load-balance alpha spreads tokens evenly and revives starved experts.",
      presetPatch: { view: "counts", auxAlpha: 0.8, capacityFactor: 1.5, topK: 2 }
    },
    {
      id: "intro-5",
      kicker: "Hybrid Layer Stacks",
      title: "Interleaving Attention, SSM, and MoE Layers",
      body: "Sparse MoE shrinks FFN math, yet pure self-attention stacks still accumulate a huge `16.00 GiB` Key-Value (`KV`) cache at 128K context across 32 layers, as seen in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder). State-space model (`SSM`) layers from [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) instead compress history into a tiny constant state of `0.002 GiB` per layer. Interleaving both architectures delivers the best of each world. On the right panel's 32-layer grid, 25% blue attention layers and 75% green SSM layers cut 128K KV memory nearly 75% to `4.05 GiB` while keeping recall at `90.5%`.",
      callout: "Combining sparse MoE with an attention-SSM hybrid cuts 128K KV memory without sacrificing recall.",
      presetPatch: { view: "hybrid", hybridAttnRatio: 0.25, auxAlpha: 0.8, capacityFactor: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Curing Routing Collapse with Auxiliary Loss",
      body: "Start in `Counts & Gauges` with load-balance alpha at `0.0`: early router bias traps all 32 tokens inside `E0` and `E1` while starving `E2` through `E7` at zero. Those two red bars blast past the dashed `Cap: 10.0` line, dropping `68.8%` of dispatched slots and sinking normalized entropy (blue bar, right panel) to `0.59`. We care because starved specialists hold dead parameters you still pay memory to store. Raise Load-Balance Alpha to `0.7` or higher (slider or drag handle right) to lift entropy near `0.95` and wake idle experts.",
      tryPrompt: "Raise Load-Balance Alpha to 0.7 or higher to balance expert token counts.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 },
      visibleControls: ["auxAlpha"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Multiplying hard dispatch fraction by differentiable mean router probability penalizes any overloaded specialist. Gradient updates therefore lower logits for dominant experts and redistribute tokens smoothly until normalized entropy approaches 1.0.",
      takeaway: "Auxiliary load balancing prevents router collapse and keeps all expert capacity active.",
      goal: {
        prompt: "Raise load-balance alpha to 0.7 or higher in Counts view.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.auxAlpha >= 0.7,
        progressText: (sim: LabL5Sim) => `Load-balance alpha = ${sim.auxAlpha.toFixed(2)} (target >= 0.70)`
      },
      formalization: {
        label: "Switch Load-Balancing Loss",
        formula: "\\mathcal{L}_{\\text{aux}} = \\alpha N \\sum_{i=1}^N f_i P_i",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "What is the primary consequence of routing collapse in a Mixture-of-Experts model?",
        options: [
          "All expert weights become identical copies",
          "Most tokens funnel into a few dominant experts while others starve",
          "Active FLOPs per token double automatically",
          "Token dropping disappears completely"
        ],
        correctIndex: 1,
        explanation: "Routing collapse concentrates tokens on a tiny subset of experts, wasting the remaining parameters and overloading buffers."
      }
    },
    {
      id: "step-2",
      title: "Switch Routing Top-1 Compute Reduction",
      body: "Look at the purple `Active FLOP Ratio` bar in the right panel: routing each token to two of our eight specialist doctors uses `0.250` of a dense eight-expert FFN. Why pay for two matrix multiplies if one strong specialist suffices? Switch Transformers simplify routing by sending each token to just one expert, halving both FFN compute and cross-device dispatch communication while keeping all eight parameter banks intact. Change Experts per Token from `Top-2` to `Top-1` and watch the active FLOP ratio drop to `0.125`.",
      tryPrompt: "Switch Experts per Token from Top-2 to Top-1.",
      presetPatch: { view: "counts", topK: 2, auxAlpha: 0.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Sparsity",
          title: "Halving Compute via Top-1 Gating",
          body: "In Step 1 you broke the rich-get-richer collapse loop so all eight specialists stay active during training. Now ask whether every incoming token truly needs two doctors in every layer. Sending each token to a single top-ranked expert removes a second FFN pass and halves all-to-all token shuffling across GPUs. You trade a slight drop in multi-expert blending for a clean 2x cut in per-token active math, keeping the full eight-expert knowledge pool ready for rare inputs.",
          callout: "Top-1 gating trades multi-expert blending for 2x lower active compute per token."
        }
      ],
      visibleControls: ["topK"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Every extra chosen specialist forces another FFN matrix multiplication and another network dispatch per token. Moving from two experts down to one cuts active arithmetic work and all-to-all communication volume exactly in half.",
      takeaway: "Top-1 Switch routing halves active feed-forward FLOPs while preserving total parameter capacity.",
      goal: {
        prompt: "Set Experts per Token to Top-1 in Counts view.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.topK === 1,
        progressText: (sim: LabL5Sim) => `Experts per token = Top-${sim.topK} (target Top-1)`
      },
      formalization: {
        label: "Active Compute Ratio",
        formula: "\\text{Active FLOP Ratio} = \\frac{k}{N}",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "Why do Switch Transformers favor Top-1 routing over Top-2 routing?",
        options: [
          "It removes the need for layer normalization",
          "It halves active feed-forward FLOPs per token while keeping large parameter counts",
          "It guarantees zero dropped tokens regardless of batch size",
          "It turns softmax gating into a constant function"
        ],
        correctIndex: 1,
        explanation: "Dispatching each token to a single expert cuts per-token feed-forward compute and communication overhead in half."
      }
    },
    {
      id: "step-3",
      title: "Expert Capacity Buffers and Dropped Tokens",
      body: "Even when load-balance alpha is `1.0` and normalized entropy reaches `0.96`, random token variance still pushes some specialists slightly above the average load. Here a tight Capacity Factor of `0.75` sets the dashed red cap at only `Cap: 6.0` slots per expert, turning seven bars red and dropping `32.8%` of tokens (over `30%`). Dropped tokens skip the expert FFN completely, hurting accuracy. Raise Capacity Factor to `1.50` or higher (or drag the handle up) until `Cap` reaches `12.0` and dropped tokens fall below `5%`.",
      tryPrompt: "Raise Capacity Factor to 1.50 or higher to bring dropped tokens below 5%.",
      presetPatch: { view: "counts", capacityFactor: 0.75, auxAlpha: 1.0, topK: 2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hardware Buffers",
          title: "Static Tensor Shapes vs. Dynamic Routing",
          body: "Unlike dynamic Python lists, compiled GPU and TPU kernels demand static, fixed-size tensor shapes before a step begins. MoE layers enforce this using a Capacity Factor (`CF`), giving every expert `CF × (tokens × k / N)` slots rounded up to a whole number. When a sudden burst fills an expert's buffer, overflow tokens are dropped from that specialist and forwarded untouched along the residual skip path. Higher `CF` buys safety against drops at the cost of extra zero-padded buffer memory.",
          callout: "Larger capacity factors guard against surge imbalance at the cost of extra buffer padding."
        }
      ],
      visibleControls: ["capacityFactor"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Increasing buffer slots above the uniform average gives each kernel headroom for natural batch-to-batch routing fluctuations. Padding unused slots costs modest extra memory while stopping overflow tokens from bypassing the FFN layer.",
      takeaway: "Generous capacity buffers prevent token dropping during uneven routing surges.",
      goal: {
        prompt: "Raise Capacity Factor to 1.50 or higher so dropped tokens fall below 5%.",
        check: (sim: LabL5Sim) => {
          const res = computeSparseMoeRouting({
            numExperts: sim.numExperts,
            topK: sim.topK,
            auxAlpha: sim.auxAlpha,
            capacityFactor: sim.capacityFactor,
            routerTemp: sim.routerTemp,
            hybridAttnRatio: sim.hybridAttnRatio
          });
          return sim.view === "counts" && sim.capacityFactor >= 1.5 && res.droppedPct < 5;
        },
        progressText: (sim: LabL5Sim) => {
          const res = computeSparseMoeRouting({
            numExperts: sim.numExperts,
            topK: sim.topK,
            auxAlpha: sim.auxAlpha,
            capacityFactor: sim.capacityFactor,
            routerTemp: sim.routerTemp,
            hybridAttnRatio: sim.hybridAttnRatio
          });
          return `Capacity = ${sim.capacityFactor.toFixed(2)}, Dropped = ${res.droppedPct.toFixed(1)}% (target >= 1.50, < 5%)`;
        }
      },
      formalization: {
        label: "Expert Buffer Capacity",
        formula: "C = \\left\\lceil \\frac{\\text{Tokens} \\cdot k}{N} \\cdot \\text{CF} \\right\\rceil",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "What happens when a token is routed to an expert whose hardware buffer is already full?",
        options: [
          "The GPU dynamically reallocates infinite extra memory mid-kernel",
          "The token is dropped from that expert and passed through the residual connection",
          "The batch size automatically doubles",
          "The token is moved back to CPU host memory"
        ],
        correctIndex: 1,
        explanation: "To preserve static tensor shapes, overflow tokens are skipped by the expert FFN and forwarded via the residual skip path."
      }
    },
    {
      id: "step-4",
      title: "Smoothing Router Temperatures in Heatmap View",
      body: "Aggregate bar counts hide whether individual tokens feel confident or uncertain about their chosen specialists. Look at the `Routing Heatmap` view: ten sample tokens (`T0` through `T9`) form the rows and eight experts (`E0` through `E7`) form the columns, shaded from pale (`P = 0.0`) to deep blue (`P = 1.0`). At cold temperature `T = 0.3`, each row locks rigidly onto one bright blue cell and entropy drops to `0.23`. Raise Router Temperature to `1.5` or higher to soften those sharp locks into diffuse bands.",
      tryPrompt: "Raise Router Temperature to 1.5 or higher in Routing Heatmap view.",
      presetPatch: { view: "heatmap", routerTemp: 0.3, numExperts: 8, auxAlpha: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Gating Contrast",
          title: "Reading Token-by-Expert Routing Heatmaps",
          body: "Before selecting specialists, the router computes raw compatibility scores called logits $s_i$ for each expert. It divides those logits by Router Temperature $T$ inside softmax to produce routing probabilities. A cold temperature amplifies tiny logit gaps into near-binary one-hot picks, which can starve gradients on runner-up experts early in training. A warm temperature compresses those gaps, lighting up neighboring columns across tokens `T0` through `T9` so weights become diffuse and exploratory.",
          callout: "Warm temperatures broaden probability mass across experts for smoother early training."
        }
      ],
      visibleControls: ["view", "routerTemp"],
      visibleLayers: ["heatmap"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Scaling logits by 1/T shrinks relative score differences before exponentiation. That keeps runner-up experts from collapsing toward zero weight, lifting normalized entropy from 0.23 up to 0.89 and easing gradient flow during optimization.",
      takeaway: "Router temperature directly tunes the sharpness and entropy of per-token softmax gating.",
      goal: {
        prompt: "Raise Router Temperature to 1.5 or higher in Routing Heatmap view.",
        check: (sim: LabL5Sim) => sim.view === "heatmap" && sim.routerTemp >= 1.5,
        progressText: (sim: LabL5Sim) => `Router temperature = ${sim.routerTemp.toFixed(2)} (target >= 1.50)`
      },
      formalization: {
        label: "Temperature-Scaled Softmax",
        formula: "P_i = \\frac{\\exp(s_i / T)}{\\sum_{j=1}^N \\exp(s_j / T)}",
        citations: ["jang2017gumbel"]
      },
      microCheck: {
        question: "How does raising router temperature $T$ change the softmax gating distribution?",
        options: [
          "It forces weights to collapse onto a single binary choice",
          "It flattens probability contrast smoothly across multiple experts",
          "It freezes all expert buffers to zero",
          "It removes the capacity factor constraint"
        ],
        correctIndex: 1,
        explanation: "Higher temperature scales down logit gaps before softmax, distributing probability mass across several experts."
      }
    },
    {
      id: "step-5",
      title: "Balancing Attention and SSM Layers in Hybrid MoE",
      body: "Sparse MoE cuts FFN compute, yet it leaves the KV cache of attention layers untouched. On the right panel's 32-layer grid at `100%` blue attention share, storing keys and values across 128K tokens consumes `16.00 GiB` of memory (orange bar) for `99.9%` recall (blue bar). Replacing most layers with green constant-state SSM blocks slashes that bottleneck while retaining retrieval quality. Switch to `Attn-SSM Hybrid` if needed and lower Attention Layer Share to `25%` or below to cut KV memory nearly `75%` (`4.05 GiB`) while keeping recall above `90%`.",
      tryPrompt: "Lower Attention Layer Share to 25% or below in Attn-SSM Hybrid view.",
      presetPatch: { view: "hybrid", hybridAttnRatio: 1.0, auxAlpha: 0.8, capacityFactor: 1.5 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Hybrid Architectures",
          title: "Why Pure Attention Hits a Long-Context Memory Wall",
          body: "Standard self-attention from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) excels at exact associative lookup across arbitrary spans, yet its KV cache grows linearly with context length and layer count. Selective SSM layers from [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) instead fold history into a tiny constant state that never bloats with length. Jamba-style hybrid MoE backbones interleave both families in one stack. Keeping 12.5% to 25% attention layers preserves needle-in-a-haystack recall while SSM layers eliminate most KV memory growth.",
          callout: "Replacing 75% of attention layers with SSM blocks cuts KV cache 4x with minimal recall loss."
        }
      ],
      visibleControls: ["view", "hybridAttnRatio"],
      visibleLayers: ["hybrid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Per-token keys and values accumulate exclusively inside attention blocks, whereas recurrent SSM layers hold a fixed-size summary regardless of prompt length. Retaining one attention layer per three SSM layers removes three-quarters of linear cache bloat while keeping 90.5% long-range lookup.",
      takeaway: "Attention-SSM hybrid MoE stacks capture near-full long-context recall at a fraction of pure-attention KV memory.",
      goal: {
        prompt: "Lower Attention Layer Share to 25% or below in Attn-SSM Hybrid view.",
        check: (sim: LabL5Sim) => sim.view === "hybrid" && sim.hybridAttnRatio <= 0.25,
        progressText: (sim: LabL5Sim) => {
          const res = computeSparseMoeRouting({
            numExperts: sim.numExperts,
            topK: sim.topK,
            auxAlpha: sim.auxAlpha,
            capacityFactor: sim.capacityFactor,
            routerTemp: sim.routerTemp,
            hybridAttnRatio: sim.hybridAttnRatio
          });
          return `Attn share = ${Math.round(sim.hybridAttnRatio * 100)}% (${res.hybridKvCacheGiB.toFixed(2)} GiB, target <= 25%)`;
        }
      },
      formalization: {
        label: "Hybrid 128K State Memory",
        formula: "M_{\\text{hybrid}} = L_{\\text{attn}} M_{\\text{KV}}(S) + (L - L_{\\text{attn}}) M_{\\text{SSM}}",
        citations: ["gu2023mamba", "fedus2022switch"]
      },
      microCheck: {
        question: "Why do Jamba-style hybrid MoE models retain a small fraction (around 12.5% to 25%) of attention layers instead of using 100% state-space layers?",
        options: [
          "State-space layers cannot run on GPUs",
          "Attention layers provide exact associative recall over long contexts while SSM layers slash total KV-cache size",
          "Attention layers eliminate the need for tokenizers",
          "Pure attention uses less KV memory than recurrent states"
        ],
        correctIndex: 1,
        explanation: "A few attention layers restore exact long-range retrieval that fixed-size recurrent states approximate, achieving high recall with minimal KV cache."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Conditional Computation",
      kicker: "MoE Basics",
      question: "What is the primary architectural benefit of sparse Mixture-of-Experts transformer layers?",
      options: [
        "They reduce total model parameter count to zero",
        "They eliminate the need for sequence modeling layers",
        "They scale total parameter capacity massively while keeping active FLOPs per token low",
        "They require no auxiliary regularization during training"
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
        "By penalizing skewed distributions where a few experts capture most probability and tokens",
        "By freezing router weights at initialization",
        "By setting expert buffer capacity to zero"
      ],
      correctIndex: 1,
      hint: "Auxiliary loss encourages uniform token load across experts.",
      explanation: "The loss term $N \\sum f_i P_i$ penalizes imbalance, driving the router toward uniform expert utilization."
    },
    {
      id: "quiz-3",
      title: "Expert Capacity",
      kicker: "Hardware Buffers",
      question: "What purpose does the expert capacity factor serve in parallel hardware implementations?",
      options: [
        "It allocates fixed tensor buffer sizes per expert to maintain static shapes during parallel dispatch",
        "It sets the AdamW learning rate for expert weights",
        "It controls the number of attention heads in the decoder",
        "It caps the maximum context window length"
      ],
      correctIndex: 0,
      hint: "Think about static tensor buffer requirements on parallel accelerators.",
      explanation: "Fixed tensor shapes on accelerators require explicit per-expert slot limits governed by the capacity factor."
    },
    {
      id: "quiz-4",
      title: "Top-1 vs Top-2",
      kicker: "Efficiency",
      question: "What is the primary trade-off when moving from Top-2 gating to Top-1 Switch gating?",
      options: [
        "Higher active compute per token in exchange for lower parameter count",
        "Complete elimination of token dropping",
        "Maximum routing entropy regardless of logits",
        "Halved active FFN FLOPs per token with slightly less multi-expert blending"
      ],
      correctIndex: 3,
      hint: "Compare activating one expert versus two experts per token.",
      explanation: "Top-1 routing cuts active FFN FLOPs in half compared to Top-2, trading off multi-expert combinations."
    },
    {
      id: "quiz-5",
      title: "Router Temperature",
      kicker: "Gating",
      question: "How does increasing router temperature affect the softmax gating distribution?",
      options: [
        "Temperature has no effect on softmax outputs",
        "Lower temperature spreads probability evenly across all experts",
        "Higher temperature produces smoother, higher-entropy weights while lower temperature sharpens selection",
        "Higher temperature forces immediate routing collapse"
      ],
      correctIndex: 2,
      hint: "Dividing logits by a larger temperature reduces contrast before exponentiation.",
      explanation: "Temperature scales logit magnitudes before softmax, controlling gating entropy and sharpness."
    },
    {
      id: "quiz-6",
      title: "Attention-SSM Hybrid Tradeoff",
      kicker: "Hybrids",
      question: "Why do hybrid MoE architectures mix a small share of self-attention layers with state-space layers?",
      options: [
        "To maximize 128K KV-cache memory usage",
        "To slash long-context KV-cache memory while preserving strong associative recall",
        "To replace expert feed-forward networks with dense matrices",
        "To avoid using any recurrent state"
      ],
      correctIndex: 1,
      hint: "Compare KV-cache growth in attention layers against constant-size SSM states.",
      explanation: "Keeping 12.5% to 25% attention layers preserves exact long-range lookup while SSM layers eliminate most KV memory growth."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Switch Transformers: Scaling to Trillion Parameter Models",
      category: "architecture",
      markdown: "Fedus, Zoph, and Shazeer (2022) demonstrated simplified sparse expert routing with top-1 gating and load-balancing auxiliary loss, scaling models efficiently to over a trillion parameters.",
      formula: "\\mathcal{L}_{\\text{aux}} = N \\sum_{i=1}^N f_i P_i",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-2",
      title: "Chinchilla Scaling & Compute-Optimal Sparse Models",
      category: "theory",
      markdown: "Hoffmann et al. (2022) established compute-optimal training frontiers, framing how sparse MoE architectures allocate active compute per token against total parameter budgets.",
      formula: "C \\approx 6 \\cdot N_{\\text{active}} \\cdot D",
      citations: ["hoffmann2022chinchilla"]
    },
    {
      id: "dd-3",
      title: "State-Space & Hybrid MoE Backbones",
      category: "systems",
      markdown: "Gu and Dao (2023) introduced selective state-space models with constant recurrent memory per layer, enabling hybrid stacks that interleave attention, SSM, and sparse MoE layers for long-context efficiency.",
      formula: "M_{\\text{KV, hybrid}} \\propto \\text{AttnShare} \\cdot L_{\\text{ctx}}",
      citations: ["gu2023mamba", "jang2017gumbel"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL5Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const label =
      state.sim.view === "counts"
        ? `alpha ${state.sim.auxAlpha.toFixed(1)} | cap ${state.sim.capacityFactor.toFixed(2)}`
        : state.sim.view === "heatmap"
        ? `temp ${state.sim.routerTemp.toFixed(1)}`
        : `attn ${Math.round(state.sim.hybridAttnRatio * 100)}%`;
    const handleLayout = getHandleLayout(panels.left, state.sim.view);
    return [
      {
        id: "sim-handle",
        x: handleLayout.x,
        y: handleLayout.y,
        radius: 8,
        label
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL5Sim) => {
    if (handleId !== "sim-handle") return;
    if (sim.view === "counts") {
      const nextAlpha = Number(clamp(Math.round((sim.auxAlpha + pointer.dx * 0.005) * 10) / 10, 0.0, 1.0).toFixed(2));
      const nextCap = Number(clamp(Math.round((sim.capacityFactor - pointer.dy * 0.006) * 4) / 4, 0.75, 2.0).toFixed(2));
      sim.auxAlpha = nextAlpha;
      sim.capacityFactor = nextCap;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("auxAlpha", nextAlpha);
      pointer.setParam?.("capacityFactor", nextCap);
    } else if (sim.view === "heatmap") {
      const nextTemp = Number(clamp(Math.round((sim.routerTemp + pointer.dx * 0.008) * 10) / 10, 0.3, 2.5).toFixed(2));
      sim.routerTemp = nextTemp;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("routerTemp", nextTemp);
    } else {
      const nextRatio = Number(clamp(Math.round((sim.hybridAttnRatio + pointer.dx * 0.004) * 8) / 8, 0.0, 1.0).toFixed(3));
      sim.hybridAttnRatio = nextRatio;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("hybridAttnRatio", nextRatio);
    }
  },

  getHud: (sim: LabL5Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeSparseMoeRouting({
      numExperts: sim.numExperts,
      topK: sim.topK,
      auxAlpha: sim.auxAlpha,
      capacityFactor: sim.capacityFactor,
      routerTemp: sim.routerTemp,
      hybridAttnRatio: sim.hybridAttnRatio
    });
    if (sim.view === "hybrid") {
      return [
        { label: "Attn Share", value: `${Math.round(sim.hybridAttnRatio * 100)}%`, tone: "blue" },
        { label: "128K KV Mem", value: `${res.hybridKvCacheGiB.toFixed(2)} GiB`, tone: res.hybridKvCacheGiB <= 4.5 ? "green" : "orange" },
        { label: "Long Recall", value: `${(res.hybridLongRecall * 100).toFixed(1)}%`, tone: res.hybridLongRecall >= 0.85 ? "green" : "amber" },
        { label: "Active FLOP", value: res.activeFlopRatio.toFixed(3), tone: "purple" }
      ];
    }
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
    const handleLayout = getHandleLayout(panels.left, sim.view);

    const res = computeSparseMoeRouting({
      numExperts: sim.numExperts,
      topK: sim.topK,
      auxAlpha: sim.auxAlpha,
      capacityFactor: sim.capacityFactor,
      routerTemp: sim.routerTemp,
      hybridAttnRatio: sim.hybridAttnRatio
    });

    if (sim.view === "counts") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Expert Token Counts (E0..E${sim.numExperts - 1})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Routing Metrics & Aux Loss", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padX = isCompact ? 24 : 30;
      const topPad = isCompact ? 14 : 22;
      const botPad = handleLayout.sideMounted ? 14 : isCompact ? 48 : 54;
      const rightPad = handleLayout.sideMounted ? handleLayout.sideW + 8 : (isCompact ? 10 : 16);
      const chartW = Math.max(60, left.w - padX - rightPad);
      const chartH = Math.max(32, left.h - topPad - botPad);
      const startX = left.x + padX;
      const startY = left.y + topPad;

      const maxCount = 32;
      const slotW = chartW / sim.numExperts;
      const barW = Math.max(6, slotW - (isCompact ? 4 : 6));

      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const countTicks = chartH >= 40 ? [0, 16, 32] : [0, 32];
      for (const cv of countTicks) {
        const ty = startY + chartH - (cv / maxCount) * chartH;
        ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(startX, ty);
        ctx.lineTo(startX + chartW, ty);
        ctx.stroke();
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(String(cv), startX - 4, ty);
      }

      const capacityLimit = ((32 * sim.topK) / sim.numExperts) * sim.capacityFactor;
      const capY = startY + chartH - clamp(capacityLimit / maxCount, 0, 1) * chartH;

      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(startX, capY);
      ctx.lineTo(startX + chartW, capY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.red;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Cap: ${capacityLimit.toFixed(1)}`, startX + chartW, Math.max(left.y + 10, capY - 3));

      for (let e = 0; e < sim.numExperts; e++) {
        const count = res.expertCounts[e];
        const bH = count <= 0 ? 0 : clamp(count / maxCount, 0, 1) * chartH;
        const bx = startX + e * slotW + (slotW - barW) * 0.5;
        const by = startY + chartH - bH;

        ctx.fillStyle = count > capacityLimit ? PALETTE.red : PALETTE.blue;
        ctx.fillRect(bx, by, barW, bH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`E${e}`, bx + barW * 0.5, startY + chartH + 11);
      }
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 10 : 14);
      const rw = Math.max(60, right.w - (isCompact ? 20 : 28));
      const metrics = [
        { label: `Normalized Entropy: ${res.normalizedEntropy.toFixed(2)}`, val: res.normalizedEntropy, color: PALETTE.blue },
        { label: `Dropped Tokens: ${res.droppedPct.toFixed(1)}%`, val: res.droppedPct / 100, color: res.droppedPct > 5 ? PALETTE.red : PALETTE.green },
        { label: `Active FLOP Ratio: ${res.activeFlopRatio.toFixed(3)}`, val: clamp(res.activeFlopRatio, 0, 1), color: PALETTE.purple },
        { label: `Aux Loss Value: ${res.auxLossValue.toFixed(3)}`, val: clamp(res.auxLossValue / 4.0, 0, 1), color: PALETTE.orange }
      ];
      const rowPitch = clamp(Math.floor((right.h - 10) / metrics.length), 22, 46);
      const barH = rowPitch < 28 ? 7 : 10;
      let ry = right.y + (rowPitch < 28 ? 10 : 16);

      ctx.textBaseline = "alphabetic";
      for (const m of metrics) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = rowPitch < 28 ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.label, rx, ry);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry + 4, rw, barH);
        ctx.fillStyle = m.color;
        ctx.fillRect(rx, ry + 4, rw * clamp(m.val, 0, 1), barH);
        ry += rowPitch;
      }
      ctx.restore();
    } else if (sim.view === "heatmap") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Routing Heatmap (Tokens x Experts)", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Entropy & Gating Summary", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padLeft = isCompact ? 22 : 28;
      const padRight = handleLayout.sideMounted ? handleLayout.sideW + 8 : isCompact ? 8 : 14;
      const topPad = isCompact ? 8 : 14;
      const botPad = handleLayout.sideMounted ? 14 : isCompact ? 46 : 52;
      const gridW = Math.max(60, left.w - padLeft - padRight);
      const gridH = Math.max(32, left.h - topPad - botPad);
      const startX = left.x + padLeft;
      const startY = left.y + topPad;

      const rows = res.routingHeatmap.length;
      const cols = sim.numExperts;
      const cellW = gridW / cols;
      const cellH = gridH / Math.max(1, rows);
      const rowLabelStep = cellH < 6.5 ? 3 : cellH < 10 ? 2 : 1;

      for (let r = 0; r < rows; r++) {
        if (r % rowLabelStep === 0) {
          ctx.fillStyle = PALETTE.sub;
          ctx.font = cellH < 6.5 ? "7.5px sans-serif" : isCompact ? "8px sans-serif" : "9px sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`T${r}`, startX - 4, startY + r * cellH + cellH * 0.5);
        }

        for (let c = 0; c < cols; c++) {
          const val = clamp(res.routingHeatmap[r]?.[c] ?? 0, 0, 1);
          const cx = startX + c * cellW;
          const cy = startY + r * cellH;
          ctx.fillStyle = `rgba(42, 120, 214, ${0.12 + val * 0.88})`;
          ctx.fillRect(cx, cy, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
        }
      }

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      for (let c = 0; c < cols; c++) {
        ctx.fillText(`E${c}`, startX + c * cellW + cellW * 0.5, startY + gridH + 11);
      }
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 10 : 14);
      const rw = Math.max(60, right.w - (isCompact ? 20 : 28));
      const rowStep = clamp(Math.floor((right.h - 24) / 5), 16, 26);
      let ry = right.y + (rowStep < 20 ? 12 : 18);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rowStep < 20 ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Router Temp: ${sim.routerTemp.toFixed(2)}`, rx, ry);
      ry += rowStep;
      ctx.fillText(`Normalized Entropy: ${res.normalizedEntropy.toFixed(2)}`, rx, ry);
      ry += rowStep;
      ctx.fillText(`Dropped Tokens: ${res.droppedPct.toFixed(1)}%`, rx, ry);
      ry += rowStep;
      ctx.fillText(`Aux Loss: ${res.auxLossValue.toFixed(3)}`, rx, ry);
      ry += rowStep;

      // Color scale bar
      const grad = ctx.createLinearGradient(rx, 0, rx + rw, 0);
      grad.addColorStop(0, "rgba(42, 120, 214, 0.12)");
      grad.addColorStop(1, "rgba(42, 120, 214, 1.0)");
      ctx.fillStyle = grad;
      ctx.fillRect(rx, ry - 4, rw, 8);
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.fillText("P = 0.0 (idle)", rx, ry + 14);
      ctx.textAlign = "right";
      ctx.fillText("P = 1.0 (sharp)", rx + rw, ry + 14);
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Attention-SSM Hybrid Tradeoff (128K)", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "32-Layer Hybrid Stack & Memory", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      // Left panel: Hybrid curve (Attention Ratio 0..100% vs Long Recall & KV Cache GiB)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padLeft = isCompact ? 30 : 38;
      const padRight = (isCompact ? 32 : 40) + (handleLayout.sideMounted ? handleLayout.sideW + 4 : 0);
      const topPad = isCompact ? 18 : 22;
      const botPad = handleLayout.sideMounted ? 14 : isCompact ? 48 : 54;
      const plotW = Math.max(60, left.w - padLeft - padRight);
      const plotH = Math.max(32, left.h - topPad - botPad);
      const px0 = left.x + padLeft;
      const py0 = left.y + topPad;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(px0, py0, plotW, plotH);
      ctx.strokeRect(px0, py0, plotW, plotH);

      // Legend at top
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Recall % (left)", px0, py0 - 5);
      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("KV GiB (right)", px0 + plotW, py0 - 5);

      const maxKv = 16.0;
      const minRecall = 0.4;
      const maxRecall = 1.0;
      const ratioToX = (r: number) => px0 + clamp(r, 0, 1) * plotW;
      const recallToY = (rec: number) => py0 + plotH - clamp((rec - minRecall) / (maxRecall - minRecall), 0, 1) * plotH;
      const kvToY = (kv: number) => py0 + plotH - clamp(kv / maxKv, 0, 1) * plotH;

      // Grid lines + Y-axis ticks
      ctx.font = "8px sans-serif";
      for (const frac of [0, 0.5, 1]) {
        const gy = py0 + plotH * (1 - frac);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.beginPath();
        ctx.moveTo(px0, gy);
        ctx.lineTo(px0 + plotW, gy);
        ctx.stroke();

        const recVal = Math.round((minRecall + frac * (maxRecall - minRecall)) * 100);
        const kvVal = (frac * maxKv).toFixed(0);
        ctx.fillStyle = PALETTE.blue;
        ctx.textAlign = "right";
        ctx.fillText(`${recVal}%`, px0 - 4, gy + 3);
        ctx.fillStyle = PALETTE.orange;
        ctx.textAlign = "left";
        ctx.fillText(`${kvVal}G`, px0 + plotW + 4, gy + 3);
      }

      // Clipped curves
      ctx.save();
      ctx.beginPath();
      ctx.rect(px0, py0, plotW, plotH);
      ctx.clip();

      // Long Recall curve (blue)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.hybridCurve.forEach((pt, idx) => {
        const x = ratioToX(pt.attnRatio);
        const y = recallToY(pt.longRecall);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // KV Cache curve (orange)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.hybridCurve.forEach((pt, idx) => {
        const x = ratioToX(pt.attnRatio);
        const y = kvToY(pt.kvCacheGiB);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Active ratio vertical line + dots
      const activeX = ratioToX(sim.hybridAttnRatio);
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(activeX, py0);
      ctx.lineTo(activeX, py0 + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      const activeRecY = recallToY(res.hybridLongRecall);
      const activeKvY = kvToY(res.hybridKvCacheGiB);
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(activeX, activeRecY, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(activeX, activeKvY, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // X-axis ticks cleanly above bottom handle
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
      ctx.textAlign = "center";
      for (const r of [0, 0.25, 0.5, 0.75, 1.0]) {
        ctx.fillText(`${Math.round(r * 100)}%`, ratioToX(r), py0 + plotH + 11);
      }
      ctx.restore();

      // Right panel: 32-layer grid + memory/recall bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 10 : 14);
      const rw = Math.max(60, right.w - (isCompact ? 20 : 28));
      const totalLayers = 32;
      const attnLayers = Math.round(sim.hybridAttnRatio * totalLayers);

      let ry = right.y + (isCompact ? 12 : 16);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Attn+MoE: ${attnLayers} | SSM+MoE: ${totalLayers - attnLayers}`, rx, ry);
      ry += isCompact ? 6 : 8;

      const cols = 16;
      const rows = 2;
      const tileGap = 3;
      const tileW = Math.max(4, (rw - tileGap * (cols - 1)) / cols);
      const tileH = isCompact ? 10 : 14;
      for (let i = 0; i < totalLayers; i++) {
        const col = i % cols;
        const row = Math.floor(i / cols);
        // Distribute attention layers evenly across the 32-layer stack via Bresenham interleaving
        const isAttn = Math.floor(((i + 1) * attnLayers) / totalLayers) > Math.floor((i * attnLayers) / totalLayers);
        ctx.fillStyle = isAttn ? PALETTE.blue : PALETTE.green;
        ctx.fillRect(rx + col * (tileW + tileGap), ry + row * (tileH + tileGap), tileW, tileH);
      }
      ry += rows * (tileH + tileGap) + (isCompact ? 12 : 18);

      const barH = isCompact ? 8 : 10;
      const gapY = isCompact ? 22 : 28;
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText(`128K KV Memory: ${res.hybridKvCacheGiB.toFixed(2)} / 16.0 GiB`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rx, ry + 4, rw * clamp(res.hybridKvCacheGiB / 16.0, 0, 1), barH);

      ry += gapY;
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Long-Range Recall: ${(res.hybridLongRecall * 100).toFixed(1)}%`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry + 4, rw * clamp(res.hybridLongRecall, 0, 1), barH);
      ctx.restore();
    }

    const handles = labL5SparseMoeRoutingHybrids.getHandles
      ? labL5SparseMoeRoutingHybrids.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        labelOffsetY: handleLayout.labelOffsetY,
        bounds: panels.left
      });
    }
  },

  Inspector: LabL5Inspector
};
