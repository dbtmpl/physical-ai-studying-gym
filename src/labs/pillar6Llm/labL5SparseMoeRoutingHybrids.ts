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
      body: "Imagine an emergency clinic staffed by eight specialist doctors labeled `E0` through `E7`. If every patient had to visit all eight doctors, the waiting room would stall even for a simple sprain. A standard dense transformer layer hits that exact bottleneck because every token runs through the same huge **Feed-Forward Network** (FFN), which is the multilayer perceptron block that transforms each token independently. A sparse **Mixture-of-Experts** (MoE) layer replaces that single dense block with eight smaller specialist FFNs plus a lightweight **router**, a small linear gate that scores which specialists fit each incoming token best.\n\nWhy is this design so powerful? It decouples total stored knowledge (all eight experts) from per-token compute (running only one or two chosen experts), letting frontier models scale parameters massively without blowing up speed. On screen right now in the left (or top) panel, blue bars show how many tokens each specialist `E0` through `E7` receives against the dashed red hardware buffer ceiling (`Cap`), turning red whenever a specialist overflows. The right (or bottom) panel plots four live gauges above the drag handle: normalized routing entropy, dropped token percentage, active floating-point operation (`FLOP`) ratio, and load-balance loss. Next, we zoom into how the router picks specialists for each token.",
      callout: "Sparse MoE scales total parameter capacity freely while activating only a small fraction of experts per token.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 }
    },
    {
      id: "intro-2",
      kicker: "Token Gating",
      title: "Top-K Token-to-Expert Routing",
      body: "Slide 1 introduced our eight specialist subnetworks, but how does an individual token choose which specialist to visit? First, the router multiplies the token vector by a compact weight matrix to produce one raw compatibility score, called a **logit**, for every expert. Next, the **softmax** function converts those raw logits into positive routing probabilities that add up to `1.0`. Instead of activating all eight specialists, **Top-K gating** executes only the $k$ highest-scoring experts and combines their outputs using their routing probabilities.\n\nWhy do we limit $k$ to one or two instead of blending all eight? Activating every expert would collapse back into expensive dense compute and erase the speed advantage of sparsity. Right now the simulation shows Switch **Top-1** routing, which runs just `1/8` (`0.125`) of a dense eight-expert FFN per token, half the active FLOPs of **Top-2** routing (`2/8`, or `0.250`). Remarkably, even with one active expert per token, the model still stores specialized knowledge across all eight parameter banks. Next, we uncover what goes wrong when this router trains without guardrails.",
      callout: "Choosing Top-1 instead of Top-2 routing cuts active per-token feed-forward compute exactly in half.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 1 }
    },
    {
      id: "intro-3",
      kicker: "Routing Pathology",
      title: "The Routing Collapse Feedback Loop",
      body: "Slide 2 showed how cleanly Top-K gating saves compute, so you might wonder why we cannot let the router learn freely from cross-entropy loss alone. Left unconstrained during training, sparse routers fall into a rich-get-richer feedback loop called **routing collapse**. Whichever experts happen to win early tokens receive more gradient updates, improve faster than their peers, and attract even more tokens on the next batch until a tiny clique monopolizes the entire layer.\n\nWhy is routing collapse a systems artifact we must fix? Starved specialists hold dead weights that consume expensive GPU memory while contributing nothing, and overloaded specialists slam into fixed hardware buffer limits. Look at the left panel right now with load-balance weight at `0.0` and a tight buffer ceiling (`Cap: 6.0`): `E0` and `E1` swallow all `32` tokens each, turn bright red above the dashed cap line, and drop `81.3%` of dispatched slots while `E2` through `E7` sit empty at zero. That collapse crushes **normalized entropy**, a `0` to `1` measure of how evenly routing spreads across experts, down to `0.28`. Next, we introduce the auxiliary penalty that breaks this loop.",
      callout: "Without load balancing, a few dominant experts monopolize tokens, waste memory, and trigger massive token dropping.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 0.75, topK: 2 }
    },
    {
      id: "intro-4",
      kicker: "Auxiliary Loss",
      title: "Switch Transformer Load-Balancing Loss",
      body: "Slide 3 revealed how unconstrained routing starves six out of eight specialists. To cure routing collapse, Switch Transformers add a smooth extra training objective called the **auxiliary load-balancing loss**. Ideally we would penalize uneven token counts directly, yet hard Top-K selection is a step function with zero gradient almost everywhere. The Switch loss solves that obstacle by multiplying two quantities for each expert $i$: the actual fraction of tokens dispatched to it ($f_i$) and the smooth average router probability assigned to it across the batch ($P_i$).\n\nMultiplying their sum by the expert count $N = 8$ and a tuning weight $\\alpha$ gives $\\alpha N \\sum_{i=1}^{N} f_i P_i$. That product reaches its minimum only when every expert receives an equal $1/N$ share of both tokens and probability mass, supplying clean gradients through $P_i$ that lower logits on overloaded experts and rescue starved ones. Look at the canvas now with strong load balancing active: all eight blue bars sit near equal height below the dashed red cap, dropped tokens vanish, and normalized entropy climbs to `0.95`. Next, we pair sparse MoE layers with a second memory breakthrough for long contexts.",
      callout: "The Switch auxiliary loss supplies smooth gradients that pull overloaded experts down and revive starved specialists.",
      presetPatch: { view: "counts", auxAlpha: 0.8, capacityFactor: 1.5, topK: 2 }
    },
    {
      id: "intro-5",
      kicker: "Hybrid Layer Stacks",
      title: "Interleaving Attention, SSM, and MoE Layers",
      body: "Slides 1 through 4 showed how sparse MoE slashes feed-forward compute while keeping every expert balanced. However, a transformer block has two halves: the FFN and the sequence-mixing layer. Pure **self-attention** layers from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) remember past tokens by storing a **Key-Value (KV) cache** that grows linearly with sequence length, reaching `16.00 GiB` across `32` layers at `128K` context. In contrast, **State-Space Model (SSM)** layers from [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) compress all prior history into a tiny fixed-size recurrent state of just `0.002 GiB` per layer regardless of prompt length.\n\nWhy not replace every attention layer with an SSM? Pure SSMs approximate exact long-range lookup, whereas attention excels at retrieving a single distant fact verbatim. Interleaving both families gives us the best of each world. On screen in the `Attn-SSM Hybrid` view, the left panel curves trade `128K` memory against long-range recall, and the right panel shows a `32`-layer stack with `25%` blue attention layers and `75%` green SSM layers. That mix cuts `128K` cache memory by nearly `75%` down to `4.05 GiB` while keeping recall at `90.5%`. Next, take the controls to diagnose and fix each regime yourself.",
      callout: "Interleaving sparse MoE with an attention-SSM stack cuts 128K context memory nearly 4x while preserving strong recall.",
      presetPatch: { view: "hybrid", hybridAttnRatio: 0.25, auxAlpha: 0.8, capacityFactor: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Curing Routing Collapse with Auxiliary Loss",
      body: "Right now you are looking at severe routing collapse in `Counts & Gauges` view. Early router bias funnels all `32` tokens into `E0` and `E1` while leaving `E2` through `E7` completely idle at zero. Those two red bars blast far past the dashed `Cap: 10.0` buffer line, dropping `68.8%` of dispatched slots and depressing normalized entropy in the right panel to `0.59`.\n\nWhy does this matter for a real model? You still pay full GPU memory to store all six starved specialists even though they never learn or contribute to outputs. Use the load-balancing penalty control (or drag the bottom handle horizontally) to apply enough balancing pressure that starved experts wake up, overflow bars retreat, and normalized routing entropy approaches uniform utilization.",
      tryPrompt: "Apply enough load-balancing pressure to break routing collapse so starved experts wake up and normalized routing entropy climbs near uniform utilization.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 },
      visibleControls: ["auxAlpha"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just broke the rich-get-richer routing collapse loop using the Switch auxiliary objective. Because the loss multiplies each expert's hard dispatch fraction by its smooth mean router probability, any overloaded specialist pays a steep gradient penalty that lowers its router logits. Redistributing those logits wakes idle experts E2 through E7, pushes normalized entropy from 0.59 up near 0.95, and prevents massive capacity waste.",
      takeaway: "Auxiliary load balancing supplies smooth gradients that prevent routing collapse and keep every expert active.",
      goal: {
        prompt: "Break routing collapse in Counts view so starved experts wake up and normalized routing entropy climbs near uniform utilization.",
        hint: "Increase the Load-Balance Alpha control (or drag the handle right) until the red overflow bars recede and idle specialists E2 through E7 begin sharing the token load.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.auxAlpha >= 0.7,
        progressText: (sim: LabL5Sim) => {
          const res = computeSparseMoeRouting({
            numExperts: sim.numExperts,
            topK: sim.topK,
            auxAlpha: sim.auxAlpha,
            capacityFactor: sim.capacityFactor,
            routerTemp: sim.routerTemp,
            hybridAttnRatio: sim.hybridAttnRatio
          });
          return `Norm entropy = ${res.normalizedEntropy.toFixed(2)} | Dropped = ${res.droppedPct.toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Switch Load-Balancing Loss",
        formula: "\\mathcal{L}_{\\text{aux}} = \\alpha N \\sum_{i=1}^N f_i P_i",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "During pre-training of an 8-expert MoE model with no auxiliary load-balancing loss, validation loss plateaus early even though hardware utilization looks busy. What is happening inside the MoE layers?",
        options: [
          "All eight experts converge to bit-identical weight matrices because of gradient averaging.",
          "A few early-winning experts capture nearly all tokens and overflow their buffers while the remaining experts starve with zero updates.",
          "Active FLOPs per token automatically double on every epoch until memory runs out.",
          "Router softmax probabilities flatten to exact uniformity, erasing expert specialization."
        ],
        correctIndex: 1,
        hint: "Think about the positive feedback loop between winning tokens, receiving gradients, and attracting future tokens.",
        explanation: "Without load balancing, experts that win early batches improve faster and attract even more tokens. This routing collapse leaves most experts untrained while overloading the dominant ones and dropping overflow tokens."
      }
    },
    {
      id: "step-2",
      title: "Switch Routing Top-1 Compute Reduction",
      body: "In Step 1 you restored healthy balance across all eight specialists. Now inspect the purple `Active FLOP Ratio` bar in the right panel: routing each token to two specialists runs `0.250` (`2/8`) of a dense eight-expert feed-forward block. Every second specialist requires another matrix multiplication and another round of cross-GPU token shuffling.\n\nSwitch Transformers asked a simple question: can a single well-matched specialist handle each token almost as well as a pair? Use the expert selection control to cut active per-token feed-forward compute in half while keeping all eight specialist parameter banks available in the layer. Watch how the purple compute ratio bar responds immediately.",
      tryPrompt: "Cut active per-token feed-forward compute in half while preserving all eight specialist parameter banks.",
      presetPatch: { view: "counts", topK: 2, auxAlpha: 0.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Sparsity",
          title: "Halving Compute via Top-1 Gating",
          body: "In Step 1 you broke routing collapse so every specialist contributes during training. Now we look at a core architectural choice: how many experts should each token visit per layer? Dispatching a token to two specialists blends two subnetworks, which helps smooth gradients, yet it forces two separate FFN matrix multiplies and doubles all-to-all token communication across distributed GPUs.\n\nSwitch routing simplifies this step by sending each token to only its single highest-scoring specialist. That design cuts active feed-forward floating-point operations and cross-device traffic cleanly in half while keeping the full eight-expert parameter bank intact for diverse inputs. Next, you will measure that exact compute reduction on the live gauges.",
          callout: "Top-1 gating trades a small amount of multi-expert blending for a clean 2x drop in active compute and dispatch traffic."
        }
      ],
      visibleControls: ["topK"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just reproduced the core Switch Transformer efficiency gain. Because active feed-forward compute scales linearly as k divided by N, activating one specialist instead of two per token cuts per-token FFN arithmetic from 0.250 down to 0.125 and halves cross-GPU token dispatch volume, without shrinking total stored model parameters.",
      takeaway: "Top-1 Switch routing halves active feed-forward compute and communication while preserving full parameter capacity.",
      goal: {
        prompt: "Cut active per-token feed-forward compute in half while retaining all eight experts.",
        hint: "Change the Experts per Token selector so each incoming token is routed to only one specialist instead of two.",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.topK === 1,
        progressText: (sim: LabL5Sim) => `Active FLOP ratio = ${(sim.topK / sim.numExperts).toFixed(3)} (Top-${sim.topK})`
      },
      formalization: {
        label: "Active Compute Ratio",
        formula: "\\text{Active FLOP Ratio} = \\frac{k}{N}",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "A systems team switches a 64-expert MoE layer from Top-2 gating to Top-1 Switch gating while keeping total parameters fixed. What is the main architectural tradeoff?",
        options: [
          "Layer normalization is no longer needed, but total stored parameters shrink by half.",
          "Active FFN FLOPs and all-to-all dispatch traffic per token drop by half, at the cost of less multi-expert blending per token.",
          "Token dropping becomes mathematically impossible regardless of expert buffer capacity.",
          "Softmax gating collapses into a fixed uniform average across all 64 experts."
        ],
        correctIndex: 1,
        hint: "Compare how many expert matrix multiplies and network sends occur per token under k = 1 versus k = 2.",
        explanation: "Moving from k = 2 to k = 1 halves both the per-token FFN compute ratio k/N and cross-device token dispatch volume while keeping all 64 expert weight banks stored, trading away pairwise expert blending."
      }
    },
    {
      id: "step-3",
      title: "Expert Capacity Buffers and Dropped Tokens",
      body: "Even with strong load balancing active and normalized entropy sitting at `0.96`, real token batches fluctuate randomly from step to step. Look at the left panel right now: the dashed red hardware buffer ceiling (`Cap: 6.0`) sits below the average balanced load of `8` tokens per specialist, turning seven bars red and dropping `32.8%` of dispatched token slots.\n\nWhy does that matter? Dropped tokens skip their specialist FFN completely and pass forward untouched through the residual skip connection, hurting language modeling quality. Adjust the expert buffer headroom (using the slider or dragging the bottom handle vertically) until the dashed red cap clears natural routing surges and brings dropped token slots below `5%`.",
      tryPrompt: "Provide enough expert buffer headroom to absorb random routing surges and bring dropped token slots below 5%.",
      presetPatch: { view: "counts", capacityFactor: 0.75, auxAlpha: 1.0, topK: 2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hardware Buffers",
          title: "Static Tensor Shapes vs. Dynamic Routing",
          body: "Steps 1 and 2 balanced average expert loads and tuned active compute, yet real GPU and TPU kernels face a strict hardware constraint. Unlike flexible Python lists, compiled accelerator kernels require fixed, pre-allocated tensor shapes before a forward pass starts, so every expert receives a rigid slot budget.\n\nWe control that budget with the **Capacity Factor** (`CF`), which multiplies the uniform average token load `(Tokens * k / N)` by a safety margin and rounds up to an integer slot count. If a sudden topic burst routes extra tokens to one specialist, overflow tokens cannot expand the tensor; they are dropped from that expert and forwarded along the residual skip path. Raising `CF` prevents quality-degrading drops at the honest systems cost of extra zero-padded buffer memory and idle slot FLOPs.",
          callout: "Larger capacity factors guard against routing bursts at the cost of extra zero-padded buffer memory."
        }
      ],
      visibleControls: ["capacityFactor"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just solved the classic static-buffer sizing tradeoff in MoE systems. Expanding the capacity buffer above the uniform expected load gives every expert enough headroom to absorb random batch-to-batch fluctuations without clipping bars at the ceiling. Although unused buffer slots add modest padding overhead, cutting dropped tokens below 5% preserves full expert FFN processing across the sequence.",
      takeaway: "Generous capacity buffers absorb uneven batch surges so tokens are processed instead of dropped onto the residual path.",
      goal: {
        prompt: "Expand expert hardware buffer headroom so dropped overflow tokens fall below 5%.",
        hint: "Raise the Capacity Factor slider (or drag the bottom handle upward) until the dashed red cap line sits comfortably above the specialist token bars.",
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
          return `Dropped slots = ${res.droppedPct.toFixed(1)}% | Cap = ${Math.ceil(((32 * sim.topK) / sim.numExperts) * sim.capacityFactor)}`;
        }
      },
      formalization: {
        label: "Expert Buffer Capacity",
        formula: "C = \\left\\lceil \\frac{\\text{Tokens} \\cdot k}{N} \\cdot \\text{CF} \\right\\rceil",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "During a compiled TPU or GPU forward pass, 14 tokens route to Expert 3 whose static capacity buffer holds only 12 slots. What happens to the extra 2 overflow tokens?",
        options: [
          "The accelerator dynamically reallocates a larger contiguous buffer mid-kernel with zero overhead.",
          "The 2 overflow tokens are dropped from Expert 3's FFN and forwarded unchanged via the residual connection.",
          "The batch size automatically shrinks by 2 tokens for all downstream attention layers.",
          "The router pauses execution and moves Expert 3's weights onto host CPU memory."
        ],
        correctIndex: 1,
        hint: "Compiled accelerator graphs keep fixed tensor shapes, so overflow tokens bypass the full expert subnetwork.",
        explanation: "To preserve static tensor shapes without costly dynamic reallocation, overflow tokens skip the saturated expert FFN and pass through the residual skip connection, which degrades accuracy if dropping is frequent."
      }
    },
    {
      id: "step-4",
      title: "Smoothing Router Temperatures in Heatmap View",
      body: "Bar charts of total token counts hide a crucial detail: how confident or uncertain is the router on each individual token? Here in the `Routing Heatmap` view, ten sample tokens (`T0` through `T9`) form the rows and eight specialists (`E0` through `E7`) form the columns, shaded from pale (`P = 0.0`) to deep blue (`P = 1.0`). Right now the router is running cold, locking every token row rigidly onto a single bright square and driving normalized entropy down to `0.23`.\n\nWhy can overly sharp gating hurt early training? Near-zero weights on runner-up experts choke off gradient exploration before specialists have differentiated. Use the router temperature control (or drag the handle horizontally) to warm the softmax gate until those rigid one-hot locks soften into diffuse probability bands with high routing entropy.",
      tryPrompt: "Warm the softmax gate in Routing Heatmap view so rigid one-hot token locks soften into diffuse, high-entropy distributions across experts.",
      presetPatch: { view: "heatmap", routerTemp: 0.3, numExperts: 8, auxAlpha: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Gating Contrast",
          title: "Reading Token-by-Expert Routing Heatmaps",
          body: "In Steps 1 through 3 we inspected aggregate counts across a whole batch, which cannot tell whether each token chose its expert decisively or barely broke a tie. Now we switch to a token-by-expert **routing heatmap** where each row is one token (`T0` through `T9`) and each column is one specialist (`E0` through `E7`).\n\nBefore applying softmax, the router divides raw compatibility scores (logits $s_i$) by a positive scalar called **Router Temperature** $T$. A cold temperature exaggerates tiny logit differences into near-binary one-hot picks, starving runner-up specialists of gradient signal. A warm temperature compresses logit gaps so probability spreads smoothly across neighboring columns, encouraging healthier exploration early in training before routing sharpens later.",
          callout: "Warm router temperatures soften logit contrast so multiple experts share probability mass and gradients."
        }
      ],
      visibleControls: ["view", "routerTemp"],
      visibleLayers: ["heatmap"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just controlled the sharpness of categorical softmax gating via temperature scaling. Dividing logits by a warmer temperature T shrinks score gaps before exponentiation, preventing runner-up experts from collapsing to zero weight. Visually, each row softens from one dark square into a multi-column band as normalized entropy climbs from 0.23 toward 0.90.",
      takeaway: "Router temperature scales logit contrast before softmax, tuning the tradeoff between sharp selection and exploratory entropy.",
      goal: {
        prompt: "Soften the sharp one-hot heatmap locks into smooth, high-entropy probability bands across experts.",
        hint: "Increase the Router Temperature slider (or drag the handle right) in Routing Heatmap view until each row spreads pale-to-medium blue shading across several columns.",
        check: (sim: LabL5Sim) => sim.view === "heatmap" && sim.routerTemp >= 1.5,
        progressText: (sim: LabL5Sim) => {
          const res = computeSparseMoeRouting({
            numExperts: sim.numExperts,
            topK: sim.topK,
            auxAlpha: sim.auxAlpha,
            capacityFactor: sim.capacityFactor,
            routerTemp: sim.routerTemp,
            hybridAttnRatio: sim.hybridAttnRatio
          });
          return `Heatmap entropy = ${res.normalizedEntropy.toFixed(2)} | Temp = ${sim.routerTemp.toFixed(1)}`;
        }
      },
      formalization: {
        label: "Temperature-Scaled Softmax",
        formula: "P_i = \\frac{\\exp(s_i / T)}{\\sum_{j=1}^N \\exp(s_j / T)}",
        citations: ["jang2017gumbel"]
      },
      microCheck: {
        question: "If a router produces logits [2.0, 1.5, 0.2, -0.4] for four experts, what happens to the gating distribution and gradient exploration when you warm the temperature $T$ from `0.3` to `2.0`?",
        options: [
          "The top logit dominates even more strongly, collapsing the distribution toward a one-hot vector.",
          "Dividing logits by a larger $T$ shrinks score gaps before exponentiation, raising entropy and giving runner-up experts meaningful weight.",
          "All four probabilities become negative, disabling the capacity factor buffer.",
          "The highest-ranked expert swaps order with the lowest-ranked expert."
        ],
        correctIndex: 1,
        hint: "Compare the ratio $(s_1 - s_2)/T$ when $T = 0.3$ versus $T = 2.0$; note that dividing by a positive $T$ preserves rank order.",
        explanation: "Warming $T$ compresses positive logit differences without changing rank order, flattening the softmax distribution into higher entropy so runner-up specialists stay active in gradient flow."
      }
    },
    {
      id: "step-5",
      title: "Balancing Attention and SSM Layers in Hybrid MoE",
      body: "Sparse MoE shrinks feed-forward compute dramatically, yet it does not shrink the growing Key-Value cache of pure self-attention layers. Look at the `32`-layer stack on the right panel right now at `100%` blue attention: serving a `128K`-token prompt demands `16.00 GiB` of KV memory (orange bar) to achieve `99.9%` long-range recall (blue bar).\n\nReplacing most attention blocks with green constant-state SSM layers breaks that long-context memory wall while keeping a few attention blocks for exact verbatim retrieval. In the `Attn-SSM Hybrid` view, reconfigure the layer mix (via the slider or drag handle) so `128K` context memory drops by at least three-quarters compared to pure attention while maintaining strong long-range recall.",
      tryPrompt: "Reconfigure the 32-layer stack into an attention-SSM hybrid that cuts 128K KV memory by at least 75% while preserving strong recall.",
      presetPatch: { view: "hybrid", hybridAttnRatio: 1.0, auxAlpha: 0.8, capacityFactor: 1.5 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Hybrid Architectures",
          title: "Why Pure Attention Hits a Long-Context Memory Wall",
          body: "Steps 1 through 4 mastered sparse expert routing inside the feed-forward block, yet long-context inference still collides with a separate memory wall in the sequence-mixing block. Standard self-attention from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) delivers exact associative recall across any distance, but its KV cache expands linearly with both sequence length and layer count.\n\nSelective state-space layers from [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) instead maintain a fixed-size recurrent summary (`0.002 GiB` per layer here) that never bloats with prompt length, though pure recurrence loses some verbatim needle-in-a-haystack precision. Modern hybrid MoE models such as Jamba interleave both families in one stack, keeping a small share of attention layers for sharp retrieval while letting SSM layers eliminate most KV cache growth. Next, find that sweet spot on the live Pareto curve.",
          callout: "Replacing most attention layers with SSM blocks slashes 128K KV memory while a few attention layers preserve recall."
        }
      ],
      visibleControls: ["view", "hybridAttnRatio"],
      visibleLayers: ["hybrid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just navigated the long-context memory-versus-recall Pareto frontier used in modern hybrid MoE models. Because linear KV-cache growth occurs only inside attention layers (`0.50 GiB` per layer at 128K) while SSM blocks hold a constant `0.002 GiB` state, keeping one attention layer per three SSM layers removes three-quarters of total cache memory (`4.05 GiB`) while retaining over 90% associative recall.",
      takeaway: "Attention-SSM hybrid MoE stacks achieve near-full long-context recall at a fraction of pure-attention KV-cache memory.",
      goal: {
        prompt: "Redesign the 32-layer stack into an attention-SSM hybrid that cuts 128K context memory by at least three-quarters relative to pure attention.",
        hint: "Lower the Attention Layer Share in Attn-SSM Hybrid view so at least three-quarters of the 32-layer grid switches to green constant-state SSM blocks.",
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
          return `128K cache = ${res.hybridKvCacheGiB.toFixed(2)} GiB | Recall = ${(res.hybridLongRecall * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Hybrid 128K State Memory",
        formula: "M_{\\text{hybrid}} = L_{\\text{attn}} M_{\\text{KV}}(S) + (L - L_{\\text{attn}}) M_{\\text{SSM}}",
        citations: ["gu2023mamba", "fedus2022switch"]
      },
      microCheck: {
        question: "Why do Jamba-style hybrid MoE models keep roughly `12.5%` to `25%` self-attention layers instead of switching `100%` of layers to state-space blocks?",
        options: [
          "State-space layers cannot execute matrix operations on modern GPUs.",
          "A small share of attention layers restores exact verbatim associative recall across long contexts while SSM layers eliminate most KV-cache growth.",
          "Self-attention layers remove the need for subword tokenizers in long documents.",
          "Pure attention uses less KV memory than fixed-size recurrent states at 128K context."
        ],
        correctIndex: 1,
        hint: "Compare what fixed-size recurrent states struggle with (exact needle lookup) against what pure attention struggles with (linear cache bloat).",
        explanation: "Fixed-size SSM states compress history with tiny constant memory but approximate exact long-range retrieval. Interleaving a small fraction of attention layers recovers strong needle-in-a-haystack recall at roughly one-quarter the KV-cache cost."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Decoupling Capacity and Compute",
      kicker: "MoE Basics",
      question: "A dense model and a sparse 8-expert Top-2 MoE model spend the same FLOPs per token during inference. Why can the MoE model memorize far more specialized world knowledge?",
      options: [
        "Its sparse router reduces total stored parameters to zero while reusing one shared matrix.",
        "It eliminates self-attention layers completely and replaces them with static lookup tables.",
        "It stores eight distinct expert weight banks in memory while activating only two per token, decoupling parameter count from per-token compute.",
        "It trains without any auxiliary loss, allowing gradients to update all experts identically."
      ],
      correctIndex: 2,
      hint: "Separate total parameters held in memory from active parameters touched by a single token.",
      explanation: "Sparse MoE layers decouple total model capacity from per-token FLOPs by storing many specialist FFNs while executing only the top $k$ selected experts for each token."
    },
    {
      id: "quiz-2",
      title: "Why Switch Loss Multiplies f_i and P_i",
      kicker: "Load Balancing",
      question: "In the Switch load-balancing penalty $\\alpha N \\sum_{i=1}^N f_i P_i$, why do we multiply the hard token dispatch share $f_i$ by the mean router probability $P_i$ instead of differentiating $f_i$ directly?",
      options: [
        "Because differentiating $f_i$ directly would reward sending all tokens to a single expert.",
        "Because hard Top-K token counts $f_i$ are non-differentiable step functions, while $P_i$ carries smooth softmax gradients that push overloaded experts down.",
        "Because $P_i$ freezes router weights at initialization so capacity buffers stay constant.",
        "Because $f_i$ is always larger than $N$ whenever routing entropy approaches 1."
      ],
      correctIndex: 1,
      hint: "Ask which factor in $f_i P_i$ actually has a nonzero derivative with respect to the router logits.",
      explanation: "Hard Top-K assignment counts $f_i$ are piecewise constant with zero gradient. Weighting the differentiable mean softmax probability $P_i$ by $f_i$ creates a smooth convex penalty minimized at uniform $1/N$ utilization."
    },
    {
      id: "quiz-3",
      title: "Static Buffers and Capacity Factor",
      kicker: "Hardware Buffers",
      question: "Even with balanced training (`normalized entropy = 0.96`), why does setting a Capacity Factor of `0.75` still drop nearly a third of token slots on a GPU or TPU?",
      options: [
        "Because static accelerator kernels cap each expert at `CF` times the average load, so `CF < 1.0` allocates fewer total slots than tokens even under perfect balance.",
        "Because Capacity Factor controls the AdamW learning rate decay across training epochs.",
        "Because `CF = 0.75` forces three-quarters of attention heads to shut off during decoding.",
        "Because GPUs automatically move overflow tokens to disk storage whenever batch size exceeds 16."
      ],
      correctIndex: 0,
      hint: "Check the formula $C = \\lceil (\\text{Tokens} \\cdot k / N) \\cdot \\text{CF} \\rceil$ when `CF` is less than `1.0`.",
      explanation: "Compiled kernels require fixed per-expert buffer sizes. When `CF < 1.0`, every expert's fixed slot budget sits strictly below the uniform average load, guaranteeing heavy token dropping onto the residual skip path."
    },
    {
      id: "quiz-4",
      title: "Top-1 vs Top-2 Engineering Tradeoff",
      kicker: "Efficiency",
      question: "You convert an 8-expert MoE transformer from Top-2 gating to Top-1 Switch gating while keeping expert width unchanged. Which combination of effects occurs?",
      options: [
        "Active FFN FLOPs double per token while total stored parameters drop by half.",
        "Token dropping disappears completely even at capacity factor `0.75`.",
        "Routing entropy locks permanently at `1.0` regardless of router temperature.",
        "Active FFN FLOPs and all-to-all token dispatch volume drop by half, trading away pairwise expert blending per token."
      ],
      correctIndex: 3,
      hint: "Count how many experts each token executes and communicates with when $k$ drops from `2` to `1`.",
      explanation: "Switching from Top-2 to Top-1 halves the active compute ratio $k/N$ (from `2/8` to `1/8`) and halves cross-device dispatch traffic while keeping all eight expert parameter banks available."
    },
    {
      id: "quiz-5",
      title: "Router Temperature and Exploration",
      kicker: "Gating",
      question: "Early in training, an MoE heatmap shows every token row collapsing onto a single dark-blue cell (`entropy = 0.23`), stalling specialization across runner-up experts. What happens when you raise router temperature $T$?",
      options: [
        "Temperature cancels out inside softmax and leaves the heatmap unchanged.",
        "Higher temperature sharpens the winning logit even further, driving entropy to zero.",
        "Dividing logits by a larger $T$ shrinks score gaps before exponentiation, flattening probability mass across multiple experts for smoother gradient exploration.",
        "Raising temperature forces every expert buffer capacity to double automatically."
      ],
      correctIndex: 2,
      hint: "Look at how $s_i / T$ behaves inside $\\exp(s_i / T)$ as $T$ grows larger.",
      explanation: "Increasing temperature $T$ scales down logit differences before softmax exponentiation, lifting gating entropy and letting runner-up experts receive useful gradient signal."
    },
    {
      id: "quiz-6",
      title: "Attention-SSM Hybrid Memory Wall",
      kicker: "Hybrids",
      question: "At `128K` context length, a `32`-layer pure-attention MoE model requires `16.00 GiB` of KV cache per request. Replacing `24` attention layers with selective SSM layers (`0.002 GiB` fixed state each) changes memory and recall how?",
      options: [
        "Total state memory quadruples because recurrent SSM states grow quadratically with context length.",
        "Total 128K state memory drops nearly 75% to roughly `4.05 GiB` while the 8 retained attention layers preserve over `90%` long-range associative recall.",
        "KV-cache memory stays at `16.00 GiB` because MoE routing duplicates every key across all eight experts.",
        "Long-range recall drops to `0%` because SSM layers cannot propagate information past 16 tokens."
      ],
      correctIndex: 1,
      hint: "Multiply `8` attention layers by `0.50 GiB` and add `24` SSM layers at `0.002 GiB` each.",
      explanation: "Only the `8` attention layers store a sequence-length-dependent KV cache (`4.00 GiB`), while the `24` SSM layers add only `0.048 GiB` total, cutting `128K` memory nearly 4x while retaining strong exact retrieval."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Conditional Computation and Parameter-FLOP Decoupling",
      category: "architecture",
      markdown: "In a dense transformer block, FFN FLOPs per token scale proportionally to total FFN parameters ($\\approx 2 \\cdot N_{\\text{FFN}}$ multiply-adds). A sparse Mixture-of-Experts layer replaces one dense FFN with $N$ independent experts $E_1, \\dots, E_N$ and a linear router $W_r \\in \\mathbb{R}^{N \\times d}$. Because only $k \\ll N$ experts execute per token, total FFN capacity grows by a factor of $N$ while per-token FFN arithmetic stays bounded by $k/N$ of the equivalent dense width, following the sparse Chinchilla compute-versus-capacity frontier.",
      formula: "y(x) = \\sum_{i \\in \\text{Top-}k(G(x))} G_i(x)\\, E_i(x), \\quad G(x) = \\text{Softmax}(W_r x)",
      citations: ["fedus2022switch", "hoffmann2022chinchilla"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Top-K Sparse Gating and Straight-Through Gradient Flow",
      category: "architecture",
      markdown: "Top-$k$ gating computes router probabilities $p_i(x) = \\text{Softmax}(W_r x)_i$, selects the top $k$ indices $\\mathcal{T}_k(x)$, and weights the selected expert outputs by $p_i(x)$ (often renormalized across $\\mathcal{T}_k$ for $k > 1$). Multiplying the expert output by the continuous scalar $p_i(x)$ is critical: even under Top-1 Switch routing, the scalar gate $p_{i^*}(x)$ gives the router weights $W_r$ a direct gradient path $\\partial y / \\partial p_{i^*} = E_{i^*}(x)$ during backpropagation.",
      formula: "y(x) = \\sum_{i \\in \\mathcal{T}_k(x)} \\frac{p_i(x)}{\\sum_{j \\in \\mathcal{T}_k} p_j(x)}\\, E_i(x)",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Dynamics of Routing Collapse and Normalized Entropy",
      category: "theory",
      markdown: "Routing collapse is a self-reinforcing dynamical instability: experts with slightly larger initial router logits receive more tokens, accumulate larger gradient steps, reduce their local loss faster, and earn even higher router scores on subsequent batches. We track routing health via **normalized Shannon entropy** $\\bar{H} = -\\frac{1}{T \\ln N} \\sum_{t=1}^T \\sum_{i=1}^N p_{t,i} \\ln p_{t,i} \\in [0, 1]$. Collapse drives $\\bar{H} \\to 0$ and concentrates dispatch counts $f_i$ onto a tiny subset of experts, wasting both HBM parameter capacity and distributed accelerator parallelism.",
      formula: "\\bar{H} = -\\frac{1}{T \\ln N} \\sum_{t=1}^T \\sum_{i=1}^N p_{t,i} \\ln p_{t,i} \\in [0, 1]",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Convexity and Minimum of the Switch Auxiliary Loss",
      category: "theory",
      markdown: "For a batch $\\mathcal{B}$ of $T$ tokens, define the hard dispatched fraction $f_i = \\frac{1}{T k} \\sum_{x \\in \\mathcal{B}} \\mathbb{1}\\{i \\in \\mathcal{T}_k(x)\\}$ and mean router probability $P_i = \\frac{1}{T} \\sum_{x \\in \\mathcal{B}} p_i(x)$. Since $\\sum_i f_i = \\sum_i P_i = 1$, Cauchy-Schwarz and Jensen bounds show that if $f_i = P_i$, the product $N \\sum_{i=1}^N f_i P_i \\ge 1$ with equality if and only if $f_i = P_i = 1/N$ for all $i$. Typical production training uses a small coefficient $\\alpha \\in [0.01, 0.1]$ so balancing prevents collapse without overpowering language-modeling cross-entropy.",
      formula: "\\mathcal{L}_{\\text{aux}} = \\alpha N \\sum_{i=1}^N f_i P_i, \\quad \\min_{f=P} N \\sum_{i=1}^N f_i P_i = 1",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Memory Scaling of Attention-SSM-MoE Hybrid Stacks",
      category: "systems",
      markdown: "In a 32-layer model with 8 grouped KV heads, head dimension $d_h = 128$, and BF16 precision (2 bytes), each self-attention layer stores $2 \\times 2 \\times 8 \\times 128 = 4{,}096$ bytes per token, totaling `0.50 GiB` per layer at $S = 131{,}072$ tokens (`16.00 GiB` across 32 layers). Selective SSM layers maintain only a fixed recurrent matrix state (`0.002 GiB` per layer) independent of $S$. Mixing $L_{\\text{attn}}$ attention layers with $(L - L_{\\text{attn}})$ SSM layers reduces total context memory linearly with the attention fraction while preserving associative copy heads.",
      formula: "M_{\\text{hybrid}}(S) = L_{\\text{attn}} \\cdot (2 \\cdot 2 \\cdot H_{\\text{kv}} d_h S) + (L - L_{\\text{attn}}) \\cdot M_{\\text{SSM}}",
      citations: ["gu2023mamba", "ainslie2023gqa"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Gradient Mechanics of Load-Balanced Expert Routing",
      category: "theory",
      markdown: "Because the dispatch indicator $\\mathbb{1}\\{i \\in \\mathcal{T}_k(x)\\}$ has zero gradient almost everywhere, backpropagating through $\\mathcal{L}_{\\text{aux}} = \\alpha N \\sum_i f_i P_i$ treats $f_i$ as a detached constant weight on $\\nabla P_i$. For each token $t$, the router logit gradient $\\partial \\mathcal{L}_{\\text{aux}} / \\partial s_{t,i} = \\frac{\\alpha N}{T} p_{t,i} (f_i - \\sum_j f_j p_{t,j})$ pushes logits downward whenever expert $i$'s actual dispatch share $f_i$ exceeds the token's probability-weighted average load, stabilizing all-expert utilization without auxiliary-loss-free bias tricks.",
      formula: "\\frac{\\partial \\mathcal{L}_{\\text{aux}}}{\\partial s_{t,i}} = \\frac{\\alpha N}{T} p_{t,i} \\left( f_i - \\sum_{j=1}^N f_j p_{t,j} \\right)",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "All-to-All Expert Parallelism Communication Overhead",
      category: "systems",
      markdown: "When $N$ experts are sharded across $E$ accelerators via Expert Parallelism (EP), routing each token to $k$ experts requires two collective `All-to-All` transfers per MoE layer: one to scatter token hidden states of dimension $d$ to the GPUs hosting their selected experts, and a second to gather the computed outputs back. Total per-token network bytes scale directly with $k \\cdot d$, so switching from Top-2 to Top-1 routing cuts both FFN FLOPs and inter-GPU communication volume by `2x`.",
      formula: "V_{\\text{all-to-all}} \\approx 2 \\cdot T \\cdot k \\cdot d \\cdot b_{\\text{dtype}} \\cdot \\frac{E - 1}{E}",
      citations: ["fedus2022switch", "rajbhandari2020zero"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Switch Top-1 Routing vs Fine-Grained Top-K Blending",
      category: "architecture",
      markdown: "Top-1 Switch routing minimizes active FLOPs ($k/N = 1/8$ here) and halves cross-device dispatch traffic, yet each token relies on a single subnetwork with no convex combination across specialists. Modern fine-grained MoE architectures (such as DeepSeekMoE or Mixtral) explore an intermediate point: splitting experts into smaller units and activating $k = 2$ to $8$ smaller specialists (plus shared always-on experts) to recover multi-expert compositionality at the same active FLOP ratio.",
      formula: "C_{\\text{active}} \\approx 6 \\cdot N_{\\text{active}} \\cdot D, \\quad N_{\\text{active}} = N_{\\text{shared}} + \\frac{k}{N} N_{\\text{experts}}",
      citations: ["fedus2022switch", "hoffmann2022chinchilla"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Static Tensor Shapes, Padding Waste, and Dropless MoE",
      category: "systems",
      markdown: "Compiled accelerator graphs (XLA/TPU and static CUDA graphs) pre-allocate an `[N, C, d]` dispatch tensor where $C = \\lceil (T k / N) \\cdot \\text{CF} \\rceil$. Tokens beyond slot $C$ are dropped and passed through the residual stream, while unfilled slots below $C$ are zero-padded and still multiply through GEMM kernels. Recent block-sparse kernels (such as MegaBlocks dropless MoE) avoid dropping by packing variable expert lengths into ragged block-sparse matrix multiplies, trading kernel complexity for zero dropped tokens.",
      formula: "C = \\left\\lceil \\frac{T \\cdot k}{N} \\cdot \\text{CF} \\right\\rceil, \\quad \\text{PadRatio} = 1 - \\frac{T k - T_{\\text{drop}}}{N \\cdot C}",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Binomial Surge Bounds and Optimal Capacity Factor Sizing",
      category: "theory",
      markdown: "Even if a router assigns every token uniformly at random with probability $1/N$, the count arriving at expert $i$ follows a Binomial distribution $\\text{Bin}(Tk, 1/N)$ with mean $\\mu = Tk/N$ and standard deviation $\\sigma = \\sqrt{\\mu(1 - 1/N)}$. For small local batches ($T = 32, k = 2, N = 8$, so $\\mu = 8, \\sigma \\approx 2.65$), a `CF = 1.0` buffer ($C = 8$) still drops tokens on roughly half of all experts due to pure sampling noise; setting $\\text{CF} \\in [1.25, 1.50]$ provides roughly `1.5` to `2` standard deviations of surge headroom.",
      formula: "\\sigma_{\\text{load}} = \\sqrt{\\frac{T k}{N}\\left(1 - \\frac{1}{N}\\right)}, \\quad \\text{CF} \\ge 1 + z \\frac{\\sigma_{\\text{load}}}{\\mu}",
      citations: ["fedus2022switch"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Temperature-Scaled Softmax and Gumbel-Softmax Exploration",
      category: "theory",
      markdown: "Dividing router logits by temperature $T$ defines a Gibbs distribution $p_i(T) \\propto \\exp(s_i / T)$ whose entropy increases strictly monotonically with $T$. As $T \\to 0^+$, $p(T)$ converges to a hard one-hot indicator on $\\arg\\max_i s_i$ with vanishing Jacobian outside the winning entry; as $T \\to \\infty$, $p(T)$ approaches uniform $1/N$. Adding Gumbel noise or jitter with an annealed temperature schedule lets sparse gates explore experts smoothly early in training before sharpening into decisive routing.",
      formula: "\\frac{\\partial p_i}{\\partial s_j} = \\frac{1}{T}\\, p_i (\\delta_{ij} - p_j)",
      citations: ["jang2017gumbel"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Logit Drift, Z-Loss Stabilization, and Router Precision",
      category: "systems",
      markdown: "In large BF16 MoE training runs, unchecked router logits can drift to large magnitudes, effectively acting like a cold temperature $T \\ll 1$ and causing numerical overflow inside `exp(s_i / T)` as well as sudden loss spikes. Production stacks stabilize routing by computing router softmax in `FP32` precision and adding a small **router z-loss** $\\mathcal{L}_z = \\frac{1}{T} \\sum_t (\\ln \\sum_i e^{s_{t,i}})^2$, which softly bounds logit scale and keeps gating entropy well-behaved across trillion-token runs.",
      formula: "\\mathcal{L}_z = \\frac{1}{T} \\sum_{t=1}^T \\left( \\ln \\sum_{i=1}^N e^{s_{t,i}} \\right)^2",
      citations: ["fedus2022switch", "jang2017gumbel"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Associative Recall Capacity vs Recurrent Compression Limits",
      category: "architecture",
      markdown: "Self-attention acts as a nonparametric key-value dictionary whose memory capacity scales with sequence length $S$, enabling exact single-pass copying of arbitrary tokens (`needle-in-a-haystack`). By contrast, a recurrent SSM or DeltaNet layer compresses the entire prefix into a fixed matrix state of dimension $d \\times N_{\\text{state}}$, creating an information-theoretic bottleneck once the number of unique facts exceeds state capacity. Placing attention layers every 4 to 8 layers restores exact associative retrieval while keeping overall compute and memory sub-quadratic.",
      formula: "\\text{Mem}_{\\text{attn}} = \\Theta(S \\cdot d), \\qquad \\text{Mem}_{\\text{SSM}} = \\Theta(N_{\\text{state}} \\cdot d)",
      citations: ["gu2023mamba", "yang2024deltanet", "vaswani2017attention"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Serving Throughput Gains in Hybrid Attention-SSM-MoE Models",
      category: "systems",
      markdown: "At `128K` context, KV-cache footprint directly caps maximum concurrent serving batch size on an 80 GiB GPU. Shrinking per-request KV memory by `4x` (from `16.00 GiB` to `4.05 GiB` at `25%` attention share) unlocks roughly `4x` larger concurrent decode batches, pushing GPU arithmetic intensity further up the HBM roofline (explored next in [Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq)) while sparse MoE keeps per-token FFN compute lightweight.",
      formula: "B_{\\max} \\approx \\frac{M_{\\text{VRAM}} - M_{\\text{weights}}}{M_{\\text{hybrid}}(S)}",
      citations: ["gu2023mamba", "fedus2022switch", "dao2022flashattn"]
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
