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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Sparse MoE & Hybrids",
      body: "Making a dense language model ten times larger normally makes every single word ten times slower and costlier to compute. In this lab, you will explore how frontier models break that lockstep link using sparse **Mixture-of-Experts (MoE)** routing, how load-balancing prevents expert collapse, how hardware buffers trade padding against dropped tokens, and how attention-SSM hybrids slash long-context memory.",
      callout: "Explore conditional computation, Switch load-balancing loss, expert capacity buffers, gating entropy, and attention-SSM hybrid memory tradeoffs.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Conditional Computation",
      title: "Routing Tokens Through a Team of Specialists",
      body: "Picture an emergency clinic with eight specialists `E0` through `E7`. Forcing every sprained ankle to see all eight doctors would grind the clinic to a halt. A sparse MoE layer replaces one dense **Feed-Forward Network (FFN)** with $N = 8$ specialist subnetworks $E_1, \\dots, E_N$ plus a lightweight **router** $G(x)$ that wakes only the top $k$ experts per token: $y(x) = \\sum_{i \\in \\mathcal{T}_k(x)} G_i(x)\\, E_i(x)$.\n\nThat decouples stored knowledge (all $N$ experts) from per-token arithmetic (only the active fraction $k/N$). Gut check: at $k = N$, MoE collapses back into dense compute; at $k = 2$ and $N = 8$, active FFN FLOPs drop to `25%`. On the left, blue bars show token counts per expert `E0` through `E7` against the dashed red hardware buffer ceiling (`Cap`), turning red on overflow. On the right, gauges track normalized routing entropy, dropped tokens, active `FLOP` ratio, and load-balance loss. Next, we zoom into how the router scores each token.",
      callout: "Sparse MoE decouples stored capacity (all N experts) from per-token compute (active FLOP ratio k/N).",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 }
    },
    {
      id: "intro-2",
      kicker: "Token Gating",
      title: "Top-K Token-to-Expert Routing",
      body: "Slide 1 introduced our eight specialist subnetworks, so how does one token $x$ choose which specialists to visit? The router multiplies $x$ by a small weight matrix $W_r$ to produce one raw compatibility score (a **logit** $s_i = (W_r x)_i$) per expert. Passing those scores through **softmax** turns them into routing weights $p_i(x) = \\exp(s_i) / \\sum_{j=1}^N \\exp(s_j)$ that sum to `1.0`.\n\nInstead of running all eight experts and paying dense compute, **Top-K gating** picks only the index set $\\mathcal{T}_k(x)$ of the $k$ highest-scoring experts and blends their outputs: $y(x) = \\sum_{i \\in \\mathcal{T}_k(x)} p_i(x)\\, E_i(x)$.\n\nRight now the canvas shows Switch **Top-1** routing ($k = 1$). Each token visits just `1/8` (`0.125`) of an eight-expert dense FFN, cutting active FLOPs in half compared with **Top-2** (`2/8`, or `0.250`) while keeping all eight specialist banks available in memory. Next, we uncover the training failure that breaks unconstrained routers.",
      callout: "Top-K gating executes only the k highest-scoring experts, so Top-1 cuts active FFN compute to half of Top-2.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 1 }
    },
    {
      id: "intro-3",
      kicker: "Routing Pathology",
      title: "The Routing Collapse Feedback Loop",
      body: "Slide 2 showed how cleanly Top-K routing slashes compute, so why not train the router using language-modeling loss alone? Try that naive approach and a nasty self-reinforcing loop takes over. Whichever experts win a few early tokens get more gradient updates, improve faster, and earn even higher router scores on the next batch until two experts hog everything. This optimization artifact is called **routing collapse**.\n\nWe measure spread with **normalized Shannon entropy** $\\bar{H} = -\\frac{1}{T \\ln N} \\sum_{t=1}^T \\sum_{i=1}^N p_{t,i} \\ln p_{t,i} \\in [0, 1]$. Quick gut check: $\\bar{H} = 1.0$ means every expert gets an equal share, while $\\bar{H} = 0$ means one expert takes `100%` of the batch.\n\nLook at the left panel with load-balance weight at `0.0` and a tight buffer (`Cap: 6.0`). Experts `E0` and `E1` swallow all `32` tokens each, turn bright red above the dashed cap, and drop `81.3%` of dispatched slots while `E2` through `E7` sit dead at zero, crushing $\\bar{H}$ to `0.28`. Starved weights waste expensive VRAM while overloaded experts drop tokens. Next, we add the penalty that breaks this loop.",
      callout: "Unconstrained routing collapse is an optimization artifact that starves idle weights and triggers massive buffer drops.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 0.75, topK: 2 }
    },
    {
      id: "intro-4",
      kicker: "Auxiliary Loss",
      title: "Switch Transformer Load-Balancing Loss",
      body: "Slide 3 revealed how unconstrained routing starves six out of eight specialists. How do we force the router to share tokens evenly? A naive fix is penalizing squared token counts $\\sum f_i^2$, where $f_i$ is the fraction of tokens sent to expert $i$. That fails during backpropagation because hard Top-K selection is a staircase step function whose gradient is zero almost everywhere!\n\nSwitch Transformers solve this with a smooth **auxiliary load-balancing loss**. For each expert $i$, multiply its hard token fraction $f_i$ by its smooth batch-average softmax probability $P_i$, then scale by expert count $N = 8$ and weight $\\alpha$: $\\mathcal{L}_{\\text{aux}} = \\alpha N \\sum_{i=1}^{N} f_i P_i$. Gut check: at uniform balance ($f_i = P_i = 1/N$), the sum equals $N \\cdot N(1/N^2) = 1$, its exact minimum; if one expert hogs everything ($f_1 = P_1 = 1$), the penalty jumps $N$-fold to $N$.\n\nBecause $P_i$ is smooth, gradients flow straight back to the router, pulling overloaded logits down and waking starved experts. Look at the canvas now with strong balancing active: all eight blue bars sit evenly below the dashed red cap, dropped tokens hit zero, and normalized entropy climbs to `0.95`. Next, we pair sparse MoE with a second memory breakthrough for long contexts.",
      callout: "The Switch auxiliary loss supplies smooth gradients that pull overloaded experts down and revive starved specialists.",
      presetPatch: { view: "counts", auxAlpha: 0.8, capacityFactor: 1.5, topK: 2 }
    },
    {
      id: "intro-5",
      kicker: "Hybrid Layer Stacks",
      title: "Interleaving Attention, SSM, and MoE Layers",
      body: "Slides 1 through 4 showed how sparse MoE slashes feed-forward compute, yet every block also contains a sequence-mixing layer. Pure **self-attention** from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) stores past tokens in a **Key-Value (KV) cache** that grows linearly with length $S$, reaching `16.00 GiB` across `32` layers at `128K` context (`0.50 GiB` per layer). **State-Space Model (SSM)** layers from [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) compress history into a fixed `0.002 GiB` state regardless of prompt length.\n\nYou do not have to pick one extreme. Interleaving $L_{\\text{attn}}$ attention layers with $(L - L_{\\text{attn}})$ SSM layers gives hybrid memory $M_{\\text{hybrid}} = L_{\\text{attn}} M_{\\text{KV}}(S) + (L - L_{\\text{attn}}) M_{\\text{SSM}}$, keeping sharp verbatim retrieval without pure-attention memory bloat.\n\nIn `Attn-SSM Hybrid` view on screen, the curves trade `128K` cache against recall, and the `32`-layer stack (`25%` blue attention, `75%` green SSM) cuts memory nearly `75%` to `4.05 GiB` while keeping `90.5%` recall. Next, you take the controls to test every MoE and hybrid regime yourself.",
      callout: "Interleaving sparse MoE with an attention-SSM stack cuts 128K context memory nearly 4x while preserving strong recall.",
      presetPatch: { view: "hybrid", hybridAttnRatio: 0.25, auxAlpha: 0.8, capacityFactor: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Curing Routing Collapse with Auxiliary Loss",
      body: "Right now in `Counts & Gauges` view, early router bias funnels all `32` tokens into `E0` and `E1` while leaving `E2` through `E7` idle at zero. Those two red bars surge far past the dashed `Cap: 10.0` buffer ceiling, dropping `68.8%` of dispatched slots and depressing normalized routing entropy in the right panel to `0.59`.\n\nAn engineer sees the saturated red bars and argues that keeping the auxiliary load-balancing weight at zero is harmless because overloaded experts will naturally hand off extra tokens once their buffers fill. Test that claim on screen by finding a routing regime where starved specialists `E2` through `E7` wake up and normalized routing entropy climbs near uniform utilization (`>= 0.90`).",
      tryPrompt: "Falsify the zero-penalty assumption in Counts & Gauges view by reaching a balanced regime where idle experts E2 through E7 activate and normalized entropy climbs near uniform utilization.",
      presetPatch: { view: "counts", auxAlpha: 0.0, capacityFactor: 1.25, topK: 2 },
      visibleControls: ["auxAlpha"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the claim that buffer overflow alone rebalances a collapsed router. Without an auxiliary gradient penalty, dropped tokens simply bypass the expert on the residual path instead of redirecting logits to idle specialists, leaving six weight banks dead in HBM. Strengthening alpha in the Switch loss alpha N sum_i f_i P_i penalizes high-f_i experts through smooth softmax probabilities P_i, waking E2 through E7 and lifting entropy from 0.59 past 0.90. The honest tradeoff is that excessive alpha can compete with language-modeling cross-entropy, so production runs tune alpha carefully.",
      takeaway: "Auxiliary load balancing supplies smooth gradients that break routing collapse and keep every specialist bank active.",
      goal: {
        prompt: "Reach a balanced routing regime in Counts & Gauges view where starved experts activate and normalized entropy climbs near uniform utilization.",
        hint: "In $\\mathcal{L}_{\\text{aux}} = \\alpha N \\sum_{i=1}^N f_i P_i$, what gradient force acts on an overloaded specialist when its dispatch share $f_i$ is high, and what must happen to $\\alpha$ to overcome early bias on `E0` and `E1`?",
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
        question: "A teammate proposes simplifying Switch load balancing to $\\mathcal{L} = \\alpha N \\sum_{i=1}^N f_i^2$, arguing that squaring the actual token dispatch fraction $f_i$ penalizes imbalance more directly than $f_i P_i$. Why does this modification fail to train the router?",
        options: [
          "Squaring $f_i$ makes the loss unbounded above $N^2$ whenever routing becomes uniform.",
          "Hard Top-K token counts $f_i$ are piecewise-constant step functions with zero gradient almost everywhere, so removing smooth $P_i$ cuts off router backpropagation.",
          "The term $\\sum_i f_i^2$ is minimized when one expert captures all tokens rather than at uniform $1/N$.",
          "Squaring $f_i$ doubles the active FLOP ratio $k/N$ during the forward pass."
        ],
        correctIndex: 1,
        hint: "Which factor inside $f_i P_i$ actually depends continuously on the router logits $s_i$ so backpropagation can compute a nonzero derivative?",
        explanation: "Although $\\sum_i f_i^2$ is mathematically minimized at $f_i = 1/N$, hard Top-K selection makes $f_i$ non-differentiable with zero gradient almost everywhere. Multiplying $f_i$ by the differentiable mean softmax probability $P_i$ creates a clean gradient pushing overloaded experts' logits downward."
      }
    },
    {
      id: "step-2",
      title: "Switch Routing Top-1 Compute Reduction",
      body: "In Step 1 you restored balance across all eight specialists. Now look at the purple `Active FLOP Ratio` bar in the right panel: routing each token to two experts executes `0.250` (`2/8`) of a dense eight-expert FFN and sends each token across two all-to-all GPU dispatches.\n\nA systems architect must cut per-token FFN compute and dispatch traffic strictly in half (`0.125` ratio) to meet a latency budget, while refusing to delete any of the eight specialist weight banks from memory. Find a gating configuration that meets that exact `2x` per-token compute reduction without reducing $N = 8$.",
      tryPrompt: "Meet the latency budget by cutting active per-token FFN compute in half (`0.125` ratio) while keeping all eight specialist banks in memory.",
      presetPatch: { view: "counts", topK: 2, auxAlpha: 0.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Sparsity",
          title: "Halving Compute via Top-1 Gating",
          body: "In Step 1 you broke routing collapse so every specialist contributes during training. Now we examine a core architectural choice: how many experts $k$ should each token visit per layer? Dispatching a token to two specialists blends two subnetworks, which helps smooth representations, yet it forces two separate FFN matrix multiplies and doubles all-to-all token communication across distributed GPUs.\n\nSwitch routing asks whether sending each token to its single top specialist ($k = 1$) can preserve capacity while cutting active arithmetic $k/N$ and network dispatch traffic in half. Next, test whether changing per-token multiplicity hits that exact compute target without shrinking the stored parameter bank.",
          callout: "Top-1 gating trades multi-expert blending for a clean 2x drop in active FFN compute and cross-GPU dispatch traffic."
        }
      ],
      visibleControls: ["topK"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just reproduced the Switch Transformer compute-capacity decoupling trick. Because per-token feed-forward arithmetic scales linearly as k / N while total stored knowledge scales with all N experts, dropping per-token multiplicity from Top-2 to Top-1 halves both active FFN FLOPs (0.250 to 0.125) and all-to-all token dispatch bytes while retaining all eight parameter banks. The honest tradeoff is that each token relies on a single specialist without pairwise convex blending.",
      takeaway: "Top-1 Switch routing halves active feed-forward compute and dispatch traffic while preserving full eight-expert capacity.",
      goal: {
        prompt: "Cut active per-token FFN compute to `0.125` while preserving all eight specialist banks.",
        hint: "With total stored experts fixed at $N = 8$, what value of per-token multiplicity $k$ sets the active compute ratio $k / N$ equal to `0.125`?",
        check: (sim: LabL5Sim) => sim.view === "counts" && sim.topK === 1,
        progressText: (sim: LabL5Sim) => `Active FLOP ratio = ${(sim.topK / sim.numExperts).toFixed(3)} (Top-${sim.topK})`
      },
      formalization: {
        label: "Active Compute Ratio",
        formula: "\\text{Active FLOP Ratio} = \\frac{k}{N}",
        citations: ["fedus2022switch"]
      },
      microCheck: {
        question: "Suppose you keep per-token active FLOPs fixed by converting an 8-expert Top-2 MoE layer (`k/N = 2/8`) into a 16-expert Top-4 fine-grained MoE layer where each expert has half the hidden width. How do total stored FFN parameters and combinatorial routing expressivity compare?",
        options: [
          "Total FFN parameters double while active FLOPs drop by half.",
          "Total FFN parameters drop by half because each expert is narrower.",
          "Total FFN parameters and active FLOPs remain identical, while combinatorial specialist subsets expand from $\\binom{8}{2} = 28$ to $\\binom{16}{4} = 1{,}820$ at higher all-to-all dispatch fan-out.",
          "Both architectures have the exact same number of routing combinations because $k/N = 1/4$ is unchanged."
        ],
        correctIndex: 2,
        hint: "Compare $16 \\times (d_{\\text{ff}}/2)$ against $8 \\times d_{\\text{ff}}$ for total weights, then compare $\\binom{16}{4}$ against $\\binom{8}{2}$ for possible expert combinations?",
        explanation: "Halving each expert's width while doubling both $N$ and $k$ preserves total FFN weights ($16 \\cdot \\frac{1}{2} = 8$) and active FLOPs ($4 \\cdot \\frac{1}{2} = 2$), yet increases combinatorial expert combinations from `28` to `1,820`, explaining why modern fine-grained MoEs like DeepSeekMoE split experts finer while paying extra dispatch fan-out."
      }
    },
    {
      id: "step-3",
      title: "Expert Capacity Buffers and Dropped Tokens",
      body: "Even with maximum load balancing active and normalized entropy at `0.96`, look at the left panel right now: the dashed red hardware buffer ceiling (`Cap: 6.0`) sits below the uniform mean load of `8` tokens per specialist, turning seven bars red and dropping `32.8%` of dispatched token slots.\n\nA colleague sees `0.96` normalized entropy and claims that once the router is balanced, sizing each expert buffer right at the expected mean load (`8` slots) eliminates token dropping completely. Test that claim on screen and find a static buffer headroom regime where dropped token slots fall below `5%`.",
      tryPrompt: "Falsify the zero-headroom balanced-router claim and find a static buffer regime where dropped overflow slots fall below `5%`.",
      presetPatch: { view: "counts", capacityFactor: 0.75, auxAlpha: 1.0, topK: 2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Hardware Buffers",
          title: "Static Tensor Shapes vs. Dynamic Routing",
          body: "Steps 1 and 2 balanced average expert loads and tuned active compute, yet compiled GPU and TPU kernels impose a rigid hardware constraint: tensor shapes must be pre-allocated before a forward pass starts, giving every expert a fixed static slot ceiling $C = \\lceil (\\text{Tokens} \\cdot k / N) \\cdot \\text{CF} \\rceil$.\n\nHere **Capacity Factor** (`CF`) scales the uniform expected load by a headroom multiplier. Whenever a random topic burst pushes extra tokens above $C$, overflow tokens are dropped from that expert's FFN and forwarded untouched along the residual skip connection, hurting quality. Conversely, raising `CF` adds zero-padded slots that still burn buffer memory and idle GEMM compute. Next, test how much headroom even a well-balanced router needs.",
          callout: "Static tensor shapes force an explicit tradeoff between overflow token drops and zero-padded buffer waste."
        }
      ],
      visibleControls: ["capacityFactor"],
      visibleLayers: ["counts"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just uncovered why even a balanced router drops tokens without surge headroom. For 32 tokens with Top-2 routing across 8 experts, the mean load is 8 slots per expert, yet finite-batch sampling fluctuations create a standard deviation near 2.65 slots around that mean. At CF = 0.75 (Cap = 6) or even CF = 1.0 (Cap = 8), random batch surges overflow several experts onto the residual path; lifting buffer headroom to CF >= 1.5 absorbs those fluctuations below 5% drops at the honest cost of extra zero-padded slots.",
      takeaway: "Static MoE buffers require surge headroom above mean load to absorb finite-batch fluctuations without dropping tokens.",
      goal: {
        prompt: "Reach a static hardware buffer regime where dropped overflow token slots fall below `5%`.",
        hint: "With `32` tokens routed to `k = 2` of `N = 8` experts, the expected mean load is `8` slots plus finite-batch surges; how far above `1.0` must `CF` sit in $C = \\lceil 8 \\cdot \\text{CF} \\rceil$ so bursts stop clipping?",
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
        question: "Suppose a router assigns every token uniformly at random across $N = 8$ experts (`Top-2`, batch `T = 32`, mean load `8` per expert), and you set `CF = 1.0` (`C = 8` slots per expert). Why do tokens still get dropped on almost every batch?",
        options: [
          "Finite-batch binomial fluctuations give each expert a standard deviation of $\\approx 2.65$ tokens around the mean of `8`, so several experts exceed `8` slots while others sit underfilled.",
          "Setting `CF = 1.0` disables the Switch auxiliary loss during the backward pass.",
          "Top-2 routing doubles the capacity ceiling to `16`, which forces overflow on odd-numbered tokens.",
          "Uniform routing assigns zero probability to `E0` and `E1` whenever batch size exceeds `16`."
        ],
        correctIndex: 0,
        hint: "If `64` token slots fall randomly into `8` bins, what is the probability that every single bin receives exactly `8` tokens with zero variance?",
        explanation: "Even under perfectly uniform probability $1/N$, random batch counts follow $\\text{Bin}(64, 1/8)$ with mean `8` and standard deviation $\\sqrt{8(7/8)} \\approx 2.65$. Any expert receiving `9` or more tokens drops its overflow onto the residual stream unless `CF > 1.0` provides headroom."
      }
    },
    {
      id: "step-4",
      title: "Smoothing Router Temperatures in Heatmap View",
      body: "Aggregate count bars hide how decisively the router commits on each individual token. Here in `Routing Heatmap` view, ten tokens (`T0` through `T9`) form the rows and eight specialists (`E0` through `E7`) form the columns, shaded from pale (`P = 0.0`) to deep blue (`P = 1.0`). Right now every row locks rigidly onto one dark square, driving normalized entropy down to `0.23`.\n\nA student argues that because multiplying all logits by a positive constant keeps the exact same winning expert in every row, rescaling logits before softmax cannot soften those one-hot locks or change routing entropy. Falsify that claim on the live heatmap by finding a gating regime where each token spreads probability smoothly across several specialists.",
      tryPrompt: "Falsify the positive-rescaling invariance claim in Routing Heatmap view by turning rigid one-hot rows into diffuse, high-entropy probability bands.",
      presetPatch: { view: "heatmap", routerTemp: 0.3, numExperts: 8, auxAlpha: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Gating Contrast",
          title: "Reading Token-by-Expert Routing Heatmaps",
          body: "In Steps 1 through 3 we inspected aggregate counts across a whole batch, which cannot tell whether each token chose its expert decisively or barely broke a tie. Now we switch to a token-by-expert **routing heatmap** where each row is one token (`T0` through `T9`) and each column is one specialist (`E0` through `E7`).\n\nBefore applying softmax, the router divides raw logits $s_i$ by a positive **Router Temperature** $T$: $P_i = \\exp(s_i / T) / \\sum_{j=1}^N \\exp(s_j / T)$. While adding a constant $c$ to every logit cancels identically in softmax, dividing by $T$ directly rescales logit gaps before exponentiation, governing whether runner-up experts receive exploratory gradient signal. Next, test that distinction on the heatmap.",
          callout: "Temperature scaling preserves expert rank order while controlling softmax contrast and gradient exploration."
        }
      ],
      visibleControls: ["view", "routerTemp"],
      visibleLayers: ["heatmap"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just disproved the scale-invariance misconception. Softmax is invariant to additive shifts (s_i + c), not multiplicative rescaling (s_i / T), because exponentiation turns logit differences into probability ratios exp((s_1 - s_2)/T). Warming T compresses those differences before exp(), lifting normalized entropy from 0.23 toward 0.90 so runner-up specialists receive meaningful probability and gradients. The honest tradeoff is that keeping T too warm late in training blurs specialization.",
      takeaway: "Router temperature preserves rank order while exponentially tuning the contrast between sharp selection and exploratory entropy.",
      goal: {
        prompt: "Transform the rigid one-hot heatmap rows into diffuse, high-entropy probability distributions across experts.",
        hint: "In $P_1 / P_2 = \\exp((s_1 - s_2) / T)$, how does changing $T$ alter the ratio between the top expert and runner-up experts when $s_1 - s_2 > 0$?",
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
        question: "A router outputs logits `[2.0, 1.5, 0.2, -0.4]` for four experts. Compare the probability ratio $P_0 / P_1$ between the top two experts at $T = 0.25$ versus $T = 1.0$. How does warming $T$ by `4x` change $P_0 / P_1$ and expert ranking?",
        options: [
          "The ratio $P_0 / P_1$ drops linearly by `4x`, while expert ranking remains unchanged.",
          "Both $P_0 / P_1$ and expert ranking stay identical because dividing all logits by $T$ cancels inside softmax.",
          "The top two experts swap rank order once $T$ exceeds the gap `0.5`.",
          "The ratio $P_0 / P_1$ drops exponentially from $e^{2.0} \\approx 7.39$ down to $e^{0.5} \\approx 1.65$, while expert ranking stays strictly preserved."
        ],
        correctIndex: 3,
        hint: "Compute $P_0 / P_1 = \\exp((2.0 - 1.5)/T)$ at $T = 0.25$ and at $T = 1.0$, and check whether dividing by a positive $T$ can reverse inequalities?",
        explanation: "Because $P_0 / P_1 = \\exp((s_0 - s_1)/T)$, quadrupling $T$ divides the exponent by `4` (from `0.5 / 0.25 = 2.0` to `0.5 / 1.0 = 0.5`), shrinking the probability ratio exponentially from `7.39` to `1.65` while strictly preserving the rank order $s_0 > s_1 > s_2 > s_3$."
      }
    },
    {
      id: "step-5",
      title: "Balancing Attention and SSM Layers in Hybrid MoE",
      body: "Sparse MoE shrinks feed-forward compute dramatically, yet it leaves sequence-mixing KV caches untouched. Look at the `32`-layer stack on screen right now at `100%` blue self-attention: serving a `128K`-token prompt consumes `16.00 GiB` of KV memory (orange bar) to deliver `99.9%` long-range recall (blue bar).\n\nA product engineer claims that cutting `128K` context memory by `75%` (to `<= 4.1 GiB`) must sacrifice roughly `75%` of long-range recall as well, because state capacity and retrieval accuracy scale proportionally. Test that linear-degradation claim in `Attn-SSM Hybrid` view by finding a `32`-layer stack that cuts `128K` memory by at least three-quarters while preserving strong long-range recall.",
      tryPrompt: "Falsify the linear memory-recall claim in Attn-SSM Hybrid view by cutting 128K KV memory by at least 75% while preserving strong long-range recall.",
      presetPatch: { view: "hybrid", hybridAttnRatio: 1.0, auxAlpha: 0.8, capacityFactor: 1.5 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Hybrid Architectures",
          title: "Why Pure Attention Hits a Long-Context Memory Wall",
          body: "Steps 1 through 4 mastered sparse expert routing inside the feed-forward block, yet long-context inference hits a second wall in the sequence-mixing block. Self-attention from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) delivers exact associative recall across any distance, but its KV cache expands linearly with sequence length and layer count (`0.50 GiB` per layer at `128K`).\n\nSelective state-space layers from [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) hold a constant `0.002 GiB` recurrent state that never grows with prompt length, at the cost of approximate verbatim lookup. Interleaving both families gives total memory $M_{\\text{hybrid}} = L_{\\text{attn}} M_{\\text{KV}}(S) + (L - L_{\\text{attn}}) M_{\\text{SSM}}$. Next, test whether memory and recall really trade off one-for-one on the live Pareto curve.",
          callout: "Replacing most attention layers with SSM blocks slashes 128K KV memory while a few attention layers preserve recall."
        }
      ],
      visibleControls: ["view", "hybridAttnRatio"],
      visibleLayers: ["hybrid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the linear memory-versus-recall assumption by reaching the knee of the hybrid Pareto frontier. Because linear 128K cache growth happens strictly inside attention layers (0.50 GiB each) while SSM layers hold a tiny 0.002 GiB recurrent state, keeping just one attention layer per three SSM layers removes three-quarters of total cache memory (4.05 GiB) while retaining over 90% associative recall. The honest tradeoff appears at the 0% attention extreme, where removing every attention layer causes sharp verbatim-lookup loss.",
      takeaway: "Attention-SSM hybrid MoE stacks capture the steep knee of the Pareto curve, cutting 128K cache 4x with minimal recall loss.",
      goal: {
        prompt: "Cut 128K context memory by at least 75% relative to pure attention while maintaining strong long-range recall.",
        hint: "In $M_{\\text{hybrid}} = L_{\\text{attn}}(0.50) + (32 - L_{\\text{attn}})(0.002)\\text{ GiB}$, at most how many of the `32` layers can stay self-attention if `128K` cache must drop from `16.00 GiB` by at least `75%`?",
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
        question: "A team compares three `32`-layer MoE architectures at `128K` context: `100%` attention (`16.00 GiB`, `99.9%` recall), `25%` attention / `75%` SSM (`4.05 GiB`, `90.5%` recall), and `0%` attention / `100%` SSM (`0.06 GiB`). Why do frontier hybrid models such as Jamba avoid the `0%` attention extreme despite its tiny state memory?",
        options: [
          "Sparse MoE layers cannot be placed inside blocks whose sequence mixer is a state-space recurrence.",
          "Fixed-size recurrent SSM states face an information-theoretic compression bottleneck on exact verbatim retrieval (`needle-in-a-haystack`), which a `12.5%` to `25%` share of nonparametric attention layers restores.",
          "Pure SSM stacks require `O(S^2)` attention matrices during autoregressive decoding.",
          "Removing attention layers causes the Switch load-balancing loss to diverge to infinity."
        ],
        correctIndex: 1,
        hint: "What fundamental difference separates a growing nonparametric KV dictionary from a fixed-size recurrent matrix state when copying an arbitrary distant token verbatim?",
        explanation: "A fixed-size SSM state compresses all prior tokens into constant memory, losing exact verbatim retrieval once unique facts exceed state capacity. Interleaving a small fraction (`12.5%` to `25%`) of attention layers supplies exact copy heads while eliminating most KV-cache bloat."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Capacity vs Compute in Sparse MoE",
      kicker: "MoE Basics",
      question: "A 14B dense model and an 8x7B Top-2 MoE model (~13B active parameters, ~47B total parameters) spend similar FLOPs per token at inference, yet the MoE model requires over 3x more GPU VRAM to host. A manager calls this a bug in the MoE implementation. What is the flaw in their criticism?",
      options: [
        "MoE layers store all `N` specialist weight banks in HBM so routing can select specialized knowledge per token, decoupling stored VRAM capacity from active per-token FLOPs.",
        "MoE layers duplicate the attention KV cache `N` times per token, causing the 3x VRAM increase.",
        "Top-2 routing actually executes all `N` experts sequentially on every token, so FLOPs also triple.",
        "The router matrix $W_r$ alone accounts for two-thirds of the MoE model's total parameter memory."
      ],
      correctIndex: 0,
      hint: "Which two resource budgets does conditional computation decouple, and which one still scales with all $N$ experts?",
      explanation: "Sparse MoE deliberately decouples total parameter capacity (all $N$ stored experts in HBM) from per-token compute ($k/N$ active experts). Higher VRAM footprint is the exact price paid for storing `47B` parameters of specialized knowledge at `13B`-equivalent FLOP cost."
    },
    {
      id: "quiz-2",
      title: "Switch Loss Minimum and Gradient Path",
      kicker: "Load Balancing",
      question: "In an $N = 8$ expert MoE layer, suppose `E0` and `E1` each capture half the tokens (`f_0 = f_1 = 0.5`, `P_0 = P_1 = 0.5`) while `E2` through `E7` get zero. How does the unscaled Switch factor $N \\sum_{i=1}^N f_i P_i$ compare to its value under perfectly uniform routing (`f_i = P_i = 1/8`)?",
      options: [
        "Both configurations yield the exact same value `1.0` because $\\sum_i f_i = \\sum_i P_i = 1$.",
        "Collapsed routing gives `0.50`, whereas uniform routing raises the penalty to `1.00`.",
        "Collapsed routing spikes to `4.00` (`8 * (0.25 + 0.25)`), four times higher than the unique uniform minimum of `1.00` (`8 * 8 * 1/64`).",
        "Collapsed routing yields `8.00` because two experts are active per token."
      ],
      correctIndex: 2,
      hint: "Substitute $N = 8$ into $N \\sum_{i=1}^8 f_i P_i$ for both the 2-expert collapse (`f_i = P_i = 0.5`) and uniform (`f_i = P_i = 1/8`) cases?",
      explanation: "Under uniform routing, $8 \\sum_{i=1}^8 (1/8)(1/8) = 8(8/64) = 1.0$. When only two experts split the load equally, $8(0.5^2 + 0.5^2) = 4.0$, creating a strong convex restoring gradient through $P_i$ toward $1/N$."
    },
    {
      id: "quiz-3",
      title: "Static Buffers Under Tight Capacity Factor",
      kicker: "Hardware Buffers",
      question: "During compiled TPU training with batch `T = 64`, `Top-2` routing, and `N = 8` experts, an engineer sets `CF = 0.75` after observing high normalized routing entropy (`0.97`). Even if tokens distribute with mathematical perfection across all 8 experts, what fraction of dispatched slots will be dropped?",
      options: [
        "Zero percent, because `0.97` routing entropy guarantees balanced dispatch.",
        "Exactly `25%`, because each expert receives `16` dispatched slots while `C = ceil(16 * 0.75) = 12` statically drops `4` of every `16` slots onto the residual path.",
        "Exactly `50%`, because `Top-2` routing discards the second expert whenever `CF < 1.0`.",
        "Exactly `12.5%`, because only `1/N` of the experts can overflow in any batch."
      ],
      correctIndex: 1,
      hint: "Compute the uniform load $Tk/N = (64 \\cdot 2)/8$ and compare it to the static ceiling $C = \\lceil (Tk/N) \\cdot \\text{CF} \\rceil$ at `CF = 0.75`?",
      explanation: "Perfect balance sends `16` token slots to each expert, yet `CF = 0.75` caps every static tensor buffer at `C = 12` slots. Even with zero routing skew, `4/16 = 25%` of dispatched slots are guaranteed to overflow and bypass the expert FFN."
    },
    {
      id: "quiz-4",
      title: "Top-1 vs Top-2 Distributed Communication",
      kicker: "Efficiency",
      question: "An 8-GPU Expert Parallel cluster shards `N = 8` experts (one per GPU) and switches from Top-2 routing to Top-1 Switch routing while keeping hidden dimension $d$ and batch size $T$ unchanged. What changes across both compute and inter-GPU networking?",
      options: [
        "Active FFN FLOPs drop by half, but all-to-all network bytes stay unchanged because every token still visits all 8 GPUs.",
        "Total stored model weights drop by half, while per-token FFN FLOPs remain constant.",
        "Token dropping becomes impossible at `CF = 1.0` because each token visits only one expert.",
        "Both active per-token FFN FLOPs (`k/N`) and all-to-all scatter/gather token traffic drop by half, at the tradeoff of removing pairwise expert blending per token."
      ],
      correctIndex: 3,
      hint: "In Expert Parallelism, how many times is each token's $d$-dimensional hidden state scattered to remote expert GPUs and gathered back under $k = 1$ versus $k = 2$?",
      explanation: "Both active FFN arithmetic ($k/N$) and cross-GPU `All-to-All` dispatch volume ($\\propto T k d$) scale linearly with $k$. Moving from `k = 2` to `k = 1` cuts both in half while retaining all 8 expert banks, trading away multi-expert blending per token."
    },
    {
      id: "quiz-5",
      title: "Logit Drift, Temperature, and Z-Loss",
      kicker: "Gating",
      question: "Halfway through a `BF16` MoE training run, router logits grow `5x` larger in magnitude even though router temperature is kept fixed at `T = 1.0`. What effect does this logit drift have on the routing heatmap and training stability?",
      options: [
        "It acts identically to cooling temperature to `T = 0.2`, collapsing rows toward sharp one-hot locks, starving runner-up gradients, and risking `exp()` overflow unless stabilized by `FP32` softmax and router z-loss.",
        "It raises routing entropy toward `1.0`, flattening every row into uniform `1/N` probabilities.",
        "It cancels out inside softmax because multiplying all logits by `5` leaves softmax outputs unchanged.",
        "It reduces the KV cache footprint of self-attention layers by `5x`."
      ],
      correctIndex: 0,
      hint: "Compare $\\text{Softmax}(5s / 1.0)$ against $\\text{Softmax}(s / 0.2)$: how does unbounded logit magnitude mimic temperature?",
      explanation: "Scaling logits up by `5x` is mathematically identical to dividing temperature by `5` (`T_eff = 0.2`). That collapses gating entropy toward one-hot locks and risks numerical overflow in `BF16` exponentials, which is why production MoEs compute routing in `FP32` with router z-loss."
    },
    {
      id: "quiz-6",
      title: "Connecting Hybrid Cache Savings to Serving Concurrency",
      kicker: "Hybrids",
      question: "On an `80 GiB` GPU with `48 GiB` occupied by MoE weights (`32 GiB` left for sequence state), a `32`-layer pure-attention model needs `16.00 GiB` per `128K` request (`0.50 GiB`/layer). Switching `24` of the `32` layers to selective SSM blocks (`0.002 GiB`/layer) increases maximum `128K` concurrent requests from `2` to roughly how many?",
      options: [
        "It stays at `2` requests, because MoE weights already occupy more than half the GPU.",
        "It drops to `1` request, because SSM recurrent matrices grow quadratically with `128K` context.",
        "It increases nearly `4x` to `7` concurrent requests (`4.048 GiB` per request inside `32 GiB`), directly unlocking higher decode batching.",
        "It increases `32x` to `64` concurrent requests because the `8` retained attention layers no longer store KV caches."
      ],
      correctIndex: 2,
      hint: "Compute the new per-request state memory $8(0.50) + 24(0.002)\\text{ GiB}$ and divide the `32 GiB` free VRAM budget by that number?",
      explanation: "The `8` attention layers require `4.00 GiB` and the `24` SSM layers add only `0.048 GiB`, totaling `4.048 GiB` per `128K` stream. Dividing `32 GiB` by `4.048 GiB` fits `7` concurrent long-context streams (nearly `4x` more than pure attention's `2`), boosting downstream serving concurrency."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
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
