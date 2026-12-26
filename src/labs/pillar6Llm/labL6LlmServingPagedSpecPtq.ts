import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeLlmServingPagedSpecPtq } from "../../sim/llmSystemsArchCore";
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

export interface LabL6Sim {
  view: "roofline" | "paged_spec";
  batchSize: number;
  blockSize: 16 | 32 | 64 | 128;
  usePagedKv: boolean;
  acceptAlpha: number;
  specLookaheadK: number;
  draftCostRatio: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "roofline",
  batchSize: 1,
  blockSize: 16,
  usePagedKv: true,
  acceptAlpha: 0.75,
  specLookaheadK: 4,
  draftCostRatio: 0.1
};

function buildParamsKey(s: Omit<LabL6Sim, "lastParamsKey">): string {
  return `${s.view}|${s.batchSize}|${s.blockSize}|${s.usePagedKv}|${s.acceptAlpha.toFixed(2)}|${s.specLookaheadK}|${s.draftCostRatio.toFixed(2)}`;
}

function toSimParams(params: LabParams): LabL6Sim {
  const viewRaw = String(params.view ?? "roofline");
  const view: "roofline" | "paged_spec" = viewRaw === "paged_spec" ? "paged_spec" : "roofline";
  const batchSize = clamp(Math.round(Number(params.batchSize ?? 1)), 1, 512);
  const blockSizeRaw = Number(params.blockSize ?? 16);
  const blockSize: 16 | 32 | 64 | 128 = [16, 32, 64, 128].includes(blockSizeRaw)
    ? (blockSizeRaw as 16 | 32 | 64 | 128)
    : 16;
  const usePagedKv = Boolean(params.usePagedKv ?? true);
  const acceptAlpha = clamp(Number(params.acceptAlpha ?? 0.75), 0.3, 0.95);
  const specLookaheadK = clamp(Math.round(Number(params.specLookaheadK ?? 4)), 1, 10);
  const draftCostRatio = clamp(Number(params.draftCostRatio ?? 0.1), 0.05, 0.3);
  const base = { view, batchSize, blockSize, usePagedKv, acceptAlpha, specLookaheadK, draftCostRatio };
  return { ...base, lastParamsKey: buildParamsKey(base) };
}

function syncSimWithParams(sim: LabL6Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL6Inspector: React.FC<LabInspectorProps<LabL6Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "roofline", label: "Prefill vs Decode" },
        { key: "paged_spec", label: "Paged & Spec" }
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
    p.view === "roofline"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Decode Batch Size: ${p.batchSize}`),
          React.createElement("input", {
            type: "range",
            min: 1,
            max: 512,
            step: 1,
            value: p.batchSize,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("batchSize", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "paged_spec"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Paged KV-Cache: ${p.usePagedKv ? "Enabled" : "Disabled"}`),
          React.createElement(
            "button",
            {
              onClick: () => setParam("usePagedKv", !p.usePagedKv),
              style: {
                width: "100%",
                padding: "6px",
                borderRadius: "6px",
                background: p.usePagedKv ? PALETTE.green : PALETTE.orange,
                color: "#ffffff",
                border: "none",
                fontWeight: 600,
                cursor: "pointer"
              }
            },
            p.usePagedKv ? "Disable Paged KV (Contiguous Waste)" : "Enable Paged KV Blocks"
          )
        )
      : null,
    p.view === "paged_spec"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Acceptance Alpha: ${p.acceptAlpha.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.3,
            max: 0.95,
            step: 0.05,
            value: p.acceptAlpha,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("acceptAlpha", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "paged_spec"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Spec Lookahead K: ${p.specLookaheadK}`),
          React.createElement("input", {
            type: "range",
            min: 1,
            max: 10,
            step: 1,
            value: p.specLookaheadK,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("specLookaheadK", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      : null
  );
};

export const labL6LlmServingPagedSpecPtq: LabDefinition<LabL6Sim> = {
  slug: "llm-serving-paged-kv-speculative-peft-ptq",
  code: "L.6",
  pillarId: "pillar6_llm",
  title: "LLM Inference Serving: Roofline, PagedAttention & Speculative Decoding",
  shortTitle: "LLM Serving & Roofline",
  subtitle: "Analyze memory-vs-compute rooflines from single-token decode to batched prefill, eliminate KV-cache fragmentation with virtual memory paging, and accelerate decoding via draft-verify speculation.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "paged-serving",
  controlsSummary: "Switch between Prefill vs Decode Roofline and Paged & Spec views, tune decode batch size, toggle PagedAttention KV blocks, and adjust draft acceptance rate and lookahead K.",
  landmarkPapers: ["williams2009roofline", "kwon2023vllm", "leviathan2023speculative"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL6Sim => toSimParams(params),
  resetSim: (sim: LabL6Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "decode-batch-1",
      label: "Batch-1 Memory Wall",
      description: "Single-request decoding hits the HBM memory bandwidth wall far below the H100 compute ceiling.",
      params: { view: "roofline", batchSize: 1, usePagedKv: true, acceptAlpha: 0.75, specLookaheadK: 4 }
    },
    {
      id: "batched-compute-roof",
      label: "Batched Compute Roof",
      description: "Large batch size pushes arithmetic intensity past the 295 FLOP/B ridge point onto the H100 compute ceiling.",
      params: { view: "roofline", batchSize: 320, usePagedKv: true, acceptAlpha: 0.75, specLookaheadK: 4 }
    },
    {
      id: "contig-fragmented",
      label: "Contig Fragmented",
      description: "Contiguous pre-allocated KV-cache suffers from severe internal memory fragmentation across concurrent requests.",
      params: { view: "paged_spec", batchSize: 16, usePagedKv: false, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "paged-spec-fast",
      label: "Paged Spec Fast",
      description: "Virtual-memory KV paging combined with high-acceptance speculative decoding multiplies serving throughput.",
      params: { view: "paged_spec", batchSize: 16, usePagedKv: true, acceptAlpha: 0.85, specLookaheadK: 5 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Serving View",
      options: [
        { label: "Prefill vs Decode", value: "roofline" },
        { label: "Paged KV & SpecDec", value: "paged_spec" }
      ]
    },
    {
      kind: "slider",
      key: "batchSize",
      label: "Decode Batch Size",
      min: 1,
      max: 512,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "roofline") === "roofline"
    },
    {
      kind: "toggle",
      key: "usePagedKv",
      label: "Paged KV-Cache",
      visibleWhen: (p: LabParams) => String(p.view ?? "roofline") === "paged_spec"
    },
    {
      kind: "slider",
      key: "acceptAlpha",
      label: "Acceptance Alpha",
      min: 0.3,
      max: 0.95,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "roofline") === "paged_spec"
    },
    {
      kind: "slider",
      key: "specLookaheadK",
      label: "Lookahead K",
      min: 1,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "roofline") === "paged_spec"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Roofline Bottleneck",
      title: "Why Single-Token Decode Starves GPU Compute",
      body: "Imagine hauling a 20-page recipe book from shelf to counter just to chop a single onion. Autoregressive Large Language Model (LLM) decoding hits that same wall: generating one token (`Batch = 1`) streams 2-byte BF16 weights from High Bandwidth Memory (`HBM`) at `3.35 TB/s` to do only 2 floating-point operations (FLOPs) per weight, yielding an arithmetic intensity (FLOPs per transferred byte) of `1.0 FLOP/B`. On the left (or top) log-log chart, the orange decode dot sits far below the H100's `989 TFLOP/s` roof (`3.4 TF/s`, under `0.4%` peak), while purple marks compute-bound prompt prefill at `512 FLOP/B`. The right (or bottom) panel compares their utilization above the bottom drag handle.",
      callout: "Single-request decoding is strictly memory-bandwidth bound, not compute bound.",
      presetPatch: { view: "roofline", batchSize: 1 }
    },
    {
      id: "intro-2",
      kicker: "Arithmetic Intensity",
      title: "Climbing the Bandwidth Slope via Batching",
      body: "Why care about batch size during serving? Each weight matrix read from `HBM` can multiply tokens from $B$ concurrent requests at once, reusing those loaded bytes $B$ times instead of discarding them after one token. That reuse lifts decode arithmetic intensity linearly to $B$ FLOP/B. At `Batch = 64`, the orange decode dot climbs the `3.35 TB/s` bandwidth ramp to `214.4 TF/s` (`21.7%` peak). Crossing the dashed ridge point at $I^* = 989 / 3.35 \\approx 295$ FLOP/B (around `Batch = 320` or chunked prefill) turns the marker green on the flat compute ceiling.",
      callout: "Higher batch size reuses loaded weights across tokens, raising GPU utilization.",
      presetPatch: { view: "roofline", batchSize: 64 }
    },
    {
      id: "intro-3",
      kicker: "KV Fragmentation",
      title: "Why Contiguous Memory Blocks Large Batches",
      body: "If larger batches unlock GPU throughput, why do naive servers run out of memory at small batch sizes? Each transformer request stores a Key-Value (`KV`) cache that grows token by token. As the left panel shows for eight requests (`Req 1` through `Req 8`), contiguous allocation reserves the entire 2048-token maximum window upfront for every sequence. Blue marks real tokens while light-red padding shows wasted space inside those reserved slabs. That internal fragmentation wastes `70.4%` of VRAM here, blocking the big batches needed to climb the roofline.",
      callout: "Contiguous KV-cache reservation wastes memory and starves serving concurrency.",
      presetPatch: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "intro-4",
      kicker: "Virtual Memory Paging",
      title: "Slashing KV Waste with PagedAttention",
      body: "PagedAttention borrows virtual-memory paging from operating systems to fix that waste. Instead of reserving huge contiguous slabs, it slices each request's KV cache into non-contiguous 16-token physical blocks mapped through a lightweight page table and allocated only as new tokens arrive. Look at the left panel now: the light-red padding vanishes, leaving only tiny light-green partial-block tails and dropping waste from `70.4%` down to `1.1%` (well below `10%`). This pairs naturally with KV-head sharing in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and constant-state layers in [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt).",
      callout: "Paged KV blocks free wasted VRAM so servers can run much larger batches.",
      presetPatch: { view: "paged_spec", usePagedKv: true, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "intro-5",
      kicker: "Speculative Verification",
      title: "Draft-Verify Speedup & Weight Compression",
      body: "Batching boosts total throughput, yet a single user still waits on slow sequential token reads. Speculative decoding breaks that latency wall by pairing a tiny fast draft model with the large target verifier. The draft model proposes $K$ tokens at small relative step cost $\\gamma = 0.10$, and the target checks all $K$ in one parallel forward pass using roughly one HBM weight read for up to $K + 1$ tokens. Lossless rejection sampling preserves the exact target output distribution, hitting `2.77x` speedup on the purple curve at `K = 5` and acceptance `0.85`. To shrink weight bytes further, see [Lab L.10](#lab=peft-lora-qlora-quantization-model-merging).",
      callout: "Parallel verification amortizes HBM weight reads across multiple accepted tokens.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.85, specLookaheadK: 5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Climb the Memory-Bandwidth Wall via Batching",
      body: "At `Batch = 1`, the orange decode dot sits far left at `1.0 FLOP/B` and achieves just `3.4 TF/s` out of the H100's `989 TFLOP/s` ceiling (under `0.4%` utilization). Paying full HBM transfer time for a single user wastes almost every tensor core cycle on the chip. Raising Decode Batch Size shares each weight read across multiple requests so arithmetic intensity grows proportionally to batch size. Raise Decode Batch Size to `64` or higher (using the slider or dragging the bottom handle right) to climb the `3.35 TB/s` slope.",
      tryPrompt: "Raise Decode Batch Size to 64 or higher to climb the roofline slope.",
      presetPatch: { view: "roofline", batchSize: 1 },
      visibleControls: ["batchSize"],
      visibleLayers: ["roofline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Single-token generation fetches all BF16 weights from HBM once per emitted token. Grouping B active sequences reuses those same fetched bytes across B matrix-vector products, pushing throughput linearly up the 3.35 TB/s memory-bandwidth ramp.",
      takeaway: "Batching increases decode arithmetic intensity linearly along the memory-bandwidth roof.",
      goal: {
        prompt: "Raise Decode Batch Size to 64 or higher in Prefill vs Decode view.",
        check: (sim: LabL6Sim) => sim.view === "roofline" && sim.batchSize >= 64,
        progressText: (sim: LabL6Sim) => `Batch size = ${sim.batchSize} (target >= 64)`
      },
      formalization: {
        label: "Roofline Bandwidth Bound",
        formula: "\\text{Perf}(I) = \\min\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{HBM}}\\right)",
        citations: ["williams2009roofline"]
      },
      microCheck: {
        question: "Why is batch-1 autoregressive LLM decoding memory-bandwidth bound rather than compute bound?",
        options: [
          "Modern GPUs lack floating-point multiplication units",
          "Each generated token loads all model weights from HBM for just one low-intensity forward step",
          "KV caches are stored over network disks",
          "Softmax layers dominate floating-point operation counts"
        ],
        correctIndex: 1,
        explanation: "With batch size 1, arithmetic intensity is near 1 FLOP/Byte, well below the 295 FLOP/Byte hardware ridge point."
      }
    },
    {
      id: "step-2",
      title: "Cross the Ridge Point to Compute-Bound Prefill",
      body: "Even at batch `64`, the orange decode dot achieves `214.4 TF/s` (`21.7%` peak) and remains left of the dashed `295 FLOP/B` ridge line. Compare that against the purple prompt-prefill marker at `512 FLOP/B`, which processes many prompt tokens together to sit on the flat `989 TFLOP/s` roof. Production servers use large batches or chunked prefill to reach this saturated zone where GPUs deliver peak cost efficiency. Raise Decode Batch Size to `320` or higher until the dot crosses `295 FLOP/B` and turns green on the compute ceiling.",
      tryPrompt: "Raise Decode Batch Size to 320 or higher to cross the 295 FLOP/B ridge point.",
      presetPatch: { view: "roofline", batchSize: 64 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Ridge Point",
          title: "Where Memory Bandwidth Meets Peak Tensor FLOPs",
          body: "Where does the dashed vertical cutoff come from? The hardware ridge point $I^* = P_{\\text{peak}} / BW_{\\text{HBM}}$ divides peak compute (`989 TFLOP/s`) by peak memory bandwidth (`3.35 TB/s`), landing near `295 FLOP/B` on an H100. Left of that dashed line, tensor cores stall waiting for bytes from HBM, colored light orange. Right of it, math takes longer than data transfer, colored light green. Techniques like chunked prefill deliberately blend prompt tokens into decode batches so every step crosses past $I^*$.",
          callout: "Crossing 295 FLOP/B shifts serving from bandwidth-starved to compute-saturated."
        }
      ],
      visibleControls: ["batchSize"],
      visibleLayers: ["roofline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Past the 295 FLOP/B balance ratio between compute and bandwidth, HBM delivers weight bytes faster than tensor cores consume them. Extra batching stops lifting throughput because execution is now capped by the flat 989 TFLOP/s peak.",
      takeaway: "Prefill and large-batch chunked serving operate on the compute-bound roof above the ridge point.",
      goal: {
        prompt: "Raise Decode Batch Size to 320 or higher to reach the compute-bound regime.",
        check: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio
          });
          return sim.view === "roofline" && res.decodeArithIntensity >= res.h100RidgePoint;
        },
        progressText: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio
          });
          return `Intensity = ${res.decodeArithIntensity.toFixed(0)} FLOP/B (target >= ${res.h100RidgePoint})`;
        }
      },
      formalization: {
        label: "Hardware Ridge Point",
        formula: "I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{HBM}}} \\approx 295\\text{ FLOP/Byte}",
        citations: ["williams2009roofline"]
      },
      microCheck: {
        question: "What happens to GPU execution once arithmetic intensity exceeds the hardware ridge point?",
        options: [
          "Memory bandwidth becomes twice as slow",
          "Attainable performance saturates at the flat peak TFLOP/s compute ceiling",
          "KV-cache memory drops to zero",
          "Batch size must drop back to 1"
        ],
        correctIndex: 1,
        explanation: "Right of the ridge point, tensor cores stay busy continuously and hardware reaches its peak compute roof."
      }
    },
    {
      id: "step-3",
      title: "Slash KV Waste with PagedAttention",
      body: "Reaching large decode batches requires packing dozens of concurrent request KV caches into finite GPU VRAM. In the `Paged KV & SpecDec` view with Paged KV-Cache disabled, `Req 1` through `Req 8` each reserve a full contiguous 2048-token slab, leaving `70.4%` of VRAM wasted in light-red padding (internal and external fragmentation). We care because wasted slots directly cap concurrency and force decoding back down the roofline. Enable Paged KV-Cache to switch to 16-token blocks and slash waste to `1.1%` (well below `10%`).",
      tryPrompt: "Switch to Paged KV & SpecDec view and enable Paged KV-Cache.",
      presetPatch: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Memory Paging",
          title: "Freeing VRAM to Unlock Larger Serving Batches",
          body: "In Steps 1 and 2, scaling batch size drove decoding up the H100 roofline, yet real servers hit VRAM limits long before compute peaks. Both internal fragmentation inside over-reserved slabs and external gaps between differently sized buffers eat away scarce GPU memory. Architectural ideas like KV-head sharing in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and fixed-size states in [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) shrink each token's footprint. Paging attacks the allocator side, mapping logical caches to uniform 16-token physical blocks.",
          callout: "Virtual-memory KV blocks reclaim over 60% of wasted VRAM for larger batches."
        }
      ],
      visibleControls: ["view", "usePagedKv"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Upfront contiguous reservations force every short sequence to lock worst-case sequence buffers, stranding memory unused. On-demand 16-token physical pages grow alongside generation, bounding overhead strictly to the final partially filled block.",
      takeaway: "PagedAttention eliminates internal KV-cache fragmentation and expands maximum batch concurrency.",
      goal: {
        prompt: "Enable Paged KV-Cache in Paged KV & SpecDec view.",
        check: (sim: LabL6Sim) => sim.view === "paged_spec" && sim.usePagedKv,
        progressText: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio
          });
          const waste = sim.usePagedKv ? res.pagedWastePct : res.contiguousWastePct;
          return `Paged KV: ${sim.usePagedKv ? "On" : "Off"} (KV waste = ${waste.toFixed(1)}%)`;
        }
      },
      formalization: {
        label: "PagedAttention Waste Fraction",
        formula: "\\text{Waste} = 1 - \\frac{\\sum \\text{SeqLen}}{\\sum \\lceil \\text{SeqLen} / b \\rceil \\cdot b}",
        citations: ["kwon2023vllm"]
      },
      microCheck: {
        question: "What causes massive memory waste in contiguous LLM KV-cache allocators?",
        options: [
          "TCP packet retransmissions over InfiniBand",
          "Internal and external fragmentation from reserving maximum sequence lengths per request",
          "Using 16-bit floats instead of 64-bit floats",
          "Recomputing attention keys from scratch every step"
        ],
        correctIndex: 1,
        explanation: "Contiguous allocators reserve worst-case sequence buffers for every request, leaving most of that memory unused."
      }
    },
    {
      id: "step-4",
      title: "Maximize Speculative Decoding Speedup",
      body: "Paged memory enables larger batches, yet latency-critical single requests stay memory-bound unless we verify multiple candidate tokens per target weight read. Look at the purple curve on the right panel plotting speculative speedup across lookahead $K = 1 \\dots 10$, with the orange dot showing your active point. At low acceptance $\\alpha = 0.40$ and $K = 3$, expected accepted tokens sit at `1.62` and speedup is only `1.25x`. Raise Acceptance Alpha to `0.80` or higher (or drag the handle right) and tune Lookahead $K$ until speedup reaches `2.2x` or higher.",
      tryPrompt: "Raise Acceptance Alpha and tune Lookahead K so speedup reaches 2.2x or higher.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.4, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Draft & Verify",
          title: "Trading Draft Accuracy Against Lookahead Length",
          body: "How can we emit more than one token per HBM weight read without corrupting output quality? Speculative decoding lets a tiny fast draft model guess $K$ future tokens, each costing a fraction $\\gamma = 0.10$ of one target forward pass. The large target model then verifies all $K$ guesses in parallel in roughly one weight read, using lossless rejection sampling to keep its exact output distribution. On average, $(1 - \\alpha^{K+1}) / (1 - \\alpha)$ tokens advance per pass while total time grows by $(1 + K\\gamma)$.",
          callout: "Peak speedup balances expected accepted tokens against draft overhead."
        }
      ],
      visibleControls: ["acceptAlpha", "specLookaheadK"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Checking K proposed tokens simultaneously reuses one target HBM pass across all K positions. As draft agreement climbs past 0.80, expected accepted length outpaces the (1 + K gamma) draft delay, unlocking over 2x faster token emission without altering exact probabilities.",
      takeaway: "High draft acceptance turns parallel target verification into multi-fold decode speedups without altering output distribution.",
      goal: {
        prompt: "Raise Acceptance Alpha and tune Lookahead K to achieve at least 2.2x speedup.",
        check: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio
          });
          return sim.view === "paged_spec" && res.specSpeedup >= 2.2;
        },
        progressText: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio
          });
          return `Speedup = ${res.specSpeedup.toFixed(2)}x (target >= 2.20x)`;
        }
      },
      formalization: {
        label: "Speculative Decoding Speedup",
        formula: "\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K \\gamma)}",
        citations: ["leviathan2023speculative"]
      },
      microCheck: {
        question: "Why does increasing lookahead $K$ eventually hurt speedup when draft acceptance $\\alpha$ is low?",
        options: [
          "The target model loses its attention weights",
          "Most drafted tail tokens are rejected while every draft step still pays overhead $K \\gamma$",
          "PagedAttention stops allocating blocks above $K = 5$",
          "Verification switches from GPU to CPU"
        ],
        correctIndex: 1,
        explanation: "When acceptance is low, expected accepted length saturates early while the $(1 + K\\gamma)$ draft time penalty keeps growing."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Decode Memory Bottleneck",
      kicker: "Roofline",
      question: "Why is single-request autoregressive LLM decoding memory-bandwidth bound rather than compute bound?",
      options: [
        "GPUs lack enough matrix multiplication units",
        "Each generated token loads all model weights from HBM for very low arithmetic intensity",
        "KV caches are streamed from external disk drives",
        "Tokenization consumes more FLOPs than attention"
      ],
      correctIndex: 1,
      hint: "Compare arithmetic intensity during batch-1 decode versus the hardware ridge point.",
      explanation: "Batch-1 decoding performs roughly 1 FLOP per byte of weight loaded, far below the 295 FLOP/B H100 ridge point."
    },
    {
      id: "quiz-2",
      title: "PagedAttention Mechanism",
      kicker: "KV Memory",
      question: "How does PagedAttention eliminate internal fragmentation in LLM serving?",
      options: [
        "By splitting KV caches into fixed-size physical blocks allocated on demand like virtual memory",
        "By discarding all KV states after 16 tokens",
        "By fixing every prompt to an identical padded length",
        "By storing KV caches exclusively in CPU registers"
      ],
      correctIndex: 0,
      hint: "Think about operating system virtual memory paging.",
      explanation: "Mapping non-contiguous logical KV blocks to physical blocks on demand restricts waste to at most part of the final block."
    },
    {
      id: "quiz-3",
      title: "Speculative Decoding Speedup",
      kicker: "Speculation",
      question: "What primarily governs the net speedup of speculative decoding?",
      options: [
        "The number of separate GPUs dedicated to tokenizers",
        "Removing rejection sampling so outputs become approximate",
        "Increasing vocabulary size above one million tokens",
        "Draft token acceptance probability relative to draft-to-target cost ratio and lookahead length"
      ],
      correctIndex: 3,
      hint: "Look at the numerator and denominator of the expected speedup formula.",
      explanation: "Speedup scales with expected accepted tokens per verification pass divided by $(1 + K\\gamma)$."
    },
    {
      id: "quiz-4",
      title: "Prefill vs Decode Ridge Point",
      kicker: "Hardware",
      question: "Why does prompt prefill achieve near-100% H100 compute utilization while batch-1 decode achieves under 1%?",
      options: [
        "Prefill skips loading weights from HBM",
        "Prefill uses lower-precision 1-bit weights automatically",
        "Prefill processes hundreds of prompt tokens in parallel, pushing arithmetic intensity past the ridge point",
        "Decode executes sequentially on the host CPU"
      ],
      correctIndex: 2,
      hint: "Think about how processing $S$ tokens together multiplies FLOPs per loaded weight byte.",
      explanation: "Processing hundreds of tokens per weight load pushes arithmetic intensity to 512 FLOP/B, well past the 295 FLOP/B ridge."
    },
    {
      id: "quiz-5",
      title: "Serving Stack Synergy",
      kicker: "Systems",
      question: "How does enabling PagedAttention indirectly raise GPU compute utilization on the hardware roofline?",
      options: [
        "It increases GPU clock frequency by 3x",
        "It frees wasted KV-cache memory so larger request batches fit in VRAM, moving decode rightward up the roofline",
        "It replaces all matrix multiplies with lookup tables",
        "It halves the hardware ridge point permanently"
      ],
      correctIndex: 1,
      hint: "Connect reclaimed VRAM capacity to higher concurrent batch size.",
      explanation: "Reclaiming fragmented KV memory allows higher batch sizes, increasing decode arithmetic intensity along the bandwidth slope."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "The Roofline Model for LLM Prefill & Decode",
      category: "theory",
      markdown: "Williams, Waterman, and Patterson (2009) introduced the Roofline visual performance model, bounding kernel throughput by peak FLOP/s and memory bandwidth. In LLM serving, single-token decode sits far left of the ridge point while batched prefill reaches the compute ceiling.",
      formula: "\\text{Perf} = \\min(P_{\\text{peak}},\\; I \\cdot BW)",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-2",
      title: "vLLM & PagedAttention: Virtual Memory for KV Caches",
      category: "systems",
      markdown: "Kwon et al. (2023) applied OS virtual memory paging to KV-cache management, slashing internal fragmentation below 4% and enabling higher serving batch sizes.",
      formula: "\\text{Waste} < 4\\%",
      citations: ["kwon2023vllm"]
    },
    {
      id: "dd-3",
      title: "Lossless Speculative Decoding & Compression Links",
      category: "architecture",
      markdown: "Leviathan et al. (2023) proved that parallel verification with rejection sampling preserves the exact target distribution while multiplying memory-bound decode speed. For reducing weight transfer bytes directly via quantization and low-rank adapters, see [Lab L.10](#lab=peft-lora-qlora-quantization-model-merging).",
      formula: "\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K \\gamma)}",
      citations: ["leviathan2023speculative"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL6Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    if (state.sim.view === "roofline") {
      return [
        {
          id: "sim-handle",
          x: panels.left.x + panels.left.w * 0.5,
          y: panels.left.y + panels.left.h - 11,
          radius: 8,
          label: `batch ${state.sim.batchSize}`
        }
      ];
    }
    return [
      {
        id: "sim-handle",
        x: panels.right.x + panels.right.w * 0.5,
        y: panels.right.y + panels.right.h - 11,
        radius: 8,
        label: `alpha ${state.sim.acceptAlpha.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL6Sim) => {
    if (handleId !== "sim-handle") return;
    if (sim.view === "roofline") {
      const delta = Math.abs(pointer.dx) >= 1 ? Math.round(pointer.dx * 1.5) : pointer.dx > 0 ? 1 : -1;
      const nextBatch = clamp(sim.batchSize + delta, 1, 512);
      sim.batchSize = nextBatch;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("batchSize", nextBatch);
    } else {
      const nextAlpha = Number(clamp(Math.round((sim.acceptAlpha + pointer.dx * 0.003) * 20) / 20, 0.3, 0.95).toFixed(2));
      sim.acceptAlpha = nextAlpha;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("acceptAlpha", nextAlpha);
    }
  },

  getHud: (sim: LabL6Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeLlmServingPagedSpecPtq({
      batchSize: sim.batchSize,
      blockSize: sim.blockSize,
      usePagedKv: sim.usePagedKv,
      acceptAlpha: sim.acceptAlpha,
      specLookaheadK: sim.specLookaheadK,
      draftCostRatio: sim.draftCostRatio
    });

    if (sim.view === "roofline") {
      const decodeTflops = Math.min(res.h100PeakTflops, res.decodeArithIntensity * 3.35);
      const isComputeBound = res.decodeArithIntensity >= res.h100RidgePoint;
      return [
        { label: "Batch Size", value: `${sim.batchSize}`, tone: "blue" },
        { label: "Intensity", value: `${res.decodeArithIntensity.toFixed(0)} F/B`, tone: isComputeBound ? "green" : "orange" },
        { label: "Decode Perf", value: `${decodeTflops.toFixed(0)} TF/s`, tone: "purple" },
        { label: "Regime", value: isComputeBound ? "Compute" : "Memory", tone: isComputeBound ? "green" : "orange" }
      ];
    }

    const waste = sim.usePagedKv ? res.pagedWastePct : res.contiguousWastePct;
    return [
      { label: "Paged KV", value: sim.usePagedKv ? "On" : "Off", tone: sim.usePagedKv ? "green" : "red" },
      { label: "KV Waste", value: `${waste.toFixed(1)}%`, tone: waste < 15 ? "green" : "orange" },
      { label: "Spec Alpha", value: sim.acceptAlpha.toFixed(2), tone: "blue" },
      { label: "Spec Speedup", value: `${res.specSpeedup.toFixed(2)}x`, tone: "purple" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL6Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeLlmServingPagedSpecPtq({
      batchSize: sim.batchSize,
      blockSize: sim.blockSize,
      usePagedKv: sim.usePagedKv,
      acceptAlpha: sim.acceptAlpha,
      specLookaheadK: sim.specLookaheadK,
      draftCostRatio: sim.draftCostRatio
    });

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "roofline") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "H100 Roofline: Decode vs Prefill", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Bottleneck & Utilization", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      // Left panel: Log-log H100 Roofline plot
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padLeft = isCompact ? 34 : 42;
      const padRight = isCompact ? 10 : 16;
      const topPad = isCompact ? 14 : 20;
      const botPad = isCompact ? 48 : 54;
      const plotW = Math.max(60, left.w - padLeft - padRight);
      const plotH = Math.max(40, left.h - topPad - botPad);
      const px0 = left.x + padLeft;
      const py0 = left.y + topPad;

      const xMinL = Math.log10(1);
      const xMaxL = Math.log10(1024);
      const yMinL = Math.log10(1);
      const yMaxL = Math.log10(1800);
      const toX = (intensity: number) => px0 + ((Math.log10(clamp(intensity, 1, 1024)) - xMinL) / (xMaxL - xMinL)) * plotW;
      const toY = (tflops: number) => py0 + plotH - ((Math.log10(clamp(tflops, 1, 1800)) - yMinL) / (yMaxL - yMinL)) * plotH;

      const ridgeX = toX(res.h100RidgePoint);
      const roofY = toY(res.h100PeakTflops);

      // Background zones
      ctx.fillStyle = "rgba(235, 104, 52, 0.06)";
      ctx.fillRect(px0, py0, Math.max(0, ridgeX - px0), plotH);
      ctx.fillStyle = "rgba(27, 175, 122, 0.06)";
      ctx.fillRect(ridgeX, py0, Math.max(0, px0 + plotW - ridgeX), plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(px0, py0, plotW, plotH);

      // Y-axis ticks
      ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
      for (const yv of [1, 10, 100, res.h100PeakTflops]) {
        const gy = toY(yv);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.beginPath();
        ctx.moveTo(px0, gy);
        ctx.lineTo(px0 + plotW, gy);
        ctx.stroke();

        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText(`${yv}`, px0 - 4, gy + 3);
      }

      // Clipped roofline geometry
      ctx.save();
      ctx.beginPath();
      ctx.rect(px0, py0, plotW, plotH);
      ctx.clip();

      // Ridge line
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ridgeX, py0);
      ctx.lineTo(ridgeX, py0 + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Roofline ceiling
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(toX(1), toY(3.35));
      ctx.lineTo(ridgeX, roofY);
      ctx.lineTo(toX(1024), roofY);
      ctx.stroke();

      // Batch reference curve dots
      for (const pt of res.rooflineCurve) {
        const bx = toX(pt.intensityFlopPerByte);
        const by = toY(pt.attainableTflops);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(bx, by, 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      // Prefill point
      const preX = toX(res.prefillArithIntensity);
      const preY = toY(res.h100PeakTflops);
      ctx.fillStyle = PALETTE.purple;
      ctx.beginPath();
      ctx.arc(preX, preY, 5, 0, Math.PI * 2);
      ctx.fill();

      // Active Decode point
      const decTflops = Math.min(res.h100PeakTflops, res.decodeArithIntensity * 3.35);
      const decX = toX(res.decodeArithIntensity);
      const decY = toY(decTflops);
      const isCompute = res.decodeArithIntensity >= res.h100RidgePoint;
      ctx.fillStyle = isCompute ? PALETTE.green : PALETTE.orange;
      ctx.beginPath();
      ctx.arc(decX, decY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Labels inside plot
      ctx.font = isCompact ? "bold 8.5px sans-serif" : "bold 9.5px sans-serif";
      ctx.fillStyle = PALETTE.purple;
      ctx.textAlign = "right";
      ctx.fillText("Prefill (512)", preX - 4, preY + 13);

      ctx.fillStyle = isCompute ? PALETTE.green : PALETTE.orange;
      const decLabelRight = decX < px0 + plotW * 0.55;
      ctx.textAlign = decLabelRight ? "left" : "right";
      ctx.fillText(`Decode B=${sim.batchSize}`, decX + (decLabelRight ? 7 : -7), clamp(decY - 6, py0 + 11, py0 + plotH - 4));

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Ridge 295", Math.min(ridgeX + 3, px0 + plotW - 44), py0 + plotH - 5);
      ctx.restore();

      // X-axis ticks cleanly above bottom handle
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
      ctx.textAlign = "center";
      for (const xv of [1, 4, 16, 64, 295, 1024]) {
        ctx.fillText(`${xv}`, toX(xv), py0 + plotH + 11);
      }
      ctx.restore();

      // Right panel: Decode vs Prefill Utilization Breakdown
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 10 : 14);
      const rw = Math.max(60, right.w - (isCompact ? 20 : 28));
      const decodeTflops = Math.min(res.h100PeakTflops, res.decodeArithIntensity * 3.35);
      const decodeUtilPct = (decodeTflops / res.h100PeakTflops) * 100;
      const isComputeRight = res.decodeArithIntensity >= res.h100RidgePoint;
      const stepY = clamp(Math.floor((right.h - 14) / 4), 22, 46);
      const barH = stepY < 28 ? 8 : 12;
      let ry = right.y + (stepY < 28 ? 12 : 18);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = stepY < 28 ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Decode (B=${sim.batchSize}): ${decodeTflops.toFixed(1)} TF/s (${decodeUtilPct.toFixed(1)}%)`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ctx.fillStyle = isComputeRight ? PALETTE.green : PALETTE.orange;
      ctx.fillRect(rx, ry + 4, rw * clamp(decodeUtilPct / 100, 0.01, 1), barH);
      ry += stepY;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Prefill (512 F/B): ${res.h100PeakTflops} TF/s (100%)`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ry += stepY;

      ctx.fillStyle = isComputeRight ? PALETTE.green : PALETTE.orange;
      ctx.font = stepY < 28 ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText(
        isComputeRight ? "Regime: Compute-Bound (Saturated)" : "Regime: Memory-Bandwidth Bound (3.35 TB/s)",
        rx,
        ry
      );
      ry += stepY * 0.65;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = stepY < 28 ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillText(`H100 Ridge: ${res.h100RidgePoint} FLOP/B | Peak: ${res.h100PeakTflops} TFLOP/s`, rx, ry);
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "KV Memory Allocation (8 Requests)", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Speculative Speedup Curve (K=1..10)", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      // Left panel: Request allocation bars (no drag handle on left panel, clean headroom!)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const lx = left.x + (isCompact ? 8 : 14);
      const lw = Math.max(60, left.w - (isCompact ? 16 : 28));
      let ly = left.y + (isCompact ? 11 : 16);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(
        sim.usePagedKv
          ? `Paged KV Blocks (Waste: ${res.pagedWastePct.toFixed(1)}%)`
          : `Contiguous Allocation (Waste: ${res.contiguousWastePct.toFixed(1)}%)`,
        lx,
        ly
      );
      ly += isCompact ? 7 : 12;

      const numReqs = Math.min(8, res.requestLengths.length);
      const availH = Math.max(48, left.y + left.h - ly - 4);
      const rowGap = availH < 95 ? 1.5 : 3;
      const rowH = clamp((availH - rowGap * (numReqs - 1)) / numReqs, 6, 22);
      const maxSeq = res.maxSeqLen;
      const labelLeftW = isCompact ? 28 : 34;
      const labelRightW = isCompact ? 28 : 34;
      const totalW = Math.max(30, lw - labelLeftW - labelRightW);
      const bx = lx + labelLeftW;

      for (let i = 0; i < numReqs; i++) {
        const reqLen = res.requestLengths[i];
        const y = ly + i * (rowH + rowGap);
        const activeW = Math.max(3, (reqLen / maxSeq) * totalW);
        const lastBlockTail = (sim.blockSize - (reqLen % sim.blockSize)) % sim.blockSize;
        const wasteW = sim.usePagedKv
          ? (lastBlockTail === 0 ? 0 : Math.max(1.5, (lastBlockTail / maxSeq) * totalW))
          : (activeW >= totalW ? 0 : Math.max(3, totalW - activeW));

        ctx.fillStyle = PALETTE.sub;
        ctx.font = rowH < 10 ? "7.5px sans-serif" : "9px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(`Req ${i + 1}`, lx, y + rowH * 0.78);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, y, totalW, rowH);

        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(bx, y, activeW, rowH);

        if (!sim.usePagedKv) {
          if (wasteW > 0) {
            ctx.fillStyle = "rgba(227, 73, 72, 0.45)";
            ctx.fillRect(bx + activeW, y, wasteW, rowH);
          }
        } else {
          const drawWasteW = Math.min(wasteW, totalW - activeW);
          if (drawWasteW > 0) {
            ctx.fillStyle = "rgba(27, 175, 122, 0.45)";
            ctx.fillRect(bx + activeW, y, drawWasteW, rowH);
          }
          // Subtle page block boundaries at sim.blockSize
          const blockPx = (sim.blockSize / maxSeq) * totalW;
          if (blockPx >= 6) {
            ctx.strokeStyle = "rgba(255, 255, 255, 0.5)";
            ctx.lineWidth = 0.8;
            for (let tx = bx + blockPx; tx < bx + activeW; tx += blockPx) {
              ctx.beginPath();
              ctx.moveTo(tx, y);
              ctx.lineTo(tx, y + rowH);
              ctx.stroke();
            }
          }
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = rowH < 10 ? "7.5px sans-serif" : "9px sans-serif";
        ctx.fillText(`${reqLen}t`, bx + totalW + 4, y + rowH * 0.78);
      }
      ctx.restore();

      // Right panel: Speculative Speedup curve with explicit K=1..10 & Y ticks + bottom handle
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const padLeft = isCompact ? 28 : 36;
      const padRight = isCompact ? 10 : 14;
      const topPad = isCompact ? 16 : 22;
      const botPad = isCompact ? 48 : 54;
      const plotW = Math.max(60, right.w - padLeft - padRight);
      const plotH = Math.max(36, right.h - topPad - botPad);
      const px0 = right.x + padLeft;
      const py0 = right.y + topPad;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Speedup (Alpha: ${sim.acceptAlpha.toFixed(2)})`, px0, right.y + (isCompact ? 10 : 14));

      const curve = res.speedupCurve;
      const maxCurveY = curve.length > 0 ? Math.max(...curve.map((c) => c.speedup)) : 3.0;
      const yMin = 0.5;
      const yMax = Math.max(3.5, Math.ceil(maxCurveY * 2) / 2);
      const kToX = (k: number) => px0 + ((k - 1) / 9) * plotW;
      const spdToY = (s: number) => py0 + plotH - clamp((s - yMin) / (yMax - yMin), 0, 1) * plotH;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(px0, py0, plotW, plotH);
      ctx.strokeRect(px0, py0, plotW, plotH);

      // Y-axis ticks & grid
      ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
      const yTicks = yMax > 4.0 ? [1.0, 2.0, 3.0, 4.0] : [1.0, 2.0, 3.0];
      for (const yv of yTicks) {
        if (yv > yMax) continue;
        const gy = spdToY(yv);
        ctx.strokeStyle = yv === 1.0 ? "rgba(148, 163, 184, 0.55)" : "rgba(148, 163, 184, 0.25)";
        ctx.setLineDash(yv === 1.0 ? [3, 3] : []);
        ctx.beginPath();
        ctx.moveTo(px0, gy);
        ctx.lineTo(px0 + plotW, gy);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText(`${yv.toFixed(1)}x`, px0 - 4, gy + 3);
      }

      // Clipped curve
      if (curve.length > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(px0, py0, plotW, plotH);
        ctx.clip();

        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2;
        ctx.beginPath();
        curve.forEach((pt, i) => {
          const px = kToX(pt.k);
          const py = spdToY(pt.speedup);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();

        for (const pt of curve) {
          ctx.fillStyle = PALETTE.purple;
          ctx.beginPath();
          ctx.arc(kToX(pt.k), spdToY(pt.speedup), 2.2, 0, Math.PI * 2);
          ctx.fill();
        }

        const activePt = curve.find((c) => c.k === sim.specLookaheadK) || curve[0];
        const apX = kToX(activePt.k);
        const apY = spdToY(activePt.speedup);
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(apX, apY, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(`K=${sim.specLookaheadK}: ${activePt.speedup.toFixed(2)}x`, px0 + 6, py0 + 13);
        ctx.restore();
      }

      // Explicit K = 1..10 x-axis ticks cleanly above bottom handle
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
      ctx.textAlign = "center";
      for (let k = 1; k <= 10; k++) {
        ctx.fillText(`${k}`, kToX(k), py0 + plotH + 11);
      }
      ctx.restore();
    }

    ctx.restore();

    const handles = labL6LlmServingPagedSpecPtq.getHandles
      ? labL6LlmServingPagedSpecPtq.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        labelOffsetY: -20,
        bounds: sim.view === "roofline" ? panels.left : panels.right
      });
    }
  },

  Inspector: LabL6Inspector
};
