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
      body: "Imagine hauling a heavy `20`-page cookbook across the kitchen just to chop a single onion, then putting it back before chopping the next slice. Generating text one token at a time in a Large Language Model (LLM) hits that exact hardware bottleneck. To emit one token for one user (`Batch = 1`), the GPU must stream every `2`-byte `BF16` weight from **High Bandwidth Memory** (HBM, the GPU's main memory pool moving at `3.35 TB/s`) only to run `2` floating-point operations (**FLOPs**, multiply and add) per weight. Dividing work by memory traffic defines **arithmetic intensity** in `FLOP/B`, which lands at just `1.0 FLOP/B` here.\n\nWhy does that matter? Because the H100's math cores can compute `989 TFLOP/s` (trillion operations per second), yet waiting on memory starves them down to `3.4 TF/s`, under `0.4%` of peak speed. On the left (or top) log-log **Roofline** chart, the orange decode dot sits far left in the memory-bound orange zone, while the purple prompt-prefill dot processes hundreds of prompt tokens together at `512 FLOP/B` on the flat green ceiling. The right (or bottom) panel compares their utilization bars above the drag handle. Next, we see how serving multiple users together climbs that diagonal ramp.",
      callout: "Single-request decoding is strictly memory-bandwidth bound, leaving over 99% of GPU tensor cores idle.",
      presetPatch: { view: "roofline", batchSize: 1 }
    },
    {
      id: "intro-2",
      kicker: "Arithmetic Intensity",
      title: "Climbing the Bandwidth Slope via Batching",
      body: "Slide 1 showed that reading the entire weight matrix from HBM for one single token wastes almost every math cycle on the chip. What if we keep that cookbook open on the counter and chop onions for $B$ different orders at once? In LLM serving, **batching** multiplies one loaded weight matrix against tokens from $B$ concurrent requests simultaneously, reusing every transferred byte $B$ times.\n\nThat weight reuse lifts decode arithmetic intensity linearly to $B$ `FLOP/B`, pushing throughput straight up the diagonal `3.35 TB/s` memory-bandwidth ramp. Look at the left panel now at `Batch = 64`: the orange decode dot has climbed to `214.4 TF/s` (`21.7%` of peak compute). Keep increasing $B$ past the dashed vertical **ridge point** $I^* = 989 / 3.35 \\approx 295$ `FLOP/B`, where memory delivery finally matches math speed, and the marker turns green on the flat `989 TFLOP/s` compute ceiling. Next, we discover why naive memory allocators block servers from fitting those large batches in VRAM.",
      callout: "Batching reuses every loaded weight byte across concurrent requests, lifting GPU utilization up the roofline slope.",
      presetPatch: { view: "roofline", batchSize: 64 }
    },
    {
      id: "intro-3",
      kicker: "KV Fragmentation",
      title: "Why Contiguous Memory Blocks Large Batches",
      body: "Slide 2 showed that large batches turn an idle GPU into a compute-saturated engine, so why do naive serving engines run out of VRAM long before batch size reaches `64` or `320`? Every active conversation must keep a growing **Key-Value (KV) cache** storing past attention vectors so it never recomputes earlier tokens from scratch. Because the server cannot predict how long a reply will run, a naive contiguous allocator reserves a huge continuous slab for the maximum `2048`-token context limit upfront for every single user.\n\nThis upfront reservation creates a pure software-allocator artifact called **internal fragmentation**: short requests lock massive empty slabs that no other user can touch. Look at the left panel in the `Paged KV & SpecDec` view across eight active requests (`Req 1` through `Req 8`): solid blue marks real tokens, while wide light-red bars show reserved empty padding wasting `70.4%` of KV VRAM. That stranded memory chokes concurrency and traps decoding at the bottom of the roofline. Next, we borrow a classic operating-system trick to reclaim that wasted space.",
      callout: "Upfront contiguous KV slabs waste over 70% of VRAM on reserved empty padding and cap serving batch size.",
      presetPatch: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "intro-4",
      kicker: "Virtual Memory Paging",
      title: "Slashing KV Waste with PagedAttention",
      body: "Slide 3 exposed how contiguous KV slabs strand over `70%` of GPU memory in empty reservations. **PagedAttention** fixes this systems bottleneck by borrowing virtual-memory paging from computer operating systems. Instead of locking one giant contiguous slab per request, it breaks each request's KV cache into small, non-contiguous `16`-token physical blocks mapped through a lightweight **page table** and allocates a fresh block only when a reply actually fills the previous one.\n\nWhy is this so effective? Because unused memory can exist only inside each sequence's final partially filled `16`-token block, never across thousands of speculative future slots. Look at the left panel now with paging enabled: the wide light-red padding disappears, leaving only sliver-thin light-green tail fragments and dropping KV memory waste from `70.4%` down to `1.1%`. That reclaimed VRAM unlocks far larger serving batches and pairs cleanly with KV-head sharing in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and constant-state layers in [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt). Next, we tackle single-user latency when batching alone cannot help.",
      callout: "PagedAttention maps logical KV caches to on-demand 16-token physical blocks, cutting fragmentation below 2%.",
      presetPatch: { view: "paged_spec", usePagedKv: true, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "intro-5",
      kicker: "Speculative Verification",
      title: "Draft-Verify Speedup and Weight Compression",
      body: "Slides 2 through 4 showed how paging and batching maximize total cluster throughput, yet one single interactive user still waits on slow sequential HBM weight reads for every word. **Speculative decoding** breaks that per-user latency wall by pairing a tiny, fast **draft model** with the large **target model**. The draft model rapidly guesses $K$ upcoming tokens, each costing only a small fraction $\\gamma = 0.10$ of one target step, and the target verifies all $K$ guesses together in one parallel forward pass using essentially one HBM weight read.\n\nWhat makes this trick remarkable is that **lossless rejection sampling** accepts agreeing prefixes and resamples the first mismatch so the final output follows the exact mathematical probability distribution of the large target model alone. Look at the purple curve on the right panel plotting speedup across lookahead $K = 1 \\dots 10$: at strong draft agreement (`0.85`) and lookahead `K = 5`, the orange dot hits `2.77x` lossless speedup. To shrink weight bytes further via quantization and adapters, see [Lab L.10](#lab=peft-lora-qlora-quantization-model-merging). Next, you will take the controls across both serving views.",
      callout: "Parallel target verification turns one HBM weight read into multiple lossless accepted tokens per step.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.85, specLookaheadK: 5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Climb the Memory-Bandwidth Wall via Batching",
      body: "Right now at `Batch = 1` in the `Prefill vs Decode` view, the orange decode marker sits at the far bottom-left (`1.0 FLOP/B`) delivering just `3.4 TF/s` out of the H100's `989 TFLOP/s` peak, under `0.4%` hardware utilization. Every single token forces the GPU to haul the entire `BF16` weight matrix out of HBM and immediately discard it.\n\nWhy do serving engines batch incoming user prompts continuously? Sharing each weight load across $B$ concurrent sequences multiplies arithmetic intensity by $B$ and sends throughput climbing up the `3.35 TB/s` diagonal bandwidth slope. Use the concurrency control (or drag the bottom handle horizontally) to amortize weight reads across enough active requests to lift decode throughput past `200 TFLOP/s`.",
      tryPrompt: "Increase concurrent decode requests so weight reuse lifts decode throughput past 200 TFLOP/s up the roofline slope.",
      presetPatch: { view: "roofline", batchSize: 1 },
      visibleControls: ["batchSize"],
      visibleLayers: ["roofline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just climbed the memory-bandwidth wall of the GPU Roofline model. At batch size 1, each BF16 weight byte fetched from HBM supports only one floating-point multiply-add pair (1 FLOP/B). Grouping concurrent requests reuses those same fetched weight bytes across every sequence in the batch, scaling attainable decode performance linearly along the 3.35 TB/s HBM slope past 200 TFLOP/s.",
      takeaway: "Batching reuses every HBM weight read across concurrent sequences, lifting decode throughput linearly along the bandwidth ramp.",
      goal: {
        prompt: "Amortize weight reads across enough concurrent requests in Prefill vs Decode view to push decode throughput past 200 TFLOP/s.",
        hint: "Raise the Decode Batch Size slider (or drag the bottom handle right) and watch the orange dot climb the diagonal bandwidth slope toward 214 TF/s.",
        check: (sim: LabL6Sim) => sim.view === "roofline" && sim.batchSize >= 64,
        progressText: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio
          });
          const perf = Math.min(res.h100PeakTflops, res.decodeArithIntensity * 3.35);
          return `Decode perf = ${perf.toFixed(1)} TF/s | Intensity = ${res.decodeArithIntensity.toFixed(0)} FLOP/B`;
        }
      },
      formalization: {
        label: "Roofline Bandwidth Bound",
        formula: "\\text{Perf}(I) = \\min\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{HBM}}\\right)",
        citations: ["williams2009roofline"]
      },
      microCheck: {
        question: "A 70B-parameter BF16 model serves a single user (`Batch = 1`) on fast H100 GPUs, yet tensor-core utilization hovers below `1%`. What is the physical root cause?",
        options: [
          "The H100 chip lacks enough 16-bit floating-point multipliers for transformer linear layers.",
          "Generating one token streams every weight byte from HBM for just ~2 FLOPs per weight (`1 FLOP/B`), starving tensor cores far below the `295 FLOP/B` ridge point.",
          "The KV cache is written to external SSD storage after every generated token.",
          "Softmax normalization inside attention accounts for over 99% of total floating-point operations."
        ],
        correctIndex: 1,
        hint: "Compare the arithmetic intensity of a matrix-vector multiply (1 token) against the GPU's compute-to-bandwidth ratio.",
        explanation: "At batch size 1, linear layers run as matrix-vector products with arithmetic intensity near `1 FLOP/B`, leaving tensor cores stalled waiting on `3.35 TB/s` HBM transfers."
      }
    },
    {
      id: "step-2",
      title: "Cross the Ridge Point to Compute-Bound Prefill",
      body: "In Step 1 you climbed well up the diagonal slope, yet at `Batch = 64` the orange decode dot still reaches only `214.4 TF/s` (`21.7%` peak) and remains stranded left of the dashed `295 FLOP/B` hardware ridge line. Compare that against the purple prompt-prefill marker at `512 FLOP/B`, which processes hundreds of prompt tokens together and sits flush on the flat `989 TFLOP/s` ceiling.\n\nWhy do modern serving stacks use large continuous batches or chunked prefill to cross that vertical cutoff? Past the ridge point, memory delivers bytes faster than math cores consume them, achieving peak cost efficiency per dollar of silicon. Continue scaling decode concurrency until the marker crosses the dashed ridge line and turns green on the flat compute ceiling.",
      tryPrompt: "Push decode arithmetic intensity across the hardware ridge point so execution transitions from orange memory-bound to green compute-bound.",
      presetPatch: { view: "roofline", batchSize: 64 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Ridge Point",
          title: "Where Memory Bandwidth Meets Peak Tensor FLOPs",
          body: "Step 1 showed performance climbing steeply with batch size, so you might ask where that climb stops. Every accelerator has a fixed hardware balance point called the **ridge point** $I^* = P_{\\text{peak}} / BW_{\\text{HBM}}$, dividing peak math throughput (`989 TFLOP/s`) by peak memory bandwidth (`3.35 TB/s`), which equals roughly `295 FLOP/B` on an H100.\n\nLeft of that dashed vertical cutoff (shaded light orange), tensor cores wait on HBM transfers and speed rises linearly with intensity. Right of the ridge point (shaded light green), HBM feeds weights fast enough to keep every math unit busy, so throughput flattens at `989 TFLOP/s`. Production engines blend prompt tokens into decode steps via **chunked prefill** specifically to keep every GPU step right of $I^*$.",
          callout: "Crossing the 295 FLOP/B ridge point transitions serving from bandwidth-starved to fully compute-saturated."
        }
      ],
      visibleControls: ["batchSize"],
      visibleLayers: ["roofline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just crossed the H100 hardware ridge point from memory-bound into compute-bound execution. Once arithmetic intensity exceeds 295 FLOP/B, HBM supplies BF16 weight bytes faster than tensor cores can multiply them, so performance hits the flat 989 TFLOP/s compute ceiling and stops rising with additional batching.",
      takeaway: "Past the hardware ridge point, serving saturates peak tensor-core FLOPs and achieves maximum hardware efficiency.",
      goal: {
        prompt: "Push decode arithmetic intensity past the hardware ridge point so the marker turns green on the flat compute ceiling.",
        hint: "Keep increasing Decode Batch Size in Prefill vs Decode view until arithmetic intensity crosses the dashed vertical ridge line.",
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
          const regime = res.decodeArithIntensity >= res.h100RidgePoint ? "Compute-bound" : "Memory-bound";
          return `Intensity = ${res.decodeArithIntensity.toFixed(0)} FLOP/B | Regime: ${regime}`;
        }
      },
      formalization: {
        label: "Hardware Ridge Point",
        formula: "I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{HBM}}} \\approx 295\\text{ FLOP/Byte}",
        citations: ["williams2009roofline"]
      },
      microCheck: {
        question: "Once a batched LLM serving step reaches `350 FLOP/B` on an H100 (`ridge point = 295 FLOP/B`), doubling the batch size further to `700 FLOP/B` produces what change in attainable TFLOP/s?",
        options: [
          "Attainable TFLOP/s doubles because memory bandwidth scales linearly forever.",
          "Attainable TFLOP/s stays flat at the `989 TFLOP/s` compute ceiling while per-step latency grows with the larger batch.",
          "Memory bandwidth drops by half due to cache thrashing.",
          "KV-cache memory drops to zero once tensor cores saturate."
        ],
        correctIndex: 1,
        hint: "Look at the horizontal roof to the right of the dashed ridge line on the Roofline chart.",
        explanation: "Right of the ridge point, execution is already capped by `P_peak = 989 TFLOP/s`. Further batching cannot exceed peak compute throughput and only increases step latency and KV-cache demand."
      }
    },
    {
      id: "step-3",
      title: "Slash KV Waste with PagedAttention",
      body: "Reaching the compute-saturated batches from Step 2 requires packing dozens of active KV caches inside finite GPU VRAM. Look at the left panel in the `Paged KV & SpecDec` view right now with contiguous allocation active: `Req 1` through `Req 8` each lock a worst-case `2048`-token slab upfront, leaving `70.4%` of VRAM trapped as light-red empty padding.\n\nWhy does this software fragmentation directly hurt compute speed? Every gigabyte stranded inside empty reservations is a concurrent user you cannot admit into the batch, forcing decoding back down the roofline slope. Reconfigure the KV-cache allocator to use on-demand virtual-memory paging blocks so memory waste plunges below `5%`.",
      tryPrompt: "Switch the KV-cache allocator from contiguous slabs to on-demand virtual-memory paging so memory waste drops below 5%.",
      presetPatch: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Memory Paging",
          title: "Freeing VRAM to Unlock Larger Serving Batches",
          body: "In Steps 1 and 2, larger batches pushed decoding straight up the H100 roofline, yet real production clusters run out of VRAM long before hitting `320` concurrent users. Traditional allocators lose over half of KV memory to two software artifacts: **internal fragmentation** inside over-reserved sequence slabs and **external fragmentation** in leftover gaps between differently sized buffers.\n\nArchitectural tools such as grouped-query attention in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and fixed-size states in [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt) shrink each token's memory footprint. **PagedAttention** attacks the allocator side directly by slicing KV caches into uniform `16`-token physical blocks mapped through a page table, reclaiming stranded VRAM for higher concurrency.",
          callout: "Virtual-memory KV paging reclaims over 60% of stranded VRAM, directly unlocking larger serving batches."
        }
      ],
      visibleControls: ["view", "usePagedKv"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just eliminated contiguous KV-cache fragmentation with virtual-memory paging. Instead of reserving worst-case 2048-token slabs upfront, PagedAttention allocates 16-token physical blocks only as each sequence grows. Waste is now strictly bounded by the tiny partially filled final block of each request, plummeting from 70.4% down to 1.1% and freeing VRAM for much larger batches.",
      takeaway: "PagedAttention slashes internal KV-cache waste to a single partial block per request, expanding maximum batch size.",
      goal: {
        prompt: "Eliminate contiguous KV-cache fragmentation in Paged KV & SpecDec view so VRAM waste falls below 5%.",
        hint: "Turn on the Paged KV-Cache toggle to replace upfront 2048-token contiguous slabs with on-demand 16-token virtual-memory blocks.",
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
          return `Allocator: ${sim.usePagedKv ? "Paged" : "Contiguous"} | KV waste = ${waste.toFixed(1)}%`;
        }
      },
      formalization: {
        label: "PagedAttention Waste Fraction",
        formula: "\\text{Waste} = 1 - \\frac{\\sum \\text{SeqLen}}{\\sum \\lceil \\text{SeqLen} / b \\rceil \\cdot b}",
        citations: ["kwon2023vllm"]
      },
      microCheck: {
        question: "Why does a contiguous KV-cache allocator waste over 60% of GPU memory when serving eight variable-length chat requests?",
        options: [
          "Network packet retransmissions duplicate KV tensors across InfiniBand links.",
          "Because final reply length is unknown upfront, it reserves maximum-context contiguous slabs per request, stranding unused slots as internal fragmentation.",
          "Using 16-bit BF16 floats takes four times more memory than 64-bit doubles.",
          "Contiguous allocators recompute all keys and values from scratch on every decode step."
        ],
        correctIndex: 1,
        hint: "Look at the light-red region next to the blue real-token bar for each request in contiguous mode.",
        explanation: "Without virtual-memory paging, allocators pre-reserve contiguous memory for the maximum possible sequence length, leaving most of that VRAM unused while blocking other requests from using it."
      }
    },
    {
      id: "step-4",
      title: "Maximize Speculative Decoding Speedup",
      body: "Paged memory expands cluster batch throughput, yet a latency-sensitive single user still waits on slow HBM weight reads unless each target pass validates multiple tokens at once. Inspect the purple speedup curve on the right panel plotting speculative decoding speedup across lookahead horizons $K = 1 \\dots 10$, with the orange dot marking your current configuration. Right now with weak draft agreement (`0.40`) and `K = 3`, expected accepted tokens sit at `1.62` and net speedup is only `1.25x`.\n\nWhy does pushing lookahead $K$ too far backfire when draft agreement is weak? You pay extra draft steps only for the target verifier to reject tail guesses. Strengthen draft-to-target alignment (slider or drag handle) and tune the lookahead horizon near the curve's peak to achieve more than `2.2x` lossless decode speedup.",
      tryPrompt: "Align the draft model closely with the target verifier and choose an efficient lookahead horizon to achieve a strong lossless speculative speedup.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.4, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Draft & Verify",
          title: "Trading Draft Accuracy Against Lookahead Length",
          body: "Step 3 freed KV memory for larger batches, yet batching improves total throughput rather than single-stream generation latency. **Speculative decoding** accelerates an individual reply by letting a tiny fast draft model propose $K$ candidate tokens sequentially, each costing a small fraction $\\gamma = 0.10$ of one target step.\n\nNext, the large target model checks all $K$ guesses simultaneously in one parallel pass, turning a single HBM weight load into up to $K + 1$ verified tokens. Lossless rejection sampling guarantees the exact output distribution of the target model. On average, $(1 - \\alpha^{K+1}) / (1 - \\alpha)$ tokens advance per cycle while wall time scales by $(1 + K\\gamma)$, creating a clear sweet spot in $K$ for every draft agreement rate $\\alpha$.",
          callout: "Optimal speculative speedup balances expected accepted streak length against linear draft-step overhead."
        }
      ],
      visibleControls: ["acceptAlpha", "specLookaheadK"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just optimized the lossless draft-verify speedup frontier. Verifying K candidate tokens in parallel amortizes one target HBM weight read across the entire accepted prefix. Once draft acceptance climbs high enough that expected streak length grows faster than the linear (1 + K gamma) draft delay, tuning lookahead near the purple curve's crest unlocks well over 2.2x faster decoding without changing output probabilities.",
      takeaway: "High draft acceptance paired with a well-tuned lookahead horizon turns parallel target verification into multi-fold lossless speedups.",
      goal: {
        prompt: "Achieve at least a 2.2x lossless decode speedup in Paged KV & SpecDec view.",
        hint: "Raise Acceptance Alpha so longer draft streaks survive verification, then place Lookahead K near the crest of the purple speedup curve.",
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
          return `Speedup = ${res.specSpeedup.toFixed(2)}x | Expected tokens = ${res.expectedTokens.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Speculative Decoding Speedup",
        formula: "\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K \\gamma)}",
        citations: ["leviathan2023speculative"]
      },
      microCheck: {
        question: "A draft model has moderate acceptance $\\alpha = 0.50$ and relative step cost $\\gamma = 0.10$. Why does raising lookahead $K$ from `3` to `10` actually make speculative decoding slower?",
        options: [
          "The target model drops its KV cache whenever lookahead exceeds 5 tokens.",
          "Expected accepted streak length saturates below `2.0` tokens while every extra draft token still adds linear wall-clock cost $K \\gamma$.",
          "Rejection sampling stops preserving the target distribution above $K = 5$.",
          "Parallel target verification shifts from GPU tensor cores onto the host CPU."
        ],
        correctIndex: 1,
        hint: "Evaluate $(1 - 0.5^{K+1}) / (1 - 0.5)$ versus $(1 + 0.1 K)$ as $K$ increases from `3` to `10`.",
        explanation: "When $\\alpha = 0.50$, expected accepted tokens quickly plateau near `2.0`, so drafting 10 tokens wastes `1.0` full target-step equivalent on tail guesses that are almost always rejected."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Single-Token Decode Roofline",
      kicker: "Roofline",
      question: "A `BF16` LLM runs at `Batch = 1` on an H100 (`989 TFLOP/s`, `3.35 TB/s` HBM). Why does doubling GPU compute speed without raising HBM bandwidth leave single-user token latency practically unchanged?",
      options: [
        "Because BF16 weights cannot execute on tensor cores during autoregressive decoding.",
        "Because batch-1 decoding has arithmetic intensity near `1 FLOP/B` (far below the `295 FLOP/B` ridge point), so runtime is governed by HBM weight transfer bandwidth.",
        "Because KV caches must be transferred over PCIe from host RAM on every token.",
        "Because subword detokenization dominates wall-clock latency over matrix multiplies."
      ],
      correctIndex: 1,
      hint: "Check which side of the Roofline ridge point `Batch = 1` sits on and which hardware limit sets the diagonal slope.",
      explanation: "Left of the ridge point, performance equals $I \\cdot BW_{\\text{HBM}}$. Raising peak compute $P_{\\text{peak}}$ raises only the flat ceiling, leaving memory-bound batch-1 latency untouched."
    },
    {
      id: "quiz-2",
      title: "PagedAttention Block Allocation",
      kicker: "KV Memory",
      question: "Eight requests of lengths `95` to `1540` tokens run with maximum context `2048`. How does PagedAttention cut KV-cache memory waste from `70.4%` down to `1.1%`?",
      options: [
        "By allocating non-contiguous `16`-token physical blocks on demand through a page table, limiting waste to part of each sequence's final block.",
        "By evicting all KV entries older than `16` tokens so cache size stays constant.",
        "By padding every incoming prompt to the exact same batch-wide length.",
        "By compressing all keys and values to 1-bit binary signs inside CPU registers."
      ],
      correctIndex: 0,
      hint: "Compare reserving `2048` contiguous slots upfront against allocating `16`-token blocks only as tokens arrive.",
      explanation: "PagedAttention decouples logical token order from contiguous physical RAM, allocating fixed `16`-token pages dynamically so at most `15` unused slots remain at the tail of each sequence."
    },
    {
      id: "quiz-3",
      title: "Speculative Decoding Quality Guarantee",
      kicker: "Speculation",
      question: "A serving team deploys speculative decoding with a small 1B draft model and a 70B target model. What determines both the speedup and whether output quality degrades?",
      options: [
        "Output quality always degrades to the 1B draft model's accuracy, while speedup depends only on vocabulary size.",
        "Speedup grows linearly forever with lookahead $K$ regardless of how often the target rejects draft guesses.",
        "Target weights never need to be loaded from HBM once the draft model warms up.",
        "Lossless rejection sampling preserves the exact 70B target distribution, while speedup depends on draft acceptance $\\alpha$ relative to draft cost $\\gamma$ and lookahead $K$."
      ],
      correctIndex: 3,
      hint: "Recall why speculative decoding is called lossless and check the numerator and denominator of its speedup formula.",
      explanation: "Modified rejection sampling mathematically guarantees samples drawn from the exact target distribution, while net speedup equals $(1 - \\alpha^{K+1}) / [(1 - \\alpha)(1 + K\\gamma)]$."
    },
    {
      id: "quiz-4",
      title: "Why Prefill Saturates Compute",
      kicker: "Hardware",
      question: "On the exact same GPU and model weights, why does prompt prefill reach `989 TFLOP/s` (`100%` compute utilization) while single-request decode stalls near `3.4 TFLOP/s`?",
      options: [
        "Prefill skips loading layer weights from HBM by caching them permanently in L1 registers.",
        "Prefill automatically switches model weights to 1-bit precision.",
        "Prefill multiplies the loaded weights against hundreds of prompt tokens in parallel, lifting arithmetic intensity past the `295 FLOP/B` ridge point.",
        "Decode executes sequentially on the host CPU whereas prefill executes on the GPU."
      ],
      correctIndex: 2,
      hint: "Compare matrix-matrix multiplication over $S$ prompt tokens against matrix-vector multiplication for `1` decoded token.",
      explanation: "Processing hundreds of prompt tokens per weight load turns GEMV into GEMM, pushing arithmetic intensity to `512 FLOP/B` well beyond the `295 FLOP/B` H100 ridge point."
    },
    {
      id: "quiz-5",
      title: "End-to-End Serving Stack Synergy",
      kicker: "Systems",
      question: "How does enabling PagedAttention indirectly increase GPU tensor-core compute utilization on the hardware Roofline?",
      options: [
        "It overclocks GPU tensor-core frequency by `3x` during attention kernels.",
        "It reclaims fragmented KV-cache VRAM so larger concurrent request batches fit in memory, shifting decode rightward up the bandwidth slope.",
        "It replaces linear projection matrix multiplies with constant-time hash lookups.",
        "It cuts the GPU's hardware ridge point $I^*$ in half permanently."
      ],
      correctIndex: 1,
      hint: "Connect reclaimed VRAM capacity to higher concurrent batch size $B$ and arithmetic intensity $I$.",
      explanation: "Eliminating over `60%` KV memory waste lets the scheduler pack far more concurrent requests into VRAM, raising decode batch size $B$ and pushing arithmetic intensity upward along the Roofline."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Deriving Batch-1 Decode Arithmetic Intensity on BF16 Weights",
      category: "theory",
      markdown: "Consider a linear projection $y = Wx$ with weight matrix $W \\in \\mathbb{R}^{d \\times d}$ stored in `BF16` (`2` bytes per parameter). Processing a batch of $B$ tokens executes $2 B d^2$ floating-point operations (one multiply and one add per entry) while reading $2 d^2$ bytes of weights from HBM (ignoring tiny activation traffic for $B \\ll d$). Dividing FLOPs by weight bytes gives $I(B) = (2 B d^2) / (2 d^2) = B\\text{ FLOP/B}$. At $B = 1$, $I = 1\\text{ FLOP/B}$, capping an H100 (`3.35 TB/s`) at `3.35 TFLOP/s` out of `989 TFLOP/s`.",
      formula: "I(B) = \\frac{2 B d^2\\text{ FLOPs}}{2 d^2\\text{ Bytes}} = B\\text{ FLOP/Byte}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "The Roofline Model and Continuous Batching",
      category: "systems",
      markdown: "Williams, Waterman, and Patterson (2009) bounded attainable kernel throughput by $\\text{Perf}(I) = \\min(P_{\\text{peak}}, I \\cdot BW_{\\text{HBM}})$. In static batching, short requests sit idle waiting for the longest reply in the batch, lowering effective $B$. Iteration-level **continuous batching** (Orca/vLLM) inserts newly arrived requests at every decode step as soon as any sequence emits an end-of-sequence token, keeping effective arithmetic intensity $I$ high along the Roofline ramp.",
      formula: "\\text{Perf}(I) = \\min\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{HBM}}\\right), \\quad I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{HBM}}}",
      citations: ["williams2009roofline", "kwon2023vllm"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Internal, External, and Reservation Fragmentation in KV Caches",
      category: "systems",
      markdown: "Contiguous KV allocators suffer three distinct forms of memory loss: **reservation waste** (future slots pre-allocated up to `max_seq_len` that a reply never reaches), **internal fragmentation** (over-allocated power-of-two slabs), and **external fragmentation** (non-contiguous free gaps left when requests finish out of order). In our 8-request workload (`4,857` actual tokens vs `16,384` reserved slots), reservation waste alone consumes `70.4%` of KV VRAM, matching empirical measurements reported in vLLM.",
      formula: "\\text{Waste}_{\\text{contig}} = 1 - \\frac{\\sum_{i=1}^B S_i}{B \\cdot S_{\\max}}",
      citations: ["kwon2023vllm"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "PagedAttention Block Tables and Copy-on-Write Prefix Sharing",
      category: "architecture",
      markdown: "PagedAttention partitions each sequence's KV cache into fixed blocks of $b$ tokens (typically $b = 16$) and maintains a logical-to-physical **block table** inside the custom attention kernel. Beyond cutting internal waste below $b / (2 \\bar{S})$ (typically `< 4%`), virtual paging enables zero-copy **prefix caching** and **beam-search copy-on-write**: multiple requests sharing a long system prompt point their logical block tables to the exact same physical VRAM blocks until outputs diverge.",
      formula: "\\mathbb{E}[\\text{Waste}_{\\text{paged}}] \\approx \\frac{b - 1}{2 \\bar{S}} \\ll 1",
      citations: ["kwon2023vllm", "dao2022flashattn"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Lossless Rejection Sampling Proof for Speculative Decoding",
      category: "theory",
      markdown: "Given target distribution $p(x)$ and draft distribution $q(x)$, speculative decoding accepts a drafted token $x \\sim q$ with probability $\\min(1, p(x)/q(x))$. On rejection, it resamples from the normalized residual $p'(x) = \\text{norm}(\\max(0, p(x) - q(x)))$. Summing the accepted and resampled pathways proves exact distributional invariance: $P(x) = q(x)\\min(1, p(x)/q(x)) + (1 - \\alpha)\\, p'(x) = \\min(p(x), q(x)) + \\max(0, p(x) - q(x)) = p(x)$ for every token $x$.",
      formula: "P(x) = \\min\\big(p(x), q(x)\\big) + \\max\\big(0, p(x) - q(x)\\big) = p(x)",
      citations: ["leviathan2023speculative"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Weight Quantization as an Orthogonal Roofline Multiplier",
      category: "systems",
      markdown: "Because batch-1 decode intensity is $I = (2 B d^2) / (b_w d^2) = 2B / b_w$, halving weight precision from `BF16` ($b_w = 2$ bytes) to `FP8` ($b_w = 1$ byte) or `INT4` ($b_w = 0.5$ bytes) multiplies arithmetic intensity by `2x` or `4x` at the exact same batch size. Thus weight-only quantization (AWQ/GPTQ in [Lab L.10](#lab=peft-lora-qlora-quantization-model-merging)) directly accelerates memory-bound single-user decoding even without increasing batch concurrency.",
      formula: "I(B, b_w) = \\frac{2 B}{b_w}\\text{ FLOP/Byte}",
      citations: ["williams2009roofline", "lin2023awq"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Chunked Prefill and Prefill-Decode Disaggregation",
      category: "systems",
      markdown: "Mixing long prompt prefills (`I > 500`) with memory-bound decodes (`I << 295`) in the same iteration creates two opposing challenges: unchunked prefills stall active users' inter-token latency, whereas isolated small-batch decodes underutilize tensor cores. **Chunked prefill** slices long prompts into fixed token chunks piggybacked onto decode batches so every step hovers near $I^*$, while **prefill-decode disaggregation** places prefill and decode on separate GPU pools connected by fast KV transfer.",
      formula: "I_{\\text{chunk}} = \\frac{B_{\\text{decode}} + S_{\\text{chunk}}}{b_w / 2} \\ge I^*",
      citations: ["williams2009roofline", "kwon2023vllm"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Latency vs Throughput Tradeoff Above the Ridge Point",
      category: "theory",
      markdown: "Below the ridge point ($B < I^*$), increasing batch size keeps per-step wall latency almost constant (dominated by fixed weight-read time $M_W / BW_{\\text{HBM}}$) while multiplying total tokens per second almost for free. Above the ridge point ($B > I^*$), step latency grows linearly with $B$ because tensor cores are saturated, so total throughput plateaus at $P_{\\text{peak}}$ while individual user time-per-output-token (TPOT) degrades linearly with $B$.",
      formula: "t_{\\text{step}}(B) \\approx \\max\\left(\\frac{M_W}{BW_{\\text{HBM}}},\\; \\frac{2 B N_{\\text{params}}}{P_{\\text{peak}}}\\right)",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Combining GQA, FlashAttention, and PagedAttention",
      category: "architecture",
      markdown: "Modern serving stacks stack three complementary memory optimizations: Grouped-Query Attention (GQA) reduces KV bytes per token by sharing KV heads across query groups, **FlashAttention** fuses attention into on-chip SRAM tiles without materializing the $O(S^2)$ score matrix in HBM, and **PagedAttention** eliminates allocator waste across dynamic batches. Together they allow a single 80 GiB GPU to serve dozens of long-context streams concurrently.",
      formula: "M_{\\text{KV, total}} = \\sum_{i=1}^B \\left\\lceil \\frac{S_i}{b} \\right\\rceil \\cdot b \\cdot (2 L H_{\\text{kv}} d_h b_{\\text{dtype}})",
      citations: ["kwon2023vllm", "dao2022flashattn", "ainslie2023gqa"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Choosing Block Size b in PagedAttention Kernels",
      category: "systems",
      markdown: "Block size $b$ balances memory granularity against GPU kernel efficiency. Very small blocks ($b = 4$) minimize final-block tail waste but bloat page-table lookups and break coalesced HBM memory reads. Very large blocks ($b = 128$) maximize vectorized memory throughput yet reintroduce up to `127` wasted slots per request. In practice, $b = 16$ or $b = 32$ matches GPU warp memory transactions while keeping average waste below `2%` to `4%`.",
      formula: "\\text{Waste}(b) = 1 - \\frac{\\sum_{i=1}^B S_i}{\\sum_{i=1}^B \\lceil S_i / b \\rceil \\cdot b}",
      citations: ["kwon2023vllm"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Geometric Series Derivation of Expected Accepted Tokens",
      category: "theory",
      markdown: "Under i.i.d. draft acceptance probability $\\alpha$ across $K$ proposed tokens, each step always produces at least `1` token (either rejecting at position 1 and sampling from the residual, or accepting all $K$ plus a bonus token sampled from the target at position $K + 1$). Summing the truncated geometric probabilities yields expected tokens emitted per verification pass $\\mathbb{E}[N_{\\text{tok}}] = \\sum_{j=0}^K \\alpha^j = (1 - \\alpha^{K+1}) / (1 - \\alpha)$, bounded above by $1 / (1 - \\alpha)$ as $K \\to \\infty$.",
      formula: "\\mathbb{E}[N_{\\text{tok}}] = \\sum_{j=0}^K \\alpha^j = \\frac{1 - \\alpha^{K+1}}{1 - \\alpha}",
      citations: ["leviathan2023speculative"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Optimal Lookahead K* and Batch-Size Roofline Coupling",
      category: "systems",
      markdown: "Speculative decoding relies on free compute headroom in the memory-bound regime ($B(K+1) < I^*$), where verifying $K+1$ tokens in parallel takes nearly the same wall time as `1` token. As batch size grows toward the ridge point, target verification latency starts rising with $K$, shrinking net speedup. In the low-batch regime, differentiating $\\text{Speedup}(K)$ shows that higher $\\alpha$ or lower draft ratio $\\gamma$ shifts the optimal lookahead $K^*$ rightward, which is why modern speculative heads (Medusa, EAGLE) reuse target hidden states to push $\\gamma$ well below `0.05`.",
      formula: "K^*(\\alpha, \\gamma) = \\arg\\max_{K \\ge 1} \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K\\gamma)}",
      citations: ["leviathan2023speculative", "williams2009roofline"]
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
