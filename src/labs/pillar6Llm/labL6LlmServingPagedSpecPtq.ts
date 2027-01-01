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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: LLM Serving & Roofline",
      body: "Training a language model happens once, yet serving it to millions of users runs every second of the day. In this lab, you will explore the hardware physics behind fast LLM inference: why single-user decoding starves GPU tensor cores, how batching climbs the roofline, how PagedAttention eliminates stranded VRAM, and how speculative decoding speeds up single streams without changing a single output probability.",
      callout: "Analyze memory-vs-compute rooflines from single-token decode to batched prefill, eliminate KV-cache fragmentation with virtual memory paging, and accelerate decoding via draft-verify speculation.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Roofline Bottleneck",
      title: "Why Single-Token Decode Starves GPU Compute",
      body: "Picture hauling a heavy `20`-page cookbook across the kitchen just to chop one onion, then returning it to the shelf before chopping the next slice. Generating one token at a time (`Batch = 1`) hits that exact wall: the GPU streams every `2`-byte `BF16` weight from **High Bandwidth Memory** (HBM, at $BW_{\\text{HBM}} = 3.35\\text{ TB/s}$) just to run `2` floating-point operations (**FLOPs**, multiply and add) per weight. That ratio of math to bytes moved is **arithmetic intensity** $I = 1.0\\text{ FLOP/B}$.\n\nAttainable speed obeys the **Roofline bound** $\\text{Perf}(I) = \\min(P_{\\text{peak}},\\; I \\cdot BW_{\\text{HBM}})$: whichever wall hits first wins. Even though an H100 boasts $P_{\\text{peak}} = 989\\text{ TFLOP/s}$, at $I = 1$ memory bandwidth caps speed at `3.35 TF/s` (under `0.4%` peak). On the left log-log Roofline chart, orange decode sits far left in the memory-bound zone while purple prompt prefill processes hundreds of tokens at `512 FLOP/B` on the flat green roof; the right bars compare utilization. Next, we climb that ramp via batching.",
      callout: "Single-request decoding is strictly HBM-bandwidth bound at 1 FLOP/B, leaving over 99% of GPU tensor cores idle.",
      presetPatch: { view: "roofline", batchSize: 1 }
    },
    {
      id: "intro-2",
      kicker: "Arithmetic Intensity",
      title: "Climbing the Bandwidth Slope via Batching",
      body: "Slide 1 showed that hauling an entire weight matrix out of HBM for a single token leaves over `99%` of the chip idle. What if you keep that cookbook open on the counter and prep $B$ orders at once? In LLM serving, **batching** multiplies one loaded weight matrix against tokens from $B$ concurrent requests at the same time. Reusing every fetched byte $B$ times lifts arithmetic intensity linearly to $I(B) = B\\text{ FLOP/B}$.\n\nUnder $\\text{Perf}(I) = \\min(P_{\\text{peak}}, I \\cdot BW_{\\text{HBM}})$, speed climbs steadily up the `3.35 TB/s` diagonal ramp until $I$ hits the dashed vertical **ridge point** $I^* = P_{\\text{peak}} / BW_{\\text{HBM}} = 989 / 3.35 \\approx 295\\text{ FLOP/B}$. Gut check: left of `295`, doubling batch size doubles speed; right of `295`, math cores are already full so speed stays flat at `989 TFLOP/s`.\n\nLook at the left panel at `Batch = 64`: the orange decode dot has risen to `214.4 TF/s` (`21.7%` peak), still climbing toward the green `989 TFLOP/s` roof. Next, we uncover why naive memory allocators stop servers from fitting large batches in VRAM.",
      callout: "Batching reuses every loaded weight byte across B requests, lifting decode intensity linearly toward the 295 FLOP/B ridge.",
      presetPatch: { view: "roofline", batchSize: 64 }
    },
    {
      id: "intro-3",
      kicker: "KV Fragmentation",
      title: "Why Contiguous Memory Blocks Large Batches",
      body: "Slide 2 showed that large batches turn an idle GPU into a compute-saturated engine, so why do naive serving engines run out of VRAM long before batch size reaches `64` or `320`? Every active chat stores a growing **Key-Value (KV) cache** of past attention vectors so it never recomputes earlier words. Because the server cannot know final reply length $S_i$ ahead of time, a naive contiguous allocator reserves a full `2048`-token maximum slab $S_{\\max}$ upfront for every user.\n\nThat upfront reservation creates a pure software-allocator artifact called **internal fragmentation**, stranding $\\text{Waste}_{\\text{contig}} = 1 - \\sum_i S_i / (B \\cdot S_{\\max})$ of total KV VRAM in empty space. Quick gut check: if average replies are `600` tokens inside `2048`-token slabs, over `70%` of your GPU memory sits empty!\n\nLook at the left panel in `Paged KV & SpecDec` view across eight active requests (`Req 1` through `Req 8`): solid blue marks real tokens, while wide light-red bars mark empty reserved padding stranding `70.4%` of KV memory. That stranded VRAM caps concurrency and traps decoding at the bottom of the roofline. Next, we borrow virtual-memory paging to reclaim it.",
      callout: "Upfront contiguous KV slabs are a software-allocator artifact that wastes over 70% of VRAM and caps batch size.",
      presetPatch: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "intro-4",
      kicker: "Virtual Memory Paging",
      title: "Slashing KV Waste with PagedAttention",
      body: "Slide 3 exposed how contiguous KV slabs strand over `70%` of GPU memory in empty reservations. Operating systems solved this exact problem decades ago with virtual memory: instead of forcing one big contiguous block, slice memory into small fixed pages and map them through a lookup table. **PagedAttention** brings that idea to LLM serving, cutting each request's KV cache into non-contiguous `16`-token physical blocks ($b = 16$) tracked by a lightweight **block table**.\n\nA new page is allocated only when the previous one fills. Now unused space can live only inside each sequence's single final partial block, slashing waste to $\\text{Waste}_{\\text{paged}} = 1 - \\sum_i S_i / \\sum_i (\\lceil S_i / b \\rceil \\cdot b)$. Gut check: even for a `500`-token reply, at most `15` slots go unused (under `3%`).\n\nLook at the left panel now with paging enabled: wide light-red padding collapses into sliver-thin light-green tail fragments, dropping KV waste from `70.4%` down to `1.1%`. That reclaimed VRAM unlocks far larger batches and composes cleanly with grouped-query attention in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and fixed-state SSMs in [Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt). Next, we attack single-user latency when batching alone cannot help.",
      callout: "PagedAttention maps logical KV caches to on-demand 16-token physical blocks, cutting fragmentation below 2%.",
      presetPatch: { view: "paged_spec", usePagedKv: true, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "intro-5",
      kicker: "Speculative Verification",
      title: "Draft-Verify Speedup and Weight Compression",
      body: "Slides 2 through 4 showed how paging and batching maximize cluster throughput, yet one interactive user still waits on sequential HBM weight reads for every word. **Speculative decoding** breaks that latency wall using a clever team-up: a tiny fast **draft model** guesses $K$ tokens ahead (each costing just $\\gamma = 0.10$ of a target step), then the large **target model** verifies all $K$ guesses together in one parallel pass.\n\nWhy does that preserve exact output quality? **Lossless rejection sampling** accepts agreeing prefixes and resamples the first mismatch so the output follows the exact target distribution. Under per-token draft acceptance $\\alpha$, expected accepted tokens per cycle equal $(1 - \\alpha^{K+1})/(1 - \\alpha)$ while wall time scales by $(1 + K\\gamma)$, giving $\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K\\gamma)}$.\n\nDo a quick gut check: at $\\alpha = 0$ every draft fails and you waste draft time ($1/(1 + K\\gamma) < 1$); at $\\alpha = 0.85$ and $K = 5$ on the right purple curve, the orange dot hits `2.77x` lossless speedup. To shrink weight bytes further via quantization and adapters, see [Lab L.10](#lab=peft-lora-qlora-quantization-model-merging). Next, put every serving lever to the test.",
      callout: "Parallel target verification turns one HBM weight read into multiple lossless accepted tokens per step.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.85, specLookaheadK: 5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Climb the Memory-Bandwidth Wall via Batching",
      body: "Right now at `Batch = 1` in `Prefill vs Decode` view, the orange decode marker sits at `1.0 FLOP/B` delivering only `3.4 TF/s` out of the H100's `989 TFLOP/s` peak, under `0.4%` hardware utilization. Every generated token streams the entire `BF16` weight matrix out of `3.35 TB/s` HBM for just one matrix-vector multiply.\n\nA junior engineer sees `0.4%` utilization and claims that serving multiple users simultaneously on the same GPU will simply divide `3.4 TF/s` among them, making total throughput no faster. Falsify that claim on the Roofline plot by finding a decode operating point that lifts attainable throughput past `200 TFLOP/s` without changing the GPU hardware.",
      tryPrompt: "Falsify the fixed-throughput claim in Prefill vs Decode view by reaching a decode operating point above `200 TFLOP/s`.",
      presetPatch: { view: "roofline", batchSize: 1 },
      visibleControls: ["batchSize"],
      visibleLayers: ["roofline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just disproved the claim that concurrency merely splits a fixed 3.4 TF/s budget. Because Batch-1 decoding is bottlenecked by streaming BF16 weight bytes from HBM rather than tensor-core math, grouping B concurrent requests reuses every fetched weight byte across all B tokens. Arithmetic intensity rises linearly to B FLOP/B, driving attainable throughput straight up the 3.35 TB/s bandwidth ramp past 200 TFLOP/s. The honest tradeoff is higher KV-cache VRAM demand as batch size grows.",
      takeaway: "Batching reuses every HBM weight read across concurrent sequences, lifting decode throughput linearly along the bandwidth ramp.",
      goal: {
        prompt: "Reach a decode operating point in Prefill vs Decode view exceeding `200 TFLOP/s`.",
        hint: "If one `BF16` weight byte (`2` bytes per weight) supports `2` FLOPs per token, how does arithmetic intensity $I = (2 B d^2)/(2 d^2)$ respond when one HBM weight load serves $B$ concurrent sequences?",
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
        question: "A hardware upgrade doubles a GPU's peak `BF16` tensor-core throughput from `989 TFLOP/s` to `1,978 TFLOP/s` while keeping HBM bandwidth fixed at `3.35 TB/s`. How does attainable decode throughput change at `Batch = 16` (`16 FLOP/B`)?",
        options: [
          "It doubles from `53.6 TF/s` to `107.2 TF/s` because matrix multiplies run on tensor cores.",
          "It increases by `sqrt(2)` because memory and compute share the workload equally.",
          "It stays unchanged at `53.6 TF/s`, because `16 FLOP/B` sits far left of the ridge point where runtime is capped strictly by $I \\cdot BW_{\\text{HBM}}$.",
          "It drops by half because the higher ridge point slows down HBM transfers."
        ],
        correctIndex: 2,
        hint: "In $\\text{Perf}(I) = \\min(P_{\\text{peak}},\\; I \\cdot BW_{\\text{HBM}})$, which of the two arguments is smaller at $I = 16\\text{ FLOP/B}$?",
        explanation: "At `16 FLOP/B`, the bandwidth ceiling $16 \\times 3.35 = 53.6\\text{ TF/s}$ is far below `989 TFLOP/s`. Doubling $P_{\\text{peak}}$ raises only the flat roof and pushes the ridge point rightward to `590 FLOP/B`, leaving memory-bound `Batch = 16` latency untouched."
      }
    },
    {
      id: "step-2",
      title: "Cross the Ridge Point to Compute-Bound Prefill",
      body: "In Step 1 you climbed up the diagonal bandwidth ramp, yet at `Batch = 64` the orange decode dot still delivers only `214.4 TF/s` (`21.7%` peak) left of the dashed `295 FLOP/B` ridge line, whereas purple prompt prefill sits flush on the flat `989 TFLOP/s` ceiling at `512 FLOP/B`.\n\nA capacity planner notes that `Batch = 64` delivers `214.4 TF/s` and extrapolates that scaling concurrency `6x` higher to `Batch = 384` will deliver `6x` the throughput (`1,286 TF/s`). Test that linear-extrapolation claim on the Roofline chart and reach the green compute-bound regime.",
      tryPrompt: "Test the linear-scaling claim in Prefill vs Decode view by driving decode across the hardware ridge point onto the green compute-bound ceiling.",
      presetPatch: { view: "roofline", batchSize: 64 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Ridge Point",
          title: "Where Memory Bandwidth Meets Peak Tensor FLOPs",
          body: "Step 1 showed performance climbing steeply with batch size, so where does that linear climb stop? Every accelerator has a fixed balance point called the **ridge point** $I^* = P_{\\text{peak}} / BW_{\\text{HBM}}$, dividing peak math speed (`989 TFLOP/s`) by peak memory bandwidth (`3.35 TB/s`) to give roughly `295 FLOP/B` on an H100.\n\nLeft of that dashed vertical cutoff (light orange), tensor cores wait on HBM transfers and speed rises linearly with intensity. Right of $I^*$ (light green), HBM supplies weights faster than math units consume them, so throughput flattens at `989 TFLOP/s`. Production servers blend prompt tokens into decode via **chunked prefill** specifically to operate near $I^*$. Next, test what happens as you cross that boundary.",
          callout: "Crossing the 295 FLOP/B ridge point transitions serving from bandwidth-starved to fully compute-saturated."
        }
      ],
      visibleControls: ["batchSize"],
      visibleLayers: ["roofline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the linear-extrapolation claim past the H100 ridge point. Once arithmetic intensity crosses 295 FLOP/B, HBM delivers BF16 weights faster than tensor cores can multiply them, so performance hits the flat 989 TFLOP/s ceiling rather than climbing to 1,286 TF/s. The honest systems tradeoff is that batching beyond I* yields zero additional throughput while increasing per-step latency (TPOT) linearly for every waiting user.",
      takeaway: "Past the hardware ridge point, serving saturates peak tensor-core FLOPs and extra batching trades latency without adding throughput.",
      goal: {
        prompt: "Transition decode from the orange memory-bound slope onto the green compute-bound ceiling.",
        hint: "At what arithmetic intensity $I^* = P_{\\text{peak}} / BW_{\\text{HBM}}$ does HBM delivery match `989 TFLOP/s`, and what happens to the Roofline curve once batch size crosses $I^*$?",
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
        question: "Once a batched LLM decode step reaches `350 FLOP/B` on an H100 (`ridge point = 295 FLOP/B`), doubling batch size further to `700 FLOP/B` produces what combined effect on total throughput and individual user time-per-output-token (TPOT)?",
        options: [
          "Total throughput doubles while individual user TPOT remains constant.",
          "Total throughput stays capped at `989 TFLOP/s`, while individual user TPOT roughly doubles because tensor cores are already saturated.",
          "Both total throughput and user TPOT remain strictly unchanged because HBM weight-read time is constant.",
          "Total throughput drops by half because arithmetic intensity exceeded `512 FLOP/B`."
        ],
        correctIndex: 1,
        hint: "In the compute-bound region ($B > I^*$), step time scales as $2 B N_{\\text{params}} / P_{\\text{peak}}$; what does doubling $B$ do to step latency versus tokens per second?",
        explanation: "Right of the ridge point, tensor cores already run at `100%` (`989 TFLOP/s`). Doubling $B$ doubles total FLOPs per step and therefore doubles per-step wall time (TPOT), leaving tokens-per-second throughput flat while hurting interactive latency and KV memory."
      }
    },
    {
      id: "step-3",
      title: "Slash KV Waste with PagedAttention",
      body: "Reaching the compute-saturated batches from Step 2 requires fitting dozens of active KV caches inside finite VRAM. Look at the left panel in `Paged KV & SpecDec` view right now: `Req 1` through `Req 8` each lock a contiguous `2048`-token maximum slab upfront, leaving `70.4%` of KV VRAM stranded as light-red empty padding.\n\nA systems engineer claims that heavy KV reservation waste is an unavoidable physical cost of serving variable-length chats whenever final reply length is unknown beforehand. Falsify that claim on screen by finding a KV memory regime that cuts VRAM waste below `5%` without truncating any of the eight active requests.",
      tryPrompt: "Falsify the unavoidable-waste claim in Paged KV & SpecDec view by cutting KV VRAM waste below `5%` while preserving all eight sequences.",
      presetPatch: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Memory Paging",
          title: "Freeing VRAM to Unlock Larger Serving Batches",
          body: "In Steps 1 and 2, larger batches drove decoding up the H100 roofline, yet production servers exhaust VRAM long before reaching `320` concurrent users. Traditional contiguous allocators lose over half of KV memory to two software artifacts: **internal fragmentation** inside over-reserved sequence slabs and **external fragmentation** in free gaps between differently sized buffers.\n\nModel-side methods like grouped-query attention ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)) and SSM states ([Lab L.4](#lab=subquadratic-ssm-mamba-deltanet-ttt)) shrink each token's footprint, while **PagedAttention** attacks allocator waste directly via fixed `16`-token physical blocks mapped through a page table. Next, test whether variable-length replies really require contiguous waste.",
          callout: "Virtual-memory KV paging reclaims over 60% of stranded VRAM, directly unlocking larger serving batches."
        }
      ],
      visibleControls: ["view", "usePagedKv"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just proved that 70.4% KV waste is an allocator artifact, not a physical law of variable-length generation. By decoupling logical token order from contiguous physical RAM through a block table, PagedAttention allocates 16-token physical pages strictly on demand as each reply grows. Unused space is bounded to the final partial page of each sequence, plunging waste from 70.4% to 1.1% and freeing VRAM for larger batches. The honest tradeoff is non-contiguous block-table indirection, requiring custom fused attention kernels.",
      takeaway: "PagedAttention slashes internal KV-cache waste to a single partial block per request, expanding maximum serving concurrency.",
      goal: {
        prompt: "Cut KV-cache VRAM waste below `5%` in Paged KV & SpecDec view without truncating any sequence.",
        hint: "If logical KV tokens no longer need one pre-reserved contiguous physical slab, how does on-demand `16`-token block allocation bound the unused tail space per request?",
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
        question: "Why do production PagedAttention engines choose a moderate block size such as $b = 16$ or $b = 32$ tokens rather than setting $b = 1$ token per block to drive internal tail waste to exact zero?",
        options: [
          "At $b = 1$, every token requires its own page-table lookup and breaks coalesced warp-wide HBM memory reads, destroying attention kernel bandwidth.",
          "Block size $b = 1$ causes internal fragmentation to rise above `70%`.",
          "Attention scores cannot be normalized by softmax unless tokens are grouped in multiples of `16`.",
          "Setting $b = 1$ disables batching across concurrent requests."
        ],
        correctIndex: 0,
        hint: "What hardware cost do tiny non-contiguous `1`-token memory fetches pay on GPU warps and page tables compared to `16`-token contiguous blocks?",
        explanation: "While $b = 1$ eliminates tail padding, scattering individual tokens destroys coalesced GPU memory transactions and bloats block-table lookups. Choosing $b = 16$ or $32$ matches GPU warp access width while keeping expected tail waste $(b-1)/(2\\bar{S})$ below `2%` to `4%`."
      }
    },
    {
      id: "step-4",
      title: "Maximize Speculative Decoding Speedup",
      body: "Paged memory expands cluster batch throughput, yet a latency-sensitive single user still waits on sequential HBM weight reads unless each target pass validates multiple tokens at once. Look at the purple speedup curve on the right panel across lookahead horizons $K = 1 \\dots 10$: at weak draft agreement (`0.40`) and `K = 3`, expected accepted tokens sit at `1.62` and net speedup is only `1.25x`.\n\nAn engineer claims that because target verification checks all $K$ drafted tokens in one parallel pass, simply maximizing lookahead $K$ always maximizes speedup regardless of draft quality. Test that claim on the live curve and reach a lossless decode regime exceeding `2.2x` speedup.",
      tryPrompt: "Falsify the unconditional max-K claim in Paged KV & SpecDec view and reach a lossless speculative decoding regime above `2.2x` speedup.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.4, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Draft & Verify",
          title: "Trading Draft Accuracy Against Lookahead Length",
          body: "Step 3 freed KV memory for larger batches, yet batching raises cluster throughput rather than single-user latency. **Speculative decoding** accelerates one stream by letting a fast draft model propose $K$ tokens sequentially, each costing $\\gamma = 0.10$ of a target step, before the large target verifies all $K$ guesses in one parallel forward pass.\n\nLossless rejection sampling preserves the exact target probability distribution. Each cycle emits $(1 - \\alpha^{K+1}) / (1 - \\alpha)$ expected tokens at wall-time cost $(1 + K\\gamma)$, yielding $\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K\\gamma)}$. Next, test whether longer lookahead $K$ always wins.",
          callout: "Optimal speculative speedup balances saturating accepted streak length against linear draft-step overhead."
        }
      ],
      visibleControls: ["acceptAlpha", "specLookaheadK"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just disproved the 'always maximize K' intuition and optimized the lossless draft-verify frontier. Because accepted streak length is bounded above by the geometric limit 1 / (1 - alpha) while draft wall time grows linearly as (1 + K gamma), pushing K too high at low alpha wastes time drafting rejected tail tokens and bends the purple curve downward. Strong draft alignment paired with lookahead near the curve's crest clears 2.2x lossless speedup. The honest tradeoff is that speculative leverage fades at large batch sizes near the ridge point when target verification stops being memory-bound.",
      takeaway: "High draft acceptance paired with a lookahead tuned near the geometric-vs-overhead crest unlocks multi-fold lossless speedups.",
      goal: {
        prompt: "Achieve at least a `2.2x` lossless decode speedup in Paged KV & SpecDec view.",
        hint: "In $\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K\\gamma)}$, why does the numerator saturate at $1/(1-\\alpha)$ while the denominator grows linearly with $K$, and what combination of $\\alpha$ and $K$ lifts the crest past `2.2x`?",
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
        question: "A draft model has acceptance $\\alpha = 0.50$ and relative step cost $\\gamma = 0.10$. If you raise lookahead $K$ from `3` to `10`, how does net speculative speedup change?",
        options: [
          "Speedup rises linearly from `1.44x` to `4.80x` because target verification runs in parallel.",
          "Speedup stays constant at `2.00x` because `1/(1 - 0.50) = 2`.",
          "Speedup increases slightly because rejection sampling gains extra bonus tokens at high $K$.",
          "Speedup drops from `1.44x` down to `1.00x`, because expected accepted tokens saturate near `2.0` while draft overhead $(1 + K\\gamma)$ climbs from `1.3` to `2.0`."
        ],
        correctIndex: 3,
        hint: "Evaluate $(1 - 0.5^{K+1}) / [(1 - 0.5)(1 + 0.1 K)]$ at $K = 3$ versus $K = 10$: how fast does the numerator grow relative to the denominator?",
        explanation: "At $\\alpha = 0.50$, expected accepted tokens are $1.875$ at $K = 3$ (`1.875 / 1.3 = 1.44x`) and cap out at $1.999$ at $K = 10$ (`1.999 / 2.0 = 1.00x`). Drafting 7 extra tail tokens adds `0.7` target-step equivalents of wasted work for barely `0.12` extra accepted tokens."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Weight Quantization and the Roofline Slope",
      kicker: "Roofline",
      question: "A `70B` model serves a single user (`Batch = 1`) on an H100 (`989 TFLOP/s`, `3.35 TB/s`). Compressing weights from `BF16` (`2` bytes/weight) to `INT4` (`0.5` bytes/weight) while keeping `BF16` tensor-core arithmetic cuts single-user token latency by roughly `4x`. Why?",
      options: [
        "INT4 weights raise peak H100 FLOPs by `4x` above the compute roof.",
        "Quartering weight bytes per parameter multiplies batch-1 arithmetic intensity $I = 2B / b_w$ from `1` to `4 FLOP/B`, lifting memory-bound throughput `4x` along the `3.35 TB/s` HBM ramp.",
        "INT4 quantization eliminates the KV cache completely during autoregressive decode.",
        "Compressing weights forces single-user decoding to jump immediately past the `295 FLOP/B` ridge point."
      ],
      correctIndex: 1,
      hint: "In $I(B, b_w) = 2B / b_w$, what happens to HBM transfer time per token when weight byte width $b_w$ shrinks from `2` to `0.5` bytes while $I < I^*$?",
      explanation: "Because batch-1 decoding is strictly HBM-bandwidth bound (`1 FLOP/B << 295 FLOP/B`), cutting weight traffic by `4x` cuts weight-streaming time by `4x` and multiplies attainable performance along the Roofline slope."
    },
    {
      id: "quiz-2",
      title: "PagedAttention Tail Waste Scaling",
      kicker: "KV Memory",
      question: "A PagedAttention engine uses block size $b = 16$ tokens. Suppose a server switches from short `64`-token replies to long `1,024`-token replies while keeping $b = 16$ fixed. How does expected percentage KV waste $\\approx (b - 1) / (2 \\bar{S})$ behave?",
      options: [
        "Expected percentage waste shrinks `16x` (from roughly `11.7%` down to `0.7%`) because at most `15` tail slots are wasted regardless of how long the sequence grows.",
        "Expected percentage waste grows `16x` because longer sequences allocate `16x` more physical blocks.",
        "Expected percentage waste stays constant at `50%` because every block is half full on average.",
        "Expected percentage waste jumps to `70.4%`, matching contiguous slab reservation."
      ],
      correctIndex: 0,
      hint: "In PagedAttention, how many blocks per sequence can ever be partially empty, and what happens to that fixed tail divided by mean sequence length $\\bar{S}$?",
      explanation: "Every allocated page except the final one is `100%` full, so average unused space per sequence stays bounded at $(b - 1)/2 = 7.5$ tokens. As mean sequence length $\\bar{S}$ grows `16x`, fractional waste shrinks by the same factor `16x`."
    },
    {
      id: "quiz-3",
      title: "Why Speculative Decoding Stalls at Large Batch Sizes",
      kicker: "Speculation",
      question: "A serving team gets a `2.8x` lossless speedup from speculative decoding (`alpha = 0.85`, `K = 5`) at `Batch = 1`, yet sees the speedup shrink sharply when they enable it at `Batch = 64` on the same H100. What hardware mechanism explains this?",
      options: [
        "Rejection sampling stops preserving the target distribution when batch size exceeds `32`.",
        "Draft acceptance probability $\\alpha$ drops to zero when requests are batched together.",
        "PagedAttention disables parallel target verification whenever `Batch > 16`.",
        "Verifying $B(K+1) = 384$ tokens pushes the target forward pass right of the `295 FLOP/B` ridge point into the compute-bound regime, so parallel verification is no longer free."
      ],
      correctIndex: 3,
      hint: "Compute the target verification arithmetic intensity $B(K + 1)$ at `Batch = 1` versus `Batch = 64` and compare both to the H100's `295 FLOP/B` ridge point?",
      explanation: "Speculative decoding exploits idle compute headroom left of the ridge point where verifying $K+1$ tokens takes nearly the same wall time as `1` token. At `Batch = 64` and `K = 5`, $B(K+1) = 384 > 295\\text{ FLOP/B}$ saturates tensor cores, so verification latency scales linearly with $K+1$ and erases the speedup."
    },
    {
      id: "quiz-4",
      title: "Lossless Rejection Sampling Invariance",
      kicker: "Speculation",
      question: "In speculative decoding, if the draft distribution $q(x)$ assigns higher probability to a token than the target $p(x)$ (`q(x) > p(x)`), the verifier accepts with probability $p(x)/q(x)$ and otherwise resamples from $p'(x) = \\text{norm}(\\max(0, p(x) - q(x)))$. Why is the final emitted token guaranteed to follow exact $p(x)$?",
      options: [
        "Because the target model overrides every drafted token whenever $q(x) \\neq p(x)$.",
        "Because the draft model is fine-tuned online until $KL(p \\parallel q) = 0$ before emitting any token.",
        "Because total probability for each token sums acceptance $q(x)\\min(1, p(x)/q(x)) = \\min(p(x), q(x))$ plus residual resampling $\\max(0, p(x) - q(x))$, which equals $p(x)$ identically.",
        "Because rejection sampling averages $p(x)$ and $q(x)$ with equal `0.5` weight."
      ],
      correctIndex: 2,
      hint: "Add the identity $\\min(p(x), q(x)) + \\max(0, p(x) - q(x))$ for both cases $p(x) \\le q(x)$ and $p(x) > q(x)$?",
      explanation: "When $q(x) > p(x)$, acceptance contributes $q(x)(p(x)/q(x)) = p(x)$ and residual resampling adds `0`. When $q(x) \\le p(x)$, acceptance contributes $q(x)$ and residual resampling supplies the exact missing mass $p(x) - q(x)$, recovering $p(x)$ identically for every token."
    },
    {
      id: "quiz-5",
      title: "Connecting PagedAttention to the Roofline Ridge",
      kicker: "Systems",
      question: "An H100 serving cluster runs at `Batch = 32` under contiguous KV allocation (`70%` VRAM waste) and hits out-of-memory errors if more users join. Switching to PagedAttention (`1%` waste) frees enough VRAM to raise decode concurrency `3x` to `Batch = 96`. How does GPU tensor-core utilization respond?",
      options: [
        "Tensor-core utilization stays unchanged because PagedAttention only alters RAM allocation, not math kernels.",
        "Tensor-core utilization roughly triples (from `10.8%` to `32.5%`), because tripling batch size lifts arithmetic intensity `3x` up the memory-bandwidth slope of the Roofline.",
        "Tensor-core utilization drops by `3x` due to block-table lookup overhead.",
        "Tensor-core utilization jumps straight to `100%` because `Batch = 96` exceeds the `295 FLOP/B` ridge point."
      ],
      correctIndex: 1,
      hint: "Since both `Batch = 32` and `Batch = 96` lie left of the `295 FLOP/B` ridge point, how does tripling $B$ change $\\text{Perf}(I) = I \\cdot BW_{\\text{HBM}}$?",
      explanation: "Reclaiming stranded KV VRAM lets the scheduler triple active batch size from `32` to `96`. Because both points sit on the linear memory-bandwidth ramp left of `295 FLOP/B`, tripling weight reuse triples arithmetic intensity and attainable TFLOP/s."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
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
