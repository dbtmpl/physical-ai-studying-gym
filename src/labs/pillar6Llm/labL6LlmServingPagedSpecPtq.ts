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
  view: "paged_spec" | "ptq_lora";
  batchSize: number;
  blockSize: number;
  usePagedKv: boolean;
  acceptAlpha: number;
  specLookaheadK: number;
  draftCostRatio: number;
  quantBits: 4 | 8;
  useAwqScale: boolean;
  loraRank: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "paged_spec",
  batchSize: 16,
  blockSize: 16,
  usePagedKv: true,
  acceptAlpha: 0.75,
  specLookaheadK: 4,
  draftCostRatio: 0.1,
  quantBits: 4,
  useAwqScale: false,
  loraRank: 16
};

function toSimParams(params: LabParams): LabL6Sim {
  const viewRaw = String(params.view ?? "paged_spec");
  const view: "paged_spec" | "ptq_lora" = viewRaw === "ptq_lora" ? "ptq_lora" : "paged_spec";
  const batchSize = clamp(Math.round(Number(params.batchSize ?? 16)), 1, 64);
  const blockSizeRaw = Number(params.blockSize ?? 16);
  const blockSize: 16 | 32 | 64 | 128 = [16, 32, 64, 128].includes(blockSizeRaw) ? (blockSizeRaw as any) : 16;
  const usePagedKv = Boolean(params.usePagedKv ?? true);
  const acceptAlpha = clamp(Number(params.acceptAlpha ?? 0.75), 0.3, 0.95);
  const specLookaheadK = clamp(Math.round(Number(params.specLookaheadK ?? 4)), 1, 10);
  const draftCostRatio = clamp(Number(params.draftCostRatio ?? 0.1), 0.05, 0.3);
  const quantBitsRaw = Number(params.quantBits ?? 4);
  const quantBits: 4 | 8 = quantBitsRaw === 8 ? 8 : 4;
  const useAwqScale = Boolean(params.useAwqScale ?? false);
  const loraRank = clamp(Math.round(Number(params.loraRank ?? 16)), 4, 64);

  const lastParamsKey = `${view}|${batchSize}|${blockSize}|${usePagedKv}|${acceptAlpha.toFixed(2)}|${specLookaheadK}|${quantBits}|${useAwqScale}|${loraRank}`;
  return {
    view,
    batchSize,
    blockSize,
    usePagedKv,
    acceptAlpha,
    specLookaheadK,
    draftCostRatio,
    quantBits,
    useAwqScale,
    loraRank,
    lastParamsKey
  };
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
        { key: "paged_spec", label: "Paged & Spec" },
        { key: "ptq_lora", label: "PTQ & LoRA" }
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
    p.view === "paged_spec"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Paged KV Enabled: ${p.usePagedKv ? "True" : "False"}`),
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
              p.usePagedKv ? "Disable Paged KV (Contiguous Fragmentation)" : "Enable Paged KV Blocks"
            )
          ),
          React.createElement(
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
          ),
          React.createElement(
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
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            [
              { key: 4, label: "INT4 Quant" },
              { key: 8, label: "INT8 Quant" }
            ].map((v) =>
              React.createElement(
                "button",
                {
                  key: v.key,
                  onClick: () => setParam("quantBits", v.key),
                  style: {
                    flex: 1,
                    padding: "6px",
                    borderRadius: "6px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: p.quantBits === v.key ? PALETTE.purple : PALETTE.soft,
                    color: p.quantBits === v.key ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                v.label
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `AWQ Salient Scale: ${p.useAwqScale ? "Active" : "Disabled"}`),
            React.createElement(
              "button",
              {
                onClick: () => setParam("useAwqScale", !p.useAwqScale),
                style: {
                  width: "100%",
                  padding: "6px",
                  borderRadius: "6px",
                  background: p.useAwqScale ? PALETTE.green : PALETTE.orange,
                  color: "#ffffff",
                  border: "none",
                  fontWeight: 600,
                  cursor: "pointer"
                }
              },
              p.useAwqScale ? "Disable AWQ (Naive PTQ Error)" : "Enable AWQ Salient Scaling"
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `LoRA Rank r: ${p.loraRank}`),
            React.createElement("input", {
              type: "range",
              min: 4,
              max: 64,
              step: 4,
              value: p.loraRank,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("loraRank", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labL6LlmServingPagedSpecPtq: LabDefinition<LabL6Sim> = {
  slug: "llm-serving-paged-kv-speculative-peft-ptq",
  code: "L.6",
  pillarId: "pillar6_llm",
  title: "LLM Serving: Paged KV-Cache, Speculative Decoding, Quantization & LoRA",
  shortTitle: "Serving, SpecDec & AWQ",
  subtitle: "Optimize throughput, memory fragmentation, acceptance rates, and quantization resilience across large language model serving stacks.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "paged-serving",
  controlsSummary: "Toggle paged KV-cache, configure speculative lookahead alpha and K, switch PTQ quantization bits, enable AWQ scaling, and tune LoRA rank.",
  landmarkPapers: ["kwon2023vllm", "leviathan2023speculative", "hu2022lora"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL6Sim => toSimParams(params),
  resetSim: (sim: LabL6Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "contig-fragmented",
      label: "Contig Fragmented",
      description: "Contiguous pre-allocated KV-cache suffering from severe internal and external memory fragmentation.",
      params: { view: "paged_spec", usePagedKv: false, batchSize: 16, acceptAlpha: 0.5, specLookaheadK: 3 }
    },
    {
      id: "paged-spec-fast",
      label: "Paged Spec Fast",
      description: "High-throughput paged memory blocks combined with high-acceptance speculative decoding.",
      params: { view: "paged_spec", usePagedKv: true, batchSize: 16, acceptAlpha: 0.85, specLookaheadK: 5 }
    },
    {
      id: "int4-naive-error",
      label: "INT4 Naive Error",
      description: "Naive uniform INT4 quantization without outlier protection, causing severe quantization MSE.",
      params: { view: "ptq_lora", quantBits: 4, useAwqScale: false, loraRank: 64 }
    },
    {
      id: "int4-awq-lora",
      label: "INT4 AWQ LoRA",
      description: "AWQ activation-aware scaling protecting salient weights combined with low-rank PEFT adaptation.",
      params: { view: "ptq_lora", quantBits: 4, useAwqScale: true, loraRank: 16 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Serving View",
      options: [
        { label: "Paged KV & SpecDec", value: "paged_spec" },
        { label: "PTQ & LoRA", value: "ptq_lora" }
      ]
    },
    {
      kind: "toggle",
      key: "usePagedKv",
      label: "Paged KV-Cache",
      visibleWhen: (p: LabParams) => String(p.view ?? "paged_spec") === "paged_spec"
    },
    {
      kind: "slider",
      key: "acceptAlpha",
      label: "Acceptance Alpha",
      min: 0.3,
      max: 0.95,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "paged_spec") === "paged_spec"
    },
    {
      kind: "slider",
      key: "specLookaheadK",
      label: "Lookahead K",
      min: 1,
      max: 10,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "paged_spec") === "paged_spec"
    },
    {
      kind: "segment",
      key: "quantBits",
      label: "Quant Bits",
      options: [
        { label: "INT4", value: "4" },
        { label: "INT8", value: "8" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "ptq_lora") === "ptq_lora"
    },
    {
      kind: "toggle",
      key: "useAwqScale",
      label: "AWQ Salient Scaling",
      visibleWhen: (p: LabParams) => String(p.view ?? "ptq_lora") === "ptq_lora"
    },
    {
      kind: "slider",
      key: "loraRank",
      label: "LoRA Rank r",
      min: 4,
      max: 64,
      step: 4,
      visibleWhen: (p: LabParams) => String(p.view ?? "ptq_lora") === "ptq_lora"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Roofline Bottleneck",
      title: "Memory-Bound Autoregressive Decode",
      body: "During autoregressive LLM decoding, every token generation requires loading all model weights from HBM into SRAM. Because batch arithmetic intensity is low, serving throughput is strictly memory-bandwidth bound rather than compute bound.",
      callout: "Decode latency is dominated by HBM weight transfer bandwidth.",
      presetPatch: { view: "paged_spec", usePagedKv: false }
    },
    {
      id: "intro-2",
      kicker: "KV Fragmentation",
      title: "Contiguous Allocation vs PagedAttention",
      body: "Pre-allocating contiguous memory for maximum sequence length causes massive internal fragmentation and external waste exceeding 70%. PagedAttention divides KV cache into fixed-size physical blocks inspired by virtual memory operating systems.",
      callout: "Paged KV-cache slashes memory waste below 10% and enables higher batch sizes.",
      presetPatch: { view: "paged_spec", usePagedKv: true }
    },
    {
      id: "intro-3",
      kicker: "Speculative Acceleration",
      title: "Draft-Verify Rejection Sampling",
      body: "Speculative decoding pairs a tiny fast draft model with the target verifier model. Generating $K$ speculative tokens and verifying them in a single parallel forward pass yields significant speedups governed by acceptance probability alpha.",
      callout: "Higher acceptance alpha multiplies token generation throughput.",
      presetPatch: { view: "paged_spec", acceptAlpha: 0.85, specLookaheadK: 5 }
    },
    {
      id: "intro-4",
      kicker: "Quantization Resilience",
      title: "Outlier Channels & AWQ Salient Scaling",
      body: "Naive INT4 post-training quantization destroys accuracy because a small fraction of salient channels contain massive outlier activations. Activation-Aware Weight Quantization (AWQ) protects salient weights by scaling them prior to rounding.",
      callout: "AWQ salient scaling protects critical channels and minimizes quantization MSE.",
      presetPatch: { view: "ptq_lora", quantBits: 4, useAwqScale: true }
    },
    {
      id: "intro-5",
      kicker: "Parameter-Efficient Adaptation",
      title: "Low-Rank Adaptation (LoRA)",
      body: "Fine-tuning massive models is prohibitively expensive. LoRA freezes original weights and injects trainable rank decomposition matrices $\\Delta W = BA$, reducing parameter footprint below 1% while matching full fine-tuning performance.",
      callout: "Low-rank adapters preserve base model weights while enabling efficient task adaptation.",
      presetPatch: { view: "ptq_lora", loraRank: 16 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Slash KV Waste with PagedAttention",
      body: "In the left panel, eight concurrent request allocation bars show active tokens (blue) versus wasted padding (light-red). With contiguous KV allocation disabled (`usePagedKv: false`), waste exceeds 70%. Toggle Paged KV-Cache on to eliminate internal fragmentation and drop waste below 10%.",
      tryPrompt: "Enable Paged KV-Cache to slash memory waste below 10%.",
      presetPatch: { view: "paged_spec", usePagedKv: false },
      visibleControls: ["usePagedKv"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Contiguous pre-allocation forces systems to reserve maximum possible sequence lengths, whereas paged memory allocates physical blocks on demand.",
      takeaway: "Paged KV-cache eliminates internal fragmentation and increases serving concurrency.",
      goal: {
        prompt: "Enable Paged KV-Cache in Paged & Spec view.",
        check: (sim: LabL6Sim) => sim.view === "paged_spec" && sim.usePagedKv,
        progressText: (sim: LabL6Sim) => `usePagedKv = ${sim.usePagedKv ? "true" : "false"} (target true)`
      },
      formalization: {
        label: "PagedAttention Memory Efficiency",
        formula: "\\text{WastePct} = 1 - \\frac{\\sum \\text{SeqLen}}{\\text{AllocatedBlocks} \\times \\text{BlockSize}}",
        citations: ["kwon2023vllm"]
      },
      microCheck: {
        question: "What is the primary source of memory waste in traditional contiguous LLM KV-caches?",
        options: [
          "Network transmission packet loss",
          "Internal fragmentation from pre-allocating maximum sequence lengths",
          "Excessive float64 precision overhead",
          "GPU driver memory leaks"
        ],
        correctIndex: 1,
        explanation: "Contiguous KV-caches must reserve space for maximum potential sequence length per request, leading to massive unused padding."
      }
    },
    {
      id: "step-2",
      title: "Maximize Speculative Speedup",
      body: "The right panel plots the speculative decoding speedup curve across lookahead steps $K = 1 \\dots 10$. Raise Acceptance Alpha from $0.4$ to $0.8$ or higher and adjust lookahead $K$ to achieve a speedup exceeding 2.2x over baseline autoregressive decoding.",
      tryPrompt: "Raise Acceptance Alpha to 0.8 or higher to achieve specSpeedup >= 2.2.",
      presetPatch: { view: "paged_spec", usePagedKv: true, acceptAlpha: 0.4, specLookaheadK: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Verification",
          title: "The Tradeoff in Speculative Lookahead",
          body: "Longer lookahead $K$ offers higher theoretical speedups if draft tokens are accurate, but low acceptance alpha causes frequent verification rejections and wasted compute.",
          callout: "Match lookahead $K$ with draft acceptance probability alpha."
        }
      ],
      visibleControls: ["acceptAlpha", "specLookaheadK"],
      visibleLayers: ["paged_spec"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Speculative speedup is governed by the expected accepted tokens per verification step divided by verification overhead cost.",
      takeaway: "High acceptance probability turns speculative lookahead into massive serving speedups.",
      goal: {
        prompt: "Raise Acceptance Alpha to 0.8 or higher so specSpeedup >= 2.2.",
        check: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio,
            quantBits: sim.quantBits,
            useAwqScale: sim.useAwqScale,
            loraRank: sim.loraRank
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
            draftCostRatio: sim.draftCostRatio,
            quantBits: sim.quantBits,
            useAwqScale: sim.useAwqScale,
            loraRank: sim.loraRank
          });
          return `specSpeedup = ${res.specSpeedup.toFixed(2)}x (target >= 2.2x)`;
        }
      },
      formalization: {
        label: "Speculative Decoding Speedup",
        formula: "\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K \\gamma)}",
        citations: ["leviathan2023speculative"]
      },
      microCheck: {
        question: "Why does speculative decoding accelerate autoregressive generation?",
        options: [
          "It compresses model weights into INT2 format",
          "Verification of $K$ draft tokens in parallel costs roughly the same as a single target decode step",
          "It eliminates memory bandwidth bottlenecks entirely",
          "Draft models require zero GPU memory"
        ],
        correctIndex: 1,
        explanation: "Evaluating multiple draft tokens in a single parallel verification forward pass amortizes memory-bound latency across accepted tokens."
      }
    },
    {
      id: "step-3",
      title: "Protect Salient Weights with AWQ",
      body: "Switch to the PTQ & LoRA view. Naive INT4 quantization (`quantBits: 4`, `useAwqScale: false`) yields high quantization error due to outlier activation channels. Toggle AWQ Salient Scaling on to protect critical weights and drop quantization MSE significantly below naive levels.",
      tryPrompt: "Enable AWQ Salient Scaling so activeQuantMse < naiveQuantMse.",
      presetPatch: { view: "ptq_lora", quantBits: 4, useAwqScale: false, loraRank: 32 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Quantization",
          title: "Outlier Channels in LLMs",
          body: "Unlike smaller CNNs, large language models exhibit extreme feature magnitude outliers across 1% of channels. AWQ scales salient weights prior to quantization without retraining.",
          callout: "AWQ salient scaling protects 1% outlier channels from severe rounding error."
        }
      ],
      visibleControls: ["quantBits", "useAwqScale"],
      visibleLayers: ["ptq_lora"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Protecting salient weight channels preserves activation flow and prevents catastrophic perplexity spikes in 4-bit quantization.",
      takeaway: "Activation-aware quantization bridges the gap between low bitwidths and model accuracy.",
      goal: {
        prompt: "Enable AWQ Salient Scaling in PTQ & LoRA view.",
        check: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio,
            quantBits: sim.quantBits,
            useAwqScale: sim.useAwqScale,
            loraRank: sim.loraRank
          });
          return sim.view === "ptq_lora" && sim.useAwqScale && res.activeQuantMse < res.naiveQuantMse;
        },
        progressText: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio,
            quantBits: sim.quantBits,
            useAwqScale: sim.useAwqScale,
            loraRank: sim.loraRank
          });
          return `activeMSE = ${res.activeQuantMse.toFixed(3)} vs naive = ${res.naiveQuantMse.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Activation-Aware Weight Quantization",
        formula: "W' = \\text{Quant}(W s^{-1}) \\times s, \\quad s = X^\\alpha",
        citations: ["lin2023awq"]
      },
      microCheck: {
        question: "What causes severe accuracy drops in naive INT4 post-training quantization of LLMs?",
        options: [
          "GPU memory capacity overflows",
          "Extreme magnitude outlier channels across 1% of feature dimensions",
          "Incompatible flash attention kernels",
          "Zero learning rate during training"
        ],
        correctIndex: 1,
        explanation: "Outlier activation channels dominate certain weight columns; rounding them without protection introduces massive quantization error."
      }
    },
    {
      id: "step-4",
      title: "Parameter-Efficient LoRA Adaptation",
      body: "Inspect the right panel showing trainable parameter percentage (`loraParamPct`). Lower the LoRA rank slider from `64` down to `16` or lower to reduce trainable parameters below 1.0% of base model size while preserving adaptation capacity.",
      tryPrompt: "Lower LoRA rank to 16 or below so loraParamPct < 1.0.",
      presetPatch: { view: "ptq_lora", quantBits: 4, useAwqScale: true, loraRank: 64 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "PEFT",
          title: "Low-Rank Adaptation Efficiency",
          body: "Full fine-tuning requires updating all weight matrices. LoRA decomposes weight updates into low-rank matrices $A$ and $B$, slashing VRAM and storage requirements.",
          callout: "LoRA rank $r \\ll d$ reduces trainable parameters by over 99%."
        }
      ],
      visibleControls: ["loraRank"],
      visibleLayers: ["ptq_lora"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Intrinsic rank of neural adaptation is remarkably low, allowing small rank $r$ matrices to capture task-specific shifts effectively.",
      takeaway: "LoRA enables efficient multi-task serving with minimal parameter overhead.",
      goal: {
        prompt: "Lower LoRA rank to 16 or below so loraParamPct < 1.0.",
        check: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio,
            quantBits: sim.quantBits,
            useAwqScale: sim.useAwqScale,
            loraRank: sim.loraRank
          });
          return sim.view === "ptq_lora" && res.loraParamPct < 1.0;
        },
        progressText: (sim: LabL6Sim) => {
          const res = computeLlmServingPagedSpecPtq({
            batchSize: sim.batchSize,
            blockSize: sim.blockSize,
            usePagedKv: sim.usePagedKv,
            acceptAlpha: sim.acceptAlpha,
            specLookaheadK: sim.specLookaheadK,
            draftCostRatio: sim.draftCostRatio,
            quantBits: sim.quantBits,
            useAwqScale: sim.useAwqScale,
            loraRank: sim.loraRank
          });
          return `loraParamPct = ${res.loraParamPct.toFixed(2)}% (target < 1.0%)`;
        }
      },
      formalization: {
        label: "LoRA Decomposition",
        formula: "h = W_0 x + \\Delta W x = W_0 x + \\frac{\\alpha}{r} B A x",
        citations: ["hu2022lora"]
      },
      microCheck: {
        question: "What is the primary benefit of Low-Rank Adaptation (LoRA) during fine-tuning?",
        options: [
          "It eliminates the need for gradient descent",
          "It reduces trainable parameter count and VRAM overhead by over 99%",
          "It increases base model parameter count",
          "It speeds up pretraining from scratch"
        ],
        correctIndex: 1,
        explanation: "Freezing base weights and training low-rank matrices $A$ and $B$ cuts gradient memory and checkpoint storage dramatically."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "KV-Cache Memory Bottleneck",
      kicker: "Serving",
      question: "Why is autoregressive LLM decoding memory-bandwidth bound rather than compute bound?",
      options: [
        "GPUs have insufficient floating-point units",
        "Every generated token requires loading all model weights from HBM into SRAM for a very small batch arithmetic intensity",
        "KV caches are stored on CPU RAM",
        "Activation functions require exponential compute time"
      ],
      correctIndex: 1,
      hint: "Compare arithmetic intensity during prefill versus decode.",
      explanation: "Decoding processes one token at a time, resulting in low arithmetic intensity where memory transfer speed dictates throughput."
    },
    {
      id: "quiz-2",
      title: "PagedAttention Mechanism",
      kicker: "Architecture",
      question: "How does PagedAttention eliminate memory fragmentation in LLM serving?",
      options: [
        "By dividing KV caches into fixed-size physical blocks allocated on demand, similar to virtual memory paging",
        "By compressing all KV caches into INT2 format",
        "By restricting maximum sequence length to 32 tokens",
        "By writing KV caches directly to SSD storage"
      ],
      correctIndex: 0,
      hint: "Think about operating system virtual memory paging.",
      explanation: "PagedAttention maps non-contiguous logical blocks to physical blocks on demand, eliminating internal and external fragmentation."
    },
    {
      id: "quiz-3",
      title: "Speculative Decoding Speedup",
      kicker: "Inference",
      question: "What governs the speedup of speculative decoding using a draft model and a target verifier?",
      options: [
        "The number of GPUs assigned to drafting",
        "The draft model size relative to target model size",
        "The precision of the tokenizer vocabulary",
        "The draft token acceptance probability alpha and verification batch efficiency"
      ],
      correctIndex: 3,
      hint: "Look at the accepted tokens per step ratio.",
      explanation: "Speedup is determined by how many draft tokens are accepted per step relative to verification overhead."
    },
    {
      id: "quiz-4",
      title: "AWQ Outlier Protection",
      kicker: "Quantization",
      question: "Why does Activation-Aware Weight Quantization (AWQ) protect salient weights without full retraining?",
      options: [
        "It keeps 1% of salient weights in FP16 while quantizing the rest to INT4",
        "It discards outlier channels entirely",
        "It scales salient weights based on activation magnitude before rounding, reducing quantization error on important channels",
        "It uses higher-order polynomial rounding"
      ],
      correctIndex: 2,
      hint: "Check the scaling factor derived from activation magnitudes.",
      explanation: "AWQ identifies salient channels via activation magnitudes and scales weights to minimize rounding error on critical features."
    },
    {
      id: "quiz-5",
      title: "LoRA Parameter Efficiency",
      kicker: "PEFT",
      question: "How does LoRA parameterize weight updates during adaptation?",
      options: [
        "By pruning 90% of base model weights",
        "By decomposing weight updates into the product of two low-rank matrices Delta W = B A",
        "By adding diagonal scaling vectors",
        "By quantizing weights to binary values"
      ],
      correctIndex: 1,
      hint: "Think about matrix rank decomposition.",
      explanation: "LoRA represents weight updates as $\\Delta W = BA$ where rank $r \\ll d$, ensuring minimal trainable parameters."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "vLLM & PagedAttention: Memory Management for LLMs",
      category: "systems",
      markdown: "Kwon et al. (2023) introduced PagedAttention, applying virtual memory paging principles to KV-cache management to eliminate fragmentation and share memory across concurrent requests.",
      formula: "\\text{Memory Waste} < 4\\%",
      citations: ["kwon2023vllm"]
    },
    {
      id: "dd-2",
      title: "Fast Inference from Transformers via Speculative Decoding",
      category: "architecture",
      markdown: "Leviathan et al. (2023) and Chen et al. (2023) formalized speculative decoding, leveraging fast draft models to propose token sequences verified in parallel by large target models.",
      formula: "\\text{Speedup} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(1 + K \\gamma)}",
      citations: ["leviathan2023speculative"]
    },
    {
      id: "dd-3",
      title: "AWQ: Activation-Aware Weight Quantization for LLMs",
      category: "theory",
      markdown: "Lin et al. (2023) demonstrated that protecting only 1% of salient weight channels based on activation magnitudes prevents catastrophic quantization loss in 4-bit LLMs.",
      formula: "W' = \\text{Quant}(W s^{-1}) s",
      citations: ["lin2023awq"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL6Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 12,
        radius: 10,
        label: state.sim.view === "paged_spec" ? `alpha: ${state.sim.acceptAlpha.toFixed(2)}` : `rank: ${state.sim.loraRank}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL6Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "paged_spec") {
        sim.acceptAlpha = clamp(sim.acceptAlpha + pointer.dx * 0.002, 0.3, 0.95);
      } else {
        sim.loraRank = clamp(Math.round(sim.loraRank + pointer.dx * 0.1), 4, 64);
      }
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
      draftCostRatio: sim.draftCostRatio,
      quantBits: sim.quantBits,
      useAwqScale: sim.useAwqScale,
      loraRank: sim.loraRank
    });

    if (sim.view === "paged_spec") {
      const waste = sim.usePagedKv ? res.pagedWastePct : res.contiguousWastePct;
      return [
        { label: "Paged KV", value: sim.usePagedKv ? "On" : "Off", tone: sim.usePagedKv ? "green" : "red" },
        { label: "KV Waste", value: `${waste.toFixed(1)}%`, tone: waste < 15 ? "green" : "orange" },
        { label: "Spec Alpha", value: sim.acceptAlpha.toFixed(2), tone: "blue" },
        { label: "Spec Speedup", value: `${res.specSpeedup.toFixed(2)}x`, tone: "purple" }
      ];
    } else {
      return [
        { label: "Quant Bits", value: `INT${sim.quantBits}`, tone: "purple" },
        { label: "AWQ Scale", value: sim.useAwqScale ? "On" : "Off", tone: sim.useAwqScale ? "green" : "amber" },
        { label: "Active MSE", value: res.activeQuantMse.toFixed(4), tone: "blue" },
        { label: "LoRA Params", value: `${res.loraParamPct.toFixed(2)}%`, tone: "green" }
      ];
    }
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
      draftCostRatio: sim.draftCostRatio,
      quantBits: sim.quantBits,
      useAwqScale: sim.useAwqScale,
      loraRank: sim.loraRank
    });

    // Zero overlap / explicit reset check
    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "paged_spec") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "KV Memory Allocation (8 Requests)", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Speculative Speedup Curve (K=1..10)", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: Request allocation bars
      const lx = left.x + 14;
      const lw = Math.max(80, left.w - 28);
      let ly = left.y + (isCompact ? 18 : 24);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(sim.usePagedKv ? `Paged KV Blocks (Waste: ${res.pagedWastePct.toFixed(1)}%)` : `Contiguous Waste: ${res.contiguousWastePct.toFixed(1)}%`, lx, ly);
      ly += isCompact ? 14 : 20;

      const numReqs = Math.min(8, res.requestLengths.length);
      const rowH = Math.max(12, Math.min(22, (left.h - (ly - left.y) - 20) / numReqs));
      const maxSeq = res.maxSeqLen;

      for (let i = 0; i < numReqs; i++) {
        const reqLen = res.requestLengths[i];
        const y = ly + i * (rowH + 3);
        const totalW = lw - 60;
        const activeW = Math.max(4, (reqLen / maxSeq) * totalW);
        const wasteW = sim.usePagedKv ? Math.max(2, (sim.blockSize - (reqLen % sim.blockSize)) / maxSeq * totalW) : Math.max(4, totalW - activeW);

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(`Req ${i+1}`, lx, y + rowH * 0.7);

        const bx = lx + 36;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, y, totalW, rowH);

        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(bx, y, activeW, rowH);

        if (!sim.usePagedKv) {
          ctx.fillStyle = "rgba(239, 68, 68, 0.4)";
          ctx.fillRect(bx + activeW, y, wasteW, rowH);
        } else {
          ctx.fillStyle = "rgba(16, 185, 129, 0.3)";
          ctx.fillRect(bx + activeW, y, Math.min(wasteW, totalW - activeW), rowH);
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "9px sans-serif";
        ctx.fillText(`${reqLen}t`, bx + totalW + 6, y + rowH * 0.7);
      }

      // Right panel: Speedup curve
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + (isCompact ? 18 : 24);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Speculative Speedup (Alpha: ${sim.acceptAlpha.toFixed(2)})`, rx, ry);
      ry += isCompact ? 14 : 22;

      const plotH = Math.max(80, right.h - (ry - right.y) - 24);
      const plotY = ry;
      const plotW = rw;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(rx, plotY, plotW, plotH);
      ctx.strokeRect(rx, plotY, plotW, plotH);

      // Draw curve points
      const curve = res.speedupCurve;
      if (curve.length > 0) {
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < curve.length; i++) {
          const pt = curve[i];
          const px = rx + ((pt.k - 1) / 9) * plotW;
          const py = plotY + plotH - ((pt.speedup - 1.0) / 2.5) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Active lookahead dot
        const activePt = curve.find((c) => c.k === sim.specLookaheadK) || curve[0];
        const apX = rx + ((activePt.k - 1) / 9) * plotW;
        const apY = plotY + plotH - ((activePt.speedup - 1.0) / 2.5) * plotH;
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(apX, apY, 5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "10px sans-serif";
        ctx.fillText(`K=${sim.specLookaheadK}: ${activePt.speedup.toFixed(2)}x`, rx + 4, plotY + 16);
      }

    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Quantization MSE (INT${sim.quantBits})`, undefined, PALETTE.purple);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Roofline & LoRA Footprint", undefined, PALETTE.blue);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: Naive vs AWQ MSE horizontal bars
      const lx = left.x + 14;
      const lw = Math.max(80, left.w - 28);
      let ly = left.y + (isCompact ? 18 : 24);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`AWQ Scale: ${sim.useAwqScale ? "Enabled" : "Disabled"}`, lx, ly);
      ly += isCompact ? 18 : 26;

      const maxMse = Math.max(0.1, res.naiveQuantMse * 1.2);
      const barH = 22;

      // Naive bar
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "10px sans-serif";
      ctx.fillText("Naive PTQ MSE", lx, ly);
      ly += 14;
      const naiveW = Math.max(4, (res.naiveQuantMse / maxMse) * lw);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, barH);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(lx, ly, naiveW, barH);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`${res.naiveQuantMse.toFixed(4)}`, lx + naiveW + 6, ly + 15);
      ly += barH + 18;

      // Active / AWQ bar
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(sim.useAwqScale ? "AWQ Scaled MSE" : "Active INT4 MSE", lx, ly);
      ly += 14;
      const activeW = Math.max(4, (res.activeQuantMse / maxMse) * lw);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, barH);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(lx, ly, activeW, barH);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`${res.activeQuantMse.toFixed(4)}`, lx + activeW + 6, ly + 15);

      // Right panel: Roofline + LoRA parameter ratio
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + (isCompact ? 18 : 24);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`LoRA Rank r=${sim.loraRank} Footprint`, rx, ry);
      ry += isCompact ? 16 : 24;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Trainable Parameters: ${res.loraParamPct.toFixed(2)}% of base`, rx, ry);
      ry += 20;

      const barW = rw;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, barW, 16);
      const loraFillW = Math.max(4, (res.loraParamPct / 5.0) * barW);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, loraFillW, 16);
      ry += 32;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 10px sans-serif";
      ctx.fillText("H100 Roofline Position:", rx, ry);
      ry += 16;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Decode Intensity: ${res.decodeArithIntensity.toFixed(1)} FLOP/B`, rx, ry);
      ry += 16;
      ctx.fillText(`Prefill Intensity: ${res.prefillArithIntensity.toFixed(1)} FLOP/B`, rx, ry);
    }

    ctx.restore();

    const handles = labL6LlmServingPagedSpecPtq.getHandles
      ? labL6LlmServingPagedSpecPtq.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL6Inspector
};
