import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeTransformerAttentionRopeGqa } from "../../sim/rlMetaLlmCore";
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

export interface LabL1Sim {
  view: "attention" | "rope_gqa";
  headDim: number;
  useSqrtScale: boolean;
  causalMask: boolean;
  ropePosM: number;
  ropePosN: number;
  numQueryHeads: number;
  numKvHeads: number;
  seqLen: number;
  numLayers: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "attention",
  headDim: 64,
  useSqrtScale: true,
  causalMask: true,
  ropePosM: 4,
  ropePosN: 1,
  numQueryHeads: 32,
  numKvHeads: 8,
  seqLen: 4096,
  numLayers: 32
};

function toSimParams(params: LabParams): LabL1Sim {
  const viewRaw = String(params.view ?? "attention");
  const view: "attention" | "rope_gqa" = viewRaw === "rope_gqa" ? "rope_gqa" : "attention";
  const headDim = clamp(Math.round(Number(params.headDim ?? 64) / 16) * 16, 16, 128);
  const useSqrtScale = Boolean(params.useSqrtScale ?? true);
  const causalMask = Boolean(params.causalMask ?? true);
  const ropePosM = clamp(Math.round(Number(params.ropePosM ?? 4)), 0, 8);
  const ropePosN = clamp(Math.round(Number(params.ropePosN ?? 1)), 0, 8);
  const numQueryHeads = 32;
  const kvRaw = Math.round(Number(params.numKvHeads ?? 8));
  const validKv = [1, 4, 8, 16, 32];
  const numKvHeads = validKv.includes(kvRaw) ? kvRaw : 8;
  const seqLen = clamp(Math.round(Number(params.seqLen ?? 4096) / 1024) * 1024, 1024, 16384);
  const numLayers = 32;

  const lastParamsKey = `${view}|${headDim}|${useSqrtScale}|${causalMask}|${ropePosM}|${ropePosN}|${numKvHeads}|${seqLen}`;
  return {
    view,
    headDim,
    useSqrtScale,
    causalMask,
    ropePosM,
    ropePosN,
    numQueryHeads,
    numKvHeads,
    seqLen,
    numLayers,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabL1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL1Inspector: React.FC<LabInspectorProps<LabL1Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "attention", label: "Attention & Scaling" },
        { key: "rope_gqa", label: "RoPE & GQA" }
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
    p.view === "attention"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Head Dimension d_k: ${p.headDim}`),
            React.createElement("input", {
              type: "range",
              min: 16,
              max: 128,
              step: 16,
              value: p.headDim,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("headDim", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
            React.createElement("span", { style: { color: PALETTE.ink, fontWeight: 500 } }, "Use 1/sqrt(d_k) Scale"),
            React.createElement(
              "button",
              {
                onClick: () => setParam("useSqrtScale", !p.useSqrtScale),
                style: {
                  padding: "4px 10px",
                  borderRadius: "4px",
                  background: p.useSqrtScale ? PALETTE.green : PALETTE.soft,
                  color: p.useSqrtScale ? "#fff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`,
                  cursor: "pointer",
                  fontSize: "11px"
                }
              },
              p.useSqrtScale ? "Enabled" : "Disabled"
            )
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
            React.createElement("span", { style: { color: PALETTE.ink, fontWeight: 500 } }, "Causal Masking"),
            React.createElement(
              "button",
              {
                onClick: () => setParam("causalMask", !p.causalMask),
                style: {
                  padding: "4px 10px",
                  borderRadius: "4px",
                  background: p.causalMask ? PALETTE.blue : PALETTE.soft,
                  color: p.causalMask ? "#fff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`,
                  cursor: "pointer",
                  fontSize: "11px"
                }
              },
              p.causalMask ? "Masked" : "Unmasked"
            )
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `RoPE Position M: ${p.ropePosM}`),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 8,
              step: 1,
              value: p.ropePosM,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("ropePosM", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `KV Heads: ${p.numKvHeads} (Query Heads: 32)`),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "4px" } },
              [1, 4, 8, 16, 32].map((kv) =>
                React.createElement(
                  "button",
                  {
                    key: kv,
                    onClick: () => setParam("numKvHeads", kv),
                    style: {
                      flex: 1,
                      padding: "4px 6px",
                      borderRadius: "4px",
                      fontSize: "11px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.numKvHeads === kv ? PALETTE.purple : PALETTE.soft,
                      color: p.numKvHeads === kv ? "#fff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  String(kv)
                )
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Sequence Length: ${p.seqLen}`),
            React.createElement("input", {
              type: "range",
              min: 1024,
              max: 16384,
              step: 1024,
              value: p.seqLen,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("seqLen", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labL1TransformerRopeGqa: LabDefinition<LabL1Sim> = {
  slug: "transformer-attention-rope-gqa-modern-decoder",
  code: "L.1",
  pillarId: "pillar6_llm",
  title: "Transformers, Causal Attention, RoPE, SwiGLU & GQA",
  shortTitle: "Transformers, RoPE & GQA",
  subtitle: "Explore scaled dot-product attention entropy, causal masking, complex-plane rotary position embeddings, and grouped-query KV-cache compression.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "transformer-rope",
  controlsSummary: "Tune attention head dimension, scaling factor, causal mask, RoPE position index, KV head count, and context sequence length.",
  landmarkPapers: ["vaswani2017attention", "su2024rope", "ainslie2023gqa"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL1Sim => toSimParams(params),
  resetSim: (sim: LabL1Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "scaled-causal",
      label: "Scaled Causal",
      description: "Standard scaled dot-product attention with causal masking and stable softmax entropy.",
      params: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: true }
    },
    {
      id: "unscaled-collapse",
      label: "Unscaled Collapse",
      description: "Large head dimension without 1/sqrt(d_k) scaling, causing softmax saturation and entropy collapse.",
      params: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true }
    },
    {
      id: "rope-offset",
      label: "RoPE Offset",
      description: "Rotary position embedding vector rotation with relative-position dot-product invariance.",
      params: { view: "rope_gqa", ropePosM: 5, ropePosN: 2, numKvHeads: 8, seqLen: 4096 }
    },
    {
      id: "mqa-compress",
      label: "MQA Compress",
      description: "Extreme multi-query compression with 1 KV head to minimize KV-cache footprint.",
      params: { view: "rope_gqa", numKvHeads: 1, seqLen: 8192 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Architecture View",
      options: [
        { label: "Attention & Scaling", value: "attention" },
        { label: "RoPE & GQA", value: "rope_gqa" }
      ]
    },
    {
      kind: "slider",
      key: "headDim",
      label: "Head Dimension d_k",
      min: 16,
      max: 128,
      step: 16,
      visibleWhen: (p: LabParams) => String(p.view ?? "attention") === "attention"
    },
    {
      kind: "toggle",
      key: "useSqrtScale",
      label: "Use 1/sqrt(d_k) Scale",
      visibleWhen: (p: LabParams) => String(p.view ?? "attention") === "attention"
    },
    {
      kind: "toggle",
      key: "causalMask",
      label: "Causal Masking",
      visibleWhen: (p: LabParams) => String(p.view ?? "attention") === "attention"
    },
    {
      kind: "slider",
      key: "ropePosM",
      label: "RoPE Position M",
      min: 0,
      max: 8,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "rope_gqa") === "rope_gqa"
    },
    {
      kind: "segment",
      key: "numKvHeads",
      label: "KV Heads",
      options: [
        { label: "1 (MQA)", value: "1" },
        { label: "4", value: "4" },
        { label: "8 (GQA)", value: "8" },
        { label: "32 (MHA)", value: "32" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "rope_gqa") === "rope_gqa"
    },
    {
      kind: "slider",
      key: "seqLen",
      label: "Sequence Length",
      min: 1024,
      max: 16384,
      step: 1024,
      visibleWhen: (p: LabParams) => String(p.view ?? "rope_gqa") === "rope_gqa"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Dot-Product Growth",
      title: "Why Attention Needs 1/sqrt(d_k) Scaling",
      body: "When queries and keys have dimension $d_k$ with unit-variance components, their dot product $q \\cdot k = \\sum_{i=1}^{d_k} q_i k_i$ has mean zero and variance $d_k$. For large dimensions like $d_k = 128$, these large dot products push the softmax function into regions with extremely small gradients, starving the network of learning signals.",
      callout: "Dividing logits by $\\sqrt{d_k}$ normalizes variance back to unit scale.",
      presetPatch: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Prediction",
      title: "Causal Masking for Sequence Generation",
      body: "During autoregressive language modeling, each token must predict the next token without peeking into future context. Causal masking assigns $-\\infty$ to upper-triangle attention weights where position $j > i$, forcing attention probabilities to zero for all upcoming tokens.",
      callout: "Causal masks prevent information leakage from future positions.",
      presetPatch: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: true }
    },
    {
      id: "intro-3",
      kicker: "Modern Decoder Stack",
      title: "RMSNorm Pre-Norm & SwiGLU Activation",
      body: "Modern Transformer decoders replace standard LayerNorm with Root Mean Square Normalization (RMSNorm) for compute efficiency, and substitute ReLU with SwiGLU feed-forward networks: $\\text{SwiGLU}(x) = (xW_1 \\cdot \\text{silu}(xW_3))W_2$. These components stabilize deep residual training at scale.",
      callout: "RMSNorm and SwiGLU power frontier open-source language models.",
      presetPatch: { view: "attention", headDim: 32, useSqrtScale: true, causalMask: false }
    },
    {
      id: "intro-4",
      kicker: "Rotary Embeddings",
      title: "RoPE Complex-Plane Position Rotation",
      body: "Rotary Position Embedding (RoPE) encodes absolute positions by multiplying query and key vectors by rotation matrices in 2D subspaces. Because inner products depend solely on relative distances $(m - n)$, RoPE endows attention with built-in relative position invariance and superior extrapolation beyond training lengths.",
      callout: "Rotation matrices preserve relative offsets while encoding absolute indices.",
      presetPatch: { view: "rope_gqa", ropePosM: 4, ropePosN: 1, numKvHeads: 8, seqLen: 4096 }
    },
    {
      id: "intro-5",
      kicker: "Memory Footprint",
      title: "MHA vs GQA vs MQA KV-Cache Efficiency",
      body: "Multi-Head Attention (MHA) stores separate Key and Value caches for every attention head, consuming massive GPU memory during long context generation. Grouped-Query Attention (GQA) shares KV heads across groups of query heads, achieving dramatic memory compression with minimal perplexity loss, bridging principles from [Lab 0.9](#lab=gpu-roofline-kernels-aoti) and [Lab 5.2](#lab=vlm-to-flow-vla-rtc).",
      callout: "GQA shares KV heads to slash KV-cache memory bandwidth pressure.",
      presetPatch: { view: "rope_gqa", numKvHeads: 4, seqLen: 8192 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Restoring Attention Entropy via 1/sqrt(d_k)",
      body: "In the left attention view, notice the 5x5 attention weight heatmap and the entropy readout. Starting with head dimension $d_k = 128$ and unscaled attention (`useSqrtScale = false`), logits grow large, causing softmax to collapse into a sharp spike with low entropy. Toggle `useSqrtScale = true` to scale logits by $1/\\sqrt{d_k}$, restoring healthy attention entropy and preventing gradient saturation.",
      tryPrompt: "Set Head Dimension to 128 and enable 1/sqrt(d_k) scaling to restore softmax entropy.",
      presetPatch: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true },
      visibleControls: ["headDim", "useSqrtScale", "causalMask"],
      visibleLayers: ["attention"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Scaling dot products by $1/\\sqrt{d_k}$ keeps variance at $1.0$, preventing softmax saturation and zero-gradient collapse in wide heads.",
      takeaway: "Square-root scaling is essential for stable gradient flow in high-dimensional attention heads.",
      goal: {
        prompt: "Enable useSqrtScale with headDim = 128 in Attention view.",
        check: (sim: LabL1Sim) => sim.view === "attention" && sim.headDim === 128 && sim.useSqrtScale,
        progressText: (sim: LabL1Sim) => `headDim=${sim.headDim}, scale=${sim.useSqrtScale ? "On" : "Off"}`
      },
      formalization: {
        label: "Scaled Dot-Product Attention",
        formula: "\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V",
        citations: ["vaswani2017attention"]
      },
      microCheck: {
        question: "Why do unscaled dot products in high-dimensional attention heads cause training stagnation?",
        options: [
          "They cause attention weights to become negative",
          "Large variance pushes softmax into saturated regions with near-zero gradients",
          "They consume excessive GPU VRAM",
          "They violate the causal masking requirement"
        ],
        correctIndex: 1,
        explanation: "Large dot-product variance produces extreme logits that saturate softmax into 0 or 1, starving the network of gradients."
      }
    },
    {
      id: "step-2",
      title: "Enforcing Autoregressive Causal Masking",
      body: "Uncheck causal masking (`causalMask = false`) and observe how query tokens attend to all future tokens ($j > i$). Now enable causal masking (`causalMask = true`) to set upper-triangle attention weights to zero, ensuring each token only attends to past and present context for valid autoregressive generation.",
      tryPrompt: "Enable Causal Masking to block attention to future tokens.",
      presetPatch: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: false },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Autoregressive Safety",
          title: "Preventing Information Leakage",
          body: "Causal attention masks ensure that during training and inference, tokens never cheat by looking ahead at ungenerated text.",
          callout: "Upper-triangle weights drop to absolute zero when causal masking is active."
        }
      ],
      visibleControls: ["causalMask", "useSqrtScale"],
      visibleLayers: ["attention"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Causal masking replaces future attention scores with $-\\infty$ before softmax, ensuring zero probability mass on subsequent tokens.",
      takeaway: "Causal masks are mandatory for autoregressive generative models.",
      goal: {
        prompt: "Enable causalMask in Attention view.",
        check: (sim: LabL1Sim) => sim.view === "attention" && sim.causalMask,
        progressText: (sim: LabL1Sim) => `causalMask = ${sim.causalMask ? "True" : "False"}`
      },
      formalization: {
        label: "Causal Attention Mask",
        formula: "M_{i,j} = \\begin{cases} 0 & j \\le i \\\\ -\\infty & j > i \\end{cases}",
        citations: ["vaswani2017attention"]
      },
      microCheck: {
        question: "What is the primary purpose of the causal mask in decoder-only Transformers?",
        options: [
          "To reduce the number of attention heads",
          "To prevent tokens from attending to future context during autoregressive generation",
          "To normalize query and key vector magnitudes",
          "To compress the KV cache"
        ],
        correctIndex: 1,
        explanation: "Causal masking prevents the model from looking ahead at future tokens, preserving valid autoregressive conditioning."
      }
    },
    {
      id: "step-3",
      title: "Verifying RoPE Relative-Position Invariance",
      body: "Switch to the RoPE & GQA view. The left panel plots rotary position vectors $q, k$ at position $m$ and their shifted counterparts after a relative offset. Adjust `ropePosM` to $5$ or higher and verify that the relative dot-product invariance error remains below $10^{-12}$, proving that RoPE depends strictly on relative distance $(m - n)$ rather than absolute coordinates.",
      tryPrompt: "Set RoPE Position M to 5 or higher in RoPE & GQA view.",
      presetPatch: { view: "rope_gqa", ropePosM: 1, ropePosN: 1, numKvHeads: 8, seqLen: 4096 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Rotary Invariance",
          title: "Relative Position Encoding",
          body: "By rotating query and key vectors in complex 2D planes, inner products preserve exact relative distance invariance.",
          callout: "Watch shifted vectors keep identical dot products under constant offset."
        },
        {
          id: "bridge-3b",
          kicker: "Verification",
          title: "Checking Invariance Error",
          body: "The readout displays the relative invariance error staying below $10^{-12}$ across position shifts.",
          callout: "Notice how rotation matrices preserve dot-product values across position shifts."
        }
      ],
      visibleControls: ["ropePosM", "numKvHeads", "seqLen"],
      visibleLayers: ["rope_gqa"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Rotation by position angle $m\\theta_i$ multiplies complex representations, so $\\langle R_m q, R_n k \\rangle$ depends solely on $m - n$.",
      takeaway: "RoPE elegantly encodes relative position without trainable position embedding tables.",
      goal: {
        prompt: "Set ropePosM >= 5 in RoPE & GQA view.",
        check: (sim: LabL1Sim) => sim.view === "rope_gqa" && sim.ropePosM >= 5,
        progressText: (sim: LabL1Sim) => `ropePosM = ${sim.ropePosM} (target >= 5)`
      },
      formalization: {
        label: "Rotary Embedding Dot Product",
        formula: "\\langle R_m q, R_n k \\rangle = \\text{Re}\\left[(q e^{im\\theta})(k e^{in\\theta})^*\\right] = \\text{Re}\\left[qk^* e^{i(m-n)\\theta}\\right]",
        citations: ["su2024rope"]
      },
      microCheck: {
        question: "Why is RoPE preferred over learned absolute position embeddings in modern LLMs?",
        options: [
          "It uses zero parameters and naturally preserves relative distance invariance for sequence length extrapolation",
          "It eliminates the need for attention queries",
          "It speeds up matrix multiplications by 10x",
          "It removes the need for KV caching"
        ],
        correctIndex: 0,
        explanation: "RoPE is parameter-free and encodes relative distances through rotation, enabling robust length generalization."
      }
    },
    {
      id: "step-4",
      title: "Compressing KV-Cache Footprint via GQA",
      body: "In the right panel, observe the KV-cache memory comparison between Multi-Head Attention (MHA) and Grouped-Query Attention (GQA). Starting at 32 KV heads (MHA), reduce `numKvHeads` to $8$ or $1$ (MQA) and observe the compression ratio climb to $4\\times$ or $32\\times$ while saving gigabytes of GPU memory.",
      tryPrompt: "Reduce KV Heads from 32 to 8 or 1 to achieve high KV compression ratio.",
      presetPatch: { view: "rope_gqa", numKvHeads: 32, seqLen: 8192 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Memory Bandwidth",
          title: "Slashing KV-Cache Size",
          body: "During autoregressive generation, KV-cache memory bandwidth is the primary bottleneck. GQA shares Key/Value heads across query groups.",
          callout: "Watch kvCompressionRatio exceed 4x as KV heads decrease."
        }
      ],
      visibleControls: ["numKvHeads", "seqLen", "ropePosM"],
      visibleLayers: ["rope_gqa"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Sharing KV heads across query groups reduces KV-cache memory usage proportionally without severe quality degradation.",
      takeaway: "Grouped-Query Attention balances memory efficiency and model capacity in frontier LLMs.",
      goal: {
        prompt: "Reduce numKvHeads to 8 or lower in RoPE & GQA view.",
        check: (sim: LabL1Sim) => sim.view === "rope_gqa" && sim.numKvHeads <= 8,
        progressText: (sim: LabL1Sim) => `numKvHeads = ${sim.numKvHeads} (target <= 8)`
      },
      formalization: {
        label: "Grouped-Query Attention Compression",
        formula: "\\text{Compression Ratio} = \\frac{h_q}{h_{kv}}",
        citations: ["ainslie2023gqa"]
      },
      microCheck: {
        question: "What is the main benefit of Grouped-Query Attention (GQA) over standard Multi-Head Attention?",
        options: [
          "It increases training sequence length infinitely",
          "It significantly reduces KV-cache memory footprint and memory bandwidth bottlenecks during inference",
          "It removes the softmax operation entirely",
          "It doubles the number of query heads"
        ],
        correctIndex: 1,
        explanation: "GQA shares KV heads across query groups, slashing KV-cache memory consumption and accelerating autoregressive decoding."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Dot-Product Scaling",
      kicker: "Variance",
      question: "Why do attention dot products require division by $\\sqrt{d_k}$?",
      options: [
        "To ensure attention weights sum to exactly 1.0 before softmax",
        "To keep dot-product variance at unit scale and prevent softmax gradient saturation in high dimensions",
        "To eliminate the need for query and key projection matrices",
        "To enforce causal autoregressive masking"
      ],
      correctIndex: 1,
      hint: "Consider the variance of a sum of $d_k$ products of standard normals.",
      explanation: "Dot products of vectors with dimension $d_k$ have variance $d_k$; dividing by $\\sqrt{d_k}$ normalizes variance to 1, preventing softmax saturation."
    },
    {
      id: "quiz-2",
      title: "Causal Masking",
      kicker: "Autoregression",
      question: "How does the causal attention mask prevent future information leakage?",
      options: [
        "By setting upper-triangle attention logits to $-\\infty$ so softmax weights become zero",
        "By deleting future token embeddings from the input tensor",
        "By multiplying value vectors by zero",
        "By reversing the token sequence order"
      ],
      correctIndex: 0,
      hint: "What does $-\\infty$ do inside the exponential of a softmax?",
      explanation: "Setting future positions to $-\\infty$ forces their softmax attention weights to 0, completely blocking future context."
    },
    {
      id: "quiz-3",
      title: "RMSNorm & SwiGLU",
      kicker: "Modern Decoder",
      question: "What distinguishes SwiGLU feed-forward networks from standard ReLU FFNs?",
      options: [
        "SwiGLU removes all bias terms and weight matrices",
        "SwiGLU operates exclusively on CPU tensors",
        "SwiGLU uses gated linear units combined with SiLU (Swish) activation for enhanced representation capacity",
        "SwiGLU requires twice as many layers"
      ],
      correctIndex: 2,
      hint: "Look at the gated activation formula $(xW_1 \\cdot \\text{silu}(xW_3))W_2$.",
      explanation: "SwiGLU pairs gated linear projections with SiLU activation, consistently outperforming standard ReLU/GELU FFNs in modern LLMs."
    },
    {
      id: "quiz-4",
      title: "RoPE Invariance",
      kicker: "Relative Position",
      question: "Why does RoPE achieve relative position invariance in dot products?",
      options: [
        "Because absolute positions are added directly to token embeddings",
        "Because rotation in complex 2D planes combines angles such that inner products depend only on the difference $(m - n)$",
        "Because it clips position indices to a maximum length of 2048",
        "Because it discards magnitude information entirely"
      ],
      correctIndex: 1,
      hint: "Remember exponent rules: $e^{im\\theta} e^{-in\\theta} = e^{i(m-n)\\theta}$.",
      explanation: "Rotary matrix multiplication preserves relative angles, making the dot product a function of the relative distance $m - n$."
    },
    {
      id: "quiz-5",
      title: "GQA Compression",
      kicker: "KV-Cache",
      question: "In GQA with 32 query heads and 8 KV heads, what is the KV-cache compression ratio relative to MHA?",
      options: [
        "1x (no compression)",
        "8x compression",
        "32x compression",
        "4x compression"
      ],
      correctIndex: 3,
      hint: "Divide the number of query heads (or MHA KV heads) by the GQA KV head count: $32 / 8$.",
      explanation: "Having 8 KV heads instead of 32 reduces the KV cache size by a factor of $32 / 8 = 4\\times$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Attention Is All You Need",
      category: "theory",
      markdown: "Vaswani et al. (2017) introduced the Transformer architecture, replacing recurrent and convolutional layers with scaled dot-product attention and multi-head self-attention.",
      formula: "\\text{Attention}(Q,K,V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-2",
      title: "RoPE: Rotary Position Embedding",
      category: "architecture",
      markdown: "Su et al. (2024) formulated Rotary Position Embedding, encoding absolute positions by rotating representations in complex planes and natively endowing attention with relative distance properties.",
      formula: "R_{\\Theta, m}^d = \\text{diag}\\left(R_1, R_2, \\dots, R_{d/2}\\right)",
      citations: ["su2024rope"]
    },
    {
      id: "dd-3",
      title: "GQA: Training Generalized Multi-Query Transformer Models",
      category: "systems",
      markdown: "Ainslie et al. (2023) introduced Grouped-Query Attention (GQA), interpolating between Multi-Head Attention and Multi-Query Attention to recover MHA quality while matching MQA memory efficiency.",
      formula: "\\text{KV Compression} = \\frac{H_Q}{H_{KV}}",
      citations: ["ainslie2023gqa"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL1Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w - 48,
        y: panels.left.y + panels.left.h - 14,
        radius: 10,
        label: "drag dim/pos"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL1Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "attention") {
        sim.headDim = clamp(Math.round((sim.headDim + pointer.dx * 0.5) / 16) * 16, 16, 128);
      } else {
        sim.ropePosM = clamp(Math.round(sim.ropePosM + pointer.dx * 0.05), 0, 8);
      }
    }
  },

  getHud: (sim: LabL1Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeTransformerAttentionRopeGqa({
      headDim: sim.headDim,
      useSqrtScale: sim.useSqrtScale,
      causalMask: sim.causalMask,
      ropePosM: sim.ropePosM,
      ropePosN: sim.ropePosN,
      numQueryHeads: sim.numQueryHeads,
      numKvHeads: sim.numKvHeads,
      seqLen: sim.seqLen,
      numLayers: sim.numLayers
    });
    if (sim.view === "attention") {
      return [
        { label: "Head Dim d_k", value: String(sim.headDim), tone: "blue" },
        { label: "Scale 1/sqrt(d_k)", value: sim.useSqrtScale ? "On" : "Off", tone: sim.useSqrtScale ? "green" : "red" },
        { label: "Causal Mask", value: sim.causalMask ? "Active" : "Off", tone: "purple" },
        { label: "Entropy", value: res.attentionEntropy.toFixed(2), tone: "ink" }
      ];
    } else {
      return [
        { label: "RoPE Pos M", value: String(sim.ropePosM), tone: "blue" },
        { label: "KV Heads", value: String(sim.numKvHeads), tone: "purple" },
        { label: "KV Comp Ratio", value: `${res.kvCompressionRatio.toFixed(1)}x`, tone: "green" },
        { label: "Invariance Err", value: res.ropeInvarianceError < 1e-12 ? "<1e-12" : res.ropeInvarianceError.toExponential(1), tone: "orange" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL1Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeTransformerAttentionRopeGqa({
      headDim: sim.headDim,
      useSqrtScale: sim.useSqrtScale,
      causalMask: sim.causalMask,
      ropePosM: sim.ropePosM,
      ropePosN: sim.ropePosN,
      numQueryHeads: sim.numQueryHeads,
      numKvHeads: sim.numKvHeads,
      seqLen: sim.seqLen,
      numLayers: sim.numLayers
    });

    if (sim.view === "attention") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Causal Attention Weights", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Softmax Entropy & Logit Variance", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 5x5 attention heatmap
      ctx.save();
      const T = res.tokenLabels.length;
      const topPad = 26;
      const leftPad = 48;
      const availW = Math.max(80, left.w - leftPad - 16);
      const availH = Math.max(80, left.h - topPad - 24);
      const cellSz = Math.min(availW / T, availH / T);

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      for (let i = 0; i < T; i++) {
        // Row labels
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(res.tokenLabels[i], left.x + leftPad - 6, left.y + topPad + i * cellSz + cellSz * 0.5);

        // Col labels
        const colLabel = cellSz < 36 ? res.tokenLabels[i].slice(0, 3) : res.tokenLabels[i];
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(colLabel, left.x + leftPad + i * cellSz + cellSz * 0.5, left.y + topPad - 4);

        for (let j = 0; j < T; j++) {
          const w = res.attnWeights[i][j];
          const cx = left.x + leftPad + j * cellSz;
          const cy = left.y + topPad + i * cellSz;

          ctx.fillStyle = `rgba(37, 99, 235, ${Math.max(0.04, w)})`;
          ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);

          if (!isCompact && cellSz >= 24) {
            ctx.fillStyle = w > 0.5 ? "#ffffff" : PALETTE.ink;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(w.toFixed(2), cx + cellSz * 0.5, cy + cellSz * 0.5);
          }
        }
      }
      ctx.restore();

      // Right panel: Entropy & logit variance bars + legend
      ctx.save();
      const rx = right.x + 16;
      const rw = Math.max(80, right.w - 32);
      let ry = right.y + 24;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Attention Entropy: ${res.attentionEntropy.toFixed(2)}`, rx, ry);
      ry += isCompact ? 18 : 24;

      // Entropy bar
      const entMax = 2.0;
      const entW = Math.max(4, Math.min(rw, (res.attentionEntropy / entMax) * rw));
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, entW, 14);
      ry += isCompact ? 28 : 34;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Logit Variance: ${res.logitVariance.toFixed(2)}`, rx, ry);
      ry += isCompact ? 18 : 24;

      const varMax = 128.0;
      const varW = Math.max(4, Math.min(rw, (res.logitVariance / varMax) * rw));
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.amber;
      ctx.fillRect(rx, ry, varW, 14);
      ry += isCompact ? 32 : 40;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Head Dim d_k: ${sim.headDim} | Scale: ${sim.useSqrtScale ? "1/sqrt(d)" : "None"}`, rx, ry);
      }
      ry += 16;
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Causal Mask: ${sim.causalMask ? "Enabled" : "Disabled"}`, rx, ry);
      }
      ctx.restore();

    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "RoPE Complex-Plane Rotation", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "KV-Cache Footprint & Compression", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 2D rotation vectors q, k and +5 shifted qShift, kShift
      ctx.save();
      const cx = left.x + (isCompact ? left.w * 0.62 : left.w * 0.58);
      const cy = left.y + left.h * 0.5 + 4;
      const unitR = Math.min(left.w * 0.28, left.h * 0.30);

      // Circle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, unitR, 0, Math.PI * 2);
      ctx.stroke();

      // Axis cross
      ctx.strokeStyle = "rgba(100, 116, 139, 0.25)";
      ctx.beginPath();
      ctx.moveTo(cx - unitR - 8, cy);
      ctx.lineTo(cx + unitR + 8, cy);
      ctx.moveTo(cx, cy - unitR - 8);
      ctx.lineTo(cx, cy + unitR + 8);
      ctx.stroke();

      // Draw vectors (no crowded tip labels; crisp stacked legend on left)
      const drawVec = (v: [number, number], color: string, dashed: boolean) => {
        const vx = cx + v[0] * unitR;
        const vy = cy - v[1] * unitR;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = dashed ? 1.8 : 2.5;
        ctx.setLineDash(dashed ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(vx, vy);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.beginPath();
        ctx.arc(vx, vy, 3.5, 0, Math.PI * 2);
        ctx.fill();
      };

      drawVec(res.qRot, PALETTE.blue, false);
      drawVec(res.kRot, PALETTE.purple, false);
      drawVec(res.qShift, PALETTE.orange, true);
      drawVec(res.kShift, PALETTE.amber, true);

      const legendItems = [
        { color: PALETTE.blue, text: `q(m=${sim.ropePosM})` },
        { color: PALETTE.purple, text: `k(n=${sim.ropePosN})` },
        { color: PALETTE.orange, text: "q'(m+5)" },
        { color: PALETTE.amber, text: "k'(n+5)" }
      ];
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      legendItems.forEach((it, idx) => {
        const ly = left.y + 18 + idx * (isCompact ? 13 : 16);
        ctx.fillStyle = it.color;
        ctx.fillRect(left.x + 10, ly - 7, 10, 3);
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(it.text, left.x + 24, ly - 2);
      });

      // Info at bottom
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Err: ${res.ropeInvarianceError < 1e-12 ? "<1e-12" : res.ropeInvarianceError.toExponential(1)}`, left.x + 10, left.y + left.h - 10);
      ctx.restore();

      // Right panel: KV Cache horizontal bars + metrics
      ctx.save();
      const rx = right.x + 16;
      const rw = Math.max(80, right.w - 32);
      let ry = right.y + 24;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`KV Compression Ratio: ${res.kvCompressionRatio.toFixed(1)}x`, rx, ry);
      ry += isCompact ? 18 : 24;

      // MHA vs GQA bars
      const maxMiB = Math.max(1024, res.mhaBaselineMiB);
      const mhaW = Math.max(4, Math.min(rw, (res.mhaBaselineMiB / maxMiB) * rw));
      const gqaW = Math.max(4, Math.min(rw, (res.kvCacheMiB / maxMiB) * rw));

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.amber;
      ctx.fillRect(rx, ry, mhaW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9px sans-serif";
      ctx.fillText(`MHA Baseline (32 KV): ${res.mhaBaselineMiB.toFixed(0)} MiB`, rx, ry - 3);
      ry += isCompact ? 30 : 36;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry, gqaW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`GQA Cache (${sim.numKvHeads} KV): ${res.kvCacheMiB.toFixed(0)} MiB`, rx, ry - 3);
      ry += isCompact ? 32 : 40;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Sequence Length: ${sim.seqLen} tokens`, rx, ry);
      }
      ry += 18;
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Memory saved: ${(res.mhaBaselineMiB - res.kvCacheMiB).toFixed(0)} MiB`, rx, ry);
      }
      ctx.restore();
    }

    const handles = labL1TransformerRopeGqa.getHandles
      ? labL1TransformerRopeGqa.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL1Inspector
};
