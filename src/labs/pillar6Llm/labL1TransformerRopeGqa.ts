import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeNormAndSwiGluDiagnostics,
  computeTransformerAttentionRopeGqa
} from "../../sim/rlMetaLlmCore";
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

export type LabL1View = "attention" | "norm_swiglu" | "rope_gqa";

export interface LabL1Sim {
  view: LabL1View;
  headDim: number;
  useSqrtScale: boolean;
  causalMask: boolean;
  depthL: number;
  normMode: "pre_rms" | "post_ln";
  useSwiGlu: boolean;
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
  depthL: 24,
  normMode: "pre_rms",
  useSwiGlu: true,
  ropePosM: 4,
  ropePosN: 1,
  numQueryHeads: 32,
  numKvHeads: 8,
  seqLen: 4096,
  numLayers: 32
};

function parseView(raw: unknown): LabL1View {
  const s = String(raw ?? "attention");
  if (s === "norm_swiglu") return "norm_swiglu";
  if (s === "rope_gqa") return "rope_gqa";
  return "attention";
}

function buildParamsKey(s: Omit<LabL1Sim, "lastParamsKey">): string {
  return `${s.view}|${s.headDim}|${s.useSqrtScale}|${s.causalMask}|${s.depthL}|${s.normMode}|${s.useSwiGlu}|${s.ropePosM}|${s.ropePosN}|${s.numKvHeads}|${s.seqLen}`;
}

function toSimParams(params: LabParams): LabL1Sim {
  const view = parseView(params.view);
  const headDim = clamp(Math.round(Number(params.headDim ?? 64) / 16) * 16, 16, 128);
  const useSqrtScale = Boolean(params.useSqrtScale ?? true);
  const causalMask = Boolean(params.causalMask ?? true);
  const depthL = clamp(Math.round(Number(params.depthL ?? 24) / 4) * 4, 4, 64);
  const normMode: "pre_rms" | "post_ln" =
    String(params.normMode ?? "pre_rms") === "post_ln" ? "post_ln" : "pre_rms";
  const useSwiGlu = Boolean(params.useSwiGlu ?? true);
  const ropePosM = clamp(Math.round(Number(params.ropePosM ?? 4)), 0, 8);
  const ropePosN = clamp(Math.round(Number(params.ropePosN ?? 1)), 0, 8);
  const numQueryHeads = 32;
  const kvRaw = Math.round(Number(params.numKvHeads ?? 8));
  const validKv = [1, 4, 8, 16, 32];
  const numKvHeads = validKv.includes(kvRaw) ? kvRaw : 8;
  const seqLen = clamp(Math.round(Number(params.seqLen ?? 4096) / 1024) * 1024, 1024, 16384);
  const numLayers = 32;

  const base = {
    view,
    headDim,
    useSqrtScale,
    causalMask,
    depthL,
    normMode,
    useSwiGlu,
    ropePosM,
    ropePosN,
    numQueryHeads,
    numKvHeads,
    seqLen,
    numLayers
  };
  return {
    ...base,
    lastParamsKey: buildParamsKey(base)
  };
}

function syncSimWithParams(sim: LabL1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getTrackBounds(
  panel: { x: number; y: number; w: number; h: number },
  view?: LabL1View
): {
  trackX: number;
  trackW: number;
  handleY: number;
  sideMounted: boolean;
} {
  if ((view === "attention" || view === "rope_gqa") && panel.w >= 220 && panel.h < 175) {
    const trackW = clamp(Math.floor(panel.w * 0.25), 54, 88);
    const trackX = panel.x + panel.w - trackW - 20;
    const handleY = panel.y + panel.h - 16;
    return { trackX, trackW, handleY, sideMounted: true };
  }
  const padX = panel.w < 240 ? 22 : 30;
  const trackX = panel.x + padX;
  const trackW = Math.max(48, panel.w - padX * 2);
  const handleY = panel.y + panel.h - 14;
  return { trackX, trackW, handleY, sideMounted: false };
}

const LabL1Inspector: React.FC<LabInspectorProps<LabL1Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "4px" } },
      [
        { key: "attention", label: "Attention" },
        { key: "norm_swiglu", label: "RMSNorm & SwiGLU" },
        { key: "rope_gqa", label: "RoPE & GQA" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 6px",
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
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Head Dimension: ${p.headDim}`
            ),
            React.createElement("input", {
              type: "range",
              min: 16,
              max: 128,
              step: 16,
              value: p.headDim,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("headDim", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
            React.createElement(
              "span",
              { style: { color: PALETTE.ink, fontWeight: 500 } },
              "Square-Root Scaling"
            ),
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
            React.createElement(
              "span",
              { style: { color: PALETTE.ink, fontWeight: 500 } },
              "Causal Masking"
            ),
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
      : p.view === "norm_swiglu"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Decoder Depth: ${p.depthL} layers`
            ),
            React.createElement("input", {
              type: "range",
              min: 4,
              max: 64,
              step: 4,
              value: p.depthL,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("depthL", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              "Residual Normalization"
            ),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "4px" } },
              [
                { key: "pre_rms", label: "Pre-RMSNorm" },
                { key: "post_ln", label: "Post-LN" }
              ].map((m) =>
                React.createElement(
                  "button",
                  {
                    key: m.key,
                    onClick: () => setParam("normMode", m.key),
                    style: {
                      flex: 1,
                      padding: "4px 6px",
                      borderRadius: "4px",
                      fontSize: "11px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.normMode === m.key ? PALETTE.blue : PALETTE.soft,
                      color: p.normMode === m.key ? "#fff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  m.label
                )
              )
            )
          ),
          React.createElement(
            "div",
            { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
            React.createElement(
              "span",
              { style: { color: PALETTE.ink, fontWeight: 500 } },
              "FFN Gating"
            ),
            React.createElement(
              "button",
              {
                onClick: () => setParam("useSwiGlu", !p.useSwiGlu),
                style: {
                  padding: "4px 10px",
                  borderRadius: "4px",
                  background: p.useSwiGlu ? PALETTE.green : PALETTE.soft,
                  color: p.useSwiGlu ? "#fff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`,
                  cursor: "pointer",
                  fontSize: "11px"
                }
              },
              p.useSwiGlu ? "SwiGLU (8d/3)" : "ReLU (4d)"
            )
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `RoPE Position m: ${p.ropePosM}`
            ),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 8,
              step: 1,
              value: p.ropePosM,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("ropePosM", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `KV Heads: ${p.numKvHeads} (Query Heads: 32)`
            ),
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
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Sequence Length: ${p.seqLen}`
            ),
            React.createElement("input", {
              type: "range",
              min: 1024,
              max: 16384,
              step: 1024,
              value: p.seqLen,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("seqLen", parseInt(e.target.value, 10)),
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
  subtitle:
    "Explore scaled dot-product attention entropy, causal masking, Pre-RMSNorm residual stability, SwiGLU gating, rotary position embeddings, and grouped-query KV-cache compression.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "transformer-rope",
  controlsSummary:
    "Tune attention head dimension, square-root scaling, causal mask, decoder depth, residual normalization, SwiGLU gating, RoPE position, KV head count, and sequence length.",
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
      description:
        "Standard scaled dot-product attention with causal masking and balanced softmax entropy.",
      params: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: true }
    },
    {
      id: "unscaled-collapse",
      label: "Unscaled Collapse",
      description:
        "Large head dimension without square-root scaling, causing softmax saturation and entropy collapse.",
      params: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true }
    },
    {
      id: "pre-rms-swiglu",
      label: "Pre-RMSNorm & SwiGLU",
      description:
        "Deep decoder with Pre-RMSNorm gradient preservation and zero-dead-unit SwiGLU gating.",
      params: { view: "norm_swiglu", depthL: 32, normMode: "pre_rms", useSwiGlu: true }
    },
    {
      id: "rope-offset",
      label: "RoPE Offset",
      description:
        "Rotary position embedding vector rotation with relative-position dot-product invariance.",
      params: { view: "rope_gqa", ropePosM: 5, ropePosN: 2, numKvHeads: 8, seqLen: 4096 }
    },
    {
      id: "mqa-compress",
      label: "MQA Compress",
      description:
        "Extreme multi-query compression with 1 KV head to minimize KV-cache footprint.",
      params: { view: "rope_gqa", numKvHeads: 1, seqLen: 8192 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Architecture View",
      options: [
        { label: "Attention", value: "attention" },
        { label: "RMSNorm & SwiGLU", value: "norm_swiglu" },
        { label: "RoPE & GQA", value: "rope_gqa" }
      ]
    },
    {
      kind: "slider",
      key: "headDim",
      label: "Head Dimension",
      min: 16,
      max: 128,
      step: 16,
      visibleWhen: (p: LabParams) => parseView(p.view) === "attention"
    },
    {
      kind: "toggle",
      key: "useSqrtScale",
      label: "Square-Root Scaling",
      onLabel: "Enabled",
      offLabel: "Disabled",
      visibleWhen: (p: LabParams) => parseView(p.view) === "attention"
    },
    {
      kind: "toggle",
      key: "causalMask",
      label: "Causal Masking",
      onLabel: "Masked",
      offLabel: "Unmasked",
      visibleWhen: (p: LabParams) => parseView(p.view) === "attention"
    },
    {
      kind: "slider",
      key: "depthL",
      label: "Decoder Depth",
      min: 4,
      max: 64,
      step: 4,
      unit: "layers",
      visibleWhen: (p: LabParams) => parseView(p.view) === "norm_swiglu"
    },
    {
      kind: "segment",
      key: "normMode",
      label: "Residual Norm",
      options: [
        { label: "Pre-RMSNorm", value: "pre_rms" },
        { label: "Post-LN", value: "post_ln" }
      ],
      visibleWhen: (p: LabParams) => parseView(p.view) === "norm_swiglu"
    },
    {
      kind: "toggle",
      key: "useSwiGlu",
      label: "FFN Gating",
      onLabel: "SwiGLU (8d/3)",
      offLabel: "ReLU (4d)",
      visibleWhen: (p: LabParams) => parseView(p.view) === "norm_swiglu"
    },
    {
      kind: "slider",
      key: "ropePosM",
      label: "RoPE Position m",
      min: 0,
      max: 8,
      step: 1,
      visibleWhen: (p: LabParams) => parseView(p.view) === "rope_gqa"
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
      visibleWhen: (p: LabParams) => parseView(p.view) === "rope_gqa"
    },
    {
      kind: "slider",
      key: "seqLen",
      label: "Sequence Length",
      min: 1024,
      max: 16384,
      step: 1024,
      visibleWhen: (p: LabParams) => parseView(p.view) === "rope_gqa"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Dot-Product Routing",
      title: "How Cup Finds Red Without Saturating Softmax",
      body: "When a transformer reads \"The arm grasps red cup\", how does the final word \"cup\" pull context from \"red\" instead of \"arm\" when each head packs 128 dimensions? Because dot products $q \\cdot k = \\sum_{i=1}^{d_k} q_i k_i$ have variance $d_k$, unscaled logits spike and freeze softmax gradients. On screen right now, the left panel renders the 5x5 attention grid with sharp dark-blue spikes, while the right panel tracks the blue Attention Entropy bar and amber Logit Variance bar above a bottom-left draggable handle.",
      callout: "Dividing logits by $\\sqrt{d_k}$ restores unit variance and keeps gradients alive.",
      presetPatch: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Prediction",
      title: "Causal Masking for Sequence Generation",
      body: "During autoregressive language modeling, each token must predict the next token without peeking into future context. Causal masking assigns $-\\infty$ to upper-triangle attention scores where key index $j > i$, driving softmax weights in the upper-right triangle of the 5x5 matrix to exact zero.",
      callout: "Causal masks prevent information leakage from future positions.",
      presetPatch: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: true }
    },
    {
      id: "intro-3",
      kicker: "Deep Residual Flow",
      title: "Pre-RMSNorm vs Post-LN Gradient Stability",
      body: "As decoder depth $L$ grows past 24 layers, normalizing directly on the main residual stream (Post-LN) attenuates early-layer gradients exponentially through the chain rule. Moving root-mean-square normalization onto the residual sub-branch (Pre-RMSNorm) keeps an unimpeded identity highway across depth.",
      callout: "Pre-RMSNorm preserves near-unit gradient norms from the final layer back to layer 1.",
      presetPatch: { view: "norm_swiglu", depthL: 32, normMode: "post_ln", useSwiGlu: false }
    },
    {
      id: "intro-4",
      kicker: "Gated Feed-Forward",
      title: "SwiGLU Bilinear Gating vs ReLU",
      body: "Modern decoders pair Pre-RMSNorm with SwiGLU feed-forward blocks of hidden width $8d/3$: $\\text{SwiGLU}(x) = (xW_1 \\odot \\text{silu}(xW_3))W_2$. Smooth multiplicative gating matches the parameter count of a standard $4d$ ReLU block while avoiding hard zero cutoffs that silence units under negative bias shifts.",
      callout: "SwiGLU eliminates dead FFN units at the exact same parameter budget.",
      presetPatch: { view: "norm_swiglu", depthL: 24, normMode: "pre_rms", useSwiGlu: true }
    },
    {
      id: "intro-5",
      kicker: "Memory Footprint",
      title: "RoPE Rotation and Grouped-Query KV Compression",
      body: "Rotary Position Embedding (RoPE) encodes token position $m$ by rotating query and key pairs in complex 2D planes so dot products depend solely on relative offset $(m - n)$. Grouped-Query Attention (GQA) shares key and value heads across query groups to slash KV-cache bandwidth, connecting systems constraints in [Lab 0.9](#lab=gpu-roofline-kernels-aoti) and [Lab 5.2](#lab=vlm-to-flow-vla-rtc).",
      callout: "RoPE preserves relative offsets while GQA compresses KV-cache memory.",
      presetPatch: { view: "rope_gqa", ropePosM: 4, ropePosN: 1, numKvHeads: 4, seqLen: 8192 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Restoring Attention Entropy via Square-Root Scaling",
      body: "In the Attention view, compare the 5x5 attention weight heatmap on the left with the entropy and variance bars on the right. Starting at head dimension $d_k = 128$ with square-root scaling turned off, dot-product variance surges and collapses softmax into a sharp spike with near-zero entropy. Enable square-root scaling to divide logits by $\\sqrt{d_k}$, restoring balanced attention entropy and healthy gradient flow.",
      tryPrompt: "Keep Head Dimension at 128 and enable Square-Root Scaling to restore softmax entropy.",
      presetPatch: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true },
      visibleControls: ["view", "headDim", "useSqrtScale", "causalMask"],
      visibleLayers: ["attention"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Scaling dot products by $1/\\sqrt{d_k}$ normalizes logit variance back to $1.0$, stopping wide heads from saturating softmax into one-hot spikes with vanishing gradients.",
      takeaway:
        "Square-root scaling is essential for stable gradient flow in high-dimensional attention heads.",
      goal: {
        prompt: "Enable Square-Root Scaling at Head Dimension 128 in the Attention view.",
        check: (sim: LabL1Sim) =>
          sim.view === "attention" && sim.headDim === 128 && sim.useSqrtScale,
        progressText: (sim: LabL1Sim) =>
          `Head Dim = ${sim.headDim}, Scaling = ${sim.useSqrtScale ? "Enabled" : "Disabled"}`
      },
      formalization: {
        label: "Scaled Dot-Product Attention",
        formula: "\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V",
        citations: ["vaswani2017attention"]
      },
      microCheck: {
        question:
          "Why do unscaled dot products in high-dimensional attention heads cause training stagnation?",
        options: [
          "They cause attention weights to become negative",
          "Large variance pushes softmax into saturated regions with near-zero gradients",
          "They consume excessive GPU VRAM",
          "They violate the causal masking requirement"
        ],
        correctIndex: 1,
        explanation:
          "Large dot-product variance produces extreme logits that saturate softmax toward 0 or 1, starving the network of learning gradients."
      }
    },
    {
      id: "step-2",
      title: "Enforcing Autoregressive Causal Masking",
      body: "With causal masking turned off, every query row in the 5x5 grid freely attends to future tokens at indices $j > i$, leaking answers ahead in the sequence. Turn on Causal Masking to clamp all upper-triangle scores to $-\\infty$ before softmax, forcing future weights to zero so each token conditions strictly on past and present context.",
      tryPrompt: "Enable Causal Masking to block attention to future tokens.",
      presetPatch: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: false },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Autoregressive Safety",
          title: "Preventing Future Token Leakage",
          body: "During next-token prediction, a decoder processes the entire prompt and target sequence in parallel during training. Without a lower-triangular mask, earlier positions would read future target tokens directly, collapsing validation loss during training while failing completely at sequential inference time.",
          callout: "Upper-triangle weights drop to exact zero when causal masking is active."
        }
      ],
      visibleControls: ["view", "causalMask", "useSqrtScale"],
      visibleLayers: ["attention"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Setting upper-triangle attention scores where $j > i$ to $-\\infty$ before softmax forces future probabilities to exact zero, preserving valid autoregressive generation.",
      takeaway: "Causal masks are mandatory for autoregressive generative models.",
      goal: {
        prompt: "Enable Causal Masking in the Attention view.",
        check: (sim: LabL1Sim) => sim.view === "attention" && sim.causalMask,
        progressText: (sim: LabL1Sim) =>
          `Causal Mask = ${sim.causalMask ? "Masked" : "Unmasked"}`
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
        explanation:
          "Causal masking blocks attention to future tokens, preserving valid left-to-right autoregressive conditioning."
      }
    },
    {
      id: "step-3",
      title: "Stabilizing Deep Decoders with Pre-RMSNorm & SwiGLU",
      body: "Switch to the RMSNorm & SwiGLU view starting at depth $L = 32$ with Post-LN and standard $4d$ ReLU. On the left, the red Post-LN gradient norm collapses toward zero at early layers while the blue Pre-RMSNorm curve stays near unit scale. On the right, ReLU kills over a third of hidden units under negative bias. Switch Residual Norm to Pre-RMSNorm and FFN Gating to SwiGLU.",
      tryPrompt:
        "Switch Residual Norm to Pre-RMSNorm and enable SwiGLU gating in the RMSNorm & SwiGLU view.",
      presetPatch: {
        view: "norm_swiglu",
        depthL: 32,
        normMode: "post_ln",
        useSwiGlu: false
      },
      bridgePages: [
        {
          id: "bridge-3-norm",
          kicker: "Modern Decoder Stack",
          title: "Why Pre-RMSNorm and SwiGLU Unlock Deep Scaling",
          body: "In a Post-LN residual block, every layer divides the combined residual stream by its standard deviation, multiplying backward Jacobians by contraction factors below one at each step. Moving RMSNorm inside the residual branch leaves an unattenuated identity shortcut, while SwiGLU bilinear gating removes ReLU dead zones at matched parameter count.",
          callout:
            "Pre-RMSNorm keeps deep gradient distortion low while SwiGLU eliminates dead FFN units."
        }
      ],
      visibleControls: ["view", "depthL", "normMode", "useSwiGlu"],
      visibleLayers: ["norm_swiglu"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Pre-RMSNorm preserves a clean residual identity path that prevents gradient vanishing across depth $L$, while SwiGLU bilinear gating keeps negative-region gradients smooth and active.",
      takeaway:
        "Pre-RMSNorm and parameter-matched SwiGLU stabilize deep decoder training without sacrificing capacity.",
      goal: {
        prompt:
          "Select Pre-RMSNorm and enable SwiGLU gating in the RMSNorm & SwiGLU view.",
        check: (sim: LabL1Sim) =>
          sim.view === "norm_swiglu" && sim.normMode === "pre_rms" && sim.useSwiGlu,
        progressText: (sim: LabL1Sim) =>
          `Norm = ${sim.normMode === "pre_rms" ? "Pre-RMSNorm" : "Post-LN"}, FFN = ${
            sim.useSwiGlu ? "SwiGLU" : "ReLU"
          }`
      },
      formalization: {
        label: "Pre-RMSNorm Residual & SwiGLU Block",
        formula:
          "x_{l} = x_{l-1} + F_l(\\text{RMSNorm}(x_{l-1})), \\quad \\text{SwiGLU}(u) = (uW_1 \\odot \\text{silu}(uW_3))W_2",
        citations: ["vaswani2017attention"]
      },
      microCheck: {
        question:
          "Why does Pre-RMSNorm maintain healthier early-layer gradients than Post-LN in deep decoders?",
        options: [
          "Pre-RMSNorm keeps an unimpeded identity shortcut on the residual stream across layers",
          "Pre-RMSNorm drops all residual connections after layer 8",
          "Post-LN replaces dot-product attention with convolutions",
          "Pre-RMSNorm forces all FFN hidden activations to zero"
        ],
        correctIndex: 0,
        explanation:
          "Because normalization sits on the sub-branch rather than the residual spine, the backward Jacobian retains a clean identity term across all $L$ blocks."
      }
    },
    {
      id: "step-4",
      title: "Verifying RoPE Relative-Position Invariance",
      body: "Switch to the RoPE & GQA view. The left panel plots rotated query and key vectors $q$ and $k$ at positions $m$ and $n$, alongside their $+5$ shifted counterparts. Advance RoPE position $m$ to $5$ or higher and confirm that the relative invariance error stays below $10^{-12}$, demonstrating that rotary inner products depend strictly on relative offset $(m - n)$.",
      tryPrompt: "Set RoPE Position m to 5 or higher in the RoPE & GQA view.",
      presetPatch: {
        view: "rope_gqa",
        ropePosM: 1,
        ropePosN: 1,
        numKvHeads: 8,
        seqLen: 4096
      },
      bridgePages: [
        {
          id: "bridge-4a",
          kicker: "Rotary Invariance",
          title: "Relative Position Encoding in Complex Planes",
          body: "Instead of adding a fixed table of learned vectors to token embeddings, RoPE pairs adjacent channels into 2D planes and rotates each pair by an angle proportional to token index $m$. Because 2D rotations compose additively, the inner product between rotated query and key vectors isolates the exact offset $(m - n)$.",
          callout: "Watch shifted dashed vectors keep identical dot products under constant offset."
        },
        {
          id: "bridge-4b",
          kicker: "Verification",
          title: "Checking Numerical Invariance Error",
          body: "Across any shift of both query and key positions by the same step, floating-point rotation preserves inner product alignment down to machine precision below $10^{-12}$. This mathematical invariance lets decoders generalize smoothly to longer relative distances at inference time.",
          callout: "Notice how rotation matrices preserve dot-product values across position shifts."
        }
      ],
      visibleControls: ["view", "ropePosM", "numKvHeads", "seqLen"],
      visibleLayers: ["rope_gqa"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Rotating query and key pairs by angles $m\\theta_i$ and $n\\theta_i$ makes $\\langle R_m q, R_n k \\rangle$ depend exclusively on $(m - n)$, giving exact relative position invariance.",
      takeaway:
        "RoPE encodes relative token distances without trainable position embedding tables.",
      goal: {
        prompt: "Set RoPE Position m to 5 or higher in the RoPE & GQA view.",
        check: (sim: LabL1Sim) => sim.view === "rope_gqa" && sim.ropePosM >= 5,
        progressText: (sim: LabL1Sim) => `RoPE position m = ${sim.ropePosM} (target >= 5)`
      },
      formalization: {
        label: "Rotary Embedding Dot Product",
        formula:
          "\\langle R_m q, R_n k \\rangle = \\text{Re}\\left[(q e^{im\\theta})(k e^{in\\theta})^*\\right] = \\text{Re}\\left[qk^* e^{i(m-n)\\theta}\\right]",
        citations: ["su2024rope"]
      },
      microCheck: {
        question:
          "Why is RoPE preferred over learned absolute position embeddings in modern LLMs?",
        options: [
          "It uses zero parameters and naturally preserves relative distance invariance for sequence length extrapolation",
          "It eliminates the need for attention queries",
          "It speeds up matrix multiplications by 10x",
          "It removes the need for KV caching"
        ],
        correctIndex: 0,
        explanation:
          "RoPE is parameter-free and encodes relative distances directly via rotation angles, supporting strong length generalization."
      }
    },
    {
      id: "step-5",
      title: "Compressing KV-Cache Footprint via GQA",
      body: "In the right panel of the RoPE & GQA view, compare the KV-cache memory bar of 32-head Multi-Head Attention (MHA) against Grouped-Query Attention (GQA). Starting from 32 KV heads, reduce KV Heads to 8 or 1 (MQA) and watch the KV compression ratio climb to $4\\times$ or $32\\times$, saving gigabytes of inference memory bandwidth.",
      tryPrompt:
        "Reduce KV Heads from 32 down to 8 or 1 to compress the KV-cache footprint.",
      presetPatch: { view: "rope_gqa", numKvHeads: 32, seqLen: 8192 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Memory Bandwidth",
          title: "Slashing Autoregressive KV-Cache Bandwidth",
          body: "During token-by-token decoding, GPU arithmetic units sit idle waiting to stream cached Key and Value tensors from high-bandwidth memory. By sharing each Key and Value head across a group of four or eight query heads, GQA cuts memory traffic proportionally while preserving MHA accuracy.",
          callout: "Watch KV compression exceed 4x as KV head count decreases."
        }
      ],
      visibleControls: ["view", "numKvHeads", "seqLen", "ropePosM"],
      visibleLayers: ["rope_gqa"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "Sharing each KV head across groups of query heads cuts KV-cache capacity and memory bandwidth linearly with head ratio while retaining multi-head query expressivity.",
      takeaway:
        "Grouped-Query Attention balances memory bandwidth efficiency and model quality in frontier LLMs.",
      goal: {
        prompt: "Reduce KV Heads to 8 or fewer in the RoPE & GQA view.",
        check: (sim: LabL1Sim) => sim.view === "rope_gqa" && sim.numKvHeads <= 8,
        progressText: (sim: LabL1Sim) => `KV Heads = ${sim.numKvHeads} (target <= 8)`
      },
      formalization: {
        label: "Grouped-Query Attention Compression",
        formula: "\\text{Compression Ratio} = \\frac{h_q}{h_{kv}}",
        citations: ["ainslie2023gqa"]
      },
      microCheck: {
        question:
          "What is the main benefit of Grouped-Query Attention (GQA) over standard Multi-Head Attention?",
        options: [
          "It increases training sequence length infinitely",
          "It significantly reduces KV-cache memory footprint and bandwidth bottlenecks during inference",
          "It removes the softmax operation entirely",
          "It doubles the number of query heads"
        ],
        correctIndex: 1,
        explanation:
          "GQA shares KV heads across query groups, shrinking KV-cache footprint and speeding up memory-bound decoding."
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
        "To ensure attention weights sum to 1.0 before softmax",
        "To keep dot-product variance at unit scale and prevent softmax gradient saturation in high dimensions",
        "To eliminate the need for query and key projection matrices",
        "To enforce causal autoregressive masking"
      ],
      correctIndex: 1,
      hint: "Consider the variance of a sum of $d_k$ products of independent standard normals.",
      explanation:
        "Dot products of dimension $d_k$ have variance $d_k$; dividing by $\\sqrt{d_k}$ normalizes variance to $1$, preventing softmax saturation."
    },
    {
      id: "quiz-2",
      title: "Causal Masking",
      kicker: "Autoregression",
      question: "How does the causal attention mask prevent future information leakage?",
      options: [
        "By setting upper-triangle attention logits to minus infinity so softmax weights become zero",
        "By deleting future token embeddings from the input tensor",
        "By multiplying value vectors by zero",
        "By reversing the token sequence order"
      ],
      correctIndex: 0,
      hint: "Consider what $-\\infty$ evaluates to inside the exponential of a softmax.",
      explanation:
        "Setting future scores ($j > i$) to $-\\infty$ forces their softmax attention weights to exact zero, blocking future context."
    },
    {
      id: "quiz-3",
      title: "Pre-RMSNorm & SwiGLU",
      kicker: "Modern Decoder",
      question:
        "How do Pre-RMSNorm and SwiGLU improve deep Transformer decoders compared with Post-LN and $4d$ ReLU?",
      options: [
        "They remove all residual connections and attention projections",
        "They reduce model depth to a single layer",
        "Pre-RMSNorm keeps a clean residual gradient highway across depth while SwiGLU avoids dead neurons via smooth gating",
        "They eliminate rotary position embeddings"
      ],
      correctIndex: 2,
      hint: "Think about residual identity paths and the gated product $(xW_1 \\odot \\text{silu}(xW_3))W_2$.",
      explanation:
        "Pre-RMSNorm avoids repeated residual norm contractions across depth $L$, and parameter-matched $8d/3$ SwiGLU prevents hard-zero dead FFN units."
    },
    {
      id: "quiz-4",
      title: "RoPE Invariance",
      kicker: "Relative Position",
      question: "Why does RoPE achieve relative position invariance in dot products?",
      options: [
        "Because absolute positions are added directly to token embeddings",
        "Because rotation in complex 2D planes combines angles so inner products depend only on the difference m - n",
        "Because it clips position indices to a maximum length of 2048",
        "Because it discards magnitude information entirely"
      ],
      correctIndex: 1,
      hint: "Remember complex exponent algebra: $e^{im\\theta} e^{-in\\theta} = e^{i(m-n)\\theta}$.",
      explanation:
        "Rotary matrix multiplication cancels common absolute offsets, making the inner product depend solely on relative distance $(m - n)$."
    },
    {
      id: "quiz-5",
      title: "GQA Compression",
      kicker: "KV-Cache",
      question:
        "In GQA with 32 query heads and 8 KV heads, what is the KV-cache compression ratio relative to MHA?",
      options: ["1x (no compression)", "8x compression", "32x compression", "4x compression"],
      correctIndex: 3,
      hint: "Divide the query head count by the shared KV head count: $32 / 8$.",
      explanation:
        "Using 8 KV heads instead of 32 reduces the KV-cache footprint by a factor of $32 / 8 = 4\\times$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Attention Is All You Need",
      category: "theory",
      markdown:
        "Vaswani et al. (2017) introduced scaled dot-product attention and multi-head self-attention [@vaswani2017attention], dividing logits by $\\sqrt{d_k}$ to preserve healthy softmax gradients as head width grows.",
      formula: "\\text{Attention}(Q,K,V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-2",
      title: "RoPE: Rotary Position Embedding",
      category: "architecture",
      markdown:
        "Su et al. (2024) formulated Rotary Position Embedding [@su2024rope], rotating query and key subspaces by position-dependent angles so inner products encode exact relative distances $(m - n)$.",
      formula: "R_{\\Theta, m}^d = \\text{diag}\\left(R_1, R_2, \\dots, R_{d/2}\\right)",
      citations: ["su2024rope"]
    },
    {
      id: "dd-3",
      title: "GQA: Training Generalized Multi-Query Transformer Models",
      category: "systems",
      markdown:
        "Ainslie et al. (2023) introduced Grouped-Query Attention [@ainslie2023gqa], interpolating between Multi-Head Attention and Multi-Query Attention to recover MHA quality while matching MQA KV-cache efficiency.",
      formula: "\\text{KV Compression} = \\frac{H_Q}{H_{KV}}",
      citations: ["ainslie2023gqa"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL1Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const { trackX, trackW, handleY } = getTrackBounds(panels.left, state.sim.view);
    let t = 0.5;
    let label = "drag param";
    if (state.sim.view === "attention") {
      t = clamp((state.sim.headDim - 16) / (128 - 16), 0, 1);
      label = `head dim: ${state.sim.headDim}`;
    } else if (state.sim.view === "norm_swiglu") {
      t = clamp((state.sim.depthL - 4) / (64 - 4), 0, 1);
      label = `depth: ${state.sim.depthL}L`;
    } else {
      t = clamp(state.sim.ropePosM / 8, 0, 1);
      label = `RoPE m: ${state.sim.ropePosM}`;
    }
    return [
      {
        id: "sim-handle",
        x: trackX + t * trackW,
        y: handleY,
        radius: 10,
        label
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL1Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const { trackX, trackW } = getTrackBounds(panels.left, sim.view);
    const t = clamp((pointer.x - trackX) / trackW, 0, 1);

    if (sim.view === "attention") {
      const nextHeadDim = clamp(16 + Math.round(t * 7) * 16, 16, 128);
      sim.headDim = nextHeadDim;
      pointer.setParam?.("headDim", nextHeadDim);
    } else if (sim.view === "norm_swiglu") {
      const nextDepth = clamp(4 + Math.round(t * 15) * 4, 4, 64);
      sim.depthL = nextDepth;
      pointer.setParam?.("depthL", nextDepth);
    } else {
      const nextPosM = clamp(Math.round(t * 8), 0, 8);
      sim.ropePosM = nextPosM;
      pointer.setParam?.("ropePosM", nextPosM);
    }
    sim.lastParamsKey = buildParamsKey(sim);
  },

  getHud: (sim: LabL1Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "norm_swiglu") {
      const normRes = computeNormAndSwiGluDiagnostics({
        depthL: sim.depthL,
        normMode: sim.normMode,
        useSwiGlu: sim.useSwiGlu
      });
      return [
        {
          label: "Norm Mode",
          value: sim.normMode === "pre_rms" ? "Pre-RMSNorm" : "Post-LN",
          tone: sim.normMode === "pre_rms" ? "blue" : "red"
        },
        { label: "Decoder Depth", value: `${sim.depthL}L`, tone: "ink" },
        {
          label: "Grad Distortion",
          value: `${normRes.activeDistortionRatio.toFixed(1)}x`,
          tone: normRes.activeDistortionRatio < 4 ? "green" : "orange"
        },
        {
          label: "Dead FFN Units",
          value: `${(normRes.activeDeadFrac * 100).toFixed(1)}%`,
          tone: sim.useSwiGlu ? "green" : "amber"
        }
      ];
    }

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
        { label: "Head Dimension", value: String(sim.headDim), tone: "blue" },
        {
          label: "Sqrt Scaling",
          value: sim.useSqrtScale ? "On" : "Off",
          tone: sim.useSqrtScale ? "green" : "red"
        },
        { label: "Causal Mask", value: sim.causalMask ? "Active" : "Off", tone: "purple" },
        { label: "Entropy", value: res.attentionEntropy.toFixed(2), tone: "ink" }
      ];
    }

    return [
      { label: "RoPE Position m", value: String(sim.ropePosM), tone: "blue" },
      { label: "KV Heads", value: String(sim.numKvHeads), tone: "purple" },
      { label: "KV Compression", value: `${res.kvCompressionRatio.toFixed(1)}x`, tone: "green" },
      {
        label: "Invariance Error",
        value: res.ropeInvarianceError < 1e-12 ? "<1e-12" : res.ropeInvarianceError.toExponential(1),
        tone: "orange"
      }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL1Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    if (sim.view === "attention") {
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

      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Causal Attention Weights",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Softmax Entropy & Logit Variance",
        undefined,
        PALETTE.purple
      );
      const isLeftCompact = left.w < 260 || left.h < 185;
      const isRightCompact = right.w < 260 || right.h < 185;

      // Left panel: 5x5 attention heatmap clipped inside left
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { trackX, trackW, handleY, sideMounted } = getTrackBounds(panels.left, "attention");
      const T = res.tokenLabels.length;
      const topPad = isLeftCompact ? 20 : 26;
      const botPad = sideMounted ? 6 : 38; // room for drag track + pill label when bottom-mounted
      const leftPad = isLeftCompact ? 36 : 48;
      const rightLimit = sideMounted ? trackX - 24 : left.x + left.w - 12;
      const availW = Math.max(50, rightLimit - (left.x + leftPad));
      const availH = Math.max(36, left.h - topPad - botPad);
      const cellSz = Math.min(availW / T, availH / T);
      const gridW = cellSz * T;
      const gridX = sideMounted
        ? left.x + leftPad
        : left.x + leftPad + Math.max(0, (availW - gridW) * 0.5);
      const gridY = left.y + topPad + Math.max(0, (availH - gridW) * 0.5);

      const rowFontPx = cellSz < 16 ? 7 : isLeftCompact ? 8.5 : 10;
      const staggerCols = cellSz < 21;
      const colFontPx = cellSz < 18 ? 6.5 : cellSz < 26 ? 7.5 : cellSz < 36 ? 8.5 : 10;

      for (let i = 0; i < T; i++) {
        const rawTok = res.tokenLabels[i];
        const rowLabel = cellSz < 28 && rawTok === "grasps" ? "grasp" : rawTok;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = `${rowFontPx}px sans-serif`;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(rowLabel, gridX - 5, gridY + i * cellSz + cellSz * 0.5);

        // Compact non-colliding column headers (staggered 2-tier when cellSz < 21)
        let colLabel = rawTok;
        if (cellSz < 32) {
          colLabel = rawTok === "grasps" ? "grp" : rawTok;
        } else if (cellSz < 44) {
          colLabel = rawTok === "grasps" ? "grasp" : rawTok;
        }
        const maxColW = staggerCols ? cellSz * 1.85 - 3 : cellSz - 3;
        let chosenColPx = colFontPx;
        ctx.font = `${chosenColPx}px sans-serif`;
        while (chosenColPx > 5.8 && ctx.measureText(colLabel).width > maxColW) {
          chosenColPx -= 0.5;
          ctx.font = `${chosenColPx}px sans-serif`;
        }
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        const colY = staggerCols ? (i % 2 === 0 ? gridY - 9 : gridY - 1) : gridY - 3;
        ctx.fillText(colLabel, gridX + i * cellSz + cellSz * 0.5, colY);

        for (let j = 0; j < T; j++) {
          const w = res.attnWeights[i][j];
          const cx = gridX + j * cellSz;
          const cy = gridY + i * cellSz;

          ctx.fillStyle = `rgba(37, 99, 235, ${Math.max(0.05, w)})`;
          ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);

          if (cellSz >= 25) {
            ctx.fillStyle = w > 0.5 ? "#ffffff" : PALETTE.ink;
            ctx.font = `${cellSz < 32 ? 8 : 9.5}px sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(w.toFixed(2), cx + cellSz * 0.5, cy + cellSz * 0.5);
          }
        }
      }

      // Subtle slider track behind sim-handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX, handleY);
      ctx.lineTo(trackX + trackW, handleY);
      ctx.stroke();
      ctx.restore();

      // Right panel: Entropy & logit variance bars clipped inside right
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(80, right.w - 24);
      const padTop = isRightCompact ? 12 : 20;
      const rowStep = clamp(Math.floor((right.h - padTop - 28) / 2), 26, 56);
      const barH = clamp(Math.floor(rowStep * 0.34), 8, 14);
      let ry = right.y + padTop;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Attention Entropy: ${res.attentionEntropy.toFixed(2)}`, rx, ry);
      const entW = clamp((res.attentionEntropy / 2.0) * rw, 4, rw);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 5, rw, barH);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry + 5, entW, barH);
      ry += rowStep;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Logit Variance: ${res.logitVariance.toFixed(2)}`, rx, ry);
      const varW = clamp((res.logitVariance / 128.0) * rw, 4, rw);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 5, rw, barH);
      ctx.fillStyle = PALETTE.amber;
      ctx.fillRect(rx, ry + 5, varW, barH);
      ry += rowStep;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      const footerLine1 = `Head Dim: ${sim.headDim} | Sqrt Scale: ${sim.useSqrtScale ? "On" : "Off"}`;
      const footerLine2 = `Causal Mask: ${sim.causalMask ? "Enabled" : "Disabled"}`;
      if (ry + 4 <= right.y + right.h) {
        ctx.fillText(footerLine1, rx, Math.min(ry, right.y + right.h - 14));
      }
      if (ry + 18 <= right.y + right.h) {
        ctx.fillText(footerLine2, rx, Math.min(ry + 14, right.y + right.h - 2));
      }
      ctx.restore();
    } else if (sim.view === "norm_swiglu") {
      const normRes = computeNormAndSwiGluDiagnostics({
        depthL: sim.depthL,
        normMode: sim.normMode,
        useSwiGlu: sim.useSwiGlu
      });

      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `Residual Gradients (Depth ${sim.depthL}L)`,
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "SwiGLU Gating vs ReLU Distribution",
        undefined,
        PALETTE.purple
      );
      const isLeftCompact = left.w < 260 || left.h < 185;
      const isRightCompact = right.w < 260 || right.h < 185;

      // Left panel: Pre-RMSNorm vs Post-LN gradient norm across depth
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const plotX = left.x + (isLeftCompact ? 34 : 42);
      const plotY = left.y + (isLeftCompact ? 18 : 24);
      const plotW = Math.max(60, left.w - (isLeftCompact ? 44 : 56));
      const plotH = Math.max(40, left.h - (isLeftCompact ? 62 : 76));

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const trace = normRes.layerTrace;
      if (trace.length > 1) {
        const allNorms = trace.flatMap((pt) => [pt.preRmsGradNorm, pt.postLnGradNorm]);
        const maxG = Math.max(1.25, ...allNorms) * 1.12;
        const minG = 0;

        ctx.save();
        ctx.beginPath();
        ctx.rect(plotX, plotY, plotW, plotH);
        ctx.clip();

        // Unit gradient reference line at 1.0
        const yOne = plotY + plotH - ((1.0 - minG) / (maxG - minG)) * plotH;
        ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(plotX, yOne);
        ctx.lineTo(plotX + plotW, yOne);
        ctx.stroke();
        ctx.setLineDash([]);

        const drawGradSeries = (
          getter: (pt: (typeof trace)[number]) => number,
          color: string,
          active: boolean
        ) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = active ? 2.5 : 1.6;
          ctx.setLineDash(active ? [] : [4, 3]);
          ctx.beginPath();
          for (let i = 0; i < trace.length; i++) {
            const px = plotX + (i / (trace.length - 1)) * plotW;
            const py = plotY + plotH - ((getter(trace[i]) - minG) / (maxG - minG)) * plotH;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
          ctx.setLineDash([]);

          if (active) {
            const firstY = plotY + plotH - ((getter(trace[0]) - minG) / (maxG - minG)) * plotH;
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(plotX + 2, firstY, 3.5, 0, Math.PI * 2);
            ctx.fill();
          }
        };

        // Draw inactive first, active on top
        if (sim.normMode === "pre_rms") {
          drawGradSeries((pt) => pt.postLnGradNorm, PALETTE.red, false);
          drawGradSeries((pt) => pt.preRmsGradNorm, PALETTE.blue, true);
        } else {
          drawGradSeries((pt) => pt.preRmsGradNorm, PALETTE.blue, false);
          drawGradSeries((pt) => pt.postLnGradNorm, PALETTE.red, true);
        }
        ctx.restore();

        // Legend & axis annotations inside left panel
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.font = isLeftCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText("Pre-RMSNorm", plotX, plotY - 5);
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText("vs", plotX + (isLeftCompact ? 58 : 66), plotY - 5);
        ctx.fillStyle = PALETTE.red;
        ctx.fillText("Post-LN", plotX + (isLeftCompact ? 70 : 80), plotY - 5);

        ctx.textAlign = "right";
        ctx.fillStyle = sim.normMode === "pre_rms" ? PALETTE.blue : PALETTE.red;
        ctx.fillText(
          `Distortion: ${normRes.activeDistortionRatio.toFixed(1)}x`,
          plotX + plotW,
          plotY - 5
        );

        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(maxG.toFixed(1), plotX - 4, plotY + 7);
        ctx.fillText("0.0", plotX - 4, plotY + plotH);

        ctx.textAlign = "left";
        ctx.fillText("Layer 1", plotX, plotY + plotH + 11);
        ctx.textAlign = "right";
        ctx.fillText(`Layer ${sim.depthL}`, plotX + plotW, plotY + plotH + 11);
      }

      const { trackX, trackW, handleY } = getTrackBounds(panels.left);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX, handleY);
      ctx.lineTo(trackX + trackW, handleY);
      ctx.stroke();
      ctx.restore();

      // Right panel: SwiGLU vs ReLU/GELU activation distribution + dead-unit bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(80, right.w - 24);
      const curveTop = right.y + (isRightCompact ? 16 : 22);
      const barsNeedH = isRightCompact ? 50 : 68;
      const curveH = clamp(right.h - (curveTop - right.y) - barsNeedH - 12, 36, 130);

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(rx, curveTop, rw, curveH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, curveTop, rw, curveH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rx, curveTop, rw, curveH);
      ctx.clip();

      const xMin = -3.0;
      const xMax = 3.0;
      const negBias = -0.75;
      const zeroX = rx + ((0 - xMin) / (xMax - xMin)) * rw;
      const baseZeroY = curveTop + curveH * 0.72;

      // Shaded negative-bias Gaussian pre-activation density
      ctx.fillStyle = "rgba(227, 73, 72, 0.10)";
      ctx.fillRect(rx, curveTop, zeroX - rx, curveH);

      ctx.fillStyle = "rgba(98, 80, 214, 0.10)";
      ctx.beginPath();
      ctx.moveTo(rx, curveTop + curveH);
      for (let i = 0; i <= 48; i++) {
        const xv = xMin + (i / 48) * (xMax - xMin);
        const z = xv - negBias;
        const pdf = Math.exp(-0.5 * z * z);
        const px = rx + (i / 48) * rw;
        const py = curveTop + curveH - pdf * (curveH * 0.78);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(rx + rw, curveTop + curveH);
      ctx.closePath();
      ctx.fill();

      // Zero axes inside plot
      ctx.strokeStyle = "rgba(100, 116, 139, 0.3)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rx, baseZeroY);
      ctx.lineTo(rx + rw, baseZeroY);
      ctx.moveTo(zeroX, curveTop);
      ctx.lineTo(zeroX, curveTop + curveH);
      ctx.stroke();

      const plotActCurve = (
        fn: (x: number) => number,
        color: string,
        lineWidth: number,
        dashed: boolean
      ) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.setLineDash(dashed ? [4, 3] : []);
        ctx.beginPath();
        for (let i = 0; i <= 60; i++) {
          const xv = xMin + (i / 60) * (xMax - xMin);
          const yv = fn(xv);
          const px = rx + (i / 60) * rw;
          const py = baseZeroY - (yv / 3.2) * (curveH * 0.65);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };

      const geluFn = (x: number) =>
        0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
      const reluFn = (x: number) => Math.max(0, x);
      const swigluFn = (x: number) => {
        const silu = x / (1 + Math.exp(-x));
        return silu * (0.85 * x + 0.35);
      };

      plotActCurve(geluFn, PALETTE.mute, 1.2, true);
      if (sim.useSwiGlu) {
        plotActCurve(reluFn, PALETTE.red, 1.5, true);
        plotActCurve(swigluFn, PALETTE.green, 2.4, false);
      } else {
        plotActCurve(swigluFn, PALETTE.green, 1.5, true);
        plotActCurve(reluFn, PALETTE.red, 2.4, false);
      }
      ctx.restore();

      // Curve header legend
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("SwiGLU", rx, curveTop - 4);
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("ReLU", rx + (isRightCompact ? 42 : 48), curveTop - 4);
      ctx.fillStyle = PALETTE.mute;
      ctx.fillText("GELU", rx + (isRightCompact ? 72 : 82), curveTop - 4);

      // Dead-unit bars below curve
      let by = curveTop + curveH + (isRightCompact ? 13 : 16);
      const availBarsH = Math.max(28, right.y + right.h - by - 12);
      const rowStep = clamp(Math.floor(availBarsH / 2), 16, 26);
      const barH = clamp(Math.floor(rowStep * 0.38), 6, 10);

      const drawDeadBar = (label: string, frac: number, color: string, yPos: number) => {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillText(`${label}: ${(frac * 100).toFixed(1)}% dead`, rx, yPos);
        const bw = clamp(frac * rw, 3, rw);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, yPos + 3, rw, barH);
        ctx.fillStyle = color;
        ctx.fillRect(rx, yPos + 3, bw, barH);
      };

      drawDeadBar(
        "SwiGLU (8d/3)",
        normRes.swigluDeadFrac,
        sim.useSwiGlu ? PALETTE.green : PALETTE.mute,
        by
      );
      by += rowStep;
      drawDeadBar(
        "ReLU (4d)",
        normRes.reluDeadFrac,
        sim.useSwiGlu ? PALETTE.amber : PALETTE.red,
        by
      );
      by += rowStep;

      if (by + 4 <= right.y + right.h) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillText(
          `Matched Params: ${normRes.swigluParamCount.toLocaleString()} | Dead: ${(
            normRes.activeDeadFrac * 100
          ).toFixed(1)}%`,
          rx,
          Math.min(by, right.y + right.h - 2)
        );
      }
      ctx.restore();
    } else {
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

      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "RoPE Complex-Plane Rotation",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "KV-Cache Footprint & Compression",
        undefined,
        PALETTE.purple
      );
      const isLeftCompact = left.w < 260 || left.h < 185;
      const isRightCompact = right.w < 260 || right.h < 185;

      // Left panel: 2D rotation vectors q, k and +5 shifted qShift, kShift
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { trackX, trackW, handleY, sideMounted } = getTrackBounds(panels.left, "rope_gqa");
      const legendW = isLeftCompact ? 64 : 74;
      const rightLimit = sideMounted ? trackX - 18 : left.x + left.w - 6;
      const circleAvailW = Math.max(52, rightLimit - (left.x + legendW) - 8);
      const circleAvailH = Math.max(48, left.h - (sideMounted ? 12 : 32));
      const unitR = Math.min(circleAvailW * 0.42, circleAvailH * 0.42);
      const cx = left.x + legendW + circleAvailW * 0.5;
      const cy = left.y + Math.max(unitR + 6, (left.h - (sideMounted ? 4 : 22)) * 0.5);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, unitR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = "rgba(100, 116, 139, 0.25)";
      ctx.beginPath();
      ctx.moveTo(cx - unitR - 6, cy);
      ctx.lineTo(cx + unitR + 6, cy);
      ctx.moveTo(cx, cy - unitR - 6);
      ctx.lineTo(cx, cy + unitR + 6);
      ctx.stroke();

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
      ctx.font = isLeftCompact ? "9px sans-serif" : "10px sans-serif";
      const legendStartY = left.y + (left.h < 82 ? 12 : 16);
      const legendStepY = left.h < 82 ? 11 : isLeftCompact ? 13 : 16;
      legendItems.forEach((it, idx) => {
        const ly = legendStartY + idx * legendStepY;
        ctx.fillStyle = it.color;
        ctx.fillRect(left.x + 8, ly - 6, 10, 3);
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(it.text, left.x + 22, ly - 2);
      });

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isLeftCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillText(
        `Err: ${
          res.ropeInvarianceError < 1e-12 ? "<1e-12" : res.ropeInvarianceError.toExponential(1)
        }`,
        left.x + 8,
        legendStartY + legendItems.length * legendStepY + (left.h < 82 ? 1 : 4)
      );

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX, handleY);
      ctx.lineTo(trackX + trackW, handleY);
      ctx.stroke();
      ctx.restore();

      // Right panel: KV Cache horizontal bars + metrics
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(80, right.w - 24);
      const padTop = isRightCompact ? 12 : 20;
      const rowStep = clamp(Math.floor((right.h - padTop - 28) / 2), 26, 48);
      const barH = clamp(Math.floor(rowStep * 0.34), 8, 14);
      let ry = right.y + padTop;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`KV Compression Ratio: ${res.kvCompressionRatio.toFixed(1)}x`, rx, ry);
      ry += isRightCompact ? 15 : 22;

      const maxMiB = Math.max(1024, res.mhaBaselineMiB);
      const mhaW = clamp((res.mhaBaselineMiB / maxMiB) * rw, 4, rw);
      const gqaW = clamp((res.kvCacheMiB / maxMiB) * rw, 4, rw);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`MHA Baseline (32 KV): ${res.mhaBaselineMiB.toFixed(0)} MiB`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ctx.fillStyle = PALETTE.amber;
      ctx.fillRect(rx, ry + 4, mhaW, barH);
      ry += rowStep;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`GQA Cache (${sim.numKvHeads} KV): ${res.kvCacheMiB.toFixed(0)} MiB`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 4, rw, barH);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry + 4, gqaW, barH);
      ry += rowStep;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 2 <= right.y + right.h) {
        ctx.fillText(
          `Seq Length: ${sim.seqLen} | Saved: ${(res.mhaBaselineMiB - res.kvCacheMiB).toFixed(0)} MiB`,
          rx,
          Math.min(ry, right.y + right.h - 4)
        );
      }
      ctx.restore();
    }

    const handles = labL1TransformerRopeGqa.getHandles
      ? labL1TransformerRopeGqa.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        labelOffsetY: -22,
        bounds: panels.left
      });
    }
  },

  Inspector: LabL1Inspector
};
