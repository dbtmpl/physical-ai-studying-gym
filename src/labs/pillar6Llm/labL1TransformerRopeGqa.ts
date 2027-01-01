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
        { label: "16", value: "16" },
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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Transformers, RoPE & GQA",
      body: "Modern large language models power chatbots, code assistants, and robot planners, all built from one core blueprint: the decoder Transformer. In this lab, you will open the hood on that blueprint and explore how tokens route information, how deep stacks keep gradients healthy, how word order enters via rotations, and how inference engines shrink memory.",
      callout: "Explore scaled dot-product attention entropy, causal masking, Pre-RMSNorm residual stability, SwiGLU gating, rotary position embeddings, and grouped-query KV-cache compression.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Dot-Product Routing",
      title: "How Cup Finds Red Without Saturating Softmax",
      body: "Start with one concrete puzzle: reading \"The arm grasps red cup\", how does \"cup\" figure out that \"red\" describes it? Each word creates three short vectors: what it is looking for (a **query** $q$), what it advertises to others (a **key** $k$), and what content it carries (a **value** $v$). Comparing every query against every key by a dot product gives raw similarity scores called **logits**, and **softmax** turns each row into weights that add up to `1.00`. On the left, the 5x5 blue grid shows those weights above a head-width handle; on the right, bars track blue **Attention Entropy** (`0.22`, how spread out the weights are) and amber **Logit Variance** (`151.92`).\n\nNotice why this first screen looks broken. Each vector has $d_k = 128$ entries (the **head dimension**). Adding 128 independent unit-variance products inflates raw score spread to $\\mathrm{Var}(q^\\top k) = d_k$, a pure arithmetic artifact rather than a stronger match. Those huge scores push softmax into winner-take-all spikes, collapsing \"cup\" onto \"red\" (`1.00`) and flattening learning gradients. Dividing by $\\sqrt{d_k}$ packs this fix into $\\mathrm{Attention}(Q,K,V) = \\mathrm{softmax}(QK^\\top / \\sqrt{d_k})V$: at $d_k = 1$ nothing changes, while at $d_k = 128$ it restores unit variance. Next, we see why half of the grid sits at exact zero.",
      callout:
        "Unscaled dot products grow in variance with head dimension $d_k$, collapsing softmax weights and flattening gradients until we divide by $\\sqrt{d_k}$.",
      presetPatch: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Prediction",
      title: "Causal Masking for Parallel Training",
      body: "Slide 1 showed how dividing raw scores by $\\sqrt{d_k}$ restores healthy, spread-out attention weights across a sentence. Now look closely at the left 5x5 grid: every cell above the main diagonal sits at exact `0.00`, even though every word has a query and a key. Why is the upper-right triangle completely blank?\n\nLanguage models write text one word at a time from left to right, predicting each next token using only past words (called **autoregressive generation**). During training, however, GPUs score all five words at once in one parallel matrix multiply so hardware stays fast. Without a barrier, row \"The\" could peek ahead at \"grasps\", \"red\", and \"cup\", cheating on training loss and failing during real generation.\n\nA naive fix is setting future scores to `0` before softmax. That breaks because $\\exp(0) = 1$, which still gives future words positive weight! Instead, we add a **causal mask** $M$ where allowed past entries ($j \\le i$) get `0` and forbidden future entries ($j > i$) get $-\\infty$, giving $\\mathrm{softmax}(QK^\\top / \\sqrt{d_k} + M)V$. Quick gut check: $\\exp(-\\infty) = 0$, so every upper-right cell becomes exact `0.00`, forcing \"The\" to put `1.00` on itself. Next, we zoom out from one attention layer to see what happens when we stack dozens of blocks tall.",
      callout:
        "Clamping future scores ($j > i$) to $-\\infty$ forces upper-triangle weights to `0.00` so fast parallel training matches left-to-right generation.",
      presetPatch: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: true }
    },
    {
      id: "intro-3",
      kicker: "Deep Residual Flow",
      title: "Pre-RMSNorm vs Post-LN Gradient Stability",
      body: "Slides 1 and 2 examined a single attention layer, yet frontier models stack $L = 32$ or more layers in a tall tower. Picture passing a shared notebook down an assembly line: each worker reads the notebook, jots a small update $F_l$ in the margin, and passes it on. That running sum $x_{l-1}$ is the **residual stream**. To keep numbers from blowing up, each block rescales activations: **LayerNorm (LN)** subtracts the mean and divides by standard deviation, while **RMSNorm** divides purely by root-mean-square size.\n\nWe now switch to the RMSNorm & SwiGLU view. On the left, curves track backward gradient size from Layer 1 to Layer 32 against a dashed `1.0` reference line, with a depth handle below. Older **Post-LN** models normalize right on the main trunk: $x_l = \\mathrm{LN}(x_{l-1} + F_l(x_{l-1}))$ (solid red). Pushing gradients through $L$ trunk normalizations in series shrinks early-layer signals down to `0.28` (`6.0x` distortion).\n\nHow do modern decoders fix that bottleneck? Move normalization onto the side branch: $x_l = x_{l-1} + F_l(\\mathrm{RMSNorm}(x_{l-1}))$ (dashed blue, **Pre-RMSNorm**). Even if a side branch outputs zero, the main trunk still carries an untouched `+ 1` identity highway straight back to Layer 1, keeping every layer above `1.0` (`3.3x` distortion). Next, we inspect the right panel to see how each block transforms features after attention.",
      callout:
        "Placing RMSNorm on the side branch preserves an unattenuated `+ 1` identity highway across all $L$ layers instead of distorting gradients on the main trunk.",
      presetPatch: { view: "norm_swiglu", depthL: 32, normMode: "post_ln", useSwiGlu: false }
    },
    {
      id: "intro-4",
      kicker: "Gated Feed-Forward",
      title: "SwiGLU Bilinear Gating vs ReLU",
      body: "Slide 3 kept backward gradients flowing cleanly down the residual stream. Now focus on the right panel to see what happens right after attention inside every block: the **feed-forward network (FFN)**. An FFN temporarily expands each width-$d$ token vector into a wider hidden space, bends it with a nonlinearity, and projects back to width $d$. The right plot graphs activation output for inputs from `-3` to `+3`, overlaid on a purple bell curve of pre-activations centered at `-0.75`, with dead-unit bars below.\n\nThe classic choice is **ReLU** (dashed red), which uses two width-$4d$ weight matrices ($8d^2$ total weights) and simply clips every negative input to `0`. Because our pre-activations lean negative, ReLU silences `77.1%` of units and kills their learning gradients completely. To fix those dead neurons, modern models add a smooth, learned valve that controls how much signal passes through.\n\nThat gated design is **SwiGLU** (solid green, beside muted dashed **GELU**): $(xW_1 \\odot \\mathrm{silu}(xW_3))W_2$, where $\\odot$ multiplies entries pairwise and $\\mathrm{silu}(u) = u\\sigma(u)$ uses the sigmoid curve $\\sigma(u)$. Gut check: for large positive $u$, $\\sigma(u) \\approx 1$ so $\\mathrm{silu}(u) \\approx u$; for negative $u$, it bends smoothly instead of snapping flat to zero. Shrinking hidden width to $8d/3$ keeps the exact same $8d^2$ parameter budget (`18,432` weights at $d = 48$) while dropping dead units to `0.0%`. Next, we solve word order and inference memory.",
      callout:
        "Parameter-matched $8d/3$ SwiGLU holds the exact same $8d^2$ weight budget as $4d$ ReLU while cutting silenced units from `77.1%` down to `0.0%`.",
      presetPatch: { view: "norm_swiglu", depthL: 24, normMode: "pre_rms", useSwiGlu: true }
    },
    {
      id: "intro-5",
      kicker: "Position & Memory",
      title: "RoPE Rotation and Grouped-Query KV Compression",
      body: "Across Slides 1 through 4, raw attention has one glaring blind spot: it ignores word order, so \"red cup\" and \"cup red\" produce the exact same scores. Think of two clock hands pointing at 12:00 and 3:00. If you rotate the entire clock face forward by five hours, the angle between the hands does not change at all. **Rotary Position Embedding (RoPE)** uses that exact geometry.\n\nRoPE pairs adjacent channels into 2D planes and spins query $q$ at position $m$ by angle $m\\theta_i$ (matrix $R_m$) and key $k$ at position $n$ by $n\\theta_i$ (matrix $R_n$, where $\\theta_i$ is the plane frequency). On the left unit circle, solid blue $q(m)$ and purple $k(n)$ sit beside dashed orange $q'(m+5)$ and amber $k'(n+5)$ shifted five tokens forward. Because $(R_m q)^\\top (R_n k) = q^\\top R_{n-m} k$, shifting both by `+5` cancels identically: when $m = n$, the relative rotation is `0` regardless of where the phrase appears.\n\nOn the right panel (`0` to `4G`, meaning `4096 MiB`), bars compare memory for the **KV cache**, the GPU buffer holding past keys and values so generation never recomputes them. Standard **Multi-Head Attention (MHA)** (amber) keeps one KV head per query ($h_{kv} = h_q$). **Grouped-Query Attention (GQA)** (purple) shares each KV head across a group of queries, shrinking cache size by $h_q / h_{kv}$ (`8.0x` for `4` KV heads across `32` queries, up to `32.0x` for single-head **MQA**). Linking [Lab 0.9](#lab=gpu-roofline-kernels-aoti) and [Lab 5.2](#lab=vlm-to-flow-vla-rtc), next you take the controls to test each mechanism yourself.",
      callout:
        "RoPE encodes exact relative offsets $m - n$ through orthogonal 2D rotations while GQA slashes autoregressive KV-cache memory bandwidth.",
      presetPatch: { view: "rope_gqa", ropePosM: 4, ropePosN: 1, numKvHeads: 4, seqLen: 8192 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Restoring Attention Entropy via Square-Root Scaling",
      body: "You are back in the Attention view at full head dimension $d_k = 128$, where every query and key sums 128 pairwise products. On the right panel, amber **Logit Variance** sits at `151.92`, driving extreme raw scores into softmax so row \"cup\" collapses onto \"red\" (`1.00`) and blue **Attention Entropy** plunges to `0.22` where gradients flatten out.\n\nA junior engineer inspects this saturation and claims that `128`-dimensional heads are simply too wide for softmax, insisting you must shrink head dimension down to `16` to restore balanced attention weights. Test whether you can refute that claim by keeping full head capacity ($d_k = 128$) intact while stabilizing logit variance near `1.0` and recovering healthy attention entropy.",
      tryPrompt:
        "Refute the narrow-head claim by keeping full head width ($d_k = 128$) intact while eliminating softmax saturation and restoring balanced attention entropy.",
      presetPatch: { view: "attention", headDim: 128, useSqrtScale: false, causalMask: true },
      visibleControls: ["view", "headDim", "useSqrtScale", "causalMask"],
      visibleLayers: ["attention"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the narrow-head claim without sacrificing representational capacity. When two $d_k$-dimensional unit-variance vectors form a dot product, summing $d_k$ independent terms makes variance grow as $d_k$ and standard deviation grow as $\\sqrt{d_k}$. Dividing logits by $\\sqrt{d_k}$ pulls spread back to `1.0` at any width, so softmax stays in its active region with healthy gradients. Gut check: at $d_k = 1$ the scale factor is `1`, while at $d_k = 128$ it divides by `11.31`. In late training of frontier models, growing projection norms can still inflate logits even with $1/\\sqrt{d_k}$, which is why modern backbones often add per-head QK-Norm.",
      takeaway:
        "Dividing attention logits by $\\sqrt{d_k}$ keeps pre-softmax variance at unit scale so wide attention heads retain healthy gradients.",
      goal: {
        prompt:
          "Keep full head width ($d_k = 128$) while eliminating softmax saturation so logit variance stabilizes near unit scale and balanced attention entropy returns.",
        hint: "When $q$ and $k$ each have $d_k = 128$ unit-variance entries, what normalization on raw dot products restores $\\mathrm{Var}(q^\\top k / c) = 1$ without shrinking $d_k$?",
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
          "A team doubles attention head dimension $d_k$ from `64` to `128` while accidentally leaving $1/\\sqrt{d_k}$ scaling disabled. How do raw logit variance and softmax gradients change?",
        options: [
          "Raw logit variance stays fixed at `1.0`, while attention weights shrink by half.",
          "Raw logit variance doubles with $d_k$, pushing softmax deeper into near-0 and near-1 saturation where gradients nearly vanish.",
          "Raw logit variance grows as $d_k^2$ (`4x`), causing softmax probabilities to turn negative.",
          "Raw logit variance drops by half because summing more independent terms averages out noise."
        ],
        correctIndex: 1,
        hint: "If $q_r$ and $k_r$ are independent with unit variance, how does $\\mathrm{Var}(\\sum_{r=1}^{d_k} q_r k_r)$ scale when $d_k$ doubles, and what happens to $\\mathrm{diag}(p) - pp^\\top$ as $p$ approaches one-hot?",
        explanation:
          "Summing $d_k$ independent unit-variance products yields variance $d_k$, so doubling $d_k$ from `64` to `128` doubles raw logit variance (lifting standard deviation by $\\sqrt{2}$). Larger logits saturate softmax toward one-hot spikes where every entry of the Jacobian $\\mathrm{diag}(p) - pp^\\top$ collapses toward zero."
      }
    },
    {
      id: "step-2",
      title: "Enforcing Autoregressive Causal Masking",
      body: "Step 1 stabilized logit variance, so now inspect a different anomaly on the left 5x5 grid at head dimension $d_k = 64$. Look across the top row (\"The\"): it assigns `0.42` to \"grasps\", `0.28` to \"red\", and `0.19` to \"cup\", inflating average attention entropy to `1.31`.\n\nA teammate sees that richer entropy and lower parallel training loss and claims that leaving the upper triangle open makes a decoder language model smarter. Evaluate that claim against left-to-right autoregressive generation, and restore strict prefix-only causality so every future entry ($j > i$) drops cleanly to `0.00`.",
      tryPrompt:
        "Refute the open-upper-triangle claim by enforcing strict prefix-only causality so every future entry ($j > i$) on the 5x5 grid drops to exact `0.00`.",
      presetPatch: { view: "attention", headDim: 64, useSqrtScale: true, causalMask: false },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Autoregressive Safety",
          title: "Preventing Future Token Leakage",
          body: "In Step 1, you restored healthy softmax spread so words could weigh multiple candidates cleanly. Now we hit a timing paradox inside every decoder language model. At test time, the model writes one word at a time from left to right, so future words do not exist yet. During training, however, GPUs process the whole prompt in one parallel matrix multiply to stay fast.\n\nIf row $i$ is allowed to read future columns $j > i$, the model gets artificially tiny training loss just by copying the next answer word from the input. That cheating collapses completely when generating real text. Setting future logits to `0` fails because $\\exp(0) = 1$ still leaves positive weight. Adding $-\\infty$ to all future logits ($j > i$) before softmax drives $\\exp(-\\infty) = 0$ identically, keeping fast parallel training faithful to left-to-right decoding.",
          callout:
            "Adding $-\\infty$ to future logits ($j > i$) before softmax zeros out upper-triangle weights identically while keeping parallel matrix training intact."
        }
      ],
      visibleControls: ["view", "causalMask", "useSqrtScale"],
      visibleLayers: ["attention"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just restored strict autoregressive causality inside a parallel training step. Leaving the upper triangle open only lowers training loss because token $i$ cheats by reading token $i+1$ directly, collapsing at test time when future tokens are absent. Adding $-\\infty$ before softmax maps $\\exp(-\\infty) = 0$ on every forbidden entry ($j > i$) while renormalizing prefix weights to sum to one. The tradeoff is one-way context flow: tasks that receive a complete input upfront (like BERT encoders or prefix-LMs) intentionally relax causality over the prompt prefix.",
      takeaway:
        "Causal masking zeros out future attention weights before softmax so parallel training matches autoregressive inference.",
      goal: {
        prompt:
          "Eliminate future-token leakage so every upper-triangle cell ($j > i$) in the 5x5 attention matrix equals `0.00`.",
        hint: "During left-to-right generation, which columns $j$ exist when predicting from row $i$, and what pre-softmax mask forces $\\exp(\\cdot) = 0$ on all future columns?",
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
        question:
          "An engineer tries to block future tokens by setting all upper-triangle logits ($j > i$) to `0` right before softmax instead of $-\\infty$. Why does this still leak future information?",
        options: [
          "Because $\\exp(0) = 1$ in the softmax numerator, leaving strictly positive probability mass on every future token, whereas only $\\exp(-\\infty) = 0$ seals them.",
          "Because setting logits to `0` causes softmax to divide by zero on row 1.",
          "Because a `0` logit forces attention weights to become negative after normalization.",
          "Because setting future logits to `0` disables $1/\\sqrt{d_k}$ scaling on past tokens ($j \\le i$)."
        ],
        correctIndex: 0,
        hint: "What value does $e^{z}$ produce inside the softmax numerator when $z = 0$ versus when $z = -\\infty$?",
        explanation:
          "In softmax, a masked logit of `0` contributes $e^0 = 1$ to the numerator and denominator, assigning nonzero attention weight to future tokens (even dominating any past token with negative logit). Only $-\\infty$ drives $e^{-\\infty} = 0$, strictly sealing future columns."
      }
    },
    {
      id: "step-3",
      title: "Stabilizing Deep Decoders with Pre-RMSNorm & SwiGLU",
      body: "Now examine a 32-layer legacy decoder on the **RMSNorm & SwiGLU** view. On the left panel, trace the solid red backward gradient curve from Layer 32 back to Layer 1: early-layer gradients contract down to `0.28` (`6.0x` distortion). On the right panel, the negative-biased pre-activation distribution silences `77.1%` of units inside the `4d` **ReLU** feed-forward block (`18,432` parameters at $d = 48$).\n\nA colleague claims that protecting early-layer gradients requires shrinking the model to `8` layers, and eliminating dead FFN units requires expanding the FFN parameter budget past `8d^2`. Falsify both claims at full 32-layer depth and matched `8d^2` FFN budget so early-layer gradients stay above `1.0` and dead FFN units drop to `0.0%`.",
      tryPrompt:
        "Falsify both claims at full 32-layer depth and matched `8d^2` FFN parameter budget: eliminate early-layer gradient contraction and drop dead FFN units to `0.0%`.",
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
          body: "Steps 1 and 2 perfected one attention layer, yet frontier decoders stack dozens of layers tall where tiny per-layer flaws compound during training. Under **Post-LN**, every block normalizes directly on the main residual trunk. Backward gradients must fight through $L$ normalization steps in series, shrinking Layer 1 signals down to `0.28`.\n\nMoving root-mean-square normalization (**Pre-RMSNorm**) onto the side branch leaves an unobstructed `+ 1` identity highway running straight from top to bottom. Meanwhile, replacing hard-clipping `4d` ReLU with parameter-matched `8d/3` **SwiGLU** multiplies a linear projection by a smooth SiLU valve, keeping gradients alive even on negative inputs. Next, test both architectural upgrades on a 32-layer stack.",
          callout:
            "Pre-RMSNorm protects early layers via an unobstructed identity shortcut while SwiGLU removes hard-zero dead FFN units."
        }
      ],
      visibleControls: ["view", "depthL", "normMode", "useSwiGlu"],
      visibleLayers: ["norm_swiglu"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted both claims at full 32-layer depth and identical `18,432`-weight FFN budget. Moving RMSNorm onto the side branch inserts an explicit `+ I` identity matrix into every block's backward Jacobian, stopping serial Post-LN contraction (`3.3x` vs `6.0x` distortion). Pairing that shortcut with parameter-matched $8d/3$ SwiGLU replaces hard-zero clipping with smooth bilinear SiLU gating, dropping dead units from `77.1%` to `0.0%`. The honest tradeoff is that Pre-RMSNorm allows forward residual variance to grow with depth $L$, which production models counter by scaling output projections by $1/\\sqrt{2L}$.",
      takeaway:
        "Pre-RMSNorm preserves a clean residual gradient highway across depth while parameter-matched SwiGLU eliminates dead FFN units.",
      goal: {
        prompt:
          "At full 32-layer depth and matched `8d^2` FFN budget, eliminate early-layer gradient contraction and drop dead FFN units to `0.0%`.",
        hint: "Which normalization placement leaves an unobstructed `+ 1` identity path through the backward Jacobian, and which smooth gated FFN avoids zeroing negative pre-activations at matched `8d^2` weights?",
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
          "A team replaces a classic `4d` ReLU FFN ($8d^2$ parameters) with SwiGLU $(xW_1 \\odot \\mathrm{silu}(xW_3))W_2$ but forgets to shrink the hidden width from `4d` to `8d/3`. How does the FFN parameter count change?",
        options: [
          "It stays fixed at $8d^2$ because the elementwise gate $\\odot$ adds zero weights.",
          "It grows by `50%` to $12d^2$, because SwiGLU adds a third $d \\times 4d$ projection matrix $W_3$.",
          "It doubles to $16d^2$, because $\\mathrm{silu}$ requires two separate parameter matrices.",
          "It shrinks by `33%` to $16d^2/3$ because gating removes the output projection $W_2$."
        ],
        correctIndex: 1,
        hint: "How many $d \\times d_{\\text{ff}}$ linear matrices appear in $(xW_1 \\odot \\mathrm{silu}(xW_3))W_2$ versus $\\mathrm{ReLU}(xW_1)W_2$ when $d_{\\text{ff}} = 4d$?",
        explanation:
          "A standard `4d` ReLU FFN has two matrices ($2 \\times 4d^2 = 8d^2$). SwiGLU uses three matrices ($W_1, W_3, W_2$), so keeping hidden width at `4d` inflates FFN weights by `1.5x` to $3 \\times 4d^2 = 12d^2$; shrinking width to $8d/3$ restores exact $8d^2$ parity."
      }
    },
    {
      id: "step-4",
      title: "Verifying RoPE Relative-Position Invariance",
      body: "On the left unit circle of the **RoPE & GQA** view, solid blue query $q$ starts at position $m = 1$ directly atop solid purple key $k$ at $n = 1$, rotating at plane frequency $\\theta = 0.42$ rad per token. Dashed orange $q'(m+5)$ and dashed amber $k'(n+5)$ show the exact same pair shifted five tokens later in the prompt.\n\nA skeptic inspects this `m = n = 1` starting state and claims shift invariance only works trivially when $q$ and $k$ point in the same direction, predicting that separating the query far ahead of the key will break alignment with the `+5` shifted pair and inflate invariance error. Test that claim at a wide separation ($m - n \\ge 4$) and verify whether the dot-product error stays below `1e-12`.",
      tryPrompt:
        "Test the skeptic's claim at a wide query-key separation ($m - n \\ge 4$) and check whether the `+5` shifted pair preserves `<1e-12` dot-product invariance.",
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
          body: "Step 3 stabilized deep stacks vertically, so now we fix attention's order blindness horizontally. Early Transformers added a learned lookup vector for each absolute slot number right onto the input token. That fixed table tangles word meaning with slot indices and breaks past the longest context seen in training.\n\n**Rotary Position Embedding (RoPE)** uses clean 2D geometry instead. It pairs adjacent channels into 2D planes and rotates each token vector by angle $m\\theta_i$ at index $m$. Just like rotating a clock face leaves the angle between two hands untouched, spinning both a query at $m$ and a key at $n$ makes their dot product depend strictly on their relative gap $m - n$.",
          callout:
            "Spinning queries and keys inside 2D planes makes attention dot products depend purely on relative distance $m - n$."
        },
        {
          id: "bridge-4b",
          kicker: "Verification",
          title: "Checking Numerical Invariance Error",
          body: "The left unit circle tests RoPE's relative-distance rule live in front of you. Solid blue $q(m)$ and solid purple $k(n)$ show the vectors at their current positions. Dashed orange $q'(m+5)$ and dashed amber $k'(n+5)$ show copies shifted five tokens forward, adding an equal spin of $5\\theta$ to both.\n\nBecause 2D rotations preserve lengths and angles (they are **orthogonal**, meaning $R_{5\\theta}^\\top R_{5\\theta} = I$), that shared five-step spin cancels algebraically inside the dot product. Next, test whether that cancellation still holds to machine precision (`<1e-12`) once the query separates far ahead of the key.",
          callout:
            "Orthogonal 2D rotations cancel shared shifts identically, holding numerical invariance error below `1e-12`."
        }
      ],
      visibleControls: ["view", "ropePosM", "numKvHeads", "seqLen"],
      visibleLayers: ["rope_gqa"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the skeptic across a wide token separation. Writing each 2D channel pair as a complex number turns position encoding into phase multiplication: $(q e^{im\\theta})(k e^{in\\theta})^* = qk^* e^{i(m-n)\\theta}$. Shifting both tokens by $+5$ multiplies by opposite phases $e^{+i5\\theta}$ and $e^{-i5\\theta}$ that cancel identically for any relative angle, keeping error below `1e-12`. The practical caveat is length extrapolation: evaluating far past the longest training sequence exposes low-frequency planes to unseen relative angles, requiring YaRN or base-frequency scaling.",
      takeaway:
        "RoPE injects relative token distance directly through orthogonal 2D rotations without learned absolute position tables.",
      goal: {
        prompt:
          "Test RoPE shift invariance at a wide relative separation ($m - n \\ge 4$) and verify that dot-product error remains below `1e-12`.",
        hint: "When query position $m$ separates far ahead of key position $n = 1$, what happens to the shared rotation $R_{5\\theta}$ inside $(R_{m+5} q)^\\top (R_{n+5} k) = q^\\top R_{m+5}^\\top R_{n+5} k$?",
        check: (sim: LabL1Sim) => sim.view === "rope_gqa" && sim.ropePosM >= 5,
        progressText: (sim: LabL1Sim) =>
          `Query m = ${sim.ropePosM}, Key n = ${sim.ropePosN}, Offset m - n = ${sim.ropePosM - sim.ropePosN}`
      },
      formalization: {
        label: "Rotary Embedding Dot Product",
        formula:
          "\\langle R_m q, R_n k \\rangle = \\text{Re}\\left[(q e^{im\\theta})(k e^{in\\theta})^*\\right] = \\text{Re}\\left[qk^* e^{i(m-n)\\theta}\\right]",
        citations: ["su2024rope"]
      },
      microCheck: {
        question:
          "Suppose a document repeats the exact phrase \"red cup\" at token indices `(2, 3)` and again at `(502, 503)` with identical unrotated $q$ and $k$ vectors. How do their RoPE-rotated dot products compare?",
        options: [
          "They are identical, because both pairs share relative offset $m - n = 1$ and the common $+500\\theta_i$ rotation cancels orthogonally.",
          "The `(502, 503)` pair has a smaller dot product because RoPE multiplies magnitudes by an exponential decay $e^{-m/500}$.",
          "The `(502, 503)` pair differs on high-frequency planes because $500\\theta_i$ wraps past $2\\pi$ radians.",
          "They match only when an additive learned positional table is also added at layer 1."
        ],
        correctIndex: 0,
        hint: "Does wrapping $500\\theta_i$ past $2\\pi$ change $(m + 500)\\theta_i - (n + 500)\\theta_i$ inside $R_{m+500}^\\top R_{n+500}$?",
        explanation:
          "Because 2D rotation matrices are orthogonal and preserve vector norms, any common shift $\\Delta = 500$ cancels identically in $R_{m+\\Delta}^\\top R_{n+\\Delta} = R_{n-m}$, regardless of how many $2\\pi$ turns occur on fast planes."
      }
    },
    {
      id: "step-5",
      title: "Compressing KV-Cache Footprint via GQA",
      body: "Now examine the right panel in the **RoPE & GQA** view at sequence length `8192` across 32 layers. Both the amber **MHA** baseline (`32` KV heads) and the purple active **KV cache** sit at `2048 MiB` (`1.0x` compression) for a single request. Because autoregressive decoding streams that entire cache from GPU HBM just to generate one new token, memory bandwidth starves arithmetic cores.\n\nA systems engineer argues that shrinking KV-cache memory by `4x` at fixed `8192`-token context and `32` layers requires cutting the number of query heads by `4x` as well. Refute that claim while keeping all `32` query heads and `8192` tokens intact, cutting the active purple KV cache down to `512 MiB` or less (`>= 4.0x` compression).",
      tryPrompt:
        "Refute the query-cut claim by reducing active KV-cache memory to `512 MiB` or less (`>= 4.0x` compression) while keeping all `32` query heads and `8192`-token context intact.",
      presetPatch: { view: "rope_gqa", numKvHeads: 32, seqLen: 8192 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Memory Bandwidth",
          title: "Slashing Autoregressive KV-Cache Bandwidth",
          body: "Step 4 showed how RoPE tracks relative distances cleanly, yet long contexts hit a hardware memory wall during generation. Recomputing keys and values for every past word on every new token would waste huge compute. Inference engines avoid that by saving past keys and values inside GPU high-bandwidth memory (HBM) in a **KV cache**.\n\nStreaming gigabytes of cached history from HBM just to multiply against one new query turns generation memory-bandwidth bound, leaving GPU math cores mostly idle. Standard **Multi-Head Attention (MHA)** stores 32 separate KV heads for 32 queries (`2048 MiB` at `8192` tokens across 32 layers). **Grouped-Query Attention (GQA)** shares one KV head across each group of queries, shrinking HBM reads by $h_q / h_{kv}$ while keeping nearly full accuracy.",
          callout:
            "Sharing each KV head across a group of queries cuts KV-cache size and decode HBM traffic by $h_q / h_{kv}$."
        }
      ],
      visibleControls: ["view", "numKvHeads", "seqLen", "ropePosM"],
      visibleLayers: ["rope_gqa"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the query-cut claim and relieved the primary memory-bandwidth bottleneck of long-context LLM serving. KV-cache size scales strictly with stored key-value heads $h_{kv}$, not query heads $h_q$: sharing $h_{kv} \\le 8$ cache heads across all `32` distinct queries cuts both HBM footprint and single-token decode memory traffic by $h_q / h_{kv} \\ge 4.0\\times$. The engineering tradeoff is retrieval expressivity: extreme MQA (`1` KV head, `32x` compression) can degrade fine-grained recall or training stability, so frontier models typically pick balanced GQA groupings (`4` to `8` KV heads).",
      takeaway:
        "Grouped-Query Attention cuts decode KV-cache memory and bandwidth by $h_q / h_{kv}$ while keeping nearly full multi-head quality.",
      goal: {
        prompt:
          "Achieve at least `4.0x` KV-cache compression (`<= 512 MiB`) at `8192` tokens while keeping all `32` query heads intact.",
        hint: "In $\\mathrm{Bytes}_{\\text{KV}} = 2 L T h_{kv} d_k b_{\\text{dtype}}$, which head count controls HBM storage when all $h_q = 32$ queries remain distinct?",
        check: (sim: LabL1Sim) => sim.view === "rope_gqa" && sim.numKvHeads <= 8,
        progressText: (sim: LabL1Sim) =>
          `KV Heads = ${sim.numKvHeads}, Compression = ${(sim.numQueryHeads / sim.numKvHeads).toFixed(1)}x`
      },
      formalization: {
        label: "Grouped-Query Attention Compression",
        formula: "\\text{Compression Ratio} = \\frac{h_q}{h_{kv}}",
        citations: ["ainslie2023gqa"]
      },
      microCheck: {
        question:
          "Why does Grouped-Query Attention (GQA) accelerate single-token autoregressive decoding far more than it accelerates parallel prompt prefill?",
        options: [
          "Because prompt prefill skips computing keys and values until generation begins.",
          "Because single-token decoding is memory-bandwidth bound streaming the entire KV cache from HBM for one query, so shrinking $h_{kv}$ cuts HBM traffic directly.",
          "Because GQA removes the causal mask during generation, cutting attention FLOPs in half.",
          "Because GQA cuts query FLOPs by $h_q / h_{kv}$ during decoding but not during prefill."
        ],
        correctIndex: 1,
        hint: "How many query tokens reuse each cached KV byte loaded from HBM during parallel prefill versus single-token decoding?",
        explanation:
          "During parallel prefill, hundreds of query tokens reuse loaded weights and keys in compute-bound matrix multiplies. During single-token decode, one query streams the entire cached history from HBM, so shrinking $h_{kv}$ cuts memory traffic by $h_q / h_{kv}$ and directly lowers latency."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Over-Scaling Attention Logits",
      kicker: "Variance",
      question:
        "A researcher replaces $1/\\sqrt{d_k}$ scaling with $1/d_k$ scaling at $d_k = 128$, expecting even healthier gradients. With unit-variance independent $q$ and $k$, what happens to the scaled logit variance and attention weights?",
      options: [
        "Logit variance stays at `1.0`, matching standard $1/\\sqrt{d_k}$ scaling.",
        "Logit variance collapses to $1/d_k = 1/128$ (std $\\approx 0.088$), flattening softmax toward a uniform average so heads struggle to sharpen onto relevant keys.",
        "Logit variance grows to $d_k = 128$, saturating softmax into one-hot spikes.",
        "Attention weights become negative because dividing by $d_k$ shifts the mean below zero."
      ],
      correctIndex: 1,
      hint: "If $\\mathrm{Var}(q^\\top k) = d_k$, what is $\\mathrm{Var}(q^\\top k / c) = d_k / c^2$ when $c = d_k$ instead of $c = \\sqrt{d_k}$?",
      explanation:
        "Because $\\mathrm{Var}(q^\\top k / c) = d_k / c^2$, setting $c = d_k$ shrinks variance to $1/d_k = 1/128$. Tiny near-zero logits make softmax nearly uniform across all keys, blunting content routing (unless projection norms are specifically scaled up under infinite-head-width muP)."
    },
    {
      id: "quiz-2",
      title: "Post-Softmax Zeroing Flaw",
      kicker: "Autoregression",
      question:
        "Instead of adding $-\\infty$ before softmax, an engineer computes full bidirectional softmax and simply multiplies upper-triangle weights ($j > i$) by `0` afterward without renormalizing. What breaks in row 1 (\"The\") of a 5-token prompt?",
      options: [
        "Row 1's remaining past weight no longer sums to `1.0` because future columns stole probability mass inside the softmax denominator, distorting scale and mismatching autoregressive decoding.",
        "Nothing breaks, because multiplying future probabilities by zero gives the exact same row weights as adding $-\\infty$ before softmax.",
        "Row 1 assigns `1.0` to itself, but the KV cache doubles in memory.",
        "Backpropagation cannot differentiate through multiplication by zero on the upper triangle."
      ],
      correctIndex: 0,
      hint: "How does the bidirectional softmax denominator $\\sum_{k=1}^5 e^{z_{1,k}}$ compare against true causal softmax's $e^{z_{1,1}}$ on row 1?",
      explanation:
        "In bidirectional softmax, future logits inflate the denominator $\\sum_{k=1}^5 e^{z_{1,k}}$, shrinking $p_{1,1}$ well below `1.0`. Zeroing future entries afterward leaves row 1 summing to far less than `1.0` and still leaks future logit magnitudes into $p_{1,1}$ via the denominator."
    },
    {
      id: "quiz-3",
      title: "Deep Block Upgrade Parity",
      kicker: "Modern Decoder",
      question:
        "A 64-layer Post-LN + `4d` ReLU Transformer suffers vanishing early-layer gradients and `77%` dead FFN units. Which modern upgrade resolves both issues while keeping FFN parameter count matched at $8d^2$?",
      options: [
        "Pre-RMSNorm with `4d` SwiGLU, which keeps the exact same $8d^2$ FFN weight budget.",
        "Post-RMSNorm with `8d/3` ReLU, which removes mean subtraction and dead neurons.",
        "Pre-RMSNorm to preserve an unobstructed `+ 1` residual gradient highway, plus `8d/3` SwiGLU smooth multiplicative gating.",
        "Post-LN with `8d/3` SwiGLU, which injects an identity shortcut through LayerNorm."
      ],
      correctIndex: 2,
      hint: "Which norm placement keeps an untouched `+ 1` term in $\\partial x_L / \\partial x_0$, and what SwiGLU hidden width satisfies $3 d \\cdot d_{\\text{ff}} = 8d^2$?",
      explanation:
        "Pre-RMSNorm places normalization inside the side branch so the main trunk carries an unobstructed `+ 1` identity gradient path across all 64 layers, while `8d/3` SwiGLU matches two-matrix `4d` ReLU at $3 d (8d/3) = 8d^2$ parameters and removes hard-zero dead units."
    },
    {
      id: "quiz-4",
      title: "RoPE Extrapolation Subtlety",
      kicker: "Relative Position",
      question:
        "A team trains a 4k-context RoPE decoder and evaluates it zero-shot at 64k tokens. A teammate argues perplexity should stay flat because RoPE's dot product depends strictly on relative offset $m - n$ to machine precision. What is the flaw in their argument?",
      options: [
        "RoPE actually depends on absolute position $m + n$ once sequences pass 4k tokens.",
        "Exact shift invariance only guarantees identical scores for seen relative offsets; at 64k tokens, low-frequency planes encounter unseen relative phase angles far outside the training distribution.",
        "2D rotation matrices lose orthogonality ($R^\\top R \\neq I$) once token index $m$ exceeds `4096`.",
        "RoPE doubles the KV-cache footprint at 64k tokens compared with learned absolute embeddings."
      ],
      correctIndex: 1,
      hint: "Even if $(R_m q)^\\top (R_n k)$ depends purely on $m - n$, has the model ever been trained on relative angles $(m - n)\\theta_i$ when $m - n = 60{,}000$?",
      explanation:
        "Orthogonal rotation invariance holds mathematically for any $m$ and $n$, but a model trained up to 4k tokens has never seen the out-of-distribution phase angles produced on low-frequency planes at $m - n = 60{,}000$. Context extension methods like YaRN rescale those low-frequency wavelengths to keep angles in distribution."
    },
    {
      id: "quiz-5",
      title: "GQA Roofline Scaling",
      kicker: "KV-Cache",
      question:
        "A 32-query-head decoder serving batch size $B = 1$ at `8192` tokens switches from MHA (`32` KV heads) to GQA (`4` KV heads) at fixed layers and head dimension. How do KV-cache memory footprint and single-token decode arithmetic intensity each change?",
      options: [
        "KV-cache memory stays unchanged, while arithmetic intensity drops by `8x`.",
        "KV-cache memory shrinks by `4x`, and arithmetic intensity rises by `4x`.",
        "KV-cache memory shrinks by `32x`, while arithmetic intensity stays fixed at `0.5` FLOPs/byte.",
        "KV-cache memory shrinks by `8x`, and decode arithmetic intensity rises by `8x` because all `32` query heads compute attention while reading `8x` fewer KV bytes from HBM."
      ],
      correctIndex: 3,
      hint: "What is the group ratio $G = h_q / h_{kv}$ for `32` query heads and `4` KV heads, and how does $I_{\\text{decode}} = (B/2)(h_q / h_{kv})$ respond?",
      explanation:
        "With $h_q = 32$ and $h_{kv} = 4$, each KV head serves $G = 32 / 4 = 8$ query heads. KV-cache HBM footprint drops by `8x`, while the same query attention FLOPs stream `8x` fewer KV bytes from HBM, lifting decode arithmetic intensity by `8x`."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Dot-Product Variance Growth and Softmax Jacobian Saturation",
      category: "theory",
      markdown:
        "Suppose query $q$ and key $k$ in $\\mathbb{R}^{d_k}$ have independent entries with mean $0$ and variance $1$. Each product $q_r k_r$ has mean $0$ and variance $\\mathrm{Var}(q_r)\\mathrm{Var}(k_r) = 1$, so their sum $z = q^\\top k$ has variance $\\mathrm{Var}(z) = d_k$ and standard deviation $\\sqrt{d_k}$ [@vaswani2017attention]. The softmax Jacobian with respect to logits $z$ is $\\mathrm{diag}(p) - p p^\\top$. When one logit dominates by $O(\\sqrt{d_k})$, $p$ approaches a one-hot basis vector $e_c$, driving every entry of $\\mathrm{diag}(p) - p p^\\top$ toward zero and stalling backpropagation. Scaling logits by $1/\\sqrt{d_k}$ restores unit variance independent of $d_k$.",
      formula: "\\mathrm{Var}\\!\\left(\\frac{q^\\top k}{\\sqrt{d_k}}\\right) = \\frac{1}{d_k}\\sum_{r=1}^{d_k} \\mathrm{Var}(q_r)\\mathrm{Var}(k_r) = 1",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Triangular Causal Masking and Parallel Teacher Forcing",
      category: "architecture",
      markdown:
        "Autoregressive language modeling factorizes joint sequence probability via the chain rule $p(x_1,\\dots,x_T) = \\prod_{t=1}^T p(x_t \\mid x_{<t})$. During training with teacher forcing, all $T$ query rows are multiplied against all $T$ key columns in a single batched GEMM. Adding the upper-triangular mask $M_{i,j} = -\\infty$ for $j > i$ zeros out future probabilities after softmax while keeping tensor shapes dense for tensor cores [@vaswani2017attention]. IO-aware kernels like FlashAttention skip computing masked upper-triangle tiles completely, cutting causal attention FLOPs roughly in half [@dao2022flashattn].",
      formula: "\\log p(x_{1:T}) = \\sum_{t=1}^{T} \\log p_\\theta(x_t \\mid x_{1:t-1}), \\quad P_{i,j} = 0 \\;\\forall j > i",
      citations: ["vaswani2017attention", "dao2022flashattn"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Pre-RMSNorm Residual Jacobians vs Post-LN Contraction",
      category: "theory",
      markdown:
        "In a Post-LN decoder, $x_l = \\mathrm{LN}(x_{l-1} + F_l(x_{l-1}))$, so the backward gradient multiplies $L$ normalization Jacobians $J_{\\mathrm{LN}, l}$ in series. Because LayerNorm projects out the mean and radial component, repeated multiplication contracts or skews early-layer gradients unless fragile learning-rate warmups are tuned carefully. In Pre-RMSNorm, $x_l = x_{l-1} + F_l(\\mathrm{RMSNorm}(x_{l-1}))$, so the chain rule yields $\\prod_l (I + J_{F_l} J_{\\mathrm{RMS}, l})$, guaranteeing a direct identity term $I$ from the output loss straight to layer 1 [@vaswani2017attention]. Omitting mean subtraction also removes one reduction pass per token, speeding up fused GPU kernels.",
      formula: "\\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{r=1}^d x_r^2 + \\epsilon}} \\odot g, \\quad \\frac{\\partial x_L}{\\partial x_0} = \\prod_{l=1}^L \\left(I + \\frac{\\partial F_l}{\\partial x_{l-1}}\\right)",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "SwiGLU Bilinear Gating and Parameter-Matched Width 8d/3",
      category: "architecture",
      markdown:
        "A classic Transformer FFN uses two projections $W_1 \\in \\mathbb{R}^{d \\times 4d}$ and $W_2 \\in \\mathbb{R}^{4d \\times d}$, totaling $8d^2$ parameters, yet ReLU sets the gradient identically to zero whenever pre-activation $u < 0$. SwiGLU introduces a multiplicative gate $(xW_1 \\odot \\mathrm{silu}(xW_3))W_2$ with $\\mathrm{silu}(u) = u/(1 + e^{-u})$, which is smooth everywhere and preserves non-zero negative curvature near $u \\in [-2, 0]$. Because SwiGLU stores three matrices ($W_1, W_3, W_2$), choosing hidden width $d_{\\text{ff}} = \\frac{2}{3}(4d) = \\frac{8}{3}d$ (rounded to a hardware tile multiple such as 128 or 256) matches the exact $8d^2$ parameter and FLOP budget while improving perplexity [@vaswani2017attention].",
      formula: "3 \\cdot d \\cdot d_{\\text{ff}} = 8d^2 \\implies d_{\\text{ff}} = \\frac{8}{3}d, \\quad \\mathrm{silu}(u) = \\frac{u}{1 + e^{-u}}",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "RoPE Complex-Plane Geometry and KV-Cache Bandwidth Roofline",
      category: "systems",
      markdown:
        "RoPE groups hidden channels into $d_k/2$ pairs with geometric frequencies $\\theta_i = b^{-2i/d_k}$ (traditionally base $b = 10000$, extended to $500000+$ or scaled via YaRN for million-token contexts) [@su2024rope; @peng2023yarn]. Pairing RoPE with Grouped-Query Attention directly targets the decode roofline [@williams2009roofline]: each generated token reads $2 L h_{kv} d_k T \\cdot \\text{bytes}$ from HBM, so lowering $h_{kv}$ raises arithmetic intensity proportionally by $h_q / h_{kv}$ [@ainslie2023gqa].",
      formula: "\\mathrm{Bytes}_{\\text{KV}} = 2 \\cdot L \\cdot T \\cdot h_{kv} \\cdot d_k \\cdot b_{\\text{dtype}}, \\quad \\theta_i = b^{-2i/d_k}",
      citations: ["su2024rope", "ainslie2023gqa", "peng2023yarn", "williams2009roofline"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Attention Entropy, Logit Temperature, and Softmax Conditioning",
      category: "theory",
      markdown:
        "Scaling logits by $1/\\sqrt{d_k}$ is mathematically identical to setting softmax inverse temperature $\\beta = 1/\\sqrt{d_k}$. For a row distribution $p_i = \\mathrm{softmax}(\\beta z_i)$, Shannon entropy $H(p_i) = -\\sum_j p_{i,j}\\ln p_{i,j}$ measures how broadly token $i$ blends context; at $d_k = 128$ without scaling, $\\beta = 1$ pushes entropy toward zero and concentrates gradient norm on a single key [@vaswani2017attention]. Modern long-context models also watch for attention-logit growth during late training and apply QK-Norm (RMSNorm on $Q$ and $K$ per head) to bound logit magnitude across depth.",
      formula: "H(p_i) = -\\sum_{j \\le i} p_{i,j} \\ln p_{i,j}, \\quad \\frac{\\partial p_{i,j}}{\\partial z_{i,k}} = \\beta\\, p_{i,j}(\\delta_{jk} - p_{i,k})",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Causal Masking vs Bidirectional Prefix and Streaming Sinks",
      category: "architecture",
      markdown:
        "While pure decoder LLMs enforce strict lower-triangular causality across every token, encoder-decoder and prefix-LM variants allow bidirectional attention inside a given prompt prefix and apply causal masking only across generated target tokens [@vaswani2017attention]. At very long streaming horizons, Xiao et al. (2024) observed that softmax normalization forces causal rows to dump excess attention mass onto the first few initial tokens (attention sinks); keeping those sink KV states alongside a sliding window stabilizes infinite-length streaming [@xiao2024streamingllm].",
      formula: "P_{i,j} = \\frac{\\exp(z_{i,j} + M_{i,j})}{\\sum_{k=1}^T \\exp(z_{i,k} + M_{i,k})}, \\quad M_{i,j} = -\\infty \\; (j > i)",
      citations: ["vaswani2017attention", "xiao2024streamingllm"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Numerical Safety of Mask Values in FP16 and BF16 Softmax",
      category: "systems",
      markdown:
        "In exact real arithmetic, clamping masked logits to $-\\infty$ yields $\\exp(-\\infty) = 0$. In finite floating-point kernels, care is required when subtracting the row maximum $m_i = \\max_j z_{i,j}$ for numerical stability: if an entire row were masked, $(-\\infty) - (-\\infty)$ produces `NaN`. Standard kernels guarantee at least one unmasked diagonal entry ($j = i$) and often substitute the largest finite negative value (such as `-1e9` in FP32 or `-65504` in FP16) inside fused online softmax tiles [@dao2022flashattn].",
      formula: "p_{i,j} = \\frac{\\exp(z_{i,j} + M_{i,j} - m_i)}{\\sum_{k \\le i} \\exp(z_{i,k} - m_i)}, \\quad m_i = \\max_{k \\le i} z_{i,k}",
      citations: ["vaswani2017attention", "dao2022flashattn"]
    },
    {
      id: "dd-bridge-3-norm",
      slideId: "bridge-3-norm",
      title: "Deep Residual Signal Propagation and Branch Output Scaling",
      category: "theory",
      markdown:
        "Even with Pre-RMSNorm keeping an additive identity shortcut, summing $L$ independent unit-variance sub-layer outputs causes the forward residual variance to grow as $\\mathcal{O}(L)$. Frontier decoders mitigate residual variance drift by initializing output projections ($W_O$ in attention and $W_2$ in SwiGLU) with standard deviation scaled by $1/\\sqrt{2L}$ or by pairing Pre-RMSNorm with depth-aware parametrization [@vaswani2017attention]. This keeps both forward activation norms and backward gradient norms tightly conditioned across 64 to 128 layers.",
      formula: "\\mathrm{Var}(x_L) = \\mathrm{Var}(x_0) + \\sum_{l=1}^{L} \\mathrm{Var}\\!\\left(F_l(\\mathrm{RMSNorm}(x_{l-1}))\\right)",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Activation Curvature and Dead-Neuron Prevention in SwiGLU",
      category: "architecture",
      markdown:
        "Under negatively biased pre-activations $u \\sim \\mathcal{N}(\\mu, 1)$ with $\\mu = -0.75$, ReLU zeroes the entire half-line $u \\le 0$, silencing $\\Phi(0.75) \\approx 77.3\\%$ of hidden units on every forward pass. Because SwiGLU multiplies a linear value path $xW_1$ by a smooth SiLU gate $\\mathrm{silu}(xW_3)$ whose derivative $\\sigma(u)(1 + u(1 - \\sigma(u)))$ stays nonzero everywhere on $\\mathbb{R}$, no unit enters a permanent zero-gradient dead zone. Furthermore, the bilinear product $(xW_1) \\odot (xW_3)$ adds quadratic feature interactions within a single layer [@vaswani2017attention].",
      formula: "\\frac{d}{du}\\mathrm{silu}(u) = \\sigma(u)\\bigl(1 + u(1 - \\sigma(u))\\bigr) \\neq 0 \\;\\text{a.e.}",
      citations: ["vaswani2017attention"]
    },
    {
      id: "dd-bridge-4a",
      slideId: "bridge-4a",
      title: "Block-Diagonal Orthogonal Structure of RoPE Matrices",
      category: "theory",
      markdown:
        "RoPE constructs a $d_k \\times d_k$ block-diagonal matrix $R_{\\Theta, m}$ made of $d_k/2$ independent $2 \\times 2$ rotation blocks with angles $m\\theta_i$ [@su2024rope]. Because every block satisfies $R_i(m)^\\top R_i(n) = R_i(n - m)$, the inner product $(R_{\\Theta,m} q)^\\top (R_{\\Theta,n} k) = q^\\top R_{\\Theta, n-m} k$ depends strictly on relative offset $n - m$. High-frequency planes ($i \\approx 0$) resolve fine local word order, while low-frequency planes ($i \\approx d_k/2$) track coarse document-scale spans.",
      formula: "R_{\\Theta, m} = \\mathrm{diag}\\!\\left(\\begin{pmatrix}\\cos m\\theta_i & -\\sin m\\theta_i \\\\ \\sin m\\theta_i & \\cos m\\theta_i\\end{pmatrix}_{i=0}^{d_k/2 - 1}\\right)",
      citations: ["su2024rope"]
    },
    {
      id: "dd-bridge-4b",
      slideId: "bridge-4b",
      title: "Long-Context RoPE Extrapolation and YaRN Frequency Scaling",
      category: "architecture",
      markdown:
        "Although RoPE encodes exact relative offsets at any index, evaluating a trained model far beyond its training context length exposes low-frequency rotation planes to angles never observed during optimization, causing perplexity spikes. Peng et al. (2024) solved this in YaRN by splitting frequencies by wavelength: high-frequency local planes remain unscaled, low-frequency global planes are interpolated linearly, and an attention temperature scale compensates for entropy spread [@peng2023yarn; @su2024rope].",
      formula: "\\lambda_i = \\frac{2\\pi}{\\theta_i} = 2\\pi b^{2i/d_k}, \\quad \\tilde{\\theta}_i = (1 - \\gamma_i)\\frac{\\theta_i}{s} + \\gamma_i \\theta_i",
      citations: ["su2024rope", "peng2023yarn"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Complex-Conjugate Cancellation and Implementation Efficiency",
      category: "systems",
      markdown:
        "In practice, RoPE never allocates a dense $d_k \\times d_k$ matrix. Instead, kernels precompute `cos(m * theta)` and `sin(m * theta)` lookup tables and rotate paired channels with four elementwise ops: $q'_{2i} = q_{2i}\\cos(m\\theta_i) - q_{2i+1}\\sin(m\\theta_i)$ and $q'_{2i+1} = q_{2i}\\sin(m\\theta_i) + q_{2i+1}\\cos(m\\theta_i)$ [@su2024rope]. Because rotation happens after $W_Q, W_K$ projection and before KV caching, keys are stored already rotated in HBM, adding negligible compute overhead while guaranteeing shift invariance to floating-point machine epsilon (`<1e-12` in FP64).",
      formula: "R_m q = q \\odot \\cos(m\\Theta) + \\mathrm{rotate\\_half}(q) \\odot \\sin(m\\Theta)",
      citations: ["su2024rope"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Decode Roofline and Paged KV-Cache Memory Fragmentation",
      category: "systems",
      markdown:
        "During autoregressive decoding at batch size $B = 1$, computing attention against a cached context of length $T$ performs $2 h_q d_k T$ FLOPs per layer while loading $2 h_{kv} d_k T \\cdot 2$ bytes in BF16. Under MHA ($h_{kv} = h_q$), arithmetic intensity is only `0.5` FLOPs/byte, orders of magnitude below an H100 ridge point (~`295` FLOPs/byte), leaving tensor cores starved [@williams2009roofline]. Serving engines pair GQA with PagedAttention (vLLM), which stores KV caches in non-contiguous fixed-size virtual blocks to eliminate reservation fragmentation and raise effective batch size [@kwon2023vllm; @ainslie2023gqa].",
      formula: "I_{\\text{decode}} = \\frac{2 B h_q d_k T}{4 h_{kv} d_k T} = \\frac{B}{2} \\cdot \\frac{h_q}{h_{kv}} \\; \\text{FLOPs/byte}",
      citations: ["ainslie2023gqa", "kwon2023vllm", "williams2009roofline"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Uptraining MHA Checkpoints Into GQA and Quality Tradeoffs",
      category: "architecture",
      markdown:
        "Ainslie et al. (2023) demonstrated that existing Multi-Head Attention checkpoints can be converted into Grouped-Query Attention without retraining from scratch by mean-pooling each group's key and value projection matrices and continuing training for roughly `5%` of the original compute budget [@ainslie2023gqa]. Across benchmarks, extreme MQA ($h_{kv} = 1$) can occasionally degrade fine-grained retrieval or introduce training instability, whereas GQA with $4$ to $8$ query heads per KV group recovers virtually all MHA quality while cutting KV-cache size and HBM decode traffic by `4x` to `8x`.",
      formula: "W_K^{(g)} = \\frac{1}{G}\\sum_{r \\in \\text{group } g} W_K^{(r)}, \\quad G = \\frac{h_q}{h_{kv}}",
      citations: ["ainslie2023gqa", "kwon2023vllm"]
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
      const varW = res.logitVariance <= 1e-6 ? 0 : clamp((res.logitVariance / 180.0) * rw, 4, rw);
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
      const curveH = clamp(right.h - (curveTop - right.y) - barsNeedH - 12, 44, 260);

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
          const py = baseZeroY - (yv / 8.8) * (curveH * 0.65);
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
        const bw = frac <= 1e-6 ? 0 : clamp(frac * rw, 3, rw);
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

      const maxMiB = 4096;
      const mhaW = res.mhaBaselineMiB <= 1e-6 ? 0 : clamp((res.mhaBaselineMiB / maxMiB) * rw, 4, rw);
      const gqaW = res.kvCacheMiB <= 1e-6 ? 0 : clamp((res.kvCacheMiB / maxMiB) * rw, 4, rw);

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

      const tickY = ry + 4 + barH + 10;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText("0", rx, tickY);
      if (rw >= 72) {
        ctx.textAlign = "center";
        ctx.fillText("2G", rx + rw * 0.5, tickY);
      }
      ctx.textAlign = "right";
      ctx.fillText("4G", rx + rw, tickY);
      ctx.textAlign = "left";

      ry = Math.max(tickY + 12, ry + rowStep);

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
