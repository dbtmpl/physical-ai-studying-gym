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
  computePeftQloraAndModelMerging
} from "../../sim/llmSystemsArchCore";
import type {
  ControlDef,
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export type L10ViewMode = "quant" | "peft" | "merge";
export type L10PeftMethod = "full" | "lora" | "qlora" | "dora" | "galore";
export type L10MergeMethod = "sum" | "task_arith" | "ties" | "slerp";

export interface LabL10Sim {
  view: L10ViewMode;
  modelBillions: number;
  loraRank: number;
  method: L10PeftMethod;
  quantBits: 4 | 8 | 16;
  useAwq: boolean;
  mergeMethod: L10MergeMethod;
  mergeConflictDeg: number;
  mergeLambda: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "peft",
  modelBillions: 70,
  loraRank: 16,
  method: "qlora",
  quantBits: "4",
  useAwq: false,
  mergeMethod: "ties",
  mergeConflictDeg: 120,
  mergeLambda: 0.65
};

function parseView(raw: unknown): L10ViewMode {
  const s = String(raw ?? "peft");
  if (s === "quant" || s === "merge") return s;
  return "peft";
}

function parseMethod(raw: unknown): L10PeftMethod {
  const s = String(raw ?? "qlora");
  if (s === "full" || s === "lora" || s === "qlora" || s === "dora" || s === "galore") {
    return s;
  }
  return "qlora";
}

function parseQuantBits(raw: unknown): 4 | 8 | 16 {
  const n = Number(raw ?? 4);
  if (n === 8) return 8;
  if (n === 16) return 16;
  return 4;
}

function parseMergeMethod(raw: unknown): L10MergeMethod {
  const s = String(raw ?? "ties");
  if (s === "sum" || s === "task_arith" || s === "ties" || s === "slerp") {
    return s;
  }
  return "ties";
}

function makeParamsKey(sim: Omit<LabL10Sim, "lastParamsKey">): string {
  return [
    sim.view,
    sim.modelBillions.toFixed(0),
    sim.loraRank,
    sim.method,
    sim.quantBits,
    sim.useAwq ? "1" : "0",
    sim.mergeMethod,
    sim.mergeConflictDeg.toFixed(0),
    sim.mergeLambda.toFixed(2)
  ].join("|");
}

function toSimParams(params: LabParams): LabL10Sim {
  const view = parseView(params.view);
  const modelBillions = clamp(Math.round(Number(params.modelBillions ?? 70)), 7, 70);
  const loraRank = clamp(Math.round(Number(params.loraRank ?? 16)), 2, 64);
  const method = parseMethod(params.method);
  const quantBits = parseQuantBits(params.quantBits);
  const useAwq = Boolean(params.useAwq ?? false);
  const mergeMethod = parseMergeMethod(params.mergeMethod);
  const mergeConflictDeg = clamp(Math.round(Number(params.mergeConflictDeg ?? 120)), 0, 180);
  const mergeLambda = clamp(Number(params.mergeLambda ?? 0.65), 0.1, 1.4);

  const core = {
    view,
    modelBillions,
    loraRank,
    method,
    quantBits,
    useAwq,
    mergeMethod,
    mergeConflictDeg,
    mergeLambda
  };
  return { ...core, lastParamsKey: makeParamsKey(core) };
}

function syncSimWithParams(sim: LabL10Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function methodLabel(m: L10PeftMethod): string {
  switch (m) {
    case "full":
      return "Full BF16";
    case "lora":
      return "LoRA";
    case "qlora":
      return "QLoRA";
    case "dora":
      return "DoRA";
    case "galore":
      return "GaLore";
  }
}

function mergeLabel(m: L10MergeMethod): string {
  switch (m) {
    case "sum":
      return "Linear Sum";
    case "task_arith":
      return "Task Arith";
    case "ties":
      return "TIES Merge";
    case "slerp":
      return "SLERP";
  }
}

function precisionLabel(bits: 4 | 8 | 16): string {
  if (bits === 16) return "BF16";
  if (bits === 8) return "INT8";
  return "INT4";
}

const LAB_CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "view",
    label: "Workspace View",
    options: [
      { value: "quant", label: "Quant & AWQ" },
      { value: "peft", label: "PEFT & Memory" },
      { value: "merge", label: "Model Merging" }
    ]
  },
  {
    kind: "segment",
    key: "quantBits",
    label: "Weight Precision",
    options: [
      { value: "4", label: "INT4" },
      { value: "8", label: "INT8" },
      { value: "16", label: "BF16" }
    ],
    visibleWhen: (p) => String(p.view ?? "peft") === "quant"
  },
  {
    kind: "toggle",
    key: "useAwq",
    label: "AWQ Outlier Scaling",
    onLabel: "AWQ On",
    offLabel: "Naive",
    visibleWhen: (p) => String(p.view ?? "peft") === "quant"
  },
  {
    kind: "slider",
    key: "modelBillions",
    label: "Model Size",
    min: 7,
    max: 70,
    step: 1,
    unit: "B",
    visibleWhen: (p) => String(p.view ?? "peft") === "peft"
  },
  {
    kind: "segment",
    key: "method",
    label: "Adaptation Regime",
    options: [
      { value: "full", label: "Full" },
      { value: "lora", label: "LoRA" },
      { value: "qlora", label: "QLoRA" },
      { value: "dora", label: "DoRA" },
      { value: "galore", label: "GaLore" }
    ],
    visibleWhen: (p) => String(p.view ?? "peft") === "peft"
  },
  {
    kind: "slider",
    key: "loraRank",
    label: "Adapter Rank r",
    min: 2,
    max: 64,
    step: 2,
    visibleWhen: (p) => String(p.view ?? "peft") === "peft"
  },
  {
    kind: "segment",
    key: "mergeMethod",
    label: "Merging Rule",
    options: [
      { value: "sum", label: "Sum" },
      { value: "task_arith", label: "Task Arith" },
      { value: "ties", label: "TIES" },
      { value: "slerp", label: "SLERP" }
    ],
    visibleWhen: (p) => String(p.view ?? "peft") === "merge"
  },
  {
    kind: "slider",
    key: "mergeConflictDeg",
    label: "Task Conflict Angle",
    min: 0,
    max: 180,
    step: 5,
    unit: "deg",
    visibleWhen: (p) => String(p.view ?? "peft") === "merge"
  },
  {
    kind: "slider",
    key: "mergeLambda",
    label: "Merge Scale Lambda",
    min: 0.1,
    max: 1.4,
    step: 0.05,
    visibleWhen: (p) => String(p.view ?? "peft") === "merge"
  }
];

const LabL10Inspector: React.FC<LabInspectorProps<LabL10Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "quant", label: "Quant & AWQ" },
        { key: "peft", label: "PEFT & Memory" },
        { key: "merge", label: "Model Merging" }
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
    p.view === "quant"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Weight Precision"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "6px" } },
              [
                { value: "4", label: "INT4" },
                { value: "8", label: "INT8" },
                { value: "16", label: "BF16" }
              ].map((opt) =>
                React.createElement(
                  "button",
                  {
                    key: opt.value,
                    onClick: () => setParam("quantBits", opt.value),
                    style: {
                      flex: 1,
                      padding: "5px 8px",
                      borderRadius: "6px",
                      fontSize: "11px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: String(p.quantBits) === opt.value ? PALETTE.purple : PALETTE.soft,
                      color: String(p.quantBits) === opt.value ? "#ffffff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  opt.label
                )
              )
            )
          ),
          React.createElement(
            "button",
            {
              onClick: () => setParam("useAwq", !p.useAwq),
              style: {
                padding: "6px 10px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.useAwq ? PALETTE.green : PALETTE.soft,
                color: p.useAwq ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            `AWQ Outlier Scaling: ${p.useAwq ? "Enabled" : "Disabled"}`
          )
        )
      : null,
    p.view === "peft"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Model Size: ${p.modelBillions}B`),
            React.createElement("input", {
              type: "range",
              min: 7,
              max: 70,
              step: 1,
              value: p.modelBillions,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("modelBillions", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Adaptation Regime"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "4px", flexWrap: "wrap" } },
              (["full", "lora", "qlora", "dora", "galore"] as L10PeftMethod[]).map((m) =>
                React.createElement(
                  "button",
                  {
                    key: m,
                    onClick: () => setParam("method", m),
                    style: {
                      flex: "1 1 30%",
                      padding: "5px 6px",
                      borderRadius: "6px",
                      fontSize: "10.5px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.method === m ? PALETTE.blue : PALETTE.soft,
                      color: p.method === m ? "#ffffff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  methodLabel(m)
                )
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Adapter Rank r: ${p.loraRank}`),
            React.createElement("input", {
              type: "range",
              min: 2,
              max: 64,
              step: 2,
              value: p.loraRank,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("loraRank", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.orange }
            })
          )
        )
      : null,
    p.view === "merge"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Merging Rule"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "4px" } },
              (["sum", "task_arith", "ties", "slerp"] as L10MergeMethod[]).map((m) =>
                React.createElement(
                  "button",
                  {
                    key: m,
                    onClick: () => setParam("mergeMethod", m),
                    style: {
                      flex: 1,
                      padding: "5px 6px",
                      borderRadius: "6px",
                      fontSize: "10.5px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.mergeMethod === m ? PALETTE.purple : PALETTE.soft,
                      color: p.mergeMethod === m ? "#ffffff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  mergeLabel(m)
                )
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Task Conflict Angle: ${p.mergeConflictDeg} deg`),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 180,
              step: 5,
              value: p.mergeConflictDeg,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("mergeConflictDeg", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.orange }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Merge Scale Lambda: ${p.mergeLambda.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.1,
              max: 1.4,
              step: 0.05,
              value: p.mergeLambda,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("mergeLambda", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.green }
            })
          )
        )
      : null
  );
};

function getSvdPlotRect(left: SafeRect): { gx: number; gy: number; gw: number; gh: number } {
  const compact = left.w < 260 || left.h < 180;
  const gx = left.x + (compact ? 26 : 36);
  const gy = left.y + (compact ? 18 : 26);
  const gw = Math.max(60, left.w - (compact ? 36 : 52));
  const gh = Math.max(40, left.h - (compact ? 42 : 58));
  return { gx, gy, gw, gh };
}

function getMergeCenter(left: SafeRect): { cx: number; cy: number; radius: number } {
  const compact = left.w < 260 || left.h < 180;
  const cx = left.x + left.w * 0.5;
  const cy = left.y + left.h * (compact ? 0.56 : 0.54);
  const radius = Math.max(20, Math.min(left.w * 0.34, left.h * 0.36));
  return { cx, cy, radius };
}

export const labL10PeftLoraQloraMerging: LabDefinition<LabL10Sim> = {
  slug: "peft-lora-qlora-quantization-model-merging",
  code: "L.10",
  pillarId: "pillar6_llm",
  title: "Quantization, LoRA/QLoRA & Model Merging (AWQ, DoRA, TIES)",
  shortTitle: "PEFT, QLoRA & Merging",
  subtitle: "Activation-aware quantization, low-rank adapters, GaLore optimizer compression, and interference-free task merging.",
  tags: ["LLMs & FMs", "ML Architecture", "2026 Frontier"],
  previewKind: "peft-merge",
  controlsSummary: "Switch between Quantization & AWQ, PEFT & HBM Memory, and Model Merging views; tune precision, rank, model size, and task conflict angle.",
  landmarkPapers: ["hu2022lora", "dettmers2023qlora", "lin2023awq", "liu2024dora", "zhao2024galore", "ilharco2023taskarith", "yadav2023ties"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL10Sim => toSimParams(params),
  resetSim: (sim: LabL10Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "qlora-70b-single-gpu",
      label: "70B QLoRA Single GPU",
      description: "4-bit NF4 base weights plus rank-16 adapters compress 70B fine-tuning from 1050 GiB down to 48 GiB under the 80 GiB ceiling.",
      params: { view: "peft", modelBillions: 70, method: "qlora", loraRank: 16 }
    },
    {
      id: "awq-4bit-protected",
      label: "4-Bit AWQ Salient Protection",
      description: "Per-channel AWQ scaling shields outlier activation channels during INT4 quantization, cutting output MSE by over 3x.",
      params: { view: "quant", quantBits: "4", useAwq: true }
    },
    {
      id: "dora-rank16",
      label: "DoRA Magnitude-Direction",
      description: "Weight-decomposed low-rank adaptation splits magnitude and directional updates to match full fine-tuning expressivity.",
      params: { view: "peft", modelBillions: 7, method: "dora", loraRank: 16 }
    },
    {
      id: "ties-conflict-135",
      label: "TIES Merging at 135 deg",
      description: "Trimming low-magnitude noise and electing dominant signs resolves destructive interference between conflicting task deltas.",
      params: { view: "merge", mergeMethod: "ties", mergeConflictDeg: 135, mergeLambda: 0.7 }
    }
  ],

  controls: LAB_CONTROLS,

  introPages: [
    {
      id: "intro-l10-hook",
      kicker: "Memory & Precision Bottleneck",
      title: "Fitting a 70B Fine-Tune Onto One 80 GiB GPU",
      body: "Imagine trying to pack an entire library of encyclopedias into a single carry-on suitcase without losing the chapters you need to edit. Fine-tuning a 70-billion-parameter language model poses the exact same hardware squeeze. Every parameter lives in high-bandwidth GPU memory (**HBM**), which is the fast on-chip memory where weights, gradients, and optimizer tables must reside during training. Full 16-bit (**BF16**) training with the **Adam** optimizer demands `1,050.2 GiB` of HBM: `130.4 GiB` for model weights (`2` bytes per parameter), `130.4 GiB` for gradients, `782.3 GiB` for 32-bit master weights plus momentum and variance buffers (`12` bytes per parameter), and `7.2 GiB` for activations.\n\nA single flagship H100 GPU holds only `80 GiB`, shown by the red dashed ceiling on the right panel. Why is this exciting? Instead of rewriting all 70 billion numbers, **QLoRA** freezes the pretrained weights in compact 4-bit form and trains only tiny low-rank adapter matrices. On the right, the stacked bar drops from `1,050.2 GiB` (Full BF16) to `48.1 GiB`, fitting comfortably under `80 GiB`. On the left, the blue curve shows relative **Frobenius error** (how much of the full weight update is missed) and the green curve shows captured task energy as adapter rank $r$ grows. Next, we zoom into why naive 4-bit compression breaks and how activation-aware scaling rescues it.",
      callout: "Freezing 4-bit base weights while training tiny low-rank adapters brings 70B fine-tuning from 1,050 GiB down to 48 GiB on one GPU.",
      presetPatch: { view: "peft", modelBillions: 70, method: "qlora", loraRank: 16 }
    },
    {
      id: "intro-l10-awq",
      kicker: "Salient Channel Protection",
      title: "Why Naive 4-Bit Rounding Breaks Outlier Features",
      body: "Slide 1 showed that compressing frozen weights to 4 bits unlocks massive memory savings, but shrinking every number from 16 bits to just 16 discrete rounding buckets is dangerous if done blindly. **Quantization** means snapping continuous floating-point weights onto a small grid of evenly or unevenly spaced levels. In real transformers, roughly `1%` of input activation coordinates $x_i$ carry giant spikes called **salient outlier channels**, represented here by one input coordinate with `12x` typical amplitude.\n\nWhy does a single rare spike ruin the entire layer? Because every neuron computes a weighted sum $y = \\sum_i w_i x_i$, any small weight rounding error $\\Delta w_i$ gets multiplied directly by $x_i$. On the left bar chart, **Naive Uniform** INT4 uses 15 evenly spaced bins and suffers `0.326` output mean squared error (MSE). **NF4 Quantile** (**NormalFloat4**) places 16 bins densely near zero to match bell-shaped weight statistics, cutting error to `0.166`, yet it still ignores which inputs are huge. **Activation-Aware Weight Quantization (AWQ)** multiplies each salient weight column by a scale factor $s = 3$ before rounding and divides its matching input $x_i$ by $s$, keeping $w_i x_i$ exact and slashing green MSE to `0.046`. Next, we examine how low-rank adapters learn new skills on top of those frozen weights.",
      callout: "Scaling salient weight columns up before 4-bit rounding shields outlier channels without needing mixed-precision hardware.",
      presetPatch: { view: "quant", quantBits: "4", useAwq: false }
    },
    {
      id: "intro-l10-peft",
      kicker: "Low-Rank Subspaces",
      title: "LoRA, DoRA & Projected Optimizer States",
      body: "Slide 2 protected the frozen pretrained weights $W_0$ from rounding noise; now we ask how to teach the model a new task without paying for full optimizer buffers. A matrix's **rank** is the number of independent directions needed to build it. When you fine-tune a large model on a specialized skill, the weight change $\\Delta W$ has rapid **singular-value decay**, meaning a handful of dominant directions carry almost all of the update energy. On the left panel, watch blue relative Frobenius error plunge and green captured energy surge past `99%` as adapter rank $r$ reaches `16`.\n\n**LoRA** (Low-Rank Adaptation) freezes $W_0$ and learns only two skinny matrices $B$ and $A$ whose product $BA$ has tiny rank $r \\ll d$. However, standard LoRA ties a column's length and direction together inside $W_0 + BA$, whereas full fine-tuning often rotates a vector's direction independently of resizing its length. **DoRA** (Weight-Decomposed Low-Rank Adaptation) adds a tiny trainable per-column magnitude vector $m$ to decouple length from direction. Meanwhile, **GaLore** keeps full BF16 weights for full-rank updates but projects gradients into a rank-$r$ subspace to shrink Adam buffers. Next, we explore how to combine several separately trained adapters with zero extra training.",
      callout: "Rapid singular-value decay lets rank-r adapters capture over 99% of task update energy while slashing optimizer HBM.",
      presetPatch: { view: "peft", modelBillions: 7, method: "dora", loraRank: 16 }
    },
    {
      id: "intro-l10-merge",
      kicker: "Zero-Training Composition",
      title: "Combining Specialist Adapters Without Sign Collapse",
      body: "Slides 1 through 3 showed how to train specialist models cheaply on a single GPU. Suppose one team fine-tunes a base model for coding and another team fine-tunes the exact same base for medical reasoning. Can we fuse both skills without retraining on combined data? Subtracting the shared base weights $W_{\\text{base}}$ from each specialist produces a **task vector** $\\tau_k = W_k - W_{\\text{base}}$, which points from the generalist checkpoint toward skill $k$. On the left circle, blue Task A and orange Task B sit separated by a **conflict angle** $\\theta$ between `0` and `180` degrees, and green shows the merged vector.\n\nWhen two tasks agree ($\\theta$ near `0` degrees), simple addition works cleanly. Once $\\theta$ passes `90` degrees (here `135` degrees), opposing signs on shared coordinates cancel each other out. On the right retention curves, **Linear Sum** drags both blue Retain A and orange Retain B down to `66.9%`. **Task Arithmetic** scales the sum by factor $\\lambda$, and **SLERP** walks smoothly along a spherical arc between two models. **TIES** goes further by trimming the smallest `35%` noisy entries, electing the dominant sign per coordinate, and averaging only agreeing deltas. This connects serving efficiency in [Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq) with distributed training memory in [Lab L.3](#lab=distributed-5d-parallelism-zero-fsdp); next, you take the controls.",
      callout: "Trimming low-magnitude parameter noise and resolving sign conflicts stops opposing task vectors from erasing each other.",
      presetPatch: { view: "merge", mergeMethod: "ties", mergeConflictDeg: 135, mergeLambda: 0.7 }
    }
  ],

  steps: [
    {
      id: "step-l10-quant",
      title: "Outlier Quantization & AWQ Scaling",
      body: "We begin inside the **Quant & AWQ** view at 4-bit precision, where one input coordinate acts as a `12x` outlier channel. Look at the left horizontal bar chart comparing output mean squared error (MSE) against the exact floating-point dot product. Orange **Naive Uniform** INT4 suffers `0.326` MSE because evenly spaced rounding bins waste resolution on rare extremes while distorting the critical outlier weight. Purple **NF4 Quantile** adapts bin spacing to Gaussian weight statistics and cuts error to `0.166`, yet it still treats every input channel equally.\n\nOn the right panel, the precision sweep tracks how error climbs as bit-width drops from BF16 to INT8 and INT4 for both orange Naive rounding and green AWQ protection. Your challenge is to keep 4-bit weight compression active while protecting the salient outlier channel so active output distortion falls cleanly below `0.06` MSE. Notice that bit-width never increases: the exact same 4-bit integer grid delivers more than `7x` lower error than naive INT4 once the outlier weight column is rescaled before rounding.",
      tryPrompt: "Keep 4-bit weight compression active and protect the salient outlier channel so active output distortion drops below 0.06 MSE.",
      presetPatch: { view: "quant", quantBits: "4", useAwq: false },
      visibleControls: ["view", "quantBits", "useAwq"],
      visibleLayers: ["quant"],
      focusHandles: ["precision-handle"],
      takeaway: "Scaling salient weight columns before 4-bit rounding cuts outlier-amplified output error by over 7x without adding extra bits.",
      whyExplanation: "You just applied the core mathematical trick behind Activation-Aware Weight Quantization (AWQ). In a 4-bit uniform quantizer, rounding step size is set by the tensor's largest weight entry. Multiplying the single weight column paired with the `12x` activation outlier by $s = 3$ lifts that weight relative to the fixed rounding grid, cutting its relative rounding error by a factor of three, while dividing the input activation by $s$ keeps the exact product $w_i x_i$ mathematically unchanged.",
      goal: {
        prompt: "Keep 4-bit compression active while cutting active output distortion below `0.06` MSE.",
        hint: "Leave Weight Precision on INT4 and enable the outlier scaling control that protects high-activation weight columns.",
        check: (sim: LabL10Sim) => {
          const res = computePeftQloraAndModelMerging({
            modelBillions: sim.modelBillions,
            loraRank: sim.loraRank,
            method: sim.method,
            quantBits: sim.quantBits,
            useAwq: sim.useAwq
          });
          return sim.view === "quant" && sim.quantBits === 4 && sim.useAwq && res.activeQuantMse < 0.06;
        },
        progressText: (sim: LabL10Sim) => {
          const res = computePeftQloraAndModelMerging({ quantBits: sim.quantBits, useAwq: sim.useAwq });
          return `${precisionLabel(sim.quantBits)} | AWQ: ${sim.useAwq ? "On" : "Off"} | Active MSE: ${res.activeQuantMse.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l10-1",
          kicker: "Outlier Amplification",
          title: "Why Salient Channels Dominate Rounding Error",
          body: "Before touching the quantization controls, let us trace why a tiny `1%` slice of channels causes almost all 4-bit accuracy collapse. Every linear layer computes a dot product $y = \\sum_i w_i x_i$, multiplying each weight $w_i$ by its paired input activation $x_i$. When rounding shifts a weight by a small quantization error $\\Delta w_i$, the resulting output error is $x_i \\Delta w_i$.\n\nBecause mean squared error squares that term into $(x_i \\Delta w_i)^2$, a single outlier input carrying `12x` normal amplitude amplifies its weight rounding noise by $12^2 = 144\\times$ compared to an ordinary coordinate. That hardware-and-statistics interaction explains why uniform 4-bit rounding collapses perplexity even when `99%` of weights look accurate. Protecting only the few columns paired with huge $|x_i|$ removes the bottleneck far more effectively than spending extra bits across the entire tensor.",
          callout: "Squared output error scales with $(x_i \\Delta w_i)^2$, so a 12x input outlier magnifies rounding distortion 144x."
        }
      ],
      formalization: {
        label: "AWQ Equivalent Scale Transform",
        formula: "Q(w \\cdot s) \\cdot \\frac{x}{s} \\approx w x, \\qquad \\text{Err}(y) \\propto \\frac{\\Delta_w}{s} |x|",
        citations: ["lin2023awq"]
      },
      microCheck: {
        question: "A 4-bit quantized transformer loses accuracy sharply because 1% of hidden channels have 12x larger activations than average. Why does AWQ rescue accuracy without adding mixed-precision hardware?",
        options: [
          "It allocates 8-bit integers only to the outlier weights and stores separate bit-packed lookup tables.",
          "It scales salient weight columns up by s > 1 before 4-bit rounding and divides the matching inputs by s, cutting relative rounding error while preserving the dot product.",
          "It clips all outlier activations to zero before matrix multiplication so rounding errors vanish.",
          "It retrains the full 16-bit model from scratch after every inference prompt."
        ],
        correctIndex: 1,
        hint: "Check what happens to both the exact product $(w \\cdot s)(x / s)$ and the rounding error on $w \\cdot s$.",
        explanation: "Multiplying salient weights by $s > 1$ makes them larger relative to the 4-bit rounding step, shrinking relative quantization noise, while dividing the paired input channel by $s$ keeps the exact dot product intact inside standard uniform INT4 kernels."
      }
    },
    {
      id: "step-l10-dora",
      title: "LoRA Rank-r Subspace & DoRA",
      body: "Now that Step 1 protected frozen weights against rounding noise, we move to **PEFT & Memory** to shape the trainable update itself. Look at the left singular-value decay plot for a task update matrix $\\Delta W$. The blue curve tracks relative **Frobenius error** (how far the rank-$r$ approximation sits from the full update), and the green curve tracks captured spectral energy from `0%` to `100%`. Right now, the orange dashed rank marker sits at a very tight bottleneck where error is `0.546` and nearly `30%` of task energy is lost.\n\nNotice also that standard LoRA couples vector length and direction inside $W_0 + BA$, forcing a narrow adapter to spend scarce capacity simply rescaling column lengths. Your goal is to switch to the magnitude-direction decomposed adaptation regime and expand the low-rank subspace until captured task energy clears `99%` (driving relative Frobenius error under `0.10`). Watch the orange marker slide down the blue error curve while right-panel HBM stays tiny.",
      tryPrompt: "Switch to the magnitude-direction decomposed adapter regime and expand the subspace until captured task energy clears 99% (Frobenius error below 0.10).",
      presetPatch: { view: "peft", modelBillions: 7, method: "lora", loraRank: 4 },
      visibleControls: ["view", "method", "loraRank"],
      visibleLayers: ["peft"],
      focusHandles: ["rank-handle"],
      takeaway: "Expanding adapter rank captures over 99% of rapidly decaying singular energy, and DoRA decouples column length from direction to match full tuning.",
      whyExplanation: "You just paired spectral rank capacity with geometric weight decomposition. Because fine-tuning deltas concentrate their variance in the leading singular modes, expanding rank from `4` to `16` cuts relative Frobenius error from `0.546` down to `0.094` (`99.1%` captured energy). Switching to DoRA frees the low-rank product $BA$ to focus purely on rotating normalized column directions while a dedicated vector $m$ learns column magnitudes independently.",
      goal: {
        prompt: "Select the magnitude-direction decomposed adapter regime and capture over `99%` of task-update energy (relative error under `0.10`).",
        hint: "Choose DoRA in the Adaptation Regime selector, then raise Adapter Rank until the left panel shows relative Frobenius error dropping below 0.10.",
        check: (sim: LabL10Sim) => sim.view === "peft" && sim.method === "dora" && sim.loraRank >= 16,
        progressText: (sim: LabL10Sim) => {
          const res = computePeftQloraAndModelMerging({
            modelBillions: sim.modelBillions,
            loraRank: sim.loraRank,
            method: sim.method
          });
          const capPct = (1 - res.activeRankError * res.activeRankError) * 100;
          return `Regime: ${methodLabel(sim.method)} | Energy: ${capPct.toFixed(1)}% | Err: ${res.activeRankError.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l10-2",
          kicker: "Vector Decomposition",
          title: "Magnitude vs Direction in Weight Updates",
          body: "Step 1 focused on shrinking frozen pretrained weights without destroying outlier channels. Now we turn to the trainable update $\\Delta W$ that adapts those weights to a new domain. Each column of a neural weight matrix is a vector with two independent geometric properties: its **magnitude** (length) and its **direction** (unit orientation).\n\nWhen researchers compared full fine-tuning against vanilla **LoRA**, they discovered a surprising gap: full fine-tuning often rotates a column's direction cleanly while barely changing its length, or adjusts length while keeping direction steady. Standard LoRA binds both changes tightly inside $W_0 + BA$, wasting low-rank capacity. **DoRA** fixes this by factoring the adapted weight into a trainable per-column length vector $m$ multiplying unit-normalized directional columns, adding only `0.004` bytes per parameter while closing the accuracy gap to full fine-tuning.",
          callout: "Factoring weights into trainable column magnitudes and normalized directions lets low-rank adapters mirror full fine-tuning dynamics."
        }
      ],
      formalization: {
        label: "LoRA & DoRA Parameterization",
        formula: "W_{\\text{LoRA}} = W_0 + B A, \\qquad W_{\\text{DoRA}} = m \\odot \\frac{W_0 + B A}{\\|W_0 + B A\\|_c}",
        citations: ["hu2022lora", "liu2024dora"]
      },
      microCheck: {
        question: "Why does DoRA often outperform standard LoRA at the same adapter rank r when compared against full fine-tuning?",
        options: [
          "DoRA converts all activations into 4-bit integers during the backward pass.",
          "DoRA deletes the frozen pretrained weight matrix W_0 so gradients flow faster.",
          "DoRA decouples a trainable column-wise magnitude vector from the normalized directional update, mirroring how full fine-tuning adjusts length and angle independently.",
          "DoRA replaces low-rank matrices with random Gaussian projections that never update."
        ],
        correctIndex: 2,
        hint: "Think about the two geometric pieces of every weight column: its length and its unit direction.",
        explanation: "Vanilla LoRA couples magnitude and directional changes inside $W_0 + BA$. DoRA explicitly learns per-column magnitudes $m$ separately from normalized directions $(W_0 + BA)/\\|W_0 + BA\\|_c$, matching full fine-tuning optimization trajectories at low rank."
      }
    },
    {
      id: "step-l10-qlora-galore",
      title: "QLoRA & GaLore Optimizer Memory",
      body: "Step 2 showed that rank-16 adapters capture over `99%` of task-update energy on a `7B` model. Now scale the exact same experiment up to a frontier `70B` model on the right stacked HBM bar chart. Each bar stacks four real hardware memory pools: blue **W** (weights), purple **Grad** (gradients), orange **Opt** (Adam optimizer states), and green **Act** (activations), plotted against the dashed red `80 GiB` single-GPU ceiling.\n\nNotice the surprise: even though standard `70B` LoRA shrinks orange optimizer states from `782.3 GiB` down to `6.1 GiB`, its blue frozen BF16 base weights still weigh `131.4 GiB`, pushing total HBM to `144.6 GiB` and failing to fit on one GPU! Meanwhile, **GaLore** shrinks optimizer states via projected gradients while keeping full BF16 weights (`130.4 GiB`) for full-rank updates. Keeping a frontier-scale model (`65B` or larger), choose the adaptation regime that brings total HBM safely below the dashed red `80 GiB` ceiling.",
      tryPrompt: "Keep a frontier-scale 70B-class model and choose the adaptation regime that compresses total HBM below the red 80 GiB single-GPU ceiling.",
      presetPatch: { view: "peft", modelBillions: 70, method: "lora", loraRank: 16 },
      visibleControls: ["view", "modelBillions", "method", "loraRank"],
      visibleLayers: ["peft"],
      focusHandles: ["rank-handle"],
      takeaway: "Fitting 70B training onto one 80 GiB GPU requires compressing both optimizer states (via adapters) and frozen base weights (via 4-bit NF4).",
      whyExplanation: "You just resolved the two-part memory bottleneck of large-scale fine-tuning. Low-rank adapters alone slash gradients and Adam moments (`1.0 GiB` plus `6.1 GiB` at `70B`, $r = 16$), yet leaving 70 billion frozen weights in 16-bit BF16 still consumes `131.4 GiB` of HBM. QLoRA packs those frozen weights into 4-bit NF4 with double-quantized block scales (`~0.53` bytes per parameter), dropping weight storage to `35.6 GiB` and total HBM to `48.1 GiB` with `31.9 GiB` of headroom below `80 GiB`.",
      goal: {
        prompt: "Keep the model at frontier 70B scale while bringing total GPU HBM below the `80 GiB` ceiling.",
        hint: "Watch the tall blue Weights segment: standard LoRA and GaLore keep 16-bit weights over 130 GiB, whereas one regime packs frozen weights into 4-bit NF4.",
        check: (sim: LabL10Sim) => {
          const res = computePeftQloraAndModelMerging({
            modelBillions: sim.modelBillions,
            loraRank: sim.loraRank,
            method: sim.method
          });
          return sim.view === "peft" && sim.modelBillions >= 65 && sim.method === "qlora" && res.fits80GiB;
        },
        progressText: (sim: LabL10Sim) => {
          const res = computePeftQloraAndModelMerging({
            modelBillions: sim.modelBillions,
            loraRank: sim.loraRank,
            method: sim.method
          });
          return `${sim.modelBillions}B ${methodLabel(sim.method)} | Total: ${res.totalGiB.toFixed(1)} GiB (limit 80 GiB)`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l10-3",
          kicker: "HBM Memory Ledger",
          title: "Where GPU Memory Actually Goes During Training",
          body: "Step 2 shrank the trainable parameter count with low-rank adapters, yet fitting a giant model on real hardware requires auditing all four HBM pools together. Standard mixed-precision **Adam** training stores `2` bytes per parameter for BF16 weights, `2` bytes for gradients, and `12` bytes for FP32 master weights plus running first and second moments, totaling `16` bytes per parameter before activations.\n\nThis reveals an honest engineering tradeoff between **QLoRA** and **GaLore**. QLoRA compresses *both* pools: adapters shrink optimizer states while 4-bit NF4 with double-quantized block scales compresses the frozen base weights almost `4x`, enabling single-GPU 70B fine-tuning at the cost of a frozen quantized backbone. GaLore keeps full 16-bit weights so the model can still make full-rank updates across training, projecting gradients into a slowly rotating rank-$r$ subspace to shrink Adam states while still needing multi-GPU weight sharding at `70B`.",
          callout: "Full Adam optimizer states take 6x more HBM than weights; QLoRA compresses both frozen weights and optimizer states."
        }
      ],
      formalization: {
        label: "Training HBM Memory Ledger",
        formula: "M_{\\text{QLoRA}} \\approx 0.53 P + 14 r_{\\text{frac}} P + M_{\\text{act}} \\;\\;\\text{bytes}",
        citations: ["dettmers2023qlora", "zhao2024galore"]
      },
      microCheck: {
        question: "At 70B parameters and adapter rank r = 16, why does standard LoRA still overflow an 80 GiB H100 GPU while QLoRA fits with over 30 GiB to spare?",
        options: [
          "Standard LoRA still stores the frozen 70B base weights in 16-bit precision (~130 GiB), whereas QLoRA compresses those frozen weights to 4-bit NF4 (~36 GiB).",
          "Standard LoRA computes gradients in 64-bit double precision on every attention layer.",
          "QLoRA discards all transformer feed-forward blocks during backpropagation.",
          "QLoRA trains at rank r = 256 so optimizer states shrink to zero."
        ],
        correctIndex: 0,
        hint: "Inspect the blue Weights block in the stacked HBM ledger when switching between LoRA and QLoRA.",
        explanation: "LoRA slashes gradients and Adam states for the tiny adapter, but the frozen 70B BF16 base tensor alone still takes ~130.4 GiB. QLoRA quantizes that frozen base to 4-bit NF4 with double quantization, dropping total HBM to 48.1 GiB."
      }
    },
    {
      id: "step-l10-ties",
      title: "Model Merging & Sign Interference",
      body: "Step 3 let us train specialized models cheaply on one GPU; now suppose you have two specialists trained from the same base checkpoint and want to merge their skills without retraining. Switch to **Model Merging**, where the left circle displays blue Task A, orange Task B, and the green merged vector separated by an obtuse conflict angle (`135` degrees, conflict norm `3.57`). The right chart sweeps task retention across angles from `0` to `180` degrees.\n\nRight now, naive **Linear Sum** simply adds both task vectors coordinate by coordinate. Because many coordinates have opposite signs at `135` degrees, useful updates cancel directly and pull both blue Retain A and orange Retain B down to `66.9%`. Keeping the two tasks in severe obtuse conflict, switch to the merging rule that trims low-magnitude clutter and resolves sign collisions per coordinate, then observe how retention and the green vector shift.",
      tryPrompt: "Keep the two task vectors in severe obtuse conflict and switch from naive summation to the trim-and-sign-election rule to break destructive cancellation.",
      presetPatch: { view: "merge", mergeMethod: "sum", mergeConflictDeg: 135, mergeLambda: 0.7 },
      visibleControls: ["view", "mergeMethod", "mergeConflictDeg", "mergeLambda"],
      visibleLayers: ["merge"],
      focusHandles: ["conflict-handle"],
      takeaway: "Trimming low-magnitude parameter noise and electing majority signs stops conflicting task vectors from cancelling each other during merging.",
      whyExplanation: "You just saw how **TIES-Merging** resolves weight-space interference. Most entries inside a fine-tuned task vector are tiny redundant perturbations rather than task-critical weights. Zeroing out the smallest `35%` magnitudes prevents noisy coordinates from flipping the sign of important features; electing each coordinate's dominant sign and averaging only agreeing entries eliminates direct `+` against `-` cancellation, boosting the stronger Task A retention from `66.9%` to `73.4%` while highlighting the honest tradeoff that contested ties favor the higher-magnitude task (`57.1%` on Task B).",
      goal: {
        prompt: "Under severe obtuse task conflict, apply the trim, sign-election, and disjoint-merge rule.",
        hint: "Leave the conflict angle strongly obtuse (wide opposing arrows) and choose TIES in the Merging Rule selector.",
        check: (sim: LabL10Sim) => sim.view === "merge" && sim.mergeConflictDeg >= 120 && sim.mergeMethod === "ties",
        progressText: (sim: LabL10Sim) => `Rule: ${mergeLabel(sim.mergeMethod)} | Angle: ${sim.mergeConflictDeg} deg`
      },
      bridgePages: [
        {
          id: "bridge-l10-4",
          kicker: "Sign Interference",
          title: "Task Vectors and Constructive Interference",
          body: "Step 3 showed how single-GPU fine-tuning makes it practical to train many specialist models from one shared foundation checkpoint. Merging those specialists without fresh training starts by forming each model's **task vector**, defined as the displacement $\\tau_k = W_k - W_{\\text{base}}$ from the base weights. When two task vectors point roughly along the same direction (small angle $\\theta$), adding them reinforces shared skills.\n\nOnce $\\theta$ widens past `90` degrees, two subtle artifacts ruin naive addition: **redundant parameter noise** (tiny near-zero deltas cluttering every coordinate) and **sign conflict** (one specialist pushing a weight positive while another pushes it negative). **Task Arithmetic** rescales the sum by $\\lambda$ and **SLERP** walks along a spherical path between two vectors, whereas **TIES** directly attacks both failure modes in three stages: Trim small deltas, Elect the majority-mass sign, and Merge only agreeing coordinates.",
          callout: "TIES removes low-magnitude clutter and resolves sign tug-of-war before averaging surviving parameter deltas."
        }
      ],
      formalization: {
        label: "TIES Trim-Elect-Merge Rule",
        formula: "\\tau_{\\text{TIES}} = \\lambda \\cdot \\operatorname{Merge}\\Big(\\operatorname{ElectSign}\\big(\\operatorname{Trim}_k(\\tau_A), \\operatorname{Trim}_k(\\tau_B)\\big)\\Big)",
        citations: ["ilharco2023taskarith", "yadav2023ties"]
      },
      microCheck: {
        question: "Two specialists fine-tuned from the same base model have opposing signs on many shared weights. What are the three sequential steps TIES-Merging uses to prevent destructive cancellation?",
        options: [
          "Quantize weights to 4-bit integers, decompose column magnitudes, and rescale outlier activations.",
          "Trim low-magnitude noisy deltas to zero, elect the dominant consensus sign per coordinate, and average only the values matching that sign.",
          "Freeze the attention heads, run one epoch of AdamW on combined data, and average checkpoints.",
          "Rotate all weight columns by 90 degrees so the task vectors become orthogonal."
        ],
        correctIndex: 1,
        hint: "Unpack the acronym TIES: Trim, Elect Sign, and Disjoint Merge.",
        explanation: "TIES first trims small redundant entries to zero, next elects the sign carrying the larger total magnitude at each coordinate, and finally averages only the surviving deltas that agree with that elected sign."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-l10-awq",
      title: "Activation-Aware Quantization",
      question: "A 7B model loses almost all reasoning accuracy under uniform INT4 weight quantization even though 99% of weights round cleanly. What physical interaction in the matrix product causes this collapse, and how does AWQ fix it?",
      options: [
        "INT4 integers cannot encode negative signs, so AWQ shifts every weight upward by a constant bias.",
        "A tiny 1% slice of large activation outlier channels magnifies weight rounding error quadratically; AWQ scales those salient weight columns up before rounding and divides inputs by the same factor.",
        "Uniform INT4 shrinks the BPE vocabulary size, so AWQ restores missing tokens via NF4 quantiles.",
        "LoRA adapters require 64-bit precision, so AWQ converts frozen weights back into FP32 during decoding."
      ],
      correctIndex: 1,
      hint: "In $y = \\sum_i w_i x_i$, ask what happens to $(x_i \\Delta w_i)^2$ when one input $x_i$ is 12x larger than normal.",
      explanation: "Because output MSE scales with $(x_i \\Delta w_i)^2$, rare giant input activations blow up rounding noise on their paired weight columns. Multiplying salient weights by $s > 1$ before rounding and dividing $x_i$ by $s$ shrinks relative rounding error while keeping $w_i x_i$ exact."
    },
    {
      id: "quiz-l10-nf4",
      title: "NormalFloat4 Quantile Design",
      question: "Why does QLoRA's 4-bit NormalFloat (NF4) data type achieve lower quantization distortion than uniform INT4 on pretrained transformer weights even before outlier scaling?",
      options: [
        "Pretrained weights are uniformly distributed across [0, 1], so NF4 drops all negative quantization bins.",
        "NF4 allocates 8 bits to attention layers and 0 bits to feed-forward layers.",
        "Pretrained weights follow an approximately zero-centered bell curve, so NF4 places its 16 levels at equal-probability normal quantiles with higher density near zero.",
        "NF4 stores every layer's full singular value decomposition instead of weight entries."
      ],
      correctIndex: 2,
      hint: "Compare where most pretrained neural network weights cluster versus where uniform grids place their bins.",
      explanation: "Pretrained weights cluster tightly around zero like a zero-mean Gaussian. Uniform INT4 wastes levels in sparse extremes, whereas NF4 places its 16 bins at equal-probability quantiles of $\\mathcal{N}(0, 1)$, concentrating precision where weights actually live."
    },
    {
      id: "quiz-l10-galore",
      title: "GaLore vs QLoRA Tradeoff",
      question: "An engineering team needs full-rank weight updates across pretraining rather than frozen adapters, yet Adam optimizer states are overflowing GPU HBM. How does GaLore reduce memory compared to QLoRA?",
      options: [
        "GaLore keeps full BF16 weights trainable and projects gradients into a slowly updated rank-r subspace so Adam momentum and variance buffers shrink dramatically.",
        "GaLore quantizes the frozen base model into 2-bit integers and disables gradient computation on attention layers.",
        "GaLore merges two specialist checkpoints with SLERP instead of running gradient descent.",
        "GaLore removes the first-moment buffer from Adam while keeping all weights in FP64."
      ],
      correctIndex: 0,
      hint: "Contrast which memory pool stays full-rank (weights vs optimizer states) in GaLore compared to QLoRA.",
      explanation: "Adam states take 12 bytes per parameter (6x more than BF16 weights). GaLore keeps full BF16 weights updatable while projecting gradients into a low-rank SVD subspace so Adam states live in tiny rank-r buffers; QLoRA instead freezes 4-bit NF4 base weights and trains adapters."
    },
    {
      id: "quiz-l10-dora",
      title: "DoRA Magnitude-Direction Split",
      question: "At a small adapter rank r, a vanilla LoRA model struggles to match full fine-tuning accuracy because weight updates need to rotate column directions without stretching column norms. How does DoRA address this?",
      options: [
        "DoRA doubles the quantization bit-width of the frozen base weights from 4 bits to 8 bits.",
        "DoRA replaces softmax attention with linear state-space recurrences.",
        "DoRA trims the bottom 35% of adapter parameters after every batch.",
        "DoRA factors the adapted matrix into a trainable per-column magnitude vector multiplying unit-normalized directional columns updated by LoRA."
      ],
      correctIndex: 3,
      hint: "Remember the two geometric components of each weight column vector: length and unit orientation.",
      explanation: "DoRA separates column norm scaling (a dedicated trainable magnitude vector $m$) from normalized directional updates $(W_0 + BA)/\\|W_0 + BA\\|_c$, allowing low-rank updates to mimic full fine-tuning's independent magnitude-direction dynamics."
    },
    {
      id: "quiz-l10-ties",
      title: "Task Conflict & TIES Merging",
      question: "You combine two specialist models fine-tuned from the same base checkpoint whose task vectors meet at a 150-degree conflict angle. Why does naive Linear Sum degrade both tasks, and what does TIES change?",
      options: [
        "Linear Sum doubles the parameter count, while TIES compresses weights back into 4-bit NF4.",
        "Opposing signs and noisy low-magnitude deltas cancel task-critical weights under Linear Sum; TIES trims small deltas, elects the dominant sign per coordinate, and averages only agreeing entries.",
        "Linear Sum breaks causal masking during inference, while TIES restores autoregressive decoding.",
        "Linear Sum ignores the shared base weights W_base, while TIES discards both task vectors."
      ],
      correctIndex: 1,
      hint: "Picture adding $+0.8$ and $-0.7$ on the same weight coordinate alongside hundreds of tiny noisy entries.",
      explanation: "At obtuse conflict angles, opposite-sign coordinates cancel each other out and noisy small deltas distort surviving signs. TIES eliminates low-magnitude clutter first, elects the majority-mass sign per coordinate, and merges only agreeing entries."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-l10-hook",
      slideId: "intro-l10-hook",
      title: "The 16-Byte Mixed-Precision Adam HBM Ledger",
      category: "systems",
      markdown: "In standard mixed-precision training with AdamW, each model parameter consumes `16` bytes of HBM before activations: `2` bytes for the BF16 weight copy, `2` bytes for BF16 gradients, `4` bytes for the FP32 master weight copy needed to avoid underflow on small updates, and `8` bytes for FP32 first and second moments $(m_t, v_t)$. For $P = 70 \\times 10^9$ parameters, static storage alone reaches $16P / 2^{30} \\approx 1,043.1\\text{ GiB}$ plus activations, overflowing a single `80 GiB` H100 by more than `13x`. QLoRA [@dettmers2023qlora] compresses both the frozen base tensor (`~0.53 B/param`) and the trainable optimizer pool (`14 r_{\\text{frac}} P`), reducing total HBM to `48.1 GiB`.",
      formula: "M_{\\text{full}} = \\frac{(2 + 2 + 4 + 8) P}{2^{30}} + M_{\\text{act}} \\;\\;\\text{GiB}",
      citations: ["dettmers2023qlora", "rajbhandari2020zero"]
    },
    {
      id: "dd-intro-l10-awq",
      slideId: "intro-l10-awq",
      title: "NormalFloat4 Quantiles vs Activation-Aware Scaling",
      category: "architecture",
      markdown: "Post-training quantization maps weights to $2^b$ levels, cutting memory bandwidth by up to $4\\times$ at $b = 4$. Uniform symmetric INT4 uses step $\\Delta = \\max|w| / (2^{b-1}-1)$, wasting resolution in sparse Gaussian tails. QLoRA [@dettmers2023qlora] derives **NF4** by placing levels at equal-probability quantiles of $\\mathcal{N}(0,1)$, which is information-theoretically optimal for normally distributed weights. However, neither uniform INT4 nor NF4 accounts for input magnitude $x_i$; AWQ [@lin2023awq] computes per-channel scales $s_i$ strictly from activation statistics so outlier channels suffer minimal distortion without mixed-precision kernels.",
      formula: "q_i = \\frac{1}{2}\\left(\\Phi^{-1}\\!\\left(\\frac{i}{2^b+1}\\right) + \\Phi^{-1}\\!\\left(\\frac{i+1}{2^b+1}\\right)\\right), \\qquad y = Q(W \\operatorname{diag}(s))\\,(\\operatorname{diag}(s)^{-1} x)",
      citations: ["lin2023awq", "dettmers2023qlora"]
    },
    {
      id: "dd-intro-l10-peft",
      slideId: "intro-l10-peft",
      title: "Intrinsic Dimensionality and Eckart-Young Low-Rank Bounds",
      category: "theory",
      markdown: "By the Eckart-Young-Mirsky theorem, the best rank-$r$ approximation to a fine-tuning update matrix $\\Delta W = U \\Sigma V^\\top$ in Frobenius norm truncates singular values beyond index $r$, yielding relative error $\\sqrt{\\sum_{i>r}\\sigma_i^2 / \\sum_i \\sigma_i^2}$. LoRA [@hu2022lora] exploits rapid empirical decay in $\\sigma_i$ by parameterizing $\\Delta W = (\\alpha/r) BA$ with $A$ initialized randomly and $B = 0$ so training begins identically at $W_0$. DoRA [@liu2024dora] refines this low-rank subspace by factoring out a column-wise scalar norm vector $m$ to decouple radial scaling from angular rotation.",
      formula: "\\frac{\\|\\Delta W - \\Delta W_r\\|_F}{\\|\\Delta W\\|_F} = \\sqrt{\\frac{\\sum_{i=r+1}^{n} \\sigma_i^2}{\\sum_{i=1}^{n} \\sigma_i^2}}",
      citations: ["hu2022lora", "liu2024dora"]
    },
    {
      id: "dd-intro-l10-merge",
      slideId: "intro-l10-merge",
      title: "Linear Mode Connectivity and Task Vector Algebra",
      category: "theory",
      markdown: "Task Arithmetic [@ilharco2023taskarith] builds on linear mode connectivity: models fine-tuned from a common pretrained anchor $W_{\\text{base}}$ often occupy a shared low-loss basin where displacements $\\tau_k = W_k - W_{\\text{base}}$ behave approximately linearly. Adding $\\tau_A + \\tau_B$ composes capabilities, while subtracting $-\\tau_{\\text{toxic}}$ can unlearn undesirable traits. When tasks conflict geometrically (obtuse angle $\\theta > 90^\\circ$), linear addition suffers destructive interference across shared coordinates, motivating TIES [@yadav2023ties] and spherical interpolation (SLERP).",
      formula: "W_{\\text{composed}} = W_{\\text{base}} + \\lambda \\sum_{k=1}^{K} \\tau_k, \\qquad \\tau_k = W_k - W_{\\text{base}}",
      citations: ["ilharco2023taskarith", "yadav2023ties"]
    },
    {
      id: "dd-bridge-l10-1",
      slideId: "bridge-l10-1",
      title: "Quadratic Error Amplification From Systematic Activation Outliers",
      category: "theory",
      markdown: "In transformer layers beyond roughly `6B` parameters, systematic feature outliers emerge consistently in a tiny subset of hidden dimensions across almost every token. Expanding the squared output perturbation $\\mathbb{E}[(y - \\hat{y})^2] = \\sum_i \\mathbb{E}[x_i^2]\\,\\mathbb{E}[(\\Delta w_i)^2]$ shows that error variance scales with $x_i^2$, so a `12x` channel contributes `144x` as much squared error per unit rounding step. AWQ [@lin2023awq] demonstrates that protecting just `0.1%` to `1%` of salient weight channels via equivalent diagonal rescaling recovers almost all lost perplexity while keeping weight-only INT4 matmul kernels fast.",
      formula: "\\mathbb{E}\\!\\left[(y - \\hat{y})^2\\right] = \\sum_{i=1}^{d} x_i^2 \\, \\mathbb{E}\\!\\left[\\Delta w_i^2\\right] \\approx \\sum_{i=1}^{d} \\frac{x_i^2 \\Delta_i^2}{12 s_i^2}",
      citations: ["lin2023awq"]
    },
    {
      id: "dd-step-l10-quant",
      slideId: "step-l10-quant",
      title: "AWQ Scale Search and Hardware Kernel Fusion",
      category: "systems",
      markdown: "Choosing the optimal per-channel scale $s_i$ in AWQ [@lin2023awq] balances two opposing effects: increasing $s_i$ shrinks relative quantization error on salient column $i$ by $1/s_i$, yet making $s_i$ too large expands the group's dynamic range $\\max|w \\cdot s|$ and coarsens rounding for neighboring non-salient weights. AWQ resolves this via a fast 1D grid search over $s_i = s_{X,i}^{\\alpha}$ with $\\alpha \\in [0, 1]$ calibrated on a small activation set, then fuses $1/s_i$ into the preceding RMSNorm or LayerNorm scale so inference adds zero runtime overhead.",
      formula: "\\alpha^* = \\arg\\min_{\\alpha \\in [0, 1]} \\left\\| Q(W \\cdot s_X^\\alpha)(s_X^{-\\alpha} \\odot X) - W X \\right\\|_F^2",
      citations: ["lin2023awq", "kwon2023vllm"]
    },
    {
      id: "dd-bridge-l10-2",
      slideId: "bridge-l10-2",
      title: "Directional vs Magnitude Correlation in Full Fine-Tuning",
      category: "architecture",
      markdown: "Liu et al. [@liu2024dora] analyzed how weight columns evolve during full fine-tuning versus LoRA [@hu2022lora] by measuring changes in Euclidean norm $\\Delta M$ against directional cosine changes $\\Delta D$. Full fine-tuning exhibits a slight negative correlation between $\\Delta M$ and $\\Delta D$ (subtle directional adjustments paired with independent scaling), whereas vanilla LoRA enforces a rigid positive proportionality because both effects flow through the single low-rank additive term $BA$. Decoupling $m$ in DoRA restores full fine-tuning's negative-slope learning pattern while still allowing $m$ and $BA$ to fold back into one weight matrix at inference time for zero latency overhead.",
      formula: "W' = m \\odot \\frac{W_0 + BA}{\\|W_0 + BA\\|_c}, \\qquad \\nabla_m \\mathcal{L} \\perp \\text{unit-sphere tangent of } W'",
      citations: ["liu2024dora", "hu2022lora"]
    },
    {
      id: "dd-step-l10-dora",
      slideId: "step-l10-dora",
      title: "Gradient Flow and Zero-Overhead Inference Merging in DoRA",
      category: "systems",
      markdown: "During training, DoRA [@liu2024dora] treats the column norm denominator $c = \\|W_0 + BA\\|_c$ as a detached constant in the backward pass to avoid expensive second-order normalization graphs while keeping gradient direction accurate, reducing training memory overhead to a small fraction of vanilla LoRA [@hu2022lora]. Once fine-tuning finishes, the scalar magnitude vector $m$ and normalized matrix $(W_0 + BA)/c$ multiply together offline into a single static weight matrix $W_{\\text{merged}}$, delivering identical serving throughput to the unadapted base model.",
      formula: "\\nabla_{V'} \\mathcal{L} = \\frac{m}{\\|V'\\|_c} \\left(I - \\frac{V' V'^\\top}{\\|V'\\|_c^2}\\right) \\nabla_{W'} \\mathcal{L}, \\qquad V' = W_0 + BA",
      citations: ["liu2024dora", "hu2022lora"]
    },
    {
      id: "dd-bridge-l10-3",
      slideId: "bridge-l10-3",
      title: "Double Quantization, Paged Optimizers, and GaLore Subspace Projection",
      category: "systems",
      markdown: "QLoRA [@dettmers2023qlora] eliminates even metadata bloat by applying **double quantization**: quantizing the 32-bit blockwise scaling constants (one per 64 weights) down to 8-bit floats saves an extra `0.37` bits per parameter, bringing effective frozen weight cost to `~0.53` bytes per parameter. In contrast, GaLore [@zhao2024galore] targets full-parameter training where low-rank adapters underfit: it computes a periodic truncated SVD of the gradient $G_t \\approx P_t R_t Q_t^\\top$ every few hundred steps, maintains Adam states solely in the compact projected space $R_t = P_t^\\top G_t$, and projects updates back to full matrix dimensions.",
      formula: "R_t = P_t^\\top G_t \\in \\mathbb{R}^{r \\times n}, \\qquad \\tilde{G}_t = P_t \\, \\text{Adam}(R_t), \\qquad W_{t+1} = W_t - \\eta \\tilde{G}_t",
      citations: ["dettmers2023qlora", "zhao2024galore"]
    },
    {
      id: "dd-step-l10-qlora-galore",
      slideId: "step-l10-qlora-galore",
      title: "Compute vs Memory Tradeoffs of Dequantized NF4 Matmuls",
      category: "systems",
      markdown: "Fitting a 70B fine-tune onto one `80 GiB` GPU via QLoRA [@dettmers2023qlora] trades extra compute cycles for massive HBM savings. Each linear layer stores weights in compact 4-bit NF4 storage dtype, then dequantizes tiles on the fly into BF16 compute dtype inside registers for forward and backward matrix multiplications. While dequantization adds roughly `25%` to `40%` step latency compared to native BF16 when memory is plentiful, it removes multi-node all-reduce communication across 8+ GPUs [@rajbhandari2020zero], making single-node fine-tuning dramatically cheaper in total hardware cost.",
      formula: "Y_{\\text{BF16}} = X_{\\text{BF16}} \\cdot \\operatorname{doubleDequant}(c_1^{\\text{FP32}}, c_2^{\\text{FP8}}, W^{\\text{NF4}}) + X_{\\text{BF16}} A^\\top B^\\top",
      citations: ["dettmers2023qlora", "rajbhandari2020zero"]
    },
    {
      id: "dd-bridge-l10-4",
      slideId: "bridge-l10-4",
      title: "Geometry of SLERP vs Coordinate-Wise Task Interference",
      category: "theory",
      markdown: "High-dimensional random weight vectors concentrate on a thin hyperspherical shell of nearly constant norm. Straight-line linear interpolation $(1 - t)W_A + t W_B$ cuts through the interior of the sphere, shrinking weight norm and hurting layer normalization calibration when the angle $\\Omega$ between $W_A$ and $W_B$ is wide. Spherical Linear Interpolation (**SLERP**) preserves norm along the great-circle geodesic, while Task Arithmetic [@ilharco2023taskarith] and TIES [@yadav2023ties] operate directly in tangent displacement space $\\tau_k = W_k - W_{\\text{base}}$ so more than two specialists can be merged simultaneously.",
      formula: "\\operatorname{SLERP}(\\tau_A, \\tau_B; t) = \\frac{\\sin((1-t)\\Omega)}{\\sin \\Omega}\\tau_A + \\frac{\\sin(t\\Omega)}{\\sin \\Omega}\\tau_B",
      citations: ["ilharco2023taskarith", "yadav2023ties"]
    },
    {
      id: "dd-step-l10-ties",
      slideId: "step-l10-ties",
      title: "TIES Disjoint Mean and Contested-Coordinate Asymmetry",
      category: "architecture",
      markdown: "Yadav et al. [@yadav2023ties] proved empirically that two distinct mechanisms degrade multi-task merging: over `70%` of fine-tuned delta entries are small noisy perturbations that interfere with real features, and sign disagreement across tasks shrinks surviving magnitudes toward zero when averaged naively. By keeping only top-$k\\%$ entries per task vector, electing $\\gamma_m = \\operatorname{sgn}(\\sum_k \\tilde{\\tau}_{k,m})$, and averaging strictly over tasks matching $\\gamma_m$, TIES prevents mutual cancellation. When two tasks clash directly on a coordinate, the stronger-magnitude delta wins the sign election, explaining why Retain A and Retain B split asymmetrically at obtuse angles.",
      formula: "\\gamma_m = \\operatorname{sgn}\\!\\left(\\sum_{k=1}^{K} \\tilde{\\tau}_{k,m}\\right), \\qquad \\tau_{\\text{TIES}, m} = \\frac{\\lambda}{|\\mathcal{A}_m|} \\sum_{k \\in \\mathcal{A}_m} \\tilde{\\tau}_{k,m}",
      citations: ["yadav2023ties", "ilharco2023taskarith"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL10Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    if (sim.view === "quant") {
      const innerLeft: SafeRect = {
        x: panels.left.x + 12,
        y: panels.left.y + 34,
        w: Math.max(40, panels.left.w - 24),
        h: Math.max(40, panels.left.h - 46),
        cx: panels.left.x + panels.left.w * 0.5,
        cy: panels.left.y + panels.left.h * 0.5,
        fullW: panels.left.w,
        fullH: panels.left.h
      };
      const frac = sim.quantBits === 16 ? 0.2 : sim.quantBits === 8 ? 0.5 : 0.8;
      return [
        {
          id: "precision-handle",
          x: clamp(innerLeft.x + innerLeft.w * frac, innerLeft.x + 16, innerLeft.x + innerLeft.w - 16),
          y: clamp(innerLeft.y + innerLeft.h - 10, innerLeft.y + 20, innerLeft.y + innerLeft.h - 8),
          radius: 10,
          label: precisionLabel(sim.quantBits)
        }
      ];
    }

    if (sim.view === "peft") {
      const innerLeft: SafeRect = {
        x: panels.left.x + 10,
        y: panels.left.y + (panels.left.h < 148 ? 22 : 34),
        w: Math.max(40, panels.left.w - 20),
        h: Math.max(40, panels.left.h - 44),
        cx: panels.left.x + panels.left.w * 0.5,
        cy: panels.left.y + panels.left.h * 0.5,
        fullW: panels.left.w,
        fullH: panels.left.h
      };
      const { gx, gy, gw, gh } = getSvdPlotRect(innerLeft);
      const t = (sim.loraRank - 2) / 62;
      return [
        {
          id: "rank-handle",
          x: clamp(gx + t * gw, gx + 6, gx + gw - 6),
          y: clamp(gy + gh * 0.55, gy + 12, gy + gh - 10),
          radius: 10,
          label: `r=${sim.loraRank}`
        }
      ];
    }

    const innerLeft: SafeRect = {
      x: panels.left.x + 10,
      y: panels.left.y + (panels.left.h < 148 ? 22 : 34),
      w: Math.max(40, panels.left.w - 20),
      h: Math.max(40, panels.left.h - 44),
      cx: panels.left.x + panels.left.w * 0.5,
      cy: panels.left.y + panels.left.h * 0.5,
      fullW: panels.left.w,
      fullH: panels.left.h
    };
    const { cx, cy, radius } = getMergeCenter(innerLeft);
    const rad = (-sim.mergeConflictDeg * Math.PI) / 180;
    return [
      {
        id: "conflict-handle",
        x: cx + Math.cos(rad) * radius,
        y: cy + Math.sin(rad) * radius,
        radius: 10,
        label: panels.left.h < 120 ? undefined : `${sim.mergeConflictDeg} deg`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL10Sim) => {
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    if (handleId === "precision-handle") {
      const innerX = panels.left.x + 12;
      const innerW = Math.max(40, panels.left.w - 24);
      const frac = clamp((pointer.x - innerX) / innerW, 0, 1);
      const nextBits: 4 | 8 | 16 = frac < 0.36 ? 16 : frac < 0.68 ? 8 : 4;
      sim.quantBits = nextBits;
      sim.lastParamsKey = makeParamsKey(sim);
      pointer.setParam?.("quantBits", String(nextBits));
      return;
    }

    if (handleId === "rank-handle") {
      const innerLeft: SafeRect = {
        x: panels.left.x + 10,
        y: panels.left.y + (panels.left.h < 148 ? 22 : 34),
        w: Math.max(40, panels.left.w - 20),
        h: Math.max(40, panels.left.h - 44),
        cx: panels.left.x + panels.left.w * 0.5,
        cy: panels.left.y + panels.left.h * 0.5,
        fullW: panels.left.w,
        fullH: panels.left.h
      };
      const { gx, gw } = getSvdPlotRect(innerLeft);
      const t = clamp((pointer.x - gx) / Math.max(20, gw), 0, 1);
      const nextRank = clamp(Math.round((2 + t * 62) / 2) * 2, 2, 64);
      sim.loraRank = nextRank;
      sim.lastParamsKey = makeParamsKey(sim);
      pointer.setParam?.("loraRank", nextRank);
      return;
    }

    if (handleId === "conflict-handle") {
      const innerLeft: SafeRect = {
        x: panels.left.x + 10,
        y: panels.left.y + (panels.left.h < 148 ? 22 : 34),
        w: Math.max(40, panels.left.w - 20),
        h: Math.max(40, panels.left.h - 44),
        cx: panels.left.x + panels.left.w * 0.5,
        cy: panels.left.y + panels.left.h * 0.5,
        fullW: panels.left.w,
        fullH: panels.left.h
      };
      const { cx, cy } = getMergeCenter(innerLeft);
      const dx = pointer.x - cx;
      const dy = pointer.y - cy;
      let deg = (-Math.atan2(dy, dx) * 180) / Math.PI;
      if (deg < 0) deg = Math.abs(deg);
      const nextDeg = clamp(Math.round(deg / 5) * 5, 0, 180);
      sim.mergeConflictDeg = nextDeg;
      sim.lastParamsKey = makeParamsKey(sim);
      pointer.setParam?.("mergeConflictDeg", nextDeg);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL10Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computePeftQloraAndModelMerging({
      modelBillions: sim.modelBillions,
      loraRank: sim.loraRank,
      method: sim.method,
      quantBits: sim.quantBits,
      useAwq: sim.useAwq,
      mergeMethod: sim.mergeMethod,
      mergeConflictDeg: sim.mergeConflictDeg,
      mergeLambda: sim.mergeLambda
    });

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTitle =
      sim.view === "quant"
        ? `Outlier Weight Distortion (${precisionLabel(sim.quantBits)})`
        : sim.view === "peft"
        ? `Task Update SVD Decay (r=${sim.loraRank})`
        : `Task Vector Interference (${sim.mergeConflictDeg} deg)`;
    const rightTitle =
      sim.view === "quant"
        ? "Precision Sweep: Naive vs NF4 vs AWQ"
        : sim.view === "peft"
        ? `GPU HBM Footprint (${sim.modelBillions}B)`
        : `Retention vs Conflict (${mergeLabel(sim.mergeMethod)})`;

    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, leftTitle, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, rightTitle, undefined, PALETTE.purple);

    const compactL = left.w < 260 || left.h < 180;
    const compactR = right.w < 260 || right.h < 180;

    if (sim.view === "quant") {
      // Left panel: Comparison bars + outlier channel schematic
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const bx = left.x + 8;
      const bw = Math.max(60, left.w - 16);
      const barAreaH = Math.min(left.h * 0.56, 120);
      const rows = [
        { label: "Naive Uniform", val: res.naiveQuantMse, color: PALETTE.orange, active: !sim.useAwq && sim.method !== "qlora" },
        { label: "NF4 Quantile", val: res.nf4QuantMse, color: PALETTE.purple, active: !sim.useAwq && sim.method === "qlora" },
        { label: "AWQ Protected", val: res.awqQuantMse, color: PALETTE.green, active: sim.useAwq }
      ];
      const maxMse = 0.40;
      const rowStep = Math.max(18, barAreaH / 3);
      const labelW = compactL ? 80 : 102;
      const valW = 46;
      const trackW = Math.max(24, bw - labelW - valW - 10);

      rows.forEach((row, idx) => {
        const ry = left.y + 6 + idx * rowStep;
        const barH = Math.max(9, Math.min(16, rowStep - 7));
        if (row.active) {
          ctx.fillStyle = "rgba(42, 120, 214, 0.08)";
          ctx.fillRect(bx - 2, ry - 2, bw + 4, barH + 4);
        }
        ctx.fillStyle = PALETTE.ink;
        ctx.font = compactL ? "600 9px sans-serif" : "600 10px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(row.label, bx + 2, ry + barH * 0.5);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx + labelW, ry, trackW, barH);
        const fillW = row.val <= 1e-6 ? 0 : clamp(row.val / maxMse, 0, 1) * trackW;
        ctx.fillStyle = row.color;
        ctx.fillRect(bx + labelW, ry, fillW, barH);

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px monospace";
        ctx.textAlign = "right";
        ctx.fillText(row.val.toFixed(3), bx + bw - 2, ry + barH * 0.5);
      });

      // Channel outlier callout box when vertical room permits
      const boxY = left.y + 10 + 3 * rowStep;
      const boxH = left.y + left.h - 24 - boxY;
      if (boxH >= 32) {
        ctx.fillStyle = PALETTE.soft;
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.fillRect(bx, boxY, bw, boxH);
        ctx.strokeRect(bx, boxY, bw, boxH);
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.font = compactL ? "9px sans-serif" : "10px sans-serif";
        ctx.fillText(
          sim.useAwq
            ? "Salient channel x0=12 scaled by s=3.0 (MSE cut >3x)"
            : "Outlier x0=12 amplifies rounding step on w0",
          bx + 8,
          boxY + (boxH > 46 ? 18 : boxH * 0.58)
        );
        if (boxH > 46) {
          ctx.fillStyle = PALETTE.sub;
          ctx.font = "9px sans-serif";
          ctx.fillText(`Active Output MSE: ${res.activeQuantMse.toFixed(4)}`, bx + 8, boxY + 34);
        }
      }
      ctx.restore();

      // Right panel: Precision Sweep (BF16 -> INT8 -> INT4)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const bitsList: (4 | 8 | 16)[] = [16, 8, 4];
      const sweep = bitsList.map((b) => ({
        bits: b,
        res: computePeftQloraAndModelMerging({ quantBits: b, useAwq: sim.useAwq })
      }));

      const gx = right.x + (compactR ? 30 : 38);
      const gy = right.y + (compactR ? 20 : 26);
      const gw = Math.max(60, right.w - (compactR ? 42 : 52));
      const gh = Math.max(36, right.h - (compactR ? 44 : 58));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      const maxSweepMse = Math.max(0.22, sweep[2].res.naiveQuantMse * 1.15);
      const plotSweep = (getter: (r: ReturnType<typeof computePeftQloraAndModelMerging>) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        sweep.forEach((pt, i) => {
          const px = gx + (i / 2) * gw;
          const py = gy + gh - clamp(getter(pt.res) / maxSweepMse, 0, 1) * gh;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        sweep.forEach((pt, i) => {
          const px = gx + (i / 2) * gw;
          const py = gy + gh - clamp(getter(pt.res) / maxSweepMse, 0, 1) * gh;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(px, py, 3.5, 0, Math.PI * 2);
          ctx.fill();
        });
      };

      plotSweep((r) => r.naiveQuantMse, PALETTE.orange);
      plotSweep((r) => r.awqQuantMse, PALETTE.green);

      const activeIdx = sim.quantBits === 16 ? 0 : sim.quantBits === 8 ? 1 : 2;
      const mx = gx + (activeIdx / 2) * gw;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(mx, gy);
      ctx.lineTo(mx, gy + gh);
      ctx.stroke();
      ctx.setLineDash([]);

      // Legend & x-axis
      ctx.font = "9px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Naive", gx + 6, gy + 12);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("AWQ", gx + 46, gy + 12);

      ["BF16", "INT8", "INT4"].forEach((lbl, i) => {
        ctx.fillStyle = i === activeIdx ? PALETTE.blue : PALETTE.sub;
        ctx.textAlign = i === 0 ? "left" : i === 2 ? "right" : "center";
        ctx.fillText(lbl, gx + (i / 2) * gw, gy + gh + 13);
      });
      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(maxSweepMse.toFixed(2), gx - 4, gy + 8);
      ctx.fillText("0", gx - 4, gy + gh);
      ctx.restore();
    } else if (sim.view === "peft") {
      // Left panel: SVD rank curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { gx, gy, gw, gh } = getSvdPlotRect(left);
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeRect(gx, gy, gw, gh);

      // Grid
      for (let i = 1; i <= 3; i++) {
        const py = gy + (gh * i) / 4;
        ctx.beginPath();
        ctx.moveTo(gx, py);
        ctx.lineTo(gx + gw, py);
        ctx.stroke();
      }

      // Blue curve: Relative Frobenius Error
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      res.svdCurve.forEach((pt, i) => {
        const px = gx + clamp((pt.rank - 1) / 63, 0, 1) * gw;
        const py = gy + gh - clamp(pt.relFrobError, 0, 1) * gh;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Green curve: Captured Energy %
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      res.svdCurve.forEach((pt, i) => {
        const px = gx + clamp((pt.rank - 1) / 63, 0, 1) * gw;
        const py = gy + gh - clamp(pt.capturedEnergyPct / 100, 0, 1) * gh;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Vertical marker at current loraRank
      const rx = gx + clamp((sim.loraRank - 1) / 63, 0, 1) * gw;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(rx, gy);
      ctx.lineTo(rx, gy + gh);
      ctx.stroke();
      ctx.setLineDash([]);

      const errY = gy + gh - clamp(res.activeRankError, 0, 1) * gh;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(rx, errY, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Legend & axis labels
      ctx.font = "9px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Frob Err", gx + 2, gy - 5);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Energy %", gx + 50, gy - 5);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("r=1", gx, gy + gh + 12);
      ctx.textAlign = "right";
      ctx.fillText("r=64", gx + gw, gy + gh + 12);
      ctx.fillText("100%", gx - 4, gy + 8);
      ctx.fillText("0%", gx - 4, gy + gh);

      const capPct = (1 - res.activeRankError * res.activeRankError) * 100;
      if (!compactL) {
        ctx.textAlign = "left";
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(
          `Captured Energy: ${capPct.toFixed(1)}% | Err: ${res.activeRankError.toFixed(3)}`,
          gx,
          gy + gh + 24
        );
      }
      ctx.restore();

      // Right panel: Stacked HBM Bar Comparison (Full BF16 vs Active Regime)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const fullRes = computePeftQloraAndModelMerging({
        modelBillions: sim.modelBillions,
        loraRank: sim.loraRank,
        method: "full"
      });

      const padX = right.x + (compactR ? 8 : 12);
      const areaW = Math.max(80, right.w - (compactR ? 16 : 24));
      const chartTop = right.y + (compactR ? 18 : 24);
      const chartBot = right.y + right.h - (compactR ? 26 : 36);
      const chartH = Math.max(36, chartBot - chartTop);
      const maxBarGiB = 160; // Cap visual axis at 160 GiB so 80 GiB ceiling sits cleanly at 50%

      // 80 GiB ceiling line
      const ceilY = chartBot - (80 / maxBarGiB) * chartH;
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(padX, ceilY);
      ctx.lineTo(padX + areaW, ceilY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.red;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText("80 GiB Ceiling", padX + areaW, ceilY - 2);

      const bars = [
        { label: "Full BF16", data: fullRes, x: padX + areaW * 0.14 },
        { label: methodLabel(sim.method), data: res, x: padX + areaW * 0.56 }
      ];
      const barW = Math.max(22, Math.min(54, areaW * 0.24));

      bars.forEach((b) => {
        const segs = [
          { val: b.data.weightsGiB, color: PALETTE.blue },
          { val: b.data.gradsGiB, color: PALETTE.purple },
          { val: b.data.optGiB, color: PALETTE.orange },
          { val: b.data.actsGiB, color: PALETTE.green }
        ];
        let curY = chartBot;
        segs.forEach((seg) => {
          if (curY <= chartTop) return;
          const segH = (seg.val / maxBarGiB) * chartH;
          const drawH = Math.min(segH, curY - chartTop);
          if (drawH > 0.5) {
            ctx.fillStyle = seg.color;
            ctx.fillRect(b.x, curY - drawH, barW, drawH);
            curY -= drawH;
          }
        });

        ctx.fillStyle = b.data.fits80GiB ? PALETTE.green : PALETTE.red;
        ctx.font = "bold 9.5px monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        const totLabel = b.data.totalGiB > maxBarGiB ? `${b.data.totalGiB.toFixed(0)}G+` : `${b.data.totalGiB.toFixed(1)}G`;
        ctx.fillText(totLabel, b.x + barW * 0.5, Math.max(chartTop + 10, curY - 2));

        ctx.fillStyle = PALETTE.ink;
        ctx.font = compactR ? "9px sans-serif" : "10px sans-serif";
        ctx.textBaseline = "top";
        ctx.fillText(b.label, b.x + barW * 0.5, chartBot + 4);
      });

      // Compact color key at bottom
      if (!compactR) {
        const leg = [
          { t: "W", c: PALETTE.blue },
          { t: "Grad", c: PALETTE.purple },
          { t: "Opt", c: PALETTE.orange },
          { t: "Act", c: PALETTE.green }
        ];
        let lx = padX;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        leg.forEach((item) => {
          ctx.fillStyle = item.c;
          ctx.fillRect(lx, right.y + right.h - 11, 7, 7);
          ctx.fillStyle = PALETTE.sub;
          ctx.fillText(item.t, lx + 10, right.y + right.h - 4);
          lx += 42;
        });
      }
      ctx.restore();
    } else {
      // View 3: Model Merging
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { cx, cy, radius } = getMergeCenter(left);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.stroke();

      // Task A vector at 0 deg (blue)
      const ax = cx + radius;
      const ay = cy;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ax, ay);
      ctx.stroke();
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(ax, ay, 4, 0, Math.PI * 2);
      ctx.fill();

      // Task B vector at mergeConflictDeg (orange)
      const radB = (-sim.mergeConflictDeg * Math.PI) / 180;
      const bx = cx + Math.cos(radB) * radius;
      const by = cy + Math.sin(radB) * radius;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(bx, by);
      ctx.stroke();

      // Merged vector placed between A and B according to mergedToADeg
      const radM = (-res.deltaAngles.mergedToADeg * Math.PI) / 180;
      const mergeLenScale =
        sim.mergeMethod !== "sum" && sim.mergeMethod !== "slerp"
          ? clamp(sim.mergeLambda, 0.25, 1.15)
          : 1.0;
      const mx = cx + Math.cos(radM) * radius * mergeLenScale;
      const my = cy + Math.sin(radM) * radius * mergeLenScale;
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(mx, my);
      ctx.stroke();
      ctx.fillStyle = PALETTE.green;
      ctx.beginPath();
      ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Crisp corner legend (avoids overlapping vector tips)
      ctx.font = compactL ? "9px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Task A", left.x + 6, left.y + 12);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Task B", left.x + 50, left.y + 12);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Merged", left.x + 94, left.y + 12);

      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText(
        compactL
          ? `Angle A:${res.deltaAngles.mergedToADeg.toFixed(0)} B:${res.deltaAngles.mergedToBDeg.toFixed(0)}`
          : `Merged Angle to A: ${res.deltaAngles.mergedToADeg.toFixed(1)} deg | to B: ${res.deltaAngles.mergedToBDeg.toFixed(1)} deg`,
        cx,
        left.y + left.h - 6
      );
      ctx.restore();

      // Right panel: Conflict sweep + Task Retention bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const gx = right.x + (compactR ? 30 : 36);
      const gy = right.y + (compactR ? 18 : 22);
      const gw = Math.max(60, right.w - (compactR ? 40 : 48));
      const gh = Math.max(36, right.h - (compactR ? 56 : 74));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const retTicks = gh >= 38 ? [0, 0.5, 1.0] : [0, 1.0];
      for (const rv of retTicks) {
        const ty = gy + gh - rv * gh;
        ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
        ctx.beginPath();
        ctx.moveTo(gx, ty);
        ctx.lineTo(gx + gw, ty);
        ctx.stroke();
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`${Math.round(rv * 100)}%`, gx - 4, ty);
      }
      ctx.textBaseline = "alphabetic";

      const angles = [0, 30, 60, 90, 120, 150, 180];
      const sweep = angles.map((deg) =>
        computePeftQloraAndModelMerging({
          mergeMethod: sim.mergeMethod,
          mergeConflictDeg: deg,
          mergeLambda: sim.mergeLambda
        })
      );

      const plotRet = (getter: (r: ReturnType<typeof computePeftQloraAndModelMerging>) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        sweep.forEach((pt, idx) => {
          const px = gx + (angles[idx] / 180) * gw;
          const py = gy + gh - clamp(getter(pt), 0, 1) * gh;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      };
      plotRet((r) => r.taskARetain, PALETTE.blue);
      plotRet((r) => r.taskBRetain, PALETTE.orange);

      const curX = gx + (sim.mergeConflictDeg / 180) * gw;
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, gy);
      ctx.lineTo(curX, gy + gh);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = "9px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Retain A", gx + 5, gy + 11);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Retain B", gx + 56, gy + 11);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("0 deg", gx, gy + gh + 12);
      ctx.textAlign = "right";
      ctx.fillText("180 deg", gx + gw, gy + gh + 12);

      // Bottom retention summary line
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = compactR ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        compactR
          ? `A ${(res.taskARetain * 100).toFixed(0)}% | B ${(res.taskBRetain * 100).toFixed(0)}%`
          : `Retain A: ${(res.taskARetain * 100).toFixed(1)}% | Retain B: ${(res.taskBRetain * 100).toFixed(1)}% | Conflict: ${res.conflictNorm.toFixed(2)}`,
        gx,
        right.y + right.h - 6
      );
      ctx.restore();
    }

    const handles = labL10PeftLoraQloraMerging.getHandles?.(safe, state) ?? [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: panels.left
      });
    }
  },

  getHud: (sim: LabL10Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computePeftQloraAndModelMerging({
      modelBillions: sim.modelBillions,
      loraRank: sim.loraRank,
      method: sim.method,
      quantBits: sim.quantBits,
      useAwq: sim.useAwq,
      mergeMethod: sim.mergeMethod,
      mergeConflictDeg: sim.mergeConflictDeg,
      mergeLambda: sim.mergeLambda
    });

    if (sim.view === "quant") {
      return [
        { label: "Precision", value: precisionLabel(sim.quantBits), tone: "blue" },
        { label: "AWQ Scaling", value: sim.useAwq ? "Active" : "Off", tone: sim.useAwq ? "green" : "orange" },
        { label: "Active MSE", value: res.activeQuantMse.toFixed(4), tone: res.activeQuantMse < 0.08 ? "green" : "orange" },
        { label: "Naive MSE", value: res.naiveQuantMse.toFixed(4), tone: "purple" }
      ];
    }

    if (sim.view === "peft") {
      return [
        { label: "Regime", value: methodLabel(sim.method), tone: "blue" },
        { label: "Total HBM", value: `${res.totalGiB.toFixed(1)} GiB`, tone: res.fits80GiB ? "green" : "red" },
        { label: "Opt State", value: `${res.optGiB.toFixed(1)} GiB`, tone: "orange" },
        { label: "Rank Error", value: res.activeRankError.toFixed(3), tone: "purple" }
      ];
    }

    return [
      { label: "Merge Rule", value: mergeLabel(sim.mergeMethod), tone: "blue" },
      { label: "Retain A", value: `${(res.taskARetain * 100).toFixed(0)}%`, tone: "green" },
      { label: "Retain B", value: `${(res.taskBRetain * 100).toFixed(0)}%`, tone: "orange" },
      { label: "Conflict Norm", value: res.conflictNorm.toFixed(2), tone: "purple" }
    ];
  },

  Inspector: LabL10Inspector
};
