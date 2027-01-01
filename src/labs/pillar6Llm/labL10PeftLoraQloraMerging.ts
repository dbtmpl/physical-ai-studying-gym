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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: PEFT, QLoRA & Merging",
      body: "Customizing a frontier 70-billion-parameter model for coding, medicine, or robotics normally demands an entire cluster of enterprise GPUs. In this lab, you will explore the four breakthroughs that shrink fine-tuning onto a single GPU and compose specialists for free: activation-aware 4-bit quantization (AWQ), low-rank adapters (LoRA and DoRA), quantized fine-tuning (QLoRA), and conflict-free model merging (TIES).",
      callout: "Activation-aware quantization, low-rank adapters, GaLore optimizer compression, and interference-free task merging.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-l10-hook",
      kicker: "Memory & Precision Bottleneck",
      title: "Fitting a 70B Fine-Tune Onto One 80 GiB GPU",
      body: "Picture packing an entire library of encyclopedias into one carry-on suitcase without losing the chapters you need to edit. Full 16-bit (**BF16**) training of $P = 70 \\times 10^9$ parameters with **Adam** obeys $M_{\\text{full}} = 16P + M_{\\text{act}}$ bytes inside GPU high-bandwidth memory (**HBM**): `130.4 GiB` weights (`2`B/param), `130.4 GiB` gradients (`2`B/param), `782.3 GiB` FP32 optimizer states (`12`B/param), and `7.2 GiB` activations (`1,050.2 GiB` total).\n\nOne H100 holds just `80 GiB` (the red dashed ceiling on the right panel). **QLoRA** breaks that wall by freezing base weights in compact 4-bit storage and training only tiny low-rank adapters, shrinking total HBM from `1,050.2 GiB` down to `48.1 GiB`. On the left, blue relative **Frobenius error** drops while green captured task energy climbs as adapter rank $r$ grows. Next, we see why naive 4-bit rounding fails on outlier channels and how AWQ rescues it.",
      callout: "Freezing 4-bit base weights while training tiny low-rank adapters brings 70B fine-tuning from 1,050 GiB down to 48 GiB on one GPU.",
      presetPatch: { view: "peft", modelBillions: 70, method: "qlora", loraRank: 16 }
    },
    {
      id: "intro-l10-awq",
      kicker: "Salient Channel Protection",
      title: "Why Naive 4-Bit Rounding Breaks Outlier Features",
      body: "Slide 1 showed that packing frozen weights into 4 bits saves massive HBM, yet snapping every continuous weight $w_i$ onto just `16` integer levels (**quantization**) adds rounding noise $\\Delta w_i$. Why does that tiny noise wreck real transformers? Roughly `1%` of input activations $x_i$ carry giant spikes called **salient outlier channels**, modeled here by one coordinate with `12x` typical amplitude.\n\nNotice how that rounding artifact explodes inside every dot product $y = \\sum_i w_i x_i$. Rounding error $\\Delta w_i$ multiplies straight by $x_i$, adding $(x_i \\Delta w_i)^2$ to output mean squared error (MSE). Quick gut check: a `12x` input spike amplifies squared rounding error by $12^2 = 144\\times$! On the left bar chart, **Naive Uniform** INT4 hits `0.326` MSE, and **NF4 Quantile** (**NormalFloat4**, packing 16 levels tightly near zero) still suffers `0.166` because it ignores input scale.\n\nHow do we protect that `1%` without slow mixed-precision hardware? Multiply salient weight columns by $s = 3$ before rounding, and divide the paired input by $s$: $Q(w_i \\cdot s)(x_i / s) \\approx w_i x_i$. Because $s$ lifts the salient weight above the grid step while keeping the exact product unchanged, **Activation-Aware Weight Quantization (AWQ)** cuts green MSE down to `0.046`. Next, we see how low-rank adapters learn new tasks atop frozen weights.",
      callout: "Scaling salient weight columns up before 4-bit rounding shields outlier channels without needing mixed-precision hardware.",
      presetPatch: { view: "quant", quantBits: "4", useAwq: false }
    },
    {
      id: "intro-l10-peft",
      kicker: "Low-Rank Subspaces",
      title: "LoRA, DoRA & Projected Optimizer States",
      body: "Slide 2 shielded frozen base weights $W_0$ from rounding noise; now we teach a new skill without paying for `782 GiB` of Adam buffers. A matrix's **rank** is its count of independent directions. Fortunately, task fine-tuning updates $\\Delta W$ show steep **singular-value decay**, meaning just a handful of leading directions carry almost all the change. On the left, blue relative Frobenius error plunges while green captured energy clears `99%` by rank $r = 16$.\n\n**LoRA** freezes $W_0$ and learns two skinny matrices $B \\in \\mathbb{R}^{d \\times r}$ and $A \\in \\mathbb{R}^{r \\times k}$ ($r \\ll d$) via $W_{\\text{LoRA}} = W_0 + BA$. Gut check: at $r = 0$ you stay at $W_0$; at small $r$, parameter count shrinks from $d \\cdot k$ to $r(d + k)$.\n\nStill, adding $BA$ couples each column's length and direction together, whereas full fine-tuning adjusts them separately. **DoRA** splits them apart via $W_{\\text{DoRA}} = m \\odot (W_0 + BA)/\\|W_0 + BA\\|_c$, where vector $m$ scales per-column norms $\\|\\cdot\\|_c$ elementwise ($\\odot$). Meanwhile, **GaLore** keeps full BF16 weights trainable while projecting gradients into a rank-$r$ subspace to shrink Adam states. Next, we merge specialists with zero retraining.",
      callout: "Rapid singular-value decay lets rank-r adapters capture over 99% of task update energy while slashing optimizer HBM.",
      manimVideo: {
        src: "manim/labL10_lora_dora_subspace.mp4",
        caption: "LoRA restricts weight updates to a low-rank affine plane through W₀, while DoRA decouples spherical direction on S² from radial column norm m."
      },
      presetPatch: { view: "peft", modelBillions: 7, method: "dora", loraRank: 16 }
    },
    {
      id: "intro-l10-merge",
      kicker: "Zero-Training Composition",
      title: "Combining Specialist Adapters Without Sign Collapse",
      body: "Slides 1 through 3 made specialist training cheap on one GPU. Suppose one team tunes base weights $W_{\\text{base}}$ for coding and another tunes them for medicine. Subtracting the shared base defines each specialist's **task vector** $\\tau_k = W_k - W_{\\text{base}}$, pointing from the generalist toward skill $k$. On the left circle, blue Task A and orange Task B meet at **conflict angle** $\\theta \\in [0^\\circ, 180^\\circ]$, with green showing their merge.\n\nGut-check the geometry at both extremes. When tasks align ($\\theta \\approx 0^\\circ$), adding them reinforces shared skills. Past `90` degrees (here `135` degrees), opposing signs on shared coordinates cancel each other out, a weight-space interference artifact dragging both Retain A and Retain B down to `66.9%` under naive **Linear Sum**.\n\nHow do we merge conflicting specialists cleanly? **Task Arithmetic** scales the sum as $W_{\\text{base}} + \\lambda (\\tau_A + \\tau_B)$, and **SLERP** traces a smooth spherical arc. **TIES** attacks sign tug-of-war head-on: it trims the smallest `35%` noisy entries, elects each coordinate's dominant sign, and averages only agreeing deltas. This links [Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq) and [Lab L.3](#lab=distributed-5d-parallelism-zero-fsdp); next, you take the controls.",
      callout: "Trimming low-magnitude parameter noise and resolving sign conflicts stops opposing task vectors from erasing each other.",
      presetPatch: { view: "merge", mergeMethod: "ties", mergeConflictDeg: 135, mergeLambda: 0.7 }
    }
  ],

  steps: [
    {
      id: "step-l10-quant",
      title: "Outlier Quantization & AWQ Scaling",
      body: "We start in the **Quant & AWQ** view at 4-bit precision, where one input coordinate acts as a `12x` outlier channel. On the left bar chart comparing output mean squared error (MSE) against the exact floating-point dot product, orange **Naive Uniform** INT4 suffers `0.326` MSE and purple **NF4 Quantile** still sits at `0.166` MSE, while the right panel sweeps distortion across BF16, INT8, and INT4.\n\nA systems engineer inspects this `0.326` MSE spike and claims that cutting active output distortion below `0.06` MSE is impossible without upgrading weight storage from 4-bit INT4 up to 8-bit INT8 or 16-bit BF16. Test that claim right here: keep 4-bit weight compression active and see whether you can drive active output MSE below `0.06` without adding a single extra bit per weight.",
      tryPrompt: "Falsify the engineer's bit-width claim: keep 4-bit weight compression active while driving active output distortion below `0.06` MSE.",
      presetPatch: { view: "quant", quantBits: "4", useAwq: false },
      visibleControls: ["view", "quantBits", "useAwq"],
      visibleLayers: ["quant"],
      focusHandles: ["precision-handle"],
      takeaway: "Scaling salient weight columns before 4-bit rounding cuts outlier-amplified output error by over 7x without adding extra bits.",
      whyExplanation: "You just refuted the bit-width claim using Activation-Aware Weight Quantization (AWQ). In a 4-bit uniform quantizer, the step size $\\Delta_w$ is set by the tensor's largest weight entry. Multiplying the salient weight column paired with the `12x` activation outlier by $s = 3$ lifts that weight relative to the grid, shrinking its relative rounding error by $3\\times$ (and squared output error by nearly $9\\times$ on that coordinate, cutting total MSE from `0.326` to `0.046`), while dividing input $x_0$ by $s$ preserves $w_0 x_0$ identically. The honest tradeoff is dynamic-range tension: pushing $s$ too high enlarges $\\max|w \\cdot s|$ and coarsens rounding on non-salient weights, so AWQ calibrates an optimal exponent $\\alpha \\in [0, 1]$ per layer.",
      goal: {
        prompt: "Keep 4-bit weight compression active while cutting active output distortion below `0.06` MSE.",
        hint: "In $w_0 x_0$ with outlier $x_0 = 12$, what happens to the relative 4-bit rounding error on $w_0$ if you multiply $w_0$ by $s > 1$ before rounding and divide $x_0$ by $s$?",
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
          body: "Before touching the quantization controls, let us trace why a tiny `1%` slice of channels causes almost all 4-bit accuracy collapse. Every linear layer computes a dot product $y = \\sum_i w_i x_i$, multiplying each weight $w_i$ by its paired input activation $x_i$. When rounding shifts a weight by a small quantization error $\\Delta w_i$, the resulting output error is $x_i \\Delta w_i$.\n\nBecause mean squared error squares that term into $(x_i \\Delta w_i)^2$, a single outlier input carrying `12x` normal amplitude amplifies its weight rounding noise by $12^2 = 144\\times$ compared to an ordinary coordinate. That numerical rounding artifact explains why uniform 4-bit quantization collapses perplexity even when `99%` of weights look accurate. Next, you will test whether 4-bit compression can beat `0.06` MSE without spending extra bits.",
          callout: "Squared output error scales with $(x_i \\Delta w_i)^2$, so a 12x input outlier magnifies rounding distortion 144x."
        }
      ],
      formalization: {
        label: "AWQ Equivalent Scale Transform",
        formula: "Q(w \\cdot s) \\cdot \\frac{x}{s} \\approx w x, \\qquad \\text{Err}(y) \\propto \\frac{\\Delta_w}{s} |x|",
        citations: ["lin2023awq"]
      },
      microCheck: {
        question: "Suppose an AWQ engineer sets an aggressive per-channel scale factor $s = 20$ on a single salient weight column inside a shared 4-bit quantization group. Why can making $s$ too large actually make layer output MSE worse instead of better?",
        options: [
          "Because scaling a weight column by $s = 20$ changes the exact mathematical product $(w \\cdot s)(x / s)$ before rounding even occurs.",
          "Because inflating one weight column expands the group's maximum range $\\max|w \\cdot s|$, widening the uniform rounding step $\\Delta_w$ for all non-salient weights in the group.",
          "Because uniform INT4 lookup tables cannot represent any scaled value whose magnitude exceeds $1.0$.",
          "Because dividing the input activation $x$ by $20$ forces the preceding LayerNorm to run in 64-bit precision."
        ],
        correctIndex: 1,
        hint: "If one weight entry in a quantization block grows $20\\times$ larger, what happens to the shared uniform step size $\\Delta_w = \\max|w \\cdot s| / (2^{b-1}-1)$ experienced by the other 99% of weights?",
        explanation: "Although $(w \\cdot s)(x / s) = w x$ is algebraically exact, scaling one salient column too aggressively inflates the shared block maximum $\\max|w \\cdot s|$ and widens the quantization step $\\Delta_w$ for every non-salient weight in that group. AWQ therefore searches for a balanced exponent $\\alpha \\in [0, 1]$."
      }
    },
    {
      id: "step-l10-dora",
      title: "LoRA Rank-r Subspace & DoRA",
      body: "Step 1 protected frozen weights from rounding distortion; now we enter **PEFT & Memory** on a `7B` model to examine the trainable update $\\Delta W$ itself. On the left singular-value decay plot, blue tracks relative **Frobenius error** and green tracks captured update energy from `0%` to `100%`. At the baseline `LoRA` setting (`r = 4`), the orange marker shows `0.546` relative error, meaning nearly `30%` of task-update energy goes uncaptured.\n\nA colleague notes that `r = 4` vanilla `LoRA` already keeps right-panel HBM tiny (`13.9 GiB`) and argues that widening the low-rank subspace or decoupling column magnitudes from directions is unnecessary overhead. Challenge that claim by establishing a magnitude-direction decomposed adaptation regime that captures over `99%` of task-update energy (relative Frobenius error below `0.10`) while keeping HBM compact.",
      tryPrompt: "Establish a magnitude-direction decomposed adaptation regime that captures over `99%` of task-update energy (relative Frobenius error below `0.10`).",
      presetPatch: { view: "peft", modelBillions: 7, method: "lora", loraRank: 4 },
      visibleControls: ["view", "method", "loraRank"],
      visibleLayers: ["peft"],
      focusHandles: ["rank-handle"],
      takeaway: "Expanding adapter rank captures over 99% of rapidly decaying singular energy, and DoRA decouples column length from direction to match full tuning.",
      whyExplanation: "You just paired sufficient spectral rank with decoupled column geometry. By the Eckart-Young theorem, a rank-$r$ update misses the residual singular-value tail $\\sqrt{\\sum_{i>r}\\sigma_i^2 / \\sum_i \\sigma_i^2}$; expanding from `r = 4` to `r = 16` cuts relative Frobenius error from `0.546` to `0.094` (`99.1%` captured energy) while adding minimal HBM. Switching from LoRA to **DoRA** factors out a trainable per-column magnitude vector $m$ so $BA$ focuses purely on rotating normalized column directions. The honest tradeoff is slightly higher training compute from column normalization, though $m$ and $BA$ merge into one matrix at zero inference overhead.",
      goal: {
        prompt: "Reach a magnitude-direction decomposed regime that captures over `99%` of task-update energy (relative Frobenius error below `0.10`).",
        hint: "Which adaptation regime separates per-column length $m$ from normalized direction $(W_0 + BA)/\\|W_0 + BA\\|_c$, and how does changing rank $r$ affect the uncaptured singular-value tail?",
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
          body: "Step 1 focused on shrinking frozen pretrained weights without destroying outlier channels. Now we turn to the trainable update $\\Delta W$ that adapts those weights to a new domain. Each column of a neural weight matrix is a vector with two independent geometric properties: its **magnitude** (Euclidean length) and its **direction** (unit orientation).\n\nWhen researchers compared full fine-tuning against vanilla **LoRA**, they found a geometric gap: full fine-tuning often rotates a column's direction cleanly while barely changing its length, or adjusts length while holding orientation steady. Standard LoRA couples both changes tightly inside $W_0 + BA$, forcing a narrow adapter to spend rank capacity rescaling norms. **DoRA** fixes this by factoring $W_{\\text{DoRA}} = m \\odot (W_0 + BA)/\\|W_0 + BA\\|_c$, adding only `0.004` bytes per parameter. Next, you will test how rank capacity and weight decomposition work together.",
          callout: "Factoring weights into trainable column magnitudes and normalized directions lets low-rank adapters mirror full fine-tuning dynamics."
        }
      ],
      formalization: {
        label: "LoRA & DoRA Parameterization",
        formula: "W_{\\text{LoRA}} = W_0 + B A, \\qquad W_{\\text{DoRA}} = m \\odot \\frac{W_0 + B A}{\\|W_0 + B A\\|_c}",
        citations: ["hu2022lora", "liu2024dora"]
      },
      microCheck: {
        question: "A weight matrix $W_0$ has columns of unit norm, and a task requires rotating one column by $5^\\circ$ while shrinking its length by $10\\%$. Why does DoRA match full fine-tuning more faithfully than vanilla LoRA at small rank $r$?",
        options: [
          "DoRA doubles the effective matrix rank of $BA$ from $r$ to $2r$ on every forward pass.",
          "DoRA replaces the frozen pretrained matrix $W_0$ with a trainable low-rank projection that ignores initial column norms.",
          "DoRA gives column length its own trainable scalar vector $m$ while normalizing $(W_0 + BA)$, decoupling radial scaling from angular rotation.",
          "DoRA freezes all directional components of $W_0$ and updates only the per-column magnitude vector $m$."
        ],
        correctIndex: 2,
        hint: "In $W_{\\text{LoRA}} = W_0 + BA$, can $BA$ change a column's norm independently of its direction, and what does the extra vector $m$ in DoRA unlock?",
        explanation: "Vanilla LoRA ties magnitude and directional changes together inside the single additive term $BA$, producing a rigid positive correlation between norm and angle shifts. DoRA explicitly learns per-column magnitudes $m$ separately from unit-normalized directions $(W_0 + BA)/\\|W_0 + BA\\|_c$, matching full fine-tuning trajectories at low rank."
      }
    },
    {
      id: "step-l10-qlora-galore",
      title: "QLoRA & GaLore Optimizer Memory",
      body: "Step 2 showed that rank-16 adapters capture over `99%` of task-update energy on a `7B` model. Now scale the exact same `r = 16` setup to a frontier `70B` model on the right stacked HBM bar chart, which tracks blue **W** (weights), purple **Grad** (gradients), orange **Opt** (Adam states), and green **Act** (activations) against the dashed red `80 GiB` single-GPU ceiling.\n\nAt this baseline (`70B` `LoRA`, `r = 16`), orange optimizer states already plunged from `782.3 GiB` down to `6.1 GiB`, yet total HBM still sits at `144.6 GiB` and fails to fit on one GPU! A teammate concludes that no single-GPU fine-tuning regime can fit a `65B+` model without shrinking the model size itself. Diagnose which colored memory pool still overflows `80 GiB`, and falsify their claim while keeping the model at `65B` or larger.",
      tryPrompt: "Falsify the teammate's claim: keep a frontier-scale model (`65B` or larger) while bringing total GPU HBM safely below the `80 GiB` single-GPU ceiling.",
      presetPatch: { view: "peft", modelBillions: 70, method: "lora", loraRank: 16 },
      visibleControls: ["view", "modelBillions", "method", "loraRank"],
      visibleLayers: ["peft"],
      focusHandles: ["rank-handle"],
      takeaway: "Fitting 70B training onto one 80 GiB GPU requires compressing both optimizer states (via adapters) and frozen base weights (via 4-bit NF4).",
      whyExplanation: "You just resolved the two-part memory bottleneck of frontier fine-tuning. Low-rank adapters alone already crush gradients (`1.0 GiB`) and Adam states (`6.1 GiB`), so optimizer compression methods that keep full 16-bit weights (like standard `LoRA` or `GaLore`, both over `130 GiB` for weights alone) still overflow one `80 GiB` H100. **QLoRA** compresses *both* pools by packing the frozen 70B base into 4-bit NF4 with double-quantized block scales (`~0.53` B/param), dropping weights to `35.6 GiB` and total HBM to `48.1 GiB`. The honest tradeoff is `~25%-40%` extra step latency from on-the-fly NF4-to-BF16 dequantization and low-rank update restrictions compared to GaLore's full-rank BF16 updates.",
      goal: {
        prompt: "Keep the model at frontier `65B+` scale while bringing total GPU HBM below the `80 GiB` single-GPU ceiling.",
        hint: "Look at the tall blue Weights segment inside the `144.6 GiB` bar: once optimizer states are already tiny, which adaptation regime compresses the frozen base weights below `80 GiB`?",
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
          body: "Step 2 shrank the trainable parameter count with low-rank adapters, yet fitting a giant model on real hardware requires auditing all four HBM pools together. Standard mixed-precision **Adam** training stores `2` bytes per parameter for BF16 weights, `2` bytes for gradients, and `12` bytes for FP32 master weights plus first and second moments, totaling `16` bytes per parameter before activations.\n\nThis reveals an engineering split between **QLoRA** and **GaLore**. QLoRA compresses *both* pools: adapters shrink optimizer states while 4-bit NF4 with double-quantized block scales compresses frozen base weights almost `4x`, enabling single-GPU 70B fine-tuning at the cost of a frozen quantized backbone. GaLore keeps full 16-bit weights trainable for full-rank updates across pretraining, projecting gradients into a slowly rotating rank-$r$ subspace to shrink Adam states while still needing multi-GPU weight sharding at `70B`. Next, you will audit a 70B memory bar directly.",
          callout: "Full Adam optimizer states take 6x more HBM than weights; QLoRA compresses both frozen weights and optimizer states."
        }
      ],
      formalization: {
        label: "Training HBM Memory Ledger",
        formula: "M_{\\text{QLoRA}} \\approx 0.53 P + 14 r_{\\text{frac}} P + M_{\\text{act}} \\;\\;\\text{bytes}",
        citations: ["dettmers2023qlora", "zhao2024galore"]
      },
      microCheck: {
        question: "A team compares standard LoRA against GaLore on a 70B model (`130.4 GiB` in BF16 weights) using a single 80 GiB GPU. Why do *both* standard LoRA and GaLore still run out of memory even if adapter rank $r$ is set as low as $r = 2$?",
        options: [
          "Because both keep the 70B model weights stored in 16-bit BF16 (`~130 GiB`), which already exceeds 80 GiB before gradients, optimizer states, or activations are added.",
          "Because setting $r = 2$ forces Adam to expand its first and second moments from FP32 into FP64.",
          "Because GaLore and LoRA cannot share activations across transformer layers during backpropagation.",
          "Because rank-2 adapters allocate a separate 130 GiB gradient tensor for every attention head."
        ],
        correctIndex: 0,
        hint: "Compute the static weight footprint $2P / 2^{30}$ for $P = 70 \\times 10^9$ parameters in BF16 before adding any optimizer or gradient buffers: does it fit inside `80 GiB`?",
        explanation: "At `2` bytes per parameter, `70B` BF16 weights alone occupy `130.4 GiB`, overflowing an `80 GiB` GPU regardless of how small rank-$r$ optimizer buffers become. Only quantizing the frozen base weights (as in QLoRA's 4-bit NF4 at `~35.6 GiB`) brings total HBM under `80 GiB`."
      }
    },
    {
      id: "step-l10-ties",
      title: "Model Merging & Sign Interference",
      body: "Step 3 made single-GPU specialist training practical; now switch to **Model Merging** to combine two specialists trained from one base checkpoint without retraining. On the left circle, blue Task A and orange Task B meet at a wide obtuse conflict angle (`135` degrees, conflict norm `3.57`), with green showing the merged vector; the right chart sweeps task retention across angles from `0` to `180` degrees.\n\nUnder baseline **Linear Sum**, coordinate-wise addition drags both blue Retain A and orange Retain B down to `66.9%`. An engineer argues that because the two task vectors point `135` degrees apart, destructive cancellation is unavoidable under any zero-training merge rule. Keeping the two specialists in severe obtuse conflict ($\\ge 120^\\circ$), test which merging rule breaks direct `+` against `-` cancellation and inspect how it reshapes both retention curves.",
      tryPrompt: "Under severe obtuse task conflict ($\\ge 120^\\circ$), test zero-training merging rules to break destructive coordinate-wise sign cancellation.",
      presetPatch: { view: "merge", mergeMethod: "sum", mergeConflictDeg: 135, mergeLambda: 0.7 },
      visibleControls: ["view", "mergeMethod", "mergeConflictDeg", "mergeLambda"],
      visibleLayers: ["merge"],
      focusHandles: ["conflict-handle"],
      takeaway: "Trimming low-magnitude parameter noise and electing majority signs stops conflicting task vectors from cancelling each other during merging.",
      whyExplanation: "You just used **TIES-Merging** to defeat coordinate-wise weight interference. Most entries inside a fine-tuned task vector are tiny redundant perturbations rather than task-critical weights. Zeroing out the smallest `35%` magnitudes stops noisy coordinates from flipping important signs; electing each coordinate's dominant sign and averaging only agreeing entries eliminates direct `+` against `-` cancellation, boosting Retain A from `66.9%` to `73.4%`. Notice the honest engineering tradeoff: on genuinely contested coordinates, the higher-magnitude specialist wins the sign election, so Task B retention drops asymmetrically (`57.1%`) rather than rising equally.",
      goal: {
        prompt: "Under severe obtuse task conflict ($\\ge 120^\\circ$), apply the merging rule that resolves coordinate-wise sign interference.",
        hint: "If simple summation or scalar rescaling still adds `+` and `-` deltas together on shared weights, which rule trims tiny noisy entries first and averages only agreeing signs?",
        check: (sim: LabL10Sim) => sim.view === "merge" && sim.mergeConflictDeg >= 120 && sim.mergeMethod === "ties",
        progressText: (sim: LabL10Sim) => `Rule: ${mergeLabel(sim.mergeMethod)} | Angle: ${sim.mergeConflictDeg} deg`
      },
      bridgePages: [
        {
          id: "bridge-l10-4",
          kicker: "Sign Interference",
          title: "Task Vectors and Constructive Interference",
          body: "Step 3 showed how single-GPU fine-tuning makes it practical to train many specialist models from one shared foundation checkpoint. Merging those specialists without fresh training starts by forming each model's **task vector**, defined as the displacement $\\tau_k = W_k - W_{\\text{base}}$ from the base weights. When two task vectors align (small angle $\\theta$), adding them reinforces shared skills.\n\nOnce $\\theta$ widens past `90` degrees, two distinct weight-space interference artifacts degrade naive addition: **redundant parameter noise** (tiny near-zero deltas cluttering every coordinate) and **sign conflict** (one specialist pushing a weight positive while another pushes it negative). **Task Arithmetic** rescales the sum by $\\lambda$ and **SLERP** traces a spherical geodesic between two vectors, whereas **TIES** directly attacks both failure modes by Trimming small deltas, Electing the majority-mass sign, and Merging only agreeing entries. Next, you will test these rules under obtuse conflict.",
          callout: "TIES removes low-magnitude clutter and resolves sign tug-of-war before averaging surviving parameter deltas."
        }
      ],
      formalization: {
        label: "TIES Trim-Elect-Merge Rule",
        formula: "\\tau_{\\text{TIES}} = \\lambda \\cdot \\operatorname{Merge}\\Big(\\operatorname{ElectSign}\\big(\\operatorname{Trim}_k(\\tau_A), \\operatorname{Trim}_k(\\tau_B)\\big)\\Big)",
        citations: ["ilharco2023taskarith", "yadav2023ties"]
      },
      microCheck: {
        question: "Three specialists share a single weight coordinate with task-vector deltas $(+0.80,\\; -0.50,\\; +0.04)$. Using TIES with trim threshold `0.10` and scale $\\lambda = 1$, what merged delta does TIES produce compared to a naive average (`+0.113`)?",
        options: [
          "TIES keeps all three values and outputs `+0.113`, identical to naive averaging.",
          "TIES trims `+0.04` to zero, elects sign `+` because $|+0.80| > |-0.50|$, and averages only surviving `+` entries to output `+0.80`.",
          "TIES trims `-0.50` as an outlier and averages `+0.80` and `+0.04` to output `+0.42`.",
          "TIES cancels `+0.80` and `-0.50` first and outputs `+0.30` divided by three (`+0.10`)."
        ],
        correctIndex: 1,
        hint: "Apply the three stages in order: which entry falls below `0.10`, what is the sign of the sum of surviving entries, and which surviving entries match that elected sign?",
        explanation: "First, trimming magnitudes below `0.10` zeroes `+0.04`, leaving `(+0.80, -0.50)`. Second, the total mass sum `+0.80 + (-0.50) = +0.30 > 0` elects sign `+`. Third, disjoint merging averages only the surviving entries with sign `+` (just `+0.80`), outputting `+0.80` instead of letting `-0.50` cancel it down to `+0.113`."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-l10-awq",
      title: "Outlier MSE Scaling in Quantization",
      question: "In a linear layer $y = \\sum_i w_i x_i$, one input channel's amplitude doubles from $6\\times$ to $12\\times$ typical scale while weight rounding step $\\Delta_w$ stays fixed under naive uniform INT4. By what factor does that channel's contribution to output MSE increase, and how does AWQ counter it without extra bits?",
      options: [
        "It increases `2x` linearly with $|x_i|$; AWQ counters it by clipping $x_i$ at `6x` during inference.",
        "It increases `4x` because MSE scales with $(x_i \\Delta w_i)^2$; AWQ multiplies salient weight columns by $s > 1$ before rounding and divides paired inputs by $s$.",
        "It stays unchanged because uniform INT4 normalizes every channel by its input variance automatically.",
        "It increases `16x`; AWQ counters it by storing outlier columns in mixed 8-bit integer lookup tables."
      ],
      correctIndex: 1,
      hint: "In $\\mathbb{E}[(x_i \\Delta w_i)^2]$, what exponent acts on $x_i$ when $x_i$ doubles, and how does $(w_i s)(x_i / s)$ alter $\\Delta w_i$?",
      explanation: "Because squared output error scales with $x_i^2 (\\Delta w_i)^2$, doubling $x_i$ from `6x` to `12x` quadruples (`4x`) that channel's MSE contribution (making it `144x` an ordinary channel). AWQ scales salient weights up by $s > 1$ before 4-bit rounding to shrink relative rounding error while dividing $x_i$ by $s$ to preserve $w_i x_i$ inside standard uniform INT4 kernels."
    },
    {
      id: "quiz-l10-nf4",
      title: "NormalFloat4 Quantile Design",
      question: "A colleague argues that NF4 outperforms uniform INT4 on pretrained weights solely because NF4 uses activation calibration to identify salient outlier channels. What is the flaw in their claim?",
      options: [
        "NF4 actually uses 8 bits per weight instead of 4 bits, which explains its lower error.",
        "Uniform INT4 already places its 16 levels at Gaussian quantiles, so NF4 and uniform INT4 have identical error.",
        "NF4 is data-free and weight-only: it beats uniform INT4 because its 16 levels match equal-probability quantiles of $\\mathcal{N}(0,1)$ where bell-shaped weights cluster, without inspecting input activations.",
        "NF4 drops all negative weight values and shifts the remaining positive weights into uniform spacing."
      ],
      correctIndex: 2,
      hint: "Does NF4 inspect input activations $x_i$ like AWQ does, or does it exploit the statistical distribution of pretrained weights $w_i$ alone?",
      explanation: "NF4 is purely weight-distribution-aware: because pretrained weights follow an approximately zero-mean Gaussian, placing the 16 bins at equal-probability normal quantiles concentrates resolution near zero where most weights sit. Unlike AWQ, NF4 never inspects input activations $x_i$."
    },
    {
      id: "quiz-l10-galore",
      title: "GaLore vs QLoRA Memory Tradeoff",
      question: "An engineering team needs full-rank weight updates across pretraining rather than frozen adapters, yet Adam optimizer states (`12` B/param) are overflowing GPU HBM. Why does GaLore fit this requirement better than QLoRA, and what hardware limit does GaLore still face at `70B`?",
      options: [
        "GaLore keeps full BF16 weights trainable and projects gradients into a slowly updated rank-$r$ subspace to shrink Adam states, though `70B` BF16 weights (`130.4 GiB`) still require multi-GPU sharding.",
        "GaLore quantizes the frozen base weights to 4-bit NF4 while keeping Adam states in full-rank FP32, fitting `70B` on one 80 GiB GPU.",
        "GaLore freezes the attention projections and runs full-rank Adam only on the final embedding layer.",
        "GaLore eliminates weight storage in HBM by reconstructing weights on the fly from low-rank task vectors."
      ],
      correctIndex: 0,
      hint: "In GaLore versus QLoRA, which HBM pool stays full-rank and 16-bit (weights vs Adam moments), and how many GiB do 70B BF16 weights alone require?",
      explanation: "GaLore preserves full-rank weight updates across training by keeping full BF16 weights and periodically rotating the rank-$r$ SVD subspace used to store compact Adam momentum and variance buffers. Because BF16 weights remain `2` B/param (`130.4 GiB` at `70B`), GaLore still requires multi-GPU sharding at `70B`, whereas QLoRA fits on one GPU by freezing 4-bit weights."
    },
    {
      id: "quiz-l10-dora",
      title: "DoRA Geometry & Inference Cost",
      question: "A team hesitates to adopt DoRA over vanilla LoRA because they worry that normalizing $(W_0 + BA)/\\|W_0 + BA\\|_c$ and multiplying by $m$ will slow down every autoregressive decoding step in production. What is wrong with their worry?",
      options: [
        "DoRA only applies column normalization during the very first token of a prompt and skips it afterward.",
        "Column norms $\\|W_0 + BA\\|_c$ always equal `1.0` for any trained LoRA matrix, so the division is a no-op during training.",
        "DoRA converts the model into a single scalar per layer, reducing matmul compute by `99%`.",
        "Once training finishes, $m \\odot (W_0 + BA)/\\|W_0 + BA\\|_c$ folds offline into one static weight matrix $W_{\\text{merged}}$, adding zero inference latency overhead."
      ],
      correctIndex: 3,
      hint: "Does $m \\odot (W_0 + BA)/\\|W_0 + BA\\|_c$ depend on the runtime input token $x$, or can it be precomputed once before deployment?",
      explanation: "Every factor inside $W_{\\text{DoRA}} = m \\odot (W_0 + BA)/\\|W_0 + BA\\|_c$ depends strictly on static trained weights, not on runtime activations $x$. After fine-tuning, it collapses offline into a single static weight matrix with identical serving latency to the base model."
    },
    {
      id: "quiz-l10-ties",
      title: "Contested Coordinates in TIES Merging",
      question: "When merging two specialists whose task vectors meet at a `135`-degree conflict angle, TIES lifts Task A retention from `66.9%` to `73.4%` while Task B drops to `57.1%`. Why does TIES produce this asymmetric split instead of lifting both tasks equally?",
      options: [
        "Because TIES discards Task B entirely whenever the conflict angle exceeds `90` degrees.",
        "Because on coordinates where two tasks have opposite signs, sign election selects the higher-magnitude specialist's sign and disjoint merging excludes the opposing delta.",
        "Because Task Arithmetic forces $\\lambda = 0$ on the second vector whenever $\\cos\\theta < 0$.",
        "Because SLERP normalization shrinks the vector norm of Task B to zero at `135` degrees."
      ],
      correctIndex: 1,
      hint: "When only two surviving entries clash with opposite signs (`+a` and `-b` with $a > b$) on a shared coordinate, which sign wins election and which entry is excluded from the disjoint mean?",
      explanation: "With two conflicting specialists on a contested coordinate, the larger-magnitude update wins the majority-mass sign election ($\\operatorname{sgn}(+a - b) = +$), and disjoint merging averages only agreeing entries. That stops destructive cancellation for the stronger Task A while dropping Task B's opposing update on contested coordinates."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-l10-hook",
      slideIds: ["intro-0-overview", "intro-l10-hook"],
      title: "The 16-Byte Mixed-Precision Adam HBM Ledger",
      category: "systems",
      markdown: "In standard mixed-precision training with AdamW, each model parameter consumes `16` bytes of HBM before activations: `2` bytes for the BF16 weight copy, `2` bytes for BF16 gradients, `4` bytes for the FP32 master weight copy needed to prevent small gradient updates from rounding to zero in BF16 (`7`-bit mantissa), and `8` bytes for FP32 first and second moments $(m_t, v_t)$. For $P = 70 \\times 10^9$ parameters, static storage alone reaches $16P / 2^{30} \\approx 1,043.1\\text{ GiB}$ plus activations, overflowing a single `80 GiB` H100 by more than `13x`. Distributed ZeRO-3 [@rajbhandari2020zero] shards those `16` bytes across $N_d$ GPUs, whereas QLoRA [@dettmers2023qlora] shrinks the ledger itself (`~0.53` B/param frozen base plus `14 r_{\\text{frac}} P` adapter states) down to `48.1 GiB` on one GPU.",
      formula: "M_{\\text{full}} = \\frac{(2 + 2 + 4 + 8) P}{2^{30}} + M_{\\text{act}} \\;\\;\\text{GiB}",
      citations: ["dettmers2023qlora", "rajbhandari2020zero"]
    },
    {
      id: "dd-intro-l10-awq",
      slideId: "intro-l10-awq",
      title: "NormalFloat4 Asymmetric Zero-Quantiles vs AWQ Scaling",
      category: "architecture",
      markdown: "Post-training quantization maps weights to $2^b$ levels, cutting memory bandwidth up to $4\\times$ at $b = 4$. Uniform symmetric INT4 uses step $\\Delta = \\max|w| / (2^{b-1}-1)$, wasting resolution in sparse Gaussian tails. QLoRA [@dettmers2023qlora] derives **NF4** from equal-probability quantiles of $\\mathcal{N}(0,1)$; because $2^4 = 16$ is even, placing an exact `0` representation requires an asymmetric split of `7` negative quantile levels, `0`, and `8` positive quantile levels (normalized to $[-1, 1]$). Yet neither uniform INT4 nor NF4 accounts for input amplitude $x_i$; AWQ [@lin2023awq] computes per-channel scales $s_i$ from activation statistics so outlier channels suffer minimal distortion inside uniform INT4 kernels.",
      formula: "q_i = \\frac{1}{2}\\left(\\Phi^{-1}\\!\\left(\\frac{i}{2^b+1}\\right) + \\Phi^{-1}\\!\\left(\\frac{i+1}{2^b+1}\\right)\\right), \\qquad y = Q(W \\operatorname{diag}(s))\\,(\\operatorname{diag}(s)^{-1} x)",
      citations: ["lin2023awq", "dettmers2023qlora"]
    },
    {
      id: "dd-intro-l10-peft",
      slideId: "intro-l10-peft",
      title: "Eckart-Young Low-Rank Bounds and Rank-Stabilized Scaling",
      category: "theory",
      markdown: "By the Eckart-Young-Mirsky theorem, the optimal rank-$r$ Frobenius approximation to a fine-tuning update $\\Delta W = U \\Sigma V^\\top$ truncates singular values past index $r$, leaving relative error $\\sqrt{\\sum_{i>r}\\sigma_i^2 / \\sum_i \\sigma_i^2}$. LoRA [@hu2022lora] exploits rapid singular decay via $\\Delta W = (\\alpha/r) BA$ with $A$ Gaussian-initialized and $B = 0$ so step `0` matches $W_0$ identically. A subtle scaling pathology arises at large $r$: standard $\\alpha/r$ scaling shrinks updates too aggressively as $r$ grows (suppressing high-rank learning), motivating rank-stabilized $\\alpha/\\sqrt{r}$ scaling, while DoRA [@liu2024dora] factors out column norms $m$ to decouple radial and angular adaptation.",
      formula: "\\frac{\\|\\Delta W - \\Delta W_r\\|_F}{\\|\\Delta W\\|_F} = \\sqrt{\\frac{\\sum_{i=r+1}^{n} \\sigma_i^2}{\\sum_{i=1}^{n} \\sigma_i^2}}",
      citations: ["hu2022lora", "liu2024dora"]
    },
    {
      id: "dd-intro-l10-merge",
      slideId: "intro-l10-merge",
      title: "Linear Mode Connectivity, Basin Boundaries, and Task Algebra",
      category: "theory",
      markdown: "Task Arithmetic [@ilharco2023taskarith] relies on linear mode connectivity: models fine-tuned from a common pretrained anchor $W_{\\text{base}}$ usually stay inside one shared low-loss basin where displacements $\\tau_k = W_k - W_{\\text{base}}$ compose approximately linearly (allowing addition for multi-tasking or negation $-\\tau_{\\text{toxic}}$ for unlearning). Crucially, this breaks completely for two models trained from *different* random initializations due to neuron permutation symmetries, where linear averaging lands on a high-loss barrier unless neurons are aligned first. Even inside one shared basin, obtuse angles ($\\theta > 90^\\circ$) cause coordinate cancellation, motivating TIES [@yadav2023ties] and SLERP.",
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
