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
      body: "Full BF16 Adam training of a 70B model needs `1,050.2 GiB` HBM: `130.4 GiB` weights (`2 B/param`), `130.4 GiB` grads (`2 B/param`), `782.3 GiB` FP32 master weights, momentum, and variance (`12 B/param`), plus `7.2 GiB` activations vs one `80 GiB` H100. Standard 70B LoRA ($r = 16$) still uses `144.6 GiB` (`131.4 GiB` BF16 base plus adapter), while QLoRA ($r = 16$) fits in `48.1 GiB` (`35.6` NF4 base+adapter, `7.1` grads/Adam, `5.4` activations). Left traces Frobenius error and energy vs $r$; right stacks HBM vs `80 GiB`.",
      callout: "Freezing 4-bit quantized weights and updating only low-rank adapters brings 70B training under 80 GiB.",
      presetPatch: { view: "peft", modelBillions: 70, method: "qlora", loraRank: 16 }
    },
    {
      id: "intro-l10-awq",
      kicker: "Salient Channel Protection",
      title: "Why Naive 4-Bit Rounding Breaks Outlier Features",
      body: "Transformer layers contain rare **salient outlier channels** (roughly 1% of input coordinates $x_i$ carrying `12x` typical amplitude here) that amplify weight rounding noise $\\Delta w_i$ inside $y = \\sum_i w_i x_i$. On the left (or top) 4-bit MSE bars, **uniform INT4** (15 symmetric bins) suffers `0.326` output error, while **NormalFloat4** (NF4: 16 equal-probability Gaussian quantile bins denser near zero) cuts that to `0.166`. **Activation-Aware Weight Quantization** (AWQ) scales salient weight columns by $s = 3 > 1$ before rounding and divides $x_i$ by $s$, preserving $w_i x_i$ and dropping MSE to `0.046`.",
      callout: "Protecting the top salient weight channels preserves precision without mixed-precision hardware.",
      presetPatch: { view: "quant", quantBits: "4", useAwq: false }
    },
    {
      id: "intro-l10-peft",
      kicker: "Low-Rank Subspaces",
      title: "LoRA, DoRA & Projected Optimizer States",
      body: "Fine-tuning weight updates exhibit rapid **singular-value decay**, so a low-rank product $BA$ ($r \\ll d$) cuts **Frobenius approximation error** quickly on the left (or top) curve. **LoRA** freezes base weights $W_0$ and learns only $BA$. **DoRA** (Weight-Decomposed Low-Rank Adaptation) decouples $W_0 + BA$ into a trainable per-column magnitude $m$ times a normalized direction to mirror full tuning. **QLoRA** packs frozen weights into 4-bit NF4 with double-quantized block scales (`~0.53 B/param`), whereas **GaLore** keeps full BF16 weights and projects gradients onto rank-$r$ subspaces to shrink Adam states.",
      callout: "Low-rank structure compresses both trainable adapter parameters and optimizer momentum buffers.",
      presetPatch: { view: "peft", modelBillions: 7, method: "dora", loraRank: 16 }
    },
    {
      id: "intro-l10-merge",
      kicker: "Zero-Training Composition",
      title: "Combining Specialist Adapters Without Sign Collapse",
      body: "Specialists trained from one base form **task vectors** $\\tau_k = W_k - W_{\\text{base}}$ at **conflict angle** $\\theta \\in [0, 180]$ deg. At `135 deg` on the left (or top), **Linear Sum** cancels opposite signs (`66.9%` on both tasks), **Task Arithmetic** scales by $\\lambda$, and **SLERP** interpolates on a sphere. **TIES** trims the bottom 35% deltas, elects majority-mass signs, and averages agreeing values. See [Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq) and [Lab L.3](#lab=distributed-5d-parallelism-zero-fsdp).",
      callout: "Trimming redundant coordinates and resolving sign conflicts prevents destructive task cancellation.",
      presetPatch: { view: "merge", mergeMethod: "ties", mergeConflictDeg: 135, mergeLambda: 0.7 }
    }
  ],

  steps: [
    {
      id: "step-l10-quant",
      title: "Outlier Quantization & AWQ Scaling",
      body: "Inspect the left (or top) 4-bit MSE bar chart comparing three strategies when one salient input channel carries `12x` typical amplitude. Naive **uniform INT4** leaves output MSE at `0.326` because symmetric bins waste precision on rare tails; unscaled **NF4** quantile bins reduce that to `0.166`, yet still ignore the giant input multiplier. Toggle **AWQ Outlier Scaling** on to apply per-channel scaling ($s = 3$) and watch 4-bit error fall to `0.046` (over `7x` below uniform INT4 and over `3.5x` below NF4) on the right (or bottom) precision sweep.",
      tryPrompt: "Keep 4-bit precision selected and enable AWQ outlier scaling to drop output distortion below 0.06.",
      presetPatch: { view: "quant", quantBits: "4", useAwq: false },
      visibleControls: ["view", "quantBits", "useAwq"],
      visibleLayers: ["quant"],
      focusHandles: ["precision-handle"],
      takeaway: "Scaling salient channels prior to 4-bit rounding slashes outlier-amplified output distortion without changing bit-width.",
      whyExplanation: "Quantization step size follows each tensor's largest absolute weight. Pre-multiplying the high-activation weight column by $s = 3$ lifts it above background rounding noise before INT4 snapping, and dividing the matching input activation by $s$ cancels the scale factor inside the matrix product.",
      goal: {
        prompt: "In the Quant & AWQ view at INT4 precision, enable AWQ outlier scaling.",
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
          return `${precisionLabel(sim.quantBits)} | AWQ: ${sim.useAwq ? "On" : "Off"} | MSE: ${res.activeQuantMse.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l10-1",
          kicker: "Outlier Amplification",
          title: "Why Salient Channels Dominate Rounding Error",
          body: "In a dot product $y = \\sum_i w_i x_i$, any weight rounding error $\\Delta w_i$ gets multiplied directly by input activation $x_i$ before summing. Because squared output error grows with $(x_i \\Delta w_i)^2$, a single `12x` outlier channel magnifies its quantization error `144x` relative to a unit channel. Even if only 1% of activations spike this way, they dominate total perplexity collapse, which is why protecting salient columns beats adding finer uniform bins everywhere.",
          callout: "Error in $y$ scales with $|x_i \\Delta w_i|$, so protecting high-$|x_i|$ columns is far more effective than finer uniform bins."
        }
      ],
      formalization: {
        label: "AWQ Equivalent Scale Transform",
        formula: "Q(w \\cdot s) \\cdot \\frac{x}{s} \\approx w x, \\qquad \\text{Err}(y) \\propto \\frac{\\Delta_w}{s} |x|",
        citations: ["lin2023awq"]
      },
      microCheck: {
        question: "Why does AWQ multiply salient weight columns by a scale factor s > 1 before rounding?",
        options: [
          "To make the quantized model require twice as many bits per weight",
          "To shrink relative rounding error on weights paired with large activation channels while keeping the product exact via x / s",
          "To zero out all negative weights before inference",
          "To convert low-rank adapters back into BF16"
        ],
        correctIndex: 1,
        hint: "Think about how multiplying w by s and dividing x by s preserves w times x.",
        explanation: "Scaling salient weights by s > 1 reduces their relative quantization step size when multiplied by large activations, while dividing x by s preserves the mathematical dot product."
      }
    },
    {
      id: "step-l10-dora",
      title: "LoRA Rank-r Subspace & DoRA",
      body: "Examine the singular-value decay curve on the left (or top) panel. At **Adapter Rank r** $= 4$, the low-rank matrix leaves a large relative **Frobenius error** of `0.546`, capturing only 70.2% of task energy. Raising rank to `16` slices that error to `0.094` and captures 99.1% of energy because most update energy concentrates in the leading singular vectors. Standard LoRA couples length and direction inside $W_0 + BA$, whereas **DoRA** splits out a trainable column magnitude vector. Switch to **DoRA** and raise **Adapter Rank r** to at least `16`.",
      tryPrompt: "Select DoRA in the PEFT view and increase rank r to 16 or higher.",
      presetPatch: { view: "peft", modelBillions: 7, method: "lora", loraRank: 4 },
      visibleControls: ["view", "method", "loraRank"],
      visibleLayers: ["peft"],
      focusHandles: ["rank-handle"],
      takeaway: "Rank r >= 16 captures over 95% of task-update energy, and DoRA aligns magnitude-direction dynamics with full fine-tuning.",
      whyExplanation: "Because task updates decay exponentially across singular modes, expanding rank from `4` to `16` picks up nearly all remaining spectral variance. Separately learning per-column norms prevents the rank-limited adapter from spending capacity just rescaling vectors, matching full-parameter learning trajectories more closely.",
      goal: {
        prompt: "Select the DoRA regime and raise adapter rank r to at least 16.",
        check: (sim: LabL10Sim) => sim.view === "peft" && sim.method === "dora" && sim.loraRank >= 16,
        progressText: (sim: LabL10Sim) => `Regime: ${methodLabel(sim.method)} | Rank r: ${sim.loraRank} (target DoRA, r >= 16)`
      },
      bridgePages: [
        {
          id: "bridge-l10-2",
          kicker: "Vector Decomposition",
          title: "Magnitude vs Direction in Weight Updates",
          body: "In Step 1 we protected frozen weights from rounding distortion; now we decide how to parameterize new task updates without updating every entry. Empirical analysis of full fine-tuning reveals that layers often rotate a column vector's direction independently of changing its length, whereas vanilla LoRA forces linear coupling through $W_0 + BA$. **DoRA** explicitly decomposes the updated matrix into a trainable per-column magnitude vector $m$ multiplying unit-normalized directional columns, adding tiny parameter overhead (`0.004 B/param`) for stronger expressivity.",
          callout: "Separating norm scaling from directional rotation improves convergence at low adapter rank."
        }
      ],
      formalization: {
        label: "LoRA & DoRA Parameterization",
        formula: "W_{\\text{LoRA}} = W_0 + B A, \\qquad W_{\\text{DoRA}} = m \\odot \\frac{W_0 + B A}{\\|W_0 + B A\\|_c}",
        citations: ["hu2022lora", "liu2024dora"]
      },
      microCheck: {
        question: "How does DoRA modify standard LoRA weight adaptation?",
        options: [
          "It replaces all matrix multiplications with 4-bit lookup tables",
          "It deletes the frozen pretrained weight matrix W_0",
          "It decomposes the weight update into a trainable column magnitude vector and a normalized directional update",
          "It projects gradients onto random Gaussian vectors every step"
        ],
        correctIndex: 2,
        hint: "Think about the two components of a vector: length and direction.",
        explanation: "DoRA separates the magnitude vector m from the normalized directional matrix (W_0 + BA) / ||W_0 + BA||_c, letting low-rank updates match full fine-tuning dynamics."
      }
    },
    {
      id: "step-l10-qlora-galore",
      title: "QLoRA & GaLore Optimizer Memory",
      body: "Compare the stacked HBM memory bars on the right (or bottom) panel at **Model Size** `70B`. Even with rank-16 **LoRA**, frozen BF16 base weights plus adapter take `131.4 GiB`, pushing total HBM to `144.6 GiB` above the dashed `80 GiB` single-GPU ceiling. Switching to **QLoRA** stores the frozen base in 4-bit NF4 with double quantization (`~0.53 B/param`), pulling weights down to `35.6 GiB` and total memory to `48.1 GiB`. **GaLore** instead keeps full BF16 weights while shrinking Adam states in a rank-$r$ gradient subspace.",
      tryPrompt: "Keep model size at 70B and switch to QLoRA so the entire fine-tune fits under 80 GiB.",
      presetPatch: { view: "peft", modelBillions: 70, method: "lora", loraRank: 16 },
      visibleControls: ["view", "modelBillions", "method", "loraRank"],
      visibleLayers: ["peft"],
      focusHandles: ["rank-handle"],
      takeaway: "QLoRA fits 70B fine-tuning onto one 80 GiB GPU by compressing frozen base weights to 4-bit NF4 alongside tiny rank-r Adam states.",
      whyExplanation: "Adapters alone trim only the gradient and Adam pools (`1.0 GiB` plus `6.1 GiB` at `70B`, `r = 16`), leaving the `131.4 GiB` BF16 base tensor untouched. Compressing that frozen base tensor nearly `4x` into double-quantized 4-bit NF4 clears the `80 GiB` H100 ceiling with `31.9 GiB` to spare.",
      goal: {
        prompt: "Keep model size >= 65B and switch to QLoRA to bring total GPU memory under 80 GiB.",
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
          return `${sim.modelBillions}B ${methodLabel(sim.method)} | Total: ${res.totalGiB.toFixed(1)} GiB (limit 80)`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l10-3",
          kicker: "HBM Memory Ledger",
          title: "Where GPU Memory Actually Goes During Training",
          body: "Step 2 shrunk the trainable adapter subspace, yet single-GPU feasibility depends on all four HBM pools together. Mixed-precision Adam allocates `2 B/param` for BF16 weights, `2 B/param` for gradients, and `12 B/param` for FP32 master weights plus first and second moments (`16 B/param` total before activations). At `70B`, **QLoRA** compresses both optimizer states (via low-rank adapters) and the frozen base matrix (via 4-bit NF4 + double-quantized block scales), whereas **GaLore** shrinks only optimizer states while keeping `130.4 GiB` BF16 weights for full-rank updates.",
          callout: "Optimizer states consume 6x more memory than weights in full training; QLoRA compresses both."
        }
      ],
      formalization: {
        label: "Training HBM Memory Ledger",
        formula: "M_{\\text{QLoRA}} \\approx 0.53 P + 14 r_{\\text{frac}} P + M_{\\text{act}} \\;\\;\\text{bytes}",
        citations: ["dettmers2023qlora", "zhao2024galore"]
      },
      microCheck: {
        question: "Why does 70B standard LoRA still fail to fit on an 80 GiB GPU while 70B QLoRA succeeds?",
        options: [
          "Standard LoRA keeps the frozen 70B base weights in 16-bit precision (~130 GiB), whereas QLoRA compresses them to 4-bit NF4 (~36 GiB)",
          "Standard LoRA uses 64-bit floating point gradients on every token",
          "QLoRA removes the attention layers during backpropagation",
          "QLoRA increases the rank r to 256 to save memory"
        ],
        correctIndex: 0,
        hint: "Check the blue Weights segment in the stacked HBM bar chart.",
        explanation: "LoRA shrinks gradients and optimizer states, but 70B frozen BF16 weights alone still require ~130 GiB. QLoRA quantizes those frozen weights to 4-bit NF4 with double quantization, fitting comfortably under 80 GiB."
      }
    },
    {
      id: "step-l10-ties",
      title: "Model Merging & Sign Interference",
      body: "Switch to **Model Merging** at **Task Conflict Angle** `135 deg` and **Merge Scale Lambda** `0.70` (conflict norm `3.57`). Under naive **Linear Sum**, opposing coordinates cancel directly across the blue Task A and orange Task B arrows on the left (or top), pinning both retention curves on the right (or bottom) down at 66.9%. Switch **Merging Rule** to **TIES** to trim the bottom 35% small noisy deltas, elect each coordinate's majority-mass sign, and merge only agreeing entries (lifting sharper Task A retention to 73.4% vs 57.1% on Task B here).",
      tryPrompt: "With task conflict angle at 120 deg or higher, switch from Linear Sum to TIES merging.",
      presetPatch: { view: "merge", mergeMethod: "sum", mergeConflictDeg: 135, mergeLambda: 0.7 },
      visibleControls: ["view", "mergeMethod", "mergeConflictDeg", "mergeLambda"],
      visibleLayers: ["merge"],
      focusHandles: ["conflict-handle"],
      takeaway: "Trimming low-magnitude noise and electing consensus signs prevents destructive sign cancellation when merging conflicting task vectors.",
      whyExplanation: "Most entries in fine-tuned deltas are small noise rather than critical features. Zeroing out the bottom 35% before majority-mass sign election stops opposing clutter from cancelling dominant coordinates, though the stronger-magnitude task can win contested ties asymmetrically.",
      goal: {
        prompt: "Keep conflict angle >= 120 deg and switch the merging rule to TIES.",
        check: (sim: LabL10Sim) => sim.view === "merge" && sim.mergeConflictDeg >= 120 && sim.mergeMethod === "ties",
        progressText: (sim: LabL10Sim) => `Rule: ${mergeLabel(sim.mergeMethod)} | Angle: ${sim.mergeConflictDeg} deg`
      },
      bridgePages: [
        {
          id: "bridge-l10-4",
          kicker: "Sign Interference",
          title: "Task Vectors and Constructive Interference",
          body: "Step 3 showed how to train specialist adapters cheaply on one GPU; combining several specialists without retraining starts with **task vectors** $\\tau_k = W_k - W_{\\text{base}}$. Simply summing $\\tau_A + \\tau_B$ works when vectors point together ($\\theta \\approx 0^\\circ$), yet fails sharply past $90^\\circ$ as opposite signs cancel useful features. **Task Arithmetic** rescales the sum by $\\lambda$, **SLERP** walks along the sphere between two endpoints, and **TIES** resolves coordinate tug-of-war in three steps: Trim, Elect Sign, and disjoint Merge.",
          callout: "TIES decouples magnitude trimming from sign election before averaging surviving parameters."
        }
      ],
      formalization: {
        label: "TIES Trim-Elect-Merge Rule",
        formula: "\\tau_{\\text{TIES}} = \\lambda \\cdot \\operatorname{Merge}\\Big(\\operatorname{ElectSign}\\big(\\operatorname{Trim}_k(\\tau_A), \\operatorname{Trim}_k(\\tau_B)\\big)\\Big)",
        citations: ["ilharco2023taskarith", "yadav2023ties"]
      },
      microCheck: {
        question: "What are the three sequential operations performed by TIES-Merging to reduce task interference?",
        options: [
          "Quantize to INT4, decompose rank, and scale by activation norm",
          "Trim redundant low-magnitude deltas, elect majority sign per coordinate, and average agreeing values",
          "Freeze the base weights, run AdamW for one epoch, and average checkpoints",
          "Normalize every layer by vocabulary size and apply cosine annealing"
        ],
        correctIndex: 1,
        hint: "The acronym TIES stands for Trim, Elect Sign, and Merge.",
        explanation: "TIES trims low-magnitude noisy parameters, elects the consensus sign with larger total magnitude per coordinate, and averages only the parameters matching that elected sign."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-l10-awq",
      title: "Activation-Aware Quantization",
      question: "Why does uniform 4-bit weight quantization cause severe accuracy collapse on LLMs unless outlier channels are protected?",
      options: [
        "Because 4-bit weights cannot represent negative numbers",
        "Because a small fraction of input activation channels have huge magnitudes that amplify weight rounding error in matrix products",
        "Because uniform quantization changes the model vocabulary size",
        "Because LoRA adapters only operate in FP64 precision"
      ],
      correctIndex: 1,
      hint: "Look at how rounding error on a weight coordinate scales when multiplied by an activation outlier.",
      explanation: "Activation outliers amplify rounding noise on the small subset of weights multiplying them. AWQ scales those salient weight channels up before quantization and divides inputs accordingly."
    },
    {
      id: "quiz-l10-nf4",
      title: "NormalFloat4 Quantile Design",
      question: "What statistical assumption makes the 4-bit NormalFloat (NF4) codebook more accurate than uniform INT4 for pretrained LLM weights?",
      options: [
        "Pretrained weights are uniformly distributed between 0 and 1",
        "Pretrained weights are strictly positive integers",
        "Pretrained weights follow an approximately zero-centered normal distribution, so equal-probability quantile bins allocate denser levels near zero",
        "Pretrained weights are identical across all attention heads"
      ],
      correctIndex: 2,
      hint: "Think about the bell-shaped distribution of neural network weights and information-theoretically optimal binning.",
      explanation: "NF4 places its 16 quantization levels at equal quantiles of a standard normal distribution, allocating high resolution where weight density is highest near zero."
    },
    {
      id: "quiz-l10-galore",
      title: "GaLore vs LoRA Memory",
      question: "How does GaLore reduce training memory while still updating the full weight matrix rather than freezing it?",
      options: [
        "It projects gradients into a low-rank subspace so Adam optimizer moments live in rank-r buffers instead of full matrix buffers",
        "It discards all gradients after the first attention block",
        "It stores optimizer states on CPU swap without computing gradients",
        "It freezes 99% of transformer layers permanently"
      ],
      correctIndex: 0,
      hint: "Recall that Adam momentum and variance occupy far more memory than the weights themselves.",
      explanation: "GaLore projects the weight gradient using SVD-derived subspaces and tracks Adam first and second moments in that compact rank-r space, enabling full-parameter updates with low optimizer HBM."
    },
    {
      id: "quiz-l10-dora",
      title: "DoRA Decomposition",
      question: "What architectural separation distinguishes DoRA from standard LoRA?",
      options: [
        "DoRA quantizes activations to 2 bits during backward passes",
        "DoRA replaces softmax attention with linear state spaces",
        "DoRA merges multiple checkpoints via spherical interpolation",
        "DoRA decouples a trainable column-wise magnitude vector from the normalized low-rank directional update"
      ],
      correctIndex: 3,
      hint: "Think of decomposing a weight vector into norm (magnitude) and unit direction.",
      explanation: "DoRA splits pretrained weights into magnitude and direction components and applies low-rank adaptation only to the directional update while learning the magnitude vector directly."
    },
    {
      id: "quiz-l10-ties",
      title: "Task Interference & TIES",
      question: "What failure mode occurs when naively adding two conflicting task vectors whose angle approaches 180 degrees?",
      options: [
        "Opposite-sign weight updates cancel out constructively needed features while retaining noisy deltas",
        "The model parameter count doubles permanently",
        "KV-cache sequence length drops to one token",
        "Every layer collapses to an identity matrix"
      ],
      correctIndex: 0,
      hint: "Think about adding +1 and -1 on the same weight coordinate.",
      explanation: "When conflicting task vectors have opposing signs on shared coordinates, naive summing cancels task-critical displacements; TIES trims noise and elects a dominant sign before merging."
    }
  ],

  diveDeeper: [
    {
      id: "dive-l10-quant",
      title: "AWQ & NF4: Protecting Outliers and Matching Weight Distributions",
      category: "architecture",
      markdown: "Post-training quantization compresses weight tensors $W$ to 4 bits, cutting HBM traffic by $4\\times$. Uniform INT4 fails when systematic activation outliers in $X$ amplify rounding error $\\Delta W$. AWQ [@lin2023awq] introduces per-channel scaling $s$ calibrated solely from activation statistics ($W' = s W$, $X' = X / s$), protecting the top salient channels without mixed-precision kernels. For fine-tuning, QLoRA [@dettmers2023qlora] introduces 4-bit NormalFloat (NF4), placing quantization bins at equal quantiles of $\\mathcal{N}(0, 1)$, paired with double quantization of blockwise scales.",
      formula: "y = (W \\cdot s) \\left(\\frac{X}{s}\\right), \\qquad q_i = \\frac{1}{2}\\left(Q_X\\!\\left(\\frac{i}{2^k+1}\\right) + Q_X\\!\\left(\\frac{i+1}{2^k+1}\\right)\\right)",
      citations: ["lin2023awq", "dettmers2023qlora"]
    },
    {
      id: "dive-l10-peft",
      title: "Low-Rank Subspaces: LoRA, DoRA & GaLore",
      category: "systems",
      markdown: "Fine-tuning updates $\\Delta W$ have low intrinsic rank, which LoRA [@hu2022lora] exploits via frozen base weights plus trainable rank-$r$ factors $B A$. DoRA [@liu2024dora] improves expressivity by decomposing weights into scalar magnitudes $m$ and directional unit matrices so low-rank updates mirror full-parameter optimization trajectories. When full-rank weight trajectories are needed, GaLore [@zhao2024galore] keeps weights in BF16 and projects gradients $G_t$ into a slowly updated rank-$r$ SVD subspace so Adam states $(M_t, V_t)$ shrink by $d / r$.",
      formula: "\\text{Mem}_{\\text{Adam}} = 12 P \\;\\xrightarrow{\\text{LoRA}}\\approx 14 r_{\\text{frac}} P \\;\\xrightarrow{\\text{QLoRA}}\\approx 0.53 P + 14 r_{\\text{frac}} P",
      citations: ["hu2022lora", "liu2024dora", "dettmers2023qlora", "zhao2024galore"]
    },
    {
      id: "dive-l10-merge",
      title: "Task Arithmetic, TIES & SLERP in Weight Space",
      category: "theory",
      markdown: "Task Arithmetic [@ilharco2023taskarith] treats fine-tuning displacements $\\tau_k = \\theta_k - \\theta_0$ as algebraic vectors that can be added or negated to compose or unlearn skills. However, redundant noisy entries and opposing signs across tasks cause destructive interference when tasks conflict. TIES-Merging [@yadav2023ties] resolves this by trimming small-magnitude parameters, electing the dominant sign per coordinate, and averaging only agreeing deltas.",
      formula: "\\theta_{\\text{merged}} = \\theta_0 + \\lambda \\sum_{k} \\tilde{\\tau}_k \\odot \\mathbb{I}[\\operatorname{sgn}(\\tilde{\\tau}_k) = \\gamma_{\\text{elect}}]",
      citations: ["ilharco2023taskarith", "yadav2023ties"]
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
