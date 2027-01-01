import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused,
  type PanelBox
} from "../../components/canvasPrimitives";
import { computeDistributed5dParallelism } from "../../sim/llmSystemsArchCore";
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

export interface LabL3Sim {
  view: "memory" | "pipeline";
  modelParamsB: number;
  zeroStage: 0 | 1 | 2 | 3;
  dpDegree: 1 | 2 | 4 | 8;
  tpDegree: 1 | 2 | 4;
  ppDegree: 1 | 2 | 4;
  cpDegree: 1 | 2 | 4;
  activationCheckpointing: boolean;
  microbatchesM: number;
  seqLen: number;
  interNodeBwGBps: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "memory",
  modelParamsB: 13,
  zeroStage: 0,
  dpDegree: 4,
  tpDegree: 2,
  ppDegree: 2,
  cpDegree: 1,
  activationCheckpointing: false,
  microbatchesM: 8,
  seqLen: 4096,
  interNodeBwGBps: 200
};

function buildParamsKey(sim: Omit<LabL3Sim, "lastParamsKey">): string {
  return `${sim.view}|${sim.modelParamsB}|${sim.zeroStage}|${sim.dpDegree}|${sim.tpDegree}|${sim.ppDegree}|${sim.cpDegree}|${sim.activationCheckpointing}|${sim.microbatchesM}|${sim.seqLen}|${sim.interNodeBwGBps}`;
}

function toSimParams(params: LabParams): LabL3Sim {
  const viewRaw = String(params.view ?? "memory");
  const view: "memory" | "pipeline" = viewRaw === "pipeline" ? "pipeline" : "memory";
  const modelParamsB = clamp(Math.round(Number(params.modelParamsB ?? 13)), 7, 70);
  const zeroStageRaw = Number(params.zeroStage ?? 0);
  const zeroStage = (zeroStageRaw === 1 || zeroStageRaw === 2 || zeroStageRaw === 3 ? zeroStageRaw : 0) as 0 | 1 | 2 | 3;
  const dpRaw = Number(params.dpDegree ?? 4);
  const dpDegree = (dpRaw === 1 || dpRaw === 2 || dpRaw === 8 ? dpRaw : 4) as 1 | 2 | 4 | 8;
  const tpRaw = Number(params.tpDegree ?? 2);
  const tpDegree = (tpRaw === 1 || tpRaw === 4 ? tpRaw : 2) as 1 | 2 | 4;
  const ppRaw = Number(params.ppDegree ?? 2);
  const ppDegree = (ppRaw === 1 || ppRaw === 4 ? ppRaw : 2) as 1 | 2 | 4;
  const cpRaw = Number(params.cpDegree ?? 1);
  const cpDegree = (cpRaw === 2 || cpRaw === 4 ? cpRaw : 1) as 1 | 2 | 4;
  const rawAct = params.activationCheckpointing;
  const activationCheckpointing =
    rawAct === true || rawAct === "true" || rawAct === "full" || rawAct === "selective";
  const microbatchesM = clamp(Math.round(Number(params.microbatchesM ?? 8)), 2, 16);
  const seqLen = clamp(Math.round(Number(params.seqLen ?? 4096)), 1024, 8192);
  const interNodeBwGBps = clamp(Math.round(Number(params.interNodeBwGBps ?? 200)), 50, 400);

  const base = {
    view,
    modelParamsB,
    zeroStage,
    dpDegree,
    tpDegree,
    ppDegree,
    cpDegree,
    activationCheckpointing,
    microbatchesM,
    seqLen,
    interNodeBwGBps
  };
  return { ...base, lastParamsKey: buildParamsKey(base) };
}

function syncSimWithParams(sim: LabL3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function evalSim(sim: LabL3Sim) {
  return computeDistributed5dParallelism({
    modelParamsB: sim.modelParamsB,
    zeroStage: sim.zeroStage,
    dpDegree: sim.dpDegree,
    tpDegree: sim.tpDegree,
    ppDegree: sim.ppDegree,
    cpDegree: sim.cpDegree,
    activationCheckpointing: sim.activationCheckpointing ? "full" : "none",
    microbatchesM: sim.microbatchesM,
    seqLen: sim.seqLen,
    interNodeBwGBps: sim.interNodeBwGBps
  });
}

function estimatePanelInnerRect(panel: PanelBox): SafeRect {
  const isCompactH = panel.h < 148;
  const isUltraCompact = panel.h < 120;
  const pad = isCompactH ? (isUltraCompact ? 6 : 8) : panel.w < 460 ? 10 : 12;
  const headerH = isCompactH ? (isUltraCompact ? 19 : 22) : panel.w < 460 ? 30 : 34;
  const ix = panel.x + pad;
  const iy = panel.y + headerH + 2;
  const iw = Math.max(20, panel.w - pad * 2);
  const ih = Math.max(20, panel.h - headerH - pad - 2);
  return {
    x: ix,
    y: iy,
    w: iw,
    h: ih,
    cx: ix + iw * 0.5,
    cy: iy + ih * 0.5,
    fullW: panel.w,
    fullH: panel.h
  };
}

function getHandleTrackGeom(leftInner: SafeRect, view?: LabL3Sim["view"]) {
  if (view === "pipeline" && leftInner.h < 150 && leftInner.w >= 240) {
    const trackW = clamp(Math.floor(leftInner.w * 0.22), 56, 84);
    const trackX = leftInner.x + leftInner.w - trackW - 14;
    const trackY = leftInner.y + leftInner.h - 14;
    return { trackX, trackW, trackY, isCompact: true, sideMounted: true };
  }
  const isCompact = leftInner.w < 260 || leftInner.h < 160;
  const sidePad = isCompact ? 14 : 20;
  const trackX = leftInner.x + sidePad;
  const trackW = Math.max(60, leftInner.w - sidePad * 2);
  const trackY = leftInner.y + leftInner.h - (isCompact ? 11 : 14);
  return { trackX, trackW, trackY, isCompact, sideMounted: false };
}

const LabL3Inspector: React.FC<LabInspectorProps<LabL3Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "memory", label: "Memory HBM" },
        { key: "pipeline", label: "Pipeline & MFU" }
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
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Model Size: ${p.modelParamsB}B`),
      React.createElement("input", {
        type: "range",
        min: 7,
        max: 70,
        step: 1,
        value: p.modelParamsB,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("modelParamsB", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    p.view === "memory" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `ZeRO / FSDP Stage: ${p.zeroStage}`),
        React.createElement(
          "div",
          { style: { display: "flex", gap: "4px" } },
          [0, 1, 2, 3].map((s) =>
            React.createElement(
              "button",
              {
                key: s,
                onClick: () => setParam("zeroStage", String(s)),
                style: {
                  flex: 1,
                  padding: "4px",
                  borderRadius: "4px",
                  fontSize: "11px",
                  fontWeight: 600,
                  cursor: "pointer",
                  background: p.zeroStage === s ? PALETTE.purple : PALETTE.soft,
                  color: p.zeroStage === s ? "#ffffff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`
                }
              },
              s === 0 ? "Off" : `ZeRO-${s}`
            )
          )
        )
      ),
    p.view === "memory" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Data Parallel: DP=${p.dpDegree}`),
        React.createElement(
          "div",
          { style: { display: "flex", gap: "4px" } },
          [1, 2, 4, 8].map((d) =>
            React.createElement(
              "button",
              {
                key: d,
                onClick: () => setParam("dpDegree", String(d)),
                style: {
                  flex: 1,
                  padding: "4px",
                  borderRadius: "4px",
                  fontSize: "11px",
                  fontWeight: 600,
                  cursor: "pointer",
                  background: p.dpDegree === d ? PALETTE.blue : PALETTE.soft,
                  color: p.dpDegree === d ? "#ffffff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`
                }
              },
              `DP=${d}`
            )
          )
        )
      ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Tensor Parallel: TP=${p.tpDegree}`),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "4px" } },
        [1, 2, 4].map((tp) =>
          React.createElement(
            "button",
            {
              key: tp,
              onClick: () => setParam("tpDegree", String(tp)),
              style: {
                flex: 1,
                padding: "4px",
                borderRadius: "4px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.tpDegree === tp ? PALETTE.blue : PALETTE.soft,
                color: p.tpDegree === tp ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            `TP=${tp}`
          )
        )
      )
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Context Parallel: CP=${p.cpDegree}`),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "4px" } },
        [1, 2, 4].map((cp) =>
          React.createElement(
            "button",
            {
              key: cp,
              onClick: () => setParam("cpDegree", String(cp)),
              style: {
                flex: 1,
                padding: "4px",
                borderRadius: "4px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.cpDegree === cp ? PALETTE.green : PALETTE.soft,
                color: p.cpDegree === cp ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            `CP=${cp}`
          )
        )
      )
    ),
    p.view === "memory" &&
      React.createElement(
        "div",
        { style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" } },
        React.createElement("span", { style: { color: PALETTE.sub } }, "Act Checkpointing"),
        React.createElement(
          "button",
          {
            onClick: () => setParam("activationCheckpointing", !p.activationCheckpointing),
            style: {
              padding: "4px 10px",
              borderRadius: "4px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.activationCheckpointing ? PALETTE.green : PALETTE.soft,
              color: p.activationCheckpointing ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          p.activationCheckpointing ? "Full" : "Off"
        )
      ),
    p.view === "pipeline" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Pipeline Stages: PP=${p.ppDegree}`),
        React.createElement(
          "div",
          { style: { display: "flex", gap: "4px" } },
          [1, 2, 4].map((pp) =>
            React.createElement(
              "button",
              {
                key: pp,
                onClick: () => setParam("ppDegree", String(pp)),
                style: {
                  flex: 1,
                  padding: "4px",
                  borderRadius: "4px",
                  fontSize: "11px",
                  fontWeight: 600,
                  cursor: "pointer",
                  background: p.ppDegree === pp ? PALETTE.orange : PALETTE.soft,
                  color: p.ppDegree === pp ? "#ffffff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`
                }
              },
              `PP=${pp}`
            )
          )
        )
      ),
    p.view === "pipeline" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Microbatches: ${p.microbatchesM}`),
        React.createElement("input", {
          type: "range",
          min: 2,
          max: 16,
          step: 1,
          value: p.microbatchesM,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("microbatchesM", parseInt(e.target.value, 10)),
          style: { width: "100%" }
        })
      ),
    p.view === "pipeline" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Inter-Node BW: ${p.interNodeBwGBps} GB/s`),
        React.createElement("input", {
          type: "range",
          min: 50,
          max: 400,
          step: 25,
          value: p.interNodeBwGBps,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("interNodeBwGBps", parseInt(e.target.value, 10)),
          style: { width: "100%" }
        })
      )
  );
};

export const labL3Distributed5dZeroFsdp: LabDefinition<LabL3Sim> = {
  slug: "distributed-5d-parallelism-zero-fsdp",
  code: "L.3",
  pillarId: "pillar6_llm",
  title: "Distributed 5D Parallelism, ZeRO/FSDP Sharding & Pipeline Bubbles",
  shortTitle: "5D Parallelism & FSDP",
  subtitle: "Explore tensor, context, data, and pipeline parallelism alongside ZeRO/FSDP optimizer sharding, activation checkpointing, and 1F1B pipeline schedules.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "parallel-mesh",
  controlsSummary: "Switch between HBM memory breakdown and 1F1B pipeline views, and tune model size, ZeRO stage, data/tensor/context/pipeline parallelism, activation checkpointing, microbatches, and bandwidth.",
  landmarkPapers: ["rajbhandari2020zero", "dao2022flashattn", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL3Sim => toSimParams(params),
  resetSim: (sim: LabL3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "ddp-oom",
      label: "Standard DDP OOM",
      description: "30B parameter model with unsharded optimizer state on 80 GiB H100 GPUs, exceeding single-rank memory.",
      params: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, microbatchesM: 8, seqLen: 4096, interNodeBwGBps: 200 }
    },
    {
      id: "zero3-fsdp",
      label: "ZeRO-3 FSDP Fit",
      description: "Sharding optimizer states, gradients, and model parameters across data-parallel ranks to fit within 80 GiB HBM.",
      params: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 2, ppDegree: 1, cpDegree: 1, activationCheckpointing: false, microbatchesM: 8, seqLen: 4096, interNodeBwGBps: 200 }
    },
    {
      id: "pp-high-bubble",
      label: "PP High Bubble",
      description: "Pipeline parallelism with few microbatches showing a large idle bubble fraction and reduced Model FLOPs Utilization.",
      params: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 3, seqLen: 4096, interNodeBwGBps: 100 }
    },
    {
      id: "pp-1f1b-balanced",
      label: "1F1B Balanced Schedule",
      description: "Balanced 1F1B microbatch pipelining that shrinks idle bubbles and raises Model FLOPs Utilization.",
      params: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, seqLen: 4096, interNodeBwGBps: 300 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Memory HBM", value: "memory" },
        { label: "Pipeline & MFU", value: "pipeline" }
      ]
    },
    {
      kind: "slider",
      key: "modelParamsB",
      label: "Model Size (B)",
      min: 7,
      max: 70,
      step: 1
    },
    {
      kind: "segment",
      key: "zeroStage",
      label: "ZeRO / FSDP Stage",
      options: [
        { label: "Off (0)", value: "0" },
        { label: "ZeRO-1", value: "1" },
        { label: "ZeRO-2", value: "2" },
        { label: "ZeRO-3", value: "3" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "memory") === "memory"
    },
    {
      kind: "segment",
      key: "dpDegree",
      label: "Data Parallel",
      options: [
        { label: "1", value: "1" },
        { label: "2", value: "2" },
        { label: "4", value: "4" },
        { label: "8", value: "8" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "memory") === "memory"
    },
    {
      kind: "segment",
      key: "tpDegree",
      label: "Tensor Parallel",
      options: [
        { label: "1", value: "1" },
        { label: "2", value: "2" },
        { label: "4", value: "4" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "memory") === "memory"
    },
    {
      kind: "segment",
      key: "cpDegree",
      label: "Context Parallel",
      options: [
        { label: "1", value: "1" },
        { label: "2", value: "2" },
        { label: "4", value: "4" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "memory") === "memory"
    },
    {
      kind: "toggle",
      key: "activationCheckpointing",
      label: "Act Checkpointing",
      onLabel: "Full",
      offLabel: "Off",
      visibleWhen: (p: LabParams) => String(p.view ?? "memory") === "memory"
    },
    {
      kind: "segment",
      key: "ppDegree",
      label: "Pipeline Stages",
      options: [
        { label: "1", value: "1" },
        { label: "2", value: "2" },
        { label: "4", value: "4" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "pipeline") === "pipeline"
    },
    {
      kind: "slider",
      key: "microbatchesM",
      label: "Microbatches",
      min: 2,
      max: 16,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "pipeline") === "pipeline"
    },
    {
      kind: "slider",
      key: "interNodeBwGBps",
      label: "Inter-Node BW",
      min: 50,
      max: 400,
      step: 25,
      unit: "GB/s",
      visibleWhen: (p: LabParams) => String(p.view ?? "pipeline") === "pipeline"
    }
  ],

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: 5D Parallelism & FSDP",
      body: "Modern language models are far too large to train on a single GPU, so frontier labs split one training run across thousands of chips working in lockstep. In this lab, you will explore the 5D parallelism toolkit that makes large-scale training possible: sharding model state, taming long-context activations, scheduling pipelines without idle bubbles, and keeping network cables from starving GPU math cores.",
      callout: "Explore tensor, context, data, and pipeline parallelism alongside ZeRO/FSDP optimizer sharding, activation checkpointing, and 1F1B pipeline schedules.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "The HBM Memory Wall",
      title: "Why a 30B Model Crushes One 80 GiB H100",
      body: "Picture laying out every blueprint, spare part, and tool for a jet engine on one small desk: even before work begins, the desk overflows. Modern GPUs hit that exact physical memory wall inside **High-Bandwidth Memory (HBM)** (`80 GiB` on an H100). Training $\\psi = 30\\text{B}$ parameters from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence) with mixed-precision **AdamW** takes `16` bytes per parameter before sharding: `2`B BF16 weights, `2`B BF16 gradients, and `12`B FP32 optimizer state (`4`B master weights, `4`B momentum, `4`B variance).\n\nThat static state adds up to `480 GB` (`447.0 GiB`) before a single activation is stored, giving per-GPU static memory $M_{\\text{static}} = 16\\psi / (N_{\\text{tp}} N_{\\text{pp}})$. On the left (\"HBM Memory Breakdown\"), bars show **Params** (blue), **Grads** (amber), **Optim** (purple), and **Activ** (green) against the red dashed `80 GiB limit`, with a size handle below. Even after splitting the model four ways (`TP=2, PP=2`), HBM hits `118.2 GiB` and flashes red `OOM > 80 GiB`, dominated by `83.8 GiB` **Optim**. Next, we eliminate that duplication across GPUs.",
      callout:
        "Unsharded mixed-precision AdamW stores `16` bytes per parameter, so FP32 optimizer states alone overwhelm an `80 GiB` GPU.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false }
    },
    {
      id: "intro-2",
      kicker: "ZeRO & FSDP Sharding",
      title: "Eliminating Redundancy Across Data-Parallel Ranks",
      body: "Slide 1 showed that FP32 optimizer states alone crash an `80 GiB` GPU. Standard **Data Parallelism (DP)** wastes even more RAM: $N_{\\text{dp}}$ GPUs read different batches, yet every chip holds an identical full copy of every weight, gradient, and optimizer buffer. Why store eight exact copies of the same optimizer table when each GPU only needs its own slice?\n\nEliminating that duplication is the idea behind **Zero Redundancy Optimizer (ZeRO)** and **Fully Sharded Data Parallel (FSDP)**. They slice those arrays evenly across all $N_{\\text{dp}}$ GPUs. To compute a layer when each GPU holds only $1/N_{\\text{dp}}$ of the state, ranks run two fast **collectives**: an **All-Gather** assembles full layer weights right before matrix multiply, and a **Reduce-Scatter** averages gradients so each GPU keeps only its shard.\n\nEach sharding stage slices deeper: **ZeRO-1** shards `12`B optimizer states (`75%` of the bulk), **ZeRO-2** adds `2`B gradients, and **ZeRO-3** shards `2`B weights too, giving $M_{\\text{ZeRO-3}} = 16\\psi / (N_{\\text{dp}} N_{\\text{tp}} N_{\\text{pp}})$. Gut check: at $N_{\\text{dp}} = 1$ sharding saves nothing, while at `DP=8, ZeRO-3` on screen right now, Params, Grads, and Optim drop to `3.5`, `3.5`, and `21.0 GiB`, flipping the badge to green `FITS <= 80 GiB` (`34.4 GiB`). Next, we tackle the one bar ZeRO never shards: long-context activations.",
      callout:
        "ZeRO-3 partitions optimizer states, gradients, and parameters across $N_{\\text{dp}}$ GPUs via All-Gather and Reduce-Scatter collectives.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 2, ppDegree: 1, cpDegree: 1, activationCheckpointing: false }
    },
    {
      id: "intro-3",
      kicker: "5D Parallel Mesh",
      title: "Tensor, Context, and Activation Checkpointing",
      body: "Slide 2 crushed static model-state duplication with ZeRO-3, yet stretching prompts to `8192` tokens exposes a second memory wall. Backpropagation needs each layer's forward **activations**, whose size grows with microbatch $b$, stage layers $L_{\\text{stage}}$, sequence length $s$, and width $h$: $M_{\\text{act}} \\propto (b L_{\\text{stage}} s h) / (N_{\\text{tp}} N_{\\text{cp}}) \\cdot \\alpha_{\\text{ckpt}}$. Because each GPU processes its own batch tokens, ZeRO never shards this green **Activ** bar.\n\nClusters tame activation memory with three orthogonal tools. **Tensor Parallelism (TP)** slices layer matrix multiplies across GPUs inside one fast NVLink server. **Context Parallelism (CP)** splits long sequences across $N_{\\text{cp}}$ ranks and circulates KV blocks via **Ring All-Reduce** traffic (shown in the right footer).\n\nFinally, **Activation Checkpointing** discards intermediate outputs during forward and recomputes them in backward. It trades `+33%` extra FLOPs (`Recomp: +33%`, one extra forward pass of `2ND` on top of `6ND`) for huge HBM relief. With `CP=2` and checkpointing enabled on screen, green **Activ** shrinks to a slim sliver well under `80 GiB`. Next, we inspect how splitting layers across servers introduces pipeline stalls.",
      callout:
        "Activation checkpointing, tensor parallelism, and context parallelism work together to shrink long-context activation memory.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 1, ppDegree: 1, cpDegree: 2, activationCheckpointing: true, seqLen: 8192 }
    },
    {
      id: "intro-4",
      kicker: "Pipeline Bubbles",
      title: "Interleaving Microbatches with 1F1B Schedules",
      body: "Slides 1 through 3 fit every tensor safely inside `80 GiB` HBM, yet fitting in memory is useless if GPUs sit idle waiting on one another. We now switch to the **Pipeline & MFU** view. **Pipeline Parallelism (PP)** places consecutive layer slices on $p = 4$ stages (`S0` through `S3`), like four workers along a conveyor belt. On the left Gantt chart, time flows left to right with blue forward blocks (`F`), orange backward blocks (`B`), white idle gaps, and a microbatch handle below.\n\nWhy do white **pipeline bubbles** appear? Stage `S1` cannot start until `S0` finishes the first forward block, leaving downstream GPUs idle during warmup and upstream GPUs idle during drain. If you send only one big batch, three of the four stages sit idle most of the time!\n\nTo fix that stall, split each batch into $m$ smaller **microbatches** under a **One-Forward-One-Backward (1F1B)** schedule. In steady state, every stage alternates one forward pass and one backward pass, keeping all four GPUs busy while bounding activation memory. The idle bubble fraction is $(p - 1)/(m + p - 1)$. Gut check: at $p = 1$ there is `0%` bubble; at $p = 4$ and $m = 12$ on screen, the red bar drops to `3/15 = 20.0%`. Next, we inspect the final throughput limiter: network speed between servers.",
      callout:
        "Slicing a batch into $m$ microbatches under a 1F1B schedule shrinks idle pipeline bubbles as $(p - 1) / (m + p - 1)$.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, interNodeBwGBps: 200 }
    },
    {
      id: "intro-5",
      kicker: "Throughput & MFU",
      title: "Bandwidth Overhead and Model FLOPs Utilization",
      body: "Slide 4 packed our 4-stage pipeline with `12` microbatches so idle bubble time fell to `20.0%`. Even a full pipeline, however, stalls whenever slow cables between servers delay collective transfers. To measure true cluster efficiency, engineers track **Model FLOPs Utilization (MFU)**: useful forward and backward FLOP/s divided by the GPU's peak theoretical FLOP/s, written $\\mathrm{MFU} = 6 N D_{\\text{step}} / (T_{\\text{step}} N_{\\text{gpu}} F_{\\text{peak}})$.\n\nLook at the right panel (\"Efficiency & Bubble Metrics\"), which stacks red **Pipeline Bubble**, orange **Comm Overhead**, and green **Estimated MFU** above the active interconnect bandwidth readout. Every training step ships gigabytes of All-Gather, Reduce-Scatter, and ring traffic across servers. If wire transfers take longer than layer math, fast tensor cores sit waiting.\n\nCompare the two regimes. On a narrow `50 GB/s` link, wire delays expose `46.4%` communication overhead and drag MFU down to `26.6%`. At `300 GB/s` on screen right now, fast links overlap communication cleanly behind tensor math, cutting overhead to `12.6%` and lifting MFU to `43.3%`. Next, you take the controls to rescue OOM crashes, long-context blowups, pipeline bubbles, and slow links yourself.",
      callout:
        "Fast inter-node fabrics hide collective traffic behind useful tensor math, keeping communication overhead low and sustained MFU high.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, interNodeBwGBps: 300 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Fit a 30B Model Under 80 GiB with ZeRO-3",
      body: "In the **Memory HBM** view, our `30B` decoder needs `16` bytes per parameter before sharding (`447.0 GiB` total across weights, gradients, and FP32 AdamW state). Even with four-way model splitting (`TP=2, PP=2`), every data-parallel GPU holds a full replica of that quarter-model: `14.0 GiB` Params, `14.0 GiB` Grads, `83.8 GiB` Optim, and `6.5 GiB` Activ, totaling `118.2 GiB` and flashing red `OOM > 80 GiB`.\n\nA teammate concludes that fitting this job onto `80 GiB` GPUs without adding more hardware requires shrinking the model below `20B` parameters. Refute that claim: keep the full `30B` model and `DP=4` worker count intact while eliminating duplication across all three static arrays (optimizer states, gradients, and parameters) so total HBM clears `80 GiB`.",
      tryPrompt:
        "Refute the model-shrinking claim: keep the full `30B` model and `DP=4` pool intact while sharding all three static state components so total HBM fits under `80 GiB`.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, seqLen: 4096 },
      visibleControls: ["zeroStage", "modelParamsB", "dpDegree"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the model-shrinking claim by eliminating full-replica memory waste across data-parallel workers. Plain data parallelism forces every GPU to store identical copies of FP32 optimizer states, gradients, and parameters. Full Stage-3 sharding divides all three arrays by $N_{\\text{dp}} = 4$ and gathers layer weights on demand, pulling per-GPU HBM from `118.2 GiB` down to `34.4 GiB`. The engineering tradeoff is communication volume: gathering weights in both forward and backward raises collective traffic from `2 psi` to `3 psi` (`1.5x`), requiring asynchronous layer prefetching to hide latency.",
      takeaway:
        "Full ZeRO-3 / FSDP sharding divides parameters, gradients, and optimizer states across data-parallel ranks to clear the 80 GiB HBM wall.",
      goal: {
        prompt:
          "Fit the full `30B` model cleanly under `80 GiB` by sharding optimizer states, gradients, and parameters across data-parallel ranks.",
        hint: "Which sharding stage partitions all three static arrays (`12`B optimizer states, `2`B gradients, and `2`B BF16 parameters) across all $N_{\\text{dp}}$ ranks?",
        check: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return sim.zeroStage === 3 && res.fitsIn80GiB;
        },
        progressText: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return `Total HBM = ${res.totalMemGiB.toFixed(1)} GiB (Stage ${sim.zeroStage}, ${res.fitsIn80GiB ? "fits" : "OOM"})`;
        }
      },
      formalization: {
        label: "ZeRO-3 Parameter & State Memory",
        formula: "M_{\\text{param}} = \\frac{2 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{tp}} \\cdot N_{\\text{pp}}}, \\quad M_{\\text{opt}} = \\frac{12 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{tp}} \\cdot N_{\\text{pp}}}",
        citations: ["rajbhandari2020zero", "lippe2025uvadlc"]
      },
      microCheck: {
        question:
          "Why does upgrading from ZeRO-0 to ZeRO-1 free three times as much static memory as upgrading from ZeRO-1 all the way to ZeRO-3 under mixed-precision AdamW?",
        options: [
          "Because FP32 optimizer states occupy `12` of the `16` bytes per parameter (`75%`), so ZeRO-1 already shards the largest chunk before ZeRO-2 (`2`B) and ZeRO-3 (`2`B) shard the remaining `25%`.",
          "Because ZeRO-2 and ZeRO-3 divide memory only by $\\sqrt{N_{\\text{dp}}}$ instead of $N_{\\text{dp}}$.",
          "Because ZeRO-3 leaves FP32 master weights replicated on every rank to avoid rounding errors.",
          "Because ZeRO-1 also shards intermediate forward activations across data-parallel ranks."
        ],
        correctIndex: 0,
        hint: "What fraction of the `16` static bytes per parameter is occupied by FP32 optimizer states (`12`B) versus BF16 gradients (`2`B) and BF16 weights (`2`B)?",
        explanation:
          "Under mixed-precision AdamW, FP32 master weights, momentum, and variance total `12` bytes (`75%` of static state). ZeRO-1 shards that `12`-byte bulk immediately, while ZeRO-2 (`2`B grads) and ZeRO-3 (`2`B params) capture the remaining `4` bytes (`25%`)."
      }
    },
    {
      id: "step-2",
      title: "Scale Data Parallelism with ZeRO-2",
      body: "Step 1 used ZeRO-3 across four GPUs; now inspect **ZeRO-2**, which shards optimizer states (`12`B) and gradients (`2`B) while keeping weights (`2`B) replicated locally (`14.0 GiB` Params) to avoid forward weight All-Gathers. Yet right now, only one data-parallel rank (`DP=1`) is active, so purple **Optim** still hits `83.8 GiB` and triggers OOM (`118.2 GiB` total).\n\nA junior engineer concludes that ZeRO-2 cannot rescue this `30B` job and insists only switching to ZeRO-3 can drop total HBM below `50 GiB`. Refute their claim while keeping ZeRO-2 active (and weights replicated at `14.0 GiB` Params) by scaling the rank pool so total HBM drops comfortably below `50 GiB`.",
      tryPrompt:
        "Refute the claim without leaving ZeRO-2: keep weights replicated locally (`14.0 GiB` Params) and bring total HBM below `50 GiB`.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 2, dpDegree: 1, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, seqLen: 4096 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimizer Scaling",
          title: "Dividing State Across More Replicas",
          body: "In Step 1, ZeRO-3 sharded parameters, gradients, and optimizer buffers together. Yet gathering weights on every forward and backward layer adds extra network traffic. **ZeRO-2** avoids forward weight gathers by keeping `2`-byte BF16 weights local while sharding only the `12`-byte optimizer states and `2`-byte gradients.\n\nHere is the key systems rule: sharding saves memory only in proportion to the number of data-parallel ranks $N_{\\text{dp}}$. With $N_{\\text{dp}} = 1$, even ZeRO-2 leaves the `83.8 GiB` purple optimizer bar untouched. Adding data-parallel GPUs turns extra cluster replicas directly into per-GPU HBM relief.",
          callout:
            "Under ZeRO-2, adding data-parallel ranks divides purple optimizer and amber gradient bars by $N_{\\text{dp}}$ while keeping weights local."
        }
      ],
      visibleControls: ["dpDegree", "zeroStage"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the claim and turned cluster scale into per-GPU HBM relief under Stage-2 sharding. Ordinarily, adding data-parallel replicas increases batch throughput without freeing device RAM; under ZeRO-2, each added rank absorbs a $1/N_{\\text{dp}}$ slice of FP32 AdamW state and BF16 gradients, pulling `Optim` from `83.8 GiB` to `21.0 GiB` at four ranks while avoiding forward weight All-Gathers. The statistical tradeoff is global batch size: scaling $N_{\\text{dp}}$ multiplies $B_{\\text{global}}$ unless gradient accumulation steps shrink, eventually hitting the critical batch size ceiling.",
      takeaway:
        "Combining ZeRO-2 with larger data-parallel pools divides optimizer and gradient memory inversely with rank count while keeping weights local.",
      goal: {
        prompt:
          "Drop total HBM below `50 GiB` under Stage 2 or higher sharding by dividing optimizer and gradient states across enough data-parallel ranks.",
        hint: "In $M_{\\text{opt}} = 12\\psi / (N_{\\text{dp}} N_{\\text{mp}})$, why does ZeRO-2 save zero bytes at $N_{\\text{dp}} = 1$, and how many ranks shrink `83.8 GiB` down to `21.0 GiB`?",
        check: (sim: LabL3Sim) => sim.zeroStage >= 2 && sim.dpDegree >= 4,
        progressText: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return `DP = ${sim.dpDegree}, ZeRO-${sim.zeroStage}, Total HBM = ${res.totalMemGiB.toFixed(1)} GiB`;
        }
      },
      formalization: {
        label: "ZeRO-2 Gradient & Optimizer Sharding",
        formula: "M_{\\text{opt}} = \\frac{12 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{mp}}}, \\quad M_{\\text{grad}} = \\frac{2 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{mp}}}",
        citations: ["rajbhandari2020zero"]
      },
      microCheck: {
        question:
          "A team scales a ZeRO-2 training job from `DP=4` to `DP=8` GPUs while holding model size and per-GPU microbatch fixed. What happens to the blue Params bar and purple Optim bar on each GPU?",
        options: [
          "Both the Params bar and the Optim bar shrink in half.",
          "The Optim bar shrinks in half while the Params bar stays unchanged, because ZeRO-2 leaves weights replicated.",
          "The Params bar shrinks in half while the Optim bar stays unchanged.",
          "Neither bar changes because data parallelism never alters per-GPU memory."
        ],
        correctIndex: 1,
        hint: "Which static arrays does Stage 2 partition across $N_{\\text{dp}}$ ranks versus keep fully replicated on every GPU?",
        explanation:
          "ZeRO-2 partitions optimizer states and gradients across $N_{\\text{dp}}$ ranks while leaving full BF16 weights on every GPU. Doubling $N_{\\text{dp}}$ from `4` to `8` therefore halves optimizer and gradient memory while keeping parameter memory constant."
      }
    },
    {
      id: "step-3",
      title: "Tame Activations with Context Parallel & Checkpointing",
      body: "Even with **ZeRO-3** spread across `8` data-parallel GPUs, doubling sequence length to `8192` tokens pushes the green **Activ** bar to `25.9 GiB` and tips total HBM to `81.8 GiB`, triggering a fresh `OOM` alert. Because ZeRO only shards static model states, long-context activations still overwhelm a single GPU.\n\nA teammate insists that since ZeRO-3 already shards weights, gradients, and optimizer buffers across `8` GPUs, no memory-saving lever remains except shortening the context back to `4096` tokens. Refute that claim at full `8192`-token context by combining backward activation recomputation with multi-rank sequence splitting so total HBM fits safely under `80 GiB`.",
      tryPrompt:
        "Refute the context-shortening claim at full `8192` tokens by combining activation recomputation with multi-rank sequence splitting so total HBM clears `80 GiB`.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 1, ppDegree: 1, cpDegree: 1, activationCheckpointing: false, seqLen: 8192 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Long-Context HBM",
          title: "Trading Recomputation and Ring Traffic for Activation Space",
          body: "Steps 1 and 2 crushed parameter, gradient, and optimizer memory with ZeRO sharding, yet long documents expose a completely separate wall: intermediate layer activations. Activation memory scales directly with batch size $b$, layers per stage $L_{\\text{stage}}$, sequence length $s$, and hidden width $h$, so stretching prompts to `8192` or `128k` tokens quickly swamps HBM.\n\nClusters break the activation wall with two honest engineering trade-offs. **Activation Checkpointing** drops intermediate tensors during forward and recomputes them in backward, paying roughly `+33%` extra FLOPs for dramatic HBM savings. **Context Parallelism (CP)** slices the token sequence across ranks, dividing activation storage by $N_{\\text{cp}}$ at the cost of Ring All-Reduce KV exchanges.",
          callout:
            "Checkpointing trades `+33%` recompute FLOPs while Context Parallelism trades ring traffic to slash long-context activation HBM."
        }
      ],
      visibleControls: ["activationCheckpointing", "cpDegree", "tpDegree"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the context-shortening claim and conquered an activation-bound OOM that static ZeRO sharding cannot fix. Discarding intermediate layer outputs and recomputing them during backward collapses the green activation bar for a `+33%` compute fee (`8ND` instead of `6ND`), while splitting the `8192`-token sequence across multiple context-parallel ranks divides the remaining tensor footprint linearly across GPUs at the cost of Ring All-Reduce KV exchanges.",
      takeaway:
        "Activation checkpointing and context parallelism work together to break the long-context activation wall by trading extra compute and ring bandwidth for HBM.",
      goal: {
        prompt:
          "Fit the `8192`-token ZeRO-3 job under `80 GiB` by combining activation recomputation and multi-rank sequence splitting.",
        hint: "In $M_{\\text{act}} \\propto (b L_{\\text{stage}} s h) / (N_{\\text{tp}} N_{\\text{cp}}) \\cdot \\alpha_{\\text{ckpt}}$, which two orthogonal levers cut stored forward activations and split the sequence dimension $s$ across GPUs?",
        check: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return sim.view === "memory" && sim.activationCheckpointing && sim.cpDegree >= 2 && res.fitsIn80GiB;
        },
        progressText: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return `Act=${res.activationGiB.toFixed(1)} GiB, CP=${sim.cpDegree}, Ring=${res.ringAllReduceMB.toFixed(0)} MB`;
        }
      },
      formalization: {
        label: "Activation Memory Scaling",
        formula: "M_{\\text{act}} \\propto \\frac{b \\cdot L_{\\text{stage}} \\cdot s \\cdot h}{N_{\\text{tp}} \\cdot N_{\\text{cp}}} \\cdot \\alpha_{\\text{ckpt}}",
        citations: ["dao2022flashattn", "lippe2025uvadlc"]
      },
      microCheck: {
        question:
          "Why does full activation checkpointing add roughly `+33%` total training FLOPs rather than doubling (`+100%`) training compute?",
        options: [
          "Because a standard step runs `1` forward pass (`2ND`) and `1` backward pass (`4ND`, totaling `6ND`), so re-running one forward pass during backward adds `2ND`, which is `2/6 = 33%`.",
          "Because activation checkpointing skips computing weight gradients on every third layer.",
          "Because recomputing only re-runs attention softmax while skipping all linear projections.",
          "Because full checkpointing halves backward activation-gradient FLOPs from `2ND` to `1ND`."
        ],
        correctIndex: 0,
        hint: "What is the ratio of one recomputed forward pass (`2ND`) to the normal forward-plus-backward total (`6ND`)?",
        explanation:
          "Standard training spends `2ND` FLOPs forward and `4ND` backward (`6ND` total). Recomputing dropped forward activations adds one extra forward pass (`2ND`), increasing total FLOPs from `6ND` to `8ND`, or `+33%`."
      }
    },
    {
      id: "step-4",
      title: "Shrink Pipeline Bubbles with 1F1B Microbatches",
      body: "Now inspect the **Pipeline & MFU** view with `4` pipeline stages (`p = 4`) and only `3` microbatches (`m = 3`). On the left Gantt chart, blue forward blocks and orange backward blocks leave wide white idle bubbles across stages `S0` through `S3`, putting the right red **Pipeline Bubble** bar at `50.0%`.\n\nAn engineer examines that `50.0%` idle time and claims a 4-stage pipeline can never reduce idle bubbles below `30%`, arguing that startup warmup and final drain always lock out `p - 1 = 3` stages out of `4`. Falsify that claim while keeping `p = 4` stages intact by finding a 1F1B batch-slicing regime that compresses the idle bubble to `20%` or below.",
      tryPrompt:
        "Falsify the `30%` bubble floor at `p = 4` stages by finding a 1F1B batch-slicing regime where the red Pipeline Bubble bar drops to `20%` or below.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 3, seqLen: 4096, interNodeBwGBps: 200 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Pipeline Schedules",
          title: "Amortizing Startup and Drain Idle Time",
          body: "Steps 1 through 3 solved the HBM memory wall across static states and long-context activations. Once tensors fit inside `80 GiB`, idle GPU time determines training speed. In **Pipeline Parallelism (PP)**, consecutive model layers live on stages `S0` through `S3`, so downstream GPUs wait during startup until `S0` finishes microbatch 0, and upstream GPUs wait during cooldown at the end.\n\nSending only a few microbatches leaves half the timeline empty white space. Slicing one global batch into many microbatches under a **1F1B** schedule extends the steady middle phase where every stage stays busy simultaneously, shrinking the bubble fraction $(p - 1)/(m + p - 1)$.",
          callout:
            "Increasing microbatch count $m$ amortizes the fixed $p - 1$ warmup and drain stalls across a longer steady 1F1B run."
        }
      ],
      visibleControls: ["view", "microbatchesM", "ppDegree"],
      visibleLayers: ["pipeline"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the `30%` bubble floor by amortizing startup and drain latency across a deeper steady-state schedule. Warmup and cooldown consume a fixed $p - 1 = 3$ empty slots per step regardless of how many microbatches flow through; raising microbatches $m$ to `12` or more expands the denominator $m + p - 1$ so idle bubbles fall from `50.0%` down to `20.0%` (`3/15`). The tradeoff is that growing $m$ at fixed microbatch size inflates global batch size and step latency, so clusters use interleaved virtual stages or split-backward zero-bubble schedules when $m$ is capped.",
      takeaway:
        "Keeping microbatch count $m$ much larger than pipeline stage depth $p$ is essential to amortize warmup and drain bubbles.",
      goal: {
        prompt:
          "Keep `p = 4` stages active and compress the 1F1B pipeline bubble to `20%` or below.",
        hint: "With $p = 4$ stages fixed, how large must microbatch count $m$ be in $(p - 1)/(m + p - 1)$ so that $3 / (m + 3) \\le 0.20$?",
        check: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return sim.view === "pipeline" && sim.microbatchesM >= 12 && res.bubbleFraction <= 0.25;
        },
        progressText: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return `Microbatches = ${sim.microbatchesM}, Bubble = ${(res.bubbleFraction * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "1F1B Pipeline Bubble Fraction",
        formula: "\\text{Bubble} = \\frac{p - 1}{m + p - 1}",
        citations: ["lippe2025uvadlc"]
      },
      microCheck: {
        question:
          "A 4-stage 1F1B pipeline (`p = 4`) runs with `m = 12` microbatches. What fraction of step time is still lost to pipeline warmup and drain bubbles?",
        options: [
          "50% (`0.50`), because half the stages are always idle during 1F1B alternation.",
          "20% (`0.20`), because $(4 - 1) / (12 + 4 - 1) = 3 / 15 = 0.20$.",
          "25% (`0.25`), because $(4 - 1) / 12 = 3 / 12 = 0.25$.",
          "33% (`0.33`), because $4 / 12 = 0.33$."
        ],
        correctIndex: 1,
        hint: "In $(p - 1) / (m + p - 1)$, why does the denominator equal $m + p - 1$ rather than $m$ alone?",
        explanation:
          "Each stage executes $m = 12$ active microbatch intervals plus $p - 1 = 3$ idle warmup and drain slots, totaling $15$ intervals and yielding a bubble fraction of $3 / 15 = 20\\%$."
      }
    },
    {
      id: "step-5",
      title: "Overcome Interconnect Bottlenecks for MFU",
      body: "Stay in the **Pipeline & MFU** view with `12` microbatches keeping the pipeline bubble down at `20.0%`, yet on a slow `50 GB/s` inter-node link, orange **Comm Overhead** climbs to `46.4%` and traps green **Estimated MFU** at `26.6%`.\n\nA budget planner argues that once pipeline bubbles are small (`20%`), investing in faster inter-node networking beyond `50 GB/s` barely improves MFU because GPU tensor cores dominate step time. Test that claim on the live efficiency bars and find an interconnect regime where exposed communication overhead drops below `15%` and sustained MFU climbs past `42%`.",
      tryPrompt:
        "Falsify the '50 GB/s networking is enough' claim by finding an interconnect regime where exposed communication overhead drops below `15%` and sustained MFU rises past `42%`.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, seqLen: 4096, interNodeBwGBps: 50 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Cluster Networking",
          title: "Why Network Speed Bounds Compute Efficiency",
          body: "In Step 4, packing `12` microbatches into the 4-stage pipeline shrank idle schedule bubbles to `20.0%`. Yet one physical hardware bottleneck remains: the network fabric linking separate GPU servers. Every training step ships gigabytes of gradients, sharded parameters, and pipeline activations across nodes.\n\nIf inter-node bandwidth is narrow (around `50 GB/s`), fast tensor cores finish multiplying matrices long before bytes finish crossing the cable, stalling the entire cluster. Upgrading to high-bandwidth fabrics lets communication overlap cleanly behind compute so sustained Model FLOPs Utilization (MFU) climbs toward hardware potential.",
          callout:
            "Fast inter-node bandwidth stops collective wire delays from stalling tensor cores and dragging down MFU."
        }
      ],
      visibleControls: ["interNodeBwGBps", "view"],
      visibleLayers: ["pipeline"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just refuted the budget planner's claim and demonstrated why frontier clusters invest heavily in high-bisection networking alongside raw GPU FLOPs. Because sustained MFU scales roughly as $\\eta_{\\text{kernel}}(1 - f_{\\text{bubble}})/(1 + \\rho_{\\text{comm}})$, exposed collective delays on a `50 GB/s` fabric stall tensor cores nearly half the time (`26.6%` MFU). Raising inter-node bandwidth past `250 GB/s` shortens wire transfers behind layer compute, dropping overhead below `15%` and lifting MFU past `42%`.",
      takeaway:
        "Balanced inter-node network bandwidth is just as essential as low pipeline bubbles for sustaining high MFU at scale.",
      goal: {
        prompt:
          "Find an inter-node bandwidth regime where exposed communication overhead drops below `15%` and sustained MFU climbs past `42%`.",
        hint: "When collective byte transfers take longer than layer matrix-multiply compute, how does higher inter-node link bandwidth change exposed communication overhead and MFU?",
        check: (sim: LabL3Sim) => sim.view === "pipeline" && sim.interNodeBwGBps >= 250,
        progressText: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return `BW = ${sim.interNodeBwGBps} GB/s, Overhead = ${res.commOverheadPct.toFixed(1)}%, MFU = ${(res.estimatedMfu * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Model FLOPs Utilization (MFU)",
        formula: "\\text{MFU} = \\frac{\\text{Achieved FLOPS}}{\\text{Peak Hardware FLOPS}}",
        citations: ["dao2022flashattn", "rajbhandari2020zero"]
      },
      microCheck: {
        question:
          "Why do cluster architects place Tensor Parallelism (TP) strictly inside one 8-GPU NVLink server while placing Data Parallelism (DP) and Pipeline Parallelism (PP) across slower inter-node cables?",
        options: [
          "Because TP requires blocking, latency-sensitive All-Reduce synchronizations twice inside every single transformer layer, whereas PP and DP send far less frequent or easily overlapped traffic.",
          "Because NVLink hardware only supports matrix-sharding collectives and cannot run gradient Reduce-Scatter.",
          "Because Pipeline Parallelism transfers full model weights across nodes on every microbatch, saturating Ethernet evenly.",
          "Because Tensor Parallelism communicates only once per optimizer step after backpropagation finishes."
        ],
        correctIndex: 0,
        hint: "How many times per transformer layer must TP synchronize partial hidden activations on the critical path versus how often PP or DP communicates?",
        explanation:
          "Tensor parallelism triggers blocking All-Reduce collectives twice per layer on the critical path, so spanning TP across slow inter-node cables collapses MFU. Placing TP on `900 GB/s` intra-node NVLink and PP/DP across nodes matches communication intensity to physical fabric speed."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Mixed-Precision Sizing Flaw",
      kicker: "Memory",
      question:
        "A team wants to train a `10B`-parameter dense model with mixed-precision BF16/FP32 AdamW and budgets `40 GB` of static state (`2`B BF16 weights + `2`B BF16 gradients). Why does their estimate undercount static memory by `4x`, and what is the true static footprint?",
      options: [
        "They forgot BF16 weights take `8` bytes each on H100 GPUs, making static state `100 GB`.",
        "They omitted the `12` bytes/param of FP32 optimizer state (`4`B master weights, `4`B momentum, `4`B variance), bringing total static state to `16` bytes/param (`160 GB`).",
        "They omitted `12` bytes/param of KV cache, which is always allocated during pre-training (`160 GB`).",
        "Their `40 GB` estimate is exact because mixed-precision AdamW stores moments in BF16."
      ],
      correctIndex: 1,
      hint: "Which FP32 buffers must mixed-precision AdamW keep per parameter so small gradient updates do not round to zero in BF16?",
      explanation:
        "Mixed-precision AdamW stores `2`B BF16 weights, `2`B BF16 gradients, plus `12`B of FP32 optimizer state (`4`B master copy, `4`B first moment, `4`B second moment), totaling `16` bytes/param (`160 GB` for `10B` parameters), `4x` larger than `40 GB`."
    },
    {
      id: "quiz-2",
      title: "ZeRO-2 to ZeRO-3 Tradeoff",
      kicker: "ZeRO / FSDP",
      question:
        "A `30B` job still hits OOM under ZeRO-2 at fixed data-parallel degree, so the team upgrades to ZeRO-3 (FSDP). What additional memory component becomes sharded, and how does total DP collective traffic change?",
      options: [
        "Intermediate activations become sharded, cutting total DP communication volume in half.",
        "FP32 optimizer states become sharded, adding zero extra collective communication.",
        "Model parameters (`2`B BF16 weights) become sharded, adding an All-Gather before layer compute and raising total DP traffic by `1.5x` (from `2 psi` to `3 psi`).",
        "Gradients become sharded, eliminating the backward Reduce-Scatter completely."
      ],
      correctIndex: 2,
      hint: "What static array remains replicated under ZeRO-2, and how must ZeRO-3 assemble it during both forward and backward passes?",
      explanation:
        "ZeRO-1 shards optimizer states and ZeRO-2 adds gradients at the same `2 psi` traffic as DDP. ZeRO-3 additionally shards `2`B BF16 weights, requiring an extra parameter All-Gather during backward so total traffic rises `1.5x` to `3 psi`."
    },
    {
      id: "quiz-3",
      title: "Scaling Pipeline Depth",
      kicker: "Pipeline Parallelism",
      question:
        "A cluster doubles pipeline depth from `p = 4` to `p = 8` stages to fit a larger model while holding microbatches fixed at `m = 12`. How does the 1F1B bubble fraction $(p - 1)/(m + p - 1)$ respond, and what microbatch count restores a `20%` bubble?",
      options: [
        "The bubble stays at `20%` because 1F1B cancels stage count $p$ from the numerator.",
        "The bubble halves to `10%` because twice as many stages run in parallel.",
        "The bubble jumps from `20%` to `50%`, and `m = 16` restores `20%`.",
        "The bubble jumps from `20.0%` (`3/15`) to `36.8%` (`7/19`), and restoring `20%` requires $m = 4(8 - 1) = 28$ microbatches."
      ],
      correctIndex: 3,
      hint: "What does $(p - 1)/(m + p - 1)$ equal at `(p=8, m=12)`, and what $m$ satisfies $7 / (m + 7) = 0.20$?",
      explanation:
        "Warmup and drain scale as $p - 1$, so doubling $p$ from `4` to `8` raises idle slots from `3` to `7`, lifting bubble fraction from `3/15 = 20.0%` to `7/19 = 36.8%`. Restoring a `20%` bubble demands $m \\ge 4(p - 1) = 28$ microbatches (or interleaved virtual stages)."
    },
    {
      id: "quiz-4",
      title: "5D Collective Mapping",
      kicker: "Collective Communication",
      question:
        "Why does Context Parallelism (CP) use Ring Attention KV exchanges rather than ZeRO's parameter All-Gather to relieve an `8192`-token activation crash?",
      options: [
        "Because ZeRO only shards static model states (`16 psi`), whereas CP partitions the sequence dimension $s$ across ranks and circulates key-value sequence chunks around a ring to divide activation storage by $N_{\\text{cp}}$.",
        "Because Ring Attention removes the need to store FP32 optimizer states in HBM.",
        "Because CP eliminates causal masking so attention runs in $\\mathcal{O}(s)$ FLOPs.",
        "Because ZeRO-3 already shards activations across data-parallel ranks when $s \\ge 8192$."
      ],
      correctIndex: 0,
      hint: "Which memory bars does ZeRO divide by $N_{\\text{dp}}$, and which axis of $M_{\\text{act}} \\propto b L_{\\text{stage}} s h / (N_{\\text{tp}} N_{\\text{cp}})$ does CP partition?",
      explanation:
        "ZeRO shards only static weights, gradients, and optimizer buffers, leaving per-token activations untouched. Context Parallelism splits sequence length $s$ across $N_{\\text{cp}}$ GPUs and circulates KV blocks in a ring (using striped causal balancing) to divide activation HBM by $N_{\\text{cp}}$."
    },
    {
      id: "quiz-5",
      title: "MFU vs HFU Under Checkpointing",
      kicker: "Memory vs Compute",
      question:
        "After enabling full activation checkpointing to stop an `8192`-token OOM, a team notices Hardware FLOPs Utilization (HFU) rises from `45%` to `50%` while wall-clock step time slows down by `25%`. Why did Model FLOPs Utilization (MFU) actually fall?",
      options: [
        "Because activation checkpointing reduces peak GPU BF16 FLOP/s by `25%`.",
        "Because HFU credits the `+33%` recomputed forward FLOPs (`8ND`), whereas MFU divides only the irreducible model FLOPs (`6ND`) by the longer wall-clock step time.",
        "Because MFU ignores backward matrix multiplies whenever checkpointing is enabled.",
        "Because checkpointing shifts activations onto CPU RAM, lowering FLOPs per token to `4ND`."
      ],
      correctIndex: 1,
      hint: "How do the numerators of $\\mathrm{MFU} = 6ND / (T_{\\text{step}} N_{\\text{gpu}} F_{\\text{peak}})$ and $\\mathrm{HFU} = 8ND / (T_{\\text{step}} N_{\\text{gpu}} F_{\\text{peak}})$ differ when $T_{\\text{step}}$ rises by `25%`?",
      explanation:
        "Full activation checkpointing re-runs forward segments (`+2ND`, totaling `8ND`). HFU counts those extra recomputed FLOPs so it can look higher (`8/6 / 1.25 = 1.07x`), whereas MFU measures real training throughput (`6ND / T_step`), which drops whenever recomputation lengthens step time."
    },
    {
      id: "quiz-6",
      title: "Overlap Roofline and Stragglers",
      kicker: "Systems",
      question:
        "A cluster shrinks its pipeline bubble to `15%`, yet sustained Model FLOPs Utilization (MFU) stays trapped near `25%` on `50 GB/s` inter-node links. Which physical bottleneck explains the gap?",
      options: [
        "MFU measures HBM memory occupancy rather than arithmetic throughput, so lower memory use lowers MFU.",
        "Exposed collective transfers exceed layer compute time ($T_{\\text{comm}} > T_{\\text{compute}}$), leaving tensor cores stalled at synchronous network barriers waiting on bytes.",
        "Raising microbatch count $m$ decreases the useful FLOPs per token from `6N` to `2N`.",
        "Narrow inter-node fabrics force FP32 optimizer states to double in byte width."
      ],
      correctIndex: 1,
      hint: "In $T_{\\text{step}} \\approx \\max(T_{\\text{compute}}, T_{\\text{comm}}) + T_{\\text{exposed}}$, what happens to GPU utilization when link bandwidth drops below the critical overlap ratio $\\mathrm{BW}_{\\text{crit}} = V_{\\text{comm}} / T_{\\text{compute}}$?",
      explanation:
        "When collective traffic cannot finish before layer tensor-core math completes, GPUs sit idle waiting on synchronous network barriers. That exposed communication overhead directly inflates step time and depresses MFU even when pipeline bubbles are small."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Mixed-Precision AdamW Byte Accounting (16 Bytes per Parameter)",
      category: "systems",
      markdown:
        "Training in pure BF16 fails on small gradient updates because BF16 carries only `7` mantissa bits (`~0.8%` relative precision), causing small learning-rate steps $\\eta g$ to round to zero against larger weights. Mixed-precision AdamW therefore keeps BF16 weights (`2`B) and BF16 gradients (`2`B) for fast tensor-core math alongside an FP32 master copy (`4`B) and FP32 first/second moments $m, v$ (`4`B + `4`B), totaling `16` bytes per parameter ($16\\psi$) [@rajbhandari2020zero]. Note also the `1024^3` binary GiB vs `1000^3` decimal GB distinction: $30 \\times 10^9 \\times 16\\text{ B} = 480\\text{ GB} \\approx 447.0\\text{ GiB}$.",
      formula: "M_{\\text{static}} = (2_{\\text{param}} + 2_{\\text{grad}} + 4_{\\text{master}} + 4_{m} + 4_{v})\\psi = 16\\psi \\text{ bytes}",
      citations: ["rajbhandari2020zero"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "ZeRO Stages 1, 2, 3 and Collective Volume Parity",
      category: "theory",
      markdown:
        "Rajbhandari et al. (2020) proved that ZeRO-1 and ZeRO-2 achieve massive memory reduction with the exact same total communication volume (`2 psi` bytes per step) as standard DDP All-Reduce, because a Ring All-Reduce is already composed of one Reduce-Scatter (`psi`) plus one All-Gather (`psi`) [@rajbhandari2020zero]. ZeRO-3 (PyTorch FSDP) shards weights too, adding one extra parameter All-Gather (`+psi`) during backpropagation so total communication rises by `1.5x` (`3 psi`), which modern runtimes hide by prefetching layer $l+1$ weights while layer $l$ computes.",
      formula: "V_{\\text{DDP}} = V_{\\text{ZeRO-2}} = 2\\psi, \\quad V_{\\text{ZeRO-3}} = 3\\psi, \\quad M_{\\text{ZeRO-3}} = \\frac{16\\psi}{N_{\\text{dp}}}",
      citations: ["rajbhandari2020zero"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "5D Parallel Mesh Topology and Hardware Hierarchy Mapping",
      category: "architecture",
      markdown:
        "Frontier clusters organize $N_{\\text{world}} = N_{\\text{tp}} \\times N_{\\text{cp}} \\times N_{\\text{dp}} \\times N_{\\text{pp}} \\times N_{\\text{ep}}$ GPUs to match collective traffic to physical interconnect speed [@lippe2025uvadlc]. Tensor Parallelism (TP) and Sequence Parallelism sit innermost over `900 GB/s` intra-node NVLink; Context Parallelism (CP) rings span fast NVLink or high-bisection InfiniBand; Data Parallelism (ZeRO/FSDP) and Pipeline Parallelism (PP) span across nodes; and Expert Parallelism (EP) routes sparse Mixture-of-Experts tokens via All-to-All collectives [@fedus2022switch].",
      formula: "N_{\\text{world}} = N_{\\text{tp}} \\cdot N_{\\text{cp}} \\cdot N_{\\text{dp}} \\cdot N_{\\text{pp}} \\cdot N_{\\text{ep}}",
      citations: ["lippe2025uvadlc", "fedus2022switch"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "GPipe vs 1F1B Activation Memory and Interleaved Pipelines",
      category: "architecture",
      markdown:
        "Both naive GPipe (all forwards, then all backwards) and steady-state 1F1B have the exact same idle bubble fraction $(p - 1)/(m + p - 1)$ [@lippe2025uvadlc]. Why do production trainers prefer 1F1B? GPipe must buffer activations for all $m$ in-flight microbatches simultaneously ($\\mathcal{O}(m)$ memory), whereas 1F1B starts backward passes as soon as the pipeline fills, capping peak in-flight microbatches at $p$ ($\\mathcal{O}(p)$ memory). Interleaved 1F1B (virtual pipeline stages $v > 1$) shrinks the bubble further by a factor of $v$ to $(p - 1)/(v m + p - 1)$ at the cost of $v\\times$ more point-to-point stage transfers.",
      formula: "\\text{Bubble}_{\\text{1F1B}} = \\frac{p - 1}{m + p - 1}, \\quad \\text{Bubble}_{\\text{interleaved}} = \\frac{p - 1}{v m + p - 1}",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "MFU vs HFU and the Distributed Compute-Communication Roofline",
      category: "systems",
      markdown:
        "Model FLOPs Utilization (MFU) counts only the irreducible $6ND$ forward-and-backward FLOPs required by the model, dividing by wall-clock step time and peak GPU FLOP/s (e.g., `989 TFLOP/s` dense BF16 on H100 SXM) [@williams2009roofline]. Hardware FLOPs Utilization (HFU) also includes activation-checkpoint recomputation FLOPs (`8ND`), so HFU can look artificially higher even when real training throughput drops. Sustained MFU obeys $\\mathrm{MFU} \\approx \\eta_{\\text{kernel}} (1 - f_{\\text{bubble}}) / (1 + \\rho_{\\text{comm}})$, making kernel efficiency, small bubbles, and overlapped collectives jointly decisive.",
      formula: "\\mathrm{MFU} = \\frac{6 N D_{\\text{step}}}{T_{\\text{step}} \\cdot N_{\\text{gpu}} \\cdot F_{\\text{peak}}}, \\quad \\mathrm{HFU} = \\frac{8 N D_{\\text{step}}}{T_{\\text{step}} \\cdot N_{\\text{gpu}} \\cdot F_{\\text{peak}}}",
      citations: ["williams2009roofline", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "FSDP Unit Granularity and Communication-Memory Tradeoffs",
      category: "systems",
      markdown:
        "In PyTorch FSDP (ZeRO-3), wrapping each Transformer decoder layer as one sharding unit keeps peak transient parameter memory to just one unsharded layer at a time (`O(psi / L)`) while issuing layer-sized All-Gathers that saturate network bandwidth [@rajbhandari2020zero]. Wrapping finer sub-modules launches too many small latency-bound collectives, whereas wrapping multiple layers together inflates transient HBM spikes. Hybrid Sharded Data Parallel (HSDP) runs ZeRO-3 within each 8-GPU node and plain All-Reduce across nodes to tame inter-node traffic.",
      formula: "M_{\\text{peak}}^{\\text{FSDP}} = \\frac{16\\psi}{N_{\\text{dp}}} + M_{\\text{layer-buffer}} + M_{\\text{act}}",
      citations: ["rajbhandari2020zero"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "ZeRO-2 Gradient Bucketing and Backward Overlap",
      category: "systems",
      markdown:
        "During backpropagation, layer gradients finish in reverse order from layer $L$ down to layer $1$. ZeRO-2 groups finished gradients into fixed-size communication buckets (typically `25` to `100 MB`) and launches asynchronous Reduce-Scatter operations while earlier layers are still computing backward GEMMs [@rajbhandari2020zero]. Because weights stay replicated on every GPU, the forward pass executes with zero DP communication, often giving ZeRO-2 higher MFU than ZeRO-3 whenever weights already fit inside HBM.",
      formula: "M_{\\text{ZeRO-2}} = 2\\psi + \\frac{14\\psi}{N_{\\text{dp}}} + M_{\\text{act}}",
      citations: ["rajbhandari2020zero"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Scaling Data Parallelism vs Global Batch Size Limits",
      category: "theory",
      markdown:
        "Raising $N_{\\text{dp}}$ relieves per-GPU optimizer memory under ZeRO-1/2/3, yet it also multiplies the global batch size $B_{\\text{global}} = N_{\\text{dp}} \\cdot B_{\\text{micro}} \\cdot g_{\\text{accum}}$ unless gradient accumulation steps shrink accordingly. Beyond the **critical batch size** (where gradient signal-to-noise ratio saturates), larger global batches yield diminishing loss reduction per token and waste compute. Teams therefore combine ZeRO with TP, PP, and CP once global batch size reaches its statistical ceiling [@lippe2025uvadlc].",
      formula: "B_{\\text{global}} = N_{\\text{dp}} \\cdot b_{\\text{micro}} \\cdot m_{\\text{accum}} \\cdot s \\le B_{\\text{crit}}",
      citations: ["rajbhandari2020zero", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Selective Activation Checkpointing and FlashAttention Synergy",
      category: "architecture",
      markdown:
        "Standard attention materializes an $\\mathcal{O}(b h_q s^2)$ softmax probability matrix in HBM, which explodes quadratically with sequence length $s$. FlashAttention tiles $Q, K, V$ inside on-chip SRAM and recomputes softmax blocks during backward, eliminating the quadratic HBM matrix completely [@dao2022flashattn]. Pairing FlashAttention with **selective activation checkpointing** (recomputing cheap memory-bound ops like LayerNorm, GeLU/SwiGLU, and dropout while keeping expensive projection outputs) recovers most of full checkpointing's memory savings for under `10%` recompute overhead.",
      formula: "M_{\\text{attn}}^{\\text{standard}} = \\mathcal{O}(b h_q s^2) \\;\\longrightarrow\\; M_{\\text{attn}}^{\\text{Flash}} = \\mathcal{O}(b s d)",
      citations: ["dao2022flashattn"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Ring Attention Load Balancing Under Causal Masking",
      category: "systems",
      markdown:
        "In Context Parallelism (CP), each of the $N_{\\text{cp}}$ GPUs owns a slice of $s / N_{\\text{cp}}$ query tokens and circulates key-value blocks around a ring while computing FlashAttention tiles asynchronously [@dao2022flashattn; @lippe2025uvadlc]. Naive contiguous sequence splitting creates severe load imbalance under a causal mask because rank `0` (earliest tokens) attends only to a tiny triangle while rank $N_{\\text{cp}}-1$ attends to the entire prompt. Zig-zag (striped) token assignment pairs early and late chunks on every rank so every GPU computes identical causal FLOPs.",
      formula: "T_{\\text{ring-step}} = \\max\\!\\left(T_{\\text{FlashAttn}}(s/N_{\\text{cp}}), \\; \\frac{2 \\cdot (s/N_{\\text{cp}}) \\cdot h_{kv} d_k \\cdot 2\\text{B}}{\\mathrm{BW}_{\\text{link}}}\\right)",
      citations: ["dao2022flashattn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Zero-Bubble Pipeline Schedules (Split Backward B_x and B_w)",
      category: "architecture",
      markdown:
        "Standard 1F1B treats each backward pass as one atomic block taking roughly twice the time of a forward pass. Splitting backpropagation into two independent kernels, input-activation gradients $B_x$ (needed immediately by the upstream stage) and weight gradients $B_w$ (which have no upstream dependency), lets schedulers slide $B_w$ blocks directly into the empty warmup and cooldown bubble slots [@lippe2025uvadlc]. Under tight memory budgets, this zero-bubble scheduling cuts pipeline idle time close to `0%` without increasing microbatch count $m$.",
      formula: "\\nabla_x L = (\\nabla_y L) W^\\top \\;(\\text{critical path}), \\quad \\nabla_W L = x^\\top (\\nabla_y L) \\;(\\text{bubble filler})",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Choosing Microbatch Count vs Pipeline Depth and Stage Imbalance",
      category: "systems",
      markdown:
        "Keeping the 1F1B bubble below `20%` requires $m \\ge 4(p - 1)$ microbatches per step (`m >= 12` for `p = 4`). In practice, stage `0` also holds the token embedding table and stage $p - 1$ holds the vocabulary unembedding head and cross-entropy loss, making the first and last stages heavier in both memory and latency than middle decoder stages [@lippe2025uvadlc]. Balanced production pipelines reduce transformer layer counts on the boundary stages so every stage executes in equal wall-clock time.",
      formula: "\\frac{p - 1}{m + p - 1} \\le \\epsilon \\iff m \\ge (p - 1)\\left(\\frac{1 - \\epsilon}{\\epsilon}\\right)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Compute-Communication Overlap and Critical Arithmetic Intensity",
      category: "systems",
      markdown:
        "A collective transfer of $V$ bytes hides completely behind a layer's $F$ FLOPs only when link bandwidth $\\mathrm{BW}$ exceeds the critical overlap ratio $(V / F) \\cdot F_{\\text{ach}}$ [@williams2009roofline]. For Tensor Parallelism All-Reduce across hidden width $h$, compute scales as $\\mathcal{O}(b s h^2)$ while communication scales as $\\mathcal{O}(b s h)$, so wider models hide TP communication more easily. Conversely, small models or slow inter-node fabrics (`50 GB/s`) violate the overlap condition, exposing raw wire latency directly in step time.",
      formula: "T_{\\text{step}} \\approx \\max(T_{\\text{compute}}, T_{\\text{comm}}) + T_{\\text{exposed}}, \\quad \\mathrm{BW}_{\\text{crit}} = \\frac{V_{\\text{comm}}}{T_{\\text{compute}}}",
      citations: ["williams2009roofline", "rajbhandari2020zero"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "InfiniBand Fabrics, NVSwitch Domains, and Straggler Amplification",
      category: "systems",
      markdown:
        "At thousand-GPU scale, synchronous collectives act as global barriers: one slow link, thermal-throttled GPU, or congested switch port stalls every rank in the communicator group [@lippe2025uvadlc]. Modern clusters pair high-bisection `400 Gb/s` to `800 Gb/s` per-GPU InfiniBand/RoCE rail networks with intra-node NVSwitch fabrics (`900 GB/s` bidirectional per H100) and FP8 tensor-core kernels to push sustained large-scale LLM training MFU into the `40%` to `55%` range.",
      formula: "T_{\\text{barrier}} = \\max_{r \\in \\{1 \\dots N_{\\text{world}}\\}} T_{\\text{rank } r} + T_{\\text{collective}}(\\mathrm{BW}_{\\text{inter}})",
      citations: ["lippe2025uvadlc", "williams2009roofline"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftInner = estimatePanelInnerRect(panels.left);
    const sim = state.sim;
    const { trackX, trackW, trackY } = getHandleTrackGeom(leftInner, sim.view);
    const frac =
      sim.view === "memory"
        ? clamp((sim.modelParamsB - 7) / 63, 0, 1)
        : clamp((sim.microbatchesM - 2) / 14, 0, 1);
    return [
      {
        id: "sim-handle",
        x: trackX + frac * trackW,
        y: trackY,
        radius: leftInner.h < 130 ? 6 : 8,
        label:
          sim.view === "memory"
            ? leftInner.h < 130
              ? ""
              : `${sim.modelParamsB}B`
            : `M=${sim.microbatchesM}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL3Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftInner = estimatePanelInnerRect(panels.left);
    const { trackX, trackW } = getHandleTrackGeom(leftInner, sim.view);
    const frac = clamp((pointer.x - trackX) / Math.max(1, trackW), 0, 1);

    if (sim.view === "memory") {
      const nextParamsB = clamp(Math.round(7 + frac * 63), 7, 70);
      sim.modelParamsB = nextParamsB;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("modelParamsB", nextParamsB);
    } else {
      const nextM = clamp(Math.round(2 + frac * 14), 2, 16);
      sim.microbatchesM = nextM;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("microbatchesM", nextM);
    }
  },

  getHud: (sim: LabL3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = evalSim(sim);
    return [
      { label: "Model Size", value: `${sim.modelParamsB}B`, tone: "blue" },
      { label: "ZeRO Stage", value: `Z${sim.zeroStage}`, tone: "purple" },
      { label: "Total HBM", value: `${res.totalMemGiB.toFixed(1)}GiB`, tone: res.fitsIn80GiB ? "green" : "red" },
      { label: "Est. MFU", value: `${(res.estimatedMfu * 100).toFixed(0)}%`, tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL3Sim>) => {
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = evalSim(sim);

    if (sim.view === "memory") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "HBM Memory Breakdown (GiB)",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Memory & Efficiency Metrics",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 280 || left.h < 150;
      const trackGeom = getHandleTrackGeom(left);

      // Left panel: compact 4-row inline bar layout (always shows all 4 bars cleanly)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const headerH = isCompact ? 15 : 22;
      const handleZoneH = isCompact ? 22 : 28;
      const padX = isCompact ? 6 : 12;
      const labelColW = isCompact ? 46 : 68;
      const valColW = isCompact ? 38 : 48;
      const barX = left.x + padX + labelColW + 4;
      const barTrackW = Math.max(40, left.w - padX * 2 - labelColW - valColW - 8);
      const maxMem = 120;

      // Top summary strip
      const summaryY = left.y + (isCompact ? 11 : 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        `${sim.modelParamsB}B | Z${sim.zeroStage} | DP${sim.dpDegree} TP${sim.tpDegree} CP${sim.cpDegree}`,
        left.x + padX,
        summaryY
      );

      // 80 GiB ceiling tag in top header strip (never overlaps bars)
      const ceilingX = barX + (80 / maxMem) * barTrackW;
      ctx.fillStyle = PALETTE.red;
      ctx.font = isCompact ? "bold 8.5px sans-serif" : "bold 9.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText("80 GiB limit", left.x + left.w - padX, summaryY);

      const barsTopY = left.y + headerH + 2;
      const barsAvailH = Math.max(44, left.h - headerH - handleZoneH - 4);
      const rowPitch = Math.min(isCompact ? 26 : 44, barsAvailH / 4);
      const barH = clamp(Math.floor(rowPitch * 0.64), 7, 20);

      const items = [
        { label: "Params", val: res.paramGiB, color: PALETTE.blue },
        { label: "Grads", val: res.gradGiB, color: PALETTE.amber },
        { label: "Optim", val: res.optGiB, color: PALETTE.purple },
        { label: "Activ", val: res.activationGiB, color: PALETTE.green }
      ];

      items.forEach((item, idx) => {
        const rowCenterY = barsTopY + idx * rowPitch + rowPitch * 0.5;
        const barY = Math.round(rowCenterY - barH * 0.5);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "9px sans-serif" : "10.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(item.label, left.x + padX, rowCenterY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(barX, barY, barTrackW, barH);

        const isOverflow = item.val > maxMem;
        const fillW = item.val <= 1e-6 ? 0 : Math.max(2, Math.min(barTrackW, (item.val / maxMem) * barTrackW));
        ctx.fillStyle = item.color;
        ctx.fillRect(barX, barY, fillW, barH);
        if (isOverflow) {
          ctx.fillStyle = PALETTE.red;
          ctx.fillRect(barX + barTrackW - 4, barY, 4, barH);
          if (barTrackW >= 18) {
            ctx.fillStyle = "#ffffff";
            ctx.font = "bold 8px ui-monospace, monospace";
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            ctx.fillText("↑", barX + barTrackW - 6, rowCenterY);
          }
        }

        ctx.fillStyle = isOverflow ? PALETTE.red : PALETTE.sub;
        ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`${item.val.toFixed(1)}G${isOverflow ? " ↑" : ""}`, left.x + left.w - padX, rowCenterY);
      });

      // Dashed 80 GiB ceiling across bar zone only
      const barsBotY = barsTopY + 4 * rowPitch;
      if (ceilingX >= barX && ceilingX <= barX + barTrackW) {
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(ceilingX, barsTopY - 1);
        ctx.lineTo(ceilingX, barsBotY + 1);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Dedicated bottom slider track for handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(trackGeom.trackX, trackGeom.trackY);
      ctx.lineTo(trackGeom.trackX + trackGeom.trackW, trackGeom.trackY);
      ctx.stroke();

      ctx.restore();

      // Right panel: Total HBM + status badge, Comm Overhead, Est MFU, Ring All-Reduce readout
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rPadX = right.w < 260 ? 8 : 14;
      const rX = right.x + rPadX;
      const rW = Math.max(60, right.w - rPadX * 2);
      const rCompact = right.h < 145 || right.w < 260;

      // Top row: Total HBM + Fit pill
      const badgeW = Math.min(rCompact ? 96 : 138, rW * 0.52);
      const badgeH = rCompact ? 18 : 22;
      const topRowY = right.y + (rCompact ? 4 : 8);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(`Total: ${res.totalMemGiB.toFixed(1)} GiB`, rX, topRowY + badgeH * 0.5);

      const badgeX = rX + rW - badgeW;
      ctx.fillStyle = res.fitsIn80GiB ? "rgba(16, 185, 129, 0.14)" : "rgba(239, 68, 68, 0.14)";
      ctx.fillRect(badgeX, topRowY, badgeW, badgeH);
      ctx.strokeStyle = res.fitsIn80GiB ? PALETTE.green : PALETTE.red;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(badgeX, topRowY, badgeW, badgeH);

      ctx.fillStyle = res.fitsIn80GiB ? PALETTE.green : PALETTE.red;
      ctx.font = rCompact ? "bold 8.5px sans-serif" : "bold 10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(res.fitsIn80GiB ? "FITS <= 80 GiB" : "OOM > 80 GiB", badgeX + badgeW * 0.5, topRowY + badgeH * 0.5);

      // Metric bars + Ring All-Reduce readout spaced safely within right.h
      const rightBars = [
        { label: `Comm Overhead: ${res.commOverheadPct.toFixed(1)}%`, frac: clamp(res.commOverheadPct / 100, 0, 1), color: PALETTE.orange },
        { label: `Est. MFU: ${(res.estimatedMfu * 100).toFixed(1)}%`, frac: clamp(res.estimatedMfu, 0, 1), color: PALETTE.green }
      ];

      let footerY: number;
      if (right.h < 95 && rW >= 220) {
        const colGap = 10;
        const colW = (rW - colGap) * 0.5;
        const metricsTop = topRowY + badgeH + 4;
        const mBarH = 6;
        rightBars.forEach((m, idx) => {
          const colX = rX + idx * (colW + colGap);
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "8.5px sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "alphabetic";
          ctx.fillText(m.label, colX, metricsTop + 8);

          const barTop = metricsTop + 11;
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(colX, barTop, colW, mBarH);
          ctx.fillStyle = m.color;
          ctx.fillRect(colX, barTop, colW * m.frac, mBarH);
        });
        footerY = Math.max(metricsTop + 26, right.y + right.h - 4);
      } else {
        const metricsTop = topRowY + badgeH + (rCompact ? 6 : 12);
        const footerH = rCompact ? 16 : 22;
        const availMetricH = Math.max(28, right.y + right.h - metricsTop - footerH - 4);
        const metricPitch = Math.min(rCompact ? 26 : 42, availMetricH / 2);
        const mBarH = rCompact ? 6 : 9;

        rightBars.forEach((m, idx) => {
          const y0 = metricsTop + idx * metricPitch;
          ctx.fillStyle = PALETTE.ink;
          ctx.font = rCompact ? "9px sans-serif" : "10.5px sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "alphabetic";
          ctx.fillText(m.label, rX, y0 + (rCompact ? 8 : 10));

          const barTop = y0 + (rCompact ? 11 : 15);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rX, barTop, rW, mBarH);
          ctx.fillStyle = m.color;
          ctx.fillRect(rX, barTop, rW * m.frac, mBarH);
        });

        footerY = Math.min(right.y + right.h - (rCompact ? 5 : 8), metricsTop + 2 * metricPitch + (rCompact ? 10 : 14));
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = rCompact ? "8.5px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        `Ring All-Reduce (CP): ${res.ringAllReduceMB.toFixed(0)} MB | Recomp: +${res.effectiveFlopOverheadPct}%`,
        rX,
        footerY
      );

      ctx.restore();
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `1F1B Pipeline Schedule (PP=${sim.ppDegree}, M=${sim.microbatchesM})`,
        undefined,
        PALETTE.orange
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Efficiency & Bubble Metrics",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 280 || left.h < 150;
      const trackGeom = getHandleTrackGeom(estimatePanelInnerRect(panels.left), "pipeline");

      // Left panel: Gantt chart clipped inside left, above dedicated handle track
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padX = isCompact ? 6 : 12;
      const headerH = isCompact ? 14 : 20;
      const handleZoneH = trackGeom.sideMounted ? 4 : isCompact ? 34 : 38;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        `Stages S0..S${sim.ppDegree - 1} | M=${sim.microbatchesM} | F (blue) / B (orange)`,
        left.x + padX,
        left.y + (isCompact ? 10 : 14)
      );

      const labelW = 18;
      const plotX = left.x + padX + labelW;
      const plotY = left.y + headerH + 2;
      const rightLimit = trackGeom.sideMounted ? trackGeom.trackX - 16 : left.x + left.w - padX;
      const plotW = Math.max(60, rightLimit - plotX);
      const plotH = Math.max(28, left.h - headerH - handleZoneH - 6);

      const maxSlot = res.scheduleBlocks.reduce((m, b) => Math.max(m, b.endSlot), 1);
      const slotW = plotW / Math.max(maxSlot, 8);
      const stageH = plotH / sim.ppDegree;

      for (let s = 0; s < sim.ppDegree; s++) {
        const sy = plotY + s * stageH;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`S${s}`, plotX - 4, sy + stageH * 0.5);

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(plotX, sy + stageH - 1);
        ctx.lineTo(plotX + plotW, sy + stageH - 1);
        ctx.stroke();
      }

      for (const block of res.scheduleBlocks) {
        const bx = plotX + block.startSlot * slotW;
        const bw = Math.max(2, (block.endSlot - block.startSlot) * slotW - 1);
        const by = plotY + block.stage * stageH + 1.5;
        const bh = Math.max(4, stageH - 4);

        ctx.fillStyle = block.kind === "F" ? PALETTE.blue : PALETTE.orange;
        ctx.fillRect(bx, by, bw, bh);

        if (bw > 13 && bh > 10) {
          ctx.fillStyle = "#ffffff";
          ctx.font = "8px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`${block.kind}${block.microbatch}`, bx + bw * 0.5, by + bh * 0.5);
        }
      }

      // Dedicated bottom slider track for handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(trackGeom.trackX, trackGeom.trackY);
      ctx.lineTo(trackGeom.trackX + trackGeom.trackW, trackGeom.trackY);
      ctx.stroke();

      ctx.restore();

      // Right panel: bubble, comm overhead, MFU bars + Ring All-Reduce readout
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rPadX = right.w < 260 ? 8 : 14;
      const rX = right.x + rPadX;
      const rW = Math.max(60, right.w - rPadX * 2);
      const rCompact = right.h < 145 || right.w < 260;
      const topPad = rCompact ? 4 : 10;
      const footerH = rCompact ? 15 : 22;
      const availH = Math.max(45, right.h - topPad - footerH - 4);
      const rowPitch = Math.min(rCompact ? 24 : 44, availH / 3);
      const barH = clamp(Math.floor(rowPitch * 0.35), 5, 11);

      const pipeBars = [
        { label: `Pipeline Bubble: ${(res.bubbleFraction * 100).toFixed(1)}%`, val: clamp(res.bubbleFraction, 0, 1), color: PALETTE.red },
        { label: `Comm Overhead: ${res.commOverheadPct.toFixed(1)}%`, val: clamp(res.commOverheadPct / 100, 0, 1), color: PALETTE.orange },
        { label: `Estimated MFU: ${(res.estimatedMfu * 100).toFixed(1)}%`, val: clamp(res.estimatedMfu, 0, 1), color: PALETTE.green }
      ];

      pipeBars.forEach((b, idx) => {
        const y0 = right.y + topPad + idx * rowPitch;
        ctx.fillStyle = PALETTE.ink;
        ctx.font = rCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(b.label, rX, y0 + (rCompact ? 8 : 11));

        const barY = y0 + (rCompact ? 11 : 16);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rX, barY, rW, barH);
        ctx.fillStyle = b.color;
        ctx.fillRect(rX, barY, rW * b.val, barH);
      });

      const footerY = Math.min(right.y + right.h - (rCompact ? 4 : 8), right.y + topPad + 3 * rowPitch + (rCompact ? 9 : 14));
      ctx.fillStyle = PALETTE.sub;
      ctx.font = rCompact ? "8.5px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        `BW: ${sim.interNodeBwGBps} GB/s | CP Ring: ${res.ringAllReduceMB.toFixed(0)} MB`,
        rX,
        footerY
      );

      ctx.restore();
    }

    const handles = labL3Distributed5dZeroFsdp.getHandles
      ? labL3Distributed5dZeroFsdp.getHandles(safe, state)
      : [];
    const leftInner = estimatePanelInnerRect(panels.left);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: leftInner
      });
    }
  },

  Inspector: LabL3Inspector
};
