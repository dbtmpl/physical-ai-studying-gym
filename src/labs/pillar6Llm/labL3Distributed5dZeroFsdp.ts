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
      id: "intro-1",
      kicker: "The HBM Memory Wall",
      title: "Why a 30B Model Crushes One 80 GiB H100",
      body: "Imagine laying out every blueprint, spare part, and tool for a jet engine on a single small desk: even before work starts, the desk overflows. Modern GPUs hit that exact physical memory wall inside **High-Bandwidth Memory (HBM)**, the fast on-package memory (here `80 GiB` on an H100) that feeds tensor cores. Training a 30B decoder from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence) with mixed-precision **AdamW** needs `16` bytes per parameter before sharding: `2` bytes of BF16 weights, `2` bytes of BF16 gradients, and `12` bytes of FP32 optimizer state (`4` bytes master weights, `4` bytes momentum, `4` bytes variance).\n\nThat adds up to `480 GB` (`447.0 GiB`) before storing a single activation tensor. On the left panel (\"HBM Memory Breakdown\"), four horizontal bars show per-GPU **Params** (blue), **Grads** (amber), **Optim** (purple), and **Activ** (green) against a vertical red dashed `80 GiB limit`, with a model-size handle below. Even with four-way model splitting (`TP=2, PP=2`), total HBM hits `118.2 GiB` and triggers the red `OOM > 80 GiB` (Out-of-Memory) badge on the right panel. Notice the massive purple **Optim** bar (`83.8 GiB`) dominates the crash; next we see how sharding across data-parallel GPUs eliminates that waste.",
      callout:
        "Unsharded mixed-precision AdamW stores `16` bytes per parameter, so FP32 optimizer states alone overwhelm an `80 GiB` GPU.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false }
    },
    {
      id: "intro-2",
      kicker: "ZeRO & FSDP Sharding",
      title: "Eliminating Redundancy Across Data-Parallel Ranks",
      body: "Slide 1 showed that optimizer states alone crash an `80 GiB` GPU, yet standard **Data Parallelism (DP)** makes matters worse. In plain DP, $N_{\\text{dp}}$ GPUs process different batch slices while each GPU holds an identical full copy of every weight, gradient, and optimizer buffer. **Zero Redundancy Optimizer (ZeRO)** and **Fully Sharded Data Parallel (FSDP)** remove that duplication by partitioning those arrays evenly across all $N_{\\text{dp}}$ GPUs.\n\nHow does a layer compute when each GPU holds only its $1/N_{\\text{dp}}$ slice? GPUs coordinate with two fast **collective communication** steps: an **All-Gather** temporarily assembles a layer's full weights right before matrix multiplication, and a **Reduce-Scatter** averages gradients across GPUs so each rank stores only its own shard. **ZeRO-1** shards the `12` bytes of FP32 optimizer states, **ZeRO-2** adds the `2` bytes of gradients, and **ZeRO-3** shards the `2` bytes of parameters too. Look at the left bars now (`DP=8`, `ZeRO-3`): blue Params, amber Grads, and purple Optim collapse to `3.5`, `3.5`, and `21.0 GiB`, flipping the right badge to green `FITS <= 80 GiB` (`34.4 GiB`). Next, we confront the one memory bar ZeRO never shards: long-context activations.",
      callout:
        "ZeRO-3 partitions optimizer states, gradients, and parameters across $N_{\\text{dp}}$ GPUs via All-Gather and Reduce-Scatter collectives.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 2, ppDegree: 1, cpDegree: 1, activationCheckpointing: false }
    },
    {
      id: "intro-3",
      kicker: "5D Parallel Mesh",
      title: "Tensor, Context, and Activation Checkpointing",
      body: "Slide 2 solved static model-state duplication with ZeRO-3, yet stretching prompt length to `8192` tokens exposes a second memory wall. During backpropagation, each layer needs its intermediate forward outputs, called **activations**, to compute gradients, and ZeRO never shards those per-token tensors. To tame the green **Activ** bar on screen, clusters combine three orthogonal tools.\n\n**Tensor Parallelism (TP)** slices individual layer matrix multiplies across GPUs inside one server over high-speed NVLink wires. **Context Parallelism (CP)** splits long sequences across ranks and circulates key-value blocks in a ring via **Ring All-Reduce** traffic (tracked in the right footer). Finally, **Activation Checkpointing** discards intermediate layer outputs during forward and recomputes them during backward, trading `+33%` extra FLOPs (shown as `Recomp: +33%`) for huge HBM savings. With `CP=2` and full checkpointing enabled on screen, green **Activ** shrinks to a slim sliver and the `8192`-token job fits cleanly under `80 GiB`. Next, we switch to the timeline view to see how splitting layers across GPUs introduces idle stalls.",
      callout:
        "Activation checkpointing, tensor parallelism, and context parallelism work together to shrink long-context activation memory.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 1, ppDegree: 1, cpDegree: 2, activationCheckpointing: true, seqLen: 8192 }
    },
    {
      id: "intro-4",
      kicker: "Pipeline Bubbles",
      title: "Interleaving Microbatches with 1F1B Schedules",
      body: "Slides 1 through 3 kept every tensor safely inside `80 GiB` HBM, yet fitting in memory does not guarantee fast training if GPUs sit idle waiting on each other. We now switch to the **Pipeline & MFU** view. **Pipeline Parallelism (PP)** assigns consecutive slices of model layers to $p = 4$ stages (`S0` through `S3`), like four workers along a factory conveyor belt. On the left Gantt chart, time runs left to right with blue forward blocks (`F`), orange backward blocks (`B`), white empty gaps, and a microbatch handle underneath.\n\nWhy do white **pipeline bubbles** appear? Stage `S1` cannot start until `S0` finishes the first forward block, leaving downstream GPUs idle during startup (warmup) and shutdown (drain). Splitting each training batch into $m$ smaller **microbatches** under a **One-Forward-One-Backward (1F1B)** schedule alternates one forward pass and one backward pass per stage in steady state, keeping all four GPUs busy while bounding activation memory. With $m = 12$ microbatches and $p = 4$ stages, the idle bubble fraction $(p - 1)/(m + p - 1)$ drops to `20.0%` on the right red bar. Next, we examine the final throughput limiter: network speed between servers.",
      callout:
        "Slicing a batch into $m$ microbatches under a 1F1B schedule shrinks idle pipeline bubbles as $(p - 1) / (m + p - 1)$.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, interNodeBwGBps: 200 }
    },
    {
      id: "intro-5",
      kicker: "Throughput & MFU",
      title: "Bandwidth Overhead and Model FLOPs Utilization",
      body: "Slide 4 packed our 4-stage pipeline with `12` microbatches so idle bubble time fell to `20.0%`. Even a full pipeline, however, stalls whenever slow network links between servers delay collective transfers. To judge true cluster efficiency, systems engineers measure **Model FLOPs Utilization (MFU)**, defined as useful forward and backward model FLOP/s divided by the GPU's peak theoretical FLOP/s.\n\nLook at the right panel (\"Efficiency & Bubble Metrics\"), which stacks red **Pipeline Bubble**, orange **Comm Overhead**, and green **Estimated MFU** above the active interconnect bandwidth readout. Every training step ships gigabytes of All-Gather, Reduce-Scatter, and ring traffic across nodes. On a narrow `50 GB/s` fabric, wire delays expose `46.4%` communication overhead and drag MFU down to `26.6%`. At `300 GB/s` on screen right now, fast fabrics overlap communication cleanly with tensor-core math, cutting overhead to `12.6%` and lifting MFU to `43.3%`. Next, you take the controls to rescue OOM crashes, long-context blowups, pipeline bubbles, and slow links yourself.",
      callout:
        "Fast inter-node fabrics hide collective traffic behind useful tensor math, keeping communication overhead low and sustained MFU high.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, interNodeBwGBps: 300 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Fit a 30B Model Under 80 GiB with ZeRO-3",
      body: "In the **Memory HBM** view, our 30B decoder needs `16` bytes per parameter before sharding (`447.0 GiB` total across weights, gradients, and FP32 AdamW state). Even with four-way model splitting (`TP=2, PP=2`), leaving ZeRO turned off forces every data-parallel GPU to hold a full replica of that quarter-model: `14.0 GiB` Params, `14.0 GiB` Grads, `83.8 GiB` Optim, and `6.5 GiB` Activ, totaling `118.2 GiB` and flashing the red `OOM > 80 GiB` warning.\n\nEliminate all static model-state duplication across the four data-parallel ranks so optimizer states, gradients, and parameters are all sharded evenly. Watch the blue, amber, and purple bars shrink together until total HBM drops comfortably under the red dashed `80 GiB` ceiling.",
      tryPrompt:
        "Partition optimizer states, gradients, and model parameters across all data-parallel ranks so the 30B job clears the 80 GiB ceiling without shrinking the model.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, seqLen: 4096 },
      visibleControls: ["zeroStage", "modelParamsB", "dpDegree"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just eliminated full-replica memory waste across data-parallel workers. Plain data parallelism forces every GPU to store identical copies of FP32 optimizer states, gradients, and parameters. Full Stage-3 sharding divides all three arrays by the data-parallel rank count ($N_{\\text{dp}} = 4$) and gathers layer weights on demand, pulling per-GPU HBM from `118.2 GiB` down to `34.4 GiB`.",
      takeaway:
        "Full ZeRO-3 / FSDP sharding divides parameters, gradients, and optimizer states across data-parallel ranks to clear the 80 GiB HBM wall.",
      goal: {
        prompt:
          "Shard optimizer states, gradients, and parameters across data-parallel ranks so total HBM fits safely under 80 GiB.",
        hint: "Advance the ZeRO / FSDP Stage selector to full three-way state sharding (`ZeRO-3`) and watch all three static memory bars shrink.",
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
          "Why does upgrading from ZeRO-1 to ZeRO-3 free far less extra memory than upgrading from ZeRO-0 to ZeRO-1 under mixed-precision AdamW?",
        options: [
          "Because FP32 optimizer states occupy `12` of the `16` bytes per parameter (`75%`), so ZeRO-1 already shards the largest chunk before ZeRO-2 and ZeRO-3 shard the remaining `4` bytes.",
          "Because ZeRO-3 only shards activations while leaving weights replicated.",
          "Because BF16 weights and gradients take zero bytes on H100 GPUs.",
          "Because ZeRO-1 automatically deletes momentum and variance buffers."
        ],
        correctIndex: 0,
        hint: "Compare `12` bytes of FP32 optimizer state against `2` bytes of gradients and `2` bytes of weights.",
        explanation:
          "Under mixed-precision AdamW, FP32 master weights, momentum, and variance total `12` bytes (`75%` of static state). ZeRO-1 shards that `12`-byte bulk immediately, while ZeRO-2 (`2`B grads) and ZeRO-3 (`2`B params) capture the remaining `25%`."
      }
    },
    {
      id: "step-2",
      title: "Scale Data Parallelism with ZeRO-2",
      body: "Step 1 used ZeRO-3 across four GPUs; now test **ZeRO-2**, which shards optimizer states (`12` bytes) and gradients (`2` bytes) while keeping weights (`2` bytes) replicated so forward passes need no weight All-Gathers. Right now, however, only a single data-parallel rank (`DP=1`) is active, so sharding has nobody else to split the load with: the purple **Optim** bar alone hits `83.8 GiB` and triggers OOM (`118.2 GiB` total).\n\nExpand the data-parallel cluster while keeping ZeRO-2 active so optimizer states and gradients divide across enough ranks to drop total HBM well below `50 GiB`. Notice that the blue **Params** bar stays constant at `14.0 GiB` because Stage 2 leaves weights replicated on every rank.",
      tryPrompt:
        "Expand the data-parallel worker pool under ZeRO-2 sharding until optimizer and gradient bars shrink enough to bring total HBM comfortably below `50 GiB`.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 2, dpDegree: 1, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, seqLen: 4096 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimizer Scaling",
          title: "Dividing State Across More Replicas",
          body: "In Step 1, ZeRO-3 sharded parameters, gradients, and optimizer buffers together. Yet gathering weights on every forward and backward layer in ZeRO-3 adds extra network traffic compared with **ZeRO-2**, which keeps the `2`-byte BF16 weights replicated and shards only the `12`-byte optimizer states and `2`-byte gradients.\n\nNotice an important systems rule: sharding only saves memory proportional to the number of data-parallel ranks $N_{\\text{dp}}$. With $N_{\\text{dp}} = 1$, even ZeRO-2 cannot shrink the `83.8 GiB` purple optimizer bar. Adding data-parallel GPUs turns extra cluster replicas directly into per-device HBM relief without paying ZeRO-3 forward weight gathers.",
          callout:
            "Under ZeRO-2, adding data-parallel ranks divides purple optimizer and amber gradient bars by $N_{\\text{dp}}$ while keeping weights local."
        }
      ],
      visibleControls: ["dpDegree", "zeroStage"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation:
        "You just turned cluster scale into per-GPU memory relief under Stage-2 sharding. Ordinarily, adding data-parallel replicas increases batch throughput without freeing device RAM. Under ZeRO-2, each added rank absorbs a $1/N_{\\text{dp}}$ slice of the FP32 AdamW state and BF16 gradients, pulling `Optim` from `83.8 GiB` down to `21.0 GiB` at four ranks while avoiding forward weight All-Gathers.",
      takeaway:
        "Combining ZeRO-2 with larger data-parallel pools divides optimizer and gradient memory inversely with rank count while keeping weights local.",
      goal: {
        prompt:
          "Relieve the optimizer-state crash under ZeRO-2 by expanding the data-parallel pool until total HBM drops below `50 GiB`.",
        hint: "Keep ZeRO-2 enabled and increase Data Parallel so the `83.8 GiB` purple optimizer bar divides across four or more ranks.",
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
          "The Params bar shrinks in half while the Optim bar doubles.",
          "Neither bar changes because data parallelism never alters per-GPU memory."
        ],
        correctIndex: 1,
        hint: "Check which tensor groups Stage 2 shards versus leaves replicated on every rank.",
        explanation:
          "ZeRO-2 partitions optimizer states and gradients across $N_{\\text{dp}}$ ranks but keeps full BF16 weights on every GPU. Doubling $N_{\\text{dp}}$ from `4` to `8` therefore halves optimizer and gradient memory while leaving parameter memory unchanged."
      }
    },
    {
      id: "step-3",
      title: "Tame Activations with Context Parallel & Checkpointing",
      body: "Even with ZeRO-3 spread across `8` data-parallel GPUs, doubling sequence length to `8192` tokens pushes the green **Activ** bar up to `25.9 GiB` and tips total HBM to `81.8 GiB`, triggering a fresh `OOM` alert. Because ZeRO only shards static model states, long-context activations still overwhelm a single device.\n\nBreak this long-context activation ceiling using two complementary levers together: first discard intermediate forward activations and recompute them during backpropagation (watch the `+33%` recompute trade-off appear in the right footer), and also split the sequence across multiple GPUs so ring exchanges divide the remaining activation footprint even further.",
      tryPrompt:
        "Break the 8192-token activation overflow by combining backward activation recomputation with multi-rank sequence splitting so total HBM clears 80 GiB.",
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
        "You just conquered an activation-bound OOM crash that static ZeRO sharding cannot fix. Discarding intermediate layer outputs and recomputing them during backpropagation collapses the green activation bar immediately for a `+33%` compute fee, while splitting the `8192`-token sequence across multiple context-parallel ranks divides the remaining tensor footprint linearly across GPUs via ring KV communication.",
      takeaway:
        "Activation checkpointing and context parallelism work together to break the long-context activation wall by trading extra compute and ring bandwidth for HBM.",
      goal: {
        prompt:
          "Eliminate the 8192-token activation overflow by enabling activation recomputation and multi-rank sequence splitting so total HBM fits under 80 GiB.",
        hint: "Turn on Act Checkpointing to slash the green Activ bar, then raise Context Parallel above `1` to split sequence chunks across ranks.",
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
          "Because checkpointing shrinks sequence length by one third automatically.",
          "Because H100 GPUs run recomputed layers in 4-bit integers."
        ],
        correctIndex: 0,
        hint: "Compare the cost of one extra forward pass (`2ND`) against the normal forward-plus-backward total (`6ND`).",
        explanation:
          "Standard training spends `2ND` FLOPs forward and `4ND` backward (`6ND` total). Recomputing dropped forward activations adds one extra forward pass (`2ND`), increasing total FLOPs from `6ND` to `8ND`, or `+33%`."
      }
    },
    {
      id: "step-4",
      title: "Shrink Pipeline Bubbles with 1F1B Microbatches",
      body: "Now inspect the **Pipeline & MFU** view with `4` pipeline stages (`p = 4`) and only `3` microbatches (`m = 3`). On the left Gantt chart, blue forward blocks and orange backward blocks leave wide white idle bubbles across stages `S0` through `S3`, wasting `50.0%` of the step on the right red **Pipeline Bubble** bar.\n\nRecall that startup warmup and final drain always consume $p - 1 = 3$ empty slots regardless of how many microbatches flow through the conveyor belt. Feed more microbatches into the 1F1B schedule so those fixed warmup and drain stalls shrink down to `25%` or less of total step time.",
      tryPrompt:
        "Saturate the 4-stage 1F1B pipeline with enough microbatch slices to compress the red Pipeline Bubble bar down to `25%` or less.",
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
        "You just amortized pipeline startup and drain latency across a deeper steady-state schedule. Because warmup and cooldown waste a fixed $p - 1 = 3$ slots per step regardless of batch size, raising microbatches $m$ increases the denominator $m + p - 1$ until the steady 1F1B middle region dominates and idle bubbles fall from `50.0%` down to `20.0%`.",
      takeaway:
        "Keeping microbatch count $m$ much larger than pipeline stage depth $p$ is essential to amortize warmup and drain bubbles.",
      goal: {
        prompt:
          "Amortize startup and drain stalls across the 4-stage 1F1B schedule until the red Pipeline Bubble bar drops to `25%` or below.",
        hint: "With $p = 4$ stages, warmup and drain occupy `3` slots; increase Microbatches using the slider or bottom-left handle until $(p - 1)/(m + p - 1) \\le 0.25$.",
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
          "50% (`0.50`), because half the stages are always idle.",
          "20% (`0.20`), because $(4 - 1) / (12 + 4 - 1) = 3 / 15 = 0.20$.",
          "33% (`0.33`), because `4 / 12 = 0.33`.",
          "0% (`0.00`), because 1F1B eliminates startup delay completely."
        ],
        correctIndex: 1,
        hint: "Substitute $p = 4$ and $m = 12$ into $(p - 1) / (m + p - 1)$.",
        explanation:
          "In a 1F1B schedule, warmup and drain add $p - 1 = 3$ idle slots to the $m = 12$ active microbatch intervals, yielding a bubble fraction of $3 / (12 + 3) = 3 / 15 = 20\\%$."
      }
    },
    {
      id: "step-5",
      title: "Overcome Interconnect Bottlenecks for MFU",
      body: "Stay in the **Pipeline & MFU** view with `12` microbatches keeping the pipeline `80%` full, and look closely at the right panel starting on a slow `50 GB/s` inter-node network. Even with a low `20.0%` pipeline bubble, narrow wires expose heavy collective traffic across servers, pushing orange **Comm Overhead** up to `46.4%` and trapping green **Estimated MFU** at just `26.6%`.\n\nUpgrade the inter-node cluster fabric so collective All-Gathers and Reduce-Scatters finish far faster relative to tensor math, cutting exposed communication overhead below `15%` and lifting sustained MFU past `42%`.",
      tryPrompt:
        "Upgrade inter-node cluster bandwidth until exposed collective overhead drops below `15%` and sustained MFU rises past `42%`.",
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
        "You just demonstrated why distributed AI clusters invest heavily in high-bandwidth networking alongside raw GPU FLOPs. Because Model FLOPs Utilization divides useful model math by peak chip speed, every millisecond spent waiting on exposed collective transfers cuts directly into MFU. Faster fabrics shorten wire transfers below layer compute time, dropping overhead from `46.4%` below `15%` and lifting MFU above `42%`.",
      takeaway:
        "Balanced inter-node network bandwidth is just as essential as low pipeline bubbles for sustaining high MFU at scale.",
      goal: {
        prompt:
          "Relieve the inter-node network bottleneck so exposed communication overhead falls below `15%` and sustained MFU climbs past `42%`.",
        hint: "Increase the Inter-Node BW slider from `50 GB/s` toward high-speed InfiniBand/NVLink fabric speeds (`>= 250 GB/s`).",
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
          "Because TP requires frequent, latency-sensitive All-Reduce synchronizations inside every single transformer layer, whereas PP and DP send far less frequent or easily overlapped traffic.",
          "Because NVLink cannot carry gradient tensors for data parallelism.",
          "Because Pipeline Parallelism requires zero communication between stages.",
          "Because Tensor Parallelism doubles HBM capacity per GPU only across Ethernet."
        ],
        correctIndex: 0,
        hint: "Compare how many times per layer TP synchronizes hidden activations versus how often PP or DP communicates.",
        explanation:
          "Tensor parallelism triggers All-Reduce collectives twice per layer on the critical path, so running TP across slow inter-node cables destroys MFU. Placing TP on fast intra-node NVLink and PP/DP across nodes matches communication intensity to fabric speed."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Mixed-Precision Memory Footprint",
      kicker: "Memory",
      question:
        "Before any ZeRO or model sharding, why does standard BF16/FP32 mixed-precision AdamW training consume `16` bytes for every model parameter?",
      options: [
        "Because BF16 weights alone occupy `16` bytes per scalar on H100 GPUs.",
        "Because it stores BF16 weights (`2`B), BF16 gradients (`2`B), FP32 master weights (`4`B), FP32 momentum (`4`B), and FP32 variance (`4`B).",
        "Because intermediate activations always equal exactly `16` bytes per weight regardless of sequence length.",
        "Because 1F1B pipeline schedules duplicate every parameter `16` times."
      ],
      correctIndex: 1,
      hint: "Sum the byte sizes of BF16 weights and gradients plus the three FP32 optimizer arrays.",
      explanation:
        "Mixed-precision AdamW keeps `2`B BF16 weights, `2`B BF16 gradients, `4`B FP32 master weights, `4`B FP32 first moments, and `4`B FP32 second moments, totaling `2 + 2 + 4 + 4 + 4 = 16` bytes per parameter."
    },
    {
      id: "quiz-2",
      title: "ZeRO-3 Sharding Scope",
      kicker: "ZeRO / FSDP",
      question:
        "A 30B job still hits OOM under ZeRO-2 at fixed data-parallel degree, so the team switches to ZeRO-3 (FSDP). What additional memory component becomes sharded, and what collective does it add in the forward pass?",
      options: [
        "Optimizer states become sharded, adding no extra forward communication.",
        "Intermediate activations become sharded, adding a Ring All-Reduce per token.",
        "Model parameters (`2`B BF16 weights) become sharded, requiring an All-Gather before each layer computes.",
        "Pipeline microbatches become sharded, eliminating all warmup bubbles."
      ],
      correctIndex: 2,
      hint: "Recall what Stage 1 (`12`B) and Stage 2 (`2`B) already partition, and what remains for Stage 3.",
      explanation:
        "ZeRO-1 shards optimizer states and ZeRO-2 adds gradients; ZeRO-3 additionally shards model parameters across data-parallel ranks and performs an All-Gather to assemble full weights just before each layer runs."
    },
    {
      id: "quiz-3",
      title: "Pipeline Bubble Fraction",
      kicker: "Pipeline Parallelism",
      question:
        "In a 1F1B pipeline with $p$ sequential stages and $m$ microbatches per global step, which expression gives the fraction of step time lost to idle pipeline bubbles?",
      options: [
        "$m / p$",
        "$p / m$",
        "$(p - 1) / (m - 1)$",
        "$(p - 1) / (m + p - 1)$"
      ],
      correctIndex: 3,
      hint: "Compare the $p - 1$ warmup/drain idle slots against the $m + p - 1$ total slots executed on a stage.",
      explanation:
        "Each pipeline stage runs $m$ active microbatch intervals plus $p - 1$ idle warmup and cooldown slots, producing the exact bubble fraction $(p - 1) / (m + p - 1)$."
    },
    {
      id: "quiz-4",
      title: "Tensor & Context Parallelism",
      kicker: "Collective Communication",
      question:
        "Which collective communication patterns allow Tensor Parallelism (TP) and Context Parallelism (CP) to split activations across cooperating GPUs?",
      options: [
        "All-Reduce / All-Gather across hidden shards for TP, and Ring All-Reduce / Ring Attention KV exchanges across sequence chunks for CP.",
        "One-way point-to-point stage forwarding with zero synchronization inside layers.",
        "Swapping every weight matrix out to CPU host RAM over PCIe on every token.",
        "Writing intermediate attention matrices to disk checkpoints between layers."
      ],
      correctIndex: 0,
      hint: "Think about how split hidden rows/columns and split sequence blocks recombine their partial sums.",
      explanation:
        "Tensor parallelism uses fast intra-node All-Reduce and All-Gather over NVLink to combine partial matrix multiplies, while context parallelism passes key-value sequence chunks around a ring of GPUs."
    },
    {
      id: "quiz-5",
      title: "Activation Checkpointing Tradeoff",
      kicker: "Memory vs Compute",
      question:
        "When an `8192`-token ZeRO-3 run crashes due to a giant green activation bar, how does full activation checkpointing rescue HBM and what price does it pay?",
      options: [
        "It deletes FP32 optimizer variance permanently, paying zero extra FLOPs.",
        "It drops intermediate layer activations during forward and recomputes them during backward, trading roughly `+33%` extra FLOPs for sharp HBM savings.",
        "It freezes all attention weights after step 1, cutting total FLOPs in half.",
        "It compresses activations into 1-bit flags with zero recomputation cost."
      ],
      correctIndex: 1,
      hint: "Consider how backpropagation obtains missing forward activations when only layer boundaries are saved.",
      explanation:
        "Full activation checkpointing stores only block-boundary activations and re-runs forward segments during backpropagation, slashing activation HBM at the cost of one extra forward pass (`+33%` FLOPs)."
    },
    {
      id: "quiz-6",
      title: "Model FLOPs Utilization (MFU)",
      kicker: "Systems",
      question:
        "A cluster shrinks its pipeline bubble to `15%`, yet sustained Model FLOPs Utilization (MFU) remains stuck near `25%` on slow `50 GB/s` inter-node links. What does MFU measure and why is it depressed?",
      options: [
        "MFU measures total HBM reserved by activation checkpoints, which drops on slow links.",
        "MFU measures achieved useful training FLOP/s divided by peak hardware FLOP/s, and exposed network stalls leave tensor cores idle waiting for collective transfers.",
        "MFU measures the ratio of KV heads to query heads during inference.",
        "MFU measures disk checkpoint write speed rather than GPU arithmetic throughput."
      ],
      correctIndex: 1,
      hint: "Compare useful forward-and-backward FLOP/s delivered by the cluster against the GPU's peak theoretical FLOP/s.",
      explanation:
        "MFU is achieved useful model FLOP/s divided by peak hardware FLOP/s. When slow inter-node bandwidth exposes collective communication delays, GPUs stall waiting on the network and MFU falls sharply."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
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
