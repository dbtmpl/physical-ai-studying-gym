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
      body: "A 30B decoder using [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) attention and [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence) scaling breaks one 80 GiB High-Bandwidth Memory (HBM) H100 GPU. Mixed-precision AdamW needs 16 bytes per parameter: 2B BF16 weights, 2B BF16 gradients, and 12B FP32 state (4B master copy, 4B momentum, 4B variance), totaling 480 GB (447.0 GiB) before activations. Here, four-way model splitting still hits 118.2 GiB across Params (blue), Grads (amber), Optim (purple), and Activ (green), crossing the red 80 GiB line. The right panel flags Total HBM and Out-of-Memory (OOM).",
      callout: "Unsharded BF16/FP32 AdamW needs 16 bytes per parameter, forcing multi-GPU sharding.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false }
    },
    {
      id: "intro-2",
      kicker: "ZeRO & FSDP Sharding",
      title: "Eliminating Redundancy Across Data-Parallel Ranks",
      body: "Data Parallelism (DP) runs the same model on different batch slices across $N_{\\text{dp}}$ GPUs, normally duplicating every parameter, gradient, and optimizer tensor. Zero Redundancy Optimizer (ZeRO) and Fully Sharded Data Parallel (FSDP) remove that waste with collective communication: an All-Gather assembles full weights just before a layer computes, and a Reduce-Scatter averages gradients so each GPU keeps only its shard. Stage 1 partitions the 12B FP32 optimizer state, Stage 2 adds 2B gradients, and Stage 3 shards 2B weights too. Notice the blue, amber, and purple bars collapse to 3.5, 3.5, and 21.0 GiB, turning an OOM crash into a 34.4 GiB fit.",
      callout: "ZeRO-3 shards optimizer states, gradients, and parameters across every data-parallel rank.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 2, ppDegree: 1, cpDegree: 1, activationCheckpointing: false }
    },
    {
      id: "intro-3",
      kicker: "5D Parallel Mesh",
      title: "Tensor, Context, and Activation Checkpointing",
      body: "Even under ZeRO-3, stretching sequences to 8192 tokens inflates intermediate layer outputs (activations), which ZeRO never shards. To shrink the green Activ bar, clusters combine Tensor Parallelism (TP), Context Parallelism (CP), and Activation Checkpointing. TP splits matrix multiplies across GPUs inside one server over fast NVLink links, while CP splits long sequence chunks across ranks and exchanges key-value blocks via Ring All-Reduce traffic. Full Activation Checkpointing discards intermediate activations during the forward pass and recomputes them in backward, paying +33% extra FLOPs to slash activation memory.",
      callout: "Tensor parallelism, context parallelism, and activation checkpointing shrink activation HBM.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 1, ppDegree: 1, cpDegree: 2, activationCheckpointing: true, seqLen: 8192 }
    },
    {
      id: "intro-4",
      kicker: "Pipeline Bubbles",
      title: "Interleaving Microbatches with 1F1B Schedules",
      body: "Pipeline Parallelism (PP) splits sequential model layers across $p$ stages, shown on the left Gantt chart as stages S0 through S3 executing forward blocks (blue) and backward blocks (orange). Because stage S1 must wait for S0 to finish microbatch 0, GPUs sit idle in white pipeline bubbles during startup and drain phases. Splitting each batch into $m$ smaller microbatches under a One-Forward-One-Backward (1F1B) schedule keeps stages busy in parallel. With $m = 12$ microbatches and $p = 4$ stages, the bubble fraction $(p - 1) / (m + p - 1)$ shrinks to 20.0% as shown on the right red bar.",
      callout: "Raising microbatch count m compresses idle pipeline gaps relative to stage depth p.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, interNodeBwGBps: 200 }
    },
    {
      id: "intro-5",
      kicker: "Throughput & MFU",
      title: "Bandwidth Overhead and Model FLOPs Utilization",
      body: "Small pipeline bubbles alone do not guarantee fast training if slow inter-node network links stall collective communication across servers. Model FLOPs Utilization (MFU) measures useful forward and backward model math divided by the GPU's peak floating-point operations per second (FLOP/s). On the right panel, compare the orange Communication Overhead bar against the green Estimated MFU bar as interconnect bandwidth rises from 50 GB/s past 250 GB/s. At 50 GB/s, exposed collective traffic creates 46.4% overhead and pulls MFU down to 26.6%; at 300 GB/s, overhead shrinks to 12.6% and MFU climbs to 43.3% as communication hides behind useful tensor math.",
      callout: "High interconnect bandwidth keeps communication overhead low and MFU near hardware peak.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, interNodeBwGBps: 300 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Fit a 30B Model Under 80 GiB with ZeRO-3",
      body: "In the Memory HBM view, our 30B model requires 16 bytes per parameter before sharding: 2B BF16 weights, 2B BF16 gradients, and 12B FP32 AdamW state (480 GB decimal, or 447.0 GiB binary). With ZeRO Stage 0, four-way model splitting (TP=2, PP=2) still leaves 118.2 GiB per GPU (14.0 GiB Params, 14.0 GiB Grads, 83.8 GiB Optim, and 6.5 GiB Activ), crossing the red dashed 80 GiB limit. Because each data-parallel rank duplicates this full shard, single-GPU memory overflows with an OOM badge. Switch ZeRO / FSDP Stage to ZeRO-3 to shard all three tensor groups across four DP ranks and drop total HBM to 34.4 GiB.",
      tryPrompt: "Select ZeRO-3 in the controls to shard model state within the 80 GiB H100 ceiling.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, seqLen: 4096 },
      visibleControls: ["zeroStage", "modelParamsB", "dpDegree"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Standard data parallelism replicates optimizer arrays, gradients, and weights on every worker, wasting capacity as clusters grow. Partitioning all three states with ZeRO-3 via All-Gather and Reduce-Scatter cuts per-device storage by the DP factor, pulling the 30B job comfortably beneath the H100 ceiling.",
      takeaway: "ZeRO-3 / FSDP sharding lets multi-billion-parameter models fit inside 80 GiB accelerators without model-code rewrites.",
      goal: {
        prompt: "Switch ZeRO / FSDP Stage to ZeRO-3 so total HBM fits under 80 GiB.",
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
        question: "Which memory components does ZeRO Stage 3 shard across data-parallel ranks?",
        options: [
          "Only activation checkpoints",
          "Optimizer states, gradients, and model parameters",
          "Only sequence length tokens",
          "Pipeline communication buffers only"
        ],
        correctIndex: 1,
        explanation: "ZeRO-1 shards optimizer states, ZeRO-2 adds gradients, and ZeRO-3 shards all three: optimizer states, gradients, and model parameters."
      }
    },
    {
      id: "step-2",
      title: "Scale Data Parallelism with ZeRO-2",
      body: "Start with the 30B model under ZeRO-2 and a single data-parallel rank (DP=1), where four-way model parallelism ($N_{\\text{mp}} = N_{\\text{tp}} \\cdot N_{\\text{pp}} = 4$) cannot prevent 118.2 GiB total HBM and an OOM failure. Because only one DP rank exists, the purple Optim bar alone hits 83.8 GiB above the red dashed ceiling. Raise Data Parallel from 1 to 4 or 8 so ZeRO-2 splits optimizer states and gradients across more GPUs. At DP=4, Optim drops to 21.0 GiB and Grads to 3.5 GiB (44.9 GiB total), while Params stays 14.0 GiB because Stage 2 leaves weights replicated.",
      tryPrompt: "Raise Data Parallel to 4 or 8 with ZeRO-2 active.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 2, dpDegree: 1, tpDegree: 2, ppDegree: 2, cpDegree: 1, activationCheckpointing: false, seqLen: 4096 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimizer Scaling",
          title: "Dividing State Across More Replicas",
          body: "In Step 1 you saw how ZeRO-3 cuts Params, Grads, and Optim bars together by sharding across DP ranks. Next we isolate Stage 2, which shards only the 12B FP32 optimizer states and 2B BF16 gradients while leaving 2B weights replicated on each GPU. Because ZeRO-2 divides optimizer and gradient bytes by the DP rank count $N_{\\text{dp}}$, scaling up replicas immediately relieves HBM pressure without extra weight-gathering passes during forward compute. Let us test that scaling law starting from a single DP rank, where the purple Optim bar alone breaks 80 GiB.",
          callout: "Watch the purple optimizer bar and amber gradient bar shrink as data parallelism grows."
        }
      ],
      visibleControls: ["dpDegree", "zeroStage"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Adding replicas ordinarily raises throughput without freeing device RAM. Under Stage 2, each extra DP rank absorbs a slice of the FP32 AdamW buffers and BF16 gradients, yielding inverse-proportional relief while avoiding ZeRO-3 weight All-Gathers inside the forward pass.",
      takeaway: "Pairing ZeRO sharding with larger data-parallel clusters turns added GPUs into per-device HBM relief.",
      goal: {
        prompt: "Raise Data Parallel to 4 or higher with ZeRO-2 enabled.",
        check: (sim: LabL3Sim) => sim.zeroStage >= 2 && sim.dpDegree >= 4,
        progressText: (sim: LabL3Sim) => `DP = ${sim.dpDegree}, ZeRO Stage = ${sim.zeroStage}`
      },
      formalization: {
        label: "ZeRO-2 Gradient & Optimizer Sharding",
        formula: "M_{\\text{opt}} = \\frac{12 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{mp}}}, \\quad M_{\\text{grad}} = \\frac{2 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{mp}}}",
        citations: ["rajbhandari2020zero"]
      },
      microCheck: {
        question: "How does doubling the data-parallel degree affect per-GPU optimizer state memory under ZeRO-1 or ZeRO-2?",
        options: [
          "It doubles optimizer memory per GPU",
          "It halves optimizer memory per GPU",
          "It leaves optimizer memory unchanged",
          "It moves all weights into pipeline buffers"
        ],
        correctIndex: 1,
        explanation: "Because ZeRO-1 and ZeRO-2 shard optimizer states evenly across all data-parallel ranks, doubling the rank count cuts per-GPU optimizer memory in half."
      }
    },
    {
      id: "step-3",
      title: "Tame Activations with Context Parallel & Checkpointing",
      body: "Even with ZeRO-3 spread across 8 data-parallel ranks, pushing sequence length to 8192 tokens drives the green Activ bar to 25.9 GiB and tips total HBM to 81.8 GiB, triggering an OOM warning. Enable Act Checkpointing to discard intermediate layer activations during forward and recompute them in backward, cutting Activ to 4.6 GiB at the cost of +33% recompute FLOPs. Notice that +33% overhead readout appears in the right footer as soon as checkpointing turns on. Then raise Context Parallel to 2 or 4 to split sequence chunks across ranks, halving Activ again to 2.3 GiB at CP=2 while Ring All-Reduce jumps from 0 MB to 2210 MB.",
      tryPrompt: "Enable Act Checkpointing and raise Context Parallel to 2 or 4 so memory fits under 80 GiB.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 1, ppDegree: 1, cpDegree: 1, activationCheckpointing: false, seqLen: 8192 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Long-Context HBM",
          title: "Trading Recomputation and Ring Traffic for Activation Space",
          body: "ZeRO sharding solves parameter, gradient, and optimizer memory, yet it leaves intermediate activations completely untouched. On 8192-token sequences, activation tensors grow with batch size $b$, layers per stage $L_{\\text{stage}}$, sequence length $s$, and hidden width $h$. Teams break this ceiling using Tensor Parallelism over NVLink, Context Parallelism splitting sequence chunks across ranks via Ring All-Reduce exchanges, and Activation Checkpointing. The checkpointing factor $\\alpha_{\\text{ckpt}}$ trades roughly 33% extra recomputation FLOPs in backward for sharp memory savings.",
          callout: "Notice how activation checkpointing trades +33% recompute FLOPs for a sharp drop in activation HBM."
        }
      ],
      visibleControls: ["activationCheckpointing", "cpDegree", "tpDegree"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Weight sharding cannot rescue an activation-bound crash on long contexts. Discarding layer intermediates and recalculating them during backpropagation frees huge HBM headroom immediately, while ring-based sequence splitting divides the remaining tensor footprint linearly across cooperating GPUs.",
      takeaway: "Activation checkpointing, tensor parallelism, and context parallelism work together to break the long-context activation ceiling.",
      goal: {
        prompt: "Enable Act Checkpointing and set Context Parallel to 2 or higher so total HBM fits under 80 GiB.",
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
        question: "What fundamental tradeoff does full activation checkpointing introduce during training?",
        options: [
          "It increases HBM memory to eliminate all backward passes",
          "It cuts activation HBM significantly at the cost of roughly 33% extra recomputation FLOPs",
          "It removes the need for gradient synchronization",
          "It halves the total model parameter count"
        ],
        correctIndex: 1,
        explanation: "Full activation checkpointing discards intermediate activations during the forward pass and recomputes them during backpropagation, saving large amounts of HBM for roughly one third extra compute."
      }
    },
    {
      id: "step-4",
      title: "Shrink Pipeline Bubbles with 1F1B Microbatches",
      body: "Switch to the Pipeline & MFU view with 4 pipeline stages ($p = 4$) and only 3 microbatches ($m = 3$). On the left Gantt chart, blue forward blocks and orange backward blocks leave wide white idle bubbles across stages S0 through S3, wasting 50.0% of the step on the right red bar. Each microbatch slice keeps the pipeline fuller between warmup and drain under the 1F1B schedule. Raise Microbatches to 12 or higher so the idle bubble fraction $(p - 1) / (m + p - 1)$ falls from 50.0% to 20.0%, comfortably at or below the 25% target.",
      tryPrompt: "Switch to Pipeline & MFU view and raise Microbatches to 12 or higher.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 3, seqLen: 4096, interNodeBwGBps: 200 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Pipeline Schedules",
          title: "Amortizing Startup and Drain Idle Time",
          body: "Memory fit is only half of distributed scaling; once tensors fit inside 80 GiB, idle compute time decides training speed. In Pipeline Parallelism, layers are chained across stages S0 through S3, so downstream GPUs cannot start until stage S0 finishes the first microbatch. Sending only a few microbatches leaves large white idle gaps during warmup at the start of a step and cooldown at the end. Slicing one global batch into many microbatches keeps all stages overlapping inside the steady 1F1B region, compressing wasted bubble time.",
          callout: "Observe the white idle slots shrink and the red Bubble bar drop as microbatches increase."
        }
      ],
      visibleControls: ["view", "microbatchesM", "ppDegree"],
      visibleLayers: ["pipeline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Warmup and drain latency costs stay fixed at $p - 1$ time slots regardless of batch size. Feeding more microbatches through the 1F1B conveyor belt amortizes those empty slots across $m + p - 1$ total intervals, keeping downstream stages busy rather than stalled.",
      takeaway: "High microbatch counts relative to pipeline depth are essential to keep multi-stage pipelines saturated.",
      goal: {
        prompt: "Raise Microbatches to 12 or higher in Pipeline & MFU view so bubble fraction is 25% or less.",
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
        question: "What is the 1F1B pipeline idle bubble fraction for 4 pipeline stages and 12 microbatches?",
        options: [
          "50% (0.50)",
          "20% (0.20)",
          "33% (0.33)",
          "75% (0.75)"
        ],
        correctIndex: 1,
        explanation: "Substituting $p = 4$ and $m = 12$ gives $(4 - 1) / (12 + 4 - 1) = 3 / 15 = 0.20$, or 20%."
      }
    },
    {
      id: "step-5",
      title: "Overcome Interconnect Bottlenecks for MFU",
      body: "Stay in the Pipeline & MFU view with 12 microbatches and inspect the right panel starting at 50 GB/s inter-node bandwidth. Slow links expose collective traffic across GPUs, driving the orange Communication Overhead bar to 46.4% and holding the green Estimated MFU bar down at 26.6%. Raise Inter-Node BW to 250 GB/s or higher to test faster fabrics: at 250 GB/s overhead drops to 14.8% and MFU rises to 42.3%, and at 300 GB/s overhead falls to 12.6% while MFU reaches 43.3%. Notice how fast NVLink and InfiniBand interconnects stop wire delays from stalling tensor cores.",
      tryPrompt: "Raise Inter-Node BW to 250 GB/s or higher in Pipeline & MFU view.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, cpDegree: 1, activationCheckpointing: false, microbatchesM: 12, seqLen: 4096, interNodeBwGBps: 50 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Cluster Networking",
          title: "Why Network Speed Bounds Compute Efficiency",
          body: "With 12 microbatches keeping the 4-stage pipeline 80% busy, network speed becomes the final constraint on cluster throughput. Every forward and backward step triggers collective traffic such as parameter All-Gathers, gradient Reduce-Scatters, and ring exchanges between servers. If inter-node bandwidth is narrow (around 50 GB/s), tensor cores finish matrix math long before bytes finish crossing the wire. Raising bandwidth toward 250 GB/s or higher compresses communication time relative to compute so GPUs can spend more cycles doing useful FLOPs.",
          callout: "Balanced interconnects keep collective overhead low so sustained MFU approaches hardware peak."
        }
      ],
      visibleControls: ["interNodeBwGBps", "view"],
      visibleLayers: ["pipeline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Achieved throughput equals useful model math divided by theoretical peak FLOP/s, so any exposed wire delay caps cluster productivity. Balanced interconnect fabrics keep collective latency shorter than layer execution time, preventing stalled tensor cores from dragging utilization downward.",
      takeaway: "Balanced compute-to-network bandwidth is just as critical as raw FLOPS for achieving high MFU at scale.",
      goal: {
        prompt: "Raise Inter-Node BW to 250 GB/s or higher in Pipeline & MFU view.",
        check: (sim: LabL3Sim) => sim.view === "pipeline" && sim.interNodeBwGBps >= 250,
        progressText: (sim: LabL3Sim) => {
          const res = evalSim(sim);
          return `BW = ${sim.interNodeBwGBps} GB/s, MFU = ${(res.estimatedMfu * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Model FLOPs Utilization (MFU)",
        formula: "\\text{MFU} = \\frac{\\text{Achieved FLOPS}}{\\text{Peak Hardware FLOPS}}",
        citations: ["dao2022flashattn", "rajbhandari2020zero"]
      },
      microCheck: {
        question: "How does insufficient inter-node network bandwidth degrade large-scale training performance?",
        options: [
          "It increases per-GPU HBM capacity",
          "It stalls collective communications and lowers sustained MFU",
          "It eliminates pipeline bubbles completely",
          "It converts BF16 parameters into INT8 automatically"
        ],
        correctIndex: 1,
        explanation: "Low inter-node bandwidth delays gradient reductions and weight gathers, forcing GPUs to wait on the network and lowering sustained MFU."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Mixed-Precision Memory Footprint",
      kicker: "Memory",
      question: "Why does standard AdamW mixed-precision training require 16 bytes per model parameter before sharding?",
      options: [
        "Weights alone occupy 16 bytes per scalar",
        "It stores BF16 weights (2B), BF16 gradients (2B), FP32 master weights (4B), momentum (4B), and variance (4B)",
        "Activations always occupy exactly 16 bytes per parameter",
        "Pipeline buffers duplicate every weight 16 times"
      ],
      correctIndex: 1,
      hint: "Add up BF16 weights and gradients plus the three FP32 optimizer arrays.",
      explanation: "BF16 weights (2B) + BF16 gradients (2B) + FP32 master copy (4B) + FP32 momentum (4B) + FP32 variance (4B) equals 16 bytes per parameter."
    },
    {
      id: "quiz-2",
      title: "ZeRO-3 Sharding Scope",
      kicker: "ZeRO / FSDP",
      question: "Which tensor groups does ZeRO Stage 3 partition across data-parallel ranks?",
      options: [
        "Optimizer states only",
        "Optimizer states and gradients only",
        "Optimizer states, gradients, and model parameters",
        "Attention key-value caches only"
      ],
      correctIndex: 2,
      hint: "Stage 1 shards optimizer states, Stage 2 adds gradients, and Stage 3 adds one more group.",
      explanation: "ZeRO-3 partitions optimizer states, gradients, and model parameters across all data-parallel ranks, gathering weights on demand."
    },
    {
      id: "quiz-3",
      title: "Pipeline Bubble Fraction",
      kicker: "Pipeline Parallelism",
      question: "What is the 1F1B pipeline idle bubble fraction for $p$ pipeline stages and $m$ microbatches?",
      options: [
        "m / p",
        "p / m",
        "(p - 1) / (m - 1)",
        "(p - 1) / (m + p - 1)"
      ],
      correctIndex: 3,
      hint: "Compare the p - 1 warmup/drain slots against the m + p - 1 total slots on a stage.",
      explanation: "In a steady 1F1B schedule, each stage executes $m$ forward-backward pairs plus $p - 1$ idle bubble slots, giving $(p - 1) / (m + p - 1)$."
    },
    {
      id: "quiz-4",
      title: "Tensor & Context Parallelism",
      kicker: "Collective Communication",
      question: "Which collective communication pattern do tensor parallelism and context parallelism rely on to synchronize split activations?",
      options: [
        "All-Reduce / Ring All-Gather collectives",
        "Single-direction point-to-point stage forwarding only",
        "Host-to-device PCIe page swapping",
        "Offline checkpoint serialization to disk"
      ],
      correctIndex: 0,
      hint: "Think about how split hidden dimensions or sequence chunks merge across ranks.",
      explanation: "Tensor parallelism uses All-Reduce and All-Gather over NVLink to merge split projections, while context parallelism exchanges key-value chunks in a ring."
    },
    {
      id: "quiz-5",
      title: "Activation Checkpointing Tradeoff",
      kicker: "Memory vs Compute",
      question: "How does activation checkpointing help long-context training fit into GPU memory?",
      options: [
        "By deleting the optimizer variance state permanently",
        "By dropping intermediate activations in forward and recomputing them during backward",
        "By freezing all attention layers after step 1",
        "By compressing weights into 1-bit integers"
      ],
      correctIndex: 1,
      hint: "Consider why extra FLOPs appear in the backward pass when activations are not stored.",
      explanation: "Activation checkpointing saves only boundary activations and recomputes intermediate layer activations during backpropagation, trading extra compute for much lower HBM usage."
    },
    {
      id: "quiz-6",
      title: "Model FLOPs Utilization (MFU)",
      kicker: "Systems",
      question: "What does Model FLOPs Utilization (MFU) measure during distributed training?",
      options: [
        "Total gigabytes of HBM reserved by activation checkpoints",
        "The ratio of achieved useful training FLOPS to theoretical peak hardware FLOPS",
        "The fraction of time GPUs spend waiting on disk checkpoints",
        "The compression ratio of grouped-query attention"
      ],
      correctIndex: 1,
      hint: "Compare actual sustained model compute throughput against the accelerator peak spec.",
      explanation: "MFU measures the fraction of peak theoretical hardware FLOPS actually delivered to useful forward and backward model math."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
      category: "theory",
      markdown: "Rajbhandari et al. (2020) introduced ZeRO, eliminating memory redundancies in data-parallel training by partitioning optimizer states (Stage 1), gradients (Stage 2), and model parameters (Stage 3) across data-parallel ranks while keeping communication volume comparable to standard all-reduce.",
      formula: "M_{\\text{total}} = \\frac{12 \\psi}{N_{\\text{dp}}} + \\frac{2 \\psi}{N_{\\text{dp}}} + \\frac{2 \\psi}{N_{\\text{dp}}} + M_{\\text{act}}",
      citations: ["rajbhandari2020zero"]
    },
    {
      id: "dd-2",
      title: "FlashAttention & Activation Memory Reduction",
      category: "architecture",
      markdown: "Dao et al. (2022) showed that tiling attention inside on-chip SRAM and recomputing softmax statistics during backpropagation eliminates the quadratic HBM attention matrix, pairing naturally with activation checkpointing and context parallelism.",
      formula: "S = \\frac{Q K^T}{\\sqrt{d}}, \\quad O = \\text{Softmax}(S) V",
      citations: ["dao2022flashattn"]
    },
    {
      id: "dd-3",
      title: "5D Parallelism & 1F1B Cluster Orchestration",
      category: "systems",
      markdown: "Lippe et al. (2025) detail how modern clusters nest Tensor, Context/Sequence, Data (FSDP), Pipeline, and Expert parallelism across NVLink domains and InfiniBand fabrics to balance HBM capacity against communication overhead and pipeline bubbles.",
      formula: "N_{\\text{world}} = N_{\\text{tp}} \\times N_{\\text{cp}} \\times N_{\\text{dp}} \\times N_{\\text{pp}} \\times N_{\\text{ep}}",
      citations: ["lippe2025uvadlc"]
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
