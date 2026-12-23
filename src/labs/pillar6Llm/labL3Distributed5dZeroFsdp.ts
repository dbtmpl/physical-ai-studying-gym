import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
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
  microbatchesM: 8,
  seqLen: 4096,
  interNodeBwGBps: 200
};

function toSimParams(params: LabParams): LabL3Sim {
  const viewRaw = String(params.view ?? "memory");
  const view: "memory" | "pipeline" = viewRaw === "pipeline" ? "pipeline" : "memory";
  const modelParamsB = clamp(Number(params.modelParamsB ?? 13), 7, 70);
  const zeroStageRaw = Number(params.zeroStage ?? 0);
  const zeroStage = (zeroStageRaw === 1 || zeroStageRaw === 2 || zeroStageRaw === 3 ? zeroStageRaw : 0) as 0 | 1 | 2 | 3;
  const dpRaw = Number(params.dpDegree ?? 4);
  const dpDegree = (dpRaw === 1 || dpRaw === 2 || dpRaw === 8 ? dpRaw : 4) as 1 | 2 | 4 | 8;
  const tpRaw = Number(params.tpDegree ?? 2);
  const tpDegree = (tpRaw === 1 || tpRaw === 4 ? tpRaw : 2) as 1 | 2 | 4;
  const ppRaw = Number(params.ppDegree ?? 2);
  const ppDegree = (ppRaw === 1 || ppRaw === 4 ? ppRaw : 2) as 1 | 2 | 4;
  const microbatchesM = clamp(Math.round(Number(params.microbatchesM ?? 8)), 2, 16);
  const seqLen = clamp(Math.round(Number(params.seqLen ?? 4096)), 1024, 8192);
  const interNodeBwGBps = clamp(Math.round(Number(params.interNodeBwGBps ?? 200)), 50, 400);

  const lastParamsKey = `${view}|${modelParamsB}|${zeroStage}|${dpDegree}|${tpDegree}|${ppDegree}|${microbatchesM}|${seqLen}|${interNodeBwGBps}`;
  return {
    view,
    modelParamsB,
    zeroStage,
    dpDegree,
    tpDegree,
    ppDegree,
    microbatchesM,
    seqLen,
    interNodeBwGBps,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabL3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Model Params: ${p.modelParamsB}B`),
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
                onClick: () => setParam("zeroStage", s),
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
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Data Parallel Degree: DP=${p.dpDegree}`),
        React.createElement(
          "div",
          { style: { display: "flex", gap: "4px" } },
          [1, 2, 4, 8].map((d) =>
            React.createElement(
              "button",
              {
                key: d,
                onClick: () => setParam("dpDegree", d),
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
                onClick: () => setParam("ppDegree", pp),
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
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Microbatches M: ${p.microbatchesM}`),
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
  subtitle: "Explore tensor, sequence, data, pipeline parallelism, ZeRO/FSDP optimizer sharding, and 1F1B pipeline bubble schedules.",
  tags: ["LLMs & FMs", "ML Architecture", "Foundational"],
  previewKind: "parallel-mesh",
  controlsSummary: "Toggle memory and pipeline views, tune model parameter scale, ZeRO stage, DP/TP/PP degrees, microbatches, and interconnect bandwidth.",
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
      description: "30B parameter model with standard DDP and ZeRO-0 on 80GB H100s, triggering an out-of-memory error.",
      params: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2, microbatchesM: 8, seqLen: 4096, interNodeBwGBps: 200 }
    },
    {
      id: "zero3-fsdp",
      label: "ZeRO-3 FSDP Fit",
      description: "Sharding optimizer states, gradients, and model parameters across DP ranks to fit comfortably in 80GB HBM.",
      params: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 2, ppDegree: 1, microbatchesM: 8, seqLen: 4096, interNodeBwGBps: 200 }
    },
    {
      id: "pp-high-bubble",
      label: "PP High Bubble",
      description: "Pipeline parallelism with few microbatches showing a large idle bubble fraction and reduced MFU.",
      params: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 3, seqLen: 4096, interNodeBwGBps: 100 }
    },
    {
      id: "pp-1f1b-balanced",
      label: "1F1B Balanced Schedule",
      description: "Optimized 1F1B microbatch pipelining that shrinks pipeline bubbles and maximizes model floating-point utilization.",
      params: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 12, seqLen: 4096, interNodeBwGBps: 300 }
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
      label: "Data Parallel DP",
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
      key: "ppDegree",
      label: "Pipeline PP",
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
      label: "Microbatches M",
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
      visibleWhen: (p: LabParams) => String(p.view ?? "pipeline") === "pipeline"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Mixed Precision Memory",
      title: "The 16-Bytes-per-Parameter AdamW Breakdown",
      body: "Standard FP16 training with FP32 master weights and AdamW optimizer states demands 16 bytes per parameter: 2 bytes for weights, 2 bytes for gradients, 4 bytes for FP32 master weights, 4 bytes for momentum, and 4 bytes for variance. A 30B model requires over 480 GB of HBM just for parameters and optimizer state, exceeding single-GPU limits.",
      callout: "Unsharded AdamW mixed-precision training requires 16 bytes per parameter.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2 }
    },
    {
      id: "intro-2",
      kicker: "ZeRO & FSDP Sharding",
      title: "Eliminating Redundancy across Data Parallel Ranks",
      body: "Zero Redundancy Optimizer (ZeRO) and Fully Sharded Data Parallel (FSDP) eliminate memory duplication across data-parallel GPUs. ZeRO-1 shards optimizer states across $N_d$ ranks (4x reduction), ZeRO-2 adds gradient sharding, and ZeRO-3 shards model parameters as well, enabling multi-hundred-billion parameter models to fit on standard clusters.",
      callout: "ZeRO-3 shards optimizer states, gradients, and model parameters across all DP ranks.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 3, dpDegree: 8, tpDegree: 2, ppDegree: 1 }
    },
    {
      id: "intro-3",
      kicker: "Multi-Dimensional Meshes",
      title: "Combining Tensor, Sequence, and Pipeline Parallelism",
      body: "Scaling beyond single nodes requires 5D parallelism: Tensor Parallelism (TP) splits individual matrix multiplications across NVLink, Sequence Parallelism (SP) splits activations along sequence dimensions, Data Parallelism (DP/FSDP) scales batch throughput, and Pipeline Parallelism (PP) partitions layers across network boundaries.",
      callout: "5D parallelism orchestrates TP, SP, DP, PP, and EP across hierarchical network fabrics.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 8 }
    },
    {
      id: "intro-4",
      kicker: "Pipeline Bubbles",
      title: "Managing Idle Time with 1F1B Schedules",
      body: "In naive pipeline parallelism, GPUs sit idle waiting for activations and gradients, creating large pipeline bubbles. The 1F1B (One Forward, One Backward) schedule interleaves forward and backward passes of different microbatches, reducing the bubble fraction to $(p-1)/(m+p-1)$ where $p$ is pipeline depth and $m$ is microbatches.",
      callout: "The 1F1B schedule minimizes pipeline idle bubbles by interleaving forward and backward passes.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 12 }
    },
    {
      id: "intro-5",
      kicker: "Throughput & MFU",
      title: "Bandwidth Overhead and Model Flop Utilization",
      body: "Communication overhead from ring-allreduces in TP and ZeRO parameter gathering can saturate inter-node InfiniBand links. Balancing microbatch count, interconnect bandwidth, and tensor parallel degree is crucial to maximizing Model Flop Utilization (MFU) toward hardware theoretical peaks.",
      callout: "High interconnect bandwidth and optimized microbatch counts maximize MFU.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 12, interNodeBwGBps: 300 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Fitting Large Models with ZeRO-3 HBM Sharding",
      body: "In the memory view, a 30B model with standard ZeRO-0 parallelism requires over 110 GiB of HBM per GPU, exceeding the 80 GiB H100 ceiling and triggering an out-of-memory error (`fitsIn80GiB: false`). Switch the ZeRO stage to `3` (FSDP) to shard parameters across data-parallel ranks so total memory drops below 80 GiB.",
      tryPrompt: "Switch ZeRO stage to 3 to shard model weights and fit within the 80 GiB HBM ceiling.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 0, dpDegree: 4, tpDegree: 2, ppDegree: 2 },
      visibleControls: ["zeroStage", "modelParamsB", "dpDegree"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation: "ZeRO-3 partitions optimizer states, gradients, and model weights across $N_{\\text{dp}}$ ranks, dividing parameter HBM footprint linearly.",
      takeaway: "ZeRO-3 / FSDP sharding is mandatory for fitting models with tens of billions of parameters onto standard accelerators.",
      goal: {
        prompt: "Switch ZeRO stage to 3 so model memory fits within 80 GiB.",
        check: (sim: LabL3Sim) => {
          const res = computeDistributed5dParallelism({
            modelParamsB: sim.modelParamsB,
            zeroStage: sim.zeroStage,
            dpDegree: sim.dpDegree,
            tpDegree: sim.tpDegree,
            ppDegree: sim.ppDegree,
            seqLen: sim.seqLen
          });
          return sim.zeroStage === 3 && res.fitsIn80GiB;
        },
        progressText: (sim: LabL3Sim) => {
          const res = computeDistributed5dParallelism({
            modelParamsB: sim.modelParamsB,
            zeroStage: sim.zeroStage,
            dpDegree: sim.dpDegree,
            tpDegree: sim.tpDegree,
            ppDegree: sim.ppDegree,
            seqLen: sim.seqLen
          });
          return `Total Mem = ${res.totalMemGiB.toFixed(1)} GiB (fits: ${res.fitsIn80GiB})`;
        }
      },
      formalization: {
        label: "ZeRO-3 Parameter Memory",
        formula: "M_{\\text{param}} = \\frac{2 \\psi}{N_{\\text{dp}} \\cdot N_{\\text{tp}} \\cdot N_{\\text{pp}}}",
        citations: ["rajbhandari2020zero", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What components of model memory does ZeRO Stage 3 partition across data-parallel ranks?",
        options: [
          "Only activation checkpoints",
          "Optimizer states, gradients, and model parameters",
          "Only sequence length dimensions",
          "Pipeline communication buffers"
        ],
        correctIndex: 1,
        explanation: "ZeRO-3 shards optimizer states (partition 1), gradients (partition 2), and model parameters (partition 3) across all DP ranks."
      }
    },
    {
      id: "step-2",
      title: "Scaling Data Parallel Degree with ZeRO-2",
      body: "With a 30B model and ZeRO-2 enabled, raise the Data Parallel degree (`dpDegree`) from `1` to `4` or `8`. Observe how optimizer and gradient memory shrink proportionally with the number of data parallel ranks, bringing total per-GPU HBM well below the 80 GiB limit.",
      tryPrompt: "Raise Data Parallel degree (dpDegree) to 4 or 8 with ZeRO-2 enabled.",
      presetPatch: { view: "memory", modelParamsB: 30, zeroStage: 2, dpDegree: 1, tpDegree: 2, ppDegree: 2 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimizer Sharding",
          title: "Scaling Data Parallel Ranks",
          body: "Increasing DP degree distributes gradient and optimizer memory across more accelerators without increasing tensor parallel communication overhead.",
          callout: "Watch optimizer and gradient HBM bars shrink as DP degree increases."
        }
      ],
      visibleControls: ["dpDegree", "zeroStage"],
      visibleLayers: ["memory"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Dividing optimizer states across $N_{\\text{dp}}$ GPUs reduces per-device optimizer HBM storage by a factor of $N_{\\text{dp}}$.",
      takeaway: "Scaling DP degree with ZeRO sharding reduces memory bottlenecks for large batch training.",
      goal: {
        prompt: "Raise dpDegree to 4 or higher with ZeRO-2 enabled.",
        check: (sim: LabL3Sim) => sim.zeroStage >= 2 && sim.dpDegree >= 4,
        progressText: (sim: LabL3Sim) => `dpDegree = ${sim.dpDegree}, zeroStage = ${sim.zeroStage}`
      },
      formalization: {
        label: "ZeRO-2 Gradient & Optimizer Sharding",
        formula: "M_{\\text{opt}} = \\frac{12 \\psi}{N_{\\text{dp}}}, \\quad M_{\\text{grad}} = \\frac{2 \\psi}{N_{\\text{dp}}}",
        citations: ["rajbhandari2020zero"]
      },
      microCheck: {
        question: "How does increasing the data parallel degree $N_{\\text{dp}}$ affect optimizer state memory under ZeRO-1 or ZeRO-2?",
        options: [
          "It multiplies optimizer memory by $N_{\\text{dp}}$",
          "It divides optimizer memory by $N_{\\text{dp}}$",
          "It leaves optimizer memory completely unchanged",
          "It shifts optimizer memory to CPU host memory"
        ],
        correctIndex: 1,
        explanation: "ZeRO-1 and ZeRO-2 partition optimizer states and gradients evenly across all $N_{\\text{dp}}$ data-parallel ranks."
      }
    },
    {
      id: "step-3",
      title: "Shrinking Pipeline Bubbles with 1F1B Microbatches",
      body: "Switch to the Pipeline view (`view: 'pipeline'`) with `ppDegree: 4`. Notice the Gantt chart showing forward (`F`) and backward (`B`) microbatch execution across pipeline stages $S_0$ through $S_3$. With only 3 microbatches (`microbatchesM: 3`), the pipeline bubble fraction is huge (>0.50). Raise `microbatchesM` to `12` or higher to shrink the idle bubble fraction below 0.25.",
      tryPrompt: "Raise microbatchesM to 12 or higher in Pipeline view to reduce pipeline bubbles.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Pipeline Schedules",
          title: "The 1F1B Microbatch Advantage",
          body: "Increasing microbatch count $m$ amortizes startup and drain phases, shrinking the pipeline idle fraction toward zero.",
          callout: "Observe the bubble fraction drop as microbatchesM increases."
        }
      ],
      visibleControls: ["microbatchesM", "ppDegree"],
      visibleLayers: ["pipeline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "The 1F1B bubble fraction is given by $(p-1)/(m+p-1)$. Increasing $m$ relative to pipeline depth $p$ minimizes idle time.",
      takeaway: "Large microbatch counts are essential in pipeline parallelism to maintain high hardware utilization.",
      goal: {
        prompt: "Raise microbatchesM to 12 or higher so bubbleFraction <= 0.25.",
        check: (sim: LabL3Sim) => {
          const res = computeDistributed5dParallelism({
            modelParamsB: sim.modelParamsB,
            zeroStage: sim.zeroStage,
            dpDegree: sim.dpDegree,
            tpDegree: sim.tpDegree,
            ppDegree: sim.ppDegree,
            microbatchesM: sim.microbatchesM,
            seqLen: sim.seqLen,
            interNodeBwGBps: sim.interNodeBwGBps
          });
          return sim.view === "pipeline" && sim.microbatchesM >= 12 && res.bubbleFraction <= 0.25;
        },
        progressText: (sim: LabL3Sim) => {
          const res = computeDistributed5dParallelism({
            modelParamsB: sim.modelParamsB,
            zeroStage: sim.zeroStage,
            dpDegree: sim.dpDegree,
            tpDegree: sim.tpDegree,
            ppDegree: sim.ppDegree,
            microbatchesM: sim.microbatchesM,
            seqLen: sim.seqLen,
            interNodeBwGBps: sim.interNodeBwGBps
          });
          return `microbatchesM = ${sim.microbatchesM}, bubble = ${(res.bubbleFraction * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Pipeline Bubble Fraction",
        formula: "\\text{Bubble} = \\frac{p - 1}{m + p - 1}",
        citations: ["lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the pipeline idle bubble fraction for 4 pipeline stages ($p=4$) and 12 microbatches ($m=12$)?",
        options: [
          "0.50 (50%)",
          "0.20 (20%)",
          "0.33 (33%)",
          "0.75 (75%)"
        ],
        correctIndex: 1,
        explanation: "Evaluating $(4 - 1)/(12 + 4 - 1) = 3 / 15 = 0.20$ (20%)."
      }
    },
    {
      id: "step-4",
      title: "Optimizing Interconnect Bandwidth for MFU",
      body: "In the right panel of the pipeline view, observe the estimated Model Flop Utilization (`estimatedMfu`) and communication overhead percentage (`commOverheadPct`). Raise the inter-node bandwidth (`interNodeBwGBps`) from 50 GB/s to 250 GB/s or higher. Watch communication overhead plunge and MFU rise toward peak hardware efficiency.",
      tryPrompt: "Raise interNodeBwGBps to 250 or higher to reduce communication overhead and maximize MFU.",
      presetPatch: { view: "pipeline", modelParamsB: 13, zeroStage: 2, dpDegree: 2, tpDegree: 2, ppDegree: 4, microbatchesM: 12, interNodeBwGBps: 50 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Interconnect Fabrics",
          title: "Overcoming Network Bottlenecks",
          body: "High-speed InfiniBand and NVLink fabrics prevent communication overhead from stalling tensor parallel and pipeline parallel execution.",
          callout: "Notice how higher bandwidth boosts estimated MFU."
        }
      ],
      visibleControls: ["interNodeBwGBps"],
      visibleLayers: ["pipeline"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Limited network bandwidth throttles gradient synchronization and activation transfers, lowering overall MFU.",
      takeaway: "Fast interconnects are as vital as raw compute FLOPS for scaling distributed transformer training.",
      goal: {
        prompt: "Raise interNodeBwGBps to 250 or higher in pipeline view.",
        check: (sim: LabL3Sim) => sim.view === "pipeline" && sim.interNodeBwGBps >= 250,
        progressText: (sim: LabL3Sim) => `interNodeBwGBps = ${sim.interNodeBwGBps} GB/s`
      },
      formalization: {
        label: "Model Flop Utilization (MFU)",
        formula: "\\text{MFU} = \\frac{\\text{Achieved FLOPS}}{\\text{Peak Hardware FLOPS}} \\times (1 - \\text{Comm Overhead})",
        citations: ["dao2022flashattn", "rajbhandari2020zero"]
      },
      microCheck: {
        question: "How does limited inter-node bandwidth impact distributed training performance?",
        options: [
          "It increases memory capacity per GPU",
          "It causes communication bottlenecks that reduce overall MFU",
          "It eliminates pipeline bubbles completely",
          "It converts FP16 weights to INT8 automatically"
        ],
        correctIndex: 1,
        explanation: "Low interconnect bandwidth stalls ring-allreduces and tensor parallel exchanges, lowering effective compute efficiency (MFU)."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Mixed Precision Memory Footprint",
      kicker: "Memory",
      question: "Why does standard AdamW mixed-precision training require 16 bytes per model parameter?",
      options: [
        "Weights take 16 bytes each",
        "It stores FP16 weights (2B), gradients (2B), FP32 master weights (4B), momentum (4B), and variance (4B)",
        "Activations require 16 bytes per token",
        "Pipeline buffers duplicate data 16 times"
      ],
      correctIndex: 1,
      hint: "Sum up weights (2), gradients (2), master weights (4), momentum (4), and variance (4).",
      explanation: "FP16 weights (2) + FP16 gradients (2) + FP32 master weights (4) + FP32 momentum (4) + FP32 variance (4) = 16 bytes."
    },
    {
      id: "quiz-2",
      title: "ZeRO-3 Sharding Scope",
      kicker: "ZeRO / FSDP",
      question: "Which tensor components does ZeRO Stage 3 partition across data-parallel ranks?",
      options: [
        "Optimizer states only",
        "Optimizer states and gradients",
        "Optimizer states, gradients, and model parameters",
        "Attention key-value caches only"
      ],
      correctIndex: 2,
      hint: "ZeRO-1 shards optimizer states; ZeRO-2 adds gradients; ZeRO-3 adds parameters.",
      explanation: "ZeRO-3 shards all three core components (optimizer states, gradients, and model parameters) across DP ranks."
    },
    {
      id: "quiz-3",
      title: "Pipeline Bubble Fraction",
      kicker: "Pipeline Parallelism",
      question: "What is the pipeline idle bubble fraction formula for $p$ pipeline stages and $m$ microbatches under 1F1B?",
      options: [
        "$\\frac{m}{p}$",
        "$\\frac{p}{m}$",
        "$\\frac{p-1}{m-1}$",
        "$\\frac{p-1}{m+p-1}$"
      ],
      correctIndex: 3,
      hint: "Consider startup phases relative to total microbatch execution slots.",
      explanation: "The standard 1F1B pipeline bubble fraction is $(p-1)/(m+p-1)$."
    },
    {
      id: "quiz-4",
      title: "Tensor Parallelism Communication",
      kicker: "TP & Ring-AllReduce",
      question: "Which communication primitive is primarily used inside Tensor Parallelism (e.g., Megatron-LM attention and MLP blocks) to combine split matrix projections?",
      options: [
        "All-Reduce / All-Gather",
        "Point-to-point send/recv across pipeline stages",
        "Host-to-device PCIe DMA transfer",
        "CPU-GPU zero-copy unified memory paging"
      ],
      correctIndex: 0,
      hint: "Column-parallel and row-parallel linear layers require all-reduce / all-gather across TP ranks.",
      explanation: "Tensor parallelism relies heavily on All-Reduce and All-Gather collectives across NVLink to merge split linear outputs."
    },
    {
      id: "quiz-5",
      title: "Model Flop Utilization (MFU)",
      kicker: "Systems",
      question: "What does Model Flop Utilization (MFU) measure in large language model training?",
      options: [
        "Total gigabytes of HBM consumed by activation checkpoints",
        "The ratio of achieved sustained training FLOPS to theoretical peak hardware FLOPS",
        "The percentage of time GPUs spend sleeping during inference",
        "The compression ratio achieved by weight quantization"
      ],
      correctIndex: 1,
      hint: "Compare actual computation rate against peak hardware capability.",
      explanation: "MFU measures the fraction of peak theoretical hardware FLOPS actually achieved during training."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
      category: "theory",
      markdown: "Rajbhandari et al. (2020) introduced ZeRO (Zero Redundancy Optimizer), eliminating memory redundancies in data-parallel training by sharding optimizer states, gradients, and model parameters across data-parallel processes without sacrificing communication bandwidth.",
      formula: "M_{\\text{total}} = \\frac{12 \\psi}{N_{\\text{dp}}} + \\frac{2 \\psi}{N_{\\text{dp}}} + 2 \\psi + \\text{Activations}",
      citations: ["rajbhandari2020zero"]
    },
    {
      id: "dd-2",
      title: "FlashAttention & Memory-Efficient Attention Kernels",
      category: "architecture",
      markdown: "Dao et al. (2022) developed FlashAttention, leveraging tiling and recomputation in SRAM to avoid materializing $O(N^2)$ attention matrices in HBM, speeding up transformer training by 2-4x and cutting memory footprint.",
      formula: "S = Q K^T / \\sqrt{d}, \\quad O = \\text{Softmax}(S) V",
      citations: ["dao2022flashattn"]
    },
    {
      id: "dd-3",
      title: "Distributed LLM Systems Architecture & 5D Parallelism",
      category: "systems",
      markdown: "University of Amsterdam Deep Learning II (Lippe et al., 2025) outlines comprehensive distributed parallelism strategies combining Tensor Parallelism (Megatron), Pipeline Parallelism (1F1B), Sequence Parallelism, and ZeRO/FSDP sharding.",
      formula: "\\text{Degree}_{\\text{total}} = N_{\\text{tp}} \\times N_{\\text{sp}} \\times N_{\\text{dp}} \\times N_{\\text{pp}} \\times N_{\\text{ep}}",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 12,
        radius: 10,
        label: "drag scale/m"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL3Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "memory") {
        sim.modelParamsB = clamp(Math.round(sim.modelParamsB + pointer.dx * 0.05), 7, 70);
      } else {
        sim.microbatchesM = clamp(Math.round(sim.microbatchesM + pointer.dx * 0.05), 2, 16);
      }
    }
  },

  getHud: (sim: LabL3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeDistributed5dParallelism({
      modelParamsB: sim.modelParamsB,
      zeroStage: sim.zeroStage,
      dpDegree: sim.dpDegree,
      tpDegree: sim.tpDegree,
      ppDegree: sim.ppDegree,
      microbatchesM: sim.microbatchesM,
      seqLen: sim.seqLen,
      interNodeBwGBps: sim.interNodeBwGBps
    });
    return [
      { label: "Model Size", value: `${sim.modelParamsB}B`, tone: "blue" },
      { label: "ZeRO Stage", value: `Z${sim.zeroStage}`, tone: "purple" },
      { label: "Total HBM", value: `${res.totalMemGiB.toFixed(1)}GiB`, tone: res.fitsIn80GiB ? "green" : "red" },
      { label: "MFU", value: `${(res.estimatedMfu * 100).toFixed(0)}%`, tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL3Sim>) => {
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeDistributed5dParallelism({
      modelParamsB: sim.modelParamsB,
      zeroStage: sim.zeroStage,
      dpDegree: sim.dpDegree,
      tpDegree: sim.tpDegree,
      ppDegree: sim.ppDegree,
      microbatchesM: sim.microbatchesM,
      seqLen: sim.seqLen,
      interNodeBwGBps: sim.interNodeBwGBps
    });

    if (sim.view === "memory") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "HBM Memory Breakdown (GiB)", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Memory & Efficiency Metrics", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: stacked / breakdown horizontal bars
      const rx = left.x + 16;
      const rw = Math.max(100, left.w - 32);
      let ry = left.y + (isCompact ? 22 : 32);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Model: ${sim.modelParamsB}B params | ZeRO-${sim.zeroStage} | DP=${sim.dpDegree}`, rx, ry);
      ry += isCompact ? 16 : 24;

      const items = [
        { label: "Parameters", val: res.paramGiB, color: PALETTE.blue },
        { label: "Gradients", val: res.gradGiB, color: PALETTE.amber },
        { label: "Optimizer", val: res.optGiB, color: PALETTE.purple },
        { label: "Activations", val: res.activationGiB, color: PALETTE.green }
      ];

      const maxMem = 120; // 120 GiB max scale for bars
      for (const item of items) {
        if (ry + 24 > left.y + left.h - 30) break;
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.fillText(`${item.label}: ${item.val.toFixed(1)} GiB`, rx, ry);
        ry += 13;

        const barW = Math.max(2, Math.min(rw, (item.val / maxMem) * rw));
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, 12);
        ctx.fillStyle = item.color;
        ctx.fillRect(rx, ry, barW, 12);
        ry += 18;
      }

      // 80 GiB H100 ceiling line indicator
      const ceilingX = rx + (80 / maxMem) * rw;
      if (ceilingX <= rx + rw) {
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.8;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(ceilingX, left.y + 20);
        ctx.lineTo(ceilingX, left.y + left.h - 20);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = PALETTE.red;
        ctx.font = "9px sans-serif";
        ctx.textAlign = ceilingX > rx + rw - 60 ? "right" : "left";
        ctx.fillText("80 GiB H100 Ceiling", ceilingX + (ceilingX > rx + rw - 60 ? -4 : 4), left.y + 32);
      }

      // Right panel: Exact GiB, fitsIn80GiB badge, commOverhead & MFU bars
      const rrx = right.x + 16;
      const rrw = Math.max(80, right.w - 32);
      let rry = right.y + (isCompact ? 22 : 32);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Total HBM: ${res.totalMemGiB.toFixed(1)} GiB`, rrx, rry);
      rry += 22;

      // Fit badge
      ctx.fillStyle = res.fitsIn80GiB ? "rgba(16, 185, 129, 0.15)" : "rgba(239, 68, 68, 0.15)";
      ctx.fillRect(rrx, rry, rrw, 26);
      ctx.strokeStyle = res.fitsIn80GiB ? PALETTE.green : PALETTE.red;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rrx, rry, rrw, 26);

      ctx.fillStyle = res.fitsIn80GiB ? PALETTE.green : PALETTE.red;
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(res.fitsIn80GiB ? "FITS IN 80 GiB H100" : "OUT OF MEMORY (> 80 GiB)", rrx + rrw * 0.5, rry + 13);
      rry += 38;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Comm Overhead: ${res.commOverheadPct.toFixed(1)}%`, rrx, rry);
      rry += 13;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rrx, rry, rrw, 10);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rrx, rry, rrw * clamp(res.commOverheadPct / 100, 0, 1), 10);
      rry += 22;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Estimated MFU: ${(res.estimatedMfu * 100).toFixed(1)}%`, rrx, rry);
      rry += 13;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rrx, rry, rrw, 10);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rrx, rry, rrw * clamp(res.estimatedMfu, 0, 1), 10);
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `1F1B Pipeline Schedule (PP=${sim.ppDegree}, M=${sim.microbatchesM})`, undefined, PALETTE.orange);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Efficiency & Bubble Metrics", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: Gantt chart of schedule blocks
      const rx = left.x + 12;
      const rw = Math.max(100, left.w - 24);
      let ry = left.y + (isCompact ? 20 : 28);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Pipeline Stages S0..S${sim.ppDegree - 1} | Microbatches M=${sim.microbatchesM}`, rx, ry);
      ry += isCompact ? 14 : 20;

      const plotX = rx + 18;
      const plotY = ry;
      const plotW = Math.max(80, rw - 18);
      const plotH = Math.max(40, left.h - (plotY - left.y) - 32);

      const maxSlot = res.scheduleBlocks.reduce((m, b) => Math.max(m, b.endSlot), 1);
      const slotW = Math.max(3, plotW / Math.max(maxSlot, 12));
      const stageH = Math.max(9, plotH / sim.ppDegree);

      for (let s = 0; s < sim.ppDegree; s++) {
        const sy = plotY + s * stageH;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`S${s}`, plotX - 4, sy + stageH * 0.7);

        // Stage row background line
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(plotX, sy + stageH - 2);
        ctx.lineTo(plotX + plotW, sy + stageH - 2);
        ctx.stroke();
      }

      for (const block of res.scheduleBlocks) {
        const bx = plotX + block.startSlot * slotW;
        const bw = Math.max(3, (block.endSlot - block.startSlot) * slotW - 1);
        const by = plotY + block.stage * stageH + 2;
        const bh = Math.max(6, stageH - 6);

        ctx.fillStyle = block.kind === "F" ? PALETTE.blue : PALETTE.orange;
        ctx.fillRect(bx, by, bw, bh);

        if (bw > 12 && bh > 10) {
          ctx.fillStyle = "#ffffff";
          ctx.font = "8px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`${block.kind}${block.microbatch}`, bx + bw * 0.5, by + bh * 0.5);
        }
      }

      // Right panel: bubbleFraction, commOverheadPct, estimatedMfu horizontal bars
      const rrx = right.x + 16;
      const rrw = Math.max(80, right.w - 32);
      let rry = right.y + (isCompact ? 22 : 32);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Bubble Fraction: ${(res.bubbleFraction * 100).toFixed(1)}%`, rrx, rry);
      rry += 16;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rrx, rry, rrw, 12);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(rrx, rry, rrw * clamp(res.bubbleFraction, 0, 1), 12);
      rry += 26;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Comm Overhead: ${res.commOverheadPct.toFixed(1)}%`, rrx, rry);
      rry += 16;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rrx, rry, rrw, 12);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rrx, rry, rrw * clamp(res.commOverheadPct / 100, 0, 1), 12);
      rry += 26;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Estimated MFU: ${(res.estimatedMfu * 100).toFixed(1)}%`, rrx, rry);
      rry += 16;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rrx, rry, rrw, 12);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rrx, rry, rrw * clamp(res.estimatedMfu, 0, 1), 12);
    }

    const handles = labL3Distributed5dZeroFsdp.getHandles
      ? labL3Distributed5dZeroFsdp.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL3Inspector
};
