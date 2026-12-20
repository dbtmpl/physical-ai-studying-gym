import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  PointerCtx,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  EDGE_HARDWARE_SPECS,
  evaluateActivationQuantizationSweep,
  evaluateEdgeRoofline,
  simulatePendulumControlLoop,
  type ControlLoopMode,
  type EdgeHardwareId,
  type WeightPrecision
} from "../../sim/policyLineageEdge";

export type Lab57View = "roofline" | "control";

export interface Lab57Sim {
  modelParamsB: number; // [0.5, 14]
  vlaCacheReuse: number; // [0.0, 0.80]
  clipAlpha: number; // [0.8, 18.0]
  dropoutMs: number; // [0, 400]
  theta0: number; // [-0.35, 0.35]
  animCursorSec: number; // [0, 3.6]
  lastParamsB: number;
  lastReusePct: number;
  lastAlphaParam: number;
  lastDropoutParam: number;
}

const DEFAULT_KL_ALPHA = Number(
  evaluateActivationQuantizationSweep().calibration.optimalAlpha.toFixed(2)
);

function syncLab57Params(sim: Lab57Sim, params: LabParams): void {
  const pB = Number(params.modelParamsB ?? 3.0);
  if (Math.abs(pB - sim.lastParamsB) > 1e-6) {
    sim.modelParamsB = clamp(pB, 0.5, 14.0);
    sim.lastParamsB = pB;
  }
  const rPct = Number(params.vlaCacheReuse ?? 50);
  if (Math.abs(rPct - sim.lastReusePct) > 1e-6) {
    sim.vlaCacheReuse = clamp(rPct / 100, 0, 0.8);
    sim.lastReusePct = rPct;
  }
  if (params.clipAlpha !== undefined) {
    const pAlpha = Number(params.clipAlpha);
    if (Math.abs(pAlpha - sim.lastAlphaParam) > 1e-6) {
      sim.clipAlpha = clamp(pAlpha, 0.8, 18.0);
      sim.lastAlphaParam = pAlpha;
    }
  }
  const dMs = Number(params.dropoutMs ?? 200);
  if (Math.abs(dMs - sim.lastDropoutParam) > 1e-6) {
    sim.dropoutMs = clamp(dMs, 0, 400);
    sim.lastDropoutParam = dMs;
  }
}

function computeInnerGeom(safe: SafeRect) {
  const pad = 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(240, safe.w - pad * 2);
  const h = Math.max(220, safe.h - pad * 2);
  const innerX = x + 12;
  const innerY = y + 36;
  const innerW = Math.max(200, w - 24);
  const innerH = Math.max(170, h - 48);
  return { x, y, w, h, innerX, innerY, innerW, innerH };
}

function computeQuantLayout(
  g: { innerX: number; innerY: number; innerW: number; innerH: number },
  showRoof: boolean
) {
  const topH = showRoof ? g.innerH * 0.56 : 0;
  const botY = showRoof ? g.innerY + topH + 14 : g.innerY;
  const botH = showRoof ? g.innerH - topH - 14 : g.innerH;
  const stacked = g.innerW < 480;
  if (stacked) {
    const hY = botY + 22;
    const hH = Math.max(28, botH * 0.46 - 20);
    const qTop = botY + botH * 0.50;
    const qPlotY = qTop + 20;
    const qPlotH = Math.max(28, botY + botH - qPlotY - 12);
    return {
      botY,
      botH,
      hX: g.innerX + 12,
      hW: g.innerW - 24,
      hY,
      hH,
      qTitleY: qTop + 8,
      qPlotX: g.innerX + 12,
      qPlotW: g.innerW - 24,
      qPlotY,
      qPlotH
    };
  }
  return {
    botY,
    botH,
    hX: g.innerX + 14,
    hW: g.innerW * 0.38,
    hY: botY + 26,
    hH: botH - 40,
    qTitleY: botY + 14,
    qPlotX: g.innerX + g.innerW * 0.46,
    qPlotW: g.innerW * 0.50,
    qPlotY: botY + 26,
    qPlotH: botH - 46
  };
}

const Lab57Inspector: React.FC<LabInspectorProps<Lab57Sim>> = ({ sim, params }) => {
  syncLab57Params(sim, params);
  const view = String(params.view ?? "roofline") as Lab57View;
  const hardwareId = String(params.hardwareId ?? "orin_nano_super") as EdgeHardwareId;
  const precision = String(params.precision ?? "INT8") as WeightPrecision;
  const controlMode = String(params.controlMode ?? "async_vla") as ControlLoopMode;

  const h = React.createElement;

  if (view === "roofline") {
    const hwIds: EdgeHardwareId[] = ["xavier_nx", "orin_nano_super", "thor"];
    const evals = hwIds.map((id) =>
      evaluateEdgeRoofline({
        hardwareId: id,
        modelParamsB: sim.modelParamsB,
        precision,
        vlaCacheReuse: sim.vlaCacheReuse
      })
    );
    const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);
    const maxHz = Math.max(40, ...evals.map((e) => e.maxControlHz));

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "10px" } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontSize: "11px", fontWeight: 600 } },
        h("span", { style: { color: PALETTE.sub } }, `Jetson Max Hz (${sim.modelParamsB.toFixed(1)}B ${precision})`),
        h("span", { style: { fontFamily: "monospace", color: PALETTE.blue } }, `Cache ${(sim.vlaCacheReuse * 100).toFixed(0)}%`)
      ),
      h(
        "svg",
        {
          viewBox: "0 0 276 94",
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "10px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        ...evals.flatMap((ev, idx) => {
          const y = 12 + idx * 28;
          const isSel = ev.spec.id === hardwareId;
          const barW = clamp((ev.maxControlHz / maxHz) * 125, 6, 125);
          return [
            h(
              "text",
              {
                key: `n-${idx}`,
                x: 8,
                y: y + 10,
                fontSize: 9.5,
                fontWeight: isSel ? 700 : 500,
                fill: isSel ? ev.spec.color : PALETTE.ink
              },
              ev.spec.shortName
            ),
            h("rect", {
              key: `bg-${idx}`,
              x: 98,
              y: y + 2,
              width: 125,
              height: 10,
              rx: 4,
              fill: "#e2e8f0"
            }),
            h("rect", {
              key: `fg-${idx}`,
              x: 98,
              y: y + 2,
              width: barW,
              height: 10,
              rx: 4,
              fill: ev.spec.color,
              opacity: isSel ? 1 : 0.65
            }),
            h(
              "text",
              {
                key: `hz-${idx}`,
                x: 268,
                y: y + 10,
                textAnchor: "end",
                fontSize: 9,
                fontFamily: "monospace",
                fontWeight: 700,
                fill: ev.fitsMemory ? ev.spec.color : PALETTE.red
              },
              ev.fitsMemory ? `${ev.maxControlHz.toFixed(0)} Hz` : "OOM"
            )
          ];
        })
      ),
      h(
        "div",
        {
          style: {
            padding: "8px 10px",
            borderRadius: "8px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`,
            fontSize: "10.5px",
            display: "flex",
            flexDirection: "column",
            gap: "4px"
          }
        },
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between", fontWeight: 700 } },
          h("span", { style: { color: PALETTE.ink } }, "512-Sample Core SQNR (98.8%)"),
          h("span", { style: { color: PALETTE.green, fontFamily: "monospace" } }, `+${quant.coreSqnrGainDb.toFixed(1)} dB KL gain`)
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between", color: PALETTE.sub, fontFamily: "monospace" } },
          h("span", null, `Min-Max: ${quant.minMaxCoreSqnrDb.toFixed(1)} dB`),
          h("span", null, `KL-Opt: ${quant.klCoreSqnrDb.toFixed(1)} dB`)
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between", color: PALETTE.purple, fontFamily: "monospace", fontWeight: 600 } },
          h("span", null, `Active α=${sim.clipAlpha.toFixed(2)}`),
          h("span", null, `${quant.userCoreSqnrDb.toFixed(1)} dB (${quant.userQuant.clippedCount} clipped)`)
        )
      )
    );
  }

  // Control Loop Inspector
  const simRes = simulatePendulumControlLoop({
    mode: controlMode,
    dropoutMs: sim.dropoutMs,
    theta0: sim.theta0
  });
  const rows = [
    { label: "Python GC Spikes", tr: simRes.pythonGc, color: PALETTE.red },
    { label: "Unbuffered Remote", tr: simRes.unbufferedRemote, color: PALETTE.orange },
    { label: "C++20 / Rust 100Hz", tr: simRes.deterministicRt, color: PALETTE.blue },
    { label: "AsyncVLA Split", tr: simRes.asyncVla, color: PALETTE.green }
  ];

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px" } },
    h(
      "div",
      { style: { display: "flex", justifyContent: "space-between", fontSize: "11px", fontWeight: 600 } },
      h("span", { style: { color: PALETTE.sub } }, "100 Hz Loop Stability & Tail Latency"),
      h("span", { style: { fontFamily: "monospace", color: PALETTE.purple } }, `Dropout ${sim.dropoutMs.toFixed(0)} ms`)
    ),
    h(
      "svg",
      {
        viewBox: "0 0 276 114",
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      ...rows.flatMap((r, idx) => {
        const y = 14 + idx * 25;
        const barW = clamp((r.tr.peakAbsTheta / 1.2) * 105, 6, 105);
        return [
          h("text", { key: `l-${idx}`, x: 8, y: y + 9, fontSize: 9, fontWeight: 600, fill: PALETTE.ink }, r.label),
          h("rect", { key: `b-${idx}`, x: 112, y: y + 1, width: 105, height: 9, rx: 4, fill: "#e2e8f0" }),
          h("rect", { key: `f-${idx}`, x: 112, y: y + 1, width: barW, height: 9, rx: 4, fill: r.color }),
          h(
            "text",
            {
              key: `s-${idx}`,
              x: 268,
              y: y + 9,
              textAnchor: "end",
              fontSize: 8.5,
              fontFamily: "monospace",
              fontWeight: 700,
              fill: r.tr.stabilized ? PALETTE.green : PALETTE.red
            },
            r.tr.stabilized ? `OK ${r.tr.maxLatencyMs.toFixed(0)}ms` : `FAIL ${r.tr.maxLatencyMs.toFixed(0)}ms`
          )
        ];
      })
    )
  );
};

export const lab57EdgeSplitCompute: LabDefinition<Lab57Sim> = {
  slug: "edge-split-compute-determinism",
  code: "5.7",
  pillarId: "pillar5",
  title: "Edge Roofline, INT8 Quantization & Real-Time Split-Compute",
  shortTitle: "Edge Roofline & AsyncVLA",
  subtitle:
    "Jetson Xavier NX / Orin Nano Super / Thor Roofline bounds, VLA-Cache & BitVLA, 512-sample KL-Entropy INT8 calibration, and deterministic 100 Hz AsyncVLA loops.",
  tags: ["Robotics", "ML Architecture", "Physics Theory", "2026 Frontier"],
  previewKind: "roofline",
  controlsSummary:
    "Switch Roofline+INT8 / 100 Hz Control · Drag Model Size, VLA-Cache, INT8 Clip α, Dropout, or Tilt θ₀",
  landmarkPapers: ["williams2009roofline", "vlacache2025", "bitvla2025", "asyncvla2026"],
  hasTransport: true,
  defaultParams: {
    view: "roofline",
    hardwareId: "orin_nano_super",
    precision: "INT8",
    modelParamsB: 3.0,
    vlaCacheReuse: 50,
    clipAlpha: DEFAULT_KL_ALPHA,
    controlMode: "async_vla",
    dropoutMs: 200
  },
  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Lab View",
      options: [
        { value: "roofline", label: "Edge Roofline & INT8" },
        { value: "control", label: "100 Hz Loop & AsyncVLA" }
      ]
    },
    {
      kind: "segment",
      key: "hardwareId",
      label: "Jetson Target",
      options: [
        { value: "xavier_nx", label: "Xavier NX" },
        { value: "orin_nano_super", label: "Orin Nano Super" },
        { value: "thor", label: "Jetson Thor" }
      ],
      visibleWhen: (p) => String(p.view ?? "roofline") === "roofline"
    },
    {
      kind: "segment",
      key: "precision",
      label: "Weight Precision",
      options: [
        { value: "FP16", label: "FP16" },
        { value: "INT8", label: "INT8" },
        { value: "FP4", label: "FP4" },
        { value: "BitVLA", label: "BitVLA 1.58b" }
      ],
      visibleWhen: (p) => String(p.view ?? "roofline") === "roofline"
    },
    {
      kind: "slider",
      key: "modelParamsB",
      label: "VLA Parameters",
      min: 0.5,
      max: 14.0,
      step: 0.5,
      unit: "B",
      visibleWhen: (p) => String(p.view ?? "roofline") === "roofline"
    },
    {
      kind: "slider",
      key: "vlaCacheReuse",
      label: "VLA-Cache Reuse",
      min: 0,
      max: 80,
      step: 5,
      unit: "%",
      visibleWhen: (p) => String(p.view ?? "roofline") === "roofline"
    },
    {
      kind: "slider",
      key: "clipAlpha",
      label: "INT8 Clip Threshold α",
      min: 0.8,
      max: 18.0,
      step: 0.2,
      visibleWhen: (p) => String(p.view ?? "roofline") === "roofline"
    },
    {
      kind: "segment",
      key: "controlMode",
      label: "100 Hz Runtime",
      options: [
        { value: "python_gc", label: "Python GC" },
        { value: "deterministic_rt", label: "C++20 / Rust" },
        { value: "async_vla", label: "AsyncVLA Split" }
      ],
      visibleWhen: (p) => String(p.view ?? "roofline") === "control"
    },
    {
      kind: "slider",
      key: "dropoutMs",
      label: "Wi-Fi Dropout",
      min: 0,
      max: 400,
      step: 20,
      unit: "ms",
      visibleWhen: (p) => String(p.view ?? "roofline") === "control"
    }
  ],
  presets: [
    {
      id: "orin-bitvla-cache",
      label: "Orin Nano Super + BitVLA + VLA-Cache",
      description:
        "Combine 1.58-bit ternary weights with 60% visual token caching to unlock real-time control on 102 GB/s Orin Nano Super.",
      params: {
        view: "roofline",
        hardwareId: "orin_nano_super",
        precision: "BitVLA",
        modelParamsB: 3.0,
        vlaCacheReuse: 60,
        controlMode: "async_vla",
        dropoutMs: 200
      }
    },
    {
      id: "thor-vs-xavier-wall",
      label: "Jetson Thor vs Xavier NX Roofline",
      description:
        "Compare Blackwell (2070 FP4 TFLOPS, 273 GB/s) against Volta SM72 Xavier NX (21 TOPS, 51.2 GB/s, JetPack 5.1.8 EOL) on a 7B VLA.",
      params: {
        view: "roofline",
        hardwareId: "thor",
        precision: "FP4",
        modelParamsB: 7.0,
        vlaCacheReuse: 40,
        controlMode: "deterministic_rt",
        dropoutMs: 200
      }
    },
    {
      id: "asyncvla-dropout-survival",
      label: "AsyncVLA 200 ms Wi-Fi Dropout Survival",
      description:
        "Watch Python GC and unbuffered remote loops collapse while AsyncVLA's onboard 100 Hz reflex rides through a 200 ms dropout.",
      params: {
        view: "control",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 50,
        controlMode: "async_vla",
        dropoutMs: 200
      }
    }
  ],
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Edge Deployment",
      title: "Why Robot Brains Need an Onboard Reflex During Wi-Fi Blackouts",
      body: "Imagine balancing a broomstick on your palm while relying on a helper over Wi-Fi who suddenly freezes for `200 ms`: before guidance returns, the stick falls. On screen right now is a live `100 Hz` balancing inverted pendulum crossing an amber Wi-Fi and garbage-collection blackout band. Splitting slow semantic planning from a deterministic onboard reflex (`AsyncVLA`) keeps robots upright through wireless dropouts.",
      callout: "Split-compute AsyncVLA keeps local balance rock-solid even when high-level wireless guidance drops out.",
      presetPatch: {
        view: "control",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 50,
        clipAlpha: DEFAULT_KL_ALPHA,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleLayers: ["control"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.44 }
    },
    {
      id: "intro-2-roofline",
      kicker: "Hardware Roofline",
      title: "Reading the Edge Roofline and DRAM Bandwidth Wall",
      body: "On a log-log Roofline chart, speed `P_att = min(P_peak, I · BW_mem)` hits either the sloped **`LPDDR5` memory wall** (`GB/s`) or flat compute ceiling (`TFLOPS`). Because one robot runs **batch size 1** (one frame at a time), it spends most of its time fetching model weights from DRAM instead of doing math. Moving fewer bytes per tick lifts control `Hz` immediately.",
      callout: "Single-batch robot control is memory-bandwidth bound: higher GB/s silicon or smaller weights push control Hz straight up.",
      presetPatch: {
        view: "roofline",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 50,
        clipAlpha: DEFAULT_KL_ALPHA,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleLayers: ["roofline"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-compression",
      kicker: "Compression Tools",
      title: "BitVLA Ternary Weights and VLA-Cache Token Reuse",
      body: "Two edge tricks lift single-batch VLAs upward on the Roofline together. **BitVLA** packs weights to **`1.58-bit` ternary** values (`{−1, 0, +1}`, cutting DRAM traffic ~5× vs `INT8`). **VLA-Cache** reuses unchanged static background image patches across frames, trimming **prefill FLOPs** (compute encoding input visual tokens) without losing focus on moving objects.",
      callout: "Shrinking weight bytes and reusing static tokens lift both memory and prefill bottlenecks together.",
      presetPatch: {
        view: "roofline",
        hardwareId: "orin_nano_super",
        precision: "BitVLA",
        modelParamsB: 3.0,
        vlaCacheReuse: 60,
        clipAlpha: DEFAULT_KL_ALPHA,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleLayers: ["roofline"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-quant",
      kicker: "Precision Guide",
      title: "Rescuing 98.8% of Activations From Rare Outliers",
      body: "In this 512-sample activation histogram, `98.8%` of values cluster near zero while 6 rare outliers stretch out far right. Naive **`INT8` quantization** (mapping floats onto 255 integer levels) wastes slots on empty air! Sliding purple **`α`** inward via **KL-Entropy calibration** (matching the core histogram best) clips 6 outliers, shrinking step `Δ` > 3× and lifting **`SQNR`** (signal-to-noise ratio in `dB`) by > 5 dB.",
      callout: "Tightening clip threshold α packs 8-bit integer levels around the dense activation core for cleaner motor precision.",
      presetPatch: {
        view: "roofline",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 50,
        clipAlpha: 18.0,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleLayers: ["roofline", "quant"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.64 }
    }
  ],
  steps: [
    {
      id: "edge-roofline-bounds",
      title: "Edge Roofline: Jetson DRAM Bandwidth Wall",
      body: "Choosing a fast policy architecture on paper is only half the battle; next we test what runs on real embedded robot GPUs. On a Roofline chart, the sloped left wall marks the DRAM bandwidth limit where single-batch VLA inference spends its time streaming weights (`I * BW_mem`). Switch **Jetson Target** from **Xavier NX** to **Orin Nano Super** or **Jetson Thor** to raise the wall and control Hz.",
      tryPrompt:
        "Switch **Jetson Target** from **Xavier NX** to **Orin Nano Super** or **Jetson Thor**, and drag **VLA Parameters** along the log-log Roofline.",
      presetPatch: {
        view: "roofline",
        hardwareId: "xavier_nx",
        precision: "FP16",
        modelParamsB: 3.0,
        vlaCacheReuse: 0,
        clipAlpha: DEFAULT_KL_ALPHA,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleControls: ["hardwareId", "modelParamsB"],
      visibleLayers: ["roofline"],
      focusHandles: ["modelParams"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Switch Jetson Target to Orin Nano Super or Jetson Thor to lift the DRAM bandwidth ceiling",
        check: (_sim, params) => {
          const hw = String(params.hardwareId ?? "xavier_nx");
          return hw === "orin_nano_super" || hw === "thor";
        },
        progressText: (sim, params) => {
          const hw = String(params.hardwareId ?? "xavier_nx") as EdgeHardwareId;
          const roof = evaluateEdgeRoofline({
            hardwareId: hw,
            modelParamsB: sim.modelParamsB,
            precision: String(params.precision ?? "FP16") as WeightPrecision,
            vlaCacheReuse: sim.vlaCacheReuse
          });
          return `${roof.spec.shortName} · BW=${roof.bandwidthGBs} GB/s · ${roof.fitsMemory ? `${roof.maxControlHz.toFixed(1)} Hz` : "OOM"} (${roof.bottleneck})`;
        },
        insight:
          "Single-batch inference spends most of its time reading weights from DRAM; higher GB/s directly raises memory-bound control Hz."
      },
      whyExplanation:
        "Upgrading to higher-bandwidth Jetson hardware lifted the sloped memory wall and immediately multiplied attainable control frequency. Because single-robot inference processes one observation at a time, memory bandwidth in GB/s (not peak FLOPS) governs real-world edge speed.",
      takeaway:
        "Single-batch VLA control is DRAM bandwidth-bound on Xavier NX and Orin, making memory bandwidth GB/s the primary hardware limit.",
      formalization: {
        label: "Roofline Attainable Throughput & Ridge Point",
        formula:
          "P_{\\text{att}} = \\min\\!\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{mem}}\\right), \\qquad I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{mem}}}",
        note: "Xavier NX ($10.5\\,\\text{FP16 TFLOPS}$, $51.2\\,\\text{GB/s}$) hits its compute cap at $I^*=205$, whereas Orin ($102\\,\\text{GB/s}$) and Thor ($273\\,\\text{GB/s}$) become DRAM bandwidth-bound [@williams2009roofline].",
        citations: ["williams2009roofline"]
      }
    },
    {
      id: "vlacache-bitvla-compression",
      title: "BitVLA 1.58-Bit Weights & VLA-Cache Reuse",
      bridgePages: [
        {
          id: "bridge-roofline-to-compress",
          kicker: "Concept Bridge",
          title: "Breaking the Memory Wall With Software Compression",
          body: "Step 1 lifted speed by swapping silicon. What if your board is already fixed on the robot? Shrinking weight bitwidth from INT8 down to 1.58-bit ternary BitVLA packs ~5× fewer bytes per parameter across DRAM. Reusing static background visual tokens (VLA-Cache fraction r) skips redundant prefill FLOPs so both the memory wall and compute work move in your favor.",
          callout: "Enable BitVLA 1.58b or raise VLA-Cache Reuse >= 50% next to watch Orin Nano Super accelerate past 50 Hz.",
          presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 0, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
          visibleLayers: ["roofline"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Upgrading Jetson silicon helps, yet a `3B INT8` model still stalls on memory reads unless we shrink the bytes moved per tick. **BitVLA** packs weights into `1.58-bit` ternary values to slash DRAM traffic, while **VLA-Cache** reuses static background tokens to trim prefill work. Enable **BitVLA 1.58b** or raise **VLA-Cache Reuse >= 50%** to climb past the bandwidth wall.",
      tryPrompt:
        "Switch **Weight Precision** to **BitVLA 1.58b** or raise **VLA-Cache Reuse** to $\\ge 50\\%$ to climb past the bandwidth wall.",
      presetPatch: {
        view: "roofline",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 0,
        clipAlpha: DEFAULT_KL_ALPHA,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleControls: ["precision", "vlaCacheReuse"],
      visibleLayers: ["roofline"],
      focusHandles: ["cacheReuse", "modelParams"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Enable BitVLA 1.58b weights or raise VLA-Cache Reuse ≥ 50% to accelerate Orin Nano Super",
        check: (sim, params) =>
          String(params.precision ?? "INT8") === "BitVLA" || sim.vlaCacheReuse >= 0.5,
        progressText: (sim, params) => {
          const prec = String(params.precision ?? "INT8") as WeightPrecision;
          const roof = evaluateEdgeRoofline({
            hardwareId: String(params.hardwareId ?? "orin_nano_super") as EdgeHardwareId,
            modelParamsB: sim.modelParamsB,
            precision: prec,
            vlaCacheReuse: sim.vlaCacheReuse
          });
          return `${prec} · Cache ${(sim.vlaCacheReuse * 100).toFixed(0)}% · ${roof.maxControlHz.toFixed(0)} Hz (${roof.weightBytesGb.toFixed(2)} GB weights)`;
        },
        insight:
          "BitVLA slashes DRAM weight bytes by ~5× over INT8, while VLA-Cache trims prefill FLOPs so both ceilings rise together."
      },
      whyExplanation:
        "Compressing weights to ternary precision and reusing static background tokens drastically reduced both memory traffic and prefill work per control tick. These 2025-2026 edge techniques turn affordable embedded boards into 50 Hz+ VLA controllers without cloud round-trips.",
      takeaway:
        "Combining 1.58-bit ternary BitVLA weights with VLA-Cache token reuse breaks both DRAM bandwidth and prefill compute limits.",
      formalization: {
        label: "Effective Intensity with BitVLA & VLA-Cache",
        formula:
          "I = \\frac{2 N_{\\text{params}}\\big(N_{\\text{vis}}(1-r) + N_{\\text{act}}\\big)}{N_{\\text{params}}\\cdot\\frac{b}{8} + B_{\\text{KV}}}",
        note: "VLA-Cache [@vlacache2025] reuses static visual tokens by fraction $r$, while BitVLA [@bitvla2025] compresses weights down to $b = 1.58\\,\\text{bits}$.",
        citations: ["vlacache2025", "bitvla2025"]
      }
    },
    {
      id: "kl-entropy-int8",
      title: "512-Sample Heavy-Tailed INT8 Quantizer",
      bridgePages: [
        {
          id: "bridge-compress-to-quant",
          kicker: "Concept Bridge",
          title: "Calibrating INT8 Activations Around Heavy-Tailed Outliers",
          body: "Step 2 shrank memory bytes per weight. Careless INT8 activation quantization, however, can ruin fine motor actions: 6 extreme outlier channels out of 512 stretch Min-Max step size Δ = (max - min) / 255 wide across empty space! KL-Entropy calibration chooses a tighter clip threshold α* minimizing D_KL(P_α || Q_α), sacrificing rare tail bars so 255 levels pack densely across the 98.8% core.",
          callout: "Drag Clip α down into [3.2, 7.0] next to recover over 5 dB of dense-core signal-to-quantization-noise ratio.",
          presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: 14.0, controlMode: "async_vla", dropoutMs: 200 },
          visibleLayers: ["quant"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.50, ny: 0.52 }
        }
      ],
      body: "Compressing weights accelerates memory bandwidth, yet quantizing transformer activations carelessly can wreck fine motor precision. Heavy-tailed activations pack `98.8%` of values near zero while six rare outlier bars stretch Min-Max range and coarsen step size `Δ`. Drag purple **Clip α** inward (`3.2 <= α <= 7.0`) to clip those red outliers and boost core `SQNR`.",
      tryPrompt:
        "Drag **Clip α** down from $18.0$ into the KL-optimal zone ($3.2 \\le \\alpha \\le 7.0$) to boost core SQNR, then answer the Concept Check.",
      presetPatch: {
        view: "roofline",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 50,
        clipAlpha: 18.0,
        controlMode: "async_vla",
        dropoutMs: 200
      },
      visibleControls: ["clipAlpha"],
      visibleLayers: ["quant"],
      focusHandles: ["clipAlpha"],
      hudIndices: [3, 0, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.52 },
      goal: {
        prompt: "Lower Clip Threshold α into the KL-optimal band (3.2 ≤ α ≤ 7.0) to recover > 5 dB core SQNR",
        check: (sim) => sim.clipAlpha >= 3.2 && sim.clipAlpha <= 7.0,
        progressText: (sim) => {
          const q = evaluateActivationQuantizationSweep(sim.clipAlpha);
          return `α = ${sim.clipAlpha.toFixed(1)} (target 3.2–7.0) · Core SQNR = ${q.userCoreSqnrDb.toFixed(1)} dB (MinMax ${q.minMaxCoreSqnrDb.toFixed(1)} dB)`;
        },
        insight:
          "Clipping six extreme outlier channels shrinks the INT8 quantization step Δ by >3×, cutting rounding noise across 98.8% of activations."
      },
      whyExplanation:
        "Bringing the clipping threshold inward sacrificed six rare outlier bars so the 255 integer levels could cover the dense 98.8% activation core at three times finer resolution. Real edge compilers like TensorRT use this exact KL-entropy calibration to deploy fast INT8 VLAs without corrupting fine motor precision.",
      microCheck: {
        question:
          "Why does KL-Entropy (IInt8EntropyCalibrator2) outperform Min-Max scaling on heavy-tailed VLA activation tensors?",
        options: [
          "By clipping rare extreme outliers to a tighter threshold α*, it shrinks the INT8 quantization step Δ and sharply reduces rounding MSE on the dense core",
          "It converts INT8 tensors back into FP32 inside tensor cores",
          "It discards all negative activations before computing the scale factor",
          "It doubles DRAM bandwidth on Jetson Xavier NX automatically"
        ],
        correctIndex: 0,
        hint: "Watch the red clipped bars in the 512-sample histogram: how does sacrificing 6 outliers affect the step size Δ for the other 506 values?",
        explanation:
          "Min-Max allocates most of its 255 levels to empty space between the dense core and a few extreme outliers; KL-Entropy trades tiny tail clipping for much finer core resolution."
      },
      takeaway:
        "KL-Entropy calibration clips rare activation outliers to tighten the INT8 step Δ, boosting dense-core SQNR by over 5 dB.",
      formalization: {
        label: "Affine INT8 Quantization & KL-Entropy Calibration",
        formula:
          "\\Delta = \\frac{\\alpha_{\\max} - \\alpha_{\\min}}{255}, \\qquad \\alpha^* = \\arg\\min_\\alpha D_{\\text{KL}}(P_\\alpha \\,\\|\\, Q_\\alpha), \\qquad \\text{SQNR}_{\\text{dB}} = 10\\log_{10}\\!\\left(\\frac{\\sum x_i^2}{\\sum (x_i - \\hat{x}_i)^2}\\right)",
        note: "Minimizing $D_{\\text{KL}}(P_\\alpha \\,\\|\\, Q_\\alpha)$ trades negligible tail clipping for far finer resolution across $98.8\\%$ of dense activations [@bitvla2025].",
        citations: ["bitvla2025"]
      }
    },
    {
      id: "determinism-asyncvla",
      title: "100 Hz Closed-Loop Pendulum & AsyncVLA",
      bridgePages: [
        {
          id: "bridge-quant-to-async",
          kicker: "Concept Bridge",
          title: "Decoupling Semantic Latency From Deterministic Real-Time Reflexes",
          body: "Fast average throughput is not enough when controlling an unstable robot like a balancing inverted pendulum: tilt angle grows exponentially during a single 200 ms Python garbage-collection pause or Wi-Fi dropout! AsyncVLA split-compute keeps semantic planning offboard or asynchronous, while a zero-allocation deterministic 100 Hz onboard reflex stabilizes θ continuously right across wireless blackouts.",
          callout: "Switch Python GC -> AsyncVLA Split next to keep the balancing pendulum upright across the amber dropout band.",
          presetPatch: { view: "control", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "python_gc", dropoutMs: 200 },
          visibleLayers: ["control"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Even a fast quantized model topples a balancing robot if garbage-collection pauses or Wi-Fi blackouts freeze the loop. **AsyncVLA** split-compute decouples slow semantic reasoning from a zero-allocation `100 Hz` onboard reflex that stabilizes locally. Switch **100 Hz Runtime** to **AsyncVLA Split** to keep the green pendulum upright across the amber dropout band.",
      tryPrompt:
        "Switch **100 Hz Runtime** from **Python GC** to **AsyncVLA Split** and test **Wi-Fi Dropout** width up to $300\\text{ ms}$.",
      presetPatch: {
        view: "control",
        hardwareId: "orin_nano_super",
        precision: "INT8",
        modelParamsB: 3.0,
        vlaCacheReuse: 50,
        clipAlpha: DEFAULT_KL_ALPHA,
        controlMode: "python_gc",
        dropoutMs: 200
      },
      visibleControls: ["controlMode", "dropoutMs"],
      visibleLayers: ["control"],
      focusHandles: ["dropoutMs", "theta0"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Switch 100 Hz Runtime to AsyncVLA Split so the pendulum stays stable across the Wi-Fi dropout",
        check: (sim, params) => {
          const mode = String(params.controlMode ?? "python_gc") as ControlLoopMode;
          const ctrl = simulatePendulumControlLoop({
            mode,
            dropoutMs: sim.dropoutMs,
            theta0: sim.theta0
          });
          return mode === "async_vla" && ctrl.active.stabilized;
        },
        progressText: (sim, params) => {
          const mode = String(params.controlMode ?? "python_gc") as ControlLoopMode;
          const ctrl = simulatePendulumControlLoop({
            mode,
            dropoutMs: sim.dropoutMs,
            theta0: sim.theta0
          });
          return `Mode: ${mode} · Max Latency ${ctrl.active.maxLatencyMs.toFixed(1)} ms · ${ctrl.active.stabilized ? "STABLE ✓" : "FALLEN"}`;
        },
        insight:
          "AsyncVLA decouples slow offboard semantics from a deterministic 100 Hz onboard reflex, holding stability even when Wi-Fi drops out."
      },
      whyExplanation:
        "Switching to AsyncVLA handed fast stabilization to a deterministic onboard 100 Hz loop while treating slow semantic guidance as asynchronous targets. That split-compute architecture guarantees unstable robots never topple during garbage-collection pauses or wireless dropouts.",
      takeaway:
        "Decoupling offboard semantic VLAs from a zero-alloc 100 Hz onboard reflex prevents GC pauses and Wi-Fi dropouts from toppling unstable systems.",
      formalization: {
        label: "Split-Compute 100 Hz Reflex Stabilization",
        formula:
          "\\ddot{\\theta} = \\frac{g}{L}\\sin\\theta - \\zeta\\omega_0\\dot{\\theta} + u_{\\text{held}}(t - \\delta), \\qquad u_{\\text{AsyncVLA}} = -K_p(\\theta - \\theta_{\\text{VLM}}) - K_d\\dot{\\theta}",
        note: "Unstable inverted-pendulum modes grow exponentially during stalls; AsyncVLA [@asyncvla2026] holds a zero-alloc $100\\,\\text{Hz}$ local reflex across $200\\,\\text{ms}$ dropouts.",
        citations: ["asyncvla2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab57-q1",
      kicker: "Concept Check",
      title: "Why Edge Single-Batch VLAs Hit the Memory Wall",
      question:
        "On Jetson Orin Nano Super running batch-size-1 VLA inference, why does upgrading DRAM bandwidth (GB/s) raise control frequency far more than adding raw peak TFLOPS?",
      options: [
        "Because single-batch inference runs zero matrix multiplications.",
        "Because arithmetic intensity I sits on the sloped left Roofline wall where streaming weights from DRAM bounds latency (I * BW_mem < P_peak).",
        "Because peak TFLOPS apply only to INT8 audio models.",
        "Because Wi-Fi dropouts scale inversely with GPU clock frequency."
      ],
      correctIndex: 1,
      hint: "Compare I against the Roofline ridge point I* = P_peak / BW_mem.",
      explanation:
        "With batch size 1, every weight byte loaded from memory does minimal arithmetic reuse, placing VLA decoding firmly in the memory-bandwidth-bound regime.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "FP16", modelParamsB: 3.0, vlaCacheReuse: 0, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["roofline"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab57-q2",
      kicker: "Concept Check",
      title: "How BitVLA Breaks the DRAM Bandwidth Wall",
      question:
        "How does compressing a 3B VLA from INT8 (8 bits/weight) to BitVLA (1.58-bit ternary weights) accelerate control speed on a bandwidth-bound edge GPU?",
      options: [
        "It replaces the GPU with a CPU interpreter.",
        "It eliminates all visual tokens from the prompt.",
        "It slashes DRAM weight bytes loaded per forward pass by roughly 5×, directly lifting attainable memory-bound control Hz.",
        "It doubles the robot's physical pendulum length."
      ],
      correctIndex: 2,
      hint: "Compute 8 / 1.58 to estimate the DRAM weight-traffic reduction.",
      explanation:
        "Fewer bits per parameter directly cut bytes moved per control tick across the LPDDR5 bus, boosting Hz on Jetson Orin.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "BitVLA", modelParamsB: 3.0, vlaCacheReuse: 0, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["roofline"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab57-q3",
      kicker: "Concept Check",
      title: "Effect of VLA-Cache Token Reuse",
      question:
        "When VLA-Cache reuses static background visual tokens by fraction r = 50% across consecutive camera frames, what term inside the Roofline intensity formula changes?",
      options: [
        "Weight bitwidth b jumps automatically to FP32.",
        "DRAM bandwidth BW_mem doubles physically on the motherboard.",
        "Pendulum gravity g drops to half its value.",
        "Active visual tokens N_vis * (1 - r) drop by half, cutting redundant prefill FLOPs and lowering total per-tick latency."
      ],
      correctIndex: 3,
      hint: "Check where (1 - r) enters the numerator of arithmetic intensity I.",
      explanation:
        "Skipping recomputation of unchanging background patches reduces prefill work cleanly while keeping attention live on moving objects.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["roofline"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab57-q4",
      kicker: "Concept Check",
      title: "Why Clipping Rare Outliers Improves Core SQNR",
      question:
        "In a 512-sample heavy-tailed activation histogram where 506 values sit near zero and 6 outliers spike far right, why does reducing clip threshold α boost dense-core SQNR by >5 dB?",
      options: [
        "Clipping the 6 rare outliers shrinks INT8 step size Δ = (α_max - α_min)/255 by >3×, drastically reducing rounding MSE on the 98.8% dense core.",
        "Clipping deletes negative activations so sign bits are unused.",
        "It increases quantization step size Δ to cover bigger empty gaps.",
        "It eliminates all wireless latency jitter automatically."
      ],
      correctIndex: 0,
      hint: "Notice how 255 uniform integer buckets distribute under α = 18 versus α = 5.",
      explanation:
        "Trading small saturation error on 6 extreme bars concentrates quantization precision where almost every activation actually lives.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: 5.0, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["quant"],
      camera: { scale: 1.06, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab57-q5",
      kicker: "Concept Check",
      title: "Why Average Hz Fails Without Real-Time Determinism",
      question:
        "Why does an AsyncVLA split-compute architecture stay upright during a 200 ms Wi-Fi blackout while a synchronous Python GC loop topples the pendulum?",
      options: [
        "AsyncVLA turns off gravity during wireless dropouts.",
        "Unstable pendulum modes grow exponentially during stalls; AsyncVLA holds a zero-allocation 100 Hz onboard reflex locally independent of cloud latency or GC pauses.",
        "Python GC automatically increases motor voltage during blackouts.",
        "Synchronous cloud VLAs run strictly faster than local C++ loops."
      ],
      correctIndex: 1,
      hint: "Compare max tail latency during a 200 ms stall against the inverted pendulum's growth time constant.",
      explanation:
        "Tail latency (not mean Hz) determines stability on unstable systems; running a deterministic 100 Hz onboard reflex bridges slow semantic updates safely.",
      presetPatch: { view: "control", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["control"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-edge-roofline",
      title: "Edge Roofline Model, VLA-Cache & BitVLA",
      category: "systems",
      markdown:
        "The Roofline bound [@williams2009roofline] states that kernel performance cannot exceed peak compute or arithmetic intensity times DRAM bandwidth. For single-batch robot control, **BitVLA** [@bitvla2025] reduces $b$ to $1.58\\,\\text{bits}$ while **VLA-Cache** [@vlacache2025] lowers active visual tokens $N_{\\text{vis}}(1-r)$.",
      formula:
        "P_{\\text{att}} = \\min\\!\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{mem}}\\right), \\qquad I = \\frac{2 N_{\\text{params}}\\left(N_{\\text{vis}}(1-r) + N_{\\text{act}}\\right)}{N_{\\text{params}}\\cdot\\frac{b}{8} + B_{\\text{KV}}}",
      citations: ["williams2009roofline", "vlacache2025", "bitvla2025"]
    },
    {
      id: "dd-int8-kl-sqnr",
      title: "Affine INT8 Quantization & KL-Entropy Calibration",
      category: "theory",
      markdown:
        "Affine quantization maps real values to $[-128, 127]$ via scale $\\Delta = (\\alpha_{\\max} - \\alpha_{\\min})/255$ and zero-point $z_0$. Minimizing $D_{\\text{KL}}(P_\\alpha \\,\\|\\, Q_\\alpha)$ finds the optimal clipping threshold $\\alpha^*$ maximizing Signal-to-Quantization-Noise Ratio ($\\text{SQNR}$).",
      formula:
        "q = \\operatorname{clip}\\!\\left(\\operatorname{round}\\!\\left(\\frac{x}{\\Delta}\\right) + z_0, -128, 127\\right), \\qquad \\alpha^* = \\arg\\min_\\alpha D_{\\text{KL}}(P_\\alpha \\,\\|\\, Q_\\alpha), \\qquad \\text{SQNR}_{\\text{dB}} = 10\\log_{10}\\!\\left(\\frac{\\sum x_i^2}{\\sum (x_i - \\hat{x}_i)^2}\\right)",
      citations: ["bitvla2025"]
    },
    {
      id: "dd-asyncvla-rt",
      title: "Zero-Alloc 100 Hz Loops & AsyncVLA Split-Compute",
      category: "architecture",
      markdown:
        "Unstable inverted-pendulum modes grow as $e^{\\omega_0 \\tau_{\\text{stall}}}$ during Python GC pauses or Wi-Fi blackouts. **AsyncVLA** [@asyncvla2026] decouples slow semantic VLM inference from a deterministic zero-allocation onboard $100\\,\\text{Hz}$ reflex loop (e.g. C++20 / `copper-rs`).",
      formula:
        "\\ddot{\\theta} = \\frac{g}{L}\\sin\\theta - \\zeta\\omega_0\\dot{\\theta} + u_{\\text{held}}(t - \\delta_{\\text{jitter}}), \\qquad u_{\\text{AsyncVLA}} = -K_p(\\theta - \\theta_{\\text{VLM}}) - K_d\\dot{\\theta}",
      citations: ["asyncvla2026"]
    }
  ],
  initSim(params): Lab57Sim {
    const pB = Number(params.modelParamsB ?? 3.0);
    const rPct = Number(params.vlaCacheReuse ?? 50);
    const pAlpha = Number(params.clipAlpha ?? DEFAULT_KL_ALPHA);
    const dMs = Number(params.dropoutMs ?? 200);
    return {
      modelParamsB: clamp(pB, 0.5, 14.0),
      vlaCacheReuse: clamp(rPct / 100, 0, 0.8),
      clipAlpha: clamp(pAlpha, 0.8, 18.0),
      dropoutMs: clamp(dMs, 0, 400),
      theta0: 0.14,
      animCursorSec: 1.55,
      lastParamsB: pB,
      lastReusePct: rPct,
      lastAlphaParam: pAlpha,
      lastDropoutParam: dMs
    };
  },
  resetSim(sim, params) {
    const pB = Number(params.modelParamsB ?? 3.0);
    const rPct = Number(params.vlaCacheReuse ?? 50);
    const pAlpha = Number(params.clipAlpha ?? DEFAULT_KL_ALPHA);
    const dMs = Number(params.dropoutMs ?? 200);
    sim.modelParamsB = clamp(pB, 0.5, 14.0);
    sim.vlaCacheReuse = clamp(rPct / 100, 0, 0.8);
    sim.clipAlpha = clamp(pAlpha, 0.8, 18.0);
    sim.dropoutMs = clamp(dMs, 0, 400);
    sim.theta0 = 0.14;
    sim.animCursorSec = 1.55;
    sim.lastParamsB = pB;
    sim.lastReusePct = rPct;
    sim.lastAlphaParam = pAlpha;
    sim.lastDropoutParam = dMs;
  },
  stepSim(sim, dt) {
    sim.animCursorSec = (sim.animCursorSec + dt * 0.75) % 3.6;
  },
  getHud(sim, params): HudMetric[] {
    syncLab57Params(sim, params);
    const view = String(params.view ?? "roofline") as Lab57View;
    const hardwareId = String(params.hardwareId ?? "orin_nano_super") as EdgeHardwareId;
    const precision = String(params.precision ?? "INT8") as WeightPrecision;
    const controlMode = String(params.controlMode ?? "async_vla") as ControlLoopMode;

    if (view === "roofline") {
      const roof = evaluateEdgeRoofline({
        hardwareId,
        modelParamsB: sim.modelParamsB,
        precision,
        vlaCacheReuse: sim.vlaCacheReuse
      });
      const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);
      return [
        { label: "Target", value: roof.spec.shortName, tone: "blue" },
        {
          label: "Bottleneck",
          value: roof.bottleneck === "Memory-Bound" ? "DRAM BW" : "Compute",
          tone: roof.bottleneck === "Memory-Bound" ? "orange" : "purple"
        },
        {
          label: "Max Rate",
          value: roof.fitsMemory ? `${roof.maxControlHz.toFixed(0)}` : "OOM",
          unit: roof.fitsMemory ? "Hz" : undefined,
          tone: !roof.fitsMemory ? "red" : roof.maxControlHz >= 50 ? "green" : "amber"
        },
        {
          label: "Core INT8 SQNR",
          value: quant.userCoreSqnrDb.toFixed(1),
          unit: "dB",
          tone: quant.userCoreSqnrDb >= quant.minMaxCoreSqnrDb + 4 ? "green" : "orange"
        }
      ];
    }

    const ctrl = simulatePendulumControlLoop({
      mode: controlMode,
      dropoutMs: sim.dropoutMs,
      theta0: sim.theta0
    });
    return [
      { label: "Loop Mode", value: controlMode.replace("_", " ").toUpperCase(), tone: "purple" },
      { label: "Dropout Window", value: `${sim.dropoutMs.toFixed(0)}`, unit: "ms", tone: "orange" },
      {
        label: "Max Latency",
        value: ctrl.active.maxLatencyMs.toFixed(1),
        unit: "ms",
        tone: ctrl.active.maxLatencyMs > 30 ? "red" : "green"
      },
      {
        label: "Pendulum State",
        value: ctrl.active.stabilized ? "STABLE" : "FALLEN",
        tone: ctrl.active.stabilized ? "green" : "red"
      }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const sim = state.sim;
    syncLab57Params(sim, state.params);
    const view = String(state.params.view ?? "roofline") as Lab57View;
    const g = computeInnerGeom(safe);

    if (view === "roofline") {
      const showRoof = hasLayer(state, "roofline");
      const showQuant = hasLayer(state, "quant");
      const topH = showRoof && showQuant ? g.innerH * 0.56 : showRoof ? g.innerH : 0;
      const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);

      const candidates: DragHandle[] = [];

      if (showRoof) {
        const pX = g.innerX + 46;
        const pW = g.innerW - 76;
        const mNorm = clamp((sim.modelParamsB - 0.5) / 13.5, 0, 1);
        const paramHandleX = pX + mNorm * pW;
        const paramHandleY = g.innerY + topH - 18;
        candidates.push({
          id: "modelParams",
          x: paramHandleX,
          y: paramHandleY,
          radius: 8,
          label: `${sim.modelParamsB.toFixed(1)}B Params`
        });

        const cX = g.innerX + g.innerW * 0.56;
        const cW = g.innerW * 0.40;
        const cacheHandleX = cX + clamp(sim.vlaCacheReuse / 0.8, 0, 1) * cW;
        const cacheHandleY = g.innerY + 24;
        candidates.push({
          id: "cacheReuse",
          x: cacheHandleX,
          y: cacheHandleY,
          radius: 8,
          label: `Cache ${(sim.vlaCacheReuse * 100).toFixed(0)}%`
        });
      }

      if (showQuant) {
        const ql = computeQuantLayout(g, showRoof);
        const alphaNorm = clamp(
          (sim.clipAlpha - 0.8) / Math.max(0.5, quant.calibration.minMaxAlpha - 0.8),
          0,
          1
        );
        const sqnrNorm = clamp((quant.userCoreSqnrDb - 15) / 30, 0.05, 0.95);
        candidates.push({
          id: "clipAlpha",
          x: ql.qPlotX + alphaNorm * ql.qPlotW,
          y: ql.qPlotY + ql.qPlotH - sqnrNorm * ql.qPlotH,
          radius: 8,
          label: `α = ${sim.clipAlpha.toFixed(2)}`
        });
      }

      return candidates.filter((h) => isHandleFocused(state, h.id));
    }

    // Control View: Dropout width handle + initial tilt handle
    const topH = g.innerH * 0.40;
    const pendCx = g.innerX + g.innerW * 0.78;
    const pendPivotY = g.innerY + topH - 18;
    const rodLen = Math.max(48, topH - 36);
    const bobX = pendCx + Math.sin(sim.theta0) * rodLen;
    const bobY = pendPivotY - Math.cos(sim.theta0) * rodLen;

    const botY = g.innerY + topH + 14;
    const botH = g.innerH - topH - 14;
    const tX = g.innerX + 42;
    const tW = g.innerW - 64;
    const dropEndSec = 1.3 + sim.dropoutMs / 1000;
    const dropX = tX + clamp(dropEndSec / 3.6, 0.36, 0.6) * tW;

    return [
      {
        id: "theta0",
        x: bobX,
        y: bobY,
        radius: 8,
        label: `θ₀ = ${(sim.theta0 * 180 / Math.PI).toFixed(1)}°`
      },
      {
        id: "dropoutMs",
        x: dropX,
        y: botY + botH - 18,
        radius: 8,
        label: `Dropout ${sim.dropoutMs.toFixed(0)}ms`
      }
    ].filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: Lab57Sim) {
    const g = computeInnerGeom(ctx.safe);

    if (handleId === "modelParams") {
      const pX = g.innerX + 46;
      const pW = g.innerW - 76;
      const t = clamp((ctx.x - pX) / pW, 0, 1);
      sim.modelParamsB = Number((0.5 + t * 13.5).toFixed(1));
    } else if (handleId === "cacheReuse") {
      const cX = g.innerX + g.innerW * 0.56;
      const cW = g.innerW * 0.40;
      const t = clamp((ctx.x - cX) / cW, 0, 1);
      sim.vlaCacheReuse = Number((t * 0.8).toFixed(2));
    } else if (handleId === "clipAlpha") {
      const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);
      const ql = computeQuantLayout(g, true);
      const t = clamp((ctx.x - ql.qPlotX) / Math.max(20, ql.qPlotW), 0, 1);
      sim.clipAlpha = Number(
        (0.8 + t * Math.max(0.5, quant.calibration.minMaxAlpha - 0.8)).toFixed(2)
      );
    } else if (handleId === "theta0") {
      const topH = g.innerH * 0.40;
      const pendCx = g.innerX + g.innerW * 0.78;
      const pendPivotY = g.innerY + topH - 18;
      const ang = Math.atan2(ctx.x - pendCx, pendPivotY - ctx.y);
      sim.theta0 = clamp(ang, -0.35, 0.35);
    } else if (handleId === "dropoutMs") {
      const tX = g.innerX + 42;
      const tW = g.innerW - 64;
      const sec = ((ctx.x - tX) / tW) * 3.6;
      sim.dropoutMs = Math.round(clamp((sec - 1.3) * 1000, 0, 400) / 10) * 10;
    }
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const sim = state.sim;
    syncLab57Params(sim, state.params);
    const view = String(state.params.view ?? "roofline") as Lab57View;
    const hardwareId = String(state.params.hardwareId ?? "orin_nano_super") as EdgeHardwareId;
    const precision = String(state.params.precision ?? "INT8") as WeightPrecision;
    const controlMode = String(state.params.controlMode ?? "async_vla") as ControlLoopMode;

    const g = computeInnerGeom(safe);

    if (view === "roofline") {
      const showRoof = hasLayer(state, "roofline");
      const showQuant = hasLayer(state, "quant");
      const activeRoof = evaluateEdgeRoofline({
        hardwareId,
        modelParamsB: sim.modelParamsB,
        precision,
        vlaCacheReuse: sim.vlaCacheReuse
      });
      const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);

      const frameTitle =
        showRoof && !showQuant
          ? "Edge Hardware Roofline: Jetson DRAM Bandwidth & Token Reuse"
          : !showRoof && showQuant
            ? "512-Sample Heavy-Tailed INT8 Quantizer & KL Calibration"
            : "Edge Hardware Roofline & 512-Sample INT8 Quantizer";
      const frameSub =
        !showRoof && showQuant
          ? `α=${sim.clipAlpha.toFixed(2)} · Core SQNR=${quant.userCoreSqnrDb.toFixed(1)} dB (${quant.userQuant.clippedCount} clipped)`
          : `${activeRoof.spec.name} (${activeRoof.spec.arch}) · ${precision} · ${activeRoof.maxControlHz.toFixed(0)} Hz`;

      drawPanelFrame(
        ctx,
        g.x,
        g.y,
        g.w,
        g.h,
        frameTitle,
        frameSub,
        activeRoof.spec.color
      );

      // TOP: Log-Log Roofline Plot
      const topH = showRoof && showQuant ? g.innerH * 0.56 : showRoof ? g.innerH : 0;
      if (showRoof) {
        drawRoundedBox(ctx, g.innerX, g.innerY, g.innerW, topH, 10, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        const plotX = g.innerX + 46;
        const plotW = g.innerW - 76;
        const plotY = g.innerY + 38;
        const plotH = topH - 72;

        const logIMin = 0.0; // 1 OP/B
        const logIMax = 4.2; // ~15848 OP/B
        const logPMin = -0.3; // 0.5 TOPS
        const logPMax = 3.5; // ~3162 TOPS

        const toRX = (intensity: number) => {
          const tx = (Math.log10(Math.max(1, intensity)) - logIMin) / (logIMax - logIMin);
          return plotX + clamp(tx, 0, 1) * plotW;
        };
        const toRY = (tops: number) => {
          const ty = (Math.log10(Math.max(0.5, tops)) - logPMin) / (logPMax - logPMin);
          return plotY + (1 - clamp(ty, 0, 1)) * plotH;
        };

        // Draw all 3 Jetson Roofline curves
        const hwOrder: EdgeHardwareId[] = ["xavier_nx", "orin_nano_super", "thor"];
        for (const id of hwOrder) {
          const ev = evaluateEdgeRoofline({
            hardwareId: id,
            modelParamsB: sim.modelParamsB,
            precision,
            vlaCacheReuse: sim.vlaCacheReuse
          });
          const isActive = id === hardwareId;
          const iStart = 1.0;
          const pStart = (iStart * ev.bandwidthGBs) / 1000;
          const iEnd = 15000;

          ctx.save();
          ctx.beginPath();
          ctx.moveTo(toRX(iStart), toRY(Math.min(ev.peakTops, pStart)));
          ctx.lineTo(toRX(ev.ridgeIntensity), toRY(ev.peakTops));
          ctx.lineTo(toRX(iEnd), toRY(ev.peakTops));
          ctx.strokeStyle = ev.spec.color;
          ctx.lineWidth = isActive ? 3.0 : 1.5;
          ctx.globalAlpha = isActive ? 1.0 : 0.45;
          ctx.stroke();
          ctx.restore();

          // Label ceiling at right
          drawPillLabel(ctx, `${ev.spec.shortName} (${ev.peakTops.toFixed(0)}T)`, toRX(iEnd) - 4, toRY(ev.peakTops), {
            align: "right",
            color: ev.spec.color,
            border: isActive ? ev.spec.color : PALETTE.line
          });

          // Workload operating dot on active hardware
          if (isActive) {
            const wx = toRX(ev.arithmeticIntensity);
            const wy = toRY(ev.attainableTops);
            ctx.save();
            ctx.beginPath();
            ctx.arc(wx, wy, 7, 0, Math.PI * 2);
            ctx.fillStyle = ev.spec.color;
            ctx.fill();
            ctx.strokeStyle = PALETTE.white;
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.restore();
            drawBadge(
              ctx,
              `${ev.bottleneck} · I=${ev.arithmeticIntensity.toFixed(0)} OP/B`,
              clamp(wx, plotX + 85, plotX + plotW - 90),
              clamp(wy - 18, plotY + 10, plotY + plotH - 12),
              ev.spec.color
            );
          }
        }

        // VLA-Cache slider track at top-right of Roofline box (shown when focused or sandbox)
        if (isHandleFocused(state, "cacheReuse")) {
          const cX = g.innerX + g.innerW * 0.56;
          const cW = g.innerW * 0.40;
          ctx.beginPath();
          ctx.moveTo(cX, g.innerY + 24);
          ctx.lineTo(cX + cW, g.innerY + 24);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.stroke();
        }

        // Model size slider track at bottom of Roofline box
        ctx.beginPath();
        ctx.moveTo(plotX, g.innerY + topH - 18);
        ctx.lineTo(plotX + plotW, g.innerY + topH - 18);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 4;
        ctx.stroke();
      }

      // BOTTOM: 512-Sample Heavy-Tailed Histogram + INT8 SQNR(alpha) Curve
      if (showQuant) {
        const ql = computeQuantLayout(g, showRoof);
        const { botY, botH, hX, hW, hY, hH, qTitleY, qPlotX, qPlotW, qPlotY, qPlotH } = ql;
        drawRoundedBox(ctx, g.innerX, botY, g.innerW, botH, 10, {
          fill: "#ffffff",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        // Histogram + Clip α boundary (left on wide, top on mobile)
        ctx.font = '700 10px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText("512-Sample Heavy-Tail Activations |x|", hX, botY + 13, hW);

        const bins = quant.calibration.histogram;
        const maxBin = Math.max(1, ...bins);
        const showBins = Math.min(64, bins.length);
        const stepBins = Math.max(1, Math.floor(bins.length / showBins));
        const bw = hW / showBins;
        for (let i = 0; i < showBins; i++) {
          let sum = 0;
          for (let k = 0; k < stepBins; k++) sum += bins[i * stepBins + k] ?? 0;
          const binAlpha = ((i + 0.5) * stepBins) * quant.calibration.binWidth;
          const bh = clamp(Math.sqrt(sum / maxBin) * hH, 2, hH);
          drawRoundedBox(ctx, hX + i * bw, hY + hH - bh, Math.max(2, bw - 1), bh, 1, {
            fill: binAlpha > sim.clipAlpha ? PALETTE.red : PALETTE.blue
          });
        }

        // Clip α line on histogram
        const clipHistX = hX + clamp(sim.clipAlpha / quant.calibration.minMaxAlpha, 0, 1) * hW;
        ctx.beginPath();
        ctx.moveTo(clipHistX, hY);
        ctx.lineTo(clipHistX, hY + hH);
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2;
        ctx.stroke();

        // SQNR(α) curve comparing Min-Max vs KL-Opt (right on wide, bottom on mobile)
        ctx.font = '700 10px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(
          `Core SQNR(α): KL=${quant.klCoreSqnrDb.toFixed(1)}dB vs MinMax=${quant.minMaxCoreSqnrDb.toFixed(1)}dB`,
          qPlotX,
          qTitleY,
          qPlotW
        );

        ctx.beginPath();
        ctx.moveTo(qPlotX, qPlotY + qPlotH);
        ctx.lineTo(qPlotX + qPlotW, qPlotY + qPlotH);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.save();
        ctx.beginPath();
        quant.sqnrCurve.forEach((pt, idx) => {
          const px =
            qPlotX +
            clamp(
              (pt.alpha - 0.8) / Math.max(0.5, quant.calibration.minMaxAlpha - 0.8),
              0,
              1
            ) *
              qPlotW;
          const py = qPlotY + qPlotH - clamp((pt.coreSqnrDb - 15) / 30, 0.03, 0.97) * qPlotH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.restore();

        // Mark KL-Entropy optimal point
        const klX =
          qPlotX +
          clamp(
            (quant.calibration.optimalAlpha - 0.8) /
              Math.max(0.5, quant.calibration.minMaxAlpha - 0.8),
            0,
            1
          ) *
            qPlotW;
        const klY = qPlotY + qPlotH - clamp((quant.klCoreSqnrDb - 15) / 30, 0.03, 0.97) * qPlotH;
        const klBadgeX = clamp(klX - 18, qPlotX + 54, Math.max(qPlotX + 54, qPlotX + qPlotW - 54));
        drawPillLabel(ctx, `KL Opt α*=${quant.calibration.optimalAlpha.toFixed(1)}`, klBadgeX, clamp(klY - 18, qPlotY + 10, Math.max(qPlotY + 10, qPlotY + qPlotH - 16)), {
          color: PALETTE.green,
          border: `${PALETTE.green}66`,
          bounds: { x: qPlotX, w: qPlotW }
        });
      }
    } else {
      // VIEW 2: 100 Hz Closed-Loop Inverted Pendulum + AsyncVLA Split-Compute
      const ctrl = simulatePendulumControlLoop({
        mode: controlMode,
        dropoutMs: sim.dropoutMs,
        theta0: sim.theta0
      });

      drawPanelFrame(
        ctx,
        g.x,
        g.y,
        g.w,
        g.h,
        "100 Hz RK4 Inverted-Pendulum Stabilizer & AsyncVLA Split-Compute",
        `Dropout ${sim.dropoutMs.toFixed(0)} ms · t=${sim.animCursorSec.toFixed(2)}s`,
        PALETTE.green
      );

      const topH = g.innerH * 0.40;
      drawRoundedBox(ctx, g.innerX, g.innerY, g.innerW, topH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      // Sample index at animCursorSec
      const sampleIdx = clamp(
        Math.floor((sim.animCursorSec / 3.6) * (ctrl.timesSec.length - 1)),
        0,
        ctrl.timesSec.length - 1
      );
      const inDrop =
        sim.animCursorSec >= ctrl.dropoutStartSec && sim.animCursorSec <= ctrl.dropoutEndSec;

      // Left 62% of top box: Architecture split-compute status & comparison pendulums
      const compactPend = g.innerW < 520;
      const drawPend = (
        cx: number,
        theta: number,
        label: string,
        color: string,
        fell: boolean,
        labelRow = 0
      ) => {
        const pivotY = g.innerY + topH * 0.72;
        const rodLen = Math.min(72, topH * 0.50);
        const bobX = cx + Math.sin(theta) * rodLen;
        const bobY = pivotY - Math.cos(theta) * rodLen;

        ctx.save();
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - 24, pivotY);
        ctx.lineTo(cx + 24, pivotY);
        ctx.stroke();

        ctx.strokeStyle = fell ? PALETTE.red : color;
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx, pivotY);
        ctx.lineTo(bobX, bobY);
        ctx.stroke();

        ctx.fillStyle = fell ? PALETTE.red : color;
        ctx.beginPath();
        ctx.arc(bobX, bobY, 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        drawPillLabel(ctx, label, cx, g.innerY + (compactPend ? 12 + labelRow * 18 : 14), {
          color,
          border: `${color}55`,
          bounds: { x: g.innerX, w: g.innerW }
        });
      };

      drawPend(
        g.innerX + g.innerW * 0.16,
        ctrl.pythonGc.thetas[sampleIdx],
        compactPend ? "Py GC" : "Python GC",
        PALETTE.red,
        ctrl.pythonGc.fellOver,
        0
      );
      drawPend(
        g.innerX + g.innerW * 0.38,
        ctrl.unbufferedRemote.thetas[sampleIdx],
        compactPend ? "Remote" : "Unbuffered Remote",
        PALETTE.orange,
        ctrl.unbufferedRemote.fellOver,
        1
      );
      drawPend(
        g.innerX + g.innerW * 0.60,
        ctrl.asyncVla.thetas[sampleIdx],
        compactPend ? "AsyncVLA" : "AsyncVLA 100Hz",
        PALETTE.green,
        ctrl.asyncVla.fellOver,
        0
      );
      drawPend(
        g.innerX + g.innerW * 0.80,
        ctrl.active.thetas[sampleIdx],
        compactPend ? "Active" : "Active Loop",
        PALETTE.purple,
        ctrl.active.fellOver,
        1
      );

      if (inDrop) {
        drawBadge(
          ctx,
          compactPend ? "WI-FI DROP: REFLEX HOLDING" : "WI-FI DROPOUT ACTIVE: ONBOARD REFLEX HOLDING",
          g.innerX + g.innerW * 0.48,
          g.innerY + topH - 14,
          PALETTE.amber,
          { maxWidth: Math.max(120, g.innerW - 12), bounds: { x: g.innerX, w: g.innerW } }
        );
      }

      // Bottom: RK4 Angle Trajectory Plot theta(t)
      const botY = g.innerY + topH + 14;
      const botH = g.innerH - topH - 14;
      drawRoundedBox(ctx, g.innerX, botY, g.innerW, botH, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const tX = g.innerX + 42;
      const tW = g.innerW - 64;
      const tY = botY + 20;
      const tH = botH - 44;
      const midY = tY + tH * 0.5;
      const yScale = tH * 0.46; // maps +-1.0 rad
      const toPX = (t: number) => tX + (t / 3.6) * tW;
      const toPY = (th: number) => midY - clamp(th, -1.0, 1.0) * yScale;

      // Wi-Fi dropout shading
      const dX1 = toPX(ctrl.dropoutStartSec);
      const dX2 = toPX(ctrl.dropoutEndSec);
      drawRoundedBox(ctx, dX1, tY, Math.max(4, dX2 - dX1), tH, 4, {
        fill: "rgba(237, 161, 0, 0.14)",
        stroke: PALETTE.amber,
        lineWidth: 1.2,
        dash: [4, 3]
      });
      drawPillLabel(ctx, `Wi-Fi Dropout (${sim.dropoutMs.toFixed(0)}ms)`, (dX1 + dX2) * 0.5, tY + 12, {
        color: PALETTE.amber
      });

      // Zero axis
      ctx.beginPath();
      ctx.moveTo(tX, midY);
      ctx.lineTo(tX + tW, midY);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.stroke();

      const plotTheta = (arr: readonly number[], color: string, lw: number, dash?: number[]) => {
        ctx.save();
        ctx.beginPath();
        ctrl.timesSec.forEach((t, idx) => {
          const px = toPX(t);
          const py = toPY(arr[idx]);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.stroke();
        ctx.restore();
      };

      plotTheta(ctrl.pythonGc.thetas, PALETTE.red, 1.8);
      plotTheta(ctrl.unbufferedRemote.thetas, PALETTE.orange, 1.8, [5, 3]);
      plotTheta(ctrl.deterministicRt.thetas, PALETTE.blue, 1.8);
      plotTheta(ctrl.asyncVla.thetas, PALETTE.green, 2.8);

      // Playback cursor
      const curX = toPX(sim.animCursorSec);
      ctx.beginPath();
      ctx.moveTo(curX, tY);
      ctx.lineTo(curX, tY + tH);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      const tightLegend = tW < 420;
      drawBadge(
        ctx,
        tightLegend ? "Py GC" : "Python GC (Fails)",
        tightLegend ? tX + tW * 0.16 : tX + 64,
        tY + tH - 12,
        PALETTE.red,
        { bounds: { x: tX, w: tW } }
      );
      drawBadge(
        ctx,
        tightLegend ? "Remote" : "Unbuffered Remote",
        tightLegend ? tX + tW * 0.48 : tX + 188,
        tY + tH - 12,
        PALETTE.orange,
        { bounds: { x: tX, w: tW } }
      );
      drawBadge(
        ctx,
        tightLegend ? "AsyncVLA" : "AsyncVLA 100Hz Reflex",
        tightLegend ? tX + tW * 0.82 : tX + tW - 84,
        tY + tH - 12,
        PALETTE.green,
        { bounds: { x: tX, w: tW } }
      );
    }

    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent:
          h.id === "clipAlpha"
            ? PALETTE.green
            : h.id === "dropoutMs"
            ? PALETTE.amber
            : h.id === "theta0"
            ? PALETTE.purple
            : PALETTE.blue,
        labelOffsetY: h.id === "clipAlpha" ? 22 : undefined
      });
    }
  }
};
