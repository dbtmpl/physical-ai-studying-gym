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
  computeResponsiveTwoPanels,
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
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(140, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);
  const headerH = h < 148 ? 22 : 34;
  const innerPad = h < 148 || w < 460 ? 10 : 12;
  const innerX = x + innerPad;
  const innerY = y + headerH;
  const innerW = Math.max(100, w - innerPad * 2);
  const innerH = Math.max(80, h - headerH - innerPad);
  const innerRect: SafeRect = {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: w,
    fullH: h
  };
  return { x, y, w, h, innerX, innerY, innerW, innerH, innerRect };
}

function computeRoofAndQuantBoxes(
  g: ReturnType<typeof computeInnerGeom>,
  showRoof: boolean,
  showQuant: boolean
) {
  const split = computeResponsiveTwoPanels(g.innerRect, showRoof, showQuant, {
    pad: 0,
    gap: 10,
    topFrac: 0.54,
    minSideBySideW: 99999
  });
  return { roofBox: split.left, quantBox: split.right };
}

function computeQuantLayout(
  quantBox: { x: number; y: number; w: number; h: number }
) {
  const sub = computeResponsiveTwoPanels(
    {
      ...quantBox,
      cx: quantBox.x + quantBox.w * 0.5,
      cy: quantBox.y + quantBox.h * 0.5,
      fullW: quantBox.w,
      fullH: quantBox.h
    },
    true,
    true,
    { pad: 0, gap: 10, leftFrac: 0.42, topFrac: 0.48, minSideBySideW: 480 }
  );
  const left = sub.left;
  const right = sub.right;
  return {
    stacked: sub.stacked,
    botY: quantBox.y,
    botH: quantBox.h,
    hTitleY: left.y + 11,
    hX: left.x + 8,
    hW: Math.max(40, left.w - 16),
    hY: left.y + 22,
    hH: Math.max(20, left.h - 28),
    qTitleY: right.y + 11,
    qPlotX: right.x + 28,
    qPlotW: Math.max(40, right.w - 38),
    qPlotY: right.y + 22,
    qPlotH: Math.max(20, right.h - 30)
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
    const maxLogHz = Math.log10(600);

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
          viewBox: "0 0 276 110",
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "10px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        ...evals.flatMap((ev, idx) => {
          const y = 12 + idx * 26;
          const isSel = ev.spec.id === hardwareId;
          const logFrac = ev.fitsMemory
            ? clamp(Math.log10(Math.max(1, ev.maxControlHz)) / maxLogHz, 0, 1)
            : 0;
          const barW = !ev.fitsMemory ? 0 : Math.max(4, logFrac * 125);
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
              fill: PALETTE.soft,
              stroke: PALETTE.line
            }),
            barW > 0
              ? h("rect", {
                  key: `fg-${idx}`,
                  x: 98,
                  y: y + 2,
                  width: barW,
                  height: 10,
                  rx: 4,
                  fill: ev.spec.color,
                  opacity: isSel ? 1 : 0.65
                })
              : null,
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
        }),
        ...[1, 10, 100, 600].map((hz) => {
          const tx = 98 + (Math.log10(hz) / maxLogHz) * 125;
          return h(
            "text",
            {
              key: `hz-tick-${hz}`,
              x: tx,
              y: 104,
              textAnchor: hz === 1 ? "start" : hz === 600 ? "end" : "middle",
              fontSize: 8,
              fontFamily: "ui-monospace, monospace",
              fill: PALETTE.sub
            },
            hz === 600 ? "600 Hz" : `${hz}`
          );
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
      h("span", { style: { color: PALETTE.sub } }, "100 Hz Loop Tilt & Latency"),
      h("span", { style: { fontFamily: "monospace", color: PALETTE.purple } }, `Dropout ${sim.dropoutMs.toFixed(0)} ms`)
    ),
    h(
      "svg",
      {
        viewBox: "0 0 276 122",
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      h("line", {
        x1: 112 + (0.55 / 1.6) * 105,
        y1: 8,
        x2: 112 + (0.55 / 1.6) * 105,
        y2: 106,
        stroke: PALETTE.red,
        strokeWidth: 1.2,
        strokeDasharray: "3 2"
      }),
      ...rows.flatMap((r, idx) => {
        const y = 12 + idx * 24;
        const barW = r.tr.peakAbsTheta <= 1e-6 ? 0 : clamp((r.tr.peakAbsTheta / 1.6) * 105, 0, 105);
        return [
          h("text", { key: `l-${idx}`, x: 8, y: y + 9, fontSize: 9, fontWeight: 600, fill: PALETTE.ink }, r.label),
          h("rect", { key: `b-${idx}`, x: 112, y: y + 1, width: 105, height: 9, rx: 4, fill: PALETTE.soft, stroke: PALETTE.line }),
          barW > 0 ? h("rect", { key: `f-${idx}`, x: 112, y: y + 1, width: barW, height: 9, rx: 4, fill: r.color }) : null,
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
      }),
      h(
        "text",
        { x: 112, y: 116, fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
        "0"
      ),
      h(
        "text",
        {
          x: 112 + (0.55 / 1.6) * 105,
          y: 116,
          textAnchor: "middle",
          fontSize: 8,
          fontFamily: "ui-monospace, monospace",
          fill: PALETTE.red
        },
        "0.55"
      ),
      h(
        "text",
        { x: 217, y: 116, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
        "1.6 rad"
      )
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
      id: "intro-1-edge-challenge",
      kicker: "Edge Deployment",
      title: "Why Running a 3B VLA Onboard Hits the DRAM Bandwidth Wall",
      body: "To run a 3-billion-parameter Vision-Language-Action (`VLA`) policy at `50+ Hz` directly on an onboard Jetson computer (**Xavier NX**, **Orin Nano Super**, or **Thor**) without fragile cloud Wi-Fi round-trips, every control tick must stream all weights through memory. At **batch size 1** (one robot, one live frame), the GPU spends far more time hauling model weights from `LPDDR5` **DRAM** (`GB/s`) than multiplying them (`TFLOPS`).",
      callout: "Single-batch robot inference is memory-bandwidth bound: DRAM GB/s limits control rate before math speed does.",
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
      visibleLayers: ["roofline"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-roofline-axes",
      kicker: "Hardware Roofline",
      title: "Reading Arithmetic Intensity I, Ridge Point I*, and OOM",
      body: "On this **log-log Roofline** chart, horizontal axis **arithmetic intensity `I`** (`OP/B`) measures math operations performed per byte fetched from DRAM, and vertical axis `P_att = min(P_peak, I · BW_mem)` shows attainable speed. The sloped left wall is the memory limit, the flat roof is peak compute, and their corner is **ridge point `I* = P_peak / BW_mem`**. **`OOM`** means weights exceed onboard RAM; on Xavier NX (`Volta SM72`), **`10.5 FP16 TFLOPS = 21 INT8 TOPS`** because 8-bit integer ops run at double rate.",
      callout: "Stay below ridge point I* and only wider DRAM bandwidth or smaller weights lift control Hz.",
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
      visibleLayers: ["roofline"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-bitvla-cache",
      kicker: "Compression Tools",
      title: "BitVLA 1.58-Bit Ternary Weights and VLA-Cache Token Reuse",
      body: "Software compression shrinks memory traffic without swapping boards. Standard weights cost `FP16 = 2 bytes`, `INT8 = 1 byte`, and `FP4 = 0.5 bytes`; **`BitVLA`** packs ternary weights `{-1, 0, +1}` into **`log₂(3) ≈ 1.58 bits ≈ 0.2 bytes`** (~5× smaller than `INT8`!). Meanwhile, **`VLA-Cache`** reuses static background image patches (`r` fraction), trimming **prefill FLOPs** (encoding visual tokens `N_vis` alongside action tokens `N_act` and KV-cache bytes `B_KV`).",
      callout: "BitVLA shrinks weight bytes ~5× while VLA-Cache trims prefill FLOPs to push Orin past 50 Hz.",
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
      id: "intro-4-int8-outliers",
      kicker: "INT8 Quantization",
      title: "How 6 Rare Outliers Ruin Min-Max INT8 Scaling",
      body: "Now inspect the 512-sample activation histogram (`sqrt` bar height scaling keeps tiny rare bars visible beside the peak). **`INT8` quantization** maps continuous floats onto 255 integer buckets spaced by step **`Δ = (α_max - α_min) / 255`**. Because 506 values (`98.8%` dense core) sit near zero while 6 extreme red outliers spike far right, naive Min-Max stretches `Δ` across empty space and coarsens motor precision.",
      callout: "Six rare outlier channels stretch the Min-Max INT8 step Δ wide across empty space.",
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
      visibleLayers: ["quant"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-5-kl-sqnr",
      kicker: "Entropy Calibration",
      title: "KL-Entropy Calibration (IInt8EntropyCalibrator2) and Core SQNR",
      body: "Compilers like TensorRT (`IInt8EntropyCalibrator2`) solve outliers via **KL-Entropy calibration**: slide clip threshold `α` inward to minimize `D_KL(P_α || Q_α)` (matching the true float distribution shape best). Clipping just 6 rare bars shrinks step `Δ` over `3×` and lifts dense-core **`SQNR`** (Signal-to-Quantization-Noise Ratio in `dB`, where every `+6 dB` halves rounding error) by over `5 dB`!",
      callout: "KL-Entropy clipping packs 255 integer buckets around the 98.8% core for >5 dB cleaner motor precision.",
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
      visibleLayers: ["quant"],
      focusHandles: [],
      hudIndices: [3, 2],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-6-asyncvla-reflex",
      kicker: "Real-Time Determinism",
      title: "Broomstick Over Wi-Fi: 4 Pendulums and AsyncVLA Watchdogs",
      body: "Imagine balancing a broomstick over a `200 ms` Wi-Fi blackout: **Python GC** (unpredictable garbage-collection pauses) and **Unbuffered Remote** loops freeze and topple! Compare all **four side-by-side pendulums** (`Py GC`, `Remote`, `AsyncVLA`, `Active`): **AsyncVLA split-compute** sends slow targets `θ_VLM` asynchronously to a **zero-allocation `100 Hz`** (strict `10 ms` tick, pre-allocated C++20/Rust buffers) onboard reflex `u = -K_p(θ - θ_VLM) - K_d θ̇`, backed by a **hardware watchdog** that safely damps/holds if remote updates time out.",
      callout: "Split-compute AsyncVLA keeps local 100 Hz balance upright right across 200 ms wireless dropouts.",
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
      hudIndices: [0, 1, 2, 3],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.48 }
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
        note: "Xavier NX (Volta SM72, legacy JetPack 5.1.8 EOL; $10.5\\,\\text{FP16 TFLOPS} = 21\\,\\text{INT8 TOPS}$, $51.2\\,\\text{GB/s}$) hits its compute cap at $I^*=205$, whereas Orin ($102\\,\\text{GB/s}$) and Thor ($273\\,\\text{GB/s}$) remain DRAM bandwidth-bound [@williams2009roofline].",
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
        note: "VLA-Cache [@vlacache2025] reuses static visual tokens $N_{\\text{vis}}$ by fraction $r$ (alongside $N_{\\text{act}}$ action tokens and KV-cache traffic $B_{\\text{KV}}$), while BitVLA [@bitvla2025] compresses ternary weights down to $b = \\log_2(3) \\approx 1.58\\,\\text{bits}$.",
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
          body: "Step 2 shrank memory bytes per weight. Careless INT8 activation quantization, however, can ruin fine motor actions: 6 extreme outlier channels out of 512 stretch Min-Max step size Δ = (max - min) / 255 wide across empty space (note the histogram uses square-root height scaling so tiny outlier bars remain visible). KL-Entropy calibration, implemented in TensorRT's IInt8EntropyCalibrator2, chooses a tighter clip threshold α* minimizing D_KL(P_α || Q_α) so 255 levels pack densely across the 98.8% core.",
          callout: "Drag Clip α down into [3.2, 7.0] next to recover over 5 dB of dense-core signal-to-quantization-noise ratio.",
          presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: 14.0, controlMode: "async_vla", dropoutMs: 200 },
          visibleLayers: ["quant"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.50, ny: 0.52 }
        }
      ],
      body: "Compressing weights accelerates memory bandwidth, yet quantizing transformer activations carelessly can wreck fine motor precision. Heavy-tailed activations pack `98.8%` of values near zero while six rare outlier bars stretch Min-Max range and coarsen step size `Δ`. Drag purple **Clip α** inward (`3.2 <= α <= 7.0`, matching TensorRT `IInt8EntropyCalibrator2`) to clip those red outliers and boost core `SQNR`.",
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
          body: "Fast average throughput is not enough when controlling an unstable robot like a balancing inverted pendulum: tilt angle grows exponentially (~ e^(ω₀ τ_stall)) during a single 200 ms Python garbage-collection pause or Wi-Fi dropout! Watch all four side-by-side pendulums (Python GC, Unbuffered Remote, AsyncVLA, and your Active Loop): AsyncVLA runs a zero-allocation deterministic 100 Hz onboard reflex alongside a hardware watchdog timeout so θ stays upright across wireless blackouts.",
          callout: "Switch Python GC -> AsyncVLA Split next to keep the Active pendulum upright across the amber dropout band.",
          presetPatch: { view: "control", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "python_gc", dropoutMs: 200 },
          visibleLayers: ["control"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Even a fast quantized model topples a balancing robot if garbage-collection pauses or Wi-Fi blackouts hold stale commands `u_held(t - δ)`. Compare all four side-by-side pendulums (`Py GC`, `Remote`, `AsyncVLA`, and `Active`): **AsyncVLA** decouples slow semantic targets from a zero-allocation `100 Hz` onboard reflex and hardware watchdog. Switch **100 Hz Runtime** to **AsyncVLA Split** to stabilize the purple Active pendulum.",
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
        note: "Unstable inverted-pendulum modes grow exponentially ($e^{\\omega_0 \\tau_{\\text{stall}}}$) when stale held control $u_{\\text{held}}(t - \\delta)$ outlasts natural damping $\\zeta\\omega_0$; AsyncVLA [@asyncvla2026] holds a zero-alloc $100\\,\\text{Hz}$ local reflex across $200\\,\\text{ms}$ dropouts, backed by a hardware watchdog timeout.",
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
        "Unstable inverted-pendulum modes grow as $e^{\\omega_0 \\tau_{\\text{stall}}}$ during Python GC pauses or Wi-Fi blackouts. **AsyncVLA** [@asyncvla2026] decouples slow semantic VLM inference from a deterministic zero-allocation onboard $100\\,\\text{Hz}$ reflex loop (e.g. C++20 or deterministic Rust robotics runtimes like `copper-rs`).",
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
      const { roofBox, quantBox } = computeRoofAndQuantBoxes(g, showRoof, showQuant);
      const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);

      const candidates: DragHandle[] = [];

      if (showRoof) {
        const padL = roofBox.w < 380 ? 28 : 44;
        const padR = roofBox.w < 380 ? 18 : 28;
        const pX = roofBox.x + padL;
        const pW = Math.max(60, roofBox.w - padL - padR);
        const mNorm = clamp((sim.modelParamsB - 0.5) / 13.5, 0, 1);
        const paramHandleX = pX + mNorm * pW;
        const paramHandleY = roofBox.y + roofBox.h - 14;
        candidates.push({
          id: "modelParams",
          x: paramHandleX,
          y: paramHandleY,
          radius: 8,
          label: `${sim.modelParamsB.toFixed(1)}B Params`
        });

        const cX = roofBox.x + roofBox.w * 0.56;
        const cW = Math.max(40, roofBox.w * 0.38);
        const cacheHandleX = cX + clamp(sim.vlaCacheReuse / 0.8, 0, 1) * cW;
        const cacheHandleY = roofBox.y + 20;
        candidates.push({
          id: "cacheReuse",
          x: cacheHandleX,
          y: cacheHandleY,
          radius: 8,
          label: `Cache ${(sim.vlaCacheReuse * 100).toFixed(0)}%`
        });
      }

      if (showQuant) {
        const ql = computeQuantLayout(quantBox);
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
    const ctrlPanels = computeResponsiveTwoPanels(g.innerRect, true, true, {
      pad: 0,
      gap: 10,
      topFrac: 0.42,
      minSideBySideW: 99999
    });
    const topBox = ctrlPanels.left;
    const botBox = ctrlPanels.right;

    const compactPend = topBox.w < 500;
    const labelReserve = compactPend ? 42 : 24;
    const pendCx = topBox.x + topBox.w * 0.82;
    const pendPivotY = topBox.y + topBox.h - 20;
    const rodLen = clamp(pendPivotY - (topBox.y + labelReserve + 10), 22, 68);
    const bobX = pendCx + Math.sin(sim.theta0) * rodLen;
    const bobY = pendPivotY - Math.cos(sim.theta0) * rodLen;

    const tX = botBox.x + (botBox.w < 380 ? 22 : 40);
    const tW = Math.max(60, botBox.w - (botBox.w < 380 ? 34 : 60));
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
        y: botBox.y + botBox.h - 14,
        radius: 8,
        label: `Drop ${sim.dropoutMs.toFixed(0)}ms`
      }
    ].filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: Lab57Sim) {
    const g = computeInnerGeom(ctx.safe);

    if (handleId === "modelParams") {
      const padL = g.innerW < 380 ? 28 : 44;
      const padR = g.innerW < 380 ? 18 : 28;
      const pX = g.innerX + padL;
      const pW = Math.max(60, g.innerW - padL - padR);
      const t = clamp((ctx.x - pX) / pW, 0, 1);
      sim.modelParamsB = Number((0.5 + t * 13.5).toFixed(1));
    } else if (handleId === "cacheReuse") {
      const cX = g.innerX + g.innerW * 0.56;
      const cW = Math.max(40, g.innerW * 0.38);
      const t = clamp((ctx.x - cX) / cW, 0, 1);
      sim.vlaCacheReuse = Number((t * 0.8).toFixed(2));
    } else if (handleId === "clipAlpha") {
      const quant = evaluateActivationQuantizationSweep(sim.clipAlpha);
      const { quantBox } = computeRoofAndQuantBoxes(g, false, true);
      const ql = computeQuantLayout(quantBox);
      const t = clamp((ctx.x - ql.qPlotX) / Math.max(20, ql.qPlotW), 0, 1);
      sim.clipAlpha = Number(
        (0.8 + t * Math.max(0.5, quant.calibration.minMaxAlpha - 0.8)).toFixed(2)
      );
    } else if (handleId === "theta0") {
      const ctrlPanels = computeResponsiveTwoPanels(g.innerRect, true, true, {
        pad: 0,
        gap: 10,
        topFrac: 0.42,
        minSideBySideW: 99999
      });
      const topBox = ctrlPanels.left;
      const pendCx = topBox.x + topBox.w * 0.82;
      const pendPivotY = topBox.y + topBox.h - 20;
      const ang = Math.atan2(ctx.x - pendCx, pendPivotY - ctx.y);
      sim.theta0 = clamp(ang, -0.35, 0.35);
    } else if (handleId === "dropoutMs") {
      const ctrlPanels = computeResponsiveTwoPanels(g.innerRect, true, true, {
        pad: 0,
        gap: 10,
        topFrac: 0.42,
        minSideBySideW: 99999
      });
      const botBox = ctrlPanels.right;
      const tX = botBox.x + (botBox.w < 380 ? 22 : 40);
      const tW = Math.max(60, botBox.w - (botBox.w < 380 ? 34 : 60));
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

      const inner = drawPanelFrame(
        ctx,
        g.x,
        g.y,
        g.w,
        g.h,
        frameTitle,
        frameSub,
        activeRoof.spec.color
      );
      const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(60, inner.w - 4), h: Math.max(60, inner.h - 4) };
      const { roofBox, quantBox } = computeRoofAndQuantBoxes(g, showRoof, showQuant);

      // TOP: Log-Log Roofline Plot
      if (showRoof) {
        drawRoundedBox(ctx, roofBox.x, roofBox.y, roofBox.w, roofBox.h, 10, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        const padL = roofBox.w < 380 ? 28 : 44;
        const padR = roofBox.w < 380 ? 18 : 28;
        const plotX = roofBox.x + padL;
        const plotW = Math.max(60, roofBox.w - padL - padR);
        const plotY = roofBox.y + 32;
        const plotH = Math.max(40, roofBox.h - 60);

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

          // Label ceiling at right (bounded strictly inside roofBox)
          drawPillLabel(ctx, `${ev.spec.shortName} (${ev.peakTops.toFixed(0)}T)`, toRX(iEnd) - 2, toRY(ev.peakTops), {
            align: "right",
            color: ev.spec.color,
            border: isActive ? ev.spec.color : PALETTE.line,
            font: roofBox.w < 380 ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace' : '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
            bounds: roofBox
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
            const badgeX = roofBox.w < 420 ? plotX + plotW * 0.5 : wx;
            const badgeY =
              roofBox.w < 420
                ? roofBox.y + roofBox.h - 32
                : wx > plotX + plotW * 0.42 || wy < plotY + 34
                ? wy + 18
                : wy - 16;
            drawBadge(
              ctx,
              `${ev.bottleneck} · I=${ev.arithmeticIntensity.toFixed(0)} OP/B`,
              badgeX,
              badgeY,
              ev.spec.color,
              { bounds: roofBox }
            );
          }
        }

        // VLA-Cache slider track at top-right of Roofline box (shown when focused or sandbox)
        if (isHandleFocused(state, "cacheReuse")) {
          const cX = roofBox.x + roofBox.w * 0.56;
          const cW = Math.max(40, roofBox.w * 0.38);
          ctx.beginPath();
          ctx.moveTo(cX, roofBox.y + 20);
          ctx.lineTo(cX + cW, roofBox.y + 20);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.stroke();
        }

        // Model size slider track at bottom of Roofline box
        ctx.beginPath();
        ctx.moveTo(plotX, roofBox.y + roofBox.h - 14);
        ctx.lineTo(plotX + plotW, roofBox.y + roofBox.h - 14);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 4;
        ctx.stroke();
      }

      // BOTTOM: 512-Sample Heavy-Tailed Histogram + INT8 SQNR(alpha) Curve
      if (showQuant) {
        const ql = computeQuantLayout(quantBox);
        const { botY, botH, hTitleY, hX, hW, hY, hH, qTitleY, qPlotX, qPlotW, qPlotY, qPlotH } = ql;
        drawRoundedBox(ctx, quantBox.x, botY, quantBox.w, botH, 10, {
          fill: "#ffffff",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        // Histogram + Clip α boundary (left on wide, top on mobile)
        ctx.font = hW < 260 ? '700 9px Inter, ui-sans-serif, sans-serif' : '700 10px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          hW < 260 ? "512-Sample |x| (√height)" : "512-Sample Heavy-Tail |x| (√height)",
          hX,
          hTitleY,
          hW
        );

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
        ctx.font = qPlotW < 260 ? '700 9px Inter, ui-sans-serif, sans-serif' : '700 10px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(
          qPlotW < 280
            ? `SQNR: KL=${quant.klCoreSqnrDb.toFixed(1)}dB vs MM=${quant.minMaxCoreSqnrDb.toFixed(1)}`
            : `Core SQNR(α): KL=${quant.klCoreSqnrDb.toFixed(1)}dB vs MinMax=${quant.minMaxCoreSqnrDb.toFixed(1)}dB`,
          qPlotX,
          qTitleY,
          qPlotW
        );

        ctx.beginPath();
        ctx.moveTo(qPlotX, qPlotY);
        ctx.lineTo(qPlotX, qPlotY + qPlotH);
        ctx.lineTo(qPlotX + qPlotW, qPlotY + qPlotH);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.font = '500 8px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText("45", qPlotX - 4, qPlotY + 6);
        if (qPlotH >= 38) {
          ctx.fillText("25", qPlotX - 4, qPlotY + qPlotH * 0.5 + 3);
        }
        ctx.fillText("5dB", qPlotX - 4, qPlotY + qPlotH + 2);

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
          const py = qPlotY + qPlotH - clamp((pt.coreSqnrDb - 5) / 40, 0, 1) * qPlotH;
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
        const klY = qPlotY + qPlotH - clamp((quant.klCoreSqnrDb - 5) / 40, 0, 1) * qPlotH;
        drawPillLabel(
          ctx,
          `KL Opt α*=${quant.calibration.optimalAlpha.toFixed(1)}`,
          klX - 14,
          klY - 14,
          {
            color: PALETTE.green,
            border: `${PALETTE.green}66`,
            font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
            bounds: { x: qPlotX, y: qPlotY, w: qPlotW, h: qPlotH }
          }
        );
      }

      const handles = this.getHandles!(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "clipAlpha" ? PALETTE.green : PALETTE.blue,
          labelOffsetY: h.id === "clipAlpha" ? 20 : undefined,
          bounds: innerBounds
        });
      }
    } else {
      // VIEW 2: 100 Hz Closed-Loop Inverted Pendulum + AsyncVLA Split-Compute
      const ctrl = simulatePendulumControlLoop({
        mode: controlMode,
        dropoutMs: sim.dropoutMs,
        theta0: sim.theta0
      });

      const inner = drawPanelFrame(
        ctx,
        g.x,
        g.y,
        g.w,
        g.h,
        "100 Hz RK4 Inverted-Pendulum Stabilizer & AsyncVLA Split-Compute",
        `Dropout ${sim.dropoutMs.toFixed(0)} ms · t=${sim.animCursorSec.toFixed(2)}s`,
        PALETTE.green
      );
      const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(60, inner.w - 4), h: Math.max(60, inner.h - 4) };

      const ctrlPanels = computeResponsiveTwoPanels(g.innerRect, true, true, {
        pad: 0,
        gap: 10,
        topFrac: 0.42,
        minSideBySideW: 99999
      });
      const topBox = ctrlPanels.left;
      const botBox = ctrlPanels.right;

      drawRoundedBox(ctx, topBox.x, topBox.y, topBox.w, topBox.h, 10, {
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

      // 4 side-by-side comparison pendulums with reserved top pill zone & bottom dropout badge
      const compactPend = topBox.w < 500;
      const labelReserve = compactPend ? 42 : 24;
      const pivotY = topBox.y + topBox.h - 20;
      const rodLen = clamp(pivotY - (topBox.y + labelReserve + 10), 22, 68);

      const drawPend = (
        cx: number,
        theta: number,
        label: string,
        color: string,
        fell: boolean,
        labelRow = 0
      ) => {
        const bobX = cx + Math.sin(theta) * rodLen;
        const bobY = pivotY - Math.cos(theta) * rodLen;

        ctx.save();
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - 18, pivotY);
        ctx.lineTo(cx + 18, pivotY);
        ctx.stroke();

        ctx.strokeStyle = fell ? PALETTE.red : color;
        ctx.lineWidth = 3.5;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx, pivotY);
        ctx.lineTo(bobX, bobY);
        ctx.stroke();

        ctx.fillStyle = fell ? PALETTE.red : color;
        ctx.beginPath();
        ctx.arc(bobX, bobY, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        drawPillLabel(ctx, label, cx, topBox.y + (compactPend ? 11 + labelRow * 18 : 13), {
          color,
          border: `${color}55`,
          font: compactPend ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace' : '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: topBox
        });
      };

      drawPend(
        topBox.x + topBox.w * 0.15,
        ctrl.pythonGc.thetas[sampleIdx],
        compactPend ? "Py GC" : "Python GC",
        PALETTE.red,
        ctrl.pythonGc.fellOver,
        0
      );
      drawPend(
        topBox.x + topBox.w * 0.37,
        ctrl.unbufferedRemote.thetas[sampleIdx],
        compactPend ? "Remote" : "Unbuffered Remote",
        PALETTE.orange,
        ctrl.unbufferedRemote.fellOver,
        1
      );
      drawPend(
        topBox.x + topBox.w * 0.60,
        ctrl.asyncVla.thetas[sampleIdx],
        compactPend ? "AsyncVLA" : "AsyncVLA 100Hz",
        PALETTE.green,
        ctrl.asyncVla.fellOver,
        0
      );
      drawPend(
        topBox.x + topBox.w * 0.82,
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
          topBox.x + topBox.w * 0.5,
          topBox.y + topBox.h - 10,
          PALETTE.amber,
          { maxWidth: Math.max(120, topBox.w - 12), bounds: topBox }
        );
      }

      // Bottom: RK4 Angle Trajectory Plot theta(t)
      drawRoundedBox(ctx, botBox.x, botBox.y, botBox.w, botBox.h, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const tX = botBox.x + (botBox.w < 380 ? 30 : 44);
      const tW = Math.max(60, botBox.w - (botBox.w < 380 ? 42 : 64));
      const tY = botBox.y + 16;
      const tH = Math.max(40, botBox.h - 36);
      const midY = tY + tH * 0.5;
      const yScale = tH * 0.44; // maps +-1.6 rad
      const toPX = (t: number) => tX + (t / 3.6) * tW;
      const toPY = (th: number) => midY - clamp(th / 1.6, -1, 1) * yScale;

      ctx.font = '500 8px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("+1.6", tX - 4, midY - yScale + 4);
      if (tH >= 44) {
        ctx.fillText("0", tX - 4, midY + 3);
      }
      ctx.fillText("-1.6", tX - 4, midY + yScale + 2);

      // Wi-Fi dropout shading
      const dX1 = toPX(ctrl.dropoutStartSec);
      const dX2 = toPX(ctrl.dropoutEndSec);
      drawRoundedBox(ctx, dX1, tY, Math.max(4, dX2 - dX1), tH, 4, {
        fill: "rgba(237, 161, 0, 0.14)",
        stroke: PALETTE.amber,
        lineWidth: 1.2,
        dash: [4, 3]
      });
      drawPillLabel(ctx, `Dropout (${sim.dropoutMs.toFixed(0)}ms)`, (dX1 + dX2) * 0.5, tY + 11, {
        color: PALETTE.amber,
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        bounds: botBox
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
        tY + tH - 11,
        PALETTE.red,
        { bounds: botBox }
      );
      drawBadge(
        ctx,
        tightLegend ? "Remote" : "Unbuffered Remote",
        tightLegend ? tX + tW * 0.48 : tX + 188,
        tY + tH - 11,
        PALETTE.orange,
        { bounds: botBox }
      );
      drawBadge(
        ctx,
        tightLegend ? "AsyncVLA" : "AsyncVLA 100Hz Reflex",
        tightLegend ? tX + tW * 0.82 : tX + tW - 84,
        tY + tH - 11,
        PALETTE.green,
        { bounds: botBox }
      );

      const handles = this.getHandles!(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "dropoutMs" ? PALETTE.amber : PALETTE.purple,
          bounds: innerBounds
        });
      }
    }
  }
};
