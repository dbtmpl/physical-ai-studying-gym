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
      body: "Running a 3-billion-parameter Vision-Language-Action (**VLA**) policy at `50+ Hz` directly onboard a mobile robot eliminates fragile cloud Wi-Fi round-trips. Every single control tick, however, must haul billions of neural weights out of onboard **DRAM** (measured in gigabytes per second, `GB/s`) into the GPU cores (**Jetson Xavier NX**, **Orin Nano Super**, or **Jetson Thor**).\n\nBecause one live robot processes **batch size 1** (one camera observation at a time), each loaded weight byte gets multiplied only a handful of times before the next layer arrives. On screen right now, that single-batch workload sits on the sloped left side of the hardware chart, proving that memory bandwidth (`GB/s`) bottlenecks edge speed long before raw compute math (`TFLOPS`) ever saturates. Next, we learn how to read the Roofline chart quantitatively.",
      callout:
        "Single-batch robot inference is DRAM bandwidth-bound: memory GB/s limits control rate long before peak math speed.",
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
      body: "Slide 1 showed single-batch robot policies stalling on memory fetches. On this **log-log Roofline** chart, the horizontal axis is **arithmetic intensity** $I$ (operations performed per byte loaded from DRAM, `OP/B`), and the vertical axis is attainable throughput $P_{\\text{att}} = \\min(P_{\\text{peak}},\\; I \\cdot BW_{\\text{mem}})$. The sloped left ceiling is the DRAM bandwidth wall, the flat upper ceiling is peak compute, and their corner is the **ridge point** $I^* = P_{\\text{peak}} / BW_{\\text{mem}}$.\n\nTwo hardware details stand out on screen. First, **OOM** (Out of Memory) occurs whenever model weights exceed available onboard RAM. Second, switching **Xavier NX** (`Volta SM72`) from `16`-bit floats (`10.5 FP16 TFLOPS`) to `8`-bit integers doubles throughput (`21 INT8 TOPS`) because narrower integer units pack twice as many ops per cycle. Whenever your workload sits left of ridge point $I^*$, shrinking memory traffic is the fastest path to higher Hz. Next, we apply software compression to break that wall.",
      callout:
        "Left of ridge point I*, only wider DRAM bandwidth or fewer weight bytes per tick can raise attainable control Hz.",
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
      body: "Slide 2 showed that bandwidth-bound inference stalls on moving weight bytes across DRAM. You do not always need a heavier GPU board to run faster: software compression shrinks both memory traffic and redundant compute. Standard formats cost `FP16 = 2` bytes, `INT8 = 1` byte, and `FP4 = 0.5` bytes per weight. **BitVLA** restricts weights to three ternary states $\\{-1, 0, +1\\}$, requiring only $\\log_2(3) \\approx 1.58$ bits (`~0.2` bytes), slashing DRAM weight traffic by roughly `5x` over `INT8`!\n\nOn the compute side, **VLA-Cache** notices that most background pixels stay static from one `50 Hz` frame to the next. Reusing a fraction $r$ of unchanged visual tokens ($N_{\\text{vis}}(1-r)$ active tokens alongside action tokens $N_{\\text{act}}$ and `KV-cache` traffic $B_{\\text{KV}}$) cuts prefill FLOPs dramatically, pushing **Orin Nano Super** cleanly past `50 Hz`. Next, we inspect why careless `INT8` activation quantization breaks motor precision.",
      callout:
        "BitVLA slashes DRAM weight bytes ~5x while VLA-Cache skips static background visual tokens to accelerate Orin past 50 Hz.",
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
      body: "Slide 3 compressed weights to slash DRAM reads. Quantizing transformer **activations** to `INT8` (`255` integer buckets spaced by step size $\\Delta = (\\alpha_{\\max} - \\alpha_{\\min})/255$) introduces a classic numerical trap. Look at the `512`-sample activation histogram on screen (bar heights use square-root scaling so tiny outlier bars stay visible beside the tall dense center).\n\nNotice how `506` of the `512` values (`98.8%` dense core) huddle tightly near zero, while just `6` extreme red outlier channels spike far out to the right. Naive **Min-Max** calibration stretches the `255` integer buckets all the way across empty space just to cover those `6` rare spikes. That bloats step size $\\Delta$ and injects severe rounding jitter into the dense core that controls fine robot joints. Next, we fix this using KL-entropy clipping.",
      callout:
        "Just six rare outlier channels stretch naive Min-Max INT8 buckets across empty space, coarsening precision on 98.8% of values.",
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
      body: "Slide 4 showed `6` extreme outlier bars wrecking Min-Max `INT8` resolution across `506` dense core activations. Edge compilers such as TensorRT (`IInt8EntropyCalibrator2`) solve this with **KL-Entropy calibration**: instead of matching the extreme max, they search for a tighter clipping threshold $\\alpha^*$ that minimizes Kullback-Leibler divergence $D_{\\text{KL}}(P_\\alpha \\parallel Q_\\alpha)$ between the true floating-point histogram and its quantized approximation.\n\nLook at what happens on screen once the purple clip bar slides inward: clipping just those `6` rare outliers shrinks quantization step $\\Delta$ by more than `3x`. We measure fidelity via **Signal-to-Quantization-Noise Ratio (SQNR)** in decibels (`dB`, where every `+6 dB` cuts rounding error in half), gaining over `5 dB` across the `98.8%` core. Next, we turn from average throughput to hard real-time timing determinism.",
      callout:
        "KL-Entropy clipping sacrifices six rare outliers to pack 255 integer levels tightly around the dense core, boosting SQNR by over 5 dB.",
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
      body: "Imagine balancing a broomstick upright on your palm while closing your eyes for `200 ms` whenever Wi-Fi blinks. Even a `50 Hz` average policy topples an unstable balancing robot if a single **Python garbage-collection (GC)** pause or wireless dropout stalls motor updates. Compare all **four side-by-side pendulums** now on screen (`Py GC`, `Remote`, `AsyncVLA`, and your `Active` loop): tilt error grows exponentially ($\\sim e^{\\omega_0 \\tau_{\\text{stall}}}$) during stalls, causing both Python GC and unbuffered remote loops to fall.\n\n**AsyncVLA split-compute** prevents that crash cleanly: slow semantic targets $\\theta_{\\text{VLM}}$ stream asynchronously to a **zero-allocation `100 Hz`** onboard reflex written in C++20 or Rust (`10 ms` deterministic ticks with pre-allocated memory), computing $u = -K_p(\\theta - \\theta_{\\text{VLM}}) - K_d\\dot{\\theta}$ backed by a **hardware watchdog** timeout that safely holds stability across wireless blackouts. Next, you will engineer every layer interactively.",
      callout:
        "AsyncVLA pairs slow offboard semantics with a zero-allocation 100 Hz local reflex so unstable robots stay upright across 200 ms dropouts.",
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
      body: "Designing a sleek VLA architecture on paper is only half the story; now let us test what actually runs on embedded robot silicon. On screen right now, a `3B FP16` VLA runs on legacy **Xavier NX** (`51.2 GB/s` DRAM bandwidth), sitting squarely on the sloped left memory wall with sluggish single-batch control Hz.\n\nBecause single-robot inference processes one frame at a time, memory bandwidth (`GB/s`) governs attainable speed $I \\cdot BW_{\\text{mem}}$. Upgrade the **Jetson Target** hardware to a higher-bandwidth embedded board to lift the sloped DRAM wall and multiply attainable control frequency (and drag **VLA Parameters** along the log-log Roofline to check where `OOM` occurs).",
      tryPrompt:
        "Upgrade the embedded **Jetson Target** to a higher-bandwidth board to lift the DRAM memory ceiling and multiply control Hz, and test how parameter scale moves along the Roofline.",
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
        prompt: "Lift the DRAM memory ceiling and multiply single-batch VLA control Hz by upgrading to a higher-bandwidth Jetson board.",
        hint: "Select a newer Jetson target with higher GB/s memory bandwidth (such as Orin Nano Super or Jetson Thor) and watch the sloped Roofline wall rise.",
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
        "You just demonstrated the hardware memory wall governing single-batch embodied AI. Moving from `51.2 GB/s` Xavier NX to `102 GB/s` Orin Nano Super or `273 GB/s` Jetson Thor raised the sloped bandwidth ceiling $I \\cdot BW_{\\text{mem}}$, immediately multiplying attainable control Hz even though raw compute FLOPS sat far above the active operating dot.",
      takeaway:
        "Single-batch VLA control is DRAM bandwidth-bound on Xavier NX and Orin, making memory bandwidth GB/s the primary hardware limit.",
      formalization: {
        label: "Roofline Attainable Throughput & Ridge Point",
        formula:
          "P_{\\text{att}} = \\min\\!\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{mem}}\\right), \\qquad I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{mem}}}",
        note: "Xavier NX (Volta SM72, legacy JetPack 5.1.8 EOL; $10.5\\,\\text{FP16 TFLOPS} = 21\\,\\text{INT8 TOPS}$, $51.2\\,\\text{GB/s}$) hits its compute cap at $I^*=205$, whereas Orin ($102\\,\\text{GB/s}$) and Thor ($273\\,\\text{GB/s}$) remain DRAM bandwidth-bound.",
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
          body: "Step 1 lifted control rate by swapping to faster Jetson hardware. Often, however, the edge computer is already bolted onto your robot arm and cannot be replaced. Software compression attacks the exact same memory wall without changing silicon.\n\nCompressing weights from `INT8` down to `1.58`-bit ternary **BitVLA** moves roughly `5x` fewer bytes across DRAM per tick, while **VLA-Cache** reuses static background visual tokens across frames to slash redundant prefill compute. Next, apply those software levers to accelerate a `3B` VLA on Orin Nano Super.",
          callout:
            "Ternary BitVLA weights and VLA-Cache visual token reuse accelerate fixed edge boards by cutting both DRAM traffic and prefill work.",
          presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 0, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
          visibleLayers: ["roofline"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, **Orin Nano Super** runs a `3B` VLA in standard `INT8` with zero visual token caching, still stalling on memory bandwidth and heavy frame-by-frame prefill. Remember that shrinking weight bitwidth cuts total weight bytes streamed per tick, while reusing unchanging background patches trims prefill FLOPs.\n\nAccelerate this fixed Orin Nano Super board past the bandwidth bottleneck by adopting ternary weight compression or strong static-background visual token caching.",
      tryPrompt:
        "Break past Orin Nano Super's memory and prefill wall using ternary weight compression or high visual token reuse, and watch attainable control Hz climb.",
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
        prompt: "Accelerate the `3B` VLA on Orin Nano Super using ultra-low-bit ternary weights or heavy visual token reuse.",
        hint: "Switch Weight Precision to BitVLA 1.58b or raise the VLA-Cache Reuse slider into the upper half of its range while watching control Hz jump.",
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
        "You just unlocked fast onboard control on affordable embedded hardware without touching the silicon. Ternary BitVLA weights slashed the bytes streamed over the `102 GB/s` bus by ~`5x`, while VLA-Cache eliminated redundant attention work across unchanging background camera patches, lifting effective frame rates cleanly into real-time robotics territory.",
      takeaway:
        "Combining 1.58-bit ternary BitVLA weights with VLA-Cache token reuse breaks both DRAM bandwidth and prefill compute limits.",
      formalization: {
        label: "Effective Intensity with BitVLA & VLA-Cache",
        formula:
          "I = \\frac{2 N_{\\text{params}}\\big(N_{\\text{vis}}(1-r) + N_{\\text{act}}\\big)}{N_{\\text{params}}\\cdot\\frac{b}{8} + B_{\\text{KV}}}",
        note: "VLA-Cache reuses static visual tokens $N_{\\text{vis}}$ by fraction $r$ (alongside $N_{\\text{act}}$ action tokens and KV-cache traffic $B_{\\text{KV}}$), while BitVLA compresses ternary weights down to $b = \\log_2(3) \\approx 1.58\\,\\text{bits}$.",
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
          body: "Step 2 shrank memory traffic using low-bit weights. Now we inspect the `512`-sample activation histogram to solve the next numerical hurdle: quantizing heavy-tailed neural activations to `INT8` without destroying fine motor precision.\n\nNotice the `6` extreme red outlier channels sticking far right (displayed with square-root bar height so tiny bars stay readable). Naive Min-Max scaling stretches step size $\\Delta = (\\alpha_{\\max} - \\alpha_{\\min})/255$ across empty gaps to include them. TensorRT's **KL-Entropy calibration** (`IInt8EntropyCalibrator2`) slides clip threshold $\\alpha$ inward to minimize $D_{\\text{KL}}(P_\\alpha \\parallel Q_\\alpha)$, packing all `255` integer levels densely across the `98.8%` core.",
          callout:
            "Sacrificing six rare outlier channels tightens INT8 step size by over 3x, recovering more than 5 dB of dense-core SQNR.",
          presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: 14.0, controlMode: "async_vla", dropoutMs: 200 },
          visibleLayers: ["quant"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.50, ny: 0.52 }
        }
      ],
      body: "On screen right now, the purple clipping threshold starts all the way out at naive Min-Max scaling (`18.0`), wasting most of the `255` integer buckets on empty space between the dense activation core and `6` rare outlier bars. Check the inspector readout showing how low dense-core **SQNR** sits under Min-Max scaling.\n\nFind the **KL-optimal clipping zone** by sliding the purple clip threshold inward to clip those rare red outlier channels without chopping into the dense core, boosting core **SQNR** by more than `5 dB`, then complete the Concept Check.",
      tryPrompt:
        "Slide the purple **Clip Threshold** $\\alpha$ inward out of the naive Min-Max tail into the KL-optimal zone that clips rare outliers and boosts dense-core **SQNR** by over `5 dB`, then complete the Concept Check.",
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
        prompt: "Place the INT8 clip threshold inside the KL-optimal band so rare outliers are clipped and dense-core SQNR rises by more than `5 dB` over Min-Max.",
        hint: "Pull the purple Clip α handle leftward past the six isolated red outlier bars, stopping outside the tall dense bell near zero where core SQNR peaks.",
        check: (sim) => sim.clipAlpha >= 3.2 && sim.clipAlpha <= 7.0,
        progressText: (sim) => {
          const q = evaluateActivationQuantizationSweep(sim.clipAlpha);
          return `Clip α = ${sim.clipAlpha.toFixed(1)} · Core SQNR = ${q.userCoreSqnrDb.toFixed(1)} dB (MinMax ${q.minMaxCoreSqnrDb.toFixed(1)} dB)`;
        },
        insight:
          "Clipping six extreme outlier channels shrinks the INT8 quantization step Δ by >3×, cutting rounding noise across 98.8% of activations."
      },
      whyExplanation:
        "You just reproduced TensorRT's entropy calibration tradeoff visually. Clipping just `6` extreme tail values shrank the `INT8` bucket width $\\Delta$ more than threefold, slashing rounding error across the `506` activations (`98.8%` core) that carry almost all motor control information and lifting core SQNR by over `5 dB`.",
      microCheck: {
        question:
          "A heavy-tailed VLA activation tensor has `506` values packed near zero and `6` extreme outlier values far out in the tail. Why does KL-Entropy calibration (`IInt8EntropyCalibrator2`) preserve motor accuracy far better than Min-Max scaling?",
        options: [
          "By clipping the rare extreme outliers at a tighter threshold $\\alpha^*$, it shrinks step size $\\Delta$ across all `255` bins and slashes rounding MSE across the `98.8%` dense core.",
          "It secretly runs all activations in `FP32` inside integer tensor cores.",
          "It drops all negative activation values so only positive numbers need quantization.",
          "It doubles onboard LPDDR5 memory bandwidth automatically during inference."
        ],
        correctIndex: 0,
        hint: "Compare how finely `255` uniform integer buckets divide the dense central bell when $\\alpha = 18$ versus when $\\alpha$ hugs the core.",
        explanation:
          "Min-Max wastes over two-thirds of its `255` discrete levels spanning empty space between the dense core and a few rare outliers; KL-Entropy trades tiny saturation error on `6` samples for `> 3x` finer precision everywhere else."
      },
      takeaway:
        "KL-Entropy calibration clips rare activation outliers to tighten the INT8 step Δ, boosting dense-core SQNR by over 5 dB.",
      formalization: {
        label: "Affine INT8 Quantization & KL-Entropy Calibration",
        formula:
          "\\Delta = \\frac{\\alpha_{\\max} - \\alpha_{\\min}}{255}, \\qquad \\alpha^* = \\arg\\min_\\alpha D_{\\text{KL}}(P_\\alpha \\,\\|\\, Q_\\alpha), \\qquad \\text{SQNR}_{\\text{dB}} = 10\\log_{10}\\!\\left(\\frac{\\sum x_i^2}{\\sum (x_i - \\hat{x}_i)^2}\\right)",
        note: "Minimizing $D_{\\text{KL}}(P_\\alpha \\,\\|\\, Q_\\alpha)$ trades negligible tail clipping for far finer resolution across $98.8\\%$ of dense activations.",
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
          body: "Steps 1 through 3 maximized average control Hz and INT8 numerical fidelity. On an unstable system like a balancing inverted pendulum, however, *average* speed is meaningless if **tail latency** spikes: during a single `200 ms` Python garbage-collection pause or Wi-Fi dropout, tilt angle grows exponentially ($\\sim e^{\\omega_0 \\tau_{\\text{stall}}}$) while stale commands $u_{\\text{held}}(t - \\delta)$ stay frozen.\n\nLook at all four side-by-side pendulums now on screen (`Python GC`, `Unbuffered Remote`, `AsyncVLA`, and your `Active` loop). **AsyncVLA** bridges wireless blackouts by running a zero-allocation `100 Hz` onboard C++20/Rust reflex plus a hardware watchdog timeout. Next, stabilize your Active pendulum across the dropout.",
          callout:
            "On unstable dynamics, tail latency kills: split-compute AsyncVLA keeps a deterministic 100 Hz onboard reflex upright across 200 ms blackouts.",
          presetPatch: { view: "control", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "python_gc", dropoutMs: 200 },
          visibleLayers: ["control"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Watch the four side-by-side balancing pendulums on screen right now: your purple **Active** loop is running under synchronous **Python GC**, so unpredictable garbage-collection stalls and the `200 ms` amber Wi-Fi dropout band let tilt diverge exponentially until the pendulum falls.\n\nSwitch the **100 Hz Runtime** architecture to the split-compute design that decouples slow offboard semantics from a deterministic zero-allocation onboard reflex so the Active pendulum stays cleanly upright right through the wireless dropout (and test wider **Wi-Fi Dropout** durations to see its resilience).",
      tryPrompt:
        "Stabilize the purple **Active** pendulum across the `200 ms` amber dropout band by selecting the split-compute runtime architecture, then stress-test wider **Wi-Fi Dropout** durations.",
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
        prompt: "Keep the Active inverted pendulum upright across the wireless dropout using split-compute asynchronous control.",
        hint: "Change the 100 Hz Runtime selector from Python GC to AsyncVLA Split so a deterministic onboard reflex stabilizes the pendulum during remote blackouts.",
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
          return `Runtime: ${mode} · Max Latency ${ctrl.active.maxLatencyMs.toFixed(1)} ms · ${ctrl.active.stabilized ? "STABLE ✓" : "FALLEN"}`;
        },
        insight:
          "AsyncVLA decouples slow offboard semantics from a deterministic 100 Hz onboard reflex, holding stability even when Wi-Fi drops out."
      },
      whyExplanation:
        "You just experienced why real-time robotics separates semantic inference from hard real-time stabilization. Handing stabilization to a zero-allocation `100 Hz` onboard reflex kept worst-case loop latency strictly bounded at `10 ms`, preventing the inverted pendulum's exponential divergence mode $e^{\\omega_0 \\tau_{\\text{stall}}}$ from ever blowing up during wireless dropouts or interpreter stalls.",
      takeaway:
        "Decoupling offboard semantic VLAs from a zero-alloc 100 Hz onboard reflex prevents GC pauses and Wi-Fi dropouts from toppling unstable systems.",
      formalization: {
        label: "Split-Compute 100 Hz Reflex Stabilization",
        formula:
          "\\ddot{\\theta} = \\frac{g}{L}\\sin\\theta - \\zeta\\omega_0\\dot{\\theta} + u_{\\text{held}}(t - \\delta), \\qquad u_{\\text{AsyncVLA}} = -K_p(\\theta - \\theta_{\\text{VLM}}) - K_d\\dot{\\theta}",
        note: "Unstable inverted-pendulum modes grow exponentially ($e^{\\omega_0 \\tau_{\\text{stall}}}$) when stale held control $u_{\\text{held}}(t - \\delta)$ outlasts natural damping $\\zeta\\omega_0$; AsyncVLA holds a zero-alloc $100\\,\\text{Hz}$ local reflex across $200\\,\\text{ms}$ dropouts, backed by a hardware watchdog timeout.",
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
        "An embedded robot runs batch-size-1 VLA inference on Jetson Orin Nano Super. Why does doubling DRAM memory bandwidth (`GB/s`) boost control Hz far more than doubling peak `TFLOPS`?",
      options: [
        "Because batch-size-1 transformers execute zero floating-point multiplications.",
        "Because arithmetic intensity $I$ lies left of ridge point $I^*$ on the sloped memory wall, where streaming weights from DRAM bounds speed ($I \\cdot BW_{\\text{mem}} < P_{\\text{peak}}$).",
        "Because peak `TFLOPS` specifications only apply to audio models.",
        "Because wireless dropouts scale inversely with GPU clock frequency."
      ],
      correctIndex: 1,
      hint: "Compare single-batch arithmetic intensity $I$ against the Roofline ridge point $I^* = P_{\\text{peak}} / BW_{\\text{mem}}$.",
      explanation:
        "At batch size `1`, every weight byte fetched from DRAM performs very few multiply-adds, placing VLA decoding firmly on the sloped memory-bandwidth wall rather than the flat compute ceiling.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "FP16", modelParamsB: 3.0, vlaCacheReuse: 0, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["roofline"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab57-q2",
      kicker: "Concept Check",
      title: "How BitVLA Breaks the DRAM Bandwidth Wall",
      question:
        "How does compressing a `3B` VLA from `INT8` (`8` bits per weight) to ternary **BitVLA** (`1.58` bits per weight) speed up control on a memory-bound Jetson board?",
      options: [
        "It moves neural matrix multiplication off the GPU onto a single CPU thread.",
        "It deletes all camera tokens from the VLM input sequence.",
        "It cuts DRAM weight bytes transferred per forward pass by roughly `5x`, lifting attainable memory-bound control Hz directly.",
        "It doubles the physical length of the balancing pendulum."
      ],
      correctIndex: 2,
      hint: "Divide `8` bits by `1.58` bits to see how much less memory traffic crosses the LPDDR5 bus each tick.",
      explanation:
        "Packing weights into ternary $\\{-1, 0, +1\\}$ states slashes weight bytes read from DRAM by ~`5x`, directly multiplying single-batch control rate on bandwidth-bound boards.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "BitVLA", modelParamsB: 3.0, vlaCacheReuse: 0, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["roofline"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab57-q3",
      kicker: "Concept Check",
      title: "Effect of VLA-Cache Token Reuse",
      question:
        "When **VLA-Cache** reuses static background camera patches by fraction $r = 50\\%$ across consecutive frames, what term changes inside the Roofline workload?",
      options: [
        "Weight bitwidth $b$ increases automatically to `FP32`.",
        "Physical DRAM bus bandwidth $BW_{\\text{mem}}$ doubles on the circuit board.",
        "Gravitational acceleration $g$ drops by half during wireless dropouts.",
        "Active visual tokens $N_{\\text{vis}}(1 - r)$ drop by half, cutting redundant prefill FLOPs and lowering per-tick latency."
      ],
      correctIndex: 3,
      hint: "Inspect how $(1 - r)$ scales active visual tokens in the Roofline arithmetic intensity numerator.",
      explanation:
        "Reusing unchanged background visual tokens skips half of the redundant vision-encoder and prefill work while keeping fresh attention focused on moving hands and objects.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["roofline"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab57-q4",
      kicker: "Concept Check",
      title: "Why Clipping Rare Outliers Improves Core SQNR",
      question:
        "In a `512`-sample activation tensor where `506` values sit near zero and `6` extreme outliers spike far right, why does pulling clip threshold $\\alpha$ inward raise dense-core **SQNR** by over `5 dB`?",
      options: [
        "Clipping those `6` rare outliers shrinks the `INT8` step size $\\Delta = (\\alpha_{\\max} - \\alpha_{\\min})/255$ by more than `3x`, sharply cutting rounding MSE on the `98.8%` core.",
        "Clipping removes all negative activations so sign bits are no longer needed.",
        "Lowering $\\alpha$ widens quantization step $\\Delta$ to span empty histogram gaps.",
        "Tightening $\\alpha$ eliminates Wi-Fi packet loss during remote control."
      ],
      correctIndex: 0,
      hint: "Compare the bucket spacing of `255` integer levels under $\\alpha = 18.0$ versus $\\alpha = 5.0$.",
      explanation:
        "Trading tiny saturation error on `6` extreme outlier bars concentrates all `255` integer levels across the `98.8%` core, slashing rounding noise and lifting SQNR by over `5 dB`.",
      presetPatch: { view: "roofline", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: 5.0, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["quant"],
      camera: { scale: 1.06, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab57-q5",
      kicker: "Concept Check",
      title: "Why Average Hz Fails Without Real-Time Determinism",
      question:
        "Why does **AsyncVLA** split-compute keep an inverted pendulum upright across a `200 ms` Wi-Fi blackout while a synchronous **Python GC** loop crashes even if its average Hz looks fast?",
      options: [
        "AsyncVLA disables gravity electronically whenever wireless packets drop.",
        "Unstable tilt grows exponentially ($e^{\\omega_0 \\tau_{\\text{stall}}}$) during stalls; AsyncVLA runs a zero-allocation `100 Hz` onboard reflex independently of cloud latency or GC pauses.",
        "Python garbage collection automatically doubles motor voltage during dropouts.",
        "Cloud Wi-Fi round-trips always have lower tail latency than local C++ loops."
      ],
      correctIndex: 1,
      hint: "Compare worst-case stall duration against the exponential divergence rate of an inverted pendulum.",
      explanation:
        "Hard real-time stability depends on worst-case tail latency rather than mean Hz. Keeping a zero-allocation `100 Hz` reflex loop locally on the robot bridges slow or interrupted semantic updates cleanly.",
      presetPatch: { view: "control", hardwareId: "orin_nano_super", precision: "INT8", modelParamsB: 3.0, vlaCacheReuse: 50, clipAlpha: DEFAULT_KL_ALPHA, controlMode: "async_vla", dropoutMs: 200 },
      visibleLayers: ["control"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-57-intro-1",
      slideId: "intro-1-edge-challenge",
      title: "Single-Batch GEMV Memory Bottleneck in Embedded VLA Decoding",
      category: "systems",
      markdown:
        "In matrix-vector multiplication $y = W x$ at batch size $B = 1$, a weight matrix $W \\in \\mathbb{R}^{d \\times d}$ requires reading $b\\,d^2 / 8$ bytes from DRAM to execute only $2 d^2$ floating-point operations. Arithmetic intensity collapses to $I = 16 / b$ (`8 OP/B` in `FP16`, `16 OP/B` in `INT8`), sitting far left of every modern GPU's Roofline ridge point ($I^* > 200$) and making LPDDR5 bandwidth the hard speed ceiling [@williams2009roofline].",
      formula: "I_{\\text{GEMV}}(B=1) = \\frac{2 d^2}{d^2 \\cdot (b/8)} = \\frac{16}{b} \\ll I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{mem}}}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-57-intro-2",
      slideId: "intro-2-roofline-axes",
      title: "Log-Log Roofline Model and Ridge Point Scaling Across Jetson Generations",
      category: "systems",
      markdown:
        "The **Roofline model** [@williams2009roofline] plots $\\log P_{\\text{att}} = \\min(\\log P_{\\text{peak}},\\; \\log I + \\log BW_{\\text{mem}})$. Across NVIDIA Jetson generations, compute (`TFLOPS`) scaled much faster than DRAM bandwidth (`GB/s`), pushing ridge point $I^*$ steadily rightward from Xavier NX (`51.2 GB/s`) through Orin Nano Super (`102 GB/s`) to Blackwell Jetson Thor (`273 GB/s`, `2070 FP4 TFLOPS`).",
      formula: "P_{\\text{att}}(I) = \\min\\!\\left(P_{\\text{peak}},\\; I \\cdot BW_{\\text{mem}}\\right), \\qquad I^* = \\frac{P_{\\text{peak}}}{BW_{\\text{mem}}}",
      citations: ["williams2009roofline", "dao2022flashattn"]
    },
    {
      id: "dd-57-intro-3",
      slideId: "intro-3-bitvla-cache",
      title: "Ternary BitVLA Information Density and Static Patch Reuse",
      category: "architecture",
      markdown:
        "Packing weights into ternary values $\\{-1, 0, +1\\}$ (**BitVLA** [@bitvla2025]) achieves theoretical entropy $\\log_2(3) \\approx 1.585\\,\\text{bits/weight}$ (packed as `5` trits per `8`-bit byte at `1.6` bits), slashing DRAM reads ~`5x` below `INT8` while replacing floating multiplies with signed additions. Simultaneously, **VLA-Cache** [@vlacache2025] measures cosine similarity between consecutive patch embeddings and reuses cached KV pairs for unchanged background regions.",
      formula: "b_{\\text{ternary}} = \\log_2(3) \\approx 1.585\\,\\text{bits}, \\qquad N_{\\text{vis}}^{\\text{active}} = (1 - r)\\,N_{\\text{vis}}",
      citations: ["bitvla2025", "vlacache2025"]
    },
    {
      id: "dd-57-intro-4",
      slideId: "intro-4-int8-outliers",
      title: "Emergent Outlier Channels and Uniform Quantization Noise Scaling",
      category: "theory",
      markdown:
        "In transformer MLPs and attention projections, a handful of channels (`~1%`) exhibit systematic high-magnitude spikes (`5x` to `20x` larger than the dense core). Uniform quantization noise variance scales as $\\Delta^2 / 12$, where $\\Delta = (\\alpha_{\\max} - \\alpha_{\\min}) / 255$. Allowing `6` rare outliers to triple $\\alpha_{\\max}$ multiplies rounding noise variance across all `506` core activations by $9\\times$ (`-9.5 dB` SQNR loss) [@bitvla2025].",
      formula: "\\mathbb{E}\\!\\left[(x - \\hat{x})^2\\right] \\approx \\frac{\\Delta^2}{12}, \\qquad \\Delta = \\frac{\\alpha_{\\max} - \\alpha_{\\min}}{255}",
      citations: ["bitvla2025", "bishop2006prml"]
    },
    {
      id: "dd-57-intro-5",
      slideId: "intro-5-kl-sqnr",
      title: "KL-Divergence Optimal Clipping (TensorRT IInt8EntropyCalibrator2)",
      category: "theory",
      markdown:
        "Choosing clipping threshold $\\alpha$ balances two competing errors: **clipping error** on values $|x| > \\alpha$ and **rounding error** $\\Delta^2/12$ on values $|x| \\le \\alpha$. TensorRT's `IInt8EntropyCalibrator2` histograms floating activations $P$ into `2048` fine bins, folds clipped tails into the boundary bin, merges into `128` symmetric quantized buckets $Q_\\alpha$, and picks $\\alpha^* = \\arg\\min_\\alpha D_{\\text{KL}}(P_\\alpha \\parallel Q_\\alpha)$ [@bishop2006prml; @bitvla2025].",
      formula: "\\alpha^* = \\arg\\min_{\\alpha} \\sum_i P_\\alpha(i)\\ln\\frac{P_\\alpha(i)}{Q_\\alpha(i)}, \\qquad \\text{SQNR}_{\\text{dB}} = 10\\log_{10}\\!\\left(\\frac{\\sum x_i^2}{\\sum (x_i - \\hat{x}_i)^2}\\right)",
      citations: ["bishop2006prml", "bitvla2025"]
    },
    {
      id: "dd-57-intro-6",
      slideId: "intro-6-asyncvla-reflex",
      title: "Exponential Divergence of Unstable Plants Under Control Stalls",
      category: "theory",
      markdown:
        "Linearizing an inverted pendulum around upright equilibrium $\\theta = 0$ gives $\\ddot{\\theta} = \\omega_0^2 \\theta$ with natural instability rate $\\omega_0 = \\sqrt{g/L}$. During a pause $\\tau_{\\text{stall}}$ (from Python GC or Wi-Fi dropout) where feedback freezes at stale $u_{\\text{held}}$, tilt error amplifies by $\\cosh(\\omega_0 \\tau_{\\text{stall}}) \\approx \\frac{1}{2}e^{\\omega_0 \\tau_{\\text{stall}}}$. Once $\\theta$ crosses actuator saturation, no delayed cloud update can recover it [@asyncvla2026].",
      formula: "\\theta(t + \\tau_{\\text{stall}}) \\approx \\theta(t)\\cosh(\\omega_0 \\tau_{\\text{stall}}) + \\frac{\\dot{\\theta}(t)}{\\omega_0}\\sinh(\\omega_0 \\tau_{\\text{stall}}), \\qquad \\omega_0 = \\sqrt{\\frac{g}{L}}",
      citations: ["asyncvla2026"]
    },
    {
      id: "dd-57-step-1",
      slideId: "edge-roofline-bounds",
      title: "Calculating Maximum Control Rate From Memory Footprint and Bandwidth",
      category: "systems",
      markdown:
        "In the memory-bound regime ($I < I^*$), minimum forward-pass latency is lower-bounded strictly by total bytes moved divided by effective DRAM bandwidth: $T_{\\min} = (N_{\\text{params}} \\cdot b/8 + B_{\\text{KV}}) / BW_{\\text{mem}}$. For a `3B FP16` model (`6 GB` weights) on Xavier NX (`51.2 GB/s`), simply reading weights once already consumes `117 ms` (`< 8.5 Hz`), independent of peak TFLOPS [@williams2009roofline].",
      formula: "T_{\\text{mem}} = \\frac{N_{\\text{params}} \\cdot (b/8) + B_{\\text{KV}}}{BW_{\\text{mem}}}, \\qquad f_{\\max} \\le \\frac{1}{T_{\\text{mem}}}",
      citations: ["williams2009roofline", "smolvla2025"]
    },
    {
      id: "dd-57-bridge-2",
      slideId: "bridge-roofline-to-compress",
      title: "Co-Designing Quantization and Token Caching Along the Roofline",
      category: "systems",
      markdown:
        "Reducing weight bitwidth $b$ lowers the denominator of arithmetic intensity $I$, moving the workload *rightward* toward higher compute utilization while shrinking DRAM latency. Reusing visual tokens (**VLA-Cache** [@vlacache2025]) shrinks total FLOPs and KV-cache bytes simultaneously. Combining both (**BitVLA** [@bitvla2025] + **VLA-Cache**) reduces both memory time $T_{\\text{mem}}$ and compute time $T_{\\text{comp}}$ together.",
      formula: "T_{\\text{tick}} = \\max\\!\\left(\\frac{\\text{Bytes}(b, r)}{BW_{\\text{mem}}},\\; \\frac{\\text{FLOPs}(r)}{P_{\\text{peak}}}\\right)",
      citations: ["bitvla2025", "vlacache2025", "williams2009roofline"]
    },
    {
      id: "dd-57-step-2",
      slideId: "vlacache-bitvla-compression",
      title: "IO-Aware Attention Kernels and On-Chip SRAM Fusion",
      category: "systems",
      markdown:
        "Even after shrinking weight bytes with BitVLA, naive attention materializes large $N \\times N$ score matrices in slow DRAM. **FlashAttention** [@dao2022flashattn] tiles queries, keys, and values inside fast on-chip SRAM so intermediate attention scores never touch DRAM, complementing **VLA-Cache** [@vlacache2025] and **BitVLA** [@bitvla2025] to sustain high real-world utilization on Jetson Orin and Thor.",
      formula: "I = \\frac{2 N_{\\text{params}}\\big(N_{\\text{vis}}(1-r) + N_{\\text{act}}\\big)}{N_{\\text{params}}\\cdot\\frac{b}{8} + B_{\\text{KV}}}",
      citations: ["dao2022flashattn", "vlacache2025", "bitvla2025"]
    },
    {
      id: "dd-57-bridge-3",
      slideId: "bridge-compress-to-quant",
      title: "Symmetric vs Asymmetric Affine Quantization and Zero-Point Offset",
      category: "theory",
      markdown:
        "Affine quantization maps floating value $x$ into signed `INT8` $[-128, 127]$ via $q = \\operatorname{clip}(\\operatorname{round}(x/\\Delta) + z_0, -128, 127)$ with scale $\\Delta$ and integer zero-point $z_0$. Symmetric quantization ($z_0 = 0$, $\\alpha_{\\min} = -\\alpha_{\\max}$) eliminates zero-point cross-terms inside tensor-core GEMMs for peak throughput, whereas asymmetric offsets preserve precision on skewed ReLU/SiLU activations [@bitvla2025].",
      formula: "q = \\operatorname{clip}\\!\\left(\\operatorname{round}\\!\\left(\\frac{x}{\\Delta}\\right) + z_0,\\; -128,\\; 127\\right), \\qquad \\hat{x} = \\Delta(q - z_0)",
      citations: ["bitvla2025"]
    },
    {
      id: "dd-57-step-3",
      slideId: "kl-entropy-int8",
      title: "SmoothQuant and Channel-Wise Scaling for Persistent Transformer Outliers",
      category: "architecture",
      markdown:
        "Beyond scalar KL clipping, production compilers handle persistent outlier channels by migrating scaling factors $s_j$ from activations $X$ into the much smoother static weight matrix $W$: $Y = (X\\operatorname{diag}(s)^{-1})(\\operatorname{diag}(s) W)$. That exact algebraic equivalence flattens activation spikes before `INT8` calibration, preserving fine continuous action precision on `3B` to `7B` VLAs [@bitvla2025; @pi0_2024].",
      formula: "Y = X W = \\underbrace{\\big(X\\,\\operatorname{diag}(s)^{-1}\\big)}_{\\hat{X}\\text{ (smooth)}} \\underbrace{\\big(\\operatorname{diag}(s)\\,W\\big)}_{\\hat{W}}",
      citations: ["bitvla2025", "pi0_2024"]
    },
    {
      id: "dd-57-bridge-4",
      slideId: "bridge-quant-to-async",
      title: "Zero-Allocation Real-Time Threads and Lock-Free Ring Buffers",
      category: "systems",
      markdown:
        "Python's garbage collector and dynamic heap allocations (`malloc`) introduce unpredictable `20` to `200 ms` stop-the-world pauses incompatible with `100 Hz` (`10 ms`) control. Deterministic C++20 and Rust robotics runtimes pre-allocate all memory arenas at startup, pin real-time threads with `SCHED_FIFO`, and exchange semantic targets $\\theta_{\\text{VLM}}$ across **lock-free single-producer single-consumer ring buffers** [@asyncvla2026].",
      formula: "T_{\\text{p99.9}} < T_{\\text{deadline}} = 10\\,\\text{ms} \\quad (100\\,\\text{Hz deterministic tick})",
      citations: ["asyncvla2026"]
    },
    {
      id: "dd-57-step-4",
      slideId: "determinism-asyncvla",
      title: "AsyncVLA Split-Compute Paired With RTC and Hardware Watchdogs",
      category: "architecture",
      markdown:
        "Full production embodied stacks combine **AsyncVLA** [@asyncvla2026] split-compute with **RTC** [@rtc2025] chunk inpainting. Offboard or onboard GPUs stream updated reference trajectories asynchronously whenever frames complete; the deterministic `100 Hz` onboard controller tracks the active target locally via $u = -K_p(\\theta - \\theta_{\\text{VLM}}) - K_d\\dot{\\theta}$, and a hardware watchdog smoothly damps to safe hold if remote silence exceeds the timeout budget.",
      formula: "\\ddot{\\theta} = \\frac{g}{L}\\sin\\theta - \\zeta\\omega_0\\dot{\\theta} + u_{\\text{AsyncVLA}}, \\qquad u_{\\text{AsyncVLA}} = -K_p(\\theta - \\theta_{\\text{VLM}}) - K_d\\dot{\\theta}",
      citations: ["asyncvla2026", "rtc2025"]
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
