import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type AotiStageBreakdown,
  type CubeSphereRejectionResult,
  type FlashAttnTilingResult,
  GPU_SPECS,
  type GpuId,
  type RooflineEval,
  type TopKTrafficResult,
  type Vec2,
  computeAotiWaterfall,
  computeCubeSphereRejection,
  computeFlashAttnTiling,
  computeRooflinePoint,
  computeTopKTraffic
} from "../../sim/foundationsControlSys";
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

interface LayerFlags {
  roofline: boolean;
  cubesphere: boolean;
  topk: boolean;
  flash: boolean;
  aoti: boolean;
}

export interface Lab09Sim {
  workloadIntensity: number; // FLOP/Byte
  workloadPerfFrac: number;
  sphereRadius: number;
  animPulse: number;
  rooflineL4: RooflineEval;
  rooflineH100: RooflineEval;
  cubeSphere: CubeSphereRejectionResult;
  topK: TopKTrafficResult;
  flashAttn: FlashAttnTilingResult;
  aoti: AotiStageBreakdown[];
  lastKey: string;
  activeLayers: LayerFlags;
}

const LOG_I_MIN = -0.7; // ~0.2 FLOP/B
const LOG_I_MAX = 3.2; // ~1585 FLOP/B
const LOG_P_MIN = -0.7; // ~0.2 TFLOP/s
const LOG_P_MAX = 3.15; // ~1412 TFLOP/s

function ensureLab09(sim: Lab09Sim, params: LabParams) {
  const gpuId = (String(params.gpuId ?? "l4") === "h100" ? "h100" : "l4") as GpuId;
  const nTokens = Number(params.nTokens ?? 65536);
  const kNeighbors = Number(params.kNeighbors ?? 64);
  const dimC = Number(params.dimC ?? 64);
  const tileSize = Number(params.tileSize ?? 64);

  const key = [
    gpuId,
    sim.workloadIntensity.toFixed(2),
    sim.sphereRadius.toFixed(3),
    nTokens.toFixed(0),
    kNeighbors.toFixed(0),
    dimC.toFixed(0),
    tileSize.toFixed(0)
  ].join("|");

  if (key !== sim.lastKey) {
    sim.rooflineL4 = computeRooflinePoint("l4", sim.workloadIntensity);
    sim.rooflineH100 = computeRooflinePoint("h100", sim.workloadIntensity);
    sim.cubeSphere = computeCubeSphereRejection(sim.sphereRadius, 4000);
    sim.topK = computeTopKTraffic(nTokens, Math.round(kNeighbors * 3.5), kNeighbors);
    sim.flashAttn = computeFlashAttnTiling({
      nTokens,
      kNeighbors,
      dimC,
      tileR: tileSize,
      tileC: tileSize,
      bytesPerElem: 2
    });
    sim.aoti = computeAotiWaterfall(nTokens, gpuId);
    sim.lastKey = key;
  }
}

interface LayoutBoxes {
  roofPanel: { x: number; y: number; w: number; h: number };
  geomPanel: { x: number; y: number; w: number; h: number };
  topKPanel: { x: number; y: number; w: number; h: number };
  flashPanel: { x: number; y: number; w: number; h: number };
  aotiPanel: { x: number; y: number; w: number; h: number };
  plotX: number;
  plotY: number;
  plotW: number;
  plotH: number;
  geomCx: number;
  geomCy: number;
  geomScale: number;
}

function getLayerFlags(state: {
  mode?: "guided" | "sandbox";
  visibleLayers?: string[];
}): LayerFlags {
  if (state.mode !== "guided" || !state.visibleLayers) {
    return {
      roofline: true,
      cubesphere: true,
      topk: false,
      flash: false,
      aoti: true
    };
  }
  return {
    roofline: hasLayer(state, "roofline"),
    cubesphere: hasLayer(state, "cubesphere"),
    topk: hasLayer(state, "topk"),
    flash: hasLayer(state, "flash"),
    aoti: hasLayer(state, "aoti")
  };
}

function computeLayout(safe: SafeRect, layers: LayerFlags): LayoutBoxes {
  const isCompact = safe.w < 460 || safe.h < 340;
  const pad = isCompact ? 8 : 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(160, safe.h - pad * 2);
  const gap = safe.h < 340 ? 8 : 12;

  const onlyRoof = layers.roofline && !layers.cubesphere && !layers.aoti && !layers.flash;
  const cubeAndTopK = !layers.roofline && layers.cubesphere && layers.topk;
  const onlyFlash = !layers.roofline && !layers.cubesphere && layers.flash;
  const onlyAoti = !layers.roofline && !layers.cubesphere && !layers.flash && layers.aoti;
  const stackVert = safe.w < 580 || safe.w < safe.h * 0.95;

  let roofPanel = { x: x0, y: y0, w, h };
  let geomPanel = { x: x0, y: y0, w, h };
  let topKPanel = { x: x0, y: y0, w, h };
  const flashPanel = { x: x0, y: y0, w, h };
  let aotiPanel = { x: x0, y: y0, w, h };

  if (onlyRoof) {
    roofPanel = { x: x0, y: y0, w, h };
  } else if (onlyAoti) {
    aotiPanel = { x: x0, y: y0, w, h };
  } else if (cubeAndTopK && stackVert) {
    const topH = Math.max(108, Math.round((h - gap) * 0.54));
    geomPanel = { x: x0, y: y0, w, h: topH };
    topKPanel = { x: x0, y: y0 + topH + gap, w, h: Math.max(88, h - topH - gap) };
  } else if (cubeAndTopK) {
    const leftW = Math.round((w - gap) * 0.52);
    const rightW = w - gap - leftW;
    geomPanel = { x: x0, y: y0, w: leftW, h };
    topKPanel = { x: x0 + leftW + gap, y: y0, w: rightW, h };
  } else if (onlyFlash) {
    // full flashPanel
  } else if (stackVert) {
    const topH = Math.max(102, Math.round((h - gap * 2) * 0.42));
    const remH = Math.max(108, h - topH - gap * 2);
    const midH = Math.max(56, Math.round(remH * 0.52));
    roofPanel = { x: x0, y: y0, w, h: topH };
    geomPanel = { x: x0, y: y0 + topH + gap, w, h: midH };
    aotiPanel = { x: x0, y: y0 + topH + gap + midH + gap, w, h: Math.max(54, remH - midH) };
  } else {
    // Multi-panel synthesis / Sandbox
    const rightW = clamp(w * 0.38, 200, 320);
    const leftW = Math.max(160, w - rightW - gap);
    const topRightH = Math.max(110, (h - gap) * 0.52);
    const botRightH = Math.max(95, h - gap - topRightH);
    roofPanel = { x: x0, y: y0, w: leftW, h };
    geomPanel = { x: x0 + leftW + gap, y: y0, w: rightW, h: topRightH };
    aotiPanel = { x: x0 + leftW + gap, y: y0 + topRightH + gap, w: rightW, h: botRightH };
  }

  const roofHdrH = roofPanel.h < 148 ? 22 : roofPanel.w < 460 ? 34 : 38;
  const plotPadL = isCompact ? 36 : 48;
  const plotPadR = isCompact ? 12 : 20;
  const plotPadB = isCompact ? 28 : 36;
  const plotX = roofPanel.x + plotPadL;
  const plotY = roofPanel.y + roofHdrH + (isCompact ? 6 : 12);
  const plotW = Math.max(60, roofPanel.w - plotPadL - plotPadR);
  const plotH = Math.max(48, roofPanel.y + roofPanel.h - plotY - plotPadB);

  const geomHdrH = geomPanel.h < 148 ? 22 : geomPanel.w < 460 ? 30 : 36;
  const geomCx = geomPanel.x + geomPanel.w * 0.5;
  const geomCy = geomPanel.y + geomHdrH + (geomPanel.h - geomHdrH - 18) * 0.5;
  const geomScale = Math.max(14, Math.min(geomPanel.w - 36, geomPanel.h - geomHdrH - 42) / 3.4);

  return {
    roofPanel,
    geomPanel,
    topKPanel,
    flashPanel,
    aotiPanel,
    plotX,
    plotY,
    plotW,
    plotH,
    geomCx,
    geomCy,
    geomScale
  };
}

function roofToPx(lay: LayoutBoxes, intensity: number, tflops: number): Vec2 {
  const tx =
    (Math.log10(Math.max(0.1, intensity)) - LOG_I_MIN) / (LOG_I_MAX - LOG_I_MIN);
  const ty =
    (Math.log10(Math.max(0.1, tflops)) - LOG_P_MIN) / (LOG_P_MAX - LOG_P_MIN);
  return {
    x: lay.plotX + clamp(tx, 0, 1) * lay.plotW,
    y: lay.plotY + (1 - clamp(ty, 0, 1)) * lay.plotH
  };
}

function pxToIntensity(lay: LayoutBoxes, px: number): number {
  const tx = clamp((px - lay.plotX) / lay.plotW, 0.02, 0.98);
  const logI = LOG_I_MIN + tx * (LOG_I_MAX - LOG_I_MIN);
  return Math.pow(10, logI);
}

const Lab09Inspector: React.FC<LabInspectorProps<Lab09Sim>> = ({ sim, params }) => {
  ensureLab09(sim, params);
  const gpuId = (String(params.gpuId ?? "l4") === "h100" ? "h100" : "l4") as GpuId;
  const activeRoof = gpuId === "h100" ? sim.rooflineH100 : sim.rooflineL4;
  const svgW = 264;

  const naiveMB = sim.flashAttn.naiveHbmMB;
  const flashMB = sim.flashAttn.flashHbmMB;
  const topKNaiveMB = sim.topK.hbmHeapMB;
  const topKRegMB = sim.topK.regThresholdMB;
  const fitsSram = gpuId === "h100" ? sim.flashAttn.fitsH100Sram : sim.flashAttn.fitsL4Sram;
  const flashLogFrac = (mb: number) => clamp(Math.log10(Math.max(1, mb)) / 4, 0.02, 1);
  const topKLogMax = Math.log10(3000);
  const topKLogFrac = (mb: number) => clamp(Math.log10(Math.max(1, mb)) / topKLogMax, 0.02, 1);

  const h = React.createElement;
  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 10 } },
    h(
      "div",
      null,
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            gap: "6px",
            flexWrap: "wrap",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "FlashAttention SRAM vs [N,K,C] HBM"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.green } },
          `${sim.flashAttn.hbmSavingsRatio.toFixed(1)}× HBM ↓`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} 82`, width: "100%", style: { display: "block" } },
        h("text", { x: 0, y: 10, fontSize: 9, fill: PALETTE.sub }, `Naive [N,K,C]: ${naiveMB.toFixed(1)} MB`),
        h("rect", { x: 0, y: 14, width: svgW, height: 7, rx: 3, fill: PALETTE.soft }),
        h("rect", { x: 0, y: 14, width: flashLogFrac(naiveMB) * svgW, height: 7, rx: 3, fill: PALETTE.red }),
        h("text", { x: 0, y: 34, fontSize: 9, fill: PALETTE.sub }, `Tiled SRAM: ${flashMB.toFixed(1)} MB`),
        h("rect", { x: 0, y: 38, width: svgW, height: 7, rx: 3, fill: PALETTE.soft }),
        h("rect", {
          x: 0,
          y: 38,
          width: flashLogFrac(flashMB) * svgW,
          height: 7,
          rx: 3,
          fill: PALETTE.green
        }),
        ...[
          { exp: 1, label: "10M" },
          { exp: 2, label: "100M" },
          { exp: 3, label: "1G" },
          { exp: 4, label: "10G" }
        ].map((tk) =>
          h(
            "text",
            {
              key: tk.label,
              x: tk.exp === 4 ? svgW : (tk.exp / 4) * svgW,
              y: 56,
              textAnchor: tk.exp === 4 ? "end" : "middle",
              fontSize: 8,
              fontFamily: "ui-monospace, monospace",
              fill: PALETTE.mute
            },
            tk.label
          )
        ),
        h(
          "text",
          {
            x: 0,
            y: 74,
            fontSize: 8.5,
            fontFamily: "ui-monospace, monospace",
            fill: fitsSram ? PALETTE.blue : PALETTE.orange
          },
          `SRAM tile: ${sim.flashAttn.sramTileKB.toFixed(1)} KB / ${activeRoof.gpu.sramKB} KB (${gpuId.toUpperCase()})`
        )
      )
    ),
    h(
      "div",
      { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 8 } },
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            gap: "6px",
            flexWrap: "wrap",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "Register Top-K vs HBM-Heap"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.purple } },
          `${sim.topK.trafficReductionRatio.toFixed(1)}× DRAM ↓`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} 56`, width: "100%", style: { display: "block" } },
        h("rect", { x: 0, y: 4, width: svgW, height: 7, rx: 3, fill: PALETTE.soft }),
        h("rect", {
          x: 0,
          y: 4,
          width: topKLogFrac(topKNaiveMB) * svgW,
          height: 7,
          rx: 3,
          fill: `${PALETTE.orange}88`
        }),
        h("rect", {
          x: 0,
          y: 4,
          width: topKLogFrac(topKRegMB) * svgW,
          height: 7,
          rx: 3,
          fill: PALETTE.purple
        }),
        ...[
          { mb: 1, label: "1M" },
          { mb: 10, label: "10M" },
          { mb: 100, label: "100M" },
          { mb: 1000, label: "1G" }
        ].map((tk) =>
          h(
            "text",
            {
              key: tk.label,
              x: tk.mb === 1 ? 0 : (Math.log10(tk.mb) / topKLogMax) * svgW,
              y: 22,
              textAnchor: tk.mb === 1 ? "start" : "middle",
              fontSize: 8,
              fontFamily: "ui-monospace, monospace",
              fill: PALETTE.mute
            },
            tk.label
          )
        ),
        h(
          "text",
          { x: 0, y: 36, fontSize: 8.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          `HBM Heap: ${topKNaiveMB.toFixed(1)} MB  ->  Reg Top-K: ${topKRegMB.toFixed(1)} MB`
        ),
        h(
          "text",
          { x: 0, y: 50, fontSize: 8.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.blue },
          `Cube-Sphere 5³: ${(sim.cubeSphere.fine5FillFrac * 100).toFixed(1)}% vs 3³: ${(sim.cubeSphere.coarse3FillFrac * 100).toFixed(1)}% (${sim.cubeSphere.rejectionRatio.toFixed(2)}×)`
        )
      )
    )
  );
};

function buildLab09Handles(
  safe: SafeRect,
  state: LabRenderState<Lab09Sim>
): DragHandle[] {
  const layers = getLayerFlags(state);
  state.sim.activeLayers = layers;
  const lay = computeLayout(safe, layers);
  const gpuId = (String(state.params.gpuId ?? "l4") === "h100" ? "h100" : "l4") as GpuId;
  const active = gpuId === "h100" ? state.sim.rooflineH100 : state.sim.rooflineL4;

  const out: DragHandle[] = [];
  if (layers.roofline) {
    const wPt = roofToPx(lay, active.intensity, active.attainableTflops);
    out.push({ id: "workload", x: wPt.x, y: wPt.y, radius: 9, label: "Kernel I (FLOP/B)" });
  }
  if (layers.cubesphere) {
    out.push({
      id: "radius",
      x: lay.geomCx + state.sim.sphereRadius * lay.geomScale,
      y: lay.geomCy,
      radius: 8,
      label: "Search Radius r"
    });
  }
  if (state.mode === "guided" && Array.isArray(state.focusHandles)) {
    return out.filter((h) => state.focusHandles!.includes(h.id));
  }
  return out;
}

export const lab09GpuRooflineAoti: LabDefinition<Lab09Sim> = {
  slug: "gpu-roofline-kernels-aoti",
  code: "0.9",
  pillarId: "foundations",
  title: "GPU Roofline, 3D Geometry Kernels, SRAM Tiling & AOTI",
  shortTitle: "GPU Roofline & AOTI",
  subtitle:
    "L4 GDDR6 (I* ≈ 403) vs H100 HBM3 (I* ≈ 295) hardware rooflines, 5×5×5 cube-sphere candidate rejection (1.73×), register top-K, online-softmax FlashAttention, and AOTI C++20 dispatch.",
  tags: ["ML Architecture", "2026 Frontier"],
  previewKind: "roofline",
  controlsSummary: "Drag Kernel Intensity I & Search Radius r · Switch L4/H100, N, K & Tile Size",
  landmarkPapers: ["williams2009roofline", "dao2022flashattn", "flare2025", "geotransolver2025"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: GPU Roofline & AOTI",
      body: "Imagine a master chef working at a blazing-fast prep table while an assistant walks to a distant pantry carrying one carrot at a time. A **GPU** faces that exact bottleneck every millisecond. In this lab, you will explore the **Roofline performance model**, see why memory bandwidth starves fast math cores, and test how kernel fusion and AOT compilation unlock real hardware speedups.",
      callout: "L4 GDDR6 (I* ≈ 403) vs H100 HBM3 (I* ≈ 295) hardware rooflines, 5×5×5 cube-sphere candidate rejection (1.73×), register top-K, online-softmax FlashAttention, and AOTI C++20 dispatch.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-problem",
      kicker: "Hardware Bottlenecks",
      title: "Why Fast Neural Physics Still Crawls on GPUs",
      body: "In this lab, you will explore why neural physics models often crawl on fast GPUs, and how memory layout, 3D spatial hashing, on-chip SRAM tiling, and compiled C++20 dispatch unlock real-time speed. A GPU's **Tensor Cores** deliver peak math speed $P_{\\mathrm{peak}}$ in **TFLOP/s** (trillions of floating-point ops per second), yet they must wait for data hauled from off-chip **DRAM** at **memory bandwidth** $\\mathrm{BW}$ in **GB/s** (gigabytes per second).\n\nTo tell which limit holds a kernel back, divide math done by bytes hauled: $I = \\mathrm{FLOPs} / \\mathrm{Bytes}_{\\mathrm{DRAM}}$, called **operational intensity** (in $\\mathrm{FLOP/Byte}$). Attainable speed obeys the **Roofline bound**, $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$. On screen right now, the blue NVIDIA L4 curve shows the sloped **Memory-Bound** ramp ($I \\cdot \\mathrm{BW}$) on the left and the flat **Compute-Bound** ceiling ($P_{\\mathrm{peak}}$) on the right. Next, we locate four real neural-physics operators along this curve.",
      callout: "Attainable throughput obeys $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$: cutting wasted DRAM traffic moves a kernel rightward up the ramp.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline"],
      canvasStage: "roofline-only",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-loglog",
      kicker: "Reading the Roofline",
      title: "Log-Log Axes and Four Neural Physics Landmarks",
      body: "Slide 1 introduced operational intensity $I$ and the two ceilings forming a GPU Roofline. Because physics kernels span over three orders of magnitude in arithmetic reuse and speed, a linear chart crushes slow operators into the origin. Here, both axes use a **log-log scale** where each tick jumps `10x`, turning the memory ramp $P_{\\mathrm{mem}} = I \\cdot \\mathrm{BW}$ into a clean diagonal line while utilization tracks $U = P_{\\mathrm{att}}(I) / P_{\\mathrm{peak}}$.\n\nFour landmarks on the blue L4 curve show why memory layout beats raw chip specs. Far left, red **Naive Softmax** ($I \\approx 1.8\\,\\mathrm{FLOP/B}$) stalls on unfused DRAM round trips. Moving right, orange **Reg Top-K** ($I \\approx 26\\,\\mathrm{FLOP/B}$) keeps sorting in on-chip registers, and green **FlashAttn** ($I \\approx 190\\,\\mathrm{FLOP/B}$) streams tiles on-chip.\n\nOnly dense matrix multiplication (**GEMM**, $I \\approx 640\\,\\mathrm{FLOP/B}$) reuses bytes enough to hit the flat compute roof. Next, we see how this knee shifts on an H100.",
      callout: "Unfused kernels sit far left on the unit-slope Memory-Bound ramp; fused dense matrix math (GEMM) reaches the Compute-Bound ceiling.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline"],
      canvasStage: "roofline-only",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.45, ny: 0.56 }
    },
    {
      id: "intro-3-l4-h100",
      kicker: "GDDR6 vs HBM3",
      title: "Why L4 Has a Higher Ridge Point Than H100",
      body: "Slide 2 mapped four neural-physics operators onto one GPU curve. Now compare two real accelerators side by side: the inference-class **NVIDIA L4** (dashed blue) and the datacenter **NVIDIA H100** (solid purple). Where the memory ramp meets the compute roof sits the **ridge point**, $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$: the minimum FLOPs per byte needed to keep Tensor Cores busy.\n\nLook closely at the two ridge markers on screen, because their order surprises many engineers. The L4 pairs modest **GDDR6** memory (`300 GB/s`) with `121 TFLOP/s` of compute, giving a high ridge point $I^* \\approx 403.3\\,\\mathrm{FLOP/B}$. The H100 pairs stacked **HBM3** memory (`3350 GB/s`) with `989 TFLOP/s` of compute, *lowering* its ridge point to $I^* \\approx 295.2\\,\\mathrm{FLOP/B}$.\n\nWhy? H100's memory pipe is over `11x` wider while its peak math is only `8.2x` faster. As a gut check, at $I = 350\\,\\mathrm{FLOP/B}$, H100 is already Compute-Bound while L4 is still starving for memory! Next, we map the four walls that set total step latency.",
      callout: "At $I = 350\\,\\mathrm{FLOP/B}$, H100 is already Compute-Bound ($350 > 295.2$), while L4 is still Memory-Bound ($350 < 403.3$).",
      presetPatch: {
        gpuId: "h100",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline"],
      canvasStage: "roofline-only",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.52, ny: 0.48 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Systems Roadmap",
      title: "Four Systems Levers for Real-Time Neural Physics",
      body: "Slides 1 through 3 proved why memory bandwidth, not peak FLOPs, throttles most neural PDE solvers and geometric transformers. In closed-loop robotics or real-time CFD surrogates, total frame latency stacks four distinct stages: $T_{\\mathrm{frame}} = T_{\\mathrm{hash}} + T_{\\mathrm{topK}} + T_{\\mathrm{attn}} + T_{\\mathrm{host}}$. By Amdahl's law, optimizing only one stage leaves the remaining hardware or software walls in control of wall-clock latency.\n\nOver the next four interactive experiments, you will test each wall directly. First, you will probe the Roofline knee $I^*$ across GDDR6 and HBM3 hardware balance. Second, you will test 3D spatial hashing and on-chip register sorting against global HBM heap traffic. Third, you will diagnose an on-chip **SRAM** scratchpad overflow when porting FlashAttention tiles across GPUs. Finally, you will separate GPU silicon speed from eager Python CPU launch overhead using ahead-of-time compiled **C++20** dispatch. These systems foundations power the neural operators and differentiable solvers in Labs `0.10` through `1.12`.",
      callout: "End-to-end step time sums all four walls ($T_{\\mathrm{hash}} + T_{\\mathrm{topK}} + T_{\\mathrm{attn}} + T_{\\mathrm{host}}$): removing one exposes the next.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline"],
      canvasStage: "roofline-only",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    gpuId: "l4",
    nTokens: 65536,
    kNeighbors: 64,
    dimC: 64,
    tileSize: 64
  },
  controls: [
    {
      kind: "segment",
      key: "gpuId",
      label: "Target GPU",
      options: [
        { value: "l4", label: "NVIDIA L4 (GDDR6)" },
        { value: "h100", label: "NVIDIA H100 (HBM3)" }
      ]
    },
    {
      kind: "slider",
      key: "nTokens",
      label: "Mesh / Point Nodes N",
      min: 8192,
      max: 131072,
      step: 8192
    },
    {
      kind: "slider",
      key: "kNeighbors",
      label: "Neighbors K",
      min: 16,
      max: 128,
      step: 8
    },
    {
      kind: "slider",
      key: "dimC",
      label: "Head Dim C",
      min: 32,
      max: 128,
      step: 16
    },
    {
      kind: "slider",
      key: "tileSize",
      label: "FlashAttn Tile B",
      min: 32,
      max: 128,
      step: 16
    }
  ],
  presets: [
    {
      id: "l4-memory-bound",
      label: "L4 GDDR6 Naive Unfused (I = 6)",
      description: "Low operational intensity hits L4's 300 GB/s GDDR6 wall far below its 403.3 FLOP/B ridge.",
      params: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      }
    },
    {
      id: "h100-flash-sram",
      label: "H100 HBM3 FlashAttention Tiled",
      description: "SRAM online-softmax eliminates [N,K,C] HBM writes and pushes toward H100's 295.2 FLOP/B ridge.",
      params: {
        gpuId: "h100",
        nTokens: 98304,
        kNeighbors: 96,
        dimC: 64,
        tileSize: 64
      }
    },
    {
      id: "dense-boundary-layer",
      label: "Dense y+ Boundary Layer (131k Nodes)",
      description: "5×5×5 (0.5r) spatial hash cuts cube-sphere neighbor rejections 1.73× under AOTI C++20.",
      params: {
        gpuId: "l4",
        nTokens: 131072,
        kNeighbors: 48,
        dimC: 64,
        tileSize: 48
      }
    }
  ],
  steps: [
    {
      id: "hardware-roofline",
      title: "L4 GDDR6 vs H100 HBM3 Hardware Roofline",
      body: "Right now, the green **Kernel I** marker sits deep on the sloped **Memory-Bound** ramp of the NVIDIA L4 curve ($I = 18\\,\\mathrm{FLOP/B}$), achieving less than `5%` of Tensor Core capacity. Recall from Slides 1 through 3 that attainable throughput obeys $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$, with the bend at ridge point $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$.\n\nA systems engineer sees this low utilization on L4 and claims two things: first, that a kernel on the memory ramp cannot reach peak Tensor Core throughput without cutting total FLOPs, and second, that moving to an H100 with `8.2x` higher peak compute will push the ridge point even farther right and worsen memory starvation. Test both halves of their claim directly on the live Roofline by probing how arithmetic reuse $I$ and hardware memory balance govern the transition out of bandwidth starvation.",
      tryPrompt: "Test the engineer's claim by finding a Compute-Bound regime on L4, or by switching accelerators to compare how HBM3 shifts the ridge point relative to GDDR6.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleControls: ["gpuId"],
      visibleLayers: ["roofline"],
      canvasStage: "roofline-only",
      focusHandles: ["workload"],
      hudIndices: [0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Escape the L4 Memory-Bound ramp into the Compute-Bound plateau, or test the HBM3 datacenter roofline.",
        hint: "In $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$, what happens to utilization once $I$ crosses above $I^*$, and how does H100's bandwidth-to-compute ratio compare with L4's?",
        check: (sim, params) => {
          const gpuId = String(params.gpuId ?? "l4");
          const roof = gpuId === "h100" ? sim.rooflineH100 : sim.rooflineL4;
          return gpuId === "h100" || roof.regime === "Compute-Bound";
        },
        progressText: (sim, params) => {
          const gpuId = String(params.gpuId ?? "l4");
          const r = gpuId === "h100" ? sim.rooflineH100 : sim.rooflineL4;
          return `${r.gpu.name} · I=${r.intensity.toFixed(0)} / I*=${r.ridgePoint.toFixed(0)} · ${r.regime}`;
        }
      },
      microCheck: {
        question:
          "A physics transformer layer currently runs at $I = 120\\,\\mathrm{FLOP/B}$ on an NVIDIA L4 ($I^* \\approx 403\\,\\mathrm{FLOP/B}$). An engineer doubles Tensor Core clock speed while leaving GDDR6 memory bandwidth unchanged. What happens to runtime?",
        options: [
          "Runtime drops by half because the Tensor Cores now execute arithmetic twice as fast.",
          "Runtime stays almost unchanged because at $I = 120 < 403$ the kernel is Memory-Bound and remains pinned to $I \\cdot \\mathrm{BW}$.",
          "Operational intensity $I$ doubles automatically because each byte arrives during twice as many clock cycles.",
          "The ridge point $I^*$ drops by half, turning the kernel Compute-Bound immediately."
        ],
        correctIndex: 1,
        hint: "In $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$, which term sets throughput when $I = 120 < I^* \\approx 403$?",
        explanation:
          "Because $120 < 403.3$, throughput is pinned to $I \\cdot \\mathrm{BW}$ rather than $P_{\\mathrm{peak}}$. Doubling peak compute without raising memory bandwidth only pushes the ridge point farther right ($I^* \\approx 807\\,\\mathrm{FLOP/B}$) and leaves a memory-bound kernel waiting on DRAM."
      },
      takeaway: "Attainable throughput equals $\\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$; crossing ridge point $I^*$ separates bandwidth-starved from compute-bound kernels.",
      whyExplanation:
        "You just refuted both halves of the engineer's claim directly on hardware rooflines. Raising operational intensity $I$ via operator fusion (cutting DRAM bytes per FLOP, not cutting FLOPs) slides a kernel rightward past $I^*$ onto the flat $P_{\\mathrm{peak}}$ ceiling. Meanwhile, H100's `11.2x` HBM3 bandwidth jump outpaces its `8.2x` compute jump, shifting $I^*$ leftward from `403.3` down to `295.2 FLOP/B`. The honest tradeoff: once a kernel crosses above $I^*$, further memory compression gives zero speedup unless you also reduce FLOPs or numerical precision.",
      camera: { scale: 1.10, nx: 0.52, ny: 0.48 },
      formalization: {
        label: "Formalize: Roofline & Ridge Point",
        formula: "P_{\\mathrm{att}}(I) = \\min\\!\\big(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW}\\big), \\qquad I^* = \\frac{P_{\\mathrm{peak}}}{\\mathrm{BW}}",
        note: "L4 ($300\\,\\mathrm{GB/s}$ GDDR6, $121\\,\\mathrm{TF/s}$) gives $I^* \\approx 403.3\\,\\mathrm{FLOP/B}$; H100 ($3350\\,\\mathrm{GB/s}$ HBM3, $989\\,\\mathrm{TF/s}$) gives $I^* \\approx 295.2\\,\\mathrm{FLOP/B}$.",
        citations: ["williams2009roofline"]
      }
    },
    {
      id: "cube-sphere-rejection",
      title: "3D 5³ Cube-Sphere Rejection & Register Top-K",
      bridgePages: [
        {
          id: "bridge-roofline-to-hash-a",
          kicker: "Concept Bridge 2A",
          title: "Spatial Hashing & Why 0.5r Cells Beat 1.0r Cells by 1.728x",
          body: "Step 1 proved that moving rightward on the Roofline requires eliminating wasted DRAM reads. On 3D aerodynamic meshes (like tightly packed **boundary-layer cells** near a wing, where wall-normal height $y^+$ is tiny), every node must find neighbors inside a sphere of radius $r$. Checking every pair across $100{,}000$ points takes ten billion tests, so fast kernels bin points into a uniform grid of cubes called a **spatial hash**.\n\nOn the left panel is a **2D cross-section** around the green radius-$r$ circle. A point near a cell corner still needs reach $r$ in every direction. With cell width $1.0r$, you must scan a red $3\\times 3\\times 3$ cube of side $3r$ and volume $27r^3$, where `84.5%` of space sits outside the sphere!\n\nHalving cell width to $0.5r$ scans two cells on each side, forming a tighter purple $5\\times 5\\times 5$ cube of side $2.5r$ and volume $15.625r^3$. That shrinks wasted corner fetches by $27 / 15.625 = 1.728\\times$ before a single attention score runs.",
          callout: "Finer $0.5r$ hash cells wrap the green sphere tightly, raising valid sphere fill from `15.5%` to `26.8%`.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 65536,
            kNeighbors: 64,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["cubesphere", "topk"],
          canvasStage: "cubesphere-topk",
          focusHandles: [],
          hudIndices: [2],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-roofline-to-hash-b",
          kicker: "Concept Bridge 2B",
          title: "Warp-Register Top-K vs. HBM Heap Traffic",
          body: "Concept Bridge 2A trimmed how many candidate points the spatial hash pulls from memory. Next, the kernel must pick the $K$ closest neighbors for each node. On a GPU, threads run in lockstep `32`-thread squads called **warps**, and each thread owns tiny private slots right next to the math units called **registers**. Reading a register takes `1` clock cycle, while off-chip **DRAM** or **HBM** takes hundreds of cycles.\n\nWhy does where you sort matter so much? A naive **Top-K** priority queue in global HBM (top red bar on the right) performs roughly $\\log_2 K$ read-and-write swaps in slow off-chip memory for every candidate tested ($\\mathrm{Bytes}_{\\mathrm{heap}} \\propto N M_{\\mathrm{cand}} \\log_2 K$).\n\nKeeping distance thresholds inside **warp registers** (bottom green bar) streams each candidate from DRAM only once ($\\mathrm{Bytes}_{\\mathrm{reg}} \\propto N(M_{\\mathrm{cand}} + K)$). That turns a bandwidth-choked sorting loop into a lean streaming pass before Step 3 runs attention over those $K$ neighbors.",
          callout: "Compare the right traffic bars: Register Top-K streams each candidate once while HBM-heap traffic scales with $\\log_2 K$ swaps.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 65536,
            kNeighbors: 64,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["cubesphere", "topk"],
          canvasStage: "cubesphere-topk",
          focusHandles: [],
          hudIndices: [2],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the left cross-section shows the green **Search Radius** $r$ inside the outer red $3\\times 3\\times 3$ and inner purple $5\\times 5\\times 5$ hash cubes, while the right log-scale chart compares global memory traffic (in MB) between an **HBM Heap** (red) and **Register-Threshold Top-K** (green) at a modest stencil size ($K = 32$).\n\nA colleague makes two skeptical claims about these geometry optimizations: first, that shrinking physical search radius $r$ for fine boundary-layer meshes will change the `1.728x` cube-sphere efficiency ratio; and second, that because both Top-K methods read the same candidate points, their DRAM traffic ratio stays roughly flat across stencil sizes $K$. Put both claims to the test on the live canvas and find a dense-neighborhood regime where warp-register Top-K cuts DRAM sorting traffic by more than `4.5x` over an HBM heap.",
      tryPrompt: "Test whether the `1.728x` cube-sphere ratio depends on radius $r$, and find a dense-neighborhood regime where warp-register Top-K cuts DRAM sorting traffic by more than `4.5x` over an HBM heap.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 32,
        dimC: 64,
        tileSize: 64
      },
      visibleControls: ["kNeighbors", "nTokens"],
      visibleLayers: ["cubesphere", "topk"],
      canvasStage: "cubesphere-topk",
      focusHandles: ["radius"],
      hudIndices: [2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Find a dense-stencil regime where warp-register Top-K cuts DRAM sorting traffic by more than `4.5x` relative to an HBM heap.",
        hint: "Because an HBM binary heap performs $O(\\log_2 K)$ off-chip swaps per candidate while register Top-K streams once, how does changing neighborhood size $K$ alter the red-to-green traffic ratio?",
        check: (sim, params) =>
          Number(params.kNeighbors ?? 32) >= 80 && sim.topK.trafficReductionRatio > 4.5,
        progressText: (sim, params) =>
          `K=${Number(params.kNeighbors ?? 32)} · Reg Top-K ↓ ${sim.topK.trafficReductionRatio.toFixed(2)}× (${sim.topK.hbmHeapMB.toFixed(1)} vs ${sim.topK.regThresholdMB.toFixed(1)} MB)`
      },
      microCheck: {
        question:
          "A mesh-based CFD surrogate switches its fixed-radius neighbor hash from cell width $h = 1.0r$ ($3\\times 3\\times 3$ stencil) to cell width $h = 0.5r$ ($5\\times 5\\times 5$ stencil). Why does it inspect fewer false-positive points even though `125` cells are visited instead of `27`?",
        options: [
          "The outer bounding cube shrinks from side $3r$ (volume $27r^3$) to side $2.5r$ (volume $15.625r^3$), cutting wasted corner volume by $1.728\\times$.",
          "It replaces Euclidean $L_2$ distance checks with cheaper $L_1$ Manhattan distance inside HBM.",
          "It cuts the total cell-header lookup count in half so fewer cache lines are touched.",
          "It shrinks the query sphere radius from $r$ to $0.5r$ while keeping the same bounding cube."
        ],
        correctIndex: 0,
        hint: "If you multiply the cell count along one axis by the width of each cell ($3 \\times 1.0r$ versus $5 \\times 0.5r$), how do the two physical bounding-cube volumes compare?",
        explanation:
          "Even though $5^3 = 125$ tiny cells are queried instead of $3^3 = 27$ big cells, each cell is only $0.5r$ wide, so the combined bounding box shrinks from $(3r)^3 = 27r^3$ to $(2.5r)^3 = 15.625r^3$. Valid sphere fill jumps from `15.5%` to `26.8%`, eliminating `42%` of false-positive candidates."
      },
      takeaway: "A $5\\times 5\\times 5$ ($0.5r$) stencil trims 3D candidate rejections by a scale-invariant $1.728\\times$, while warp-register Top-K removes $O(\\log_2 K)$ HBM heap traffic.",
      whyExplanation:
        "You just refuted both skeptical claims. Because both sphere volume $\\frac{4}{3}\\pi r^3$ and cube volume $(2.5r)^3$ scale as $r^3$, the $1.728\\times$ rejection ratio is strictly invariant to physical radius $r$. Meanwhile, an HBM binary heap performs $O(\\log_2 K)$ off-chip swaps per candidate, so expanding dense stencils past $K = 80$ opens a `> 4.5x` DRAM gap over single-pass warp-register sorting. The honest engineering tradeoff: $5\\times 5\\times 5$ hashing inspects `125` cell headers (hurting ultra-sparse point clouds), and register Top-K faces per-thread register pressure if $K$ grows too large.",
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Cube-Sphere Fill Fraction",
        formula:
          "\\eta_{5^3} = \\frac{\\frac{4}{3}\\pi r^3}{(2.5r)^3} \\approx 26.81\\%, \\qquad \\eta_{3^3} = \\frac{\\frac{4}{3}\\pi r^3}{(3r)^3} \\approx 15.51\\%, \\qquad \\frac{V_{3^3}}{V_{5^3}} = 1.728",
        note: "Dense $y^+$ boundary layers get $1.728\\times$ fewer rejected candidates and multi-fold DRAM savings via register top-$K$.",
        citations: ["geotransolver2025"]
      }
    },
    {
      id: "register-topk-flashattn",
      title: "FlashAttention SRAM Tiling vs [N,K,C] HBM",
      bridgePages: [
        {
          id: "bridge-hash-to-flash",
          kicker: "Concept Bridge",
          title: "Streaming Attention Inside Tiny On-Chip SRAM",
          body: "Step 2 trimmed each mesh node's neighborhood down to its $K$ nearest points. Next, a geometric transformer runs **attention** across those $N$ nodes, comparing each node's **Query** ($Q$) against neighbor **Keys** ($K$) to blend neighbor **Values** ($V$) of width $C$ (**head dimension**). Naive attention writes the huge $[N, K]$ score table and $[N, K, C]$ gathered tensor to slow **HBM** (top red bar) because standard softmax needs two global passes: one to find the row maximum and normalizer, and a second to weight values.\n\nEach GPU compute cluster (**Streaming Multiprocessor**, or **SM**) holds a tiny, blazing-fast on-chip scratchpad called **SRAM** (`128 KB` on L4, `228 KB` on H100). **FlashAttention** slices $Q$, $K$, and $V$ into `2`-byte half-precision (`fp16`/`bf16`) tiles of $B$ rows and runs **online softmax** right inside SRAM.\n\nWhenever a new key tile raises the running maximum from $m$ to $m_{\\mathrm{new}}$, multiplying prior sums by $e^{m - m_{\\mathrm{new}}}$ keeps softmax exact while writing only compact $O$ back to HBM (green bar), provided the tile footprint $2(3BC + B^2)\\,\\mathrm{bytes}$ fits inside the chip's SRAM ceiling.",
          callout: "Green HBM bandwidth savings hold only when the on-chip SRAM tile footprint stays inside the target GPU's per-SM scratchpad ceiling.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 65536,
            kNeighbors: 96,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["flash"],
          canvasStage: "flash-only",
          focusHandles: [],
          hudIndices: [3],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, a FlashAttention kernel configured for an H100 (`228 KB` SRAM/SM) has been ported directly onto an edge NVIDIA L4 (`128 KB` SRAM/SM). At $B = 128$ and $C = 128$, the bottom **On-Chip SRAM Tile Footprint** bar sits at `160 KB`, spilling past the dashed `L4 128 KB` ceiling (a **hardware memory-spill artifact** that forces registers and intermediate tiles back into slow off-chip GDDR6).\n\nA teammate inspects this overflow and warns that fitting the kernel onto L4 must sacrifice model quality, arguing that shrinking tile block size $B$ would truncate softmax over smaller neighborhoods and leave head dimension $C$ as the only valid fix. Test their assumption on the live SRAM budget and bring the streaming attention kernel cleanly inside L4's `128 KB` ceiling while keeping multi-fold HBM traffic savings.",
      tryPrompt: "Resolve the L4 on-chip SRAM overflow so the streaming attention tile fits inside `128 KB` while preserving large HBM traffic savings, and test whether tile width $B$ or head dimension $C$ is forced to change.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 96,
        dimC: 128,
        tileSize: 128
      },
      visibleControls: ["tileSize", "dimC"],
      visibleLayers: ["flash"],
      canvasStage: "flash-only",
      focusHandles: [],
      hudIndices: [3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Eliminate the L4 on-chip SRAM overflow so all resident attention tiles fit cleanly within the `128 KB` per-SM scratchpad.",
        hint: "In $\\mathrm{SRAM}_{\\mathrm{tile}} \\approx 2(3BC + B^2)\\,\\mathrm{bytes}$, which two parameters set the on-chip footprint, and which one changes hardware tiling without altering exact online-softmax math?",
        check: (sim) => sim.flashAttn.fitsL4Sram,
        progressText: (sim) =>
          `SRAM Tile: ${sim.flashAttn.sramTileKB.toFixed(1)} KB / 128 KB L4 · HBM ↓ ${sim.flashAttn.hbmSavingsRatio.toFixed(1)}×`
      },
      microCheck: {
        question:
          "How does FlashAttention compute exact softmax across all $K$ neighbors when tile size $B < K$, without ever writing the $[N, K]$ score matrix to HBM?",
        options: [
          "It tracks running row maxima $m$ and normalizers $\\ell$ inside on-chip SRAM, rescaling prior partial sums by $e^{m - m_{\\mathrm{new}}}$ whenever a new tile brings a larger maximum.",
          "It approximates softmax with a linear kernel so blocks can be summed independently without normalization.",
          "It quantizes the full $[N, K]$ score matrix to `4`-bit integers so it fits inside L2 cache.",
          "It averages neighbor key vectors into a single summary key per tile before taking dot products."
        ],
        correctIndex: 0,
        hint: "When a new key tile raises the running row maximum from $m$ to $m_{\\mathrm{new}}$, what exponential factor rescales the earlier denominator $\\ell$ to the new base?",
        explanation:
          "Online softmax tracks the running maximum $m$ and denominator $\\ell$ inside SRAM. Whenever a new tile raises $m$ to $m_{\\mathrm{new}}$, multiplying prior sums by $e^{m - m_{\\mathrm{new}}}$ preserves exact mathematical equivalence to two-pass softmax over all $K$ neighbors without touching HBM."
      },
      takeaway: "Online-softmax SRAM tiling eliminates $[N, K, C]$ HBM writes, and tile width $B$ adapts the footprint to chip SRAM without changing the mathematical attention output.",
      whyExplanation:
        "You just refuted the teammate's warning and solved a classic H100-to-L4 kernel-porting bug. Because online softmax updates $(m, \\ell)$ and rescales prior accumulators by $e^{m - m_{\\mathrm{new}}}$ across blocks, tile width $B$ is purely a hardware scheduling parameter: shrinking $B$ drops $2(3BC + B^2)$ cleanly beneath L4's `128 KB` ceiling without changing the exact attention output at all (unlike shrinking head dimension $C$, which changes model architecture). The honest tradeoff: overly tiny tiles reload $Q$ blocks more often and lower arithmetic intensity per SRAM pass.",
      camera: { scale: 1.08, nx: 0.50, ny: 0.52 },
      formalization: {
        label: "Formalize: Online Softmax Rescaling",
        formula: "m_{\\mathrm{new}} = \\max(m, \\tilde{m}), \\qquad \\ell_{\\mathrm{new}} = e^{m - m_{\\mathrm{new}}}\\ell + e^{\\tilde{m} - m_{\\mathrm{new}}}\\tilde{\\ell}",
        note: "Keeping $(B_r, B_c)$ tiles in SRAM cuts attention DRAM traffic from $O(NKC)$ to $O(NC)$.",
        citations: ["dao2022flashattn", "flare2025"]
      }
    },
    {
      id: "aoti-dispatch-waterfall",
      title: "AOTI C++20 vs Eager Python Dispatch Waterfall",
      bridgePages: [
        {
          id: "bridge-flash-to-aoti",
          kicker: "Concept Bridge",
          title: "When CPU Python Dispatch Becomes Slower Than the GPU",
          body: "Steps 1 through 3 squeezed maximum speed out of the GPU itself: raising Roofline intensity, tightening 3D spatial hashes, sorting in warp registers, and tiling FlashAttention inside SRAM. Yet once GPU kernels finish in a few hundred microseconds, a new wall dominates on the **CPU host**.\n\nIn **eager Python**, the interpreter dispatches layers one by one, paying roughly `1.85 ms` of fixed CPU overhead plus microsecond **kernel launch gaps** where the GPU sits idle: $T_{\\mathrm{step}} = T_{\\mathrm{host}} + T_{\\mathrm{launch}} + T_{\\mathrm{GPU}}(N)$. Crucially, this millisecond stall is a **software runtime artifact**, not a limit of GPU silicon.\n\n**PyTorch AOTI (Ahead-of-Time Inductor)** compiles the model offline into a standalone **C++20** library and bundles kernels into **fused CUDA graphs** (replaying the whole chain in one launch). That collapses CPU host overhead to `~0.03 ms`, unlocking real-time robotics and interactive CAD.",
          callout: "Next screen: compare Eager Python, TorchInductor, and compiled AOTI C++20 step latency across mesh scales.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 24576,
            kNeighbors: 64,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["aoti"],
          canvasStage: "aoti-only",
          focusHandles: [],
          hudIndices: [4],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On the **AOTI C++20 Dispatch Waterfall**, each horizontal bar splits one neural-physics step into three millisecond components: **Red** is CPU Python host overhead, **Amber** is GPU kernel launch gaps, and **Blue** is actual GPU math and memory work. Right now, at $N = 98{,}304$ mesh nodes, blue GPU compute dominates all three rows and AOTI's speedup looks modest.\n\nAn engineer benchmarks this `98k`-node offline CFD mesh and concludes that because larger meshes execute more math, ahead-of-time C++20 compilation matters *most* on huge meshes and offers even smaller speedups on compact real-time robotics meshes. Falsify that scaling claim on the live waterfall by finding a mesh-size and accelerator regime where compiled AOTI C++20 delivers at least a `3.5x` end-to-end speedup over eager Python.",
      tryPrompt: "Falsify the engineer's scaling claim by finding a real-time mesh regime where compiled AOTI C++20 exceeds a `3.5x` step speedup over eager Python.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 98304,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleControls: ["nTokens", "gpuId"],
      visibleLayers: ["aoti"],
      canvasStage: "aoti-only",
      focusHandles: [],
      hudIndices: [4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Find the latency-sensitive mesh regime where host dispatch dominates step time and AOTI C++20 speedup reaches at least `3.5x`.",
        hint: "In $T_{\\mathrm{step}} = T_{\\mathrm{host}} + T_{\\mathrm{launch}} + T_{\\mathrm{GPU}}(N)$, which term stays constant as node count $N$ changes, and how does shrinking $T_{\\mathrm{GPU}}(N)$ affect $T_{\\mathrm{eager}} / T_{\\mathrm{AOTI}}$?",
        check: (sim, params) =>
          Number(params.nTokens ?? 98304) <= 24576 &&
          (sim.aoti[2]?.speedupVsEager ?? 0) >= 3.5,
        progressText: (sim, params) =>
          `N=${Number(params.nTokens ?? 98304)} · AOTI Speedup: ${(sim.aoti[2]?.speedupVsEager ?? 1).toFixed(2)}× (target ≥ 3.5×)`
      },
      microCheck: {
        question:
          "A robot controller runs a neural physics model at `500 Hz` (`2.0 ms` budget per step) on a `16,384`-node mesh. Eager Python takes `2.4 ms` (`1.85 ms` CPU dispatch + `0.25 ms` launch gaps + `0.30 ms` GPU compute). Which change actually meets the `2.0 ms` deadline?",
        options: [
          "Upgrading to a GPU with double the Tensor Cores while staying in eager Python.",
          "Compiling the model with AOTI C++20 and fused CUDA graphs to collapse CPU dispatch and launch gaps.",
          "Increasing the mesh size $N$ to `131,072` nodes so GPU compute utilization exceeds `90%`.",
          "Batching `8` sequential control frames together before issuing a single eager Python call."
        ],
        correctIndex: 1,
        hint: "If CPU host dispatch plus launch gaps already sum to `2.10 ms`, what would eager latency be even if GPU compute time dropped to `0.00 ms`?",
        explanation:
          "Even an infinitely fast GPU (`0.00 ms` compute) would still take `2.10 ms` under eager Python because CPU host dispatch and launch gaps happen outside the GPU. AOTI C++20 with CUDA graphs collapses host overhead to `~0.03 ms`, finishing the step in roughly `0.35 ms` (whereas batching `8` sequential control frames violates real-time `2.0 ms` latency)."
      },
      takeaway: "AOTI C++20 compilation with fused CUDA graphs eliminates roughly `1.85 ms` of fixed Python dispatch overhead, unlocking real-time closed-loop neural physics.",
      whyExplanation:
        "You just refuted the engineer's claim via Amdahl's law on the CPU-GPU boundary. Because eager Python pays a nearly constant `~1.85 ms` host tax per step regardless of $N$, huge meshes mask that red bar behind multi-millisecond GPU compute, whereas compact `<= 24k`-node real-time meshes spend most of their wall clock waiting on the CPU interpreter. Ahead-of-time C++20 compilation plus CUDA graphs removes that red bar for `> 3.5x` speedups. The honest engineering tradeoff: AOTI and CUDA graphs require static or bucketed tensor shapes and offline compilation, adding complexity for dynamically remeshed topologies.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Host-Dispatch Latency Budget",
        formula: "T_{\\mathrm{step}} = T_{\\mathrm{host}} + T_{\\mathrm{launch}} + T_{\\mathrm{GPU}}(N), \\qquad \\frac{T_{\\mathrm{eager}}}{T_{\\mathrm{AOTI}}} \\gg 1 \\;(\\text{small } N)",
        note: "Dropping Python dispatch from $1.85\\,\\mathrm{ms}$ to $0.03\\,\\mathrm{ms}$ and fusing launches cuts step latency more than $3.5\\times$ on small real-time meshes.",
        citations: ["flare2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab09-q1-ridge-point",
      title: "Why L4 Has a Higher Ridge Point Than H100",
      question:
        "NVIDIA L4 offers $121\\,\\mathrm{TFLOP/s}$ compute and $300\\,\\mathrm{GB/s}$ GDDR6 ($I^* \\approx 403\\,\\mathrm{FLOP/B}$), whereas H100 offers $989\\,\\mathrm{TFLOP/s}$ and $3350\\,\\mathrm{GB/s}$ HBM3 ($I^* \\approx 295\\,\\mathrm{FLOP/B}$). A colleague claims a physics operator at $I = 350\\,\\mathrm{FLOP/B}$ must be Compute-Bound on the slower L4 and Memory-Bound on the faster H100. What is the flaw in their claim?",
      options: [
        "Both GPUs are strictly Memory-Bound at $I = 350\\,\\mathrm{FLOP/B}$ because GEMM is the only compute-bound operator.",
        "They inverted the comparison: $350 > 295.2$ saturates H100's compute ceiling, whereas $350 < 403.3$ leaves the kernel bandwidth-starved on L4's narrower GDDR6 pipe.",
        "Ridge points depend only on clock frequency, so L4 and H100 share the same $I^*$ once normalized by core count.",
        "Moving from GDDR6 to HBM3 lowers operational intensity $I$ of the algorithm by `11x`."
      ],
      correctIndex: 1,
      hint: "Compare $I = 350\\,\\mathrm{FLOP/B}$ against each chip's ridge point $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$: on which side of the knee does `350` fall on each GPU?",
      explanation:
        "Because H100's `3350 GB/s` HBM3 pipe is `11.2x` wider than L4's `300 GB/s` GDDR6 while peak compute is `8.2x` higher, H100 has a *lower* ridge point (`295.2` vs `403.3 FLOP/B`). Thus $I = 350\\,\\mathrm{FLOP/B}$ already reaches peak compute on H100 ($350 > 295.2$) while still stalling on memory bandwidth on L4 ($350 < 403.3$)."
      ,
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline"],
      hudIndices: [0, 1]
    },
    {
      id: "lab09-q2-cubesphere-ratio",
      title: "Cube-Sphere Fill Efficiency",
      question:
        "A 3D fixed-radius neighbor search inspects `1,000` candidate points per query under a $3\\times 3\\times 3$ hash stencil ($h = 1.0r$). If you halve cell width to $h = 0.5r$ ($5\\times 5\\times 5$ stencil) on the same uniform point cloud, roughly how many candidate points are tested per query and why?",
      options: [
        "Roughly `4,630` candidates, because $125 / 27 \\approx 4.63$ times as many hash cells are visited.",
        "Still `1,000` candidates, because both stencils enclose the identical physical search sphere of radius $r$.",
        "Roughly `579` candidates ($1.728\\times$ fewer), because the bounding cube shrinks from $(3r)^3 = 27r^3$ to $(2.5r)^3 = 15.625r^3$.",
        "Roughly `125` candidates, because halving cell width cuts 3D search volume by $2^3 = 8\\times$."
      ],
      correctIndex: 2,
      hint: "What is the physical side length of `3` cells of width $1.0r$ versus `5` cells of width $0.5r$, and how does their volume ratio $27r^3 / 15.625r^3$ scale the candidate count?",
      explanation:
        "Even though $5^3 = 125$ cells are indexed instead of $3^3 = 27$, each cell has one-eighth the volume, so the total bounding cube shrinks from $(3r)^3 = 27r^3$ to $(2.5r)^3 = 15.625r^3$. That cuts candidate checks by $27 / 15.625 = 1.728\\times$ (`1,000 / 1.728 ≈ 579`), lifting sphere fill from `15.5%` to `26.8%`.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["cubesphere", "topk"],
      hudIndices: [2]
    },
    {
      id: "lab09-q3-reg-topk",
      title: "Register Top-K vs HBM Heap",
      question:
        "As a geometric transformer widens its local stencil from $K = 16$ to $K = 128$ neighbors per mesh node, why does the DRAM traffic gap between an HBM priority heap and warp-register Top-K widen sharply?",
      options: [
        "Because warp-register Top-K skips distance evaluation for candidates beyond index `32`.",
        "Because per-thread registers compress `fp32` coordinates by `8x` before reading them from DRAM.",
        "Because an HBM heap must re-hash all $N$ mesh points whenever $K$ exceeds a warp size of `32`.",
        "Because maintaining a binary heap in global HBM triggers $O(\\log_2 K)$ off-chip read-and-write swaps per candidate, whereas register Top-K streams candidates from DRAM once."
      ],
      correctIndex: 3,
      hint: "How many off-chip global memory trips does sifting a candidate into a global binary heap take compared to comparing against a running threshold held in warp registers?",
      explanation:
        "A global HBM binary heap performs $O(\\log_2 K)$ uncoalesced off-chip reads and writes as candidates sift up and down the tree, so traffic grows rapidly with $K$. Holding running thresholds inside per-thread warp registers streams each candidate coordinate from DRAM once, slashing memory traffic multi-fold at large $K$.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 96,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["cubesphere", "topk"],
      hudIndices: [2]
    },
    {
      id: "lab09-q4-sram-overflow",
      title: "Sizing FlashAttention Tiles to Chip SRAM",
      question:
        "You port a FlashAttention kernel with Tile $B = 128$ and Head Dim $C = 128$ (`160 KB` tile footprint) from an H100 (`228 KB` SRAM/SM) to an L4 (`128 KB` SRAM/SM). What fails, and how do you fix it without altering the learned model's mathematical outputs?",
      options: [
        "The `160 KB` tile overflows L4's `128 KB` per-SM SRAM and spills to GDDR6; shrinking Tile $B$ (e.g., to `64`) fits on-chip while preserving exact online-softmax outputs.",
        "Online softmax loses normalization accuracy on GDDR6 unless head dimension $C$ is halved to `64`.",
        "Shrinking Tile $B$ truncates each query's attention window, so the only lossless fix is storing $[N, K]$ scores in HBM.",
        "The tile still fits because `160 KB` is shared across all SMs on the L4 rather than per SM."
      ],
      correctIndex: 0,
      hint: "Compare the `160 KB` per-SM tile against L4's `128 KB` per-SM scratchpad ceiling, and ask whether tile size $B$ changes exact online-softmax math?",
      explanation:
        "At $B = 128$ and $C = 128$, the resident $Q/K/V$ and score tile (`160 KB`) exceeds L4's `128 KB` per-SM SRAM even though it fits H100's `228 KB`. Reducing tile width $B$ keeps the exact online-softmax result identical while eliminating GDDR6 register spills.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 96,
        dimC: 128,
        tileSize: 128
      },
      visibleLayers: ["flash"],
      hudIndices: [3]
    },
    {
      id: "lab09-q5-aoti-regime",
      title: "When AOTI Gives Its Biggest Speedup",
      question:
        "Suppose eager Python pays a fixed `2.10 ms` host-plus-launch tax, AOTI C++20 pays `0.05 ms`, and GPU compute takes `0.40 ms` on a `16k`-node mesh versus `4.00 ms` on a `131k`-node mesh. How do the end-to-end AOTI speedups compare across the two mesh sizes?",
      options: [
        "Speedup is larger on the `131k`-node mesh because more nodes trigger more Python kernel launches per layer.",
        "Speedup is much larger on the `16k`-node mesh (`~5.6x`: `2.50 / 0.45 ms`) than on the `131k`-node mesh (`~1.5x`: `6.10 / 4.05 ms`), because fixed host dispatch dominates when GPU time is short.",
        "Both meshes achieve the exact same `42x` speedup ratio (`2.10 / 0.05`) because host overhead scales proportionally with $N$.",
        "Speedup drops below `1.0x` on the `16k`-node mesh because CUDA graph replay is slower than eager Python at small $N$."
      ],
      correctIndex: 1,
      hint: "Compute $T_{\\mathrm{eager}} / T_{\\mathrm{AOTI}} = (2.10 + T_{\\mathrm{GPU}}) / (0.05 + T_{\\mathrm{GPU}})$ for $T_{\\mathrm{GPU}} = 0.40\\,\\mathrm{ms}$ versus $4.00\\,\\mathrm{ms}$; which regime gains more?",
      explanation:
        "Because host dispatch is independent of node count $N$, small real-time meshes (`0.40 ms` GPU time) drop from `2.50 ms` to `0.45 ms` (`5.6x` faster), whereas large offline meshes (`4.00 ms` GPU time) drop from `6.10 ms` to `4.05 ms` (`1.5x` faster) as GPU compute masks the fixed host savings.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 16384,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["aoti"],
      canvasStage: "aoti-only",
      hudIndices: [4]
    }
  ],
  diveDeeper: [
    {
      id: "dd-09-intro-1",
      slideIds: ["intro-0-overview", "intro-1-problem"],
      title: "Williams et al. Roofline Bound & Hierarchical Cache Ceilings",
      category: "systems",
      markdown:
        "The Roofline model [@williams2009roofline] bounds attainable throughput by $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$, where $I = \\mathrm{FLOPs} / \\mathrm{Bytes}_{\\mathrm{DRAM}}$ counts arithmetic work per actual off-chip byte transferred rather than logical array size. In hierarchical memory systems (registers, L1/SRAM, L2, HBM), each cache level defines a higher-slope ceiling; kernel fusion increases $I$ by keeping producer-consumer intermediates inside registers and L1 so only compulsory input/output reads cross the DRAM boundary, leaving the mathematical operator unchanged.",
      formula: "P_{\\mathrm{att}}(I) = \\min\\!\\big(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW}_{\\mathrm{DRAM}}\\big), \\qquad I = \\frac{\\mathrm{FLOPs}}{\\mathrm{Bytes}_{\\mathrm{compulsory}} + \\mathrm{Bytes}_{\\mathrm{spill}}}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-09-intro-2",
      slideId: "intro-2-loglog",
      title: "Log-Log Roofline Geometry & Blocked GEMM Intensity Derivation",
      category: "systems",
      markdown:
        "Taking $\\log_{10}$ of $P_{\\mathrm{mem}} = I \\cdot \\mathrm{BW}$ yields $\\log_{10} P_{\\mathrm{mem}} = \\log_{10} I + \\log_{10} \\mathrm{BW}$, a unit-slope line whose intercept directly encodes memory bandwidth [@williams2009roofline]. For a square half-precision (`2` B) matrix block of side $B$, tiled `GEMM` executes $2B^3$ FLOPs (multiply-accumulate) while loading/storing $3B^2$ elements ($6B^2$ bytes), giving $I_{\\mathrm{GEMM}}(B) = B / 3\\,\\mathrm{FLOP/B}$. By contrast, streaming reductions like Naive Softmax perform $O(1)$ ops per element across three DRAM passes, pinning them near $I \\approx 1.8\\,\\mathrm{FLOP/B}$ regardless of problem size.",
      formula: "\\log_{10} P_{\\mathrm{mem}}(I) = \\log_{10} I + \\log_{10} \\mathrm{BW}, \\qquad I_{\\mathrm{GEMM}}(B) = \\frac{2B^3}{6B^2\\,\\mathrm{bytes}} = \\frac{B}{3}\\,\\mathrm{FLOP/B}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-09-intro-3",
      slideId: "intro-3-l4-h100",
      title: "GDDR6 vs HBM3 Bus Architecture and Precision-Induced Ridge Shift",
      category: "systems",
      markdown:
        "Hardware balance is governed by $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$ [@williams2009roofline]. L4 uses a narrow `192`-bit GDDR6 bus (`300 GB/s`) with `121 TFLOP/s` dense `bf16` ($I^* \\approx 403.3$), whereas H100 SXM stacks `5120`-bit HBM3 (`3350 GB/s`) alongside `989 TFLOP/s` `bf16` ($I^* \\approx 295.2$). A crucial edge case arises when dropping precision from `bf16` to `fp8`: peak Tensor Core throughput doubles (`1979 TFLOP/s` on H100) while memory bytes halve only if activations also store in `fp8`; if weights/activations stay `bf16` during memory loads, $I^*$ doubles and previously compute-bound layers flip back to memory-bound.",
      formula: "I^*_{\\mathrm{L4}} = \\frac{121\\,\\mathrm{TF/s}}{0.300\\,\\mathrm{TB/s}} \\approx 403.3, \\qquad I^*_{\\mathrm{H100}} = \\frac{989\\,\\mathrm{TF/s}}{3.350\\,\\mathrm{TB/s}} \\approx 295.2\\,\\mathrm{FLOP/B}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-09-intro-4",
      slideId: "intro-4-roadmap",
      title: "Amdahl Bottleneck Stacking & Harmonic Throughput Composition",
      category: "architecture",
      markdown:
        "Real-time 3D neural physics pipelines such as GeoTransolver [@geotransolver2025] and FLARE [@flare2025] chain spatial hashing, neighbor Top-$K$, tiled attention [@dao2022flashattn], and host dispatch. Because stage latencies sum ($T_{\\mathrm{frame}} = \\sum_k T_k$), aggregate effective throughput is the work-weighted harmonic mean of stage rates: accelerating a stage that accounts for fraction $f$ of runtime caps total speedup at $1 / (1 - f)$. Co-designing all four layers is therefore mandatory once FlashAttention eliminates the $[N, K, C]$ attention wall.",
      formula: "T_{\\mathrm{frame}} = T_{\\mathrm{hash}} + T_{\\mathrm{topK}} + T_{\\mathrm{attn}} + T_{\\mathrm{host}}, \\qquad S_{\\max}(f) = \\frac{1}{1 - f}",
      citations: ["geotransolver2025", "flare2025", "dao2022flashattn"]
    },
    {
      id: "dd-09-step-1",
      slideId: "hardware-roofline",
      title: "Sub-Roofline Latency Stalls, Occupancy, and Precision Tradeoffs",
      category: "systems",
      markdown:
        "Ideal Tensor Core utilization equals $U(I) = \\min(1,\\; I / I^*)$ [@williams2009roofline], yet real kernels frequently run *below* both roofline ceilings due to low warp occupancy, uncoalesced global loads (wasting `128`-byte cache-line sectors), or shared-memory bank conflicts. Below $I^*$, every `2x` DRAM cut via fusion yields up to `2x` speedup; above $I^*$, memory compression yields zero gain, requiring algorithmic FLOP reductions such as low-rank latent attention [@flare2025], structured sparsity, or `fp8` Tensor Core paths.",
      formula: "U_{\\mathrm{compute}}(I) = \\frac{P_{\\mathrm{att}}(I)}{P_{\\mathrm{peak}}} = \\min\\!\\left(1,\\; \\frac{I}{I^*}\\right)",
      citations: ["williams2009roofline", "flare2025"]
    },
    {
      id: "dd-09-bridge-2a",
      slideId: "bridge-roofline-to-hash-a",
      title: "Uniform Spatial Hash Bounds & Diminishing Returns Beyond h = 0.5r",
      category: "theory",
      markdown:
        "For worst-case query placement next to a cell face, a uniform 3D grid of width $h$ must visit $m = \\lceil r/h \\rceil$ cells on each side, enclosing cube volume $((2m+1)h)^3$ [@geotransolver2025]. Setting $h = r$ ($m = 1$) gives $(3r)^3 = 27r^3$ (`15.51%` sphere fill), while $h = 0.5r$ ($m = 2$) gives $(2.5r)^3 = 15.625r^3$ (`26.81%` fill, $1.728\\times$ fewer false positives). Pushing further to $h = r/3$ ($m = 3$) shrinks volume only modestly to $(2.33r)^3 \\approx 12.7r^3$ while exploding cell-header lookups from `125` to $7^3 = 343$, making $h = 0.5r$ the practical Pareto knee.",
      formula: "\\eta(m, h) = \\frac{\\frac{4}{3}\\pi r^3}{\\big((2m+1)h\\big)^3}, \\qquad \\frac{V_{3^3}}{V_{5^3}} = \\frac{27}{15.625} = 1.728",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-09-bridge-2b",
      slideId: "bridge-roofline-to-hash-b",
      title: "Warp-Shuffle Register Top-K & Hardware Register-Spill Cliff",
      category: "systems",
      markdown:
        "A `32`-thread CUDA warp exchanges register values in `1` to `2` cycles via `__shfl_sync` without touching shared memory or HBM. Whereas a global HBM binary heap triggers $O(\\log_2 K)$ uncoalesced off-chip reads and writes per accepted candidate, register-threshold filtering streams candidate coordinates from DRAM once [@williams2009roofline; @geotransolver2025]. The critical hardware edge case is the `255`-register-per-thread cap: if $K$ is too large to hold per-thread state in registers, the compiler silently spills into *local memory* (backed by DRAM), erasing the bandwidth gain unless bitonic warp-distributed registers are used.",
      formula: "\\mathrm{Bytes}_{\\mathrm{heap}} \\propto N M_{\\mathrm{cand}} \\log_2 K, \\qquad \\mathrm{Bytes}_{\\mathrm{reg}} \\propto N (M_{\\mathrm{cand}} + K)",
      citations: ["williams2009roofline", "geotransolver2025"]
    },
    {
      id: "dd-09-step-2",
      slideId: "cube-sphere-rejection",
      title: "Scale Invariance vs. Anisotropic Boundary-Layer Load Imbalance",
      category: "theory",
      markdown:
        "Because $\\frac{4}{3}\\pi r^3$ and $(2.5r)^3$ both scale strictly as $r^3$, the fill fraction $\\eta_{5^3} \\approx 26.81\\%$ is invariant to physical radius $r$ on uniform densities [@geotransolver2025]. On high-Reynolds-number aerodynamic wings, however, extreme $y^+$ wall clustering packs orders of magnitude more nodes into near-wall cells than freestream cells, creating severe warp divergence and load imbalance inside uniform hash buckets unless cells are Morton-sorted, sub-chunked across warps, or paired with multi-resolution octrees.",
      formula: "\\frac{\\partial \\eta_{5^3}}{\\partial r} = 0, \\qquad \\frac{\\mathrm{Bytes}_{\\mathrm{heap}}}{\\mathrm{Bytes}_{\\mathrm{reg}}} \\propto \\log_2 K",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-09-bridge-3",
      slideId: "bridge-hash-to-flash",
      title: "Exact Induction Proof of Online Softmax & FP32 Accumulation",
      category: "architecture",
      markdown:
        "Standard attention writes $[N, K]$ logits and $[N, K, C]$ gathered values to HBM ($O(NKC)$ traffic). FlashAttention [@dao2022flashattn] maintains $(m, \\ell, O)$ per query row in SRAM: when block $j$ yields local max $\\tilde{m}$ and unnormalized sum $\\tilde{\\ell}$, setting $m_{\\mathrm{new}} = \\max(m, \\tilde{m})$ and rescaling prior accumulators by $e^{m - m_{\\mathrm{new}}} \\le 1$ is algebraically exact by induction over blocks. Crucially, subtracting $m_{\\mathrm{new}}$ prevents `fp16`/`bf16` exponential overflow, while keeping running $(\\ell, O)$ in `fp32` prevents catastrophic underflow across long neighbor lists.",
      formula: "O_{\\mathrm{new}} = \\frac{\\ell\\, e^{m - m_{\\mathrm{new}}} O + e^{\\tilde{m} - m_{\\mathrm{new}}}\\tilde{P}V}{\\ell_{\\mathrm{new}}}",
      citations: ["dao2022flashattn"]
    },
    {
      id: "dd-09-step-3",
      slideId: "register-topk-flashattn",
      title: "Per-SM SRAM Occupancy Cliffs & Low-Rank FLARE Compression",
      category: "systems",
      markdown:
        "Holding half-precision (`2` B) tiles $Q, K, V$ plus the $(B_r, B_c)$ score tile uses roughly $2(B_r C + 2 B_c C + B_r B_c)$ bytes of per-SM SRAM [@dao2022flashattn]. At $B = 128, C = 128$, this reaches `160 KB` (fitting H100's `228 KB` yet spilling L4's `128 KB`). Beyond strict fitting, GPU occupancy introduces a second cliff: consuming `> 64 KB` per thread block on L4 allows only `1` resident block per SM, starving latency hiding when memory stalls occur. For massive meshes ($N > 10^5$), low-rank physics-attention engines like FLARE [@flare2025] project keys onto $M \\ll N$ latent tokens to cut $O(N^2)$ to $O(NM)$.",
      formula: "\\mathrm{SRAM}_{\\mathrm{tile}} \\approx 2\\,(B_r C + 2 B_c C + B_r B_c)\\;\\mathrm{bytes} \\le \\frac{\\mathrm{SRAM}_{\\mathrm{SM}}}{N_{\\mathrm{blocks}}}",
      citations: ["dao2022flashattn", "flare2025"]
    },
    {
      id: "dd-09-bridge-4",
      slideId: "bridge-flash-to-aoti",
      title: "AOTI C++20 Codegen, CUDA Graph Constraints & Dynamic Shapes",
      category: "systems",
      markdown:
        "Eager PyTorch routes every layer through CPython reference counting, dispatcher keys, and separate `cudaLaunchKernel` calls (`5` to `20 μs` each), totaling `~1.85 ms` across a deep physics model. PyTorch AOTI compiles the graph into standalone C++20 code and captures fused Triton kernels inside one CUDA Graph replay (`~0.03 ms` host cost) [@flare2025]. The systems constraint is graph immutability: CUDA graphs freeze device memory pointers and forbid mid-graph host synchronization, so variable-size meshes require shape-bucketed graphs or masked padding to maximum node count.",
      formula: "T_{\\mathrm{eager}} = T_{\\mathrm{py}} + \\sum_{i=1}^{L} (t_{\\mathrm{launch}, i} + t_{\\mathrm{gpu}, i}) \\gg T_{\\mathrm{AOTI}} = t_{\\mathrm{graph}} + T_{\\mathrm{fused}}(N)",
      citations: ["flare2025"]
    },
    {
      id: "dd-09-step-4",
      slideId: "aoti-dispatch-waterfall",
      title: "CPU-GPU Queue Pipelining & Amdahl Scaling at Small Mesh Counts",
      category: "systems",
      markdown:
        "GPUs execute asynchronously from a host command queue: whenever $T_{\\mathrm{GPU}}(N) > T_{\\mathrm{host}}$, the CPU stays ahead of the GPU and hides Python dispatch latency behind active math. The moment mesh size $N$ shrinks into the `8k` to `24k` real-time control regime ($T_{\\mathrm{GPU}}(N) < T_{\\mathrm{host}} \\approx 1.85\\,\\mathrm{ms}$), the command queue drains dry and idle bubbles open between every kernel [@flare2025; @williams2009roofline]. In this latency-bound limit, AOTI speedup approaches $(T_{\\mathrm{host,eager}} + T_{\\mathrm{launch}}) / T_{\\mathrm{host,AOTI}}$, deciding whether `500 Hz` control loops meet their deadline.",
      formula: "S_{\\mathrm{AOTI}}(N) = \\frac{T_{\\mathrm{host,eager}} + T_{\\mathrm{launch}} + c N}{T_{\\mathrm{host,AOTI}} + c' N} \\xrightarrow{N \\to 0} \\frac{T_{\\mathrm{host,eager}} + T_{\\mathrm{launch}}}{T_{\\mathrm{host,AOTI}}}",
      citations: ["flare2025", "williams2009roofline"]
    }
  ],
  initSim(params) {
    const sim: Lab09Sim = {
      workloadIntensity: 18,
      workloadPerfFrac: 1.0,
      sphereRadius: 1.0,
      animPulse: 0,
      rooflineL4: null as unknown as RooflineEval,
      rooflineH100: null as unknown as RooflineEval,
      cubeSphere: null as unknown as CubeSphereRejectionResult,
      topK: null as unknown as TopKTrafficResult,
      flashAttn: null as unknown as FlashAttnTilingResult,
      aoti: [],
      lastKey: "",
      activeLayers: { roofline: true, cubesphere: true, topk: false, flash: false, aoti: true }
    };
    ensureLab09(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.workloadIntensity = 18;
    sim.workloadPerfFrac = 1.0;
    sim.sphereRadius = 1.0;
    sim.animPulse = 0;
    sim.lastKey = "";
    ensureLab09(sim, params);
  },
  stepSim(sim, dt, params) {
    ensureLab09(sim, params);
    sim.animPulse = (sim.animPulse + dt * 1.4) % (Math.PI * 2);
  },
  getHud(sim, params) {
    ensureLab09(sim, params);
    const gpuId = (String(params.gpuId ?? "l4") === "h100" ? "h100" : "l4") as GpuId;
    const roof = gpuId === "h100" ? sim.rooflineH100 : sim.rooflineL4;
    const aotiBest = sim.aoti[2];
    return [
      {
        label: "Ridge I*",
        value: `${roof.ridgePoint.toFixed(1)}`,
        unit: "F/B",
        tone: "blue"
      },
      {
        label: "Attainable",
        value: `${roof.attainableTflops.toFixed(1)}`,
        unit: "TF/s",
        tone: roof.regime === "Compute-Bound" ? "green" : "orange"
      },
      {
        label: "5³ vs 3³",
        value: `${sim.cubeSphere.rejectionRatio.toFixed(2)}×`,
        tone: "purple"
      },
      {
        label: "Flash HBM",
        value: `${sim.flashAttn.hbmSavingsRatio.toFixed(1)}×↓`,
        tone: "green"
      },
      {
        label: "AOTI Speedup",
        value: `${aotiBest ? aotiBest.speedupVsEager.toFixed(2) : "1.00"}×`,
        tone: "blue"
      }
    ];
  },
  getHandles: buildLab09Handles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const lay = computeLayout(ctx.safe, sim.activeLayers);
    if (handleId === "workload") {
      sim.workloadIntensity = clamp(pxToIntensity(lay, ctx.x), 0.25, 1400);
    } else if (handleId === "radius") {
      const rEst = (ctx.x - lay.geomCx) / Math.max(10, lay.geomScale);
      sim.sphereRadius = clamp(rEst, 0.45, 1.2);
    }
    ensureLab09(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    ensureLab09(state.sim, state.params);
    const layers = getLayerFlags(state);
    state.sim.activeLayers = layers;
    const lay = computeLayout(safe, layers);
    const gpuId = (String(state.params.gpuId ?? "l4") === "h100" ? "h100" : "l4") as GpuId;
    const activeRoof = gpuId === "h100" ? state.sim.rooflineH100 : state.sim.rooflineL4;

    // 1. Log-Log Hardware Roofline (L4 GDDR6 vs H100 HBM3)
    if (layers.roofline) {
      drawPanelFrame(
        ctx,
        lay.roofPanel.x,
        lay.roofPanel.y,
        lay.roofPanel.w,
        lay.roofPanel.h,
        "Log-Log Hardware Roofline: NVIDIA L4 (GDDR6) vs H100 (HBM3)",
        `Active: ${activeRoof.gpu.name} · I*=${activeRoof.ridgePoint.toFixed(1)} FLOP/B · ${activeRoof.regime}`,
        PALETTE.blue
      );

      ctx.save();
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(lay.plotX, lay.plotY, lay.plotW, lay.plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(lay.plotX, lay.plotY, lay.plotW, lay.plotH);

      const xTicks = [1, 10, 100, 1000];
      for (const xt of xTicks) {
        const p = roofToPx(lay, xt, 1);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.07)";
        ctx.beginPath();
        ctx.moveTo(p.x, lay.plotY);
        ctx.lineTo(p.x, lay.plotY + lay.plotH);
        ctx.stroke();
        ctx.font = "500 9px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "center";
        ctx.fillText(String(xt), p.x, lay.plotY + lay.plotH + 13);
      }

      const yTicks = [1, 10, 100, 1000];
      for (const yt of yTicks) {
        const p = roofToPx(lay, 1, yt);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.07)";
        ctx.beginPath();
        ctx.moveTo(lay.plotX, p.y);
        ctx.lineTo(lay.plotX + lay.plotW, p.y);
        ctx.stroke();
        ctx.font = "500 9px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText(String(yt), lay.plotX - 6, p.y + 3);
      }

      ctx.font = "600 9.5px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText(
        "Operational Intensity I (FLOP / Byte)",
        lay.plotX + lay.plotW * 0.5,
        lay.plotY + lay.plotH + 27
      );

      const narrowRoof = lay.plotW < 340;
      const shortRoof = lay.plotH < 130;
      const drawRoofCurve = (gId: GpuId, color: string, isActive: boolean) => {
        const spec = GPU_SPECS[gId];
        const p0 = roofToPx(lay, 0.2, (0.2 * spec.bwGBs) / 1000);
        const pRidge = roofToPx(lay, spec.ridgePoint, spec.peakTflops);
        const pEnd = roofToPx(lay, 1500, spec.peakTflops);

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(pRidge.x, pRidge.y);
        ctx.lineTo(pEnd.x, pEnd.y);
        ctx.strokeStyle = color;
        ctx.lineWidth = isActive ? 2.8 : 1.6;
        if (!isActive) ctx.setLineDash([5, 4]);
        ctx.stroke();

        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = `${color}77`;
        ctx.lineWidth = 1.1;
        ctx.moveTo(pRidge.x, pRidge.y);
        ctx.lineTo(pRidge.x, lay.plotY + lay.plotH);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.beginPath();
        ctx.arc(pRidge.x, pRidge.y, isActive ? 4.5 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();

        const ridgeMinX = lay.plotX + (narrowRoof ? 40 : 58);
        const ridgeMaxX = lay.plotX + lay.plotW - (narrowRoof ? 40 : 58);
        const isH100 = gId === "h100";
        const pillY = isH100
          ? Math.max(lay.plotY + 28, pRidge.y - 10)
          : Math.min(lay.plotY + lay.plotH - 18, pRidge.y + 18);
        drawPillLabel(
          ctx,
          narrowRoof
            ? `${gId.toUpperCase()} ${spec.ridgePoint.toFixed(0)}`
            : `${gId.toUpperCase()} I*=${spec.ridgePoint.toFixed(1)}`,
          isH100 ? Math.max(ridgeMinX, pRidge.x - 8) : clamp(pRidge.x, ridgeMinX, ridgeMaxX),
          pillY,
          {
            align: isH100 ? "right" : "center",
            color,
            border: `${color}55`,
            font: narrowRoof
              ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
              : undefined,
            bounds: { x: lay.plotX, y: lay.plotY, w: lay.plotW, h: lay.plotH }
          }
        );
        ctx.restore();
      };

      drawRoofCurve("h100", PALETTE.purple, gpuId === "h100");
      drawRoofCurve("l4", PALETTE.blue, gpuId === "l4");

      // Direct Roofline Regime Labels ("Memory-Bound" vs "Compute-Bound")
      const activeSpec = GPU_SPECS[gpuId];
      const rampPt = roofToPx(lay, 6.5, (6.5 * activeSpec.bwGBs) / 1000);
      const roofMidPt = roofToPx(lay, 700, activeSpec.peakTflops);
      if (!shortRoof) {
        ctx.save();
        ctx.font = narrowRoof
          ? "600 8.5px Inter, ui-sans-serif, sans-serif"
          : "600 10px Inter, ui-sans-serif, sans-serif";
        ctx.fillStyle = PALETTE.orange;
        ctx.textAlign = "left";
        ctx.fillText(
          narrowRoof ? "Memory-Bound" : "Memory-Bound (I · BW)",
          clamp(rampPt.x - 10, lay.plotX + 6, lay.plotX + lay.plotW - 110),
          clamp(rampPt.y - 12, lay.plotY + 26, lay.plotY + lay.plotH - 22)
        );
        ctx.fillStyle = PALETTE.green;
        ctx.textAlign = "right";
        const cbY =
          gpuId === "h100"
            ? clamp(roofMidPt.y + 12, lay.plotY + 22, lay.plotY + lay.plotH - 34)
            : clamp(roofMidPt.y - 12, lay.plotY + 24, lay.plotY + lay.plotH - 22);
        ctx.fillText(
          narrowRoof ? "Compute-Bound" : "Compute-Bound (P_peak)",
          lay.plotX + lay.plotW - 6,
          cbY
        );
        ctx.restore();
      }

      const landmarks = [
        { name: narrowRoof ? "Softmax" : "Naive Softmax", i: 1.8, color: PALETTE.red },
        { name: narrowRoof ? "Top-K" : "Reg Top-K", i: 26, color: PALETTE.orange },
        { name: narrowRoof ? "Flash" : "FlashAttn", i: 190, color: PALETTE.green },
        { name: "GEMM", i: 640, color: PALETTE.ink }
      ];
      for (const lm of landmarks) {
        const evalLm = computeRooflinePoint(gpuId, lm.i);
        const lp = roofToPx(lay, lm.i, evalLm.attainableTflops);
        ctx.beginPath();
        ctx.arc(lp.x, lp.y, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = lm.color;
        ctx.fill();
        if (shortRoof && lm.i > 1 && lm.i < 500) continue;
        ctx.font = narrowRoof ? "600 8px ui-monospace, monospace" : "600 8.5px ui-monospace, monospace";
        ctx.fillStyle = lm.color;
        if (lm.i < 5) {
          ctx.textAlign = "left";
          ctx.fillText(lm.name, lp.x + 5, Math.min(lay.plotY + lay.plotH - 6, lp.y + 11));
        } else if (lm.i < 50) {
          ctx.textAlign = "left";
          ctx.fillText(lm.name, lp.x + 6, Math.min(lay.plotY + lay.plotH - 6, lp.y + 18));
        } else if (lm.i > 400) {
          ctx.textAlign = "right";
          const cbFloor =
            gpuId === "h100"
              ? clamp(roofMidPt.y + 12, lay.plotY + 22, lay.plotY + lay.plotH - 34) + 14
              : lp.y + 13;
          const gemmY =
            gpuId === "h100"
              ? Math.min(lay.plotY + lay.plotH - 6, Math.max(lp.y + 24, cbFloor))
              : Math.min(lay.plotY + lay.plotH - 6, lp.y + 13);
          ctx.fillText(lm.name, lp.x - 4, gemmY);
        } else {
          ctx.textAlign = gpuId === "h100" ? "right" : "center";
          ctx.fillText(
            lm.name,
            gpuId === "h100" ? lp.x - 5 : lp.x,
            gpuId === "l4"
              ? Math.max(lay.plotY + 12, lp.y - 10)
              : Math.min(lay.plotY + lay.plotH - 6, lp.y + 26)
          );
        }
      }

      const wp = roofToPx(lay, activeRoof.intensity, activeRoof.attainableTflops);
      ctx.strokeStyle = "rgba(27, 175, 122, 0.45)";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(wp.x, lay.plotY + lay.plotH);
      ctx.lineTo(wp.x, wp.y);
      ctx.stroke();
      ctx.setLineDash([]);

      drawPillLabel(
        ctx,
        narrowRoof
          ? `I=${activeRoof.intensity.toFixed(0)} → ${activeRoof.attainableTflops.toFixed(1)} TF/s (${activeRoof.computeUtilPct.toFixed(0)}%)`
          : `I=${activeRoof.intensity.toFixed(1)} F/B → ${activeRoof.attainableTflops.toFixed(1)} TF/s (${activeRoof.computeUtilPct.toFixed(0)}%)`,
        lay.plotX + 6,
        lay.plotY + 12,
        {
          align: "left",
          color: activeRoof.regime === "Compute-Bound" ? PALETTE.green : PALETTE.orange,
          border: activeRoof.regime === "Compute-Bound" ? PALETTE.green : PALETTE.orange,
          font: narrowRoof ? "600 8.8px ui-monospace, SFMono-Regular, Menlo, monospace" : undefined,
          bounds: { x: lay.plotX, y: lay.plotY, w: lay.plotW, h: lay.plotH }
        }
      );
      ctx.restore();
    }

    // 2. 3D Cube-Sphere Candidate Rejection (5x5x5 vs 3x3x3)
    if (layers.cubesphere) {
      drawPanelFrame(
        ctx,
        lay.geomPanel.x,
        lay.geomPanel.y,
        lay.geomPanel.w,
        lay.geomPanel.h,
        "3D Cube-Sphere Rejection (2D Slice)",
        `5³: ${(state.sim.cubeSphere.fine5FillFrac * 100).toFixed(1)}% vs 3³: ${(state.sim.cubeSphere.coarse3FillFrac * 100).toFixed(1)}%`,
        PALETTE.purple
      );

      const r = state.sim.sphereRadius;
      const cx = lay.geomCx;
      const cy = lay.geomCy;
      const sc = lay.geomScale;

      ctx.save();
      const s3 = 3.0 * r * sc;
      ctx.fillStyle = "rgba(227, 73, 72, 0.07)";
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.4;
      ctx.fillRect(cx - s3 * 0.5, cy - s3 * 0.5, s3, s3);
      ctx.strokeRect(cx - s3 * 0.5, cy - s3 * 0.5, s3, s3);
      for (let g = 1; g < 3; g++) {
        const off = -s3 * 0.5 + (g / 3) * s3;
        ctx.strokeStyle = "rgba(227, 73, 72, 0.28)";
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(cx + off, cy - s3 * 0.5);
        ctx.lineTo(cx + off, cy + s3 * 0.5);
        ctx.moveTo(cx - s3 * 0.5, cy + off);
        ctx.lineTo(cx + s3 * 0.5, cy + off);
        ctx.stroke();
      }

      const s5 = 2.5 * r * sc;
      ctx.fillStyle = "rgba(98, 80, 214, 0.09)";
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.fillRect(cx - s5 * 0.5, cy - s5 * 0.5, s5, s5);
      ctx.strokeRect(cx - s5 * 0.5, cy - s5 * 0.5, s5, s5);
      for (let g = 1; g < 5; g++) {
        const off = -s5 * 0.5 + (g / 5) * s5;
        ctx.strokeStyle = "rgba(98, 80, 214, 0.24)";
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        ctx.moveTo(cx + off, cy - s5 * 0.5);
        ctx.lineTo(cx + off, cy + s5 * 0.5);
        ctx.moveTo(cx - s5 * 0.5, cy + off);
        ctx.lineTo(cx + s5 * 0.5, cy + off);
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(cx, cy, r * sc, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(27, 175, 122, 0.22)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      drawPillLabel(
        ctx,
        lay.geomPanel.w < 340
          ? "1.728× fewer checks (26.8% vs 15.5%)"
          : "1.728× fewer rejections (26.8% vs 15.5%)",
        cx,
        lay.geomPanel.y + lay.geomPanel.h - 14,
        { color: PALETTE.purple, border: `${PALETTE.purple}44`, bounds: lay.geomPanel }
      );
      ctx.restore();
    }

    // 2B. Register Top-K vs HBM-Heap DRAM Traffic (Promoted onto main canvas in Step 2!)
    if (layers.topk) {
      const tInner = drawPanelFrame(
        ctx,
        lay.topKPanel.x,
        lay.topKPanel.y,
        lay.topKPanel.w,
        lay.topKPanel.h,
        "Register Top-K vs HBM-Heap DRAM Traffic",
        `${state.sim.topK.trafficReductionRatio.toFixed(2)}× DRAM ↓`,
        PALETTE.blue
      );

      const hbmMB = state.sim.topK.hbmHeapMB;
      const regMB = state.sim.topK.regThresholdMB;
      const topKLogMax = Math.log10(3000);
      const topKFrac = (mb: number) => clamp(Math.log10(Math.max(1, mb)) / topKLogMax, 0.02, 1);
      const nTokens = Number(state.params.nTokens ?? 65536);
      const kNeighbors = Number(state.params.kNeighbors ?? 64);
      const compactTopK = tInner.h < 130;

      ctx.save();
      const y1 = tInner.y + (compactTopK ? 12 : 28);
      ctx.font = tInner.w < 340 ? "600 10px Inter, ui-sans-serif, sans-serif" : "600 11.5px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(`HBM Heap (log₂ K passes)`, tInner.x, y1);
      ctx.font = "600 10.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText(`${hbmMB.toFixed(1)} MB`, tInner.x + tInner.w, y1);

      const barH = compactTopK ? 14 : 22;
      drawRoundedBox(ctx, tInner.x, y1 + 8, tInner.w, barH, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      drawRoundedBox(ctx, tInner.x, y1 + 8, topKFrac(hbmMB) * tInner.w, barH, 6, {
        fill: `${PALETTE.red}cc`
      });

      const y2 = y1 + (compactTopK ? 38 : 60);
      ctx.font = tInner.w < 340 ? "600 10px Inter, ui-sans-serif, sans-serif" : "600 11.5px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(`Register-Threshold Top-K`, tInner.x, y2);
      ctx.font = "600 10.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "right";
      ctx.fillText(`${regMB.toFixed(1)} MB`, tInner.x + tInner.w, y2);

      drawRoundedBox(ctx, tInner.x, y2 + 8, tInner.w, barH, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      drawRoundedBox(
        ctx,
        tInner.x,
        y2 + 8,
        topKFrac(regMB) * tInner.w,
        barH,
        6,
        { fill: PALETTE.green }
      );

      if (tInner.w >= 140) {
        ctx.font = "500 8px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.mute;
        const tickY = y2 + 8 + barH + 11;
        for (const tk of [
          { mb: 1, label: "1M", align: "left" as CanvasTextAlign },
          { mb: 10, label: "10M", align: "center" as CanvasTextAlign },
          { mb: 100, label: "100M", align: "center" as CanvasTextAlign },
          { mb: 1000, label: "1G", align: "center" as CanvasTextAlign }
        ]) {
          const tx = tInner.x + (Math.log10(tk.mb) / topKLogMax) * tInner.w;
          ctx.textAlign = tk.align;
          ctx.fillText(tk.label, tx, tickY);
        }
      }

      drawPillLabel(
        ctx,
        tInner.w < 360
          ? `N=${nTokens.toLocaleString()} · K=${kNeighbors} · ${state.sim.topK.regIntensityBoost.toFixed(1)}× I`
          : `N=${nTokens.toLocaleString()} queries · K=${kNeighbors} · Intensity boost ${state.sim.topK.regIntensityBoost.toFixed(2)}×`,
        tInner.cx,
        tInner.y + tInner.h - 14,
        { color: PALETTE.blue, border: `${PALETTE.blue}55`, bounds: tInner }
      );
      ctx.restore();
    }

    // 3. FlashAttention Online-Softmax SRAM Tiling (Full-width in Step 3!)
    if (layers.flash) {
      const fInner = drawPanelFrame(
        ctx,
        lay.flashPanel.x,
        lay.flashPanel.y,
        lay.flashPanel.w,
        lay.flashPanel.h,
        "FlashAttention Online-Softmax SRAM Tiling vs Naive [N,K,C] HBM",
        `${state.sim.flashAttn.hbmSavingsRatio.toFixed(1)}× HBM Traffic Reduction`,
        state.sim.flashAttn.fitsL4Sram ? PALETTE.green : PALETTE.orange
      );

      const fa = state.sim.flashAttn;
      const naiveMB = fa.naiveHbmMB;
      const flashMB = fa.flashHbmMB;
      const flashLogFrac = (mb: number) => clamp(Math.log10(Math.max(1, mb)) / 4, 0.02, 1);
      const tileSize = Number(state.params.tileSize ?? 64);
      const dimC = Number(state.params.dimC ?? 64);
      const l4Sram = GPU_SPECS.l4.sramKB;
      const h100Sram = GPU_SPECS.h100.sramKB;

      ctx.save();
      const compactFlash = fInner.h < 220;
      const barH = compactFlash ? 16 : 24;
      const sramBarH = compactFlash ? 18 : 26;
      const y1 = fInner.y + (compactFlash ? 12 : 24);
      ctx.font = compactFlash
        ? "600 10.5px Inter, ui-sans-serif, sans-serif"
        : "600 12px Inter, ui-sans-serif, sans-serif";
      const narrowFlash = fInner.w < 440;
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(
        narrowFlash ? "Naive [N,K,C]+[N,K] HBM" : "Naive Materialized [N, K, C] + [N, K] in HBM",
        fInner.x,
        y1
      );
      ctx.font = compactFlash ? "600 10px ui-monospace, monospace" : "600 11.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText(`${naiveMB.toFixed(1)} MB`, fInner.x + fInner.w, y1);
      drawRoundedBox(ctx, fInner.x, y1 + 8, fInner.w, barH, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      drawRoundedBox(ctx, fInner.x, y1 + 8, flashLogFrac(naiveMB) * fInner.w, barH, 6, { fill: PALETTE.red });

      const y2 = y1 + (compactFlash ? 38 : 56);
      ctx.font = compactFlash
        ? "600 10.5px Inter, ui-sans-serif, sans-serif"
        : "600 12px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(
        narrowFlash ? "FlashAttn Tiled (Q,K,V→O)" : "FlashAttention Online-Softmax Tiled (Q,K,V → O only)",
        fInner.x,
        y2
      );
      ctx.font = compactFlash ? "600 10px ui-monospace, monospace" : "600 11.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "right";
      ctx.fillText(`${flashMB.toFixed(1)} MB`, fInner.x + fInner.w, y2);
      drawRoundedBox(ctx, fInner.x, y2 + 8, fInner.w, barH, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      drawRoundedBox(
        ctx,
        fInner.x,
        y2 + 8,
        flashLogFrac(flashMB) * fInner.w,
        barH,
        6,
        { fill: PALETTE.green }
      );
      if (fInner.w >= 140) {
        ctx.font = "500 8px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.mute;
        const tickY = y2 + 8 + barH + 10;
        for (const tk of [
          { exp: 1, label: "10M", align: "center" as CanvasTextAlign },
          { exp: 2, label: "100M", align: "center" as CanvasTextAlign },
          { exp: 3, label: "1G", align: "center" as CanvasTextAlign },
          { exp: 4, label: "10G", align: "right" as CanvasTextAlign }
        ]) {
          const tx = fInner.x + (tk.exp / 4) * fInner.w;
          ctx.textAlign = tk.align;
          ctx.fillText(tk.label, tx, tickY);
        }
      }

      // Bottom half: On-Chip SRAM Tile Budget Meter (L4 128 KB vs H100 228 KB)
      const ySram = y2 + (compactFlash ? 44 : 68);
      const maxSramScale = 256;
      ctx.font = compactFlash
        ? "600 10.5px Inter, ui-sans-serif, sans-serif"
        : "600 12px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(
        narrowFlash
          ? `SRAM Tile (B=${tileSize}, C=${dimC})`
          : `On-Chip SRAM Tile Footprint (B=${tileSize}, C=${dimC})`,
        fInner.x,
        ySram
      );
      ctx.font = compactFlash ? "600 10px ui-monospace, monospace" : "600 11.5px ui-monospace, monospace";
      ctx.fillStyle = fa.fitsL4Sram ? PALETTE.green : PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText(
        narrowFlash
          ? `${fa.sramTileKB.toFixed(1)} KB ${fa.fitsL4Sram ? "✓" : "OVER!"}`
          : `${fa.sramTileKB.toFixed(1)} KB (${fa.fitsL4Sram ? "Fits L4 128 KB ✓" : "Overflows L4 128 KB!"})`,
        fInner.x + fInner.w,
        ySram
      );

      const barY = ySram + (compactFlash ? 10 : 14);
      drawRoundedBox(ctx, fInner.x, barY, fInner.w, sramBarH, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      const fillW = clamp(fa.sramTileKB / maxSramScale, 0.03, 1) * fInner.w;
      drawRoundedBox(ctx, fInner.x, barY, fillW, sramBarH, 6, {
        fill: fa.fitsL4Sram ? PALETTE.blue : fa.fitsH100Sram ? PALETTE.orange : PALETTE.red
      });

      // Vertical markers for L4 (128 KB) and H100 (228 KB)
      const xL4 = fInner.x + (l4Sram / maxSramScale) * fInner.w;
      const xH100 = fInner.x + (h100Sram / maxSramScale) * fInner.w;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xL4, barY - 4);
      ctx.lineTo(xL4, barY + sramBarH + 10);
      ctx.moveTo(xH100, barY - 4);
      ctx.lineTo(xH100, barY + sramBarH + 10);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = compactFlash ? "600 8.5px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "center";
      ctx.fillText(`L4 128 KB`, xL4, barY + sramBarH + 20);
      ctx.fillText(`H100 228 KB`, Math.min(fInner.x + fInner.w - 30, xH100), barY + sramBarH + 20);
      ctx.restore();
    }

    // 4. AOTI C++20 vs Eager Python Dispatch Waterfall
    if (layers.aoti) {
      const aInner = drawPanelFrame(
        ctx,
        lay.aotiPanel.x,
        lay.aotiPanel.y,
        lay.aotiPanel.w,
        lay.aotiPanel.h,
        "AOTI C++20 Dispatch Waterfall",
        `${state.sim.aoti[2]?.speedupVsEager.toFixed(2) ?? "1.00"}× faster step`,
        PALETTE.green
      );

      const rows = state.sim.aoti;
      const maxTotal = 14.0;
      const spaciousAoti = aInner.h >= 180;
      const legendReserve = aInner.h >= 85 ? 28 : 12;
      const rowGap = Math.max(14, (aInner.h - legendReserve - 4) / Math.max(1, rows.length));
      ctx.save();
      ctx.beginPath();
      ctx.rect(aInner.x, aInner.y, aInner.w, aInner.h);
      ctx.clip();
      let lastBarBottom = aInner.y;
      rows.forEach((r, idx) => {
        const y = aInner.y + (spaciousAoti ? 12 : 2) + idx * rowGap;
        ctx.font = spaciousAoti
          ? "600 11.5px Inter, ui-sans-serif, sans-serif"
          : "600 9px Inter, ui-sans-serif, sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(r.mode, aInner.x, y + 7);
        ctx.font = spaciousAoti
          ? "600 11px ui-monospace, monospace"
          : "600 8.8px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillStyle = idx === 2 ? PALETTE.green : PALETTE.sub;
        ctx.fillText(`${r.totalMs.toFixed(2)} ms`, aInner.x + aInner.w, y + 7);

        const barY = y + (spaciousAoti ? 16 : 10);
        const barH = spaciousAoti ? 20 : Math.min(8, Math.max(4, rowGap - 11));
        const wPy = clamp((r.pythonDispatchMs / maxTotal) * aInner.w, 0, aInner.w);
        const wLaunch = clamp((r.kernelLaunchMs / maxTotal) * aInner.w, 0, aInner.w - wPy);
        const wComp = clamp((r.computeMemMs / maxTotal) * aInner.w, 0, aInner.w - wPy - wLaunch);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(aInner.x, barY, aInner.w, barH);
        ctx.fillStyle = PALETTE.red;
        ctx.fillRect(aInner.x, barY, wPy, barH);
        ctx.fillStyle = PALETTE.amber;
        ctx.fillRect(aInner.x + wPy, barY, wLaunch, barH);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(aInner.x + wPy + wLaunch, barY, wComp, barH);
        lastBarBottom = barY + barH;
      });
      if (aInner.w >= 110 && lastBarBottom + 10 <= aInner.y + aInner.h - (aInner.h >= 85 ? 18 : 2)) {
        ctx.font = "500 8px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "left";
        ctx.fillText("0", aInner.x, lastBarBottom + 9);
        ctx.textAlign = "center";
        ctx.fillText("7", aInner.x + aInner.w * 0.5, lastBarBottom + 9);
        ctx.textAlign = "right";
        ctx.fillText("14 ms", aInner.x + aInner.w, lastBarBottom + 9);
      }

      if (aInner.h >= 85) {
        if (aInner.w < 360) {
          drawPillRow(
            ctx,
            [
              { text: "Red:Py", color: PALETTE.red, border: `${PALETTE.red}55` },
              { text: "Amb:Gap", color: PALETTE.amber, border: `${PALETTE.amber}55` },
              { text: "Blu:GPU", color: PALETTE.blue, border: `${PALETTE.blue}55` }
            ],
            aInner.x,
            aInner.y + aInner.h - 18,
            aInner.w,
            { align: "center", font: "600 8.5px ui-monospace, monospace" }
          );
        } else {
          ctx.font = "600 9.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.sub;
          ctx.textAlign = "center";
          ctx.fillText(
            "Red: CPU Python · Amber: Kernel Launch Gap · Blue: GPU Compute",
            aInner.cx,
            aInner.y + aInner.h - 5
          );
        }
      }
      ctx.restore();
    }

    // Handles
    const handles = buildLab09Handles(safe, state);
    for (const h of handles) {
      const focused = isHandleFocused(state, h.id);
      const accent = h.id === "workload" ? PALETTE.green : PALETTE.purple;
      const bounds =
        h.id === "workload"
          ? {
              x: lay.roofPanel.x + 6,
              y: lay.roofPanel.y + (lay.roofPanel.h < 148 ? 22 : 34),
              w: Math.max(40, lay.roofPanel.w - 12),
              h: Math.max(40, lay.roofPanel.h - 40)
            }
          : {
              x: lay.geomPanel.x + 6,
              y: lay.geomPanel.y + (lay.geomPanel.h < 148 ? 22 : 34),
              w: Math.max(40, lay.geomPanel.w - 12),
              h: Math.max(40, lay.geomPanel.h - 40)
            };
      drawDragHandle(ctx, h, {
        accent: focused ? accent : PALETTE.mute,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds
      });
    }
  },
  Inspector: Lab09Inspector
};
