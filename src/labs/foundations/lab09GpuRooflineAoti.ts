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
      id: "intro-1-problem",
      kicker: "Hardware Bottlenecks",
      title: "Why Fast Neural Physics Still Crawls on GPUs",
      body: "Imagine a master chef working at a blazing-fast prep table while an assistant walks back and forth to a distant pantry carrying one carrot at a time. A graphics processing unit (**GPU**) faces the exact same bottleneck. Its math engine consists of **Tensor Cores** with a peak arithmetic speed $P_{\\mathrm{peak}}$, measured in **TFLOP/s** (trillions of floating-point operations per second). Those math units must wait for numbers delivered from off-chip main memory (**DRAM**), whose delivery pipe is limited by **memory bandwidth** $\\mathrm{BW}$, measured in **GB/s** (gigabytes transferred per second).\n\nTo diagnose which part holds back a program, we measure **operational intensity** $I$, the number of math operations performed per byte hauled from DRAM (in $\\mathrm{FLOP/Byte}$). Without this ratio, engineers often buy faster compute chips and wonder why their physics model barely speeds up. On screen right now, the blue curve shows the hardware **Roofline** for an NVIDIA L4 GPU, plotting attainable speed against $I$. Left of the bend sits the sloped **Memory-Bound** ramp ($I \\cdot \\mathrm{BW}$), where Tensor Cores sit idle waiting for bytes; right of the bend sits the flat **Compute-Bound** ceiling ($P_{\\mathrm{peak}}$), where math units run flat out. Next, we will inspect the logarithmic scale and place four real neural-physics operators along this curve.",
      callout: "Real throughput equals $\\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$: eliminating wasted DRAM bytes moves a kernel rightward up the ramp.",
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
      body: "Slide 1 introduced operational intensity $I$ and the two speed limits that form a GPU Roofline. Because real workloads span more than three orders of magnitude in both arithmetic reuse and throughput, a linear chart would squash slow operators invisibly into the corner. Here, both axes use a **log-log scale** where every grid line jumps by a factor of `10` (`1`, `10`, `100`, `1000`). A nice surprise of log-log plotting is that the product $I \\cdot \\mathrm{BW}$ turns into a clean diagonal line of slope `1`, while the top status pill tracks **Tensor Core utilization**, the fraction of peak math speed actually achieved.\n\nFour colored landmarks sit along the blue L4 curve to show why algorithm design matters more than raw chip specs. On the far left, red **Naive Softmax** ($I \\approx 1.8\\,\\mathrm{FLOP/B}$) barely does two operations per byte because it writes and re-reads intermediate arrays from slow DRAM. Moving rightward, orange **Reg Top-K** ($I \\approx 26\\,\\mathrm{FLOP/B}$) keeps neighbor sorting inside fast on-chip registers, and green **FlashAttn** ($I \\approx 190\\,\\mathrm{FLOP/B}$) streams attention tiles without touching DRAM. Only dense matrix multiplication (**GEMM**, $I \\approx 640\\,\\mathrm{FLOP/B}$) reuses loaded numbers enough to hit the flat compute ceiling. Next, we compare how this knee shifts when moving to a datacenter H100.",
      callout: "Unfused kernels sit far left on the Memory-Bound slope; fused dense matrix math (GEMM) reaches the Compute-Bound roof.",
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
      body: "Slide 2 mapped four neural-physics operators onto a single GPU curve. Now compare two real accelerators side by side: the inference-class **NVIDIA L4** (dashed blue) and the datacenter **NVIDIA H100** (solid purple). The corner where the memory ramp meets the compute roof is called the **ridge point** $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$. It tells you the exact minimum math-per-byte needed to keep a chip's Tensor Cores busy. Knowing $I^*$ is vital because optimizing a kernel for one GPU can leave it starved on another.\n\nLook closely at the two ridge pills on screen, because their order surprises many engineers. The L4 pairs modest **GDDR6** memory (`300 GB/s`) with `121 TFLOP/s` of compute, producing a high ridge point of $I^* \\approx 403.3\\,\\mathrm{FLOP/B}$. The H100 uses stacked **HBM3** high-bandwidth memory (`3350 GB/s`) alongside `989 TFLOP/s` of compute, lowering its ridge point to $I^* \\approx 295.2\\,\\mathrm{FLOP/B}$. Even though H100 is roughly eight times faster at peak math, its memory pipe is more than eleven times wider, so kernels escape memory starvation earlier on H100 than on L4. Next, we preview the four systems levers that push real physics models rightward and keep the GPU fed.",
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
      body: "Slides 1 through 3 showed why memory traffic, not peak math speed, throttles most neural PDE solvers and geometric transformers. In real engineering workflows, such as aerodynamic CFD surrogates or robotic world models, four distinct hardware walls stack on top of each other. Fixing only one wall leaves the next bottleneck in charge, so high-performance Physical AI requires optimizing the entire stack from memory geometry up to CPU launch runtime.\n\nOver the next four hands-on steps, you will climb that stack one layer at a time. First, you will test the Roofline knee directly by moving a workload across $I^*$ and comparing GDDR6 against HBM3. Second, you will cut wasted 3D mesh neighbor checks with a tighter spatial grid and keep neighbor sorting inside fast on-chip registers. Third, you will size FlashAttention tiles to fit inside tiny on-chip **SRAM** scratchpads without spilling back to main memory. Finally, you will eliminate eager Python launch delays with ahead-of-time compiled **C++20** dispatch. These same systems principles power the fast neural operators and differentiable solvers in Labs `0.10` through `1.12`.",
      callout: "Each step attacks a distinct hardware wall: DRAM bandwidth, 3D neighbor traffic, on-chip SRAM capacity, and CPU dispatch latency.",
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
      body: "Right now, the green **Kernel I** dot sits deep in the **Memory-Bound** region of the NVIDIA L4 curve ($I = 18\\,\\mathrm{FLOP/B}$), achieving only a tiny fraction of Tensor Core capacity. Remember from Slides 1 through 3 that every byte eliminated from off-chip DRAM raises operational intensity $I$ and slides the workload rightward up the ramp until it reaches the chip's **ridge point** $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$.\n\nExplore how kernel reuse and memory hardware interact on this live plot. Either increase arithmetic reuse by dragging the green **Kernel I** handle until Tensor Cores stop waiting on GDDR6 bandwidth, or switch the target accelerator to **HBM3** hardware to observe how higher bandwidth lifts the entire ramp and shifts the ridge point leftward. Watch the utilization percentage pill climb as you leave the bandwidth-starved regime.",
      tryPrompt: "Move the workload out of the bandwidth-starved ramp into the compute-bound plateau on L4, or switch to the HBM3 accelerator to compare its higher memory slope.",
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
        prompt: "Escape the memory-bound ramp into the Compute-Bound plateau, or switch to the HBM3 datacenter GPU.",
        hint: "Drag the green Kernel I handle rightward past the knee where the sloped line flattens out, or select NVIDIA H100 under Target GPU.",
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
          "Runtime drops by half because the Tensor Cores now compute twice as fast.",
          "Runtime stays almost unchanged because at $I = 120 < 403$ the kernel is Memory-Bound and still waiting on GDDR6 bytes.",
          "Operational intensity $I$ doubles automatically to match the new clock speed.",
          "The ridge point $I^*$ drops by half, making the kernel Compute-Bound immediately."
        ],
        correctIndex: 1,
        hint: "Check which side of $P_{\\mathrm{att}}(I) = \\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$ controls speed when $I < I^*$.",
        explanation:
          "Because $120 < 403.3$, throughput is pinned to $I \\cdot \\mathrm{BW}$ rather than $P_{\\mathrm{peak}}$. Doubling peak compute without raising memory bandwidth only pushes the ridge point even further right ($I^* \\approx 807\\,\\mathrm{FLOP/B}$) and leaves a memory-bound kernel waiting on DRAM."
      },
      takeaway: "Attainable throughput equals $\\min(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW})$; crossing ridge point $I^*$ separates bandwidth-starved from compute-bound kernels.",
      whyExplanation:
        "You just tested the fundamental law of GPU performance modeling directly on GDDR6 and HBM3 hardware curves. Unfused operators such as Naive Softmax stall near the bottom left because every element travels repeatedly across slow off-chip DRAM, whereas fusing operations to raise arithmetic reuse drives utilization onto the flat compute ceiling. Even switching to HBM3 lowers the ridge point only because memory bandwidth grows faster than peak compute.",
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
          body: "Step 1 proved that moving rightward on the Roofline requires eliminating wasted DRAM reads. In 3D neural physics on aerodynamic meshes (such as tightly packed **boundary-layer cells** near a wing surface, where cell height $y^+$ is tiny), every mesh node must locate nearby neighbors inside a sphere of radius $r$. Checking every pair of nodes across $100{,}000$ points would take ten billion distance tests, so fast kernels sort points into a uniform grid of cubes called a **spatial hash**.\n\nOn the left panel, you see a **2D cross-section** of that 3D search around the green radius-$r$ circle. A point sitting near a cell corner still needs full reach $r$ in every direction. If each grid cube has width $1.0r$, you must inspect the central cell plus one cell on each side, forming a red $3\\times 3\\times 3$ cube of width $3r$ and volume $27r^3$ where `84.5%` of space lies outside the sphere! Cutting cell width in half to $0.5r$ requires two cells on each side, forming a tighter purple $5\\times 5\\times 5$ cube of width $2.5r$ and volume $15.625r^3$. That simple geometry trick trims empty corner fetches by $27 / 15.625 = 1.728\\times$ before a single attention score is computed.",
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
          body: "Concept Bridge 2A cut down how many candidate points the spatial hash pulls from memory. Next, the kernel must pick the $K$ closest neighbors for every mesh node. On a GPU, threads execute together in lockstep `32`-thread squads called **warps**, and each thread owns tiny private memory slots right next to the math units called **registers**. Accessing a register takes a single clock cycle, whereas reading off-chip **DRAM** or **HBM** takes hundreds of cycles.\n\nWhy does choosing where you sort matter so much? A naive **Top-K** priority queue stored in global HBM (top red bar on the right panel) performs roughly $\\log_2 K$ read-and-write swaps in slow off-chip memory for every candidate point it tests. Keeping distance thresholds inside **warp registers** (bottom green bar) streams each candidate coordinate from DRAM only once and compares values inside the chip. That turns a bandwidth-choked sorting loop into a lean streaming pass, directly feeding the Roofline intensity boost we want before Step 3 runs attention over those $K$ neighbors.",
          callout: "Watch the right panel bars: Register Top-K stays nearly flat while HBM-heap traffic grows rapidly as $K$ increases.",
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
      body: "Now test both 3D geometry optimizations side by side on the live canvas. On the left cross-section, the green **Search Radius** handle scales the sphere together with the outer red $3\\times 3\\times 3$ and inner purple $5\\times 5\\times 5$ hash cubes. Notice a clean geometric invariant: changing the physical search radius rescales both cubes equally, so the $1.728\\times$ rejection advantage depends purely on grid-to-radius ratio, not absolute mesh scale.\n\nOn the right panel, compare global memory traffic (on a logarithmic megabyte bar chart) between a naive **HBM Heap** (red) and **Register-Threshold Top-K** (green). Right now, the neighborhood size is small, so the traffic gap looks modest. Scale up the neighborhood size for dense aerodynamic stencils until keeping candidates inside warp registers cuts DRAM sorting traffic by more than `4.5x` relative to an HBM heap.",
      tryPrompt: "Drag Search Radius on the left to verify the scale-invariant fill ratio, then expand the neighborhood size until warp-register Top-K cuts DRAM sorting traffic by more than 4.5x over an HBM heap.",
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
        prompt: "Scale up the dense neighborhood regime so warp-register Top-K reduces DRAM sorting traffic by more than 4.5x over an HBM heap.",
        hint: "Increase Neighbors K to widen each node's local stencil and watch the red HBM-heap bar grow much faster than the green Register-Threshold Top-K bar.",
        check: (sim, params) =>
          Number(params.kNeighbors ?? 32) >= 80 && sim.topK.trafficReductionRatio > 4.5,
        progressText: (sim, params) =>
          `K=${Number(params.kNeighbors ?? 32)} · Reg Top-K ↓ ${sim.topK.trafficReductionRatio.toFixed(2)}× (${sim.topK.hbmHeapMB.toFixed(1)} vs ${sim.topK.regThresholdMB.toFixed(1)} MB)`
      },
      microCheck: {
        question:
          "A mesh-based CFD surrogate switches its fixed-radius neighbor hash from cell width $h = 1.0r$ ($3\\times 3\\times 3$ stencil) to cell width $h = 0.5r$ ($5\\times 5\\times 5$ stencil). Why does it inspect fewer false-positive points even though $125 > 27$ cells are visited?",
        options: [
          "The physical bounding cube shrinks from side $3r$ (volume $27r^3$) to side $2.5r$ (volume $15.625r^3$), cutting wasted corner volume by $1.728\\times$.",
          "It replaces Euclidean distance checks with cheaper $L_1$ Manhattan distance inside HBM.",
          "It doubles the GPU's Tensor Core ridge point $I^*$ so memory reads become free.",
          "It ignores all mesh nodes farther than $0.5r$ from the query point."
        ],
        correctIndex: 0,
        hint: "Multiply the number of cells along one axis by the width of each cell ($3 \\times 1.0r$ versus $5 \\times 0.5r$) to find the outer cube side length.",
        explanation:
          "Even though $5^3 = 125$ tiny cells are queried instead of $3^3 = 27$ big cells, each cell is only $0.5r$ wide, so the combined bounding box shrinks from $(3r)^3 = 27r^3$ to $(2.5r)^3 = 15.625r^3$. Sphere fill jumps from `15.5%` to `26.8%`, eliminating `42%` of false-positive candidates."
      },
      takeaway: "A $5\\times 5\\times 5$ ($0.5r$) stencil trims 3D candidate rejections by $1.728\\times$ while warp-register Top-K eliminates multi-pass HBM heap traffic.",
      whyExplanation:
        "You just verified both halves of memory-aware 3D neighbor search. Because an HBM priority heap performs $\\log_2 K$ global memory swaps per candidate, larger stencils rapidly drown memory bandwidth, whereas keeping running thresholds inside per-thread warp registers touches off-chip DRAM only once. Combined with the tighter $(2.5r)^3$ bounding cube, dense boundary-layer meshes stop starving the GPU before attention even begins.",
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
          body: "Step 2 trimmed each mesh node's neighborhood down to its $K$ nearest points. Next, a geometric transformer runs **attention** across those $N$ nodes, comparing each node's **Query** ($Q$) vector against its neighbors' **Key** ($K$) vectors to form weighted blends of neighbor **Value** ($V$) vectors of width $C$ (the **head dimension**). Standard attention computes the entire $[N, K]$ score table and gathers an $[N, K, C]$ tensor in slow off-chip **HBM** (top red bar) because regular softmax needs two full passes: one to find the maximum score and normalize, and a second to weight the values.\n\nHow do we avoid writing giant intermediate tensors to HBM? Each GPU compute core cluster (**Streaming Multiprocessor**, or **SM**) contains a tiny, lightning-fast on-chip scratchpad called **SRAM** (`128 KB` on L4, `228 KB` on H100). **FlashAttention** cuts $Q$, $K$, and $V$ into small tiles of $B$ rows stored in `2`-byte half precision (`fp16`/`bf16`) and computes **online softmax** on the fly. By updating a running row maximum $m$ and running denominator $\\ell$ inside SRAM, it produces exact softmax outputs while writing only the compact output $O$ back to HBM (green bar), provided the bottom SRAM meter stays below the chip's dashed limit.",
          callout: "The huge green HBM bandwidth savings only work when the bottom SRAM tile bar stays left of the GPU's dashed scratchpad line.",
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
      body: "On screen right now, the attention kernel was configured for a datacenter H100 (`228 KB` SRAM per SM) and moved onto an edge-class NVIDIA L4 (`128 KB` SRAM per SM). Notice the warning on the bottom **On-Chip SRAM Tile Footprint** bar: the active orange bar crosses past the dashed `L4 128 KB` ceiling (`160 KB` total for the resident $Q$, $K$, $V$, and score tiles). When a tile overflows on-chip SRAM, the hardware must spill registers and intermediate values straight back into slow off-chip GDDR6, destroying the bandwidth win.\n\nUse the tiling and head-width controls to bring the streaming attention kernel cleanly inside L4's on-chip SRAM scratchpad budget while keeping the multi-fold green HBM traffic reduction over naive $[N, K, C]$ attention. Notice how changing tile width $B$ shrinks the on-chip footprint without altering the mathematical attention output at all.",
      tryPrompt: "Bring the overflowing FlashAttention tile cleanly inside L4's on-chip SRAM ceiling while preserving large HBM traffic savings over naive attention.",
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
        prompt: "Eliminate the L4 SRAM overflow so the streaming attention tile fits completely on-chip.",
        hint: "Shrink FlashAttn Tile B or Head Dim C until the bottom SRAM footprint bar turns blue and drops left of the dashed L4 128 KB line.",
        check: (sim) => sim.flashAttn.fitsL4Sram,
        progressText: (sim) =>
          `SRAM Tile: ${sim.flashAttn.sramTileKB.toFixed(1)} KB / 128 KB L4 · HBM ↓ ${sim.flashAttn.hbmSavingsRatio.toFixed(1)}×`
      },
      microCheck: {
        question:
          "How does FlashAttention compute exact softmax across $K$ neighbors without ever materializing the full $[N, K]$ score matrix in HBM?",
        options: [
          "It tracks running row maxima $m$ and normalizers $\\ell$ inside on-chip SRAM, rescaling earlier partial sums whenever a new tile brings a larger maximum.",
          "It zeroes out all attention scores below `0.1` so sparse weights fit in registers.",
          "It offloads the full $[N, K, C]$ tensor into CPU host RAM instead of GPU HBM.",
          "It drops half of the neighbor keys randomly so softmax only touches one pass."
        ],
        correctIndex: 0,
        hint: "When a new key tile introduces a larger maximum $\\tilde{m}$, think about what factor rescales the previous sum $\\ell$ to the new base $m_{\\mathrm{new}}$.",
        explanation:
          "Online softmax tracks the running maximum $m$ and denominator $\\ell$ inside SRAM. Whenever a new tile raises $m$ to $m_{\\mathrm{new}}$, multiplying old sums by $e^{m - m_{\\mathrm{new}}}$ preserves exact mathematical equivalence to two-pass softmax without touching HBM."
      },
      takeaway: "Online-softmax SRAM tiling eliminates $[N, K, C]$ HBM writes, but tile width $B$ and head dimension $C$ must fit the target GPU's physical SRAM budget.",
      whyExplanation:
        "You just solved the classic kernel-porting bug that happens when moving fused transformers from H100 to smaller inference GPUs. Because online softmax updates $(m, \\ell)$ block by block, shrinking the tile size leaves the exact mathematical attention output untouched while dropping the scratchpad footprint beneath L4's `128 KB` hardware ceiling. That keeps intermediate attention scores strictly on-chip and locks in high operational intensity.",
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
          body: "Steps 1 through 3 squeezed maximum speed out of the GPU itself: raising Roofline intensity, tightening 3D spatial hashes, sorting in warp registers, and tiling FlashAttention inside SRAM. Once GPU kernels finish in a few hundred microseconds, a surprising new bottleneck takes over on the **CPU host**! In standard **eager Python**, the interpreter walks through your model layer by layer and hands tiny commands to the GPU one at a time, spending roughly `1.85 ms` of fixed CPU overhead plus microsecond **kernel launch gaps** where the GPU sits completely empty between jobs.\n\nThis failure is a **software runtime artifact**, not a limit of GPU silicon. **PyTorch AOTI (Ahead-of-Time Inductor)** compiles the entire neural physics graph offline into a standalone **C++20** shared library and bundles GPU ops into **fused CUDA graphs** (replaying a whole chain of kernels with one single launch command). That cuts CPU host overhead down to about `0.03 ms`, turning millisecond stalls into real-time closed-loop control for robotics and interactive CAD.",
          callout: "Next screen: compare Eager Python, TorchInductor, and compiled AOTI C++20 step latency across mesh sizes.",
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
      body: "On the **AOTI C++20 Dispatch Waterfall**, each horizontal bar breaks one neural-physics step into three colored chunks measured in milliseconds: **Red** is CPU Python host overhead, **Amber** is GPU kernel launch gaps, and **Blue** is actual GPU math and memory work. Right now, the mesh is very large (`98,304` nodes), so the blue GPU compute bar dominates all three rows and compiled AOTI's speedup looks modest.\n\nNow think about real-time closed-loop robotics or interactive design loops, where models evaluate compact meshes hundreds of times per second. Move the workload into that latency-sensitive small-mesh regime until fixed red Python dispatch dwarfs blue GPU compute and compiled AOTI C++20 delivers at least a `3.5x` speedup over eager execution.",
      tryPrompt: "Move from a giant batch mesh into a compact real-time mesh regime where fixed CPU Python overhead dominates and compiled AOTI C++20 exceeds a 3.5x step speedup.",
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
        prompt: "Reach the latency-sensitive small-mesh regime where Python dispatch dominates and AOTI speedup reaches at least 3.5x.",
        hint: "Reduce Mesh / Point Nodes N so the blue GPU compute bar shrinks far below the fixed red Python overhead bar.",
        check: (sim, params) =>
          Number(params.nTokens ?? 98304) <= 24576 &&
          (sim.aoti[2]?.speedupVsEager ?? 0) >= 3.5,
        progressText: (sim, params) =>
          `N=${Number(params.nTokens ?? 98304)} · AOTI Speedup: ${(sim.aoti[2]?.speedupVsEager ?? 1).toFixed(2)}× (target ≥ 3.5×)`
      },
      microCheck: {
        question:
          "A robot controller runs a compiled neural physics model at `500 Hz` (`2.0 ms` budget per step) on a `16,384`-node mesh. Eager Python takes `2.4 ms` (`1.85 ms` CPU dispatch + `0.25 ms` launch gaps + `0.30 ms` GPU compute). Which optimization actually meets the `2.0 ms` deadline?",
        options: [
          "Upgrading to a GPU with double the Tensor Cores while keeping eager Python.",
          "Compiling the model with AOTI C++20 and fused CUDA graphs to collapse CPU dispatch and launch gaps.",
          "Increasing the mesh size $N$ to `131,072` nodes so GPU utilization reaches `90%`.",
          "Disabling SRAM tiling so attention writes intermediate scores to HBM."
        ],
        correctIndex: 1,
        hint: "Add up the CPU and launch times alone (`1.85 + 0.25 = 2.10 ms`) and check whether a faster GPU can shrink them.",
        explanation:
          "Even an infinitely fast GPU (`0.00 ms` compute) would still take `2.10 ms` under eager Python because CPU host dispatch and launch gaps happen outside the GPU. AOTI C++20 with CUDA graphs collapses host overhead to `~0.03 ms`, finishing the step in roughly `0.35 ms`."
      },
      takeaway: "AOTI C++20 compilation with fused CUDA graphs eliminates roughly `1.85 ms` of fixed Python dispatch overhead, unlocking real-time closed-loop neural physics.",
      whyExplanation:
        "You just uncovered Amdahl's law on the CPU-to-GPU boundary. Because eager Python dispatch pays a nearly constant millisecond tax per step regardless of mesh size, large meshes hide it behind long GPU math, whereas compact real-time meshes spend most of their wall clock waiting on the Python interpreter. Ahead-of-time C++20 compilation removes that red host bar so hardware-optimized kernels deliver real end-to-end speedups.",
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
        "NVIDIA L4 provides $121\\,\\mathrm{TFLOP/s}$ peak compute and $300\\,\\mathrm{GB/s}$ GDDR6 ($I^* \\approx 403\\,\\mathrm{FLOP/B}$), whereas H100 provides $989\\,\\mathrm{TFLOP/s}$ and $3350\\,\\mathrm{GB/s}$ HBM3 ($I^* \\approx 295\\,\\mathrm{FLOP/B}$). What does L4's higher ridge point mean in practice?",
      options: [
        "L4 reaches peak compute utilization faster than H100 on low-intensity kernels like Naive Softmax.",
        "Kernels on L4 must perform more FLOPs per fetched DRAM byte before they escape GDDR6 bandwidth starvation and saturate Tensor Cores.",
        "L4 offers `11x` more memory bandwidth per Tensor Core than H100.",
        "An operator with $I = 350\\,\\mathrm{FLOP/B}$ is compute-bound on L4 and memory-bound on H100."
      ],
      correctIndex: 1,
      hint: "Evaluate $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$: a narrower memory pipe relative to peak compute pushes the ridge point to the right.",
      explanation:
        "Because L4 pairs modest `300 GB/s` GDDR6 bandwidth with `121 TFLOP/s` of compute, $I^* = 121{,}000 / 300 \\approx 403.3\\,\\mathrm{FLOP/B}$. A kernel at $I = 350\\,\\mathrm{FLOP/B}$ already saturates H100's compute ceiling ($350 > 295.2$) while remaining bandwidth-starved on L4 ($350 < 403.3$).",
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
        "In 3D fixed-radius neighbor search for radius $r$, what geometric advantage comes from halving the spatial hash cell width ($1.0r \\to 0.5r$) and querying a $5\\times 5\\times 5$ stencil instead of a $3\\times 3\\times 3$ stencil?",
      options: [
        "It enlarges the physical search sphere radius $r$ automatically without changing the mesh.",
        "It cuts the total number of hash cells inspected from `27` down to `9`.",
        "It shrinks the outer bounding cube from side $3r$ ($27r^3$) to side $2.5r$ ($15.625r^3$), reducing wasted corner candidate checks by $1.728\\times$.",
        "It removes all Euclidean distance calculations from the neighbor kernel."
      ],
      correctIndex: 2,
      hint: "Compute the physical cube width along each axis: `3` cells of width $1.0r$ versus `5` cells of width $0.5r$.",
      explanation:
        "A $3\\times 3\\times 3$ stencil of $1.0r$ cells spans a $3r$ cube ($27r^3$), where empty corners waste `84.5%` of checks. A $5\\times 5\\times 5$ stencil of $0.5r$ cells covers any query offset inside a $2.5r$ cube ($15.625r^3$), boosting valid sphere fill from `15.5%` to `26.8%` for a $1.728\\times$ rejection reduction.",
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
        "Why does warp-register Top-K slash DRAM traffic so dramatically compared to maintaining a binary priority heap in global HBM as neighborhood size $K$ grows?",
      options: [
        "Register Top-K skips distance checks and picks $K$ random points from each cell.",
        "Per-thread registers double the GPU's physical GDDR6 bandwidth automatically.",
        "An HBM heap avoids reading neighbor coordinates from global memory.",
        "Keeping candidate thresholds inside ultra-fast per-thread registers avoids repeated $O(\\log_2 K)$ read-and-write swaps in slow off-chip DRAM/HBM."
      ],
      correctIndex: 3,
      hint: "Count how many global memory trips a binary heap makes to sift a candidate into place versus streaming once through registers.",
      explanation:
        "Maintaining a binary heap in global HBM triggers $O(\\log_2 K)$ slow off-chip reads and writes for every candidate point, pushing the kernel far left on the Roofline. Keeping Top-K thresholds inside on-chip warp registers touches DRAM once per candidate, cutting global traffic multi-fold at large $K$.",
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
        "You port a FlashAttention kernel with Tile $B = 128$ and Head Dim $C = 128$ (`160 KB` tile footprint) from an NVIDIA H100 (`228 KB` SRAM) to an NVIDIA L4 (`128 KB` SRAM). What goes wrong, and how do you fix it cleanly?",
      options: [
        "The tile overflows L4's `128 KB` per-SM scratchpad and spills to GDDR6; shrinking Tile $B$ fits on-chip while preserving exact online-softmax outputs.",
        "Online softmax becomes mathematically invalid on GDDR6 unless you disable normalization.",
        "L4 doubles its physical on-chip SRAM automatically whenever FlashAttention launches.",
        "Switching from compiled C++20 back to eager Python expands SRAM from `128 KB` to `256 KB`."
      ],
      correctIndex: 0,
      hint: "Compare the `160 KB` tile size against each GPU's per-SM SRAM ceiling, and recall whether tile width $B$ changes exact softmax math.",
      explanation:
        "At $B = 128$ and $C = 128$, the resident $Q/K/V$ and score tile exceeds L4's `128 KB` SRAM limit even though it fits comfortably inside H100's `228 KB`. Reducing tile width $B$ (for example to `64`) keeps the exact online-softmax math unchanged while keeping all intermediate scores strictly on-chip.",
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
        "Why does compiling a neural physics operator with AOTI C++20 deliver a much larger speedup ratio on a `16,384`-node real-time mesh than on a `131,072`-node batch mesh?",
      options: [
        "On `131,072`-node meshes, Python host dispatch suddenly takes ten times longer than on small meshes.",
        "On small meshes, fixed `~1.85 ms` eager Python dispatch and kernel launch gaps dwarf tiny GPU compute time, so removing host overhead yields a `> 3.5x` end-to-end speedup.",
        "AOTI refuses to compile graphs with more than `32,768` nodes and silently falls back to CPU NumPy.",
        "Large meshes execute entirely on the CPU host without launching any GPU kernels."
      ],
      correctIndex: 1,
      hint: "Look at $T_{\\mathrm{step}} = T_{\\mathrm{host}} + T_{\\mathrm{launch}} + T_{\\mathrm{GPU}}(N)$ and ask which term stays constant while $T_{\\mathrm{GPU}}(N)$ shrinks.",
      explanation:
        "Eager Python host dispatch (`~1.85 ms`) is a nearly fixed per-step cost independent of node count $N$. When $N$ is small enough that GPU execution takes well under a millisecond, removing host dispatch with AOTI C++20 and CUDA graphs cuts total step latency dramatically; at huge $N$, long GPU compute masks the fixed host savings.",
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
      slideId: "intro-1-problem",
      title: "Williams et al. Roofline Bound & Operational Intensity",
      category: "systems",
      markdown:
        "The Roofline model [@williams2009roofline] bounds any kernel's attainable throughput $P_{\\mathrm{att}}(I)$ by the tighter of peak compute $P_{\\mathrm{peak}}$ and memory-bandwidth delivery $I \\cdot \\mathrm{BW}$, where operational intensity $I = \\mathrm{FLOPs} / \\mathrm{Bytes}_{\\mathrm{DRAM}}$ counts total arithmetic operations divided by actual off-chip DRAM bytes transferred. Because caches and SRAM reuse reduce DRAM bytes without reducing FLOPs, kernel fusion and tiling move an operator rightward on the plot without changing its mathematical result.",
      formula: "P_{\\mathrm{att}}(I) = \\min\\!\\big(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW}\\big), \\qquad I = \\frac{\\mathrm{FLOPs}}{\\mathrm{Bytes}_{\\mathrm{DRAM}}}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-09-intro-2",
      slideId: "intro-2-loglog",
      title: "Why Log-Log Roofline Slopes Separate Unfused vs Fused Operators",
      category: "systems",
      markdown:
        "Taking $\\log_{10}$ of the memory-bound regime gives $\\log_{10} P = \\log_{10} I + \\log_{10} \\mathrm{BW}$, a straight line of exact unit slope whose vertical intercept is memory bandwidth [@williams2009roofline]. Elementwise unfused ops like Naive Softmax read and write $O(N)$ values for only $O(1)$ math ops per value ($I \\approx 1.8\\,\\mathrm{FLOP/B}$), whereas blocked matrix multiplication (`GEMM`) performs $2MKN$ FLOPs on $2(MK + KN + MN)$ half-precision bytes, pushing $I$ past `600 FLOP/B`.",
      formula: "\\log_{10} P_{\\mathrm{mem}}(I) = \\log_{10} I + \\log_{10} \\mathrm{BW}, \\qquad I_{\\mathrm{GEMM}}(B) \\approx \\frac{B}{3\\,\\mathrm{bytes}}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-09-intro-3",
      slideId: "intro-3-l4-h100",
      title: "GDDR6 vs HBM3 Ridge Points Across Accelerator Classes",
      category: "systems",
      markdown:
        "Hardware balance is summarized by the ridge point $I^* = P_{\\mathrm{peak}} / \\mathrm{BW}$ [@williams2009roofline]. NVIDIA L4 pairs $300\\,\\mathrm{GB/s}$ GDDR6 with $121\\,\\mathrm{TFLOP/s}$ dense `bf16` Tensor Cores ($I^*_{\\mathrm{L4}} \\approx 403.3\\,\\mathrm{FLOP/B}$), whereas H100 SXM pairs $3350\\,\\mathrm{GB/s}$ stacked HBM3 with $989\\,\\mathrm{TFLOP/s}$ `bf16` ($I^*_{\\mathrm{H100}} \\approx 295.2\\,\\mathrm{FLOP/B}$). Consequently, medium-intensity operators between `295` and `403 FLOP/B` saturate compute on H100 while remaining memory-starved on L4.",
      formula: "I^*_{\\mathrm{L4}} = \\frac{121\\,\\mathrm{TF/s}}{0.300\\,\\mathrm{TB/s}} \\approx 403.3\\,\\mathrm{FLOP/B}, \\qquad I^*_{\\mathrm{H100}} = \\frac{989\\,\\mathrm{TF/s}}{3.350\\,\\mathrm{TB/s}} \\approx 295.2\\,\\mathrm{FLOP/B}",
      citations: ["williams2009roofline"]
    },
    {
      id: "dd-09-intro-4",
      slideId: "intro-4-roadmap",
      title: "End-to-End Bottleneck Stacking in Real-Time Neural Physics",
      category: "architecture",
      markdown:
        "Modern 3D physics transformers such as GeoTransolver [@geotransolver2025] and FLARE [@flare2025] combine geometric neighbor lookup, multi-head attention, and iterative rollout loops. Eliminating only one bottleneck obeys Amdahl's law: once FlashAttention removes $[N, K, C]$ HBM traffic [@dao2022flashattn], 3D spatial sorting and Python CPU launch latency immediately dominate total frame time unless all four layers are co-designed together.",
      formula: "T_{\\mathrm{frame}} = T_{\\mathrm{hash}} + T_{\\mathrm{topK}} + T_{\\mathrm{attn}} + T_{\\mathrm{host}}",
      citations: ["geotransolver2025", "flare2025", "dao2022flashattn"]
    },
    {
      id: "dd-09-step-1",
      slideId: "hardware-roofline",
      title: "Utilization Ceiling and Arithmetic Fusion Strategy",
      category: "systems",
      markdown:
        "Tensor Core utilization equals $P_{\\mathrm{att}}(I) / P_{\\mathrm{peak}} = \\min(1,\\; I / I^*)$ [@williams2009roofline]. Below the ridge point, every `2x` cut in DRAM traffic via operator fusion directly yields a `2x` speedup; above the ridge point, further memory compression yields zero speedup unless compute FLOPs are reduced via lower precision (`fp8`/`bf16`), sparsity, or low-rank projections [@flare2025].",
      formula: "U_{\\mathrm{compute}}(I) = \\frac{P_{\\mathrm{att}}(I)}{P_{\\mathrm{peak}}} = \\min\\!\\left(1,\\; \\frac{I}{I^*}\\right)",
      citations: ["williams2009roofline", "flare2025"]
    },
    {
      id: "dd-09-bridge-2a",
      slideId: "bridge-roofline-to-hash-a",
      title: "3D Spatial Hashing: (2.5r)³ vs (3r)³ Candidate Fill Proof",
      category: "theory",
      markdown:
        "For worst-case query placement right next to a cell face, any uniform grid with cell width $h$ must inspect $\\lceil r/h \\rceil$ neighbor cells on each side of the center cell [@geotransolver2025]. Setting $h = r$ forces $\\pm 1$ cells (a $3\\times 3\\times 3$ box of side $3r$, volume $27r^3$, sphere fill $\\frac{4}{3}\\pi / 27 \\approx 15.51\\%$). Halving to $h = 0.5r$ forces $\\pm 2$ cells (a $5\\times 5\\times 5$ box of side $2.5r$, volume $15.625r^3$, fill $26.81\\%$), cutting false-positive distance tests by $27 / 15.625 = 1.728\\times$.",
      formula: "\\eta(m, h) = \\frac{\\frac{4}{3}\\pi r^3}{\\big((2m+1)h\\big)^3}, \\qquad \\frac{V_{3^3}}{V_{5^3}} = \\frac{27}{15.625} = 1.728",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-09-bridge-2b",
      slideId: "bridge-roofline-to-hash-b",
      title: "Warp-Shuffle Register Sorting vs Global HBM Priority Heaps",
      category: "systems",
      markdown:
        "In CUDA, a `32`-thread warp can exchange register values in `1` to `2` cycles via warp-shuffle instructions without touching shared memory or HBM. Maintaining a per-query Top-$K$ max-heap in global HBM incurs $O(\\log_2 K)$ uncoalesced global memory transactions per accepted candidate, whereas register-threshold filtering keeps the running $K$-th distance in registers and streams candidate coordinates from DRAM once, multiplying effective operational intensity [@williams2009roofline; @geotransolver2025].",
      formula: "\\mathrm{Bytes}_{\\mathrm{heap}} \\propto N \\cdot M_{\\mathrm{cand}} \\cdot \\log_2 K, \\qquad \\mathrm{Bytes}_{\\mathrm{reg}} \\propto N \\cdot (M_{\\mathrm{cand}} + K)",
      citations: ["williams2009roofline", "geotransolver2025"]
    },
    {
      id: "dd-09-step-2",
      slideId: "cube-sphere-rejection",
      title: "Scale Invariance of Cube-Sphere Geometry on Anisotropic y+ Meshes",
      category: "theory",
      markdown:
        "Because both the sphere volume $\\frac{4}{3}\\pi r^3$ and the stencil bounding box $(2.5r)^3$ scale strictly as $r^3$, the fill fraction $\\eta_{5^3} \\approx 26.81\\%$ is invariant to the physical radius $r$ [@geotransolver2025]. On high-Reynolds-number aerodynamic wings where boundary-layer $y^+$ clustering packs hundreds of nodes inside one search sphere, combining $0.5r$ cell hashing with warp-register Top-$K$ prevents neighbor gathering from saturating DRAM bandwidth before attention runs.",
      formula: "\\frac{\\partial \\eta_{5^3}}{\\partial r} = 0, \\qquad \\text{Speedup}_{\\mathrm{TopK}}(K) \\propto \\log_2 K",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-09-bridge-3",
      slideId: "bridge-hash-to-flash",
      title: "IO-Aware Online Softmax & Exact Tile Rescaling",
      category: "architecture",
      markdown:
        "Standard attention writes the $[N, K]$ logit matrix and $[N, K, C]$ gathered values to HBM, consuming $O(NKC)$ memory traffic. FlashAttention [@dao2022flashattn] decomposes softmax across key-value blocks in SRAM by storing running row maximum $m$ and normalization sum $\\ell$. When a new block produces local maximum $\\tilde{m}$ and sum $\\tilde{\\ell}$, rescaling the previous accumulator by $e^{m - m_{\\mathrm{new}}}$ recovers exact double-pass softmax in one HBM sweep.",
      formula: "O_{\\mathrm{new}} = \\frac{\\ell\\, e^{m - m_{\\mathrm{new}}} O + e^{\\tilde{m} - m_{\\mathrm{new}}}\\tilde{P}V}{\\ell_{\\mathrm{new}}}",
      citations: ["dao2022flashattn"]
    },
    {
      id: "dd-09-step-3",
      slideId: "register-topk-flashattn",
      title: "Hardware SRAM Budgeting & Low-Rank FLARE Alternatives",
      category: "systems",
      markdown:
        "A half-precision (`2` bytes/element) FlashAttention tile holding $Q, K, V$ blocks of shape $(B_r, C)$ and $(B_c, C)$ plus an intermediate $(B_r, B_c)$ score tile uses roughly $2(3BC + B^2)$ bytes of per-SM SRAM [@dao2022flashattn]. At $B = 128, C = 128$, this reaches `160 KB` (fitting H100's `228 KB` but overflowing L4's `128 KB`). When sequence length $N$ is huge, low-rank physics-attention engines like FLARE [@flare2025] further compress keys onto $M \\ll N$ latent tokens.",
      formula: "\\mathrm{SRAM}_{\\mathrm{tile}} \\approx 2\\,(B_r C + 2 B_c C + B_r B_c)\\;\\mathrm{bytes} \\le \\mathrm{SRAM}_{\\mathrm{SM}}",
      citations: ["dao2022flashattn", "flare2025"]
    },
    {
      id: "dd-09-bridge-4",
      slideId: "bridge-flash-to-aoti",
      title: "AOTI C++20 Compilation and Fused CUDA Graph Replay",
      category: "systems",
      markdown:
        "In eager PyTorch, each Python operator traverses dispatcher hooks, CPython reference counting, and individual `cudaLaunchKernel` calls, costing `~5–20 μs` per op and adding up to `~1.85 ms` across a deep physics transformer. PyTorch Ahead-of-Time Inductor (AOTI) emits standalone C++20 code and captures fused Triton kernels inside a single CUDA Graph replay, shrinking host launch overhead to `~0.03 ms` for deterministic closed-loop deployment [@flare2025].",
      formula: "T_{\\mathrm{eager}} = T_{\\mathrm{py}} + \\sum_{i=1}^{L} (t_{\\mathrm{launch}, i} + t_{\\mathrm{gpu}, i}) \\gg T_{\\mathrm{AOTI}} = t_{\\mathrm{graph}} + T_{\\mathrm{fused}}(N)",
      citations: ["flare2025"]
    },
    {
      id: "dd-09-step-4",
      slideId: "aoti-dispatch-waterfall",
      title: "Amdahl's Law Across Mesh Scales in Closed-Loop Control",
      category: "systems",
      markdown:
        "Because $T_{\\mathrm{GPU}}(N)$ scales linearly with mesh node count $N$ while Python host dispatch $T_{\\mathrm{host}} \\approx 1.85\\,\\mathrm{ms}$ stays constant, the AOTI speedup ratio $T_{\\mathrm{eager}} / T_{\\mathrm{AOTI}}$ climbs steeply as $N$ shrinks into the `8k–24k` real-time regime [@flare2025]. On `100k+`-node offline CFD sweeps, GPU compute dominates and speedup narrows; on `500 Hz` robotic policies and interactive surrogates, eliminating host overhead is the deciding factor.",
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
