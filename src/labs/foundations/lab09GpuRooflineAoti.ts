import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  const pad = 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(180, safe.h - pad * 2);
  const gap = 12;

  const onlyRoof = layers.roofline && !layers.cubesphere && !layers.aoti && !layers.flash;
  const cubeAndTopK = !layers.roofline && layers.cubesphere && layers.topk;
  const onlyFlash = !layers.roofline && !layers.cubesphere && layers.flash;
  const stackVert = safe.w < 580 || safe.w < safe.h * 0.95;

  let roofPanel = { x: x0, y: y0, w, h };
  let geomPanel = { x: x0, y: y0, w, h };
  let topKPanel = { x: x0, y: y0, w, h };
  const flashPanel = { x: x0, y: y0, w, h };
  let aotiPanel = { x: x0, y: y0, w, h };

  if (onlyRoof) {
    roofPanel = { x: x0, y: y0, w, h };
  } else if (cubeAndTopK && stackVert) {
    const topH = Math.max(115, Math.round((h - gap) * 0.54));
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
    const topH = Math.max(110, Math.round((h - gap * 2) * 0.42));
    const remH = Math.max(110, h - topH - gap * 2);
    const midH = Math.max(58, Math.round(remH * 0.54));
    roofPanel = { x: x0, y: y0, w, h: topH };
    geomPanel = { x: x0, y: y0 + topH + gap, w, h: midH };
    aotiPanel = { x: x0, y: y0 + topH + gap + midH + gap, w, h: Math.max(52, remH - midH) };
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

  const plotX = roofPanel.x + 48;
  const plotY = roofPanel.y + 50;
  const plotW = Math.max(60, roofPanel.w - 68);
  const plotH = Math.max(60, roofPanel.h - 86);

  const geomCx = geomPanel.x + geomPanel.w * 0.5;
  const geomCy = geomPanel.y + 38 + (geomPanel.h - 56) * 0.52;
  const geomScale = Math.min(geomPanel.w - 48, geomPanel.h - 86) / 3.4;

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
        { viewBox: `0 0 ${svgW} 68`, width: "100%", style: { display: "block" } },
        h("text", { x: 0, y: 10, fontSize: 9, fill: PALETTE.sub }, `Naive [N,K,C]: ${naiveMB.toFixed(1)} MB`),
        h("rect", { x: 0, y: 14, width: svgW, height: 7, rx: 3, fill: PALETTE.red }),
        h("text", { x: 0, y: 34, fontSize: 9, fill: PALETTE.sub }, `Tiled SRAM: ${flashMB.toFixed(1)} MB`),
        h("rect", { x: 0, y: 38, width: svgW, height: 7, rx: 3, fill: PALETTE.soft }),
        h("rect", {
          x: 0,
          y: 38,
          width: Math.max(4, (flashMB / Math.max(1e-3, naiveMB)) * svgW),
          height: 7,
          rx: 3,
          fill: PALETTE.green
        }),
        h(
          "text",
          {
            x: 0,
            y: 60,
            fontSize: 8.5,
            fontFamily: "ui-monospace, monospace",
            fill: sim.flashAttn.fitsL4Sram ? PALETTE.blue : PALETTE.orange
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
        { viewBox: `0 0 ${svgW} 44`, width: "100%", style: { display: "block" } },
        h("rect", { x: 0, y: 4, width: svgW, height: 7, rx: 3, fill: `${PALETTE.orange}66` }),
        h("rect", {
          x: 0,
          y: 4,
          width: Math.max(4, (topKRegMB / Math.max(1e-3, topKNaiveMB)) * svgW),
          height: 7,
          rx: 3,
          fill: PALETTE.purple
        }),
        h(
          "text",
          { x: 0, y: 24, fontSize: 8.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          `HBM Heap: ${topKNaiveMB.toFixed(1)} MB  →  Reg Top-K: ${topKRegMB.toFixed(1)} MB`
        ),
        h(
          "text",
          { x: 0, y: 38, fontSize: 8.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.blue },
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
      id: "intro-1-roofline",
      kicker: "Hardware Bottlenecks",
      title: "Compute Speed vs Memory Bandwidth: The Roofline",
      body: "On this log-log Roofline chart, the horizontal axis tracks **Operational Intensity `I`** (FLOPs computed per byte fetched from off-chip DRAM) and the vertical axis tracks **Attainable Throughput** (TFLOP/s). A GPU has two speed limits: peak compute and memory bandwidth (GB/s), so two models with identical FLOP counts can differ by 20× in real latency depending on memory traffic! Kernels left of ridge point `I*` sit on the sloped memory-bandwidth ramp, while kernels right of `I*` hit the flat compute ceiling. Note NVIDIA L4 uses 300 GB/s GDDR6 (`I* ≈ 403.3 F/B`) whereas H100 uses 3350 GB/s HBM3 (`I* ≈ 295.2 F/B`).",
      callout: "Moving right along Operational Intensity I lifts real speed up the ramp toward the chip's Tensor Core ceiling.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-2-cubesphere",
      kicker: "3D Spatial Hashing",
      title: "Shrinking Search Volume and Register Top-K",
      body: "Mesh and particle neural networks repeatedly search for all neighbors inside a 3D sphere of radius r (green). To avoid scanning all N points, spatial hashing sorts points into grid cells and checks only neighboring cells. Coarse 1.0r cells force a red 3×3×3 cube of volume (3r)³ = 27r³, leaving 84.5% empty corner waste. Halving cell width to 0.5r gives a purple 5×5×5 cube of volume (2.5r)³ = 15.625r³, cutting rejected candidates by 1.728×. On the right, holding Top-K candidates inside fast GPU warp registers skips repeated slow DRAM heap passes.",
      callout: "Finer 0.5r cells hug the green sphere tightly while register Top-K slashes global DRAM sorting traffic.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["cubesphere", "topk"],
      focusHandles: [],
      hudIndices: [2],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-flash",
      kicker: "On-Chip Memory",
      title: "SRAM Tiling and Online Softmax (FlashAttention)",
      body: "GPUs carry a tiny, ultra-fast scratchpad right next to compute cores called SRAM (128 KB per SM on L4, 228 KB on H100), far faster than large off-chip HBM/GDDR6 memory. Naive attention writes giant [N, K, C] intermediate tensors out to off-chip memory and reads them right back. FlashAttention slices queries and keys into small tiles of width B inside SRAM and uses online softmax (updating running max m and sum ℓ per tile) so intermediates never spill out, as long as tile size fits within the chip's SRAM budget.",
      callout: "Notice at Tile B = 128 and Head Dim C = 128, the footprint overflows L4's 128 KB SRAM dashed line!",
      presetPatch: {
        gpuId: "l4",
        nTokens: 65536,
        kNeighbors: 96,
        dimC: 128,
        tileSize: 128
      },
      visibleLayers: ["flash"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-4-aoti",
      kicker: "Systems Stack",
      title: "Eliminating Python Launch Overhead With AOTI C++20",
      body: "Once spatial hashing, register Top-K, and SRAM tiling shrink GPU math down to fractions of a millisecond, a surprising bottleneck takes over on the CPU host: eager Python spends ~1.85 ms per step dispatching ops one by one (red bar). Compiling the full model ahead of time with PyTorch AOTI (Ahead-of-Time Inductor) emits standalone C++20 code with fused CUDA graphs, erasing nearly all red host overhead and amber launch gaps.",
      callout: "On real-time small meshes (N ≤ 24,576), removing Python host dispatch speeds up each step by more than 3.5×.",
      presetPatch: {
        gpuId: "h100",
        nTokens: 24576,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline", "cubesphere", "aoti"],
      focusHandles: [],
      hudIndices: [4],
      autoPlay: false,
      camera: { scale: 1.02, nx: 0.58, ny: 0.56 }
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
      body: "In our intro, we defined operational intensity I = FLOPs / Bytes moved from off-chip DRAM. On this log-log Roofline plot, attainable throughput equals min(P_peak, I · BW): left of ridge point I*, kernels stall waiting on memory bandwidth (the sloped ramp), leaving Tensor Cores idle; right of I*, kernels hit the flat compute roof. Compare NVIDIA L4 (300 GB/s GDDR6, 121 TF/s, I* ≈ 403.3 F/B) with H100 (3350 GB/s HBM3, 989 TF/s, I* ≈ 295.2 F/B). Drag Kernel I rightward past I* or switch Target GPU to H100.",
      tryPrompt: "Drag Kernel I (FLOP/B) past the ridge point I* into Compute-Bound, or switch Target GPU to NVIDIA H100.",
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
        prompt: "Switch to NVIDIA H100 (HBM3) or drag Kernel I past ridge point I* into Compute-Bound.",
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
      takeaway: "Attainable throughput equals min(P_peak, I · BW); crossing ridge point I* separates bandwidth-starved from compute-bound kernels.",
      whyExplanation:
        "Moving across ridge point I* or comparing GDDR6 against HBM3 exposed why arithmetic intensity governs real GPU throughput: unfused operations like Naive Softmax (I ≈ 1.8 F/B) crawl far left on the memory ramp, while fused matrix multiplies (GEMM, I ≈ 640 F/B) saturate Tensor Cores. Making Physics AI fast starts by cutting wasted memory bytes.",
      camera: { scale: 1.10, nx: 0.52, ny: 0.48 },
      formalization: {
        label: "Formalize: Roofline & Ridge Point",
        formula: "P_{\\mathrm{att}}(I) = \\min\\!\\big(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW}\\big), \\qquad I^* = \\frac{P_{\\mathrm{peak}}}{\\mathrm{BW}}",
        note: "L4 ($300\\,\\mathrm{GB/s}$ GDDR6, $121\\,\\mathrm{TF/s}$) gives $I^* \\approx 403.3\\,\\mathrm{FLOP/B}$; H100 ($3350\\,\\mathrm{GB/s}$ HBM3, $989\\,\\mathrm{TF/s}$) gives $I^* \\approx 295.2\\,\\mathrm{FLOP/B}$ [@williams2009roofline].",
        citations: ["williams2009roofline"]
      }
    },
    {
      id: "cube-sphere-rejection",
      title: "3D 5³ Cube-Sphere Rejection & Register Top-K",
      bridgePages: [
        {
          id: "bridge-roofline-to-hash",
          kicker: "Concept Bridge",
          title: "Cutting Wasted DRAM Bytes in 3D Neighbor Search",
          body: "Step 1 showed that moving rightward on the Roofline means reducing DRAM bytes per FLOP. Mesh neural operators spend huge memory traffic finding the K nearest points inside a 3D radius r (green circle). A spatial hash bins points into grid cells: using cell width 1.0r forces querying a red 3×3×3 cube of volume (3r)³ = 27r³ (only 15.5% sphere fill). Halving cell width to 0.5r queries a tighter purple 5×5×5 cube of volume (2.5r)³ = 15.625r³ (26.8% fill), cutting false-positive distance checks by 1.728×. Keeping the top K candidates in tiny warp registers avoids writing log₂ K sorting passes back to slow off-chip HBM.",
          callout: "Even before running a single attention matmul, tighter hash cells and register Top-K strip out wasted global memory traffic.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 65536,
            kNeighbors: 64,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["cubesphere", "topk"],
          focusHandles: [],
          hudIndices: [2],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Drag the green Search Radius r handle on the left to see both hash stencils rescale around the sphere while the 1.728× rejection savings stays geometrically fixed. On the right, raise Neighbors K from 32 up to ≥ 80 to watch HBM-heap DRAM traffic (red bar, scaling with log₂ K passes) tower more than 4.5× above Register-Threshold Top-K (green bar).",
      tryPrompt: "Drag Search Radius r and raise Neighbors K ≥ 80 to compare Register Top-K vs HBM-Heap DRAM traffic.",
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
      hudIndices: [2, 0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Neighbors K ≥ 80 to observe Register Top-K cutting DRAM traffic > 4.5× vs an HBM heap.",
        check: (sim, params) =>
          Number(params.kNeighbors ?? 32) >= 80 && sim.topK.trafficReductionRatio > 4.5,
        progressText: (sim, params) =>
          `K=${Number(params.kNeighbors ?? 32)}/80 · Reg Top-K ↓ ${sim.topK.trafficReductionRatio.toFixed(2)}× (${sim.topK.hbmHeapMB.toFixed(1)} vs ${sim.topK.regThresholdMB.toFixed(1)} MB)`
      },
      microCheck: {
        question:
          "Why does switching from a 3×3×3 (1.0r cell) grid to a 5×5×5 (0.5r cell) grid reduce candidate radius-search rejections by 1.73×?",
        options: [
          "The bounding stencil volume drops from (3r)³ = 27r³ to (2.5r)³ = 15.625r³, raising sphere fill from 15.5% to 26.8%",
          "It replaces Euclidean distance checks with L1 Manhattan distance inside HBM",
          "It doubles the Tensor Core ridge point I* from 295 to 590 FLOP/B",
          "It ignores all points located farther than 0.5r from the query point"
        ],
        correctIndex: 0,
        hint: "Compare the total side length of the queried cell cube: 3 cells of width 1.0r vs 5 cells of width 0.5r.",
        explanation:
          "Halving cell width to 0.5r while inspecting ±2 cells around the query covers radius r inside a 2.5r cube instead of a 3r cube: 27 / 15.625 = 1.728× fewer false-positive candidates."
      },
      takeaway: "A 5×5×5 (0.5r) stencil slashes 3D candidate rejections 1.728× while warp-register top-K avoids HBM heap DRAM traffic.",
      whyExplanation:
        "Raising neighbor count K showed how register Top-K eliminates multi-pass global DRAM sorting relative to an HBM heap, while the 5×5×5 spatial hash trims empty bounding-cube volume by 1.728×. On dense 100k-node boundary-layer meshes, both optimizations keep neighbor search from starving the GPU.",
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Cube-Sphere Fill Fraction",
        formula:
          "\\eta_{5^3} = \\frac{\\frac{4}{3}\\pi r^3}{(2.5r)^3} \\approx 26.81\\%, \\qquad \\eta_{3^3} = \\frac{\\frac{4}{3}\\pi r^3}{(3r)^3} \\approx 15.51\\%, \\qquad \\frac{V_{3^3}}{V_{5^3}} = 1.728",
        note: "Dense $y^+$ boundary layers get $1.728\\times$ fewer rejected candidates and multi-fold DRAM savings via register top-$K$ [@geotransolver2025].",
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
          body: "Step 2 pruned neighbor lists down to K closest points per node. Next, attention multiplies queries Q, keys K, and values V across N nodes, K neighbors, and head dimension C. A naive implementation writes huge [N, K, C] and [N, K] score tensors back to slow off-chip HBM (red bar). FlashAttention keeps small blocks of width Tile B inside ultra-fast on-chip SRAM (128 KB per SM on L4, 228 KB on H100) using online softmax, updating running row max m and normalizer ℓ as key-value tiles stream past. The tradeoff: Tile B × Head Dim C must still fit inside the GPU's physical SRAM budget.",
          callout: "Watch the bottom meter: dashed vertical lines mark L4's 128 KB SRAM limit and H100's 228 KB SRAM limit.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 65536,
            kNeighbors: 96,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["flash"],
          focusHandles: [],
          hudIndices: [3],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Here we deliberately start oversized at Head Dim C = 128 and Tile B = 128, so the working tile overflows L4's 128 KB SRAM dashed line (turning amber/red). Shrink either FlashAttn Tile B or Head Dim C until the meter slides left of the L4 128 KB mark while keeping massive green HBM traffic savings over naive [N, K, C] attention.",
      tryPrompt: "At C=128 and Tile B=128 the tile overflows L4's 128 KB SRAM (160 KB)! Shrink Tile B or Dim C until it fits.",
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
      hudIndices: [3, 0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reduce FlashAttn Tile B or Head Dim C so the SRAM tile fits inside L4's 128 KB budget.",
        check: (sim) => sim.flashAttn.fitsL4Sram,
        progressText: (sim) =>
          `SRAM Tile: ${sim.flashAttn.sramTileKB.toFixed(1)} KB / 128 KB L4 · HBM ↓ ${sim.flashAttn.hbmSavingsRatio.toFixed(1)}×`
      },
      microCheck: {
        question:
          "How does FlashAttention compute exact softmax across K neighbors without materializing the [N, K] score matrix in HBM?",
        options: [
          "It maintains running row maxima m and normalizers ℓ inside on-chip SRAM via online softmax rescaling",
          "It zeros out all attention weights smaller than 0.1 during the forward pass",
          "It spills the full [N, K, C] tensor into CPU system memory instead of GPU HBM",
          "It drops every second neighbor randomly so softmax only touches half the keys"
        ],
        correctIndex: 0,
        hint: "When a new key tile brings a larger maximum m_tilde, prior partial sums can be rescaled by exp(m - m_new).",
        explanation:
          "Online softmax tracks running (m, ℓ) in on-chip SRAM, letting tiles stream cleanly and producing mathematically exact softmax output without ever writing [N, K] or [N, K, C] to HBM."
      },
      takeaway: "Online-softmax SRAM tiling avoids [N,K,C] HBM writes while tile width B and head dim C must respect on-chip SRAM capacity.",
      whyExplanation:
        "Shrinking Tile B or Head Dim C brought the tile cleanly back inside L4's 128 KB SRAM ceiling while keeping huge HBM bandwidth savings over naive attention. Online softmax makes tiling exact, yet every kernel must size its tiles for the target chip's real SRAM limit.",
      camera: { scale: 1.08, nx: 0.50, ny: 0.52 },
      formalization: {
        label: "Formalize: Online Softmax Rescaling",
        formula: "m_{\\mathrm{new}} = \\max(m, \\tilde{m}), \\qquad \\ell_{\\mathrm{new}} = e^{m - m_{\\mathrm{new}}}\\ell + e^{\\tilde{m} - m_{\\mathrm{new}}}\\tilde{\\ell}",
        note: "Keeping $(B_r, B_c)$ tiles in SRAM cuts attention DRAM traffic from $O(NKC)$ to $O(NC)$ [@dao2022flashattn; @flare2025].",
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
          body: "Steps 1 to 3 optimized everything happening on the GPU chip itself: operational intensity, 5³ spatial hashing, register Top-K, and FlashAttention SRAM tiling. On large meshes (98k+ nodes), GPU math dominates total step time. On smaller real-time meshes (≤ 24k nodes), GPU kernels finish so fast that the CPU host interpreter becomes the bottleneck: eager Python spends ~1.85 ms queuing ops (red bar) plus amber CUDA launch gaps. AOTI (Ahead-of-Time Inductor) compiles the model into standalone C++20 with fused launches, collapsing the red bar to ~0.03 ms.",
          callout: "In the waterfall chart on the next screen: Red = CPU Python overhead, Amber = Kernel launch gap, Blue = Actual GPU compute.",
          presetPatch: {
            gpuId: "l4",
            nTokens: 24576,
            kNeighbors: 64,
            dimC: 64,
            tileSize: 64
          },
          visibleLayers: ["roofline", "cubesphere", "aoti"],
          focusHandles: [],
          hudIndices: [4],
          autoPlay: false,
          camera: { scale: 1.02, nx: 0.56, ny: 0.56 }
        }
      ],
      body: "Here all three systems layers sit side by side: the Roofline, the 3D Cube-Sphere stencil, and the AOTI Dispatch Waterfall (bottom right). Notice at N = 98,304 nodes, the blue GPU compute bar is long so AOTI's speedup looks modest. Lower Mesh / Point Nodes N down to ≤ 24,576 to watch red Python dispatch dwarf GPU work and push AOTI speedup past 3.5×.",
      tryPrompt: "Lower Mesh Nodes N ≤ 24576 to expose Python dispatch overhead and push AOTI speedup ≥ 3.5×.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 98304,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleControls: ["nTokens", "gpuId"],
      visibleLayers: ["roofline", "cubesphere", "aoti"],
      canvasStage: "synthesis",
      focusHandles: ["workload", "radius"],
      hudIndices: [4, 0, 1, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Lower Mesh Nodes N ≤ 24576 to expose Python dispatch dominance and achieve AOTI speedup ≥ 3.5×.",
        check: (sim, params) =>
          Number(params.nTokens ?? 98304) <= 24576 &&
          (sim.aoti[2]?.speedupVsEager ?? 0) >= 3.5,
        progressText: (sim, params) =>
          `N=${Number(params.nTokens ?? 98304)} · AOTI Speedup: ${(sim.aoti[2]?.speedupVsEager ?? 1).toFixed(2)}× (target ≥ 3.5×)`
      },
      takeaway: "AOTI C++20 compilation eliminates ~1.85 ms Python dispatch overhead, unlocking real-time closed-loop neural physics.",
      whyExplanation:
        "Dropping the node count N exposed that on real-time small meshes, eager Python host dispatch takes longer than the entire GPU computation. Compiling the fused model into standalone C++20 via AOTI eliminates that red host bottleneck so closed-loop physics and robot policies run near hardware speed.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Host-Dispatch Latency Budget",
        formula: "T_{\\mathrm{step}} = T_{\\mathrm{host}} + T_{\\mathrm{launch}} + T_{\\mathrm{GPU}}(N), \\qquad \\frac{T_{\\mathrm{eager}}}{T_{\\mathrm{AOTI}}} \\gg 1 \\;(\\text{small } N)",
        note: "Dropping Python dispatch from $1.85\\,\\mathrm{ms}$ to $0.03\\,\\mathrm{ms}$ and fusing launches cuts step latency $>3.5\\times$ [@flare2025].",
        citations: ["flare2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab09-q1-ridge-point",
      title: "Why L4 Has a Higher Ridge Point Than H100",
      question:
        "NVIDIA L4 gives 121 TF/s peak and 300 GB/s GDDR6 (I* ≈ 403 F/B), whereas H100 gives 989 TF/s and 3350 GB/s HBM3 (I* ≈ 295 F/B). What does L4's higher ridge point mean practically?",
      options: [
        "L4 hits peak compute faster than H100 on low-intensity operations like Naive Softmax",
        "Kernels on L4 need more FLOPs per byte fetched from memory before they stop waiting on GDDR6 bandwidth and saturate Tensor Cores",
        "L4 has 11× higher memory bandwidth per Tensor Core than H100",
        "Operations with I = 350 F/B are compute-bound on L4 and memory-bound on H100"
      ],
      correctIndex: 1,
      hint: "Use I* = P_peak / BW: a smaller memory pipe relative to peak compute pushes ridge point I* to the right.",
      explanation:
        "Because L4 pairs modest 300 GB/s GDDR6 bandwidth with strong 121 TF/s compute, I* = 121,000 / 300 ≈ 403.3 F/B. A kernel with I = 350 F/B is already compute-bound on H100 (350 > 295), yet still starved on the sloped memory ramp on L4 (350 < 403).",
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
        "In 3D spatial hashing for radius r, what physical benefit comes from cutting cell width in half (1.0r → 0.5r) and querying a 5×5×5 stencil instead of 3×3×3?",
      options: [
        "It increases the sphere radius r automatically without changing the mesh",
        "It reduces the number of grid cells inspected from 27 to 9",
        "It shrinks the outer bounding cube from side 3r to side 2.5r (volume 27r³ → 15.625r³), cutting wasted candidate checks by 1.728×",
        "It eliminates all floating-point distance arithmetic completely"
      ],
      correctIndex: 2,
      hint: "Compare total volume of 3 cells × 1.0r versus 5 cells × 0.5r along each axis.",
      explanation:
        "A 3×3×3 grid of 1.0r cells wraps the radius-r sphere in a 3r cube (27r³), where corners waste 84.5% of checks. A 5×5×5 grid of 0.5r cells needs only ±2 cells around the query cell, wrapping the sphere in a 2.5r cube (15.625r³) for a 27 / 15.625 = 1.728× reduction in false positives.",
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
        "Why does warp-register Top-K cut DRAM traffic so sharply compared to maintaining an HBM priority heap as K grows large?",
      options: [
        "Register Top-K drops neighbors randomly without checking distances",
        "Registers double GPU peak GDDR6 bandwidth automatically",
        "An HBM heap skips reading neighbor coordinates completely",
        "Keeping candidate distances inside ultra-fast per-thread registers avoids repeated log₂ K read/write passes to slow off-chip DRAM/HBM"
      ],
      correctIndex: 3,
      hint: "Think about how many times a binary heap in global memory reads and swaps elements per inserted neighbor.",
      explanation:
        "Updating a heap in HBM incurs O(log₂ K) global memory trips per candidate point, pushing the kernel deep into the memory-bound ramp. Maintaining thresholds inside on-chip warp registers touches DRAM once, cutting memory traffic multi-fold at K ≥ 80.",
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
        "You move a FlashAttention kernel with Tile B = 128 and Head Dim C = 128 from an H100 (228 KB SRAM) down to an L4 (128 KB SRAM). What happens and how do you fix it?",
      options: [
        "The tile overflows L4's 128 KB SRAM budget; shrinking Tile B (e.g., to 64) keeps the exact same online softmax math while fitting on-chip",
        "The kernel fails permanently unless you disable softmax normalization",
        "L4 doubles its physical SRAM automatically when running FlashAttention",
        "Switching to eager Python expands SRAM capacity from 128 KB to 256 KB"
      ],
      correctIndex: 0,
      hint: "Compare the 160 KB footprint at B = 128, C = 128 against H100's 228 KB line vs L4's 128 KB line.",
      explanation:
        "At B = 128 and C = 128, the Q/K/V tile occupies more than L4's 128 KB per-SM scratchpad even though it fits inside H100's 228 KB. Lowering Tile B keeps online softmax mathematically exact while fitting cleanly inside L4's SRAM without spilling to GDDR6.",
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
        "Why does compiling a neural physics model with AOTI C++20 produce a much bigger speedup ratio at N = 16,384 nodes than at N = 131,072 nodes?",
      options: [
        "At N = 131,072 nodes, Python dispatch takes 10× longer than at small N",
        "At small N, fixed ~1.85 ms eager Python dispatch and kernel launch gaps dominate tiny GPU runtime, so removing host overhead yields >3.5× total speedup",
        "AOTI only works for tensor sizes below 32,768 and falls back to NumPy above that",
        "Large meshes bypass the GPU completely and execute purely on the CPU host"
      ],
      correctIndex: 1,
      hint: "Recall T_step = T_host + T_launch + T_GPU(N): which term stays constant while T_GPU(N) shrinks with N?",
      explanation:
        "Eager Python host dispatch (~1.85 ms) is mostly fixed overhead independent of mesh size N. When N is small enough that GPU execution takes under 0.5 ms, removing Python dispatch and fusing CUDA launches cuts total latency dramatically; at huge N, GPU math dominates and masks the host savings.",
      presetPatch: {
        gpuId: "l4",
        nTokens: 16384,
        kNeighbors: 64,
        dimC: 64,
        tileSize: 64
      },
      visibleLayers: ["roofline", "cubesphere", "aoti"],
      hudIndices: [4]
    }
  ],
  diveDeeper: [
    {
      id: "roofline-hardware-bounds",
      title: "Williams et al. (2009) Roofline & L4 vs H100 Specs",
      category: "systems",
      markdown:
        "Operational intensity $I = \\mathrm{FLOPs} / \\mathrm{Bytes}_{\\mathrm{DRAM}}$ determines whether a Physical AI operator is bandwidth-starved or compute-bound [@williams2009roofline]. Note that NVIDIA L4 uses $300\\,\\mathrm{GB/s}$ GDDR6 (not HBM3), giving ridge point $I^*_{\\mathrm{L4}} = 121\\,\\mathrm{TFLOP/s} / 300\\,\\mathrm{GB/s} \\approx 403.3\\,\\mathrm{FLOP/B}$, whereas H100 SXM pairs $3350\\,\\mathrm{GB/s}$ HBM3 with $989\\,\\mathrm{TFLOP/s}$ `bf16` ($I^*_{\\mathrm{H100}} \\approx 295.2\\,\\mathrm{FLOP/B}$).",
      formula:
        "P_{\\mathrm{att}}(I) = \\min\\!\\big(P_{\\mathrm{peak}},\\; I \\cdot \\mathrm{BW}\\big), \\qquad I^* = \\frac{P_{\\mathrm{peak}}}{\\mathrm{BW}}",
      citations: ["williams2009roofline"]
    },
    {
      id: "cube-sphere-geometry",
      title: "3D Spatial Hashing: (2.5r)³ vs (3r)³ Candidate Fill",
      category: "theory",
      markdown:
        "Fixed-radius neighbor search on boundary-layer meshes inspects all points in neighboring hash cells [@geotransolver2025]. Using cell size $h = r$ requires a $3\\times 3\\times 3$ stencil of volume $(3r)^3 = 27r^3$, so only $\\frac{4}{3}\\pi / 27 \\approx 15.51\\%$ of the stencil lies inside the radius-$r$ sphere. Using $h = 0.5r$ with a $5\\times 5\\times 5$ stencil reduces bounding volume to $(2.5r)^3 = 15.625r^3$ ($26.81\\%$ fill), a $1.728\\times$ rejection reduction.",
      formula:
        "\\eta_{5^3} = \\frac{\\frac{4}{3}\\pi r^3}{(2.5r)^3} \\approx 26.81\\%, \\qquad \\eta_{3^3} = \\frac{\\frac{4}{3}\\pi r^3}{(3r)^3} \\approx 15.51\\%, \\qquad \\frac{V_{3^3}}{V_{5^3}} = 1.728",
      citations: ["geotransolver2025"]
    },
    {
      id: "online-softmax-sram",
      title: "Online-Softmax FlashAttention & FLARE Low-Rank Routing",
      category: "architecture",
      markdown:
        "FlashAttention [@dao2022flashattn] maintains running row maxima $m_i$ and normalizers $\\ell_i$ in on-chip SRAM so attention scores never touch HBM, slashing DRAM traffic from $O(N K C)$ to $O(N C)$. Linearized physics-attention engines like FLARE [@flare2025] similarly project onto low-rank latent slices before fused C++20 AOTI execution.",
      formula:
        "m_{\\mathrm{new}} = \\max(m, \\tilde{m}), \\qquad \\ell_{\\mathrm{new}} = e^{m - m_{\\mathrm{new}}}\\ell + e^{\\tilde{m} - m_{\\mathrm{new}}}\\tilde{\\ell}",
      citations: ["dao2022flashattn", "flare2025"]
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

        drawPillLabel(
          ctx,
          `${gId.toUpperCase()} I*=${spec.ridgePoint.toFixed(1)}`,
          clamp(pRidge.x, lay.plotX + 58, lay.plotX + lay.plotW - 58),
          Math.max(lay.plotY + 14, pRidge.y - 14),
          { color, border: `${color}55` }
        );
        ctx.restore();
      };

      drawRoofCurve("h100", PALETTE.purple, gpuId === "h100");
      drawRoofCurve("l4", PALETTE.blue, gpuId === "l4");

      const landmarks = [
        { name: "Naive Softmax", i: 1.8, color: PALETTE.red },
        { name: "Reg Top-K", i: 26, color: PALETTE.orange },
        { name: "FlashAttn", i: 190, color: PALETTE.green },
        { name: "GEMM", i: 640, color: PALETTE.ink }
      ];
      for (const lm of landmarks) {
        const evalLm = computeRooflinePoint(gpuId, lm.i);
        const lp = roofToPx(lay, lm.i, evalLm.attainableTflops);
        ctx.beginPath();
        ctx.arc(lp.x, lp.y, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = lm.color;
        ctx.fill();
        ctx.font = "600 8.5px ui-monospace, monospace";
        ctx.fillStyle = lm.color;
        if (lm.name === "Naive Softmax") {
          ctx.textAlign = "left";
          ctx.fillText(lm.name, lp.x + 6, lp.y + 12);
        } else if (lm.name === "Reg Top-K") {
          ctx.textAlign = "left";
          ctx.fillText(lm.name, lp.x + 8, lp.y + 20);
        } else {
          ctx.textAlign = "center";
          ctx.fillText(lm.name, lp.x, lp.y + 14);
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
        `I=${activeRoof.intensity.toFixed(1)} F/B → ${activeRoof.attainableTflops.toFixed(1)} TF/s (${activeRoof.computeUtilPct.toFixed(0)}%)`,
        lay.plotX + 8,
        lay.plotY + 14,
        {
          align: "left",
          color: activeRoof.regime === "Compute-Bound" ? PALETTE.green : PALETTE.orange,
          border: activeRoof.regime === "Compute-Bound" ? PALETTE.green : PALETTE.orange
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
        "3D Cube-Sphere Candidate Rejection",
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
        `1.728× fewer rejections (26.8% vs 15.5%)`,
        cx,
        lay.geomPanel.y + lay.geomPanel.h - 16,
        { color: PALETTE.purple, border: `${PALETTE.purple}44` }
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
      const maxMB = Math.max(1e-3, hbmMB);
      const nTokens = Number(state.params.nTokens ?? 65536);
      const kNeighbors = Number(state.params.kNeighbors ?? 64);

      ctx.save();
      const y1 = tInner.y + 34;
      ctx.font = "600 11.5px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(`HBM Heap (log₂ K passes)`, tInner.x, y1);
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText(`${hbmMB.toFixed(1)} MB`, tInner.x + tInner.w, y1);

      drawRoundedBox(ctx, tInner.x, y1 + 10, tInner.w, 24, 6, {
        fill: `${PALETTE.red}cc`
      });

      const y2 = y1 + 64;
      ctx.font = "600 11.5px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(`Register-Threshold Top-K`, tInner.x, y2);
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "right";
      ctx.fillText(`${regMB.toFixed(1)} MB`, tInner.x + tInner.w, y2);

      drawRoundedBox(ctx, tInner.x, y2 + 10, tInner.w, 24, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      drawRoundedBox(
        ctx,
        tInner.x,
        y2 + 10,
        Math.max(10, (regMB / maxMB) * tInner.w),
        24,
        6,
        { fill: PALETTE.green }
      );

      drawPillLabel(
        ctx,
        `N=${nTokens.toLocaleString()} queries · K=${kNeighbors} · Intensity boost ${state.sim.topK.regIntensityBoost.toFixed(2)}×`,
        tInner.cx,
        tInner.y + tInner.h - 20,
        { color: PALETTE.blue, border: `${PALETTE.blue}55` }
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
      const tileSize = Number(state.params.tileSize ?? 64);
      const dimC = Number(state.params.dimC ?? 64);
      const l4Sram = GPU_SPECS.l4.sramKB;
      const h100Sram = GPU_SPECS.h100.sramKB;

      ctx.save();
      // Top half: HBM DRAM Traffic comparison
      const y1 = fInner.y + 24;
      ctx.font = "600 12px Inter, ui-sans-serif, sans-serif";
      const narrowFlash = fInner.w < 440;
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(
        narrowFlash ? "Naive [N,K,C]+[N,K] HBM" : "Naive Materialized [N, K, C] + [N, K] in HBM",
        fInner.x,
        y1
      );
      ctx.font = "600 11.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText(`${naiveMB.toFixed(1)} MB`, fInner.x + fInner.w, y1);
      drawRoundedBox(ctx, fInner.x, y1 + 10, fInner.w, 24, 6, { fill: PALETTE.red });

      const y2 = y1 + 56;
      ctx.font = "600 12px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText(
        narrowFlash ? "FlashAttn Tiled (Q,K,V→O)" : "FlashAttention Online-Softmax Tiled (Q,K,V → O only)",
        fInner.x,
        y2
      );
      ctx.font = "600 11.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "right";
      ctx.fillText(`${flashMB.toFixed(1)} MB`, fInner.x + fInner.w, y2);
      drawRoundedBox(ctx, fInner.x, y2 + 10, fInner.w, 24, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      drawRoundedBox(
        ctx,
        fInner.x,
        y2 + 10,
        Math.max(10, (flashMB / Math.max(1e-3, naiveMB)) * fInner.w),
        24,
        6,
        { fill: PALETTE.green }
      );

      // Bottom half: On-Chip SRAM Tile Budget Meter (L4 128 KB vs H100 228 KB)
      const ySram = y2 + 68;
      const maxSramScale = 256;
      ctx.font = "600 12px Inter, ui-sans-serif, sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(
        narrowFlash
          ? `SRAM Tile (B=${tileSize}, C=${dimC})`
          : `On-Chip SRAM Tile Footprint (B=${tileSize}, C=${dimC})`,
        fInner.x,
        ySram
      );
      ctx.font = "600 11.5px ui-monospace, monospace";
      ctx.fillStyle = fa.fitsL4Sram ? PALETTE.green : PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText(
        narrowFlash
          ? `${fa.sramTileKB.toFixed(1)} KB ${fa.fitsL4Sram ? "✓" : "OVER!"}`
          : `${fa.sramTileKB.toFixed(1)} KB (${fa.fitsL4Sram ? "Fits L4 128 KB ✓" : "Overflows L4 128 KB!"})`,
        fInner.x + fInner.w,
        ySram
      );

      const barY = ySram + 14;
      const barH = 26;
      drawRoundedBox(ctx, fInner.x, barY, fInner.w, barH, 6, {
        fill: PALETTE.soft,
        stroke: PALETTE.line
      });
      const fillW = clamp(fa.sramTileKB / maxSramScale, 0.03, 1) * fInner.w;
      drawRoundedBox(ctx, fInner.x, barY, fillW, barH, 6, {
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
      ctx.lineTo(xL4, barY + barH + 14);
      ctx.moveTo(xH100, barY - 4);
      ctx.lineTo(xH100, barY + barH + 14);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = "600 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "center";
      ctx.fillText(`L4 128 KB`, xL4, barY + barH + 25);
      ctx.fillText(`H100 228 KB`, xH100, barY + barH + 25);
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
      const maxTotal = Math.max(0.5, ...rows.map((r) => r.totalMs));
      const rowGap = (aInner.h - 18) / Math.max(1, rows.length);
      ctx.save();
      rows.forEach((r, idx) => {
        const y = aInner.y + 4 + idx * rowGap;
        ctx.font = "600 9.5px Inter, ui-sans-serif, sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(r.mode, aInner.x, y + 7);
        ctx.font = "600 9px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillStyle = idx === 2 ? PALETTE.green : PALETTE.sub;
        ctx.fillText(`${r.totalMs.toFixed(2)} ms`, aInner.x + aInner.w, y + 7);

        const barY = y + 11;
        const barH = 9;
        const wPy = (r.pythonDispatchMs / maxTotal) * aInner.w;
        const wLaunch = (r.kernelLaunchMs / maxTotal) * aInner.w;
        const wComp = (r.computeMemMs / maxTotal) * aInner.w;

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(aInner.x, barY, aInner.w, barH);
        ctx.fillStyle = PALETTE.red;
        ctx.fillRect(aInner.x, barY, wPy, barH);
        ctx.fillStyle = PALETTE.amber;
        ctx.fillRect(aInner.x + wPy, barY, wLaunch, barH);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(aInner.x + wPy + wLaunch, barY, wComp, barH);
      });

      ctx.font = "500 8.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.fillText(
        "Red: Py · Amber: Launch · Blue: GPU",
        aInner.cx,
        aInner.y + aInner.h - 3
      );
      ctx.restore();
    }

    // Handles
    const handles = buildLab09Handles(safe, state);
    for (const h of handles) {
      const focused = isHandleFocused(state, h.id);
      const accent = h.id === "workload" ? PALETTE.green : PALETTE.purple;
      drawDragHandle(ctx, h, {
        accent: focused ? accent : PALETTE.mute,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  },
  Inspector: Lab09Inspector
};
