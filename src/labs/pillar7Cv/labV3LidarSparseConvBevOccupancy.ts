import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeSparseVoxelBevOccupancy } from "../../sim/spatialCvCore";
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

export interface LabV3Sim {
  view: "bev" | "sparse";
  depthSigma: number;
  lidarFusionWeight: number;
  camFovDeg: number;
  gridSizeN: number;
  surfaceOccupancyPct: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "bev",
  depthSigma: 1.8,
  lidarFusionWeight: 0.25,
  camFovDeg: 70,
  gridSizeN: 32,
  surfaceOccupancyPct: 8.0
};

function buildParamsKey(sim: LabV3Sim): string {
  return `${sim.view}|${sim.depthSigma.toFixed(2)}|${sim.lidarFusionWeight.toFixed(2)}|${sim.camFovDeg}|${sim.gridSizeN}|${sim.surfaceOccupancyPct.toFixed(1)}`;
}

function toSimParams(params: LabParams): LabV3Sim {
  const viewRaw = String(params.view ?? "bev");
  const view: "bev" | "sparse" = viewRaw === "sparse" ? "sparse" : "bev";
  const depthSigma = clamp(Number(params.depthSigma ?? 1.8), 0.2, 4.0);
  const lidarFusionWeight = clamp(Number(params.lidarFusionWeight ?? 0.25), 0.0, 1.0);
  const camFovDeg = clamp(Number(params.camFovDeg ?? 70), 30, 120);
  const gridSizeN = clamp(Math.round(Number(params.gridSizeN ?? 32)), 8, 64);
  const surfaceOccupancyPct = clamp(Number(params.surfaceOccupancyPct ?? 8.0), 0.5, 25.0);
  const sim: LabV3Sim = { view, depthSigma, lidarFusionWeight, camFovDeg, gridSizeN, surfaceOccupancyPct, lastParamsKey: "" };
  sim.lastParamsKey = buildParamsKey(sim);
  return sim;
}

function syncSimWithParams(sim: LabV3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getPanelInnerRect(p: { x: number; y: number; w: number; h: number }) {
  const isCompactH = p.h < 148;
  const isUltraCompact = p.h < 120;
  const isNarrowW = p.w < 460;
  const pad = isCompactH ? (isUltraCompact ? 6 : 8) : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? (isUltraCompact ? 19 : 22) : isNarrowW ? 30 : 34;
  const x = p.x + pad;
  const y = p.y + headerH;
  const w = Math.max(20, p.w - pad * 2);
  const h = Math.max(20, p.h - headerH - pad);
  return { x, y, w, h };
}

function getV3TrackBounds(left: { x: number; y: number; w: number; h: number }) {
  const isSideTrack = left.w >= 220 && left.h < 185;
  if (isSideTrack) {
    const sideW = clamp(Math.round(left.w * 0.38), 106, 138);
    const sideX = left.x + left.w - sideW;
    const trackX = sideX + 12;
    const trackW = Math.max(44, sideW - 24);
    const handleY = left.y + left.h - 14;
    return {
      isSideTrack: true,
      sideX,
      sideW,
      trackX,
      trackW,
      handleY,
      bounds: { x: sideX, y: left.y, w: sideW, h: left.h }
    };
  }
  const trackW = clamp(left.w - 48, 80, 260);
  const trackX = left.x + (left.w - trackW) * 0.5;
  const handleY = left.y + left.h - 14;
  return {
    isSideTrack: false,
    sideX: left.x,
    sideW: left.w,
    trackX,
    trackW,
    handleY,
    bounds: left
  };
}

const LabV3Inspector: React.FC<LabInspectorProps<LabV3Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "bev", label: "BEV Fusion" },
        { key: "sparse", label: "Sparse Convs" }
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
    p.view === "bev"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Depth Sigma: ${p.depthSigma.toFixed(1)}`),
            React.createElement("input", {
              type: "range",
              min: 0.2,
              max: 4.0,
              step: 0.1,
              value: p.depthSigma,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("depthSigma", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `LiDAR Weight: ${p.lidarFusionWeight.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.0,
              step: 0.05,
              value: p.lidarFusionWeight,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("lidarFusionWeight", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Camera FOV: ${p.camFovDeg} deg`),
            React.createElement("input", {
              type: "range",
              min: 30,
              max: 120,
              step: 5,
              value: p.camFovDeg,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("camFovDeg", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Grid Size N: ${p.gridSizeN}`),
            React.createElement("input", {
              type: "range",
              min: 8,
              max: 64,
              step: 4,
              value: p.gridSizeN,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("gridSizeN", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Surface Occ %: ${p.surfaceOccupancyPct.toFixed(1)}%`),
            React.createElement("input", {
              type: "range",
              min: 0.5,
              max: 25.0,
              step: 0.5,
              value: p.surfaceOccupancyPct,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("surfaceOccupancyPct", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labV3LidarSparseConvBevOccupancy: LabDefinition<LabV3Sim> = {
  slug: "lidar-sparse-conv-bev-occupancy-fusion",
  code: "V.3",
  pillarId: "pillar7_cv",
  title: "3D LiDAR Voxel Sparse Convs, Lift-Splat-Shoot BEV & Occupancy",
  shortTitle: "Sparse Voxel & LSS BEV",
  subtitle: "Fuse camera Lift-Splat-Shoot frustum unprojections with sparse LiDAR range scans in BEV and benchmark submanifold sparse 3D convolutions.",
  tags: ["Spatial CV", "Robotics", "Foundational"],
  previewKind: "lidar-bev",
  controlsSummary: "Switch between BEV occupancy fusion and sparse 3D conv benchmarks; tune camera depth sigma, LiDAR fusion weight, FOV, voxel size N, and occupancy %.",
  landmarkPapers: ["graham2018submanifold", "philion2020lss"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabV3Sim => toSimParams(params),
  resetSim: (sim: LabV3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "blurry-camera-smear",
      label: "Blurry Camera Smear",
      description: "High depth uncertainty causes Lift-Splat-Shoot rays to smear radially without LiDAR anchoring.",
      params: { view: "bev", depthSigma: 3.2, lidarFusionWeight: 0.0, camFovDeg: 70, gridSizeN: 32, surfaceOccupancyPct: 8.0 }
    },
    {
      id: "tight-lss-lidar",
      label: "Tight LSS + LiDAR",
      description: "Low depth sigma combined with 85% LiDAR fusion sharply lifts BEV occupancy IoU.",
      params: { view: "bev", depthSigma: 0.6, lidarFusionWeight: 0.85, camFovDeg: 70, gridSizeN: 32, surfaceOccupancyPct: 8.0 }
    },
    {
      id: "dense-bottleneck",
      label: "Dense 48^3 Bottleneck",
      description: "Higher surface occupancy on a 48x48x48 grid shrinks sparse convolution speedup.",
      params: { view: "sparse", depthSigma: 1.2, lidarFusionWeight: 0.35, camFovDeg: 70, gridSizeN: 48, surfaceOccupancyPct: 14.0 }
    },
    {
      id: "sparse-win",
      label: "Sparse 64^3 Surface Win",
      description: "At 2% occupied surface voxels, submanifold sparse 3D convolutions cut MACs drastically.",
      params: { view: "sparse", depthSigma: 1.2, lidarFusionWeight: 0.35, camFovDeg: 70, gridSizeN: 64, surfaceOccupancyPct: 2.0 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "BEV Fusion", value: "bev" },
        { label: "Sparse Convs", value: "sparse" }
      ]
    },
    {
      kind: "slider",
      key: "depthSigma",
      label: "Depth Sigma",
      min: 0.2,
      max: 4.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "bev") === "bev"
    },
    {
      kind: "slider",
      key: "lidarFusionWeight",
      label: "LiDAR Weight",
      min: 0.0,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "bev") === "bev"
    },
    {
      kind: "slider",
      key: "camFovDeg",
      label: "Camera FOV",
      min: 30,
      max: 120,
      step: 5,
      visibleWhen: (p: LabParams) => String(p.view ?? "bev") === "bev"
    },
    {
      kind: "slider",
      key: "gridSizeN",
      label: "Grid Size N",
      min: 8,
      max: 64,
      step: 4,
      visibleWhen: (p: LabParams) => String(p.view ?? "bev") === "sparse"
    },
    {
      kind: "slider",
      key: "surfaceOccupancyPct",
      label: "Surface Occ %",
      min: 0.5,
      max: 25.0,
      step: 0.5,
      visibleWhen: (p: LabParams) => String(p.view ?? "bev") === "sparse"
    }
  ],

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Sparse Voxel & LSS BEV",
      body: "Imagine trying to sketch an accurate top-down parking-lot map from a single eye-level dashboard photograph. In this lab, you will explore how autonomous vehicles lift flat camera images into top-down **Bird's-Eye View (BEV)** maps, how 360-degree **LiDAR** anchors range and clears monocular smear, and how **submanifold sparse 3D convolutions** dodge the cubic cost of empty air.",
      callout: "Fuse camera Lift-Splat-Shoot frustum unprojections with sparse LiDAR range scans in BEV and benchmark submanifold sparse 3D convolutions.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "BEV Unprojection",
      title: "Lifting Perspective Cameras into Bird-Eye-View",
      body: "A perspective camera ([Lab V.1](#lab=detr-set-prediction-dinov2-open-vocab)) flattens metric depth along every viewing ray inside its 3D viewing cone, called the **camera frustum** (spanned by pixels $u$ across **Camera FOV**). **Lift-Splat-Shoot (LSS)** lifts each pixel back into 3D by guessing a discrete probability $\\alpha(d \\mid u)$ across candidate distances $d$ along its ray. It weights pixel feature $f(u)$ by that probability and sum-pools (splats) into top-down cells: $c_{\\text{BEV}}(x, y) = \\sum_{u, d} \\alpha(d \\mid u)\\,f(u)\\,\\mathbb{I}[\\pi^{-1}(u, d) \\in (x, y)]$, where $\\pi^{-1}$ unprojects pixel $(u, d)$ into ego coordinates.\n\nOn the left $12 \\times 12$ BEV grid around the green ego vehicle triangle at bottom center, red outlines mark true obstacles while blue shading shows camera predictions. With wide depth uncertainty right now, blue predictions smear radially behind foreground boxes and **Camera-Only IoU** sits at `15.0%` on the right bar chart. Next, we inspect why passive depth spread creates this radial smear.",
      callout: "Lift-Splat-Shoot maps perspective pixels into BEV via $c_{\\text{BEV}}(x, y) = \\sum_{u,d} \\alpha(d \\mid u) f(u) \\mathbb{I}[\\pi^{-1}(u,d) \\in (x,y)]$.",
      manimVideo: {
        src: "manim/labV3_lss_frustum_bev_splat.mp4",
        caption: "Lift-Splat-Shoot projects 2D image features outward along 3D frustum rays weighted by depth probabilities α(d | u) before sum-pooling vertically onto the ground BEV grid."
      },
      presetPatch: { view: "bev", depthSigma: 2.8, lidarFusionWeight: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Depth Uncertainty",
      title: "Monocular Smear Along Camera Frustum Rays",
      body: "Slide 1 lifted camera pixels along rays into Bird's-Eye View, yet a passive camera never times photon flight directly. Instead, its depth head spreads a Gaussian belief along each ray centered at first surface distance $d_u^*$ with spread **Depth Sigma** $\\sigma_d$: $\\alpha(d \\mid u) \\propto \\exp(-(d - d_u^*)^2 / (2\\sigma_d^2))$.\n\nQuick gut check: when $\\sigma_d$ is tiny, probability spikes cleanly on the true bumper at $d_u^*$; when $\\sigma_d$ is wide, probability leaks into empty distance bins ahead of and behind each car, painting long radial blue streaks onto empty asphalt. That radial smear is a **monocular depth-uncertainty artifact**, not a real stretched obstacle.\n\nOn the left grid right now ($\\sigma_d = 1.8$, `10%` LiDAR weight), sharpening camera-only $\\sigma_d$ from `2.6` down to `0.6` lifts blue **Camera-Only IoU** from `15.0%` to `26.1%` by trimming false-positive tails. Even blending in `10%` active laser free-space clearing already lifts green **Fused IoU** to `37.5%` on the right bars. Next, we see how full 360-degree LiDAR anchors metric range and exposes camera blind spots.",
      callout: "Wide monocular depth spread $\\sigma_d$ leaks feature mass radially along frustum rays into empty behind-object cells.",
      presetPatch: { view: "bev", depthSigma: 1.8, lidarFusionWeight: 0.1 }
    },
    {
      id: "intro-3",
      kicker: "Sensor Fusion",
      title: "LiDAR Range Scans Anchor Occluded Geometry",
      body: "Slide 2 exposed two hard limits of a forward monocular camera: radial blur along visible rays and total blindness outside its viewing cone. **LiDAR (Light Detection and Ranging)** sweeps 360 degrees with active laser pulses, timing round-trip photon flight for exact metric range.\n\nOnce rigid `SE(3)` poses (3D translation plus `SO(3)` rotation from [Lab 4.1](#lab=se3-vio-drift) and [Lab 4.4](#lab=so3-quaternions-lie-algebra)) align camera and laser into shared ego coordinates, we blend their BEV grids via convex fusion: $O_{\\text{fused}} = (1 - w)\\,O_{\\text{cam}} + w\\,O_{\\text{lidar}}$. Quick gut check: $w = 0$ trusts the camera alone, $w = 1$ trusts LiDAR alone, and every unobstructed laser ray ahead of a hit scales down lingering camera smear by $(1 - w)$.\n\nOn the left grid at `85%` LiDAR weight, laser hits anchor obstacle cells tightly, reveal the off-FOV blind-spot obstacle, and carve away blue smear along observed empty rays, holding green **Fused IoU** at `37.5%` versus `26.1%` blue **Camera-Only IoU**. The engineering tradeoff is complementarity: LiDAR adds cost and fires sparse beams lacking RGB texture and text, which is why production cars fuse both. Next, we scale from flat 2D BEV maps into full 3D voxel volumes.",
      callout: "Convex BEV fusion $O_{\\text{fused}} = (1 - w)O_{\\text{cam}} + w O_{\\text{lidar}}$ anchors blind-spot hits and clears free-space smear.",
      presetPatch: { view: "bev", depthSigma: 0.8, lidarFusionWeight: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "3D Scaling",
      title: "The Cubic Cost of Dense 3D Voxels",
      body: "Slides 1 through 3 flattened the street onto a 2D BEV plane, yet bridges, overhangs, and robot arms demand full 3D geometry. Extending 2D pixels into cubic 3D **voxels** on an $N \\times N \\times N$ grid hits a brutal cubic wall. A dense $3 \\times 3 \\times 3$ convolution with $C_{\\text{in}} = 32$ input and $C_{\\text{out}} = 64$ output channels burns $\\text{MACs}_{\\text{dense}} = 27\\,N^3\\,C_{\\text{in}}\\,C_{\\text{out}}$ multiply-accumulate operations (**MACs**). Quick gut check: doubling grid resolution $N$ multiplies dense compute by `8x`, mostly multiplying zeros across empty sky!\n\nIn the **Sparse Convs** view right now at $N = 48$ (`110,592` total voxels) and `14.0%` surface occupancy (`15,483` active surface sites), the left log-scale bars show red **Dense MACs** burning `6,115.3M` ops versus `365.3M` green **Sparse MACs**, a `16.7x` speedup (`94.0%` savings on the right). Because outdoor 3D worlds are thin 2D shells of ground, walls, and cars inside empty air, dense grids waste over `95%` of compute. Next, we see how submanifold sparse convolutions keep deep 3D stacks sparse.",
      callout: "Dense 3D convolutions scale cubically as $27 N^3 C_{\\text{in}} C_{\\text{out}}$, spending almost all compute multiplying zeros in empty air.",
      presetPatch: { view: "sparse", gridSizeN: 48, surfaceOccupancyPct: 14.0 }
    },
    {
      id: "intro-5",
      kicker: "Submanifold Convs",
      title: "Keeping 3D Features Sparse on Active Surfaces",
      body: "Slide 4 exposed the cubic waste of dense 3D voxels. Try the naive sparse fix first: run a normal $3 \\times 3 \\times 3$ convolution only where the kernel touches at least one occupied voxel. That triggers a sneaky **dilation artifact**: every layer inflates thin surfaces outward by one voxel into empty air until the whole grid fills back up and sparsity vanishes!\n\n**Submanifold sparse 3D convolutions** stop dilation with one crisp rule: compute outputs strictly at already-active input coordinates ($S_{\\text{out}} = S_{\\text{in}}$), tracked in a spatial hash table. Compute drops to $\\text{MACs}_{\\text{sparse}} = |V_{\\text{active}}|\\,\\bar{k}_{\\text{nbr}}\\,C_{\\text{in}}\\,C_{\\text{out}}$, where $\\bar{k}_{\\text{nbr}} \\le 27$ is the mean active neighbor count. Quick gut check: when surfaces fill only `2%` of the box, sparse compute shrinks by over `100x`.\n\nAt $N = 64$ (`262,144` total voxels) and `2.0%` outdoor occupancy (`5,243` active sites) on screen, MACs plunge from `14,495.5M` red dense to `100.5M` green sparse (`144.2x` speedup, `99.3%` savings). The systems tradeoff is hash-lookup overhead and the need for occasional strided downsampling so disconnected surfaces can exchange messages across air gaps. Next, you will test LSS smearing, sensor fusion, and sparse scaling directly.",
      callout: "Enforcing $S_{\\text{out}} = S_{\\text{in}}$ stops empty-air dilation so 3D compute scales with surface sites $|V_{\\text{active}}|$ instead of $N^3$.",
      presetPatch: { view: "sparse", gridSizeN: 64, surfaceOccupancyPct: 2.0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Falsify FOV-Only Recovery Under Monocular Smear",
      body: "Slides 1 and 2 showed how Lift-Splat-Shoot unprojects camera pixels across discrete range bins onto the $12 \\times 12$ BEV grid around the green ego triangle. Right now with LiDAR off (`0%`), wide depth uncertainty ($\\sigma_d = 2.6$) smears blue predictions far behind the foreground obstacle, pinning blue **Camera-Only IoU** at `15.0%` on the right bar chart.\n\nAn engineer sees the low `15.0%` IoU and claims that simply widening the forward **Camera FOV** will erase those behind-object smears and push Camera-Only IoU above `25%` without changing depth uncertainty. Test that claim in the BEV Fusion view and find the monocular regime that collapses behind-object radial smears and lifts Camera-Only IoU above `25%`.",
      tryPrompt: "Falsify the FOV-only claim in the BEV Fusion view by finding a monocular regime that collapses behind-object radial smears and lifts Camera-Only IoU above `25%`.",
      presetPatch: { view: "bev", depthSigma: 2.6, lidarFusionWeight: 0.0 },
      visibleControls: ["view", "depthSigma", "camFovDeg"],
      focusHandles: ["sim-handle"],
      takeaway: "Sharpening monocular depth uncertainty $\\sigma_d$ pulls spilled LSS mass back onto true foreground surfaces, though off-FOV and occluded boxes remain unseen.",
      whyExplanation: "You just refuted the FOV-only claim and isolated the source of monocular BEV smear. Widening Camera FOV adds lateral viewing angles but never tightens the ray-wise Gaussian distribution $\\alpha(d \\mid u) \\propto \\exp(-(d - d_u^*)^2 / (2\\sigma_d^2))$, so behind-object smears persist. Shrinking $\\sigma_d \\le 0.6$ concentrates probability tightly around the true first-hit range $d_u^*$, clearing false-positive cells behind the foreground obstacle and raising Camera-Only IoU from `15.0%` to `26.1%`. Notice the physical ceiling that remains: objects occluded behind closer vehicles or outside the forward frustum receive zero camera rays.",
      goal: {
        prompt: "Falsify the FOV-only claim by collapsing behind-object radial smear so Camera-Only IoU climbs above `25%`.",
        hint: "In $\\alpha(d \\mid u) \\propto \\exp(-(d - d_u^*)^2 / (2\\sigma_d^2))$, which parameter controls how far lifted probability mass spills radially behind the true hit distance $d_u^*$?",
        check: (sim: LabV3Sim) => sim.view === "bev" && sim.depthSigma <= 0.6,
        progressText: (sim: LabV3Sim) => `Depth Sigma = ${sim.depthSigma.toFixed(1)}`
      },
      formalization: {
        label: "LSS Frustum Splat",
        formula: "c_{\\text{BEV}}(x, y) = \\sum_{u, d} \\alpha(d \\mid u) \\, f(u) \\, \\mathbb{I}[\\pi^{-1}(u, d) \\in (x, y)]",
        citations: ["philion2020lss"]
      },
      microCheck: {
        question: "Even after sharpening monocular Depth Sigma to $\\sigma_d = 0.2$ in Step 1, Camera-Only IoU hits a hard ceiling near `26.1%` instead of approaching `100%`. What physical limit causes that ceiling?",
        options: [
          "LSS sum-pooling rounds all depth probabilities below `0.5` down to zero.",
          "A single forward passive camera receives zero light rays from obstacles outside its field-of-view cone or occluded behind foreground cars, leaving persistent false negatives.",
          "Making $\\sigma_d$ very small causes Gaussian normalization to diverge on near-range bins.",
          "Camera-only BEV grids always divide IoU by `4` to reserve memory for LiDAR pillars."
        ],
        correctIndex: 1,
        hint: "In $\\text{IoU} = \\text{TP}/(\\text{TP} + \\text{FP} + \\text{FN})$, which term does tightening $\\sigma_d$ eliminate versus which term stays locked by single-view line-of-sight occlusion?",
        explanation: "Sharpening $\\sigma_d$ eliminates radial false positives (`FP`) along visible rays, but cannot create observations on obstacles hidden outside the forward FOV or shadowed behind closer cars (`FN`), capping single-camera IoU."
      }
    },
    {
      id: "step-2",
      title: "Test LiDAR Anchoring and Free-Space Clearing",
      body: "Step 1 showed that even a crisp monocular depth peak leaves blind spots outside the forward cone and residual smear when $\\sigma_d$ is moderate (`1.2`). At the starting `15%` LiDAR blend, green **Fused IoU** (`37.5%`) already beats blue **Camera-Only IoU** because laser hits begin revealing the off-FOV obstacle, yet blue camera smear still lingers on empty rays ahead of obstacles and blind-spot confidence stays weak.\n\nA perception engineer conjectures that keeping LiDAR weight small (`15%`) is already plenty because any nonzero blend uncovers the blind-spot box. Test that conjecture in the BEV Fusion view by finding a multi-sensor balance where 360-degree laser returns decisively anchor occupied surfaces (`> 0.70`) and drain lingering empty-ray camera smear.",
      tryPrompt: "Test the small-weight conjecture in the BEV Fusion view by establishing a LiDAR-anchored fusion regime where laser hits dominate obstacle surfaces and clear observed free space.",
      presetPatch: { view: "bev", depthSigma: 1.2, lidarFusionWeight: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Complementary Modalities",
          title: "Dense Semantics Meet Metric Range",
          body: "Step 1 proved that tightening passive monocular depth still leaves blind spots outside the forward frustum. Cameras excel at dense RGB semantics inside their field of view, whereas active 360-degree LiDAR measures exact time-of-flight range all around the ego vehicle and directly certifies empty free space along every unobstructed ray.\n\nConvex BEV fusion $O_{\\text{fused}} = (1 - w)\\,O_{\\text{cam}} + w\\,O_{\\text{lidar}}$ blends occupied returns while multiplying observed empty-ray cells ahead of hits by $(1 - w)$. In real vehicles, maintaining tight `SE(3)` extrinsic calibration is crucial so both grids register cleanly. Next, you will test how strongly the fusion balance $w$ controls blind-spot confidence and empty-ray smear removal.",
          callout: "Fusing camera and LiDAR in shared BEV space overcomes single-sensor blind spots and radial depth smear."
        }
      ],
      visibleControls: ["view", "lidarFusionWeight", "depthSigma"],
      focusHandles: ["sim-handle"],
      takeaway: "Strong LiDAR fusion weight anchors 360-degree obstacle surfaces while simultaneously carving away false camera smear along observed free-space rays.",
      whyExplanation: "You just shifted convex BEV fusion into a LiDAR-anchored regime and saw both mechanisms respond together. Raising $w \\ge 0.70$ pulls laser-hit obstacle cells (including the off-FOV blind spot where $O_{\\text{cam}} = 0$) from faint `0.14` confidence up above `0.67` to `0.96`, while multiplying observed empty-ray cells ahead of hits by $(1 - w) \\le 0.30$ drains lingering monocular smear. The engineering tradeoff in production is extrinsic drift: if vibration shifts camera-to-LiDAR alignment by even `0.5` degrees, trusting high $w$ without online recalibration misaligns semantic labels at long range.",
      goal: {
        prompt: "Establish a LiDAR-anchored BEV fusion regime where active laser hits dominate obstacle cells and drain empty-ray camera smear.",
        hint: "In $O_{\\text{fused}} = (1 - w)\\,O_{\\text{cam}} + w\\,O_{\\text{lidar}}$ (and $(1 - w)\\,O_{\\text{cam}}$ on empty laser rays), how does shifting $w$ change both off-FOV hit confidence and empty-ray smear?",
        check: (sim: LabV3Sim) => sim.view === "bev" && sim.lidarFusionWeight >= 0.7,
        progressText: (sim: LabV3Sim) => `LiDAR Wt = ${(sim.lidarFusionWeight * 100).toFixed(0)}%`
      },
      formalization: {
        label: "BEV Convex Sensor Fusion",
        formula: "O_{\\text{fused}} = (1 - w) \\, O_{\\text{cam}} + w \\, O_{\\text{lidar}}",
        citations: ["philion2020lss"]
      },
      microCheck: {
        question: "A laser pulse fires forward from the ego vehicle and returns from a parked van bumper `18 m` away. Why does this single laser return improve BEV occupancy accuracy on empty asphalt cells at `10 m` to `16 m`, not just at `18 m`?",
        options: [
          "The laser return paints RGB road markings onto empty asphalt cells.",
          "Because the beam traveled unimpeded through every cell before `18 m`, ray-casting certifies those traversed voxels as observed free space, suppressing false-positive camera smear there.",
          "The laser return automatically narrows the camera's monocular depth sigma $\\sigma_d$ inside the frustum.",
          "Convex fusion sets occupancy to `1.0` along every traversed ray cell to prevent blind spots."
        ],
        correctIndex: 1,
        hint: "If a solid obstacle had occupied the cell at `14 m`, could the laser pulse have reached the bumper at `18 m`?",
        explanation: "An unobstructed laser return at `18 m` proves physically that all voxels strictly along the ray before `18 m` are empty air, allowing BEV fusion to scale down spilled camera smear by $(1 - w)$ across those free-space cells."
      }
    },
    {
      id: "step-3",
      title: "Falsify Fixed-Occupancy Scaling in Sparse 3D Convs",
      body: "Steps 1 and 2 fused modalities on a 2D BEV plane. Now in the **Sparse Convs** view, the left log-scale bars compare red **Dense MACs** against green **Submanifold Sparse MACs** for a $3 \\times 3 \\times 3$ 3D convolution, while the right readouts track Total Voxels, Active Sites, and MAC Savings. At the starting baseline ($N = 48$, `12.0%` surface occupancy), dense compute burns `6,115.3M` MACs multiplying empty air (a dense-grid representation artifact) versus `303.3M` sparse (`20.2x` speedup).\n\nA systems engineer inspects that `20.2x` speedup and claims you can push speedup past `90x` (`> 98.5%` MAC savings) simply by raising Grid Size $N$ from `48` to `64` while keeping `Surface Occ %` fixed at `12.0%`. Test that claim on screen and find the regime that genuinely surpasses `90x` speedup and `98.5%` MAC savings.",
      tryPrompt: "Falsify the fixed-occupancy scaling claim in the Sparse Convs view by reaching a sparse 3D regime exceeding `90x` speedup (`> 98.5%` MAC savings).",
      presetPatch: { view: "sparse", gridSizeN: 48, surfaceOccupancyPct: 12.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Submanifold Rule",
          title: "Never Dilate into Empty Air",
          body: "Steps 1 and 2 worked on a flat 2D BEV grid, yet full 3D occupancy networks add height to form $N^3$ cubic voxels. Dense $3 \\times 3 \\times 3$ convolutions burn almost all FLOPs in empty sky, while regular sparse convolutions dilate active walls outward by one voxel every layer until empty air fills in.\n\n**Submanifold sparse convolutions** prevent dilation by evaluating outputs strictly at input-active sites ($S_{\\text{out}} = S_{\\text{in}}$) via a coordinate hash table, yielding speedup ratio $27 N^3 / (|V_{\\text{active}}|\\,\\bar{k}_{\\text{nbr}})$. Next, you will test what actually drives that speedup ratio past `90x`.",
          callout: "Evaluating strictly at input-active coordinates keeps 3D compute proportional to occupied surface area rather than empty air volume."
        }
      ],
      visibleControls: ["view", "gridSizeN", "surfaceOccupancyPct"],
      focusHandles: ["sim-handle"],
      takeaway: "At fixed occupancy fraction $\\rho$, $N^3$ cancels out of the MAC ratio; massive submanifold speedups come from real 3D surfaces occupying a tiny fraction of air volume.",
      whyExplanation: "You just refuted the fixed-occupancy scaling claim. Substituting $|V_{\\text{active}}| = \\rho N^3$ into $\\text{MACs}_{\\text{dense}} / \\text{MACs}_{\\text{sparse}} = 27 N^3 / (|V_{\\text{active}}|\\,\\bar{k}_{\\text{nbr}})$ cancels $N^3$ identically, leaving $27 / (\\rho \\,\\bar{k}_{\\text{nbr}})$ unchanged at `20.2x` when $N$ grows from `48` to `64` at fixed $\\rho = 12\\%$. Entering the real outdoor surface regime ($\\rho \\le 3.0\\%$) shrinks both the active-voxel ratio $\\rho$ and the mean active neighbor count $\\bar{k}_{\\text{nbr}}$ per $3 \\times 3 \\times 3$ window, propelling speedup past `94x` (`98.9%` savings). On real GPUs, irregular hash-table gather overhead trims wall-clock speedup slightly below the theoretical MAC ratio.",
      goal: {
        prompt: "Falsify the fixed-occupancy scaling claim and reach a sparse 3D regime exceeding `90x` speedup (`> 98.5%` MAC savings).",
        hint: "In $\\text{MACs}_{\\text{dense}} / \\text{MACs}_{\\text{sparse}} = 27 N^3 / (|V_{\\text{active}}|\\,\\bar{k}_{\\text{nbr}})$, if $|V_{\\text{active}}| = \\rho N^3$ for a fixed occupancy fraction $\\rho$, what cancels out of the ratio when you change $N$?",
        check: (sim: LabV3Sim) => sim.view === "sparse" && sim.surfaceOccupancyPct <= 3.0,
        progressText: (sim: LabV3Sim) => `Surface Occ = ${sim.surfaceOccupancyPct.toFixed(1)}%`
      },
      formalization: {
        label: "Sparse vs Dense 3D MAC Ratio",
        formula: "\\frac{\\text{MACs}_{\\text{dense}}}{\\text{MACs}_{\\text{sparse}}} = \\frac{27 \\, N^3}{|V_{\\text{active}}| \\, \\bar{k}_{\\text{nbr}}}",
        citations: ["graham2018submanifold"]
      },
      microCheck: {
        question: "A 3D perception backbone replaces submanifold sparse convolutions with *regular* (unrestricted) $3 \\times 3 \\times 3$ sparse convolutions across a 6-layer encoder on a thin `1`-voxel-thick car roof. Why does its speedup collapse by layer 6?",
        options: [
          "Coordinate hash tables automatically convert into dense 2D BEV images after five layers.",
          "Each regular $3 \\times 3 \\times 3$ layer activates every empty neighbor touching an occupied voxel, dilating the thin 1-voxel shell into a thick dense block that erases sparsity.",
          "Regular sparse convolutions drop half the active surface voxels on each layer, collapsing accuracy to zero.",
          "Regular sparse convolutions double the number of channels $C_{\\text{out}}$ in every empty voxel."
        ],
        correctIndex: 1,
        hint: "After $L$ layers of an unrestricted $3 \\times 3 \\times 3$ kernel, how many voxels thick does a `1`-voxel-thick wall become?",
        explanation: "Without the submanifold rule ($S_{\\text{out}} = S_{\\text{in}}$), each $3 \\times 3 \\times 3$ layer expands active support by `1` voxel in all directions (submanifold dilation), thickening a 1-voxel surface to `2L + 1 = 13` voxels after `6` layers and filling empty air."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Lift-Splat-Shoot vs Flat-Ground Homography",
      question: "Why does Lift-Splat-Shoot predict a probability distribution $\\alpha(d \\mid u)$ across $D$ candidate depths along each pixel ray rather than warping the camera image onto the BEV ground plane with a single 2D homography?",
      options: [
        "A 2D homography cannot project pixels inside a `70`-degree field of view.",
        "A single ground-plane homography assumes every pixel lies at height $z = 0$, distorting tall cars, pedestrians, and overhangs into stretched ground smears; LSS unprojects each pixel across 3D depths weighted by $\\alpha(d \\mid u)$.",
        "LSS removes camera intrinsics and extrinsics entirely so calibration is never required.",
        "A homography requires dense 3D LiDAR scans at inference time to map pixels."
      ],
      correctIndex: 1,
      hint: "Where does a ground-plane homography place the roof of a `2 m`-tall truck compared to its tires?",
      explanation: "Flat-ground homographies project elevated objects (truck roofs, signs, pedestrians) onto distant pavement behind them. LSS distributes each pixel's feature across candidate 3D depths along its ray via $\\alpha(d \\mid u)$ and splats them into true vertical BEV pillars."
    },
    {
      id: "q2",
      title: "Real Physical Surface Scaling vs Dense 3D Grids",
      question: "An autonomous driving team doubles voxel resolution along every axis from $N = 32$ to $N = 64$ on the same outdoor street scene. Roughly how do dense 3D voxel count ($O(N^3)$) and physical 2D surface voxel count ($O(N^2)$) each scale, and what happens to occupancy fraction $\\rho = |V_{\\text{surface}}|/N^3$?",
      options: [
        "Dense voxels grow $8\\times$ while surface voxels grow $4\\times$, cutting surface occupancy fraction $\\rho$ in half and making submanifold sparsity *even more* advantageous at higher resolution.",
        "Both dense voxels and surface voxels grow $8\\times$, keeping occupancy fraction $\\rho$ strictly constant.",
        "Dense voxels grow $4\\times$ while surface voxels grow $2\\times$, doubling occupancy fraction $\\rho$.",
        "Dense voxels grow $8\\times$ while surface voxels stay constant regardless of voxel resolution."
      ],
      correctIndex: 0,
      hint: "How does the 3D volume ratio $(2N)^3 / N^3$ compare against the 2D surface-shell ratio $(2N)^2 / N^2$ when grid resolution doubles?",
      explanation: "Doubling resolution multiplies 3D volume by $2^3 = 8\\times$ while subdividing thin 2D physical surfaces by only $2^2 = 4\\times$. Thus $|V_{\\text{surface}}|/N^3 = O(1/N)$ drops by half, increasing the submanifold sparse speedup as grids get finer."
    },
    {
      id: "q3",
      title: "Submanifold Receptive-Field Disconnection",
      question: "A pure stack of twenty stride-1 submanifold sparse $3 \\times 3 \\times 3$ layers processes a street scene where a cyclist stands `1` empty voxel away from a parked truck. Can information flow between the cyclist's voxels and the truck's voxels in that pure submanifold stack?",
      options: [
        "Yes, because $20$ layers of $3 \\times 3 \\times 3$ kernels give a `41`-voxel receptive field that jumps easily over a 1-voxel gap.",
        "Yes, because the coordinate hash table links every active voxel globally like ViT self-attention.",
        "No: because $S_{\\text{out}} = S_{\\text{in}}$ never activates the empty gap voxel, disconnected components stay isolated until a strided regular sparse downsampling layer merges them at coarser resolution.",
        "No: submanifold convolutions can only connect voxels along the vertical $z$-axis."
      ],
      correctIndex: 2,
      hint: "If an empty air voxel separating two surfaces never enters $S_{\\text{out}}$, can any $3 \\times 3 \\times 3$ kernel centered on the cyclist reach the truck `2` voxels away?",
      explanation: "With a 1-voxel empty gap between them, the cyclist and truck are `2` voxels apart (outside a $3 \\times 3 \\times 3$ radius of `1`), and submanifold layers never activate the gap voxel. Strided downsampling layers are required to bridge empty air gaps."
    },
    {
      id: "q4",
      title: "Extrinsic Calibration Error at Range",
      question: "On a roof-mounted camera-LiDAR rig, vibration shifts camera-to-LiDAR yaw calibration by $\\Delta\\theta = 0.01\\text{ rad}$ (`~0.57` deg). Approximately how far sideways do projected LiDAR hits misalign from camera features on a pedestrian `50 m` away?",
      options: [
        "About `0.01 m` (`1 cm`), because rigid `SE(3)` rotation errors do not scale with distance.",
        "About `0.05 m` (`5 cm`), because misalignment scales as $\\sqrt{Z}\\,\\Delta\\theta$.",
        "About `5.0 m`, because misalignment scales quadratically as $Z^2 \\Delta\\theta$.",
        "About `0.50 m` (`50 cm`), because small-angle lateral offset scales linearly with range as $\\Delta y \\approx Z\\,\\Delta\\theta$."
      ],
      correctIndex: 3,
      hint: "What is the small-angle arc-length displacement $\\Delta y \\approx Z\\,\\Delta\\theta$ at $Z = 50\\text{ m}$ and $\\Delta\\theta = 0.01\\text{ rad}$?",
      explanation: "An angular extrinsic error $\\Delta\\theta$ sweeps out lateral displacement $\\Delta y \\approx Z\\,\\Delta\\theta = 50 \\times 0.01 = 0.50\\text{ m}$ at `50 m` range, enough to miss a pedestrian completely when fusing modalities."
    },
    {
      id: "q5",
      title: "Why Sparse Speedup Grows Super-Linearly as Occupancy Drops",
      question: "On a fixed $64^3$ voxel grid, lowering surface occupancy from `14%` to `2%` cuts active voxels by `7x`, yet the submanifold MAC speedup jumps by more than `8x` (from `16.7x` to `144.2x`). What second factor compounds the speedup?",
      options: [
        "Dense MACs increase as occupancy drops because empty voxels require zero-padding checks.",
        "Dropping occupancy shrinks not only active site count $|V_{\\text{active}}|$ but also the mean active neighbor count $\\bar{k}_{\\text{nbr}}$ inside each $3 \\times 3 \\times 3$ kernel window, shrinking both factors in the denominator.",
        "Coordinate hash tables eliminate channel dimensions $C_{\\text{in}}$ and $C_{\\text{out}}$ below `5%` occupancy.",
        "Submanifold layers automatically switch to `1x1x1` kernels whenever occupancy falls below `3%`."
      ],
      correctIndex: 1,
      hint: "In $\\text{MACs}_{\\text{dense}} / \\text{MACs}_{\\text{sparse}} = 27 N^3 / (|V_{\\text{active}}|\\,\\bar{k}_{\\text{nbr}})$, what happens to both $|V_{\\text{active}}|$ and $\\bar{k}_{\\text{nbr}}$ as surface occupancy drops?",
      explanation: "Sparse MACs equal $|V_{\\text{active}}| \\cdot \\bar{k}_{\\text{nbr}} \\cdot C_{\\text{in}} C_{\\text{out}}$. As surfaces thin out, fewer sites are active AND each active site has fewer occupied neighbors within its $3 \\times 3 \\times 3$ window, multiplying the MAC reduction."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Lift-Splat-Shoot Frustum Unprojection and Differentiable Pillar Pooling",
      category: "architecture",
      markdown: "Philion and Fidler (2020) lift each 2D camera feature $f(u) \\in \\mathbb{R}^C$ across $D$ discrete depth bins via the rank-1 outer product $\\alpha(d \\mid u)\\,f(u)$ weighted by a softmax depth head. Known intrinsics $K$ and extrinsics $(R, t)$ map every $(u, d)$ frustum sample into 3D ego space, where cumulative-sum pillar pooling (splatting) sums all rays landing in each BEV cell in $O(HWD)$ time without sorting bottlenecks. Because splatting is fully differentiable, end-to-end 3D detection and map losses backpropagate directly into the depth distribution $\\alpha(d \\mid u)$.",
      formula: "c_{\\text{BEV}}(x, y) = \\sum_{u, d} \\alpha(d \\mid u) \\, f(u) \\, \\mathbb{I}\\!\\left[\\pi^{-1}(u, d; K, R, t) \\in \\text{cell}(x, y)\\right]",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Depth Entropy, Wedge-Shaped Radial Smear, and BEVDepth Supervision",
      category: "theory",
      markdown: "When a monocular LSS depth head predicts a broad Gaussian distribution $\\alpha(d \\mid u) \\propto \\exp(-(d - d_u^*)^2 / (2\\sigma_d^2))$, feature energy spreads across $\\pm 2\\sigma_d$ along diverging perspective rays, creating wedge-shaped false-positive occupancy behind foreground vehicles that inflates the IoU union denominator. Weak indirect BEV supervision alone struggles to collapse $\\sigma_d$ at long range; BEVDepth resolves this by projecting sparse LiDAR points into image space as explicit depth cross-entropy targets during training (while remaining camera-only at inference).",
      formula: "\\alpha(d \\mid u) = \\frac{\\exp\\!\\left(-(d - d_u^*)^2 / (2\\sigma_d^2)\\right)}{\\sum_{d'} \\exp\\!\\left(-(d' - d_u^*)^2 / (2\\sigma_d^2)\\right)}",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Extrinsic SE(3) Alignment, Motion Compensation, and Log-Odds Ray Carving",
      category: "systems",
      markdown: "Fusing camera BEV features with spinning 360-degree LiDAR requires accurate rigid transforms $T_{\\text{ego} \\leftarrow \\text{lidar}}, T_{\\text{ego} \\leftarrow \\text{cam}} \\in SE(3)$ plus ego-motion deskewing across the `100 ms` LiDAR sweep so moving vehicles do not double-image. Beyond marking occupied endpoints, volumetric ray-casting updates log-odds occupancy along traversed empty voxels (echoing TSDF fusion in Curless and Levoy, 1996), actively clearing radial camera smear ahead of hits while uncovering off-frustum blind spots.",
      formula: "p_{\\text{ego}} = R_{\\text{sensor}} \\, p_{\\text{sensor}} + t_{\\text{sensor}}, \\qquad O_{\\text{fused}} = (1 - w)\\,O_{\\text{cam}} + w\\,O_{\\text{lidar}}",
      citations: ["philion2020lss", "sola2017", "curless1996tsdf"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Cubic Dense Voxel Compute, Fractal Surface Scaling, and Memory Roofline",
      category: "systems",
      markdown: "A dense $3 \\times 3 \\times 3$ 3D convolution on an $N^3$ grid burns $27 N^3 C_{\\text{in}} C_{\\text{out}}$ MACs and $O(N^3 C)$ activation VRAM. Quadrupling resolution from $N = 32$ to $N = 128$ multiplies both compute and memory by $64\\times$, rapidly saturating GPU memory bandwidth ceilings (Williams et al., 2009). Because physical outdoor surfaces are 2D manifolds embedded in 3D space, active site count scales as $O(N^2)$ so occupancy fraction decays as $O(1/N)$, making dense 3D tensors asymptotically wasteful as spatial precision increases.",
      formula: "\\text{MACs}_{\\text{dense}} = 27 \\, N^3 \\, C_{\\text{in}} \\, C_{\\text{out}}, \\qquad \\frac{|V_{\\text{surface}}|}{N^3} = O\\!\\left(N^{-1}\\right)",
      citations: ["graham2018submanifold", "williams2009roofline"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Submanifold Sparse Convolutions, Spatial Hashing, and Rulebook Reuse",
      category: "architecture",
      markdown: "Graham, Engelcke, and van der Maaten (2018) preserve exact sparsity across deep 3D networks by fixing $S_{\\text{out}} = S_{\\text{in}}$. Engines such as `spconv` and MinkowskiEngine map active 3D integer coordinates $(x, y, z)$ to dense row indices via GPU hash tables and build a 27-offset rulebook listing active $(q, p)$ pairs for each filter tap. Reusing that single rulebook across all residual blocks at a given spatial scale amortizes hash lookups, keeping compute proportional to $|V_{\\text{active}}|\\,\\bar{k}_{\\text{nbr}}$ rather than $27 N^3$.",
      formula: "y_p = \\sum_{q \\in \\mathcal{N}(p) \\cap S_{\\text{in}}} W_{q - p} \\, x_q, \\qquad \\forall p \\in S_{\\text{in}}",
      citations: ["graham2018submanifold"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Decomposing BEV IoU into Depth-Smear False Positives vs Occlusion Misses",
      category: "theory",
      markdown: "Thresholding a predicted BEV occupancy map into binary cells yields $\\text{IoU} = \\text{TP}/(\\text{TP} + \\text{FP}(\\sigma_d) + \\text{FN}_{\\text{occl}})$. Wide monocular depth uncertainty $\\sigma_d$ adds false positives strictly along visible rays behind foreground targets without changing true positives, depressing IoU. Tightening $\\sigma_d$ drives $\\text{FP}(\\sigma_d) \\to 0$, exposing the irreducible visibility floor set by $\\text{FN}_{\\text{occl}}$ from off-FOV and occluded targets, which only multi-camera rings, temporal motion, or 360-degree LiDAR can eliminate.",
      formula: "\\text{IoU} = \\frac{|\\hat{O} \\cap O^*|}{|\\hat{O} \\cup O^*|} = \\frac{\\text{TP}}{\\text{TP} + \\text{FP}(\\sigma_d) + \\text{FN}_{\\text{occl}}}",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Early Point-Painting, Middle BEV Fusion, and Late Fusion Tradeoffs",
      category: "architecture",
      markdown: "Multi-sensor 3D stacks face three fusion topologies: early point-painting projects camera semantic features onto sparse LiDAR returns (losing dense image detail where beams miss small objects), late fusion merges independent 3D boxes (failing when neither sensor alone clears confidence thresholds), and middle BEV fusion (BEVFusion) unprojects both modalities into one shared metric BEV tensor. Middle fusion preserves dense camera semantics alongside metric LiDAR geometry and degrades gracefully when fog, glare, or dropout impairs one sensor.",
      formula: "F_{\\text{BEV}} = \\Phi_{\\text{fuse}}\\!\\left(F_{\\text{cam}}^{\\text{LSS}},\\, F_{\\text{lidar}}^{\\text{sparse}}\\right)",
      citations: ["philion2020lss", "barfoot2017"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Ray-Space Free-Space Carving vs Thermal and Mechanical Extrinsic Drift",
      category: "systems",
      markdown: "Attenuating traversed empty-ray voxels by $(1 - w)$ cleans camera radial smear immediately while anchoring occupied hits to `0.96` confidence. In deployed vehicles, however, roof-rack vibration or thermal expansion can shift camera-to-LiDAR extrinsics by `0.5` degrees (`0.0087 rad`), displacing projected edges by $\\Delta y \\approx Z\\Delta\\theta \\approx 0.44\\text{ m}$ at `50 m` range. Production stacks therefore run continuous online extrinsic self-calibration or cross-attention deformable BEV queries that tolerate small geometric misalignments.",
      formula: "\\Delta y_{\\text{misalign}} \\approx Z \\, \\Delta\\theta \\approx 50\\text{ m} \\times 0.0087\\text{ rad} \\approx 0.44\\text{ m}",
      citations: ["barfoot2017", "philion2020lss"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Topological Disconnection in Submanifold Stacks and Strided Bridging",
      category: "architecture",
      markdown: "Because stride-1 submanifold layers strictly preserve $S_{\\text{out}} = S_{\\text{in}}$, their receptive field propagates solely along connected components of the active voxel graph; two surfaces separated by even a `1`-voxel empty gap never communicate through any number of submanifold blocks. Production sparse encoders (SpConv, MinkowskiNet) therefore alternate submanifold residual blocks with occasional stride-2 regular sparse downsampling convolutions, coarsening coordinates via $\\lfloor p/2 \\rfloor$ so nearby objects merge across air gaps and exchange global context.",
      formula: "S_{\\text{down}} = \\left\\{ \\lfloor p / 2 \\rfloor : p \\in S_{\\text{in}} \\right\\}",
      citations: ["graham2018submanifold"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Theoretical MAC Ratios vs GPU Wall-Clock Speedup Under Implicit GEMM",
      category: "systems",
      markdown: "Substituting $|V_{\\text{active}}| = \\rho N^3$ shows the theoretical MAC ratio $27 / (\\rho \\,\\bar{k}_{\\text{nbr}})$ exceeds `100x` at `2%` occupancy while remaining invariant to $N$ at fixed $\\rho$. On real GPUs, measured wall-clock speedup trails the raw MAC ratio because gathering scattered active rows for each offset is memory-bandwidth bound on the roofline (Williams et al., 2009). Modern sparse kernels (`spconv` v2, TorchSparse) fuse implicit GEMM with bitmask rulebooks and sorted coordinate grouping to keep Tensor Cores utilized while cutting activation VRAM by `10x` to `50x`.",
      formula: "\\text{MACs}_{\\text{sparse}} = |V_{\\text{active}}| \\, \\bar{k}_{\\text{nbr}} \\, C_{\\text{in}} \\, C_{\\text{out}}, \\qquad \\bar{k}_{\\text{nbr}} \\le 27",
      citations: ["graham2018submanifold", "williams2009roofline"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftInner = getPanelInnerRect(panels.left);
    const track = getV3TrackBounds(leftInner);
    const t =
      state.sim.view === "bev"
        ? clamp((state.sim.depthSigma - 0.2) / (4.0 - 0.2), 0, 1)
        : clamp((state.sim.surfaceOccupancyPct - 0.5) / (25.0 - 0.5), 0, 1);
    return [
      {
        id: "sim-handle",
        x: track.trackX + t * track.trackW,
        y: track.handleY,
        radius: 9,
        label: state.sim.view === "bev" ? "drag sigma" : "drag occ %"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV3Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftInner = getPanelInnerRect(panels.left);
    const track = getV3TrackBounds(leftInner);
    const t = clamp((pointer.x - track.trackX) / Math.max(1, track.trackW), 0, 1);
    if (sim.view === "bev") {
      const nextSigma = Math.round(clamp(0.2 + t * 3.8, 0.2, 4.0) * 10) / 10;
      sim.depthSigma = nextSigma;
      pointer.setParam?.("depthSigma", nextSigma);
    } else {
      const nextOcc = Math.round(clamp(0.5 + t * 24.5, 0.5, 25.0) * 2) / 2;
      sim.surfaceOccupancyPct = nextOcc;
      pointer.setParam?.("surfaceOccupancyPct", nextOcc);
    }
    sim.lastParamsKey = buildParamsKey(sim);
  },

  getHud: (sim: LabV3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeSparseVoxelBevOccupancy({
      gridSizeN: sim.gridSizeN,
      surfaceOccupancyPct: sim.surfaceOccupancyPct,
      depthSigma: sim.depthSigma,
      lidarFusionWeight: sim.lidarFusionWeight,
      camFovDeg: sim.camFovDeg
    });
    if (sim.view === "bev") {
      return [
        { label: "Cam IoU", value: `${(res.camOnlyIou * 100).toFixed(0)}%`, tone: "blue" },
        { label: "Fused IoU", value: `${(res.fusedIou * 100).toFixed(0)}%`, tone: "green" },
        { label: "LiDAR Wt", value: `${(sim.lidarFusionWeight * 100).toFixed(0)}%`, tone: "purple" },
        { label: "Sigma", value: sim.depthSigma.toFixed(1), tone: "orange" }
      ];
    }
    return [
      { label: "Active Vox", value: res.activeVoxels.toLocaleString(), tone: "blue" },
      { label: "Dense MACs", value: `${res.denseMacsM.toFixed(0)}M`, tone: "red" },
      { label: "Sparse MACs", value: `${res.sparseMacsM.toFixed(0)}M`, tone: "green" },
      { label: "Speedup", value: `${res.speedupRatio.toFixed(1)}x`, tone: "purple" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabV3Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeSparseVoxelBevOccupancy({
      gridSizeN: sim.gridSizeN,
      surfaceOccupancyPct: sim.surfaceOccupancyPct,
      depthSigma: sim.depthSigma,
      lidarFusionWeight: sim.lidarFusionWeight,
      camFovDeg: sim.camFovDeg
    });

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      sim.view === "bev" ? "BEV Occupancy Grid (12x12)" : "Dense vs Sparse 3D MACs",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      sim.view === "bev" ? "Camera vs Fused BEV IoU" : "Surface Voxel Sparsity",
      undefined,
      PALETTE.purple
    );

    const track = getV3TrackBounds(left);
    const isCompact = left.w < 260 || left.h < 185;
    const isRightCompact = right.w < 260 || right.h < 130;

    // Left panel content clipped strictly inside left inner rect
    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "bev") {
      const bevSize = 12;
      const gridAreaW = track.isSideTrack ? Math.max(40, track.sideX - left.x - 8) : Math.max(40, left.w - 12);
      const gridAreaH = track.isSideTrack ? Math.max(40, left.h - 4) : Math.max(40, left.h - 84);
      const cell = Math.max(4, Math.min(gridAreaW / bevSize, gridAreaH / bevSize));
      const gW = bevSize * cell;
      const startX = left.x + (gridAreaW - gW) * 0.5;
      const startY = track.isSideTrack
        ? left.y + (left.h - gW) * 0.5
        : left.y + Math.max(2, (gridAreaH - gW) * 0.5);

      for (let r = 0; r < bevSize; r++) {
        for (let c = 0; c < bevSize; c++) {
          const val = res.fusedBev[r][c];
          const gt = res.gtBev[r][c];
          ctx.fillStyle =
            val > 0.08
              ? `rgba(42, 120, 214, ${clamp(val > 0.4 ? val : val * 0.85, 0.10, 0.96)})`
              : gt === 1
                ? "rgba(227, 73, 72, 0.2)"
                : PALETTE.soft;
          ctx.fillRect(startX + c * cell, startY + r * cell, cell - 1, cell - 1);
          if (gt === 1) {
            ctx.strokeStyle = PALETTE.red;
            ctx.lineWidth = 1.2;
            ctx.strokeRect(startX + c * cell, startY + r * cell, cell - 1, cell - 1);
          }
        }
      }

      const egoX = startX + 5.5 * cell;
      const egoY = startY + 11.2 * cell;
      ctx.fillStyle = PALETTE.green;
      ctx.beginPath();
      ctx.moveTo(egoX, egoY - Math.min(5, cell * 0.55));
      ctx.lineTo(egoX - Math.min(4, cell * 0.45), egoY + Math.min(4, cell * 0.4));
      ctx.lineTo(egoX + Math.min(4, cell * 0.45), egoY + Math.min(4, cell * 0.4));
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      if (track.isSideTrack) {
        const sx = track.sideX + 6;
        if (left.h >= 76) ctx.fillText("Blue: Fused", sx, left.y + 11);
        if (left.h >= 90) ctx.fillText("Red: GT Box", sx, left.y + 23);
        if (left.h >= 106) ctx.fillText("Tri: Ego", sx, left.y + 35);
      } else {
        ctx.fillText("Blue=Fused | Red=GT | Tri=Ego", left.x + 6, left.y + left.h - 68);
      }
    } else {
      const lx = left.x + 6;
      const lw = track.isSideTrack ? Math.max(60, track.sideX - left.x - 14) : Math.max(80, left.w - 12);
      const barH = isCompact ? 11 : 16;
      let ly = left.y + (isCompact ? 12 : 18);
      const logMin = 0.5;
      const logMax = 4.3;
      const macsFrac = (m: number) =>
        m <= 1e-6 ? 0 : clamp((Math.log10(m) - logMin) / (logMax - logMin), 0, 1);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Dense ${sim.gridSizeN}^3: ${res.denseMacsM.toFixed(1)}M MACs`, lx, ly);
      ly += 4;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, barH);
      ctx.fillStyle = PALETTE.red;
      const denseW = res.denseMacsM <= 1e-6 ? 0 : Math.max(2, lw * macsFrac(res.denseMacsM));
      ctx.fillRect(lx, ly, denseW, barH);
      ly += isCompact ? 24 : 32;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Sparse: ${res.sparseMacsM.toFixed(1)}M MACs`, lx, ly);
      ly += 4;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, barH);
      ctx.fillStyle = PALETTE.green;
      const sparseW = res.sparseMacsM <= 1e-6 ? 0 : Math.max(2, lw * macsFrac(res.sparseMacsM));
      ctx.fillRect(lx, ly, sparseW, barH);

      const tickY = ly + barH + 10;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px ui-monospace, monospace";
      const logTicks = lw >= 110
        ? [
            { log: 1.0, label: "10M" },
            { log: 3.0, label: "1G" },
            { log: 4.0, label: "10G" }
          ]
        : [
            { log: 1.0, label: "10M" },
            { log: 4.0, label: "10G" }
          ];
      for (const tk of logTicks) {
        const tx = lx + clamp((tk.log - logMin) / (logMax - logMin), 0, 1) * lw;
        ctx.textAlign = "center";
        ctx.fillText(tk.label, clamp(tx, lx + 10, lx + lw - 10), tickY);
      }
      ctx.textAlign = "left";

      const speedY = track.isSideTrack
        ? Math.min(left.y + left.h - 4, Math.max(tickY + 13, ly + barH + 22))
        : Math.min(left.y + left.h - 68, Math.max(tickY + 13, ly + barH + 24));
      ctx.fillStyle = PALETTE.green;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Speedup: ${res.speedupRatio.toFixed(1)}x Faster`, lx, speedY);

      if (track.isSideTrack && left.h >= 76) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(`Occ: ${sim.surfaceOccupancyPct.toFixed(1)}%`, track.sideX + 6, left.y + 11);
      }
    }

    // Slider track inside left panel
    const handles = labV3LidarSparseConvBevOccupancy.getHandles
      ? labV3LidarSparseConvBevOccupancy.getHandles(safe, state)
      : [];
    const activeHandleX = handles[0]?.x ?? track.trackX + track.trackW * 0.5;
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(track.trackX, track.handleY);
    ctx.lineTo(track.trackX + track.trackW, track.handleY);
    ctx.stroke();

    ctx.strokeStyle = PALETTE.blue;
    ctx.beginPath();
    ctx.moveTo(track.trackX, track.handleY);
    ctx.lineTo(clamp(activeHandleX, track.trackX, track.trackX + track.trackW), track.handleY);
    ctx.stroke();
    ctx.restore();

    // Right panel content clipped strictly inside right inner rect
    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    const rx = right.x + 6;
    const rw = Math.max(60, right.w - 12);

    if (sim.view === "bev") {
      const barH = isRightCompact ? 10 : 14;
      let ry = right.y + (isRightCompact ? 11 : 18);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Camera-Only IoU: ${(res.camOnlyIou * 100).toFixed(1)}%`, rx, ry);
      ry += 4;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, rw * clamp(res.camOnlyIou, 0, 1), barH);
      ry += isRightCompact ? 26 : 36;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Fused LSS + LiDAR: ${(res.fusedIou * 100).toFixed(1)}%`, rx, ry);
      ry += 4;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, ry, rw * clamp(res.fusedIou, 0, 1), barH);
      ry += isRightCompact ? 24 : 32;

      if (ry + 10 <= right.y + right.h) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(
          `Cam ${((1 - sim.lidarFusionWeight) * 100).toFixed(0)}% | LiDAR ${(sim.lidarFusionWeight * 100).toFixed(0)}%`,
          rx,
          ry
        );
        if (ry + 23 <= right.y + right.h) {
          ctx.fillText(`FOV ${sim.camFovDeg} deg | sigma=${sim.depthSigma.toFixed(1)}`, rx, ry + 13);
        }
      }
    } else {
      let ry = right.y + (isRightCompact ? 12 : 18);
      const stepY = isRightCompact ? 17 : 22;
      const maxMacs = Math.max(res.denseMacsM, 1);
      const savings = 100 * (1 - res.sparseMacsM / maxMacs);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "9.5px sans-serif" : "10.5px sans-serif";
      ctx.fillText(`Total Voxels: ${res.totalVoxels.toLocaleString()}`, rx, ry);
      ry += stepY;
      ctx.fillText(`Active Sites: ${res.activeVoxels.toLocaleString()} (${sim.surfaceOccupancyPct.toFixed(1)}%)`, rx, ry);
      ry += stepY;
      ctx.fillStyle = PALETTE.purple;
      ctx.font = isRightCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`MAC Savings: ${savings.toFixed(1)}%`, rx, ry);
      ry += 6;
      const barH = isRightCompact ? 10 : 12;
      if (ry + barH <= right.y + right.h) {
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, barH);
        ctx.fillStyle = PALETTE.purple;
        ctx.fillRect(rx, ry, rw * clamp(savings / 100, 0, 1), barH);
      }
    }
    ctx.restore();

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: track.bounds
      });
    }
  },

  Inspector: LabV3Inspector
};
