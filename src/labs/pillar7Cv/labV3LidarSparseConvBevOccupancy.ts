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
      id: "intro-1",
      kicker: "BEV Unprojection",
      title: "Lifting Perspective Cameras into Bird-Eye-View",
      body: "Imagine trying to sketch a top-down map of a busy parking lot from a single eye-level dashboard photo. A flat 2D perspective camera ([Lab V.1](#lab=detr-set-prediction-dinov2-open-vocab)) collapses metric distance along every light ray, yet autonomous vehicles plan safe steering trajectories in top-down **Bird's-Eye View (BEV)**. The **camera frustum** is the 3D cone of viewing rays spreading outward from the lens within the camera's field of view (**Camera FOV**). **Lift-Splat-Shoot (LSS)** converts camera pixels into BEV space by lifting each pixel feature across discrete candidate depth bins along its ray, weighting each bin by predicted depth probability, and splatting (sum-pooling) those values into top-down grid cells.\n\nLook at this screen right now. On the left (or top), a $12 \\times 12$ top-down BEV grid surrounds the green ego vehicle triangle at bottom center. Red outlines mark ground-truth obstacle boxes, while blue shading shows predicted occupancy above the draggable sigma handle. Because depth uncertainty is wide right now, blue predictions smear radially and **Camera-Only IoU** sits at `15.0%` on the right (or bottom) bar chart. Next, we see why monocular depth uncertainty causes that smear.",
      callout: "Lift-Splat-Shoot turns perspective camera features into top-down BEV maps by weighting candidate depth bins along every pixel ray.",
      presetPatch: { view: "bev", depthSigma: 2.8, lidarFusionWeight: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Depth Uncertainty",
      title: "Monocular Smear Along Camera Frustum Rays",
      body: "Slide 1 lifted camera pixels along rays into Bird's-Eye View, yet a passive camera never measures light travel time directly. Instead, the network predicts a Gaussian depth belief centered at the first obstacle hit along each ray, with width controlled by **Depth Sigma** $\\sigma_d$. When $\\sigma_d$ is wide, probability mass leaks into empty range bins in front of and behind each foreground vehicle, painting long radial blue streaks across empty pavement. Notice that this radial smear is a **monocular depth-uncertainty artifact**, not a real stretched obstacle.\n\nLook at the left (or top) grid right now (Depth Sigma `1.8`, LiDAR Weight `0.10`). With cameras alone (`0%` LiDAR), a wide $\\sigma_d = 2.6$ traps Camera-Only IoU at `15.0%`, while sharpening $\\sigma_d$ down to `0.6` lifts Camera-Only IoU to `26.1%`. Even adding a small `10%` blend of active laser free-space clearing already lifts green **Fused IoU** to `37.5%` on the right (or bottom) bars. Next, we see how full 360-degree LiDAR anchors metric depth and covers camera blind spots.",
      callout: "Wide monocular depth uncertainty smears crisp obstacles radially across empty behind-object range bins.",
      presetPatch: { view: "bev", depthSigma: 1.8, lidarFusionWeight: 0.1 }
    },
    {
      id: "intro-3",
      kicker: "Sensor Fusion",
      title: "LiDAR Range Scans Anchor Occluded Geometry",
      body: "Slide 2 showed two limits of a forward monocular camera: uncertain depth along rays and complete blindness outside the forward camera cone. **LiDAR (Light Detection and Ranging)** sweeps 360 degrees with active laser pulses, measuring exact metric distance by timing each reflection's round-trip flight. Aligning laser scans and camera frames through rigid `SE(3)` poses (3D translation plus `SO(3)` rotation from [Lab 4.1](#lab=se3-vio-drift) and [Lab 4.4](#lab=so3-quaternions-lie-algebra)) lets both sensors vote inside the exact same BEV grid.\n\nLook at the left (or top) grid at `85%` LiDAR Weight right now. Active laser hits anchor obstacle cells sharply, expose the off-FOV blind-spot box outside the camera cone, and carve away blue camera smear along observed empty rays ahead of hits, holding green **Fused IoU** at `37.5%` versus `26.1%` blue **Camera-Only IoU**. The honest engineering tradeoff is complementarity: LiDAR adds hardware cost and fires sparse beams that lack dense RGB color and road-sign text, which is why cameras and LiDAR work best fused together. Next, we move from 2D BEV grids into full 3D voxel volumes.",
      callout: "360-degree laser range measurements erase camera radial smear and detect obstacles outside the camera field of view.",
      presetPatch: { view: "bev", depthSigma: 0.8, lidarFusionWeight: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "3D Scaling",
      title: "The Cubic Cost of Dense 3D Voxels",
      body: "Slides 1 through 3 flattened the street into a 2D Bird's-Eye View map, but bridges, overhangs, and cluttered robot arms require full 3D geometry. Extending 2D pixels into cubic 3D **voxels** on an $N \\times N \\times N$ grid introduces a brutal scaling wall: voxel count grows cubically as $O(N^3)$. A dense $3 \\times 3 \\times 3$ 3D convolution evaluates all `27` spatial filter taps times input and output channels (`32` and `64` here) at every single voxel, spending most **MACs** (multiply-accumulate operations) multiplying zeros inside empty air.\n\nLook at the **Sparse Convs** view on screen right now at Grid Size $N = 48$ (`110,592` total voxels) and `14.0%` surface occupancy (`15,483` active surface sites). On the left (or top) log-scale bars, red **Dense MACs** burn `6,115.3M` operations compared to `365.3M` green **Sparse MACs**, a `16.7x` speedup (`94.0%` savings on the right). Because real outdoor 3D scenes are thin shells of ground, walls, and cars surrounded by empty sky, dense cubic convolutions waste over `95%` of GPU compute. Next, we see how submanifold sparse convolutions keep 3D networks fast even across deep stacks.",
      callout: "Outdoor 3D scenes are overwhelmingly empty air, making dense cubic voxel convolutions prohibitively wasteful.",
      presetPatch: { view: "sparse", gridSizeN: 48, surfaceOccupancyPct: 14.0 }
    },
    {
      id: "intro-5",
      kicker: "Submanifold Convs",
      title: "Keeping 3D Features Sparse on Active Surfaces",
      body: "Slide 4 revealed how much compute dense 3D grids waste on empty air, yet naive sparse convolutions run into a subtle **dilation artifact**. A standard sparse $3 \\times 3 \\times 3$ convolution writes an output wherever its kernel touches even one occupied voxel, inflating thin object surfaces outward by one voxel every layer until empty space fills up and sparsity vanishes.\n\n**Submanifold sparse 3D convolutions** solve dilation with one strict rule: evaluate outputs exclusively at coordinates that are already active in the input, tracked inside a coordinate hash table. Look at the canvas at Grid Size $N = 64$ (`262,144` total voxels) and `2.0%` outdoor surface occupancy (`5,243` active sites): MACs plunge from `14,495.5M` red dense down to `100.5M` green sparse, unlocking a `144.2x` speedup and `99.3%` MAC savings. The honest systems tradeoff is that hash-table neighbor lookups add irregular memory overhead, and restricting outputs to active surfaces prevents information from jumping across empty air without occasional strided downsampling layers. Next, you will take the controls across both views.",
      callout: "Restricting sparse outputs strictly to input-active surface sites prevents empty-air dilation across deep 3D stacks.",
      presetPatch: { view: "sparse", gridSizeN: 64, surfaceOccupancyPct: 2.0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Tighten Lift-Splat-Shoot Depth Uncertainty",
      body: "Let us test monocular frustum smearing from Slides 1 and 2 directly on the $12 \\times 12$ top-down BEV grid. Around the green ego triangle at bottom center, red outlines mark ground-truth obstacles, including one box hiding outside the forward 70-degree camera cone and another behind the foreground vehicle. Currently, LiDAR fusion is switched off (`0%`) and wide depth uncertainty spreads blue Lift-Splat-Shoot predictions into long radial smears across empty behind-object bins, holding blue **Camera-Only IoU** at `15.0%` on the right (or bottom) bars.\n\nRemember that this smear is a passive depth-uncertainty artifact rather than elongated cars. Sharpen the camera's predicted depth distribution using the bottom handle or slider until the radial streak pulls back onto the true foreground surface and Camera-Only IoU climbs above `25%`.",
      tryPrompt: "Sharpen the monocular depth belief in the BEV Fusion view until radial smearing behind foreground obstacles collapses and Camera-Only IoU rises sharply.",
      presetPatch: { view: "bev", depthSigma: 2.6, lidarFusionWeight: 0.0 },
      visibleControls: ["view", "depthSigma", "camFovDeg"],
      focusHandles: ["sim-handle"],
      takeaway: "Sharpening monocular depth uncertainty pulls spilled Lift-Splat-Shoot mass back onto true obstacle cells.",
      whyExplanation: "You just saw why accurate depth prediction dominates camera-only BEV perception. Lift-Splat-Shoot weights every bin along a ray by a Gaussian centered at the first surface hit. Narrowing $\\sigma_d$ strips false-positive occupancy out of empty cells behind foreground obstacles, shrinking the IoU union denominator and raising Camera-Only IoU from `15.0%` to `26.1%`, though targets outside the forward camera cone still remain invisible.",
      goal: {
        prompt: "Enter a sharp monocular depth regime in BEV Fusion view that eliminates behind-object radial smear and lifts Camera-Only IoU above `25%`.",
        hint: "Drag the sigma handle leftward or lower Depth Sigma until the blue radial tail behind the front obstacle contracts tightly onto the red box.",
        check: (sim: LabV3Sim) => sim.view === "bev" && sim.depthSigma <= 0.6,
        progressText: (sim: LabV3Sim) => `Depth Sigma = ${sim.depthSigma.toFixed(1)}`
      },
      formalization: {
        label: "LSS Frustum Splat",
        formula: "c_{\\text{BEV}}(x, y) = \\sum_{u, d} \\alpha(d \\mid u) \\, f(u) \\, \\mathbb{I}[\\pi^{-1}(u, d) \\in (x, y)]",
        citations: ["philion2020lss"]
      },
      microCheck: {
        question: "Why did Camera-Only IoU stop at `26.1%` in Step 1 even after you sharpened monocular Depth Sigma dramatically?",
        options: [
          "Submanifold sparse convolutions deleted every voxel inside the camera cone.",
          "Obstacles outside the forward camera field of view or occluded behind foreground cars receive zero camera rays, capping camera-only recall.",
          "Narrowing Depth Sigma turns off all RGB pixel features inside the frustum.",
          "Tightening Depth Sigma automatically shrinks the ego vehicle's BEV grid resolution."
        ],
        correctIndex: 1,
        hint: "Look at the red ground-truth obstacle boxes on the BEV grid that stay faint pink even with tight sigma.",
        explanation: "A single forward camera can only observe surfaces inside its FOV cone that are not hidden behind closer objects. Sharpening depth fixes radial smear along visible rays, but cannot reveal off-FOV or occluded boxes."
      }
    },
    {
      id: "step-2",
      title: "Fuse 360-Degree LiDAR with Camera BEV",
      body: "Step 1 showed that even a crisp monocular depth peak leaves blind-spot obstacles outside the forward camera cone completely unseen. Now bring active 360-degree laser range scans into the same BEV grid. At the starting modest fusion setting, green **Fused IoU** (`37.5%`) already beats blue **Camera-Only IoU** on the right (or bottom) bars because laser rays start uncovering the blind-spot box, yet faint blue camera smear still lingers across empty rays.\n\nShift the fusion balance strongly toward active LiDAR evidence. Watch laser-hit surface cells brighten decisively toward `0.96` occupancy while observed empty-ray cells ahead of hits drain their residual camera smear, producing a clean map for downstream planning.",
      tryPrompt: "Shift the BEV Fusion balance strongly toward 360-degree LiDAR so active range hits brighten obstacle surfaces and drain lingering empty-ray camera smear.",
      presetPatch: { view: "bev", depthSigma: 1.2, lidarFusionWeight: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Complementary Modalities",
          title: "Dense Semantics Meet Metric Range",
          body: "Step 1 proved that sharpening passive monocular depth still leaves blind spots outside the camera cone. Cameras excel at dense texture, color, and semantic classification inside their field of view, whereas active 360-degree LiDAR fires time-of-flight laser pulses that measure exact metric range all around the vehicle and certify empty free space along every unobstructed ray.\n\nBlending both BEV grids via convex fusion $O_{\\text{fused}} = (1 - w)\\,O_{\\text{cam}} + w\\,O_{\\text{lidar}}$ combines their strengths: LiDAR anchors metric obstacle geometry and clears camera smear, while cameras supply rich semantics. In production vehicles, tight extrinsic calibration between camera and LiDAR frames is critical so both grids register cleanly.",
          callout: "Fusing camera and LiDAR in shared BEV space overcomes single-sensor blind spots and radial depth smear."
        }
      ],
      visibleControls: ["view", "lidarFusionWeight", "depthSigma"],
      focusHandles: ["sim-handle"],
      takeaway: "Multi-sensor BEV fusion pairs camera semantics with 360-degree LiDAR range hits to clear smear and cover blind spots.",
      whyExplanation: "You just shifted convex BEV fusion into a LiDAR-anchored regime. Increasing fusion weight $w$ pulls every cell struck by a 360-degree laser return toward `0.96` confidence while multiplying observed empty-ray cells ahead of hits by $1 - w$. That dual mechanism exposes off-frustum obstacles and drains residual camera smear simultaneously.",
      goal: {
        prompt: "Anchor the BEV occupancy grid with dominant LiDAR fusion so active range hits dominate obstacle cells and clear observed free space.",
        hint: "Raise the LiDAR Weight control well into the upper half of its slider and watch both off-FOV obstacle contrast and empty-ray clearing sharpen.",
        check: (sim: LabV3Sim) => sim.view === "bev" && sim.lidarFusionWeight >= 0.7,
        progressText: (sim: LabV3Sim) => `LiDAR Wt = ${(sim.lidarFusionWeight * 100).toFixed(0)}%`
      },
      formalization: {
        label: "BEV Convex Sensor Fusion",
        formula: "O_{\\text{fused}} = (1 - w) \\, O_{\\text{cam}} + w \\, O_{\\text{lidar}}",
        citations: ["philion2020lss"]
      },
      microCheck: {
        question: "Why does LiDAR improve BEV occupancy accuracy on empty road cells in front of a parked car, not just on the car's occupied bumper cells?",
        options: [
          "Laser beams paint RGB textures onto empty asphalt.",
          "A laser pulse traveling unimpeded to the bumper directly observes free space along the ray ahead of the hit, suppressing spilled camera smear there.",
          "LiDAR automatically expands the camera's field of view to 360 degrees.",
          "LiDAR doubles the Gaussian depth sigma of every camera ray."
        ],
        correctIndex: 1,
        hint: "Think about what a laser ray tells you about the cells between the sensor and the first surface it strikes.",
        explanation: "Every voxel along a laser beam strictly before the return point is directly observed to be empty air, letting fusion scale down false-positive camera smear across those free-space cells."
      }
    },
    {
      id: "step-3",
      title: "Unlock Submanifold Sparse 3D Speedups",
      body: "Steps 1 and 2 fused sensors on a compact 2D BEV plane. Now switch into the **Sparse Convs** view to confront the cubic compute cost of full 3D voxel grids. On the left (or top), log-scale bars compare red **Dense MACs** against green **Submanifold Sparse MACs**; on the right (or bottom), readouts track Total Voxels, Active Sites, and MAC Savings. Right now at Grid Size $N = 48$ (`110,592` voxels) and `12.0%` surface occupancy, dense $3 \\times 3 \\times 3$ convolutions burn `6,115.3M` MACs multiplying empty air (a dense-grid representation artifact) versus `303.3M` sparse (`20.2x` speedup).\n\nReal outdoor LiDAR scans cover thin physical surfaces occupying only a tiny slice of the 3D bounding volume. Thin out the occupied surface fraction until you enter the sparse outdoor-surface regime where submanifold sparse 3D convolutions exceed a `90x` speedup and cut over `98%` of MACs.",
      tryPrompt: "In the Sparse Convs view, enter the thin outdoor-surface sparsity regime so submanifold sparse 3D convolutions exceed a 90x speedup over dense 3D convolutions.",
      presetPatch: { view: "sparse", gridSizeN: 48, surfaceOccupancyPct: 12.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Submanifold Rule",
          title: "Never Dilate into Empty Air",
          body: "Steps 1 and 2 operated on a flat 2D BEV grid, but full 3D perception stacks add height to form $N^3$ cubic voxels. Dense $3 \\times 3 \\times 3$ convolutions burn almost all FLOPs in empty sky. Even regular sparse convolutions fail across deep stacks because evaluating outputs wherever a kernel touches an active voxel dilates thin walls outward by one voxel every layer until the grid turns dense.\n\n**Submanifold sparse convolutions** prevent dilation by evaluating outputs strictly at input-active coordinates stored in a hash table. That single rule keeps 3D compute proportional to occupied surface area rather than empty air volume. Next, you will shrink occupancy into the outdoor LiDAR regime and watch the speedup soar.",
          callout: "Evaluating strictly at input-active coordinates keeps 3D computation linear in surface area instead of cubic volume."
        }
      ],
      visibleControls: ["view", "gridSizeN", "surfaceOccupancyPct"],
      focusHandles: ["sim-handle"],
      takeaway: "Submanifold sparse convolutions scale with occupied surface voxels rather than empty 3D air volume.",
      whyExplanation: "You just measured the compute gap between volumetric dense kernels and surface-pinned submanifold kernels. Dense MACs remain stuck at $27 N^3 C_{\\text{in}} C_{\\text{out}}$ no matter how empty the street is. Thinning surface occupancy reduces both the number of active sites $|V_{\\text{active}}|$ and the average active neighbor count $\\bar{k}_{\\text{nbr}}$ inside each $3 \\times 3 \\times 3$ window, driving the speedup past `94x`.",
      goal: {
        prompt: "Enter the sparse outdoor LiDAR surface regime in Sparse Convs view where MAC savings exceed `98.5%` and speedup tops `90x`.",
        hint: "Drag the occupancy handle leftward or lower Surface Occ % toward the sparse outdoor end of its range while watching Active Sites and Sparse MACs drop.",
        check: (sim: LabV3Sim) => sim.view === "sparse" && sim.surfaceOccupancyPct <= 3.0,
        progressText: (sim: LabV3Sim) => `Surface Occ = ${sim.surfaceOccupancyPct.toFixed(1)}%`
      },
      formalization: {
        label: "Sparse vs Dense 3D MAC Ratio",
        formula: "\\frac{\\text{MACs}_{\\text{dense}}}{\\text{MACs}_{\\text{sparse}}} = \\frac{27 \\, N^3}{|V_{\\text{active}}| \\, \\bar{k}_{\\text{nbr}}}",
        citations: ["graham2018submanifold"]
      },
      microCheck: {
        question: "Why do deep 3D networks using *regular* (non-submanifold) sparse convolutions lose most of their speedup after five or six $3 \\times 3 \\times 3$ layers?",
        options: [
          "Hash tables automatically convert into dense 2D images after five layers.",
          "Each regular sparse layer activates empty neighbors touching any occupied voxel, dilating thin surfaces into fat dense blocks.",
          "Regular sparse convolutions discard occupied surface voxels on every odd layer.",
          "LiDAR sensors stop returning points beyond five meters."
        ],
        correctIndex: 1,
        hint: "Trace what happens to a 1-voxel-thick wall after a $3 \\times 3 \\times 3$ kernel writes outputs to every neighbor it touches.",
        explanation: "Without the submanifold restriction, every $3 \\times 3 \\times 3$ layer grows the active region outward by one voxel in all directions (submanifold dilation), rapidly filling empty air and erasing sparsity."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Lift-Splat-Shoot Unprojection",
      question: "How does Lift-Splat-Shoot project a 2D perspective camera image onto a top-down Bird's-Eye View grid without assuming the entire world is a flat road plane?",
      options: [
        "It stretches the top half of the image linearly onto distant BEV cells using a fixed homography.",
        "It drops all depth geometry and applies 2D max-pooling directly to RGB pixels.",
        "It predicts a discrete probability distribution over candidate depths along each pixel ray, lifts weighted features into 3D frustum bins, and sum-pools them into BEV cells.",
        "It waits for GPS waypoints to triangulate every pixel individually."
      ],
      correctIndex: 2,
      hint: "Recall what the Lift and Splat stages compute along every camera ray.",
      explanation: "Lift-Splat-Shoot weights each pixel feature by its predicted depth-bin distribution along the 3D ray frustum, then splats (sum-pools) those lifted features into the ego-centric BEV grid."
    },
    {
      id: "q2",
      title: "Dense 3D Voxel Scaling",
      question: "An autonomous driving team doubles its 3D voxel grid resolution along every axis from $32^3$ to $64^3$. How does dense $3 \\times 3 \\times 3$ convolution compute scale, and why is most of it wasted?",
      options: [
        "Compute grows by $8\\times$ ($O(N^3)$), yet outdoor physical objects are 2D surfaces so over `95%` of dense MACs multiply zeros in empty air.",
        "Compute grows by $2\\times$ because 3D convolutions only scan along the vertical z-axis.",
        "Compute stays unchanged because empty voxels are automatically skipped by dense tensor cores.",
        "Compute drops by half because smaller voxels require fewer filter taps."
      ],
      correctIndex: 0,
      hint: "Compute $(64/32)^3$ and compare volume scaling against thin physical surfaces.",
      explanation: "Doubling each grid dimension increases voxel count by $2^3 = 8\\times$. Because real LiDAR returns lie on thin surfaces, almost all added dense voxels are empty air."
    },
    {
      id: "q3",
      title: "Submanifold Sparsity Rule",
      question: "What architectural rule lets submanifold sparse 3D convolutions maintain high sparsity across 20 stacked $3 \\times 3 \\times 3$ layers, and what is its tradeoff?",
      options: [
        "Pruning `90%` of feature channels randomly after each layer, which drops semantic accuracy.",
        "Computing outputs strictly at input-active coordinates, preventing empty-air dilation while adding hash-lookup overhead and preventing features from jumping across empty gaps alone.",
        "Running 2D convolutions on the ground plane only, which removes all height information.",
        "Quantizing all voxel features to 1-bit binary flags before every skip connection."
      ],
      correctIndex: 1,
      hint: "Recall why submanifold layers never dilate into empty air, and how disconnected surfaces still need strided layers to communicate.",
      explanation: "Restricting output sites to the input active set preserves exact surface sparsity layer after layer, though coordinate hashing adds memory overhead and disconnected surfaces require strided downsampling to interact."
    },
    {
      id: "q4",
      title: "Camera + LiDAR Fusion",
      question: "When fusing camera Lift-Splat-Shoot features with 360-degree LiDAR in BEV, what two distinct weaknesses of a single forward camera does LiDAR directly repair?",
      options: [
        "Low RGB color saturation and blurry text on highway signs.",
        "Slow transformer self-attention and quadratic token count.",
        "Lack of 2D semantic labels and missing lane paint colors.",
        "Radial depth-uncertainty smearing along camera rays and complete blindness to obstacles outside the forward camera field of view."
      ],
      correctIndex: 3,
      hint: "Compare passive monocular rays inside a limited cone against active 360-degree time-of-flight laser measurements.",
      explanation: "Active laser pulses return exact metric distances all around the vehicle, anchoring obstacle cells, revealing off-FOV targets, and clearing smeared free-space cells ahead of hits."
    },
    {
      id: "q5",
      title: "Occupancy Sparsity Speedup",
      question: "Holding grid resolution fixed at $64^3$, why does the sparse-over-dense speedup jump sharply when occupied surface fraction drops from `15%` to `2%`?",
      options: [
        "Dense MACs increase proportionally as the scene gets emptier.",
        "Sparse MACs stay constant while GPU clock frequency increases.",
        "Dense MACs stay fixed at $27 N^3$ times channels, whereas sparse MACs shrink both because fewer sites are active and because each active $3 \\times 3 \\times 3$ window has fewer occupied neighbors.",
        "Lower occupancy eliminates the need for coordinate hash tables entirely."
      ],
      correctIndex: 2,
      hint: "Inspect both $|V_{\\text{active}}|$ and $\\bar{k}_{\\text{nbr}}$ in the denominator of the MAC ratio.",
      explanation: "With $N$ fixed, dense cost never changes. Dropping surface occupancy shrinks both active site count $|V_{\\text{active}}|$ and mean active neighbor count $\\bar{k}_{\\text{nbr}}$, multiplying the speedup ratio."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Lift-Splat-Shoot Frustum Unprojection and Pillar Pooling",
      category: "architecture",
      markdown: "Philion and Fidler (2020) lift each 2D camera feature vector $f(u) \\in \\mathbb{R}^C$ at pixel $u$ across $D$ discrete depth bins via an outer product $\\alpha(d \\mid u)\\,f(u)$ predicted by a softmax depth head. Known camera intrinsics $K$ and extrinsics $(R, t)$ map each $(u, d)$ frustum point into 3D ego coordinates, where sum-pooling (splatting) aggregates all rays landing inside each vertical BEV pillar. The entire operation is differentiable, allowing BEV detection and planning losses to train the depth distribution end-to-end.",
      formula: "c_{\\text{BEV}}(x, y) = \\sum_{u, d} \\alpha(d \\mid u) \\, f(u) \\, \\mathbb{I}\\!\\left[\\pi^{-1}(u, d; K, R, t) \\in \\text{cell}(x, y)\\right]",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Depth Distribution Entropy and Radial Occupancy Smear",
      category: "theory",
      markdown: "In monocular LSS, predicting a broad Gaussian depth distribution $\\alpha(d \\mid u) \\propto \\exp(-(d - d^*)^2 / (2\\sigma_d^2))$ deposits feature energy along the entire ray segment spanning $\\pm 2\\sigma_d$ around the true obstacle range $d^*$. Because perspective rays diverge radially from the camera center, wide $\\sigma_d$ creates wedge-shaped false-positive smears behind foreground cars that inflate the IoU union area. Explicit depth supervision from projected LiDAR points (as in BEVDepth) tightens $\\sigma_d$ dramatically at training time.",
      formula: "\\alpha(d \\mid u) = \\frac{\\exp\\!\\left(-(d - d_u^*)^2 / (2\\sigma_d^2)\\right)}{\\sum_{d'} \\exp\\!\\left(-(d' - d_u^*)^2 / (2\\sigma_d^2)\\right)}",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Extrinsic SE(3) Alignment and Free-Space Ray Casting",
      category: "systems",
      markdown: "Fusing camera BEV maps with 360-degree LiDAR requires accurate rigid transforms $T_{\\text{ego} \\leftarrow \\text{lidar}}, T_{\\text{ego} \\leftarrow \\text{cam}} \\in SE(3)$ and tight timestamp synchronization so fast-moving vehicles do not ghost across modalities. Beyond marking occupied surface endpoints, active LiDAR ray-casting updates log-odds occupancy along traversed empty voxels (echoing volumetric TSDF fusion), directly clearing monocular radial smears ahead of hits while covering blind spots outside the camera frustum.",
      formula: "p_{\\text{ego}} = R_{\\text{sensor}} \\, p_{\\text{sensor}} + t_{\\text{sensor}}, \\qquad O_{\\text{fused}} = (1 - w)\\,O_{\\text{cam}} + w\\,O_{\\text{lidar}}",
      citations: ["philion2020lss", "sola2017", "curless1996tsdf"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Cubic Dense Voxel Compute and Memory Roofline",
      category: "systems",
      markdown: "A dense $3 \\times 3 \\times 3$ 3D convolution on an $N \\times N \\times N$ grid with $C_{\\text{in}}$ input and $C_{\\text{out}}$ output channels requires $27 N^3 C_{\\text{in}} C_{\\text{out}}$ MACs and $O(N^3 C)$ activation memory. Scaling from $N = 32$ to $N = 128$ multiplies both compute and VRAM by $64\\times$, quickly hitting GPU memory bandwidth ceilings (Williams et al., 2009). Since physical 3D surfaces have fractal dimension near `2` rather than `3`, active surface fraction scales roughly as $O(1/N)$, making dense 3D grids asymptotically wasteful.",
      formula: "\\text{MACs}_{\\text{dense}} = 27 \\, N^3 \\, C_{\\text{in}} \\, C_{\\text{out}}, \\qquad \\frac{|V_{\\text{surface}}|}{N^3} = O\\!\\left(N^{-1}\\right)",
      citations: ["graham2018submanifold", "williams2009roofline"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Submanifold Sparse Convolutions and Hash-Table Rulebooks",
      category: "architecture",
      markdown: "Graham, Engelcke, and van der Maaten (2018) define a submanifold sparse convolution by restricting the output active coordinate set to equal the input set $S_{\\text{out}} = S_{\\text{in}}$. Implementation builds a spatial hash table mapping 3D integer coordinates $(x, y, z)$ to compact row indices and precomputes a kernel offset rulebook listing active $(q, p)$ pairs for each of the `27` offsets. Reusing one rulebook across all layers of the same resolution amortizes hash overhead while keeping deep backbones strictly surface-sparse.",
      formula: "y_p = \\sum_{q \\in \\mathcal{N}(p) \\cap S_{\\text{in}}} W_{q - p} \\, x_q, \\qquad \\forall p \\in S_{\\text{in}}",
      citations: ["graham2018submanifold"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Impact of Depth Calibration Error on BEV IoU",
      category: "theory",
      markdown: "For a binary occupancy grid thresholded at $\\tau$, Intersection over Union equals $\\text{TP}/(\\text{TP} + \\text{FP} + \\text{FN})$. Wide monocular depth uncertainty $\\sigma_d$ inflates false positives (`FP`) radially behind every visible object without increasing true positives (`TP`), suppressing IoU sharply. Tightening $\\sigma_d$ eliminates those radial false positives, yet misses (`FN`) on off-FOV or occluded objects remain unaffected until additional sensors or multi-camera rings cover the missing angles.",
      formula: "\\text{IoU} = \\frac{|\\hat{O} \\cap O^*|}{|\\hat{O} \\cup O^*|} = \\frac{\\text{TP}}{\\text{TP} + \\text{FP}(\\sigma_d) + \\text{FN}_{\\text{occl}}}",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Early, Middle (BEV), and Late Multi-Sensor Fusion Tradeoffs",
      category: "architecture",
      markdown: "Autonomous stacks choose between early point-painting (projecting 2D image features onto sparse LiDAR points), middle BEV feature fusion (concatenating or blending camera LSS and LiDAR voxel grids in shared BEV space), and late box-level fusion. Middle BEV fusion preserves dense semantic context even where LiDAR beams miss small objects while anchoring metric range with laser hits, and gracefully degrades if one sensor drops out in rain or glare.",
      formula: "F_{\\text{BEV}} = \\Phi_{\\text{fuse}}\\!\\left(F_{\\text{cam}}^{\\text{LSS}},\\, F_{\\text{lidar}}^{\\text{sparse}}\\right)",
      citations: ["philion2020lss", "barfoot2017"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Ray-Space Free-Space Carving vs Sensor Calibration Drift",
      category: "systems",
      markdown: "Convex blending in BEV combines occupied LiDAR hits with free-space ray clearing: cells traversed before a laser return get attenuated by $(1 - w)$, erasing camera smear cleanly. In real field deployments, however, mechanical vibration or thermal expansion can shift camera-to-LiDAR extrinsics by even `0.5` degrees, misaligning projected edges at `50` meters by nearly half a meter; online extrinsic verification is therefore essential before trusting high fusion weights.",
      formula: "\\Delta y_{\\text{misalign}} \\approx Z \\, \\Delta\\theta \\approx 50\\text{ m} \\times 0.0087\\text{ rad} \\approx 0.44\\text{ m}",
      citations: ["barfoot2017", "philion2020lss"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Submanifold Dilation vs Strided Downsampling Receptive Fields",
      category: "architecture",
      markdown: "Because submanifold layers never create new active voxels in empty air, two disconnected surfaces separated by a one-voxel air gap cannot exchange information through submanifold layers alone. Production 3D backbones (such as MinkowskiNet and SpConv encoders) alternate submanifold blocks with occasional strided regular sparse downsampling convolutions, coarsening the grid so nearby parts merge at lower resolution and communicate globally before upsampling or collapsing into 2D BEV.",
      formula: "S_{\\text{down}} = \\left\\{ \\lfloor p / 2 \\rfloor : p \\in S_{\\text{in}} \\right\\}",
      citations: ["graham2018submanifold"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Real-World Speedup vs Theoretical MAC Ratio on GPUs",
      category: "systems",
      markdown: "While the theoretical MAC ratio $27 N^3 / (|V_{\\text{active}}| \\bar{k}_{\\text{nbr}})$ can exceed `100x` at `2%` occupancy, measured wall-clock GPU speedup is somewhat lower because gathering scattered active rows into GEMM buffers is memory-bandwidth bound. Modern sparse libraries (`spconv`, TorchSparse) fuse implicit GEMM kernels with sorted coordinate rulebooks to keep Tensor Cores fed while preserving the massive memory footprint reduction that makes high-resolution 3D occupancy networks deployable onboard.",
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
