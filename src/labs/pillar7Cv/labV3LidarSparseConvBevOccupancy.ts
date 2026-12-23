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
      body: "Autonomous vehicles plan in a top-down bird-eye-view (BEV) frame, yet perspective cameras lose metric depth along each pixel ray ([Lab V.1](#lab=detr-set-prediction-dinov2-open-vocab)). In the left panel, the 12x12 BEV grid surrounds a green ego triangle at bottom center: blue Lift-Splat-Shoot predictions smear radially across red ground-truth obstacle boxes when depth is uncertain. Drag the sigma handle along its track while the right panel compares Camera-Only and Fused IoU bars.",
      callout: "Lift-Splat-Shoot replaces brittle flat-ground assumptions with ray-wise depth distributions.",
      presetPatch: { view: "bev", depthSigma: 2.8, lidarFusionWeight: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Depth Uncertainty",
      title: "Monocular Smear Along Camera Frustum Rays",
      body: "When monocular depth uncertainty is wide, probability spreads radially across many range bins along each camera ray. That radial smear blurs obstacles behind their true range and creates false occupancy behind foreground objects.",
      callout: "Wide depth sigma turns crisp vehicles into long radial smears in BEV space.",
      presetPatch: { view: "bev", depthSigma: 1.8, lidarFusionWeight: 0.1 }
    },
    {
      id: "intro-3",
      kicker: "Sensor Fusion",
      title: "LiDAR Range Scans Anchor Occluded Geometry",
      body: "Active 360-degree LiDAR returns measure metric range directly without radial ambiguity. Transforming sensor frames accurately using SE(3) poses and SO(3) rotations ([Lab 4.1](#lab=se3-vio-drift), [Lab 4.4](#lab=so3-quaternions-lie-algebra)) lets LiDAR fuse cleanly with camera BEV features.",
      callout: "Blending LiDAR range hits cuts camera radial smear and catches off-frustum obstacles.",
      presetPatch: { view: "bev", depthSigma: 0.8, lidarFusionWeight: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "3D Scaling",
      title: "The Cubic Cost of Dense 3D Voxels",
      body: "Extending 2D pixels to an $N \\times N \\times N$ 3D voxel grid scales memory and MAC operations as $O(N^3)$. At $N = 64$, standard 3x3x3 convolutions waste over 95% of FLOPs multiplying zeros inside empty air.",
      callout: "Outdoor 3D scenes are mostly empty air, making dense 3D convolutions wildly wasteful.",
      presetPatch: { view: "sparse", gridSizeN: 48, surfaceOccupancyPct: 14.0 }
    },
    {
      id: "intro-5",
      kicker: "Submanifold Convs",
      title: "Keeping 3D Features Sparse on Active Surfaces",
      body: "Regular sparse convolutions dilate occupied voxels outward every layer until the grid fills up. Submanifold sparse convolutions evaluate kernels strictly on input-active surface sites, preserving sparsity and cutting MACs by an order of magnitude.",
      callout: "Submanifold rules keep computation pinned to thin physical surfaces across deep networks.",
      presetPatch: { view: "sparse", gridSizeN: 64, surfaceOccupancyPct: 2.0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Tighten Lift-Splat-Shoot Depth Uncertainty",
      body: "The left panel renders the 12x12 BEV occupancy heatmap around the green ego vehicle at the bottom center, with red outlines marking ground-truth obstacles. Wide depth sigma smears camera probability radially along frustum rays. Lower Depth Sigma to 0.6 or below to sharpen the camera unprojection peaks.",
      tryPrompt: "Lower Depth Sigma to 0.6 or below in BEV Fusion view.",
      presetPatch: { view: "bev", depthSigma: 2.6, lidarFusionWeight: 0.0 },
      visibleControls: ["view", "depthSigma", "camFovDeg"],
      focusHandles: ["sim-handle"],
      takeaway: "Reducing depth sigma stops Lift-Splat-Shoot rays from smearing occupancy behind true obstacles.",
      whyExplanation: "Each ray distributes probability according to a Gaussian centered at the first hit range; shrinking $\\sigma$ concentrates probability mass into the true obstacle cell rather than spreading it across empty depth bins.",
      goal: {
        prompt: "Lower Depth Sigma to 0.6 or below in BEV Fusion view.",
        check: (sim: LabV3Sim) => sim.view === "bev" && sim.depthSigma <= 0.6,
        progressText: (sim: LabV3Sim) => `Depth Sigma = ${sim.depthSigma.toFixed(1)} (target <= 0.6)`
      },
      formalization: {
        label: "LSS Frustum Splat",
        formula: "c_{\\text{BEV}}(x, y) = \\sum_{u, d} \\alpha(d \\mid u) \\, f(u) \\, \\mathbb{I}[\\pi^{-1}(u, d) \\in (x, y)]",
        citations: ["philion2020lss"]
      },
      microCheck: {
        question: "What causes radial occupancy smearing inside a Lift-Splat-Shoot BEV map?",
        options: [
          "Running too many sparse hash lookups on empty voxels",
          "Wide depth-bin probability uncertainty spreading camera features along each ray",
          "Computing 3x3 convolutions with stride 2 in 2D image space",
          "Using too high a LiDAR fusion weight on nearby walls"
        ],
        correctIndex: 1,
        explanation: "Because a monocular pixel lacks exact range, a broad predicted depth distribution deposits occupancy probability along many cells behind and in front of the true obstacle."
      }
    },
    {
      id: "step-2",
      title: "Fuse 360-Degree LiDAR with Camera BEV",
      body: "Even with tight camera depth, objects outside the narrow forward camera FOV remain invisible to the camera alone. Raise LiDAR Weight to 0.70 or higher to fuse crisp 360-degree laser range returns into the BEV grid and watch Fused IoU climb sharply above Camera-Only IoU.",
      tryPrompt: "Raise LiDAR Weight to 0.70 or higher in BEV Fusion view.",
      presetPatch: { view: "bev", depthSigma: 1.2, lidarFusionWeight: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Complementary Modalities",
          title: "Dense Semantics Meet Metric Range",
          body: "Cameras capture rich semantics and textures inside a forward field of view, while active 360-degree LiDAR returns measure exact metric range to surfaces without radial depth smear. Fusing both sensors removes blind spots and sharpens obstacle boundaries across the full BEV grid.",
          callout: "Fusing camera and LiDAR eliminates single-sensor blind spots and depth smear."
        }
      ],
      visibleControls: ["view", "lidarFusionWeight", "depthSigma"],
      focusHandles: ["sim-handle"],
      takeaway: "Multi-sensor BEV fusion outperforms camera-only perception on both radial error and off-FOV obstacles.",
      whyExplanation: "LiDAR hits provide sharp, metric range returns around the full 360-degree azimuth, filling in obstacles that fell outside the camera frustum or suffered depth uncertainty.",
      goal: {
        prompt: "Raise LiDAR Weight to 0.70 or higher in BEV Fusion view.",
        check: (sim: LabV3Sim) => sim.view === "bev" && sim.lidarFusionWeight >= 0.7,
        progressText: (sim: LabV3Sim) => `LiDAR Wt = ${(sim.lidarFusionWeight * 100).toFixed(0)}% (target >= 70%)`
      },
      formalization: {
        label: "BEV Convex Sensor Fusion",
        formula: "O_{\\text{fused}} = (1 - w) \\, O_{\\text{cam}} + w \\, O_{\\text{lidar}}",
        citations: ["philion2020lss"]
      },
      microCheck: {
        question: "Why does adding 360-degree LiDAR fusion sharply lift BEV occupancy IoU even when camera depth uncertainty is moderate?",
        options: [
          "LiDAR converts 3D point clouds into 2D JPEG textures for the camera",
          "LiDAR provides direct metric range hits around all 360 degrees, resolving radial smear and off-FOV blind spots",
          "LiDAR removes all ground-truth obstacle boxes outside the ego lane",
          "LiDAR increases camera focal length to 180 degrees automatically"
        ],
        correctIndex: 1,
        explanation: "Active laser range scans anchor obstacle depth directly and observe targets outside the forward camera frustum, suppressing smeared false occupancy along rays."
      }
    },
    {
      id: "step-3",
      title: "Unlock Submanifold Sparse 3D Speedups",
      body: "Switch to the Sparse Convs view. Standard dense 3x3x3 convolutions process all $N^3$ voxels regardless of whether they are empty air. Lower Surface Occ % to 3.0% or below to watch submanifold sparse MACs plummet relative to dense 3D MACs, delivering major hardware speedups.",
      tryPrompt: "Switch to Sparse Convs view and lower Surface Occ % to 3.0% or below.",
      presetPatch: { view: "sparse", gridSizeN: 48, surfaceOccupancyPct: 12.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Submanifold Rule",
          title: "Never Dilate into Empty Air",
          body: "Standard 3D convolutions dilate active features outward into neighboring empty air at every layer, filling up the voxel volume quickly. Submanifold sparse convolutions compute outputs strictly at active input coordinates, keeping computation pinned to thin physical surfaces across deep networks.",
          callout: "Preserving active-site sparsity keeps 3D computation linear in surface area."
        }
      ],
      visibleControls: ["view", "gridSizeN", "surfaceOccupancyPct"],
      focusHandles: ["sim-handle"],
      takeaway: "Submanifold sparse convolutions scale with occupied surface voxels instead of empty 3D volume.",
      whyExplanation: "By restricting kernel evaluations to active surface coordinates and active neighbors inside each 3x3x3 window, sparse convolutions skip empty air and cut MACs proportionally to occupancy.",
      goal: {
        prompt: "Switch to Sparse Convs view and set Surface Occ % to 3.0% or below.",
        check: (sim: LabV3Sim) => sim.view === "sparse" && sim.surfaceOccupancyPct <= 3.0,
        progressText: (sim: LabV3Sim) => `Occ = ${sim.surfaceOccupancyPct.toFixed(1)}% (target <= 3.0%)`
      },
      formalization: {
        label: "Sparse vs Dense 3D MAC Ratio",
        formula: "\\frac{\\text{MACs}_{\\text{dense}}}{\\text{MACs}_{\\text{sparse}}} = \\frac{27 \\, N^3}{|V_{\\text{active}}| \\, \\bar{k}_{\\text{nbr}}}",
        citations: ["graham2018submanifold"]
      },
      microCheck: {
        question: "Why do submanifold sparse 3D convolutions preserve high speedup across many stacked 3D layers?",
        options: [
          "They downsample every voxel grid down to a single 1x1x1 voxel",
          "They disable nonlinear activations on all surface coordinates",
          "They evaluate outputs only at active input sites, preventing empty-air dilation across layers",
          "They run dense 3x3x3 convolutions on empty air voxels first"
        ],
        correctIndex: 2,
        explanation: "Because outputs remain restricted to the input active-site set, surface sparsity stays intact layer after layer instead of dilating into empty space."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Lift-Splat-Shoot Unprojection",
      question: "How does Lift-Splat-Shoot convert a 2D perspective camera image into a bird-eye-view representation?",
      options: [
        "By running 2D max-pooling directly on RGB pixels without geometry",
        "By flattening image rows into a 1D sequential language prompt",
        "By predicting depth distributions along rays and splatting lifted features into the BEV grid",
        "By replacing camera frames with pre-recorded GPS waypoints"
      ],
      correctIndex: 2,
      hint: "Think about the Lift and Splat steps along each pixel ray.",
      explanation: "Lift-Splat-Shoot lifts each 2D feature into a frustum weighted by predicted depth probabilities, then splats those features onto top-down BEV cells."
    },
    {
      id: "q2",
      title: "Dense 3D Voxel Scaling",
      question: "Why do standard dense 3D convolutions become prohibitive on high-resolution outdoor voxel grids?",
      options: [
        "Memory and FLOPs grow cubically with grid resolution, spending most compute on empty air",
        "3D convolutions cannot represent floating-point gradients",
        "Dense kernels only work on 1D audio waveforms",
        "Empty air voxels automatically overflow uint8 color channels"
      ],
      correctIndex: 0,
      hint: "Consider how many voxels live inside a 64x64x64 grid vs on object surfaces.",
      explanation: "An $N^3$ dense voxel grid scales cubically while real physical surfaces occupy only a tiny fraction of the volume, wasting almost all compute on zeros."
    },
    {
      id: "q3",
      title: "Submanifold Sparsity Rule",
      question: "What rule allows submanifold sparse convolutions to keep deep 3D networks sparse across layers?",
      options: [
        "Dropping half of the network channels after every linear block",
        "Restricting output active sites strictly to input active sites to prevent dilation",
        "Quantizing all voxel coordinates into binary 1-bit masks",
        "Ignoring all active neighbors inside the 3x3x3 kernel window"
      ],
      correctIndex: 1,
      hint: "Prevent active coordinates from bleeding outward into neighboring empty air.",
      explanation: "Submanifold sparse convolutions compute outputs only at sites already active in the input, preserving surface sparsity layer after layer."
    },
    {
      id: "q4",
      title: "Camera + LiDAR Fusion",
      question: "What complementary signal does LiDAR add when fused with camera unprojections in BEV?",
      options: [
        "Higher RGB color saturation for traffic lights",
        "Elimination of all neural network weights during inference",
        "Zero-latency infinite-range satellite imagery",
        "Direct metric range measurements that remove radial depth smear and cover blind spots"
      ],
      correctIndex: 3,
      hint: "Compare passive monocular depth guessing against active time-of-flight laser returns.",
      explanation: "Active LiDAR returns pin down exact metric ranges around 360 degrees, resolving camera depth smearing and detecting objects outside the camera FOV."
    },
    {
      id: "q5",
      title: "Occupancy Sparsity Speedup",
      question: "Holding grid resolution fixed at 64 cubed, what happens to the sparse-over-dense speedup when surface occupancy drops from 15% to 2%?",
      options: [
        "It drops sharply toward zero",
        "It stays strictly unchanged at 1.0x",
        "It increases dramatically because far fewer active sites and neighbors need MACs",
        "It doubles dense convolution memory usage"
      ],
      correctIndex: 2,
      hint: "Sparse MACs scale with active surface voxel count while dense MACs stay fixed.",
      explanation: "Lowering occupancy shrinks the number of active sites evaluated by the sparse kernel while dense 3D conv cost stays constant, boosting the speedup ratio substantially."
    }
  ],

  diveDeeper: [
    {
      id: "dd-submanifold",
      title: "Submanifold Sparse Convolutional Networks",
      category: "architecture",
      markdown: "Graham, Engelcke, and van der Maaten (2018) introduced submanifold sparse convolutions backed by coordinate hash tables, keeping active sites pinned to 3D surfaces so deep volumetric networks run orders of magnitude faster.",
      formula: "y_p = \\sum_{q \\in \\mathcal{N}(p) \\cap S_{\\text{in}}} W_{q-p} x_q, \\quad p \\in S_{\\text{in}}",
      citations: ["graham2018submanifold"]
    },
    {
      id: "dd-lss",
      title: "Lift, Splat, Shoot for Multi-Camera BEV",
      category: "theory",
      markdown: "Philion and Fidler (2020) lift 2D camera features into discrete depth frustums and sum-pool (splat) them onto a shared ego-centric BEV grid, enabling end-to-end differentiable camera-to-BEV planning.",
      citations: ["philion2020lss"]
    },
    {
      id: "dd-fusion-sys",
      title: "3D Occupancy Fusion Systems",
      category: "systems",
      markdown: "Production autonomous stacks combine sparse LiDAR voxel backbones with multi-camera LSS frustum features in shared BEV space, balancing latency, sensor calibration accuracy, and occlusion recall.",
      citations: ["graham2018submanifold", "philion2020lss"]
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
      const maxMacs = Math.max(res.denseMacsM, 1);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Dense ${sim.gridSizeN}^3: ${res.denseMacsM.toFixed(1)}M MACs`, lx, ly);
      ly += 4;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, barH);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(lx, ly, lw * clamp(res.denseMacsM / maxMacs, 0.02, 1), barH);
      ly += isCompact ? 26 : 36;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Sparse: ${res.sparseMacsM.toFixed(1)}M MACs`, lx, ly);
      ly += 4;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, barH);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(lx, ly, lw * clamp(res.sparseMacsM / maxMacs, 0.02, 1), barH);

      const speedY = track.isSideTrack
        ? Math.min(left.y + left.h - 4, ly + barH + 16)
        : Math.min(left.y + left.h - 68, ly + barH + 22);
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
