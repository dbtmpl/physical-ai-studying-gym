import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computePointNetCenterPointMil } from "../../sim/spatialCvCore";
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

export type LabV6View = "pointnet" | "centerpoint" | "boxinst";

export interface LabV6Sim {
  view: LabV6View;
  permuteOrder: number;
  numPoints: number;
  boxYawDeg: number;
  milSmoothWeight: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "pointnet",
  permuteOrder: 0,
  numPoints: 10,
  boxYawDeg: 0,
  milSmoothWeight: 0.35
};

const ORDER_NAMES = ["Canonical", "Reversed", "Cyclic", "Even-Odd", "Shuffle A", "Shuffle B"];

function parseView(raw: unknown): LabV6View {
  const s = String(raw ?? "pointnet");
  if (s === "centerpoint" || s === "boxinst") return s;
  return "pointnet";
}

function buildParamsKey(p: Omit<LabV6Sim, "lastParamsKey">): string {
  return [
    p.view,
    Math.round(p.permuteOrder),
    Math.round(p.numPoints),
    Math.round(p.boxYawDeg),
    p.milSmoothWeight.toFixed(2)
  ].join("|");
}

function toSimParams(params: LabParams): LabV6Sim {
  const view = parseView(params.view);
  const permuteOrder = clamp(Math.round(Number(params.permuteOrder ?? 0)), 0, 5);
  const numPoints = clamp(Math.round(Number(params.numPoints ?? 10)), 6, 16);
  const boxYawDeg = clamp(Math.round(Number(params.boxYawDeg ?? 0)), 0, 90);
  const milSmoothWeight = clamp(Number(params.milSmoothWeight ?? 0.35), 0.0, 1.0);
  const core = { view, permuteOrder, numPoints, boxYawDeg, milSmoothWeight };
  return { ...core, lastParamsKey: buildParamsKey(core) };
}

function syncSimWithParams(sim: LabV6Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabV6Inspector: React.FC<LabInspectorProps<LabV6Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "pointnet", label: "PointNet Sets" },
        { key: "centerpoint", label: "CenterPoint 3D" },
        { key: "boxinst", label: "BoxInst MIL" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 6px",
              borderRadius: "6px",
              fontSize: "10.5px",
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
    p.view === "pointnet"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Point Order: ${ORDER_NAMES[p.permuteOrder]} (${p.permuteOrder})`
            ),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 5,
              step: 1,
              value: p.permuteOrder,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("permuteOrder", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Cloud Size: ${p.numPoints} pts`
            ),
            React.createElement("input", {
              type: "range",
              min: 6,
              max: 16,
              step: 1,
              value: p.numPoints,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("numPoints", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : p.view === "centerpoint"
        ? React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Box Yaw: ${p.boxYawDeg} deg`
            ),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 90,
              step: 5,
              value: p.boxYawDeg,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("boxYawDeg", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        : React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Pairwise Smoothness: ${p.milSmoothWeight.toFixed(2)}`
            ),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.0,
              step: 0.05,
              value: p.milSmoothWeight,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("milSmoothWeight", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
  );
};

export const labV6PointNetDeepSetsWeaklySup3d: LabDefinition<LabV6Sim> = {
  slug: "pointnet-deep-sets-weakly-supervised-3d-masks",
  code: "V.6",
  pillarId: "pillar7_cv",
  title: "PointNet Permutation Invariance, CenterPoint 3D & Box-Supervised Masks",
  shortTitle: "PointNet, CenterPoint & BoxInst",
  subtitle:
    "Compare order-sensitive MLPs against PointNet symmetric max-pooling, eliminate anchor yaw IoU cliffs with CenterPoint heatmaps, and train BoxInst masks from bounding boxes alone.",
  tags: ["Spatial CV", "ML Architecture", "Foundational"],
  previewKind: "pointnet-mil",
  controlsSummary:
    "Switch between PointNet Sets, CenterPoint 3D, and BoxInst MIL views; permute point ordering, vary cloud size, rotate vehicle yaw, and tune pairwise mask smoothness.",
  landmarkPapers: ["qi2017pointnet", "yin2021centerpoint", "tian2021boxinst"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabV6Sim => toSimParams(params),
  resetSim: (sim: LabV6Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "pointnet-shuffled-invariance",
      label: "Shuffled Cloud Invariance",
      description:
        "Permuting point index order scrambles a flattened MLP output while PointNet max-pooling stays invariant.",
      params: {
        view: "pointnet",
        permuteOrder: 4,
        numPoints: 10,
        boxYawDeg: 0,
        milSmoothWeight: 0.35
      }
    },
    {
      id: "centerpoint-45-cliff",
      label: "Oblique Yaw IoU Cliff",
      description:
        "Rotating a vehicle to 45 deg drops axis-aligned anchor IoU sharply while CenterPoint stays locked at 1.00.",
      params: {
        view: "centerpoint",
        permuteOrder: 0,
        numPoints: 10,
        boxYawDeg: 45,
        milSmoothWeight: 0.35
      }
    },
    {
      id: "boxinst-proj-only",
      label: "MIL Projection Only",
      description:
        "With pairwise smoothness turned off, projection loss alone leaves excess probability inside empty box corners.",
      params: {
        view: "boxinst",
        permuteOrder: 0,
        numPoints: 10,
        boxYawDeg: 0,
        milSmoothWeight: 0.0
      }
    },
    {
      id: "boxinst-affinity-sharp",
      label: "BoxInst Affinity Mask",
      description:
        "Color-affinity pairwise regularization carves away background corners to recover the L-silhouette mask.",
      params: {
        view: "boxinst",
        permuteOrder: 0,
        numPoints: 10,
        boxYawDeg: 0,
        milSmoothWeight: 0.65
      }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "PointNet Sets", value: "pointnet" },
        { label: "CenterPoint 3D", value: "centerpoint" },
        { label: "BoxInst MIL", value: "boxinst" }
      ]
    },
    {
      kind: "slider",
      key: "permuteOrder",
      label: "Point Order",
      min: 0,
      max: 5,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "pointnet") === "pointnet"
    },
    {
      kind: "slider",
      key: "numPoints",
      label: "Cloud Size",
      min: 6,
      max: 16,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "pointnet") === "pointnet"
    },
    {
      kind: "slider",
      key: "boxYawDeg",
      label: "Box Yaw (deg)",
      min: 0,
      max: 90,
      step: 5,
      visibleWhen: (p: LabParams) => String(p.view ?? "pointnet") === "centerpoint"
    },
    {
      kind: "slider",
      key: "milSmoothWeight",
      label: "Pairwise Smoothness",
      min: 0.0,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "pointnet") === "boxinst"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Set Geometry",
      title: "Why Raw Point Clouds Break Standard MLPs",
      body: "A LiDAR sensor returns a 3D point cloud as an unordered set of coordinates, meaning the same physical object has $N!$ equally valid row listings depending on scan arrival order. Flattening those rows into a standard MLP ties learned weights to arbitrary slot numbers, so shuffling the rows scrambles its answer. On the left (or top), 10 points trace an L-bracket labeled with arrival indices and orange critical-point rings; on the right (or bottom), red MLP drift jumps to 0.561 on Shuffle A while green PointNet drift stays 0.000 above the bottom drag handle.",
      callout:
        "Flattening an unordered point set forces an MLP to memorize $N!$ permutations of the same object.",
      presetPatch: { view: "pointnet", permuteOrder: 4, numPoints: 10 }
    },
    {
      id: "intro-2",
      kicker: "Symmetric Aggregation",
      title: "PointNet Max-Pooling Extracts a Critical Skeleton",
      body: "PointNet and Deep Sets guarantee exact permutation invariance with a symmetric decomposition: $f(\\{x_i\\}) = \\rho(\\max_i \\phi(x_i))$. First, one shared per-point MLP $\\phi$ embeds every point identically with the same weights, ignoring list index. Next, commutative elementwise max-pooling selects the single winning activation per feature channel before a post-pooling MLP $\\rho$ scores the shape. The sparse subset attaining those maxima (3 of 12 points ringed in orange) forms the critical-point skeleton, locking drift at 0.000 even on Reversed order (vs 0.667 MLP drift).",
      callout:
        "Symmetric max-pooling makes output invariant to input shuffling and reveals the sparse critical skeleton.",
      presetPatch: { view: "pointnet", permuteOrder: 1, numPoints: 12 }
    },
    {
      id: "intro-3",
      kicker: "Anchor-Free 3D",
      title: "CenterPoint Eliminates Orientation IoU Cliffs",
      body: "Once point features scatter onto a bird's-eye-view (BEV) grid ([Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion)), detectors must predict oriented 3D boxes. Fixed axis-aligned anchors suffer a sharp overlap cliff on a 4.4 m x 1.8 m vehicle: IoU (overlap divided by union area) drops from 100% at 0 deg to 73% at 15 deg, 55% at 30 deg, 41% at 45 deg, 31% at 60 deg, 27% at 75 deg, and 26% at 90 deg, below 0.50/0.70 matching thresholds. CenterPoint replaces fixed anchors with an isotropic 2D Gaussian center heatmap peak (100% invariant) plus continuous $(\\sin\\theta, \\cos\\theta)$ yaw regression.",
      callout:
        "Isotropic center heatmaps stay invariant across vehicle yaw where axis-aligned anchors lose overlap.",
      presetPatch: { view: "centerpoint", boxYawDeg: 45 }
    },
    {
      id: "intro-4",
      kicker: "Weak Supervision",
      title: "BoxInst Learns Instance Masks from Bounding Boxes",
      body: "Painting tight pixel-accurate masks by hand costs far more than drawing 2D bounding boxes. BoxInst trains segmentation masks using weak box supervision alone. Its Multiple Instance Learning (MIL) projection loss checks 1D row-max and column-max strips: every slice across the tight 6x6 orange box hits at least one foreground pixel, leaving projection-only IoU stuck at 44.4% (equal to filling all 36 pixels). Adding pairwise color-affinity smoothness $w_{pq}(M_p - M_q)^2$ (echoing bilateral Potts smoothing in [Lab V.2](#lab=potts-mask-sam-temporal-memory)) clears empty background corners to hit 100.0% IoU on the 16-pixel green L-silhouette.",
      callout:
        "Row/column max projections plus color-affinity smoothness recover tight masks without pixel labels.",
      presetPatch: { view: "boxinst", milSmoothWeight: 0.45 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Permute the Point Cloud and Compare Output Drift",
      body: "The left (or top) canvas plots 10 points along an L-bracket with arrival indices connected by a faint dashed order line; orange rings mark the 3 critical points winning max-pooling. Starting at Canonical order (0), both networks agree with zero drift on the right (or bottom) bar chart. Drag the handle or raise Point Order above 0 (Reversed, Cyclic, Even-Odd, Shuffle A, or Shuffle B) to rearrange the exact same geometry and compare order-sensitive flattened MLP drift against zero-drift PointNet output.",
      tryPrompt: "Raise Point Order to 1 or higher in PointNet Sets view.",
      presetPatch: { view: "pointnet", permuteOrder: 0, numPoints: 10 },
      visibleControls: ["view", "permuteOrder", "numPoints"],
      focusHandles: ["sim-handle"],
      takeaway:
        "Shared per-point MLPs followed by symmetric max-pooling guarantee zero output drift under arbitrary permutations.",
      whyExplanation:
        "In a flattened linear layer $Wx$, swapping two input rows pairs point coordinates with entirely different weight columns, producing large spurious drift (up to 3.045 on Reversed order for 10 points). PointNet processes each point through identical shared weights $\\phi$ and aggregates with commutative max-pooling, which ignores arrival order across all $N!$ permutations.",
      goal: {
        prompt: "Raise Point Order to 1 or higher in PointNet Sets view.",
        check: (sim: LabV6Sim) => sim.view === "pointnet" && sim.permuteOrder >= 1,
        progressText: (sim: LabV6Sim) =>
          `Order = ${ORDER_NAMES[sim.permuteOrder]} (${sim.permuteOrder}, target >= 1)`
      },
      formalization: {
        label: "PointNet / Deep Sets Symmetric Decomposition",
        formula: "f(\\{x_1, \\dots, x_N\\}) = \\rho\\!\\left(\\max_{i=1,\\dots,N} \\phi(x_i)\\right)",
        citations: ["qi2017pointnet"]
      },
      microCheck: {
        question: "Why does PointNet produce the exact same feature vector when the input point rows are shuffled?",
        options: [
          "It sorts points alphabetically by their RGB color before running an MLP",
          "It applies the same shared MLP to each point independently and aggregates with a permutation-symmetric max pool",
          "It discards all non-corner points using 3D bounding-box NMS first",
          "It enforces a fixed 3D voxel order via dense 3D convolutions"
        ],
        correctIndex: 1,
        explanation:
          "Sharing weights across points and pooling with a commutative operator like elementwise max makes the composite function symmetric across all N! input permutations."
      }
    },
    {
      id: "step-2",
      title: "Rotate the Vehicle Past the Anchor IoU Cliff",
      body: "On the left (or top) 7x7 BEV grid, a red dashed 0 deg anchor box overlaps a green solid vehicle rotated to 5 deg (89% IoU), resting over a purple isotropic Gaussian center heatmap peak built from BEV features like [Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion). On the right (or bottom), red Anchor IoU drops smoothly from 100% at 0 deg toward 26% at 90 deg, while green CenterPeak stays flat at 100%. Raise Box Yaw (deg) to 45 deg or higher to cross below the 0.50 matching threshold (41% IoU at 45 deg).",
      tryPrompt: "Switch to CenterPoint 3D view and raise Box Yaw to 45 deg or higher.",
      presetPatch: { view: "centerpoint", boxYawDeg: 5 },
      bridgePages: [
        {
          id: "bridge-v6-2",
          kicker: "From Points to Objects",
          title: "Detecting Oriented 3D Vehicles Without Axis-Aligned Anchors",
          body: "Permutation-invariant backbones like PointNet turn raw LiDAR sets into reliable features, which detectors scatter onto a bird's-eye-view (BEV) grid to find cars and pedestrians. Next comes a geometric challenge: vehicles are long rectangles pointing in any compass direction, so comparing them against a fixed unrotated anchor box creates severe overlap errors whenever a car turns diagonally. Replacing rectangular anchor templates with rotation-symmetric center keypoints solves heading quantization cleanly.",
          callout:
            "CenterPoint replaces discrete anchor orientation bins with an isotropic center peak and continuous regression."
        }
      ],
      visibleControls: ["view", "boxYawDeg"],
      focusHandles: ["sim-handle"],
      takeaway:
        "CenterPoint eliminates orientation-induced IoU cliffs by predicting an isotropic center heatmap plus continuous sine/cosine yaw.",
      whyExplanation:
        "High-aspect-ratio rectangles share far less area once tilted away from grid axes, causing fixed anchors to lose true-positive matches around 30 to 45 deg even when centered accurately. A circular Gaussian target depends solely on centroid offset, staying invariant at every heading while paired $(\\sin\\theta, \\cos\\theta)$ regression predicts smooth angle without wrap-around jumps.",
      goal: {
        prompt: "Switch to CenterPoint 3D view and raise Box Yaw to 45 deg or higher.",
        check: (sim: LabV6Sim) => sim.view === "centerpoint" && sim.boxYawDeg >= 45,
        progressText: (sim: LabV6Sim) => `Box Yaw = ${sim.boxYawDeg} deg (target >= 45 deg)`
      },
      formalization: {
        label: "CenterPoint Heatmap Target & Continuous Yaw",
        formula: "\\hat{H}_{x,y} = \\exp\\!\\left(-\\frac{(x-c_x)^2 + (y-c_y)^2}{2\\sigma^2}\\right), \\qquad \\hat{\\theta} = \\operatorname{atan2}(\\widehat{\\sin\\theta}, \\widehat{\\cos\\theta})",
        citations: ["yin2021centerpoint"]
      },
      microCheck: {
        question: "How does CenterPoint avoid orientation quantization and IoU cliffs during 3D vehicle detection?",
        options: [
          "By tiling 72 fixed rotated anchor templates at every BEV cell",
          "By restricting vehicles to move strictly along horizontal grid rows",
          "By locating object centers via an isotropic Gaussian heatmap and regressing continuous sin/cos orientation",
          "By replacing BEV grids with 1D stereo epipolar lines"
        ],
        correctIndex: 2,
        explanation:
          "An isotropic Gaussian center peak is invariant to box heading, allowing CenterPoint to localize objects cleanly at any angle and regress continuous (sin theta, cos theta) offsets."
      }
    },
    {
      id: "step-3",
      title: "Enforce Color Affinity to Carve Out Box Corners",
      body: "The left (or top) 8x8 mask grid draws an orange dashed 6x6 tight box around a green-outlined 16-pixel L-silhouette, flanked by green row-max and column-max projection strips. At Pairwise Smoothness 0.00, the blue predicted probabilities satisfy every projection slice while filling empty corners, leaving BoxInst IoU tied with naive Box-Fill at 44.4% (Pair Loss 5.70). Raise Pairwise Smoothness to 0.50 or higher to pull uniform background corners down to zero and recover the 100.0% L-mask.",
      tryPrompt: "Switch to BoxInst MIL view and raise Pairwise Smoothness to 0.50 or higher.",
      presetPatch: { view: "boxinst", milSmoothWeight: 0.0 },
      bridgePages: [
        {
          id: "bridge-v6-3",
          kicker: "Weak Mask Supervision",
          title: "Turning Cheap 2D Bounding Boxes into Pixel-Level Segmentation Masks",
          body: "Once a detector outputs tight bounding boxes, downstream robotics tasks like grasping or lane masking still want pixel-level silhouettes. Labeling exact pixel boundaries across millions of frames is slow and costly, whereas 2D boxes are cheap to annotate. BoxInst bridges that gap with weak supervision, proving that projecting predicted masks onto horizontal and vertical box spans captures object extent while local color affinity lets background similarity carve away the empty corners.",
          callout:
            "Projection MIL constrains object span while pairwise color affinity removes background corners."
        }
      ],
      visibleControls: ["view", "milSmoothWeight"],
      focusHandles: ["sim-handle"],
      takeaway:
        "Combining box max-projection MIL with color-affinity pairwise regularization recovers sharp object masks without pixel labels.",
      whyExplanation:
        "Taking the maximum along a row or column only verifies that at least one pixel inside that slice equals foreground, so MIL projection loss never penalizes extra probability spilling into empty background corners. Pairwise color-affinity weights $w_{pq}$ enforce agreement across similar-colored neighbor pixels, propagating background zeros cleanly from outside the silhouette into the empty box corners.",
      goal: {
        prompt: "Switch to BoxInst MIL view and raise Pairwise Smoothness to 0.50 or higher.",
        check: (sim: LabV6Sim) => sim.view === "boxinst" && sim.milSmoothWeight >= 0.5,
        progressText: (sim: LabV6Sim) =>
          `Smoothness = ${sim.milSmoothWeight.toFixed(2)} (target >= 0.50)`
      },
      formalization: {
        label: "BoxInst Projection MIL & Pairwise Affinity Loss",
        formula: "\\mathcal{L}_{\\text{proj}} = \\mathcal{L}_{\\text{MIL}}(\\max_c M, \\tilde{b}_y) + \\mathcal{L}_{\\text{MIL}}(\\max_r M, \\tilde{b}_x), \\qquad \\mathcal{L}_{\\text{pair}} = \\sum_{(p,q)} w_{pq}\\,(M_p - M_q)^2",
        citations: ["tian2021boxinst"]
      },
      microCheck: {
        question: "Why does BoxInst add a color-affinity pairwise term alongside row/column max-projection MIL loss?",
        options: [
          "To force the predicted mask to fill 100% of the rectangular bounding box",
          "To prevent empty background corners inside the box from keeping spurious foreground probability",
          "To sort point-cloud indices into canonical order",
          "To compute fundamental matrices across uncalibrated video frames"
        ],
        correctIndex: 1,
        explanation:
          "Projection loss only enforces that each row and column reaches 1 somewhere; pairwise color affinity propagates background confidence across uniform pixels, clearing empty box corners."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "PointNet Permutation Invariance",
      question: "Why does flattening a 3D point cloud into a standard MLP fail to generalize across point orderings?",
      options: [
        "Because max-pooling always outputs zero on 3D coordinates",
        "Because each weight column is tied to a specific row slot, so permuting the same points alters the output",
        "Because standard MLPs cannot process negative floating-point coordinates",
        "Because PointNet requires sorted LiDAR ring angles during inference"
      ],
      correctIndex: 1,
      hint: "Think about what happens to a fixed linear layer W * x when two blocks of x are swapped.",
      explanation:
        "A flattened MLP treats input row index as a distinct feature coordinate, so shuffling the N points produces a completely different input vector and output."
    },
    {
      id: "q2",
      title: "Critical Point Skeleton",
      question: "In PointNet, what makes the subset of points called the critical point set special?",
      options: [
        "They are always the points closest to the sensor origin",
        "They are removed by non-maximum suppression before pooling",
        "They are the points whose per-point features achieve the channelwise maxima inside symmetric max-pooling",
        "They are the only points used during per-point MLP training"
      ],
      correctIndex: 2,
      hint: "Consider which points actually change the output of max_i phi(x_i).",
      explanation:
        "Because max-pooling selects the single winning value per feature channel, only the critical points attaining those maxima contribute directly to the pooled global signature."
    },
    {
      id: "q3",
      title: "CenterPoint Keypoint Detection",
      question: "Why does CenterPoint outperform fixed axis-aligned 3D anchor boxes on rotated vehicles?",
      options: [
        "Its isotropic center heatmap peak stays invariant across heading while continuous sin/cos regression predicts yaw",
        "It forces every vehicle in the scene to align with the x-axis",
        "It drops all bounding-box dimensions and predicts only pixel counts",
        "It runs 8-point RANSAC on every pair of LiDAR beams"
      ],
      correctIndex: 0,
      hint: "Compare rotational symmetry of a circular Gaussian target against an elongated rectangular anchor.",
      explanation:
        "An isotropic Gaussian target depends only on center position, avoiding anchor IoU cliffs at oblique angles and predicting heading smoothly via continuous sin/cos targets."
    },
    {
      id: "q4",
      title: "BoxInst Weak Mask Supervision",
      question: "What information does BoxInst extract directly from a tight 2D bounding box without any pixel mask labels?",
      options: [
        "Exact stereo baseline and camera focal length",
        "Exact 3D point normals on occluded back faces",
        "Per-pixel semantic class probabilities inside every corner",
        "Exact 1D horizontal and vertical max-projection masks indicating which rows and columns contain foreground"
      ],
      correctIndex: 3,
      hint: "Think about what taking max over rows or columns of a binary mask inside a tight box must equal.",
      explanation:
        "Every row and column spanning a tight bounding box contains at least one foreground pixel, so the 1D row-max and column-max projections equal 1 across the box span."
    },
    {
      id: "q5",
      title: "BoxInst Pairwise Affinity",
      question: "What happens to a BoxInst mask if pairwise color-affinity smoothness is set to zero?",
      options: [
        "The mask collapses to a single pixel in the top-left corner",
        "Projection constraints are still satisfied while empty box corners retain unwanted foreground probability",
        "PointNet output drift jumps proportionally to cloud size",
        "CenterPoint yaw regression becomes undefined at 0 degrees"
      ],
      correctIndex: 1,
      hint: "Recall that row/column max is satisfied if even one pixel per slice is 1, leaving other pixels unconstrained.",
      explanation:
        "Without pairwise color affinity pushing similar-colored pixels to share labels, background corners inside the box have no penalty for staying partially active."
    }
  ],

  diveDeeper: [
    {
      id: "dd-pointnet",
      title: "PointNet & Universal Set Function Approximation",
      category: "architecture",
      markdown:
        "Qi et al. (2017) proved that any continuous Hausdorff-set function can be approximated arbitrarily closely by a shared per-point network composed with a symmetric max-pooling operator and a post-pooling MLP, naturally yielding a sparse critical-point skeleton.",
      formula:
        "f(\\{x_1, \\dots, x_n\\}) \\approx \\gamma\\!\\left(\\max_{i=1,\\dots,n} h(x_i)\\right)",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-centerpoint",
      title: "CenterPoint Anchor-Free 3D Detection & Tracking",
      category: "systems",
      markdown:
        "Yin, Zhou, and Krahenbuhl (2021) detect 3D objects in LiDAR BEV feature maps as points using a keypoint heatmap, then regress 3D size, sub-voxel refinement, velocity, and continuous orientation without rotated anchor enumeration.",
      formula:
        "\\hat{Y}_{x,y,c} = \\exp\\!\\left(-\\frac{(x-\\tilde{p}_x)^2 + (y-\\tilde{p}_y)^2}{2\\sigma_p^2}\\right)",
      citations: ["yin2021centerpoint"]
    },
    {
      id: "dd-boxinst",
      title: "BoxInst Box-Supervised Instance Segmentation",
      category: "theory",
      markdown:
        "Tian et al. (2021) replace pixel mask supervision with projection loss matching tight box extents plus a high-affinity pairwise loss over nearby image pixels of similar color, closing most of the gap to fully supervised masks.",
      formula:
        "\\mathcal{L}_{\\text{BoxInst}} = \\mathcal{L}_{\\text{proj}} + \\lambda\\,\\mathcal{L}_{\\text{pairwise}}",
      citations: ["tian2021boxinst"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV6Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = panels.left;
    const sim = state.sim;
    let nx = 0.5;
    let label = "drag";
    if (sim.view === "pointnet") {
      nx = 0.16 + (sim.permuteOrder / 5) * 0.68;
      label = `order ${ORDER_NAMES[sim.permuteOrder]}`;
    } else if (sim.view === "centerpoint") {
      nx = 0.16 + (sim.boxYawDeg / 90) * 0.68;
      label = `yaw ${sim.boxYawDeg} deg`;
    } else {
      nx = 0.16 + sim.milSmoothWeight * 0.68;
      label = `smooth ${sim.milSmoothWeight.toFixed(2)}`;
    }
    const isPointNetUltraCompact = sim.view === "pointnet" && left.h < 135;
    const trackX0 = left.x + left.w - 86;
    const trackX1 = Math.max(trackX0 + 24, left.x + left.w - 18);
    const handleX = isPointNetUltraCompact
      ? trackX0 + (sim.permuteOrder / 5) * (trackX1 - trackX0)
      : left.x + clamp(nx, 0.14, 0.86) * left.w;
    return [
      {
        id: "sim-handle",
        x: handleX,
        y: left.y + left.h - 14,
        radius: 9,
        label
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV6Sim) => {
    if (handleId !== "sim-handle") return;
    if (sim.view === "pointnet") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const isPointNetUltraCompact = panels.left.h < 135;
      const trackX0 = panels.left.x + panels.left.w - 86;
      const trackX1 = Math.max(trackX0 + 24, panels.left.x + panels.left.w - 18);
      const mapped = isPointNetUltraCompact
        ? clamp(Math.round(((pointer.x - trackX0) / (trackX1 - trackX0)) * 5), 0, 5)
        : clamp(
            Math.round(((clamp((pointer.x - panels.left.x) / Math.max(1, panels.left.w), 0.16, 0.84) - 0.16) / 0.68) * 5),
            0,
            5
          );
      const next =
        Math.abs(pointer.dx) > 3 && mapped === sim.permuteOrder
          ? clamp(sim.permuteOrder + (pointer.dx > 0 ? 1 : -1), 0, 5)
          : mapped;
      sim.permuteOrder = next;
      pointer.setParam?.("permuteOrder", next);
    } else if (sim.view === "centerpoint") {
      const next = clamp(Math.round((sim.boxYawDeg + pointer.dx * 0.45) / 5) * 5, 0, 90);
      sim.boxYawDeg = next;
      pointer.setParam?.("boxYawDeg", next);
    } else {
      const next = Number(clamp(sim.milSmoothWeight + pointer.dx * 0.005, 0.0, 1.0).toFixed(2));
      sim.milSmoothWeight = next;
      pointer.setParam?.("milSmoothWeight", next);
    }
    sim.lastParamsKey = buildParamsKey(toSimParams({ ...pointer.params }));
  },

  getHud: (sim: LabV6Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computePointNetCenterPointMil({
      permuteOrder: sim.permuteOrder,
      numPoints: sim.numPoints,
      boxYawDeg: sim.boxYawDeg,
      milSmoothWeight: sim.milSmoothWeight
    });

    if (sim.view === "pointnet") {
      return [
        { label: "Order", value: ORDER_NAMES[sim.permuteOrder], tone: "blue" },
        { label: "MLP Drift", value: res.mlpOutputDrift.toFixed(3), tone: res.mlpOutputDrift > 0.01 ? "red" : "green" },
        { label: "PointNet Drift", value: res.pointNetDrift.toFixed(3), tone: "green" },
        { label: "Critical Pts", value: `${res.criticalPointIndices.length}/${sim.numPoints}`, tone: "orange" }
      ];
    }
    if (sim.view === "centerpoint") {
      return [
        { label: "Box Yaw", value: `${sim.boxYawDeg} deg`, tone: "blue" },
        { label: "Anchor IoU", value: `${(res.anchorIoU * 100).toFixed(0)}%`, tone: res.anchorIoU < 0.5 ? "red" : "orange" },
        { label: "Center Score", value: `${(res.centerPointScore * 100).toFixed(0)}%`, tone: "green" },
        { label: "Cos/Sin Yaw", value: `(${Math.cos((sim.boxYawDeg * Math.PI) / 180).toFixed(2)},${Math.sin((sim.boxYawDeg * Math.PI) / 180).toFixed(2)})`, tone: "purple" }
      ];
    }
    return [
      { label: "Smooth Weight", value: sim.milSmoothWeight.toFixed(2), tone: "blue" },
      { label: "Box-Fill IoU", value: `${(res.boxFillIoU * 100).toFixed(0)}%`, tone: "orange" },
      { label: "BoxInst IoU", value: `${(res.milIoU * 100).toFixed(0)}%`, tone: res.milIoU > 0.7 ? "green" : "amber" },
      { label: "Pair Loss", value: res.milPairwiseLoss.toFixed(2), tone: "purple" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabV6Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computePointNetCenterPointMil({
      permuteOrder: sim.permuteOrder,
      numPoints: sim.numPoints,
      boxYawDeg: sim.boxYawDeg,
      milSmoothWeight: sim.milSmoothWeight
    });

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTitle =
      sim.view === "pointnet"
        ? "Point Cloud & Critical Skeleton"
        : sim.view === "centerpoint"
          ? "BEV Heatmap vs Anchor Box"
          : "BoxInst 8x8 Mask & Projections";
    const rightTitle =
      sim.view === "pointnet"
        ? "MLP vs PointNet Permutation Drift"
        : sim.view === "centerpoint"
          ? "Anchor IoU Cliff vs CenterPeak"
          : "Box-Fill vs BoxInst MIL IoU";

    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      leftTitle,
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      rightTitle,
      undefined,
      PALETTE.purple
    );

    const isCompact = left.w < 260 || left.h < 185 || right.h < 160;
    const handleReserve = left.h < 120 ? 38 : 44;

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "pointnet") {
      // Left: 2D L-bracket point cloud with index tags and critical point rings
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const isPointNetUltraCompact = panels.left.h < 135;
      const topLegH = isCompact ? 13 : 16;
      const gx = left.x + 8;
      const gy = left.y + topLegH + 2;
      const gw = isPointNetUltraCompact ? Math.max(60, left.w - 150) : Math.max(60, left.w - 16);
      const gh = isPointNetUltraCompact
        ? Math.max(36, left.h - topLegH - 8)
        : Math.max(36, left.h - topLegH - handleReserve - 6);

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Blue=Point", gx, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Ring=Critical Max", gx + (isCompact ? 56 : 68), left.y + (isCompact ? 9 : 11));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(gx, gy, gw, gh);

      const toPx = (x: number, y: number): [number, number] => [
        gx + ((x + 1.15) / 2.4) * gw,
        gy + gh - ((y + 1.15) / 2.45) * gh
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx, gy, gw, gh);
      ctx.clip();

      // Subtle polyline tracing arrival order 0 -> 1 -> ...
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      res.points.forEach((pt, i) => {
        const [px, py] = toPx(pt[0], pt[1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      const critSet = new Set(res.criticalPointIndices);
      res.points.forEach((pt, i) => {
        const [px, py] = toPx(pt[0], pt[1]);
        const isCrit = critSet.has(i);
        if (isCrit) {
          ctx.strokeStyle = PALETTE.orange;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, isCompact ? 5.5 : 7, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.fillStyle = isCrit ? PALETTE.orange : PALETTE.blue;
        ctx.beginPath();
        ctx.arc(px, py, isCompact ? 2.8 : 3.5, 0, Math.PI * 2);
        ctx.fill();

        if (!isCompact || i % 2 === 0 || isCrit) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = isCompact ? "7.5px sans-serif" : "8.5px sans-serif";
          const lx = clamp(px + 5, gx + 2, gx + gw - 12);
          const ly = clamp(pt[1] > 0.45 ? py + 9 : py - 3, gy + 9, gy + gh - 3);
          ctx.fillText(`${i}`, lx, ly);
        }
      });
      ctx.restore();
      ctx.restore();

      // Right: Drift comparison + 3D output channel bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      let ry = right.y + (isCompact ? 12 : 15);
      const maxDrift = 3.5;
      const driftBarH = isCompact ? 9 : 11;

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Flattened MLP Drift: ${res.mlpOutputDrift.toFixed(3)}`, rx, ry);
      ry += 6;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, driftBarH);
      ctx.fillStyle = res.mlpOutputDrift > 0.01 ? PALETTE.red : PALETTE.green;
      const mlpW = res.mlpOutputDrift <= 1e-6 ? 0 : rw * clamp(res.mlpOutputDrift / maxDrift, 0, 1);
      ctx.fillRect(rx, ry, mlpW, driftBarH);
      ry += isCompact ? 18 : 23;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`PointNet Symmetric Drift: ${res.pointNetDrift.toFixed(3)}`, rx, ry);
      ry += 6;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, driftBarH);
      ctx.fillStyle = PALETTE.green;
      const pnW = res.pointNetDrift <= 1e-6 ? 0 : rw * clamp(res.pointNetDrift / maxDrift, 0, 1);
      ctx.fillRect(rx, ry, pnW, driftBarH);

      const driftTickY = ry + driftBarH + 10;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText("0", rx, driftTickY);
      if (rw >= 80) {
        ctx.textAlign = "center";
        ctx.fillText("1.75", rx + rw * 0.5, driftTickY);
      }
      ctx.textAlign = "right";
      ctx.fillText("3.5", rx + rw, driftTickY);
      ctx.textAlign = "left";
      ry = Math.max(driftTickY + 12, ry + (isCompact ? 19 : 25));

      if (ry + 16 <= right.y + right.h - 2) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillText(
          `Critical Max-Pool Pts: ${res.criticalPointIndices.length}/${sim.numPoints} | ${ORDER_NAMES[sim.permuteOrder]}`,
          rx,
          ry
        );
      }
      ctx.restore();
    } else if (sim.view === "centerpoint") {
      // Left: 7x7 Gaussian center heatmap + Anchor vs Rotated GT Box
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const topLegH = isCompact ? 13 : 16;
      const availW = Math.max(60, left.w - 16);
      const availH = Math.max(40, left.h - topLegH - handleReserve - 6);
      const size = Math.min(availW, availH);
      const gx = left.x + (left.w - size) * 0.5;
      const gy = left.y + topLegH + 2;

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Red=0d Anchor", left.x + 4, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Green=GT Vehicle", left.x + (isCompact ? 74 : 90), left.y + (isCompact ? 9 : 11));

      const cell = size / 7;
      for (let r = 0; r < 7; r++) {
        for (let c = 0; c < 7; c++) {
          const val = res.centerHeatmap[r][c];
          ctx.fillStyle = `rgba(98, 80, 214, ${0.08 + val * 0.72})`;
          ctx.fillRect(gx + c * cell, gy + r * cell, cell - 1, cell - 1);
        }
      }

      const toBev = (mx: number, my: number): [number, number] => [
        gx + ((mx + 3.0) / 6.0) * size,
        gy + size - ((my + 3.0) / 6.0) * size
      ];

      const drawPoly = (corners: [number, number][], color: string, dashed: boolean) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash(dashed ? [4, 3] : []);
        ctx.beginPath();
        corners.forEach((pt, idx) => {
          const [px, py] = toBev(pt[0], pt[1]);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.setLineDash([]);
      };

      drawPoly(res.anchorBoxCorners, PALETTE.red, true);
      drawPoly(res.gtBoxCorners, PALETTE.green, false);

      const [cx, cy] = toBev(0, 0);
      const yawRad = (sim.boxYawDeg * Math.PI) / 180;
      drawArrow(ctx, cx, cy, cx + Math.cos(yawRad) * size * 0.25, cy - Math.sin(yawRad) * size * 0.25, {
        color: PALETTE.green,
        lineWidth: 2,
        headLen: 5
      });
      ctx.restore();

      // Right: Anchor IoU vs CenterPoint peak curve over 0..90 deg
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 26 : 32);
      const ry = right.y + (isCompact ? 14 : 18);
      const rw = Math.max(60, right.w - (isCompact ? 34 : 42));
      const rh = Math.max(36, right.h - (isCompact ? 42 : 52));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rx, ry, rw, rh);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rx, ry, rw, rh);
      ctx.clip();

      // CenterPoint score line (flat 1.0)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.iouCurve.forEach((pt, i) => {
        const px = rx + (pt.yawDeg / 90) * rw;
        const py = ry + rh - pt.centerScore * (rh - 8) - 4;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Anchor IoU curve
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.iouCurve.forEach((pt, i) => {
        const px = rx + (pt.yawDeg / 90) * rw;
        const py = ry + rh - pt.anchorIoU * (rh - 8) - 4;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = rx + (sim.boxYawDeg / 90) * rw;
      const curPy = ry + rh - res.anchorIoU * (rh - 8) - 4;
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText("1.0", rx - 3, ry + 8);
      ctx.fillText("0.0", rx - 3, ry + rh);
      ctx.textAlign = "left";
      ctx.fillText("0 deg", rx, ry + rh + 12);
      ctx.textAlign = "right";
      ctx.fillText("90 deg", rx + rw, ry + rh + 12);

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      if (ry + rh + 26 <= right.y + right.h - 2) {
        ctx.fillText(
          `Anchor IoU: ${(res.anchorIoU * 100).toFixed(0)}% | CenterPeak: 100%`,
          right.x + 6,
          ry + rh + 25
        );
      }
      ctx.restore();
    } else {
      // BoxInst MIL: Left 8x8 mask grid + row/col max projections
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const topLegH = isCompact ? 13 : 16;
      const stripGap = 4;
      const stripSize = isCompact ? 7 : 9;
      const availW = Math.max(50, left.w - stripGap - stripSize - 16);
      const availH = Math.max(40, left.h - topLegH - handleReserve - stripGap - stripSize - 4);
      const gridDim = Math.min(availW, availH);
      const cell = gridDim / 8;
      const gx = left.x + (left.w - gridDim - stripGap - stripSize) * 0.5;
      const gy = left.y + topLegH + 2;

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Blue=Pred", left.x + 4, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Green=GT", left.x + (isCompact ? 54 : 66), left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Box", left.x + (isCompact ? 104 : 124), left.y + (isCompact ? 9 : 11));

      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const prob = res.predMask[r][c];
          ctx.fillStyle = `rgba(42, 120, 214, ${0.07 + prob * 0.85})`;
          ctx.fillRect(gx + c * cell, gy + r * cell, cell - 1, cell - 1);
          if (res.gtMask[r][c] === 1) {
            ctx.strokeStyle = PALETTE.green;
            ctx.lineWidth = 1.2;
            ctx.strokeRect(gx + c * cell + 0.5, gy + r * cell + 0.5, cell - 2, cell - 2);
          }
        }
      }

      // Tight bounding box [1..6, 1..6]
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(gx + cell, gy + cell, cell * 6 - 1, cell * 6 - 1);
      ctx.setLineDash([]);

      // Row max projection strip on the right of the grid
      const rxStrip = gx + gridDim + stripGap;
      for (let r = 0; r < 8; r++) {
        const val = res.rowProj[r];
        ctx.fillStyle = res.rowProjGt[r] > 0.5 ? `rgba(27, 175, 122, ${0.2 + val * 0.75})` : PALETTE.soft;
        ctx.fillRect(rxStrip, gy + r * cell, stripSize, cell - 1);
      }

      // Column max projection strip below the grid (still strictly above handleReserve)
      const cyStrip = gy + gridDim + stripGap;
      for (let c = 0; c < 8; c++) {
        const val = res.colProj[c];
        ctx.fillStyle = res.colProjGt[c] > 0.5 ? `rgba(27, 175, 122, ${0.2 + val * 0.75})` : PALETTE.soft;
        ctx.fillRect(gx + c * cell, cyStrip, cell - 1, stripSize);
      }
      ctx.restore();

      // Right: Box-Fill IoU vs BoxInst MIL IoU + Projection & Pairwise Loss bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      let ry = right.y + (isCompact ? 12 : 15);

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Naive Box-Fill IoU: ${(res.boxFillIoU * 100).toFixed(1)}%`, rx, ry);
      ry += 6;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, isCompact ? 9 : 12);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rx, ry, rw * clamp(res.boxFillIoU, 0.02, 1), isCompact ? 9 : 12);
      ry += isCompact ? 19 : 24;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`BoxInst MIL+Affinity IoU: ${(res.milIoU * 100).toFixed(1)}%`, rx, ry);
      ry += 6;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, isCompact ? 9 : 12);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, ry, rw * clamp(res.milIoU, 0.02, 1), isCompact ? 9 : 12);
      ry += isCompact ? 20 : 25;

      if (ry + 12 <= right.y + right.h - 2) {
        ctx.fillStyle = PALETTE.purple;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillText(
          `Proj Loss: ${res.milProjectionLoss.toFixed(2)} | Pair Loss: ${res.milPairwiseLoss.toFixed(2)}`,
          rx,
          ry
        );
      }
      ctx.restore();
    }

    const handles = labV6PointNetDeepSetsWeaklySup3d.getHandles
      ? labV6PointNetDeepSetsWeaklySup3d.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: panels.left
      });
    }

    ctx.restore();
  },

  Inspector: LabV6Inspector
};
