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
      body: "Imagine scattering ten marbles on a table and writing down each marble's $(x, y)$ position in a notebook. Reading that exact same list from bottom to top describes the exact same physical shape, yet a standard neural network thinks you handed it a completely different object. A 3D LiDAR **point cloud** is an **unordered set** of $N$ points, meaning $N!$ distinct row orderings all represent one physical surface. Flattening those rows into a standard Multi-Layer Perceptron (MLP) wires learned weights to fixed row slots, creating **permutation drift**, a **network architecture artifact** rather than real object motion.\n\nLook at this screen right now. On the left (or top), `10` blue points form an L-bracket labeled with arrival indices `0` through `9` joined by a faint dashed order line, with orange rings highlighting the winning critical points. On the right (or bottom), shuffling those exact points into **Shuffle A** drives red **Flattened MLP Drift** up to `0.561`, whereas green **PointNet Symmetric Drift** sits pinned at `0.000` above the bottom drag handle. Next, we see the simple mathematical trick that guarantees zero permutation drift.",
      callout:
        "Flattening an unordered point set forces a standard MLP to treat $N!$ listings of one object as different inputs.",
      presetPatch: { view: "pointnet", permuteOrder: 4, numPoints: 10 }
    },
    {
      id: "intro-2",
      kicker: "Symmetric Aggregation",
      title: "PointNet Max-Pooling Extracts a Critical Skeleton",
      body: "Slide 1 showed that wiring weights to list slots makes standard MLPs scramble their predictions whenever points arrive in a new order. **PointNet** and **Deep Sets** guarantee exact **permutation invariance** using a clean symmetric decomposition: $f(\\{x_i\\}) = \\rho(\\max_i \\phi(x_i))$. First, one shared per-point network $\\phi$ embeds every coordinate identically using the exact same weights, ignoring list index completely. Next, elementwise **max-pooling** selects the single largest value per feature channel across all $N$ points; because `max` is commutative, shuffling the rows never changes its output. Finally, a post-pooling MLP $\\rho$ classifies the global signature.\n\nSomething remarkable emerges from elementwise max-pooling: only the sparse subset of points attaining those channel maxima actually governs the global output! On the left (or top) canvas right now, just `3` out of `12` points ringed in orange form this **critical-point skeleton**, holding PointNet drift at `0.000` even on Reversed arrival order (while red MLP drift jumps to `0.667`). The tradeoff is that a single global max pool drops fine local neighborhood structure, which PointNet++ restores hierarchically. Next, we turn point features into oriented 3D vehicle boxes.",
      callout:
        "Shared per-point weights plus commutative max-pooling guarantee zero permutation drift and reveal a sparse critical skeleton.",
      presetPatch: { view: "pointnet", permuteOrder: 1, numPoints: 12 }
    },
    {
      id: "intro-3",
      kicker: "Anchor-Free 3D",
      title: "CenterPoint Eliminates Orientation IoU Cliffs",
      body: "Slides 1 and 2 encoded unordered LiDAR clouds cleanly. Once those features scatter onto a top-down Bird's-Eye-View (BEV) grid ([Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion)), autonomous vehicles must detect long rectangular cars pointing at any compass heading. Traditional detectors compare vehicles against fixed axis-aligned **anchor boxes**, which triggers a steep **orientation IoU cliff** on a `4.4 m x 1.8 m` sedan. Intersection over Union (shared overlap divided by combined union area) plunges from `100%` at `0` deg to `73%` at `15` deg, `55%` at `30` deg, `41%` at `45` deg, and `26%` at `90` deg, dropping below standard `0.50` and `0.70` positive-match thresholds.\n\n**CenterPoint** removes rectangular anchors altogether. On the left (or top) $7 \\times 7$ BEV grid right now, a purple **isotropic** (rotationally symmetric) 2D Gaussian **center heatmap** marks the vehicle's centroid cleanly regardless of heading, while a lightweight head regresses smooth continuous $(\\sin\\theta, \\cos\\theta)$ yaw to avoid $0^\\circ/360^\\circ$ angle wrap-around jumps. On the right (or bottom), red **Anchor IoU** collapses past `45` deg while green **CenterPeak** stays flat at `100%`. Next, we see how detectors learn sharp pixel masks using only cheap 2D bounding boxes.",
      callout:
        "Isotropic Gaussian center heatmaps stay completely invariant across vehicle yaw where fixed anchor boxes suffer overlap cliffs.",
      presetPatch: { view: "centerpoint", boxYawDeg: 45 }
    },
    {
      id: "intro-4",
      kicker: "Weak Supervision",
      title: "BoxInst Learns Instance Masks from Bounding Boxes",
      body: "Slides 1 through 3 detected 3D bounding boxes from point sets, yet manipulation robots and lane planners often need crisp pixel-level silhouettes. Tracing exact pixel masks by hand costs roughly ten times more annotation labor than drawing 2D rectangles. **BoxInst** trains pixel-accurate masks from cheap bounding boxes alone using **weak supervision**.\n\nLook at the left (or top) $8 \\times 8$ mask grid right now, where an orange dashed `6x6` tight box wraps a green-outlined `16`-pixel L-silhouette. First, **Multiple Instance Learning (MIL) projection loss** checks the green 1D row-max strip (right) and column-max strip (bottom): every row and column crossing a tight box must hit at least one foreground pixel. Projection loss alone leaves empty corners filled, pinning naive **Box-Fill IoU** at `44.4%` (`16/36` pixels). Adding **pairwise color-affinity smoothness** $w_{pq}(M_p - M_q)^2$ (echoing bilateral Potts edges in [Lab V.2](#lab=potts-mask-sam-temporal-memory)) links similar-colored background neighbors, carving empty corners down to zero and lifting green **BoxInst IoU** to `100.0%`. Next, you will take the controls across all three views.",
      callout:
        "Combining box max-projection MIL with color-affinity smoothness recovers sharp instance masks without pixel-level labels.",
      presetPatch: { view: "boxinst", milSmoothWeight: 0.45 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Permute the Point Cloud and Compare Output Drift",
      body: "Let us test permutation sensitivity from Slides 1 and 2 directly on the live L-bracket point cloud. On the left (or top), `10` blue points carry arrival indices `0` through `9` joined by a faint dashed line, while orange rings mark the `3` critical points winning elementwise max-pooling. Starting at **Canonical** order (`0`), both networks see the baseline listing, so red **Flattened MLP Drift** and green **PointNet Symmetric Drift** both start at `0.000` on the right (or bottom) bar chart.\n\nRemember that permutation drift is a network architecture artifact rather than physical motion of the L-bracket. Shuffle the point cloud into any non-canonical arrival order using the bottom drag handle or slider, then compare how violently the flattened MLP output shifts while PointNet stays locked at exactly `0.000`.",
      tryPrompt: "Shuffle the arrival order of the exact same L-bracket points in the PointNet Sets view to expose flattened MLP drift while confirming PointNet stays strictly invariant.",
      presetPatch: { view: "pointnet", permuteOrder: 0, numPoints: 10 },
      visibleControls: ["view", "permuteOrder", "numPoints"],
      focusHandles: ["sim-handle"],
      takeaway:
        "Shared per-point MLPs composed with symmetric max-pooling guarantee zero output drift across all $N!$ input permutations.",
      whyExplanation:
        "You just demonstrated exact set symmetry versus slot-dependent flattening. In a flattened linear layer $Wx$, reordering input rows multiplies the same point coordinates by completely different weight columns, producing huge spurious drift (up to `3.045` on Reversed order for `10` points). PointNet passes every point through identical shared weights $\\phi$ and aggregates with commutative max-pooling, yielding an identical vector across every permutation.",
      goal: {
        prompt: "Permute the L-bracket out of Canonical order in PointNet Sets view so flattened MLP drift rises sharply while PointNet drift remains `0.000`.",
        hint: "Slide Point Order or the bottom handle away from Canonical (`0`) to Reversed, Cyclic, Even-Odd, or a Shuffle order and watch the red vs green drift bars.",
        check: (sim: LabV6Sim) => sim.view === "pointnet" && sim.permuteOrder >= 1,
        progressText: (sim: LabV6Sim) => `Order = ${ORDER_NAMES[sim.permuteOrder]}`
      },
      formalization: {
        label: "PointNet / Deep Sets Symmetric Decomposition",
        formula: "f(\\{x_1, \\dots, x_N\\}) = \\rho\\!\\left(\\max_{i=1,\\dots,N} \\phi(x_i)\\right)",
        citations: ["qi2017pointnet"]
      },
      microCheck: {
        question: "Suppose you delete `4` interior points of the L-bracket that are *not* ringed in orange as critical points, leaving the `3` orange critical points intact. What happens to PointNet's pooled global feature vector?",
        options: [
          "The pooled vector shrinks proportionally by `40%` because four points disappeared.",
          "The pooled vector stays completely unchanged because max-pooling depends strictly on the critical points achieving channel maxima.",
          "PointNet output drift jumps above `1.0` because point indices shifted.",
          "All remaining points collapse to the origin `(0, 0)`."
        ],
        correctIndex: 1,
        hint: "Ask which points actually determine the output of $\\max_i \\phi(x_i)$ in each feature channel.",
        explanation: "Because elementwise max-pooling retains only the winning maximum in each channel, removing non-critical points that do not hold any channel maximum leaves the pooled global signature completely unchanged, explaining PointNet's robustness to sparse point dropout."
      }
    },
    {
      id: "step-2",
      title: "Rotate the Vehicle Past the Anchor IoU Cliff",
      body: "Step 1 guaranteed permutation-invariant point features. Now switch to the **CenterPoint 3D** view to see how BEV object detectors handle rotated vehicles ([Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion)). On the left (or top) $7 \\times 7$ BEV grid, a red dashed `0`-degree axis-aligned anchor box overlaps a green solid vehicle rotated slightly to `5` degrees (`89%` IoU), centered right over a purple isotropic Gaussian center peak. On the right (or bottom), red **Anchor IoU** falls steadily from `100%` at `0` degrees down to `26%` at `90` degrees, whereas green **CenterPeak** remains completely horizontal at `100%`.\n\nRotate the ground-truth vehicle into an oblique heading regime until fixed-anchor overlap plunges below the `50%` positive-matching threshold (`41%` IoU at `45` deg), confirming why keypoint heatmaps plus continuous $(\\sin\\theta, \\cos\\theta)$ regression beat fixed anchors.",
      tryPrompt: "In the CenterPoint 3D view, rotate the vehicle into an oblique heading regime where the axis-aligned anchor drops below 50% IoU while CenterPeak stays flat at 100%.",
      presetPatch: { view: "centerpoint", boxYawDeg: 5 },
      bridgePages: [
        {
          id: "bridge-v6-2",
          kicker: "From Points to Objects",
          title: "Detecting Oriented 3D Vehicles Without Axis-Aligned Anchors",
          body: "Step 1 showed how PointNet extracts order-invariant features from unordered LiDAR point sets. Detectors scatter those features onto a top-down Bird's-Eye-View grid to find cars, cyclists, and pedestrians. Immediately a geometric headache appears: real vehicles are elongated rectangles pointing in any compass direction, so comparing them against a fixed unrotated anchor box causes severe overlap cliffs whenever a car turns diagonally.\n\nTiling dozens of rotated anchor templates at every grid cell wastes compute and still quantizes heading coarsely. **CenterPoint** replaces rectangular templates with a rotation-symmetric circular Gaussian keypoint heatmap and regresses continuous $(\\sin\\theta, \\cos\\theta)$ heading smoothly. Next, you will rotate a vehicle past the anchor overlap cliff.",
          callout:
            "CenterPoint replaces discrete rotated anchor templates with an isotropic center heatmap and continuous heading regression."
        }
      ],
      visibleControls: ["view", "boxYawDeg"],
      focusHandles: ["sim-handle"],
      takeaway:
        "CenterPoint eliminates orientation IoU cliffs by detecting rotation-invariant center keypoints and regressing continuous sine/cosine yaw.",
      whyExplanation:
        "You just drove a rotated vehicle past the fixed-anchor overlap cliff. Elongated `4.4 m x 1.8 m` boxes lose shared area rapidly once tilted away from grid axes, dropping Anchor IoU to `41%` at `45` degrees and causing anchor-based detectors to drop true positives. By contrast, a circular Gaussian target depends strictly on centroid distance, holding CenterPeak at `100%` for every heading while $(\\sin\\theta, \\cos\\theta)$ regression predicts smooth orientation without wrap-around discontinuities.",
      goal: {
        prompt: "Rotate the vehicle into an oblique heading regime in CenterPoint 3D view where fixed Anchor IoU falls below `45%` while CenterPeak holds at `100%`.",
        hint: "Drag the yaw handle rightward or increase Box Yaw (deg) toward the middle or upper half of the curve and watch the blue marker drop below 0.5.",
        check: (sim: LabV6Sim) => sim.view === "centerpoint" && sim.boxYawDeg >= 45,
        progressText: (sim: LabV6Sim) => `Box Yaw = ${sim.boxYawDeg} deg`
      },
      formalization: {
        label: "CenterPoint Heatmap Target & Continuous Yaw",
        formula: "\\hat{H}_{x,y} = \\exp\\!\\left(-\\frac{(x-c_x)^2 + (y-c_y)^2}{2\\sigma^2}\\right), \\qquad \\hat{\\theta} = \\operatorname{atan2}(\\widehat{\\sin\\theta}, \\widehat{\\cos\\theta})",
        citations: ["yin2021centerpoint"]
      },
      microCheck: {
        question: "Why does CenterPoint regress two continuous values $(\\sin\\theta, \\cos\\theta)$ and recover heading with $\\operatorname{atan2}$ instead of regressing a single scalar angle $\\theta \\in [0^\\circ, 360^\\circ)$ directly?",
        options: [
          "Direct scalar regression suffers a sharp discontinuity where `359°` and `1°` sit far apart numerically despite pointing almost identically, whereas $(\\sin\\theta, \\cos\\theta)$ varies smoothly on the unit circle.",
          "Scalar angles cannot be computed on a 2D Bird's-Eye-View grid.",
          "Sine and cosine values are always strictly positive for every vehicle heading.",
          "Regressing two channels automatically doubles the isotropic Gaussian radius $\\sigma$."
        ],
        correctIndex: 0,
        hint: "Compare the numeric distance between `359` and `1` against the Euclidean distance between their points on the unit circle.",
        explanation: "Angle wrap-around creates an artificial `358`-degree loss cliff between `359°` and `1°`. Mapping heading onto $(\\sin\\theta, \\cos\\theta)$ makes the regression target continuous everywhere on $S^1$."
      }
    },
    {
      id: "step-3",
      title: "Enforce Color Affinity to Carve Out Box Corners",
      body: "Step 2 detected oriented boxes cleanly, yet manipulation and segmentation tasks still want pixel-level silhouettes without paying for manual pixel masks. Switch into the **BoxInst MIL** view to examine weak box supervision from Slide 4. On the left (or top) $8 \\times 8$ mask grid, an orange dashed `6x6` tight bounding box wraps a green-outlined `16`-pixel L-silhouette, flanked by green 1D row-max and column-max projection strips.\n\nRight now, pairwise color-affinity regularization is switched off (`0.00`). Notice that the predicted blue mask satisfies every single row-max and column-max projection perfectly, yet leaks foreground probability into all empty background corners, trapping **BoxInst IoU** tied with naive **Box-Fill IoU** at `44.4%` (`Pair Loss = 5.70`). Strengthen pairwise color-affinity smoothness until similar-colored background neighbors carve out the empty corners and lift BoxInst IoU cleanly toward `100.0%`.",
      tryPrompt: "In the BoxInst MIL view, activate strong color-affinity pairwise regularization so uniform background similarity carves out the empty box corners and recovers the sharp L-silhouette.",
      presetPatch: { view: "boxinst", milSmoothWeight: 0.0 },
      bridgePages: [
        {
          id: "bridge-v6-3",
          kicker: "Weak Mask Supervision",
          title: "Turning Cheap 2D Bounding Boxes into Pixel-Level Segmentation Masks",
          body: "Step 2 showed how modern detectors localize objects accurately with bounding boxes. Yet grasping, lane keeping, and occlusion handling still benefit from pixel-level silhouettes. Tracing exact pixel polygons across millions of training images is prohibitively expensive, whereas tight 2D bounding boxes are fast and cheap to label.\n\n**BoxInst** bridges that gap using two complementary weakly supervised losses: 1D row-max and column-max **MIL projection loss** pins down object extent inside the box, while **color-affinity pairwise loss** leverages image appearance to clear empty background corners. Next, you will strengthen pairwise affinity and watch the L-shape emerge cleanly.",
          callout:
            "Projection MIL constrains object span while pairwise color affinity clears empty background corners."
        }
      ],
      visibleControls: ["view", "milSmoothWeight"],
      focusHandles: ["sim-handle"],
      takeaway:
        "Pairing tight-box max-projection MIL with color-affinity pairwise regularization recovers sharp masks without pixel-level labels.",
      whyExplanation:
        "You just saw why BoxInst needs both terms working together. Taking the maximum across each row or column only enforces that *at least one* pixel per slice is foreground, so MIL projection loss never penalizes extra probability spilling into empty corners inside the tight box. Turning up color-affinity pairwise smoothness $w_{pq}(M_p - M_q)^2$ links uniform-colored background neighbors across the box boundary, propagating zeros cleanly into the empty corners and lifting IoU from `44.4%` to `100.0%`.",
      goal: {
        prompt: "Activate strong color-affinity regularization in BoxInst MIL view so empty box corners clear out and BoxInst IoU jumps cleanly above naive Box-Fill.",
        hint: "Drag the smoothness handle rightward or raise Pairwise Smoothness into the upper half of its slider while watching empty corners fade white and green BoxInst IoU climb.",
        check: (sim: LabV6Sim) => sim.view === "boxinst" && sim.milSmoothWeight >= 0.5,
        progressText: (sim: LabV6Sim) => `Pairwise Smoothness = ${sim.milSmoothWeight.toFixed(2)}`
      },
      formalization: {
        label: "BoxInst Projection MIL & Pairwise Affinity Loss",
        formula: "\\mathcal{L}_{\\text{proj}} = \\mathcal{L}_{\\text{MIL}}(\\max_c M, \\tilde{b}_y) + \\mathcal{L}_{\\text{MIL}}(\\max_r M, \\tilde{b}_x), \\qquad \\mathcal{L}_{\\text{pair}} = \\sum_{(p,q)} w_{pq}\\,(M_p - M_q)^2",
        citations: ["tian2021boxinst"]
      },
      microCheck: {
        question: "Under what visual scene condition can BoxInst's color-affinity pairwise loss struggle to carve out an empty background corner inside a bounding box?",
        options: [
          "When the object is bright red against a contrasting white background.",
          "When the empty background corner shares nearly identical color and texture with the foreground object (camouflage), giving high color affinity across the true object boundary.",
          "When the bounding box is drawn tightly around all four sides of the object.",
          "When the image has more than eight rows and columns."
        ],
        correctIndex: 1,
        hint: "Think about what color affinity $w_{pq}$ equals when foreground and background pixels have almost identical LAB colors.",
        explanation: "Pairwise color affinity assumes nearby pixels with similar color share the same foreground/background label. If a dark car sits on dark asphalt shadow with identical color, affinity cannot easily separate the empty corner from the object."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "PointNet Permutation Invariance",
      question: "A LiDAR sensor streams the exact same `10` points of a road sign in reversed scan order. Why does a flattened MLP change its prediction while PointNet outputs the exact same vector?",
      options: [
        "PointNet sorts all points alphabetically by intensity before applying an MLP.",
        "A flattened MLP binds learned weights to fixed row slots, whereas PointNet applies one shared MLP per point and aggregates with commutative elementwise max-pooling.",
        "Standard MLPs cannot accept negative $x$ or $y$ coordinates.",
        "PointNet converts the point cloud into an axis-aligned 2D bounding box first."
      ],
      correctIndex: 1,
      hint: "Compare how swapping two rows affects a fixed matrix multiply $Wx$ versus $\\rho(\\max_i \\phi(x_i))$.",
      explanation: "In a flattened MLP, swapping row `0` and row `9` feeds each coordinate into different weight columns. Sharing $\\phi$ across all points and pooling with commutative `max` makes PointNet invariant to all $N!$ orderings."
    },
    {
      id: "q2",
      title: "Critical Point Skeleton",
      question: "What defines PointNet's **critical point set**, and what geometric insight does it reveal?",
      options: [
        "They are always the points closest to the LiDAR sensor origin.",
        "They are outlier points discarded by RANSAC before classification.",
        "They are the sparse subset of points whose per-point embeddings achieve the channelwise maxima inside max-pooling, forming a skeleton that completely determines the pooled global feature.",
        "They are the only points that receive gradients during shared MLP initialization."
      ],
      correctIndex: 2,
      hint: "Think about which points actually win at least one feature channel inside $\\max_i \\phi(x_i)$.",
      explanation: "Because elementwise max-pooling keeps only the winning value in each feature channel, the sparse critical points achieving those maxima span the shape's boundary skeleton and determine the pooled global representation."
    },
    {
      id: "q3",
      title: "CenterPoint Keypoint Detection",
      question: "Why does CenterPoint avoid the sharp recall drop that fixed axis-aligned 3D anchors experience when an elongated vehicle rotates to `45` degrees?",
      options: [
        "Its circular Gaussian center heatmap peak stays `100%` invariant to vehicle yaw while a separate head regresses smooth continuous $(\\sin\\theta, \\cos\\theta)$ orientation.",
        "It rotates the entire LiDAR sensor mechanically to match every vehicle's heading.",
        "It replaces bounding boxes with 1D row-max and column-max projections.",
        "It expands every anchor box until its IoU reaches `1.0` at all angles."
      ],
      correctIndex: 0,
      hint: "Compare rotational symmetry of a circular centroid peak against a fixed elongated rectangle.",
      explanation: "An elongated fixed anchor loses over half its overlap by `45` degrees. CenterPoint localizes the vehicle's rotation-invariant center peak first and regresses continuous $(\\sin\\theta, \\cos\\theta)$ heading cleanly."
    },
    {
      id: "q4",
      title: "BoxInst Weak Mask Supervision",
      question: "Without any pixel-level mask annotations, what exact ground-truth constraint can BoxInst derive directly from a tight 2D bounding box?",
      options: [
        "Exact 3D surface normals for every pixel inside the box.",
        "Exact stereo baseline and focal length for the camera.",
        "Exact foreground labels for all four interior corners of the box.",
        "Exact 1D horizontal row-max and vertical column-max projection masks showing which rows and columns contain at least one foreground pixel."
      ],
      correctIndex: 3,
      hint: "If a box is drawn tightly around an object, what must the maximum mask value along every row and column inside that box equal?",
      explanation: "Every row and column spanning a tight bounding box contains at least one foreground pixel, while rows and columns outside contain none, giving exact 1D max-projection supervision for MIL loss."
    },
    {
      id: "q5",
      title: "BoxInst Pairwise Affinity",
      question: "Why does training BoxInst with MIL projection loss alone (`Pairwise Smoothness = 0`) leave an L-shaped object stuck at the same `44.4%` IoU as filling the entire rectangular box?",
      options: [
        "Because projection loss deletes all foreground pixels inside the L-shape.",
        "Because filling empty background corners still satisfies every row-max and column-max slice (`max = 1`), leaving corners unconstrained without color-affinity smoothness.",
        "Because MIL loss requires at least `16` points in a PointNet critical skeleton.",
        "Because setting pairwise smoothness to zero disables the bounding box coordinates."
      ],
      correctIndex: 1,
      hint: "Check whether setting an empty corner pixel to `1` violates `max_c M = 1` or `max_r M = 1` inside a tight box.",
      explanation: "Row and column maxima equal `1` whether an empty corner pixel is `0` or `1`. Pairwise color-affinity regularization is needed to propagate background confidence across uniform pixels and clear the empty corners."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Group Symmetry and Permutation Invariance on Point Sets",
      category: "theory",
      markdown: "A point cloud of $N$ 3D coordinates is mathematically an element of the quotient space $(\\mathbb{R}^3)^N / S_N$, where $S_N$ is the symmetric group of all $N!$ row permutations. Any network $f$ processing raw clouds must satisfy $f(x_{\\pi(1)}, \\dots, x_{\\pi(N)}) = f(x_1, \\dots, x_N)$ for every $\\pi \\in S_N$. Standard flattened MLPs break this symmetry completely, forcing sample complexity to scale combinatorially if the model tries to memorize arbitrary scan orders via data augmentation.",
      formula: "f\\!\\left(\\{x_{\\pi(1)}, \\dots, x_{\\pi(N)}\\}\\right) = f\\!\\left(\\{x_1, \\dots, x_N\\}\\right) \\quad \\forall \\pi \\in S_N",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "PointNet Universal Approximation Theorem and Critical Point Bounds",
      category: "architecture",
      markdown: "Qi et al. (2017) proved that any continuous set function with respect to the Hausdorff metric can be approximated arbitrarily closely by $\\gamma(\\max_{i=1..N} h(x_i))$ given a sufficiently wide bottleneck dimension $K$. Crucially, the proof guarantees a finite critical point subset $C_S \\subseteq S$ with $|C_S| \\le K$ and an upper-bound shape $N_S$ such that any point cloud $T$ satisfying $C_S \\subseteq T \\subseteq N_S$ yields the exact same pooled output, explaining both PointNet's robustness to point dropout and its inability to capture fine local geometry without hierarchical grouping.",
      formula: "C_S \\subseteq T \\subseteq N_S \\implies \\max_{x \\in T} h(x) = \\max_{x \\in S} h(x), \\qquad |C_S| \\le K",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "CenterPoint Anchor-Free 3D Detection and Velocity Heads",
      category: "architecture",
      markdown: "Yin, Zhou, and Krahenbuhl (2021) build CenterPoint atop a sparse 3D voxel encoder (VoxelNet or PointPillars) collapsed to BEV. Stage one predicts a per-class keypoint heatmap trained with penalty-reduced focal loss around isotropic Gaussian peaks, then extracts local maxima to regress sub-voxel center offset, 3D dimensions $(l, w, h)$, height $z$, continuous heading $(\\sin\\theta, \\cos\\theta)$, and BEV velocity $(v_x, v_y)$ for fast closest-point tracking without rotated anchor enumeration.",
      formula: "\\hat{Y}_{x,y,c} = \\exp\\!\\left(-\\frac{(x - \\tilde{p}_x)^2 + (y - \\tilde{p}_y)^2}{2\\sigma_p^2}\\right), \\qquad \\hat{\\theta} = \\operatorname{atan2}(\\widehat{\\sin\\theta}, \\widehat{\\cos\\theta})",
      citations: ["yin2021centerpoint", "graham2018submanifold"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "BoxInst Weakly Supervised Projection and Color-Affinity Losses",
      category: "theory",
      markdown: "Tian et al. (2021) replace pixel-mask supervision inside CondInst with two box-only losses. The projection loss applies Dice loss between the predicted mask's 1D row-max / column-max projections and the ground-truth box projections, enforcing tight span coverage. The pairwise affinity loss supervises undirected edges $(p, q)$ in a $3 \\times 3$ dilated neighborhood whose LAB color similarity $S_e = \\exp(-\\|c_p - c_q\\|_2 / \\theta)$ exceeds a high-confidence threshold $\\tau$, pushing similar-colored neighbors to agree on foreground/background probabilities.",
      formula: "\\mathcal{L}_{\\text{BoxInst}} = \\mathcal{L}_{\\text{proj}} + \\lambda\\,\\mathcal{L}_{\\text{pair}}, \\qquad S_e = \\exp\\!\\left(-\\frac{\\|c_p - c_q\\|_2}{\\theta}\\right)",
      citations: ["tian2021boxinst", "boykov2001graphcuts"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Max vs Sum vs Mean Pooling in Deep Sets Architectures",
      category: "theory",
      markdown: "Any commutative pooling operator preserves permutation invariance, yet max, sum, and mean encode different inductive biases. Elementwise sum pooling (Deep Sets) is strictly injective over multisets and captures point density/counts, whereas elementwise max pooling (PointNet) is invariant to duplicated points and focuses purely on the outer geometric envelope (the critical skeleton), making it resilient to LiDAR sampling density variation across distance.",
      formula: "g_{\\text{max}}(S) = \\max_{x \\in S} \\phi(x) \\quad \\text{vs} \\quad g_{\\text{sum}}(S) = \\sum_{x \\in S} \\phi(x)",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-bridge-v6-2",
      slideId: "bridge-v6-2",
      title: "PointPillars and Sparse Voxel Scatter onto BEV Grids",
      category: "systems",
      markdown: "To feed unordered LiDAR sets into fast 2D CNN or CenterPoint BEV heads, PointPillars groups raw points into vertical columns (pillars), applies a lightweight PointNet inside each non-empty pillar to obtain one fixed-size feature vector per pillar, and scatters those features back onto a 2D BEV pseudo-image. This hybrid design avoids expensive 3D dense convolutions while preserving exact permutation invariance inside every spatial cell.",
      formula: "F_{\\text{BEV}}(u, v) = \\max_{p_i \\in \\text{pillar}(u, v)} \\phi\\!\\left(p_i - \\bar{p}_{u,v}\\right)",
      citations: ["qi2017pointnet", "yin2021centerpoint"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Rotated 2D/3D IoU Geometry and Second-Stage Refinement",
      category: "systems",
      markdown: "Computing exact IoU between two rotated rectangles requires polygon intersection (Sutherland-Hodgman clipping), and for a `4.4 m x 1.8 m` car rotated by `45` degrees against a `0`-degree anchor, intersection area drops to `~41%` of union area. CenterPoint eliminates first-stage anchor IoU cliffs completely and optionally adds a fast second stage that pools BEV features from the predicted box's center and four face midpoints to refine 3D dimensions and confidence scores.",
      formula: "\\text{IoU}_{\\text{rot}}(\\theta) = \\frac{\\text{Area}(B_0 \\cap B_\\theta)}{2 \\, L W - \\text{Area}(B_0 \\cap B_\\theta)}",
      citations: ["yin2021centerpoint"]
    },
    {
      id: "dd-bridge-v6-3",
      slideId: "bridge-v6-3",
      title: "Multiple Instance Learning (MIL) Bags Along Image Rows and Columns",
      category: "theory",
      markdown: "In Multiple Instance Learning, labels are known only for *bags* of instances: a bag is positive if at least one instance inside it is positive, and negative only if every instance inside it is negative. For a tight bounding box, every row and column crossing the box forms a positive bag (containing at least one object pixel), while rows and columns outside form negative bags (all zeros). Max-pooling along rows and columns translates this bag constraint directly into differentiable per-pixel gradients.",
      formula: "y_{\\text{bag}} = \\max_{i \\in \\text{bag}} y_i \\in \\{0, 1\\}",
      citations: ["tian2021boxinst"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "LAB Color Space Affinity vs Potts CRF Regularization",
      category: "systems",
      markdown: "BoxInst computes color similarity in perceptually uniform CIE LAB space rather than raw RGB so lighting shadows cause smaller false jumps, and applies pairwise loss only on high-confidence edges exceeding similarity threshold $\\tau$ (avoiding noisy penalties across true boundaries). Structurally, this pairwise objective acts as a differentiable training-time cousin of the bilateral Potts CRF energy from Lab V.2, achieving `~90%` of fully supervised Mask R-CNN AP using bounding boxes alone.",
      formula: "\\mathcal{L}_{\\text{pair}} = -\\frac{1}{N_{\\text{pos}}} \\sum_{e=(p,q)} \\mathbb{I}[S_e \\ge \\tau] \\log\\!\\left(M_p M_q + (1 - M_p)(1 - M_q)\\right)",
      citations: ["tian2021boxinst", "boykov2001graphcuts"]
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
