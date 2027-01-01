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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: PointNet, CenterPoint & BoxInst",
      body: "Reading ten scattered marble coordinates from a notebook bottom-to-top describes the exact same physical layout, yet a standard neural network treats it as a brand-new object. In this lab, you will explore how **PointNet** achieves exact permutation invariance on unordered 3D point clouds, how **CenterPoint** eliminates orientation overlap cliffs on rotated vehicles, and how **BoxInst** learns crisp pixel masks from cheap 2D bounding boxes alone.",
      callout: "Compare order-sensitive MLPs against PointNet symmetric max-pooling, eliminate anchor yaw IoU cliffs with CenterPoint heatmaps, and train BoxInst masks from bounding boxes alone.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Set Geometry",
      title: "Why Raw Point Clouds Break Standard MLPs",
      body: "A 3D LiDAR **point cloud** is an **unordered set** $\\{x_1, \\dots, x_N\\}$ whose $N!$ row orderings $\\pi \\in S_N$ represent one identical surface. Any valid set encoder must satisfy **permutation invariance**: $f(x_{\\pi(1)}, \\dots, x_{\\pi(N)}) = f(x_1, \\dots, x_N)$. Try the naive approach first: flatten all rows into a standard Multi-Layer Perceptron (MLP). Because each weight column binds to a fixed row slot, simply shuffling the arrival list scrambles the output into **permutation drift**, a **network architecture artifact** rather than real object motion.\n\nOn the left panel, `10` blue points form an L-bracket labeled `0` through `9` along a faint arrival path, with orange rings marking winning critical points. On the right panel, shuffling those exact points into **Shuffle A** pushes red **Flattened MLP Drift** to `0.561`, while green **PointNet Symmetric Drift** holds strictly at `0.000`. Next, we build the symmetric decomposition that guarantees zero drift.",
      callout: "Unordered point sets demand $f(\\{x_{\\pi(i)}\\}) = f(\\{x_i\\})$ for all $\\pi \\in S_N$, whereas flattened MLPs tie weights to row slots.",
      presetPatch: { view: "pointnet", permuteOrder: 4, numPoints: 10 }
    },
    {
      id: "intro-2",
      kicker: "Symmetric Aggregation",
      title: "PointNet Max-Pooling Extracts a Critical Skeleton",
      body: "Slide 1 showed that binding weights to fixed row slots makes flattened MLPs scramble predictions whenever points arrive in a new order. How do we make a neural network completely blind to arrival order? Apply one shared per-point encoder $\\phi$ to every point independently, combine all outputs with an order-blind symmetric operation like channelwise `max`, and feed that global summary into a final MLP $\\rho$: $f(\\{x_1, \\dots, x_N\\}) = \\rho(\\max_{i=1..N} \\phi(x_i))$. **PointNet** and **Deep Sets** build on this exact symmetric decomposition.\n\nQuick gut check: because $\\max(a, b) = \\max(b, a)$, shuffling all $N!$ row orderings produces bit-for-bit identical output (`0.000` drift). Elementwise max-pooling also reveals a striking geometric fact: only the sparse **critical-point skeleton** winning channelwise maxima actually affects the pooled vector.\n\nOn the left panel, just `3` out of `12` points ringed in orange lock PointNet drift to `0.000` on Reversed order while red MLP drift jumps to `0.667`. The honest tradeoff is that one global max pool drops fine local neighborhood geometry, which hierarchical PointNet++ restores. Next, we turn point features into oriented 3D vehicle boxes.",
      callout: "Shared weights $\\phi$ plus commutative max-pooling guarantee zero drift across all $N!$ orderings and expose a sparse critical skeleton.",
      presetPatch: { view: "pointnet", permuteOrder: 1, numPoints: 12 }
    },
    {
      id: "intro-3",
      kicker: "Anchor-Free 3D",
      title: "CenterPoint Eliminates Orientation IoU Cliffs",
      body: "Slides 1 and 2 encoded unordered LiDAR sets cleanly. Scattering those features onto a top-down BEV grid ([Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion)) brings a new geometric headache: elongated `4.4 m x 1.8 m` cars can point at any compass heading $\\theta$. Comparing a rotated sedan against fixed axis-aligned **anchor boxes** creates a steep **orientation IoU cliff**: overlap plunges from `100%` at `0` deg to `73%` at `15` deg, `55%` at `30` deg, `41%` at `45` deg, and `26%` at `90` deg, dropping below standard `0.50` to `0.70` matching cutoffs.\n\n**CenterPoint** throws out rectangular anchors completely. First, it finds each car's center via an **isotropic** (round, direction-blind) Gaussian heatmap peak: $\\hat{H}_{x,y} = \\exp(-((x - c_x)^2 + (y - c_y)^2)/(2\\sigma^2))$. Quick gut check: rotating the car by `45` or `90` degrees leaves its center point untouched, keeping peak score flat at `100%`. Second, it regresses continuous $(\\sin\\theta, \\cos\\theta)$ and recovers heading via $\\hat{\\theta} = \\operatorname{atan2}(\\widehat{\\sin\\theta}, \\widehat{\\cos\\theta})$, avoiding the artificial $0^\\circ/360^\\circ$ wrap jump.\n\nOn the left $7 \\times 7$ BEV grid, the purple circular heatmap locks onto the centroid regardless of yaw. On the right curves, red **Anchor IoU** collapses past `45` deg while green **CenterPeak** stays flat at `100%`. Next, we learn crisp pixel masks using only cheap 2D bounding boxes.",
      callout: "Isotropic center peaks $\\hat{H}_{x,y}$ plus $(\\sin\\theta, \\cos\\theta)$ heading remove rotated-anchor overlap cliffs and angle wrap jumps.",
      presetPatch: { view: "centerpoint", boxYawDeg: 45 }
    },
    {
      id: "intro-4",
      kicker: "Weak Supervision",
      title: "BoxInst Learns Instance Masks from Bounding Boxes",
      body: "Slides 1 through 3 detected oriented 3D boxes, yet robot grasping and lane planners often need pixel-level silhouettes whose manual polygon labeling costs `~10x` more than drawing tight 2D rectangles. **BoxInst** trains crisp instance masks from bounding boxes alone using two weakly supervised terms.\n\nFirst, a 1D row-max and column-max **Multiple Instance Learning (MIL) projection loss**, $\\mathcal{L}_{\\text{proj}} = \\mathcal{L}_{\\text{MIL}}(\\max_c M, \\tilde{b}_y) + \\mathcal{L}_{\\text{MIL}}(\\max_r M, \\tilde{b}_x)$, insists that every row and column crossing the tight box contains at least one foreground pixel. Quick gut check: for a hollow L-shape, filling the entire rectangle still hits `max = 1` on every row and column, leaving empty corners filled at naive **Box-Fill IoU** (`44.4%`). Second, **pairwise color-affinity smoothness**, $\\mathcal{L}_{\\text{pair}} = \\sum_{(p,q)} w_{pq}(M_p - M_q)^2$ (echoing bilateral Potts edges in [Lab V.2](#lab=potts-mask-sam-temporal-memory)), links matching background pixels across the box border to carve out those empty corners.\n\nOn the left $8 \\times 8$ mask grid, an orange dashed `6x6` tight box wraps a green-outlined `16`-pixel L-silhouette beside green 1D row-max and column-max strips. With color-affinity active, empty corners drain cleanly and green **BoxInst IoU** climbs to `100.0%`. Next, you will put all three architectures to the test directly.",
      callout: "BoxInst pairs tight-box 1D max-projection MIL with color-affinity smoothness to recover crisp masks without pixel labels.",
      presetPatch: { view: "boxinst", milSmoothWeight: 0.45 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Falsify Order Indifference in Flattened Point-Cloud MLPs",
      body: "Slides 1 and 2 contrasted slot-dependent flattened MLPs against PointNet's symmetric max-pooling $f(\\{x_i\\}) = \\rho(\\max_i \\phi(x_i))$. On the left panel, `10` blue points form an L-bracket labeled `0` through `9`, with orange rings marking the `3` critical points winning elementwise max-pooling. Starting in **Canonical** order (`0`), both red **Flattened MLP Drift** and green **PointNet Symmetric Drift** read `0.000` on the right bar chart.\n\nA student sees both bars at zero and argues that because both networks receive the exact same `10` $(x, y)$ coordinates of the L-bracket, changing only the arrival ordering of those points cannot change either network's output. Test that claim in the PointNet Sets view by probing a non-canonical arrival order and comparing how both architectures react.",
      tryPrompt: "Falsify the student's claim in the PointNet Sets view by testing a non-canonical ordering of the exact same L-bracket points and comparing both drift bars.",
      presetPatch: { view: "pointnet", permuteOrder: 0, numPoints: 10 },
      visibleControls: ["view", "permuteOrder", "numPoints"],
      focusHandles: ["sim-handle"],
      takeaway: "Shared per-point embeddings $\\phi$ composed with commutative max-pooling guarantee zero output drift across all $N!$ point-cloud orderings.",
      whyExplanation: "You just refuted the order-indifference claim and exposed slot-dependent permutation drift (an architecture artifact). In a flattened linear layer $Wx$, reordering input rows multiplies identical $(x, y)$ coordinates by completely different weight columns, producing large spurious drift (up to `3.045` on Reversed order for `10` points). PointNet applies identical shared weights $\\phi$ to every point independently and aggregates via commutative channelwise `max`, locking PointNet drift strictly at `0.000` across all permutations. The tradeoff is losing local k-NN neighborhood geometry unless hierarchical grouping (PointNet++) is added.",
      goal: {
        prompt: "Falsify the order-indifference claim by triggering nonzero Flattened MLP Drift while PointNet Drift remains `0.000`.",
        hint: "In a flattened linear layer $Wx$, what happens when row `0` and row `9` swap slots compared to $\\rho(\\max_i \\phi(x_i))$?",
        check: (sim: LabV6Sim) => sim.view === "pointnet" && sim.permuteOrder >= 1,
        progressText: (sim: LabV6Sim) => `Order = ${ORDER_NAMES[sim.permuteOrder]}`
      },
      formalization: {
        label: "PointNet / Deep Sets Symmetric Decomposition",
        formula: "f(\\{x_1, \\dots, x_N\\}) = \\rho\\!\\left(\\max_{i=1,\\dots,N} \\phi(x_i)\\right)",
        citations: ["qi2017pointnet"]
      },
      microCheck: {
        question: "Suppose a LiDAR scan drops `4` interior points from the `10`-point L-bracket, leaving all `3` orange-ringed critical points intact. A teammate claims PointNet's global pooled vector must shift by roughly `40%` because `40%` of the cloud vanished. What is the flaw in their claim?",
        options: [
          "PointNet interpolates missing points linearly before running $\\phi$.",
          "Because channelwise max-pooling depends strictly on the critical points achieving the maximum in each feature channel, deleting non-critical points leaves $\\max_i \\phi(x_i)$ completely unchanged (`0.000` drift).",
          "PointNet normalizes by point count $N$, so deleting `4` points increases the pooled vector by `1.67x`.",
          "Deleting interior points changes the arrival indices of the remaining points, scrambling $\\rho$."
        ],
        correctIndex: 1,
        hint: "If $x_j$ is not the argmax of any channel in $\\max_{i} \\phi(x_i)$, does removing $x_j$ change the maximum value?",
        explanation: "Elementwise max-pooling discards every non-winning response in each channel. Any point cloud $T$ satisfying $C_S \\subseteq T \\subseteq N_S$ around the critical skeleton $C_S$ yields the exact same pooled feature, explaining PointNet's robustness to sparse LiDAR dropout."
      }
    },
    {
      id: "step-2",
      title: "Falsify Axis-Aligned Anchor Robustness Under Yaw",
      body: "Step 1 guaranteed permutation-invariant point features; now in the **CenterPoint 3D** view, the left $7 \\times 7$ BEV grid compares a red dashed `0`-degree axis-aligned anchor against a green solid `4.4 m x 1.8 m` sedan turned slightly to `5` degrees (`89%` Anchor IoU), centered atop a purple isotropic Gaussian center peak (`100%` CenterPeak).\n\nA perception intern inspects that strong `89%` overlap at `5` degrees and conjectures that a single axis-aligned anchor stays above the `50%` positive-matching threshold across moderate-to-oblique headings without needing rotated templates or keypoint heads. Falsify that conjecture in CenterPoint 3D view by finding an oblique heading regime where fixed Anchor IoU plunges below `45%` while CenterPeak holds flat at `100%`.",
      tryPrompt: "Falsify the single-anchor conjecture in the CenterPoint 3D view by reaching an oblique vehicle heading where Anchor IoU drops below `45%` while CenterPeak stays at `100%`.",
      presetPatch: { view: "centerpoint", boxYawDeg: 5 },
      bridgePages: [
        {
          id: "bridge-v6-2",
          kicker: "From Points to Objects",
          title: "Detecting Oriented 3D Vehicles Without Axis-Aligned Anchors",
          body: "Step 1 extracted permutation-invariant features from unordered LiDAR sets, which detectors scatter onto a top-down BEV grid. Elongated vehicles pointing at arbitrary compass headings immediately break fixed axis-aligned anchors, while enumerating dense rotated anchors at every cell wastes compute and quantizes orientation coarsely.\n\n**CenterPoint** detects rotation-invariant circular Gaussian center peaks $\\hat{H}_{x,y}$ and regresses smooth continuous $(\\sin\\theta, \\cos\\theta)$ heading. Next, you will test whether a single fixed anchor survives oblique vehicle rotations compared against a center heatmap.",
          callout: "CenterPoint replaces discrete rotated anchors with an isotropic center heatmap and continuous $(\\sin\\theta, \\cos\\theta)$ regression."
        }
      ],
      visibleControls: ["view", "boxYawDeg"],
      focusHandles: ["sim-handle"],
      takeaway: "Elongated vehicles suffer sharp fixed-anchor IoU cliffs at oblique headings, whereas isotropic CenterPoint heatmaps stay `100%` rotation-invariant.",
      whyExplanation: "You just refuted the single-anchor conjecture and hit the orientation IoU cliff. Because a `4.4 m x 1.8 m` sedan has a `2.44:1` aspect ratio, rotating it to `45` degrees leaves only `41%` polygon intersection over union with a `0`-degree anchor (`26%` at `90` degrees), dropping true vehicles below standard `0.50` to `0.70` positive-match thresholds. CenterPoint's circular Gaussian target $\\hat{H}_{x,y} = \\exp(-\\|p - c\\|^2/(2\\sigma^2))$ depends purely on centroid distance, holding CenterPeak at `100%` across every heading while $(\\sin\\theta, \\cos\\theta)$ regression removes $0^\\circ/360^\\circ$ wrap cliffs.",
      goal: {
        prompt: "Falsify the single-anchor conjecture by finding an oblique vehicle heading where fixed Anchor IoU falls below `45%` while CenterPeak stays at `100%`.",
        hint: "For a `4.4 m x 1.8 m` rectangle compared against a `0`-degree anchor, why does shared overlap plummet as yaw turns away from the grid axes while $\\hat{H}_{x,y}$ remains invariant?",
        check: (sim: LabV6Sim) => sim.view === "centerpoint" && sim.boxYawDeg >= 45,
        progressText: (sim: LabV6Sim) => `Box Yaw = ${sim.boxYawDeg} deg`
      },
      formalization: {
        label: "CenterPoint Heatmap Target & Continuous Yaw",
        formula: "\\hat{H}_{x,y} = \\exp\\!\\left(-\\frac{(x-c_x)^2 + (y-c_y)^2}{2\\sigma^2}\\right), \\qquad \\hat{\\theta} = \\operatorname{atan2}(\\widehat{\\sin\\theta}, \\widehat{\\cos\\theta})",
        citations: ["yin2021centerpoint"]
      },
      microCheck: {
        question: "Suppose CenterPoint instead regressed a single scalar yaw angle $\\theta \\in [0^\\circ, 360^\\circ)$ with L2 loss. A car points at true heading `1°` while the network predicts `359°` (just `2°` off physically). Why does scalar L2 regression misbehave here while $(\\sin\\theta, \\cos\\theta)$ regression handles it smoothly?",
        options: [
          "Scalar L2 sees a massive `358°` numeric error and pushes the prediction backward through `180°`, whereas $(\\sin\\theta, \\cos\\theta)$ places `1°` and `359°` right next to each other on the unit circle $S^1$.",
          "Scalar yaw angles cannot be differentiated inside BEV convolutional heads.",
          "The $\\operatorname{atan2}$ function restricts vehicle headings strictly to `[0°, 90°]`.",
          "Regressing two channels eliminates the need to predict box length and width."
        ],
        correctIndex: 0,
        hint: "How does numeric gap $|359 - 1|$ on `[0, 360)` compare to Euclidean distance $\\|(\\cos 359^\\circ, \\sin 359^\\circ) - (\\cos 1^\\circ, \\sin 1^\\circ)\\|_2$ on the unit circle?",
        explanation: "Wrapping `[0°, 360°)` creates an artificial `358°` discontinuity between `359°` and `1°`. Embedding heading as $(\\sin\\theta, \\cos\\theta)$ on $S^1$ makes distance smooth everywhere, with $\\operatorname{atan2}$ recovering the angle cleanly."
      }
    },
    {
      id: "step-3",
      title: "Falsify Projection-Only Mask Recovery in BoxInst",
      body: "Step 2 localized oriented boxes cleanly; now in the **BoxInst MIL** view, the left $8 \\times 8$ mask grid wraps a green-outlined `16`-pixel L-silhouette inside an orange dashed `6x6` tight bounding box, flanked by green 1D row-max and column-max strips. At the starting zero smoothness setting (`0.00`), every row and column projection matches `100%`, yet blue probability fills empty box corners, pinning **BoxInst IoU** at naive **Box-Fill IoU** (`44.4%`, `Pair Loss = 5.70`).\n\nAn annotator inspects the perfect green row and column strips and claims that matching every tight-box 1D max-projection already uniquely pins down the L-silhouette without any image appearance cue. Falsify that claim by finding a regularization regime that carves out the empty background corners and lifts BoxInst IoU cleanly above naive Box-Fill toward `100%`.",
      tryPrompt: "Falsify the projection-only claim in the BoxInst MIL view by finding a regularization regime that clears empty box corners and lifts BoxInst IoU cleanly above naive Box-Fill.",
      presetPatch: { view: "boxinst", milSmoothWeight: 0.0 },
      bridgePages: [
        {
          id: "bridge-v6-3",
          kicker: "Weak Mask Supervision",
          title: "Turning Cheap 2D Bounding Boxes into Pixel-Level Segmentation Masks",
          body: "Step 2 detected oriented boxes cleanly, yet grasping and obstacle avoidance still benefit from pixel-level silhouettes without paying `10x` for manual polygon labels. **BoxInst** replaces pixel masks with two weakly supervised box losses: 1D row-max and column-max **MIL projection loss** $\\mathcal{L}_{\\text{proj}}$ and **pairwise color-affinity loss** $\\mathcal{L}_{\\text{pair}} = \\sum_{(p,q)} w_{pq}(M_p - M_q)^2$.\n\nNext, you will test whether satisfying 1D max-projection constraints alone recovers a non-rectangular L-silhouette or what extra constraint clears empty box corners.",
          callout: "Projection MIL constrains bounding extent while pairwise color affinity clears empty background corners."
        }
      ],
      visibleControls: ["view", "milSmoothWeight"],
      focusHandles: ["sim-handle"],
      takeaway: "Projection MIL alone leaves empty corners unconstrained (`max = 1`); pairing it with color-affinity smoothness recovers crisp silhouettes from boxes alone.",
      whyExplanation: "You just refuted the projection-only claim and saw why BoxInst requires both losses together. Every row and column crossing the `6x6` tight box already contains a real foreground pixel of the L-shape, so setting empty corner pixels to `1` or `0` produces the exact same `max = 1` projection and zero $\\mathcal{L}_{\\text{proj}}$, trapping IoU at `16/36 = 44.4%`. Activating color-affinity smoothness ($\\ge 0.50$) links uniform-colored background pixels across the box border via $w_{pq}(M_p - M_q)^2$, propagating zeros into the empty corners and lifting BoxInst IoU to `100.0%`. The honest failure mode is camouflage: if background and foreground share identical LAB color, affinity cannot separate them.",
      goal: {
        prompt: "Falsify the projection-only claim by clearing empty box corners so BoxInst IoU climbs cleanly above naive Box-Fill (`44.4%`).",
        hint: "If an empty corner pixel inside a tight box flips from `1` to `0`, do the row-max or column-max projections change, and which loss term couples that corner to matching outside background pixels?",
        check: (sim: LabV6Sim) => sim.view === "boxinst" && sim.milSmoothWeight >= 0.5,
        progressText: (sim: LabV6Sim) => `Pairwise Smoothness = ${sim.milSmoothWeight.toFixed(2)}`
      },
      formalization: {
        label: "BoxInst Projection MIL & Pairwise Affinity Loss",
        formula: "\\mathcal{L}_{\\text{proj}} = \\mathcal{L}_{\\text{MIL}}(\\max_c M, \\tilde{b}_y) + \\mathcal{L}_{\\text{MIL}}(\\max_r M, \\tilde{b}_x), \\qquad \\mathcal{L}_{\\text{pair}} = \\sum_{(p,q)} w_{pq}\\,(M_p - M_q)^2",
        citations: ["tian2021boxinst"]
      },
      microCheck: {
        question: "BoxInst achieves `~90%` of fully supervised Mask R-CNN accuracy on bright objects, yet fails badly when segmenting a matte-black car parked over a dark asphalt shadow. Which component of BoxInst breaks in that camouflage regime?",
        options: [
          "The 1D row-max and column-max MIL projection loss stops firing on dark bounding boxes.",
          "Pairwise LAB color affinity $S_e = \\exp(-\\|c_p - c_q\\|_2 / \\theta)$ stays high across the true car-shadow boundary because their colors match closely, causing smoothness to bleed foreground into empty corners or erode the car.",
          "Bounding-box annotations cannot be drawn tightly around dark vehicles.",
          "Max-pooling along rows becomes non-differentiable whenever pixel intensity is low."
        ],
        correctIndex: 1,
        hint: "What does color similarity $S_e = \\exp(-\\|c_p - c_q\\|_2/\\theta)$ evaluate to when a foreground car pixel and an adjacent shadow pixel have almost identical LAB colors?",
        explanation: "Pairwise color affinity assumes high-similarity neighbors share the same label. Under color camouflage ($\\|c_p - c_q\\|_2 \\approx 0$), high $S_e$ spans the true object border, letting the mask bleed across the boundary."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Max-Pooling vs Sum-Pooling Under LiDAR Density Shift",
      question: "A distant pedestrian returns `12` LiDAR points while an identical nearby pedestrian returns `120` points densely sampling the same outer body silhouette. Compare how Deep Sets **sum-pooling** ($\\sum_i \\phi(x_i)$) versus PointNet **max-pooling** ($\\max_i \\phi(x_i)$) responds to that `10x` point-density jump.",
      options: [
        "Both sum-pooling and max-pooling stay strictly invariant to duplicating points along the same surface.",
        "Sum-pooling scales up roughly `10x` with point count (sensitive to sampling density), whereas max-pooling retains only channelwise envelope maxima and remains largely invariant to duplicated interior points.",
        "Max-pooling breaks permutation invariance when point count $N$ increases from `12` to `120`.",
        "Sum-pooling drops `108` points automatically to match the `12`-point critical skeleton."
      ],
      correctIndex: 1,
      hint: "When the same point $x$ is observed ten times, how does $\\sum_{i=1}^{10} \\phi(x)$ differ from $\\max_{i=1..10} \\phi(x)$?",
      explanation: "Sum-pooling is multiset-injective and grows linearly with point density, whereas elementwise max-pooling is idempotent ($\\max(a, a) = a$), focusing on the outer critical skeleton and staying resilient to varying LiDAR scan density."
    },
    {
      id: "q2",
      title: "Upper Bound on PointNet's Critical Point Skeleton",
      question: "A PointNet encoder maps each 3D point $x_i$ into a $K = 1024$-dimensional embedding $\\phi(x_i) \\in \\mathbb{R}^{1024}$ before channelwise max-pooling over $N = 10,000$ input points. What is the maximum possible number of distinct points in the critical point set $C_S$?",
      options: [
        "All `10,000` points must belong to $C_S$ whenever the cloud has no duplicate coordinates.",
        "Exactly `3` points, because points live in 3D Euclidean space $\\mathbb{R}^3$.",
        "At most $K = 1024$ points, because each of the $K$ feature channels selects at most one winning point in $\\max_{i=1..N} \\phi_k(x_i)$.",
        "At most $\\log_2(10,000) \\approx 14$ points due to hierarchical downsampling."
      ],
      correctIndex: 2,
      hint: "How many independent scalar maxima are computed across a $K$-dimensional embedding $\\phi(x_i) \\in \\mathbb{R}^K$?",
      explanation: "Each of the $K = 1024$ output channels has one maximum value attained by one input point (and some points win multiple channels), strictly bounding $|C_S| \\le K = 1024$ regardless of how large $N$ is."
    },
    {
      id: "q3",
      title: "Aspect Ratio and the CenterPoint Orientation Cliff",
      question: "A `10 m x 2.5 m` semi-truck (`4:1` aspect ratio) and a `2 m x 2 m` square pallet (`1:1` aspect ratio) both rotate `45` degrees away from a `0`-degree axis-aligned anchor of matching dimensions. How do their fixed-anchor IoU drops compare, and how does CenterPoint's heatmap respond to both?",
      options: [
        "The elongated `4:1` truck suffers a far steeper anchor IoU cliff than the square pallet (`~28%` vs `~71%`), whereas CenterPoint's isotropic Gaussian peak stays `100%` invariant for both.",
        "Both suffer the exact same `41%` anchor IoU at `45` degrees because IoU depends only on yaw angle.",
        "The square pallet suffers a steeper anchor IoU drop because its corners sit farther from the centroid.",
        "CenterPoint's circular Gaussian peak drops to `28%` on the `4:1` truck because trucks are non-circular."
      ],
      correctIndex: 0,
      hint: "At `45°` rotation, how does the overlap of two crossed `4:1` rectangles compare to two crossed `1:1` squares, and what happens to $\\hat{H}_{x,y}$ at centroid $(c_x, c_y)$?",
      explanation: "Higher aspect ratio amplifies fixed-anchor overlap loss under rotation (`4:1` drops below `0.30` IoU at `45°`). CenterPoint evaluates an isotropic peak at the centroid $(c_x, c_y)$, staying `100%` invariant to both aspect ratio and yaw."
    },
    {
      id: "q4",
      title: "MIL Positive vs Negative Row/Column Bags in BoxInst",
      question: "An `8 x 8` image contains a tight `6 x 6` bounding box spanning rows `1..6` and columns `1..6`, leaving rows `0` and `7` outside the box. What exact Multiple Instance Learning (MIL) bag targets does BoxInst derive for row `3` versus row `0`?",
      options: [
        "Every single pixel in row `3` must equal `1`, and every pixel in row `0` must equal `0`.",
        "The average of row `3` must equal `0.50`, and the average of row `0` must equal `0.00`.",
        "Row `3` has no supervision because the object might not fill all `6` columns.",
        "Row `3` is a positive bag requiring $\\max_c M_{3,c} = 1$ (at least one foreground pixel), whereas row `0` is a negative bag requiring $\\max_c M_{0,c} = 0$ (every pixel in row `0` must be `0`)."
      ],
      correctIndex: 3,
      hint: "If a bounding box is tight around the object, what does $\\max_c M_{r,c} = 1$ versus $\\max_c M_{r,c} = 0$ imply for the pixels in row $r$?",
      explanation: "In MIL, a positive bag (`max = 1`) requires *at least one* foreground pixel along the row, while a negative bag outside the box (`max = 0`) forces *every* pixel in that row to zero."
    },
    {
      id: "q5",
      title: "Connecting BoxInst Pairwise Affinity to Lab V.2 Potts CRFs",
      question: "Why does BoxInst's pairwise color-affinity loss $\\mathcal{L}_{\\text{pair}}$ succeed in carving out the `20` empty background pixels inside a tight `6 x 6` box around a `16`-pixel L-shape even though $\\mathcal{L}_{\\text{proj}}$ alone stalls at `44.4%` IoU?",
      options: [
        "Because $\\mathcal{L}_{\\text{pair}}$ replaces 1D row-max projections with 3D PointNet max-pooling.",
        "Because empty box corners share uniform color with outside negative-bag background pixels (`M = 0`), so high color affinity $w_{pq}$ propagates `0` probabilities inward across the box edge without violating any `max = 1` row/column projection.",
        "Because $\\mathcal{L}_{\\text{pair}}$ forces total foreground pixel area to equal exactly `25%` of the bounding box.",
        "Because $\\mathcal{L}_{\\text{pair}}$ disables gradients on all foreground pixels inside the L-shape."
      ],
      correctIndex: 1,
      hint: "Outside the box, negative-bag MIL pins background pixels to `0`; how does high color affinity $w_{pq}$ communicate that `0` label into matching empty corners inside the box?",
      explanation: "Negative-bag MIL fixes outside background pixels to `0`, while positive-bag MIL allows empty corners inside the box to be either `0` or `1`. High color affinity between matching background neighbors across the box border pulls empty corners down to `0` (echoing bilateral Potts smoothing in Lab V.2)."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Group Symmetry and Permutation Invariance on Point Sets",
      category: "theory",
      markdown: "A point cloud of $N$ 3D coordinates lives in the quotient space $(\\mathbb{R}^3)^N / S_N$, where $S_N$ is the symmetric group of all $N!$ row permutations. Any valid set network must satisfy $f(x_{\\pi(1)}, \\dots, x_{\\pi(N)}) = f(x_1, \\dots, x_N)$ for every $\\pi \\in S_N$. Flattening points into a standard MLP breaks $S_N$ symmetry completely, forcing sample complexity to grow combinatorially if the model tries to memorize arbitrary LiDAR scan orders via data augmentation instead of baking symmetry into the architecture.",
      formula: "f\\!\\left(\\{x_{\\pi(1)}, \\dots, x_{\\pi(N)}\\}\\right) = f\\!\\left(\\{x_1, \\dots, x_N\\}\\right) \\quad \\forall \\pi \\in S_N",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "PointNet Universal Approximation Theorem and Critical Point Bounds",
      category: "architecture",
      markdown: "Qi et al. (2017) proved that any continuous set function under the Hausdorff metric can be approximated arbitrarily closely by $\\gamma(\\max_{i=1..N} h(x_i))$ given a sufficiently wide bottleneck $K$. The proof constructs a finite critical subset $C_S \\subseteq S$ with $|C_S| \\le K$ and upper-bound shape $N_S$ such that every cloud $T$ with $C_S \\subseteq T \\subseteq N_S$ produces the identical pooled vector, proving both PointNet's stability under sparse point dropout and its inability to resolve fine local curvature without hierarchical PointNet++ grouping.",
      formula: "C_S \\subseteq T \\subseteq N_S \\implies \\max_{x \\in T} h(x) = \\max_{x \\in S} h(x), \\qquad |C_S| \\le K",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "CenterPoint Anchor-Free 3D Detection, Focal Loss, and Velocity Heads",
      category: "architecture",
      markdown: "Yin, Zhou, and Krahenbuhl (2021) place CenterPoint atop a sparse 3D voxel encoder (VoxelNet or PointPillars) projected to BEV. Stage one trains a per-class keypoint heatmap with penalty-reduced focal loss around isotropic Gaussian peaks, then extracts local maxima to regress sub-voxel center offset, 3D dimensions $(l, w, h)$, elevation $z$, continuous heading $(\\sin\\theta, \\cos\\theta)$, and BEV velocity $(v_x, v_y)$, replacing both rotated anchor enumeration and complex Kalman association with simple closest-point center tracking.",
      formula: "\\hat{Y}_{x,y,c} = \\exp\\!\\left(-\\frac{(x - \\tilde{p}_x)^2 + (y - \\tilde{p}_y)^2}{2\\sigma_p^2}\\right), \\qquad \\hat{\\theta} = \\operatorname{atan2}(\\widehat{\\sin\\theta}, \\widehat{\\cos\\theta})",
      citations: ["yin2021centerpoint", "graham2018submanifold"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "BoxInst Weakly Supervised Projection Dice and Color-Affinity Losses",
      category: "theory",
      markdown: "Tian et al. (2021) replace pixel-mask supervision inside CondInst with two box-only losses. The projection term applies Dice loss between 1D row-max / column-max mask projections and ground-truth tight-box projections, enforcing exact span without constraining interior corners. The pairwise term supervises undirected edges $(p, q)$ in a $3 \\times 3$ dilated neighborhood whose CIE LAB color similarity $S_e = \\exp(-\\|c_p - c_q\\|_2 / \\theta)$ exceeds threshold $\\tau$, propagating outside negative-bag zeros into matching empty box corners.",
      formula: "\\mathcal{L}_{\\text{BoxInst}} = \\mathcal{L}_{\\text{proj}} + \\lambda\\,\\mathcal{L}_{\\text{pair}}, \\qquad S_e = \\exp\\!\\left(-\\frac{\\|c_p - c_q\\|_2}{\\theta}\\right)",
      citations: ["tian2021boxinst", "boykov2001graphcuts"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Max vs Sum vs Mean Pooling Inductives in Deep Sets",
      category: "theory",
      markdown: "While max, sum, and mean pooling all guarantee $S_N$ permutation invariance, they encode sharply different geometric inductive biases. Sum pooling (Deep Sets) is strictly injective over multisets and tracks point cardinality/density, making it ideal for particle mass conservation yet sensitive to range-dependent LiDAR point dropout. Elementwise max pooling (PointNet) is idempotent to duplicate points and extracts the outer critical envelope, giving superior robustness to uneven scanning density at the cost of ignoring interior point counts.",
      formula: "g_{\\text{max}}(S) = \\max_{x \\in S} \\phi(x) \\quad \\text{vs} \\quad g_{\\text{sum}}(S) = \\sum_{x \\in S} \\phi(x)",
      citations: ["qi2017pointnet"]
    },
    {
      id: "dd-bridge-v6-2",
      slideId: "bridge-v6-2",
      title: "PointPillars and Permutation-Invariant Voxel Scatter onto BEV",
      category: "systems",
      markdown: "To connect unordered LiDAR sets to fast 2D CNN or CenterPoint BEV heads at `> 50` Hz, PointPillars partitions raw 3D points into vertical columns (pillars), augments each point with offsets to its pillar centroid $(p_i - \\bar{p}_{u,v})$, runs a compact PointNet with max-pooling inside every non-empty pillar, and scatters the pooled vectors onto a 2D BEV pseudo-image. This hybrid design avoids 3D dense convolutions while preserving exact permutation invariance inside every spatial cell.",
      formula: "F_{\\text{BEV}}(u, v) = \\max_{p_i \\in \\text{pillar}(u, v)} \\phi\\!\\left(p_i - \\bar{p}_{u,v}\\right)",
      citations: ["qi2017pointnet", "yin2021centerpoint"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Rotated 2D/3D IoU Clipping Geometry and Second-Stage Refinement",
      category: "systems",
      markdown: "Exact IoU between two rotated rectangles requires convex polygon clipping (Sutherland-Hodgman), and for an elongated `4.4 m x 1.8 m` sedan rotated by `45` degrees against a `0`-degree anchor, overlap drops to `~41%` (`~26%` at `90°`), breaking axis-aligned positive matching. CenterPoint avoids first-stage anchor cliffs altogether and optionally adds a lightweight second stage that pools BEV features from the predicted box center plus its four side midpoints to refine 3D dimensions and IoU-calibrated confidence scores.",
      formula: "\\text{IoU}_{\\text{rot}}(\\theta) = \\frac{\\text{Area}(B_0 \\cap B_\\theta)}{2 \\, L W - \\text{Area}(B_0 \\cap B_\\theta)}",
      citations: ["yin2021centerpoint"]
    },
    {
      id: "dd-bridge-v6-3",
      slideId: "bridge-v6-3",
      title: "Multiple Instance Learning (MIL) Bags and Gradient Flow Along Slices",
      category: "theory",
      markdown: "In Multiple Instance Learning, ground-truth labels apply to *bags* of instances: a bag is positive iff at least one instance is positive, and negative iff every instance is negative. For a tight bounding box, rows and columns spanning the box form positive bags ($\\max = 1$) while exterior slices form negative bags ($\\max = 0$). Notably, hard `max` passes positive-bag gradient exclusively to the single highest-scoring pixel per slice, while negative-bag loss pushes all exterior pixels to zero cleanly.",
      formula: "y_{\\text{bag}} = \\max_{i \\in \\text{bag}} y_i \\in \\{0, 1\\}",
      citations: ["tian2021boxinst"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "CIE LAB Affinity, Thresholding, and Differentiable CRF Equivalence",
      category: "systems",
      markdown: "BoxInst measures pixel similarity in perceptually uniform CIE LAB space rather than raw RGB so illumination shadows create smaller false jumps, and applies the log-likelihood agreement loss strictly on high-confidence edges with $S_e \\ge \\tau$ to avoid smoothing across true boundaries. Structurally, this pairwise objective acts as a training-time differentiable cousin of the bilateral Potts CRF from Lab V.2, achieving `~90%` of fully supervised Mask R-CNN AP using only bounding boxes (failing chiefly under foreground-background color camouflage).",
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
