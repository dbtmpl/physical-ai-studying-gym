import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused,
  type PanelBox
} from "../../components/canvasPrimitives";
import {
  computeHyperbolicPoincare,
  computeLorentzHyperboloidView
} from "../../sim/geomDynamicalCore";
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

export interface LabG3Sim {
  view: "geodesic" | "tree" | "lorentz";
  curvatureK: number;
  p1x: number;
  p1y: number;
  treeSpread: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "geodesic",
  curvatureK: -1.0,
  p1x: 0.45,
  p1y: 0.35,
  treeSpread: 0.85
};

const P2_FIXED: [number, number] = [-0.5, 0.4];

function buildParamsKey(sim: Omit<LabG3Sim, "lastParamsKey">): string {
  return `${sim.view}|${sim.curvatureK.toFixed(3)}|${sim.p1x.toFixed(3)}|${sim.p1y.toFixed(3)}|${sim.treeSpread.toFixed(3)}`;
}

function toSimParams(params: LabParams): LabG3Sim {
  const viewRaw = String(params.view ?? "geodesic");
  const view: "geodesic" | "tree" | "lorentz" =
    viewRaw === "tree" ? "tree" : viewRaw === "lorentz" ? "lorentz" : "geodesic";
  const curvatureK = clamp(Number(params.curvatureK ?? -1.0), -3.5, -0.05);
  const p1x = clamp(Number(params.p1x ?? 0.45), -0.8, 0.8);
  const p1y = clamp(Number(params.p1y ?? 0.35), -0.8, 0.8);
  const treeSpread = clamp(Number(params.treeSpread ?? 0.85), 0.4, 1.2);
  const lastParamsKey = buildParamsKey({ view, curvatureK, p1x, p1y, treeSpread });
  return { view, curvatureK, p1x, p1y, treeSpread, lastParamsKey };
}

function syncSimWithParams(sim: LabG3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function estimatePanelInnerRect(box: PanelBox): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? (box.h < 120 ? 6 : 8) : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? (box.h < 120 ? 19 : 22) : isNarrowW ? 30 : 34;
  const innerX = box.x + pad;
  const innerY = box.y + headerH;
  const innerW = Math.max(20, box.w - pad * 2);
  const innerH = Math.max(20, box.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: box.w,
    fullH: box.h
  };
}

function getDiskGeom(
  panel: SafeRect,
  hasBottomStrip: boolean
): { cx: number; cy: number; diskR: number; sideReadout: boolean } {
  const sideReadout = hasBottomStrip && panel.h < 110 && panel.w >= 210;
  if (sideReadout) {
    const diskR = Math.max(20, Math.min(panel.w * 0.22, (panel.h - 6) * 0.45));
    return {
      cx: panel.x + panel.w * 0.28,
      cy: panel.cy,
      diskR,
      sideReadout
    };
  }
  const bottomReserve = hasBottomStrip ? 26 : 4;
  const availH = Math.max(40, panel.h - bottomReserve);
  const diskR = Math.max(24, Math.min(panel.w - 20, availH - 8) * 0.44);
  return {
    cx: panel.cx,
    cy: panel.y + availH * 0.5,
    diskR,
    sideReadout: false
  };
}

function drawDiskWithGeodesic(
  ctx: CanvasRenderingContext2D,
  panel: SafeRect,
  geom: { cx: number; cy: number; diskR: number },
  res: ReturnType<typeof computeHyperbolicPoincare>
): void {
  const { cx, cy, diskR } = geom;

  ctx.fillStyle = "#f8fafc";
  ctx.strokeStyle = PALETTE.sub;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.arc(cx, cy, diskR, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - diskR, cy);
  ctx.lineTo(cx + diskR, cy);
  ctx.moveTo(cx, cy - diskR);
  ctx.lineTo(cx, cy + diskR);
  ctx.stroke();

  const p1sx = cx + res.p1[0] * diskR;
  const p1sy = cy + res.p1[1] * diskR;
  const p2sx = cx + res.p2[0] * diskR;
  const p2sy = cy + res.p2[1] * diskR;

  // Dashed Euclidean straight chord
  ctx.strokeStyle = PALETTE.sub;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(p1sx, p1sy);
  ctx.lineTo(p2sx, p2sy);
  ctx.stroke();
  ctx.setLineDash([]);

  // Exact Poincare circular-arc geodesic in blue
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  res.geodesicPoints.forEach((pt, i) => {
    const psx = cx + pt[0] * diskR;
    const psy = cy + pt[1] * diskR;
    if (i === 0) ctx.moveTo(psx, psy);
    else ctx.lineTo(psx, psy);
  });
  ctx.stroke();

  // Fixed anchor p2 with collision-aware pill positioned away from p1
  ctx.fillStyle = PALETTE.purple;
  ctx.beginPath();
  ctx.arc(p2sx, p2sy, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const dx = p2sx - p1sx;
  const dy = p2sy - p1sy;
  const d = Math.hypot(dx, dy);
  const awayX = d > 1 ? dx / d : -0.7;
  const awayY = d > 1 ? dy / d : -0.7;
  const labelX = p2sx + awayX * 20;
  const labelY = p2sy + awayY * 18;
  drawPillLabel(ctx, "p2", labelX, labelY, {
    color: PALETTE.purple,
    border: PALETTE.purple + "55",
    font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
    padX: 5,
    padY: 2,
    bounds: panel
  });
}

const LabG3Inspector: React.FC<LabInspectorProps<LabG3Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "4px" } },
      [
        { key: "geodesic", label: "Geodesic" },
        { key: "tree", label: "Tree" },
        { key: "lorentz", label: "Lorentz" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 8px",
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
    p.view !== "lorentz" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Curvature K: ${p.curvatureK.toFixed(2)}`),
        React.createElement("input", {
          type: "range",
          min: -3.5,
          max: -0.05,
          step: 0.05,
          value: p.curvatureK,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("curvatureK", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view !== "tree" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Point p1 X: ${p.p1x.toFixed(2)}`),
        React.createElement("input", {
          type: "range",
          min: -0.8,
          max: 0.8,
          step: 0.05,
          value: p.p1x,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("p1x", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view !== "tree" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Point p1 Y: ${p.p1y.toFixed(2)}`),
        React.createElement("input", {
          type: "range",
          min: -0.8,
          max: 0.8,
          step: 0.05,
          value: p.p1y,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("p1y", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view === "tree" &&
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Tree Spread: ${p.treeSpread.toFixed(2)}`),
        React.createElement("input", {
          type: "range",
          min: 0.4,
          max: 1.2,
          step: 0.05,
          value: p.treeSpread,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("treeSpread", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      )
  );
};

export const labG3HyperbolicPoincare: LabDefinition<LabG3Sim> = {
  slug: "hyperbolic-poincare-lorentz-hierarchies",
  code: "G.3",
  pillarId: "geom_dynamical",
  title: "Hyperbolic Geometry, Poincare Ball & Lorentz Hierarchy Embeddings",
  shortTitle: "Hyperbolic Poincare & Lorentz",
  subtitle: "Constant negative curvature, orthogonal Poincare geodesics, Lorentz hyperboloid sheet, and low-distortion tree embeddings.",
  tags: ["ML Theory", "LLMs & FMs", "2026 Frontier"],
  previewKind: "hyperbolic-poincare",
  controlsSummary: "Switch between Geodesic, Tree Hierarchy, and Lorentz Sheet views, sweep curvature K, or drag point p1 across the unit disk.",
  landmarkPapers: ["nickel2017poincare", "snoek2026uvafomo"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabG3Sim => toSimParams(params),
  resetSim: (sim: LabG3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "flat-limit",
      label: "Flat Limit",
      description: "Near-zero negative curvature where hyperbolic geometry approaches Euclidean flat space.",
      params: { view: "geodesic", curvatureK: -0.05, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "curved-poincare",
      label: "Curved Poincare",
      description: "Strong negative curvature bending geodesics sharply toward the disk boundary.",
      params: { view: "geodesic", curvatureK: -1.5, p1x: 0.55, p1y: 0.45, treeSpread: 0.85 }
    },
    {
      id: "tree-hierarchy",
      label: "Tree Hierarchy",
      description: "Binary tree hierarchy embedded in the Poincare disk with minimal metric distortion.",
      params: { view: "tree", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "steep-tree",
      label: "Steep Tree",
      description: "High-curvature tree embedding packing exponential leaf volume near the boundary ring.",
      params: { view: "tree", curvatureK: -2.5, p1x: 0.45, p1y: 0.35, treeSpread: 1.0 }
    },
    {
      id: "lorentz-sheet",
      label: "Lorentz Sheet",
      description: "Upper hyperboloid sheet paired isometrically with its stereographic Poincare disk projection.",
      params: { view: "lorentz", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Geodesic", value: "geodesic" },
        { label: "Tree Hierarchy", value: "tree" },
        { label: "Lorentz Sheet", value: "lorentz" }
      ]
    },
    {
      kind: "slider",
      key: "curvatureK",
      label: "Curvature K",
      min: -3.5,
      max: -0.05,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "geodesic") !== "lorentz"
    },
    {
      kind: "slider",
      key: "p1x",
      label: "Point p1 X",
      min: -0.8,
      max: 0.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "geodesic") !== "tree"
    },
    {
      kind: "slider",
      key: "p1y",
      label: "Point p1 Y",
      min: -0.8,
      max: 0.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "geodesic") !== "tree"
    },
    {
      kind: "slider",
      key: "treeSpread",
      label: "Tree Spread",
      min: 0.4,
      max: 1.2,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "geodesic") === "tree"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Exponential Growth",
      title: "Why Hierarchies Break Euclidean Space",
      body: "Imagine laying out a family tree or robot kinematic hierarchy on flat paper: every generation doubles the branches ($2^d$ leaves at depth $d$), yet flat Euclidean circumference grows only linearly ($2\\pi r$, curvature $K = 0$). Outer leaves collide and distort tree distances. **Hyperbolic space** solves that crowding via **constant negative curvature** $K < 0$ (saddle-shaped locally like a ruffled coral leaf), expanding circumference exponentially with radius. On the canvas, the blue shortest path bends inward across the **Poincare unit disk** relative to the dashed flat chord.",
      callout: "Curved hyperbolic space creates exponential room where flat geometry runs out of space.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.55, p1y: 0.45, treeSpread: 0.85 }
    },
    {
      id: "intro-2",
      kicker: "Tree Capacity",
      title: "Constant Negative Curvature",
      body: "How can an infinite negatively curved surface fit inside a small circle on screen? The **Poincare unit disk** packs all of hyperbolic space inside radius $|x| < 1$ in a **conformal** map, preserving local angles accurately even as lengths stretch near the edge. Its **conformal metric factor** $2 / (1 - |x|^2)$ diverges toward infinity as $|x| \\to 1$, so each pixel near the rim covers exponentially more hyperbolic distance and the boundary sits infinitely far away. Here the 15-node binary tree fans cleanly into that spacious outer ring without crowding.",
      callout: "The conformal factor stretches the rim exponentially, packing infinite room inside |x| < 1.",
      presetPatch: { view: "tree", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-3",
      kicker: "Orthogonal Geodesics",
      title: "Circular Arcs and Mobius Addition",
      body: "The shortest path (**geodesic**, solid blue circular arc hitting the boundary at $90^\\circ$) bows inward toward `0` instead of following the dashed gray straight chord. Picture crossing a circular bay where shallow water near the center lets you swim fast, while thick mud near the rim slows every pixel to a crawl. Detouring inward beats trudging near the outer edge. To translate points inside $|x| < 1$ without leaving the disk or warping distances, hyperbolic networks use **Mobius vector addition** ($\\oplus$), the curved-space analog of flat translation.",
      callout: "Geodesics bow inward through fast central space and meet the unit boundary orthogonally.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "Lorentz Sheet",
      title: "The Hyperboloid Model and Minkowski Space",
      body: "Although the Poincare disk aids `2D` intuition, optimizing neural weights inside $|x| < 1$ gets numerically fragile near the rim because $1 - |x|^2$ underflows in float precision. The **Lorentz (hyperboloid) model** removes that boundary wall cleanly. It embeds hyperbolic space as the unbounded upper sheet $-x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) in `3D` **Minkowski space**, where vertical axis $x_0$ enters the squared norm with a minus sign. **Stereographic projection** maps this sheet one-to-one onto the disk as an exact **isometry**.",
      callout: "Every distance on the 3D Lorentz sheet matches the 2D Poincare disk to machine precision.",
      presetPatch: { view: "lorentz", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-5",
      kicker: "Graph Representations",
      title: "Connecting Graph Embeddings to GNNs",
      body: "Matching manifold curvature to data structure stops neural embeddings from wasting capacity fighting tree branching in flat space. Because negative curvature separates exponentially many branches while keeping root paths short through the center, taxonomies and knowledge graphs embed with low distortion in few dimensions. Deepening negative Gaussian curvature $K$ pushes leaves into the dilated outer ring while preserving ancestor proximity. These hierarchical spaces complement the graph message-passing limits studied in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing).",
      callout: "Hyperbolic latent spaces prevent structural collapse in hierarchical graph architectures.",
      presetPatch: { view: "tree", curvatureK: -2.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.95 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Bending Geodesics via Negative Curvature",
      body: "In `Geodesic` view, the left panel draws the **Poincare unit disk** ($|x| < 1$), where the solid blue **geodesic** links draggable point $p_1$ to fixed anchor $p_2$ (`(-0.50, 0.40)`) and the dashed gray segment marks the straight Euclidean chord. Curvature starts nearly flat at $K = -0.05$, so the blue path runs almost atop the dashed line. Steepen **Curvature** $K$ to $-1.20$ or lower using the slider. Watch the blue arc bow sharply inward toward `0` to duck out of the stretched outer rim.",
      tryPrompt: "Steepen Curvature K to -1.2 or lower in Geodesic view.",
      presetPatch: { view: "geodesic", curvatureK: -0.05, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      visibleControls: ["curvatureK", "p1x", "p1y"],
      visibleLayers: ["geodesic"],
      focusHandles: ["p1-handle"],
      whyExplanation: "Steepening negative curvature $K$ amplifies how rapidly the conformal metric grows near the rim relative to the origin. Taking an inward circular-arc detour that meets the unit circle orthogonally at $90^\\circ$ therefore yields a shorter path than cutting straight across slow outer space.",
      takeaway: "Stronger negative curvature bends shortest paths inward relative to Euclidean chords.",
      goal: {
        prompt: "Steepen Curvature K to -1.2 or lower in Geodesic view.",
        check: (sim: LabG3Sim) => sim.view === "geodesic" && sim.curvatureK <= -1.2,
        progressText: (sim: LabG3Sim) => `K = ${sim.curvatureK.toFixed(2)} (target <= -1.20)`
      },
      formalization: {
        label: "Poincare Metric Tensor",
        formula: "ds^2 = \\frac{4}{(1 - |x|^2)^2} (dx_1^2 + dx_2^2)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "What shape do shortest paths (geodesics) take in the Poincare disk model?",
        options: [
          "Straight Euclidean line segments",
          "Circular arcs intersecting the unit boundary orthogonally",
          "Concentric circles around the origin",
          "Parabolic curves pointing outwards"
        ],
        correctIndex: 1,
        explanation: "Poincare disk geodesics are Euclidean circle arcs whose endpoints meet the boundary circle at 90-degree right angles."
      }
    },
    {
      id: "step-2",
      title: "Hyperbolic Distance Explosion Near Boundary",
      body: "Curvature is held at $K = -1.50$ while point $p_1$ starts near the center at radius $r \\approx 0.32$ (`(0.25, 0.20)`). Here the purple **Hyperbolic Dist** bar reads `1.52`, against `0.78` for the blue **Euclidean Dist** bar. Drag $p_1$ outward (or use the Point `p1` X and Y sliders) until its distance from the origin reaches $r \\ge 0.65$. Notice the purple bar surge past `2.14` (and `2.65` at $r = 0.80$) while the blue bar barely rises past `1.01`, exposing exponential stretching near the rim.",
      tryPrompt: "Move point p1 outward so its radial distance from origin reaches 0.65 or higher.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.25, p1y: 0.2, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Distance Metric",
          title: "Stretching Space Near the Boundary",
          body: "On flat paper, moving `0.1` units covers the same distance everywhere. Inside the **Poincare unit disk**, the **conformal metric factor** $2 / (1 - |x|^2)$ acts like thickening mud near the rim: one pixel near radius `0.85` spans far more true distance than one pixel near the origin. Because $1 - |x|^2$ vanishes as $|x| \\to 1$, the outer circle sits infinitely far from every interior point. That hidden distance explosion is what gives a finite disk room for infinite trees.",
          callout: "Watch the Hyperbolic Distance bar outpace Euclidean distance near the rim."
        }
      ],
      visibleControls: ["p1x", "p1y", "curvatureK"],
      visibleLayers: ["distance"],
      focusHandles: ["p1-handle"],
      whyExplanation: "Distance in the Poincare model integrates the diverging factor $2 / (1 - |x|^2)$ via an inverse hyperbolic tangent (`artanh`, which shoots toward infinity as its argument nears `1`). Tiny visual steps near the rim therefore accumulate huge hyperbolic lengths compared to flat chords.",
      takeaway: "Hyperbolic distance grows exponentially as points approach the unit disk boundary.",
      goal: {
        prompt: "Move point p1 outward so radial distance reaches 0.65 or higher.",
        check: (sim: LabG3Sim) => sim.view === "geodesic" && Math.hypot(sim.p1x, sim.p1y) >= 0.65,
        progressText: (sim: LabG3Sim) => `r = ${Math.hypot(sim.p1x, sim.p1y).toFixed(2)} (target >= 0.65)`
      },
      formalization: {
        label: "Poincare Distance Formula",
        formula: "d(u, v) = \\frac{2}{\\sqrt{|c|}} \\operatorname{artanh}(\\sqrt{|c|} ||-u \\oplus v||)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "What happens to the hyperbolic distance between two points as they approach the disk boundary?",
        options: [
          "It approaches zero",
          "It remains constant regardless of position",
          "It grows without bound toward infinity",
          "It becomes negative"
        ],
        correctIndex: 2,
        explanation: "Because the conformal factor diverges as $|x| \\to 1$, hyperbolic distance grows without bound near the unit boundary."
      }
    },
    {
      id: "step-3",
      title: "Low-Distortion Tree Hierarchy Embeddings",
      body: "Switch **View Mode** to `Tree Hierarchy`, which places a 15-node depth-3 binary tree (orange root, blue depth-1 children, purple leaves) inside the disk via **Mobius vector addition**. Curvature starts shallow at $K = -0.10$, leaving the green **Hyperbolic Distort** bar (`0.133`) nearly tied with the red **Euclidean Distort** bar (`0.145`). Steepen **Curvature** $K$ to $-1.00$ or lower. Watch green hyperbolic distortion drop sharply to `0.092` while sibling branches separate cleanly around the ring.",
      tryPrompt: "Switch to Tree Hierarchy view and steepen Curvature K to -1.0 or lower.",
      presetPatch: { view: "tree", curvatureK: -0.1, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Tree Distortion",
          title: "Embedding Trees Without Crowding",
          body: "How faithfully does a continuous embedding preserve a discrete taxonomy or kinematic tree? We measure **embedding distortion**, the average relative gap between embedded pairwise distances and discrete tree-hop counts after optimal scaling (`0.000` is exact). Flat `2D` paper forces cousin leaves together because circumference grows only linearly ($2\\pi r$). Constant negative curvature expands perimeter exponentially, letting every parent-child edge keep a uniform hyperbolic length.",
          callout: "Compare the green hyperbolic vs red Euclidean distortion bars on the right panel."
        }
      ],
      visibleControls: ["view", "curvatureK", "treeSpread"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "Because hyperbolic circumference expands exponentially with radius, sibling subtrees stop squeezing into each other at deeper levels. Constant Mobius edge steps therefore keep continuous geodesic lengths closely proportional to discrete tree-hop counts, slashing distortion below flat space.",
      takeaway: "Hyperbolic embeddings capture hierarchical tree structures with near-zero metric distortion.",
      goal: {
        prompt: "Switch to Tree Hierarchy view and set Curvature K to -1.0 or lower.",
        check: (sim: LabG3Sim) => sim.view === "tree" && sim.curvatureK <= -1.0,
        progressText: (sim: LabG3Sim) => `View: ${sim.view}, K = ${sim.curvatureK.toFixed(2)} (target <= -1.00)`
      },
      formalization: {
        label: "Tree Distortion Metric",
        formula: "\\epsilon = \\frac{1}{|P|} \\sum_{(u,v)} \\left| \\frac{d_{\\text{hyp}}(u,v)}{d_{\\text{tree}}(u,v)} - 1 \\right|",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Why does hyperbolic geometry achieve lower distortion for hierarchical trees than Euclidean space?",
        options: [
          "Hyperbolic space has fewer dimensions",
          "Hyperbolic volume grows exponentially with radius, matching tree branching",
          "Euclidean space prohibits tree structures entirely",
          "Distortion is always zero in any metric space"
        ],
        correctIndex: 1,
        explanation: "Exponential volume growth in hyperbolic space matches the exponential fan-out of binary trees, preventing leaf crowding."
      }
    },
    {
      id: "step-4",
      title: "Leaf Crowding and Tree Spread",
      body: "Still in `Tree Hierarchy` view with curvature held at $K = -1.20$, the binary tree starts compact at **Tree Spread** `0.60`, where hyperbolic distortion sits at `0.104`. Raise **Tree Spread** to `0.95` or higher using the slider. Watch the eight outer purple leaves fan outward into the spacious ring near the boundary circle while the orange root anchors the center. On the right panel, green **Hyperbolic Distort** falls from `0.104` to `0.082`, well beneath the red Euclidean bar at `0.145`.",
      tryPrompt: "Raise Tree Spread to 0.95 or higher in Tree Hierarchy view.",
      presetPatch: { view: "tree", curvatureK: -1.2, p1x: 0.45, p1y: 0.35, treeSpread: 0.6 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Perimeter Packing",
          title: "Leaf Nodes at the Boundary",
          body: "The `Tree Spread` slider scales the constant hyperbolic step length of every parent-child edge constructed via **Mobius vector addition**. Small spread keeps the entire binary tree clustered inside the nearly flat central patch where hyperbolic space resembles Euclidean paper. Larger spread pushes descendant generations outward into the exponentially dilated outer ring of the **Poincare unit disk**. There, sibling subtrees gain wide angular separation while ancestors remain close through the center.",
          callout: "Watch the outer leaf ring expand smoothly toward the Poincare boundary."
        }
      ],
      visibleControls: ["treeSpread", "curvatureK"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "Widening radial step length moves deeper tree generations out of the nearly flat central patch and into the high-curvature outer annulus. That exponential perimeter budget separates distant cousin leaves cleanly while preserving compact hop paths across the root.",
      takeaway: "Deep tree leaves naturally occupy the high-capacity Poincare boundary ring.",
      goal: {
        prompt: "Raise Tree Spread to 0.95 or higher in Tree Hierarchy view.",
        check: (sim: LabG3Sim) => sim.view === "tree" && sim.treeSpread >= 0.95,
        progressText: (sim: LabG3Sim) => `Tree Spread = ${sim.treeSpread.toFixed(2)} (target >= 0.95)`
      },
      formalization: {
        label: "Radial Leaf Scaling",
        formula: "r_{\\text{leaf}} = \\tanh\\left( \\frac{\\text{spread} \\cdot \\text{depth}}{2} \\right)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Where do leaf nodes of deep hierarchies tend to accumulate in Poincare disk embeddings?",
        options: [
          "In a tight cluster at the exact center origin",
          "Along the outer circular boundary ring",
          "Randomly scattered outside the unit disk",
          "Along the vertical axis only"
        ],
        correctIndex: 1,
        explanation: "Because volume expands exponentially toward the edge, leaf nodes naturally occupy the outer boundary region."
      }
    },
    {
      id: "step-5",
      title: "Isometry: Lorentz Sheet to Poincare Disk",
      body: "Switch **View Mode** to `Lorentz Sheet` to view both models side by side. The left panel renders the `2.5D` upper hyperboloid sheet in **Minkowski space**, with dashed drop lines linking orange $L(p_1)$ and purple $L(p_2)$ down to the unit disk plane; the right panel shows the stereographic **Poincare unit disk**. Drag $p_1$ outward to radius $r \\ge 0.65$ and watch $L(p_1)$ climb smoothly up the unbounded sheet. Check the green parity readout: Lorentz $d_L$ and Poincare $d_B$ stay identical (`Δ = 0e+0`).",
      tryPrompt: "Switch to Lorentz Sheet view and drag p1 outward to radial distance >= 0.65.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Concept Bridge",
          title: "Unfolding the Disk onto the Lorentz Hyperboloid",
          body: "The **Poincare unit disk** excels at visual intuition, yet neural optimizers struggle near $|x| = 1$ because $1 - |x|^2$ underflows in floating-point arithmetic. The **Lorentz (hyperboloid) model** removes that artificial wall cleanly. It lifts every point onto the smooth, unbounded upper sheet $-x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) in `3D` **Minkowski space**, where $x_0$ enters with a minus sign. Inverse **stereographic projection** from south pole `(-1, 0, 0)` acts as an exact **isometry**, matching both geodesic distances identically.",
          callout: "Watch L(p1) climb the 3D hyperboloid sheet while Lorentz and Poincare distances stay locked."
        }
      ],
      visibleControls: ["view", "p1x", "p1y"],
      visibleLayers: ["lorentz"],
      focusHandles: ["p1-handle"],
      whyExplanation: "Because inverse stereographic projection is an exact isometry between the Minkowski upper sheet and the Poincare disk, curved geodesic lengths match identically at every point. Moving optimization onto the unbounded hyperboloid avoids boundary clipping and near-zero denominators.",
      takeaway: "Inverse stereographic projection maps the bounded Poincare disk isometrically onto the Lorentz sheet.",
      goal: {
        prompt: "Switch to Lorentz Sheet view and move p1 to radial distance >= 0.65.",
        check: (sim: LabG3Sim) => sim.view === "lorentz" && Math.hypot(sim.p1x, sim.p1y) >= 0.65,
        progressText: (sim: LabG3Sim) => `View: ${sim.view}, r = ${Math.hypot(sim.p1x, sim.p1y).toFixed(2)} (target >= 0.65)`
      },
      formalization: {
        label: "Lorentz-Poincare Isometry",
        formula: "d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}}) = d_{\\mathbb{B}}(\\Pi(u), \\Pi(v))",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Why do hyperbolic neural networks often optimize parameters on the Lorentz hyperboloid rather than directly on the Poincare disk?",
        options: [
          "The Lorentz model eliminates all curvature from the manifold",
          "It avoids numerical boundary crowding near |x| = 1 while preserving exact hyperbolic distances",
          "The Lorentz sheet has zero geodesic paths",
          "Poincare distances cannot be computed in 2D"
        ],
        correctIndex: 1,
        explanation: "Stereographic projection stretches the crowded Poincare rim onto the smooth unbounded hyperboloid sheet, stabilizing gradients while keeping distances identical."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Curvature Sign",
      kicker: "Fundamentals",
      question: "What characterizes the Gaussian curvature $K$ of hyperbolic space?",
      options: [
        "Constant positive curvature (K > 0)",
        "Zero flat curvature (K = 0)",
        "Constant negative curvature (K < 0)",
        "Variable curvature that changes sign randomly"
      ],
      correctIndex: 2,
      hint: "Hyperbolic space is the canonical model for saddle-like constant negative curvature.",
      explanation: "Hyperbolic space is defined by a constant negative sectional curvature $K = -c < 0$."
    },
    {
      id: "quiz-2",
      title: "Boundary Geodesics",
      kicker: "Geometry",
      question: "How do geodesics in the Poincare disk model intersect the unit boundary circle?",
      options: [
        "At zero degrees (tangent)",
        "At 90 degrees (orthogonal right angles)",
        "They never touch the boundary",
        "At 45 degrees"
      ],
      correctIndex: 1,
      hint: "Think about orthogonal circles meeting at the conformal boundary.",
      explanation: "Poincare disk geodesics are circular arcs that meet the boundary circle perpendicularly at right angles."
    },
    {
      id: "quiz-3",
      title: "Lorentz Hyperboloid",
      kicker: "Models",
      question: "Which Minkowski spacetime constraint defines the upper hyperboloid sheet model?",
      options: [
        "x₀² + x₁² + x₂² = 1",
        "-x₀² + x₁² + x₂² = -1 with x₀ > 0",
        "x₀² - x₁² - x₂² = 0",
        "x₀ + x₁ + x₂ = 1"
      ],
      correctIndex: 1,
      hint: "Look at the Minkowski quadratic form signature (-, +, +) on the upper sheet.",
      explanation: "The hyperboloid model resides on the upper sheet ($x_0 > 0$) of $-x_0^2 + x_1^2 + x_2^2 = -1$."
    },
    {
      id: "quiz-4",
      title: "Tree Distortion",
      kicker: "ML Embeddings",
      question: "Why are hyperbolic embeddings preferred over Euclidean spaces for knowledge graphs and taxonomies?",
      options: [
        "They require fewer floating point operations",
        "They eliminate the need for gradient descent",
        "They prevent all overfitting",
        "They embed hierarchical tree structures with exponentially lower distortion"
      ],
      correctIndex: 3,
      hint: "Relate tree branching rate to spatial circumference growth.",
      explanation: "Hyperbolic space matches exponential tree growth, avoiding the severe crowding distortion seen in Euclidean embeddings."
    },
    {
      id: "quiz-5",
      title: "Distance Metric",
      kicker: "Calculations",
      question: "What causes hyperbolic distance to grow rapidly as coordinates approach the unit disk boundary $|x| \\to 1$?",
      options: [
        "The conformal metric scaling factor diverges to infinity",
        "The coordinate system switches to polar coordinates",
        "Floating point underflow",
        "Division by zero in the Euclidean norm"
      ],
      correctIndex: 0,
      hint: "Examine the denominator $(1 - |x|^2)$ in the Poincare metric tensor.",
      explanation: "The conformal factor $2 / (1 - |x|^2)$ blows up as $|x| \\to 1$, causing distance integrals to diverge."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Poincare Embeddings for Representing Hierarchical Structures",
      category: "theory",
      markdown: "Nickel and Kiela (2017) introduced Poincare embeddings, demonstrating that continuous representations in hyperbolic space capture taxonomic hierarchies and knowledge graphs with minimal distortion.",
      formula: "d(u,v) = \\operatorname{arcosh}\\left(1 + \\frac{2||u-v||^2}{(1-||u||^2)(1-||v||^2)}\\right)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-2",
      title: "Lorentz Hyperboloid Neural Networks & Optimizers",
      category: "architecture",
      markdown: "Riemannian optimization on the Lorentz hyperboloid model avoids numerical instabilities near the Poincare boundary by performing gradient updates directly on the hyperboloid sheet.",
      formula: "\\exp_x^{(c)}(v) = \\cosh\\left(\\sqrt{c} ||v||_\\text{Lorentz}\\right) x + \\sinh\\left(\\sqrt{c} ||v||_\\text{Lorentz}\\right) \\frac{v}{\\sqrt{c} ||v||_\\text{Lorentz}}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-3",
      title: "UVAFOMO Frontiers in Geometric Foundation Models",
      category: "systems",
      markdown: "Snoek et al. (2026) integrate hyperbolic embedding layers into foundation models and graph neural networks to eliminate oversmoothing and preserve long-range hierarchical dependencies.",
      formula: "\\mathcal{L}_{\\text{hier}} = \\sum_{(u,v) \\in \\mathcal{D}} \\log \\frac{\\exp(-d(u,v))}{\\sum_{v'} \\exp(-d(u,v'))}",
      citations: ["snoek2026uvafomo"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    if (state.sim.view === "tree") return [];
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const isLorentz = state.sim.view === "lorentz";
    const diskPanel = estimatePanelInnerRect(isLorentz ? panels.right : panels.left);
    const { cx, cy, diskR } = getDiskGeom(diskPanel, isLorentz);
    const r = Math.hypot(state.sim.p1x, state.sim.p1y);
    const hx = r > 0.85 ? (state.sim.p1x / r) * 0.85 : state.sim.p1x;
    const hy = r > 0.85 ? (state.sim.p1y / r) * 0.85 : state.sim.p1y;
    return [
      {
        id: "p1-handle",
        x: cx + hx * diskR,
        y: cy + hy * diskR,
        radius: 9,
        label: "p1"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG3Sim) => {
    if (handleId !== "p1-handle" || sim.view === "tree") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const isLorentz = sim.view === "lorentz";
    const diskPanel = estimatePanelInnerRect(isLorentz ? panels.right : panels.left);
    const { cx, cy, diskR } = getDiskGeom(diskPanel, isLorentz);
    const nx = (pointer.x - cx) / Math.max(1, diskR);
    const ny = (pointer.y - cy) / Math.max(1, diskR);
    const r = Math.hypot(nx, ny);
    const clampedX = r <= 0.85 ? nx : (nx / r) * 0.85;
    const clampedY = r <= 0.85 ? ny : (ny / r) * 0.85;
    sim.p1x = Number(clamp(clampedX, -0.85, 0.85).toFixed(3));
    sim.p1y = Number(clamp(clampedY, -0.85, 0.85).toFixed(3));
    sim.lastParamsKey = buildParamsKey(sim);
    pointer.setParam?.("p1x", sim.p1x);
    pointer.setParam?.("p1y", sim.p1y);
  },

  getHud: (sim: LabG3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "lorentz") {
      const resL = computeLorentzHyperboloidView({
        p1x: sim.p1x,
        p1y: sim.p1y,
        p2x: P2_FIXED[0],
        p2y: P2_FIXED[1]
      });
      return [
        { label: "Lorentz Dist", value: resL.lorentzDist.toFixed(2), tone: "purple" },
        { label: "Poincare Dist", value: resL.poincareDist.toFixed(2), tone: "blue" },
        { label: "Parity Err", value: resL.distParityErr.toExponential(1), tone: "green" },
        { label: "Minkowski Err", value: resL.minkowskiInvariantErr.toExponential(1), tone: "ink" }
      ];
    }

    const res = computeHyperbolicPoincare({
      p1: [sim.p1x, sim.p1y],
      p2: P2_FIXED,
      curvatureK: sim.curvatureK,
      treeSpread: sim.treeSpread
    });
    return [
      { label: "Curvature K", value: sim.curvatureK.toFixed(2), tone: "blue" },
      { label: "Hyp Dist", value: res.hyperbolicDist.toFixed(2), tone: "purple" },
      { label: "Euc Dist", value: res.euclideanDist.toFixed(2), tone: "ink" },
      { label: "Hyp Distortion", value: res.hypDistortion.toFixed(3), tone: "green" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG3Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeHyperbolicPoincare({
      p1: [sim.p1x, sim.p1y],
      p2: P2_FIXED,
      curvatureK: sim.curvatureK,
      treeSpread: sim.treeSpread
    });

    if (sim.view === "geodesic") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Poincare Disk & Geodesic",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Hyperbolic vs Euclidean",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 185;
      const diskGeom = getDiskGeom(left, false);

      // Left panel (clipped inside left)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();
      drawDiskWithGeodesic(ctx, left, diskGeom, res);
      ctx.restore();

      // Right panel (clipped inside right)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(80, right.w - 24);
      let ry = right.y + (isCompact ? 15 : 22);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Curvature K = ${sim.curvatureK.toFixed(2)}`, rx, ry);
      ry += isCompact ? 19 : 24;

      const maxDist = 5.5;
      const hypW = res.hyperbolicDist < 1e-9 ? 0 : Math.min(rw, clamp(res.hyperbolicDist / maxDist, 0, 1) * rw);
      const eucW = res.euclideanDist < 1e-9 ? 0 : Math.min(rw, clamp(res.euclideanDist / maxDist, 0, 1) * rw);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9.5px sans-serif";
      ctx.fillText(`Hyperbolic Dist: ${res.hyperbolicDist.toFixed(2)}`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 3, rw, isCompact ? 10 : 13);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry + 3, hypW, isCompact ? 10 : 13);
      ry += isCompact ? 26 : 34;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Euclidean Dist: ${res.euclideanDist.toFixed(2)}`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 3, rw, isCompact ? 10 : 13);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry + 3, eucW, isCompact ? 10 : 13);
      ry += isCompact ? 26 : 34;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 10 < right.y + right.h) {
        ctx.fillText(
          `Lorentz: (${res.lorentzP1[0].toFixed(2)}, ${res.lorentzP1[1].toFixed(2)}, ${res.lorentzP1[2].toFixed(2)})`,
          rx,
          ry
        );
      }
      ry += isCompact ? 13 : 17;
      if (ry + 10 < right.y + right.h) {
        ctx.fillText(`Minkowski err: ${res.minkowskiCheck.toExponential(1)}`, rx, ry);
      }
      ctx.restore();

      const handles = labG3HyperbolicPoincare.getHandles
        ? labG3HyperbolicPoincare.getHandles(safe, state)
        : [];
      const p2sy = diskGeom.cy + res.p2[1] * diskGeom.diskR;
      for (const h of handles) {
        // Flip p1 pill opposite to p2 or top edge so p1 & p2 pills never touch
        const labelOffsetY = h.y < p2sy && Math.abs(h.y - p2sy) < 34 ? -20 : h.y - diskGeom.cy < -diskGeom.diskR * 0.55 ? 20 : -20;
        drawDragHandle(ctx, h, {
          hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
          labelOffsetY,
          bounds: left
        });
      }
    } else if (sim.view === "lorentz") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Lorentz Upper Sheet H²",
        undefined,
        PALETTE.purple
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Stereographic Poincare Disk",
        undefined,
        PALETTE.blue
      );
      const isCompact = left.w < 260 || left.h < 185;

      const resL = computeLorentzHyperboloidView({
        p1x: sim.p1x,
        p1y: sim.p1y,
        p2x: P2_FIXED[0],
        p2y: P2_FIXED[1]
      });
      const resUnit = computeHyperbolicPoincare({
        p1: [sim.p1x, sim.p1y],
        p2: P2_FIXED,
        curvatureK: -1.0,
        treeSpread: sim.treeSpread
      });

      // Left panel: 2.5D perspective rendering of upper hyperboloid sheet (-x0^2 + x1^2 + x2^2 = -1)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const maxX0 = 6.5;
      const maxRad = Math.sqrt(Math.max(1, maxX0 * maxX0 - 1));
      const padH = isCompact ? 16 : 22;
      const availH = Math.max(40, left.h - padH);
      const vScale = availH / (maxX0 + 0.6);
      const hScale = Math.min((left.w - 28) / (2.2 * maxRad), vScale * 1.12);
      const yaw = 0.42;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const baseX = left.cx;
      const baseY = left.y + left.h - (isCompact ? 12 : 18);

      const proj3d = (pt: [number, number, number]): [number, number] => {
        const [x0, x1, x2] = pt;
        const u = x1 * cosY - x2 * sinY;
        const d = x1 * sinY + x2 * cosY;
        const sx = baseX + u * hScale;
        const sy = baseY - (x0 - 0.1) * vScale + d * hScale * 0.24;
        return [sx, sy];
      };

      // Faint Poincare base plane ring (x0 = 0, unit radius) to ground stereographic projection
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (let k = 0; k <= 32; k++) {
        const th = (k / 32) * Math.PI * 2;
        const [sx, sy] = proj3d([0.1, Math.cos(th), Math.sin(th)]);
        if (k === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Wireframe hyperboloid rings at constant hyperbolic radii
      ctx.strokeStyle = "rgba(42, 120, 214, 0.26)";
      ctx.lineWidth = 1;
      for (const ring of resL.sheetRings) {
        ctx.beginPath();
        ring.forEach((pt, idx) => {
          const [sx, sy] = proj3d(pt);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }

      // 6 meridian ribs up the hyperboloid sheet
      ctx.strokeStyle = "rgba(98, 80, 214, 0.2)";
      ctx.lineWidth = 1;
      for (let m = 0; m < 6; m++) {
        const th = (m / 6) * Math.PI * 2;
        ctx.beginPath();
        for (let s = 0; s <= 12; s++) {
          const eta = (s / 12) * 2.2;
          const [sx, sy] = proj3d([Math.cosh(eta), Math.sinh(eta) * Math.cos(th), Math.sinh(eta) * Math.sin(th)]);
          if (s === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      }

      // Stereographic projection drop lines from Lorentz points down to unit disk plane
      const [p1L3x, p1L3y] = proj3d(resL.lorentzP1);
      const [p2L3x, p2L3y] = proj3d(resL.lorentzP2);
      const [p1BaseX, p1BaseY] = proj3d([0.1, sim.p1x, sim.p1y]);
      const [p2BaseX, p2BaseY] = proj3d([0.1, P2_FIXED[0], P2_FIXED[1]]);

      ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(p1L3x, p1L3y);
      ctx.lineTo(p1BaseX, p1BaseY);
      ctx.moveTo(p2L3x, p2L3y);
      ctx.lineTo(p2BaseX, p2BaseY);
      ctx.stroke();
      ctx.setLineDash([]);

      // 33-point geodesic curve on the 3D hyperboloid sheet
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      resL.geodesic3d.forEach((pt, idx) => {
        const [sx, sy] = proj3d(pt);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Lorentz points L(p2) and L(p1)
      ctx.fillStyle = PALETTE.purple;
      ctx.beginPath();
      ctx.arc(p2L3x, p2L3y, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(p1L3x, p1L3y, 5.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      drawPillLabel(ctx, "L(p2)", p2L3x - 18, p2L3y - 12, {
        color: PALETTE.purple,
        border: PALETTE.purple + "55",
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        padX: 4,
        padY: 1,
        bounds: left
      });
      drawPillLabel(ctx, "L(p1)", p1L3x + 18, p1L3y - 12, {
        color: PALETTE.orange,
        border: PALETTE.orange + "55",
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        padX: 4,
        padY: 1,
        bounds: left
      });

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Minkowski d = ${resL.lorentzDist.toFixed(3)}`, left.x + 8, left.y + 13);
      ctx.restore();

      // Right panel: Stereographic Poincare disk + isometric parity strip
      const diskGeom = getDiskGeom(right, true);
      const diskBounds = diskGeom.sideReadout
        ? { x: right.x, y: right.y, w: Math.floor(right.w * 0.56), h: right.h }
        : { x: right.x, y: right.y, w: right.w, h: Math.max(30, right.h - 20) };

      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();
      drawDiskWithGeodesic(ctx, diskBounds as SafeRect, diskGeom, resUnit);

      if (diskGeom.sideReadout) {
        const rx = right.x + right.w * 0.58;
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.purple;
        ctx.font = "bold 9.5px sans-serif";
        ctx.fillText(`Lorentz d = ${resL.lorentzDist.toFixed(3)}`, rx, right.cy - 10);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText(`Poincare d = ${resL.poincareDist.toFixed(3)}`, rx, right.cy + 4);
        ctx.fillStyle = PALETTE.green;
        ctx.font = "9px sans-serif";
        ctx.fillText(`Parity Δ = ${resL.distParityErr.toExponential(0)}`, rx, right.cy + 18);
      } else {
        ctx.fillStyle = PALETTE.green;
        ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(
          `d_L=${resL.lorentzDist.toFixed(3)} | d_B=${resL.poincareDist.toFixed(3)} | Δ=${resL.distParityErr.toExponential(0)}`,
          right.cx,
          right.y + right.h - 6
        );
      }
      ctx.restore();

      const handles = labG3HyperbolicPoincare.getHandles
        ? labG3HyperbolicPoincare.getHandles(safe, state)
        : [];
      const p2sy = diskGeom.cy + resUnit.p2[1] * diskGeom.diskR;
      for (const h of handles) {
        const labelOffsetY = h.y < p2sy && Math.abs(h.y - p2sy) < 34 ? -20 : h.y - diskGeom.cy < -diskGeom.diskR * 0.55 ? 20 : -20;
        drawDragHandle(ctx, h, {
          hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
          labelOffsetY,
          bounds: diskBounds
        });
      }
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Poincare Binary Tree",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Metric Distortion",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 185;
      const { cx, cy, diskR } = getDiskGeom(left, false);

      // Left panel (clipped inside left)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, diskR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.2;
      const seen = new Set<string>();
      for (const [uIdx, vIdx] of res.treeEdges) {
        const key = uIdx < vIdx ? `${uIdx}-${vIdx}` : `${vIdx}-${uIdx}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const u = res.treeNodesHyp[uIdx];
        const v = res.treeNodesHyp[vIdx];
        ctx.beginPath();
        ctx.moveTo(cx + u[0] * diskR, cy + u[1] * diskR);
        ctx.lineTo(cx + v[0] * diskR, cy + v[1] * diskR);
        ctx.stroke();
      }

      res.treeNodesHyp.forEach((pos, idx) => {
        const depth = idx === 0 ? 0 : idx < 3 ? 1 : idx < 7 ? 2 : 3;
        ctx.fillStyle = depth === 0 ? PALETTE.orange : depth === 1 ? PALETTE.blue : PALETTE.purple;
        ctx.beginPath();
        ctx.arc(cx + pos[0] * diskR, cy + pos[1] * diskR, depth === 0 ? 5.5 : depth === 1 ? 4.2 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();

      // Right panel (clipped inside right)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(80, right.w - 24);
      let ry = right.y + (isCompact ? 15 : 22);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Spread = ${sim.treeSpread.toFixed(2)} | K = ${sim.curvatureK.toFixed(2)}`, rx, ry);
      ry += isCompact ? 19 : 24;

      const hypDistortion = res.hypDistortion;
      const eucDistortion = res.eucDistortion;
      const maxDist = 0.35;
      const hypW = hypDistortion < 1e-9 ? 0 : Math.min(rw, clamp(hypDistortion / maxDist, 0, 1) * rw);
      const eucW = eucDistortion < 1e-9 ? 0 : Math.min(rw, clamp(eucDistortion / maxDist, 0, 1) * rw);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9.5px sans-serif";
      ctx.fillText(`Hyperbolic Distort: ${hypDistortion.toFixed(3)}`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 3, rw, isCompact ? 10 : 13);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, ry + 3, hypW, isCompact ? 10 : 13);
      ry += isCompact ? 26 : 34;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Euclidean Distort: ${eucDistortion.toFixed(3)}`, rx, ry);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry + 3, rw, isCompact ? 10 : 13);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(rx, ry + 3, eucW, isCompact ? 10 : 13);
      ry += isCompact ? 26 : 34;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 10 < right.y + right.h) {
        ctx.fillText("Sarkar Mobius tree keeps edge", rx, ry);
      }
      ry += isCompact ? 13 : 17;
      if (ry + 10 < right.y + right.h) {
        ctx.fillText("lengths uniform in Poincare disk.", rx, ry);
      }
      ctx.restore();
    }
  },

  Inspector: LabG3Inspector
};
