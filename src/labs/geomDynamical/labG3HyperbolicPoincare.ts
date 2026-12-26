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
      body: "Imagine drawing a huge family tree or a multi-joint robot kinematic hierarchy on a flat sheet of paper. Every new generation doubles the number of branches ($2^d$ leaves at depth $d$), yet the perimeter of a flat circle grows only linearly with radius ($2\\pi r$, where flat **Gaussian curvature** is $K = 0$). Very quickly, outer leaves run out of perimeter room, pile on top of unrelated cousins, and badly distort true tree distances.\n\n**Hyperbolic space** resolves that geometric bottleneck using **constant negative curvature** $K < 0$, which curves locally like a saddle or a ruffled coral leaf so circumference grows exponentially with radius. On the left panel right now, the circle represents the **Poincare unit disk**, a `2D` map of infinite hyperbolic space. Notice how the solid blue shortest path between draggable orange point $p_1$ and fixed purple anchor $p_2$ bends sharply inward compared to the dashed gray straight line, while the right panel shows hyperbolic distance already dwarfing flat Euclidean distance.",
      callout: "Negative curvature creates exponential perimeter room, matching tree branching where flat geometry runs out of space.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.55, p1y: 0.45, treeSpread: 0.85 }
    },
    {
      id: "intro-2",
      kicker: "Tree Capacity",
      title: "Constant Negative Curvature",
      body: "Slide 1 showed that negatively curved space holds exponentially more perimeter than flat paper. How can an infinite surface fit cleanly inside a small unit circle ($|x| < 1$) on your screen? The **Poincare unit disk** compresses the entire hyperbolic plane inside radius `1` using a **conformal** map, meaning local angles between crossing curves stay true even though visual lengths shrink dramatically near the outer rim.\n\nThat visual compression is governed by the **conformal metric factor** $2 / (1 - |x|^2)$, which multiplies Euclidean step lengths at position $x$. Near the center ($|x| \\approx 0$), space looks almost flat; as $|x|$ approaches `1`, the denominator $1 - |x|^2$ shrinks toward zero, so every pixel near the boundary spans exponentially more true hyperbolic distance and the outer circle sits infinitely far away. Look at the 15-node binary tree on screen now: its outer purple leaves fan cleanly around that dilated boundary ring without crowding, keeping green **Hyperbolic Distort** much lower than red **Euclidean Distort**.",
      callout: "The conformal factor stretches true distance toward infinity near the rim, packing infinite tree room inside |x| < 1.",
      presetPatch: { view: "tree", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-3",
      kicker: "Orthogonal Geodesics",
      title: "Circular Arcs and Mobius Addition",
      body: "Slide 2 explained why pixels near the disk rim span far more true distance than pixels near the center. That explains why the shortest path on screen, called a **geodesic**, bows inward toward the origin as a solid blue circular arc instead of following the dashed gray straight chord. Picture crossing a circular bay where clear water in the center lets you swim quickly, while thick mud near the shoreline slows every pixel to a crawl: detouring inward through fast central space beats trudging straight through slow outer mud.\n\nGeometrically, every Poincare geodesic is either a straight diameter through the origin or a circular arc that meets the outer unit circle at exact $90^\\circ$ right angles. In flat space, shifting points by ordinary vector addition $u + v$ can push coordinates outside $|x| < 1$ and warp distances; hyperbolic neural networks replace it with **Mobius vector addition** ($u \\oplus v$), the exact curved-space translation that stays inside the disk and preserves hyperbolic geometry. Next, we see how practitioners avoid floating-point trouble right against the rim.",
      callout: "Geodesics bow inward through low-cost central space and always meet the unit disk boundary at 90 degrees.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "Lorentz Sheet",
      title: "The Hyperboloid Model and Minkowski Space",
      body: "Slides 1 through 3 built visual intuition inside the bounded Poincare disk, yet training deep neural networks directly inside $|x| < 1$ exposes a nasty numerical artifact: near the rim, $1 - |x|^2$ underflows in floating-point arithmetic and gradients explode. That instability is a coordinate artifact of compressing infinity into a finite circle, not a flaw in hyperbolic space itself.\n\nThe **Lorentz (hyperboloid) model** removes that artificial wall cleanly. On the left panel now, hyperbolic space unfolds onto the smooth, unbounded upper bowl $-x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) inside `3D` **Minkowski space**, where vertical coordinate $x_0$ enters the squared norm with a minus sign. Dashed drop lines connect orange $L(p_1)$ and purple $L(p_2)$ down to their counterparts on the Poincare disk via **stereographic projection**, an exact **isometry** meaning both models agree on every distance (`Δ = 0e+0`) while Lorentz keeps optimization unbounded and stable.",
      callout: "Unfolding the disk onto the unbounded 3D Lorentz sheet eliminates boundary underflow while preserving every distance identically.",
      presetPatch: { view: "lorentz", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-5",
      kicker: "Graph Representations",
      title: "Connecting Graph Embeddings to GNNs",
      body: "Slide 4 showed that the Poincare disk and Lorentz hyperboloid are two isometric views of the exact same negatively curved world. Why does matching manifold curvature to data structure matter so much in machine learning? Whenever data forms a hierarchy, such as word taxonomies, biological phylogenies, scene graphs, or articulated robot limbs, flat Euclidean embeddings waste hundreds of dimensions trying to separate exponentially growing leaves.\n\nIn hyperbolic space, even a low-dimensional embedding keeps ancestors near the origin and fans descendants cleanly around the outer ring, slashing metric distortion. Look at the steeply curved binary tree on screen now ($K = -2.0$): sibling subtrees sit neatly separated while shortest paths between cousins naturally pass near their shared parent toward the center. These curved latent spaces complement the graph message-passing limits in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing), and next you will bend geodesics, embed trees, and verify the Lorentz isometry yourself.",
      callout: "Hyperbolic embeddings align spatial geometry with hierarchical branching, preventing leaf collapse in low dimensions.",
      presetPatch: { view: "tree", curvatureK: -2.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.95 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Bending Geodesics via Negative Curvature",
      body: "Let us test how curvature shapes shortest paths in the **Geodesic** view. On the left, the circle is the **Poincare unit disk** ($|x| < 1$) containing draggable orange point $p_1$ and fixed purple anchor $p_2$ at `(-0.50, 0.40)`. The dashed gray line marks the straight Euclidean chord, and the solid blue curve draws the true hyperbolic **geodesic**. Right now **Curvature** $K$ starts nearly flat at `-0.05`, so the blue path runs almost directly on top of the flat chord.\n\nSteepen the negative curvature from this nearly flat baseline into a strongly curved hyperbolic regime (past standard unit negative curvature $K = -1$). Watch the blue circular arc bend decisively inward toward the center to avoid the dilated outer ring, while the purple **Hyperbolic Dist** bar grows relative to the blue **Euclidean Dist** bar on the right.",
      tryPrompt: "Steepen negative curvature past unit hyperbolic curvature so the solid blue geodesic bows sharply inward away from the dashed flat chord.",
      presetPatch: { view: "geodesic", curvatureK: -0.05, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      visibleControls: ["curvatureK", "p1x", "p1y"],
      visibleLayers: ["geodesic"],
      focusHandles: ["p1-handle"],
      whyExplanation: "You just watched flat geometry deform continuously into strongly curved hyperbolic geometry. Making $K$ more negative steepens how fast the conformal metric factor inflates near the rim relative to the origin. Because taking a curved circular arc through the cheaper central region saves total length compared to cutting straight across stretched outer space, the geodesic bows strongly inward.",
      takeaway: "Steepening negative curvature bends shortest paths inward away from flat Euclidean chords.",
      goal: {
        prompt: "Push the disk into a strongly negatively curved regime past unit curvature so the blue geodesic bows sharply inward.",
        hint: "Slide Curvature K further into negative territory (well past K = -1.0) and watch the blue geodesic bend toward the center.",
        check: (sim: LabG3Sim) => sim.view === "geodesic" && sim.curvatureK <= -1.2,
        progressText: (sim: LabG3Sim) => {
          const r = computeHyperbolicPoincare({
            p1: [sim.p1x, sim.p1y],
            p2: P2_FIXED,
            curvatureK: sim.curvatureK,
            treeSpread: sim.treeSpread
          });
          return `Curvature K = ${sim.curvatureK.toFixed(2)}, Hyp Dist = ${r.hyperbolicDist.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Poincare Metric Tensor",
        formula: "ds^2 = \\frac{4}{(1 - |x|^2)^2} (dx_1^2 + dx_2^2)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Two nodes sit near opposite outer edges of the Poincare disk (not along a shared diameter). What shape does the true hyperbolic shortest path between them follow?",
        options: [
          "A straight Euclidean line segment connecting the two dots directly.",
          "A circular arc bowing inward toward the origin that would meet the unit boundary circle at 90 degrees.",
          "A concentric circular arc hugging the outer rim at constant radius.",
          "A parabola bending outward toward the unit boundary."
        ],
        correctIndex: 1,
        hint: "Think of the bay-swimming analogy: does bowing inward or hugging the muddy outer rim save distance?",
        explanation: "Poincare disk geodesics not passing through the origin are Euclidean circular arcs orthogonal to the unit circle, bowing inward through low-cost central space."
      }
    },
    {
      id: "step-2",
      title: "Hyperbolic Distance Explosion Near Boundary",
      body: "In Step 1, you increased curvature while holding $p_1$ fixed. Now keep curvature fixed at $K = -1.50$ and move $p_1$ from the quiet interior (currently near radius $r \\approx 0.32$) out toward the disk rim. At this inner starting point, the purple **Hyperbolic Dist** bar reads `1.52` against `0.78` for the blue **Euclidean Dist** bar.\n\nDrag the orange $p_1$ handle outward (or use the `Point p1` sliders) into the outer third of the unit disk so that the conformal stretching takes over and hyperbolic distance accelerates well past `2.1` while flat Euclidean distance barely inches upward. Notice how tiny visual moves near the boundary create huge jumps in hyperbolic distance.",
      tryPrompt: "Move point p1 outward from the interior into the dilated outer ring so hyperbolic distance accelerates sharply past Euclidean distance.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.25, p1y: 0.2, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Distance Metric",
          title: "Stretching Space Near the Boundary",
          body: "Step 1 showed geodesics bowing inward because outer pixels cost more distance than central pixels. On flat paper, a step of `0.1` units covers identical distance everywhere. Inside the **Poincare unit disk**, the **conformal metric factor** $2 / (1 - |x|^2)$ scales every tiny move by an amount that blows up as radius $|x|$ approaches `1`.\n\nBecause the area under $2 / (1 - r^2)$ diverges to infinity at $r = 1$, the outer circle represents an infinitely distant horizon that no interior point ever reaches in finite hyperbolic steps. Next, drag $p_1$ outward to feel that distance explosion firsthand.",
          callout: "Watch the purple Hyperbolic Dist bar accelerate much faster than the blue Euclidean bar as p1 nears the rim."
        }
      ],
      visibleControls: ["p1x", "p1y", "curvatureK"],
      visibleLayers: ["distance"],
      focusHandles: ["p1-handle"],
      whyExplanation: "You just experienced the diverging Poincare metric directly. Integrating $2 / (1 - r^2)$ along a radial path yields an inverse hyperbolic tangent (`artanh`), which climbs slowly near zero and shoots vertically toward infinity near `1`. That nonlinear stretch explains both why hyperbolic distance explodes near the rim and why finite pixels near the boundary hold vast tree capacity.",
      takeaway: "Hyperbolic distance accelerates without bound as points move into the conformally stretched outer ring.",
      goal: {
        prompt: "Pull point p1 into the dilated outer ring of the disk so hyperbolic distance accelerates sharply past the flat chord length.",
        hint: "Drag the orange p1 handle outward toward the outer third of the unit disk until the radius exceeds two-thirds of the disk radius.",
        check: (sim: LabG3Sim) => sim.view === "geodesic" && Math.hypot(sim.p1x, sim.p1y) >= 0.65,
        progressText: (sim: LabG3Sim) => {
          const r = computeHyperbolicPoincare({
            p1: [sim.p1x, sim.p1y],
            p2: P2_FIXED,
            curvatureK: sim.curvatureK,
            treeSpread: sim.treeSpread
          });
          return `Radius r = ${Math.hypot(sim.p1x, sim.p1y).toFixed(2)}, Hyp Dist = ${r.hyperbolicDist.toFixed(2)} vs Euc = ${r.euclideanDist.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Poincare Distance Formula",
        formula: "d(u, v) = \\frac{2}{\\sqrt{|c|}} \\operatorname{artanh}(\\sqrt{|c|} ||-u \\oplus v||)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "An embedding point moves radially outward inside the Poincare disk from radius 0.2 to 0.4, and then makes an equal-pixel step from 0.7 to 0.9. How do the two hyperbolic distances compare?",
        options: [
          "The outer step covers far more hyperbolic distance because the conformal factor 2 / (1 - |x|^2) grows rapidly near the rim.",
          "Both steps cover the exact same hyperbolic distance because both span 0.2 units on screen.",
          "The outer step covers less hyperbolic distance because the disk edge shrinks all lengths to zero.",
          "Hyperbolic distance turns negative once radius crosses 0.5."
        ],
        correctIndex: 0,
        hint: "Evaluate 1 / (1 - r^2) at r = 0.3 versus r = 0.8 to compare how strongly each pixel is stretched.",
        explanation: "Because $2 / (1 - |x|^2)$ diverges as $|x| \\to 1$, equal visual displacements near the boundary traverse dramatically larger hyperbolic distances than displacements near the origin."
      }
    },
    {
      id: "step-3",
      title: "Low-Distortion Tree Hierarchy Embeddings",
      body: "Steps 1 and 2 explored single geodesic pairs. Now switch to the **Tree Hierarchy** view, where a 15-node binary tree (orange root, blue depth-1 children, purple outer descendants) is placed inside the disk using **Mobius vector addition**. Curvature currently starts very shallow at $K = -0.10$, so the space behaves almost like flat `2D` paper: on the right panel, green **Hyperbolic Distort** (`0.133`) sits nearly tied with red **Euclidean Distort** (`0.145`).\n\nSteepen the negative curvature into the true hyperbolic regime until exponential perimeter room lets the tree preserve hop distances cleanly and slashes green hyperbolic distortion well below `0.10`. Compare the gap between the green hyperbolic bar and the stubborn red Euclidean bar.",
      tryPrompt: "Deepen the negative curvature in Tree Hierarchy view until exponential space separates branches cleanly and slashes green hyperbolic distortion below 0.10.",
      presetPatch: { view: "tree", curvatureK: -0.1, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Tree Distortion",
          title: "Embedding Trees Without Crowding",
          body: "How do we score whether a continuous geometric space faithfully represents a discrete hierarchy like a taxonomy or robot joint tree? We compute **embedding distortion**, the average relative mismatch between pairwise embedded distances and true discrete tree-hop counts after optimal global scaling (`0.000` means exact preservation).\n\nOn flat `2D` paper, linear circumference ($2\\pi r$) forces cousin leaves from separate branches to sit artificially close together. Giving the disk strong negative curvature expands perimeter exponentially, so uniform parent-child Mobius steps keep cousin distances faithful to true tree hops.",
          callout: "Watch green Hyperbolic Distort fall far below the fixed red Euclidean Distort bar as curvature steepens."
        }
      ],
      visibleControls: ["view", "curvatureK", "treeSpread"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "You just demonstrated why hyperbolic geometry excels at hierarchical embeddings. At shallow curvature ($K = -0.10$), the disk acts almost flat and reproduces Euclidean leaf crowding. Steepening negative curvature unlocks exponential perimeter growth around outer radii, letting constant Mobius parent-child steps align continuous geodesic lengths closely with discrete tree-hop distances.",
      takeaway: "Strong negative curvature matches exponential tree branching, slashing metric distortion well below flat Euclidean embeddings.",
      goal: {
        prompt: "Deepen negative curvature in Tree Hierarchy view so exponential space cuts green hyperbolic distortion clearly below 0.10.",
        hint: "Stay in Tree Hierarchy view and move Curvature K down to at least unit negative curvature (K <= -1.0) while watching the green distortion bar shrink.",
        check: (sim: LabG3Sim) => sim.view === "tree" && sim.curvatureK <= -1.0,
        progressText: (sim: LabG3Sim) => {
          const r = computeHyperbolicPoincare({
            p1: [sim.p1x, sim.p1y],
            p2: P2_FIXED,
            curvatureK: sim.curvatureK,
            treeSpread: sim.treeSpread
          });
          return `K = ${sim.curvatureK.toFixed(2)}, Hyp Distort = ${r.hypDistortion.toFixed(3)} vs Euc = ${r.eucDistortion.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Tree Distortion Metric",
        formula: "\\epsilon = \\frac{1}{|P|} \\sum_{(u,v)} \\left| \\frac{d_{\\text{hyp}}(u,v)}{d_{\\text{tree}}(u,v)} - 1 \\right|",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "A 2D flat embedding of a deep taxonomy suffers severe distortion because distant cousin leaves sit closer than their true tree distance. Why does switching to a 2D hyperbolic disk fix this?",
        options: [
          "Hyperbolic disks have more coordinate axes than 2D Euclidean planes.",
          "Hyperbolic perimeter grows exponentially with radius, giving every deeper generation enough room so cousin subtrees do not collide.",
          "Hyperbolic distance ignores edges between parents and children.",
          "Euclidean space forbids placing more than four nodes in a connected graph."
        ],
        correctIndex: 1,
        hint: "Compare how fast perimeter grows with radius in flat space (linear) versus hyperbolic space (exponential) against binary tree fan-out (2^d).",
        explanation: "Binary trees double their leaves at every depth. Hyperbolic circumference grows exponentially with radius, matching tree fan-out and eliminating the crowding distortion unavoidable in flat space."
      }
    },
    {
      id: "step-4",
      title: "Leaf Crowding and Tree Spread",
      body: "In Step 3, you enabled strong negative curvature ($K = -1.20$), yet right now the binary tree starts huddled tightly near the center at small **Tree Spread** (`0.60`), leaving green hyperbolic distortion stuck at `0.104`. Why does a small tree in a strongly curved disk still look somewhat distorted? Because right around the origin ($|x| \\ll 1$), even a curved manifold looks locally flat!\n\nExpand the tree's radial step length using **Tree Spread** so the eight outer purple leaves push out of that nearly flat central patch and into the exponentially dilated outer ring. Watch green **Hyperbolic Distort** drop below `0.085` as outer cousin subtrees gain wide separation while shortest paths still route cleanly through the orange root.",
      tryPrompt: "Expand Tree Spread so the outer purple leaves move out of the nearly flat center into the dilated boundary ring, driving hyperbolic distortion below 0.085.",
      presetPatch: { view: "tree", curvatureK: -1.2, p1x: 0.45, p1y: 0.35, treeSpread: 0.6 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Perimeter Packing",
          title: "Leaf Nodes at the Boundary",
          body: "Step 3 showed that negative curvature lowers tree distortion, yet curvature only helps once points spread far enough to feel it. **Tree Spread** sets the constant hyperbolic length of every parent-child edge constructed via **Mobius vector addition**.\n\nWhen spread is small, the entire tree stays trapped inside the tiny central disk where $1 - |x|^2 \\approx 1$ and geometry still behaves nearly Euclidean. Widening spread pushes deeper generations outward into the high-capacity boundary annulus where exponential perimeter room separates distant cousins effortlessly.",
          callout: "Notice how pushing outer leaves toward the rim unlocks the exponential capacity of the Poincare disk."
        }
      ],
      visibleControls: ["treeSpread", "curvatureK"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "You just saw why scale matters on a curved manifold. Any smooth curved surface looks approximately flat at tiny radii, so a compact tree clustered near zero fails to tap hyperbolic area growth. Enlarging the Mobius edge length pushes outer leaves into the dilated outer ring, increasing cousin geodesic separation relative to parent-child hops and slashing distortion.",
      takeaway: "Expanding tree edges into the dilated outer ring unlocks hyperbolic perimeter capacity and minimizes hierarchy distortion.",
      goal: {
        prompt: "Push the binary tree's outer leaves into the high-capacity boundary ring so green hyperbolic distortion drops below 0.085.",
        hint: "Raise the Tree Spread slider toward the upper end of its range and watch the outer purple nodes expand toward the unit circle.",
        check: (sim: LabG3Sim) => sim.view === "tree" && sim.treeSpread >= 0.95,
        progressText: (sim: LabG3Sim) => {
          const r = computeHyperbolicPoincare({
            p1: [sim.p1x, sim.p1y],
            p2: P2_FIXED,
            curvatureK: sim.curvatureK,
            treeSpread: sim.treeSpread
          });
          return `Spread = ${sim.treeSpread.toFixed(2)}, Hyp Distort = ${r.hypDistortion.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Radial Leaf Scaling",
        formula: "r_{\\text{leaf}} = \\tanh\\left( \\frac{\\text{spread} \\cdot \\text{depth}}{2} \\right)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "In a well-trained Poincare embedding of WordNet or a deep robot taxonomy, where do general root concepts sit compared to specific leaf concepts?",
        options: [
          "General root concepts sit near the origin while specific leaf concepts spread out near the outer boundary ring.",
          "Specific leaf concepts crowd at the exact origin while root concepts orbit the rim.",
          "All nodes lie along a single straight horizontal axis regardless of depth.",
          "Root concepts sit outside the unit disk where |x| > 1."
        ],
        correctIndex: 0,
        hint: "Match small ancestor counts to the compact center and exponentially many leaves to the spacious outer rim.",
        explanation: "Root and high-level categories sit near the center so they stay close to all descendants, while exponentially numerous specific leaves occupy the high-capacity outer boundary ring."
      }
    },
    {
      id: "step-5",
      title: "Isometry: Lorentz Sheet to Poincare Disk",
      body: "Steps 1 through 4 revealed both the power of the Poincare disk and its practical flaw: deep leaves crowd dangerously close to the unit circle $|x| = 1$, where $1 - |x|^2$ underflows in floating-point training. Switch **View Mode** to **Lorentz Sheet** to inspect the unbounded alternative side by side. The left panel renders the `2.5D` upper hyperboloid bowl $-x_0^2 + x_1^2 + x_2^2 = -1$ in **Minkowski space**, with dashed stereographic drop lines connecting orange $L(p_1)$ and purple $L(p_2)$ down to the Poincare disk on the right.\n\nPull draggable point $p_1$ outward into the outer third of the right disk and watch $L(p_1)$ climb freely up the unbounded hyperboloid wall without hitting any boundary barrier. Check the green parity readout at the bottom right to verify that Lorentz distance $d_L$ and Poincare distance $d_B$ remain locked identically (`Δ = 0e+0`).",
      tryPrompt: "Switch to Lorentz Sheet view and pull p1 into the outer third of the disk so L(p1) climbs the unbounded hyperboloid while both distances stay identical.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Concept Bridge",
          title: "Unfolding the Disk onto the Lorentz Hyperboloid",
          body: "Step 4 pushed outer leaves close to $|x| = 1$ to minimize distortion, which exposes a numerical precision limit of the Poincare disk: tiny float rounding errors near $|x| = 1$ cause $1 - |x|^2$ to underflow and corrupt gradients. That trouble is purely a coordinate-chart artifact.\n\nThe **Lorentz (hyperboloid) model** removes the boundary wall by unfolding the disk onto the smooth, unbounded upper sheet $-x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) in `3D` **Minkowski space**. Inverse **stereographic projection** from south pole `(-1, 0, 0)` maps every point one-to-one as an exact **isometry**, preserving geodesic distances identically while stabilizing Riemannian optimization.",
          callout: "Watch L(p1) climb freely up the 3D sheet as p1 nears the disk rim, with zero distance mismatch between models."
        }
      ],
      visibleControls: ["view", "p1x", "p1y"],
      visibleLayers: ["lorentz"],
      focusHandles: ["p1-handle"],
      whyExplanation: "You just verified the exact isometry between the Poincare ball and the Lorentz hyperboloid. As $p_1$ moves into the crowded outer ring of the disk, inverse stereographic projection lifts $L(p_1)$ smoothly upward along the unbounded hyperboloid bowl. Because both spaces share the exact same intrinsic curvature, Lorentz distance $\\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})$ matches Poincare distance to machine precision without risking boundary underflow.",
      takeaway: "Inverse stereographic projection maps the bounded Poincare disk isometrically onto the unbounded Lorentz sheet for stable training.",
      goal: {
        prompt: "Open Lorentz Sheet view and pull p1 outward into the dilated outer ring to watch L(p1) climb the hyperboloid at exact distance parity.",
        hint: "Select Lorentz Sheet in View Mode, then drag the orange p1 handle outward toward the outer third of the right Poincare disk.",
        check: (sim: LabG3Sim) => sim.view === "lorentz" && Math.hypot(sim.p1x, sim.p1y) >= 0.65,
        progressText: (sim: LabG3Sim) => `View: ${sim.view === "lorentz" ? "Lorentz Sheet" : sim.view}, r = ${Math.hypot(sim.p1x, sim.p1y).toFixed(2)}`
      },
      formalization: {
        label: "Lorentz-Poincare Isometry",
        formula: "d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}}) = d_{\\mathbb{B}}(\\Pi(u), \\Pi(v))",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Why do modern hyperbolic foundation models often perform gradient updates on the Lorentz hyperboloid rather than directly inside the Poincare ball?",
        options: [
          "The Lorentz model flattens negative curvature back to zero Euclidean curvature.",
          "The unbounded Lorentz sheet avoids floating-point crowding and division-by-zero near |x| = 1 while preserving exact hyperbolic distances.",
          "Poincare distances cannot be evaluated in fewer than four dimensions.",
          "The Lorentz sheet replaces every geodesic with a straight Euclidean line."
        ],
        correctIndex: 1,
        hint: "Compare what happens numerically near the bounded wall |x| = 1 versus climbing smoothly up an unbounded bowl.",
        explanation: "Because stereographic projection is an isometry, Lorentz and Poincare represent the exact same curved geometry, yet the unbounded hyperboloid avoids `1 - |x|^2` floating-point underflow during optimization."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Curvature Sign and Volume Growth",
      kicker: "Hyperbolic Geometry",
      question: "A geometric model must embed an exponentially branching tree with minimal distortion in low dimensions. What sectional curvature $K$ gives circumference exponential growth with radius?",
      options: [
        "Constant positive curvature ($K > 0$), like the surface of a sphere.",
        "Zero flat curvature ($K = 0$), like Euclidean paper.",
        "Constant negative curvature ($K < 0$), like the saddle-shaped hyperbolic plane.",
        "Randomly alternating curvature that averages to zero."
      ],
      correctIndex: 2,
      hint: "Compare perimeter growth on a sphere (shrinks), flat paper (linear 2*pi*r), and a hyperbolic surface (exponential).",
      explanation: "Constant negative curvature $K < 0$ causes circle circumference and area to grow exponentially with radius ($\\propto \\sinh(\\sqrt{|K|} r)$), naturally matching exponential tree branching."
    },
    {
      id: "quiz-2",
      title: "Geometry of Poincare Geodesics",
      kicker: "Geodesics",
      question: "Why does the shortest hyperbolic path between two off-center points in the Poincare disk bow inward toward the origin instead of following a straight chord?",
      options: [
        "Because points cannot cross the outer half of the disk legally.",
        "Because the conformal metric factor $2/(1 - |x|^2)$ makes travel near the rim far more expensive, so an inward circular arc orthogonal to the boundary is shorter.",
        "Because Mobius addition forces every curve to pass exactly through the origin (0, 0).",
        "Because Euclidean chords always have infinite length inside the unit circle."
      ],
      correctIndex: 1,
      hint: "Recall the circular-bay analogy comparing fast central water against slow muddy shoreline.",
      explanation: "Since the metric scales up rapidly toward $|x| = 1$, detouring inward along a circular arc orthogonal to the boundary minimizes the integrated hyperbolic path length."
    },
    {
      id: "quiz-3",
      title: "Minkowski Constraint of the Lorentz Sheet",
      kicker: "Lorentz Model",
      question: "Which Minkowski space equation defines the upper hyperboloid sheet used in the Lorentz model of unit-curvature hyperbolic space?",
      options: [
        "$x_0^2 + x_1^2 + x_2^2 = 1$ (the unit sphere).",
        "$-x_0^2 + x_1^2 + x_2^2 = -1$ with $x_0 \\ge 1$ (the upper hyperboloid sheet).",
        "$x_0^2 - x_1^2 - x_2^2 = 0$ (the null light cone).",
        "$x_0 + x_1 + x_2 = 1$ (a flat affine hyperplane)."
      ],
      correctIndex: 1,
      hint: "Remember that the time-like vertical axis x_0 carries a minus sign in the Minkowski quadratic form.",
      explanation: "The Lorentz model lives on the upper sheet ($x_0 \\ge 1$) of the hyperboloid $\\langle x, x \\rangle_{\\mathcal{L}} = -x_0^2 + x_1^2 + x_2^2 = -1$ in Minkowski space."
    },
    {
      id: "quiz-4",
      title: "Why Tree Spread Unlocks Negative Curvature",
      kicker: "Hierarchy Embeddings",
      question: "You embed a binary tree in a strongly curved hyperbolic disk ($K = -1.2$), yet distortion stays surprisingly high until you increase Tree Spread. Why?",
      options: [
        "Small trees break the Minkowski constraint on the hyperboloid.",
        "Mobius vector addition only works when radial spread exceeds 2.0.",
        "Curvature K automatically resets to zero when nodes sit close together.",
        "Near the origin ($|x| \\ll 1$), any smooth curved manifold looks locally flat, so nodes must expand into the outer annulus to benefit from exponential perimeter growth."
      ],
      correctIndex: 3,
      hint: "Check the conformal factor 2 / (1 - |x|^2) when |x| is tiny versus when |x| approaches the outer ring.",
      explanation: "In a tiny neighborhood of the origin, $1 - |x|^2 \\approx 1$ and hyperbolic space behaves almost like flat paper. Widening tree spread pushes outer leaves into the dilated outer ring where exponential volume separates branches cleanly."
    },
    {
      id: "quiz-5",
      title: "Poincare Boundary vs Lorentz Stability",
      kicker: "Optimization",
      question: "When training hyperbolic embeddings for a deep hierarchy, why does optimizing on the Lorentz hyperboloid avoid a major failure mode of the Poincare ball without changing any distances?",
      options: [
        "Inverse stereographic projection is an exact isometry that unfolds the numerically crowded |x| = 1 rim onto an unbounded smooth sheet, avoiding 1 - |x|^2 underflow.",
        "The Lorentz hyperboloid rounds all hyperbolic distances down to integers.",
        "The Poincare ball is only valid for trees with at most 3 levels.",
        "Lorentz optimization uses standard Euclidean vector addition without any manifold projection."
      ],
      correctIndex: 0,
      hint: "Recall what happened to L(p1) and the parity readout Delta = 0e+0 in Step 5.",
      explanation: "Stereographic projection maps the Poincare disk isometrically onto the Lorentz sheet, matching every distance identically while removing the finite boundary wall where $1 - |x|^2$ underflows in floating-point training."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Exponential Volume Growth and Tree Embeddability",
      category: "theory",
      markdown: "In `2D` space of constant Gaussian curvature $K = -c < 0$, the circumference of a geodesic circle of hyperbolic radius $R$ is $C(R) = \\frac{2\\pi}{\\sqrt{c}} \\sinh(\\sqrt{c} R) \\sim \\frac{\\pi}{\\sqrt{c}} e^{\\sqrt{c} R}$, and its area grows exponentially at the same rate. Sarkar's construction proves that any finite weighted tree can be embedded into the `2D` hyperbolic plane $\\mathbb{H}^2$ with arbitrarily small multiplicative distortion $(1 + \\epsilon)$, whereas Euclidean space requires dimension growing with tree size to avoid distortion.",
      formula: "C_{\\text{hyp}}(R) = \\frac{2\\pi}{\\sqrt{|K|}} \\sinh\\!\\left(\\sqrt{|K|}\\, R\\right) \\gg C_{\\text{euc}}(R) = 2\\pi R",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Conformal Metric Tensor of the Poincare Ball",
      category: "theory",
      markdown: "The $d$-dimensional Poincare ball of curvature $K = -c < 0$ is the open ball $\\mathbb{B}_c^d = \\{x \\in \\mathbb{R}^d : c\\|x\\|^2 < 1\\}$ equipped with the Riemannian metric $g_x^c = \\lambda_x^2 g^E$, where $g^E = I_d$ is the Euclidean metric and $\\lambda_x = 2 / (1 - c\\|x\\|^2)$ is the **conformal factor**. Because $g_x^c$ is a positive scalar multiple of $I_d$ at every point $x$, angles between tangent vectors equal their Euclidean angles, while infinitesimal lengths scale by $\\lambda_x \\to \\infty$ at the boundary.",
      formula: "g_x^c = \\left(\\frac{2}{1 - c\\|x\\|^2}\\right)^2 I_d, \\qquad \\lambda_x = \\frac{2}{1 - c\\|x\\|^2}",
      citations: ["nickel2017poincare", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Mobius Gyrovector Addition and Orthogonal Geodesics",
      category: "theory",
      markdown: "In the Poincare ball of curvature $-c$, ordinary vector addition leaves the ball and breaks isometry. Instead, **Mobius addition** $u \\oplus_c v$ forms a non-associative, non-commutative gyrovector space whose left translations $v \\mapsto u \\oplus_c v$ are exact hyperbolic isometries. Geodesics passing through $u$ and $v$ are circular arcs intersecting the sphere $\\|x\\| = 1/\\sqrt{c}$ orthogonally, which can be mapped to a straight diameter via $-u \\oplus_c v$ to compute closed-form distances.",
      formula: "u \\oplus_c v = \\frac{(1 + 2c\\langle u,v\\rangle + c\\|v\\|^2)u + (1 - c\\|u\\|^2)v}{1 + 2c\\langle u,v\\rangle + c^2\\|u\\|^2\\|v\\|^2}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Minkowski Inner Product and the Lorentz Hyperboloid",
      category: "architecture",
      markdown: "The Lorentz model embeds $\\mathbb{H}^d$ into $\\mathbb{R}^{d+1}$ with the indefinite **Minkowski bilinear form** $\\langle u, v \\rangle_{\\mathcal{L}} = -u_0 v_0 + \\sum_{i=1}^d u_i v_i$. Restricting this form to tangent spaces of the upper sheet $\\mathcal{L}^d = \\{x \\in \\mathbb{R}^{d+1} : \\langle x, x \\rangle_{\\mathcal{L}} = -1,\\; x_0 > 0\\}$ yields a strictly positive-definite Riemannian metric of constant curvature $-1$. Geodesic distance simplifies to a single inverse hyperbolic cosine with no singular denominator.",
      formula: "\\langle u, v \\rangle_{\\mathcal{L}} = -u_0 v_0 + u_1 v_1 + u_2 v_2, \\qquad d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Hyperbolic Graph Neural Networks and Foundation Models",
      category: "systems",
      markdown: "Hyperbolic GNNs perform feature transformation and neighborhood aggregation inside tangent spaces via the Riemannian logarithmic map $\\log_x$ and exponential map $\\exp_x$, or directly on the Lorentz sheet via Lorentz linear layers. Snoek et al. (2026) and hyperbolic vision-language backbones show that embedding hierarchical concepts in hyperbolic space preserves entailment cones, cuts embedding dimensionality sharply, and reduces oversmoothing on tree-like graphs compared to flat Euclidean GNNs.",
      formula: "h_v^{(l+1)} = \\exp_o^c\\!\\left(\\sum_{u \\in \\mathcal{N}(v)} w_{vu}\\, \\log_o^c\\!\\left(h_u^{(l)}\\right)\\right)",
      citations: ["snoek2026uvafomo", "kipf2017gcn"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Curvature Scaling and Geodesic Bending Radius",
      category: "theory",
      markdown: "Varying curvature $K = -c < 0$ scales the effective Poincare disk radius to $1/\\sqrt{c}$ (equivalently, scaling coordinates by $\\sqrt{c}$ inside the unit disk). As $|K| \\to 0$, $\\frac{2}{\\sqrt{c}}\\operatorname{artanh}(\\sqrt{c}\\|u - v\\|) \\to 2\\|u - v\\|$, recovering flat Euclidean geometry smoothly. Conversely, making $K$ strongly negative shrinks the center of the orthogonal circle defining the geodesic arc, pulling the shortest path sharply inward toward the origin.",
      formula: "\\lim_{c \\to 0^+} \\frac{2}{\\sqrt{c}} \\operatorname{artanh}\\!\\left(\\sqrt{c}\\|-u \\oplus_c v\\|\\right) = 2\\|u - v\\|_2",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Radial Geodesic Distance Integral to Infinity",
      category: "theory",
      markdown: "Along a radial ray from the origin $0$ to radius $r \\in [0, 1)$ in the unit-curvature Poincare disk, the infinitesimal arc length is $ds = \\frac{2\\,dr}{1 - r^2}$. Integrating from $0$ to $r$ gives exact hyperbolic radius $d_{\\mathbb{B}}(0, r) = 2\\operatorname{artanh}(r) = \\ln\\frac{1 + r}{1 - r}$. At $r = 0.5$, distance is `1.10`; at $r = 0.9$, it reaches `2.94`; at $r = 0.999$, it jumps to `7.60`, proving the unit circle is an infinite ideal boundary.",
      formula: "d_{\\mathbb{B}}(0, r) = \\int_0^r \\frac{2\\,dt}{1 - t^2} = \\ln\\!\\left(\\frac{1 + r}{1 - r}\\right) = 2\\operatorname{artanh}(r)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Closed-Form Poincare Distance and Boundary Sensitivity",
      category: "systems",
      markdown: "Nickel and Kiela (2017) compute pairwise Poincare distances using the closed-form $\\operatorname{arcosh}$ formula below. Differentiating with respect to $u$ introduces factors of $(1 - \\|u\\|^2)^{-2}$: in `fp32` arithmetic, once $\\|u\\| > 1 - 10^{-5}$, the denominator loses mantissa bits and gradients can overflow to `NaN`. Implementations therefore clip norms strictly below $1 - \\epsilon$ or perform updates in `fp64` / Lorentz coordinates.",
      formula: "d_{\\mathbb{B}}(u, v) = \\operatorname{arcosh}\\!\\left(1 + \\frac{2\\|u - v\\|^2}{(1 - \\|u\\|^2)(1 - \\|v\\|^2)}\\right)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Scale-Invariant Average Distortion Metric",
      category: "theory",
      markdown: "Because multiplying all coordinates in Euclidean space changes raw distances without changing shape, fair geometric comparison uses optimal scale-normalized average distortion: find the scalar $\\gamma^* > 0$ minimizing mean relative error between $\\gamma d_{\\text{embed}}(u,v)$ and discrete graph hop count $d_{\\text{tree}}(u,v)$ across all node pairs. In `step-3`, flat Euclidean paper hits a structural floor near `0.145` on the 15-node binary tree regardless of scaling, whereas hyperbolic curvature drops distortion well below `0.10`.",
      formula: "\\epsilon_{\\text{avg}} = \\min_{\\gamma > 0}\\; \\frac{1}{|\\mathcal{P}|} \\sum_{(u,v) \\in \\mathcal{P}} \\left|\\frac{\\gamma\\, d_{\\text{embed}}(u,v)}{d_{\\text{tree}}(u,v)} - 1\\right|",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Sarkar's Mobius Tree Construction Algorithm",
      category: "architecture",
      markdown: "The binary tree rendered in `Tree Hierarchy` view follows Sarkar's combinatorial embedding algorithm: place the root at the origin, place its children evenly spaced on a circle of hyperbolic step length $\\tau$, and for each child $p$, translate $p$ to the origin via Mobius shift $-p \\oplus \\cdot$, place its grandchildren in a cone pointing away from its parent at step $\\tau$, and translate back via $p \\oplus \\cdot$. Because Mobius translation is an isometry, every single parent-child edge has exact hyperbolic length $\\tau$.",
      formula: "x_{\\text{child}} = x_{\\text{parent}} \\oplus_c \\left(\\tanh\\!\\left(\\frac{\\sqrt{c}\\,\\tau}{2}\\right) \\hat{u}_\\theta\\right)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Gromov Delta-Hyperbolicity and Scale Sensitivity",
      category: "theory",
      markdown: "A metric space is **delta-hyperbolic** (parameterized by $\\delta \\ge 0$ in Gromov's sense) if every geodesic triangle is $\\delta$-thin: any point on one side lies within distance $\\delta$ of the union of the other two sides (exact trees have $\\delta = 0$). Rescaling all edge lengths by a factor $\\tau$ (controlled by `Tree Spread`) scales the ratio between edge length and curvature radius $1/\\sqrt{|K|}$: larger $\\tau \\sqrt{|K|}$ makes hyperbolic triangles thinner relative to edge lengths, pushing hyperbolic geodesic triangles closer to exact tree branching.",
      formula: "d_{\\text{hyp}}(u, v) \\approx d_{\\text{hyp}}(u, \\text{lca}(u,v)) + d_{\\text{hyp}}(\\text{lca}(u,v), v) - O\\!\\left(\\frac{1}{\\sqrt{|K|}}\\right)",
      citations: ["nickel2017poincare", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Precision vs Distortion Tradeoff in Deep Trees",
      category: "systems",
      markdown: "Increasing `Tree Spread` reduces mathematical distortion monotonically by driving leaves closer to $|x| = 1$, yet exposes a real systems tradeoff on finite-precision GPUs. Since Euclidean distance from the boundary shrinks as $1 - r_{\\text{leaf}} \\approx 2\\exp(-\\text{spread} \\cdot \\text{depth})$, `fp32` precision (24 mantissa bits) runs out of distinct radii past hyperbolic radius $\\approx 16$. Practitioners resolve this by tuning spread moderately, using `fp64` for large taxonomies, or moving embeddings onto the Lorentz sheet.",
      formula: "1 - \\tanh\\!\\left(\\frac{\\tau d}{2}\\right) = \\frac{2}{e^{\\tau d} + 1} \\approx 2 e^{-\\tau d}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Exact Stereographic Isometry Between Lorentz and Poincare",
      category: "theory",
      markdown: "Mapping a point $(x_0, x_1, \\dots, x_d)$ on the Lorentz upper sheet $\\mathcal{L}^d$ to the Poincare ball $\\mathbb{B}^d$ sends a ray from the south pole $(-1, 0, \\dots, 0)$ through $x$ onto the equatorial plane $x_0 = 0$, giving $\\Pi(x) = (x_1, \\dots, x_d)/(x_0 + 1)$. Its exact inverse lifts $y \\in \\mathbb{B}^d$ via $\\Pi^{-1}(y) = \\frac{1}{1 - \\|y\\|^2}(1 + \\|y\\|^2, 2y_1, \\dots, 2y_d)$. Direct algebraic substitution verifies $-\\langle \\Pi^{-1}(u), \\Pi^{-1}(v) \\rangle_{\\mathcal{L}} = 1 + \\frac{2\\|u - v\\|^2}{(1 - \\|u\\|^2)(1 - \\|v\\|^2)}$, proving exact distance parity.",
      formula: "\\Pi(x_0, \\mathbf{x}) = \\frac{\\mathbf{x}}{x_0 + 1}, \\qquad \\Pi^{-1}(y) = \\left(\\frac{1 + \\|y\\|^2}{1 - \\|y\\|^2},\\; \\frac{2y}{1 - \\|y\\|^2}\\right)",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Riemannian Stochastic Gradient Descent on the Lorentz Sheet",
      category: "systems",
      markdown: "To optimize weights on $\\mathcal{L}^d$, Riemannian SGD computes the ambient Euclidean gradient $g_E = \\nabla \\mathcal{L}(x)$, applies the Minkowski metric signature $g_{\\mathcal{L}} = (-g_{E,0}, g_{E,1}, \\dots, g_{E,d})$, projects onto the tangent space via $v = g_{\\mathcal{L}} + \\langle x, g_{\\mathcal{L}} \\rangle_{\\mathcal{L}} x$, and steps along the exact geodesic using the Lorentz exponential map $\\exp_x(-\\eta v)$. Because $\\cosh$ and $\\sinh$ stay smooth across unbounded $x_0 \\ge 1$, training avoids boundary clipping completely.",
      formula: "\\exp_x(v) = \\cosh(\\|v\\|_{\\mathcal{L}})\\, x + \\sinh(\\|v\\|_{\\mathcal{L}})\\, \\frac{v}{\\|v\\|_{\\mathcal{L}}}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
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
