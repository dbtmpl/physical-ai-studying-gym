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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Hyperbolic Poincare & Lorentz",
      body: "Knowledge taxonomies, phylogenetic trees, and robotic scene graphs branch exponentially, yet flat Euclidean space runs out of perimeter room almost immediately. In this lab, you will explore **hyperbolic geometry** inside the Poincare unit disk, seeing how constant negative curvature curves shortest paths, embeds trees with low distortion, and unfolds cleanly onto the unbounded Lorentz hyperboloid. We care because matching latent geometry to hierarchical data slashes embedding dimensions and distortion.",
      callout: "Constant negative curvature, orthogonal Poincare geodesics, Lorentz hyperboloid sheet, and low-distortion tree embeddings.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Exponential Growth",
      title: "Why Hierarchies Break Euclidean Space",
      body: "Picture drawing a deep family tree on flat paper. A binary tree produces $2^d$ leaves at depth $d$, whereas a flat circle's circumference grows only linearly ($C_{\\text{euc}}(R) = 2\\pi R$, **Gaussian curvature** $K = 0$), forcing distant cousins to crowd together.\n\n**Hyperbolic space** uses **constant negative curvature** $K = -c < 0$ so circumference grows exponentially with radius $R$: $C_{\\text{hyp}}(R) = \\frac{2\\pi}{\\sqrt{|K|}} \\sinh(\\sqrt{|K|}\\, R)$. On the left right now, the circle shows the **Poincare unit disk** at $K = -1.50$: the solid blue shortest path between draggable orange $p_1$ and fixed purple $p_2$ bows sharply inward relative to the dashed gray flat chord. On the right, hyperbolic distance (`2.32`) already dwarfs Euclidean distance (`1.05`). Next, we see how infinite space fits inside radius `1`.",
      callout: "Negative curvature yields exponential circumference $C_{\\text{hyp}}(R) \\propto \\sinh(\\sqrt{|K|} R)$, matching tree fan-out where flat paper crowds leaves.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.55, p1y: 0.45, treeSpread: 0.85 }
    },
    {
      id: "intro-2",
      kicker: "Tree Capacity",
      title: "Constant Negative Curvature",
      body: "Slide 1 showed that negatively curved space gives branching trees exponential perimeter room. How can an infinite plane fit inside the open unit disk $|x| < 1$ on screen? The **Poincare disk** is a **conformal** map (preserving all local angles) whose local ruler stretches by the **conformal metric factor** $\\lambda_x = 2 / (1 - |x|^2)$, giving $ds^2 = \\lambda_x^2 (dx_1^2 + dx_2^2)$.\n\nLet's gut-check both limits of $\\lambda_x$. Near the center ($|x| = 0$), $\\lambda_0 = 2$ and space looks nearly flat; near the rim ($|x| \\to 1$), $1 - |x|^2 \\to 0$ stretches every pixel toward infinite true length, pushing the circle $|x| = 1$ infinitely far away.\n\nOn screen right now, a 15-node binary tree places its orange root near the center and fans purple leaves across that spacious outer ring. Green **Hyperbolic Distort** (`0.092`) drops well below flat red **Euclidean Distort** (`0.145`). Next, we inspect exact shortest paths and curved vector addition inside the disk.",
      callout: "The conformal metric $ds = \\frac{2\\,|dx|}{1 - |x|^2}$ stretches boundary pixels toward infinity, packing infinite tree room inside $|x| < 1$.",
      presetPatch: { view: "tree", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-3",
      kicker: "Orthogonal Geodesics",
      title: "Circular Arcs and Mobius Addition",
      body: "Slide 2 showed that pixels near the rim $|x| = 1$ cost far more true distance than pixels near the center. Picture swimming inward through clear central water to avoid thick mud along a circular shoreline.\n\nIn the exact same way, the shortest hyperbolic path (**geodesic**) between off-center points $p_1$ and $p_2$ bows inward as a solid blue circular arc that meets the boundary $|x| = 1$ at exact $90^\\circ$ angles (or runs straight if passing through the origin).\n\nBecause ordinary addition $u + v$ can push points outside $|x| < 1$ and scramble lengths, hyperbolic neural networks use **Mobius addition** $u \\oplus v$, a curved translation that always stays inside the disk. That gives the closed-form distance $d_K(u, v) = \\frac{2}{\\sqrt{|K|}} \\operatorname{artanh}(\\|-u \\oplus v\\|)$ in normalized disk coordinates. Look at the solid blue arc versus the dashed gray chord on screen; next we hit the floating-point wall right against the rim.",
      callout: "Poincare geodesics meet $|x| = 1$ orthogonally, and Mobius addition $u \\oplus v$ gives closed-form distance $d_K(u, v)$ inside the disk.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "Lorentz Sheet",
      title: "The Hyperboloid Model and Minkowski Space",
      body: "Slides 1 through 3 built intuition inside the bounded Poincare disk, yet optimizing deep embeddings near $|x| = 1$ hits a numerical coordinate artifact: $1 - |x|^2$ underflows in floating-point arithmetic and makes gradients explode. That instability comes purely from squeezing infinity into a bounded circle, not from hyperbolic space itself.\n\nHow do we remove that boundary wall? Unfold $\\mathbb{H}^2$ onto the smooth, unbounded upper bowl $\\langle x, x \\rangle_{\\mathcal{L}} = -x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) inside `3D` **Minkowski space**. This chart is the **Lorentz (hyperboloid) model**, where distance simplifies to $d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})$ with no singular denominator.\n\nOn screen right now, dashed stereographic drop lines map orange $L(p_1)$ and purple $L(p_2)$ down to the Poincare disk via $\\Pi(x_0, \\mathbf{x}) = \\mathbf{x}/(x_0 + 1)$, an exact **isometry** matching distances identically (`Δ = 0e+0`). Next, we connect both charts to hierarchical machine learning.",
      callout: "Stereographic projection maps the unbounded Lorentz sheet $-x_0^2 + x_1^2 + x_2^2 = -1$ isometrically onto the Poincare disk with zero distance mismatch.",
      manimVideo: {
        src: "manim/labG3_lorentz_poincare_isometry_3d.mp4",
        caption: "Stereographic projection through Minkowski apex (-1, 0, 0) maps the unbounded 3D Lorentz sheet isometrically onto the Poincare disk, unfolding rim crowding into smooth 3D coordinates."
      },
      presetPatch: { view: "lorentz", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-5",
      kicker: "Graph Representations",
      title: "Connecting Graph Embeddings to GNNs",
      body: "Slide 4 showed that the Poincare disk and Lorentz hyperboloid are isometric views of the exact same negatively curved geometry. To score how faithfully an embedding preserves a discrete hierarchy (like WordNet taxonomies, phylogenies, or robot scene graphs), we measure scale-normalized **average distortion** $\\epsilon = \\min_{\\gamma > 0} \\frac{1}{|\\mathcal{P}|} \\sum_{(u,v)} |\\gamma d_{\\text{embed}}(u,v) / d_{\\text{tree}}(u,v) - 1|$, where `0.000` means exact hop preservation.\n\nFlat Euclidean embeddings waste hundreds of dimensions trying to separate exponentially growing leaves. Hyperbolic embeddings keep ancestors near the origin and fan descendants around the outer ring so cousin geodesics naturally route near their shared parent.\n\nOn screen at $K = -2.0$, green hyperbolic distortion drops sharply below red Euclidean distortion. These curved latent spaces pair naturally with the graph message-passing architectures of [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing). Next, you take the controls.",
      callout: "Matching negative curvature to hierarchical branching slashes average metric distortion in low-dimensional embeddings.",
      presetPatch: { view: "tree", curvatureK: -2.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.95 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Curvature Scaling on the Poincare Disk",
      body: "Slide 3 introduced Poincare geodesic distance $d_K(u, v) = \\frac{2}{\\sqrt{|K|}} \\operatorname{artanh}(\\|-u \\oplus v\\|)$ for normalized disk coordinates $u, v \\in \\mathbb{B}_1^2$ representing physical ball coordinates $x = u/\\sqrt{|K|}$ of radius $R_{\\text{ball}} = 1/\\sqrt{|K|}$. Right now **Curvature** $K$ sits at `-0.05` (large curvature radius $1/\\sqrt{0.05} \\approx 4.47$), giving `Hyperbolic Dist = 10.72` versus `Euclidean Dist = 0.95` between orange $p_1$ and purple $p_2$.\n\nA student inspects this baseline and predicts that making curvature $K$ much more negative (past unit curvature $K = -1.0$) while holding the normalized unit-disk positions $p_1, p_2$ fixed will push `Hyperbolic Dist` even higher above `10.72`.\n\nFalsify their prediction by exploring the strongly negatively curved regime past unit curvature and checking how the distance bar actually scales.",
      tryPrompt: "Falsify the student's distance-growth claim at fixed normalized disk coordinates by moving into the strongly negatively curved regime past unit curvature.",
      presetPatch: { view: "geodesic", curvatureK: -0.05, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      visibleControls: ["curvatureK", "p1x", "p1y"],
      visibleLayers: ["geodesic"],
      focusHandles: ["p1-handle"],
      whyExplanation: "You just falsified the naive intuition about curvature scaling on normalized coordinates. Because the Poincare ball of curvature $K = -c$ has radius $1/\\sqrt{c}$, holding normalized coordinates $u = \\sqrt{c}\\, x$ fixed while increasing $|K|$ shrinks the curvature radius $1/\\sqrt{|K|}$ and scales $d_K$ strictly down as $1/\\sqrt{|K|}$ (from `10.72` at $K = -0.05$ down below `2.19` at $K \\le -1.20$).\n\nBy contrast, when physical tree edge lengths $\\tau$ are held fixed in tangent space (as in Tree view), stronger $|K|$ accelerates exponential area growth $\\sinh(\\sqrt{|K|}\\, R)$. In practice, models either fix $K = -1$ and learn embedding norms or learn $K$ explicitly to match data hyperbolicity.",
      takeaway: "At fixed normalized disk coordinates, increasing |K| shrinks curvature radius 1/sqrt(|K|) and scales geodesic distance down as 1/sqrt(|K|).",
      goal: {
        prompt: "Falsify the distance-growth prediction by reaching a strongly negatively curved regime past unit curvature.",
        hint: "In $d_K(u, v) = \\frac{2}{\\sqrt{|K|}} \\operatorname{artanh}(\\|-u \\oplus v\\|)$ with normalized $u, v$ held fixed, does making $|K|$ larger increase or decrease the $2/\\sqrt{|K|}$ factor?",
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
        question: "Holding normalized unit-disk positions $u, v \\in \\mathbb{B}_1^2$ fixed, you quadruple curvature magnitude from $K = -1.0$ to $K = -4.0$. How does the Poincare geodesic distance $d_K(u/\\sqrt{|K|}, v/\\sqrt{|K|})$ change?",
        options: [
          "It quadruples (`4x`) because distance scales linearly with $|K|$.",
          "It is cut exactly in half (`0.5x`), because intrinsic distance scales with the curvature radius $1/\\sqrt{|K|}$.",
          "It stays unchanged because normalized unit-disk coordinates cancel out $|K|$ completely.",
          "It doubles (`2x`) because $\\operatorname{artanh}$ scales with $\\sqrt{|K|}$."
        ],
        correctIndex: 1,
        hint: "In $d_K = \\frac{2}{\\sqrt{|K|}} \\operatorname{artanh}(\\|-u \\oplus v\\|)$, how does $1/\\sqrt{|K|}$ change when $|K|$ changes from `1` to `4`?",
        explanation: "Inside the $\\operatorname{artanh}$ argument, the $\\sqrt{|K|}$ factors cancel identically in normalized coordinates $u = \\sqrt{|K|} x$, leaving an overall prefactor $1/\\sqrt{|K|}$. Quadrupling $|K|$ from `1` to `4` halves the geodesic distance."
      }
    },
    {
      id: "step-2",
      title: "Hyperbolic Distance Explosion Near Boundary",
      body: "Step 1 examined curvature scaling at fixed disk points. Now curvature stays fixed at $K = -1.50$, while draggable orange point $p_1$ starts inside the quiet center at `(0.25, 0.20)` (radius $r \\approx 0.32$). Purple `Hyperbolic Dist = 1.52` is roughly twice blue `Euclidean Dist = 0.78`.\n\nA colleague notes that `1.52 / 0.78 ≈ 2.0` matches the conformal factor $\\lambda_0 = 2$ at the origin, and claims that hyperbolic distance stays roughly twice Euclidean chord length everywhere inside the unit disk.\n\nFalsify their constant-ratio claim by repositioning $p_1$ into the outer third of the disk ($r \\ge 0.65$) and comparing how fast the two distance bars grow.",
      tryPrompt: "Falsify the constant `2x` ratio claim by moving $p_1$ into the dilated outer third of the disk where hyperbolic distance surges past Euclidean chord length.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.25, p1y: 0.2, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Distance Metric",
          title: "Stretching Space Near the Boundary",
          body: "Step 1 isolated how curvature radius $1/\\sqrt{|K|}$ scales distance globally. Now hold curvature fixed and compare center versus boundary radii. On flat paper, a visual step of `0.1` units covers identical length everywhere; inside the Poincare unit disk, the conformal metric factor $\\lambda_x = 2 / (1 - |x|^2)$ diverges as radius $r = |x| \\to 1$.\n\nIntegrating $ds = 2\\,dr/(1 - r^2)$ radially from $0$ to $r$ gives $d_{\\mathbb{B}}(0, r) = 2\\operatorname{artanh}(r) = \\ln\\frac{1 + r}{1 - r}$, which blows up to infinity at $r = 1$. Thus the unit circle is an infinitely distant boundary, and tiny visual steps near the rim cross huge hyperbolic distances.",
          callout: "Radial Poincare distance $d_{\\mathbb{B}}(0, r) = \\ln\\frac{1+r}{1-r}$ diverges at $r = 1$, making the outer third vastly larger than the center."
        }
      ],
      visibleControls: ["p1x", "p1y", "curvatureK"],
      visibleLayers: ["distance"],
      focusHandles: ["p1-handle"],
      whyExplanation: "You just refuted the constant `2x` ratio claim and felt the diverging conformal metric directly. Integrating $2 / (1 - r^2)$ gives $2\\operatorname{artanh}(r) = \\ln\\frac{1+r}{1-r}$, which climbs gently near zero yet shoots vertically as $r \\to 1$.\n\nOnce $p_1$ enters $r \\ge 0.65$, hyperbolic distance accelerates rapidly while Euclidean chord length barely nudges upward. The practical systems caveat is that this exact boundary compression starves `fp32` mantissa precision near $r = 1$.",
      takeaway: "The conformal factor 2/(1 - |x|^2) makes hyperbolic distance diverge as |x| approaches 1, creating massive outer volume at the cost of fp32 boundary precision.",
      goal: {
        prompt: "Falsify the constant-ratio claim by placing $p_1$ inside the outer third of the unit disk where hyperbolic distance surges relative to Euclidean length.",
        hint: "What happens to the denominator $1 - |x|^2$ inside $\\lambda_x = 2/(1 - |x|^2)$ when $p_1$'s radial distance $r = \\sqrt{p_{1x}^2 + p_{1y}^2}$ exceeds `0.65`?",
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
        question: "In the unit-curvature Poincare disk ($K = -1$), compare two radial segments: Segment A runs from $r = 0.0$ to $r = 0.5$ (Euclidean span `0.5`), and Segment B runs from $r = 0.5$ to $r = 0.9$ (smaller Euclidean span `0.4`). Using $d_{\\mathbb{B}}(0, r) = \\ln\\frac{1+r}{1-r}$, which segment is longer hyperbolically?",
        options: [
          "Segment B is much longer (`1.85` vs `1.10`), because $\\ln(1.9/0.1) - \\ln(1.5/0.5) = \\ln(19) - \\ln(3) \\approx 1.85 > \\ln(3) \\approx 1.10$.",
          "Segment A is longer (`1.10` vs `0.88`), because its Euclidean span `0.5` is larger than `0.4`.",
          "Both segments have identical hyperbolic length because conformal maps preserve all ratios of radial spans.",
          "Segment B has negative hyperbolic length because $r = 0.9$ exceeds the critical radius $1/\\sqrt{2}$."
        ],
        correctIndex: 0,
        hint: "Compute $\\ln\\frac{1+0.5}{1-0.5} = \\ln 3$ for Segment A and $\\ln\\frac{1+0.9}{1-0.9} - \\ln 3 = \\ln(19/3)$ for Segment B?",
        explanation: "Segment A spans $d_{\\mathbb{B}}(0, 0.5) = \\ln 3 \\approx 1.10$, while Segment B spans $d_{\\mathbb{B}}(0.5, 0.9) = \\ln 19 - \\ln 3 = \\ln(19/3) \\approx 1.85$. Even though Segment B looks shorter in pixels, the diverging conformal factor makes it nearly `70%` longer hyperbolically."
      }
    },
    {
      id: "step-3",
      title: "Low-Distortion Tree Hierarchy Embeddings",
      body: "Steps 1 and 2 analyzed single geodesic pairs. Now we enter **Tree Hierarchy** view, embedding a 15-node binary tree via Sarkar's Mobius construction (constant hyperbolic edge length per parent-child hop). Right now curvature starts nearly flat at $K = -0.10$, so green **Hyperbolic Distort** (`0.133`) sits almost tied with red **Euclidean Distort** (`0.145`).\n\nAn engineer glances at `0.133` versus `0.145` and argues that hyperbolic geometry offers less than a `10%` distortion advantage over flat Euclidean space for tree hierarchies.\n\nFalsify their conclusion by finding a curvature regime where exponential perimeter growth slashes green hyperbolic distortion below `0.10`.",
      tryPrompt: "Falsify the small-advantage claim in Tree Hierarchy view by finding a negative curvature regime where green hyperbolic distortion drops below `0.10`.",
      presetPatch: { view: "tree", curvatureK: -0.1, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Tree Distortion",
          title: "Embedding Trees Without Crowding",
          body: "How do we score whether a continuous manifold faithfully represents a discrete hierarchy like a taxonomy or robot joint tree? We compute scale-normalized **average distortion** $\\epsilon_{\\text{avg}} = \\min_{\\gamma > 0} \\frac{1}{|\\mathcal{P}|} \\sum_{(u,v)} |\\gamma d_{\\text{embed}}(u,v)/d_{\\text{tree}}(u,v) - 1|$, where `0.000` means exact hop preservation.\n\nOn flat `2D` paper, linear perimeter ($2\\pi R$) crowds cousin leaves from separate branches, locking Euclidean distortion near a structural floor of `0.145`. Steepening negative curvature increases $\\tau\\sqrt{|K|}$ so hyperbolic circumference $\\sinh(\\sqrt{|K|} R)$ expands exponentially and separates sibling subtrees cleanly.",
          callout: "Strong negative curvature expands outer perimeter exponentially, breaking past the flat Euclidean distortion floor of `0.145`."
        }
      ],
      visibleControls: ["view", "curvatureK", "treeSpread"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "You just falsified the small-advantage claim. At $K = -0.10$, the tree's physical edge lengths are tiny compared to the curvature radius $1/\\sqrt{0.10} \\approx 3.16$, so the tree barely feels hyperbolic geometry and nearly ties flat Euclidean distortion (`0.133` vs `0.145`).\n\nReaching $K \\le -1.0$ brings $\\tau\\sqrt{|K|}$ into the exponential regime of $\\sinh(\\sqrt{|K|} R)$, cutting distortion below `0.092` (over `36%` lower than Euclidean). The honest tradeoff is geometry alignment: on a flat `2D` grid or cycle, negative curvature worsens distortion compared to flat or spherical spaces.",
      takeaway: "Negative curvature slashes tree distortion far below Euclidean floors once edge lengths become comparable to the curvature radius 1/sqrt(|K|).",
      goal: {
        prompt: "Falsify the small-advantage claim in Tree Hierarchy view by reaching a curvature regime where green hyperbolic distortion drops clearly below `0.10`.",
        hint: "If flat-limit distortion (`0.133`) occurs when edge length $\\tau$ is tiny compared to curvature radius $1/\\sqrt{|K|}$, how should $|K|$ change to activate exponential circumference $\\sinh(\\sqrt{|K|} R)$?",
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
        question: "A team sees hyperbolic embeddings slash distortion on a hierarchical taxonomy and proposes switching ALL their graph models, including a `2D` regular finite-element square grid, from Euclidean space to a `2D` Poincare disk. What is the flaw in that proposal?",
        options: [
          "A `2D` square grid has polynomial area growth ($\\sim R^2$) and 4-cycles, which match flat Euclidean curvature $K = 0$ rather than exponential negative curvature, so hyperbolic space introduces extra distortion on grid cycles.",
          "Finite-element grids cannot be mapped into $|x| < 1$ because Poincare disks forbid nodes of degree `4`.",
          "Hyperbolic distance is always smaller than Euclidean distance, making grid edges collapse to zero.",
          "Hyperbolic spaces only exist in dimension $d = 2$ and cannot represent `3D` meshes."
        ],
        correctIndex: 0,
        hint: "Compare how fast the number of grid nodes within $R$ hops grows on a `2D` lattice ($\\propto R^2$) versus a tree ($\\propto 2^R$) and match each to the manifold curvature $K$?",
        explanation: "Embedding fidelity requires matching manifold curvature to graph geometry: trees grow exponentially (favoring $K < 0$), cycles and spherical meshes favor $K > 0$, and flat lattices grow polynomially (favoring $K = 0$). Forcing a flat grid into $K < 0$ distorts its 4-cycles."
      }
    },
    {
      id: "step-4",
      title: "Leaf Crowding and Tree Spread",
      body: "Step 3 showed that strong negative curvature ($K \\le -1.0$) unlocks exponential perimeter growth. Here curvature is already strong at $K = -1.20$, yet the 15-node binary tree sits huddled near the disk center at **Tree Spread** `0.60`, leaving green **Hyperbolic Distort** stuck at `0.104`.\n\nA student argues that because average distortion $\\epsilon_{\\text{avg}}$ already divides out the optimal global scale $\\gamma^*$, expanding or shrinking the tree's edge length (`Tree Spread`) at fixed $K = -1.20$ cannot change distortion at all.\n\nFalsify their scale-invariance claim by finding a tree scale where green hyperbolic distortion drops below `0.085`.",
      tryPrompt: "Falsify the scale-invariance claim at fixed $K = -1.20$ by finding a tree scale where green hyperbolic distortion drops below `0.085`.",
      presetPatch: { view: "tree", curvatureK: -1.2, p1x: 0.45, p1y: 0.35, treeSpread: 0.6 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Perimeter Packing",
          title: "Leaf Nodes at the Boundary",
          body: "Step 3 showed that negative curvature lowers tree distortion, yet curvature is not scale-invariant. A curved manifold only differs from flat space at scales comparable to or larger than its curvature radius $1/\\sqrt{|K|}$. **Tree Spread** sets the hyperbolic edge length $\\tau$ of every parent-child Mobius step.\n\nWhen $\\tau\\sqrt{|K|}$ is small, all 15 nodes stay inside the tiny center where $1 - |x|^2 \\approx 1$ and triangles still look nearly flat. Expanding $\\tau$ pushes deeper generations into the dilated outer ring, making geodesic triangles thin so cousin paths route cleanly near their shared ancestor.",
          callout: "Unlike flat space, curved manifolds have an intrinsic length scale $1/\\sqrt{|K|}$: expanding leaves into the outer ring unlocks hyperbolic thinness."
        }
      ],
      visibleControls: ["treeSpread", "curvatureK"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "You just falsified scale invariance on a curved manifold. In flat Euclidean space ($K = 0$), rescaling a tree leaves scale-normalized distortion unchanged; in hyperbolic space ($K < 0$), curvature introduces a characteristic length $1/\\sqrt{|K|}$, so distortion depends on $\\tau\\sqrt{|K|}$.\n\nExpanding `Tree Spread` past `0.95` pushes outer purple leaves into the exponentially spacious outer ring and cuts distortion down to `0.082`. The honest systems tradeoff is finite-precision boundary crowding: because $1 - r_{\\text{leaf}} \\approx 2e^{-\\tau d}$, excessive spread quickly exhausts `fp32` mantissa bits on deep trees.",
      takeaway: "Curved manifolds break scale invariance: pushing leaves into the outer annulus lowers distortion at the cost of tighter boundary floating-point precision.",
      goal: {
        prompt: "Falsify scale invariance at $K = -1.20$ by reaching a tree scale where green hyperbolic distortion drops below `0.085`.",
        hint: "If $1 - |x|^2 \\approx 1$ makes the center of the disk look nearly flat, how must the tree's edge length change so outer leaves feel the exponential outer ring?",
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
        question: "A depth $d = 10$ tree is embedded in a unit-curvature Poincare disk with hyperbolic edge step $\\tau = 2.0$ per level, giving boundary clearance $1 - r_{\\text{leaf}} \\approx 2 e^{-\\tau d} = 2 e^{-20} \\approx 4.1 \\times 10^{-9}$. What happens if you store these embeddings in standard `fp32` (machine epsilon $\\approx 1.2 \\times 10^{-7}$)?",
        options: [
          "The leaves round to exact radius `1.0` in `fp32`, collapsing distinct leaves onto the singular boundary and triggering `NaN` gradients in $1/(1 - \\|x\\|^2)$.",
          "`fp32` handles $r_{\\text{leaf}}$ effortlessly because `fp32` exponents reach $10^{-38}$.",
          "The leaves bounce back toward the origin $r = 0$ automatically via Mobius addition.",
          "Rounding to `1.0` cuts tree distortion all the way to `0.000` with zero numerical side effects."
        ],
        correctIndex: 0,
        hint: "Can an `fp32` number near `1.0` (which only has 24 mantissa bits, resolution $\\sim 1.2 \\times 10^{-7}$) distinguish $1 - 4.1 \\times 10^{-9}$ from `1.0`?",
        explanation: "Near `1.0`, `fp32` spacing is $2^{-23} \\approx 1.19 \\times 10^{-7}$, which is nearly `30x` coarser than $4.1 \\times 10^{-9}$. Even though `fp32` can represent tiny numbers near `0`, subtracting them from `1.0` underflows to exact `1.0`, breaking Poincare distance denominators."
      }
    },
    {
      id: "step-5",
      title: "Isometry: Lorentz Sheet to Poincare Disk",
      body: "Step 4 exposed the `fp32` boundary wall of the Poincare disk as leaves crowd toward $|x| = 1$. Right now the simulator sits in **Geodesic** view at $K = -1.00$ with $p_1 = (0.45, 0.35)$ (`r = 0.57`). The **Lorentz Sheet** view unfolds that bounded disk onto the smooth, unbounded `3D` hyperboloid $-x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) side by side with its stereographic Poincare disk projection.\n\nA teammate worries that lifting an outer point $p_1$ high up the steep vertical $x_0$-wall of the Lorentz hyperboloid stretches its coordinates so strongly that Lorentz distance $d_L$ must diverge above Poincare distance $d_B$ once $p_1$ nears the rim.\n\nTest their worry by switching to **Lorentz Sheet** view and probing the outer third of the disk ($r \\ge 0.65$) to check both $L(p_1)$'s climb and the parity difference $\\Delta = |d_L - d_B|$.",
      tryPrompt: "Switch to Lorentz Sheet view and probe the outer third of the disk ($r \\ge 0.65$) to test whether lifting $L(p_1)$ up the hyperboloid breaks distance parity with $d_B$.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Concept Bridge",
          title: "Unfolding the Disk onto the Lorentz Hyperboloid",
          body: "Step 4 pushed outer leaves close to $|x| = 1$ to slash distortion, exposing the Poincare ball's floating-point underflow artifact in $1 - |x|^2$. Because that instability belongs purely to the bounded coordinate chart, changing charts removes it without altering intrinsic geometry.\n\nThe **Lorentz model** unfolds the disk onto the unbounded upper sheet $-x_0^2 + x_1^2 + x_2^2 = -1$ ($x_0 \\ge 1$) via inverse **stereographic projection** $\\Pi^{-1}(y) = \\frac{1}{1 - \\|y\\|^2}(1 + \\|y\\|^2, 2y)$. Because $\\Pi^{-1}$ is an exact **isometry**, Minkowski distance $d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})$ matches Poincare distance identically while stabilizing Riemannian optimization.",
          callout: "Inverse stereographic projection is an exact isometry: $L(p_1)$ climbs smoothly up the unbounded bowl with zero distance mismatch (`Δ = 0e+0`)."
        }
      ],
      visibleControls: ["view", "p1x", "p1y"],
      visibleLayers: ["lorentz"],
      focusHandles: ["p1-handle"],
      whyExplanation: "You just refuted the teammate's worry and verified the exact Lorentz-Poincare isometry. As $p_1$ moves into the outer ring ($r \\ge 0.65$), $L(p_1)$ climbs smoothly up the unbounded hyperboloid wall ($x_0 = (1+r^2)/(1-r^2)$ grows freely with no finite ceiling).\n\nYet the indefinite Minkowski signature $(- , +, +)$ cancels that vertical stretch inside $-\\langle u, v \\rangle_{\\mathcal{L}}$ and locks $d_L = d_B$ to machine zero (`Δ = 0e+0`). The honest engineering tradeoff is that Lorentz uses $d+1$ coordinates and requires periodic projection back onto $-x_0^2 + \\|\\mathbf{x}\\|^2 = -1$ to prevent floating-point drift off the sheet.",
      takeaway: "The Lorentz hyperboloid eliminates Poincare boundary underflow at exact distance parity, trading one extra ambient coordinate and manifold projection.",
      goal: {
        prompt: "Switch to Lorentz Sheet view and probe the outer third of the disk ($r \\ge 0.65$) to test distance parity as $L(p_1)$ climbs the hyperboloid.",
        hint: "Once Lorentz Sheet view is open, what happens to $L(p_1)$'s vertical coordinate $x_0 = (1 + r^2)/(1 - r^2)$ and to $\\Delta = |d_L - d_B|$ when $p_1$ moves beyond radius `0.65`?",
        check: (sim: LabG3Sim) => sim.view === "lorentz" && Math.hypot(sim.p1x, sim.p1y) >= 0.65,
        progressText: (sim: LabG3Sim) => `View: ${sim.view === "lorentz" ? "Lorentz Sheet" : sim.view}, r = ${Math.hypot(sim.p1x, sim.p1y).toFixed(2)}`
      },
      formalization: {
        label: "Lorentz-Poincare Isometry",
        formula: "d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}}) = d_{\\mathbb{B}}(\\Pi(u), \\Pi(v))",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Using inverse stereographic projection $\\Pi^{-1}(y) = \\frac{1}{1 - \\|y\\|^2}(1 + \\|y\\|^2,\\, 2y_1,\\, 2y_2)$, lift the Poincare point $y = (0.6, 0.0)$ onto the unit Lorentz sheet. What are its coordinates $(x_0, x_1, x_2)$ and Minkowski norm $-x_0^2 + x_1^2 + x_2^2$?",
        options: [
          "$(1.36, 1.20, 0.00)$ with Minkowski norm $-0.41$.",
          "$(2.125, 1.875, 0.000)$ with exact Minkowski norm $-2.125^2 + 1.875^2 = -1.000$.",
          "$(0.600, 0.800, 0.000)$ with Minkowski norm $+0.28$.",
          "$(1.000, 0.600, 0.000)$ with Minkowski norm $-0.64$."
        ],
        correctIndex: 1,
        hint: "Compute $1 - 0.6^2 = 0.64$, then divide $1 + 0.36 = 1.36$ and $2(0.6) = 1.20$ by `0.64` and check $-x_0^2 + x_1^2$?",
        explanation: "With $\\|y\\|^2 = 0.36$ and $1 - \\|y\\|^2 = 0.64$, $x_0 = 1.36 / 0.64 = 2.125$ and $x_1 = 1.20 / 0.64 = 1.875$. Checking the hyperboloid constraint gives $-x_0^2 + x_1^2 = -(2.125 - 1.875)(2.125 + 1.875) = -(0.25)(4.0) = -1.000$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Matching Curvature Sign to Data Volume Growth",
      kicker: "Hyperbolic Geometry",
      question: "A benchmark contains three graphs: (i) a depth-12 binary taxonomy ($2^d$ nodes per level), (ii) a `2D` planar mesh ($\\sim d^2$ nodes per level), and (iii) a closed spherical sensor array ($\\sim \\sin d$ perimeter). A colleague claims negative curvature ($K < 0$) is strictly optimal for all three. What is the flaw in their claim?",
      options: [
        "Negative curvature only works in `3D` and cannot embed `2D` graphs.",
        "Positive curvature ($K > 0$) has exponential circumference growth and beats negative curvature on binary trees.",
        "Curvature must match intrinsic volume growth: $K < 0$ matches exponential trees, $K = 0$ matches polynomial flat meshes, and $K > 0$ matches closed spherical arrays.",
        "Every graph has zero distortion in `2D` Euclidean space as long as you scale all coordinates up."
      ],
      correctIndex: 2,
      hint: "Compare geodesic circle circumference $C(R)$ across $K > 0$ ($\\sin$), $K = 0$ ($2\\pi R$), and $K < 0$ ($\\sinh$)?",
      explanation: "Circle circumference shrinks on spheres ($K > 0$, $\\propto \\sin(\\sqrt{K} R)$), grows linearly on flat planes ($K = 0$, $2\\pi R$), and grows exponentially in hyperbolic space ($K < 0$, $\\propto \\sinh(\\sqrt{|K|} R)$). Optimal embeddings align manifold curvature with the graph's growth rate."
    },
    {
      id: "quiz-2",
      title: "Why Poincare Geodesics Bow Inward",
      kicker: "Geodesics",
      question: "Two sibling leaves sit near the Poincare boundary at $(0.85, 0.30)$ and $(0.85, -0.30)$. A developer computes their similarity using the straight Euclidean chord between them to save compute. Why does that produce a severe geometric error?",
      options: [
        "Because straight Euclidean chords always have infinite length inside the unit disk.",
        "Because the chord stays deep inside the high-cost boundary ring where $\\lambda_x = 2/(1 - |x|^2)$ is huge, whereas the true hyperbolic geodesic bows sharply inward through cheaper central space (meeting $|x| = 1$ orthogonally).",
        "Because Mobius addition forces every geodesic to pass through the exact origin `(0, 0)`.",
        "Because Euclidean distance is always larger than hyperbolic distance near the rim."
      ],
      correctIndex: 1,
      hint: "Evaluate $\\lambda_x = 2/(1 - |x|^2)$ along the straight chord $x_1 = 0.85$ versus dipping inward toward smaller radius $|x|$?",
      explanation: "Because $\\lambda_x = 2/(1 - |x|^2)$ spikes sharply near $|x| = 1$, staying near the rim inflates path length. The true geodesic is a circular arc orthogonal to $|x| = 1$ that dips inward toward the shared ancestor region, yielding a much shorter hyperbolic length than integrating along the straight chord."
    },
    {
      id: "quiz-3",
      title: "Minkowski Inner Product and Identical Points",
      kicker: "Lorentz Model",
      question: "On the unit Lorentz hyperboloid $\\mathcal{L}^2 = \\{x \\in \\mathbb{R}^3 : -x_0^2 + x_1^2 + x_2^2 = -1,\\; x_0 \\ge 1\\}$, why is the distance formula $d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})$ prone to numerical cancellation when $u \\approx v$, even though it avoids boundary underflow?",
      options: [
        "Because $-\\langle u, u \\rangle_{\\mathcal{L}} = 1$, and $\\operatorname{arcosh}(1 + \\varepsilon)$ has infinite derivative $\\sim 1/\\sqrt{2\\varepsilon}$ as $\\varepsilon \\to 0$ (and floating-point rounding below `1.0` causes `NaN`).",
        "Because $-\\langle u, v \\rangle_{\\mathcal{L}}$ approaches `0` when $u \\approx v$, causing division by zero.",
        "Because the Lorentz hyperboloid has positive curvature near $x_0 = 1$.",
        "Because Minkowski inner products are always positive on the upper sheet."
      ],
      correctIndex: 0,
      hint: "Check the derivative $\\frac{d}{dz}\\operatorname{arcosh}(z) = 1/\\sqrt{z^2 - 1}$ as $z = -\\langle u, v \\rangle_{\\mathcal{L}} \\to 1^+$?",
      explanation: "For $u = v$, $-\\langle u, v \\rangle_{\\mathcal{L}} = 1$, right at the vertical tangent of $\\operatorname{arcosh}(z)$ where tiny rounding errors produce $z < 1$ (`NaN`) or huge gradient noise. Production kernels clamp $z \\ge 1 + \\epsilon$ or use the exact difference identity $2\\operatorname{arsinh}(\\frac{1}{2}\\|u - v\\|_{\\mathcal{L}})$ for nearby points."
    },
    {
      id: "quiz-4",
      title: "Why Scale Normalization Does Not Make Curved Trees Scale-Invariant",
      kicker: "Hierarchy Embeddings",
      question: "You double all parent-child step lengths $\\tau \\mapsto 2\\tau$ of a Sarkar tree in a fixed-curvature Poincare disk ($K = -1.0$). Why does scale-normalized average distortion $\\epsilon_{\\text{avg}}$ drop noticeably even though $\\epsilon_{\\text{avg}}$ already divides out the best scalar $\\gamma^*$?",
      options: [
        "Because doubling $\\tau$ turns the binary tree into a complete graph.",
        "Because $\\gamma^*$ is only applied to Euclidean distances, never to hyperbolic distances.",
        "Because Mobius addition changes curvature from $K = -1$ to $K = -4$ whenever $\\tau$ doubles.",
        "Because hyperbolic space has an intrinsic length scale $1/\\sqrt{|K|}$: doubling $\\tau$ moves nodes out of the locally flat central patch into the dilated outer ring where geodesic triangles become thinner and more tree-like."
      ],
      correctIndex: 3,
      hint: "Does scaling a triangle on a curved surface preserve its interior angles and side-length ratios the way scaling on flat paper does?",
      explanation: "Curved manifolds have no scale-invariance symmetry: small triangles near the origin behave almost Euclidean (angles sum near $180^\\circ$), whereas larger triangles spanning $\\tau\\sqrt{|K|} \\gg 1$ become Gromov $\\delta$-thin with angles approaching $0^\\circ$, matching exact tree shortest paths."
    },
    {
      id: "quiz-5",
      title: "Poincare vs Lorentz Optimization Tradeoffs",
      kicker: "Systems & Optimization",
      question: "A foundation-model team moves hierarchical token embeddings from the Poincare ball $\\mathbb{B}^d$ to the Lorentz hyperboloid $\\mathcal{L}^d$. What exact numerical hazard do they eliminate, and what new constraint must their optimizer enforce?",
      options: [
        "They eliminate `1 - ||x||^2` boundary underflow near $|x| = 1$ while keeping identical distances, and their optimizer must project/retract updates onto the hyperboloid sheet $-x_0^2 + \\|\\mathbf{x}\\|^2 = -1$ (using $d+1$ ambient coordinates).",
        "They eliminate the need for Riemannian gradients so plain Euclidean SGD stays on the hyperboloid automatically.",
        "They reduce embedding dimensionality from $d$ to $d - 1$ while changing negative curvature to zero.",
        "They make distances between leaves strictly bounded above by `1.0` so activations never grow large."
      ],
      correctIndex: 0,
      hint: "Recall why $|x| = 1$ fails in `fp32` on $\\mathbb{B}^d$, and what algebraic invariant every point on $\\mathcal{L}^d$ must satisfy after each gradient step?",
      explanation: "Lorentz removes the finite boundary wall $|x| = 1$ (preserving exact distances via stereographic isometry), yet lives in $\\mathbb{R}^{d+1}$ constrained to $-x_0^2 + \\|\\mathbf{x}\\|^2 = -1$; updates therefore use tangent-space projection and the Lorentz exponential map (plus periodic re-projection of $x_0 = \\sqrt{1 + \\|\\mathbf{x}\\|^2}$)."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Exponential Volume Growth and Tree Embeddability",
      category: "theory",
      markdown: "In `2D` space of constant Gaussian curvature $K = -c < 0$, the circumference of a geodesic circle of hyperbolic radius $R$ is $C(R) = \\frac{2\\pi}{\\sqrt{c}} \\sinh(\\sqrt{c} R) \\sim \\frac{\\pi}{\\sqrt{c}} e^{\\sqrt{c} R}$, and its area $A(R) = \\frac{2\\pi}{c}(\\cosh(\\sqrt{c}R) - 1)$ grows at the same exponential rate. By contrast, Euclidean circumference grows linearly ($2\\pi R$) and area quadratically ($\\pi R^2$). Sarkar's theorem proves that any finite weighted tree embeds into $\\mathbb{H}^2$ with arbitrarily small $(1 + \\epsilon)$ multiplicative distortion in just `2` dimensions, whereas Euclidean space requires dimension growing logarithmically with leaf count to avoid severe crowding.",
      formula: "C_{\\text{hyp}}(R) = \\frac{2\\pi}{\\sqrt{|K|}} \\sinh\\!\\left(\\sqrt{|K|}\\, R\\right) \\gg C_{\\text{euc}}(R) = 2\\pi R",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Conformal Metric Tensor of the Poincare Ball",
      category: "theory",
      markdown: "The $d$-dimensional Poincare ball of curvature $K = -c < 0$ is the open ball $\\mathbb{B}_c^d = \\{x \\in \\mathbb{R}^d : c\\|x\\|^2 < 1\\}$ equipped with Riemannian metric $g_x^c = \\lambda_x^2 g^E$, where $g^E = I_d$ is the Euclidean metric and $\\lambda_x = 2 / (1 - c\\|x\\|^2)$ is the **conformal factor**. Because $g_x^c$ is a positive scalar multiple of $I_d$ at every point $x$, angles between tangent vectors match their Euclidean angles exactly, while infinitesimal lengths scale by $\\lambda_x \\to \\infty$ at the boundary. Crucially, Riemannian gradients rescale Euclidean gradients by the inverse metric $g_x^{-1} = \\lambda_x^{-2} I_d = \\frac{(1 - c\\|x\\|^2)^2}{4} I_d$, automatically damping step sizes near the rim.",
      formula: "g_x^c = \\left(\\frac{2}{1 - c\\|x\\|^2}\\right)^2 I_d, \\qquad \\operatorname{grad}_{\\mathbb{B}} f(x) = \\frac{(1 - c\\|x\\|^2)^2}{4} \\nabla_E f(x)",
      citations: ["nickel2017poincare", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Mobius Gyrovector Addition and Orthogonal Geodesics",
      category: "theory",
      markdown: "In the Poincare ball of curvature $-c$, ordinary vector addition leaves the ball and breaks isometry. Instead, **Mobius addition** $u \\oplus_c v$ forms a non-associative, non-commutative gyrovector space whose left translations $v \\mapsto u \\oplus_c v$ are exact hyperbolic isometries (generalizing Euclidean translation). Geodesics joining $u$ and $v$ are circular arcs intersecting the sphere $\\|x\\| = 1/\\sqrt{c}$ orthogonally; left-translating by $-u$ maps $u$ to the origin and straightens the arc into a diameter, immediately yielding the closed-form geodesic parameterization $\\gamma(t) = u \\oplus_c (t \\otimes_c (-u \\oplus_c v))$ and exact distance.",
      formula: "u \\oplus_c v = \\frac{(1 + 2c\\langle u,v\\rangle + c\\|v\\|^2)u + (1 - c\\|u\\|^2)v}{1 + 2c\\langle u,v\\rangle + c^2\\|u\\|^2\\|v\\|^2}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Minkowski Inner Product and the Lorentz Hyperboloid",
      category: "architecture",
      markdown: "The Lorentz model embeds $\\mathbb{H}^d$ into $\\mathbb{R}^{d+1}$ with the indefinite **Minkowski bilinear form** $\\langle u, v \\rangle_{\\mathcal{L}} = -u_0 v_0 + \\sum_{i=1}^d u_i v_i$. Although indefinite on $\\mathbb{R}^{d+1}$, restricting $\\langle \\cdot, \\cdot \\rangle_{\\mathcal{L}}$ to tangent spaces $T_x \\mathcal{L}^d = \\{v : \\langle x, v \\rangle_{\\mathcal{L}} = 0\\}$ of the upper sheet $\\mathcal{L}^d = \\{x : \\langle x, x \\rangle_{\\mathcal{L}} = -1,\\; x_0 > 0\\}$ yields a strictly positive-definite Riemannian metric of constant curvature $-1$. Distance simplifies to $\\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})$ with no singular denominator, though near $u \\approx v$ robust kernels use $2\\operatorname{arsinh}(\\frac{1}{2}\\|u - v\\|_{\\mathcal{L}})$ to avoid $\\operatorname{arcosh}(1 + \\varepsilon)$ cancellation.",
      formula: "\\langle u, v \\rangle_{\\mathcal{L}} = -u_0 v_0 + u_1 v_1 + u_2 v_2, \\qquad d_{\\mathcal{L}}(u, v) = \\operatorname{arcosh}(-\\langle u, v \\rangle_{\\mathcal{L}})",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Hyperbolic Graph Neural Networks and Foundation Models",
      category: "systems",
      markdown: "Hyperbolic GNNs perform feature linear transforms and neighborhood aggregation either inside tangent spaces via the Riemannian logarithmic map $\\log_x$ and exponential map $\\exp_x$, or directly on the Lorentz sheet via fully hyperbolic Lorentz linear layers (which avoid repeated $\\log$/$\\exp$ distortion). Snoek et al. (2026) and hyperbolic vision-language models demonstrate that hyperbolic embeddings encode hierarchical entailment cones directly, shrink embedding dimension sharply on taxonomies, and mitigate oversmoothing on tree-like graphs compared to flat Euclidean GNNs.",
      formula: "h_v^{(l+1)} = \\exp_o^c\\!\\left(\\sum_{u \\in \\mathcal{N}(v)} w_{vu}\\, \\log_o^c\\!\\left(h_u^{(l)}\\right)\\right)",
      citations: ["snoek2026uvafomo", "kipf2017gcn"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Curvature Scaling: Fixed Physical Coordinates vs Fixed Normalized Disk Coordinates",
      category: "theory",
      markdown: "Varying curvature $K = -c < 0$ reveals two distinct coordinate conventions. Holding physical ball coordinates $x, y \\in \\mathbb{R}^d$ fixed and letting $c \\to 0^+$ recovers flat Euclidean space smoothly: $\\frac{2}{\\sqrt{c}}\\operatorname{artanh}(\\sqrt{c}\\|-x \\oplus_c y\\|) \\to 2\\|x - y\\|_2$. Conversely, holding **normalized unit-disk coordinates** $u = \\sqrt{c}\\, x$ fixed (as in the unit display disk) cancels $\\sqrt{c}$ inside $\\operatorname{artanh}$ and leaves an overall curvature-radius factor $1/\\sqrt{c}$, so making $K$ more negative scales $d_K$ down as $1/\\sqrt{|K|}$ while preserving the orthogonal circular arc shape.",
      formula: "d_c\\!\\left(\\frac{u}{\\sqrt{c}}, \\frac{v}{\\sqrt{c}}\\right) = \\frac{1}{\\sqrt{c}}\\, d_1(u, v), \\qquad \\lim_{c \\to 0^+} d_c(x, y) = 2\\|x - y\\|_2",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Radial Geodesic Distance Integral to Infinity",
      category: "theory",
      markdown: "Along a radial ray from the origin $0$ to radius $r \\in [0, 1)$ in the unit-curvature Poincare disk, the conformal metric gives infinitesimal length $ds = \\frac{2\\,dr}{1 - r^2}$. Integrating by partial fractions $\\frac{2}{1 - t^2} = \\frac{1}{1+t} + \\frac{1}{1-t}$ gives exact hyperbolic radius $d_{\\mathbb{B}}(0, r) = \\ln\\frac{1 + r}{1 - r} = 2\\operatorname{artanh}(r)$. Numerically, $r = 0.5$ sits at distance `1.10`, $r = 0.9$ at `2.94`, and $r = 0.999$ at `7.60`, proving the unit circle is an infinite ideal boundary unreachable in finite steps.",
      formula: "d_{\\mathbb{B}}(0, r) = \\int_0^r \\frac{2\\,dt}{1 - t^2} = \\ln\\!\\left(\\frac{1 + r}{1 - r}\\right) = 2\\operatorname{artanh}(r)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Closed-Form Poincare Distance and Boundary Precision Limits",
      category: "systems",
      markdown: "Nickel and Kiela (2017) compute pairwise Poincare distances via the closed-form $\\operatorname{arcosh}$ identity below. Differentiating with respect to $u$ introduces factors of $(1 - \\|u\\|^2)^{-2}$: in `fp32` (24 mantissa bits), once $\\|u\\| > 1 - 10^{-5}$, the denominator loses significant bits and gradients can overflow to `NaN` even after Riemannian metric rescaling. Production Poincare implementations clamp norms strictly below $1 - \\epsilon$ (e.g., `1 - 1e-5`), switch critical reductions to `fp64`, or optimize on the Lorentz hyperboloid instead.",
      formula: "d_{\\mathbb{B}}(u, v) = \\operatorname{arcosh}\\!\\left(1 + \\frac{2\\|u - v\\|^2}{(1 - \\|u\\|^2)(1 - \\|v\\|^2)}\\right)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Scale-Invariant Average Distortion Metric",
      category: "theory",
      markdown: "Because multiplying all coordinates in Euclidean space rescales raw distances without changing relative geometry, fair cross-manifold evaluation uses optimal scale-normalized average distortion: find $\\gamma^* > 0$ minimizing mean relative mismatch between $\\gamma d_{\\text{embed}}(u,v)$ and discrete tree-hop count $d_{\\text{tree}}(u,v)$ over all node pairs (solved in closed form for $L_2$ ratio error via $\\gamma^* = \\sum d_{\\text{embed}} d_{\\text{tree}} / \\sum d_{\\text{embed}}^2$). On the 15-node binary tree, `2D` Euclidean space hits a structural floor near `0.145` regardless of scaling, whereas hyperbolic curvature drops distortion well below `0.10`.",
      formula: "\\epsilon_{\\text{avg}} = \\min_{\\gamma > 0}\\; \\frac{1}{|\\mathcal{P}|} \\sum_{(u,v) \\in \\mathcal{P}} \\left|\\frac{\\gamma\\, d_{\\text{embed}}(u,v)}{d_{\\text{tree}}(u,v)} - 1\\right|",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Sarkar's Mobius Tree Construction Algorithm",
      category: "architecture",
      markdown: "The binary tree embedding follows Sarkar's combinatorial construction: place the root at the origin, place its children evenly on a circle of hyperbolic radius $\\tau$ (ball radius $\\tanh(\\frac{1}{2}\\sqrt{c}\\,\\tau)/\\sqrt{c}$), and recursively for each child $p$, translate $p$ to the origin via Mobius shift $-p \\oplus_c \\cdot$, place its children in a cone pointing away from its parent at step $\\tau$, and translate back via $p \\oplus_c \\cdot$. Because left Mobius translation is an exact isometry, every single parent-child edge has identical hyperbolic length $\\tau$ regardless of tree depth.",
      formula: "x_{\\text{child}} = x_{\\text{parent}} \\oplus_c \\left(\\frac{\\tanh(\\sqrt{c}\\,\\tau / 2)}{\\sqrt{c}}\\, \\hat{u}_\\theta\\right)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Gromov Delta-Hyperbolicity and Scale Sensitivity",
      category: "theory",
      markdown: "A metric space is **Gromov delta-hyperbolic** (with thinness constant $\\delta \\ge 0$) if every geodesic triangle is $\\delta$-thin: any point on one side lies within distance $\\delta$ of the union of the other two sides (exact trees have $\\delta = 0$, while $\\mathbb{H}^2$ of curvature $K$ has $\\delta = \\ln(1 + \\sqrt{2})/\\sqrt{|K|}$). Scaling all tree edge lengths by $\\tau$ shrinks the relative thinness ratio $\\delta / \\tau \\propto 1/(\\tau\\sqrt{|K|})$. Consequently, larger $\\tau\\sqrt{|K|}$ pushes hyperbolic cousin paths arbitrarily close to passing through their lowest common ancestor $\\operatorname{lca}(u, v)$, slashing tree distortion.",
      formula: "d_{\\text{hyp}}(u, v) = d_{\\text{hyp}}(u, \\operatorname{lca}(u,v)) + d_{\\text{hyp}}(\\operatorname{lca}(u,v), v) - \\mathcal{O}\\!\\left(\\frac{1}{\\sqrt{|K|}}\\right)",
      citations: ["nickel2017poincare", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Precision vs Distortion Tradeoff in Deep Trees",
      category: "systems",
      markdown: "Increasing edge step $\\tau$ reduces mathematical distortion monotonically by pushing leaves toward $|x| = 1$, yet triggers a sharp hardware ceiling on finite-precision GPUs. Because Euclidean clearance to the boundary decays exponentially as $1 - r_{\\text{leaf}} = 1 - \\tanh(\\tau d / 2) = 2 / (e^{\\tau d} + 1) \\approx 2 e^{-\\tau d}$, `fp32` (24 mantissa bits, resolution $2^{-23} \\approx 1.2 \\times 10^{-7}$ near `1.0`) runs out of representable distinct radii once $\\tau d \\gtrsim 16$. Practitioners balance spread against precision, use `fp64` for deep taxonomies, or switch to the unbounded Lorentz model.",
      formula: "1 - \\tanh\\!\\left(\\frac{\\tau d}{2}\\right) = \\frac{2}{e^{\\tau d} + 1} \\approx 2 e^{-\\tau d}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Exact Stereographic Isometry Between Lorentz and Poincare",
      category: "theory",
      markdown: "Projecting $(x_0, \\mathbf{x}) \\in \\mathcal{L}^d$ from the south pole $(-1, \\mathbf{0})$ onto the equatorial plane $x_0 = 0$ defines the diffeomorphism $\\Pi(x_0, \\mathbf{x}) = \\mathbf{x}/(x_0 + 1)$, with exact inverse $\\Pi^{-1}(y) = \\frac{1}{1 - \\|y\\|^2}(1 + \\|y\\|^2, 2y)$. Substituting $\\Pi^{-1}(u)$ and $\\Pi^{-1}(v)$ into the Minkowski bilinear form gives $-\\langle \\Pi^{-1}(u), \\Pi^{-1}(v) \\rangle_{\\mathcal{L}} = \\frac{(1+\\|u\\|^2)(1+\\|v\\|^2) - 4\\langle u,v\\rangle}{(1-\\|u\\|^2)(1-\\|v\\|^2)} = 1 + \\frac{2\\|u - v\\|^2}{(1-\\|u\\|^2)(1-\\|v\\|^2)}$, proving exact isometry $d_{\\mathcal{L}}(\\Pi^{-1}(u), \\Pi^{-1}(v)) = d_{\\mathbb{B}}(u, v)$.",
      formula: "\\Pi(x_0, \\mathbf{x}) = \\frac{\\mathbf{x}}{x_0 + 1}, \\qquad \\Pi^{-1}(y) = \\left(\\frac{1 + \\|y\\|^2}{1 - \\|y\\|^2},\\; \\frac{2y}{1 - \\|y\\|^2}\\right)",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Riemannian Stochastic Gradient Descent on the Lorentz Sheet",
      category: "systems",
      markdown: "To train embeddings on $\\mathcal{L}^d$, Riemannian SGD converts the ambient Euclidean gradient $g_E = \\nabla \\mathcal{L}(x)$ via the Minkowski signature $g_{\\mathcal{L}} = (-g_{E,0}, g_{E,1}, \\dots, g_{E,d})$, projects onto the tangent space $T_x \\mathcal{L}^d$ via $v = g_{\\mathcal{L}} + \\langle x, g_{\\mathcal{L}} \\rangle_{\\mathcal{L}} x$, and steps along the exact geodesic using the Lorentz exponential map $\\exp_x(-\\eta v)$. Because $\\cosh$ and $\\sinh$ remain smooth across unbounded $x_0 \\ge 1$, training avoids boundary clipping, though implementations periodically re-enforce $x_0 = \\sqrt{1 + \\|\\mathbf{x}\\|^2}$ to eliminate floating-point drift off the hyperboloid.",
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
