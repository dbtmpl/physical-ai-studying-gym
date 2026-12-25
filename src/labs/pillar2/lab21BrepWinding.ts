import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  DEFAULT_NURBS_CTRL,
  DEFAULT_NURBS_WEIGHTS,
  bsplineBasisAll,
  buildBrepLoop,
  evalRationalNurbs,
  generalizedWindingNumber,
  naiveClosestNormalSign,
  naiveRayCastInside,
  type Vec2
} from "../../sim/cadInverse";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export interface BrepWindingSim {
  ctrlPts: Vec2[];
  weights: number[];
  selectedIdx: number;
  queryPt: Vec2;
  repView: "brepgen" | "deepcad";
  toggledRepView: boolean;
  lastCtrlParam: number;
  lastWeightParam: number;
  lastShowTree: boolean;
}

interface ArenaLayout {
  topBox: SafeRect;
  arena: SafeRect;
  treeBox: { x: number; y: number; w: number; h: number };
  togglePill: { x: number; y: number; w: number; h: number };
  compactTree: boolean;
  stackedHeader: boolean;
  scale: number;
  cx: number;
  cy: number;
}

function computeLayout(safe: SafeRect, showTree = true): ArenaLayout {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 14;
  const ix = safe.x + pad;
  const iy = safe.y + pad;
  const iw = Math.max(180, safe.w - pad * 2);
  const ih = Math.max(180, safe.h - pad * 2);

  const compactTree = safe.h < 500;
  const stackedHeader = safe.w < 420;
  const treeH = showTree
    ? compactTree
      ? Math.max(66, Math.min(80, Math.round(ih * 0.18)))
      : Math.min(114, Math.max(88, Math.round(ih * 0.23)))
    : 0;
  const gap = showTree ? (compactTree ? 8 : 12) : 0;
  const topH = Math.max(130, ih - treeH - gap);

  const topBox: SafeRect = {
    x: ix,
    y: iy,
    w: iw,
    h: topH,
    cx: ix + iw * 0.5,
    cy: iy + topH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  // Match drawPanelFrame padding/header conservatively
  const framePad = iw < 460 || topH < 148 ? 10 : 12;
  const headerH = topH < 148 ? 22 : iw < 460 ? 36 : 34;
  const arenaX = ix + framePad;
  const arenaY = iy + headerH;
  const arenaW = Math.max(40, iw - framePad * 2);
  const arenaH = Math.max(40, topH - headerH - framePad);
  const arena: SafeRect = {
    x: arenaX,
    y: arenaY,
    w: arenaW,
    h: arenaH,
    cx: arenaX + arenaW * 0.5,
    cy: arenaY + arenaH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const scale = Math.min(arenaW / 1.95, arenaH / 1.45);
  const cx = arena.cx;
  const cy = arena.cy + arenaH * 0.04;

  const treeBox = { x: ix, y: iy + topH + gap, w: iw, h: treeH };
  const pillW = stackedHeader ? Math.min(176, iw - 24) : Math.min(184, iw * 0.36);
  const togglePill = stackedHeader
    ? {
        x: treeBox.x + 12,
        y: treeBox.y + 24,
        w: pillW,
        h: 20
      }
    : {
        x: treeBox.x + treeBox.w - pillW - 12,
        y: treeBox.y + 8,
        w: pillW,
        h: 22
      };

  return { topBox, arena, treeBox, togglePill, compactTree, stackedHeader, scale, cx, cy };
}

function worldToScreen(p: Vec2, L: ArenaLayout): Vec2 {
  return {
    x: L.cx + p.x * L.scale,
    y: L.cy - p.y * L.scale
  };
}

function screenToWorld(sx: number, sy: number, L: ArenaLayout): Vec2 {
  return {
    x: Math.max(-0.92, Math.min(0.92, (sx - L.cx) / L.scale)),
    y: Math.max(-0.62, Math.min(0.76, (L.cy - sy) / L.scale))
  };
}

function syncWeightParams(sim: BrepWindingSim, params: LabParams): void {
  const pCtrl = Math.max(0, Math.min(5, Math.round(Number(params.selectedCtrl ?? 2))));
  const pWeight = Number(params.selectedWeight ?? 2.2);

  if (pCtrl !== sim.lastCtrlParam) {
    sim.selectedIdx = pCtrl;
    sim.lastCtrlParam = pCtrl;
    // Do not overwrite sim.weights[pCtrl] on selection switch if weight didn't change independently
    sim.lastWeightParam = pWeight;
    return;
  }

  if (Math.abs(pWeight - sim.lastWeightParam) > 1e-4) {
    sim.weights[sim.selectedIdx] = Math.max(0.2, Math.min(5.0, pWeight));
    sim.lastWeightParam = pWeight;
  }
}

const BASIS_COLORS = [
  PALETTE.blue,
  PALETTE.green,
  PALETTE.purple,
  PALETTE.orange,
  PALETTE.amber,
  PALETTE.red
];

const BrepWindingInspector: React.FC<LabInspectorProps<BrepWindingSim>> = ({
  sim,
  params,
  setParam
}) => {
  syncWeightParams(sim, params);
  const openGap = Boolean(params.openGap);
  const flipNormal = Boolean(params.flipNormal);
  const uEval = Number(params.uEval ?? 0.48);

  const brep = buildBrepLoop(sim.ctrlPts, sim.weights, { openGap, flipNormal });
  const wVal = generalizedWindingNumber(sim.queryPt, brep.segs);
  const ray = naiveRayCastInside(sim.queryPt, brep.segs);
  const cn = naiveClosestNormalSign(sim.queryPt, brep.segs);

  const wInside = wVal >= 0.5;
  const rayDisagrees = ray.inside !== wInside;
  const cnDisagrees = cn.inside !== wInside;

  // Build SVG polylines for N_{i,3}(u)
  const W = 272;
  const H = 104;
  const padL = 24;
  const padR = 8;
  const padT = 10;
  const padB = 18;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const paths: string[] = Array.from({ length: 6 }, () => "");
  const steps = 48;
  for (let s = 0; s <= steps; s++) {
    const u = s / steps;
    const basis = bsplineBasisAll(u, 6, 3);
    const sx = padL + u * pw;
    for (let i = 0; i < 6; i++) {
      const sy = padT + (1 - basis[i]) * ph;
      paths[i] += `${s === 0 ? "M" : "L"}${sx.toFixed(1)},${sy.toFixed(1)} `;
    }
  }
  const uX = padL + uEval * pw;
  const activeWeight = sim.weights[sim.selectedIdx] ?? 1.0;

  const e = React.createElement;

  return e(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    e(
      "div",
      { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
      "Cox-de Boor Basis N",
      e("sub", null, "i,3"),
      `(u) · u = ${uEval.toFixed(2)}`
    ),
    e(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: 8,
          border: "1px solid #e2e8f0"
        }
      },
      e("line", {
        x1: padL,
        y1: padT + ph,
        x2: padL + pw,
        y2: padT + ph,
        stroke: "#cbd5e1",
        strokeWidth: "1"
      }),
      e("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + ph,
        stroke: "#cbd5e1",
        strokeWidth: "1"
      }),
      e("text", { x: 4, y: padT + 8, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "1.0"),
      e("text", { x: 4, y: padT + ph, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "0.0"),
      e("text", { x: padL, y: H - 4, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "u=0"),
      e("text", { x: padL + pw - 20, y: H - 4, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "u=1"),
      ...paths.map((d, i) =>
        e("path", {
          key: i,
          d,
          fill: "none",
          stroke: BASIS_COLORS[i],
          strokeWidth: i === sim.selectedIdx ? 2.4 : 1.1,
          opacity: i === sim.selectedIdx ? 1 : 0.45
        })
      ),
      e("line", {
        x1: uX,
        y1: padT,
        x2: uX,
        y2: padT + ph,
        stroke: PALETTE.purple,
        strokeDasharray: "3 2",
        strokeWidth: "1.2"
      })
    ),
    e(
      "div",
      { style: { display: "flex", gap: 4, flexWrap: "wrap" } },
      ...sim.ctrlPts.map((_, i) => {
        const on = i === sim.selectedIdx;
        return e(
          "button",
          {
            key: i,
            type: "button",
            onClick: () => {
              sim.selectedIdx = i;
              sim.lastCtrlParam = i;
              sim.lastWeightParam = sim.weights[i];
              setParam("selectedCtrl", i);
              setParam("selectedWeight", Number(sim.weights[i].toFixed(1)));
            },
            style: {
              flex: "1 1 36px",
              padding: "3px 4px",
              borderRadius: 6,
              border: `1px solid ${on ? PALETTE.purple : "#cbd5e1"}`,
              background: on ? "#f3e8ff" : "#ffffff",
              color: on ? PALETTE.purple : PALETTE.ink,
              fontSize: 10.5,
              fontWeight: 700,
              fontFamily: "monospace",
              cursor: "pointer"
            }
          },
          `P${i}`
        );
      })
    ),
      e(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6,
            fontSize: 11,
            fontFamily: "monospace"
          }
        },
        e(
          "div",
          {
            style: {
              padding: "6px 8px",
              borderRadius: 8,
              background: "#f8fafc",
              border: "1px solid #e2e8f0"
            }
          },
          e("div", { style: { color: PALETTE.sub, fontSize: 10 } }, "GWN w(q)"),
          e(
            "div",
            { style: { fontWeight: 700, color: wInside ? PALETTE.blue : PALETTE.slate } },
            `${wVal.toFixed(3)} (${wInside ? "IN" : "OUT"})`
          )
        ),
        e(
          "div",
          {
            style: {
              padding: "6px 8px",
              borderRadius: 8,
              background: rayDisagrees ? "#fef2f2" : "#f8fafc",
              border: `1px solid ${rayDisagrees ? "#fecaca" : "#e2e8f0"}`
            }
          },
          e("div", { style: { color: PALETTE.sub, fontSize: 10 } }, "Ray-Cast Parity"),
          e(
            "div",
            {
              style: {
                fontWeight: 700,
                color: rayDisagrees ? PALETTE.red : PALETTE.green
              }
            },
            `${ray.inside ? "IN" : "OUT"} (${ray.hits} hits)${rayDisagrees ? " LEAK!" : ""}`
          )
        )
      ),
      e(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: 8,
            background: cnDisagrees ? "#fff7ed" : "#f8fafc",
            border: `1px solid ${cnDisagrees ? "#fed7aa" : "#e2e8f0"}`,
            fontSize: 11,
            fontFamily: "monospace",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center"
          }
        },
        e("span", { style: { color: PALETTE.sub, fontSize: 10 } }, "Closest-Normal (q−p*)·n"),
        e(
          "span",
          {
            style: {
              fontWeight: 700,
              color: cnDisagrees ? PALETTE.orange : PALETTE.green
            }
          },
          `${cn.inside ? "IN" : "OUT"} (dot ${cn.dot.toFixed(2)})${cnDisagrees ? " FLIP!" : ""}`
        )
      ),
    e(
      "div",
      { style: { fontSize: 10.5, color: PALETTE.sub } },
      "Active weight ",
      e("b", null, `P${sim.selectedIdx}`),
      ": ",
      e(
        "span",
        { style: { fontFamily: "monospace", color: PALETTE.purple, fontWeight: 700 } },
        `w = ${activeWeight.toFixed(2)}`
      ),
      " (drag points on canvas or adjust Weight slider)"
    )
  );
};

export const lab21BrepWinding: LabDefinition<BrepWindingSim> = {
  slug: "brep-nurbs-winding",
  code: "2.1",
  pillarId: "pillar2",
  title: "B-Rep CAD, NURBS & Winding Numbers",
  shortTitle: "B-Rep & Winding",
  subtitle:
    "Rational Cox-de Boor splines, B-Rep topology trees, and leak-proof generalized winding fields on dirty CAD.",
  tags: ["Physics Theory", "ML Architecture", "Foundational"],
  previewKind: "nurbs",
  controlsSummary: "Drag P₀–P₅, Query q · Weight · Gap & Flip Normal",
  landmarkPapers: ["occt", "jacobson2013", "wu2021deepcad", "xu2024brepgen"],
  hasTransport: false,
  defaultParams: {
    fieldMode: "winding",
    openGap: false,
    flipNormal: false,
    selectedCtrl: 2,
    selectedWeight: 2.2,
    uEval: 0.48
  },
  controls: [
    {
      kind: "segment",
      key: "fieldMode",
      label: "Occupancy Query Field",
      options: [
        { value: "winding", label: "Winding w(q)" },
        { value: "raycast", label: "Naive Ray / Normal" }
      ]
    },
    {
      kind: "toggle",
      key: "openGap",
      label: "Dirty CAD: Open Edge Gap",
      onLabel: "Gap Open",
      offLabel: "Watertight"
    },
    {
      kind: "toggle",
      key: "flipNormal",
      label: "Dirty CAD: Flip Segment Normal",
      onLabel: "Normal Flipped",
      offLabel: "Oriented"
    },
    {
      kind: "slider",
      key: "selectedCtrl",
      label: "Selected Control Pt",
      min: 0,
      max: 5,
      step: 1,
      format: (v) => `P${Math.round(v)}`
    },
    {
      kind: "slider",
      key: "selectedWeight",
      label: "NURBS Weight wᵢ",
      min: 0.2,
      max: 5.0,
      step: 0.1
    },
    {
      kind: "slider",
      key: "uEval",
      label: "Curve Parameter u",
      min: 0,
      max: 1,
      step: 0.02
    }
  ],
  presets: [
    {
      id: "watertight",
      label: "Watertight NURBS",
      description: "Clean closed B-Rep loop with w(q) = 1.00 inside and 0.00 outside.",
      params: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2
      }
    },
    {
      id: "gap-leak",
      label: "Open Gap vs Ray-Cast",
      description: "Deletes a right-flank B-Rep edge: ray-cast parity leaks while GWN stays smooth.",
      params: {
        fieldMode: "raycast",
        openGap: true,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2
      }
    },
    {
      id: "flipped-normal",
      label: "Flipped Normal Trap",
      description: "Inverts one face normal n → -n, breaking closest-normal SDF queries.",
      params: {
        fieldMode: "raycast",
        openGap: false,
        flipNormal: true,
        selectedCtrl: 2,
        selectedWeight: 2.2
      }
    }
  ],
  introPages: [
    {
      id: "intro-1-problem",
      kicker: "Computational Geometry",
      title: "Why Machined Parts Need Exact Curves Before Meshing",
      body: "An aerospace wing or CNC-machined bracket cannot start as a raw triangle mesh: flat triangles turn smooth fillets into faceted polygons and leak cracks when surfaces intersect. CAD kernels store exact parametric curves (`P₀..P₅` on screen) inside closed boundary loops so engineers can adjust curvature smoothly, keep seams watertight, and run reliable inside/outside queries before generating any simulation mesh.",
      callout: "Exact smooth boundaries come first; triangle meshes and finite-element grids are generated downstream from them.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.48
      },
      visibleLayers: ["nurbs"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: false,
      camera: { scale: 1.15, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-nurbs",
      kicker: "Rational Splines",
      title: "Convex Hulls, Weights wᵢ, and Exact Circular Arcs",
      body: "Non-Uniform Rational B-Splines (NURBS) blend control pins `P₀..P₅` using positive weights `wᵢ` divided by their total weighted sum `Σ N_{i,3}(u) wᵢ`. Raising `w₂` pulls curve `C(u)` tightly toward pin `P₂`, yet the curve never escapes the dashed **convex hull** (like a rubber band around `P₀..P₅`) because all normalized weights stay positive and sum to 1. Ordinary polynomial splines cannot draw true circles, whereas rational division projects weighted averages into exact circular and conic arcs.",
      callout: "Raising w₂ pulls C(u) locally toward P₂ while rational normalization preserves exact circular arcs inside the convex hull.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 3.6,
        uEval: 0.48
      },
      visibleLayers: ["nurbs"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-basis-knots",
      kicker: "Local Support",
      title: "Cubic Basis Bells N_{i,3}(u) and Knot Spans",
      body: "Each pin `Pᵢ` does not pull equally across the entire curve. Parameter `u ∈ [0, 1]` (purple diamond `C(u)`, matching the vertical dashed purple line in the Inspector's Cox-de Boor plot) walks across **knot spans** governed by cubic (`p = 3`) basis bells `N_{i,3}(u)`. Each bell rises smoothly over only a few spans (`partition of unity: Σ N_{i,3}(u) = 1`), giving **local support**: moving pin `P₂` reshapes the middle arch while leaving the far ends `P₀` and `P₅` anchored.",
      callout: "Inspect the Inspector's N_{i,3}(u) bells: each curve peaks near its pin and drops to zero outside its local knot spans.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.68
      },
      visibleLayers: ["nurbs"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-4-brep",
      kicker: "CAD Topology",
      title: "Stitching Curves Into Solids With 7-Tier B-Rep Trees",
      body: "How does a CAD kernel like OpenCASCADE stitch curves into a drilled plate or solid cube? A Boundary Representation (B-Rep) keeps exact NURBS surfaces separate from a 7-tier topological tree: `Solid → Shell → Face → Loop → Coedge → Edge → Vertex`. Each **trimmed face** is a smooth surface patch clipped by a closed boundary `Loop` (like a rectangle minus a bolt-hole loop). Twin half-edge **Coedges** link adjacent faces walking shared seam edges in opposite directions so the solid stays watertight.",
      callout: "Below the curve, the 7-tier B-Rep tree records exact face-to-edge adjacency separately from smooth NURBS math.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.48
      },
      visibleLayers: ["nurbs", "tree"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-winding",
      kicker: "Occupancy Queries",
      title: "Signed Angles, Orientation, and the Winding Field w(q)",
      body: "To test whether query point `q` sits inside a solid, imagine standing in a closed room: walking counter-clockwise (CCW) along the walls wraps `+360°` (`+2π`) around you, whereas outside points see wall angles sweep forward and back to `0`. Using `atan2(cross, dot)` (where `cross` measures signed triangle area `sin Δθ` and `dot` measures projection `cos Δθ`), the Generalized Winding Number `w(q)` sums signed angles divided by `2π`: `+1` inside (blue), `0` outside (white), separated by the dashed `0.5` contour. Reversing all edges would give `w(q) = −1`.",
      callout: "Blue shading marks w(q) ≥ 0.5 (inside CCW loop); white outside sits near w(q) = 0.0.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 3.4,
        uEval: 0.48
      },
      visibleLayers: ["nurbs", "field"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-dirty-cad",
      kicker: "Dirty CAD Defects",
      title: "Why Exported Gaps and Flipped Normals Fool Naive Tests",
      body: "A real machined bracket is solid metal, yet exported industrial CAD files often drop seam edges (open gaps) or invert stored surface normals (`n → −n`). These **CAD file-translation defects** break naive ray-casting parity, shooting a red false-outside leak band straight across the interior, and turn closest-normal cells orange. Generalized Winding Numbers (GWN) bridge small cracks smoothly and ignore corrupted normal metadata.",
      callout: "Red leak bands expose ray-cast parity failure through a missing edge; GWN keeps inside/outside coherent.",
      presetPatch: {
        fieldMode: "raycast",
        openGap: true,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.48
      },
      visibleLayers: ["nurbs", "field", "query"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.56, ny: 0.48 }
    }
  ],
  steps: [
    {
      id: "nurbs-weights",
      title: "Rational NURBS Control Polygon & Weights",
      body: "Now test local control yourself. Suppose you need a tighter fillet near pin `P₂` while keeping the far wing ends `P₀` and `P₅` untouched. Because cubic basis functions `N_{i,3}(u)` vanish outside local knot spans and normalized rational weights stay positive and sum to `1`, raising `w₂` pulls the curve toward `P₂` inside the dashed convex hull without disturbing distant ends. Raise **NURBS Weight `wᵢ` ≥ 3.8** (or drag `P₂`).",
      tryPrompt:
        "Raise NURBS Weight wᵢ to ≥ 3.8 (or drag P₂ on the canvas) to sculpt a tight local arc without shifting P₀ or P₅.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.48
      },
      visibleControls: ["selectedCtrl", "selectedWeight", "uEval"],
      visibleLayers: ["nurbs"],
      focusHandles: ["ctrl-2", "ctrl-0", "ctrl-1", "ctrl-3", "ctrl-4", "ctrl-5"],
      hudIndices: [3, 0],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Raise NURBS Weight wᵢ to ≥ 3.8 for the selected control point",
        check: (sim, params) =>
          Math.max(Number(params.selectedWeight ?? 2.2), sim.weights[sim.selectedIdx] ?? 2.2) >= 3.8,
        progressText: (sim, params) => {
          const w = Math.max(Number(params.selectedWeight ?? 2.2), sim.weights[sim.selectedIdx] ?? 2.2);
          return `Weight P${sim.selectedIdx}: w = ${w.toFixed(1)} / 3.8`;
        },
        insight:
          "Higher rational weights attract the spline locally toward Pᵢ without ever escaping the convex hull."
      },
      whyExplanation:
        "Raising weight wᵢ on a single control point pulls the spline cleanly toward that corner without distorting distant ends P₀ and P₅. Because normalized rational basis weights stay non-negative and sum to 1, the curve can never leave the convex hull of its control polygon.",
      takeaway:
        "Rational weights locally pull a NURBS curve toward a control point while remaining bounded inside the convex hull.",
      formalization: {
        label: "Rational Cox-de Boor NURBS",
        formula:
          "C(u) = \\frac{\\sum_{i=0}^n N_{i,p}(u)\\,w_i\\,P_i}{\\sum_{i=0}^n N_{i,p}(u)\\,w_i}",
        note: "Because $N_{i,p}(u) \\ge 0$ and the rational basis weights sum to $1$, $C(u)$ always stays inside the convex hull of its control points.",
        citations: ["occt"]
      }
    },
    {
      id: "brep-hierarchy",
      title: "B-Rep Topology Tree: DeepCAD vs BrepGen",
      bridgePages: [
        {
          id: "bridge-nurbs-to-brep",
          kicker: "Concept Bridge",
          title: "From One Curve to a 7-Tier Watertight Solid Tree",
          body: "Step 1 shaped a single NURBS curve. To build a 3D solid, CAD kernels assemble curves into trimmed faces and link them through the newly revealed bottom 7-tier tree (`Solid → Shell → Face → Loop → Coedge → Edge → Vertex`). Generative CAD models choose between two ways to output this structure: predicting a sequence of 2D sketch-and-extrude commands, or generating the explicit face-edge B-Rep graph directly.",
          callout: "Inspect the 7-tier topology strip below the curve, then toggle between the two CAD representations in Step 2.",
          presetPatch: {
            fieldMode: "winding",
            openGap: false,
            flipNormal: false,
            selectedCtrl: 3,
            selectedWeight: 1.5,
            uEval: 0.32
          },
          visibleLayers: ["nurbs", "tree"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Below the curve, click the **tree toggle pill** to compare two generative CAD paradigms: **BrepGen** (Xu et al., 2024) diffuses the explicit `Face → Edge → Vertex` B-Rep tree directly (preserving curved aerodynamic skins and watertight Coedge adjacency), while **DeepCAD** (Wu et al., 2021) emits a sequential `[SketchLine, SketchArc, Extrude]` construction history (compact for prismatic blocks). You can also sweep curve parameter `u` to inspect the cubic basis bells `N_{i,3}(u)`.",
      tryPrompt:
        "Click the B-Rep tree toggle pill below the canvas to switch between BrepGen and DeepCAD.",
      presetPatch: {
        fieldMode: "winding",
        openGap: false,
        flipNormal: false,
        selectedCtrl: 3,
        selectedWeight: 1.5,
        uEval: 0.32
      },
      visibleControls: ["uEval", "selectedCtrl"],
      visibleLayers: ["nurbs", "tree"],
      focusHandles: ["ctrl-3", "ctrl-2"],
      hudIndices: [0, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Click the B-Rep tree toggle pill below the curve to compare BrepGen vs DeepCAD",
        check: (sim) => sim.toggledRepView,
        progressText: (sim, params) =>
          `Tree: ${sim.toggledRepView ? `${sim.repView === "deepcad" ? "DeepCAD" : "BrepGen"} toggled ✓` : "Click toggle pill below curve"} · u = ${Number(params.uEval ?? 0.32).toFixed(2)}`,
        insight:
          "B-Rep kernels preserve exact watertight adjacency by pairing NURBS surfaces with explicit topological Coedges."
      },
      whyExplanation:
        "Comparing BrepGen's face-edge tree with DeepCAD's command tokens shows why explicit topology matters: storing oriented Coedge adjacency guarantees neighboring trimmed faces meet watertight along seams instead of leaving tiny numerical cracks.",
      takeaway:
        "B-Rep kernels separate exact NURBS geometry from explicit Face-Edge-Vertex topology, which modern BrepGen models diffuse directly.",
      formalization: {
        label: "OpenCASCADE B-Rep Hierarchy",
        formula:
          "\\text{Solid} \\to \\text{Shell} \\to \\text{Face} \\to \\text{Loop} \\to \\text{Coedge} \\to \\text{Edge} \\to \\text{Vertex}",
        note: "Tracking oriented `Coedge` adjacency alongside trimmed `Geom_BSplineCurve` geometry prevents surface gaps from breaking solid modeling.",
        citations: ["occt", "wu2021deepcad", "xu2024brepgen"]
      }
    },
    {
      id: "dirty-cad-gwn",
      title: "Open Edge Gap: Ray-Cast Leak vs GWN",
      bridgePages: [
        {
          id: "bridge-brep-to-gwn",
          kicker: "Concept Bridge",
          title: "Testing Inside vs Outside When Real CAD Has Cracks",
          body: "Step 2 assumed an ideal watertight B-Rep loop. In practice, exported industrial CAD frequently drops a seam edge (the red open gap on the right flank). Naive ray-casting shoots one horizontal ray from query point `q` and counts wall crossings (odd = IN, even = OUT): one ray slipping out the crack paints an entire red false-outside band! Generalized Winding Number `w(q)` is **harmonic** inside the solid (smoothly averaged from all surrounding boundary angles with no abrupt jumps), keeping `w(q)` near `1` even across small cracks.",
          callout: "Watch the red parity leak disappear the instant you switch Occupancy Query Field to Winding w(q).",
          presetPatch: {
            fieldMode: "raycast",
            openGap: true,
            flipNormal: false,
            selectedCtrl: 2,
            selectedWeight: 2.2,
            uEval: 0.48
          },
          visibleLayers: ["nurbs", "field", "query"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.56, ny: 0.48 }
        }
      ],
      body: "The horizontal ray from query point `q` escapes right through the missing red edge on the right flank, losing one crossing so odd-even parity flips inside points to false-outside and paints a wide red leak band. Unlike brittle ray-casting, the **Generalized Winding Number `w(q)`** sums signed boundary angles smoothly, forming a **harmonic** inside/outside field that stays near `1` inside (well above the `0.5` cutoff) even across small cracks. Switch **Occupancy Query Field** to **Winding `w(q)`** and drag probe `q` across from the gap to see the leak vanish.",
      tryPrompt:
        "Switch Occupancy Query Field from Naive Ray / Normal to Winding w(q) and drag probe q across from the red gap.",
      presetPatch: {
        fieldMode: "raycast",
        openGap: true,
        flipNormal: false,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.48
      },
      visibleControls: ["fieldMode", "openGap"],
      visibleLayers: ["nurbs", "field", "query"],
      focusHandles: ["query"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.56, ny: 0.48 },
      goal: {
        prompt: "Switch Occupancy Query Field to Winding w(q) to eliminate the ray-cast leak",
        check: (_sim, params) => String(params.fieldMode) === "winding",
        progressText: (_sim, params) =>
          String(params.fieldMode) === "winding"
            ? "Winding w(q) active: leak healed!"
            : "Mode: Naive Ray / Normal (leaking through gap)",
        insight:
          "Because GWN is harmonic away from the boundary, small seam cracks cause only local perturbation instead of global parity failure."
      },
      whyExplanation:
        "Switching to the Generalized Winding Number healed the red leak band immediately. Because GWN sums signed angles smoothly from all surrounding edges (a harmonic field with no interior discontinuities), a small missing edge of angular span ε shifts w(q) by only ε / (2π), keeping interior points cleanly above 0.5 while ray-casting flips parity globally.",
      takeaway:
        "Generalized Winding Numbers degrade gracefully across non-watertight gaps where ray-cast parity catastrophically leaks.",
      formalization: {
        label: "2D Generalized Winding Number",
        formula:
          "w(q) = \\frac{1}{2\\pi} \\sum_{j} \\operatorname{atan2}\\!\\big((p_{j,0}-q)\\times(p_{j,1}-q),\\; (p_{j,0}-q)\\cdot(p_{j,1}-q)\\big)",
        note: "Here `cross` gives signed triangle area ($\\sin\\Delta\\theta$) and `dot` gives projection ($\\cos\\Delta\\theta$), so `atan2` returns the exact signed edge angle $\\Delta\\theta_j \\in (-\\pi, \\pi)$. An open crack of angular width $\\varepsilon$ shifts $w(q)$ by only $\\approx \\varepsilon / (2\\pi)$.",
        citations: ["jacobson2013"]
      }
    },
    {
      id: "raycast-anatomy",
      title: "Flipped Normal Voronoi Half-Plane Trap",
      bridgePages: [
        {
          id: "bridge-gap-to-normal",
          kicker: "Concept Bridge",
          title: "Closing the Gap Exposes a Second Defect: Flipped Normals",
          body: "We now seal the open seam gap and inject a different dirty-CAD defect: one top boundary edge carries an inverted normal (`n → −n`, red arrow pointing inward). Closest-normal SDF finds the single nearest wall point `p*` and tests `(q − p*) · n`: every query point closest to that red edge lies inside its **Voronoi cell** (the orange wedge) and flips sign! The B-Rep tree returns below as a reminder that flipped metadata lives on the topological `Face/Coedge` while edge endpoints remain intact.",
          callout: "Even on a watertight loop, one corrupted normal arrow reverses its entire orange Voronoi wedge.",
          presetPatch: {
            fieldMode: "raycast",
            openGap: false,
            flipNormal: true,
            selectedCtrl: 2,
            selectedWeight: 2.2,
            uEval: 0.48
          },
          visibleLayers: ["nurbs", "field", "query", "tree"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "With the seam gap closed, one top boundary edge now carries an inverted normal (`n → −n`, red arrow pointing inward). Naive closest-normal SDF locates the nearest boundary point `p*` and checks the signed dot test `(q − p*) · n` (positive outside, negative inside), so every point inside that segment's **Voronoi wedge** (the orange region closest to the corrupted edge) flips sign to false-outside. Exact **GWN** stays immune because it sums signed angles purely from oriented edge endpoints, ignoring normal metadata. Drag probe `q` into the orange wedge and answer the check.",
      tryPrompt:
        "Drag probe q into the orange Voronoi wedge under the top n → -n face, then answer the Concept Check.",
      presetPatch: {
        fieldMode: "raycast",
        openGap: false,
        flipNormal: true,
        selectedCtrl: 2,
        selectedWeight: 2.2,
        uEval: 0.48
      },
      visibleControls: ["fieldMode", "flipNormal", "openGap"],
      visibleLayers: ["nurbs", "field", "query", "tree"],
      focusHandles: ["query", "ctrl-2"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "Why does flipping one segment's normal $n \\to -n$ create an orange wedge of false-outside errors in Closest-Normal SDF?",
        options: [
          "Every query point in that segment's Voronoi cell projects onto the flipped normal and reverses its signed dot product.",
          "Flipping a normal removes the segment from the boundary loop.",
          "Winding numbers use nearest-neighbor normals instead of edge endpoints.",
          "Flipping one normal changes all control weights wᵢ to zero."
        ],
        correctIndex: 0,
        hint: "Follow the dashed leader from q to its closest boundary segment: when that segment carries n → -n, what happens to (q − p*) · n?",
        explanation:
          "Closest-normal occupancy tests the dot product with the nearest segment's normal, so an inverted normal corrupts its entire Voronoi cell while GWN relies only on edge orientation."
      },
      whyExplanation:
        "Dragging probe q into the orange wedge confirmed that one inverted face normal flips the sign test across its entire Voronoi cell. Because Generalized Winding Numbers compute signed angles purely from oriented edge endpoints (p₀, p₁), corrupted normal metadata cannot fool them.",
      takeaway:
        "Inverted face normals corrupt closest-normal SDF tests across their Voronoi cells, whereas generalized winding numbers stay invariant.",
      formalization: {
        label: "Closest-Normal Sign vs Oriented Winding",
        formula:
          "\\operatorname{sign}\\!\\big((q - p^*) \\cdot (-n)\\big) = -\\operatorname{sign}\\!\\big((q - p^*) \\cdot n\\big)",
        note: "Fast multipole winding numbers group distant edges into hierarchical tree clusters so queries run in $O(\\log N)$ instead of scanning every edge, bypassing corrupted normal metadata before PDE meshing.",
        citations: ["jacobson2013", "barill2018"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab21-q1-nurbs-hull",
      title: "Convex Hull Property of Rational NURBS",
      question:
        "If you raise NURBS weight w₂ on control point P₂ from 1.0 up to 5.0, how does curve C(u) behave?",
      options: [
        "It shoots outside the dashed control polygon to infinity",
        "It pulls tightly closer to P₂ while always staying inside the control polygon's convex hull",
        "It becomes completely flat and ignores P₂",
        "It breaks open the closed B-Rep boundary loop"
      ],
      correctIndex: 1,
      hint: "All rational weights remain non-negative and normalize so their sum equals 1.",
      explanation:
        "Since every basis weight wᵢ N_{i,p}(u) / Σ wⱼ N_{j,p}(u) is non-negative and sums to 1, C(u) is always a convex combination of control points Pᵢ, pulling locally closer to P₂ as w₂ grows while never escaping the convex hull.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 2, selectedWeight: 4.5, uEval: 0.48 },
      visibleLayers: ["nurbs"],
      hudIndices: [3]
    },
    {
      id: "lab21-q2-brep-coedge",
      title: "Purpose of Coedges in B-Rep Topology",
      question:
        "In OpenCASCADE's Solid → Shell → Face → Loop → Coedge → Edge → Vertex hierarchy, why do kernels store explicit Coedges?",
      options: [
        "To lower polygon display resolution on mobile phones",
        "To replace NURBS control points with uniform voxels",
        "To record exact oriented face-to-edge adjacency so neighboring trimmed surfaces stitch together watertight without gaps",
        "To automatically compute supersonic shock angles"
      ],
      correctIndex: 2,
      hint: "Two neighboring faces share the same geometric edge yet walk it in opposite loop orientations.",
      explanation:
        "Each geometric edge belongs to two adjacent face loops traversed in opposite directions. Explicit Coedge pointers bind those oriented traversals together so meshing and CAD kernels maintain exact watertight topology.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "tree"],
      hudIndices: [0]
    },
    {
      id: "lab21-q3-gwn-crack",
      title: "How Much a Small Gap Shifts Winding w(q)",
      question:
        "On a closed loop, an interior point q has winding number w(q) = 1.00. Suppose export drops a tiny edge subtending 0.2 radians (~11°) as seen from q. Roughly what happens to w(q)?",
      options: [
        "It drops immediately to 0.00 everywhere inside the solid",
        "It explodes to +∞ inside the gap",
        "It flips negative to −1.00 across the whole interior",
        "It dips smoothly by only 0.2 / (2π) ≈ 0.032 to ~0.97, staying clearly inside (≥ 0.5)"
      ],
      correctIndex: 3,
      hint: "Recall w(q) sums signed edge angles divided by 2π (≈ 6.28 rad).",
      explanation:
        "Because each oriented edge contributes Δθⱼ / (2π), omitting a crack of angular width 0.2 rad subtracts only 0.2 / (2π) ≈ 0.032, leaving w(q) ≈ 0.97. By contrast, a ray slipping through that crack flips ray-cast parity catastrophically from IN to OUT.",
      presetPatch: { fieldMode: "winding", openGap: true, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "field", "query"],
      hudIndices: [0, 1]
    },
    {
      id: "lab21-q4-raycast-failure",
      title: "Why Ray-Cast Parity Breaks on Leaky CAD",
      question:
        "Why does naive ray-casting misclassify a wide red horizontal band of points inside the part when one edge is deleted on the right flank?",
      options: [
        "Every point whose horizontal ray escapes through the missing edge counts one fewer wall crossing, flipping odd (IN) parity to even (OUT)",
        "Ray-casting ignores all vertical boundary edges by default",
        "Deleting one edge automatically flips the orientation of every other edge",
        "Ray-casting requires all NURBS weights wᵢ to equal 1.0"
      ],
      correctIndex: 0,
      hint: "Trace a horizontal ray from probe q rightward straight out through the red open gap.",
      explanation:
        "Even-odd ray parity assumes the boundary loop is strictly closed. Any interior point lined up with an open crack loses 1 crossing along that ray, turning odd IN into even OUT across the whole shadow band.",
      presetPatch: { fieldMode: "raycast", openGap: true, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "field", "query"],
      hudIndices: [0, 1]
    },
    {
      id: "lab21-q5-deepcad-vs-brepgen",
      title: "DeepCAD Sequences vs BrepGen Trees",
      question:
        "Why can BrepGen represent free-form aerodynamic blends more directly than DeepCAD's sketch-extrude command grammar?",
      options: [
        "Because DeepCAD uses only 2D winding numbers with zero edges",
        "Because BrepGen diffuses the structured B-Rep tree of NURBS faces, trimmed edges, and shared vertices directly instead of limiting parts to fixed prismatic sketch-extrude tokens",
        "Because BrepGen eliminates all face-edge topology completely",
        "Because DeepCAD only outputs unordered point clouds"
      ],
      correctIndex: 1,
      hint: "Compare what primitives a fixed sketch-and-extrude vocabulary handles versus diffusing general NURBS surfaces.",
      explanation:
        "Command grammars like DeepCAD excel on prismatic blocks, holes, and extrusions yet struggle with free-form doubly curved fillets and aerodynamic skins. Diffusing explicit NURBS B-Rep face-edge trees handles complex organic and aerospace geometry natively.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 3, selectedWeight: 1.5, uEval: 0.48 },
      visibleLayers: ["nurbs", "tree"],
      hudIndices: [0]
    }
  ],
  diveDeeper: [
    {
      id: "nurbs-occt",
      title: "Cox-de Boor NURBS & OCCT Topology Hierarchy",
      category: "theory",
      formula: "C(u) = \\frac{\\sum_{i=0}^n N_{i,p}(u)\\,w_i\\,P_i}{\\sum_{i=0}^n N_{i,p}(u)\\,w_i}",
      markdown:
        "Non-Uniform Rational B-Splines (NURBS) unify exact conic sections (circles, ellipses via rational weights) with free-form $C^{p-1}$ parametric curves. In OpenCASCADE [@occt], geometric surfaces (`Geom_BSplineCurve`, `Geom_BSplineSurface`) live underneath topological containers (`TopoDS_Solid → Shell → Face → Wire/Loop → Edge → Vertex`), separating trimming tolerances from exact parametric math.",
      citations: ["occt"]
    },
    {
      id: "gwn-fast",
      title: "Generalized Winding Numbers & Fast Multipole Evaluation",
      category: "theory",
      formula: "w(q) = \\frac{1}{2\\pi} \\sum_{j} \\operatorname{atan2}\\big((p_0-q)\\times(p_1-q),\\; (p_0-q)\\cdot(p_1-q)\\big)",
      markdown:
        "Introduced for robust inside-outside segmentation of messy polygon soups [@jacobson2013], the Generalized Winding Number equals $1$ inside and $0$ outside any closed oriented manifold, and smoothly interpolates harmonic values across boundary cracks. Fast winding numbers [@barill2018] accelerate queries to $O(\\log N)$ via Barnes-Hut / dipole multipole trees, which is essential before meshing or PDE voxelization.",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "deepcad-brepgen",
      title: "From DeepCAD Command Tokens to BrepGen Diffusion",
      category: "architecture",
      markdown:
        "[@wu2021deepcad] tokenized 2D sketch primitives and extrusion operations into Transformer sequences, proving neural CAD generation works for simple prismatic parts. However, free-form surfaces and complex fillets break fixed command grammars. [@xu2024brepgen] instead diffuses a structured tree of NURBS faces, trimmed edges, and shared vertices, preserving explicit topological adjacency.",
      citations: ["wu2021deepcad", "xu2024brepgen"]
    }
  ],
  initSim(params): BrepWindingSim {
    return {
      ctrlPts: DEFAULT_NURBS_CTRL.map((p) => ({ ...p })),
      weights: [...DEFAULT_NURBS_WEIGHTS],
      selectedIdx: Math.round(Number(params.selectedCtrl ?? 2)),
      queryPt: { x: -0.05, y: 0.04 },
      repView: "brepgen",
      toggledRepView: false,
      lastCtrlParam: Math.round(Number(params.selectedCtrl ?? 2)),
      lastWeightParam: Number(params.selectedWeight ?? 2.2),
      lastShowTree: true
    };
  },
  resetSim(sim, params) {
    sim.ctrlPts = DEFAULT_NURBS_CTRL.map((p) => ({ ...p }));
    sim.weights = [...DEFAULT_NURBS_WEIGHTS];
    sim.selectedIdx = Math.round(Number(params.selectedCtrl ?? 2));
    sim.queryPt = { x: -0.05, y: 0.04 };
    sim.repView = "brepgen";
    sim.toggledRepView = false;
    sim.lastCtrlParam = sim.selectedIdx;
    sim.lastWeightParam = Number(params.selectedWeight ?? 2.2);
    sim.lastShowTree = true;
  },
  getHud(sim, params) {
    syncWeightParams(sim, params);
    const openGap = Boolean(params.openGap);
    const flipNormal = Boolean(params.flipNormal);
    const brep = buildBrepLoop(sim.ctrlPts, sim.weights, { openGap, flipNormal });
    const wVal = generalizedWindingNumber(sim.queryPt, brep.segs);
    const ray = naiveRayCastInside(sim.queryPt, brep.segs);
    const cn = naiveClosestNormalSign(sim.queryPt, brep.segs);
    const wIn = wVal >= 0.5;
    const leak = ray.inside !== wIn;
    const flipErr = cn.inside !== wIn;

    return [
      {
        label: "Winding w(q)",
        value: wVal.toFixed(3),
        unit: wIn ? "IN" : "OUT",
        tone: wIn ? "blue" : "ink"
      },
      {
        label: "Ray-Cast",
        value: ray.inside ? "IN" : "OUT",
        unit: leak ? "LEAK!" : `${ray.hits} hits`,
        tone: leak ? "red" : "green"
      },
      {
        label: "Closest Normal",
        value: cn.inside ? "IN" : "OUT",
        unit: flipErr ? "FLIP ERR" : "OK",
        tone: flipErr ? "red" : "green"
      },
      {
        label: `Weight P${sim.selectedIdx}`,
        value: (sim.weights[sim.selectedIdx] ?? 1).toFixed(1),
        tone: "purple"
      }
    ];
  },
  draw(ctx, safe, state) {
    const { sim, params, hoveredHandle, activeHandle } = state;
    syncWeightParams(sim, params);
    const showTree = hasLayer(state, "tree");
    const showField = hasLayer(state, "field");
    const showQuery = hasLayer(state, "query");
    sim.lastShowTree = showTree;
    const L = computeLayout(safe, showTree);
    const fieldMode = String(params.fieldMode ?? "winding");
    const openGap = Boolean(params.openGap);
    const flipNormal = Boolean(params.flipNormal);
    const uEval = Number(params.uEval ?? 0.48);

    const brep = buildBrepLoop(sim.ctrlPts, sim.weights, { openGap, flipNormal });

    drawPanelFrame(
      ctx,
      L.topBox.x,
      L.topBox.y,
      L.topBox.w,
      L.topBox.h,
      !showField
        ? "Rational NURBS Control Polygon & Weights"
        : fieldMode === "winding"
          ? "Rational NURBS & Generalized Winding Field w(q)"
          : "Dirty CAD Failure Mode: Ray-Cast Parity & Normal Sign",
      openGap ? "GAP DEFECT ACTIVE" : flipNormal ? "NORMAL FLIPPED" : "WATERTIGHT B-REP",
      !showField || fieldMode === "winding" ? PALETTE.blue : PALETTE.orange
    );

    // Clip field rendering strictly inside arena
    ctx.save();
    ctx.beginPath();
    ctx.rect(L.arena.x, L.arena.y, L.arena.w, L.arena.h);
    ctx.clip();

    // 1. Field heatmap grid (revealed in field layer)
    const nx = 44;
    const ny = 32;
    const cw = L.arena.w / nx;
    const ch = L.arena.h / ny;
    const wGrid = new Float32Array((nx + 1) * (ny + 1));

    if (showField) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const sx = L.arena.x + (ix + 0.5) * cw;
          const sy = L.arena.y + (iy + 0.5) * ch;
          const q = screenToWorld(sx, sy, L);
          const w = generalizedWindingNumber(q, brep.segs);
          if (fieldMode === "winding") {
            const t = Math.max(0, Math.min(1, w));
            if (t > 0.05) {
              ctx.fillStyle = `rgba(42, 120, 214, ${(t * 0.23).toFixed(3)})`;
              ctx.fillRect(L.arena.x + ix * cw, L.arena.y + iy * ch, cw + 0.6, ch + 0.6);
            }
          } else {
            const r = naiveRayCastInside(q, brep.segs);
            const cn = naiveClosestNormalSign(q, brep.segs);
            const trueIn = w >= 0.5;
            const rayErr = r.inside !== trueIn;
            const cnErr = flipNormal && cn.inside !== trueIn;
            if (rayErr && cnErr) {
              ctx.fillStyle = "rgba(227, 73, 72, 0.34)";
              ctx.fillRect(L.arena.x + ix * cw, L.arena.y + iy * ch, cw + 0.6, ch + 0.6);
            } else if (rayErr) {
              ctx.fillStyle = "rgba(227, 73, 72, 0.24)";
              ctx.fillRect(L.arena.x + ix * cw, L.arena.y + iy * ch, cw + 0.6, ch + 0.6);
            } else if (cnErr) {
              ctx.fillStyle = "rgba(235, 104, 52, 0.30)";
              ctx.fillRect(L.arena.x + ix * cw, L.arena.y + iy * ch, cw + 0.6, ch + 0.6);
            } else if (r.inside) {
              ctx.fillStyle = "rgba(42, 120, 214, 0.14)";
              ctx.fillRect(L.arena.x + ix * cw, L.arena.y + iy * ch, cw + 0.6, ch + 0.6);
            }
          }
        }
      }

      // 2. Crisp w(q) = 0.5 contour via marching-squares segments when in winding mode
      if (fieldMode === "winding") {
        for (let iy = 0; iy <= ny; iy++) {
          for (let ix = 0; ix <= nx; ix++) {
            const sx = L.arena.x + ix * cw;
            const sy = L.arena.y + iy * ch;
            const q = screenToWorld(sx, sy, L);
            wGrid[iy * (nx + 1) + ix] = generalizedWindingNumber(q, brep.segs);
          }
        }
        ctx.beginPath();
        ctx.strokeStyle = "rgba(42, 120, 214, 0.65)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        for (let iy = 0; iy < ny; iy++) {
          for (let ix = 0; ix < nx; ix++) {
            const v00 = wGrid[iy * (nx + 1) + ix] - 0.5;
            const v10 = wGrid[iy * (nx + 1) + ix + 1] - 0.5;
            const v11 = wGrid[(iy + 1) * (nx + 1) + ix + 1] - 0.5;
            const v01 = wGrid[(iy + 1) * (nx + 1) + ix] - 0.5;
            const pts: Vec2[] = [];
            const x0 = L.arena.x + ix * cw;
            const y0 = L.arena.y + iy * ch;
            const edge = (va: number, vb: number, ax: number, ay: number, bx: number, by: number) => {
              if ((va >= 0 && vb < 0) || (va < 0 && vb >= 0)) {
                const t = va / (va - vb);
                pts.push({ x: ax + t * (bx - ax), y: ay + t * (by - ay) });
              }
            };
            edge(v00, v10, x0, y0, x0 + cw, y0);
            edge(v10, v11, x0 + cw, y0, x0 + cw, y0 + ch);
            edge(v11, v01, x0 + cw, y0 + ch, x0, y0 + ch);
            edge(v01, v00, x0, y0 + ch, x0, y0);
            if (pts.length >= 2) {
              ctx.moveTo(pts[0].x, pts[0].y);
              ctx.lineTo(pts[1].x, pts[1].y);
            }
          }
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 3. Control polygon (convex hull frame)
    ctx.beginPath();
    sim.ctrlPts.forEach((p, idx) => {
      const sp = worldToScreen(p, L);
      if (idx === 0) ctx.moveTo(sp.x, sp.y);
      else ctx.lineTo(sp.x, sp.y);
    });
    ctx.closePath();
    ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // 4. B-Rep segments
    for (const seg of brep.segs) {
      const a = worldToScreen(seg.p0, L);
      const b = worldToScreen(seg.p1, L);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = seg.normalFlipped ? PALETTE.red : PALETTE.ink;
      ctx.lineWidth = seg.normalFlipped ? 3.0 : 2.4;
      ctx.stroke();

      if (seg.normalFlipped) {
        const mx = 0.5 * (a.x + b.x);
        const my = 0.5 * (a.y + b.y);
        const tx = b.x - a.x;
        const ty = b.y - a.y;
        const len = Math.hypot(tx, ty) || 1;
        // Screen inward normal (flipped from outward)
        const nxScr = -(ty / len) * 20;
        const nyScr = (tx / len) * 20;
        drawArrow(ctx, mx, my, mx + nxScr, my + nyScr, {
          color: PALETTE.red,
          lineWidth: 1.6,
          headLen: 6
        });
      }
    }

    // Highlight gap segment if openGap is active
    if (openGap && brep.allSegs[brep.gapSegIndex]) {
      const g0 = brep.allSegs[brep.gapSegIndex];
      const g1 = brep.allSegs[brep.gapSegIndex + 1];
      const ga = worldToScreen(g0.p0, L);
      const gb = worldToScreen((g1 && g1.kind === "nurbs" ? g1.p1 : g0.p1), L);
      ctx.beginPath();
      ctx.moveTo(ga.x, ga.y);
      ctx.lineTo(gb.x, gb.y);
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      drawPillLabel(ctx, "OPEN GAP", 0.5 * (ga.x + gb.x) + 34, 0.5 * (ga.y + gb.y), {
        color: PALETTE.red,
        bg: "#fef2f2",
        border: "#fecaca",
        bounds: L.arena
      });
    }

    if (flipNormal && brep.allSegs[brep.flippedSegIndex]) {
      const f = brep.allSegs[brep.flippedSegIndex];
      const fm = worldToScreen(
        { x: 0.5 * (f.p0.x + f.p1.x), y: 0.5 * (f.p0.y + f.p1.y) },
        L
      );
      drawPillLabel(ctx, "n → -n", fm.x, fm.y - 22, {
        color: PALETTE.red,
        bg: "#fef2f2",
        border: "#fecaca",
        bounds: L.arena
      });
    }

    // 5. Curve evaluation marker C(u)
    const evalRes = evalRationalNurbs(uEval, sim.ctrlPts, sim.weights, 3);
    const cScr = worldToScreen(evalRes.point, L);
    ctx.save();
    ctx.translate(cScr.x, cScr.y);
    ctx.rotate(Math.PI / 4);
    ctx.fillStyle = PALETTE.purple;
    ctx.fillRect(-4.5, -4.5, 9, 9);
    ctx.restore();
    drawPillLabel(ctx, `C(${uEval.toFixed(2)})`, cScr.x, cScr.y - 16, {
      color: PALETTE.purple,
      border: PALETTE.purple + "55",
      bounds: L.arena
    });

    // 6. Query probe rays / closest-normal diagnostics
    const qScr = worldToScreen(sim.queryPt, L);
    const wVal = generalizedWindingNumber(sim.queryPt, brep.segs);
    const ray = naiveRayCastInside(sim.queryPt, brep.segs);
    const cn = naiveClosestNormalSign(sim.queryPt, brep.segs);
    const wIn = wVal >= 0.5;

    if (showQuery && fieldMode === "raycast") {
      const rayEnd = L.arena.x + L.arena.w - 6;
      const leak = ray.inside !== wIn;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(qScr.x, qScr.y);
      ctx.lineTo(rayEnd, qScr.y);
      ctx.strokeStyle = leak ? PALETTE.red : PALETTE.blue;
      ctx.lineWidth = leak ? 2.2 : 1.5;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.restore();

      for (const hp of ray.hitPoints) {
        const hs = worldToScreen(hp, L);
        ctx.beginPath();
        ctx.arc(hs.x, hs.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.blue;
        ctx.fill();
      }
      if (leak) {
        drawPillLabel(ctx, "RAY LEAK!", Math.min(rayEnd - 38, qScr.x + 86), qScr.y - 14, {
          color: PALETTE.red,
          bg: "#fef2f2",
          border: "#fecaca",
          bounds: L.arena
        });
      }

      const cpScr = worldToScreen(cn.closestPoint, L);
      drawDashedLeader(ctx, qScr.x, qScr.y, cpScr.x, cpScr.y, cn.flippedHit ? PALETTE.red : PALETTE.sub);
      if (flipNormal) {
        drawPillLabel(
          ctx,
          L.arena.w < 330 ? "Orange = Voronoi flip error" : "Orange wedge = Closest-Normal Voronoi sign-flip error",
          L.arena.x + 8,
          L.arena.y + L.arena.h - 14,
          { align: "left", color: PALETTE.orange, bg: "#fff7ed", border: "#fed7aa", bounds: L.arena }
        );
      }
    }

    // 7. Draggable handles (Control pts + Query Probe q)
    sim.ctrlPts.forEach((p, idx) => {
      const id = `ctrl-${idx}`;
      if (!isHandleFocused(state, id)) return;
      const sp = worldToScreen(p, L);
      const isSel = idx === sim.selectedIdx;
      const compactCtrlLabels = L.arena.w < 340 && !isSel && !isHandleFocused(state, "query");
      drawDragHandle(
        ctx,
        {
          id,
          x: sp.x,
          y: sp.y,
          radius: isSel ? 8.5 : 7,
          label: isSel
            ? `P${idx} w=${(sim.weights[idx] ?? 1).toFixed(1)}`
            : compactCtrlLabels
              ? undefined
              : `P${idx}`
        },
        {
          hovered: hoveredHandle === id,
          active: activeHandle === id,
          accent: isSel ? PALETTE.purple : PALETTE.blue,
          labelOffsetY: p.y < 0 ? 18 : -18,
          bounds: L.arena
        }
      );
    });

    if (showQuery && isHandleFocused(state, "query")) {
      drawDragHandle(
        ctx,
        {
          id: "query",
          x: qScr.x,
          y: qScr.y,
          radius: 9,
          label: `q w=${wVal.toFixed(2)}`
        },
        {
          hovered: hoveredHandle === "query",
          active: activeHandle === "query",
          accent: PALETTE.orange,
          labelOffsetY: 20,
          bounds: L.arena
        }
      );
    }

    ctx.restore(); // unclip arena

    if (!showTree) {
      return;
    }

    // 8. Bottom B-Rep Topology Tree strip inside safe
    const tb = L.treeBox;
    drawRoundedBox(ctx, tb.x, tb.y, tb.w, tb.h, 12, {
      fill: "rgba(255, 255, 255, 0.92)",
      stroke: PALETTE.line,
      shadow: true
    });

    ctx.save();
    ctx.beginPath();
    ctx.rect(tb.x + 2, tb.y + 2, tb.w - 4, tb.h - 4);
    ctx.clip();

    ctx.font = L.compactTree
      ? '700 10px Inter, ui-sans-serif, system-ui, sans-serif'
      : '700 11px Inter, ui-sans-serif, system-ui, sans-serif';
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(
      L.stackedHeader ? "B-Rep Tree (OCCT)" : "B-Rep Topology Tree (OCCT)",
      tb.x + 12,
      tb.y + (L.stackedHeader ? 13 : 17)
    );

    // Clickable toggle pill (stacked under header on < 420px)
    const tp = L.togglePill;
    drawRoundedBox(ctx, tp.x, tp.y, tp.w, tp.h, 99, {
      fill: sim.repView === "brepgen" ? "#f3e8ff" : "#eff6ff",
      stroke: sim.repView === "brepgen" ? PALETTE.purple : PALETTE.blue
    });
    ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = sim.repView === "brepgen" ? PALETTE.purple : PALETTE.blue;
    ctx.textAlign = "center";
    ctx.fillText(
      sim.repView === "brepgen" ? "BrepGen Tree ⇄" : "DeepCAD Seq ⇄",
      tp.x + tp.w * 0.5,
      tp.y + tp.h * 0.5 + 0.5
    );

    // Row 1: Canonical B-Rep hierarchy nodes
    const nodes = L.stackedHeader
      ? ["Solid", "Face", "Loop", "Coedge", "Edge", "Vtx"]
      : ["Solid", "Shell", "Face", "Loop", "Coedge", "Edge", "Vertex"];
    const arrowGap = L.stackedHeader ? 7 : 12;
    const nodeW = Math.min(82, Math.max(26, (tb.w - 24 - (nodes.length - 1) * arrowGap) / nodes.length));
    const totalW = nodes.length * nodeW + (nodes.length - 1) * arrowGap;
    const startX = tb.x + (tb.w - totalW) * 0.5;
    const rowY = L.stackedHeader
      ? tp.y + tp.h + Math.max(13, (tb.y + tb.h - (tp.y + tp.h)) * 0.52)
      : L.compactTree
        ? tb.y + tb.h * 0.62
        : tb.y + 46;

    nodes.forEach((lbl, i) => {
      const nxPos = startX + i * (nodeW + arrowGap);
      drawRoundedBox(ctx, nxPos, rowY - 9, nodeW, 18, 5, {
        fill: i <= 2 ? "#f8fafc" : "#ffffff",
        stroke: i === 2 || i === nodes.length - 2 ? PALETTE.blue : PALETTE.line
      });
      ctx.font = L.stackedHeader
        ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "center";
      ctx.fillText(lbl, nxPos + nodeW * 0.5, rowY + 0.5);
      if (i < nodes.length - 1) {
        drawArrow(ctx, nxPos + nodeW + 1, rowY, nxPos + nodeW + arrowGap - 1, rowY, {
          color: PALETTE.mute,
          lineWidth: 1.1,
          headLen: 3.5
        });
      }
    });

    // Row 2: DeepCAD vs BrepGen comparison caption (shown when vertical room permits)
    if (!L.compactTree && !L.stackedHeader) {
      ctx.font = '500 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      const desc =
        sim.repView === "brepgen"
          ? "BrepGen (2024): Diffuses Face → Edge → Vertex latents directly with explicit topological adjacency."
          : "DeepCAD (2021): Autoregressive [SketchLine, SketchArc, Extrude] token sequence (no direct NURBS tree).";
      ctx.fillText(desc, tb.x + 14, tb.y + tb.h - 13, tb.w - 28);
    }
    ctx.restore();
  },
  getHandles(safe, state) {
    const showTree = hasLayer(state, "tree");
    const showQuery = hasLayer(state, "query");
    const L = computeLayout(safe, showTree);
    const { sim } = state;
    const handles: DragHandle[] = [];
    sim.ctrlPts.forEach((p, idx) => {
      const id = `ctrl-${idx}`;
      if (!isHandleFocused(state, id)) return;
      const sp = worldToScreen(p, L);
      handles.push({
        id,
        x: sp.x,
        y: sp.y,
        radius: idx === sim.selectedIdx ? 9 : 7
      });
    });
    if (showQuery && isHandleFocused(state, "query")) {
      const qScr = worldToScreen(sim.queryPt, L);
      handles.push({
        id: "query",
        x: qScr.x,
        y: qScr.y,
        radius: 9
      });
    }
    return handles;
  },
  onDrag(handleId, ctx, sim) {
    const L = computeLayout(ctx.safe, sim.lastShowTree);
    const wPos = screenToWorld(ctx.x, ctx.y, L);
    if (handleId === "query") {
      sim.queryPt = wPos;
      return;
    }
    if (handleId.startsWith("ctrl-")) {
      const idx = Number(handleId.slice(5));
      if (idx >= 0 && idx < sim.ctrlPts.length) {
        sim.ctrlPts[idx] = wPos;
        sim.selectedIdx = idx;
      }
    }
  },
  onClick(ctx, sim) {
    const L = computeLayout(ctx.safe, sim.lastShowTree);
    const tp = L.togglePill;
    if (
      sim.lastShowTree &&
      ctx.x >= tp.x &&
      ctx.x <= tp.x + tp.w &&
      ctx.y >= tp.y &&
      ctx.y <= tp.y + tp.h
    ) {
      sim.repView = sim.repView === "brepgen" ? "deepcad" : "brepgen";
      sim.toggledRepView = true;
      return true;
    }
    // Clicking inside the drafting arena moves query probe q directly for instant inspection
    if (
      ctx.x >= L.arena.x &&
      ctx.x <= L.arena.x + L.arena.w &&
      ctx.y >= L.arena.y &&
      ctx.y <= L.arena.y + L.arena.h
    ) {
      sim.queryPt = screenToWorld(ctx.x, ctx.y, L);
      return true;
    }
    return false;
  },
  Inspector: BrepWindingInspector
};
