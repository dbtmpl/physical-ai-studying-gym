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
      body: "Imagine running your hand along a smooth airplane wing or a curved metal bracket cut on a milling machine. If an engineer tries to store that shape as a raw bag of flat triangles from the start, every curved fillet turns into a faceted staircase, and tiny gaps open wherever two curved panels intersect. Those leaks ruin both physical manufacturing toolpaths and downstream fluid or stress simulations.\n\nTo avoid those computer representation artifacts, engineering CAD kernels store exact smooth parametric curves first and build triangle meshes only later. Look at the canvas right now: the dark continuous arch is a smooth boundary curve guided by six draggable control pins labeled $P_0$ through $P_5$, surrounded by a dashed control polygon. The purple diamond marks a single point $C(u)$ evaluated along the curve as parameter $u$ runs from $0$ to $1$. Next, we see how numeric weights let this single curve bend into exact circular arcs without ever escaping its dashed frame.",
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
      title: "Convex Hulls, Weights, and Exact Circular Arcs",
      body: "Slide 1 introduced the six control pins $P_0$ through $P_5$ that guide our smooth boundary. How can a handful of pins draw both free-form aerodynamic curves and exact circular bolt holes? Engineers use **Non-Uniform Rational B-Splines (NURBS)**, which are smooth curves built as weighted averages of their control pins. Each pin $P_i$ carries a positive **weight** $w_i$ measuring how strongly that pin pulls the curve toward itself, divided by the total weighted sum of all active pins.\n\nWatch what changed on screen after raising the weight $w_2$ on pin $P_2$: the upper arch pulled sharply toward $P_2$ into a tighter bend. Even with a large weight, the curve can never shoot outside the dashed **convex hull** (the tightest rubber band wrapped around the control pins), because every normalized weight stays positive and all weights sum to `1`. Ordinary polynomial curves cannot trace exact circles, yet dividing by the sum of weights turns weighted averages into exact circles, ellipses, and conic arcs. Next, we zoom into why moving one pin reshapes only its local neighborhood.",
      callout: "Raising weight $w_2$ pulls $C(u)$ tightly toward $P_2$ while rational normalization keeps exact circular arcs inside the convex hull.",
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
      title: "Cubic Basis Bells and Local Knot Spans",
      body: "Slide 2 showed that raising weight $w_2$ bends the curve toward pin $P_2$, yet notice that the far endpoints $P_0$ and $P_5$ barely moved. Why does a designer's edit near the middle of a wing stay local instead of warping the entire fuselage? The answer lies in **B-spline basis functions** $N_{i,p}(u)$, which are smooth bell-shaped influence curves assigned to each pin $P_i$ over segments of the parameter line called **knot spans**.\n\nHere we use cubic splines of degree $p = 3$, meaning each bell $N_{i,3}(u)$ rises smoothly over a few adjacent knot spans and drops cleanly to zero everywhere else. At every position $u$ between $0$ and $1$, the active bells add up to `1` (**partition of unity**), so the curve stays smooth and predictable. On screen, the purple diamond $C(u)$ has advanced further along the right flank of the arch, matching the dashed vertical line in the Inspector's Cox-de Boor bell plot. This **local support** lets engineers sculpt one fillet without disturbing distant seams, and next we see how CAD kernels stitch many curves into a watertight solid.",
      callout: "Each cubic basis bell $N_{i,3}(u)$ peaks near its own pin and drops to zero outside its local knot spans.",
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
      body: "Slides 1 through 3 shaped a single smooth curve. A real machined part, however, is a closed 3D solid made of dozens of curved faces meeting along sharp or filleted seams. To keep those seams airtight, CAD kernels like OpenCASCADE use a **Boundary Representation (B-Rep)**, which stores exact NURBS curve math separately from a 7-tier connectivity tree shown in the new bottom panel: `Solid -> Shell -> Face -> Loop -> Coedge -> Edge -> Vertex`.\n\nThink of each **trimmed face** as a smooth sheet of paper cut cleanly along a closed boundary **Loop**, such as a metal plate with a circular bolt-hole loop punched out. Where two faces meet along a shared seam **Edge**, the kernel stores two directed half-edges called **Coedges** that walk that seam in opposite directions. Storing explicit Coedge links guarantees neighboring surfaces know they share the exact same boundary with zero cracks. Next, we ask how a physics solver tests whether any point in space sits inside or outside that closed loop.",
      callout: "Below the curve, the 7-tier B-Rep tree records exact face-to-edge connectivity separately from smooth NURBS geometry.",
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
      title: "Signed Angles, Orientation, and the Winding Field",
      body: "Once Slide 4 closes our curves into a B-Rep boundary, any fluid or structural solver must answer a basic question at millions of grid points: is query point $q$ inside solid metal or outside in open air? Imagine standing inside a closed room and pointing your finger at a wall marker as it walks completely around the walls counter-clockwise. Because the wall wraps all the way around you, your arm sweeps through one full turn of $+360^\\circ$, or $+2\\pi$ radians. If you stand outside the room, your arm sweeps forward and back and returns to a net turn of $0$.\n\nDividing that total signed angle by $2\\pi$ gives the **Generalized Winding Number** $w(q)$. On screen right now, blue shading marks interior points where $w(q)$ sits near `+1.0`, white marks exterior space near `0.0`, and the dashed blue contour marks the `0.5` inside-outside threshold. Because each boundary segment's angle is computed cleanly via `atan2` of the 2D cross and dot products, reversing all edge directions would simply flip the interior value to `-1.0`. Next, we see why this angle-summing trick saves real engineering workflows when exported CAD files arrive damaged.",
      callout: "Blue shading marks interior points near $w(q) = 1.0$, white marks exterior near $0.0$, and the dashed line marks the $0.5$ boundary.",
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
      body: "A real machined metal bracket is completely solid and never develops phantom holes. Yet when engineers export industrial CAD files between different software packages, **CAD file-translation artifacts** routinely creep in: a seam edge can go missing (leaving an open crack) or a stored surface normal can point backward into the part instead of outward. Those file bugs break simple occupancy tests right before simulation meshing.\n\nLook at the canvas now: the dashed red line on the right flank marks a missing boundary edge. Naive **ray-casting parity** shoots a horizontal ray rightward from query point $q$ and counts wall crossings (odd means inside, even means outside). Whenever a ray slips straight out through the open crack, it misses one wall crossing and mislabels an entire red horizontal band inside the solid as empty air! In contrast, the angle-summing Generalized Winding Number loses only the tiny angle subtended by the crack and keeps interior points safely inside. Next, you will take the controls to test rational weights, B-Rep trees, and both dirty-CAD failure modes.",
      callout: "Red horizontal leak bands expose ray-cast parity failure through a missing CAD edge; winding numbers stay coherent.",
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
      body: "Let us test the local rational control from Slides 2 and 3 directly on the live curve. Imagine you are sculpting a tight aerodynamic fillet near pin $P_2$ while keeping the far endpoints $P_0$ and $P_5$ anchored to neighboring fuselage panels. Because each cubic basis bell $N_{i,3}(u)$ vanishes outside its own local knot spans, adjusting one pin or its rational weight reshapes only its local arch.\n\nNotice also that because every normalized rational basis weight stays non-negative and sums to `1`, the curve $C(u)$ always remains a convex combination of the control pins inside the dashed convex hull. Use the rational weight control for the selected pin (or drag $P_2$ on the canvas) to pull the arch into a tight local curve while confirming that the far ends remain untouched.",
      tryPrompt:
        "Pull the spline into a tight local arch around the active control point while watching the curve stay inside the dashed convex hull and leave far endpoints anchored.",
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
        prompt: "Sculpt a tight, high-attraction rational arc toward the selected control point without leaving the convex hull",
        hint: "Increase the NURBS Weight slider for the active pin until the arch hugs the corner tightly while endpoints $P_0$ and $P_5$ stay fixed.",
        check: (sim, params) =>
          Math.max(Number(params.selectedWeight ?? 2.2), sim.weights[sim.selectedIdx] ?? 2.2) >= 3.8,
        progressText: (sim, params) => {
          const w = Math.max(Number(params.selectedWeight ?? 2.2), sim.weights[sim.selectedIdx] ?? 2.2);
          return `Active P${sim.selectedIdx}: weight w = ${w.toFixed(1)} (${w >= 3.8 ? "tight rational arch reached" : "curve still loosely attracted"})`;
        },
        insight:
          "Higher rational weights attract the spline locally toward $P_i$ without ever escaping the convex hull."
      },
      whyExplanation:
        "You just demonstrated rational local control on a cubic NURBS arch. Raising the weight $w_i$ on a single pin increases that pin's share in the denominator-normalized blend, pulling the arch sharply into that corner. Distant endpoints $P_0$ and $P_5$ never budge because $N_{2,3}(u)$ has compact local support, and non-negative normalized weights mathematically trap $C(u)$ inside the dashed convex hull.",
      takeaway:
        "Rational weights pull a NURBS curve locally toward a control point while keeping it strictly bounded inside the convex hull.",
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
          body: "Step 1 showed how a single NURBS curve bends locally under rational weights. To represent a complete 3D machined solid, however, a CAD kernel must combine many curved surfaces and track exactly which faces meet along every seam. Look at the bottom strip just revealed on screen: the 7-tier B-Rep hierarchy (`Solid -> Shell -> Face -> Loop -> Coedge -> Edge -> Vertex`) separates exact curve equations from face-to-edge connectivity.\n\nThis exact split creates a major design choice for generative CAD AI models. Should a neural network output a step-by-step recipe of 2D sketch-and-extrude commands, or should it generate the structured face-edge-vertex B-Rep tree directly? Next, you will toggle between both paradigms on the live tree strip and inspect how each handles curved surfaces.",
          callout: "Inspect the 7-tier topology strip below the curve, then switch between the two generative CAD formats in Step 2.",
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
      body: "Now compare the two leading ways modern AI models generate editable CAD solids. **DeepCAD** treats CAD like a short programming sequence of 2D sketches and straight extrusions (`SketchLine`, `SketchArc`, `Extrude`), which is compact for blocky prismatic brackets yet struggles on doubly curved wings and organic blends. **BrepGen** instead uses a diffusion model to generate the explicit `Face -> Edge -> Vertex` B-Rep tree directly, keeping curved NURBS patches and watertight Coedge seams intact.\n\nLook at the bottom topology panel on screen right now and also sweep the curve parameter $u$ if you want to watch the cubic basis bells shift in the Inspector. Toggle the comparison pill inside the B-Rep tree strip to switch between both representations and inspect their tradeoff.",
      tryPrompt:
        "Switch between the BrepGen tree view and the DeepCAD sequence view in the bottom topology strip to compare how each encodes solid geometry.",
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
        prompt: "Compare both BrepGen and DeepCAD representations inside the B-Rep topology strip below the curve",
        hint: "Click the interactive pill button on the upper-right of the B-Rep Topology Tree panel at the bottom of the canvas.",
        check: (sim) => sim.toggledRepView,
        progressText: (sim, params) =>
          `Tree view: ${sim.toggledRepView ? `${sim.repView === "deepcad" ? "DeepCAD" : "BrepGen"} compared` : "awaiting representation toggle"} · u = ${Number(params.uEval ?? 0.32).toFixed(2)}`,
        insight:
          "B-Rep kernels preserve exact watertight adjacency by pairing NURBS surfaces with explicit topological Coedges."
      },
      whyExplanation:
        "You just contrasted command-history CAD generation against direct B-Rep tree diffusion. Command tokens like DeepCAD shine on prismatic holes and extrusions but cannot easily describe free-form aerodynamic skins, whereas storing oriented Coedge adjacency in an explicit B-Rep tree ensures adjacent trimmed NURBS faces meet watertight along every shared seam.",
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
          body: "Step 2 assumed an ideal watertight B-Rep solid where every Coedge meets its twin cleanly. In industrial engineering pipelines, however, exporting CAD across file formats often drops a seam edge, creating a **CAD file-translation defect** like the dashed red gap now visible on the right flank of our loop.\n\nWhy does one tiny crack break traditional inside-outside testing? Naive **ray-casting parity** shoots a single horizontal ray rightward from query point $q$ and counts wall crossings (odd means inside, even means outside). If that ray slips out through the missing edge, it loses one crossing and paints a wide red false-outside leak band across the solid interior. By contrast, the **Generalized Winding Number** $w(q)$ sums signed angles from all surrounding edges smoothly, forming a **harmonic** field with no sudden interior jumps. Next, switch to winding queries and see the leak disappear.",
          callout: "Notice how one missing edge creates a wide red parity leak band under ray-casting, even though most of the boundary is intact.",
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
      body: "Look at the dashed horizontal ray shooting right from the orange query handle $q$: it escapes straight through the missing red edge on the right flank. Missing that single wall crossing flips the odd-even ray count from inside to false-outside, painting a broad red failure band across solid metal. This is a brittle algorithmic artifact, not a real hole in the physical part.\n\nThe **Generalized Winding Number** $w(q)$ avoids this trap because it integrates signed subtended angles across every remaining boundary segment. Since a narrow crack spans only a tiny angle $\\varepsilon$ as seen from the interior, $w(q)$ drops slightly by $\\varepsilon / (2\\pi)$ while staying well above the `0.5` inside cutoff. Change the occupancy query method to heal the red interior leak while leaving the CAD gap open, and drag probe $q$ across from the crack to verify.",
      tryPrompt:
        "Heal the red false-outside interior leak while the CAD seam gap stays open, then drag probe q opposite the gap to verify smooth interior occupancy.",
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
        prompt: "Eliminate the red ray-cast leak across the open CAD crack using a crack-tolerant occupancy field",
        hint: "Switch the Occupancy Query Field control from Naive Ray / Normal to Winding w(q) while keeping the gap open.",
        check: (_sim, params) => String(params.fieldMode) === "winding",
        progressText: (_sim, params) =>
          String(params.fieldMode) === "winding"
            ? "Occupancy field: harmonic winding w(q) active (interior leak healed)"
            : "Occupancy field: naive ray parity (leaking through open gap)",
        insight:
          "Because GWN is harmonic away from the boundary, small seam cracks cause only local perturbation instead of global parity failure."
      },
      whyExplanation:
        "You just healed a classic dirty-CAD meshing failure without even patching the missing edge. Ray-casting depends on global odd-even parity, so a single escaped ray flips an entire horizontal swath from inside to outside. Summing signed angles in the Generalized Winding Number creates a smooth harmonic field where a crack of angular span $\\varepsilon$ shifts $w(q)$ by only $\\varepsilon / (2\\pi)$, keeping interior points cleanly above `0.5`.",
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
          body: "Step 3 showed how winding numbers survive an open seam crack. Now we seal the right-flank gap completely so the loop is watertight again, yet inject a second common CAD export bug: one top boundary segment now carries an inverted normal vector $n \\to -n$, drawn as the red arrow pointing inward instead of outward.\n\nWhy does one backward normal break **closest-normal SDF** testing? That test finds the single nearest point $p^*$ on the boundary and checks the sign of the dot product $(q - p^*) \\cdot n$ (positive outside, negative inside). Every query point whose nearest boundary segment happens to be that corrupted top edge lies inside its **Voronoi cell**, painted as the orange wedge below the red segment, and immediately flips sign to false-outside! Notice the B-Rep tree below reminding us that corrupted normal flags live on face metadata while edge endpoints stay consistent.",
          callout: "Even on a watertight loop, one inverted normal vector corrupts its entire orange Voronoi wedge under closest-normal testing.",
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
      body: "Even though the boundary loop is now completely watertight, the single red top segment carries a corrupted inward-pointing normal ($n \\to -n$). Because naive closest-normal occupancy looks only at the nearest wall point $p^*$ and evaluates $(q - p^*) \\cdot n$, every interior point closer to that red edge than to any other wall falls inside its **Voronoi cell** (the orange wedge) and gets mislabeled as outside.\n\nNow compare that brittle local test against the Generalized Winding Number readout in the HUD and Inspector. Because $w(q)$ sums signed angles directly from the oriented edge endpoints $(p_0, p_1)$ around the full loop, it never reads stored face-normal metadata and remains completely immune to the flipped arrow. Drag probe $q$ into the orange wedge to observe the disagreement live, then answer the Concept Check. In upcoming labs, we will see how trustworthy geometry fields feed directly into differentiable surrogates and physics solvers.",
      tryPrompt:
        "Drag probe q into the orange region under the inverted top normal to compare Closest-Normal against Winding w(q), then answer the Concept Check.",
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
          "A watertight B-Rep solid has a single face whose exported normal metadata is inverted ($n \\to -n$). Why does Closest-Normal occupancy fail across an orange wedge while Generalized Winding Number stays right?",
        options: [
          "Every query point in that segment's Voronoi cell projects onto the flipped normal and reverses $(q - p^*) \\cdot n$, whereas GWN sums signed angles from oriented edge endpoints alone.",
          "Flipping a stored normal deletes the segment from the boundary loop so horizontal rays leak out.",
          "Generalized Winding Numbers discard the nearest edge completely and average only distant face normals.",
          "Inverting one normal sets all rational NURBS weights $w_i$ to zero along the upper arch."
        ],
        correctIndex: 0,
        hint: "Follow the dashed leader line from probe q to its nearest wall segment and ask what information each occupancy method actually reads.",
        explanation:
          "Closest-normal queries rely solely on the nearest boundary segment's stored normal vector, so one inverted normal flips the sign test across its entire Voronoi cell. Generalized Winding Numbers compute signed angles strictly from oriented edge endpoints $(p_0, p_1)$, ignoring corrupted normal metadata."
      },
      whyExplanation:
        "You just uncovered the Voronoi half-plane failure mode of local closest-normal queries. Any point whose nearest boundary neighbor carries a flipped normal $n \\to -n$ reverses the sign of $(q - p^*) \\cdot n$, creating an entire orange wedge of false-outside errors inside a watertight solid. Because Generalized Winding Numbers integrate signed angles from oriented edge endpoints across the full boundary, corrupted normal flags cannot fool them.",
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
        "An engineer raises the rational weight $w_2$ on interior control pin $P_2$ from $1.0$ up to $5.0$ while keeping all pins fixed. What happens to the NURBS curve $C(u)$?",
      options: [
        "It overshoots past $P_2$ and exits the dashed control polygon to preserve $C^2$ curvature.",
        "It pulls tightly toward $P_2$ inside its local knot spans while remaining strictly inside the control polygon's convex hull.",
        "It shifts every point along the entire curve uniformly upward, moving endpoints $P_0$ and $P_5$ as well.",
        "It flattens into a straight line segment because rational division cancels the cubic basis bells."
      ],
      correctIndex: 1,
      hint: "Check the sign and sum of the normalized rational basis weights $R_i(u) = w_i N_{i,3}(u) / \\sum_j w_j N_{j,3}(u)$.",
      explanation:
        "Every normalized rational weight $R_i(u)$ stays non-negative and sums to `1`, making $C(u)$ a convex combination of the control pins. Raising $w_2$ attracts the curve locally toward $P_2$ without moving distant endpoints outside its knot support or ever leaving the convex hull.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 2, selectedWeight: 4.5, uEval: 0.48 },
      visibleLayers: ["nurbs"],
      hudIndices: [3]
    },
    {
      id: "lab21-q2-brep-coedge",
      title: "Purpose of Coedges in B-Rep Topology",
      question:
        "In a 7-tier OpenCASCADE B-Rep hierarchy (`Solid -> Shell -> Face -> Loop -> Coedge -> Edge -> Vertex`), why do kernels store two directed Coedges for each seam Edge shared by two faces?",
      options: [
        "To compress curved NURBS patches into flat triangles before rendering.",
        "To let each face store an independent disconnected copy of the seam curve without referencing a shared Edge.",
        "To bind adjacent trimmed face loops walking the shared seam in opposite orientations so the solid remains watertight.",
        "To compute horizontal ray-cast parity without intersecting any vertical boundary segments."
      ],
      correctIndex: 2,
      hint: "When two neighboring faces bound the same solid with outward normals, compare the directions in which their boundary loops traverse their shared seam.",
      explanation:
        "Adjacent faces on a watertight manifold share one geometric Edge but traverse it in opposite directions around their respective boundary Loops. Twin directed Coedges explicitly link those opposite traversals so CAD kernels and meshers maintain exact watertight adjacency.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "tree"],
      hudIndices: [0]
    },
    {
      id: "lab21-q3-gwn-crack",
      title: "How Much a Small Gap Shifts Winding Number",
      question:
        "Inside a closed CCW boundary loop, a point $q$ has winding number $w(q) = 1.00$. If CAD export drops a small seam edge that subtends $0.2$ radians (about $11^\\circ$) as seen from $q$, what happens to $w(q)$?",
      options: [
        "It drops immediately to $0.00$ across every point aligned horizontally with the missing edge.",
        "It diverges toward $+\\infty$ because the boundary integral is no longer closed.",
        "It flips sign to $-1.00$ across the entire interior because loop orientation reverses.",
        "It dips smoothly by $0.2 / (2\\pi) \\approx 0.032$ to about $0.97$, staying well above the $0.5$ inside cutoff."
      ],
      correctIndex: 3,
      hint: "Each oriented edge contributes its signed subtended angle $\\Delta\\theta_j$ divided by a full turn of $2\\pi \\approx 6.28$ radians.",
      explanation:
        "Because $w(q) = \\frac{1}{2\\pi}\\sum_j \\Delta\\theta_j$, omitting an edge spanning $0.2$ radians subtracts only $0.2 / (2\\pi) \\approx 0.032$, leaving $w(q) \\approx 0.97$. Unlike brittle ray-cast parity, harmonic winding numbers degrade smoothly across small CAD cracks.",
      presetPatch: { fieldMode: "winding", openGap: true, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "field", "query"],
      hudIndices: [0, 1]
    },
    {
      id: "lab21-q4-raycast-failure",
      title: "Why Ray-Cast Parity Breaks on Leaky CAD",
      question:
        "A CAD bracket loses one right-flank seam edge during file translation. Why does naive horizontal ray-casting paint a wide red false-outside band across the solid interior?",
      options: [
        "Every interior point whose rightward ray slips out the missing edge misses one wall crossing, flipping odd (inside) parity to even (outside).",
        "Deleting one edge automatically flips the outward normal vectors on the remaining closed edges.",
        "Ray-casting evaluates $(q - p^*) \\cdot n$ only at the single closest control pin $P_2$.",
        "An open boundary causes the rational NURBS denominator to become negative inside that horizontal band."
      ],
      correctIndex: 0,
      hint: "Trace a horizontal ray from an interior point straight through the dashed red opening and count how many walls it crosses.",
      explanation:
        "Odd-even ray parity relies on a strictly closed Jordan curve. Whenever a ray escapes through an open crack, its crossing count drops by `1`, turning an odd inside count into an even outside count across the entire horizontal shadow of the gap.",
      presetPatch: { fieldMode: "raycast", openGap: true, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "field", "query"],
      hudIndices: [0, 1]
    },
    {
      id: "lab21-q5-deepcad-vs-brepgen",
      title: "DeepCAD Sequences vs BrepGen Trees",
      question:
        "Why is BrepGen better suited than a DeepCAD sketch-and-extrude token model for generating curved aerospace fairings with complex trimmed blends?",
      options: [
        "Because DeepCAD cannot represent flat planar faces or cylindrical bolt holes.",
        "Because BrepGen diffuses structured NURBS faces, trimmed edges, and shared vertices directly rather than restricting parts to fixed 2D sketch-and-extrude commands.",
        "Because BrepGen discards face-edge topology completely and outputs only unordered point clouds.",
        "Because DeepCAD requires exact winding numbers at every token step while BrepGen uses ray-casting."
      ],
      correctIndex: 1,
      hint: "Compare the expressive range of a fixed prismatic command grammar against diffusing general trimmed NURBS faces and edges.",
      explanation:
        "Command grammars like DeepCAD excel on prismatic mechanical parts built from 2D sketches and extrusions, but struggle to express doubly curved blends and free-form skins. Diffusing explicit NURBS B-Rep trees represents curved trimmed surfaces and watertight seam adjacency natively.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 3, selectedWeight: 1.5, uEval: 0.48 },
      visibleLayers: ["nurbs", "tree"],
      hudIndices: [0]
    }
  ],
  diveDeeper: [
    {
      id: "dd-21-intro-1",
      slideId: "intro-1-problem",
      title: "Why Exact Parametric CAD Precedes Tessellation & Meshing",
      category: "systems",
      formula: "C : [0,1] \\to \\mathbb{R}^d, \\qquad \\kappa(u) = \\frac{\\|C'(u) \\times C''(u)\\|}{\\|C'(u)\\|^3}",
      markdown:
        "In industrial CAD kernels such as OpenCASCADE [@occt], geometry is authored as exact piecewise-smooth parametric curves and surfaces rather than flat triangle meshes. Analytical derivatives $C'(u)$ and $C''(u)$ give exact tangents, surface normals, and curvature $\\kappa(u)$ for CNC toolpath generation and boundary-layer mesh inflation. Tessellating prematurely introduces chordal discretization error and breaks exact Boolean intersection tolerances.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-2",
      slideId: "intro-2-nurbs",
      title: "Homogeneous Coordinates, Rational Weights & Exact Conics",
      category: "theory",
      formula: "C(u) = \\sum_{i=0}^n R_{i,p}(u)\\,P_i, \\qquad R_{i,p}(u) = \\frac{N_{i,p}(u)\\,w_i}{\\sum_{j=0}^n N_{j,p}(u)\\,w_j}",
      markdown:
        "Non-Uniform Rational B-Splines (NURBS) lift each 2D or 3D control point $P_i$ with positive weight $w_i$ into homogeneous coordinates $(w_i P_i, w_i) \\in \\mathbb{R}^{d+1}$, evaluate an ordinary polynomial B-spline there, and project back by dividing by $\\sum_j N_{j,p}(u) w_j$ [@occt]. Because perspective projection maps parabolas to circles and ellipses, rational weights represent exact circular arcs (e.g., $w_1 = \\cos(\\theta/2)$ for an arc of sweep $\\theta$) while keeping $R_{i,p}(u) \\ge 0$ and $\\sum_i R_{i,p}(u) = 1$, guaranteeing the strong convex hull property.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-3",
      slideId: "intro-3-basis-knots",
      title: "Cox-de Boor Recursion, Knot Vectors & Local Support",
      category: "theory",
      formula: "N_{i,p}(u) = \\frac{u - t_i}{t_{i+p} - t_i} N_{i,p-1}(u) + \\frac{t_{i+p+1} - u}{t_{i+p+1} - t_{i+1}} N_{i+1,p-1}(u)",
      markdown:
        "The Cox-de Boor recursion constructs degree-$p$ B-spline basis functions from piecewise-constant indicator functions $N_{i,0}(u)$ over a non-decreasing knot vector $t_0 \\le t_1 \\le \\dots \\le t_{n+p+1}$ [@occt]. Each basis bell $N_{i,p}(u)$ is strictly supported on $[t_i, t_{i+p+1})$, meaning moving control point $P_i$ alters at most $p+1$ knot spans. Repeating an interior knot $m$ times lowers continuity from $C^{p-1}$ to $C^{p-m}$, allowing designers to insert sharp creases or clamped endpoints cleanly.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-4",
      slideId: "intro-4-brep",
      title: "OpenCASCADE 7-Tier B-Rep Data Structure & Trimming",
      category: "systems",
      formula: "\\text{Solid} \\supset \\text{Shell} \\supset \\text{Face} \\supset \\text{Loop} \\supset \\text{Coedge} \\to \\text{Edge} \\supset \\text{Vertex}",
      markdown:
        "In OpenCASCADE (`TopoDS_*`) [@occt], every topological face pairs an unbounded analytic or NURBS surface (`Geom_BSplineSurface`) with one outer and zero or more inner trimming loops (`TopoDS_Wire`) represented both in 3D and in 2D parameter space $(u, v)$. Twin half-edge Coedges link neighboring faces with opposite orientation flags along a shared geometric Edge, storing vertex and edge tolerances so small numerical gaps do not break watertight Boolean operations.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-5",
      slideId: "intro-5-winding",
      title: "Green's Theorem, Signed Solid Angles & Harmonicity",
      category: "theory",
      formula: "w(q) = \\frac{1}{2\\pi} \\oint_{\\partial\\Omega} d\\theta(q) = \\frac{1}{2\\pi} \\sum_j \\operatorname{atan2}\\!\\big((p_{j,0}-q)\\times(p_{j,1}-q),\\;(p_{j,0}-q)\\cdot(p_{j,1}-q)\\big)",
      markdown:
        "In 2D, the winding number integrates the signed angle $d\\theta$ subtended by the oriented boundary $\\partial\\Omega$; in 3D, it sums signed solid angles $\\Omega_f(q) / (4\\pi)$ subtended by oriented triangles [@jacobson2013]. Because the signed angle kernel is the normal derivative of the fundamental solution to Laplace's equation, $w(q)$ is strictly harmonic ($\\Delta w = 0$) everywhere off $\\partial\\Omega$, jumping by $+1$ across any consistently oriented counter-clockwise wall.",
      citations: ["jacobson2013"]
    },
    {
      id: "dd-21-intro-6",
      slideId: "intro-6-dirty-cad",
      title: "Dirty CAD Artifacts & Robust Occupancy Prior to Meshing",
      category: "systems",
      formula: "\\Delta w_{\\text{gap}}(q) = -\\frac{\\Delta\\theta_{\\text{gap}}(q)}{2\\pi}, \\qquad |\\Delta w_{\\text{gap}}| \\ll 0.5",
      markdown:
        "STEP and IGES translations between CAD systems routinely introduce micro-cracks, T-junctions, overlapping faces, and inverted normal flags. Ray-casting parity suffers discontinuous global failure whenever a ray passes through a missing seam or grazes a shared edge. By contrast, Generalized Winding Numbers [@jacobson2013] convert boundary cracks into smooth harmonic boundary conditions whose error decays proportionally to the subtended gap angle, enabling leak-proof voxelization and tetrahedral meshing.",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-21-step-1",
      slideId: "nurbs-weights",
      title: "Sensitivity of Rational NURBS Curves to Weight Perturbations",
      category: "theory",
      formula: "\\frac{\\partial C(u)}{\\partial w_i} = \\frac{N_{i,p}(u)}{\\sum_{j=0}^n N_{j,p}(u)\\,w_j}\\big(P_i - C(u)\\big)",
      markdown:
        "Differentiating the rational NURBS formula with respect to a single positive weight $w_i$ yields a clean geometric rule: the derivative vector points strictly along the line from the current curve point $C(u)$ toward control pin $P_i$ [@occt]. Because the scalar prefactor is non-negative and vanishes outside the compact support of $N_{i,p}(u)$, raising $w_i$ pulls $C(u)$ monotonically closer to $P_i$ along straight rays, making rational weights ideal design variables for differentiable CAD shape optimization.",
      citations: ["occt"]
    },
    {
      id: "dd-21-bridge-2",
      slideId: "bridge-nurbs-to-brep",
      title: "Separating Parametric Geometry From Topological Adjacency",
      category: "architecture",
      formula: "\\mathcal{B} = \\big(\\{\\mathcal{S}_f\\}_{f \\in F},\\; \\{\\mathcal{C}_e\\}_{e \\in E},\\; \\mathcal{G}_{\\text{topo}}(F, E, V)\\big)",
      markdown:
        "A B-Rep model pairs continuous geometric primitives (NURBS surfaces $\\mathcal{S}_f$ and edge curves $\\mathcal{C}_e$) with a discrete incidence graph $\\mathcal{G}_{\\text{topo}}$ [@occt]. This hybrid continuous-discrete structure is why generative CAD is harder than image or mesh generation: small continuous coordinate errors can leave adjacent trimmed faces slightly misaligned unless the model respects explicit topological Coedge constraints [@xu2024brepgen].",
      citations: ["occt", "xu2024brepgen"]
    },
    {
      id: "dd-21-step-2",
      slideId: "brep-hierarchy",
      title: "DeepCAD Command Sequences vs BrepGen Structured Diffusion",
      category: "architecture",
      formula: "p_\\theta(\\mathcal{B}) = p_\\theta(F)\\,p_\\theta(E \\mid F)\\,p_\\theta(V \\mid E, F)",
      markdown:
        "DeepCAD [@wu2021deepcad] encodes 2D sketch loops and extrude operations as fixed-length autoregressive token sequences, achieving high validity on prismatic parts but failing on free-form surfaces or multi-face fillets outside its grammar. BrepGen [@xu2024brepgen] instead factorizes generation along the B-Rep tree, diffusing face latents, trimmed edge curves, and shared vertices hierarchically so complex curved surfaces stitch into watertight OpenCASCADE solids.",
      citations: ["wu2021deepcad", "xu2024brepgen", "occt"]
    },
    {
      id: "dd-21-bridge-3",
      slideId: "bridge-brep-to-gwn",
      title: "Why Ray-Cast Parity Is Discontinuous Across Boundary Cracks",
      category: "systems",
      formula: "\\operatorname{parity}(q, \\hat{r}) = \\left(\\sum_j \\mathbf{1}[\\text{ray}(q, \\hat{r}) \\cap e_j \\neq \\emptyset]\\right) \\bmod 2",
      markdown:
        "Ray-casting evaluates a modulo-2 intersection count along a single chosen ray direction $\\hat{r}$. While exact on closed polygons in infinite precision, any open gap creates an infinite shadow wedge where crossing counts drop by one, flipping interior points to false exterior. Averaging ray parity over all directions on the unit circle $S^1$ mathematically recovers the Generalized Winding Number [@jacobson2013], turning a fragile single-ray test into a continuous harmonic integral.",
      citations: ["jacobson2013"]
    },
    {
      id: "dd-21-step-3",
      slideId: "dirty-cad-gwn",
      title: "Fast Multipole Winding Numbers in O(log N) Time",
      category: "systems",
      formula: "w(q) \\approx \\frac{1}{4\\pi}\\left(\\frac{\\tilde{n}_c \\cdot (p_c - q)}{\\|p_c - q\\|^3} + \\text{quadrupole terms}\\right)",
      markdown:
        "Directly summing signed angles over all $N$ faces or edges costs $O(N)$ per query point, which becomes prohibitive when voxelizing million-triangle industrial assemblies. Fast Winding Numbers [@barill2018] organize boundary elements into a bounding-volume hierarchy and approximate distant clusters using dipole and quadrupole Taylor expansions (Barnes-Hut multipole approximation). This cuts query cost to $O(\\log N)$ while retaining the exact crack tolerance of [@jacobson2013].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-21-bridge-4",
      slideId: "bridge-gap-to-normal",
      title: "Voronoi Partitioning & Local Sensitivity of Closest-Normal SDF",
      category: "theory",
      formula: "\\mathcal{V}(e_k) = \\left\\{q \\in \\mathbb{R}^2 : \\operatorname{dist}(q, e_k) \\le \\operatorname{dist}(q, e_j)\\; \\forall j\\right\\}",
      markdown:
        "Closest-point signed distance queries partition space into Voronoi cells $\\mathcal{V}(e_k)$, assigning every query point inside $\\mathcal{V}(e_k)$ to a single nearest boundary segment $e_k$ and testing $\\operatorname{sign}((q - p^*) \\cdot n_k)$. Consequently, flipping one face normal $n_k \\to -n_k$ during CAD export flips the occupancy classification across the entire open wedge $\\mathcal{V}(e_k)$, even when the surrounding boundary loop is completely watertight [@jacobson2013].",
      citations: ["jacobson2013", "occt"]
    },
    {
      id: "dd-21-step-4",
      slideId: "raycast-anatomy",
      title: "Consistent Edge Orientation vs Stored Vertex/Face Normal Flags",
      category: "systems",
      formula: "\\Delta\\theta_j(q) = \\operatorname{atan2}\\!\\big((p_{j,0}-q)\\times(p_{j,1}-q),\\;(p_{j,0}-q)\\cdot(p_{j,1}-q)\\big)",
      markdown:
        "Notice the crucial distinction between **stored normal attributes** and **topological edge orientation** [@occt; @jacobson2013]. Many CAD exporters corrupt shading normals or auxiliary face-normal flags while leaving vertex ordering along Coedge loops consistent. Because Generalized Winding Numbers compute signed angles purely from ordered edge endpoints $(p_{j,0}, p_{j,1})$, they bypass corrupted normal metadata entirely and feed clean inside-outside labels to downstream fast multipole meshers [@barill2018].",
      citations: ["occt", "jacobson2013", "barill2018"]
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
        const nxScr = (ty / len) * 20;
        const nyScr = -(tx / len) * 20;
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
