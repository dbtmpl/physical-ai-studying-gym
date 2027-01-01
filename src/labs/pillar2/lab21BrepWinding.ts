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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: B-Rep & Winding",
      body: "Run your hand along a milled airplane wing spar, and every curved corner feels completely smooth. In this lab, you will explore how engineering software represents exact smooth curves, stitches them into watertight 3D solids, and decides whether any point lies inside or outside a part even when exported CAD files arrive cracked. You will test why fragile ray casting fails on gaps while winding numbers stay rock-solid.",
      callout: "Rational Cox-de Boor splines, B-Rep topology trees, and leak-proof generalized winding fields on dirty CAD.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-problem",
      kicker: "Computational Geometry",
      title: "Why Machined Parts Need Exact Curves Before Meshing",
      body: "Why not store every part as a bag of flat triangles from the start? Flat triangles introduce **discretization artifacts**: smooth corners break into polygonal stairs, cutting two parts apart leaves microscopic seam cracks, and fluid or structural meshers inherit broken walls. Instead, engineers store an exact smooth curve first and generate meshes downstream.\n\nLook at the canvas right now. Six control pins ($P_0$ through $P_5$) sit along a dashed frame, guiding the dark smooth arch $C(u)$ as parameter $u$ runs from `0` at the left end to `1` at the right end. The purple diamond marks one sample point $C(u)$ along the curve. Next, we see how numeric weights let this curve trace exact circular arcs without ever escaping its dashed frame.",
      callout: "Exact parametric boundaries come first; triangle meshes and finite-element grids are generated downstream from them.",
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
      body: "Slide 1 showed six control pins ($P_0$ through $P_5$) guiding our smooth arch. How does the curve blend those pins together? Think of each pin as a magnet with an adjustable pull strength $w_i > 0$ (its **weight**) and a smooth influence curve $N_{i,p}(u) \\ge 0$ of polynomial degree $p$.\n\nIf you only take a plain polynomial average of pins, you hit a classic geometric snag: ordinary polynomials can never trace an exact circle, ellipse, or cylindrical bolt hole, so round shafts wobble slightly. To fix that, engineers divide the weighted sum of pins by the sum of all active weights. Packed into compact notation, this **Non-Uniform Rational B-Spline (NURBS)** reads:\n\n$C(u) = \\frac{\\sum_{i=0}^n N_{i,p}(u)\\,w_i\\,P_i}{\\sum_{j=0}^n N_{j,p}(u)\\,w_j}$\n\nDo a quick gut check on the fraction $R_{i,p}(u) = N_{i,p}(u)w_i / \\sum_j N_{j,p}(u)w_j$. Every share $R_{i,p}(u)$ is non-negative and all shares sum to `1`, so $C(u)$ is always a weighted center of mass of the pins. That traps the curve strictly inside the dashed **convex hull** (the tightest polygon wrapping the pins). Notice on screen how raising $w_2$ pulled the arch tightly toward $P_2$ without leaving the dashed frame; next, we see why the far ends barely moved.",
      callout: "Raising weight $w_2$ pulls $C(u)$ tightly toward $P_2$ while rational normalization keeps exact conic arcs inside the convex hull.",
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
      body: "Slide 2 showed that raising weight $w_2$ bent the middle arch toward pin $P_2$ while far endpoints $P_0$ and $P_5$ stayed put. Why didn't moving one middle pin warp the entire shape? In a single global polynomial (like a high-degree Bézier curve), every pin tugs on the whole curve at once, so editing one fillet shifts the opposite wing tip.\n\nTo keep edits local, we slice the parameter line $u$ at a non-decreasing list of breakpoints $t_0 \\le t_1 \\le \\dots \\le t_{n+p+1}$ called **knots**. Each pin gets a smooth bell curve $N_{i,p}(u)$ that is nonzero only across a few neighboring knot spans and drops cleanly to `0` everywhere else. For a cubic curve ($p = 3$), each bell spans at most $p + 1 = 4$ knot intervals $[t_i, t_{i+4})$, while all active bells at any $u$ still sum to `1` (**partition of unity**).\n\nLook at the canvas now. The purple diamond $C(u)$ has stepped onto the right flank, matching the dashed vertical marker on the Cox-de Boor basis bell plot. Because of this **local support**, tweaking one corner never disturbs distant geometry. Next, we stitch many smooth curves into a closed solid.",
      callout: "Each cubic basis bell $N_{i,3}(u)$ is supported on at most four local knot spans and sums to 1 across active bells.",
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
      body: "Slides 1 through 3 shaped a single smooth curve. A real machined part, however, is a closed solid bounded by dozens of curved patches meeting along sharp or rounded seams. If you store each face's boundary separately, tiny floating-point rounding drift during Boolean cuts can peel two neighboring walls apart and leave a hidden slit.\n\nTo keep solids watertight, CAD kernels separate smooth NURBS equations from discrete neighbor links using the 7-tier tree shown in the bottom panel: `Solid -> Shell -> Face -> Loop -> Coedge -> Edge -> Vertex`. Engineers call this two-part architecture a **Boundary Representation (B-Rep)**.\n\nEach **Face** pairs a smooth surface with closed trimming **Loops**, such as a plate's outer contour and inner bolt holes. Wherever two faces share one seam **Edge**, the kernel creates two oppositely directed half-edges called **Coedges** pointing to the exact same curve. That twin link guarantees both faces always stay glued together. Next, we ask how a physics solver tests whether any point lies inside or outside that closed loop.",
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
      body: "Imagine standing inside a closed room while watching a friend walk counter-clockwise all the way around the walls. Your pointing arm sweeps one full turn of $+2\\pi$ radians. Now step outside the room and watch the same walk: your arm swings left and right, then returns to where it started, sweeping a net angle of `0`.\n\nWe can turn that everyday observation into an exact inside-outside detector for any query point $q \\in \\mathbb{R}^2$. Sum the signed angle $\\Delta\\theta_j(q)$ swept by every oriented boundary edge $(p_{j,0}, p_{j,1})$ as seen from $q$, then divide by one full turn $2\\pi$. This continuous score is the **Generalized Winding Number**:\n\n$w(q) = \\frac{1}{2\\pi} \\sum_j \\Delta\\theta_j(q)$, where $\\Delta\\theta_j = \\operatorname{atan2}\\!\\big((p_{j,0} - q)\\times(p_{j,1} - q),\\; (p_{j,0} - q)\\cdot(p_{j,1} - q)\\big) \\in (-\\pi, \\pi)$.\n\nGut-check the two limits: inside a counter-clockwise loop, the angles add to $+2\\pi$, giving $w(q) = +1.0$; outside, they cancel to `0.0`. Reversing the loop direction flips the interior cleanly to $-1.0$. On screen, blue marks interior space near `1.0`, white marks exterior near `0.0`, and the dashed blue curve traces the `0.5` cutoff. Next, we see why this angle sum rescues real pipelines when exported CAD arrives damaged.",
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
      body: "A machined steel bracket is physically solid and never springs phantom holes. Yet translating CAD files between software packages routinely injects **CAD file-translation artifacts**, such as a dropped seam edge or a flipped face-normal flag. Look at the canvas right now: the dashed red opening on the right flank marks one missing boundary edge.\n\nWhy does one small crack break naive inside-outside tests? Standard **ray-casting parity** shoots a single horizontal ray rightward from query point $q$ and counts wall crossings modulo `2` (odd means inside, even means outside). Any ray slipping out through that crack loses one crossing, painting a wide red false-outside leak band straight across solid metal.\n\nCompare that with the Generalized Winding Number $w(q)$ from Slide 5. If the missing edge spans a small angle $\\varepsilon$ radians from $q$, the angle sum drops smoothly by only $\\Delta w = -\\varepsilon / (2\\pi)$. For a `10°` crack, $w(q)$ barely dips from `1.0` to `0.97`, staying safely above the `0.5` cutoff. Next, you will put rational weights, B-Rep trees, and both dirty-CAD defects to the test yourself.",
      callout: "Red horizontal leak bands expose ray-cast parity failure through a missing CAD edge; winding numbers degrade smoothly.",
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
      body: "Slides 2 and 3 introduced rational weights $w_i$ and local cubic basis bells $N_{i,3}(u)$. On screen right now, the cubic NURBS arch starts gently curved beneath control pin $P_2$ at baseline weight $w_2 = 2.2$, enclosed by the dashed control polygon connecting $P_0$ through $P_5$.\n\nA student inspecting this arch makes two predictions. First, pulling the curve sharply toward $P_2$ will eventually make $C(u)$ overshoot outside its dashed control polygon. Second, the far endpoints $P_0$ and $P_5$ will have to shift to keep the arch smooth.\n\nTest both claims on the live curve by sculpting a tightly attracted local arch around the active control pin while watching the dashed boundary and the far endpoints.",
      tryPrompt:
        "Test the overshoot and global-drift claim by sculpting a tightly attracted local arch around the active control pin and checking the dashed hull and endpoints.",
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
        prompt: "Sculpt a tightly attracted local rational arch around the active control pin to test whether $C(u)$ leaves the convex hull or moves distant ends",
        hint: "In $C(u) = \\sum_i R_{i,3}(u)\\,P_i$, which scalar property of the active pin amplifies its share of the normalized sum without moving $P_2$ itself?",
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
        "You just refuted both parts of the student's claim. Raising weight $w_2$ increases pin $P_2$'s share of the rational average, pulling $C(u)$ straight toward $P_2$ along the ray $(P_2 - C(u))$ as $\\partial C(u)/\\partial w_2 = (N_{2,3}(u)/\\sum_j N_{j,3}(u)w_j)(P_2 - C(u))$.\n\nBecause every normalized weight $R_{i,3}(u)$ stays non-negative and all shares sum to `1`, $C(u)$ remains trapped inside the dashed convex hull no matter how large $w_2$ grows. Meanwhile, compact support of $N_{2,3}(u)$ keeps $P_0$ and $P_5$ completely untouched. The engineering tradeoff is sample bunching: very large weights pack parameter points densely near $P_2$, so downstream meshers must resample by arc length.",
      takeaway:
        "Positive rational weights pull a NURBS curve locally toward a control pin inside the convex hull, trading sharper local curvature for denser parameter clustering.",
      formalization: {
        label: "Rational Cox-de Boor NURBS",
        formula:
          "C(u) = \\frac{\\sum_{i=0}^n N_{i,p}(u)\\,w_i\\,P_i}{\\sum_{j=0}^n N_{j,p}(u)\\,w_j}",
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
          body: "Step 1 showed how a single NURBS curve bends locally under rational weights. Real machined parts combine many trimmed curved faces along shared seams, so CAD kernels pair smooth surface equations with the 7-tier incidence tree just revealed at the bottom of the canvas: `Solid -> Shell -> Face -> Loop -> Coedge -> Edge -> Vertex`.\n\nThis split between smooth surfaces and discrete connections creates a key design choice for generative CAD AI. Should a model predict a sequential script of 2D sketch-and-extrude commands, or generate the explicit `Face -> Edge -> Vertex` topology graph directly? Next, you will compare both paradigms side by side on the live topology strip.",
          callout: "The 7-tier topology strip below the curve separates continuous NURBS geometry from discrete face-edge connectivity.",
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
      body: "On screen right now, the bottom topology strip displays the **BrepGen** tree representation (`Face -> Edge -> Vertex`) beneath our smooth NURBS arch.\n\nA colleague argues that because every valid CAD part compiles down to an OpenCASCADE solid anyway, an autoregressive **DeepCAD** sketch-and-extrude token sequence and a direct **BrepGen** topology tree must express the exact same class of curved shapes with no real tradeoff.\n\nCompare both generative CAD representations directly on the topology strip below the arch (and optionally sweep curve parameter $u$ along the spline) to see what each format captures and what it leaves out.",
      tryPrompt:
        "Inspect both generative CAD representations in the bottom topology strip to test whether command histories and explicit B-Rep trees encode curved seams identically.",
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
        prompt: "Compare both BrepGen and DeepCAD encodings in the topology strip to identify their structural expressivity tradeoff",
        hint: "Which encoding in the bottom topology panel relies on a fixed 2D sketch-and-extrude grammar versus explicit curved face-edge incidence, and how can you view its counterpart?",
        check: (sim) => sim.toggledRepView,
        progressText: (sim, params) =>
          `Tree view: ${sim.toggledRepView ? `${sim.repView === "deepcad" ? "DeepCAD" : "BrepGen"} compared` : "awaiting representation comparison"} · u = ${Number(params.uEval ?? 0.32).toFixed(2)}`,
        insight:
          "B-Rep kernels preserve exact watertight adjacency by pairing NURBS surfaces with explicit topological Coedges."
      },
      whyExplanation:
        "Your side-by-side check refutes the equivalence claim. **DeepCAD** writes parts as a fixed 2D sketch-and-extrude recipe (`SketchLine`, `SketchArc`, `Extrude`). That token list stays compact and easy to edit for flat-sided brackets, yet it cannot express doubly curved airplane skins or multi-face blends outside that narrow grammar.\n\n**BrepGen** instead diffuses the explicit `Face -> Edge -> Vertex` tree directly, letting free-form NURBS patches meet along shared oriented Coedges. The engineering tradeoff is seam-stitching fragility: small geometric errors between neighboring generated patches can leave open slits unless carefully aligned during post-processing.",
      takeaway:
        "DeepCAD command histories stay compact on prismatic parts, whereas direct B-Rep tree diffusion handles free-form curved NURBS surfaces at higher seam-stitching complexity.",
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
          body: "Step 2 examined clean watertight solids where every Coedge meets its twin cleanly. In industrial workflows, however, exporting CAD across formats often drops a seam edge, injecting a **CAD file-translation artifact** like the dashed red gap now open on the right flank.\n\nWhy does one missing edge cause trouble before simulation meshing? Naive **ray-casting parity** fires a single horizontal ray rightward from query point $q$ and counts wall crossings modulo `2` (odd inside, even outside). Whenever a ray slips straight out through the crack, its count drops by `1` and paints a wide red false-outside leak band across solid metal. Next, you will test whether an unpatched seam crack makes reliable inside-outside classification impossible.",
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
      body: "On screen right now, the dashed horizontal ray from orange probe $q$ escapes straight through the missing red right-flank edge, painting a broad red false-outside band across the solid interior. Remember that this leak is an algorithmic artifact, not a physical hole in the bracket.\n\nSeeing that red band, a meshing engineer concludes that no occupancy test can classify the interior coherently while the seam gap stays open, so every dirty CAD file must be hand-repaired before voxelization.\n\nLeaving the CAD seam gap open, falsify that claim on the live occupancy field and drag probe $q$ opposite the crack to verify.",
      tryPrompt:
        "Keep the CAD seam gap open and falsify the claim that an unpatched crack forces false-outside interior leaks across the solid.",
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
        prompt: "Eliminate the red interior leak while leaving the right-flank CAD seam gap open",
        hint: "If single-ray parity flips globally whenever one ray escapes the crack, which occupancy field integrates signed subtended angles smoothly across all remaining boundary edges?",
        check: (_sim, params) => String(params.fieldMode) === "winding",
        progressText: (_sim, params) =>
          String(params.fieldMode) === "winding"
            ? "Occupancy field: harmonic winding w(q) active (interior leak healed)"
            : "Occupancy field: naive ray parity (leaking through open gap)",
        insight:
          "Because GWN is harmonic away from the boundary, small seam cracks cause only local perturbation instead of global parity failure."
      },
      whyExplanation:
        "You just refuted the claim that dirty CAD must be watertight before inside-outside classification. Single-ray modulo-2 parity is brittle: one escaped ray flips an entire horizontal shadow from inside to outside.\n\nThe **Generalized Winding Number** $w(q) = \\frac{1}{2\\pi}\\sum_j \\Delta\\theta_j(q)$ is strictly harmonic ($\\Delta w = 0$) away from the walls, so it behaves like a smooth physical potential. Dropping an edge spanning angle $\\varepsilon$ lowers $w(q)$ smoothly by only $\\varepsilon / (2\\pi)$, keeping interior probes cleanly above `0.5`. The practical tradeoff is compute cost: summing all $N$ edges directly takes $O(N)$ per query unless accelerated to $O(\\log N)$ with hierarchical multipole trees.",
      takeaway:
        "Generalized Winding Numbers degrade smoothly across open CAD cracks by only $\\varepsilon/(2\\pi)$, trading $O(N)$ direct angle sums (or $O(\\log N)$ multipole trees) for leak-proof occupancy.",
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
          body: "Step 3 showed that harmonic winding numbers survive an open seam crack. Now we seal the right-flank gap completely so the loop is watertight again. Instead, we inject a second common CAD export defect: one top boundary segment carries an inverted stored normal vector ($n \\to -n$), drawn as the red arrow pointing inward instead of outward.\n\nMany geometry pipelines test inside versus outside using **closest-normal SDF** queries: find the nearest wall point $p^*$ to query $q$ and check the sign of $(q - p^*) \\cdot n$ (positive outside, negative inside). All points whose closest boundary segment is edge $e_k$ form that edge's **Voronoi cell** $\\mathcal{V}(e_k)$. Next, you will probe this watertight loop to compare local closest-normal queries against global winding numbers.",
          callout: "The loop is now completely watertight, yet one red top segment carries an inverted stored normal arrow $n \\to -n$.",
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
      body: "Right now, the B-Rep loop is completely watertight with zero missing edges. Yet one top boundary segment carries a corrupted inward-pointing normal flag ($n \\to -n$), and an orange failure wedge appears beneath it in the interior.\n\nA colleague claims that once a CAD loop is watertight, a single corrupted face-normal flag either causes no interior errors at all, or breaks closest-normal and winding-number queries identically.\n\nDrag probe $q$ both inside and outside the orange wedge to compare the live HUD readouts against each other, then diagnose the exact cause in the Concept Check.",
      tryPrompt:
        "Probe inside and outside the orange wedge with handle q to test how a single inverted normal affects Closest-Normal versus Winding w(q), then answer the Concept Check.",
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
          "On a watertight B-Rep loop, one exported face carries an inverted normal attribute ($n \\to -n$) while its Coedge vertex ordering stays counter-clockwise. A teammate predicts that Closest-Normal SDF will fail only at points touching that face and that Winding Number $w(q)$ will also flip sign across the same region. What is the flaw in their prediction?",
        options: [
          "Closest-Normal fails across the entire interior Voronoi cell $\\mathcal{V}(e_k)$ where that face is nearest by reversing $(q - p^*) \\cdot n$, whereas $w(q)$ reads only oriented edge endpoints $(p_0, p_1)$ and stays invariant.",
          "Closest-Normal fails only within one knot span of $P_2$, while $w(q)$ flips globally from $+1$ to $-1$ across the whole solid.",
          "Both methods remain 100% immune because watertightness automatically cancels any single inverted normal attribute.",
          "Closest-Normal stays accurate inside the Voronoi cell, whereas $w(q)$ fails because `atan2` multiplies by the stored face normal."
        ],
        correctIndex: 0,
        hint: "Which set of interior points selects the corrupted segment as nearest point $p^*$, and does the winding-number formula $w(q)$ ever read the stored normal $n$?",
        explanation:
          "Every point inside the corrupted edge's Voronoi cell $\\mathcal{V}(e_k)$ projects onto $p^* \\in e_k$, flipping the sign of $(q - p^*) \\cdot (-n)$ across an entire interior wedge. In contrast, $w(q)$ computes signed angles strictly from the ordered edge endpoints $(p_0, p_1)$ around the Coedge loop, bypassing corrupted normal metadata completely."
      },
      whyExplanation:
        "You just uncovered the Voronoi half-plane trap of local closest-normal queries. Every interior point whose nearest wall is the corrupted top segment lies inside its Voronoi cell $\\mathcal{V}(e_k)$. There, flipping $n \\to -n$ reverses $\\operatorname{sign}((q - p^*) \\cdot n)$, carving a broad orange false-outside wedge deep inside a watertight solid.\n\nBecause Generalized Winding Numbers sum signed angles strictly from ordered Coedge endpoints $(p_0, p_1)$, corrupted normal metadata cannot fool them. Note the honest boundary case: if the actual vertex order of a face were reversed rather than just its normal attribute, $w(q)$ would shift locally by twice that face's subtended angle.",
      takeaway:
        "Inverted stored face normals flip closest-normal SDF signs across an entire Voronoi wedge, whereas winding numbers depend strictly on oriented edge endpoints.",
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
      title: "Convex Hull & Local Support Scaling in NURBS",
      question:
        "An engineer holds all six cubic NURBS control pins $P_0 \\dots P_5$ fixed and raises the positive weight $w_2$ on interior pin $P_2$ from $1.0$ to $50.0$. A teammate predicts $C(u)$ will bulge outside the dashed control polygon and shift the far endpoint $P_5$ to preserve $C^2$ smoothness. What is the flaw in their prediction?",
      options: [
        "Raising $w_2$ moves $P_5$ slightly, yet keeps $C(u)$ inside the polygon because cubic splines have global support.",
        "Normalized weights $R_{i,3}(u) = w_i N_{i,3}(u) / \\sum_j w_j N_{j,3}(u)$ stay non-negative and sum to $1$, trapping $C(u)$ strictly inside the convex hull while compact support $[t_2, t_6)$ leaves $P_5$ completely unmoved.",
        "Raising $w_2$ past $10.0$ makes the denominator negative, pushing $C(u)$ outside the polygon only on the left side.",
        "Dividing by $\\sum_j w_j N_{j,3}(u)$ cancels $w_2$ completely so the curve does not move at all."
      ],
      correctIndex: 1,
      hint: "For any $w_2 > 0$, what are the sign and sum of $R_{i,3}(u)$, and where does the cubic basis bell $N_{2,3}(u)$ vanish identically?",
      explanation:
        "As $w_2 \\to \\infty$, $R_{2,3}(u) \\to 1$ wherever $N_{2,3}(u) > 0$, pulling $C(u)$ arbitrarily close to $P_2$ without ever escaping the convex hull because $R_{i,3}(u) \\ge 0$ and $\\sum_i R_{i,3}(u) = 1$. Outside the four local knot spans $[t_2, t_6)$, $N_{2,3}(u) = 0$, so endpoint $P_5$ never shifts.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 2, selectedWeight: 4.5, uEval: 0.48 },
      visibleLayers: ["nurbs"],
      hudIndices: [3]
    },
    {
      id: "lab21-q2-brep-coedge",
      title: "Manifold Adjacency & Twin Coedges",
      question:
        "Two curved NURBS faces on a closed watertight solid meet along a shared seam Edge $e$. Suppose an exporter accidentally stores both faces' Coedges traversing $e$ in the exact same direction instead of opposite directions. What geometric defect does that violate?",
      options: [
        "It violates the convex-hull bound of the NURBS curves bounding those faces.",
        "It forces both faces to be flat planar triangles rather than trimmed parametric surfaces.",
        "It breaks consistent manifold orientation across the shared seam, implying one of the two neighboring faces is oriented inside-out relative to the solid.",
        "It reduces the degree of the shared edge curve from cubic ($p = 3$) to linear ($p = 1$)."
      ],
      correctIndex: 2,
      hint: "If two neighboring faces on a closed shell both have outward normals, in what relative directions must their boundary loops walk their shared seam edge?",
      explanation:
        "On an orientable watertight manifold (the Möbius rule), adjacent faces with consistent outward normals always traverse their shared seam Edge in opposite directions. Identically directed twin Coedges signal a non-manifold or inverted-face orientation bug that corrupts Boolean operations and flux integration.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "tree"],
      hudIndices: [0]
    },
    {
      id: "lab21-q3-gwn-crack",
      title: "Quantitative Gap Perturbation on Winding Number",
      question:
        "Inside a closed counter-clockwise loop ($w(q) = 1.00$), CAD export drops a seam edge that subtends angle $\\varepsilon = 0.2\\pi$ radians ($36^\\circ$) as seen from interior point $q$, while a horizontal ray from $q$ passes straight through the gap. What do Generalized Winding Number $w(q)$ and naive ray-cast parity each report at $q$?",
      options: [
        "Winding number drops to $0.00$ while ray-cast parity stays at inside (`1` crossing).",
        "Winding number drops to $0.50$ right on the boundary, while ray-cast parity stays invariant.",
        "Both methods report $0.80$ inside because $36^\\circ$ is less than a right angle.",
        "Winding number dips smoothly by $\\varepsilon/(2\\pi) = 0.10$ to $w(q) = 0.90$ (still cleanly inside), whereas ray-cast parity loses one crossing and flips to false-outside."
      ],
      correctIndex: 3,
      hint: "How much of a full $2\\pi$-radian turn does $\\varepsilon = 0.2\\pi$ represent in $w(q) = \\frac{1}{2\\pi}\\sum_j \\Delta\\theta_j$, and how does losing one intersection change an odd crossing count?",
      explanation:
        "Omitting an edge spanning $\\varepsilon = 0.2\\pi$ radians subtracts exactly $0.2\\pi / (2\\pi) = 0.10$ from $w(q) = 1.00$, leaving $w(q) = 0.90 \\gg 0.5$ (correctly inside). Meanwhile, the escaped horizontal ray loses `1` crossing, flipping odd parity to even parity and misclassifying $q$ as outside.",
      presetPatch: { fieldMode: "winding", openGap: true, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "field", "query"],
      hudIndices: [0, 1]
    },
    {
      id: "lab21-q4-raycast-failure",
      title: "Scaling Query Cost vs Crack Robustness",
      question:
        "An aerospace engineer wants to classify $10^6$ interior voxel points against a dirty `500,000`-face industrial B-Rep assembly containing small STEP translation cracks. Why do production pipelines use Fast Winding Numbers with hierarchical multipole trees rather than either naive single-ray casting or direct $O(N)$ winding sums?",
      options: [
        "Naive ray-casting leaks globally through STEP cracks and direct winding sums cost $O(M \\cdot N) \\approx 5 \\times 10^{11}$ edge evaluations, whereas hierarchical multipole clustering cuts query cost to $O(M \\log N)$ while keeping smooth crack tolerance.",
        "Direct winding sums cannot handle cracks smaller than $10^\\circ$, whereas multipole trees close every crack algebraically.",
        "Multipole trees convert every NURBS face into a DeepCAD extrude command so ray-casting needs zero intersections.",
        "Naive ray-casting costs $O(N^2)$ per query point, whereas direct winding sums already run in $O(1)$."
      ],
      correctIndex: 0,
      hint: "Compare both failure modes across the three options: which one fails accuracy on dirty cracks, and which one fails compute scaling when $N = 500{,}000$ faces?",
      explanation:
        "Single-ray parity is fast with a BVH but fails catastrophically across open STEP seams. Summing all $N$ exact solid angles per query is leak-proof but scales as $O(N)$ per point; Barnes-Hut dipole/quadrupole multipole approximations group distant faces so each query runs in $O(\\log N)$ while retaining harmonic crack robustness.",
      presetPatch: { fieldMode: "raycast", openGap: true, flipNormal: false, selectedCtrl: 2, selectedWeight: 2.2, uEval: 0.48 },
      visibleLayers: ["nurbs", "field", "query"],
      hudIndices: [0, 1]
    },
    {
      id: "lab21-q5-deepcad-vs-brepgen",
      title: "DeepCAD Command Grammars vs BrepGen B-Rep Diffusion",
      question:
        "A team builds a generative CAD model for doubly curved aerospace turbine fairings with trimmed NURBS blends. Why does a DeepCAD sketch-and-extrude token model struggle on this target compared to a BrepGen structured tree model?",
      options: [
        "Because DeepCAD cannot represent watertight prismatic holes or linear extrusions.",
        "Because DeepCAD's fixed 2D sketch-and-extrude token grammar cannot natively express free-form doubly curved trimmed faces, whereas BrepGen diffuses explicit NURBS faces, edges, and shared vertices along the B-Rep hierarchy.",
        "Because BrepGen drops all topological adjacency and outputs unordered triangle soups.",
        "Because DeepCAD uses closest-normal queries during training while BrepGen uses ray-cast parity."
      ],
      correctIndex: 1,
      hint: "Which geometric operations exist inside a 2D sketch-and-extrude command vocabulary versus diffusing explicit trimmed NURBS faces and shared seam curves?",
      explanation:
        "DeepCAD excels on prismatic parts expressible as 2D sketch loops extruded along straight axes, but its token grammar cannot represent doubly curved free-form NURBS blends. BrepGen factorizes generation directly over the B-Rep hierarchy (`Face -> Edge -> Vertex`), handling arbitrary curved trimmed surfaces natively.",
      presetPatch: { fieldMode: "winding", openGap: false, flipNormal: false, selectedCtrl: 3, selectedWeight: 1.5, uEval: 0.48 },
      visibleLayers: ["nurbs", "tree"],
      hudIndices: [0]
    }
  ],
  diveDeeper: [
    {
      id: "dd-21-intro-1",
      slideIds: ["intro-0-overview", "intro-1-problem"],
      title: "Differential Geometry of Parametric CAD vs Tessellation Drift",
      category: "systems",
      formula: "C : [0,1] \\to \\mathbb{R}^d, \\qquad \\kappa(u) = \\frac{\\|C'(u) \\times C''(u)\\|}{\\|C'(u)\\|^3}, \\qquad e_{\\text{chord}} \\approx \\frac{\\kappa\\,h^2}{8}",
      markdown:
        "Industrial CAD kernels such as OpenCASCADE [@occt] store analytical parametric curves and surfaces so tangents $C'(u)$, normals, and curvature $\\kappa(u)$ remain exact to machine precision for CNC toolpaths and anisotropic boundary-layer meshing. Tessellating a curved arc of curvature $\\kappa$ with chord length $h$ incurs quadratic sagitta error $e_{\\text{chord}} \\approx \\kappa h^2 / 8$ and creates $C^0$ facet kinks where curvature spikes to Dirac deltas. Worse, intersecting two independently tessellated meshes produces sliver triangles and non-manifold cracks that destabilize downstream Navier-Stokes and elasticity solvers.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-2",
      slideId: "intro-2-nurbs",
      title: "Projective Homogeneous Lifting, Conic Exactness & Negative-Weight Pathologies",
      category: "theory",
      formula: "C(u) = \\sum_{i=0}^n R_{i,p}(u)\\,P_i, \\qquad R_{i,p}(u) = \\frac{N_{i,p}(u)\\,w_i}{\\sum_{j=0}^n N_{j,p}(u)\\,w_j}",
      markdown:
        "NURBS lift each control point $(P_i, w_i)$ into homogeneous space $P_i^w = (w_i P_i, w_i) \\in \\mathbb{R}^{d+1}$, evaluate an ordinary polynomial B-spline $C^w(u) = \\sum_i N_{i,p}(u) P_i^w$, and apply perspective division by the scalar coordinate $W(u) = \\sum_j N_{j,p}(u) w_j$ [@occt]. Because central projection maps quadratic parabolas in $\\mathbb{R}^3$ to exact circles and ellipses in $\\mathbb{R}^2$, setting $w_1 = \\cos(\\theta/2)$ traces an exact circular arc of sweep $\\theta$. Requiring $w_i > 0$ guarantees $W(u) > 0$ and $R_{i,p}(u) \\ge 0$ (strong convex hull); allowing even one negative weight lets $W(u)$ pass through zero, sending $C(u)$ to infinity and breaking boundedness.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-3",
      slideId: "intro-3-basis-knots",
      title: "Cox-de Boor Recursion, Knot Multiplicity & Continuity Control",
      category: "theory",
      formula: "N_{i,p}(u) = \\frac{u - t_i}{t_{i+p} - t_i} N_{i,p-1}(u) + \\frac{t_{i+p+1} - u}{t_{i+p+1} - t_{i+1}} N_{i+1,p-1}(u)",
      markdown:
        "Starting from piecewise-constant indicators $N_{i,0}(u) = \\mathbf{1}_{[t_i, t_{i+1})}(u)$ over a non-decreasing knot vector $t_0 \\le \\dots \\le t_{n+p+1}$, the Cox-de Boor recursion builds $p$-degree basis bells supported strictly on $[t_i, t_{i+p+1})$ (at most $p + 1$ nonzero basis functions at any $u$) [@occt]. At an interior knot of multiplicity $m \\le p$, smoothness drops cleanly from $C^{p-1}$ to $C^{p-m}$: clamping the endpoints with multiplicity $p + 1$ interpolates $P_0$ and $P_n$, while repeating an interior knot $p$ times inserts an exact $C^0$ corner without splitting the curve. Algorithmically, knot insertion (Boehm's algorithm) refines local control resolution in $O(p^2)$ time without altering the curve's shape.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-4",
      slideId: "intro-4-brep",
      title: "OpenCASCADE 7-Tier B-Rep Topology, UV Trimming & Tolerance Envelopes",
      category: "systems",
      formula: "\\text{Solid} \\supset \\text{Shell} \\supset \\text{Face} \\supset \\text{Loop} \\supset \\text{Coedge} \\to \\text{Edge} \\supset \\text{Vertex}",
      markdown:
        "In OpenCASCADE (`TopoDS_*`) [@occt], each `Face` pairs an unbounded parametric surface $S(u, v)$ with one outer and zero or more inner trimming wires (`Loop`) represented simultaneously as 3D space curves and 2D parameter-space `pcurves`. Because exact surface-surface intersection curves between two bicubic NURBS patches can have algebraic degree up to `324`, kernels approximate intersection edges with fitted B-splines and store explicit numerical tolerances $\\tau_e \\le \\tau_v$ on every edge and vertex. Twin oppositely oriented Coedges enforce manifold adjacency across faces; whenever STEP translation loosens $\\tau_e$ or drops a `pcurve`, microscopic seam gaps open during downstream meshing.",
      citations: ["occt"]
    },
    {
      id: "dd-21-intro-5",
      slideId: "intro-5-winding",
      title: "Double-Layer Potential, Harmonicity & Multi-Sheet Winding Edge Cases",
      category: "theory",
      formula: "w(q) = \\frac{1}{2\\pi} \\oint_{\\partial\\Omega} \\frac{(x - q) \\cdot \\hat{n}(x)}{\\|x - q\\|^2}\\,ds(x) = \\frac{1}{2\\pi}\\sum_j \\Delta\\theta_j(q)",
      markdown:
        "In potential theory, the Generalized Winding Number is the boundary integral of the normal derivative of the 2D Laplace Green's function (a double-layer potential with unit dipole density); in 3D, it sums signed solid angles $\\Omega_f(q)/(4\\pi)$ subtended by oriented triangles [@jacobson2013]. Consequently, $w(q)$ is strictly harmonic ($\\Delta w = 0$) everywhere off $\\partial\\Omega$, satisfies the maximum principle on interior components, and jumps by $+1$ across any consistently counter-clockwise wall. Subtlety: on self-intersecting or overlapping CAD shells, $w(q)$ takes integer values $2, 3, \\dots$ in overlapped regions, so thresholding at $w(q) > 0.5$ yields a robust non-zero winding union while `w(q) mod 2` recovers even-odd parity.",
      citations: ["jacobson2013"]
    },
    {
      id: "dd-21-intro-6",
      slideId: "intro-6-dirty-cad",
      title: "Harmonic Error Decay Across STEP Cracks vs Global Ray Parity Failure",
      category: "systems",
      formula: "\\Delta w_{\\text{gap}}(q) = -\\frac{\\Delta\\theta_{\\text{gap}}(q)}{2\\pi} = O\\!\\left(\\frac{L_{\\text{gap}}}{2\\pi\\,d(q, \\text{gap})}\\right)",
      markdown:
        "Industrial STEP and IGES exports routinely introduce micro-cracks, T-junctions, overlapping trimmed faces, and flipped normal attributes. Single-ray parity is discontinuous across every crack of length $L_{\\text{gap}}$, corrupting an infinite shadow cylinder of interior points regardless of how far $q$ sits from the defect. Because the Generalized Winding Number [@jacobson2013] equals the exact directional average of signed ray crossings over the unit circle $S^1$, a missing edge of length $L_{\\text{gap}}$ at distance $d$ perturbs $w(q)$ by only $O(L_{\\text{gap}} / (2\\pi d))$, enabling leak-proof tetrahedral meshing and voxelization without manual CAD healing [@barill2018].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-21-step-1",
      slideId: "nurbs-weights",
      title: "Exact Weight Derivatives & Parameterization Clustering in NURBS",
      category: "theory",
      formula: "\\frac{\\partial C(u)}{\\partial w_i} = \\frac{N_{i,p}(u)}{\\sum_{j=0}^n N_{j,p}(u)\\,w_j}\\big(P_i - C(u)\\big)",
      markdown:
        "Applying the quotient rule to $C(u) = (\\sum_j N_{j,p} w_j P_j)/(\\sum_j N_{j,p} w_j)$ yields a remarkably clean directional sensitivity: $\\partial C(u)/\\partial w_i$ points strictly along the vector $P_i - C(u)$ with non-negative prefactor $N_{i,p}(u)/W(u)$ [@occt]. Because $N_{i,p}(u)$ vanishes outside $[t_i, t_{i+p+1})$, varying $w_i$ pulls $C(u)$ monotonically toward $P_i$ with zero effect on distant spans. Systems caveat: pushing $w_i \\gg 1$ shrinks $\\|C'(u)\\|$ near $P_i$ and steepens curvature sharply, degrading uniform-$u$ quadrature unless downstream CAD-to-CFD pipelines reparameterize by arc length.",
      citations: ["occt"]
    },
    {
      id: "dd-21-bridge-2",
      slideId: "bridge-nurbs-to-brep",
      title: "Hybrid Continuous-Discrete Structure of Generative B-Rep Models",
      category: "architecture",
      formula: "\\mathcal{B} = \\big(\\{\\mathcal{S}_f\\}_{f \\in F},\\; \\{\\mathcal{C}_e\\}_{e \\in E},\\; \\mathcal{G}_{\\text{topo}}(F, E, V)\\big)",
      markdown:
        "A B-Rep couples continuous geometric primitives (NURBS surfaces $\\mathcal{S}_f$ and edge curves $\\mathcal{C}_e$) with a discrete incidence graph $\\mathcal{G}_{\\text{topo}}(F, E, V)$ [@occt]. This hybrid structure creates a sharp validity cliff for neural CAD generators: even sub-millimeter coordinate noise in generated trimmed edges breaks `BRepBuilderAPI_Sewing` unless topological adjacency constrains adjacent faces to share identical edge curves and vertices. Modern pipelines either enforce hard graph-constrained decoding or run post-generation sewing and winding-number verification [@xu2024brepgen].",
      citations: ["occt", "xu2024brepgen"]
    },
    {
      id: "dd-21-step-2",
      slideId: "brep-hierarchy",
      title: "DeepCAD Autoregressive Grammars vs BrepGen Hierarchical Diffusion",
      category: "architecture",
      formula: "p_\\theta(\\mathcal{B}) = p_\\theta(F)\\,p_\\theta(E \\mid F)\\,p_\\theta(V \\mid E, F)",
      markdown:
        "DeepCAD [@wu2021deepcad] tokenizes 2D sketch curves and Boolean extrude operations into a fixed-length sequence, inheriting easy parametric editability and high compile rates on prismatic parts while failing completely on lofted, swept, or doubly curved free-form surfaces outside its command grammar. BrepGen [@xu2024brepgen] instead encodes faces, edges, and vertices into a structured latent tree and diffuses geometry hierarchically from faces down to shared vertices, deduplicating coincident entities before OpenCASCADE sewing [@occt] to recover watertight curved solids.",
      citations: ["wu2021deepcad", "xu2024brepgen", "occt"]
    },
    {
      id: "dd-21-bridge-3",
      slideId: "bridge-brep-to-gwn",
      title: "Equivalence Between Generalized Winding Numbers and All-Direction Ray Averaging",
      category: "theory",
      formula: "w(q) = \\frac{1}{2\\pi}\\int_{S^1} \\left(\\sum_{x \\in \\text{ray}(q, \\hat{r}) \\cap \\partial\\Omega} \\operatorname{sign}(\\hat{r} \\cdot \\hat{n}(x))\\right) d\\hat{r}",
      markdown:
        "Single-ray parity evaluates a modulo-2 intersection count along one arbitrary direction $\\hat{r}$, creating singular grazing-edge degeneracies and infinite leak corridors behind any missing edge. Integrating the signed crossing count over all unit directions $\\hat{r} \\in S^1$ (and dividing by $2\\pi$ in 2D or $4\\pi$ in 3D) mathematically recovers the Generalized Winding Number [@jacobson2013]. That integral representation explains why a crack spanning angular measure $\\varepsilon$ corrupts only fraction $\\varepsilon/(2\\pi)$ of rays rather than flipping the entire classification.",
      citations: ["jacobson2013"]
    },
    {
      id: "dd-21-step-3",
      slideId: "dirty-cad-gwn",
      title: "Barnes-Hut Dipole & Quadrupole Multipole Acceleration in O(log N)",
      category: "systems",
      formula: "w_c(q) \\approx \\frac{1}{4\\pi}\\left(\\frac{\\tilde{n}_c \\cdot (p_c - q)}{\\|p_c - q\\|^3} + \\sum_{a,b} Q_{c,ab}\\,\\frac{\\partial^2}{\\partial x_a \\partial x_b}\\frac{1}{\\|p_c - q\\|}\\right)",
      markdown:
        "Direct evaluation of $w(q)$ over $N$ boundary elements costs $O(N)$ per query, making million-voxel classification on industrial assemblies intractable ($O(M N)$). Fast Winding Numbers [@barill2018] organize faces into a bounding-volume hierarchy and precompute each cluster's area-weighted center $p_c$, net normal dipole $\\tilde{n}_c$, and second-order quadrupole tensor $Q_c$. Whenever query distance $\\|q - p_c\\|$ exceeds $\\beta R_c$ (typically $\\beta \\approx 2$), the traversal evaluates the cluster's Taylor expansion in $O(1)$ instead of recursing, cutting query complexity to $O(\\log N)$ with controlled error while preserving the crack tolerance of [@jacobson2013].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-21-bridge-4",
      slideId: "bridge-gap-to-normal",
      title: "Voronoi Partitioning & Medial-Axis Sensitivity of Closest-Normal SDF",
      category: "theory",
      formula: "\\mathcal{V}(e_k) = \\left\\{q \\in \\mathbb{R}^2 : \\operatorname{dist}(q, e_k) \\le \\operatorname{dist}(q, e_j)\\; \\forall j\\right\\}, \\qquad s_{\\text{CN}}(q) = \\operatorname{sign}\\!\\big((q - p^*) \\cdot n_k\\big)",
      markdown:
        "Closest-point SDF signing partitions $\\mathbb{R}^2$ into Voronoi cells $\\mathcal{V}(e_k)$ separated by the medial axis of $\\partial\\Omega$, delegating the inside-outside decision at every $q \\in \\mathcal{V}(e_k)$ to a single nearest boundary segment $e_k$. Unlike a global integral, this nearest-neighbor sign test has zero redundancy: flipping one face normal $n_k \\to -n_k$ reverses $s_{\\text{CN}}(q)$ across the entire open wedge $\\mathcal{V}(e_k)$ even on a watertight loop [@jacobson2013]. Moreover, at concave corners where $p^*$ lands on a vertex shared by multiple faces, an unweighed face normal is ambiguous unless replaced by angle-weighted pseudonormals [@occt].",
      citations: ["jacobson2013", "occt"]
    },
    {
      id: "dd-21-step-4",
      slideId: "raycast-anatomy",
      title: "Topological Coedge Orientation vs Stored Shading/Face Normal Attributes",
      category: "systems",
      formula: "\\Delta\\theta_j(q) = \\operatorname{atan2}\\!\\big((p_{j,0}-q)\\times(p_{j,1}-q),\\;(p_{j,0}-q)\\cdot(p_{j,1}-q)\\big)",
      markdown:
        "Production CAD translators distinguish **stored normal attributes** (auxiliary vectors cached for shading or naive SDF tests) from **topological edge orientation** (ordered vertex sequences along Coedge loops) [@occt; @jacobson2013]. When an exporter corrupts a face's cached normal flag while leaving vertex ordering intact, closest-normal SDF breaks across $\\mathcal{V}(e_k)$ whereas $w(q)$ stays exact. Conversely, if an exporter flips the actual triangle/edge vertex order on one face, $w(q)$ dips locally by twice that face's subtended angle ($-2\\Delta\\theta_k/(2\\pi)$), still degrading smoothly unless the flipped patch spans more than $90^\\circ$ of view [@barill2018].",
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
