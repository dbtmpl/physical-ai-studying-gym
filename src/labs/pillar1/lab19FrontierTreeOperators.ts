import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  humanizeCanvasLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  buildAirfoilCadSegments,
  buildFrontierAirfoilCloud,
  computeGlobe2DDipolePotential,
  computePointToSegmentsSdf,
  evaluateCadJitterAndSobolev,
  runAbUptRouting,
  runBallTreePartition,
  runNeighborTieBreakExperiment,
  type FrontierPoint
} from "../../sim/cfdDiscretization";

export type Lab19Mode = "erwin_abupt" | "cad_jitter" | "tie_break";

export interface FrontierOperatorsSim {
  cloud: FrontierPoint[];
  qx: number; // [-0.78..0.78]
  qy: number; // [-0.45..0.45]
  rotAngleRad: number;
  wallProbeX: number; // [-0.35..0.38]
  wallProbeY: number; // [0.02..0.22]
  shuffleIndex: number;
  tieAngleRad: number;
  phase: number;
}

const BALL_COLORS = [
  PALETTE.blue,
  PALETTE.orange,
  PALETTE.green,
  PALETTE.purple,
  PALETTE.amber,
  "#0ea5e9",
  "#ec4899",
  "#14b8a6"
];

function insetSafe(safe: SafeRect, margin = 16): SafeRect {
  const x = safe.x + margin;
  const y = safe.y + margin;
  const w = Math.max(120, safe.w - margin * 2);
  const h = Math.max(120, safe.h - margin * 2);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
}

const Lab19Inspector: React.FC<LabInspectorProps<FrontierOperatorsSim>> = ({
  sim,
  params
}) => {
  const mode = String(params.mode ?? "erwin_abupt") as Lab19Mode;
  const leafSize = clamp(Number(params.leafSize ?? 8), 4, 24);
  const nAnchors = clamp(Number(params.nAnchors ?? 16), 4, 32);
  const jitterAmp = clamp(Number(params.jitterAmp ?? 0.018), 0, 0.04);
  const sobolevGamma = clamp(Number(params.sobolevGamma ?? 0.5), 0, 1.5);
  const shuffleSeed = clamp(Number(params.shuffleSeed ?? 7), 1, 25);

  if (mode === "erwin_abupt") {
    const bt = runBallTreePartition(sim.cloud, leafSize, sim.rotAngleRad);
    const ab = runAbUptRouting(sim.cloud, sim.qx, sim.qy, nAnchors);
    const Nref = 100000;
    const rows = [
      { label: "Full O(N²)", ops: Nref * Nref, color: PALETTE.red },
      { label: `Erwin (B=${leafSize})`, ops: bt.erwinOps, color: PALETTE.blue },
      { label: `AB-UPT (M=${nAnchors})`, ops: ab.abUptOps, color: PALETTE.purple },
      { label: "FLARE / GeoTrans", ops: Nref * 64, color: PALETTE.green }
    ];
    const logMax = Math.log10(rows[0].ops);

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
        "Sub-Quadratic Scaling (log₁₀ Ops @ N=100k slice)"
      ),
      React.createElement(
        "svg",
        {
          viewBox: "0 0 264 114",
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "8px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        rows.map((r, i) => {
          const y = 12 + i * 25;
          const bw = clamp((Math.log10(r.ops) / logMax) * 140, 8, 140);
          return React.createElement(
            "g",
            { key: r.label },
            React.createElement(
              "text",
              {
                x: 8,
                y: y + 10,
                fontSize: "8.8",
                fill: PALETTE.ink,
                fontFamily: "ui-monospace, monospace"
              },
              r.label
            ),
            React.createElement("rect", {
              x: 114,
              y: y + 1,
              width: bw,
              height: 13,
              rx: 4,
              fill: r.color
            })
          );
        })
      ),
      React.createElement(
        "div",
        {
          style: {
            fontSize: "10px",
            color: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          }
        },
        `Leaves=${bt.leaves.length} · Depth=${bt.maxDepth} · Cross-links=${bt.crossLinks.length} · AB-UPT p=${Math.round(ab.probePressureEstimate)} Pa`
      )
    );
  }

  if (mode === "cad_jitter") {
    const cad = evaluateCadJitterAndSobolev({
      probeX: sim.wallProbeX,
      probeY: sim.wallProbeY,
      jitterAmp,
      sobolevGamma
    });
    const maxErr = 0.7;
    const bar = (v: number) => (v <= 0 ? 0 : clamp((v / maxErr) * 145, 3, 145));

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
        "Near-Wall Jitter & Lipschitz-1 Bound"
      ),
      React.createElement(
        "svg",
        {
          viewBox: "0 0 264 118",
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "8px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        React.createElement(
          "text",
          { x: 10, y: 20, fontSize: "8.8", fill: PALETTE.red, fontFamily: "ui-monospace, monospace" },
          `GLOBE Clean (${cad.globeErrorClean.toFixed(3)})`
        ),
        React.createElement("rect", {
          x: 122,
          y: 11,
          width: bar(cad.globeErrorClean) * 0.88,
          height: 11,
          rx: 3,
          fill: "rgba(227, 73, 72, 0.55)"
        }),
        React.createElement(
          "text",
          { x: 10, y: 42, fontSize: "8.8", fill: PALETTE.red, fontFamily: "ui-monospace, monospace" },
          `GLOBE Jitter (${cad.globeErrorJittered.toFixed(3)})`
        ),
        React.createElement("rect", {
          x: 122,
          y: 33,
          width: bar(cad.globeErrorJittered) * 0.88,
          height: 11,
          rx: 3,
          fill: PALETTE.red
        }),
        React.createElement(
          "text",
          { x: 10, y: 66, fontSize: "8.8", fill: PALETTE.green, fontFamily: "ui-monospace, monospace" },
          `sdf_cad Clean (${cad.sdfErrorClean.toFixed(3)})`
        ),
        React.createElement("rect", {
          x: 122,
          y: 57,
          width: bar(cad.sdfErrorClean) * 0.88,
          height: 11,
          rx: 3,
          fill: "rgba(27, 175, 122, 0.55)"
        }),
        React.createElement(
          "text",
          { x: 10, y: 88, fontSize: "8.8", fill: PALETTE.green, fontFamily: "ui-monospace, monospace" },
          `sdf_cad Jitter (${cad.sdfErrorJittered.toFixed(3)})`
        ),
        React.createElement("rect", {
          x: 122,
          y: 79,
          width: bar(cad.sdfErrorJittered) * 0.88,
          height: 11,
          rx: 3,
          fill: PALETTE.green
        }),
        React.createElement(
          "text",
          { x: 10, y: 110, fontSize: "8.5", fill: PALETTE.ink, fontFamily: "ui-monospace, monospace" },
          `|Δsdf|=${cad.sdfDelta.toFixed(4)} ≤ ||δ||=${cad.maxVertexShift.toFixed(4)} (${cad.lipschitzBoundSatisfied ? "PASS" : "FAIL"})`
        )
      )
    );
  }

  // tie_break mode inspector
  const tie = runNeighborTieBreakExperiment(shuffleSeed, 6);
  const maxPa = 220;
  const barW = (pa: number) => (pa <= 0 ? 0 : clamp((pa / maxPa) * 140, 3, 140));

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      "Rotor37 Permutation Drift (Pa)"
    ),
    React.createElement(
      "svg",
      {
        viewBox: "0 0 264 114",
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      React.createElement(
        "text",
        { x: 10, y: 24, fontSize: "9", fill: PALETTE.red, fontFamily: "ui-monospace, monospace" },
        "first-K"
      ),
      React.createElement("rect", {
        x: 92,
        y: 14,
        width: barW(tie.rotor37FirstKPa),
        height: 13,
        rx: 4,
        fill: PALETTE.red
      }),
      React.createElement(
        "text",
        { x: 256, y: 24, textAnchor: "end", fontSize: "8.8", fill: PALETTE.ink, fontFamily: "ui-monospace, monospace" },
        `${tie.rotor37FirstKPa.toFixed(2)} Pa`
      ),
      React.createElement(
        "text",
        { x: 10, y: 52, fontSize: "9", fill: PALETTE.amber, fontFamily: "ui-monospace, monospace" },
        "unsorted heap"
      ),
      React.createElement("rect", {
        x: 92,
        y: 42,
        width: barW(tie.rotor37UnsortedHeapPa),
        height: 13,
        rx: 4,
        fill: PALETTE.amber
      }),
      React.createElement(
        "text",
        { x: 256, y: 52, textAnchor: "end", fontSize: "8.8", fill: PALETTE.ink, fontFamily: "ui-monospace, monospace" },
        `${tie.rotor37UnsortedHeapPa.toFixed(2)} Pa`
      ),
      React.createElement(
        "text",
        { x: 10, y: 80, fontSize: "9", fill: PALETTE.green, fontFamily: "ui-monospace, monospace" },
        "_vec3_gt heap"
      ),
      React.createElement("rect", {
        x: 92,
        y: 70,
        width: barW(tie.rotor37SortedHeapPa),
        height: 13,
        rx: 4,
        fill: PALETTE.green
      }),
      React.createElement(
        "text",
        { x: 256, y: 80, textAnchor: "end", fontSize: "8.8", fill: PALETTE.ink, fontFamily: "ui-monospace, monospace" },
        `${tie.rotor37SortedHeapPa.toFixed(2)} Pa`
      ),
      React.createElement(
        "text",
        { x: 10, y: 104, fontSize: "8.5", fill: PALETTE.sub, fontFamily: "ui-monospace, monospace" },
        `Isolated tie-break drift: _vec3_gt = ${tie.sortedDriftPa.toFixed(4)} Pa`
      )
    )
  );
};

export const lab19FrontierTreeOperators: LabDefinition<FrontierOperatorsSim> = {
  slug: "frontier-3d-operators-erwin-abupt",
  code: "1.9",
  pillarId: "pillar1",
  title: "150M Frontier Operators: Erwin, AB-UPT & Jitter",
  shortTitle: "Erwin, AB-UPT & CAD",
  subtitle:
    "Hierarchical Ball-Tree attention (Erwin), AB-UPT anchor routing, Lipschitz-1 sdf_cad vs singular GLOBE dipoles, Sobolev loss, and _vec3_gt tie-breaks.",
  tags: ["ML Architecture", "Physics Theory", "2026 Frontier"],
  previewKind: "balltree",
  controlsSummary:
    "Switch between Ball-Tree/AB-UPT, Near-Wall CAD Jitter, and _vec3_gt Neighbor Tie-Break; drag probes and tree rotation handles.",
  landmarkPapers: [
    "erwin2025",
    "abupt2025",
    "globe2025",
    "flare2025",
    "geotransolver2025",
    "czarnecki2017"
  ],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-scale-and-bugs",
      kicker: "Sub-Quadratic Attention",
      title: "Scaling From Lab 1.2's 2D Wing to 150M-Cell Aircraft",
      body: "Lab 1.2 showed neural operators on small 2D airfoils, yet full 3D aircraft CFD meshes exceed `150 million` points (`O(N²)` all-pairs attention is impossible), while real CAD exports and turbine meshes hide two silent geometry bugs. On screen right now is a `128`-point airfoil cloud (larger dots lie on the wing **surface**; smaller dots sit in the surrounding **volume**). **Erwin** groups nearby points into colored **Ball-Tree leaves** of size `B` and connects coarsened parent balls via dashed purple **cross-ball links**.",
      callout: "One leaf ball is highlighted around the query: local attention runs inside each ball while cross-ball links mix distant zones.",
      presetPatch: {
        mode: "erwin_abupt",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleLayers: ["ball_tree", "cross_links"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-erwin-rot",
      kicker: "Cross-Cut Mixing",
      title: "Why Alternating Ball-Tree Layers Rotate Split Axes",
      body: "If a tree cuts the wing along one fixed axis, two neighbors sitting right across that cut line stay trapped in separate balls. **Erwin** solves this by rotating split axes on alternating layers so former boundary neighbors merge cleanly next layer, achieving global communication in `O(log(N/B))` hops at `O(N B log N)` total cost (compare `FLARE` / `GeoTransolver` in the Inspector, which route through `M = 64` low-rank slices).",
      callout: "Raising Leaf Size B = 12 makes each local ball larger and reduces total tree depth while preserving cross-ball mixing.",
      presetPatch: {
        mode: "erwin_abupt",
        treeArch: "erwin",
        leafSize: 12,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleLayers: ["ball_tree", "cross_links"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-abupt",
      kicker: "Surface-Volume Decoupling",
      title: "AB-UPT Surface & Volume Anchor Routing",
      body: "In real 3D aircraft CFD, volume cells outnumber surface CAD triangles by orders of magnitude. **AB-UPT** (*Anchored Branched Universal Physics Transformer*) branches them cleanly: it encodes wing geometry onto orange **surface anchors** and surrounding flow onto purple **volume anchors** (`M ≪ N` tokens), then routes weighted **attention beams `α_m(x_q)`** (line thickness) to predict pressure `p̂` (`kPa`) at any spatial query in linear `O(N M)` time.",
      callout: "Raising anchor count M refines wakes and suction peaks while staying strictly linear in mesh size N.",
      presetPatch: {
        mode: "erwin_abupt",
        treeArch: "abupt",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleLayers: ["abupt_anchors"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-cad-sdf",
      kicker: "Near-Wall Bug #1",
      title: "CAD Vertex Jitter: 1/r Dipoles vs. 1-Lipschitz sdf_cad",
      body: "Real CAD exports carry slight vertex **jitter `δ`** (orange vertices vs dashed clean wing). Surface boundary-integral dipoles (`GLOBE`) divide by wall distance (`1/r`), exploding as `r → 0` near jittered corners. Instead, **`sdf_cad`** (*Signed Distance Function* to exact CAD segments: positive outside, negative inside, drawn as the **green circle of radius `|sdf_cad|` touching the closest wall**) is **1-Lipschitz**: nudging a corner by `1 mm` shifts distance by at most `1 mm` (`|Δsdf| ≤ ||δ||`).",
      callout: "The green circle around the probe marks exact shortest distance |sdf_cad| to the jittered CAD surface.",
      presetPatch: {
        mode: "cad_jitter",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.024,
        sobolevGamma: 0.8,
        shuffleSeed: 7
      },
      visibleLayers: ["cad_geometry"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-sobolev",
      kicker: "Slope Supervision",
      title: "Sobolev Edge-Gradient Loss Exposes Near-Wall Spikes",
      body: "Why do `1/r` dipole errors wreck wall forces even when pointwise height looks small? The bottom slice plot tracks `f(jittered) − f(clean)` horizontally across `x ∈ [-0.3, 0.3]` at probe height `y`. **Sobolev loss** penalizes both value error against clean truth `u*` AND discrete edge-slope error `∇_h u = (u_j − u_i) / d_{ij}` weighted by `γ`. Red `1/r` spikes oscillate wildly in slope, while green `sdf_cad` stays calm and flat.",
      callout: "Compare spiky red 1/r dipole error against calm flat green sdf_cad error along the horizontal slice.",
      presetPatch: {
        mode: "cad_jitter",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.024,
        sobolevGamma: 0.8,
        shuffleSeed: 7
      },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-tiebreak",
      kicker: "Near-Wall Bug #2",
      title: "Equidistant Shell Ties & Coordinate Tie-Breaking",
      body: "Structured turbine meshes like **NASA Rotor 37** (a benchmark transonic compressor rotor) place `12+` neighbors on the exact same dashed purple **tie shell** (`r = 0.14` inside gray `R = 0.28` search ball). Reordering mesh vertices makes `first-K` (red rings) and distance-only `unsorted heap` drift by `29–199 Pa` (a pure software artifact!). Using a **deterministic 3D coordinate dictionary tie-break** (named `_vec3_gt` in code) orders ties by `(x, y, z)` for a **strict total order** and `0.000 Pa` **permutation invariance**.",
      callout: "Green canonical arrows stay locked onto the exact same neighbor IDs across every shuffle, giving 0.000 Pa local and Rotor37 drift.",
      presetPatch: {
        mode: "tie_break",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleLayers: ["tie_circle", "tie_cards"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "erwin_abupt",
    treeArch: "erwin",
    leafSize: 8,
    nAnchors: 16,
    jitterAmp: 0.018,
    sobolevGamma: 0.5,
    shuffleSeed: 7
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Frontier Operator Study",
      options: [
        { value: "erwin_abupt", label: "Erwin & AB-UPT" },
        { value: "cad_jitter", label: "CAD Jitter & Sobolev" },
        { value: "tie_break", label: "Coordinate Tie-Break" }
      ]
    },
    {
      kind: "segment",
      key: "treeArch",
      label: "Tree / Anchor Overlay",
      options: [
        { value: "erwin", label: "Erwin Ball-Tree" },
        { value: "abupt", label: "AB-UPT Anchors" }
      ],
      visibleWhen: (p) => p.mode === "erwin_abupt"
    },
    {
      kind: "slider",
      key: "leafSize",
      label: "Erwin Ball Leaf Size B",
      min: 4,
      max: 24,
      step: 2,
      format: (v) => `${Math.round(v)} pts`,
      visibleWhen: (p) => p.mode === "erwin_abupt" && p.treeArch === "erwin"
    },
    {
      kind: "slider",
      key: "nAnchors",
      label: "AB-UPT Anchors (M)",
      min: 4,
      max: 32,
      step: 2,
      format: (v) => `${Math.round(v)} pts`,
      visibleWhen: (p) => p.mode === "erwin_abupt" && p.treeArch === "abupt"
    },
    {
      kind: "slider",
      key: "jitterAmp",
      label: "CAD Vertex Jitter ||δ||",
      min: 0.0,
      max: 0.04,
      step: 0.002,
      format: (v) => `${(v * 1000).toFixed(0)}e-3`,
      visibleWhen: (p) => p.mode === "cad_jitter"
    },
    {
      kind: "slider",
      key: "sobolevGamma",
      label: "Sobolev Edge Weight γ",
      min: 0.0,
      max: 1.5,
      step: 0.1,
      format: (v) => v.toFixed(1),
      visibleWhen: (p) => p.mode === "cad_jitter"
    },
    {
      kind: "slider",
      key: "shuffleSeed",
      label: "Vertex Shuffle Seed",
      min: 1,
      max: 25,
      step: 1,
      format: (v) => `#${Math.round(v)}`,
      visibleWhen: (p) => p.mode === "tie_break"
    }
  ],
  presets: [
    {
      id: "erwin-balltree-b8",
      label: "Erwin Ball-Tree (B=8)",
      description: "Hierarchical leaf balls + rotated cross-ball links in O(N·B log N).",
      params: {
        mode: "erwin_abupt",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      }
    },
    {
      id: "abupt-anchor-routing",
      label: "AB-UPT Anchor Routing",
      description: "Decoupled surface-to-anchor-to-probe attention for 150M-cell aerodynamics.",
      params: {
        mode: "erwin_abupt",
        treeArch: "abupt",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      }
    },
    {
      id: "globe-vs-sdfcad-e005",
      label: "CAD Jitter & Sobolev",
      description: "Singular 2D GLOBE dipole spikes vs Lipschitz-1 sdf_cad stability.",
      params: {
        mode: "cad_jitter",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.024,
        sobolevGamma: 0.8,
        shuffleSeed: 7
      }
    },
    {
      id: "rotor37-tiebreak-e007",
      label: "Coordinate _vec3_gt Tie-Break",
      description: "Eliminates permutation variance across equidistant stencil shells.",
      params: {
        mode: "tie_break",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 13
      }
    }
  ],
  steps: [
    {
      id: "erwin-ball-tree",
      title: "Erwin Ball-Tree & Rotated Cross-Ball Mixing",
      body:
        "Start on this airfoil point cloud where Erwin scales attention to 150M-cell meshes. Erwin packs nearby points into balanced spherical leaves of size B for fast local attention (O(N B)), then rotates split axes on alternating layers and connects coarsened parent balls via dashed purple cross-ball links for global mixing in O(log(N/B)) hops. Raise Leaf Size B ≥ 14 or drag Cross-Link θ ≥ 20° to rotate split axes and rewire cross-ball links.",
      tryPrompt:
        "Increase **Erwin Ball Leaf Size B** to ≥ 14 (or rotate **Cross-Link θ**) to see how leaf count, tree depth, and cross-ball links adapt.",
      presetPatch: {
        mode: "erwin_abupt",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleControls: ["leafSize", "treeArch"],
      visibleLayers: ["ball_tree", "cross_links"],
      focusHandles: ["rotLink", "queryProbe"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Raise **Erwin Ball Leaf Size B** to ≥ 14 or rotate **Cross-Link θ** ≥ 20° to inspect tree coarsening.",
        check: (sim, params) =>
          Number(params.leafSize ?? 8) >= 14 || Math.abs(sim.rotAngleRad - Math.PI / 6) >= 0.35,
        progressText: (sim, params) => {
          const leafSize = clamp(Number(params.leafSize ?? 8), 4, 24);
          const bt = runBallTreePartition(sim.cloud, leafSize, sim.rotAngleRad);
          return `Leaf B=${bt.leafSize} · ${bt.leaves.length} balls · Depth ${bt.maxDepth} · θ=${Math.round((sim.rotAngleRad * 180) / Math.PI)}°`;
        }
      },
      whyExplanation:
        "Balanced Ball-Tree leaves keep local attention fast, while rotated cross-ball links mix distant wing zones in logarithmic hops. Increasing leaf size B lowers tree depth while enlarging each local attention block.",
      takeaway:
        "Erwin cuts quadratic attention to O(N B log N) by combining local Ball-Tree leaves with rotated cross-ball coarsening links.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\mathcal{O}_{\\text{Full}}(N^2) \\gg \\mathcal{O}_{\\text{Erwin}}(N B \\log N), \\qquad \\text{Hops} = O(\\log(N/B))",
        note:
          "**Erwin** [@erwin2025] pairs $O(NB)$ leaf self-attention with rotated cross-ball links, alongside low-rank `FLARE` [@flare2025] and `GeoTransolver` [@geotransolver2025].",
        citations: ["erwin2025", "flare2025", "geotransolver2025"]
      }
    },
    {
      id: "abupt-anchors",
      title: "AB-UPT Surface-to-Anchor-to-Probe Routing",
      bridgePages: [
        {
          id: "bridge-erwin-to-abupt",
          kicker: "Concept Bridge",
          title: "From Hierarchical Ball-Trees to Decoupled Surface & Volume Anchors",
          body: "Step 1 scaled point-cloud attention using recursive Ball-Tree leaves. In 3D aircraft CFD, interior volume cells outnumber surface CAD triangles by orders of magnitude. **AB-UPT** decouples them: it summarizes wing CAD onto orange **surface anchors** and surrounding flow onto purple **volume anchors** (`M ≪ N` tokens), then routes weighted attention beams `α_m(x_q)` to any query probe in linear `O(N M)` time.",
          callout: "Notice how beam thickness shows which surface and volume anchors drive predicted pressure p̂ at the probe.",
          presetPatch: {
            mode: "erwin_abupt",
            treeArch: "abupt",
            leafSize: 8,
            nAnchors: 8,
            jitterAmp: 0.018,
            sobolevGamma: 0.5,
            shuffleSeed: 7
          },
          visibleLayers: ["abupt_anchors"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "In full 3D aircraft CFD, interior volume cells vastly outnumber surface triangles, making direct all-pairs attention impossible. **AB-UPT** (*Anchored Branched Universal Physics Transformer*) compresses the scene onto `M` compact **surface anchor** (orange) and **volume anchor** (purple) **tokens** (`M ≪ N`), then evaluates any spatial query in linear `O(N M)` time. Line thickness shows **attention beam weights `α_m(x_q)`**, which blend anchor features into **predicted pressure `p̂`** (`kPa`). Raise **AB-UPT Anchors (M) ≥ 20** and drag **Query Probe** to watch `α_m(x_q)` and `p̂` shift.",
      tryPrompt:
        "Increase **AB-UPT Anchors (M)** to ≥ 20 and drag the **Query Probe** to watch anchor weights redistribute.",
      presetPatch: {
        mode: "erwin_abupt",
        treeArch: "abupt",
        leafSize: 8,
        nAnchors: 8,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleControls: ["nAnchors", "treeArch"],
      visibleLayers: ["abupt_anchors"],
      focusHandles: ["queryProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Raise **AB-UPT Anchors (M)** to ≥ 20 to expand surface and volume anchor coverage around the airfoil.",
        check: (_sim, params) => Number(params.nAnchors ?? 8) >= 20,
        progressText: (sim, params) => {
          const m = clamp(Number(params.nAnchors ?? 8), 4, 32);
          const ab = runAbUptRouting(sim.cloud, sim.qx, sim.qy, m);
          return `Anchors M = ${m} (target ≥ 20) · p̂ = ${(ab.probePressureEstimate / 1000).toFixed(2)} kPa`;
        }
      },
      whyExplanation:
        "Decoupling surface CAD encoding from volume field querying through M shared anchor tokens scales linearly with mesh size N, letting AB-UPT evaluate arbitrary 3D probes without building quadratic matrices.",
      takeaway:
        "AB-UPT decouples surface geometry encoding from volume evaluation by routing through M anchor tokens in O(N M) time.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\hat{p}(\\mathbf{x}_q) = \\sum_{m=1}^{M} \\alpha_m(\\mathbf{x}_q)\\,h_m, \\qquad \\text{Cost}: \\mathcal{O}(N M) \\quad (M \\ll N)",
        note:
          "**AB-UPT** [@abupt2025] scales surface-to-anchor-to-probe attention linearly to 150M-cell aerodynamics.",
        citations: ["abupt2025"]
      }
    },
    {
      id: "cad-jitter-sobolev",
      title: "Singular GLOBE Dipoles vs Lipschitz-1 sdf_cad",
      bridgePages: [
        {
          id: "bridge-trees-to-jitter",
          kicker: "Concept Bridge",
          title: "Near-Wall Hazard: Why 1/r Dipoles Amplify CAD Vertex Jitter",
          body: "Steps 1 and 2 scaled attention to 150M points. Now inspect what happens when noisy CAD exports wiggle surface vertices by δ. Boundary-integral dipole kernels (GLOBE) divide by distance (1/r), exploding into huge red spikes right near jittered corners and ruining discrete edge gradients measured by the Sobolev loss (||u − u*||² + γ||∇_h u − ∇_h u*||²). Euclidean signed distance sdf_cad is 1-Lipschitz (|Δsdf| ≤ ||δ||): moving a corner by δ can shift distance by at most δ.",
          callout: "Notice the Sobolev Ratio HUD readout showing how sharply red 1/r dipole error exceeds calm green sdf_cad.",
          presetPatch: {
            mode: "cad_jitter",
            treeArch: "erwin",
            leafSize: 8,
            nAnchors: 16,
            jitterAmp: 0.024,
            sobolevGamma: 0.8,
            shuffleSeed: 7
          },
          visibleLayers: ["cad_geometry", "sobolev_plot"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Dirty CAD exports nudge mesh vertices by **vertex jitter `||δ||`** and tilt wall normals slightly. Because boundary-integral dipoles (`GLOBE`) evaluate `(r·n)/r²`, noisy wall normals excite a sharp **`1/r` dipole spike** as probe height approaches the wall (`y → 0`). By contrast, Euclidean **signed wall distance `|sdf_cad|`** (green circle touching the nearest wall) is `1`-Lipschitz (`|Δsdf| ≤ ||δ||`). Sweep **CAD Vertex Jitter `||δ||`** and **Sobolev Edge Weight `γ`** (slope-error penalty on edge gradients), drag **Near-Wall Probe** toward `y → 0`, then answer the check.",
      tryPrompt:
        "Sweep **CAD Vertex Jitter** and drag **Near-Wall Probe** close to a jittered vertex to compare red dipole spikes vs green `sdf_cad`, then answer the check.",
      presetPatch: {
        mode: "cad_jitter",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.024,
        sobolevGamma: 0.8,
        shuffleSeed: 7
      },
      visibleControls: ["jitterAmp", "sobolevGamma"],
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      focusHandles: ["wallProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "Why does `sdf_cad` resist near-wall CAD vertex jitter δ far better than a 2D boundary dipole kernel?",
        options: [
          "Euclidean distance to CAD segments is strictly 1-Lipschitz (|Δsdf| ≤ ||δ||), whereas dipole kernels scale as 1/r and spike near jittered vertices",
          "sdf_cad ignores all boundary geometry vertices within radius 0.1",
          "sdf_cad uses first-K radius gathering without sorting",
          "sdf_cad deletes every odd surface triangle from the CAD mesh"
        ],
        correctIndex: 0,
        hint: "Compare the red GLOBE 1/r spike against the flat green sdf_cad error curve in the bottom Sobolev plot.",
        explanation:
          "By the triangle inequality, perturbing any surface vertex by $\\delta$ can shift the nearest-point distance by at most $\\|\\delta\\|_2$ ($1$-Lipschitz), preventing singular $1/r$ gradient explosions."
      },
      whyExplanation:
        "Singular 1/r dipole kernels amplify minor CAD vertex jitter into massive pressure and edge-gradient spikes near walls, corrupting Sobolev loss. Because Euclidean signed distance is 1-Lipschitz, perturbations never exceed ||δ||, keeping near-wall gradients calm.",
      takeaway:
        "Euclidean sdf_cad is strictly 1-Lipschitz under CAD jitter, preventing 1/r dipole singularities and slashing Sobolev edge-gradient error.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "|\\text{sdf}(x; V+\\delta) - \\text{sdf}(x; V)| \\le \\|\\delta\\|_2, \\qquad \\mathcal{L}_{\\text{Sob}} = \\|u - u^*\\|_2^2 + \\gamma\\|\\nabla_h u - \\nabla_h u^*\\|_2^2",
        note:
          "Lipschitz-1 `sdf_cad` inputs paired with discrete FVM Sobolev edge-gradient loss [@czarnecki2017] eliminate singular GLOBE dipole spikes [@globe2025].",
        citations: ["globe2025", "czarnecki2017"]
      }
    },
    {
      id: "vec3-gt-tiebreak",
      title: "Deterministic Coordinate Neighbor Tie-Breaking",
      bridgePages: [
        {
          id: "bridge-jitter-to-tiebreak",
          kicker: "Concept Bridge",
          title: "Another Silent Mesh Bug: Equidistant Neighbor Ties",
          body: "Step 3 fixed near-wall CAD jitter. A second production bug hits structured turbomachinery meshes like **NASA Rotor 37** where `12+` neighbors sit at the exact same radius `r = 0.14` (dashed purple circle inside the gray `R = 0.28` search ball). When mesh vertices are reordered, `first-K` (red rings) and distance-only `unsorted heap` drift by `29–199 Pa`! A **3D coordinate dictionary tie-break** (called `_vec3_gt` in code) breaks distance ties by `(x, y, z)` to lock in `0.000 Pa` drift.",
          callout: "Cards show both local test drift and full Rotor 37 Pa drift; green _vec3_gt stays invariant on every shuffle seed.",
          presetPatch: {
            mode: "tie_break",
            treeArch: "erwin",
            leafSize: 8,
            nAnchors: 16,
            jitterAmp: 0.018,
            sobolevGamma: 0.5,
            shuffleSeed: 7
          },
          visibleLayers: ["tie_circle", "tie_cards"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Sweep **Vertex Shuffle Seed** from `#7` past `#12` to reorder the equidistant neighbor shell (or drag the **r=0.14 Tie Shell** handle to rotate the ring). Compare the drifting red `first-K` rings and amber `unsorted heap` cards (reporting both local and Rotor 37 Pa drift) against green coordinate tie-breaking (`_vec3_gt`) holding `0.000 Pa` drift across every permutation.",
      tryPrompt:
        "Sweep **Vertex Shuffle Seed** to ≥ 12 and compare red `first-K` and amber `unsorted heap` drift against `0.000 Pa` `_vec3_gt` invariance.",
      presetPatch: {
        mode: "tie_break",
        treeArch: "erwin",
        leafSize: 8,
        nAnchors: 16,
        jitterAmp: 0.018,
        sobolevGamma: 0.5,
        shuffleSeed: 7
      },
      visibleControls: ["shuffleSeed"],
      visibleLayers: ["tie_circle", "tie_cards"],
      focusHandles: ["tieShell"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Increase **Vertex Shuffle Seed** to ≥ 12 to verify `_vec3_gt` holds 0.000 Pa drift across vertex permutations.",
        check: (_sim, params) => Number(params.shuffleSeed ?? 7) >= 12,
        progressText: (_sim, params) => {
          const s = clamp(Number(params.shuffleSeed ?? 7), 1, 25);
          const tie = runNeighborTieBreakExperiment(s, 6);
          return `Seed #${s} (target ≥ 12) · first-K=${tie.firstKDriftPa.toFixed(1)} Pa · _vec3_gt=${tie.sortedDriftPa.toFixed(3)} Pa`;
        }
      },
      whyExplanation:
        "When multiple neighbors lie at identical distance from a query node, shuffling mesh vertex order causes distance-only heaps or first-K loops to grab arbitrary different subsets. Adding a lexicographic (x, y, z) tie-break enforces a strict total order, guaranteeing exact 0.000 Pa permutation invariance.",
      takeaway:
        "Lexicographic _vec3_gt coordinate tie-breaking guarantees 0.000 Pa permutation drift on equidistant turbomachinery shells.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "a \\prec b \\iff (d_a < d_b) \\;\\lor\\; \\bigl(|d_a - d_b| \\le \\varepsilon \\land (x_a, y_a, z_a) <_{\\text{lex}} (x_b, y_b, z_b)\\bigr)",
        note:
          "A strict total order over $(d, x, y, z)$ eliminates the `29–199 Pa` Rotor37 variance caused by `unsorted heap` and `first-K` stopping [@erwin2025; @abupt2025].",
        citations: ["erwin2025", "abupt2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab19-q1-erwin-scaling",
      title: "How Erwin Ball-Trees Achieve O(N B log N)",
      question:
        "How does Erwin communicate globally across 150 million mesh points without paying O(N²) quadratic attention?",
      options: [
        "By ignoring all points farther than 2 millimeters from each node",
        "By running local attention inside balanced Ball-Tree leaves of size B and mixing globally through rotated cross-ball links in O(log(N/B)) hops",
        "By projecting points onto a uniform periodic 3D FFT grid",
        "By sorting all 150M points in one single O(N³) matrix multiply"
      ],
      correctIndex: 1,
      hint: "Look at the colored leaves and dashed purple cross-ball links connecting distant wing zones.",
      explanation:
        "Erwin pairs compact local leaf attention (cost O(N B)) with hierarchical cross-ball coarsening links rotated between layers, giving every point full global receptive field in O(log(N/B)) hops.",
      presetPatch: { mode: "erwin_abupt", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 7 },
      visibleLayers: ["ball_tree", "cross_links"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q2-abupt-decoupling",
      title: "Why AB-UPT Decouples Surface and Volume Anchors",
      question:
        "Why does AB-UPT route information through separate surface (orange) and volume (purple) anchor tokens instead of attending densely between all volume cells?",
      options: [
        "Because surface CAD triangles vastly outnumber volume cells by 1,000×",
        "Because pressure cannot exist anywhere outside the solid metal wing",
        "Because 3D volume cells vastly outnumber surface faces, so summarizing through M ≪ N anchors keeps geometry conditioning and probe queries linear O(N M)",
        "Because anchor tokens eliminate all need for training data"
      ],
      correctIndex: 2,
      hint: "Compare how many cells sit inside a 3D airspace volume versus on the 2D skin of a wing.",
      explanation:
        "In industrial CFD, 3D volume nodes dwarf surface faces by orders of magnitude. Compressing surface and volume signals onto M learned anchor tokens lets arbitrary query probes attend globally in linear O(N M) time.",
      presetPatch: { mode: "erwin_abupt", treeArch: "abupt", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 7 },
      visibleLayers: ["abupt_anchors"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q3-lipschitz-meaning",
      title: "Meaning of 1-Lipschitz Stability Under Jitter",
      question:
        "If CAD vertex jitter moves a blade corner by ||δ|| = 0.02, what does the 1-Lipschitz bound |sdf(x; V+δ) − sdf(x; V)| ≤ ||δ|| guarantee?",
      options: [
        "That sdf_cad explodes proportionally to 1/δ = 50 near the wall",
        "That sdf_cad automatically repairs missing CAD triangles",
        "That Sobolev gradient error drops strictly to zero for every model",
        "That the change in signed distance sdf_cad at ANY point x can NEVER exceed 0.02"
      ],
      correctIndex: 3,
      hint: "Substitute ||δ|| = 0.02 directly into |Δsdf| ≤ ||δ||.",
      explanation:
        "1-Lipschitz continuity caps sensitivity at slope 1: moving any vertex by 0.02 changes the shortest distance to the surface by at most 0.02, avoiding the singular 1/r blowup seen in boundary dipole kernels.",
      presetPatch: { mode: "cad_jitter", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.02, sobolevGamma: 0.8, shuffleSeed: 7 },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      hudIndices: [1, 2]
    },
    {
      id: "lab19-q4-vec3-gt-order",
      title: "Guaranteeing Permutation Invariance With _vec3_gt",
      question:
        "What exact rule makes _vec3_gt immune to shuffling vertex order on an equidistant mesh shell?",
      options: [
        "Sorting by distance first, and whenever |d_a − d_b| ≤ ε, breaking ties deterministically by lexicographic (x, y, z) coordinates",
        "Picking whichever tied neighbor appears first in the input array",
        "Using a random hash seed to shuffle neighbors on every forward pass",
        "Dropping all neighbors that share the same Euclidean distance"
      ],
      correctIndex: 0,
      hint: "A strict total order depends purely on physical geometry (d, x, y, z), never on array index.",
      explanation:
        "Array index changes whenever a mesh file is reordered or partitioned across GPUs. Breaking distance ties using physical coordinates (x, y, z) defines a unique geometry-only order, locking pressure drift to 0.000 Pa.",
      presetPatch: { mode: "tie_break", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 13 },
      visibleLayers: ["tie_circle", "tie_cards"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q5-sobolev-gamma",
      title: "What Sobolev Edge Weight γ Penalizes",
      question:
        "In L_Sob = ‖u − u*‖₂² + γ ‖∇_h u − ∇_h u*‖₂², what extra defect does increasing γ > 0 catch near jittered walls?",
      options: [
        "It speeds up Python host launch dispatch by 3.5×",
        "It penalizes mismatched discrete edge gradients (slopes between neighbor nodes), exposing spiky near-wall oscillations hidden by pointwise error",
        "It replaces the Ball-Tree depth with a fixed constant of 2",
        "It deletes all negative pressure coefficients on the lower wing"
      ],
      correctIndex: 1,
      hint: "Compare pointwise error (u − u*) against spatial difference error (∇_h u − ∇_h u*).",
      explanation:
        "Spiky near-wall dipole noise can produce modest pointwise value error while corrupting pressure gradients, wall shear, and integrated forces badly. Sobolev edge-gradient weight γ forces surrogates to match slopes between adjacent nodes as well.",
      presetPatch: { mode: "cad_jitter", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.024, sobolevGamma: 1.2, shuffleSeed: 7 },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      hudIndices: [0, 1, 3]
    }
  ],
  diveDeeper: [
    {
      id: "erwin-abupt-scaling",
      title: "Sub-Quadratic Scaling: Erwin vs AB-UPT & FLARE",
      category: "architecture",
      formula:
        "\\mathcal{O}_{\\text{Full}}(N^2) \\gg \\mathcal{O}_{\\text{Erwin}}(N B \\log N) \\approx \\mathcal{O}_{\\text{AB-UPT}}(N M)",
      markdown:
        "`Erwin` partitions point clouds into balanced Ball-Tree leaves of size $B$, fusing local leaf self-attention with rotated cross-ball links for global receptive field [@erwin2025]. `AB-UPT` routes surface and volume physics through $M$ anchor tokens [@abupt2025], while `FLARE` and `GeoTransolver` achieve similar linear scaling via low-rank routing and multi-scale geometry slices [@flare2025; @geotransolver2025].",
      citations: ["erwin2025", "abupt2025", "flare2025", "geotransolver2025"]
    },
    {
      id: "lipschitz-sdf-sobolev",
      title: "Lipschitz-1 sdf_cad & Discrete FVM Sobolev Loss",
      category: "theory",
      formula:
        "|\\text{sdf}(x; V+\\delta) - \\text{sdf}(x; V)| \\le \\|\\delta\\|_2, \\qquad \\mathcal{L}_{\\text{Sob}} = \\|u - u^*\\|_2^2 + \\gamma\\|\\nabla_h u - \\nabla_h u^*\\|_2^2",
      markdown:
        "Pointwise $L^2$ supervision ignores high-frequency near-wall derivatives induced by singular Green's-function dipoles [@globe2025]. Augmenting training with discrete FVM edge-gradient differences $\\nabla_h u = (u_j - u_i)/d_{ij}$ (Sobolev training [@czarnecki2017]) and feeding Lipschitz-1 `sdf_cad` inputs stabilizes boundary-layer shear and wall pressure predictions.",
      citations: ["globe2025", "czarnecki2017"]
    },
    {
      id: "canonical-vec3-heap",
      title: "Canonical Coordinate Tie-Breaking (_vec3_gt) in Stencils",
      category: "systems",
      formula:
        "a \\prec b \\iff (d_a < d_b) \\;\\lor\\; \\bigl(|d_a - d_b| \\le \\varepsilon \\land (x_a, y_a, z_a) <_{\\text{lex}} (x_b, y_b, z_b)\\bigr)",
      markdown:
        "Whenever cylindrical or Cartesian meshes place $12+$ neighbors at identical distance $r$, permutation invariance requires a **strict total order** over 3D coordinates (`_vec3_gt`). Without it, shuffling mesh vertex order alters stencil weights and creates `29–199 Pa` prediction variance on turbomachinery blades.",
      citations: ["erwin2025", "abupt2025"]
    }
  ],
  initSim: () => ({
    cloud: buildFrontierAirfoilCloud(1901),
    qx: -0.05,
    qy: 0.14,
    rotAngleRad: Math.PI / 6,
    wallProbeX: 0.0,
    wallProbeY: 0.068,
    shuffleIndex: 7,
    tieAngleRad: 0.62,
    phase: 0
  }),
  stepSim: (sim, dt) => {
    sim.phase = (sim.phase + dt) % 1000;
  },
  resetSim: (sim) => {
    sim.qx = -0.05;
    sim.qy = 0.14;
    sim.rotAngleRad = Math.PI / 6;
    sim.wallProbeX = 0.0;
    sim.wallProbeY = 0.068;
    sim.shuffleIndex = 7;
    sim.tieAngleRad = 0.62;
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "erwin_abupt") as Lab19Mode;
    const treeArch = String(params.treeArch ?? "erwin");
    const leafSize = clamp(Number(params.leafSize ?? 8), 4, 24);
    const nAnchors = clamp(Number(params.nAnchors ?? 16), 4, 32);
    const jitterAmp = clamp(Number(params.jitterAmp ?? 0.018), 0, 0.04);
    const sobolevGamma = clamp(Number(params.sobolevGamma ?? 0.5), 0, 1.5);
    const shuffleSeed = clamp(Number(params.shuffleSeed ?? 7), 1, 25);

    if (mode === "erwin_abupt") {
      const bt = runBallTreePartition(sim.cloud, leafSize, sim.rotAngleRad);
      const ab = runAbUptRouting(sim.cloud, sim.qx, sim.qy, nAnchors);
      if (treeArch === "abupt") {
        return [
          {
            label: "Total Anchors",
            value: `${ab.surfaceAnchors.length + ab.volumeAnchors.length}`,
            tone: "purple"
          },
          {
            label: "Surf / Vol",
            value: `${ab.surfaceAnchors.length} / ${ab.volumeAnchors.length}`,
            tone: "orange"
          },
          {
            label: "Complexity",
            value: "O(N·M)",
            tone: "green"
          },
          {
            label: "AB-UPT p(x)",
            value: `${(ab.probePressureEstimate / 1000).toFixed(2)}`,
            unit: "kPa",
            tone: "purple"
          }
        ];
      }
      return [
        {
          label: "Leaf Balls",
          value: `${bt.leaves.length}`,
          tone: "blue"
        },
        {
          label: "Tree Depth",
          value: `${bt.maxDepth}`,
          tone: "ink"
        },
        {
          label: "Erwin Speedup",
          value: `${Math.round(bt.speedupRatio)}×`,
          tone: "green"
        },
        {
          label: "AB-UPT p(x)",
          value: `${(ab.probePressureEstimate / 1000).toFixed(2)}`,
          unit: "kPa",
          tone: "purple"
        }
      ];
    }

    if (mode === "cad_jitter") {
      const cad = evaluateCadJitterAndSobolev({
        probeX: sim.wallProbeX,
        probeY: sim.wallProbeY,
        jitterAmp,
        sobolevGamma
      });
      return [
        {
          label: "GLOBE Error",
          value: `${cad.globeErrorClean.toFixed(3)}→${cad.globeErrorJittered.toFixed(3)}`,
          tone: "red"
        },
        {
          label: "sdf_cad Error",
          value: `${cad.sdfErrorClean.toFixed(3)}→${cad.sdfErrorJittered.toFixed(3)}`,
          tone: "green"
        },
        {
          label: "Lipschitz-1",
          value: cad.lipschitzBoundSatisfied ? "|Δsdf| ≤ ||δ||" : "Violated",
          tone: cad.lipschitzBoundSatisfied ? "green" : "red"
        },
        {
          label: "Sobolev Ratio",
          value: `${(cad.sobolevLossGlobe / Math.max(1e-9, cad.sobolevLossSdf)).toFixed(0)}×`,
          tone: "orange"
        }
      ];
    }

    const tie = runNeighborTieBreakExperiment(shuffleSeed, 6);
    return [
      {
        label: "first-K Drift",
        value: `${tie.firstKDriftPa.toFixed(1)} Pa`,
        tone: "red"
      },
      {
        label: "Unsorted Drift",
        value: `${tie.unsortedDriftPa.toFixed(1)} Pa`,
        tone: "amber"
      },
      {
        label: "_vec3_gt Drift",
        value: `${tie.sortedDriftPa.toFixed(3)} Pa`,
        tone: "green"
      },
      {
        label: "Exact Ties",
        value: `${tie.exactTieCount} pts`,
        tone: "purple"
      }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "erwin_abupt") as Lab19Mode;
    const outer = insetSafe(safe, safe.w < 460 ? 8 : 16);

    if (mode === "erwin_abupt") {
      const isCompactH = outer.h < 148;
      const isNarrowW = outer.w < 460;
      const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
      const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(60, outer.w - pad * 2);
      const innerH = Math.max(60, outer.h - headerH - pad);
      const scale = Math.min(innerW / 1.9, innerH / 1.28);
      const cx = innerX + innerW * 0.5;
      const cy = innerY + innerH * 0.54;

      const rotR = Math.min(innerW, innerH) * 0.4;
      const handles: DragHandle[] = [
        {
          id: "queryProbe",
          x: cx + state.sim.qx * scale,
          y: cy - state.sim.qy * scale,
          radius: 9,
          label: "Query Probe"
        },
        {
          id: "rotLink",
          x: cx + rotR * Math.cos(state.sim.rotAngleRad),
          y: cy - rotR * Math.sin(state.sim.rotAngleRad),
          radius: 8,
          label: "Cross-Link θ"
        }
      ];
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    if (mode === "cad_jitter") {
      const gap = outer.h < 320 ? 8 : 12;
      const topH = Math.floor((outer.h - gap) * 0.58);
      const isCompactH = topH < 148;
      const isNarrowW = outer.w < 460;
      const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
      const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(60, outer.w - pad * 2);
      const innerH = Math.max(60, topH - headerH - pad);
      const scale = Math.min(innerW / 1.05, innerH / 0.56);
      const cx = innerX + innerW * 0.5;
      const cy = innerY + innerH * 0.64;

      const handles: DragHandle[] = [
        {
          id: "wallProbe",
          x: clamp(cx + state.sim.wallProbeX * scale, innerX + 18, innerX + innerW - 18),
          y: clamp(cy - state.sim.wallProbeY * scale, innerY + 18, innerY + innerH - 18),
          radius: 9,
          label: "Near-Wall Probe"
        },
        {
          id: "stencilLead",
          x: clamp(cx + (state.sim.wallProbeX + 0.14) * scale, innerX + 18, innerX + innerW - 18),
          y: clamp(cy - state.sim.wallProbeY * scale, innerY + 18, innerY + innerH - 18),
          radius: 7,
          label: "Edge Stencil"
        }
      ];
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    // tie_break mode: rotatable equidistant r=0.14 tie shell handle
    const isCompactH = outer.h < 148;
    const isNarrowW = outer.w < 460;
    const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
    const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
    const innerX = outer.x + pad;
    const innerY = outer.y + headerH;
    const innerW = Math.max(60, outer.w - pad * 2);
    const innerH = Math.max(60, outer.h - headerH - pad);
    const stackedTie = innerW < 500;
    const pillTopH = 22;
    const availH = Math.max(60, innerH - pillTopH);
    const circleH = stackedTie ? availH * 0.44 : availH;
    const leftW = stackedTie ? innerW : innerW * 0.52;
    const cx = innerX + leftW * 0.5;
    const cy = innerY + pillTopH + circleH * 0.5;
    const scale = Math.min(leftW, circleH) * 1.48;
    const radPx = 0.14 * scale;
    const ang = state.sim.tieAngleRad ?? 0.62;
    const handles: DragHandle[] = [
      {
        id: "tieShell",
        x: cx + radPx * Math.cos(ang),
        y: cy - radPx * Math.sin(ang),
        radius: 8,
        label: "r=0.14 Tie Shell"
      }
    ];
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, ctx.safe.w < 460 ? 8 : 16);
    if (handleId === "tieShell") {
      const isCompactH = outer.h < 148;
      const isNarrowW = outer.w < 460;
      const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
      const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(60, outer.w - pad * 2);
      const innerH = Math.max(60, outer.h - headerH - pad);
      const stackedTie = innerW < 500;
      const pillTopH = 22;
      const availH = Math.max(60, innerH - pillTopH);
      const circleH = stackedTie ? availH * 0.44 : availH;
      const leftW = stackedTie ? innerW : innerW * 0.52;
      const cx = innerX + leftW * 0.5;
      const cy = innerY + pillTopH + circleH * 0.5;
      sim.tieAngleRad = Math.atan2(-(ctx.y - cy), ctx.x - cx);
      return;
    }
    if (handleId === "queryProbe" || handleId === "rotLink") {
      const isCompactH = outer.h < 148;
      const isNarrowW = outer.w < 460;
      const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
      const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(60, outer.w - pad * 2);
      const innerH = Math.max(60, outer.h - headerH - pad);
      const scale = Math.min(innerW / 1.9, innerH / 1.28);
      const cx = innerX + innerW * 0.5;
      const cy = innerY + innerH * 0.54;
      if (handleId === "queryProbe") {
        sim.qx = clamp((ctx.x - cx) / scale, -0.78, 0.78);
        sim.qy = clamp(-(ctx.y - cy) / scale, -0.45, 0.45);
      } else {
        sim.rotAngleRad = Math.atan2(-(ctx.y - cy), ctx.x - cx);
      }
      return;
    }

    if (handleId === "wallProbe" || handleId === "stencilLead") {
      const gap = outer.h < 320 ? 8 : 12;
      const topH = Math.floor((outer.h - gap) * 0.58);
      const isCompactH = topH < 148;
      const isNarrowW = outer.w < 460;
      const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
      const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(60, outer.w - pad * 2);
      const innerH = Math.max(60, topH - headerH - pad);
      const scale = Math.min(innerW / 1.05, innerH / 0.56);
      const cx = innerX + innerW * 0.5;
      const cy = innerY + innerH * 0.64;
      const rawX = (ctx.x - cx) / scale;
      sim.wallProbeX = clamp(handleId === "stencilLead" ? rawX - 0.14 : rawX, -0.32, 0.34);
      sim.wallProbeY = clamp(-(ctx.y - cy) / scale, 0.03, 0.22);
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "erwin_abupt") as Lab19Mode;
    const treeArch = String(state.params.treeArch ?? "erwin");
    const leafSize = clamp(Number(state.params.leafSize ?? 8), 4, 24);
    const nAnchors = clamp(Number(state.params.nAnchors ?? 16), 4, 32);
    const jitterAmp = clamp(Number(state.params.jitterAmp ?? 0.018), 0, 0.04);
    const sobolevGamma = clamp(Number(state.params.sobolevGamma ?? 0.5), 0, 1.5);
    const shuffleSeed = clamp(Number(state.params.shuffleSeed ?? 7), 1, 25);

    const outer = insetSafe(safe, safe.w < 460 ? 8 : 16);
    const handles = lab19FrontierTreeOperators.getHandles!(safe, state);

    // ========================================================================
    // MODE 1: Erwin Ball-Tree & AB-UPT Attention on Airfoil Cloud
    // ========================================================================
    if (mode === "erwin_abupt") {
      const inner = drawPanelFrame(
        ctx,
        outer.x,
        outer.y,
        outer.w,
        outer.h,
        treeArch === "erwin"
          ? "Erwin Recursive 2D Ball-Tree + Rotated Cross-Ball Links"
          : "AB-UPT Surface-to-Anchor-to-Probe Attention Routing",
        treeArch === "erwin"
          ? `${humanizeCanvasLabel("erwin_abupt")} · B=${leafSize} · θ=${Math.round((state.sim.rotAngleRad * 180) / Math.PI)}°`
          : `AB-UPT · Anchors M=${nAnchors} · O(N·M)`,
        treeArch === "erwin" ? PALETTE.blue : PALETTE.purple
      );

      const scale = Math.min(inner.w / 1.9, inner.h / 1.28);
      const cx = inner.cx;
      const cy = inner.y + inner.h * 0.54;
      const toPx = (x: number, y: number): [number, number] => [cx + x * scale, cy - y * scale];

      ctx.save();
      ctx.beginPath();
      ctx.rect(inner.x, inner.y, inner.w, inner.h);
      ctx.clip();

      // Airfoil silhouette
      const segs = buildAirfoilCadSegments(0, 42);
      ctx.beginPath();
      segs.forEach((s, idx) => {
        const [px, py] = toPx(s.ax, s.ay);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = "#e2e8f0";
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      if (treeArch === "erwin") {
        const bt = runBallTreePartition(state.sim.cloud, leafSize, state.sim.rotAngleRad);

        // Draw rotated cross-ball links
        if (hasLayer(state, "cross_links")) {
          ctx.save();
          ctx.strokeStyle = "rgba(98, 80, 214, 0.36)";
          ctx.lineWidth = 1.4;
          ctx.setLineDash([4, 3]);
          for (const link of bt.crossLinks) {
            const [x1, y1] = toPx(link.from.x, link.from.y);
            const [x2, y2] = toPx(link.to.x, link.to.y);
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
          }
          ctx.restore();
        }

        // Find closest leaf ball to probe
        let activeLeaf = bt.leaves[0];
        let bestDist = Infinity;
        for (const leaf of bt.leaves) {
          const d = Math.hypot(leaf.cx - state.sim.qx, leaf.cy - state.sim.qy);
          if (d < bestDist) {
            bestDist = d;
            activeLeaf = leaf;
          }
        }

        // Draw enclosing leaf balls and colored points
        bt.leaves.forEach((leaf, bIdx) => {
          const col = BALL_COLORS[bIdx % BALL_COLORS.length];
          const [bx, by] = toPx(leaf.cx, leaf.cy);
          const br = leaf.radius * scale;
          const isHot = activeLeaf && leaf.id === activeLeaf.id;
          ctx.beginPath();
          ctx.arc(bx, by, br, 0, Math.PI * 2);
          ctx.fillStyle = isHot ? `${col}28` : `${col}12`;
          ctx.fill();
          ctx.strokeStyle = isHot ? col : `${col}66`;
          ctx.lineWidth = isHot ? 2.4 : 1.1;
          ctx.stroke();

          for (const pIdx of leaf.pointIndices) {
            const pt = state.sim.cloud[pIdx];
            const [px, py] = toPx(pt.x, pt.y);
            ctx.fillStyle = col;
            ctx.beginPath();
            ctx.arc(px, py, pt.isSurface ? 3.2 : 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
        });

        drawBadge(
          ctx,
          `Active Leaf Ball: ${activeLeaf?.pointIndices.length ?? 0} pts · ${bt.leaves.length} total balls`,
          inner.cx,
          inner.y + 11,
          PALETTE.blue,
          { bounds: { x: inner.x, y: inner.y, w: inner.w, h: inner.h } }
        );
      } else {
        const ab = runAbUptRouting(state.sim.cloud, state.sim.qx, state.sim.qy, nAnchors);
        // Base cloud points
        for (const pt of state.sim.cloud) {
          const [px, py] = toPx(pt.x, pt.y);
          ctx.fillStyle = "rgba(71, 85, 105, 0.35)";
          ctx.beginPath();
          ctx.arc(px, py, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
        const [qxPx, qyPx] = toPx(state.sim.qx, state.sim.qy);
        for (const link of ab.linksToProbe) {
          const [ax, ay] = toPx(link.anchor.x, link.anchor.y);
          if (link.weight > 0.015) {
            ctx.strokeStyle = link.anchor.isSurface
              ? `rgba(235, 104, 52, ${clamp(link.weight * 3.8, 0.12, 0.9)})`
              : `rgba(98, 80, 214, ${clamp(link.weight * 3.8, 0.12, 0.9)})`;
            ctx.lineWidth = clamp(link.weight * 14, 1, 4);
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(qxPx, qyPx);
            ctx.stroke();
          }
          ctx.fillStyle = link.anchor.isSurface ? PALETTE.orange : PALETTE.purple;
          ctx.beginPath();
          ctx.arc(ax, ay, 4.6, 0, Math.PI * 2);
          ctx.fill();
        }
        drawBadge(
          ctx,
          `Orange: Surface · Purple: Volume · p̂=${(ab.probePressureEstimate / 1000).toFixed(2)} kPa`,
          inner.cx,
          inner.y + 11,
          PALETTE.purple,
          { bounds: { x: inner.x, y: inner.y, w: inner.w, h: inner.h } }
        );
      }

      ctx.restore();

      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "queryProbe" ? PALETTE.orange : PALETTE.purple,
          bounds: inner,
          labelOffsetY: h.y < inner.y + 34 ? 22 : -22
        });
      }
      return;
    }

    // ========================================================================
    // MODE 2: Near-Wall CAD Vertex Jitter (GLOBE Dipole vs Lipschitz-1 sdf_cad)
    // ========================================================================
    if (mode === "cad_jitter") {
      const gap = outer.h < 320 ? 8 : 12;
      const topH = Math.floor((outer.h - gap) * 0.58);
      const botY = outer.y + topH + gap;
      const botH = outer.h - topH - gap;

      const cad = evaluateCadJitterAndSobolev({
        probeX: state.sim.wallProbeX,
        probeY: state.sim.wallProbeY,
        jitterAmp,
        sobolevGamma
      });

      const topInner = drawPanelFrame(
        ctx,
        outer.x,
        outer.y,
        outer.w,
        topH,
        "Near-Wall CAD Vertex Jitter: GLOBE 1/r Dipole vs Lipschitz-1 sdf_cad",
        `${humanizeCanvasLabel("cad_jitter")} · ||δ||=${(jitterAmp * 1000).toFixed(0)}e-3 · |Δsdf|=${cad.sdfDelta.toFixed(4)}`,
        PALETTE.red
      );

      const scale = Math.min(topInner.w / 1.05, topInner.h / 0.56);
      const cx = topInner.cx;
      const cy = topInner.y + topInner.h * 0.64;
      const toPx = (x: number, y: number): [number, number] => [cx + x * scale, cy - y * scale];

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const segsClean = buildAirfoilCadSegments(0, 42);
      const segsJit = buildAirfoilCadSegments(jitterAmp, 42);

      // Clean CAD dashed reference
      ctx.beginPath();
      segsClean.forEach((s, idx) => {
        const [px, py] = toPx(s.ax, s.ay);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Jittered CAD solid panels + vertex markers
      ctx.beginPath();
      segsJit.forEach((s, idx) => {
        const [px, py] = toPx(s.ax, s.ay);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(226, 232, 240, 0.7)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.stroke();

      for (const s of segsJit) {
        const [vx, vy] = toPx(s.ax, s.ay);
        ctx.fillStyle = jitterAmp > 0 ? PALETTE.orange : PALETTE.ink;
        ctx.beginPath();
        ctx.arc(vx, vy, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw near-wall stencil points and SDF radius circle
      const [px, py] = toPx(state.sim.wallProbeX, state.sim.wallProbeY);
      const sdfR = Math.max(4, Math.abs(cad.sdfJittered) * scale);
      ctx.beginPath();
      ctx.arc(px, py, sdfR, 0, Math.PI * 2);
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      drawPillLabel(
        ctx,
        `GLOBE Spike=${(cad.globeSpikeRatio * 100).toFixed(1)}% · sdf_cad Δ=${cad.sdfDelta.toFixed(4)}`,
        topInner.cx,
        topInner.y + 11,
        {
          color: PALETTE.ink,
          border: PALETTE.line,
          bounds: { x: topInner.x, y: topInner.y, w: topInner.w, h: topInner.h }
        }
      );
      ctx.restore();

      // Bottom Pane: Wall-parallel profile comparing GLOBE jitter spike vs sdf_cad smoothness + Sobolev loss
      if (hasLayer(state, "sobolev_plot")) {
        const botInner = drawPanelFrame(
          ctx,
          outer.x,
          botY,
          outer.w,
          botH,
          "Discrete FVM Edge-Gradient Sobolev Loss: ||u−u*||₂² + γ||∇_h u−∇_h u*||₂²",
          `γ=${sobolevGamma.toFixed(1)} · Sob(GLOBE)=${cad.sobolevLossGlobe.toFixed(2)} vs Sob(sdf)=${cad.sobolevLossSdf.toFixed(3)}`,
          PALETTE.green
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
        ctx.clip();

        drawPillLabel(
          ctx,
          "Red: GLOBE 1/r Spike · Green: sdf_cad (1-Lipschitz)",
          botInner.cx,
          botInner.y + 10,
          {
            color: PALETTE.ink,
            border: PALETTE.line,
            font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
            padX: 6,
            padY: 2,
            bounds: { x: botInner.x, y: botInner.y, w: botInner.w, h: botInner.h }
          }
        );

        const nSamples = 36;
        const padL = 36;
        const padR = 12;
        const padT = 22;
        const padB = 14;
        const plotX = botInner.x + padL;
        const plotW = Math.max(40, botInner.w - padL - padR);
        const plotH = Math.max(20, botInner.h - padT - padB);
        const baseLineY = botInner.y + padT + plotH * 0.5;
        const ampPx = plotH * 0.44;

        // Zero line & axis frame
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(plotX, botInner.y + padT);
        ctx.lineTo(plotX, botInner.y + padT + plotH);
        ctx.moveTo(plotX, baseLineY);
        ctx.lineTo(plotX + plotW, baseLineY);
        ctx.stroke();

        ctx.font = "500 8px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const tickOffset = ampPx * (0.55 * 1.8);
        if (tickOffset >= 18) {
          ctx.fillText("+0.55", plotX - 4, baseLineY - tickOffset);
          ctx.fillText("-0.55", plotX - 4, baseLineY + tickOffset);
        }
        ctx.fillText("0", plotX - 4, baseLineY);

        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText("x=-0.3", plotX + 12, botInner.y + botInner.h - 2);
        ctx.fillText("x=0", plotX + plotW * 0.5, botInner.y + botInner.h - 2);
        ctx.fillText("x=+0.3", plotX + plotW - 14, botInner.y + botInner.h - 2);

        // Sample GLOBE delta & SDF delta along x in [-0.3, 0.3]
        ctx.beginPath();
        for (let i = 0; i <= nSamples; i++) {
          const sx = -0.3 + (i / nSamples) * 0.6;
          const g0 = computeGlobe2DDipolePotential(sx, state.sim.wallProbeY, segsClean);
          const g1 = computeGlobe2DDipolePotential(sx, state.sim.wallProbeY, segsJit);
          const err = clamp((g1 - g0) * 1.8, -1.0, 1.0);
          const x = plotX + (i / nSamples) * plotW;
          const y = baseLineY - err * ampPx;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 2.2;
        ctx.stroke();

        ctx.beginPath();
        for (let i = 0; i <= nSamples; i++) {
          const sx = -0.3 + (i / nSamples) * 0.6;
          const s0 = computePointToSegmentsSdf(sx, state.sim.wallProbeY, segsClean);
          const s1 = computePointToSegmentsSdf(sx, state.sim.wallProbeY, segsJit);
          const err = clamp((s1 - s0) * 1.8, -1.0, 1.0);
          const x = plotX + (i / nSamples) * plotW;
          const y = baseLineY - err * ampPx;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.restore();
      }

      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "wallProbe" ? PALETTE.green : PALETTE.orange,
          bounds: topInner,
          labelOffsetY: h.y < topInner.y + 34 ? 22 : -22
        });
      }
      return;
    }

    // ========================================================================
    // MODE 3: Neighbor-Gathering Tie-Break & Vertex-Shuffle Test
    // ========================================================================
    const tie = runNeighborTieBreakExperiment(shuffleSeed, 6);
    const inner = drawPanelFrame(
      ctx,
      outer.x,
      outer.y,
      outer.w,
      outer.h,
      "Equidistant Neighbor Tie-Break Under Vertex Shuffle",
      `${humanizeCanvasLabel("tie_break")} · Seed #${shuffleSeed} · K=6 · 12 Ties @ r=0.14`,
      PALETTE.green
    );

    const stackedTie = inner.w < 500;
    const pillTopH = 22;
    const availH = Math.max(60, inner.h - pillTopH);
    const circleH = stackedTie ? availH * 0.44 : availH;
    const leftW = stackedTie ? inner.w : inner.w * 0.52;
    const cx = inner.x + leftW * 0.5;
    const cy = inner.y + pillTopH + circleH * 0.5;
    const scale = Math.min(leftW, circleH) * 1.48;
    const toPx = (x: number, y: number): [number, number] => [cx + x * scale, cy - y * scale];

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    drawPillLabel(
      ctx,
      stackedTie
        ? "Green: _vec3_gt · Red rings: first-K"
        : "Green arrows: _vec3_gt (invariant) · Red rings: first-K (shuffled)",
      cx,
      inner.y + 10,
      {
        color: PALETTE.ink,
        border: PALETTE.line,
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        bounds: { x: inner.x + 4, y: inner.y, w: inner.w - 8, h: inner.h }
      }
    );

    // Draw radius R=0.28 and exact-tie circle r=0.14
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, 0.28 * scale, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = `${PALETTE.purple}66`;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.arc(cx, cy, 0.14 * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    const firstSet = new Set(tie.firstKShuffled.canonicalIds);
    const sortedSet = new Set(tie.sortedShuffled.canonicalIds);
    const rotOffset = (state.sim.tieAngleRad ?? 0.62) - 0.62;
    const cosR = Math.cos(rotOffset);
    const sinR = Math.sin(rotOffset);

    for (const c of tie.candidates) {
      const rx = c.x * cosR - c.y * sinR;
      const ry = c.x * sinR + c.y * cosR;
      const [px, py] = toPx(rx, ry);
      const inFirst = firstSet.has(c.canonicalId);
      const inSorted = sortedSet.has(c.canonicalId);
      if (inFirst) {
        ctx.strokeStyle = "rgba(227, 73, 72, 0.65)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px, py, 8.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (inSorted) {
        drawArrow(ctx, cx, cy, px, py, { color: PALETTE.green, lineWidth: 1.6, headLen: 5 });
      }
      ctx.fillStyle = inSorted ? PALETTE.green : PALETTE.slate;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Comparison cards (right column on wide, bottom stack on narrow)
    if (hasLayer(state, "tie_cards")) {
      const rx = stackedTie ? inner.x + 4 : inner.x + leftW + 12;
      const rw = stackedTie ? Math.max(80, inner.w - 8) : Math.max(80, inner.w - leftW - 16);
      const ryStart = stackedTie ? inner.y + pillTopH + circleH + 4 : inner.y + pillTopH + 4;
      const rAvailH = stackedTie ? Math.max(60, inner.h - pillTopH - circleH - 8) : availH - 8;
      const cards = [
        {
          title: "1. first-K (Input Order)",
          drift: `${tie.firstKDriftPa.toFixed(2)} Pa (local) · ${tie.rotor37FirstKPa.toFixed(2)} Pa (Rotor37)`,
          ids: `IDs: [${tie.firstKShuffled.canonicalIds.join(",")}]`,
          color: PALETTE.red,
          bg: "rgba(227, 73, 72, 0.08)"
        },
        {
          title: "2. Unsorted Heap (Distance-Only)",
          drift: `${tie.unsortedDriftPa.toFixed(2)} Pa (local) · ${tie.rotor37UnsortedHeapPa.toFixed(2)} Pa (Rotor37)`,
          ids: `IDs: [${tie.unsortedShuffled.canonicalIds.join(",")}]`,
          color: PALETTE.amber,
          bg: "rgba(237, 161, 0, 0.09)"
        },
        {
          title: "3. _vec3_gt Sorted Heap (Canonical)",
          drift: `${tie.sortedDriftPa.toFixed(4)} Pa (tie-break) · ${tie.rotor37SortedHeapPa.toFixed(2)} Pa (Rotor37)`,
          ids: `IDs: [${tie.sortedShuffled.canonicalIds.join(",")}]`,
          color: PALETTE.green,
          bg: "rgba(27, 175, 122, 0.09)"
        }
      ];

      const cardGap = rAvailH < 130 ? 4 : 6;
      const cardH = Math.min(82, Math.max(26, Math.floor((rAvailH - cardGap * 2) / 3)));
      const compactTie = cardH < 56;
      cards.forEach((card, i) => {
        const cyTop = ryStart + i * (cardH + cardGap);
        drawRoundedBox(ctx, rx, cyTop, rw, cardH, 8, {
          fill: card.bg,
          stroke: `${card.color}66`
        });
        ctx.save();
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const mw = Math.max(60, rw - 16);
        if (cardH < 36) {
          ctx.font = "700 9px Inter, sans-serif";
          ctx.fillStyle = card.color;
          ctx.fillText(`${card.title}: ${card.drift}`, rx + 8, cyTop + cardH * 0.5, mw);
        } else {
          ctx.font = compactTie ? "700 9.5px Inter, sans-serif" : "700 11px Inter, sans-serif";
          ctx.fillStyle = card.color;
          ctx.fillText(card.title, rx + 8, cyTop + (compactTie ? 10 : 18), mw);
          ctx.font = compactTie ? "600 8.5px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(card.drift, rx + 8, cyTop + (compactTie ? 24 : 38), mw);
          if (!compactTie) {
            ctx.fillStyle = PALETTE.sub;
            ctx.fillText(card.ids, rx + 8, cyTop + 56, mw);
          }
        }
        ctx.restore();
      });
    }
    ctx.restore();

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.green,
        bounds: { x: inner.x, y: inner.y + pillTopH, w: leftW, h: circleH },
        labelOffsetY: h.y < inner.y + pillTopH + 26 ? 20 : -20
      });
    }
  },
  Inspector: Lab19Inspector
};
