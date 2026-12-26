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
      title: "Scaling From Small 2D Wings to 150M-Cell Aircraft",
      body: "Imagine trying to predict air pressure at every tiny patch of a full passenger jet. An industrial **Computational Fluid Dynamics (CFD)** mesh around a real aircraft easily holds `150 million` 3D points. Standard all-pairs transformer attention compares every point against every other point, which costs $O(N^2)$ work for $N$ points and explodes past any supercomputer's memory. Earlier labs solved smooth 2D flows on small grids, yet scaling to real aircraft requires an architecture that lets distant points talk without quadratic cost.\n\nOn screen right now is a `128`-point cloud around a wing cross-section. Larger dots sit directly on the solid wing **surface**, and smaller dots float in the surrounding **volume** of air. **Erwin** solves the scaling bottleneck by grouping nearby points into colored circular neighborhoods called **Ball-Tree leaves**, each holding $B$ points. Local attention runs cheaply inside each colored leaf, while dashed purple **cross-ball links** connect coarsened parent balls so distant wing regions still exchange pressure waves. Next, we look closely at why those tree cuts must rotate between layers.",
      callout: "One highlighted leaf ball runs fast local attention around the query, while dashed purple cross-ball links carry long-range flow signals.",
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
      body: "Slide 1 grouped nearby air points into colored Ball-Tree leaves so attention stays fast. A hidden problem immediately appears whenever you partition space with a fixed cut line. Two air packets sitting a millimeter apart on opposite sides of a cut get trapped in different leaves, so local attention never lets them compare pressure directly. Without cross-boundary mixing, artificial seams appear right across smooth airflow.\n\n**Erwin** fixes this seam problem with a simple geometric trick: on alternating network layers, it rotates the split axes before rebuilding the tree. Neighbors separated by one layer's cut merge cleanly inside the same leaf on the next layer. Combined with hierarchical parent-ball pooling, every point reaches the entire wing in $O(\\log(N/B))$ hops at $O(N B \\log N)$ total compute. Raising leaf size $B$ makes each local ball wider and shortens the tree depth, while low-rank slice routers like `FLARE` and `GeoTransolver` (shown in the Inspector) offer another linear-scaling path. Next, we see a second frontier architecture built specifically for the massive imbalance between wing surface triangles and surrounding air cells.",
      callout: "Wider leaf balls reduce total tree depth while alternating rotated split axes erase artificial cut seams between neighboring points.",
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
      title: "AB-UPT Surface and Volume Anchor Routing",
      body: "Slides 1 and 2 grouped all points into one shared Ball-Tree, treating wing skin and open air identically. In a real 3D aircraft simulation, interior air cells outnumber metal skin triangles by hundreds to one. Forcing every volume cell to attend directly to every surface triangle is still far too slow, yet ignoring fine wing curvature destroys lift and drag predictions.\n\n**AB-UPT** (*Anchored Branched Universal Physics Transformer*) splits the problem cleanly into two specialized branches. First, it summarizes the wing's **Computer-Aided Design (CAD)** shape onto a compact set of orange **surface anchors** and summarizes the surrounding flow onto purple **volume anchors**, using $M$ total anchor tokens where $M \\ll N$. Then, to predict pressure $\\hat{p}$ (in kilopascals, `kPa`) at any arbitrary query probe $\\mathbf{x}_q$, it blends those $M$ anchors using learned attention weights $\\alpha_m(\\mathbf{x}_q)$, drawn as colored beams whose thickness shows influence. That routing keeps compute strictly linear at $O(N M)$, letting engineers query any point in space on demand. Even with fast linear scaling, real industrial meshes hide two silent geometry bugs, starting with noisy CAD vertices on the next slide.",
      callout: "Orange surface anchors encode wing geometry and purple volume anchors encode surrounding flow, blending into probe pressure via beam weights.",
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
      title: "CAD Vertex Jitter: 1/r Dipoles vs. 1-Lipschitz Distance",
      body: "Fast architectures from Slides 1 through 3 only work well if their geometric inputs survive messy real-world engineering files. When engineers export a wing from CAD software into triangles, rounding and tessellation nudge vertices by tiny offsets called **vertex jitter** $\\delta$, shown as orange dots shifted slightly off the dashed clean wing. This jitter is a **CAD translation artifact**, not a real bump on the physical airplane, yet it breaks sensitive boundary-integral features.\n\nMethods such as **GLOBE** compute boundary-integral dipole fields that divide by distance $r$ to each surface panel. As a flow probe approaches a jittered wall ($r \\to 0$), dividing by tiny $r$ turns a harmless millimeter wobble into a huge numerical spike. By contrast, a **Signed Distance Function** (`sdf_cad`) simply measures the shortest straight-line distance to the CAD surface (positive in the air, negative inside the wing, shown as the green circle touching the closest wall). Distance is **1-Lipschitz**, meaning moving any corner by $\\|\\delta\\|$ shifts `sdf_cad` by at most $\\|\\delta\\|$ ($|\\Delta\\text{sdf}| \\le \\|\\delta\\|$). Next, we measure how severely those near-wall spikes corrupt surface slopes and aerodynamic forces.",
      callout: "The green circle around the near-wall probe shows exact shortest distance |sdf_cad|, which can never shift by more than the vertex jitter.",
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
      body: "Slide 4 showed why $1/r$ dipole features spike near jittered CAD corners while `sdf_cad` stays bounded. You might wonder why a narrow near-wall wiggle matters if the average pressure height across the whole wing still looks small. In real aerodynamics, drag and boundary-layer separation depend heavily on **spatial gradients**, meaning how rapidly pressure and velocity change between neighboring points along the wall.\n\nThe bottom chart slices horizontally across the near-wall zone ($x \\in [-0.3, 0.3]$) and plots error against the clean ground-truth field $u^*$. Standard pointwise loss only checks value differences $\\|u - u^*\\|_2^2$, which can miss jagged oscillations. **Sobolev loss** adds a second penalty weighted by $\\gamma$ on discrete edge slopes $\\nabla_h u = (u_j - u_i)/d_{ij}$ between adjacent nodes separated by distance $d_{ij}$. Look at the plot: the red $1/r$ dipole curve thrashes violently in slope, inflating the **Sobolev Ratio** in the HUD, whereas the green `sdf_cad` curve stays smooth and calm. Next, we uncover a second silent mesh bug that breaks predictions even on perfectly clean geometry.",
      callout: "Red 1/r dipole spikes oscillate wildly in slope along the wall, while green sdf_cad stays calm and preserves accurate gradients.",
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
      title: "Equidistant Shell Ties and Coordinate Tie-Breaking",
      body: "Even if a CAD mesh has zero vertex jitter, a second purely **software artifact** can silently alter neural predictions by hundreds of Pascals. Structured turbomachinery grids like **NASA Rotor 37** (a famous benchmark jet-engine compressor blade) arrange points symmetrically, placing `12` or more neighbors at the exact same radius $r = 0.14$ on the dashed purple **tie shell** inside the gray $R = 0.28$ search ball. Real airflow never cares what order vertices are listed inside a mesh file, a property called **permutation invariance**.\n\nYet when a neighbor-search kernel must pick only $K$ neighbors from that equidistant ring, naive `first-K` scans (red rings) and distance-only `unsorted heap` kernels grab whichever tied points appear first in memory. Reordering the file swaps which neighbors enter the stencil and causes `29` to `199 Pa` of artificial pressure drift! The fix is a **strict total order** using a **3D coordinate dictionary tie-break** (written `_vec3_gt` in code): whenever two neighbors tie in distance, compare their physical $(x, y, z)$ coordinates alphabetically. Green arrows lock onto the exact same physical points on every shuffle, guaranteeing `0.000 Pa` drift. Next, you will take the controls across all three frontier mechanisms.",
      callout: "Green coordinate tie-break arrows stay locked on the exact same physical neighbors across every vertex shuffle, yielding 0.000 Pa drift.",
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
      title: "Erwin Ball-Tree and Rotated Cross-Ball Mixing",
      body: "Now test Erwin's hierarchical partition directly on the airfoil cloud from Slides 1 and 2. Each colored circle is a balanced **Ball-Tree leaf** of size $B$ where local self-attention runs in $O(N B)$ operations, while dashed purple **cross-ball links** route information between coarsened parent balls across the whole wing in $O(\\log(N/B))$ hops.\n\nNotice the tradeoff built into the hierarchy. Packing more points into each leaf ball lowers the total number of leaves and shrinks tree depth, but each local attention block grows larger. Meanwhile, rotating the split orientation $\\theta$ with the **Cross-Link** handle shifts where boundaries fall so previously separated neighbors meet across layers. Coarsen the partition into wider leaf balls or rotate the split axis cleanly away from its starting orientation, and watch the HUD metrics and Inspector scaling chart respond.",
      tryPrompt:
        "Coarsen the Ball-Tree into noticeably wider leaf balls (or rotate the **Cross-Link** handle away from its starting angle) and watch leaf count, tree depth, and cross-ball wiring adapt.",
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
          "Coarsen the Ball-Tree into larger local leaf neighborhoods (reducing tree depth) or substantially rotate the cross-ball split orientation to rewire cut boundaries.",
        hint: "Either expand the Erwin Ball Leaf Size slider so fewer, wider colored balls cover the wing, or drag the purple Cross-Link angle handle noticeably around the airfoil.",
        check: (sim, params) =>
          Number(params.leafSize ?? 8) >= 14 || Math.abs(sim.rotAngleRad - Math.PI / 6) >= 0.35,
        progressText: (sim, params) => {
          const leafSize = clamp(Number(params.leafSize ?? 8), 4, 24);
          const bt = runBallTreePartition(sim.cloud, leafSize, sim.rotAngleRad);
          return `Leaf B=${bt.leafSize} · ${bt.leaves.length} balls · Depth ${bt.maxDepth} · θ=${Math.round((sim.rotAngleRad * 180) / Math.PI)}°`;
        }
      },
      whyExplanation:
        "You just explored the core compute-versus-locality knob inside Erwin's sub-quadratic hierarchy. Enlarging each spherical partition groups more spatial neighbors inside one dense GPU attention block and shortens the logarithmic communication path from root to leaf, while rotating the split plane reassigns border points so alternating transformer blocks erase partition seams without ever building an $N \\times N$ matrix.",
      takeaway:
        "Erwin cuts quadratic attention to $O(N B \\log N)$ by pairing local Ball-Tree leaves with rotated cross-ball coarsening links.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\mathcal{O}_{\\text{Full}}(N^2) \\gg \\mathcal{O}_{\\text{Erwin}}(N B \\log N), \\qquad \\text{Hops} = O(\\log(N/B))",
        note:
          "Erwin pairs $O(NB)$ leaf self-attention with rotated cross-ball links, offering an alternative to low-rank slice routers like FLARE and GeoTransolver.",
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
          title: "From Hierarchical Ball-Trees to Decoupled Surface and Volume Anchors",
          body: "Step 1 kept attention fast by organizing every point into one recursive Ball-Tree. In industrial 3D aircraft aerodynamics, however, the geometry and the flow field play very different roles: thousands of CAD surface triangles define the solid wing, while tens of millions of volume cells fill the surrounding airspace.\n\n**AB-UPT** decouples those two jobs cleanly. It condenses wing shape into orange **surface anchors** and surrounding flow into purple **volume anchors**, using a compact set of $M$ total anchor tokens ($M \\ll N$). Any query point $\\mathbf{x}_q$ then reads pressure $\\hat{p}$ by blending those $M$ anchors through weighted attention beams $\\alpha_m(\\mathbf{x}_q)$ in strictly linear $O(N M)$ time. Next, you will expand anchor coverage and probe pressure around the wing.",
          callout: "Beam thickness visualizes attention weight α_m(x_q), showing which surface and volume anchors drive pressure at the probe.",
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
      body: "Right now the model starts with only a sparse handful of orange **surface anchors** and purple **volume anchors**. When $M$ is very small, the bottleneck compresses the entire wing and wake into too few tokens, blurring sharp suction peaks near the leading edge and trailing wake.\n\nBecause AB-UPT evaluates every spatial query in linear $O(N M)$ time, we can afford a richer set of anchor tokens without returning to quadratic cost. Expand the anchor budget so dense orange and purple anchors wrap both the airfoil skin and the surrounding flow field, and drag the **Query Probe** around the wing to observe how the attention beam weights $\\alpha_m(\\mathbf{x}_q)$ redistribute and update predicted pressure $\\hat{p}$ in `kPa`.",
      tryPrompt:
        "Expand the AB-UPT anchor pool to give dense surface and volume coverage around the airfoil, then drag the **Query Probe** to watch attention beams and pressure shift.",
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
          "Build a densely covered anchor representation around both the airfoil skin and surrounding wake while staying in linear $O(N M)$ routing.",
        hint: "Raise the AB-UPT Anchors slider well into the upper half of its range so fine leading-edge and wake features each receive dedicated surface and volume tokens.",
        check: (_sim, params) => Number(params.nAnchors ?? 8) >= 20,
        progressText: (sim, params) => {
          const m = clamp(Number(params.nAnchors ?? 8), 4, 32);
          const ab = runAbUptRouting(sim.cloud, sim.qx, sim.qy, m);
          return `Anchors M = ${m} · p̂ = ${(ab.probePressureEstimate / 1000).toFixed(2)} kPa`;
        }
      },
      whyExplanation:
        "You just increased the representational capacity of AB-UPT's latent bottleneck without breaking linear complexity. Separating geometry encoding onto dedicated wing-skin tokens from fluid querying over volumetric tokens allows a single trained network to evaluate arbitrary off-grid coordinates cleanly, preserving sharp aerodynamic pressure gradients while avoiding $N \\times N$ memory blowups.",
      takeaway:
        "AB-UPT decouples surface geometry encoding from volume field evaluation by routing through $M$ anchor tokens in $O(N M)$ time.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\hat{p}(\\mathbf{x}_q) = \\sum_{m=1}^{M} \\alpha_m(\\mathbf{x}_q)\\,h_m, \\qquad \\text{Cost}: \\mathcal{O}(N M) \\quad (M \\ll N)",
        note:
          "AB-UPT scales surface-to-anchor-to-probe attention linearly to 150M-cell aerodynamics by keeping anchor count $M \\ll N$.",
        citations: ["abupt2025"]
      }
    },
    {
      id: "cad-jitter-sobolev",
      title: "Singular GLOBE Dipoles vs. Lipschitz-1 Distance",
      bridgePages: [
        {
          id: "bridge-trees-to-jitter",
          kicker: "Concept Bridge",
          title: "Near-Wall Hazard: Why 1/r Dipoles Amplify CAD Vertex Jitter",
          body: "Steps 1 and 2 showed how Erwin and AB-UPT scale attention to `150 million` mesh points. Now we switch from architecture scaling to geometry hygiene, because real CAD exports often wiggle surface vertices by small numerical jitter $\\delta$ (a file-export artifact, not real surface roughness).\n\nBoundary-integral dipole operators like **GLOBE** divide by wall distance $r$, so shrinking $r \\to 0$ near a slightly tilted facet triggers huge red spikes. Those spikes wreck discrete edge gradients measured by **Sobolev loss** ($\\|u - u^*\\|_2^2 + \\gamma\\|\\nabla_h u - \\nabla_h u^*\\|_2^2$). By contrast, Euclidean signed distance `sdf_cad` obeys the **1-Lipschitz bound** $|\\Delta\\text{sdf}| \\le \\|\\delta\\|$, keeping wall slopes calm. Next, you will probe close to the jittered wing and diagnose why distance wins.",
          callout: "Watch the Sobolev Ratio in the HUD compare spiky red 1/r dipole error against calm green sdf_cad error.",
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
      body: "On screen, orange vertices mark the jittered CAD skin shifted off the dashed clean wing by amplitude $\\|\\delta\\|$. Because a 2D boundary-integral dipole evaluates $(\\mathbf{r} \\cdot \\mathbf{n}) / r^2$ from each panel's normal vector $\\mathbf{n}$, tiny normal tilts blow up like $1/r$ as the **Near-Wall Probe** moves toward the boundary ($y \\to 0$).\n\nMeanwhile, the green circle around your probe shows Euclidean **signed wall distance** $|\\text{sdf}_{\\text{cad}}|$, which satisfies the `1`-Lipschitz guarantee $|\\Delta\\text{sdf}| \\le \\|\\delta\\|$ everywhere in space. Experiment with the CAD jitter amplitude, adjust the **Sobolev Edge Weight** $\\gamma$ that penalizes discrete slope error between adjacent nodes, and drag the **Near-Wall Probe** close to a jittered vertex. Compare the jagged red dipole profile against the flat green distance profile in the bottom chart, then answer the concept check.",
      tryPrompt:
        "Vary CAD jitter and Sobolev slope weight while dragging the **Near-Wall Probe** close to a jittered vertex to compare red dipole spikes against green `sdf_cad`, then answer the check.",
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
          "A CAD tessellation export shifts one wing-panel corner by `1 mm`, slightly tilting its surface normal. Why does a near-wall `sdf_cad` feature stay calm while a 2D boundary dipole kernel spikes?",
        options: [
          "By the triangle inequality, shortest distance to CAD segments is strictly 1-Lipschitz ($|\\Delta\\text{sdf}| \\le \\|\\delta\\|$), whereas dipole kernels divide by distance $r$ and blow up as $r \\to 0$",
          "The signed distance function smooths out jitter by averaging panel normals over a fixed `10 cm` ball",
          "Dipole kernels only evaluate interior volume nodes and drop all surface boundary conditions",
          "The signed distance function automatically snaps jittered CAD vertices back to the analytic wing curve"
        ],
        correctIndex: 0,
        hint: "Compare how a $1/r$ singularity behaves near a tilted panel against the maximum possible shift in shortest distance.",
        explanation:
          "By the triangle inequality, moving any surface vertex by $\\delta$ can change the shortest Euclidean distance to the surface by at most $\\|\\delta\\|_2$ (1-Lipschitz continuity). Dipole kernels depend on tilted normals divided by $r$, creating unbounded $1/r$ spikes near walls."
      },
      whyExplanation:
        "You just diagnosed why raw Green's-function dipole encodings become fragile on industrial CAD exports. Tiny vertex displacements tilt discrete facet normals and get multiplied by an unbounded $1/r$ singularity right inside the boundary layer where wall shear is computed, whereas Euclidean signed distance caps perturbation sensitivity at slope one and keeps Sobolev edge slopes clean.",
      takeaway:
        "Euclidean `sdf_cad` is strictly 1-Lipschitz under CAD jitter, preventing $1/r$ dipole singularities and slashing Sobolev edge-gradient error.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "|\\text{sdf}(x; V+\\delta) - \\text{sdf}(x; V)| \\le \\|\\delta\\|_2, \\qquad \\mathcal{L}_{\\text{Sob}} = \\|u - u^*\\|_2^2 + \\gamma\\|\\nabla_h u - \\nabla_h u^*\\|_2^2",
        note:
          "Lipschitz-1 signed distance inputs paired with discrete finite-volume Sobolev edge-gradient supervision prevent near-wall dipole blowups.",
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
          body: "Step 3 protected near-wall predictions from CAD vertex jitter. Now look at a second silent production bug that hits even geometrically perfect structured meshes such as **NASA Rotor 37** (a benchmark transonic compressor blade). Because structured grids repeat symmetrically, `12` or more points often sit at the exact same radius $r = 0.14$ on the dashed purple **tie shell** inside the gray $R = 0.28$ search ball.\n\nIf a GPU kernel selects $K$ neighbors using array order (`first-K`) or an `unsorted heap`, shuffling the file's vertex list silently changes the stencil and causes `29` to `199 Pa` of artificial pressure drift. Breaking distance ties with physical $(x, y, z)$ coordinates (`_vec3_gt`) creates a **strict total order** and guarantees `0.000 Pa` permutation invariance. Next, you will stress-test vertex shuffles directly.",
          callout: "The comparison cards report both local test drift and full Rotor 37 pressure drift across vertex shuffles.",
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
      body: "On screen, the center query point searches inside the gray ball while `12` equidistant neighbors sit on the dashed purple tie shell. Whenever a mesh is re-exported, partitioned across multiple GPUs, or saved by a different mesher, the order of vertices in memory changes completely, yet the physical blade never moved.\n\nTest fresh vertex permutations across the mesh using the **Vertex Shuffle Seed** control (and optionally drag the **Tie Shell** handle to rotate the equidistant ring). Watch the red `first-K` rings jump unpredictably to different dots and inspect the amber `unsorted heap` pressure drift cards. Compare both drifting methods against green coordinate tie-breaking (`_vec3_gt`), which locks onto the exact same physical points and holds `0.000 Pa` drift across every permutation.",
      tryPrompt:
        "Stress-test new vertex permutations well past the initial ordering (and rotate the tie shell if you like) to contrast drifting `first-K` and `unsorted heap` stencils against `0.000 Pa` `_vec3_gt` invariance.",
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
          "Audit a high-index mesh vertex permutation to verify that array-order neighbor selectors drift in Pascals while canonical coordinate tie-breaking remains strictly invariant.",
        hint: "Advance the Vertex Shuffle Seed slider into its upper half to reorder the equidistant neighbor array and compare the red, amber, and green drift readouts.",
        check: (_sim, params) => Number(params.shuffleSeed ?? 7) >= 12,
        progressText: (_sim, params) => {
          const s = clamp(Number(params.shuffleSeed ?? 7), 1, 25);
          const tie = runNeighborTieBreakExperiment(s, 6);
          return `Seed #${s} · first-K=${tie.firstKDriftPa.toFixed(1)} Pa · _vec3_gt=${tie.sortedDriftPa.toFixed(3)} Pa`;
        }
      },
      whyExplanation:
        "You just uncovered a subtle non-physical bug in geometric deep learning pipelines. Whenever symmetric grids place many candidates at equal radius, selection algorithms that rely on input array position leak arbitrary file ordering into message-passing weights; ordering distance ties lexicographically by physical $(x, y, z)$ coordinates eliminates that memory-layout dependence completely.",
      takeaway:
        "Lexicographic `_vec3_gt` coordinate tie-breaking guarantees `0.000 Pa` permutation drift on equidistant turbomachinery shells.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "a \\prec b \\iff (d_a < d_b) \\;\\lor\\; \\bigl(|d_a - d_b| \\le \\varepsilon \\land (x_a, y_a, z_a) <_{\\text{lex}} (x_b, y_b, z_b)\\bigr)",
        note:
          "A strict total order over $(d, x, y, z)$ eliminates the `29` to `199 Pa` Rotor 37 variance caused by `unsorted heap` and `first-K` stopping.",
        citations: ["erwin2025", "abupt2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab19-q1-erwin-scaling",
      title: "Why Erwin Rotates Split Axes Between Layers",
      question:
        "In Erwin's Ball-Tree transformer, local self-attention runs only inside each leaf ball of size $B$. Why does Erwin rotate its spatial split axes on alternating layers instead of keeping one fixed Ball-Tree throughout the entire network?",
      options: [
        "Because rotating the split axes converts the irregular point cloud into a uniform periodic 3D FFT grid",
        "Because two physically adjacent points sitting across a fixed cut line stay isolated in different leaves unless alternating rotated cuts merge them together on the next layer",
        "Because rotating the tree eliminates all cross-ball parent links and lowers total compute to $O(1)$",
        "Because a fixed Ball-Tree cannot store surface CAD coordinates and volume air coordinates in memory at the same time"
      ],
      correctIndex: 1,
      hint: "Picture two air packets one millimeter apart right on opposite sides of a vertical partition line.",
      explanation:
        "A single static spatial partition creates artificial seams where close neighbors land in different leaves. Rotating the split axes on alternating layers merges former boundary neighbors inside shared leaves while parent cross-ball links preserve $O(\\log(N/B))$ global communication."
    },
    {
      id: "lab19-q2-abupt-decoupling",
      title: "Why AB-UPT Decouples Surface and Volume Anchors",
      question:
        "When predicting airflow around a `150 million`-cell 3D aircraft, why does AB-UPT compress surface geometry and volume flow onto $M \\ll N$ separate anchor tokens instead of letting every volume cell attend directly to every surface triangle?",
      options: [
        "Because surface CAD triangles vastly outnumber 3D interior volume cells by a factor of `1,000`",
        "Because pressure is defined only on solid metal faces and vanishes everywhere in the surrounding volume",
        "Because 3D volume cells vastly outnumber surface triangles, so routing through $M \\ll N$ shared anchors keeps arbitrary spatial probe queries linear $O(N M)$",
        "Because anchor tokens eliminate the need to train on any CFD pressure labels"
      ],
      correctIndex: 2,
      hint: "Compare how many cells fill a 3D volume of airspace versus how many triangles cover the 2D skin of a wing.",
      explanation:
        "In 3D aerodynamics, interior volume cells outnumber surface faces by orders of magnitude. Summarizing surface CAD and volume flow onto $M \\ll N$ anchors lets any spatial query attend globally in linear $O(N M)$ time without quadratic $O(N^2)$ attention matrices.",
      presetPatch: { mode: "erwin_abupt", treeArch: "abupt", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 7 },
      visibleLayers: ["abupt_anchors"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q3-lipschitz-meaning",
      title: "Meaning of 1-Lipschitz Stability Under Jitter",
      question:
        "A noisy CAD export shifts a turbine blade corner by $\\|\\delta\\| = 0.02$. What exact worst-case guarantee does the 1-Lipschitz bound $|\\text{sdf}(x; V+\\delta) - \\text{sdf}(x; V)| \\le \\|\\delta\\|$ provide for `sdf_cad`?",
      options: [
        "The signed distance change scales like $1 / \\|\\delta\\| = 50$ right next to the displaced corner",
        "The signed distance function automatically repairs flipped normals and missing triangles in the CAD file",
        "The Sobolev edge-gradient error drops identically to `0.000` regardless of probe height",
        "The change in signed distance at any point $x$ anywhere in the domain can never exceed `0.02`"
      ],
      correctIndex: 3,
      hint: "Plug $\\|\\delta\\| = 0.02$ directly into $|\\Delta\\text{sdf}| \\le \\|\\delta\\|$ and ask whether distance $r$ appears in a denominator.",
      explanation:
        "1-Lipschitz continuity caps input sensitivity at slope `1` everywhere, with no $1/r$ denominator. Moving any vertex by `0.02` shifts the shortest distance to the surface by at most `0.02`, avoiding the near-wall explosion seen in boundary dipole kernels.",
      presetPatch: { mode: "cad_jitter", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.02, sobolevGamma: 0.8, shuffleSeed: 7 },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      hudIndices: [1, 2]
    },
    {
      id: "lab19-q4-vec3-gt-order",
      title: "Eliminating Permutation Drift With Coordinate Tie-Breaking",
      question:
        "You shuffle the vertex order of a structured NASA Rotor 37 compressor mesh and see a neural surrogate's pressure prediction shift by `140 Pa` even though every 3D coordinate is unchanged. What rule fixes this bug completely?",
      options: [
        "Sort candidates by distance first, and whenever $|d_a - d_b| \\le \\varepsilon$, break ties deterministically using lexicographic $(x, y, z)$ physical coordinates (`_vec3_gt`)",
        "Keep the distance-only heap but double the search radius $R$ so every tied shell stays inside the ball",
        "Use a fixed random seed to pick $K$ neighbors from each tied shell during inference",
        "Discard all equidistant neighbors on the tied shell so only strictly closer points enter the stencil"
      ],
      correctIndex: 0,
      hint: "A permutation-invariant selection rule must depend strictly on geometry $(d, x, y, z)$, never on array order.",
      explanation:
        "Reordering a mesh file changes array indices while leaving physical coordinates identical. Breaking equal-distance ties lexicographically by $(x, y, z)$ defines a geometry-only strict total order, locking permutation drift to `0.000 Pa`.",
      presetPatch: { mode: "tie_break", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 13 },
      visibleLayers: ["tie_circle", "tie_cards"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q5-sobolev-gamma",
      title: "Why Sobolev Supervision Matters Near Walls",
      question:
        "A surrogate trained with standard pointwise MSE looks accurate on average pressure, yet predicts wildly oscillating wall shear and drag near a jittered wing surface. How does adding the Sobolev term $\\gamma \\|\\nabla_h u - \\nabla_h u^*\\|_2^2$ with $\\gamma > 0$ address this failure?",
      options: [
        "It replaces the neural network's nonlinear activation functions with linear finite-element basis hats",
        "It penalizes mismatched discrete edge slopes between adjacent nodes, catching jagged high-frequency oscillations that pointwise value averages hide",
        "It forces every Ball-Tree leaf to hold the exact same physical volume near the leading edge",
        "It zeroes out pressure predictions whenever the probe distance drops below the vertex jitter amplitude"
      ],
      correctIndex: 1,
      hint: "Contrast checking values $u_i$ at single points against checking differences $(u_j - u_i)/d_{ij}$ across neighboring edges.",
      explanation:
        "Rapid near-wall oscillations can average to modest pointwise error while severely corrupting spatial derivatives, wall shear, and integrated forces. Sobolev loss explicitly supervises discrete edge gradients $\\nabla_h u$, forcing smooth, physically faithful slopes.",
      presetPatch: { mode: "cad_jitter", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.024, sobolevGamma: 1.2, shuffleSeed: 7 },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      hudIndices: [0, 1, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-19-intro-1",
      slideId: "intro-1-scale-and-bugs",
      title: "Why Full O(N²) Attention Breaks at 150M CFD Cells",
      category: "systems",
      formula:
        "\\text{Mem}_{\\text{Full}} = \\mathcal{O}(N^2) \\xrightarrow{N=1.5\\times 10^8} 2.25\\times 10^{16}\\text{ pairs}, \\qquad \\text{Erwin} = \\mathcal{O}(N B \\log N)",
      markdown:
        "Dense self-attention materializes or streams $N^2$ token interactions; even with FlashAttention tiling, $N = 1.5 \\times 10^8$ cells requires $\\sim 10^{16}$ pairwise dot products per layer. `Erwin` [@erwin2025] replaces global all-to-all comparisons with balanced Ball-Tree partitioning of leaf size $B$, keeping each leaf attention block tiny ($B \\times B$) and cache-resident on GPU SRAM while recursively pooling parent balls to preserve global aerodynamic coupling.",
      citations: ["erwin2025", "dao2022flashattn"]
    },
    {
      id: "dd-19-intro-2",
      slideId: "intro-2-erwin-rot",
      title: "Rotated Ball-Tree Splits vs. Low-Rank Slice Routers",
      category: "architecture",
      formula:
        "\\text{Receptive Field Depth} = \\lceil \\log_2(N/B) \\rceil, \\qquad \\mathbf{x}' = R(\\theta_\\ell)\\mathbf{x}",
      markdown:
        "A static $k$-d or Ball-Tree creates permanent cut boundaries where geometrically adjacent points never share a leaf. `Erwin` [@erwin2025] applies layer-dependent orthogonal rotations $R(\\theta_\\ell)$ before partitioning so boundary neighbors merge on alternating layers, reaching global communication in $O(\\log(N/B))$ hops. By contrast, `FLARE` [@flare2025] and `GeoTransolver` [@geotransolver2025] project all $N$ points onto $M$ learned physical slices in $O(N M)$ time without building trees, trading local spatial crispness for uniform matrix-multiply throughput.",
      citations: ["erwin2025", "flare2025", "geotransolver2025"]
    },
    {
      id: "dd-19-intro-3",
      slideId: "intro-3-abupt",
      title: "AB-UPT Anchored Branched Conditioning for 3D Aerodynamics",
      category: "architecture",
      formula:
        "H_{\\text{anc}} = \\text{CrossAttn}(A_{\\text{surf}} \\cup A_{\\text{vol}},\\, X_{\\text{mesh}}), \\qquad \\hat{u}(\\mathbf{x}_q) = \\text{Decode}(\\mathbf{x}_q, H_{\\text{anc}})",
      markdown:
        "In 3D external aerodynamics (such as DrivAerML or aircraft wings), volume mesh nodes outnumber surface CAD triangles by $10^2\\times$ to $10^3\\times$. `AB-UPT` [@abupt2025] encodes surface geometry and volumetric flow onto dedicated surface and volume anchor tokens ($M \\ll N$), processes global physics inside the compact $M$-token latent space, and decodes arbitrary continuous queries $\\mathbf{x}_q$ via cross-attention. Decoupling encoding from querying lets one trained model infer surface pressure, wall shear, and off-body wake probes on demand.",
      citations: ["abupt2025"]
    },
    {
      id: "dd-19-intro-4",
      slideId: "intro-4-cad-sdf",
      title: "Triangle-Inequality Proof of 1-Lipschitz sdf_cad Stability",
      category: "theory",
      formula:
        "\\bigl|\\inf_{y \\in S'} \\|x - y\\|_2 - \\inf_{y \\in S} \\|x - y\\|_2\\bigr| \\le d_H(S, S') \\le \\max_k \\|\\delta_k\\|_2",
      markdown:
        "Let $S$ be the clean CAD surface and $S'$ the jittered tessellation with Hausdorff distance $d_H(S, S') \\le \\|\\delta\\|_\\infty$. By the triangle inequality, Euclidean distance to a closed set is strictly $1$-Lipschitz under both query shifts and surface perturbations. In contrast, 2D boundary-integral dipole potentials in `GLOBE` [@globe2025] evaluate $(\\mathbf{r}\\cdot\\mathbf{n})/(2\\pi r^2)$, whose sensitivity scales as $O(1/r^2)$ when a jittered panel normal tilts near $r \\to 0$.",
      citations: ["globe2025"]
    },
    {
      id: "dd-19-intro-5",
      slideId: "intro-5-sobolev",
      title: "Discrete Finite-Volume Sobolev Supervision on Unstructured Meshes",
      category: "theory",
      formula:
        "\\mathcal{L}_{\\text{Sob}}(u, u^*) = \\|u - u^*\\|_2^2 + \\gamma \\sum_{(i,j)\\in \\mathcal{E}} w_{ij}\\left(\\frac{u_j - u_i}{d_{ij}} - \\frac{u^*_j - u^*_i}{d_{ij}}\\right)^2",
      markdown:
        "Standard $L^2$ training allows high-frequency near-wall jitter noise whose amplitude is small yet whose spatial gradient ruins wall shear stress $\\tau_w = \\mu\\,\\partial u_t/\\partial n$ and pressure-gradient drag. Sobolev training [@czarnecki2017] augments value regression with derivative matching; on unstructured CFD meshes, approximating derivatives via discrete edge differences $(u_j - u_i)/d_{ij}$ exposes dipole spikes immediately and stabilizes boundary-layer gradients.",
      citations: ["czarnecki2017", "globe2025"]
    },
    {
      id: "dd-19-intro-6",
      slideId: "intro-6-tiebreak",
      title: "Strict Total Orders for Permutation-Invariant Stencils",
      category: "systems",
      formula:
        "a \\prec b \\iff (d_a < d_b) \\;\\lor\\; \\bigl(|d_a - d_b| \\le \\varepsilon \\land (x_a, y_a, z_a) <_{\\text{lex}} (x_b, y_b, z_b)\\bigr)",
      markdown:
        "Structured turbomachinery grids (like NASA Rotor 37) and Cartesian octrees place many vertices at mathematically equal Euclidean distance $r$ from a query node. Without a deterministic tie-breaker, parallel GPU radius queries (`first-K` or unsorted heaps) depend on thread race schedules and mesh file ordering, creating `29` to `199 Pa` of artificial variance. Lexicographic coordinate comparison (`_vec3_gt`) defines a geometry-only strict total order, guaranteeing exact permutation invariance across repartitioned meshes.",
      citations: ["erwin2025", "abupt2025"]
    },
    {
      id: "dd-19-step-1",
      slideId: "erwin-ball-tree",
      title: "Leaf Size B Tradeoff: GPU Tensor-Core Occupancy vs. Tree Depth",
      category: "systems",
      formula:
        "\\text{Cost}(B) = c_1 N B + c_2 N \\log_2(N / B)",
      markdown:
        "Choosing Ball-Tree leaf size $B$ in `Erwin` [@erwin2025] balances two competing hardware costs. Very small $B$ minimizes per-leaf flops ($O(NB)$) but increases tree depth $\\log_2(N/B)$ and under-utilizes GPU warp/tensor-core tiles; overly large $B$ flattens the tree yet pushes local attention back toward quadratic cost inside each leaf. Pairing moderate $B$ (`16` to `64` in 3D) with rotated cross-ball coarsening yields high arithmetic intensity alongside global receptive field.",
      citations: ["erwin2025", "flare2025"]
    },
    {
      id: "dd-19-bridge-2",
      slideId: "bridge-erwin-to-abupt",
      title: "Comparing Tree Hierarchy (Erwin) vs. Anchor Bottleneck (AB-UPT)",
      category: "architecture",
      formula:
        "\\text{Erwin}: \\mathcal{O}(N B \\log N) \\quad \\text{vs.} \\quad \\text{AB-UPT}: \\mathcal{O}(N M + M^2)",
      markdown:
        "Both `Erwin` [@erwin2025] and `AB-UPT` [@abupt2025] break the $O(N^2)$ barrier, yet they make distinct inductive-bias tradeoffs. Erwin preserves explicit multi-scale spatial locality at every point via nested balls, making it natural for sharp local shocks or fine boundary layers. AB-UPT introduces an explicit $M$-token global bottleneck separating surface CAD geometry from volumetric probes, excelling when engineers want fast arbitrary-coordinate field queries across decoupled surface and volume meshes.",
      citations: ["erwin2025", "abupt2025"]
    },
    {
      id: "dd-19-step-2",
      slideId: "abupt-anchors",
      title: "Anchor Count M: Expressive Capacity vs. Linear Query Latency",
      category: "architecture",
      formula:
        "\\alpha_m(\\mathbf{x}_q) = \\frac{\\exp(q(\\mathbf{x}_q)^\\top k_m / \\sqrt{d})}{\\sum_{j=1}^M \\exp(q(\\mathbf{x}_q)^\\top k_j / \\sqrt{d})}, \\quad \\hat{p}(\\mathbf{x}_q) = \\sum_{m=1}^M \\alpha_m(\\mathbf{x}_q) v_m",
      markdown:
        "In `AB-UPT` [@abupt2025], anchor tokens act as learned global basis functions over the aerodynamic domain. If $M$ is too small, cross-attention over-smooths suction peaks and wake shear layers; increasing $M$ sharpens spatial resolution while keeping per-query decoding strictly linear in $M$ and independent of the total mesh size $N$ once anchor embeddings $h_m$ are cached. This lets interactive aerodynamic design loops re-query thousands of probes in milliseconds.",
      citations: ["abupt2025", "geotransolver2025"]
    },
    {
      id: "dd-19-bridge-3",
      slideId: "bridge-trees-to-jitter",
      title: "Why Boundary-Integral Kernels Break on Dirty CAD Exports",
      category: "theory",
      formula:
        "K_{\\text{dipole}}(\\mathbf{x}, \\mathbf{y}) = \\frac{(\\mathbf{x} - \\mathbf{y}) \\cdot \\mathbf{n}_y}{2\\pi \\|\\mathbf{x} - \\mathbf{y}\\|_2^2} = \\mathcal{O}\\!\\left(\\frac{1}{r}\\right)",
      markdown:
        "Exact Green's-function dipole representations (`GLOBE` [@globe2025]) satisfy the Laplace equation analytically in unbounded exterior flow, which is mathematically elegant on smooth analytic wings. However, industrial CAD tessellations contain tiny vertex jitter $\\delta$ and facet-normal discontinuities. Because the dipole kernel scales as $1/r$ and depends directly on local panel normal $\\mathbf{n}_y$, sub-millimeter facet tilts create large artificial oscillations inside the viscous sublayer.",
      citations: ["globe2025"]
    },
    {
      id: "dd-19-step-3",
      slideId: "cad-jitter-sobolev",
      title: "Combining Lipschitz-1 sdf_cad Inputs With Sobolev Loss",
      category: "theory",
      formula:
        "|\\nabla \\text{sdf}(x)| = 1 \\text{ a.e.}, \\qquad \\text{Ratio} = \\frac{\\mathcal{L}_{\\text{Sob}}(\\text{GLOBE})}{\\mathcal{L}_{\\text{Sob}}(\\text{sdf}_{\\text{cad}})}",
      markdown:
        "Euclidean signed distance satisfies the Eikonal equation $|\\nabla \\text{sdf}(x)| = 1$ almost everywhere, bounding both value sensitivity and gradient magnitude under CAD vertex perturbations. Pairing `sdf_cad` geometric features with discrete Sobolev edge-gradient training [@czarnecki2017] ensures that neural operators learn calm, physically accurate wall pressure gradients rather than fitting brittle near-wall dipole singularities [@globe2025].",
      citations: ["globe2025", "czarnecki2017"]
    },
    {
      id: "dd-19-bridge-4",
      slideId: "bridge-jitter-to-tiebreak",
      title: "How Mesh Partitioning Triggers Equidistant Stencil Drift",
      category: "systems",
      formula:
        "\\Delta p_{\\text{perm}} = \\max_{\\pi \\in S_N} \\bigl|\\hat{p}(\\pi(X)) - \\hat{p}(X)\\bigr|",
      markdown:
        "In distributed multi-GPU CFD inference, domain decomposition tools (such as METIS) re-index mesh vertices arbitrarily across ranks. Any geometric layer whose $k$-NN or radius-graph builder truncates an equidistant shell based on raw array index violates permutation equivariance ($\\Delta p_{\\text{perm}} > 0$). On symmetric turbomachinery blades like NASA Rotor 37, this single kernel detail produces tens to hundreds of Pascals of unphysical scatter between identical physical geometries.",
      citations: ["erwin2025", "abupt2025"]
    },
    {
      id: "dd-19-step-4",
      slideId: "vec3-gt-tiebreak",
      title: "Implementing Epsilon-Tolerant _vec3_gt in GPU Neighbor Heaps",
      category: "systems",
      formula:
        "\\text{key}(i) = \\bigl(\\lfloor d_i / \\varepsilon \\rfloor,\\; x_i,\\; y_i,\\; z_i\\bigr), \\qquad \\Delta p_{\\text{perm}} = 0.000\\text{ Pa}",
      markdown:
        "Floating-point distances computed in different summation orders can differ by $1\\text{ ULP}$ ($\\sim 10^{-7}$ in `fp32`), turning exact geometric ties into pseudo-random winners. A production-grade `_vec3_gt` comparator treats pairs with $|d_a - d_b| \\le \\varepsilon$ as tied and falls back deterministically to lexicographic $(x, y, z)$ coordinates inside the GPU max-heap replacement test, restoring bit-reproducible stencils and exact `0.000 Pa` permutation invariance with negligible overhead.",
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
