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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Erwin, AB-UPT & CAD",
      body: "Imagine trying to predict air pressure at every tiny patch of a full passenger jet. An industrial **Computational Fluid Dynamics (CFD)** mesh around a real aircraft easily holds `150 million` 3D points. In this lab, you will explore two frontier sub-quadratic architectures built for that scale, and uncover two silent near-wall geometry bugs that break even linear-scaling models.",
      callout: "Hierarchical Ball-Tree attention (Erwin), AB-UPT anchor routing, Lipschitz-1 sdf_cad vs singular GLOBE dipoles, Sobolev loss, and _vec3_gt tie-breaks.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-scale-and-bugs",
      kicker: "Sub-Quadratic Attention",
      title: "Scaling From Small 2D Wings to 150M-Cell Aircraft",
      body: "Standard all-pairs transformer attention compares every point against every other point, costing $O(N^2)$ work for $N$ points and blowing past any supercomputer's memory. On screen right now is a `128`-point cloud around a wing cross-section. Larger dots sit on the solid wing **surface**, and smaller dots float in the surrounding **volume** of air.\n\n**Erwin** breaks the $O(N^2)$ barrier by grouping nearby points into colored circular neighborhoods called **Ball-Tree leaves**, each holding $B$ points. Fast local attention runs inside each colored leaf, while dashed purple **cross-ball links** connect coarsened parent balls so distant wing regions still exchange pressure waves. Next, we see why those tree cuts must rotate between layers.",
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
      body: "Slide 1 grouped nearby air points into colored Ball-Tree leaves so attention stays fast. Yet any fixed space-partitioning cut creates an immediate snag: two air packets sitting a millimeter apart on opposite sides of a cut land in different leaves. Local attention never lets them compare pressure directly, carving artificial seams across smooth airflow.\n\n**Erwin** erases those seams by rotating coordinates $\\mathbf{x}' = R(\\theta)\\mathbf{x}$ by a fresh angle $\\theta$ before rebuilding the tree on alternating layers, merging former border neighbors inside the same leaf. Paired with hierarchical parent-ball pooling, every point reaches the entire wing in $O(\\log(N/B))$ hops at $O(N B \\log N)$ total compute. Quick gut check: doubling leaf size $B$ cuts the number of leaves in half and trims tree depth by `1`.\n\nMeanwhile, low-rank slice routers like `FLARE` and `GeoTransolver` reach $O(N M)$ scaling by projecting all $N$ points onto $M$ learned physical slices. Next, we meet a second frontier architecture built for the huge imbalance between wing skin triangles and surrounding air cells.",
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
      body: "Slides 1 and 2 grouped all points into one shared Ball-Tree, treating metal wing skin and open air identically. In a real 3D aircraft simulation, interior air cells outnumber skin triangles by hundreds to one. Letting every air cell attend directly to every surface triangle is still far too slow, yet ignoring fine wing curvature destroys lift and drag.\n\n**AB-UPT** (*Anchored Branched Universal Physics Transformer*) splits the problem into two specialized branches. First, it summarizes the wing's **Computer-Aided Design (CAD)** shape onto orange **surface anchors** and the surrounding flow onto purple **volume anchors**, using $M$ total anchor embeddings $h_m$ with $M \\ll N$.\n\nTo predict pressure $\\hat{p}$ (in kilopascals, `kPa`) at any query probe $\\mathbf{x}_q$, it blends those anchors via $\\hat{p}(\\mathbf{x}_q) = \\sum_{m=1}^{M} \\alpha_m(\\mathbf{x}_q)\\,h_m$, where beam thickness shows attention weight $\\alpha_m(\\mathbf{x}_q)$. That routing stays linear at $O(N M)$, yet even linear-scaling operators face two silent mesh bugs, starting with noisy CAD vertices next.",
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
      body: "Fast architectures from Slides 1 through 3 only work well if their geometric inputs survive messy real-world files. When engineers export a wing from CAD software into triangles, rounding nudges vertices by tiny offsets called **vertex jitter** $\\delta$ (orange dots shifted off the dashed clean wing). This jitter is a **CAD translation artifact**, never a real bump on the airplane, yet it wrecks singular boundary-integral features.\n\nMethods like **GLOBE** evaluate 2D dipoles $(\\mathbf{r} \\cdot \\mathbf{n}) / (2\\pi r^2)$ using displacement $\\mathbf{r}$ and panel normal $\\mathbf{n}$, which scale as $1/r$. Quick gut check: cut probe distance $r$ in half right next to a tilted panel, and the numerical spike doubles, exploding as $r \\to 0$!\n\nBy contrast, a **Signed Distance Function** (`sdf_cad`) measures shortest straight-line distance to the CAD skin (positive in air, negative inside the wing, shown by the green circle touching the closest wall). Because Euclidean distance is **1-Lipschitz**, shifting any vertex by $\\|\\delta\\|$ moves `sdf_cad` by at most $\\|\\delta\\|$ ($|\\Delta\\text{sdf}| \\le \\|\\delta\\|$). Next, we measure how severely near-wall spikes corrupt aerodynamic slopes.",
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
      body: "Slide 4 showed why $1/r$ dipole features spike near jittered CAD corners while `sdf_cad` stays calm. Even when average pressure error across a wing looks small, real wall drag and separation depend on **spatial gradients**: how steeply pressure and velocity change between neighboring wall points.\n\nThe bottom chart slices horizontally across the near-wall zone ($x \\in [-0.3, 0.3]$), comparing predicted fields $u$ against clean truth $u^*$. Plain MSE checks only value error $\\|u - u^*\\|_2^2$, hiding jagged high-frequency wiggles. **Sobolev loss** $\\mathcal{L}_{\\text{Sob}} = \\|u - u^*\\|_2^2 + \\gamma\\|\\nabla_h u - \\nabla_h u^*\\|_2^2$ adds a penalty weighted by $\\gamma$ on discrete edge slopes $\\nabla_h u = (u_j - u_i)/d_{ij}$ across neighbor spacing $d_{ij}$. Quick gut check: setting $\\gamma = 0$ falls back to plain MSE, while $\\gamma > 0$ catches jagged slopes immediately.\n\nOn screen, the red $1/r$ dipole curve thrashes violently in slope and inflates the **Sobolev Ratio**, while green `sdf_cad` stays smooth. Next, we uncover a second silent bug that breaks even geometrically perfect meshes.",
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
      body: "Even on a clean CAD mesh with zero vertex jitter, a second purely **software artifact** can silently shift neural predictions by hundreds of Pascals. Structured turbomachinery grids like **NASA Rotor 37** (a classic transonic compressor blade) place `12` or more neighbors at the exact same radius $r = 0.14$ on the dashed purple **tie shell** inside the gray $R = 0.28$ search ball. Real airflow never depends on the order vertices are listed in a file, a symmetry called **permutation invariance**.\n\nWhen a neighbor kernel picks only $K$ points from that equidistant ring, naive `first-K` scans (red rings) and distance-only `unsorted heap` kernels grab whichever tied points appear first in memory. Simply shuffling the vertex array causes `29` to `199 Pa` of artificial pressure drift!\n\nHow do we guarantee identical neighbors across every shuffle? Whenever two distances tie ($|d_a - d_b| \\le \\varepsilon$), we break ties lexicographically by physical coordinates $(x, y, z) <_{\\text{lex}}$ (written `_vec3_gt`). That geometry-only **strict total order** locks green arrows onto the exact same physical points with `0.000 Pa` drift. Next, you put all three frontier mechanisms to the test.",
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
      body: "On screen, Erwin partitions the `128`-point wing cloud into `16` colored **Ball-Tree leaves** of size $B = 8$ at tree depth `4` and split orientation $\\theta = 30^\\circ$, with dashed purple **cross-ball links** routing signals across coarsened parent balls.\n\nA teammate inspects this hierarchy and claims that once points are placed around the wing, both the tree's hierarchical depth and which border points share a local attention leaf are fixed geometric invariants of the point cloud. Put that claim to the test by exploring whether you can reach a shallower hierarchical depth or substantially rewire the cut boundaries across the wing.",
      tryPrompt:
        "Falsify the static-hierarchy claim by reaching a Ball-Tree configuration with shallower tree depth or substantially rewired cross-ball cut boundaries.",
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
          "Falsify the static-partition claim by achieving a shallower Ball-Tree hierarchy or a substantially rewired cross-ball split orientation.",
        hint: "In a balanced binary Ball-Tree over $N$ points with leaf capacity $B$, how does tree depth $\\lceil \\log_2(N/B) \\rceil$ respond to $B$, and what happens to points straddling a cut when split orientation $\\theta$ changes?",
        check: (sim, params) =>
          Number(params.leafSize ?? 8) >= 14 || Math.abs(sim.rotAngleRad - Math.PI / 6) >= 0.35,
        progressText: (sim, params) => {
          const leafSize = clamp(Number(params.leafSize ?? 8), 4, 24);
          const bt = runBallTreePartition(sim.cloud, leafSize, sim.rotAngleRad);
          return `Leaf B=${bt.leafSize} · ${bt.leaves.length} balls · Depth ${bt.maxDepth} · θ=${Math.round((sim.rotAngleRad * 180) / Math.PI)}°`;
        }
      },
      whyExplanation:
        "You just refuted the static-hierarchy claim by exercising both architectural levers of Erwin. Enlarging leaf size $B$ reduces leaf count as $N/B$ and shortens communication depth as $\\lceil \\log_2(N/B) \\rceil$, trading slightly heavier $O(NB)$ local blocks for higher GPU tensor-core occupancy, while rotating the split plane $\\theta$ shifts cut boundaries so alternating layers merge separated neighbors without ever forming an $O(N^2)$ attention matrix.",
      takeaway:
        "Erwin cuts quadratic attention to $O(N B \\log N)$ by tuning leaf capacity $B$ against tree depth and rotating split axes between layers to erase cut seams.",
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
          body: "Step 1 kept attention fast by organizing every point into one recursive Ball-Tree. In industrial 3D aircraft aerodynamics, however, geometry and fluid play very different roles: thousands of CAD surface triangles define the solid wing, while tens of millions of volume cells fill the surrounding airspace.\n\n**AB-UPT** decouples those two jobs cleanly by condensing wing shape onto orange **surface anchors** and surrounding flow onto purple **volume anchors**, using $M$ total anchor tokens ($M \\ll N$). Any query probe $\\mathbf{x}_q$ then evaluates pressure $\\hat{p}(\\mathbf{x}_q) = \\sum_{m=1}^{M} \\alpha_m(\\mathbf{x}_q) h_m$ in linear $O(N M)$ time. Next, you will test whether a tiny anchor bottleneck can faithfully cover both the leading edge and trailing wake.",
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
      body: "Right now, AB-UPT starts with only $M = 8$ sparse anchors split across the wing skin and surrounding airspace, with colored beams showing attention weights $\\alpha_m(\\mathbf{x}_q)$ feeding predicted pressure $\\hat{p}$ in `kPa` at the **Query Probe**.\n\nAn engineer argues that because AB-UPT already runs in linear $O(N M)$ time, keeping the bottleneck tiny at $M = 8$ captures sharp leading-edge suction and trailing-wake gradients with zero loss of spatial coverage. Probe around the leading edge and wake to audit that claim, then find an anchor regime that wraps both the airfoil skin and wake densely while staying in linear $O(N M)$ routing.",
      tryPrompt:
        "Test the minimal-anchor claim by moving the **Query Probe** around the wing and reaching an anchor regime with dense surface and volume coverage around the airfoil and wake.",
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
          "Achieve dense surface and volume anchor coverage around both the airfoil skin and surrounding wake while staying in linear $O(N M)$ routing.",
        hint: "When only $M = 8$ tokens must summarize both the curved wing skin and the entire wake, how does the spatial resolution of $\\hat{p}(\\mathbf{x}_q) = \\sum_{m=1}^{M} \\alpha_m(\\mathbf{x}_q) h_m$ respond as anchor count $M$ changes?",
        check: (_sim, params) => Number(params.nAnchors ?? 8) >= 20,
        progressText: (sim, params) => {
          const m = clamp(Number(params.nAnchors ?? 8), 4, 32);
          const ab = runAbUptRouting(sim.cloud, sim.qx, sim.qy, m);
          return `Anchors M = ${m} · p̂ = ${(ab.probePressureEstimate / 1000).toFixed(2)} kPa`;
        }
      },
      whyExplanation:
        "You just expanded the expressive rank of AB-UPT's latent bottleneck without returning to $O(N^2)$ attention. Dedicating richer orange surface tokens and purple volume tokens resolves local suction peaks and wake shear gradients via cross-attention beams $\\alpha_m(\\mathbf{x}_q)$; the engineering tradeoff is that anchor-to-anchor latent self-attention scales as $O(M^2)$ alongside $O(N M)$ query decoding, so production models keep $M$ large enough for aerodynamic fidelity while still $M \\ll N$.",
      takeaway:
        "AB-UPT decouples surface geometry encoding from volume field evaluation by routing through $M$ anchor tokens in $O(N M + M^2)$ time.",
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
          body: "Steps 1 and 2 showed how Erwin and AB-UPT scale attention to `150 million` mesh points. Now we switch from architecture scaling to geometry hygiene, because real CAD exports often wiggle surface vertices by tiny numerical jitter $\\delta$ (a file-export artifact, not real surface roughness).\n\nBoundary-integral dipole operators like **GLOBE** divide by wall distance $r$, whereas Euclidean signed distance `sdf_cad` measures shortest distance to the skin, and **Sobolev loss** ($\\|u - u^*\\|_2^2 + \\gamma\\|\\nabla_h u - \\nabla_h u^*\\|_2^2$) penalizes discrete edge-gradient error alongside value error. Next, you will probe close to a jittered wing facet to test how sharply both geometric encodings react.",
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
      body: "On screen, orange dots mark the jittered CAD skin nudged off the dashed clean wing by amplitude $\\|\\delta\\|$, while the green circle around the **Near-Wall Probe** shows Euclidean wall distance $|\\text{sdf}_{\\text{cad}}|$ and the bottom slice compares red GLOBE dipole error against green `sdf_cad` error.\n\nA simulation engineer sees that tessellation jitter $\\|\\delta\\|$ is only a couple of percent of chord length and argues that such microscopic vertex wobble must produce an equally tiny perturbation in *every* smooth near-wall feature, including a 2D boundary dipole. Probe close to a jittered vertex while varying CAD jitter and Sobolev slope weight $\\gamma$ to test that claim, then diagnose what mathematically separates the red and green error curves.",
      tryPrompt:
        "Test the small-jitter claim by dragging the **Near-Wall Probe** close to a jittered vertex across different jitter amplitudes and Sobolev weights, then complete the diagnostic check.",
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
          "A CAD export shifts one panel vertex by $\\|\\delta\\| = 1\\text{ mm}$, slightly tilting its panel normal. A colleague claims that halving a near-wall probe's distance $r$ to that tilted panel will double the error in both `sdf_cad` and a 2D boundary dipole kernel. What is the flaw in their claim?",
        options: [
          "By the triangle inequality, `sdf_cad` is strictly 1-Lipschitz ($|\\Delta\\text{sdf}| \\le 1\\text{ mm}$ regardless of $r$), whereas the 2D dipole kernel $(\\mathbf{r}\\cdot\\mathbf{n})/(2\\pi r^2)$ scales as $1/r$ and diverges as $r \\to 0$",
          "Both `sdf_cad` and the 2D dipole kernel remain bounded by $1\\text{ mm}$ because panel normals are unit vectors",
          "Halving $r$ doubles `sdf_cad` error while leaving the 2D dipole kernel invariant to normal tilt",
          "The signed distance function automatically snaps jittered CAD vertices back onto the analytic wing curve before computing distance"
        ],
        correctIndex: 0,
        hint: "Does distance $r$ appear in the denominator of the 1-Lipschitz bound $|\\Delta\\text{sdf}| \\le \\|\\delta\\|$, or only in the dipole kernel $(\\mathbf{r}\\cdot\\mathbf{n})/(2\\pi r^2)$?",
        explanation:
          "By the triangle inequality, shifting any surface vertex by $\\delta$ changes shortest Euclidean distance by at most $\\|\\delta\\|_2 = 1\\text{ mm}$ at *every* height $r$, so halving $r$ never amplifies `sdf_cad` error. By contrast, a 2D dipole kernel divides tilted normal projections by $r^2$ (scaling as $1/r$ in value and $1/r^2$ in slope), so halving $r$ amplifies near-wall spikes dramatically."
      },
      whyExplanation:
        "You just refuted the small-jitter assumption for boundary-integral encodings. Tiny vertex offsets tilt discrete facet normals and get multiplied by an unbounded $1/r$ singularity right inside the boundary layer where wall shear depends on spatial slopes, inflating Sobolev edge-gradient error by orders of magnitude. Euclidean `sdf_cad` caps sensitivity at slope one everywhere via the triangle inequality; the honest tradeoff is that exact dipoles satisfy Laplace analytically in smooth unbounded flow, whereas `sdf_cad` relies on the network to learn the PDE operator from data.",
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
          body: "Step 3 protected near-wall predictions from CAD vertex jitter. Now look at a second silent production bug that hits even geometrically perfect structured meshes such as **NASA Rotor 37** (a benchmark transonic compressor blade). Because structured grids repeat symmetrically, `12` or more points often sit at the exact same radius $r = 0.14$ on the dashed purple **tie shell** inside the gray $R = 0.28$ search ball.\n\nWhenever a mesh is partitioned across GPUs or re-exported, its vertex array order changes while every physical $(x, y, z)$ coordinate stays identical. Next, you will stress-test vertex permutations on this equidistant ring to test which neighbor-selection kernels preserve true **permutation invariance**.",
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
      body: "On screen, the center query point searches inside the gray ball while `12` equidistant neighbors sit on the dashed purple $r = 0.14$ tie shell at starting vertex permutation `#7`. Re-exporting or partitioning a mesh changes the array order of those identical 3D points without moving the physical blade.\n\nA systems engineer argues that because every point on the dashed purple shell shares the exact same Euclidean distance $r = 0.14$, any distance-based heap (`unsorted heap`) is already permutation-invariant and only naive `first-K` scans leak file order. Stress-test that claim across fresh high-index vertex permutations (and optional rotations of the **Tie Shell** handle) while comparing all three pressure-drift readouts.",
      tryPrompt:
        "Falsify the distance-only-heap claim by testing fresh high-index vertex permutations (and optional shell rotations) and comparing pressure drift across `first-K`, `unsorted heap`, and `_vec3_gt`.",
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
          "Audit a high-index mesh vertex permutation to compare pressure drift between array-order selectors and canonical coordinate tie-breaking.",
        hint: "When 12 candidate points all sit at the exact same radius $r = 0.14$, what breaks ties inside a distance-only `unsorted heap` when the vertex array order changes?",
        check: (_sim, params) => Number(params.shuffleSeed ?? 7) >= 12,
        progressText: (_sim, params) => {
          const s = clamp(Number(params.shuffleSeed ?? 7), 1, 25);
          const tie = runNeighborTieBreakExperiment(s, 6);
          return `Seed #${s} · first-K=${tie.firstKDriftPa.toFixed(1)} Pa · _vec3_gt=${tie.sortedDriftPa.toFixed(3)} Pa`;
        }
      },
      whyExplanation:
        "You just refuted the distance-only-heap claim. Because `unsorted heap` only compares scalar distance $d$, all `12` equidistant shell candidates tie and whichever $K$ points enter the heap first win, leaking arbitrary mesh file order into message-passing stencils (`29` to `199 Pa` drift on Rotor 37). Lexicographic coordinate tie-breaking (`_vec3_gt`) defines a geometry-only strict total order over $(d, x, y, z)$ with `0.000 Pa` drift; in production `fp32` GPU kernels, this requires an $\\varepsilon$-tolerance bucket so `1`-ULP floating-point rounding jitter cannot break exact geometric ties.",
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
      title: "Leaf Size Doubling vs. Rotated Split Axes",
      question:
        "A teammate doubles Erwin's Ball-Tree leaf size from $B = 8$ to $B = 16$ on a fixed $N$-point cloud and claims that wider leaves remove any need to rotate split axes between layers. What is the flaw in their claim, and how does tree depth $\\lceil \\log_2(N/B) \\rceil$ change?",
      options: [
        "Doubling $B$ cuts tree depth in half and eliminates all spatial cut boundaries across the entire wing",
        "Doubling $B$ lowers tree depth by only `1` level, and any static partition still leaves pairs of millimeter-close points stranded across fixed cut lines unless alternating layers rotate split axes",
        "Doubling $B$ increases tree depth by `1` level and forces attention complexity back to $O(N^2)$",
        "Rotating split axes only changes tree depth and has zero effect on which neighbors share a leaf"
      ],
      correctIndex: 1,
      hint: "What is $\\log_2(N/16) - \\log_2(N/8)$, and what happens to two adjacent air packets sitting on opposite sides of a fixed cut boundary even when each leaf holds `16` points?",
      explanation:
        "Since $\\log_2(N/16) = \\log_2(N/8) - 1$, doubling $B$ trims tree depth by just one hop. Regardless of how wide each leaf is, any single static spatial partition creates hard cut boundaries separating physically adjacent points; rotating split axes on alternating layers is what merges cross-cut neighbors."
    },
    {
      id: "lab19-q2-abupt-decoupling",
      title: "AB-UPT Query Scaling at 150M Cells",
      question:
        "Suppose an aircraft mesh has $N = 10^8$ volume cells and AB-UPT uses $M = 256$ cached surface and volume anchors. If you double the number of evaluation points $N$ while keeping $M$ fixed, how do dense all-pairs attention cost $O(N^2)$ and AB-UPT decoding cost $O(N M)$ each scale?",
      options: [
        "Both dense attention and AB-UPT decoding quadruple (`4x`) because every new cell attends to every other cell",
        "Dense attention doubles (`2x`) while AB-UPT decoding stays constant (`1x`) independent of $N$",
        "Dense attention quadruples (`4x`), whereas AB-UPT decoding merely doubles (`2x`) because every query attends only to the fixed $M$ anchors",
        "AB-UPT decoding scales as $O(N \\cdot M^2)$, making it slower than dense attention whenever $M > 16$"
      ],
      correctIndex: 2,
      hint: "Substitute $2N$ into $N^2$ and into $N M$ with $M = 256$ held constant; which ratio equals `4` and which equals `2`?",
      explanation:
        "Replacing $N$ with $2N$ multiplies quadratic attention $(2N)^2 = 4N^2$ by four, whereas linear anchor decoding $(2N)M = 2NM$ only doubles. Decoupling geometry and volume onto $M \\ll N$ anchors keeps arbitrary spatial probing strictly linear in query count."
      ,
      presetPatch: { mode: "erwin_abupt", treeArch: "abupt", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 7 },
      visibleLayers: ["abupt_anchors"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q3-lipschitz-meaning",
      title: "Worst-Case Guarantee of 1-Lipschitz Distance",
      question:
        "A noisy CAD export shifts a turbine blade corner by $\\|\\delta\\|_2 = 0.02\\text{ m}$. A probe sits extremely close to that corner at distance $r = 0.001\\text{ m}$. What exact worst-case change can `sdf_cad` experience at that probe?",
      options: [
        "Its change scales as $\\|\\delta\\|_2 / r = 20\\text{ m}$ because the probe sits `20x` closer than the vertex shift",
        "Its change scales as $\\|\\delta\\|_2 / r^2 = 20{,}000\\text{ m}$ due to the near-wall boundary singularity",
        "Its change drops identically to `0.000 m` because signed distance ignores single-vertex shifts",
        "Its change can never exceed `0.02 m` anywhere in space, regardless of how tiny $r$ becomes"
      ],
      correctIndex: 3,
      hint: "In the triangle-inequality bound $|\\text{sdf}(x; V+\\delta) - \\text{sdf}(x; V)| \\le \\|\\delta\\|_2$ with $\\|\\delta\\|_2 = 0.02\\text{ m}$, does probe height $r = 0.001\\text{ m}$ enter the right-hand side?",
      explanation:
        "Because Euclidean distance to a closed surface is strictly 1-Lipschitz under Hausdorff perturbations ($|\\Delta\\text{sdf}| \\le d_H(S, S') \\le \\|\\delta\\|_2$), moving any vertex by `0.02 m` shifts `sdf_cad` by at most `0.02 m` even at $r = 0.001\\text{ m}$, with zero $1/r$ blowup.",
      presetPatch: { mode: "cad_jitter", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.02, sobolevGamma: 0.8, shuffleSeed: 7 },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      hudIndices: [1, 2]
    },
    {
      id: "lab19-q4-vec3-gt-order",
      title: "Fixing Equidistant Shell Permutation Drift",
      question:
        "After repartitioning a NASA Rotor 37 compressor mesh across GPUs, all 3D coordinates are unchanged yet a distance-only max-heap neighbor kernel shifts predicted blade pressure by `140 Pa`. Why did the distance-only heap fail, and what guarantees `0.000 Pa` drift?",
      options: [
        "Symmetric grid shells have exact distance ties whose heap winners depend on input array order; breaking ties ($|d_a - d_b| \\le \\varepsilon$) lexicographically by physical $(x, y, z)$ coordinates (`_vec3_gt`) restores a geometry-only total order",
        "Distance-only heaps sort in descending order by mistake; switching to a min-heap without coordinate tie-breaking removes all permutation drift",
        "Multi-GPU partitioning scales all Euclidean distances by `2x`; normalizing coordinates by blade span eliminates equidistant ties",
        "Using a fixed random seed to sample $K$ neighbors from each tied shell makes selection invariant to vertex array order"
      ],
      correctIndex: 0,
      hint: "If two distinct points on a symmetric shell satisfy $d_a = d_b$ (or $|d_a - d_b| \\le \\varepsilon$ in `fp32`), what property of a point never changes when a mesh file is shuffled?",
      explanation:
        "Reordering a mesh file permutes array indices while leaving physical $(x, y, z)$ coordinates unchanged. A distance-only heap or fixed-seed index sampler depends on array order across tied shells, whereas breaking ties lexicographically by $(x, y, z)$ defines a strict geometry-only total order with `0.000 Pa` drift.",
      presetPatch: { mode: "tie_break", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.018, sobolevGamma: 0.5, shuffleSeed: 13 },
      visibleLayers: ["tie_circle", "tie_cards"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab19-q5-sobolev-gamma",
      title: "Why Tiny High-Frequency Oscillations Break Wall Shear",
      question:
        "Near a jittered wing wall with fine boundary-layer edge spacing $d_{ij} = 10^{-3}\\text{ m}$, a spurious dipole oscillation has tiny amplitude $A = 10^{-3}$ in value, yet corrupts wall shear stress and drag. How does discrete Sobolev slope error scale on that edge, and why did pointwise MSE miss it?",
      options: [
        "Discrete edge slope scales as $A \\cdot d_{ij} = 10^{-6}$, so Sobolev loss is actually weaker than pointwise MSE near fine walls",
        "Discrete edge slope $(u_j - u_i)/d_{ij}$ scales as $A / d_{ij} \\sim O(1)$, exposing jagged near-wall oscillations that tiny pointwise squared error $A^2 = 10^{-6}$ hides",
        "Pointwise MSE already penalizes $(u_j - u_i)/d_{ij}$ automatically whenever $\\gamma = 0$",
        "Sobolev loss zeros out all edge terms whenever $d_{ij} < \\|\\delta\\|$ so near-wall nodes are ignored"
      ],
      correctIndex: 1,
      hint: "When $A = 10^{-3}$ and $d_{ij} = 10^{-3}$, how does pointwise squared amplitude $A^2$ compare against squared discrete edge slope $(A / d_{ij})^2$?",
      explanation:
        "When an oscillation of amplitude $A = 10^{-3}$ flips across a fine boundary-layer edge $d_{ij} = 10^{-3}$, its pointwise squared error is minuscule ($A^2 = 10^{-6}$), whereas its discrete gradient error $A/d_{ij} = 1$ is order unity. Adding $\\gamma \\|\\nabla_h u - \\nabla_h u^*\\|_2^2$ directly exposes and suppresses these derivative-destroying spikes.",
      presetPatch: { mode: "cad_jitter", treeArch: "erwin", leafSize: 8, nAnchors: 16, jitterAmp: 0.024, sobolevGamma: 1.2, shuffleSeed: 7 },
      visibleLayers: ["cad_geometry", "sobolev_plot"],
      hudIndices: [0, 1, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-19-intro-1",
      slideIds: ["intro-0-overview", "intro-1-scale-and-bugs"],
      title: "Why Full O(N²) Attention Breaks at 150M CFD Cells",
      category: "systems",
      formula:
        "\\text{Ops}_{\\text{Full}} = \\mathcal{O}(N^2 d) \\xrightarrow{N=1.5\\times 10^8} 2.25\\times 10^{16} d, \\qquad \\text{Ops}_{\\text{Erwin}} = \\mathcal{O}(N B d \\log N)",
      markdown:
        "Even with IO-aware FlashAttention tiling [@dao2022flashattn] eliminating the $O(N^2)$ HBM materialization bottleneck, total FLOPs for exact dense self-attention still scale quadratically: at $N = 1.5 \\times 10^8$ aircraft mesh nodes, a single attention layer demands $> 10^{16}$ dot products, taking hours per forward pass on an H100 cluster. `Erwin` [@erwin2025] enforces balanced recursive Ball-Tree partitions of size $B$ so every leaf executes a tiny, SRAM-resident $B \\times B$ dense attention tile while coarsened parent pooling propagates elliptic pressure signals globally in $O(\\log(N/B))$ levels, reducing both memory traffic and FLOPs to near-linear $O(N B \\log N)$.",
      citations: ["erwin2025", "dao2022flashattn"]
    },
    {
      id: "dd-19-intro-2",
      slideId: "intro-2-erwin-rot",
      title: "Rotated Ball-Tree Splits vs. Low-Rank Slice Routers",
      category: "architecture",
      formula:
        "\\text{Depth} = \\lceil \\log_2(N/B) \\rceil, \\qquad \\mathbf{x}^{(\\ell)} = R(\\theta_\\ell)\\,\\mathbf{x}, \\qquad R(\\theta_\\ell) \\in SO(d)",
      markdown:
        "Any static hierarchical space partition ($k$-d tree, octree, or fixed Ball-Tree) induces a discontinuity in the effective receptive field: points separated by $\\epsilon \\ll 1$ across a median split plane sit at tree distance $2\\lceil\\log_2(N/B)\\rceil$ rather than $1$. Rotating the point cloud by orthogonal matrices $R(\\theta_\\ell) \\in SO(d)$ across layers [@erwin2025] shifts median hyperplanes so former seam pairs co-locate inside the same leaf with high probability. By contrast, low-rank slice routers like `FLARE` [@flare2025] and `GeoTransolver` [@geotransolver2025] project all $N$ tokens onto $M$ learned physics slices in $O(N M)$ GEMMs, trading explicit geometric locality for dense tensor-core throughput.",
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
        "In 3D external aerodynamics (such as DrivAerML or full aircraft wings), volumetric mesh cells outnumber CAD skin triangles by $10^2\\times$ to $10^3\\times$, creating an extreme class and geometry imbalance if treated uniformly. `AB-UPT` [@abupt2025] uses a perceiver-like two-branch encoder that condenses surface geometry and volumetric state onto dedicated surface and volume anchor sets ($M \\ll N$), runs global message exchange inside the compact $M$-token latent graph at $O(M^2)$ cost, and decodes arbitrary off-grid coordinates $\\mathbf{x}_q$ via $O(N M)$ cross-attention. Edge case: if $M$ is undersized relative to wake vortex complexity, the bottleneck acts as a low-pass spectral filter that smears sharp suction peaks.",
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
        "Proof of stability: for any point $x$ and any $y \\in S$, pick $y' \\in S'$ with $\\|y - y'\\|_2 \\le d_H(S, S')$ (the Hausdorff distance between clean CAD surface $S$ and jittered tessellation $S'$). By the triangle inequality, $d(x, S') \\le \\|x - y'\\|_2 \\le \\|x - y\\|_2 + d_H(S, S')$; taking the infimum over $y \\in S$ and reversing roles proves $|\\text{sdf}(x; S') - \\text{sdf}(x; S)| \\le d_H(S, S') \\le \\|\\delta\\|_\\infty$ everywhere. Conversely, 2D boundary-integral dipole potentials (`GLOBE` [@globe2025]) evaluate $(\\mathbf{r}\\cdot\\mathbf{n})/(2\\pi r^2)$: tilting panel normal $\\mathbf{n}$ by $\\Delta \\theta \\sim \\|\\delta\\|/h_{\\text{panel}}$ injects a perturbation scaling as $O(\\|\\delta\\| / (h_{\\text{panel}} r))$ that diverges as $r \\to 0$.",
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
        "A high-frequency ripple of amplitude $A$ oscillating across thin boundary-layer cells of thickness $d_{ij} \\ll 1$ has negligible $L^2$ error $O(A^2)$ while injecting $O(A / d_{ij})$ error into wall shear stress $\\tau_w = \\mu\\,\\partial u_t / \\partial n$ and pressure-gradient drag. Sobolev training [@czarnecki2017] supervises both function values and first derivatives ($H^1$ norm); on unstructured CFD graphs where exact analytical gradients are unavailable, discrete edge-difference penalties $(u_j - u_i)/d_{ij}$ provide an inexpensive finite-volume surrogate that immediately exposes near-wall dipole chatter [@globe2025] and regularizes learned operators toward physically smooth wall gradients.",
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
        "A neural operator $\\Phi$ is permutation-equivariant only if every neighborhood constructor $k\\text{-NN}(x_i)$ returns the exact same physical set under any relabeling $\\pi \\in S_N$ of vertex indices. On structured turbomachinery grids (like NASA Rotor 37) and Cartesian octrees, symmetry places $m > K$ candidates on an exact equidistant sphere, so scalar distance $d$ defines only a weak preorder; parallel GPU radius queries (`first-K` or unsorted heaps) break ties via memory layout or warp race order, injecting `29` to `199 Pa` of non-physical drift. Appending lexicographic $(x, y, z)$ comparison (`_vec3_gt`) lifts distance to a strict total order on distinct 3D points, guaranteeing exact `0.000 Pa` permutation invariance.",
      citations: ["erwin2025", "abupt2025"]
    },
    {
      id: "dd-19-step-1",
      slideId: "erwin-ball-tree",
      title: "Leaf Size B Tradeoff: GPU Tensor-Core Occupancy vs. Tree Depth",
      category: "systems",
      formula:
        "\\text{Cost}(B) = c_1 N B d + c_2 N d \\lceil \\log_2(N / B) \\rceil, \\qquad B^* \\approx \\sqrt{\\frac{c_2}{c_1 \\ln 2}}",
      markdown:
        "Differentiating the total layer cost $c_1 N B + c_2 N \\log_2(N/B)$ with respect to leaf size $B$ exposes a sharp hardware-aware optimum. Extremely small $B$ (`4` or `8`) minimizes algebraic flops inside leaves but multiplies tree depth $\\lceil \\log_2(N/B) \\rceil$, increases scatter-gather launch overhead, and under-fills `16x16` GPU tensor-core tiles; overly large $B$ flattens tree depth yet pushes local leaf attention toward quadratic $O(B^2)$ scaling per ball. In 3D aerodynamics, `Erwin` [@erwin2025] pairs $B \\in [16, 64]$ with rotated cross-ball coarsening to balance arithmetic intensity against multi-scale receptive field.",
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
        "Both `Erwin` [@erwin2025] and `AB-UPT` [@abupt2025] break the $O(N^2)$ barrier via distinct inductive biases. Erwin preserves an explicit multi-scale spatial hierarchy at every mesh vertex, giving high local spatial resolution for thin shocks or trailing-edge shear layers at the cost of rebuilding and permuting Ball-Trees per geometry. AB-UPT routes global physics through an explicit $M$-token latent space separating surface CAD anchors from volume anchors; once anchor embeddings are computed, querying $Q$ new off-grid aerodynamic probes costs only $O(Q M)$, independent of the input mesh resolution $N$.",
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
        "Mathematically, AB-UPT's decoder [@abupt2025] approximates the continuous aerodynamic field inside the span of $M$ learned nonlinear basis functions $v_m$ modulated by softmax cross-attention weights $\\alpha_m(\\mathbf{x}_q)$. Because the cross-attention matrix has rank at most $M$, setting $M$ too small acts like a low-rank spectral truncation that blurs leading-edge suction peaks and wake cores. Scaling $M$ increases effective Kolmogorov $n$-width accuracy linearly in decoding FLOPs $O(N M)$ and quadratically in anchor latent processing $O(M^2)$, enabling sub-second interactive field re-querying once $H_{\\text{anc}}$ is cached.",
      citations: ["abupt2025", "geotransolver2025"]
    },
    {
      id: "dd-19-bridge-3",
      slideId: "bridge-trees-to-jitter",
      title: "Why Boundary-Integral Kernels Break on Dirty CAD Exports",
      category: "theory",
      formula:
        "K_{\\text{dipole}}(\\mathbf{x}, \\mathbf{y}) = \\frac{(\\mathbf{x} - \\mathbf{y}) \\cdot \\mathbf{n}_y}{2\\pi \\|\\mathbf{x} - \\mathbf{y}\\|_2^2} = \\mathcal{O}\\!\\left(\\frac{1}{r}\\right), \\quad \\|\\nabla_x K_{\\text{dipole}}\\| = \\mathcal{O}\\!\\left(\\frac{1}{r^2}\\right)",
      markdown:
        "Double-layer potential dipoles (`GLOBE` [@globe2025]) satisfy $\\nabla^2 K = 0$ identically away from the boundary, making them analytically elegant on smooth closed curves in unbounded exterior domains. However, industrial STL/CAD exports introduce vertex rounding jitter $\\delta$ and $C^0$ facet kinks where the unit normal $\\mathbf{n}_y$ jumps discontinuously. Differentiating $K_{\\text{dipole}}$ with respect to probe position $x$ produces a hypersingular $O(1/r^2)$ kernel, so evaluating features inside a fine viscous sublayer ($r \\ll h_{\\text{panel}}$) amplifies sub-millimeter normal tilts into large unphysical oscillations.",
      citations: ["globe2025"]
    },
    {
      id: "dd-19-step-3",
      slideId: "cad-jitter-sobolev",
      title: "Combining Lipschitz-1 sdf_cad Inputs With Sobolev Loss",
      category: "theory",
      formula:
        "\\|\\nabla \\text{sdf}(x)\\|_2 = 1 \\text{ a.e.}, \\qquad \\text{Sobolev Ratio} = \\frac{\\mathcal{L}_{\\text{Sob}}(\\text{GLOBE})}{\\mathcal{L}_{\\text{Sob}}(\\text{sdf}_{\\text{cad}})}",
      markdown:
        "Euclidean signed distance satisfies the Eikonal PDE $\\|\\nabla \\text{sdf}(x)\\|_2 = 1$ almost everywhere (failing differentiability only on the zero-measure medial axis skeleton), simultaneously capping perturbation amplitude at $|\\Delta \\text{sdf}| \\le \\|\\delta\\|_2$ and bounding input feature gradients uniformly near walls. Coupling `sdf_cad` geometric encodings with finite-volume Sobolev edge supervision [@czarnecki2017] prevents networks from overfitting brittle near-wall dipole singularities [@globe2025] and yields well-conditioned wall shear and integrated drag estimates across dirty production tessellations.",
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
        "In distributed multi-GPU CFD inference, graph partitioners (such as METIS or ParMETIS) reorder mesh vertices arbitrarily across ranks and halo buffers. Any geometric layer whose $k$-NN or fixed-capacity radius-graph kernel breaks distance ties by raw vertex index violates permutation equivariance ($\\Delta p_{\\text{perm}} > 0$), because changing the local neighbor set alters both aggregated message sums and downstream attention normalization. On symmetric turbomachinery blades such as NASA Rotor 37, this silent kernel defect introduces `29` to `199 Pa` of artificial variance between physically identical meshes.",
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
        "A subtle IEEE-754 edge case: computing $d_i^2 = (x_i - x_q)^2 + (y_i - y_q)^2 + (z_i - z_q)^2$ under different fused multiply-add (FMA) instruction schedules or rigid rotations can perturb mathematically identical radii by `1` to `2` ULPs ($\\sim 10^{-7}$ in `fp32`), turning exact geometric ties into non-deterministic winners. A production `_vec3_gt` comparator buckets distances within tolerance $|d_a - d_b| \\le \\varepsilon$ (chosen well above `fp32` ULP noise yet far below minimum cell spacing) and falls back deterministically to lexicographic $(x, y, z)$ inside the GPU max-heap replacement test, restoring exact `0.000 Pa` permutation invariance at negligible register overhead.",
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
