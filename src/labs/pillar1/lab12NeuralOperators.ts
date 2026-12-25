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
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  buildStretchedAirfoilMesh,
  computeGlobeBarnesHut,
  computeKHop,
  computeTransolverSlices,
  findNearestNode,
  runBQWarpStencil,
  type StretchedAirfoilMesh
} from "../../sim/cfd";

export type ArchMode = "fno" | "mgn" | "bqwarp" | "transolver" | "globe";

export interface NeuralOpsSim {
  mesh: StretchedAirfoilMesh;
  qx: number; // normalized [-0.92, 0.92]
  qy: number; // normalized [-0.78, 0.78]
  pulse: number;
}

const SLICE_COLORS = [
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

function getMeshInnerRect(outer: SafeRect): SafeRect {
  const pad = outer.w < 460 ? 10 : 12;
  const headerH = outer.w < 460 ? 34 : 34;
  const x = outer.x + pad;
  const y = outer.y + headerH;
  const w = Math.max(40, outer.w - pad * 2);
  const h = Math.max(40, outer.h - headerH - pad);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: outer.fullW,
    fullH: outer.fullH
  };
}

function getMeshTransform(inner: SafeRect) {
  const availH = Math.max(40, inner.h - 36);
  const scale = Math.min(Math.max(40, inner.w - 12) / 2.12, availH / 1.88);
  const cy = inner.y + availH * 0.49;
  return {
    cx: inner.cx,
    cy,
    scale,
    toPx: (mx: number, my: number): [number, number] => [
      inner.cx + mx * scale,
      cy - my * scale
    ],
    toMesh: (px: number, py: number): [number, number] => [
      clamp((px - inner.cx) / scale, -0.92, 0.92),
      clamp(-(py - cy) / scale, -0.78, 0.78)
    ]
  };
}

const Lab12Inspector: React.FC<LabInspectorProps<NeuralOpsSim>> = ({
  sim,
  params
}) => {
  const arch = String(params.arch ?? "bqwarp") as ArchMode;
  const N = sim.mesh.nodes.length;
  const M = clamp(Number(params.slices ?? 5), 3, 8);
  const hops = clamp(Number(params.hops ?? 3), 1, 10);
  const radius = clamp(Number(params.radius ?? 0.22), 0.12, 0.4);
  const kNeighbors = clamp(Number(params.kNeighbors ?? 10), 4, 16);
  const fixSymmetric = Boolean(params.fixSymmetric ?? false);
  const thetaBH = clamp(Number(params.thetaBH ?? 0.55), 0.25, 1.1);
  const corruptCad = Boolean(params.corruptCad ?? false);

  // Measured VKI-LS59 NVIDIA L4 (~300 GB/s GDDR6, ~121 TFLOP/s dense bf16) inference latency benchmarks
  const l4Benchmarks = [
    {
      label: "FLARE++",
      minMs: 10.0,
      maxMs: 10.0,
      valText: "10.0 ms",
      color: PALETTE.purple,
      active: arch === "transolver"
    },
    {
      label: "GeoTransolver",
      minMs: 10.5,
      maxMs: 35.9,
      valText: "10.5–35.9 ms",
      color: PALETTE.blue,
      active: arch === "bqwarp" || arch === "transolver"
    },
    {
      label: "GLOBE (BH)",
      minMs: 126.7,
      maxMs: 294.5,
      valText: "126.7–294.5 ms",
      color: PALETTE.green,
      active: arch === "globe"
    }
  ];
  const logMsMin = Math.log10(5);
  const logMsMax = Math.log10(350);

  // Active diagnostic block
  let diagTitle = "";
  let diagLines: string[] = [];

  if (arch === "fno") {
    diagTitle = "Uniform FFT Grid Aliases Wall BL";
    diagLines = [
      `Wall ring spacing: ~0.012c vs FFT Δx ≈ 0.14c`,
      `Grid mismatch: ~12× under-resolved near wall`
    ];
  } else if (arch === "mgn") {
    const seed = findNearestNode(sim.mesh.nodes, sim.qx, sim.qy);
    const kh = computeKHop(sim.mesh.adj, seed, hops);
    const pct = Math.round((kh.reachedCount / N) * 100);
    diagTitle = `MGN ${hops}-Hop Receptive Field`;
    diagLines = [
      `Reached: ${kh.reachedCount}/${N} nodes (${pct}%)`,
      hops >= 7 ? "Warning: deep MPNN over-smoothing risk" : "Local stencil only; misses far-field pressure"
    ];
  } else if (arch === "bqwarp") {
    const bq = runBQWarpStencil(
      sim.mesh.nodes,
      [sim.qx, sim.qy],
      radius,
      kNeighbors,
      fixSymmetric
    );
    diagTitle = fixSymmetric
      ? "Symmetric Radial Stencil (Fixed)"
      : "BQWarp 5×5 Negative-Octant Bug";
    diagLines = [
      `Bias ||Δx̄||: ${bq.biasMagnitude.toFixed(3)} · Mean d: ${bq.meanNeighborDist.toFixed(3)}`,
      bq.saturatedEarly
        ? `Early break at cell ${bq.visitedCells.length}/25 (${bq.biasVec[0] < 0 ? "-x" : "+x"}, ${bq.biasVec[1] < 0 ? "-y" : "+y"} skew!)`
        : `Inspected all ${bq.visitedCells.length}/25 hash cells uniformly`
    ];
  } else if (arch === "transolver") {
    const tr = computeTransolverSlices(sim.mesh.nodes, M);
    diagTitle = `Transolver / FLARE++ (${M} Physics Tokens)`;
    diagLines = [
      `Attention compression: ${(tr.complexityRatio * 100).toFixed(1)}% of N²`,
      `Token sizes: [${tr.sliceCounts.join(", ")}]`
    ];
  } else {
    const gl = computeGlobeBarnesHut(
      sim.mesh.faces,
      [sim.qx, sim.qy],
      thetaBH,
      corruptCad ? 0.15 : 0
    );
    diagTitle = `GLOBE 2D Green's BH (θ = ${thetaBH.toFixed(2)})`;
    diagLines = [
      `Near faces: ${gl.exactFaceInteractions.length} · Multipoles: ${gl.multipoleInteractions.length}`,
      corruptCad
        ? `15% Dirty CAD dropped (${gl.droppedFaceIds.length} faces) → ${(gl.relativeCadError * 100).toFixed(1)}% err`
        : `G_mono + G_dip φ = ${gl.potentialValue.toFixed(3)}`
    ];
  }

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "10.5px", color: PALETTE.sub, fontWeight: 600 } },
      "VKI-LS59 NVIDIA L4 Latency (log ms)"
    ),
    React.createElement(
      "svg",
      {
        viewBox: "0 0 264 96",
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      l4Benchmarks.map((b, i) => {
        const y = 8 + i * 24;
        const x0 = 92;
        const maxW = 92;
        const wMin = clamp(((Math.log10(b.minMs) - logMsMin) / (logMsMax - logMsMin)) * maxW, 8, maxW);
        const wMax = clamp(((Math.log10(b.maxMs) - logMsMin) / (logMsMax - logMsMin)) * maxW, 8, maxW);
        return React.createElement(
          "g",
          { key: b.label },
          React.createElement(
            "text",
            {
              x: 6,
              y: y + 11,
              fontSize: "9",
              fontWeight: b.active ? "700" : "500",
              fill: b.active ? PALETTE.ink : PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            b.label
          ),
          React.createElement("rect", {
            x: x0,
            y: y + 2,
            width: wMax,
            height: 12,
            rx: 4,
            fill: b.color,
            opacity: b.maxMs > b.minMs ? 0.28 : b.active ? 0.95 : 0.65
          }),
          React.createElement("rect", {
            x: x0,
            y: y + 2,
            width: wMin,
            height: 12,
            rx: 4,
            fill: b.color,
            opacity: b.active ? 0.95 : 0.72
          }),
          React.createElement(
            "text",
            {
              x: 258,
              y: y + 11,
              textAnchor: "end",
              fontSize: "8.5",
              fontWeight: "600",
              fill: PALETTE.ink,
              fontFamily: "ui-monospace, monospace"
            },
            b.valText
          )
        );
      }),
      React.createElement(
        "text",
        {
          x: 6,
          y: 89,
          fontSize: "7.8",
          fill: PALETTE.mute,
          fontFamily: "ui-monospace, monospace"
        },
        "L4: ~300 GB/s GDDR6 · ~121 TFLOP/s dense bf16"
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          padding: "7px 9px",
          borderRadius: "8px",
          background: "#f8fafc",
          border: `1px solid ${PALETTE.line}`,
          fontSize: "10.5px",
          display: "flex",
          flexDirection: "column",
          gap: "3px"
        }
      },
      React.createElement(
        "b",
        { style: { color: PALETTE.ink, fontSize: "11px" } },
        diagTitle
      ),
      diagLines.map((line, i) =>
        React.createElement(
          "span",
          {
            key: i,
            style: {
              color: PALETTE.sub,
              fontFamily: "ui-monospace, monospace",
              fontSize: "10px"
            }
          },
          line
        )
      )
    )
  );
};

export const lab12NeuralOperators: LabDefinition<NeuralOpsSim> = {
  slug: "neural-operators-mesh",
  code: "1.2",
  pillarId: "pillar1",
  title: "Neural Operators: FNO to Transolver & GLOBE",
  shortTitle: "Neural Operators",
  subtitle:
    "Compare uniform FFT grids, k-hop GNNs, BQWarp hash-stencil bias, Transolver physics slices, and GLOBE Barnes-Hut kernels on a 20× stretched airfoil mesh.",
  tags: ["ML Architecture", "Foundational", "2026 Frontier"],
  previewKind: "mesh",
  controlsSummary:
    "Drag Query Point q into the packed boundary layer or wake; switch architectures to inspect inductive bias & scaling.",
  landmarkPapers: [
    "li2021fno",
    "lu2021deeponet",
    "pfaff2021",
    "wu2024transolver",
    "flare2025",
    "globe2025",
    "geotransolver2025",
    "erwin2025",
    "abupt2025"
  ],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-why-neural-ops",
      kicker: "Operator Learning",
      title: "Why Engineers Want Millisecond Neural Operators",
      body: "Simulating 3D airflow over one wing edit takes hours or days on a cluster, slowing design to a crawl. A **neural operator** learns a direct geometry-to-field surrogate that predicts pressure and velocity across `N` mesh nodes (`10⁵` to `10⁸`) in milliseconds. Scaling matters at `N = 10⁶`: `O(N)` work doubles when `N` doubles, whereas `O(N²)` quadruples (`10¹²` pairs!). On screen is a 20× wall-packed airfoil mesh along one chord `c` (front-to-back length).",
      callout: "Notice how mesh rings pack 20× tighter against the curved blade surface than in the outer air.",
      presetPatch: {
        arch: "fno",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleLayers: ["mesh"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.18, nx: 0.45, ny: 0.50 }
    },
    {
      id: "intro-2-fno-aliasing",
      kicker: "Spectral Grids",
      title: "FNO Spectral Mode Truncation, Geo-FNO, and GINO",
      body: "**Fourier Neural Operators (FNO)** decompose fields on regular square grids into sine/cosine waves via Fast Fourier Transforms (**FFTs**) in `O(N log N)` time, then keep only low-frequency modes (**spectral mode truncation**) for global mixing. Coarse uniform red boxes **alias** (smear) thin `20×` wall layers. Later variants **Geo-FNO** (learning a coordinate warp onto a flat FFT box) and **GINO** (graph-encoding points onto a latent uniform grid for FNO, then decoding back) mitigate warping, yet still trade sharp near-wall fidelity for grid regularity.",
      callout: "Red FFT boxes reveal where uniform squares average fast outer air with slow near-wall boundary layers.",
      presetPatch: {
        arch: "fno",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleLayers: ["mesh", "grid"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.24, nx: 0.42, ny: 0.50 }
    },
    {
      id: "intro-3-mgn-hops",
      kicker: "Graph Stencils",
      title: "MeshGraphNets: Edge Message Passing and Hop Depth",
      body: "**MeshGraphNets (MGN)** replace regular squares with message passing along real mesh edges (`|E|` edges, `O(k |E|)` cost). Colors show reach from query `q`: **orange** marks the seed node, **purple** marks `1–2` hops, **blue** marks `3+` hops, and **gray** stays unreached. While MGN conforms tightly to curved walls, signals move only `1` edge per layer, and deep message-passing neural networks (**MPNNs**) risk **over-smoothing** (washing fine local variations together).",
      callout: "Orange marks the seed, purple 1–2 hops, blue 3+ hops, and gray nodes still blind to query q.",
      presetPatch: {
        arch: "mgn",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleLayers: ["mesh"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.18, nx: 0.44, ny: 0.50 }
    },
    {
      id: "intro-4-bqwarp",
      kicker: "GPU Ball Queries",
      title: "BQWarp Hash Grids and the Early-Exit Octant Bug",
      body: "To gather broader neighborhoods fast, NVIDIA Warp's **BQWarp** ball-query kernel buckets points into a spatial **hash grid** of width `Δx_cell = r/2` (so radius `r` fits inside `±2` cells: `5×5` on this 2D slice, `5×5×5` in 3D). Scanning cells row-by-row from `(−2, −2)` (**lexicographic order**) and exiting early at `K` points grabs dense wall neighbors solely from negative offsets! That red centroid arrow `||Δx̄||` is a **GPU search bug**, never real fluid physics.",
      callout: "A red centroid arrow exposes negative-quadrant/octant skew whenever early exit stops before scanning all 25 cells.",
      presetPatch: {
        arch: "bqwarp",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleLayers: ["mesh", "stencil"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.24, nx: 0.40, ny: 0.48 }
    },
    {
      id: "intro-5-transolver",
      kicker: "Global Attention",
      title: "Compressing Million-Cell Meshes Into Physics Slices",
      body: "Full all-pairs **self-attention** lets every node read every other node, yet costs `O(N²)`. **Transolver** avoids that quadratic wall by computing **Softmax** weights (positive fractions summing to `1`) that route all `N` nodes onto `M` shared **physics-slice tokens** (`T1..T5`, grouping similar zones like the front nose where air slows, curved top suction zone, pressure face, and wake) in linear `O(N M)` time. **FLARE++** accelerates this further via fast low-rank token attention.",
      callout: "Colored routing arcs show distant mesh nodes sharing soft weights onto the same global physics token.",
      presetPatch: {
        arch: "transolver",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleLayers: ["mesh", "slices"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-6-globe",
      kicker: "Surface Kernels",
      title: "GLOBE Barnes-Hut Multipoles on Dirty CAD",
      body: "Real **CAD** (Computer-Aided Design) shells often arrive non-**watertight** with missing panels, crashing **volume meshers**. **GLOBE** skips volume meshes and evaluates `M` surface panels directly: nearby panels send exact **Green's monopole** (`1/r`-type radial pull) and **dipole** (`r·n/r²` directional face) potentials (orange rays), while distant clusters of width `s` at distance `d` (`s/d < θ_BH`) merge into dashed blue **Barnes-Hut multipole boxes** in `O(N log M)` time (milliseconds on an L4 GPU vs hours of CFD).",
      callout: "Orange rays evaluate nearby CAD panels directly; dashed blue boxes group distant clusters via Barnes-Hut.",
      presetPatch: {
        arch: "globe",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: true
      },
      visibleLayers: ["mesh", "multipole"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.48, ny: 0.50 }
    }
  ],
  defaultParams: {
    arch: "bqwarp",
    hops: 3,
    radius: 0.24,
    kNeighbors: 10,
    fixSymmetric: false,
    slices: 5,
    thetaBH: 0.55,
    corruptCad: false
  },
  controls: [
    {
      kind: "segment",
      key: "arch",
      label: "Operator Architecture",
      options: [
        { value: "fno", label: "FNO" },
        { value: "mgn", label: "MGN" },
        { value: "bqwarp", label: "BQWarp" },
        { value: "transolver", label: "Transolver" },
        { value: "globe", label: "GLOBE" }
      ]
    },
    {
      kind: "slider",
      key: "hops",
      label: "MGN Message Hops (k)",
      min: 1,
      max: 10,
      step: 1,
      visibleWhen: (p) => p.arch === "mgn"
    },
    {
      kind: "slider",
      key: "radius",
      label: "BQWarp Search Radius (r)",
      min: 0.12,
      max: 0.4,
      step: 0.02,
      format: (v) => v.toFixed(2),
      visibleWhen: (p) => p.arch === "bqwarp"
    },
    {
      kind: "slider",
      key: "kNeighbors",
      label: "Max Neighbors (K)",
      min: 4,
      max: 16,
      step: 1,
      visibleWhen: (p) => p.arch === "bqwarp"
    },
    {
      kind: "toggle",
      key: "fixSymmetric",
      label: "Stencil Order",
      onLabel: "Symmetric Fix",
      offLabel: "Lexicographic 5×5",
      visibleWhen: (p) => p.arch === "bqwarp"
    },
    {
      kind: "slider",
      key: "slices",
      label: "Transolver Physics Slices (M)",
      min: 3,
      max: 8,
      step: 1,
      visibleWhen: (p) => p.arch === "transolver"
    },
    {
      kind: "slider",
      key: "thetaBH",
      label: "GLOBE Multipole θ_BH",
      min: 0.25,
      max: 1.1,
      step: 0.05,
      format: (v) => v.toFixed(2),
      visibleWhen: (p) => p.arch === "globe"
    },
    {
      kind: "toggle",
      key: "corruptCad",
      label: "Dirty CAD (-15% faces)",
      onLabel: "Corrupted",
      offLabel: "Watertight",
      visibleWhen: (p) => p.arch === "globe"
    }
  ],
  presets: [
    {
      id: "bqwarp-bug",
      label: "BQWarp Negative-Octant Bug",
      description: "Query inside wall BL: 5×5 hash stencil saturates early at (-2,-2).",
      params: {
        arch: "bqwarp",
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false
      }
    },
    {
      id: "bqwarp-fixed",
      label: "Symmetric Radial Stencil",
      description: "Full 5×5 scan + radial sort eliminates negative-octant bias.",
      params: {
        arch: "bqwarp",
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: true
      }
    },
    {
      id: "fno-mismatch",
      label: "FNO Uniform Grid Aliasing",
      description: "Uniform FFT cells miss 20× stretched boundary-layer rings.",
      params: { arch: "fno" }
    },
    {
      id: "transolver-slices",
      label: "Transolver O(NM) Slices",
      description: "Soft physical tokens cluster nose, suction peak, and wake globally.",
      params: { arch: "transolver", slices: 5 }
    },
    {
      id: "globe-dirty-cad",
      label: "GLOBE Dirty-CAD Kernel",
      description: "Barnes-Hut Green's multipoles survive 15% dropped CAD faces.",
      params: { arch: "globe", thetaBH: 0.55, corruptCad: true }
    }
  ],
  steps: [
    {
      id: "fno-mgn-walls",
      title: "Why FNO & GNNs Hit Mesh Walls",
      body:
        "On this 20× stretched airfoil mesh, FNO's uniform square FFT grid (`O(N log N)` with spectral mode truncation) turns red wherever coarse cells alias thin wall layers. Switch to **MeshGraphNets (MGN)** (`O(k |E|)` along mesh edges) and drag **Query q** between the packed wall and open air: **orange** is the seed node, **purple** is `1–2` hops, **blue** is `3+` hops, and **gray** is unreached. Raise **MGN Message Hops (k)** to `≥ 6` to reach the wake.",
      tryPrompt:
        "Drag **Query q** into the packed wall or open wake, then switch to **MGN** and sweep `MGN Message Hops (k)` to ≥ 6.",
      presetPatch: {
        arch: "fno",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleControls: ["arch", "hops"],
      visibleLayers: ["mesh", "grid"],
      focusHandles: ["query"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.12, nx: 0.45, ny: 0.50 },
      goal: {
        prompt: "Switch to **MGN** and raise `MGN Message Hops (k)` to ≥ 6 to watch k-hop reachability expand across the wake.",
        check: (_sim, params) => params.arch === "mgn" && Number(params.hops ?? 3) >= 6,
        progressText: (sim, params) => {
          if (params.arch !== "mgn") return "Arch: FNO (switch to MGN)";
          const hops = clamp(Number(params.hops ?? 3), 1, 10);
          const seed = findNearestNode(sim.mesh.nodes, sim.qx, sim.qy);
          const kh = computeKHop(sim.mesh.adj, seed, hops);
          const pct = Math.round((kh.reachedCount / sim.mesh.nodes.length) * 100);
          return `MGN k=${hops} (target ≥ 6) · ${pct}% nodes reached`;
        }
      },
      whyExplanation:
        "Uniform Fourier grids mix globally in one pass yet alias thin wall layers into coarse boxes (and even coordinate-warped Geo-FNO or graph-grid GINO hybrids still force regular grids). Graph networks follow the exact stretched airfoil mesh, yet each layer reaches only 1 edge outward, risking over-smoothing when stacked deep enough to link nose and wake.",
      takeaway:
        "Uniform FFT grids alias stretched boundary layers, while k-hop GNNs conform to walls at the cost of slow local propagation.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "(\\mathcal{K}\\phi)(x) = \\mathcal{F}^{-1}\\!\\big(R_\\theta \\cdot \\mathcal{F}(\\phi)\\big)(x), \\qquad m_{ij} = \\psi(x_i, x_j, e_{ij})",
        note:
          "**FNO** mixes truncated Fourier modes in $O(N\\log N)$ [@li2021fno] and **DeepONet** splits branch/trunk bases [@lu2021deeponet], whereas **MeshGraphNets** [@pfaff2021] propagate locally in $O(k|E|)$ hops.",
        citations: ["li2021fno", "lu2021deeponet", "pfaff2021"]
      }
    },
    {
      id: "bqwarp-bug",
      title: "BQWarp 5×5×5 Negative-Octant Bug",
      bridgePages: [
        {
          id: "bridge-mgn-to-bqwarp",
          kicker: "Concept Bridge",
          title: "How Hash-Grid Early Exit Skews Wall Stencils",
          body: "Step 1 showed MGN moves only 1 mesh edge per layer. GPU ball-query kernels like **BQWarp** jump straight to `K` nearby points using a hash grid of cell width `Δx_cell = r/2` (ensuring any point within radius `r` lands inside `±2` cells: a **2D `5×5` slice** on screen of the full **3D `5×5×5` kernel**). Scanning from `(−2, −2)` toward `(+2, +2)` and stopping at `K` fills the budget in negative-offset cells first, pulling the mean offset `||Δx̄||` backward relative to `r`.",
          callout: "Toggle Symmetric Fix to scan all 25 cells first and sort candidates by exact Euclidean distance.",
          presetPatch: {
            arch: "bqwarp",
            hops: 3,
            radius: 0.24,
            kNeighbors: 10,
            fixSymmetric: false,
            slices: 5,
            thetaBH: 0.55,
            corruptCad: false
          },
          visibleLayers: ["mesh", "stencil"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.20, nx: 0.40, ny: 0.48 }
        }
      ],
      body:
        "To keep predicted wall pressure and shear unbiased, neighbor averages around **Query q** must stay centered. On screen is a 2D `5×5` slice of the 3D `5×5×5` spatial hash kernel (width `r/2` inside the dashed radius-`r` circle). Scanning cells from `(−2, −2)` and breaking early once `K` points are collected pulls averages into dense negative-offset wall cells, shown by the red centroid-bias arrow `||Δx̄||`. Toggle **Stencil Order** to **Symmetric Fix** to scan all 25 cells and sort by distance, restoring isotropic radial weighting and shrinking `||Δx̄||`.",
      tryPrompt:
        "Notice the red bias arrow pulling toward negative offsets, then toggle **Stencil Order → Symmetric Fix**.",
      presetPatch: {
        arch: "bqwarp",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleControls: ["fixSymmetric", "radius", "kNeighbors"],
      visibleLayers: ["mesh", "stencil"],
      focusHandles: ["query"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.22, nx: 0.40, ny: 0.48 },
      goal: {
        prompt: "Enable **Symmetric Fix** on Stencil Order to scan all 25 hash cells and eliminate negative-octant bias.",
        check: (_sim, params) => Boolean(params.fixSymmetric),
        progressText: (sim, params) => {
          const radius = clamp(Number(params.radius ?? 0.24), 0.12, 0.4);
          const K = clamp(Number(params.kNeighbors ?? 10), 4, 16);
          const fix = Boolean(params.fixSymmetric ?? false);
          const bq = runBQWarpStencil(sim.mesh.nodes, [sim.qx, sim.qy], radius, K, fix);
          return `${fix ? "Symmetric" : "Lexicographic"} · ${bq.visitedCells.length}/25 cells · ||bias||=${bq.biasMagnitude.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Lexicographic scanning with early exit grabs K neighbors solely from the first negative-offset cells inside dense boundary layers, skewing the neighborhood centroid and distorting predicted wall pressure and shear. Scanning all 25 cells (125 in 3D) and sorting by true radial distance restores symmetric unbiased stencils.",
      takeaway:
        "Early-exit lexicographic hash-grid queries bias boundary-layer stencils toward negative offsets until sorted radially across all 25 cells.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\Delta x_{\\text{cell}} = \\frac{r}{2}, \\qquad \\text{bias}(\\mathbf{q}) = \\frac{1}{K}\\sum_{j \\in \\text{first-}K} (\\mathbf{x}_j - \\mathbf{q}) \\neq \\mathbf{0}",
        note:
          "Inspecting the full $5^2$ slice (or $5^3$ 3D kernel) and sorting candidates by Euclidean distance restores isotropic neighbor selection [@geotransolver2025].",
        citations: ["geotransolver2025"]
      }
    },
    {
      id: "transolver-flare",
      title: "Transolver & FLARE++ Physics Tokens",
      bridgePages: [
        {
          id: "bridge-bqwarp-to-transolver",
          kicker: "Concept Bridge",
          title: "From Local Hash Stencils to Global Softmax Physics Tokens",
          body: "Step 2 fixed local ball-query bias, yet a local radius `r` still leaves the blade's front nose (where incoming air slows down) and trailing wake blind to each other in one layer. **Transolver** bridges distant regions globally without `O(N²)` cost: each node outputs **Softmax** routing weights (positive fractions summing to `1`) onto `M` shared **physics tokens** (`T1..T7`). Nodes in similar flow zones group into the same token, and running attention across just those `M` tokens mixes the whole field in `O(N M)` time.",
          callout: "Watch colored routing curves connect distant boundary-layer and wake nodes into shared T1..T7 tokens.",
          presetPatch: {
            arch: "transolver",
            hops: 3,
            radius: 0.24,
            kNeighbors: 10,
            fixSymmetric: false,
            slices: 5,
            thetaBH: 0.55,
            corruptCad: false
          },
          visibleLayers: ["mesh", "slices"],
          focusHandles: [],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.48, ny: 0.50 }
        }
      ],
      body:
        "All `N` mesh nodes now route via **Softmax** weights onto `M` compact physics tokens (`T1..TM`, separating the front slowdown nose, curved upper low-pressure zone, lower face, and wake). Raising `M` lets **Transolver** and low-rank **FLARE++** resolve finer flow zones while keeping `O(N M)` speed. Raise `Transolver Physics Slices (M)` to `≥ 7` and drag **Query q**.",
      tryPrompt:
        "Raise `Transolver Physics Slices (M)` to ≥ 7 and drag **Query q** to watch aerodynamic zones split cleanly.",
      presetPatch: {
        arch: "transolver",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleControls: ["slices"],
      visibleLayers: ["mesh", "slices"],
      focusHandles: ["query"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 },
      goal: {
        prompt: "Increase `Transolver Physics Slices (M)` to ≥ 7 to partition far-field and wake into finer global tokens.",
        check: (_sim, params) => Number(params.slices ?? 5) >= 7,
        progressText: (sim, params) => {
          const M = clamp(Number(params.slices ?? 5), 3, 8);
          const N = sim.mesh.nodes.length;
          return `Slices M = ${M} (target ≥ 7) · ${Math.round(N / M)}× speedup vs N²`;
        }
      },
      whyExplanation:
        "Compressing N mesh nodes into M learned physics-state tokens lets global self-attention mix information across front nose, top curved surface, and wake in one layer at O(N M) cost instead of quadratic O(N²). Adding more slices separates finer aerodynamic regimes cleanly.",
      takeaway:
        "Softly projecting N mesh nodes onto M physical-state slices achieves global aerodynamic mixing in O(NM) complexity.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "Z = \\operatorname{Softmax}\\!\\left(\\frac{X W_s}{\\tau}\\right)^{\\!T} X \\in \\mathbb{R}^{M \\times C}, \\qquad \\text{Cost}: O(NM) \\ll O(N^2)",
        note:
          "**Transolver** [@wu2024transolver], **FLARE++** [@flare2025], **GeoTransolver** [@geotransolver2025], and **AB-UPT** [@abupt2025] compress $N$ nodes into $M \\ll N$ latent tokens.",
        citations: ["wu2024transolver", "flare2025", "geotransolver2025", "abupt2025"]
      }
    },
    {
      id: "globe-barnes-hut",
      title: "GLOBE Barnes-Hut & Dirty-CAD Resilience",
      bridgePages: [
        {
          id: "bridge-slices-to-globe",
          kicker: "Concept Bridge",
          title: "Skipping the Volume Mesh on Dirty Industrial CAD",
          body: "Steps 1 to 3 assumed a clean volume mesh around the wing already exists. Real **CAD** shells often arrive non-watertight with missing panels, crashing volume meshers. **GLOBE** evaluates `M` surface panels directly: nearby faces send exact **Green's monopole** (isotropic `1/r`-type source) and **dipole** (oriented `r·n/r²` jump across a wall) potentials (orange rays), while distant panel clusters of size `s` at distance `d` satisfying `s/d < θ_BH` merge into dashed blue **Barnes-Hut** boxes in `O(N log M)` time.",
          callout: "Even when 15% of CAD faces drop out as red dashes, far-field multipoles stay smooth and bounded.",
          presetPatch: {
            arch: "globe",
            hops: 3,
            radius: 0.24,
            kNeighbors: 10,
            fixSymmetric: false,
            slices: 5,
            thetaBH: 0.55,
            corruptCad: false
          },
          visibleLayers: ["mesh", "multipole"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.48, ny: 0.50 }
        }
      ],
      body:
        "Toggle **Dirty CAD (-15% faces)** ON to drop random surface panels (`M` total boundary panels, missing faces shown as red dashes). Drag **Query q** away from the blade wall to watch nearby orange **monopole/dipole** rays collapse into dashed blue **Barnes-Hut** multipole clusters (`s/d < θ_BH`, cluster width `s` over distance `d`) while relative error stays small.",
      tryPrompt:
        "Toggle **Dirty CAD (-15% faces)**, drag **Query q** away from the wall to flip near rays into far multipoles, and answer the check.",
      presetPatch: {
        arch: "globe",
        hops: 3,
        radius: 0.24,
        kNeighbors: 10,
        fixSymmetric: false,
        slices: 5,
        thetaBH: 0.55,
        corruptCad: false
      },
      visibleControls: ["corruptCad", "thetaBH"],
      visibleLayers: ["mesh", "multipole"],
      focusHandles: ["query"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.10, nx: 0.48, ny: 0.50 },
      goal: {
        prompt: "Enable **Dirty CAD (-15% faces)** to observe Barnes-Hut multipole potentials stay bounded despite dropped panels.",
        check: (_sim, params) => Boolean(params.corruptCad),
        progressText: (sim, params) => {
          const thetaBH = clamp(Number(params.thetaBH ?? 0.55), 0.25, 1.1);
          const corrupt = Boolean(params.corruptCad ?? false);
          const gl = computeGlobeBarnesHut(sim.mesh.faces, [sim.qx, sim.qy], thetaBH, corrupt ? 0.15 : 0);
          return corrupt
            ? `Corrupted (-15% faces) · Relative error ${(gl.relativeCadError * 100).toFixed(1)}%`
            : "Watertight CAD (toggle Dirty CAD on)";
        }
      },
      whyExplanation:
        "Evaluating exact Green's boundary kernels on nearby CAD panels while collapsing distant clusters into Barnes-Hut multipoles lets GLOBE bypass fragile volume meshing entirely. Even with 15% of surface panels deleted, summed far-field multipoles keep predictions remarkably smooth.",
      microCheck: {
        question:
          "How does GLOBE evaluate boundary interactions across $M$ surface panels in $O(N\\log M)$ without requiring a watertight volume mesh?",
        options: [
          "Exact Green's monopole/dipole kernels on nearby CAD faces and Barnes-Hut multipoles when $s/d < \\theta_{\\text{BH}}$",
          "Uniform 3D FFT grid interpolation across the periodic domain",
          "Dropping all boundary faces within distance $r$",
          "Solving a full $N \\times N$ dense matrix inverse at every query point"
        ],
        correctIndex: 0,
        hint: "Watch the dashed blue boxes and rays appear when cluster size $s$ over distance $d$ falls below the Barnes-Hut threshold $\\theta_{\\text{BH}}$.",
        explanation:
          "GLOBE sums exact Green's monopole/dipole kernels over nearby CAD boundary panels ($M$ panels) and aggregates far-field clusters satisfying $s/d < \\theta_{\\text{BH}}$ into multipole expansions."
      },
      takeaway:
        "GLOBE evaluates exact Green's kernels on CAD boundary faces and collapses distant clusters into Barnes-Hut multipoles in O(N log M).",
      formalization: {
        label: "Formalize the Math",
        formula:
          "G_{\\text{mono}}(\\mathbf{r}) = -\\frac{\\ln r}{2\\pi}, \\qquad G_{\\text{dip}}(\\mathbf{r},\\mathbf{n}) = \\frac{\\mathbf{r}\\cdot\\mathbf{n}}{2\\pi r^2}, \\qquad \\frac{s}{d} < \\theta_{\\text{BH}}",
        note:
          "**GLOBE** [@globe2025] and **Erwin** [@erwin2025] achieve $O(N\\log M)$ scaling directly from surface geometry even when 15% of CAD faces are dropped.",
        citations: ["globe2025", "erwin2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab12-q1-fno-alias",
      title: "Why FNO Struggles on Stretched Airfoils",
      question:
        "Why do standard Fourier Neural Operators (FNO) struggle directly on a 20× stretched airfoil boundary-layer mesh?",
      options: [
        "Because Fast Fourier Transforms only handle linear 1D polynomials",
        "Because FFTs require uniform Cartesian grids whose coarse square cells blur thin anisotropic wall layers together",
        "Because FNO cannot pass signals more than 1 neighbor hop outward",
        "Because FNO always requires Barnes-Hut multipole threshold θ_BH"
      ],
      correctIndex: 1,
      hint: "Look at the red uniform grid squares sitting over the tightly packed blade boundary layer.",
      explanation:
        "Standard FFT-based FNO operates on uniform regular grids. Resolving micron-thin airfoil wall layers on a uniform grid would explode cell count, while keeping coarse squares aliases and erases near-wall gradients.",
      presetPatch: { arch: "fno", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "grid"],
      hudIndices: [0, 2]
    },
    {
      id: "lab12-q2-mgn-hops",
      title: "Receptive Field Tradeoff in MeshGraphNets",
      question:
        "What is the main computational limitation of local edge message passing (MeshGraphNets) on a million-cell CFD mesh?",
      options: [
        "It cannot conform to curved or unstructured CAD boundaries",
        "It automatically destroys global mass conservation inside wakes",
        "Each layer propagates information only 1 edge hop, requiring many sequential layers (O(k |E|)) to link distant nose and wake zones",
        "It requires all cells to share identical side length Δx"
      ],
      correctIndex: 2,
      hint: "Compare how far k = 3 hops vs k = 6 hops reaches outward from query point q.",
      explanation:
        "MeshGraphNets conform beautifully to arbitrary stretched meshes, yet because communication is strictly local along mesh edges, elliptic pressure coupling across distant regions requires large hop depth k and high memory/compute cost.",
      presetPatch: { arch: "mgn", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab12-q3-bqwarp-bug",
      title: "Root Cause of BQWarp Directional Bias",
      question:
        "What causes the red centroid-bias arrow in an unpatched BQWarp 5×5 hash-grid ball query inside a dense boundary layer?",
      options: [
        "Using too large a global Transolver slice count M",
        "Setting Barnes-Hut threshold θ_BH greater than 1.0",
        "Sorting all 25 cells strictly by true radial distance before truncating at K",
        "Scanning hash offsets in fixed lexicographic order and stopping early once K neighbors are found in negative-offset cells"
      ],
      correctIndex: 3,
      hint: "Check how many of the 25 cells get visited before early termination fires inside packed wall rings.",
      explanation:
        "Inside tightly packed wall layers, a single early hash cell near (−2, −2) can already hold K points. Breaking out of the loop early omits closer neighbors in positive offsets, systematically skewing the gathered stencil centroid.",
      presetPatch: { arch: "bqwarp", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "stencil"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab12-q4-transolver-complexity",
      title: "How Transolver Reaches O(N M) Global Mixing",
      question:
        "How do Transolver and FLARE++ achieve global communication across N mesh nodes without paying O(N²) all-to-all attention?",
      options: [
        "By softly projecting all N mesh nodes into M ≪ N shared physics-state slice tokens and running global attention across those M tokens",
        "By deleting 99% of mesh nodes randomly before running attention",
        "By restricting every node to talk only to its 4 nearest Cartesian neighbors",
        "By forcing every airfoil node to share one single constant pressure"
      ],
      correctIndex: 0,
      hint: "Read the colored routing arcs connecting distant wing regions to shared slice tokens.",
      explanation:
        "Softly assigning nodes via softmax weights onto M learned physics tokens (M ≪ N) mixes nose, suction peak, and wake states globally inside a compact M × M attention step, cutting total cost from O(N²) to O(N M).",
      presetPatch: { arch: "transolver", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 6, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "slices"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab12-q5-barnes-hut-theta",
      title: "Tuning Barnes-Hut Opening Angle θ_BH",
      question:
        "In GLOBE's Barnes-Hut criterion s/d < θ_BH (cluster size s divided by distance d), what happens when you INCREASE θ_BH?",
      options: [
        "Every single face panel switches to exact dense pairwise rays",
        "More distant panel clusters satisfy s/d < θ_BH and collapse into faster multipole approximations, trading a bit of accuracy for speed",
        "Dirty CAD panels immediately disappear and force volume meshing",
        "Attention complexity jumps from O(N log M) up to O(N³)"
      ],
      correctIndex: 1,
      hint: "If threshold θ_BH gets larger, does the test s/d < θ_BH pass MORE easily or LESS easily?",
      explanation:
        "Raising θ_BH makes the opening criterion more permissive, grouping larger or closer surface clusters into single multipole summaries. That lowers exact ray evaluations for faster speed at a slight trade in far-field approximation error.",
      presetPatch: { arch: "globe", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.85, corruptCad: false },
      visibleLayers: ["mesh", "multipole"],
      hudIndices: [1, 3]
    }
  ],
  diveDeeper: [
    {
      id: "fno-deeponet-mgn",
      title: "FNO, DeepONet & MeshGraphNets",
      category: "architecture",
      formula:
        "(\\mathcal{K}\\phi)(x) = \\mathcal{F}^{-1}\\!\\big(R_\\theta \\cdot \\mathcal{F}(\\phi)\\big)(x), \\qquad m_{ij} = \\psi(x_i, x_j, e_{ij})",
      markdown:
        "**FNO** learns global spectral multipliers on uniform grids [@li2021fno], while **DeepONet** approximates operators via branch/trunk inner products [@lu2021deeponet]. **MeshGraphNets** [@pfaff2021] generalize to arbitrary CAD meshes via edge message passing, trading $O(k)$ propagation depth for boundary-layer conformity.",
      citations: ["li2021fno", "lu2021deeponet", "pfaff2021"]
    },
    {
      id: "bqwarp-geotransolver",
      title: "BQWarp HashGrid & GeoTransolver / GALE",
      category: "systems",
      formula:
        "\\Delta x_{\\text{cell}} = \\frac{r}{2}, \\qquad \\text{bias}(\\mathbf{q}) = \\frac{1}{K}\\sum_{j \\in \\text{first-}K} (\\mathbf{x}_j - \\mathbf{q}) \\neq \\mathbf{0}",
      markdown:
        "GPU ball-query kernels (`BQWarp`) accelerate point-to-grid transfer using $5^3$ hash stencils, but early termination on $K$ introduces directional bias in anisotropic $y^+$ meshes. **GeoTransolver** [@geotransolver2025] combines GALE geometry-aware cross-attention with multiscale ball projections to anchor predictions onto surface geometry.",
      citations: ["geotransolver2025"]
    },
    {
      id: "transolver-globe-erwin",
      title: "Transolver, FLARE++, GLOBE, Erwin & AB-UPT",
      category: "architecture",
      formula:
        "Z = \\text{Softmax}\\!\\left(\\frac{X W_s}{\\tau}\\right)^T\\! X \\in \\mathbb{R}^{M \\times C}, \\qquad \\text{Cost}: O(NM) \\text{ or } O(N\\log M)",
      markdown:
        "**Transolver** [@wu2024transolver] and **FLARE++** [@flare2025] compress $N$ nodes into $M$ physics-aware tokens for linear-time global attention, while **AB-UPT** [@abupt2025] decouples surface and volume anchors. Tree/kernel methods **Erwin** [@erwin2025] and **GLOBE** [@globe2025] scale via ball-tree attention and Barnes-Hut Green's multipoles without needing a watertight volume mesh.",
      citations: ["wu2024transolver", "flare2025", "globe2025", "erwin2025", "abupt2025"]
    }
  ],
  initSim: () => ({
    mesh: buildStretchedAirfoilMesh(),
    qx: -0.22,
    qy: 0.08,
    pulse: 0
  }),
  stepSim: (sim, dt) => {
    sim.pulse = (sim.pulse + dt) % 1000;
  },
  resetSim: (sim) => {
    sim.qx = -0.22;
    sim.qy = 0.08;
    sim.pulse = 0;
  },
  getHud: (sim, params) => {
    const arch = String(params.arch ?? "bqwarp") as ArchMode;
    const N = sim.mesh.nodes.length;

    if (arch === "fno") {
      return [
        { label: "Architecture", value: "FNO (FFT)", tone: "blue" },
        { label: "Complexity", value: "O(N log N)", tone: "blue" },
        { label: "BL Resolution", value: "Aliased (12×)", tone: "red" },
        { label: "Mesh Nodes", value: String(N), tone: "ink" }
      ];
    }
    if (arch === "mgn") {
      const hops = clamp(Number(params.hops ?? 3), 1, 10);
      const seed = findNearestNode(sim.mesh.nodes, sim.qx, sim.qy);
      const kh = computeKHop(sim.mesh.adj, seed, hops);
      return [
        { label: "Architecture", value: "MeshGraphNet", tone: "purple" },
        { label: "Hops k", value: String(hops), tone: "purple" },
        {
          label: "Reached",
          value: `${Math.round((kh.reachedCount / N) * 100)}%`,
          tone: "blue"
        },
        { label: "Complexity", value: "O(k·|E|)", tone: "ink" }
      ];
    }
    if (arch === "bqwarp") {
      const radius = clamp(Number(params.radius ?? 0.24), 0.12, 0.4);
      const K = clamp(Number(params.kNeighbors ?? 10), 4, 16);
      const fix = Boolean(params.fixSymmetric ?? false);
      const bq = runBQWarpStencil(sim.mesh.nodes, [sim.qx, sim.qy], radius, K, fix);
      return [
        {
          label: "Stencil",
          value: fix ? "Symmetric" : "5×5 Lex",
          tone: fix ? "green" : "red"
        },
        {
          label: "Bias ||Δx̄||",
          value: bq.biasMagnitude.toFixed(3),
          tone: bq.biasMagnitude > 0.04 && !fix ? "red" : "green"
        },
        {
          label: "Cells Scanned",
          value: `${bq.visitedCells.length}/25`,
          tone: bq.saturatedEarly ? "amber" : "blue"
        },
        {
          label: "Gathered",
          value: `${bq.gatheredIndices.length}/${K}`,
          tone: "ink"
        }
      ];
    }
    if (arch === "transolver") {
      const M = clamp(Number(params.slices ?? 5), 3, 8);
      return [
        { label: "Architecture", value: "Transolver", tone: "purple" },
        { label: "Physics Slices", value: `M = ${M}`, tone: "purple" },
        { label: "Attention", value: "O(N·M)", tone: "green" },
        { label: "Speedup vs N²", value: `${Math.round(N / M)}×`, tone: "blue" }
      ];
    }

    const thetaBH = clamp(Number(params.thetaBH ?? 0.55), 0.25, 1.1);
    const corrupt = Boolean(params.corruptCad ?? false);
    const gl = computeGlobeBarnesHut(
      sim.mesh.faces,
      [sim.qx, sim.qy],
      thetaBH,
      corrupt ? 0.15 : 0
    );
    return [
      { label: "Architecture", value: "GLOBE (BH)", tone: "green" },
      { label: "Near / Far", value: `${gl.exactFaceInteractions.length} / ${gl.multipoleInteractions.length}`, tone: "blue" },
      {
        label: "CAD Status",
        value: corrupt ? `-15% (${(gl.relativeCadError * 100).toFixed(1)}% err)` : "Watertight",
        tone: corrupt ? "amber" : "green"
      },
      { label: "Complexity", value: "O(N log M)", tone: "ink" }
    ];
  },
  getHandles: (safe, state) => {
    if (!isHandleFocused(state, "query")) return [];
    const outer = insetSafe(safe, 16);
    const inner = getMeshInnerRect(outer);
    const tf = getMeshTransform(inner);
    const [rawPx, rawPy] = tf.toPx(state.sim.qx, state.sim.qy);
    const px = clamp(rawPx, inner.x + 16, inner.x + inner.w - 16);
    const py = clamp(rawPy, inner.y + 16, inner.y + inner.h - 24);
    return [
      {
        id: "query",
        x: px,
        y: py,
        radius: 9,
        label: "Query q"
      }
    ];
  },
  onDrag: (handleId, ctx, sim) => {
    if (handleId !== "query") return;
    const outer = insetSafe(ctx.safe, 16);
    const inner = getMeshInnerRect(outer);
    const tf = getMeshTransform(inner);
    const [mx, my] = tf.toMesh(ctx.x, ctx.y);
    sim.qx = mx;
    sim.qy = my;
  },
  draw: (ctx, safe, state) => {
    const arch = String(state.params.arch ?? "bqwarp") as ArchMode;
    const outer = insetSafe(safe, 16);
    const titleMap: Record<ArchMode, string> = {
      fno: "FNO Uniform FFT Grid vs 20× Mesh",
      mgn: "MeshGraphNet k-Hop Stencil",
      bqwarp: "BQWarp 5×5 HashGrid Query",
      transolver: "Transolver Physics-Slice Tokens",
      globe: "GLOBE Barnes-Hut & CAD Kernels"
    };
    const accentMap: Record<ArchMode, string> = {
      fno: PALETTE.blue,
      mgn: PALETTE.purple,
      bqwarp: Boolean(state.params.fixSymmetric) ? PALETTE.green : PALETTE.red,
      transolver: PALETTE.purple,
      globe: PALETTE.green
    };

    const inner = drawPanelFrame(
      ctx,
      outer.x,
      outer.y,
      outer.w,
      outer.h,
      titleMap[arch],
      `N=${state.sim.mesh.nodes.length} · 20× BL`,
      accentMap[arch]
    );

    const tf = getMeshTransform(inner);
    const { mesh } = state.sim;
    const pillBounds = {
      x: inner.x + 4,
      y: inner.y + 2,
      w: Math.max(60, inner.w - 8),
      h: Math.max(30, inner.h - 4)
    };

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    // Base unstructured mesh edges (faint)
    if (hasLayer(state, "mesh")) {
      ctx.strokeStyle =
        arch === "mgn" ? "rgba(15, 23, 42, 0.14)" : "rgba(15, 23, 42, 0.065)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const [u, v] of mesh.edges) {
        const [x1, y1] = tf.toPx(mesh.nodes[u].x, mesh.nodes[u].y);
        const [x2, y2] = tf.toPx(mesh.nodes[v].x, mesh.nodes[v].y);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
    }

    // Architecture-specific overlay BEFORE nodes
    if (arch === "fno" && hasLayer(state, "grid")) {
      // Uniform 14x10 FFT grid
      const cols = 14;
      const rows = 10;
      const xMin = -1.0;
      const xMax = 1.0;
      const yMin = -0.8;
      const yMax = 0.8;
      const dx = (xMax - xMin) / cols;
      const dy = (yMax - yMin) / rows;

      for (let c = 0; c < cols; c++) {
        for (let r = 0; r < rows; r++) {
          const cx0 = xMin + c * dx;
          const cy0 = yMin + r * dy;
          const [px0, py0] = tf.toPx(cx0, cy0 + dy);
          const [px1, py1] = tf.toPx(cx0 + dx, cy0);
          // Flag cells that straddle thin airfoil wall
          const midX = cx0 + 0.5 * dx;
          const midY = cy0 + 0.5 * dy;
          const hitsWall = midX > -0.6 && midX < 0.3 && Math.abs(midY) < 0.18;
          if (hitsWall) {
            ctx.fillStyle = "rgba(227, 73, 72, 0.12)";
            ctx.fillRect(px0, py0, px1 - px0, py1 - py0);
          }
          ctx.strokeStyle = hitsWall
            ? "rgba(227, 73, 72, 0.45)"
            : "rgba(42, 120, 214, 0.25)";
          ctx.lineWidth = hitsWall ? 1.2 : 0.9;
          ctx.strokeRect(px0, py0, px1 - px0, py1 - py0);
        }
      }
      drawPillLabel(
        ctx,
        inner.w < 360
          ? "Red FFT cells alias wall boundary layer"
          : "Red FFT cells alias 20× packed wall boundary layer",
        inner.cx,
        inner.y + inner.h - 14,
        {
          color: PALETTE.red,
          border: `${PALETTE.red}66`,
          maxWidth: pillBounds.w,
          bounds: pillBounds
        }
      );
    }

    if (arch === "bqwarp" && hasLayer(state, "stencil")) {
      const radius = clamp(Number(state.params.radius ?? 0.24), 0.12, 0.4);
      const K = clamp(Number(state.params.kNeighbors ?? 10), 4, 16);
      const fix = Boolean(state.params.fixSymmetric ?? false);
      const bq = runBQWarpStencil(mesh.nodes, [state.sim.qx, state.sim.qy], radius, K, fix);
      const cw = bq.cellWidth;

      // Draw full 5x5 grid around queryCell, highlighting visited cells
      const visitedSet = new Set(bq.visitedCells.map(([cx, cy]) => `${cx},${cy}`));
      for (let dx = -2; dx <= 2; dx++) {
        for (let dy = -2; dy <= 2; dy++) {
          const cx = bq.queryCell[0] + dx;
          const cy = bq.queryCell[1] + dy;
          const wx0 = cx * cw;
          const wy0 = cy * cw;
          const [px0, py0] = tf.toPx(wx0, wy0 + cw);
          const [px1, py1] = tf.toPx(wx0 + cw, wy0);
          const visited = visitedSet.has(`${cx},${cy}`);
          ctx.fillStyle = visited
            ? fix
              ? "rgba(27, 175, 122, 0.10)"
              : "rgba(235, 104, 52, 0.12)"
            : "rgba(148, 163, 184, 0.05)";
          ctx.fillRect(px0, py0, px1 - px0, py1 - py0);
          ctx.strokeStyle = visited
            ? fix
              ? "rgba(27, 175, 122, 0.55)"
              : "rgba(235, 104, 52, 0.5)"
            : "rgba(148, 163, 184, 0.35)";
          ctx.lineWidth = 1;
          ctx.strokeRect(px0, py0, px1 - px0, py1 - py0);
        }
      }

      // Search ball radius circle
      const [qxPx, qyPx] = tf.toPx(state.sim.qx, state.sim.qy);
      const rPx = radius * tf.scale;
      ctx.save();
      ctx.beginPath();
      ctx.arc(qxPx, qyPx, rPx, 0, Math.PI * 2);
      ctx.strokeStyle = fix ? PALETTE.green : PALETTE.orange;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.restore();

      // Spokes to K gathered neighbors
      for (const id of bq.gatheredIndices) {
        const [nxPx, nyPx] = tf.toPx(mesh.nodes[id].x, mesh.nodes[id].y);
        ctx.strokeStyle = fix ? "rgba(27, 175, 122, 0.55)" : "rgba(227, 73, 72, 0.55)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(qxPx, qyPx);
        ctx.lineTo(nxPx, nyPx);
        ctx.stroke();
      }

      // Mean bias vector arrow!
      const [bxPx, byPx] = tf.toPx(
        state.sim.qx + bq.biasVec[0] * 1.4,
        state.sim.qy + bq.biasVec[1] * 1.4
      );
      if (bq.biasMagnitude > 0.015) {
        drawArrow(ctx, qxPx, qyPx, bxPx, byPx, {
          color: fix ? PALETTE.green : PALETTE.red,
          lineWidth: 2.6,
          headLen: 9
        });
      }

      drawPillLabel(
        ctx,
        fix
          ? `Symmetric 5×5: ||bias|| = ${bq.biasMagnitude.toFixed(3)}`
          : `Early break (${bq.visitedCells.length}/25 cells): ||bias|| = ${bq.biasMagnitude.toFixed(3)}`,
        inner.cx,
        inner.y + inner.h - 14,
        {
          color: fix ? PALETTE.green : PALETTE.red,
          border: fix ? `${PALETTE.green}66` : `${PALETTE.red}66`,
          maxWidth: pillBounds.w,
          bounds: pillBounds
        }
      );
    }

    if (arch === "transolver" && hasLayer(state, "slices")) {
      const M = clamp(Number(state.params.slices ?? 5), 3, 8);
      const tr = computeTransolverSlices(mesh.nodes, M);

      // Draw curved attention routing beams from subset of nodes to slice token centers
      for (let i = 0; i < mesh.nodes.length; i += 2) {
        const n = mesh.nodes[i];
        const s = tr.dominantSlice[i];
        const [sx, sy] = tr.sliceCenters[s];
        const [x1, y1] = tf.toPx(n.x, n.y);
        const [x2, y2] = tf.toPx(sx, sy);
        const col = SLICE_COLORS[s % SLICE_COLORS.length];
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.24;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(0.5 * (x1 + x2), 0.5 * (y1 + y2) - 16, x2, y2);
        ctx.stroke();
        ctx.restore();
      }
    }

    if (arch === "globe" && hasLayer(state, "multipole")) {
      const thetaBH = clamp(Number(state.params.thetaBH ?? 0.55), 0.25, 1.1);
      const corrupt = Boolean(state.params.corruptCad ?? false);
      const gl = computeGlobeBarnesHut(
        mesh.faces,
        [state.sim.qx, state.sim.qy],
        thetaBH,
        corrupt ? 0.15 : 0
      );
      const [qxPx, qyPx] = tf.toPx(state.sim.qx, state.sim.qy);

      // Far-field LBVH multipole boxes and rays
      for (const c of gl.clusters) {
        const [bx0, by0] = tf.toPx(c.minX, c.maxY);
        const [bx1, by1] = tf.toPx(c.maxX, c.minY);
        const [cxPx, cyPx] = tf.toPx(c.cx, c.cy);

        if (c.isFarField) {
          ctx.save();
          ctx.strokeStyle = "rgba(42, 120, 214, 0.55)";
          ctx.fillStyle = "rgba(42, 120, 214, 0.08)";
          ctx.lineWidth = 1.2;
          ctx.setLineDash([4, 3]);
          ctx.fillRect(bx0 - 4, by0 - 4, bx1 - bx0 + 8, by1 - by0 + 8);
          ctx.strokeRect(bx0 - 4, by0 - 4, bx1 - bx0 + 8, by1 - by0 + 8);
          ctx.restore();

          // Multipole ray
          ctx.save();
          ctx.strokeStyle = PALETTE.blue;
          ctx.lineWidth = 2.1;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.moveTo(qxPx, qyPx);
          ctx.lineTo(cxPx, cyPx);
          ctx.stroke();
          ctx.restore();

          ctx.fillStyle = PALETTE.blue;
          ctx.beginPath();
          ctx.arc(cxPx, cyPx, 4.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Near-field exact Green's rays
      for (const fid of gl.exactFaceInteractions) {
        const f = mesh.faces[fid];
        const [fxPx, fyPx] = tf.toPx(f.mx, f.my);
        ctx.strokeStyle = "rgba(235, 104, 52, 0.65)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(qxPx, qyPx);
        ctx.lineTo(fxPx, fyPx);
        ctx.stroke();
      }

      drawPillLabel(
        ctx,
        inner.w < 360
          ? `Near: ${gl.exactFaceInteractions.length} · Far: ${gl.multipoleInteractions.length} clusters`
          : `Exact Near: ${gl.exactFaceInteractions.length} faces · Multipole Far: ${gl.multipoleInteractions.length} clusters`,
        inner.cx,
        inner.y + inner.h - 14,
        {
          color: PALETTE.green,
          border: `${PALETTE.green}66`,
          maxWidth: pillBounds.w,
          bounds: pillBounds
        }
      );
    }

    // Airfoil solid silhouette & CAD faces
    ctx.beginPath();
    mesh.airfoilOutline.forEach(([ax, ay], idx) => {
      const [px, py] = tf.toPx(ax, ay);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = "#f1f5f9";
    ctx.fill();
    ctx.strokeStyle = arch === "globe" ? PALETTE.mute : PALETTE.ink;
    ctx.lineWidth = arch === "globe" ? 1 : 2;
    ctx.stroke();

    if (arch === "globe" && hasLayer(state, "multipole")) {
      const corrupt = Boolean(state.params.corruptCad ?? false);
      const gl = computeGlobeBarnesHut(
        mesh.faces,
        [state.sim.qx, state.sim.qy],
        clamp(Number(state.params.thetaBH ?? 0.55), 0.25, 1.1),
        corrupt ? 0.15 : 0
      );
      const droppedSet = new Set(gl.droppedFaceIds);
      for (const f of mesh.faces) {
        const [x1, y1] = tf.toPx(f.x1, f.y1);
        const [x2, y2] = tf.toPx(f.x2, f.y2);
        ctx.save();
        if (droppedSet.has(f.id)) {
          ctx.strokeStyle = PALETTE.red;
          ctx.lineWidth = 2;
          ctx.setLineDash([2, 3]);
        } else {
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 2.4;
        }
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Draw mesh nodes colored by architecture
    let mgnHopDist: number[] | null = null;
    let bqGathered: Set<number> | null = null;
    let trSlices: number[] | null = null;
    let trCenters: [number, number][] = [];

    if (arch === "mgn") {
      const hops = clamp(Number(state.params.hops ?? 3), 1, 10);
      const seed = findNearestNode(mesh.nodes, state.sim.qx, state.sim.qy);
      mgnHopDist = computeKHop(mesh.adj, seed, hops).hopDist;
      drawPillLabel(
        ctx,
        `${hops}-Hop BFS Reached ${mgnHopDist.filter((d) => d >= 0).length}/${mesh.nodes.length} nodes`,
        inner.cx,
        inner.y + inner.h - 14,
        {
          color: PALETTE.purple,
          border: `${PALETTE.purple}66`,
          maxWidth: pillBounds.w,
          bounds: pillBounds
        }
      );
    } else if (arch === "bqwarp") {
      const radius = clamp(Number(state.params.radius ?? 0.24), 0.12, 0.4);
      const K = clamp(Number(state.params.kNeighbors ?? 10), 4, 16);
      const fix = Boolean(state.params.fixSymmetric ?? false);
      bqGathered = new Set(
        runBQWarpStencil(mesh.nodes, [state.sim.qx, state.sim.qy], radius, K, fix).gatheredIndices
      );
    } else if (arch === "transolver") {
      const M = clamp(Number(state.params.slices ?? 5), 3, 8);
      const tr = computeTransolverSlices(mesh.nodes, M);
      trSlices = tr.dominantSlice;
      trCenters = tr.sliceCenters;
      drawPillLabel(
        ctx,
        `M=${M} Physics Tokens · O(NM) Softmax Routing`,
        inner.cx,
        inner.y + inner.h - 14,
        {
          color: PALETTE.purple,
          border: `${PALETTE.purple}66`,
          maxWidth: pillBounds.w,
          bounds: pillBounds
        }
      );
    }

    for (let i = 0; i < mesh.nodes.length; i++) {
      const n = mesh.nodes[i];
      const [px, py] = tf.toPx(n.x, n.y);
      let color: string = PALETTE.slate;
      let r = inner.w < 460 ? 2.2 : 2.6;
      let alpha = 0.72;

      if (mgnHopDist) {
        const hd = mgnHopDist[i];
        if (hd === 0) {
          color = PALETTE.orange;
          r = inner.w < 460 ? 4.2 : 5;
          alpha = 1;
        } else if (hd > 0) {
          color = hd <= 2 ? PALETTE.purple : PALETTE.blue;
          r = inner.w < 460 ? 3.1 : 3.6;
          alpha = 0.92;
        } else {
          color = PALETTE.mute;
          r = 2.0;
          alpha = 0.4;
        }
      } else if (bqGathered) {
        if (bqGathered.has(i)) {
          color = Boolean(state.params.fixSymmetric) ? PALETTE.green : PALETTE.red;
          r = inner.w < 460 ? 3.5 : 4.2;
          alpha = 1;
        } else {
          color = PALETTE.mute;
          r = 2.0;
          alpha = 0.45;
        }
      } else if (trSlices) {
        const s = trSlices[i];
        color = SLICE_COLORS[s % SLICE_COLORS.length];
        r = inner.w < 460 ? 2.6 : 3.1;
        alpha = 0.88;
      } else if (arch === "globe") {
        color = PALETTE.mute;
        r = 2.0;
        alpha = 0.35;
      }

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    if (arch === "transolver" && hasLayer(state, "slices")) {
      const M = clamp(Number(state.params.slices ?? 5), 3, 8);
      const compactPill = inner.w < 460;
      for (let s = 0; s < M; s++) {
        const [sx, sy] = trCenters[s];
        const [px, py] = tf.toPx(sx, sy);
        const col = SLICE_COLORS[s % SLICE_COLORS.length];
        drawPillLabel(ctx, `T${s + 1}`, px, py, {
          color: "#ffffff",
          bg: col,
          border: col,
          font: compactPill
            ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
            : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace',
          padX: compactPill ? 5 : 7,
          padY: compactPill ? 2 : 3,
          bounds: pillBounds
        });
      }
    }

    ctx.restore();

    const handles = lab12NeuralOperators.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: accentMap[arch],
        labelOffsetY: h.y < inner.y + 34 ? 22 : -22,
        bounds: inner
      });
    }
  },
  Inspector: Lab12Inspector
};
