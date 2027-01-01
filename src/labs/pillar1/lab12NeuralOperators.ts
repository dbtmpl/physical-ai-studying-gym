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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Neural Operators",
      body: "Imagine tweaking the curve of an aircraft wing and waiting two full days on a compute cluster just to learn whether drag went up or down. In this lab, you will explore how modern **neural operators** predict full aerodynamic pressure and velocity fields in milliseconds, and why real-world wing meshes break naive architectures. You will compare grid-bound Fourier layers against geometry-aware tokenizers on irregular designs.",
      callout: "Compare uniform FFT grids, k-hop GNNs, BQWarp hash-stencil bias, Transolver physics slices, and GLOBE Barnes-Hut kernels on a 20× stretched airfoil mesh.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-why-neural-ops",
      kicker: "Operator Learning",
      title: "Why Engineers Want Millisecond Neural Operators",
      body: "On screen right now is a 2D airfoil silhouette wrapped in an **unstructured mesh** along one **chord** $c$ (its front-to-back length). Look closely at the mesh rings hugging the wing: they pack `20` times tighter against the curved wall than out in open air so a solver can resolve sticky boundary friction. A neural operator $\\mathcal{G}_\\theta: a \\mapsto u$ learns to map that input geometry or boundary field $a(x)$ straight to the full flow solution $u(x)$.\n\nWhy does architecture choice make or break these models? Real aerospace meshes carry $N$ nodes ranging from hundreds of thousands to tens of millions. As a concrete gut check, at $N = 10^6$ nodes, a linear $O(N)$ layer performs roughly a million operations, whereas an all-pairs $O(N^2)$ layer explodes to a trillion node pairs and runs out of GPU memory immediately. Over the next five slides, we trace how five major neural operator families balance tight wall resolution against fast global scaling.",
      callout: "Notice how mesh rings crowd 20x tighter against the airfoil wall than in the far field, creating extreme multiscale geometry.",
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
      body: "Slide 1 introduced our `20` times stretched airfoil mesh. Now let us try the simplest, most famous neural operator idea first: drop the wing onto a regular square grid and mix the entire flow globally using sine and cosine waves.\n\nThat is the **Fourier Neural Operator (FNO)**. Using the **Fast Fourier Transform (FFT)** in $O(N \\log N)$ time, it converts a field $\\phi$ into wave frequencies, multiplies the lowest frequencies by learned weights $R_\\theta$ (**spectral mode truncation**), and transforms back: $(\\mathcal{K}\\phi)(x) = \\mathcal{F}^{-1}(R_\\theta \\cdot \\mathcal{F}\\phi)(x)$. Because every wave spans the whole domain, a single layer links nose to tail globally.\n\nNow look at the red squares sitting along the curved airfoil wall on screen. Because a standard FFT requires a uniform square grid, each coarse box smears slow sticky wall air together with fast outer air. That discretization artifact is called **aliasing**, and it erases the thin boundary layer we saw in Lab `1.1`. Later hybrids like **Geo-FNO** (warping coordinates onto a box) and **GINO** (wrapping a latent FFT core with graph layers) soften this mismatch, yet still trade sharp near-wall detail for grid regularity. Next, we drop regular squares completely and walk along the mesh edges themselves.",
      callout: "Red uniform FFT squares expose aliasing wherever coarse regular cells smear the tightly packed wall boundary layer.",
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
      body: "Slide 2 showed uniform FFT boxes aliasing the curved airfoil wall. To fix that geometry mismatch, why not skip square grids and pass information directly along the stretched mesh edges?\n\nPicture passing a note hand-to-hand down a crowded hallway: each person only hands it to an immediate neighbor. **MeshGraphNets (MGN)** works the exact same way on a mesh of nodes and $|E|$ edges. In each layer, node $i$ gathers learned messages $m_{ij} = \\psi(v_i, v_j, e_{ij})$ from direct neighbors $j$ using node features $v$ and relative edge offsets $e_{ij}$, running in $O(k |E|)$ time across $k$ layers.\n\nLook at the colored dots spreading from query point $q$ on screen. The **orange** dot is the nearest seed node, **purple** dots lie one to two hops away, **blue** dots lie three or more hops away, and **gray** dots remain completely unreached. MGN hugs curved boundary layers with zero grid aliasing, yet creeps only one ring per layer. Because subsonic pressure couples nose and trailing wake globally, deep message stacks run slowly and suffer **over-smoothing**, an ML artifact where repeated averaging blurs sharp gradients. Next, we jump across wider physical neighborhoods in a single GPU step.",
      callout: "Orange marks the seed node, purple marks 1 to 2 hops, blue marks 3+ hops, and gray nodes remain blind to query q.",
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
      body: "Slide 3 showed edge-by-edge graph layers creeping slowly across fine wall rings. To gather wider neighborhoods directly in space, GPU kernels like NVIDIA Warp's **BQWarp** sort mesh points into a spatial **hash grid** of bucket width $\\Delta x_{\\text{cell}} = r / 2$. That spacing guarantees every neighbor inside search radius $r$ sits within $\\pm 2$ buckets along each axis: a `5` by `5` tile patch in 2D, or `5` by `5` by `5` in 3D.\n\nNow watch how a seemingly harmless coding shortcut breaks right next to a solid wall. Look at the orange visited tiles and the bright red arrow shooting out of query $\\mathbf{q}$ on screen. To save memory, an unpatched kernel scans buckets row-by-row (**lexicographic** order) starting at $(-2, -2)$ and exits early the moment it collects $K$ points. Inside a `20` times packed boundary layer, the first negative-offset buckets overflow $K$ immediately. Closer points on the positive side never get visited, pulling the mean offset $\\Delta\\bar{\\mathbf{x}} = \\frac{1}{K}\\sum_{j=1}^K(\\mathbf{x}_j - \\mathbf{q})$ backward. That red **centroid bias** arrow $\\|\\Delta\\bar{\\mathbf{x}}\\|$ is a pure GPU search-order bug, never fluid physics. Next, we mix the entire wing globally in linear time.",
      callout: "The red centroid arrow exposes a GPU search-order artifact whenever early exit saturates inside dense negative-offset wall cells.",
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
      body: "Slides 3 and 4 showed that graph hops and ball queries stay local, yet subsonic pressure couples the wing nose and trailing wake globally. Standard transformer **self-attention** connects every node directly, but its $O(N^2)$ memory cost breaks GPUs on large meshes.\n\nHow do we connect a stadium full of $N$ people without everyone shaking hands with everyone else? Instead of $N^2$ conversations, each person sends a message to $M$ small regional committees, the committees confer, and they broadcast updates back. **Transolver** does the exact same thing with mesh features $X$: it computes **Softmax** routing weights $W = \\operatorname{Softmax}(X W_s / \\tau)$ (positive fractions summing to `1` per node) to pool all $N$ nodes into $M \\ll N$ shared **physics-slice tokens** $Z = W^\\top X$. Quick gut check: when $M = 5$ and $N = 10^5$, $O(NM)$ stays linear and runs tens of thousands of times faster than $O(N^2)$.\n\nLook at the colored pills labeled `T1` through `T5` and the curved arcs fanning across the airfoil. Nodes sharing similar physics (nose stagnation, upper suction, lower face, wake) pool into shared tokens, and low-rank variants like **FLARE++** run in roughly `10` milliseconds on an L4 GPU. Next, what if the CAD file is too broken to mesh at all?",
      callout: "Curved colored arcs show distant mesh nodes softly routing into shared physics tokens T1 through T5 for linear O(NM) global mixing.",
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
      body: "Slides 2 through 5 all assumed an engineer already spent hours building a clean volume mesh around the wing. In real manufacturing pipelines, **CAD** (Computer-Aided Design) shells often arrive non-**watertight** with missing or overlapping panels. Look at the dashed red gaps along the airfoil outline: that file-translation artifact crashes traditional volume meshers before CFD can even start. **GLOBE** skips volume meshing completely and computes physics straight from the $M$ raw surface panels.\n\nEvaluating every query point against every surface panel naively would cost $O(NM)$. How does GLOBE stay fast? Think of viewing a distant city skyline: you see nearby windows individually, yet distant skyscrapers blur into one glowing block. Nearby panels send exact orange **Green's monopole** ($G_{\\text{mono}} = -\\ln r / (2\\pi)$, radial pull at distance $r$) and **dipole** ($G_{\\text{dip}} = \\mathbf{r}\\cdot\\mathbf{n}/(2\\pi r^2)$, push along panel normal $\\mathbf{n}$) rays. Distant clusters of width $s$ at distance $d$ passing the **Barnes-Hut** test $s / d < \\theta_{\\text{BH}}$ merge into dashed blue **multipole boxes**. Quick gut check: when distance $d$ is huge relative to width $s$, $s/d$ is tiny, so one box replaces hundreds of panels, cutting cost to $O(N \\log M)$ even with `15%` missing faces. Now you take the controls.",
      callout: "Orange rays compute exact nearby panel kernels while dashed blue Barnes-Hut boxes summarize distant clusters even across missing red CAD faces.",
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
      body: "On screen right now, the uniform FFT grid of **FNO** sits directly over our `20` times stretched airfoil mesh. Red squares mark wall-aliasing cells that smear slow boundary air together with fast outer flow.\n\nAn aerodynamics engineer proposes dropping uniform FFT grids for a shallow `3`-layer edge-based graph operator. They claim following the stretched mesh kills aliasing *and* lets a near-wall query reach across the whole airfoil and wake in just `3` hops. Test both halves of that claim by comparing against the boundary-conforming graph operator, moving **Query q** between wall rings and wake, and finding a hop depth that actually spans broadly across the mesh.",
      tryPrompt:
        "Test the shallow-graph claim by moving from the aliased grid to the boundary-conforming mesh operator, dragging Query q between wall rings and wake, and finding a hop depth with broad mesh reach.",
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
        prompt: "Falsify the 3-hop global-reach claim on the boundary-conforming graph operator by reaching a depth that spans broadly across the airfoil mesh.",
        hint: "If edge message passing advances only one mesh ring per layer across tightly packed boundary layers, why does `3` hops stay trapped near the wall and how does reachability respond as hop depth $k$ grows?",
        check: (_sim, params) => params.arch === "mgn" && Number(params.hops ?? 3) >= 6,
        progressText: (sim, params) => {
          if (params.arch !== "mgn") return "Arch: FNO (switch to boundary-conforming graph)";
          const hops = clamp(Number(params.hops ?? 3), 1, 10);
          const seed = findNearestNode(sim.mesh.nodes, sim.qx, sim.qy);
          const kh = computeKHop(sim.mesh.adj, seed, hops);
          const pct = Math.round((kh.reachedCount / sim.mesh.nodes.length) * 100);
          return `MGN k=${hops} hops · ${pct}% of mesh reached`;
        }
      },
      whyExplanation:
        "You just uncovered the classic spectral-versus-graph tradeoff on stretched aerodynamic meshes. Regular FFT grids mix globally in one O(N log N) pass yet alias thin curved walls into coarse boxes (and warped Geo-FNO or graph-grid GINO hybrids still bottleneck on latent uniform grids). MeshGraphNets eliminate grid aliasing completely by walking along stretched wall edges, yet refuting the 3-hop claim shows the price: propagating subsonic pressure from nose to wake requires deep sequential O(k|E|) stacks that raise memory cost and risk over-smoothing.",
      takeaway:
        "Uniform FFT grids alias stretched boundary layers, whereas edge-based graph networks conform to curved walls at the price of slow hop-by-hop propagation.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "(\\mathcal{K}\\phi)(x) = \\mathcal{F}^{-1}\\!\\big(R_\\theta \\cdot \\mathcal{F}(\\phi)\\big)(x), \\qquad m_{ij} = \\psi(x_i, x_j, e_{ij})",
        note:
          "**FNO** mixes truncated Fourier modes in $O(N\\log N)$ and **DeepONet** splits branch and trunk bases, whereas **MeshGraphNets** propagate locally along mesh edges in $O(k|E|)$ hops.",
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
          body: "Step 1 showed that walking one mesh edge per layer takes many sequential hops to cross tightly packed wall rings. To leap straight to nearby points in physical space, GPU libraries like NVIDIA Warp use spatial **hash grids** inside a ball-query kernel called **BQWarp**. Each bucket has width $\\Delta x_{\\text{cell}} = r / 2$, so every candidate inside radius $r$ lies within $\\pm 2$ buckets along each axis: a `5` by `5` tile patch in 2D, or a `5` by `5` by `5` cube in 3D.\n\nWhy does a tiny coding shortcut break this fast kernel right next to a solid wall? When the GPU scans those `25` tiles row-by-row from $(-2, -2)$ and quits early once it gathers $K$ points, dense boundary-layer rings fill the quota inside the very first negative-offset tiles. Closer points on the positive side never get visited, pulling the average neighbor offset $\\|\\Delta\\bar{x}\\|$ sharply backward. Remember: this skew is a pure implementation bug in the search loop, not fluid physics. Next, you diagnose what truly eliminates it.",
          callout: "In packed boundary layers, early exit during lexicographic cell scanning skips closer neighbors in positive offsets and skews the stencil.",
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
      body: "The previous bridge showed how lexicographic early exit creates directional skew inside packed boundary layers. Right now on screen, BQWarp's `5` by `5` hash stencil visits only a fraction of its `25` tiles around **Query q**, firing a bright red centroid-bias arrow $\\|\\Delta\\bar{x}\\|$ toward negative offsets.\n\nA GPU developer argues that this red directional bias is simply caused by picking too small a search radius $r$ or neighbor cap $K$, so tuning $r$ or $K$ alone under the existing scan loop should center the stencil cleanly. Test that claim by dragging **Query q** along the packed wall rings and probing $r$ and $K$, then find the configuration that actually inspects all `25` hash tiles fairly and collapses directional bias.",
      tryPrompt:
        "Test whether tuning radius or neighbor cap removes directional bias inside the packed wall rings, then establish an unbiased full-cell neighborhood around Query q.",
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
        prompt: "Eliminate the negative-octant centroid bias so all 25 hash tiles compete fairly by true radial distance.",
        hint: "If lexicographic early exit stops as soon as the first negative-offset cells hold $K$ points, why does tuning $r$ or $K$ leave positive-offset tiles unvisited, and which stencil rule inspects all `25` buckets?",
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
        "You just refuted the radius-tuning excuse and fixed a subtle GPU kernel bug that quietly corrupts wall-shear surrogates. Widening r or raising K under early-exit lexicographic scanning still overflows K inside the first dense negative-offset wall cells, leaving positive-offset neighbors unvisited. Visiting all 25 tiles (or 125 cubes in 3D) and retaining the K nearest candidates by Euclidean distance restores rotational symmetry and collapses ||Delta x-bar||, at only a modest per-thread scan cost since hash ball queries are memory-bandwidth bound on L4 GPUs.",
      takeaway:
        "Early-exit lexicographic hash queries silently bias dense boundary-layer stencils toward negative offsets until all cells are scanned and sorted radially.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\Delta x_{\\text{cell}} = \\frac{r}{2}, \\qquad \\text{bias}(\\mathbf{q}) = \\frac{1}{K}\\sum_{j \\in \\text{first-}K} (\\mathbf{x}_j - \\mathbf{q}) \\neq \\mathbf{0}",
        note:
          "Inspecting the full $5^2$ slice (or $5^3$ 3D kernel) and sorting candidates by Euclidean distance restores isotropic neighbor selection in multiscale ball-query projections.",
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
          body: "Step 2 fixed directional skew inside a local ball query, yet any fixed radius $r$ still leaves the airfoil nose and distant trailing wake blind to each other in one layer. In subsonic airflow, pressure shifts near the tail change lift all the way up at the nose. Neural operators therefore need fast global coupling without paying the $O(N^2)$ memory wall of full all-to-all attention.\n\n**Transolver** solves this by learning a soft bottleneck of $M$ shared **physics-slice tokens** ($T_1$ through $T_M$). Every mesh node computes **Softmax** routing weights (positive fractions summing to `1`) that project its features onto tokens representing distinct flow zones, such as nose stagnation, upper suction, lower recovery, and wake shear. Running self-attention across just those $M$ tokens mixes the whole wing globally in linear $O(NM)$ time before broadcasting back to every node. Next, you test how token capacity trades zone resolution against global speedup.",
          callout: "Colored routing arcs show distant mesh regions pooling into shared global physics tokens before broadcasting back in O(NM) time.",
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
      body: "The previous bridge showed how Softmax routing onto $M$ physics-slice tokens replaces $O(N^2)$ all-pairs attention with linear $O(N M)$ mixing. On screen right now, `5` colored tokens span the airfoil nose, curved surfaces, and outer wake, delivering a large compression factor over $N^2$.\n\nA teammate argues that adding more physics tokens would immediately destroy linear $O(N M)$ scaling, whereas `5` tokens already isolate every sharp aerodynamic zone without blending opposing gradients together. Test both sides of that claim by exploring a finer partition of physics tokens while dragging **Query q** across the suction peak and trailing wake to inspect how regimes separate and how much compression versus $N^2$ remains.",
      tryPrompt:
        "Test the token-budget claim by exploring a finer partition of shared physics-slice tokens and dragging Query q to inspect how aerodynamic zones separate while checking compression versus $N^2$.",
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
        prompt: "Falsify the 5-token ceiling claim by partitioning the airfoil and wake into a finer physics-slice bank while preserving $M \\ll N$ linear attention compression.",
        hint: "In $O(NM + M^2)$ slice attention where $M \\ll N$, how does splitting coarse tokens into a finer bank affect wake-versus-suction separation compared to the massive $N/M$ speedup over $N^2$?",
        check: (_sim, params) => Number(params.slices ?? 5) >= 7,
        progressText: (sim, params) => {
          const M = clamp(Number(params.slices ?? 5), 3, 8);
          const N = sim.mesh.nodes.length;
          return `Slices M = ${M} · ${Math.round(N / M)}× attention compression vs N²`;
        }
      },
      whyExplanation:
        "You just demonstrated how slice count M controls the rank-versus-speed tradeoff in physics-attention transformers. Projecting N mesh nodes onto M learned tokens couples leading edge, suction peak, and far wake in O(NM + M^2) time instead of O(N^2). Increasing M dedicates separate tokens to sharp pressure and shear sub-regimes while keeping M << N so massive N/M compression survives intact; the honest engineering limit is that pushing M too large eventually restores quadratic M^2 overhead inside token self-attention.",
      takeaway:
        "Softly routing N mesh nodes through M learned physics-slice tokens achieves global aerodynamic coupling in linear O(NM) complexity.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "Z = \\operatorname{Softmax}\\!\\left(\\frac{X W_s}{\\tau}\\right)^{\\!T} X \\in \\mathbb{R}^{M \\times C}, \\qquad \\text{Cost}: O(NM) \\ll O(N^2)",
        note:
          "**Transolver**, **FLARE++**, **GeoTransolver**, and **AB-UPT** compress $N$ unstructured mesh nodes into $M \\ll N$ latent physical tokens for linear-time global mixing.",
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
          body: "Steps 1 through 3 all relied on an existing volume mesh filling the air around the wing. Yet in automotive and aerospace workflows, building a clean volume mesh from raw **CAD** geometry is often the slowest human bottleneck. Exported shells frequently arrive with missing faces, tiny cracks, or non-watertight seams that crash mesh generators.\n\n**GLOBE** skips volume meshing completely and evaluates physics straight from the $M$ surface panels. Nearby panels send exact orange **Green's monopole** (radial source) and **dipole** (oriented normal-flux) rays. Whenever a distant cluster of width $s$ at distance $d$ passes the **Barnes-Hut** test $s / d < \\theta_{\\text{BH}}$, GLOBE merges that whole cluster into one dashed blue multipole box, cutting total query cost to $O(N \\log M)$. Next, you stress-test this surface operator against damaged non-watertight CAD.",
          callout: "Orange rays evaluate nearby surface panels exactly while dashed blue Barnes-Hut clusters compress distant CAD geometry in O(N log M).",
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
      body: "The previous bridge introduced GLOBE's surface-panel Green's kernels and Barnes-Hut tree hierarchy. Right now on screen, GLOBE evaluates exact near-field orange rays and far-field dashed blue multipole boxes on a clean, watertight airfoil shell.\n\nA traditional meshing specialist argues that losing `15%` of surface CAD panels must blow up any boundary-based physics solver just as a single seam gap crashes a volumetric tetrahedral mesher. Put that claim to the test under non-watertight CAD damage, drag **Query q** outward to watch exact rays merge into multipole boxes, and check whether the relative potential error stays bounded.",
      tryPrompt:
        "Test the catastrophic-failure claim under non-watertight CAD panel loss, drag Query q outward to watch rays fold into multipole clusters, and inspect the resulting potential error.",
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
        prompt: "Falsify the catastrophic-failure claim by evaluating the surface-kernel operator on a non-watertight CAD shell with dropped panels.",
        hint: "Because GLOBE integrates smooth Green's kernels over all surviving surface panels rather than requiring a closed volumetric mesh, what happens to the potential when `15%` of panels drop out?",
        check: (_sim, params) => Boolean(params.corruptCad),
        progressText: (sim, params) => {
          const thetaBH = clamp(Number(params.thetaBH ?? 0.55), 0.25, 1.1);
          const corrupt = Boolean(params.corruptCad ?? false);
          const gl = computeGlobeBarnesHut(sim.mesh.faces, [sim.qx, sim.qy], thetaBH, corrupt ? 0.15 : 0);
          return corrupt
            ? `Corrupted CAD (-15% faces) · Relative error ${(gl.relativeCadError * 100).toFixed(1)}%`
            : "Watertight CAD (ready to stress-test)";
        }
      },
      whyExplanation:
        "You just refuted the catastrophic-failure claim and demonstrated why boundary-integral neural operators survive dirty CAD shells that crash volume meshers. Because GLOBE integrates Green's monopole and dipole kernels directly over surface panels and compresses far-field clusters via Barnes-Hut multipoles, deleting 15 percent of faces causes only a graceful, area-weighted perturbation instead of topological failure. The honest systems tradeoff is slower pointer-chasing tree traversal on GPUs (126 to 295 ms on L4) compared to dense Tensor-Core token attention like FLARE++ (10 ms).",
      microCheck: {
        question:
          "A systems engineer proposes setting GLOBE's Barnes-Hut opening threshold to $\\theta_{\\text{BH}} = 0$ on a `100,000`-panel 3D aircraft CAD shell to guarantee zero multipole approximation error. What breaks computationally?",
        options: [
          "No panel cluster ever satisfies $s/d < 0$, so every query falls back to exact all-pairs Green's sums and runtime degrades from $O(N\\log M)$ to quadratic $O(NM)$",
          "Every surface panel merges into a single global monopole box at the aircraft center, erasing the wing silhouette",
          "Setting $\\theta_{\\text{BH}} = 0$ forces GLOBE to build a uniform periodic FFT grid that aliases the wall",
          "Missing CAD panels amplify infinitely because Green's kernels become undefined whenever $\\theta_{\\text{BH}} < 0.25$"
        ],
        correctIndex: 0,
        hint: "Can a positive cluster ratio $s / d > 0$ ever satisfy the Barnes-Hut merging criterion $s / d < \\theta_{\\text{BH}}$ when $\\theta_{\\text{BH}} = 0$?",
        explanation:
          "Because cluster width $s > 0$ and distance $d > 0$, setting $\\theta_{\\text{BH}} = 0$ makes $s/d < \\theta_{\\text{BH}}$ impossible for every node in the tree. All hierarchical multipole compression switches off, collapsing $O(N\\log M)$ evaluation back to brute-force $O(NM)$ exact summation."
      },
      takeaway:
        "GLOBE evaluates exact Green's kernels on nearby CAD panels and collapses distant clusters into Barnes-Hut multipoles in O(N log M), surviving non-watertight geometry.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "G_{\\text{mono}}(\\mathbf{r}) = -\\frac{\\ln r}{2\\pi}, \\qquad G_{\\text{dip}}(\\mathbf{r},\\mathbf{n}) = \\frac{\\mathbf{r}\\cdot\\mathbf{n}}{2\\pi r^2}, \\qquad \\frac{s}{d} < \\theta_{\\text{BH}}",
        note:
          "**GLOBE** and tree-based **Erwin** achieve $O(N\\log M)$ scaling directly from surface geometry even when `15%` of CAD panels are missing.",
        citations: ["globe2025", "erwin2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab12-q1-fno-alias",
      title: "3D Scaling Cost of Refining Uniform FFT Grids",
      question:
        "An engineer sees red boundary-layer aliasing boxes on a standard 3D FNO and proposes fixing it simply by refining the uniform Cartesian FFT grid by `20x` along every axis so $\\Delta x$ matches the wall spacing. Why does this strategy break down in 3D aerodynamics?",
      options: [
        "Refining an FFT grid lowers the Nyquist frequency so fewer modes can be represented",
        "Uniformly refining all three axes by `20x` multiplies total grid cells by $20^3 = 8{,}000\\times$, wasting memory across the quiet far field where coarse cells would suffice",
        "Standard FFTs cannot be computed on grids whose spacing is smaller than one chord",
        "Refining the Cartesian grid converts FNO into an $O(N^2)$ edge message-passing graph"
      ],
      correctIndex: 1,
      hint: "In 3D, when you divide a uniform grid spacing $\\Delta x$ by `20` along $x$, $y$, and $z$ everywhere in the domain, by what factor does total voxel count $N$ multiply?",
      explanation:
        "Because a standard FFT demands uniform spacing across the entire bounding box, matching a `20x` thinner boundary-layer wall cell in 3D multiplies total cells by $20^3 = 8{,}000\\times$ (and at flight Reynolds numbers, far more). Stretched unstructured meshes avoid that cubic explosion by packing resolution only normal to the wall."
      ,
      presetPatch: { arch: "fno", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "grid"],
      hudIndices: [0, 2]
    },
    {
      id: "lab12-q2-mgn-hops",
      title: "Receptive Field Bottleneck in Stretched-Mesh GNNs",
      question:
        "A `20:1` stretched airfoil mesh packs `15` tight prism rings inside the boundary layer plus `25` outer rings extending into the wake. A teammate runs a `4`-layer MeshGraphNet and sees accurate local wall fit yet wrong global lift $C_l$. What is the root cause?",
      options: [
        "MeshGraphNets alias curved walls onto square Cartesian cells whenever prism aspect ratios exceed `10:1`",
        "Four message-passing layers already trigger severe over-smoothing across all `40` rings simultaneously",
        "Because each layer propagates signals strictly one mesh edge, `4` hops cannot even exit the `15` boundary-layer rings, leaving nose and trailing-edge pressure globally uncoupled",
        "Edge message passing violates translation invariance on unstructured airfoil meshes"
      ],
      correctIndex: 2,
      hint: "How many radial mesh rings can a node communicate across in $k = 4$ edge hops when the boundary layer alone contains `15` stacked rings?",
      explanation:
        "Each MeshGraphNet layer exchanges information across exactly one edge hop. Starting on the airfoil wall, `4` hops reach only `4` of the `15` tightly packed wall rings, nowhere near the trailing edge or wake, so elliptic subsonic pressure coupling across the wing is missed unless deep stacks or global layers are added."
      ,
      presetPatch: { arch: "mgn", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab12-q3-bqwarp-bug",
      title: "Why Widening Radius Does Not Fix Lexicographic Early Exit",
      question:
        "A developer spots the red negative-octant centroid bias arrow in an unpatched BQWarp hash-grid query inside a `20x` packed boundary layer and tries to fix it by doubling the search radius $r$ while keeping lexicographic early exit at cap $K = 10$. Why does the bias persist?",
      options: [
        "Doubling $r$ forces the kernel to switch from Euclidean distance to Manhattan graph hops",
        "Doubling $r$ shrinks hash cell width $\\Delta x_{\\text{cell}} = r/2$ so no points fall inside the stencil",
        "Doubling $r$ eliminates the negative-octant bias completely by capturing all `25` tiles symmetrically",
        "Doubling $r$ enlarges each bucket ($r/2$), packing even more dense wall nodes into the very first negative-offset cells so early exit still saturates at $K = 10$ before scanning positive offsets"
      ],
      correctIndex: 3,
      hint: "If hash cell width scales as $\\Delta x_{\\text{cell}} = r/2$ and the loop still breaks after the first $K = 10$ points starting from $(-2, -2)$, will positive-offset buckets get visited when $r$ doubles?",
      explanation:
        "Because cell width scales as $r/2$, enlarging $r$ puts even more boundary-layer points inside the first negative-offset cells scanned from $(-2, -2)$. Early exit still triggers at $K = 10$ before reaching positive offsets; only scanning all `25` tiles (`125` in 3D) and sorting radially restores an isotropic stencil."
      ,
      presetPatch: { arch: "bqwarp", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "stencil"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab12-q4-transolver-complexity",
      title: "Attention Compression and Rank Tradeoff in Transolver",
      question:
        "On a million-node 3D mesh ($N = 10^6$), an engineer replaces dense $O(N^2)$ self-attention with Transolver physics-slice attention using $M = 64$ tokens. Roughly how much smaller is the dominant $N M$ attention work than $N^2$, and what fails if $M$ is shrunk down to $M = 2$?",
      options: [
        "Work shrinks by roughly $N/M \\approx 15{,}625\\times$ (linear $O(NM)$), while shrinking to $M = 2$ creates an extreme low-rank bottleneck that blends opposing nose, suction, and wake regimes together",
        "Work stays $O(N^2)$ because Softmax routing still compares every node against every other node pairwise",
        "Shrinking $M$ to `2` raises accuracy because fewer tokens prevent global attention over-smoothing",
        "Work drops only by $\\log_2 M = 6\\times$, while $M = 2$ triggers negative-octant hash bias"
      ],
      correctIndex: 0,
      hint: "What is the ratio $N^2 / (NM)$ when $N = 10^6$ and $M = 64$, and how many distinct aerodynamic zones can fit into just `2` shared latent tokens?",
      explanation:
        "Routing $N = 10^6$ nodes into $M = 64$ tokens reduces attention scaling from $10^{12}$ pairs to $6.4 \\times 10^7$ node-token interactions (a $15{,}625\\times$ reduction). However, $M$ bounds the effective rank of the global mixing operator, so collapsing to $M = 2$ lumps distinct stagnation, suction-peak, and wake physics into the same coarse states."
      ,
      presetPatch: { arch: "transolver", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 6, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "slices"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab12-q5-barnes-hut-theta",
      title: "Evaluating Barnes-Hut Opening Criterion s/d < θ_BH",
      question:
        "In GLOBE's Barnes-Hut tree, a surface panel cluster of width $s = 0.20$ sits at distance $d = 0.50$ from query point $q$. How does the solver treat this cluster when the opening threshold changes from $\\theta_{\\text{BH}} = 0.30$ to $\\theta_{\\text{BH}} = 0.60$?",
      options: [
        "At $\\theta_{\\text{BH}} = 0.30$ it merges into a single multipole box, whereas at $0.60$ it splits into exact rays",
        "Because $s/d = 0.40$, the cluster opens into exact panel rays at $\\theta_{\\text{BH}} = 0.30$ (slower, tighter error) and merges into one multipole summary at $\\theta_{\\text{BH}} = 0.60$ (faster, slightly higher approximation error)",
        "It merges into a multipole box in both cases because $s < d$ always satisfies Barnes-Hut",
        "It drops the cluster from the potential sum at $\\theta_{\\text{BH}} = 0.60$ just like missing dirty-CAD panels"
      ],
      correctIndex: 1,
      hint: "Given $s / d = 0.20 / 0.50 = 0.40$, for which threshold ($0.30$ or $0.60$) does the Barnes-Hut merging test $s / d < \\theta_{\\text{BH}}$ pass?",
      explanation:
        "Here $s/d = 0.40$. At $\\theta_{\\text{BH}} = 0.30$, $0.40 < 0.30$ fails so the tree descends to exact near-field rays; at $\\theta_{\\text{BH}} = 0.60$, $0.40 < 0.60$ passes so the cluster collapses into one multipole box, cutting latency while raising multipole truncation error $O(\\theta_{\\text{BH}}^{p+1})$."
      ,
      presetPatch: { arch: "globe", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.85, corruptCad: false },
      visibleLayers: ["mesh", "multipole"],
      hudIndices: [1, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-why-neural-ops",
      slideIds: ["intro-0-overview", "intro-1-why-neural-ops"],
      title: "Operator Learning Between Infinite-Dimensional Function Spaces",
      category: "theory",
      formula:
        "\\mathcal{G}_\\theta : \\mathcal{A}(\\Omega; \\mathbb{R}^{d_a}) \\to \\mathcal{U}(\\Omega; \\mathbb{R}^{d_u}), \\qquad \\|\\mathcal{G}_\\theta(a) - \\mathcal{G}(a)\\|_{L^2} \\to 0",
      markdown:
        "Unlike finite-dimensional CNNs tied to one fixed pixel grid, a **neural operator** approximates a mapping $\\mathcal{G}$ between infinite-dimensional Banach spaces such as boundary geometry $a(x)$ and steady pressure-velocity fields $u(x)$ [@li2021fno; @lu2021deeponet]. True discretization convergence requires that evaluating $\\mathcal{G}_\\theta$ on a refined mesh converges to the continuum operator rather than aliasing high-frequency mesh variations. Achieving that property on million-node `20:1` stretched aerospace grids demands sub-quadratic $O(N)$ or $O(N\\log N)$ layers that preserve geometric equivariance [@wu2024transolver].",
      citations: ["li2021fno", "lu2021deeponet", "wu2024transolver"]
    },
    {
      id: "dd-intro-2-fno-aliasing",
      slideId: "intro-2-fno-aliasing",
      title: "FNO Spectral Convolutions, Gibbs Ringing, Geo-FNO, and GINO",
      category: "architecture",
      formula:
        "(\\mathcal{K}\\phi)(x) = \\mathcal{F}^{-1}\\!\\Big(R_\\theta(k) \\cdot (\\mathcal{F}\\phi)(k)\\Big)(x), \\qquad |k| \\le k_{\\max}",
      markdown:
        "By the convolution theorem, multiplying truncated Fourier modes $|k| \\le k_{\\max}$ by complex tensors $R_\\theta(k)$ evaluates a global integral kernel in $O(N\\log N)$ time [@li2021fno]. On non-periodic solid airfoils, two mathematical pathologies appear: Nyquist aliasing smears wall features thinner than $2\\Delta x$, while sharp masked fluid-solid jumps trigger Gibbs ringing unless padded or smoothly deformed. **Geo-FNO** learns a diffeomorphic coordinate warp onto a periodic cube and **GINO** couples local GNO encoders with a latent FFT grid; both mitigate aliasing yet remain limited by latent grid resolution near $y^+ \\le 1$ walls [@li2021fno; @geotransolver2025].",
      citations: ["li2021fno", "geotransolver2025"]
    },
    {
      id: "dd-intro-3-mgn-hops",
      slideId: "intro-3-mgn-hops",
      title: "MeshGraphNets Message Passing, Over-Smoothing, and Over-Squashing",
      category: "architecture",
      formula:
        "e'_{ij} = \\psi_e(e_{ij}, v_i, v_j), \\qquad v'_i = \\psi_v\\!\\left(v_i, \\sum_{j\\in\\mathcal{N}(i)} e'_{ij}\\right)",
      markdown:
        "**MeshGraphNets** encodes relative offsets $\\mathbf{x}_j - \\mathbf{x}_i$ and edge lengths onto mesh edges, yielding translation-invariant local stencils that conform cleanly to `20:1` stretched wall prisms [@pfaff2021]. Bridging a mesh of diameter $D_{\\text{graph}}$ requires $k \\ge D_{\\text{graph}}$ sequential steps ($O(k|E|)$ work). Beyond `15` to `20` layers, repeated neighborhood averaging induces both **over-smoothing** (node embeddings converge toward a shared subspace) and **over-squashing** (exponentially many distant nodes compress through narrow graph bottlenecks), motivating hierarchical coarsening or global slice attention [@pfaff2021; @wu2024transolver].",
      citations: ["pfaff2021", "wu2024transolver"]
    },
    {
      id: "dd-intro-4-bqwarp",
      slideId: "intro-4-bqwarp",
      title: "Spatial Hash-Grid Ball Queries and Warp Kernel Memory Layout",
      category: "systems",
      formula:
        "\\mathbf{c}(\\mathbf{x}) = \\left\\lfloor \\frac{\\mathbf{x}}{\\Delta x_{\\text{cell}}} \\right\\rfloor, \\qquad \\Delta x_{\\text{cell}} = \\frac{r}{2} \\implies \\|\\mathbf{c}_j - \\mathbf{c}_q\\|_\\infty \\le 2",
      markdown:
        "GPU point-cloud kernels built with **NVIDIA Warp** accelerate radius queries by hashing 3D coordinates into cubic buckets of width $r/2$ sorted in CSR order [@warp2022]. Choosing width $r/2$ guarantees any point within Euclidean distance $r$ lies inside the $5 \\times 5 \\times 5$ stencil (`125` cells, or `25` in 2D) while keeping bucket occupancy small. However, terminating the inner loop early once $K$ points are collected makes neighbor selection permutation- and coordinate-axis-dependent: across a `20x` boundary-layer density gradient, the first scanned negative octant saturates $K$ immediately and introduces systematic spatial bias [@geotransolver2025].",
      citations: ["warp2022", "geotransolver2025"]
    },
    {
      id: "dd-intro-5-transolver",
      slideId: "intro-5-transolver",
      title: "Physics-Attention Bottlenecks: Transolver, FLARE++, and AB-UPT",
      category: "architecture",
      formula:
        "W = \\operatorname{Softmax}\\!\\left(\\frac{X W_s}{\\tau}\\right) \\in \\mathbb{R}^{N\\times M}, \\qquad Z = W^\\top X, \\qquad X' = W\\,\\operatorname{Attn}(Z)",
      markdown:
        "Standard scaled dot-product attention builds an $N \\times N$ similarity matrix [@vaswani2017attention], consuming terabytes of activations at $N = 10^6$. **Transolver** replaces $N \\times N$ mixing with a rank-$M$ bottleneck ($M \\approx 32$ to $128$): normalizing columns of $W$ yields weighted averages $Z$ over learned physical states, running exact attention on $M \\times M$ tokens before broadcasting back via $W$ [@wu2024transolver]. **FLARE++** fuses low-rank attention routing into dense Tensor-Core kernels (~`10` ms on L4) [@flare2025], while **AB-UPT** decouples anchored surface and volume branches for 3D aerodynamics [@abupt2025].",
      citations: ["vaswani2017attention", "wu2024transolver", "flare2025", "abupt2025"]
    },
    {
      id: "dd-intro-6-globe",
      slideId: "intro-6-globe",
      title: "Boundary-Integral Green's Operators and Barnes-Hut Hierarchy",
      category: "theory",
      formula:
        "\\phi(\\mathbf{x}) = \\sum_{j\\in\\mathcal{N}} \\big(q_j G_{\\text{mono}}(\\mathbf{x}-\\mathbf{x}_j) + d_j G_{\\text{dip}}(\\mathbf{x}-\\mathbf{x}_j, \\mathbf{n}_j)\\big) + \\sum_{c\\in\\mathcal{F}} \\mathcal{M}_c(\\mathbf{x})",
      markdown:
        "By Green's third identity, linear elliptic PDE solutions outside a body reduce strictly to surface integrals of monopole (single-layer) and dipole (double-layer) fundamental solutions over boundary panels, eliminating volumetric meshes [@globe2025]. **GLOBE** predicts neural source/dipole densities on raw CAD faces and builds a Linear Bounding Volume Hierarchy (LBVH) over the $M$ panels. Clusters passing $s/d < \\theta_{\\text{BH}}$ collapse into multipole expansions $\\mathcal{M}_c$, giving $O(N\\log M)$ runtime and natural decay at infinity, though near-singular queries right beside a missing panel still require local regularization [@globe2025; @erwin2025].",
      citations: ["globe2025", "erwin2025"]
    },
    {
      id: "dd-step-1-fno-mgn-walls",
      slideId: "fno-mgn-walls",
      title: "Comparing FNO, DeepONet, and MeshGraphNets Inductive Biases",
      category: "architecture",
      formula:
        "\\text{DeepONet: } \\mathcal{G}(a)(y) = \\sum_{p=1}^P b_p(a)\\,t_p(y), \\qquad \\text{FNO: } O(N\\log N), \\qquad \\text{MGN: } O(k|E|)",
      markdown:
        "The three foundational operator families encode distinct structural priors. **FNO** achieves global mixing in $O(N\\log N)$ yet relies on periodic uniform grids [@li2021fno]; **DeepONet** evaluates arbitrary continuous coordinates $y$ through inner products of branch and trunk bases (bounded by linear-subspace Kolmogorov $n$-width when shocks move across the domain) [@lu2021deeponet]; and **MeshGraphNets** honor arbitrary curved CAD boundaries at $O(k|E|)$ sequential depth [@pfaff2021]. Production 3D aerodynamics combines local mesh/ball encoders with global latent attention to resolve walls without sacrificing global reach.",
      citations: ["li2021fno", "lu2021deeponet", "pfaff2021"]
    },
    {
      id: "dd-bridge-mgn-to-bqwarp",
      slideId: "bridge-mgn-to-bqwarp",
      title: "Why Non-Uniform Point Density Breaks Early-Exit Stencils",
      category: "systems",
      formula:
        "\\mathbb{E}[\\mathbf{x}_j - \\mathbf{q}] = \\frac{\\int_{\\Omega_{\\text{visited}}} (\\mathbf{x} - \\mathbf{q})\\,\\rho_{\\text{node}}(\\mathbf{x})\\,d\\mathbf{x}}{\\int_{\\Omega_{\\text{visited}}} \\rho_{\\text{node}}(\\mathbf{x})\\,d\\mathbf{x}} \\neq \\mathbf{0}",
      markdown:
        "When node density $\\rho_{\\text{node}}(\\mathbf{x})$ varies by `20x` across a stretched boundary layer, breaking out of a lexicographic hash scan at $K$ points restricts $\\Omega_{\\text{visited}}$ to the first scanned negative octant [@geotransolver2025]. Because that directional skew depends on arbitrary global coordinate alignment $(x, y, z)$, rotating the aircraft geometry in CAD rotates which neighbors are dropped, breaking $SO(3)$ equivariance and injecting spurious upwind/downwind drift directly into learned wall-shear and pressure-gradient encoders [@warp2022].",
      citations: ["geotransolver2025", "warp2022"]
    },
    {
      id: "dd-step-2-bqwarp-bug",
      slideId: "bqwarp-bug",
      title: "Restoring Isotropy With Full 5x5x5 Scans and Top-K Radial Sorting",
      category: "systems",
      formula:
        "\\mathcal{N}_K(\\mathbf{q}) = \\operatorname*{arg\\,min}_{S \\subset \\mathcal{B}_r(\\mathbf{q}),\\,|S|=K} \\sum_{j \\in S} \\|\\mathbf{x}_j - \\mathbf{q}\\|_2",
      markdown:
        "Eliminating the negative-octant bug requires scanning all `25` hash buckets in 2D (or `125` in 3D) within radius $r$ and maintaining a register-resident per-thread top-$K$ buffer (or unbiased reservoir sample when $K$ is capped) ranked by true Euclidean distance [@geotransolver2025]. On L4-class GPUs (~`300` GB/s GDDR6, `121` TFLOP/s dense bf16), ball queries sit firmly in the memory-bandwidth-bound region of the Roofline model, so keeping a tiny register heap adds minimal latency while restoring exact rotational symmetry [@williams2009roofline; @warp2022].",
      citations: ["geotransolver2025", "williams2009roofline", "warp2022"]
    },
    {
      id: "dd-bridge-bqwarp-to-transolver",
      slideId: "bridge-bqwarp-to-transolver",
      title: "Low-Rank Token Routing and Roofline Latency on NVIDIA L4",
      category: "systems",
      formula:
        "\\text{FLOPs}_{\\text{slice}} = O(N M C + M^2 C), \\qquad \\text{Memory}_{\\text{attn}} = O(NM + M^2) \\ll O(N^2)",
      markdown:
        "Compressing $N$ nodes to $M$ slices replaces a memory-bound $N \\times N$ attention matrix with tall-skinny dense matrix multiplications ($N \\times M$ by $M \\times C$) that reach high arithmetic intensity on GPU Tensor Cores [@williams2009roofline; @wu2024transolver]. On VKI-LS59 benchmarks using an NVIDIA L4 GPU (`300` GB/s GDDR6, `121` TFLOP/s dense bf16), **FLARE++** reaches `10.0` ms per pass and **GeoTransolver** spans `10.5` to `35.9` ms, compared to `126.7` to `294.5` ms for branch-divergent pointer-chasing Barnes-Hut tree traversals in GLOBE [@flare2025; @geotransolver2025].",
      citations: ["williams2009roofline", "wu2024transolver", "flare2025", "geotransolver2025"]
    },
    {
      id: "dd-step-3-transolver-flare",
      slideId: "transolver-flare",
      title: "Selecting Slice Count M and Geometry-Aware GALE Cross-Attention",
      category: "architecture",
      formula:
        "H_{\\text{out}} = \\operatorname{GALE}\\!\\big(X_{\\text{vol}},\\; \\operatorname{BallQuery}(X_{\\text{surf}})\\big), \\qquad \\text{Speedup} \\approx \\frac{N}{M}",
      markdown:
        "Increasing the physics-slice count $M$ expands the effective rank of the global attention operator, letting separate tokens specialize on stagnation points, shock fronts, and wake eddies without mixing opposing pressure gradients [@wu2024transolver]. However, pure global slice projection can blur sub-millimeter geometric corners; **GeoTransolver** resolves this by pairing global physics-slice attention with Geometry-Aware Local Embedding (GALE) cross-attention anchored on symmetric surface ball queries, preserving sharp CAD edges alongside linear-time global reach [@geotransolver2025; @flare2025].",
      citations: ["wu2024transolver", "geotransolver2025", "flare2025"]
    },
    {
      id: "dd-bridge-slices-to-globe",
      slideId: "bridge-slices-to-globe",
      title: "Hierarchical Tree Attention (Erwin) vs Barnes-Hut Multipoles (GLOBE)",
      category: "architecture",
      formula:
        "\\frac{s_c}{\\|\\mathbf{x}_q - \\mathbf{x}_c\\|_2} < \\theta_{\\text{BH}} \\implies \\text{use multipole } \\mathcal{M}_c(\\mathbf{x}_q)",
      markdown:
        "Both **Erwin** and **GLOBE** achieve $O(N\\log M)$ scaling on unstructured point clouds without uniform grids, yet encode complementary structures. Erwin builds a balanced ball tree and runs local fixed-size attention inside leaf balls with cross-ball coarsening to minimize GPU warp divergence [@erwin2025]. GLOBE embeds exact analytical 2D/3D Green's fundamental solutions inside a Barnes-Hut tree over CAD faces, providing exact asymptotic decay ($1/r$ or $\\ln r$) to unbounded external far fields without needing artificial truncation boxes [@globe2025].",
      citations: ["erwin2025", "globe2025"]
    },
    {
      id: "dd-step-4-globe-barnes-hut",
      slideId: "globe-barnes-hut",
      title: "Multipole Error Bounds and Graceful Degradation Under Dropped CAD Faces",
      category: "theory",
      formula:
        "\\left|\\Phi_{\\text{exact}} - \\Phi_{\\text{BH}}\\right| = O\\!\\left(\\theta_{\\text{BH}}^{\\,p+1}\\right), \\qquad \\Delta\\Phi_{\\text{drop}} \\propto \\sum_{j\\in\\mathcal{D}} \\frac{\\Delta A_j}{r_j}",
      markdown:
        "A $p$-th order Barnes-Hut multipole expansion guarantees relative truncation error shrinking geometrically as $\\theta_{\\text{BH}}^{\\,p+1}$ whenever $s/d < \\theta_{\\text{BH}}$ [@globe2025]. Because an exterior query integrates smoothly over all boundary panels, deleting `15%` of random CAD faces removes only their area-weighted contributions $\\Delta A_j / r_j$ instead of violating a watertight topological invariant. The edge case occurs when a query lies within $r_j \\sim \\sqrt{\\Delta A_j}$ of a missing face, where the singular $1/r_j$ near-field term creates local error that decays rapidly away from the hole [@globe2025; @erwin2025].",
      citations: ["globe2025", "erwin2025"]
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
