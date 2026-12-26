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
      body: "Imagine tweaking the curve of an aircraft wing and waiting two full days on a compute cluster just to learn whether drag went up or down. A **neural operator** is a learned surrogate model that maps a whole 3D geometry directly to its pressure and velocity fields in milliseconds. On screen right now is a 2D slice of an airfoil silhouette wrapped in a stretched **unstructured mesh** whose rings pack `20` times tighter against the curved wall than out in open air along one **chord** $c$ (the front-to-back blade length).\n\nWhy is architecture choice so decisive on real aerospace meshes? Industrial simulations contain $N$ mesh nodes ranging from hundreds of thousands to tens of millions. In big-O scaling notation, a linear $O(N)$ layer doubles its compute when $N$ doubles, whereas a naive all-pairs $O(N^2)$ layer quadruples its work and explodes to a trillion node pairs at $N = 10^6$. Over the next five slides, we trace how five major neural operator families balance near-wall geometric resolution against global scaling.",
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
      body: "Slide 1 introduced our `20` times stretched airfoil mesh, so now let us test the most famous early neural operator on top of it. A **Fourier Neural Operator (FNO)** converts a field on a regular square grid into smooth sine and cosine waves using the **Fast Fourier Transform (FFT)** in $O(N \\log N)$ time. It then multiplies only the lowest-frequency waves by learned weights (**spectral mode truncation**) and transforms back, mixing information globally across the entire wing in one layer.\n\nLook closely at the red squares sitting along the airfoil surface right now. Because a standard FFT demands a uniform grid, each coarse box averages slow sticky wall air together with fast outer air, a discretization artifact called **aliasing** that smears thin boundary layers (revisiting the $y^+$ wall-resolution problem from Lab `1.1`). Later extensions such as **Geo-FNO** (which learns a smooth coordinate warp onto a flat box) and **GINO** (which uses graph layers to map irregular points onto a latent uniform FFT grid and back) soften this mismatch, yet still trade sharp near-wall fidelity for grid regularity. Next, we drop regular squares altogether and walk along the mesh edges themselves.",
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
      body: "Slide 2 showed uniform FFT boxes aliasing the curved airfoil wall. **MeshGraphNets (MGN)** solves that geometry problem by turning the stretched mesh itself into a graph of nodes and edges. In each layer, every node exchanges learned feature messages with its immediate graph neighbors across the $|E|$ mesh edges, running in $O(k |E|)$ time for $k$ sequential message-passing layers.\n\nLook at the colored dots spreading outward from the query point $q$ on screen. The **orange** dot is the nearest seed node, **purple** dots lie one to two edge hops away, **blue** dots lie three or more hops away, and **gray** dots remain completely unreached. While MGN conforms tightly to curved boundary layers with zero grid aliasing, information travels only one edge per layer. In subsonic aerodynamics where pressure waves couple the front nose and trailing wake globally, stacking dozens of deep message-passing layers becomes slow and risks **over-smoothing**, an ML artifact where deep neighborhood averaging blurs sharp local gradients together. Next, we see how GPU ball queries try to jump wider neighborhoods in a single step.",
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
      body: "Slide 3 showed edge-by-edge graph layers creeping slowly across fine wall rings. To gather wider neighborhoods directly in space, GPU kernels such as NVIDIA Warp's **BQWarp** ball query place mesh points inside a spatial **hash grid** of cell width $\\Delta x_{\\text{cell}} = r / 2$, guaranteeing that every neighbor within search radius $r$ lies inside $\\pm 2$ grid offsets (a `5` by `5` tile grid on this 2D slice, or `5` by `5` by `5` in 3D).\n\nLook closely at the orange visited tiles and the bright red arrow shooting out of query $q$ on screen. To save memory, an unpatched kernel scans hash cells in fixed row-by-row (**lexicographic**) order starting from $(-2, -2)$ and exits the loop early as soon as it collects $K$ neighbors. Inside a dense `20` times packed boundary layer, the very first negative-offset cells already overflow $K$, skipping closer neighbors on the positive side! That red **centroid bias** arrow $\\|\\Delta\\bar{x}\\|$ is a pure GPU search-order bug, never real fluid physics. Next, we step beyond local radii entirely to see how modern transformers mix the entire wing globally in linear time.",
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
      body: "Slides 3 and 4 showed that both graph hops and radius ball queries stay spatially local, yet aerodynamic pressure couples the nose and wake across the entire domain. Standard transformer **self-attention** lets every node attend to every other node directly, but its $O(N^2)$ cost breaks GPU memory once $N$ reaches hundreds of thousands of nodes. **Transolver** breaks that quadratic barrier by routing all $N$ mesh nodes onto a small bank of $M$ shared **physics-slice tokens** ($M \\ll N$).\n\nLook at the colored pills labeled `T1` through `T5` and the curved routing arcs fanning across the airfoil. Each mesh node computes **Softmax** routing weights (positive fractions summing to `1`) that softly assign it to tokens matching similar physical regimes, such as the front nose slowdown zone, the curved upper suction surface, the lower pressure face, and the trailing wake. Running global attention across just those $M$ compact tokens mixes information across the whole wing in linear $O(N M)$ time, and low-rank variants like **FLARE++** push inference down to roughly ten milliseconds on an L4 GPU. Next, we ask what happens when CAD geometry is so broken that no volume mesh exists at all.",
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
      body: "Slides 2 through 5 assumed an engineer already spent hours building a clean volume mesh around the wing. In real manufacturing pipelines, **CAD** (Computer-Aided Design) shells often arrive non-**watertight** with missing or overlapping panels (a file-translation artifact shown here as dashed red gaps along the airfoil outline), which crashes traditional volume meshers before CFD can even start. **GLOBE** skips volume meshing completely and evaluates physics kernels straight from the $M$ raw surface panels.\n\nHow does GLOBE avoid $O(N M)$ all-pairs cost between every query point and every surface panel? Nearby faces send exact **Green's monopole** (radial source pull scaling with distance $r$) and **dipole** (surface-oriented push aligned with panel normal $n$) interactions drawn as orange rays. Faraway clusters of width $s$ at distance $d$ satisfying the **Barnes-Hut** opening test $s / d < \\theta_{\\text{BH}}$ merge into dashed blue **multipole boxes**, cutting runtime to $O(N \\log M)$ while remaining smooth even when `15%` of CAD panels vanish. Now you take the controls to probe every architecture directly.",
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
      body: "On screen right now, the uniform FFT grid of **FNO** sits directly over our `20` times stretched airfoil mesh. Every red square along the wing marks an aliasing failure where one regular box smears slow near-wall boundary air together with fast outer air. While FNO mixes globally in one $O(N \\log N)$ spectral pass, uniform boxes cannot honor thin curved walls without exploding total cell count.\n\nNow compare that tradeoff against a boundary-conforming graph operator. Switch to **MeshGraphNets (MGN)**, drag **Query q** between the tightly packed wall rings and the wide outer wake, and deepen message passing until information reaches across a large swath of the airfoil mesh. Notice how graph edges follow the curved surface faithfully, yet each extra layer creeps only one mesh edge farther outward.",
      tryPrompt:
        "Leave the aliased uniform grid for the edge-based graph operator, drag Query q between the packed wall and wake, and deepen message passing until reachability spans broadly across the mesh.",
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
        prompt: "Replace the aliased uniform grid with the boundary-conforming graph operator and deepen message passing so reachability extends far across the wake.",
        hint: "Switch the architecture selector from FNO to MGN, then increase the MGN Message Hops slider until the purple and blue reach zone expands across most of the mesh.",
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
        "You just observed the classic spectral-versus-graph tradeoff on stretched aerodynamic meshes. Regular Fourier grids communicate across the whole domain in one pass, yet alias thin boundary layers into coarse boxes (and even warped Geo-FNO or graph-grid GINO hybrids still force latent uniform grids). Edge message passing hugs curved wall rings cleanly, yet linking leading edge to wake requires deep sequential hop stacks that increase compute and risk over-smoothing.",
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
          body: "Step 1 showed that walking one mesh edge per layer takes many sequential hops to cross tightly packed boundary-layer rings. To leap straight to nearby points in physical space, GPU libraries such as NVIDIA Warp use spatial **hash grids** inside a ball-query kernel called **BQWarp**. Each hash bucket has width $\\Delta x_{\\text{cell}} = r / 2$, so every candidate inside search radius $r$ is guaranteed to sit within $\\pm 2$ buckets along each axis: a `5` by `5` tile patch on this 2D slice, or a `5` by `5` by `5` cube in 3D.\n\nWhy does a tiny coding shortcut break this fast kernel right next to a solid wall? When the GPU scans those `25` tiles row-by-row starting from $(-2, -2)$ and stops immediately once it gathers $K$ points, dense boundary-layer rings fill the quota inside the very first negative-offset cells. Closer points on the positive side never even get visited, pulling the average neighbor vector $\\|\\Delta\\bar{x}\\|$ sharply backward. Remember: this skew is a pure implementation bug in the search loop, not fluid physics.",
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
      body: "An unbiased aerodynamic stencil must sample neighbors evenly around **Query q** so predicted wall pressure and shear stress do not drift sideways. On screen right now is the 2D `5` by `5` slice of BQWarp's hash grid inside the dashed radius-$r$ circle, along with red spokes connecting $q$ to the gathered points. Because early exit stops scanning after visiting only a fraction of the `25` tiles, the bright red centroid-bias arrow $\\|\\Delta\\bar{x}\\|$ pulls heavily toward negative offsets.\n\nTry dragging **Query q** along the packed wall rings to see how strongly anisotropy amplifies the directional skew, and inspect the Cells Scanned readout in the HUD. Then switch the kernel's stencil strategy so it inspects all `25` hash tiles fairly and ranks candidates by true Euclidean distance, watching the red bias arrow collapse into a balanced green radial neighborhood.",
      tryPrompt:
        "Inspect the red centroid-bias arrow and partial cell scan inside the wall layer, then switch to an isotropic full-neighborhood scan so directional bias vanishes.",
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
        prompt: "Eliminate the negative-octant centroid bias by scanning all 25 hash cells fairly and selecting neighbors radially.",
        hint: "Use the Stencil Order toggle below the canvas to switch from early-exit lexicographic scanning to the full symmetric radial scan.",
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
        "You just diagnosed and fixed a subtle GPU kernel artifact that quietly corrupts wall-shear surrogates. Breaking out of a lexicographic hash loop once K points are found biases every boundary-layer query toward the (-x, -y) corner whenever node density varies sharply across the ball. Visiting all 25 tiles (or 125 cubes in 3D) and keeping the K nearest points by Euclidean distance restores rotational symmetry and centers the neighborhood centroid back on q.",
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
          body: "Step 2 fixed directional skew inside a local ball query, yet any fixed radius $r$ still leaves the airfoil's front nose and distant trailing wake blind to one another inside a single layer. In subsonic airflow, pressure changes near the tail shift lift all the way up at the nose, so neural operators need fast global coupling without paying the $O(N^2)$ memory wall of full all-to-all attention.\n\n**Transolver** bridges that gap by learning a soft bottleneck of $M$ shared **physics-slice tokens** ($T_1$ through $T_M$). Every mesh node computes **Softmax** routing weights (positive fractions summing to `1`) that project its features onto tokens representing distinct flow regimes such as leading-edge stagnation, upper suction acceleration, lower pressure recovery, and wake shear. Running self-attention across just those $M$ tokens mixes the entire wing globally in linear $O(N M)$ time before projecting back to every node.",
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
      body: "On screen right now, every mesh node routes through **Softmax** weights into `5` colored physics tokens spanning the airfoil nose, curved surfaces, and outer wake. Notice the speedup readout in the HUD comparing this $O(N M)$ bottleneck against brute-force $O(N^2)$ attention: compressing hundreds or millions of nodes into a handful of shared physical states lets architectures like **Transolver** and low-rank **FLARE++** achieve global mixing in milliseconds.\n\nWhat happens when too few slices try to represent a complex aerodynamic flow? Distinct regions like the sharp suction peak and the trailing shear wake get lumped into the same token, blurring fine pressure gradients. Expand the physics-slice bank toward a finer partition while dragging **Query q** across the mesh to watch aerodynamic regimes separate cleanly without giving up linear $O(N M)$ scaling.",
      tryPrompt:
        "Refine the shared physics-slice bottleneck into a finer partition of aerodynamic zones, and drag Query q to inspect how distant nodes route into the new tokens.",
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
        prompt: "Partition the airfoil and wake into a finer bank of global physics-slice tokens while keeping linear O(NM) attention scaling.",
        hint: "Increase the Transolver Physics Slices control toward the upper end of its range until finer wake and surface regimes split into distinct colored token pills.",
        check: (_sim, params) => Number(params.slices ?? 5) >= 7,
        progressText: (sim, params) => {
          const M = clamp(Number(params.slices ?? 5), 3, 8);
          const N = sim.mesh.nodes.length;
          return `Slices M = ${M} · ${Math.round(N / M)}× attention compression vs N²`;
        }
      },
      whyExplanation:
        "You just saw how tuning slice count M controls the tradeoff between expressivity and linear-time speed. Projecting N mesh nodes onto M learned physical tokens lets a single attention layer couple the leading edge, suction peak, and far wake in O(NM) compute instead of quadratic O(N^2). Increasing M dedicates separate tokens to finer shear and pressure zones while keeping M far smaller than N.",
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
          body: "Steps 1 through 3 all relied on an existing volume mesh filling the air around the wing. Yet in automotive and aerospace workflows, building a clean volume mesh from raw **CAD** geometry is often the single slowest human bottleneck, because exported shells frequently arrive with missing faces, tiny cracks, or non-watertight seams that crash mesh generators.\n\n**GLOBE** bypasses volume meshing altogether by evaluating physics kernels directly from the $M$ boundary panels on the solid surface. For nearby panels, it computes exact **Green's monopole** (radial source potential) and **dipole** (oriented normal-flux potential) rays drawn in orange. Whenever a distant group of panels of width $s$ sits at distance $d$ satisfying the **Barnes-Hut** opening criterion $s / d < \\theta_{\\text{BH}}$, GLOBE merges the entire cluster into a single dashed blue multipole summary box, bringing total query cost down to $O(N \\log M)$.",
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
      body: "Right now, GLOBE evaluates exact near-field orange rays and far-field dashed blue multipole boxes on a clean, watertight airfoil shell. Because each query point integrates Green's potentials directly over surface panels rather than relying on fragile volumetric connectivity, it handles real-world CAD defects very differently from mesh-based solvers.\n\nStress-test that resilience now: corrupt the airfoil geometry by dropping random surface panels (which turn into red dashed gaps along the wall), drag **Query q** away from the blade to see near rays fold into far-field multipole boxes, and inspect the relative potential error in the HUD. Notice how the smooth integral over remaining panels keeps predictions bounded even on broken geometry where a traditional mesher would fail outright.",
      tryPrompt:
        "Stress-test GLOBE on a corrupted, non-watertight CAD surface, drag Query q outward to watch exact rays merge into multipole boxes, and answer the conceptual check.",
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
        prompt: "Stress-test the surface-kernel operator against a corrupted, non-watertight CAD shell and verify that its Barnes-Hut potential remains bounded.",
        hint: "Flip the Dirty CAD toggle on to drop random surface panels (shown as red dashes) and inspect the relative error readout in the HUD.",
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
        "You just demonstrated why boundary-integral neural operators survive dirty CAD shells that crash volume meshers. Because GLOBE integrates Green's monopole and dipole kernels directly over surface panels and compresses far-field clusters via Barnes-Hut multipoles, deleting 15 percent of faces causes only a graceful, bounded perturbation instead of catastrophic mesh failure. The honest tradeoff is higher per-query latency on GPUs compared to dense token attention like FLARE++.",
      microCheck: {
        question:
          "How does GLOBE evaluate aerodynamic influence from $M$ surface CAD panels in $O(N\\log M)$ time without constructing a watertight volume mesh?",
        options: [
          "By evaluating exact Green's monopole and dipole kernels on nearby surface panels while summarizing distant panel clusters with $s/d < \\theta_{\\text{BH}}$ as Barnes-Hut multipoles",
          "By projecting the broken surface onto a uniform periodic 3D FFT grid and truncating high-frequency modes",
          "By deleting every surface panel inside search radius $r$ so only far-field nodes remain",
          "By inverting a dense $N \\times N$ boundary-element matrix independently at every single query point"
        ],
        correctIndex: 0,
        hint: "Watch which interactions draw orange rays to individual faces versus dashed blue rays to grouped bounding boxes.",
        explanation:
          "GLOBE combines exact Green's monopole and dipole sums for nearby CAD panels with hierarchical Barnes-Hut multipole clusters whenever cluster width $s$ over distance $d$ falls below $\\theta_{\\text{BH}}$, achieving $O(N\\log M)$ scaling straight from raw surface geometry."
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
      title: "Why FNO Struggles on Stretched Airfoils",
      question:
        "An aerodynamics team tries applying a standard Fourier Neural Operator (FNO) directly to a wing whose boundary-layer mesh rings are packed 20 times tighter near the wall. What causes its near-wall drag predictions to degrade?",
      options: [
        "Fast Fourier Transforms can only represent straight linear velocity ramps",
        "Standard FFT layers require a uniform Cartesian grid whose coarse square boxes alias and smear thin anisotropic boundary layers together",
        "FNO restricts every grid node to talk only to its single nearest neighbor per layer",
        "FNO requires a Barnes-Hut multipole threshold to locate the airfoil surface"
      ],
      correctIndex: 1,
      hint: "Recall what the red uniform boxes along the curved airfoil surface represent in Slide 2.",
      explanation:
        "Standard FFT-based FNO operates on uniform regular grids. Refining a uniform grid down to micron-scale wall layers explodes cell counts, whereas keeping coarse squares aliases fast outer air and slow boundary-layer air into the same cell.",
      presetPatch: { arch: "fno", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "grid"],
      hudIndices: [0, 2]
    },
    {
      id: "lab12-q2-mgn-hops",
      title: "Receptive Field Tradeoff in MeshGraphNets",
      question:
        "MeshGraphNets conform cleanly to stretched curved airfoil meshes with zero grid aliasing. What is their main computational bottleneck when modeling global subsonic pressure on a million-cell CFD mesh?",
      options: [
        "Graph edges cannot connect curved or unstructured CAD boundaries",
        "Edge message passing automatically breaks mass conservation inside wakes",
        "Each layer propagates information only one edge hop, requiring many sequential layers in $O(k|E|)$ time to connect distant nose and wake zones and risking over-smoothing",
        "Graph networks require every triangle or quad to share identical side length"
      ],
      correctIndex: 2,
      hint: "Compare how far 3 message hops reach versus 6 or more hops when you dragged Query q inside the packed wall rings.",
      explanation:
        "Because MeshGraphNets pass messages strictly along local mesh edges, elliptic pressure signals between the leading edge and trailing wake require deep stacks of $k$ layers, raising memory/compute cost and risking over-smoothing across fine boundary-layer rings.",
      presetPatch: { arch: "mgn", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab12-q3-bqwarp-bug",
      title: "Root Cause of BQWarp Directional Bias",
      question:
        "When querying a dense boundary-layer wall with an unpatched BQWarp hash-grid ball query, a sharp red centroid-bias arrow appears pointing toward negative offsets. What causes this artifact?",
      options: [
        "Using too many global physics-slice tokens in the attention bottleneck",
        "Setting the Barnes-Hut multipole opening angle above 1.0",
        "Visiting all 25 hash cells and ranking every candidate strictly by Euclidean distance before taking the closest $K$",
        "Scanning hash cells in fixed lexicographic order starting from $(-2, -2)$ and breaking early once $K$ points are collected in dense negative-offset cells"
      ],
      correctIndex: 3,
      hint: "Check how many of the 25 hash cells were visited before early exit fired inside the packed wall rings.",
      explanation:
        "Inside tightly packed wall rings, the earliest negative-offset hash cells already hold more than $K$ points. Exiting the loop early skips closer points in positive-offset cells, systematically pulling the neighborhood centroid backward until all 25 cells (125 in 3D) are scanned and sorted radially.",
      presetPatch: { arch: "bqwarp", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "stencil"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab12-q4-transolver-complexity",
      title: "How Transolver Reaches O(NM) Global Mixing",
      question:
        "How do Transolver and FLARE++ exchange information globally across all $N$ mesh nodes in one layer without paying quadratic $O(N^2)$ attention cost?",
      options: [
        "By computing Softmax weights that softly pool all $N$ nodes into $M \\ll N$ shared physics-slice tokens, running attention over those $M$ tokens, and broadcasting back in $O(NM)$ time",
        "By randomly discarding 99 percent of mesh nodes before evaluating full all-to-all attention",
        "By restricting every mesh node to exchange messages with only its four closest Cartesian grid neighbors",
        "By forcing every node around the airfoil to share a single constant pressure value"
      ],
      correctIndex: 0,
      hint: "Follow the colored routing arcs connecting distant wing zones to the compact T1 through T6 pills.",
      explanation:
        "Softly assigning all $N$ mesh nodes via Softmax weights onto $M$ learned physics tokens ($M \\ll N$) lets global self-attention mix leading-edge, suction-peak, and wake states inside a tiny $M \\times M$ step, reducing total complexity from $O(N^2)$ to linear $O(NM)$.",
      presetPatch: { arch: "transolver", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 6, thetaBH: 0.55, corruptCad: false },
      visibleLayers: ["mesh", "slices"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab12-q5-barnes-hut-theta",
      title: "Tuning Barnes-Hut Opening Angle",
      question:
        "In GLOBE's Barnes-Hut criterion $s/d < \\theta_{\\text{BH}}$ (cluster width $s$ divided by query distance $d$), what happens to speed and accuracy when you increase $\\theta_{\\text{BH}}$?",
      options: [
        "Every surface panel switches to exact pairwise rays, slowing down inference",
        "More panel clusters pass $s/d < \\theta_{\\text{BH}}$ and merge into far-field multipole summaries, running faster at the cost of slightly higher approximation error",
        "All missing dirty-CAD panels disappear and trigger automatic volume meshing",
        "Query scaling worsens from $O(N \\log M)$ up to $O(N^3)$"
      ],
      correctIndex: 1,
      hint: "Ask whether a larger threshold $\\theta_{\\text{BH}}$ makes the inequality $s/d < \\theta_{\\text{BH}}$ easier or harder for a panel cluster to satisfy.",
      explanation:
        "Increasing $\\theta_{\\text{BH}}$ makes the opening condition more permissive, allowing larger or closer groups of surface panels to collapse into single multipole evaluations. That reduces exact ray counts and speeds up queries while trading away a modest amount of far-field precision.",
      presetPatch: { arch: "globe", hops: 3, radius: 0.24, kNeighbors: 10, fixSymmetric: false, slices: 5, thetaBH: 0.85, corruptCad: false },
      visibleLayers: ["mesh", "multipole"],
      hudIndices: [1, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-why-neural-ops",
      slideId: "intro-1-why-neural-ops",
      title: "Operator Learning Between Infinite-Dimensional Function Spaces",
      category: "theory",
      formula:
        "\\mathcal{G}_\\theta : \\mathcal{A}(\\Omega; \\mathbb{R}^{d_a}) \\to \\mathcal{U}(\\Omega; \\mathbb{R}^{d_u}), \\qquad \\|\\mathcal{G}_\\theta(a) - \\mathcal{G}(a)\\|_{L^2} \\to 0",
      markdown:
        "Unlike standard finite-dimensional neural networks tied to one fixed pixel grid, a **neural operator** approximates a mapping $\\mathcal{G}$ between infinite-dimensional function spaces such as boundary geometry $a(x)$ and steady pressure-velocity fields $u(x)$ [@li2021fno; @lu2021deeponet]. In aerospace design, discretization invariance lets a surrogate trained on one mesh evaluate refined boundary-layer grids without retraining, provided the architecture scales sub-quadratically in node count $N$ [@wu2024transolver].",
      citations: ["li2021fno", "lu2021deeponet", "wu2024transolver"]
    },
    {
      id: "dd-intro-2-fno-aliasing",
      slideId: "intro-2-fno-aliasing",
      title: "FNO Spectral Convolutions, Geo-FNO Warps, and GINO Hybrids",
      category: "architecture",
      formula:
        "(\\mathcal{K}\\phi)(x) = \\mathcal{F}^{-1}\\!\\Big(R_\\theta(k) \\cdot (\\mathcal{F}\\phi)(k)\\Big)(x), \\qquad |k| \\le k_{\\max}",
      markdown:
        "By the convolution theorem, multiplying truncated Fourier modes $|k| \\le k_{\\max}$ by complex weight tensors $R_\\theta(k)$ applies a global integral kernel in $O(N\\log N)$ time [@li2021fno]. However, Nyquist sampling on a uniform grid of spacing $\\Delta x$ aliases all boundary-layer features thinner than $2\\Delta x$. **Geo-FNO** maps curved domains diffeomorphically onto a regular latent cube, while **GINO** couples local graph neural operator encoders with a latent FNO core; both reduce warping distortion yet remain constrained by latent grid resolution near $y^+ \\le 1$ walls [@li2021fno; @geotransolver2025].",
      citations: ["li2021fno", "geotransolver2025"]
    },
    {
      id: "dd-intro-3-mgn-hops",
      slideId: "intro-3-mgn-hops",
      title: "MeshGraphNets Edge Message Passing and Over-Smoothing Depth Limits",
      category: "architecture",
      formula:
        "e'_{ij} = \\psi_e(e_{ij}, v_i, v_j), \\qquad v'_i = \\psi_v\\!\\left(v_i, \\sum_{j\\in\\mathcal{N}(i)} e'_{ij}\\right)",
      markdown:
        "**MeshGraphNets** encodes relative spatial offsets $\\mathbf{x}_j - \\mathbf{x}_i$ and edge lengths onto mesh edges, yielding translation-invariant local stencils that conform naturally to stretched `20:1` wall prisms [@pfaff2021]. Because one layer moves signals by exactly one graph hop, bridging a mesh of diameter $D_{\\text{graph}}$ requires $k \\ge D_{\\text{graph}}$ sequential steps ($O(k|E|)$ work). Beyond roughly `15` to `20` layers, repeated neighborhood aggregation attenuates high-frequency spatial differences (**over-smoothing**), motivating multiscale meshes or global attention [@pfaff2021; @wu2024transolver].",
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
        "GPU point-cloud kernels built with **NVIDIA Warp** accelerate radius queries by hashing 3D coordinates into cubic buckets of width $r/2$ sorted in CSR order [@warp2022]. Choosing width $r/2$ guarantees any point within Euclidean distance $r$ lies inside the $5 \\times 5 \\times 5$ stencil (`125` cells, or `25` in 2D). However, terminating the inner loop early once $K$ points are gathered makes the returned stencil order-dependent: in anisotropic boundary layers, cell density varies by `20x`, biasing the gathered points toward the first scanned negative octant [@geotransolver2025].",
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
        "Standard scaled dot-product attention builds an $N \\times N$ similarity matrix [@vaswani2017attention], which consumes hundreds of gigabytes at $N = 10^6$. **Transolver** replaces $N \\times N$ mixing with soft projection onto $M$ physics-state slices ($M \\approx 32$ to $128$), running exact attention only on the $M \\times M$ token matrix before unprojecting with $W$ [@wu2024transolver]. **FLARE++** fuses low-rank attention routing for ~`10` ms L4 inference [@flare2025], while **AB-UPT** anchors separate surface and volume token branches for 3D vehicle aerodynamics [@abupt2025].",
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
        "Potential and Stokes flow solutions outside a body can be expressed purely as surface integrals of fundamental Green's kernels over boundary panels, eliminating the need for a volumetric mesh [@globe2025]. **GLOBE** embeds learned neural weights inside monopole and dipole surface layers and builds a Linear Bounding Volume Hierarchy (LBVH) over the $M$ panels. Clusters obeying the Barnes-Hut ratio $s/d < \\theta_{\\text{BH}}$ collapse into multipole expansions $\\mathcal{M}_c$, yielding $O(N\\log M)$ evaluation that degrades smoothly under missing CAD faces [@globe2025; @erwin2025].",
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
        "The three foundational operator families encode distinct inductive biases. **FNO** excels on periodic regular grids via global spectral convolutions [@li2021fno]; **DeepONet** evaluates arbitrary query coordinates $y$ through inner products of branch and trunk networks [@lu2021deeponet]; and **MeshGraphNets** enforce strict local geometric conformity on arbitrary CAD meshes at $O(k|E|)$ cost [@pfaff2021]. Industrial 3D aerodynamics often pairs local graph or ball-query encoders with global latent attention to get both wall accuracy and instant domain-wide reach.",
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
        "When node density $\\rho_{\\text{node}}(\\mathbf{x})$ is uniform, partial-cell scans still skew the centroid toward the starting octant, and near a `20` times stretched boundary layer the skew becomes severe because wall cells contain an order of magnitude more points than outer cells [@geotransolver2025]. Feeding biased neighbor offsets into a message-passing or cross-attention encoder injects an artificial directional drift into wall shear and pressure gradients that violates rotational equivariance [@warp2022].",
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
        "Eliminating the negative-octant bug requires scanning all `25` hash buckets in 2D (or `125` in 3D) within radius $r$ and maintaining a tiny per-thread max-heap or reservoir of the $K$ closest Euclidean candidates (or unbiased reservoir sampling when $K$ is capped) [@geotransolver2025]. On modern GPUs, register-resident top-$K$ tracking adds minimal arithmetic overhead because ball queries are memory-bandwidth bound on L4-class hardware (~`300` GB/s GDDR6), preserving millisecond latency while zeroing directional bias [@williams2009roofline; @warp2022].",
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
        "Compressing $N$ nodes to $M$ slices replaces a memory-bound $N \\times N$ attention matrix with tall-skinny matrix multiplications ($N \\times M$ by $M \\times C$) that achieve high arithmetic intensity on Tensor Cores [@williams2009roofline; @wu2024transolver]. On VKI-LS59 benchmarks using an NVIDIA L4 GPU (`300` GB/s bandwidth, `121` TFLOP/s dense bf16), **FLARE++** reaches `10.0` ms per forward pass and **GeoTransolver** spans `10.5` to `35.9` ms, compared to `126.7` to `294.5` ms for pointer-chasing Barnes-Hut tree traversals in GLOBE [@flare2025; @geotransolver2025].",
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
        "Increasing the physics-slice count $M$ expands the effective rank of the global attention operator, letting separate tokens specialize on stagnation points, shock fronts, and wake eddies without mixing opposing pressure gradients [@wu2024transolver]. To retain sharp boundary geometry alongside global slices, **GeoTransolver** couples physics-slice self-attention with Geometry-Aware Local Embedding (GALE) cross-attention anchored on surface neighborhoods, combining the best of ball queries and token transformers [@geotransolver2025; @flare2025].",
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
        "Both **Erwin** and **GLOBE** achieve $O(N\\log M)$ scaling on unstructured point clouds without uniform grids, yet use complementary hierarchies. Erwin organizes points into a balanced ball tree and runs local attention inside tree balls with cross-ball coarsening [@erwin2025]. GLOBE embeds exact analytical 2D/3D Green's fundamental solutions inside a Barnes-Hut tree over CAD faces, giving built-in asymptotic decay ($1/r$ or $\\ln r$) out to unbounded external far fields where finite grids need artificial far-field boundaries [@globe2025].",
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
        "A $p$-th order Barnes-Hut multipole expansion guarantees relative approximation error shrinking geometrically as $\\theta_{\\text{BH}}^{\\,p+1}$ whenever $s/d < \\theta_{\\text{BH}}$ [@globe2025]. Crucially, because the potential at an interior air query point is a smooth integral over the entire surface, deleting `15%` of random CAD faces removes only their area-weighted kernel contributions $\\Delta A_j / r_j$ rather than breaking a topological watertightness invariant. Away from an immediate missing panel, far-field multipole summaries stay accurate and well-conditioned [@globe2025; @erwin2025].",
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
