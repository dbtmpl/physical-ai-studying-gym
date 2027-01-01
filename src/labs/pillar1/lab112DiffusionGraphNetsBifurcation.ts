import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  divergingColor,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  humanizeCanvasLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type DgnEvalResult,
  type DgnModelMode,
  evaluateDgnEllipse
} from "../../sim/pbdlCfdGen";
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

export interface Lab112Sim {
  angleDeg: number;
  sampleIdx: number;
  res: DgnEvalResult;
  lastKey: string;
  showRight: boolean;
}

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return { x: box.x, y: box.y, w: box.w, h: box.h, cx: box.x + box.w * 0.5, cy: box.y + box.h * 0.5, fullW: root.fullW, fullH: root.fullH };
}

function ensureSim112(sim: Lab112Sim, params: LabParams): void {
  const re = clamp(Number(params.reynolds ?? 92), 20, 140);
  const ar = clamp(Number(params.aspectRatio ?? 2.0), 1.0, 2.4);
  const ang = clamp(Number(params.angleDeg ?? sim.angleDeg), -35, 35);
  sim.angleDeg = ang;
  const raw = String(params.dgnModel ?? "node_indep_gmm");
  const model: DgnModelMode =
    raw === "vanilla_mse_gnn" || raw === "node_indep_gmm" || raw === "vgae_latent" || raw === "ddpm_dgn" || raw === "flow_ldgn"
      ? raw
      : "node_indep_gmm";
  const betaKl = clamp(Number(params.betaKl ?? 0.4), 0.01, 2.0);
  const nfe = Math.round(clamp(Number(params.nfe ?? 4), 1, 16));
  const key = `${re.toFixed(1)}|${ar.toFixed(2)}|${ang.toFixed(0)}|${model}|${betaKl.toFixed(2)}|${nfe}|${sim.sampleIdx}`;
  if (key !== sim.lastKey) {
    sim.res = evaluateDgnEllipse({ reynolds: re, aspectRatio: ar, angleDeg: ang, model, betaKl, nfe, sampleIdx: sim.sampleIdx });
    sim.lastKey = key;
  }
}

const Lab112Inspector: React.FC<LabInspectorProps<Lab112Sim>> = ({ sim, params }) => {
  ensureSim112(sim, params);
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Wake Bifurcation & Mesh"),
      React.createElement("div", null, `Regime: ${sim.res.isOscillating ? "Oscillating (+ω / −ω)" : "Steady Unimodal"}`),
      React.createElement("div", null, `Nodes / Edges: ${sim.res.mesh.nodes.length} / ${sim.res.mesh.edges.length}`),
      React.createElement("div", null, `Active Sample: #${sim.res.activeSampleIdx + 1} / 16`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Distributional Wasserstein-2"),
      React.createElement("div", null, `Marginal Node-Wise W₂: ${sim.res.marginalW2.toFixed(3)}`),
      React.createElement("div", null, `Global Joint Mode W₂: ${sim.res.jointW2.toFixed(3)}`)
    )
  );
};

function drawMeshPanel(ctx: CanvasRenderingContext2D, box: SafeRect, sim: Lab112Sim, model: string) {
  const regime = sim.res.isOscillating ? "Re > 47: Bimodal" : "Re ≤ 47: Steady";
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    "Unstructured Ellipse Graph Mesh",
    `${humanizeCanvasLabel(model)} · ${regime}`,
    PALETTE.blue
  );
  const w = Math.max(100, inner.w - 16);
  const h = Math.max(90, inner.h - 14);
  const x0 = inner.x + 8;
  const y0 = inner.y + 4;
  const toX = (u: number) => x0 + u * w;
  const toY = (v: number) => y0 + (1 - v) * h;

  const field = sim.res.sampleFields[sim.res.activeSampleIdx];
  const nodes = sim.res.mesh.nodes;

  // Filled triangle vorticity patches
  for (const [i0, i1, i2] of sim.res.mesh.triangles) {
    const avg = (field[i0] + field[i1] + field[i2]) / 3;
    ctx.fillStyle = divergingColor(clamp(avg, -1, 1), 0.72);
    ctx.beginPath();
    ctx.moveTo(toX(nodes[i0].x), toY(nodes[i0].y));
    ctx.lineTo(toX(nodes[i1].x), toY(nodes[i1].y));
    ctx.lineTo(toX(nodes[i2].x), toY(nodes[i2].y));
    ctx.closePath();
    ctx.fill();
  }

  // Graph edges
  ctx.strokeStyle = "rgba(15,23,42,0.18)";
  ctx.lineWidth = 0.85;
  for (const [a, b] of sim.res.mesh.edges) {
    ctx.beginPath();
    ctx.moveTo(toX(nodes[a].x), toY(nodes[a].y));
    ctx.lineTo(toX(nodes[b].x), toY(nodes[b].y));
    ctx.stroke();
  }

  // Graph nodes
  nodes.forEach((nd, i) => {
    ctx.fillStyle = divergingColor(clamp(field[i], -1, 1), 0.98);
    ctx.beginPath();
    ctx.arc(toX(nd.x), toY(nd.y), 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  });

  // Rotatable solid ellipse body
  ctx.save();
  ctx.translate(toX(0.34), toY(0.5));
  ctx.rotate(-sim.res.mesh.angleRad);
  ctx.fillStyle = "#e2e8f0";
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.ellipse(0, 0, sim.res.mesh.a * w, sim.res.mesh.b * h, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawW2AndPathPanel(ctx: CanvasRenderingContext2D, box: SafeRect, res: DgnEvalResult, showPaths: boolean) {
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    showPaths ? "Marginal vs. Joint W₂ & Latent Transport" : "Marginal vs. Joint Wasserstein-2 (W₂)",
    "Lower W₂ = Better",
    PALETTE.purple
  );
  const compact = inner.h < 200;
  const pw = Math.max(80, inner.w - (compact ? 16 : 32));
  const bx = inner.x + (compact ? 8 : 16);
  const by = inner.y + (compact ? 4 : 14);

  // Top: Marginal vs Joint W_2 horizontal bars
  const maxW = 1.2;
  const bars = [
    { label: "Marginal Node W₂", v: res.marginalW2, c: PALETTE.blue },
    { label: "Global Joint W₂", v: res.jointW2, c: res.jointW2 > 0.45 ? PALETTE.red : PALETTE.green }
  ];
  const rowStep = showPaths ? (compact ? 20 : 34) : Math.min(48, Math.max(26, (inner.h - 24) * 0.44));
  const barH = compact ? 7 : 12;
  bars.forEach((b, idx) => {
    const y = by + idx * rowStep;
    ctx.fillStyle = PALETTE.ink;
    ctx.font = compact ? "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(b.label, bx, y + (compact ? 6 : 8));
    ctx.textAlign = "right";
    ctx.fillText(`${b.v.toFixed(3)}${b.v > maxW ? " ↑" : ""}`, bx + pw, y + (compact ? 6 : 8));
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(bx, y + (compact ? 9 : 13), pw, barH);
    ctx.fillStyle = b.c;
    const fillW = b.v <= 0 ? 0 : clamp(b.v / maxW, 0, 1) * pw;
    ctx.fillRect(bx, y + (compact ? 9 : 13), fillW, barH);
  });

  // Compact x-ticks (0, 0.6, 1.2) below W2 bars
  const lastBarBottom = by + rowStep + (compact ? 9 : 13) + barH;
  const tickY = lastBarBottom + 9;
  ctx.font = "500 8px ui-monospace, monospace";
  ctx.fillStyle = PALETTE.sub;
  ctx.textBaseline = "middle";
  for (const [xv, lbl] of [
    [0, "0"],
    [0.6, "0.6"],
    [1.2, "1.2"]
  ] as [number, string][]) {
    const tx = bx + (xv / maxW) * pw;
    ctx.textAlign = xv === 0 ? "left" : xv === 1.2 ? "right" : "center";
    ctx.fillText(lbl, tx, tickY);
  }

  if (!showPaths) return;

  // Bottom: DDPM curved path vs Flow Matching straight OT path (bounded strictly inside inner)
  const barsEnd = tickY + 6;
  const pillZoneH = 22;
  const py = Math.max(barsEnd, by + (compact ? 50 : Math.max(80, (inner.h - 36) * 0.48)));
  const ph = Math.max(24, inner.y + inner.h - pillZoneH - py);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(bx, py, pw, ph);
  const toX = (u: number) => bx + ((u + 1.1) / 2.2) * pw;
  const toY = (v: number) => py + ((0.9 - v) / 1.8) * ph;

  const drawCurve = (pts: [number, number][], color: string, dash?: number[]) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.1;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    pts.forEach(([u, v], i) => (i === 0 ? ctx.moveTo(toX(u), toY(v)) : ctx.lineTo(toX(u), toY(v))));
    ctx.stroke();
    ctx.restore();
  };
  drawCurve(res.ddpmPath, PALETTE.orange, [5, 3]);
  drawCurve(res.flowPath, PALETTE.green);

  const z0x = toX(-0.85);
  const z0y = toY(-0.55);
  ctx.fillStyle = PALETTE.ink;
  ctx.beginPath();
  ctx.arc(z0x, z0y, 3.8, 0, Math.PI * 2);
  ctx.fill();

  const z1x = toX(0.85);
  const z1y = toY(0.55);
  ctx.fillStyle = PALETTE.purple;
  ctx.beginPath();
  ctx.arc(z1x, z1y, 3.8, 0, Math.PI * 2);
  ctx.fill();

  ctx.save();
  ctx.font = "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.ink;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText("noise z₀", z0x + 6, Math.min(py + ph - 6, z0y + 1));
  ctx.fillStyle = PALETTE.purple;
  ctx.textAlign = "right";
  ctx.fillText("wake z₁", z1x - 6, Math.max(py + 7, z1y - 1));
  ctx.restore();

  const pillY = Math.min(inner.y + inner.h - 11, py + ph + 11);
  drawPillLabel(
    ctx,
    inner.w < 310 ? "DDPM (orange) vs. Flow (green)" : "DDPM curved (orange) vs. Flow Match straight (green)",
    bx + pw * 0.5,
    pillY,
    {
      font: "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace",
      padX: 6,
      padY: 2,
      bounds: { x: inner.x, y: inner.y, w: inner.w, h: inner.h }
    }
  );
}

export const lab112DiffusionGraphNetsBifurcation: LabDefinition<Lab112Sim> = {
  slug: "diffusion-graph-nets-bifurcation-w2",
  code: "1.12",
  pillarId: "pillar1",
  title: "Diffusion Graph Nets, Bifurcations & Wasserstein-2",
  shortTitle: "DGN & W₂ Accuracy",
  subtitle:
    "Explore unstructured body-fitted ellipse meshes across the Hopf vortex-shedding bifurcation, comparing DDPM vs. Flow Matching Graph Nets and marginal vs. joint Wasserstein-2 accuracy.",
  tags: ["ML Architecture", "2026 Frontier"],
  previewKind: "dgn",
  controlsSummary:
    "Drag the pitch tip on the ellipse mesh, cross Re_c = 47, compare 5 graph models, and tune VGAE β_KL or sampling NFE.",
  landmarkPapers: ["thuerey2021pbdl", "lino2025dgn", "lipman2023", "ho2020"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: DGN & W₂ Accuracy",
      body: "Hold a flat paddle sideways in a fast stream and watch the water behind it: above a critical speed, alternating left-and-right whirlpools peel off unpredictably. In this lab, you will explore how generative graph networks sample realistic multimodal wakes on curved unstructured meshes, why per-node error metrics can be fooled by checkerboards, and how straight-path latent flow matching scales to full 3D wings.",
      callout: "Explore unstructured body-fitted ellipse meshes across the Hopf vortex-shedding bifurcation, comparing DDPM vs. Flow Matching Graph Nets and marginal vs. joint Wasserstein-2 accuracy.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-ellipse-mesh",
      kicker: "Unstructured Geometries",
      title: "Generating Wakes on Curved Bodies Without Pixel Grids",
      body: "On screen right now is a **body-fitted unstructured triangular mesh** (`72` nodes and roughly `200` edges) hugging a solid gray ellipse densely along its curved skin while stretching downstream into the wake (drag the pitch tip to tilt the body, or click the canvas to cycle `16` sampled wakes).\n\nBecause curved metal surfaces never line up with square pixels, **Graph Neural Networks (GNNs)** compute edge-relative messages $\\mathbf{m}_{ij} = \\phi_e(\\mathbf{h}_i, \\mathbf{h}_j, \\mathbf{x}_j - \\mathbf{x}_i)$ directly along mesh edges so boundary curvature and airflow stay tightly linked. Next, we cross the speed threshold where one calm wake splits into two opposing swirl branches.",
      callout: "Triangles pack densely along the curved ellipse skin and stretch downstream into the wake without wasting uniform far-field pixels.",
      presetPatch: { reynolds: 30, dgnModel: "flow_ldgn", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      canvasStage: "mesh",
      hudIndices: [0, 3],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-hopf-bifurcation",
      kicker: "Reynolds Bifurcation",
      title: "Past Re = 47, One Steady Wake Splits Into Two Modes",
      body: "Slide 1 showed a calm, steady wake at low flow speed (`Re = 30`). The **Reynolds number** ($Re$) compares fluid inertia against viscous damping. Below critical threshold $Re_c \\approx 47$, viscosity keeps eddies behind the ellipse symmetric and steady.\n\nOnce $Re$ crosses `47`, real fluid physics triggers a **supercritical Hopf bifurcation**. Shedding amplitude grows as $A_{\\text{shed}} \\propto \\sqrt{\\max(0, Re - Re_c)}$ as alternating positive and negative **vorticity** swirls ($+\\omega$ and $-\\omega$, measuring local fluid spin) peel off periodically. Quick gut check: for $Re \\le 47$, $\\max(0, Re - 47) = 0$ so the wake stays steady; above `47`, two opposite swirling branches open up.\n\nBecause random snapshots visit $+\\omega$ and $-\\omega$ equally, deterministic **MSE GNN** regression outputs the conditional mean $\\mathbb{E}[\\omega] = \\frac{1}{2}(+\\omega) + \\frac{1}{2}(-\\omega) = 0$, washing the real wake into bland gray (a **mean-averaging neural artifact**). Next, we see why a naive probabilistic fix falls into a subtle metric trap.",
      callout: "Above Re = 47, real vortex shedding splits into opposite +ω and -ω branches, which deterministic MSE regression averages to gray.",
      presetPatch: { reynolds: 95, dgnModel: "vanilla_mse_gnn", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      canvasStage: "mesh",
      hudIndices: [0, 3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-w2-trap",
      kicker: "Distributional Accuracy",
      title: "Node-Wise GMM and the Wasserstein-2 Trap",
      body: "Slide 2 showed why predicting one average wake erases bimodal vortex shedding. The most tempting naive probabilistic fix is an **Independent Gaussian Mixture Model (Indep GMM)** that treats every mesh vertex separately: $q_{\\text{indep}}(\\omega_1, \\dots, \\omega_N) = \\prod_{i=1}^{N} q_i(\\omega_i)$, fitting $+\\omega$ and $-\\omega$ modes independently at each node.\n\nTo grade distributional accuracy, we measure **Wasserstein-2** ($W_2$, *Earth Mover's Distance*, where `0` means identical distributions). Look at the blue **Marginal Node** $W_2$ bar on the right: it stays impressively tiny!\n\nNow look at the mesh on the left. Because factorized sampling flips a separate coin at every vertex ($\\text{Cov}(\\omega_i, \\omega_j) = 0$), adjacent triangles pick opposite signs and shatter the wake into an unphysical **salt-and-pepper checkerboard artifact**. Next, we reveal the global metric that catches this disguise immediately.",
      callout: "Click the mesh to draw fresh samples: independent per-node coin flips match individual histograms while destroying smooth spatial eddies.",
      presetPatch: { reynolds: 95, dgnModel: "node_indep_gmm", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2, 3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-joint-w2",
      kicker: "Whole-Field Coherence",
      title: "Why Global Joint W2 Catches Uncorrelated Checkerboards",
      body: "Slide 3 exposed a dangerous evaluation illusion: a checkerboard wake can score near-zero error when graded one mesh vertex at a time. For equal-sized 1D ensembles sorted into quantiles $a_{(i)}$ and $b_{(i)}$, empirical Wasserstein-2 equals $W_2(\\mu, \\nu) = (\\frac{1}{N}\\sum_{i=1}^{N} (a_{(i)} - b_{(i)})^2)^{1/2}$. **Marginal Node** $W_2$ runs this check separately at each vertex, completely blind to whether neighboring vertices picked the same shedding branch.\n\n**Global Joint** $W_2$ instead projects entire wake fields onto coherent global spatial modes before comparing distributions. That tests whether all nodes across the wake lock together onto one physical branch at once.\n\nLook at the tall red bar on the right: the instant cross-edge correlation breaks, **Global Joint** $W_2$ spikes sharply red. Next, we ask how to generate coherent whole-field graphs fast enough for `100,000`-node 3D wings.",
      callout: "Global Joint W₂ spikes red whenever neighboring nodes disagree across mesh edges, exposing uncorrelated checkerboard noise.",
      presetPatch: { reynolds: 120, dgnModel: "node_indep_gmm", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-vgae-kl",
      kicker: "Latent Bottleneck",
      title: "Compressing Graphs With VGAE and Avoiding KL Collapse",
      body: "Slides 3 and 4 showed we need a generative model that couples all mesh nodes coherently. Running iterative denoising directly on a `100,000`-node 3D aircraft mesh is slow and memory-heavy. **Latent Diffusion Graph Nets (LDGN)** solve this by first compressing the mesh field $Z$ into a compact latent code $z$ using a **Variational Graph Autoencoder (VGAE)**.\n\nThe `VGAE` loss $\\mathcal{L}_{\\text{VGAE}} = \\mathbb{E}_q[\\|Z - \\hat{Z}\\|_2^2] + \\beta_{\\text{KL}}\\, D_{\\text{KL}}(q(z \\mid Z) \\parallel \\mathcal{N}(0, I))$ balances reconstruction accuracy against a **Kullback-Leibler (KL)** prior penalty weighted by $\\beta_{\\text{KL}}$.\n\nQuick gut check: crank $\\beta_{\\text{KL}}$ too high, and the encoder gives up on encoding the wake, collapsing $q(z \\mid Z) \\to \\mathcal{N}(0, I)$ (**posterior collapse**) and washing crisp $+\\omega$ and $-\\omega$ wakes back to bland gray on screen. Lowering $\\beta_{\\text{KL}}$ restores sharp contrast. Next, we compare two ways to sample latent codes inside this compressed graph space.",
      callout: "Excessive β_KL pulls latent wake codes toward zero (posterior collapse), blurring strong +ω and -ω shedding modes.",
      presetPatch: { reynolds: 95, dgnModel: "vgae_latent", aspectRatio: 2.0, angleDeg: 14, betaKl: 1.6, nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-ldgn-fm",
      kicker: "Latent Graph Generation",
      title: "DDPM Curved Paths vs. Straight Flow-Matching LDGN",
      body: "Slide 5 compressed the unstructured mesh into a compact `VGAE` latent space. Look at the bottom-right transport plot showing how generative models carry random Gaussian **noise** $z_0$ into a coherent **wake** $z_1$ conditioned on geometry graph $\\mathcal{G}_c$ (ellipse shape, pitch, and $Re$).\n\nClassic **DDPM** reverses a curved noisy **stochastic differential equation (SDE)** (orange dashed curve). Because a curved path bends sharply, taking large steps accumulates discretization error unless you spend many **Neural Function Evaluations (NFE)** (network forward passes).\n\n**Flow Matching** (solid green line) instead integrates a straight **Optimal Transport (OT)** deterministic **ordinary differential equation (ODE)** $dz_t / dt = v_\\theta(z_t, t \\mid \\mathcal{G}_c)$ pointing straight from $z_0$ to $z_1$. Straight paths integrate accurately in just a few NFEs, letting **Flow LDGN** drive both Marginal and Global Joint $W_2$ low while synthesizing `3,000` 3D turbulent wing wakes in `2.43 GPU minutes` versus `2,989 CPU minutes` for classical CFD. Next, you put all four mechanisms to the test.",
      callout: "Straight green Optimal Transport Flow Matching paths lock both Marginal and Global Joint W₂ low in far fewer NFE steps than curved DDPM.",
      presetPatch: { reynolds: 95, dgnModel: "flow_ldgn", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.1, nfe: 4 },
      canvasStage: "paths",
      hudIndices: [1, 2, 3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    reynolds: 92,
    aspectRatio: 2.0,
    angleDeg: 14,
    dgnModel: "node_indep_gmm",
    betaKl: 0.4,
    nfe: 4
  },
  controls: [
    { kind: "slider", key: "reynolds", label: "Reynolds Number (Re)", min: 20, max: 140, step: 2, format: (v) => `${Math.round(v)}` },
    {
      kind: "segment",
      key: "dgnModel",
      label: "Graph Model",
      options: [
        { value: "vanilla_mse_gnn", label: "MSE" },
        { value: "node_indep_gmm", label: "Indep GMM" },
        { value: "vgae_latent", label: "VGAE" },
        { value: "ddpm_dgn", label: "DDPM" },
        { value: "flow_ldgn", label: "Flow LDGN" }
      ]
    },
    { kind: "slider", key: "betaKl", label: "VGAE KL Weight (β_KL)", min: 0.01, max: 2.0, step: 0.05, format: (v) => v.toFixed(2), visibleWhen: (p) => p.dgnModel === "vgae_latent" },
    { kind: "slider", key: "nfe", label: "Denoising Steps (NFE)", min: 1, max: 16, step: 1, format: (v) => `${Math.round(v)}`, visibleWhen: (p) => p.dgnModel === "ddpm_dgn" || p.dgnModel === "flow_ldgn" },
    { kind: "slider", key: "aspectRatio", label: "Ellipse Aspect Ratio", min: 1.0, max: 2.4, step: 0.1, format: (v) => v.toFixed(1) }
  ],
  presets: [
    { id: "steady-re30", label: "Steady Wake (Re = 30)", description: "Below Re_c = 47, flow stays unimodal and symmetric.", params: { reynolds: 30, dgnModel: "flow_ldgn", nfe: 4 } },
    { id: "gmm-w2-trap", label: "Indep GMM Checkerboard Trap", description: "Matches per-node marginal W₂ while destroying spatial coherence.", params: { reynolds: 95, dgnModel: "node_indep_gmm" } },
    { id: "vgae-high-kl", label: "VGAE High β_KL Collapse", description: "Strong KL penalty pulls latents toward zero and blurs shedding.", params: { reynolds: 95, dgnModel: "vgae_latent", betaKl: 1.6 } },
    { id: "flow-ldgn-4nfe", label: "Flow LDGN (4 NFE)", description: "Straight latent transport recovers coherent joint wake modes cleanly.", params: { reynolds: 95, dgnModel: "flow_ldgn", nfe: 4 } }
  ],
  steps: [
    {
      id: "step-1-bifurcation",
      title: "Cross the Critical Hopf Bifurcation",
      body: "On screen, airflow sits in the calm laminar regime (`Re = 30`), safely below $Re_c \\approx 47$, where a single symmetric wake exists and the deterministic **MSE** graph network reproduces it cleanly.\n\nAn engineer tests this **MSE** GNN at `Re = 30`, sees an accurate prediction, and claims the same squared-error objective will remain equally sharp at much higher Reynolds numbers well past $Re_c \\approx 47$. Put that claim to the test by exploring the strong post-bifurcation vortex-shedding regime under **MSE** and inspecting what happens to the predicted vorticity triangles.",
      tryPrompt: "Falsify the engineer's claim by driving the flow into the strong post-bifurcation vortex-shedding regime under **MSE** and observing the wake.",
      presetPatch: { reynolds: 30, dgnModel: "vanilla_mse_gnn", aspectRatio: 2.0, angleDeg: 14 },
      canvasStage: "mesh",
      hudIndices: [0, 3],
      visibleControls: ["reynolds", "dgnModel"],
      goal: {
        prompt: "Explore the strong post-bifurcation Reynolds regime well past $Re_c \\approx 47$ to test deterministic MSE behavior.",
        hint: "Once $Re$ rises well above the critical Hopf bifurcation $Re_c \\approx 47$ and snapshots split equally between $+\\omega$ and $-\\omega$, what single field minimizes expected squared error $\\mathbb{E}[\\|\\hat{\\omega} - \\omega\\|_2^2]$?",
        check: (_sim, p) => Number(p.reynolds) >= 80,
        progressText: (_sim, p) => `Re = ${Math.round(Number(p.reynolds))}`
      },
      whyExplanation:
        "You just refuted the claim that `Re = 30` accuracy generalizes past bifurcation. Above $Re_c \\approx 47$, inertia overcomes viscosity and spawns a limit cycle whose snapshots split equally between opposite-sign shedding modes ($+\\omega$ and $-\\omega$) with amplitude growing as $\\sqrt{Re - Re_c}$. Minimizing MSE outputs the conditional mean $\\mathbb{E}[\\omega] = \\frac{1}{2}(+\\omega) + \\frac{1}{2}(-\\omega) = 0$; deterministic MSE is fast and optimal below $Re_c$, yet fundamentally fails once conditional distributions turn multimodal.",
      takeaway: "Deterministic mean-squared regression works below bifurcation $Re_c$ but collapses bimodal shedding wakes above $Re_c$.",
      formalization: {
        label: "Supercritical Hopf Bifurcation",
        formula: "A_{\\text{shed}} \\propto \\sqrt{\\max(0,\\; Re - Re_c)}, \\quad Re_c \\approx 47",
        note: "Here $A_{\\text{shed}}$ is vortex-shedding amplitude; two symmetric opposite-sign shedding branches carry equal snapshot probability.",
        citations: ["lino2025dgn", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-w2-trap",
      title: "Spot the Marginal vs. Joint Wasserstein-2 Trap",
      bridgePages: [
        {
          id: "bridge-112-w2",
          kicker: "Concept Bridge",
          title: "GMMs, Earth Mover's Distance (W2), and Marginal vs. Joint Checks",
          body: "Step 1 proved that deterministic MSE averages bimodal wakes to gray. Now inspect the newly revealed right-hand **Wasserstein-2** ($W_2$) diagnostic panel, which scores Earth Mover's Distance (`0` = exact match) between generated and true wake distributions.\n\n**Marginal Node** $W_2$ checks each mesh vertex's 1D histogram in isolation, whereas **Global Joint** $W_2$ grades full multi-node wake coherence simultaneously. Next, you will test whether predicting a bimodal distribution independently at every vertex solves multimodal wake generation or merely fools the marginal metric.",
          callout: "Never trust per-node marginal accuracy alone; inspect Global Joint W₂ to confirm spatially coherent vortices.",
          presetPatch: { reynolds: 95, dgnModel: "node_indep_gmm", nfe: 4 },
          canvasStage: "w2",
          hudIndices: [1, 2, 3]
        }
      ],
      body: "On screen at `Re = 95`, the deterministic **MSE** model shows elevated bars on both **Marginal Node** $W_2$ and **Global Joint** $W_2$ because gray predictions miss both $+\\omega$ and $-\\omega$ peaks.\n\nA colleague proposes fixing this by giving every mesh vertex its own independent bimodal mixture distribution, arguing that matching every node's marginal distribution guarantees realistic wakes. Test the graph models (clicking the mesh to draw fresh samples) to expose the model whose **Marginal Node** $W_2$ looks small while **Global Joint** $W_2$ stays severely elevated.",
      tryPrompt: "Falsify the independent-node proposal by finding the probabilistic graph model whose **Marginal Node** $W_2$ stays low while **Global Joint** $W_2$ remains high, clicking the mesh to audit samples.",
      presetPatch: { reynolds: 95, dgnModel: "vanilla_mse_gnn", nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2, 3],
      visibleControls: ["dgnModel"],
      goal: {
        prompt: "Expose the marginal-versus-joint evaluation trap by identifying the graph model whose per-node marginal error stays low while global joint coherence fails.",
        hint: "If a model fits $+\\omega$ and $-\\omega$ accurately at each individual node $i$ without coupling neighboring nodes $(i, j)$ along mesh edges, which model exhibits that factorized behavior?",
        check: (sim, p) => {
          ensureSim112(sim, p);
          return String(p.dgnModel) === "node_indep_gmm" && sim.res.jointW2 > sim.res.marginalW2;
        },
        progressText: (sim, p) => {
          ensureSim112(sim, p);
          return `Marg=${sim.res.marginalW2.toFixed(2)}, Joint=${sim.res.jointW2.toFixed(2)}`;
        }
      },
      whyExplanation:
        "You just uncovered the factorized-likelihood trap. `Indep GMM` models $q(\\omega_1, \\dots, \\omega_N) = \\prod_i q_i(\\omega_i)$, so each vertex matches its 1D marginal histogram (`Marginal W₂` stays tiny) while zero spatial covariance ($\\text{Cov}(\\omega_i, \\omega_j) = 0$) shatters the wake into $2^N$ salt-and-pepper checkerboards instead of `2` smooth physical shedding branches, driving **Global Joint** $W_2$ sharply red.",
      takeaway: "Always measure global joint Wasserstein-2 distance, not only marginal node-wise $W_2$, on spatial physics fields.",
      formalization: {
        label: "1D Empirical Wasserstein-2 Distance",
        formula: "W_2(\\mu, \\nu) = \\left(\\frac{1}{N} \\sum_{i=1}^N \\bigl(a_{(i)} - b_{(i)}\\bigr)^2\\right)^{1/2}",
        note: "Applied both node-wise (marginal) and on coherent global wake mode projections (joint).",
        citations: ["lino2025dgn"]
      }
    },
    {
      id: "step-3-vgae-kl",
      title: "Rescue the VGAE Bottleneck From KL Posterior Collapse",
      bridgePages: [
        {
          id: "bridge-112-vgae",
          kicker: "Concept Bridge",
          title: "Latent Bottlenecks: VGAE Encoder-Decoder and Posterior Collapse",
          body: "Steps 1 and 2 showed why we need whole-graph generative coupling. Because running iterative denoising directly on huge 3D meshes is expensive, **Latent Diffusion Graph Nets (LDGN)** first compress the mesh into a compact latent vector $z$ using a **Variational Graph Autoencoder (VGAE)**.\n\nIts objective $\\mathcal{L}_{\\text{VGAE}} = \\mathbb{E}_q[\\|Z - \\hat{Z}\\|_2^2] + \\beta_{\\text{KL}}\\, D_{\\text{KL}}(q(z \\mid Z) \\parallel \\mathcal{N}(0, I))$ trades reconstruction fidelity against prior regularity. Next, you will test how KL weight $\\beta_{\\text{KL}}$ governs wake sharpness inside the `VGAE` bottleneck.",
          callout: "Watch how β_KL governs the balance between matching the unit Gaussian prior and preserving sharp +ω and -ω wake modes.",
          presetPatch: { reynolds: 95, dgnModel: "vgae_latent", betaKl: 1.6, nfe: 4 },
          canvasStage: "w2",
          hudIndices: [1, 2, 3]
        }
      ],
      body: "On screen, **VGAE** starts at heavy KL weight ($\\beta_{\\text{KL}} = 1.6$), leaving the mesh washed-out gray with both $W_2$ bars elevated because **posterior collapse** pulls encoded wakes $q(z \\mid Z)$ tightly toward $\\mathcal{N}(0, I)$.\n\nA practitioner sees the faded wake and argues that *increasing* the KL prior penalty even further will make prior sampling cleaner and sharpen the vortices. Falsify that claim inside **VGAE** by finding the regularization regime that breaks posterior collapse and restores crisp opposite-sign vortex wakes.",
      tryPrompt: "Falsify the stronger-prior claim inside **VGAE** by finding the KL-weighting regime that escapes posterior collapse and restores sharp bimodal vortex wakes.",
      presetPatch: { reynolds: 95, dgnModel: "vgae_latent", betaKl: 1.6, nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2, 3],
      visibleControls: ["dgnModel", "betaKl"],
      goal: {
        prompt: "Escape VGAE posterior collapse so crisp opposite-sign vortex wakes return across the unstructured mesh.",
        hint: "In $\\mathcal{L}_{\\text{VGAE}} = \\mathbb{E}_q[\\|Z - \\hat{Z}\\|_2^2] + \\beta_{\\text{KL}}\\, D_{\\text{KL}}(q(z\\mid Z) \\parallel \\mathcal{N}(0, I))$, which direction of $\\beta_{\\text{KL}}$ lets reconstruction contrast outweigh matching the zero-mean prior?",
        check: (_sim, p) => String(p.dgnModel) === "vgae_latent" && Number(p.betaKl) <= 0.15,
        progressText: (_sim, p) => `β_KL = ${Number(p.betaKl).toFixed(2)}`
      },
      whyExplanation:
        "You just navigated the variational rate-distortion curve. Excessive $\\beta_{\\text{KL}}$ drives information rate $D_{\\text{KL}} \\to 0$ (posterior collapse), causing the decoder to ignore latent codes and output bland gray averages; reducing $\\beta_{\\text{KL}}$ restores crisp $+\\omega / -\\omega$ reconstructions. The honest tradeoff is that very low $\\beta_{\\text{KL}}$ leaves non-Gaussian holes in the aggregated posterior $q(z)$, which is precisely why two-stage `LDGN` fits an expressive conditional diffusion or flow-matching prior in latent space instead of sampling $\\mathcal{N}(0, I)$ directly.",
      takeaway: "In variational graph autoencoders, KL weighting trades sample sharpness against latent prior smoothness, motivating two-stage latent generative priors.",
      formalization: {
        label: "Beta-VGAE Objective",
        formula: "\\mathcal{L}_{\\text{VGAE}} = \\mathbb{E}_{q}[\\|Z - \\hat{Z}\\|_2^2] + \\beta_{\\text{KL}}\\, D_{\\text{KL}}(q(z|Z) \\| \\mathcal{N}(0, I))",
        note: "LDGN first learns a compact graph latent space with a VGAE, then runs diffusion or flow matching inside it.",
        citations: ["lino2025dgn"]
      }
    },
    {
      id: "step-4-flow-ldgn",
      title: "Recover Coherent Joint Wakes With Flow LDGN",
      bridgePages: [
        {
          id: "bridge-112-paths",
          kicker: "Concept Bridge",
          title: "Curved DDPM SDEs vs. Straight Optimal-Transport Flow Matching",
          body: "Step 3 prepared a sharp compressed latent graph space. Now inspect the newly opened bottom-right transport diagram tracing trajectories from Gaussian **noise** $z_0$ to a coherent **wake** $z_1$ conditioned on geometry graph $\\mathcal{G}_c$ (ellipse shape, pitch angle, and $Re$).\n\nThe orange dashed curve shows **DDPM** reversing a curved noisy SDE, whereas the solid green line shows **Flow Matching** integrating a straight **Optimal Transport (OT)** ODE $dz_t/dt = v_\\theta(z_t, t \\mid \\mathcal{G}_c)$. Next, you will test how trajectory curvature and **NFE** (Neural Function Evaluations) govern coherent joint wake accuracy.",
          callout: "Straight green Flow Matching paths eliminate curvature discretization error and unlock accurate low-NFE sampling.",
          presetPatch: { reynolds: 95, dgnModel: "ddpm_dgn", nfe: 2, betaKl: 0.1 },
          canvasStage: "paths",
          hudIndices: [1, 2, 3]
        }
      ],
      body: "On screen, **DDPM** runs at an ultra-coarse budget (`2` NFE) along its curved dashed orange path, leaving noticeable discretization error and elevated **Global Joint** $W_2$.\n\nAn aerospace design loop requires generating coherent bimodal wakes in only a handful of **Neural Function Evaluations (NFE)** per sample. Explore the latent graph generators and low-step budgets (clicking the mesh to verify every draw locks onto one coherent branch, or tilting the ellipse pitch tip) to bring both **Marginal** and **Global Joint** $W_2$ into the green regime using straight-path latent transport, then complete the concept check.",
      tryPrompt: "Find a low-NFE straight-path latent graph configuration that brings both **Marginal** and **Global Joint** $W_2$ into the coherent green regime, click the mesh to verify sample coherence, then answer the check.",
      presetPatch: { reynolds: 95, dgnModel: "ddpm_dgn", nfe: 2, betaKl: 0.1 },
      canvasStage: "paths",
      hudIndices: [1, 2, 3],
      visibleControls: ["dgnModel", "nfe", "aspectRatio"],
      goal: {
        prompt: "Generate spatially coherent bimodal wakes in the green Global Joint $W_2$ regime using straight-path latent transport with an adequate low-NFE solver budget.",
        hint: "Why does a curved variance-preserving SDE accumulate large truncation error at coarse step sizes, and which straight-trajectory ODE generator reaches green Global Joint $W_2$ once given a few multi-step evaluations?",
        check: (sim, p) => {
          ensureSim112(sim, p);
          return String(p.dgnModel) === "flow_ldgn" && Number(p.nfe) >= 4 && sim.res.jointW2 < 0.35;
        },
        progressText: (sim, p) => {
          ensureSim112(sim, p);
          return `NFE=${Math.round(Number(p.nfe))}, Joint W₂=${sim.res.jointW2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just saw how straight optimal-transport trajectories unlock fast, coherent graph generation. Message passing inside the `VGAE` latent space couples every mesh vertex so each sample locks onto one consistent $+\\omega$ or $-\\omega$ shedding phase, while Flow Matching's straight interpolation $z_t = (1-t)z_0 + t z_1$ keeps second-derivative curvature $d^2 z_t / dt^2 \\approx 0$ so `4` to `8` deterministic ODE steps match curved DDPM schedules that need far more NFEs; the tradeoff is still needing a well-calibrated `VGAE` encoder/decoder whose compression error sets a floor on reconstruction fidelity.",
      takeaway: "Flow-Matching Latent Diffusion Graph Nets generate spatially coherent unstructured wake distributions in just a few solver steps.",
      formalization: {
        label: "Latent Flow Matching on Graphs",
        formula: "\\frac{dz_t}{dt} = v_\\theta(z_t, t \\mid \\mathcal{G}_c), \\quad z_0 \\sim \\mathcal{N}(0, I)",
        note: "Conditioning graph $\\mathcal{G}_c$ encodes ellipse geometry, pitch angle, and $Re$; straight trajectories cut sampling NFE relative to curved DDPM schedules.",
        citations: ["lino2025dgn", "lipman2023", "ho2020"]
      },
      microCheck: {
        question: "A benchmark table shows that a Node-Independent GMM Graph Net achieves an impressively low Marginal Node $W_2$, yet visual inspection of sampled wakes shows random red-and-blue checkerboard static. Why did Marginal $W_2$ miss this failure?",
        options: [
          "Because Wasserstein-2 distances cannot be evaluated on irregular triangular finite-element meshes",
          "Because Marginal $W_2$ inspects each node's 1D histogram in isolation and ignores cross-node spatial correlation, so uncorrelated per-node flips pass unnoticed",
          "Because crossing $Re_c = 47$ stops vortex shedding and turns every wake strictly unimodal",
          "Because Gaussian mixture components always collapse to a zero-amplitude gray average"
        ],
        correctIndex: 1,
        hint: "If you flip a fair coin independently at every vertex, does each single vertex still come up heads 50% of the time even when adjacent vertices disagree?",
        explanation:
          "Each individual mesh node visits $+\\omega$ and $-\\omega$ in the right 50/50 proportion, satisfying per-node marginal $W_2$. Because neighboring nodes sample independently without spatial coupling, coherent eddies shatter into checkerboards that only Global Joint $W_2$ catches."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab112-q1",
      title: "Body-Fitted Unstructured Meshes vs. Uniform Pixel Grids",
      question: "To resolve a thin boundary layer `1 mm` thick around a `1 m` tilted wing in 3D, a uniform Cartesian grid would need $10^9$ voxels across the bounding box. How do body-fitted unstructured meshes paired with edge-relative GNNs avoid that blowup?",
      options: [
        "They remove the Hopf bifurcation threshold so the wake remains steady and coarse everywhere",
        "They concentrate small triangles along the curved skin while coarsening smoothly downstream, and edge-relative messages $\\phi_e(\\mathbf{h}_i, \\mathbf{h}_j, \\mathbf{x}_j - \\mathbf{x}_i)$ operate natively on irregular connectivity",
        "They force every generative sampler to converge in `1` NFE step regardless of Reynolds number",
        "They discard wall boundary conditions and evaluate fluid vorticity only in the far wake"
      ],
      correctIndex: 1,
      hint: "How does cell density near the curved ellipse boundary compare to the far wake on an unstructured mesh, and how do GNN edge features handle variable edge lengths?",
      explanation:
        "Unstructured body-fitted meshes conform to curved surfaces and focus resolution strictly inside thin shear layers while stretching cells in the far field; feeding relative edge offsets $\\mathbf{x}_j - \\mathbf{x}_i$ into GNN edge updates preserves translation invariance across irregular cell sizes."
    },
    {
      id: "lab112-q2",
      title: "Hopf Bifurcation Scaling and Conditional-Mean Collapse",
      question: "Behind an ellipse with critical threshold $Re_c = 47$, vortex shedding amplitude scales as $A_{\\text{shed}} \\propto \\sqrt{\\max(0, Re - Re_c)}$. Comparing $Re = 30$, $Re = 51$, and $Re = 63$, how do the physical shedding amplitude and a deterministic MSE GNN's prediction behave?",
      options: [
        "Shedding amplitude stays zero at all three Reynolds numbers, so MSE stays exact everywhere",
        "Shedding amplitude quadruples from $Re = 51$ to $Re = 63$, and MSE tracks the $+\\omega$ branch accurately",
        "Flow is steady at $Re = 30$ (MSE succeeds), whereas shedding amplitude doubles from $Re = 51$ ($\\sqrt{4} = 2$) to $Re = 63$ ($\\sqrt{16} = 4$) while MSE collapses both supercritical wakes toward zero gray",
        "Air becomes supersonic past $Re = 47$, causing finite-element mesh edges to disconnect"
      ],
      correctIndex: 2,
      hint: "What does $\\sqrt{\\max(0, Re - 47)}$ give at $Re = 30$, $51$, and $63$, and what is the MSE-optimal average of equally likely $+\\omega$ and $-\\omega$ snapshots?",
      explanation:
        "Below $Re_c = 47$, the wake is unique and steady ($A_{\\text{shed}} = 0$), so MSE works cleanly. Above $Re_c$, $\\sqrt{63-47} / \\sqrt{51-47} = 4/2 = 2\\times$ stronger shedding appears on symmetric $\\pm\\omega$ branches, whose conditional mean $\\mathbb{E}[\\omega] = 0$ causes MSE regression to collapse to gray."
    },
    {
      id: "lab112-q3",
      title: "Combinatorial Explosion of Factorized Per-Node Sampling",
      question: "On a `72`-node wake mesh above $Re_c = 47$, a Node-Independent GMM fits $+\\omega$ and $-\\omega$ accurately at each node with zero cross-edge covariance. How many distinct sign patterns can it sample, and which metric immediately catches the resulting defect?",
      options: [
        "It samples across $2^{72}$ uncorrelated salt-and-pepper checkerboards instead of `2` coherent wake branches, which Global Joint $W_2$ exposes immediately while Marginal Node $W_2$ stays tiny",
        "It samples only `2` globally coherent branches, so both Marginal and Global Joint $W_2$ stay near zero",
        "It samples only the zero-vorticity gray mean, making Marginal Node $W_2$ spike while Global Joint $W_2$ vanishes",
        "It samples `72` exact physical modes whose error appears only inside the solid ellipse body"
      ],
      correctIndex: 0,
      hint: "If each of `72` nodes independently picks either $+\\omega$ or $-\\omega$, how many binary combinations exist, and which $W_2$ metric checks cross-node coherence?",
      explanation:
        "Factorizing $q(\\omega_1, \\dots, \\omega_{72}) = \\prod_i q_i(\\omega_i)$ produces $2^{72}$ mostly incoherent checkerboard combinations. Every single node still hits $+\\omega$ and $-\\omega$ `50%` of the time (fooling Marginal $W_2$), whereas Global Joint $W_2$ detects the broken spatial covariance immediately."
    },
    {
      id: "lab112-q4",
      title: "Why Straight OT Flow Matching Beats Curved DDPM at Low NFE",
      question: "Inside the same `VGAE` latent space, a practitioner is restricted to `NFE = 4` solver steps. Why does Optimal-Transport Flow Matching achieve much lower Global Joint $W_2$ than variance-preserving DDPM at `4` NFEs?",
      options: [
        "Flow Matching skips the VGAE decoder entirely and averages raw node coordinates",
        "DDPM is mathematically incapable of modeling bimodal distributions at any NFE count",
        "Flow Matching freezes all graph message-passing weights during inference",
        "Linear OT interpolation $z_t = (1-t)z_0 + t z_1$ has near-zero trajectory curvature ($d^2 z_t/dt^2 \\approx 0$), minimizing coarse ODE truncation error compared to curved noisy DDPM reverse SDEs"
      ],
      correctIndex: 3,
      hint: "For a numerical ODE step size $\\Delta t = 1/\\text{NFE} = 0.25$, how does local truncation error depend on trajectory curvature $d^2 z_t / dt^2$?",
      explanation:
        "Euler and midpoint integration errors scale with trajectory curvature ($O(\\Delta t^2 \\|\\ddot{z}_t\\|)$). Straight optimal-transport paths minimize curvature so `4` to `8` NFEs integrate accurately, whereas curved variance-preserving diffusion schedules suffer large discretization error at coarse step sizes."
    },
    {
      id: "lab112-q5",
      title: "Two-Stage LDGN vs. Standalone Beta-VGAE Sampling",
      question: "Why does `LDGN` train a `VGAE` with a *small* $\\beta_{\\text{KL}}$ and then train a second-stage Flow Matching or Diffusion prior in latent space, instead of simply sampling $z \\sim \\mathcal{N}(0, I)$ from a standalone `VGAE`?",
      options: [
        "A small $\\beta_{\\text{KL}}$ prevents posterior collapse so reconstructions stay sharp, while the second-stage latent prior bridges non-Gaussian holes in the aggregated posterior $q(z)$ at `1000x` lower cost than full-mesh CFD",
        "A small $\\beta_{\\text{KL}}$ forces every wake to become symmetric and unimodal, removing the need for Flow Matching",
        "Sampling directly from $\\mathcal{N}(0, I)$ with huge $\\beta_{\\text{KL}}$ eliminates posterior collapse completely",
        "The second-stage latent prior converts unstructured triangular meshes into Cartesian pixel grids"
      ],
      correctIndex: 0,
      hint: "What goes wrong in a standalone `VGAE` both when $\\beta_{\\text{KL}}$ is too large (posterior collapse) and when $\\beta_{\\text{KL}}$ is very small (prior-hole mismatch between $q(z)$ and $\\mathcal{N}(0, I)$)?",
      explanation:
        "Standalone `VGAE` faces a rate-distortion bind: large $\\beta_{\\text{KL}}$ triggers posterior collapse to gray, whereas tiny $\\beta_{\\text{KL}}$ leaves empty holes where $q(z) \\neq \\mathcal{N}(0, I)$. Two-stage `LDGN` keeps $\\beta_{\\text{KL}}$ small for sharp decoding and learns an expressive conditional flow/diffusion prior directly over the encoded latents."
    }
  ],
  diveDeeper: [
    {
      id: "dd-112-intro-1",
      slideIds: ["intro-0-overview", "intro-1-ellipse-mesh"],
      title: "Unstructured Body-Fitted Meshes and Edge-Relative GNNs",
      category: "architecture",
      formula:
        "\\mathbf{m}_{ij} = \\phi_e\\bigl(\\mathbf{h}_i, \\mathbf{h}_j, \\mathbf{x}_j - \\mathbf{x}_i, \\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2\\bigr), \\quad \\mathbf{h}_i' = \\phi_v\\!\\left(\\mathbf{h}_i, \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{m}_{ij}\\right)",
      markdown:
        "Body-fitted unstructured triangular or tetrahedral meshes allocate dense anisotropic cells inside thin aerodynamic boundary layers while coarsening aggressively in the far field, cutting node counts by orders of magnitude over uniform grids. Message-passing GNNs such as MeshGraphNets [@pfaff2021] and Diffusion Graph Nets [@lino2025dgn] omit absolute coordinates from $\\phi_e$ and pass only relative displacements $\\mathbf{x}_j - \\mathbf{x}_i$ and lengths $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2$, guaranteeing exact translation equivariance and permutation invariance across arbitrary curved wing topologies.",
      citations: ["pfaff2021", "lino2025dgn"]
    },
    {
      id: "dd-112-intro-2",
      slideId: "intro-2-hopf-bifurcation",
      title: "Supercritical Hopf Bifurcation and the Conditional-Mean Collapse",
      category: "theory",
      formula:
        "\\dot{z} = (\\mu + i\\omega_0)z - |z|^2 z, \\quad \\mu \\propto Re - Re_c, \\qquad \\arg\\min_{\\hat{u}} \\mathbb{E}[\\|\\hat{u} - u\\|_2^2] = \\mathbb{E}[u \\mid Re] = 0",
      markdown:
        "As Reynolds number crosses $Re_c \\approx 47$ behind a 2D cylinder or ellipse, a complex-conjugate eigenvalue pair of the linearized Navier-Stokes operator crosses the imaginary axis (**supercritical Hopf bifurcation**). Its normal form $\\dot{z} = (\\mu + i\\omega_0)z - |z|^2 z$ admits a stable limit cycle (von Karman street) of radius $|z| = \\sqrt{\\mu} \\propto \\sqrt{Re - Re_c}$. Because static conditioning $(Re, \\alpha, \\text{AR})$ leaves the limit-cycle phase unobservable, the conditional distribution splits symmetrically across $\\pm\\omega$, and $L_2$ regression minimizes risk by predicting the unphysical zero mean [@lino2025dgn; @thuerey2021pbdl].",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    },
    {
      id: "dd-112-intro-3",
      slideId: "intro-3-w2-trap",
      title: "Why Factorized Per-Node Likelihoods Fail on Coupled PDE Fields",
      category: "theory",
      formula:
        "q_{\\text{indep}}(\\omega_1, \\dots, \\omega_N) = \\prod_{i=1}^{N} \\sum_{k=1}^{K} \\pi_{ik}\\,\\mathcal{N}(\\omega_i \\mid \\mu_{ik}, \\sigma_{ik}^2), \\qquad \\text{Cov}_q(\\omega_i, \\omega_j) = 0",
      markdown:
        "A node-independent Gaussian Mixture Graph Net maximizes marginal per-node likelihood accurately, placing equal mass on $+\\omega$ and $-\\omega$ at every vertex $i$. However, factorizing the joint density as a product over $N$ nodes enforces $\\text{Cov}_q(\\omega_i, \\omega_j) = 0$ for all $i \\neq j$, discarding all off-diagonal entries of the spatial covariance matrix. Drawing from $q_{\\text{indep}}$ samples uniformly across $2^N$ high-energy checkerboard states with massive unphysical discrete gradients $\\|\\nabla_h \\omega\\|_2$ rather than the `2` smooth PDE solutions [@lino2025dgn].",
      citations: ["lino2025dgn"]
    },
    {
      id: "dd-112-intro-4",
      slideId: "intro-4-joint-w2",
      title: "Empirical Wasserstein-2 Diagnostics: Marginal vs. Global Joint",
      category: "systems",
      formula:
        "W_2^2(\\mu, \\nu) = \\inf_{\\gamma \\in \\Pi(\\mu, \\nu)} \\int \\|x - y\\|_2^2\\, d\\gamma(x, y)",
      markdown:
        "In the Diffusion Graph Nets evaluation protocol [@lino2025dgn; @thuerey2021pbdl], distributional accuracy is audited with **Wasserstein-2** ($W_2$) at two levels: node-wise **Marginal** $W_2$ (averaging 1D per-vertex quantile distances) and **Global Joint** $W_2$ (evaluating full multi-node wake vectors via optimal-transport matching or projections onto global POD/coherent wake modes). Subtlety: in high dimension $N$, exact empirical $W_2$ suffers statistical sample complexity $O(M^{-1/N})$, so projecting onto leading global POD modes or sliced random projections keeps Global Joint $W_2$ sharp and statistically reliable.",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    },
    {
      id: "dd-112-intro-5",
      slideId: "intro-5-vgae-kl",
      title: "Graph Coarsening, Beta-VGAE Bottlenecks, and Posterior Collapse",
      category: "architecture",
      formula:
        "\\mathcal{L}_{\\beta\\text{-VGAE}} = \\mathbb{E}_{q_\\phi(z\\mid Z)}[\\|Z - D_\\psi(z)\\|_2^2] + \\beta_{\\text{KL}}\\, D_{\\text{KL}}\\bigl(q_\\phi(z\\mid Z) \\parallel \\mathcal{N}(0, I)\\bigr)",
      markdown:
        "To scale generative graph models to `100k+`-node 3D wing meshes, `LDGN` [@lino2025dgn] applies multi-scale graph pooling (coarsening fine meshes onto a compact coarse latent graph) inside a variational autoencoder (`VGAE`). As in standard $\\beta$-VAEs [@kingma2014vae], excessive $\\beta_{\\text{KL}}$ drives $q_\\phi(z \\mid Z) \\to \\mathcal{N}(0, I)$ (**posterior collapse**), zeroing out mutual information $I(Z; z)$ so the decoder ignores latent codes and predicts bland averages. Keeping $\\beta_{\\text{KL}}$ small preserves sharp vortex cores for the second-stage latent diffusion or flow-matching prior.",
      citations: ["lino2025dgn", "kingma2014vae"]
    },
    {
      id: "dd-112-intro-6",
      slideId: "intro-6-ldgn-fm",
      title: "3D Turbulent Wing Benchmarks: LDGN Speedup Over DNS/LES",
      category: "systems",
      formula:
        "t_{\\text{LDGN}} \\approx 2.43\\text{ GPU min} \\;\\ll\\; t_{\\text{CFD}} \\approx 2{,}989\\text{ CPU min} \\quad (3{,}000\\text{ 3D samples})",
      markdown:
        "Lino, Pfaff, and Thuerey [@lino2025dgn] benchmarked `DGN` and `LDGN` against `8` probabilistic baselines (including GMM, Bayesian Graph Nets, and standalone VGAE) on 2D ellipse wakes and 3D turbulent wing flows. Moving iterative denoising or flow matching into the coarsened `VGAE` latent graph reduced the wall-clock cost of generating `3,000` equilibrium 3D wake realizations from `2,989 CPU minutes` in the reference CFD solver down to `2.43 GPU minutes` (`> 1,200x` wall-clock speedup) while matching both marginal and global joint Wasserstein-2 accuracy [@thuerey2021pbdl].",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    },
    {
      id: "dd-112-step-1",
      slideId: "step-1-bifurcation",
      title: "Why Steady Boundary Conditions Admit Multimodal Wake Posteriors",
      category: "theory",
      formula:
        "p(\\omega \\mid Re, \\alpha, \\text{AR}) \\approx \\tfrac{1}{2}\\delta(\\omega - \\omega^+) + \\tfrac{1}{2}\\delta(\\omega - \\omega^-)",
      markdown:
        "Even when incoming freestream speed ($Re$), ellipse aspect ratio (`AR`), and pitch angle $\\alpha$ are fixed exactly, predicting an instantaneous wake snapshot from static geometry parameters is an **ill-posed phase-unconditioned problem** above $Re_c \\approx 47$. The trajectory sweeps continuously around a limit cycle (at Strouhal frequency $St = f D / U_\\infty \\approx 0.2$), making the invariant equilibrium distribution genuinely multimodal and ensuring any single-valued $L_2$ regressor outputs an unphysical state off the attractor [@lino2025dgn; @thuerey2021pbdl].",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    },
    {
      id: "dd-112-bridge-2",
      slideId: "bridge-112-w2",
      title: "Computing 1D Empirical Wasserstein-2 via Sorted Quantiles",
      category: "theory",
      formula:
        "W_2(\\hat{\\mu}_N, \\hat{\\nu}_N) = \\left(\\frac{1}{N}\\sum_{i=1}^{N} \\bigl(a_{(i)} - b_{(i)}\\bigr)^2\\right)^{1/2}",
      markdown:
        "In one dimension, Brenier's theorem guarantees that the quadratic optimal-transport map is monotone, so computing $W_2$ between two equal-sized empirical ensembles $\\{a_i\\}$ and $\\{b_i\\}$ reduces exactly to sorting both arrays into order statistics $a_{(1)} \\le \\dots \\le a_{(N)}$ and $b_{(1)} \\le \\dots \\le b_{(N)}$ in $O(N \\log N)$ time. Projecting full $d$-node wakes onto global coherent spatial modes (or averaging over random unit directions via sliced Wasserstein) lifts this exact 1D quantile formula into a fast **Global Joint** $W_2$ test [@lino2025dgn].",
      citations: ["lino2025dgn"]
    },
    {
      id: "dd-112-step-2",
      slideId: "step-2-w2-trap",
      title: "Spatial Covariance Coupling in Generative Graph Backbones",
      category: "architecture",
      formula:
        "\\text{Cov}_{\\text{true}}(\\omega_i, \\omega_j) \\neq 0 \\quad \\text{for } (i, j) \\in \\mathcal{E}",
      markdown:
        "Physical vorticity fields satisfy smooth PDE continuity across every mesh edge $(i, j)$, inducing strong long-range positive and negative spatial correlations throughout the wake. Unlike factorized per-node GMMs, iterative graph denoising and latent flow matching execute multiple rounds of edge message passing [@pfaff2021] at *every* integration step $t$: early high-noise steps break global symmetry across the entire domain, and later low-noise steps sharpen local vortex cores consistently along one physical shedding branch [@lino2025dgn].",
      citations: ["lino2025dgn", "pfaff2021"]
    },
    {
      id: "dd-112-bridge-3",
      slideId: "bridge-112-vgae",
      title: "Why Two-Stage Latent Generation Beats Standalone VGAE Sampling",
      category: "architecture",
      formula:
        "z \\sim p_\\theta^{\\text{FM}}(z \\mid \\mathcal{G}_c) \\;\\longrightarrow\\; \\hat{Z} = D_\\psi(z), \\qquad q_\\phi(z) = \\int q_\\phi(z\\mid Z)p(Z)\\,dZ \\neq \\mathcal{N}(0, I)",
      markdown:
        "A standalone `VGAE` faces the classic *prior-hole dilemma* [@kingma2014vae]: low $\\beta_{\\text{KL}}$ yields crisp reconstructions yet leaves the aggregated posterior $q_\\phi(z)$ multimodal and non-Gaussian, so naive sampling $z \\sim \\mathcal{N}(0, I)$ lands in empty latent holes that decode into distorted wakes; high $\\beta_{\\text{KL}}$ closes the holes at the cost of posterior collapse. Two-stage `LDGN` [@lino2025dgn] decouples compression from generation by training the `VGAE` with small $\\beta_{\\text{KL}}$ and fitting a conditional diffusion or flow-matching prior directly to $q_\\phi(z \\mid \\mathcal{G}_c)$.",
      citations: ["lino2025dgn", "kingma2014vae"]
    },
    {
      id: "dd-112-step-3",
      slideId: "step-3-vgae-kl",
      title: "Information-Theoretic View of the Rate-Distortion Curve in Beta-VGAE",
      category: "theory",
      formula:
        "R = \\mathbb{E}_Z\\bigl[D_{\\text{KL}}(q(z\\mid Z) \\parallel p(z))\\bigr] \\ge I(Z; z), \\qquad D = \\mathbb{E}_{Z,q}\\bigl[\\|Z - \\hat{Z}\\|_2^2\\bigr]",
      markdown:
        "Through rate-distortion theory, the expected KL term upper-bounds mutual information $I(Z; z)$ (bits stored in latent code $z$, rate $R$) while expected squared reconstruction error measures distortion $D$, and $\\beta_{\\text{KL}} = -\\partial D / \\partial R$ sets the operating slope along the rate-distortion frontier [@kingma2014vae]. When $\\beta_{\\text{KL}}$ exceeds the maximum marginal distortion reduction per nat, the optimal rate collapses to $R = 0$ (posterior collapse), erasing bimodal wake peaks; small $\\beta_{\\text{KL}}$ allocates sufficient latent capacity to encode crisp vortex structures cleanly [@lino2025dgn].",
      citations: ["kingma2014vae", "lino2025dgn"]
    },
    {
      id: "dd-112-bridge-4",
      slideId: "bridge-112-paths",
      title: "Conditional Optimal-Transport Flow Matching vs. Variance-Preserving DDPM",
      category: "theory",
      formula:
        "z_t = (1 - t) z_0 + t z_1, \\qquad \\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{t, z_0, z_1}\\!\\left[\\left\\|v_\\theta(z_t, t \\mid \\mathcal{G}_c) - (z_1 - z_0)\\right\\|_2^2\\right]",
      markdown:
        "Variance-preserving `DDPM` [@ho2020] perturbs data via $z_t = \\sqrt{\\bar{\\alpha}_t} z_1 + \\sqrt{1 - \\bar{\\alpha}_t}\\epsilon$, inducing curved probability-flow trajectories whose score changes rapidly near $t \\to 0$ and demands dozens of small steps to curb integration error. Conditional Flow Matching [@lipman2023] instead regresses a velocity field $v_\\theta$ onto constant displacement $z_1 - z_0$ along straight conditional paths $z_t = (1 - t)z_0 + t z_1$, minimizing path curvature and dramatically reducing sampling NFEs.",
      citations: ["lipman2023", "ho2020"]
    },
    {
      id: "dd-112-step-4",
      slideId: "step-4-flow-ldgn",
      title: "Low-NFE ODE Integration Accuracy on Conditioned Graph Latents",
      category: "systems",
      formula:
        "z_{t + \\Delta t} = z_t + \\Delta t\\, v_\\theta(z_t, t \\mid \\mathcal{G}_c) + \\mathcal{O}\\!\\left(\\Delta t^2 \\|\\ddot{z}_t\\|\\right), \\qquad \\Delta t = \\frac{1}{\\text{NFE}}",
      markdown:
        "Local truncation error of an explicit Euler ODE step scales as $\\frac{1}{2}\\Delta t^2 \\|d^2 z_t / dt^2\\|$: because optimal-transport flow paths keep acceleration $\\|\\ddot{z}_t\\| \\approx 0$, `Flow LDGN` reaches low Global Joint $W_2$ in just `4` to `8` NFEs [@lipman2023; @lino2025dgn], whereas curved `DDPM` schedules [@ho2020] suffer severe bias at $\\Delta t = 0.25$. Passing the conditioning graph $\\mathcal{G}_c$ (ellipse aspect ratio, pitch angle, and $Re$) at every step enables zero-shot generalization to unseen geometries without retraining.",
      citations: ["lino2025dgn", "lipman2023", "ho2020"]
    }
  ],
  initSim(params): Lab112Sim {
    const sim: Lab112Sim = {
      angleDeg: clamp(Number(params.angleDeg ?? 14), -35, 35),
      sampleIdx: 0,
      res: evaluateDgnEllipse({ reynolds: 92, aspectRatio: 2.0, angleDeg: 14, model: "node_indep_gmm", betaKl: 0.4, nfe: 4 }),
      lastKey: "",
      showRight: true
    };
    ensureSim112(sim, params);
    return sim;
  },
  getHud(sim, params): HudMetric[] {
    ensureSim112(sim, params);
    return [
      { label: "Re", value: `${Math.round(Number(params.reynolds ?? 92))}`, tone: sim.res.isOscillating ? "purple" : "blue" },
      { label: "Marginal W₂", value: sim.res.marginalW2.toFixed(3), tone: sim.res.marginalW2 < 0.25 ? "green" : "amber" },
      { label: "Joint W₂", value: sim.res.jointW2.toFixed(3), tone: sim.res.jointW2 < 0.35 ? "green" : "red" },
      { label: "Sample", value: `#${sim.res.activeSampleIdx + 1}/16`, tone: "ink" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = String(state.canvasStage ?? "paths");
    const showRight = stage !== "mesh";
    state.sim.showRight = showRight;
    const pad = safe.w < 460 ? 8 : 14;
    const p = computeResponsiveTwoPanels(safe, true, showRight, { pad, gap: 10, leftFrac: 0.56 });
    const isCompactH = p.left.h < 148;
    const isNarrowW = p.left.w < 460;
    const framePad = isCompactH ? 8 : isNarrowW ? 10 : 12;
    const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
    const inner = {
      x: p.left.x + framePad + 8,
      y: p.left.y + headerH + 4,
      w: Math.max(100, p.left.w - framePad * 2 - 16),
      h: Math.max(90, p.left.h - headerH - framePad - 14)
    };
    const rad = -state.sim.res.mesh.angleRad;
    const cx = inner.x + 0.34 * inner.w;
    const cy = inner.y + 0.5 * inner.h;
    const len = Math.max(32, state.sim.res.mesh.a * inner.w * 1.15);
    return [{ id: "ellipse-pitch", x: cx + Math.cos(rad) * len, y: cy + Math.sin(rad) * len, radius: 10, label: `${state.sim.angleDeg.toFixed(0)}°` }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab112Sim) {
    if (handleId === "ellipse-pitch") {
      const pad = ctx.safe.w < 460 ? 8 : 14;
      const p = computeResponsiveTwoPanels(ctx.safe, true, sim.showRight, { pad, gap: 10, leftFrac: 0.56 });
      const isCompactH = p.left.h < 148;
      const isNarrowW = p.left.w < 460;
      const framePad = isCompactH ? 8 : isNarrowW ? 10 : 12;
      const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
      const inner = {
        x: p.left.x + framePad + 8,
        y: p.left.y + headerH + 4,
        w: Math.max(100, p.left.w - framePad * 2 - 16),
        h: Math.max(90, p.left.h - headerH - framePad - 14)
      };
      const cx = inner.x + 0.34 * inner.w;
      const cy = inner.y + 0.5 * inner.h;
      const deg = (-Math.atan2(ctx.y - cy, ctx.x - cx) * 180) / Math.PI;
      sim.angleDeg = clamp(Math.round(deg), -35, 35);
      sim.lastKey = "";
    }
  },
  onClick(_ctx, sim) {
    sim.sampleIdx = (sim.sampleIdx + 1) % 16;
    sim.lastKey = "";
    return true;
  },
  draw(ctx, safe, state: LabRenderState<Lab112Sim>) {
    ensureSim112(state.sim, state.params);
    const stage = String(state.canvasStage ?? "paths");
    const showRight = stage !== "mesh";
    state.sim.showRight = showRight;
    const showPaths = stage !== "w2";
    const pad = safe.w < 460 ? 8 : 14;
    const p = computeResponsiveTwoPanels(safe, true, showRight, { pad, gap: 10, leftFrac: 0.56 });
    drawMeshPanel(ctx, toSafeRect(p.left, safe), state.sim, String(state.params.dgnModel ?? "node_indep_gmm"));
    if (showRight) {
      drawW2AndPathPanel(ctx, toSafeRect(p.right, safe), state.sim.res, showPaths);
    }
    for (const h of this.getHandles?.(safe, state) ?? []) {
      drawDragHandle(ctx, h, {
        active: state.activeHandle === h.id,
        hovered: state.hoveredHandle === h.id,
        accent: isHandleFocused(state, h.id) ? PALETTE.orange : PALETTE.blue,
        bounds: p.left
      });
    }
    if (p.left.h >= 200) {
      drawBadge(
        ctx,
        "Click canvas for next sample · Drag pitch tip",
        p.left.x + p.left.w * 0.5,
        p.left.y + 44,
        PALETTE.blue,
        { bounds: p.left }
      );
    }
  },
  Inspector: Lab112Inspector
};
