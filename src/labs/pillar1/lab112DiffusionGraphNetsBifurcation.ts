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
      id: "intro-1-ellipse-mesh",
      kicker: "Unstructured Geometries",
      title: "Generating Wakes on Curved Bodies Without Pixel Grids",
      body: "Hold a flat paddle sideways in a fast stream and watch the water behind it: above a critical speed, alternating left-and-right whirlpools peel off unpredictably. Predicting every realistic wake pattern around a tilted wing or ellipse is hard for two reasons: curved metal boundaries do not align with square pixels, and the wake itself can take multiple valid swirling states.\n\nOn screen right now is a **body-fitted unstructured triangular mesh** (`72` nodes and roughly `200` edges) wrapped tightly around a solid gray ellipse. Notice how small triangles hug the curved boundary where shear is sharpest and stretch larger downstream into the wake (you can drag the pitch tip to tilt the body, or click the canvas to cycle through `16` sampled wakes). **Graph Neural Networks (GNNs)** exchange messages directly along these mesh edges so geometry curvature and airflow stay tightly coupled. Next, we cross the speed threshold where one calm wake splits into two opposing swirl branches.",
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
      body: "Slide 1 showed a calm, steady wake at low flow speed (`Re = 30`). The **Reynolds number** ($Re$) is a dimensionless ratio comparing fluid inertia (momentum) against viscous stickiness. Below the critical threshold $Re_c \\approx 47$, viscosity keeps eddies behind the ellipse symmetric and steady.\n\nOnce $Re$ rises past `47`, real fluid physics crosses a **supercritical Hopf bifurcation**: the symmetric wake loses stability and begins oscillating periodically, shedding alternating swirls of positive and negative **vorticity** ($+\\omega$ and $-\\omega$, measuring local fluid spin). If you pick a random snapshot in time, there is an equal chance of seeing either mirror-image branch ($+\\omega$ or $-\\omega$). Look at the washed-out gray wake on screen: a deterministic **MSE GNN** tries to guess one safe answer and averages $+\\omega$ and $-\\omega$ straight to zero, an unphysical **mean-averaging neural artifact**. Next, we see why a naive probabilistic fix falls into a subtle metric trap.",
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
      body: "Slide 2 showed why predicting one average wake erases bimodal vortex shedding. A tempting probabilistic fix is an **Independent Gaussian Mixture Model (Indep GMM)** that fits two bell curves (one at $+\\omega$, one at $-\\omega$) separately at *every single mesh node*. To score how closely generated wakes match the true distribution, we use **Wasserstein-2** ($W_2$), often called *Earth Mover's Distance*, which measures the minimum squared work needed to move one probability distribution onto another (`0` means identical).\n\nLook at the blue **Marginal Node** $W_2$ bar on the right: it stays impressively tiny! Yet look at the mesh on the left: because every node flips its own independent coin between red ($+\\omega$) and blue ($-\\omega$), adjacent triangles disagree wildly and shatter the wake into an unphysical **salt-and-pepper checkerboard artifact**. Next, we see the global metric that catches this disguise immediately.",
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
      body: "Slide 3 revealed a dangerous evaluation illusion: a checkerboard wake can score near-zero error when you grade each mesh node one at a time. That happens because **Marginal Node** $W_2$ only asks whether node $i$ visits $+\\omega$ half the time and $-\\omega$ half the time, completely ignoring whether neighboring node $j$ picked the *same* shedding phase.\n\n**Global Joint** $W_2$ evaluates entire wake fields simultaneously across coherent spatial modes, asking whether every node across the wake commits consistently to one physical branch at once. Look at the red bar on the right: the instant independent per-node sampling breaks cross-edge spatial correlation, **Global Joint** $W_2$ spikes sharply red. Before trusting any generative physics surrogate, always pair marginal histograms with a global joint check. Next, we ask how to generate coherent whole-field graphs fast enough for `100,000`-node 3D wings.",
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
      body: "Slides 3 and 4 showed we need a generative model that couples all mesh nodes together coherently. Running dozens of iterative denoising passes directly on a `100,000`-node 3D aircraft mesh is slow and memory-heavy. **Latent Diffusion Graph Nets (LDGN)** solve this scaling challenge in two stages, starting with a **Variational Graph Autoencoder (VGAE)** that encodes the full mesh field $Z$ into a compact latent code $z$ and decodes it back.\n\nTraining a `VGAE` balances reconstruction accuracy against a **Kullback-Leibler (KL) penalty** weighted by $\\beta_{\\text{KL}}$ that nudges encoded latents $q(z \\mid Z)$ toward a smooth standard normal prior $\\mathcal{N}(0, I)$. Look at the faded mesh on screen: when $\\beta_{\\text{KL}}$ is set too high, the prior overwhelms the encoder and causes **posterior collapse**, crushing sharp $+\\omega$ and $-\\omega$ shedding modes back toward bland gray. Lowering $\\beta_{\\text{KL}}$ restores crisp contrast. Next, we compare two ways to generate latent codes inside this compressed graph space.",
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
      body: "Slide 5 compressed the unstructured mesh into a compact `VGAE` latent space. Now look at the bottom-right transport diagram showing how generative models transform random **noise** $z_0$ into a coherent **wake** $z_1$ conditioned on the ellipse geometry and $Re$. Classic **DDPM** (Denoising Diffusion Probabilistic Models) reverses a noisy **stochastic differential equation (SDE)** along the curved orange dashed path, which accumulates discretization error unless you spend many **Neural Function Evaluations (NFE)**.\n\n**Flow Matching** (solid green line) instead learns a direct **Optimal Transport (OT)** deterministic **ordinary differential equation (ODE)** velocity field pointing straight from $z_0$ to $z_1$. Because straight trajectories integrate accurately in just a few solver steps, **Flow LDGN** drives both Marginal and Global Joint $W_2$ low in a handful of NFEs, generating `3,000` 3D turbulent wing wakes in `2.43 GPU minutes` versus `2,989 CPU minutes` for classical CFD. Now you will run all four experiments yourself.",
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
      body: "Right now the flow sits in the calm laminar regime (`Re = 30`), safely below the critical vortex-shedding threshold $Re_c \\approx 47$. Because only one steady symmetric wake exists here, the deterministic **MSE** graph network reproduces the single flow pattern cleanly.\n\nNow push the airflow well past the supercritical Hopf bifurcation into strong unsteady vortex shedding while keeping **MSE** active. Watch what happens to the colored triangles behind the ellipse as the real wake splits into equal-probability $+\\omega$ and $-\\omega$ branches: instead of picking a real swirl, squared-error regression averages both opposite modes straight toward zero, stalling the prediction in washed-out gray.",
      tryPrompt: "Drive the Reynolds number well past the Hopf bifurcation into strong bimodal shedding with MSE active, and watch the predicted wake collapse to gray.",
      presetPatch: { reynolds: 30, dgnModel: "vanilla_mse_gnn", aspectRatio: 2.0, angleDeg: 14 },
      canvasStage: "mesh",
      hudIndices: [0, 3],
      visibleControls: ["reynolds", "dgnModel"],
      goal: {
        prompt: "Push the flow well beyond the critical Hopf bifurcation threshold into strong bimodal vortex shedding to observe MSE mean-averaging collapse.",
        hint: "Move the Reynolds Number slider well past Re = 47 into the upper half of its range while observing the wake colors under MSE.",
        check: (_sim, p) => Number(p.reynolds) >= 80,
        progressText: (_sim, p) => `Re = ${Math.round(Number(p.reynolds))}`
      },
      whyExplanation:
        "Above the critical Reynolds threshold $Re_c \\approx 47$, fluid inertia overcomes viscous damping and symmetry breaks into periodic vortex shedding whose snapshots populate two opposite-sign modes ($+\\omega$ and $-\\omega$). Minimizing mean-squared error mathematically outputs the conditional expectation $\\mathbb{E}[\\omega] = \\frac{1}{2}(+\\omega) + \\frac{1}{2}(-\\omega) = 0$, erasing the real wake entirely.",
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
          body: "Step 1 proved that deterministic MSE averages bimodal wakes to gray. Now look at the newly revealed right-hand **Wasserstein-2** ($W_2$) diagnostic panel, which scores Earth Mover's Distance (`0` = exact match) between generated and true wake distributions.\n\nA seemingly clever fix is **Indep GMM**, which fits a two-peaked Gaussian Mixture Model at each mesh node independently. Because every node flips its own coin between $+\\omega$ and $-\\omega$, individual node histograms look accurate (**Marginal Node** $W_2$ stays tiny), yet neighboring triangles disagree randomly and **Global Joint** $W_2$ jumps red. Next, you will trigger this trap directly.",
          callout: "Never trust per-node marginal accuracy alone; inspect Global Joint W₂ to confirm spatially coherent vortices.",
          presetPatch: { reynolds: 95, dgnModel: "node_indep_gmm", nfe: 4 },
          canvasStage: "w2",
          hudIndices: [1, 2, 3]
        }
      ],
      body: "On screen, the deterministic **MSE** model fails on both Marginal and Global Joint $W_2$ because it predicts gray everywhere. Now test the node-independent probabilistic alternative (**Indep GMM**), which equips every single mesh vertex with its own two-mode $+\\omega / -\\omega$ mixture distribution.\n\nSwitch **Graph Model** to the node-independent mixture model and click the mesh canvas several times to draw fresh realizations. Compare the tiny blue **Marginal Node** $W_2$ bar against the tall red **Global Joint** $W_2$ bar while watching neighboring triangles flip red and blue into an unphysical salt-and-pepper checkerboard.",
      tryPrompt: "Switch to the node-independent mixture model and click the mesh canvas several times to expose how tiny Marginal $W_2$ hides huge Global Joint $W_2$.",
      presetPatch: { reynolds: 95, dgnModel: "vanilla_mse_gnn", nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2, 3],
      visibleControls: ["dgnModel"],
      goal: {
        prompt: "Expose the marginal-versus-joint evaluation trap by activating the node-independent mixture model whose per-node histogram looks accurate while global coherence fails.",
        hint: "Select Indep GMM in Graph Model and compare the Marginal W₂ readout against the Joint W₂ readout.",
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
        "Grading nodes independently checks only 1D marginal distributions $p(\\omega_i)$, which ignores spatial covariance between adjacent vertices along mesh edges. Independent coin flips satisfy every single-node histogram while destroying vortex coherence, creating a dramatic split where marginal error looks tiny yet global joint $W_2$ remains severely high.",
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
          body: "Steps 1 and 2 showed why we need whole-graph generative coupling. Because running iterative denoising directly on huge 3D meshes is expensive, **Latent Diffusion Graph Nets (LDGN)** first compress the mesh into a small latent vector $z$ using a **Variational Graph Autoencoder (VGAE)**.\n\nIts objective adds a **KL regularization weight** $\\beta_{\\text{KL}}$ multiplying $D_{\\text{KL}}(q(z \\mid Z) \\parallel \\mathcal{N}(0, I))$ so latent codes stay smooth and easy to sample. When $\\beta_{\\text{KL}}$ is set too strong, however, the prior penalty dominates reconstruction (**posterior collapse**), ignoring wake features and flattening crisp $+\\omega / -\\omega$ vortices back into washed-out gray. Next, you will tune $\\beta_{\\text{KL}}$ to rescue sharp wakes.",
          callout: "Relaxing β_KL frees the VGAE encoder to preserve sharp +ω and -ω wake modes instead of collapsing to the prior mean.",
          presetPatch: { reynolds: 95, dgnModel: "vgae_latent", betaKl: 1.6, nfe: 4 },
          canvasStage: "w2",
          hudIndices: [1, 2, 3]
        }
      ],
      body: "Right now the **VGAE** is stuck in severe **posterior collapse**: its heavy KL penalty pulls every encoded wake $q(z \\mid Z)$ tightly onto the unit Gaussian prior $\\mathcal{N}(0, I)$, erasing vortex intensity and leaving both $W_2$ bars elevated.\n\nNotice the classic variational tradeoff: too much KL pressure blurs physical extremes, whereas too little leaves ragged holes in latent space that hurt pure prior sampling. Relax the **VGAE KL Weight** enough to break posterior collapse so crisp red and blue shedding wakes reappear across the unstructured mesh and watch the $W_2$ bars respond.",
      tryPrompt: "Relax the VGAE KL penalty smoothly toward the low-regularization regime until posterior collapse lifts and sharp bimodal vortex wakes return.",
      presetPatch: { reynolds: 95, dgnModel: "vgae_latent", betaKl: 1.6, nfe: 4 },
      canvasStage: "w2",
      hudIndices: [1, 2, 3],
      visibleControls: ["dgnModel", "betaKl"],
      goal: {
        prompt: "Escape VGAE posterior collapse by relaxing KL prior pressure enough to restore crisp opposite-sign vortex wakes.",
        hint: "Drag the VGAE KL Weight slider down close to the bottom of its range while keeping VGAE active and watch the wake contrast sharpen.",
        check: (_sim, p) => String(p.dgnModel) === "vgae_latent" && Number(p.betaKl) <= 0.15,
        progressText: (_sim, p) => `β_KL = ${Number(p.betaKl).toFixed(2)}`
      },
      whyExplanation:
        "When $\\beta_{\\text{KL}}$ is overly large, matching the zero-mean unit Gaussian prior pays off more than faithfully reconstructing extreme $+\\omega$ and $-\\omega$ vortex cores, causing the decoder to ignore latent variations. Dialing $\\beta_{\\text{KL}}$ down restores reconstruction fidelity so the latent space captures sharp aerodynamic structures cleanly for downstream latent diffusion or flow matching.",
      takeaway: "In variational graph autoencoders, KL weighting balances sample sharpness against smooth latent space coverage.",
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
          body: "Step 3 prepared a clean compressed latent graph space. Now inspect the newly opened bottom-right transport plot showing trajectories from initial **noise** $z_0$ to a finished **wake** $z_1$, conditioned on the geometry graph $\\mathcal{G}_c$ (ellipse shape, pitch angle, and $Re$).\n\nThe orange dashed curve shows **DDPM**, which follows a curved noisy reverse-SDE path and needs many **Denoising Steps (NFE)** to stay accurate. The solid green line shows **Flow Matching**, which follows a straight **Optimal Transport (OT)** ODE trajectory so coarse integration finishes cleanly in just a few steps. Next, you will switch to **Flow LDGN** and verify coherent joint wake generation.",
          callout: "Straight green Flow Matching paths eliminate curvature discretization error and unlock accurate low-NFE sampling.",
          presetPatch: { reynolds: 95, dgnModel: "ddpm_dgn", nfe: 2, betaKl: 0.1 },
          canvasStage: "paths",
          hudIndices: [1, 2, 3]
        }
      ],
      body: "On screen, **DDPM** is restricted to an ultra-coarse step budget along its curved dashed orange trajectory, leaving noticeable discretization error and elevated **Global Joint** $W_2$.\n\nSwitch **Graph Model** to the straight-path latent generator (**Flow LDGN**) and give the ODE solver a modest multi-step budget so it integrates smoothly from $z_0$ to $z_1$ without wasting compute. Click the mesh canvas to sample several wakes (or drag the ellipse pitch tip): every draw commits cleanly to one spatially coherent shedding branch while both **Marginal** and **Global Joint** $W_2$ turn green. Then complete the concept check.",
      tryPrompt: "Switch to the straight optimal-transport latent graph model with a modest multi-step solver budget so both Marginal and Global Joint $W_2$ drop into the coherent green regime.",
      presetPatch: { reynolds: 95, dgnModel: "ddpm_dgn", nfe: 2, betaKl: 0.1 },
      canvasStage: "paths",
      hudIndices: [1, 2, 3],
      visibleControls: ["dgnModel", "nfe", "aspectRatio"],
      goal: {
        prompt: "Generate spatially coherent bimodal wakes in the green Global Joint $W_2$ regime using straight optimal-transport Flow LDGN with enough solver steps.",
        hint: "Select Flow LDGN in Graph Model and raise Denoising Steps (NFE) slightly above the coarse starting value until Joint W₂ turns green.",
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
        "Message-passing denoising inside the compact VGAE latent space couples every node across the unstructured graph, forcing all triangles in a single sample to lock consistently onto one coherent $+\\omega$ or $-\\omega$ shedding phase. Because Optimal Transport Flow Matching straightens the velocity path from noise to data, a few deterministic ODE steps suffice where curved variance-preserving DDPM schedules suffer large discretization error.",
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
        hint: "Imagine flipping a fair coin independently at every vertex: does each single vertex still come up heads 50% of the time?",
        explanation:
          "Each individual mesh node visits $+\\omega$ and $-\\omega$ in the right 50/50 proportion, satisfying per-node marginal $W_2$. Because neighboring nodes sample independently without spatial coupling, coherent eddies shatter into checkerboards that only Global Joint $W_2$ catches."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab112-q1",
      title: "Why Unstructured Graph Meshes Fit Curved Aerodynamics",
      question: "When modeling wakes behind a tilted ellipse or 3D aircraft wing, what core advantage do body-fitted unstructured triangular meshes hold over uniform Cartesian pixel grids?",
      options: [
        "They eliminate the Reynolds bifurcation threshold so flow remains steady at all speeds",
        "They pack fine resolution tightly around curved walls and stretch smoothly into the far-field wake without wasting uniform cells on empty space",
        "They force every generative model to converge in exactly one NFE step",
        "They remove the need to encode edge geometry during graph message passing"
      ],
      correctIndex: 1,
      hint: "Compare node density right next to the curved ellipse boundary against far downstream cells.",
      explanation:
        "Unstructured meshes conform cleanly to curved solid surfaces and allocate dense triangles only where boundary-layer shear and vortex cores demand fine resolution, while GNN edge messages operate natively on arbitrary irregular connectivity."
    },
    {
      id: "lab112-q2",
      title: "Physical Meaning of Crossing Re = 47",
      question: "Why does a deterministic MSE Graph Neural Network predict accurate wakes at $Re = 30$ behind the ellipse, yet suddenly collapse to a washed-out gray wake at $Re = 95$?",
      options: [
        "Because fluid viscosity drops identically to zero at $Re = 47$",
        "Because the triangular mesh disconnects from the solid ellipse boundary above $Re = 47$",
        "Because crossing the supercritical Hopf bifurcation ($Re_c \\approx 47$) splits the steady wake into two equal-probability mirror-image shedding modes ($+\\omega$ and $-\\omega$) whose mean is zero",
        "Because air becomes supersonic (Mach `> 1`) past $Re = 47$"
      ],
      correctIndex: 2,
      hint: "Compute the average of two equally likely opposite-sign swirl snapshots $+\\omega$ and $-\\omega$.",
      explanation:
        "Below $Re_c \\approx 47$ the wake is unique and steady, so conditional expectation matches reality. Past the Hopf bifurcation, alternating vortex shedding creates symmetric $+\\omega$ and $-\\omega$ snapshot peaks that squared-error regression averages straight to zero."
    },
    {
      id: "lab112-q3",
      title: "Marginal vs. Global Joint Wasserstein-2",
      question: "Which physical defect does Global Joint Wasserstein-2 expose immediately that per-node Marginal Wasserstein-2 misses?",
      options: [
        "Broken spatial correlation between neighboring nodes, such as salt-and-pepper checkerboards produced by independent per-node sampling",
        "Floating-point overflow strictly inside the solid gray ellipse interior",
        "Incorrect ellipse aspect ratio in the conditioning input graph $\\mathcal{G}_c$",
        "An odd rather than even number of solver steps in Flow Matching"
      ],
      correctIndex: 0,
      hint: "Ask whether per-node marginal histograms know if vertex $A$ and adjacent vertex $B$ chose the same swirl sign.",
      explanation:
        "Node-wise marginal $W_2$ checks each vertex independently and stays blind to cross-edge coherence. Global Joint $W_2$ scores whole fields simultaneously across coherent global wake modes, flagging uncorrelated checkerboards immediately."
    },
    {
      id: "lab112-q4",
      title: "Why Flow Matching Cuts Sampling NFE vs. DDPM",
      question: "Inside the same `VGAE` latent graph space, why does Optimal-Transport Flow Matching typically reach low Global Joint $W_2$ in far fewer Neural Function Evaluations (NFEs) than classic DDPM?",
      options: [
        "Flow Matching skips the VGAE decoder and outputs raw pixel averages directly",
        "Classic DDPM cannot represent bimodal distributions at any step count",
        "Flow Matching freezes every graph edge weight to zero during inference",
        "Flow Matching learns straight deterministic ODE velocity paths from noise $z_0$ to wake $z_1$, avoiding the curved high-noise SDE discretization error of DDPM"
      ],
      correctIndex: 3,
      hint: "Compare the straight solid green trajectory against the curved dashed orange trajectory in the transport diagram.",
      explanation:
        "Integrating a straight constant-velocity trajectory requires very few ODE steps (`2` to `8` NFEs) with minimal truncation error, whereas curved variance-preserving diffusion paths demand many fine denoising steps to stay on track."
    },
    {
      id: "lab112-q5",
      title: "Why LDGN Uses a VGAE Latent Space With Careful KL Weighting",
      question: "Why does a Latent Diffusion Graph Net (`LDGN`) compress the mesh with a `VGAE` before running generation, and what happens if its KL weight $\\beta_{\\text{KL}}$ is set much too high?",
      options: [
        "Compressing into latent space dramatically accelerates multi-step generation on large 3D meshes, while excessive $\\beta_{\\text{KL}}$ triggers posterior collapse that washes sharp wakes back to gray",
        "Compressing into latent space forces every wake to become steady and symmetric, while excessive $\\beta_{\\text{KL}}$ turns the mesh into a Cartesian pixel grid",
        "Compressing into latent space removes all dependence on Reynolds number $Re$, while excessive $\\beta_{\\text{KL}}$ sets Global Joint $W_2$ to `0`",
        "Compressing into latent space replaces Flow Matching with independent per-node GMM coin flips"
      ],
      correctIndex: 0,
      hint: "Combine the GPU compute win of latent-space generation with the posterior-collapse failure from Step 3.",
      explanation:
        "Running iterative generation in a compact VGAE latent space cuts 3D wing wake synthesis from thousands of CPU minutes to a few GPU minutes, provided $\\beta_{\\text{KL}}$ stays small enough to preserve sharp wake extremes rather than collapsing latents onto the unit prior."
    }
  ],
  diveDeeper: [
    {
      id: "dd-112-intro-1",
      slideId: "intro-1-ellipse-mesh",
      title: "Unstructured Body-Fitted Meshes and Edge-Relative GNNs",
      category: "architecture",
      formula:
        "\\mathbf{m}_{ij} = \\phi_e\\bigl(\\mathbf{h}_i, \\mathbf{h}_j, \\mathbf{x}_j - \\mathbf{x}_i, \\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2\\bigr), \\quad \\mathbf{h}_i' = \\phi_v\\!\\left(\\mathbf{h}_i, \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{m}_{ij}\\right)",
      markdown:
        "Body-fitted unstructured triangular or tetrahedral meshes allocate dense vertices inside thin aerodynamic boundary layers while coarsening aggressively in the far field. Message-passing GNNs such as MeshGraphNets [@pfaff2021] and Diffusion Graph Nets [@lino2025dgn] feed relative edge displacements $\\mathbf{x}_j - \\mathbf{x}_i$ and lengths into edge MLPs, achieving translation invariance and seamless operation across arbitrary curved wing or ellipse geometries.",
      citations: ["pfaff2021", "lino2025dgn"]
    },
    {
      id: "dd-112-intro-2",
      slideId: "intro-2-hopf-bifurcation",
      title: "Supercritical Hopf Bifurcation and the Conditional-Mean Collapse",
      category: "theory",
      formula:
        "\\arg\\min_{\\hat{u}} \\mathbb{E}_{u \\sim p(\cdot \\mid Re)}[\\|\\hat{u} - u\\|_2^2] = \\mathbb{E}[u \\mid Re] = \\tfrac{1}{2}(+\\omega) + \\tfrac{1}{2}(-\\omega) = 0",
      markdown:
        "As Reynolds number crosses $Re_c \\approx 47$ behind a 2D cylinder or ellipse, a pair of complex-conjugate eigenvalues of the linearized Navier-Stokes operator crosses the imaginary axis (**supercritical Hopf bifurcation**), spawning a stable limit cycle (von Karman vortex street) with amplitude growing as $\\sqrt{Re - Re_c}$. Because snapshot phase is unobservable from steady boundary conditions alone, the true conditional distribution splits into symmetric opposite modes whose $L_2$-optimal single prediction is the unphysical zero-vorticity mean [@lino2025dgn; @thuerey2021pbdl].",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    },
    {
      id: "dd-112-intro-3",
      slideId: "intro-3-w2-trap",
      title: "Why Factorized Per-Node Likelihoods Fail on Coupled PDE Fields",
      category: "theory",
      formula:
        "q_{\\text{indep}}(\\omega_1, \\dots, \\omega_N) = \\prod_{i=1}^{N} \\sum_{k=1}^{K} \\pi_{ik}\\,\\mathcal{N}(\\omega_i \\mid \\mu_{ik}, \\sigma_{ik}^2)",
      markdown:
        "A node-independent Gaussian Mixture Graph Net maximizes marginal per-node likelihood accurately, matching both $+\\omega$ and $-\\omega$ peaks at every vertex $i$. However, factorizing the joint density as a product across nodes assumes zero spatial covariance ($\\text{Cov}(\\omega_i, \\omega_j) = 0$ for $i \\neq j$). Sampling from $q_{\\text{indep}}$ yields $2^N$ noisy checkerboard combinations instead of the two smooth physical wake branches [@lino2025dgn].",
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
        "In the Diffusion Graph Nets evaluation protocol [@lino2025dgn; @thuerey2021pbdl], distributional accuracy is audited with **Wasserstein-2** ($W_2$) at two levels: node-wise **Marginal** $W_2$ (comparing 1D sample histograms per vertex) and **Global Joint** $W_2$ (comparing full multi-node fields or projections onto global POD/coherent wake modes). Pairing both metrics ensures uncorrelated spatial noise can never masquerade as a realistic turbulent ensemble.",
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
        "To scale generative graph models to `100k+`-node 3D wing meshes, `LDGN` [@lino2025dgn] pairs a multi-scale graph pooling encoder with a variational bottleneck (`VGAE`). Just as in standard $\\beta$-VAEs [@kingma2014vae], setting $\\beta_{\\text{KL}}$ too large drives $q_\\phi(z \\mid Z) \\to \\mathcal{N}(0, I)$ (**posterior collapse**), destroying mutual information between the wake $Z$ and latent $z$. Using a small $\\beta_{\\text{KL}}$ keeps reconstructions razor-sharp while regularizing the latent manifold lightly enough for a downstream diffusion or flow prior.",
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
        "Lino, Pfaff, and Thuerey [@lino2025dgn] benchmarked `DGN` and `LDGN` against `8` probabilistic baselines (including GMM, Bayesian Graph Nets, and VGAE) on 2D ellipse wakes and 3D turbulent wing flows. Moving iterative denoising or flow matching into the compact `VGAE` latent graph cut the wall-clock cost of generating `3,000` equilibrium 3D wake samples from `2,989 CPU minutes` in the reference solver to just `2.43 GPU minutes` while matching joint Wasserstein-2 accuracy.",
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
        "Even when incoming freestream speed ($Re$), ellipse aspect ratio, and pitch angle $\\alpha$ are specified exactly, predicting an instantaneous snapshot from static geometry parameters is an **ill-posed inverse-to-phase problem** above $Re_c \\approx 47$. The shedding phase along the limit cycle is unconditioned, making the target distribution genuinely multimodal and rendering single-output MSE regression fundamentally inadequate [@lino2025dgn].",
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
        "For two equal-sized 1D empirical ensembles $\\{a_i\\}$ and $\\{b_i\\}$, optimal transport reduces cleanly to sorting both arrays into order statistics $a_{(1)} \\le \\dots \\le a_{(N)}$ and $b_{(1)} \\le \\dots \\le b_{(N)}$ and computing the root mean squared quantile difference. Projecting whole wake fields onto global coherent spatial modes (or random sliced directions) turns that fast $O(N \\log N)$ quantile formula into a rigorous **Global Joint** $W_2$ test [@lino2025dgn].",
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
        "Physical vorticity fields satisfy smooth PDE continuity across every mesh edge $(i, j)$, yielding strong positive or negative spatial correlations across the wake. Unlike factorized per-node GMMs, iterative graph denoising and latent flow matching pass messages across mesh edges at every denoising step $t$, allowing nodes across the entire domain to negotiate and lock onto a single globally consistent shedding phase [@lino2025dgn; @pfaff2021].",
      citations: ["lino2025dgn", "pfaff2021"]
    },
    {
      id: "dd-112-bridge-3",
      slideId: "bridge-112-vgae",
      title: "Why Two-Stage Latent Generation Beats Standalone VGAE Sampling",
      category: "architecture",
      formula:
        "z \\sim p_\\theta^{\\text{FM}}(z \\mid \\mathcal{G}_c) \\;\\longrightarrow\\; \\hat{Z} = D_\\psi(z)",
      markdown:
        "A standalone `VGAE` faces the classic prior-hole dilemma: low $\\beta_{\\text{KL}}$ gives crisp reconstructions yet leaves the aggregated posterior $q(z)$ non-Gaussian so drawing $z \\sim \\mathcal{N}(0, I)$ hits empty holes, while high $\\beta_{\\text{KL}}$ causes posterior collapse. Two-stage `LDGN` resolves this by training the `VGAE` with tiny $\\beta_{\\text{KL}}$ for sharp reconstructions, then fitting an expressive conditional diffusion or flow-matching prior directly to the true encoded latent distribution [@lino2025dgn; @kingma2014vae].",
      citations: ["lino2025dgn", "kingma2014vae"]
    },
    {
      id: "dd-112-step-3",
      slideId: "step-3-vgae-kl",
      title: "Information-Theoretic View of the Rate-Distortion Curve in Beta-VGAE",
      category: "theory",
      formula:
        "R = \\mathbb{E}_Z\\bigl[D_{\\text{KL}}(q(z\\mid Z) \\parallel p(z))\\bigr], \\qquad D = \\mathbb{E}_{Z,q}\\bigl[\\|Z - \\hat{Z}\\|_2^2\\bigr]",
      markdown:
        "Viewed through rate-distortion theory, the KL term measures information rate $R$ (nats stored in latent code $z$) while reconstruction MSE measures distortion $D$. Sweeping $\\beta_{\\text{KL}}$ traces the Pareto curve between $R$ and $D$: huge $\\beta_{\\text{KL}}$ drives rate $R \\to 0$ (posterior collapse to the prior mean), whereas small $\\beta_{\\text{KL}}$ allocates enough bits per latent graph to encode sharp vortex cores cleanly [@kingma2014vae; @lino2025dgn].",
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
        "Variance-preserving `DDPM` [@ho2020] corrupts data along a curved cosine or linear noise schedule whose reverse score changes rapidly with time, requiring dozens of small steps to curb integration error. Conditional Flow Matching [@lipman2023] regresses a velocity network $v_\\theta$ directly onto constant linear displacements $z_1 - z_0$ along straight interpolation paths $z_t = (1 - t)z_0 + t z_1$, minimizing trajectory curvature and slashing required NFEs.",
      citations: ["lipman2023", "ho2020"]
    },
    {
      id: "dd-112-step-4",
      slideId: "step-4-flow-ldgn",
      title: "Low-NFE ODE Integration Accuracy on Conditioned Graph Latents",
      category: "systems",
      formula:
        "z_{t + \\Delta t} = z_t + \\Delta t\\, v_\\theta(z_t, t \\mid \\mathcal{G}_c), \\qquad \\Delta t = \\frac{1}{\\text{NFE}}",
      markdown:
        "Because straight optimal-transport trajectories have tiny second derivatives $\\frac{d^2 z_t}{dt^2} \\approx 0$, even simple Euler or midpoint ODE solvers integrate `Flow LDGN` accurately in `4` to `8` NFEs [@lipman2023; @lino2025dgn]. Conditioning the velocity field at every step on the graph geometry $\\mathcal{G}_c$ (ellipse aspect ratio, pitch angle, and $Re$) lets one trained model generalize smoothly across novel shapes and flow speeds without retraining.",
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
