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
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Unstructured Ellipse Graph Mesh", `${model} · ${regime}`, PALETTE.blue);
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

function drawW2AndPathPanel(ctx: CanvasRenderingContext2D, box: SafeRect, res: DgnEvalResult) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Marginal vs. Joint W₂ & Latent Transport", "Lower W₂ = Better", PALETTE.purple);
  const compact = inner.h < 200;
  const pw = Math.max(80, inner.w - (compact ? 24 : 36));
  const bx = inner.x + (compact ? 12 : 18);
  const by = inner.y + (compact ? 4 : 18);

  // Top: Marginal vs Joint W_2 horizontal bars
  const maxW = Math.max(0.4, res.marginalW2, res.jointW2) * 1.18;
  const bars = [
    { label: "Marginal Node W₂", v: res.marginalW2, c: PALETTE.blue },
    { label: "Global Joint W₂", v: res.jointW2, c: res.jointW2 > 0.45 ? PALETTE.red : PALETTE.green }
  ];
  const rowStep = compact ? 23 : 34;
  const barH = compact ? 8 : 12;
  bars.forEach((b, idx) => {
    const y = by + idx * rowStep;
    ctx.fillStyle = PALETTE.ink;
    ctx.font = compact ? "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.fillText(b.label, bx, y + (compact ? 4 : 6));
    ctx.textAlign = "right";
    ctx.fillText(b.v.toFixed(3), bx + pw, y + (compact ? 4 : 6));
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(bx, y + (compact ? 8 : 12), pw, barH);
    ctx.fillStyle = b.c;
    ctx.fillRect(bx, y + (compact ? 8 : 12), (b.v / maxW) * pw, barH);
  });

  // Bottom: DDPM curved path vs Flow Matching straight OT path
  const py = by + (compact ? 50 : Math.max(84, (inner.h - 36) * 0.5));
  const ph = Math.max(36, inner.h - (py - inner.y) - (compact ? 16 : 22));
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
  ctx.fillStyle = PALETTE.ink;
  ctx.beginPath();
  ctx.arc(toX(-0.85), toY(-0.55), 3.8, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = PALETTE.purple;
  ctx.beginPath();
  ctx.arc(toX(0.85), toY(0.55), 3.8, 0, Math.PI * 2);
  ctx.fill();
  drawPillLabel(ctx, "DDPM curved (orange) vs. Flow Match straight (green)", bx + pw * 0.5, py + ph + 11, {
    font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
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
      title: "Why Curved Bodies Need Graph Meshes, Not Pixel Grids",
      body: "Airfoils and turbine blades bend smoothly through open air where stair-stepped Cartesian pixels waste cells far away and clip thin edges. On screen right now is a **body-fitted unstructured triangular mesh** (`72` nodes, `~200` edges) hugging a solid gray ellipse. **Graph Neural Networks (`GNNs`)** pass messages straight along those mesh edges regardless of shape or tilt.",
      callout: "Triangles pack tightly near the ellipse wall and stretch downstream into the wake.",
      presetPatch: { reynolds: 30, dgnModel: "flow_ldgn", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-hopf-bifurcation",
      kicker: "Reynolds Bifurcation",
      title: "Past Re = 47, One Steady Wake Splits Into Two Modes",
      body: "Slide slow fluid past a cylinder (`Re ≤ 47`) and two calm symmetric eddies sit behind it. Push flow speed past the **critical Reynolds number `Re_c = 47`** (**Hopf bifurcation**) and alternating vortices peel off, creating a **bimodal equilibrium distribution**: at any instant the wake leans either `+ω` (top orange) or `−ω` (bottom blue). Deterministic **MSE GNNs** average both into an unphysical gray middle!",
      callout: "Just like the airfoil steady-to-oscillating transition in pbdl-book, one Re spawns two opposite wakes.",
      presetPatch: { reynolds: 95, dgnModel: "vanilla_mse_gnn", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-w2-trap",
      kicker: "Distributional Accuracy",
      title: "Why Node-Wise Marginal W₂ Can Hide Broken Wakes",
      body: "Suppose a model predicts the exact right `+ω / −ω` histogram at *every single node* independently (**Node-Indep GMM**). Its **Marginal Node-Wise `W₂`** bar on the right looks tiny and impressive! Yet because nodes flip signs independently without talking along graph edges, the mesh fills with impossible red-blue **salt-and-pepper checkerboards** and fails **Global Joint `W₂`** badly.",
      callout: "Low per-node error never proves spatially coherent physics; measure global joint W₂ across the whole wake.",
      presetPatch: { reynolds: 95, dgnModel: "node_indep_gmm", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.2, nfe: 4 },
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-ldgn-fm",
      kicker: "Latent Graph Generation",
      title: "LDGN & Flow Matching Match Joint Distributions Fast",
      body: "**Diffusion Graph Nets (`DGN`)** denoise all mesh nodes together via message passing so every vortex peels coherently. **Latent `DGN` (`LDGN`, Lino, Pfaff & Thuerey 2025)** compresses the mesh inside a **Variational Graph Autoencoder (`VGAE`)** first, then integrates straight **Flow Matching** paths (green line, bottom right) instead of curved **DDPM** trajectories (orange dashed), capturing global joint `W₂` cleanly in just a few `NFE` steps.",
      callout: "Lino et al. report ~2.4 GPU min for 3,000 3D wing wake samples vs. ~2,989 CPU min in the reference solver.",
      presetPatch: { reynolds: 95, dgnModel: "flow_ldgn", aspectRatio: 2.0, angleDeg: 14, betaKl: 0.1, nfe: 4 },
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
      title: "Cross the Critical Hopf Bifurcation (Re > 47)",
      body: "Below `Re = 47`, wake flow sits calmly symmetric behind the ellipse, so even a plain MSE GNN gets the right answer. Slide **Reynolds Number `Re` upward past `80`** with **MSE GNN** active and see the wake stall at washed-out gray even though real wakes bifurcate into strong alternating `+ω / −ω` eddies.",
      tryPrompt: "Raise Reynolds Number Re >= 80 with MSE GNN active.",
      presetPatch: { reynolds: 30, dgnModel: "vanilla_mse_gnn", aspectRatio: 2.0, angleDeg: 14 },
      visibleControls: ["reynolds", "dgnModel"],
      goal: {
        prompt: "Push Re >= 80 to trigger wake bifurcation",
        check: (_sim, p) => Number(p.reynolds) >= 80,
        progressText: (_sim, p) => `Re = ${Math.round(Number(p.reynolds))}`
      },
      whyExplanation:
        "Above Re_c = 47, symmetric flow loses stability and splits into mirror-image vortex-shedding branches. MSE averages +ω and −ω straight to zero, erasing the entire physical wake.",
      takeaway: "Mean-squared regression works below bifurcation Re_c but collapses bimodal shedding wakes above Re_c.",
      formalization: {
        label: "Supercritical Hopf Bifurcation",
        formula: "A_{\\text{shed}} \\propto \\sqrt{\\max(0,\\; Re - Re_c)}, \\quad Re_c \\approx 47",
        note: "Two symmetric opposite-sign shedding branches carry equal probability.",
        citations: ["lino2025dgn", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-w2-trap",
      title: "Spot the Marginal vs. Joint Wasserstein-2 Trap",
      body: "In Step 1, `MSE GNN` averaged both shedding modes away. Switch **Graph Model** to **Indep GMM**: each node matches its own `+ω / −ω` histogram, making **Marginal Node `W₂`** look tiny while the mesh turns into noisy salt-and-pepper patches and **Global Joint `W₂`** spikes red!",
      tryPrompt: "Switch Graph Model to Indep GMM and compare Marginal W₂ vs. Global Joint W₂.",
      presetPatch: { reynolds: 95, dgnModel: "vanilla_mse_gnn", nfe: 4 },
      visibleControls: ["dgnModel"],
      goal: {
        prompt: "Select Indep GMM to expose low marginal W₂ vs high joint W₂",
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
        "Marginal W₂ compares nodes one at a time, remaining blind to cross-node correlation. Flipping adjacent nodes independently ruins vortex structure and raises joint distribution error.",
      takeaway: "Always measure global joint Wasserstein-2 distance, not only marginal node-wise W₂.",
      formalization: {
        label: "1D Empirical Wasserstein-2 Distance",
        formula: "W_2(\\mu, \\nu) = \\left(\\frac{1}{N} \\sum_{i=1}^N \\bigl(a_{(i)} - b_{(i)}\\bigr)^2\\right)^{1/2}",
        note: "Applied both node-wise (marginal) and on coherent global wake mode projections (joint).",
        citations: ["lino2025dgn"]
      }
    },
    {
      id: "step-3-vgae-kl",
      title: "Tune the VGAE KL-Weight Sharpness Tradeoff",
      body: "Switch to **`VGAE`**. The **`β_KL` slider** controls how strongly the latent bottleneck is pulled toward a standard Gaussian prior `N(0, I)`. Right now `β_KL = 1.6` over-regularizes and shrinks shedding amplitude toward blurry gray. Drag **`β_KL <= 0.15`** to recover sharp bimodal vortex modes.",
      tryPrompt: "Select VGAE and lower β_KL <= 0.15 to restore crisp wake amplitude.",
      presetPatch: { reynolds: 95, dgnModel: "vgae_latent", betaKl: 1.6, nfe: 4 },
      visibleControls: ["dgnModel", "betaKl"],
      goal: {
        prompt: "Lower VGAE β_KL <= 0.15",
        check: (_sim, p) => String(p.dgnModel) === "vgae_latent" && Number(p.betaKl) <= 0.15,
        progressText: (_sim, p) => `β_KL = ${Number(p.betaKl).toFixed(2)}`
      },
      whyExplanation:
        "Large β_KL rewards matching the simple Gaussian prior over faithfully reconstructing sharp wake extremes (posterior collapse). Small β_KL prioritizes sample accuracy at the risk of narrower latent coverage.",
      takeaway: "VGAE KL weighting trades sample sharpness against smooth latent mode coverage.",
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
      body: "Finally, switch to **Flow LDGN** (straight latent transport paths instead of curved DDPM trajectories) and use **`NFE >= 4`**. Watch both the unstructured mesh become a smooth coherent vortex wake and **Global Joint `W₂`** collapse below `0.35`!",
      tryPrompt: "Switch to Flow LDGN with NFE >= 4 to cut both Marginal and Joint W₂.",
      presetPatch: { reynolds: 95, dgnModel: "ddpm_dgn", nfe: 2, betaKl: 0.1 },
      visibleControls: ["dgnModel", "nfe", "aspectRatio"],
      goal: {
        prompt: "Enable Flow LDGN with NFE >= 4 (Joint W₂ < 0.35)",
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
        "Message-passing denoising couples all mesh nodes together so every wake sample commits consistently to one coherent shedding branch, while straight Flow Matching paths finish accurately in fewer NFEs than curved DDPM.",
      takeaway: "Flow-Matching Latent DGNs generate spatially coherent unstructured wake distributions in just a few solver steps.",
      formalization: {
        label: "Latent Flow Matching on Graphs",
        formula: "\\frac{dz_t}{dt} = v_\\theta(z_t, t \\mid \\mathcal{G}_c), \\quad z_0 \\sim \\mathcal{N}(0, I)",
        note: "Straight displacement trajectories cut sampling NFE relative to variance-preserving DDPM schedules.",
        citations: ["lino2025dgn", "lipman2023", "ho2020"]
      },
      microCheck: {
        question: "Why can a node-independent Gaussian Mixture Graph Net score low marginal W₂ yet produce completely unphysical turbulent wakes?",
        options: [
          "Because Wasserstein-2 cannot be computed on triangular meshes.",
          "Because matching per-node histograms independently destroys cross-node spatial correlation, producing random checkerboard sign flips.",
          "Because Re_c = 47 eliminates vortex shedding altogether.",
          "Because curved DDPM paths force every node to equal zero."
        ],
        correctIndex: 1,
        hint: "Imagine flipping a fair coin independently at every neighboring triangle in the wake.",
        explanation:
          "Each individual triangle matches the true 50/50 marginal split, yet adjacent triangles disagree randomly, shattering coherent eddies. Global joint W₂ immediately exposes this missing correlation."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab112-q1",
      title: "Why Use Graph Meshes",
      question: "What advantage do unstructured triangular graph meshes offer over regular Cartesian pixel grids around tilted ellipses or 3D wings?",
      options: [
        "They eliminate the Reynolds number completely.",
        "They hug curved walls tightly with adaptive resolution and stretch downstream into wakes without wasting uniform cells.",
        "They force every wake to stay steady and unimodal.",
        "They require zero edge features during message passing."
      ],
      correctIndex: 1,
      hint: "Compare fine boundary-layer resolution next to the ellipse with far-field cells.",
      explanation:
        "Unstructured meshes adapt node density to geometry curvature and flow gradients, passing messages cleanly across arbitrary irregular boundaries."
    },
    {
      id: "lab112-q2",
      title: "Reynolds Bifurcation Effect",
      question: "What changes physically when Reynolds number crosses Re_c ≈ 47 behind a bluff ellipse?",
      options: [
        "Fluid viscosity drops strictly to zero.",
        "One steady symmetric wake splits into bimodal alternating vortex shedding (+ω and −ω branches).",
        "Air instantly turns supersonic (Mach > 1).",
        "The mesh nodes detach from the solid boundary."
      ],
      correctIndex: 1,
      hint: "Remember what happens in the airfoil steady-to-oscillating transition too.",
      explanation:
        "Above the Hopf bifurcation threshold, symmetric eddies destabilize into opposite-phase Karman shedding, breaking deterministic MSE regression."
    },
    {
      id: "lab112-q3",
      title: "Marginal vs. Joint W₂",
      question: "Which failure mode does Global Joint Wasserstein-2 catch that Node-Wise Marginal W₂ misses?",
      options: [
        "Missing spatial correlation between neighboring nodes (salt-and-pepper checkerboards).",
        "Floating-point NaN errors on the ellipse interior.",
        "Incorrect graph edge direction flags.",
        "Wrong ODE step count in Flow Matching."
      ],
      correctIndex: 0,
      hint: "Node-wise marginal tests ignore whether node A and node B pick the same shedding sign.",
      explanation:
        "Joint W₂ evaluates entire fields simultaneously (or projected onto global coherent modes), immediately catching spatially inconsistent node samples."
    },
    {
      id: "lab112-q4",
      title: "DDPM vs. Flow Matching Paths",
      question: "Why does Flow Matching typically require fewer Neural Function Evaluations (NFEs) than classic DDPM on wake distributions?",
      options: [
        "Flow Matching skips the encoder entirely and trains with MSE.",
        "DDPM cannot represent bimodal distributions.",
        "Flow Matching learns straighter optimal-transport ODE velocity paths instead of curved high-noise SDE schedules.",
        "Flow Matching freezes graph edges to identity matrices."
      ],
      correctIndex: 2,
      hint: "Compare the orange dashed curve and the solid green line in the bottom-right panel.",
      explanation:
        "Straighter transport paths let coarse ODE solvers (2 to 8 steps) integrate accurately without the curving discretization error of long variance-preserving diffusion schedules."
    },
    {
      id: "lab112-q5",
      title: "Latent DGN Compute Win",
      question: "Why does Latent Diffusion Graph Net (LDGN) compress the mesh through a VGAE before running diffusion or flow matching?",
      options: [
        "To eliminate the need for training data entirely.",
        "To run expensive iterative denoising steps in a compact latent space, achieving huge speedups on 3D wing meshes.",
        "To increase marginal W₂ artificially.",
        "To guarantee zero lift around every ellipse angle."
      ],
      correctIndex: 1,
      hint: "Consider running 16 denoising passes directly on 100k mesh nodes versus a compact latent graph.",
      explanation:
        "Running iterative generation in a learned VGAE latent space preserves distributional accuracy while cutting GPU inference time to minutes (versus thousands of CPU minutes for DNS/LES)."
    }
  ],
  diveDeeper: [
    {
      id: "dd-112-dgn",
      title: "DGN & LDGN on 3D Turbulent Wings",
      category: "architecture",
      markdown:
        "Lino, Pfaff, and Thuerey [@lino2025dgn] evaluate `DGN` and `LDGN` on both 2D ellipse wakes (8 baselines including GMM, BGN, VGAE, and Flow LDGN) and 3D turbulent wing flows. Generating 3,000 equilibrium 3D samples took **2.43 GPU min** with `LDGN` versus **2,989 CPU min** for the reference solver.",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    },
    {
      id: "dd-112-fm",
      title: "DDPM vs. Rectified Flow Matching",
      category: "theory",
      markdown:
        "Straightened conditional velocity fields [@lipman2023] generalize variance-preserving DDPM [@ho2020] into deterministic ODEs that retain distribution coverage in far fewer NFE steps.",
      citations: ["lipman2023", "ho2020"]
    },
    {
      id: "dd-112-w2-metrics",
      title: "Node-Wise vs. Global Wasserstein-2 Diagnostics",
      category: "systems",
      markdown:
        "In `probmodels-graph.md` [@thuerey2021pbdl], `DGN` evaluates distributional fidelity using **Wasserstein-2 (`W₂`)** both marginally per node and jointly across global flow structure. Always pair marginal histograms with joint checks so uncorrelated noise cannot masquerade as an accurate turbulent ensemble.",
      citations: ["lino2025dgn", "thuerey2021pbdl"]
    }
  ],
  initSim(params): Lab112Sim {
    const sim: Lab112Sim = {
      angleDeg: clamp(Number(params.angleDeg ?? 14), -35, 35),
      sampleIdx: 0,
      res: evaluateDgnEllipse({ reynolds: 92, aspectRatio: 2.0, angleDeg: 14, model: "node_indep_gmm", betaKl: 0.4, nfe: 4 }),
      lastKey: ""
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
    const p = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.56 });
    const inner = { x: p.left.x + 20, y: p.left.y + 44, w: p.left.w - 40, h: p.left.h - 68 };
    const rad = -state.sim.res.mesh.angleRad;
    const cx = inner.x + 0.34 * inner.w;
    const cy = inner.y + 0.5 * inner.h;
    const len = Math.max(36, state.sim.res.mesh.a * inner.w * 1.15);
    return [{ id: "ellipse-pitch", x: cx + Math.cos(rad) * len, y: cy + Math.sin(rad) * len, radius: 10, label: `${state.sim.angleDeg.toFixed(0)}°` }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab112Sim) {
    if (handleId === "ellipse-pitch") {
      const p = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.56 });
      const inner = { x: p.left.x + 20, y: p.left.y + 44, w: p.left.w - 40, h: p.left.h - 68 };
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
    const p = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.56 });
    drawMeshPanel(ctx, toSafeRect(p.left, safe), state.sim, String(state.params.dgnModel ?? "node_indep_gmm"));
    drawW2AndPathPanel(ctx, toSafeRect(p.right, safe), state.sim.res);
    for (const h of this.getHandles?.(safe, state) ?? []) {
      drawDragHandle(ctx, h, {
        active: state.activeHandle === h.id,
        hovered: state.hoveredHandle === h.id,
        accent: isHandleFocused(state, h.id) ? PALETTE.orange : PALETTE.blue
      });
    }
    if (p.left.h >= 220) {
      drawBadge(ctx, "Click canvas to draw next sample · Drag pitch tip", p.left.x + p.left.w * 0.5, p.left.y + 52, PALETTE.blue);
    }
  },
  Inspector: Lab112Inspector
};
