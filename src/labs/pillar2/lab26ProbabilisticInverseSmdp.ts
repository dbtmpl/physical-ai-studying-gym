import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type BayesianUqResult,
  DEFAULT_REALNVP_LAYERS,
  type Smdp1DResult,
  evaluateBayesianInverse,
  forwardRealNvp,
  simulateSmdp1D
} from "../../sim/pbdlCfdGen";
import { gaussianRandom, mulberry32 } from "../../sim/pbdlFoundations";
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

export interface Lab26Sim {
  queryX: number;
  baseCloud: [number, number][];
  bayes: BayesianUqResult;
  smdp: Smdp1DResult;
  meanLogDet: number;
  lastKey: string;
}

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return { x: box.x, y: box.y, w: box.w, h: box.h, cx: box.x + box.w * 0.5, cy: box.y + box.h * 0.5, fullW: root.fullW, fullH: root.fullH };
}

function ensureSim26(sim: Lab26Sim, params: LabParams): void {
  const nData = Math.round(clamp(Number(params.nData ?? 8), 4, 40));
  const noiseSigma = clamp(Number(params.noiseSigma ?? 0.12), 0.02, 0.35);
  const queryX = clamp(Number(params.queryX ?? sim.queryX), -1.0, 1.0);
  sim.queryX = queryX;
  const flowLayers = Math.round(clamp(Number(params.flowLayers ?? 2), 0, 4));
  const smdpMode = String(params.smdpMode ?? "ode") === "sde" ? "sde" : "ode";
  const windowSteps = Math.round(clamp(Number(params.windowSteps ?? 4), 1, 10));
  const gammaPhys = clamp(Number(params.gammaPhys ?? 0.8), 0.0, 2.0);
  const key = `${nData}|${noiseSigma.toFixed(2)}|${queryX.toFixed(2)}|${flowLayers}|${smdpMode}|${windowSteps}|${gammaPhys.toFixed(2)}`;
  if (key !== sim.lastKey) {
    sim.bayes = evaluateBayesianInverse({ nData, noiseSigma, queryX });
    sim.smdp = simulateSmdp1D({ mode: smdpMode, windowSteps, gammaPhys, nPaths: 12 });
    let ldSum = 0;
    for (const pt of sim.baseCloud) {
      ldSum += forwardRealNvp(pt, DEFAULT_REALNVP_LAYERS, flowLayers).logAbsDetJ;
    }
    sim.meanLogDet = ldSum / Math.max(1, sim.baseCloud.length);
    sim.lastKey = key;
  }
}

const Lab26Inspector: React.FC<LabInspectorProps<Lab26Sim>> = ({ sim, params }) => {
  ensureSim26(sim, params);
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Bayesian Uncertainty @ Query x_q"),
      React.createElement("div", null, `Epistemic (Model) σ: ${sim.bayes.queryEpistemic.toFixed(3)}`),
      React.createElement("div", null, `Aleatoric (Noise) σ: ${sim.bayes.queryAleatoric.toFixed(3)}`),
      React.createElement("div", null, `Mean Flow log|det J|: ${sim.meanLogDet.toFixed(3)}`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "SMDP Inverse SDE/ODE"),
      React.createElement("div", null, `Upper +1 Mode Split: ${sim.smdp.bimodalSplitPct}%`),
      React.createElement("div", null, `Mean |x(0)| Root: ${sim.smdp.meanAbsEndpoint.toFixed(3)}`),
      React.createElement("div", null, `Physics Root Residual: ${sim.smdp.physicsResidual.toFixed(3)}`)
    )
  );
};

function drawBayesPanel(ctx: CanvasRenderingContext2D, box: SafeRect, b: BayesianUqResult, queryX: number) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Bayesian UQ: Epistemic vs. Aleatoric", `N = ${b.dataX.length} pts`, PALETTE.blue);
  const padL = 34;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const toX = (x: number) => px0 + ((x + 1.1) / 2.2) * pw;
  const toY = (y: number) => py0 + ((1.4 - clamp(y, -1.4, 1.4)) / 2.8) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  // Total uncertainty band (epistemic + aleatoric)
  ctx.fillStyle = "rgba(98,80,214,0.16)";
  ctx.beginPath();
  b.xs.forEach((x, i) => (i === 0 ? ctx.moveTo(toX(x), toY(b.predMean[i] + 1.8 * b.totalStd[i])) : ctx.lineTo(toX(x), toY(b.predMean[i] + 1.8 * b.totalStd[i]))));
  for (let i = b.xs.length - 1; i >= 0; i--) ctx.lineTo(toX(b.xs[i]), toY(b.predMean[i] - 1.8 * b.totalStd[i]));
  ctx.closePath();
  ctx.fill();

  // Inner aleatoric noise band (irreducible)
  ctx.fillStyle = "rgba(235,104,52,0.22)";
  ctx.beginPath();
  b.xs.forEach((x, i) => (i === 0 ? ctx.moveTo(toX(x), toY(b.predMean[i] + 1.8 * b.aleatoricStd[i])) : ctx.lineTo(toX(x), toY(b.predMean[i] + 1.8 * b.aleatoricStd[i]))));
  for (let i = b.xs.length - 1; i >= 0; i--) ctx.lineTo(toX(b.xs[i]), toY(b.predMean[i] - 1.8 * b.aleatoricStd[i]));
  ctx.closePath();
  ctx.fill();

  // True curve & data points
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  b.xs.forEach((x, i) => (i === 0 ? ctx.moveTo(toX(x), toY(b.trueMean[i])) : ctx.lineTo(toX(x), toY(b.trueMean[i]))));
  ctx.stroke();
  ctx.setLineDash([]);

  for (let i = 0; i < b.dataX.length; i++) {
    ctx.fillStyle = PALETTE.blue;
    ctx.beginPath();
    ctx.arc(toX(b.dataX[i]), toY(b.dataY[i]), 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Query vertical line
  const qx = toX(queryX);
  ctx.save();
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(qx, py0);
  ctx.lineTo(qx, py0 + ph);
  ctx.stroke();
  ctx.restore();

  drawPillLabel(ctx, "Purple = Epistemic (OOD gap) · Orange = Aleatoric", px0 + pw * 0.5, py0 - 9, { font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace" });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("+1.0", px0 - 5, toY(1.0));
  ctx.fillText("0", px0 - 5, toY(0));
  ctx.fillText("−1.0", px0 - 5, toY(-1.0));
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("in-distribution [−0.8, 0.35]", px0 + pw * 0.34, py0 + ph + 15);
  ctx.fillText("OOD →", px0 + pw * 0.85, py0 + ph + 15);
}

function drawRealNvpPanel(ctx: CanvasRenderingContext2D, box: SafeRect, sim: Lab26Sim, numLayers: number) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, `RealNVP Affine Coupling (${numLayers} / 4 Layers)`, `mean log|det J| = ${sim.meanLogDet.toFixed(2)}`, PALETTE.purple);
  const pad = 22;
  const side = Math.max(100, Math.min(inner.w - pad * 2, inner.h - pad * 2));
  const cx = inner.x + inner.w * 0.5;
  const cy = inner.y + inner.h * 0.5 + 4;
  const span = 3.2;
  const toX = (u: number) => cx + (u / span) * (side * 0.5);
  const toY = (v: number) => cy - (v / span) * (side * 0.5);

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(cx - side * 0.5, cy - side * 0.5, side, side);

  // Deformed coordinate grid lines showing exact invertible diffeomorphism
  ctx.strokeStyle = "rgba(98,80,214,0.22)";
  ctx.lineWidth = 1;
  for (let g = -2; g <= 2; g += 0.8) {
    ctx.beginPath();
    for (let s = 0; s <= 18; s++) {
      const t = -2.2 + (4.4 * s) / 18;
      const p = forwardRealNvp([g, t], DEFAULT_REALNVP_LAYERS, numLayers).x;
      if (s === 0) ctx.moveTo(toX(p[0]), toY(p[1]));
      else ctx.lineTo(toX(p[0]), toY(p[1]));
    }
    ctx.stroke();

    ctx.beginPath();
    for (let s = 0; s <= 18; s++) {
      const t = -2.2 + (4.4 * s) / 18;
      const p = forwardRealNvp([t, g], DEFAULT_REALNVP_LAYERS, numLayers).x;
      if (s === 0) ctx.moveTo(toX(p[0]), toY(p[1]));
      else ctx.lineTo(toX(p[0]), toY(p[1]));
    }
    ctx.stroke();
  }

  for (const pt of sim.baseCloud) {
    const out = forwardRealNvp(pt, DEFAULT_REALNVP_LAYERS, numLayers);
    ctx.fillStyle = pt[0] >= 0 ? "rgba(42,120,214,0.8)" : "rgba(235,104,52,0.8)";
    ctx.beginPath();
    ctx.arc(toX(clamp(out.x[0], -span, span)), toY(clamp(out.x[1], -span, span)), 3.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawSmdpPanel(ctx: CanvasRenderingContext2D, box: SafeRect, s: Smdp1DResult, mode: string) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "SMDP Quadratic Decay SDE (t = 1 → 0)", `${mode.toUpperCase()} · Split ${s.bimodalSplitPct}%`, PALETTE.green);
  const padL = 36;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const toX = (t: number) => px0 + t * pw;
  const toY = (v: number) => py0 + ((1.3 - clamp(v, -1.3, 1.3)) / 2.6) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  // Forward reference decaying paths (faint gray)
  ctx.strokeStyle = "rgba(100,116,139,0.28)";
  ctx.lineWidth = 1.2;
  for (const path of s.forwardPaths) {
    ctx.beginPath();
    path.forEach((v, k) => (k === 0 ? ctx.moveTo(toX(s.tGrid[k]), toY(v)) : ctx.lineTo(toX(s.tGrid[k]), toY(v))));
    ctx.stroke();
  }

  // Collapsed MSE average at x = 0
  ctx.save();
  ctx.strokeStyle = PALETTE.red;
  ctx.lineWidth = 1.8;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(px0, toY(0));
  ctx.lineTo(px0 + pw, toY(0));
  ctx.stroke();
  ctx.restore();

  // Reverse SMDP trajectories splitting back to ±1
  for (const path of s.reversePaths) {
    ctx.strokeStyle = path[0] >= 0 ? PALETTE.blue : PALETTE.orange;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    path.forEach((v, k) => (k === 0 ? ctx.moveTo(toX(s.tGrid[k]), toY(v)) : ctx.lineTo(toX(s.tGrid[k]), toY(v))));
    ctx.stroke();
  }

  drawPillLabel(ctx, "MSE mean (red dash = 0) vs. SMDP reverse (±1 roots)", px0 + pw * 0.5, py0 - 9, { font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace" });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("+1.0", px0 - 5, toY(1.0));
  ctx.fillText("0", px0 - 5, toY(0));
  ctx.fillText("−1.0", px0 - 5, toY(-1.0));
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("t = 0 (±1 roots)", px0 + 36, py0 + ph + 15);
  ctx.fillText("physical = diffusion time t →", px0 + pw * 0.5, py0 + ph + 15);
  ctx.fillText("t = 1 (obs ≈ 0)", px0 + pw - 36, py0 + ph + 15);
}

export const lab26ProbabilisticInverseSmdp: LabDefinition<Lab26Sim> = {
  slug: "probabilistic-inverse-flows-smdp",
  code: "2.6",
  pillarId: "pillar2",
  title: "Probabilistic Inverse Physics: Bayesian, Flows & SMDP",
  shortTitle: "Bayesian, Flows & SMDP",
  subtitle:
    "Separate epistemic from aleatoric uncertainty with Bayesian inference, warp exact densities using RealNVP affine couplings, and reverse quadratic-decay physics with Score Matching + Differentiable Physics (SMDP).",
  tags: ["ML Architecture", "Physics Theory", "2026 Frontier"],
  previewKind: "normflow",
  controlsSummary:
    "Drag query handle x_q into the OOD gap, step RealNVP coupling layers 0..4, and toggle Reverse-Time SDE vs. Probability Flow ODE in SMDP.",
  landmarkPapers: ["thuerey2021pbdl", "gal2016mcdropout", "dinh2017realnvp", "holzschuh2023smdp"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-bayesian-uq",
      kicker: "Inverse Ambiguity",
      title: "Two Different Uncertainties Every Engineer Must Separate",
      body: "Imagine fitting a curve to sensor readings on the left side of a beam (`x ∈ [−0.8, 0.35]`, blue dots) and guessing what happens past `x = 0.35` where no sensor sits. **Aleatoric uncertainty** (orange band) is built-in measurement jitter that more data never erases. **Epistemic uncertainty** (tall purple fan in the empty gap) measures model ignorance and shrinks as you collect more samples.",
      callout: "Drag x_q rightward into the empty gap to watch epistemic uncertainty surge while aleatoric stays flat.",
      presetPatch: { nData: 8, noiseSigma: 0.12, queryX: 0.72 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-realnvp",
      kicker: "Invertible Density Maps",
      title: "Normalizing Flows Warp Simple Gaussians Exactly",
      body: "When an inverse problem has twisted, non-Gaussian solutions, simple bell curves fail. **RealNVP Normalizing Flows** stack invertible **affine coupling layers** that keep one coordinate fixed while shifting and scaling the other. Because the Jacobian matrix is strictly triangular, computing the exact volume-change penalty **`log |det J| = Σ s_l`** costs `O(D)` instead of `O(D³)`.",
      callout: "Watch blue and orange particles plus the purple coordinate grid warp smoothly with zero crossings.",
      presetPatch: { flowLayers: 2 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-smdp-problem",
      kicker: "Merged Time Dimensions",
      title: "Why Inverting Decay Collapses Under MSE",
      body: "Look at the faint gray tracks from `pbdl-book`: trajectories start **bimodally at `x = +1` or `x = −1`** and decay rapidly toward `x = 0` under `dx = −7 sign(x) x² dt + 0.03 dw`. Given an observation near `x ≈ 0` at `t = 1`, deterministic **MSE** averages both branches onto the **red dashed line `x = 0`** (completely wrong!).",
      callout: "Because forward physics forgets which side a path started on, reversing it demands a bimodal posterior.",
      presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-smdp-fix",
      kicker: "SMDP & Physics Guidance",
      title: "SMDP Merges Diffusion Time With Physical Time",
      body: "**Score Matching with Differentiable Physics (`SMDP`, Holzschuh et al. 2023)** treats the decaying physical SDE *itself* as the forward noising process and learns the score `∇_x log p_t(x)` to reverse straight back toward **`±1`**. Toggle between **Reverse-Time SDE** (noisy exploration) and deterministic **Probability Flow ODE** while raising residual physics guidance `γ`!",
      callout: "Merging diffusion time and physics time solves ill-posed inverse PDEs with grounded physical trajectories.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    nData: 8,
    noiseSigma: 0.12,
    queryX: 0.72,
    flowLayers: 1,
    smdpMode: "ode",
    windowSteps: 2,
    gammaPhys: 0.2
  },
  controls: [
    { kind: "slider", key: "nData", label: "Training Samples (N)", min: 4, max: 40, step: 2, format: (v) => `${Math.round(v)}` },
    { kind: "slider", key: "noiseSigma", label: "Sensor Noise (σ)", min: 0.02, max: 0.35, step: 0.02, format: (v) => v.toFixed(2) },
    { kind: "slider", key: "flowLayers", label: "RealNVP Layers", min: 0, max: 4, step: 1, format: (v) => `${Math.round(v)} / 4` },
    {
      kind: "segment",
      key: "smdpMode",
      label: "SMDP Reverse Sampler",
      options: [
        { value: "ode", label: "Prob. Flow ODE" },
        { value: "sde", label: "Reverse SDE" }
      ]
    },
    { kind: "slider", key: "windowSteps", label: "Sliding Window Steps", min: 1, max: 10, step: 1, format: (v) => `${Math.round(v)}` },
    { kind: "slider", key: "gammaPhys", label: "Physics Guidance (γ)", min: 0.0, max: 2.0, step: 0.1, format: (v) => v.toFixed(1) }
  ],
  presets: [
    { id: "bayes-ood-gap", label: "Bayesian OOD Gap", description: "Few samples leave huge epistemic uncertainty past x = 0.35.", params: { nData: 6, noiseSigma: 0.08, queryX: 0.75 } },
    { id: "realnvp-4layer", label: "RealNVP 4-Layer Warp", description: "Full 4-layer affine bijection bends a Gaussian smoothly.", params: { flowLayers: 4 } },
    { id: "smdp-sde-guided", label: "SMDP Reverse SDE (Guided)", description: "Recovers clean bimodal ±1 roots with stochastic reverse steps.", params: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.2 } }
  ],
  steps: [
    {
      id: "step-1-epistemic-shrink",
      title: "Shrink Epistemic Uncertainty With More Data",
      body: "On screen, orange **aleatoric** noise stays uniform across `x`, while purple **epistemic** uncertainty grows wide in empty regions. Increase **Training Samples (`N`)** up to **`>= 28`** (keeping sensor noise low at `0.10`) and watch epistemic uncertainty shrink inside the sampled zone `[−0.8, 0.35]` while the empty right-hand OOD gap stays wide!",
      tryPrompt: "Increase Training Samples N >= 28 to shrink epistemic uncertainty in-distribution.",
      presetPatch: { nData: 6, noiseSigma: 0.1, queryX: -0.2 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      visibleControls: ["nData", "noiseSigma"],
      goal: {
        prompt: "Raise N >= 28 so query epistemic σ < 0.15",
        check: (sim, p) => {
          ensureSim26(sim, p);
          return Number(p.nData) >= 28 && sim.bayes.queryEpistemic < 0.15;
        },
        progressText: (sim, p) => {
          ensureSim26(sim, p);
          return `N=${Math.round(Number(p.nData))}, Epistemic=${sim.bayes.queryEpistemic.toFixed(3)}`;
        }
      },
      whyExplanation:
        "More observations pin down neural weights inside the sampled range (shrinking epistemic variance), while irreducible measurement jitter (aleatoric σ) stays unchanged.",
      takeaway: "More data shrinks epistemic uncertainty inside the support, never irreducible aleatoric noise or blind OOD gaps.",
      formalization: {
        label: "Bayesian Variational ELBO",
        formula: "\\mathcal{L}_{\\text{ELBO}} = \\mathbb{E}_{q(w)}[\\log p(\\mathcal{D} \\mid w)] - D_{\\text{KL}}(q(w) \\| p(w))",
        note: "MC Dropout and deep ensembles approximate epistemic weight spread in practice.",
        citations: ["gal2016mcdropout", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-realnvp-layers",
      title: "Stack Invertible RealNVP Affine Coupling Layers",
      bridgePages: [
        {
          id: "bridge-26-flow",
          title: "From Gaussian Bars to Non-Gaussian Posteriors",
          body: "Bayesian weights approximate bell curves around predictions. **Normalizing Flows (`RealNVP`)** deform a simple Gaussian grid into sharp skewed shapes using invertible coupling steps whose Jacobian determinant drops out as a cheap sum `Σ s_l`.",
          callout: "Notice grid lines bend continuously without ever folding or crossing over themselves."
        }
      ],
      body: "Right now only `1` affine coupling layer warps the particle cloud along one axis. Drag **RealNVP Layers** up to **`4 / 4`** to see alternating masks twist *both* coordinates into a non-Gaussian density while tracking exact mean **`log |det J|`**.",
      tryPrompt: "Slide RealNVP Layers to 4 / 4.",
      presetPatch: { flowLayers: 1 },
      canvasStage: "flow",
      hudIndices: [2],
      visibleControls: ["flowLayers"],
      goal: {
        prompt: "Stack all 4 RealNVP coupling layers",
        check: (_sim, p) => Math.round(Number(p.flowLayers)) === 4,
        progressText: (_sim, p) => `Layers = ${Math.round(Number(p.flowLayers))} / 4`
      },
      whyExplanation:
        "One affine coupling leaves half the coordinates untouched. Alternating masks across layers lets every coordinate deform smoothly while keeping the forward and inverse maps exact to machine precision.",
      takeaway: "RealNVP affine couplings guarantee exact invertibility and O(D) log-determinant Jacobians via alternating triangular masks.",
      formalization: {
        label: "Change-of-Variables Formula",
        formula: "\\log p_X(x) = \\log p_Z(f(x)) + \\sum_{\\ell=1}^{L} \\sum_{j} s_{\\ell, j}",
        note: "Forward and inverse RealNVP passes round-trip cleanly with zero approximation.",
        citations: ["dinh2017realnvp"]
      }
    },
    {
      id: "step-3-smdp-sde",
      title: "Reverse Quadratic Decay With SMDP Reverse-Time SDE",
      bridgePages: [
        {
          id: "bridge-26-smdp",
          title: "Reversing Physics Time Directly",
          body: "The `pbdl-book` quadratic-decay SDE shrinks `x(0) = ±1` into `x(1) ≈ 0`. Now **SMDP** runs time **backward from `t = 1` to `t = 0`** so blue and orange trajectories split cleanly away from the unphysical red dashed MSE mean `x = 0`.",
          callout: "Try both the stochastic Reverse SDE and deterministic Probability Flow ODE."
        }
      ],
      body: "With short sliding window (`2`) and weak physics guidance (`0.2`), the reverse curve stops shy of `±1`. Switch **SMDP Reverse Sampler** to **Reverse SDE**, raise **Sliding Window Steps `>= 6`**, and boost **Physics Guidance `γ >= 0.8`** so trajectories snap cleanly onto the exact bimodal roots `±1`!",
      tryPrompt: "Select Reverse SDE with Window >= 6 and Guidance γ >= 0.8.",
      presetPatch: { smdpMode: "ode", windowSteps: 2, gammaPhys: 0.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      visibleControls: ["smdpMode", "windowSteps", "gammaPhys"],
      goal: {
        prompt: "Enable Reverse SDE with window >= 6, γ >= 0.8 (|x(0)| >= 0.88)",
        check: (sim, p) => {
          ensureSim26(sim, p);
          return String(p.smdpMode) === "sde" && Number(p.windowSteps) >= 6 && Number(p.gammaPhys) >= 0.8 && sim.smdp.meanAbsEndpoint >= 0.88;
        },
        progressText: (sim, p) => {
          ensureSim26(sim, p);
          return `|x(0)| = ${sim.smdp.meanAbsEndpoint.toFixed(3)}, Res = ${sim.smdp.physicsResidual.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Longer sliding-window unrolling improves the learned bimodal score near the split point, while differentiable residual guidance steers off-manifold points straight onto exact physical roots ±1.",
      takeaway: "SMDP combines learned score functions with differentiable forward physics to reverse ill-posed bimodal trajectories accurately.",
      formalization: {
        label: "SMDP Reverse-Time SDE",
        formula: "dx = -\\!\\left[\\lambda_1 \\operatorname{sign}(x) x^2 - \\lambda_2^2 \\nabla_x \\log p_t(x)\\right] dt + \\lambda_2\\, dw",
        note: "Removing the noise term and halving the score coefficient yields the deterministic Probability Flow ODE.",
        citations: ["holzschuh2023smdp", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-4-smdp-ode",
      title: "Compare Deterministic Probability Flow ODE",
      body: "In Step 3, random Brownian kicks drove the **Reverse-Time SDE** across both roots. Now switch to **Prob. Flow ODE** while keeping `Window >= 6` and `γ >= 0.8`: the jitter vanishes into smooth deterministic streamlines splitting symmetrically toward `+1` and `−1`.",
      tryPrompt: "Switch SMDP Reverse Sampler to Prob. Flow ODE to compare smooth streamlines against noisy SDE paths.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      visibleControls: ["smdpMode", "gammaPhys"],
      goal: {
        prompt: "Switch to Prob. Flow ODE while keeping |x(0)| >= 0.88",
        check: (sim, p) => {
          ensureSim26(sim, p);
          return String(p.smdpMode) === "ode" && sim.smdp.meanAbsEndpoint >= 0.88;
        },
        progressText: (sim, p) => {
          ensureSim26(sim, p);
          return `Mode=${String(p.smdpMode)}, |x(0)|=${sim.smdp.meanAbsEndpoint.toFixed(3)}`;
        }
      },
      whyExplanation:
        "The Probability Flow ODE reproduces the exact same marginal density evolution as the reverse SDE without Brownian noise, giving smooth, repeatable trajectories ideal for likelihood evaluation.",
      takeaway: "Every reverse SDE has a deterministic Probability Flow ODE sharing the same marginals with zero sampling jitter.",
      formalization: {
        label: "Probability Flow ODE",
        formula: "dx = -\\!\\left[\\lambda_1 \\operatorname{sign}(x) x^2 - \\tfrac{1}{2}\\lambda_2^2 \\nabla_x \\log p_t(x)\\right] dt",
        note: "Half the score drift compensates exactly for removing diffusion noise variance.",
        citations: ["holzschuh2023smdp"]
      },
      microCheck: {
        question: "Why does RealNVP make exact log-likelihood evaluation cheap compared to an arbitrary dense neural network?",
        options: [
          "RealNVP enforces triangular affine coupling layers whose Jacobian log-determinant is just the sum of diagonal scale terms Σ s_l.",
          "RealNVP discards the Jacobian determinant term completely during training.",
          "RealNVP only works on 1D scalar distributions.",
          "RealNVP replaces invertible layers with random Gaussian dropout."
        ],
        correctIndex: 0,
        hint: "What is the determinant of a triangular matrix with diagonal entries [1, exp(s)]?",
        explanation:
          "An arbitrary D×D Jacobian costs O(D³) to invert and compute a determinant. Triangular affine coupling yields a diagonal determinant exp(Σ s_l), reducing exact log-likelihood scoring to O(D)."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab26-q1",
      title: "Epistemic vs. Aleatoric",
      question: "What happens to epistemic and aleatoric uncertainty inside the training region when you collect 5× more sensor readings?",
      options: [
        "Both grow larger proportionally to √N.",
        "Epistemic uncertainty shrinks because weights are better pinned down, while aleatoric measurement noise stays fixed.",
        "Aleatoric noise disappears completely while epistemic stays constant.",
        "Both drop identically to zero."
      ],
      correctIndex: 1,
      hint: "One uncertainty belongs to the model's ignorance; the other belongs to sensor jitter.",
      explanation:
        "Gathering more data reduces model/parameter ignorance (epistemic), but cannot eliminate inherent randomness or sensor noise (aleatoric)."
    },
    {
      id: "lab26-q2",
      title: "RealNVP Exact Invertibility",
      question: "How does a RealNVP affine coupling layer invert x₁ = x₁' · exp(s(x₀)) + t(x₀) back to x₁'?",
      options: [
        "By running 100 steps of Adam optimization.",
        "By taking an SVD of the entire batch.",
        "Directly via x₁' = (x₁ − t(x₀)) · exp(−s(x₀)), because x₀ passed through unchanged.",
        "It cannot be inverted exactly."
      ],
      correctIndex: 2,
      hint: "Remember x₀ is identical before and after the layer.",
      explanation:
        "Keeping x₀ unmodified lets both s(x₀) and t(x₀) be evaluated identically during the inverse pass, yielding exact algebraic inversion in one call."
    },
    {
      id: "lab26-q3",
      title: "Why MSE Collapses on Quadratic Decay",
      question: "Given x(1) ≈ 0 from trajectories starting equally at +1 and −1, what does deterministic MSE output at t = 0?",
      options: [
        "x = +1 on half the runs and x = −1 on the other half.",
        "The unphysical average x = 0, which matches neither valid physical origin.",
        "A Gaussian mixture over ±1.",
        "A smooth Probability Flow ODE."
      ],
      correctIndex: 1,
      hint: "What minimizes E[(x̂ − x)²] when x is +1 or −1 with equal chance?",
      explanation:
        "MSE always predicts the conditional mean E[x | y], collapsing symmetric bimodal origins +1 and −1 onto 0."
    },
    {
      id: "lab26-q4",
      title: "What Makes SMDP Unique",
      question: "How does Score Matching with Differentiable Physics (SMDP) differ from standard black-box image diffusion?",
      options: [
        "SMDP merges diffusion time with physical process time, pairing a learned score correction with the reverse physics operator.",
        "SMDP removes all PDE equations completely.",
        "SMDP uses only classification cross-entropy loss.",
        "SMDP forces variance to zero at every reverse step."
      ],
      correctIndex: 0,
      hint: "Recall what plays the role of the forward noising process in SMDP.",
      explanation:
        "Instead of adding artificial orthogonal diffusion time, SMDP embeds the physical forward evolution (such as quadratic decay or heat diffusion) directly into the score-matching timeline."
    },
    {
      id: "lab26-q5",
      title: "SDE vs. Probability Flow ODE",
      question: "How does the deterministic Probability Flow ODE differ from its matching Reverse-Time SDE?",
      options: [
        "It ignores the score function completely.",
        "It explodes at t = 0 for all window sizes.",
        "It averages ±1 modes straight to 0.",
        "It drops the Brownian noise term and halves the score drift coefficient while matching the same marginal densities."
      ],
      correctIndex: 3,
      hint: "Compare the score coefficients (1 vs. 1/2) in the two equations.",
      explanation:
        "Setting noise to zero and scaling the score term by 1/2 yields deterministic smooth trajectories whose time-evolving marginals match the stochastic SDE."
    }
  ],
  diveDeeper: [
    {
      id: "dd-26-smdp",
      title: "SMDP on 1D SDEs & 2D Stochastic Heat",
      category: "theory",
      markdown:
        "Holzschuh, Vegetti, and Thuerey [@holzschuh2023smdp] merge diffusion time with physical process time in `SMDP`. Beyond the 1D quadratic-decay SDE shown here (`λ₁ = 7, λ₂ = 0.03`), the same sliding-window framework reverses the 2D stochastic heat equation (`∂u/∂t = α Δu + g(t) ξ`) back from blurred noise to sharp Gaussian random fields.",
      formula: "dx = -\\lambda_1 \\operatorname{sign}(x)x^2\\,dt + \\lambda_2\\,dw",
      citations: ["holzschuh2023smdp", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-flows",
      title: "RealNVP vs. MC Dropout & Deep Ensembles",
      category: "architecture",
      markdown:
        "MC Dropout [@gal2016mcdropout] estimates epistemic spread cheaply inside existing architectures, while RealNVP [@dinh2017realnvp] models exact invertible non-Gaussian densities via stacked affine couplings with `O(D)` Jacobian log-determinants.",
      citations: ["gal2016mcdropout", "dinh2017realnvp"]
    }
  ],
  initSim(params): Lab26Sim {
    const rng = mulberry32(2626);
    const baseCloud: [number, number][] = Array.from({ length: 120 }, () => [gaussianRandom(rng) * 0.72, gaussianRandom(rng) * 0.72]);
    const sim: Lab26Sim = {
      queryX: clamp(Number(params.queryX ?? 0.72), -1, 1),
      baseCloud,
      bayes: evaluateBayesianInverse({ nData: 8, noiseSigma: 0.12, queryX: 0.72 }),
      smdp: simulateSmdp1D({ mode: "ode", windowSteps: 2, gammaPhys: 0.2 }),
      meanLogDet: 0,
      lastKey: ""
    };
    ensureSim26(sim, params);
    return sim;
  },
  getHud(sim, params): HudMetric[] {
    ensureSim26(sim, params);
    return [
      { label: "Epistemic σ", value: sim.bayes.queryEpistemic.toFixed(3), tone: sim.bayes.queryEpistemic < 0.15 ? "green" : "purple" },
      { label: "Aleatoric σ", value: sim.bayes.queryAleatoric.toFixed(3), tone: "orange" },
      { label: "log|det J|", value: sim.meanLogDet.toFixed(2), tone: "blue" },
      { label: "SMDP |x(0)|", value: sim.smdp.meanAbsEndpoint.toFixed(2), tone: sim.smdp.meanAbsEndpoint >= 0.88 ? "green" : "red" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = String(state.canvasStage ?? "bayes");
    if (stage === "bayes") {
      const inner = { x: safe.x + 26, y: safe.y + 50, w: safe.w - 52, h: safe.h - 76 };
      const px = inner.x + 34 + ((state.sim.queryX + 1.1) / 2.2) * Math.max(40, inner.w - 48);
      return [{ id: "query-x", x: px, y: inner.y + 18 + Math.max(40, inner.h - 44) * 0.5, radius: 11, label: `x_q=${state.sim.queryX.toFixed(2)}` }];
    }
    return [{ id: "inspect-pt", x: safe.x + safe.w * 0.5, y: safe.y + safe.h * 0.5, radius: 10, label: "Probe" }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab26Sim) {
    if (handleId === "query-x") {
      const inner = { x: ctx.safe.x + 60, w: Math.max(40, ctx.safe.w - 100) };
      const frac = clamp((ctx.x - inner.x) / inner.w, 0, 1);
      sim.queryX = clamp(frac * 2.2 - 1.1, -1.0, 1.0);
      sim.lastKey = "";
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab26Sim>) {
    ensureSim26(state.sim, state.params);
    const stage = String(state.canvasStage ?? "bayes");
    if (stage === "bayes") {
      drawBayesPanel(ctx, toSafeRect({ x: safe.x + 14, y: safe.y + 14, w: safe.w - 28, h: safe.h - 28 }, safe), state.sim.bayes, state.sim.queryX);
      for (const h of this.getHandles?.(safe, state) ?? []) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue
        });
      }
      if (safe.h >= 340) {
        drawBadge(ctx, "Drag purple handle into empty OOD gap", safe.x + safe.w * 0.5, safe.y + safe.h - 24, PALETTE.purple);
      }
    } else if (stage === "flow") {
      drawRealNvpPanel(ctx, toSafeRect({ x: safe.x + 14, y: safe.y + 14, w: safe.w - 28, h: safe.h - 28 }, safe), state.sim, Math.round(Number(state.params.flowLayers ?? 1)));
    } else if (stage === "smdp") {
      drawSmdpPanel(ctx, toSafeRect({ x: safe.x + 14, y: safe.y + 14, w: safe.w - 28, h: safe.h - 28 }, safe), state.sim.smdp, String(state.params.smdpMode ?? "ode"));
    } else {
      const p = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.5 });
      drawRealNvpPanel(ctx, toSafeRect(p.left, safe), state.sim, Math.round(Number(state.params.flowLayers ?? 1)));
      drawSmdpPanel(ctx, toSafeRect(p.right, safe), state.sim.smdp, String(state.params.smdpMode ?? "ode"));
    }
  },
  Inspector: Lab26Inspector
};
