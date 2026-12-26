import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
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
  lastStage: string;
}

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return {
    x: box.x,
    y: box.y,
    w: box.w,
    h: box.h,
    cx: box.x + box.w * 0.5,
    cy: box.y + box.h * 0.5,
    fullW: root.fullW,
    fullH: root.fullH
  };
}

function ensureSim26(sim: Lab26Sim, params: LabParams): void {
  const nData = Math.round(clamp(Number(params.nData ?? 8), 4, 40));
  const noiseSigma = clamp(Number(params.noiseSigma ?? 0.12), 0.02, 0.35);
  const queryX = clamp(Number(params.queryX ?? sim.queryX), -1.0, 1.0);
  sim.queryX = queryX;
  const flowLayers = Math.round(clamp(Number(params.flowLayers ?? 1), 0, 4));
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

const Lab26Inspector: React.FC<LabInspectorProps<Lab26Sim>> = ({ sim, params, stepIndex }) => {
  ensureSim26(sim, params);
  const activeStage =
    sim.lastStage ||
    (stepIndex === 0 ? "bayes" : stepIndex === 1 ? "flow" : "smdp");
  const showBayes = activeStage === "bayes" || activeStage === "all";
  const showFlow = activeStage === "flow" || activeStage === "all";
  const showSmdp = activeStage === "smdp" || activeStage === "all";
  const flowLayers = Math.round(clamp(Number(params.flowLayers ?? 1), 0, 4));

  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    showBayes
      ? React.createElement(
          "div",
          { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
          React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Bayesian Uncertainty @ Query x_q"),
          React.createElement("div", null, `Predicted Mean μ(x_q): ${(sim.bayes.predMean[Math.round(((sim.queryX + 1) / 2) * (sim.bayes.predMean.length - 1))] ?? 0).toFixed(3)}`),
          React.createElement("div", null, `Epistemic (Model) σ: ${sim.bayes.queryEpistemic.toFixed(3)}`),
          React.createElement("div", null, `Aleatoric (Noise) σ: ${sim.bayes.queryAleatoric.toFixed(3)}`)
        )
      : null,
    showFlow
      ? React.createElement(
          "div",
          { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
          React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, `RealNVP Coupling (${flowLayers} / 4 Layers)`),
          React.createElement("div", null, `Mean log|det J| = Σ s_l: ${sim.meanLogDet.toFixed(3)}`),
          React.createElement("div", null, `Volume Stretch exp(Σ s_l): ${Math.exp(clamp(sim.meanLogDet, -4, 4)).toFixed(3)}×`),
          React.createElement("div", { style: { fontSize: "11px", color: PALETTE.sub, marginTop: "2px" } }, "Alternating triangular masks keep Jacobian cost O(D).")
        )
      : null,
    showSmdp
      ? React.createElement(
          "div",
          { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
          React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "SMDP Inverse SDE/ODE"),
          React.createElement("div", null, `Upper +1 Mode Split: ${sim.smdp.bimodalSplitPct}%`),
          React.createElement("div", null, `Mean |x(0)| Root: ${sim.smdp.meanAbsEndpoint.toFixed(3)}`),
          React.createElement("div", null, `Physics Root Residual: ${sim.smdp.physicsResidual.toFixed(3)}`)
        )
      : null
  );
};

function getBayesPlotBox(box: SafeRect) {
  const padL = box.w < 380 ? 28 : 34;
  const padR = 12;
  const padT = box.w < 420 ? 32 : 24;
  const padB = 24;
  const fPad = box.w < 460 || box.h < 148 ? 8 : 12;
  const hH = box.h < 148 ? 22 : box.w < 460 ? 32 : 34;
  const innerX = box.x + fPad;
  const innerY = box.y + hH;
  const innerW = Math.max(40, box.w - fPad * 2);
  const innerH = Math.max(40, box.h - hH - fPad);
  const pw = Math.max(40, innerW - padL - padR);
  const ph = Math.max(40, innerH - padT - padB);
  return { px0: innerX + padL, py0: innerY + padT, pw, ph, innerX, innerY, innerW, innerH };
}

function drawBayesPanel(ctx: CanvasRenderingContext2D, box: SafeRect, b: BayesianUqResult, queryX: number) {
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    box.w < 400 ? "Bayesian UQ: Epistemic vs Aleatoric" : "Bayesian Uncertainty: Epistemic vs. Aleatoric",
    `N = ${b.dataX.length} pts`,
    PALETTE.blue
  );
  const compact = box.w < 400 || box.h < 300;
  const padL = box.w < 380 ? 28 : 34;
  const padR = 12;
  const padT = box.w < 420 ? 32 : 24;
  const padB = 24;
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

  // Predicted mean curve mu(x) (solid blue)
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  b.xs.forEach((x, i) => (i === 0 ? ctx.moveTo(toX(x), toY(b.predMean[i])) : ctx.lineTo(toX(x), toY(b.predMean[i]))));
  ctx.stroke();

  // True curve (dashed ink) & data points
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 1.6;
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

  drawPillRow(
    ctx,
    [
      { text: "Mean μ(x)", color: PALETTE.blue, border: "#bfdbfe", bg: "#eff6ff" },
      { text: "True", color: PALETTE.ink, border: PALETTE.line, bg: "#ffffff" },
      { text: "Epistemic", color: PALETTE.purple, border: "#ddd6fe", bg: "#f5f3ff" },
      { text: "Aleatoric", color: PALETTE.orange, border: "#fed7aa", bg: "#fff7ed" }
    ],
    inner.x,
    inner.y + 8,
    inner.w,
    {
      align: "center",
      font: compact ? "600 8px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
      rowH: 15,
      padX: 5,
      padY: 1
    }
  );

  ctx.fillStyle = PALETTE.sub;
  ctx.font = compact ? "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("+1.0", px0 - 5, toY(1.0));
  ctx.fillText("0", px0 - 5, toY(0));
  ctx.fillText("−1.0", px0 - 5, toY(-1.0));
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(
    box.w < 380 ? "in-dist [−0.8, 0.35]" : "in-distribution [−0.8, 0.35]",
    px0 + pw * 0.34,
    py0 + ph + 14
  );
  ctx.fillText("OOD →", px0 + pw * 0.85, py0 + ph + 14);
}

function drawRealNvpPanel(ctx: CanvasRenderingContext2D, box: SafeRect, sim: Lab26Sim, numLayers: number) {
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    box.w < 420 ? `RealNVP (${numLayers}/4 Layers)` : `RealNVP Affine Coupling (${numLayers} / 4 Layers)`,
    `log|det J|=${sim.meanLogDet.toFixed(2)}`,
    PALETTE.purple
  );
  const compact = box.w < 400 || box.h < 300;
  const legendH = 20;
  const pad = compact ? 14 : 22;
  const side = Math.max(88, Math.min(inner.w - pad * 2, inner.h - pad * 2 - legendH));
  const cx = inner.x + inner.w * 0.5;
  const cy = inner.y + legendH + (inner.h - legendH) * 0.5;
  const span = 3.2;
  const toX = (u: number) => cx + (u / span) * (side * 0.5);
  const toY = (v: number) => cy - (v / span) * (side * 0.5);

  drawPillRow(
    ctx,
    [
      { text: "Blue: z₀ ≥ 0", color: PALETTE.blue, border: "#bfdbfe", bg: "#eff6ff" },
      { text: "Orange: z₀ < 0", color: PALETTE.orange, border: "#fed7aa", bg: "#fff7ed" },
      { text: "Purple: Grid warp", color: PALETTE.purple, border: "#ddd6fe", bg: "#f5f3ff" }
    ],
    inner.x,
    inner.y + 8,
    inner.w,
    {
      align: "center",
      font: compact ? "600 8px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
      rowH: 15,
      padX: 5,
      padY: 1
    }
  );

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
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    box.w < 420 ? "SMDP Decay SDE (t = 1 → 0)" : "SMDP Quadratic Decay SDE (t = 1 → 0)",
    `${mode.toUpperCase()} · Split ${s.bimodalSplitPct}%`,
    PALETTE.green
  );
  const compact = box.w < 400 || box.h < 300;
  const padL = box.w < 380 ? 28 : 36;
  const padR = 12;
  const padT = box.w < 420 ? 32 : 24;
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

  drawPillRow(
    ctx,
    [
      { text: "+1 branch", color: PALETTE.blue, border: "#bfdbfe", bg: "#eff6ff" },
      { text: "−1 branch", color: PALETTE.orange, border: "#fed7aa", bg: "#fff7ed" },
      { text: "Fwd paths", color: PALETTE.sub, border: PALETTE.line, bg: "#f8fafc" },
      { text: "MSE=0", color: PALETTE.red, border: "#fecaca", bg: "#fef2f2" }
    ],
    inner.x,
    inner.y + 8,
    inner.w,
    {
      align: "center",
      font: compact ? "600 8px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
      rowH: 15,
      padX: 5,
      padY: 1
    }
  );

  // Clear reverse-time directional arrow inside lower plot margin
  const revY = py0 + ph - 10;
  drawArrow(ctx, px0 + pw * 0.66, revY, px0 + pw * 0.34, revY, {
    color: PALETTE.green,
    lineWidth: 1.8,
    headLen: 6.5
  });
  ctx.fillStyle = PALETTE.green;
  ctx.font = compact ? "700 8.5px ui-monospace, SFMono-Regular, Menlo, monospace" : "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("← reverse time", px0 + pw * 0.5, revY - 3);

  ctx.fillStyle = PALETTE.sub;
  ctx.font = compact ? "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("+1.0", px0 - 5, toY(1.0));
  ctx.fillText("0", px0 - 5, toY(0));
  ctx.fillText("−1.0", px0 - 5, toY(-1.0));
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(box.w < 380 ? "t=0 (±1)" : "t=0 (±1 roots)", px0, py0 + ph + 15);
  ctx.textAlign = "center";
  if (box.w >= 390) {
    ctx.fillText("time t", px0 + pw * 0.5, py0 + ph + 15);
  }
  ctx.textAlign = "right";
  ctx.fillText(box.w < 380 ? "t=1 (obs≈0)" : "t=1 (obs ≈ 0)", px0 + pw, py0 + ph + 15);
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
    "Drag query handle x_q into the out-of-distribution gap, step RealNVP coupling layers 0..4, and toggle Reverse-Time SDE vs. Probability Flow ODE in SMDP.",
  landmarkPapers: ["thuerey2021pbdl", "gal2016mcdropout", "dinh2017realnvp", "holzschuh2023smdp"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-inverse-hook",
      kicker: "Inverse Ambiguity",
      title: "Why Inverse Physics Demands Honest Uncertainty and Distributions",
      body: "Imagine seeing a blurred photo of ripples in a pond and trying to guess which pebble dropped in, or reading a handful of noisy strain gauges along an airplane wing to infer the hidden load bending it. Forward physics runs cleanly from known causes to one future state. **Inverse physics** flips that arrow backward: given sparse, noisy measurements, recover the unknown causes, forces, or starting states.\n\nWhy does a single deterministic prediction fail here? Because incomplete sensor coverage leaves blind spots, and two completely different starting states can sometimes fade into the exact same measurement! Look at the live plot on screen right now: blue dots mark sparse noisy readings gathered only on the left half of a beam (`[-0.8, 0.35]`), the dashed black curve is true physics, the solid blue line is the model's predicted mean $\\mu(x)$, and the purple handle marks your query position $x_q$ out in the empty right-hand gap. Next, we split that shaded error fan into two fundamentally different kinds of uncertainty.",
      callout: "Drag query handle $x_q$ along the beam to see where sparse sensor readings stop constraining predictions.",
      presetPatch: { nData: 8, noiseSigma: 0.12, queryX: 0.72 },
      visibleLayers: [],
      canvasStage: "bayes",
      hudIndices: [0, 1],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-bayesian-uq",
      kicker: "Uncertainty Decomposition",
      title: "Separating Model Ignorance From Sensor Noise",
      body: "Slide 1 placed our query probe $x_q$ in the empty right-hand gap past $x = 0.35$, an **out-of-distribution (OOD)** zone with zero sensor readings. Bayesian inference teaches us to split total prediction error into two distinct layers drawn in orange and purple on screen.\n\nThe inner orange ribbon measures **aleatoric uncertainty**, the irreducible physical jitter built into the sensor hardware itself; collecting a million extra readings never erases it. The outer purple fan measures **epistemic uncertainty**, which is the model's own ignorance caused by scarce data. Formally, Bayesian neural networks learn a distribution $q(w)$ over weights balanced against prior $p(w)$ via the variational **ELBO** objective (approximated cheaply in practice by **MC Dropout** or **deep ensembles**). Gathering more samples inside `[-0.8, 0.35]` shrinks purple epistemic uncertainty there, yet the empty OOD gap stays honestly wide. Next, we move beyond symmetric Gaussian error bars to complex warped distributions.",
      callout: "Solid blue shows predicted mean $\\mu(x)$; orange marks fixed sensor jitter while purple epistemic fans widen sharply in the empty OOD gap.",
      presetPatch: { nData: 12, noiseSigma: 0.12, queryX: 0.72 },
      visibleLayers: ["uq"],
      canvasStage: "bayes",
      hudIndices: [0, 1],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-realnvp-idea",
      kicker: "Invertible Density Maps",
      title: "RealNVP Normalizing Flows Warp Gaussians Without Folding",
      body: "Slide 2 wrapped symmetric Gaussian error bars around a single mean curve $\\mu(x)$. Real inverse physics posteriors, however, are often bent, banana-shaped, or multi-peaked, so a single bell curve cannot describe them accurately. **Normalizing flows** such as **RealNVP (Real-valued Non-Volume-Preserving)** solve this by warping a simple 2D Gaussian cloud like an elastic rubber sheet into a complex distribution using smooth one-to-one invertible maps (**bijections**) that never fold over themselves.\n\nLook at the canvas now: blue ($z_0 \\ge 0$) and orange ($z_0 < 0$) particles sit on a purple coordinate grid that bends smoothly with zero self-intersections. Because total probability must stay `1` everywhere, stretching a patch of rubber sheet locally by volume factor $|\\det J|$ lowers its density by that exact same factor, giving the exact **change-of-variables** log-density $\\log p_X(x) = \\log p_Z(f(x)) + \\log |\\det J|$. Next, we see the clever trick that makes computing $|\\det J|$ fast even in high dimensions.",
      callout: "Watch blue ($z_0 \\ge 0$) and orange ($z_0 < 0$) particles plus the purple coordinate grid bend smoothly with zero self-intersections.",
      presetPatch: { flowLayers: 1 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-realnvp-coupling",
      kicker: "Triangular Coupling Math",
      title: "Why Affine Coupling Makes Exact Likelihoods Fast",
      body: "Slide 3 explained that normalizing flows need both an exact inverse map and the Jacobian determinant $|\\det J|$ to score exact likelihoods. For a general dense neural layer over $D$ variables, computing a $D \\times D$ determinant costs $O(D^3)$ operations, which becomes far too slow for physics fields. RealNVP breaks that bottleneck with **affine coupling layers**.\n\nEach coupling layer freezes half of the coordinates unchanged ($x_0$) and uses $x_0$ to compute scale $s(x_0)$ and shift $t(x_0)$ that transform the other half: $x_1 = x_1' \\exp(s(x_0)) + t(x_0)$. Because $x_0$ never changes, inverting the layer takes one elementary algebraic line: $x_1' = (x_1 - t(x_0))\\exp(-s(x_0))$. Even better, the Jacobian matrix is strictly triangular, so its log-determinant is simply the diagonal sum $\\log |\\det J| = \\sum s_l$ at $O(D)$ cost! On screen, stacking all `4` alternating layers swaps which axis stays frozen so the whole grid curves cleanly in both directions. Next, we tackle inverse dynamics where forward physics erases information over time.",
      callout: "Stacking 4 alternating affine layers curves both axes smoothly while keeping exact inversion and $\\log|\\det J|$ analytic in $O(D)$.",
      presetPatch: { flowLayers: 4 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-smdp-problem",
      kicker: "Ill-Posed Decay",
      title: "Why Inverting Physical Decay Collapses Under MSE",
      body: "Slides 3 and 4 warped static 2D densities with RealNVP. Now look at a time-dependent inverse physics puzzle: faint gray **forward paths** start **bimodally** at either $x(0) = +1$ or $x(0) = -1$ and shrink rapidly toward $x(1) \\approx 0$ under a noisy **Stochastic Differential Equation (SDE)** $dx = -\\lambda_1 \\operatorname{sign}(x) x^2\\,dt + \\lambda_2\\,dw$, where $\\lambda_1 = 7$ drives fast nonlinear decay and $\\lambda_2 = 0.03$ scales tiny random Brownian kicks $dw$.\n\nBy time $t = 1$ on the right edge, both branches have collapsed near zero, making the inverse problem **ill-posed**: observing $x(1) \\approx 0$ alone cannot uniquely tell whether the system began at $+1$ or $-1$. If you train a standard deterministic neural network with **Mean Squared Error (MSE)** loss, it compromises by predicting the red dashed average $x = 0$, a **loss-averaging artifact** that matches neither valid physical origin! Next, we reverse physical time probabilistically to recover both valid roots.",
      callout: "Forward decay erases which branch began the motion, so deterministic MSE averages $+1$ and $-1$ onto the invalid red dashed line $x = 0$.",
      presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-smdp-fix",
      kicker: "SMDP & Physics Guidance",
      title: "Merging Diffusion Time With Physical Time",
      body: "Slide 5 showed deterministic MSE collapsing onto $x = 0$. **Score Matching with Differentiable Physics (SMDP)** resolves this cleanly by merging generative diffusion time with real physical process time: instead of inventing a separate artificial noise schedule, SMDP treats the decaying physical SDE *itself* as the forward process and learns the **score** $\\nabla_x \\log p_t(x)$, a vector field pointing uphill toward denser valid histories.\n\nFollow the green reverse-time arrow on screen running backward from $t = 1$ to $t = 0$: the learned score splits blue ($+1$) and orange ($-1$) trajectories cleanly onto both true physical roots! Two mechanisms sharpen that reversal: **Sliding Window Steps** unroll multiple steps through differentiable physics during training, while **Physics Guidance** $\\gamma$ nudges drifted paths onto exact roots. Even more remarkably, removing the random kicks and halving the score coefficient creates a deterministic **Probability Flow ODE** with smooth streamlines sharing the exact same time-evolving marginals as the noisy SDE. Next, you will take the controls across all three inverse frameworks.",
      callout: "Follow the green reverse-time arrow from $t = 1$ back to $t = 0$ as trajectories split cleanly onto the true $+1$ and $-1$ roots.",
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
    gammaPhys: 0.2,
    viewStage: "all"
  },
  controls: [
    {
      kind: "segment",
      key: "viewStage",
      label: "Sandbox View",
      options: [
        { value: "bayes", label: "Bayes UQ" },
        { value: "flow", label: "RealNVP Flow" },
        { value: "smdp", label: "SMDP" },
        { value: "all", label: "Flow + SMDP" }
      ]
    },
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
    { id: "bayes-ood-gap", label: "Bayesian OOD Gap", description: "Few samples leave huge epistemic uncertainty past x = 0.35.", params: { nData: 6, noiseSigma: 0.08, queryX: 0.75, viewStage: "bayes" } },
    { id: "realnvp-4layer", label: "RealNVP 4-Layer Warp", description: "Full 4-layer affine bijection bends a Gaussian smoothly.", params: { flowLayers: 4, viewStage: "flow" } },
    { id: "smdp-sde-guided", label: "SMDP Reverse SDE (Guided)", description: "Recovers clean bimodal ±1 roots with stochastic reverse steps.", params: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.2, viewStage: "smdp" } }
  ],
  steps: [
    {
      id: "step-1-epistemic-shrink",
      title: "Shrink Epistemic Uncertainty With More Data",
      body: "Let us test the uncertainty split from Slide 2 directly on the Bayesian regression plot. Right now, only six noisy readings exist across the left interval `[-0.8, 0.35]`, and the purple query line sits inside that supported zone at $x_q = -0.20$. Notice how the inner orange band represents irreducible **aleatoric** sensor jitter, while the outer purple fan reflects reducible **epistemic** model ignorance.\n\nGather substantially more training samples while keeping sensor noise low until epistemic uncertainty at the queried point shrinks cleanly below `0.15`. After you see the supported zone tighten, try dragging the purple handle rightward past $0.35$ to confirm that the empty out-of-distribution gap stays wide no matter how many left-side sensors you add.",
      tryPrompt: "Collect dense training readings inside the supported interval until epistemic model uncertainty shrinks below 0.15, while checking how aleatoric noise and the OOD gap behave.",
      presetPatch: { nData: 6, noiseSigma: 0.1, queryX: -0.2 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      visibleControls: ["nData", "noiseSigma"],
      goal: {
        prompt: "Add enough training data to drive in-distribution epistemic uncertainty below 0.15",
        hint: "Raise the Training Samples slider steadily toward the upper end of its range while keeping Sensor Noise modest, and watch the purple band tighten inside [-0.8, 0.35].",
        check: (sim, p) => {
          ensureSim26(sim, p);
          return Number(p.nData) >= 28 && sim.bayes.queryEpistemic < 0.15;
        },
        progressText: (sim, p) => {
          ensureSim26(sim, p);
          return `Samples N = ${Math.round(Number(p.nData))} · Epistemic σ = ${sim.bayes.queryEpistemic.toFixed(3)} · Aleatoric σ = ${sim.bayes.queryAleatoric.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just separated reducible model ignorance from irreducible hardware noise. Collecting dense samples across `[-0.8, 0.35]` pins down the posterior weights $q(w)$ there, collapsing purple epistemic spread below `0.15`, while the orange aleatoric jitter stays fixed at the sensor noise floor and empty OOD gaps remain wide.",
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
          kicker: "Concept Bridge",
          title: "From Gaussian Error Bars to Non-Gaussian Posteriors",
          body: "Step 1 wrapped symmetric Gaussian error bars around a single mean curve $\\mu(x)$. Whenever an inverse problem yields curved or skewed solutions, Gaussian error bars smear across invalid space. **RealNVP** builds flexible non-Gaussian densities by stacking invertible **affine coupling layers**: each layer freezes one coordinate ($x_0$) and stretches/shifts the other via $x_1 = x_1' \\exp(s(x_0)) + t(x_0)$.\n\nBecause $x_0$ stays unchanged, inversion is immediate in one line, and the Jacobian matrix is strictly triangular. That collapses an $O(D^3)$ determinant into the fast diagonal sum $\\log |\\det J| = \\sum s_l$ ($O(D)$). Next, stack alternating coupling masks to warp both axes smoothly without folding the coordinate grid.",
          callout: "Watch blue and orange particle halves plus the purple coordinate grid bend continuously without folding over themselves.",
          presetPatch: { flowLayers: 1 },
          canvasStage: "flow",
          hudIndices: [2],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, only a single RealNVP coupling layer is active. Look closely at the purple grid lines: because this one layer freezes the horizontal coordinate $x_0$, particles can only shear vertically while the vertical grid lines stay completely straight.\n\nTo warp a simple Gaussian rubber sheet into a rich curved 2D distribution, RealNVP alternates which coordinate stays frozen across consecutive layers. Build up the full alternating coupling stack so both axes curve smoothly with zero self-intersections, inspect the exact mean $\\log|\\det J|$ volume stretch in the HUD, and then answer the Concept Check.",
      tryPrompt: "Compose the full alternating RealNVP coupling stack so both axes warp smoothly with zero grid folding, then answer the Concept Check.",
      presetPatch: { flowLayers: 1 },
      canvasStage: "flow",
      hudIndices: [2],
      visibleControls: ["flowLayers"],
      goal: {
        prompt: "Compose the complete alternating RealNVP layer stack to warp both coordinates smoothly",
        hint: "Move the RealNVP Layers slider up to its maximum depth so alternating triangular masks deform both axes.",
        check: (_sim, p) => Math.round(Number(p.flowLayers)) === 4,
        progressText: (_sim, p) => `Active coupling depth: ${Math.round(Number(p.flowLayers))} / 4 layers`
      },
      microCheck: {
        question: "Why can RealNVP compute exact log-likelihoods in $O(D)$ operations per layer instead of the $O(D^3)$ cost of an unconstrained dense invertible network?",
        options: [
          "RealNVP uses triangular affine coupling layers whose Jacobian determinant is simply the product of diagonal scales, making $\\log|\\det J| = \\sum s_l$.",
          "RealNVP drops the Jacobian volume-change term completely during training.",
          "RealNVP restricts every inverse physics problem to a single 1D scalar variable.",
          "RealNVP replaces invertible maps with random MC Dropout masks at every step."
        ],
        correctIndex: 0,
        hint: "Ask how you compute the determinant of a lower-triangular matrix whose diagonal holds $1$s and $\\exp(s)$ entries.",
        explanation:
          "Computing the determinant of a general $D \\times D$ matrix costs $O(D^3)$. Freezing half the coordinates in each affine coupling makes the Jacobian strictly triangular with diagonal entries $1$ and $\\exp(s_j)$, reducing exact $\\log|\\det J|$ scoring to a simple sum $\\sum s_j$ in $O(D)$ time."
      },
      whyExplanation:
        "You just saw why alternating masks are essential in normalizing flows. A single affine coupling leaves its frozen half untouched along straight lines; alternating which coordinates stay frozen across all four layers bends both axes smoothly into a curved bijection while preserving exact one-step inversion and $O(D)$ log-determinants.",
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
          kicker: "Concept Bridge",
          title: "Reversing Physics Time Directly",
          body: "Step 2 warped static distributions with RealNVP. Now we enter the dynamic quadratic-decay inverse puzzle from Slide 5: faint gray forward paths start equally at two valid physical origins $x(0) = +1$ and $x(0) = -1$ and decay tightly toward $x(1) \\approx 0$, hiding which branch began the motion.\n\nRemember why deterministic MSE fails here: averaging $+1$ and $-1$ outputs the invalid red dashed mean $x = 0$. **SMDP** reverses physical time directly from $t = 1$ back to $t = 0$ (green arrow), combining a learned score field with differentiable physics guidance so blue ($+1$) and orange ($-1$) paths split cleanly back onto both true bimodal roots. Next, tune the reverse-time SDE sampler to reach those roots accurately.",
          callout: "Follow the reverse-time arrow from $t = 1$ (obs $\\approx 0$) back to the bimodal $\\pm 1$ roots at $t = 0$.",
          presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.2 },
          canvasStage: "smdp",
          hudIndices: [3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Look at the weak baseline currently drawn on screen: with a shallow unrolling window and faint physics guidance, reversed paths stall far short of the true $\\pm 1$ origins at $t = 0$. Two mechanisms govern accuracy here: **Sliding Window Steps** sets how many consecutive timesteps are unrolled through differentiable physics to sharpen the bimodal score near the $x = 0$ split, while **Physics Guidance** $\\gamma$ pulls drifted paths back onto valid physical roots.\n\nConfigure stochastic **Reverse SDE** sampling with deeper sliding-window unrolling and stronger physics guidance until the reversed blue and orange branches converge cleanly onto the true bimodal roots (`|x(0)|` approaching `1.0`).",
      tryPrompt: "Enable stochastic Reverse SDE sampling and strengthen sliding-window unrolling and physics guidance until reversed trajectories converge cleanly onto the ±1 roots.",
      presetPatch: { smdpMode: "ode", windowSteps: 2, gammaPhys: 0.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      visibleControls: ["smdpMode", "windowSteps", "gammaPhys"],
      goal: {
        prompt: "Recover clean bimodal ±1 roots using stochastic Reverse SDE with strong unrolling and physics guidance",
        hint: "Switch SMDP Reverse Sampler to Reverse SDE, then raise Sliding Window Steps and Physics Guidance until mean |x(0)| climbs past 0.88 near the ±1 roots.",
        check: (sim, p) => {
          ensureSim26(sim, p);
          return String(p.smdpMode) === "sde" && Number(p.windowSteps) >= 6 && Number(p.gammaPhys) >= 0.8 && sim.smdp.meanAbsEndpoint >= 0.88;
        },
        progressText: (sim, p) => {
          ensureSim26(sim, p);
          return `Sampler: ${String(p.smdpMode).toUpperCase()} · Mean |x(0)| = ${sim.smdp.meanAbsEndpoint.toFixed(3)} · Root residual = ${sim.smdp.physicsResidual.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just reversed an ill-posed physical decay SDE back onto both valid starting branches without collapsing to zero. Unrolling deeper sliding windows sharpens the learned bimodal score near the ambiguous $x = 0$ neck, while differentiable physics guidance $\\gamma$ drives residual error down so trajectories land cleanly on $\\pm 1$.",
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
      body: "In Step 3, random Brownian kicks ($\\lambda_2\\,dw$) drove noisy **Reverse SDE** trajectories stochastically onto both the $+1$ and $-1$ roots. Remarkably, Fokker-Planck theory guarantees that every reverse-time SDE has a paired deterministic **Probability Flow ODE**: it deletes the random Brownian term completely and halves the score coefficient (using $\\tfrac{1}{2}$ instead of $1$).\n\nWhy is that deterministic twin so useful? It trades jagged stochastic walks for smooth, repeatable streamlines that preserve the exact same marginal density $p_t(x)$ at every instant $t$, enabling exact likelihood calculation and fast deterministic solvers. Switch to the deterministic probability-flow sampler while preserving sharp convergence onto the $\\pm 1$ roots, then answer the Concept Check.",
      tryPrompt: "Switch from noisy Reverse SDE to deterministic Probability Flow ODE while preserving sharp bimodal root recovery, then answer the Concept Check.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      visibleControls: ["smdpMode", "gammaPhys"],
      goal: {
        prompt: "Switch to smooth deterministic Probability Flow ODE streamlines while maintaining accurate ±1 root recovery",
        hint: "Set SMDP Reverse Sampler to Prob. Flow ODE and keep Physics Guidance strong enough that trajectories still reach near ±1 at t = 0.",
        check: (sim, p) => {
          ensureSim26(sim, p);
          return String(p.smdpMode) === "ode" && sim.smdp.meanAbsEndpoint >= 0.88;
        },
        progressText: (sim, p) => {
          ensureSim26(sim, p);
          return `Sampler: ${String(p.smdpMode).toUpperCase()} · Mean |x(0)| = ${sim.smdp.meanAbsEndpoint.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just compared stochastic reverse-time paths against smooth deterministic Probability Flow streamlines. Dropping the Brownian diffusion noise and halving the score drift coefficient leaves the Fokker-Planck density evolution unchanged, so smooth deterministic trajectories reproduce the exact same bimodal $+1$ and $-1$ marginals with zero sampling jitter.",
      takeaway: "Every reverse SDE has a deterministic Probability Flow ODE sharing the same marginals with zero sampling jitter.",
      formalization: {
        label: "Probability Flow ODE",
        formula: "dx = -\\!\\left[\\lambda_1 \\operatorname{sign}(x) x^2 - \\tfrac{1}{2}\\lambda_2^2 \\nabla_x \\log p_t(x)\\right] dt",
        note: "Half the score drift compensates exactly for removing diffusion noise variance.",
        citations: ["holzschuh2023smdp"]
      },
      microCheck: {
        question: "Why does the deterministic Probability Flow ODE halve the score coefficient ($\\tfrac{1}{2}$ instead of $1$) relative to its paired Reverse-Time SDE?",
        options: [
          "To force both $+1$ and $-1$ branches to collapse back onto the MSE average $x = 0$.",
          "Halving the score drift compensates exactly for deleting the Brownian diffusion noise $\\lambda_2\\,dw$, preserving identical marginal densities $p_t(x)$ at every time $t$.",
          "Because Ordinary Differential Equations automatically double the quadratic decay constant $\\lambda_1$.",
          "To disable differentiable physics guidance $\\gamma$ during reverse-time integration."
        ],
        correctIndex: 1,
        hint: "Compare the Fokker-Planck diffusion term $\\tfrac{1}{2}\\lambda_2^2 \\partial_{xx} p_t$ against a score-driven continuity drift.",
        explanation:
          "In the Fokker-Planck equation, stochastic diffusion adds a second-order spreading term proportional to $\\tfrac{1}{2}\\lambda_2^2 \\nabla\\cdot(p_t \\nabla\\log p_t)$. Removing the Brownian noise $\\lambda_2\\,dw$ requires halving the score drift coefficient so deterministic streamlines evolve the exact same marginal density $p_t(x)$."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab26-q1",
      kicker: "Concept Check",
      title: "Epistemic vs. Aleatoric",
      question: "Inside the sensor-covered interval `[-0.8, 0.35]`, an engineer installs five times as many identical strain gauges. What happens to epistemic and aleatoric uncertainty inside that region?",
      options: [
        "Both uncertainties grow proportionally to $\\sqrt{N}$ because more noisy dots enter the dataset.",
        "Epistemic uncertainty shrinks because model parameters are better pinned down, while aleatoric sensor jitter stays fixed at its hardware noise floor.",
        "Aleatoric sensor jitter drops to zero while epistemic ignorance remains unchanged.",
        "Both uncertainties vanish identically everywhere, including inside empty OOD gaps."
      ],
      correctIndex: 1,
      hint: "Separate uncertainty caused by limited training data from inherent random measurement noise in the sensors.",
      explanation:
        "Additional measurements reduce parameter ignorance (epistemic uncertainty) inside the observed region, but cannot eliminate intrinsic sensor randomness (aleatoric uncertainty) or untested OOD blind spots.",
      presetPatch: { nData: 28, noiseSigma: 0.12, queryX: 0.72 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q2",
      kicker: "Concept Check",
      title: "RealNVP Exact Invertibility",
      question: "How does a RealNVP affine coupling layer invert $x_1 = x_1' \\cdot \\exp(s(x_0)) + t(x_0)$ back to $x_1'$ without running iterative optimization?",
      options: [
        "By running 100 steps of Adam gradient descent to approximate the inverse map.",
        "By computing an $O(D^3)$ Singular Value Decomposition of the full network Jacobian.",
        "Directly in closed form via $x_1' = (x_1 - t(x_0)) \\cdot \\exp(-s(x_0))$, because $x_0$ passed through untouched.",
        "It cannot be inverted exactly and relies on MC Dropout sampling instead."
      ],
      correctIndex: 2,
      hint: "Notice which coordinate stays identical on both the input and output sides of the coupling layer.",
      explanation:
        "Because $x_0$ passes through unchanged, the scale $s(x_0)$ and shift $t(x_0)$ networks evaluate to the exact same values in the reverse pass, allowing exact closed-form algebraic inversion in one step.",
      presetPatch: { flowLayers: 4 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q3",
      kicker: "Concept Check",
      title: "Why MSE Collapses on Quadratic Decay",
      question: "Forward quadratic-decay trajectories start with equal probability at $+1$ and $-1$, decaying near $x(1) \\approx 0$. What does a deterministic neural network trained with MSE predict for $x(0)$?",
      options: [
        "It predicts $+1$ on half of the runs and $-1$ on the remaining half.",
        "It collapses onto the invalid conditional average $x = 0$, matching neither physical origin.",
        "It outputs a bimodal RealNVP density with exact $\\log|\\det J|$ weights.",
        "It automatically recovers the deterministic Probability Flow ODE."
      ],
      correctIndex: 1,
      hint: "Ask which single number $\\hat{x}$ minimizes expected squared error $\\mathbb{E}[(\\hat{x} - x)^2]$ when $x$ equals $+1$ or $-1$ equally often.",
      explanation:
        "Minimizing squared error always targets the conditional expectation $\\mathbb{E}[x \\mid y]$. For symmetric bimodal origins $\\pm 1$, that average is $0$, an unphysical point lying halfway between the two valid roots.",
      presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q4",
      kicker: "Concept Check",
      title: "What Makes SMDP Unique",
      question: "How does Score Matching with Differentiable Physics (SMDP) differ from standard black-box image diffusion models?",
      options: [
        "SMDP merges diffusion time directly with physical process time, pairing a learned score field with the differentiable forward physics operator.",
        "SMDP discards all governing PDE and SDE equations in favor of pure pixel noise.",
        "SMDP trains strictly with categorical cross-entropy on fixed discrete grids.",
        "SMDP forces variance to zero at every reverse step so only one mode survives."
      ],
      correctIndex: 0,
      hint: "Recall what serves as the forward corrupting process in SMDP instead of adding artificial orthogonal Gaussian noise.",
      explanation:
        "Rather than introducing an artificial orthogonal diffusion clock, SMDP uses the physical decaying process itself as the forward timeline and combines score matching with differentiable physics unrolling and guidance.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q5",
      kicker: "Concept Check",
      title: "SDE vs. Probability Flow ODE",
      question: "How does the deterministic Probability Flow ODE relate mathematically to its paired Reverse-Time SDE?",
      options: [
        "It drops the learned score function completely and runs only the forward decay term.",
        "It diverges toward infinity at $t = 0$ unless sliding window steps equal $1$.",
        "It merges the $+1$ and $-1$ modes back onto the red dashed line $x = 0$.",
        "It removes the Brownian noise term and halves the score drift coefficient while matching the exact same marginal densities $p_t(x)$."
      ],
      correctIndex: 3,
      hint: "Compare the Brownian diffusion term and score factor ($1$ vs. $\\tfrac{1}{2}$) between the Reverse SDE and Probability Flow ODE.",
      explanation:
        "Setting Brownian diffusion to zero and halving the score coefficient preserves the Fokker-Planck density evolution identically, producing smooth deterministic trajectories with the exact same marginals as the stochastic SDE.",
      presetPatch: { smdpMode: "ode", windowSteps: 8, gammaPhys: 1.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-26-intro-1",
      slideId: "intro-1-inverse-hook",
      title: "Well-Posed Forward Physics vs Ill-Posed Inverse Problems",
      category: "theory",
      formula: "p(x \\mid y) = \\frac{p(y \\mid x)\\,p(x)}{\\int p(y \\mid x')\\,p(x')\\,dx'}",
      markdown:
        "Hadamard defined a problem as well-posed if a unique solution exists and depends continuously on data. While forward PDEs are typically well-posed, inverse physics problems routinely violate uniqueness (multiple causes map to the same sensor reading) and stability (tiny sensor noise amplifies wildly during inversion). Framing inversion through Bayes' theorem recovers the full posterior $p(x \\mid y)$ instead of a misleading single guess [@thuerey2021pbdl; @bishop2006prml].",
      citations: ["thuerey2021pbdl", "bishop2006prml"]
    },
    {
      id: "dd-26-intro-2",
      slideId: "intro-2-bayesian-uq",
      title: "Law of Total Variance: Epistemic vs Aleatoric Decomposition",
      category: "theory",
      formula: "\\operatorname{Var}(y \\mid x) = \\underbrace{\\operatorname{Var}_{w \\sim q}\\!\\big(\\mathbb{E}[y \\mid x, w]\\big)}_{\\text{Epistemic}} + \\underbrace{\\mathbb{E}_{w \\sim q}\\!\\big(\\operatorname{Var}(y \\mid x, w)\\big)}_{\\text{Aleatoric}}",
      markdown:
        "By the law of total variance, predictive variance splits cleanly into parameter disagreement across posterior weight draws (epistemic) plus expected observation noise variance (aleatoric). Variational inference maximizes the ELBO to approximate $p(w \\mid \\mathcal{D})$, and MC Dropout [@gal2016mcdropout] shows that running stochastic dropout at test time performs approximate variational Bayesian inference cheaply inside standard neural architectures [@thuerey2021pbdl].",
      citations: ["gal2016mcdropout", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-intro-3",
      slideId: "intro-3-realnvp-idea",
      title: "Change-of-Variables Density Tracking in Diffeomorphic Flows",
      category: "theory",
      formula: "p_X(x) = p_Z\\big(f(x)\\big)\\,\\left|\\det \\frac{\\partial f(x)}{\\partial x}\\right|, \\qquad f = f_L \\circ \\dots \\circ f_1",
      markdown:
        "When a smooth, invertible diffeomorphism $f$ maps a simple Gaussian base $z \\sim \\mathcal{N}(0, I)$ to complex target space $x = f^{-1}(z)$, probability conservation $p_X(x)\\,dx = p_Z(z)\\,dz$ requires multiplying by the Jacobian determinant $|\\det(\\partial f / \\partial x)|$. Because determinants multiply under composition, stacking $L$ invertible layers simply sums their individual log-determinants [@dinh2017realnvp].",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-26-intro-4",
      slideId: "intro-4-realnvp-coupling",
      title: "Triangular Jacobian Structure of RealNVP Affine Couplings",
      category: "architecture",
      formula: "J = \\begin{pmatrix} I_d & 0 \\\\ \\frac{\\partial x_{d+1:D}}{\\partial x_{1:d}} & \\operatorname{diag}\\!\\big(\\exp(s(x_{1:d}))\\big) \\end{pmatrix} \\implies \\log|\\det J| = \\sum_{j=d+1}^D s_j(x_{1:d})",
      markdown:
        "In RealNVP [@dinh2017realnvp], the scale network $s(\\cdot)$ and translation network $t(\\cdot)$ can be arbitrarily complex neural nets because their derivatives appear strictly in the lower-left off-diagonal block of the triangular Jacobian $J$ and never enter $\\det J$. Alternating binary masks across layers ensures every coordinate interacts nonlinearly while keeping both forward likelihood evaluation and inverse sampling exact in $O(D)$ time.",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-26-intro-5",
      slideId: "intro-5-smdp-problem",
      title: "Conditional Expectation Collapse of MSE on Multimodal Dynamics",
      category: "theory",
      formula: "\\hat{x}_{\\text{MSE}}(y) = \\arg\\min_g \\mathbb{E}\\!\\left[\\|g(y) - x\\|_2^2\\right] = \\mathbb{E}[x \\mid y] = \\frac{1}{2}(+1) + \\frac{1}{2}(-1) = 0",
      markdown:
        "In dissipative physical processes such as the quadratic-decay SDE $dx = -\\lambda_1\\operatorname{sign}(x)x^2\\,dt + \\lambda_2\\,dw$ [@thuerey2021pbdl; @holzschuh2023smdp], distinct initial modes contract into overlapping observations. Because $L^2$ regression always converges to the conditional mean $\\mathbb{E}[x \\mid y]$, any deterministic MSE predictor blurs symmetric branches into unphysical zero-density averages.",
      citations: ["thuerey2021pbdl", "holzschuh2023smdp"]
    },
    {
      id: "dd-26-intro-6",
      slideId: "intro-6-smdp-fix",
      title: "Score Matching With Differentiable Physics (SMDP) Timeline",
      category: "architecture",
      formula: "dx = \\big[f_{\\text{phys}}(x, t) - g(t)^2 \\nabla_x \\log p_t(x)\\big]\\,dt + g(t)\\,d\\bar{w}",
      markdown:
        "Anderson's reverse-time SDE theorem [@song2021] proves that any forward diffusion SDE can be inverted using the time-dependent score $\\nabla_x \\log p_t(x)$. SMDP [@holzschuh2023smdp] replaces artificial image noising with the true physical drift $f_{\\text{phys}}(x, t)$ (from 1D quadratic decay up to 2D stochastic heat equations), unifying generative sampling with differentiable physics simulation.",
      citations: ["song2021", "holzschuh2023smdp"]
    },
    {
      id: "dd-26-step-1",
      slideId: "step-1-epistemic-shrink",
      title: "Variational ELBO, Deep Ensembles & OOD Epistemic Calibration",
      category: "systems",
      formula: "\\mathcal{L}_{\\text{ELBO}}(q) = \\mathbb{E}_{q(w)}[\\log p(\\mathcal{D} \\mid w)] - D_{\\text{KL}}(q(w) \\| p(w))",
      markdown:
        "Maximizing the Evidence Lower Bound balances data log-likelihood against staying close to weight prior $p(w)$ [@bishop2006prml]. As $N \\to \\infty$ inside the data support, the likelihood dominates and posterior weight variance contracts as $O(1/N)$, shrinking epistemic $\\sigma$ while leaving aleatoric noise untouched. Outside the data support, prior diversity keeps epistemic variance honestly wide across MC Dropout [@gal2016mcdropout] and deep ensembles.",
      citations: ["bishop2006prml", "gal2016mcdropout"]
    },
    {
      id: "dd-26-bridge-2",
      slideId: "bridge-26-flow",
      title: "Expressiveness Tradeoffs: Normalizing Flows vs Variational Posteriors",
      category: "architecture",
      formula: "D_{\\text{KL}}\\big(q_\\phi(x) \\parallel p(x \\mid y)\\big) = \\mathbb{E}_{q_\\phi}[\\log q_\\phi(x) - \\log p(y \\mid x) - \\log p(x)] + \\text{const}",
      markdown:
        "Mean-field Gaussian variational inference struggles on curved or multi-peaked inverse posteriors because a factorized bell curve cannot capture nonlinear correlations. Replacing the Gaussian family with a RealNVP normalizing flow [@dinh2017realnvp] keeps exact tractable densities $\\log q_\\phi(x)$ while warping simple base draws into skewed, multimodal posterior manifolds [@thuerey2021pbdl].",
      citations: ["dinh2017realnvp", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-step-2",
      slideId: "step-2-realnvp-layers",
      title: "Why Alternating Binary Masks Are Required for Full Coupling",
      category: "theory",
      formula: "y^{(1)} = (x_0,\\; x_1 e^{s_1(x_0)} + t_1(x_0)), \\qquad y^{(2)} = (y^{(1)}_0 e^{s_2(y^{(1)}_1)} + t_2(y^{(1)}_1),\\; y^{(1)}_1)",
      markdown:
        "If two consecutive RealNVP layers freeze the exact same coordinate mask, their composition collapses into a single affine shear along the unfrozen axis, leaving the frozen axis strictly linear [@dinh2017realnvp]. Swapping the mask at every layer couples every coordinate to every other coordinate within two layers, and stacking four or more layers produces rich, fold-free diffeomorphisms with exact machine-precision round-trip inversion.",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-26-bridge-3",
      slideId: "bridge-26-smdp",
      title: "Denoising Score Matching & Bifurcation Near x = 0",
      category: "theory",
      formula: "s_\\theta(x_t, t) \\approx \\nabla_{x_t} \\log p_t(x_t) = \\mathbb{E}_{x_0 \\mid x_t}\\!\\left[\\nabla_{x_t} \\log p(x_t \\mid x_0)\\right]",
      markdown:
        "Near $t = 1$ in the quadratic-decay SDE, trajectories from $+1$ and $-1$ overlap around $x = 0$, creating a delicate bifurcation where the true score $\\nabla_x \\log p_t(x)$ points sharply outward away from the empty middle toward both modes [@holzschuh2023smdp; @song2021]. Accurate score estimation in this neck region determines whether reverse paths split cleanly `50/50` onto $+1$ and $-1$.",
      citations: ["holzschuh2023smdp", "song2021"]
    },
    {
      id: "dd-26-step-3",
      slideId: "step-3-smdp-sde",
      title: "Sliding-Window Differentiable Physics Unrolling & Residual Guidance",
      category: "systems",
      formula: "\\tilde{s}_\\theta(x_t, t) = s_\\theta(x_t, t) - \\gamma \\nabla_{x_t} \\left\\|\\mathcal{P}_{t \\to 1}(x_t) - y_{\\text{obs}}\\right\\|_2^2",
      markdown:
        "Single-step score matching can accumulate discretization drift over long physical rollouts. SMDP [@holzschuh2023smdp] unrolls multi-step sliding windows through the differentiable forward simulator during training so the score network corrects compounding solver errors, and pairs it at inference with differentiable physics guidance $\\gamma$ to steer trajectories onto exact physical roots [@thuerey2021pbdl].",
      citations: ["holzschuh2023smdp", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-step-4",
      slideId: "step-4-smdp-ode",
      title: "Fokker-Planck Equivalence of Reverse SDE & Probability Flow ODE",
      category: "theory",
      formula: "\\frac{\\partial p_t}{\\partial t} = -\\nabla \\cdot \\left[\\left(f - \\frac{1}{2}g^2 \\nabla \\log p_t\\right) p_t\\right]",
      markdown:
        "Writing the Fokker-Planck PDE of a forward diffusion SDE as a pure continuity equation moves the second-order diffusion term $\\frac{1}{2}g^2 \\Delta p_t$ inside the divergence as $-\\nabla\\cdot(\\frac{1}{2}g^2 \\nabla\\log p_t \\cdot p_t)$ [@song2021]. The resulting deterministic velocity field defines the Probability Flow ODE, which halves the score factor relative to the Reverse SDE while generating smooth trajectories with exact instantaneous change-of-variables likelihoods [@holzschuh2023smdp].",
      citations: ["song2021", "holzschuh2023smdp"]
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
      lastKey: "",
      lastStage: ""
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
    const stage =
      state.mode === "sandbox"
        ? String(state.params.viewStage ?? "all")
        : String(state.canvasStage ?? "bayes");
    if (stage === "bayes") {
      const pad = safe.w < 440 || safe.h < 340 ? 8 : 14;
      const box = toSafeRect({ x: safe.x + pad, y: safe.y + pad, w: Math.max(120, safe.w - pad * 2), h: Math.max(120, safe.h - pad * 2) }, safe);
      const bPlot = getBayesPlotBox(box);
      const px = bPlot.px0 + ((state.sim.queryX + 1.1) / 2.2) * bPlot.pw;
      return [{ id: "query-x", x: px, y: bPlot.py0 + bPlot.ph * 0.5, radius: 11, label: `x_q=${state.sim.queryX.toFixed(2)}` }];
    }
    return [];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab26Sim) {
    if (handleId === "query-x") {
      const pad = ctx.safe.w < 440 || ctx.safe.h < 340 ? 8 : 14;
      const box = toSafeRect({ x: ctx.safe.x + pad, y: ctx.safe.y + pad, w: Math.max(120, ctx.safe.w - pad * 2), h: Math.max(120, ctx.safe.h - pad * 2) }, ctx.safe);
      const bPlot = getBayesPlotBox(box);
      const frac = clamp((ctx.x - bPlot.px0) / bPlot.pw, 0, 1);
      sim.queryX = clamp(frac * 2.2 - 1.1, -1.0, 1.0);
      sim.lastKey = "";
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab26Sim>) {
    ensureSim26(state.sim, state.params);
    const stage =
      state.mode === "sandbox"
        ? String(state.params.viewStage ?? "all")
        : String(state.canvasStage ?? "bayes");
    state.sim.lastStage = stage;
    const pad = safe.w < 440 || safe.h < 340 ? 8 : 14;

    if (stage === "bayes") {
      const panelBox = toSafeRect(
        { x: safe.x + pad, y: safe.y + pad, w: Math.max(120, safe.w - pad * 2), h: Math.max(120, safe.h - pad * 2) },
        safe
      );
      drawBayesPanel(ctx, panelBox, state.sim.bayes, state.sim.queryX);
      for (const h of this.getHandles?.(safe, state) ?? []) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue,
          bounds: panelBox
        });
      }
      if (safe.h >= 340) {
        drawBadge(
          ctx,
          safe.w < 400 ? "Drag x_q into OOD gap" : "Drag purple handle into empty OOD gap",
          safe.x + safe.w * 0.5,
          safe.y + safe.h - 22,
          PALETTE.purple,
          { bounds: safe }
        );
      }
    } else if (stage === "flow") {
      drawRealNvpPanel(
        ctx,
        toSafeRect({ x: safe.x + pad, y: safe.y + pad, w: Math.max(120, safe.w - pad * 2), h: Math.max(120, safe.h - pad * 2) }, safe),
        state.sim,
        Math.round(Number(state.params.flowLayers ?? 1))
      );
    } else if (stage === "smdp") {
      drawSmdpPanel(
        ctx,
        toSafeRect({ x: safe.x + pad, y: safe.y + pad, w: Math.max(120, safe.w - pad * 2), h: Math.max(120, safe.h - pad * 2) }, safe),
        state.sim.smdp,
        String(state.params.smdpMode ?? "ode")
      );
    } else {
      const p = computeResponsiveTwoPanels(safe, true, true, { pad, gap: pad, leftFrac: 0.5 });
      drawRealNvpPanel(ctx, toSafeRect(p.left, safe), state.sim, Math.round(Number(state.params.flowLayers ?? 1)));
      drawSmdpPanel(ctx, toSafeRect(p.right, safe), state.sim.smdp, String(state.params.smdpMode ?? "ode"));
    }
  },
  Inspector: Lab26Inspector
};
