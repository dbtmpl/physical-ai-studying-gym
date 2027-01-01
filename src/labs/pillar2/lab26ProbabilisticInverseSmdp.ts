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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Bayesian, Flows & SMDP",
      body: "Inferring the hidden load bending an airplane wing from a few noisy strain gauges runs physical causality backward. In this lab, you will explore why a single deterministic guess fails on inverse physics, how to separate sensor noise from missing data, how invertible flows warp complex posteriors, and how reversing physical time recovers multiple valid pasts.",
      callout: "Separate epistemic from aleatoric uncertainty with Bayesian inference, warp exact densities using RealNVP affine couplings, and reverse quadratic-decay physics with Score Matching + Differentiable Physics (SMDP).",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-inverse-hook",
      kicker: "Inverse Ambiguity",
      title: "Why Inverse Physics Demands Honest Uncertainty and Distributions",
      body: "Forward physics maps a known cause cleanly to one outcome. **Probabilistic inverse physics** instead seeks the full posterior distribution $p(x \\mid y) = p(y \\mid x)p(x) / p(y)$ over every hidden cause $x$ consistent with sparse, noisy readings $y$.\n\nLook at the beam plot on screen right now. Blue dots mark sparse noisy readings gathered only on the left span `[-0.8, 0.35]`, the dashed black curve is true physics, solid blue is predicted mean $\\mu(x)$, and the purple handle marks query point $x_q$ sitting out in the empty right-hand gap. Next, we split that error fan into two completely different kinds of uncertainty.",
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
      body: "Slide 1 placed query probe $x_q$ in the empty right-hand **out-of-distribution (OOD)** zone past $x = 0.35$ with zero measurements. Why do two distinct uncertainty bands appear in orange and purple on screen? By the **Law of Total Variance**, total predictive uncertainty splits cleanly into two parts:\n\n$\\operatorname{Var}(y \\mid x) = \\operatorname{Var}_{w \\sim q}(\\mathbb{E}[y \\mid x, w]) + \\mathbb{E}_{w \\sim q}(\\operatorname{Var}(y \\mid x, w))$\n\nThe inner orange ribbon is **aleatoric uncertainty**: irreducible random jitter baked into the sensor hardware. Collecting a million more readings never shrinks it. The outer purple fan is **epistemic uncertainty**: model ignorance from limited data, which shrinks where sensors exist and flares wide in empty OOD gaps.\n\nVariational Bayesian networks fit weight distribution $q(w)$ against prior $p(w)$ by maximizing $\\mathcal{L}_{\\text{ELBO}} = \\mathbb{E}_{q(w)}[\\log p(\\mathcal{D} \\mid w)] - D_{\\text{KL}}(q(w) \\parallel p(w))$ (approximated cheaply via **MC Dropout** or **deep ensembles**). Without this split, engineers confuse hardware noise with missing data. Next, we move beyond symmetric Gaussian error bars to curved, non-Gaussian posteriors.",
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
      body: "Slide 2 wrapped symmetric Gaussian error bars around a single mean curve $\\mu(x)$. Real inverse posteriors, however, are often banana-shaped or skewed, where symmetric ellipses spill into impossible states.\n\nThink of stretching a rubber sheet painted with a simple Gaussian cloud $z \\sim \\mathcal{N}(0, I)$ into a curved target shape $x = f^{-1}(z)$ without ever tearing or folding the rubber over itself. That smooth, invertible map is a **normalizing flow**, such as **RealNVP (Real-valued Non-Volume-Preserving)**.\n\nLook at the canvas right now: blue ($z_0 \\ge 0$) and orange ($z_0 < 0$) particles ride a purple coordinate grid that bends smoothly with zero self-intersections. Wherever the rubber stretches by factor $|\\det(\\partial f/\\partial x)|$, probability density thins out by the exact same factor, giving the **change-of-variables** law:\n\n$\\log p_X(x) = \\log p_Z(f(x)) + \\log \\left|\\det\\frac{\\partial f}{\\partial x}\\right|$\n\nGut-check a rigid rotation with unit volume ($|\\det J| = 1$): $\\log(1) = 0$, so density stays unchanged. Next, we see how RealNVP evaluates that determinant in linear time.",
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
      body: "Slide 3 scored exact flow log-likelihoods via $\\log |\\det J|$. Computing a dense $D \\times D$ determinant directly, however, costs $O(D^3)$ operations, which blows up on high-dimensional physics fields.\n\nRealNVP sidesteps that cubic wall with a clever split called an **affine coupling layer**. Freeze half of the coordinates untouched ($x_0$), and scale-and-shift the other half using neural networks $s(x_0)$ and $t(x_0)$: $x_1 = x_1' \\exp(s(x_0)) + t(x_0)$.\n\nWhy does freezing $x_0$ unlock magic? First, inversion takes one simple line: $x_1' = (x_1 - t(x_0))\\exp(-s(x_0))$, with zero root-finding. Second, the Jacobian matrix is strictly triangular, so its log-determinant collapses to the diagonal sum $\\log|\\det J| = \\sum_j s_j(x_0)$ in $O(D)$ time! On screen, stacking `4` alternating layers swaps which axis freezes so both directions curve smoothly. Next, we tackle dynamic inverse problems where forward decay erases where a trajectory began.",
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
      body: "Slides 3 and 4 warped static 2D densities with RealNVP. Now watch a time-dependent inverse dynamics puzzle. Faint gray **forward paths** start equally at two valid origins, $x(0) = +1$ or $x(0) = -1$, and shrink toward $x(1) \\approx 0$ under the noisy quadratic-decay **Stochastic Differential Equation (SDE)**:\n\n$dx = -\\lambda_1 \\operatorname{sign}(x) x^2\\,dt + \\lambda_2\\,dw$\n\nHere $\\lambda_1 = 7$ sets nonlinear damping and $\\lambda_2 = 0.03$ scales Brownian kicks $dw$. By $t = 1$ on the right edge, both branches merge near zero, making recovery of $x(0)$ from $x(1) \\approx 0$ **ill-posed**.\n\nNow watch what happens if you train a naive deterministic neural network with **Mean Squared Error (MSE)**. Because $L^2$ loss always minimizes error by outputting the average of all valid answers, $\\hat{x}_{\\text{MSE}} = \\mathbb{E}[x(0) \\mid x(1)] = \\tfrac{1}{2}(+1) + \\tfrac{1}{2}(-1) = 0$. The network predicts the red dashed line $x = 0$, a pure **loss-averaging artifact** matching neither physical origin! Next, we reverse physical time probabilistically to recover both roots.",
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
      body: "Slide 5 showed deterministic MSE collapsing onto $x = 0$. **Score Matching with Differentiable Physics (SMDP)** solves this by merging generative diffusion time directly with real physical time. It treats the decaying forward SDE as the corrupting timeline, learns the time-dependent **score** $\\nabla_x \\log p_t(x)$ (pointing uphill toward higher probability), and integrates the **Reverse-Time SDE** backward from $t = 1$ to $t = 0$:\n\n$dx = -[\\lambda_1 \\operatorname{sign}(x) x^2 - \\lambda_2^2 \\nabla_x \\log p_t(x)]\\,dt + \\lambda_2\\,dw$\n\nFollow the green reverse-time arrow on screen: blue ($+1$) and orange ($-1$) paths split cleanly back onto both true physical roots! **Sliding Window Steps** unroll multiple steps through differentiable physics during training to cut drift, while **Physics Guidance** $\\gamma$ nudges paths toward observed endpoints. Deleting Brownian noise $\\lambda_2\\,dw$ and halving the score factor to $\\tfrac{1}{2}\\lambda_2^2$ yields the paired deterministic **Probability Flow ODE** with identical marginals $p_t(x)$. Next, you will test all three probabilistic inverse frameworks directly.",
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
      body: "On screen right now, only six noisy readings exist across the supported interval `[-0.8, 0.35]`. Query probe $x_q = -0.20$ sits inside that region, with inner orange marking aleatoric sensor jitter and outer purple marking epistemic model ignorance.\n\nA hardware engineer inspects this plot and claims that gathering dense measurements across `[-0.8, 0.35]` will collapse *both* uncertainty bands toward zero everywhere along the beam.\n\nFalsify that claim by driving in-distribution epistemic uncertainty cleanly below `0.15` while observing how orange aleatoric jitter behaves, then drag probe $x_q$ rightward past `0.35` into the empty OOD gap to check whether left-side data shrinks blind-spot uncertainty.",
      tryPrompt: "Falsify the claim that dense left-side data eliminates all uncertainty by driving in-distribution epistemic spread below 0.15 while checking aleatoric jitter and the OOD gap.",
      presetPatch: { nData: 6, noiseSigma: 0.1, queryX: -0.2 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      visibleControls: ["nData", "noiseSigma"],
      goal: {
        prompt: "Reach a data-rich in-distribution regime where epistemic spread at x_q drops below 0.15 so you can contrast it against aleatoric noise and OOD spread",
        hint: "In the Law of Total Variance, which uncertainty component contracts as $O(1/N)$ when training sample count $N$ grows inside `[-0.8, 0.35]`, and what must stay modest so sensor noise does not mask that contraction?",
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
        "You just refuted the claim that more data eliminates all uncertainty. Dense observations inside `[-0.8, 0.35]` concentrate the weight posterior $q(w)$ in the ELBO, shrinking purple epistemic spread below `0.15` at rate $O(1/\\sqrt{N})$.\n\nMeanwhile, inner orange aleatoric jitter stays pinned at the physical sensor noise floor, and the empty OOD gap past `0.35` falls back to prior diversity. The engineering takeaway is actionable: buy better sensors to lower aleatoric error, collect targeted new data in empty regimes to lower epistemic error.",
      takeaway: "More data shrinks in-distribution epistemic ignorance at $O(1/\\sqrt{N})$ without removing irreducible aleatoric sensor noise or untested OOD blind spots.",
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
          body: "Step 1 wrapped symmetric Gaussian error bars around a single mean curve $\\mu(x)$. Whenever an inverse physics posterior is curved or skewed, Gaussian bands spill into invalid regions. **RealNVP** builds flexible non-Gaussian densities from invertible **affine coupling layers**: $x_1 = x_1' \\exp(s(x_0)) + t(x_0)$ with $x_0$ held fixed.\n\nHolding $x_0$ fixed makes inversion exact in one algebraic line and forces a triangular Jacobian whose exact log-determinant is $\\log|\\det J| = \\sum s_l$ in $O(D)$ instead of $O(D^3)$. Next, test whether one expressive affine layer is already enough to warp both coordinates freely, or why alternating layer stacks are essential.",
          callout: "Watch blue and orange particle halves plus the purple coordinate grid bend continuously without folding over themselves.",
          presetPatch: { flowLayers: 1 },
          canvasStage: "flow",
          hudIndices: [2],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, a single RealNVP affine coupling layer acts on the 2D Gaussian cloud. Look closely at the purple coordinate mesh: particles shear vertically, yet every vertical grid line stays rigidly straight because $x_0$ passed through untouched.\n\nA student argues that one coupling layer is already enough to warp *both* axes of a 2D distribution freely as long as $s(x_0)$ and $t(x_0)$ are deep neural networks.\n\nFalsify that claim by composing the full alternating coupling stack until both axes bend smoothly with zero grid folding, observe the exact mean $\\log|\\det J|$ in the HUD, and answer the Concept Check.",
      tryPrompt: "Falsify the single-layer expressivity claim by building the full alternating RealNVP stack so both axes curve smoothly without folding, then answer the Concept Check.",
      presetPatch: { flowLayers: 1 },
      canvasStage: "flow",
      hudIndices: [2],
      visibleControls: ["flowLayers"],
      goal: {
        prompt: "Compose a complete alternating RealNVP coupling stack that curves both coordinate axes smoothly with zero grid folding",
        hint: "If a single coupling layer leaves its frozen coordinate $x_0$ strictly linear, how many alternating masked layers are needed to unlock full two-axis curvature on this 4-layer stack?",
        check: (_sim, p) => Math.round(Number(p.flowLayers)) === 4,
        progressText: (_sim, p) => `Active coupling depth: ${Math.round(Number(p.flowLayers))} / 4 layers`
      },
      microCheck: {
        question: "A colleague argues that using deep nonlinear networks for $s(x_0)$ and $t(x_0)$ inside a RealNVP affine coupling layer must force an $O(D^3)$ Jacobian determinant computation because $\\partial s/\\partial x_0$ and $\\partial t/\\partial x_0$ are dense matrices. What is the flaw in their argument?",
        options: [
          "Because $x_0$ passes through unchanged, $\\partial s/\\partial x_0$ and $\\partial t/\\partial x_0$ sit strictly in the lower-left off-diagonal block of a triangular Jacobian and never enter $\\det J$, leaving $\\log|\\det J| = \\sum_j s_j(x_0)$ in $O(D)$ time.",
          "RealNVP drops the Jacobian volume-change determinant completely whenever $s$ and $t$ are neural networks.",
          "RealNVP requires $s(x_0)$ and $t(x_0)$ to be linear functions with zero second derivatives.",
          "Alternating masks cancel $\\log|\\det J|$ to zero across every pair of layers."
        ],
        correctIndex: 0,
        hint: "In a $2\\times 2$ block lower-triangular matrix $\\begin{pmatrix} I & 0 \\\\ C & D \\end{pmatrix}$, does the dense off-diagonal block $C$ affect the determinant $\\det(I)\\det(D)$?",
        explanation:
          "The determinant of any block-triangular matrix equals the product of its diagonal blocks regardless of how complex the off-diagonal block $C = \\partial x_1/\\partial x_0$ is. Thus $s$ and $t$ can be arbitrarily expressive neural networks while $\\log|\\det J| = \\sum_j s_j(x_0)$ stays exact in $O(D)$."
      },
      whyExplanation:
        "You just refuted the single-layer expressivity claim. Keeping $x_0$ frozen in layer `1` leaves vertical lines straight no matter how deep $s$ and $t$ are. Alternating which coordinate freezes across all four layers couples both axes into a smooth fold-free bijection while keeping exact inversion and $O(D)$ triangular determinants.\n\nThe tradeoff is depth versus capacity: restricting each layer to triangular shear means flows need deeper stacks than unconstrained networks to model complex high-dimensional manifolds.",
      takeaway: "Alternating RealNVP affine coupling masks bend both axes into exact bijections with $O(D)$ triangular determinants, trading extra layer depth for tractable exact likelihoods.",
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
          body: "Step 2 warped static 2D densities with RealNVP. Now we enter the time-dependent quadratic-decay inverse puzzle from Slide 5: faint gray forward paths start equally at $x(0) = +1$ and $x(0) = -1$ and shrink tightly toward $x(1) \\approx 0$, making deterministic MSE collapse onto the invalid red dashed mean $x = 0$.\n\n**SMDP** reverses physical time directly from $t = 1$ back to $t = 0$ (green arrow) by pairing a learned score field $\\nabla_x \\log p_t(x)$ with differentiable forward physics through **Sliding Window Steps** and **Physics Guidance** $\\gamma$. Next, test whether shallow single-step score matching is enough to recover both true $\\pm 1$ origins.",
          callout: "Follow the reverse-time arrow from $t = 1$ (obs $\\approx 0$) back to the bimodal $\\pm 1$ roots at $t = 0$.",
          presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.2 },
          canvasStage: "smdp",
          hudIndices: [3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the baseline uses a shallow `2`-step sliding window and weak physics guidance ($\\gamma = 0.2$), leaving reversed trajectories stalled well short of the true $\\pm 1$ roots at $t = 0$.\n\nA colleague claims that short-horizon score matching with faint physics guidance is already sufficient to invert quadratic decay accurately.\n\nFalsify that claim under stochastic **Reverse SDE** sampling by finding a sliding-window and physics-guidance regime where both blue ($+1$) and orange ($-1$) branches recover the true bimodal origins sharply (`|x(0)|` approaching `1.0`).",
      tryPrompt: "Falsify the shallow-unrolling claim by finding a stochastic Reverse SDE, sliding-window, and physics-guidance regime that recovers both ±1 roots sharply.",
      presetPatch: { smdpMode: "ode", windowSteps: 2, gammaPhys: 0.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      visibleControls: ["smdpMode", "windowSteps", "gammaPhys"],
      goal: {
        prompt: "Recover clean bimodal ±1 origins (`|x(0)|` near 1.0) using stochastic Reverse SDE with deeper unrolling and physics guidance",
        hint: "When shallow unrolling and weak guidance leave reversed paths short of $\\pm 1$, which sampler mode activates stochastic Brownian reversal and how do deeper sliding windows and stronger residual guidance $\\gamma$ shrink endpoint residual?",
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
        "You just reversed an ill-posed physical decay SDE onto both valid origins without MSE collapse. Unrolling deeper sliding windows through differentiable forward physics corrects compounding discretization drift near the ambiguous $x = 0$ neck, while residual guidance $-\\gamma\\nabla\\|\\mathcal{P}_{t\\to 1}(x_t) - y_{\\text{obs}}\\|^2$ steers trajectories cleanly onto $\\pm 1$.\n\nThe systems tradeoff is backpropagation cost: deeper unrolling windows raise GPU memory and can trigger exploding gradients through stiff nonlinear PDEs if pushed too far.",
      takeaway: "SMDP combines learned score fields with multi-step differentiable physics unrolling and guidance to invert bimodal decay onto true roots, trading unroll compute for trajectory fidelity.",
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
      body: "In Step 3, stochastic **Reverse SDE** integration recovered both $+1$ and $-1$ roots cleanly, with visible Brownian jitter $\\lambda_2\\,dw$ along each trajectory.\n\nAn engineer claims that removing Brownian randomness must either collapse deterministic trajectories back onto the invalid MSE average $x = 0$, or else can be done simply by dropping $\\lambda_2\\,dw$ while keeping the exact same full score drift coefficient $\\lambda_2^2$.\n\nTest the paired deterministic **Probability Flow ODE** while preserving sharp bimodal $\\pm 1$ root recovery (`|x(0)| >= 0.88`), then pinpoint the exact mathematical factor in the Concept Check.",
      tryPrompt: "Test whether deterministic Probability Flow streamlines preserve sharp bimodal ±1 recovery without Brownian jitter, then answer the Concept Check.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      visibleControls: ["smdpMode", "gammaPhys"],
      goal: {
        prompt: "Verify that deterministic Probability Flow ODE streamlines preserve sharp ±1 bimodal root recovery without Brownian jitter",
        hint: "When switching away from stochastic Brownian steps to deterministic streamlines, what level of physics guidance keeps the smooth ODE trajectories converging cleanly onto $\\pm 1$ at $t = 0$?",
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
        "You just refuted both parts of the engineer's claim. Rewriting the Fokker-Planck diffusion term $\\tfrac{1}{2}\\lambda_2^2\\partial_{xx}p_t$ as a continuity drift $\\partial_x(\\tfrac{1}{2}\\lambda_2^2 p_t \\partial_x\\log p_t)$ shows that deleting Brownian noise requires halving the score coefficient from $\\lambda_2^2$ to $\\tfrac{1}{2}\\lambda_2^2$ so deterministic streamlines preserve the exact same bimodal marginal $p_t(x)$ with zero jitter.\n\nThe practical tradeoff is error correction: stochastic Reverse SDE noise can wash out minor score-approximation errors during sampling, whereas deterministic ODEs enable faster adaptive solvers and exact log-likelihoods.",
      takeaway: "Halving the score drift when deleting Brownian noise yields a deterministic Probability Flow ODE sharing the exact marginals of the Reverse SDE.",
      formalization: {
        label: "Probability Flow ODE",
        formula: "dx = -\\!\\left[\\lambda_1 \\operatorname{sign}(x) x^2 - \\tfrac{1}{2}\\lambda_2^2 \\nabla_x \\log p_t(x)\\right] dt",
        note: "Half the score drift compensates exactly for removing diffusion noise variance.",
        citations: ["holzschuh2023smdp"]
      },
      microCheck: {
        question: "Suppose an engineer removes the Brownian noise term $\\lambda_2\\,dw$ from the Reverse-Time SDE to make sampling deterministic, but *forgets* to halve the score drift coefficient from $\\lambda_2^2$ to $\\tfrac{1}{2}\\lambda_2^2$. How does the resulting ODE distort the marginal distribution $p_t(x)$?",
        options: [
          "It leaves $p_t(x)$ completely unchanged because Brownian noise has zero mean.",
          "Keeping the full score factor $\\lambda_2^2$ without Brownian spreading over-concentrates trajectories uphill toward high-density modes, sharpening $p_t(x)$ too narrowly instead of matching the true marginal.",
          "Keeping the full score factor forces both $+1$ and $-1$ modes to collapse back onto the MSE average $x = 0$.",
          "It reverses the sign of quadratic decay $\\lambda_1$ so trajectories diverge to infinity."
        ],
        correctIndex: 1,
        hint: "In the Reverse SDE, the extra $\\tfrac{1}{2}\\lambda_2^2 \\nabla\\log p_t$ inward pull balances the outward spreading of Brownian noise $\\lambda_2\\,dw$; what happens if you keep that extra pull after deleting the outward noise?",
        explanation:
          "In the Reverse SDE, half of the score pull ($\\tfrac{1}{2}\\lambda_2^2\\nabla\\log p_t$) builds the exact probability flow while the other half counteracts the spreading variance of Brownian noise $\\lambda_2\\,dw$. Deleting $\\lambda_2\\,dw$ without removing that second half leaves an uncompensated inward pull that over-sharpens modes and breaks marginal equivalence."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab26-q1",
      kicker: "Concept Check",
      title: "Epistemic vs Aleatoric Scaling With More Sensors",
      question: "Inside the instrumented interval `[-0.8, 0.35]`, an engineer increases the number of identical noisy strain gauges from $N = 8$ to $N = 32$ (`4x` more data) while keeping the same sensor hardware ($\\sigma_{\\text{noise}} = 0.12$). How do epistemic standard deviation inside `[-0.8, 0.35]`, aleatoric standard deviation, and OOD epistemic uncertainty at $x_q = 0.72$ each respond?",
      options: [
        "All three uncertainties shrink by roughly a factor of `2x`.",
        "In-distribution epistemic spread shrinks roughly `2x` ($\\propto 1/\\sqrt{N}$), aleatoric spread stays fixed at the `0.12` hardware floor, and OOD epistemic spread at $x_q = 0.72$ remains wide.",
        "Aleatoric spread drops by `4x` to `0.03` while epistemic spread stays unchanged.",
        "Epistemic spread at $x_q = 0.72$ collapses to zero because `32` left-side points pin down the global polynomial uniquely."
      ],
      correctIndex: 1,
      hint: "How does posterior parameter spread scale with $N$ inside the data support, what sets irreducible sensor variance, and do new points in `[-0.8, 0.35]` observe the gap at $x_q = 0.72$?",
      explanation:
        "Quadrupling sample count $N$ inside `[-0.8, 0.35]` shrinks posterior parameter standard deviation (epistemic uncertainty) by roughly $\\sqrt{4} = 2\\times$ there. Hardware noise (aleatoric $\\sigma = 0.12$) never shrinks with $N$, and unobserved OOD regions still fall back on broad prior uncertainty.",
      presetPatch: { nData: 28, noiseSigma: 0.12, queryX: 0.72 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q2",
      kicker: "Concept Check",
      title: "Concrete Numerical RealNVP Inversion & Log-Determinant",
      question: "A 2D RealNVP affine coupling layer keeps $x_0 = z_0$ fixed and maps $x_1 = z_1 \\exp(s(z_0)) + t(z_0)$. At an observed point $(x_0, x_1) = (1.0, 7.0)$, the networks output $s(1.0) = \\ln 2$ and $t(1.0) = 3.0$. What are the exact inverted base coordinate $z_1$ and the layer's forward log-determinant $\\log|\\det(\\partial x/\\partial z)|$?",
      options: [
        "$z_1 = 2.0$ and $\\log|\\det J| = 3.0$.",
        "$z_1 = 8.0$ and $\\log|\\det J| = -\\ln 2$.",
        "$z_1 = (7.0 - 3.0) / 2 = 2.0$ and $\\log|\\det J| = s(1.0) = \\ln 2$.",
        "$z_1$ cannot be computed in closed form because $s$ and $t$ are nonlinear neural networks."
      ],
      correctIndex: 2,
      hint: "Since $z_0 = x_0 = 1.0$ is already known, plug $s(1.0) = \\ln 2$ (so $e^s = 2$) and $t(1.0) = 3.0$ directly into $z_1 = (x_1 - t(x_0))e^{-s(x_0)}$ and recall which term gives $\\log|\\det J|$?",
      explanation:
        "Because $z_0 = x_0 = 1.0$, we immediately evaluate $e^{s(1.0)} = 2$ and $t(1.0) = 3.0$, giving $z_1 = (7.0 - 3.0)/2 = 2.0$ in one step. The triangular Jacobian has diagonal $(1, e^{s(1.0)})$, so $\\log|\\det J| = s(1.0) = \\ln 2$ (shifting by $t$ changes volume by zero).",
      presetPatch: { flowLayers: 4 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q3",
      kicker: "Concept Check",
      title: "Asymmetric Bimodal Collapse Under MSE Loss",
      question: "Suppose an inverse decay process starts at $x(0) = +1$ with `75%` probability and at $x(0) = -1$ with `25%` probability, both decaying to $x(1) \\approx 0$. What single value does an optimal deterministic network trained with Mean Squared Error predict for $x(0)$, and why is it physically invalid?",
      options: [
        "It predicts $+1.0$ because $+1$ is the higher-probability mode.",
        "It predicts the conditional expectation $0.75(+1) + 0.25(-1) = +0.50$, an unphysical point with zero true prior density sitting between both valid origins.",
        "It outputs $+1$ on `75%` of test queries and $-1$ on `25%` of test queries.",
        "It predicts $0.0$ regardless of the mode probabilities."
      ],
      correctIndex: 1,
      hint: "Which single number $\\hat{x}$ minimizes $\\mathbb{E}[(\\hat{x} - x)^2] = 0.75(\\hat{x} - 1)^2 + 0.25(\\hat{x} + 1)^2$?",
      explanation:
        "Setting $\\frac{d}{d\\hat{x}}[0.75(\\hat{x} - 1)^2 + 0.25(\\hat{x} + 1)^2] = 0$ gives $\\hat{x} = \\mathbb{E}[x \\mid y] = +0.50$. Even when modes are unequal, MSE still blurs distinct physical roots into an impossible intermediate value unless replaced by a probabilistic or score-based generator.",
      presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q4",
      kicker: "Concept Check",
      title: "Why SMDP Merges Diffusion Time With Physical Time",
      question: "How does Score Matching with Differentiable Physics (SMDP) differ architecturally from running a standard black-box image diffusion model on physics snapshots?",
      options: [
        "SMDP treats the decaying physical SDE itself as the forward timeline and pairs the learned score with multi-step differentiable physics unrolling and residual guidance.",
        "SMDP replaces score matching with RealNVP affine coupling layers so no reverse SDE integration is needed.",
        "SMDP requires training with pure MSE loss across single timesteps without unrolling.",
        "SMDP removes the forward physical drift $-\\lambda_1\\operatorname{sign}(x)x^2$ so all trajectories follow pure isotropic Gaussian noise."
      ],
      correctIndex: 0,
      hint: "Instead of adding an artificial orthogonal noise clock on top of a frozen physics snapshot, what process drives the forward timeline from $t = 0$ to $t = 1$ in SMDP?",
      explanation:
        "Rather than decoupling generation from PDE evolution via an artificial noising schedule, SMDP embeds the true physical drift directly into the forward/reverse SDE timeline and differentiates through multi-step physics windows to keep generated histories physically consistent.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q5",
      kicker: "Concept Check",
      title: "Choosing Between Reverse SDE and Probability Flow ODE",
      question: "Both the SMDP Reverse-Time SDE and its paired Probability Flow ODE match the exact same theoretical marginals $p_t(x)$. What is the practical systems tradeoff when choosing between them at inference time?",
      options: [
        "The Reverse SDE can only recover one mode ($+1$), whereas the Probability Flow ODE recovers both $\\pm 1$ modes.",
        "The Probability Flow ODE requires `10x` more Brownian noise steps than the Reverse SDE.",
        "The Reverse SDE yields exact instantaneous log-likelihoods without divergence estimation, whereas the ODE cannot compute likelihoods.",
        "The Probability Flow ODE enables smooth deterministic trajectories, adaptive higher-order solvers, and exact continuous log-likelihoods, whereas the Reverse SDE's Langevin-like noise can help wash out minor score-approximation errors."
      ],
      correctIndex: 3,
      hint: "Compare deterministic adaptive ODE integration (and exact invertibility) against stochastic noise injection when the learned score $s_\\theta$ is slightly imperfect?",
      explanation:
        "Deterministic Probability Flow ODEs allow fast adaptive solvers (e.g., RK45) and exact continuous-normalizing-flow likelihood evaluation via the instantaneous change of variables. Conversely, stochastic Reverse SDE sampling injects noise at each step that can act like Langevin correction when the learned score has small errors.",
      presetPatch: { smdpMode: "ode", windowSteps: 8, gammaPhys: 1.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-26-intro-1",
      slideIds: ["intro-0-overview", "intro-1-inverse-hook"],
      title: "Hadamard Ill-Posedness & Bayesian Regularization of Inverse PDEs",
      category: "theory",
      formula: "p(x \\mid y) = \\frac{p(y \\mid x)\\,p(x)}{\\int p(y \\mid x')\\,p(x')\\,dx'}",
      markdown:
        "Hadamard defined a mathematical problem as well-posed if a solution exists, is unique, and depends continuously on measurements. Forward dissipative PDEs (heat diffusion, viscous decay) smooth out high-frequency detail, so inverting them breaks uniqueness (multiple initial conditions match within sensor noise) and stability (tiny measurement errors blow up exponentially backward in time). Framing inversion via Bayes' theorem [@thuerey2021pbdl; @bishop2006prml] replaces a brittle point estimate with the full posterior distribution $p(x \\mid y)$ conditioned on physical priors.",
      citations: ["thuerey2021pbdl", "bishop2006prml"]
    },
    {
      id: "dd-26-intro-2",
      slideId: "intro-2-bayesian-uq",
      title: "Law of Total Variance, MC Dropout Calibration & Deep Ensemble Tradeoffs",
      category: "theory",
      formula: "\\operatorname{Var}(y \\mid x) = \\underbrace{\\operatorname{Var}_{w \\sim q}\\!\\big(\\mathbb{E}[y \\mid x, w]\\big)}_{\\text{Epistemic}} + \\underbrace{\\mathbb{E}_{w \\sim q}\\!\\big(\\operatorname{Var}(y \\mid x, w)\\big)}_{\\text{Aleatoric}}",
      markdown:
        "By the law of total variance, predictive variance decomposes cleanly into posterior parameter disagreement (epistemic) plus expected observation variance (aleatoric). Gal and Ghahramani [@gal2016mcdropout] showed that stochastic dropout at test time performs approximate variational inference under a spike-and-slab weight posterior. Systems caveat: MC Dropout often underestimates OOD epistemic spread on smooth ReLU networks compared to independently initialized **deep ensembles**, which pay $M\\times$ training/inference compute for superior OOD calibration [@thuerey2021pbdl].",
      citations: ["gal2016mcdropout", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-intro-3",
      slideId: "intro-3-realnvp-idea",
      title: "Diffeomorphic Topology Preservation & Multimodality Limits of Flows",
      category: "theory",
      formula: "p_X(x) = p_Z\\big(f(x)\\big)\\,\\left|\\det \\frac{\\partial f(x)}{\\partial x}\\right|, \\qquad \\log p_X(x) = \\log p_Z(f(x)) + \\sum_{\\ell=1}^L \\log|\\det J_\\ell|",
      markdown:
        "Because every RealNVP composition $f = f_L \\circ \\dots \\circ f_1$ is a smooth homeomorphism (diffeomorphism) of $\\mathbb{R}^D$, probability conservation guarantees exact normalized likelihoods without partition-function approximations [@dinh2017realnvp]. Topological subtlety: a diffeomorphism cannot tear a connected unimodal Gaussian into strictly disconnected islands; to approximate separated bimodal posteriors, a flow must stretch an exponentially thin bridge of low-density mass between peaks, causing huge Lipschitz constants unless paired with score-based diffusion or mixture bases.",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-26-intro-4",
      slideId: "intro-4-realnvp-coupling",
      title: "Block-Triangular Jacobian Proof & Scale Clamping Stability in RealNVP",
      category: "architecture",
      formula: "J = \\begin{pmatrix} I_d & 0 \\\\ \\frac{\\partial x_{d+1:D}}{\\partial x_{1:d}} & \\operatorname{diag}\\!\\big(\\exp(s(x_{1:d}))\\big) \\end{pmatrix} \\implies \\log|\\det J| = \\sum_{j=d+1}^D s_j(x_{1:d})",
      markdown:
        "Because the upper-right Jacobian block is identically zero, $\\det J = \\det(I_d)\\prod_{j=d+1}^D \\exp(s_j(x_{1:d}))$ holds regardless of the architecture or depth of $s(\\cdot)$ and $t(\\cdot)$ [@dinh2017realnvp]. Both forward likelihood evaluation and inverse sampling run in a single $O(D)$ pass (unlike autoregressive flows such as MAF/IAF, which are $O(D)$ sequential in one direction). Numerically, unbounded $s(x)$ causes $\\exp(s)$ overflow during inversion, so production flows clamp $s$ via $\\alpha\\tanh(s/\\alpha)$.",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-26-intro-5",
      slideId: "intro-5-smdp-problem",
      title: "L² Bayes Risk Proof of Conditional-Mean Collapse on Bimodal Decay",
      category: "theory",
      formula: "\\hat{x}_{\\text{MSE}}(y) = \\arg\\min_g \\mathbb{E}\\!\\left[\\|g(y) - x\\|_2^2\\right] = \\mathbb{E}[x \\mid y] = \\frac{1}{2}(+1) + \\frac{1}{2}(-1) = 0",
      markdown:
        "Expanding $\\mathbb{E}[\\|g(y) - x\\|^2 \\mid y] = \\|g(y) - \\mathbb{E}[x \\mid y]\\|^2 + \\operatorname{Var}(x \\mid y)$ proves that the conditional mean $\\mathbb{E}[x \\mid y]$ uniquely minimizes expected squared error. In the dissipative quadratic-decay SDE $dx = -\\lambda_1\\operatorname{sign}(x)x^2\\,dt + \\lambda_2\\,dw$ [@thuerey2021pbdl; @holzschuh2023smdp], contracting trajectories merge distinct $\\pm 1$ branches near $x(1) \\approx 0$; any deterministic $L^2$ predictor therefore averages valid solutions into the zero-density point $x = 0$, failing completely on multimodal inverse physics.",
      citations: ["thuerey2021pbdl", "holzschuh2023smdp"]
    },
    {
      id: "dd-26-intro-6",
      slideId: "intro-6-smdp-fix",
      title: "Anderson's Reverse-Time SDE & Unifying Physical and Diffusion Clocks",
      category: "architecture",
      formula: "dx = \\big[f_{\\text{phys}}(x, t) - g(t)^2 \\nabla_x \\log p_t(x)\\big]\\,dt + g(t)\\,d\\bar{w}",
      markdown:
        "Anderson's reverse-time diffusion theorem [@song2021] proves that any Itô forward SDE $dx = f(x, t)\\,dt + g(t)\\,dw$ with smooth marginals $p_t(x)$ admits an exact time-reversal SDE driven by the score $\\nabla_x \\log p_t(x)$. SMDP [@holzschuh2023smdp] replaces artificial variance-exploding/variance-preserving image schedules with the real dissipative physics operator $f_{\\text{phys}}(x, t)$ (from 1D nonlinear decay to 2D stochastic heat/Navier-Stokes), eliminating redundant diffusion time dimensions and coupling generative sampling directly to differentiable PDE solvers.",
      citations: ["song2021", "holzschuh2023smdp"]
    },
    {
      id: "dd-26-step-1",
      slideId: "step-1-epistemic-shrink",
      title: "Bernstein-von Mises O(1/N) Contraction vs OOD Prior Reversion",
      category: "systems",
      formula: "\\mathcal{L}_{\\text{ELBO}}(q) = \\mathbb{E}_{q(w)}[\\log p(\\mathcal{D} \\mid w)] - D_{\\text{KL}}(q(w) \\| p(w))",
      markdown:
        "Inside the observed domain, the log-likelihood term scales linearly with $N$ while the KL prior penalty stays $O(1)$, so by the Bernstein-von Mises theorem posterior parameter covariance contracts as $\\Sigma_N = O(1/N)$ (standard deviation $O(1/\\sqrt{N})$), collapsing epistemic error toward zero while leaving aleatoric variance $\\sigma_{\\text{noise}}^2$ untouched [@bishop2006prml]. Outside the observed domain where basis features lack data constraints, the KL term dominates and predictions revert toward prior variance, provided the approximate inference family (MC Dropout [@gal2016mcdropout] or ensembles) preserves non-collapsed weight diversity.",
      citations: ["bishop2006prml", "gal2016mcdropout"]
    },
    {
      id: "dd-26-bridge-2",
      slideId: "bridge-26-flow",
      title: "Reverse-KL Variational Flows vs Mean-Field Gaussian Approximations",
      category: "architecture",
      formula: "D_{\\text{KL}}\\big(q_\\phi(x) \\parallel p(x \\mid y)\\big) = \\mathbb{E}_{q_\\phi}[\\log q_\\phi(x) - \\log p(y \\mid x) - \\log p(x)] + \\text{const}",
      markdown:
        "Mean-field Gaussian variational inference fails on curved or banana-shaped inverse posteriors because a diagonal bell curve cannot represent nonlinear parameter coupling. Parameterizing $q_\\phi(x)$ as a RealNVP normalizing flow [@dinh2017realnvp] keeps exact tractable entropy $-\\mathbb{E}[\\log q_\\phi(x)]$ via the change-of-variables formula while warping base Gaussian draws onto curved physical manifolds, though training via reverse KL still inherits mode-seeking risk on widely separated islands [@thuerey2021pbdl].",
      citations: ["dinh2017realnvp", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-step-2",
      slideId: "step-2-realnvp-layers",
      title: "Group Closure of Same-Mask Shear & Why Alternating Masks Unlock Full Coupling",
      category: "theory",
      formula: "y^{(1)} = (x_0,\\; x_1 e^{s_1(x_0)} + t_1(x_0)), \\qquad y^{(2)} = (y^{(1)}_0 e^{s_2(y^{(1)}_1)} + t_2(y^{(1)}_1),\\; y^{(1)}_1)",
      markdown:
        "Composing two consecutive RealNVP layers with the *identical* binary mask yields $x_1'' = x_1 e^{s_1(x_0)+s_2(x_0)} + (t_1(x_0)e^{s_2(x_0)} + t_2(x_0))$, which collapses algebraically into a single shear layer with $x_0$ forever frozen [@dinh2017realnvp]. Alternating binary masks at every layer breaks this subgroup closure, coupling all variables within two layers and producing universal diffeomorphic warps over four or more layers with machine-precision round-trip invertibility.",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-26-bridge-3",
      slideId: "bridge-26-smdp",
      title: "Denoising Score Matching & Sharp Bifurcation Geometry Near x = 0",
      category: "theory",
      formula: "s_\\theta(x_t, t) \\approx \\nabla_{x_t} \\log p_t(x_t) = \\mathbb{E}_{x_0 \\mid x_t}\\!\\left[\\nabla_{x_t} \\log p(x_t \\mid x_0)\\right]",
      markdown:
        "Near $t = 1$ in the quadratic-decay SDE, both $+1$ and $-1$ densities overlap tightly around $x = 0$, creating a sharp score bifurcation where $\\nabla_x \\log p_t(x)$ reverses sign across $x = 0$ and points outward toward both origins [@holzschuh2023smdp; @song2021]. Vincent's denoising score matching identity lets $s_\\theta(x_t, t)$ regress onto tractable conditional scores without knowing marginal $p_t(x_t)$ explicitly, though numerical score errors right near the $x = 0$ saddle control whether reverse trajectories split cleanly `50/50`.",
      citations: ["holzschuh2023smdp", "song2021"]
    },
    {
      id: "dd-26-step-3",
      slideId: "step-3-smdp-sde",
      title: "Multi-Step Differentiable Physics Unrolling & Gradient-Based Residual Guidance",
      category: "systems",
      formula: "\\tilde{s}_\\theta(x_t, t) = s_\\theta(x_t, t) - \\gamma \\nabla_{x_t} \\left\\|\\mathcal{P}_{t \\to 1}(x_t) - y_{\\text{obs}}\\right\\|_2^2",
      markdown:
        "Score networks trained on single-step denoising accumulate off-manifold discretization drift over multi-step reverse rollouts. SMDP [@holzschuh2023smdp] backpropagates through $W$-step sliding windows of the differentiable physics solver during training so $s_\\theta$ learns to self-correct solver drift, and adds inference-time physics guidance $-\\gamma\\nabla_{x_t}\\|\\mathcal{P}_{t\\to 1}(x_t) - y_{\\text{obs}}\\|^2$ (analogous to DPS) to enforce observation consistency, trading unroll compute and stiffness sensitivity for sharp root recovery [@thuerey2021pbdl].",
      citations: ["holzschuh2023smdp", "thuerey2021pbdl"]
    },
    {
      id: "dd-26-step-4",
      slideId: "step-4-smdp-ode",
      title: "Fokker-Planck Derivation of the 1/2 Score Factor in Probability Flow ODEs",
      category: "theory",
      formula: "\\frac{\\partial p_t}{\\partial t} = -\\nabla \\cdot (f p_t) + \\frac{1}{2}g^2 \\Delta p_t = -\\nabla \\cdot \\!\\left[\\left(f - \\frac{1}{2}g^2 \\nabla \\log p_t\\right) p_t\\right]",
      markdown:
        "Using the log-derivative identity $\\Delta p_t = \\nabla \\cdot (\\nabla p_t) = \\nabla \\cdot (p_t \\nabla \\log p_t)$ converts the second-order Fokker-Planck diffusion term $+\\tfrac{1}{2}g^2\\Delta p_t$ into a first-order continuity drift $-\\nabla\\cdot(-\\tfrac{1}{2}g^2\\nabla\\log p_t \\cdot p_t)$ [@song2021]. The resulting deterministic velocity field $f - \\tfrac{1}{2}g^2\\nabla\\log p_t$ defines the Probability Flow ODE: halving the score coefficient relative to the Reverse SDE ($f - g^2\\nabla\\log p_t$) preserves exact marginal equivalence $p_t(x)$ while enabling adaptive ODE solvers and exact continuous-flow likelihoods [@holzschuh2023smdp].",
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
