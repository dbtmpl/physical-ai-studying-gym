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
      body: "Forward physics takes known initial conditions and computes one future state. **Inverse physics** flips the arrow: given sparse noisy measurements (blue dots on a beam), infer missing loads, multiple valid designs, or uncertain starting states. Because measurements can be incomplete or two different causes can produce the exact same observation, predicting one deterministic curve either hides blind spots or averages distinct answers into nonsense. We walk through three tools: Bayesian error bars, invertible RealNVP density maps, and physical time-reversal via SMDP.",
      callout: "Drag query handle x_q along the beam to probe where sparse sensor readings stop informing predictions.",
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
      body: "Suppose sensors sit only on `[−0.8, 0.35]` and we query **out-of-distribution (`OOD`)** past `x = 0.35` where no data exists. **Aleatoric uncertainty** (orange ribbon) is inherent sensor jitter that extra samples never erase. **Epistemic uncertainty** (tall purple fan in the OOD gap) reflects parameter spread (`q(w)` vs prior `p(w)` via the variational **ELBO** objective, approximated cheaply by **MC Dropout** or **deep ensembles**) and shrinks only where new observations arrive.",
      callout: "Solid blue shows predicted mean μ(x); purple epistemic fans widen sharply inside the empty OOD gap.",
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
      body: "Simple Gaussian error bars cannot capture twisted, multi-peaked inverse solutions. **RealNVP (`Real-valued Non-Volume-Preserving`)** stacks smooth one-to-one invertible maps (**bijections / diffeomorphisms**) that stretch a simple Gaussian rubber sheet into complex shapes without ever folding over itself. Because total probability area stays `1`, stretching space locally divides density by volume factor `|det J|`, yielding exact log-densities `log p_X(x) = log p_Z(f(x)) + log |det J|`.",
      callout: "Watch blue (z₀ ≥ 0) and orange (z₀ < 0) particles plus the purple coordinate grid deform with zero self-intersections.",
      presetPatch: { flowLayers: 1 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-realnvp-coupling",
      kicker: "Triangular Coupling Math",
      title: "Why Affine Coupling Makes Exact Likelihoods O(D)",
      body: "How does `RealNVP` invert cleanly in one step? Each **affine coupling layer** leaves half the coordinates unchanged (`x₀`) and shifts/scales the rest via `x₁ = x₁' · exp(s(x₀)) + t(x₀)`. Because `x₀` is identical before and after, the exact inverse is immediate: `x₁' = (x₁ − t(x₀)) · exp(−s(x₀))`. Alternating which half stays frozen yields a strictly triangular Jacobian `[[1, 0], [*, exp(s)]]`, cutting determinant cost from `O(D³)` down to a cheap diagonal sum `log |det J| = Σ s_l` (`O(D)`).",
      callout: "Stacking 4 alternating layers warps both axes smoothly while keeping exact inverse and log|det J| analytic.",
      presetPatch: { flowLayers: 4 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-smdp-problem",
      kicker: "Ill-Posed Decay",
      title: "Why Inverting Physical Decay Collapses Under MSE",
      body: "Look at the faint gray tracks from **Thuerey et al. (2021)**: trajectories start **bimodally** at `x = +1` or `x = −1` and shrink rapidly toward `x = 0` under a **Stochastic Differential Equation (`SDE`)** `dx = −λ₁ sign(x) x² dt + λ₂ dw`, where `λ₁ = 7` drives fast decay and `λ₂ = 0.03` scales tiny random Brownian kicks `dw`. Observing only `x ≈ 0` at `t = 1` is **ill-posed** because forward decay forgets which branch started it; deterministic **MSE** averages `+1` and `−1` onto the wrong red dashed line `x = 0`.",
      callout: "Forward physics erases origin sign, so deterministic MSE predicts x = 0 instead of either valid ±1 root.",
      presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-smdp-fix",
      kicker: "SMDP & Physics Guidance",
      title: "Merging Diffusion Time With Physical Time",
      body: "**Score Matching with Differentiable Physics (`SMDP`, Holzschuh et al. 2023)** treats the decaying physical `SDE` *itself* as the forward noising process and learns the **score `∇_x log p_t(x)`** (vector pointing uphill toward denser valid origins) to run time backward (`←`) toward `±1`. **Sliding Window Steps** unroll multiple timesteps through differentiable physics when training the score, **Physics Guidance `γ`** nudges trajectories onto exact `±1` roots, and the deterministic **Probability Flow Ordinary Differential Equation (`ODE`)** matches the `SDE`'s **marginal density** at every `t` without jitter.",
      callout: "Green arrow shows time reversing from t = 1 back to t = 0 so trajectories split cleanly onto +1 and −1.",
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
      body: "On screen, the solid blue predicted mean `μ(x)` tracks the dashed true curve inside `[−0.8, 0.35]`, while orange **aleatoric** jitter stays uniform and purple **epistemic** uncertainty fans out in empty gaps. Increase **Training Samples (`N`)** up to **`>= 28`** (keeping sensor noise low at `0.10`) and watch epistemic uncertainty shrink inside the sampled zone while the empty right-hand out-of-distribution (OOD) gap stays wide!",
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
        "Raising the sample count inside [−0.8, 0.35] pins down the model weights across that supported interval, shrinking the purple epistemic uncertainty fan sharply. Because irreducible sensor jitter sets a physical noise floor, the orange aleatoric band stays flat and empty out-of-distribution gaps stay wide.",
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
          body: "Step 1 wrapped Gaussian error bars around a single mean curve `μ(x)`, which misses multi-peaked or skewed posteriors. **RealNVP** builds invertible **affine coupling layers** that freeze one coordinate (`x₀`) while scaling and shifting the other (`x₁ = x₁' exp(s(x₀)) + t(x₀)`). Because `x₀` stays identical before and after, inversion is exact in one step and the Jacobian matrix is strictly triangular (`[[1, 0], [*, exp(s)]]`). Taking the log determinant collapses an expensive `O(D³)` matrix calculation into the simple diagonal sum `log |det J| = Σ s_l` (`O(D)`).",
          callout: "Notice blue and orange particle halves plus purple grid lines bend continuously without folding over themselves.",
          presetPatch: { flowLayers: 1 },
          canvasStage: "flow",
          hudIndices: [2],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "With only **`1` RealNVP coupling layer** active, the mask freezes the horizontal axis `x₀` and shears particles solely along the vertical axis, leaving blue (`z₀ ≥ 0`) and orange (`z₀ < 0`) halves straight along `x₀`. Stacking **`4 / 4` alternating layers** swaps which axis stays frozen at each step so both coordinates twist smoothly into a curved non-Gaussian density with zero grid folding while tracking exact mean **`log |det J|`**. Slide **RealNVP Layers** to `4 / 4`, then answer the Concept Check.",
      tryPrompt: "Slide RealNVP Layers to 4 / 4, then answer the Concept Check.",
      presetPatch: { flowLayers: 1 },
      canvasStage: "flow",
      hudIndices: [2],
      visibleControls: ["flowLayers"],
      goal: {
        prompt: "Stack all 4 RealNVP coupling layers",
        check: (_sim, p) => Math.round(Number(p.flowLayers)) === 4,
        progressText: (_sim, p) => `Layers = ${Math.round(Number(p.flowLayers))} / 4`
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
          kicker: "Concept Bridge",
          title: "Reversing Physics Time Directly",
          body: "In the quadratic-decay SDE from Thuerey et al. (2021), faint gray **forward paths** start at two distinct valid origins `x(0) = ±1` and decay tightly toward `x(1) ≈ 0`, erasing which branch began the motion. Training a deterministic network with **MSE** averages both branches onto the invalid red dashed mean `x = 0`. **SMDP** reverses that physical clock directly from `t = 1` back to `t = 0` (green arrow), using a learned score field to split blue (`+1`) and orange (`−1`) trajectories cleanly onto the true bimodal roots.",
          callout: "Follow the reverse-time arrow from t = 1 (obs ≈ 0) back to the bimodal ±1 roots at t = 0.",
          presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.2 },
          canvasStage: "smdp",
          hudIndices: [3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Two knobs govern how faithfully SMDP reverses the decaying trajectory: **Sliding Window Steps** sets how many consecutive timesteps are unrolled through differentiable physics to sharpen the learned score near the `x = 0` split, while **Physics Guidance `γ`** scales the residual pull snapping drifted points onto valid `±1` roots. At `2` steps and `γ = 0.2`, paths stop well short of `±1`. Switch **SMDP Reverse Sampler** to **Reverse SDE**, raise **Sliding Window Steps** to `≥ 6`, and set **`γ ≥ 0.8`** so trajectories converge cleanly onto `|x(0)| ≥ 0.88`.",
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
      body: "In Step 3, random Brownian kicks (`λ₂ dw`) drove jittery **Reverse SDE** trajectories stochastically onto both `+1` and `−1` branches. Every reverse SDE has a paired deterministic **Probability Flow ODE** that removes the Brownian noise term and halves the score drift coefficient (`1/2` instead of `1`), trading jagged random walks for smooth, repeatable streamlines that share identical marginal densities `p_t(x)` at every time `t`. Switch **SMDP Reverse Sampler** to **Prob. Flow ODE** (keeping `|x(0)| ≥ 0.88`), then answer the Concept Check.",
      tryPrompt: "Switch SMDP Reverse Sampler to Prob. Flow ODE to compare smooth streamlines against noisy SDE paths, then answer the Concept Check.",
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
        question: "Why does the Probability Flow ODE halve the score coefficient (1/2 instead of 1) compared to the Reverse-Time SDE?",
        options: [
          "To force both +1 and -1 branches to merge back onto x = 0.",
          "Halving the score drift compensates exactly for removing the Brownian diffusion noise λ₂ dw, preserving the exact same marginal density at every time t.",
          "Because Ordinary Differential Equations double the physical decay constant λ₁ automatically.",
          "To disable physics guidance γ during reverse-time integration."
        ],
        correctIndex: 1,
        hint: "Compare the score term in the SDE vs the ODE: what did removing λ₂ dw eliminate?",
        explanation:
          "By the Fokker-Planck equation, dropping the Brownian diffusion term requires halving the score drift coefficient so the deterministic trajectories match the stochastic SDE's marginal densities p_t(x)."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab26-q1",
      kicker: "Concept Check",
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
        "Gathering more data reduces model/parameter ignorance (epistemic), but cannot eliminate inherent randomness or sensor noise (aleatoric).",
      presetPatch: { nData: 28, noiseSigma: 0.12, queryX: 0.72 },
      canvasStage: "bayes",
      hudIndices: [0, 1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q2",
      kicker: "Concept Check",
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
        "Keeping x₀ unmodified lets both s(x₀) and t(x₀) be evaluated identically during the inverse pass, yielding exact algebraic inversion in one call.",
      presetPatch: { flowLayers: 4 },
      canvasStage: "flow",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q3",
      kicker: "Concept Check",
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
        "MSE always predicts the conditional mean E[x | y], collapsing symmetric bimodal origins +1 and −1 onto 0.",
      presetPatch: { smdpMode: "ode", windowSteps: 4, gammaPhys: 0.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q4",
      kicker: "Concept Check",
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
        "Instead of adding artificial orthogonal diffusion time, SMDP embeds the physical forward evolution (such as quadratic decay or heat diffusion) directly into the score-matching timeline.",
      presetPatch: { smdpMode: "sde", windowSteps: 8, gammaPhys: 1.2 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab26-q5",
      kicker: "Concept Check",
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
        "Setting noise to zero and scaling the score term by 1/2 yields deterministic smooth trajectories whose time-evolving marginals match the stochastic SDE.",
      presetPatch: { smdpMode: "ode", windowSteps: 8, gammaPhys: 1.0 },
      canvasStage: "smdp",
      hudIndices: [3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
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
