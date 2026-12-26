import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type HeatSipResult,
  type HigToyRunResult,
  type Toy3SpacePaths,
  runHeatSipComparison,
  runHigToyOptimization,
  runToy3SpaceComparison
} from "../../sim/pbdlFoundations";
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

export interface Lab011Sim {
  rotDeg: number;
  lastParamRotDeg?: number;
  toyPaths: Toy3SpacePaths;
  heatRes: HeatSipResult;
  higRes: HigToyRunResult;
  lastKey: string;
}

function ensureSim011(sim: Lab011Sim, params: LabParams): void {
  const lam = clamp(Number(params.anisotropy ?? 3.2), 0.5, 6.0);
  const paramRot = params.rotDeg !== undefined ? clamp(Number(params.rotDeg), -60, 60) : undefined;
  if (paramRot !== undefined && paramRot !== sim.lastParamRotDeg) {
    sim.rotDeg = paramRot;
    sim.lastParamRotDeg = paramRot;
  }
  const rotDeg = clamp(sim.rotDeg, -60, 60);
  sim.rotDeg = rotDeg;
  const nuT = clamp(Number(params.nuT ?? 0.045), 0.01, 0.09);
  const sigmaNoise = clamp(Number(params.sigmaNoise ?? 0.08), 0.0, 0.25);
  const heatRaw = String(params.heatMode ?? "sip_bayes");
  const heatMode: "gd" | "naive_inv" | "sip_bayes" =
    heatRaw === "gd" ? "gd" : heatRaw === "naive_inv" ? "naive_inv" : "sip_bayes";
  const condLambda = clamp(Number(params.condLambda ?? 0.05), 0.01, 1.0);
  const tau = clamp(Number(params.tau ?? 0.04), 0.001, 0.25);
  const higRaw = String(params.higMethod ?? "hig_truncate");
  const higMethod: "adam" | "gn" | "hig_truncate" | "hig_clamp" =
    higRaw === "adam"
      ? "adam"
      : higRaw === "gn"
        ? "gn"
        : higRaw === "hig_clamp"
          ? "hig_clamp"
          : "hig_truncate";

  const key = `${lam.toFixed(2)}|${rotDeg.toFixed(1)}|${nuT.toFixed(3)}|${sigmaNoise.toFixed(3)}|${heatMode}|${condLambda.toFixed(3)}|${tau.toFixed(3)}|${higMethod}`;
  if (key !== sim.lastKey) {
    sim.toyPaths = runToy3SpaceComparison({ lambda: lam, rotDeg, steps: 16 });
    sim.heatRes = runHeatSipComparison({ nuT, sigmaNoise, mode: heatMode });
    sim.higRes = runHigToyOptimization({ condLambda, tau, method: higMethod, steps: 24 });
    sim.lastKey = key;
  }
}

const Lab011Inspector: React.FC<LabInspectorProps<Lab011Sim>> = ({ sim, params }) => {
  ensureSim011(sim, params);
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "3-Space Final Distance to x*"),
      React.createElement("div", null, `GD: ${sim.toyPaths.finalDist.gd.toFixed(3)}`),
      React.createElement("div", null, `Adam (diag): ${sim.toyPaths.finalDist.adam.toFixed(3)}`),
      React.createElement("div", null, `Gauss-Newton: ${sim.toyPaths.finalDist.gn.toFixed(3)}`),
      React.createElement("div", null, `PG (Inv. Phys): ${sim.toyPaths.finalDist.pg.toFixed(3)}`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "HIG Conditioning & Saturation"),
      React.createElement("div", null, `Final Loss: ${sim.higRes.finalLoss.toExponential(2)}`),
      React.createElement("div", null, `Tanh Saturation: ${(sim.higRes.saturationFraction * 100).toFixed(1)}%`),
      React.createElement("div", null, `Heat Recon MSE: ${sim.heatRes.mse.toFixed(4)}`),
      React.createElement("div", null, `High-k Energy Ratio: ${sim.heatRes.highFreqEnergyRatio.toFixed(2)}`)
    )
  );
};

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return { x: box.x, y: box.y, w: box.w, h: box.h, cx: box.x + box.w * 0.5, cy: box.y + box.h * 0.5, fullW: root.fullW, fullH: root.fullH };
}

function formatMode011(raw: string): string {
  switch (raw) {
    case "gd":
      return "GD (2× Blur)";
    case "naive_inv":
      return "Naive Inv";
    case "sip_bayes":
      return "Bayes SIP";
    case "adam":
      return "Adam";
    case "gn":
      return "Gauss-Newton";
    case "hig_clamp":
      return "HIG Clamp";
    case "hig_truncate":
      return "HIG Trunc";
    default:
      return raw;
  }
}

function computeToy3PlotGeo(box: { x: number; y: number; w: number; h: number }) {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH || isNarrowW ? 10 : 12;
  const hdrH = isCompactH ? 22 : isNarrowW ? 38 : 34;
  const innerX = box.x + pad;
  const innerY = box.y + hdrH;
  const innerW = Math.max(20, box.w - pad * 2);
  const innerH = Math.max(20, box.h - hdrH - pad);
  const legendH = innerW < 340 ? 28 : 24;
  const botReserve = innerH >= 150 ? 18 : 6;
  const side = Math.max(60, Math.min(innerW - 24, innerH - legendH - botReserve - 12));
  const cx = innerX + innerW * 0.5;
  const cy = innerY + legendH + Math.max(20, innerH - legendH - botReserve) * 0.5;
  return { innerX, innerY, innerW, innerH, legendH, side, cx, cy };
}

function draw3SpacePanel(ctx: CanvasRenderingContext2D, box: SafeRect, paths: Toy3SpacePaths, lam: number, rotDeg: number) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Ravine Descent: y = [λ u₀, u₁²]", `λ=${lam.toFixed(1)}, φ=${rotDeg.toFixed(0)}°`, PALETTE.blue);
  const geo = computeToy3PlotGeo(box);
  const { side, cx, cy } = geo;
  const range = 3.0;
  const toX = (x: number) => cx + (x / range) * (side * 0.5);
  const toY = (y: number) => cy - (y / range) * (side * 0.5);

  // Legend row placed strictly in reserved top band above trajectory plot
  drawPillRow(
    ctx,
    [
      { text: "PG", color: PALETTE.green, border: `${PALETTE.green}55` },
      { text: "GN", color: PALETTE.purple, border: `${PALETTE.purple}55` },
      { text: "Adam", color: PALETTE.amber, border: `${PALETTE.amber}55` },
      { text: "GD", color: PALETTE.red, border: `${PALETTE.red}55` }
    ],
    inner.x,
    inner.y + 2,
    inner.w,
    {
      align: "center",
      font: inner.w < 340
        ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
      gapX: 4,
      rowH: 18,
      padX: 6,
      padY: 1.5
    }
  );

  // Subtle local loss contours centered on x* and aligned with rotDeg
  const tx = toX(clamp(paths.xStar[0], -range, range));
  const ty = toY(clamp(paths.xStar[1], -range, range));
  const phi = (rotDeg * Math.PI) / 180;
  ctx.save();
  ctx.beginPath();
  ctx.rect(cx - side * 0.5, cy - side * 0.5, side, side);
  ctx.clip();
  for (const r of [0.35, 0.75, 1.25, 1.9, 2.6]) {
    ctx.save();
    ctx.translate(tx, ty);
    ctx.rotate(-phi);
    ctx.strokeStyle = "rgba(100,116,139,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(0, 0, (r / Math.max(0.7, lam * 0.55)) * side * 0.25, r * side * 0.16, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();

  // Axes
  ctx.strokeStyle = PALETTE.line;
  ctx.beginPath();
  ctx.moveTo(cx - side * 0.5, cy);
  ctx.lineTo(cx + side * 0.5, cy);
  ctx.moveTo(cx, cy - side * 0.5);
  ctx.lineTo(cx, cy + side * 0.5);
  ctx.stroke();

  const drawPath = (pts: [number, number][], color: string, dash?: number[]) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.1;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    pts.forEach(([x, y], i) => {
      const px = toX(clamp(x, -range, range));
      const py = toY(clamp(y, -range, range));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    const last = pts[pts.length - 1];
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(toX(clamp(last[0], -range, range)), toY(clamp(last[1], -range, range)), 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  drawPath(paths.gd, PALETTE.red);
  drawPath(paths.adam, PALETTE.amber, [4, 3]);
  drawPath(paths.gn, PALETTE.purple, [2, 2]);
  drawPath(paths.pg, PALETTE.green);

  // Target x* ring marker
  ctx.save();
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(tx, ty, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.ink;
  ctx.textAlign = "left";
  ctx.fillText("x*", tx + 8, ty + 3);
  ctx.restore();
}

function drawDistanceBars(ctx: CanvasRenderingContext2D, box: SafeRect, paths: Toy3SpacePaths) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Final Distance to Target After 16 Steps", "Lower = Faster", PALETTE.green);
  const items = [
    { label: "GD", val: paths.finalDist.gd, color: PALETTE.red },
    { label: "Adam", val: paths.finalDist.adam, color: PALETTE.amber },
    { label: "GN", val: paths.finalDist.gn, color: PALETTE.purple },
    { label: "PG", val: paths.finalDist.pg, color: PALETTE.green }
  ];
  const narrow = inner.w < 320;
  const maxV = 3.5;
  const padL = narrow ? 42 : 56;
  const padR = narrow ? 42 : 54;
  const pw = Math.max(40, inner.w - padL - padR);
  const rowH = Math.min(44, Math.max(14, (inner.h - 28) / items.length));
  const y0 = inner.y + Math.max(4, (inner.h - 16 - rowH * items.length) * 0.5);
  items.forEach((it, idx) => {
    const y = y0 + idx * rowH;
    const bw = clamp(it.val / maxV, 0, 1) * pw;
    ctx.fillStyle = PALETTE.soft;
    ctx.fillRect(inner.x + padL, y, pw, rowH * 0.56);
    ctx.fillStyle = it.color;
    ctx.fillRect(inner.x + padL, y, bw, rowH * 0.56);
    ctx.font = narrow ? "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, inner.x + padL - 6, y + rowH * 0.28);
    ctx.textAlign = "left";
    ctx.fillText(it.val.toFixed(3), inner.x + padL + pw + 6, y + rowH * 0.28);
  });
  if (pw >= 64) {
    const tickY = y0 + items.length * rowH + 6;
    ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = PALETTE.mute;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("0", inner.x + padL, tickY);
    ctx.textAlign = "center";
    ctx.fillText("1.75", inner.x + padL + pw * 0.5, tickY);
    ctx.textAlign = "right";
    ctx.fillText("3.5", inner.x + padL + pw, tickY);
  }
}

function drawHeatPanel(ctx: CanvasRenderingContext2D, box: SafeRect, heat: HeatSipResult, mode: string) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "1D Inverse Heat Conduction", formatMode011(mode), PALETTE.blue);
  const narrow = inner.w < 340;
  const padL = narrow ? 28 : 34;
  const padR = 10;
  const padT = 22;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const yMin = -0.35;
  const yMax = 1.35;
  const toX = (i: number) => px0 + (i / (heat.n - 1)) * pw;
  const toY = (v: number) => py0 + ((yMax - v) / (yMax - yMin)) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  const plot = (arr: number[], color: string, dash?: number[]) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(px0, py0, pw, ph);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.1;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(toX(i), toY(v)) : ctx.lineTo(toX(i), toY(v))));
    ctx.stroke();
    ctx.restore();
  };
  plot(heat.xTrue, PALETTE.ink, [5, 4]);
  plot(heat.yObs, PALETTE.mute);
  plot(heat.recon, mode === "sip_bayes" ? PALETTE.green : mode === "naive_inv" ? PALETTE.red : PALETTE.orange);
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("1.0", px0 - 4, toY(1.0));
  ctx.fillText("0.0", px0 - 4, toY(0.0));
  drawPillLabel(
    ctx,
    narrow ? "True (dash) · Obs · Recon" : "True (dash) · Obs (gray) · Recon (color)",
    px0 + pw * 0.5,
    py0 - 10,
    {
      font: narrow
        ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
      bounds: inner
    }
  );
  ctx.fillStyle = PALETTE.sub;
  ctx.font = narrow ? "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("periodic space s ∈ [0, 2π]", px0 + pw * 0.5, py0 + ph + 14);
}

function drawSpectrumAndHigLoss(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  heat: HeatSipResult,
  hig: HigToyRunResult,
  stage: string
) {
  if (stage === "heat") {
    const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Fourier Mode Spectrum |c_k|", "High-k Damping vs. Blowup", PALETTE.purple);
    const narrow = inner.w < 340;
    const padL = narrow ? 28 : 36;
    const padR = 10;
    const padT = 18;
    const padB = 24;
    const pw = Math.max(40, inner.w - padL - padR);
    const ph = Math.max(40, inner.h - padT - padB);
    const px0 = inner.x + padL;
    const py0 = inner.y + padT;
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(px0, py0, pw, ph);
    const maxLog = 0.8;
    const minLog = -3.0;
    const toX = (k: number) => px0 + (k / (heat.wavenumbers.length - 1)) * pw;
    const toY = (v: number) => {
      const lv = clamp(Math.log10(Math.max(1e-4, v)), minLog, maxLog);
      return py0 + ((maxLog - lv) / (maxLog - minLog)) * ph;
    };
    const plot = (arr: number[], color: string, dash?: number[]) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      arr.forEach((v, i) => (i === 0 ? ctx.moveTo(toX(i), toY(v)) : ctx.lineTo(toX(i), toY(v))));
      ctx.stroke();
      ctx.restore();
    };
    plot(heat.trueSpec, PALETTE.ink, [4, 4]);
    plot(heat.reconSpec, PALETTE.purple);
    drawPillLabel(ctx, "True (dash) vs Recon (purple)", px0 + pw * 0.5, py0 - 9, {
      font: narrow ? "600 8.5px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace",
      bounds: inner
    });
    ctx.fillStyle = PALETTE.sub;
    ctx.font = narrow ? "600 8.8px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText(
      narrow ? "wavenumber k (high k → sharp)" : "wavenumber k (high k → sharper edges)",
      px0 + pw * 0.5,
      py0 + ph + 14
    );
    return;
  }

  // HIG activation histogram + singular-value weights
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    "Neuron Activation Histogram (tanh)",
    `Saturated: ${(hig.saturationFraction * 100).toFixed(0)}%`,
    hig.saturationFraction > 0.35 ? PALETTE.red : PALETTE.green
  );
  const narrow = inner.w < 340;
  const padL = narrow ? 26 : 32;
  const padR = narrow ? 12 : 16;
  const padT = 14;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const maxB = 60;
  const bw = pw / hig.activationBins.length;
  hig.activationBins.forEach((cnt, idx) => {
    const bh = clamp(cnt / maxB, 0, 1) * ph;
    const isEdge = idx === 0 || idx === hig.activationBins.length - 1;
    ctx.fillStyle = isEdge ? PALETTE.red : PALETTE.blue;
    ctx.fillRect(px0 + idx * bw + 2, py0 + ph - bh, Math.max(2, bw - 4), bh);
  });
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const histTicks = ph >= 42 ? [0, 30, 60] : [0, 60];
  for (const ht of histTicks) {
    const ty = clamp(py0 + ph - (ht / maxB) * ph, py0 + 5, py0 + ph - 3);
    ctx.fillText(`${ht}`, px0 - 4, ty);
  }
  ctx.fillStyle = PALETTE.sub;
  ctx.font = narrow ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("-1 (sat)", px0 + 22, py0 + ph + 14);
  ctx.fillText("0 (healthy)", px0 + pw * 0.5, py0 + ph + 14);
  ctx.fillText("+1 (sat)", px0 + pw - 22, py0 + ph + 14);
}

function drawHigLossPanel(ctx: CanvasRenderingContext2D, box: SafeRect, hig: HigToyRunResult, method: string) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Ill-Conditioned Fit Loss (log₁₀)", formatMode011(method), PALETTE.blue);
  const narrow = inner.w < 340;
  const padL = narrow ? 34 : 40;
  const padR = 12;
  const padT = 16;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const logs = hig.lossHistory.map((v) => Math.log10(Math.max(1e-5, v)));
  const maxL = 1;
  const minL = -4;
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  ctx.save();
  ctx.beginPath();
  ctx.rect(px0, py0, pw, ph);
  ctx.clip();
  ctx.strokeStyle = method === "hig_truncate" ? PALETTE.green : method === "hig_clamp" ? PALETTE.red : PALETTE.blue;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  logs.forEach((lv, i) => {
    const px = px0 + (i / Math.max(1, logs.length - 1)) * pw;
    const py = py0 + ((maxL - lv) / (maxL - minL)) * ph;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = PALETTE.sub;
  ctx.font = narrow ? "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("iteration step (0 → 23)", px0 + pw * 0.5, py0 + ph + 14);
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.textAlign = "right";
  ctx.fillText(`1e${maxL}`, px0 - 4, py0 + 8);
  ctx.fillText(`1e${minL}`, px0 - 4, py0 + ph);
}

export const lab011ScaleInvariantHig: LabDefinition<Lab011Sim> = {
  slug: "scale-invariant-half-inverse-gradients",
  code: "0.11",
  pillarId: "foundations",
  title: "Scale-Invariant Physics (SIP) & HIG",
  shortTitle: "SIP & HIG Gradients",
  subtitle:
    "See why gradient descent and diagonal Adam stall on stiff rotated physics, how Bayesian-damped SIP recovers heat spectra, and why Half-Inverse Gradients truncate rather than clamp small singular values.",
  tags: ["Physics Theory", "ML Architecture", "Foundational"],
  previewKind: "hig",
  controlsSummary:
    "Rotate the ravine angle handle, toggle GD vs. Naive Inverse vs. Bayesian SIP heat recovery, and compare HIG truncate vs. clamp.",
  landmarkPapers: ["thuerey2021pbdl", "holl2021pg", "schnell2022hig"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-problem-3spaces",
      kicker: "Stiff Inverse Physics",
      title: "The Stiff Inverse-Physics Problem and Three Spaces",
      body: "Suppose you want to recover unknown initial conditions `x` (say, a sharp temperature pulse on a metal rod) and train neural network weights `θ` so a simulator matches target measurements `y*`. Every Physics AI training problem links **three spaces**: **parameter space `θ`** (neural weights), **physical state space `x`** (inputs fed into the solver), and **target output space `y`** (measurements matched to `y*`). When one physical mode changes `y` wildly (`λ = 3.4`) while another barely moves it, local loss contours form a narrow ravine (illustrated here): red **Gradient Descent (`GD`)** bounces across walls and stalls, while green **Physics Gradients (`PG`)** step toward `y*` and invert back to `x*`.",
      callout: "Three spaces (θ → x → y): red GD stalls in steep ravines while green PG inverts directly in output space.",
      presetPatch: { anisotropy: 3.4, rotDeg: 0 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-rotation-adam",
      kicker: "Coupled Coordinates",
      title: "Why Rotation Breaks Both GD and Diagonal Adam",
      body: "Now rotate the ravine by `φ = 36°` so the stiff and flat directions couple diagonally. **Jacobian `J`** links tiny input nudges to output nudges; `GD` multiplies errors by `Jᵀ` (making steep axes steeper!). **Adam** divides by axis-aligned variance only, so it cannot align with rotated valleys and stalls (amber dashed). Purple **Gauss-Newton (`GN`)** uses full `J⁻¹` to jump straight toward `x*` on smooth noise-free problems, as shown on the right bar chart **Final Distance to Target After 16 Steps**.",
      callout: "Notice all four curves (GD red, Adam amber, GN purple, PG green): rotation defeats diagonal Adam.",
      presetPatch: { anisotropy: 3.8, rotDeg: 36 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-heat-preview",
      kicker: "Inverse PDE Conditioning",
      title: "Real PDE Example: Why Backprop Through Heat Blurs Twice",
      body: "See the same stiffness in a real PDE: **1D inverse heat conduction**. Forward diffusion smooths sharp corners (`True`, dashed black) by shrinking Fourier mode `k` by `exp(−νT k²)` into noisy observations (`Obs`, gray). Because linear heat diffusion is symmetric (`Aᵀ = A`), standard backpropagation multiplies by `exp(−νT k²)` a *second* time (`exp(−2νT k²)`), wiping out sharp edges twice on the orange `Recon` curve and the right log spectrum `|c_k|` (`k` = sharpness wavenumber).",
      callout: "Standard backprop blurs sharp high-k thermal edges twice, while naive division explodes high-k sensor noise.",
      presetPatch: { nuT: 0.045, sigmaNoise: 0.09, heatMode: "gd" },
      canvasStage: "heat",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Two Remedies",
      title: "Two Fixes: Inverse Solver (SIP) vs. General Half-Inverse (HIG)",
      body: "How do we train across stiff physics without blowing up noise? In Step 2, **Scale-Invariant Physics (`SIP`)** pairs a Newton step in `y` with a **Bayesian-damped inverse solver `P⁻¹`** (green `Recon` here) when an analytical or numerical inverse exists. In Steps 3 and 4, when no hand-built `P⁻¹` is available, **Half-Inverse Gradients (`HIG`)** compute a **Singular Value Decomposition (`SVD`)** of the joint Jacobian to achieve scale invariance safely.",
      callout: "Roadmap: Step 1 explores the 3-space ravine; Step 2 cures heat inversion with SIP; Steps 3-4 generalize via HIG.",
      presetPatch: { nuT: 0.045, sigmaNoise: 0.09, heatMode: "sip_bayes" },
      canvasStage: "heat",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    anisotropy: 3.2,
    rotDeg: 28,
    nuT: 0.045,
    sigmaNoise: 0.08,
    heatMode: "naive_inv",
    condLambda: 0.05,
    tau: 0.04,
    higMethod: "hig_clamp"
  },
  controls: [
    { kind: "slider", key: "anisotropy", label: "Scale Factor (λ)", min: 0.5, max: 6.0, step: 0.1, format: (v) => v.toFixed(1) },
    { kind: "slider", key: "rotDeg", label: "Rotation Angle (φ)", min: -60, max: 60, step: 2, unit: "°", format: (v) => `${Math.round(v)}` },
    {
      kind: "segment",
      key: "heatMode",
      label: "Heat Inverse Method",
      options: [
        { value: "gd", label: "GD (2× Blur)" },
        { value: "naive_inv", label: "Naive Inv" },
        { value: "sip_bayes", label: "Bayes SIP" }
      ]
    },
    { kind: "slider", key: "sigmaNoise", label: "Sensor Noise (σ)", min: 0.0, max: 0.25, step: 0.01, format: (v) => v.toFixed(2) },
    {
      kind: "segment",
      key: "higMethod",
      label: "Batch Update Rule",
      options: [
        { value: "adam", label: "Adam" },
        { value: "gn", label: "Gauss-Newton" },
        { value: "hig_clamp", label: "HIG Clamp" },
        { value: "hig_truncate", label: "HIG Trunc" }
      ]
    },
    { kind: "slider", key: "tau", label: "SVD Threshold (τ)", min: 0.001, max: 0.2, step: 0.005, format: (v) => v.toFixed(3) },
    { kind: "slider", key: "condLambda", label: "Output Scale (λ_y)", min: 0.01, max: 1.0, step: 0.01, format: (v) => v.toFixed(2) }
  ],
  presets: [
    {
      id: "ravine-rotated",
      label: "Rotated Stiff Ravine",
      description: "Anisotropic λ = 4.5, φ = 36° exposes why diagonal Adam still deflects.",
      params: { anisotropy: 4.5, rotDeg: 36 }
    },
    {
      id: "heat-naive-blowup",
      label: "Naive Heat Inverse Blowup",
      description: "Unregularized exp(+νTk²) explodes high-k sensor noise.",
      params: { heatMode: "naive_inv", sigmaNoise: 0.14, nuT: 0.055 }
    },
    {
      id: "hig-clamp-saturation",
      label: "HIG Clamping Anti-Pattern",
      description: "Clamping small singular values to τ multiplies noise by 1/√τ and saturates neurons.",
      params: { higMethod: "hig_clamp", tau: 0.005, condLambda: 0.03 }
    },
    {
      id: "hig-truncate-clean",
      label: "HIG Truncated (Clean)",
      description: "Zeroing singular values below τ achieves clean low loss and balanced activations.",
      params: { higMethod: "hig_truncate", tau: 0.04, condLambda: 0.05 }
    }
  ],
  steps: [
    {
      id: "step-1-ravine-anisotropy",
      title: "Stretch & Rotate the Stiff Ravine",
      body: "On the left plot, local contours stretch into a steep valley whose aspect ratio grows as `λ²`. Remember `GD` (red) multiplies by `Jᵀ` (singular values `σ` push steep walls harder while starving flat modes), and `Adam` (amber dashed) only scales coordinates along horizontal/vertical axes. Drag **Scale Factor `λ ≥ 4.0`** and drag the purple **`Angle φ`** handle past `30°` to test whether diagonal Adam survives rotated coupling, while watching green **`PG`** land near `x*` on the right bar chart.",
      tryPrompt: "Increase Scale Factor λ >= 4.0 and drag Angle φ to verify PG finishes at least 3× closer than GD.",
      presetPatch: { anisotropy: 1.4, rotDeg: 28 },
      canvasStage: "toy3",
      focusHandles: ["rot-handle"],
      hudIndices: [0],
      visibleControls: ["anisotropy", "rotDeg"],
      goal: {
        prompt: "Push λ >= 4.0 so GD stalls (dist_PG < dist_GD / 3)",
        check: (sim, p) => {
          ensureSim011(sim, p);
          return Number(p.anisotropy) >= 4.0 && sim.toyPaths.finalDist.pg < sim.toyPaths.finalDist.gd / 3;
        },
        progressText: (sim, p) => {
          ensureSim011(sim, p);
          return `λ=${Number(p.anisotropy).toFixed(1)}, GD/PG=${(sim.toyPaths.finalDist.gd / Math.max(1e-4, sim.toyPaths.finalDist.pg)).toFixed(1)}×`;
        }
      },
      whyExplanation:
        "Raising λ stretches the ravine aspect ratio as λ². Because GD operates in transposed-gradient space (Jᵀ) rather than inverted parameter space, a single scalar learning rate cannot move quickly along the flat direction without exploding across the steep wall, and rotation φ defeats diagonal Adam.",
      takeaway: "First-order GD inverts scale sensitivity, starving flat physical modes while oscillating across stiff directions.",
      formalization: {
        label: "Physics Gradient (PG) Update",
        formula: "\\Delta x_{\\text{PG}} = \\mathcal{P}^{-1}\\!\\left(y_0 + \\eta (y^* - y_0)\\right) - x_0",
        note: "Takes a Newton step in target space y before inverting through the physical operator.",
        citations: ["holl2021pg", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-heat-sip",
      title: "Tame High-Frequency Noise in Inverse Heat Conduction",
      bridgePages: [
        {
          id: "bridge-011-heat-a",
          kicker: "Concept Bridge 2A",
          title: "Reading the Heat Spectrum: Double Blur vs. Naive Blowup",
          body: "Step 1 tested two coupled parameters; a PDE field has dozens of coupled Fourier modes `k` with forward damping `exp(−νT k²)`. On the right log-scale spectrum `|c_k|`, **GD** applies `exp(−2νT k²)`, crushing high-`k` sharp corners into the flat orange curve. Conversely, dividing blindly by `exp(−νT k²)` (**Naive Inverse**) amplifies flat high-`k` sensor noise into wild jagged spikes.",
          callout: "Notice how true physical signal falls off with k while white sensor noise stays flat across high wavenumbers.",
          presetPatch: { heatMode: "gd", nuT: 0.048, sigmaNoise: 0.12 },
          canvasStage: "heat",
          hudIndices: [1],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        },
        {
          id: "bridge-011-heat-b",
          kicker: "Concept Bridge 2B",
          title: "Wiener-Damped SIP and stop_gradient Proxy Loss",
          body: "**Scale-Invariant Physics (`SIP`)** computes a target step `x̃ = x + Δx_PG` using a **Bayesian / Wiener SNR filter** `a / (a² + σ²/p_k)`: where true signal beats noise (`a² >> σ²/p_k`), it inverts cleanly (`≈ 1/a`); where noise dominates (`a² << σ²/p_k`), it damps smoothly toward `0`. A neural network then trains with standard Adam on a simple **`stop_gradient` proxy loss** `½ ||x(θ) − stop_grad(x̃)||²`, decoupling solver inversion from network backprop.",
          callout: "Decoupling solver inversion from Adam via stop_gradient avoids double-blurring through the PDE.",
          presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
          canvasStage: "heat",
          hudIndices: [1],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now **Naive Inv** divides every noisy mode by `exp(−νT k²)`, turning tiny sensor errors at wavenumber `k > 10` into gigantic spikes (an **ill-posed inversion artifact**, not physical heat). Toggle `GD (2× Blur)`, `Naive Inv`, and Bayesian-damped **`Bayes SIP`**, and sweep **Sensor Noise `σ`** from `0` up to `≥ 0.08`: Wiener damping recovers sharp low-to-mid edges while shrinking noise-dominated high-`k` modes smoothly toward zero instead of blowing up.",
      tryPrompt: "Compare GD vs Naive Inv, then switch to Bayes SIP (with σ >= 0.08) until MSE drops < 0.08.",
      presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
      focusHandles: [],
      hudIndices: [1],
      visibleControls: ["heatMode", "sigmaNoise"],
      goal: {
        prompt: "Select Bayes SIP so MSE < 0.08 with σ >= 0.08",
        check: (sim, p) => {
          ensureSim011(sim, p);
          return String(p.heatMode) === "sip_bayes" && sim.heatRes.mse < 0.08;
        },
        progressText: (sim, p) => {
          ensureSim011(sim, p);
          return `Mode=${formatMode011(String(p.heatMode))}, MSE=${sim.heatRes.mse.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Bayesian Wiener frequency damping multiplies each mode by `a / (a² + σ²/p_k)`. Where signal dominates noise (`a² >> σ²/p_k`), it recovers the exact inverse `1/a`; where noise dominates (`a² << σ²/p_k`), it smoothly damps toward zero instead of blowing up.",
      takeaway: "Bayesian-damped SIP recovers sharp low-to-mid frequencies without blowing up high-frequency sensor noise.",
      formalization: {
        label: "Wiener-Damped Inverse Heat Kernel",
        formula: "\\hat{x}_k^{\\text{SIP}} = \\frac{e^{-\\nu T k^2}}{e^{-2\\nu T k^2} + \\sigma_n^2 / \\sigma_k^2}\\,\\hat{y}_k",
        note: "Used with a stop_gradient proxy loss ½||x − x̃||² to train neural inverse networks cleanly across mini-batches.",
        citations: ["holl2021pg"]
      }
    },
    {
      id: "step-3-hig-truncation",
      title: "Truncate Small Singular Values Instead of Clamping",
      bridgePages: [
        {
          id: "bridge-011-hig-a",
          kicker: "Concept Bridge 3A",
          title: "No Inverse Solver P⁻¹? SVD and Exponent −1/2",
          body: "Step 2 needed a hand-built inverse solver `P⁻¹`. **Half-Inverse Gradients (`HIG`)** drop that requirement by computing the **Singular Value Decomposition (`J = U Σ Vᵀ`)** of the joint Jacobian `J = ∂y/∂θ`, where `U` holds output directions, `V` holds parameter directions, and `Σ` lists stretch singular values `σᵢ`. Multiplying by `V Σ⁻¹/² Uᵀ` applies exponent **`−1/2`**, landing halfway between `GD` (exponent `+1`) and aggressive `Gauss-Newton` (exponent `−1`). The left chart plots `log₁₀` training loss.",
          callout: "Exponent −1/2 balances slow and fast physical modes without Gauss-Newton's full −1 noise explosion.",
          presetPatch: { higMethod: "gn", tau: 0.04, condLambda: 0.05 },
          canvasStage: "hig",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        },
        {
          id: "bridge-011-hig-b",
          kicker: "Concept Bridge 3B",
          title: "Clamping vs. Truncating Tiny Singular Values (and tanh Death)",
          body: "How should `HIG` handle tiny singular values `σᵢ < τ`? **Clamping** `σ < τ` up to `τ = 0.001` yields multiplier `1/√0.001 ≈ 31.6`, blasting noisy modes into huge weight jumps that pin `tanh` neurons at the **red `±1` saturation bars** on the right histogram, where slope `tanh' = 1 − tanh² ≈ 0` kills learning! **Truncating** sets `σ < τ` to `0`, discarding noise safely.",
          callout: "Watch the red bars at -1 and +1 on the right histogram when clamping is active.",
          presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
          canvasStage: "hig",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Parameter **`τ`** sets the SVD **damping threshold** separating real physical directions from tiny noise singular values (`σᵢ < τ`). Right now **HIG Clamp** (`τ = 0.004`) lifts small modes up to `τ` instead of dropping them, multiplying noise by **`1/√τ`** (`≈ 15.8×`). Those oversized jumps slam weights so `tanh` activations pile into the red `±1` **dead saturation walls**, where slope **`1 − tanh² ≈ 0`** halts learning. Switch **Batch Update Rule** to **`HIG Trunc`** and raise **`τ ≥ 0.03`** to zero unreliable modes, lowering loss and recentering activations.",
      tryPrompt: "Switch Batch Update Rule to HIG Trunc with τ >= 0.03.",
      presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
      canvasStage: "hig",
      focusHandles: [],
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "tau", "condLambda"],
      goal: {
        prompt: "Enable HIG Trunc with τ >= 0.03 and reach final loss < 0.08",
        check: (sim, p) => {
          ensureSim011(sim, p);
          return String(p.higMethod) === "hig_truncate" && Number(p.tau) >= 0.03 && sim.higRes.finalLoss < 0.08;
        },
        progressText: (sim, p) => {
          ensureSim011(sim, p);
          return `Loss=${sim.higRes.finalLoss.toExponential(1)}, Sat=${(sim.higRes.saturationFraction * 100).toFixed(0)}%`;
        }
      },
      whyExplanation:
        "Small singular values sit in directions dominated by rounding or Jacobian noise. Truncation sets those directions cleanly to 0, whereas clamping keeps them alive while inflating their amplitude by 1/√τ, destroying step direction and pinning tanh neurons into ±1 saturation walls.",
      takeaway: "In HIG, singular values below τ must always be set to zero (truncated), never clamped to τ.",
      formalization: {
        label: "Truncated Half-Inverse Gradient",
        formula: "\\Delta \\theta_{\\text{HIG}} = -\\eta\\, V \\Sigma^{-1/2}_{\\tau} U^T \\left(\\frac{\\partial \\mathcal{L}}{\\partial y}\\right)^T, \\quad (\\Sigma^{-1/2}_{\\tau})_{ii} = \\begin{cases} \\sigma_i^{-1/2} & \\sigma_i \\ge \\tau \\\\ 0 & \\sigma_i < \\tau \\end{cases}",
        note: "Exponent −1/2 sits halfway between GD (+1 on Σ / Jᵀ) and full Gauss-Newton (−1 / J⁻¹), keeping small physical modes alive without blowup.",
        citations: ["schnell2022hig"]
      }
    },
    {
      id: "step-4-hig-vs-adam-gn",
      title: "Compare HIG Against Adam & Gauss-Newton Under λ = 0.02",
      body: "In Step 3, truncating small singular values stabilized `HIG`. Now test harsher ill-conditioning (`Output Scale λ_y ≤ 0.03`, representing a `50:1` mismatch between coupled physical units like meters vs Pascals). Compare **Adam** (averages conflicting per-sample gradients blindly), **Gauss-Newton** (power `−1` spikes), and **`HIG Trunc`**: concatenating mini-batch Jacobian rows resolves cross-sample coupling cleanly, at the runtime cost of a per-step `SVD`.",
      tryPrompt: "Lower Output Scale λ_y <= 0.03 and run HIG Trunc to verify steady convergence under ill-conditioning.",
      presetPatch: { higMethod: "adam", tau: 0.04, condLambda: 0.05 },
      canvasStage: "hig",
      focusHandles: [],
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "condLambda", "tau"],
      goal: {
        prompt: "Set λ_y <= 0.03 with HIG Trunc active",
        check: (_sim, p) => Number(p.condLambda) <= 0.03 && String(p.higMethod) === "hig_truncate",
        progressText: (_sim, p) => `λ_y=${Number(p.condLambda).toFixed(2)}, ${formatMode011(String(p.higMethod))}`
      },
      whyExplanation:
        "Even with a 50× scale gap, the concatenated mini-batch Jacobian lets HIG balance both outputs jointly across samples rather than averaging conflicting gradient directions like Adam.",
      takeaway: "Half-Inverse Gradients combine full-Jacobian coupling with moderated −1/2 inversion to outperform both Adam and full Gauss-Newton on ill-conditioned physics.",
      formalization: {
        label: "Mini-Batch Concatenated Jacobian",
        formula: "J_{\\text{batch}} = \\begin{bmatrix} \\partial y_1/\\partial \\theta \\\\ \\vdots \\\\ \\partial y_B/\\partial \\theta \\end{bmatrix} \\;\\Longrightarrow\\; \\Delta \\theta_{\\text{HIG}} \\text{ optimal in } L^2",
        note: "Concatenation resolves cross-sample coupling at the cost of a per-step SVD.",
        citations: ["schnell2022hig"]
      },
      microCheck: {
        question: "In Half-Inverse Gradients (HIG), why should singular values smaller than threshold τ be set to 0 instead of clamped to τ?",
        options: [
          "Because clamping changes the output dimensionality of the neural network.",
          "Because clamping keeps unreliable noise singular vectors and amplifies them by 1/√τ, causing exploding updates and neuron saturation.",
          "Because SVD only converges when half of all singular values equal zero.",
          "Because clamping turns HIG back into diagonal Adam automatically."
        ],
        correctIndex: 1,
        hint: "What happens to the multiplier 1 / √σ when σ is clamped to a tiny value like τ = 0.001?",
        explanation:
          "1 / √0.001 ≈ 31.6. Clamping amplifies the noisiest, least reliable singular vectors massively, slamming weights into huge steps and pushing tanh activations into flat ±1 saturation walls. Zeroing them discards noise safely."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab011-q1",
      title: "GD vs. PG Scaling",
      question: "Why does adjusting a single scalar learning rate η fail to fix standard Gradient Descent on y = [λ u₀, u₁²] when λ is large?",
      options: [
        "Because raising η speeds up the flat axis while making the stiff λ-scaled axis overshoot and oscillate.",
        "Because learning rates cannot be smaller than 0.01 in floating-point arithmetic.",
        "Because Jᵀ ignores the λ factor completely.",
        "Because Adam removes all off-diagonal rotation effects automatically."
      ],
      correctIndex: 0,
      hint: "One scalar number multiplies both the flat direction and the steep direction equally.",
      explanation:
        "GD scales sensitivities proportional to σ² relative to the target optimum. A single step size η cannot simultaneously stay stable across the steep λ-scaled wall and make progress down the shallow direction.",
      presetPatch: { anisotropy: 4.5, rotDeg: 0 },
      canvasStage: "toy3",
      hudIndices: [0]
    },
    {
      id: "lab011-q2",
      title: "Adam Rotation Blind Spot",
      question: "Why does Adam still deflect off course when the narrow ravine is rotated by φ = 36°?",
      options: [
        "Adam lacks momentum buffers across time steps.",
        "Adam approximates the Hessian strictly diagonally, missing off-diagonal coupling between rotated coordinates.",
        "Adam multiplies gradients by J⁻¹ instead of Jᵀ.",
        "Adam truncates all singular values below τ = 0.1."
      ],
      correctIndex: 1,
      hint: "Check which entries of JᵀJ Adam actually stores.",
      explanation:
        "Adam keeps only element-wise squared gradients (the diagonal). When physical variables rotate or couple off the coordinate axes, a diagonal scaling cannot align with the valley floor.",
      presetPatch: { anisotropy: 4.5, rotDeg: 36 },
      canvasStage: "toy3",
      hudIndices: [0]
    },
    {
      id: "lab011-q3",
      title: "Double Diffusion in Heat Backprop",
      question: "What happens to a sharp Fourier mode k when standard autodiff backpropagates through linear heat diffusion exp(−νT k²)?",
      options: [
        "It reverses the sign of the temperature field.",
        "It multiplies by exp(+νT k²) and amplifies sensor noise immediately.",
        "It applies forward smoothing exp(−νT k²) a second time, giving exp(−2νT k²) damping that wipes out sharp edges.",
        "It leaves all high-frequency modes completely unchanged."
      ],
      correctIndex: 2,
      hint: "The forward linear operator of heat diffusion is symmetric self-adjoint.",
      explanation:
        "Because the heat operator is symmetric, its transpose in backprop applies exp(−νT k²) a second time. High wavenumbers get doubly crushed, preventing gradient descent from restoring sharp thermal corners.",
      presetPatch: { heatMode: "gd", nuT: 0.048, sigmaNoise: 0.09 },
      canvasStage: "heat",
      hudIndices: [1]
    },
    {
      id: "lab011-q4",
      title: "SIP vs. HIG Requirement",
      question: "What is the main engineering tradeoff separating Scale-Invariant Physics (SIP) from Half-Inverse Gradients (HIG)?",
      options: [
        "SIP requires an inverse physics solver P⁻¹, whereas HIG only needs a differentiable forward Jacobian plus an SVD.",
        "SIP requires an SVD of the full Hessian, whereas HIG needs no Jacobian at all.",
        "HIG only works on steady elliptic problems, whereas SIP works only on reinforcement learning.",
        "SIP cannot handle mini-batches of size > 1."
      ],
      correctIndex: 0,
      hint: "Ask which method assumes you can write P⁻¹(y + Δy) explicitly.",
      explanation:
        "SIP relies on a domain-specific or Bayesian-damped inverse solver to compute Δx_PG, which then feeds a cheap Adam proxy loss. HIG skips the inverse solver and jointly inverts NN + physics using an expensive SVD on the concatenated mini-batch Jacobian.",
      presetPatch: { heatMode: "sip_bayes", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
      hudIndices: [1]
    },
    {
      id: "lab011-q5",
      title: "The Half-Inverse Exponent",
      question: "Where does the HIG singular-value exponent (−1/2) sit conceptually?",
      options: [
        "Below Gauss-Newton (−1), amplifying small singular values even further.",
        "Above Gradient Descent (+1), damping slow modes completely.",
        "Halfway between first-order Gradient Descent (Jᵀ, exponent +1 on Σ) and full Gauss-Newton (J⁻¹, exponent −1 on Σ).",
        "Identical to finite-difference central differences."
      ],
      correctIndex: 2,
      hint: "Compare GD (σ), no-scale projection (1), HIG (σ^(−1/2)), and full inverse GN (σ^(−1)).",
      explanation:
        "HIG applies V Σ^(−1/2) Uᵀ, softening the extreme inversion of Gauss-Newton (−1) while counteracting the scale-inversion bias of GD (+1). Combined with zero-truncation below τ, it stabilizes stiff coupled physics training.",
      presetPatch: { higMethod: "hig_truncate", tau: 0.04, condLambda: 0.03 },
      canvasStage: "hig",
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-011-sip-proxy",
      title: "Stop-Gradient Proxy Loss in SIP Training",
      category: "theory",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2021pg] avoid singular Jacobians and conflicting mini-batch directions by decoupling physical inversion from network backprop. After finding `x̃ = x + Δx_PG` via the Newton step in `y` and inverse solver `P⁻¹`, the network minimizes the simple surrogate `½ ||x(θ) − stop_grad(x̃)||²` with Adam.",
      formula: "\\tilde{x} = \\operatorname{stop\\_grad}\\!\\left(x + \\mathcal{P}^{-1}(y + \\Delta y_{\\text{Newton}}; x) - x\\right)",
      citations: ["holl2021pg", "thuerey2021pbdl"]
    },
    {
      id: "dd-011-hig-osc",
      title: "HIG on Coupled Oscillators",
      category: "architecture",
      markdown:
        "On coupled RK4 harmonic-oscillator chains in [@schnell2022hig], Adam stalls due to multi-mode stiffness and Gauss-Newton explodes with saturated activations. Truncated Half-Inverse Gradients achieve up to **4 orders of magnitude lower training loss** while keeping neuron activation histograms centered and unsaturated.",
      citations: ["schnell2022hig"]
    }
  ],
  initSim(params): Lab011Sim {
    const rotDeg = clamp(Number(params.rotDeg ?? 28), -60, 60);
    const sim: Lab011Sim = {
      rotDeg,
      toyPaths: runToy3SpaceComparison({ lambda: 3.2, rotDeg, steps: 16 }),
      heatRes: runHeatSipComparison({ nuT: 0.045, sigmaNoise: 0.08, mode: "naive_inv" }),
      higRes: runHigToyOptimization({ condLambda: 0.05, tau: 0.04, method: "hig_clamp", steps: 24 }),
      lastKey: ""
    };
    ensureSim011(sim, params);
    return sim;
  },
  getHud(sim, params): HudMetric[] {
    ensureSim011(sim, params);
    const ratio = sim.toyPaths.finalDist.gd / Math.max(1e-4, sim.toyPaths.finalDist.pg);
    return [
      { label: "GD / PG Ratio", value: `${ratio.toFixed(1)}×`, tone: ratio >= 3 ? "green" : "ink" },
      { label: "Heat MSE", value: sim.heatRes.mse.toFixed(3), tone: sim.heatRes.mse < 0.08 ? "green" : "red" },
      { label: "HIG Loss", value: sim.higRes.finalLoss.toExponential(1), tone: sim.higRes.finalLoss < 0.08 ? "green" : "amber" },
      { label: "Sat. Neurons", value: `${(sim.higRes.saturationFraction * 100).toFixed(0)}%`, tone: sim.higRes.saturationFraction > 0.35 ? "red" : "green" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = String(state.canvasStage ?? "toy3");
    if (stage !== "toy3") return [];
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const geo = computeToy3PlotGeo(panels.left);
    const r = Math.max(32, geo.side * 0.42);
    const rad = (state.sim.rotDeg * Math.PI) / 180;
    return [{ id: "rot-handle", x: geo.cx + Math.cos(-rad) * r, y: geo.cy + Math.sin(-rad) * r, radius: 11, label: "Angle φ" }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab011Sim) {
    if (handleId === "rot-handle") {
      const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
      const geo = computeToy3PlotGeo(panels.left);
      const ang = (-Math.atan2(ctx.y - geo.cy, ctx.x - geo.cx) * 180) / Math.PI;
      sim.rotDeg = clamp(Math.round(ang / 2) * 2, -60, 60);
      sim.lastKey = "";
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab011Sim>) {
    ensureSim011(state.sim, state.params);
    const stage = String(state.canvasStage ?? (state.mode === "sandbox" ? "hig" : "toy3"));
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });

    if (stage === "toy3") {
      draw3SpacePanel(ctx, toSafeRect(panels.left, safe), state.sim.toyPaths, Number(state.params.anisotropy ?? 3.2), state.sim.rotDeg);
      drawDistanceBars(ctx, toSafeRect(panels.right, safe), state.sim.toyPaths);
      const geo = computeToy3PlotGeo(panels.left);
      for (const h of this.getHandles?.(safe, state) ?? []) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue,
          bounds: { x: geo.innerX, y: geo.innerY + geo.legendH, w: geo.innerW, h: Math.max(40, geo.innerH - geo.legendH) }
        });
      }
      if (panels.left.h >= 240 && geo.innerH >= 160) {
        drawBadge(
          ctx,
          "Drag angle handle to rotate ravine",
          geo.cx,
          geo.innerY + geo.innerH - 10,
          PALETTE.purple,
          { bounds: { x: geo.innerX, y: geo.innerY, w: geo.innerW, h: geo.innerH } }
        );
      }
    } else if (stage === "heat") {
      drawHeatPanel(ctx, toSafeRect(panels.left, safe), state.sim.heatRes, String(state.params.heatMode ?? "sip_bayes"));
      drawSpectrumAndHigLoss(ctx, toSafeRect(panels.right, safe), state.sim.heatRes, state.sim.higRes, "heat");
    } else {
      drawHigLossPanel(ctx, toSafeRect(panels.left, safe), state.sim.higRes, String(state.params.higMethod ?? "hig_truncate"));
      drawSpectrumAndHigLoss(ctx, toSafeRect(panels.right, safe), state.sim.heatRes, state.sim.higRes, "hig");
    }
  },
  Inspector: Lab011Inspector
};
