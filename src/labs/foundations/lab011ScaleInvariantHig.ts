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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: SIP & HIG Gradients",
      body: "Imagine steering a heavy ship with two rudders: one huge rudder swings the bow wildly at the slightest touch, while a tiny trim tab barely nudges the hull. In this lab, you will explore why steep physical scale gaps stall standard gradient descent and Adam, how Bayesian inverse solvers (SIP) cure double-blurring in heat conduction, and how truncated Half-Inverse Gradients (HIG) generalize safely without needing a hand-crafted inverse.",
      callout: "See why gradient descent and diagonal Adam stall on stiff rotated physics, how Bayesian-damped SIP recovers heat spectra, and why Half-Inverse Gradients truncate rather than clamp small singular values.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-problem-3spaces",
      kicker: "Stiff Inverse Physics",
      title: "The Stiff Inverse-Physics Problem and Three Spaces",
      body: "Training a neural network through a physics simulator links **three spaces**: **parameter space** $\\theta$ (network weights), **physical state space** $x = f(\\theta)$ (inputs entering the simulator, like an initial heat pulse), and **target output space** $y = \\mathcal{P}(x)$ compared against goal $y^*$.\n\nConsider the toy map $y = [\\lambda u_0,\\; u_1^2]$ with **scale factor** $\\lambda = 3.4$. Because squared-error curvature scales as $\\lambda^2$, the Hessian condition number shoots up as $\\kappa(J^T J) \\propto \\lambda^2$ (at $\\lambda = 4$, that is a `16:1` steepness gap!), carving a narrow **ill-conditioned ravine**. On screen, red **Gradient Descent** (**GD**) bounces across steep canyon walls and stalls far from $x^*$, while green **Physics Gradients** (**PG**) step straight toward $y^*$ in output space and invert cleanly back to $x^*$. Next, we tilt that canyon to test adaptive optimizers.",
      callout: "Three spaces ($\\theta \\to x \\to y$): condition number $\\kappa \\propto \\lambda^2$ stalls red GD while green PG steps in output space and inverts back.",
      presetPatch: { anisotropy: 3.4, rotDeg: 0 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-rotation-adam",
      kicker: "Coupled Coordinates",
      title: "Why Rotation Breaks Both GD and Diagonal Adam",
      body: "Slide 1 showed an axis-aligned canyon where steep and flat modes lined up neatly with horizontal and vertical axes. Real physical fields rarely stay uncoupled: velocity, pressure, and temperature mix diagonally across space. Here we rotate the ravine by angle $\\phi = 36^\\circ$ so stiff and flat directions couple together, governed by the **Jacobian** $J = \\partial y / \\partial x$ and rotated curvature $H(\\phi) = R(\\phi)^T \\Sigma^2 R(\\phi)$.\n\nWhy do standard optimizers stall here? First-order **GD** (red) multiplies output errors by $J^T$, multiplying steep axes by $\\lambda$ a second time while starving flat axes. Adaptive **Adam** (amber dashed) rescales each coordinate separately via a diagonal variance buffer $\\mathrm{diag}(H)^{-1/2}$.\n\nOnce the valley tilts by $\\phi = 36^\\circ$, diagonal scaling misses the off-diagonal cross-terms and deflects off course. On the right **Final Distance to Target After 16 Steps** chart, only full-inversion methods like purple **Gauss-Newton** (**GN**) and green **PG** land near $x^*$. Next, we watch this exact stiffness strike a real PDE.",
      callout: "Compare all four paths (GD red, Adam amber, GN purple, PG green): rotating the ravine defeats diagonal Adam.",
      presetPatch: { anisotropy: 3.8, rotDeg: 36 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 },
      manimVideo: {
        src: "manim/lab011_rotated_ravine_adam_svd.mp4",
        caption:
          "Rotating an ill-conditioned 3D loss canyon by 36° couples the axes so GD ricochets and diagonal Adam deflects off course, whereas SVD preconditioning rounds the valley into an isotropic bowl."
      }
    },
    {
      id: "intro-3-heat-preview",
      kicker: "Inverse PDE Conditioning",
      title: "Real PDE Example: Why Backprop Through Heat Blurs Twice",
      body: "Slides 1 and 2 studied a `2`-variable canyon. Now watch the same stiffness hit a real PDE: **1D inverse heat conduction** on a periodic metal ring ($s \\in [0, 2\\pi]$). Forward diffusion smooths sharp corners of the true starting temperature (dashed black `True`) into blurry, noisy sensor readings (gray `Obs`). In **Fourier mode** space, where wavenumber $k$ counts spatial ripples, forward heat shrinks each mode by $a_k = e^{-\\nu T k^2}$ (diffusivity $\\nu$ times elapsed time $T$).\n\nNow watch what happens when standard backpropagation tries to recover the sharp pulse from blurry readings. Because linear heat diffusion is symmetric ($A^T = A$), multiplying by the transpose during backprop applies $a_k$ a *second* time! That creates **double damping** $a_k^2 = e^{-2\\nu T k^2}$, erasing sharp edges twice as hard on orange `Recon` and dropping the right log-scale spectrum $|c_k|$ far below truth.\n\nBoth double blurring under GD and noise explosions under naive division $1/a_k$ are **inverse-optimization artifacts**, not real thermal physics. Next, we preview two principled remedies.",
      callout: "Standard backprop blurs high-$k$ thermal edges twice ($e^{-2\\nu T k^2}$), while naive division explodes sensor noise ($e^{+\\nu T k^2}$).",
      presetPatch: { nuT: 0.045, sigmaNoise: 0.09, heatMode: "gd" },
      canvasStage: "heat",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Two Remedies",
      title: "Two Fixes: Inverse Solver (SIP) vs. General Half-Inverse (HIG)",
      body: "Slide 3 exposed the core dilemma of stiff inverse physics: standard gradient descent crushes high-frequency detail via double blurring, whereas an unregularized inverse blows up tiny sensor noise into huge spikes. How can neural networks train accurately across steep physical scales without exploding?\n\nThis lab explores two complementary remedies building on Lab `0.10`. First, when a domain inverse solver $\\mathcal{P}^{-1}$ is available, **Scale-Invariant Physics** (**SIP**) takes a target-space Newton step $\\Delta x_{\\mathrm{PG}} = \\mathcal{P}^{-1}(y_0 + \\eta(y^* - y_0)) - x_0$ with a **Bayesian-damped inverse** (green `Recon` on screen right now) that recovers sharp edges while quieting noisy high frequencies. Second, when no hand-crafted $\\mathcal{P}^{-1}$ exists, **Half-Inverse Gradients** (**HIG**) take a **Singular Value Decomposition** (**SVD**) of the joint Jacobian and apply truncated exponent $-1/2$ ($V \\Sigma_\\tau^{-1/2} U^T$). Next, you will put rotated ravines, noisy heat inversion, and `HIG` truncation to the test.",
      callout: "Step 1 stresses rotated ravines; Step 2 cures heat inversion with Bayesian SIP; Steps 3 and 4 generalize safely via truncated HIG.",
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
      body: "Right now, the gray loss contours on the left are nearly round because the scale factor sits near unity ($\\lambda = 1.4$, tilt $\\phi = 28^\\circ$), so red **GD**, amber **Adam**, purple **GN**, and green **PG** all make reasonable progress toward $x^*$.\n\nA colleague examines this mild baseline and claims two things: first, that ordinary Gradient Descent stays reasonably close to Physics Gradients across any physical scale ratio $\\lambda$; and second, that rotating the canyon via the purple **Angle** handle leaves diagonal Adam unaffected because Adam adapts each coordinate automatically. Put both claims to the test and find a strongly anisotropic regime where GD stalls while PG finishes at least `3x` closer to $x^*$.",
      tryPrompt: "Falsify the colleague's scaling claim by finding an anisotropic regime where GD stalls and PG lands at least `3x` closer to $x^*$, while testing how rotation affects diagonal Adam.",
      presetPatch: { anisotropy: 1.4, rotDeg: 28 },
      canvasStage: "toy3",
      focusHandles: ["rot-handle"],
      hudIndices: [0],
      visibleControls: ["anisotropy", "rotDeg"],
      goal: {
        prompt: "Find a stiff anisotropic regime where GD stalls and PG finishes at least `3x` closer to $x^*$ than GD.",
        hint: "Because the canyon's condition number grows quadratically as $\\kappa(J^T J) \\propto \\lambda^2$, what happens to GD's progress along the flat axis as scale factor $\\lambda$ climbs far above `1.4`?",
        check: (sim, p) => {
          ensureSim011(sim, p);
          return Number(p.anisotropy) >= 4.0 && sim.toyPaths.finalDist.pg < sim.toyPaths.finalDist.gd / 3;
        },
        progressText: (sim, p) => {
          ensureSim011(sim, p);
          return `λ=${Number(p.anisotropy).toFixed(1)}, GD/PG=${(sim.toyPaths.finalDist.gd / Math.max(1e-4, sim.toyPaths.finalDist.pg)).toFixed(1)}×`;
        }
      },
      microCheck: {
        question:
          "On a strongly stretched and rotated ravine ($\\lambda = 4.5$, $\\phi = 36^\\circ$), why does diagonal Adam still bend away from the shortest path to $x^*$?",
        options: [
          "Adam clips gradient magnitudes whenever the rotation angle exceeds `20` degrees.",
          "Adam rescales strictly along coordinate axes using diagonal second moments, missing the off-diagonal coupling created by rotation.",
          "Adam multiplies output errors by $J^{-1}$, which diverges on smooth quadratic ravines.",
          "Adam disables its first-moment momentum term whenever $\\lambda > 3$."
        ],
        correctIndex: 1,
        hint: "Which entries of the rotated curvature matrix $H(\\phi) = R^T \\Sigma^2 R$ can an elementwise per-coordinate variance estimate actually capture?",
        explanation:
          "Because Adam maintains one scalar running variance per coordinate, it preconditions strictly along the horizontal and vertical axes. Rotating the steep valley introduces off-diagonal coupling $(\\sigma_1^2 - \\sigma_2^2)\\sin\\phi\\cos\\phi$ in $J^T J$ that diagonal scaling cannot undo."
      },
      whyExplanation:
        "You just refuted both claims in real time. Because squared-error curvature grows as $\\lambda^2$, any scalar learning rate small enough to avoid oscillating across the steep walls stalls along the flat valley floor once $\\lambda \\ge 4.0$. Meanwhile, rotating the axes couples both coordinates so diagonal Adam deflects off-axis, whereas Physics Gradients invert the physical map cleanly in output space. The honest tradeoff: exact PG relies on having a fast, well-behaved physical inverse $\\mathcal{P}^{-1}$.",
      takeaway: "First-order GD amplifies steep directions while starving flat physical modes, and coordinate rotation defeats purely diagonal adaptive scaling.",
      formalization: {
        label: "Physics Gradient (PG) Update",
        formula: "\\Delta x_{\\text{PG}} = \\mathcal{P}^{-1}\\!\\left(y_0 + \\eta (y^* - y_0)\\right) - x_0",
        note: "Takes a Newton step in target space $y$ before inverting through the physical operator.",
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
          body: "Step 1 tested two coupled variables; a real PDE field couples dozens of spatial **Fourier modes** $k$, where higher $k$ means sharper temperature corners. Forward heat conduction damps every mode by $a_k = e^{-\\nu T k^2}$. On the right logarithmic spectrum plot $|c_k|$, the dashed black line shows the true temperature spectrum falling smoothly with $k$, while white measurement sensor noise stays flat across all wavenumbers.\n\nWatch why both naive extremes fail. Standard backpropagation (**GD**) multiplies by $a_k$ a second time ($a_k^2 = e^{-2\\nu T k^2}$), flattening high-$k$ corners twice into the blurry orange curve. Going to the opposite extreme (**Naive Inv**) divides every noisy observation by $a_k$, multiplying tiny high-$k$ sensor errors by $e^{+\\nu T k^2}$ and turning them into violent jagged oscillations. Those spikes are strictly an **ill-posed numerical inversion artifact**, not real heat fluctuations.",
          callout: "True physical thermal energy falls off at high $k$, whereas white sensor noise stays flat across the spectrum.",
          presetPatch: { heatMode: "gd", nuT: 0.048, sigmaNoise: 0.12 },
          canvasStage: "heat",
          hudIndices: [1],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        },
        {
          id: "bridge-011-heat-b",
          kicker: "Concept Bridge 2B",
          title: "Wiener-Damped SIP and stop_gradient Proxy Loss",
          body: "Concept Bridge 2A showed why we need to invert low-to-mid frequencies cleanly while quieting noisy high frequencies. **Scale-Invariant Physics** (**SIP**) replaces naive division $1 / a_k$ with a **Bayesian / Wiener signal-to-noise filter**: $a_k / (a_k^2 + \\sigma_n^2 / p_k)$, where $\\sigma_n^2$ is sensor noise variance and $p_k$ is expected signal power at mode $k$.\n\nDo a quick gut check at both limits. Where true signal dominates noise ($a_k^2 \\gg \\sigma_n^2 / p_k$), the noise term vanishes and the filter recovers the exact inverse $1 / a_k$. Where noise dominates ($a_k^2 \\ll \\sigma_n^2 / p_k$), the denominator wins and smoothly damps toward `0`.\n\nHow does a neural network learn from that clean physical update without getting blurred twice by backprop? SIP computes the physical target state $\\tilde{x} = x + \\Delta x_{\\text{PG}}$ once, freezes it with a `stop_gradient` barrier, and trains weights $\\theta$ with ordinary Adam on the decoupled proxy loss $\\frac{1}{2}\\|x(\\theta) - \\operatorname{stop\\_grad}(\\tilde{x})\\|^2$. Next, test all three heat inversion modes under live sensor noise.",
          callout: "Decoupling solver inversion from Adam via a stop-gradient proxy target avoids double-blurring through the PDE.",
          presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
          canvasStage: "heat",
          hudIndices: [1],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, under active sensor noise ($\\sigma = 0.12$), **Naive Inv** divides noisy temperature readings directly by $e^{-\\nu T k^2}$. Because sensor noise sits in the high-$k$ tail where $e^{-\\nu T k^2}$ is tiny, the red reconstruction erupts into jagged spikes (an **ill-posed numerical inversion artifact**) and drives the purple spectrum curve skyward on the right.\n\nAn engineer claims that under nonzero measurement noise you face an unavoidable binary tradeoff: either live with double-blurred corners from standard backprop (`GD`), or eliminate sensor noise completely before sharp inversion is possible. Falsify that binary claim while keeping sensor noise active by finding an inversion method that recovers the sharp dashed black target below `0.08` MSE, then sweep sensor noise to see how the frequency cutoff adapts.",
      tryPrompt: "Falsify the binary-choice claim under active sensor noise by recovering the sharp thermal profile below `0.08` MSE without high-frequency noise blowup.",
      presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
      focusHandles: [],
      hudIndices: [1],
      visibleControls: ["heatMode", "sigmaNoise"],
      goal: {
        prompt: "Recover a clean, sharp thermal profile (`MSE < 0.08`) under active sensor noise without high-frequency blowup.",
        hint: "In the spectral filter $a_k / (a_k^2 + \\sigma_n^2 / p_k)$, which inversion method approximates $1/a_k$ on signal-dominated modes while smoothly damping noise-dominated high wavenumbers?",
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
        "You just refuted the binary-choice claim using optimal signal-to-noise regularization. The Wiener weight $a_k / (a_k^2 + \\sigma_n^2 / p_k)$ behaves like the exact inverse $1 / a_k$ on strong low-to-mid thermal modes so sharp edges return, yet rolls off smoothly to zero wherever noise overwhelms the exponentially attenuated heat signal. That supplies clean `stop_gradient` proxy targets for neural training. The honest tradeoff: Wiener damping requires estimating noise-to-signal ratio $\\sigma_n^2 / p_k$ and still cannot recover ultra-high-$k$ details permanently buried beneath the sensor noise floor.",
      takeaway: "Bayesian-damped SIP recovers sharp low-to-mid physical frequencies while smoothly suppressing noise-dominated high wavenumbers.",
      formalization: {
        label: "Wiener-Damped Inverse Heat Kernel",
        formula: "\\hat{x}_k^{\\text{SIP}} = \\frac{e^{-\\nu T k^2}}{e^{-2\\nu T k^2} + \\sigma_n^2 / \\sigma_k^2}\\,\\hat{y}_k",
        note: "Used with a stop-gradient proxy loss $\\frac{1}{2}\\|x - \\tilde{x}\\|^2$ to train neural inverse networks cleanly across mini-batches.",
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
          body: "Step 2 needed a hand-crafted inverse heat solver $\\mathcal{P}^{-1}$. What if your physics simulator is a messy nonlinear multi-body or fluid solver where writing $\\mathcal{P}^{-1}$ is impossible? **Half-Inverse Gradients** (**HIG**) remove that requirement by factoring the joint network-plus-physics Jacobian $J = \\partial y / \\partial \\theta$ via a **Singular Value Decomposition** (**SVD**): $J = U \\Sigma V^T$, where $U$ lists orthogonal output directions, $V$ lists orthogonal weight directions, and diagonal $\\Sigma$ lists positive **singular values** $\\sigma_i$.\n\nCompare the exponent applied to $\\Sigma$: standard **GD** uses $J^T = V \\Sigma^{+1} U^T$ (exponent `+1`, starving small modes), while aggressive **Gauss-Newton** (**GN**) uses $J^{-1} = V \\Sigma^{-1} U^T$ (exponent `-1`, blowing up tiny singular values). **HIG** sits halfway between them with exponent **`-1/2`** ($V \\Sigma^{-1/2} U^T$), lifting weak physical modes without full Gauss-Newton fragility. On the left chart, we track $\\log_{10}$ training loss across `24` steps.",
          callout: "Exponent $-1/2$ sits halfway between GD ($+1$) and aggressive Gauss-Newton ($-1$), balancing slow and fast modes cleanly.",
          presetPatch: { higMethod: "gn", tau: 0.04, condLambda: 0.05 },
          canvasStage: "hig",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        },
        {
          id: "bridge-011-hig-b",
          kicker: "Concept Bridge 3B",
          title: "Clamping vs. Truncating Tiny Singular Values (and tanh Death)",
          body: "Concept Bridge 3A introduced the $-1/2$ singular-value power inside HIG. One implementation choice separates rapid convergence from total network death: what should we do with tiny noise-dominated singular values below cutoff threshold $\\tau$ ($\\sigma_i < \\tau$)?\n\nThe tempting naive fix is **clamping** tiny singular values up to floor $\\tau$ instead of dropping them. Do a quick gut check at $\\tau = 0.004$: clamping still divides by $\\sqrt{0.004}$, amplifying a pure noise vector by nearly `16x` into a giant weight jump!\n\nOn the right **Neuron Activation Histogram**, those exploding jumps slam hidden `tanh` neurons against the red **`-1` and `+1` saturation walls**, where local derivative $1 - \\tanh^2(z) \\approx 0$ kills future learning (an **optimization gradient-death artifact**). **Truncating** instead zeroes all modes with $\\sigma_i < \\tau$, discarding unreliable noise safely while keeping neurons centered in the healthy blue zone.",
          callout: "Watch the red edge bars at `-1` and `+1` on the right activation histogram whenever singular-value clamping amplifies noise.",
          presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
          canvasStage: "hig",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the batch update runs with clamping at cutoff $\\tau = 0.004$: the red loss curve stalls on the left while hidden `tanh` activations pile up against the red **`±1` dead saturation bars** on the right histogram.\n\nA colleague sees the stalled loss and argues that clamping small singular values to $\\tau = 0.004$ already prevents division by zero, so lowering $\\tau$ even closer to zero should unlock fine physical detail and lower loss faster. Falsify their claim on the live optimizer by curing `tanh` neuron saturation and driving final training loss cleanly below `0.08`.",
      tryPrompt: "Falsify the colleague's claim by eliminating `±1` tanh saturation collapse and driving final training loss below `0.08`.",
      presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
      canvasStage: "hig",
      focusHandles: [],
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "tau", "condLambda"],
      goal: {
        prompt: "Eliminate `tanh` neuron saturation and reach final training loss below `0.08` with properly regularized Half-Inverse Gradients.",
        hint: "What amplification factor $1/\\sqrt{\\tau}$ does clamping apply to a noise mode at $\\tau = 0.004$, and how does zero-truncating modes below a clean noise threshold $\\tau$ prevent `tanh` saturation?",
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
        "You just refuted the clamping claim and proved why zero-truncation is mandatory in HIG. Tiny singular values point along directions dominated by numerical or batch noise; clamping keeps those garbage vectors alive while amplifying them by $1/\\sqrt{\\tau} \\approx 15.8\\times$ (and shrinking $\\tau$ makes that blowup even worse!), blasting weights into the flat tails of `tanh` where $1 - \\tanh^2(z) \\approx 0$. Zeroing modes below a clean noise cutoff ($\\tau \\ge 0.03$) discards noise safely. The honest tradeoff: setting $\\tau$ too high drops genuine weak physical modes and slows convergence.",
      takeaway: "In HIG, singular values below the noise threshold $\\tau$ must always be truncated to zero rather than clamped to $\\tau$.",
      formalization: {
        label: "Truncated Half-Inverse Gradient",
        formula: "\\Delta \\theta_{\\text{HIG}} = -\\eta\\, V \\Sigma^{-1/2}_{\\tau} U^T \\left(\\frac{\\partial \\mathcal{L}}{\\partial y}\\right)^T, \\quad (\\Sigma^{-1/2}_{\\tau})_{ii} = \\begin{cases} \\sigma_i^{-1/2} & \\sigma_i \\ge \\tau \\\\ 0 & \\sigma_i < \\tau \\end{cases}",
        note: "Exponent $-1/2$ sits halfway between GD ($+1$ on $\\Sigma / J^T$) and full Gauss-Newton ($-1 / J^{-1}$), keeping weak physical modes alive without noise blowup.",
        citations: ["schnell2022hig"]
      }
    },
    {
      id: "step-4-hig-vs-adam-gn",
      title: "Stress-Test HIG Under Severe Physical Unit Mismatch",
      body: "In Step 3, zero-truncation cured `tanh` saturation at moderate output conditioning ($\\lambda_y = 0.05$). Real multi-physics networks routinely span much wider unit gaps, such as predicting velocity (order `1 m/s`) alongside scaled pressure (order `0.02` units), a `50:1` mismatch across coupled outputs.\n\nRight now, **Adam** is running at moderate conditioning. A deep-learning practitioner argues that because Adam normalizes per-weight gradient variances adaptively, it handles severe multi-physics unit mismatches (`33:1` or stronger) just as effectively as joint-Jacobian SVD methods without needing mini-batch Jacobian concatenation. Stress-test that claim in the extreme output-scale mismatch regime and find a batch update rule that converges cleanly without saturating activations.",
      tryPrompt: "Stress-test Adam in a severe multi-physics output-scale mismatch (`>= 33:1`) and find a batch update rule that converges steadily without saturating activations.",
      presetPatch: { higMethod: "adam", tau: 0.04, condLambda: 0.05 },
      canvasStage: "hig",
      focusHandles: [],
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "condLambda", "tau"],
      goal: {
        prompt: "Enter the severe output-scale mismatch regime (`>= 33:1` scale gap) and demonstrate steady, unsaturated convergence.",
        hint: "When shrinking output scale $\\lambda_y$ creates a harsh `>= 33:1` unit gap with conflicting per-sample gradients, which batch update rule concatenates mini-batch Jacobians and safely zeroes noise modes below $\\tau$?",
        check: (_sim, p) => Number(p.condLambda) <= 0.03 && String(p.higMethod) === "hig_truncate",
        progressText: (_sim, p) => `λ_y=${Number(p.condLambda).toFixed(2)}, ${formatMode011(String(p.higMethod))}`
      },
      whyExplanation:
        "You just refuted the practitioner's claim under a `33x` to `100x` physical unit gap. Because Adam averages opposing per-sample gradients before applying purely diagonal weight scaling, it plateaus under severe coupled mismatch, while full Gauss-Newton risks spikes. Stacking per-sample Jacobians into one concatenated mini-batch matrix lets truncated HIG resolve cross-sample coupling jointly with the moderated $-1/2$ exponent. The honest systems tradeoff: HIG pays a per-step SVD cost ($O(B^2 d)$), making it ideal for stiff compact-to-medium physics models rather than huge billion-parameter backbones. Next, Lab `0.12` pits differentiable physics gradients against reinforcement learning on optimal control.",
      takeaway: "Half-Inverse Gradients combine concatenated mini-batch Jacobians with moderated $-1/2$ inversion to beat both Adam and Gauss-Newton on stiff coupled physics.",
      formalization: {
        label: "Mini-Batch Concatenated Jacobian",
        formula: "J_{\\text{batch}} = \\begin{bmatrix} \\partial y_1/\\partial \\theta \\\\ \\vdots \\\\ \\partial y_B/\\partial \\theta \\end{bmatrix} \\;\\Longrightarrow\\; \\Delta \\theta_{\\text{HIG}} \\text{ optimal in } L^2",
        note: "Concatenation resolves cross-sample gradient conflicts at the honest runtime cost of a per-step SVD.",
        citations: ["schnell2022hig"]
      },
      microCheck: {
        question: "In Half-Inverse Gradients (`HIG`), why must singular values smaller than threshold $\\tau$ be set to `0` instead of clamped to $\\tau$?",
        options: [
          "Because clamping alters the output dimension of the concatenated Jacobian matrix.",
          "Because clamping preserves unreliable noise singular vectors and amplifies them by $1/\\sqrt{\\tau}$, causing huge weight jumps and `tanh` neuron saturation.",
          "Because clamping breaks the orthogonality of $U$ and $V$, turning the update into an ascent direction.",
          "Because clamping converts HIG automatically back into diagonal Adam."
        ],
        correctIndex: 1,
        hint: "What amplification multiplier $1/\\sqrt{\\sigma}$ does clamping apply when a tiny noise singular value $\\sigma$ is floored to $\\tau = 0.001$?",
        explanation:
          "Since $1/\\sqrt{0.001} \\approx 31.6$, clamping boosts the noisiest, least reliable singular vectors massively, slamming weights into huge steps and pinning `tanh` activations against flat $\\pm 1$ saturation walls. Zeroing them discards noise safely."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab011-q1",
      title: "GD vs. PG Condition Number Scaling",
      question: "In the toy physical map $y = [\\lambda u_0,\\; u_1^2]$, suppose scale factor $\\lambda$ triples from $2$ to $6$. How does the local Hessian condition number $\\kappa(J^T J)$ scale, and why can no single scalar learning rate $\\eta$ save Gradient Descent?",
      options: [
        "Condition number grows `9x` ($\\propto \\lambda^2$), so any $\\eta$ small enough to keep the steep $\\lambda$-wall stable crawls `9x` slower along the flat valley floor.",
        "Condition number grows `3x` ($\\propto \\lambda$), and halving $\\eta$ fixes both axes simultaneously.",
        "Condition number stays unchanged because $J^T$ cancels out linear scaling factors automatically.",
        "Condition number shrinks by `9x` because larger $\\lambda$ strengthens gradients along both axes."
      ],
      correctIndex: 0,
      hint: "Since local curvature along $u_0$ enters $J^T J$ as $\\lambda^2$, by what factor does $\\kappa$ change when $\\lambda$ triples, and can one scalar $\\eta$ rescale two axes differently?",
      explanation:
        "Tripling $\\lambda$ multiplies the steep eigenvalue $\\lambda^2$ by `9x`, raising the stability ceiling $\\eta < 2/\\lambda_{\\max}$ ninefold tighter. One scalar learning rate multiplies both axes equally, starving progress along the flat direction.",
      presetPatch: { anisotropy: 4.5, rotDeg: 0 },
      canvasStage: "toy3",
      hudIndices: [0]
    },
    {
      id: "lab011-q2",
      title: "Adam Rotation Blind Spot at 45 Degrees",
      question: "A stiff 2D ravine with singular values $\\sigma_1 = 5$ and $\\sigma_2 = 1$ is rotated by $\\phi = 45^\\circ$. A teammate claims diagonal Adam will still rescale the steep and flat directions properly. What is the exact flaw in their claim?",
      options: [
        "Adam loses its momentum buffer whenever coordinates are rotated past `30` degrees.",
        "At $\\phi = 45^\\circ$, the diagonal of $H = R^T \\Sigma^2 R$ equals $\\frac{\\sigma_1^2 + \\sigma_2^2}{2} I$, giving identical scaling on both axes and missing all off-diagonal coupling.",
        "Rotating the ravine makes the Jacobian singular ($\\det J = 0$), causing division by zero in Adam.",
        "Adam applies $J^{-1}$ along the horizontal axis and $J^T$ along the vertical axis."
      ],
      correctIndex: 1,
      hint: "Compute the diagonal entries of $H(45^\\circ) = R(45^\\circ)^T \\mathrm{diag}(\\sigma_1^2, \\sigma_2^2) R(45^\\circ)$: do the two coordinates even see different variances?",
      explanation:
        "At $\\phi = 45^\\circ$, $\\cos^2 45^\\circ = \\sin^2 45^\\circ = 1/2$, so both diagonal entries of $H$ equal $(\\sigma_1^2 + \\sigma_2^2)/2 = 13$. A purely diagonal preconditioner therefore degenerates into isotropic scalar scaling and fails to invert the off-diagonal cross-terms.",
      presetPatch: { anisotropy: 4.5, rotDeg: 36 },
      canvasStage: "toy3",
      hudIndices: [0]
    },
    {
      id: "lab011-q3",
      title: "Double Diffusion in Heat Backprop",
      question: "In 1D periodic heat conduction, suppose forward diffusion shrinks Fourier mode $k$ by $a_k = e^{-\\nu T k^2} = 0.1$. Compare the effective spectral gain applied to that mode by standard reverse-mode backprop (`GD`) versus unregularized `Naive Inv`.",
      options: [
        "GD amplifies the mode by `10x` while Naive Inv damps it to `0.1`.",
        "Both GD and Naive Inv recover exact unit gain (`1.0`) whenever sensor noise is Gaussian.",
        "GD damps the mode twice to $a_k^2 = 0.01$ (erasing sharp edges), while Naive Inv multiplies sensor noise at mode $k$ by $1/a_k = 10\\times$.",
        "GD leaves mode $k$ unchanged (`1.0`) while Naive Inv zeroes out every mode with $a_k < 0.5$."
      ],
      correctIndex: 2,
      hint: "Because linear heat diffusion is symmetric self-adjoint ($A^T = A$), what power of $a_k = 0.1$ appears in $A^T A$ versus $A^{-1}$?",
      explanation:
        "Standard backprop multiplies forward damping $a_k = 0.1$ by transpose $A^T = A$, squaring attenuation to $a_k^2 = 0.01$ and wiping out sharp corners. Naive inversion divides by $a_k$, multiplying additive noise by $1/0.1 = 10\\times$ (and much worse at higher $k$).",
      presetPatch: { heatMode: "gd", nuT: 0.048, sigmaNoise: 0.09 },
      canvasStage: "heat",
      hudIndices: [1]
    },
    {
      id: "lab011-q4",
      title: "Choosing Between SIP and HIG",
      question: "You need to train a neural controller through a complex nonlinear multi-body fluid simulator where writing an analytical or Bayesian inverse solver $\\mathcal{P}^{-1}$ is infeasible, but reverse-mode Jacobians exist. Which method applies and what is its main systems cost?",
      options: [
        "SIP applies directly because its `stop_gradient` proxy loss removes the need for $\\mathcal{P}^{-1}$.",
        "Neither applies; only model-free random search can train without an analytical inverse.",
        "SIP applies using finite-difference stencils, incurring zero extra linear algebra cost.",
        "Truncated HIG applies because it requires only the differentiable forward Jacobian, trading a per-step SVD of the concatenated mini-batch Jacobian for scale invariance."
      ],
      correctIndex: 3,
      hint: "Which method requires a domain-specific inverse physics solver $\\mathcal{P}^{-1}$, versus factoring the joint mini-batch forward Jacobian $J = U\\Sigma V^T$ directly?",
      explanation:
        "SIP relies on a domain-specific or Wiener-regularized inverse solver $\\mathcal{P}^{-1}$ to generate proxy targets $\\tilde{x}$. HIG removes that requirement by taking a truncated SVD of the concatenated mini-batch forward Jacobian at the honest runtime cost of per-step SVD linear algebra.",
      presetPatch: { heatMode: "sip_bayes", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
      hudIndices: [1]
    },
    {
      id: "lab011-q5",
      title: "Comparing Singular-Value Exponents (+1, -1/2, -1)",
      question: "Suppose a valid physical mode has singular value $\\sigma = 0.01$ (above noise threshold $\\tau$). Compare the multiplier applied to that mode's output error by `GD` ($\\sigma^{+1}$), `HIG` ($\\sigma^{-1/2}$), and `Gauss-Newton` ($\\sigma^{-1}$).",
      options: [
        "GD applies `100`, HIG applies `10`, and Gauss-Newton applies `0.01`.",
        "GD applies `0.01`, HIG applies `0.1`, and Gauss-Newton applies `1.0`.",
        "GD applies `0.01` (starving the mode), HIG applies `10` (lifting it moderately), and Gauss-Newton applies `100` (risking aggressive overshoot).",
        "All three apply `1.0` once $\\sigma$ lies above the truncation threshold $\\tau$."
      ],
      correctIndex: 2,
      hint: "Evaluate $0.01^{+1}$, $0.01^{-1/2} = 1/\\sqrt{0.01}$, and $0.01^{-1} = 1/0.01$: which method sits at the geometric midpoint?",
      explanation:
        "At $\\sigma = 0.01$, GD damps the mode by `0.01`, full Gauss-Newton amplifies it `100x` (fragile under nonlinearity or residual noise), and HIG applies $1/\\sqrt{0.01} = 10$, sitting at the geometric midpoint between the two extremes.",
      presetPatch: { higMethod: "hig_truncate", tau: 0.04, condLambda: 0.03 },
      canvasStage: "hig",
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-011-intro-1",
      slideIds: ["intro-0-overview", "intro-1-problem-3spaces"],
      title: "Three Spaces (θ → x → y), Condition Number & GD Convergence Rate",
      category: "theory",
      markdown:
        "Every inverse physics problem composes network $x = f(\\theta)$ with simulator $y = \\mathcal{P}(x)$ against target $y^*$ [@thuerey2021pbdl; @holl2021pg]. For $y = [\\lambda u_0,\\; u_1^2]$, the Gauss-Newton Hessian $J^T J$ has eigenvalues $\\lambda^2$ and $4u_1^2$, giving condition number $\\kappa \\propto \\lambda^2$. On quadratic bowls, optimal fixed-step GD contracts error at rate $((\\kappa - 1)/(\\kappa + 1))^t$, meaning iteration count to reach tolerance $\\varepsilon$ scales linearly with $\\kappa \\propto \\lambda^2$ because stability enforces $\\eta < 2/\\sigma_{\\max}^2$.",
      formula: "\\kappa(J^T J) = \\frac{\\sigma_{\\max}^2(J)}{\\sigma_{\\min}^2(J)} \\propto \\lambda^2, \\qquad \\|e_t\\| \\le \\left(\\frac{\\kappa - 1}{\\kappa + 1}\\right)^t \\|e_0\\|",
      citations: ["thuerey2021pbdl", "holl2021pg"]
    },
    {
      id: "dd-011-intro-2",
      slideId: "intro-2-rotation-adam",
      title: "Why Diagonal Preconditioners Degenerate Under 45° Rotation",
      category: "theory",
      markdown:
        "Rotating coordinates by orthogonal matrix $R(\\phi)$ transforms the curvature matrix to $H(\\phi) = R(\\phi)^T \\mathrm{diag}(\\sigma_1^2, \\sigma_2^2) R(\\phi)$, generating off-diagonal entries $(\\sigma_1^2 - \\sigma_2^2)\\sin\\phi\\cos\\phi$ [@holl2021pg]. Diagonal adaptive optimizers like Adam construct only $D^{-1/2} = \\mathrm{diag}(H)^{-1/2}$. At $\\phi = 45^\\circ$, both diagonal entries become strictly equal to $(\\sigma_1^2 + \\sigma_2^2)/2$, proving that diagonal preconditioning collapses to an isotropic scalar multiple of the identity and loses all curvature correction.",
      formula: "H(\\phi) = R(\\phi)^T \\Sigma^2 R(\\phi) \\implies \\mathrm{diag}(H(45^\\circ)) = \\frac{\\sigma_1^2 + \\sigma_2^2}{2}\\, I",
      citations: ["holl2021pg"]
    },
    {
      id: "dd-011-intro-3",
      slideId: "intro-3-heat-preview",
      title: "Self-Adjoint Heat Semigroup & Diffusive Information Horizon",
      category: "theory",
      markdown:
        "On periodic $[0, 2\\pi]$, the heat propagator $\\mathcal{P} = e^{\\nu T \\partial_{xx}}$ is diagonal in the Fourier basis with real positive eigenvalues $a_k = e^{-\\nu T k^2}$ [@thuerey2021pbdl]. Because $\\mathcal{P}^T = \\mathcal{P}$, reverse-mode backprop applies $a_k$ twice, yielding effective gradient gain $a_k^2 = e^{-2\\nu T k^2}$. Physically, the diffusive cutoff wavenumber $k_c \\sim 1/\\sqrt{\\nu T}$ marks an information horizon: modes with $k \\gg k_c$ decay exponentially below sensor and floating-point precision and cannot be uniquely recovered without prior regularization.",
      formula: "\\widehat{(\\nabla_x \\mathcal{L})}_k = a_k\\big(a_k \\hat{x}_k - \\hat{y}_k\\big) = e^{-2\\nu T k^2}\\hat{x}_k - e^{-\\nu T k^2}\\hat{y}_k",
      citations: ["thuerey2021pbdl", "holl2021pg"]
    },
    {
      id: "dd-011-intro-4",
      slideId: "intro-4-roadmap",
      title: "Domain-Specific SIP vs. General-Purpose Dual-Gram HIG",
      category: "architecture",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2021pg] introduced Scale-Invariant Physics (`SIP`) for PDEs where a fast regularized inverse $\\mathcal{P}^{-1}$ is available. Schnell et al. [@schnell2022hig] eliminated the need for $\\mathcal{P}^{-1}$ via Half-Inverse Gradients (`HIG`), taking an SVD of the concatenated mini-batch Jacobian $J \\in \\mathbb{R}^{M \\times P}$ ($M = B d_y$, $P = |\\theta|$). Crucially for systems scalability, when $M \\ll P$ the truncated SVD can be computed from the compact $M \\times M$ dual Gram matrix $J J^T$ in $O(M^2 P)$ time without ever forming a $P \\times P$ Hessian.",
      formula: "\\text{SIP: } \\Delta x = \\mathcal{P}^{-1}(y + \\Delta y) - x, \\qquad \\text{HIG: } \\Delta \\theta = -\\eta\\, V\\Sigma_\\tau^{-1/2}U^T g_y",
      citations: ["holl2021pg", "schnell2022hig"]
    },
    {
      id: "dd-011-step-1",
      slideId: "step-1-ravine-anisotropy",
      title: "Physics Gradients as Target-Space Newton Steps & Non-Invertible Branches",
      category: "theory",
      markdown:
        "Taylor-expanding $\\Delta x_{\\text{PG}} = \\mathcal{P}^{-1}(y_0 + \\eta(y^* - y_0)) - x_0$ around $y_0 = \\mathcal{P}(x_0)$ yields $\\eta J^{-1}(y^* - y_0) + \\mathcal{O}(\\eta^2)$, matching damped Gauss-Newton while preserving strict invariance under any invertible linear output reparameterization $y \\mapsto M y$ [@holl2021pg]. A subtle edge case arises when $\\mathcal{P}$ is non-injective (multiple inputs $x$ map to the same $y$): the inverse solver must then select the minimum-norm branch closest to $x_0$ via a trust-region or proximal penalty [@thuerey2021pbdl].",
      formula: "\\mathcal{P}^{-1}\\!\\big(y_0 + \\eta(y^* - y_0)\\big) - x_0 = \\eta\\, J^{-1}(y^* - y_0) + \\mathcal{O}(\\eta^2)",
      citations: ["holl2021pg", "thuerey2021pbdl"]
    },
    {
      id: "dd-011-bridge-2a",
      slideId: "bridge-011-heat-a",
      title: "Hadamard Ill-Posedness & Discrete Picard Condition",
      category: "theory",
      markdown:
        "Backward heat conduction violates Hadamard's continuous-dependence requirement: because $\\mathcal{P}$ is a compact operator with exponentially decaying singular values $a_k = e^{-\\nu T k^2}$, naive inversion magnifies additive white noise $\\epsilon_k \\sim \\mathcal{N}(0, \\sigma_n^2)$ by $e^{+\\nu T k^2}$ [@thuerey2021pbdl]. At $k = 12$ and $\\nu T = 0.05$, even `1%` noise explodes by $e^{7.2} \\approx 1339\\times$. By the discrete Picard condition, stable recovery holds only over modes where true Fourier amplitudes $|\\hat{x}_k|$ stay above the noise-amplified floor $\\sigma_n / a_k$.",
      formula: "\\hat{x}_k^{\\text{naive}} = \\hat{x}_k^{\\text{true}} + e^{+\\nu T k^2}\\hat{\\epsilon}_k, \\qquad \\mathrm{Var}\\!\\left(e^{+\\nu T k^2}\\hat{\\epsilon}_k\\right) = \\sigma_n^2 e^{2\\nu T k^2}",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-011-bridge-2b",
      slideId: "bridge-011-heat-b",
      title: "Exact Gradient Identity of the SIP stop_gradient Proxy Loss",
      category: "architecture",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2021pg] avoid differentiating through noisy or iterative inverse solvers by constructing the regularized target $\\tilde{x} = x + \\Delta x_{\\text{PG}}$ once, freezing it with `stop_gradient`, and minimizing $\\mathcal{L}_{\\mathrm{proxy}}(\\theta) = \\frac{1}{2}\\|f(\\theta) - \\operatorname{stop\\_grad}(\\tilde{x})\\|_2^2$. Taking $\\nabla_\\theta \\mathcal{L}_{\\mathrm{proxy}}$ at $x = f(\\theta)$ gives exactly $-J_f^T \\Delta x_{\\text{PG}}$, preserving full physical scale invariance in $x$-space while letting standard Adam handle network weight updates cleanly across mini-batches [@thuerey2021pbdl].",
      formula: "\\nabla_\\theta \\left[\\frac{1}{2}\\left\\|f(\\theta) - \\operatorname{stop\\_grad}\\!\\big(x + \\Delta x_{\\text{PG}}\\big)\\right\\|_2^2\\right]_{f(\\theta)=x} = -J_f^T \\Delta x_{\\text{PG}}",
      citations: ["holl2021pg", "thuerey2021pbdl"]
    },
    {
      id: "dd-011-step-2",
      slideId: "step-2-heat-sip",
      title: "Bayesian MAP / Wiener Equivalence & Prior-Misspecification Tradeoff",
      category: "theory",
      markdown:
        "Under a Gaussian signal prior $\\hat{x}_k \\sim \\mathcal{N}(0, p_k)$ and white sensor noise $\\hat{\\epsilon}_k \\sim \\mathcal{N}(0, \\sigma_n^2)$, minimizing the negative log-posterior yields the exact minimum-MSE Wiener filter $\\hat{x}_k^{\\text{SIP}} = \\frac{a_k}{a_k^2 + \\sigma_n^2 / p_k}\\hat{y}_k$ [@holl2021pg]. This matches mode-adaptive Tikhonov regularization with damping $\\gamma_k = \\sigma_n^2 / p_k$. The practical subtlety is prior calibration: overestimating $p_k / \\sigma_n^2$ under-regularizes and leaks high-$k$ ringing, whereas underestimating it over-smooths valid edges.",
      formula: "\\arg\\min_{\\hat{x}_k} \\left(\\frac{|a_k \\hat{x}_k - \\hat{y}_k|^2}{\\sigma_n^2} + \\frac{|\\hat{x}_k|^2}{p_k}\\right) = \\frac{a_k}{a_k^2 + \\sigma_n^2/p_k}\\,\\hat{y}_k",
      citations: ["holl2021pg"]
    },
    {
      id: "dd-011-bridge-3a",
      slideId: "bridge-011-hig-a",
      title: "Why Exponent −1/2 Compresses Condition Number From κ to √κ",
      category: "theory",
      markdown:
        "For joint Jacobian $J = U\\Sigma V^T$, applying $\\Delta\\theta = -\\eta V \\Sigma^p U^T g_y$ induces linearized output change $\\Delta y = J \\Delta\\theta = -\\eta U \\Sigma^{1+p} U^T g_y$ [@schnell2022hig]. Standard GD ($p = +1$) yields output operator $\\Sigma^2$ (condition number $\\kappa = \\sigma_{\\max}^2/\\sigma_{\\min}^2$), while Gauss-Newton ($p = -1$) yields $\\Sigma^0 = I$ (exact linear equalization, yet fragile under nonlinear curvature and noise). Choosing $p = -1/2$ yields $\\Sigma^{1/2}$, compressing output conditioning from $\\kappa$ down to $\\sqrt{\\kappa}$ while keeping step norms smoothly bounded.",
      formula: "J\\,\\Delta\\theta_{\\text{HIG}} = -\\eta\\, U\\Sigma^{1/2}U^T g_y \\implies \\kappa_{\\mathrm{eff}}(\\text{HIG}) = \\frac{\\sigma_{\\max}^{1/2}}{\\sigma_{\\min}^{1/2}} = \\kappa_{\\text{GD}}^{1/4}",
      citations: ["schnell2022hig"]
    },
    {
      id: "dd-011-bridge-3b",
      slideId: "bridge-011-hig-b",
      title: "Clamping Amplification, Tanh Death & ReLU Rank Collapse",
      category: "systems",
      markdown:
        "Clamping a tiny noise singular value $\\sigma_i < \\tau$ to $\\tau$ multiplies its noisy singular vector by $\\tau^{-1/2}$ (over `31x` at $\\tau = 10^{-3}$), injecting massive random parameter jumps [@schnell2022hig]. In `tanh` layers, pushing pre-activations past $|z| > 3$ drops $\\tanh'(z) = \\operatorname{sech}^2(z) < 0.01$, killing downstream rows of $J$ on subsequent steps. An analogous pathology hits `ReLU` networks: oversized clamped jumps push neurons into $z < 0$ permanently, shrinking the numerical rank of $J$ and worsening ill-conditioning on the next iteration.",
      formula: "\\tanh'(z) = 1 - \\tanh^2(z) \\xrightarrow{|z|\\to 3} 0.0099, \\qquad \\text{Clamp gain} = \\tau^{-1/2} \\gg 1",
      citations: ["schnell2022hig"]
    },
    {
      id: "dd-011-step-3",
      slideId: "step-3-hig-truncation",
      title: "Truncated SVD Range Projection & Relative Threshold Scaling",
      category: "theory",
      markdown:
        "Setting $(\\Sigma_\\tau^{-1/2})_{ii} = 0$ for $\\sigma_i < \\tau$ projects $\\Delta\\theta_{\\text{HIG}}$ strictly onto the well-conditioned numerical range of $J^T$, excising null-space noise completely [@schnell2022hig]. In production training where overall loss and Jacobian magnitudes evolve across epochs, anchoring the cutoff relative to the leading singular value ($\\tau = \\tau_{\\mathrm{rel}}\\,\\sigma_{\\max}$) keeps spectral filtering scale-invariant, balancing noise rejection against retaining genuine slow physical modes.",
      formula: "\\Delta\\theta_{\\text{HIG}} = -\\eta \\sum_{\\sigma_i \\ge \\tau_{\\mathrm{rel}}\\sigma_{\\max}} \\sigma_i^{-1/2}\\, v_i (u_i^T g_y)",
      citations: ["schnell2022hig"]
    },
    {
      id: "dd-011-step-4",
      slideId: "step-4-hig-vs-adam-gn",
      title: "Concatenated Mini-Batch Jacobians & Dual-Gram Systems Scaling",
      category: "architecture",
      markdown:
        "On coupled RK4 harmonic-oscillator chains in Schnell et al. [@schnell2022hig], Adam stalls under multi-mode stiffness and Gauss-Newton explodes via saturated activations. Stacking per-sample Jacobians into $J_{\\text{batch}} \\in \\mathbb{R}^{(B d_y) \\times |\\theta|}$ resolves cross-sample conflicts jointly in $L^2$, cutting training loss by up to **4 orders of magnitude**. Because physics outputs per sample $d_y$ are often small relative to parameter count $|\\theta|$, eigendecomposing the $(B d_y)\\times(B d_y)$ matrix $J_{\\text{batch}} J_{\\text{batch}}^T$ keeps per-step SVD cost tractable on GPUs.",
      formula: "\\min_{\\Delta\\theta} \\sum_{b=1}^{B} \\left\\|J_b \\Delta\\theta + \\Delta y_b\\right\\|_2^2 \\;\\xrightarrow{\\text{HIG}}\\;-\\eta\\, V_{\\text{batch}}\\Sigma_{\\tau}^{-1/2}U_{\\text{batch}}^T g_{\\text{batch}}",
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
