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
      body: "Imagine trying to steer a heavy ship with two rudders: one huge rudder swings the bow wildly at the slightest touch, while a tiny trim tab barely nudges the hull. Training a neural network through a physical simulator creates that exact imbalance across **three linked spaces**: **parameter space** $\\theta$ (neural network weights), **physical state space** $x$ (inputs entering the simulator, such as an initial temperature pulse), and **target output space** $y = \\mathcal{P}(x)$ (measurements matched to a goal $y^*$).\n\nWhen one physical direction scales outputs strongly by a **scale factor** $\\lambda = 3.4$ while the perpendicular direction moves weakly, the squared-error loss forms a steep, narrow canyon called an **ill-conditioned ravine**. On screen right now, the left plot draws those gray elliptical canyon contours around the target $x^*$. Red **Gradient Descent** (**GD**) bounces back and forth across the steep walls and stalls far from $x^*$, whereas green **Physics Gradients** (**PG**) take a direct step toward $y^*$ in output space and invert it cleanly back to $x^*$. Next, we rotate that canyon to see why standard deep-learning optimizers also struggle.",
      callout: "Three spaces ($\\theta \\to x \\to y$): red GD stalls in steep ravines while green PG steps directly in output space and inverts back.",
      presetPatch: { anisotropy: 3.4, rotDeg: 0 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-rotation-adam",
      kicker: "Coupled Coordinates",
      title: "Why Rotation Breaks Both GD and Diagonal Adam",
      body: "Slide 1 showed an axis-aligned canyon where steep and flat directions lined up cleanly with the horizontal and vertical coordinates. Real physical variables rarely stay uncoupled: velocity, pressure, and temperature mix diagonally across space. Here we rotate the ravine by angle $\\phi = 36^\\circ$ so the stiff and flat directions couple together. The **Jacobian** matrix $J = \\partial y / \\partial x$ measures how tiny nudges in $x$ stretch and rotate into output nudges in $y$.\n\nWhy do standard optimizers stall here? First-order **GD** (red) multiplies output errors by the transpose $J^T$, which actually multiplies steep axes by $\\lambda$ a second time and starves flat axes! Adaptive **Adam** (amber dashed) divides each coordinate by its own running gradient scale, approximating curvature only along the horizontal and vertical axes. Once the valley tilts by $\\phi = 36^\\circ$, a purely diagonal scaler cannot align with the canyon floor and drifts off course. On the right **Final Distance to Target After 16 Steps** bar chart, only full-inversion methods like purple **Gauss-Newton** (**GN**) and green **PG** land near $x^*$. Next, we see this exact same stiffness inside a real PDE.",
      callout: "Compare all four paths (GD red, Adam amber, GN purple, PG green): rotating the ravine defeats diagonal Adam.",
      presetPatch: { anisotropy: 3.8, rotDeg: 36 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-heat-preview",
      kicker: "Inverse PDE Conditioning",
      title: "Real PDE Example: Why Backprop Through Heat Blurs Twice",
      body: "Slides 1 and 2 studied a `2`-variable canyon. Now watch the exact same stiffness hit a real partial differential equation: **1D inverse heat conduction** along a periodic metal ring ($s \\in [0, 2\\pi]$). Forward heat diffusion smooths sharp corners in the true initial temperature (dashed black `True`) into blurry, noisy sensor readings (gray `Obs`). In **Fourier mode** space, where wavenumber $k$ counts how sharp or wiggly a wave is, forward diffusion shrinks each mode by the factor $e^{-\\nu T k^2}$ (here $\\nu T$ is diffusivity times elapsed time).\n\nLook at what happens when standard backpropagation tries to recover the sharp initial pulse from the blurry observation. Because linear heat diffusion is symmetric ($A^T = A$), multiplying by the transpose during backprop applies $e^{-\\nu T k^2}$ a *second* time! That produces double damping $e^{-2\\nu T k^2}$, wiping out sharp edges twice as hard on the orange `Recon` curve and dropping the right log-scale spectrum $|c_k|$ far below the dashed black truth. Dividing blindly by $e^{-\\nu T k^2}$ would explode sensor noise instead. Next, we preview two principled cures.",
      callout: "Standard backprop blurs sharp high-$k$ thermal edges twice, while naive division explodes high-$k$ sensor noise.",
      presetPatch: { nuT: 0.045, sigmaNoise: 0.09, heatMode: "gd" },
      canvasStage: "heat",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Two Remedies",
      title: "Two Fixes: Inverse Solver (SIP) vs. General Half-Inverse (HIG)",
      body: "Slide 3 exposed the core dilemma of stiff inverse physics: standard gradient descent crushes high-frequency physical detail via double blurring, whereas a raw mathematical inverse blows up tiny sensor noise into huge spikes. How can neural networks train accurately across steep physical scales without exploding?\n\nThis lab explores two complementary remedies built on the ideas from Lab `0.10`. First, when you have an analytical or numerical inverse solver $\\mathcal{P}^{-1}$, **Scale-Invariant Physics** (**SIP**) takes a clean Newton step in output space $y$ and applies a **Bayesian-damped inverse** (shown in green `Recon` right now) that recovers sharp edges while quieting noise-dominated frequencies. Second, when no hand-crafted inverse solver $\\mathcal{P}^{-1}$ exists, **Half-Inverse Gradients** (**HIG**) compute a **Singular Value Decomposition** (**SVD**) of the joint Jacobian and apply a gentle $-1/2$ exponent with safe truncation. Over the next four steps, you will stretch rotated ravines, tame noisy heat inversion, and fix neuron saturation in `HIG`.",
      callout: "Step 1 stresses rotated ravines; Step 2 cures heat inversion with Bayesian SIP; Steps 3 and 4 generalize safely via HIG.",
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
      body: "Right now, the canyon contours on the left are nearly round because the scale factor $\\lambda$ is close to `1`, so red **GD**, amber **Adam**, purple **GN**, and green **PG** all make reasonable progress toward $x^*$. Remember from Slides 1 and 2 that the canyon's condition ratio grows quadratically as $\\lambda^2$: pushing $\\lambda$ upward makes the walls dramatically steeper while leaving the valley floor flat.\n\nStretch the physical mapping into a strongly anisotropic ravine and rotate the purple **Angle** handle to couple the two axes diagonally. Watch the right bar chart until standard Gradient Descent stalls far behind and Physics Gradients finish at least three times closer to the target $x^*$ than GD.",
      tryPrompt: "Stretch the ravine into a strongly anisotropic regime and rotate its axes so GD stalls while PG finishes at least 3x closer to the target.",
      presetPatch: { anisotropy: 1.4, rotDeg: 28 },
      canvasStage: "toy3",
      focusHandles: ["rot-handle"],
      hudIndices: [0],
      visibleControls: ["anisotropy", "rotDeg"],
      goal: {
        prompt: "Create a stiff anisotropic ravine where GD stalls and PG lands at least `3x` closer to $x^*$ than GD.",
        hint: "Increase Scale Factor to squeeze the gray loss ellipses into a tight canyon, and watch the GD/PG ratio bar on the right.",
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
          "Adam ignores the sign of the gradient whenever the rotation angle exceeds `20` degrees.",
          "Adam only rescales along the coordinate axes using diagonal second moments, missing the off-diagonal coupling created by rotation.",
          "Adam computes the exact inverse Jacobian $J^{-1}$, which diverges on smooth quadratic bowls.",
          "Adam turns off its momentum buffer automatically when $\\lambda > 3$."
        ],
        correctIndex: 1,
        hint: "Think about which entries of the curvature matrix $J^T J$ an elementwise optimizer can represent.",
        explanation:
          "Because Adam maintains one scalar running variance per coordinate, it preconditions strictly along the horizontal and vertical axes. Rotating the steep valley introduces off-diagonal coupling in $J^T J$ that diagonal scaling cannot undo."
      },
      whyExplanation:
        "You just watched condition number scaling break first-order descent in real time. Because squared-error curvature grows as $\\lambda^2$, any single scalar learning rate small enough to avoid bouncing wildly off the steep walls crawls almost motionless down the flat floor. Meanwhile, rotating the axes couples both coordinates so diagonal Adam also deflects, whereas Physics Gradients invert the mapping cleanly in output space.",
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
          body: "Step 1 tested two coupled variables; a real PDE field couples dozens of spatial **Fourier modes** $k$, where higher $k$ means sharper temperature corners. Forward heat conduction damps every mode by $a_k = e^{-\\nu T k^2}$. On the right logarithmic spectrum plot $|c_k|$, the dashed black line shows the true temperature spectrum falling smoothly with $k$, while measurement sensor noise stays flat across all wavenumbers.\n\nWatch why both naive extremes fail. Standard backpropagation (**GD**) multiplies by $a_k$ a second time ($a_k^2 = e^{-2\\nu T k^2}$), flattening high-$k$ corners twice into the blurry orange curve. Going to the opposite extreme (**Naive Inv**) divides every noisy observation by $a_k$, multiplying tiny high-$k$ sensor errors by $e^{+\\nu T k^2}$ and turning them into wild jagged oscillations. Notice that those jagged spikes are an **ill-posed numerical inversion artifact**, not real heat fluctuations.",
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
          body: "Concept Bridge 2A showed why we need to invert low-to-mid frequencies cleanly while quieting noisy high frequencies. **Scale-Invariant Physics** (**SIP**) solves this by replacing naive division $1 / a_k$ with a **Bayesian / Wiener signal-to-noise filter**: $a_k / (a_k^2 + \\sigma_n^2 / p_k)$, where $\\sigma_n^2$ is sensor noise variance and $p_k$ is expected physical signal power at mode $k$. Where true signal dominates noise ($a_k^2 \\gg \\sigma_n^2 / p_k$), the filter recovers the crisp inverse $1 / a_k$; where noise dominates ($a_k^2 \\ll \\sigma_n^2 / p_k$), it smoothly damps toward `0`.\n\nHow does a neural network learn from that clean physical update without getting blurred twice by backprop? SIP computes the physical target state $\\tilde{x} = x + \\Delta x_{\\text{PG}}$ once, freezes it with a `stop_gradient` barrier, and trains the network weights $\\theta$ using ordinary Adam on a simple squared proxy loss $\\frac{1}{2}\\|x(\\theta) - \\operatorname{stop\\_grad}(\\tilde{x})\\|^2$. Next, put all three heat inversion modes head to head.",
          callout: "Decoupling solver inversion from Adam via a stop-gradient proxy target avoids double-blurring through the PDE.",
          presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
          canvasStage: "heat",
          hudIndices: [1],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, **Naive Inv** divides noisy temperature readings directly by $e^{-\\nu T k^2}$. Because sensor noise sits in the high-$k$ tail where $e^{-\\nu T k^2}$ is tiny, the red reconstruction erupts into violent spikes (an ill-posed inversion artifact) and drives the purple spectrum curve skyward on the right.\n\nCompare how **GD (2x Blur)** over-smooths the corners while **Naive Inv** explodes noise, then switch to the Bayesian-regularized inverse method under active sensor noise until the green reconstruction tracks the sharp dashed black target with mean squared error below `0.08`. Sweep the sensor noise control afterward to watch how the Wiener cutoff automatically shifts leftward as measurements grow noisier.",
      tryPrompt: "Compare double-blurred GD and noise-exploding Naive Inv, then recover the sharp thermal profile below 0.08 MSE using Bayesian-regularized inversion under active sensor noise.",
      presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
      focusHandles: [],
      hudIndices: [1],
      visibleControls: ["heatMode", "sigmaNoise"],
      goal: {
        prompt: "Recover a clean, sharp thermal profile (MSE below `0.08`) under noisy measurements without high-frequency blowup.",
        hint: "Switch Heat Inverse Method to Bayes SIP while keeping sensor noise present so Wiener damping inverts signal modes and suppresses noisy high wavenumbers.",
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
        "You just replaced an ill-posed inverse with optimal signal-to-noise regularization. The Wiener weight $a_k / (a_k^2 + \\sigma_n^2 / p_k)$ behaves like the exact inverse $1 / a_k$ on strong low-to-mid thermal modes so sharp edges return, yet rolls off smoothly to zero wherever noise overwhelms the exponentially attenuated heat signal. That gives SIP clean proxy targets for neural training without double blurring or noise explosions.",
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
          body: "Step 2 needed a hand-crafted inverse heat solver $\\mathcal{P}^{-1}$. What if your physics simulator is a messy nonlinear multi-body or fluid solver where writing $\\mathcal{P}^{-1}$ is impossible? **Half-Inverse Gradients** (**HIG**) remove that requirement by factoring the joint network-plus-physics Jacobian $J = \\partial y / \\partial \\theta$ using a **Singular Value Decomposition** (**SVD**): $J = U \\Sigma V^T$. Here $U$ lists orthogonal output directions, $V$ lists orthogonal weight directions, and the diagonal matrix $\\Sigma$ lists positive stretch factors called **singular values** $\\sigma_i$.\n\nLook at the exponent applied to $\\Sigma$: standard **GD** multiplies by $J^T = V \\Sigma^{+1} U^T$ (exponent `+1`, starving small modes), while aggressive **Gauss-Newton** (**GN**) multiplies by $J^{-1} = V \\Sigma^{-1} U^T$ (exponent `-1`, blowing up tiny singular values). **HIG** sits right in the middle with exponent **`-1/2`** ($V \\Sigma^{-1/2} U^T$), lifting weak physical modes without full Gauss-Newton instability. On the left chart, we track $\\log_{10}$ training loss across `24` steps.",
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
          body: "Concept Bridge 3A introduced the $-1/2$ singular-value power inside HIG. One tiny implementation detail makes the difference between rapid convergence and total network death: what should we do with tiny noise-dominated singular values below a cutoff threshold $\\tau$ ($\\sigma_i < \\tau$)?\n\nA tempting mistake is **clamping** small singular values up to the floor $\\tau$ (like $\\tau = 0.004$) instead of dropping them. That still divides by $\\sqrt{\\tau}$, turning a noisy singular vector into a giant `15x` to `30x` weight jump! On the right **Neuron Activation Histogram**, watch what those exploding jumps do to `tanh` neurons: activations slam hard against the red **`-1` and `+1` saturation walls**, where the derivative $1 - \\tanh^2(z) \\approx 0$ kills future learning completely. **Truncating** instead sets all modes with $\\sigma_i < \\tau$ strictly to `0`, discarding unreliable noise safely while keeping neurons centered in the healthy blue zone.",
          callout: "Watch the red bars at `-1` and `+1` on the right activation histogram whenever singular-value clamping is active.",
          presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
          canvasStage: "hig",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, the network is trapped in the clamping anti-pattern with a tiny cutoff $\\tau = 0.004$. Because **HIG Clamp** lifts unreliable noise modes up to $\\tau$ and multiplies them by $1/\\sqrt{\\tau} \\approx 15.8$, exploding parameter steps slam hidden `tanh` neurons into the red **`±1` dead saturation bars** on the right histogram, stalling the red loss curve on the left.\n\nFix this numerical instability cleanly. Switch from clamping to zero-truncation and raise the SVD noise cutoff high enough to filter out unreliable small singular modes so that hidden activations recenter into the healthy blue zone and final training loss drops cleanly below `0.08`.",
      tryPrompt: "Eliminate tanh neuron saturation and drive final loss below 0.08 by switching from clamping to zero-truncation with a safe noise cutoff.",
      presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
      canvasStage: "hig",
      focusHandles: [],
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "tau", "condLambda"],
      goal: {
        prompt: "Cure neuron saturation and reach final loss below `0.08` using properly truncated Half-Inverse Gradients.",
        hint: "Select HIG Trunc under Batch Update Rule and increase the SVD Threshold until noisy singular values are zeroed out and red edge saturation bars shrink.",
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
        "You just demonstrated why zero-truncation is non-negotiable in Half-Inverse Gradients. Tiny singular values point along directions dominated by finite-precision rounding or batch noise; clamping keeps those garbage directions alive while scaling them up by $1/\\sqrt{\\tau}$, blasting weights into the flat tails of `tanh` where $1 - \\tanh^2 \\approx 0$. Setting modes below $\\tau$ to zero removes noise cleanly so the remaining physical modes descend smoothly.",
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
      body: "In Step 3, zero-truncation kept `HIG` clean and unsaturated at moderate conditioning. Real multi-physics problems are often far harsher: imagine predicting velocity (order `1 m/s`) alongside pressure (order `0.02` scaled units), a `50:1` unit gap across coupled outputs. Right now, **Adam** is running at moderate conditioning. Notice what happens when you shrink **Output Scale** $\\lambda_y$ even further: Adam averages conflicting per-sample gradients blindly across the mini-batch and plateaus, while full **Gauss-Newton** risks wild spikes.\n\nPush the coupled system into that extreme output-scale mismatch regime and switch to truncated **Half-Inverse Gradients** to verify steady convergence. By concatenating every sample's Jacobian rows into one joint mini-batch matrix before taking the SVD, `HIG` resolves cross-sample coupling cleanly, trading a heavier per-step SVD for orders-of-magnitude lower loss on stiff physics. Next, Lab `0.12` puts differentiable physics gradients head to head against reinforcement learning on optimal control.",
      tryPrompt: "Push the problem into a severe physical scale mismatch where Adam stalls, and verify that truncated HIG converges steadily without saturating activations.",
      presetPatch: { higMethod: "adam", tau: 0.04, condLambda: 0.05 },
      canvasStage: "hig",
      focusHandles: [],
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "condLambda", "tau"],
      goal: {
        prompt: "Enter the severe output-scale mismatch regime and demonstrate steady convergence with truncated HIG active.",
        hint: "Lower Output Scale into the harsh ill-conditioned range (`50:1` or stronger gap) and choose HIG Trunc under Batch Update Rule.",
        check: (_sim, p) => Number(p.condLambda) <= 0.03 && String(p.higMethod) === "hig_truncate",
        progressText: (_sim, p) => `λ_y=${Number(p.condLambda).toFixed(2)}, ${formatMode011(String(p.higMethod))}`
      },
      whyExplanation:
        "Even under a `33x` to `100x` scale gap between coupled physical outputs, stacking mini-batch Jacobians lets truncated HIG align updates across every sample jointly instead of averaging opposing per-sample gradients like Adam. Because the moderated $-1/2$ exponent avoids Gauss-Newton's extreme $-1$ amplification, activations remain centered while training loss drops steadily.",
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
          "Because clamping alters the output dimension of the neural network.",
          "Because clamping preserves unreliable noise singular vectors and amplifies them by $1/\\sqrt{\\tau}$, causing huge weight steps and `tanh` neuron saturation.",
          "Because SVD only converges when exactly half of all singular values equal zero.",
          "Because clamping converts HIG automatically back into diagonal Adam."
        ],
        correctIndex: 1,
        hint: "Calculate the multiplier $1/\\sqrt{\\sigma}$ when a tiny noise mode $\\sigma$ is clamped to $\\tau = 0.001$.",
        explanation:
          "Since $1/\\sqrt{0.001} \\approx 31.6$, clamping boosts the noisiest, least reliable singular vectors massively, slamming weights into huge steps and pinning `tanh` activations against flat $\\pm 1$ saturation walls. Zeroing them discards noise safely."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab011-q1",
      title: "GD vs. PG Scaling",
      question: "Why does tuning a single scalar learning rate $\\eta$ fail to cure standard Gradient Descent on $y = [\\lambda u_0,\\; u_1^2]$ when $\\lambda$ is large?",
      options: [
        "Because raising $\\eta$ enough to move along the flat axis causes the steep $\\lambda$-scaled wall to overshoot and oscillate wildly.",
        "Because floating-point hardware cannot represent learning rates smaller than `0.01`.",
        "Because the Jacobian transpose $J^T$ drops the $\\lambda$ factor completely.",
        "Because standard Gradient Descent automatically rotates the coordinates by `45` degrees."
      ],
      correctIndex: 0,
      hint: "One scalar step size multiplies both the steep wall and the shallow valley floor equally.",
      explanation:
        "GD scales local curvature proportionally to $\\lambda^2$. A single scalar learning rate $\\eta$ cannot stay stable across the steep $\\lambda$-scaled wall while simultaneously making rapid progress along the flat direction.",
      presetPatch: { anisotropy: 4.5, rotDeg: 0 },
      canvasStage: "toy3",
      hudIndices: [0]
    },
    {
      id: "lab011-q2",
      title: "Adam Rotation Blind Spot",
      question: "Why does adaptive Adam still deflect off course when a narrow physical ravine is rotated by $\\phi = 36^\\circ$?",
      options: [
        "Adam has no momentum term across iterations.",
        "Adam preconditions strictly diagonally along coordinate axes, missing off-diagonal coupling between rotated variables.",
        "Adam multiplies errors by the full inverse Jacobian $J^{-1}$ instead of $J^T$.",
        "Adam zeroes out every singular value below $\\tau = 0.1$."
      ],
      correctIndex: 1,
      hint: "Ask which entries of the Hessian approximation $J^T J$ an elementwise variance buffer can capture.",
      explanation:
        "Adam tracks only coordinate-wise squared gradients (a diagonal matrix). Once physical variables rotate or couple diagonally, axis-aligned scaling cannot align with the tilted valley floor.",
      presetPatch: { anisotropy: 4.5, rotDeg: 36 },
      canvasStage: "toy3",
      hudIndices: [0]
    },
    {
      id: "lab011-q3",
      title: "Double Diffusion in Heat Backprop",
      question: "What happens to a sharp high-wavenumber Fourier mode $k$ when standard autodiff backpropagates through linear heat diffusion $e^{-\\nu T k^2}$?",
      options: [
        "It flips the sign of the temperature field across the periodic ring.",
        "It multiplies by $e^{+\\nu T k^2}$ and amplifies white sensor noise immediately.",
        "It applies forward smoothing $e^{-\\nu T k^2}$ a second time, giving $e^{-2\\nu T k^2}$ double damping that erases sharp edges.",
        "It leaves all high-frequency modes completely unchanged."
      ],
      correctIndex: 2,
      hint: "Recall that linear heat diffusion is a symmetric self-adjoint operator ($A^T = A$).",
      explanation:
        "Because the heat diffusion operator is symmetric, its transpose inside reverse-mode backprop applies $e^{-\\nu T k^2}$ a second time. High wavenumbers suffer squared attenuation $e^{-2\\nu T k^2}$, preventing gradient descent from restoring sharp thermal corners.",
      presetPatch: { heatMode: "gd", nuT: 0.048, sigmaNoise: 0.09 },
      canvasStage: "heat",
      hudIndices: [1]
    },
    {
      id: "lab011-q4",
      title: "SIP vs. HIG Requirement",
      question: "What is the key architectural tradeoff separating Scale-Invariant Physics (`SIP`) from Half-Inverse Gradients (`HIG`)?",
      options: [
        "SIP requires an SVD of the full Hessian, whereas HIG needs no Jacobian at all.",
        "HIG only works on linear heat conduction, whereas SIP works only on reinforcement learning.",
        "SIP cannot train on mini-batches larger than one sample.",
        "SIP requires a domain-specific or regularized inverse physics solver $\\mathcal{P}^{-1}$, whereas HIG only needs a differentiable forward Jacobian plus a per-step SVD."
      ],
      correctIndex: 3,
      hint: "Compare which method explicitly calls an inverse physics solver $\\mathcal{P}^{-1}(y + \\Delta y)$.",
      explanation:
        "SIP relies on an analytical or Bayesian-damped inverse solver to compute $\\Delta x_{\\text{PG}}$ for a fast stop-gradient proxy loss. HIG removes the need for $\\mathcal{P}^{-1}$ by jointly inverting the concatenated mini-batch network-plus-physics Jacobian via an SVD.",
      presetPatch: { heatMode: "sip_bayes", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
      hudIndices: [1]
    },
    {
      id: "lab011-q5",
      title: "The Half-Inverse Exponent",
      question: "Where does the `HIG` singular-value exponent ($-1/2$) sit conceptually relative to standard optimizers?",
      options: [
        "Below Gauss-Newton ($-1$), amplifying tiny noise singular values even harder.",
        "Above Gradient Descent ($+1$), damping slow physical modes completely.",
        "Halfway between first-order Gradient Descent ($J^T$, exponent $+1$ on $\\Sigma$) and full Gauss-Newton ($J^{-1}$, exponent $-1$ on $\\Sigma$).",
        "Identical to unregularized finite-difference central differences."
      ],
      correctIndex: 2,
      hint: "Compare the exponent of $\\sigma_i$ across GD ($\\sigma_i^{+1}$), HIG ($\\sigma_i^{-1/2}$), and Gauss-Newton ($\\sigma_i^{-1}$).",
      explanation:
        "HIG applies $V\\Sigma^{-1/2}U^T$, moderating the aggressive full inversion of Gauss-Newton ($-1$) while reversing the scale-starving bias of Gradient Descent ($+1$). Paired with zero-truncation below $\\tau$, it stabilizes stiff coupled physics training.",
      presetPatch: { higMethod: "hig_truncate", tau: 0.04, condLambda: 0.03 },
      canvasStage: "hig",
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-011-intro-1",
      slideId: "intro-1-problem-3spaces",
      title: "Three Spaces (θ → x → y) & Condition Number Scaling",
      category: "theory",
      markdown:
        "Every Physics AI inverse problem composes a neural network $x = f(\\theta)$ with a physical operator $y = \\mathcal{P}(x)$ and compares $y$ against target $y^*$ [@thuerey2021pbdl; @holl2021pg]. For $y = [\\lambda u_0,\\; u_1^2]$, the local Hessian $J^T J$ has eigenvalues proportional to $\\lambda^2$ and $4u_1^2$, so the condition number grows as $\\kappa \\propto \\lambda^2$. First-order GD requires step size $\\eta < 2/\\lambda_{\\max}(J^T J)$, starving the flat mode by $1/\\kappa$.",
      formula: "\\kappa(J^T J) = \\frac{\\sigma_{\\max}^2(J)}{\\sigma_{\\min}^2(J)} \\propto \\lambda^2, \\qquad \\eta_{\\text{GD}} < \\frac{2}{\\sigma_{\\max}^2}",
      citations: ["thuerey2021pbdl", "holl2021pg"]
    },
    {
      id: "dd-011-intro-2",
      slideId: "intro-2-rotation-adam",
      title: "Why Diagonal Preconditioners Fail Under Orthogonal Rotation",
      category: "theory",
      markdown:
        "If coordinates are rotated by an orthogonal matrix $R(\\phi)$, the true curvature matrix becomes $H = R^T \\mathrm{diag}(\\sigma_1^2, \\sigma_2^2) R$, whose off-diagonal entries equal $(\\sigma_1^2 - \\sigma_2^2)\\sin\\phi\\cos\\phi$ [@holl2021pg]. Adaptive methods like Adam construct only a diagonal preconditioner $D^{-1/2} = \\mathrm{diag}(H)^{-1/2}$, which cannot invert off-diagonal cross-terms and yields identical scaling on both axes at $\\phi = 45^\\circ$.",
      formula: "H(\\phi) = R(\\phi)^T \\Sigma^2 R(\\phi) \\implies \\mathrm{diag}(H(45^\\circ)) = \\frac{\\sigma_1^2 + \\sigma_2^2}{2}\\, I",
      citations: ["holl2021pg"]
    },
    {
      id: "dd-011-intro-3",
      slideId: "intro-3-heat-preview",
      title: "Self-Adjoint Heat Diffusion & Squared Spectral Attenuation",
      category: "theory",
      markdown:
        "On a periodic 1D domain $[0, 2\\pi]$, the forward heat propagator $\\mathcal{P} = e^{\\nu T \\partial_{xx}}$ is diagonal in the Fourier basis with real positive eigenvalues $a_k = e^{-\\nu T k^2}$ [@thuerey2021pbdl]. Because $\\mathcal{P}$ is symmetric self-adjoint ($\\mathcal{P}^T = \\mathcal{P}$), the reverse-mode VJP multiplies the data misfit by $a_k$ a second time, giving effective gradient gain $a_k^2 = e^{-2\\nu T k^2}$ that kills high-wavenumber recovery exponentially.",
      formula: "\\widehat{(\\nabla_x \\mathcal{L})}_k = a_k\\big(a_k \\hat{x}_k - \\hat{y}_k\\big) = e^{-2\\nu T k^2}\\hat{x}_k - e^{-\\nu T k^2}\\hat{y}_k",
      citations: ["thuerey2021pbdl", "holl2021pg"]
    },
    {
      id: "dd-011-intro-4",
      slideId: "intro-4-roadmap",
      title: "Comparing Domain-Specific SIP vs General-Purpose HIG",
      category: "architecture",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2021pg] introduced Scale-Invariant Physics (`SIP`) for domains where a fast regularized inverse solver $\\mathcal{P}^{-1}$ can be constructed (such as spectral PDEs or implicit fluid steps). Schnell et al. [@schnell2022hig] generalized scale invariance via Half-Inverse Gradients (`HIG`), replacing the hand-built inverse solver with a joint mini-batch Jacobian SVD at the cost of $O(B^2 d)$ linear algebra per optimization step.",
      formula: "\\text{SIP: } \\Delta x = \\mathcal{P}^{-1}(y + \\Delta y) - x, \\qquad \\text{HIG: } \\Delta \\theta = -\\eta\\, V\\Sigma_\\tau^{-1/2}U^T g_y",
      citations: ["holl2021pg", "schnell2022hig"]
    },
    {
      id: "dd-011-step-1",
      slideId: "step-1-ravine-anisotropy",
      title: "Physics Gradients as Exact Zero-Order Target-Space Newton Steps",
      category: "theory",
      markdown:
        "A Physics Gradient step $\\Delta x_{\\text{PG}} = \\mathcal{P}^{-1}(y_0 + \\eta(y^* - y_0)) - x_0$ linearizes to $\\eta J^{-1}(y^* - y_0)$ near the optimum, matching a damped Gauss-Newton update when $\\mathcal{P}$ is smooth and invertible [@holl2021pg]. Crucially, $\\Delta x_{\\text{PG}}$ is strictly invariant to any linear rescaling or rotation of output coordinates $y \\mapsto M y$, eliminating ravine anisotropy completely in noise-free settings.",
      formula: "\\mathcal{P}^{-1}\\!\\big(y_0 + \\eta(y^* - y_0)\\big) - x_0 = \\eta\\, J^{-1}(y^* - y_0) + \\mathcal{O}(\\eta^2)",
      citations: ["holl2021pg", "thuerey2021pbdl"]
    },
    {
      id: "dd-011-bridge-2a",
      slideId: "bridge-011-heat-a",
      title: "Hadamard Ill-Posedness of Backward Heat Conduction",
      category: "theory",
      markdown:
        "Reversing heat diffusion is a textbook Hadamard ill-posed inverse problem: the forward map is compact and its inverse amplifies additive white noise $\\epsilon_k \\sim \\mathcal{N}(0, \\sigma_n^2)$ by $e^{+\\nu T k^2}$ [@thuerey2021pbdl]. Even `1%` measurement noise at $k = 12$ with $\\nu T = 0.05$ gets magnified by $e^{7.2} \\approx 1339\\times$, completely swamping the true signal spectrum in unregularized inversion.",
      formula: "\\hat{x}_k^{\\text{naive}} = \\hat{x}_k^{\\text{true}} + e^{+\\nu T k^2}\\hat{\\epsilon}_k, \\qquad \\mathrm{Var}\\!\\left(e^{+\\nu T k^2}\\hat{\\epsilon}_k\\right) = \\sigma_n^2 e^{2\\nu T k^2}",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-011-bridge-2b",
      slideId: "bridge-011-heat-b",
      title: "Stop-Gradient Proxy Loss in SIP Neural Training",
      category: "architecture",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2021pg] avoid singular Jacobians and conflicting mini-batch gradients by decoupling physical inversion from network backpropagation. After computing the regularized physical target $\\tilde{x} = x + \\Delta x_{\\text{PG}}$ via the Wiener-damped inverse solver $\\mathcal{P}^{-1}$, the neural network simply minimizes the decoupled surrogate $\\frac{1}{2}\\|x(\\theta) - \\operatorname{stop\\_grad}(\\tilde{x})\\|^2$ with standard Adam.",
      formula: "\\mathcal{L}_{\\text{proxy}}(\\theta) = \\frac{1}{2}\\left\\|f(\\theta) - \\operatorname{stop\\_grad}\\!\\big(x + \\Delta x_{\\text{PG}}\\big)\\right\\|_2^2",
      citations: ["holl2021pg", "thuerey2021pbdl"]
    },
    {
      id: "dd-011-step-2",
      slideId: "step-2-heat-sip",
      title: "Bayesian MAP / Wiener Equivalence for Noisy Linear Inverses",
      category: "theory",
      markdown:
        "Under a Gaussian prior $\\hat{x}_k \\sim \\mathcal{N}(0, p_k)$ and white observation noise $\\hat{\\epsilon}_k \\sim \\mathcal{N}(0, \\sigma_n^2)$, the posterior mean (and minimum-MSE Wiener estimator) is $\\hat{x}_k^{\\text{SIP}} = \\frac{a_k}{a_k^2 + \\sigma_n^2 / p_k}\\hat{y}_k$ [@holl2021pg]. This equals Tikhonov regularization with mode-adaptive damping $\\gamma_k = \\sigma_n^2 / p_k$, transitioning smoothly from $1/a_k$ at high SNR to `0` at low SNR.",
      formula: "\\arg\\min_{\\hat{x}_k} \\left(\\frac{|a_k \\hat{x}_k - \\hat{y}_k|^2}{\\sigma_n^2} + \\frac{|\\hat{x}_k|^2}{p_k}\\right) = \\frac{a_k}{a_k^2 + \\sigma_n^2/p_k}\\,\\hat{y}_k",
      citations: ["holl2021pg"]
    },
    {
      id: "dd-011-bridge-3a",
      slideId: "bridge-011-hig-a",
      title: "Why Exponent −1/2 Balances Physics Scale & Network Stability",
      category: "theory",
      markdown:
        "Given the joint Jacobian $J = U\\Sigma V^T$, standard gradient descent applies $V\\Sigma^{+1}U^T$ (squaring condition numbers in output space), while Gauss-Newton applies $V\\Sigma^{-1}U^T$ (exact linear inversion, but fragile under nonlinearity and noise). Schnell et al. [@schnell2022hig] show that the half-inverse $V\\Sigma^{-1/2}U^T$ acts as a geometric midpoint, making step norms scale as $\\sigma_i^{1/2}$ instead of $\\sigma_i$ or $1$ and dramatically expanding the stable learning-rate window.",
      formula: "J = U\\Sigma V^T \\implies \\text{GD: } V\\Sigma^{+1}U^T, \\quad \\text{HIG: } V\\Sigma^{-1/2}U^T, \\quad \\text{GN: } V\\Sigma^{-1}U^T",
      citations: ["schnell2022hig"]
    },
    {
      id: "dd-011-bridge-3b",
      slideId: "bridge-011-hig-b",
      title: "Clamping Amplification & Tanh Gradient Death Analysis",
      category: "systems",
      markdown:
        "When a noisy singular value $\\sigma_i < \\tau$ is clamped to $\\tau$, the HIG update scales that noisy singular vector by $\\tau^{-1/2}$ (over `31x` at $\\tau = 10^{-3}$), injecting massive random weight jumps [@schnell2022hig]. In `tanh` networks, pushing pre-activations $|z| > 3$ drops the local slope $\\tanh'(z) = \\operatorname{sech}^2(z) < 0.01$, creating dead saturated neurons whose rows in $J$ collapse toward zero on subsequent steps.",
      formula: "\\tanh'(z) = 1 - \\tanh^2(z) \\xrightarrow{|z|\\to 3} 0.0099, \\qquad \\text{Clamp gain} = \\tau^{-1/2} \\gg 1",
      citations: ["schnell2022hig"]
    },
    {
      id: "dd-011-step-3",
      slideId: "step-3-hig-truncation",
      title: "Truncated SVD Spectral Filtering in HIG",
      category: "theory",
      markdown:
        "Zeroing singular values below $\\tau$ restricts the parameter step $\\Delta\\theta_{\\text{HIG}}$ strictly to the well-conditioned numerical range of $J^T$, projecting out null-space noise completely [@schnell2022hig]. Choosing $\\tau$ tracks the noise floor of the forward solver and mini-batch variance: too small admits rounding noise, while too large discards genuine slow physical modes.",
      formula: "\\Delta\\theta_{\\text{HIG}} = -\\eta \\sum_{\\sigma_i \\ge \\tau} \\sigma_i^{-1/2}\\, v_i (u_i^T g_y)",
      citations: ["schnell2022hig"]
    },
    {
      id: "dd-011-step-4",
      slideId: "step-4-hig-vs-adam-gn",
      title: "HIG on Coupled Oscillators & Concatenated Mini-Batch Jacobians",
      category: "architecture",
      markdown:
        "On coupled RK4 harmonic-oscillator chains in Schnell et al. [@schnell2022hig], Adam stalls due to multi-mode stiffness and Gauss-Newton explodes with saturated activations. By stacking per-sample Jacobians into a concatenated mini-batch matrix $J_{\\text{batch}}$ before computing the truncated half-inverse SVD, HIG resolves cross-sample gradient conflicts and achieves up to **4 orders of magnitude lower training loss** while keeping neuron activations centered and healthy.",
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
