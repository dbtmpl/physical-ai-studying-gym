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
  toyPaths: Toy3SpacePaths;
  heatRes: HeatSipResult;
  higRes: HigToyRunResult;
  lastKey: string;
}

function ensureSim011(sim: Lab011Sim, params: LabParams): void {
  const lam = clamp(Number(params.anisotropy ?? 3.2), 0.5, 6.0);
  const rotDeg = clamp(Number(params.rotDeg ?? sim.rotDeg), -60, 60);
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

function draw3SpacePanel(ctx: CanvasRenderingContext2D, box: SafeRect, paths: Toy3SpacePaths, lam: number, rotDeg: number) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Ravine Descent: y = [λ u₀, u₁²]", `λ=${lam.toFixed(1)}, φ=${rotDeg.toFixed(0)}°`, PALETTE.blue);
  const pad = 26;
  const side = Math.max(80, Math.min(inner.w - pad * 2, inner.h - pad * 2));
  const cx = inner.x + inner.w * 0.5;
  const cy = inner.y + inner.h * 0.5 + 4;
  const range = 3.0;
  const toX = (x: number) => cx + (x / range) * (side * 0.5);
  const toY = (y: number) => cy - (y / range) * (side * 0.5);

  // Subtle loss contours aligned with rotDeg
  const phi = (rotDeg * Math.PI) / 180;
  for (const r of [0.35, 0.75, 1.25, 1.9, 2.6]) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-phi);
    ctx.strokeStyle = "rgba(100,116,139,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(0, 0, (r / Math.max(0.7, lam * 0.55)) * side * 0.25, r * side * 0.16, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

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
  const tx = toX(clamp(paths.xStar[0], -range, range));
  const ty = toY(clamp(paths.xStar[1], -range, range));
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

  drawPillLabel(ctx, "PG (green) vs GD (red) vs Adam (amber)", cx, inner.y + 8, {
    font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
}

function drawDistanceBars(ctx: CanvasRenderingContext2D, box: SafeRect, paths: Toy3SpacePaths) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Final Distance to Target After 16 Steps", "Lower = Faster", PALETTE.green);
  const items = [
    { label: "GD", val: paths.finalDist.gd, color: PALETTE.red },
    { label: "Adam", val: paths.finalDist.adam, color: PALETTE.amber },
    { label: "GN", val: paths.finalDist.gn, color: PALETTE.purple },
    { label: "PG", val: paths.finalDist.pg, color: PALETTE.green }
  ];
  const maxV = Math.max(0.5, ...items.map((d) => d.val)) * 1.15;
  const padL = 56;
  const padR = 54;
  const pw = Math.max(40, inner.w - padL - padR);
  const rowH = Math.min(48, Math.max(26, (inner.h - 32) / items.length));
  const y0 = inner.y + 18;
  items.forEach((it, idx) => {
    const y = y0 + idx * rowH;
    const bw = (it.val / maxV) * pw;
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(inner.x + padL, y, pw, rowH * 0.56);
    ctx.fillStyle = it.color;
    ctx.fillRect(inner.x + padL, y, bw, rowH * 0.56);
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, inner.x + padL - 8, y + rowH * 0.28);
    ctx.textAlign = "left";
    ctx.fillText(it.val.toFixed(3), inner.x + padL + pw + 8, y + rowH * 0.28);
  });
}

function drawHeatPanel(ctx: CanvasRenderingContext2D, box: SafeRect, heat: HeatSipResult, mode: string) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "1D Inverse Heat Conduction", mode.toUpperCase(), PALETTE.blue);
  const padL = 32;
  const padR = 12;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const yMin = -0.35;
  const yMax = 1.35;
  const toX = (i: number) => px0 + (i / (heat.n - 1)) * pw;
  const toY = (v: number) => py0 + ((yMax - clamp(v, yMin, yMax)) / (yMax - yMin)) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  const plot = (arr: number[], color: string, dash?: number[]) => {
    ctx.save();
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
  drawPillLabel(ctx, "True (dash) · Obs (gray) · Recon (color)", px0 + pw * 0.5, py0 - 9, {
    font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("periodic space s ∈ [0, 2π]", px0 + pw * 0.5, py0 + ph + 15);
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
    const padL = 36;
    const padR = 12;
    const padT = 18;
    const padB = 26;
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
    ctx.fillStyle = PALETTE.sub;
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText("wavenumber k (high k → sharper edges)", px0 + pw * 0.5, py0 + ph + 15);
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
  const padL = 22;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const maxB = Math.max(1, ...hig.activationBins);
  const bw = pw / hig.activationBins.length;
  hig.activationBins.forEach((cnt, idx) => {
    const bh = (cnt / maxB) * ph;
    const isEdge = idx === 0 || idx === hig.activationBins.length - 1;
    ctx.fillStyle = isEdge ? PALETTE.red : PALETTE.blue;
    ctx.fillRect(px0 + idx * bw + 2, py0 + ph - bh, bw - 4, bh);
  });
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("-1 (sat)", px0 + 22, py0 + ph + 15);
  ctx.fillText("0 (healthy)", px0 + pw * 0.5, py0 + ph + 15);
  ctx.fillText("+1 (sat)", px0 + pw - 22, py0 + ph + 15);
}

function drawHigLossPanel(ctx: CanvasRenderingContext2D, box: SafeRect, hig: HigToyRunResult, method: string) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Ill-Conditioned Fit Loss (log₁₀)", method.toUpperCase(), PALETTE.blue);
  const padL = 40;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const logs = hig.lossHistory.map((v) => Math.log10(Math.max(1e-5, v)));
  const maxL = Math.max(0.2, ...logs);
  const minL = Math.min(-3.0, ...logs) - 0.1;
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  ctx.save();
  ctx.strokeStyle = method === "hig_truncate" ? PALETTE.green : method === "hig_clamp" ? PALETTE.red : PALETTE.blue;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  logs.forEach((lv, i) => {
    const px = px0 + (i / Math.max(1, logs.length - 1)) * pw;
    const py = py0 + ((maxL - lv) / Math.max(0.5, maxL - minL)) * ph;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("iteration step (0 → 23)", px0 + pw * 0.5, py0 + ph + 15);
  ctx.textAlign = "right";
  ctx.fillText(`1e${Math.round(maxL)}`, px0 - 4, py0 + 8);
  ctx.fillText(`1e${Math.round(minL)}`, px0 - 4, py0 + ph);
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
      id: "intro-1-ravine",
      kicker: "Stiff Optimization",
      title: "Why Gradient Descent Zig-Zags Down Narrow Valleys",
      body: "Walking straight downhill inside a narrow steep canyon makes you bounce from wall to wall instead of marching along the floor. On screen right now, the left plot draws loss contours for the nonlinear map `y = [λ u₀, u₁²]` rotated by angle `φ`. Red **Gradient Descent (`GD`)** multiplies errors by `Jᵀ` (making steep axes even steeper), stalling far from the origin, while green **Physics Gradients (`PG`)** take a Newton step in `y`-space and march straight to the goal.",
      callout: "GD multiplies by singular value σ (amplifying stiff modes); Gauss-Newton divides by σ; HIG divides by √σ.",
      presetPatch: { anisotropy: 3.4, rotDeg: 28 },
      canvasStage: "toy3",
      hudIndices: [0],
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-heat-double-blur",
      kicker: "Inverse PDE Conditioning",
      title: "Backpropagating Through Heat Blurs Twice",
      body: "Running heat diffusion forward smooths a sharp bar of heat by multiplying Fourier mode `k` by `exp(−νT k²)`. Standard backpropagation multiplies by the *same* forward transpose operator a second time (`exp(−2νT k²)`), erasing sharp corners! Conversely, dividing blindly by `exp(−νT k²)` multiplies tiny sensor noise into huge spikes. The left plot shows true sharp bars (black dashed) versus noisy blurred readings (gray) and the active recovery curve.",
      callout: "Unregularized inversion explodes high-k sensor noise; naive GD erases true sharp edges.",
      presetPatch: { nuT: 0.045, sigmaNoise: 0.09, heatMode: "gd" },
      canvasStage: "heat",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-sip-bayes",
      kicker: "Bayesian Damping",
      title: "SIP Combines Inverse Physics With Frequency Damping",
      body: "**Scale-Invariant Physics (`SIP`)** computes a Newton step in output space `Δy = y* − y`, passes it through a **Bayesian-damped inverse physics solver** to form target `x̃ = x + Δx_PG`, and trains the neural network using a simple `stop_gradient` proxy loss `½||x − x̃||²`. Notice on the right spectrum plot how green `SIP` preserves middle-to-high wavenumbers `k` cleanly without magnifying noise into jagged artifacts.",
      callout: "SIP separates physical inversion (solver step) from neural weight updates (standard Adam on proxy loss).",
      presetPatch: { nuT: 0.045, sigmaNoise: 0.09, heatMode: "sip_bayes" },
      canvasStage: "heat",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-hig-svd",
      kicker: "General Half-Inverse",
      title: "Half-Inverse Gradients Bridge GD and Gauss-Newton",
      body: "What if you have no hand-built inverse solver? **Half-Inverse Gradients (`HIG`)** concatenate the mini-batch Jacobian `J = ∂y/∂θ`, compute its **Singular Value Decomposition (`J = U Σ Vᵀ`)**, and apply the half-inverse **`V Σ⁻¹/² Uᵀ`**. The right histogram shows `tanh` neuron activations: when tiny noise singular values are **truncated to zero**, neurons stay healthy in the center; if they are **clamped to `τ`**, huge `1/√τ` updates slam neurons into red saturation edges.",
      callout: "Exponent −1/2 gives scale invariance across physics and neural layers without blowing up noisy modes.",
      presetPatch: { condLambda: 0.05, tau: 0.04, higMethod: "hig_truncate" },
      canvasStage: "hig",
      hudIndices: [2, 3],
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
      body: "On the left plot, contours curve tightly along the steep axis and stretch far along the flat axis. Remember **Adam** only scales coordinates along the horizontal and vertical axes independently (a diagonal preconditioner). Drag **Scale Factor `λ` up to `>= 4.0`** (or rotate `φ` past `30°`) and watch how `GD` (red) and diagonal `Adam` (amber) stall far away on the right bar chart while green **PG** lands close to zero.",
      tryPrompt: "Increase Scale Factor λ >= 4.0 and verify PG finishes at least 3× closer than GD.",
      presetPatch: { anisotropy: 1.4, rotDeg: 28 },
      canvasStage: "toy3",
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
        "Raising λ stretches the ravine aspect ratio as λ². Because GD operates in transposed-gradient space (Jᵀ) rather than inverted parameter space, a single scalar learning rate cannot move quickly along the flat direction without exploding across the steep wall.",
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
          id: "bridge-011-heat",
          title: "From 2D Ravines to PDE Frequency Modes",
          body: "Step 1 showed two coupled parameters; a real PDE field has dozens of coupled Fourier modes `k`. Each wavenumber acts like its own axis with eigenvalue `exp(−νT k²)`: low `k` changes slowly, while high `k` (sharp edges) decays exponentially fast. The right chart plots mode amplitude `|c_k|` on a log scale.",
          callout: "Notice how sensor noise sits flat across high k while true physical signal falls off steeply."
        }
      ],
      body: "Right now **Naive Inverse** divides every noisy mode by `exp(−νT k²)`, turning tiny sensor errors at `k > 10` into gigantic wild spikes (a classic **ill-posed inversion artifact**, not real heat!). Switch **Heat Inverse Method** to **Bayes SIP** to apply Wiener frequency damping so sharp step edges return without exploding noise.",
      tryPrompt: "Switch Heat Inverse Method to Bayes SIP and observe MSE drop well below Naive Inverse.",
      presetPatch: { heatMode: "naive_inv", nuT: 0.048, sigmaNoise: 0.12 },
      canvasStage: "heat",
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
          return `Mode=${String(p.heatMode)}, MSE=${sim.heatRes.mse.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Bayesian frequency damping multiplies each mode by `a / (a² + σ²/p_k)`. Where signal dominates noise (`a² >> σ²/p_k`), it recovers the exact inverse `1/a`; where noise dominates (`a² << σ²/p_k`), it smoothly damps toward zero.",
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
          id: "bridge-011-hig",
          title: "Jointly Inverting Neural Net + Physics via SVD",
          body: "SIP needed an analytical inverse solver `P⁻¹`. **Half-Inverse Gradients (`HIG`)** remove that requirement by running a **Singular Value Decomposition (`J = U Σ Vᵀ`)** directly on the concatenated mini-batch Jacobian `dy/dθ`. The left chart tracks training loss (`log₁₀`), and the right histogram checks whether `tanh` neurons pile up at the dead saturation walls `±1`.",
          callout: "Pay close attention to the red edge bars at -1 and +1 when clamping is active."
        }
      ],
      body: "Clamping tiny singular values to `τ` instead of zeroing them looks harmless at first, yet `1/√τ` turns uninformative noise vectors into massive parameter jumps! Right now **HIG Clamp** slams updates into the red `±1` `tanh` saturation walls. Switch **Batch Update Rule** to **HIG Trunc** and raise **`τ >= 0.03`** to zero out unreliable modes and restore smooth convergence.",
      tryPrompt: "Switch Batch Update Rule to HIG Trunc with τ >= 0.03.",
      presetPatch: { higMethod: "hig_clamp", tau: 0.004, condLambda: 0.05 },
      canvasStage: "hig",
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
        "Small singular values sit in directions dominated by rounding or Jacobian noise. Truncation discards those directions cleanly (`0`), whereas clamping keeps them alive while inflating their amplitude by `1/√τ`, destroying step direction and saturating activations.",
      takeaway: "In HIG, singular values below τ must always be set to zero (truncated), never clamped to τ.",
      formalization: {
        label: "Truncated Half-Inverse Gradient",
        formula: "\\Delta \\theta_{\\text{HIG}} = -\\eta\\, V \\Sigma^{-1/2}_{\\tau} U^T \\left(\\frac{\\partial \\mathcal{L}}{\\partial y}\\right)^T, \\quad (\\Sigma^{-1/2}_{\\tau})_{ii} = \\begin{cases} \\sigma_i^{-1/2} & \\sigma_i \\ge \\tau \\\\ 0 & \\sigma_i < \\tau \\end{cases}",
        note: "Exponent −1/2 sits halfway between GD (0 / Jᵀ) and full Gauss-Newton (−1 / J⁻¹), keeping small physical modes alive without blowup.",
        citations: ["schnell2022hig"]
      }
    },
    {
      id: "step-4-hig-vs-adam-gn",
      title: "Compare HIG Against Adam & Gauss-Newton Under λ = 0.02",
      body: "In Step 3, truncating small singular values stabilized `HIG`. Now test harsher ill-conditioning (`λ_y = 0.02`, a `50:1` output-scale mismatch common in coupled PDE solvers). Compare **Adam**, **Gauss-Newton**, and **HIG Trunc** directly: Gauss-Newton inverts tiny singular values at power `−1` (aggressive spikes), Adam ignores off-diagonal coupling across mini-batch rows, and `HIG Trunc` keeps the loss descending cleanly.",
      tryPrompt: "Lower Output Scale λ_y <= 0.03 and run HIG Trunc to verify steady convergence under ill-conditioning.",
      presetPatch: { higMethod: "adam", tau: 0.04, condLambda: 0.05 },
      canvasStage: "hig",
      hudIndices: [2, 3],
      visibleControls: ["higMethod", "condLambda", "tau"],
      goal: {
        prompt: "Set λ_y <= 0.03 with HIG Trunc active",
        check: (_sim, p) => Number(p.condLambda) <= 0.03 && String(p.higMethod) === "hig_truncate",
        progressText: (_sim, p) => `λ_y=${Number(p.condLambda).toFixed(2)}, ${String(p.higMethod)}`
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
        "GD scales sensitivities proportional to σ² relative to the target optimum. A single step size η cannot simultaneously stay stable across the steep λ-scaled wall and make progress down the shallow direction."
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
        "Adam keeps only element-wise squared gradients (the diagonal). When physical variables rotate or couple off the coordinate axes, a diagonal scaling cannot align with the valley floor."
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
        "Because the heat operator is symmetric, its transpose in backprop applies exp(−νT k²) a second time. High wavenumbers get doubly crushed, preventing gradient descent from restoring sharp thermal corners."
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
        "SIP relies on a domain-specific or Bayesian-damped inverse solver to compute Δx_PG, which then feeds a cheap Adam proxy loss. HIG skips the inverse solver and jointly inverts NN + physics using an expensive SVD on the concatenated mini-batch Jacobian."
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
        "HIG applies V Σ^(−1/2) Uᵀ, softening the extreme inversion of Gauss-Newton (−1) while counteracting the scale-inversion bias of GD (+1). Combined with zero-truncation below τ, it stabilizes stiff coupled physics training."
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
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    if (stage === "toy3") {
      const inner = { x: panels.left.x + 12, y: panels.left.y + 36, w: panels.left.w - 24, h: panels.left.h - 48 };
      const r = Math.max(40, Math.min(inner.w, inner.h) * 0.35);
      const rad = (state.sim.rotDeg * Math.PI) / 180;
      return [{ id: "rot-handle", x: inner.x + inner.w * 0.5 + Math.cos(-rad) * r, y: inner.y + inner.h * 0.5 + 4 + Math.sin(-rad) * r, radius: 11, label: "Angle φ" }];
    }
    return [{ id: "tau-probe", x: panels.right.x + panels.right.w * 0.5, y: panels.right.y + panels.right.h * 0.45, radius: 10, label: "Inspect" }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab011Sim) {
    if (handleId === "rot-handle") {
      const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
      const cx = panels.left.x + panels.left.w * 0.5;
      const cy = panels.left.y + 36 + (panels.left.h - 48) * 0.5 + 4;
      const ang = (-Math.atan2(ctx.y - cy, ctx.x - cx) * 180) / Math.PI;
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
      for (const h of this.getHandles?.(safe, state) ?? []) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue
        });
      }
      if (panels.left.h >= 210) {
        drawBadge(ctx, "Drag angle handle to rotate ravine", panels.left.x + panels.left.w * 0.5, panels.left.y + panels.left.h - 24, PALETTE.purple);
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
