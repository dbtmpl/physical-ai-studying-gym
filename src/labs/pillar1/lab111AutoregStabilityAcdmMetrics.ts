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
  type AutoregRolloutResult,
  type RolloutModelMode,
  type TempoGanEvaluation,
  type WakeMetricResult,
  evaluateAutoregRollout,
  evaluateTempoGanFrames,
  evaluateWakeMetrics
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

export interface Lab111Sim {
  phaseShift: number;
  rollout: AutoregRolloutResult;
  tempo: TempoGanEvaluation;
  metrics: WakeMetricResult;
  lastKey: string;
}

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return { x: box.x, y: box.y, w: box.w, h: box.h, cx: box.x + box.w * 0.5, cy: box.y + box.h * 0.5, fullW: root.fullW, fullH: root.fullH };
}

function ensureSim111(sim: Lab111Sim, params: LabParams): void {
  const modeRaw = String(params.rolloutMode ?? "teacher_forced");
  const mode: RolloutModelMode =
    modeRaw === "training_noise" || modeRaw === "unrolled_ut" || modeRaw === "koopman_rom" || modeRaw === "acdm_diffusion"
      ? modeRaw
      : "teacher_forced";
  const unrollM = Math.round(clamp(Number(params.unrollM ?? 1), 1, 16));
  const batchSize = Math.round(clamp(Number(params.batchSize ?? 32), 4, 64));
  const ganRaw = String(params.ganMode ?? "spatial_gan");
  const ganMode: "mse_blur" | "spatial_gan" | "tempogan" =
    ganRaw === "mse_blur" ? "mse_blur" : ganRaw === "tempogan" ? "tempogan" : "spatial_gan";
  const shift = clamp(Number(params.phaseShift ?? sim.phaseShift), 0, 6);
  sim.phaseShift = shift;
  const key = `${mode}|${unrollM}|${batchSize}|${ganMode}|${shift.toFixed(1)}`;
  if (key !== sim.lastKey) {
    sim.rollout = evaluateAutoregRollout({ mode, unrollM, batchSize });
    sim.tempo = evaluateTempoGanFrames(ganMode);
    sim.metrics = evaluateWakeMetrics(shift);
    sim.lastKey = key;
  }
}

const Lab111Inspector: React.FC<LabInspectorProps<Lab111Sim>> = ({ sim, params }) => {
  ensureSim111(sim, params);
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "100-Step Rollout Stability"),
      React.createElement("div", null, `Stable Runs: ${sim.rollout.stableRunPct}%`),
      React.createElement("div", null, `Final Energy / Ref: ${sim.rollout.finalGrowthRatio.toFixed(2)}x`),
      React.createElement("div", null, `tempoGAN Advect Err: ${sim.tempo.advectedDiscrepancy.toFixed(3)}`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Metric Paradox (Shift vs. Blur)"),
      React.createElement("div", null, `RMSE (Shifted / Blur): ${sim.metrics.shiftedRmse.toFixed(3)} / ${sim.metrics.blurRmse.toFixed(3)}`),
      React.createElement("div", null, `LSiM (Shifted / Blur): ${sim.metrics.shiftedLsim.toFixed(3)} / ${sim.metrics.blurLsim.toFixed(3)}`),
      React.createElement("div", null, `PSD Err (Shifted / Blur): ${sim.metrics.shiftedPsdErr.toFixed(3)} / ${sim.metrics.blurPsdErr.toFixed(3)}`)
    )
  );
};

function formatGanMode(ganMode: string): string {
  switch (ganMode) {
    case "mse_blur":
      return "MSE Blur";
    case "tempogan":
      return "tempoGAN";
    default:
      return "Spatial GAN";
  }
}

function drawFieldGrid(
  ctx: CanvasRenderingContext2D,
  grid: number[][],
  x: number,
  y: number,
  w: number,
  h: number,
  label: string,
  bounds?: { x: number; y?: number; w: number; h?: number }
) {
  const n = grid.length;
  const cw = w / n;
  const ch = h / n;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = divergingColor(clamp(grid[j][i], -1, 1), 0.92);
      ctx.fillRect(x + i * cw, y + j * ch, cw + 0.5, ch + 0.5);
    }
  }
  ctx.strokeStyle = PALETTE.slate;
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, h);
  drawPillLabel(ctx, label, x + w * 0.5, y - 10, {
    font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
    padX: 5,
    padY: 2,
    bounds
  });
}

function drawRolloutStage(ctx: CanvasRenderingContext2D, left: SafeRect, right: SafeRect, r: AutoregRolloutResult, mode: string) {
  const inL = drawPanelFrame(ctx, left.x, left.y, left.w, left.h, "Normalized Energy Over 100 Rollout Steps", `Stable: ${r.stableRunPct}%`, r.stableRunPct > 80 ? PALETTE.green : PALETTE.red);
  const padL = inL.w < 320 ? 32 : 38;
  const padR = 10;
  const padT = 26;
  const padB = 22;
  const pw = Math.max(40, inL.w - padL - padR);
  const ph = Math.max(36, inL.h - padT - padB);
  const px0 = inL.x + padL;
  const py0 = inL.y + padT;
  const maxE = 9.6;
  const toX = (t: number) => px0 + (t / r.tSteps) * pw;
  const toY = (e: number) => py0 + ph - (clamp(e, 0, maxE) / maxE) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  // Dashed 1.0x reference line
  const yOne = toY(1.0);
  ctx.save();
  ctx.strokeStyle = PALETTE.mute;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(px0, yOne);
  ctx.lineTo(px0 + pw, yOne);
  ctx.stroke();
  ctx.restore();

  if (mode === "acdm_diffusion") {
    ctx.fillStyle = "rgba(27,175,122,0.18)";
    ctx.beginPath();
    r.acdmSpreadUpper.forEach((v, t) => (t === 0 ? ctx.moveTo(toX(t), toY(v)) : ctx.lineTo(toX(t), toY(v))));
    for (let t = r.tSteps; t >= 0; t--) ctx.lineTo(toX(t), toY(r.acdmSpreadLower[t]));
    ctx.closePath();
    ctx.fill();
  }

  const plot = (arr: number[], color: string, dash?: number[]) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.3;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, t) => (t === 0 ? ctx.moveTo(toX(t), toY(v)) : ctx.lineTo(toX(t), toY(v))));
    ctx.stroke();
    ctx.restore();
  };
  plot(r.refEnergy, PALETTE.ink, [5, 4]);
  plot(r.predEnergy, r.stableRunPct >= 80 ? PALETTE.green : PALETTE.red);
  drawPillLabel(ctx, "Ref Energy (dash) vs. Rollout (solid)", px0 + pw * 0.5, py0 - 13, {
    font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
    padX: 6,
    padY: 2,
    bounds: { x: inL.x, y: inL.y, w: inL.w, h: inL.h }
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("9.6×", px0 - 4, toY(maxE) + 2);
  ctx.fillText("5×", px0 - 4, toY(5.0));
  if (toY(0) - yOne >= 18) {
    ctx.fillText("1×", px0 - 4, yOne);
  }
  ctx.fillText("0", px0 - 4, toY(0));
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("rollout step (0 → 100)", px0 + pw * 0.5, py0 + ph + 14);

  const inR = drawPanelFrame(
    ctx,
    right.x,
    right.y,
    right.w,
    right.h,
    "Final Wake Energy Spectrum E(k)",
    humanizeCanvasLabel(mode),
    PALETTE.purple
  );
  const rPadL = inR.w < 320 ? 30 : 36;
  const rPadT = 26;
  const rPadB = 22;
  const rpw = Math.max(40, inR.w - rPadL - 10);
  const rph = Math.max(36, inR.h - rPadT - rPadB);
  const rx0 = inR.x + rPadL;
  const ry0 = inR.y + rPadT;
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(rx0, ry0, rpw, rph);
  const pLog = (v: number) => ry0 + ((0.5 - clamp(Math.log10(Math.max(1e-3, v)), -3.0, 0.5)) / 3.5) * rph;
  const plotS = (arr: number[], color: string, dash?: number[]) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => {
      const px = rx0 + (i / (arr.length - 1)) * rpw;
      if (i === 0) ctx.moveTo(px, pLog(v));
      else ctx.lineTo(px, pLog(v));
    });
    ctx.stroke();
    ctx.restore();
  };
  plotS(r.psdRef, PALETTE.ink, [5, 4]);
  plotS(r.psdPred, PALETTE.purple);
  drawPillLabel(ctx, "True Spectrum (dash) vs. Rollout (purple)", rx0 + rpw * 0.5, ry0 - 13, {
    font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
    padX: 6,
    padY: 2,
    bounds: { x: inR.x, y: inR.y, w: inR.w, h: inR.h }
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("10⁰", rx0 - 4, pLog(1));
  ctx.fillText("10⁻²", rx0 - 4, pLog(0.01));
  ctx.fillText("10⁻³", rx0 - 4, pLog(0.001));
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("wavenumber k (high k → small eddies)", rx0 + rpw * 0.5, ry0 + rph + 14);
}

export const lab111AutoregStabilityAcdmMetrics: LabDefinition<Lab111Sim> = {
  slug: "autoregressive-stability-acdm-metrics",
  code: "1.11",
  pillarId: "pillar1",
  title: "Rollout Stability, ACDM, tempoGAN & Flow Metrics",
  shortTitle: "Rollout, ACDM & LSiM",
  subtitle:
    "Diagnose exponential autoregressive blowup, stabilize long horizons via unrolling/training noise/ACDM, cut GAN flicker with velocity advection, and expose why RMSE favors blur over shifted eddies.",
  tags: ["ML Architecture", "2026 Frontier"],
  previewKind: "acdm",
  controlsSummary:
    "Switch rollout stabilizers (teacher-forced, noise, unrolled M, Koopman, ACDM), toggle tempoGAN frame triplets, and drag phase shift.",
  landmarkPapers: ["thuerey2021pbdl", "kohl2023acdm", "xie2018tempogan", "kohl2020lsim", "wiewel2019lss", "list2025unrolled"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-rollout-blowup",
      kicker: "Long-Horizon Rollouts",
      title: "Why 1-Step Accurate Models Explode at Step 60",
      body: "Imagine whispering a sentence down a line of `100` people: tiny slips add up until the message turns into pure nonsense. Forecasting weather or turbulent aircraft wakes over hundreds of time steps faces the exact same compounding risk. **Teacher forcing** ($M = 1$) trains a neural simulator to predict only one step ahead ($\\hat{u}_{t+1}$) starting from clean ground truth ($u_t$), never feeding its own slightly imperfect output back as the next input.\n\nWhen deployed freely in an **autoregressive rollout** (feeding each prediction back into the next step), tiny errors nudge the state off the training distribution and amplify step by step. On the left panel, **Normalized Energy** (total predicted energy divided by initial reference energy, where dashed `1.0x` means steady energy) explodes upward in red. On the right panel, the **wake energy spectrum** $E(k)$ plots energy across spatial frequencies called **wavenumbers** $k$ (low $k$ = large swirls, high $k$ = tiny eddies). Notice the purple rollout curve spiking wildly at high $k$: that blowup is a **feedback distribution-shift artifact**, not real fluid turbulence. Next, we compare deterministic ways to tame it.",
      callout: "Low 1-step validation error never guarantees long-horizon stability during free-running autoregressive rollout.",
      presetPatch: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-unroll-koopman",
      kicker: "Deterministic Fixes",
      title: "Training Noise, Multi-Step Unrolling, and Koopman ROM",
      body: "Slide 1 showed why a model trained on single clean steps blows up once it must live with its own mistakes. To keep deterministic simulators stable, researchers test three complementary fixes on multi-scale encoder-decoder **U-Nets**. First, **training noise** (`tn`) perturbs clean inputs slightly during training so the network learns to forgive small imperfections. Second, **multi-step unrolling** (`ut`) feeds the network's own output back for $M$ consecutive steps inside the training loop, directly penalizing compounding drift.\n\nInterestingly, pairing longer unroll horizons $M$ with smaller **mini-batches** stabilizes rollouts even further: noisier stochastic gradients steer optimization toward flatter, wider loss basins that react gently to tiny input nudges (though raising $M$ achieves stability faster per hour of GPU training than shrinking batches alone). A third option is a **Koopman Reduced-Order Model (ROM)**, which compresses the fluid into a small latent vector and advances time with a linear matrix; it stays rock-steady, yet tends to damp fine high-$k$ eddies. Next, we meet a probabilistic method that keeps both stability and crisp small swirls.",
      callout: "Multi-step unrolling exposes compounding rollout error directly during training, lifting Stable Runs far above single-step teacher forcing.",
      presetPatch: { rolloutMode: "unrolled_ut", unrollM: 8, batchSize: 8 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-acdm",
      kicker: "Generative Rollouts",
      title: "ACDM Denoises Every Step Back Onto the Physics Manifold",
      body: "Slide 2 showed that deterministic fixes face a stubborn tug-of-war: overly aggressive damping keeps energy bounded at the cost of erasing small high-$k$ swirls, whereas sharp deterministic steps still risk drifting over thousands of frames. Real turbulent wakes are also **chaotic**, meaning tiny unmeasurable disturbances grow into genuinely different yet equally valid eddy patterns.\n\n**Autoregressive Conditional Diffusion Models (ACDM)** break this tradeoff by generating each next frame through $R$ iterative denoising passes conditioned on recent wake frames and flow parameters $c$ (such as Mach number). Every denoising step actively pulls drifting states straight back onto the **data manifold** of physically realistic wakes, preventing runaway blowup natively. On the left, notice the green **ensemble uncertainty band** hugging the `1.0x` energy line honestly as chaotic realizations spread apart; on the right, the purple $E(k)$ spectrum tracks the dashed truth cleanly all the way into fine high-$k$ turbulence. Next, we zoom into frame-to-frame texture coherence in super-resolution.",
      callout: "Iterative denoising pulls states back onto the physical manifold at every step, preserving crisp high-k turbulence and honest ensemble spread.",
      presetPatch: { rolloutMode: "acdm_diffusion", unrollM: 8, batchSize: 8 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-tempogan",
      kicker: "Temporal Coherence",
      title: "Why Frame-by-Frame GANs Flicker Between Steps",
      body: "Slides 1 through 3 focused on keeping whole-field energy and spectra accurate over long rollouts. Now consider a related task: **super-resolution**, where a neural network upscales a coarse, low-resolution fluid simulation into crisp high-detail video frames (`t - 1`, `t`, `t + 1`). Training with plain squared error (`MSE Blur`) plays it safe by smearing away all fine swirls.\n\nA **Spatial GAN** (Generative Adversarial Network) restores crisp detail on individual snapshots, yet it invents fine curls independently on each frame. Watching the video reveals violent strobing flicker from `t - 1` to `t + 1` (a pure **temporal-inconsistency artifact**). **`tempoGAN`** solves this by adding a temporal discriminator that first warps neighboring frames along the local fluid velocity ($\\mathcal{A}_{\\pm \\mathbf{v}\\Delta t}$) so it can compare each eddy against its own moving past and future. That keeps **Advected Discrepancy** (co-moving flicker) low while keeping **Sharpness** high. Next, we uncover why the standard evaluation metric itself often rewards blurry models.",
      callout: "Compare frame triplets: MSE smears curls away, Spatial GAN flickers independently, and tempoGAN advects swirls smoothly.",
      presetPatch: { ganMode: "spatial_gan" },
      canvasStage: "tempogan",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-rmse-paradox",
      kicker: "Double-Penalty Paradox",
      title: "Why Pixelwise RMSE Scores a Dead Blur Above a Real Wake",
      body: "Imagine grading two weather forecasts of a sharp thunderstorm cell. Forecast A predicts the exact right storm shape and wind speed, only shifted `3` pixels east; Forecast B predicts bland drizzle everywhere with no storm at all. Any scientist immediately prefers Forecast A, yet standard pixelwise **Root Mean Squared Error (RMSE)** routinely scores the bland blur better!\n\nOn screen are three wake tiles: the true **Reference** on the left, a crisp **Shifted** vortex street in the middle, and a washed-out **MSE Blur** on the right. Because `RMSE` subtracts matching pixel coordinates rigidly, shifting a sharp vortex incurs a **double penalty**: one large error where the true peak vanished, and a second large error where the shifted peak landed. A flat blurry wake only pays once per eddy, so it mathematically beats the realistic shifted wake on `RMSE`. Training or benchmarking chaotic flows with pixelwise error alone actively teaches networks to erase turbulence. Next, we introduce two physics-aware metrics that fix this blind spot.",
      callout: "Pixelwise RMSE double-penalizes slightly shifted eddies, rewarding models that blur turbulent detail into flat gray.",
      presetPatch: { phaseShift: 3.0 },
      canvasStage: "metrics",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-lsim-psd",
      kicker: "Physics-Aware Metrics",
      title: "Multiscale LSiM and Power Spectral Density",
      body: "Slide 5 exposed the double-penalty paradox: rigid pixel-by-pixel comparison punishes tiny phase shifts more harshly than deleting entire vortices. To grade turbulent simulations honestly, we need metrics that care about physical structure and multi-scale energy rather than exact pixel alignment.\n\n**LSiM** (*Learned Simulation Metric*) passes both the true and predicted fields through a multiscale Siamese convolutional network and compares pooled feature maps $\\phi_\\ell(u)$ across coarse and fine layers. Pooling makes `LSiM` tolerant of small spatial shifts while remaining sharply sensitive to missing swirls. Pairing `LSiM` with **Power Spectral Density (PSD)** error checks energy $E(k)$ across every wavenumber $k$, catching spectral blur immediately. In the HUD, **`Sh/Bl`** prints `Shifted / Blurred` error side by side: a trustworthy metric gives a strictly smaller number to the crisp shifted wake than to the blur. Next, you will take the controls across all four experiments.",
      callout: "Even at a noticeable phase shift, multiscale LSiM and spectral PSD correctly judge the crisp shifted wake far superior to MSE Blur.",
      presetPatch: { phaseShift: 4.5 },
      canvasStage: "metrics",
      hudIndices: [2, 3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    rolloutMode: "teacher_forced",
    unrollM: 1,
    batchSize: 32,
    ganMode: "spatial_gan",
    phaseShift: 3.0
  },
  controls: [
    {
      kind: "segment",
      key: "rolloutMode",
      label: "Rollout Strategy",
      options: [
        { value: "teacher_forced", label: "Teacher M=1" },
        { value: "training_noise", label: "Noise (tn)" },
        { value: "unrolled_ut", label: "Unrolled (ut)" },
        { value: "koopman_rom", label: "Koopman ROM" },
        { value: "acdm_diffusion", label: "ACDM" }
      ]
    },
    { kind: "slider", key: "unrollM", label: "Unroll Horizon (M)", min: 1, max: 16, step: 1, format: (v) => `${Math.round(v)}`, visibleWhen: (p) => p.rolloutMode === "unrolled_ut" },
    { kind: "slider", key: "batchSize", label: "Mini-Batch Size", min: 4, max: 64, step: 4, format: (v) => `${Math.round(v)}`, visibleWhen: (p) => p.rolloutMode === "unrolled_ut" },
    {
      kind: "segment",
      key: "ganMode",
      label: "Super-Res Model",
      options: [
        { value: "mse_blur", label: "MSE Blur" },
        { value: "spatial_gan", label: "Spatial GAN" },
        { value: "tempogan", label: "tempoGAN" }
      ]
    },
    { kind: "slider", key: "phaseShift", label: "Vortex Phase Shift", min: 0, max: 6, step: 0.5, unit: "px", format: (v) => v.toFixed(1) }
  ],
  presets: [
    { id: "tf-blowup", label: "Teacher-Forced Blowup", description: "M=1 training diverges quickly across high-k modes.", params: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 } },
    { id: "ut-stabilized", label: "Unrolled U-Net (M=12, B=8)", description: "Long unrolls + small mini-batches achieve stable energy.", params: { rolloutMode: "unrolled_ut", unrollM: 12, batchSize: 8 } },
    { id: "acdm-stable", label: "ACDM Diffusion Rollout", description: "Probabilistic denoising locks high-k spectra with calibrated spread.", params: { rolloutMode: "acdm_diffusion", unrollM: 8, batchSize: 8 } },
    { id: "tempogan-triplet", label: "tempoGAN Advected Coherence", description: "Velocity-advected temporal discriminator suppresses flicker.", params: { ganMode: "tempogan" } }
  ],
  steps: [
    {
      id: "step-1-unroll-stability",
      title: "Stabilize 100-Step Rollout Energy via Unrolling",
      body: "Right now the simulator runs with single-step **Teacher forcing** (`M = 1`). Because training only showed clean ground-truth states, feeding predictions back over `100` steps lets tiny high-$k$ eddy errors compound exponentially until the red energy curve blasts off the chart and **Stable Runs** collapses.\n\nStabilize this deterministic U-Net using the two training levers from Slide 2. Switch to multi-step unrolled training so the network sees and corrects its own compounding drift over a substantial horizon $M$, and tighten the mini-batch size so noisier gradient updates settle into a flatter, wider stability basin. Keep tuning until the rollout curve turns green near `1.0x` energy with high run-to-run reliability.",
      tryPrompt: "Configure multi-step unrolled training with a long rollout horizon and compact mini-batches until the 100-step energy trace turns reliably stable near `1.0x`.",
      presetPatch: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode", "unrollM", "batchSize"],
      goal: {
        prompt: "Achieve a reliably stable deterministic 100-step rollout using multi-step unrolled training so normalized energy stays bounded near `1.0x`.",
        hint: "Choose Unrolled (ut) in Rollout Strategy, extend Unroll Horizon (M) well into the upper half of its range, and shrink Mini-Batch Size to help optimization land in a flatter stability basin.",
        check: (sim, p) => {
          ensureSim111(sim, p);
          return String(p.rolloutMode) === "unrolled_ut" && Number(p.unrollM) >= 8 && Number(p.batchSize) <= 16 && sim.rollout.stableRunPct >= 85;
        },
        progressText: (sim, p) => {
          ensureSim111(sim, p);
          return `Stable=${sim.rollout.stableRunPct}%, M=${Math.round(Number(p.unrollM))}`;
        }
      },
      whyExplanation:
        "Backpropagating through multi-step predictions forces the network to damp the unstable high-wavenumber eigenmodes that normally amplify during closed-loop rollouts. Pairing that multi-step feedback with smaller mini-batches injects stochastic optimization noise that avoids sharp, brittle minima, keeping normalized kinetic energy close to `1.0x` across nearly every test trajectory.",
      takeaway: "Multi-step unrolled training paired with compact mini-batches dramatically extends deterministic autoregressive stability.",
      formalization: {
        label: "Spectral Stability Over Horizon T",
        formula: "E(t) = \\sum_{k} |\\hat{u}_k(t)|^2 \\;\\sim\\; \\rho_{\\text{eff}}^{2t}",
        note: "Here $\\rho_{\\text{eff}}$ is the effective per-step error multiplier (even $\\rho_{\\text{eff}} = 1.02$ grows by $1.02^{200} \\approx 52\\times$ over `200` steps); Koopman latent linear ROMs stay stable too, yet often damp fine high-$k$ eddies.",
        citations: ["list2025unrolled", "wiewel2019lss"]
      }
    },
    {
      id: "step-2-acdm-spectra",
      title: "Recover High-k Wake Spectra With ACDM",
      bridgePages: [
        {
          id: "bridge-111-koopman-to-acdm",
          kicker: "Concept Bridge",
          title: "Koopman ROM Damping vs. Manifold-Preserving Diffusion",
          body: "Step 1 stabilized energy with multi-step unrolled training. Now inspect the **Koopman ROM** preset currently on screen, which projects the flow into a compact latent space and steps forward with a linear matrix. Look at the HUD: **Stable Runs** reads `100%`, which looks great at first glance.\n\nHowever, stability alone can hide smeared physics! Look closely at the right-hand energy spectrum $E(k)$: the purple curve drops noticeably below the dashed black truth at high wavenumbers $k$ because linear damping quietly erases small turbulent swirls. Next, you will switch to **ACDM** to preserve both unconditional stability and crisp high-$k$ turbulence.",
          callout: "Watch the missing high-k tail under Koopman ROM on the right spectrum chart before switching to probabilistic diffusion.",
          presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
          canvasStage: "rollout",
          hudIndices: [0]
        }
      ],
      body: "On screen, **Koopman ROM** keeps energy from blowing up (`100%` stable runs), yet look at the right-hand spectrum $E(k)$: its purple line falls well short of the dashed truth at high wavenumbers $k$, meaning fine eddies have been damped away into an overly smooth wake.\n\nTo capture both long-horizon stability and sharp turbulent detail simultaneously, switch **Rollout Strategy** to the conditional diffusion model (**ACDM**) that iteratively denoises every forecast step back onto the physical data manifold. Watch the green ensemble spread band appear around `1.0x` energy on the left while the purple $E(k)$ curve locks tightly onto the true high-$k$ spectrum on the right.",
      tryPrompt: "Replace the spectrally damped Koopman rollout with the manifold-preserving conditional diffusion rollout and inspect both the ensemble band and high-$k$ spectrum.",
      presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode"],
      goal: {
        prompt: "Restore the full high-wavenumber turbulence spectrum while maintaining `100%` rollout stability and calibrated chaotic ensemble spread.",
        hint: "Select ACDM in Rollout Strategy to switch from linear latent damping to autoregressive conditional denoising.",
        check: (_sim, p) => String(p.rolloutMode) === "acdm_diffusion",
        progressText: (_sim, p) => `Mode: ${humanizeCanvasLabel(String(p.rolloutMode))}`
      },
      whyExplanation:
        "Unlike deterministic linear operators that gain stability by shrinking high-frequency energy, conditional diffusion projects noisy intermediate states back toward the empirical distribution of real turbulent snapshots at every step. That projection halts unbounded drift while faithfully reproducing the cascade of fine eddies and expressing honest chaotic spread across ensemble draws.",
      takeaway: "Autoregressive Conditional Diffusion achieves long-horizon stability while preserving sharp turbulent spectra and realistic sample spread.",
      formalization: {
        label: "Autoregressive Conditional Denoising",
        formula: "p_\\theta(u_{t+1} \\mid u_t, u_{t-1}, \\text{Ma}) = \\int p_\\theta(u_{t+1}^0 \\mid u_{t+1}^{1:R}, c)\\, du^{1:R}",
        note: "Denoises over $R$ iterative steps conditioned on context $c$ (prior flow frames and transonic Mach number $\\text{Ma}$).",
        citations: ["kohl2023acdm"]
      }
    },
    {
      id: "step-3-tempogan",
      title: "Cut Sub-Grid Flicker With Velocity-Advected Triplets",
      bridgePages: [
        {
          id: "bridge-111-gan",
          kicker: "Concept Bridge",
          title: "From Rollout Energy to Frame-to-Frame Texture",
          body: "Steps 1 and 2 evaluated whole-field energy and spectral stability over `100` steps. Now we switch views to three consecutive super-resolution vorticity frames (`t - 1`, `t`, `t + 1`) to examine **temporal coherence**, meaning whether small eddies travel smoothly across frames instead of strobing randomly.\n\nAn `MSE Blur` upscaler smears out fine structure completely. A per-frame `Spatial GAN` restores crisp curls yet hallucinates a fresh pattern at every timestamp, inflating **Advected Discrepancy** (the mismatch left after warping frames along fluid velocity $\\mathcal{A}_{\\pm \\mathbf{v}\\Delta t}$). Next, you will activate **`tempoGAN`** to enforce moving-frame consistency.",
          callout: "Low Advected Discrepancy paired with high Sharpness means fine eddies persist physically as the fluid flows.",
          presetPatch: { ganMode: "spatial_gan" },
          canvasStage: "tempogan",
          hudIndices: [1]
        }
      ],
      body: "Look across the three consecutive snapshots (`t - 1`, `t`, `t + 1`) generated by the starting **Spatial GAN**. Each individual tile looks sharp, yet compare the small swirls from one frame to the next: because the spatial discriminator inspects only single isolated frames, synthesized eddies jump and strobe unphysically in time, keeping **Adv. Flicker** (advected discrepancy) high.\n\nSwitch the **Super-Res Model** to the temporally coherent architecture that checks velocity-advected triplets ($\\mathcal{A}_{+\\mathbf{v}\\Delta t}(u_{t-1})$, $u_t$, $\\mathcal{A}_{-\\mathbf{v}\\Delta t}(u_{t+1})$) in the moving fluid frame. Watch advected flicker drop sharply without sacrificing crisp turbulent **Sharpness**.",
      tryPrompt: "Switch to the velocity-coherent super-resolution model so synthesized eddies glide persistently across frames and advected flicker drops sharply.",
      presetPatch: { ganMode: "spatial_gan" },
      canvasStage: "tempogan",
      hudIndices: [1],
      visibleControls: ["ganMode"],
      goal: {
        prompt: "Eliminate frame-to-frame GAN strobing by activating velocity-advected temporal supervision while retaining crisp sub-grid sharpness.",
        hint: "Choose tempoGAN in the Super-Res Model selector and compare Adv. Flicker and Sharpness against Spatial GAN and MSE Blur.",
        check: (sim, p) => {
          ensureSim111(sim, p);
          return String(p.ganMode) === "tempogan" && sim.tempo.advectedDiscrepancy < 0.14;
        },
        progressText: (sim, p) => {
          ensureSim111(sim, p);
          return `AdvErr = ${sim.tempo.advectedDiscrepancy.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Checking raw pixel differences between consecutive frames fails because real turbulent swirls move downstream with velocity $\\mathbf{v}$. By warping frames $t - 1$ and $t + 1$ into the co-moving reference frame of time $t$, the temporal discriminator rewards eddies that genuinely advect with the flow and rejects independent frame-by-frame hallucinations.",
      takeaway: "Velocity-advected temporal discriminators keep synthesized sub-grid turbulence coherent across time without blurring detail.",
      formalization: {
        label: "Lagrangian-Advected Triplet",
        formula: "D_t\\!\\left(\\mathcal{A}_{+\\mathbf{v}\\Delta t}(u_{t-1}),\\; u_t,\\; \\mathcal{A}_{-\\mathbf{v}\\Delta t}(u_{t+1})\\right)",
        note: "Compares neighboring frames in the co-moving fluid frame rather than fixed stationary pixel coordinates.",
        citations: ["xie2018tempogan"]
      }
    },
    {
      id: "step-4-lsim-paradox",
      title: "Expose the Phase-Shift RMSE Paradox",
      bridgePages: [
        {
          id: "bridge-111-metrics",
          kicker: "Concept Bridge",
          title: "Why Your Loss Metric Shapes What Networks Generate",
          body: "Steps 1 through 3 explored rollout stability and temporal texture; now we inspect the grading ruler that decides which simulator wins. On screen sit three vorticity tiles: the **Reference** wake, a crisp **Shifted** wake offset slightly sideways, and a washed-out **MSE Blur** wake.\n\nBeneath the tiles (and in the HUD `Sh/Bl` readouts showing `Shifted / Blurred` error), compare rigid pixelwise **RMSE** against multiscale **LSiM** (Siamese CNN feature maps $\\phi_\\ell$) and wavenumber **PSD** error. Starting at a tiny offset, all metrics agree that the crisp wake beats the blur. Next, you will shift the wake sideways to trigger the **double-penalty paradox** where `RMSE` reverses the true physical ranking.",
          callout: "Watch the RMSE Sh/Bl HUD badge flip red the moment pixelwise error starts preferring the blurry wake over the crisp shifted wake.",
          presetPatch: { phaseShift: 0.5 },
          canvasStage: "metrics",
          hudIndices: [2, 3]
        }
      ],
      body: "Right now the shifted vortex street sits almost perfectly aligned with the Reference, so `RMSE`, `LSiM`, and `PSD` all rank the crisp wake far better than the washed-out `MSE Blur`. In any real turbulent forecast, however, slight chaotic timing uncertainty inevitably shifts vortices by a few pixels.\n\nIncrease the horizontal vortex displacement (using the slider or dragging the **Shift** handle on the canvas) until you trigger the **double-penalty paradox**: find the regime where rigid pixelwise `RMSE` mistakenly gives a *lower* (better) score to the dead blurry field than to the crisp shifted vortex street, while multiscale `LSiM` and spectral `PSD` still rank the realistic shifted wake clearly superior. Then answer the concept check.",
      tryPrompt: "Displace the crisp vortex street sideways far enough to trigger the double-penalty paradox where RMSE favors MSE Blur while LSiM and PSD still prefer the crisp shifted wake.",
      presetPatch: { phaseShift: 0.5 },
      canvasStage: "metrics",
      hudIndices: [2, 3],
      visibleControls: ["phaseShift"],
      goal: {
        prompt: "Trigger the double-penalty paradox where pixelwise RMSE ranks the blurry wake better than the crisp shifted wake while LSiM still favors the shifted wake.",
        hint: "Drag the Shift handle or move Vortex Phase Shift smoothly rightward until the RMSE readout turns red (blurred score below shifted score) while LSiM stays green.",
        check: (sim, p) => {
          ensureSim111(sim, p);
          return Number(p.phaseShift) >= 2.5 && sim.metrics.blurRmse < sim.metrics.shiftedRmse && sim.metrics.shiftedLsim < sim.metrics.blurLsim;
        },
        progressText: (sim, p) => {
          ensureSim111(sim, p);
          return `Shift=${Number(p.phaseShift).toFixed(1)} px`;
        }
      },
      whyExplanation:
        "Subtracting fields pixel by pixel charges a misaligned vortex twice: once for the missing intensity at its original spot and a second time for the extra intensity at its displaced spot. Predicting a low-amplitude blur avoids the second penalty, fooling raw `RMSE` into crowning an unphysical mush as the winner, whereas pooled neural features (`LSiM`) and Fourier energy spectra (`PSD`) remain robust to modest shifts and catch missing vorticity immediately.",
      takeaway: "Always pair spectral PSD and multiscale learned metrics (`LSiM`) with pointwise error when evaluating chaotic or turbulent flows.",
      formalization: {
        label: "Multiscale Similarity vs. Pixelwise L₂",
        formula: "\\text{LSiM}(u, v) = \\sum_{\\ell} w_\\ell\\, \\|\\phi_\\ell(u) - \\phi_\\ell(v)\\|_2",
        note: "Pooled multiscale Siamese CNN features align far better with physical similarity rankings than rigid pixelwise $L_2$.",
        citations: ["kohl2020lsim"]
      },
      microCheck: {
        question: "Two neural weather models forecast a sharp vortex street. Model A predicts the exact eddy intensity and shape shifted `3` pixels downstream; Model B predicts a nearly flat gray blur. Why does pixelwise RMSE score Model B better?",
        options: [
          "Because RMSE weights high-wavenumber Fourier modes inversely by $1/k^2$",
          "Because rigid pixel subtraction charges Model A a double penalty (missing peak at the old site plus extra peak at the new site), whereas flat blur pays only once",
          "Because blurred wakes strictly conserve total enstrophy and kinetic energy across all spatial scales",
          "Because shifting a periodic field by `3` pixels introduces floating-point division by zero at boundaries"
        ],
        correctIndex: 1,
        hint: "Add up the squared differences at both the reference vortex center and the shifted vortex center for Model A versus Model B.",
        explanation:
          "A displaced sharp peak pays squared error at two separate locations (where the reference peak was and where the predicted peak landed), totaling roughly twice the peak's energy, while a flat zero prediction only pays once. Multiscale `LSiM` and spectral `PSD` avoid this double-penalty trap."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab111-q1",
      title: "Autoregressive Rollout Blowup Mechanism",
      question: "A U-Net fluid predictor achieves tiny `1`-step validation error under teacher forcing ($M = 1$), yet its energy explodes past `5x` around step `60` of free-running inference. What drives this failure?",
      options: [
        "Each step's tiny prediction imperfection feeds back as the next step's input, accumulating out-of-distribution shift that amplifies high-$k$ errors exponentially",
        "Teacher forcing trains the network with negative kinematic viscosity that flips sign only after step `50`",
        "Fourier energy spectra $E(k)$ become mathematically undefined past `40` discrete time steps",
        "Large mini-batches prevent convolutional filters from preserving translational equivariance"
      ],
      correctIndex: 0,
      hint: "Compare what inputs the model sees during 1-step teacher-forced training versus closed-loop multi-step rollout.",
      explanation:
        "Under teacher forcing, the model always receives clean ground-truth inputs. During free rollout, its own minor errors enter the next forward pass, pushing states off the training manifold and compounding into spectral blowup."
    },
    {
      id: "lab111-q2",
      title: "Unroll Horizon vs. Mini-Batch Size",
      question: "In deterministic U-Net rollout stability studies, how do extending the training unroll horizon $M$ and shrinking the mini-batch size compare as stabilization levers?",
      options: [
        "Only giant mini-batches stabilize rollouts, while longer unroll horizons $M$ always worsen energy blowup",
        "Both longer unroll horizons $M$ and smaller mini-batches boost rollout stability, with longer unrolls typically buying stability at lower wall-clock training cost",
        "Neither hyperparameter changes rollout stability once the flow enters the turbulent regime",
        "Injecting mild training noise (`tn`) causes immediate single-step divergence during inference"
      ],
      correctIndex: 1,
      hint: "Recall which training lever directly exposes closed-loop drift while converging faster in wall-clock time.",
      explanation:
        "Unrolling across $M$ steps directly penalizes compounding rollout drift, while smaller mini-batches add stochastic gradient noise that favors flatter, more robust minima. Combining both raises stability strongly, with unroll length offering the stronger speed-to-stability payoff."
    },
    {
      id: "lab111-q3",
      title: "Why tempoGAN Warps Neighboring Frames by Velocity",
      question: "Why does `tempoGAN` advect frames $t - 1$ and $t + 1$ along the local fluid velocity field before feeding the triplet into its temporal discriminator?",
      options: [
        "To disable the spatial discriminator so training relies purely on pixelwise $L_2$ loss",
        "To average three frames together into a smooth blurred wake that minimizes RMSE",
        "To align moving swirls in the co-moving fluid frame so genuinely advecting eddies look consistent while frame-to-frame GAN hallucinations fail immediately",
        "To compress three volumetric grids into one scalar kinetic energy readout"
      ],
      correctIndex: 2,
      hint: "Ask how a real eddy moving rightward at speed $v$ looks across three snapshots before versus after velocity warping.",
      explanation:
        "A real eddy shifts position between frames at velocity $\\mathbf{v}$. Warping frames $t - 1$ and $t + 1$ back to time $t$ aligns genuine advecting turbulence cleanly, letting the temporal discriminator catch and suppress random per-frame flicker."
    },
    {
      id: "lab111-q4",
      title: "How ACDM Differs From Deterministic Koopman Rollouts",
      question: "Both a Koopman linear latent ROM and an Autoregressive Conditional Diffusion Model (`ACDM`) can reach `100%` stable runs over long horizons. What key physical advantage does `ACDM` hold over the Koopman ROM?",
      options: [
        "`ACDM` runs in zero neural evaluations per time step by reusing a frozen linear matrix",
        "`ACDM` eliminates chaotic sensitivity so every random sample matches one exact deterministic path at step `100,000`",
        "`ACDM` requires no conditioning on previous flow frames or Mach number",
        "`ACDM` iteratively denoises each step back onto the physical manifold, preserving sharp high-$k$ turbulence spectra and realistic ensemble uncertainty instead of damping fine eddies"
      ],
      correctIndex: 3,
      hint: "Compare the high-wavenumber tail of $E(k)$ and the green uncertainty band between Koopman ROM and ACDM.",
      explanation:
        "Linear Koopman rollouts often buy stability by spectrally damping fine high-$k$ vortices. `ACDM` projects noisy states back onto the realistic data manifold at every step, preserving the full turbulent energy cascade while capturing honest chaotic spread."
    },
    {
      id: "lab111-q5",
      title: "Selecting Evaluation Metrics for Turbulent Flows",
      question: "You are benchmarking neural turbulence surrogates where chaotic shedding causes small phase shifts of `2` to `4` pixels. Which pair of metrics best guards against both MSE blur and phase-shift false penalties?",
      options: [
        "Raw pixelwise $L_1$ error paired with the maximum vorticity at a single corner grid cell",
        "Multiscale learned similarity (`LSiM`) paired with wavenumber Power Spectral Density (`PSD`) error",
        "Training mini-batch size paired with single-step teacher-forced RMSE",
        "Wall-clock inference latency paired with mean pressure over the entire domain"
      ],
      correctIndex: 1,
      hint: "Combine a shift-tolerant multiscale feature metric with a frequency-space energy spectrum check.",
      explanation:
        "Multiscale `LSiM` pools features across scales so tiny phase shifts do not trigger double penalties, while `PSD` verifies that kinetic energy across every wavenumber $k$ matches real turbulence rather than collapsing into a blur."
    }
  ],
  diveDeeper: [
    {
      id: "dd-111-intro-1",
      slideId: "intro-1-rollout-blowup",
      title: "Lyapunov Amplification and Closed-Loop Distribution Shift",
      category: "theory",
      formula:
        "\\|\\delta u_t\\|_2 \\approx \\left\\|\\prod_{\\tau=0}^{t-1} J_\\theta(\\hat{u}_\\tau)\\right\\| \\|\\delta u_0\\|_2 \\sim \\rho_{\\text{eff}}^t \\|\\delta u_0\\|_2",
      markdown:
        "Under teacher forcing ($M = 1$), training minimizes $\\|f_\\theta(u_t) - u_{t+1}\\|$ strictly on clean ground-truth trajectories. During autoregressive deployment, each step evaluates $f_\\theta(\\hat{u}_t)$ off the training manifold; if the effective Jacobian spectral radius satisfies $\\rho_{\\text{eff}} > 1$ along high-wavenumber modes, perturbations compound geometrically and trigger finite-time blowup [@list2025unrolled; @thuerey2021pbdl].",
      citations: ["list2025unrolled", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-intro-2",
      slideId: "intro-2-unroll-koopman",
      title: "Unrolled Differentiability, Training Noise, and Flat Minima",
      category: "architecture",
      formula:
        "\\mathcal{L}_{\\text{ut}}(\\theta) = \\frac{1}{M}\\sum_{m=1}^{M} \\left\\|f_\\theta^{(m)}(u_t) - u_{t+m}\\right\\|_2^2",
      markdown:
        "List et al. [@list2025unrolled] and the unconditional stability studies in Physics-based Deep Learning [@thuerey2021pbdl] compare multi-step unrolling (`U-Net-ut`), Gaussian input noise (`U-Net-tn`), and reduced-order latent dynamics (`Koopman ROM` [@wiewel2019lss]). Backpropagating through $M$ recurrent neural steps explicitly penalizes amplifying eigenmodes, while smaller mini-batches inject stochastic gradient noise that favors flatter stability basins.",
      citations: ["list2025unrolled", "thuerey2021pbdl", "wiewel2019lss"]
    },
    {
      id: "dd-111-intro-3",
      slideId: "intro-3-acdm",
      title: "Why ACDM Achieves Unconditional Stability Over 200k Steps",
      category: "architecture",
      formula:
        "u_{t+1}^{r-1} = \\frac{1}{\\sqrt{\\alpha_r}}\\left(u_{t+1}^r - \\frac{1 - \\alpha_r}{\\sqrt{1 - \\bar{\\alpha}_r}}\\epsilon_\\theta(u_{t+1}^r, r \\mid u_t, u_{t-1}, c)\\right) + \\sigma_r \\mathbf{z}",
      markdown:
        "Kohl et al. [@kohl2023acdm] benchmarked Autoregressive Conditional Diffusion Models (`ACDM`) on turbulent transonic wakes over extreme horizons up to `200,000` steps. Because reverse diffusion iteratively follows the learned score field $\\nabla \\log p(u_{t+1} \\mid c)$ from Gaussian noise back onto the physical data manifold at every single step, off-manifold drift is continuously contracted rather than compounded, preserving high-$k$ spectra and calibrated chaotic spread.",
      citations: ["kohl2023acdm", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-intro-4",
      slideId: "intro-4-tempogan",
      title: "Co-Moving Advected Temporal Discriminators in tempoGAN",
      category: "architecture",
      formula:
        "\\mathcal{L}_{D_t} = \\mathbb{E}\\left[\\log D_t\\bigl(\\tilde{u}_{t-1}, u_t, \\tilde{u}_{t+1}\\bigr)\\right], \\quad \\tilde{u}_{t\\pm 1} = \\mathcal{A}_{\\mp \\mathbf{v}\\Delta t}(u_{t\\pm 1})",
      markdown:
        "Xie et al. [@xie2018tempogan] showed that standard spatial GANs produce realistic isolated fluid slices that flicker violently in animation because the generator has no temporal anchor. `tempoGAN` pairs a spatial discriminator with a temporal discriminator operating on three consecutive frames warped along local velocity $\\mathbf{v}$ via semi-Lagrangian advection $\\mathcal{A}$, plus a physics-guided feature loss so synthesized fine eddies ride smoothly with the bulk flow.",
      citations: ["xie2018tempogan"]
    },
    {
      id: "dd-111-intro-5",
      slideId: "intro-5-rmse-paradox",
      title: "Algebraic Derivation of the Double-Penalty Effect in L₂ Error",
      category: "theory",
      formula:
        "\\|u_{\\text{shift}} - u\\|_2^2 = 2\\|u\\|_2^2 - 2\\langle u_{\\text{shift}}, u\\rangle \\;\\xrightarrow{\\text{disjoint}}\\; 2\\|u\\|_2^2 > \\|0 - u\\|_2^2 = \\|u\\|_2^2",
      markdown:
        "Consider a localized vortex $u$ whose displaced prediction $u_{\\text{shift}}$ has nearly zero spatial overlap with the truth ($\\langle u_{\\text{shift}}, u\\rangle \\approx 0$). Expanding the squared $L_2$ distance yields $2\\|u\\|_2^2$, whereas predicting an empty blurred zero field yields only $\\|u\\|_2^2$ (a factor of $\\sqrt{2}$ lower in `RMSE`). Consequently, pixelwise MSE optimization structurally incentivizes over-smoothing whenever phase timing is uncertain [@kohl2020lsim; @thuerey2021pbdl].",
      citations: ["kohl2020lsim", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-intro-6",
      slideId: "intro-6-lsim-psd",
      title: "Siamese Feature Calibration in LSiM and Volumetric VolSiM",
      category: "theory",
      formula:
        "\\text{LSiM}(u, v) = \\sum_{\\ell=1}^{L} \\frac{w_\\ell}{H_\\ell W_\\ell} \\sum_{h,w} \\left\\|\\hat{\\phi}_\\ell(u)_{h,w} - \\hat{\\phi}_\\ell(v)_{h,w}\\right\\|_2",
      markdown:
        "Kohl et al. [@kohl2020lsim] trained a Siamese convolutional backbone (`LSiM`, later extended to 3D `VolSiM`) on PDE ensembles with known parameter variations (viscosity, Reynolds number, advection speed) using a correlation loss so feature distances track true physical parameter distance. Strided pooling absorbs small phase translations while high-level feature channels and complementary wavenumber `PSD` checks penalize spectral blur decisively.",
      citations: ["kohl2020lsim"]
    },
    {
      id: "dd-111-step-1",
      slideId: "step-1-unroll-stability",
      title: "Gradient Truncation vs. Full Unrolled Backpropagation",
      category: "systems",
      formula:
        "\\nabla_\\theta \\mathcal{L}_{\\text{ut}} = \\sum_{m=1}^{M} \\frac{\\partial \\mathcal{L}_m}{\\partial \\hat{u}_m} \\sum_{j=1}^{m} \\left(\\prod_{k=j+1}^{m} \\frac{\\partial f_\\theta}{\\partial \\hat{u}_{k-1}}\\right) \\frac{\\partial f_\\theta}{\\partial \\theta}",
      markdown:
        "Unrolling $M$ steps raises GPU activation memory linearly with $M$ unless gradient checkpointing is used. List et al. [@list2025unrolled] show that retaining differentiability across the unrolled chain outperforms detached push-forward tricks on strongly transient flows, although very large $M$ can trigger exploding gradients through chaotic Jacobians. Practical schedules ramp $M$ gradually (`1 -> 4 -> 8 -> 16`) alongside modest batch sizes.",
      citations: ["list2025unrolled", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-bridge-2",
      slideId: "bridge-111-koopman-to-acdm",
      title: "Spectral Radius Constraints in Latent-Space Koopman Rollouts",
      category: "systems",
      formula:
        "z_{t+1} = K z_t, \\qquad \\max_i |\\lambda_i(K)| \\le 1 \\implies \\text{bounded } \\|z_t\\|_2",
      markdown:
        "Latent-space physics models [@wiewel2019lss] compress high-dimensional fluid grids via convolutional autoencoders and evolve compact latent states $z_t$ with linear Koopman or recurrent operators. Enforcing eigenvalues $|\\lambda_i(K)| \\le 1$ guarantees bounded energy unconditionally, yet eigenvalues strictly inside the unit circle attenuate high-frequency fine eddies over long rollouts, visibly dropping the high-$k$ tail of $E(k)$.",
      citations: ["wiewel2019lss", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-step-2",
      slideId: "step-2-acdm-spectra",
      title: "Compute Tradeoff: Multi-Step Denoising Cost vs. Rollout Reliability",
      category: "systems",
      formula:
        "\\text{Cost}_{\\text{ACDM}} = R \\cdot \\text{Cost}_{\\text{U-Net}}, \\qquad \\text{Stable Horizon} \\to \\infty",
      markdown:
        "The main systems cost of `ACDM` [@kohl2023acdm] is performing $R$ denoising evaluations (`20` to `50` in classic DDPM, or `4` to `10` with DDIM or flow-matching samplers) per physical time step. In exchange, `ACDM` eliminates catastrophic rollout divergence, generalizes across unseen transonic Mach numbers, and yields calibrated ensembles for turbulent uncertainty quantification without retraining deterministic surrogates.",
      citations: ["kohl2023acdm"]
    },
    {
      id: "dd-111-bridge-3",
      slideId: "bridge-111-gan",
      title: "Why Static Per-Frame Losses Fail on Turbulent Video Synthesis",
      category: "theory",
      formula:
        "\\frac{\\partial \\omega}{\\partial t} + \\mathbf{v} \\cdot \\nabla \\omega = \\nu \\nabla^2 \\omega \\implies \\omega(\\mathbf{x} + \\mathbf{v}\\Delta t, t + \\Delta t) \\approx \\omega(\\mathbf{x}, t)",
      markdown:
        "In high-Reynolds-number wakes, vorticity $\\omega$ is transported primarily along fluid streamlines over a single time step ($\\Delta t$). Any frame-by-frame super-resolution network trained only on marginal spatial snapshots treats consecutive frames as independent conditional samples from the high-resolution distribution, breaking the material conservation of vorticity along characteristics [@xie2018tempogan].",
      citations: ["xie2018tempogan", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-step-3",
      slideId: "step-3-tempogan",
      title: "Balancing Spatial Sharpness Against Advected Temporal Weight",
      category: "systems",
      formula:
        "\\mathcal{L}_G = \\lambda_s \\mathcal{L}_{\\text{spatial}} + \\lambda_t \\mathcal{L}_{\\text{temporal}}(\\mathcal{A}_{\\pm \\mathbf{v}\\Delta t}) + \\lambda_f \\mathcal{L}_{\\text{feat}}",
      markdown:
        "In `tempoGAN` [@xie2018tempogan], tuning the balance between spatial adversarial weight $\\lambda_s$ and advected temporal weight $\\lambda_t$ controls the sharpness-versus-coherence Pareto frontier. Setting $\\lambda_t = 0$ reverts to flickering `Spatial GAN` frames; making $\\lambda_t$ excessively dominant suppresses new vortex generation and nudges results back toward blurry advection. Adding discriminator feature matching stabilizes adversarial training across 3D volumetric plumes.",
      citations: ["xie2018tempogan"]
    },
    {
      id: "dd-111-bridge-4",
      slideId: "bridge-111-metrics",
      title: "Pointwise Error vs. Distributional and Perceptual Evaluation Suites",
      category: "theory",
      formula:
        "E(k) = \\frac{1}{2}\\oint_{|\\mathbf{k}|=k} |\\hat{\\mathbf{u}}(\\mathbf{k})|^2\\, dS_k",
      markdown:
        "Evaluating neural PDE surrogates with a single scalar metric hides major physical defects. A rigorous turbulence benchmark combines three orthogonal checks: short-horizon pointwise accuracy (valid before Lyapunov decorrelation), radial wavenumber energy spectrum $E(k)$ (measuring small-scale energy conservation), and shift-tolerant multiscale similarity `LSiM` [@kohl2020lsim] (detecting structural realism across chaotic phase offsets).",
      citations: ["kohl2020lsim", "kohl2023acdm"]
    },
    {
      id: "dd-111-step-4",
      slideId: "step-4-lsim-paradox",
      title: "Phase Decorrelation Threshold and Spectral Conservation Checks",
      category: "theory",
      formula:
        "\\text{PSD Err} = \\left\\|\\log_{10} E_{\\text{pred}}(k) - \\log_{10} E_{\\text{ref}}(k)\\right\\|_2",
      markdown:
        "Because a pure spatial translation $u(x - \\Delta)$ only multiplies Fourier coefficients by a unit-modulus phase factor $e^{-i k \\Delta}$, its power spectrum $|\\hat{u}(k)|^2$ is strictly shift-invariant (`PSD Err = 0`), whereas blurring attenuates high-$k$ amplitudes by orders of magnitude. Pairing log-scale `PSD` error with multiscale `LSiM` [@kohl2020lsim] guarantees that realistic phase-shifted wakes always outscore washed-out mean-averaged blurs.",
      citations: ["kohl2020lsim", "thuerey2021pbdl"]
    }
  ],
  initSim(params): Lab111Sim {
    const sim: Lab111Sim = {
      phaseShift: clamp(Number(params.phaseShift ?? 3), 0, 6),
      rollout: evaluateAutoregRollout({ mode: "teacher_forced", unrollM: 1, batchSize: 32 }),
      tempo: evaluateTempoGanFrames("spatial_gan"),
      metrics: evaluateWakeMetrics(3),
      lastKey: ""
    };
    ensureSim111(sim, params);
    return sim;
  },
  getHud(sim, params): HudMetric[] {
    ensureSim111(sim, params);
    return [
      { label: "Stable Runs", value: `${sim.rollout.stableRunPct}%`, tone: sim.rollout.stableRunPct >= 80 ? "green" : "red" },
      { label: "Adv. Flicker", value: sim.tempo.advectedDiscrepancy.toFixed(3), tone: sim.tempo.advectedDiscrepancy < 0.14 ? "green" : "orange" },
      { label: "RMSE Sh/Bl", value: `${sim.metrics.shiftedRmse.toFixed(2)}/${sim.metrics.blurRmse.toFixed(2)}`, tone: sim.metrics.blurRmse < sim.metrics.shiftedRmse ? "red" : "ink" },
      { label: "LSiM Sh/Bl", value: `${sim.metrics.shiftedLsim.toFixed(2)}/${sim.metrics.blurLsim.toFixed(2)}`, tone: sim.metrics.shiftedLsim < sim.metrics.blurLsim ? "green" : "ink" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = state.canvasStage ? String(state.canvasStage) : (state.mode === "sandbox" ? "rollout" : "metrics");
    if (stage === "metrics") {
      const pad = safe.w < 460 ? 6 : 14;
      const innerX = safe.x + pad + (safe.w < 460 ? 10 : 12);
      const innerW = Math.max(60, safe.w - pad * 2 - (safe.w < 460 ? 20 : 24));
      const innerY = safe.y + pad + (safe.w < 460 ? 30 : 34);
      const innerH = Math.max(60, safe.h - pad * 2 - (safe.w < 460 ? 40 : 46));
      const twoPlusOne = safe.w < 360 || innerW < 310;
      const hy = twoPlusOne
        ? innerY + innerH - 64
        : Math.min(innerY + innerH - 58, innerY + 18 + Math.max(54, Math.min((innerW - 28 - 16) / 3, innerH - 114)) + 18);
      const x = innerX + innerW * (0.2 + 0.6 * (state.sim.phaseShift / 6));
      return [{ id: "shift-handle", x, y: hy, radius: 11, label: `Shift ${state.sim.phaseShift.toFixed(1)}` }];
    }
    return [];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab111Sim) {
    if (handleId === "shift-handle") {
      const pad = ctx.safe.w < 460 ? 8 : 14;
      const innerX = ctx.safe.x + pad + (ctx.safe.w < 460 ? 10 : 12);
      const innerW = Math.max(60, ctx.safe.w - pad * 2 - (ctx.safe.w < 460 ? 20 : 24));
      const frac = clamp((ctx.x - innerX) / innerW, 0.2, 0.8);
      sim.phaseShift = clamp(Math.round(((frac - 0.2) / 0.6) * 12) / 2, 0, 6);
      sim.lastKey = "";
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab111Sim>) {
    ensureSim111(state.sim, state.params);
    const stage = String(state.canvasStage ?? "rollout");
    if (stage === "rollout") {
      const p = computeResponsiveTwoPanels(safe, true, true, { pad: safe.w < 460 ? 8 : 14, gap: 10, leftFrac: 0.52 });
      drawRolloutStage(ctx, toSafeRect(p.left, safe), toSafeRect(p.right, safe), state.sim.rollout, String(state.params.rolloutMode ?? "teacher_forced"));
    } else if (stage === "tempogan") {
      const pad = safe.w < 460 ? 8 : 14;
      const inner = drawPanelFrame(
        ctx,
        safe.x + pad,
        safe.y + pad,
        safe.w - pad * 2,
        safe.h - pad * 2,
        "Velocity-Advected Frame Triplet",
        formatGanMode(String(state.params.ganMode ?? "spatial_gan")),
        PALETTE.blue
      );
      const labels = ["Frame t − 1", "Frame t", "Frame t + 1"];
      const twoPlusOne = safe.w < 360 || inner.w < 310;
      if (twoPlusOne) {
        const gap = 8;
        const side = Math.max(46, Math.min((inner.w - gap - 16) / 2, (inner.h - 68) / 2));
        const row1X0 = inner.x + (inner.w - (side * 2 + gap)) * 0.5;
        const y0 = inner.y + 18;
        drawFieldGrid(ctx, state.sim.tempo.frames[0], row1X0, y0, side, side, labels[0], inner);
        drawFieldGrid(ctx, state.sim.tempo.frames[1], row1X0 + side + gap, y0, side, side, labels[1], inner);
        const y1 = y0 + side + 20;
        drawFieldGrid(ctx, state.sim.tempo.frames[2], inner.cx - side * 0.5, y1, side, side, labels[2], inner);
        drawBadge(
          ctx,
          `Adv Err=${state.sim.tempo.advectedDiscrepancy.toFixed(3)} · Sharp=${state.sim.tempo.sharpnessRatio.toFixed(2)}`,
          inner.cx,
          Math.min(inner.y + inner.h - 11, y1 + side + 14),
          state.sim.tempo.advectedDiscrepancy < 0.14 ? PALETTE.green : PALETTE.orange,
          { bounds: inner }
        );
      } else {
        const gap = inner.w < 420 ? 8 : 14;
        const side = Math.max(54, Math.min((inner.w - gap * 2 - 16) / 3, inner.h - 64));
        const totalW = side * 3 + gap * 2;
        const x0 = inner.x + (inner.w - totalW) * 0.5;
        const y0 = inner.y + 22;
        state.sim.tempo.frames.forEach((f, idx) => {
          drawFieldGrid(ctx, f, x0 + idx * (side + gap), y0, side, side, labels[idx], inner);
        });
        drawBadge(
          ctx,
          `Advected Discrepancy = ${state.sim.tempo.advectedDiscrepancy.toFixed(3)} · Sharpness = ${state.sim.tempo.sharpnessRatio.toFixed(2)}`,
          inner.cx,
          Math.min(inner.y + inner.h - 12, y0 + side + 22),
          state.sim.tempo.advectedDiscrepancy < 0.14 ? PALETTE.green : PALETTE.orange,
          { bounds: inner }
        );
      }
    } else {
      const pad = safe.w < 460 ? 8 : 14;
      const inner = drawPanelFrame(
        ctx,
        safe.x + pad,
        safe.y + pad,
        safe.w - pad * 2,
        safe.h - pad * 2,
        "Metric Paradox: Shifted Crisp Wake vs. Blurred Wake",
        `Shift = ${state.sim.phaseShift.toFixed(1)} px`,
        PALETTE.purple
      );
      const m = state.sim.metrics;
      const twoPlusOne = safe.w < 360 || inner.w < 310;
      if (twoPlusOne) {
        const gap = 8;
        const side = Math.max(44, Math.min((inner.w - gap - 16) / 2, (inner.h - 118) / 2));
        const row1X0 = inner.x + (inner.w - (side * 2 + gap)) * 0.5;
        const y0 = inner.y + 18;
        drawFieldGrid(ctx, m.refField, row1X0, y0, side, side, "Reference", inner);
        drawFieldGrid(ctx, m.shiftedField, row1X0 + side + gap, y0, side, side, `Shifted (${state.sim.phaseShift.toFixed(1)}px)`, inner);
        const y1 = y0 + side + 18;
        drawFieldGrid(ctx, m.blurField, inner.cx - side * 0.5, y1, side, side, "MSE Blur", inner);
        const yBar = Math.min(inner.y + inner.h - 32, Math.max(y1 + side + 40, inner.y + inner.h - 32));
        drawPillLabel(ctx, `RMSE Sh:${m.shiftedRmse.toFixed(3)} | Bl:${m.blurRmse.toFixed(3)} ${m.blurRmse < m.shiftedRmse ? "(BLUR!)" : ""}`, inner.cx, yBar, {
          color: m.blurRmse < m.shiftedRmse ? PALETTE.red : PALETTE.ink,
          font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
          bounds: inner
        });
        drawPillLabel(ctx, `LSiM Sh:${m.shiftedLsim.toFixed(3)} | Bl:${m.blurLsim.toFixed(3)} · PSD:${m.shiftedPsdErr.toFixed(2)}/${m.blurPsdErr.toFixed(2)}`, inner.cx, yBar + 20, {
          color: m.shiftedLsim < m.blurLsim ? PALETTE.green : PALETTE.ink,
          font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace",
          bounds: inner
        });
      } else {
        const gap = inner.w < 420 ? 8 : 14;
        const side = Math.max(54, Math.min((inner.w - gap * 2 - 16) / 3, inner.h - 94));
        const totalW = side * 3 + gap * 2;
        const x0 = inner.x + (inner.w - totalW) * 0.5;
        const y0 = inner.y + 18;
        drawFieldGrid(ctx, m.refField, x0, y0, side, side, "Reference", inner);
        drawFieldGrid(ctx, m.shiftedField, x0 + side + gap, y0, side, side, `Shifted (${state.sim.phaseShift.toFixed(1)} px)`, inner);
        drawFieldGrid(ctx, m.blurField, x0 + (side + gap) * 2, y0, side, side, "MSE Blur", inner);
        const yBar = Math.min(inner.y + inner.h - 36, y0 + side + 20);
        drawPillLabel(ctx, `RMSE -> Shifted: ${m.shiftedRmse.toFixed(3)} | Blur: ${m.blurRmse.toFixed(3)} ${m.blurRmse < m.shiftedRmse ? "(BLUR WINS!)" : ""}`, inner.cx, yBar, {
          color: m.blurRmse < m.shiftedRmse ? PALETTE.red : PALETTE.ink,
          bounds: inner
        });
        drawPillLabel(ctx, `LSiM -> Shifted: ${m.shiftedLsim.toFixed(3)} | Blur: ${m.blurLsim.toFixed(3)}  ·  PSD -> ${m.shiftedPsdErr.toFixed(2)} vs ${m.blurPsdErr.toFixed(2)}`, inner.cx, yBar + 22, {
          color: m.shiftedLsim < m.blurLsim ? PALETTE.green : PALETTE.ink,
          bounds: inner
        });
      }
      for (const h of this.getHandles?.(safe, state) ?? []) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue,
          bounds: inner
        });
      }
    }
  },
  Inspector: Lab111Inspector
};
