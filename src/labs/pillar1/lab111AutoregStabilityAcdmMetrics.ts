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
      body: "Whispering a sentence down a row of 100 people garbles it because every tiny error feeds straight into the next speaker; weather and aircraft-wake simulators face the exact same risk over hundreds of steps. **Teacher forcing (`M = 1`)** trains strictly on clean ground-truth input `u_t` for 1 step without feeding its own prediction `û_{t+1}` back in. On screen, **Normalized Energy** (total energy ÷ initial reference energy, `1.0×` = steady) explodes red while the right-hand **`E(k)` spectrum** spikes on fine high-`k` eddies (a feedback distribution-shift artifact).",
      callout: "Low 1-step validation loss never guarantees long-horizon stability (high Stable Runs %) during free rollout.",
      presetPatch: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-unroll-koopman",
      kicker: "Deterministic Fixes",
      title: "Training Noise, Multi-Step Unrolling & Koopman ROM",
      body: "Thuerey et al. (2021)'s unconditional-stability study tests three deterministic cures on multi-scale encoder-decoder **U-Nets**: injecting **training noise (`tn`)**, training across **unroll horizon `M` (`ut`)** with smaller **mini-batches** (noisy gradients favor flatter basins less sensitive to tiny input nudges), and **Koopman ROM** (a reduced-order model projecting flow onto a compressed linear latent matrix that stays stable by mildly damping fine high-`k` swirls).",
      callout: "Longer unroll horizon M beats shrinking mini-batch size on training speed per unit stability gained.",
      presetPatch: { rolloutMode: "unrolled_ut", unrollM: 8, batchSize: 8 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-acdm",
      kicker: "Generative Rollouts",
      title: "ACDM Denoises Every Step Back Onto the Physics Manifold",
      body: "**Autoregressive Conditional Diffusion (`ACDM`)** runs `R` iterative denoising steps conditioned on prior wake frames and flow parameters `c` (such as Mach number), pulling drifting predictions straight back onto the **data manifold** of physically valid wakes. Notice the green **ensemble uncertainty band** around `1.0×` energy and how tightly the purple `E(k)` curve locks onto the dashed truth spectrum across high wavenumbers `k`.",
      callout: "Probabilistic denoising preserves sharp high-k turbulence while expressing honest chaotic spread.",
      presetPatch: { rolloutMode: "acdm_diffusion", unrollM: 8, batchSize: 8 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-tempogan",
      kicker: "Temporal Coherence",
      title: "Why Frame-by-Frame GANs Flicker Between Steps",
      body: "Upscaling coarse wakes to crisp detail (**super-resolution**) one frame at a time with a **Generative Adversarial Network (`Spatial GAN`)** invents sharp curls independently each frame, so details strobe wildly from `t−1` to `t+1`. **`tempoGAN`** adds a temporal discriminator that warps neighboring frames along fluid velocity (`A_{±vΔt}`), keeping **Advected Discrepancy** low and **Sharpness** high as eddies glide smoothly.",
      callout: "Compare frame triplets: MSE blurs detail, Spatial GAN flickers, and tempoGAN advects swirls smoothly.",
      presetPatch: { ganMode: "spatial_gan" },
      canvasStage: "tempogan",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-rmse-paradox",
      kicker: "Double-Penalty Paradox",
      title: "Why Gridwise RMSE Scores a Dead Blur Above a Real Wake",
      body: "Shift a crisp vortex street sideways by just `3` pixels (middle tile vs left **Reference**). Any fluid physicist calls that shifted snapshot nearly exact! Yet **Root Mean Squared Error (`RMSE`)** subtracts matching coordinates rigidly, paying a **double penalty** (once where the true peak vanished, once where the shifted peak landed) so the dead blurry wake (`MSE Blur`) *wins* on `RMSE`!",
      callout: "Training or grading turbulent wakes with pixelwise RMSE rewards models that erase small eddies.",
      presetPatch: { phaseShift: 3.0 },
      canvasStage: "metrics",
      hudIndices: [2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-lsim-psd",
      kicker: "Physics-Aware Metrics",
      title: "Multiscale LSiM & Power Spectral Density (PSD)",
      body: "To fix the double-penalty blind spot, **`LSiM`** (*Learned Simulation Metric*) compares multiscale Siamese CNN feature maps `φ_ℓ(u)` that tolerate small spatial shifts, while **Power Spectral Density (`PSD`)** checks wavenumber energy `E(k)` so missing eddies fail immediately. In the HUD, **`Sh/Bl`** compares `Shifted / Blurred` error (lower shifted error than blur means the metric gets the physics right!).",
      callout: "Even at a 4.5 px shift, LSiM and PSD correctly score the crisp shifted wake far better than MSE Blur.",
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
      body: "A simulator with tiny 1-step error can still wreck a 100-step forecast once every prediction feeds back as the next input. **Teacher-forced (`M = 1`)** training only ever sees clean ground truth, so small **high-`k` eddy errors** (right spectrum chart) compound every step and blow **Normalized Energy** past **`5×`** (red curve). Switch **Rollout Strategy** to **Unrolled (`ut`)**, push **Unroll Horizon `M >= 8`** (exposing multi-step drift during training), and shrink **Mini-Batch Size `<= 16`** (favoring flatter basins) to settle energy near **`1.0×`**.",
      tryPrompt: "Select Unrolled (ut) with M >= 8 and Batch Size <= 16 until Stable Runs >= 85%.",
      presetPatch: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode", "unrollM", "batchSize"],
      goal: {
        prompt: "Stabilize Unrolled (ut) with M >= 8 and Batch <= 16 (Stable >= 85%)",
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
        "Training across M unrolled steps forces the network to penalize compounding errors inside its own loop, while smaller batches inject mild optimization noise that favors flatter, wider stability basins (less sensitive to tiny input nudges).",
      takeaway: "Multi-step unrolled training and smaller mini-batches dramatically extend deterministic autoregressive stability.",
      formalization: {
        label: "Spectral Stability Over Horizon T",
        formula: "E(t) = \\sum_{k} |\\hat{u}_k(t)|^2 \\;\\sim\\; \\rho_{\\text{eff}}^{2t}",
        note: "Here ρ_eff is the effective per-step error multiplier (even ρ_eff = 1.02 grows 1.02²⁰⁰ ≈ 52× over 200 steps!); Koopman latent linear ROMs stay stable too, yet often damp fine high-k eddies.",
        citations: ["list2025unrolled", "wiewel2019lss"]
      }
    },
    {
      id: "step-2-acdm-spectra",
      title: "Switch to ACDM to Preserve High-k Wake Spectra",
      bridgePages: [
        {
          id: "bridge-111-koopman-to-acdm",
          kicker: "Concept Bridge",
          title: "Koopman ROM Damping vs. Manifold-Preserving Diffusion",
          body: "Step 1 stabilized energy with multi-step unrolling (`U-Net-ut`). Look right now at **Koopman ROM** (a reduced-order model advancing flow via a linear matrix in compressed latent space): `Stable Runs` stays at `100%`, yet notice how the purple **`E(k)` curve drops below the dashed black truth** at high wavenumbers `k` because linear damping blurs small eddies. Next we switch to **`ACDM`** to keep BOTH stability and sharp high-`k` swirls.",
          callout: "Notice the missing high-k energy under Koopman ROM on the right spectrum chart before switching to ACDM.",
          presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
          canvasStage: "rollout",
          hudIndices: [0]
        }
      ],
      body: "Stability alone can hide blurry physics: **Koopman ROM** (a linear latent reduced-order model) keeps `Stable Runs` at `100%` partly by **spectrally damping** fine high-`k` eddies, dropping the purple `E(k)` curve below the dashed black truth spectrum. Switch **Rollout Strategy** to **ACDM** (**Autoregressive Conditional Diffusion Model**), which iteratively denoises every step conditioned on prior wake frames and flow parameters. Watch the green uncertainty band stay near `1.0×` energy while `ACDM` restores the full high-`k` turbulence spectrum.",
      tryPrompt: "Switch Rollout Strategy to ACDM to inspect 100% stable rollout and ensemble spread.",
      presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode"],
      goal: {
        prompt: "Enable ACDM rollout mode",
        check: (_sim, p) => String(p.rolloutMode) === "acdm_diffusion",
        progressText: (_sim, p) => `Mode: ${humanizeCanvasLabel(String(p.rolloutMode))}`
      },
      whyExplanation:
        "Because diffusion maps noisy states directly back toward the training distribution manifold at every step, errors cannot snowball unchecked even across very long chaotic horizons.",
      takeaway: "ACDM achieves unconditional long-horizon stability while preserving sharp turbulent spectra and sample spread.",
      formalization: {
        label: "Autoregressive Conditional Denoising",
        formula: "p_\\theta(u_{t+1} \\mid u_t, u_{t-1}, \\text{Ma}) = \\int p_\\theta(u_{t+1}^0 \\mid u_{t+1}^{1:R}, c)\\, du^{1:R}",
        note: "Denoises over R iterative steps conditioned on context c (prior flow frames and unseen transonic Mach number Ma) in Kohl et al.",
        citations: ["kohl2023acdm"]
      }
    },
    {
      id: "step-3-tempogan",
      title: "Cut Sub-Grid Flicker With tempoGAN Advected Triplets",
      bridgePages: [
        {
          id: "bridge-111-gan",
          kicker: "Concept Bridge",
          title: "From Rollout Energy to Frame-to-Frame Texture",
          body: "Steps 1 and 2 tracked global wake energy. Now look at **three consecutive vorticity frames** (`t−1`, `t`, `t+1`) during super-resolution. **MSE Blur** smears fine swirls away; **Spatial GAN** draws sharp swirls that flash differently every frame (**Advected Discrepancy** measures flicker after warping frames along fluid velocity `A_{±vΔt}`, while **Sharpness** tracks crisp detail); **`tempoGAN`** rewards eddies that drift smoothly with the flow.",
          callout: "Lower Advected Discrepancy with high Sharpness means eddies persist physically from frame to frame.",
          presetPatch: { ganMode: "spatial_gan" },
          canvasStage: "tempogan",
          hudIndices: [1]
        }
      ],
      body: "When upscaling coarse wakes into sharp video, independent **Spatial GAN** synthesis invents crisp swirls fresh on every frame (`t−1`, `t`, `t+1`), making eddies strobe unphysically between timesteps. **Advected Discrepancy** measures that frame-to-frame flicker after warping neighbors along fluid velocity (`A_{±vΔt}`). Switch **Super-Res Model** to **`tempoGAN`**, whose temporal discriminator checks velocity-aligned triplets so synthesized eddies glide persistently with the flow, enforcing temporal coherence while keeping **Sharpness** high.",
      tryPrompt: "Switch Super-Res Model to tempoGAN to cut advected flicker below Spatial GAN.",
      presetPatch: { ganMode: "spatial_gan" },
      canvasStage: "tempogan",
      hudIndices: [1],
      visibleControls: ["ganMode"],
      goal: {
        prompt: "Select tempoGAN to cut advected discrepancy < 0.14",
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
        "Warping neighboring frames along local fluid velocity lets the temporal discriminator compare each eddy with its own advected past and future, forcing physically persistent turbulent detail.",
      takeaway: "Velocity-advected temporal discriminators (tempoGAN) keep synthesized sub-grid turbulence coherent across time.",
      formalization: {
        label: "Lagrangian-Advected Triplet",
        formula: "D_t\\!\\left(\\mathcal{A}_{+\\mathbf{v}\\Delta t}(u_{t-1}),\\; u_t,\\; \\mathcal{A}_{-\\mathbf{v}\\Delta t}(u_{t+1})\\right)",
        note: "Compares eddies in the co-moving fluid frame rather than fixed pixel coordinates.",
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
          body: "Steps 1 to 3 focused on stability and temporal coherence; now check which grading metric decides whether a wake prediction counts as accurate. Three tiles sit side by side: **Reference**, **Crisp Shifted Wake**, and **Blurred Dead Wake**. Drag the shift handle sideways and compare **RMSE** (pixelwise error) against **LSiM** (multiscale CNN feature maps `φ_ℓ(u)`) and **PSD** (wavenumber energy error). In the HUD, **`Sh/Bl`** lists `Shifted / Blurred` error side by side so you can spot immediately when a metric reverses the physical ranking.",
          callout: "Notice how a tiny phase mismatch reverses the ranking under naive pixelwise RMSE!",
          presetPatch: { phaseShift: 0.5 },
          canvasStage: "metrics",
          hudIndices: [2, 3]
        }
      ],
      body: "Drag **Vortex Phase Shift** to **`>= 2.5 px`**. Look at the metric bars beneath the tiles (and HUD `Sh/Bl`): **RMSE** gives a *lower* (better!) score to the washed-out **Blur** than to the crisp **Shifted** vortex street! Meanwhile, **LSiM** (multiscale feature maps `φ_ℓ`) and **PSD** (frequency energy error) correctly rank the crisp shifted wake far better.",
      tryPrompt: "Push Vortex Phase Shift >= 2.5 px to verify blur beats shifted on RMSE while losing on LSiM & PSD.",
      presetPatch: { phaseShift: 0.5 },
      canvasStage: "metrics",
      hudIndices: [2, 3],
      visibleControls: ["phaseShift"],
      goal: {
        prompt: "Shift >= 2.5 px so blurRmse < shiftedRmse while shiftedLsim < blurLsim",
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
        "Pointwise L2/RMSE penalizes a misaligned vortex twice (missing where it was, extra where it landed), so predicting low-amplitude mush becomes safer mathematically. Spectral PSD and multiscale LSiM tolerate minor shifts while rejecting missing energy.",
      takeaway: "Use spectral PSD and learned multiscale metrics (LSiM), never raw RMSE alone, to evaluate chaotic or turbulent flows.",
      formalization: {
        label: "Multiscale Similarity vs. Pixelwise L₂",
        formula: "\\text{LSiM}(u, v) = \\sum_{\\ell} w_\\ell\\, \\|\\phi_\\ell(u) - \\phi_\\ell(v)\\|_2",
        note: "Pooled multiscale CNN features match human and physical similarity rankings better than L₂.",
        citations: ["kohl2020lsim"]
      },
      microCheck: {
        question: "Why can a washed-out blurred wake score BETTER (lower) RMSE than a physically sharp wake shifted by 3 pixels?",
        options: [
          "Because RMSE divides by total kinetic energy at high wavenumbers.",
          "Because pixelwise RMSE double-penalizes misaligned peaks (missing peak + shifted peak), favoring a safe low-amplitude average.",
          "Because real blurred wakes conserve more vorticity than sharp ones.",
          "Because shifted wakes always contain NaN boundary values."
        ],
        correctIndex: 1,
        hint: "Compare the squared error at the old vortex center and the new vortex center versus a flat near-zero field.",
        explanation:
          "Shifting a sharp peak incurs two large squared errors (at both the true and shifted spots), whereas a damped near-zero field only pays once per eddy. Multiscale LSiM and spectral PSD fix this blind spot."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab111-q1",
      title: "Rollout Blowup Mechanism",
      question: "Why does a model trained only with 1-step teacher forcing often explode around step 50 during rollout?",
      options: [
        "Because every tiny prediction error feeds back into the next input, creating compounding distribution shift.",
        "Because teacher forcing sets viscosity negative at test time.",
        "Because Fourier spectra cannot be computed past 40 steps.",
        "Because batch sizes above 1 erase momentum conservation."
      ],
      correctIndex: 0,
      hint: "Ask what inputs the network receives during training versus free-running inference.",
      explanation:
        "During teacher forcing the network always sees clean ground-truth states. During autoregressive rollout its own tiny errors accumulate step after step until states leave the training manifold."
    },
    {
      id: "lab111-q2",
      title: "Batch Size vs. Unroll Length",
      question: "According to Thuerey et al. (2021)'s unconditional stability ablation, how do training rollout length M and mini-batch size compare?",
      options: [
        "Only giant batch sizes stabilize rollouts; unrolling M hurts.",
        "Both longer unroll horizon M and smaller mini-batches boost stability, with longer unrolls giving faster training times.",
        "Neither affects stability once Re > 100.",
        "Training noise makes rollouts blow up immediately."
      ],
      correctIndex: 1,
      hint: "Recall which lever stabilizes energy with the lowest wall-clock cost.",
      explanation:
        "Longer unroll windows expose compounding drift directly and converge to stable basins faster than shrinking batch sizes alone, though both levers improve stability percentage."
    },
    {
      id: "lab111-q3",
      title: "tempoGAN Temporal Coherence",
      question: "Why does tempoGAN warp frames t−1 and t+1 by local velocity before feeding them to its temporal discriminator?",
      options: [
        "To eliminate the spatial discriminator completely.",
        "To blur high-frequency turbulence down to the MSE mean.",
        "To compare swirling eddies in the moving fluid frame so genuine advection passes while random frame-to-frame flicker fails.",
        "To shrink memory usage by compressing 3 frames into 1 scalar."
      ],
      correctIndex: 2,
      hint: "Think about what happens to a coherent eddy moving right at speed v between t−1, t, and t+1.",
      explanation:
        "Aligned by velocity, a real advecting eddy looks consistent across all three frames. An independent spatial-GAN hallucination strobes wildly and gets caught by the temporal discriminator."
    },
    {
      id: "lab111-q4",
      title: "ACDM Strength",
      question: "What key advantage does Autoregressive Conditional Diffusion (ACDM) provide over deterministic rollouts on turbulent wakes?",
      options: [
        "It uses zero neural evaluations per time step.",
        "It samples diverse physically sharp trajectories along the data manifold, preserving high-k spectra and stability.",
        "It guarantees exact single-point agreement at step 100,000 for chaotic flows.",
        "It requires no conditioning on prior frames."
      ],
      correctIndex: 1,
      hint: "Think about denoising back onto the physical manifold plus ensemble variance.",
      explanation:
        "Iterative denoising prevents runaway drift and captures stochastic uncertainty across chaotic wakes, matching high-frequency energy spectra reliably."
    },
    {
      id: "lab111-q5",
      title: "Choosing a Physics Metric",
      question: "Which metric duo best guards against both MSE blur and slight vortex phase shifts when evaluating turbulent PDE surrogates?",
      options: [
        "Raw L1 pixel error and maximum boundary value.",
        "Training-set batch size and wall-clock compile time.",
        "Corner-cell RMSE alone.",
        "Multiscale similarity (LSiM) and Power Spectral Density (PSD) error."
      ],
      correctIndex: 3,
      hint: "Pair a shift-tolerant perceptual feature metric with a frequency-space energy check.",
      explanation:
        "LSiM catches structural/perceptual similarity across spatial scales without double-penalizing tiny shifts, while PSD verifies kinetic energy across every wavenumber k."
    }
  ],
  diveDeeper: [
    {
      id: "dd-111-uncond",
      title: "Unconditionally Stable 200k-Step Rollouts",
      category: "architecture",
      markdown:
        "The `probmodels-uncond.md` experiments in [@thuerey2021pbdl] compare `U-Net-ut` (unrolled), `U-Net-tn` (training noise), `FNO`, and diffusion (`ACDM` [@kohl2023acdm]) over **200,000 rollout steps** on transonic flows. Diffusion-based prediction achieves unconditional stability natively; deterministic nets rely on long unrolls plus small mini-batches.",
      citations: ["thuerey2021pbdl", "kohl2023acdm", "list2025unrolled"]
    },
    {
      id: "dd-111-metrics",
      title: "LSiM, VolSiM & tempoGAN Lineage",
      category: "theory",
      markdown:
        "Kohl et al. [@kohl2020lsim] trained multiscale Siamese CNNs (`LSiM`) on PDE perturbations so similarity rankings match physical parameter distance even under spatial shift. Xie et al. [@xie2018tempogan] introduced velocity-advected temporal discriminators for coherent volumetric super-resolution.",
      citations: ["kohl2020lsim", "xie2018tempogan", "wiewel2019lss"]
    },
    {
      id: "dd-111-latent-rom",
      title: "Latent Space Subdivision & Koopman Rollouts",
      category: "systems",
      markdown:
        "Wiewel et al. [@wiewel2019lss] compress 3D Eulerian fluid grids into compact latent codes via convolutional autoencoders and advance time via recurrent or Koopman-style linear dynamics operators. Multi-step end-to-end training reduces compounding drift compared to frozen 1-step encodings.",
      citations: ["wiewel2019lss", "thuerey2021pbdl"]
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
