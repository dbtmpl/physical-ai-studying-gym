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

function drawFieldGrid(ctx: CanvasRenderingContext2D, grid: number[][], x: number, y: number, w: number, h: number, label: string) {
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
  drawPillLabel(ctx, label, x + w * 0.5, y - 9, { font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace" });
}

function drawRolloutStage(ctx: CanvasRenderingContext2D, left: SafeRect, right: SafeRect, r: AutoregRolloutResult, mode: string) {
  const inL = drawPanelFrame(ctx, left.x, left.y, left.w, left.h, "Normalized Energy Over 100 Rollout Steps", `Stable: ${r.stableRunPct}%`, r.stableRunPct > 80 ? PALETTE.green : PALETTE.red);
  const padL = 34;
  const padR = 12;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inL.w - padL - padR);
  const ph = Math.max(40, inL.h - padT - padB);
  const px0 = inL.x + padL;
  const py0 = inL.y + padT;
  const maxE = Math.min(8.5, Math.max(1.8, ...r.predEnergy) * 1.1);
  const toX = (t: number) => px0 + (t / r.tSteps) * pw;
  const toY = (e: number) => py0 + ph - (clamp(e, 0, maxE) / maxE) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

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
  drawPillLabel(ctx, "Ref Energy (dash) vs. Rollout (solid)", px0 + pw * 0.5, py0 - 9, {
    font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(`${maxE.toFixed(1)}×`, px0 - 5, py0 + 6);
  ctx.fillText("1.0×", px0 - 5, toY(1.0));
  ctx.fillText("0", px0 - 5, py0 + ph);
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("rollout step (0 → 100)", px0 + pw * 0.5, py0 + ph + 15);

  const inR = drawPanelFrame(ctx, right.x, right.y, right.w, right.h, "Final Wake Energy Spectrum E(k)", mode, PALETTE.purple);
  const rpw = Math.max(40, inR.w - 46);
  const rph = Math.max(40, inR.h - 44);
  const rx0 = inR.x + 34;
  const ry0 = inR.y + 18;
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
  drawPillLabel(ctx, "True Spectrum (dash) vs. Rollout (purple)", rx0 + rpw * 0.5, ry0 - 9, {
    font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("10⁰", rx0 - 5, pLog(1));
  ctx.fillText("10⁻²", rx0 - 5, pLog(0.01));
  ctx.fillText("10⁻³", rx0 - 5, pLog(0.001));
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("wavenumber k (high k → small eddies)", rx0 + rpw * 0.5, ry0 + rph + 15);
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
      body: "Whispering a sentence down a row of 100 people garbles it because every tiny error feeds straight into the next speaker. Autoregressive fluid simulators do the same thing! On the left chart, the **dashed black line** stays near `1.0` (true conserved wake energy), while red **Teacher-Forced (`M = 1`)** blows up exponentially across high-frequency eddies (right spectrum spike), a pure **feedback distribution-shift artifact**.",
      callout: "Low 1-step validation loss never guarantees long-horizon stability during autoregressive inference.",
      presetPatch: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-unroll-acdm",
      kicker: "Unconditional Stability",
      title: "Unrolled Training, Small Batches & ACDM Fix Drift",
      body: "The `pbdl-book` unconditional-stability study tests three cures for rollout blowup: adding **training noise (`U-Net-tn`)**, **multi-step unrolled training (`U-Net-ut`)** paired with smaller mini-batches, and **Autoregressive Conditional Diffusion (`ACDM`)**, which denoises every predicted step back onto the true physical manifold. Notice the green uncertainty band on `ACDM`: it keeps both energy and the right-hand spectrum locked flat!",
      callout: "Longer training unroll horizon M beats shrinking batch size on training speed per unit stability gained.",
      presetPatch: { rolloutMode: "acdm_diffusion", unrollM: 8, batchSize: 8 },
      canvasStage: "rollout",
      hudIndices: [0],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-tempogan",
      kicker: "Temporal Coherence",
      title: "Why Frame-by-Frame GANs Flicker Between Steps",
      body: "Super-resolving smoky eddies one frame at a time with a **spatial-only GAN** invents sharp texture in each frame independently, so tiny curls boil and strobe wildly from frame `t−1` to `t+1`. **`tempoGAN`** adds a **temporal discriminator** that warps neighboring frames along fluid velocity (`u_{t−1} → u_t ← u_{t+1}`), rewarding swirls that glide physically instead of flickering.",
      callout: "Compare frame triplets side-by-side: MSE blurs, Spatial GAN flickers, tempoGAN advects smoothly.",
      presetPatch: { ganMode: "spatial_gan" },
      canvasStage: "tempogan",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-rmse-paradox",
      kicker: "Physics Metrics",
      title: "Why Gridwise RMSE Scores a Dead Blur Above a Real Wake",
      body: "Shift a crisp vortex street sideways by just `3` cells (middle tile). A real fluid physicist says that shifted snapshot is almost perfect! Yet **pixelwise `RMSE`** subtracts matching coordinates rigidly, double-penalizing every shifted eddy so the dead blurry wake (right tile) *wins* on `RMSE`! **Multiscale feature similarity (`LSiM`)** and **Power Spectral Density (`PSD`)** reward sharp physics instead of safe blur.",
      callout: "Training or grading turbulent wakes with raw RMSE encourages models to erase small eddies.",
      presetPatch: { phaseShift: 3.0 },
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
      body: "On screen, red **Teacher-Forced (`M = 1`)** blows past `5×` wake energy because tiny high-`k` errors multiply every step. Switch **Rollout Strategy** to **Unrolled (`ut`)**, push **Unroll Horizon `M >= 8`**, and shrink **Mini-Batch Size `<= 16`** to watch the energy curve settle near `1.0`.",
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
        "Training across M unrolled steps forces the network to penalize compounding errors inside its own loop, while smaller batches inject mild optimization noise that favors flatter, wider stability basins.",
      takeaway: "Multi-step unrolled training and smaller mini-batches dramatically extend deterministic autoregressive stability.",
      formalization: {
        label: "Spectral Stability Over Horizon T",
        formula: "E(t) = \\sum_{k} |\\hat{u}_k(t)|^2 \\;\\sim\\; \\rho_{\\text{eff}}^{2t}",
        note: "Koopman latent linear ROMs (Wiewel et al.) stay stable too, yet often damp fine high-k eddies.",
        citations: ["list2025unrolled", "wiewel2019lss"]
      }
    },
    {
      id: "step-2-acdm-spectra",
      title: "Switch to ACDM to Preserve High-k Wake Spectra",
      body: "Notice **Unrolled (`ut`)** or **Koopman ROM** can stay stable partly by slightly damping fine high-`k` swirls on the right spectrum chart. Switch **Rollout Strategy** to **ACDM** (Autoregressive Conditional Diffusion Model): each step samples a denoised physical frame conditioned on past states, matching the dashed black spectrum with an honest uncertainty envelope.",
      tryPrompt: "Switch Rollout Strategy to ACDM to inspect 100% stable rollout and ensemble spread.",
      presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode"],
      goal: {
        prompt: "Enable ACDM rollout mode",
        check: (_sim, p) => String(p.rolloutMode) === "acdm_diffusion",
        progressText: (_sim, p) => `Mode: ${String(p.rolloutMode)}`
      },
      whyExplanation:
        "Because diffusion maps noisy states directly back toward the training distribution manifold at every step, errors cannot snowball unchecked even across very long chaotic horizons.",
      takeaway: "ACDM achieves unconditional long-horizon stability while preserving sharp turbulent spectra and sample spread.",
      formalization: {
        label: "Autoregressive Conditional Denoising",
        formula: "p_\\theta(u_{t+1} \\mid u_t, u_{t-1}, \\text{Ma}) = \\int p_\\theta(u_{t+1}^0 \\mid u_{t+1}^{1:R}, c)\\, du^{1:R}",
        note: "Tested in Kohl et al. on unseen transonic cylinder Mach numbers.",
        citations: ["kohl2023acdm"]
      }
    },
    {
      id: "step-3-tempogan",
      title: "Cut Sub-Grid Flicker With tempoGAN Advected Triplets",
      bridgePages: [
        {
          id: "bridge-111-gan",
          title: "From Rollout Energy to Frame-to-Frame Texture",
          body: "Steps 1 and 2 tracked global wake energy. Now look at **three consecutive vorticity frames** (`t−1`, `t`, `t+1`) during super-resolution. **MSE Blur** smears fine swirls away; **Spatial GAN** draws sharp swirls that flash differently every frame (flicker artifact); **tempoGAN** judges a velocity-advected triplet so eddies drift smoothly with the flow.",
          callout: "Lower advected error means eddies persist physically from one frame to the next."
        }
      ],
      body: "With **Spatial GAN** active, fine details re-randomize independently on frames `t−1`, `t`, and `t+1`, causing a large **advected discrepancy**. Switch **Super-Res Model** to **tempoGAN** to drop frame-to-frame flicker while preserving sharp swirling detail.",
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
          title: "Why Your Loss Metric Shapes What Networks Generate",
          body: "Three tiles now sit side by side: **Reference**, **Crisp Shifted Wake**, and **Blurred Dead Wake**. Drag the shift handle to nudge those three eddies sideways by a couple pixels and watch which candidate wins on **RMSE** versus **LSiM** and **PSD**.",
          callout: "Notice how a tiny phase mismatch reverses the ranking under naive pixelwise RMSE!"
        }
      ],
      body: "Drag **Vortex Phase Shift** to **`>= 2.5 px`**. Look at the metric bars beneath the tiles: **RMSE** gives a *lower* (better!) score to the washed-out **Blur** than to the crisp **Shifted** vortex street! Meanwhile, **LSiM** (multiscale feature distance) and **PSD** (frequency energy error) correctly rank the crisp shifted wake far better.",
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
      question: "According to the pbdl-book unconditional stability ablation, how do training rollout length M and mini-batch size compare?",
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
    const stage = String(state.canvasStage ?? "rollout");
    if (stage === "metrics") {
      const x = safe.x + 24 + (safe.w - 48) * (0.35 + 0.3 * (state.sim.phaseShift / 6));
      return [{ id: "shift-handle", x, y: safe.y + safe.h * 0.48, radius: 11, label: `Shift ${state.sim.phaseShift.toFixed(1)}` }];
    }
    return [{ id: "stage-pin", x: safe.x + safe.w * 0.5, y: safe.y + safe.h * 0.5, radius: 10, label: "Probe" }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab111Sim) {
    if (handleId === "shift-handle") {
      const frac = clamp((ctx.x - (ctx.safe.x + 24)) / Math.max(80, ctx.safe.w - 48), 0, 1);
      sim.phaseShift = clamp(Math.round(((frac - 0.35) / 0.3) * 12) / 2, 0, 6);
      sim.lastKey = "";
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab111Sim>) {
    ensureSim111(state.sim, state.params);
    const stage = String(state.canvasStage ?? "rollout");
    if (stage === "rollout") {
      const p = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
      drawRolloutStage(ctx, toSafeRect(p.left, safe), toSafeRect(p.right, safe), state.sim.rollout, String(state.params.rolloutMode ?? "teacher_forced"));
    } else if (stage === "tempogan") {
      const inner = drawPanelFrame(ctx, safe.x + 14, safe.y + 14, safe.w - 28, safe.h - 28, "Velocity-Advected Frame Triplet", `${String(state.params.ganMode).toUpperCase()}`, PALETTE.blue);
      const gap = 14;
      const side = Math.max(60, Math.min((inner.w - gap * 2 - 20) / 3, inner.h - 70));
      const totalW = side * 3 + gap * 2;
      const x0 = inner.x + (inner.w - totalW) * 0.5;
      const y0 = inner.y + 24;
      const labels = ["Frame t − 1", "Frame t", "Frame t + 1"];
      state.sim.tempo.frames.forEach((f, idx) => {
        drawFieldGrid(ctx, f, x0 + idx * (side + gap), y0, side, side, labels[idx]);
      });
      drawBadge(
        ctx,
        `Advected Discrepancy = ${state.sim.tempo.advectedDiscrepancy.toFixed(3)} · Sharpness = ${state.sim.tempo.sharpnessRatio.toFixed(2)}`,
        inner.x + inner.w * 0.5,
        y0 + side + 26,
        state.sim.tempo.advectedDiscrepancy < 0.14 ? PALETTE.green : PALETTE.orange
      );
    } else {
      const inner = drawPanelFrame(ctx, safe.x + 14, safe.y + 14, safe.w - 28, safe.h - 28, "Metric Paradox: Shifted Crisp Wake vs. Blurred Wake", `Shift = ${state.sim.phaseShift.toFixed(1)} px`, PALETTE.purple);
      const gap = 14;
      const side = Math.max(60, Math.min((inner.w - gap * 2 - 20) / 3, inner.h - 104));
      const totalW = side * 3 + gap * 2;
      const x0 = inner.x + (inner.w - totalW) * 0.5;
      const y0 = inner.y + 20;
      const m = state.sim.metrics;
      drawFieldGrid(ctx, m.refField, x0, y0, side, side, "Reference");
      drawFieldGrid(ctx, m.shiftedField, x0 + side + gap, y0, side, side, `Shifted (${state.sim.phaseShift.toFixed(1)} px)`);
      drawFieldGrid(ctx, m.blurField, x0 + (side + gap) * 2, y0, side, side, "MSE Blur");
      const yBar = y0 + side + 24;
      drawPillLabel(ctx, `RMSE -> Shifted: ${m.shiftedRmse.toFixed(3)} | Blur: ${m.blurRmse.toFixed(3)} ${m.blurRmse < m.shiftedRmse ? "(BLUR WINS!)" : ""}`, inner.x + inner.w * 0.5, yBar, {
        color: m.blurRmse < m.shiftedRmse ? PALETTE.red : PALETTE.ink
      });
      drawPillLabel(ctx, `LSiM -> Shifted: ${m.shiftedLsim.toFixed(3)} | Blur: ${m.blurLsim.toFixed(3)}  ·  PSD -> ${m.shiftedPsdErr.toFixed(2)} vs ${m.blurPsdErr.toFixed(2)}`, inner.x + inner.w * 0.5, yBar + 26, {
        color: m.shiftedLsim < m.blurLsim ? PALETTE.green : PALETTE.ink
      });
      for (const h of this.getHandles?.(safe, state) ?? []) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue
        });
      }
    }
  },
  Inspector: Lab111Inspector
};
