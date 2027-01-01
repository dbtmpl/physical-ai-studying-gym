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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Rollout, ACDM & LSiM",
      body: "Imagine whispering a sentence down a line of `100` people: tiny slips compound until the message turns into pure nonsense. In this lab, you will see why neural fluid simulators that look razor-sharp on 1-step tests explode during long rollouts, how multi-step unrolling and diffusion stabilize them, and why standard pixelwise error secretly rewards blurry forecasts.",
      callout: "Diagnose exponential autoregressive blowup, stabilize long horizons via unrolling/training noise/ACDM, cut GAN flicker with velocity advection, and expose why RMSE favors blur over shifted eddies.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-rollout-blowup",
      kicker: "Long-Horizon Rollouts",
      title: "Why 1-Step Accurate Models Explode at Step 60",
      body: "**Teacher forcing** ($M = 1$) trains a neural simulator to predict one step ahead ($\\hat{u}_{t+1}$) from clean ground truth ($u_t$), never feeding its own imperfect output back as the next input. Once deployed freely in an **autoregressive rollout**, tiny errors push the state off the training distribution and multiply by per-step factor $\\rho_{\\text{eff}}$, growing energy as $E(t) \\sim \\rho_{\\text{eff}}^{2t}$. Quick gut check: even a tiny `2%` error factor ($\\rho_{\\text{eff}} = 1.02$) inflates energy by $1.02^{200} \\approx 52\\times$ over `200` steps!\n\nOn the left, **Normalized Energy** (predicted energy over initial energy, dashed `1.0x`) blasts upward in red. On the right, the **wake energy spectrum** $E(k)$ across **wavenumbers** $k$ (low $k$ = wide swirls, high $k$ = tiny eddies) spikes wildly in purple at high $k$: a **feedback distribution-shift artifact**, not real turbulence. Next, we test deterministic ways to tame it.",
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
      body: "Slide 1 showed why single-step teacher forcing blows up once a model feeds on its own predictions. To stabilize deterministic multi-scale **U-Nets**, engineers use two training-time fixes. **Training noise** (`tn`) nudges clean inputs so the network learns to forgive small drift, while **multi-step unrolling** (`ut`) feeds predictions back over $M$ steps and minimizes $\\mathcal{L}_{\\text{ut}} = \\frac{1}{M}\\sum_{m=1}^{M} \\|f_\\theta^{(m)}(u_t) - u_{t+m}\\|_2^2$, penalizing amplifying modes directly.\n\nPairing longer unrolls $M$ with smaller **mini-batches** stabilizes rollouts further because stochastic gradient noise steers training into flatter loss basins (though raising $M$ buys stability faster per GPU hour).\n\nA third option is a **Koopman Reduced-Order Model (ROM)** advancing a compressed latent vector with a linear matrix $z_{t+1} = K z_t$. Quick gut check: whenever every eigenvalue satisfies $|\\lambda_i(K)| \\le 1$, energy can never explode, yet that same damping tends to erase fine high-$k$ eddies. Next, we meet a probabilistic method that keeps both stability and crisp small swirls.",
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
      body: "Slide 2 showed that deterministic fixes face a stubborn tug-of-war: heavy damping keeps energy bounded by erasing small high-$k$ swirls, while sharp deterministic steps still risk drifting over thousands of frames. Real turbulent wakes are also **chaotic**, meaning tiny disturbances grow into genuinely different yet equally valid eddy patterns.\n\n**Autoregressive Conditional Diffusion Models (ACDM)** solve both issues by sampling $u_{t+1} \\sim p_\\theta(u_{t+1} \\mid u_t, u_{t-1}, c)$ through $R$ iterative denoising passes conditioned on recent frames and flow settings $c$ (like transonic Mach number $\\text{Ma}$). Every denoising step pulls drifting states back onto the physical **data manifold**, halting blowup natively.\n\nOn the left, the green **ensemble uncertainty band** hugs `1.0x` energy honestly as chaotic trajectories fan apart. On the right, the purple $E(k)$ curve tracks the dashed truth deep into high-$k$ turbulence. Next, we zoom into frame-to-frame texture coherence in super-resolution.",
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
      body: "Slides 1 through 3 focused on keeping whole-field energy and spectra accurate over long rollouts. Now consider **super-resolution**, where a neural network upscales a coarse fluid simulation into crisp high-detail frames (`t - 1`, `t`, `t + 1`). Training with plain squared error (`MSE Blur`) plays it safe by smearing away fine swirls.\n\nA **Spatial GAN** (Generative Adversarial Network) restores crisp detail on each snapshot, yet invents fine curls independently from frame to frame. Play the video and those eddies strobe violently across `t - 1`, `t`, and `t + 1`: a pure **temporal-inconsistency artifact**.\n\n**`tempoGAN`** fixes this with a temporal discriminator $D_t(\\mathcal{A}_{+\\mathbf{v}\\Delta t}(u_{t-1}), u_t, \\mathcal{A}_{-\\mathbf{v}\\Delta t}(u_{t+1}))$ that warps neighboring frames along local fluid velocity $\\mathbf{v}$ via advection $\\mathcal{A}$. Checking each eddy against its moving past and future keeps **Advected Discrepancy** low and **Sharpness** high. Next, we uncover why the standard evaluation metric itself rewards blurry models.",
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
      body: "A weather forecast showing a crisp thunderstorm shifted three pixels east is vastly more useful than bland uniform drizzle. Yet standard pixelwise **Root Mean Squared Error (RMSE)** routinely grades the bland blur better! On screen are three wake tiles: the true **Reference** on the left, a crisp **Shifted** vortex street in the middle, and a washed-out **MSE Blur** on the right.\n\nDo a quick math gut check to see why. Because `RMSE` subtracts matching pixels rigidly, a displaced sharp vortex $u_{\\text{shift}}$ with zero overlap ($\\langle u_{\\text{shift}}, u\\rangle = 0$) pays a **double penalty**: $\\|u_{\\text{shift}} - u\\|_2^2 = 2\\|u\\|_2^2$. It gets charged once where the true peak vanished and a second time where the shifted peak landed.\n\nMeanwhile, a flat zero blur pays only $\\|0 - u\\|_2^2 = \\|u\\|_2^2$, scoring $\\sqrt{2} \\approx 1.41\\times$ lower in `RMSE`! Rigid pixel error actively rewards erasing turbulence. Next, we introduce two physics-aware metrics that fix this blind spot.",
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
      body: "Slide 5 exposed the double-penalty paradox: rigid pixel subtraction punishes tiny phase shifts more harshly than deleting entire vortices. To grade turbulent simulations honestly, we need rulers that measure physical eddy structure and multi-scale energy rather than exact pixel alignment.\n\n**LSiM** (*Learned Simulation Metric*) passes both fields through a multiscale Siamese convolutional network and sums weighted feature distances $\\text{LSiM}(u, v) = \\sum_\\ell w_\\ell \\|\\phi_\\ell(u) - \\phi_\\ell(v)\\|_2$ across pooled layers $\\ell$. Pooling tolerates modest spatial shifts while immediately flagging missing swirls.\n\nPairing `LSiM` with **Power Spectral Density (PSD)** error over $E(k)$ catches spectral blur right away (a pure spatial shift leaves Fourier energy $|\\hat{u}(k)|^2$ untouched). In the HUD, **`Sh/Bl`** lists `Shifted / Blurred` error side by side so trustworthy metrics score the crisp shifted wake strictly lower. Next, you put all four mechanisms to the test.",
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
      body: "On screen, the deterministic U-Net starts under single-step **Teacher forcing** (`M = 1`, `Mini-Batch Size = 32`): normalized energy blasts upward in red past `9x`, **Stable Runs** collapses, and the purple wake spectrum $E(k)$ spikes wildly at high wavenumbers $k$.\n\nAn ML engineer sees the blowup and argues that stabilizing a deterministic U-Net only requires making the mini-batch as large as possible so gradient estimates are noise-free, with no need to unroll predictions during training. Falsify that claim by finding a deterministic unrolled training configuration whose 100-step energy trace stays reliably stable near `1.0x`.",
      tryPrompt: "Falsify the large-batch teacher-forcing claim by finding a deterministic unrolled training regime whose 100-step energy trace stays reliably stable near `1.0x`.",
      presetPatch: { rolloutMode: "teacher_forced", unrollM: 1, batchSize: 32 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode", "unrollM", "batchSize"],
      goal: {
        prompt: "Achieve a reliably stable 100-step deterministic rollout using multi-step unrolled training so normalized energy stays bounded near `1.0x`.",
        hint: "How does backpropagating through a longer sequence of the network's own rollout states suppress amplifying eigenmodes, and how does stochastic gradient noise from mini-batch size affect basin flatness?",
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
        "You just refuted the large-batch teacher-forcing hypothesis. Unrolling predictions across $M \\ge 8$ recurrent steps backpropagates through the Jacobian chain $\\prod \\partial f_\\theta / \\partial \\hat{u}_\\tau$, explicitly suppressing high-wavenumber eigenmodes with $\\rho_{\\text{eff}} > 1$. Pairing multi-step unrolling with smaller mini-batches injects stochastic gradient noise that steers optimization into flatter, wider stability basins; the honest systems tradeoff is that activation memory grows linearly with $M$ and excessively large $M$ can trigger exploding gradients in chaotic flows.",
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
          body: "Step 1 stabilized energy with multi-step unrolled training. Now inspect the **Koopman ROM** currently on screen, which compresses the flow into a compact latent state and advances time with a linear matrix $z_{t+1} = K z_t$. Look at the HUD: **Stable Runs** reads `100%`, which looks impressive at first glance.\n\nHowever, bounded energy alone can disguise damped physics! On the right-hand energy spectrum $E(k)$, the purple curve falls noticeably short of the dashed black truth at high wavenumbers $k$ because linear contraction attenuates small turbulent swirls. Next, you will test whether a generative rollout strategy can preserve both `100%` stability and the full high-$k$ turbulence spectrum.",
          callout: "Watch the missing high-k tail under Koopman ROM on the right spectrum chart before comparing against probabilistic diffusion.",
          presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
          canvasStage: "rollout",
          hudIndices: [0]
        }
      ],
      body: "On screen, **Koopman ROM** holds `100%` stable runs near `1.0x` energy, yet its purple energy spectrum $E(k)$ on the right drops steadily below the dashed truth at high wavenumbers $k$.\n\nA reviewer glances only at the `100%` Stable Runs metric and claims linear latent dynamics completely solve turbulent wake forecasting. Refute that claim by inspecting the missing high-$k$ eddies, then find a rollout strategy that preserves `100%` stability while matching the full dashed high-$k$ spectrum and capturing calibrated chaotic ensemble spread.",
      tryPrompt: "Falsify the stability-is-enough claim by finding a rollout strategy that maintains `100%` stability while matching the dashed high-$k$ wake spectrum $E(k)$ and displaying calibrated ensemble spread.",
      presetPatch: { rolloutMode: "koopman_rom", unrollM: 8, batchSize: 16 },
      canvasStage: "rollout",
      hudIndices: [0],
      visibleControls: ["rolloutMode"],
      goal: {
        prompt: "Restore the full high-wavenumber turbulence spectrum $E(k)$ while maintaining `100%` rollout stability and calibrated chaotic ensemble spread.",
        hint: "Linear latent operators stay bounded by shrinking eigenvalues inside the unit circle (damping fine eddies); which probabilistic rollout strategy instead iteratively denoises every step back onto the turbulent data manifold?",
        check: (_sim, p) => String(p.rolloutMode) === "acdm_diffusion",
        progressText: (_sim, p) => `Mode: ${humanizeCanvasLabel(String(p.rolloutMode))}`
      },
      whyExplanation:
        "You just exposed why bounded energy is necessary but never sufficient for turbulent forecasting. While a linear Koopman operator gains stability via dissipative eigenvalues $|\\lambda_i(K)| < 1$ that erase high-$k$ eddies, **ACDM** follows the learned conditional score $\\nabla \\log p(u_{t+1} \\mid u_t, u_{t-1}, c)$ at every step to contract off-manifold drift without damping fine turbulence, naturally generating realistic ensemble spread; the systems tradeoff is paying $R$ denoising U-Net evaluations per physical time step.",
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
          body: "Steps 1 and 2 evaluated whole-field energy and spectral stability over `100` steps. Now we switch views to three consecutive super-resolution vorticity frames (`t - 1`, `t`, `t + 1`) to examine **temporal coherence**, meaning whether synthesized eddies ride smoothly with the bulk flow instead of strobing randomly.\n\nAn `MSE Blur` upscaler smears out fine structure completely, while a per-frame `Spatial GAN` restores crisp curls yet hallucinates fresh patterns independently on every frame, inflating **Advected Discrepancy** (the mismatch left after warping frames along fluid velocity $\\mathcal{A}_{\\pm \\mathbf{v}\\Delta t}$). Next, you will test how different super-resolution objectives trade off spatial sharpness against moving-frame coherence.",
          callout: "Low Advected Discrepancy paired with high Sharpness means fine eddies persist physically as the fluid flows.",
          presetPatch: { ganMode: "spatial_gan" },
          canvasStage: "tempogan",
          hudIndices: [1]
        }
      ],
      body: "On screen sit three consecutive vorticity snapshots (`t - 1`, `t`, `t + 1`) produced by the starting **Spatial GAN**. Each tile looks sharp on its own, yet synthesized swirls jump erratically across timestamps, driving **Adv. Flicker** high.\n\nAn engineer observes this strobing and argues that eliminating frame-to-frame flicker inevitably forces you to accept washed-out blurs like **MSE Blur**. Test the super-resolution models to refute that dilemma by finding an architecture that achieves low co-moving **Adv. Flicker** *and* high turbulent **Sharpness** simultaneously.",
      tryPrompt: "Refute the blur-or-flicker dilemma by finding a super-resolution model that achieves low co-moving **Adv. Flicker** while preserving crisp turbulent **Sharpness**.",
      presetPatch: { ganMode: "spatial_gan" },
      canvasStage: "tempogan",
      hudIndices: [1],
      visibleControls: ["ganMode"],
      goal: {
        prompt: "Eliminate frame-to-frame GAN strobing by achieving low co-moving advected discrepancy while retaining crisp sub-grid sharpness.",
        hint: "Because real eddies move downstream at velocity $\\mathbf{v}$ between `t - 1`, `t`, and `t + 1`, which super-resolution model checks temporal consistency after warping neighboring frames into the co-moving fluid frame?",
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
        "You just broke the false choice between blurry MSE and strobing Spatial GANs. Comparing static pixel coordinates across consecutive frames fails because real vortices advect along streamlines at velocity $\\mathbf{v}$; warping frames $t - 1$ and $t + 1$ into frame $t$'s co-moving coordinates via $\\mathcal{A}_{\\pm\\mathbf{v}\\Delta t}$ lets `tempoGAN`'s temporal discriminator reward persistent advected swirls and reject random hallucinations, with the engineering tradeoff of requiring velocity estimates and balancing spatial versus temporal loss weights.",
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
          body: "Steps 1 through 3 explored rollout stability and temporal texture; now we inspect the grading ruler that decides which simulator wins. On screen sit three vorticity tiles: the **Reference** wake, a crisp **Shifted** wake offset slightly sideways, and a washed-out **MSE Blur** wake.\n\nIn the HUD `Sh/Bl` readouts (`Shifted / Blurred` error), compare rigid pixelwise **RMSE** against multiscale **LSiM** (Siamese CNN feature maps $\\phi_\\ell$) and wavenumber **PSD** error. Starting at a tiny `0.5 px` offset, all three metrics agree that the crisp wake beats the blur. Next, you will test how much chaotic phase displacement it takes for pixelwise `RMSE` to disagree with physics-aware metrics.",
          callout: "Watch the RMSE Sh/Bl HUD badge flip red the moment pixelwise error starts preferring the blurry wake over the crisp shifted wake.",
          presetPatch: { phaseShift: 0.5 },
          canvasStage: "metrics",
          hudIndices: [2, 3]
        }
      ],
      body: "At the starting `0.5 px` offset, `RMSE`, `LSiM`, and `PSD` all rank the crisp shifted vortex street cleanly ahead of the washed-out `MSE Blur`. A benchmark author inspects this aligned baseline and claims pixelwise `RMSE` is therefore a trustworthy ranking metric for turbulent wake models.\n\nIn chaotic flows, modest timing uncertainty inevitably shifts vortices by a few pixels. Falsify the benchmark author's claim by finding a vortex phase-shift regime where rigid `RMSE` reverses its ranking and prefers the dead blur, while `LSiM` and `PSD` continue ranking the crisp shifted wake superior, then complete the concept check.",
      tryPrompt: "Falsify the benchmark author's claim by finding a vortex phase-shift regime where `RMSE` favors `MSE Blur` over the crisp shifted wake while `LSiM` and `PSD` still favor the crisp wake, then answer the check.",
      presetPatch: { phaseShift: 0.5 },
      canvasStage: "metrics",
      hudIndices: [2, 3],
      visibleControls: ["phaseShift"],
      goal: {
        prompt: "Trigger the double-penalty paradox where pixelwise RMSE ranks the blurry wake better than the crisp shifted wake while LSiM still favors the shifted wake.",
        hint: "When a sharp vortex shifts far enough that its peak no longer overlaps the reference peak ($\\langle u_{\\text{shift}}, u\\rangle \\approx 0$), how does squared error $\\|u_{\\text{shift}} - u\\|_2^2$ compare against $\\|0 - u\\|_2^2$?",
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
        "You just triggered the double-penalty paradox. Expanding $\\|u_{\\text{shift}} - u\\|_2^2 = 2\\|u\\|_2^2 - 2\\langle u_{\\text{shift}}, u\\rangle$ shows that once a displaced sharp vortex stops overlapping the reference peak, rigid pixelwise subtraction charges `2x` the vortex's squared energy (roughly $\\sqrt{2} \\approx 1.41\\times$ higher `RMSE`) compared to predicting a flat zero blur. Pooled multiscale features (`LSiM`) and shift-invariant Fourier energy spectra (`PSD`) remain robust to modest shifts and penalize missing vorticity immediately.",
      takeaway: "Always pair spectral PSD and multiscale learned metrics (`LSiM`) with pointwise error when evaluating chaotic or turbulent flows.",
      formalization: {
        label: "Multiscale Similarity vs. Pixelwise L₂",
        formula: "\\text{LSiM}(u, v) = \\sum_{\\ell} w_\\ell\\, \\|\\phi_\\ell(u) - \\phi_\\ell(v)\\|_2",
        note: "Pooled multiscale Siamese CNN features align far better with physical similarity rankings than rigid pixelwise $L_2$.",
        citations: ["kohl2020lsim"]
      },
      microCheck: {
        question: "A localized vortex $u$ has energy $\\|u\\|_2^2 = E$. Model A predicts the exact vortex shifted downstream so it no longer overlaps $u$ ($\\langle u_{\\text{shift}}, u\\rangle = 0$), while Model B predicts an empty zero field ($0$). What is the ratio $\\text{RMSE}(\\text{Model A}) / \\text{RMSE}(\\text{Model B})$?",
        options: [
          "Exactly `0.5`, because Model A preserves the true vortex energy while Model B erases it",
          "Exactly $\\sqrt{2} \\approx 1.41$, because Model A pays squared error $2E$ (missing peak plus shifted peak) while empty blur pays only $E$",
          "Exactly `1.0`, because `RMSE` is invariant to rigid spatial translations",
          "Exactly `0.0`, because Fourier magnitudes $|\\hat{u}(k)|$ are identical for both predictions"
        ],
        correctIndex: 1,
        hint: "When $\\langle u_{\\text{shift}}, u\\rangle = 0$, what do you get when you divide $\\|u_{\\text{shift}} - u\\|_2 = \\sqrt{\\|u_{\\text{shift}}\\|_2^2 + \\|u\\|_2^2 - 2\\langle u_{\\text{shift}}, u\\rangle}$ by $\\|0 - u\\|_2$?",
        explanation:
          "Since $\\|u_{\\text{shift}}\\|_2^2 = \\|u\\|_2^2 = E$ and $\\langle u_{\\text{shift}}, u\\rangle = 0$, Model A incurs squared error $2E$ ($\\text{RMSE} \\propto \\sqrt{2E}$) whereas empty blur incurs only $E$ ($\\text{RMSE} \\propto \\sqrt{E}$), giving a $\\sqrt{2} \\approx 1.41\\times$ penalty against the realistic shifted wake."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab111-q1",
      title: "Exponential Energy Amplification Under Teacher Forcing",
      question: "A U-Net trained with single-step teacher forcing ($M = 1$) has a seemingly tiny per-step error multiplier $\\rho_{\\text{eff}} = 1.03$ on high-$k$ modes during closed-loop rollout. Under $E(t) \\sim \\rho_{\\text{eff}}^{2t}$, roughly how much does perturbation energy amplify by step $t = 50$, and why did $M = 1$ training miss it?",
      options: [
        "Energy grows by $1.03^{100} \\approx 19\\times$ because $M = 1$ training always feeds clean ground truth and never exposes off-manifold closed-loop feedback",
        "Energy grows only linearly to $1 + 50(0.03) = 2.5\\times$ because neural activations are bounded",
        "Energy stays fixed at $1.03\\times$ because single-step teacher forcing bounds the Jacobian spectral radius automatically",
        "Energy drops by $1.03^{-50} \\approx 0.23\\times$ due to numerical diffusion in convolutional layers"
      ],
      correctIndex: 0,
      hint: "What does $\\rho_{\\text{eff}}^{2t}$ equal at $\\rho_{\\text{eff}} = 1.03$ and $t = 50$, and do clean ground-truth inputs ever trigger closed-loop compounding during $M = 1$ training?",
      explanation:
        "Even a `3%` per-step amplification compounds exponentially to $1.03^{100} \\approx 19.2\\times$ in energy after just `50` steps (and $> 360\\times$ by step `100`). Because teacher forcing always feeds clean $u_t$, the network never receives a gradient penalizing $\\rho_{\\text{eff}} > 1$ along off-manifold states."
    },
    {
      id: "lab111-q2",
      title: "Unroll Horizon vs. Mini-Batch Size in Deterministic Stability",
      question: "A teammate sees noisy training curves on a deterministic U-Net and proposes maximizing mini-batch size (e.g., `B = 256`) while keeping unroll horizon at $M = 1$, claiming cleaner gradients guarantee long-horizon stability. What is the flaw in their proposal?",
      options: [
        "Large mini-batches make convolutional kernels lose spatial translation equivariance",
        "Keeping $M = 1$ never exposes closed-loop compounding drift, and oversized mini-batches eliminate the stochastic gradient noise that helps optimization settle into flatter stability basins",
        "Increasing $M$ above `1` prevents backpropagation through time from updating U-Net skip connections",
        "Only injecting huge Gaussian noise (`tn`) can ever change rollout stability; $M$ and batch size have no effect"
      ],
      correctIndex: 1,
      hint: "What two ingredients stabilize deterministic U-Net rollouts: exposing multi-step feedback through $M > 1$, and how does mini-batch noise affect sharp versus flat minima?",
      explanation:
        "Unrolling across $M > 1$ steps directly penalizes amplifying closed-loop modes, while smaller mini-batches inject stochastic gradient noise that favors flatter, perturbation-tolerant minima. Giant batches at $M = 1$ optimize single-step clean error into sharp, brittle minima that blow up rapidly."
    },
    {
      id: "lab111-q3",
      title: "Why Raw Unwarped Frame Comparison Fails in Fluid Super-Resolution",
      question: "Suppose an engineer simplifies `tempoGAN` by removing the velocity-advection warp $\\mathcal{A}_{\\pm \\mathbf{v}\\Delta t}$ and feeding raw unwarped consecutive frames $(u_{t-1}, u_t, u_{t+1})$ into a temporal consistency penalty on a fast-moving wake. What failure does this cause?",
      options: [
        "The temporal discriminator immediately becomes invariant to arbitrary fluid velocities",
        "The spatial discriminator automatically converts into an autoregressive diffusion model",
        "Because genuine vortices translate downstream at velocity $\\mathbf{v}$, penalizing static pixel differences punishes real moving eddies and smears them out instead of suppressing flicker",
        "Advected discrepancy drops identically to `0.000` for every Spatial GAN sample"
      ],
      correctIndex: 2,
      hint: "If a real eddy moves `4` pixels right between frames $t - 1$ and $t$, what does a static pixel comparison without velocity warping mistake that motion for?",
      explanation:
        "In high-Reynolds wakes, vorticity rides along streamlines ($\\omega(\\mathbf{x} + \\mathbf{v}\\Delta t, t + \\Delta t) \\approx \\omega(\\mathbf{x}, t)$). Comparing unwarped frames treats real downstream transport as temporal mismatch; warping into the co-moving frame via $\\mathcal{A}_{\\pm\\mathbf{v}\\Delta t}$ isolates genuine per-frame hallucinations."
    },
    {
      id: "lab111-q4",
      title: "Koopman ROM Damping vs. ACDM Manifold Projection",
      question: "Both a linear Koopman latent ROM and an Autoregressive Conditional Diffusion Model (`ACDM`) achieve `100%` Stable Runs over `100` steps. What physical accuracy advantage does `ACDM` hold over the Koopman ROM, and at what systems cost?",
      options: [
        "`ACDM` runs `10x` faster per step by replacing all convolutions with a frozen diagonal matrix",
        "`ACDM` forces every chaotic ensemble draw to match one exact deterministic trajectory forever",
        "`ACDM` achieves zero high-$k$ energy by truncating the Fourier spectrum below $k = 4$",
        "`ACDM` denoises each step back onto the turbulent data manifold, preserving high-$k$ spectra and calibrated chaotic spread instead of damping small eddies, at the cost of $R$ denoising evaluations per physical step"
      ],
      correctIndex: 3,
      hint: "How does Koopman ROM's eigenvalue contraction ($|\\lambda_i(K)| \\le 1$) affect the high-$k$ tail of $E(k)$ compared to `ACDM` running $R$ iterative denoising steps per frame?",
      explanation:
        "Linear Koopman rollouts guarantee bounded energy via contracting eigenvalues that progressively damp fine high-$k$ vortices. `ACDM` contracts off-manifold drift via reverse score denoising at every step, preserving the full turbulent energy cascade and honest ensemble spread in exchange for $R\\times$ per-step neural evaluations."
    },
    {
      id: "lab111-q5",
      title: "Why Shift-Invariant PSD Alone Is Paired With Multiscale LSiM",
      question: "A pure spatial shift $u(x - \\Delta)$ multiplies every Fourier mode by $e^{-i k \\Delta}$, leaving power spectrum $|\\hat{u}(k)|^2$ strictly unchanged (`PSD Err = 0`). Why do turbulence benchmarks pair `PSD` with multiscale `LSiM` rather than relying on pixelwise `RMSE` or `PSD` alone?",
      options: [
        "Because `PSD` is sensitive to single-pixel shifts while `RMSE` is shift-invariant",
        "Because `PSD` verifies scale-by-scale energy (catching blur) while being blind to global spatial layout/phase, and `LSiM` checks pooled multiscale spatial structure without triggering `RMSE`'s double-penalty trap",
        "Because combining `PSD` and `LSiM` reduces training mini-batch size automatically",
        "Because `LSiM` ignores high-wavenumber swirls and grades only mean velocity"
      ],
      correctIndex: 1,
      hint: "If two fields share the exact same energy spectrum $E(k)$ but one has randomized Fourier phases, what does `PSD Err` report versus multiscale `LSiM`?",
      explanation:
        "Power Spectral Density is completely blind to Fourier phase relationships (so phase-scrambled noise can match $E(k)$), whereas raw `RMSE` double-penalizes small chaotic phase shifts. Pairing `PSD` with pooled multiscale `LSiM` checks both spectral energy conservation and coherent spatial eddy structure."
    }
  ],
  diveDeeper: [
    {
      id: "dd-111-intro-1",
      slideIds: ["intro-0-overview", "intro-1-rollout-blowup"],
      title: "Lyapunov Amplification and Closed-Loop Distribution Shift",
      category: "theory",
      formula:
        "\\|\\delta u_t\\|_2 \\approx \\left\\|\\prod_{\\tau=0}^{t-1} J_\\theta(\\hat{u}_\\tau)\\right\\| \\|\\delta u_0\\|_2 \\sim \\rho_{\\text{eff}}^t \\|\\delta u_0\\|_2",
      markdown:
        "Under single-step teacher forcing ($M = 1$), empirical risk minimization fits $f_\\theta(u_t) \\approx u_{t+1}$ strictly on clean ground-truth states $u_t \\in \\mathcal{M}$, placing zero constraint on the off-manifold Jacobian $J_\\theta = \\partial f_\\theta / \\partial u$ normal to $\\mathcal{M}$. During closed-loop deployment, tiny approximation errors push $\\hat{u}_t$ off $\\mathcal{M}$; whenever the effective Jacobian spectral radius exceeds unity ($\\rho_{\\text{eff}} > 1$) along high-wavenumber eigenmodes, perturbations compound geometrically ($E(t) \\sim \\rho_{\\text{eff}}^{2t}$) and trigger finite-time spectral blowup [@list2025unrolled; @thuerey2021pbdl].",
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
        "List et al. [@list2025unrolled] and the stability benchmarks in Physics-based Deep Learning [@thuerey2021pbdl] compare multi-step unrolling (`U-Net-ut`), isotropic input noise (`U-Net-tn`), and latent linear dynamics (`Koopman ROM` [@wiewel2019lss]). Backpropagating through $M$ recurrent neural steps explicitly penalizes amplifying Jacobian singular values off-manifold, whereas isotropic `tn` noise only regularizes a narrow isotropic tube around $u_t$ rather than the actual learned error directions. Smaller mini-batches add anisotropic SGD noise that biases convergence toward flatter curvature basins, reinforcing rollout stability.",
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
        "Kohl et al. [@kohl2023acdm] benchmarked Autoregressive Conditional Diffusion Models (`ACDM`) on turbulent transonic wakes over extreme horizons up to `200,000` steps. Mathematically, reverse diffusion acts as a stochastic proximal projection onto the empirical data manifold $\\mathcal{M}$: starting from isotropic noise $u_{t+1}^R \\sim \\mathcal{N}(0, I)$, the learned score field $\\nabla \\log p_r(u_{t+1}^r \\mid c)$ contracts off-manifold high-$k$ artifacts back onto physical turbulent snapshots at every step, preventing compounding drift while capturing genuine chaotic divergence across ensemble draws [@thuerey2021pbdl].",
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
        "Xie et al. [@xie2018tempogan] showed that per-frame spatial GANs sample independently from the conditional super-resolution posterior $p(u_t^{\\text{hi}} \\mid u_t^{\\text{lo}})$ at every timestamp, creating severe temporal strobing because small eddies have many plausible high-resolution realizations for one coarse cell. `tempoGAN` pairs a spatial discriminator with a temporal discriminator operating on three consecutive snapshots warped into frame $t$'s Lagrangian coordinates via semi-Lagrangian advection $\\mathcal{A}$, plus discriminator feature-matching regularization to stabilize adversarial training in 3D smoke and wakes.",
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
        "Expanding the squared $L_2$ norm between a localized vortex $u$ and its displaced copy $u_{\\text{shift}}$ with $\\|u_{\\text{shift}}\\|_2 = \\|u\\|_2$ gives $\\|u_{\\text{shift}} - u\\|_2^2 = 2\\|u\\|_2^2(1 - \\rho_{\\text{corr}})$, where $\\rho_{\\text{corr}} = \\langle u_{\\text{shift}}, u\\rangle / \\|u\\|_2^2$ is spatial autocorrelation. As soon as phase offset drops $\\rho_{\\text{corr}} < 1/2$, the displaced crisp wake loses to the zero field $\\|0 - u\\|_2^2 = \\|u\\|_2^2$, hitting a $\\sqrt{2} \\approx 1.414\\times$ `RMSE` penalty at zero overlap. Minimizing $L_2$ loss under phase uncertainty therefore drives predictors straight to the blurred conditional mean [@kohl2020lsim; @thuerey2021pbdl].",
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
        "Kohl et al. [@kohl2020lsim] trained a Siamese convolutional backbone (`LSiM`, later extended to 3D `VolSiM`) on diverse PDE simulation families with known physical parameter perturbations (viscosity, Reynolds number, advection speed) using a Spearman/Pearson correlation loss so normalized feature distances align monotonically with physical parameter distance. Strided pooling absorbs modest chaotic phase shifts (preventing double penalties), while deep semantic feature maps and complementary radial `PSD` checks expose spectral blurring and unphysical artifacts immediately.",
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
        "Full backpropagation through $M$ unrolled steps multiplies GPU activation memory linearly by $M$ (requiring gradient checkpointing on 3D grids). List et al. [@list2025unrolled] compare full differentiable unrolling against detached *push-forward* tricks (stopping gradients before the final step): preserving the Jacobian chain $\\prod \\partial f_\\theta / \\partial \\hat{u}$ converges substantially better on strongly transient flows, though excessively large $M$ in chaotic turbulence triggers exploding BPTT gradients because Lyapunov exponents grow as $e^{\\lambda_{\\max} M}$. Curriculum schedules therefore ramp $M$ progressively (`1 -> 4 -> 8 -> 16`) [@thuerey2021pbdl].",
      citations: ["list2025unrolled", "thuerey2021pbdl"]
    },
    {
      id: "dd-111-bridge-2",
      slideId: "bridge-111-koopman-to-acdm",
      title: "Spectral Radius Constraints in Latent-Space Koopman Rollouts",
      category: "systems",
      formula:
        "z_{t+1} = K z_t, \\qquad \\max_i |\\lambda_i(K)| \\le 1 \\implies \\sup_{t \\ge 0} \\|z_t\\|_2 < \\infty",
      markdown:
        "Latent-space physics models [@wiewel2019lss] compress fluid fields with convolutional autoencoders and advance compact latent coordinates $z_t$ via linear Koopman operators $K$ or recurrent networks. Bounding the spectral radius $\\rho(K) = \\max_i |\\lambda_i(K)| \\le 1$ guarantees unconditional stability over arbitrary horizons. However, any eigenmode with $|\\lambda_i| < 1$ decays exponentially as $|\\lambda_i|^t$, and finite-dimensional autoencoder bottlenecks inherently truncate high-frequency modes, visibly attenuating the high-$k$ inertial tail of $E(k)$ [@thuerey2021pbdl].",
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
        "The dominant systems bottleneck of `ACDM` [@kohl2023acdm] is inference latency: running $R$ reverse-diffusion passes (`20` to `50` in standard DDPM, or `4` to `10` with DDIM, DPM-Solver, or flow-matching schedules) multiplies per-step GPU FLOPs by $R$ relative to a single deterministic U-Net step. In safety-critical aerospace and climate pipelines, paying $R\\times$ compute buys unconditional rollout stability, faithful high-$k$ spectral cascades, strong out-of-distribution Mach generalization, and calibrated chaotic ensembles without ad-hoc stabilization hacks.",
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
        "At high Reynolds numbers ($\\nu \\ll 1$), vorticity obeys the advection-dominated transport PDE $D\\omega/Dt = \\nu\\nabla^2\\omega \\approx 0$ over a single frame interval $\\Delta t$, meaning eddies persist along Lagrangian characteristics $\\mathbf{x}(t + \\Delta t) \\approx \\mathbf{x}(t) + \\mathbf{v}\\Delta t$. Any super-resolution model trained solely on marginal spatial frames treats $p(u_t^{\\text{hi}} \\mid u_t^{\\text{lo}})$ as independent across timestamps, violating material invariance along characteristics and generating visually jarring strobing flicker [@xie2018tempogan; @thuerey2021pbdl].",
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
        "In `tempoGAN` [@xie2018tempogan], the ratio $\\lambda_t / \\lambda_s$ traces a strict Pareto frontier between temporal persistence and spatial richness. Setting $\\lambda_t = 0$ collapses back to flickering `Spatial GAN` frames; making $\\lambda_t$ overly dominant penalizes genuinely newly spawned vortices (for example near inflow boundaries or shear-layer rollups) and pushes outputs toward overly smooth advected blurs. Adding multi-layer discriminator feature-matching loss $\\lambda_f \\mathcal{L}_{\\text{feat}}$ prevents adversarial mode collapse on volumetric 3D smoke and wakes.",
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
        "No single scalar metric faithfully ranks turbulent PDE surrogates across chaotic horizons. A rigorous evaluation suite combines three orthogonal diagnostics: (1) short-horizon pointwise $L_2$/RMSE (valid strictly before the Lyapunov decorrelation time $t_{\\text{Lyap}}$), (2) radial wavenumber kinetic energy spectrum $E(k)$ (measuring adherence to the physical energy cascade and catching spectral damping or high-$k$ pileup), and (3) shift-tolerant multiscale `LSiM` [@kohl2020lsim] alongside ensemble calibration metrics (CRPS/spread-skill) for stochastic rollouts [@kohl2023acdm].",
      citations: ["kohl2020lsim", "kohl2023acdm"]
    },
    {
      id: "dd-111-step-4",
      slideId: "step-4-lsim-paradox",
      title: "Phase Decorrelation Threshold and Spectral Conservation Checks",
      category: "theory",
      formula:
        "\\mathcal{F}\\{u(x - \\Delta)\\}(k) = e^{-i k \\Delta}\\hat{u}(k) \\implies |\\hat{u}_{\\text{shift}}(k)|^2 = |\\hat{u}(k)|^2",
      markdown:
        "By the Fourier shift theorem, a pure spatial translation multiplies every frequency coefficient by a unit-modulus phase factor $e^{-i k \\Delta}$, making the power spectrum $E(k)$ strictly shift-invariant (`PSD Err = 0`), whereas mean-averaging blur acts as a low-pass filter that crushes high-$k$ energy by orders of magnitude. Subtlety: `PSD` alone ignores phase coherence (random-phase Gaussian fields can share identical $E(k)$), so pairing log-scale `PSD` error with multiscale `LSiM` [@kohl2020lsim] guarantees both accurate spectral energy and coherent spatial vortex geometry [@thuerey2021pbdl].",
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
