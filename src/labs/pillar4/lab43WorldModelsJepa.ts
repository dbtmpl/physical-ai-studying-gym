import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  evaluateWorldModelMetrics,
  runLatentCemPlanner,
  type LatentPlannerKind,
  type Vec2,
  type WorldModelFamily
} from "../../sim/worldModels";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export interface Lab43Sim {
  start: Vec2;
  goal: Vec2;
  obstacleCenter: Vec2;
  obstacleRadius: number;
  lastInner?: SafeRect;
}

const ARENA_X_MIN = 0.0;
const ARENA_X_MAX = 10.0;
const ARENA_Y_MIN = 0.0;
const ARENA_Y_MAX = 5.5;

function computeArenaLayout(safe: SafeRect) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(120, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);
  return { x, y, w, h };
}

function approxArenaInner(arena: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = arena.h < 148;
  const isNarrowW = arena.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const x = arena.x + pad;
  const y = arena.y + headerH;
  const w = Math.max(40, arena.w - pad * 2);
  const h = Math.max(40, arena.h - headerH - pad);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: arena.w,
    fullH: arena.h
  };
}

function splitBands(inner: SafeRect, showArch = true) {
  if (!showArch) {
    return {
      top: { x: inner.x, y: inner.y, w: inner.w, h: 0 },
      bot: { x: inner.x, y: inner.y, w: inner.w, h: inner.h }
    };
  }
  const gap = inner.h < 220 ? 6 : 10;
  const avail = Math.max(80, inner.h - gap);
  const topFrac = inner.w < 480 ? 0.46 : 0.43;
  const topH = Math.floor(avail * topFrac);
  const botH = Math.max(40, avail - topH);
  return {
    top: { x: inner.x, y: inner.y, w: inner.w, h: topH },
    bot: { x: inner.x, y: inner.y + topH + gap, w: inner.w, h: botH }
  };
}

function makeBotMapper(bot: { x: number; y: number; w: number; h: number }) {
  const padX = 10;
  const topPad = 24;
  const botPad = 8;
  const availW = Math.max(40, bot.w - padX * 2);
  const availH = Math.max(40, bot.h - topPad - botPad);

  const spanX = ARENA_X_MAX - ARENA_X_MIN;
  const spanY = ARENA_Y_MAX - ARENA_Y_MIN;
  const scale = Math.min(availW / spanX, availH / spanY);
  const drawnW = spanX * scale;
  const drawnH = spanY * scale;
  const ox = bot.x + (bot.w - drawnW) * 0.5;
  const oy = bot.y + topPad + (availH - drawnH) * 0.5;

  const toPx = (wx: number, wy: number): [number, number] => [
    ox + (wx - ARENA_X_MIN) * scale,
    oy + (ARENA_Y_MAX - wy) * scale
  ];
  const toWorld = (px: number, py: number): Vec2 => [
    clamp(ARENA_X_MIN + (px - ox) / scale, 0.4, 9.6),
    clamp(ARENA_Y_MAX - (py - oy) / scale, 0.4, 5.1)
  ];

  return { toPx, toWorld, scale, rect: { x: ox, y: oy, w: drawnW, h: drawnH } };
}

function drawSignalPulse(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  phase: number,
  color: string
) {
  const px = x1 + (x2 - x1) * phase;
  const py = y1 + (y2 - y1) * phase;
  ctx.save();
  ctx.beginPath();
  ctx.arc(px, py, 3.6, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.restore();
}

function drawArchBox(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  title: string,
  sub: string,
  accent: string,
  opts: { dashed?: boolean; fill?: string } = {}
) {
  drawRoundedBox(ctx, x, y, w, h, 8, {
    fill: opts.fill ?? "#ffffff",
    stroke: accent,
    lineWidth: 1.5,
    dash: opts.dashed ? [4, 3] : undefined
  });
  ctx.save();
  const titleFs = w < 105 || h < 30 ? 9 : 10;
  const subFs = w < 105 || h < 30 ? 8 : 9;
  const maxTextW = Math.max(24, w - 8);
  ctx.font = `700 ${titleFs}px Inter, ui-sans-serif, system-ui, sans-serif`;
  ctx.fillStyle = PALETTE.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(title, x + w * 0.5, y + h * 0.35, maxTextW);

  ctx.font = `500 ${subFs}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.fillStyle = accent;
  ctx.fillText(sub, x + w * 0.5, y + h * 0.70, maxTextW);
  ctx.restore();
}

const Lab43Inspector: React.FC<LabInspectorProps<Lab43Sim>> = ({ params }) => {
  const family = (String(params.family ?? "jepa") as WorldModelFamily);
  const noiseLevel = Number(params.noiseLevel ?? 0.45);
  const horizon = Number(params.horizon ?? 10);
  const disableEma = Boolean(params.disableEma ?? false);

  const cur = evaluateWorldModelMetrics({ family, noiseLevel, horizon, disableEma });
  const rssm = evaluateWorldModelMetrics({ family: "rssm", noiseLevel, horizon, disableEma: false });
  const video = evaluateWorldModelMetrics({ family: "video", noiseLevel, horizon, disableEma: false });
  const jepa = evaluateWorldModelMetrics({ family: "jepa", noiseLevel, horizon, disableEma });

  const w = 280;
  const h = 148;
  const padL = 82;
  const padR = 46;
  const barW = w - padL - padR;

  const rows = [
    {
      label: "Pixel Waste",
      val: cur.aleatoricPixelWaste,
      max: 100,
      unit: "%",
      color: cur.aleatoricPixelWaste > 40 ? PALETTE.orange : PALETTE.green
    },
    {
      label: "State Error",
      val: cur.physicalStateError,
      max: 1.8,
      unit: "m",
      color: cur.physicalStateError > 0.5 ? PALETTE.red : PALETTE.blue
    },
    {
      label: "Latent Var(s)",
      val: cur.latentVariance,
      max: 1.0,
      unit: "",
      color: cur.collapsed ? PALETTE.red : PALETTE.purple
    },
    {
      label: "MPC Latency",
      val: cur.planningLatencyMs,
      max: 360,
      unit: "ms",
      color: cur.planningLatencyMs > 120 ? PALETTE.amber : PALETTE.green
    }
  ];

  return React.createElement(
    "div",
    { className: "pe-inspector-body" },
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${w} ${h}`,
        style: { width: "100%", height: "auto", display: "block" }
      },
      React.createElement(
        "text",
        { x: 2, y: 12, fontSize: 8.5, fill: PALETTE.sub, fontWeight: 600 },
        `Active Model Diagnostics (${family.toUpperCase()})`
      ),
      ...rows.map((r, idx) => {
        const y = 24 + idx * 24;
        const fillW = clamp(r.val / r.max, 0, 1) * barW;
        return React.createElement(
          "g",
          { key: r.label },
          React.createElement(
            "text",
            { x: 2, y: y + 10, fontSize: 9, fill: PALETTE.ink, fontWeight: 600 },
            r.label
          ),
          React.createElement("rect", {
            x: padL,
            y: y + 2,
            width: barW,
            height: 11,
            rx: 4,
            fill: "#f1f5f9",
            stroke: PALETTE.line
          }),
          React.createElement("rect", {
            x: padL,
            y: y + 2,
            width: r.val <= 0 ? 0 : Math.max(3, fillW),
            height: 11,
            rx: 4,
            fill: r.color
          }),
          React.createElement(
            "text",
            {
              x: w - 2,
              y: y + 10,
              fontSize: 8.5,
              fill: PALETTE.ink,
              textAnchor: "end",
              fontFamily: "ui-monospace, monospace"
            },
            `${r.val.toFixed(r.unit === "m" || r.unit === "" ? 2 : 0)}${r.unit}`
          )
        );
      }),
      React.createElement(
        "text",
        { x: 2, y: 132, fontSize: 8, fill: PALETTE.sub, fontFamily: "ui-monospace, monospace" },
        `Err: RSSM ${rssm.physicalStateError.toFixed(2)}m · Video ${video.physicalStateError.toFixed(2)}m · JEPA ${jepa.physicalStateError.toFixed(2)}m`
      ),
      React.createElement(
        "text",
        {
          x: 2,
          y: 144,
          fontSize: 8,
          fill: cur.collapsed ? PALETTE.red : PALETTE.green,
          fontWeight: 700
        },
        cur.collapsed
          ? "COLLAPSE ALERT: var(s) -> 0 without EMA stop-grad"
          : `Healthy Latent Space · Latency ${cur.planningLatencyMs.toFixed(0)} ms`
      )
    )
  );
};

export const lab43WorldModelsJepa: LabDefinition<Lab43Sim> = {
  slug: "world-models-jepa-mpc",
  code: "4.3",
  pillarId: "pillar4",
  previewKind: "jepa",
  title: "World Models: RSSM & Video vs V-JEPA 2.1",
  shortTitle: "World Models & JEPA",
  subtitle: "Why pixel decoders burn capacity on stochastic noise, how V-JEPA 2.1 plans in latent space, and EMA collapse.",
  tags: ["ML Architecture", "Robotics", "Foundational", "2026 Frontier"],
  controlsSummary: "Switch World Model family; tune aleatoric noise & horizon; toggle EMA stop-grad; drag Start, Obstacle, or Goal.",
  landmarkPapers: ["ha2018", "hafner2023dreamerv3", "bruce2024genie", "lecun2022jepa", "vjepa2_2025", "vjepa21_2026", "dinowm2024", "cosmos3_2026", "wayvegaia"],
  hasTransport: true,
  defaultParams: {
    family: "jepa",
    planner: "cem",
    noiseLevel: 0.45,
    horizon: 10,
    disableEma: false
  },
  controls: [
    {
      kind: "segment",
      key: "family",
      label: "World Model Family",
      options: [
        { value: "rssm", label: "DreamerV3 RSSM" },
        { value: "video", label: "Video (GAIA/Cosmos)" },
        { value: "jepa", label: "V-JEPA 2.1" }
      ]
    },
    {
      kind: "segment",
      key: "planner",
      label: "Latent MPC Planner",
      options: [
        { value: "cem", label: "iCEM (Elites)" },
        { value: "mppi", label: "MPPI (Softmax)" }
      ]
    },
    {
      kind: "slider",
      key: "noiseLevel",
      label: "Aleatoric Noise (σ_leaf)",
      min: 0,
      max: 1,
      step: 0.05
    },
    {
      kind: "slider",
      key: "horizon",
      label: "MPC Horizon (H)",
      min: 4,
      max: 16,
      step: 1,
      unit: "steps",
      format: (v) => `${Math.round(v)}`
    },
    {
      kind: "toggle",
      key: "disableEma",
      label: "Disable EMA / Stop-Grad",
      onLabel: "Off → Collapse!",
      offLabel: "EMA Active",
      visibleWhen: (p) => String(p.family ?? "jepa") === "jepa"
    }
  ],
  presets: [
    {
      id: "vjepa-clean",
      label: "V-JEPA 2.1 Latent MPC",
      description: "No pixel decoder + EMA target encoder keeps physical error low under noisy leaves.",
      params: { family: "jepa", planner: "cem", noiseLevel: 0.70, horizon: 12, disableEma: false }
    },
    {
      id: "rssm-noise",
      label: "DreamerV3 Under Noise",
      description: "Pixel reconstruction decoder wastes latent capacity on unpredictable background clutter.",
      params: { family: "rssm", planner: "cem", noiseLevel: 0.80, horizon: 10, disableEma: false }
    },
    {
      id: "jepa-collapse",
      label: "Representation Collapse!",
      description: "Disable EMA/stop-grad on V-JEPA 2.1: var(s) -> 0 and CEM planner goes blind.",
      params: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: true }
    }
  ],
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "World Models",
      title: "Predicting What Matters Without Memorizing Wind-Blown Leaves",
      body: "Imagine catching a ball in front of wind-blown trees: tracking the rigid blue ball is easy, whereas predicting every fluttering orange leaf pixel is impossible. A **world model** is a robot's internal simulator predicting what happens next from its current view plus a candidate action. On screen right now, the top block diagram sits above the noisy `RAW INPUT x_t` patch and the **Latent Bottleneck Capacity Split** bar (`Signal` vs `Waste`, with `SNR` measuring useful signal share over clutter).",
      callout: "Orange dots in RAW INPUT represent unpredictable leaves; the orange Waste bar shows capacity lost predicting them.",
      presetPatch: {
        family: "rssm",
        planner: "cem",
        noiseLevel: 0.72,
        horizon: 10,
        disableEma: false
      },
      visibleLayers: ["arch"],
      focusHandles: [],
      hudIndices: [5, 2],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-rssm-vs-video",
      kicker: "Pixel-Space Models",
      title: "DreamerV3 RSSM, Video Diffusion, and Aleatoric Pixel Waste",
      body: "DreamerV3's **Recurrent State-Space Model (`RSSM`)** splits memory into a deterministic vector `h_t` and a discrete categorical slot `z_t` (`Cat`), scored by `ELBO` (accuracy of predicted RGB pixels minus latent compactness). Because wind-blown leaves carry **aleatoric noise `σ_leaf`** (inherently unpredictable randomness), rebuilding raw pixels dumps capacity into the orange `Waste` bar! Full **Video World Models** (`GAIA` / `Cosmos 3`, running a `DiT` diffusion transformer for `NFE = 25` denoising passes with `Cross-Attention`) render sharp frames, yet take `>250 ms` per step, far too slow for live control.",
      callout: "Reconstructing RGB pixels wastes latent capacity on unpredictable leaves or slows MPC down with multi-step denoising.",
      presetPatch: {
        family: "rssm",
        planner: "cem",
        noiseLevel: 0.78,
        horizon: 10,
        disableEma: false
      },
      visibleLayers: ["arch"],
      focusHandles: [],
      hudIndices: [5, 4, 2],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-jepa",
      kicker: "Latent Prediction",
      title: "V-JEPA 2.1: Dropping the Pixel Decoder Completely",
      body: "Instead of predicting pixels, **`V-JEPA 2.1`** crosses out the pixel decoder (`NO DECODER`) and trains a predictor `P_φ` directly in a compact **latent embedding `s_t`** (an abstract numerical summary produced by encoder `E_θ`). Because random leaf flutter cannot be predicted from ball motion, the encoder naturally ignores background texture and keeps high **`SNR`** (Signal-to-Noise Ratio) with sub-15 ms rollout speed.",
      callout: "Skipping the pixel decoder drops Pixel Waste toward 0% and keeps physical state error tiny even under heavy clutter.",
      presetPatch: {
        family: "jepa",
        planner: "cem",
        noiseLevel: 0.75,
        horizon: 10,
        disableEma: false
      },
      visibleLayers: ["arch"],
      focusHandles: [],
      hudIndices: [0, 2, 5],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-4-collapse",
      kicker: "Collapse Trap",
      title: "Representation Collapse: The Constant-Vector Shortcut",
      body: "Throwing away the pixel anchor invites one sneaky shortcut called **representation collapse**. If the online encoder `E_θ` both predicts `s_{t+1}` and invents the target vector for the next frame, setting `E_θ(x) = [0, 0, ...]` for every image satisfies zero prediction loss instantly! As shown in the red `COLLAPSED` state on screen, all spatial distinctions vanish (`var(s) -> 0`), blinding the robot to both goal and obstacles.",
      callout: "When latent variance var(s) collapses to zero, every observation looks identical and planning fails completely.",
      presetPatch: {
        family: "jepa",
        planner: "cem",
        noiseLevel: 0.45,
        horizon: 10,
        disableEma: true
      },
      visibleLayers: ["arch"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-5-ema-sg",
      kicker: "Asymmetric Targets",
      title: "Stop-Gradient and EMA Momentum Stabilize Latent Space",
      body: "JEPA defeats collapse using two simple mechanisms together on the purple target branch (`EMA E_θ̄ (sg)`). First, **stop-gradient (`sg`)** blocks backpropagation into the target encoder so target vectors cannot slide down to meet the predictor. Second, **Exponential Moving Average (`EMA`)** updates target weights slowly via `θ̄ <- τ θ̄ + (1 − τ) θ` (with momentum `τ ≈ 0.996`), providing a steady anchor so embeddings retain rich variance (`var(s) > 0`).",
      callout: "Purple EMA + stop-gradient gives the predictor a slowly moving target anchor without needing pixel reconstruction.",
      presetPatch: {
        family: "jepa",
        planner: "cem",
        noiseLevel: 0.45,
        horizon: 10,
        disableEma: false
      },
      visibleLayers: ["arch"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-6-mpc",
      kicker: "Latent Planning",
      title: "Imagining Obstacle Detours With iCEM and MPPI MPC",
      body: "Now switch to the bottom planning arena! Because latent rollouts run in milliseconds, **Model Predictive Control (`MPC`)** imagines `K = 36` candidate action sequences over lookahead **horizon `H`** (gray exploratory lines), scores goal distance (`S_k`) plus obstacle penalty, executes step 1, and replans. **`iCEM`** iteratively refits sampling around the blue top-k **elites**; **`MPPI`** takes a `softmax`-weighted average (`exp(-S_k / λ)`, where `λ` sets sharpness) over all candidates.",
      callout: "Fast latent rollouts let MPC discover smooth green obstacle detours from scratch every control tick.",
      presetPatch: {
        family: "jepa",
        planner: "cem",
        noiseLevel: 0.45,
        horizon: 12,
        disableEma: false
      },
      visibleLayers: ["arena", "rollouts"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.56 }
    }
  ],
  steps: [
    {
      id: "rssm-pixel-waste",
      title: "DreamerV3 RSSM & Aleatoric Pixel Waste",
      body: "We open by testing why pixel-decoding world models struggle in cluttered scenes. Inside `RAW INPUT x_t`, the blue dot is the controllable agent while orange dots are unpredictable leaves (`σ_leaf`). DreamerV3 `RSSM` reconstructs every RGB pixel via `ELBO`, so raising **Aleatoric Noise (σ_leaf)** past `0.70` drives the orange `Waste` bar upward and drops useful `SNR`.",
      tryPrompt:
        "Raise **Aleatoric Noise (σ_leaf)** from `0.25` to `≥ 0.70` and watch **Pixel Waste** surge past `60%`.",
      presetPatch: {
        family: "rssm",
        planner: "cem",
        noiseLevel: 0.25,
        horizon: 10,
        disableEma: false
      },
      visibleControls: ["noiseLevel", "family"],
      visibleLayers: ["arch"],
      focusHandles: [],
      hudIndices: [0, 5, 2],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Raise Aleatoric Noise (σ_leaf) to ≥ 0.70 to expose RSSM pixel capacity waste",
        check: (_sim, params) => Number(params.noiseLevel ?? 0.25) >= 0.7,
        progressText: (_sim, params) => {
          const n = Number(params.noiseLevel ?? 0.25);
          const m = evaluateWorldModelMetrics({
            family: String(params.family ?? "rssm") as WorldModelFamily,
            noiseLevel: n,
            horizon: Number(params.horizon ?? 10),
            disableEma: Boolean(params.disableEma)
          });
          return `σ_leaf = ${n.toFixed(2)} / 0.70 · Pixel Waste ${m.aleatoricPixelWaste.toFixed(0)}%`;
        },
        insight:
          "Pixel decoders allocate finite latent capacity to unpredictable background texture instead of controllable physical state."
      },
      takeaway:
        "Pixel-reconstruction world models waste latent capacity modeling unpredictable background noise instead of task-relevant dynamics.",
      whyExplanation:
        "Raising leaf clutter drove the pixel-waste bar sharply upward and increased physical state error. This shows that models forced to reconstruct raw RGB images spend scarce latent memory on unpredictable background textures instead of tracking the object's true position.",
      formalization: {
        label: "RSSM Pixel Reconstruction Bottleneck",
        formula:
          "h_t = f_\\theta(h_{t-1}, z_{t-1}, a_{t-1}), \\qquad \\hat{x}_t = \\operatorname{Dec}_\\theta(h_t, z_t)",
        note: "Allocating latent bits proportionally to pixel variance $E_{\\text{dist}} / (E_{\\text{sig}} + E_{\\text{dist}})$ lowers physical state SNR [@ha2018; @hafner2023dreamerv3].",
        citations: ["ha2018", "hafner2023dreamerv3"]
      }
    },
    {
      id: "vjepa-invariance",
      title: "V-JEPA 2.1: Latent Prediction Without Pixels",
      bridgePages: [
        {
          id: "bridge-rssm-to-jepa",
          kicker: "Concept Bridge",
          title: "From Pixel Decoders to Video Diffusion vs Latent Prediction",
          body: "Step 1 showed DreamerV3 RSSM wasting latent capacity on random leaf clutter. Switching to Video World Models (GAIA / Cosmos 3) uses a Diffusion Transformer (DiT) with 25 denoising steps (NFE=25) for photorealistic video, yet takes >250 ms per planning step. V-JEPA 2.1 removes RGB decoding completely, predicting abstract embeddings in <15 ms while filtering out unpredictable texture.",
          callout: "Switch World Model Family on the next step to compare RSSM, Video (GAIA/Cosmos), and V-JEPA 2.1 directly.",
          presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.75, horizon: 12, disableEma: false },
          visibleLayers: ["arch", "arena"],
          focusHandles: [],
          hudIndices: [0, 2, 4, 5],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "To stop wasting capacity on fluttering leaves and skip slow multi-step video diffusion, `V-JEPA 2.1` drops the pixel decoder completely (`NO DECODER`) and predicts abstract embeddings in latent space. Even at `σ_leaf = 0.75`, the green trajectory curves cleanly around the obstacle. Toggle **World Model Family** to compare `DreamerV3 RSSM`, `Video (GAIA/Cosmos)`, and `V-JEPA 2.1`.",
      tryPrompt:
        "Keep **Aleatoric Noise** high (`0.75`) or toggle **World Model Family** to compare error and latency, then answer the Concept Check.",
      presetPatch: {
        family: "jepa",
        planner: "cem",
        noiseLevel: 0.75,
        horizon: 12,
        disableEma: false
      },
      visibleControls: ["family", "noiseLevel"],
      visibleLayers: ["arch", "arena"],
      focusHandles: ["obstacle", "goal"],
      hudIndices: [0, 2, 4, 5],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "Why does V-JEPA 2.1 keep state error low under heavy wind-blown leaf noise?",
        options: [
          "It uses a deeper RGB diffusion decoder to denoise every individual leaf.",
          "It drops pixel reconstruction and predicts only predictable latent features.",
          "It disables action conditioning during MPC trajectory rollouts.",
          "It averages consecutive video frames until moving objects vanish."
        ],
        correctIndex: 1,
        hint: "Check the crossed-out NO DECODER box in the top diagram and compare Pixel Waste between RSSM and V-JEPA 2.1.",
        explanation:
          "Because V-JEPA 2.1 predicts in representation space without reconstructing raw RGB pixels, unpredictable background variations are filtered out [@vjepa21_2026]."
      },
      takeaway:
        "Predicting in representation space without a pixel decoder makes V-JEPA 2.1 invariant to unpredictable visual clutter.",
      whyExplanation:
        "Dropping the pixel decoder lets V-JEPA 2.1 ignore flickering leaves and retain clean spatial state features even under heavy visual noise. That invariance keeps model-predictive control both accurate and fast enough for real-time robot feedback loops.",
      formalization: {
        label: "Decoder-Free Latent Prediction",
        formula:
          "\\hat{s}_{t+1} = P_\\phi(E_\\theta(x_t), a_t) \\approx \\operatorname{sg}\\!\\big(E_{\\bar{\\theta}}(x_{t+1})\\big)",
        note: "Dropping RGB decoding keeps latent planning fast ($<15\\,\\text{ms}$) compared to iterative video diffusion [@lecun2022jepa; @dinowm2024; @vjepa21_2026].",
        citations: ["lecun2022jepa", "dinowm2024", "vjepa21_2026"]
      }
    },
    {
      id: "ema-collapse",
      title: "Why EMA & Stop-Gradient Prevent Collapse",
      bridgePages: [
        {
          id: "bridge-jepa-to-ema",
          kicker: "Concept Bridge",
          title: "Closing the Constant-Vector Shortcut With EMA Targets",
          body: "Wait: if you throw away the pixel decoder, what stops online encoder E_θ from cheating by mapping every camera image to the exact same zero vector? Prediction loss ||0 − 0|| would hit zero! JEPA blocks that shortcut by passing target frames through an Exponential Moving Average (EMA) copy E_θ̄ updated slowly via θ̄ ← τ θ̄ + (1 − τ) θ, with stop-gradient (sg) blocking updates into the target branch.",
          callout: "Toggle EMA off next to watch latent variance var(s) crash toward zero and blind the obstacle planner.",
          presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: false },
          visibleLayers: ["arch", "arena"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Step 2 removed the pixel decoder so `V-JEPA 2.1` ignores wind-blown leaves, yet pixel-free world models risk **representation collapse**. Without pixels anchoring targets, an encoder can map every frame to one constant vector (`var(s) -> 0`), hitting zero loss while blinding the planner. Keeping the purple **Exponential Moving Average (`EMA`)** stop-gradient target encoder (`θ̄ <- τ θ̄ + (1 − τ) θ`, slow updates with no backprop) anchors targets so `var(s) > 0`. Toggle **Disable EMA / Stop-Grad** ON to trigger collapse.",
      tryPrompt:
        "Toggle **Disable EMA / Stop-Grad** ON to trigger representation collapse and watch `var(s) → 0`.",
      presetPatch: {
        family: "jepa",
        planner: "cem",
        noiseLevel: 0.45,
        horizon: 10,
        disableEma: false
      },
      visibleControls: ["disableEma"],
      visibleLayers: ["arch", "arena"],
      focusHandles: ["start", "goal"],
      hudIndices: [1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Toggle Disable EMA / Stop-Grad ON to observe representation collapse (var(s) → 0)",
        check: (_sim, params) =>
          String(params.family ?? "jepa") === "jepa" && Boolean(params.disableEma),
        progressText: (_sim, params) => {
          const m = evaluateWorldModelMetrics({
            family: "jepa",
            noiseLevel: Number(params.noiseLevel ?? 0.45),
            horizon: Number(params.horizon ?? 10),
            disableEma: Boolean(params.disableEma)
          });
          return `EMA: ${params.disableEma ? "DISABLED (Collapsed!)" : "Active"} · var(s) = ${m.latentVariance.toFixed(2)}`;
        },
        insight:
          "Without an asymmetric EMA target encoder and stop-gradient, joint latent prediction collapses to a trivial zero-variance constant."
      },
      takeaway:
        "Asymmetric EMA target updates with stop-gradient prevent latent world models from collapsing to a trivial constant.",
      whyExplanation:
        "Disabling the stop-gradient target allowed the encoder to cheat by outputting the exact same constant vector for every frame, driving latent variance to zero and blinding the planner. Keeping an asymmetric target encoder breaks this trivial shortcut so representations stay informative.",
      formalization: {
        label: "Asymmetric EMA Collapse Prevention",
        formula:
          "\\mathcal{L}_{\\text{JEPA}} = \\big\\|P_\\phi(E_\\theta(x_t), a_t) - \\operatorname{sg}\\!\\big(E_{\\bar{\\theta}}(x_{t+1})\\big)\\big\\|_1, \\quad \\bar{\\theta} \\leftarrow \\tau\\bar{\\theta} + (1-\\tau)\\theta",
        note: "Stopping gradients through the EMA target encoder $E_{\\bar{\\theta}}$ breaks the trivial zero-variance equilibrium [@lecun2022jepa; @vjepa2_2025].",
        citations: ["lecun2022jepa", "vjepa2_2025"]
      }
    },
    {
      id: "icem-vs-mppi",
      title: "Zero-Mean Latent iCEM vs MPPI MPC",
      bridgePages: [
        {
          id: "bridge-ema-to-mpc",
          kicker: "Concept Bridge",
          title: "Turning a Fast Latent Predictor Into a Robot Action Planner",
          body: "Once EMA keeps latent space rich, Model Predictive Control (MPC) rolls out 36 action candidates from zero-mean initialization (no pre-scripted detour bias!) over horizon H, scoring goal distance S_k plus obstacle penalty λ_obs. MPPI takes a softmax-weighted average exp(−S_k / λ) over all candidates (where λ sets sharpness), whereas iCEM samples colored temporal noise (smooth correlated nudges across steps rather than jittery frame-by-frame twitching) and refits tightly around the top-k blue elites.",
          callout: "Switch between MPPI's smooth softmax average and iCEM's sharper elite-focused detour around the obstacle.",
          presetPatch: { family: "jepa", planner: "mppi", noiseLevel: 0.45, horizon: 12, disableEma: false },
          visibleLayers: ["arch", "arena", "rollouts"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.64 }
        }
      ],
      body: "Once `EMA` keeps the latent space expressive, we run real-time Model Predictive Control (`MPC`) directly inside those imagined embeddings. Starting from zero-mean random actions with colored temporal noise, the planner samples 36 gray candidate paths around the obstacle and refines top blue elites. Switch between soft-averaged `MPPI` and elite-focused `iCEM` to compare detour sharpness.",
      tryPrompt:
        "Switch **Latent MPC Planner** from **MPPI** to **iCEM (Elites)** (or raise **MPC Horizon** to `≥ 14`) to compare detour sharpness.",
      presetPatch: {
        family: "jepa",
        planner: "mppi",
        noiseLevel: 0.45,
        horizon: 12,
        disableEma: false
      },
      visibleControls: ["planner", "horizon", "family"],
      visibleLayers: ["arch", "arena", "rollouts"],
      focusHandles: ["start", "obstacle", "goal"],
      hudIndices: [3, 1, 2, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.15, nx: 0.50, ny: 0.68 },
      goal: {
        prompt: "Switch Latent MPC Planner to iCEM (Elites) or raise Horizon H ≥ 14",
        check: (_sim, params) =>
          String(params.planner ?? "mppi") === "cem" || Number(params.horizon ?? 12) >= 14,
        progressText: (sim, params) => {
          const planner = String(params.planner ?? "mppi") as LatentPlannerKind;
          const h = Number(params.horizon ?? 12);
          const plan = runLatentCemPlanner({
            start: sim.start,
            goal: sim.goal,
            obstacleCenter: sim.obstacleCenter,
            obstacleRadius: sim.obstacleRadius,
            horizon: h,
            family: String(params.family ?? "jepa") as WorldModelFamily,
            noiseLevel: Number(params.noiseLevel ?? 0.45),
            disableEma: Boolean(params.disableEma),
            planner
          });
          return `Planner: ${planner.toUpperCase()} · H = ${h} · d_opt = ${plan.optimalDist.toFixed(2)} m`;
        },
        insight:
          "iCEM sharpens around top-k elite rollouts with colored noise, whereas MPPI computes an exponential softmax average over all K candidates."
      },
      takeaway:
        "Zero-mean iCEM and MPPI discover obstacle detours directly inside fast JEPA latent rollouts.",
      whyExplanation:
        "Switching between MPPI and iCEM demonstrated how sampling candidate trajectories directly in latent space discovers obstacle-avoiding detours without pre-scripted paths. Longer lookahead horizons and elite refinement tighten the planned curve around obstacles for smoother robotic execution.",
      formalization: {
        label: "Latent Trajectory Optimization (iCEM / MPPI)",
        formula:
          "w_k = \\frac{\\exp(-S_k / \\lambda)}{\\sum_j \\exp(-S_j / \\lambda)}, \\qquad a^*_{0:H-1} = \\arg\\min_a \\sum_{\\tau=0}^{H-1} \\|\\hat{s}_{\\tau+1} - s_{\\text{goal}}\\|_2^2 + \\lambda_{\\text{obs}}",
        note: "Colored Gaussian action sampling explores smooth detours from zero-mean initialization over horizon $H$ [@vjepa21_2026].",
        citations: ["vjepa21_2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab43-q1",
      kicker: "Concept Check",
      title: "Why Pixel Decoders Waste Capacity",
      question:
        "Why does DreamerV3 RSSM experience higher physical state error when wind-blown leaf flutter noise rises sharply?",
      options: [
        "Its pixel decoder spends scarce latent bits reconstructing unpredictable background texture instead of controllable physical state.",
        "Recurrent states cannot accept action inputs when noise is above 0.5.",
        "Background leaves disable the stop-gradient operator inside RSSM.",
        "Pixel reconstruction always runs faster than latent prediction."
      ],
      correctIndex: 0,
      hint: "Compare what pixel MSE rewards inside a cluttered windy scene versus latent prediction.",
      explanation:
        "Because pixel variance is dominated by random distractor texture, reconstructing RGB forces finite latent capacity onto unpredictable details rather than robot dynamics.",
      presetPatch: { family: "rssm", planner: "cem", noiseLevel: 0.75, horizon: 10, disableEma: false },
      visibleLayers: ["arch", "arena"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.44 }
    },
    {
      id: "lab43-q2",
      kicker: "Concept Check",
      title: "What Makes V-JEPA 2.1 Fast for Real-Time Planning",
      question:
        "Compared to pixel-diffusion video world models, what is the main speed advantage of V-JEPA 2.1 during MPC rollouts?",
      options: [
        "It uses a larger RGB decoder trained on twice as many video pixels.",
        "It rolls dynamics forward purely in compact latent embedding space, avoiding expensive iterative pixel decoding.",
        "It replaces MPC planning with fixed constant actions.",
        "It runs only once per episode instead of replanning at each step."
      ],
      correctIndex: 1,
      hint: "Look at the crossed-out NO DECODER box in the top architecture diagram.",
      explanation:
        "Skipping raw pixel reconstruction lets V-JEPA evaluate dozens of latent rollouts in under ~15 ms for closed-loop robotic planning.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.55, horizon: 12, disableEma: false },
      visibleLayers: ["arch", "arena", "rollouts"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab43-q3",
      kicker: "Concept Check",
      title: "Symptom of Latent Representation Collapse",
      question:
        "If you remove the EMA target encoder and stop-gradient from a JEPA world model, what happens to latent prediction loss and state variance var(s)?",
      options: [
        "Prediction loss explodes toward infinity while var(s) doubles.",
        "var(s) rises smoothly because encoders become more expressive.",
        "Loss drops trivially to zero because the encoder outputs a constant vector, collapsing var(s) to zero and blinding the planner.",
        "The robot magically learns exact pixel reconstruction."
      ],
      correctIndex: 2,
      hint: "Ask how an encoder can achieve ||P(E(x_t), a_t) - E(x_{t+1})|| = 0 without learning physics.",
      explanation:
        "Without asymmetric stop-gradient targets, mapping every frame to the same constant vector satisfies zero prediction loss while destroying all task information.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: true },
      visibleLayers: ["arch", "arena"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab43-q4",
      kicker: "Concept Check",
      title: "Comparing iCEM and MPPI Action Selection",
      question:
        "How does iCEM differ from MPPI when updating candidate actions across the 36 latent rollouts?",
      options: [
        "MPPI ignores trajectory costs and selects actions uniformly at random.",
        "iCEM trains a separate pixel decoder on the worst trajectories.",
        "MPPI runs exclusively offline while iCEM requires no world model.",
        "MPPI computes a softmax-weighted average over all K rollouts, whereas iCEM iteratively refits its distribution around the top-k elite paths."
      ],
      correctIndex: 3,
      hint: "Look at the blue elite lines versus the bold executed detour in the bottom arena.",
      explanation:
        "MPPI weights every candidate by exp(-S_k / λ), creating smooth averages, while iCEM focuses sharply onto top-k elites with colored temporal noise.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 12, disableEma: false },
      visibleLayers: ["arch", "arena", "rollouts"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.62 }
    },
    {
      id: "lab43-q5",
      kicker: "Concept Check",
      title: "Role of Momentum Coefficient τ in EMA Updates",
      question:
        "In the JEPA target update θ_bar <- τ * θ_bar + (1 - τ) * θ with τ close to 1 (e.g., 0.996), why is target encoder E_bar updated slowly?",
      options: [
        "A slow-moving target with stop-gradient provides a stable, asymmetric anchor that prevents fast mutual collapse.",
        "Slow updates force the target encoder to forget all historical frames immediately.",
        "Setting τ = 0.996 disables action conditioning in the predictor.",
        "It guarantees the latent predictor reconstructs exact RGB colors."
      ],
      correctIndex: 0,
      hint: "Think about what happens if τ = 0 so the target equals the live online encoder instantly.",
      explanation:
        "High momentum τ keeps the target encoder changing slowly relative to the predictor and online encoder, stabilizing training away from trivial constant solutions.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: false },
      visibleLayers: ["arch", "arena"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-rssm",
      title: "V-M-C & DreamerV3 RSSM Equations",
      category: "theory",
      markdown: "DreamerV3 maintains deterministic recurrent state $h_t$ and stochastic categorical state $z_t$, optimizing a symlog-scaled KL + pixel reconstruction ELBO across imagined rollouts.",
      formula: "h_t = f_\\theta(h_{t-1}, z_{t-1}, a_{t-1}), \\qquad \\hat{x}_t = \\text{Dec}_\\theta(h_t, z_t)",
      citations: ["ha2018", "hafner2023dreamerv3"]
    },
    {
      id: "dd-video-wms",
      title: "Genie, Wayve GAIA & NVIDIA Cosmos 3",
      category: "architecture",
      markdown: "Action-conditioned video world models learn latent action vocabularies (Genie) or physically grounded spatio-temporal diffusion transformers (GAIA-1, Cosmos 3) that act as neural simulators, though multi-step denoising slows closed-loop MPC.",
      formula: "p_\\theta(x_{t+1:t+H} \\mid x_{1:t}, a_{t:t+H-1}) \\approx \\prod_{k} \\text{DiT}_\\theta(\\text{noise}, a)",
      citations: ["bruce2024genie", "wayvegaia", "cosmos3_2026"]
    },
    {
      id: "dd-jepa-mpc",
      title: "JEPA, DINO-WM & V-JEPA 2.1 MPC",
      category: "systems",
      markdown: "V-JEPA 2 / 2.1 and DINO-WM optimize $\\|P_\\phi(E_\\theta(x_t), a_t) - \\operatorname{sg}(E_{\\bar{\\theta}}(x_{t+1}))\\|_1$ with an exponential moving average target encoder $E_{\\bar{\\theta}}$ to prevent collapse, enabling sub-10 ms latent CEM/MPPI trajectory optimization.",
      formula: "a^*_{0:H-1} = \\arg\\min_{a} \\sum_{\\tau=0}^{H-1} \\|\\hat{s}_{\\tau+1} - E_\\theta(x_{\\text{goal}})\\|_2^2 + \\lambda_{\\text{obs}}",
      citations: ["lecun2022jepa", "dinowm2024", "vjepa2_2025", "vjepa21_2026"]
    }
  ],
  initSim: (): Lab43Sim => ({
    start: [1.3, 2.75],
    goal: [8.7, 2.75],
    obstacleCenter: [5.0, 2.75],
    obstacleRadius: 0.90
  }),
  resetSim: (sim) => {
    sim.start = [1.3, 2.75];
    sim.goal = [8.7, 2.75];
    sim.obstacleCenter = [5.0, 2.75];
    sim.obstacleRadius = 0.90;
  },
  stepSim: () => {
    // Signal pulses use state.time directly; CEM is deterministic per frame
  },
  getHud: (sim, params): HudMetric[] => {
    const family = String(params.family ?? "jepa") as WorldModelFamily;
    const plannerKind = String(params.planner ?? "cem") as LatentPlannerKind;
    const noiseLevel = Number(params.noiseLevel ?? 0.45);
    const horizon = Number(params.horizon ?? 10);
    const disableEma = Boolean(params.disableEma ?? false);

    const metrics = evaluateWorldModelMetrics({ family, noiseLevel, horizon, disableEma });
    const plan = runLatentCemPlanner({
      start: sim.start,
      goal: sim.goal,
      obstacleCenter: sim.obstacleCenter,
      obstacleRadius: sim.obstacleRadius,
      horizon,
      family,
      noiseLevel,
      disableEma,
      planner: plannerKind
    });

    return [
      {
        label: "Family",
        value: family === "jepa" ? "V-JEPA 2.1" : family === "rssm" ? "DreamerV3" : "Video WM",
        tone: metrics.collapsed ? "red" : "green"
      },
      {
        label: "var(s)",
        value: metrics.latentVariance.toFixed(2),
        tone: metrics.collapsed ? "red" : "purple"
      },
      {
        label: "State Err",
        value: metrics.physicalStateError.toFixed(2),
        unit: "m",
        tone: metrics.physicalStateError > 0.45 ? "red" : "blue"
      },
      {
        label: `${plannerKind.toUpperCase()} Goal Dist`,
        value: plan.optimalDist.toFixed(2),
        unit: "m",
        tone: plan.collapsed ? "red" : "green"
      },
      {
        label: "Latency",
        value: metrics.planningLatencyMs.toFixed(0),
        unit: "ms",
        tone: metrics.planningLatencyMs > 120 ? "amber" : "blue"
      },
      {
        label: "Pixel Waste",
        value: `${metrics.aleatoricPixelWaste.toFixed(0)}%`,
        tone: metrics.aleatoricPixelWaste > 45 ? "orange" : "green"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    if (!hasLayer(state, "arena")) return [];
    const arena = computeArenaLayout(safe);
    const inner =
      state.sim.lastInner &&
      Math.abs(state.sim.lastInner.fullW - arena.w) < 2 &&
      Math.abs(state.sim.lastInner.fullH - arena.h) < 2
        ? state.sim.lastInner
        : approxArenaInner(arena);
    const showArch = hasLayer(state, "arch");
    const { bot } = splitBands(inner, showArch);
    const { toPx } = makeBotMapper(bot);

    const [sx, sy] = toPx(state.sim.start[0], state.sim.start[1]);
    const [ox, oy] = toPx(state.sim.obstacleCenter[0], state.sim.obstacleCenter[1]);
    const [gx, gy] = toPx(state.sim.goal[0], state.sim.goal[1]);

    const candidates: DragHandle[] = [
      { id: "start", x: sx, y: sy, radius: 8, label: "Start" },
      { id: "obstacle", x: ox, y: oy, radius: 9, label: "Obstacle" },
      { id: "goal", x: gx, y: gy, radius: 8, label: "Goal" }
    ];
    return candidates.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const arena = computeArenaLayout(ctx.safe);
    const inner = sim.lastInner ?? approxArenaInner(arena);
    const showArch = hasLayer({ params: ctx.params } as never, "arch");
    const { bot } = splitBands(inner, showArch);
    const { toWorld } = makeBotMapper(bot);
    const pos = toWorld(ctx.x, ctx.y);

    if (handleId === "start") sim.start = pos;
    else if (handleId === "obstacle") sim.obstacleCenter = pos;
    else if (handleId === "goal") sim.goal = pos;
  },
  draw: (ctx, safe, state) => {
    const showArch = hasLayer(state, "arch");
    const showArena = hasLayer(state, "arena");
    const showRollouts = hasLayer(state, "rollouts");

    const family = String(state.params.family ?? "jepa") as WorldModelFamily;
    const plannerKind = String(state.params.planner ?? "cem") as LatentPlannerKind;
    const noiseLevel = Number(state.params.noiseLevel ?? 0.45);
    const horizon = Number(state.params.horizon ?? 10);
    const disableEma = Boolean(state.params.disableEma ?? false);

    const metrics = evaluateWorldModelMetrics({ family, noiseLevel, horizon, disableEma });
    const plan = runLatentCemPlanner({
      start: state.sim.start,
      goal: state.sim.goal,
      obstacleCenter: state.sim.obstacleCenter,
      obstacleRadius: state.sim.obstacleRadius,
      horizon,
      family,
      noiseLevel,
      disableEma,
      planner: plannerKind
    });

    const arena = computeArenaLayout(safe);
    const inner = drawPanelFrame(
      ctx,
      arena.x,
      arena.y,
      arena.w,
      arena.h,
      showArena && showArch
        ? "World Model Architecture & Latent CEM / MPPI Planner"
        : showArena
        ? "Latent MPC Planning Arena (iCEM / MPPI)"
        : "World Model Information Bottleneck: Pixels vs Latents",
      family === "jepa"
        ? "V-JEPA 2.1: ŝ_{t+1} = P_φ(s_t, a_t) · No Pixel Decoder"
        : family === "rssm"
        ? "DreamerV3 RSSM: (h_t, z_t) -> Pixel Reconstruction"
        : "Video Diffusion (GAIA / Cosmos 3): Spatio-Temporal Token Denoising",
      PALETTE.green
    );
    state.sim.lastInner = inner;

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const bands = splitBands(inner, showArch);
    const top = showArena ? bands.top : { x: inner.x, y: inner.y, w: inner.w, h: inner.h };
    const bot = bands.bot;
    const pulse = (state.time * 0.85) % 1;

    // TOP BAND: Animated Architecture Block Diagram
    if (showArch) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(top.x, top.y, top.w, top.h);
      ctx.clip();

      drawRoundedBox(ctx, top.x, top.y, top.w, top.h, 10, {
        fill: "#f8fafc",
        stroke: metrics.collapsed ? PALETTE.red : PALETTE.line,
        lineWidth: metrics.collapsed ? 1.6 : 1
      });

      const archZoneH = showArena ? top.h : Math.round(top.h * 0.46);
      const twoByTwo = top.w < 480;
      const bw = twoByTwo
        ? Math.max(60, (top.w - 36) / 2)
        : Math.min(118, Math.max(58, (top.w - 84) / 4.2));
      const bh = twoByTwo
        ? clamp(Math.floor((archZoneH - 34) / 2), 22, 36)
        : Math.min(46, Math.max(26, archZoneH * 0.36));
      const rowGap = twoByTwo ? (archZoneH < 105 ? 6 : 10) : 10;
      const row1Y = top.y + (twoByTwo ? 6 : 14);
      const row2Y = top.y + archZoneH - bh - (twoByTwo ? 6 : 10);
      const gap4 = Math.max(8, (top.w - 32 - bw * 4) / 3);
      const bPos = (idx: number): { x: number; y: number } => {
        if (twoByTwo) {
          const col = idx % 2;
          const row = Math.floor(idx / 2);
          return {
            x: top.x + 12 + col * (bw + 12),
            y: row === 0 ? row1Y : row1Y + bh + rowGap
          };
        }
        return { x: top.x + 16 + idx * (bw + gap4), y: row1Y };
      };
      const connectBoxes = (a: { x: number; y: number }, b: { x: number; y: number }, color: string, withPulse = true) => {
        const sameRow = Math.abs(a.y - b.y) < 4;
        const xStart = sameRow ? a.x + bw : a.x + bw * 0.5;
        const yStart = sameRow ? a.y + bh * 0.5 : a.y + bh;
        const xEnd = sameRow ? b.x : b.x + bw * 0.5;
        const yEnd = sameRow ? b.y + bh * 0.5 : b.y;
        drawArrow(ctx, xStart, yStart, xEnd, yEnd, { color });
        if (withPulse) {
          drawSignalPulse(ctx, xStart, yStart, xEnd, yEnd, pulse, color);
        }
      };

      if (family === "rssm") {
        const [p0, p1, p2, p3] = [0, 1, 2, 3].map(bPos);
        drawArchBox(ctx, p0.x, p0.y, bw, bh, "Obs x_t", "Pixels + Noise", PALETTE.slate);
        drawArchBox(ctx, p1.x, p1.y, bw, bh, "Encoder", "CNN / ViT", PALETTE.blue);
        drawArchBox(ctx, p2.x, p2.y, bw, bh, "RSSM State", "h_t, z_t (Cat)", PALETTE.purple);
        drawArchBox(ctx, p3.x, p3.y, bw, bh, "Pixel Decoder", "x̂_{t+1} ELBO", PALETTE.orange);

        connectBoxes(p0, p1, PALETTE.blue);
        connectBoxes(p1, p2, PALETTE.purple);
        connectBoxes(p2, p3, PALETTE.orange);

        if (!twoByTwo) {
          drawArchBox(ctx, p2.x, row2Y, bw, bh * 0.86, "Action a_t", "Imagined Rollout", PALETTE.green);
          drawArrow(ctx, p2.x + bw * 0.5, row2Y, p2.x + bw * 0.5, p2.y + bh, { color: PALETTE.green });
        }

        drawBadge(
          ctx,
          noiseLevel > 0.35
            ? `PIXEL WASTE ${metrics.aleatoricPixelWaste.toFixed(0)}% ON NOISE`
            : "RECONSTRUCTS RAW PIXELS",
          twoByTwo ? top.x + top.w * 0.5 : p0.x + bw * 1.1,
          twoByTwo ? top.y + archZoneH - 10 : row2Y + bh * 0.43,
          noiseLevel > 0.35 ? PALETTE.orange : PALETTE.sub,
          { bounds: top }
        );
      } else if (family === "video") {
        const [p0, p1, p2, p3] = [0, 1, 2, 3].map(bPos);
        drawArchBox(ctx, p0.x, p0.y, bw, bh, "Video Tokens", "Patchify x_{1:t}", PALETTE.slate);
        drawArchBox(ctx, p1.x, p1.y, bw, bh, "DiT Backbone", "3D Attn (NFE=25)", PALETTE.amber);
        drawArchBox(ctx, p2.x, p2.y, bw, bh, "Denoise Loop", "GAIA / Cosmos 3", PALETTE.orange);
        drawArchBox(ctx, p3.x, p3.y, bw, bh, "RGB Frames", "x̂_{t+1:t+H}", PALETTE.red);

        connectBoxes(p0, p1, PALETTE.amber, false);
        connectBoxes(p1, p2, PALETTE.orange);
        connectBoxes(p2, p3, PALETTE.red);

        if (!twoByTwo) {
          drawArchBox(ctx, p1.x, row2Y, bw, bh * 0.86, "Action Cond a_t", "Cross-Attention", PALETTE.blue);
          drawArrow(ctx, p1.x + bw * 0.5, row2Y, p1.x + bw * 0.5, p1.y + bh, { color: PALETTE.blue });
        }

        drawBadge(
          ctx,
          `HIGH MPC LATENCY · ${metrics.planningLatencyMs.toFixed(0)} ms`,
          twoByTwo ? top.x + top.w * 0.5 : p2.x + bw * 0.9,
          twoByTwo ? top.y + archZoneH - 10 : row2Y + bh * 0.43,
          PALETTE.amber,
          { bounds: top }
        );
      } else {
        const [p0, p1, p2, p3] = [0, 1, 2, 3].map(bPos);
        drawArchBox(ctx, p0.x, p0.y, bw, bh, "Obs x_t", "Context Frames", PALETTE.slate);
        drawArchBox(ctx, p1.x, p1.y, bw, bh, "Encoder E_θ", "ViT / DINO", PALETTE.blue);
        drawArchBox(
          ctx,
          p2.x,
          p2.y,
          bw,
          bh,
          metrics.collapsed ? "COLLAPSED s_t!" : "Latent s_t",
          metrics.collapsed ? "var(s) -> 0" : "Predictor P_φ",
          metrics.collapsed ? PALETTE.red : PALETTE.green,
          { fill: metrics.collapsed ? "rgba(254, 226, 226, 0.95)" : "#ffffff" }
        );
        drawArchBox(
          ctx,
          p3.x,
          p3.y,
          bw,
          bh,
          "NO DECODER",
          "Pixels Ignored ✓",
          PALETTE.mute,
          { dashed: true, fill: "#f1f5f9" }
        );

        ctx.save();
        ctx.strokeStyle = "rgba(227, 73, 72, 0.45)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(p3.x + 8, p3.y + 8);
        ctx.lineTo(p3.x + bw - 8, p3.y + bh - 8);
        ctx.stroke();
        ctx.restore();

        connectBoxes(p0, p1, PALETTE.blue);
        connectBoxes(p1, p2, PALETTE.green);

        if (!twoByTwo) {
          drawArchBox(ctx, p1.x, row2Y, bw, bh * 0.86, "Action a_t", "CEM Rollout", PALETTE.orange);
          drawArrow(ctx, p1.x + bw * 0.8, row2Y, p2.x + bw * 0.25, p2.y + bh, { color: PALETTE.orange });

          const emaColor = metrics.collapsed ? PALETTE.red : PALETTE.purple;
          drawArchBox(
            ctx,
            p2.x,
            row2Y,
            bw,
            bh * 0.86,
            metrics.collapsed ? "EMA DISABLED!" : "EMA E_θ̄ (sg)",
            metrics.collapsed ? "COLLAPSE!" : "Stop-Gradient",
            emaColor,
            { dashed: metrics.collapsed, fill: metrics.collapsed ? "rgba(254, 226, 226, 0.9)" : "#ffffff" }
          );
          drawArrow(ctx, p2.x + bw * 0.5, row2Y, p2.x + bw * 0.5, p2.y + bh, {
            color: emaColor,
            dash: metrics.collapsed ? [3, 3] : undefined
          });
          if (!metrics.collapsed) {
            drawSignalPulse(ctx, p2.x + bw * 0.5, row2Y, p2.x + bw * 0.5, p2.y + bh, pulse, PALETTE.purple);
          }
        }

        if (metrics.collapsed) {
          drawBadge(
            ctx,
            "COLLAPSE! var(s) -> 0",
            twoByTwo ? top.x + top.w * 0.5 : p3.x + bw * 0.5,
            twoByTwo ? top.y + archZoneH - 10 : row2Y + bh * 0.43,
            PALETTE.red,
            { bounds: top }
          );
        } else {
          drawBadge(
            ctx,
            "INVARIANT LATENT MPC",
            twoByTwo ? top.x + top.w * 0.5 : p3.x + bw * 0.5,
            twoByTwo ? top.y + archZoneH - 10 : row2Y + bh * 0.43,
            PALETTE.green,
            { bounds: top }
          );
        }
      }

      if (!showArena) {
        const subY = top.y + archZoneH + 6;
        const subH = Math.max(48, top.h - archZoneH - 12);
        const subX = top.x + 12;
        const subW = Math.max(80, top.w - 24);
        drawRoundedBox(ctx, subX, subY, subW, subH, 10, {
          fill: "#ffffff",
          stroke: PALETTE.line,
          lineWidth: 1.1
        });

        const stackSub = subW < 420;
        const obsW = stackSub ? Math.max(60, subW - 20) : Math.min(200, Math.round(subW * 0.36));
        const obsX = subX + 10;
        const obsY = subY + 8;
        const obsH = stackSub
          ? Math.max(24, Math.floor((subH - 22) * 0.48))
          : Math.max(32, subH - 16);
        drawRoundedBox(ctx, obsX, obsY, obsW, obsH, 8, {
          fill: "#f1f5f9",
          stroke: PALETTE.line,
          lineWidth: 1
        });
        ctx.save();
        const numLeaves = Math.round(noiseLevel * 44);
        for (let i = 0; i < numLeaves; i++) {
          const lx = obsX + 8 + ((Math.sin(i * 19.3 + state.time * 2.1) * 0.5 + 0.5) * (obsW - 16));
          const ly = obsY + 18 + ((Math.cos(i * 31.7 + state.time * 1.8) * 0.5 + 0.5) * Math.max(8, obsH - 24));
          ctx.fillStyle = "rgba(235, 104, 52, 0.55)";
          ctx.beginPath();
          ctx.arc(lx, ly, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(obsX + obsW * 0.5, obsY + obsH * 0.62, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(`RAW INPUT x_t (σ_leaf=${noiseLevel.toFixed(2)})`, obsX + 8, obsY + 11, Math.max(40, obsW - 16));
        ctx.restore();

        const metX = stackSub ? obsX : obsX + obsW + 18;
        const metY = stackSub ? obsY + obsH + 8 : obsY;
        const metH = stackSub ? Math.max(28, subY + subH - metY - 6) : obsH;
        const metW = stackSub ? obsW : Math.max(80, subX + subW - metX - 12);
        const wastePct = clamp(metrics.aleatoricPixelWaste, 0, 100);
        const sigPct = metrics.collapsed ? 0 : 100 - wastePct;

        ctx.save();
        ctx.font = '700 10px Inter, ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText("Latent Bottleneck Capacity Split", metX, metY + 9, metW);

        const barY = metY + 17;
        const barH = stackSub ? 12 : 18;

        if (metrics.collapsed) {
          drawRoundedBox(ctx, metX, barY, metW, barH, 6, {
            fill: PALETTE.soft,
            stroke: PALETTE.red,
            lineWidth: 1.4
          });
          ctx.fillStyle = "rgba(227, 73, 72, 0.22)";
          ctx.fillRect(metX + 1, barY + 1, Math.max(0, metW - 2), barH - 2);
          ctx.font = '700 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.fillStyle = PALETTE.red;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("COLLAPSED (0% usable signal)", metX + metW * 0.5, barY + barH * 0.5, Math.max(40, metW - 10));
          ctx.textBaseline = "alphabetic";
          ctx.textAlign = "left";
          ctx.fillStyle = PALETTE.slate;
          ctx.fillText("0% usable signal", metX, barY + barH + 11, metW * 0.65);
          ctx.fillStyle = PALETTE.red;
          ctx.textAlign = "right";
          ctx.fillText("var(s) = 0", metX + metW, barY + barH + 11, metW * 0.35);
        } else {
          const sigW = sigPct <= 0 ? 0 : Math.max(4, (sigPct / 100) * metW);
          const wasteW = Math.max(0, metW - sigW);

          drawRoundedBox(ctx, metX, barY, metW, barH, 6, { fill: PALETTE.soft, stroke: PALETTE.line });
          if (sigW > 2) {
            ctx.fillStyle = PALETTE.blue;
            ctx.fillRect(metX + 1, barY + 1, Math.max(0, sigW - 2), barH - 2);
          }
          if (wasteW > 2) {
            ctx.fillStyle = PALETTE.orange;
            ctx.fillRect(metX + sigW, barY + 1, Math.max(0, wasteW - 1), barH - 2);
          }

          ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.fillStyle = PALETTE.blue;
          ctx.fillText(`Signal ${sigPct.toFixed(0)}%`, metX, barY + barH + 11, metW * 0.48);
          ctx.fillStyle = PALETTE.orange;
          ctx.textAlign = "right";
          ctx.fillText(`Waste ${wastePct.toFixed(0)}%`, metX + metW, barY + barH + 11, metW * 0.48);
        }

        if (metH > 50) {
          ctx.textAlign = "left";
          ctx.fillStyle = metrics.physicalStateError > 0.5 ? PALETTE.red : PALETTE.sub;
          ctx.fillText(
            `State Err: ${metrics.physicalStateError.toFixed(2)} m · SNR: ${metrics.subspaceSnr.toFixed(2)}`,
            metX,
            metY + metH - 2,
            metW
          );
        }
        ctx.restore();
      }
      ctx.restore();
    }

    // BOTTOM BAND: Interactive Latent CEM Planning Arena
    if (showArena) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(bot.x, bot.y, bot.w, bot.h);
      ctx.clip();

      drawRoundedBox(ctx, bot.x, bot.y, bot.w, bot.h, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.1
      });

      const { toPx, scale, rect } = makeBotMapper(bot);

      const numFlecks = Math.round(noiseLevel * 38);
      ctx.save();
      for (let i = 0; i < numFlecks; i++) {
        const fx =
          rect.x +
          (((Math.sin(i * 19.3 + state.time * 1.6) * 0.5 + 0.5) * 0.94 + 0.03) * rect.w);
        const fy =
          rect.y +
          (((Math.cos(i * 31.7 + state.time * 1.3) * 0.5 + 0.5) * 0.9 + 0.05) * rect.h);
        ctx.fillStyle =
          family === "jepa" && !metrics.collapsed
            ? "rgba(148, 163, 184, 0.28)"
            : "rgba(235, 104, 52, 0.32)";
        ctx.beginPath();
        ctx.arc(fx, fy, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      const [oxPx, oyPx] = toPx(state.sim.obstacleCenter[0], state.sim.obstacleCenter[1]);
      const obsPxR = state.sim.obstacleRadius * scale;
      ctx.save();
      ctx.beginPath();
      ctx.arc(oxPx, oyPx, obsPxR, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(51, 65, 85, 0.12)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ctx.restore();

      if (showRollouts) {
        for (const c of plan.allCandidates) {
          ctx.save();
          ctx.beginPath();
          c.points.forEach((pt, idx) => {
            const [px, py] = toPx(pt[0], pt[1]);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = "rgba(148, 163, 184, 0.36)";
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.restore();
        }

        for (const e of plan.elites) {
          ctx.save();
          ctx.beginPath();
          e.points.forEach((pt, idx) => {
            const [px, py] = toPx(pt[0], pt[1]);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = metrics.collapsed
            ? "rgba(227, 73, 72, 0.35)"
            : "rgba(42, 120, 214, 0.45)";
          ctx.lineWidth = 1.4;
          ctx.stroke();
          ctx.restore();
        }
      }

      const optColor = metrics.collapsed
        ? PALETTE.red
        : family === "jepa"
        ? PALETTE.green
        : family === "rssm"
        ? PALETTE.blue
        : PALETTE.orange;
      ctx.save();
      ctx.beginPath();
      plan.optimalPlan.points.forEach((pt, idx) => {
        const [px, py] = toPx(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = optColor;
      ctx.lineWidth = 2.8;
      ctx.stroke();

      for (const pt of plan.optimalPlan.points) {
        const [px, py] = toPx(pt[0], pt[1]);
        ctx.fillStyle = optColor;
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      const [gxPx, gyPx] = toPx(state.sim.goal[0], state.sim.goal[1]);
      ctx.save();
      ctx.beginPath();
      ctx.arc(gxPx, gyPx, 14, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(27, 175, 122, 0.4)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.restore();

      drawPillLabel(
        ctx,
        metrics.collapsed
          ? "COLLAPSED PLANNER: BLIND TO GOAL & OBSTACLE"
          : `${plannerKind.toUpperCase()} (K=36, H=${horizon}): d_opt=${plan.optimalDist.toFixed(2)}m vs rand=${plan.randomBaselineDist.toFixed(2)}m`,
        bot.x + bot.w - 10,
        bot.y + 13,
        {
          align: "right",
          color: metrics.collapsed ? PALETTE.red : PALETTE.ink,
          border: metrics.collapsed ? PALETTE.red : PALETTE.line,
          bounds: bot
        }
      );
      ctx.restore();

      const handles = lab43WorldModelsJepa.getHandles!(safe, state);
      for (const h of handles) {
        const accent =
          h.id === "start"
            ? PALETTE.blue
            : h.id === "obstacle"
            ? PALETTE.slate
            : PALETTE.green;
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent,
          labelOffsetY: h.id === "obstacle" ? 20 : -18,
          bounds: bot
        });
      }
    }

    ctx.restore();
  },
  Inspector: Lab43Inspector
};
