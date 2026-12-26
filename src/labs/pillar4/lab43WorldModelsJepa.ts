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
      body: "Imagine trying to catch a tossed blue ball in a park on a windy afternoon. Tracking the smooth arc of the rigid ball is straightforward, whereas predicting the exact pixel location of every fluttering leaf behind it is physically hopeless. A **world model** is a robot's internal forward simulator: given its current camera observation $x_t$ and a candidate action $a_t$, it predicts what the world will look like next so the robot can plan before moving.\n\nLook at the architecture panel on screen right now. Along the top sits a four-stage dataflow diagram showing how raw camera frames pass into an internal memory state and out to a pixel decoder. Beneath it, `RAW INPUT x_t` shows the controllable blue agent surrounded by jittering orange dots representing unpredictable wind-blown leaves. To the right, the **Latent Bottleneck Capacity Split** bar measures what fraction of the model's limited memory tracks useful object motion (blue `Signal`) versus random background flutter (orange `Waste`), summarized by **Signal-to-Noise Ratio**, or `SNR`. Next, we see why predicting raw pixels drains that budget.",
      callout: "Orange dots in RAW INPUT represent unpredictable background clutter, and the orange Waste bar shows how much latent memory a pixel decoder burns on them.",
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
      body: "Slide 1 showed a limited memory bottleneck forced to compete between the controllable blue agent and fluttering orange leaves. Why does a pixel-predicting model struggle so hard here? Wind-blown leaves introduce **aleatoric noise** $\\sigma_{\\text{leaf}}$, meaning inherently unpredictable randomness in the scene that no amount of training data can forecast deterministically. DreamerV3's **Recurrent State-Space Model**, or `RSSM`, stores memory inside a deterministic recurrent vector $h_t$ paired with a discrete categorical code $z_t$ (`Cat`), trained by maximizing an evidence lower bound (`ELBO`) that scores how closely decoded RGB frames $\\hat{x}_{t+1}$ match true camera pixels.\n\nBecause every pixel counts toward reconstruction error, volatile background leaves swallow the majority of `RSSM` latent capacity, swelling the orange `Waste` bar and raising physical state error. Full **Video World Models** such as Wayve `GAIA` and NVIDIA `Cosmos 3` instead run a **Diffusion Transformer** (`DiT`) with action **Cross-Attention** over `NFE = 25` iterative denoising passes to generate sharp video frames. That delivers rich visual fidelity, yet multi-step denoising pushes planning latency past `250 ms` per step, far too slow for nimble real-time robot feedback. Next, we see what happens when we delete the pixel decoder altogether.",
      callout: "Reconstructing RGB pixels forces RSSM to waste capacity on unpredictable clutter and makes iterative video diffusion too slow for tight control loops.",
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
      body: "Slide 2 showed the twin bottlenecks of pixel-space world models: `RSSM` wastes latent bits memorizing random leaves, while multi-step video diffusion runs too slowly for high-rate planning. **Joint Embedding Predictive Architectures** such as `V-JEPA 2.1` take a radically simpler path by crossing out the pixel decoder completely (`NO DECODER` on the top right).\n\nInstead of forecasting raw RGB frames, an encoder $E_\\theta$ compresses each image $x_t$ into a compact **latent embedding** $s_t$, meaning a numerical vector capturing only high-level spatial geometry and object motion. An action-conditioned predictor $P_\\phi(s_t, a_t)$ then forecasts the next embedding $\\hat{s}_{t+1}$ directly inside that abstract space. Because random leaf flutter cannot be predicted from the agent's action, the encoder learns to discard background clutter naturally. Watch the orange `Waste` bar vanish on screen while blue `Signal` and `SNR` jump upward and rollout latency stays under `15 ms`. Next, we uncover a hidden mathematical trap that appears the moment you throw away pixels.",
      callout: "Removing the pixel decoder drops Pixel Waste near 0% and keeps latent rollouts fast enough for millisecond-scale robot planning.",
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
      body: "Slide 3 celebrated dropping the pixel decoder so `V-JEPA 2.1` can ignore noisy leaves. Yet removing raw pixel reconstruction opens a dangerous mathematical loophole called **representation collapse**. When a model predicts pixels, outputting a flat gray square yields huge reconstruction loss, so pixels act as an automatic anchor.\n\nWithout pixels, suppose the same online encoder $E_\\theta$ generates both the input vector $s_t$ and the target vector $s_{t+1}$ that predictor $P_\\phi$ tries to match. Gradient descent immediately discovers a trivial cheat: set $E_\\theta(x) = \\mathbf{0}$ (the exact same constant vector for every image in the world)! That shortcut drives prediction loss $\\|P_\\phi(\\mathbf{0}, a_t) - \\mathbf{0}\\|_1$ straight to zero in seconds. Look at the red `COLLAPSED` alert on screen right now: latent variance $\\operatorname{var}(s)$ crashes to zero, leaving `0%` usable signal so every room, obstacle, and goal looks completely identical. Next, we see how an asymmetric target branch closes this cheat permanently.",
      callout: "Without an anchor, predicting your own encoder output collapses latent variance var(s) to zero, hitting zero loss while blinding the robot.",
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
      body: "Slide 4 revealed why naive latent prediction collapses into a single dead constant vector. How does `V-JEPA 2.1` keep representations richly informative without bringing back an expensive pixel decoder? Look at the purple branch labeled `EMA E_θ̄ (sg)` beneath the latent state box on screen: it pairs two simple safeguards into an asymmetric target encoder.\n\nFirst, **stop-gradient**, written `sg`, blocks backpropagation from flowing into the target encoder $E_{\\bar{\\theta}}$, preventing the target vector from sliding downward to meet the predictor halfway. Second, **Exponential Moving Average**, or `EMA`, updates target weights slowly from the online weights via $\\bar{\\theta} \\leftarrow \\tau \\bar{\\theta} + (1 - \\tau)\\theta$ using a high momentum coefficient $\\tau \\approx 0.996$. Because the target shifts sluggishly, it acts like a steady moving anchor that preserves strong embedding spread ($\\operatorname{var}(s) > 0$) without memorizing random leaves. Next, we see how a robot turns these fast, healthy embeddings into real-time obstacle avoidance.",
      callout: "Purple EMA momentum plus stop-gradient anchors target embeddings so latent variance stays healthy without reconstructing pixels.",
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
      body: "Slides 1 through 5 built a fast, collapse-free latent world model. Now switch to the bottom planning arena to see how a robot turns imagined rollouts into physical actions! **Model Predictive Control**, or `MPC` (also explored in [Lab 0.7](#lab=pid-lqr-mpc-mppi)), imagines `K = 36` candidate action sequences over a lookahead **horizon** $H$ steps into the future, shown as thin gray exploratory curves starting from zero-mean random actions.\n\nEvery candidate rollout receives a total cost $S_k$ combining final latent distance to `Goal` plus an obstacle collision penalty $\\lambda_{\\text{obs}}$. The planner executes only the first best action, observes the new frame, and replans at the next tick. Two sampling strategies stand out: **iCEM** iteratively narrows its search around the best blue **elite** paths using smooth temporally correlated noise, whereas **MPPI** computes a `softmax`-weighted average $\\exp(-S_k / \\lambda)$ across all `K` paths (where temperature $\\lambda$ controls how sharply low-cost paths dominate). Because `V-JEPA 2.1` skips pixel decoding, all `36` rollouts finish in milliseconds. Now you will test every mechanism yourself.",
      callout: "Fast latent rollouts let zero-mean iCEM and MPPI discover smooth green obstacle detours from scratch on every control tick.",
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
      body: "We begin by testing the pixel-reconstruction bottleneck from Slides 1 and 2 directly on DreamerV3 `RSSM`. Right now, background clutter is gentle, so `RAW INPUT x_t` shows only a handful of orange leaves around the controllable blue agent and the blue `Signal` bar still owns most of the latent bottleneck.\n\nBecause `RSSM` trains with a pixel-decoding `ELBO`, every additional fluttering leaf creates unpredictable RGB error that competes directly against the agent's physical coordinates for finite latent bits. Stress-test the pixel decoder by escalating background leaf clutter until unpredictable texture consumes the majority of latent capacity and pushes **Pixel Waste** sharply upward while `SNR` falls.",
      tryPrompt:
        "Escalate the background wind-blown leaf clutter under `DreamerV3 RSSM` until unpredictable texture dominates the latent bottleneck and drives **Pixel Waste** sharply higher.",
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
        prompt: "Push DreamerV3 RSSM into a heavy aleatoric clutter regime where unpredictable leaves waste most of its latent capacity.",
        hint: "Increase the Aleatoric Noise control well into the upper half of its range while watching the orange Waste bar overtake blue Signal.",
        check: (_sim, params) => Number(params.noiseLevel ?? 0.25) >= 0.7,
        progressText: (_sim, params) => {
          const n = Number(params.noiseLevel ?? 0.25);
          const m = evaluateWorldModelMetrics({
            family: String(params.family ?? "rssm") as WorldModelFamily,
            noiseLevel: n,
            horizon: Number(params.horizon ?? 10),
            disableEma: Boolean(params.disableEma)
          });
          return `Clutter σ_leaf = ${n.toFixed(2)} · Pixel Waste ${m.aleatoricPixelWaste.toFixed(0)}% · State Err ${m.physicalStateError.toFixed(2)} m`;
        },
        insight:
          "Pixel decoders allocate scarce latent bits in proportion to raw image variance, starving controllable physical dynamics whenever noisy distractors appear."
      },
      takeaway:
        "Pixel-reconstruction world models waste latent capacity encoding unpredictable background clutter instead of controllable physics.",
      whyExplanation:
        "You just reproduced the classic failure mode of generative pixel-space world models in real-world scenes. Because pixel reconstruction rewards predicting every moving leaf equally alongside the robot, heavy aleatoric noise swamps the latent vector $(h_t, z_t)$, degrading Signal-to-Noise Ratio and inflating physical state prediction error.",
      formalization: {
        label: "RSSM Pixel Reconstruction Bottleneck",
        formula:
          "h_t = f_\\theta(h_{t-1}, z_{t-1}, a_{t-1}), \\qquad \\hat{x}_t = \\operatorname{Dec}_\\theta(h_t, z_t)",
        note: "Allocating latent bits in proportion to raw pixel variance $E_{\\text{dist}} / (E_{\\text{sig}} + E_{\\text{dist}})$ lowers physical state SNR whenever noisy textures dominate.",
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
          body: "Step 1 exposed how DreamerV3 `RSSM` burns latent memory trying to paint unpredictable background leaves. Switching to a full **Video World Model** such as Wayve `GAIA` or NVIDIA `Cosmos 3` improves visual realism using a **Diffusion Transformer** (`DiT`) with `NFE = 25` denoising passes, yet each planning step then takes more than `250 ms` on GPU, making closed-loop robotic replanning sluggish.\n\n**V-JEPA 2.1** resolves both problems at once by deleting the RGB decoder (`NO DECODER`) and predicting compact embeddings $\\hat{s}_{t+1} = P_\\phi(E_\\theta(x_t), a_t)$ directly in latent space. In the next step, both the top architecture diagram and the bottom planning arena appear together so you can compare all three families side by side under heavy clutter.",
          callout: "Compare DreamerV3 RSSM, Video (GAIA/Cosmos), and V-JEPA 2.1 side by side in the next step under heavy background clutter.",
          presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.75, horizon: 12, disableEma: false },
          visibleLayers: ["arch", "arena"],
          focusHandles: [],
          hudIndices: [0, 2, 4, 5],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Notice how both bands now work together under heavy wind-blown clutter. With `V-JEPA 2.1` active, the crossed-out `NO DECODER` box skips RGB generation entirely, keeping **Pixel Waste** near `0%`, **State Err** tiny, and **Latency** under `15 ms` so the bold green trajectory curves smoothly around the circular obstacle to `Goal`.\n\nSwitch across all three **World Model Family** options (`DreamerV3 RSSM`, `Video (GAIA/Cosmos)`, and `V-JEPA 2.1`) and drag the **Obstacle** or **Goal** handles to see how state error, pixel waste, and planning latency trade off across architectures. Once you see why latent-only prediction stays invariant to background flutter, answer the Concept Check below.",
      tryPrompt:
        "Switch across all three **World Model Family** architectures under heavy clutter (and drag **Obstacle** or **Goal**) to compare state error and MPC latency, then answer the Concept Check.",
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
          "A robot navigates outdoors beside blowing trees and flickering water reflections. Why does `V-JEPA 2.1` maintain lower physical state error and much faster MPC latency than both `RSSM` and multi-step `Video` diffusion models?",
        options: [
          "It runs a deeper 50-step RGB diffusion decoder to sharpen every individual leaf before planning.",
          "It discards pixel reconstruction completely and rolls dynamics forward in a compact latent space that filters out unpredictable background texture.",
          "It ignores candidate actions $a_t$ during rollouts so all trajectories move in straight lines.",
          "It averages consecutive video frames together until both the obstacle and the moving agent blur out."
        ],
        correctIndex: 1,
        hint: "Compare the crossed-out NO DECODER block, Pixel Waste percentage, and millisecond Latency across the three families.",
        explanation:
          "Because `V-JEPA 2.1` predicts next-step embeddings directly without decoding raw RGB pixels, unpredictable background clutter is naturally discarded instead of consuming latent capacity, and forward rollouts avoid slow iterative denoising."
      },
      takeaway:
        "Predicting in latent space without a pixel decoder makes V-JEPA 2.1 both clutter-invariant and fast enough for live MPC.",
      whyExplanation:
        "Comparing all three world model families side by side exposed the core architectural tradeoff: pixel reconstruction (`RSSM`) wastes latent memory on noisy backgrounds, multi-step video diffusion (`GAIA`/`Cosmos`) pays heavy denoising latency, while decoder-free latent prediction (`V-JEPA 2.1`) preserves clean controllable state at millisecond speeds.",
      formalization: {
        label: "Decoder-Free Latent Prediction",
        formula:
          "\\hat{s}_{t+1} = P_\\phi(E_\\theta(x_t), a_t) \\approx \\operatorname{sg}\\!\\big(E_{\\bar{\\theta}}(x_{t+1})\\big)",
        note: "Dropping RGB decoding keeps latent planning fast ($<15\\,\\text{ms}$) and invariant to aleatoric pixel clutter compared to iterative video diffusion.",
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
          body: "Step 2 showed how deleting the pixel decoder lets `V-JEPA 2.1` ignore random leaves and plan in milliseconds. Now ask the crucial adversarial question from Slide 4: without raw RGB pixels anchoring the loss, what prevents online encoder $E_\\theta$ from cheating by mapping every camera frame to the exact same zero vector?\n\nIf $E_\\theta(x) = \\mathbf{0}$ everywhere, prediction loss $\\|P_\\phi(\\mathbf{0}, a_t) - \\mathbf{0}\\|_1$ hits zero immediately while destroying all awareness of obstacles and goals. `V-JEPA` closes this loophole with the purple **EMA** target encoder $E_{\\bar{\\theta}}$ updated slowly via $\\bar{\\theta} \\leftarrow \\tau \\bar{\\theta} + (1 - \\tau)\\theta$, protected by **stop-gradient** (`sg`) so targets cannot collapse down to meet the predictor.",
          callout: "Disable the asymmetric EMA anchor next to watch latent variance var(s) collapse to zero and blind the obstacle planner.",
          presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: false },
          visibleLayers: ["arch", "arena"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Right now, the purple `EMA E_θ̄ (sg)` target branch is active, keeping `V-JEPA 2.1`'s latent variance $\\operatorname{var}(s)$ healthy and allowing the green planned curve in the bottom arena to steer cleanly around the obstacle toward `Goal`.\n\nTest what breaks when a self-supervised latent world model loses that asymmetric anchor. Break the stop-gradient target mechanism to trigger **representation collapse**, and observe both the architecture diagram and the bottom planning arena as $\\operatorname{var}(s)$ vanishes and the robot goes completely blind to the obstacle and goal.",
      tryPrompt:
        "Remove the asymmetric target safeguard in `V-JEPA 2.1` to induce **representation collapse**, watching latent variance $\\operatorname{var}(s)$ drop to zero and observing what happens to the planned path.",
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
        prompt: "Trigger latent representation collapse in V-JEPA 2.1 so latent variance var(s) crashes toward zero and blinds the planner.",
        hint: "Turn off the EMA / stop-gradient target branch and watch the latent state box and bottom arena trajectory turn red.",
        check: (_sim, params) =>
          String(params.family ?? "jepa") === "jepa" && Boolean(params.disableEma),
        progressText: (_sim, params) => {
          const m = evaluateWorldModelMetrics({
            family: "jepa",
            noiseLevel: Number(params.noiseLevel ?? 0.45),
            horizon: Number(params.horizon ?? 10),
            disableEma: Boolean(params.disableEma)
          });
          return `EMA anchor: ${params.disableEma ? "Disabled (Collapsed)" : "Active"} · var(s) = ${m.latentVariance.toFixed(2)}`;
        },
        insight:
          "Without an asymmetric EMA target encoder and stop-gradient, decoder-free prediction collapses to a trivial zero-variance constant vector."
      },
      takeaway:
        "Asymmetric EMA target updates paired with stop-gradient prevent decoder-free latent world models from collapsing.",
      whyExplanation:
        "You just demonstrated why self-supervised latent prediction cannot rely on naive symmetric MSE or $L_1$ loss alone. Removing stop-gradient and slow `EMA` momentum lets the encoder satisfy zero prediction error by outputting one identical constant vector for every observation, erasing spatial distinctions ($\\operatorname{var}(s) \\to 0$) so the planner cannot even tell whether it hit the obstacle or reached the goal.",
      formalization: {
        label: "Asymmetric EMA Collapse Prevention",
        formula:
          "\\mathcal{L}_{\\text{JEPA}} = \\big\\|P_\\phi(E_\\theta(x_t), a_t) - \\operatorname{sg}\\!\\big(E_{\\bar{\\theta}}(x_{t+1})\\big)\\big\\|_1, \\quad \\bar{\\theta} \\leftarrow \\tau\\bar{\\theta} + (1-\\tau)\\theta",
        note: "Blocking gradients into the slowly moving EMA target encoder $E_{\\bar{\\theta}}$ breaks the trivial zero-variance collapse equilibrium.",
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
          body: "Step 3 showed how `EMA` and stop-gradient keep `V-JEPA 2.1`'s latent space informative. Now we connect that fast predictor directly to closed-loop robot motion planning. On every tick, **Model Predictive Control** (`MPC`) samples `K = 36` candidate action sequences from a **zero-mean** starting guess (meaning zero hand-coded detour bias!) over a lookahead **horizon** $H$, scoring goal distance $S_k$ plus obstacle penalty $\\lambda_{\\text{obs}}$.\n\nNotice the difference between our two sampling planners. **MPPI** averages all `36` rollouts using exponential `softmax` weights $\\exp(-S_k / \\lambda)$, where temperature $\\lambda$ controls sharpness, giving smooth compromise paths. **iCEM** instead injects **colored temporal noise** (smooth correlated nudges across consecutive steps instead of jittery random twitching) and iteratively refits its sampling Gaussian tightly around the best blue **elite** trajectories.",
          callout: "Compare MPPI's smooth softmax-weighted average against iCEM's sharper elite-focused detour around the obstacle.",
          presetPatch: { family: "jepa", planner: "mppi", noiseLevel: 0.45, horizon: 12, disableEma: false },
          visibleLayers: ["arch", "arena", "rollouts"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.64 }
        }
      ],
      body: "On screen right now, `V-JEPA 2.1` runs **MPPI** over a moderate lookahead horizon, sampling `36` gray exploratory trajectories from zero-mean actions and blending them with `softmax` weights to navigate around the central obstacle. Watch the top-right readout in the arena comparing optimal planned goal distance against random-action rollouts.\n\nExplore how sampling strategy and lookahead horizon shape zero-mean latent planning: sharpen the imagined obstacle detour beyond the default soft-averaged baseline either by concentrating rollouts around the best blue elite paths or by planning further ahead down the corridor, and drag `Start`, `Obstacle`, or `Goal` to watch instant replanning. Next in [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals), you will inspect discrete latent action tokenizers and variance-covariance regularizers like VICReg.",
      tryPrompt:
        "Sharpen the latent MPC obstacle detour beyond the default `MPPI` baseline by either focusing optimization onto top-k **elites** or extending the lookahead planning horizon, then drag **Obstacle** to test live replanning.",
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
        prompt: "Produce a sharper or longer-lookahead latent detour than the default MPPI baseline around the obstacle.",
        hint: "Switch the latent planner from MPPI to iCEM (Elites) to concentrate around the best blue paths, or extend the MPC Horizon slider to look further ahead.",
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
          return `Planner: ${planner.toUpperCase()} · H = ${h} steps · Goal Dist ${plan.optimalDist.toFixed(2)} m`;
        },
        insight:
          "iCEM narrows search tightly onto top-k elite rollouts with colored noise, while longer horizons let zero-mean planners commit early to clean obstacle detours."
      },
      takeaway:
        "Zero-mean iCEM and MPPI discover smooth obstacle detours directly inside millisecond-scale JEPA latent rollouts.",
      whyExplanation:
        "You just saw how sampling-based trajectory optimization turns a fast latent forward model into a zero-shot controller with no pre-scripted waypoints. Focusing distribution updates onto top-k `iCEM` elites prevents averaging across opposite left-and-right obstacle branches, while extending horizon $H$ lets the planner see past the obstacle sooner before committing to an action.",
      formalization: {
        label: "Latent Trajectory Optimization (iCEM / MPPI)",
        formula:
          "w_k = \\frac{\\exp(-S_k / \\lambda)}{\\sum_j \\exp(-S_j / \\lambda)}, \\qquad a^*_{0:H-1} = \\arg\\min_a \\sum_{\\tau=0}^{H-1} \\|\\hat{s}_{\\tau+1} - s_{\\text{goal}}\\|_2^2 + \\lambda_{\\text{obs}}",
        note: "Colored Gaussian action sampling discovers smooth detours from zero-mean initialization over lookahead horizon $H$.",
        citations: ["vjepa21_2026", "williams2017mppi"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab43-q1",
      kicker: "Concept Check",
      title: "Why Pixel Decoders Waste Capacity",
      question:
        "A robot trained with DreamerV3 `RSSM` performs well in a bare indoor lab, yet its physical position error rises sharply once moved outdoors near wind-blown trees. What causes this degradation?",
      options: [
        "Its pixel-reconstruction `ELBO` spends finite latent capacity modeling unpredictable aleatoric leaf flutter instead of controllable robot dynamics.",
        "Recurrent state vectors $h_t$ stop accepting action inputs whenever visual clutter exceeds `0.5`.",
        "Wind-blown leaves disable the stop-gradient operator inside the `RSSM` decoder.",
        "Pixel decoders always evaluate too fast to integrate smooth trajectories."
      ],
      correctIndex: 0,
      hint: "Ask which pixels carry the largest frame-to-frame variance inside a windy outdoor camera view.",
      explanation:
        "Because pixel reconstruction penalizes RGB errors across the entire image, high-variance unpredictable leaves absorb a huge share of the finite latent bottleneck $(h_t, z_t)$, reducing Signal-to-Noise Ratio on the controllable physical state.",
      presetPatch: { family: "rssm", planner: "cem", noiseLevel: 0.75, horizon: 10, disableEma: false },
      visibleLayers: ["arch", "arena"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.44 }
    },
    {
      id: "lab43-q2",
      kicker: "Concept Check",
      title: "What Makes V-JEPA 2.1 Fast for Real-Time Planning",
      question:
        "An engineer compares `V-JEPA 2.1` against an action-conditioned video diffusion world model (`NFE = 25`) for `36`-rollout closed-loop `MPC`. Why is `V-JEPA 2.1` orders of magnitude faster per control tick?",
      options: [
        "It uses an even larger RGB pixel decoder trained at twice the video resolution.",
        "It predicts dynamics directly inside compact latent vectors without running expensive multi-step iterative pixel denoising.",
        "It replaces trajectory sampling with a single hardcoded straight-line action.",
        "It plans only once at the start of the episode and never replans afterward."
      ],
      correctIndex: 1,
      hint: "Compare the crossed-out `NO DECODER` architecture of `V-JEPA 2.1` against the `DiT` denoising loop of video world models.",
      explanation:
        "Skipping raw pixel decoding removes dozens of heavy spatio-temporal denoising passes per rollout, allowing `V-JEPA 2.1` to evaluate dozens of latent `MPC` trajectories in under `15 ms` for real-time closed-loop control.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.55, horizon: 12, disableEma: false },
      visibleLayers: ["arch", "arena", "rollouts"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab43-q3",
      kicker: "Concept Check",
      title: "Symptom of Latent Representation Collapse",
      question:
        "During an ablation study, a researcher deletes the `EMA` target encoder and stop-gradient from `V-JEPA 2.1` and sees training prediction loss drop almost instantly to `0.000`, yet the robot crashes blindly into obstacles. What happened?",
      options: [
        "Prediction loss actually exploded to infinity while latent variance $\\operatorname{var}(s)$ doubled.",
        "Latent variance $\\operatorname{var}(s)$ grew smoothly because the encoder became unconstrained.",
        "The encoder collapsed to a trivial constant vector for every frame, making loss zero while crushing $\\operatorname{var}(s) \\to 0$ and blinding the planner.",
        "Removing stop-gradient caused the predictor to start generating photorealistic RGB video."
      ],
      correctIndex: 2,
      hint: "Check what happens to $\\|P_\\phi(E_\\theta(x_t), a_t) - E_\\theta(x_{t+1})\\|_1$ if $E_\\theta(x) = \\mathbf{0}$ for every frame $x$.",
      explanation:
        "Without an asymmetric stop-gradient target, mapping every observation to the exact same constant vector achieves zero prediction error immediately while erasing all spatial distinctions between start, obstacle, and goal.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: true },
      visibleLayers: ["arch", "arena"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab43-q4",
      kicker: "Concept Check",
      title: "Comparing iCEM and MPPI Action Selection",
      question:
        "Inside the bottom latent arena, both `MPPI` and `iCEM` evaluate `36` candidate trajectories around a circular obstacle. How do their action update rules differ fundamentally?",
      options: [
        "`MPPI` ignores rollout costs and picks one trajectory uniformly at random.",
        "`iCEM` trains a separate pixel decoder specifically on the highest-cost collision paths.",
        "`MPPI` works only offline on recorded datasets while `iCEM` requires no world model.",
        "`MPPI` forms a `softmax`-weighted average $\\exp(-S_k / \\lambda)$ across all `K` rollouts, whereas `iCEM` iteratively refits its sampling distribution around the top-k elite paths."
      ],
      correctIndex: 3,
      hint: "Think about how `MPPI` combines all `36` scored rollouts versus how `iCEM` narrows onto the blue elite trajectories.",
      explanation:
        "`MPPI` smoothly weights every candidate rollout by $\\exp(-S_k / \\lambda)$ to produce a single averaged control update, while `iCEM` uses colored temporal noise and iteratively refits its Gaussian around the lowest-cost top-k elites for sharper obstacle detours.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 12, disableEma: false },
      visibleLayers: ["arch", "arena", "rollouts"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.62 }
    },
    {
      id: "lab43-q5",
      kicker: "Concept Check",
      title: "Role of Momentum Coefficient τ in EMA Updates",
      question:
        "In the `V-JEPA` target update $\\bar{\\theta} \\leftarrow \\tau \\bar{\\theta} + (1 - \\tau)\\theta$, practitioners set momentum $\\tau$ very close to `1` (such as `0.996`) rather than `0.0`. Why is slow target movement essential?",
      options: [
        "Combined with stop-gradient, high $\\tau$ gives the predictor a slowly moving, asymmetric target anchor that prevents fast mutual collapse.",
        "Setting $\\tau$ close to `1` forces the target encoder to erase all past weights on every batch.",
        "High momentum disables action conditioning $a_t$ inside the predictor network.",
        "It mathematically forces the latent space to reconstruct exact RGB colors."
      ],
      correctIndex: 0,
      hint: "Ask what happens to $\\bar{\\theta}$ when $\\tau = 0$, making the target weights copy online weights $\\theta$ instantaneously.",
      explanation:
        "If $\\tau = 0$, the target encoder moves in lockstep with the online encoder and invites rapid collapse or oscillation. High momentum $\\tau \\approx 0.996$ keeps $E_{\\bar{\\theta}}$ drifting smoothly and slowly, stabilizing representation learning away from constant solutions.",
      presetPatch: { family: "jepa", planner: "cem", noiseLevel: 0.45, horizon: 10, disableEma: false },
      visibleLayers: ["arch", "arena"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideId: "intro-1-hook",
      title: "Information Bottlenecks and Signal-to-Noise Ratio in World Models",
      category: "theory",
      markdown: "A world model compresses high-dimensional camera observations $x_t \\in \\mathbb{R}^{H \\times W \\times 3}$ into a compact state vector $s_t \\in \\mathbb{R}^d$ to forecast future states under candidate actions $a_t$. When observations mix controllable physical dynamics (signal energy $E_{\\text{sig}}$) with unpredictable environmental distractors (noise energy $E_{\\text{dist}}$), any finite bottleneck must choose which bits to retain. Maximizing task-relevant subspace SNR ($E_{\\text{sig}} / E_{\\text{dist}}$) directly governs closed-loop planning accuracy [@ha2018; @lecun2022jepa].",
      formula: "\\text{SNR}_{\\text{latent}} = \\frac{\\operatorname{Var}(s_{\\text{phys}})}{\\operatorname{Var}(s_{\\text{dist}})}, \\qquad s_{t+1} \\approx P_\\phi(s_t, a_t)",
      citations: ["ha2018", "lecun2022jepa"]
    },
    {
      id: "dd-intro-2-rssm-vs-video",
      slideId: "intro-2-rssm-vs-video",
      title: "DreamerV3 RSSM ELBO vs Spatio-Temporal Video Diffusion",
      category: "architecture",
      markdown: "DreamerV3's **Recurrent State-Space Model** couples deterministic GRU state $h_t$ with stochastic discrete categorical latents $z_t$ (`32x32` one-hot classes), maximizing a symlog-scaled variational ELBO that balances pixel reconstruction against KL regularization (`KL balancing` + `free bits`). By contrast, generative video world models like **Genie**, **Wayve GAIA-1**, and **NVIDIA Cosmos 3** tokenize video patches into a Diffusion Transformer (`DiT`) denoised over `NFE = 20..50` steps, trading high visual realism for `>250 ms` rollout latency [@hafner2023dreamerv3; @bruce2024genie; @wayvegaia; @cosmos3_2026].",
      formula: "\\mathcal{L}_{\\text{ELBO}} = -\\ln p_\\theta(x_t \\mid h_t, z_t) + \\beta\\,\\operatorname{KL}\\!\\big(q_\\phi(z_t \\mid h_t, x_t) \\parallel p_\\theta(z_t \\mid h_t)\\big)",
      citations: ["hafner2023dreamerv3", "bruce2024genie", "wayvegaia", "cosmos3_2026"]
    },
    {
      id: "dd-intro-3-jepa",
      slideId: "intro-3-jepa",
      title: "Joint Embedding Predictive Architectures (JEPA) and DINO-WM",
      category: "architecture",
      markdown: "LeCun's **JEPA** blueprint replaces generative pixel decoding with energy-based prediction inside an abstract representation space. Modern embodied realizations such as **DINO-WM** (built on frozen `DINOv2` patch tokens) and **V-JEPA 2 / 2.1** (trained via masked spatio-temporal video prediction and dense feature alignment) learn predictors $P_\\phi(E_\\theta(x_t), a_t)$ that naturally discard unpredictable textures while preserving 3D object geometry for zero-shot robotic planning [@lecun2022jepa; @dinowm2024; @vjepa2_2025; @vjepa21_2026].",
      formula: "\\hat{s}_{t+1} = P_\\phi\\big(E_\\theta(x_t), a_t\\big), \\qquad \\mathcal{L}_{\\text{pred}} = \\|\\hat{s}_{t+1} - \\operatorname{sg}(E_{\\bar{\\theta}}(x_{t+1}))\\|_1",
      citations: ["lecun2022jepa", "dinowm2024", "vjepa2_2025", "vjepa21_2026"]
    },
    {
      id: "dd-intro-4-collapse",
      slideId: "intro-4-collapse",
      title: "Why Unregularized Joint-Embedding Losses Have a Zero-Variance Fixed Point",
      category: "theory",
      markdown: "In a naive symmetric Siamese predictor minimizing $\\|P_\\phi(E_\\theta(x_t), a_t) - E_\\theta(x_{t+1})\\|_2^2$ with gradients flowing through both branches, any constant function $E_\\theta(x) \\equiv \\mathbf{c}$ paired with an identity predictor $P_\\phi(\\mathbf{c}, a) = \\mathbf{c}$ achieves the global minimum loss of zero. Because its Hessian has zero curvature along collapse directions, SGD rapidly contracts embedding covariance $\\operatorname{Cov}(s) \\to 0$ unless architectural asymmetry or explicit variance-covariance penalties intervene [@lecun2022jepa].",
      formula: "E_\\theta(x) \\equiv \\mathbf{c} \\implies \\mathcal{L}_{\\text{sym}} = 0, \\quad \\operatorname{Cov}(s) = 0 \\;\\text{(complete collapse)}",
      citations: ["lecun2022jepa"]
    },
    {
      id: "dd-intro-5-ema-sg",
      slideId: "intro-5-ema-sg",
      title: "EMA Momentum Dynamics and Implicit Variance Preservation",
      category: "theory",
      markdown: "Stopping gradients through a slowly moving target encoder $\\bar{\\theta} \\leftarrow \\tau \\bar{\\theta} + (1 - \\tau)\\theta$ ($\\tau \\in [0.99, 0.999]$) breaks optimization symmetry. At each step, the predictor $P_\\phi$ adapts rapidly toward the optimal conditional expectation $\\mathbb{E}[E_{\\bar{\\theta}}(x_{t+1}) \\mid E_\\theta(x_t), a_t]$, while the online encoder $E_\\theta$ is pulled toward the principal eigenspace of that predictor rather than collapsing to zero. Cosine schedules ramping $\\tau \\to 1$ stabilize late-stage training [@vjepa2_2025; @vjepa21_2026].",
      formula: "\\bar{\\theta}_{k+1} = \\tau_k \\bar{\\theta}_k + (1 - \\tau_k)\\theta_k, \\qquad \\nabla_{\\bar{\\theta}} \\mathcal{L}_{\\text{JEPA}} \\equiv \\mathbf{0}",
      citations: ["vjepa2_2025", "vjepa21_2026"]
    },
    {
      id: "dd-intro-6-mpc",
      slideId: "intro-6-mpc",
      title: "Receding-Horizon Latent MPC and Real-Time Rollout Budgets",
      category: "systems",
      markdown: "In receding-horizon **Model Predictive Control**, a robot solves a finite-horizon trajectory optimization problem over $H$ steps at every control tick, executes only $a_0^*$, and replans from the next real sensor frame $x_{t+1}$ to reject modeling drift. Evaluating `K = 36..512` batched rollouts inside a compact GPU latent space takes `<15 ms` in `V-JEPA 2.1`, allowing `20` to `50 Hz` closed-loop feedback that is impossible when each rollout requires multi-step pixel diffusion [@vjepa21_2026; @williams2017mppi].",
      formula: "a^*_{0:H-1} = \\arg\\min_{a_{0:H-1}} \\sum_{\\tau=0}^{H-1} c(\\hat{s}_{\\tau+1}, a_\\tau), \\qquad \\hat{s}_{\\tau+1} = P_\\phi(\\hat{s}_\\tau, a_\\tau)",
      citations: ["vjepa21_2026", "williams2017mppi"]
    },
    {
      id: "dd-rssm-pixel-waste",
      slideId: "rssm-pixel-waste",
      title: "Rate-Distortion Tradeoff Under Aleatoric Pixel Noise",
      category: "theory",
      markdown: "From a rate-distortion viewpoint, minimizing pixel MSE or Gaussian negative log-likelihood assigns equal weight to every pixel channel. When stochastic distractors contribute fraction $\\rho = E_{\\text{dist}} / (E_{\\text{sig}} + E_{\\text{dist}})$ of total image variance, an unconstrained pixel autoencoder allocates roughly fraction $\\rho$ of its latent mutual information $I(X; Z)$ to irreproducible noise, shrinking the effective bits left to represent robot kinematics [@ha2018; @hafner2023dreamerv3].",
      formula: "\\text{Waste} \\propto \\frac{E_{\\text{dist}}}{E_{\\text{sig}} + E_{\\text{dist}}}, \\qquad \\min_{q} \\;\\mathbb{E}[\\|x - \\hat{x}\\|_2^2] + \\beta\\,I(X; Z)",
      citations: ["ha2018", "hafner2023dreamerv3"]
    },
    {
      id: "dd-bridge-rssm-to-jepa",
      slideId: "bridge-rssm-to-jepa",
      title: "Comparing Latent Bottlenecks Across RSSM, Video DiT, and JEPA",
      category: "architecture",
      markdown: "The three major world model paradigms occupy distinct points on the fidelity-vs-control frontier. **RSSM** (`DreamerV3`) is fast (`~20 ms`) yet vulnerable to pixel-level distractor clutter; **Video Diffusion** (`GAIA`, `Cosmos 3`) generates high-resolution multi-modal futures for synthetic data and offline evaluation at `>250 ms` latency; **JEPA** (`DINO-WM`, `V-JEPA 2.1`) sacrifices pixel synthesis to achieve `<15 ms` clutter-invariant latent rollouts ideal for online robotic `MPC` [@hafner2023dreamerv3; @cosmos3_2026; @vjepa21_2026].",
      formula: "\\text{Latency}_{\\text{JEPA}} \\ll \\text{Latency}_{\\text{Video}} \\propto \\text{NFE} \\cdot \\mathcal{O}(N_{\\text{tok}}^2)",
      citations: ["hafner2023dreamerv3", "cosmos3_2026", "vjepa21_2026"]
    },
    {
      id: "dd-vjepa-invariance",
      slideId: "vjepa-invariance",
      title: "Dense Spatial Patch Features in V-JEPA 2.1 and DINOv2",
      category: "systems",
      markdown: "Early latent encoders pooled an entire frame into a single global vector, blurring fine object coordinates needed for grasping or narrow obstacle avoidance. **V-JEPA 2.1** and **DINO-WM** retain a spatial grid of dense patch tokens ($s_t \\in \\mathbb{R}^{N_p \\times d}$) aligned with 3D scene structure while still avoiding RGB pixel reconstruction, preserving sub-decimeter geometric localization even under heavy background clutter [@vjepa21_2026; @dinowm2024; @oquab2024dinov2].",
      formula: "s_t = E_\\theta(x_t) \\in \\mathbb{R}^{N_p \\times d}, \\qquad \\operatorname{dist}(\\hat{s}_H, s_{\\text{goal}}) = \\frac{1}{N_p}\\sum_{i=1}^{N_p}\\|\\hat{s}_{H,i} - s_{\\text{goal},i}\\|_2",
      citations: ["vjepa21_2026", "dinowm2024", "oquab2024dinov2"]
    },
    {
      id: "dd-bridge-jepa-to-ema",
      slideId: "bridge-jepa-to-ema",
      title: "Alternative Collapse Safeguards: EMA vs Contrastive vs VICReg",
      category: "theory",
      markdown: "Self-supervised learning offers three main defenses against representation collapse: (1) **architectural asymmetry** using stop-gradient and an `EMA` target encoder (`BYOL`, `I-JEPA`, `V-JEPA`), (2) **contrastive negatives** pushing unrelated frames apart (`InfoNCE`), and (3) **explicit covariance regularization** (`VICReg`) that penalizes collapsing feature variance and off-diagonal redundancy directly. Asymmetric `EMA` scales especially cleanly to large video transformers without requiring huge negative batches [@lecun2022jepa; @vjepa2_2025].",
      formula: "\\mathcal{L}_{\\text{total}} = \\|\\hat{s}_{t+1} - \\operatorname{sg}(s_{t+1}^{\\text{EMA}})\\|_1 \\quad \\text{vs} \\quad \\mathcal{L}_{\\text{inv}} + \\lambda_v \\mathcal{L}_{\\text{var}} + \\lambda_c \\mathcal{L}_{\\text{cov}}",
      citations: ["lecun2022jepa", "vjepa2_2025"]
    },
    {
      id: "dd-ema-collapse",
      slideId: "ema-collapse",
      title: "Detecting Dimensional and Complete Collapse via Latent Spectrum",
      category: "systems",
      markdown: "In practice, latent world models can suffer not only complete collapse ($\\operatorname{var}(s) \\to 0$) but also **dimensional collapse**, where embeddings occupy only a low-rank subspace while ignoring smaller movable objects. Monitoring the effective rank (entropy of singular values of the batch embedding matrix $S$) alongside per-dimension variance catches silent collapse early during pretraining before downstream `MPC` rollouts fail [@vjepa2_2025; @vjepa21_2026].",
      formula: "\\operatorname{erank}(S) = \\exp\\!\\left(-\\sum_i p_i \\ln p_i\\right), \\qquad p_i = \\frac{\\sigma_i(S)}{\\sum_j \\sigma_j(S)}",
      citations: ["vjepa2_2025", "vjepa21_2026"]
    },
    {
      id: "dd-bridge-ema-to-mpc",
      slideId: "bridge-ema-to-mpc",
      title: "Colored Temporal Noise and Multimodal Averaging in Sampling MPC",
      category: "theory",
      markdown: "Sampling independent white Gaussian actions at every timestep causes random-walk jitter that cancels out before a robot can swing around a large obstacle. **iCEM** generates **colored noise** with power spectral density $1/f^\\beta$ (typically $\\beta \\approx 1.5..2.5$), producing smooth sweeping curves from zero-mean initialization. Moreover, refitting onto top-k elites helps commit to one side of a symmetric obstacle, whereas high-temperature `MPPI` can average left and right branches straight into the obstacle [@williams2017mppi; @vjepa21_2026].",
      formula: "\\mathcal{S}(f) \\propto f^{-\\beta}, \\qquad \\boldsymbol{\\mu}^{(r+1)} = \\frac{1}{|\\mathcal{E}|}\\sum_{k \\in \\mathcal{E}} a_k",
      citations: ["williams2017mppi", "vjepa21_2026"]
    },
    {
      id: "dd-icem-vs-mppi",
      slideId: "icem-vs-mppi",
      title: "Information-Theoretic MPPI Update vs Iterative CEM Refinement",
      category: "systems",
      markdown: "**Model Predictive Path Integral** (`MPPI`) control derives from a KL-regularized stochastic optimal control objective whose exact solution weights every trajectory by $w_k \\propto \\exp(-(S_k - S_{\\min})/\\lambda)$, offering smooth gradients and strong GPU parallelization in a single pass. **iCEM** runs `2..4` sequential refitting rounds over shrinking populations (keeping previous elites warm-started across ticks), achieving sharper constraint avoidance around tight obstacles inside `V-JEPA 2.1` latent rollouts [@williams2017mppi; @vjepa21_2026; @dinowm2024].",
      formula: "u_t^* = \\sum_{k=1}^{K} \\frac{\\exp(-(S_k - S_{\\min})/\\lambda)}{\\sum_{j=1}^K \\exp(-(S_j - S_{\\min})/\\lambda)}\\, u_{t,k}",
      citations: ["williams2017mppi", "vjepa21_2026", "dinowm2024"]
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
