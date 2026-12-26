import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeTokenizerScaling,
  runGenieVqVaeLam,
  simulateSslBatch,
  type SslBatchState,
  type SslMethod,
  type TokenizerArch
} from "../../sim/worldModelSensors";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export type Lab47Mode = "lam" | "tokens" | "vicreg";

export interface Lab47Sim {
  bgNoiseAmp: number;
  lastParamNoise: number;
  codebookK: number;
  lastParamK: number;
  framesT: number;
  lastParamFramesT: number;
  rolloutHorizon: number;
  lastParamHorizon: number;
  varWeight: number;
  lastParamVarWeight: number;
  gdSteps: number;
  lastParamGdSteps: number;
  sslMethod: SslMethod;
  lastLayout?: {
    left: { x: number; y: number; w: number; h: number };
    right: { x: number; y: number; w: number; h: number };
    showLeft: boolean;
    showRight: boolean;
    li?: SafeRect;
    ri?: SafeRect;
  };
}

const K_CHOICES = [2, 4, 8, 32] as const;
const VERB_COLORS = [PALETTE.blue, PALETTE.green, PALETTE.orange, PALETTE.purple];

function snapK(v: number): number {
  let best = 4;
  let bestD = Infinity;
  for (const k of K_CHOICES) {
    const d = Math.abs(v - k);
    if (d < bestD) {
      bestD = d;
      best = k;
    }
  }
  return best;
}

function syncFromParams(sim: Lab47Sim, params: LabParams) {
  const pNoise = Number(params.bgNoiseAmp ?? 0.65);
  if (Math.abs(pNoise - sim.lastParamNoise) > 1e-4) {
    sim.bgNoiseAmp = pNoise;
    sim.lastParamNoise = pNoise;
  }
  const pK = snapK(Number(params.codebookK ?? 4));
  if (pK !== sim.lastParamK) {
    sim.codebookK = pK;
    sim.lastParamK = pK;
  }
  const pT = Number(params.framesT ?? 16);
  if (Math.abs(pT - sim.lastParamFramesT) > 1e-4) {
    sim.framesT = pT;
    sim.lastParamFramesT = pT;
  }
  const pH = Number(params.rolloutHorizon ?? 24);
  if (Math.abs(pH - sim.lastParamHorizon) > 1e-4) {
    sim.rolloutHorizon = pH;
    sim.lastParamHorizon = pH;
  }
  const pVar = Number(params.varWeight ?? 8.0);
  if (Math.abs(pVar - sim.lastParamVarWeight) > 1e-4) {
    sim.varWeight = pVar;
    sim.lastParamVarWeight = pVar;
  }
  const pSteps = Number(params.gdSteps ?? 50);
  if (Math.abs(pSteps - sim.lastParamGdSteps) > 1e-4) {
    sim.gdSteps = Math.round(pSteps);
    sim.lastParamGdSteps = pSteps;
  }
  sim.sslMethod = String(params.sslMethod ?? "vicreg") as SslMethod;
}

function computeTwoPanelLayout(safe: SafeRect, showLeft = true, showRight = true) {
  const res = computeResponsiveTwoPanels(safe, showLeft, showRight, {
    leftFrac: 0.52,
    topFrac: 0.52,
    minSideBySideW: 580
  });
  return {
    left: res.left,
    right: res.right,
    showLeft,
    showRight
  };
}

function computePanelInner(panel: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = panel.h < 148;
  const isNarrowW = panel.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const innerX = panel.x + pad;
  const innerY = panel.y + headerH;
  const innerW = Math.max(20, panel.w - pad * 2);
  const innerH = Math.max(20, panel.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: panel.w,
    fullH: panel.h
  };
}

function formatFlops(flops: number): string {
  if (flops >= 1e12) return `${(flops / 1e12).toFixed(2)} TF`;
  if (flops >= 1e9) return `${(flops / 1e9).toFixed(1)} GF`;
  return `${(flops / 1e6).toFixed(1)} MF`;
}

function getSslState(sim: Lab47Sim, params: LabParams): SslBatchState {
  const covWeight = Number(params.covWeight ?? 4.0);
  return simulateSslBatch(sim.sslMethod, Math.max(0, Math.round(sim.gdSteps)), {
    varWeight: sim.varWeight,
    covWeight
  });
}

const Lab47Inspector: React.FC<LabInspectorProps<Lab47Sim>> = ({ sim, params }) => {
  syncFromParams(sim, params);
  const mode = String(params.mode ?? "lam") as Lab47Mode;

  const w = 280;
  const h = 152;
  const padL = 86;
  const padR = 46;
  const barW = w - padL - padR;

  let header = "";
  let rows: { label: string; val: number; max: number; text: string; color: string }[] = [];
  let footer = "";
  let footerColor: string = PALETTE.sub;

  if (mode === "lam") {
    const res = runGenieVqVaeLam(sim.codebookK, sim.bgNoiseAmp);
    const k4 = runGenieVqVaeLam(4, sim.bgNoiseAmp);
    const k32 = runGenieVqVaeLam(32, sim.bgNoiseAmp);
    header = `Genie VQ-VAE LAM (K=${res.codebookSize}, σ_bg=${sim.bgNoiseAmp.toFixed(2)})`;
    rows = [
      {
        label: "Dir. Purity",
        val: res.directionalPurity * 100,
        max: 100,
        text: `${(res.directionalPurity * 100).toFixed(0)}%`,
        color: res.directionalPurity > 0.72 ? PALETTE.green : PALETTE.orange
      },
      {
        label: "Held-Out Acc",
        val: res.heldOutAccuracy * 100,
        max: 100,
        text: `${(res.heldOutAccuracy * 100).toFixed(0)}%`,
        color: res.heldOutAccuracy > 0.75 ? PALETTE.blue : PALETTE.red
      },
      {
        label: "NMI I(A;C)",
        val: res.nmi * 100,
        max: 100,
        text: res.nmi.toFixed(2),
        color: PALETTE.purple
      },
      {
        label: "Bg Memorize",
        val: res.bgMemorization * 100,
        max: 100,
        text: `${(res.bgMemorization * 100).toFixed(0)}%`,
        color: res.bgMemorization > 0.45 ? PALETTE.red : PALETTE.green
      }
    ];
    footer = `Sweep: K=4 purity ${(k4.directionalPurity * 100).toFixed(0)}% vs K=32 ${(k32.directionalPurity * 100).toFixed(0)}%`;
    footerColor = k4.directionalPurity >= k32.directionalPurity ? PALETTE.green : PALETTE.amber;
  } else if (mode === "tokens") {
    const arch = String(params.tokenizerArch ?? "cosmos3") as TokenizerArch;
    const spatialSide = Number(params.spatialSide ?? 16);
    const sc = computeTokenizerScaling({
      arch,
      framesT: sim.framesT,
      spatialGridSide: spatialSide,
      rolloutHorizon: sim.rolloutHorizon
    });
    header = `Tokenizer Scaling (${arch.toUpperCase()}, T=${sc.framesT}, HW=${sc.spatialTokensHW})`;
    rows = [
      {
        label: "Joint 3D Attn",
        val: Math.log10(Math.max(1e6, sc.joint3dAttnFlops)),
        max: 15,
        text: formatFlops(sc.joint3dAttnFlops),
        color: PALETTE.red
      },
      {
        label: "Factorized",
        val: Math.log10(Math.max(1e6, sc.factorizedAttnFlops)),
        max: 15,
        text: formatFlops(sc.factorizedAttnFlops),
        color: PALETTE.blue
      },
      {
        label: "DreamerV4 BC",
        val: Math.log10(Math.max(1e6, sc.dreamerShortcutFlops)),
        max: 15,
        text: formatFlops(sc.dreamerShortcutFlops),
        color: PALETTE.green
      },
      {
        label: "AR Drift (H)",
        val: sc.finalArErr,
        max: 1.5,
        text: `${sc.finalArErr.toFixed(2)} vs ${sc.finalBlockCausalErr.toFixed(2)}`,
        color: PALETTE.orange
      }
    ];
    footer = `Speedup: ${sc.flopReductionFactor.toFixed(1)}× fewer attention FLOPs (Factorized vs Joint)`;
    footerColor = PALETTE.blue;
  } else {
    const ssl = getSslState(sim, params);
    const collapsed = ssl.singularValues[1] < 0.15;
    header = `32-Particle GD (${ssl.method.toUpperCase()}, step=${ssl.stepCount})`;
    rows = [
      {
        label: "Singular σ₁",
        val: ssl.singularValues[0],
        max: 1.5,
        text: ssl.singularValues[0].toFixed(2),
        color: collapsed ? PALETTE.red : PALETTE.blue
      },
      {
        label: "Singular σ₂",
        val: ssl.singularValues[1],
        max: 1.5,
        text: ssl.singularValues[1].toFixed(2),
        color: collapsed ? PALETTE.red : PALETTE.green
      },
      {
        label: "Eff. Rank",
        val: ssl.effectiveRank,
        max: 2.0,
        text: `${ssl.effectiveRank.toFixed(2)} / 2`,
        color: ssl.effectiveRank > 1.7 ? PALETTE.purple : PALETTE.amber
      },
      {
        label: "Off-Diag Cov",
        val: Math.abs(ssl.offDiagCov),
        max: 0.6,
        text: ssl.offDiagCov.toFixed(3),
        color: Math.abs(ssl.offDiagCov) < 0.08 ? PALETTE.green : PALETTE.orange
      }
    ];
    footer = collapsed
      ? "DIMENSIONAL COLLAPSE: σ₁, σ₂ -> 0 without variance hinge/EMA!"
      : `Healthy Isotropic Manifold · L_inv=${ssl.invarianceLoss.toFixed(3)}`;
    footerColor = collapsed ? PALETTE.red : PALETTE.green;
  }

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
        header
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
              fontSize: 8,
              fill: PALETTE.ink,
              textAnchor: "end",
              fontFamily: "ui-monospace, monospace"
            },
            r.text
          )
        );
      }),
      React.createElement(
        "text",
        {
          x: 2,
          y: 136,
          fontSize: 7.4,
          fill: footerColor,
          fontWeight: 700,
          fontFamily: "ui-monospace, monospace"
        },
        footer.length > 48 ? "COLLAPSE: σ₁,σ₂ → 0 (no var hinge / EMA)" : footer
      )
    )
  );
};

export const lab47GenieTokenizersVicreg: LabDefinition<Lab47Sim> = {
  slug: "genie-lam-cosmos-jepa-internals",
  code: "4.7",
  pillarId: "pillar4",
  previewKind: "vicreg",
  title: "World Model Internals: Genie LAM, Tokenizers & VICReg",
  shortTitle: "Genie, Tokenizers & VICReg",
  subtitle:
    "How Genie discovers latent actions via VQ-VAE, why factorized tokens beat 3D attention, and how VICReg stops collapse.",
  tags: ["ML Architecture", "Foundational", "2026 Frontier", "Robotics"],
  controlsSummary:
    "Switch between Genie LAM, Spatiotemporal Tokenizers, and VICReg GD; drag canvas rails or adjust codebook K, frames T, and variance weight.",
  landmarkPapers: [
    "bruce2024genie",
    "cosmos3_2026",
    "dreamerv4_2025",
    "bardes2022vicreg",
    "vjepa21_2026",
    "wayvegaia"
  ],
  hasTransport: true,
  defaultParams: {
    mode: "lam",
    codebookK: "4",
    bgNoiseAmp: 0.65,
    tokenizerArch: "cosmos3",
    framesT: 16,
    spatialSide: 16,
    rolloutHorizon: 24,
    sslMethod: "vicreg",
    varWeight: 8.0,
    covWeight: 4.0,
    gdSteps: 50
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab Module",
      options: [
        { value: "lam", label: "Genie VQ-LAM" },
        { value: "tokens", label: "Space+Time Tokens" },
        { value: "vicreg", label: "VICReg & Collapse" }
      ]
    },
    {
      kind: "segment",
      key: "codebookK",
      label: "VQ Codebook Size (K)",
      options: [
        { value: "2", label: "K=2" },
        { value: "4", label: "K=4" },
        { value: "8", label: "K=8" },
        { value: "32", label: "K=32" }
      ],
      visibleWhen: (p) => String(p.mode ?? "lam") === "lam"
    },
    {
      kind: "slider",
      key: "bgNoiseAmp",
      label: "Background Clutter (σ_bg)",
      min: 0,
      max: 1.1,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "lam") === "lam"
    },
    {
      kind: "segment",
      key: "tokenizerArch",
      label: "Video WM Architecture",
      options: [
        { value: "cosmos3", label: "Cosmos 3" },
        { value: "gaia4", label: "GAIA-4" },
        { value: "dreamerv4", label: "DreamerV4" }
      ],
      visibleWhen: (p) => String(p.mode ?? "lam") === "tokens"
    },
    {
      kind: "slider",
      key: "framesT",
      label: "Clip Frames (T)",
      min: 4,
      max: 32,
      step: 2,
      unit: "fr",
      visibleWhen: (p) => String(p.mode ?? "lam") === "tokens"
    },
    {
      kind: "slider",
      key: "spatialSide",
      label: "Spatial Grid (S × S)",
      min: 8,
      max: 24,
      step: 2,
      format: (v) => `${Math.round(v)}×${Math.round(v)}`,
      visibleWhen: (p) => String(p.mode ?? "lam") === "tokens"
    },
    {
      kind: "slider",
      key: "rolloutHorizon",
      label: "Rollout Horizon (H)",
      min: 6,
      max: 48,
      step: 2,
      unit: "steps",
      visibleWhen: (p) => String(p.mode ?? "lam") === "tokens"
    },
    {
      kind: "segment",
      key: "sslMethod",
      label: "Anti-Collapse Objective",
      options: [
        { value: "naive_mse", label: "Naive MSE" },
        { value: "vicreg", label: "VICReg" },
        { value: "stopgrad_ema", label: "Stop-Grad+EMA" }
      ],
      visibleWhen: (p) => String(p.mode ?? "lam") === "vicreg"
    },
    {
      kind: "slider",
      key: "varWeight",
      label: "VICReg Variance Weight (μ)",
      min: 0,
      max: 14,
      step: 0.5,
      visibleWhen: (p) => String(p.mode ?? "lam") === "vicreg"
    },
    {
      kind: "slider",
      key: "gdSteps",
      label: "Gradient Descent Step",
      min: 0,
      max: 90,
      step: 2,
      unit: "steps",
      visibleWhen: (p) => String(p.mode ?? "lam") === "vicreg"
    }
  ],
  presets: [
    {
      id: "genie-sweetspot",
      label: "Genie K=4 Pure Actions",
      description:
        "Bottleneck K=4 extracts the 4 cardinal action verbs cleanly while discarding background clutter.",
      params: { mode: "lam", codebookK: "4", bgNoiseAmp: 0.65 }
    },
    {
      id: "genie-overfit",
      label: "Genie K=32 Noise Memorization",
      description:
        "Oversized K=32 memorizes stochastic background textures, fragmenting verbs and hurting held-out purity.",
      params: { mode: "lam", codebookK: "32", bgNoiseAmp: 0.75 }
    },
    {
      id: "cosmos-factorized",
      label: "Cosmos 3 / DreamerV4 Tokenizers",
      description:
        "Compare (T·H·W)² Joint 3D attention against Factorized Space+Time and DreamerV4 block-causal rollouts.",
      params: {
        mode: "tokens",
        tokenizerArch: "dreamerv4",
        framesT: 20,
        spatialSide: 16,
        rolloutHorizon: 32
      }
    },
    {
      id: "vicreg-vs-collapse",
      label: "VICReg vs Naive MSE Collapse",
      description:
        "Analytical gradient descent on 32 particles: VICReg preserves both singular values while Naive MSE collapses.",
      params: { mode: "vicreg", sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 55 }
    }
  ],
  introPages: [
    {
      id: "intro-1-genie-goal",
      kicker: "Action Discovery",
      title: "Learning Playable Controls From Unlabeled Raw Video",
      body: "Can a world model discover steering actions simply by watching thousands of game or robot videos with zero controller logs? An **inverse-dynamics Latent Action Model (`LAM`)** looks at consecutive frames `(x_t, x_{t+1})` and infers the hidden verb that caused the shift. On screen right now, 40 colored dots plot frame-to-frame motion vectors `(Δx, Δy)` grouped around 4 true directions (`Right`, `Left`, `Up`, `Down`) with mild background clutter.",
      callout: "Four colored clusters represent the 4 true motion directions extracted from unlabeled consecutive video frames.",
      presetPatch: {
        mode: "lam",
        codebookK: "4",
        bgNoiseAmp: 0.25,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleLayers: ["scatter"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-vq-codebook",
      kicker: "VQ-VAE Bottleneck",
      title: "Snapping Motion Vectors Onto a K=4 Prototype Codebook",
      body: "How does Genie isolate clean verbs when windy backgrounds add random clutter `σ_bg`? A **Vector-Quantized (`VQ-VAE`) codebook** maintains only `K` learned prototype arrows (the black diamonds) and snaps every noisy transition dot to its nearest diamond. With `K = 4`, each diamond locks onto one true verb, giving high **Directional Purity**, **Held-Out Acc**, and **NMI `I(A; C)`** (Normalized Mutual Information from 0 to 1 measuring how cleanly codes match real actions).",
      callout: "Even inside the orange σ_bg clutter ring, 4 codebook diamonds stay anchored on the 4 movement directions.",
      presetPatch: {
        mode: "lam",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleLayers: ["scatter"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-overfit-k32",
      kicker: "Capacity Trap",
      title: "Why Oversized Codebooks (K=32) Memorize Background Noise",
      body: "Look at the right bar chart comparing `K = 2, 4, 8, 32`. When capacity jumps to `K = 32` for only 4 true actions, the 28 spare diamonds chase random jitter inside the clutter ring instead of clean motion! Each real verb fractures across many noisy codes, inflating codebook entropy `H(C)` above action entropy `H(A)`, spiking the orange **Bg Memorize** bar, and dropping green **Dir. Purity**.",
      callout: "A tight bottleneck (K=4..8) filters nuisance background jitter, whereas K=32 overfits random noise.",
      presetPatch: {
        mode: "lam",
        codebookK: "32",
        bgNoiseAmp: 0.75,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleLayers: ["scatter", "sweep"],
      focusHandles: [],
      hudIndices: [1, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-video-tokens",
      kicker: "Video Tokenization",
      title: "Why Joint 3D Video Attention Explodes as (T·H·W)²",
      body: "Now switch to **video tokenization** (`Space+Time Tokens`). A video clip of `T` frames sliced into `H × W` spatial patches produces `T · H · W` tokens. **Joint 3D self-attention** (the red FLOP bar) compares every patch in every frame against every other patch, scaling quadratically as `(THW)²` and overflowing GPU **FLOPs** and **`KV-cache` memory** (`Joint KV` in MB) as clips lengthen.",
      callout: "Doubling clip length T quadruples joint 3D attention FLOPs and blows up GPU KV-cache memory.",
      presetPatch: {
        mode: "tokens",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleLayers: ["flops"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-factorized-bc",
      kicker: "Scalable Rollouts",
      title: "Factorized Space+Time Attention and DreamerV4 Shortcuts",
      body: "Modern video models (**Cosmos 3**, **GAIA-4**, **DreamerV4**) break that bottleneck using **factorized Space+Time attention**: first attend across patches *within* each frame, then attend across time at each patch slot (`T(HW)² + HW·T²`), slashing compute `>10×`! Look at the right rollout error plot: plain **autoregressive (`AR`)** models feed small blurs into the next step so error compounds over horizon `H`, whereas **DreamerV4 block-causal shortcuts** predict multi-frame blocks with direct shortcut steps to keep green error flat.",
      callout: "Factorized attention slashes FLOPs >10× while DreamerV4 block-causal shortcuts curb rollout drift.",
      presetPatch: {
        mode: "tokens",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "dreamerv4",
        framesT: 24,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleLayers: ["flops", "rollout"],
      focusHandles: [],
      hudIndices: [1, 2, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-collapse-particles",
      kicker: "Self-Supervised Collapse",
      title: "Watching 32 Embedding Particles Collapse Under Naive MSE",
      body: "Finally, switch to **VICReg & Collapse** (`32-Particle Embedding Batch`). Each blue dot is one image embedding in 2D space, and faint purple lines join augmented pairs `(Z, Z')` of the same scene. Under **Naive MSE** (`||Z − Z'||_F²`), pulling pairs closer with zero repulsive force sucks all 32 dots straight to `(0, 0)`: loss reaches zero while every feature dies (`Status: COLLAPSED!`).",
      callout: "Without an anti-collapse constraint, minimizing pair distance shrinks all 32 embeddings into a single dead point.",
      presetPatch: {
        mode: "vicreg",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "naive_mse",
        varWeight: 0.0,
        covWeight: 0.0,
        gdSteps: 45
      },
      visibleLayers: ["particles"],
      focusHandles: [],
      hudIndices: [0, 1, 4],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-7-vicreg",
      kicker: "Anti-Collapse Math",
      title: "VICReg Variance-Covariance Forces and Singular-Value Rank",
      body: "**VICReg** rescues the 32 particles directly (complementing **Stop-Grad+EMA** from Lab `4.3`): **Invariance** matches pairs, **Variance hinge** pushes every axis std above the dashed `γ = 1.0` circle, and **Covariance penalty** pushes off-diagonal correlations to zero so axes stay distinct instead of cloning one line. On the right spectrum, **singular values `σ₁, σ₂`** measure spread along perpendicular axes, keeping **effective rank** near `2.0` (healthy 2D cloud) instead of `1.0` (flat line) or `0` (dead dot).",
      callout: "Variance hinge + covariance decorrelation keep both singular values σ₁, σ₂ active near γ = 1.0 (Effective Rank ~ 2.0).",
      presetPatch: {
        mode: "vicreg",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleLayers: ["particles", "spectrum"],
      focusHandles: [],
      hudIndices: [1, 2, 4],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "step-lam-discovery",
      title: "Genie LAM: K=4 Pure Action Discovery",
      body: "We begin inside modern world models by asking how Genie discovers discrete actions from unlabeled video alone. A Vector-Quantized bottleneck snaps frame-to-frame motions onto a tight codebook of `K = 4` black diamonds representing directional verbs. Raise **Background Clutter (σ_bg)** past `0.75` using the slider or orange ring handle to verify those 4 diamonds stay locked onto true directions.",
      tryPrompt:
        "Raise **Background Clutter (σ_bg)** to `0.75+` (via slider or the orange ring handle) and verify the 4 diamonds stay locked on the 4 directions.",
      presetPatch: {
        mode: "lam",
        codebookK: "4",
        bgNoiseAmp: 0.35,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleControls: ["bgNoiseAmp"],
      visibleLayers: ["scatter"],
      canvasStage: "lam-scatter",
      focusHandles: ["noise"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise **Background Clutter** to `σ_bg ≥ 0.75` while keeping `K = 4` Directional Purity above `75%`.",
        check: (sim, params) => {
          syncFromParams(sim, params);
          return sim.codebookK === 4 && sim.bgNoiseAmp >= 0.75 && runGenieVqVaeLam(4, sim.bgNoiseAmp).directionalPurity > 0.75;
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const r = runGenieVqVaeLam(sim.codebookK, sim.bgNoiseAmp);
          return `σ_bg=${sim.bgNoiseAmp.toFixed(2)}/0.75 · Purity=${(r.directionalPurity * 100).toFixed(0)}%`;
        }
      },
      takeaway: "A tight K=4 VQ bottleneck discovers true directional actions while discarding high-amplitude background clutter.",
      whyExplanation:
        "Even as background clutter grew, forcing transitions through only four discrete codes kept the centroids locked onto the four true movement directions. This explains how unsupervised latent action models extract playable robot and game controls purely from raw video.",
      formalization: {
        label: "Formalize: Genie VQ-VAE Latent Action Bottleneck",
        formula: "\\mathcal{L}_{\\text{VQ}} = \\|\\operatorname{sg}[e(x_{t:t+1})] - e_k\\|_2^2 + \\beta\\|e(x_{t:t+1}) - \\operatorname{sg}[e_k]\\|_2^2",
        note: "Stop-gradient $\\operatorname{sg}[\\cdot]$ freezes targets while commitment weight $\\beta$ pulls encoder outputs toward codebook entry $e_k$ ($K=4\\text{–}8$) [@bruce2024genie].",
        citations: ["bruce2024genie"]
      }
    },
    {
      id: "step-lam-overfit",
      title: "Oversized Codebooks (K=32) Memorize Noise",
      body: "Step 1 kept `K = 4` discrete codebook diamonds anchored right through heavy background clutter (`σ_bg`). Now test what happens when capacity exceeds the four true movement directions. With `K = 32` prototypes chasing only `40` noisy frame-to-frame transitions, the `28` spare diamonds memorize random background jitter inside the orange ring, splitting true verbs into fragments. Switch **VQ Codebook Size (K)** to `K=32` and watch orange **Bg Memorize** jump while green **Dir. Purity** drops.",
      tryPrompt:
        "Switch **VQ Codebook Size (K)** from `K=4` to `K=32` and watch **Bg Memorize** jump while **Dir. Purity** drops.",
      presetPatch: {
        mode: "lam",
        codebookK: "4",
        bgNoiseAmp: 0.75,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleControls: ["codebookK", "bgNoiseAmp"],
      visibleLayers: ["scatter", "sweep"],
      canvasStage: "lam-sweep",
      focusHandles: ["codebook"],
      hudIndices: [0, 1, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Switch **VQ Codebook Size** to `K = 32` under noise (`σ_bg ≥ 0.60`) to observe background noise memorization.",
        check: (sim, params) => {
          syncFromParams(sim, params);
          return sim.codebookK === 32 && sim.bgNoiseAmp >= 0.6 && runGenieVqVaeLam(32, sim.bgNoiseAmp).bgMemorization > 0.45;
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const r = runGenieVqVaeLam(sim.codebookK, sim.bgNoiseAmp);
          return `K=${sim.codebookK} · Bg Memorize=${(r.bgMemorization * 100).toFixed(0)}% · Purity=${(r.directionalPurity * 100).toFixed(0)}%`;
        }
      },
      microCheck: {
        question:
          "Why does increasing a Latent Action Model's VQ codebook from K=4 to K=32 degrade action generalization under background noise?",
        options: [
          "K=32 forces all transitions to collapse to zero displacement",
          "Excess codes memorize unpredictable background variations, fragmenting true action verbs across noisy clusters",
          "K=32 disables gradient backpropagation through the encoder",
          "Larger codebooks always reduce training reconstruction fidelity"
        ],
        correctIndex: 1,
        hint: "Compare the orange Bg Memorize bar for K=32 versus K=4 on the right chart. Where is the extra capacity going?",
        explanation:
          "With excess discrete capacity, k-means / VQ codes partition stochastic background clutter rather than controllable dynamics, lowering NMI and held-out action purity [@bruce2024genie]."
      },
      takeaway: "Oversized codebooks memorize unpredictable background jitter, fracturing action verbs and hurting held-out generalization.",
      whyExplanation:
        "Expanding the codebook to 32 entries gave the model extra capacity to carve up random background jitter into spurious clusters, cutting directional purity sharply. Choosing an appropriately tight bottleneck acts as an essential filter against unpredictable visual noise.",
      formalization: {
        label: "Formalize: Mutual Information & Code Entropy",
        formula: "\\operatorname{NMI}(A; C) = \\frac{2\\,I(A; C)}{H(A) + H(C)}, \\qquad K \\gg |A| \\implies H(C)\\uparrow,\\; \\text{Purity}\\downarrow",
        note: "Splitting each true action across noisy nuisance codes raises codebook entropy $H(C)$ without adding action information [@bruce2024genie].",
        citations: ["bruce2024genie"]
      }
    },
    {
      id: "step-factorized-tokens",
      title: "Factorized Space+Time & DreamerV4 Rollouts",
      bridgePages: [
        {
          id: "bridge-lam-to-tokens",
          kicker: "Concept Bridge",
          title: "From Discrete Action Codes to Scalable Video Tokenizers",
          body: "Steps 1 and 2 showed how a tight VQ-VAE bottleneck discovers clean actions. Next, to simulate long video clips, a transformer tokenizes T frames × (H×W) patches. Full joint 3D self-attention scales as (THW)², blowing up FLOPs and KV-cache memory. Cosmos 3 (physical world foundation model) and GAIA-4 (autonomous driving world model) both split attention into Space + Time, while DreamerV4 adds block-causal shortcut forcing to curb compounding rollout drift.",
          callout: "Factorized attention decouples spatial resolution (HW) from clip length (T), while DreamerV4 stabilizes long rollouts.",
          presetPatch: {
            mode: "tokens",
            codebookK: "4",
            bgNoiseAmp: 0.65,
            tokenizerArch: "dreamerv4",
            framesT: 20,
            spatialSide: 16,
            rolloutHorizon: 24,
            sslMethod: "vicreg",
            varWeight: 8.0,
            covWeight: 4.0,
            gdSteps: 50
          },
          visibleLayers: ["flops", "rollout"],
          canvasStage: "tokens-split",
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "After learning discrete actions, a video world model must tokenize long clips within GPU compute and KV-cache limits. Joint 3D attention scales as `(THW)²`, whereas factorized Space+Time attention (`Cosmos 3`, `GAIA-4`, `DreamerV4`) splits spatial and temporal passes. Select **DreamerV4** and raise **Clip Frames (T)** to `24+` to damp rollout drift and beat `10×` speedup.",
      tryPrompt:
        "Select **DreamerV4** and raise **Clip Frames (T)** to `24+` to compare FLOP savings and block-causal rollout stability.",
      presetPatch: {
        mode: "tokens",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "cosmos3",
        framesT: 12,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "vicreg",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 50
      },
      visibleControls: ["tokenizerArch", "framesT", "rolloutHorizon"],
      visibleLayers: ["flops", "rollout"],
      canvasStage: "tokens-split",
      focusHandles: ["frames", "horizon"],
      hudIndices: [0, 1, 2, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Select **DreamerV4** and raise **Clip Frames** to `T ≥ 24` to achieve `> 10×` attention speedup with damped drift.",
        check: (sim, params) => {
          syncFromParams(sim, params);
          const arch = String(params.tokenizerArch ?? "cosmos3") as TokenizerArch;
          const sc = computeTokenizerScaling({
            arch,
            framesT: sim.framesT,
            spatialGridSide: Number(params.spatialSide ?? 16),
            rolloutHorizon: sim.rolloutHorizon
          });
          return arch === "dreamerv4" && sim.framesT >= 24 && sc.flopReductionFactor > 10;
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const arch = String(params.tokenizerArch ?? "cosmos3") as TokenizerArch;
          const sc = computeTokenizerScaling({
            arch,
            framesT: sim.framesT,
            spatialGridSide: Number(params.spatialSide ?? 16),
            rolloutHorizon: sim.rolloutHorizon
          });
          return `${arch} · T=${Math.round(sim.framesT)}/24 · Speedup=${sc.flopReductionFactor.toFixed(1)}×`;
        }
      },
      takeaway: "Factorized Space+Time attention cuts quadratic token FLOPs while block-causal shortcuts curb autoregressive rollout drift.",
      whyExplanation:
        "Separating joint 3D attention into factorized space and time passes slashed compute costs by more than an order of magnitude as clip length grew, while block-causal shortcuts prevented rollout error from compounding. These architectural designs make multi-second video world models practical on real GPUs.",
      formalization: {
        label: "Formalize: Joint 3D vs Factorized Attention FLOPs",
        formula: "\\text{FLOPs}_{\\text{joint}} \\propto (T H W)^2 \\;\\gg\\; \\text{FLOPs}_{\\text{fact}} \\propto T(HW)^2 + HW\\,T^2",
        note: "Cosmos 3 [@cosmos3_2026], GAIA [@wayvegaia], and DreamerV4 [@dreamerv4_2025] pair factorized attention with block-causal shortcut forcing.",
        citations: ["cosmos3_2026", "dreamerv4_2025", "wayvegaia"]
      }
    },
    {
      id: "step-vicreg-collapse",
      title: "Live Collapse: Naive MSE vs VICReg",
      bridgePages: [
        {
          id: "bridge-tokens-to-vicreg",
          kicker: "Concept Bridge",
          title: "Preventing Representation Collapse: VICReg vs Stop-Grad+EMA",
          body: "Decoder-free encoders face collapse if Naive MSE pulls augmented views together with no anchor. There are two main defenses (both selectable in the dropdown!): Stop-Grad+EMA freezes an asymmetric moving-average target copy (like V-JEPA 2.1), whereas VICReg keeps a single symmetric encoder healthy through explicit batch losses: Variance (weight μ) keeps each axis std above hinge floor γ = 1.0, and Covariance (weight ν) decorrelates axes so Effective Rank stays near 2.0.",
          callout: "Watch Naive MSE suck all 32 particles into a single dead dot before VICReg (or Stop-Grad+EMA) restores isotropic spread.",
          presetPatch: {
            mode: "vicreg",
            codebookK: "4",
            bgNoiseAmp: 0.65,
            tokenizerArch: "cosmos3",
            framesT: 16,
            spatialSide: 16,
            rolloutHorizon: 24,
            sslMethod: "naive_mse",
            varWeight: 8.0,
            covWeight: 4.0,
            gdSteps: 45
          },
          visibleLayers: ["particles", "spectrum"],
          canvasStage: "vicreg-live",
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Without a pixel decoder, **Naive `MSE`** (`||Z − Z'||_F²`) collapses all `32` particles to `(0, 0)`: a constant output scores zero pair loss while erasing every feature. **`VICReg`** (Variance-Invariance-Covariance regularization) keeps one symmetric encoder healthy via pair invariance, a variance hinge (weight `μ`) restoring unit spread around dashed **`γ = 1.0`**, and covariance decorrelation, contrasting with Lab `4.3`'s asymmetric **`Stop-Grad+EMA`** target. Switch **Anti-Collapse Objective** to **VICReg** (`μ >= 4`).",
      tryPrompt:
        "Switch **Anti-Collapse Objective** from **Naive MSE** to **VICReg** (`μ ≥ 4`) and watch `σ₁, σ₂` expand back to the `γ = 1.0` circle.",
      presetPatch: {
        mode: "vicreg",
        codebookK: "4",
        bgNoiseAmp: 0.65,
        tokenizerArch: "cosmos3",
        framesT: 16,
        spatialSide: 16,
        rolloutHorizon: 24,
        sslMethod: "naive_mse",
        varWeight: 8.0,
        covWeight: 4.0,
        gdSteps: 55
      },
      visibleControls: ["sslMethod", "varWeight", "gdSteps"],
      visibleLayers: ["particles", "spectrum"],
      canvasStage: "vicreg-live",
      focusHandles: ["varWeight", "gdSteps"],
      hudIndices: [0, 1, 2, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Switch to **VICReg** with `μ ≥ 4.0` so both singular values stay isotropic (`σ₂ > 0.50`, Effective Rank `> 1.7`).",
        check: (sim, params) => {
          syncFromParams(sim, params);
          const ssl = getSslState(sim, params);
          return sim.sslMethod === "vicreg" && sim.varWeight >= 4.0 && ssl.singularValues[1] > 0.5 && ssl.effectiveRank > 1.7;
        },
        progressText: (sim, params) => {
          syncFromParams(sim, params);
          const ssl = getSslState(sim, params);
          return `${sim.sslMethod} · σ₂=${ssl.singularValues[1].toFixed(2)} · Rank=${ssl.effectiveRank.toFixed(2)}/2.0`;
        }
      },
      takeaway: "VICReg prevents representation collapse by combining view invariance with a hinge variance floor and covariance decorrelation.",
      whyExplanation:
        "Switching from naive MSE to VICReg rescued all 32 particles from collapsing to the origin and restored full two-dimensional rank. Enforcing a minimum variance per feature axis and penalizing cross-correlations lets self-supervised world models learn rich state representations without needing a pixel decoder.",
      formalization: {
        label: "Formalize: VICReg Variance-Invariance-Covariance",
        formula: "\\mathcal{L}_{\\text{VICReg}} = \\lambda\\|Z - Z'\\|_F^2 + \\mu\\sum_{j=1}^d \\max(0, \\gamma - \\sqrt{\\operatorname{Var}(Z_{\\cdot j}) + \\epsilon}) + \\nu\\sum_{i \\neq j} C_{ij}(Z)^2",
        note: "Frobenius norm $\\|\\cdot\\|_F$ sums squared pair differences while small $\\epsilon > 0$ stabilizes the square root near zero variance, complementing V-JEPA 2.1 [@bardes2022vicreg; @vjepa21_2026].",
        citations: ["bardes2022vicreg", "vjepa21_2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab47-q1",
      kicker: "Concept Check",
      title: "Why Tight VQ-VAE Bottlenecks Discover Actions",
      question:
        "In Genie's Latent Action Model (LAM), why does a tiny K = 4 discrete codebook isolate true directional movement verbs right through heavy background clutter?",
      options: [
        "VQ-VAE layers delete all pixels containing background texture before encoding.",
        "With only 4 codes available, the information bottleneck spends capacity on the dominant predictable agent motions instead of random jitter.",
        "Codebook size K = 4 guarantees exact joystick torque recovery in Newtons.",
        "Smaller codebooks always increase entropy H(C) toward infinity."
      ],
      correctIndex: 1,
      hint: "Compare what 4 codebook centroids can represent versus 32 centroids when 4 true action directions exist.",
      explanation:
        "Scarce codebook capacity forces VQ clustering onto the low-dimensional controllable displacement modes rather than high-entropy background noise.",
      presetPatch: { mode: "lam", codebookK: "4", bgNoiseAmp: 0.75, tokenizerArch: "cosmos3", framesT: 16, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["scatter"],
      canvasStage: "lam-scatter",
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q2",
      kicker: "Concept Check",
      title: "Factorized Space+Time vs Joint 3D Attention Cost",
      question:
        "For a video clip of T frames and HW spatial patches per frame, how does factorized Space+Time attention reduce cost compared to joint 3D attention?",
      options: [
        "It drops temporal attention entirely so frames cannot interact.",
        "It replaces all neural weights with fixed discrete VQ centroids.",
        "It lowers scaling from (THW)² down to T(HW)² + HW·T², cutting FLOPs by an order of magnitude on long clips.",
        "It forces clip length T to remain strictly below 4 frames."
      ],
      correctIndex: 2,
      hint: "Compare the exponents of T and HW in (THW)² versus T(HW)² + HW·T².",
      explanation:
        "Separating spatial self-attention per frame from temporal attention per spatial patch removes the cross-multiplication T²(HW)² bottleneck.",
      presetPatch: { mode: "tokens", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "dreamerv4", framesT: 24, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["flops", "rollout"],
      canvasStage: "tokens-split",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q3",
      kicker: "Concept Check",
      title: "What Happens Under Naive MSE Embedding Training",
      question:
        "If you train a self-supervised decoder-free encoder using only the invariance loss ||Z - Z'||² (Naive MSE, with μ = 0 and ν = 0), what do the 32 particles do?",
      options: [
        "They spread uniformly around the unit sphere γ = 1.0.",
        "They split into exactly 4 directional action clusters automatically.",
        "They bounce chaotically toward infinity.",
        "They collapse straight to the origin (zero variance, effective rank drops) because a constant embedding trivially achieves zero MSE."
      ],
      correctIndex: 3,
      hint: "Ask what vector Z satisfies ||Z - Z'||² = 0 identically for every pair of augmented views.",
      explanation:
        "Without a variance hinge or asymmetric stop-gradient target, mapping every input to the same constant vector collapses the representation completely.",
      presetPatch: { mode: "vicreg", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "cosmos3", framesT: 16, spatialSide: 16, rolloutHorizon: 24, sslMethod: "naive_mse", varWeight: 0.0, covWeight: 0.0, gdSteps: 55 },
      visibleLayers: ["particles", "spectrum"],
      canvasStage: "vicreg-live",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q4",
      kicker: "Concept Check",
      title: "Purpose of VICReg's Covariance Penalty",
      question:
        "In VICReg, the Variance term prevents particles from shrinking to zero. What distinct failure mode does the off-diagonal Covariance term ν * Σ_{i≠j} C_{ij}(Z)² prevent?",
      options: [
        "Informational collapse where all feature axes become identical copies of one dimension (effective rank collapses near 1.0).",
        "Constant-output collapse where every particle shrinks to (0, 0).",
        "Oversized VQ codebooks memorizing pixel textures.",
        "Joint 3D attention KV-cache overflow on long clips."
      ],
      correctIndex: 0,
      hint: "Imagine 2 features that both satisfy std = 1.0, yet satisfy z₂ = z₁ identically.",
      explanation:
        "If two embedding axes stay correlated, they encode the exact same information; penalizing off-diagonal covariances pushes the spectrum to full isotropic rank.",
      presetPatch: { mode: "vicreg", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "cosmos3", framesT: 16, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["particles", "spectrum"],
      canvasStage: "vicreg-live",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q5",
      kicker: "Concept Check",
      title: "DreamerV4 Block-Causal Shortcut Forcing",
      question:
        "Why does DreamerV4 combine factorized Space+Time tokenization with block-causal shortcut forcing over 24+ frame rollouts?",
      options: [
        "To eliminate the need for actions during video generation.",
        "To damp compounding autoregressive rollout drift while keeping long-horizon attention FLOPs low.",
        "To disable variance regularization during inference.",
        "To force joint 3D KV-cache memory to scale quadratically."
      ],
      correctIndex: 1,
      hint: "Inspect both the FLOP reduction bar and the multi-step rollout drift curve on Tokens mode.",
      explanation:
        "Factorized attention saves >10x FLOPs on long clips, while block-causal shortcut forcing curbs error accumulation over extended imagined horizons.",
      presetPatch: { mode: "tokens", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "dreamerv4", framesT: 24, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["flops", "rollout"],
      canvasStage: "tokens-split",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-genie-vq",
      title: "Genie Spatiotemporal LAM & VQ-VAE Bottleneck",
      category: "architecture",
      markdown:
        "Genie learns unsupervised latent actions $z_t \\in \\{1, \\dots, K\\}$ from passive video via a spatiotemporal transformer encoder and VQ codebook commitment loss. Keeping $K$ compact acts as an information bottleneck against stochastic background clutter [@bruce2024genie].",
      formula: "\\mathcal{L}_{\\text{VQ}} = \\|\\operatorname{sg}[e(x_{t:t+1})] - e_k\\|_2^2 + \\beta \\|e(x_{t:t+1}) - \\operatorname{sg}[e_k]\\|_2^2",
      citations: ["bruce2024genie"]
    },
    {
      id: "dd-factorized-st",
      title: "Joint 3D vs Factorized Space+Time & Block-Causal Rollouts",
      category: "systems",
      markdown:
        "Splitting full $(T\\cdot HW)^2$ attention into spatial ($T\\cdot(HW)^2$) and temporal ($HW\\cdot T^2$) layers reduces quadratic cost by roughly $\\frac{T\\cdot HW}{T+HW}$, while DreamerV4 block-causal shortcut forcing stabilizes multi-step latent imagination [@cosmos3_2026] [@dreamerv4_2025].",
      formula: "\\text{FLOPs}_{\\text{joint}} \\propto (T H W)^2 \\;\\gg\\; \\text{FLOPs}_{\\text{fact}} \\propto T(HW)^2 + HW\\,T^2",
      citations: ["cosmos3_2026", "dreamerv4_2025", "wayvegaia"]
    },
    {
      id: "dd-vicreg-eq",
      title: "VICReg Variance-Invariance-Covariance Objective",
      category: "theory",
      markdown:
        "VICReg [@bardes2022vicreg] avoids EMA momentum encoders by directly constraining each batch embedding matrix $Z \\in \\mathbb{R}^{N\\times d}$ to match pairs ($L_{\\text{inv}}$), keep per-axis std above $\\gamma$ ($L_{\\text{var}}$), and whiten off-diagonal covariances ($L_{\\text{cov}}$), complementing V-JEPA 2.1's stop-gradient EMA target [@vjepa21_2026].",
      formula: "\\mathcal{L}_{\\text{VICReg}} = \\lambda\\|Z - Z'\\|_F^2 + \\mu\\sum_{j=1}^d \\max(0, \\gamma - \\sqrt{\\operatorname{Var}(Z_{\\cdot j}) + \\epsilon}) + \\nu\\sum_{i \\neq j} C_{ij}(Z)^2",
      citations: ["bardes2022vicreg", "vjepa21_2026"]
    }
  ],
  initSim: (params): Lab47Sim => ({
    bgNoiseAmp: Number(params.bgNoiseAmp ?? 0.65),
    lastParamNoise: Number(params.bgNoiseAmp ?? 0.65),
    codebookK: snapK(Number(params.codebookK ?? 4)),
    lastParamK: snapK(Number(params.codebookK ?? 4)),
    framesT: Number(params.framesT ?? 16),
    lastParamFramesT: Number(params.framesT ?? 16),
    rolloutHorizon: Number(params.rolloutHorizon ?? 24),
    lastParamHorizon: Number(params.rolloutHorizon ?? 24),
    varWeight: Number(params.varWeight ?? 8.0),
    lastParamVarWeight: Number(params.varWeight ?? 8.0),
    gdSteps: Math.round(Number(params.gdSteps ?? 50)),
    lastParamGdSteps: Number(params.gdSteps ?? 50),
    sslMethod: String(params.sslMethod ?? "vicreg") as SslMethod
  }),
  resetSim: (sim, params) => {
    const fresh = lab47GenieTokenizersVicreg.initSim(params);
    Object.assign(sim, fresh);
  },
  stepSim: (sim, dt, params) => {
    syncFromParams(sim, params);
    const mode = String(params.mode ?? "lam") as Lab47Mode;
    if (mode === "vicreg") {
      sim.gdSteps = (sim.gdSteps + dt * 16) % 92;
    }
  },
  getHud: (sim, params): HudMetric[] => {
    syncFromParams(sim, params);
    const mode = String(params.mode ?? "lam") as Lab47Mode;

    if (mode === "lam") {
      const res = runGenieVqVaeLam(sim.codebookK, sim.bgNoiseAmp);
      return [
        { label: "Codebook K", value: `${res.codebookSize}`, tone: "purple" },
        {
          label: "Dir. Purity",
          value: `${(res.directionalPurity * 100).toFixed(0)}%`,
          tone: res.directionalPurity > 0.72 ? "green" : "orange"
        },
        {
          label: "Held-Out Acc",
          value: `${(res.heldOutAccuracy * 100).toFixed(0)}%`,
          tone: res.heldOutAccuracy > 0.75 ? "blue" : "red"
        },
        {
          label: "NMI I(A;C)",
          value: res.nmi.toFixed(2),
          tone: res.nmi > 0.75 ? "green" : "amber"
        },
        {
          label: "Bg Memorize",
          value: `${(res.bgMemorization * 100).toFixed(0)}%`,
          tone: res.bgMemorization > 0.45 ? "red" : "green"
        }
      ];
    }

    if (mode === "tokens") {
      const arch = String(params.tokenizerArch ?? "cosmos3") as TokenizerArch;
      const spatialSide = Number(params.spatialSide ?? 16);
      const sc = computeTokenizerScaling({
        arch,
        framesT: sim.framesT,
        spatialGridSide: spatialSide,
        rolloutHorizon: sim.rolloutHorizon
      });
      return [
        { label: "Joint 3D Attn", value: formatFlops(sc.joint3dAttnFlops), tone: "red" },
        { label: "Factorized", value: formatFlops(sc.factorizedAttnFlops), tone: "blue" },
        { label: "Speedup", value: `${sc.flopReductionFactor.toFixed(1)}×`, tone: "green" },
        { label: "Joint KV", value: `${sc.jointKvCacheMb.toFixed(0)} MB`, tone: "amber" },
        {
          label: `Drift@H=${sim.rolloutHorizon}`,
          value: `${sc.finalBlockCausalErr.toFixed(2)}`,
          unit: `vs ${sc.finalArErr.toFixed(2)} AR`,
          tone: "purple"
        }
      ];
    }

    const ssl = getSslState(sim, params);
    const collapsed = ssl.singularValues[1] < 0.15;
    return [
      {
        label: "Objective",
        value:
          ssl.method === "naive_mse"
            ? "Naive MSE"
            : ssl.method === "vicreg"
            ? "VICReg"
            : "EMA+SG",
        tone: collapsed ? "red" : "green"
      },
      {
        label: "σ₁ / σ₂",
        value: `${ssl.singularValues[0].toFixed(2)} / ${ssl.singularValues[1].toFixed(2)}`,
        tone: collapsed ? "red" : "blue"
      },
      {
        label: "Eff. Rank",
        value: `${ssl.effectiveRank.toFixed(2)}`,
        unit: "/ 2.0",
        tone: ssl.effectiveRank > 1.7 ? "purple" : "red"
      },
      {
        label: "L_inv",
        value: ssl.invarianceLoss.toFixed(3),
        tone: "ink"
      },
      {
        label: "Status",
        value: collapsed ? "COLLAPSED!" : "Isotropic ✓",
        tone: collapsed ? "red" : "green"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    syncFromParams(state.sim, state.params);
    const mode = String(state.params.mode ?? "lam") as Lab47Mode;

    const showLeft =
      mode === "lam"
        ? hasLayer(state, "scatter")
        : mode === "tokens"
        ? hasLayer(state, "flops")
        : hasLayer(state, "particles");
    const showRight =
      mode === "lam"
        ? hasLayer(state, "sweep")
        : mode === "tokens"
        ? hasLayer(state, "rollout")
        : hasLayer(state, "spectrum");

    const layout = computeTwoPanelLayout(safe, showLeft, showRight);
    const prevLayout = state.sim.lastLayout;
    const li =
      prevLayout?.li &&
      Math.abs(prevLayout.li.fullW - layout.left.w) < 2 &&
      Math.abs(prevLayout.li.fullH - layout.left.h) < 2
        ? prevLayout.li
        : computePanelInner(layout.left);
    const ri =
      prevLayout?.ri &&
      Math.abs(prevLayout.ri.fullW - layout.right.w) < 2 &&
      Math.abs(prevLayout.ri.fullH - layout.right.h) < 2
        ? prevLayout.ri
        : computePanelInner(layout.right);
    state.sim.lastLayout = { ...layout, li, ri };

    if (mode === "lam") {
      const out: DragHandle[] = [];
      if (showLeft && isHandleFocused(state, "noise")) {
        const plotCx = li.cx;
        const plotCy = li.cy;
        const plotScale = Math.min(li.w * 0.34, li.h * 0.34);
        const clutterR = clamp(Math.max(0.18, state.sim.bgNoiseAmp) * plotScale * 0.75, 22, plotScale * 0.92);
        out.push({
          id: "noise",
          x: plotCx + clutterR,
          y: plotCy,
          radius: 8,
          label: `σ_bg=${state.sim.bgNoiseAmp.toFixed(2)}`
        });
      }

      if (showRight && isHandleFocused(state, "codebook")) {
        const pillsTopOffset = ri.w < 230 ? 44 : 24;
        const chartX = ri.x + 22;
        const chartY = ri.y + pillsTopOffset;
        const chartW = Math.max(40, ri.w - 32);
        const groupW = chartW / 4;
        const kIdx = K_CHOICES.indexOf(state.sim.codebookK as 2 | 4 | 8 | 32);
        const safeKIdx = kIdx >= 0 ? kIdx : 1;
        const gx = chartX + safeKIdx * groupW + groupW * 0.5;
        out.push({
          id: "codebook",
          x: gx,
          y: chartY + 6,
          radius: 8,
          label: `K=${state.sim.codebookK}`
        });
      }

      return out;
    }

    if (mode === "tokens") {
      const tRailX0 = li.x + 20;
      const tRailX1 = li.x + li.w - 20;
      const tRailY = li.y + li.h - 12;
      const tFrac = clamp((state.sim.framesT - 4) / 28, 0, 1);

      const hRailX0 = ri.x + 30;
      const hRailW = Math.max(40, ri.w - 44);
      const hRailY = ri.y + ri.h - 12;
      const hFrac = clamp((state.sim.rolloutHorizon - 6) / 42, 0, 1);
      const out: DragHandle[] = [];

      if (showLeft && isHandleFocused(state, "frames")) {
        out.push({
          id: "frames",
          x: tRailX0 + tFrac * (tRailX1 - tRailX0),
          y: tRailY,
          radius: 8,
          label: `T=${Math.round(state.sim.framesT)}`
        });
      }
      if (showRight && isHandleFocused(state, "horizon")) {
        out.push({
          id: "horizon",
          x: hRailX0 + hFrac * hRailW,
          y: hRailY,
          radius: 8,
          label: `H=${Math.round(state.sim.rolloutHorizon)}`
        });
      }
      return out;
    }

    // Mode C: vicreg
    const vRailX0 = li.x + 20;
    const vRailX1 = li.x + li.w - 20;
    const vRailY = li.y + li.h - 12;
    const vFrac = clamp(state.sim.varWeight / 14, 0, 1);

    const gRailX0 = ri.x + 28;
    const gRailW = Math.max(40, ri.w - 42);
    const gRailY = ri.y + ri.h - 12;
    const gFrac = clamp(state.sim.gdSteps / 90, 0, 1);
    const out: DragHandle[] = [];

    if (showLeft && isHandleFocused(state, "varWeight")) {
      out.push({
        id: "varWeight",
        x: vRailX0 + vFrac * (vRailX1 - vRailX0),
        y: vRailY,
        radius: 8,
        label: `μ_var=${state.sim.varWeight.toFixed(1)}`
      });
    }
    if (showRight && isHandleFocused(state, "gdSteps")) {
      out.push({
        id: "gdSteps",
        x: gRailX0 + gFrac * gRailW,
        y: gRailY,
        radius: 8,
        label: `Step ${Math.round(state.sim.gdSteps)}`
      });
    }
    return out;
  },
  onDrag: (handleId, ctx, sim) => {
    const layout = sim.lastLayout ?? computeTwoPanelLayout(ctx.safe, true, true);
    const li = sim.lastLayout?.li ?? computePanelInner(layout.left);
    const ri = sim.lastLayout?.ri ?? computePanelInner(layout.right);

    if (handleId === "noise") {
      const plotCx = li.cx;
      const plotCy = li.cy;
      const plotScale = Math.min(li.w * 0.34, li.h * 0.34);
      const dist = Math.hypot(ctx.x - plotCx, ctx.y - plotCy);
      sim.bgNoiseAmp = clamp(Math.round((dist / Math.max(12, plotScale * 0.75)) * 20) * 0.05, 0, 1.1);
    } else if (handleId === "codebook") {
      const chartX = ri.x + 22;
      const chartW = Math.max(40, ri.w - 32);
      const frac = clamp((ctx.x - chartX) / Math.max(20, chartW), 0, 0.999);
      const idx = Math.floor(frac * 4);
      sim.codebookK = K_CHOICES[clamp(idx, 0, 3)];
    } else if (handleId === "frames") {
      const tRailX0 = li.x + 20;
      const tRailX1 = li.x + li.w - 20;
      const frac = clamp((ctx.x - tRailX0) / Math.max(20, tRailX1 - tRailX0), 0, 1);
      sim.framesT = 4 + Math.round(frac * 14) * 2;
    } else if (handleId === "horizon") {
      const hRailX0 = ri.x + 30;
      const hRailW = Math.max(40, ri.w - 44);
      const frac = clamp((ctx.x - hRailX0) / Math.max(20, hRailW), 0, 1);
      sim.rolloutHorizon = 6 + Math.round(frac * 42);
    } else if (handleId === "varWeight") {
      const vRailX0 = li.x + 20;
      const vRailX1 = li.x + li.w - 20;
      const frac = clamp((ctx.x - vRailX0) / Math.max(20, vRailX1 - vRailX0), 0, 1);
      sim.varWeight = Math.round(frac * 28) * 0.5;
    } else if (handleId === "gdSteps") {
      const gRailX0 = ri.x + 28;
      const gRailW = Math.max(40, ri.w - 42);
      const frac = clamp((ctx.x - gRailX0) / Math.max(20, gRailW), 0, 1);
      sim.gdSteps = Math.round(frac * 90);
    }
  },
  draw: (ctx, safe, state) => {
    syncFromParams(state.sim, state.params);
    const mode = String(state.params.mode ?? "lam") as Lab47Mode;

    const showLeft =
      mode === "lam"
        ? hasLayer(state, "scatter")
        : mode === "tokens"
        ? hasLayer(state, "flops")
        : hasLayer(state, "particles");
    const showRight =
      mode === "lam"
        ? hasLayer(state, "sweep")
        : mode === "tokens"
        ? hasLayer(state, "rollout")
        : hasLayer(state, "spectrum");

    const layout = computeTwoPanelLayout(safe, showLeft, showRight);
    const { left, right } = layout;
    let liBox: SafeRect | undefined;
    let riBox: SafeRect | undefined;

    if (mode === "lam") {
      const res = runGenieVqVaeLam(state.sim.codebookK, state.sim.bgNoiseAmp);

      if (showLeft) {
        const li = drawPanelFrame(
          ctx,
          left.x,
          left.y,
          left.w,
          left.h,
          "Genie VQ-VAE Action Space (40 Transitions)",
          `K=${res.codebookSize} codes · σ_bg=${state.sim.bgNoiseAmp.toFixed(2)}`,
          PALETTE.purple
        );
        liBox = li;

        ctx.save();
        ctx.beginPath();
        ctx.rect(li.x, li.y, li.w, li.h);
        ctx.clip();

        const plotCx = li.cx;
        const plotCy = li.cy;
        const plotScale = Math.min(li.w * 0.34, li.h * 0.34);

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(li.x + 12, plotCy);
        ctx.lineTo(li.x + li.w - 12, plotCy);
        ctx.moveTo(plotCx, li.y + 12);
        ctx.lineTo(plotCx, li.y + li.h - 12);
        ctx.stroke();

        const clutterR = clamp(Math.max(0.18, state.sim.bgNoiseAmp) * plotScale * 0.75, 22, plotScale * 0.92);
        ctx.beginPath();
        ctx.arc(plotCx, plotCy, clutterR, 0, Math.PI * 2);
        ctx.strokeStyle = state.sim.bgNoiseAmp > 0.02 ? "rgba(235, 104, 52, 0.36)" : "rgba(148, 163, 184, 0.25)";
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        for (const tr of res.transitions) {
          const px = plotCx + tr.deltaPos[0] * plotScale + tr.bgNoise[0] * plotScale * 0.28;
          const py = plotCy - tr.deltaPos[1] * plotScale + tr.bgNoise[1] * plotScale * 0.28;
          const cent = res.centroids[tr.assignedCode];
          const cx = plotCx + cent[0] * plotScale;
          const cy = plotCy - cent[1] * plotScale;

          ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
          ctx.lineWidth = 0.9;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(cx, cy);
          ctx.stroke();

          ctx.fillStyle = VERB_COLORS[tr.trueVerb];
          ctx.beginPath();
          ctx.arc(px, py, 3.8, 0, Math.PI * 2);
          ctx.fill();
        }

        for (let k = 0; k < res.centroids.length; k++) {
          const cent = res.centroids[k];
          const cx = plotCx + cent[0] * plotScale;
          const cy = plotCy - cent[1] * plotScale;
          ctx.fillStyle = PALETTE.ink;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(cx, cy - 6);
          ctx.lineTo(cx + 6, cy);
          ctx.lineTo(cx, cy + 6);
          ctx.lineTo(cx - 6, cy);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }

        drawBadge(ctx, "Right", li.x + li.w - 28, plotCy - 16, PALETTE.blue, { bounds: li });
        drawBadge(ctx, "Left", li.x + 26, plotCy - 16, PALETTE.orange, { bounds: li });
        drawBadge(ctx, "Up", plotCx + 26, li.y + 14, PALETTE.green, { bounds: li });
        drawBadge(ctx, "Down", plotCx + 28, li.y + li.h - 14, PALETTE.purple, { bounds: li });
        ctx.restore();
      }

      if (showRight) {
        const ri = drawPanelFrame(
          ctx,
          right.x,
          right.y,
          right.w,
          right.h,
          "Codebook Sweep: Purity vs Noise Memorization",
          "K=4..8 recovers actions; K=32 overfits",
          PALETTE.blue
        );
        riBox = ri;

        ctx.save();
        ctx.beginPath();
        ctx.rect(ri.x, ri.y, ri.w, ri.h);
        ctx.clip();

        const pillsH = drawPillRow(
          ctx,
          [
            { text: "■ Dir. Purity", color: PALETTE.green, border: PALETTE.green + "55" },
            { text: "■ Bg Memorize", color: PALETTE.orange, border: PALETTE.orange + "55" }
          ],
          ri.x,
          ri.y + 10,
          ri.w,
          { align: "center", rowH: 19, gapX: 6 }
        );

        const sweep = K_CHOICES.map((k) => runGenieVqVaeLam(k, state.sim.bgNoiseAmp));
        const chartX = ri.x + 22;
        const chartY = ri.y + pillsH + 8;
        const chartW = Math.max(40, ri.w - 32);
        const chartH = Math.max(28, ri.y + ri.h - chartY - 22);

        ctx.strokeStyle = PALETTE.soft;
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
          const gy = chartY + (g / 4) * chartH;
          ctx.beginPath();
          ctx.moveTo(chartX, gy);
          ctx.lineTo(chartX + chartW, gy);
          ctx.stroke();
        }

        const groupW = chartW / 4;
        const bw = Math.max(6, Math.min(22, groupW * 0.28));
        for (let i = 0; i < sweep.length; i++) {
          const item = sweep[i];
          const gx = chartX + i * groupW + groupW * 0.5;
          const isSelected = item.codebookSize === state.sim.codebookK;

          if (isSelected) {
            drawRoundedBox(ctx, gx - groupW * 0.42, chartY - 4, groupW * 0.84, chartH + 22, 8, {
              fill: "rgba(98, 80, 214, 0.08)",
              stroke: PALETTE.purple,
              lineWidth: 1.2
            });
          }

          const hPurity = item.directionalPurity * chartH;
          const hMem = item.bgMemorization * chartH;

          ctx.fillStyle = PALETTE.green;
          ctx.fillRect(gx - bw - 1.5, chartY + chartH - hPurity, bw, hPurity);

          ctx.fillStyle = PALETTE.orange;
          ctx.fillRect(gx + 1.5, chartY + chartH - hMem, bw, hMem);

          ctx.font = '700 10px ui-monospace, monospace';
          ctx.fillStyle = isSelected ? PALETTE.purple : PALETTE.ink;
          ctx.textAlign = "center";
          ctx.fillText(`K=${item.codebookSize}`, gx, chartY + chartH + 13);
        }
        ctx.restore();
      }
    } else if (mode === "tokens") {
      const arch = String(state.params.tokenizerArch ?? "cosmos3") as TokenizerArch;
      const spatialSide = Number(state.params.spatialSide ?? 16);
      const sc = computeTokenizerScaling({
        arch,
        framesT: state.sim.framesT,
        spatialGridSide: spatialSide,
        rolloutHorizon: state.sim.rolloutHorizon
      });

      if (showLeft) {
        const showFramesRail = isHandleFocused(state, "frames");
        const li = drawPanelFrame(
          ctx,
          left.x,
          left.y,
          left.w,
          left.h,
          "Joint 3D (THW)² vs Factorized T(HW)²+HWT²",
          `${sc.flopReductionFactor.toFixed(1)}× reduction · ${sc.totalTokens} tokens`,
          PALETTE.blue
        );
        liBox = li;

        ctx.save();
        ctx.beginPath();
        ctx.rect(li.x, li.y, li.w, li.h);
        ctx.clip();

        const railBandH = showFramesRail ? 28 : 4;
        const availH = Math.max(60, li.h - railBandH - 6);
        const topBadgeY = li.y + 10;
        drawBadge(
          ctx,
          arch === "dreamerv4" ? "Block-Causal Latent Shortcuts" : "Factorized Space + Time",
          li.cx,
          topBadgeY,
          arch === "dreamerv4" ? PALETTE.green : PALETTE.blue,
          { bounds: li }
        );

        const gridY = li.y + 24;
        const gridH = clamp(Math.floor(availH * 0.34), 24, 52);
        const numShowFrames = Math.min(6, Math.max(3, Math.round(sc.framesT / 4)));
        const boxW = Math.min(gridH - 4, Math.max(18, (li.w - 40 - (numShowFrames - 1) * 10) / numShowFrames));
        const totalStripW = numShowFrames * boxW + (numShowFrames - 1) * 10;
        const startX = li.x + (li.w - totalStripW) * 0.5;

        for (let f = 0; f < numShowFrames; f++) {
          const fx = startX + f * (boxW + 10);
          const fy = gridY + Math.max(0, (gridH - boxW) * 0.5);
          drawRoundedBox(ctx, fx, fy, boxW, boxW, 5, {
            fill: arch === "dreamerv4" && f % 2 === 0 ? "rgba(27, 175, 122, 0.12)" : "#f8fafc",
            stroke: arch === "dreamerv4" ? PALETTE.green : PALETTE.blue,
            lineWidth: 1.2
          });
          ctx.save();
          ctx.strokeStyle = "rgba(42, 120, 214, 0.28)";
          ctx.lineWidth = 0.7;
          for (let k = 1; k <= 3; k++) {
            const d = (k / 4) * boxW;
            ctx.beginPath();
            ctx.moveTo(fx + d, fy);
            ctx.lineTo(fx + d, fy + boxW);
            ctx.moveTo(fx, fy + d);
            ctx.lineTo(fx + boxW, fy + d);
            ctx.stroke();
          }
          ctx.restore();
          if (f < numShowFrames - 1) {
            drawArrow(ctx, fx + boxW + 1, fy + boxW * 0.5, fx + boxW + 9, fy + boxW * 0.5, {
              color: PALETTE.purple,
              headLen: 4.5,
              lineWidth: 1.2
            });
          }
        }

        const barTop = gridY + gridH + 8;
        const barAvailH = Math.max(36, li.y + li.h - railBandH - barTop - 4);
        const rowStep = clamp(Math.floor(barAvailH / 3), 14, 24);
        const barH = Math.max(9, rowStep - 6);
        const bars = [
          { label: "Joint 3D", flops: sc.joint3dAttnFlops, color: PALETTE.red },
          { label: "Factorized", flops: sc.factorizedAttnFlops, color: PALETTE.blue },
          { label: "DreamerV4", flops: sc.dreamerShortcutFlops, color: PALETTE.green }
        ];
        const maxLog = 14.5;
        const minLog = 7.0;
        const labelW = li.w < 260 ? 64 : 78;
        const valW = li.w < 260 ? 48 : 56;
        const barLeft = li.x + labelW;
        const barMaxW = Math.max(32, li.w - labelW - valW - 10);

        bars.forEach((b, idx) => {
          const y = barTop + idx * rowStep;
          const frac = clamp((Math.log10(b.flops) - minLog) / (maxLog - minLog), 0.08, 1);
          ctx.font = '600 9px Inter, ui-sans-serif, sans-serif';
          ctx.fillStyle = PALETTE.ink;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(b.label, li.x + 6, y + barH * 0.5, labelW - 10);

          drawRoundedBox(ctx, barLeft, y, barMaxW, barH, 4, { fill: "#f1f5f9", stroke: PALETTE.line });
          drawRoundedBox(ctx, barLeft, y, barMaxW * frac, barH, 4, { fill: b.color });

          ctx.font = '600 8.8px ui-monospace, monospace';
          ctx.fillStyle = PALETTE.ink;
          ctx.textAlign = "right";
          ctx.fillText(formatFlops(b.flops), li.x + li.w - 6, y + barH * 0.5);
        });

        if (showFramesRail) {
          const tRailX0 = li.x + 20;
          const tRailX1 = li.x + li.w - 20;
          const tRailY = li.y + li.h - 12;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(tRailX0, tRailY);
          ctx.lineTo(tRailX1, tRailY);
          ctx.stroke();
        }
        ctx.restore();
      }

      if (showRight) {
        const showHorizonRail = isHandleFocused(state, "horizon");
        const ri = drawPanelFrame(
          ctx,
          right.x,
          right.y,
          right.w,
          right.h,
          "Rollout Error: Autoregressive vs Block-Causal",
          `H=${state.sim.rolloutHorizon} steps`,
          PALETTE.orange
        );
        riBox = ri;

        ctx.save();
        ctx.beginPath();
        ctx.rect(ri.x, ri.y, ri.w, ri.h);
        ctx.clip();

        const pillsH = drawPillRow(
          ctx,
          [
            { text: "● AR Compounding", color: PALETTE.red, border: PALETTE.red + "55" },
            { text: "● Block-Causal", color: PALETTE.green, border: PALETTE.green + "55" }
          ],
          ri.x,
          ri.y + 10,
          ri.w,
          { align: "center", rowH: 19, gapX: 6 }
        );

        const railBandH = showHorizonRail ? 28 : 8;
        const cx = ri.x + 30;
        const cy = ri.y + pillsH + 8;
        const cw = Math.max(40, ri.w - 42);
        const ch = Math.max(28, ri.y + ri.h - cy - railBandH - 6);

        const maxErr = 2.6;

        ctx.strokeStyle = PALETTE.soft;
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
          const gy = cy + (g / 4) * ch;
          ctx.beginPath();
          ctx.moveTo(cx, gy);
          ctx.lineTo(cx + cw, gy);
          ctx.stroke();
        }
        ctx.strokeStyle = PALETTE.sub;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx, cy + ch);
        ctx.lineTo(cx + cw, cy + ch);
        ctx.stroke();

        ctx.font = '500 8px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText("2.6", cx - 4, cy + 5);
        if (ch >= 42) {
          ctx.fillText("1.3", cx - 4, cy + ch * 0.5 + 3);
        }
        ctx.fillText("0", cx - 4, cy + ch + 2);

        const plotCurve = (
          getter: (pt: (typeof sc.rolloutCurve)[number]) => number,
          color: string,
          dash?: number[]
        ) => {
          ctx.beginPath();
          sc.rolloutCurve.forEach((pt, idx) => {
            const px = cx + (idx / Math.max(1, sc.rolloutCurve.length - 1)) * cw;
            const py = cy + ch - clamp(getter(pt) / maxErr, 0, 1) * ch;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.2;
          if (dash) ctx.setLineDash(dash);
          ctx.stroke();
          ctx.setLineDash([]);
        };

        plotCurve((pt) => pt.autoregressiveErr, PALETTE.red);
        plotCurve((pt) => pt.factorizedErr, PALETTE.blue, [5, 3]);
        plotCurve((pt) => pt.blockCausalErr, PALETTE.green);

        if (showHorizonRail) {
          const hRailX0 = ri.x + 30;
          const hRailW = Math.max(40, ri.w - 44);
          const hRailY = ri.y + ri.h - 12;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(hRailX0, hRailY);
          ctx.lineTo(hRailX0 + hRailW, hRailY);
          ctx.stroke();
        }
        ctx.restore();
      }
    } else {
      // Mode C: VICReg / Anti-Collapse 32-Particle 2D Embedding Batch
      const ssl = getSslState(state.sim, state.params);
      const collapsed = ssl.singularValues[1] < 0.15;

      if (showLeft) {
        const showVarRail = isHandleFocused(state, "varWeight");
        const li = drawPanelFrame(
          ctx,
          left.x,
          left.y,
          left.w,
          left.h,
          "32-Particle Embedding Batch (Analytical GD)",
          collapsed ? "COLLAPSED TO (0,0)" : `σ₁=${ssl.singularValues[0].toFixed(2)}, σ₂=${ssl.singularValues[1].toFixed(2)}`,
          collapsed ? PALETTE.red : PALETTE.green
        );
        liBox = li;

        ctx.save();
        ctx.beginPath();
        ctx.rect(li.x, li.y, li.w, li.h);
        ctx.clip();

        const railBandH = showVarRail ? 28 : 6;
        const topBadgeH = 22;
        const availH = Math.max(36, li.h - topBadgeH - railBandH);
        const cx = li.cx;
        const cy = li.y + topBadgeH + availH * 0.5;
        const scale = Math.max(14, Math.min(li.w * 0.32, availH * 0.34));

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(li.x + 12, cy);
        ctx.lineTo(li.x + li.w - 12, cy);
        ctx.moveTo(cx, li.y + topBadgeH);
        ctx.lineTo(cx, li.y + li.h - railBandH);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, 1.0 * scale, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        for (let i = 0; i < ssl.embeddings.length; i++) {
          const z = ssl.embeddings[i];
          const zp = ssl.pairEmbeddings[i];
          const px = cx + z[0] * scale;
          const py = cy - z[1] * scale;
          const qx = cx + zp[0] * scale;
          const qy = cy - zp[1] * scale;

          ctx.strokeStyle = "rgba(98, 80, 214, 0.22)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(qx, qy);
          ctx.stroke();

          ctx.fillStyle = collapsed ? PALETTE.red : PALETTE.blue;
          ctx.beginPath();
          ctx.arc(px, py, 3.4, 0, Math.PI * 2);
          ctx.fill();
        }

        drawArrow(
          ctx,
          cx,
          cy,
          cx + Math.max(0.05, ssl.dimStds[0]) * scale,
          cy,
          { color: PALETTE.blue, lineWidth: 2, headLen: 6 }
        );
        drawArrow(
          ctx,
          cx,
          cy,
          cx,
          cy - Math.max(0.05, ssl.dimStds[1]) * scale,
          { color: PALETTE.green, lineWidth: 2, headLen: 6 }
        );

        drawBadge(
          ctx,
          collapsed ? "Collapse: σ -> 0" : "γ=1.0 Variance Circle",
          li.cx,
          li.y + 10,
          collapsed ? PALETTE.red : PALETTE.green,
          { bounds: li }
        );

        if (showVarRail) {
          const vRailX0 = li.x + 20;
          const vRailX1 = li.x + li.w - 20;
          const vRailY = li.y + li.h - 12;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(vRailX0, vRailY);
          ctx.lineTo(vRailX1, vRailY);
          ctx.stroke();
        }
        ctx.restore();
      }

      if (showRight) {
        const showStepsRail = isHandleFocused(state, "gdSteps");
        const ri = drawPanelFrame(
          ctx,
          right.x,
          right.y,
          right.w,
          right.h,
          "Singular Value Spectrum (σ₁, σ₂) vs GD Step",
          `Eff. Rank ${ssl.effectiveRank.toFixed(2)} / 2.0`,
          PALETTE.purple
        );
        riBox = ri;

        ctx.save();
        ctx.beginPath();
        ctx.rect(ri.x, ri.y, ri.w, ri.h);
        ctx.clip();

        const pillsH = drawPillRow(
          ctx,
          [
            { text: "● σ₁ (Major)", color: PALETTE.blue, border: PALETTE.blue + "55" },
            { text: "● σ₂ (Minor)", color: PALETTE.green, border: PALETTE.green + "55" }
          ],
          ri.x,
          ri.y + 10,
          ri.w,
          { align: "center", rowH: 19, gapX: 6 }
        );

        const railBandH = showStepsRail ? 28 : 8;
        const gx = ri.x + 28;
        const gy = ri.y + pillsH + 8;
        const gw = Math.max(40, ri.w - 40);
        const gh = Math.max(28, ri.y + ri.h - gy - railBandH - 6);
        const maxS = 1.6;

        ctx.strokeStyle = PALETTE.soft;
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
          const y = gy + (g / 4) * gh;
          ctx.beginPath();
          ctx.moveTo(gx, y);
          ctx.lineTo(gx + gw, y);
          ctx.stroke();
        }
        ctx.strokeStyle = PALETTE.sub;
        ctx.beginPath();
        ctx.moveTo(gx, gy);
        ctx.lineTo(gx, gy + gh);
        ctx.lineTo(gx + gw, gy + gh);
        ctx.stroke();

        const yGamma = gy + gh - (1.0 / maxS) * gh;
        ctx.strokeStyle = "rgba(27, 175, 122, 0.45)";
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(gx, yGamma);
        ctx.lineTo(gx + gw, yGamma);
        ctx.stroke();
        ctx.setLineDash([]);

        const hist = ssl.history;
        if (hist.length > 1) {
          const plotHist = (key: "s1" | "s2", color: string) => {
            ctx.beginPath();
            hist.forEach((pt, idx) => {
              const px = gx + (pt.step / 90) * gw;
              const py = gy + gh - clamp(pt[key] / maxS, 0, 1) * gh;
              if (idx === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            });
            ctx.strokeStyle = color;
            ctx.lineWidth = 2.3;
            ctx.stroke();
          };
          plotHist("s1", PALETTE.blue);
          plotHist("s2", PALETTE.green);
        }

        if (showStepsRail) {
          const gRailX0 = ri.x + 28;
          const gRailW = Math.max(40, ri.w - 42);
          const gRailY = ri.y + ri.h - 12;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(gRailX0, gRailY);
          ctx.lineTo(gRailX0 + gRailW, gRailY);
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    state.sim.lastLayout = { ...layout, li: liBox, ri: riBox };

    const handles = lab47GenieTokenizersVicreg.getHandles!(safe, state);
    for (const h of handles) {
      const hBounds =
        h.id === "noise" || h.id === "frames" || h.id === "varWeight"
          ? liBox ?? left
          : riBox ?? right;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.purple,
        labelOffsetY: -16,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab47Inspector
};
