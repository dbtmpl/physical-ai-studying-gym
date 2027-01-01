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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Genie, Tokenizers & VICReg",
      body: "Billions of hours of online video show games, sports, and human hands in motion without a single joystick log or motor torque label attached. In this lab, you will explore three core engines inside modern world models: how **Genie** discovers playable action verbs from raw unlabeled video, how video tokenizers break quadratic attention scaling, and how **VICReg** keeps decoder-free latent spaces from collapsing.",
      callout: "How Genie discovers latent actions via VQ-VAE, why factorized tokens beat 3D attention, and how VICReg stops collapse.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-genie-goal",
      kicker: "Action Discovery",
      title: "Learning Playable Controls From Unlabeled Raw Video",
      body: "We start with action discovery. An **inverse-dynamics Latent Action Model** (`LAM`) looks at two consecutive frames $(x_t, x_{t+1})$ and compresses what changed between them into a compact action code $a_t = \\operatorname{LAM}(x_t, x_{t+1})$. Without a tight bottleneck, the network would simply copy raw pixels from $x_{t+1}$ instead of learning reusable controls.\n\nOn screen right now, `40` colored dots show frame-to-frame motion vectors $(\\Delta x, \\Delta y)$ from unlabeled video. Four true physical directions form distinct clusters: **Right** (blue), **Left** (orange), **Up** (green), and **Down** (purple), with mild background distraction marked by the dashed circle. Next, we snap these noisy transitions onto a tiny discrete dictionary.",
      callout: "Four colored motion clusters show the true directional transitions hidden inside unlabeled consecutive video frames.",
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
      body: "Slide 1 showed four clean directional clusters on calm backgrounds. Real videos add swaying foliage, flickering shadows, and camera shake, shown by the wider dashed orange **background clutter** ring of amplitude $\\sigma_{\\text{bg}}$. If the encoder outputs a rich continuous vector, it cheats by memorizing random pixel clutter instead of controllable steering.\n\nGenie closes that loophole with a **Vector-Quantized** (`VQ-VAE`) **codebook** of just $K$ learned prototype vectors $e_1, \\dots, e_K$ (black diamonds). Each motion vector $z_e$ snaps to its closest diamond, $k^* = \\arg\\min_k \\|z_e - e_k\\|_2$, along a thin gray line.\n\nAt $K = 4$, each diamond locks squarely onto one true direction. That gives high **Directional Purity**, strong **Held-Out Acc**, and high **Normalized Mutual Information** $\\operatorname{NMI}(A; C) = 2I(A; C)/(H(A)+H(C)) \\in [0, 1]$ (`1` for a perfect match between codes $C$ and true actions $A$, `0` for pure noise). Next, we see what breaks when the codebook grows too generous.",
      callout: "Even under strong $\\sigma_{\\text{bg}}$ clutter, a compact $K = 4$ bottleneck anchors its four diamonds squarely on the four true directions.",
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
      body: "Slide 2 showed why a scarce $K = 4$ codebook acts like a natural noise filter. It is tempting to assume that giving a neural network more discrete codes always improves quality. Look at the right sweep chart comparing $K = 2, 4, 8,$ and $32$ under heavy clutter to see why that naive intuition breaks.\n\nIn a world with only four true movement directions, expanding to $K = 32$ leaves `28` surplus black diamonds with no real action left to explain. Instead, those extra prototypes chase random texture jitter inside the orange clutter ring.\n\nEach true movement verb fractures across many noisy sub-codes. Code entropy $H(C)$ balloons far above true action entropy $H(A)$, driving up the orange **Bg Memorize** bar and slashing green **Dir. Purity**. Next, we ask how world models compress and attend over long video clips without running out of GPU compute.",
      callout: "A tight bottleneck ($K = 4$ to $8$) discards nuisance jitter, whereas an oversized $K = 32$ codebook fractures verbs to memorize noise.",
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
      body: "Slides 1 through 3 uncovered how world models extract compact action codes from passive video. Now we switch to our second subsystem: **spatiotemporal video tokenization**, which turns video frames into token sequences a transformer can simulate forward in time. Slicing $T$ frames into an $H \\times W$ spatial patch grid creates $T \\cdot H \\cdot W$ total tokens.\n\nTry the naive approach first: **joint 3D self-attention** (the tall red bar on screen), where every patch in every frame compares itself to every patch across every other frame. Because all-pairs comparisons grow quadratically with total tokens, compute explodes as $(T H W)^2$.\n\nCheck the scaling: doubling clip length $T$ quadruples attention **FLOPs** (floating-point operations) and swells **KV-cache** GPU memory (`Joint KV` in megabytes), choking long-horizon simulation. Next, we see how frontier world models factorize space and time to slash this cost.",
      callout: "Joint 3D attention scales as $(THW)^2$, so lengthening a clip quickly overwhelms both GPU FLOPs and KV-cache memory.",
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
      body: "Slide 4 showed full 3D attention exploding as $(T H W)^2$ on long clips. Frontier video world models such as **Cosmos 3**, **GAIA-4**, and **DreamerV4** break that quadratic wall with **factorized Space+Time attention**. Instead of comparing every patch across all time at once, they alternate two cheap passes: spatial attention *within* each single frame ($T(HW)^2$), followed by temporal attention *across* frames at each fixed spatial slot ($HW\\,T^2$). On a `24`-frame clip, that factorization cuts attention FLOPs by well over $10\\times$.\n\nFast attention alone still faces a second rollout hazard shown on the right chart. Plain **autoregressive** (`AR`) models predict one frame at a time and feed each slightly blurred frame back as the next input, so tiny errors compound exponentially across rollout horizon $H$ (the rising orange curve).\n\n**DreamerV4 block-causal shortcuts** predict multi-frame blocks with direct shortcut forcing, keeping imagined green rollout error flat over long horizons. Next, we inspect our third subsystem: how decoder-free latent world models keep their features from collapsing.",
      callout: "Factorized Space+Time attention slashes compute over $10\\times$, while block-causal shortcuts stop rollout error from compounding.",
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
      body: "Slides 4 and 5 studied pixel-tokenized video world models. Many modern world models (such as `JEPA` and `V-JEPA 2.1`) skip pixel reconstruction entirely and predict directly inside an abstract feature space so they never waste capacity on blowing leaves. Removing pixels, however, triggers a notorious training artifact called **representation collapse**.\n\nLook at the live 2D feature plane on screen right now. Each blue dot is one image embedding from a batch of `32` scenes, and faint purple segments join pairs $(Z, Z')$ showing two slightly altered views of the same state.\n\nUnder **Naive MSE** ($\\|Z - Z'\\|_F^2$), gradient descent simply pulls every pair closer together with nothing pushing distinct scenes apart. Within dozens of steps, all `32` particles collapse into one dead dot at $(0, 0)$: training loss hits a perfect `0` while every useful feature dies completely. Next, we see how `VICReg` rescues all `32` particles geometrically.",
      callout: "Under Naive MSE with no repulsive anchor, mapping every scene to $(0, 0)$ achieves zero pair loss while destroying all information.",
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
      body: "Slide 6 watched Naive MSE crush `32` embeddings into a dead dot at the origin. While `V-JEPA` prevents collapse asymmetrically with a moving-average target (**Stop-Grad+EMA**), **VICReg** (Variance-Invariance-Covariance Regularization) prevents collapse symmetrically inside one explicit loss with three cooperating forces.\n\nFirst, **Invariance** pulls matching views $(Z, Z')$ close. Second, the **Variance hinge** pushes each coordinate's standard deviation out to the dashed unit circle $\\gamma = 1.0$ so particles cannot shrink to zero. Even with unit variance on both axes, however, particles could still flatten onto one diagonal line ($z_2 = z_1$), wasting half their capacity.\n\nThe third term, **Covariance penalty**, drives off-diagonal correlations $C_{ij}(Z)$ to zero so both axes stay orthogonal. On the right chart, blue $\\sigma_1$ and green $\\sigma_2$ trace the two principal **singular values** near $\\gamma = 1.0$, holding **Effective Rank** near `2.0` (a full 2D cloud) instead of `1.0` (a line) or `0` (a point). Now you will test all three subsystems hands-on.",
      callout: "Variance hinge pushes spread out to $\\gamma = 1.0$ while covariance decorrelation keeps both singular values active (Effective Rank near $2.0$).",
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
      body: "Slides 1 and 2 introduced Genie's inverse-dynamics Latent Action Model (LAM). Right now, the discrete VQ-VAE codebook holds $K = 4$ black prototype diamonds under mild background clutter ($\\sigma_{\\text{bg}} = 0.35$), so the four directional clusters stand well apart and Directional Purity is high.\n\nA skeptical researcher argues that unsupervised action discovery only works on sterile lab clips and that once random background clutter $\\sigma_{\\text{bg}}$ rivals the agent's own motion amplitude ($\\sigma_{\\text{bg}} \\ge 0.75$), a tiny $K = 4$ codebook must lose track of the four true verbs and collapse below $75\\%$ Directional Purity. Test that claim on the live transition plot.",
      tryPrompt:
        "Falsify the researcher's noise-fragility claim by exposing the $K = 4$ codebook to heavy background clutter and checking whether Directional Purity survives above $75\\%$.",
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
        prompt: "Push the $K = 4$ Latent Action Model into a heavy background-clutter regime while verifying that Directional Purity survives above $75\\%$.",
        hint: "When four systematic movement clusters are perturbed by zero-mean random clutter, where do four VQ centroids minimize squared reconstruction error even as $\\sigma_{\\text{bg}}$ grows large?",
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
      takeaway: "A tight $K = 4$ VQ bottleneck isolates controllable directional actions while filtering out high-amplitude background clutter.",
      whyExplanation:
        "You just refuted the noise-fragility claim: scarce discrete capacity acts as a structural denoiser in inverse-dynamics learning. Because zero-mean clutter averages out around each cluster center, four VQ prototypes must spend their $\\log_2 4 = 2$ bits tracking the four systematic agent displacements rather than random background jitter. The tradeoff is under-expressivity if the real environment actually has more controllable verbs than $K$, which merges distinct motions together.",
      formalization: {
        label: "Formalize: Genie VQ-VAE Latent Action Bottleneck",
        formula: "\\mathcal{L}_{\\text{VQ}} = \\|\\operatorname{sg}[e(x_{t:t+1})] - e_k\\|_2^2 + \\beta\\|e(x_{t:t+1}) - \\operatorname{sg}[e_k]\\|_2^2",
        note: "Stop-gradient $\\operatorname{sg}[\\cdot]$ freezes targets while commitment weight $\\beta$ pulls encoder outputs toward codebook entry $e_k$ for compact $K = 4$ to $8$.",
        citations: ["bruce2024genie"]
      }
    },
    {
      id: "step-lam-overfit",
      title: "Oversized Codebooks (K=32) Memorize Noise",
      body: "Step 1 showed that a tight four-code bottleneck shrugs off heavy background clutter. Now examine the capacity sweep on the right panel under strong clutter ($\\sigma_{\\text{bg}} = 0.75$), plotting green **Dir. Purity** beside orange **Bg Memorize** across codebook sizes $K = 2, 4, 8, 32$.\n\nAn ML engineer looks at the noisy clusters and argues that giving the VQ codebook far more discrete prototypes will strictly improve action discovery because extra centroids can carve finer decision boundaries. Falsify that claim under heavy clutter by finding the codebook regime where background-noise memorization surges past $45\\%$ (`Bg Memorize > 45%`).",
      tryPrompt:
        "Falsify the 'more codes are always better' claim under heavy clutter by finding the discrete capacity regime where Bg Memorize exceeds $45\\%$.",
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
        prompt: "Expose the discrete-capacity overfitting regime under strong clutter where `Bg Memorize` surpasses $45\\%$.",
        hint: "When an environment contains only four true movement verbs, what variation do surplus VQ prototypes start fitting once $K$ grows far above $4$?",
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
          "A research team trains a Genie-style Latent Action Model on robotic tabletop videos with flickering overhead lights. Why does inflating the VQ codebook from $K = 4$ to $K = 32$ hurt held-out action accuracy?",
        options: [
          "Larger codebooks disable the straight-through gradient estimator so prototype vectors stop updating during training.",
          "Surplus codes beyond the true controllable degrees of freedom fit unpredictable lighting and background jitter, fracturing clean action verbs across noisy clusters.",
          "Increasing $K$ forces codebook entropy $H(C)$ toward zero so all transitions map onto a single dead centroid.",
          "Expanding $K$ always increases training pixel reconstruction loss on the training clips."
        ],
        correctIndex: 1,
        hint: "Where do the 28 surplus prototypes land inside the clutter ring, and how does splitting each true verb across multiple noisy codes affect $\\operatorname{NMI}(A; C)$?",
        explanation:
          "Surplus discrete codes lower training pixel error by memorizing random nuisance variations rather than controllable motion. That inflates codebook entropy $H(C)$, fragments each true action across multiple codes, and degrades NMI and held-out purity."
      },
      takeaway: "Oversized VQ codebooks memorize unpredictable background jitter, fracturing clean action verbs and hurting held-out generalization.",
      whyExplanation:
        "You just refuted the 'more codes are always better' claim by exposing discrete-capacity overfitting. Handing a 4-verb environment 32 centroids gave 28 surplus prototypes nothing systematic left to explain, so they partitioned stochastic clutter instead, inflating $H(C)$ without raising $I(A; C)$ and slashing directional purity. In practice, Genie intentionally keeps $K$ tiny ($K = 8$) and validates latent actions via held-out behavioral probing.",
      formalization: {
        label: "Formalize: Mutual Information & Code Entropy",
        formula: "\\operatorname{NMI}(A; C) = \\frac{2\\,I(A; C)}{H(A) + H(C)}, \\qquad K \\gg |A| \\implies H(C)\\uparrow,\\; \\text{Purity}\\downarrow",
        note: "Splitting each true action across noisy nuisance codes raises codebook entropy $H(C)$ without adding true action mutual information $I(A; C)$.",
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
          body: "Steps 1 and 2 showed how a tight VQ-VAE bottleneck extracts clean discrete actions from raw pixels. Now we move inside the generative dynamics engine that simulates future video frames conditioned on those actions. Slicing $T$ frames into $H \\times W$ spatial patches creates $T \\cdot H \\cdot W$ tokens, and naive joint 3D self-attention scales as $(T H W)^2$, blowing through GPU FLOPs and KV-cache memory.\n\nModern video world models including **Cosmos 3**, **GAIA-4**, and **DreamerV4** break that scaling wall by factorizing attention into alternating Space and Time passes ($T(HW)^2 + HW\\,T^2$), while **block-causal shortcut forcing** targets the compounding single-step drift shown on the right rollout curve. Next, you will put both compute scaling and long-horizon stability to the test.",
          callout: "Factorized attention decouples spatial grid size $HW$ from clip length $T$, while block-causal shortcuts address long-horizon rollout drift.",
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
      body: "On screen now, the left log-scale chart compares attention FLOPs across joint 3D attention (red), factorized Space+Time attention (blue), and block-causal shortcut passes (green), while the right chart traces imagined rollout error over horizon $H$. At the current short 12-frame clip under Cosmos 3, factorized speedup is still single-digit and autoregressive drift climbs steeply.\n\nAn engineer examines this baseline and claims factorized Space+Time attention only saves a small single-digit factor over joint 3D attention and that long video rollouts inevitably suffer compounding autoregressive drift. Falsify both claims by finding a tokenizer architecture and clip-length regime that exceeds $10\\times$ attention FLOP speedup while deploying block-causal shortcuts to keep long-horizon drift flat.",
      tryPrompt:
        "Falsify both claims by finding a block-causal tokenizer and clip-duration regime that surpasses $10\\times$ FLOP speedup over joint 3D attention while damping rollout drift.",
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
        prompt: "Reach a multi-frame block-causal regime where factorized attention achieves $> 10\\times$ FLOP reduction over joint 3D attention with damped long-horizon drift.",
        hint: "How does the speedup ratio $(T \\cdot HW)/(T + HW)$ grow as clip length $T$ increases, and which video world-model architecture adds block-causal shortcut forcing to curb compounding drift?",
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
      takeaway: "Factorized Space+Time attention breaks quadratic 3D scaling while block-causal shortcuts keep long imagined rollouts from drifting.",
      whyExplanation:
        "You just refuted both claims across compute scaling and rollout stability. Replacing $(THW)^2$ with $T(HW)^2 + HW\\,T^2$ yields speedup $(T\\cdot HW)/(T + HW)$, which grows nearly linearly with $T$ whenever $T \\ll HW$ and breaks well past $10\\times$ on multi-second clips, while DreamerV4's block-causal shortcuts curb teacher-forcing exposure bias. The tradeoff is that factorized layers need stacked depth for diagonal space-time interactions, and larger causal blocks trade single-frame reactivity against horizon stability.",
      formalization: {
        label: "Formalize: Joint 3D vs Factorized Attention FLOPs",
        formula: "\\text{FLOPs}_{\\text{joint}} \\propto (T H W)^2 \\;\\gg\\; \\text{FLOPs}_{\\text{fact}} \\propto T(HW)^2 + HW\\,T^2",
        note: "Cosmos 3, GAIA, and DreamerV4 combine factorized Space+Time attention with block-causal shortcut forcing to sustain long rollouts on real GPUs.",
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
          body: "Step 3 scaled pixel-tokenized video world models across long horizons. Now we examine **decoder-free latent world models** like JEPA and V-JEPA 2.1, which predict directly in embedding space to avoid wasting compute on unpredictable pixel textures. Without a pixel decoder, training with Naive MSE alone pulls all 32 particles into one dead dot at the origin.\n\nTwo distinct families of anti-collapse defenses exist in modern self-supervised learning: **Stop-Grad+EMA** breaks symmetry using a slowly updated exponential moving-average target encoder, whereas **VICReg** keeps a single symmetric encoder healthy through explicit variance-hinge and off-diagonal covariance penalties on each batch. Next, you will put a common misconception about tiny invariance loss to the test.",
          callout: "Compare Naive MSE collapse against symmetric variance-covariance regularization and asymmetric Stop-Grad+EMA stabilization.",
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
      body: "Look at the 32 embedding particles on the left under **Naive MSE** ($\\|Z - Z'\\|_F^2$): gradient descent sucks every particle straight into $(0, 0)$, both singular values $\\sigma_1, \\sigma_2$ plummet on the right line chart, and the HUD flashes `COLLAPSED!`, even though invariance loss $L_{\\text{inv}}$ looks nearly zero.\n\nA teammate claims that once you remove a pixel decoder, only an asymmetric Stop-Grad+EMA target network can stop representation collapse. Falsify that claim using a purely **symmetric** batch objective that restores an isotropic 2D cloud around the dashed $\\gamma = 1.0$ circle, lifting minor singular value $\\sigma_2 > 0.50$ and **Effective Rank** above $1.7$.",
      tryPrompt:
        "Falsify the EMA-only claim with a purely symmetric anti-collapse objective so both singular values expand ($\\sigma_2 > 0.50$) and Effective Rank exceeds $1.7$.",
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
        prompt: "Restore an isotropic 2D embedding cloud via explicit symmetric regularization so $\\sigma_2 > 0.50$ and Effective Rank exceeds $1.7$.",
        hint: "Without an asymmetric EMA target encoder, which explicit batch objective pairs invariance with a variance hinge $\\mu$ and covariance penalty $\\nu$ to hold particles on the $\\gamma = 1.0$ circle?",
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
      takeaway: "VICReg prevents collapse symmetrically by pairing view invariance with a variance hinge floor and off-diagonal covariance decorrelation.",
      whyExplanation:
        "You just refuted the EMA-only claim through explicit batch-level geometric regularization. VICReg's variance hinge pushed every coordinate's standard deviation back out to $\\gamma = 1.0$ while the off-diagonal covariance penalty prevented both axes from collapsing onto a redundant 1D line, restoring full 2D Effective Rank. The engineering tradeoff is that VICReg requires large enough minibatches to estimate clean feature covariances $C_{ij}(Z)$ and careful weighting of $(\\lambda, \\mu, \\nu)$, whereas EMA+Stop-Grad works smoothly at smaller batch sizes.",
      formalization: {
        label: "Formalize: VICReg Variance-Invariance-Covariance",
        formula: "\\mathcal{L}_{\\text{VICReg}} = \\lambda\\|Z - Z'\\|_F^2 + \\mu\\sum_{j=1}^d \\max(0, \\gamma - \\sqrt{\\operatorname{Var}(Z_{\\cdot j}) + \\epsilon}) + \\nu\\sum_{i \\neq j} C_{ij}(Z)^2",
        note: "Frobenius norm $\\|\\cdot\\|_F$ sums squared pair differences while small $\\epsilon > 0$ stabilizes the square root near zero variance, complementing V-JEPA 2.1's EMA target.",
        citations: ["bardes2022vicreg", "vjepa21_2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab47-q1",
      kicker: "Concept Check",
      title: "Information-Theoretic Flaw in Oversized Action Codebooks",
      question:
        "In a 4-verb environment with heavy background flicker, a colleague argues that enlarging Genie's VQ codebook from $K = 4$ to $K = 32$ can never lower $\\operatorname{NMI}(A; C) = 2 I(A; C)/(H(A) + H(C))$ because extra discrete codes can only preserve or increase mutual information $I(A; C)$. What is the flaw in their argument?",
      options: [
        "Increasing $K$ from $4$ to $32$ forces $H(A)$ to quadruple while keeping $H(C)$ constant.",
        "Surplus codes spend their extra bits ($\\log_2 32 = 5$ vs. $\\log_2 4 = 2$) encoding stochastic background clutter, inflating denominator $H(C)$ without increasing true action information $I(A; C)$ and directly lowering NMI.",
        "Mutual information $I(A; C)$ always becomes negative whenever $K > |A|$.",
        "A $K = 32$ codebook disables nearest-neighbor quantization and collapses all transitions to one centroid."
      ],
      correctIndex: 1,
      hint: "In $\\operatorname{NMI}(A; C) = 2 I(A; C)/(H(A) + H(C))$, what happens to codebook entropy $H(C)$ when 28 extra centroids partition random background noise instead of new physical verbs?",
      explanation:
        "True action information $I(A; C)$ is capped by $H(A) = \\log_2 4 = 2$ bits. Expanding $K$ to $32$ lets surplus codes memorize random background textures, raising $H(C)$ up toward $5$ bits in the denominator while $I(A; C)$ stagnates or drops, pushing NMI and held-out purity down.",
      presetPatch: { mode: "lam", codebookK: "4", bgNoiseAmp: 0.75, tokenizerArch: "cosmos3", framesT: 16, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["scatter"],
      canvasStage: "lam-scatter",
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q2",
      kicker: "Concept Check",
      title: "Quantitative Scaling of Factorized Space+Time Attention",
      question:
        "A video world model uses $HW = 256$ spatial patch tokens per frame ($16\\times 16$) and doubles its clip duration from $T = 16$ to $T = 32$ frames. Using the asymptotic FLOP speedup ratio $(T \\cdot HW)/(T + HW)$ of factorized Space+Time attention over joint 3D attention, how does the speedup factor change?",
      options: [
        "It stays fixed at $1\\times$ because both joint and factorized attention scale identically with $T$.",
        "It drops by half because longer clips make temporal attention costlier than joint 3D attention.",
        "It nearly doubles, rising from $(16 \\cdot 256)/272 \\approx 15.1\\times$ to $(32 \\cdot 256)/288 \\approx 28.4\\times$, because $T \\ll HW$ makes the denominator $T + HW$ grow slowly while the numerator doubles.",
        "It quadruples from $15\\times$ to $60\\times$ because factorized attention has zero temporal complexity."
      ],
      correctIndex: 2,
      hint: "When you substitute $HW = 256$ with $T = 16$ versus $T = 32$ into $(T \\cdot HW)/(T + HW)$, how do the two speedup ratios compare?",
      explanation:
        "Because $HW = 256$ dominates $T$, doubling $T$ from $16$ to $32$ doubles the numerator $T\\cdot HW$ while barely moving the denominator $T + HW$ ($272 \\to 288$). Factorized speedup therefore climbs from $\\approx 15.1\\times$ to $\\approx 28.4\\times$, saving an order of magnitude more compute on longer clips.",
      presetPatch: { mode: "tokens", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "dreamerv4", framesT: 24, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["flops", "rollout"],
      canvasStage: "tokens-split",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q3",
      kicker: "Concept Check",
      title: "Why Near-Zero Naive MSE Loss Signals Collapse",
      question:
        "An engineer trains a decoder-free JEPA encoder using only pair invariance $\\|Z - Z'\\|_F^2$ (Naive MSE, $\\mu = 0, \\nu = 0$) and celebrates when training loss drops to $10^{-6}$ within 50 steps. Why is this near-zero loss a catastrophic warning sign rather than a breakthrough?",
      options: [
        "A near-zero loss means the 32 particles have spread past the $\\gamma = 1.0$ unit circle and exploded to infinity.",
        "It means the encoder has memorized pixel-level background clutter instead of latent actions.",
        "It means the singular values have reached $\\sigma_1 = \\sigma_2 = 1.0$ too early in training.",
        "A constant encoder $f_\\theta(x) \\equiv \\mathbf{c}$ trivially achieves $Z = Z'$ and zero MSE while driving all singular values $\\sigma_j \\to 0$ and erasing all mutual information with the input."
      ],
      correctIndex: 3,
      hint: "What value does $\\|f_\\theta(x) - f_\\theta(x')\\|_F^2$ take if the neural network ignores its input completely and outputs the constant vector $\\mathbf{0}$ for every scene?",
      explanation:
        "Without a pixel decoder, repulsive variance floor, or asymmetric stop-gradient target, mapping every input to a single constant vector is an exact global minimum of Naive MSE ($L_{\\text{inv}} = 0$). Both singular values collapse to zero, destroying all scene information.",
      presetPatch: { mode: "vicreg", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "cosmos3", framesT: 16, spatialSide: 16, rolloutHorizon: 24, sslMethod: "naive_mse", varWeight: 0.0, covWeight: 0.0, gdSteps: 55 },
      visibleLayers: ["particles", "spectrum"],
      canvasStage: "vicreg-live",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q4",
      kicker: "Concept Check",
      title: "Edge-Case Collapse When VICReg Covariance Weight Is Zero",
      question:
        "Suppose you train a 2D VICReg embedding batch with invariance and a strong variance hinge ($\\mu = 8.0, \\gamma = 1.0$) while setting the off-diagonal covariance penalty to $\\nu = 0$. All 32 particles land along the diagonal line $z_2 = z_1$ with $\\operatorname{Std}(z_1) = \\operatorname{Std}(z_2) = 1.0$. What are the variance hinge loss and the batch's Effective Rank in this state?",
      options: [
        "Variance hinge loss is $0$, yet the singular values are $\\sigma_1 = \\sqrt{2}, \\sigma_2 = 0$, so Effective Rank collapses to $1.0$ (dimensional redundancy).",
        "Variance hinge loss explodes to infinity, forcing both singular values to collapse to $0$.",
        "Variance hinge loss is $0$ and Effective Rank reaches its maximum $2.0$ because both axes have unit variance.",
        "Setting $\\nu = 0$ activates Stop-Grad+EMA automatically so Effective Rank stays at $2.0$."
      ],
      correctIndex: 0,
      hint: "If every particle satisfies $z_2 = z_1$ with unit standard deviation per axis, is $\\max(0, 1 - \\operatorname{Std}(z_j))$ nonzero, and how many perpendicular directions span the cloud?",
      explanation:
        "When $z_2 = z_1$ with $\\operatorname{Std}(z_1) = \\operatorname{Std}(z_2) = 1.0$, the variance hinge is completely satisfied ($0$ penalty), yet all points lie on a 1D line ($\\sigma_2 = 0$, Effective Rank $= \\exp(-1\\ln 1) = 1.0$). The off-diagonal covariance penalty $\\nu\\sum_{i\\neq j} C_{ij}^2$ is required to push $C_{12} \\to 0$ and unlock full 2D rank.",
      presetPatch: { mode: "vicreg", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "cosmos3", framesT: 16, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["particles", "spectrum"],
      canvasStage: "vicreg-live",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab47-q5",
      kicker: "Concept Check",
      title: "Why Factorized Attention Alone Does Not Stop Rollout Drift",
      question:
        "A video world model replaces joint 3D self-attention with factorized Space+Time attention and achieves a $15\\times$ FLOP speedup, yet its imagined trajectories still blur and diverge over $H = 32$ steps. Why did factorizing attention fail to cure rollout drift, and what mechanism in DreamerV4 addresses it?",
      options: [
        "Factorized attention drops all spatial tokens after frame 4; switching back to joint 3D attention eliminates exposure bias automatically.",
        "Factorized attention solves quadratic compute scaling, not teacher-forcing exposure bias; DreamerV4 adds block-causal shortcut forcing to break frame-by-frame error compounding.",
        "Rollout drift occurs only because VQ codebook size $K = 4$ is too small; raising $K$ to $32$ keeps $H = 32$ rollouts sharp.",
        "Factorized attention turns off VICReg variance regularization, causing latent tokens to collapse to $(0, 0)$."
      ],
      correctIndex: 1,
      hint: "Does cutting quadratic attention FLOPs on the left chart remove single-step teacher-forcing exposure bias on the right rollout chart, or does a separate mechanism address horizon drift?",
      explanation:
        "Factorized Space+Time attention accelerates attention from $(THW)^2$ to $T(HW)^2 + HW\\,T^2$, but a frame-by-frame autoregressive predictor still suffers exposure bias when conditioning on its own blurry outputs. Block-causal shortcut forcing predicts multi-frame chunks with shortcut jumps, breaking multiplicative error accumulation across horizon $H$.",
      presetPatch: { mode: "tokens", codebookK: "4", bgNoiseAmp: 0.65, tokenizerArch: "dreamerv4", framesT: 24, spatialSide: 16, rolloutHorizon: 24, sslMethod: "vicreg", varWeight: 8.0, covWeight: 4.0, gdSteps: 50 },
      visibleLayers: ["flops", "rollout"],
      canvasStage: "tokens-split",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-genie-goal",
      slideIds: ["intro-0-overview", "intro-1-genie-goal"],
      title: "Unsupervised Inverse Dynamics in Genie World Models",
      category: "architecture",
      markdown:
        "Genie [@bruce2024genie] trains three components jointly from unlabeled internet video: a spatiotemporal video tokenizer, a **Latent Action Model** (LAM) acting as an unsupervised inverse-dynamics encoder $p(a_t \\mid x_{1:t+1})$, and a dynamics predictor $p(x_{t+1} \\mid x_{1:t}, a_t)$. Because the LAM sees $x_{t+1}$ during training while the dynamics model only sees past frames plus $a_t$, the latent action bottleneck is forced to transmit the exact transition information missing from $x_{1:t}$. At inference time, the LAM is discarded and a human or policy supplies discrete actions directly.",
      formula: "a_t = \\operatorname{LAM}(x_{1:t}, x_{t+1}) \\in \\{1, \\dots, K\\}, \\qquad \\hat{x}_{t+1} = \\operatorname{Dyn}(x_{1:t}, a_t)",
      citations: ["bruce2024genie"]
    },
    {
      id: "dd-intro-2-vq-codebook",
      slideId: "intro-2-vq-codebook",
      title: "Vector Quantization and Straight-Through Gradient Estimation",
      category: "theory",
      markdown:
        "Nearest-neighbor quantization $k^* = \\arg\\min_k \\|e(x_{t:t+1}) - e_k\\|_2$ has zero derivative almost everywhere, blocking standard backpropagation. VQ-VAE [@vandenoord2017vqvae] resolves this with the **straight-through estimator** (copying decoder gradients directly from $e_{k^*}$ back to $e(x_{t:t+1})$) paired with two auxiliary terms: a codebook loss pulling $e_{k^*}$ toward encoder outputs and a commitment penalty $\\beta$ keeping encoder outputs from drifting away from their chosen centroid [@bruce2024genie].",
      formula: "\\mathcal{L}_{\\text{VQ}} = \\|\\operatorname{sg}[z_e] - e_{k^*}\\|_2^2 + \\beta\\|z_e - \\operatorname{sg}[e_{k^*}]\\|_2^2",
      citations: ["vandenoord2017vqvae", "bruce2024genie"]
    },
    {
      id: "dd-intro-3-overfit-k32",
      slideId: "intro-3-overfit-k32",
      title: "Rate-Distortion and Normalized Mutual Information of Codebooks",
      category: "theory",
      markdown:
        "An action codebook transmits at most $\\log_2 K$ bits per frame transition. When $K \\approx |A|$ (the true number of controllable verbs), rate-distortion pressure prioritizes the highest-predictability signal: agent motion. When $K \\gg |A|$, extra bits encode stochastic background residuals, raising codebook entropy $H(C)$ without raising mutual information $I(A; C)$ and directly reducing $\\operatorname{NMI}(A; C) = 2 I(A; C)/(H(A) + H(C))$ [@bruce2024genie]. That is why Genie intentionally uses a tiny latent vocabulary ($K = 8$).",
      formula: "\\operatorname{NMI}(A; C) = \\frac{2\\,I(A; C)}{H(A) + H(C)} \\in [0, 1], \\qquad H(C) \\le \\log_2 K",
      citations: ["bruce2024genie"]
    },
    {
      id: "dd-intro-4-video-tokens",
      slideId: "intro-4-video-tokens",
      title: "Quadratic Attention Compute and KV-Cache Memory Scaling",
      category: "systems",
      markdown:
        "Standard multi-head self-attention [@vaswani2017attention] over sequence length $L = T \\cdot H \\cdot W$ requires $O(L^2 d)$ multiply-adds per layer and stores $2 L d$ key-value activations per layer during autoregressive decoding. Even with IO-aware tiling such as FlashAttention [@dao2022flashattn] eliminating materialized $L\\times L$ score matrices in HBM, total FLOPs still scale as $(THW)^2$. For $T = 32$ frames at $16\\times 16$ patches ($L = 8{,}192$), joint attention performs over $6.7\\times 10^7$ token-pair interactions per head per layer.",
      formula: "\\text{FLOPs}_{\\text{joint}} = O\\!\\left((T H W)^2 d\\right), \\qquad \\text{KV}_{\\text{bytes}} = 2 N_{\\text{layers}} (T H W) d \\cdot b",
      citations: ["vaswani2017attention", "dao2022flashattn"]
    },
    {
      id: "dd-intro-5-factorized-bc",
      slideId: "intro-5-factorized-bc",
      title: "Factorized ST-Transformers and Block-Causal Rollout Stability",
      category: "architecture",
      markdown:
        "Factorized spatiotemporal transformers (used in Genie [@bruce2024genie], Cosmos 3 [@cosmos3_2026], GAIA [@wayvegaia], and DreamerV4 [@dreamerv4_2025]) decompose $O((THW)^2)$ into spatial self-attention $O(T(HW)^2)$ plus causal temporal self-attention $O(HW\\,T^2)$, giving an asymptotic speedup factor of $(T\\cdot HW)/(T + HW)$. Pairing factorization with block-causal shortcut forcing allows multi-step latent diffusion or flow jumps that amortize exposure bias and dramatically flatten error curves over horizon $H$.",
      formula: "\\text{Speedup} \\approx \\frac{(T H W)^2}{T(HW)^2 + HW\\,T^2} = \\frac{T\\cdot HW}{T + HW}",
      citations: ["cosmos3_2026", "dreamerv4_2025", "wayvegaia"]
    },
    {
      id: "dd-intro-6-collapse-particles",
      slideId: "intro-6-collapse-particles",
      title: "Trivial Fixed Points in Joint-Embedding Architectures",
      category: "theory",
      markdown:
        "Joint-embedding predictive architectures (JEPA) [@lecun2022jepa] avoid pixel reconstruction by minimizing prediction error directly between encoded views $Z = f_\\theta(x)$ and $Z' = f_\\theta(x')$. Without a repulsive or asymmetric constraint, the energy surface has a zero-loss global minimum wherever $f_\\theta(x) \\equiv \\mathbf{c}$ for any constant vector $\\mathbf{c}$. Under gradient descent with weight decay or centered updates, the batch covariance matrix $C(Z) \\to \\mathbf{0}$, collapsing every singular value $\\sigma_j \\to 0$ and erasing all mutual information with the input.",
      formula: "\\min_Z \\|Z - Z'\\|_F^2 = 0 \\quad\\text{at degenerate constant } Z = Z' = \\mathbf{1}\\mathbf{c}^\\top",
      citations: ["lecun2022jepa", "bardes2022vicreg"]
    },
    {
      id: "dd-intro-7-vicreg",
      slideId: "intro-7-vicreg",
      title: "Effective Rank and Spectral Entropy of Batch Embeddings",
      category: "theory",
      markdown:
        "To measure whether a $d$-dimensional embedding cloud uses all available directions equally, compute the singular values $\\sigma_1 \\ge \\dots \\ge \\sigma_d \\ge 0$ of the centered batch matrix $Z$ and normalize their spectrum $p_j = \\sigma_j / \\sum_k \\sigma_k$. The **effective rank** is the exponential of spectral Shannon entropy, $\\operatorname{erank}(Z) = \\exp(-\\sum_j p_j \\ln p_j) \\in [1, d]$. VICReg drives $\\sigma_1 \\approx \\sigma_2 \\approx \\gamma$, pushing $\\operatorname{erank}(Z) \\to 2.0$ for a healthy isotropic 2D manifold [@bardes2022vicreg].",
      formula: "\\operatorname{erank}(Z) = \\exp\\!\\left(-\\sum_{j=1}^d p_j \\ln p_j\\right), \\qquad p_j = \\frac{\\sigma_j}{\\sum_k \\sigma_k}",
      citations: ["bardes2022vicreg"]
    },
    {
      id: "dd-step-lam-discovery",
      slideId: "step-lam-discovery",
      title: "Why Compact Discrete Bottlenecks Outperform Continuous Latents Under Noise",
      category: "architecture",
      markdown:
        "If an inverse-dynamics encoder outputs an unconstrained continuous vector $a_t \\in \\mathbb{R}^d$, it can leak pixel-level frame details (lighting jitter, moving clouds, sensor noise) directly from $x_{t+1}$ into the dynamics predictor, turning the world model into an unplayable auto-encoder. Quantizing $a_t$ into a tiny discrete alphabet ($K = 4$ to $8$) forces the encoder to drop high-entropy background clutter and retain only low-dimensional controllable action modes [@bruce2024genie; @vandenoord2017vqvae].",
      formula: "I(x_{t+1}; a_t \\mid x_t) \\le H(a_t) \\le \\log_2 K",
      citations: ["bruce2024genie", "vandenoord2017vqvae"]
    },
    {
      id: "dd-step-lam-overfit",
      slideId: "step-lam-overfit",
      title: "Codebook Collapse vs Codebook Fragmentation",
      category: "systems",
      markdown:
        "Discrete VQ bottlenecks suffer two opposite failure regimes. When codebook entries are poorly initialized or lack EMA dead-code resets, many codes go unused (**codebook collapse**), starving action expressivity. Conversely, when all $K \\gg |A|$ codes stay active on noisy data, k-means / VQ splits each true physical action into noisy sub-clusters (**codebook fragmentation**), increasing $H(C)$ and hurting zero-shot transfer to unseen backgrounds [@bruce2024genie; @vandenoord2017vqvae].",
      formula: "\\text{Purity} = \\frac{1}{N}\\sum_{k=1}^K \\max_a |C_k \\cap A_a|, \\qquad K \\gg |A| \\implies \\text{Bg Memorize}\\uparrow",
      citations: ["bruce2024genie", "vandenoord2017vqvae"]
    },
    {
      id: "dd-bridge-lam-to-tokens",
      slideId: "bridge-lam-to-tokens",
      title: "Patch Compression Ratios in Cosmos 3 and GAIA Tokenizers",
      category: "systems",
      markdown:
        "Before transformer attention ever runs, video world models such as Cosmos 3 [@cosmos3_2026] and GAIA [@wayvegaia] apply a 3D causal convolutional autoencoder (typically $4\\times$ to $8\\times$ temporal compression and $8\\times 8$ to $16\\times 16$ spatial compression) to shrink raw $1080\\text{p}$ pixels into a compact latent grid $(T, H, W)$. Factorized Space+Time attention then operates on those latent tokens, combining convolutional compression with sub-quadratic attention scaling.",
      formula: "N_{\\text{tokens}} = \\frac{T_{\\text{raw}}}{s_t} \\cdot \\frac{H_{\\text{raw}}}{s_h} \\cdot \\frac{W_{\\text{raw}}}{s_w}",
      citations: ["cosmos3_2026", "wayvegaia"]
    },
    {
      id: "dd-step-factorized-tokens",
      slideId: "step-factorized-tokens",
      title: "Exposure Bias and DreamerV4 Shortcut Forcing Over Long Horizons",
      category: "architecture",
      markdown:
        "Standard autoregressive video predictors are trained with teacher forcing on ground-truth frames, yet during rollouts they condition on their own noisy predictions (**exposure bias**). Even a small per-step error $\\varepsilon$ compounds multiplicatively across horizon $H$ as $(1 + \\alpha)^H$. DreamerV4 [@dreamerv4_2025] counters this using block-causal attention (attending bidirectionally inside multi-frame chunks while staying causal across chunks) plus shortcut flow steps that jump directly across noise levels without accumulating multi-step blur.",
      formula: "\\text{FLOPs}_{\\text{fact}} \\propto T(HW)^2 + HW\\,T^2, \\qquad e_{\\text{AR}}(H) \\gg e_{\\text{BC}}(H)",
      citations: ["dreamerv4_2025", "hafner2023dreamerv3", "cosmos3_2026"]
    },
    {
      id: "dd-bridge-tokens-to-vicreg",
      slideId: "bridge-tokens-to-vicreg",
      title: "Asymmetric EMA Targets (V-JEPA 2.1) vs Symmetric Regularization (VICReg)",
      category: "architecture",
      markdown:
        "Decoder-free self-supervised world models prevent representation collapse via two broad paradigms. **V-JEPA 2 / 2.1** [@vjepa2_2025; @vjepa21_2026] uses an architectural asymmetry: an online encoder predicts masked spatiotemporal targets produced by an exponential moving average (EMA) target encoder wrapped in a stop-gradient. **VICReg** [@bardes2022vicreg] needs no momentum encoder, stop-gradient, or contrastive negative pairs, enforcing full-rank geometry purely through differentiable variance and covariance terms on each minibatch.",
      formula: "\\bar{\\theta}_{t+1} = \\tau\\,\\bar{\\theta}_t + (1 - \\tau)\\,\\theta_t \\quad\\text{(EMA target)} \\qquad\\text{vs}\\qquad \\mathcal{L}_{\\text{VICReg}}(Z, Z')",
      citations: ["vjepa2_2025", "vjepa21_2026", "bardes2022vicreg"]
    },
    {
      id: "dd-step-vicreg-collapse",
      slideId: "step-vicreg-collapse",
      title: "Gradient Geometry of VICReg Variance Hinge and Covariance Whitening",
      category: "theory",
      markdown:
        "Differentiating the VICReg objective [@bardes2022vicreg] with respect to batch embeddings $Z \\in \\mathbb{R}^{N\\times d}$ reveals three clean physical forces on the 32 particles: $-2\\lambda(Z - Z')$ pulls augmented pairs together, the hinge gradient pushes each axis outward radially whenever $\\sqrt{\\operatorname{Var}(Z_{\\cdot j}) + \\epsilon} < \\gamma$, and the covariance gradient orthogonalizes correlated dimensions by driving off-diagonal entries $C_{ij}(Z) = \\frac{1}{N-1}\\sum_n (Z_{ni}-\\bar{Z}_i)(Z_{nj}-\\bar{Z}_j)$ to zero. Together they stabilize a full-rank isotropic manifold without negative-sample mining [@vjepa21_2026].",
      formula: "\\mathcal{L}_{\\text{VICReg}} = \\lambda\\|Z - Z'\\|_F^2 + \\mu\\sum_{j=1}^d \\max\\!\\left(0, \\gamma - \\sqrt{\\operatorname{Var}(Z_{\\cdot j}) + \\epsilon}\\right) + \\nu\\sum_{i \\neq j} C_{ij}(Z)^2",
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
