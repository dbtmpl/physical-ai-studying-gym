import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  PointerCtx,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  VLA_LINEAGE_MODELS,
  evaluateVlaParetoBudget,
  simulateActEnsemble,
  simulateDiffusionPolicy,
  type DiffusionBackbone
} from "../../sim/policyLineageEdge";

export type Lab56Mode = "act" | "diffusion" | "lineage";

export interface Lab56Sim {
  latentZ: number; // [-2, +2]
  ensembleM: number; // [0.005, 0.8]
  cornerAmp: number; // [0.35, 1.0]
  ddimSteps: number; // [2, 20]
  latencyBudgetMs: number; // [20, 320]
  memoryBudgetGb: number; // [2, 115]
  selectedModelId: string;
  hasClickedModel: boolean;
  actYScale: number;
  lastDdimParam: number;
  modelHitBoxes: { id: string; x: number; y: number; r: number }[];
}

function syncLab56Params(sim: Lab56Sim, params: LabParams): void {
  const paramDdim = Number(params.ddimSteps ?? 10);
  if (Math.abs(paramDdim - sim.lastDdimParam) > 1e-6) {
    sim.ddimSteps = clamp(Math.round(paramDdim), 2, 20);
    sim.lastDdimParam = paramDdim;
  }
}

interface Lab56Layout {
  panelX: number;
  panelY: number;
  panelW: number;
  panelH: number;
  inner: SafeRect;
}

function computeInnerGeom(safe: SafeRect) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(140, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);
  const headerH = h < 148 ? 22 : 34;
  const innerPad = h < 148 || w < 460 ? 10 : 12;
  const innerX = x + innerPad;
  const innerY = y + headerH;
  const innerW = Math.max(100, w - innerPad * 2);
  const innerH = Math.max(80, h - headerH - innerPad);
  const innerRect: SafeRect = {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: w,
    fullH: h
  };
  return { x, y, w, h, innerX, innerY, innerW, innerH, innerRect };
}

const Lab56Inspector: React.FC<LabInspectorProps<Lab56Sim>> = ({ sim, params }) => {
  syncLab56Params(sim, params);
  const mode = String(params.mode ?? "act") as Lab56Mode;
  const klBeta = Number(params.klBeta ?? 0.25);
  const modeSwitch = Boolean(params.modeSwitch);
  const backbone = String(params.backbone ?? "attention") as DiffusionBackbone;
  const execHorizon = Number(params.execHorizon ?? 8);

  const act = simulateActEnsemble({
    latentZ: sim.latentZ,
    klBeta,
    ensembleM: sim.ensembleM,
    modeSwitch
  });
  const diff = simulateDiffusionPolicy({
    ddimSteps: sim.ddimSteps,
    backbone,
    cornerAmp: sim.cornerAmp,
    obsHorizon: 2,
    predHorizon: 32,
    execHorizon
  });
  const pareto = evaluateVlaParetoBudget(sim.latencyBudgetMs, sim.memoryBudgetGb);

  const h = React.createElement;

  if (mode === "act") {
    const svgW = 276;
    const svgH = 104;
    const nW = act.weights.length;
    const padL = 30;
    const plotW = svgW - padL - 12;
    const barW = plotW / Math.max(1, nW);
    const maxW = 0.60;

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "10px" } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontSize: "11px", fontWeight: 600 } },
        h("span", { style: { color: PALETTE.sub } }, "ACT Ensemble Weights exp(-m·j)"),
        h(
          "span",
          { style: { fontFamily: "monospace", color: act.collided ? PALETTE.red : PALETTE.green } },
          act.collided ? "COLLISION" : "CLEAR"
        )
      ),
      h(
        "svg",
        {
          viewBox: `0 0 ${svgW} ${svgH}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "10px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        h("line", { x1: padL, y1: 18, x2: padL, y2: 80, stroke: PALETTE.line }),
        h("line", { x1: padL, y1: 80, x2: padL + plotW, y2: 80, stroke: PALETTE.line }),
        h(
          "text",
          { x: padL - 4, y: 22, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          "60%"
        ),
        h(
          "text",
          { x: padL - 4, y: 52, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          "30%"
        ),
        h(
          "text",
          { x: padL - 4, y: 81, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          "0%"
        ),
        ...act.weights.map((w, j) => {
          const bh = w <= 0 ? 0 : clamp(w / maxW, 0, 1) * 62;
          const bx = padL + j * barW;
          const by = 80 - bh;
          return h("rect", {
            key: `w-${j}`,
            x: bx + 1,
            y: by,
            width: Math.max(3, barW - 2),
            height: bh,
            rx: 2,
            fill: j === 0 ? PALETTE.purple : PALETTE.blue,
            opacity: 0.85
          });
        }),
        h(
          "text",
          { x: padL, y: 96, fontSize: 9.5, fontFamily: "monospace", fill: PALETTE.sub },
          `m=${sim.ensembleM.toFixed(3)} · Σw=${act.weightsSum.toFixed(3)} · z_eff=${act.zEffective.toFixed(2)}`
        )
      ),
      h(
        "div",
        { style: { fontSize: "10.5px", color: PALETTE.sub, lineHeight: 1.4 } },
        modeSwitch
          ? "Consecutive chunks alternate Left (-z) and Right (+z); averaging across overlapping buffers steers directly into the obstacle."
          : act.posteriorCollapsed
          ? "High KL weight β collapses z_eff toward 0, erasing bimodal avoidance."
          : "Consistent latent style z steers cleanly around the obstacle."
      )
    );
  }

  if (mode === "diffusion") {
    const svgW = 276;
    const svgH = 110;
    const padL = 30;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const pW = svgW - padL - padR;
    const pH = svgH - padT - padB;
    const maxRmse = 1.2;
    const pts = diff.rmseHistory.map((r, i) => {
      const px = padL + (i / Math.max(1, diff.rmseHistory.length - 1)) * pW;
      const py = padT + pH - clamp(r / maxRmse, 0, 1) * pH;
      return `${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`;
    });

    const convRatio = (diff.peakPreservedConv / Math.max(0.01, diff.targetPeak)) * 100;
    const attnRatio = (diff.peakPreservedAttn / Math.max(0.01, diff.targetPeak)) * 100;

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "10px" } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontSize: "11px", fontWeight: 600 } },
        h("span", { style: { color: PALETTE.sub } }, "DDIM Reverse RMSE Convergence"),
        h(
          "span",
          { style: { fontFamily: "monospace", color: PALETTE.blue } },
          `${sim.ddimSteps} steps · ${diff.inferenceMs.toFixed(0)} ms`
        )
      ),
      h(
        "svg",
        {
          viewBox: `0 0 ${svgW} ${svgH}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "10px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        h("line", { x1: padL, y1: padT, x2: padL, y2: padT + pH, stroke: PALETTE.line }),
        h("line", { x1: padL, y1: padT + pH, x2: padL + pW, y2: padT + pH, stroke: PALETTE.line }),
        h(
          "text",
          { x: padL - 4, y: padT + 6, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          "1.2"
        ),
        h(
          "text",
          { x: padL - 4, y: padT + pH * 0.5 + 3, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          "0.6"
        ),
        h(
          "text",
          { x: padL - 4, y: padT + pH + 2, textAnchor: "end", fontSize: 8, fontFamily: "ui-monospace, monospace", fill: PALETTE.sub },
          "0"
        ),
        h("path", { d: pts.join(" "), fill: "none", stroke: PALETTE.purple, strokeWidth: 2.2 }),
        h(
          "text",
          { x: padL, y: svgH - 6, fontSize: 9, fontFamily: "monospace", fill: PALETTE.sub },
          `Noise RMSE ${diff.initialRmse.toFixed(2)} → Final ${diff.finalRmse.toFixed(3)}`
        )
      ),
      h(
        "div",
        { style: { display: "flex", flexDirection: "column", gap: "4px", fontSize: "10.5px" } },
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", { style: { color: PALETTE.orange, fontWeight: 600 } }, "1D Temporal Conv Peak"),
          h("span", { style: { fontFamily: "monospace" } }, `${convRatio.toFixed(1)}% preserved`)
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", { style: { color: PALETTE.blue, fontWeight: 600 } }, "Temporal Attention Peak"),
          h("span", { style: { fontFamily: "monospace" } }, `${attnRatio.toFixed(1)}% preserved`)
        )
      )
    );
  }

  // Mode C: Lineage Inspector
  const selected =
    VLA_LINEAGE_MODELS.find((m) => m.id === sim.selectedModelId) ?? VLA_LINEAGE_MODELS[4];

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px" } },
    h(
      "div",
      { style: { display: "flex", justifyContent: "space-between", fontSize: "11px", fontWeight: 600 } },
      h("span", { style: { color: PALETTE.sub } }, "SLA-Feasible Models"),
      h(
        "span",
        { style: { fontFamily: "monospace", color: PALETTE.green } },
        `${pareto.feasibleIds.length} / ${VLA_LINEAGE_MODELS.length} fit`
      )
    ),
    h(
      "svg",
      {
        viewBox: "0 0 276 122",
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      ...VLA_LINEAGE_MODELS.map((m, idx) => {
        const y = 14 + idx * 15;
        const ok = pareto.feasibleIds.includes(m.id);
        const barW = clamp((m.controlHz / 75) * 92, 6, 92);
        return h(
          "g",
          { key: m.id },
          h(
            "text",
            {
              x: 8,
              y: y + 4,
              fontSize: 9,
              fontWeight: m.id === selected.id ? 700 : 500,
              fill: ok ? PALETTE.ink : PALETTE.mute
            },
            m.name
          ),
          h("rect", {
            x: 102,
            y: y - 4,
            width: barW,
            height: 8,
            rx: 3,
            fill: ok ? m.color : "#cbd5e1"
          }),
          h(
            "text",
            {
              x: 268,
              y: y + 4,
              textAnchor: "end",
              fontSize: 8.5,
              fontFamily: "monospace",
              fill: ok ? PALETTE.ink : PALETTE.mute
            },
            `${m.controlHz.toFixed(0)}Hz · ${m.vramGb.toFixed(1)}GB`
          )
        );
      })
    ),
    h(
      "div",
      {
        style: {
          padding: "7px 9px",
          borderRadius: "8px",
          background: "#f8fafc",
          border: `1px solid ${PALETTE.line}`,
          fontSize: "10.5px"
        }
      },
      h(
        "div",
        { style: { fontWeight: 700, color: selected.color, marginBottom: "2px" } },
        `${selected.name} (${selected.year}) · ${selected.paradigm}`
      ),
      h("div", { style: { color: PALETTE.sub } }, selected.notes)
    )
  );
};

export const lab56ActDiffusionLineage: LabDefinition<Lab56Sim> = {
  slug: "act-diffusion-policy-lineage",
  code: "5.6",
  pillarId: "pillar5",
  title: "Policy Lineage: ACT, Diffusion Policy & 2026 VLAs",
  shortTitle: "ACT → Diffusion → VLA",
  subtitle:
    "CVAE posterior collapse & ACT temporal ensembling averaging, DDIM reverse denoising on sharp velocity reversals, and the 2026 VLA/WAM Pareto frontier.",
  tags: ["ML Architecture", "Robotics", "Foundational", "2026 Frontier"],
  previewKind: "diffusion",
  controlsSummary:
    "Switch ACT / Diffusion / 2026 Lineage · Drag Latent z, Peak Amplitude, DDIM Steps, or Pareto SLA",
  landmarkPapers: [
    "act2023",
    "chi2023diffusion",
    "ho2020",
    "lipman2023",
    "openvlaoft2025",
    "smolvla2025",
    "pi05_2025",
    "recap2025",
    "dreamzero2026"
  ],
  hasTransport: false,
  defaultParams: {
    mode: "act",
    klBeta: 0.25,
    modeSwitch: true,
    backbone: "attention",
    ddimSteps: 10,
    execHorizon: 8
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab Mode",
      options: [
        { value: "act", label: "ACT CVAE" },
        { value: "diffusion", label: "Diffusion DDIM" },
        { value: "lineage", label: "2026 Lineage" }
      ]
    },
    {
      kind: "slider",
      key: "klBeta",
      label: "CVAE KL Weight β",
      min: 0,
      max: 2.0,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "act") === "act"
    },
    {
      kind: "toggle",
      key: "modeSwitch",
      label: "Chunk Mode Flip",
      onLabel: "Alternating ±z",
      offLabel: "Consistent z",
      visibleWhen: (p) => String(p.mode ?? "act") === "act"
    },
    {
      kind: "segment",
      key: "backbone",
      label: "Denoiser Backbone",
      options: [
        { value: "conv1d", label: "1D Temporal Conv" },
        { value: "attention", label: "Temporal Attention" }
      ],
      visibleWhen: (p) => String(p.mode ?? "act") === "diffusion"
    },
    {
      kind: "slider",
      key: "ddimSteps",
      label: "DDIM Reverse Steps",
      min: 2,
      max: 20,
      step: 1,
      visibleWhen: (p) => String(p.mode ?? "act") === "diffusion"
    },
    {
      kind: "slider",
      key: "execHorizon",
      label: "Exec Horizon T_a",
      min: 2,
      max: 16,
      step: 1,
      unit: "steps",
      visibleWhen: (p) => String(p.mode ?? "act") === "diffusion"
    }
  ],
  presets: [
    {
      id: "act-mode-average",
      label: "ACT Mode-Averaging Collision",
      description:
        "Switching latent style z across consecutive chunks causes exponential temporal ensembling to average Left & Right straight into the obstacle.",
      params: { mode: "act", klBeta: 0.15, modeSwitch: true, backbone: "attention", ddimSteps: 10, execHorizon: 8 }
    },
    {
      id: "act-beta-collapse",
      label: "ACT High-β Posterior Collapse",
      description:
        "Strong KL regularization β = 1.65 collapses z_eff → 0, collapsing bimodal avoidance onto the colliding mean.",
      params: { mode: "act", klBeta: 1.65, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 }
    },
    {
      id: "diffusion-sharp-reversal",
      label: "DDIM Sharp Reversal (Attention vs Conv)",
      description:
        "Compare 10-step DDIM denoising: Temporal Self-Attention preserves sharp velocity reversals that 1D Conv rounds off.",
      params: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 }
    },
    {
      id: "vla-pareto-2026",
      label: "2026 VLA / WAM Pareto Frontier",
      description:
        "Compare RT-2, OpenVLA, OpenVLA-OFT, π0-FAST, SmolVLA, π0.5, and DreamZero across latency and VRAM budgets.",
      params: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 }
    }
  ],
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: ACT → Diffusion → VLA",
      body: "Imagine teaching a robot arm to sweep around a round pillar dead center on a table, where half your demonstrations curve Left ($-y_0$) and half curve Right ($+y_0$). In this lab, you will discover why standard imitation loss averages two safe paths into a head-on crash, how **ACT** and **Diffusion Policy** solve multimodal action distributions, and how 2026 VLA architectures trade latency against GPU memory.",
      callout: "CVAE posterior collapse & ACT temporal ensembling averaging, DDIM reverse denoising on sharp velocity reversals, and the 2026 VLA/WAM Pareto frontier.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-averaging-crash",
      kicker: "Multimodal Averaging",
      title: "Why MSE Loss Averages Two Safe Paths Into a Crash",
      body: "When multiple distinct trajectories succeed for the exact same camera image, we call the action distribution $p(a \\mid o)$ **multimodal**. Try the naive training rule first: minimize squared regression error (**MSE**), $\\mathbb{E}_{a \\sim p}[\\|\\hat{a} - a\\|_2^2]$. The unique mathematical minimizer of squared error is the conditional average $\\hat{a}^* = \\mathbb{E}[a \\mid o]$.\n\nDo a quick gut check on our two safe branches: averaging Left ($-y_0$) and Right ($+y_0$) yields $\\hat{y}^* = 0$, steering straight into the pillar! That crash is a pure **neural-loss artifact**, not bad demonstration data. On screen right now is that top-down arena showing both safe dashed branches alongside the purple robot path. Next, we see how ACT adds a latent style dial to commit to one branch cleanly.",
      callout:
        "Standard regression loss minimizes to the conditional mean E[a|o] = 0, averaging two safe avoidance branches straight into the obstacle.",
      presetPatch: { mode: "act", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-act-cvae",
      kicker: "ACT & CVAE",
      title: "Style Dial z, KL Regularization β, and Posterior Collapse",
      body: "Slide 1 showed why plain regression averages Left and Right paths into a collision. How do we let one policy represent both branches without blending them? Give the network a hidden **style dial** $z$: turning $z < 0$ commits the decoder to the Left branch, while $z > 0$ commits to the Right branch. **Action Chunking with Transformers (ACT)** builds this dial using a **Conditional Variational Autoencoder (CVAE)**.\n\nTraining balances action accuracy against keeping the style dial tidy inside a standard Gaussian bell $\\mathcal{N}(0, I)$: $\\mathcal{L}_{\\text{ACT}} = \\|\\hat{a} - a\\|_1 + \\beta\\,D_{\\text{KL}}(q_\\phi(z \\mid o_t, a) \\parallel \\mathcal{N}(0, I))$, where $\\beta$ sets the **KL penalty** weight. Quick gut check: when $\\beta$ is too huge (`1.65` on screen right now), paying the KL penalty becomes more expensive than encoding Left versus Right. The encoder gives up and crushes effective latent strength $z_{\\text{eff}} \\to 0$ (**posterior collapse**), sending the path crashing straight back into the pillar. Next, we uncover a second trap inside ACT's overlapping chunk buffer.",
      callout:
        "Excessive KL penalty β triggers posterior collapse (z_eff -> 0), erasing branch cues and crashing straight into the pillar.",
      presetPatch: { mode: "act", klBeta: 1.65, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-temporal-ensembling",
      kicker: "Temporal Ensembling",
      title: "Overlapping Chunks exp(-m·j) and the Mode-Flip Trap",
      body: "Slide 2 showed how tuning $\\beta$ carefully keeps the style dial $z$ alive. To smooth out tiny frame-to-frame motor jitters, **ACT** predicts a fresh overlapping action chunk every tick and blends old and new predictions with exponential weights $\\exp(-m\\cdot j)$, shown by the purple and blue bars below. Here $j$ counts chunk age: small decay $m$ averages across a long history smoothly, while large $m$ trusts the oldest committed chunk.\n\nQuick gut check: when every frame picks the same side of the pillar, that weighted average glides like butter. Now watch the **mode-flip trap** active on screen right now. Suppose frame $k$ predicts a safe Left curve ($-z$) and frame $k+1$ flips to a safe Right curve ($+z$). Linearly averaging two safe paths cancels their sideways bend straight back to `0` and crashes into the pillar! Next, we see how Diffusion Policy avoids cross-mode averaging completely.",
      callout:
        "Exponential ensembling smooths unimodal jitter, yet linearly averaging alternating Left and Right chunks crashes straight into the obstacle.",
      presetPatch: { mode: "act", klBeta: 0.2, modeSwitch: true, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena", "act-ensemble"],
      focusHandles: [],
      hudIndices: [1, 3],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-4-diffusion-idea",
      kicker: "Diffusion Policy",
      title: "Denoising One Coherent Chunk Over Receding Horizon (To, Tp, Ta)",
      body: "Slides 1 through 3 exposed both CVAE collapse and linear chunk-averaging crashes. **Diffusion Policy** sidesteps both traps by switching from single-shot regression to iterative generative sculpting. Starting from random Gaussian static noise, the network denoises **one coherent action chunk** belonging cleanly to a single valid branch, never averaging Left with Right.\n\nLook at the trajectory view on screen, which shows **receding-horizon control** $(T_o, T_p, T_a)$. The policy reads the latest $T_o = 2$ camera frames, denoises a full $T_p = 32$-step future trajectory, and executes only the shaded purple window of $T_a = 8$ steps before replanning fresh. Committing to $T_a$ steps keeps the robot firmly on one side of an obstacle while still staying nimble enough to react to new disturbances. Next, we compare fast DDIM denoising steps and neural backbones on sharp direction reversals.",
      callout:
        "Executing a short receding-horizon slice T_a from one denoised chunk commits cleanly to one mode without cross-branch averaging.",
      manimVideo: {
        src: "manim/lab56_multimodal_chunk_denoising.mp4",
        caption: "Iterative denoising transports a noisy 32-step trajectory ribbon onto one coherent avoidance ridge instead of averaging across the zero-density obstacle saddle."
      },
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.45 }
    },
    {
      id: "intro-5-ddim-backbone",
      kicker: "DDIM & Backbones",
      title: "DDIM Steps and 1D Conv vs Temporal Self-Attention",
      body: "Slide 4 introduced Diffusion Policy's receding-horizon chunk execution. Classic stochastic diffusion (**DDPM**) needs up to `1000` slow reverse steps, far too sluggish for a live robot. **DDIM** (Denoising Diffusion Implicit Models) takes deterministic reverse shortcuts so the purple RMSE error bars below collapse cleanly in around `10` steps.\n\nEven with fast DDIM sampling, the denoiser backbone still decides whether a robot can execute crisp direction reversals like tapping or rapid pushing. Look at the sharp green dashed peak on screen right now. An orange **1D Temporal Convolution** kernel averages neighboring timesteps together and rounds off that sharp corner, whereas blue **Temporal Self-Attention** connects distant timesteps directly to keep the sudden reversal crisp. Next, we zoom out to compare real hardware budgets across the 2026 VLA landscape.",
      callout:
        "Local 1D temporal convolutions smooth down sharp velocity reversals, whereas Temporal Self-Attention keeps sudden direction switches crisp.",
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "conv1d", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-6-pareto-axes",
      kicker: "Hardware Budgets",
      title: "Reading Latency, VRAM, the Pareto Frontier, and SLA Crosshairs",
      body: "Slides 1 through 5 traced how robot policies evolved from CVAE chunking to attention-based diffusion. Now switch to the 2026 architecture scatter map to see how real robot GPUs constrain those choices. The horizontal axis shows **inference latency** in milliseconds (left means faster control rate), the vertical axis shows **VRAM** (GPU memory in GB on a log scale), and bubble size encodes parameter count (billions of weights).\n\nLook at two key overlays on this plot. The dashed purple **Pareto frontier** links the champion models where no rival beats them on *both* speed and memory at once. The green **SLA** (Service-Level Agreement) crosshairs mark your hard latency and memory ceiling: only architectures inside the bottom-left green quadrant fit your onboard hardware budget. Next, we trace the three architectural waves across this map.",
      callout:
        "Only models inside the bottom-left green SLA box satisfy both your real-time latency limit and onboard GPU VRAM budget.",
      presetPatch: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["lineage-pareto"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-7-2026-shift",
      kicker: "2026 Landscape",
      title: "Three Waves: Autoregressive Tokens to Parallel Flow and WAMs",
      body: "Slide 6 taught us how to read the latency-versus-VRAM Pareto map. Now follow the three historical waves sweeping across the scatter plot from right to left. Wave 1 (early autoregressive token VLAs like **RT-2** and **OpenVLA**) emits `256`-bin discrete tokens one by one, trapping control speed around `3` to `5 Hz`.\n\nWave 2 (`2025` to `2026` parallel continuous heads like **OpenVLA-OFT**, $\\pi_0$-**FAST**, **SmolVLA**, and $\\pi_{0.5}$) replaces slow sequential decoding with parallel L1 chunks or cached flow-matching experts. That shift leaps more than `10x` leftward to `45` to `71 Hz`. Wave 3 (**DreamZero** and scaled `14B` World-Action Models) spends extra VRAM to co-predict rich future video alongside actions. Next, you will test every failure mode and Pareto tradeoff yourself.",
      callout:
        "Parallel continuous heads and reusable VLM caches leapfrogged VLA control rates by more than 10x, from ~4 Hz to 45 to 71 Hz.",
      presetPatch: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["lineage-pareto"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.52, ny: 0.52 }
    }
  ],
  steps: [
    {
      id: "act-cvae-collapse",
      title: "ACT CVAE: Bimodal Paths & KL Collapse",
      body: "On screen right now, ACT's conditional VAE starts with modest KL regularization ($\\beta = 0.25$), keeping effective style amplitude $z_{\\text{eff}}$ healthy so the purple trajectory sweeps safely past the center pillar with clear margin.\n\nA teammate inspecting the ELBO objective $\\mathcal{L}_{\\text{ACT}} = \\|\\hat{a} - a\\|_1 + \\beta D_{\\text{KL}}$ conjectures that stronger KL regularization can only improve deployment safety by pulling the latent posterior $q_\\phi(z \\mid o_t, a)$ closer to a clean unit Gaussian prior $\\mathcal{N}(0, I)$. Falsify their claim by finding a KL regularization regime where **posterior collapse** drives $z_{\\text{eff}}$ toward zero and collides the path with the obstacle.",
      tryPrompt:
        "Falsify the stronger-KL-is-safer conjecture by finding a KL regularization regime where posterior collapse erases branch separation and crashes the path into the obstacle.",
      presetPatch: {
        mode: "act",
        klBeta: 0.25,
        modeSwitch: false,
        backbone: "attention",
        ddimSteps: 10,
        execHorizon: 8
      },
      visibleControls: ["klBeta"],
      visibleLayers: ["act-arena"],
      focusHandles: ["latentZ"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify stronger-KL safety by triggering CVAE posterior collapse into an obstacle collision.",
        hint: "In $\\mathcal{L}_{\\text{ACT}} = \\|\\hat{a} - a\\|_1 + \\beta D_{\\text{KL}}$, what happens to $z_{\\text{eff}}$ and branch clearance when paying the KL penalty outweighs preserving the left-vs-right style bit?",
        check: (sim, params) => {
          const act = simulateActEnsemble({
            latentZ: sim.latentZ,
            klBeta: Number(params.klBeta ?? 0.25),
            ensembleM: sim.ensembleM,
            modeSwitch: Boolean(params.modeSwitch)
          });
          return Number(params.klBeta ?? 0.25) >= 1.2 && act.collided;
        },
        progressText: (sim, params) => {
          const beta = Number(params.klBeta ?? 0.25);
          const act = simulateActEnsemble({
            latentZ: sim.latentZ,
            klBeta: beta,
            ensembleM: sim.ensembleM,
            modeSwitch: Boolean(params.modeSwitch)
          });
          const clear = act.minObstacleDist - act.obstacleRadius;
          return `β = ${beta.toFixed(2)} · z_eff = ${act.zEffective.toFixed(2)} · ${act.collided ? "COLLISION ✓" : `Clearance ${clear.toFixed(3)} m`}`;
        },
        insight:
          "Over-weighting KL regularization forces the posterior toward N(0, I), collapsing z_eff → 0 onto the colliding bimodal mean."
      },
      whyExplanation:
        "You just refuted the stronger-KL-is-safer claim via classic $\\beta$-VAE posterior collapse. Because $D_{\\text{KL}}(q_\\phi \\parallel p)$ upper-bounds mutual information $I_q(Z; A \\mid O)$, over-weighting $\\beta$ makes zeroing out $z$ cheaper than encoding the left-versus-right branch bit, collapsing the decoder onto the colliding midpoint. Practitioners balance this tradeoff with KL annealing or free-bits floors so the prior stays sampleable without erasing modes.",
      takeaway:
        "Excessive KL penalty β causes CVAE posterior collapse, averaging bimodal left/right trajectories straight into obstacles.",
      formalization: {
        label: "ACT CVAE Objective & Posterior Collapse",
        formula:
          "\\mathcal{L}_{\\text{ACT}} = \\|\\hat{a}_{t:t+K} - a_{t:t+K}\\|_1 + \\beta\\, D_{\\text{KL}}\\!\\left(q_\\phi(z\\mid o_t, a_{t:t+K}) \\,\\|\\, \\mathcal{N}(0, I)\\right)",
        note: "As $\\beta$ grows, $q_\\phi(z\\mid o_t, a)$ collapses toward $\\mathcal{N}(0,I)$, driving $z_{\\text{eff}} \\to 0$ and merging left/right branches.",
        citations: ["act2023"]
      }
    },
    {
      id: "act-temporal-ensembling",
      title: "Exponential Ensembling & Mode-Flip Crash",
      bridgePages: [
        {
          id: "bridge-cvae-to-ensemble",
          kicker: "Concept Bridge",
          title: "How Overlapping Chunk Buffers Re-Introduce Mode Averaging",
          body: "Step 1 showed how excessive $\\beta$ collapses $z$. Suppose you keep $\\beta$ safely low (`0.20`) so the CVAE cleanly separates Left ($-z$) from Right ($+z$). To smooth out frame-to-frame motor jitter, ACT predicts overlapping action chunks every tick and combines them with exponential weights $w_j \\propto \\exp(-m\\cdot j)$.\n\nNotice the geometric assumption behind linear convex combinations: averaging two safe trajectories stays safe only if the free space between them is convex. Next, test whether individual chunk safety guarantees ensemble safety around a central obstacle.",
          callout:
            "Exponential temporal ensembling smooths unimodal jitter, yet tests whether convex averages remain safe across disjoint modes.",
          presetPatch: { mode: "act", klBeta: 0.2, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
          visibleLayers: ["act-arena", "act-ensemble"],
          focusHandles: [],
          hudIndices: [1, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
        }
      ],
      body: "On screen right now, KL weight $\\beta$ sits safely low (`0.20`) and every overlapping chunk stays consistently on one side, so the weighted blend $\\sum w_j a_t^{(j)}$ glides smoothly past the pillar.\n\nAn engineer observing this clean avoidance argues that as long as *every* individual predicted chunk clears the obstacle safely, a positive convex weighted average ($w_j > 0, \\sum w_j = 1$) of those safe chunks must also clear the obstacle. Falsify their claim by testing alternating modes across consecutive chunks (and inspecting **Decay** $m$), then complete the Concept Check.",
      tryPrompt:
        "Falsify the safe-convex-average claim by testing what happens when consecutive valid chunks switch modes across the obstacle, inspect **Decay** $m$, and answer the Concept Check.",
      presetPatch: {
        mode: "act",
        klBeta: 0.2,
        modeSwitch: false,
        backbone: "attention",
        ddimSteps: 10,
        execHorizon: 8
      },
      visibleControls: ["modeSwitch"],
      visibleLayers: ["act-arena", "act-ensemble"],
      focusHandles: ["ensembleM", "latentZ"],
      hudIndices: [1, 0, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 },
      goal: {
        prompt: "Falsify the safe-convex-average claim by exposing a temporal-ensembling collision across individually safe chunks.",
        hint: "If frame $k$ predicts a safe Left curve ($-z$) and frame $k+1$ predicts a safe Right curve ($+z$), where does their linear weighted sum $\\sum w_j a_t^{(j)}$ pass relative to the center pillar?",
        check: (sim, params) => {
          const act = simulateActEnsemble({
            latentZ: sim.latentZ,
            klBeta: Number(params.klBeta ?? 0.2),
            ensembleM: sim.ensembleM,
            modeSwitch: Boolean(params.modeSwitch)
          });
          return Boolean(params.modeSwitch) && act.collided;
        },
        progressText: (sim, params) => {
          const act = simulateActEnsemble({
            latentZ: sim.latentZ,
            klBeta: Number(params.klBeta ?? 0.2),
            ensembleM: sim.ensembleM,
            modeSwitch: Boolean(params.modeSwitch)
          });
          return `Chunks: ${params.modeSwitch ? "Alternating ±z" : "Consistent z"} · m=${sim.ensembleM.toFixed(3)} · ${act.collided ? "COLLISION ✓" : "CLEAR"}`;
        },
        insight:
          "Because ACT averages overlapping chunk predictions linearly, consecutive chunks from opposite modes cancel each other into the obstacle."
      },
      whyExplanation:
        "You just refuted the safe-convex-average assumption on a non-convex obstacle space. Even though every individual predicted chunk safely cleared the pillar on Left or Right, forming a convex linear blend $\\sum w_j a_t^{(j)}$ across alternating modes canceled their lateral bends straight into the obstacle center. Raising decay $m$ shortens buffer memory at the cost of less jitter smoothing, motivating single-sample generative policies next.",
      microCheck: {
        question:
          "An ACT policy has well-tuned $\\beta = 0.20$ so every individual predicted chunk clears the center pillar (`+0.30 m` Right or `-0.30 m` Left). A colleague proposes lowering exponential decay $m$ toward `0.01` to smooth out occasional frame-to-frame flips between Left and Right chunks. Why does lowering $m$ make collisions worse?",
        options: [
          "Smaller $m$ averages across a longer history ($\\bar{j} \\approx 1/m$) with nearly equal weights, canceling opposite `+0.30 m` and `-0.30 m` chunks directly onto the colliding `0.00 m` pillar center.",
          "Smaller $m$ causes exponential weights $\\exp(-m j)$ to turn negative after two frames.",
          "Lowering $m$ disables camera input while the robot crosses the pillar.",
          "Lowering $m$ increases the CVAE KL weight $\\beta$ past `1.2` automatically."
        ],
        correctIndex: 0,
        hint: "When $m \\to 0$, how do weights $\\exp(-m j)$ behave across consecutive alternating `+0.30 m` and `-0.30 m` chunks, and what is their unweighted average?",
        explanation:
          "Smaller $m$ widens the averaging window ($\\bar{j} \\approx 1/(e^m - 1)$), giving almost equal weight to recent Left and Right chunks so their lateral displacements cancel directly into the forbidden non-convex obstacle gap."
      },
      takeaway:
        "Linearly blending overlapping action chunks fails on multimodal tasks whenever successive chunks switch behavioral modes.",
      formalization: {
        label: "ACT Exponential Temporal Ensembling",
        formula:
          "\\tilde{a}_t = \\frac{\\sum_{j=0}^{k-1} \\exp(-m j)\\, a_t^{(j)}}{\\sum_{j=0}^{k-1} \\exp(-m j)}",
        note: "Temporal ensembling smooths unimodal jitter at low $m$, but cross-mode flips average $+z$ and $-z$ chunks directly into collision.",
        citations: ["act2023"]
      }
    },
    {
      id: "diffusion-conv-vs-attn",
      title: "Diffusion Policy: 1D Conv vs Self-Attention",
      bridgePages: [
        {
          id: "bridge-act-to-diffusion",
          kicker: "Concept Bridge",
          title: "Trading Linear Chunk Averaging for Iterative DDIM Denoising",
          body: "Steps 1 and 2 showed why CVAE collapse and linear temporal ensembling break on multimodal avoidance. **Diffusion Policy** avoids both traps by sampling **one coherent trajectory** of length $T_p$ from Gaussian noise via fast deterministic **DDIM** steps, then executing only a short receding-horizon slice $T_a$ before replanning.\n\nEven inside Diffusion Policy, the denoiser backbone shapes how accurately the arm tracks abrupt direction reversals. Next, test whether blunted velocity peaks come from 10-step DDIM sampling itself or from the denoiser wiring.",
          callout:
            "Compare local 1D temporal convolution against global Temporal Self-Attention inside 10-step DDIM denoising.",
          presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "conv1d", ddimSteps: 10, execHorizon: 8 },
          visibleLayers: ["diffusion-traj", "diffusion-ddim"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "On screen right now, the orange denoised trajectory runs `10` deterministic DDIM reverse steps yet noticeably rounds off the sharp green dashed velocity reversal peak.\n\nA student inspecting that blunted orange corner argues that `10` DDIM steps are simply too coarse to represent abrupt velocity kinks, claiming no denoiser backbone can capture the crisp peak at the same `10`-step budget. Falsify their claim at `10` DDIM steps by testing denoiser architectures (and inspect how step count affects RMSE).",
      tryPrompt:
        "Falsify the 10-step-coarseness claim by finding the denoiser architecture that restores the crisp velocity reversal peak at `10` DDIM steps, and inspect the RMSE-vs-steps curve.",
      presetPatch: {
        mode: "diffusion",
        klBeta: 0.25,
        modeSwitch: false,
        backbone: "conv1d",
        ddimSteps: 10,
        execHorizon: 8
      },
      visibleControls: ["backbone", "ddimSteps", "execHorizon"],
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      focusHandles: ["ddimSteps", "cornerAmp"],
      hudIndices: [3, 2, 1, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Falsify the 10-step-coarseness claim by restoring the crisp velocity reversal peak without local convolutional blurring.",
        hint: "Why does a local 1D temporal convolution act as a low-pass smoothing filter across adjacent timesteps, whereas which backbone links distant steps with data-dependent weights?",
        check: (_sim, params) => String(params.backbone ?? "conv1d") === "attention",
        progressText: (sim, params) => {
          const backbone = String(params.backbone ?? "conv1d") as DiffusionBackbone;
          const diff = simulateDiffusionPolicy({
            ddimSteps: sim.ddimSteps,
            backbone,
            cornerAmp: sim.cornerAmp,
            obsHorizon: 2,
            predHorizon: 32,
            execHorizon: Number(params.execHorizon ?? 8)
          });
          const convPct = (diff.peakPreservedConv / Math.max(0.01, diff.targetPeak)) * 100;
          const attnPct = (diff.peakPreservedAttn / Math.max(0.01, diff.targetPeak)) * 100;
          return `Denoiser: ${backbone === "attention" ? "Temporal Attn ✓" : "1D Conv"} · Peak Conv ${convPct.toFixed(0)}% vs Attn ${attnPct.toFixed(0)}%`;
        },
        insight:
          "Temporal Self-Attention avoids smoothing across slope discontinuities, preserving sharp velocity reversals without cross-mode averaging."
      },
      whyExplanation:
        "You just refuted the 10-step-coarseness claim by isolating the backbone's frequency response. A 1D temporal convolution multiplies the trajectory's spectrum by a fixed local low-pass kernel $H(\\omega)$ that blunts sudden slope discontinuities, whereas Temporal Self-Attention routes data-dependent pairwise weights across all $T_p$ timesteps to keep sharp contact reversals crisp. The tradeoff is slightly higher training sensitivity and hyperparameter tuning on small datasets.",
      takeaway:
        "Conditional DDIM rollouts commit to a single mode, while Temporal Self-Attention preserves sharp velocity reversals that 1D convolutions blur.",
      formalization: {
        label: "DDIM Reverse Step & Receding Horizon",
        formula:
          "x_{t_{\\text{prev}}} = \\sqrt{\\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{\\epsilon}_\\theta(x_t, o_t, t)",
        note: "Predicting $T_p$ steps from $T_o$ observations and executing $T_a$ steps avoids cross-mode averaging. Here $\\bar{\\alpha}_t$ is cumulative signal retention at denoising step $t$ and $\\hat{\\epsilon}_\\theta$ is the network's predicted noise residual.",
        citations: ["chi2023diffusion", "ho2020"]
      }
    },
    {
      id: "vla-wam-2026-lineage",
      title: "2026 VLA / WAM Architecture Pareto Frontier",
      bridgePages: [
        {
          id: "bridge-diffusion-to-lineage",
          kicker: "Concept Bridge",
          title: "From Single-Trajectory Denoising to Real-Time Hardware Budgets",
          body: "Step 3 showed that extra DDIM steps sharpen trajectory precision at the cost of extra neural passes. On real robot computers, closed-loop control speed obeys $\\text{Control Hz} = 1000 / (T_{\\text{VLM}} + N_{\\text{denoise}} T_{\\text{expert}})$. For instance, a `15 ms` cached VLM prefix plus `5` action-expert steps at `2 ms` each yields `1000 / 25 = 40 Hz`.\n\nNext, we move to the 2026 **Pareto frontier** scatter plot comparing early autoregressive token models, parallel continuous L1 and flow-matching VLAs, and scaled `14B` World-Action Models against live latency and VRAM limits.",
          callout:
            "Inspect how architectural choices trade GPU VRAM against control frequency across the 2026 Pareto frontier.",
          presetPatch: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
          visibleLayers: ["lineage-pareto"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the 2026 scatter plot right now, horizontal position tracks inference latency in milliseconds (left is faster), vertical position tracks VRAM in gigabytes (log scale), the dashed purple curve marks the **Pareto frontier**, and the green **SLA** crosshairs carve out the feasible deployment quadrant.\n\nA robotics architect looking at early token VLAs claims that no 2026 model can achieve `> 40 Hz` control without exceeding `16 GB` of VRAM, forcing compact edge GPUs back to slow `~4 Hz` autoregressive models. Test that claim directly on the Pareto scatter by inspecting a model bubble (and probing tighter edge **SLA** crosshairs).",
      tryPrompt:
        "Test the architect's VRAM-versus-speed claim by inspecting a 2026 model node on the Pareto scatter and probing which Wave 2 architectures survive tight edge **SLA** budgets.",
      presetPatch: {
        mode: "lineage",
        klBeta: 0.25,
        modeSwitch: false,
        backbone: "attention",
        ddimSteps: 10,
        execHorizon: 8
      },
      visibleControls: ["mode"],
      visibleLayers: ["lineage-pareto"],
      focusHandles: ["latencyBudget", "memoryBudget"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Evaluate the 2026 latency-memory Pareto frontier by inspecting a model node directly on the scatter plot.",
        hint: "Which Wave 2 model circles sit inside the lower-left fast/low-VRAM quadrant on the Pareto scatter, and what architectural shift moved them more than `10x` leftward?",
        check: (sim, params) => String(params.mode ?? "lineage") === "lineage" && sim.hasClickedModel,
        progressText: (sim, params) => {
          const sel =
            VLA_LINEAGE_MODELS.find((m) => m.id === sim.selectedModelId) ?? VLA_LINEAGE_MODELS[4];
          const pareto = evaluateVlaParetoBudget(sim.latencyBudgetMs, sim.memoryBudgetGb);
          return String(params.mode ?? "lineage") !== "lineage"
            ? "Return to 2026 Lineage mode and inspect a model bubble"
            : `Selected: ${sel.name} (${sel.controlHz.toFixed(0)} Hz, ${sel.vramGb.toFixed(1)} GB) · ${pareto.feasibleIds.length}/${VLA_LINEAGE_MODELS.length} fit SLA`;
        },
        insight:
          "Replacing sequential token decoding with continuous L1 or flow-matching experts shifts the Pareto frontier by >10× in control Hz."
      },
      whyExplanation:
        "You just refuted the high-VRAM speed barrier across the 2026 Pareto map. Replacing slow sequential autoregressive decoding (`3` to `5 Hz`) with parallel continuous L1 or VLM-cached flow experts (`SmolVLA`, `OpenVLA-OFT`, $\\pi_{0.5}$) leaps over `10x` leftward into `45` to `71 Hz` even inside modest edge VRAM. The honest systems tradeoff remains capability versus footprint: `14B` WAMs (`DreamZero`) demand workstation memory to co-predict rich future video.",
      takeaway:
        "Parallel continuous L1, flow matching, and accelerated Video+Action WAMs define the 2026 latency-memory Pareto frontier.",
      formalization: {
        label: "VLA Control Frequency & Joint WAM Loss",
        formula:
          "\\text{Control Hz} = \\frac{1000}{T_{\\text{VLM}} + N_{\\text{denoise}}\\, T_{\\text{expert}}}, \\qquad \\mathcal{L}_{\\text{WAM}} = \\mathcal{L}_{\\text{video}} + \\lambda\\,\\mathcal{L}_{\\text{action}}",
        note: "Continuous L1 regression and conditional flow matching unlock 45 to 71 Hz control, while DreamZero scales joint video-action prediction.",
        citations: [
          "lipman2023",
          "openvlaoft2025",
          "smolvla2025",
          "pi05_2025",
          "recap2025",
          "dreamzero2026"
        ]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab56-q1",
      kicker: "Concept Check",
      title: "Information-Bottleneck Mechanism of CVAE Posterior Collapse",
      question:
        "In ACT's objective $\\mathcal{L}_{\\text{ACT}} = \\|\\hat{a} - a\\|_1 + \\beta D_{\\text{KL}}(q_\\phi(z\\mid o_t, a) \\parallel \\mathcal{N}(0, I))$, a teammate raises $\\beta$ sharply to smooth the latent space on a symmetric Left/Right obstacle task, and the robot starts colliding dead center. What mathematical mechanism caused the crash?",
      options: [
        "High $\\beta$ forces the decoder to spawn ten separate branches whose trajectories diverge off the table.",
        "Because $D_{\\text{KL}}$ upper-bounds mutual information $I_q(Z; A \\mid O)$, over-weighting $\\beta$ drives $q_\\phi \\to \\mathcal{N}(0, I)$ ($z_{\\text{eff}} \\to 0$), stripping branch bits so the decoder reverts to the colliding bimodal average.",
        "Large $\\beta$ reduces GPU latency to `0 ms`, outrunning camera frame capture.",
        "Increasing $\\beta$ switches the policy from CVAE chunking into 1D temporal convolution."
      ],
      correctIndex: 1,
      hint: "In the information-bottleneck bound $D_{\\text{KL}}(q_\\phi \\parallel p) \\ge I_q(Z; A \\mid O)$, what happens to the left-vs-right branch information carried by $z$ as $\\beta \\gg 1$?",
      explanation:
        "When $\\beta$ dominates reconstruction loss, an expressive transformer decoder lowers total loss by matching the prior $\\mathcal{N}(0, I)$ identically ($I_q(Z; A \\mid O) \\to 0$). Without $z$ to distinguish Left from Right, the decoder minimizes L1 error by heading straight into the center pillar.",
      presetPatch: { mode: "act", klBeta: 1.4, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab56-q2",
      kicker: "Concept Check",
      title: "Frequency-Domain Contrast: 1D Conv vs Temporal Self-Attention",
      question:
        "A robot must tap a switch and reverse velocity abruptly inside a 32-step Diffusion Policy horizon. Why does a 1D temporal convolution denoiser systematically undershoot the reversal peak compared to Temporal Self-Attention at the exact same `10` DDIM steps?",
      options: [
        "1D temporal convolutions ignore camera observation embeddings $o_t$ during reverse steps.",
        "Temporal Self-Attention skips the reverse ODE entirely and outputs open-loop L1 averages.",
        "A 1D convolutional kernel acts as a local low-pass filter $H(\\omega)$ that averages neighboring timesteps across slope discontinuities, whereas self-attention assigns data-dependent global weights across all $T_p$ steps without local smoothing.",
        "1D temporal convolutions cannot represent negative velocities in continuous action spaces."
      ],
      correctIndex: 2,
      hint: "How does a fixed local sliding average $(h * a)_t$ treat a high-frequency corner in time compared to pairwise softmax attention across timesteps?",
      explanation:
        "Convolving with local temporal kernels attenuates high-frequency Fourier components at sharp velocity reversals. Global self-attention routes sharp phase transitions dynamically across the entire horizon, preserving peak amplitude cleanly.",
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      camera: { scale: 1.04, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab56-q3",
      kicker: "Concept Check",
      title: "Receding-Horizon Execution T_a vs Cross-Mode Ensembling",
      question:
        "In Diffusion Policy's receding-horizon schedule $(T_o, T_p, T_a)$, why does committing to execute $T_a = 8$ consecutive steps from a single denoised chunk prevent the mode-flip collision seen in ACT's temporal ensembling, and what happens if you shrink $T_a$ all the way to `1`?",
      options: [
        "Shrinking $T_a$ to `1` prevents mode switching completely while cutting GPU compute by `8x`.",
        "Committing to $T_a = 8$ averages the last `8` chunks linearly, whereas $T_a = 1$ disables DDIM.",
        "Execution horizon $T_a$ only controls camera resolution and never affects obstacle clearance.",
        "Executing $T_a = 8$ steps from one sample commits the arm coherently onto one side of the obstacle without linear cross-branch averaging; shrinking $T_a \\to 1$ replans every tick, risking mid-obstacle mode dithering and `8x` more GPU calls."
      ],
      correctIndex: 3,
      hint: "What happens when the arm commits to `8` consecutive steps from *one* denoised mode versus re-sampling a fresh multimodal draw on every single motor tick?",
      explanation:
        "A moderate execution slice $T_a$ locks the arm firmly past a symmetric bifurcation on one coherent sampled trajectory while amortizing inference cost. Shrinking $T_a$ to `1` maximizes reactivity at the risk of hesitating between Left and Right branches.",
      presetPatch: { mode: "act", klBeta: 0.2, modeSwitch: true, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena", "act-ensemble"],
      camera: { scale: 1.04, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab56-q4",
      kicker: "Concept Check",
      title: "Computing Control Frequency on the 2026 VLA Pareto Frontier",
      question:
        "A Wave 2 flow-matching VLA spends $T_{\\text{VLM}} = 12\\,\\text{ms}$ on one cached VLM prefix pass and $T_{\\text{expert}} = 1.6\\,\\text{ms}$ per denoising step over $N_{\\text{denoise}} = 5$ steps. Using $\\text{Control Hz} = 1000 / (T_{\\text{VLM}} + N_{\\text{denoise}} T_{\\text{expert}})$, what control frequency does it achieve, and why did Wave 1 autoregressive VLAs stall near `4 Hz`?",
      options: [
        "It reaches `1000 / (12 + 8) = 50 Hz`, whereas Wave 1 models decoded discrete 256-bin action tokens sequentially one-by-one through the heavy LLM, burning `~200` to `300 ms` per chunk.",
        "It reaches `1000 / 12 = 83 Hz`, because Action Expert denoising steps execute in zero time.",
        "It stalls at `1000 / (5 × 12) = 16.7 Hz`, because the VLM prefix must re-run on every flow step.",
        "It reaches `1000 / 1.6 = 625 Hz`, because `T_VLM` only runs once per episode at startup."
      ],
      correctIndex: 0,
      hint: "What total latency does $T_{\\text{VLM}} + N_{\\text{denoise}} T_{\\text{expert}} = 12 + 5(1.6)$ produce, and what frequency results from `1000 ms/s` divided by that latency?",
      explanation:
        "Total latency is $12 + 5 \\times 1.6 = 20\\,\\text{ms}$, yielding `1000 / 20 = 50 Hz`. Caching the VLM prefix once and decoding continuous chunks in parallel eliminates Wave 1's slow token-by-token autoregressive loop.",
      presetPatch: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["lineage-pareto"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab56-q5",
      kicker: "Concept Check",
      title: "DDIM Step-Count Scaling: ODE Error vs Control Latency",
      question:
        "An engineer running a DDIM Diffusion Policy considers raising reverse steps from $N_{\\text{denoise}} = 2$ to $N_{\\text{denoise}} = 10$ (and asks whether `1000` DDPM steps would be even better for live robotics). Which tradeoff governs $N_{\\text{denoise}}$?",
      options: [
        "Raising $N_{\\text{denoise}}$ from `2` to `10` increases cross-mode averaging between Left and Right branches.",
        "Moving from `2` to `10` deterministic DDIM steps sharply reduces probability-flow ODE discretization error at a linear latency cost ($N_{\\text{denoise}} T_{\\text{expert}}$), whereas `1000` stochastic DDPM steps blow past real-time latency budgets by `100x`.",
        "Increasing DDIM steps turns Temporal Self-Attention into a local 1D convolution.",
        "DDIM step count has zero impact on latency because all reverse steps run simultaneously in one forward pass."
      ],
      correctIndex: 1,
      hint: "In $\\text{Control Hz} = 1000 / (T_{\\text{VLM}} + N_{\\text{denoise}} T_{\\text{expert}})$, how does latency scale with $N_{\\text{denoise}}$, and why does ODE discretization RMSE flatten out around `10` DDIM steps?",
      explanation:
        "Because DDIM integrates the deterministic probability-flow ODE sequentially, raising steps from `2` to `10` slashes discretization RMSE cleanly while adding only modest expert passes; pushing to `1000` DDPM steps yields negligible accuracy gain while ruining real-time Hz.",
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      camera: { scale: 1.04, nx: 0.5, ny: 0.48 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-56-intro-1",
      slideIds: ["intro-0-overview", "intro-1-averaging-crash"],
      title: "Why L2 and L1 Regression Predict Invalid Midpoints on Multimodal Data",
      category: "theory",
      markdown:
        "Minimizing expected squared error $\\mathbb{E}_{a \\sim p(a\\mid o)}[\\|\\hat{a} - a\\|_2^2]$ has the unique analytical minimizer $\\hat{a}^* = \\mathbb{E}[a \\mid o]$, the conditional mean. When demonstrations split evenly between $+y_0$ (Right) and $-y_0$ (Left), the conditional mean sits at $\\hat{y}^* = 0$, directly inside the obstacle. Even L1 regression (the conditional median) is unstable anywhere between symmetric modes, necessitating latent-variable or generative policies [@act2023; @chi2023diffusion].",
      formula: "\\arg\\min_{\\hat{a}} \\mathbb{E}_{a \\sim \\frac{1}{2}\\delta_{-y_0} + \\frac{1}{2}\\delta_{+y_0}}\\left[\\|\\hat{a} - a\\|_2^2\\right] = 0 \\notin \\text{supp}(p)",
      citations: ["act2023", "chi2023diffusion"]
    },
    {
      id: "dd-56-intro-2",
      slideId: "intro-2-act-cvae",
      title: "ELBO Derivation and Beta-VAE Posterior Collapse in ACT",
      category: "theory",
      markdown:
        "**ACT** [@act2023] trains a conditional VAE [@kingma2014vae] by minimizing $\\|\\hat{a} - a\\|_1 + \\beta\\,D_{\\text{KL}}(q_\\phi(z\\mid o_t, a) \\parallel \\mathcal{N}(0, I))$. By the information-bottleneck view of the ELBO, the KL term upper-bounds mutual information $I(Z; A \\mid O)$. When $\\beta$ is too large, a powerful transformer decoder minimizes total loss by ignoring $z$ completely ($q_\\phi \\approx \\mathcal{N}(0, I)$, $I(Z; A \\mid O) \\to 0$), causing **posterior collapse**.",
      formula: "D_{\\text{KL}}\\big(q_\\phi(z\\mid o, a)\\,\\|\\,p(z)\\big) \\ge I_q(Z; A \\mid O) \\xrightarrow{\\beta \\gg 1} 0",
      citations: ["act2023", "kingma2014vae"]
    },
    {
      id: "dd-56-intro-3",
      slideId: "intro-3-temporal-ensembling",
      title: "Exponential Ensembling Weights and Non-Convex Mode Blending",
      category: "architecture",
      markdown:
        "In **ACT** [@act2023], maintaining a rolling queue of the last $k$ overlapping chunk predictions yields $\\tilde{a}_t = \\sum_{j=0}^{k-1} w_j a_t^{(j)}$ with normalized weights $w_j \\propto \\exp(-m j)$. While smoothing high-frequency jitter inside a convex unimodal valley, any policy that flips between disjoint modes across consecutive frames produces a weighted sum inside the forbidden non-convex gap between them.",
      formula: "\\tilde{a}_t = \\frac{\\sum_{j=0}^{k-1} \\exp(-m j)\\,a_t^{(j)}}{\\sum_{j=0}^{k-1} \\exp(-m j)}, \\qquad w_j > 0,\\; \\sum_j w_j = 1",
      citations: ["act2023"]
    },
    {
      id: "dd-56-intro-4",
      slideId: "intro-4-diffusion-idea",
      title: "Score-Based Sampling and Receding-Horizon Action Chunking",
      category: "theory",
      markdown:
        "**Diffusion Policy** [@chi2023diffusion] models the multimodal action distribution $p(A_t \\mid o_t)$ via its score $\\nabla_{A} \\log p_t(A \\mid o_t)$ [@ho2020; @song2021]. Starting from $A^K \\sim \\mathcal{N}(0, I)$, iterative denoising flows cleanly into one local peak of $p(A_t \\mid o_t)$. Executing $T_a$ of $T_p$ predicted steps from $T_o$ recent observations balances closed-loop reactivity against multimodal temporal commitment.",
      formula: "A^{k-1} = \\alpha\\!\\left(A^k - \\gamma\\,\\epsilon_\\theta(A^k, o_t, k)\\right) + \\sigma\\,\\xi, \\qquad T_o \\le T_a \\le T_p",
      citations: ["chi2023diffusion", "ho2020", "song2021"]
    },
    {
      id: "dd-56-intro-5",
      slideId: "intro-5-ddim-backbone",
      title: "Frequency Response of 1D Temporal Conv vs Self-Attention",
      category: "architecture",
      markdown:
        "A 1D temporal convolution with kernel weights $h_k$ multiplies the action trajectory's discrete Fourier spectrum by $H(\\omega)$, acting as a low-pass smoothing filter that attenuates high-frequency velocity kinks. By contrast, **Temporal Self-Attention** [@vaswani2017attention] computes input-dependent pairwise weights across all $T_p$ timesteps, letting sharp contact reversals pass unattenuated [@chi2023diffusion].",
      formula: "\\text{Conv}: (h * a)_t = \\sum_k h_k a_{t-k}, \\qquad \\text{Attn}: \\tilde{a}_t = \\sum_{s=1}^{T_p} \\operatorname{softmax}\\!\\left(\\frac{q_t^\\top k_s}{\\sqrt{d}}\\right) v_s",
      citations: ["chi2023diffusion", "vaswani2017attention"]
    },
    {
      id: "dd-56-intro-6",
      slideId: "intro-6-pareto-axes",
      title: "Multi-Objective Pareto Dominance Under Hardware SLA Constraints",
      category: "systems",
      markdown:
        "An architecture $m_1$ **Pareto-dominates** $m_2$ if $m_1$ achieves both lower latency ($T_1 \\le T_2$) and lower VRAM ($M_1 \\le M_2$) with at least one strict inequality. On real embedded robots, deployment requires solving a constrained feasibility check inside the Service-Level Agreement box $(T \\le T_{\\text{SLA}},\\; M \\le M_{\\text{SLA}})$, exposing why compact flow experts dominate edge arms [@smolvla2025; @openvlaoft2025].",
      formula: "\\mathcal{F}_{\\text{SLA}} = \\left\\{m : T(m) \\le T_{\\text{SLA}} \\;\\land\\; \\text{VRAM}(m) \\le M_{\\text{SLA}}\\right\\}",
      citations: ["smolvla2025", "openvlaoft2025"]
    },
    {
      id: "dd-56-intro-7",
      slideId: "intro-7-2026-shift",
      title: "Architectural Lineage: Autoregressive Tokens to Flow & 14B WAMs",
      category: "systems",
      markdown:
        "Early VLAs (**RT-2** [@rt2_2023], **OpenVLA** [@openvla2024]) decoded actions autoregressively (`3` to `5 Hz`). **OpenVLA-OFT** [@openvlaoft2025] achieved a `26x` to `30x` speedup by replacing sequential tokens with parallel continuous L1 action chunks, while **SmolVLA** [@smolvla2025] and $\\pi_{0.5}$ [@pi05_2025] paired reusable VLM prefixes with flow-matching experts [@lipman2023]. **DreamZero** [@dreamzero2026] pushes further into `14B` joint video-action world models.",
      formula: "\\text{Wave 1 (AR)}: \\sim 4\\,\\text{Hz} \\;\\longrightarrow\\; \\text{Wave 2 (Parallel/Flow)}: 45\\text{ to }71\\,\\text{Hz} \\;\\longrightarrow\\; \\text{Wave 3 (14B WAM)}",
      citations: ["rt2_2023", "openvla2024", "openvlaoft2025", "smolvla2025", "pi05_2025", "dreamzero2026", "lipman2023"]
    },
    {
      id: "dd-56-step-1",
      slideId: "act-cvae-collapse",
      title: "Mitigating Posterior Collapse: KL Annealing and Free Bits",
      category: "theory",
      markdown:
        "Because ACT's transformer decoder is expressive enough to ignore $z$ early in training, practitioners prevent posterior collapse via **KL annealing** (ramping $\\beta$ slowly from `0` to its target), **cyclical beta schedules**, or **free-bits** thresholds that stop penalizing $D_{\\text{KL}}$ below a floor $\\lambda_{\\text{bits}}$ per latent dimension [@act2023; @kingma2014vae].",
      formula: "\\mathcal{L}_{\\text{free-bits}} = \\|\\hat{a} - a\\|_1 + \\beta \\sum_{i=1}^{d_z} \\max\\!\\Big(\\lambda_{\\text{bits}},\\; D_{\\text{KL}}\\big(q_\\phi(z_i\\mid o, a)\\,\\|\\,\\mathcal{N}(0,1)\\big)\\Big)",
      citations: ["act2023", "kingma2014vae"]
    },
    {
      id: "dd-56-bridge-2",
      slideId: "bridge-cvae-to-ensemble",
      title: "Why Temporal Ensembling Decay m Trades Smoothness Against Lag",
      category: "theory",
      markdown:
        "In ACT's exponential queue $w_j \\propto \\exp(-m j)$, the effective averaging window scales as $1/m$ frames. Small $m$ (`0.01`) averages heavily across old predictions, dampening sensor noise at the cost of sluggish response when targets move and severe mode-flip averaging; large $m$ (`0.5`) trusts the newest chunk closely, behaving nearly like raw receding-horizon replanning [@act2023].",
      formula: "\\bar{j}_{\\text{lag}} = \\frac{\\sum_{j=0}^{k-1} j\\,e^{-mj}}{\\sum_{j=0}^{k-1} e^{-mj}} \\approx \\frac{1}{e^m - 1} \\quad (k \\gg 1)",
      citations: ["act2023"]
    },
    {
      id: "dd-56-step-2",
      slideId: "act-temporal-ensembling",
      title: "Comparing Linear Ensembling vs Prefix-Guided Flow Stitching (RTC)",
      category: "systems",
      markdown:
        "Both ACT ensembling [@act2023] and Lab 5.2's Real-Time Action Chunking (**RTC**) solve chunk-boundary jitter, yet they behave oppositely on multimodal tasks. Linear ensembling combines two independently sampled chunks *after* generation, averaging opposite branches into collision. Prefix-guided flow conditions the *next* sample directly on the committed prefix so the denoiser commits consistently to the active branch.",
      formula: "\\text{ACT: } \\tilde{a} = \\alpha a^{(1)} + (1-\\alpha) a^{(2)} \\quad \\text{vs} \\quad \\text{RTC: } a^{(2)} \\sim p\\!\\left(a \\mid o_t,\\, a^{(1)}_{0:d}\\right)",
      citations: ["act2023", "chi2023diffusion"]
    },
    {
      id: "dd-56-bridge-3",
      slideId: "bridge-act-to-diffusion",
      title: "Probability Flow ODE and Deterministic DDIM Reverse Steps",
      category: "theory",
      markdown:
        "Every diffusion SDE shares the same marginal distributions as a deterministic **Probability Flow ODE** [@song2021]. **DDIM** [@ho2020] discretizes that ODE directly using cumulative signal schedule $\\bar{\\alpha}_t$, eliminating random injection noise $\\sigma = 0$ and enabling `10`-step deterministic rollouts (`100x` faster than `1000`-step DDPM) suitable for `20` to `50 Hz` robotics [@chi2023diffusion].",
      formula: "\\hat{x}_0 = \\frac{x_t - \\sqrt{1 - \\bar{\\alpha}_t}\\,\\hat{\\epsilon}_\\theta}{\\sqrt{\\bar{\\alpha}_t}}, \\qquad x_{t_{\\text{prev}}} = \\sqrt{\\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{\\epsilon}_\\theta",
      citations: ["song2021", "ho2020", "chi2023diffusion"]
    },
    {
      id: "dd-56-step-3",
      slideId: "diffusion-conv-vs-attn",
      title: "Choosing Execution Horizon T_a Between Reactivity and Coherence",
      category: "systems",
      markdown:
        "Within receding-horizon control $(T_o, T_p, T_a)$, shortening execution horizon $T_a$ increases replanning frequency and disturbance rejection, yet risks mode switching mid-maneuver if the robot hesitates near a symmetric boundary. Longer $T_a$ locks cleanly onto one branch and amortizes GPU inference across more motor ticks at the cost of slower reaction to sudden target shifts [@chi2023diffusion].",
      formula: "f_{\\text{replan}} = \\frac{f_{\\text{motor}}}{T_a}, \\qquad T_{\\text{commit}} = \\frac{T_a}{f_{\\text{motor}}}",
      citations: ["chi2023diffusion", "lipman2023"]
    },
    {
      id: "dd-56-bridge-4",
      slideId: "bridge-diffusion-to-lineage",
      title: "Amortizing VLM Prefill Across Multi-Step Action Expert Loops",
      category: "systems",
      markdown:
        "In dual-backbone flow VLAs ($\\pi_0$ [@pi0_2024], **SmolVLA** [@smolvla2025]), total chunk latency splits into one VLM prefix pass $T_{\\text{VLM}}$ plus $N_{\\text{denoise}}$ lightweight Action Expert evaluations $T_{\\text{expert}}$. Moving from curved diffusion trajectories to straight **Conditional Flow Matching** [@lipman2023] cuts $N_{\\text{denoise}}$ from `16` down to `4` to `10` steps without losing trajectory fidelity.",
      formula: "\\text{Control Hz} = \\frac{1000}{T_{\\text{VLM}} + N_{\\text{denoise}}\\,T_{\\text{expert}}}",
      citations: ["pi0_2024", "smolvla2025", "lipman2023"]
    },
    {
      id: "dd-56-step-4",
      slideId: "vla-wam-2026-lineage",
      title: "OpenVLA-OFT Parallel Decoding vs Flow Experts vs 14B DreamZero",
      category: "architecture",
      markdown:
        "**OpenVLA-OFT** [@openvlaoft2025] proves that parallel continuous L1 decoding + FiLM conditioning delivers `70+ Hz` on unimodal tasks, whereas **SmolVLA** [@smolvla2025] and $\\pi_{0.5}$ [@pi05_2025] paired with **RECAP** [@recap2025] preserve full multimodal flow expressivity at `45` to `60 Hz`. At the high-VRAM end, **DreamZero** [@dreamzero2026] scales to `14B` parameters to co-predict future world video and zero-shot actions.",
      formula: "\\mathcal{L}_{\\text{WAM}} = \\mathcal{L}_{\\text{video}}(\\hat{z}_{t:t+H}) + \\lambda\\,\\mathcal{L}_{\\text{action}}(\\hat{a}_{t:t+H})",
      citations: ["openvlaoft2025", "smolvla2025", "pi05_2025", "recap2025", "dreamzero2026"]
    }
  ],
  initSim(params): Lab56Sim {
    const ddimSteps = clamp(Math.round(Number(params.ddimSteps ?? 10)), 2, 20);
    return {
      latentZ: 0.80,
      ensembleM: 0.02,
      cornerAmp: 0.85,
      ddimSteps,
      latencyBudgetMs: 90,
      memoryBudgetGb: 20,
      selectedModelId: "smolvla",
      hasClickedModel: false,
      actYScale: 260,
      lastDdimParam: ddimSteps,
      modelHitBoxes: []
    };
  },
  resetSim(sim, params) {
    const ddimSteps = clamp(Math.round(Number(params.ddimSteps ?? 10)), 2, 20);
    sim.latentZ = 0.80;
    sim.ensembleM = 0.02;
    sim.cornerAmp = 0.85;
    sim.ddimSteps = ddimSteps;
    sim.latencyBudgetMs = 90;
    sim.memoryBudgetGb = 20;
    sim.selectedModelId = "smolvla";
    sim.hasClickedModel = false;
    sim.lastDdimParam = ddimSteps;
  },
  getHud(sim, params): HudMetric[] {
    syncLab56Params(sim, params);
    const mode = String(params.mode ?? "act") as Lab56Mode;
    const klBeta = Number(params.klBeta ?? 0.25);
    const modeSwitch = Boolean(params.modeSwitch);
    const backbone = String(params.backbone ?? "attention") as DiffusionBackbone;
    const execHorizon = Number(params.execHorizon ?? 8);

    if (mode === "act") {
      const act = simulateActEnsemble({
        latentZ: sim.latentZ,
        klBeta,
        ensembleM: sim.ensembleM,
        modeSwitch
      });
      return [
        { label: "Latent z / z_eff", value: `${sim.latentZ.toFixed(2)} / ${act.zEffective.toFixed(2)}`, tone: "purple" },
        { label: "Ensemble m", value: sim.ensembleM.toFixed(3), tone: "blue" },
        {
          label: "Obstacle Clearance",
          value: (act.minObstacleDist - act.obstacleRadius).toFixed(3),
          unit: "m",
          tone: act.collided ? "red" : "green"
        },
        {
          label: "Path Status",
          value: act.collided ? "COLLISION" : "CLEAR",
          tone: act.collided ? "red" : "green"
        }
      ];
    }

    if (mode === "diffusion") {
      const diff = simulateDiffusionPolicy({
        ddimSteps: sim.ddimSteps,
        backbone,
        cornerAmp: sim.cornerAmp,
        obsHorizon: 2,
        predHorizon: 32,
        execHorizon
      });
      return [
        { label: "Horizon (To,Tp,Ta)", value: `(${diff.obsHorizon},${diff.predHorizon},${diff.execHorizon})`, tone: "purple" },
        { label: "DDIM Steps", value: `${sim.ddimSteps}`, tone: "blue" },
        {
          label: "Final RMSE",
          value: diff.finalRmse.toFixed(3),
          tone: diff.finalRmse < 0.08 ? "green" : "orange"
        },
        {
          label: "Reversal Peak",
          value: `${((backbone === "attention" ? diff.peakPreservedAttn : diff.peakPreservedConv) / Math.max(0.01, diff.targetPeak) * 100).toFixed(0)}%`,
          tone: backbone === "attention" ? "green" : "orange"
        }
      ];
    }

    const pareto = evaluateVlaParetoBudget(sim.latencyBudgetMs, sim.memoryBudgetGb);
    return [
      { label: "Latency SLA", value: `${sim.latencyBudgetMs.toFixed(0)}`, unit: "ms", tone: "blue" },
      { label: "VRAM Budget", value: `${sim.memoryBudgetGb.toFixed(1)}`, unit: "GB", tone: "purple" },
      {
        label: "Feasible Models",
        value: `${pareto.feasibleIds.length} / ${VLA_LINEAGE_MODELS.length}`,
        tone: pareto.feasibleIds.length > 0 ? "green" : "red"
      },
      {
        label: "Fastest Fit",
        value: pareto.fastestFeasible ? pareto.fastestFeasible.name : "None",
        tone: pareto.fastestFeasible ? "green" : "red"
      }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const sim = state.sim;
    syncLab56Params(sim, state.params);
    const mode = String(state.params.mode ?? "act") as Lab56Mode;
    const g = computeInnerGeom(safe);

    if (mode === "act") {
      const showEnsemble = hasLayer(state, "act-ensemble");
      const panels = computeResponsiveTwoPanels(g.innerRect, true, showEnsemble, {
        pad: 0,
        gap: 10,
        topFrac: 0.62,
        minSideBySideW: 99999
      });
      const topBox = panels.left;
      const botBox = panels.right;
      const arenaX = topBox.x + 16;
      const arenaW = Math.max(60, topBox.w - 32);
      const arenaY = topBox.y + 12;
      const arenaH = Math.max(40, topBox.h - 20);
      const midY = arenaY + arenaH * 0.5;
      const yScale = arenaH * 1.1;
      sim.actYScale = yScale;

      const zx = arenaX + 0.18 * arenaW;
      const zy = midY - (sim.latentZ / 2) * 0.34 * yScale;

      const candidates: DragHandle[] = [
        {
          id: "latentZ",
          x: clamp(zx, arenaX + 14, arenaX + arenaW - 14),
          y: clamp(zy, arenaY + 14, arenaY + arenaH - 14),
          radius: 8,
          label: `z = ${sim.latentZ.toFixed(2)}`
        }
      ];

      if (showEnsemble) {
        const mBarW = Math.max(60, Math.min(safe.w - 24, botBox.w - 28));
        const mBarX = botBox.x + (botBox.w - mBarW) * 0.5;
        const mx = mBarX + clamp((sim.ensembleM - 0.005) / 0.795, 0, 1) * mBarW;
        const my = botBox.y + botBox.h - 16;
        candidates.push({
          id: "ensembleM",
          x: clamp(mx, mBarX + 8, mBarX + mBarW - 8),
          y: my,
          radius: 8,
          label: `m = ${sim.ensembleM.toFixed(3)}`
        });
      }

      return candidates.filter((h) => isHandleFocused(state, h.id));
    }

    if (mode === "diffusion") {
      const showDdim = hasLayer(state, "diffusion-ddim");
      const panels = computeResponsiveTwoPanels(g.innerRect, true, showDdim, {
        pad: 0,
        gap: 10,
        topFrac: 0.60,
        minSideBySideW: 99999
      });
      const topBox = panels.left;
      const botBox = panels.right;
      const plotX = topBox.x + (topBox.w < 360 ? 18 : 30);
      const plotW = Math.max(60, topBox.w - (topBox.w < 360 ? 32 : 48));
      const plotY = topBox.y + (topBox.w < 420 ? 34 : 18);
      const plotH = Math.max(40, topBox.h - (topBox.w < 420 ? 44 : 30));
      const midY = plotY + plotH * 0.52;
      const yScale = plotH * 0.42;

      const peakX = plotX + 0.45 * plotW;
      const peakY = midY - sim.cornerAmp * yScale;

      const candidates: DragHandle[] = [
        {
          id: "cornerAmp",
          x: peakX,
          y: clamp(peakY, plotY + 12, plotY + plotH - 12),
          radius: 8,
          label: `Peak ${sim.cornerAmp.toFixed(2)}`
        }
      ];

      if (showDdim) {
        const dW = Math.max(60, Math.min(safe.w - 24, botBox.w - 28));
        const dX = botBox.x + (botBox.w - dW) * 0.5;
        const stepX = dX + ((sim.ddimSteps - 2) / 18) * dW;
        const stepY = botBox.y + botBox.h - 16;
        candidates.push({
          id: "ddimSteps",
          x: clamp(stepX, dX + 8, dX + dW - 8),
          y: stepY,
          radius: 8,
          label: `${sim.ddimSteps} DDIM`
        });
      }

      return candidates.filter((h) => isHandleFocused(state, h.id));
    }

    // Mode C: Pareto SLA Crosshair Handles
    const padL = g.innerW < 380 ? 36 : 50;
    const padR = g.innerW < 380 ? 12 : 22;
    const plotX = g.innerX + padL;
    const plotW = Math.max(80, g.innerW - padL - padR);
    const plotY = g.innerY + 18;
    const plotH = Math.max(60, g.innerH - 46);

    const lx = plotX + clamp((sim.latencyBudgetMs - 10) / 315, 0.04, 0.96) * plotW;
    const my = plotY + plotH - clamp((Math.log10(sim.memoryBudgetGb) - 0) / 2.15, 0.04, 0.96) * plotH;

    return [
      {
        id: "latencyBudget",
        x: lx,
        y: plotY + 16,
        radius: 8,
        label: `SLA ≤ ${sim.latencyBudgetMs.toFixed(0)}ms`
      },
      {
        id: "memoryBudget",
        x: plotX + plotW - 18,
        y: my,
        radius: 8,
        label: `VRAM ≤ ${sim.memoryBudgetGb.toFixed(1)}GB`
      }
    ].filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: Lab56Sim) {
    const g = computeInnerGeom(ctx.safe);

    if (handleId === "latentZ") {
      const yScale = sim.actYScale > 20 ? sim.actYScale : (g.innerH * 0.62 - 20) * 1.1;
      sim.latentZ = clamp(sim.latentZ - (ctx.dy / (0.34 * yScale)) * 2, -2, 2);
    } else if (handleId === "ensembleM") {
      const mBarW = Math.max(60, Math.min(ctx.safe.w - 24, g.innerW - 28));
      sim.ensembleM = clamp(sim.ensembleM + (ctx.dx / mBarW) * 0.795, 0.005, 0.8);
    } else if (handleId === "cornerAmp") {
      const topH = g.innerH * 0.60;
      const plotH = Math.max(40, topH - 34);
      const yScale = plotH * 0.42;
      sim.cornerAmp = clamp(sim.cornerAmp - ctx.dy / yScale, 0.35, 1.0);
    } else if (handleId === "ddimSteps") {
      const dW = Math.max(60, Math.min(ctx.safe.w - 24, g.innerW - 28));
      const dX = g.innerX + (g.innerW - dW) * 0.5;
      const t = clamp((ctx.x - dX) / dW, 0, 1);
      sim.ddimSteps = Math.round(2 + t * 18);
    } else if (handleId === "latencyBudget") {
      const padL = g.innerW < 380 ? 36 : 50;
      const padR = g.innerW < 380 ? 12 : 22;
      const plotX = g.innerX + padL;
      const plotW = Math.max(80, g.innerW - padL - padR);
      const t = clamp((ctx.x - plotX) / plotW, 0.03, 0.98);
      sim.latencyBudgetMs = Math.round(10 + t * 315);
    } else if (handleId === "memoryBudget") {
      const plotY = g.innerY + 18;
      const plotH = Math.max(60, g.innerH - 46);
      const t = clamp(1 - (ctx.y - plotY) / plotH, 0.04, 0.98);
      sim.memoryBudgetGb = Number(Math.pow(10, t * 2.15).toFixed(1));
    }
  },
  onClick(ctx: PointerCtx, sim: Lab56Sim) {
    if (String(ctx.params.mode ?? "act") !== "lineage") return false;
    for (const box of sim.modelHitBoxes) {
      if (Math.hypot(ctx.x - box.x, ctx.y - box.y) <= box.r + 8) {
        sim.selectedModelId = box.id;
        sim.hasClickedModel = true;
        return true;
      }
    }
    return false;
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const sim = state.sim;
    syncLab56Params(sim, state.params);
    const mode = String(state.params.mode ?? "act") as Lab56Mode;
    const klBeta = Number(state.params.klBeta ?? 0.25);
    const modeSwitch = Boolean(state.params.modeSwitch);
    const backbone = String(state.params.backbone ?? "attention") as DiffusionBackbone;
    const execHorizon = Number(state.params.execHorizon ?? 8);

    const g = computeInnerGeom(safe);
    const title =
      mode === "act"
        ? "ACT CVAE Bimodal Decoder & Temporal Ensembling"
        : mode === "diffusion"
        ? "Diffusion Policy Receding Horizon & DDIM Denoising"
        : "2026 VLA / WAM Architecture Lineage & Pareto Frontier";
    const sub =
      mode === "act"
        ? `β=${klBeta.toFixed(2)} · m=${sim.ensembleM.toFixed(3)} · ${modeSwitch ? "Flip ±z" : "Fixed z"}`
        : mode === "diffusion"
        ? `(To=2, Tp=32, Ta=${execHorizon}) · ${sim.ddimSteps} DDIM steps`
        : `SLA ≤ ${sim.latencyBudgetMs.toFixed(0)} ms · VRAM ≤ ${sim.memoryBudgetGb.toFixed(1)} GB`;

    const inner = drawPanelFrame(ctx, g.x, g.y, g.w, g.h, title, sub, PALETTE.purple);
    const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(60, inner.w - 4), h: Math.max(60, inner.h - 4) };

    if (mode === "act") {
      const act = simulateActEnsemble({
        latentZ: sim.latentZ,
        klBeta,
        ensembleM: sim.ensembleM,
        modeSwitch
      });
      const showEnsemble = hasLayer(state, "act-ensemble");
      const panels = computeResponsiveTwoPanels(g.innerRect, true, showEnsemble, {
        pad: 0,
        gap: 10,
        topFrac: 0.62,
        minSideBySideW: 99999
      });
      const topBox = panels.left;
      const botBox = panels.right;
      drawRoundedBox(ctx, topBox.x, topBox.y, topBox.w, topBox.h, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const arenaX = topBox.x + 16;
      const arenaW = Math.max(60, topBox.w - 32);
      const arenaY = topBox.y + 12;
      const arenaH = Math.max(40, topBox.h - 20);
      const midY = arenaY + arenaH * 0.5;
      const yScale = arenaH * 1.1;
      sim.actYScale = yScale;
      const toX = (xn: number) => arenaX + xn * arenaW;
      const toY = (yn: number) => midY - yn * yScale;

      // Centerline
      ctx.beginPath();
      ctx.moveTo(arenaX, midY);
      ctx.lineTo(arenaX + arenaW, midY);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.stroke();

      // Left / Right bimodal reference envelopes
      const drawBranch = (ys: number[], color: string, label: string, offsetLabelY: number) => {
        ctx.save();
        ctx.beginPath();
        act.xs.forEach((x, i) => {
          const px = toX(x);
          const py = toY(ys[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.restore();
        drawPillLabel(ctx, label, toX(0.5), toY(ys[20]) + offsetLabelY, {
          color,
          border: `${color}55`,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: topBox
        });
      };

      drawBranch(act.rightBranchY, PALETTE.blue, "Right (+z)", -14);
      drawBranch(act.leftBranchY, PALETTE.green, "Left (-z)", 14);

      // Overlapping chunk predictions
      for (const ch of act.sampleChunks) {
        ctx.save();
        ctx.beginPath();
        for (let k = 0; k < ch.ys.length; k++) {
          const px = toX(act.xs[ch.startIdx + k]);
          const py = toY(ch.ys[k]);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = ch.zChunk >= 0 ? "rgba(42,120,214,0.32)" : "rgba(27,175,122,0.32)";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      }

      // Obstacle circle
      const obsPx = toX(act.obstacleX);
      const obsPy = toY(act.obstacleY);
      const obsRx = act.obstacleRadius * arenaW * 0.42;
      const obsRy = act.obstacleRadius * yScale;
      const obsR = Math.min(obsRx, obsRy);
      ctx.save();
      ctx.beginPath();
      ctx.arc(obsPx, obsPy, obsR, 0, Math.PI * 2);
      ctx.fillStyle = act.collided ? "rgba(227, 73, 72, 0.24)" : "rgba(15, 23, 42, 0.10)";
      ctx.fill();
      ctx.strokeStyle = act.collided ? PALETTE.red : PALETTE.slate;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.font = '700 9px ui-monospace, monospace';
      ctx.fillStyle = act.collided ? PALETTE.red : PALETTE.ink;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("OBSTACLE", obsPx, obsPy);
      ctx.restore();

      // Ensembled Trajectory
      ctx.save();
      ctx.beginPath();
      act.xs.forEach((x, i) => {
        const px = toX(x);
        const py = toY(act.ensembledY[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = act.collided ? PALETTE.red : PALETTE.purple;
      ctx.lineWidth = 3.2;
      ctx.stroke();
      ctx.restore();

      drawBadge(
        ctx,
        act.collided
          ? modeSwitch
            ? "Mode-Averaging Crash!"
            : "Posterior Collapse (z_eff → 0)!"
          : "Clean Single-Mode Path",
        topBox.x + topBox.w - 8,
        topBox.y + 14,
        act.collided ? PALETTE.red : PALETTE.green,
        { bounds: topBox }
      );

      // Bottom panel: Decay parameter bar + chunk buffer weights (strictly bounded inside safe.w - 24)
      if (showEnsemble) {
        drawRoundedBox(ctx, botBox.x, botBox.y, botBox.w, botBox.h, 10, {
          fill: "#ffffff",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        ctx.font = botBox.w < 380
          ? '700 9.5px Inter, ui-sans-serif, sans-serif'
          : '700 10.5px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          botBox.w < 380
            ? "ACT Weights w_j = exp(-m·j) / Σ"
            : "ACT Buffer Weights w_j = exp(-m·j) / Σ exp(-m·k) · 16 Overlapping Chunks",
          botBox.x + 10,
          botBox.y + 14,
          Math.max(80, botBox.w - 20)
        );

        const mBarW = Math.max(60, Math.min(safe.w - 48, botBox.w - 52));
        const mBarX = botBox.x + 32 + (botBox.w - 32 - mBarW) * 0.5;
        const trackY = botBox.y + botBox.h - 16;
        ctx.beginPath();
        ctx.moveTo(mBarX, trackY);
        ctx.lineTo(mBarX + mBarW, trackY);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.stroke();

        // Mini weight bars above track on fixed [0, 0.60] scale
        const maxW = 0.60;
        const slotW = mBarW / act.weights.length;
        const maxBarH = Math.max(10, botBox.h - 46);
        const barBaseY = trackY - 7;
        ctx.font = '500 8px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText("60%", mBarX - 4, barBaseY - maxBarH + 6);
        if (maxBarH >= 36) {
          ctx.fillText("30%", mBarX - 4, barBaseY - maxBarH * 0.5 + 3);
        }
        ctx.fillText("0%", mBarX - 4, barBaseY + 2);
        act.weights.forEach((w, j) => {
          const bh = w <= 0 ? 0 : clamp(w / maxW, 0, 1) * maxBarH;
          if (bh > 0) {
            drawRoundedBox(ctx, mBarX + j * slotW + 1.5, barBaseY - bh, Math.max(3, slotW - 3), bh, 2, {
              fill: j === 0 ? PALETTE.purple : PALETTE.blue
            });
          }
        });
      }
    } else if (mode === "diffusion") {
      const diff = simulateDiffusionPolicy({
        ddimSteps: sim.ddimSteps,
        backbone,
        cornerAmp: sim.cornerAmp,
        obsHorizon: 2,
        predHorizon: 32,
        execHorizon
      });

      const showDdim = hasLayer(state, "diffusion-ddim");
      const panels = computeResponsiveTwoPanels(g.innerRect, true, showDdim, {
        pad: 0,
        gap: 10,
        topFrac: 0.60,
        minSideBySideW: 99999
      });
      const topBox = panels.left;
      const botBox = panels.right;
      drawRoundedBox(ctx, topBox.x, topBox.y, topBox.w, topBox.h, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const compactTop = topBox.w < 420;
      const plotX = topBox.x + (topBox.w < 360 ? 18 : 30);
      const plotW = Math.max(60, topBox.w - (topBox.w < 360 ? 32 : 48));
      const plotY = topBox.y + (compactTop ? 34 : 18);
      const plotH = Math.max(40, topBox.h - (compactTop ? 44 : 30));
      const midY = plotY + plotH * 0.52;
      const yScale = plotH * 0.42;
      const toX = (s: number) => plotX + s * plotW;
      const toY = (y: number) => midY - y * yScale;

      // Receding execution horizon [0 .. Ta/Tp]
      const taFrac = clamp(execHorizon / diff.predHorizon, 0.05, 0.8);
      drawRoundedBox(ctx, plotX, plotY + 2, taFrac * plotW, plotH - 4, 6, {
        fill: "rgba(98, 80, 214, 0.08)",
        stroke: `${PALETTE.purple}55`,
        lineWidth: 1,
        dash: [4, 3]
      });

      // Zero axis
      ctx.beginPath();
      ctx.moveTo(plotX, midY);
      ctx.lineTo(plotX + plotW, midY);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.stroke();

      const plotCurve = (arr: readonly number[], color: string, lw: number, dash?: number[]) => {
        ctx.save();
        ctx.beginPath();
        diff.times.forEach((s, i) => {
          const px = toX(s);
          const py = toY(arr[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.stroke();
        ctx.restore();
      };

      // Initial Gaussian noise faint trace
      plotCurve(diff.initialNoise, "rgba(148, 163, 184, 0.45)", 1.2, [2, 2]);
      // Target sharp velocity reversal (green dashed)
      plotCurve(diff.targetY, PALETTE.green, 2.0, [6, 4]);
      // Compare both backbones cleanly
      plotCurve(diff.convTraj, PALETTE.orange, backbone === "conv1d" ? 3.0 : 1.7);
      plotCurve(diff.attnTraj, PALETTE.blue, backbone === "attention" ? 3.0 : 1.7);

      if (compactTop) {
        drawPillRow(
          ctx,
          [
            { text: `Exec T_a=${execHorizon}`, color: PALETTE.purple, border: `${PALETTE.purple}55`, bg: "#ffffff" },
            { text: "Target Peak", color: PALETTE.green, border: `${PALETTE.green}55`, bg: "#ffffff" },
            { text: "1D Conv", color: PALETTE.orange, border: `${PALETTE.orange}55`, bg: "#ffffff" },
            { text: "Temp Attn", color: PALETTE.blue, border: `${PALETTE.blue}55`, bg: "#ffffff" }
          ],
          topBox.x + 6,
          topBox.y + 12,
          Math.max(80, topBox.w - 12),
          { align: "left", font: '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace', rowH: 17 }
        );
      } else {
        drawPillLabel(ctx, `Exec T_a=${execHorizon}`, plotX + taFrac * plotW * 0.5, plotY + 12, {
          color: PALETTE.purple,
          bounds: topBox
        });
        drawBadge(ctx, "Target Sharp Reversal", plotX + plotW - 76, plotY + 12, PALETTE.green, { bounds: topBox });
        drawBadge(ctx, "1D Conv (Rounded)", plotX + plotW - 76, plotY + 34, PALETTE.orange, { bounds: topBox });
        drawBadge(ctx, "Temporal Attn (Crisp)", plotX + plotW - 76, plotY + 56, PALETTE.blue, { bounds: topBox });
      }

      // Bottom panel: DDIM Step Scrub & Noise Schedule (strictly scaled to fit safe.w - 24)
      if (showDdim) {
        drawRoundedBox(ctx, botBox.x, botBox.y, botBox.w, botBox.h, 10, {
          fill: "#ffffff",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        ctx.font = botBox.w < 380
          ? '700 9.5px Inter, ui-sans-serif, sans-serif'
          : '700 10.5px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          botBox.w < 380
            ? `DDIM RMSE: ${diff.initialRmse.toFixed(2)} → ${diff.finalRmse.toFixed(3)}`
            : `DDIM Reverse Denoising Convergence (RMSE: ${diff.initialRmse.toFixed(2)} → ${diff.finalRmse.toFixed(3)})`,
          botBox.x + 10,
          botBox.y + 14,
          Math.max(80, botBox.w - 20)
        );

        const dW = Math.max(60, Math.min(safe.w - 48, botBox.w - 52));
        const dX = botBox.x + 30 + (botBox.w - 30 - dW) * 0.5;
        const trackY = botBox.y + botBox.h - 16;
        ctx.beginPath();
        ctx.moveTo(dX, trackY);
        ctx.lineTo(dX + dW, trackY);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.stroke();

        // Plot RMSE bars across DDIM steps on fixed [0, 1.2] scale
        const maxR = 1.2;
        const bW = dW / diff.rmseHistory.length;
        const maxBarH = Math.max(10, botBox.h - 46);
        const rBaseY = trackY - 8;
        ctx.font = '500 8px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText("1.2", dX - 4, rBaseY - maxBarH + 6);
        if (maxBarH >= 36) {
          ctx.fillText("0.6", dX - 4, rBaseY - maxBarH * 0.5 + 3);
        }
        ctx.fillText("0", dX - 4, rBaseY + 2);
        diff.rmseHistory.forEach((r, idx) => {
          const bh = r <= 1e-6 ? 0 : clamp(r / maxR, 0, 1) * maxBarH;
          if (bh > 0) {
            drawRoundedBox(ctx, dX + idx * bW + 1.5, rBaseY - bh, Math.max(3, bW - 3), bh, 2, {
              fill: idx === diff.rmseHistory.length - 1 ? PALETTE.green : PALETTE.purple,
              stroke: "none"
            });
          }
        });
      }
    } else {
      // Mode C: 2026 VLA / WAM Pareto Scatter (Latency ms vs VRAM GB)
      const pareto = evaluateVlaParetoBudget(sim.latencyBudgetMs, sim.memoryBudgetGb);
      const padL = g.innerW < 380 ? 36 : 50;
      const padR = g.innerW < 380 ? 12 : 22;
      const plotX = g.innerX + padL;
      const plotW = Math.max(80, g.innerW - padL - padR);
      const plotY = g.innerY + 18;
      const plotH = Math.max(60, g.innerH - 46);
      const plotBounds = { x: plotX + 2, y: plotY + 2, w: Math.max(60, plotW - 4), h: Math.max(40, plotH - 4) };

      const toX = (lat: number) => plotX + clamp((lat - 10) / 315, 0.03, 0.97) * plotW;
      const toY = (gb: number) =>
        plotY + plotH - clamp(Math.log10(Math.max(1, gb)) / 2.15, 0.03, 0.97) * plotH;

      drawRoundedBox(ctx, plotX, plotY, plotW, plotH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      // Feasible SLA box (bottom-left quadrant)
      const slaX = toX(sim.latencyBudgetMs);
      const slaY = toY(sim.memoryBudgetGb);
      drawRoundedBox(ctx, plotX, slaY, Math.max(4, slaX - plotX), Math.max(4, plotY + plotH - slaY), 6, {
        fill: "rgba(27, 175, 122, 0.10)",
        stroke: PALETTE.green,
        lineWidth: 1.3,
        dash: [5, 4]
      });

      // Pareto frontier dashed line connecting Pareto-optimal models
      const paretoPts = VLA_LINEAGE_MODELS.filter((m) => m.isPareto).sort(
        (a, b) => a.latencyMs - b.latencyMs
      );
      ctx.save();
      ctx.beginPath();
      paretoPts.forEach((m, idx) => {
        const px = toX(m.latencyMs);
        const py = toY(m.vramGb);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();

      // Axis labels
      ctx.font = '600 9.5px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText(
        plotW < 280 ? "Latency (ms, lower = faster)" : "Inference Latency (ms, lower is faster →)",
        plotX + plotW * 0.5,
        plotY + plotH + 18,
        plotW
      );
      ctx.save();
      ctx.translate(plotX - (g.innerW < 380 ? 24 : 34), plotY + plotH * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("VRAM (GB, log)", 0, 0);
      ctx.restore();

      // Plot models with staggered label offsets to prevent overlap
      const labelOffsets: Record<string, [number, number]> = {
        rt2: [-20, 15],
        openvla: [0, -15],
        pi0_fast: [12, -14],
        openvla_oft: [28, -14],
        smolvla: [24, -14],
        pi05: [30, 14],
        dreamzero: [0, -15]
      };

      sim.modelHitBoxes = [];
      for (const m of VLA_LINEAGE_MODELS) {
        const mx = toX(m.latencyMs);
        const my = toY(m.vramGb);
        const isSel = m.id === sim.selectedModelId;
        const isFit = pareto.feasibleIds.includes(m.id);
        const rad = clamp(5 + Math.sqrt(m.paramsB) * 1.25, 6, 14);
        sim.modelHitBoxes.push({ id: m.id, x: mx, y: my, r: rad });

        ctx.save();
        if (isSel) {
          ctx.beginPath();
          ctx.arc(mx, my, rad + 5, 0, Math.PI * 2);
          ctx.fillStyle = `${m.color}28`;
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(mx, my, rad, 0, Math.PI * 2);
        ctx.fillStyle = isFit ? m.color : `${m.color}88`;
        ctx.fill();
        ctx.strokeStyle = isSel ? PALETTE.ink : PALETTE.white;
        ctx.lineWidth = isSel ? 2.4 : 1.6;
        ctx.stroke();
        ctx.restore();

        const [ox, oy] = labelOffsets[m.id] ?? [0, -14];
        drawPillLabel(ctx, `${m.name}`, mx + ox, my + oy, {
          color: isSel ? PALETTE.ink : m.color,
          border: isSel ? m.color : PALETTE.line,
          font: plotW < 300 ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace' : '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          padX: plotW < 300 ? 4 : 6,
          bounds: plotBounds
        });
      }

      // SLA Crosshair lines
      drawArrow(ctx, slaX, plotY + 24, slaX, plotY + plotH, {
        color: PALETTE.green,
        lineWidth: 1.2,
        dash: [3, 3],
        headLen: 0
      });

      // Selected model callout card in top-right corner of Pareto plot
      const selModel =
        VLA_LINEAGE_MODELS.find((m) => m.id === sim.selectedModelId) ?? VLA_LINEAGE_MODELS[4];
      const cardW = Math.min(220, Math.max(132, plotW * 0.54));
      const cardX = Math.max(plotX + 6, plotX + plotW - cardW - 8);
      const cardY = plotY + 32;
      drawRoundedBox(ctx, cardX, cardY, cardW, 42, 8, {
        fill: "rgba(255, 255, 255, 0.94)",
        stroke: selModel.color,
        lineWidth: 1.3
      });
      ctx.save();
      ctx.beginPath();
      ctx.rect(cardX + 2, cardY + 2, cardW - 4, 38);
      ctx.clip();
      ctx.font = '700 9.5px Inter, ui-sans-serif, sans-serif';
      ctx.fillStyle = selModel.color;
      ctx.textAlign = "left";
      ctx.fillText(
        `${selModel.name} (${selModel.year})`,
        cardX + 8,
        cardY + 14,
        cardW - 16
      );
      ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `${selModel.controlHz.toFixed(1)} Hz · ${selModel.vramGb.toFixed(1)} GB · ${selModel.paramsB}B`,
        cardX + 8,
        cardY + 30,
        cardW - 16
      );
      ctx.restore();
    }

    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent:
          h.id === "latentZ" || h.id === "cornerAmp"
            ? PALETTE.purple
            : h.id === "memoryBudget"
            ? PALETTE.green
            : PALETTE.blue,
        bounds: innerBounds
      });
    }
  }
};
