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
  const pad = 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(240, safe.w - pad * 2);
  const h = Math.max(220, safe.h - pad * 2);
  const innerX = x + 12;
  const innerY = y + 36;
  const innerW = Math.max(200, w - 24);
  const innerH = Math.max(170, h - 48);
  return { x, y, w, h, innerX, innerY, innerW, innerH };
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
    const barW = (svgW - 36) / Math.max(1, nW);
    const maxW = Math.max(0.01, ...act.weights);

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
        ...act.weights.map((w, j) => {
          const bh = (w / maxW) * 62;
          const bx = 18 + j * barW;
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
          { x: 18, y: 96, fontSize: 9.5, fontFamily: "monospace", fill: PALETTE.sub },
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
    const maxRmse = Math.max(0.5, diff.initialRmse * 1.05);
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
        h("line", { x1: padL, y1: padT + pH, x2: padL + pW, y2: padT + pH, stroke: PALETTE.line }),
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
      id: "intro-1-hook",
      kicker: "Policy Architectures",
      title: "Why Averaging Two Safe Paths Causes Robot Crashes",
      body: "Suppose a robot must dodge a center pillar: sweeping cleanly Left and sweeping cleanly Right both succeed, yet averaging the two safe paths drives straight into the pillar! On screen right now is that top-down 2D obstacle arena showing valid Left/Right arcs alongside the colliding mean. Action Chunking (`ACT`), Diffusion Policy, and modern flow VLAs exist to commit cleanly to one safe branch.",
      callout: "Multimodal robot policies must commit cleanly to one coherent branch rather than averaging safe paths.",
      presetPatch: { mode: "act", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-act",
      kicker: "ACT & Ensembling",
      title: "CVAE Latent Collapse and Temporal Mode-Flip Blending",
      body: "Action Chunking with Transformers (`ACT`) encodes Left-vs-Right choices inside a **CVAE** (Conditional Variational Autoencoder) using style dial **`z`**, tethered to a bell curve by **KL weight `β`**. Raise `β` too high and **`posterior collapse`** crushes `z → 0`, emitting the colliding average! Worse, exponential ensembling blends overlapping chunks (`exp(−mj)`), crashing again whenever consecutive chunks flip modes.",
      callout: "Watch the purple blended path crash whenever KL weight collapses z or consecutive chunks switch modes.",
      presetPatch: { mode: "act", klBeta: 0.25, modeSwitch: true, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena", "act-ensemble"],
      focusHandles: [],
      hudIndices: [1, 3],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-2-diffusion",
      kicker: "Diffusion Policy",
      title: "DDIM Trajectory Denoising and Sharp Velocity Reversals",
      body: "Diffusion Policy avoids averaging by sculpting one coherent path from noise over **`DDIM`** (fast deterministic denoising) steps, then running a short slice before replanning (**receding horizon**). Backbone matters: local **`1D` conv** windows blur sudden turns and clip the green dashed reversal peak, whereas **Temporal Self-Attention** links distant steps directly to keep sharp turns exact.",
      callout: "Purple bars below show denoising error dropping step by step as attention locks onto the exact reversal peak.",
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.45 }
    },
    {
      id: "intro-3-lineage",
      kicker: "2026 Landscape",
      title: "Navigating the VLA Speed-vs-Memory Pareto Frontier",
      body: "Each circle plots a landmark policy by latency (horizontal) and GPU VRAM (vertical). Moving from sequential token decoders to parallel `L1` heads (`OpenVLA-OFT`), lightweight flow experts (`SmolVLA`, `π₀.₅`), and World-Action Models (`DreamZero`) lifts speed > 10×. The dashed purple **Pareto frontier** marks the fastest `Hz` at each memory cap; drag green **SLA crosshairs** to test hard latency and VRAM budgets.",
      callout: "The dashed purple curve marks the 2026 Pareto frontier: fastest control Hz at each edge VRAM ceiling.",
      presetPatch: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["lineage-pareto"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.52 }
    }
  ],
  steps: [
    {
      id: "act-cvae-collapse",
      title: "ACT CVAE: Bimodal Paths & KL Collapse",
      body: "We start with Action Chunking with Transformers (`ACT`) dodging a circular obstacle. Its conditional VAE compresses left-or-right choices into latent `z`, while KL weight `β` pulls `z` toward standard normal `N(0, I)`. Raise `β >= 1.20` to trigger posterior collapse (`z_eff -> 0`) and watch the purple path average straight into the center obstacle.",
      tryPrompt:
        "Raise **CVAE KL Weight** $\\beta$ to $\\ge 1.20$ until posterior collapse steers the path straight into the obstacle.",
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
        prompt: "Raise CVAE KL Weight β ≥ 1.20 to trigger posterior collapse and obstacle collision",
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
          return `β = ${beta.toFixed(2)} / 1.20 · z_eff = ${act.zEffective.toFixed(2)} · ${act.collided ? "COLLISION ✓" : `Clear ${clear.toFixed(3)} m`}`;
        },
        insight:
          "Over-weighting KL regularization forces the posterior toward N(0, I), collapsing z_eff → 0 onto the colliding bimodal mean."
      },
      whyExplanation:
        "Cranking up the KL penalty squeezed the latent style variable toward zero, forcing the action decoder to ignore left-versus-right branch cues and emit the colliding average path. That failure mode explains why robotics teams carefully tune or replace VAEs with generative diffusion and flow heads on multimodal tasks.",
      takeaway:
        "Excessive KL penalty β causes CVAE posterior collapse, averaging bimodal left/right trajectories straight into obstacles.",
      formalization: {
        label: "ACT CVAE Objective & Posterior Collapse",
        formula:
          "\\mathcal{L}_{\\text{ACT}} = \\|\\hat{a}_{t:t+K} - a_{t:t+K}\\|_1 + \\beta\\, D_{\\text{KL}}\\!\\left(q_\\phi(z\\mid o_t, a_{t:t+K}) \\,\\|\\, \\mathcal{N}(0, I)\\right)",
        note: "As $\\beta$ grows, $q_\\phi(z\\mid o_t, a)$ collapses toward $\\mathcal{N}(0,I)$, driving $z_{\\text{eff}} \\to 0$ and merging left/right branches [@act2023].",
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
          body: "Suppose you tune β low enough that ACT never collapses z. To smooth motor jitter, ACT still predicts overlapping action chunks every frame and averages them with exponential weights exp(-m * j). That works wonderfully inside a single path, yet if frame k picks Left (-z) and frame k+1 flips Right (+z), linear averaging cancels them straight into the center obstacle!",
          callout: "Toggle Chunk Mode Flip ON next to watch two valid avoidance chunks average into a crash.",
          presetPatch: { mode: "act", klBeta: 0.2, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
          visibleLayers: ["act-arena", "act-ensemble"],
          focusHandles: [],
          hudIndices: [1, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
        }
      ],
      body: "Even when latent `z` avoids collapsing, `ACT` still blends overlapping action chunks over time to smooth motor jitter. Exponential temporal ensembling computes a decaying weighted average (`exp(-m j)`) across recent chunk buffers. Toggle **Chunk Mode Flip** ON to alternate left and right chunks and watch their linear average crash through the obstacle.",
      tryPrompt:
        "Toggle **Chunk Mode Flip** ON to alternate $\\pm z$ across chunks, drag **Decay** $m$, and answer the Concept Check.",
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
        prompt: "Enable Chunk Mode Flip to see exponential temporal ensembling average ±z modes into a collision",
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
          return `Mode Flip: ${params.modeSwitch ? "±z ON" : "Fixed z"} · m=${sim.ensembleM.toFixed(3)} · ${act.collided ? "COLLISION ✓" : "CLEAR"}`;
        },
        insight:
          "Because ACT averages overlapping chunk predictions linearly, consecutive chunks from opposite modes cancel each other into the obstacle."
      },
      whyExplanation:
        "Alternating between left and right chunks caused the exponential buffer to average opposing steering commands right through the obstacle center. This proves why receding-horizon execution or prefix-conditioned flow stitching is safer than naive linear blending across uncertain decisions.",
      microCheck: {
        question:
          "Why does ACT exponential temporal ensembling collide when consecutive chunks alternate between Left (-z) and Right (+z) avoidance modes?",
        options: [
          "The weighted sum Σ exp(-m·j) a_t^(j) linearly averages opposing Left and Right predictions straight through the obstacle center",
          "Exponential weights exp(-m·j) become negative when m is small",
          "Temporal ensembling disables all visual observations during obstacle crossing",
          "Chunk switching increases the physical radius of the obstacle twofold"
        ],
        correctIndex: 0,
        hint: "Look at the blue and green overlapping chunk traces above the obstacle: what sits halfway between +z and -z?",
        explanation:
          "Linearly averaging predictions from two valid avoidance modes produces an invalid mean trajectory passing right through the obstacle."
      },
      takeaway:
        "Linearly blending overlapping action chunks fails on multimodal tasks whenever successive chunks switch behavioral modes.",
      formalization: {
        label: "ACT Exponential Temporal Ensembling",
        formula:
          "\\tilde{a}_t = \\frac{\\sum_{j=0}^{k-1} \\exp(-m j)\\, a_t^{(j)}}{\\sum_{j=0}^{k-1} \\exp(-m j)}",
        note: "Temporal ensembling [@act2023] smooths unimodal jitter at low $m$, but cross-mode flips average $+z$ and $-z$ chunks into collision.",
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
          body: "To eliminate both CVAE collapse and cross-mode averaging, Diffusion Policy predicts a full horizon T_p of actions by denoising pure Gaussian noise through deterministic DDIM steps, then executes only T_a steps before replanning (receding horizon). Even here, backbone choice matters: local 1D temporal convolutions blur sharp velocity reversals, whereas global Temporal Self-Attention captures crisp direction switches accurately.",
          callout: "Switch 1D Temporal Conv -> Temporal Attention next to hit the full dashed green reversal peak.",
          presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "conv1d", ddimSteps: 10, execHorizon: 8 },
          visibleLayers: ["diffusion-traj", "diffusion-ddim"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "To avoid averaging modes, **Diffusion Policy** sculpts one coherent chunk from noise via deterministic `DDIM` steps. Yet local `1D` convolutions blur sharp turns, whereas global **Temporal Self-Attention** preserves crisp reversals. Switch **Denoiser Backbone** to **Temporal Attention** so the blue curve hits the green dashed peak.",
      tryPrompt:
        "Switch **Denoiser Backbone** from **1D Temporal Conv** to **Temporal Attention** and tune **DDIM Steps** to restore the sharp reversal peak.",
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
        prompt: "Switch Denoiser Backbone to Temporal Attention to preserve the sharp velocity reversal",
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
          return `Backbone: ${backbone === "attention" ? "Temporal Attn ✓" : "1D Conv"} · Conv ${convPct.toFixed(0)}% vs Attn ${attnPct.toFixed(0)}%`;
        },
        insight:
          "Temporal Self-Attention avoids smoothing across slope discontinuities, preserving sharp velocity reversals without cross-mode averaging."
      },
      whyExplanation:
        "Switching to temporal self-attention restored the crisp velocity reversal peak that local 1D convolutions smoothed down. Diffusion and flow transformers rely on global cross-step attention so fast contact-rich maneuvers like tapping, pushing, or reversing keep their exact timing.",
      takeaway:
        "Conditional DDIM rollouts commit to a single mode, while Temporal Self-Attention preserves sharp velocity reversals that 1D convolutions blur.",
      formalization: {
        label: "DDIM Reverse Step & Receding Horizon",
        formula:
          "x_{t_{\\text{prev}}} = \\sqrt{\\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{\\epsilon}_\\theta(x_t, o_t, t)",
        note: "Predicting $T_p$ steps from $T_o$ observations and executing $T_a$ steps avoids cross-mode averaging [@chi2023diffusion; @ho2020].",
        citations: ["chi2023diffusion", "ho2020"]
      }
    },
    {
      id: "vla-wam-2026-lineage",
      title: "2026 VLA / WAM Architecture Pareto Frontier",
      body: "Iterative denoising solves multimodality, leaving one final hurdle: fitting large robot policies inside strict speed and memory budgets (`Control Hz = 1000 / (T_VLM + N_denoise * T_expert)`). The Pareto frontier marks models offering the fastest control rate at each VRAM footprint. Click a model circle on the scatter and drag the green `SLA` crosshairs to check which 2026 designs fit your budget.",
      tryPrompt:
        "Click any model node on the Pareto scatter (e.g. **π₀.₅**, **OpenVLA-OFT**, or **DreamZero**) and drag the **SLA** crosshairs.",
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
        prompt: "Click any VLA / WAM model node on the Pareto scatter to inspect its architecture and SLA fit",
        check: (sim, params) => String(params.mode ?? "lineage") === "lineage" && sim.hasClickedModel,
        progressText: (sim, params) => {
          const sel =
            VLA_LINEAGE_MODELS.find((m) => m.id === sim.selectedModelId) ?? VLA_LINEAGE_MODELS[4];
          const pareto = evaluateVlaParetoBudget(sim.latencyBudgetMs, sim.memoryBudgetGb);
          return String(params.mode ?? "lineage") !== "lineage"
            ? "Switch Lab Mode back to 2026 Lineage and click a model node"
            : `Selected: ${sel.name} (${sel.controlHz.toFixed(0)} Hz, ${sel.vramGb.toFixed(1)} GB) · ${pareto.feasibleIds.length}/${VLA_LINEAGE_MODELS.length} fit`;
        },
        insight:
          "Replacing sequential token decoding with continuous L1 or flow-matching experts shifts the Pareto frontier by >10× in control Hz."
      },
      whyExplanation:
        "Exploring the scatter map showed how moving from sequential token-by-token decoding to parallel continuous heads and lightweight flow experts cuts latency by more than tenfold. Comparing these points against real VRAM and latency budgets lets robotics engineers match model size to onboard edge hardware.",
      takeaway:
        "Parallel continuous L1, flow matching, and accelerated Video+Action WAMs define the 2026 latency-memory Pareto frontier.",
      formalization: {
        label: "VLA Control Frequency & Joint WAM Loss",
        formula:
          "\\text{Control Hz} = \\frac{1000}{T_{\\text{VLM}} + N_{\\text{denoise}}\\, T_{\\text{expert}}}, \\qquad \\mathcal{L}_{\\text{WAM}} = \\mathcal{L}_{\\text{video}} + \\lambda\\,\\mathcal{L}_{\\text{action}}",
        note: "Continuous L1 [@openvlaoft2025] and flow matching [@lipman2023; @smolvla2025; @pi05_2025; @recap2025] unlock 45–71 Hz control, while DreamZero [@dreamzero2026] scales joint video-action prediction.",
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
      title: "Why High KL Penalty Breaks ACT on Bimodal Tasks",
      question:
        "What happens in ACT's CVAE objective when KL regularization weight β is cranked up past 1.20 on a left-or-right obstacle avoidance task?",
      options: [
        "The decoder splits cleanly into 10 distinct avoidance branches.",
        "Posterior collapse drives z_eff toward zero, so the decoder ignores branch cues and emits the colliding average path straight into the obstacle.",
        "Latency drops to zero milliseconds automatically.",
        "The obstacle radius shrinks to zero."
      ],
      correctIndex: 1,
      hint: "Remember what happens when q_φ(z | o_t, a) is forced to match N(0, I) identically.",
      explanation:
        "Excessive KL penalty discards demonstration-specific style codes z, collapsing bimodal steering distributions onto their invalid straight-ahead mean.",
      presetPatch: { mode: "act", klBeta: 1.4, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab56-q2",
      kicker: "Concept Check",
      title: "Comparing 1D Conv vs Temporal Self-Attention",
      question:
        "In Diffusion Policy, why does Temporal Self-Attention track sharp velocity reversal peaks better than a local 1D temporal convolution?",
      options: [
        "1D convolutions ignore visual observations completely.",
        "Attention requires zero DDIM steps during inference.",
        "Local convolutional kernels average neighboring timesteps and blur sharp kinks, whereas global attention links distant phases without local smoothing.",
        "1D convolutions cannot run on GPU hardware."
      ],
      correctIndex: 2,
      hint: "Compare the orange conv trace against the blue attention trace right at the green dashed peak.",
      explanation:
        "Convolutional smoothing attenuates high-frequency slope discontinuities, whereas self-attention preserves sharp velocity reversals cleanly.",
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      camera: { scale: 1.04, nx: 0.5, ny: 0.48 }
    },
    {
      id: "lab56-q3",
      kicker: "Concept Check",
      title: "Receding-Horizon Execution vs Mode-Flip Averaging",
      question:
        "Why does Diffusion Policy commit to executing T_a steps of one sampled chunk before replanning instead of averaging overlapping ±z chunks linearly?",
      options: [
        "Because linear averaging requires 256 discrete tokens.",
        "Because receding-horizon execution increases obstacle radius.",
        "Because DDIM steps only work backwards in time.",
        "Committing to one sampled mode avoids blending opposite left and right branches together into a central collision."
      ],
      correctIndex: 3,
      hint: "Recall what happened when ACT linearly blended a Left chunk and a Right chunk in Step 2.",
      explanation:
        "Executing a short prefix from a single coherent denoised mode keeps the robot committed to clearing one side of the obstacle before replanning.",
      presetPatch: { mode: "act", klBeta: 0.2, modeSwitch: true, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["act-arena", "act-ensemble"],
      camera: { scale: 1.04, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab56-q4",
      kicker: "Concept Check",
      title: "Unlocking >10× Faster VLA Control Frequency",
      question:
        "What architectural shift moved 2025-2026 VLAs (such as OpenVLA-OFT, SmolVLA, and π₀.₅) >10× higher on the Control Hz Pareto frontier than early autoregressive token VLAs?",
      options: [
        "Replacing slow sequential token-by-token action decoding with parallel continuous L1 regression or cached flow-matching action experts.",
        "Using larger 256-bin text vocabularies decoded one character at a time.",
        "Removing all camera inputs from the robot.",
        "Running 1,000 DDPM denoising steps per control tick."
      ],
      correctIndex: 0,
      hint: "Check T_VLM + N_denoise * T_expert in the Control Hz formula.",
      explanation:
        "Parallel chunk heads and reusable VLM KV-caches slash per-chunk latency dramatically, turning ~4 Hz token policies into 45-71 Hz controllers.",
      presetPatch: { mode: "lineage", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["lineage-pareto"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab56-q5",
      kicker: "Concept Check",
      title: "Role of DDIM Steps in Deterministic Denoising",
      question:
        "In the DDIM reverse step x_{t_prev} = sqrt(α_prev) x̂_0 + sqrt(1 - α_prev) ε̂_θ, what advantage does increasing DDIM steps from 2 toward 10 give?",
      options: [
        "It increases cross-mode averaging between left and right branches.",
        "It refines denoising accuracy monotonically along one committed trajectory at the cost of higher per-chunk latency (N_denoise * T_expert).",
        "It converts attention back into 1D temporal convolution.",
        "It forces KL weight β above 1.2."
      ],
      correctIndex: 1,
      hint: "Look at both the purple error bars in Diffusion mode and N_denoise inside the Control Hz formula.",
      explanation:
        "More DDIM steps lower ODE discretization error for crisper paths, trading off linearly against real-time inference speed.",
      presetPatch: { mode: "diffusion", klBeta: 0.25, modeSwitch: false, backbone: "attention", ddimSteps: 10, execHorizon: 8 },
      visibleLayers: ["diffusion-traj", "diffusion-ddim"],
      camera: { scale: 1.04, nx: 0.5, ny: 0.48 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-act-cvae",
      title: "ACT CVAE Objective & Exponential Ensembling",
      category: "architecture",
      markdown:
        "In **ACT** [@act2023], the encoder compresses demonstration chunks into a diagonal Gaussian $q_\\phi(z \\mid o_t, a_{t:t+K})$. Increasing $\\beta$ forces $q_\\phi \\to \\mathcal{N}(0, I)$, causing **posterior collapse** where the decoder ignores $z$. Even with a sharp decoder, temporal ensembling across $k$ overlapping chunks averages modes when consecutive chunks disagree.",
      formula:
        "\\tilde{a}_t = \\frac{\\sum_{j=0}^{k-1} \\exp(-m j)\\, a_t^{(j)}}{\\sum_{j=0}^{k-1} \\exp(-m j)}, \\qquad \\mathcal{L}_{\\text{ACT}} = \\|\\hat{a}_{t:t+K} - a_{t:t+K}\\|_1 + \\beta\\, D_{\\text{KL}}\\!\\left(q_\\phi(z\\mid o_t, a_{t:t+K}) \\,\\|\\, \\mathcal{N}(0, I)\\right)",
      citations: ["act2023"]
    },
    {
      id: "dd-ddim-receding",
      title: "DDIM Reverse Trajectory & Receding Horizon (To, Tp, Ta)",
      category: "theory",
      markdown:
        "**Diffusion Policy** [@chi2023diffusion] predicts a $T_p$-step chunk conditioned on $T_o$ observations and executes $T_a$ steps before replanning. Deterministic DDIM sampling [@ho2020] integrates the probability-flow reverse step from $x_T \\sim \\mathcal{N}(0, I)$ using $\\bar{\\alpha}_t$ without stochastic jitter.",
      formula:
        "\\hat{\\epsilon}_\\theta = \\frac{x_t - \\sqrt{\\bar{\\alpha}_t}\\,\\hat{x}_0}{\\sqrt{1 - \\bar{\\alpha}_t}}, \\qquad x_{t_{\\text{prev}}} = \\sqrt{\\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{t_{\\text{prev}}}}\\,\\hat{\\epsilon}_\\theta",
      citations: ["chi2023diffusion", "ho2020", "lipman2023"]
    },
    {
      id: "dd-vla-wam-2026",
      title: "From Autoregressive VLAs to Continuous Flow & WAMs",
      category: "systems",
      markdown:
        "**OpenVLA-OFT** [@openvlaoft2025] achieves $26\\times$–$30\\times$ speedup over autoregressive 256-bin decoding via parallel continuous L1 regression. **SmolVLA** [@smolvla2025] and **π₀.₅** [@pi05_2025] pair lightweight flow experts with **RECAP** [@recap2025] advantage conditioning, while **DreamZero** [@dreamzero2026] scales to a 14B joint Video+Action WAM.",
      formula:
        "\\text{Control Hz} = \\frac{1000}{T_{\\text{VLM}} + N_{\\text{denoise}}\\, T_{\\text{expert}}}, \\qquad \\mathcal{L}_{\\text{WAM}} = \\mathcal{L}_{\\text{video}}(\\hat{z}_{t:t+H}) + \\lambda\\,\\mathcal{L}_{\\text{action}}(\\hat{a}_{t:t+H})",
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
      const topH = showEnsemble ? g.innerH * 0.64 : g.innerH;
      const arenaX = g.innerX + 24;
      const arenaW = g.innerW - 48;
      const arenaY = g.innerY + 14;
      const arenaH = topH - 22;
      const midY = arenaY + arenaH * 0.5;
      const yScale = arenaH * 1.1;
      sim.actYScale = yScale;

      const zx = arenaX + 0.18 * arenaW;
      const zy = midY - (sim.latentZ / 2) * 0.34 * yScale;

      const candidates: DragHandle[] = [
        {
          id: "latentZ",
          x: clamp(zx, arenaX + 16, arenaX + arenaW - 16),
          y: clamp(zy, arenaY + 16, arenaY + arenaH - 16),
          radius: 8,
          label: `z = ${sim.latentZ.toFixed(2)}`
        }
      ];

      if (showEnsemble) {
        const botY = g.innerY + topH + 14;
        const botH = g.innerH - topH - 14;
        const mBarX = g.innerX + 28;
        const mBarW = g.innerW - 56;
        const mx = mBarX + clamp((sim.ensembleM - 0.005) / 0.795, 0, 1) * mBarW;
        const my = botY + botH - 20;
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
      const topH = showDdim ? g.innerH * 0.60 : g.innerH;
      const plotX = g.innerX + 34;
      const plotW = g.innerW - 54;
      const plotY = g.innerY + 18;
      const plotH = topH - 30;
      const midY = plotY + plotH * 0.52;
      const yScale = plotH * 0.42;

      const peakX = plotX + 0.45 * plotW;
      const peakY = midY - sim.cornerAmp * yScale;

      const candidates: DragHandle[] = [
        {
          id: "cornerAmp",
          x: peakX,
          y: clamp(peakY, plotY + 14, plotY + plotH - 14),
          radius: 8,
          label: `Peak ${sim.cornerAmp.toFixed(2)}`
        }
      ];

      if (showDdim) {
        const botY = g.innerY + topH + 14;
        const botH = g.innerH - topH - 14;
        const dX = g.innerX + 34;
        const dW = g.innerW - 54;
        const stepX = dX + ((sim.ddimSteps - 2) / 18) * dW;
        const stepY = botY + botH - 22;
        candidates.push({
          id: "ddimSteps",
          x: clamp(stepX, dX + 8, dX + dW - 8),
          y: stepY,
          radius: 8,
          label: `${sim.ddimSteps} DDIM steps`
        });
      }

      return candidates.filter((h) => isHandleFocused(state, h.id));
    }

    // Mode C: Pareto SLA Crosshair Handles
    const plotX = g.innerX + 52;
    const plotW = g.innerW - 76;
    const plotY = g.innerY + 22;
    const plotH = g.innerH - 54;

    const lx = plotX + clamp((sim.latencyBudgetMs - 10) / 315, 0.04, 0.96) * plotW;
    const my = plotY + plotH - clamp((Math.log10(sim.memoryBudgetGb) - 0) / 2.15, 0.04, 0.96) * plotH;

    return [
      {
        id: "latencyBudget",
        x: lx,
        y: plotY + 18,
        radius: 8,
        label: `SLA ≤ ${sim.latencyBudgetMs.toFixed(0)}ms`
      },
      {
        id: "memoryBudget",
        x: plotX + plotW - 22,
        y: my,
        radius: 8,
        label: `VRAM ≤ ${sim.memoryBudgetGb.toFixed(1)}GB`
      }
    ].filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: Lab56Sim) {
    const g = computeInnerGeom(ctx.safe);

    if (handleId === "latentZ") {
      const yScale = sim.actYScale > 20 ? sim.actYScale : (g.innerH * 0.64 - 22) * 1.1;
      sim.latentZ = clamp(sim.latentZ - (ctx.dy / (0.34 * yScale)) * 2, -2, 2);
    } else if (handleId === "ensembleM") {
      const mBarW = g.innerW - 56;
      sim.ensembleM = clamp(sim.ensembleM + (ctx.dx / mBarW) * 0.795, 0.005, 0.8);
    } else if (handleId === "cornerAmp") {
      const topH = g.innerH * 0.60;
      const plotH = topH - 30;
      const yScale = plotH * 0.42;
      sim.cornerAmp = clamp(sim.cornerAmp - ctx.dy / yScale, 0.35, 1.0);
    } else if (handleId === "ddimSteps") {
      const dW = g.innerW - 54;
      const plotX = g.innerX + 34;
      const t = clamp((ctx.x - plotX) / dW, 0, 1);
      sim.ddimSteps = Math.round(2 + t * 18);
    } else if (handleId === "latencyBudget") {
      const plotX = g.innerX + 52;
      const plotW = g.innerW - 76;
      const t = clamp((ctx.x - plotX) / plotW, 0.03, 0.98);
      sim.latencyBudgetMs = Math.round(10 + t * 315);
    } else if (handleId === "memoryBudget") {
      const plotY = g.innerY + 22;
      const plotH = g.innerH - 54;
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
        ? "Mode A · ACT CVAE Bimodal Decoder & Temporal Ensembling"
        : mode === "diffusion"
        ? "Mode B · Diffusion Policy Receding Horizon & DDIM Denoising"
        : "Mode C · 2026 VLA / WAM Architecture Lineage & Pareto Frontier";
    const sub =
      mode === "act"
        ? `β=${klBeta.toFixed(2)} · m=${sim.ensembleM.toFixed(3)} · ${modeSwitch ? "Flip ±z" : "Fixed z"}`
        : mode === "diffusion"
        ? `(To=2, Tp=32, Ta=${execHorizon}) · ${sim.ddimSteps} DDIM steps`
        : `SLA ≤ ${sim.latencyBudgetMs.toFixed(0)} ms · VRAM ≤ ${sim.memoryBudgetGb.toFixed(1)} GB`;

    drawPanelFrame(ctx, g.x, g.y, g.w, g.h, title, sub, PALETTE.purple);

    if (mode === "act") {
      const act = simulateActEnsemble({
        latentZ: sim.latentZ,
        klBeta,
        ensembleM: sim.ensembleM,
        modeSwitch
      });
      const showEnsemble = hasLayer(state, "act-ensemble");
      const topH = showEnsemble ? g.innerH * 0.64 : g.innerH;
      drawRoundedBox(ctx, g.innerX, g.innerY, g.innerW, topH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const arenaX = g.innerX + 24;
      const arenaW = g.innerW - 48;
      const arenaY = g.innerY + 14;
      const arenaH = topH - 22;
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
          border: `${color}55`
        });
      };

      drawBranch(act.rightBranchY, PALETTE.blue, "Right Mode (+z)", -16);
      drawBranch(act.leftBranchY, PALETTE.green, "Left Mode (-z)", 16);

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
      ctx.font = '700 9.5px ui-monospace, monospace';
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
            ? "Mode-Averaging Crash into Obstacle!"
            : "Posterior Collapse Crash (z_eff → 0)!"
          : "Clean Single-Mode Obstacle Avoidance",
        g.innerX + g.innerW - 140,
        g.innerY + 16,
        act.collided ? PALETTE.red : PALETTE.green
      );

      // Bottom panel: Decay parameter bar + chunk buffer weights
      if (showEnsemble) {
        const botY = g.innerY + topH + 14;
        const botH = g.innerH - topH - 14;
        drawRoundedBox(ctx, g.innerX, botY, g.innerW, botH, 10, {
          fill: "#ffffff",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        ctx.font = '700 10.5px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          `ACT Buffer Weights w_j = exp(-m·j) / Σ exp(-m·k) · 16 Overlapping Chunks`,
          g.innerX + 12,
          botY + 16
        );

        const mBarX = g.innerX + 28;
        const mBarW = g.innerW - 56;
        const trackY = botY + botH - 20;
        ctx.beginPath();
        ctx.moveTo(mBarX, trackY);
        ctx.lineTo(mBarX + mBarW, trackY);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.stroke();

        // Mini weight bars above track
        const maxW = Math.max(0.01, ...act.weights);
        const slotW = mBarW / act.weights.length;
        act.weights.forEach((w, j) => {
          const bh = (w / maxW) * Math.max(12, botH - 54);
          drawRoundedBox(ctx, mBarX + j * slotW + 2, trackY - 8 - bh, Math.max(4, slotW - 4), bh, 2, {
            fill: j === 0 ? PALETTE.purple : PALETTE.blue
          });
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

      const topH = g.innerH * 0.60;
      drawRoundedBox(ctx, g.innerX, g.innerY, g.innerW, topH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const plotX = g.innerX + 34;
      const plotW = g.innerW - 54;
      const plotY = g.innerY + 18;
      const plotH = topH - 30;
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
      drawPillLabel(ctx, `Exec T_a=${execHorizon}`, plotX + taFrac * plotW * 0.5, plotY + 12, {
        color: PALETTE.purple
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

      drawBadge(ctx, "Target Sharp Reversal", plotX + plotW - 76, plotY + 12, PALETTE.green);
      drawBadge(ctx, "1D Conv (Rounded)", plotX + plotW - 76, plotY + 34, PALETTE.orange);
      drawBadge(ctx, "Temporal Attn (Crisp)", plotX + plotW - 76, plotY + 56, PALETTE.blue);

      // Bottom panel: DDIM Step Scrub & Noise Schedule
      const botY = g.innerY + topH + 14;
      const botH = g.innerH - topH - 14;
      drawRoundedBox(ctx, g.innerX, botY, g.innerW, botH, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      ctx.font = '700 10.5px Inter, ui-sans-serif, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(
        `DDIM Reverse Denoising Convergence (RMSE: ${diff.initialRmse.toFixed(2)} → ${diff.finalRmse.toFixed(3)})`,
        g.innerX + 12,
        botY + 16
      );

      const dX = g.innerX + 34;
      const dW = g.innerW - 54;
      const trackY = botY + botH - 22;
      ctx.beginPath();
      ctx.moveTo(dX, trackY);
      ctx.lineTo(dX + dW, trackY);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.stroke();

      // Plot RMSE bars across DDIM steps
      const maxR = Math.max(0.4, diff.initialRmse);
      const bW = dW / diff.rmseHistory.length;
      diff.rmseHistory.forEach((r, idx) => {
        const bh = clamp(r / maxR, 0.04, 1) * Math.max(12, botH - 58);
        drawRoundedBox(ctx, dX + idx * bW + 2, trackY - 10 - bh, Math.max(4, bW - 4), bh, 2, {
          fill: idx === diff.rmseHistory.length - 1 ? PALETTE.green : PALETTE.purple,
          stroke: "none"
        });
      });
    } else {
      // Mode C: 2026 VLA / WAM Pareto Scatter (Latency ms vs VRAM GB)
      const pareto = evaluateVlaParetoBudget(sim.latencyBudgetMs, sim.memoryBudgetGb);
      const plotX = g.innerX + 52;
      const plotW = g.innerW - 76;
      const plotY = g.innerY + 22;
      const plotH = g.innerH - 54;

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
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText("Inference Latency (ms, lower is faster →)", plotX + plotW * 0.5, plotY + plotH + 20);
      ctx.save();
      ctx.translate(plotX - 34, plotY + plotH * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("VRAM Footprint (GB, log)", 0, 0);
      ctx.restore();

      // Plot models with staggered label offsets to prevent overlap
      const labelOffsets: Record<string, [number, number]> = {
        rt2: [-26, 16],
        openvla: [0, -16],
        pi0_fast: [16, -15],
        openvla_oft: [34, -14],
        smolvla: [28, -14],
        pi05: [36, 14],
        dreamzero: [0, -16]
      };

      sim.modelHitBoxes = [];
      for (const m of VLA_LINEAGE_MODELS) {
        const mx = toX(m.latencyMs);
        const my = toY(m.vramGb);
        const isSel = m.id === sim.selectedModelId;
        const isFit = pareto.feasibleIds.includes(m.id);
        const rad = clamp(6 + Math.sqrt(m.paramsB) * 1.4, 7, 15);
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
          border: isSel ? m.color : PALETTE.line
        });
      }

      // SLA Crosshair lines
      drawArrow(ctx, slaX, plotY + 26, slaX, plotY + plotH, {
        color: PALETTE.green,
        lineWidth: 1.2,
        dash: [3, 3],
        headLen: 0
      });

      // Selected model callout card in top-right corner of Pareto plot
      const selModel =
        VLA_LINEAGE_MODELS.find((m) => m.id === sim.selectedModelId) ?? VLA_LINEAGE_MODELS[4];
      const cardW = Math.min(236, Math.max(165, plotW - 16));
      const cardX = Math.max(plotX + 6, plotX + plotW - cardW - 10);
      const cardY = plotY + 34;
      drawRoundedBox(ctx, cardX, cardY, cardW, 46, 8, {
        fill: "rgba(255, 255, 255, 0.94)",
        stroke: selModel.color,
        lineWidth: 1.3
      });
      ctx.save();
      ctx.beginPath();
      ctx.rect(cardX + 2, cardY + 2, cardW - 4, 42);
      ctx.clip();
      ctx.font = '700 10px Inter, ui-sans-serif, sans-serif';
      ctx.fillStyle = selModel.color;
      ctx.textAlign = "left";
      ctx.fillText(
        `${selModel.name} (${selModel.year})`,
        cardX + 9,
        cardY + 15,
        cardW - 18
      );
      ctx.font = '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `${selModel.controlHz.toFixed(1)} Hz · ${selModel.vramGb.toFixed(1)} GB · ${selModel.paramsB}B`,
        cardX + 9,
        cardY + 33,
        cardW - 18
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
            : PALETTE.blue
      });
    }
  }
};
