import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect,
  LabIntroPage,
  LabQuizPage,
  LabStep,
  ControlDef,
  LabPreset,
  DiveDeeperItem
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeDitPatchScaling,
  computeScoreSdeVsOdeVsRf
} from "../../sim/genDiffusionCore";

export interface LabD3Sim {
  view: "sampler" | "dit";
  sampler: "rectified" | "pf_ode" | "sde";
  nfeSteps: number;
  cfgScale: number;
  timeT: number;
  targetClass: 0 | 1;
  patchSize: 2 | 4 | 8 | 16;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "sampler",
  sampler: "rectified",
  nfeSteps: 12,
  cfgScale: 1.5,
  timeT: 0.5,
  targetClass: 0,
  patchSize: "4"
};

const DIT_IMAGE_RES = 64;
const DIT_MODEL_DIM = 768;
const DIT_NUM_LAYERS = 12;

function parsePatchSize(raw: unknown): 2 | 4 | 8 | 16 {
  const n = Math.round(Number(raw ?? 4));
  if (n === 2 || n === 4 || n === 8 || n === 16) return n;
  return 4;
}

function buildParamsKey(p: Omit<LabD3Sim, "lastParamsKey">): string {
  return `${p.view}|${p.sampler}|${p.nfeSteps}|${p.cfgScale.toFixed(2)}|${p.timeT.toFixed(3)}|${p.targetClass}|${p.patchSize}`;
}

function toSimParams(params: LabParams): LabD3Sim {
  const viewRaw = String(params.view ?? "sampler");
  const view: "sampler" | "dit" = viewRaw === "dit" ? "dit" : "sampler";
  const samplerRaw = String(params.sampler ?? "rectified");
  const sampler: "rectified" | "pf_ode" | "sde" =
    samplerRaw === "pf_ode" || samplerRaw === "sde" ? samplerRaw : "rectified";
  const nfeSteps = clamp(Math.round(Number(params.nfeSteps ?? 12)), 2, 40);
  const cfgScale = clamp(Number(params.cfgScale ?? 1.5), 0, 6.0);
  const timeT = clamp(Number(params.timeT ?? 0.5), 0.08, 0.92);
  const targetClassRaw = Number(params.targetClass ?? 0);
  const targetClass: 0 | 1 = targetClassRaw === 1 ? 1 : 0;
  const patchSize = parsePatchSize(params.patchSize);
  const lastParamsKey = buildParamsKey({
    view,
    sampler,
    nfeSteps,
    cfgScale,
    timeT,
    targetClass,
    patchSize
  });

  return { view, sampler, nfeSteps, cfgScale, timeT, targetClass, patchSize, lastParamsKey };
}

function syncSimWithParams(sim: LabD3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

interface D3RightLayout {
  isCompact: boolean;
  topBox: { x: number; y: number; w: number; h: number };
  botBox: { x: number; y: number; w: number; h: number };
  snrPlot: { x0: number; x1: number; y0: number; y1: number; axisY: number };
  nfePlot: { x0: number; x1: number; y0: number; y1: number; axisY: number };
}

function getD3RightLayout(safe: SafeRect): D3RightLayout {
  const panels = computeResponsiveTwoPanels(safe, true, true);
  const pad = panels.right.h < 148 || panels.right.w < 460 ? 10 : 12;
  const headerH = panels.right.h < 148 ? (panels.right.h < 120 ? 19 : 22) : panels.right.w < 460 ? 30 : 34;
  const inner = {
    x: panels.right.x + pad,
    y: panels.right.y + headerH,
    w: Math.max(40, panels.right.w - pad * 2),
    h: Math.max(40, panels.right.h - headerH - pad)
  };
  const isCompact = inner.h < 190 || inner.w < 280;
  const gap = isCompact ? 6 : 10;
  const topPad = isCompact ? 2 : 6;
  const botPad = isCompact ? 2 : 4;
  const availH = Math.max(60, inner.h - topPad - botPad - gap);
  const topH = Math.max(44, Math.floor(availH * (isCompact ? 0.52 : 0.54)));
  const botH = Math.max(44, availH - topH);

  const rx0 = inner.x + (isCompact ? 4 : 8);
  const rW = Math.max(48, inner.w - (isCompact ? 8 : 16));
  const ry0 = inner.y + topPad;
  const rBy0 = ry0 + topH + gap;

  const axisOffset = isCompact ? 10 : 14;
  const snrPlot = {
    x0: rx0 + (isCompact ? 14 : 20),
    x1: rx0 + rW - (isCompact ? 14 : 20),
    y0: ry0 + (isCompact ? 18 : 22),
    y1: ry0 + topH - (isCompact ? 16 : 30),
    axisY: ry0 + topH - axisOffset
  };

  const nfePlot = {
    x0: rx0 + (isCompact ? 14 : 22),
    x1: rx0 + rW - (isCompact ? 14 : 20),
    y0: rBy0 + (isCompact ? 18 : 22),
    y1: rBy0 + botH - (isCompact ? 16 : 28),
    axisY: rBy0 + botH - axisOffset
  };

  return {
    isCompact,
    topBox: { x: rx0, y: ry0, w: rW, h: topH },
    botBox: { x: rx0, y: rBy0, w: rW, h: botH },
    snrPlot,
    nfePlot
  };
}

const LabD3Inspector: React.FC<LabInspectorProps<LabD3Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Workspace View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { key: "sampler", label: "Vector Field" },
          { key: "dit", label: "DiT Scaling" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.key,
              onClick: () => setParam("view", v.key),
              style: {
                flex: 1,
                padding: "6px 10px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.view === v.key ? PALETTE.blue : PALETTE.soft,
                color: p.view === v.key ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.label
          )
        )
      )
    ),
    p.view === "sampler"
      ? React.createElement(
          React.Fragment,
          null,
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Diffusion Sampler"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "6px" } },
              [
                { key: "rectified", label: "Rectified Flow" },
                { key: "pf_ode", label: "PF ODE" },
                { key: "sde", label: "Score SDE" }
              ].map((v) =>
                React.createElement(
                  "button",
                  {
                    key: v.key,
                    onClick: () => setParam("sampler", v.key),
                    style: {
                      flex: 1,
                      padding: "6px 8px",
                      borderRadius: "6px",
                      fontSize: "11px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.sampler === v.key ? PALETTE.blue : PALETTE.soft,
                      color: p.sampler === v.key ? "#ffffff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  v.label
                )
              )
            )
          ),
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
            React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Sampler Hyperparameters"),
            React.createElement(
              "div",
              null,
              React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `NFE Steps: ${p.nfeSteps}`),
              React.createElement("input", {
                type: "range",
                min: 2,
                max: 40,
                step: 1,
                value: p.nfeSteps,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("nfeSteps", parseInt(e.target.value, 10)),
                style: { width: "100%" }
              })
            ),
            React.createElement(
              "div",
              null,
              React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `CFG Scale: ${p.cfgScale.toFixed(1)}`),
              React.createElement("input", {
                type: "range",
                min: 0,
                max: 6,
                step: 0.2,
                value: p.cfgScale,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("cfgScale", parseFloat(e.target.value)),
                style: { width: "100%" }
              })
            ),
            React.createElement(
              "div",
              null,
              React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Time t: ${p.timeT.toFixed(2)}`),
              React.createElement("input", {
                type: "range",
                min: 0.08,
                max: 0.92,
                step: 0.02,
                value: p.timeT,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("timeT", parseFloat(e.target.value)),
                style: { width: "100%" }
              })
            )
          ),
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Target Class"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "8px" } },
              [
                { key: 0, label: "Class 0" },
                { key: 1, label: "Class 1" }
              ].map((v) =>
                React.createElement(
                  "button",
                  {
                    key: v.key,
                    onClick: () => setParam("targetClass", v.key),
                    style: {
                      flex: 1,
                      padding: "6px 12px",
                      borderRadius: "6px",
                      fontSize: "11px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.targetClass === v.key ? PALETTE.orange : PALETTE.soft,
                      color: p.targetClass === v.key ? "#ffffff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  v.label
                )
              )
            )
          )
        )
      : React.createElement(
          "div",
          { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "DiT Patch Tokenization"),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            [2, 4, 8, 16].map((ps) =>
              React.createElement(
                "button",
                {
                  key: ps,
                  onClick: () => setParam("patchSize", String(ps)),
                  style: {
                    flex: 1,
                    padding: "6px 8px",
                    borderRadius: "6px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: p.patchSize === ps ? PALETTE.blue : PALETTE.soft,
                    color: p.patchSize === ps ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                `${ps}x${ps}`
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `NFE Steps: ${p.nfeSteps}`),
            React.createElement("input", {
              type: "range",
              min: 2,
              max: 40,
              step: 1,
              value: p.nfeSteps,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("nfeSteps", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
  );
};

const INTRO_PAGES: LabIntroPage[] = [
  {
    id: "intro-1",
    kicker: "Forward Noising & Score",
    title: "Score Vector Fields & Diffusion Unblurring",
    body: "Diffusion unblurs Gaussian static back into data by reversing a forward noising process across $t \\in [0, 1]$, where clean clusters $c_0$ (blue) and $c_1$ (orange) dissolve into noise. Rather than jumping straight to clean data, the model learns the **score vector field** $\\nabla_x \\log p_t(x)$: grey arrows pointing uphill toward higher density. On the right/bottom, the cosine **VP SNR** curve drops in dB as static swamps signal, with a draggable $t$ handle below. Bottom gauges show blue `Curvature` (1.00 is straight) and orange `Target Hit Rate`.",
    callout: "With CFG Scale at 0, unguided trajectories split across both modes c0 and c1.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 0, timeT: 0.65, targetClass: 0 }
  },
  {
    id: "intro-2",
    kicker: "Tweedie & PF ODE",
    title: "Tweedie's Formula & Probability Flow ODEs",
    body: "When Gaussian noise turns clean $x_0$ into $x_t$, **Tweedie's formula** shows $\\nabla_{x_t} \\log p_t(x_t)$ points along $\\mathbb{E}[x_0 \\mid x_t] - x_t$, directly toward the clean posterior mean. A reverse **Score SDE** follows this score plus Brownian thermal kicks, causing jagged curvature. Dropping Brownian jitter and halving score drift in the **Fokker-Planck** law gives the deterministic **Probability Flow ODE (PF ODE)**, matching all marginals $p_t(x)$ smoothly. On screen, `Curvature` falls from 6.51 to 1.10.",
    callout: "Smooth deterministic ODE trajectories preserve exact time marginals and enable likelihood evaluation.",
    presetPatch: { view: "sampler", sampler: "pf_ode", nfeSteps: 16, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-3",
    kicker: "Conditional Steering",
    title: "Classifier-Free Guidance (CFG)",
    body: "**Classifier-Free Guidance (CFG)** steers generation without an external classifier by randomly dropping labels during training, so one network learns unconditional ($s_{\\mathrm{uncond}}$) and conditional ($s_{\\mathrm{cond}}$) scores. At test time it computes $\\tilde{s} = s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$, isolating class drift via subtraction. Our `CFG Scale` slider sets the multiplier $1 + w$ directly (0 unconditional, 1 conditional, 4.0 strong pull). On screen, paths lock onto $c_1$ with 100% `Target Hit Rate`.",
    callout: "CFG amplifies conditional score differences to concentrate samples on the chosen target mode.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 4.0, timeT: 0.4, targetClass: 1 }
  },
  {
    id: "intro-4",
    kicker: "Straight Transport",
    title: "Rectified Flows & Few-Step Sampling",
    body: "Every solver step calls the neural network once, so inference cost is counted in **Number of Function Evaluations (NFE)**. Curved diffusion trajectories force small Euler steps and high NFE budgets because large steps overshoot tight bends around data modes. **Rectified Flow** (also called Flow Matching in [Lab 0.2](#lab=flow-matching-vs-mse)) straightens paths by regressing velocity directly onto straight chords $x_1 - x_0$ linking noise to data. On screen, straight trajectories pin `Curvature` at exactly 1.00 and reach $c_0$ with 100% `Target Hit Rate` in only 8 NFE steps.",
    callout: "Unit curvature means arc length equals chord length, making coarse Euler steps accurate.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 8, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-5",
    kicker: "Architecture & Compute",
    title: "DiT Patch Scaling & Compute Pareto",
    body: "Once a fast sampler takes fewer NFE steps, the backbone architecture sets compute cost per step. A **Diffusion Transformer (DiT)** uses **patchification**: chopping an $H \\times H$ latent grid ($64 \\times 64$ here) into $p \\times p$ square tiles produces $T = (H/p)^2$ tokens. Because self-attention compares every token pair, its cost grows quadratically as $\\mathcal{O}(T^2)$; halving `4x4` patches (256 tokens) to `2x2` (1024 tokens) quadruples $T$ and multiplies attention FLOPs by 16x. On the right/bottom, bars compare total GFLOPs across patch sizes along a compute-quality **Pareto frontier**, above the green `Quality Score` vs `NFE` curve.",
    callout: "Few-step Rectified Flow samplers make fine DiT patches affordable within tight compute budgets.",
    presetPatch: { view: "dit", patchSize: "4", nfeSteps: 12 }
  }
];

const STEPS: LabStep<LabD3Sim>[] = [
  {
    id: "step-1",
    title: "Score Vector Fields & Tweedie's Formula",
    body: "Every diffusion sampler depends on estimating the score vector $\\nabla_x \\log p_t(x_t)$ across noisy states $x_t$. By **Tweedie's formula**, that score points directly toward the clean posterior mean $\\mathbb{E}[x_0 \\mid x_t]$ scaled by the cosine schedule factor $\\bar{\\alpha}_t$. On the left, **Rectified Flow** currently draws straight velocity chords toward $c_0$; on the right, the cosine VP SNR curve drops as noise time $t$ rises toward 0.92. Switch Sampler to **Score SDE** and drag the $t$ handle across high and low SNR regimes to see curved Tweedie gradients fan outward and Brownian jitter bend each trajectory.",
    tryPrompt: "Switch Sampler to Score SDE and drag the time handle t across high and low SNR regimes.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 12, cfgScale: 1.0, timeT: 0.5, targetClass: 0 },
    whyExplanation: "Switching from straight linear chords to Score SDE evaluates the noisy mixture score $\\nabla_x \\log p_t(x_t)$ plus Brownian kicks at every step. Curvature jumps from 1.00 to 5.37 as particle paths zig-zag, while sliding $t$ shifts the field between broad high-noise pull and sharp low-noise attraction around $c_0$ and $c_1$.",
    takeaway: "Score vectors point from isotropic noise toward the clean posterior mean along the data manifold.",
    visibleControls: ["sampler", "timeT"],
    visibleLayers: ["vectorField"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Select the Score SDE sampler.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "sde"
    },
    microCheck: {
      question: "According to Tweedie's formula, what does the score $\\nabla_x \\log p_t(x_t)$ allow a diffusion model to estimate?",
      options: [
        "The clean conditional posterior mean E[x_0 | x_t] given the noisy state",
        "The exact hash index of the training sample",
        "A discrete token mask with zero Gaussian noise",
        "The inverse Jacobian of a coupling layer"
      ],
      correctIndex: 0,
      explanation: "Tweedie's formula relates the score of a Gaussian-corrupted density directly to the minimum-MSE denoiser $\\mathbb{E}[x_0 \\mid x_t]$."
    },
    formalization: {
      label: "Tweedie Score Matching",
      formula: "\\mathbb{E}[x_0 \\mid x_t] = \\frac{1}{\\sqrt{\\bar{\\alpha}_t}} \\left( x_t + (1 - \\bar{\\alpha}_t) \\nabla_x \\log p_t(x_t) \\right)",
      citations: ["ho2020", "song2021"]
    }
  },
  {
    id: "step-2",
    title: "Classifier-Free Guidance (CFG)",
    body: "Unguided diffusion generates plausible samples from any mode, which fails when a user or robot policy requests a specific class. Here `Target Class` is set to orange mode `Class 1`, yet `CFG Scale` starts at 0.0 (pure unconditional score $s_{\\mathrm{uncond}}$), so trajectories split across both modes and `Target Hit Rate` sits at just 38%. Remember `CFG Scale` equals $1 + w$ in $\\tilde{s} = s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$. Raise `CFG Scale` to 3.0 or higher to watch trajectories bend cleanly into the orange $c_1$ circle and push `Hit Rate` to 100%.",
    tryPrompt: "Increase CFG Scale to 3.0 or higher to concentrate trajectories onto the target mode.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 0, timeT: 0.45, targetClass: 1 },
    bridgePages: [
      {
        id: "bridge-2",
        kicker: "Conditional Steering",
        title: "Extrapolating Without an External Classifier",
        body: "Earlier guided diffusion required training a separate noisy-image classifier just to steer generation at test time. **Classifier-Free Guidance (CFG)** drops the class label randomly during training so a single score network learns both the unconditional field $s_{\\mathrm{uncond}}$ and the conditional field $s_{\\mathrm{cond}}$. Subtracting $s_{\\mathrm{uncond}}$ removes shared background drift, leaving a pure class-pointing vector scaled by guidance weight $w$. Amplifying that difference locks samples onto the requested class, though extreme weights sacrifice sample diversity in real high-dimensional generators.",
        callout: "Watch Target Hit Rate climb from 38% to 100% as CFG Scale grows from 0 toward 3.0."
      }
    ],
    whyExplanation: "At `CFG Scale = 0`, the score ignores `Class 1` entirely so particles split roughly evenly between `c0` and `c1` (38% hit rate). Raising `CFG Scale` to 3.0 extrapolates strongly along $s_{\\mathrm{cond}} - s_{\\mathrm{uncond}}$, flipping every particle path away from the rival cluster onto `c1`.",
    takeaway: "Higher CFG scales sharpen target mode adherence at the cost of sample diversity.",
    visibleControls: ["cfgScale", "targetClass"],
    visibleLayers: ["conditioning"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Set CFG Scale to at least 3.0.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.cfgScale >= 3.0
    },
    microCheck: {
      question: "How does Classifier-Free Guidance steer samples toward a target condition?",
      options: [
        "It extrapolates between unconditional and conditional scores using guidance weight w",
        "It replaces the score network with a random uniform sampler",
        "It forces every trajectory to have zero curvature",
        "It freezes the noise level at t = 1"
      ],
      correctIndex: 0,
      explanation: "CFG adds $w(s_{\\text{cond}} - s_{\\text{uncond}})$ to the conditional score to amplify class-specific drift."
    },
    formalization: {
      label: "Classifier-Free Guidance",
      formula: "\\tilde{s}_t(x) = (1 + w) s_t(x \\mid c) - w s_t(x)",
      citations: ["ho2020", "song2021"]
    }
  },
  {
    id: "step-3",
    title: "Probability Flow ODE vs Stochastic SDE",
    body: "So far our reverse **Score SDE** has injected random Brownian thermal kicks at every step, producing jagged trajectories with `Curvature` at 4.46 on the bottom-right gauge. Stochastic noise helps correct small score errors during sampling, yet it prevents deterministic encoding and exact likelihood evaluation. The **Probability Flow ODE (PF ODE)** deletes that noise term and halves the score drift factor in the Fokker-Planck equation, keeping identical marginal distributions $p_t(x)$ at every time $t$. Switch Sampler to **PF ODE** and watch the tangled paths smooth into clean curves with `Curvature` dropping near 1.12.",
    tryPrompt: "Switch Sampler to PF ODE and watch the Curvature gauge drop.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 16, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-3",
        kicker: "Deterministic Transport",
        title: "Matching Marginals Without Random Walk Jitter",
        body: "At first glance, deleting Brownian noise from a stochastic differential equation sounds like it should change the output distribution completely. The **Fokker-Planck equation** governs how ensemble probability density $p_t(x)$ evolves over time, showing that diffusion jitter acts like an extra outward drift proportional to the score. Halving the score drift coefficient compensates exactly for removing random noise, leaving every time-slice marginal $p_t(x)$ unchanged. Individual paths become smooth, reversible, and suitable for exact change-of-variables log-likelihood evaluation.",
        callout: "Compare Score SDE Curvature (4.46) against smooth PF ODE Curvature (1.12) at the same NFE."
      }
    ],
    whyExplanation: "Dropping Brownian noise eliminates step-to-step random walk reversals, turning each tangled trajectory into a single smooth deterministic arc. Because total path length shrinks almost down to straight chord length while marginal densities match, `Curvature` plunges from 4.46 to 1.12 with `Target Hit Rate` still at 100%.",
    takeaway: "Probability Flow ODEs remove stochastic jitter while preserving exact marginal distributions and invertibility.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["odeSde"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Select the PF ODE sampler.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "pf_ode"
    },
    microCheck: {
      question: "What key property distinguishes the Probability Flow ODE from the reverse Score SDE?",
      options: [
        "Deterministic trajectories with identical time marginals and exact likelihood evaluation",
        "Zero neural network evaluations during inference",
        "Perfectly straight linear chords between noise and data",
        "Discrete categorical masking instead of continuous states"
      ],
      correctIndex: 0,
      explanation: "The PF ODE shares the same marginal densities $p_t(x)$ as the SDE while providing deterministic, invertible trajectories."
    },
    formalization: {
      label: "Probability Flow ODE",
      formula: "dx = \\left[ f(x, t) - \\frac{1}{2} g(t)^2 \\nabla_x \\log p_t(x) \\right] dt",
      citations: ["song2021", "snoek2026uvafomo"]
    }
  },
  {
    id: "step-4",
    title: "Rectified Flow Straight Transport",
    body: "Even deterministic PF ODE trajectories still curve slightly near sharp modes, accumulating Euler discretization error whenever step count (NFE) is cut low. Because each NFE runs the entire backbone network once, robotics controllers and real-time generators want as few steps as possible. **Rectified Flow** solves this by regressing velocity onto straight linear chords $x_1 - x_0$ linking noise to data, pinning `Curvature` to exactly 1.00. Keep **Rectified Flow** selected and lower `NFE Steps` from 10 down to 6 or fewer while confirming all trajectories still strike $c_0$ cleanly.",
    tryPrompt: "Keep Rectified Flow selected and reduce NFE Steps to 6 or fewer.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 10, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-4",
        kicker: "Straight Chords",
        title: "Why Low Curvature Unlocks Few-Step Sampling",
        body: "When an ODE solver integrates along a curved path using Euler steps, every straight segment shoots off the tangent and accumulates truncation error proportional to curvature. Many classic diffusion samplers therefore needed 50 to 1000 **Number of Function Evaluations (NFE)** just to stay near the data manifold. **Rectified Flow** (connected to Flow Matching in [Lab 0.2](#lab=flow-matching-vs-mse)) trains a velocity network directly on straight interpolations $x_1 - x_0$ so tangents never bend. With `Curvature` near 1.00, arc length matches chord length and coarse Euler jumps stay accurate in under 10 steps.",
        callout: "Curvature = 1.00 means trajectories follow the shortest straight line straight into the mode."
      }
    ],
    whyExplanation: "On a straight velocity field, tangent directions stay constant along each particle's entire trip, so Euler truncation error nearly vanishes even for giant time steps. Cutting `NFE Steps` from 10 to 6 or fewer therefore preserves `Curvature = 1.00` and 100% `Target Hit Rate` while nearly halving neural-network calls.",
    takeaway: "Rectified flows straighten transport trajectories so coarse few-step Euler integration stays accurate.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["rectifiedFlow"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Use Rectified Flow with NFE Steps at most 6.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "rectified" && sim.nfeSteps <= 6
    },
    microCheck: {
      question: "Why can Rectified Flow maintain high quality with fewer than 10 NFE steps?",
      options: [
        "Straightened transport paths minimize Euler truncation error across large step sizes",
        "It replaces all neural network layers with a lookup table",
        "It injects extra Brownian noise to average out errors",
        "It uses an infinite guidance scale"
      ],
      correctIndex: 0,
      explanation: "Linear transport paths have near-unit curvature, so coarse Euler steps stay accurate."
    },
    formalization: {
      label: "Rectified Flow Velocity",
      formula: "v_\\theta(x_t, t) \\approx x_1 - x_0",
      citations: ["meanflow2025", "snoek2026uvafomo"]
    }
  },
  {
    id: "step-5",
    title: "DiT Patch Scaling & Compute Pareto",
    body: "Step count is only half the compute budget; the transformer backbone determines the cost of every single NFE. **Diffusion Transformers (DiT)** slice a $64 \\times 64$ latent grid into $p \\times p$ patches, yielding $T = (64/p)^2$ tokens. Because self-attention computes pairwise scores across all tokens, cost grows quadratically as $\\mathcal{O}(T^2)$: halving `4x4` (256 tokens) to `2x2` (1024 tokens) quadruples $T$ and multiplies attention FLOPs by 16x. Switch `Workspace View` to `DiT Scaling` and choose `2x2` patches to inspect the fine grid, `Attn Share` (18.2%), `Total GFLOPs` (5106 at 24 NFE), and the `Quality Score` curve.",
    tryPrompt: "Switch Workspace View to DiT Scaling and select 2x2 patches to observe token and FLOPs scaling.",
    presetPatch: { view: "sampler", patchSize: "8", nfeSteps: 24 },
    bridgePages: [
      {
        id: "bridge-5",
        kicker: "Architecture & Compute",
        title: "Pairing Fine DiT Patches with Few-Step Flows",
        body: "Total generation compute equals `NFE` multiplied by the per-step cost of the **DiT** backbone, creating a fundamental compute-quality **Pareto frontier**. Shrinking patch size $p$ sharpens fine spatial tokens and raises the quality curve, yet quadratic $\\mathcal{O}(T^2)$ self-attention makes `2x2` patches surge in both `Attn Share` and activation memory (`Mem` MiB). Comparing `p=8` (64 tokens, 267 GFLOPs at 24 NFE) against `p=2` (1024 tokens, 5106 GFLOPs) exposes that steep jump immediately. Straight Rectified Flow samplers cut `NFE` sharply so fine DiT patches fit inside practical latency budgets.",
        callout: "Compare 2x2 vs 8x8 patches on the log-scaled GFLOPs bars and drag the NFE handle below."
      }
    ],
    whyExplanation: "Switching to `DiT Scaling` with `2x2` patches cuts the $64 \\times 64$ latent into 1024 tiles instead of 64 tiles at `8x8`. Pairwise self-attention climbs to 18.2% of total FLOPs and `Total GFLOPs` rockets from 267 to 5106 at 24 NFE, showing why practitioners pair fine patches with few-step flows.",
    takeaway: "Halving DiT patch size quadruples tokens and increases attention FLOPs 16x, making low-NFE samplers essential.",
    visibleControls: ["view", "patchSize", "nfeSteps"],
    visibleLayers: ["ditScaling"],
    focusHandles: ["nfeHandle"],
    goal: {
      prompt: "Switch Workspace View to DiT Scaling and set Patch Size to 2x2.",
      check: (sim: LabD3Sim) => sim.view === "dit" && sim.patchSize === 2
    },
    microCheck: {
      question: "If you halve a DiT model's spatial patch size p on a fixed latent grid, what happens to token count T and attention FLOPs?",
      options: [
        "Token count increases 4x and self-attention FLOPs increase 16x",
        "Token count doubles and self-attention FLOPs double",
        "Token count stays constant while MLP FLOPs drop by half",
        "Token count drops 4x and memory increases 2x"
      ],
      correctIndex: 0,
      explanation: "A 2D grid has $T = (H/p)^2$ tokens, so halving $p$ gives $4T$ tokens and $O(T^2)$ self-attention scales by $4^2 = 16\\times$."
    },
    formalization: {
      label: "DiT Token & Compute Scaling",
      formula: "T = (H/p)^2, \\quad \\text{FLOPs}_{\\text{attn}} \\propto L \\cdot T^2 \\cdot d",
      citations: ["peebles2023dit", "meanflow2025"]
    }
  }
];

const MASTERY_QUIZ: LabQuizPage[] = [
  {
    id: "quiz-1",
    title: "Score SDE & Tweedie Foundation",
    question: "What does a score-based diffusion network learn across continuous noise levels $t$?",
    options: [
      "The score function estimating gradients of log noisy density toward clean data",
      "Exact posterior probabilities via Markov chain Monte Carlo alone",
      "Hard nearest-neighbor decision boundaries between training samples",
      "Autoregressive next-token indices from left to right"
    ],
    correctIndex: 0,
    hint: "Denoising score matching targets the gradient of log density.",
    explanation: "Score models learn $\\nabla_x \\log p_t(x)$ via denoising score matching, which links directly to the clean posterior mean by Tweedie's formula."
  },
  {
    id: "quiz-2",
    title: "Probability Flow ODE Equivalence",
    question: "How does the Probability Flow ODE relate to its corresponding Score SDE?",
    options: [
      "It requires twice as many neural network weights per layer",
      "It produces identical marginal distributions at every time t without stochastic Brownian noise",
      "It can only evaluate samples at noise level t = 0",
      "It removes the score vector field completely"
    ],
    correctIndex: 1,
    hint: "Both share the same time-dependent marginal densities.",
    explanation: "Removing Brownian diffusion and halving the score drift yields a deterministic ODE with the exact same marginal densities $p_t(x)$ as the SDE."
  },
  {
    id: "quiz-3",
    title: "Classifier-Free Guidance Mechanism",
    question: "How does Classifier-Free Guidance (CFG) steer generation toward a requested class?",
    options: [
      "By training a separate noisy-image classifier after diffusion training",
      "By injecting extra Brownian noise during final integration steps",
      "By extrapolating from the unconditional score toward the conditional score",
      "By clipping coordinates onto a fixed hypercube boundary"
    ],
    correctIndex: 2,
    hint: "CFG combines conditional and unconditional predictions from one network.",
    explanation: "CFG forms $(1 + w)s_t(x \\mid c) - w s_t(x)$ to amplify class-conditional score components without an external classifier."
  },
  {
    id: "quiz-4",
    title: "Rectified Flow Advantages",
    question: "What is the primary numerical benefit of Rectified Flows ([Lab 0.2](#lab=flow-matching-vs-mse)) over curved diffusion paths?",
    options: [
      "Infinite representational capacity regardless of parameter count",
      "Elimination of training datasets during optimization",
      "Exact density evaluation without solving any differential equation",
      "Straight transport chords that minimize Euler error in very few NFE steps"
    ],
    correctIndex: 3,
    hint: "Think about trajectory curvature and step budget.",
    explanation: "Regressing velocity onto straight noise-to-data interpolations minimizes path curvature, enabling high-fidelity generation in under 10 NFE steps."
  },
  {
    id: "quiz-5",
    title: "DiT Patch-Token Scaling",
    question: "In a Diffusion Transformer (DiT), why does shrinking patch size p from 4 to 2 dramatically raise inference GFLOPs?",
    options: [
      "It doubles the number of diffusion time steps automatically",
      "It quadruples token count T, causing quadratic self-attention compute to jump 16x",
      "It forces the model to switch from deterministic ODEs to stochastic SDEs",
      "It converts every linear projection into a discrete VQ lookup"
    ],
    correctIndex: 1,
    hint: "Count 2D grid tokens as a function of patch size p.",
    explanation: "Because $T = (H/p)^2$, halving $p$ yields $4\\times$ as many tokens, which multiplies $O(T^2)$ self-attention FLOPs by $16\\times$."
  }
];

const DIVE_DEEPER: DiveDeeperItem[] = [
  {
    id: "dd-1",
    title: "Tweedie's Formula, Score SDEs, and Probability Flow ODEs",
    category: "theory",
    markdown: "Song et al. (2021) unified denoising diffusion models under continuous-time Ito SDEs. By learning $\\nabla_x \\log p_t(x)$ through denoising score matching (Ho et al., 2020), Tweedie's formula yields the conditional expectation $\\mathbb{E}[x_0 \\mid x_t]$ at any noise level, and the Fokker-Planck equation gives a deterministic Probability Flow ODE sharing the exact marginal distributions $p_t(x)$.",
    formula: "dx = \\left[ f(x,t) - \\frac{1}{2} g(t)^2 \\nabla_x \\log p_t(x) \\right] dt",
    citations: ["ho2020", "song2021"]
  },
  {
    id: "dd-2",
    title: "Rectified Flows and Optimal Transport",
    category: "theory",
    markdown: "Rectified Flow (Flow Matching) constructs ordinary differential equations with straight transport paths between noise and data distributions. Minimizing velocity regression along linear interpolations reduces curvature near unity, achieving strong sample quality in fewer than 10 function evaluations (NFE).",
    formula: "\\min_\\theta \\int_0^1 \\mathbb{E}_{x_0, x_1} \\left[ \\|v_\\theta(x_t, t) - (x_1 - x_0)\\|_2^2 \\right] dt",
    citations: ["meanflow2025", "snoek2026uvafomo"]
  },
  {
    id: "dd-3",
    title: "Diffusion Transformer (DiT) Patch Scaling & Embodied Control",
    category: "systems",
    markdown: "Peebles & Xie (2023) replaced U-Net backbones with isotropic transformers operating on latent patches. Decreasing patch size $p$ increases token count $T = (H/p)^2$ and drives quadratic attention cost, so pairing DiT architectures with low-NFE flow samplers is vital when deploying continuous generative policies ([Lab 5.2](#lab=vlm-to-flow-vla-rtc), [Lab 5.6](#lab=act-diffusion-policy-lineage)).",
    formula: "\\text{Total FLOPs} = \\text{NFE} \\cdot \\left( 4 L T^2 d + \\text{MLP}(L, T, d) \\right)",
    citations: ["peebles2023dit", "snoek2026uvafomo"]
  }
];

const CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "view",
    label: "Workspace View",
    options: [
      { value: "sampler", label: "Vector Field" },
      { value: "dit", label: "DiT Scaling" }
    ]
  },
  {
    kind: "segment",
    key: "sampler",
    label: "Sampler",
    options: [
      { value: "rectified", label: "Rectified Flow" },
      { value: "pf_ode", label: "PF ODE" },
      { value: "sde", label: "Score SDE" }
    ],
    visibleWhen: (p) => String(p.view ?? "sampler") !== "dit"
  },
  {
    kind: "segment",
    key: "patchSize",
    label: "Patch Size",
    options: [
      { value: "2", label: "2x2" },
      { value: "4", label: "4x4" },
      { value: "8", label: "8x8" },
      { value: "16", label: "16x16" }
    ],
    visibleWhen: (p) => String(p.view ?? "sampler") === "dit"
  },
  {
    kind: "slider",
    key: "nfeSteps",
    label: "NFE Steps",
    min: 2,
    max: 40,
    step: 1
  },
  {
    kind: "slider",
    key: "cfgScale",
    label: "CFG Scale",
    min: 0,
    max: 6,
    step: 0.2,
    visibleWhen: (p) => String(p.view ?? "sampler") !== "dit"
  },
  {
    kind: "slider",
    key: "timeT",
    label: "Time t",
    min: 0.08,
    max: 0.92,
    step: 0.02,
    visibleWhen: (p) => String(p.view ?? "sampler") !== "dit"
  },
  {
    kind: "segment",
    key: "targetClass",
    label: "Target Class",
    options: [
      { value: "0", label: "Class 0" },
      { value: "1", label: "Class 1" }
    ],
    visibleWhen: (p) => String(p.view ?? "sampler") !== "dit"
  }
];

const PRESETS: LabPreset[] = [
  {
    id: "preset-rectified",
    label: "Rectified Flow (Fast)",
    description: "Straight transport paths with low NFE steps.",
    params: { view: "sampler", sampler: "rectified", nfeSteps: 6, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "preset-pf-ode",
    label: "PF-ODE (Deterministic)",
    description: "Deterministic probability flow sharing exact diffusion marginals.",
    params: { view: "sampler", sampler: "pf_ode", nfeSteps: 14, cfgScale: 2.0, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "preset-sde",
    label: "Score SDE (Stochastic)",
    description: "Stochastic diffusion with Langevin noise and CFG.",
    params: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 3.0, timeT: 0.5, targetClass: 1 }
  },
  {
    id: "preset-dit-fine",
    label: "DiT 2x2 Patch Scaling",
    description: "Fine spatial tokenization showing quadratic attention compute scaling.",
    params: { view: "dit", patchSize: "2", nfeSteps: 12 }
  }
];

export const labD3ScoreSdeCfgRectified: LabDefinition<LabD3Sim> = {
  slug: "score-sdes-probability-flow-cfg-dit",
  code: "D.3",
  pillarId: "gen_diffusion",
  title: "Score SDEs, PF-ODE, CFG, & Rectified Flows",
  shortTitle: "Score SDE & Rectified Flow",
  subtitle: "Explore score-based SDEs, probability flow ODEs, classifier-free guidance, rectified flow straight trajectories, and DiT patch scaling.",
  tags: ["ML Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "score-dit",
  controlsSummary: "Switch between Vector Field and DiT Scaling views, compare samplers, adjust NFE steps, CFG scale, noise time t, target class, and patch size.",
  landmarkPapers: ["ho2020", "song2021", "peebles2023dit", "snoek2026uvafomo", "meanflow2025"],
  defaultParams: DEFAULT_PARAMS,
  controls: CONTROLS,
  presets: PRESETS,
  steps: STEPS,
  introPages: INTRO_PAGES,
  masteryQuiz: MASTERY_QUIZ,
  diveDeeper: DIVE_DEEPER,
  Inspector: LabD3Inspector,

  initSim: (params: LabParams): LabD3Sim => {
    return toSimParams(params);
  },

  resetSim: (sim: LabD3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD3Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const p = state.sim;

    ctx.save();
    ctx.clearRect(0, 0, safe.fullW, safe.fullH);

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTitle = p.view === "dit" ? "DiT Patch Grid & Tokenization" : "Vector Field & Trajectories";
    const rightTitle = p.view === "dit" ? "Patch Scaling & Compute Pareto" : "SNR Schedule & Metrics";
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, leftTitle, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, rightTitle, undefined, PALETTE.orange);
    const rLayout = getD3RightLayout(safe);

    if (p.view === "sampler") {
      const res = computeScoreSdeVsOdeVsRf({
        sampler: p.sampler,
        nfeSteps: p.nfeSteps,
        cfgScale: p.cfgScale,
        timeT: p.timeT,
        targetClass: p.targetClass
      });

      // Left Panel: Vector Field & Trajectories
      const isLeftCompact = left.w < 240 || left.h < 180;
      const lPad = isLeftCompact ? 6 : 12;
      const lSize = Math.max(40, Math.min(left.w - lPad * 2, left.h - lPad * 2));
      const lx0 = left.x + (left.w - lSize) * 0.5;
      const ly0 = left.y + (left.h - lSize) * 0.5;

      ctx.fillStyle = "#fafbfc";
      ctx.strokeStyle = PALETTE.line;
      ctx.fillRect(lx0, ly0, lSize, lSize);
      ctx.strokeRect(lx0, ly0, lSize, lSize);

      const scaleL = (v: number) => lx0 + ((v + 3) / 6) * lSize;
      const scaleLY = (v: number) => ly0 + lSize - ((v + 3) / 6) * lSize;

      ctx.save();
      ctx.beginPath();
      ctx.rect(lx0, ly0, lSize, lSize);
      ctx.clip();

      res.gridVecs.forEach((gv) => {
        const px = scaleL(gv.x);
        const py = scaleLY(gv.y);
        const mag = Math.hypot(gv.vx, gv.vy);
        if (mag < 1e-5) return;
        const cellSpacing = lSize / 15;
        const len = Math.min(cellSpacing * 0.8, mag * 3.5);
        const dx = (gv.vx / mag) * len;
        const dy = -(gv.vy / mag) * len;

        ctx.strokeStyle = "rgba(100, 116, 139, 0.42)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(px + dx, py + dy);
        ctx.stroke();
      });

      res.trajectories.forEach((traj, idx) => {
        if (traj.length < 2) return;
        ctx.strokeStyle = idx % 2 === 0 ? PALETTE.blue : PALETTE.orange;
        ctx.lineWidth = isLeftCompact ? 1.5 : 2;
        ctx.beginPath();
        traj.forEach((pt, k) => {
          const x = scaleL(pt[0]);
          const y = scaleLY(pt[1]);
          if (k === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });

      const dotR = isLeftCompact ? 10 : 12;
      const c0Screen = { x: scaleL(-1.5), y: scaleLY(-0.6) };
      const c1Screen = { x: scaleL(1.5), y: scaleLY(0.6) };

      const drawModeDot = (pos: { x: number; y: number }, label: string, selected: boolean, fillSel: string, fillMuted: string, inkMuted: string) => {
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, dotR, 0, Math.PI * 2);
        ctx.fillStyle = selected ? fillSel : fillMuted;
        ctx.fill();
        ctx.lineWidth = selected ? 2 : 1.2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();

        ctx.fillStyle = selected ? "#ffffff" : inkMuted;
        ctx.font = `700 ${isLeftCompact ? 9 : 10}px Inter, ui-sans-serif, system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pos.x, pos.y + 0.5);
      };

      drawModeDot(c0Screen, "c0", p.targetClass === 0, PALETTE.blue, "#dbeafe", "#1d4ed8");
      drawModeDot(c1Screen, "c1", p.targetClass === 1, PALETTE.orange, "#ffedd5", "#c2410c");
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.restore();

      // Right Panel Top: SNR curve
      const topBox = rLayout.topBox;
      const sp = rLayout.snrPlot;
      ctx.fillStyle = "#fafbfc";
      ctx.strokeStyle = PALETTE.line;
      ctx.fillRect(topBox.x, topBox.y, topBox.w, topBox.h);
      ctx.strokeRect(topBox.x, topBox.y, topBox.w, topBox.h);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rLayout.isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(rLayout.isCompact ? "VP SNR (dB)" : "Cosine VP SNR Curve (dB vs t)", topBox.x + 8, topBox.y + 12);

      // Header pill for t so it never overlaps the curve on compact viewports
      drawPillLabel(ctx, `t = ${p.timeT.toFixed(2)}`, topBox.x + topBox.w - 6, topBox.y + 10, {
        align: "right",
        color: PALETTE.orange,
        border: PALETTE.orange + "66",
        bg: "#ffffff",
        font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
        padX: 6,
        padY: 2,
        bounds: topBox
      });

      const snr = res.snrCurve;
      if (snr.length > 1) {
        const minT = 0.08;
        const maxT = 0.92;
        const minDb = Math.min(...snr.map((s) => s.snrDb));
        const maxDb = Math.max(...snr.map((s) => s.snrDb));

        const toX = (t: number) => sp.x0 + ((clamp(t, minT, maxT) - minT) / (maxT - minT)) * Math.max(10, sp.x1 - sp.x0);
        const toY = (db: number) => sp.y1 - ((db - minDb) / Math.max(1, maxDb - minDb)) * Math.max(8, sp.y1 - sp.y0);

        ctx.save();
        ctx.beginPath();
        ctx.rect(topBox.x + 2, sp.y0 - 2, topBox.w - 4, Math.max(8, sp.axisY - sp.y0 + 4));
        ctx.clip();

        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2;
        ctx.beginPath();
        snr.forEach((s, i) => {
          const x = toX(s.t);
          const y = toY(s.snrDb);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        const curX = toX(p.timeT);
        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(curX, sp.y0);
        ctx.lineTo(curX, sp.axisY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();

        // Slider track for timeHandle along bottom axis
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(sp.x0, sp.axisY);
        ctx.lineTo(sp.x1, sp.axisY);
        ctx.stroke();
      }

      // Right Panel Bottom: Independent [0..1] gauge bars for Curvature and Hit Rate
      const botBox = rLayout.botBox;
      ctx.fillStyle = "#fafbfc";
      ctx.strokeStyle = PALETTE.line;
      ctx.fillRect(botBox.x, botBox.y, botBox.w, botBox.h);
      ctx.strokeRect(botBox.x, botBox.y, botBox.w, botBox.h);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rLayout.isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(rLayout.isCompact ? "Normalized Metrics [0..1]" : "Independent Metrics [0..1] Gauges", botBox.x + 8, botBox.y + 12);

      const gPadX = 10;
      const gW = Math.max(40, botBox.w - gPadX * 2);
      const gStartY = botBox.y + (rLayout.isCompact ? 20 : 26);
      const gAvailH = Math.max(24, botBox.h - (rLayout.isCompact ? 24 : 32));
      const rowStep = Math.floor(gAvailH / 2);
      const trackH = rLayout.isCompact ? 7 : 10;

      // Curvature normalized independently onto [0..1] using scale [0..7.0] so 1.00 sits cleanly at 1/7
      const curvNorm = clamp(res.meanCurvature / 7.0, 0.04, 1.0);
      const hitNorm = clamp(res.targetModeHitRate, 0, 1);

      const drawGauge = (
        rowIdx: number,
        label: string,
        valueText: string,
        norm: number,
        fillColor: string,
        unitTickNorm?: number
      ) => {
        const yBase = gStartY + rowIdx * rowStep;
        const textY = yBase + (rLayout.isCompact ? 7 : 9);
        const trackY = textY + (rLayout.isCompact ? 5 : 6);
        if (trackY + trackH > botBox.y + botBox.h - 2) return;

        ctx.fillStyle = PALETTE.sub;
        ctx.font = rLayout.isCompact ? "600 9px sans-serif" : "600 10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(label, botBox.x + gPadX, textY);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = rLayout.isCompact ? "700 9.5px ui-monospace, monospace" : "700 10.5px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(valueText, botBox.x + botBox.w - gPadX, textY);
        ctx.textAlign = "left";

        // Background track [0..1]
        ctx.fillStyle = "#e2e8f0";
        ctx.fillRect(botBox.x + gPadX, trackY, gW, trackH);

        // Filled bar
        ctx.fillStyle = fillColor;
        ctx.fillRect(botBox.x + gPadX, trackY, Math.max(3, norm * gW), trackH);

        if (unitTickNorm !== undefined) {
          const tx = botBox.x + gPadX + unitTickNorm * gW;
          ctx.strokeStyle = PALETTE.slate;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(tx, trackY - 1);
          ctx.lineTo(tx, trackY + trackH + 1);
          ctx.stroke();
        }
      };

      drawGauge(0, "Curvature (straight = 1.00, scale 0..7)", res.meanCurvature.toFixed(2), curvNorm, PALETTE.blue, 1 / 7);
      drawGauge(1, "Target Hit Rate (0..100%)", `${Math.round(res.targetModeHitRate * 100)}%`, hitNorm, PALETTE.orange);
    } else {
      // DiT Patch Scaling View
      const dit = computeDitPatchScaling({
        imageRes: DIT_IMAGE_RES,
        patchSize: p.patchSize,
        modelDim: DIT_MODEL_DIM,
        numLayers: DIT_NUM_LAYERS,
        nfe: p.nfeSteps
      });

      const isLeftCompact = left.w < 240 || left.h < 180;
      const gridPerSide = Math.round(DIT_IMAGE_RES / p.patchSize);
      const reserveBottom = isLeftCompact ? 34 : 44;
      const lSize = Math.max(40, Math.min(left.w - 20, left.h - reserveBottom - 12));
      const gx0 = left.x + (left.w - lSize) * 0.5;
      const gy0 = left.y + Math.max(6, (left.h - reserveBottom - lSize) * 0.5);

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx0, gy0, lSize, lSize);
      ctx.clip();

      ctx.fillStyle = "#fafbfc";
      ctx.fillRect(gx0, gy0, lSize, lSize);

      const cell = lSize / gridPerSide;
      const focusIdx = Math.floor(gridPerSide * 0.35);
      for (let r = 0; r < gridPerSide; r++) {
        for (let c = 0; c < gridPerSide; c++) {
          const isFocus = r === focusIdx && c === focusIdx;
          const isBand = (r + c) % 2 === 0;
          ctx.fillStyle = isFocus
            ? PALETTE.orange
            : isBand
              ? "rgba(42, 120, 214, 0.14)"
              : "rgba(42, 120, 214, 0.05)";
          ctx.fillRect(gx0 + c * cell, gy0 + r * cell, cell, cell);
          if (cell >= 4) {
            ctx.strokeStyle = "rgba(15, 23, 42, 0.16)";
            ctx.lineWidth = 0.75;
            ctx.strokeRect(gx0 + c * cell, gy0 + r * cell, cell, cell);
          }
        }
      }
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(gx0, gy0, lSize, lSize);

      const metaY = gy0 + lSize + (isLeftCompact ? 13 : 18);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isLeftCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        `${p.patchSize}x${p.patchSize} patches -> ${dit.tokens} tokens (${gridPerSide}x${gridPerSide})`,
        left.x + left.w * 0.5,
        metaY
      );
      if (!isLeftCompact || left.h >= 140) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isLeftCompact ? "9px monospace" : "10px monospace";
        ctx.fillText(
          `Attn Share: ${(dit.attnShare * 100).toFixed(1)}% | Mem: ${dit.memoryProxyMb.toFixed(0)} MiB`,
          left.x + left.w * 0.5,
          metaY + (isLeftCompact ? 12 : 16)
        );
      }
      ctx.textAlign = "left";

      // Right Top: Patch Size Compute Pareto Sweep
      const topBox = rLayout.topBox;
      ctx.fillStyle = "#fafbfc";
      ctx.strokeStyle = PALETTE.line;
      ctx.fillRect(topBox.x, topBox.y, topBox.w, topBox.h);
      ctx.strokeRect(topBox.x, topBox.y, topBox.w, topBox.h);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = rLayout.isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(rLayout.isCompact ? "Patch vs GFLOPs" : "Patch Size vs Total Compute (GFLOPs)", topBox.x + 8, topBox.y + 12);

      const sweep = dit.paretoSweep;
      const minLogFlops = -0.3;
      const maxLogFlops = 4.3;
      const plotPadL = rLayout.isCompact ? 30 : 36;
      const plotPadR = 10;
      const barAreaW = Math.max(40, topBox.w - plotPadL - plotPadR);
      const colW = barAreaW / Math.max(1, sweep.length);
      const barW = Math.min(34, colW * 0.56);
      const baseBarY = topBox.y + topBox.h - (rLayout.isCompact ? 14 : 18);
      const maxBarH = Math.max(10, topBox.h - (rLayout.isCompact ? 32 : 42));

      // Fixed log10 GFLOPs y-ticks (1G, 100G, 10kG)
      const flopTicks = maxBarH >= 38
        ? [
            { log: 0, label: "1G" },
            { log: 2, label: "100G" },
            { log: 4, label: "10kG" }
          ]
        : [
            { log: 0, label: "1G" },
            { log: 4, label: "10kG" }
          ];
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tk of flopTicks) {
        const ty = baseBarY - ((tk.log - minLogFlops) / (maxLogFlops - minLogFlops)) * maxBarH;
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        ctx.moveTo(topBox.x + plotPadL, ty);
        ctx.lineTo(topBox.x + plotPadL + barAreaW, ty);
        ctx.stroke();
        ctx.fillStyle = PALETTE.mute;
        ctx.fillText(tk.label, topBox.x + plotPadL - 4, ty);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      ctx.save();
      ctx.beginPath();
      ctx.rect(topBox.x + plotPadL - 2, topBox.y + 18, barAreaW + 4, topBox.h - 20);
      ctx.clip();

      sweep.forEach((pt, idx) => {
        const gflops = pt.totalFlops / 1e9;
        const logVal = Math.log10(Math.max(0.5, gflops));
        const norm = clamp((logVal - minLogFlops) / (maxLogFlops - minLogFlops), 0, 1);
        const bh = clamp(norm * maxBarH, 2, maxBarH);
        const bx = topBox.x + plotPadL + idx * colW + (colW - barW) * 0.5;
        const isSel = pt.patchSize === p.patchSize;

        ctx.fillStyle = isSel ? PALETTE.orange : "rgba(42, 120, 214, 0.45)";
        ctx.fillRect(bx, baseBarY - bh, barW, bh);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = rLayout.isCompact ? "8.5px monospace" : "9.5px monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`p=${pt.patchSize}`, bx + barW * 0.5, topBox.y + topBox.h - 4);
        ctx.fillText(`${gflops >= 100 ? gflops.toFixed(0) : gflops.toFixed(1)}G`, bx + barW * 0.5, Math.max(topBox.y + 25, baseBarY - bh - 3));
      });
      ctx.textAlign = "left";
      ctx.restore();

      // Right Bottom: Quality vs NFE Curve with draggable NFE handle
      const botBox = rLayout.botBox;
      const np = rLayout.nfePlot;
      ctx.fillStyle = "#fafbfc";
      ctx.strokeStyle = PALETTE.line;
      ctx.fillRect(botBox.x, botBox.y, botBox.w, botBox.h);
      ctx.strokeRect(botBox.x, botBox.y, botBox.w, botBox.h);

      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.font = rLayout.isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(rLayout.isCompact ? "Quality vs NFE" : "DiT Quality Score vs NFE Budget", botBox.x + 8, botBox.y + 12);

      drawPillLabel(ctx, `NFE = ${p.nfeSteps}`, botBox.x + botBox.w - 6, botBox.y + 10, {
        align: "right",
        color: PALETTE.blue,
        border: PALETTE.blue + "66",
        bg: "#ffffff",
        font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
        padX: 6,
        padY: 2,
        bounds: botBox
      });

      const curve = dit.qualityCurveByNfe.filter((pt) => pt.nfe <= 40);
      if (curve.length > 1) {
        const toX = (nfe: number) => np.x0 + ((clamp(nfe, 2, 40) - 2) / 38) * Math.max(10, np.x1 - np.x0);
        const toY = (q: number) => np.y1 - clamp((q - 0.25) / 0.7, 0, 1) * Math.max(8, np.y1 - np.y0);

        ctx.save();
        ctx.beginPath();
        ctx.rect(botBox.x + 2, np.y0 - 2, botBox.w - 4, Math.max(8, np.axisY - np.y0 + 4));
        ctx.clip();

        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.beginPath();
        curve.forEach((pt, idx) => {
          const x = toX(pt.nfe);
          const y = toY(pt.qualityScore);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        const curX = toX(p.nfeSteps);
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(curX, np.y0);
        ctx.lineTo(curX, np.axisY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(np.x0, np.axisY);
        ctx.lineTo(np.x1, np.axisY);
        ctx.stroke();
      }
    }

    ctx.restore();

    const handles = labD3ScoreSdeCfgRectified.getHandles
      ? labD3ScoreSdeCfgRectified.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: p.view === "dit" ? PALETTE.blue : PALETTE.orange,
        bounds: panels.right
      });
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const p = state.sim;
    const rLayout = getD3RightLayout(safe);
    if (p.view === "dit") {
      const np = rLayout.nfePlot;
      const curX = np.x0 + ((clamp(p.nfeSteps, 2, 40) - 2) / 38) * Math.max(10, np.x1 - np.x0);
      return [
        {
          id: "nfeHandle",
          x: clamp(curX, np.x0, np.x1),
          y: np.axisY,
          radius: rLayout.isCompact ? 7 : 9,
          label: rLayout.isCompact ? undefined : `NFE=${p.nfeSteps}`
        }
      ];
    }

    const sp = rLayout.snrPlot;
    const curX = sp.x0 + ((clamp(p.timeT, 0.08, 0.92) - 0.08) / 0.84) * Math.max(10, sp.x1 - sp.x0);
    return [
      {
        id: "timeHandle",
        x: clamp(curX, sp.x0, sp.x1),
        y: sp.axisY,
        radius: rLayout.isCompact ? 7 : 9,
        label: rLayout.isCompact ? undefined : `t=${p.timeT.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pctx: PointerCtx, sim: LabD3Sim) => {
    const rLayout = getD3RightLayout(pctx.safe);
    if (handleId === "timeHandle") {
      const sp = rLayout.snrPlot;
      const frac = clamp((pctx.x - sp.x0) / Math.max(1, sp.x1 - sp.x0), 0, 1);
      const nextT = Number((0.08 + Math.round((frac * 0.84) / 0.02) * 0.02).toFixed(2));
      sim.timeT = clamp(nextT, 0.08, 0.92);
      sim.lastParamsKey = buildParamsKey({
        view: sim.view,
        sampler: sim.sampler,
        nfeSteps: sim.nfeSteps,
        cfgScale: sim.cfgScale,
        timeT: sim.timeT,
        targetClass: sim.targetClass,
        patchSize: sim.patchSize
      });
      pctx.setParam?.("timeT", sim.timeT);
    } else if (handleId === "nfeHandle") {
      const np = rLayout.nfePlot;
      const frac = clamp((pctx.x - np.x0) / Math.max(1, np.x1 - np.x0), 0, 1);
      const nextNfe = clamp(Math.round(2 + frac * 38), 2, 40);
      sim.nfeSteps = nextNfe;
      sim.lastParamsKey = buildParamsKey({
        view: sim.view,
        sampler: sim.sampler,
        nfeSteps: sim.nfeSteps,
        cfgScale: sim.cfgScale,
        timeT: sim.timeT,
        targetClass: sim.targetClass,
        patchSize: sim.patchSize
      });
      pctx.setParam?.("nfeSteps", sim.nfeSteps);
    }
  },

  getHud: (sim: LabD3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "dit") {
      const dit = computeDitPatchScaling({
        imageRes: DIT_IMAGE_RES,
        patchSize: sim.patchSize,
        modelDim: DIT_MODEL_DIM,
        numLayers: DIT_NUM_LAYERS,
        nfe: sim.nfeSteps
      });
      const gflops = dit.totalFlops / 1e9;
      return [
        { label: "Tokens", value: String(dit.tokens), tone: "blue" },
        { label: "Attn Share", value: `${(dit.attnShare * 100).toFixed(1)}%`, tone: "purple" },
        { label: "Total GFLOPs", value: gflops >= 100 ? gflops.toFixed(0) : gflops.toFixed(1), tone: "orange" },
        { label: "Quality Score", value: dit.qualityScore.toFixed(2), tone: "green" }
      ];
    }

    const res = computeScoreSdeVsOdeVsRf({
      sampler: sim.sampler,
      nfeSteps: sim.nfeSteps,
      cfgScale: sim.cfgScale,
      timeT: sim.timeT,
      targetClass: sim.targetClass
    });
    const samplerLabel =
      sim.sampler === "pf_ode"
        ? "PF-ODE"
        : sim.sampler === "sde"
          ? "Score SDE"
          : "Rectified";

    return [
      { label: "Sampler", value: samplerLabel, tone: "blue" },
      { label: "NFE", value: String(sim.nfeSteps), tone: "ink" },
      { label: "Curvature", value: res.meanCurvature.toFixed(2), tone: "purple" },
      { label: "Hit Rate", value: `${Math.round(res.targetModeHitRate * 100)}%`, tone: "orange" }
    ];
  }
};
