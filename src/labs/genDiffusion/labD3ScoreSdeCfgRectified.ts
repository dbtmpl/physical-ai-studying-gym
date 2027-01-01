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
    id: "intro-0-overview",
    kicker: "Big Picture",
    title: "Overview: Score SDE & Rectified Flow",
    body: "How do modern image, video, and robotics generators turn pure random static into crisp, realistic structure? In this lab, you will explore the core math of continuous-time diffusion: score vector fields, deterministic Probability Flow ODEs, Classifier-Free Guidance, straight-chord Rectified Flows, and Diffusion Transformer (DiT) compute scaling. We care because these exact mechanisms power state-of-the-art visual synthesis and real-time visuomotor robot policies.",
    callout: "Explore score-based SDEs, probability flow ODEs, classifier-free guidance, rectified flow straight trajectories, and DiT patch scaling.",
    camera: { scale: 1.03 }
  },
  {
    id: "intro-1",
    kicker: "Forward Noising & Score",
    title: "Score Vector Fields & Diffusion Unblurring",
    body: "Picture rewinding a drop of ink dissolving in water one tiny frame at a time until the crisp drop reappears. **Diffusion models** work the same way over time $t \\in [0, 1]$: clean samples sit inside blue cluster $c_0$ and orange cluster $c_1$ at $t = 0$, while Gaussian static buries both by $t = 1$. Instead of fitting a density directly (which hits the intractable partition function $Z_t$ from [Lab D.1](#lab=mcmc-gibbs-hmc-ebm-langevin)), the network learns the **score vector field** $\\nabla_x \\log p_t(x)$, grey arrows pointing uphill toward denser regions.\n\nLook at both panels right now. On the left, grey score arrows guide blue and orange reverse paths back toward $c_0$ and $c_1$. On the right, the top curve plots **Signal-to-Noise Ratio (SNR)** in **decibels (dB)** falling as $t$ grows, while bottom gauges track blue `Curvature` (arc length over chord length, `1.00` for a straight line) and orange `Target Hit Rate`. Next, we link the score to clean denoising and smooth deterministic paths.",
    callout: "With CFG Scale at 0, unguided trajectories split across both modes c0 and c1 because no class label steers them.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 0, timeT: 0.65, targetClass: 0 }
  },
  {
    id: "intro-2",
    kicker: "Tweedie & PF ODE",
    title: "Tweedie's Formula & Probability Flow ODEs",
    body: "Slide 1 showed grey score arrows guiding noisy particles back to data, yet true $p_t(x)$ is unknown. Here is the remarkable bridge: under Gaussian noising of clean $x_0$ into $x_t$, the score points directly along $\\mathbb{E}[x_0 \\mid x_t] - x_t$, straight toward the best clean denoiser. This identity is **Tweedie's formula**, proving that learning the score is mathematically identical to training a minimum-MSE denoiser.\n\nNow ask why Slide 1's trajectories zig-zagged wildly (`Curvature = 6.51`). A reverse **Score SDE** adds random **Brownian thermal kicks** at every step. Using the **Fokker-Planck equation**, which tracks how ensemble density $p_t(x)$ spreads over time, we can delete those random kicks and cut the score drift coefficient in half.\n\nThat gives a smooth, deterministic **Probability Flow ODE (PF ODE)**. Remarkably, it keeps the exact same time marginals $p_t(x)$, drops `Curvature` down to `1.10`, and unlocks exact likelihood evaluation just like normalizing flows in [Lab D.2](#lab=vae-hierarchical-iwae-flow-priors). Next, we steer paths onto one chosen class.",
    callout: "Smooth deterministic ODE trajectories preserve exact time marginals and enable invertible likelihood evaluation.",
    manimVideo: {
      src: "manim/labD3_pf_ode_spacetime_3d.mp4",
      caption: "Halving score drift while removing Brownian kicks untangles jagged Score-SDE paths into smooth Probability Flow ODE streamlines through the exact same time-marginal densities."
    },
    presetPatch: { view: "sampler", sampler: "pf_ode", nfeSteps: 16, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-3",
    kicker: "Conditional Steering",
    title: "Classifier-Free Guidance (CFG)",
    body: "Slides 1 and 2 sampled the whole two-mode mixture, yet a text prompt or robot command asks for one specific mode, like orange cluster $c_1$. The naive fix trains a separate noisy-image classifier to steer particles, which is brittle and expensive.\n\nInstead, we randomly drop class labels during training so one score network learns both the unconditional score $s_{\\mathrm{uncond}}$ and the conditional score $s_{\\mathrm{cond}}$. Subtracting them, $s_{\\mathrm{cond}} - s_{\\mathrm{uncond}}$, cancels shared background drift and isolates the pure class-steering direction.\n\nAt sampling time, **Classifier-Free Guidance (CFG)** extrapolates along that difference: $\\tilde{s} = s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$. Let's gut-check `CFG Scale` ($1 + w$): `0` ignores the class completely, `1` gives plain conditional sampling, and `4.0` extrapolates strongly. On screen, strong guidance bends every path into orange $c_1$ (`Target Hit Rate = 100%`), trading sample diversity for sharp obedience. Next, we slash inference cost by straightening paths.",
    callout: "CFG amplifies conditional score differences to concentrate samples on the chosen target mode without an external classifier.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 4.0, timeT: 0.4, targetClass: 1 }
  },
  {
    id: "intro-4",
    kicker: "Straight Transport",
    title: "Rectified Flows & Few-Step Sampling",
    body: "Even with smooth PF ODEs (Slide 2) and CFG steering (Slide 3), classic diffusion stays slow at test time. Every solver step calls the full neural network once, counted in **Number of Function Evaluations (NFE)**. When paths curve sharply, coarse Euler jumps overshoot bends (a solver discretization artifact), forcing `50` to `1,000` NFE.\n\nHow do we cure path curvature at its root? Connect noise $x_0$ to data $x_1$ with straight chords, $x_t = (1 - t)x_0 + t x_1$, and train velocity network $v_\\theta(x_t, t)$ to predict the constant chord vector $x_1 - x_0$. This straight-line training objective is **Rectified Flow** (or **Flow Matching**, [Lab 0.2](#lab=flow-matching-vs-mse)).\n\nBecause constant velocity never bends, even giant Euler jumps stay dead-on target. On screen right now, `Curvature` pins at `1.00` (arc length equals chord length) and trajectories hit blue $c_0$ at `100%` in just `8` NFE. Next, we inspect the neural backbone running inside each NFE step.",
    callout: "Unit curvature means arc length equals chord length, making coarse few-step Euler integration accurate.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 8, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-5",
    kicker: "Architecture & Compute",
    title: "DiT Patch Scaling & Compute Pareto",
    body: "Slide 4 showed how straight Rectified Flows slash NFE count, yet total latency equals `NFE` times one forward pass of the neural backbone. Modern generators swap convolutional U-Nets for a **Diffusion Transformer (DiT)** using **patchification**: slicing an $H \\times H$ latent grid ($64 \\times 64$ here) into $p \\times p$ square tiles yields $T = (H/p)^2$ spatial tokens.\n\nBecause Transformer self-attention compares every pair of tokens, attention compute grows quadratically as $\\mathcal{O}(T^2)$. Do a quick scaling check: halving patch width $p$ from `4x4` (`256` tokens) to `2x2` (`1024` tokens) quadruples $T$ and multiplies self-attention FLOPs by `16x`!\n\nOn the left, the checkered grid visualizes patch tokenization and activation memory (`Mem` MiB). On the right, log-scaled GFLOPs bars trace the compute-quality **Pareto frontier** (where higher quality costs more compute) above the green `Quality Score` vs `NFE` curve. Next, you take the controls.",
    callout: "Few-step Rectified Flow samplers make fine DiT patches affordable within tight real-time latency budgets.",
    presetPatch: { view: "dit", patchSize: "4", nfeSteps: 12 }
  }
];

const STEPS: LabStep<LabD3Sim>[] = [
  {
    id: "step-1",
    title: "Score Vector Fields & Tweedie's Formula",
    body: "Slide 2 showed that **Tweedie's formula** links the score vector field $\\nabla_x \\log p_t(x_t)$ directly to the Bayes-optimal clean denoiser $\\mathbb{E}[x_0 \\mid x_t]$. On screen, the baseline currently runs **Rectified Flow** (`12` NFE, $t = 0.5$), showing crisp straight tracks (`Curvature = 1.00`, `Hit Rate = 100%`) beside the cosine Variance-Preserving (VP) **SNR curve** in decibels.\n\nSeeing these clean linear tracks, a student conjectures that *every* continuous-time reverse diffusion process carries noise along straight lines with unit curvature at all noise times $t$.\n\nTest that conjecture by inspecting the stochastic score-based reverse process and exploring how both the score field and trajectory curvature behave across high- and low-SNR times.",
    tryPrompt: "Test the claim that reverse diffusion always follows straight unit-curvature paths by exploring the stochastic score-based reverse dynamics across noise times.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 12, cfgScale: 1.0, timeT: 0.5, targetClass: 0 },
    whyExplanation: "You just refuted the straight-line assumption for score-based diffusion. In the reverse Score SDE, particles follow the curved Gaussian-mixture score $\\nabla_x \\log p_t(x_t)$ while absorbing random Brownian kicks on every step, lifting `Curvature` from `1.00` to `5.37`.\n\nSweeping $t$ along the SNR curve shows Tweedie's vector field shifting from broad gentle pulls in heavy static to tight local basins around $c_0$ and $c_1$. The honest tradeoff is that stochastic churn can wash out small score errors at high NFE at the cost of jagged paths.",
    takeaway: "Score vectors point uphill from noisy states toward the clean posterior mean, while stochastic SDE noise bends paths sharply.",
    visibleControls: ["sampler", "timeT"],
    visibleLayers: ["vectorField"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Observe curved Tweedie score dynamics and Brownian path curvature in the stochastic reverse diffusion regime.",
      hint: "Which reverse dynamics combines the score drift $\\nabla_x \\log p_t(x)$ with random Brownian thermal noise $g(t)\\,d\\bar{W}_t$?",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "sde"
    },
    microCheck: {
      question: "Under Gaussian forward noising $x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\epsilon$, Tweedie's formula gives $\\nabla_{x_t} \\log p(x_t \\mid x_0) = -\\epsilon / \\sqrt{1 - \\bar{\\alpha}_t}$. Why do diffusion models usually predict normalized noise $\\epsilon$ (or clean $x_0$) instead of regressing raw score vectors directly?",
      options: [
        "Because raw score vectors always equal zero whenever $t < 0.5$.",
        "Because the factor $1 / \\sqrt{1 - \\bar{\\alpha}_t}$ explodes toward infinity as $t \\to 0$ (high SNR), making direct raw-score regression numerically ill-conditioned across noise levels.",
        "Because predicting $\\epsilon$ eliminates the need for a forward noising schedule.",
        "Because Tweedie's formula only holds for deterministic ODEs, not stochastic SDEs."
      ],
      correctIndex: 1,
      hint: "What happens to the denominator $\\sqrt{1 - \\bar{\\alpha}_t}$ in $-\\epsilon / \\sqrt{1 - \\bar{\\alpha}_t}$ as $t \\to 0$ and $\\bar{\\alpha}_t \\to 1$?",
      explanation: "As $t \\to 0$, $1 - \\bar{\\alpha}_t \\to 0$, so the raw score magnitude diverges as $(1 - \\bar{\\alpha}_t)^{-1/2}$. Parameterizing the network to predict unit-variance noise $\\epsilon$ (or $v$-prediction) keeps regression targets well-scaled across all SNR levels."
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
    body: "Step 1 showed how stochastic score paths wander across a two-mode mixture. Now imagine a user or robot policy requesting orange cluster `Class 1` ($c_1$) specifically. At the live baseline (`Score SDE`, `Target Class = Class 1`, `CFG Scale = 0`), trajectories follow only the unconditional score $s_{\\mathrm{uncond}}$, splitting across $c_0$ and $c_1$ so `Target Hit Rate` stalls at `38%`.\n\nAn engineer argues that plain conditional sampling (`CFG Scale = 1.0`, meaning $w = 0$) is already Bayes-optimal for steering stochastic diffusion onto `Class 1`. They claim extrapolating further along $s_{\\mathrm{cond}} - s_{\\mathrm{uncond}}$ should add little extra adherence.\n\nTest that claim on the live mixture and reach the strong-guidance regime where trajectories abandon blue $c_0$ and converge decisively onto orange $c_1$.",
    tryPrompt: "Test whether plain conditional sampling suffices under stochastic noise, and reach the strong-guidance regime where trajectories lock decisively onto orange mode c1.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 0, timeT: 0.45, targetClass: 1 },
    bridgePages: [
      {
        id: "bridge-2",
        kicker: "Conditional Steering",
        title: "Extrapolating Without an External Classifier",
        body: "Earlier guided diffusion pipelines needed a fragile external classifier trained on noisy images just to nudge trajectories toward a requested class. **Classifier-Free Guidance (CFG)** drops that extra model by randomly hiding class labels during training, teaching one score network both $s_{\\mathrm{uncond}}$ and $s_{\\mathrm{cond}}$.\n\nSubtracting $s_{\\mathrm{uncond}}$ cancels shared background structure, leaving a pure class-steering vector scaled by guidance weight $w$. Extrapolating strongly along that difference locks samples onto the target mode, though extreme weights can oversaturate textures or shrink diversity in real generators. Next, test strong guidance live on cluster $c_1$.",
        callout: "Target Hit Rate climbs from 38% to 100% as guidance extrapolates farther along the class-conditional direction."
      }
    ],
    whyExplanation: "You just tested Bayes-optimal conditional sampling against CFG extrapolation directly. Under finite NFE and Brownian kicks, plain conditional sampling (`1 + w = 1.0`) still lets particles drift toward rival cluster $c_0$.\n\nExtrapolating along $s_{\\mathrm{cond}} - s_{\\mathrm{uncond}} = p_t(c_0 \\mid x)(s_1 - s_0)$ adds a strong push away from $c_0$, tilting the implicit distribution toward $p(x)p(c \\mid x)^w$ and driving `Hit Rate` to `100%`. The honest systems tradeoff is paying `2x` forward passes per NFE (before distillation) and risking reduced diversity or oversaturation at extreme weights.",
    takeaway: "Strong Classifier-Free Guidance sharpens target-mode adherence by extrapolating along the conditional-minus-unconditional score difference.",
    visibleControls: ["cfgScale", "targetClass"],
    visibleLayers: ["conditioning"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Reach the strong Classifier-Free Guidance regime where trajectories lock decisively onto orange mode c1.",
      hint: "In $\\tilde{s} = s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$, how does the repulsive drift away from rival cluster $c_0$ change when the multiplier moves well above plain conditional `1.0`?",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.cfgScale >= 3.0
    },
    microCheck: {
      question: "A generative artist raises Classifier-Free Guidance weight $w$ from moderate values to an extreme value ($w = 15$) on an image generator. What mathematical effect explains the resulting failure mode?",
      options: [
        "The model reverts toward unconditional sampling because the $-w s_t(x)$ term dominates.",
        "Every sampling trajectory straightens to unit curvature (`1.00`), losing high-frequency texture.",
        "CFG sharpens the implicit density toward $p(x)p(c \\mid x)^w$, concentrating samples tightly onto narrow prototypical mode centers at the cost of diversity and oversaturated artifacts.",
        "The sampler drops the unconditional forward pass, halving NFE compute while introducing noise."
      ],
      correctIndex: 2,
      hint: "What happens to the width, tails, and diversity of the implicit tilted distribution $p(x)p(c \\mid x)^w$ when $w = 15$?",
      explanation: "Because $s_t(x \\mid c) - s_t(x) = \\nabla_x \\log p_t(c \\mid x)$, large $w$ exponentially sharpens class likelihood into $p(x)p(c \\mid x)^w$, collapsing sample diversity and pushing activations into oversaturated extremes."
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
    body: "Steps 1 and 2 ran the reverse **Score SDE**, where Brownian kicks push path `Curvature` up to `4.46` at `16` NFE on screen (`Hit Rate = 100%`). While random kicks can damp small score errors, they break determinism: identical starting noise produces different outputs, blocking exact likelihood calculation and reproducible latent editing.\n\nA researcher argues that erasing Brownian noise from a reverse diffusion process must distort the intermediate marginal densities $p_t(x)$ unless the entire score network is retrained from scratch.\n\nFalsify that claim by locating the deterministic marginal-preserving dynamics that untangles Brownian zig-zags using the exact same score field.",
    tryPrompt: "Falsify the claim that deterministic sampling requires retraining by finding the marginal-preserving deterministic flow and inspecting its Curvature gauge.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 16, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-3",
        kicker: "Deterministic Transport",
        title: "Matching Marginals Without Random Walk Jitter",
        body: "At first glance, deleting random Brownian kicks from a stochastic differential equation sounds like it should change the final distribution completely. The **Fokker-Planck equation** reveals why it does not: random outward diffusion acts mathematically like an extra drift proportional to $\\frac{1}{2}g(t)^2 \\nabla_x \\log p_t(x)$.\n\nHalving the score drift factor therefore cancels the removed Brownian noise identically, keeping every time-slice marginal $p_t(x)$ unchanged. Individual paths stop zig-zagging and become smooth, invertible curves that allow exact likelihood evaluation via change of variables. Next, put that deterministic equivalence to the test.",
        callout: "Tangled Score SDE Curvature (4.46) drops to smooth deterministic PF ODE Curvature (1.12) at identical NFE."
      }
    ],
    whyExplanation: "You just verified Fokker-Planck equivalence on the exact same score field with zero retraining. Rewriting the diffusion Laplacian $\\frac{1}{2}g(t)^2 \\Delta p_t$ as $\\nabla \\cdot (\\frac{1}{2}g(t)^2 p_t \\nabla \\log p_t)$ proves that dropping Brownian kicks and halving the score drift yields a deterministic **Probability Flow ODE** with identical marginals $p_t(x)$.\n\n`Curvature` drops from `4.46` to `1.12` while holding `Hit Rate = 100%` and unlocking exact change-of-variables likelihoods. The honest tradeoff is that deterministic ODEs cannot rely on Langevin noise to correct imperfect score networks at high NFE.",
    takeaway: "Probability Flow ODEs remove stochastic jitter while preserving exact marginal distributions and continuous invertibility.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["odeSde"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Enter the deterministic marginal-preserving diffusion regime to eliminate Brownian path zig-zags.",
      hint: "By the Fokker-Planck equation, which deterministic flow keeps the exact same marginals $p_t(x)$ as the Score SDE while cutting the score drift coefficient in half?",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "pf_ode"
    },
    microCheck: {
      question: "Suppose an engineer deletes Brownian noise $g(t)\\,d\\bar{W}_t$ from the reverse Score SDE $dx = [f - g(t)^2 \\nabla_x \\log p_t]\\,dt + g(t)\\,d\\bar{W}_t$, but forgets to halve the score drift from $g(t)^2$ to $\\frac{1}{2}g(t)^2$. What happens to the generated distribution?",
      options: [
        "The drift pulls trajectories twice as aggressively toward density peaks without outward Brownian spreading, over-concentrating the marginals and collapsing sample variance.",
        "The marginals $p_t(x)$ remain mathematically identical because the score factor cancels.",
        "All trajectories reverse direction and diverge outward toward infinite variance.",
        "The ODE turns into a straight-chord Rectified Flow with unit curvature."
      ],
      correctIndex: 0,
      hint: "In the Fokker-Planck PDE, Brownian diffusion spreads mass outward by $\\frac{1}{2}g(t)^2 \\Delta p_t$; what happens if you remove that outward spreading while keeping the full inward $g(t)^2$ score pull?",
      explanation: "Half of the reverse SDE's $g(t)^2 \\nabla \\log p_t$ inward pull exists specifically to counteract outward Brownian diffusion. Deleting Brownian noise without halving the score pull leaves excessive inward drift that over-sharpens modes and breaks marginal equivalence."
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
    body: "Step 3 removed Brownian jitter using the PF ODE, yet curved diffusion arcs still force many solver evaluations (**NFE**) to avoid Euler overshoot (a solver discretization artifact). On screen, **Rectified Flow** starts at `10` NFE with `Curvature = 1.00` and `Target Hit Rate = 100%` onto blue cluster $c_0$.\n\nA robotics engineer who previously tuned curved diffusion policies (like those in [Lab 5.2](#lab=vlm-to-flow-vla-rtc)) raises a warning. They predict that shrinking the evaluation budget into single-digit few-step territory will cause coarse Euler jumps to overshoot $c_0$ and crash `Target Hit Rate`.\n\nTest that warning under straight-chord transport by pushing into the ultra-low few-step regime while checking accuracy.",
    tryPrompt: "Test the coarse-Euler overshoot warning under straight-chord transport by pushing into the ultra-low few-step regime while checking Target Hit Rate.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 10, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-4",
        kicker: "Straight Chords",
        title: "Why Low Curvature Unlocks Few-Step Sampling",
        body: "When an ODE solver integrates along a curved track using Euler jumps, each straight step overshoots the bend by an error proportional to path curvature times step size squared. Classic curved diffusion schedules therefore needed `50` to `1000` **Number of Function Evaluations (NFE)** just to land cleanly on the data manifold.\n\n**Rectified Flow** (connected directly to Flow Matching in [Lab 0.2](#lab=flow-matching-vs-mse)) regresses a velocity network onto straight chords $x_1 - x_0$ so tangent vectors stay nearly constant along each particle's trip. When `Curvature` hits `1.00`, arc length equals chord length and giant Euler hops stay accurate in just a handful of steps. Next, test how aggressively you can cut NFE without losing accuracy.",
        callout: "Curvature = 1.00 means trajectories follow the shortest straight line straight into the target mode."
      }
    ],
    whyExplanation: "You just falsified the coarse-Euler warning for straightened flows. Local Euler truncation error scales with path curvature times $(\\Delta t)^2$, so when Rectified Flow learns constant chord velocities (`Curvature = 1.00`), even giant single-digit NFE hops (`<= 6` steps) land dead-on blue $c_0$ with `100%` `Target Hit Rate`.\n\nThe honest real-world nuance is that on complex multimodal data, intersecting random $(x_0, x_1)$ chords still induce slight marginal bends, motivating one round of reflow or Mean Flow distillation for `1`- to `2`-step generation.",
    takeaway: "Rectified flows straighten transport trajectories so coarse few-step Euler integration stays accurate.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["rectifiedFlow"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Test Rectified Flow in the ultra-low few-step regime while keeping straight trajectories on target c0.",
      hint: "When velocity stays nearly constant along straight chords (`Curvature = 1.00`), how does coarse Euler truncation error behave as the NFE budget drops into single-digit steps?",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "rectified" && sim.nfeSteps <= 6
    },
    microCheck: {
      question: "A 50 Hz humanoid robot controller allows at most `5` neural network evaluations (NFE) per control cycle. Why does Rectified Flow beat a standard curved Score SDE under this strict `5`-NFE budget, and why can even 1-Rectified Flow still exhibit slight bends on complex data?",
      options: [
        "Rectified Flow avoids Euler integration completely by storing trajectories in a lookup table.",
        "Rectified Flow adds stronger Brownian noise to cancel coarse discretization drift.",
        "Rectified Flow sets CFG weight to infinity so particles teleport in one step.",
        "Straightened chords minimize Euler truncation error across large steps, while any residual bend comes from averaging intersecting $(x_0, x_1)$ chords at crossing points (cured by reflow)."
      ],
      correctIndex: 3,
      hint: "Why does constant velocity make coarse Euler steps exact, and what happens to $\\mathbb{E}[x_1 - x_0 \\mid x_t]$ where two random straight chords intersect?",
      explanation: "Euler integration is exact on straight constant-velocity chords, letting Rectified Flow stay accurate at `5` NFE. Where random $(x_0, x_1)$ segments intersect, the conditional expectation averages velocities and bends slightly, which reflow straightening eliminates."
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
    body: "Step 4 showed how straight flows slash NFE count, yet total latency equals `NFE` multiplied by the per-step cost of the neural backbone. A **Diffusion Transformer (DiT)** tiles a $64 \\times 64$ latent grid into $p \\times p$ patches, producing $T = (64/p)^2$ spatial tokens processed by $\\mathcal{O}(T^2)$ self-attention and $\\mathcal{O}(T)$ feed-forward MLPs.\n\nA systems engineer argues that shrinking patch width $p$ from coarse `8x8` down to fine `2x2` should raise compute modestly, roughly proportional to the `4x` drop in patch width, keeping fine tokenization cheap even at `24` NFE.\n\nFalsify that assumption inside the DiT architecture view by inspecting the finest spatial patch regime and comparing `Attn Share` and `Total GFLOPs`.",
    tryPrompt: "Falsify the linear-scaling assumption inside the DiT Scaling view by probing the finest spatial tokenization regime and reading the attention share and GFLOPs surge.",
    presetPatch: { view: "sampler", patchSize: "8", nfeSteps: 24 },
    bridgePages: [
      {
        id: "bridge-5",
        kicker: "Architecture & Compute",
        title: "Pairing Fine DiT Patches with Few-Step Flows",
        body: "Total generation cost equals `NFE` multiplied by the per-step cost of the **DiT** Transformer backbone, carving a clear compute-quality **Pareto frontier**. Choosing smaller spatial patches $p$ preserves finer detail and lifts the `Quality Score` curve, yet quadratic $\\mathcal{O}(T^2)$ self-attention makes fine tokenization surge in both `Attn Share` and activation memory (`Mem` MiB).\n\nFor example, jumping from coarse `p=8` (`64` tokens, `267` GFLOPs at `24` NFE) to fine `p=2` (`1024` tokens, `5106` GFLOPs) multiplies compute nearly twentyfold. That steep cliff explains why frontier systems pair fine-patch DiT backbones with few-step Rectified Flows from Step 4. Next, test that scaling cliff directly inside the DiT view.",
        callout: "Compare fine vs coarse patch sizes on the log-scaled GFLOPs bars alongside the Quality Score vs NFE curve."
      }
    ],
    whyExplanation: "You just falsified the linear-scaling assumption inside a Diffusion Transformer. On a 2D $64 \\times 64$ grid, cutting patch width $p$ by `4x` (from `8x8` to `2x2`) raises token count $T = (H/p)^2$ by `16x` (from `64` to `1024`) and multiplies $\\mathcal{O}(T^2)$ self-attention FLOPs by `256x`.\n\nThat drives `Attn Share` to `18.2%` and pushes `Total GFLOPs` from `267` up to `5106` at `24` NFE. The honest systems tradeoff is pairing few-step Rectified Flows (`NFE <= 6`) with FlashAttention so fine `2x2` detail fits inside real-time latency budgets.",
    takeaway: "Halving DiT patch size quadruples token count and multiplies self-attention FLOPs by 16x, making low-NFE samplers essential.",
    visibleControls: ["view", "patchSize", "nfeSteps"],
    visibleLayers: ["ditScaling"],
    focusHandles: ["nfeHandle"],
    goal: {
      prompt: "Inspect the finest spatial tokenization regime inside DiT Scaling to expose the quadratic attention compute cliff.",
      hint: "Since a 2D grid has $T = (H/p)^2$ tokens and self-attention scales as $\\mathcal{O}(T^2)$, which workspace view and patch size pushes `Attn Share` and `Total GFLOPs` to their steepest extreme?",
      check: (sim: LabD3Sim) => sim.view === "dit" && sim.patchSize === 2
    },
    microCheck: {
      question: "An ML systems engineer shrinks a DiT backbone's spatial patch width $p$ from `8x8` to `4x4` on a fixed $64 \\times 64$ latent grid while keeping depth $L$ and hidden width $d$ constant. How do token count $T$ and self-attention FLOPs change?",
      options: [
        "Token count $T$ doubles (`2x`), and self-attention FLOPs quadruple (`4x`).",
        "Token count $T$ quadruples (`4x`, from `64` to `256`), and quadratic self-attention FLOPs jump by `16x`.",
        "Token count $T$ quadruples (`4x`), and self-attention FLOPs also quadruple (`4x`) linearly with $T$.",
        "Token count $T$ quadruples (`4x`), while self-attention FLOPs grow by `8x`."
      ],
      correctIndex: 1,
      hint: "If $p$ shrinks by half in $T = (H/p)^2$, by what factor do $T$ and $\\mathrm{FLOPs}_{\\mathrm{attn}} \\propto L T^2 d$ each multiply?",
      explanation: "Because a 2D grid yields $T = (H/p)^2$ tokens, halving $p$ multiplies $T$ by $2^2 = 4$ (`64` to `256`), which multiplies $\\mathcal{O}(T^2)$ self-attention compute by $4^2 = 16\\times$ (while MLP FLOPs grow `4x`)."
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
    title: "Denoising Score Matching Equivalence",
    question: "A student asks how a diffusion model trained with a simple squared-error denoising loss recovers the exact score $\\nabla_x \\log p_t(x)$ when the true smoothed density $p_t(x)$ is never given in closed form. Which identity resolves this?",
    options: [
      "Tweedie's formula and Vincent's denoising score matching identity prove that minimizing squared error to clean $x_0$ (or added noise $\\epsilon$) has the exact same unique minimizer as matching the intractable marginal score $\\nabla_x \\log p_t(x)$.",
      "Denoising MSE runs hidden MCMC chains during backpropagation to approximate the partition function $Z_t$.",
      "The loss matches only the mean of the dataset, relying on CFG at test time to invent the score field.",
      "Denoising MSE forces the Jacobian of the network to be block-triangular like RealNVP."
    ],
    correctIndex: 0,
    hint: "How does regressing onto the known conditional Gaussian score $-\\epsilon / \\sqrt{1 - \\bar{\\alpha}_t}$ under squared loss relate to matching the unknown marginal score $\\nabla_x \\log p_t(x)$?",
    explanation: "Vincent's denoising score matching identity shows that regressing onto the known conditional Gaussian score $-\\epsilon/\\sqrt{1-\\bar{\\alpha}_t}$ yields the exact same gradient and minimizer as matching the unknown marginal score $\\nabla_x \\log p_t(x)$."
  },
  {
    id: "quiz-2",
    title: "Probability Flow ODE Exact Likelihood",
    question: "You want to compute exact log-likelihood $\\log p_0(x_0)$ and perform deterministic image editing using a pretrained Score SDE model without retraining. Why does switching to the Probability Flow ODE unlock both capabilities?",
    options: [
      "The PF ODE injects double Brownian noise so every noise seed visits all possible data modes.",
      "Deleting Brownian diffusion and halving the score drift yields a smooth invertible ODE sharing the exact time marginals $p_t(x)$, enabling bijective noise inversion and continuous change-of-variables likelihoods.",
      "The PF ODE evaluates the score network only once at $t = 0$ to read off $p_0(x_0)$ directly.",
      "The PF ODE replaces the learned score field with straight linear chords $x_1 - x_0$."
    ],
    correctIndex: 1,
    hint: "What properties of a continuous normalizing flow $dx/dt = v_\\theta(x, t)$ let you invert $x_0 \\leftrightarrow x_1$ uniquely and integrate $\\nabla \\cdot v_\\theta$?",
    explanation: "By Fokker-Planck equivalence, the PF ODE preserves every marginal $p_t(x)$ while turning stochastic paths into a deterministic, invertible continuous flow whose log-likelihood integrates $\\operatorname{tr}(\\partial v_\\theta / \\partial x)$."
  },
  {
    id: "quiz-3",
    title: "Classifier-Free Guidance Implicit Classifier",
    question: "Why does the difference $s_t(x \\mid c) - s_t(x)$ inside Classifier-Free Guidance act like the gradient of an external noisy-image classifier $\\nabla_x \\log p_t(c \\mid x)$ without ever training a classifier?",
    options: [
      "Because $s_t(x)$ equals zero everywhere outside class $c$, leaving only the conditional score.",
      "Because random label dropout forces $p(c)$ to be a Gaussian density whose gradient equals $1$.",
      "By Bayes' rule, $\\log p_t(c \\mid x) = \\log p_t(x \\mid c) - \\log p_t(x) + \\log p(c)$, so taking $\\nabla_x$ cancels the constant $\\log p(c)$ identically.",
      "Because CFG evaluates the Hessian of the unconditional score to estimate class labels."
    ],
    correctIndex: 2,
    hint: "When you take the spatial gradient $\\nabla_x$ of Bayes' rule $\\log p_t(c \\mid x) = \\log p_t(x \\mid c) - \\log p_t(x) + \\log p(c)$, which term vanishes identically?",
    explanation: "Since the class prior $\\log p(c)$ does not depend on input $x$, its spatial gradient vanishes, leaving $\\nabla_x \\log p_t(c \\mid x) = \\nabla_x \\log p_t(x \\mid c) - \\nabla_x \\log p_t(x) = s_t(x \\mid c) - s_t(x)$."
  },
  {
    id: "quiz-4",
    title: "Few-Step Sampling and Curvature",
    question: "Under a tight `6`-NFE budget, Rectified Flow ([Lab 0.2](#lab=flow-matching-vs-mse)) hits `100%` target accuracy while a curved Score SDE degrades severely. What numerical reason explains this gap?",
    options: [
      "Rectified Flow uses an adaptive 50-step sub-solver hidden inside each NFE.",
      "Score SDEs cannot run with fewer than 50 NFE because their scores are undefined at large $\\Delta t$.",
      "Rectified Flow computes exact densities without solving any differential equation.",
      "Euler truncation error grows with trajectory curvature times $(\\Delta t)^2$, so straightening chords toward unit curvature (`1.00`) keeps coarse `6`-step Euler jumps accurate."
    ],
    correctIndex: 3,
    hint: "How does a straight first-order Euler step perform on a constant-velocity straight chord versus a strongly curved stochastic path?",
    explanation: "First-order Euler integration is exact on straight constant-velocity segments. Straightening transport trajectories drives curvature near `1.00`, suppressing discretization overshoot across coarse few-step jumps."
  },
  {
    id: "quiz-5",
    title: "DiT Compute-Quality Pareto",
    question: "A deployment team cuts DiT patch size from `4x4` to `2x2` (quadrupling tokens $T$ and multiplying self-attention FLOPs by `16x`), while switching from a `50`-step curved sampler to a `6`-step Rectified Flow. Why is this pairing a classic systems win?",
    options: [
      "Because cutting NFE reduces token count $T$ back down by `8x` inside each DiT layer.",
      "Because total compute factorizes as $\\mathrm{NFE} \\times \\mathrm{FLOPs}_{\\text{step}}(p)$: the `8.3x` NFE speedup pays for the steeper per-step cost of finer spatial tokens inside the latency budget.",
      "Because Rectified Flow disables self-attention layers and runs only feed-forward MLPs.",
      "Because finer `2x2` patches reduce activation memory quadratically."
    ],
    correctIndex: 1,
    hint: "Multiply per-step DiT FLOPs by total NFE count: how does cutting NFE from `50` to `6` offset finer spatial patches?",
    explanation: "Total inference cost equals $\\mathrm{NFE} \\times \\mathrm{FLOPs}_{\\text{step}}(p)$. Slashing NFE from `50` to `6` reclaims an `8.3x` speedup that funds finer `2x2` DiT spatial tokenization while staying on the compute-quality Pareto frontier."
  }
];

const DIVE_DEEPER: DiveDeeperItem[] = [
  {
    id: "dd-intro-1",
    slideIds: ["intro-0-overview", "intro-1"],
    title: "Variance-Preserving (VP) Forward SDE and Cosine SNR Schedules",
    category: "theory",
    markdown: "A Variance-Preserving forward diffusion process corrupts clean data $x_0$ via $dx = -\\frac{1}{2}\\beta(t)x\\,dt + \\sqrt{\\beta(t)}\\,dW_t$, yielding closed-form marginals $x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\epsilon$ with $\\epsilon \\sim \\mathcal{N}(0, I)$. Its log Signal-to-Noise Ratio $\\mathrm{SNR}(t) = \\bar{\\alpha}_t / (1 - \\bar{\\alpha}_t)$ (plotted in decibels as $10\\log_{10}\\mathrm{SNR}$) controls how fast detail dissolves. Cosine schedules prevent the sudden signal collapse near $t = 1$ suffered by linear schedules, allocating more capacity to mid-noise structure.",
    formula: "x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\epsilon, \\quad \\mathrm{SNR}_{\\mathrm{dB}}(t) = 10\\log_{10}\\!\\left(\\frac{\\bar{\\alpha}_t}{1 - \\bar{\\alpha}_t}\\right)",
    citations: ["ho2020", "song2021"]
  },
  {
    id: "dd-intro-2",
    slideId: "intro-2",
    title: "Anderson Reverse-Time SDE and Fokker-Planck Equivalence",
    category: "theory",
    markdown: "Anderson's theorem proves that reversing any forward Ito SDE $dx = f(x, t)\\,dt + g(t)\\,dW_t$ yields $dx = [f(x, t) - g(t)^2 \\nabla_x \\log p_t(x)]\\,dt + g(t)\\,d\\bar{W}_t$. Writing the Fokker-Planck PDE $\\partial_t p_t = -\\nabla \\cdot (f p_t) + \\frac{1}{2}g(t)^2 \\Delta p_t$ and rewriting $\\frac{1}{2}g(t)^2 \\Delta p_t = \\nabla \\cdot (\\frac{1}{2}g(t)^2 p_t \\nabla \\log p_t)$ yields a deterministic continuity equation driven by $v(x, t) = f(x, t) - \\frac{1}{2}g(t)^2 \\nabla_x \\log p_t(x)$ with identical marginals $p_t(x)$.",
    formula: "\\frac{\\partial p_t}{\\partial t} = -\\nabla \\cdot \\!\\left[ \\left(f(x, t) - \\frac{1}{2}g(t)^2 \\nabla_x \\log p_t(x)\\right) p_t(x) \\right]",
    citations: ["song2021"]
  },
  {
    id: "dd-intro-3",
    slideId: "intro-3",
    title: "Bayes' Rule Interpretation of Classifier-Free Guidance",
    category: "theory",
    markdown: "By Bayes' theorem, $\\log p_t(c \\mid x) = \\log p_t(x \\mid c) - \\log p_t(x) + \\log p(c)$. Taking the spatial gradient cancels $\\log p(c)$ identically, giving the implicit classifier score $\\nabla_x \\log p_t(c \\mid x) = s_t(x \\mid c) - s_t(x)$. Forming $\\tilde{s}_t = s_t(x \\mid c) + w(s_t(x \\mid c) - s_t(x))$ therefore approximates sampling from the sharpened tilted distribution $\\tilde{p}_t(x \\mid c) \\propto p_t(x \\mid c)\\,p_t(c \\mid x)^w$, trading sample entropy for high class fidelity at the cost of two network passes per NFE.",
    formula: "\\nabla_x \\log \\tilde{p}_t(x \\mid c) = \\nabla_x \\log p_t(x \\mid c) + w\\,\\nabla_x \\log p_t(c \\mid x)",
    citations: ["ho2020", "song2021"]
  },
  {
    id: "dd-intro-4",
    slideId: "intro-4",
    title: "Conditional Flow Matching and Reflow Straightening",
    category: "theory",
    markdown: "Conditional Flow Matching (Lipman et al., 2023) proves that regressing $v_\\theta(x_t, t)$ onto simple conditional linear paths $u_t(x_t \\mid x_0, x_1) = x_1 - x_0$ yields the exact same parameter gradient as matching the intractable marginal velocity field $v^*(x_t, t) = \\mathbb{E}[x_1 - x_0 \\mid x_t]$. Where paths from independent $(x_0, x_1)$ pairs cross, the conditional expectation averages intersecting velocities, leaving slight bends; one round of **reflow** re-pairs noise and ODE outputs to drive curvature even closer to `1.00`.",
    formula: "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{t, x_0, x_1}\\!\\left[ \\left\\| v_\\theta((1-t)x_0 + t x_1, t) - (x_1 - x_0) \\right\\|_2^2 \\right]",
    citations: ["lipman2023", "meanflow2025"]
  },
  {
    id: "dd-intro-5",
    slideId: "intro-5",
    title: "DiT Architecture, adaLN-Zero Conditioning, and Patch FLOPs",
    category: "architecture",
    markdown: "Peebles & Xie (2023) replaced multi-resolution U-Nets with isotropic Vision Transformers operating on VAE latent patches of size $p \\times p$. Timestep $t$ and class label $c$ modulate every block through **adaLN-Zero** (adaptive LayerNorm scale/shift initialized to zero so each block begins as an identity map). Per forward pass, attention costs roughly $4 L T^2 d$ FLOPs while feed-forward MLPs cost $24 L T d^2$, so shrinking $p$ pushes attention share sharply upward as $T = (H/p)^2$ grows.",
    formula: "\\mathrm{FLOPs}_{\\text{step}} \\approx L\\!\\left(4 T^2 d + 24 T d^2\\right), \\quad T = \\left(\\frac{H}{p}\\right)^2",
    citations: ["peebles2023dit", "snoek2026uvafomo"]
  },
  {
    id: "dd-step-1",
    slideId: "step-1",
    title: "Denoising Score Matching vs Explicit Score Matching",
    category: "theory",
    markdown: "Direct score matching requires the unknown data score $\\nabla_x \\log p_t(x_t)$ or an expensive Hessian trace. Vincent's denoising score matching identity shows that minimizing $\\mathbb{E}_{x_0, x_t}[\\|s_\\theta(x_t, t) - \\nabla_{x_t} \\log p(x_t \\mid x_0)\\|_2^2]$ has the identical minimizer $s^*(x_t, t) = \\nabla_{x_t} \\log p_t(x_t)$. Because the Gaussian perturbation kernel has known closed-form gradient $-\\epsilon / \\sqrt{1 - \\bar{\\alpha}_t}$, training reduces to predicting the injected noise $\\epsilon$ (or clean $x_0$ or velocity $v$).",
    formula: "\\nabla_{x_t} \\log p(x_t \\mid x_0) = -\\frac{x_t - \\sqrt{\\bar{\\alpha}_t}\\,x_0}{1 - \\bar{\\alpha}_t} = -\\frac{\\epsilon}{\\sqrt{1 - \\bar{\\alpha}_t}}",
    citations: ["ho2020", "song2021"]
  },
  {
    id: "dd-bridge-2",
    slideId: "bridge-2",
    title: "Guidance Interval, Dynamic Thresholding, and Conditioning Cost",
    category: "systems",
    markdown: "Standard CFG evaluates the score network twice per step (once conditional, once unconditional), doubling inference FLOPs unless batched together or distilled into a guidance-distilled student network. In practice, applying very strong CFG near $t \\approx 1$ (pure noise) causes early overshoot and washed-out diversity; modern systems use **guidance intervals** (turning CFG on only at mid-SNR times) or dynamic pixel thresholding to preserve both prompt alignment and visual variety.",
    formula: "\\mathrm{NFE}_{\\mathrm{CFG}} = 2 \\cdot \\mathrm{NFE}_{\\text{uncond}} \\quad \\text{(before guidance distillation)}",
    citations: ["ho2020", "snoek2026uvafomo"]
  },
  {
    id: "dd-step-2",
    slideId: "step-2",
    title: "CFG Score Extrapolation on Multimodal Gaussian Mixtures",
    category: "theory",
    markdown: "For a two-mode mixture $p_t(x) = \\frac{1}{2}p_t(x \\mid c_0) + \\frac{1}{2}p_t(x \\mid c_1)$, the unconditional score is the posterior-weighted average $w_0(x) s_t(x \\mid c_0) + w_1(x) s_t(x \\mid c_1)$. Subtracting $s_{\\mathrm{uncond}}$ from $s_t(x \\mid c_1)$ yields $w_0(x)(s_t(x \\mid c_1) - s_t(x \\mid c_0))$, a repulsive vector pushing points directly away from rival mode $c_0$ whenever $w_0(x)$ is nonzero. Scaling that vector by $1 + w \\ge 3$ guarantees particles cross the valley boundary cleanly into $c_1$.",
    formula: "s_t(x \\mid c_1) - s_{\\mathrm{uncond}}(x) = p_t(c_0 \\mid x)\\!\\left(s_t(x \\mid c_1) - s_t(x \\mid c_0)\\right)",
    citations: ["song2021"]
  },
  {
    id: "dd-bridge-3",
    slideId: "bridge-3",
    title: "Exact Likelihood Computation via the Instantaneous Change of Variables",
    category: "theory",
    markdown: "Because the Probability Flow ODE is a continuous normalizing flow $dx/dt = v_\\theta(x, t)$, integrating forward from clean $x_0$ to Gaussian noise $x_1$ computes exact log-likelihood via $\\log p_0(x_0) = \\log p_1(x_1) + \\int_0^1 \\nabla \\cdot v_\\theta(x_t, t)\\,dt$. In high dimensions, the exact divergence trace $\\operatorname{tr}(\\partial v_\\theta / \\partial x)$ is estimated unbiasedly in $\\mathcal{O}(1)$ vector-Jacobian products using the **Hutchinson trace estimator** $\\mathbb{E}_\\epsilon[\\epsilon^T J_v \\epsilon]$.",
    formula: "\\log p_0(x_0) = \\log p_1(x_1) + \\int_0^1 \\operatorname{tr}\\!\\left(\\frac{\\partial v_\\theta(x_t, t)}{\\partial x_t}\\right) dt",
    citations: ["song2021"]
  },
  {
    id: "dd-step-3",
    slideId: "step-3",
    title: "Stochastic Churn vs Deterministic ODE Solvers in Practice",
    category: "systems",
    markdown: "Why do practitioners still sometimes use stochastic SDE samplers (or Karras churn) when PF ODEs are smoother? If the learned score network $s_\\theta$ carries small approximation errors, a deterministic ODE integrates those errors irreversibly, whereas stochastic Langevin noise contracts small off-manifold errors back toward the true stationary distribution at high NFE. At low NFE (`10` to `25`), however, higher-order deterministic ODE solvers (Heun, DPM-Solver) vastly outperform Euler-Maruyama SDE steps.",
    formula: "x_{t-\\Delta t} = x_t - v_\\theta(x_t, t)\\,\\Delta t \\quad \\text{vs} \\quad x_t - \\left(f - g^2 s_\\theta\\right)\\Delta t + g\\sqrt{\\Delta t}\\,\\xi",
    citations: ["song2021", "gencfd2024"]
  },
  {
    id: "dd-bridge-4",
    slideId: "bridge-4",
    title: "Mean Flows, Consistency Models, and One-Step Distillation",
    category: "architecture",
    markdown: "Rectified Flow straightens average transport chords to cut NFE from hundreds down to `4` to `10` steps. To push all the way to `1` or `2` NFE steps without blur, **Mean Flows** (Geng et al., 2025) learn the time-averaged velocity $u(x_t, r, t) = \\frac{1}{t - r}\\int_r^t v(x_\\tau, \\tau)\\,d\\tau$ directly via a Jacobian-vector-product differential identity, collapsing an entire curved integral into one direct jump from noise to clean sample.",
    formula: "u(x_t, r, t) = v(x_t, t) - (t - r)\\frac{d}{dt}u(x_t, r, t)",
    citations: ["meanflow2025", "lipman2023"]
  },
  {
    id: "dd-step-4",
    slideId: "step-4",
    title: "Flow-Matching Action Policies and Real-Time Robotics Control",
    category: "systems",
    markdown: "In embodied robotics, **Diffusion Policy** (Chi et al., 2023) proved that multimodal generative action heads avoid averaging left-and-right obstacle paths, yet 50-step DDPM sampling was too slow for high-frequency control. Vision-Language-Action flow models like $\\pi_0$ and Real-Time Chunking ([Lab 5.2](#lab=vlm-to-flow-vla-rtc), [Lab 5.6](#lab=act-diffusion-policy-lineage)) adopt Rectified Flow / Flow Matching with `5` to `10` Euler steps to stream smooth multimodal motor trajectories inside tight millisecond control loops.",
    formula: "\\hat{a}_{k+1} = \\hat{a}_k + \\frac{1}{N_{\\mathrm{NFE}}}\\, v_\\theta(\\hat{a}_k, t_k, o_t), \\quad N_{\\mathrm{NFE}} \\le 10",
    citations: ["chi2023diffusion", "pi0_2024", "rtc2025"]
  },
  {
    id: "dd-bridge-5",
    slideId: "bridge-5",
    title: "Compute-Quality Scaling Laws in Diffusion Transformers",
    category: "systems",
    markdown: "Peebles & Xie demonstrated that DiT image quality (FID) improves predictably as a power law of total forward-pass GFLOPs, whether compute is invested in wider hidden dimension $d$, deeper layers $L$, or finer spatial patches $p$. However, finer patches carry a steep activation-memory penalty because attention maps store $\\mathcal{O}(B \\cdot H_{\\mathrm{heads}} \\cdot T^2)$ entries unless fused with FlashAttention, making latent VAE compression ($8\\times$ downsampling before patchification) mandatory at high resolution.",
    formula: "\\mathrm{Mem}_{\\mathrm{attn}} \\propto B \\cdot H_{\\mathrm{heads}} \\cdot T^2 \\quad \\text{(unfused)} \\;\\to\\; \\mathcal{O}(B \\cdot T \\cdot d) \\;\\text{(FlashAttention)}",
    citations: ["peebles2023dit", "snoek2026uvafomo"]
  },
  {
    id: "dd-step-5",
    slideId: "step-5",
    title: "Balancing Spatial Tokenization Against NFE Budgets in Deployment",
    category: "systems",
    markdown: "When deploying a DiT generator under a fixed GPU millisecond budget, total FLOPs factorizes as $\\mathrm{NFE} \\times \\mathrm{FLOPs}_{\\text{step}}(p)$. Halving $p$ from `4` to `2` raises per-step compute steeply (`~5.3x` total FLOPs and `16x` attention FLOPs here), which would blow any latency SLA under a 50-step SDE. Cutting NFE from `50` to `6` via Rectified Flow reclaims an `8.3x` speedup, paying for finer spatial tokens while staying on the optimal compute-quality Pareto frontier.",
    formula: "\\mathrm{Total\\ FLOPs} = \\mathrm{NFE} \\cdot \\left(4 L T^2 d + 24 L T d^2\\right)",
    citations: ["peebles2023dit", "meanflow2025", "snoek2026uvafomo"]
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
