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
    body: "Imagine watching a crisp drop of ink dissolve into a glass of water until only uniform gray remains, then trying to rewind the film one tiny frame at a time. **Diffusion models** generate data by reversing a gradual forward noising schedule across time $t \\in [0, 1]$: at $t = 0$ samples sit cleanly inside blue cluster $c_0$ and orange cluster $c_1$, while at $t = 1$ Gaussian static completely buries both clusters. Instead of guessing a clean sample in one risky leap, the neural network learns the **score vector field** $\\nabla_x \\log p_t(x)$, a map of grey arrows that always point uphill toward higher data density at noise level $t$.\n\nWhy do we need the score instead of directly fitting a probability density? As we saw in [Lab D.1](#lab=mcmc-gibbs-hmc-ebm-langevin), taking the spatial gradient $\\nabla_x \\log p_t(x)$ eliminates the intractable normalizing partition function $Z$ completely! On the left (top on mobile), grey arrows show the score field while blue and orange trajectories wander back from static toward $c_0$ and $c_1$. On the right (bottom on mobile), the top chart plots **Signal-to-Noise Ratio (SNR)** in **decibels (dB)**, a logarithmic loudness scale showing signal power fading as $t$ grows, above a draggable $t$ handle. Bottom gauges track blue `Curvature` (path length divided by straight chord length, where `1.00` is perfectly straight) and orange `Target Hit Rate`. Next, we see how the score connects directly to clean denoising and smooth deterministic paths.",
    callout: "With CFG Scale at 0, unguided trajectories split across both modes c0 and c1 because no class label steers them.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 0, timeT: 0.65, targetClass: 0 }
  },
  {
    id: "intro-2",
    kicker: "Tweedie & PF ODE",
    title: "Tweedie's Formula & Probability Flow ODEs",
    body: "Slide 1 showed grey score arrows guiding noisy particles back toward data clusters, yet it is not obvious how a neural network can learn $\\nabla_x \\log p_t(x)$ when true density $p_t(x)$ is unknown. **Tweedie's formula** unlocks this puzzle with a remarkable identity: when Gaussian noise corrupts clean data $x_0$ into noisy $x_t$, the score points directly along $\\mathbb{E}[x_0 \\mid x_t] - x_t$, toward the average clean point that could have produced $x_t$. Learning the score is therefore mathematically equivalent to training a simple minimum-error denoiser!\n\nWhy did the paths on Slide 1 look so jagged? A reverse **Score SDE** (Stochastic Differential Equation) adds random **Brownian thermal kicks** at every tiny step, creating zig-zags with high `Curvature` (`6.51`). Using the **Fokker-Planck equation**, which tracks how a cloud of particles spreads over time, we can delete those random kicks and cut the score drift in half to obtain the deterministic **Probability Flow ODE (PF ODE)**. Remarkably, this smooth ODE passes through the exact same marginal distributions $p_t(x)$ at every time $t$, drops `Curvature` from `6.51` down to `1.10`, and lets us evaluate exact likelihoods just like normalizing flows in [Lab D.2](#lab=vae-hierarchical-iwae-flow-priors). Next, we steer these paths onto one chosen class.",
    callout: "Smooth deterministic ODE trajectories preserve exact time marginals and enable invertible likelihood evaluation.",
    presetPatch: { view: "sampler", sampler: "pf_ode", nfeSteps: 16, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-3",
    kicker: "Conditional Steering",
    title: "Classifier-Free Guidance (CFG)",
    body: "Slides 1 and 2 generated valid points from the overall data distribution, yet a user typing a prompt or a robot following a command wants samples from one specific target mode, such as orange cluster $c_1$. Early diffusion systems trained a separate external classifier on noisy images to nudge particles toward the chosen label, which was brittle and expensive. **Classifier-Free Guidance (CFG)** eliminates that extra classifier with one elegant training trick: randomly drop the class label on a fraction of training batches so a single score network learns both the unconditional score $s_{\\mathrm{uncond}}$ and the conditional score $s_{\\mathrm{cond}}$.\n\nAt sampling time, subtracting $s_{\\mathrm{uncond}}$ from $s_{\\mathrm{cond}}$ cancels shared background drift and isolates the pure direction pointing toward the requested class. CFG then extrapolates along that difference: $\\tilde{s} = s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$, where our `CFG Scale` slider sets the multiplier $1 + w$ directly (`0` ignores the class, `1` uses plain conditional sampling, and `4.0` pulls aggressively). On screen, strong guidance bends every path cleanly into orange mode $c_1$, pushing `Target Hit Rate` to `100%`. Next, we tackle inference speed by straightening curved trajectories.",
    callout: "CFG amplifies conditional score differences to concentrate samples on the chosen target mode without an external classifier.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 4.0, timeT: 0.4, targetClass: 1 }
  },
  {
    id: "intro-4",
    kicker: "Straight Transport",
    title: "Rectified Flows & Few-Step Sampling",
    body: "Even with smooth PF ODE trajectories from Slide 2 and strong CFG steering from Slide 3, classic diffusion models are slow at test time. Every discrete solver step runs the full neural network once, so we measure inference speed by **Number of Function Evaluations (NFE)**. Whenever particle trajectories bend sharply around clusters, taking large Euler steps causes numerical overshoot (a solver discretization artifact), forcing 50 to 1,000 NFE steps.\n\n**Rectified Flow** (also known as **Flow Matching**, introduced in [Lab 0.2](#lab=flow-matching-vs-mse)) cures path curvature at its root. Instead of noisy curved diffusion schedules, it draws straight line segments $x_t = (1 - t)x_0 + t x_1$ linking noise $x_0$ directly to data $x_1$ and trains a velocity network $v_\\theta(x_t, t)$ to predict the constant straight chord $x_1 - x_0$. Because a constant velocity never bends, even coarse Euler jumps stay dead-on target. On screen, `Curvature` pins cleanly at `1.00` and trajectories reach blue mode $c_0$ with `100%` `Target Hit Rate` in just `8` NFE steps. Next, we examine what happens inside the neural backbone that computes every single NFE step.",
    callout: "Unit curvature means arc length equals chord length, making coarse few-step Euler integration accurate.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 8, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-5",
    kicker: "Architecture & Compute",
    title: "DiT Patch Scaling & Compute Pareto",
    body: "Slide 4 showed how straight Rectified Flow paths slash the number of NFE steps needed to generate clean data. Total generation latency, however, equals `NFE` multiplied by the compute cost of one forward pass through the neural backbone. Modern generators replace convolutional U-Nets with a **Diffusion Transformer (DiT)** using **patchification**: slicing an $H \\times H$ latent image grid ($64 \\times 64$ here) into non-overlapping $p \\times p$ square tiles produces $T = (H/p)^2$ spatial tokens.\n\nWhy does choosing tile size $p$ create such a dramatic compute cliff? Because Transformer self-attention compares every token against every other token, its cost scales quadratically as $\\mathcal{O}(T^2)$. Cutting patch size in half from `4x4` (`256` tokens) to `2x2` (`1024` tokens) quadruples token count $T$ and multiplies self-attention operations by `16x`! On the left (top on mobile), the checkered patch grid visualizes active tokenization and activation memory (`Mem` MiB). On the right (bottom on mobile), log-scaled bars trace total GFLOPs across patch sizes along a compute-quality **Pareto frontier** (where improving quality requires spending more compute), above the green `Quality Score` vs `NFE` curve. Next, you take the controls starting with Score SDE vector fields.",
    callout: "Few-step Rectified Flow samplers make fine DiT patches affordable within tight real-time latency budgets.",
    presetPatch: { view: "dit", patchSize: "4", nfeSteps: 12 }
  }
];

const STEPS: LabStep<LabD3Sim>[] = [
  {
    id: "step-1",
    title: "Score Vector Fields & Tweedie's Formula",
    body: "Let us compare straight flow chords against stochastic score-based diffusion directly on the live vector field. On the left, the canvas currently runs **Rectified Flow**, showing crisp straight trajectories aimed at blue mode $c_0$. On the right, the top plot shows the cosine Variance-Preserving (VP) **SNR curve** dropping in decibels as noise time $t$ rises toward pure static, while the bottom gauges report `Curvature` (`1.00` for straight lines) and `Target Hit Rate`.\n\nRecall from Slide 2 that by **Tweedie's formula**, the score $\\nabla_x \\log p_t(x_t)$ points toward the clean posterior mean $\\mathbb{E}[x_0 \\mid x_t]$, scaled by the noise schedule factor $\\bar{\\alpha}_t$. Switch from straight flow transport to the stochastic score-based reverse process, then drag the orange time handle $t$ across high-SNR (nearly clean) and low-SNR (heavy static) regimes to watch curved Tweedie arrows fan out and Brownian kicks bend every path.",
    tryPrompt: "Switch from straight linear transport to the stochastic score-based reverse sampler, then slide time t across high-SNR and low-SNR regimes to watch the score field reshape.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 12, cfgScale: 1.0, timeT: 0.5, targetClass: 0 },
    whyExplanation: "You just switched from straight chord velocities to stochastic score-based diffusion. At every reverse step, Score SDE evaluates the curved Gaussian-mixture score $\\nabla_x \\log p_t(x_t)$ and adds Brownian thermal noise, making `Curvature` jump from `1.00` to `5.37`. Sliding $t$ along the SNR curve transitions the grey Tweedie arrows from broad, gentle pulls in heavy noise to razor-sharp local basins right around $c_0$ and $c_1$.",
    takeaway: "Score vectors point uphill from noisy states toward the clean posterior mean, while stochastic SDE noise bends paths sharply.",
    visibleControls: ["sampler", "timeT"],
    visibleLayers: ["vectorField"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Activate the stochastic score-based reverse sampler to observe curved Tweedie gradients and Brownian zig-zags.",
      hint: "Switch the Sampler selector from Rectified Flow to Score SDE, and try dragging the orange t handle on the right SNR plot.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "sde"
    },
    microCheck: {
      question: "A student wonders why training a neural network to predict clean image $x_0$ (or added noise $\\epsilon$) from a Gaussian-corrupted state $x_t$ automatically teaches it the score $\\nabla_x \\log p_t(x_t)$. Which mathematical bridge explains this?",
      options: [
        "Tweedie's formula, which proves $\\nabla_x \\log p_t(x_t)$ is an exact rescaled vector pointing from $x_t$ to the minimum-MSE posterior mean $\\mathbb{E}[x_0 \\mid x_t]$.",
        "The hash-lookup theorem, which stores every clean training index directly inside the score vector.",
        "Absorbing-state token masking, which replaces Gaussian noise with discrete blank symbols.",
        "Triangular Jacobian coupling, which forces the denoiser to be strictly volume-preserving."
      ],
      correctIndex: 0,
      hint: "Recall the identity linking the gradient of a Gaussian-smoothed log-density to the Bayes-optimal denoiser.",
      explanation: "Tweedie's formula shows that for Gaussian corruption $x_t = \\sqrt{\\bar{\\alpha}_t} x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\epsilon$, the score $\\nabla_x \\log p_t(x_t)$ points straight toward the conditional posterior mean $\\mathbb{E}[x_0 \\mid x_t]$."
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
    body: "Step 1 showed unguided or weakly guided paths following the full mixture score. Now imagine a designer or robot policy requesting orange target cluster `Class 1` ($c_1$) specifically. Right now, `Target Class` is locked to `Class 1`, yet guidance is turned off completely: particles follow the pure unconditional score $s_{\\mathrm{uncond}}$, splitting across both $c_0$ and $c_1$ so `Target Hit Rate` on the bottom-right gauge stalls at just `38%`.\n\nRemember how **Classifier-Free Guidance** isolates class drift: $\\tilde{s} = s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$, where `CFG Scale` controls the extrapolation multiplier $1 + w$. Push guidance well past plain conditional sampling into the strong-extrapolation regime until trajectories peel away from the blue rival cluster, converge cleanly onto orange $c_1$, and push `Target Hit Rate` to `100%`.",
    tryPrompt: "Amplify conditional guidance into the strong-extrapolation regime so trajectories abandon the rival blue mode and converge decisively onto orange mode c1.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 20, cfgScale: 0, timeT: 0.45, targetClass: 1 },
    bridgePages: [
      {
        id: "bridge-2",
        kicker: "Conditional Steering",
        title: "Extrapolating Without an External Classifier",
        body: "Earlier guided diffusion pipelines required training a fragile external classifier on noisy intermediate images just to nudge trajectories toward a requested class. **Classifier-Free Guidance (CFG)** removes that extra model by randomly dropping class labels during training, teaching one score network both the unconditional field $s_{\\mathrm{uncond}}$ and the conditional field $s_{\\mathrm{cond}}$.\n\nSubtracting $s_{\\mathrm{uncond}}$ removes shared background structure, leaving a pure class-discriminative vector scaled by guidance weight $w$. Extrapolating strongly along that difference locks generated samples onto the requested target mode, though extreme weights can oversaturate textures or shrink sample diversity in real image generators. Next, test strong guidance live on cluster $c_1$.",
        callout: "Watch Target Hit Rate climb from 38% to 100% as guidance extrapolates farther along the class-conditional direction."
      }
    ],
    whyExplanation: "You just steered a stochastic diffusion process onto a single target mode without any external classifier. Starting with zero guidance leaves trajectories obeying only $s_{\\mathrm{uncond}}$, splitting particles across both clusters (`38%` hit rate). Extrapolating strongly along $s_{\\mathrm{cond}} - s_{\\mathrm{uncond}}$ tilts the grey score field overwhelmingly toward `c1`, driving every trajectory into the orange mode.",
    takeaway: "Strong Classifier-Free Guidance sharpens target-mode adherence by extrapolating along the conditional-minus-unconditional score difference.",
    visibleControls: ["cfgScale", "targetClass"],
    visibleLayers: ["conditioning"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Drive the sampler into the strong Classifier-Free Guidance regime so trajectories lock decisively onto orange mode c1.",
      hint: "Plain conditional sampling sits at CFG Scale 1.0; push the CFG Scale slider strongly into the upper extrapolation range to bend every trajectory into c1.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.cfgScale >= 3.0
    },
    microCheck: {
      question: "A generative artist cranks Classifier-Free Guidance weight $w$ from moderate values up to an extreme value ($w = 15$) on an image generator. What tradeoff typically appears?",
      options: [
        "Samples match the requested class or prompt aggressively, but visual diversity collapses and colors or details often look oversaturated.",
        "The model reverts to unconditional sampling and ignores the prompt entirely.",
        "Every sampling trajectory automatically straightens to exact unit curvature (`1.00`).",
        "The network stops evaluating the unconditional score $s_{\\mathrm{uncond}}$, cutting NFE compute in half."
      ],
      correctIndex: 0,
      hint: "Think about what happens when you aggressively amplify $s_{\\mathrm{cond}} - s_{\\mathrm{uncond}}$ beyond the true conditional probability boundary.",
      explanation: "CFG sharpens the effective implicit density proportional to $p(x)p(c \\mid x)^w$. Very high guidance concentrates trajectories tightly onto prototypical mode centers at the cost of sample diversity and natural realism."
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
    body: "Steps 1 and 2 ran the reverse **Score SDE**, which injects random Brownian kicks at every step. On the bottom-right gauge, those random reversals inflate path `Curvature` all the way to `4.46`. While extra stochastic noise can wash out minor score estimation errors, it destroys determinism: the same starting noise never maps uniquely to one image, blocking exact likelihood calculation and smooth latent editing.\n\nBy the **Fokker-Planck equation**, deleting Brownian diffusion noise and halving the score drift coefficient produces the deterministic **Probability Flow ODE (PF ODE)**, which traces the exact same marginal densities $p_t(x)$ at every time $t$. Switch from the stochastic SDE to the deterministic marginal-preserving flow and watch tangled zig-zags untangle into clean smooth arcs with `Curvature` plunging near `1.12`.",
    tryPrompt: "Eliminate Brownian zig-zags by switching to the deterministic marginal-preserving flow and observe the dramatic drop in the Curvature gauge.",
    presetPatch: { view: "sampler", sampler: "sde", nfeSteps: 16, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-3",
        kicker: "Deterministic Transport",
        title: "Matching Marginals Without Random Walk Jitter",
        body: "At first glance, erasing random Brownian kicks from a stochastic differential equation sounds like it should produce a completely different final distribution. The **Fokker-Planck equation** explains why it does not: it describes how the entire ensemble density $p_t(x)$ flows over time, revealing that random outward diffusion behaves mathematically like an extra drift proportional to $\\frac{1}{2}g(t)^2 \\nabla_x \\log p_t(x)$.\n\nCutting the score drift factor in half therefore balances removing Brownian noise identically, keeping every time-slice marginal $p_t(x)$ unchanged. Individual paths stop zig-zagging and become smooth, reversible trajectories that allow exact likelihood evaluation via change of variables. Next, switch from Score SDE to PF ODE and watch the geometry transform.",
        callout: "Compare tangled Score SDE Curvature (4.46) against smooth deterministic PF ODE Curvature (1.12) at identical NFE."
      }
    ],
    whyExplanation: "You just transformed a jagged stochastic reverse process into a smooth deterministic flow with matching marginals. Removing Brownian noise stops step-to-step random reversals while the halved score drift compensates exactly in the Fokker-Planck density evolution. Total arc length shrinks close to chord length, dropping `Curvature` from `4.46` down to `1.12` while keeping `Target Hit Rate` at `100%`.",
    takeaway: "Probability Flow ODEs remove stochastic jitter while preserving exact marginal distributions and continuous invertibility.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["odeSde"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Switch to the deterministic Probability Flow ODE to remove Brownian jitter while matching exact time marginals.",
      hint: "Select PF ODE in the Sampler control and compare the smoothed paths and Curvature bar against Score SDE.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "pf_ode"
    },
    microCheck: {
      question: "Why does the Probability Flow ODE multiply the score term $\\nabla_x \\log p_t(x)$ by $\\frac{1}{2}g(t)^2$ rather than the full $g(t)^2$ used by the reverse Score SDE?",
      options: [
        "Because dropping stochastic Brownian diffusion removes an outward Fokker-Planck spreading term equal to $\\frac{1}{2}g(t)^2 \\nabla_x \\log p_t(x)$, so halving the score drift keeps all marginal densities $p_t(x)$ identical.",
        "Because halving the score makes every trajectory a perfectly straight line of curvature `1.00`.",
        "Because the ODE skips evaluating the neural network on odd-numbered steps.",
        "Because discrete token masking replaces the missing half of the score drift."
      ],
      correctIndex: 0,
      hint: "Write the Fokker-Planck diffusion term $\\frac{1}{2}g(t)^2 \\Delta p_t$ as a divergence of $p_t \\nabla_x \\log p_t$.",
      explanation: "Rewriting the diffusion Laplacian $\\frac{1}{2}g(t)^2 \\nabla \\cdot (\\nabla p_t)$ as $\\nabla \\cdot (\\frac{1}{2}g(t)^2 p_t \\nabla \\log p_t)$ absorbs Brownian diffusion cleanly into the deterministic velocity field, halving the net score coefficient."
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
    body: "Step 3 smoothed out Brownian noise with the PF ODE, yet PF ODE paths still curve near sharp clusters. Whenever a curve bends, taking coarse Euler steps introduces numerical truncation error, forcing many network calls (**NFE**) to stay accurate. For real-time robotics policies (like those in [Lab 5.2](#lab=vlm-to-flow-vla-rtc)) or interactive image generation, cutting NFE is critical.\n\n**Rectified Flow** attacks curvature directly by training its velocity field $v_\\theta(x_t, t)$ along straight chords $x_1 - x_0$ linking noise to data, locking `Curvature` at exactly `1.00`. Keep **Rectified Flow** active and trim the step budget down into the ultra-low few-step regime (at most a handful of network evaluations) while confirming that every trajectory stays dead-straight and strikes blue mode $c_0$ with `100%` `Target Hit Rate`.",
    tryPrompt: "Keep Rectified Flow active and compress the step budget into the ultra-low-NFE few-step regime while confirming trajectories still hit c0 cleanly.",
    presetPatch: { view: "sampler", sampler: "rectified", nfeSteps: 10, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-4",
        kicker: "Straight Chords",
        title: "Why Low Curvature Unlocks Few-Step Sampling",
        body: "When an ODE solver integrates along a curved track using Euler jumps, each straight step overshoots the bend by an error proportional to path curvature times step size squared. Classic curved diffusion schedules therefore needed `50` to `1000` **Number of Function Evaluations (NFE)** just to land cleanly on the data manifold.\n\n**Rectified Flow** (connected directly to Flow Matching in [Lab 0.2](#lab=flow-matching-vs-mse)) regresses a velocity network onto straight interpolations $x_1 - x_0$ so tangent vectors stay nearly constant along each particle's trip. When `Curvature` hits `1.00`, arc length equals chord length and giant Euler hops remain accurate with just a handful of steps. Next, test how aggressively you can cut NFE without losing accuracy.",
        callout: "Curvature = 1.00 means trajectories follow the shortest straight line straight into the target mode."
      }
    ],
    whyExplanation: "You just proved why straight transport trajectories unlock real-time few-step generation. Because the velocity vector points along a constant straight chord from noise to data, Euler discretization error nearly vanishes even with very large time steps. Compressing the budget into the ultra-low-NFE regime cuts compute sharply while preserving `Curvature = 1.00` and `100%` `Target Hit Rate`.",
    takeaway: "Rectified flows straighten transport trajectories so coarse few-step Euler integration stays accurate.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["rectifiedFlow"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Push Rectified Flow into the ultra-low few-step regime (just a handful of network evaluations) while maintaining straight trajectories onto c0.",
      hint: "Keep Rectified Flow selected and pull the NFE Steps slider down into the low single-digit fast-sampling region.",
      check: (sim: LabD3Sim) => sim.view === "sampler" && sim.sampler === "rectified" && sim.nfeSteps <= 6
    },
    microCheck: {
      question: "A humanoid robot controller must generate smooth action trajectories at 50 Hz, allowing at most 5 neural network evaluations (NFE) per control cycle. Why does Rectified Flow outperform a standard curved Score SDE under this strict 5-NFE budget?",
      options: [
        "Straightened linear chords minimize Euler truncation error across large step sizes, whereas curved stochastic paths overshoot badly when discretized into only 5 coarse hops.",
        "Rectified Flow replaces neural network layers with a fixed lookup table that needs zero FLOPs.",
        "Rectified Flow injects stronger Brownian noise to cancel discretization drift automatically.",
        "Rectified Flow uses an infinite CFG scale so particles teleport to the mode in zero steps."
      ],
      correctIndex: 0,
      hint: "Think about how Euler integration error depends on the second derivative (curvature) of a trajectory.",
      explanation: "Euler's method is exact on straight lines with constant velocity. By learning straight transport paths of near-unit curvature, Rectified Flow stays accurate with huge step sizes and very few NFE."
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
    body: "Step 4 showed how few-step Rectified Flow cuts the number of NFE calls. Total latency, however, also depends on how expensive each single network pass is. A **Diffusion Transformer (DiT)** turns a $64 \\times 64$ latent image into $T = (64/p)^2$ spatial tokens by slicing it into square $p \\times p$ patches. Because self-attention scores every token pair, attention compute grows quadratically as $\\mathcal{O}(T^2)$: halving patch width $p$ quadruples $T$ and multiplies self-attention FLOPs by `16x`.\n\nSwitch `Workspace View` to `DiT Scaling` and select the finest spatial patch tokenization available to expose this quadratic cliff firsthand. Inspect the dense checkered token grid on the left, read `Attn Share` (`18.2%`) and activation memory (`Mem` MiB), and compare the log-scaled GFLOPs bars on the right above the green `Quality Score` vs `NFE` curve.",
    tryPrompt: "Switch Workspace View to DiT Scaling and select the finest spatial patch tokenization to inspect the quadratic jump in token count, attention share, and total GFLOPs.",
    presetPatch: { view: "sampler", patchSize: "8", nfeSteps: 24 },
    bridgePages: [
      {
        id: "bridge-5",
        kicker: "Architecture & Compute",
        title: "Pairing Fine DiT Patches with Few-Step Flows",
        body: "Total generation cost equals `NFE` multiplied by the per-step cost of the **DiT** Transformer backbone, creating a crisp compute-quality **Pareto frontier**. Choosing smaller spatial patches $p$ preserves finer detail and lifts the `Quality Score` curve, yet quadratic $\\mathcal{O}(T^2)$ self-attention makes fine tokenization surge in both `Attn Share` and activation memory (`Mem` MiB).\n\nFor example, jumping from coarse `p=8` (`64` tokens, `267` GFLOPs at `24` NFE) to fine `p=2` (`1024` tokens, `5106` GFLOPs) scales compute nearly twentyfold! That steep cliff explains why frontier systems pair fine-patch DiT backbones with few-step Rectified Flows from Step 4. Next, switch views and inspect the finest patch grid directly.",
        callout: "Compare fine vs coarse patch sizes on the log-scaled GFLOPs bars and drag the blue NFE handle below."
      }
    ],
    whyExplanation: "You just measured the quadratic attention cliff inside a Diffusion Transformer. Switching to `DiT Scaling` with the finest `2x2` patches partitions the $64 \\times 64$ latent grid into `1024` tokens instead of `64` tokens at `8x8`. Pairwise self-attention jumps to `18.2%` of total compute and `Total GFLOPs` surges from `267` to `5106` at `24` NFE, showing why low-NFE samplers are vital when using fine spatial patches.",
    takeaway: "Halving DiT patch size quadruples token count and multiplies self-attention FLOPs by 16x, making low-NFE samplers essential.",
    visibleControls: ["view", "patchSize", "nfeSteps"],
    visibleLayers: ["ditScaling"],
    focusHandles: ["nfeHandle"],
    goal: {
      prompt: "Switch Workspace View to DiT Scaling and inspect the finest spatial patch tokenization to expose quadratic attention scaling.",
      hint: "Toggle Workspace View to DiT Scaling and pick the smallest square patch tile option in the Patch Size control.",
      check: (sim: LabD3Sim) => sim.view === "dit" && sim.patchSize === 2
    },
    microCheck: {
      question: "An ML systems engineer reduces a Diffusion Transformer's spatial patch size $p$ from `8x8` down to `4x4` on a fixed $64 \\times 64$ latent grid while keeping depth and width constant. How do token count $T$ and self-attention FLOPs change?",
      options: [
        "Token count $T$ increases by `4x` (from `64` to `256`) and quadratic self-attention FLOPs increase by `16x`.",
        "Token count $T$ doubles and self-attention FLOPs double linearly.",
        "Token count $T$ stays fixed while MLP FLOPs drop in half.",
        "Token count $T$ drops by `4x` while activation memory doubles."
      ],
      correctIndex: 0,
      hint: "Compute $T = (H/p)^2$ when $p$ shrinks by half, then substitute the new $T$ into $\\mathcal{O}(T^2)$ attention.",
      explanation: "Because a 2D latent grid produces $T = (H/p)^2$ patches, halving $p$ multiplies $T$ by $2^2 = 4$, which multiplies $\\mathcal{O}(T^2)$ pairwise self-attention compute by $4^2 = 16\\times$."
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
    question: "Why can a diffusion model train with a simple denoising MSE loss and still recover the exact score vector field $\\nabla_x \\log p_t(x)$ across all noise times $t$?",
    options: [
      "Tweedie's formula proves that under Gaussian corruption, the score $\\nabla_x \\log p_t(x)$ is directly proportional to the vector pointing from noisy $x_t$ to the Bayes-optimal clean denoiser $\\mathbb{E}[x_0 \\mid x_t]$.",
      "Denoising MSE runs exact Markov Chain Monte Carlo to integrate the partition function $Z_t$ on every step.",
      "Denoising loss forces hard nearest-neighbor boundaries between training images.",
      "Diffusion models factorize continuous pixels autoregressively from left to right."
    ],
    correctIndex: 0,
    hint: "Recall the identity connecting Gaussian noise removal to the gradient of log smoothed density.",
    explanation: "Denoising score matching leverages Tweedie's formula: minimizing squared error to clean $x_0$ (or added noise $\\epsilon$) recovers the exact score $\\nabla_x \\log p_t(x)$ without ever computing the intractable partition function."
  },
  {
    id: "quiz-2",
    title: "Probability Flow ODE Equivalence",
    question: "A researcher needs exact log-likelihoods and reproducible latent editing from a pretrained Score SDE diffusion model without retraining it. Why does switching the sampler to the Probability Flow ODE solve this?",
    options: [
      "The PF ODE doubles the parameter count of the score backbone to store exact densities.",
      "Dropping Brownian diffusion and halving the score drift yields a deterministic, invertible ODE whose marginal distributions $p_t(x)$ match the SDE at every time $t$.",
      "The PF ODE only evaluates the model at clean time $t = 0$, skipping integration.",
      "The PF ODE removes the score vector field completely and uses linear interpolation."
    ],
    correctIndex: 1,
    hint: "Remember what stays identical between the reverse SDE and its Fokker-Planck PF ODE counterpart.",
    explanation: "By the Fokker-Planck equation, removing Brownian noise and halving the score drift preserves every marginal density $p_t(x)$ while making trajectories smooth, deterministic, and invertible."
  },
  {
    id: "quiz-3",
    title: "Classifier-Free Guidance Mechanism",
    question: "During deployment, a conditional diffusion model trained with random label dropout generates mixed-class images when `CFG Scale = 0`, yet locks cleanly onto `Class 1` when `CFG Scale = 4.0`. What mathematical operation produces that steering?",
    options: [
      "Evaluating gradients of an external pretrained ImageNet classifier on noisy states.",
      "Injecting extra Brownian thermal noise near $t = 0$ to shake particles into `Class 1`.",
      "Extrapolating along the difference between conditional and unconditional scores from the same network via $(1 + w)s_t(x \\mid c) - w s_t(x)$.",
      "Hard-clipping particle coordinates onto a bounding box around `Class 1`."
    ],
    correctIndex: 2,
    hint: "Look at how CFG combines two forward passes of the same score network: one with the class label and one with a null label.",
    explanation: "CFG forms $s_{\\mathrm{uncond}} + (1 + w)(s_{\\mathrm{cond}} - s_{\\mathrm{uncond}})$, isolating and amplifying the class-specific score direction without needing a separate noisy-image classifier."
  },
  {
    id: "quiz-4",
    title: "Rectified Flow Advantages",
    question: "Why can Rectified Flow ([Lab 0.2](#lab=flow-matching-vs-mse)) generate clean samples in 6 NFE steps while a curved diffusion ODE degrades noticeably under the same tiny step budget?",
    options: [
      "Rectified Flow networks have infinite capacity regardless of parameter count.",
      "Rectified Flow eliminates the need for a training dataset during optimization.",
      "Rectified Flow computes exact densities without integrating any differential equation.",
      "Regressing velocity onto straight chords $x_1 - x_0$ drives trajectory curvature near `1.00`, minimizing Euler truncation error across coarse time steps."
    ],
    correctIndex: 3,
    hint: "Compare how accurately a straight Euler jump tracks a curved arc versus a straight chord.",
    explanation: "Euler discretization error grows with path curvature. Straightening transport chords keeps velocity nearly constant along each path, letting coarse few-step integration stay accurate."
  },
  {
    id: "quiz-5",
    title: "DiT Patch-Token Scaling",
    question: "Why do frontier video and embodied-action generators combine fine-patch Diffusion Transformers (DiT) with few-step Rectified Flow samplers instead of 50-step Score SDEs?",
    options: [
      "Fine patches automatically force the solver to switch from ODEs to discrete token masking.",
      "Fine patches quadruple token count $T$ every time $p$ halves, inflating $\\mathcal{O}(T^2)$ self-attention compute `16x` per NFE, so slashing NFE is essential to stay inside latency budgets.",
      "Self-attention compute decreases quadratically as patches get smaller, making NFE irrelevant.",
      "DiT models only accept 1D scalar inputs unless paired with Brownian noise."
    ],
    correctIndex: 1,
    hint: "Multiply per-step quadratic attention cost by total NFE steps to see total inference GFLOPs.",
    explanation: "Total inference compute scales as $\\text{NFE} \\times \\text{FLOPs}_{\\text{step}}(T)$. Because halving $p$ raises $T$ by `4x` and attention FLOPs by `16x`, pairing fine DiT patches with low-NFE straight flows is critical for real-time deployment."
  }
];

const DIVE_DEEPER: DiveDeeperItem[] = [
  {
    id: "dd-intro-1",
    slideId: "intro-1",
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
