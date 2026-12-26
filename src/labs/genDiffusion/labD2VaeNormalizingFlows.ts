import React from "react";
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
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused,
  type PanelBox
} from "../../components/canvasPrimitives";
import {
  computeAffineCouplingFlow,
  computeBetaVaeIwae,
  computeFlowPriorVaeGain,
  type FlowPriorVaeResult
} from "../../sim/genDiffusionCore";

export interface LabD2Sim {
  view: "flow" | "vae" | "prior";
  numLayers: number;
  shearScale: number;
  shiftAmp: number;
  beta: number;
  iwaeSamplesK: number;
  latentSigma: number;
  lastParamsSig: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "flow",
  numLayers: 3,
  shearScale: 0.8,
  shiftAmp: 0.5,
  beta: 1.0,
  iwaeSamplesK: 8,
  latentSigma: 0.5
};

const VALID_KS = [1, 2, 4, 8, 16, 32] as const;

function toSimParams(params: LabParams): LabD2Sim {
  const viewRaw = String(params.view ?? "flow");
  const view: "flow" | "vae" | "prior" =
    viewRaw === "vae" ? "vae" : viewRaw === "prior" ? "prior" : "flow";
  const numLayers = clamp(Math.round(Number(params.numLayers ?? 3)), 1, 4);
  const shearScale = clamp(Number(params.shearScale ?? 0.8), 0.1, 1.8);
  const shiftAmp = clamp(Number(params.shiftAmp ?? 0.5), 0.1, 1.6);
  const beta = clamp(Number(params.beta ?? 1.0), 0.1, 4.0);
  const kRaw = Math.round(Number(params.iwaeSamplesK ?? 8));
  const iwaeSamplesK = (VALID_KS as readonly number[]).includes(kRaw) ? kRaw : 8;
  const latentSigma = clamp(Number(params.latentSigma ?? 0.5), 0.2, 0.9);
  const lastParamsSig = `${view}|${numLayers}|${shearScale.toFixed(3)}|${shiftAmp.toFixed(3)}|${beta.toFixed(3)}|${iwaeSamplesK}|${latentSigma.toFixed(3)}`;

  return { view, numLayers, shearScale, shiftAmp, beta, iwaeSamplesK, latentSigma, lastParamsSig };
}

function syncSimWithParams(sim: LabD2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsSig !== next.lastParamsSig) {
    Object.assign(sim, next);
  }
}

function computeFlowPriorForSim(sim: Pick<LabD2Sim, "numLayers" | "shiftAmp">): FlowPriorVaeResult {
  const modeSeparation = clamp(0.8 + sim.shiftAmp * 1.4, 1.4, 2.8);
  return computeFlowPriorVaeGain({
    modeSeparation,
    flowSteps: sim.numLayers,
    numSamples: 80,
    seed: 314
  });
}

interface TrackGeom {
  x0: number;
  x1: number;
  y: number;
  radius: number;
}

function getPanelTrack(panel: PanelBox): TrackGeom {
  const isCompactH = panel.h < 120;
  const padX = panel.w < 260 ? 18 : 26;
  const x0 = panel.x + padX;
  const x1 = Math.max(x0 + 30, panel.x + panel.w - padX);
  const y = panel.y + panel.h - (isCompactH ? 11 : 16);
  const radius = isCompactH ? 7 : 10;
  return { x0, x1, y, radius };
}

function trackXFromValue(track: TrackGeom, val: number, min: number, max: number): number {
  const t = clamp((val - min) / Math.max(1e-6, max - min), 0, 1);
  return track.x0 + t * (track.x1 - track.x0);
}

function valueFromTrackX(track: TrackGeom, px: number, min: number, max: number): number {
  const t = clamp((px - track.x0) / Math.max(1, track.x1 - track.x0), 0, 1);
  return min + t * (max - min);
}

function drawSliderRail(
  ctx: CanvasRenderingContext2D,
  track: TrackGeom,
  accent: string,
  minLabel?: string,
  maxLabel?: string
): void {
  ctx.save();
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(track.x0, track.y);
  ctx.lineTo(track.x1, track.y);
  ctx.stroke();

  ctx.strokeStyle = `${accent}44`;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(track.x0, track.y - 3);
  ctx.lineTo(track.x0, track.y + 3);
  ctx.moveTo(track.x1, track.y - 3);
  ctx.lineTo(track.x1, track.y + 3);
  ctx.stroke();

  if (minLabel && maxLabel && track.x1 - track.x0 >= 140) {
    ctx.fillStyle = PALETTE.mute;
    ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    ctx.fillText(minLabel, track.x0 - 5, track.y);
    ctx.textAlign = "left";
    ctx.fillText(maxLabel, track.x1 + 5, track.y);
  }
  ctx.restore();
}

const LabD2Inspector: React.FC<LabInspectorProps<LabD2Sim>> = ({ sim, params, setParam }) => {
  syncSimWithParams(sim, params);
  const p = sim;
  const priorRes = computeFlowPriorForSim(p);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Exploration View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px", flexWrap: "wrap" } },
        [
          { key: "flow", label: "RealNVP Flow" },
          { key: "vae", label: "beta VAE & IWAE" },
          { key: "prior", label: "Flow Prior" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.key,
              onClick: () => setParam("view", v.key),
              style: {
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
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: PALETTE.soft, borderRadius: "8px", color: PALETTE.ink, fontSize: "11px" } },
      `Flow-Prior ELBO Gain: ${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)} nats (Gauss KL ${priorRes.gaussPriorKl.toFixed(2)} vs Flow KL ${priorRes.flowPriorKl.toFixed(2)})`
    ),
    p.view !== "vae"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#ffffff", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "4px", color: PALETTE.ink } }, `Layers: ${p.numLayers}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 4,
              step: 1,
              value: p.numLayers,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numLayers", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          p.view === "flow" &&
            React.createElement(
              "div",
              { style: { padding: "10px", background: "#ffffff", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
              React.createElement("div", { style: { fontWeight: 600, marginBottom: "4px", color: PALETTE.ink } }, `Shear Scale: ${p.shearScale.toFixed(2)}`),
              React.createElement("input", {
                type: "range",
                min: 0.1,
                max: 1.8,
                step: 0.05,
                value: p.shearScale,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("shearScale", parseFloat(e.target.value)),
                style: { width: "100%" }
              })
            ),
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#ffffff", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "4px", color: PALETTE.ink } }, `Shift Amp: ${p.shiftAmp.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.1,
              max: 1.6,
              step: 0.05,
              value: p.shiftAmp,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("shiftAmp", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#ffffff", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "4px", color: PALETTE.ink } }, `Beta Weight: ${p.beta.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.1,
              max: 4.0,
              step: 0.1,
              value: p.beta,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("beta", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#ffffff", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "4px", color: PALETTE.ink } }, `IWAE K: ${p.iwaeSamplesK}`),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "4px", flexWrap: "wrap" } },
              VALID_KS.map((kVal) =>
                React.createElement(
                  "button",
                  {
                    key: kVal,
                    onClick: () => setParam("iwaeSamplesK", kVal),
                    style: {
                      padding: "4px 8px",
                      borderRadius: "4px",
                      fontSize: "11px",
                      fontWeight: 600,
                      cursor: "pointer",
                      background: p.iwaeSamplesK === kVal ? PALETTE.blue : PALETTE.soft,
                      color: p.iwaeSamplesK === kVal ? "#ffffff" : PALETTE.ink,
                      border: `1px solid ${PALETTE.line}`
                    }
                  },
                  `K=${kVal}`
                )
              )
            )
          ),
          React.createElement(
            "div",
            { style: { padding: "10px", background: "#ffffff", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
            React.createElement("div", { style: { fontWeight: 600, marginBottom: "4px", color: PALETTE.ink } }, `Latent Sigma: ${p.latentSigma.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.2,
              max: 0.9,
              step: 0.05,
              value: p.latentSigma,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("latentSigma", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labD2VaeNormalizingFlows: LabDefinition<LabD2Sim> = {
  slug: "vae-hierarchical-iwae-flow-priors",
  code: "D.2",
  pillarId: "gen_diffusion",
  title: "VAE, IWAE & Normalizing Flows",
  shortTitle: "VAE & Flows",
  subtitle: "Variational autoencoders, importance weighted bounds, and exact RealNVP invertible density flows",
  tags: ["ML Theory", "ML Architecture", "Foundational"],
  previewKind: "vae-flow",
  controlsSummary: "Adjust RealNVP coupling layers, shear scale, shift amplitude, beta VAE weight, and IWAE importance sample count K.",
  landmarkPapers: ["kingma2014vae", "dinh2017realnvp", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { value: "flow", label: "RealNVP Flow" },
        { value: "vae", label: "beta VAE & IWAE" },
        { value: "prior", label: "Flow Prior" }
      ]
    },
    {
      kind: "slider",
      key: "numLayers",
      label: "Coupling Layers",
      min: 1,
      max: 4,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "flow") !== "vae"
    },
    {
      kind: "slider",
      key: "shearScale",
      label: "Shear Scale",
      min: 0.1,
      max: 1.8,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "flow") === "flow"
    },
    {
      kind: "slider",
      key: "shiftAmp",
      label: "Shift Amplitude",
      min: 0.1,
      max: 1.6,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "flow") !== "vae"
    },
    {
      kind: "slider",
      key: "beta",
      label: "Beta Weight",
      min: 0.1,
      max: 4.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "flow") === "vae"
    },
    {
      kind: "segment",
      key: "iwaeSamplesK",
      label: "Importance Samples K",
      options: [
        { value: "1", label: "1" },
        { value: "2", label: "2" },
        { value: "4", label: "4" },
        { value: "8", label: "8" },
        { value: "16", label: "16" },
        { value: "32", label: "32" }
      ],
      visibleWhen: (p) => String(p.view ?? "flow") === "vae"
    },
    {
      kind: "slider",
      key: "latentSigma",
      label: "Latent Sigma",
      min: 0.2,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "flow") === "vae"
    }
  ],

  presets: [
    {
      id: "flow-default",
      label: "RealNVP Grid Warp",
      description: "Standard 3-layer RealNVP coupling transforming a Gaussian base grid into a complex density.",
      params: { view: "flow", numLayers: 3, shearScale: 0.8, shiftAmp: 0.5 }
    },
    {
      id: "vae-balanced",
      label: "beta-VAE Rate-Distortion",
      description: "Balanced beta weight with standard latent dispersion.",
      params: { view: "vae", beta: 1.0, latentSigma: 0.5, iwaeSamplesK: 8 }
    },
    {
      id: "iwae-tight-bound",
      label: "IWAE Tight Bound (K=32)",
      description: "High importance sample count tightening the variational marginal likelihood bound.",
      params: { view: "vae", beta: 1.0, latentSigma: 0.6, iwaeSamplesK: 32 }
    },
    {
      id: "flow-prior-gain",
      label: "Flow-Prior VAE Gain",
      description: "Compare a 2-layer normalizing-flow prior against an isotropic Gaussian prior on bimodal posteriors.",
      params: { view: "prior", numLayers: 2, shiftAmp: 1.15, shearScale: 0.8 }
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Invertible Geometry",
      title: "Stretching Probability Without Losing Mass",
      body: "Imagine rolling, stretching, and pinching a lump of baker's dough on a countertop. Squeezing one patch smaller packs dough tighter there, while stretching another patch spreads it thin, yet the total mass of dough never changes. **Normalizing flows** apply that exact mass-conservation law to probability: they take a simple bell-shaped Gaussian base variable $z$ and pass it through a smooth invertible map $x = f(z)$ to sculpt a complex data density $p(x)$.\n\nTo track how tightly probability packs at each point, we use the **change-of-variables rule**, $p(x) = p(z) |\\det(\\partial f/\\partial z)|^{-1}$. The **Jacobian determinant** $|\\det(\\partial f/\\partial z)|$ simply measures how much a tiny square of area expands or shrinks locally under $f$. Why do we care? Unlike Energy-Based Models in [Lab D.1](#lab=mcmc-gibbs-hmc-ebm-langevin), flows never need an intractable partition function $Z$, giving exact likelihoods automatically. On the left (top on mobile), a single coupling layer bends blue grid lines and orange samples over the shaded density field above a draggable `Shear` handle. On the right (bottom on mobile), the Jacobian log-determinant heatmap colors compressed regions **red** (negative log-det, denser probability) and expanded regions **blue** (positive log-det, thinner probability). Next, we see how to compute that determinant cheaply in high dimensions.",
      callout: "Conserving total probability mass links local volume compression directly to higher output density.",
      presetPatch: { view: "flow", numLayers: 1, shearScale: 0.4, shiftAmp: 0.3 }
    },
    {
      id: "intro-2",
      kicker: "Triangular Coupling",
      title: "RealNVP Affine Coupling Layers",
      body: "Slide 1 showed that normalizing flows need the Jacobian determinant $|\\det(\\partial f/\\partial z)|$ to score exact densities. Unfortunately, computing the determinant of a dense $D \\times D$ matrix costs $\\mathcal{O}(D^3)$ operations, which makes arbitrary neural layers unusably slow on high-dimensional images or physics fields. **RealNVP affine coupling** breaks that cubic wall with a clever coordinate split.\n\nEach block splits coordinates into two halves $(z_1, z_2)$, leaves the first half untouched ($x_1 = z_1$), and rescales plus shifts the second half using functions of only the first half: $x_2 = z_2 \\odot \\exp(s(z_1)) + t(z_1)$, where $s$ sets log-scale, $t$ sets translation shift, and $\\odot$ means elementwise multiplication. Because $x_1$ never depends on $z_2$, the Jacobian matrix is strictly **triangular**: its log-determinant collapses to the fast linear sum $\\sum s(z_1)$, and inverting the map takes one closed-form subtraction and division without ever inverting the neural networks $s$ and $t$. On screen, stacking 3 alternating blocks twists both axes smoothly while keeping numerical round-trip error below $10^{-11}$. Next, we ask what happens when data lives on a thin low-dimensional surface instead of filling all $D$ dimensions.",
      callout: "Triangular affine coupling delivers exact densities and closed-form inverses in a single fast pass.",
      presetPatch: { view: "flow", numLayers: 3, shearScale: 0.9, shiftAmp: 0.6 }
    },
    {
      id: "intro-3",
      kicker: "Amortized Inference",
      title: "Variational Autoencoders & Rate-Distortion",
      body: "Slides 1 and 2 kept all $D$ coordinates alive at every layer so every step remained strictly invertible. That is wasteful when real images or robot motions actually live on a compact low-dimensional manifold inside ambient space. A **Variational Autoencoder (VAE)** compresses each observation $x$ into a smaller latent vector $z$ using **amortized inference**: one shared encoder network $q_\\phi(z \\mid x)$ predicts a Gaussian latent belief in a single forward pass, while a decoder $p_\\theta(x \\mid z)$ reconstructs $x$ from $z$.\n\nBecause the true marginal likelihood $\\log p(x)$ is intractable, VAEs maximize the **Evidence Lower Bound (ELBO)**, a **rate-distortion tradeoff** balancing how sharply the decoder reconstructs $x$ against how far $q_\\phi(z \\mid x)$ strays from a simple Gaussian prior $p(z)$. That straying cost is measured by KL divergence $D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))$ in **nats** (natural-logarithm information units, where one nat equals about `1.44` bits). Multiplying that rate term by $\\beta$ gives the $\\beta$-VAE objective: on the left (top on mobile), raising $\\beta$ pushes the blue ELBO curve downward by charging more for every nat of latent information. Next, we tighten that lower bound using multiple latent samples.",
      callout: "Visit [Lab M.1](#lab=bayes-decision-kl-divergence) and [Lab M.6](#lab=em-variational-inference-ppca) for KL divergence and ELBO derivations.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.5, iwaeSamplesK: 1 }
    },
    {
      id: "intro-4",
      kicker: "Multi-Sample Bounds",
      title: "Importance Weighted Autoencoders",
      body: "Slide 3 introduced the standard VAE lower bound, which evaluates only one latent draw ($K = 1$) per training example. Whenever a simple Gaussian encoder $q_\\phi(z \\mid x)$ misses curved regions of the true posterior $p(z \\mid x)$, bad single draws drag the bound far below the exact log marginal likelihood $\\log p(x)$. That shortfall is called the **inference gap**, an approximation artifact of the restricted encoder family.\n\n**Importance Weighted Autoencoders (IWAE)** shrink this gap by drawing $K$ independent latent candidates ($K = 1$ to $32$) and averaging their joint density ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ *inside* the logarithm to build the multi-sample bound $\\mathcal{L}_K$. Why is averaging before taking the logarithm so powerful? Because $\\log$ is concave, good latent draws rescue bad draws inside the sum, guaranteeing that expected $\\mathcal{L}_K$ climbs monotonically toward true $\\log p(x)$. On the right (bottom on mobile), watch the purple $\\mathcal{L}_K$ curve jump from `-3.54` at $K = 1$ almost right up to the dashed orange $\\log p(x)$ ceiling at `-2.02`. Next, we fix the other half of VAE mismatch: a rigid unimodal prior.",
      callout: "See [Lab 2.6](#lab=probabilistic-inverse-flows-smdp) for related inverse-flow bounds in physical inference.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 16 }
    },
    {
      id: "intro-5",
      kicker: "Flow-Prior Bridge",
      title: "Replacing Rigid Gaussian Priors",
      body: "Slide 4 tightened the encoder bound with multi-sample importance weighting, yet standard VAEs still hit a second wall: the **prior mismatch bottleneck**. Real datasets often group into separated clusters in latent space, whereas a standard centered Gaussian prior piles its highest probability right into the empty gap between clusters, forcing an unavoidable KL penalty.\n\nUniting Slides 2 and 3 solves both problems at once: keep the VAE's compact latent bottleneck, but replace its fixed Gaussian prior with a lightweight RealNVP **normalizing-flow prior** that bends base Gaussian noise onto separated modes with exact likelihoods. On the left (top on mobile), orange dots mark a bimodal target posterior (`Target q`), hollow slate rings show the isotropic Gaussian prior (`Gauss`) stranded in the empty center, and blue dots show a 2-layer flow prior (`Flow Prior`) covering both clusters. On the right (bottom on mobile), amber `Gauss KL` drops sharply to blue `Flow KL`, lifting the green `ELBO Gain` bar to `+2.43` nats. Continuous-time diffusion in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit) extends these exact flow and variational ideas into smooth differential trajectories. Next, you take the controls starting with RealNVP coupling blocks.",
      callout: "Flow priors unite normalizing flows and VAEs, eliminating multimodal prior-mismatch KL loss.",
      presetPatch: { view: "prior", numLayers: 2, shiftAmp: 1.15, shearScale: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "RealNVP Affine Coupling Layers",
      body: "Let us inspect how stacking RealNVP blocks builds nonlinear expressivity without losing linear-time invertibility. On the left, a regular 2D Gaussian coordinate lattice passes through alternating affine coupling layers, plotting warped blue grid lines and orange transformed samples over the shaded output density. On the right, the Jacobian log-determinant heatmap marks local compression in **red** (negative log-det, denser probability) and local expansion in **blue** (positive log-det, thinner probability), with exact numerical round-trip error printed underneath.\n\nRight now, the network uses only two coupling blocks, so each coordinate axis gets transformed only once and the grid shows gentle bending. Use the controls below (and drag the `Shear` handle on the left panel) to deepen the alternating coupling stack beyond two blocks so both axes warp each other across multiple stages while keeping every Jacobian strictly triangular.",
      tryPrompt: "Deepen the alternating coupling stack past two blocks and adjust the Shear handle to see stronger nonlinear grid warps across both axes.",
      presetPatch: { view: "flow", numLayers: 2, shearScale: 0.65, shiftAmp: 0.45 },
      canvasStage: "flow-coupling",
      visibleControls: ["view", "numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Stacking alternating affine coupling layers builds expressive invertible warps with linear-time triangular Jacobians.",
      whyExplanation: "You just composed deeper nonlinear density warps at linear $\\mathcal{O}(D)$ determinant cost. Each individual block freezes half of the coordinates and scales plus shifts the other half, giving a triangular Jacobian whose log-determinant is simply $\\sum s(z_1)$. Stacking three or more alternating blocks lets both axes transform one another repeatedly, bending the coordinate grid strongly while preserving exact closed-form inversion.",
      goal: {
        prompt: "Deepen the alternating RealNVP coupling stack beyond two blocks to build a multi-stage invertible warp.",
        hint: "Use the Coupling Layers control to stack additional alternating affine blocks on top of the two starter layers.",
        check: (sim) => sim.numLayers >= 3,
        progressText: (sim) => `Layers: ${sim.numLayers}/3`
      },
      formalization: {
        label: "RealNVP Coupling",
        formula: "y_{1:d} = x_{1:d}, \\quad y_{d+1:D} = x_{d+1:D} \\odot \\exp(s(x_{1:d})) + t(x_{1:d})",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "A 1,000-dimensional physics simulator swaps a dense neural layer for a RealNVP affine coupling layer to compute exact likelihoods. Why does the Jacobian determinant drop from prohibitive $\\mathcal{O}(D^3)$ cost to fast $\\mathcal{O}(D)$ cost?",
        options: [
          "Because freezing half the inputs makes the Jacobian block-triangular, so its determinant is simply the product of diagonal scale entries.",
          "Because affine coupling forces every neural weight matrix to be strictly orthogonal with determinant `1`.",
          "Because the coupling layer discards the second half of the coordinates during likelihood evaluation.",
          "Because the determinant is approximated by iterative gradient descent rather than evaluated exactly."
        ],
        correctIndex: 0,
        hint: "Check which partial derivatives $\\partial y_i / \\partial x_j$ are guaranteed to be zero in the coupling equations.",
        explanation: "Leaving $x_{1:d}$ unchanged sets the upper-right Jacobian block to zero and the upper-left block to the identity, making the full Jacobian triangular so its log-determinant equals the fast sum $\\sum s(x_{1:d})$."
      }
    },
    {
      id: "step-2",
      title: "Exact Jacobian and Round-Trip Inversion",
      body: "Step 1 showed how alternating coupling blocks bend space cleanly. Now let us stress-test volume distortion and exact analytical inversion across a deep 4-layer RealNVP stack. Because each block adds its own log-scale factor $s$ to the total log-determinant, stronger scaling carves intense **red** compression bands (where area shrinks and density spikes) alongside **blue** expansion bands on the right heatmap.\n\nIn iterative numerical solvers, extreme warping causes inversion errors to accumulate rapidly. Here, however, reversing an affine block requires only subtracting the shift $t$ and dividing by $\\exp(s)$, so `Max Round-Trip Err` stays near floating-point machine precision ($4 \\times 10^{-15}$, well below `1e-11`). Push the flow into intense local volume compression using the `Shear` handle or slider and confirm that exact inversion holds without numerical breakdown.",
      tryPrompt: "Drive the 4-layer flow into intense local volume compression with deep red Jacobian bands while verifying round-trip error stays near machine precision below 1e-11.",
      presetPatch: { view: "flow", numLayers: 4, shearScale: 1.15, shiftAmp: 0.85 },
      canvasStage: "flow-jacobian",
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Volume & Inversion",
          title: "Exact Jacobian Tracking & Round-Trip Precision",
          body: "In Step 1, alternating coupling layers warped a flat Gaussian lattice into curved geometry without losing invertibility. Because total probability mass is conserved, pinching a grid cell smaller (negative log-determinant, **red**) concentrates probability density higher, whereas stretching a cell wider (positive log-determinant, **blue**) dilutes density.\n\nWritten in inverse form on the formula card, $p_Y(y) = p_X(f^{-1}(y))|\\det(\\partial f^{-1}/\\partial y)|$ rescales the base density by that exact local area ratio. Better yet, inverting $x_2 = (y_2 - t(y_1)) \\exp(-s(y_1))$ needs zero iterative root-finding, recovering $x$ to floating-point precision even under steep shear. Next, you will push shear into strong compression and verify round-trip stability.",
          callout: "Notice the green Max Round-Trip Err readout staying near floating-point machine precision under steep warps."
        }
      ],
      visibleControls: ["view", "numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Closed-form affine coupling layers guarantee exact round-trip reconstruction and precise density rescaling even under steep warps.",
      whyExplanation: "You just verified exact analytical invertibility under extreme Jacobian compression. Amplifying shear magnifies the exponential scale $s$ across all four layers, driving deep red compression pockets where volume shrinks and probability density surges. Yet because inverse coupling only subtracts $t$ and divides by $\\exp(s)$, round-trip coordinate error stays near floating-point epsilon below `1e-11`.",
      goal: {
        prompt: "Push the 4-layer flow into strong local volume compression (deep red Jacobian bands) while confirming round-trip error stays below 1e-11.",
        hint: "Drag the Shear handle rightward (or raise the Shear Scale slider) to intensify local log-scale stretching and compression across the four blocks.",
        check: (sim) => sim.shearScale > 1.35,
        progressText: (sim) => `Shear: ${sim.shearScale.toFixed(2)}`
      },
      formalization: {
        label: "Change of Variables",
        formula: "x = f^{-1}(y), \\quad p_Y(y) = p_X(f^{-1}(y)) \\left| \\det \\frac{\\partial f^{-1}}{\\partial y} \\right|",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "While inspecting the Jacobian log-determinant heatmap of a 2D RealNVP flow, you spot a bright red pocket with $\\log|\\det(\\partial f/\\partial z)| = -3.0$. What is physically happening to probability mass mapped into that pocket?",
        options: [
          "Local area is compressed by a factor of $e^3 \\approx 20$, concentrating probability density roughly 20 times higher there.",
          "The forward transformation has folded over itself and become non-invertible at that location.",
          "Probability mass has leaked out of the distribution so the density integrates below `1`.",
          "The Gaussian base prior variance has collapsed to zero inside that region."
        ],
        correctIndex: 0,
        hint: "Apply mass conservation: if the same probability mass is squeezed into a smaller area, what happens to mass per unit area?",
        explanation: "A negative forward log-determinant means local area shrinks by $\\exp(-3)$, so by conservation of probability mass the output density scales up by $\\exp(+3) \\approx 20$ while remaining smoothly invertible."
      }
    },
    {
      id: "step-3",
      title: "beta-VAE Rate-Distortion Trade-off",
      body: "Steps 1 and 2 kept full ambient dimensionality so every layer stayed invertible. Now we switch to a **Variational Autoencoder** to study how a compressed latent bottleneck trades reconstruction accuracy against latent regularization. On the left, the auto-scaled blue curve traces the $\\beta$-VAE objective across $\\beta$ from `0.1` to `4.0`, with an orange dot marking your active weight above a draggable `Beta` handle.\n\nRight now, the model starts in heavy over-compression: the large KL multiplier penalizes every nat of latent information harshly, squashing the encoder posterior $q_\\phi(z \\mid x)$ tightly toward the centered prior $p(z)$ at the expense of blurry reconstructions. Relax the KL bottleneck out of heavy compression and settle into the balanced rate-distortion zone (at or modestly above the classic ELBO baseline where $\\beta = 1$, linked in [Lab M.6](#lab=em-variational-inference-ppca)) without under-regularizing into pure reconstruction mode.",
      tryPrompt: "Ease the heavily compressed VAE back into the balanced rate-distortion regime at or gently above the classic ELBO baseline without under-regularizing.",
      presetPatch: { view: "vae", beta: 2.6, latentSigma: 0.5, iwaeSamplesK: 1 },
      canvasStage: "vae-rate-distortion",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Flows to VAEs",
          title: "Amortized Inference and the Rate-Distortion Bottleneck",
          body: "Normalizing flows keep all $D$ input dimensions intact so every block stays bijective, yet images, audio, and robot states actually lie on much lower-dimensional manifolds. **Variational Autoencoders (VAEs)** exploit that structure by compressing data into a compact latent code $z$ through **amortized inference**, where one shared encoder $q_\\phi(z \\mid x)$ outputs posterior parameters for any input in a single pass.\n\nTraining maximizes a **rate-distortion** objective: reconstruction log-likelihood rewards accurate decoding (low distortion), while KL divergence in nats penalizes how much information $z$ carries beyond prior $p(z)$ (low rate). Weighting that KL term by $\\beta$ lets you sweep smoothly between sharp memorized reconstructions and strongly compressed latent codes. Next, you will bring an over-compressed VAE back into balance.",
          callout: "Lower beta favors sharper reconstruction; higher beta enforces tighter latent compression toward the prior."
        }
      ],
      visibleControls: ["view", "beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-beta"],
      takeaway: "The beta-VAE objective explicitly trades reconstruction fidelity against latent KL compression in nats.",
      whyExplanation: "You just navigated the VAE rate-distortion frontier directly. Starting under heavy KL regularization forces the encoder to throw away observation detail to stay close to the centered prior. Easing $\\beta$ back into the balanced zone at or gently above classic ELBO (`1.0` to `2.0`) restores reconstruction accuracy while still keeping the latent code organized instead of collapsing into an unregularized autoencoder.",
      goal: {
        prompt: "Relax the over-compressed VAE into the balanced rate-distortion zone at or modestly above the classic ELBO baseline.",
        hint: "Move the Beta handle leftward from heavy compression toward the classic ELBO weight of 1.0, stopping before dropping below 1.0 into under-regularized territory.",
        check: (sim) => sim.beta >= 1.0 && sim.beta <= 2.0,
        progressText: (sim) => `Beta: ${sim.beta.toFixed(2)}`
      },
      microCheck: {
        question: "A representation-learning team trains a $\\beta$-VAE with a very large KL weight ($\\beta = 4.0$) and notices that reconstructions turn blurry and identical across distinct inputs. What phenomenon is occurring?",
        options: [
          "The strong KL penalty forces $q_\\phi(z \\mid x)$ to collapse onto the prior $p(z)$ (posterior collapse), starving the decoder of input-specific information.",
          "The decoder has become strictly invertible like a RealNVP flow, losing compression capacity.",
          "Raising $\\beta$ disables the prior $p(z)$ and causes the encoder to overfit single pixels.",
          "The importance sample count $K$ automatically dropped to zero, halting gradient updates."
        ],
        correctIndex: 0,
        hint: "Check what happens to $D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))$ when its weight $\\beta$ dominates the reconstruction term.",
        explanation: "When $\\beta$ is too large, minimizing $\\beta D_{\\mathrm{KL}}$ dominates the objective, driving $q_\\phi(z \\mid x) \\approx p(z)$ regardless of $x$. Because $z$ carries almost zero nats about $x$, the decoder can only output an average blurry reconstruction."
      },
      formalization: {
        label: "beta-VAE Objective",
        formula: "\\mathcal{L}_{\\beta\\text{-VAE}} = \\mathbb{E}[\\log p_\\theta(x|z)] - \\beta D_{\\text{KL}}(q_\\phi(z|x) \\| p(z))",
        citations: ["kingma2014vae"]
      }
    },
    {
      id: "step-4",
      title: "IWAE Tightening Bound",
      body: "Step 3 explored single-sample ELBO ($K = 1$), where any mismatch between the Gaussian encoder $q_\\phi(z \\mid x)$ and the true posterior leaves a large gap beneath exact log marginal likelihood $\\log p(x)$. Now look at the right panel: the purple curve plots the **Importance Weighted Autoencoder (IWAE)** bound $\\mathcal{L}_K$ across sample counts $K \\in \\{1, 2, 4, 8, 16, 32\\}$, rising toward the dashed orange ceiling marking exact $\\log p(x) = -2.02$.\n\nAt $K = 1$, standard ELBO lags far behind at `-3.54`, and the starting setting on screen still leaves a visible gap below the dashed ceiling. Expand the multi-sample importance pool using the controls or the right drag handle until the blue marker enters the upper-sample regime and closes nearly the entire remaining inference gap.",
      tryPrompt: "Expand the importance-sample pool into the high-sample regime so the blue IWAE marker nearly meets the dashed orange log p(x) ceiling.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 8 },
      canvasStage: "vae-iwae",
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Single to Multi-Sample",
          title: "Closing the Inference Gap with Importance Weighting",
          body: "In Step 3, standard ELBO drew only one latent vector from encoder $q_\\phi(z \\mid x)$, so every single mismatched draw penalized the bound directly. **Importance Weighted Autoencoders (IWAE)** instead draw $K$ independent candidates and average their joint likelihood ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ *before* taking the logarithm.\n\nWhy does averaging inside the log tighten the bound? Because the logarithm is concave, **Jensen's inequality** proves that the log of an average always beats or equals the average of logs. High-weight draws naturally dominate poor draws inside the average, so expected $\\mathcal{L}_K$ climbs monotonically toward true $\\log p(x)$ (with tiny finite-sample Monte Carlo wobble across the 80 trials plotted here). Next, push the sample pool into the tight-bound regime.",
          callout: "Notice how steeply the purple IWAE curve climbs from $K = 1$ toward the dashed orange $\\log p(x)$ ceiling."
        }
      ],
      visibleControls: ["view", "iwaeSamplesK", "beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-iwae"],
      takeaway: "Averaging K importance ratios inside the logarithm monotonically tightens the expected marginal likelihood bound toward log p(x).",
      whyExplanation: "You just closed the variational inference gap using multi-sample importance weighting. Averaging $K$ joint-to-proposal density ratios before applying the concave logarithm reduces estimator variance inside the log, guaranteeing $\\mathcal{L}_{K'} \\ge \\mathcal{L}_K$ in expectation whenever $K' > K$. Moving into the upper-sample regime lifts the blue marker right onto the dashed $\\log p(x)$ ceiling (see [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)).",
      goal: {
        prompt: "Tighten the IWAE bound into the upper-sample regime where the blue marker closely hugs the dashed orange log p(x) ceiling.",
        hint: "Move the Importance Samples K control or right drag handle into the top two sample-count choices.",
        check: (sim) => sim.iwaeSamplesK >= 16,
        progressText: (sim) => `K: ${sim.iwaeSamplesK}`
      },
      formalization: {
        label: "IWAE Bound",
        formula: "\\mathcal{L}_K = \\mathbb{E}_{z_{1:K} \\sim q} \\left[ \\log \\frac{1}{K} \\sum_{k=1}^K \\frac{p(x, z_k)}{q(z_k|x)} \\right]",
        citations: ["kingma2014vae"]
      },
      microCheck: {
        question: "Why does the IWAE multi-sample objective $\\mathcal{L}_K$ tighten the variational lower bound on $\\log p(x)$ compared to averaging $K$ independent single-sample ELBO estimates?",
        options: [
          "Because averaging importance ratios *inside* the concave logarithm down-weights poor latent draws via Jensen's inequality, whereas averaging outside only reduces Monte Carlo noise around the same loose $\\mathcal{L}_1$ mean.",
          "Because increasing $K$ drops the KL regularization term completely from the VAE loss.",
          "Because multi-sample importance weighting converts the stochastic encoder into a deterministic point map.",
          "Because IWAE evaluates the true posterior $p(z \\mid x)$ directly without ever using the decoder likelihood."
        ],
        correctIndex: 0,
        hint: "Compare $\\mathbb{E}[\\log(\\frac{1}{K}\\sum w_k)]$ against $\\frac{1}{K}\\sum \\mathbb{E}[\\log w_k]$ using concavity of the logarithm.",
        explanation: "Averaging $K$ ELBO values outside the log leaves the expected bound stuck at $\\mathcal{L}_1$. Averaging the $K$ importance ratios inside the concave $\\log$ applies Jensen's inequality to yield a strictly tighter lower bound approaching $\\log p(x)$."
      }
    },
    {
      id: "step-5",
      title: "Normalizing-Flow Prior vs Gaussian Prior",
      body: "Now we combine normalizing flows (Steps 1 and 2) with VAEs (Steps 3 and 4) to cure the rigid Gaussian prior bottleneck. On the left, orange dots form two separated target posterior clusters (`Target q`), while hollow slate rings show a standard centered Gaussian prior (`Gauss`) wasting probability mass in the empty middle gap. On the right, horizontal bars compare `Gauss KL` (amber) against `Flow KL` (blue) and display the net `ELBO Gain` (green) in nats.\n\nRight now, the blue flow prior (`Flow Prior`) uses only a single coupling layer, so it can only bend along one coordinate axis and leaves most of the multimodal mismatch unresolved (only `+0.96` nats gained). Add alternating coupling flexibility using the controls or left handle until the blue flow prior splits cleanly onto both orange clusters and drives `ELBO Gain` above `1.8` nats.",
      tryPrompt: "Build a multi-layer normalizing-flow prior flexible enough to wrap both separated orange modes and lift Flow-Prior ELBO Gain substantially.",
      presetPatch: { view: "prior", numLayers: 1, shiftAmp: 1.15, shearScale: 0.8 },
      canvasStage: "flow-prior-vae",
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Flows Meet VAEs",
          title: "Solving the Gaussian Prior Bottleneck with Flow Priors",
          body: "Standard VAEs regularize every encoded latent toward one centered Gaussian bell curve, imposing an irreducible KL penalty whenever real data clusters into separated modes. Replacing that fixed prior with a RealNVP **flow prior** warps unimodal Gaussian noise into a curved, multi-peaked shape while preserving exact change-of-variables log-densities.\n\nEvery nat of KL divergence saved between the rigid Gaussian prior and the flexible flow prior translates directly into higher ELBO. Looking ahead to [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit), continuous-time diffusion models generalize both invertible flow warps and variational latent transitions into smooth stochastic differential trajectories. Next, watch how stacking alternating layers lets the flow prior split onto both orange clusters.",
          callout: "Watch the blue flow-prior cloud break out of the empty valley and cover both orange posterior modes."
        }
      ],
      visibleControls: ["view", "numLayers", "shiftAmp"],
      visibleLayers: ["prior"],
      focusHandles: ["handle-layers"],
      takeaway: "A multi-layer normalizing-flow prior splits unimodal Gaussian mass across separated posterior modes, eliminating prior-mismatch ELBO loss.",
      whyExplanation: "You just eliminated multimodal prior mismatch by uniting flows and VAEs. A single RealNVP coupling layer transforms only one coordinate axis, leaving the blue cloud misaligned with diagonally separated clusters (`+0.96` nats). Stacking alternating coupling layers lets both axes bend together onto both orange modes, cutting `Flow KL` sharply and lifting `ELBO Gain` well above `1.8` nats.",
      goal: {
        prompt: "Build a multi-layer flow prior that wraps both separated posterior modes and lifts Flow-Prior ELBO Gain above 1.8 nats.",
        hint: "A single coupling layer can only deform one axis; increase Coupling Layers so alternating warps can fold the blue prior cloud onto both orange clusters.",
        check: (sim) => {
          if (sim.view !== "prior") return false;
          const res = computeFlowPriorForSim(sim);
          return sim.numLayers >= 2 && res.elboGain > 1.8;
        },
        progressText: (sim) => {
          const res = computeFlowPriorForSim(sim);
          return `Layers: ${sim.numLayers} | ELBO Gain: +${res.elboGain.toFixed(2)} nats`;
        }
      },
      formalization: {
        label: "Flow-Prior KL Gain",
        formula: "\\Delta \\text{ELBO} = D_{\\text{KL}}(q(z|x) \\| p_{\\text{Gauss}}(z)) - D_{\\text{KL}}(q(z|x) \\| p_{\\text{Flow}}(z))",
        citations: ["dinh2017realnvp", "kingma2014vae"]
      },
      microCheck: {
        question: "A robot policy VAE encodes two distinct grasp strategies into two well-separated latent clusters, yet its standard Gaussian prior keeps producing a stubbornly high KL penalty. How does replacing the Gaussian prior with a RealNVP flow prior resolve this?",
        options: [
          "It removes the reconstruction likelihood term so only KL is optimized.",
          "It warps unimodal base Gaussian noise onto both separated latent clusters with exact log-densities, slashing prior-mismatch KL.",
          "It collapses both grasp clusters into one point by forcing encoder variance to zero.",
          "It disables gradient backpropagation through the latent bottleneck during training."
        ],
        correctIndex: 1,
        hint: "Think about what happens to $D_{\\mathrm{KL}}(q \\parallel p)$ when prior $p$ can split mass across both clusters instead of wasting density in the empty gap between them.",
        explanation: "An invertible normalizing-flow prior transforms a simple Gaussian into a multimodal prior matching the aggregate posterior, directly cutting prior-mismatch KL and lifting the ELBO."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "RealNVP Triangular Jacobian",
      kicker: "Invertible Blocks",
      question: "A team builds a normalizing flow over 512-dimensional sensor vectors and needs exact log-likelihoods at every training step. Why does RealNVP affine coupling avoid the $\\mathcal{O}(D^3)$ bottleneck of dense layers?",
      options: [
        "It enforces orthogonal weights via spectral normalization so every determinant equals `1`.",
        "It freezes half the coordinates and scales plus shifts the other half using only the frozen half, yielding a triangular Jacobian whose log-determinant is a linear sum.",
        "It drops the determinant correction term whenever input dimension exceeds `100`.",
        "It approximates the inverse map using 50 steps of conjugate gradient descent."
      ],
      correctIndex: 1,
      hint: "Look at the off-diagonal blocks of the Jacobian matrix when $y_1 = x_1$ ignores $x_2$.",
      explanation: "Leaving half the variables unchanged creates a block-triangular Jacobian whose determinant is the product of its diagonal entries, giving an exact $\\mathcal{O}(D)$ log-determinant and closed-form inverse."
    },
    {
      id: "quiz-2",
      title: "Change of Variables Conservation",
      kicker: "Density Conservation",
      question: "A 2D normalizing flow maps a base Gaussian patch of area `1.0` onto an output patch of area `0.25`. How must the change-of-variables formula adjust the probability density at the output point $y$?",
      options: [
        "Multiply the base density at $x = f^{-1}(y)$ by `4`, since the inverse Jacobian determinant $|\\det(\\partial f^{-1}/\\partial y)| = 1/0.25$ scales density inversely with local area.",
        "Divide the base density at $x = f^{-1}(y)$ by `4` because smaller output cells hold less probability.",
        "Leave the base density unchanged because smooth invertible maps never alter probability density values.",
        "Estimate the output density by averaging Euclidean distances to all training samples."
      ],
      correctIndex: 0,
      hint: "Remember baker's dough: squeezing the same mass into one-quarter the area makes mass per unit area four times denser.",
      explanation: "Conservation of probability mass requires $p_Y(y)\\,dy = p_X(x)\\,dx$, so shrinking area by a factor of `4` multiplies local density by $|\\det(\\partial f^{-1}/\\partial y)| = 4$."
    },
    {
      id: "quiz-3",
      title: "beta-VAE Rate-Distortion Balance",
      kicker: "Rate-Distortion",
      question: "In a $\\beta$-VAE, moving $\\beta$ downward from `3.0` to `1.0` noticeably sharpens decoded reconstructions while raising the latent KL rate in nats. Why does this shift occur?",
      options: [
        "Lowering $\\beta$ forces the latent code $z$ to become strictly deterministic with zero variance.",
        "Lowering $\\beta$ converts the encoder-decoder architecture into a bijective normalizing flow.",
        "Lowering $\\beta$ relaxes the rate penalty toward the prior, allowing $q_\\phi(z \\mid x)$ to transmit more nats about $x$ for lower reconstruction distortion.",
        "Lowering $\\beta$ drives the true data marginal likelihood $\\log p(x)$ upward."
      ],
      correctIndex: 2,
      hint: "Consider how scaling the KL term changes the relative price of encoding extra information in $z$.",
      explanation: "In the rate-distortion tradeoff, $\\beta$ sets the price of latent KL rate. Reducing $\\beta$ lets the encoder store richer input-specific information in $z$, reducing reconstruction error at the cost of higher KL divergence."
    },
    {
      id: "quiz-4",
      title: "IWAE vs Single-Sample ELBO",
      kicker: "Multi-Sample Bounds",
      question: "Suppose a Gaussian VAE encoder poorly matches a skewed true posterior $p(z \\mid x)$. What happens when you switch from standard ELBO ($K = 1$) to an IWAE bound with $K = 32$ latent draws?",
      options: [
        "The expected bound drops below $\\mathcal{L}_1$ because bad samples corrupt the average.",
        "The encoder no longer needs a decoder likelihood $p_\\theta(x \\mid z)$ during training.",
        "The latent dimension shrinks automatically by a factor of `32`.",
        "Averaging `32` importance ratios inside the concave logarithm down-weights poor draws and monotonically tightens the bound toward true $\\log p(x)$."
      ],
      correctIndex: 3,
      hint: "Recall Jensen's inequality applied to averaging importance weights inside $\\log$.",
      explanation: "Because $\\log$ is concave, averaging $K$ importance ratios $p(x, z_k)/q(z_k \\mid x)$ inside the logarithm produces a tighter lower bound $\\mathcal{L}_{32} \\ge \\mathcal{L}_1$ that approaches exact $\\log p(x)$ as $K \\to \\infty$."
    },
    {
      id: "quiz-5",
      title: "Flow Priors & Generative Continuum",
      kicker: "Unifying Models",
      question: "Why do modern generative architectures combine VAEs, normalizing flows, and continuous-time diffusion (as in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit) and [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)) rather than using a plain isotropic Gaussian prior for everything?",
      options: [
        "Plain Gaussian priors cannot be sampled on GPUs in parallel.",
        "Flexible flow priors and continuous-time trajectories eliminate multimodal prior mismatch while keeping compact latent manifolds and tractable training.",
        "Normalizing flows only operate on 1D scalar distributions and cannot scale past two variables.",
        "Diffusion models replace all probability densities with adversarial discriminators."
      ],
      correctIndex: 1,
      hint: "Think about combining the compact latent compression of VAEs with the multimodal expressivity of invertible maps and continuous trajectories.",
      explanation: "Latent compression avoids full ambient dimensionality while flow priors and latent diffusion eliminate rigid unimodal prior mismatch, unifying exact density geometry with scalable generative modeling."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Change of Variables Theorem and Measure Pushforward",
      category: "theory",
      markdown: "Given a diffeomorphism (smooth bijection with smooth inverse) $f: \\mathbb{R}^D \\to \\mathbb{R}^D$ mapping $z \\sim p_Z$ to $x = f(z)$, integrating any test function confirms probability mass conservation $p_X(x)\\,|dx| = p_Z(z)\\,|dz|$. The local volume ratio is the absolute Jacobian determinant $|\\det J_f(z)|$, yielding $\\log p_X(x) = \\log p_Z(f^{-1}(x)) - \\log|\\det J_f(f^{-1}(x))|$. Composing $L$ invertible blocks turns the total log-determinant into a simple sum across layers.",
      formula: "\\log p_X(x) = \\log p_Z(z_0) - \\sum_{l=1}^L \\log \\left| \\det \\frac{\\partial f_l}{\\partial z_{l-1}} \\right|",
      citations: ["dinh2017realnvp", "bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Block-Triangular Jacobians in RealNVP Coupling Layers",
      category: "architecture",
      markdown: "Splitting $z = (z_{1:d}, z_{d+1:D})$ and defining $x_{1:d} = z_{1:d}$ and $x_{d+1:D} = z_{d+1:D} \\odot \\exp(s(z_{1:d})) + t(z_{1:d})$ produces a $2 \\times 2$ block Jacobian whose upper-left block is $I_d$, upper-right block is $0$, and lower-right block is $\\operatorname{diag}(\\exp(s(z_{1:d})))$. The arbitrary neural sub-networks $s$ and $t$ appear only in the lower-left block and along the diagonal, so they never need to be inverted and can be deep ResNets or Transformers while keeping exact $\\mathcal{O}(D)$ determinant evaluation.",
      formula: "J = \\begin{pmatrix} I_d & 0 \\\\ \\frac{\\partial x_{d+1:D}}{\\partial z_{1:d}} & \\operatorname{diag}(\\exp(s(z_{1:d}))) \\end{pmatrix}, \\quad \\log|\\det J| = \\sum_{i=1}^{D-d} s_i(z_{1:d})",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "ELBO Decomposition, Rate-Distortion, and Reparameterization",
      category: "theory",
      markdown: "Starting from $\\log p_\\theta(x) = \\mathbb{E}_{q_\\phi(z|x)}[\\log \\frac{p_\\theta(x,z)}{q_\\phi(z|x)}] + D_{\\mathrm{KL}}(q_\\phi(z|x) \\parallel p_\\theta(z|x))$ shows that the ELBO gap equals the exact posterior approximation KL. To backpropagate low-variance gradients through stochastic latent sampling $z \\sim \\mathcal{N}(\\mu_\\phi(x), \\sigma_\\phi(x)^2)$, Kingma & Welling introduced the **reparameterization trick** $z = \\mu_\\phi(x) + \\sigma_\\phi(x) \\odot \\epsilon$ with $\\epsilon \\sim \\mathcal{N}(0, I)$, isolating randomness outside the gradient graph.",
      formula: "\\log p_\\theta(x) - \\mathcal{L}_{\\text{ELBO}} = D_{\\text{KL}}\\bigl(q_\\phi(z \\mid x) \\parallel p_\\theta(z \\mid x)\\bigr) \\ge 0",
      citations: ["kingma2014vae", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Monotonic Tightening of the IWAE Bound and Signal-to-Noise Tradeoff",
      category: "theory",
      markdown: "Defining the $K$-sample importance weight $w_k = p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ with $z_k \\stackrel{\\text{iid}}{\\sim} q_\\phi$, grouping $K$ draws into subsets of size $K-1$ and applying Jensen's inequality proves $\\mathcal{L}_1 \\le \\mathcal{L}_2 \\le \\dots \\le \\mathcal{L}_\\infty = \\log p_\\theta(x)$. An important systems nuance: while larger $K$ improves the decoder gradient by tightening the likelihood bound, standard IWAE can reduce the signal-to-noise ratio of encoder gradients $\\nabla_\\phi \\mathcal{L}_K$ unless paired with doubly reparameterized gradient estimators (DReG).",
      formula: "\\mathcal{L}_1 \\le \\mathcal{L}_2 \\le \\dots \\le \\mathcal{L}_K \\xrightarrow{K\\to\\infty} \\log p_\\theta(x)",
      citations: ["kingma2014vae", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Aggregate Posterior Mismatch and Prior Holes",
      category: "architecture",
      markdown: "Averaging the encoder across the dataset defines the **aggregate posterior** $q_\\phi(z) = \\mathbb{E}_{x \\sim p_{\\text{data}}}[q_\\phi(z \\mid x)]$. Decomposing the average KL term yields $\\mathbb{E}_{p_{\\text{data}}}[D_{\\mathrm{KL}}(q_\\phi(z|x) \\parallel p(z))] = I_q(x; z) + D_{\\mathrm{KL}}(q_\\phi(z) \\parallel p(z))$. Even with a perfect decoder, whenever $q_\\phi(z)$ is multimodal while $p(z) = \\mathcal{N}(0, I)$, the second term stays strictly positive and leaves **prior holes** that generate garbage samples. Fitting a normalizing flow $p_\\psi(z)$ directly slashes $D_{\\mathrm{KL}}(q_\\phi(z) \\parallel p_\\psi(z))$.",
      formula: "\\mathbb{E}_{p_{\\text{data}}}\\!\\left[D_{\\text{KL}}(q_\\phi(z|x) \\parallel p(z))\\right] = I_q(x; z) + D_{\\text{KL}}(q_\\phi(z) \\parallel p(z))",
      citations: ["kingma2014vae", "dinh2017realnvp"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Alternating Masks, Permutations, and 1x1 Invertible Convolutions",
      category: "architecture",
      markdown: "A single affine coupling block leaves half of the channels untouched, so composing identical masks would never modify those frozen channels. RealNVP alternates checkerboard and channel-wise binary masks between blocks; later architectures such as Glow generalize fixed swaps to learned invertible $1 \\times 1$ convolutions (LU-parameterized matrices) so every channel mixes smoothly across blocks while keeping determinant evaluation $\\mathcal{O}(C)$ per pixel.",
      formula: "f = f_L \\circ P_{L-1} \\circ \\dots \\circ P_1 \\circ f_1, \\quad P_l \\in \\mathrm{GL}(D)",
      citations: ["dinh2017realnvp", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Forward vs Inverse Density Evaluation and Bi-Lipschitz Conditioning",
      category: "systems",
      markdown: "Normalizing flows support two opposite directions: **density estimation** runs $z = f^{-1}(x)$ from data to base space, while **sampling** runs $x = f(z)$ from Gaussian noise to data. In RealNVP, both directions have identical $\\mathcal{O}(D)$ cost. In practice, unbounded $\\exp(s(z_1))$ can overflow float32 precision if $s$ grows large, so production implementations clamp scale outputs through a bounded nonlinearity such as $c \\cdot \\tanh(\\cdot)$ (as in this lab's kernel) to guarantee bi-Lipschitz stability.",
      formula: "s(u) = c \\cdot \\tanh(g_\\theta(u)) \\implies e^{-c} \\le \\left|\\frac{\\partial y_2}{\\partial x_2}\\right| \\le e^{c}",
      citations: ["dinh2017realnvp"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Floating-Point Round-Trip Stability vs Iterative Flow Solvers",
      category: "systems",
      markdown: "Computing $x_2 = (y_2 - t(y_1)) / \\exp(s(y_1))$ incurs only standard IEEE-754 float64 rounding errors around $10^{-15}$ unless $\\exp(s)$ becomes extreme and causes catastrophic cancellation in $y_2 - t$. By contrast, residual flows (i-ResNets) and continuous Neural ODEs require fixed-point Banach iterations or adaptive Runge-Kutta solvers to invert, introducing discretization mismatch between forward and backward passes that must be budgeted carefully.",
      formula: "\\|f^{-1}(f(x)) - x\\|_2 \\approx \\mathcal{O}\\!\\left(\\epsilon_{\\text{mach}} \\cdot e^{|s|_{\\max}}\\right)",
      citations: ["dinh2017realnvp", "holzschuh2023smdp"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Manifold Hypothesis and Why VAEs Beat Flows on High-Dim Compression",
      category: "architecture",
      markdown: "Because a diffeomorphism preserves topological dimension, a normalizing flow operating directly on $256 \\times 256 \\times 3$ images must carry all `196,608` coordinates through every layer, spending massive compute modeling sensor noise. A VAE maps data onto a compact $d \\ll D$ latent manifold, filtering high-frequency noise into the decoder likelihood $p_\\theta(x \\mid z)$. Modern latent diffusion models (such as Stable Diffusion and DiT) therefore pair a VAE compressor with a generative prior in latent space.",
      formula: "x \\in \\mathbb{R}^D \\xrightarrow{q_\\phi(z|x)} z \\in \\mathbb{R}^d \\xrightarrow{p_\\theta(x|z)} \\hat{x} \\in \\mathbb{R}^D, \\quad d \\ll D",
      citations: ["kingma2014vae", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Information-Theoretic Rate-Distortion Curve of beta-VAE",
      category: "theory",
      markdown: "Viewing a VAE as a lossy channel with rate $R = \\mathbb{E}[D_{\\mathrm{KL}}(q_\\phi(z|x) \\parallel p(z))]$ and distortion $D = -\\mathbb{E}[\\log p_\\theta(x|z)]$, the $\\beta$-VAE objective minimizes $D + \\beta R$, tracing the convex hull of achievable $(R, D)$ pairs with slope $-\\beta$. Setting $\\beta = 1$ maximizes the true marginal likelihood bound; $\\beta > 1$ enforces tighter information bottlenecks that can encourage axis-aligned disentanglement at the cost of higher distortion, while $\\beta < 1$ approaches a deterministic autoencoder.",
      formula: "\\min_{\\phi, \\theta} \\left( D(\\phi, \\theta) + \\beta R(\\phi) \\right), \\quad \\frac{\\partial D}{\\partial R} = -\\beta",
      citations: ["kingma2014vae", "bishop2006prml"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Exact Linear-Gaussian Benchmark for IWAE Convergence",
      category: "theory",
      markdown: "In this lab's linear-Gaussian testbed ($z \\sim \\mathcal{N}(0, 1)$, $x \\mid z \\sim \\mathcal{N}(az, \\sigma_{\\text{obs}}^2)$), the exact marginal density is $p(x) = \\mathcal{N}(0, a^2 + \\sigma_{\\text{obs}}^2)$, providing an analytical ground-truth ceiling $\\log p(x)$. When the encoder proposal $q(z)$ is offset from the exact posterior, single-sample ELBO pays the full forward-KL mismatch, whereas IWAE reweights $K$ draws via self-normalized importance sampling inside $\\log(\\frac{1}{K}\\sum w_k)$, shrinking bias as $\\mathcal{O}(1/K)$.",
      formula: "\\log p(x) - \\mathcal{L}_K \\approx \\frac{\\mathrm{Var}_q[w(z)]}{2K\\,p(x)^2} = \\mathcal{O}\\!\\left(\\frac{1}{K}\\right)",
      citations: ["kingma2014vae", "bishop2006prml"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "LogSumExp Implementation and Memory Cost of K-Sample IWAE",
      category: "systems",
      markdown: "Evaluating $\\mathcal{L}_K = \\log \\frac{1}{K} \\sum_{k=1}^K \\exp(\\log w_k)$ naively by exponentiating $\\log w_k$ underflows to zero whenever log-likelihoods reach hundreds of negative nats on images. Production code always computes $\\mathrm{LogSumExp}(\\log w_{1:K}) - \\log K$ by shifting by $m = \\max_k \\log w_k$. Memory and compute scale linearly with $K$ during training, so practitioners often use moderate $K$ (such as `5` to `16`) during training and larger $K$ (up to `5000`) at evaluation time to estimate test log-likelihood tightly.",
      formula: "\\mathcal{L}_K = m + \\log\\!\\left(\\frac{1}{K}\\sum_{k=1}^K e^{\\log w_k - m}\\right), \\quad m = \\max_k \\log w_k",
      citations: ["kingma2014vae"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Exact KL Computation Under a Learned Normalizing-Flow Prior",
      category: "theory",
      markdown: "With a standard Gaussian prior, $D_{\\mathrm{KL}}(q_\\phi(z|x) \\parallel p(z))$ has a closed-form formula. Replacing $p(z)$ with a RealNVP flow prior $p_\\psi(z) = p_0(f_\\psi^{-1}(z))|\\det J_{f_\\psi^{-1}}(z)|$ replaces the closed-form KL with a low-variance Monte Carlo estimate using the same reparameterized sample $z \\sim q_\\phi(z|x)$: $\\log q_\\phi(z|x) - \\log p_\\psi(z)$. Because RealNVP evaluates $\\log p_\\psi(z)$ exactly in one pass, the prior trains jointly end-to-end with the encoder and decoder.",
      formula: "D_{\\text{KL}}(q_\\phi \\parallel p_\\psi) = \\mathbb{E}_{z \\sim q_\\phi}\\!\\left[\\log q_\\phi(z|x) - \\log p_0(f_\\psi^{-1}(z)) - \\log\\left|\\det J_{f_\\psi^{-1}}(z)\\right|\\right]",
      citations: ["dinh2017realnvp", "kingma2014vae"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "From Discrete Flow Priors to Latent Diffusion and Continuous Flows",
      category: "architecture",
      markdown: "RealNVP flow priors demonstrate why expressive latent priors unlock huge ELBO gains on multimodal data, yet finite coupling stacks still pay topological constraints when separating distant modes cleanly. Continuous-time normalizing flows, score-based diffusion models, and Rectified Flows (explored next in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)) generalize discrete coupling blocks into continuous ODE/SDE velocity fields inside VAE latent space, forming the backbone of modern image, video, and robot-action foundation models.",
      formula: "\\frac{dz_t}{dt} = v_\\psi(z_t, t), \\quad \\frac{d \\log p(z_t)}{dt} = -\\nabla \\cdot v_\\psi(z_t, t)",
      citations: ["dinh2017realnvp", "song2021", "lippe2025uvadlc"]
    }
  ],

  initSim(params: LabParams): LabD2Sim {
    return toSimParams(params);
  },

  resetSim(sim: LabD2Sim, params: LabParams): void {
    Object.assign(sim, toSimParams(params));
  },

  getHud(sim: LabD2Sim, params: LabParams): HudMetric[] {
    syncSimWithParams(sim, params);
    const priorRes = computeFlowPriorForSim(sim);
    if (sim.view === "flow") {
      const res = computeAffineCouplingFlow({
        numLayers: sim.numLayers,
        shearScale: sim.shearScale,
        shiftAmp: sim.shiftAmp
      });
      return [
        { label: "Layers", value: String(sim.numLayers), tone: "blue" },
        { label: "Shear", value: sim.shearScale.toFixed(2), tone: "orange" },
        { label: "Round-Trip", value: res.maxRoundTripError.toExponential(1), tone: "green" },
        { label: "Flow ELBO Gain", value: `${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)}`, unit: "nats", tone: "purple" }
      ];
    } else if (sim.view === "vae") {
      const res = computeBetaVaeIwae({
        beta: sim.beta,
        latentSigma: sim.latentSigma,
        iwaeSamplesK: sim.iwaeSamplesK
      });
      return [
        { label: "Beta", value: sim.beta.toFixed(2), tone: "blue" },
        { label: "ELBO", value: res.elbo.toFixed(2), tone: "orange" },
        { label: "IWAE K", value: String(sim.iwaeSamplesK), tone: "purple" },
        { label: "Flow Gain", value: `${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)}`, unit: "nats", tone: "green" }
      ];
    } else {
      return [
        { label: "Layers", value: String(sim.numLayers), tone: "blue" },
        { label: "Gauss KL", value: priorRes.gaussPriorKl.toFixed(2), tone: "amber" },
        { label: "Flow KL", value: priorRes.flowPriorKl.toFixed(2), tone: "blue" },
        { label: "Flow ELBO Gain", value: `${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)}`, unit: "nats", tone: "green" }
      ];
    }
  },

  getHandles(safe: SafeRect, state: LabRenderState<LabD2Sim>): DragHandle[] {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTrack = getPanelTrack(panels.left);
    const rightTrack = getPanelTrack(panels.right);

    if (sim.view === "flow") {
      return [
        {
          id: "handle-shear",
          x: trackXFromValue(leftTrack, sim.shearScale, 0.1, 1.8),
          y: leftTrack.y,
          radius: leftTrack.radius,
          label: `Shear: ${sim.shearScale.toFixed(2)}`
        }
      ];
    }
    if (sim.view === "prior") {
      return [
        {
          id: "handle-layers",
          x: trackXFromValue(leftTrack, sim.numLayers, 1, 4),
          y: leftTrack.y,
          radius: leftTrack.radius,
          label: `Layers: ${sim.numLayers}`
        },
        {
          id: "handle-shift",
          x: trackXFromValue(rightTrack, sim.shiftAmp, 0.1, 1.6),
          y: rightTrack.y,
          radius: rightTrack.radius,
          label: `Shift: ${sim.shiftAmp.toFixed(2)}`
        }
      ];
    }
    const kIdx = Math.max(0, (VALID_KS as readonly number[]).indexOf(sim.iwaeSamplesK));
    return [
      {
        id: "handle-beta",
        x: trackXFromValue(leftTrack, sim.beta, 0.1, 4.0),
        y: leftTrack.y,
        radius: leftTrack.radius,
        label: `Beta: ${sim.beta.toFixed(2)}`
      },
      {
        id: "handle-iwae",
        x: trackXFromValue(rightTrack, kIdx, 0, VALID_KS.length - 1),
        y: rightTrack.y,
        radius: rightTrack.radius,
        label: `K: ${sim.iwaeSamplesK}`
      }
    ];
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabD2Sim): void {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true);
    const leftTrack = getPanelTrack(panels.left);
    const rightTrack = getPanelTrack(panels.right);

    if (handleId === "handle-shear") {
      const next = Math.round(valueFromTrackX(leftTrack, ctx.x, 0.1, 1.8) * 20) / 20;
      sim.shearScale = clamp(next, 0.1, 1.8);
      ctx.setParam?.("shearScale", sim.shearScale);
    } else if (handleId === "handle-beta") {
      const next = Math.round(valueFromTrackX(leftTrack, ctx.x, 0.1, 4.0) * 10) / 10;
      sim.beta = clamp(next, 0.1, 4.0);
      ctx.setParam?.("beta", sim.beta);
    } else if (handleId === "handle-iwae") {
      const nextIdx = clamp(
        Math.round(valueFromTrackX(rightTrack, ctx.x, 0, VALID_KS.length - 1)),
        0,
        VALID_KS.length - 1
      );
      sim.iwaeSamplesK = VALID_KS[nextIdx];
      ctx.setParam?.("iwaeSamplesK", sim.iwaeSamplesK);
    } else if (handleId === "handle-layers") {
      const next = clamp(Math.round(valueFromTrackX(leftTrack, ctx.x, 1, 4)), 1, 4);
      sim.numLayers = next;
      ctx.setParam?.("numLayers", next);
    } else if (handleId === "handle-shift") {
      const next = Math.round(valueFromTrackX(rightTrack, ctx.x, 0.1, 1.6) * 20) / 20;
      sim.shiftAmp = clamp(next, 0.1, 1.6);
      ctx.setParam?.("shiftAmp", sim.shiftAmp);
    }
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD2Sim>): void {
    syncSimWithParams(state.sim, state.params);
    const p = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const priorRes = computeFlowPriorForSim(p);

    const flowRes =
      p.view === "flow"
        ? computeAffineCouplingFlow({
            numLayers: p.numLayers,
            shearScale: p.shearScale,
            shiftAmp: p.shiftAmp
          })
        : null;
    const vaeRes =
      p.view === "vae"
        ? computeBetaVaeIwae({
            beta: p.beta,
            latentSigma: p.latentSigma,
            iwaeSamplesK: p.iwaeSamplesK
          })
        : null;

    const leftTitle =
      p.view === "flow"
        ? "RealNVP Density Flow"
        : p.view === "vae"
          ? "beta-VAE ELBO Curve"
          : "Flow Prior vs Target";
    const leftSub =
      p.view === "flow"
        ? `L=${p.numLayers} s=${p.shearScale.toFixed(2)}`
        : p.view === "vae"
          ? `beta=${p.beta.toFixed(2)} | ELBO ${vaeRes!.elbo.toFixed(2)}`
          : `L=${p.numLayers} layers`;

    const rightTitle =
      p.view === "flow"
        ? "Jacobian Log-Det"
        : p.view === "vae"
          ? "IWAE vs True Log p(x)"
          : "Prior KL & ELBO Gain";
    const rightSub =
      p.view === "flow"
        ? `Err ${flowRes!.maxRoundTripError.toExponential(1)}`
        : p.view === "vae"
          ? `K=${p.iwaeSamplesK} | ${vaeRes!.selectedIwaeBound.toFixed(2)}`
          : `${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)} nats`;

    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      leftTitle,
      leftSub,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      rightTitle,
      rightSub,
      p.view === "flow" ? PALETTE.blue : PALETTE.purple
    );

    const leftTrack = getPanelTrack(panels.left);
    const rightTrack = getPanelTrack(panels.right);

    ctx.save();
    if (p.view === "flow" && flowRes) {
      const isCompactL = left.h < 95;
      const padX = isCompactL ? 8 : 14;
      const railReserveL = isCompactL
        ? Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4))
        : Math.max(38, left.y + left.h - (leftTrack.y - leftTrack.radius - 28));
      const ox = left.x + padX;
      const oy = left.y + 4;
      const plotW = Math.max(40, left.w - padX * 2);
      const plotH = Math.max(28, left.h - 4 - railReserveL);

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(ox, oy, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, plotW, plotH);

      const gridN = 21;
      const cellW = plotW / (gridN - 1);
      const cellH = plotH / (gridN - 1);

      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, plotW, plotH);
      ctx.clip();

      flowRes.densityGrid.forEach((item, idx) => {
        const i = Math.floor(idx / gridN);
        const j = idx % gridN;
        const xPos = ox + i * cellW;
        const yPos = oy + plotH - j * cellH;
        const densNorm = Math.min(1, item.density * 1.5);
        const red = Math.floor(255 * (1 - densNorm));
        const blueVal = Math.floor(255 * densNorm);
        ctx.fillStyle = `rgba(${red}, 120, ${blueVal}, 0.35)`;
        ctx.fillRect(xPos - cellW * 0.5, yPos - cellH * 0.5, cellW + 0.5, cellH + 0.5);
      });

      ctx.strokeStyle = "rgba(42, 120, 214, 0.48)";
      ctx.lineWidth = 1.1;
      flowRes.warpedGridLines.forEach((line) => {
        ctx.beginPath();
        line.forEach((pt, idx) => {
          const px = ox + ((pt.x + 3.5) / 7.0) * plotW;
          const py = oy + plotH - ((pt.y + 3.5) / 7.0) * plotH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });

      ctx.fillStyle = PALETTE.orange;
      flowRes.transformedSamples.forEach((pt) => {
        const px = ox + ((pt[0] + 3.5) / 7.0) * plotW;
        const py = oy + plotH - ((pt[1] + 3.5) / 7.0) * plotH;
        ctx.beginPath();
        ctx.arc(px, py, isCompactL ? 2.2 : 3, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();

      drawSliderRail(ctx, leftTrack, PALETTE.blue, "0.1", "1.8");

      // Right panel: Log-Det heatmap + Round-Trip Error & Flow-Prior Gain readout
      const isCompactR = right.h < 95;
      const rPadX = isCompactR ? 8 : 14;
      const footerH = isCompactR ? 14 : 26;
      const rOx = right.x + rPadX;
      const rOy = right.y + 4;
      const rPlotW = Math.max(40, right.w - rPadX * 2);
      const rPlotH = Math.max(28, right.h - 4 - footerH);

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(rOx, rOy, rPlotW, rPlotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rOx, rOy, rPlotW, rPlotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rOx, rOy, rPlotW, rPlotH);
      ctx.clip();

      const rCellW = rPlotW / (gridN - 1);
      const rCellH = rPlotH / (gridN - 1);
      flowRes.logDetGrid.forEach((logDet, idx) => {
        const i = Math.floor(idx / gridN);
        const j = idx % gridN;
        const xPos = rOx + i * rCellW;
        const yPos = rOy + rPlotH - j * rCellH;
        const val = clamp(logDet / 4.0, -1, 1);
        const rColor = val < 0 ? Math.floor(255 * Math.abs(val)) : 30;
        const bColor = val > 0 ? Math.floor(255 * val) : 30;
        ctx.fillStyle = `rgba(${rColor}, 80, ${bColor}, 0.48)`;
        ctx.fillRect(xPos - rCellW * 0.5, yPos - rCellH * 0.5, rCellW + 0.5, rCellH + 0.5);
      });
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompactR
        ? "500 9px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "500 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      const gainFormatted = `${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)}`;
      const legendText =
        right.w < 300
          ? `Red: compress | Blue: expand | ${gainFormatted} nats`
          : `Red=Compress, Blue=Expand | Flow ELBO Gain: ${gainFormatted} nats`;
      ctx.fillText(legendText, rOx, rOy + rPlotH + 3, rPlotW);
      if (!isCompactR) {
        ctx.fillStyle = PALETTE.green;
        ctx.fillText(
          `Max Round-Trip Err: ${flowRes.maxRoundTripError.toExponential(2)} (< 1e-11)`,
          rOx,
          rOy + rPlotH + 16,
          rPlotW
        );
      }
    } else if (p.view === "vae" && vaeRes) {
      // Left panel: auto-scaled beta-VAE ELBO curve
      const isCompactL = left.h < 95;
      const padL = isCompactL ? 28 : 38;
      const padR = isCompactL ? 8 : 14;
      const railReserveL = isCompactL
        ? Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4))
        : Math.max(38, left.y + left.h - (leftTrack.y - leftTrack.radius - 28));
      const xLabelH = isCompactL ? 2 : 14;
      const ox = left.x + padL;
      const oy = left.y + 4;
      const plotW = Math.max(40, left.w - padL - padR);
      const plotH = Math.max(28, left.h - 4 - railReserveL - xLabelH);

      const elbos = vaeRes.betaCurve.map((c) => c.elbo);
      const minElbo = Math.min(...elbos);
      const maxElbo = Math.max(...elbos);
      const elboSpan = Math.max(0.5, maxElbo - minElbo);
      const elboLo = minElbo - elboSpan * 0.14;
      const elboHi = maxElbo + elboSpan * 0.14;

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(ox, oy, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, plotW, plotH);

      // Y-axis ticks (min, mid, max)
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(elboHi.toFixed(1), ox - 4, oy + 5);
      if (plotH >= 48) {
        ctx.fillText(((elboLo + elboHi) * 0.5).toFixed(1), ox - 4, oy + plotH * 0.5);
      }
      ctx.fillText(elboLo.toFixed(1), ox - 4, oy + plotH - 4);

      if (!isCompactL) {
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText("0.1", ox, oy + plotH + 2);
        ctx.fillText("beta=2.0", ox + ((2.0 - 0.1) / 3.9) * plotW, oy + plotH + 2);
        ctx.fillText("4.0", ox + plotW, oy + plotH + 2);
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, plotW, plotH);
      ctx.clip();

      ctx.strokeStyle = PALETTE.soft;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox, oy + plotH * 0.5);
      ctx.lineTo(ox + plotW, oy + plotH * 0.5);
      ctx.stroke();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      vaeRes.betaCurve.forEach((pt, idx) => {
        const px = ox + ((pt.beta - 0.1) / 3.9) * plotW;
        const py = oy + plotH - ((pt.elbo - elboLo) / Math.max(1e-6, elboHi - elboLo)) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = ox + ((p.beta - 0.1) / 3.9) * plotW;
      const curPt =
        vaeRes.betaCurve.reduce((best, cand) =>
          Math.abs(cand.beta - p.beta) < Math.abs(best.beta - p.beta) ? cand : best
        ) || vaeRes.betaCurve[0];
      const curPy = oy + plotH - ((curPt.elbo - elboLo) / Math.max(1e-6, elboHi - elboLo)) * plotH;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(curPx, curPy, isCompactL ? 4.5 : 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = PALETTE.white;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();

      drawSliderRail(ctx, leftTrack, PALETTE.blue, "0.1", "4.0");

      // Right panel: auto-scaled IWAE curve vs true log p(x)
      const isCompactR = right.h < 95;
      const rPadL = isCompactR ? 28 : 38;
      const rPadR = isCompactR ? 8 : 14;
      const railReserveR = isCompactR
        ? Math.max(12, right.y + right.h - (rightTrack.y - rightTrack.radius - 4))
        : Math.max(38, right.y + right.h - (rightTrack.y - rightTrack.radius - 28));
      const rXLabelH = isCompactR ? 2 : 14;
      const rOx = right.x + rPadL;
      const rOy = right.y + 4;
      const rPlotW = Math.max(40, right.w - rPadL - rPadR);
      const rPlotH = Math.max(28, right.h - 4 - railReserveR - rXLabelH);

      const iwaeVals = [...vaeRes.iwaeCurve.map((c) => c.bound), vaeRes.trueLogPx];
      const minBound = Math.min(...iwaeVals);
      const maxBound = Math.max(...iwaeVals);
      const boundSpan = Math.max(0.3, maxBound - minBound);
      const bLo = minBound - boundSpan * 0.16;
      const bHi = maxBound + boundSpan * 0.16;

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(rOx, rOy, rPlotW, rPlotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rOx, rOy, rPlotW, rPlotH);

      // Y-axis ticks (min, mid, max)
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(bHi.toFixed(2), rOx - 4, rOy + 5);
      if (rPlotH >= 48) {
        ctx.fillText(((bLo + bHi) * 0.5).toFixed(2), rOx - 4, rOy + rPlotH * 0.5);
      }
      ctx.fillText(bLo.toFixed(2), rOx - 4, rOy + rPlotH - 4);

      if (!isCompactR) {
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        VALID_KS.forEach((k, idx) => {
          const px = rOx + (idx / (VALID_KS.length - 1)) * rPlotW;
          ctx.fillText(`K=${k}`, px, rOy + rPlotH + 2);
        });
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(rOx, rOy, rPlotW, rPlotH);
      ctx.clip();

      const truePy = rOy + rPlotH - ((vaeRes.trueLogPx - bLo) / Math.max(1e-6, bHi - bLo)) * rPlotH;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(rOx, truePy);
      ctx.lineTo(rOx + rPlotW, truePy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      vaeRes.iwaeCurve.forEach((pt, idx) => {
        const kIdx = (VALID_KS as readonly number[]).indexOf(pt.k);
        const px = rOx + (kIdx / (VALID_KS.length - 1)) * rPlotW;
        const py = rOy + rPlotH - ((pt.bound - bLo) / Math.max(1e-6, bHi - bLo)) * rPlotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const selKIdx = (VALID_KS as readonly number[]).indexOf(p.iwaeSamplesK);
      const selPx = rOx + (selKIdx / (VALID_KS.length - 1)) * rPlotW;
      const selPt = vaeRes.iwaeCurve.find((c) => c.k === p.iwaeSamplesK) || vaeRes.iwaeCurve[0];
      const selPy = rOy + rPlotH - ((selPt.bound - bLo) / Math.max(1e-6, bHi - bLo)) * rPlotH;
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(selPx, selPy, isCompactR ? 4.5 : 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = PALETTE.white;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      if (rPlotH >= 52) {
        ctx.fillStyle = PALETTE.orange;
        ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText("log p(x)", rOx + rPlotW - 4, Math.max(rOy + 12, truePy - 2));
      }
      ctx.restore();

      drawSliderRail(ctx, rightTrack, PALETTE.purple, "K=1", "K=32");
    } else {
      // View === "prior": Flow-Prior VAE Gain vs Isotropic Gaussian Prior
      const isCompactL = left.h < 95;
      const padX = isCompactL ? 8 : 14;
      const railReserveL = isCompactL
        ? Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4))
        : Math.max(38, left.y + left.h - (leftTrack.y - leftTrack.radius - 28));
      const ox = left.x + padX;
      const oy = left.y + 4;
      const plotW = Math.max(40, left.w - padX * 2);
      const plotH = Math.max(28, left.h - 4 - railReserveL);

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(ox, oy, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, plotW, plotH);

      const mapX = (x: number) => ox + ((x + 3.8) / 7.6) * plotW;
      const mapY = (y: number) => oy + plotH - ((y + 2.8) / 5.6) * plotH;

      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, plotW, plotH);
      ctx.clip();

      // Crosshairs
      ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(mapX(0), oy);
      ctx.lineTo(mapX(0), oy + plotH);
      ctx.moveTo(ox, mapY(0));
      ctx.lineTo(ox + plotW, mapY(0));
      ctx.stroke();

      // Base isotropic Gaussian prior samples (hollow slate circles)
      ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
      ctx.lineWidth = 1.1;
      priorRes.baseSamples.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), isCompactL ? 2 : 2.6, 0, Math.PI * 2);
        ctx.stroke();
      });

      // Target bimodal posterior samples (orange dots)
      ctx.fillStyle = "rgba(235, 104, 52, 0.72)";
      priorRes.targetPoints.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), isCompactL ? 2.2 : 3, 0, Math.PI * 2);
        ctx.fill();
      });

      // Flow-warped prior samples (blue dots)
      ctx.fillStyle = "rgba(42, 120, 214, 0.85)";
      priorRes.warpedSamples.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), isCompactL ? 2.2 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      });

      if (plotH >= 48) {
        ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillStyle = PALETTE.orange;
        ctx.fillText("Target q", ox + 6, oy + 4);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText("Flow Prior", ox + 62, oy + 4);
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText("Gauss", ox + 132, oy + 4);
      }
      ctx.restore();

      drawSliderRail(ctx, leftTrack, PALETTE.blue, "L=1", "L=4");

      // Right panel: KL Bar Comparison + ELBO Gain
      const isCompactR = right.h < 95;
      const rPadX = isCompactR ? 10 : 18;
      const railReserveR = isCompactR
        ? Math.max(12, right.y + right.h - (rightTrack.y - rightTrack.radius - 4))
        : Math.max(38, right.y + right.h - (rightTrack.y - rightTrack.radius - 28));
      const rOx = right.x + rPadX;
      const rOy = right.y + 4;
      const rPlotW = Math.max(40, right.w - rPadX * 2);
      const rPlotH = Math.max(28, right.h - 4 - railReserveR);

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(rOx, rOy, rPlotW, rPlotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rOx, rOy, rPlotW, rPlotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rOx, rOy, rPlotW, rPlotH);
      ctx.clip();

      const maxKl = 8.5;
      const items = [
        { label: "Gauss KL", val: priorRes.gaussPriorKl, col: PALETTE.amber, signed: false },
        { label: "Flow KL", val: priorRes.flowPriorKl, col: PALETTE.blue, signed: false },
        { label: "ELBO Gain", val: priorRes.elboGain, col: priorRes.elboGain >= 0 ? PALETTE.green : PALETTE.red, signed: true }
      ];
      const gainStr = `${priorRes.elboGain >= 0 ? "+" : ""}${priorRes.elboGain.toFixed(2)}`;

      if (rPlotH >= 96) {
        const tickAxisH = 14;
        const slotH = (rPlotH - tickAxisH) / 3;
        const barW = Math.max(20, rPlotW - 20);
        items.forEach((it, idx) => {
          const sy = rOy + idx * slotH + Math.max(4, slotH * 0.16);
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "600 11px Inter, sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          const valStr = it.signed ? `${gainStr} nats` : `${it.val.toFixed(2)} nats`;
          ctx.fillText(`${it.label}: ${valStr}`, rOx + 10, sy);

          const mag = Math.abs(it.val);
          const fillW = mag < 1e-6 ? 0 : barW * clamp(mag / maxKl, 0, 1);
          const barTop = sy + 15;
          const barH = Math.min(13, Math.max(7, slotH - 23));
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(rOx + 10, barTop, barW, barH);
          ctx.fillStyle = it.col;
          ctx.fillRect(rOx + 10, barTop, fillW, barH);
        });

        // Fixed x-ticks for [0..8.5] nats
        const tickY = rOy + rPlotH - 11;
        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8.5px ui-monospace, monospace";
        ctx.textBaseline = "top";
        const klTicks = [
          { v: 0, label: "0", align: "left" as const },
          { v: 4.25, label: "4.2", align: "center" as const },
          { v: 8.5, label: "8.5", align: "right" as const }
        ];
        klTicks.forEach((t) => {
          if (barW < 70 && t.v === 4.25) return;
          ctx.textAlign = t.align;
          const tx = rOx + 10 + (t.v / maxKl) * barW;
          ctx.fillText(t.label, tx, tickY);
        });
      } else {
        const colW = rPlotW / 3;
        items.forEach((it, idx) => {
          const cx = rOx + idx * colW + 6;
          const cw = Math.max(16, colW - 12);
          ctx.fillStyle = PALETTE.sub;
          ctx.font = "600 9px Inter, sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          const shortVal = it.signed ? gainStr : it.val.toFixed(2);
          ctx.fillText(`${it.label}: ${shortVal}`, cx, rOy + 4);

          const barTop = rOy + 17;
          const barH = Math.min(8, Math.max(4, rPlotH - 20));
          const mag = Math.abs(it.val);
          const fillW = mag < 1e-6 ? 0 : cw * clamp(mag / maxKl, 0, 1);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(cx, barTop, cw, barH);
          ctx.fillStyle = it.col;
          ctx.fillRect(cx, barTop, fillW, barH);
        });
      }
      ctx.restore();

      drawSliderRail(ctx, rightTrack, PALETTE.purple, "0.1", "1.6");
    }

    ctx.restore();

    const handles = labD2VaeNormalizingFlows.getHandles!(safe, state);
    handles.forEach((h) => {
      const targetBounds = h.id === "handle-iwae" || h.id === "handle-shift" ? right : left;
      const accent = h.id === "handle-iwae" || h.id === "handle-shift" ? PALETTE.purple : PALETTE.blue;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id || isHandleFocused(state, h.id),
        active: state.activeHandle === h.id,
        accent,
        bounds: targetBounds
      });
    });
  },

  Inspector: LabD2Inspector
};
