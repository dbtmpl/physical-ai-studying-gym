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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: VAE & Flows",
      body: "How do generative models turn simple random noise into rich, structured distributions like images, audio, or robot motions while still knowing the exact probability of every sample? In this lab, you will explore two foundational generative families: invertible warps called **normalizing flows** and compressed latent bottlenecks called **Variational Autoencoders (VAEs)**, before uniting them. We care because these exact density rules and variational bounds underpin modern latent diffusion and probabilistic physics models.",
      callout: "Variational autoencoders, importance weighted bounds, and exact RealNVP invertible density flows",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Invertible Geometry",
      title: "Stretching Probability Without Losing Mass",
      body: "Picture rolling and pinching a lump of baker's dough. Wherever you pinch it narrower, mass packs denser; wherever you stretch it wider, mass spreads thinner, yet total mass never changes. A **normalizing flow** applies that exact conservation law to probability by pushing a simple Gaussian variable $z$ through a smooth invertible map $x = f(z)$.\n\nThat gives the **change-of-variables rule**, $p(x) = p(z) |\\det(\\partial f/\\partial z)|^{-1}$, where $|\\det(\\partial f/\\partial z)|$ is the **Jacobian determinant** measuring local volume stretch. Gut-check the extremes: if a cell shrinks to half its area (`0.5`), density doubles (`2x`); if area stays `1`, density is unchanged. Unlike Energy-Based Models in [Lab D.1](#lab=mcmc-gibbs-hmc-ebm-langevin), flows avoid an intractable partition function $Z$ and yield exact likelihoods directly. On the left, one coupling layer warps blue grid lines and orange samples; on the right, the Jacobian log-determinant heatmap colors compressed zones **red** (denser) and stretched zones **blue** (thinner). Next, we make that determinant fast in high dimensions.",
      callout: "Conserving total probability mass links local volume compression directly to higher output density.",
      presetPatch: { view: "flow", numLayers: 1, shearScale: 0.4, shiftAmp: 0.3 }
    },
    {
      id: "intro-2",
      kicker: "Triangular Coupling",
      title: "RealNVP Affine Coupling Layers",
      body: "Slide 1 showed that normalizing flows need the Jacobian determinant $|\\det(\\partial f/\\partial z)|$ to compute exact densities. Here is the catch: a general dense $D \\times D$ determinant costs $\\mathcal{O}(D^3)$ operations, which explodes on images or physics fields.\n\nHow do we dodge that cubic wall? Split the coordinates into two halves, $(z_1, z_2)$, and freeze the first half completely ($x_1 = z_1$). Then scale and shift the second half using neural networks that look *only* at the frozen half: $x_2 = z_2 \\odot \\exp(s(z_1)) + t(z_1)$, where $s$ sets log-scale, $t$ sets shift, and $\\odot$ means elementwise multiplication. This clever block is **RealNVP affine coupling**.\n\nBecause $x_1$ ignores $z_2$, the Jacobian matrix is strictly **triangular**, so its log-determinant collapses to the fast linear sum $\\sum s(z_1)$. Even better, reversing the block needs one simple subtraction and division without ever inverting networks $s$ or $t$. On screen, 3 alternating blocks bend both axes while keeping round-trip error below $10^{-11}$. Next, we ask what happens when real data lives on a thin low-dimensional manifold.",
      callout: "Triangular affine coupling delivers exact densities and closed-form inverses in a single fast pass.",
      presetPatch: { view: "flow", numLayers: 3, shearScale: 0.9, shiftAmp: 0.6 }
    },
    {
      id: "intro-3",
      kicker: "Amortized Inference",
      title: "Variational Autoencoders & Rate-Distortion",
      body: "Slides 1 and 2 kept all $D$ coordinates alive at every layer so every step stayed invertible. That wastes capacity when real images or robot motions actually live on a much smaller hidden manifold.\n\nA **Variational Autoencoder (VAE)** compresses each observation $x$ into a compact latent code $z$. Instead of running a slow optimization loop for every input, one shared encoder $q_\\phi(z \\mid x)$ predicts a Gaussian latent belief in a single pass (a trick called **amortized inference**), and a decoder $p_\\theta(x \\mid z)$ reconstructs $x$.\n\nBecause exact $\\log p(x)$ is intractable, VAEs maximize a safe lower floor called the **Evidence Lower Bound (ELBO)**. It balances two competing goals: reconstruction accuracy versus the KL divergence $D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))$ in **nats** (natural-log information units, where one nat equals about `1.44` bits). Weighting that KL rate by $\\beta$ gives $\\mathcal{L}_{\\beta\\text{-VAE}} = \\mathbb{E}[\\log p_\\theta(x \\mid z)] - \\beta D_{\\mathrm{KL}}$. Quick gut check: larger $\\beta$ charges more per nat of latent detail, trading sharper reconstructions for tighter prior compression on the left plot. Next, we tighten that lower bound using multiple latent draws.",
      callout: "Visit [Lab M.1](#lab=bayes-decision-kl-divergence) and [Lab M.6](#lab=em-variational-inference-ppca) for KL divergence and ELBO derivations.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.5, iwaeSamplesK: 1 }
    },
    {
      id: "intro-4",
      kicker: "Multi-Sample Bounds",
      title: "Importance Weighted Autoencoders",
      body: "Slide 3 introduced the standard VAE lower bound, which draws only a single latent sample ($K = 1$) per example. Whenever a simple Gaussian encoder $q_\\phi(z \\mid x)$ misses curved parts of the true posterior $p(z \\mid x)$, unlucky single draws drag the bound below exact $\\log p(x)$. That shortfall is the **inference gap**, a variational approximation artifact of the restricted encoder.\n\nHow do we shrink that gap without changing the encoder family? Draw $K$ independent candidates ($K = 1..32$) and average their density ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ *inside* the logarithm to form $\\mathcal{L}_K$. This multi-sample objective defines an **Importance Weighted Autoencoder (IWAE)**.\n\nBecause the logarithm curves downward (it is concave), good latent draws rescue poor ones inside the average, guaranteeing expected $\\mathcal{L}_K$ climbs monotonically toward $\\log p(x)$. On the right, the purple $\\mathcal{L}_K$ curve rises from `-3.54` at $K = 1$ almost to the dashed orange $\\log p(x)$ ceiling at `-2.02`. Next, we fix the second VAE mismatch: a rigid single-peaked prior.",
      callout: "See [Lab 2.6](#lab=probabilistic-inverse-flows-smdp) for related inverse-flow bounds in physical inference.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 16 }
    },
    {
      id: "intro-5",
      kicker: "Flow-Prior Bridge",
      title: "Replacing Rigid Gaussian Priors",
      body: "Slide 4 tightened the encoder bound with multi-sample weighting, yet standard VAEs still hit a second wall: **prior mismatch**. Real data often groups into separated latent islands, whereas a centered Gaussian prior piles its peak into the empty valley between islands, forcing an unavoidable KL penalty.\n\nUniting Slides 2 and 3 solves both bottlenecks at once. Keep the VAE's compact latent space, but swap its rigid Gaussian prior for a RealNVP **normalizing-flow prior** that warps Gaussian noise onto separated clusters with exact log-densities.\n\nLook at both panels right now. On the left, orange dots mark bimodal `Target q`, hollow slate rings show centered `Gauss` stranded in the empty gap, and blue dots show a 2-layer `Flow Prior` wrapping both islands. On the right, amber `Gauss KL` (`3.65` nats) falls to blue `Flow KL` (`1.22` nats), lifting green `ELBO Gain` to `+2.43` nats. Continuous-time diffusion in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit) extends these exact flow and variational ideas into smooth differential trajectories. Next, you take the controls.",
      callout: "Flow priors unite normalizing flows and VAEs, eliminating multimodal prior-mismatch KL loss.",
      presetPatch: { view: "prior", numLayers: 2, shiftAmp: 1.15, shearScale: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "RealNVP Affine Coupling Layers",
      body: "Slide 2 showed how RealNVP affine coupling layers achieve linear-time $\\mathcal{O}(D)$ triangular Jacobians by freezing half of the coordinates inside each block. On the left, a 2D Gaussian lattice passes through a 2-layer stack (`Layers = 2`, `Shear = 0.65`), plotting warped blue grid lines and orange samples over the output density.\n\nOn the right, the Jacobian log-determinant heatmap shows mild **red** compression and **blue** expansion bands. Exact `Round-Trip` error sits near `2.5e-16`.\n\nA student inspects this 2-layer baseline and argues that since two alternating blocks already touch both coordinate axes once, deeper stacks should not noticeably enrich the nonlinear warp without breaking exact triangular invertibility. Test that claim by moving into a deeper multi-stage composition beyond two blocks while monitoring both the warped grid and round-trip error.",
      tryPrompt: "Test whether two alternating blocks exhaust nonlinear expressivity by moving into a multi-stage composition beyond two layers while checking round-trip accuracy.",
      presetPatch: { view: "flow", numLayers: 2, shearScale: 0.65, shiftAmp: 0.45 },
      canvasStage: "flow-coupling",
      visibleControls: ["view", "numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Stacking alternating affine coupling layers builds expressive invertible warps with linear-time triangular Jacobians.",
      whyExplanation: "You just saw why depth matters in alternating coupling flows. In a 2-layer stack, each coordinate half is updated only once, restricting cross-axis interaction.\n\nComposing three or more alternating blocks lets both axes repeatedly transform one another into richer curved densities. Meanwhile, the total log-determinant stays a fast linear sum $\\sum_l \\sum_i s^{(l)}_i$ and exact round-trip inversion holds near machine precision. The honest tradeoff is linearly higher $\\mathcal{O}(L \\cdot D)$ depth compute and the topological constraint of preserving ambient dimension.",
      goal: {
        prompt: "Move beyond the two-layer baseline into a deeper multi-stage invertible composition.",
        hint: "In a 2-layer alternating block, each coordinate half is updated only once; what happens to cross-axis grid warping and total log-determinant when additional alternating blocks are composed?",
        check: (sim) => sim.numLayers >= 3,
        progressText: (sim) => `Layers: ${sim.numLayers}/3`
      },
      formalization: {
        label: "RealNVP Coupling",
        formula: "y_{1:d} = x_{1:d}, \\quad y_{d+1:D} = x_{d+1:D} \\odot \\exp(s(x_{1:d})) + t(x_{1:d})",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "Suppose an engineer stacks four RealNVP affine coupling layers but forgets to alternate coordinate masks, freezing $x_{1:d}$ in every single layer. What fails in the composed transformation?",
        options: [
          "The Jacobian matrix ceases to be triangular and determinant cost jumps to $\\mathcal{O}(D^3)$.",
          "The first half $x_{1:d}$ remains strictly equal to its raw Gaussian base input across all four layers, collapsing cross-axis expressivity.",
          "The map becomes non-invertible because repeated exponentials cannot be divided out.",
          "The log-determinant becomes zero identically across the entire domain."
        ],
        correctIndex: 1,
        hint: "If the coordinate mask never swaps, how does $x_{1:d}$ change across $y^{(1)}_{1:d} = x_{1:d}$, $y^{(2)}_{1:d} = y^{(1)}_{1:d}$, and subsequent layers?",
        explanation: "Without alternating masks (or invertible permutations like Glow's $1 \\times 1$ convolutions), the frozen partition passes straight through unchanged to the output, preventing the flow from shaping the joint distribution of $x_{1:d}$."
      }
    },
    {
      id: "step-2",
      title: "Exact Jacobian and Round-Trip Inversion",
      body: "Step 1 showed how alternating coupling blocks compose richer nonlinear warps. On screen, we now start with a 4-layer stack (`Shear = 1.15`) showing crisp **red** compression pockets and **blue** expansion bands on the Jacobian heatmap, while exact `Round-Trip` error sits at `4.1e-15`.\n\nAn engineer familiar with iterative fixed-point and Neural ODE solvers raises a warning. They claim that pushing a 4-layer flow into intense local volume compression (deep red negative log-determinant pockets) will make inversion unstable and blow up round-trip coordinate error past `1e-11`.\n\nStress-test that warning by driving the 4-layer map into strong local volume compression and checking whether exact inversion holds.",
      tryPrompt: "Stress-test the iterative-solver warning by driving the 4-layer flow into intense local volume compression while checking whether round-trip error breaks down.",
      presetPatch: { view: "flow", numLayers: 4, shearScale: 1.15, shiftAmp: 0.85 },
      canvasStage: "flow-jacobian",
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Volume & Inversion",
          title: "Exact Jacobian Tracking & Round-Trip Precision",
          body: "In Step 1, alternating coupling layers warped a flat Gaussian lattice into curved geometry without losing invertibility. Because total probability mass is conserved, pinching a grid cell smaller (negative log-determinant, **red**) packs probability density higher, while stretching a cell wider (positive log-determinant, **blue**) thins it out.\n\nWritten in inverse form on the formula card, $p_Y(y) = p_X(f^{-1}(y))|\\det(\\partial f^{-1}/\\partial y)|$ rescales the base density by that exact local area ratio. Better yet, reversing each block via $x_2 = (y_2 - t(y_1)) \\exp(-s(y_1))$ needs zero iterative root-finding, recovering $x$ to floating-point precision even under steep warps. Next, stress-test that inversion claim under strong compression.",
          callout: "Closed-form affine inversion recovers base coordinates near machine precision without iterative root-finding."
        }
      ],
      visibleControls: ["view", "numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Closed-form affine coupling layers guarantee exact round-trip reconstruction and precise density rescaling even under steep warps.",
      whyExplanation: "You just refuted the iterative-breakdown warning for affine coupling layers. Intensifying shear amplifies local log-scale $s$ across all four layers, carving deep red compression pockets where volume shrinks and density spikes.\n\nBecause reversing each block only evaluates $x_2 = (y_2 - t(y_1)) / \\exp(s(y_1))$ in closed form with no root-finding, `Round-Trip` error stays near IEEE-754 float64 precision (`< 1e-11`). The real systems guardrail is bounding $s$ (for example with $c\\tanh$) so $\\exp(s)$ never overflows float32.",
      goal: {
        prompt: "Drive the 4-layer flow into intense local volume compression (deep red Jacobian bands) to test round-trip stability.",
        hint: "Which warp parameter intensifies the exponential scale factor $s(z_1)$ inside each coupling block, and why does inverting $x_2 = (y_2 - t)/\\exp(s)$ stay accurate under steep compression?",
        check: (sim) => sim.shearScale > 1.35,
        progressText: (sim) => `Shear: ${sim.shearScale.toFixed(2)}`
      },
      formalization: {
        label: "Change of Variables",
        formula: "x = f^{-1}(y), \\quad p_Y(y) = p_X(f^{-1}(y)) \\left| \\det \\frac{\\partial f^{-1}}{\\partial y} \\right|",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "On the Jacobian log-determinant heatmap of a 2D RealNVP flow, a bright red pocket reads $\\log|\\det(\\partial f/\\partial z)| = -3.0$. How does the output probability density $p_X(x)$ compare to the base density $p_Z(z)$ at that point?",
        options: [
          "Output density drops by a factor of $e^3 \\approx 20$ because negative log-det reduces probability.",
          "Output density surges by a factor of $e^3 \\approx 20$, because compressing local area by $e^{-3}$ packs conserved probability mass `20x` tighter.",
          "Output density decreases additively by `3.0` while total integral falls below `1`.",
          "The mapping has folded onto itself and lost invertibility where log-det turns negative."
        ],
        correctIndex: 1,
        hint: "Plug $\\log|\\det(\\partial f/\\partial z)| = -3.0$ into $\\log p_X(x) = \\log p_Z(z) - \\log|\\det(\\partial f/\\partial z)|$; what happens to the minus signs?",
        explanation: "A negative forward log-determinant means local area shrinks by $e^{-3}$ (still strictly positive, so smoothly invertible). Subtracting $-3.0$ adds $+3.0$ to $\\log p_X(x)$, multiplying density by $e^3 \\approx 20$."
      }
    },
    {
      id: "step-3",
      title: "beta-VAE Rate-Distortion Trade-off",
      body: "Steps 1 and 2 kept all ambient dimensions intact so every layer stayed invertible. Now we switch to a **Variational Autoencoder** to study how a compressed bottleneck balances reconstruction against latent regularization.\n\nOn the left, the blue curve plots the $\\beta$-VAE objective across $\\beta \\in [0.1, 4.0]$. An orange marker starts at $\\beta = 2.60$, representing heavy KL over-compression (`ELBO = -2.03`, single-sample $K = 1$).\n\nOne teammate argues that maximizing KL compression ($\\beta \\gg 1$) always produces a better representation. Another suggests dropping $\\beta$ near `0.1` to lift the objective above `-2.0` and get an even tighter lower bound on $\\log p(x)$. Examine both claims on the curve and find the balanced regime that eases heavy over-compression while keeping a valid variational lower bound on $\\log p(x)$.",
      tryPrompt: "Locate the balanced rate-distortion regime that eases heavy over-compression while preserving a valid variational lower bound on log marginal likelihood.",
      presetPatch: { view: "vae", beta: 2.6, latentSigma: 0.5, iwaeSamplesK: 1 },
      canvasStage: "vae-rate-distortion",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Flows to VAEs",
          title: "Amortized Inference and the Rate-Distortion Bottleneck",
          body: "Normalizing flows keep all $D$ input dimensions alive so every block stays invertible, yet images, audio, and robot states actually lie on much smaller manifolds. **Variational Autoencoders (VAEs)** exploit that structure by compressing data into a compact latent code $z$ through one shared encoder $q_\\phi(z \\mid x)$ (**amortized inference**).\n\nTraining maximizes a **rate-distortion** objective. Reconstruction log-likelihood rewards accurate decoding (low distortion), while KL divergence in nats charges for how much information $z$ carries beyond prior $p(z)$ (low rate).\n\nWeighting that KL term by $\\beta$ sweeps smoothly between sharp memorized reconstructions and strongly compressed latent codes. Next, test both extremes of that tradeoff.",
          callout: "Lower beta favors sharper reconstruction; higher beta enforces tighter latent compression toward the prior."
        }
      ],
      visibleControls: ["view", "beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-beta"],
      takeaway: "The beta-VAE objective explicitly trades reconstruction fidelity against latent KL compression in nats.",
      whyExplanation: "You just navigated both sides of the $\\beta$-VAE rate-distortion frontier. Heavy penalties ($\\beta \\gg 2$) push $q_\\phi(z \\mid x)$ onto $p(z)$ (**posterior collapse**), starving the decoder of input detail. Meanwhile, setting $\\beta < 1$ under-weights the KL term so $\\mathcal{L}_{\\beta\\text{-VAE}}$ is no longer guaranteed to stay below $\\log p(x)$.\n\nOperating in the balanced zone ($1.0 \\le \\beta \\le 2.0$) preserves a valid lower bound ($D_{\\mathrm{KL}} \\ge 0 \\implies \\mathcal{L}_{\\beta\\text{-VAE}} \\le \\mathcal{L}_{\\text{ELBO}} \\le \\log p(x)$) while keeping reconstructions sharp, trading generative likelihood against axis-aligned disentanglement.",
      goal: {
        prompt: "Find the balanced rate-distortion regime at or modestly above the valid classic ELBO bound without heavy over-compression.",
        hint: "What happens to the validity of $\\mathcal{L}_{\\beta\\text{-VAE}} \\le \\log p(x)$ when $\\beta < 1$, and what happens to latent information (posterior collapse) when $\\beta$ stays far above `2.0`?",
        check: (sim) => sim.beta >= 1.0 && sim.beta <= 2.0,
        progressText: (sim) => `Beta: ${sim.beta.toFixed(2)}`
      },
      microCheck: {
        question: "A student lowers $\\beta$ from `1.0` to `0.2`, sees $\\mathcal{L}_{\\beta\\text{-VAE}}$ jump higher than the classic ELBO, and claims they found a strictly tighter valid lower bound on $\\log p(x)$. What is the flaw in their claim?",
        options: [
          "Lowering $\\beta$ forces $D_{\\mathrm{KL}}$ to become negative, shrinking the objective.",
          "Lowering $\\beta$ triggers severe posterior collapse, reducing reconstruction accuracy.",
          "Because $\\beta < 1$ under-penalizes the nonnegative KL rate term, $\\mathcal{L}_{\\beta\\text{-VAE}}$ can exceed true $\\log p(x)$ and is no longer a valid variational lower bound.",
          "The ELBO only exists for normalizing flows, never for VAEs."
        ],
        correctIndex: 2,
        hint: "When $\\beta < 1$, what is the sign of $(1 - \\beta) D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))$ added on top of the classic ELBO, and can the sum stay guaranteed below $\\log p(x)$?",
        explanation: "Because $D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z)) \\ge 0$, $\\mathcal{L}_{\\beta\\text{-VAE}} \\le \\mathcal{L}_{\\text{ELBO}} \\le \\log p(x)$ holds only for $\\beta \\ge 1$. For $\\beta < 1$, the objective adds $(1 - \\beta)D_{\\mathrm{KL}} > 0$ above the ELBO and can overshoot true $\\log p(x)$."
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
      body: "Step 3 examined single-sample ELBO ($K = 1$), where encoder mismatch leaves an inference gap beneath exact $\\log p(x)$. On the right panel, the purple curve traces the **Importance Weighted Autoencoder (IWAE)** bound $\\mathcal{L}_K$ across $K \\in \\{1, 2, 4, 8, 16, 32\\}$ approaching the dashed orange ceiling at $\\log p(x) = -2.02$. Right now, $K = 8$ still leaves a clear gap below the ceiling.\n\nA student argues that drawing extra latent candidates only averages down Monte Carlo noise around the exact same single-sample expectation $\\mathcal{L}_1$. They claim larger $K$ cannot systematically close the inference gap.\n\nTest that claim on the live curve by reaching the upper multi-sample regime where the blue marker closely approaches the dashed $\\log p(x)$ ceiling.",
      tryPrompt: "Test whether larger multi-sample pools merely reduce noise or genuinely close the inference gap by reaching the tight-bound regime near the dashed log p(x) ceiling.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 8 },
      canvasStage: "vae-iwae",
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Single to Multi-Sample",
          title: "Closing the Inference Gap with Importance Weighting",
          body: "In Step 3, standard ELBO drew only one latent vector from encoder $q_\\phi(z \\mid x)$, so every mismatched draw penalized the bound directly. **Importance Weighted Autoencoders (IWAE)** instead draw $K$ independent candidates and average their joint likelihood ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ *before* taking the logarithm.\n\nWhy does averaging inside the log tighten the bound? Because the logarithm is concave, **Jensen's inequality** proves that the log of an average always beats or equals the average of logs. High-weight draws rescue poor ones inside the sum, so expected $\\mathcal{L}_K$ climbs monotonically toward true $\\log p(x)$ (with tiny finite-sample wobble across the 80 trials plotted here). Next, test that tightening directly.",
          callout: "Notice how steeply the purple IWAE curve climbs from $K = 1$ toward the dashed orange $\\log p(x)$ ceiling."
        }
      ],
      visibleControls: ["view", "iwaeSamplesK", "beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-iwae"],
      takeaway: "Averaging K importance ratios inside the logarithm monotonically tightens the expected marginal likelihood bound toward log p(x).",
      whyExplanation: "You just falsified the variance-only misconception. Averaging $K$ ELBO values *outside* the log leaves the expectation stuck at $\\mathcal{L}_1$. Averaging importance ratios $w_k = p(x, z_k)/q(z_k \\mid x)$ *inside* the concave logarithm reduces Jensen's bias as $\\mathcal{O}(1/K)$, guaranteeing $\\mathcal{L}_{16}, \\mathcal{L}_{32} \\ge \\mathcal{L}_8$ in expectation right up to the dashed $\\log p(x)$ ceiling (see [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)).\n\nThe honest tradeoff is $K\\times$ memory and compute, plus weaker encoder-gradient signal-to-noise ratio unless paired with doubly reparameterized estimators (DReG).",
      goal: {
        prompt: "Reach the upper multi-sample IWAE regime where the blue marker closely approaches the dashed log p(x) ceiling.",
        hint: "Because $\\log$ is concave, how does averaging $K$ importance ratios *inside* the logarithm change the expected gap $\\log p(x) - \\mathcal{L}_K$ as you move into the largest sample counts?",
        check: (sim) => sim.iwaeSamplesK >= 16,
        progressText: (sim) => `K: ${sim.iwaeSamplesK}`
      },
      formalization: {
        label: "IWAE Bound",
        formula: "\\mathcal{L}_K = \\mathbb{E}_{z_{1:K} \\sim q} \\left[ \\log \\frac{1}{K} \\sum_{k=1}^K \\frac{p(x, z_k)}{q(z_k|x)} \\right]",
        citations: ["kingma2014vae"]
      },
      microCheck: {
        question: "Compare two $K$-sample estimators using the same draws $z_1, \\dots, z_K \\sim q(z \\mid x)$: Estimator A computes $\\frac{1}{K}\\sum_k \\log w_k$ (averaging outside $\\log$), while Estimator B computes $\\log(\\frac{1}{K}\\sum_k w_k)$ (IWAE). How do their expected values compare?",
        options: [
          "Both have the exact same expected value $\\mathcal{L}_1$; only Estimator B has lower variance.",
          "Estimator A is strictly higher in expectation because summing logs avoids exponentiation.",
          "Both exceed true $\\log p(x)$ once $K > 1$.",
          "Estimator A stays stuck in expectation at $\\mathcal{L}_1$, whereas Estimator B is strictly tighter ($\\mathcal{L}_K \\ge \\mathcal{L}_1$) by Jensen's inequality and converges to $\\log p(x)$ as $K \\to \\infty$."
        ],
        correctIndex: 3,
        hint: "Because $\\log$ is concave, what does Jensen's inequality say about $\\log(\\frac{1}{K}\\sum w_k)$ compared to $\\frac{1}{K}\\sum \\log w_k$?",
        explanation: "Averaging logs outside merely reduces Monte Carlo noise around the loose single-sample ELBO $\\mathcal{L}_1$. Averaging ratios inside the concave $\\log$ lets high-weight draws rescue poor ones, tightening the expected lower bound monotonically toward $\\log p(x)$."
      }
    },
    {
      id: "step-5",
      title: "Normalizing-Flow Prior vs Gaussian Prior",
      body: "Now we unite normalizing flows (Steps 1 and 2) with VAEs (Steps 3 and 4) to tackle multimodal prior mismatch. On the left, orange dots form two separated target clusters (`Target q`), hollow slate rings show a centered Gaussian prior (`Gauss`, `Gauss KL = 3.65` nats) wasting mass in the empty gap, and blue dots show a 1-layer `Flow Prior` (`Flow KL = 2.69` nats, `ELBO Gain = +0.96` nats).\n\nAn engineer sees that a 1-layer flow is already invertible and nonlinear yet recovers only `+0.96` nats. They conclude that the remaining `2.69` nats must be irreducible target entropy rather than a flow-prior architecture bottleneck.\n\nTest that conclusion by finding a flow-prior configuration that wraps both clusters and lifts `ELBO Gain` above `1.8` nats.",
      tryPrompt: "Falsify the claim that the remaining KL gap is irreducible by finding a flow-prior configuration that wraps both clusters and lifts ELBO Gain above 1.8 nats.",
      presetPatch: { view: "prior", numLayers: 1, shiftAmp: 1.15, shearScale: 0.8 },
      canvasStage: "flow-prior-vae",
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Flows Meet VAEs",
          title: "Solving the Gaussian Prior Bottleneck with Flow Priors",
          body: "Standard VAEs pull every encoded latent toward one centered Gaussian bell curve, forcing an irreducible KL penalty whenever real data clusters into separated islands. Swapping that fixed prior for a RealNVP **flow prior** warps unimodal Gaussian noise into a curved, multi-peaked shape while keeping exact change-of-variables log-densities.\n\nEvery nat of KL divergence saved between the rigid Gaussian prior and the flexible flow prior translates directly into higher ELBO. Looking ahead to [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit), continuous-time diffusion models generalize both invertible flow warps and variational latent transitions into smooth stochastic differential trajectories. Next, test what gives a flow prior enough flexibility to cover both separated clusters.",
          callout: "When a flow prior wraps both orange posterior modes, prior-mismatch KL drops sharply and ELBO climbs."
        }
      ],
      visibleControls: ["view", "numLayers", "shiftAmp"],
      visibleLayers: ["prior"],
      focusHandles: ["handle-layers"],
      takeaway: "A multi-layer normalizing-flow prior splits unimodal Gaussian mass across separated posterior modes, eliminating prior-mismatch ELBO loss.",
      whyExplanation: "You just proved the remaining KL gap was an architecture bottleneck, not irreducible entropy. A 1-layer coupling flow deforms only one coordinate axis, leaving the blue prior cloud misaligned with diagonally separated clusters (`+0.96` nats).\n\nAdding alternating coupling depth lets both axes bend together onto both orange modes, cutting `Flow KL` dramatically and lifting `ELBO Gain` past `1.8` nats. The honest tradeoff is extra prior parameters and topological stiffness compared to continuous latent diffusion.",
      goal: {
        prompt: "Eliminate multimodal prior mismatch enough to lift Flow-Prior ELBO Gain above 1.8 nats.",
        hint: "How many coordinate axes can a single RealNVP coupling layer transform at once, and what happens to `Flow KL` when alternating layers can deform both axes across diagonal clusters?",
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
        question: "The average VAE KL term decomposes as $\\mathbb{E}_{p_{\\mathrm{data}}}[D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))] = I_q(x; z) + D_{\\mathrm{KL}}(q_\\phi(z) \\parallel p(z))$. Why does replacing a rigid Gaussian prior $p(z)$ with a RealNVP flow prior raise the ELBO without erasing latent information?",
        options: [
          "It drives mutual information $I_q(x; z)$ to zero so the decoder ignores $z$.",
          "It shrinks the aggregate-posterior mismatch $D_{\\mathrm{KL}}(q_\\phi(z) \\parallel p_\\psi(z))$ by matching separated modes, leaving useful mutual information $I_q(x; z)$ intact.",
          "It replaces the encoder $q_\\phi(z \\mid x)$ with an exact deterministic lookup table.",
          "It drops the decoder reconstruction log-likelihood term from the ELBO."
        ],
        correctIndex: 1,
        hint: "In $I_q(x; z) + D_{\\mathrm{KL}}(q_\\phi(z) \\parallel p(z))$, which term depends on matching the overall shape of the prior $p(z)$ to the aggregate latent cloud $q_\\phi(z)$?",
        explanation: "A flexible flow prior $p_\\psi(z)$ directly slashes the prior-hole penalty $D_{\\mathrm{KL}}(q_\\phi(z) \\parallel p_\\psi(z))$ across separated clusters while letting the encoder preserve high mutual information $I_q(x; z)$ for sharp decoding."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "RealNVP Triangular Jacobian",
      kicker: "Invertible Blocks",
      question: "A dense $D \\times D$ invertible layer requires $\\mathcal{O}(D^3)$ compute for $\\log|\\det J|$, making $D = 512$ impractical. How does RealNVP affine coupling reduce exact determinant cost to $\\mathcal{O}(D)$ while still allowing deep non-invertible neural networks for $s$ and $t$?",
      options: [
        "By restricting every weight matrix inside $s$ and $t$ to be strictly orthogonal with unit determinant.",
        "By freezing $z_{1:d}$ so the upper-right Jacobian block is zero, making $J$ block-triangular whose determinant depends only on $\\exp(s(z_{1:d}))$ without ever inverting $s$ or $t$.",
        "By using Hutchinson trace estimation to approximate $\\log|\\det J|$ stochastically in one pass.",
        "By truncating the Jacobian to its top-left $16 \\times 16$ corner whenever $D > 16$."
      ],
      correctIndex: 1,
      hint: "Write out the $2 \\times 2$ block Jacobian of $x_1 = z_1$, $x_2 = z_2 \\odot \\exp(s(z_1)) + t(z_1)$; where do derivatives of $s$ and $t$ land?",
      explanation: "Derivatives of $s$ and $t$ appear only in the lower-left off-diagonal block, which drops out of a triangular determinant completely. Both $\\log|\\det J| = \\sum s(z_1)$ and the closed-form inverse $z_2 = (x_2 - t(x_1))/\\exp(s(x_1))$ run in $\\mathcal{O}(D)$ without inverting $s$ or $t$."
    },
    {
      id: "quiz-2",
      title: "Change of Variables Conservation",
      kicker: "Density Conservation",
      question: "A 2D normalizing flow maps a base Gaussian patch of area `1.0` onto an output patch of area `0.25`. How must the change-of-variables formula adjust the probability density at the output point $y$?",
      options: [
        "Multiply the base density at $x = f^{-1}(y)$ by `4`, since $|\\det(\\partial f^{-1}/\\partial y)| = 1/0.25$ scales density inversely with local area.",
        "Divide the base density at $x = f^{-1}(y)$ by `4` because a quarter-sized output patch holds one quarter as much probability.",
        "Multiply the base density by `2` because linear length shrinks by $\\sqrt{0.25} = 0.5$.",
        "Leave the base density unchanged because smooth bijections conserve local density values."
      ],
      correctIndex: 0,
      hint: "In $p_Y(y)\\,dy = p_X(x)\\,dx$, if the area element shrinks by a factor of `4` ($dy = 0.25\\,dx$), what must happen to $p_Y(y)$ to keep total mass equal?",
      explanation: "Conservation of probability mass requires $p_Y(y)\\,dy = p_X(x)\\,dx$, so shrinking area by a factor of `4` multiplies local density by $|\\det(\\partial f^{-1}/\\partial y)| = 4$."
    },
    {
      id: "quiz-3",
      title: "beta-VAE Rate-Distortion Balance",
      kicker: "Rate-Distortion",
      question: "Viewing a $\\beta$-VAE as a lossy channel with distortion $D = -\\mathbb{E}[\\log p_\\theta(x \\mid z)]$ and rate $R = \\mathbb{E}[D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))]$, what happens along the Pareto frontier when you lower $\\beta$ from `3.0` to `1.0`?",
      options: [
        "Both rate $R$ and distortion $D$ drop simultaneously to zero.",
        "Rate $R$ shrinks toward zero, causing posterior collapse and blurrier reconstructions.",
        "Lowering the slope penalty $\\beta = -\\partial D / \\partial R$ lets the encoder transmit more nats (higher rate $R$) to achieve sharper reconstructions (lower distortion $D$).",
        "The encoder switches from amortized inference to exact MCMC sampling."
      ],
      correctIndex: 2,
      hint: "In minimizing $D + \\beta R$, what happens to the optimal $(R, D)$ operating point when the price $\\beta$ per nat of rate $R$ falls by a factor of three?",
      explanation: "Because $\\beta$ sets the price of latent KL rate, lowering $\\beta$ from `3.0` to `1.0` buys lower reconstruction distortion $D$ by spending more latent rate $R$, moving cleanly to the true ELBO operating point."
    },
    {
      id: "quiz-4",
      title: "IWAE Convergence and Gradient Subtlety",
      kicker: "Multi-Sample Bounds",
      question: "A team raises IWAE sample count from $K = 1$ to $K = 32$ on a skewed posterior. What is the true mathematical effect on the variational bound $\\mathcal{L}_K$ and compute?",
      options: [
        "Expected $\\mathcal{L}_{32}$ equals $\\mathcal{L}_1$, and only gradient variance decreases.",
        "Expected $\\mathcal{L}_{32}$ overshoots $\\log p(x)$ slightly because of importance reweighting.",
        "Compute stays constant in $K$ because all 32 latent draws reuse one decoder pass.",
        "Expected $\\mathcal{L}_{32}$ tightens monotonically toward $\\log p(x)$ via Jensen's inequality (bias shrinks as $\\mathcal{O}(1/K)$), at `32x` per-example decoder cost and lower standard encoder-gradient SNR."
      ],
      correctIndex: 3,
      hint: "How fast does the bias $\\log p(x) - \\mathcal{L}_K$ shrink inside $\\log(\\frac{1}{K}\\sum w_k)$, and how do per-example compute and encoder-gradient SNR change with $K$?",
      explanation: "Averaging $K$ importance ratios inside the concave $\\log$ shrinks the inference gap $\\log p(x) - \\mathcal{L}_K$ as $\\mathcal{O}(1/K)$, while costing $K\\times$ memory/compute and reducing naive encoder gradient SNR (motivating DReG estimators)."
    },
    {
      id: "quiz-5",
      title: "Manifold Compression Plus Expressive Priors",
      kicker: "Unifying Models",
      question: "Why do modern high-resolution generators (such as Latent Diffusion and DiT in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)) pair a VAE compressor with an expressive latent flow or diffusion prior instead of running a pixel-space RealNVP flow directly?",
      options: [
        "Pixel-space RealNVP flows cannot evaluate exact log-likelihoods.",
        "A bijective pixel-space flow must carry all $D$ ambient dimensions (including high-frequency sensor noise) through every layer, whereas a VAE compresses onto a $d \\ll D$ manifold and an expressive latent prior eliminates Gaussian prior holes.",
        "VAEs are strictly invertible bijections on pixel space while RealNVP flows are lossy.",
        "Gaussian priors already achieve zero prior mismatch on multimodal image datasets."
      ],
      correctIndex: 1,
      hint: "Why must a pixel-space diffeomorphism $f: \\mathbb{R}^D \\to \\mathbb{R}^D$ carry every ambient coordinate through every layer, whereas a VAE paired with a latent flow prior avoids that overhead?",
      explanation: "Diffeomorphisms preserve ambient dimension $D$, forcing pixel-space flows to spend massive capacity on pixel noise. Compressing into a compact $d \\ll D$ VAE latent space and fitting a flow or diffusion prior solves both ambient dimensionality and multimodal prior mismatch."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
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
