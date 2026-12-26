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
      body: "Imagine rolling and pinching a lump of baker's dough: squeezing a region smaller packs dough tighter, yet total mass never changes. Normalizing flows apply this **change-of-variables rule** $p(x) = p(z) |\\det(\\partial f/\\partial z)|^{-1}$ to warp a simple Gaussian base $z$ into a complex density $x = f(z)$ with exact likelihoods. On the left/top, a single coupling layer bends blue grid lines and orange samples across the shaded density field, with a draggable Shear handle below. On the right/bottom, the Jacobian log-determinant heatmap colors compressed regions **red** (negative, denser probability) and stretched regions **blue** (positive, thinner probability).",
      callout: "Conserving probability mass links local volume distortion directly to output density.",
      presetPatch: { view: "flow", numLayers: 1, shearScale: 0.4, shiftAmp: 0.3 }
    },
    {
      id: "intro-2",
      kicker: "Triangular Coupling",
      title: "RealNVP Affine Coupling Layers",
      body: "Computing the determinant of a general dense $D \\times D$ Jacobian matrix costs $\\mathcal{O}(D^3)$ operations, which quickly stalls in high dimensions. **RealNVP affine coupling** avoids that cost by splitting coordinates into $(z_1, z_2)$, leaving $x_1 = z_1$ unchanged, and transforming $x_2 = z_2 \\odot \\exp(s(z_1)) + t(z_1)$, where $s$ sets log-scale and $t$ sets shift (and $\\odot$ denotes elementwise multiplication). Because $x_1$ ignores $z_2$, the Jacobian is strictly **triangular**: its log-determinant reduces to the fast sum $\\sum s(z_1)$, and inversion is exact and closed-form. Alternating 3 layers on screen twists both axes cleanly with round-trip error below $10^{-11}$.",
      callout: "Triangular coupling layers deliver exact densities and closed-form inverses in one pass.",
      presetPatch: { view: "flow", numLayers: 3, shearScale: 0.9, shiftAmp: 0.6 }
    },
    {
      id: "intro-3",
      kicker: "Amortized Inference",
      title: "Variational Autoencoders & Rate-Distortion",
      body: "Invertible flows keep full ambient dimension $D$, which is wasteful when data lives on a lower-dimensional manifold. A **Variational Autoencoder (VAE)** compresses inputs into a compact latent $z$ via **amortized inference**: one shared encoder $q_\\phi(z \\mid x)$ predicts Gaussian latent parameters in one pass, paired with decoder $p_\\theta(x \\mid z)$. Training maximizes the $\\beta$-VAE **ELBO** (Evidence Lower Bound), a **rate-distortion tradeoff** pitting reconstruction fidelity against $\\beta \\cdot D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))$ in nats. On the left/top, raising $\\beta$ pulls the blue ELBO curve downward.",
      callout: "See [Lab M.1](#lab=bayes-decision-kl-divergence) and [Lab M.6](#lab=em-variational-inference-ppca) for KL and ELBO basics.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.5, iwaeSamplesK: 1 }
    },
    {
      id: "intro-4",
      kicker: "Multi-Sample Bounds",
      title: "Importance Weighted Autoencoders",
      body: "With just one latent draw ($K = 1$), a simple Gaussian encoder often misses curved regions of the true posterior, leaving a wide inference gap below exact log marginal likelihood $\\log p(x)$. **Importance Weighted Autoencoders (IWAE)** narrow that gap by drawing $K = 1$ to $32$ latent samples and averaging their joint importance ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ inside the logarithm to form $\\mathcal{L}_K$. Because the average down-weights poor draws before taking the log, the expected bound climbs monotonically toward $\\log p(x)$. On the right/bottom, the purple $\\mathcal{L}_K$ curve rises from $-3.54$ at $K=1$ right into the dashed orange $\\log p(x)$ ceiling at $-2.02$.",
      callout: "See [Lab 2.6](#lab=probabilistic-inverse-flows-smdp) for related inverse-flow bounds in decision models.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 16 }
    },
    {
      id: "intro-5",
      kicker: "Flow-Prior Bridge",
      title: "Replacing Rigid Gaussian Priors",
      body: "Even a flexible multi-sample encoder wastes capacity when a standard centered Gaussian prior traps probability mass in the empty gap between separated data modes. On the left/top, orange dots mark a bimodal target posterior, hollow slate rings show the isotropic Gaussian prior stranded in the middle, and blue dots show a 2-layer RealNVP flow prior wrapping both clusters. On the right/bottom, `Gauss KL` (amber) drops sharply to `Flow KL` (blue), lifting the green `ELBO Gain` bar to +2.43 nats. Modern diffusion models extend these flow and VAE principles into continuous-time stochastic differential trajectories.",
      callout: "Flow priors unite normalizing flows and VAEs, eliminating multimodal prior mismatch.",
      presetPatch: { view: "prior", numLayers: 2, shiftAmp: 1.15, shearScale: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "RealNVP Affine Coupling Layers",
      body: "On the left, a 2D Gaussian grid passes through stacked RealNVP affine coupling layers, plotting warped blue coordinate lines and orange transformed samples over the shaded density field. On the right, the Jacobian log-determinant heatmap shows volume compression in **red** (negative, denser output) and expansion in **blue** (positive, thinner output), with round-trip error printed underneath. Starting with only 2 alternating layers, the grid bends moderately across both coordinate axes. Add a third coupling layer to compose deeper nonlinear warps while keeping every Jacobian determinant fast and strictly triangular.",
      tryPrompt: "Increase Coupling Layers to 3 or more and adjust Shear Scale to warp the grid across both axes.",
      presetPatch: { view: "flow", numLayers: 2, shearScale: 0.65, shiftAmp: 0.45 },
      canvasStage: "flow-coupling",
      visibleControls: ["view", "numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Stacking alternating affine coupling layers builds expressive invertible warps with triangular Jacobians.",
      whyExplanation: "Each block freezes half of the coordinates and scales plus shifts the other half, giving a block-triangular Jacobian whose log-determinant is just $\\sum s(z_1)$. Adding a third alternating layer lets both axes transform the other twice, curving the coordinate lattice strongly at linear $\\mathcal{O}(D)$ cost.",
      goal: {
        prompt: "Set coupling layers to 3 or more.",
        check: (sim) => sim.numLayers >= 3,
        progressText: (sim) => `Layers: ${sim.numLayers}/3`
      },
      formalization: {
        label: "RealNVP Coupling",
        formula: "y_{1:d} = x_{1:d}, \\quad y_{d+1:D} = x_{d+1:D} \\odot \\exp(s(x_{1:d})) + t(x_{1:d})",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "Why is the Jacobian determinant of an affine coupling layer fast to evaluate?",
        options: [
          "Because the Jacobian matrix is triangular, so its determinant is simply the product of its diagonal entries",
          "Because the transformation is always orthogonal with unit determinant",
          "Because neural network weights are constrained to diagonal matrices",
          "Because the inverse mapping is approximated by gradient descent"
        ],
        correctIndex: 0,
        hint: "Inspect which coordinates depend on which in the forward equation.",
        explanation: "Leaving half of the variables unchanged creates a block-triangular Jacobian whose determinant reduces to the sum of log scale factors."
      }
    },
    {
      id: "step-2",
      title: "Exact Jacobian and Round-Trip Inversion",
      body: "With 4 stacked coupling layers, every block adds its own log-scale sum to the total Jacobian log-determinant. Steep shear therefore paints saturated **red** compression bands and **blue** expansion bands on the right heatmap. Check the green readout below: `Max Round-Trip Err` stays near $4 \\times 10^{-15}$, far below $10^{-11}$, because affine inversion needs only subtraction and division. Push Shear Scale above 1.35 to drive compression past $-3.3$ while keeping exact analytical inversion.",
      tryPrompt: "Drag the Shear handle right or raise Shear Scale above 1.35 while verifying round-trip error stays below 1e-11.",
      presetPatch: { view: "flow", numLayers: 4, shearScale: 1.15, shiftAmp: 0.85 },
      canvasStage: "flow-jacobian",
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Volume & Inversion",
          title: "Exact Jacobian Tracking & Round-Trip Precision",
          body: "In Step 1, alternating coupling layers bent a flat coordinate grid into a nonlinear map without losing invertibility. By the change-of-variables rule, pinching a cell smaller (negative Jacobian log-determinant, **red**) forces probability density higher, while stretching a cell (positive, **blue**) spreads density thinner. In the inverse form shown on the formula card, $p_Y(y) = p_X(f^{-1}(y))|\\det(\\partial f^{-1}/\\partial y)|$ rescales the base density by that exact area ratio. Unlike iterative solvers, reversing $x_2 = (y_2 - t(y_1)) \\exp(-s(y_1))$ returns to $x$ in one closed-form pass with zero drift.",
          callout: "Notice the round-trip error stays near floating-point machine precision under steep shear."
        }
      ],
      visibleControls: ["view", "numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Closed-form affine coupling layers guarantee exact round-trip reconstruction and precise density rescaling.",
      whyExplanation: "Raising shear amplifies the exponential scale factor $s$ inside every coupling block, deepening red compression zones where local volume shrinks and output density spikes. Analytical subtraction of $t$ and division by $\\exp(s)$ still recover original coordinates below $10^{-11}$ error without iterative approximation.",
      goal: {
        prompt: "Raise shear scale above 1.35 to observe steep Jacobian compression.",
        check: (sim) => sim.shearScale > 1.35,
        progressText: (sim) => `Shear: ${sim.shearScale.toFixed(2)}`
      },
      formalization: {
        label: "Change of Variables",
        formula: "x = f^{-1}(y), \\quad p_Y(y) = p_X(f^{-1}(y)) \\left| \\det \\frac{\\partial f^{-1}}{\\partial y} \\right|",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "What does a negative log-determinant (red region) signify in the Jacobian heatmap?",
        options: [
          "Volume is compressed under the forward map, concentrating probability density higher",
          "The mapping has become non-invertible at that coordinate",
          "Floating-point underflow has erased the latent sample",
          "The base prior variance has dropped to zero"
        ],
        correctIndex: 0,
        hint: "Probability mass is conserved, so smaller volume means higher density.",
        explanation: "Because probability mass is conserved, compressing local volume forces local density to rise proportionally."
      }
    },
    {
      id: "step-3",
      title: "beta-VAE Rate-Distortion Trade-off",
      body: "Switching from full-dimensional flows to a compressed Variational Autoencoder lets us visualize the **rate-distortion tradeoff** explicitly. On the left, the auto-scaled blue curve traces the $\\beta$-VAE ELBO objective across $\\beta$ from 0.1 to 4.0, with an orange dot marking your active weight. Starting at $\\beta = 2.6$ multiplies the KL rate penalty $D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\parallel p(z))$ heavily, pulling the latent code tight against the Gaussian prior while squeezing reconstruction sharpness. Lower Beta Weight into the balanced zone between 1.0 and 2.0 (at $\\beta = 1.0$, you recover the classic ELBO linked in [Lab M.6](#lab=em-variational-inference-ppca)).",
      tryPrompt: "Drag the Beta handle left or adjust Beta Weight into the balanced range between 1.0 and 2.0.",
      presetPatch: { view: "vae", beta: 2.6, latentSigma: 0.5, iwaeSamplesK: 1 },
      canvasStage: "vae-rate-distortion",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Flows to VAEs",
          title: "Amortized Inference and the Rate-Distortion Bottleneck",
          body: "Normalizing flows keep the full ambient dimension $D$ so every map stays invertible, yet images and robot trajectories occupy much lower-dimensional manifolds. Variational Autoencoders compress data into a smaller latent vector $z$ using **amortized inference**, where one shared encoder $q_\\phi(z \\mid x)$ predicts posteriors for any input in a single pass. Their objective balances negative distortion (reconstruction log-likelihood from decoder $p_\\theta(x \\mid z)$) against rate (KL divergence in nats toward prior $p(z)$). Scaling that rate term by $\\beta$ lets practitioners sweep directly along the rate-distortion curve.",
          callout: "Lower beta favors sharp reconstruction; higher beta enforces stronger latent compression."
        }
      ],
      visibleControls: ["view", "beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-beta"],
      takeaway: "The beta-VAE objective explicitly trades reconstruction fidelity against latent KL compression in nats.",
      whyExplanation: "Pulling $\\beta$ down from 2.6 into $[1.0, 2.0]$ eases the KL penalty toward the centered Gaussian prior, giving the encoder posterior room to match the observation more faithfully. That shift trades a modest increase in latent rate (nats) for higher reconstruction likelihood and a steeper ELBO.",
      goal: {
        prompt: "Set beta weight between 1.0 and 2.0.",
        check: (sim) => sim.beta >= 1.0 && sim.beta <= 2.0,
        progressText: (sim) => `Beta: ${sim.beta.toFixed(2)}`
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
      body: "On the right panel, the purple curve plots the **IWAE** bound $\\mathcal{L}_K$ across sample counts $K \\in \\{1, 2, 4, 8, 16, 32\\}$ beneath the dashed orange line marking exact marginal log-likelihood $\\log p(x) = -2.02$. At $K = 1$, standard single-sample ELBO sits well below the ceiling ($-3.54$ in this 80-trial estimate) because poor encoder draws pull the average down directly. Moving to $K = 8$ lifts the blue dot to $-2.18$ by averaging importance ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ inside the log before taking expectation. Select $K = 16$ or $K = 32$ to close nearly the entire remaining inference gap.",
      tryPrompt: "Select Importance Samples K = 16 or K = 32 (via controls or dragging the K handle right).",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 8 },
      canvasStage: "vae-iwae",
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Single to Multi-Sample",
          title: "Closing the Inference Gap with Importance Weighting",
          body: "In Step 3, standard ELBO drew only a single latent sample from the encoder $q_\\phi(z \\mid x)$, so any mismatch against the true posterior loosened the bound. **Importance Weighted Autoencoders (IWAE)** instead draw $K$ independent candidates and average their joint likelihood ratios $p_\\theta(x, z_k)/q_\\phi(z_k \\mid x)$ *inside* the logarithm. Because $\\log$ is concave, **Jensen's inequality** says the log of an average beats the average of logs, so poor draws get down-weighted instead of dominating. In expectation, $\\mathcal{L}_K$ rises monotonically toward $\\log p(x)$, though the finite 80-trial plot shows tiny Monte Carlo wobble near the ceiling.",
          callout: "Notice how sharply the purple curve jumps from $K = 1$ toward the dashed orange $\\log p(x)$ line."
        }
      ],
      visibleControls: ["view", "iwaeSamplesK", "beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-iwae"],
      takeaway: "Increasing importance samples K monotonically tightens the expected marginal likelihood bound toward log p(x).",
      whyExplanation: "Averaging $K$ importance ratios before applying the concave logarithm invokes Jensen's inequality on a lower-variance estimator, guaranteeing $\\mathcal{L}_K \\ge \\mathcal{L}_1$ in expectation. Stepping from $K = 8$ to $16$ or $32$ pushes the blue marker into the dashed $\\log p(x)$ ceiling band (see [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)).",
      goal: {
        prompt: "Select K = 16 or K = 32.",
        check: (sim) => sim.iwaeSamplesK >= 16,
        progressText: (sim) => `K: ${sim.iwaeSamplesK}`
      },
      formalization: {
        label: "IWAE Bound",
        formula: "\\mathcal{L}_K = \\mathbb{E}_{z_{1:K} \\sim q} \\left[ \\log \\frac{1}{K} \\sum_{k=1}^K \\frac{p(x, z_k)}{q(z_k|x)} \\right]",
        citations: ["kingma2014vae"]
      },
      microCheck: {
        question: "How does increasing importance sample count K affect the IWAE lower bound?",
        options: [
          "It yields a monotonically tighter lower bound closer to true log p(x)",
          "It lowers the bound below the single-sample ELBO",
          "It forces the model into a deterministic autoencoder",
          "It eliminates the need for a decoder likelihood"
        ],
        correctIndex: 0,
        hint: "Apply Jensen's inequality to the average over K samples inside the logarithm.",
        explanation: "Averaging K likelihood ratios before taking the log reduces estimator variance inside log, guaranteeing L_K >= L_1."
      }
    },
    {
      id: "step-5",
      title: "Normalizing-Flow Prior vs Gaussian Prior",
      body: "Now unite normalizing flows and VAEs in one model to fix the rigid Gaussian prior bottleneck. On the left, orange dots form two separated target posterior modes (`Target q`), while hollow slate rings show a centered isotropic Gaussian prior (`Gauss`) wasting probability mass in the empty gap between them. With just 1 coupling layer, the blue flow prior (`Flow Prior`) stretches only one axis, yielding `Gauss KL` 3.65 vs `Flow KL` 2.69 for only +0.96 nats of `ELBO Gain` on the right. Raise Coupling Layers to 2 or more so alternating warps cover both orange modes and push `ELBO Gain` past 1.8 nats.",
      tryPrompt: "Increase Coupling Layers to 2 or more until Flow-Prior ELBO gain exceeds 1.8 nats.",
      presetPatch: { view: "prior", numLayers: 1, shiftAmp: 1.15, shearScale: 0.8 },
      canvasStage: "flow-prior-vae",
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Flows Meet VAEs",
          title: "Solving the Gaussian Prior Bottleneck with Flow Priors",
          body: "Standard VAEs penalize posteriors against a single centered Gaussian prior, creating an irreducible KL penalty whenever real data clusters into separated modes. Replacing that fixed prior with a RealNVP **flow prior** warps base Gaussian noise into a multimodal shape while keeping exact change-of-variables log-densities. The KL gap saved between Gaussian and flow priors flows straight into the ELBO as pure gain measured in nats. Stepping further, continuous-time score-based diffusion models generalize both invertible flows and latent variational transitions along stochastic differential trajectories.",
          callout: "Watch the blue flow-prior cloud split cleanly onto both orange modes as layers increase."
        }
      ],
      visibleControls: ["view", "numLayers", "shiftAmp"],
      visibleLayers: ["prior"],
      focusHandles: ["handle-layers"],
      takeaway: "A normalizing-flow prior splits unimodal Gaussian mass across separated posterior modes, eliminating prior-mismatch ELBO loss.",
      whyExplanation: "One coupling layer shifts only a single coordinate axis, leaving one direction misaligned with diagonal bimodal clusters and saving just 0.96 nats. Adding a second alternating layer folds both axes right onto the orange modes, slashing Flow KL from 2.69 to 1.22 and lifting ELBO gain to +2.43 nats.",
      goal: {
        prompt: "Raise coupling layers to 2 or more so Flow-Prior ELBO gain exceeds 1.8 nats",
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
        question: "Why does replacing an isotropic Gaussian prior with a RealNVP flow prior improve a VAE's ELBO?",
        options: [
          "It removes the reconstruction term from the objective",
          "It allows the prior density to match multimodal or skewed posteriors, reducing KL divergence",
          "It constrains the encoder variance to zero",
          "It disables backpropagation through the latent bottleneck"
        ],
        correctIndex: 1,
        hint: "Think about what happens to KL(q || p) when the prior p can warp onto separated modes of q.",
        explanation: "A flexible flow prior fits complex posterior geometry, reducing the KL penalty without sacrificing latent expressivity."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "RealNVP Architecture",
      kicker: "Invertible Blocks",
      question: "What structural property allows RealNVP to compute Jacobian determinants in linear time?",
      options: [
        "Orthogonal weight matrices enforced by spectral normalization",
        "Triangular coupling blocks where scaling and shifting depend only on unchanged coordinates",
        "Sparse convolutional kernels with fixed strides",
        "Low-rank linear projections in the bottleneck"
      ],
      correctIndex: 1,
      hint: "Look at how dimensions are partitioned during an affine coupling pass.",
      explanation: "Partitioning dimensions so transformations depend only on the unchanged half creates a triangular Jacobian whose determinant is the product of its diagonal."
    },
    {
      id: "quiz-2",
      title: "Change of Variables",
      kicker: "Density Conservation",
      question: "In normalizing flows, how is the transformed probability density evaluated at a point y?",
      options: [
        "By multiplying the base density at the inverse point by the absolute inverse Jacobian determinant",
        "By integrating over all latent paths with Monte Carlo sampling",
        "By normalizing raw scores with a softmax across grid cells",
        "By computing the Euclidean distance between input and output"
      ],
      correctIndex: 0,
      hint: "Probability mass conservation rescales density by local volume change.",
      explanation: "The change of variables theorem scales the base density at the inverse coordinate by the absolute Jacobian determinant of the inverse map."
    },
    {
      id: "quiz-3",
      title: "beta-VAE Disentanglement",
      kicker: "Rate-Distortion",
      question: "What is the main effect of increasing the beta hyperparameter in a beta-VAE?",
      options: [
        "It drives reconstruction error to zero",
        "It forces latent variables to become purely deterministic",
        "It strengthens the KL penalty toward the prior, trading reconstruction sharpness for stronger compression",
        "It converts the decoder into an exact invertible normalizing flow"
      ],
      correctIndex: 2,
      hint: "Consider how weighting the KL term shifts the rate-distortion balance.",
      explanation: "Higher beta amplifies the KL regularization term, pushing latents closer to the prior while sacrificing fine reconstruction detail."
    },
    {
      id: "quiz-4",
      title: "Flow-Prior VAE Gain",
      kicker: "Prior Flexibility",
      question: "Why does pairing a VAE with a normalizing-flow prior reduce the KL gap on multimodal data?",
      options: [
        "Because flow priors force all data modes into a single point",
        "Because flow priors evaluate KL without any base distribution",
        "Because flow priors ignore encoder samples during training",
        "Because an invertible flow warps a unimodal Gaussian to cover separated modes with exact likelihood"
      ],
      correctIndex: 3,
      hint: "Compare a single centered Gaussian against a warped density wrapping both clusters.",
      explanation: "An expressive flow prior splits unimodal Gaussian mass onto separated posterior clusters while keeping exact log-density evaluation."
    },
    {
      id: "quiz-5",
      title: "Generative Modeling Continuum",
      kicker: "Continuous Time",
      question: "How do normalizing flows and VAEs connect to diffusion models as studied in [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)?",
      options: [
        "They are unrelated frameworks with incompatible likelihood bounds",
        "Diffusion models generalize flow and VAE principles via continuous-time stochastic differential trajectories",
        "Flows only work on 1D scalar distributions",
        "Diffusion models replace probability densities with adversarial discriminators"
      ],
      correctIndex: 1,
      hint: "Think about continuous-time trajectories bridging invertible maps and latent noise.",
      explanation: "Modern score-based diffusion models unify invertible flow trajectories and variational latent transitions in continuous time."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "RealNVP and Density Estimation Theory",
      category: "theory",
      markdown: "Dinh et al. (2017) introduced RealNVP to resolve the tension between expressive density estimation and tractable Jacobian determinants. Restricting blocks to affine coupling layers yields exact forward and inverse passes in O(D) time.",
      formula: "p_X(x) = p_Z(f(x)) \\prod_{l=1}^L \\left| \\det \\frac{\\partial y_l}{\\partial x_l} \\right|^{-1}",
      citations: ["dinh2017realnvp", "lippe2025uvadlc"]
    },
    {
      id: "dd-2",
      title: "Variational Inference and the ELBO Gap",
      category: "theory",
      markdown: "Kingma & Welling (2014) formalized amortized variational inference via the Evidence Lower Bound (ELBO). The gap between ELBO and true marginal log-likelihood equals the KL divergence between approximate and true posteriors.",
      formula: "\\log p(x) - \\mathcal{L}_{\\text{ELBO}} = D_{\\text{KL}}(q(z|x) \\| p(z|x)) \\ge 0",
      citations: ["kingma2014vae", "lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Importance Weighted Bounds and Flow Priors",
      category: "systems",
      markdown: "Multi-sample IWAE bounds monotonically approach true log p(x) as K increases, while normalizing-flow priors reduce prior-mismatch KL directly by warping unimodal base distributions onto complex aggregate posteriors.",
      formula: "\\mathcal{L}_1 \\le \\mathcal{L}_2 \\le \\dots \\le \\mathcal{L}_\\infty = \\log p(x)",
      citations: ["kingma2014vae", "dinh2017realnvp", "lippe2025uvadlc"]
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
