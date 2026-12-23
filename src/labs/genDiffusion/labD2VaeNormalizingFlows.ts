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
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeAffineCouplingFlow,
  computeBetaVaeIwae,
  type AffineCouplingResult,
  type VaeIwaeResult
} from "../../sim/genDiffusionCore";

export interface LabD2Sim {
  view: "flow" | "vae";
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

function toSimParams(params: LabParams): LabD2Sim {
  const viewRaw = String(params.view ?? "flow");
  const view = viewRaw === "vae" ? "vae" : "flow";
  const numLayers = clamp(Math.round(Number(params.numLayers ?? 3)), 1, 4);
  const shearScale = clamp(Number(params.shearScale ?? 0.8), 0.1, 1.8);
  const shiftAmp = clamp(Number(params.shiftAmp ?? 0.5), 0.1, 1.6);
  const beta = clamp(Number(params.beta ?? 1.0), 0.1, 4.0);
  const kRaw = Math.round(Number(params.iwaeSamplesK ?? 8));
  const validKs = [1, 2, 4, 8, 16, 32];
  const iwaeSamplesK = validKs.includes(kRaw) ? kRaw : 8;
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

const LabD2Inspector: React.FC<LabInspectorProps<LabD2Sim>> = ({ sim, params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Exploration View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { key: "flow", label: "RealNVP Flow" },
          { key: "vae", label: "beta VAE & IWAE" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.key,
              onClick: () => setParam("view", v.key),
              style: {
                padding: "6px 12px",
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
    p.view === "flow"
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
              [1, 2, 4, 8, 16, 32].map((kVal) =>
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
        { value: "vae", label: "beta VAE & IWAE" }
      ]
    },
    {
      kind: "slider",
      key: "numLayers",
      label: "Coupling Layers",
      min: 1,
      max: 4,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "flow") === "flow"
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
      visibleWhen: (p) => String(p.view ?? "flow") === "flow"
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
    }
  ],

  introPages: [
    {
      id: "intro-1",
      title: "Stretching Probability Density",
      body: "Imagine trying to model a complex, multimodal distribution by taking a simple isotropic Gaussian base distribution and stretching it like a rubber sheet. Normalizing flows achieve exact likelihood evaluation by composing invertible transformations where probability mass is perfectly conserved through the change of variables formula.",
      callout: "Normalizing flows map simple base distributions into highly complex densities via exact invertible mappings.",
      presetPatch: { view: "flow", numLayers: 1, shearScale: 0.4, shiftAmp: 0.3 }
    },
    {
      id: "intro-2",
      title: "RealNVP Affine Coupling",
      body: "RealNVP implements triangular invertible blocks where half the dimensions are scaled and shifted conditioned on the other half. This guarantees triangular Jacobians with O(1) determinant computation and exact analytical inversion without matrix factorization.",
      callout: "Triangular coupling layers ensure fast Jacobian determinant computation.",
      presetPatch: { view: "flow", numLayers: 3, shearScale: 0.9, shiftAmp: 0.6 }
    },
    {
      id: "intro-3",
      title: "Variational Autoencoders and beta VAE",
      body: "Variational autoencoders optimize the Evidence Lower Bound (ELBO) balancing reconstruction fidelity against latent KL divergence. The beta VAE extension weights the KL penalty, controlling disentanglement and capacity trade-offs at the cost of potential reconstruction blur.",
      callout: "The beta VAE objective balances reconstruction distortion against latent KL regularization.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.5, iwaeSamplesK: 1 }
    },
    {
      id: "intro-4",
      title: "Importance Weighted Autoencoders",
      body: "Standard ELBO can suffer from loose bounds when latent posteriors are flexible. Importance Weighted Autoencoders (IWAE) introduce multiple importance samples K, tightening the marginal likelihood lower bound monotonically toward the true log evidence.",
      callout: "Importance weighting tightens the variational lower bound.",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.5, iwaeSamplesK: 16 }
    },
    {
      id: "intro-5",
      title: "Bridging VAE Priors to Diffusion",
      body: "Hierarchical VAEs and deep normalizing flows bridge classical latent variable models to modern diffusion processes, setting the stage for continuous stochastic differential equations and score-based generative modeling.",
      callout: "Deep latent models form the foundation of modern diffusion frameworks.",
      presetPatch: { view: "vae", beta: 2.2, latentSigma: 0.7, iwaeSamplesK: 32 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "RealNVP Affine Coupling Layers",
      body: "The left panel warps an isotropic 2D Gaussian grid through stacked RealNVP affine coupling layers, plotting warped coordinate curves and transformed samples. The right panel maps local Jacobian log-determinant values where red shrinks volume and blue stretches it.",
      tryPrompt: "Adjust the shear scale and coupling layers to observe how base grid lines warp into complex distributions.",
      presetPatch: { view: "flow", numLayers: 2, shearScale: 0.65, shiftAmp: 0.45 },
      canvasStage: "flow-coupling",
      visibleControls: ["numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Affine coupling layers enable exact invertible transformations with triangular Jacobian determinants.",
      whyExplanation: "By splitting vector dimensions and applying scale and shift functions conditioned on un-transformed coordinates, we ensure the Jacobian is triangular, making its determinant trivial to compute as the sum of log scale factors across layers.",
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
        question: "Why is the Jacobian determinant of an affine coupling layer straightforward to compute?",
        options: [
          "Because the Jacobian matrix is triangular, allowing its determinant to be computed as the product of diagonal elements",
          "Because the transformation is orthogonal and preserves unit volume",
          "Because neural network weights are restricted to diagonal matrices",
          "Because matrix inversion is never required during training"
        ],
        correctIndex: 0,
        hint: "Look at the triangular structure of the forward pass.",
        explanation: "The triangular structure ensures diagonal partial derivatives are simple exponential scaling factors, reducing log-determinant computation to a linear sum."
      }
    },
    {
      id: "step-2",
      title: "Exact Jacobian and Round-Trip Inversion",
      body: "Stacking four coupling layers with stronger shear twists the density contours steeply, yet the analytical inverse recovers every input point to floating-point precision. Watch the maximum round-trip error readout below the log-determinant heatmap stay below 1e-11.",
      tryPrompt: "Inspect the log-determinant heatmap and verify round-trip error remains below 1e-11.",
      presetPatch: { view: "flow", numLayers: 4, shearScale: 1.15, shiftAmp: 0.85 },
      canvasStage: "flow-jacobian",
      bridgePages: [
        {
          id: "bridge-2",
          title: "Exact Jacobian Tracking",
          body: "Transitioning from forward density transformation to exact inverse consistency and Jacobian expansion tracking.",
          callout: "Invertible flows preserve probability mass precisely."
        }
      ],
      visibleControls: ["numLayers", "shearScale", "shiftAmp"],
      visibleLayers: ["flow"],
      focusHandles: ["handle-shear"],
      takeaway: "Invertible flows guarantee zero reconstruction loss and precise volume change tracking.",
      whyExplanation: "Numerical stability and round-trip precision (checked to < 1e-11 error) verify that forward density mapping and exact inverse reconstruction preserve exact probability mass without numerical drift.",
      goal: {
        prompt: "Raise shear scale above 1.35 to see steep Jacobian compression.",
        check: (sim) => sim.shearScale > 1.35,
        progressText: (sim) => `Shear: ${sim.shearScale.toFixed(2)}`
      },
      formalization: {
        label: "Change of Variables",
        formula: "x = f^{-1}(y), \\quad p_Y(y) = p_X(f^{-1}(y)) \\left| \\det \\frac{\\partial f^{-1}}{\\partial y} \\right|",
        citations: ["dinh2017realnvp"]
      },
      microCheck: {
        question: "What does a negative log-determinant (compression) signify in the density grid heatmap?",
        options: [
          "Probability density is being compressed into a smaller volume, increasing local probability density",
          "The transformation has collapsed to zero dimensionality",
          "Numerical underflow has occurred in the floating point registers",
          "The latent prior is invalid"
        ],
        correctIndex: 0,
        hint: "Volume compression corresponds to density expansion.",
        explanation: "When volume contracts in latent space, probability density expands proportionally according to the change of variables formula."
      }
    },
    {
      id: "step-3",
      title: "beta-VAE Rate-Distortion Trade-off",
      body: "Switching to the variational autoencoder view, the left curve traces the beta-VAE ELBO objective across penalty weight $\\beta$ while the orange marker shows your current setting. Higher $\\beta$ pushes the posterior toward the Gaussian prior, trading sharper reconstruction for lower KL rate.",
      tryPrompt: "Adjust the beta weight to explore the trade-off between reconstruction fidelity and latent regularization.",
      presetPatch: { view: "vae", beta: 2.6, latentSigma: 0.5, iwaeSamplesK: 1 },
      canvasStage: "vae-rate-distortion",
      bridgePages: [
        {
          id: "bridge-3",
          title: "Amortized Variational Inference",
          body: "Moving from explicit density estimation in flows to amortized inference and variational approximations in VAEs.",
          callout: "beta-VAE balances reconstruction distortion against latent KL regularization."
        }
      ],
      visibleControls: ["beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-beta"],
      takeaway: "beta-VAE balances reconstruction distortion against latent KL regularization.",
      whyExplanation: "Adjusting beta scales the KL divergence penalty relative to reconstruction log-likelihood, illustrating the fundamental rate-distortion trade-off in compressed latent representations (see [Lab M.6](#lab=em-variational-inference-ppca)).",
      goal: {
        prompt: "Set beta weight between 1.0 and 2.0.",
        check: (sim) => sim.beta >= 1.0 && sim.beta <= 2.0,
        progressText: (sim) => `Beta: ${sim.beta.toFixed(2)}`
      },
      formalization: {
        label: "beta-VAE Objective",
        formula: "\\mathcal{L}_{\\beta\\text{-VAE}} = \\mathbb{E}[\\log p_\\theta(x|z)] - \\beta D_{\\text{KL}}(q_\\phi(z|x) || p(z))",
        citations: ["kingma2014vae"]
      }
    },
    {
      id: "step-4",
      title: "IWAE Tightening Bound",
      body: "The right panel plots the Importance Weighted Autoencoder bound $\\mathcal{L}_K$ against the dashed horizontal line marking the exact marginal log-likelihood $\\log p(x)$. Increasing importance samples $K$ averages joint likelihood ratios inside the logarithm, closing the gap monotonically.",
      tryPrompt: "Increase importance samples K to observe the bound rise monotonically toward true log p(x).",
      presetPatch: { view: "vae", beta: 1.0, latentSigma: 0.55, iwaeSamplesK: 8 },
      canvasStage: "vae-iwae",
      bridgePages: [
        {
          id: "bridge-4",
          title: "Multi-Sample Importance Bounds",
          body: "Addressing the looseness of standard ELBO with multi-sample importance weighting.",
          callout: "Importance weighting tightens the evidence lower bound."
        }
      ],
      visibleControls: ["beta", "latentSigma"],
      visibleLayers: ["vae"],
      focusHandles: ["handle-iwae"],
      takeaway: "Increasing importance samples K monotonically tightens the marginal likelihood bound toward true log evidence.",
      whyExplanation: "As K grows, the Importance Weighted Autoencoder (IWAE) bound converges closer to the true log marginal likelihood p(x), overcoming the looseness limitation of standard single-sample VAEs (see [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)).",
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
        question: "How does increasing K affect the IWAE lower bound relative to standard ELBO?",
        options: [
          "It yields a strictly tighter (higher or equal) bound on the log marginal likelihood",
          "It decreases training stability by inflating gradient variance without bound",
          "It converts the probabilistic model into a deterministic autoencoder",
          "It eliminates the need for reconstruction loss entirely"
        ],
        correctIndex: 0,
        hint: "Jensen's inequality operates on the average over K samples.",
        explanation: "By averaging likelihood ratios across K importance samples inside the logarithm, Jensen's inequality guarantees a tighter lower bound."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "RealNVP Architecture",
      question: "What structural property allows RealNVP to compute Jacobian determinants efficiently?",
      options: [
        "Orthogonal weight matrices enforced via spectral normalization",
        "Triangular coupling blocks where scaling and shifting depend only on un-transformed dimensions",
        "Sparse convolutional kernels with fixed receptive fields",
        "Low-rank matrix factorizations of autoencoder bottlenecks"
      ],
      correctIndex: 1,
      hint: "Check triangular dependency.",
      explanation: "RealNVP splits dimensions so transformations only depend on the complementary partition, producing a triangular Jacobian."
    },
    {
      id: "quiz-2",
      title: "Change of Variables",
      question: "In normalizing flows, how is the probability density of a transformed variable computed?",
      options: [
        "By multiplying the base density by the absolute determinant of the Jacobian of the inverse mapping",
        "By integrating over all possible latent trajectories using Monte Carlo sampling",
        "By applying softmax normalization across all grid cells",
        "By taking the gradient of the reconstruction error"
      ],
      correctIndex: 0,
      hint: "Probability mass conservation requires the Jacobian determinant.",
      explanation: "The change of variables theorem scales base density by the inverse Jacobian determinant to preserve total probability mass."
    },
    {
      id: "quiz-3",
      title: "beta-VAE Disentanglement",
      question: "What is the primary effect of increasing the beta hyperparameter in a beta-VAE?",
      options: [
        "It eliminates reconstruction error entirely",
        "It forces latent dimensions to become completely deterministic",
        "It increases the penalty on latent KL divergence, encouraging feature disentanglement at the cost of reconstruction fidelity",
        "It converts the model into an exact normalizing flow"
      ],
      correctIndex: 2,
      hint: "Think about rate-distortion and KL penalty weighting.",
      explanation: "Higher beta heavily weights the KL regularization term, promoting independent latent factors while potentially blurring reconstructions."
    },
    {
      id: "quiz-4",
      title: "Importance Weighted Bound",
      question: "How does IWAE improve upon standard variational inference bounds?",
      options: [
        "By replacing neural networks with linear regression",
        "By using multiple importance samples inside the log expectation, providing a tighter bound",
        "By removing the prior distribution entirely",
        "By enforcing orthogonality in latent space"
      ],
      correctIndex: 1,
      hint: "Multiple samples inside log expectation.",
      explanation: "IWAE averages K joint likelihood ratios before the logarithm, resulting in a tighter bound than standard ELBO."
    },
    {
      id: "quiz-5",
      title: "Generative Modeling Continuum",
      question: "How do normalizing flows and VAEs relate to diffusion models as studied in [Lab 2.6](#lab=probabilistic-inverse-flows-smdp)?",
      options: [
        "They represent disjoint paradigms with no mathematical connection",
        "Flows are restricted to one-dimensional data only",
        "Diffusion models replace probability density entirely with adversarial discriminators",
        "Diffusion models generalize flow and VAE principles by defining continuous stochastic differential equations"
      ],
      correctIndex: 3,
      hint: "Continuous-time stochastic processes connect discrete flows and diffusion.",
      explanation: "Modern score-based diffusion models unify deterministic normalizing flow trajectories and stochastic VAE latent spaces in continuous time."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "RealNVP and Density Estimation Theory",
      category: "theory",
      markdown: "Dinh et al. (2017) introduced RealNVP to address the trade-off between expressive density estimation and tractable Jacobian computation. By restricting transformations to affine coupling layers, forward and inverse passes execute in O(D) time while maintaining exact likelihood evaluation.",
      formula: "p_X(x) = p_Z(f(x)) \\prod_{l=1}^L \\det \\left| \\frac{\\partial y_l}{\\partial x_l} \\right|^{-1}",
      citations: ["dinh2017realnvp", "lippe2025uvadlc"]
    },
    {
      id: "dd-2",
      title: "Variational Inference and the ELBO Gap",
      category: "theory",
      markdown: "Kingma & Welling (2014) established amortized variational inference via the Evidence Lower Bound (ELBO). The gap between ELBO and true marginal log-likelihood equals the inclusive KL divergence between the true posterior and approximate posterior q(z|x).",
      formula: "\\log p(x) - \\mathcal{L}_{\\text{ELBO}} = D_{\\text{KL}}(q(z|x) || p(z|x)) \\ge 0",
      citations: ["kingma2014vae", "lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Importance Weighted Bounds and Tightness",
      category: "systems",
      markdown: "Burda et al. (2015) proved that the IWAE bound L_K is monotonically non-decreasing with respect to K and strictly tighter than ELBO, converging to the true marginal log-likelihood as K approaches infinity under mild regularity conditions.",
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
    if (sim.view === "flow") {
      const res = computeAffineCouplingFlow({
        numLayers: sim.numLayers,
        shearScale: sim.shearScale,
        shiftAmp: sim.shiftAmp
      });
      return [
        { label: "Layers", value: String(sim.numLayers), tone: "blue" },
        { label: "Shear", value: sim.shearScale.toFixed(2), tone: "orange" },
        { label: "Round-Trip", value: res.maxRoundTripError.toExponential(1), tone: "green" }
      ];
    } else {
      const res = computeBetaVaeIwae({
        beta: sim.beta,
        latentSigma: sim.latentSigma,
        iwaeSamplesK: sim.iwaeSamplesK
      });
      return [
        { label: "Beta", value: sim.beta.toFixed(2), tone: "blue" },
        { label: "ELBO", value: res.elbo.toFixed(2), tone: "orange" },
        { label: "IWAE K", value: String(sim.iwaeSamplesK), tone: "purple" }
      ];
    }
  },

  getHandles(safe: SafeRect, state: LabRenderState<LabD2Sim>): DragHandle[] {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    if (sim.view === "flow") {
      return [
        {
          id: "handle-shear",
          x: panels.left.x + panels.left.w * 0.5,
          y: panels.left.y + panels.left.h - 20,
          radius: 10,
          label: `Shear: ${sim.shearScale.toFixed(2)}`
        }
      ];
    }
    return [
      {
        id: "handle-beta",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 20,
        radius: 10,
        label: `Beta: ${sim.beta.toFixed(2)}`
      },
      {
        id: "handle-iwae",
        x: panels.right.x + panels.right.w * 0.5,
        y: panels.right.y + panels.right.h - 20,
        radius: 10,
        label: `K: ${sim.iwaeSamplesK}`
      }
    ];
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabD2Sim): void {
    if (handleId === "handle-shear") {
      sim.shearScale = clamp(sim.shearScale + ctx.dx * 0.005, 0.1, 1.8);
    } else if (handleId === "handle-beta") {
      sim.beta = clamp(sim.beta + ctx.dx * 0.01, 0.1, 4.0);
    } else if (handleId === "handle-iwae") {
      const validKs = [1, 2, 4, 8, 16, 32];
      const curIdx = Math.max(0, validKs.indexOf(sim.iwaeSamplesK));
      const deltaIdx = ctx.dx > 6 ? 1 : ctx.dx < -6 ? -1 : 0;
      if (deltaIdx !== 0) {
        sim.iwaeSamplesK = validKs[clamp(curIdx + deltaIdx, 0, validKs.length - 1)];
      }
    }
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD2Sim>): void {
    syncSimWithParams(state.sim, state.params);
    const p = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      p.view === "flow" ? "RealNVP Density Flow" : "beta VAE Rate-Distortion",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      p.view === "flow" ? "Jacobian & Log-Det" : "IWAE Tightening Bound",
      undefined,
      PALETTE.blue
    );

    ctx.save();
    if (p.view === "flow") {
      const flowRes = computeAffineCouplingFlow({
        numLayers: p.numLayers,
        shearScale: p.shearScale,
        shiftAmp: p.shiftAmp
      });

      // Left panel: Density heatmap & warped grid
      const pad = 24;
      const plotW = left.w - pad * 2;
      const plotH = left.h - pad * 2 - 20;
      const ox = left.x + pad;
      const oy = left.y + pad + 15;

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(ox, oy, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(ox, oy, plotW, plotH);

      // Draw density grid points
      const gridN = 21;
      const cellW = plotW / (gridN - 1);
      const cellH = plotH / (gridN - 1);

      flowRes.densityGrid.forEach((item, idx) => {
        const i = Math.floor(idx / gridN);
        const j = idx % gridN;
        const xPos = ox + i * cellW;
        const yPos = oy + plotH - j * cellH; // invert y

        const densNorm = Math.min(1, item.density * 1.5);
        const red = Math.floor(255 * (1 - densNorm));
        const blueVal = Math.floor(255 * densNorm);
        ctx.fillStyle = `rgba(${red}, 120, ${blueVal}, 0.35)`;
        ctx.fillRect(xPos - cellW * 0.5, yPos - cellH * 0.5, cellW, cellH);
      });

      // Draw warped grid lines
      ctx.strokeStyle = "rgba(42, 120, 214, 0.4)";
      ctx.lineWidth = 1;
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

      // Draw transformed samples
      ctx.fillStyle = PALETTE.orange;
      flowRes.transformedSamples.forEach((pt) => {
        const px = ox + ((pt[0] + 3.5) / 7.0) * plotW;
        const py = oy + plotH - ((pt[1] + 3.5) / 7.0) * plotH;
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`Layers: ${p.numLayers} | Shear: ${p.shearScale.toFixed(2)}`, ox + 8, oy + 18);

      // Right panel: Log-Det grid & Round-Trip Error
      const rPad = 24;
      const rPlotW = right.w - rPad * 2;
      const rPlotH = right.h - rPad * 2 - 50;
      const rOx = right.x + rPad;
      const rOy = right.y + rPad + 15;

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(rOx, rOy, rPlotW, rPlotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rOx, rOy, rPlotW, rPlotH);

      flowRes.logDetGrid.forEach((logDet, idx) => {
        const i = Math.floor(idx / gridN);
        const j = idx % gridN;
        const xPos = rOx + i * (rPlotW / (gridN - 1));
        const yPos = rOy + rPlotH - j * (rPlotH / (gridN - 1));

        const val = clamp(logDet / 2.0, -1, 1);
        const rColor = val < 0 ? Math.floor(255 * Math.abs(val)) : 30;
        const bColor = val > 0 ? Math.floor(255 * val) : 30;
        ctx.fillStyle = `rgba(${rColor}, 80, ${bColor}, 0.45)`;
        ctx.fillRect(xPos - rPlotW / gridN * 0.5, yPos - rPlotH / gridN * 0.5, rPlotW / gridN, rPlotH / gridN);
      });

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`Max Round-Trip Error: ${flowRes.maxRoundTripError.toExponential(2)} (< 1e-11)`, rOx + 8, rOy + rPlotH + 24);
      ctx.fillText("Jacobian Log-Det Heatmap (Red=Compress, Blue=Expand)", rOx + 8, rOy - 6);

    } else {
      const vaeRes = computeBetaVaeIwae({
        beta: p.beta,
        latentSigma: p.latentSigma,
        iwaeSamplesK: p.iwaeSamplesK
      });

      // Left panel: beta curve (KL rate vs reconLL distortion)
      const pad = 24;
      const plotW = left.w - pad * 2;
      const plotH = Math.max(44, left.h - pad * 2 - 48);
      const ox = left.x + pad;
      const oy = left.y + pad + 12;

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(ox, oy, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(ox, oy, plotW, plotH);

      // Plot beta curve
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      vaeRes.betaCurve.forEach((pt, idx) => {
        const px = ox + ((pt.beta - 0.1) / 3.9) * plotW;
        const py = oy + plotH - ((pt.elbo + 25) / 20) * plotH;
        const clampedY = clamp(py, oy, oy + plotH);
        if (idx === 0) ctx.moveTo(px, clampedY);
        else ctx.lineTo(px, clampedY);
      });
      ctx.stroke();

      // Highlight current beta point
      const curPx = ox + ((p.beta - 0.1) / 3.9) * plotW;
      const curPt = vaeRes.betaCurve.find((c) => Math.abs(c.beta - p.beta) < 0.15) || vaeRes.betaCurve[0];
      const curPy = oy + plotH - ((curPt.elbo + 25) / 20) * plotH;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(curPx, clamp(curPy, oy, oy + plotH), 6, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`Beta: ${p.beta.toFixed(2)} | ELBO: ${curPt.elbo.toFixed(2)}`, ox + 8, oy + 14);
      ctx.fillText("beta-VAE Rate-Distortion Curve", ox + 8, oy - 6);

      // Right panel: IWAE curve across K
      const rPad = 24;
      const rPlotW = right.w - rPad * 2;
      const rPlotH = Math.max(44, right.h - rPad * 2 - 48);
      const rOx = right.x + rPad;
      const rOy = right.y + rPad + 12;

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(rOx, rOy, rPlotW, rPlotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rOx, rOy, rPlotW, rPlotH);

      // Plot IWAE curve
      const kVals = [1, 2, 4, 8, 16, 32];
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.beginPath();
      vaeRes.iwaeCurve.forEach((pt, idx) => {
        const kIdx = kVals.indexOf(pt.k);
        const px = rOx + (kIdx / (kVals.length - 1)) * rPlotW;
        const py = rOy + rPlotH - ((pt.bound + 18) / 8) * rPlotH;
        const clampedY = clamp(py, rOy, rOy + rPlotH);
        if (idx === 0) ctx.moveTo(px, clampedY);
        else ctx.lineTo(px, clampedY);
      });
      ctx.stroke();

      // True log px dashed line
      const truePy = rOy + rPlotH - ((vaeRes.trueLogPx + 18) / 8) * rPlotH;
      ctx.strokeStyle = PALETTE.orange;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(rOx, clamp(truePy, rOy, rOy + rPlotH));
      ctx.lineTo(rOx + rPlotW, clamp(truePy, rOy, rOy + rPlotH));
      ctx.stroke();
      ctx.setLineDash([]);

      // Highlight selected K
      const selKIdx = kVals.indexOf(p.iwaeSamplesK);
      const selPx = rOx + (selKIdx / (kVals.length - 1)) * rPlotW;
      const selPt = vaeRes.iwaeCurve.find((c) => c.k === p.iwaeSamplesK) || vaeRes.iwaeCurve[0];
      const selPy = rOy + rPlotH - ((selPt.bound + 18) / 8) * rPlotH;

      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(selPx, clamp(selPy, rOy, rOy + rPlotH), 6, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`IWAE K=${p.iwaeSamplesK} | Bound: ${selPt.bound.toFixed(2)}`, rOx + 8, rOy + 14);
      ctx.fillText("IWAE Bound vs True Log p(x)", rOx + 8, rOy - 6);
    }

    ctx.restore();

    // Draw drag handles
    const handles = labD2VaeNormalizingFlows.getHandles!(safe, state);
    handles.forEach((h) => {
      const focused = isHandleFocused(state, h.id);
      drawDragHandle(ctx, h, { hovered: focused });
    });
  },

  Inspector: LabD2Inspector
};
