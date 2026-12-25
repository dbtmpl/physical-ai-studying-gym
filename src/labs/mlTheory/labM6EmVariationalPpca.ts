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
  drawPillLabel,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeFactorAnalysisAndIca,
  computeGmmEm,
  computePpca
} from "../../sim/mlTheoryPartB";

export interface LabM6Sim {
  view: "em" | "ppca" | "fa_ica";
  emSteps: number;
  sep: number;
  noiseSigma2: number;
  sensorNoiseY: number;
  icaAngleDeg: number;
  icaMixAngleDeg: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "em",
  emSteps: 1,
  sep: 2.4,
  noiseSigma2: 0.4,
  sensorNoiseY: 1.4,
  icaAngleDeg: 0,
  icaMixAngleDeg: 35
};

function toSimParams(params: LabParams): LabM6Sim {
  const viewRaw = String(params.view ?? "em");
  const view: "em" | "ppca" | "fa_ica" =
    viewRaw === "ppca" || viewRaw === "fa_ica" ? viewRaw : "em";
  const emSteps = Math.max(0, Math.min(20, Math.round(Number(params.emSteps ?? 1))));
  const sep = clamp(Number(params.sep ?? 2.4), 1.2, 3.6);
  const noiseSigma2 = clamp(Number(params.noiseSigma2 ?? 0.4), 0.05, 2.5);
  const sensorNoiseY = clamp(Number(params.sensorNoiseY ?? 1.4), 0.15, 2.0);
  const icaAngleDeg = Math.round(clamp(Number(params.icaAngleDeg ?? 0), 0, 90));
  const icaMixAngleDeg = Math.round(clamp(Number(params.icaMixAngleDeg ?? 35), -60, 60));
  const lastParamsKey = `${view}|${emSteps}|${sep.toFixed(2)}|${noiseSigma2.toFixed(2)}|${sensorNoiseY.toFixed(2)}|${icaAngleDeg}|${icaMixAngleDeg}`;
  return {
    view,
    emSteps,
    sep,
    noiseSigma2,
    sensorNoiseY,
    icaAngleDeg,
    icaMixAngleDeg,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabM6Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getPanelTrackGeometry(panel: { x: number; y: number; w: number; h: number }) {
  const isCompactH = panel.h < 148;
  const pad = isCompactH ? (panel.h < 120 ? 6 : 8) : panel.w < 460 ? 10 : 12;
  const x0 = panel.x + pad + 24;
  const x1 = panel.x + panel.w - pad - 24;
  const y = panel.y + panel.h - pad - 10;
  return { x0, x1, span: Math.max(20, x1 - x0), y };
}

function drawSliderRail(
  ctx: CanvasRenderingContext2D,
  x0: number,
  x1: number,
  y: number,
  t: number,
  accent: string
): void {
  ctx.save();
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x1, y);
  ctx.stroke();

  ctx.strokeStyle = accent;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x0 + clamp(t, 0, 1) * (x1 - x0), y);
  ctx.stroke();
  ctx.restore();
}

const LabM6Inspector: React.FC<LabInspectorProps<LabM6Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Latent Model View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { id: "em", label: "EM GMM" },
          { id: "ppca", label: "PPCA" },
          { id: "fa_ica", label: "FA & ICA" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.id,
              onClick: () => setParam("view", v.id),
              style: {
                flex: 1,
                padding: "6px 10px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.view === v.id ? PALETTE.blue : PALETTE.soft,
                color: p.view === v.id ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.label
          )
        )
      )
    ),
    p.view === "em" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "GMM EM Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `EM Iterations: ${p.emSteps}`),
          React.createElement("input", {
            type: "range",
            min: 0,
            max: 20,
            step: 1,
            value: p.emSteps,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("emSteps", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Cluster Separation: ${p.sep.toFixed(1)}`),
          React.createElement("input", {
            type: "range",
            min: 1.2,
            max: 3.6,
            step: 0.1,
            value: p.sep,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sep", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "ppca" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "PPCA Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Noise Variance: ${p.noiseSigma2.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.05,
            max: 2.5,
            step: 0.05,
            value: p.noiseSigma2,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("noiseSigma2", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "fa_ica" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Factor Analysis & ICA Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Channel Y Noise: ${p.sensorNoiseY.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.15,
            max: 2.0,
            step: 0.05,
            value: p.sensorNoiseY,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sensorNoiseY", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Unmixing Angle: ${p.icaAngleDeg} deg`),
          React.createElement("input", {
            type: "range",
            min: 0,
            max: 90,
            step: 1,
            value: p.icaAngleDeg,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("icaAngleDeg", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Source Mixing Angle: ${p.icaMixAngleDeg} deg`),
          React.createElement("input", {
            type: "range",
            min: -60,
            max: 60,
            step: 5,
            value: p.icaMixAngleDeg,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("icaMixAngleDeg", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      )
  );
};

export const labM6EmVariationalPpca: LabDefinition<LabM6Sim> = {
  slug: "em-variational-inference-ppca",
  code: "M.6",
  title: "Latent Mixtures, EM, PPCA, Factor Analysis & ICA",
  shortTitle: "EM, PPCA, FA & ICA",
  subtitle: "Expectation-Maximization for Gaussian mixtures, isotropic PPCA shrinkage, heteroscedastic Factor Analysis, and FastICA source demixing.",
  pillarId: "ml_theory",
  tags: ["ML Theory", "Foundational"],
  previewKind: "variational-em",
  controlsSummary: "Step through GMM EM iterations, adjust PPCA isotropic noise shrinkage, compare Factor Analysis against PPCA under anisotropic sensor noise, and rotate FastICA demixing angles.",
  landmarkPapers: ["bishop2006prml"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabM6Sim => toSimParams(params),
  resetSim: (sim: LabM6Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Latent Model View",
      options: [
        { value: "em", label: "EM GMM" },
        { value: "ppca", label: "PPCA" },
        { value: "fa_ica", label: "FA & ICA" }
      ]
    },
    {
      kind: "slider",
      key: "emSteps",
      label: "EM Iterations",
      min: 0,
      max: 20,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "em") === "em"
    },
    {
      kind: "slider",
      key: "sep",
      label: "Cluster Separation",
      min: 1.2,
      max: 3.6,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "em") === "em"
    },
    {
      kind: "slider",
      key: "noiseSigma2",
      label: "Noise Variance",
      min: 0.05,
      max: 2.5,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "em") === "ppca"
    },
    {
      kind: "slider",
      key: "sensorNoiseY",
      label: "Channel Y Noise",
      min: 0.15,
      max: 2.0,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "em") === "fa_ica"
    },
    {
      kind: "slider",
      key: "icaAngleDeg",
      label: "Unmixing Angle",
      min: 0,
      max: 90,
      step: 1,
      unit: "deg",
      visibleWhen: (p) => String(p.view ?? "em") === "fa_ica"
    },
    {
      kind: "slider",
      key: "icaMixAngleDeg",
      label: "Mixing Angle",
      min: -60,
      max: 60,
      step: 5,
      unit: "deg",
      visibleWhen: (p) => String(p.view ?? "em") === "fa_ica"
    }
  ],

  presets: [
    {
      id: "em-preset",
      label: "GMM EM Convergence",
      description: "Soft cluster responsibilities and monotone ELBO ascent across 8 EM steps.",
      params: { view: "em", emSteps: 8, sep: 2.4 }
    },
    {
      id: "ppca-preset",
      label: "PPCA Noise Shrinkage",
      description: "Isotropic sensor noise pulling latent factor reconstructions toward the sample mean.",
      params: { view: "ppca", noiseSigma2: 1.2 }
    },
    {
      id: "fa-ica-preset",
      label: "FA vs. PPCA & FastICA",
      description: "Heteroscedastic Factor Analysis resilience and non-Gaussian FastICA demixing.",
      params: { view: "fa_ica", sensorNoiseY: 1.6, icaAngleDeg: 35, icaMixAngleDeg: 35 }
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Unsupervised Telemetry",
      title: "1. Discovering Hidden Regimes Without Labels",
      body: "An autonomous robot logs unlabeled 2D sensor readings across three hidden operating regimes: idle, cruising, and climbing. On the left panel, 36 telemetry points sit beneath three unaligned Gaussian ellipses at iteration 0. A Gaussian Mixture Model (GMM) models these points as a sum of three Gaussians, yet it has no one-shot closed-form solution. Unknown cluster labels trap that sum inside every logarithm $\\ln p(X \\mid \\theta)$, coupling all component parameters together. On the right panel, the Evidence Lower Bound (ELBO) gives a tractable floor beneath $\\ln p(X \\mid \\theta)$ that Expectation-Maximization (EM) climbs with no learning rate.",
      callout: "Expectation-Maximization discovers latent regimes and component covariances from unlabeled observations.",
      presetPatch: { view: "em", emSteps: 0, sep: 2.4 }
    },
    {
      id: "intro-2",
      kicker: "Expectation-Maximization",
      title: "2. Soft Responsibilities and Monotone Ascent",
      body: "Each EM cycle splits the coupled problem into two closed-form halves. In the E-step (Expectation), we freeze the ellipses and compute each point's **soft responsibility** $\\gamma_{nk} \\in [0, 1]$: the posterior probability that component $k$ generated point $n$, blending point colors on the left. Setting the auxiliary distribution $q(Z)$ to that exact posterior zeroes the Kullback-Leibler gap $D_{\\mathrm{KL}}(q \\parallel p)$, so the ELBO touches true log-likelihood tangentially. In the M-step (Maximization), we freeze $\\gamma_{nk}$ and update mixing weights $\\pi_k$, means $\\mu_k$, and covariances $\\Sigma_k$ via weighted averages, guaranteeing monotone ELBO ascent.",
      callout: "Advancing EM iterations guarantees non-decreasing marginal log-likelihood at every step.",
      presetPatch: { view: "em", emSteps: 6, sep: 2.4 }
    },
    {
      id: "intro-3",
      kicker: "Probabilistic PCA",
      title: "3. Continuous Latents Under Isotropic Noise",
      body: "Not every hidden state is a discrete cluster; motor load varies along a continuous latent dial $z \\sim \\mathcal{N}(0, 1)$. Standard PCA projects data orthogonally along gray segments, treating all scatter as pure signal. Probabilistic PCA (PPCA) instead uses $x = W z + \\mu + \\epsilon$, with loading $W$, mean $\\mu$, and **isotropic noise** $\\sigma^2 I$ (equal variance $\\sigma^2$ along every axis, identity matrix $I$). Bayes' rule scales each latent estimate by signal variance over total variance. As noise $\\sigma^2$ grows, purple reconstructions $W \\mathbb{E}[z \\mid x]$ undergo **Bayesian shrinkage**, pulling inward toward the orange mean crosshair.",
      callout: "As isotropic noise grows, PPCA scales latent reconstructions down toward the sample mean.",
      presetPatch: { view: "ppca", noiseSigma2: 0.4 }
    },
    {
      id: "intro-4",
      kicker: "Factor Analysis",
      title: "4. Diagonal Noise Defeats Anisotropic Skew",
      body: "Real sensor rigs mix channels with unequal precision, such as a crisp encoder on X paired with a vibrating accelerometer on Y (**anisotropic**, or heteroscedastic, noise). Because PPCA enforces equal variance $\\sigma^2 I$ across both axes, it mistakes noisy vertical scatter for shared structure and tilts its orange axis steeply toward Y. Factor Analysis (FA) replaces $\\sigma^2 I$ with a **diagonal noise matrix** $\\Psi = \\operatorname{diag}(\\psi_x, \\psi_y)$, assigning each channel its own unique variance $\\psi_i$. Absorbing Y's extra jitter into $\\psi_y$ lets the blue FA axis stay locked onto the true 45-degree dashed green signal.",
      callout: "Factor Analysis separates unique per-sensor noise from shared latent covariance.",
      presetPatch: { view: "fa_ica", sensorNoiseY: 1.6, icaAngleDeg: 0, icaMixAngleDeg: 35 }
    },
    {
      id: "intro-5",
      kicker: "Independent Components",
      title: "5. Beyond Covariance via Non-Gaussianity",
      body: "Suppose two microphones record overlapping speakers, mixing independent sources linearly. Symmetric **ZCA whitening** (zero-phase component analysis, applying $\\Sigma^{-1/2}$) rescales and decorrelates the mixture to identity covariance $I$, a round unit circle. Because any rotation keeps a circle's covariance equal to $I$, second-order variance cannot unmix the voices. Speech and impacts are **super-Gaussian** (sharply peaked with heavy tails), forming a four-armed star. **FastICA** maximizes **excess kurtosis** $\\kappa(u) = \\mathbb{E}[u^4] - 3$ (peakiness minus a Gaussian's 3), aligning the star arms onto the axes.",
      callout: "Non-Gaussianity breaks the rotational symmetry left unresolved by PCA and whitening.",
      presetPatch: { view: "fa_ica", sensorNoiseY: 1.4, icaAngleDeg: 35, icaMixAngleDeg: 35 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "GMM Expectation-Maximization",
      body: "Start from three poorly placed unit-circle ellipses at iteration 1, where each point's hue blends the three component colors (blue, green, amber) by its current **soft responsibility** $\\gamma_{nk}$. Drag the Steps handle or raise EM Iterations to watch the E-step and M-step alternate in real time. Each E-step updates responsibilities $\\gamma_{nk}$ with the ellipses frozen, while each M-step moves the colored X means and reshapes the ellipses to wrap each cluster. Watch how the right-hand ELBO curve rises sharply on early iterations and then flattens as the ellipses settle.",
      tryPrompt: "Increase EM iterations to at least 5 (using the slider or dragging the Steps handle) to align all three ellipses.",
      visibleControls: ["view", "emSteps", "sep"],
      visibleLayers: ["points", "ellipses", "means"],
      focusHandles: ["m6-em-steps"],
      presetPatch: { view: "em", emSteps: 1, sep: 2.4 },
      whyExplanation: "Unobserved cluster labels trap a sum of three Gaussians inside the logarithm of the data likelihood, preventing a closed-form maximum. Introducing posterior responsibilities turns each M-step into exact weighted mean and covariance estimates that monotonically tighten and raise the Evidence Lower Bound.",
      takeaway: "EM alternates soft responsibility estimation with weighted Gaussian updates to fit multi-modal data.",
      goal: {
        prompt: "Set EM iterations to 5 or more.",
        check: (sim: LabM6Sim) => sim.view === "em" && sim.emSteps >= 5
      },
      formalization: {
        label: "EM Lower Bound Identity",
        formula: "\\ln p(X \\mid \\theta) = \\mathcal{L}(q, \\theta) + D_{\\text{KL}}(q \\parallel p)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "What does the E-step compute in Gaussian Mixture EM?",
        options: [
          "Soft posterior responsibilities of each component for every data point",
          "Exact posterior covariance across all model parameters jointly",
          "Hard nearest-centroid assignments with zero overlap",
          "A single isotropic noise variance shared across clusters"
        ],
        correctIndex: 0,
        hint: "The E-step evaluates the posterior over discrete latent assignments given current parameters.",
        explanation: "The E-step sets the variational distribution equal to the exact posterior over latent cluster assignments, yielding soft responsibilities between 0 and 1."
      }
    },
    {
      id: "step-2",
      title: "Monotone ELBO Ascent and Cluster Separation",
      body: "Now inspect closely overlapping clusters at Cluster Separation 1.6 after 2 EM iterations. The colors of points between neighboring clusters stay muddy because their **soft responsibilities** $\\gamma_{nk}$ remain split across competing ellipses. Look at the right-hand panel: every blue dot marks one completed EM cycle, with the current iteration highlighted in orange. Raise both EM Iterations to at least 10 and Cluster Separation to at least 2.6, and notice how wider gaps push the curve higher and speed up convergence.",
      tryPrompt: "Raise EM iterations to 10 or more and increase Cluster Separation to at least 2.6.",
      visibleControls: ["view", "emSteps", "sep"],
      visibleLayers: ["elboCurve"],
      focusHandles: ["m6-em-steps"],
      presetPatch: { view: "em", emSteps: 2, sep: 1.6 },
      bridgePages: [
        {
          id: "bridge-em-elbo",
          kicker: "Bridge: Convergence Geometry",
          title: "Why ELBO Never Steps Downward",
          body: "Why can an EM cycle never step downward on the log-likelihood curve? In the E-step, setting $q(Z) = p(Z \\mid X, \\theta^{(t)})$ makes the Kullback-Leibler divergence $D_{\\mathrm{KL}}(q \\parallel p)$ exactly zero, so the ELBO touches the true log-likelihood $\\ln p(X \\mid \\theta)$ tangentially at the current parameters. In the M-step, maximizing that lower bound over $\\theta$ pushes the ELBO up, which drags the true log-likelihood up by at least as much until a stationary point is reached. When $q(Z)$ must be restricted to a simpler family, [Lab M.10](#lab=variational-inference-ep-sparse-gp) generalizes this exact same bound.",
          callout: "Notice how well-separated clusters converge rapidly while overlapping clusters plateau lower.",
          presetPatch: { view: "em", emSteps: 8, sep: 1.5 }
        }
      ],
      whyExplanation: "Separating the clusters removes ambiguity in component posteriors, driving responsibilities toward 0 or 1 so each M-step allocates data cleanly to a single Gaussian. Because the bound is always tight after the E-step, the true marginal log-likelihood cannot decrease without any learning-rate tuning.",
      takeaway: "Every complete E-M cycle raises or preserves the Evidence Lower Bound until convergence.",
      goal: {
        prompt: "Reach at least 10 EM iterations with Cluster Separation at 2.6 or higher.",
        check: (sim: LabM6Sim) => sim.view === "em" && sim.emSteps >= 10 && sim.sep >= 2.6
      },
      formalization: {
        label: "GMM Evidence Lower Bound",
        formula: "\\mathcal{L}(q, \\theta) = \\sum_{n=1}^{N} \\sum_{k=1}^{K} \\gamma_{nk} \\ln \\left(\\frac{\\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k)}{\\gamma_{nk}}\\right)",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Probabilistic PCA Noise Shrinkage",
      body: "Switch the Latent Model View to PPCA to see 28 blue observed samples projected onto a dashed 1D principal axis through the orange mean crosshair. Thin gray segments show standard orthogonal PCA projections, while purple dots show PPCA's posterior reconstructions $W \\mathbb{E}[z \\mid x]$. On the right panel, four horizontal gauges compare the top two sample eigenvalues against the current isotropic noise variance $\\sigma^2$ and resulting shrinkage percentage. Raise Noise Variance to 1.5 or higher and watch the purple dots slide steadily inward toward the orange mean.",
      tryPrompt: "Increase Noise Variance to 1.5 or higher and watch the shrinkage gauge and purple reconstructions pull inward.",
      visibleControls: ["view", "noiseSigma2"],
      visibleLayers: ["ppcaRecon", "pcaRecon", "points"],
      focusHandles: ["m6-ppca-noise"],
      presetPatch: { view: "ppca", noiseSigma2: 0.4 },
      bridgePages: [
        {
          id: "bridge-ppca",
          kicker: "Bridge: Discrete to Continuous Latents",
          title: "From Mixture Indices to Gaussian Subspaces",
          body: "Up to now, the hidden variable was a discrete cluster index picking one of three Gaussian ellipses. Probabilistic PCA replaces that label with a continuous scalar factor $z \\sim \\mathcal{N}(0, 1)$, generating each 2D observation linearly through $x = W z + \\mu + \\epsilon$ with isotropic noise $\\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I)$. Applying the Gaussian conditioning identities from [Lab M.2](#lab=gaussian-precision-exponential-family) yields a closed-form posterior mean $\\mathbb{E}[z \\mid x]$. As sensor noise grows, the model trusts noisy deviations less and shrinks latent reconstructions smoothly toward the sample mean.",
          callout: "When observation noise variance dominates signal eigenvalue $\\lambda_1$, the shrinkage factor drops toward zero.",
          presetPatch: { view: "ppca", noiseSigma2: 0.2 }
        }
      ],
      whyExplanation: "Raising isotropic noise variance reduces the estimated signal loading norm $\\|w_{\\mathrm{ML}}\\|^2 = \\max(0, \\lambda_1 - \\sigma^2)$ and lowers the Bayesian shrinkage ratio $\\|w\\|^2 / (\\|w\\|^2 + \\sigma^2)$. As noise rivals the top eigenvalue $\\lambda_1$, optimal linear estimation pulls every reconstruction toward the prior mean to avoid amplifying noise.",
      takeaway: "PPCA performs Bayesian shrinkage along the principal subspace proportional to signal-to-noise ratio.",
      goal: {
        prompt: "Set Noise Variance to 1.5 or higher.",
        check: (sim: LabM6Sim) => sim.view === "ppca" && sim.noiseSigma2 >= 1.5
      },
      formalization: {
        label: "PPCA Generative Model & Shrinkage",
        formula: "x = W z + \\mu + \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I), \\quad \\mathbb{E}[z \\mid x] = (W^\\top W + \\sigma^2 I)^{-1} W^\\top (x - \\mu)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Why do PPCA reconstructions move closer to the data mean as noise variance grows?",
        options: [
          "PPCA discards the largest eigenvector and projects onto the smallest",
          "The posterior mean shrinks latent projections by signal variance over total variance",
          "Standard PCA automatically subtracts isotropic noise from data points",
          "PPCA enforces zero correlation between observed dimensions"
        ],
        correctIndex: 1,
        hint: "Look at the denominator (W^T W + sigma^2 I) in the latent posterior expectation.",
        explanation: "Because observations combine true latent signal with noise variance sigma^2, the Bayes-optimal linear estimator attenuates projections by ||w||^2 / (||w||^2 + sigma^2)."
      }
    },
    {
      id: "step-4",
      title: "Factor Analysis vs. PPCA and FastICA Demixing",
      body: "Switch to the FA & ICA view to examine both anisotropic noise and blind source separation side by side. On the left panel, heavy vertical jitter pulls the solid orange PPCA axis far off the dashed green 45-degree true signal, while the solid blue Factor Analysis axis absorbs channel Y's variance in diagonal $\\Psi$ and stays accurate. On the right panel, 300 **ZCA-whitened** samples from two mixed Laplace sources form a tilted four-armed star. Drag the Unmix Deg handle or adjust Unmixing Angle until the star turns green and excess kurtosis peaks near the optimum.",
      tryPrompt: "Adjust Unmixing Angle until excess kurtosis matches the FastICA optimum (around 35 degrees for the default mixture).",
      visibleControls: ["view", "sensorNoiseY", "icaAngleDeg", "icaMixAngleDeg"],
      visibleLayers: ["fa", "ica"],
      focusHandles: ["m6-fa-noise", "m6-ica-angle"],
      presetPatch: { view: "fa_ica", sensorNoiseY: 1.4, icaAngleDeg: 0, icaMixAngleDeg: 35 },
      bridgePages: [
        {
          id: "bridge-fa-ica",
          kicker: "Bridge: Isotropic vs. Diagonal & Non-Gaussian",
          title: "Fixing Heteroscedastic Noise and Rotational Ambiguity",
          body: "Switching from isotropic $\\sigma^2 I$ to diagonal $\\Psi = \\operatorname{diag}(\\psi_x, \\psi_y)$ fixes heteroscedastic sensor noise, keeping Factor Analysis accurate even when one channel vibrates violently. Yet even FA has a hidden blind spot when the latent vector is Gaussian: any orthogonal rotation $W \\mapsto W R$ produces the exact same marginal covariance $W W^\\top + \\Psi$. Independent Component Analysis breaks that rotational tie whenever physical sources are non-Gaussian. After symmetric ZCA whitening normalizes covariance to $I$, rotating to maximize fourth-order excess kurtosis isolates the true independent axes.",
          callout: "Watch how Factor Analysis stays locked onto the true 45-degree signal while FastICA aligns the star arms.",
          presetPatch: { view: "fa_ica", sensorNoiseY: 1.6, icaAngleDeg: 0, icaMixAngleDeg: 35 }
        }
      ],
      whyExplanation: "Second-order statistics cannot resolve the orthogonal mixing angle left after ZCA whitening forces sample covariance to the identity matrix. Maximizing excess kurtosis $\\mathbb{E}[u^4] - 3$ searches for directions with the sharpest peaks and heaviest tails, recovering the sparse super-Gaussian Laplace sources up to sign and axis swap.",
      takeaway: "Factor Analysis models per-channel noise variance, while FastICA exploits non-Gaussianity to unmix orthogonal rotations.",
      goal: {
        prompt: "Tune Unmixing Angle within 0.15 kurtosis of the FastICA optimum.",
        check: (sim: LabM6Sim) => {
          if (sim.view !== "fa_ica") return false;
          const res = computeFactorAnalysisAndIca({
            sensorNoiseY: sim.sensorNoiseY,
            icaAngleDeg: sim.icaAngleDeg,
            icaMixAngleDeg: sim.icaMixAngleDeg
          });
          return Math.abs(res.ica.currentKurtosis - res.ica.optimalKurtosis) <= 0.15;
        }
      },
      formalization: {
        label: "Factor Analysis & Excess Kurtosis",
        formula: "x = W z + \\mu + \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, \\Psi), \\quad \\kappa(u) = \\mathbb{E}[u^4] - 3",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Why does Factor Analysis outperform isotropic PPCA when channel Y has much higher noise than channel X?",
        options: [
          "Factor Analysis applies a nonlinear kernel before eigendecomposition",
          "Factor Analysis maximizes fourth-order kurtosis instead of likelihood",
          "Factor Analysis fits a diagonal noise covariance Psi so channel-specific noise does not skew W",
          "Factor Analysis forces the loading vector W to have unit L1 norm"
        ],
        correctIndex: 2,
        hint: "Compare isotropic sigma^2 I in PPCA with diagonal Psi = diag(psi_1, psi_2) in Factor Analysis.",
        explanation: "Factor Analysis allows each observed coordinate to have its own noise variance psi_i, preventing a single noisy sensor from rotating the inferred shared factor."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "E-Step Purpose",
      question: "What is the primary role of the E-step in Gaussian Mixture Expectation-Maximization?",
      options: [
        "Updating component covariance matrices via Cholesky factorization",
        "Maximizing complete-data log-likelihood with fixed weights",
        "Computing posterior responsibilities of latent components for each point",
        "Estimating isotropic noise variance shrinkage factors"
      ],
      correctIndex: 2,
      hint: "E stands for Expectation of the discrete latent component indicator.",
      explanation: "The E-step evaluates the posterior probability (responsibility) that each Gaussian component generated each observed sample under current parameters."
    },
    {
      id: "q2",
      title: "EM Monotone Ascent",
      question: "In GMM EM convergence, what guarantees that marginal log-likelihood never decreases across iterations?",
      options: [
        "Convexity of the mixture proportions",
        "Orthogonalization of component mean vectors",
        "Clamping all eigenvalues to unit variance",
        "Maximizing the tight Evidence Lower Bound in the M-step"
      ],
      correctIndex: 3,
      hint: "After the E-step makes the bound tight, the M-step raises the bound.",
      explanation: "Because the E-step matches q to the exact posterior (zero KL gap) and the M-step maximizes the ELBO over parameters, the marginal log-likelihood cannot decrease."
    },
    {
      id: "q3",
      title: "PPCA vs. Standard PCA",
      question: "What distinguishes Probabilistic PCA from standard orthogonal PCA?",
      options: [
        "PPCA requires non-linear RBF kernel mappings",
        "PPCA defines a generative linear-Gaussian model with explicit isotropic noise variance",
        "PPCA eliminates the need for covariance eigenvalues",
        "PPCA restricts latent variables to discrete categorical states"
      ],
      correctIndex: 1,
      hint: "Think about the generative noise term epsilon added to Wz + mu.",
      explanation: "PPCA formulates dimensionality reduction as a generative Gaussian latent variable model with isotropic observation noise $\\sigma^2 I$, inducing Bayesian shrinkage."
    },
    {
      id: "q4",
      title: "Factor Analysis Resilience",
      question: "When one sensor channel suffers much larger independent noise than others, why does Factor Analysis recover the latent axis better than PPCA?",
      options: [
        "Factor Analysis models separate diagonal noise variances for each sensor channel",
        "Factor Analysis ignores sample cross-covariances completely",
        "PPCA assumes zero mean while Factor Analysis centers the data",
        "Factor Analysis whitens the data before computing cluster responsibilities"
      ],
      correctIndex: 0,
      hint: "Compare $\\sigma^2 I$ against $\\Psi = \\operatorname{diag}(\\psi_1, \\dots, \\psi_D)$.",
      explanation: "PPCA forces equal noise variance across all coordinates, mistaking high channel noise for shared signal variance, whereas Factor Analysis absorbs per-channel noise in $\\Psi$."
    },
    {
      id: "q5",
      title: "FastICA Demixing Principle",
      question: "After ZCA whitening removes all pairwise correlations between mixed signals, how does FastICA identify the true unmixing rotation?",
      options: [
        "By choosing the eigenvector with the largest sample variance",
        "By minimizing the diagonal elements of the residual noise matrix",
        "By rotating the whitened signals to maximize non-Gaussianity such as excess kurtosis",
        "By running k-means clustering on the whitened coordinates"
      ],
      correctIndex: 2,
      hint: "Second-order covariance is invariant to rotation after whitening, so higher-order statistics are required.",
      explanation: "Because whitened variables already have identity covariance for any orthogonal rotation, FastICA maximizes non-Gaussianity (such as excess kurtosis $\\mathbb{E}[u^4] - 3$) to separate independent sources."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "EM as Coordinate Ascent on the ELBO",
      category: "theory",
      markdown: "Expectation-Maximization alternates setting $q(Z) = p(Z \\mid X, \\theta)$ with maximizing the complete-data expected log-likelihood over $\\theta$. When the exact posterior $p(Z \\mid X, \\theta)$ itself becomes intractable, restricting $q$ to a factorized family yields Mean-Field Variational Inference and Expectation Propagation in [Lab M.10](#lab=variational-inference-ep-sparse-gp).",
      formula: "\\mathcal{L}(q, \\theta) = \\mathbb{E}_{q}[\\ln p(X, Z \\mid \\theta)] - \\mathbb{E}_{q}[\\ln q(Z)]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-2",
      title: "PPCA, Factor Analysis, and Gaussian Conditioning",
      category: "theory",
      markdown: "Both PPCA ($\\Psi = \\sigma^2 I$) and Factor Analysis ($\\Psi = \\operatorname{diag}(\\psi_1, \\dots, \\psi_D)$) induce a structured marginal Gaussian $\\mathcal{N}(\\mu, W W^\\top + \\Psi)$ and closed-form latent posterior via the Gaussian conditioning identities studied in [Lab M.2](#lab=gaussian-precision-exponential-family). While PPCA scales with the data covariance eigenspectrum, Factor Analysis is scale-covariant to per-channel measurement units.",
      formula: "\\Sigma = W W^\\top + \\Psi, \\quad G = (I + W^\\top \\Psi^{-1} W)^{-1}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-3",
      title: "Independent Component Analysis and Cocktail-Party Demixing",
      category: "systems",
      markdown: "In blind source separation, sensors record linear mixtures $x = A s$ of independent non-Gaussian sources. Symmetric ZCA whitening transforms $x$ to unit covariance, leaving only an unknown orthogonal rotation matrix $R$. Maximizing fourth-order excess kurtosis $\\mathbb{E}[(w^\\top z)^4] - 3$ via fixed-point FastICA updates recovers the independent source axes up to sign and permutation.",
      formula: "w \\leftarrow \\mathbb{E}[z (w^\\top z)^3] - 3 w, \\quad w \\leftarrow w / \\|w\\|",
      citations: ["bishop2006prml"]
    }
  ],

  getHud(sim: LabM6Sim, params: LabParams): HudMetric[] {
    syncSimWithParams(sim, params);
    if (sim.view === "em") {
      const emRes = computeGmmEm({ steps: sim.emSteps, sep: sim.sep });
      const curLl = emRes.logLikelihoodHistory[emRes.logLikelihoodHistory.length - 1] ?? 0;
      return [
        { label: "EM Iter", value: `${sim.emSteps}`, tone: "blue" },
        { label: "Log-Lik", value: curLl.toFixed(1), tone: "purple" },
        { label: "Separation", value: sim.sep.toFixed(1), tone: "green" }
      ];
    }
    if (sim.view === "ppca") {
      const ppRes = computePpca({ noiseSigma2: sim.noiseSigma2 });
      return [
        { label: "Noise Var", value: sim.noiseSigma2.toFixed(2), tone: "orange" },
        { label: "Shrinkage", value: `${(ppRes.shrinkageFactor * 100).toFixed(0)}%`, tone: "purple" },
        { label: "Top Eigval", value: ppRes.eigenvalues[0].toFixed(2), tone: "blue" }
      ];
    }
    const faIca = computeFactorAnalysisAndIca({
      sensorNoiseY: sim.sensorNoiseY,
      icaAngleDeg: sim.icaAngleDeg,
      icaMixAngleDeg: sim.icaMixAngleDeg
    });
    return [
      { label: "PPCA Err", value: `${faIca.fa.ppcaAngleErrorDeg.toFixed(1)} deg`, tone: "orange" },
      { label: "FA Err", value: `${faIca.fa.faAngleErrorDeg.toFixed(1)} deg`, tone: "blue" },
      { label: "Kurtosis", value: faIca.ica.currentKurtosis.toFixed(2), tone: "green" },
      { label: "Demix Err", value: faIca.ica.demixError.toFixed(2), tone: "purple" }
    ];
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM6Sim>) {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });

    const titleLeft =
      sim.view === "em"
        ? "GMM EM Scatter & Clusters"
        : sim.view === "ppca"
        ? "PPCA Latent Projections"
        : "Factor Analysis vs. PPCA";
    const titleRight =
      sim.view === "em"
        ? "Monotone ELBO Ascent"
        : sim.view === "ppca"
        ? "Eigenvalues & Shrinkage Gauge"
        : "FastICA Cocktail-Party Demixing";

    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, titleLeft, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, titleRight, undefined, PALETTE.orange);

    const compactL = left.h < 135 || left.w < 260;
    const compactR = right.h < 135 || right.w < 260;

    if (sim.view === "em") {
      const emRes = computeGmmEm({ steps: sim.emSteps, sep: sim.sep });

      let minX = -3.4;
      let maxX = 3.4;
      let minY = -2.2;
      let maxY = 2.6;
      for (const pt of emRes.points) {
        minX = Math.min(minX, pt[0]);
        maxX = Math.max(maxX, pt[0]);
        minY = Math.min(minY, pt[1]);
        maxY = Math.max(maxY, pt[1]);
      }
      for (const ell of emRes.ellipses) {
        for (const pt of ell) {
          minX = Math.min(minX, pt[0]);
          maxX = Math.max(maxX, pt[0]);
          minY = Math.min(minY, pt[1]);
          maxY = Math.max(maxY, pt[1]);
        }
      }
      const padSpanX = Math.max(0.5, (maxX - minX) * 0.12);
      const padSpanY = Math.max(0.5, (maxY - minY) * 0.14);
      minX -= padSpanX;
      maxX += padSpanX;
      minY -= padSpanY;
      maxY += padSpanY;

      const topReserve = compactL ? 4 : 24;
      const botReserve = 28;
      const sidePad = compactL ? 10 : 18;
      const plotX = left.x + sidePad;
      const plotY = left.y + topReserve;
      const plotW = Math.max(40, left.w - sidePad * 2);
      const plotH = Math.max(32, left.h - topReserve - botReserve);

      const toPlot = (pt: [number, number]): [number, number] => [
        plotX + ((pt[0] - minX) / Math.max(1e-6, maxX - minX)) * plotW,
        plotY + plotH - ((pt[1] - minY) / Math.max(1e-6, maxY - minY)) * plotH
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let gx = Math.ceil(minX); gx <= Math.floor(maxX); gx += 1.5) {
        const [x0] = toPlot([gx, minY]);
        ctx.beginPath();
        ctx.moveTo(x0, plotY);
        ctx.lineTo(x0, plotY + plotH);
        ctx.stroke();
      }
      for (let gy = Math.ceil(minY); gy <= Math.floor(maxY); gy += 1) {
        const [, y0] = toPlot([minX, gy]);
        ctx.beginPath();
        ctx.moveTo(plotX, y0);
        ctx.lineTo(plotX + plotW, y0);
        ctx.stroke();
      }

      const compColors = [PALETTE.blue, PALETTE.green, PALETTE.amber];
      emRes.ellipses.forEach((ellipse, k) => {
        ctx.strokeStyle = compColors[k % compColors.length];
        ctx.lineWidth = 2;
        ctx.beginPath();
        ellipse.forEach((pt, i) => {
          const [cx, cy] = toPlot(pt);
          if (i === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        });
        ctx.closePath();
        ctx.stroke();
      });

      emRes.points.forEach((pt, n) => {
        const [cx, cy] = toPlot(pt);
        const r = emRes.responsibilities[n] || [1 / 3, 1 / 3, 1 / 3];
        const red = Math.round(r[0] * 42 + r[1] * 27 + r[2] * 237);
        const green = Math.round(r[0] * 120 + r[1] * 175 + r[2] * 161);
        const blue = Math.round(r[0] * 214 + r[1] * 122 + r[2] * 0);
        ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
        ctx.beginPath();
        ctx.arc(cx, cy, compactL ? 3.5 : 4.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      emRes.means.forEach((mean, k) => {
        const [mx, my] = toPlot(mean);
        ctx.strokeStyle = compColors[k % compColors.length];
        ctx.lineWidth = 2.5;
        const cr = compactL ? 5 : 7;
        ctx.beginPath();
        ctx.moveTo(mx - cr, my - cr);
        ctx.lineTo(mx + cr, my + cr);
        ctx.moveTo(mx - cr, my + cr);
        ctx.lineTo(mx + cr, my - cr);
        ctx.stroke();
      });
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      if (!compactL) {
        const llCur = emRes.logLikelihoodHistory[emRes.logLikelihoodHistory.length - 1] ?? 0;
        drawPillRow(
          ctx,
          [
            { text: `Steps: ${sim.emSteps}`, color: PALETTE.blue },
            { text: `LL: ${llCur.toFixed(1)}`, color: PALETTE.purple },
            { text: `Sep: ${sim.sep.toFixed(1)}`, color: PALETTE.green }
          ],
          left.x + 8,
          left.y + 2,
          Math.max(60, left.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const track = getPanelTrackGeometry(panels.left);
      drawSliderRail(ctx, track.x0, track.x1, track.y, sim.emSteps / 20, PALETTE.blue);

      // Right panel: Monotone ELBO Ascent with explicit axes, ticks, and dot markers
      const llHist = emRes.logLikelihoodHistory;
      const minRaw = Math.min(...llHist);
      const maxRaw = Math.max(...llHist);
      const spanLl = Math.max(8, (maxRaw - minRaw) * 1.25);
      const minLl = minRaw - spanLl * 0.12;
      const maxLl = minLl + spanLl;

      const rPadL = compactR ? 38 : 48;
      const rPadR = compactR ? 12 : 16;
      const rPadT = compactR ? 10 : 18;
      const rPadB = compactR ? 22 : 28;
      const rPlotX = right.x + rPadL;
      const rPlotY = right.y + rPadT;
      const rPlotW = Math.max(40, right.w - rPadL - rPadR);
      const rPlotH = Math.max(32, right.h - rPadT - rPadB);

      const xMaxAxis = Math.max(4, sim.emSteps);
      const toElboX = (step: number) => rPlotX + (step / xMaxAxis) * rPlotW;
      const toElboY = (ll: number) =>
        rPlotY + rPlotH - ((ll - minLl) / Math.max(1e-6, maxLl - minLl)) * rPlotH;

      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      const yTicks = compactR ? 3 : 4;
      ctx.font = compactR ? "9px ui-monospace, monospace" : "10px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i < yTicks; i++) {
        const frac = i / Math.max(1, yTicks - 1);
        const val = minLl + frac * (maxLl - minLl);
        const y = toElboY(val);
        ctx.beginPath();
        ctx.moveTo(rPlotX, y);
        ctx.lineTo(rPlotX + rPlotW, y);
        ctx.stroke();
        ctx.fillText(val.toFixed(0), rPlotX - 5, y);
      }

      const xTickStep = xMaxAxis <= 6 ? 1 : xMaxAxis <= 12 ? 2 : 5;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let s = 0; s <= xMaxAxis; s += xTickStep) {
        const x = toElboX(s);
        ctx.beginPath();
        ctx.moveTo(x, rPlotY);
        ctx.lineTo(x, rPlotY + rPlotH);
        ctx.stroke();
        ctx.fillText(`${s}`, x, rPlotY + rPlotH + 4);
      }

      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(rPlotX, rPlotY);
      ctx.lineTo(rPlotX, rPlotY + rPlotH);
      ctx.lineTo(rPlotX + rPlotW, rPlotY + rPlotH);
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      ctx.rect(rPlotX - 6, rPlotY - 6, rPlotW + 12, rPlotH + 12);
      ctx.clip();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      llHist.forEach((ll, s) => {
        const rx = toElboX(s);
        const ry = toElboY(ll);
        if (s === 0) ctx.moveTo(rx, ry);
        else ctx.lineTo(rx, ry);
      });
      ctx.stroke();

      llHist.forEach((ll, s) => {
        const rx = toElboX(s);
        const ry = toElboY(ll);
        const isLast = s === llHist.length - 1;
        ctx.fillStyle = isLast ? PALETTE.orange : PALETTE.blue;
        ctx.beginPath();
        ctx.arc(rx, ry, isLast ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      });
      ctx.restore();

      const lastLl = llHist[llHist.length - 1] ?? 0;
      const lastX = toElboX(llHist.length - 1);
      const lastY = toElboY(lastLl);
      if (!compactR) {
        drawPillLabel(ctx, `ELBO ${lastLl.toFixed(1)}`, lastX, lastY - 14, {
          color: PALETTE.orange,
          border: PALETTE.orange,
          bounds: { x: rPlotX, y: rPlotY, w: rPlotW, h: rPlotH }
        });
      }
      ctx.restore();
    } else if (sim.view === "ppca") {
      const ppRes = computePpca({ noiseSigma2: sim.noiseSigma2 });

      let minX = -2.5;
      let maxX = 2.5;
      let minY = -2.5;
      let maxY = 2.5;
      for (const pt of [...ppRes.points, ...ppRes.pcaRecon, ...ppRes.ppcaRecon]) {
        minX = Math.min(minX, pt[0]);
        maxX = Math.max(maxX, pt[0]);
        minY = Math.min(minY, pt[1]);
        maxY = Math.max(maxY, pt[1]);
      }
      const padSpanX = Math.max(0.6, (maxX - minX) * 0.14);
      const padSpanY = Math.max(0.6, (maxY - minY) * 0.16);
      minX -= padSpanX;
      maxX += padSpanX;
      minY -= padSpanY;
      maxY += padSpanY;

      const topReserve = compactL ? 4 : 24;
      const botReserve = 28;
      const sidePad = compactL ? 10 : 18;
      const plotX = left.x + sidePad;
      const plotY = left.y + topReserve;
      const plotW = Math.max(40, left.w - sidePad * 2);
      const plotH = Math.max(32, left.h - topReserve - botReserve);

      const toPlot = (pt: [number, number]): [number, number] => [
        plotX + ((pt[0] - minX) / Math.max(1e-6, maxX - minX)) * plotW,
        plotY + plotH - ((pt[1] - minY) / Math.max(1e-6, maxY - minY)) * plotH
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let gx = Math.ceil(minX); gx <= Math.floor(maxX); gx += 1.5) {
        const [x0] = toPlot([gx, minY]);
        ctx.beginPath();
        ctx.moveTo(x0, plotY);
        ctx.lineTo(x0, plotY + plotH);
        ctx.stroke();
      }
      for (let gy = Math.ceil(minY); gy <= Math.floor(maxY); gy += 1.5) {
        const [, y0] = toPlot([minX, gy]);
        ctx.beginPath();
        ctx.moveTo(plotX, y0);
        ctx.lineTo(plotX + plotW, y0);
        ctx.stroke();
      }

      // Draw principal subspace line through sample mean
      const dir = ppRes.principalDir;
      const span = Math.max(maxX - minX, maxY - minY);
      const [lx0, ly0] = toPlot([ppRes.mean[0] - dir[0] * span, ppRes.mean[1] - dir[1] * span]);
      const [lx1, ly1] = toPlot([ppRes.mean[0] + dir[0] * span, ppRes.mean[1] + dir[1] * span]);
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(lx0, ly0);
      ctx.lineTo(lx1, ly1);
      ctx.stroke();
      ctx.setLineDash([]);

      // Orthogonal PCA projection lines
      ppRes.points.forEach((pt, i) => {
        const [px, py] = toPlot(pt);
        const [rx, ry] = toPlot(ppRes.pcaRecon[i]);
        ctx.strokeStyle = PALETTE.mute;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(rx, ry);
        ctx.stroke();
      });

      // PPCA shrunk reconstructions
      ppRes.ppcaRecon.forEach((pt) => {
        const [cx, cy] = toPlot(pt);
        ctx.fillStyle = PALETTE.purple;
        ctx.beginPath();
        ctx.arc(cx, cy, compactL ? 3.2 : 4, 0, 2 * Math.PI);
        ctx.fill();
      });

      // Observed points
      ppRes.points.forEach((pt) => {
        const [cx, cy] = toPlot(pt);
        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(cx, cy, compactL ? 3.5 : 4.2, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      });

      // Mean crosshair
      const [mx, my] = toPlot(ppRes.mean);
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(mx - 6, my);
      ctx.lineTo(mx + 6, my);
      ctx.moveTo(mx, my - 6);
      ctx.lineTo(mx, my + 6);
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      if (!compactL) {
        drawPillRow(
          ctx,
          [
            { text: "Obs", color: PALETTE.blue },
            { text: "PPCA Shrunk", color: PALETTE.purple },
            { text: `Shrink: ${(ppRes.shrinkageFactor * 100).toFixed(0)}%`, color: PALETTE.orange }
          ],
          left.x + 8,
          left.y + 2,
          Math.max(60, left.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const track = getPanelTrackGeometry(panels.left);
      drawSliderRail(
        ctx,
        track.x0,
        track.x1,
        track.y,
        (sim.noiseSigma2 - 0.05) / 2.45,
        PALETTE.orange
      );

      // Right panel: Eigenvalues & Shrinkage Gauge (responsive layout)
      ctx.save();
      const maxVal = Math.max(2.6, ppRes.eigenvalues[0], sim.noiseSigma2);
      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const barItems = [
        { label: `Eig 1: ${ppRes.eigenvalues[0].toFixed(2)}`, val: ppRes.eigenvalues[0] / maxVal, color: PALETTE.blue },
        { label: `Eig 2: ${ppRes.eigenvalues[1].toFixed(2)}`, val: ppRes.eigenvalues[1] / maxVal, color: PALETTE.slate },
        { label: `Noise: ${sim.noiseSigma2.toFixed(2)}`, val: sim.noiseSigma2 / maxVal, color: PALETTE.orange },
        { label: `Shrink: ${(ppRes.shrinkageFactor * 100).toFixed(1)}%`, val: ppRes.shrinkageFactor, color: PALETTE.purple }
      ];
      const rowStep = clamp((right.h - 12) / barItems.length, 22, 46);
      const barH = compactR ? 8 : 12;
      ctx.font = compactR ? "600 9.5px Inter, sans-serif" : "600 11px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";

      barItems.forEach((item, idx) => {
        const labelY = right.y + 16 + idx * rowStep;
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(item.label, rx, labelY);
        const by = labelY + 3;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, by, rw, barH);
        ctx.fillStyle = item.color;
        ctx.fillRect(rx, by, Math.max(3, clamp(item.val, 0, 1) * rw), barH);
      });
      ctx.restore();
    } else {
      // View: "fa_ica" -> Left: Factor Analysis vs PPCA, Right: FastICA Demixing
      const faIca = computeFactorAnalysisAndIca({
        sensorNoiseY: sim.sensorNoiseY,
        icaAngleDeg: sim.icaAngleDeg,
        icaMixAngleDeg: sim.icaMixAngleDeg
      });

      // Left Panel: Factor Analysis vs PPCA
      let minX = -3.0;
      let maxX = 3.0;
      let minY = -3.0;
      let maxY = 3.0;
      for (const pt of faIca.fa.points) {
        minX = Math.min(minX, pt[0]);
        maxX = Math.max(maxX, pt[0]);
        minY = Math.min(minY, pt[1]);
        maxY = Math.max(maxY, pt[1]);
      }
      const padSpanX = Math.max(0.5, (maxX - minX) * 0.12);
      const padSpanY = Math.max(0.5, (maxY - minY) * 0.12);
      minX -= padSpanX;
      maxX += padSpanX;
      minY -= padSpanY;
      maxY += padSpanY;

      const topReserveL = compactL ? 4 : 24;
      const botReserveL = 28;
      const sidePadL = compactL ? 10 : 16;
      const plotX = left.x + sidePadL;
      const plotY = left.y + topReserveL;
      const plotW = Math.max(40, left.w - sidePadL * 2);
      const plotH = Math.max(32, left.h - topReserveL - botReserveL);

      const toFaPlot = (pt: [number, number]): [number, number] => [
        plotX + ((pt[0] - minX) / Math.max(1e-6, maxX - minX)) * plotW,
        plotY + plotH - ((pt[1] - minY) / Math.max(1e-6, maxY - minY)) * plotH
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const [ax0, ay0] = toFaPlot([0, minY]);
      const [ax1, ay1] = toFaPlot([0, maxY]);
      const [bx0, by0] = toFaPlot([minX, 0]);
      const [bx1, by1] = toFaPlot([maxX, 0]);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ax0, ay0);
      ctx.lineTo(ax1, ay1);
      ctx.moveTo(bx0, by0);
      ctx.lineTo(bx1, by1);
      ctx.stroke();

      for (const pt of faIca.fa.points) {
        const [px, py] = toFaPlot(pt);
        ctx.fillStyle = "rgba(71, 85, 105, 0.42)";
        ctx.beginPath();
        ctx.arc(px, py, compactL ? 2.5 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      }

      const drawAxisRay = (dir: [number, number], color: string, lw: number, dashed: boolean) => {
        const norm = Math.max(1e-6, Math.hypot(dir[0], dir[1]));
        const u: [number, number] = [dir[0] / norm, dir[1] / norm];
        const rayLen = 2.7;
        const [p0x, p0y] = toFaPlot([
          faIca.fa.mean[0] - u[0] * rayLen,
          faIca.fa.mean[1] - u[1] * rayLen
        ]);
        const [p1x, p1y] = toFaPlot([
          faIca.fa.mean[0] + u[0] * rayLen,
          faIca.fa.mean[1] + u[1] * rayLen
        ]);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(p0x, p0y);
        ctx.lineTo(p1x, p1y);
        ctx.stroke();
        ctx.restore();
      };

      drawAxisRay(faIca.fa.trueLoading, PALETTE.green, 2.2, true);
      drawAxisRay(faIca.fa.ppcaDir, PALETTE.orange, 2.6, false);
      drawAxisRay(faIca.fa.faDir, PALETTE.blue, 2.8, false);
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      if (!compactL) {
        drawPillRow(
          ctx,
          [
            { text: "True 45 deg", color: PALETTE.green },
            { text: `PPCA Err: ${faIca.fa.ppcaAngleErrorDeg.toFixed(1)} deg`, color: PALETTE.orange },
            { text: `FA Err: ${faIca.fa.faAngleErrorDeg.toFixed(1)} deg`, color: PALETTE.blue }
          ],
          left.x + 8,
          left.y + 2,
          Math.max(60, left.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const trackFa = getPanelTrackGeometry(panels.left);
      drawSliderRail(
        ctx,
        trackFa.x0,
        trackFa.x1,
        trackFa.y,
        (sim.sensorNoiseY - 0.15) / 1.85,
        PALETTE.orange
      );

      // Right Panel: FastICA Cocktail-Party Demixing
      const topReserveR = compactR ? 4 : 24;
      const botReserveR = 28;
      const sidePadR = compactR ? 10 : 16;
      const rPlotX = right.x + sidePadR;
      const rPlotY = right.y + topReserveR;
      const rPlotW = Math.max(40, right.w - sidePadR * 2);
      const rPlotH = Math.max(32, right.h - topReserveR - botReserveR);

      const icaRange = 3.2;
      const toIcaPlot = (pt: [number, number]): [number, number] => [
        rPlotX + ((pt[0] + icaRange) / (2 * icaRange)) * rPlotW,
        rPlotY + rPlotH - ((pt[1] + icaRange) / (2 * icaRange)) * rPlotH
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(rPlotX, rPlotY, rPlotW, rPlotH);
      ctx.clip();

      const [cx0, cy0] = toIcaPlot([0, -icaRange]);
      const [cx1, cy1] = toIcaPlot([0, icaRange]);
      const [dx0, dy0] = toIcaPlot([-icaRange, 0]);
      const [dx1, dy1] = toIcaPlot([icaRange, 0]);
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx0, cy0);
      ctx.lineTo(cx1, cy1);
      ctx.moveTo(dx0, dy0);
      ctx.lineTo(dx1, dy1);
      ctx.stroke();
      ctx.setLineDash([]);

      const aligned = Math.abs(faIca.ica.currentKurtosis - faIca.ica.optimalKurtosis) <= 0.2;
      ctx.fillStyle = aligned ? "rgba(27, 175, 122, 0.58)" : "rgba(98, 80, 214, 0.52)";
      for (const pt of faIca.ica.unmixed) {
        const [ux, uy] = toIcaPlot(pt);
        ctx.beginPath();
        ctx.arc(ux, uy, compactR ? 2.2 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rPlotX, rPlotY, rPlotW, rPlotH);

      if (!compactR) {
        drawPillRow(
          ctx,
          [
            { text: `Kurt: ${faIca.ica.currentKurtosis.toFixed(2)}`, color: aligned ? PALETTE.green : PALETTE.purple },
            { text: `Opt: ${faIca.ica.icaOptimalAngleDeg.toFixed(0)} deg`, color: PALETTE.ink },
            { text: `Err: ${faIca.ica.demixError.toFixed(2)}`, color: PALETTE.blue }
          ],
          right.x + 8,
          right.y + 2,
          Math.max(60, right.w - 16),
          { align: "left", rowH: 18 }
        );
      }

      const trackIca = getPanelTrackGeometry(panels.right);
      drawSliderRail(
        ctx,
        trackIca.x0,
        trackIca.x1,
        trackIca.y,
        sim.icaAngleDeg / 90,
        PALETTE.purple
      );
    }

    const handles = labM6EmVariationalPpca.getHandles
      ? labM6EmVariationalPpca.getHandles(safe, state)
      : [];
    for (const h of handles) {
      const boundBox = h.id === "m6-ica-angle" ? right : left;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id || isHandleFocused(state, h.id),
        active: state.activeHandle === h.id,
        accent: h.id === "m6-ica-angle" ? PALETTE.purple : PALETTE.blue,
        bounds: boundBox
      });
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM6Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const leftTrack = getPanelTrackGeometry(panels.left);
    const rightTrack = getPanelTrackGeometry(panels.right);

    if (sim.view === "em") {
      const t = sim.emSteps / 20;
      return [
        {
          id: "m6-em-steps",
          x: leftTrack.x0 + clamp(t, 0, 1) * leftTrack.span,
          y: leftTrack.y,
          radius: 10,
          label: "Steps"
        }
      ];
    }
    if (sim.view === "ppca") {
      const t = (sim.noiseSigma2 - 0.05) / 2.45;
      return [
        {
          id: "m6-ppca-noise",
          x: leftTrack.x0 + clamp(t, 0, 1) * leftTrack.span,
          y: leftTrack.y,
          radius: 10,
          label: "Noise Var"
        }
      ];
    }
    const tFa = (sim.sensorNoiseY - 0.15) / 1.85;
    const tIca = sim.icaAngleDeg / 90;
    return [
      {
        id: "m6-fa-noise",
        x: leftTrack.x0 + clamp(tFa, 0, 1) * leftTrack.span,
        y: leftTrack.y,
        radius: 10,
        label: "Noise Y"
      },
      {
        id: "m6-ica-angle",
        x: rightTrack.x0 + clamp(tIca, 0, 1) * rightTrack.span,
        y: rightTrack.y,
        radius: 10,
        label: "Unmix Deg"
      }
    ];
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM6Sim) {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const leftTrack = getPanelTrackGeometry(panels.left);
    const rightTrack = getPanelTrackGeometry(panels.right);

    if (handleId === "m6-em-steps") {
      const relX = clamp((ctx.x - leftTrack.x0) / leftTrack.span, 0, 1);
      const val = Math.round(relX * 20);
      sim.emSteps = val;
      ctx.setParam?.("emSteps", val);
    } else if (handleId === "m6-ppca-noise") {
      const relX = clamp((ctx.x - leftTrack.x0) / leftTrack.span, 0, 1);
      const val = Number((0.05 + relX * 2.45).toFixed(2));
      sim.noiseSigma2 = val;
      ctx.setParam?.("noiseSigma2", val);
    } else if (handleId === "m6-fa-noise") {
      const relX = clamp((ctx.x - leftTrack.x0) / leftTrack.span, 0, 1);
      const val = Number((0.15 + relX * 1.85).toFixed(2));
      sim.sensorNoiseY = val;
      ctx.setParam?.("sensorNoiseY", val);
    } else if (handleId === "m6-ica-angle") {
      const relX = clamp((ctx.x - rightTrack.x0) / rightTrack.span, 0, 1);
      const val = Math.round(relX * 90);
      sim.icaAngleDeg = val;
      ctx.setParam?.("icaAngleDeg", val);
    }
  },

  Inspector: LabM6Inspector
};
