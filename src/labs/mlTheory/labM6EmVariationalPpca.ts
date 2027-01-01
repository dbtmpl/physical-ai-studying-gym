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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: EM, PPCA, FA & ICA",
      body: "Real robots stream raw sensor logs all day with zero human labels telling them what mode they are in or what hidden forces are acting on them. In this lab, you will discover how unsupervised learning uncovers those hidden causes: clustering unlabeled clouds with Expectation-Maximization, tracking continuous signals under sensor noise with Probabilistic PCA and Factor Analysis, and unmixing overlapping sources with Independent Component Analysis.",
      callout: "Expectation-Maximization for Gaussian mixtures, isotropic PPCA shrinkage, heteroscedastic Factor Analysis, and FastICA source demixing.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Unsupervised Telemetry",
      title: "1. Discovering Hidden Regimes Without Labels",
      body: "Start with an autonomous robot logging two-channel telemetry while idling, cruising, or climbing a ramp. Those missing regime tags are **latent variables**, hidden causes shaping the readings we observe. On the left, 36 telemetry dots form three clouds beside three unaligned colored ellipses at iteration `0`. On the right, the **Evidence Lower Bound (ELBO)** tracks how well our model explains all 36 readings.\n\nWhy can we not fit a **Gaussian Mixture Model (GMM)** in one shot like least squares? Because cluster labels are missing, the log-likelihood $\\ln p(X \\mid \\theta) = \\sum_{n=1}^N \\ln \\sum_{k=1}^K \\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k)$ traps a sum over $K$ Gaussians (weights $\\pi_k$, centers $\\mu_k$, covariances $\\Sigma_k$) inside every logarithm. That locks all parameters together. **Expectation-Maximization (EM)** breaks the deadlock via $\\ln p(X \\mid \\theta) = \\mathcal{L}(q, \\theta) + D_{\\mathrm{KL}}(q \\parallel p)$, climbing the smooth floor $\\mathcal{L}(q, \\theta)$ without step-size tuning. Next, we watch one EM cycle turn that floor into soft assignments.",
      callout: "Expectation-Maximization discovers hidden operating regimes from unlabeled telemetry by climbing a guaranteed lower bound.",
      presetPatch: { view: "em", emSteps: 0, sep: 2.4 }
    },
    {
      id: "intro-2",
      kicker: "Expectation-Maximization",
      title: "2. Soft Responsibilities and Monotone Ascent",
      body: "Slide 1 showed why unknown cluster labels trap all GMM parameters inside a logarithm. EM unlocks that puzzle by repeating two simple, closed-form steps. First, in the **E-step** (Expectation), we freeze the three ellipses and compute how much credit cluster $k$ claims for point $n$. That fraction, $\\gamma_{nk} = p(z_n = k \\mid x_n, \\theta) \\in [0, 1]$, is called a **soft responsibility**. On the left plot, points between clouds blend blue, green, and amber because their credit is split.\n\nSetting our auxiliary guess $q(Z)$ equal to these exact posteriors zeroes the KL gap from [Lab M.1](#lab=bayes-decision-kl-divergence). Let's gut-check what that does: when $D_{\\mathrm{KL}}(q \\parallel p) = 0$, the ELBO floor kisses the true log-likelihood curve right at our current parameters.\n\nSecond, in the **M-step** (Maximization), we freeze those soft responsibilities and update each cluster's weight $\\pi_k$, center $\\mu_k$, and ellipse $\\Sigma_k$ using ordinary weighted averages. Every complete E-M cycle is guaranteed never to lower the data likelihood. Next, we move from discrete regime buckets to a smooth continuous hidden dial.",
      callout: "Soft responsibilities decouple the mixture likelihood into closed-form weighted averages that climb monotonically.",
      presetPatch: { view: "em", emSteps: 6, sep: 2.4 }
    },
    {
      id: "intro-3",
      kicker: "Probabilistic PCA",
      title: "3. Continuous Latents Under Isotropic Noise",
      body: "Slides 1 and 2 grouped telemetry into discrete hidden buckets, yet many physical causes vary smoothly like a dimmer knob rather than a light switch. Picture a motor's continuous torque load $z \\sim \\mathcal{N}(0, 1)$ driving two correlated sensor channels along a line. Plain Principal Component Analysis (PCA) projects each blue dot straight onto the dashed line along thin gray segments, treating every bit of scatter along that axis as pure signal.\n\nWhy does that naive projection fail when sensors are noisy? Raw jitter should not be mistaken for real load changes. **Probabilistic PCA (PPCA)** writes an explicit noise-aware model: $x = W z + \\mu + \\epsilon$. Here $W$ is the loading direction, $\\mu$ is the orange mean crosshair, and $\\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I)$ is **isotropic noise** with equal variance $\\sigma^2$ along every axis ($I$ is the identity matrix).\n\nApplying Bayes' rule yields the posterior mean $\\mathbb{E}[z \\mid x] = (W^\\top W + \\sigma^2 I)^{-1} W^\\top (x - \\mu)$. Gut-check both limits: at $\\sigma^2 = 0$, this matches orthogonal PCA; as noise $\\sigma^2$ grows, it pulls each purple reconstruction $W \\mathbb{E}[z \\mid x]$ inward toward the orange mean via **Bayesian shrinkage**, tracked on the right gauges. Next, we see how PPCA breaks when one sensor vibrates far more than the other.",
      callout: "Probabilistic PCA shrinks reconstructions inward toward the sample mean as isotropic sensor noise grows.",
      presetPatch: { view: "ppca", noiseSigma2: 0.4 }
    },
    {
      id: "intro-4",
      kicker: "Factor Analysis",
      title: "4. Diagonal Noise Defeats Anisotropic Skew",
      body: "Slide 3 assumed every sensor channel shares the exact same noise level $\\sigma^2$. Real hardware rarely cooperates: a crisp optical encoder on channel X often sits beside a vibrating accelerometer on channel Y. We call unequal channel noise **anisotropic** noise. Look at the left panel right now, where heavy vertical jitter shakes channel Y while the true shared signal lies along the dashed green 45-degree line.\n\nBecause PPCA must explain both axes with one shared number $\\sigma^2$, it cannot blame the extra vertical spread on sensor Y alone. Instead, it mistakes that rattle for shared signal and tilts its solid orange axis steeply upward, a pure estimator artifact rather than real physics.\n\nWe fix that skew by giving each sensor its own private noise variance inside a **diagonal noise matrix** $\\Psi = \\operatorname{diag}(\\psi_x, \\psi_y)$, yielding marginal covariance $C = W W^\\top + \\Psi$. This model is called **Factor Analysis (FA)**. Absorbing channel Y's vibration into $\\psi_y$ lets the solid blue FA axis stay locked onto the true 45-degree signal. Next, we uncover a hidden rotational tie that even Factor Analysis cannot break.",
      callout: "Factor Analysis assigns each sensor its own noise variance so one vibrating channel cannot tilt the shared factor.",
      presetPatch: { view: "fa_ica", sensorNoiseY: 1.6, icaAngleDeg: 0, icaMixAngleDeg: 35 }
    },
    {
      id: "intro-5",
      kicker: "Independent Components",
      title: "5. Beyond Covariance via Non-Gaussianity",
      body: "Picture two microphones recording two people speaking at once in a room, mixing two independent sources linearly. Can PCA or Factor Analysis separate the voices? First, we apply symmetric **ZCA whitening** (rescaling and decorrelating by $\\Sigma^{-1/2}$) so the mixed cloud has identity covariance $I$, meaning variance `1` in every direction. Once a cloud is circular in variance, rotating it by any angle keeps covariance equal to $I$, leaving variance-only methods completely blind to the true mixing angle.\n\nHow do we break that rotational tie? Real physical signals like speech and impacts are rarely Gaussian bells; they are **super-Gaussian**, sharply peaked near zero with heavy tails. On the right panel, 300 whitened samples from two mixed Laplace sources form a tilted four-armed star.\n\nTo spot non-Gaussianity, we measure **excess kurtosis** $\\kappa(u) = \\mathbb{E}[u^4] - 3$, subtracting a Gaussian's baseline value of `3` from the fourth moment (gut-check: any standard Gaussian scores `0`). Rotating until excess kurtosis peaks snaps the four star arms onto the axes and unmixes the sources, a method called **Independent Component Analysis (ICA)** (**FastICA**). Next, take the controls yourself.",
      callout: "Non-Gaussian star geometry lets FastICA recover the true source rotation that whitening and PCA cannot see.",
      presetPatch: { view: "fa_ica", sensorNoiseY: 1.4, icaAngleDeg: 35, icaMixAngleDeg: 35 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "GMM Expectation-Maximization",
      body: "Put the two-step EM loop from Slide 2 to the test on the live 36-point telemetry scatter. At iteration `1`, the three colored ellipses (blue, green, and amber) still sit off-center from the clouds. Many dots wear blended hues because their **soft responsibilities** $\\gamma_{nk}$ stay split across clusters while the right-hand **ELBO** sits near its starting floor.\n\nA classmate sees the ellipses jump on iteration `1` and claims that one E-M cycle already finishes the mixture fit, arguing that extra cycles only shuffle points slightly or even lower the ELBO. Test that conjecture by exploring multi-cycle convergence until all three ellipses settle cleanly around the three clouds and the ELBO trace begins to flatten.",
      tryPrompt: "Test the one-iteration conjecture by driving the GMM into a converged multi-cycle regime where all three ellipses align with the clouds and the ELBO begins to level off.",
      visibleControls: ["view", "emSteps", "sep"],
      visibleLayers: ["points", "ellipses", "means"],
      focusHandles: ["m6-em-steps"],
      presetPatch: { view: "em", emSteps: 1, sep: 2.4 },
      whyExplanation: "You just refuted the one-iteration claim via alternating coordinate ascent. Because the first M-step moves the means and covariances, the old responsibilities $\\gamma_{nk}$ immediately go stale.\n\nRepeating E-steps and M-steps continually tightens the lower bound and refines the weighted Gaussian averages until the ELBO reaches a flat plateau. Keep in mind the honest tradeoff: EM guarantees monotone ascent, yet initialization still matters because it converges to a local optimum rather than a guaranteed global peak.",
      takeaway: "EM alternates soft posterior assignments with closed-form weighted Gaussian updates across multiple cycles to reach a stationary ELBO plateau.",
      goal: {
        prompt: "Converge the three GMM ellipses onto the telemetry clouds until the steep early ELBO climb begins to level off.",
        hint: "After iteration `1` shifts the cluster ellipses, are the old soft responsibilities $\\gamma_{nk}$ still exact for the updated ellipses, or what happens as additional E-M cycles run?",
        check: (sim: LabM6Sim) => sim.view === "em" && sim.emSteps >= 5
      },
      formalization: {
        label: "EM Lower Bound Identity",
        formula: "\\ln p(X \\mid \\theta) = \\mathcal{L}(q, \\theta) + D_{\\text{KL}}(q \\parallel p)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "After running one E-step on unlabeled telemetry, an engineer proposes freezing those responsibilities $\\gamma_{nk}$ and running `10` M-steps in a row to converge faster without paying for extra E-steps. What is the flaw in their proposal?",
        options: [
          "With $\\gamma_{nk}$ frozen, the closed-form M-step reaches its exact unique optimum on the very first M-step, so steps `2` through `10` change nothing until a fresh E-step updates responsibilities",
          "Freezing $\\gamma_{nk}$ forces every covariance matrix to become singular on the second M-step",
          "Repeating M-steps without an E-step causes the ELBO to oscillate downward below the iteration `0` floor",
          "Each repeated M-step automatically recalculates $\\gamma_{nk}$ via k-means nearest neighbors"
        ],
        correctIndex: 0,
        hint: "When responsibilities $\\gamma_{nk}$ are held constant, how many times can the weighted averages $\\pi_k, \\mu_k, \\Sigma_k$ change?",
        explanation: "For fixed responsibilities $\\gamma_{nk}$, the M-step equations are closed-form weighted averages that already achieve the exact global maximum of $\\mathcal{L}(q, \\theta)$ over $\\theta$. Repeating the M-step produces identical parameters until a fresh E-step recomputes $\\gamma_{nk}$ under the moved ellipses."
      }
    },
    {
      id: "step-2",
      title: "Monotone ELBO Ascent and Cluster Separation",
      body: "In Step 1, the three telemetry clouds were already fairly distinct. Here we start at iteration `2` with the clouds pushed closer together so their edges overlap. Dots in the overlap keep muddy blended hues because their soft responsibilities $\\gamma_{nk}$ remain split between Gaussians, pulling the ELBO curve lower.\n\nAn engineer inspects this baseline and claims that EM's convergence speed and final ELBO ceiling depend only on sample size (`N = 36`), not on how strongly neighboring clusters overlap. Test that claim by exploring cluster geometry alongside late-iteration convergence until you achieve cleanly separated, single-color clusters settled deep on the flat ELBO plateau.",
      tryPrompt: "Test the overlap-independence claim by reaching a cleanly separated, single-color clustering regime settled deep on the converged ELBO plateau.",
      visibleControls: ["view", "emSteps", "sep"],
      visibleLayers: ["elboCurve"],
      focusHandles: ["m6-em-steps"],
      presetPatch: { view: "em", emSteps: 2, sep: 1.6 },
      bridgePages: [
        {
          id: "bridge-em-elbo",
          kicker: "Bridge: Convergence Geometry",
          title: "Why ELBO Never Steps Downward",
          body: "In Step 1, the orange marker climbed smoothly along the blue ELBO curve without ever stepping backward. Why is monotone ascent guaranteed with no learning-rate tuning? In the E-step, setting $q(Z)$ equal to the exact posterior $p(Z \\mid X, \\theta^{(t)})$ zeroes the KL gap $D_{\\mathrm{KL}}(q \\parallel p)$, making the lower bound kiss the true log-likelihood tangentially at our current parameters.\n\nIn the M-step, we hold $q(Z)$ fixed and maximize that touching lower bound over $\\theta$. Because the true log-likelihood always sits on or above the ELBO, raising the floor pushes the true log-likelihood upward by at least as much. When real models become too complex for an exact E-step, [Lab M.10](#lab=variational-inference-ep-sparse-gp) restricts $q(Z)$ to a simpler family and uses this same ELBO machinery. Next, see how cluster overlap slows convergence.",
          callout: "Every E-step touches the true likelihood tangentially, so maximizing the bound in the M-step can never decrease likelihood.",
          presetPatch: { view: "em", emSteps: 8, sep: 1.5 }
        }
      ],
      whyExplanation: "You just disproved overlap independence. Heavy cluster overlap keeps soft responsibilities $\\gamma_{nk}$ ambiguous near `0.5`, raising the fraction of missing information $I_{\\mathrm{complete}}^{-1} I_{\\mathrm{missing}}$ and slowing EM's linear convergence rate.\n\nSeparating the clouds sharpens responsibilities toward `{0, 1}`, yielding cleaner covariance estimates and faster ascent to a higher plateau while monotone ELBO ascent holds in every regime.",
      takeaway: "Well-separated regimes sharpen responsibilities and speed up EM convergence, while tight E-steps guarantee non-decreasing ELBO at every cycle.",
      goal: {
        prompt: "Establish cleanly separated, single-color clusters settled deep on the flat converged ELBO plateau.",
        hint: "When neighboring clouds overlap heavily, why do responsibilities $\\gamma_{nk}$ stay ambiguous, and what combination of cloud spacing and late-cycle progress resolves that ambiguity?",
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
      body: "Having explored discrete mixtures in Steps 1 and 2, examine the `PPCA` view where one continuous latent factor explains 28 blue sensor readings along the dashed principal axis through the orange mean crosshair. At this low-noise baseline ($\\sigma^2 = 0.40$), purple PPCA reconstructions $W \\mathbb{E}[z \\mid x]$ sit very close to thin gray orthogonal PCA projections, and the right-hand shrinkage gauge stays small.\n\nA colleague sees those nearly matching dots and argues that isotropic observation noise $\\sigma^2$ only widens posterior error bars without ever pulling optimal point reconstructions away from orthogonal PCA. Falsify their claim by probing a high-noise regime where sensor jitter rivals the dominant sample eigenvalue.",
      tryPrompt: "Falsify the zero-shift claim by probing a high-noise PPCA regime where isotropic sensor jitter rivals the leading eigenvalue.",
      visibleControls: ["view", "noiseSigma2"],
      visibleLayers: ["ppcaRecon", "pcaRecon", "points"],
      focusHandles: ["m6-ppca-noise"],
      presetPatch: { view: "ppca", noiseSigma2: 0.4 },
      bridgePages: [
        {
          id: "bridge-ppca",
          kicker: "Bridge: Discrete to Continuous Latents",
          title: "From Mixture Indices to Gaussian Subspaces",
          body: "In Steps 1 and 2, the hidden variable was a discrete cluster index picking one of three ellipses. Many physical states, like joint load or wind speed, vary continuously instead of jumping between buckets. **Probabilistic PCA** replaces the discrete label with a continuous Gaussian dial $z \\sim \\mathcal{N}(0, 1)$ that generates 2D readings via $x = W z + \\mu + \\epsilon$ with isotropic noise $\\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I)$.\n\nWhy is this probabilistic view better than plain geometric PCA? Using the Gaussian conditioning rules from [Lab M.2](#lab=gaussian-precision-exponential-family), PPCA yields an exact posterior mean $\\mathbb{E}[z \\mid x]$ that automatically discounts noisy readings. When $\\sigma^2$ is tiny, PPCA matches orthogonal PCA; when noise grows, PPCA refuses to overfit jitter and shrinks estimates toward the mean. Next, test this shrinkage live.",
          callout: "Replacing discrete cluster indices with a Gaussian latent dial turns PCA into a noise-aware Bayesian filter.",
          presetPatch: { view: "ppca", noiseSigma2: 0.2 }
        }
      ],
      whyExplanation: "You just falsified the zero-shift claim and observed Bayes-optimal linear shrinkage. Raising isotropic noise $\\sigma^2$ shrinks the maximum-likelihood signal loading norm $\\|w_{\\mathrm{ML}}\\|^2 = \\max(0, \\lambda_1 - \\sigma^2)$ and cuts the posterior attenuation factor $\\|w\\|^2 / (\\|w\\|^2 + \\sigma^2) = \\max(0, 1 - \\sigma^2 / \\lambda_1)$.\n\nThat pulls purple reconstructions steadily toward the sample mean $\\mu$ to suppress sensor jitter, at the honest tradeoff of biasing true extreme excursions inward.",
      takeaway: "PPCA attenuates latent reconstructions toward the sample mean by the signal-to-total variance ratio rather than copying orthogonal PCA.",
      goal: {
        prompt: "Reach a high-noise PPCA regime where isotropic sensor noise rivals the dominant eigenvalue and produces strong Bayesian shrinkage.",
        hint: "In $\\mathbb{E}[z \\mid x] = (W^\\top W + \\sigma^2 I)^{-1} W^\\top (x - \\mu)$, how does the shrinkage ratio $1 - \\sigma^2 / \\lambda_1$ behave when isotropic noise $\\sigma^2$ approaches the top eigenvalue $\\lambda_1$?",
        check: (sim: LabM6Sim) => sim.view === "ppca" && sim.noiseSigma2 >= 1.5
      },
      formalization: {
        label: "PPCA Generative Model & Shrinkage",
        formula: "x = W z + \\mu + \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I), \\quad \\mathbb{E}[z \\mid x] = (W^\\top W + \\sigma^2 I)^{-1} W^\\top (x - \\mu)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "A 1D PPCA encoder tracks a robotic joint whose leading sample eigenvalue is $\\lambda_1 = 2.0$. If isotropic sensor noise variance $\\sigma^2$ triples from `0.5` to `1.5`, how does the PPCA reconstruction amplitude ratio $\\max(0, 1 - \\sigma^2 / \\lambda_1)$ change?",
        options: [
          "It stays fixed at `1.0`, because orthogonal projection depends only on the direction of the top eigenvector",
          "It drops by a factor of three, from `0.75` down to `0.25`, pulling every reconstruction sharply toward the sample mean",
          "It drops linearly by `0.50` only for points lying outside two standard deviations",
          "It switches from the leading eigenvector to the second eigenvector once $\\sigma^2 > 1.0$"
        ],
        correctIndex: 1,
        hint: "What values do you get for $1 - \\sigma^2 / \\lambda_1$ at $\\sigma^2 = 0.5$ versus $\\sigma^2 = 1.5$ when $\\lambda_1 = 2.0$?",
        explanation: "Plugging $\\lambda_1 = 2.0$ into $1 - \\sigma^2 / \\lambda_1$ gives `1 - 0.5/2.0 = 0.75` at low noise and `1 - 1.5/2.0 = 0.25` at high noise, cutting reconstruction distance from the mean by `3x` to suppress sensor jitter."
      }
    },
    {
      id: "step-4",
      title: "Factor Analysis vs. PPCA and FastICA Demixing",
      body: "Now examine both extensions from Slides 4 and 5 side by side in the `FA & ICA` view. On the left, heavy vertical jitter on channel Y tilts isotropic orange PPCA away from the dashed green 45-degree true signal, while solid blue **Factor Analysis** absorbs channel Y's private noise inside diagonal $\\Psi$ and stays aligned. On the right, 300 **ZCA-whitened** samples from two mixed super-Gaussian Laplace sources form a tilted four-armed star with identity covariance $I$.\n\nA teammate inspects that whitened cloud and argues that because every orthogonal rotation keeps its covariance equal to $I$, no statistical criterion can identify the true unmixed source axes from the starting $0^\\circ$ frame. Refute their claim by finding the orientation that maximizes fourth-order non-Gaussianity and snaps the independent sources cleanly onto the horizontal and vertical axes.",
      tryPrompt: "Refute the rotational-blindness claim by finding the unmixing frame that aligns the four star arms with the axes and peaks excess kurtosis.",
      visibleControls: ["view", "sensorNoiseY", "icaAngleDeg", "icaMixAngleDeg"],
      visibleLayers: ["fa", "ica"],
      focusHandles: ["m6-fa-noise", "m6-ica-angle"],
      presetPatch: { view: "fa_ica", sensorNoiseY: 1.4, icaAngleDeg: 0, icaMixAngleDeg: 35 },
      bridgePages: [
        {
          id: "bridge-fa-ica",
          kicker: "Bridge: Isotropic vs. Diagonal & Non-Gaussian",
          title: "Fixing Heteroscedastic Noise and Rotational Ambiguity",
          body: "In Step 3, isotropic PPCA worked cleanly when both axes shared one noise level $\\sigma^2$. Once one sensor vibrates far more than the other, PPCA misreads that private jitter as shared variance. Switching to diagonal noise $\\Psi = \\operatorname{diag}(\\psi_x, \\psi_y)$ in **Factor Analysis** isolates per-sensor variance and restores the true axis.\n\nYet even Factor Analysis hits a wall when two hidden Gaussian sources are mixed: multiplying $W$ by any orthogonal rotation matrix $R$ leaves marginal covariance $W W^\\top + \\Psi$ unchanged. **Independent Component Analysis** breaks that rotational tie whenever real sources are non-Gaussian. After ZCA whitening removes second-order correlation, maximizing fourth-order **excess kurtosis** finds the unique source axes. Next, perform that demixing rotation yourself.",
          callout: "Diagonal noise solves heteroscedastic skew, while fourth-order kurtosis resolves the rotational blind spot left by whitening.",
          presetPatch: { view: "fa_ica", sensorNoiseY: 1.6, icaAngleDeg: 0, icaMixAngleDeg: 35 }
        }
      ],
      whyExplanation: "You just broke second-order rotational symmetry using fourth-order cumulants. After ZCA whitening fixes $\\mathbb{E}[z z^\\top] = I$, variance is flat across every angle. Yet the marginal projections of super-Gaussian Laplace sources attain maximum **excess kurtosis** $\\kappa(u) = \\mathbb{E}[u^4] - 3$ exclusively when aligned with the true independent axes (up to sign and permutation).\n\nIn noisy real telemetry, raw kurtosis is sensitive to extreme outliers, so production FastICA often substitutes smoother negentropy contrasts like $\\ln\\cosh(a u)$.",
      takeaway: "Factor Analysis isolates per-channel noise variance, while FastICA maximizes non-Gaussianity to break whitening's rotational blind spot.",
      goal: {
        prompt: "Recover the unmixed source orientation where fourth-order excess kurtosis matches the FastICA peak.",
        hint: "Since every orthogonal rotation preserves variance $I$, which alignment of the four super-Gaussian star arms places their sharpest peaks and heaviest tails directly onto the coordinate axes?",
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
        citations: ["bishop2006prml", "hyvarinen2000ica"]
      },
      microCheck: {
        question: "A colleague applies ZCA whitening and FastICA to separate two independent **Gaussian** sources mixed at $35^\\circ$, expecting excess kurtosis to peak at $35^\\circ$ just as it did for Laplace sources. Why does FastICA fail completely here?",
        options: [
          "Because Gaussian sources have infinite fourth moments that overflow floating-point arithmetic",
          "Because ZCA whitening fails whenever two independent sources share the same variance",
          "Because a whitened pair of independent Gaussians is rotationally symmetric with excess kurtosis `0` at every angle, leaving no higher-order cue to break the tie",
          "Because Factor Analysis must run before whitening whenever sources are Gaussian"
        ],
        correctIndex: 2,
        hint: "What shape do equal-density contours of two independent standard Gaussians form after whitening, and what is $\\mathbb{E}[u^4] - 3$ along any angle?",
        explanation: "Two independent whitened Gaussians form a perfectly circular density $\\propto \\exp(-\\|z\\|^2 / 2)$ that is invariant under every orthogonal rotation and has excess kurtosis `0` in every direction. By the Darmois-Skitovich theorem, ICA requires at most one source to be Gaussian."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Why GMM MLE Breaks One-Shot Algebra",
      question: "A student differentiates the GMM log-likelihood $\\sum_{n=1}^N \\ln \\sum_{k=1}^K \\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k)$ with respect to $\\mu_k$, sets the derivative to zero, and claims this gives a direct one-shot closed-form solution just like single-Gaussian MLE. What is the flaw in their claim?",
      options: [
        "Setting the derivative to zero fails because Gaussian covariance matrices are singular in 2D",
        "The derivative contains a decaying step size that must be tuned before computing $\\mu_k$",
        "The sum inside each logarithm produces posterior weights $\\gamma_{nk}$ that themselves depend nonlinearly on all $\\pi_j, \\mu_j, \\Sigma_j$, coupling every component together",
        "Mixture weights $\\pi_k$ can become negative whenever two clusters overlap"
      ],
      correctIndex: 2,
      hint: "When you differentiate $\\ln \\sum_k \\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k)$ with respect to $\\mu_k$, what ratio multiplies $(x_n - \\mu_k)$?",
      explanation: "Differentiating the log of a sum yields $\\mu_k = N_k^{-1} \\sum_n \\gamma_{nk} x_n$, where the responsibilities $\\gamma_{nk}$ themselves depend on all means, covariances, and mixing weights. That circular coupling is why EM alternates E-steps and M-steps instead of solving in one shot."
    },
    {
      id: "q2",
      title: "What Exact EM Does and Does Not Guarantee",
      question: "An engineer runs exact GMM EM from a poor random initialization on three overlapping clouds and observes the ELBO climbing smoothly at every step. They claim this monotone climb proves EM has found the unique global maximum-likelihood fit. What is wrong with their conclusion?",
      options: [
        "Exact EM can step downward whenever clusters overlap, so monotone ascent is false",
        "Monotone ascent holds only for diagonal covariance matrices, not full ellipses",
        "EM maximizes cross-entropy rather than marginal log-likelihood, so the ELBO diverges from $\\ln p(X \\mid \\theta)$",
        "Zeroing $D_{\\mathrm{KL}}(q \\parallel p)$ at each E-step guarantees non-decreasing $\\ln p(X \\mid \\theta)$, yet the non-convex GMM landscape has multiple local optima and singularities, so EM only guarantees convergence to a local stationary point"
      ],
      correctIndex: 3,
      hint: "Does guaranteed uphill movement on a non-convex multi-peaked surface prove you reached the tallest peak?",
      explanation: "Because the E-step resets $D_{\\mathrm{KL}}(q \\parallel p) = 0$ so the ELBO touches $\\ln p(X \\mid \\theta)$ tangentially, every M-step guarantees $\\ln p(X \\mid \\theta^{(t+1)}) \\ge \\ln p(X \\mid \\theta^{(t)})$. However, GMM likelihood is non-convex with local optima and degenerate spikes, making initialization (such as k-means++) and covariance jitter essential."
    },
    {
      id: "q3",
      title: "PPCA Signal Collapse Threshold",
      question: "In 1D Probabilistic PCA, suppose the leading sample eigenvalue of the data is $\\lambda_1 = 1.8$ and isotropic sensor noise variance is raised to $\\sigma^2 = 2.0$. What happens to the maximum-likelihood loading $w_{\\mathrm{ML}}$ and every posterior reconstruction $W \\mathbb{E}[z \\mid x]$?",
      options: [
        "Reconstructions match standard orthogonal PCA because $\\sigma^2$ cancels out of $(W^\\top W + \\sigma^2 I)^{-1}$",
        "Because $\\sigma^2 \\ge \\lambda_1$, $\\|w_{\\mathrm{ML}}\\|^2 = \\max(0, \\lambda_1 - \\sigma^2) = 0$, so every reconstruction collapses cleanly onto the sample mean $\\mu$",
        "The loading flips sign and projects every point onto the second sample eigenvector instead",
        "Reconstructions expand outward away from $\\mu$ by a factor of $\\sigma^2 / \\lambda_1$"
      ],
      correctIndex: 1,
      hint: "What does $\\|w_{\\mathrm{ML}}\\|^2 = \\max(0, \\lambda_1 - \\sigma^2)$ yield when $\\lambda_1 = 1.8$ and $\\sigma^2 = 2.0$?",
      explanation: "When isotropic noise $\\sigma^2$ equals or exceeds the leading eigenvalue $\\lambda_1$, the data carries no statistically separable signal above the noise floor along that axis. PPCA sets $w_{\\mathrm{ML}} = 0$ and collapses every denoised estimate to the prior mean $\\mu$."
    },
    {
      id: "q4",
      title: "Rescaling Sensor Units in FA vs PPCA",
      question: "Suppose you convert channel Y from meters to millimeters (multiplying its readings by `1000` and its noise variance by `1,000,000`) while leaving channel X in meters. Which latent subspace model stays aligned with the true shared factor?",
      options: [
        "Factor Analysis, because its diagonal noise matrix $\\Psi = \\operatorname{diag}(\\psi_x, \\psi_y)$ absorbs channel-specific scale and variance without skewing the shared factor",
        "Isotropic PPCA, because $\\sigma^2 I$ automatically estimates separate noise scales per axis via EM",
        "Standard PCA, because covariance eigenvectors are invariant to arbitrary per-axis unit rescaling",
        "Neither model, because any linear latent model tilts straight onto the largest-variance axis"
      ],
      correctIndex: 0,
      hint: "Which model allows channel X and channel Y to carry completely different private noise variances $\\psi_x \\neq \\psi_y$?",
      explanation: "Both PCA and isotropic PPCA enforce a single shared scale, so inflating channel Y pulls their principal axis straight onto Y. Factor Analysis is scale-covariant because scaling row $i$ of $W$ by $a_i$ and $\\psi_i$ by $a_i^2$ preserves the exact latent subspace."
    },
    {
      id: "q5",
      title: "Why Whitening Alone Cannot Unmix Voices",
      question: "After ZCA whitening transforms two mixed microphone recordings of speech to identity covariance $I$, a colleague argues PCA has already separated the speakers because their channels are uncorrelated. Why is PCA still blind while FastICA recovers the true voices?",
      options: [
        "Because ZCA whitening deletes the quieter speaker from the covariance matrix",
        "Because FastICA models non-diagonal sensor noise $\\Psi$ whereas PCA assumes zero noise",
        "Because any orthogonal rotation $R$ preserves covariance $R I R^\\top = I$, so second-order methods cannot detect the mixing angle, whereas FastICA maximizes fourth-order non-Gaussianity (excess kurtosis) to lock onto the super-Gaussian speech axes",
        "Because speech signals are exact Gaussians whose kurtosis uniquely identifies the rotation"
      ],
      correctIndex: 2,
      hint: "If $z$ has covariance $\\mathbb{E}[z z^\\top] = I$, what is the covariance of $R z$ for any rotation matrix $R$?",
      explanation: "Decorrelating and normalizing to covariance $I$ leaves an arbitrary orthogonal rotation $R$ completely invisible to second-order statistics ($R I R^\\top = I$). Because speech is strongly super-Gaussian, maximizing excess kurtosis $\\mathbb{E}[u^4] - 3$ uniquely identifies the unmixing rotation up to sign and permutation."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Why Incomplete-Data Mixture Likelihoods Lack Closed-Form Maxima",
      category: "theory",
      markdown: "For $N$ independent observations $X = \\{x_1, \\dots, x_N\\}$ under a $K$-component Gaussian Mixture Model, the marginal log-likelihood is $\\ln p(X \\mid \\theta) = \\sum_{n=1}^N \\ln \\sum_{k=1}^K \\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k)$. Taking derivatives with respect to $\\mu_k$ produces posterior weights $\\gamma_{nk}$ that themselves depend nonlinearly on all $\\pi_j, \\mu_j, \\Sigma_j$. Moreover, unconstrained MLE contains degenerate singularities where a single component collapses onto one data point ($\\Sigma_k \\to 0$) and drives likelihood to $+\\infty$, so practical implementations add small covariance jitter or Bayesian priors.",
      formula: "\\ln p(X \\mid \\theta) = \\sum_{n=1}^N \\ln \\left( \\sum_{k=1}^K \\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k) \\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "E-Step Posterior Responsibilities and Weighted M-Step Equations",
      category: "theory",
      markdown: "Applying Bayes' theorem in the E-step gives $\\gamma_{nk} = \\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k) / \\sum_j \\pi_j \\mathcal{N}(x_n \\mid \\mu_j, \\Sigma_j)$. Defining effective cluster counts $N_k = \\sum_{n=1}^N \\gamma_{nk}$, setting the gradient of the expected complete-data log-likelihood to zero yields closed-form M-step updates: $\\pi_k^{\\mathrm{new}} = N_k / N$, $\\mu_k^{\\mathrm{new}} = N_k^{-1} \\sum_n \\gamma_{nk} x_n$, and $\\Sigma_k^{\\mathrm{new}} = N_k^{-1} \\sum_n \\gamma_{nk}(x_n - \\mu_k^{\\mathrm{new}})(x_n - \\mu_k^{\\mathrm{new}})^\\top$. Evaluating responsibilities in log-space via log-sum-exp prevents floating-point underflow in high dimensions.",
      formula: "\\gamma_{nk} = \\frac{\\pi_k \\mathcal{N}(x_n \\mid \\mu_k, \\Sigma_k)}{\\sum_{j=1}^K \\pi_j \\mathcal{N}(x_n \\mid \\mu_j, \\Sigma_j)}, \\quad N_k = \\sum_{n=1}^N \\gamma_{nk}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Maximum Likelihood Solution and Shrinkage in Probabilistic PCA",
      category: "theory",
      markdown: "Marginalizing the standard Gaussian latent $z \\sim \\mathcal{N}(0, I_M)$ in $x = W z + \\mu + \\epsilon$ with $\\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I_D)$ yields marginal density $p(x) = \\mathcal{N}(x \\mid \\mu, W W^\\top + \\sigma^2 I_D)$. Tipping and Bishop proved that the exact ML loading matrix is $W_{\\mathrm{ML}} = U_M (L_M - \\sigma^2 I_M)^{1/2} R$, where $U_M$ holds the top $M$ sample eigenvectors, $L_M$ holds their eigenvalues, and $R$ is an arbitrary orthogonal rotation. Conditioning $z$ on $x$ produces the shrinkage matrix $M = W^\\top W + \\sigma^2 I_M$, which recovers orthogonal PCA smoothly in the zero-noise limit $\\sigma^2 \\to 0$.",
      formula: "W_{\\mathrm{ML}} = U_M (L_M - \\sigma^2 I_M)^{1/2} R, \\quad \\mathbb{E}[z \\mid x] = M^{-1} W^\\top (x - \\mu)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Scale Covariance of Factor Analysis Under Diagonal Noise",
      category: "architecture",
      markdown: "Factor Analysis generalizes PPCA by replacing isotropic $\\sigma^2 I$ with diagonal $\\Psi = \\operatorname{diag}(\\psi_1, \\dots, \\psi_D)$, giving marginal covariance $C = W W^\\top + \\Psi$. Notice that off-diagonal correlations $C_{ij}$ ($i \\neq j$) are explained strictly by shared latent structure $W W^\\top$, while private sensor variance sits on the diagonal $\\psi_i$. If coordinate $i$ is rescaled by $a_i$, updating row $i$ of $W$ by $a_i$ and $\\psi_i$ by $a_i^2$ leaves the maximum-likelihood latent subspace exact, a property isotropic PPCA lacks. Unlike PPCA, FA has no closed-form eigendecomposition and is typically fitted via EM.",
      formula: "C = W W^\\top + \\Psi, \\quad G = (I + W^\\top \\Psi^{-1} W)^{-1}, \\quad \\mathbb{E}[z \\mid x] = G W^\\top \\Psi^{-1} (x - \\mu)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "ZCA Whitening and Higher-Order Cumulants in FastICA",
      category: "systems",
      markdown: "Given mixed observations $x = A s$ from independent unit-variance sources $s$, symmetric ZCA whitening computes $z = \\Sigma_x^{-1/2} (x - \\mu) = V D^{-1/2} V^\\top (x - \\mu)$, ensuring $\\mathbb{E}[z z^\\top] = I$ while staying as close as possible to the original axes. Any unmixing vector $w$ with $\\|w\\|_2 = 1$ yields $u = w^\\top z$ with unit variance, so second-order statistics are completely flat across rotations. By the Central Limit Theorem, mixtures of independent non-Gaussian sources become more Gaussian than individual sources; FastICA therefore maximizes non-Gaussianity via excess kurtosis or robust negentropy contrasts.",
      formula: "z = \\Sigma_x^{-1/2} (x - \\mu), \\quad \\kappa(w^\\top z) = \\mathbb{E}[(w^\\top z)^4] - 3",
      citations: ["hyvarinen2000ica", "bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "EM as Alternating Coordinate Ascent on the Free Energy",
      category: "theory",
      markdown: "Neal and Hinton reframed Expectation-Maximization as coordinate ascent on a single joint functional $\\mathcal{L}(q, \\theta) = \\mathbb{E}_q[\\ln p(X, Z \\mid \\theta)] + H[q]$. The E-step maximizes $\\mathcal{L}$ over the distribution $q(Z)$ for fixed $\\theta$, whose exact optimum is the posterior $p(Z \\mid X, \\theta)$. The M-step maximizes $\\mathcal{L}$ over $\\theta$ for fixed $q(Z)$. This unified view directly enables generalized EM, incremental online EM, and variational inference ([Lab M.10](#lab=variational-inference-ep-sparse-gp)) whenever exact posteriors are intractable.",
      formula: "\\mathcal{L}(q, \\theta) = \\mathbb{E}_q[\\ln p(X, Z \\mid \\theta)] - \\mathbb{E}_q[\\ln q(Z)]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-em-elbo",
      slideId: "bridge-em-elbo",
      title: "Proof of Monotone Log-Likelihood Ascent via Jensen's Inequality",
      category: "theory",
      markdown: "For any distribution $q(Z)$, decomposing $\\ln p(X \\mid \\theta) = \\mathcal{L}(q, \\theta) + D_{\\mathrm{KL}}(q \\parallel p(Z \\mid X, \\theta))$ and invoking Gibbs' inequality $D_{\\mathrm{KL}} \\ge 0$ guarantees $\\ln p(X \\mid \\theta) \\ge \\mathcal{L}(q, \\theta)$. After the E-step sets $q^{(t)} = p(Z \\mid X, \\theta^{(t)})$, equality holds at $\\theta^{(t)}$. Maximizing $\\mathcal{L}(q^{(t)}, \\theta)$ in the M-step yields $\\ln p(X \\mid \\theta^{(t+1)}) \\ge \\mathcal{L}(q^{(t)}, \\theta^{(t+1)}) \\ge \\mathcal{L}(q^{(t)}, \\theta^{(t)}) = \\ln p(X \\mid \\theta^{(t)})$. Note that monotone ascent guarantees convergence to a local stationary point, not necessarily the global maximum, making initialization (such as k-means++) crucial.",
      formula: "\\ln p(X \\mid \\theta^{(t+1)}) \\ge \\mathcal{L}(q^{(t)}, \\theta^{(t+1)}) \\ge \\mathcal{L}(q^{(t)}, \\theta^{(t)}) = \\ln p(X \\mid \\theta^{(t)})",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Convergence Rate and the Fraction of Missing Information",
      category: "systems",
      markdown: "Although EM never requires a learning rate, its linear convergence rate near a local optimum $\\theta^*$ is governed by the largest eigenvalue of the missing-information matrix $I_{\\mathrm{complete}}^{-1} I_{\\mathrm{missing}}$. When clusters overlap heavily, posterior responsibilities $\\gamma_{nk}$ sit far from `{0, 1}`, creating a large fraction of missing information and slow crawling convergence. As cluster separation grows, responsibilities sharpen toward one-hot indicators, $I_{\\mathrm{missing}} \\to 0$, and EM converges in just a handful of iterations with higher final log-likelihood.",
      formula: "\\theta^{(t+1)} - \\theta^* \\approx \\left(I_{\\mathrm{complete}}^{-1} I_{\\mathrm{missing}}\\right)(\\theta^{(t)} - \\theta^*)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-ppca",
      slideId: "bridge-ppca",
      title: "Gaussian Conditioning and Posterior Uncertainty in Latent Subspaces",
      category: "theory",
      markdown: "Because both the latent prior $p(z) = \\mathcal{N}(0, I)$ and the linear sensor likelihood $p(x \\mid z) = \\mathcal{N}(W z + \\mu, \\sigma^2 I)$ are Gaussian, their joint distribution is jointly Gaussian. Applying the block-matrix conditioning identities from [Lab M.2](#lab=gaussian-precision-exponential-family) yields posterior $p(z \\mid x) = \\mathcal{N}(M^{-1} W^\\top (x - \\mu), \\sigma^2 M^{-1})$ with $M = W^\\top W + \\sigma^2 I$. Unlike deterministic PCA, PPCA therefore supplies both a denoised mean and a posterior covariance $\\sigma^2 M^{-1}$, and it handles missing coordinates naturally by marginalizing unobserved dimensions.",
      formula: "p(z \\mid x) = \\mathcal{N}\\!\\left(M^{-1} W^\\top (x - \\mu),\\; \\sigma^2 M^{-1}\\right), \\quad M = W^\\top W + \\sigma^2 I",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Eigenvalue Thresholding and Signal Collapse When Noise Dominates",
      category: "systems",
      markdown: "In 1D PPCA with top sample eigenvalue $\\lambda_1$ and imposed isotropic noise variance $\\sigma^2$, the maximum-likelihood loading squared norm is $\\|w_{\\mathrm{ML}}\\|^2 = \\max(0, \\lambda_1 - \\sigma^2)$. Substituting this into the posterior mean gives shrinkage ratio $\\|w_{\\mathrm{ML}}\\|^2 / (\\|w_{\\mathrm{ML}}\\|^2 + \\sigma^2) = \\max(0, 1 - \\sigma^2 / \\lambda_1)$. Once $\\sigma^2 \\ge \\lambda_1$, the data cannot distinguish signal from isotropic noise along the leading axis, so $w_{\\mathrm{ML}} = 0$ and every reconstruction collapses cleanly onto the sample mean $\\mu$.",
      formula: "\\|w_{\\mathrm{ML}}\\|^2 = \\max(0, \\lambda_1 - \\sigma^2), \\quad \\text{shrinkage} = \\frac{\\|w_{\\mathrm{ML}}\\|^2}{\\|w_{\\mathrm{ML}}\\|^2 + \\sigma^2}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-fa-ica",
      slideId: "bridge-fa-ica",
      title: "Rotational Identifiability: Gaussian Factor Models vs Non-Gaussian ICA",
      category: "theory",
      markdown: "In any linear-Gaussian latent model $x = W z + \\mu + \\epsilon$ with $z \\sim \\mathcal{N}(0, I)$, substituting $\\tilde{W} = W R$ for any orthogonal matrix $R R^\\top = I$ leaves the marginal covariance $\\tilde{W}\\tilde{W}^\\top + \\Psi = W R R^\\top W^\\top + \\Psi = W W^\\top + \\Psi$ identically unchanged. Thus Gaussian latent factors are only identifiable up to an arbitrary rotation. The Darmois-Skitovich theorem proves that when at most one independent component is Gaussian, the mixing matrix $A$ becomes uniquely identifiable up to sign flips and channel permutation.",
      formula: "(W R)(W R)^\\top + \\Psi = W W^\\top + \\Psi \\quad \\forall\\, R^\\top R = I",
      citations: ["bishop2006prml", "hyvarinen2000ica"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Fixed-Point FastICA Updates and Kurtosis vs Negentropy Robustness",
      category: "systems",
      markdown: "FastICA finds stationary points of fourth-order excess kurtosis $\\kappa(w^\\top z) = \\mathbb{E}[(w^\\top z)^4] - 3$ on the unit sphere $\\|w\\|_2 = 1$ using a Newton-like fixed-point update $w^+ = \\mathbb{E}[z (w^\\top z)^3] - 3 w$, followed by renormalization $w \\leftarrow w^+ / \\|w^+\\|_2$, achieving cubic convergence without a step-size parameter. While kurtosis is analytically transparent on Laplace sources ($\\kappa = 3$), it is sensitive to extreme outliers in real sensor streams; production FastICA systems therefore often replace $u^4$ with smoother non-quadratic contrasts like $\\ln\\cosh(a u)$ or $-\\exp(-u^2 / 2)$.",
      formula: "w^+ = \\mathbb{E}\\!\\left[z (w^\\top z)^3\\right] - 3 w, \\quad w \\leftarrow \\frac{w^+}{\\|w^+\\|_2}",
      citations: ["hyvarinen2000ica", "bishop2006prml"]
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
