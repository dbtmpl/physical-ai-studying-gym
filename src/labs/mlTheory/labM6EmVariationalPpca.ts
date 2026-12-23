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
  computeGmmEm,
  computeViVsEp2D,
  computePpca,
  type GmmEmResult,
  type ViVsEpResult,
  type PpcaResult
} from "../../sim/mlTheoryPartB";

export interface LabM6Sim {
  view: "em" | "viep" | "ppca";
  emSteps: number;
  sep: number;
  rho: number;
  noiseSigma2: number;
}

const DEFAULT_PARAMS: LabParams = {
  view: "em",
  emSteps: 1,
  sep: 2.4,
  rho: 0.75,
  noiseSigma2: 0.4
};

function toSimParams(params: LabParams) {
  const viewRaw = String(params.view ?? "em");
  const view = viewRaw === "viep" || viewRaw === "ppca" ? viewRaw : "em";
  const emSteps = Math.max(0, Math.min(20, Math.round(Number(params.emSteps ?? 4))));
  const sep = clamp(Number(params.sep ?? 2.4), 1.2, 3.6);
  const rho = clamp(Number(params.rho ?? 0.75), -0.90, 0.90);
  const noiseSigma2 = clamp(Number(params.noiseSigma2 ?? 0.4), 0.05, 2.5);

  return { view, emSteps, sep, rho, noiseSigma2 };
}

const LabM6Inspector: React.FC<LabInspectorProps<LabM6Sim>> = ({ sim, params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Variational & EM View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { id: "em", label: "EM GMM" },
          { id: "viep", label: "VI vs EP" },
          { id: "ppca", label: "PPCA" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.id,
              onClick: () => setParam("view", v.id),
              style: {
                padding: "6px 12px",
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
            onChange: (e: any) => setParam("emSteps", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Cluster Separation: ${p.sep.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 1.2,
            max: 3.6,
            step: 0.1,
            value: p.sep,
            onChange: (e: any) => setParam("sep", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "viep" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "VI vs EP Controls"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Correlation Rho: ${p.rho.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: -0.90,
            max: 0.90,
            step: 0.05,
            value: p.rho,
            onChange: (e: any) => setParam("rho", parseFloat(e.target.value)),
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
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Noise Variance sigma^2: ${p.noiseSigma2.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.05,
            max: 2.5,
            step: 0.05,
            value: p.noiseSigma2,
            onChange: (e: any) => setParam("noiseSigma2", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      )
  );
};

export const labM6EmVariationalPpca: LabDefinition<LabM6Sim> = {
  slug: "em-variational-inference-ppca",
  code: "M.6",
  title: "EM, Variational Inference & PPCA",
  shortTitle: "EM, VI & PPCA",
  subtitle: "Expectation-Maximization for GMMs, Mean-Field VI versus Expectation Propagation, and Probabilistic PCA factor shrinkage.",
  pillarId: "ml_theory",
  tags: ["ML Theory", "Foundational"],
  previewKind: "variational-em",
  controlsSummary: "Explore GMM EM iterations, cluster separation, VI vs EP divergences, and PPCA noise variance shrinkage.",
  landmarkPapers: ["bishop2006prml"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabM6Sim => ({
    view: (params.view as any) || "em",
    emSteps: Number(params.emSteps ?? 4),
    sep: Number(params.sep ?? 2.4),
    rho: Number(params.rho ?? 0.75),
    noiseSigma2: Number(params.noiseSigma2 ?? 0.4)
  }),

  stepSim: (sim: LabM6Sim, dt: number, params: LabParams) => {
    sim.view = (params.view as any) || sim.view;
    sim.emSteps = Number(params.emSteps ?? sim.emSteps);
    sim.sep = Number(params.sep ?? sim.sep);
    sim.rho = Number(params.rho ?? sim.rho);
    sim.noiseSigma2 = Number(params.noiseSigma2 ?? sim.noiseSigma2);
  },

  controls: [
    { kind: "segment", key: "view", label: "View Mode", options: [{ value: "em", label: "EM GMM" }, { value: "viep", label: "VI vs EP" }, { value: "ppca", label: "PPCA" }] },
    { kind: "slider", key: "emSteps", label: "EM Iterations", min: 0, max: 20, step: 1, visibleWhen: (p) => p.view === "em" },
    { kind: "slider", key: "sep", label: "Cluster Sep", min: 1.2, max: 3.6, step: 0.1, visibleWhen: (p) => p.view === "em" },
    { kind: "slider", key: "rho", label: "Correlation Rho", min: -0.90, max: 0.90, step: 0.05, visibleWhen: (p) => p.view === "viep" },
    { kind: "slider", key: "noiseSigma2", label: "Noise Variance", min: 0.05, max: 2.5, step: 0.05, visibleWhen: (p) => p.view === "ppca" }
  ],

  presets: [
    {
      id: "em-preset",
      label: "GMM EM Convergence",
      description: "Iterative soft assignment and parameter updating across 6 iterations.",
      params: { view: "em", emSteps: 6, sep: 2.4 }
    },
    {
      id: "viep-preset",
      label: "VI vs EP Divergence",
      description: "Contrasting mode-seeking VI with mass-covering EP.",
      params: { view: "viep", rho: 0.75 }
    },
    {
      id: "ppca-preset",
      label: "PPCA Noise Shrinkage",
      description: "Probabilistic factor shrinkage under isotropic observation noise.",
      params: { view: "ppca", noiseSigma2: 0.4 }
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Sensor Cluster Sorting",
      title: "1. Sorting Multi-Sensor Telemetry",
      body: "Imagine receiving streams of multi-sensor telemetry without ground-truth labels. How do we discover underlying generative regimes? We turn to latent variable models and Expectation-Maximization [@bishop2006prml].",
      callout: "Right now on screen, you see the 3-cluster EM scatter plot illustrating unsupervised regime discovery.",
      presetPatch: { view: "em", emSteps: 0 }
    },
    {
      id: "intro-2",
      kicker: "Expectation-Maximization",
      title: "2. Iterative Parameter Ascent",
      body: "The EM algorithm alternates between computing expected responsibilities (E-step) and maximizing expected complete-data log likelihood (M-step), guaranteeing monotone ascent on the marginal likelihood [@bishop2006prml].",
      callout: "Advance EM iterations to watch component means and covariance ellipses adapt to the clusters.",
      presetPatch: { view: "em", emSteps: 4 }
    },
    {
      id: "intro-3",
      kicker: "Variational Inference",
      title: "3. Approximating Intractable Posteriors",
      body: "When exact Bayesian inference is intractable, Variational Inference optimizes a factorized distribution to lower bound the marginal likelihood by minimizing Kullback-Leibler divergence [@bishop2006prml].",
      callout: "Switching to the VI vs EP view reveals the mode-seeking behavior of Mean-Field VI.",
      presetPatch: { view: "viep", rho: 0.75 }
    },
    {
      id: "intro-4",
      kicker: "Expectation Propagation",
      title: "4. Moment Matching & Mass Covering",
      body: "Unlike mode-seeking Mean-Field VI, Expectation Propagation minimizes inclusive KL divergence, yielding mass-covering approximations that capture global covariance structures [@bishop2006prml].",
      callout: "Observe how the teal EP ellipse covers the full target support compared to the orange VI ellipse.",
      presetPatch: { view: "viep", rho: -0.75 }
    },
    {
      id: "intro-5",
      kicker: "Probabilistic PCA",
      title: "5. Latent Factor Shrinkage",
      body: "Probabilistic Principal Component Analysis extends standard PCA into a generative Gaussian latent variable model with explicit isotropic noise, robustly handling variance shrinkage [@bishop2006prml].",
      callout: "Inspect how noise variance pulls reconstructions toward the distribution mean.",
      presetPatch: { view: "ppca", noiseSigma2: 0.4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "GMM Expectation Maximization",
      body: "Iterative soft assignment and parameter updating. Observe how soft responsibilities cluster data points and drive parameter updates across successive iterations.",
      tryPrompt: "Increase EM iterations to at least 4 to watch the clusters converge.",
      visibleControls: ["view", "emSteps", "sep"],
      visibleLayers: ["points", "ellipses", "means"],
      focusHandles: ["m6-stage"],
      whyExplanation: "When latent component assignments are unobserved, direct optimization of marginal likelihood is difficult. EM introduces auxiliary responsibilities to iteratively maximize expected complete-data log likelihood.",
      takeaway: "EM guarantees monotone ascent of log likelihood through alternating expectation and maximization.",
      goal: {
        prompt: "Set EM steps to 4 or more.",
        check: (sim: LabM6Sim) => sim.view === "em" && sim.emSteps >= 4
      },
      formalization: {
        label: "EM Lower Bound",
        formula: "\\ln p(X|\\theta) = \\mathcal{L}(q, \\theta) + \\text{KL}(q \\parallel p)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "What does the E-step compute in Gaussian Mixture EM?",
        options: [
          "Expected responsibilities of components for each data point",
          "Exact posterior covariance matrix across all parameters",
          "Hard cluster assignments without overlap",
          "Global noise variance parameter"
        ],
        correctIndex: 0,
        hint: "E-step evaluates latent responsibilities given current parameters.",
        explanation: "The E-step calculates the posterior probability (responsibility) that each component generated each data point."
      }
    },
    {
      id: "step-2",
      title: "Monotone ELBO Ascent and Log Likelihood Convergence History",
      body: "Tracing evidence lower bound convergence across EM iterations. Examine the log likelihood history curve to verify stable optimization ascent without divergence across successive steps.",
      tryPrompt: "Increase EM steps to 10 or more to inspect advanced convergence history.",
      visibleControls: ["view", "emSteps"],
      visibleLayers: ["elboCurve"],
      focusHandles: ["m6-stage"],
      whyExplanation: "Tracking ELBO values confirms that the optimization landscape behaves correctly without numerical divergence or pathological singularities.",
      takeaway: "The Evidence Lower Bound rises monotonically with each complete EM cycle.",
      goal: {
        prompt: "Set EM steps to 10 or more.",
        check: (sim: LabM6Sim) => sim.view === "em" && sim.emSteps >= 10
      },
      formalization: {
        label: "Evidence Lower Bound",
        formula: "\\mathcal{L}(q, \\theta) = \\sum_n \\sum_k \\gamma_{nk} \\ln \\left(\\frac{\\pi_k N(x_n | \\mu_k, \\Sigma_k)}{\\gamma_{nk}}\\right)",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Variational Inference vs Expectation Propagation",
      body: "Mode-seeking versus mass-covering divergences. Contrast Mean-Field Variational Inference, which minimizes exclusive Kullback-Leibler divergence to achieve tight mode-seeking approximation, with Expectation Propagation, which minimizes inclusive KL divergence to achieve mass-covering dispersion across targets.",
      tryPrompt: "Adjust correlation rho to 0.80 or higher to examine divergence discrepancies.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["viEllipse", "epEllipse", "targetEllipse"],
      focusHandles: ["m6-stage"],
      whyExplanation: "Minimizing exclusive KL in VI penalizes placing probability mass where the true density is zero, leading to tight mode-seeking behavior. EP's moment matching captures full target dispersion.",
      takeaway: "Mean-Field VI underestimates posterior variance, whereas EP preserves global support.",
      goal: {
        prompt: "Set correlation rho to at least 0.80.",
        check: (sim: LabM6Sim) => sim.view === "viep" && Math.abs(sim.rho) >= 0.80
      },
      formalization: {
        label: "Divergence Asymmetry in VI/EP",
        formula: "\\text{KL}(q \\parallel p) \\quad \\text{vs} \\quad \\text{KL}(p \\parallel q)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Why does Mean-Field VI tend to underestimate variance in correlated distributions?",
        options: [
          "Exclusive KL penalizes missing mass in regions where q is zero, forcing it to hug the dominant mode",
          "Inclusive KL encourages wider dispersion than the target",
          "Factorized q distributions explicitly enforce zero covariance",
          "EM updates shrink component weights prematurely"
        ],
        correctIndex: 2,
        hint: "Mean-field assumes factorized q(z) = product q_i(z_i).",
        explanation: "Factorized mean-field approximating distributions assume independence between latent dimensions, artificially constraining covariance."
      }
    },
    {
      id: "step-4",
      title: "Probabilistic PCA Shrinkage",
      body: "Generative dimensionality reduction with explicit noise. Observe how isotropic noise variance shrinks PPCA reconstructions compared to orthogonal standard PCA projections.",
      tryPrompt: "Increase noise variance above 1.5 to observe pronounced shrinkage behavior.",
      visibleControls: ["view", "noiseSigma2"],
      visibleLayers: ["ppcaRecon", "pcaRecon", "points"],
      focusHandles: ["m6-stage"],
      whyExplanation: "Standard PCA performs orthogonal projection without probabilistic noise models. PPCA models sensor noise explicitly, yielding analytically sound latent factor estimates.",
      takeaway: "PPCA accounts for observation noise, shrinking latent projections toward the data mean when noise is high.",
      goal: {
        prompt: "Set noise variance sigma^2 to 1.5 or higher.",
        check: (sim: LabM6Sim) => sim.view === "ppca" && sim.noiseSigma2 >= 1.5
      },
      formalization: {
        label: "PPCA Generative Model",
        formula: "x = W z + \\mu + \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I)",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "E-Step Purpose",
      question: "What is the primary role of the E-step in Expectation-Maximization?",
      options: [
        "Updating component covariance matrices directly",
        "Maximizing expected complete-data log likelihood",
        "Computing posterior responsibilities of latent variables given current parameters",
        "Estimating noise variance shrinkage factors"
      ],
      correctIndex: 2,
      hint: "E stands for Expectation of latent variables.",
      explanation: "The E-step evaluates posterior responsibilities for latent component assignments given current model parameters."
    },
    {
      id: "q2",
      title: "VI vs EP Divergence",
      question: "How does Mean-Field Variational Inference differ from Expectation Propagation in terms of divergence?",
      options: [
        "VI minimizes exclusive KL (mode-seeking), whereas EP minimizes inclusive KL (mass-covering)",
        "VI uses maximum likelihood while EP uses MAP estimation",
        "VI only applies to discrete variables",
        "EP is deterministic while VI is purely stochastic"
      ],
      correctIndex: 0,
      hint: "Check the direction of KL minimization.",
      explanation: "VI minimizes KL(q||p) (mode-seeking), while EP minimizes KL(p||q) (mass-covering)."
    },
    {
      id: "q3",
      title: "PPCA vs Standard PCA",
      question: "What distinguishes Probabilistic PCA from standard orthogonal PCA?",
      options: [
        "PPCA requires non-linear kernel functions",
        "PPCA assumes a generative linear Gaussian model with explicit isotropic noise variance",
        "PPCA avoids computing eigenvectors entirely",
        "PPCA is restricted to one-dimensional latent spaces"
      ],
      correctIndex: 1,
      hint: "PPCA introduces an explicit noise term epsilon.",
      explanation: "PPCA defines an explicit generative Gaussian framework with isotropic noise variance sigma^2 I."
    },
    {
      id: "q4",
      title: "EM Monotone Ascent",
      question: "In GMM EM convergence, what guarantees monotone non-decrease of the marginal log likelihood?",
      options: [
        "Convexity of the mixture weights",
        "Orthogonalization of component means",
        "Ensuring positive definite covariance matrices",
        "Maximizing the lower bound (ELBO) in the M-step"
      ],
      correctIndex: 3,
      hint: "ELBO maximization ensures log likelihood never decreases.",
      explanation: "The M-step maximizes the ELBO with respect to parameters, which guarantees non-decrease of the true marginal log likelihood."
    },
    {
      id: "q5",
      title: "Foundational Review",
      question: "Which foundational lab should you review for Bayesian decision theory and entropy fundamentals?",
      options: [
        "Lab M.1 Bayes Decision & KL Divergence",
        "Lab M.3 Evidence & Laplace Approximation",
        "Lab M.4 Kernels, SVM & GP",
        "Lab 4.3 World Models"
      ],
      correctIndex: 0,
      hint: "Look at the first lab in the ML theory pillar.",
      explanation: "[Lab M.1](#lab=bayes-decision-kl-divergence) covers Bayesian decision theory, entropy, and KL divergence."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "EM and Variational Inference Connections",
      category: "theory",
      markdown: "Exploring how EM can be viewed as coordinate ascent on the evidence lower bound (ELBO) over variational distributions and model parameters [@bishop2006prml]."
    },
    {
      id: "dd-2",
      title: "Advanced Deterministic Approximate Inference",
      category: "theory",
      markdown: "Deep dive into Expectation Propagation, Power Expectation Propagation, and variational message passing frameworks for complex graphical models [@bishop2006prml]."
    },
    {
      id: "dd-3",
      title: "Probabilistic Latent Variable Models",
      category: "theory",
      markdown: "Connecting PPCA, Factor Analysis, and Latent Variable Models to modern representation learning and variational autoencoders [see also [Lab 4.3](#lab=world-models-jepa-mpc)]."
    }
  ],

  getHud(sim: LabM6Sim, params: LabParams, stepIndex: number, time: number): HudMetric[] {
    const p = toSimParams({ view: sim.view, emSteps: sim.emSteps, sep: sim.sep, rho: sim.rho, noiseSigma2: sim.noiseSigma2 });
    if (p.view === "em") {
      const emRes = computeGmmEm({ steps: p.emSteps, sep: p.sep });
      const curLl = emRes.logLikelihoodHistory[emRes.logLikelihoodHistory.length - 1] ?? 0;
      return [
        { label: "EM Iter", value: `${p.emSteps}` },
        { label: "Log-Lik", value: curLl.toFixed(1) },
        { label: "Clusters", value: "3" }
      ];
    } else if (p.view === "viep") {
      const viRes = computeViVsEp2D({ rho: p.rho });
      return [
        { label: "Rho", value: p.rho.toFixed(2) },
        { label: "VI Var", value: viRes.viVar.toFixed(2) },
        { label: "EP Var", value: viRes.epVar.toFixed(2) }
      ];
    } else {
      const ppRes = computePpca({ noiseSigma2: p.noiseSigma2 });
      return [
        { label: "Noise", value: p.noiseSigma2.toFixed(2) },
        { label: "Shrink", value: ppRes.shrinkageFactor.toFixed(2) },
        { label: "Eig 1", value: ppRes.eigenvalues[0].toFixed(1) }
      ];
    }
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM6Sim>) {
    const { sim } = state;
    const p = toSimParams({ view: sim.view, emSteps: sim.emSteps, sep: sim.sep, rho: sim.rho, noiseSigma2: sim.noiseSigma2 });
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });

    ctx.clearRect(safe.x, safe.y, safe.w, safe.h);

    const titleLeft = p.view === "em" ? "GMM EM Scatter & Clusters" : p.view === "viep" ? "VI vs EP Target Ellipse" : "PPCA Latent Projections";
    const titleRight = p.view === "em" ? "Monotone ELBO Ascent" : p.view === "viep" ? "Variance & KL Comparison" : "Eigenvalues & Shrinkage Gauge";

    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, titleLeft, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, titleRight, undefined, PALETTE.orange);

    if (p.view === "em") {
      const emRes = computeGmmEm({ steps: p.emSteps, sep: p.sep });

      const padX = 40;
      const padY = 40;
      const plotW = left.w - padX * 2;
      const plotH = left.h - padY * 2;

      const minX = -4;
      const maxX = 4;
      const minY = -3;
      const maxY = 3;
      const transformPt = (pt: [number, number]): [number, number] => {
        const x = left.x + padX + ((pt[0] - minX) / (maxX - minX)) * plotW;
        const y = left.y + left.h - padY - ((pt[1] - minY) / (maxY - minY)) * plotH;
        return [x, y];
      };

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let gx = -3; gx <= 3; gx += 1.5) {
        const [x0] = transformPt([gx, minY]);
        const [x1] = transformPt([gx, maxY]);
        ctx.beginPath();
        ctx.moveTo(x0, left.y + padY);
        ctx.lineTo(x1, left.y + left.h - padY);
        ctx.stroke();
      }
      for (let gy = -2; gy <= 2; gy += 1.0) {
        const [, y0] = transformPt([minX, gy]);
        const [, y1] = transformPt([maxX, gy]);
        ctx.beginPath();
        ctx.moveTo(left.x + padX, y0);
        ctx.lineTo(left.x + left.w - padX, y1);
        ctx.stroke();
      }

      const compColors = ["#3b82f6", "#10b981", "#f59e0b"];
      emRes.ellipses.forEach((ellipse, k) => {
        ctx.strokeStyle = compColors[k % compColors.length];
        ctx.lineWidth = 2;
        ctx.beginPath();
        ellipse.forEach((pt, i) => {
          const [cx, cy] = transformPt(pt);
          if (i === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        });
        ctx.closePath();
        ctx.stroke();
      });

      emRes.points.forEach((pt, n) => {
        const [cx, cy] = transformPt(pt);
        const r = emRes.responsibilities[n] || [1 / 3, 1 / 3, 1 / 3];
        const red = Math.round(r[0] * 59 + r[1] * 16 + r[2] * 245);
        const green = Math.round(r[0] * 130 + r[1] * 185 + r[2] * 158);
        const blue = Math.round(r[0] * 246 + r[1] * 129 + r[2] * 11);
        ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
        ctx.beginPath();
        ctx.arc(cx, cy, 5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      emRes.means.forEach((mean, k) => {
        const [mx, my] = transformPt(mean);
        ctx.strokeStyle = compColors[k % compColors.length];
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(mx - 8, my - 8);
        ctx.lineTo(mx + 8, my + 8);
        ctx.moveTo(mx - 8, my + 8);
        ctx.lineTo(mx + 8, my - 8);
        ctx.stroke();
      });

      const rPadX = 50;
      const rPadY = 40;
      const rPlotW = right.w - rPadX * 2;
      const rPlotH = right.h - rPadY * 2;
      const llHist = emRes.logLikelihoodHistory;
      const minLl = Math.min(...llHist) - 10;
      const maxLl = Math.max(...llHist) + 10;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let s = 0; s <= 20; s += 5) {
        const rx = right.x + rPadX + (s / 20) * rPlotW;
        ctx.beginPath();
        ctx.moveTo(rx, right.y + rPadY);
        ctx.lineTo(rx, right.y + right.h - rPadY);
        ctx.stroke();
      }

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      llHist.forEach((ll, s) => {
        const rx = right.x + rPadX + (s / Math.max(1, llHist.length - 1)) * rPlotW;
        const ry = right.y + right.h - rPadY - ((ll - minLl) / Math.max(1, maxLl - minLl)) * rPlotH;
        if (s === 0) ctx.moveTo(rx, ry);
        else ctx.lineTo(rx, ry);
      });
      ctx.stroke();

      drawPillRow(
        ctx,
        [
          { text: `Steps: ${p.emSteps}` },
          { text: `Final LL: ${(llHist[llHist.length - 1] ?? 0).toFixed(1)}` },
          { text: `Sep: ${p.sep.toFixed(1)}` }
        ],
        left.x + 12,
        left.y + 8,
        Math.max(60, left.w - 24),
        { align: "left" }
      );

    } else if (p.view === "viep") {
      const viRes = computeViVsEp2D({ rho: p.rho });

      const padX = 50;
      const padY = 50;
      const plotW = left.w - padX * 2;
      const plotH = left.h - padY * 2;

      const toPlot = (pt: [number, number]): [number, number] => {
        const x = left.x + padX + ((pt[0] + 2.5) / 5.0) * plotW;
        const y = left.y + left.h - padY - ((pt[1] + 2.5) / 5.0) * plotH;
        return [x, y];
      };

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = -2; g <= 2; g += 1) {
        const [x0] = toPlot([g, -2.5]);
        const [x1] = toPlot([g, 2.5]);
        ctx.beginPath();
        ctx.moveTo(x0, left.y + padY);
        ctx.lineTo(x1, left.y + left.h - padY);
        ctx.stroke();

        const [, y0] = toPlot([-2.5, g]);
        const [, y1] = toPlot([2.5, g]);
        ctx.beginPath();
        ctx.moveTo(left.x + padX, y0);
        ctx.lineTo(left.x + left.w - padX, y1);
        ctx.stroke();
      }

      ctx.strokeStyle = "#0d9488";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      viRes.epEllipse.forEach((pt, i) => {
        const [cx, cy] = toPlot(pt);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.closePath();
      ctx.stroke();

      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      viRes.viEllipse.forEach((pt, i) => {
        const [cx, cy] = toPlot(pt);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.closePath();
      ctx.stroke();

      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 3;
      ctx.beginPath();
      viRes.targetEllipse.forEach((pt, i) => {
        const [cx, cy] = toPlot(pt);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.closePath();
      ctx.stroke();

      const barW = 80;
      const maxBarH = right.h - 100;
      const b1x = right.x + right.w * 0.3 - barW * 0.5;
      const b2x = right.x + right.w * 0.7 - barW * 0.5;
      const baseY = right.y + right.h - 50;

      const viVarH = viRes.viVar * (maxBarH * 0.8);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(b1x, baseY - viVarH, barW * 0.4, viVarH);
      const epVarH = viRes.epVar * (maxBarH * 0.8);
      ctx.fillStyle = "#0d9488";
      ctx.fillRect(b1x + barW * 0.5, baseY - epVarH, barW * 0.4, epVarH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px sans-serif";
      ctx.fillText("Variance", b1x, baseY + 20);

      const klViH = Math.min(maxBarH, viRes.klViQP * 40);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(b2x, baseY - klViH, barW * 0.4, klViH);
      const klEpH = Math.min(maxBarH, viRes.klEpPQ * 40);
      ctx.fillStyle = "#0d9488";
      ctx.fillRect(b2x + barW * 0.5, baseY - klEpH, barW * 0.4, klEpH);

      ctx.fillText("KL Divergence", b2x, baseY + 20);

      drawPillRow(
        ctx,
        [
          { text: `Rho: ${p.rho.toFixed(2)}` },
          { text: `VI Var: ${viRes.viVar.toFixed(2)}` },
          { text: `EP Var: ${viRes.epVar.toFixed(2)}` }
        ],
        left.x + 12,
        left.y + 8,
        Math.max(60, left.w - 24),
        { align: "left" }
      );

    } else if (p.view === "ppca") {
      const ppRes = computePpca({ noiseSigma2: p.noiseSigma2 });

      const padX = 40;
      const padY = 40;
      const plotW = left.w - padX * 2;
      const plotH = left.h - padY * 2;

      const toPlot = (pt: [number, number]): [number, number] => {
        const x = left.x + padX + ((pt[0] + 3) / 6.0) * plotW;
        const y = left.y + left.h - padY - ((pt[1] + 3) / 6.0) * plotH;
        return [x, y];
      };

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = -2; g <= 2; g += 1) {
        const [x0] = toPlot([g, -3]);
        const [x1] = toPlot([g, 3]);
        ctx.beginPath();
        ctx.moveTo(x0, left.y + padY);
        ctx.lineTo(x1, left.y + left.h - padY);
        ctx.stroke();

        const [, y0] = toPlot([-3, g]);
        const [, y1] = toPlot([3, g]);
        ctx.beginPath();
        ctx.moveTo(left.x + padX, y0);
        ctx.lineTo(left.x + left.w - padX, y1);
        ctx.stroke();
      }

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

      ppRes.ppcaRecon.forEach((pt) => {
        const [cx, cy] = toPlot(pt);
        ctx.fillStyle = "#8b5cf6";
        ctx.beginPath();
        ctx.arc(cx, cy, 4, 0, 2 * Math.PI);
        ctx.fill();
      });

      ppRes.points.forEach((pt) => {
        const [cx, cy] = toPlot(pt);
        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(cx, cy, 4.5, 0, 2 * Math.PI);
        ctx.fill();
      });

      const barW = 70;
      const baseY = right.y + right.h - 60;
      const maxL = Math.max(1, ppRes.eigenvalues[0]);

      const h1 = (ppRes.eigenvalues[0] / maxL) * (right.h * 0.5);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(right.x + 50, baseY - h1, barW, h1);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText("Lambda 1", right.x + 50, baseY + 18);

      const h2 = (ppRes.eigenvalues[1] / maxL) * (right.h * 0.5);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(right.x + 140, baseY - h2, barW, h2);
      ctx.fillText("Lambda 2", right.x + 140, baseY + 18);

      ctx.font = "13px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Shrinkage Factor: ${(ppRes.shrinkageFactor * 100).toFixed(1)}%`, right.x + 50, right.y + 40);

      drawPillRow(
        ctx,
        [
          { text: `Noise: ${p.noiseSigma2.toFixed(2)}` },
          { text: `Shrink: ${ppRes.shrinkageFactor.toFixed(2)}` },
          { text: `Lambda1: ${ppRes.eigenvalues[0].toFixed(1)}` }
        ],
        left.x + 12,
        left.y + 8,
        Math.max(60, left.w - 24),
        { align: "left" }
      );
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM6Sim>): DragHandle[] => {
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const pLeft = panels.left;
    return [
      {
        id: "m6-stage",
        x: pLeft.x + pLeft.w * 0.5,
        y: pLeft.y + pLeft.h * 0.5,
        radius: 14,
        label: "Interactive Control"
      }
    ];
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM6Sim) {
    if (handleId !== "m6-stage") return;
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const pLeft = panels.left;
    const relX = clamp((ctx.x - pLeft.x) / Math.max(1, pLeft.w), 0, 1);

    if (sim.view === "em") {
      sim.emSteps = Math.round(relX * 20);
    } else if (sim.view === "viep") {
      sim.rho = -0.90 + relX * 1.80;
    } else if (sim.view === "ppca") {
      sim.noiseSigma2 = 0.05 + relX * 2.45;
    }
  },

  Inspector: LabM6Inspector
};
