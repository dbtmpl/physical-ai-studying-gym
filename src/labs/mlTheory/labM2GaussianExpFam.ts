import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  computeResponsiveTwoPanels
} from "../../components/canvasPrimitives";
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
  computePartitionedGaussian,
  computeStudentTVsGaussian,
  computeBetaBernoulli
} from "../../sim/mlTheoryCore";

export interface LabM2Sim {
  rho: number;
  x2Val: number;
  sigma1: number;
  sigma2: number;
  xOut: number;
  nu: number;
  alpha0: number;
  beta0: number;
  trialsN: number;
  headsM: number;
  activeView: string;
}

export const labM2GaussianExpFam: LabDefinition<LabM2Sim> = {
  slug: "gaussian-precision-exponential-family",
  code: "M.2",
  pillarId: "ml_theory",
  title: "Multivariate Gaussians, Schur Precision & Exponential Families",
  shortTitle: "Gaussians & Precision",
  subtitle: "How slicing a 2D Gaussian shrinks uncertainty via Schur precision, why Student-t shrugs off outliers, and how Beta priors update cleanly with data.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "gaussian-schur",
  controlsSummary: "Explore 2D Gaussian conditional slicing, Schur precision complement, Student-t robustness vs outliers, and Beta-Bernoulli conjugate sequential updating.",
  landmarkPapers: ["bishop2006prml"],
  defaultParams: {
    view: "schur",
    rho: 0.1,
    x2Val: 0.0,
    sigma1: 1.0,
    sigma2: 1.0,
    xOut: 1.0,
    nu: 15.0,
    alpha0: 2.0,
    beta0: 2.0,
    trialsN: 5,
    headsM: 2
  },
  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { value: "schur", label: "Schur Precision" },
        { value: "student", label: "Student-t Robust" },
        { value: "beta", label: "Beta-Bernoulli" }
      ]
    },
    {
      kind: "slider",
      key: "rho",
      label: "Correlation rho",
      min: -0.9,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "x2Val",
      label: "Slice x2 Value",
      min: -3.0,
      max: 3.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "sigma1",
      label: "Sigma 1",
      min: 0.5,
      max: 2.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "sigma2",
      label: "Sigma 2",
      min: 0.5,
      max: 2.0,
      step: 0.1,
      visibleWhen: (p) => String(p.view ?? "schur") === "schur"
    },
    {
      kind: "slider",
      key: "xOut",
      label: "Outlier Position",
      min: 0.0,
      max: 12.0,
      step: 0.5,
      visibleWhen: (p) => String(p.view ?? "schur") === "student"
    },
    {
      kind: "slider",
      key: "nu",
      label: "Student-t d.o.f. nu",
      min: 1.0,
      max: 30.0,
      step: 1.0,
      visibleWhen: (p) => String(p.view ?? "schur") === "student"
    },
    {
      kind: "slider",
      key: "alpha0",
      label: "Beta Prior Alpha0",
      min: 0.5,
      max: 10.0,
      step: 0.5,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    },
    {
      kind: "slider",
      key: "beta0",
      label: "Beta Prior Beta0",
      min: 0.5,
      max: 10.0,
      step: 0.5,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    },
    {
      kind: "slider",
      key: "trialsN",
      label: "Trial Count N",
      min: 1,
      max: 80,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    },
    {
      kind: "slider",
      key: "headsM",
      label: "Successes m",
      min: 0,
      max: 80,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "schur") === "beta"
    }
  ],
  presets: [
    {
      id: "schur-correlated",
      label: "Correlated Schur Slice",
      description: "Examine conditional variance reduction in a strongly correlated 2D Gaussian.",
      params: { view: "schur", rho: 0.8, x2Val: 1.0, sigma1: 1.0, sigma2: 1.0 }
    },
    {
      id: "student-outlier",
      label: "Student-t Outlier Rejection",
      description: "Compare Gaussian MLE vulnerability with heavy-tailed Student-t robustness.",
      params: { view: "student", xOut: 8.0, nu: 3.0 }
    },
    {
      id: "beta-posterior",
      label: "Beta Posterior Updating",
      description: "Sequential Bayesian updating of conjugate Beta prior with Binomial trials.",
      params: { view: "beta", alpha0: 2.0, beta0: 2.0, trialsN: 30, headsM: 22 }
    }
  ],
  initSim: (params: LabParams): LabM2Sim => ({
    rho: Number(params.rho ?? 0.65),
    x2Val: Number(params.x2Val ?? 1.2),
    sigma1: Number(params.sigma1 ?? 1.0),
    sigma2: Number(params.sigma2 ?? 1.0),
    xOut: Number(params.xOut ?? 6.5),
    nu: Number(params.nu ?? 4.0),
    alpha0: Number(params.alpha0 ?? 2.0),
    beta0: Number(params.beta0 ?? 2.0),
    trialsN: Number(params.trialsN ?? 20),
    headsM: Number(params.headsM ?? 14),
    activeView: String(params.view ?? "schur")
  }),
  stepSim: (sim: LabM2Sim, dt: number, params: LabParams) => {
    sim.rho = Number(params.rho ?? sim.rho);
    sim.x2Val = Number(params.x2Val ?? sim.x2Val);
    sim.sigma1 = Number(params.sigma1 ?? sim.sigma1);
    sim.sigma2 = Number(params.sigma2 ?? sim.sigma2);
    sim.xOut = Number(params.xOut ?? sim.xOut);
    sim.nu = Number(params.nu ?? sim.nu);
    sim.alpha0 = Number(params.alpha0 ?? sim.alpha0);
    sim.beta0 = Number(params.beta0 ?? sim.beta0);
    sim.trialsN = Math.round(Number(params.trialsN ?? sim.trialsN));
    sim.headsM = clamp(Math.round(Number(params.headsM ?? sim.headsM)), 0, sim.trialsN);
    sim.activeView = String(params.view ?? sim.activeView);
  },
  resetSim: (sim: LabM2Sim, params: LabParams) => {
    sim.rho = Number(params.rho ?? 0.65);
    sim.x2Val = Number(params.x2Val ?? 1.2);
    sim.sigma1 = Number(params.sigma1 ?? 1.0);
    sim.sigma2 = Number(params.sigma2 ?? 1.0);
    sim.xOut = Number(params.xOut ?? 6.5);
    sim.nu = Number(params.nu ?? 4.0);
    sim.alpha0 = Number(params.alpha0 ?? 2.0);
    sim.beta0 = Number(params.beta0 ?? 2.0);
    sim.trialsN = Number(params.trialsN ?? 20);
    sim.headsM = Number(params.headsM ?? 14);
    sim.activeView = String(params.view ?? "schur");
  },
  getHud: (sim: LabM2Sim, params: LabParams): HudMetric[] => {
    const view = String(params.view ?? sim.activeView);
    if (view === "schur") {
      const part = computePartitionedGaussian({
        rho: sim.rho,
        x2Val: sim.x2Val,
        sigma1: sim.sigma1,
        sigma2: sim.sigma2
      });
      return [
        { label: "View", value: "Schur Precision", tone: "blue" },
        { label: "Corr rho", value: sim.rho.toFixed(2), tone: "ink" },
        { label: "Slice x2", value: sim.x2Val.toFixed(2), tone: "orange" },
        { label: "Cond Var", value: part.conditional.variance.toFixed(3), tone: "green" },
        { label: "Schur Prec", value: part.conditional.schurPrecisionVar.toFixed(3), tone: "purple" }
      ];
    } else if (view === "student") {
      const stud = computeStudentTVsGaussian({
        xOut: sim.xOut,
        nu: sim.nu
      });
      return [
        { label: "View", value: "Student-t Robust", tone: "blue" },
        { label: "Outlier x", value: sim.xOut.toFixed(1), tone: "red" },
        { label: "DoF nu", value: sim.nu.toFixed(0), tone: "purple" },
        { label: "Gauss Mean", value: stud.gaussianMle.mean.toFixed(2), tone: "orange" },
        { label: "Student Est", value: stud.studentRobust.mu.toFixed(2), tone: "green" }
      ];
    } else {
      const betaRes = computeBetaBernoulli({
        alpha0: sim.alpha0,
        beta0: sim.beta0,
        trialsN: sim.trialsN,
        headsM: sim.headsM
      });
      return [
        { label: "View", value: "Beta Bernoulli", tone: "blue" },
        { label: "Trials N", value: String(betaRes.trialsN), tone: "ink" },
        { label: "Success m", value: String(betaRes.headsM), tone: "green" },
        { label: "MLE m/N", value: betaRes.mle.toFixed(3), tone: "orange" },
        { label: "Post Mean", value: betaRes.posteriorMean.toFixed(3), tone: "purple" }
      ];
    }
  },
  introPages: [
    {
      id: "intro-1",
      kicker: "Two Sensors Puzzle",
      title: "Barometer & Altimeter Fusion",
      body: "Suppose a dual sensor suite measures altitude and vertical velocity simultaneously. When errors correlate strongly, knowing one measurement dramatically sharpens our uncertainty about the other.",
      callout: "We investigate joint Gaussian distributions, precision matrix sparsity, and conditional slicing.",
      presetPatch: { view: "schur", rho: 0.0, x2Val: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Precision & Schur",
      title: "Precision Matrix Lambda = Sigma^-1",
      body: "In high-dimensional factor graphs and SLAM, working with the precision matrix Lambda = Sigma^-1 reveals conditional independencies as exact zero entries. The Schur complement governs marginalization and conditioning.",
      callout: "Factor graphs exploit sparse precision matrices to solve massive robotics problems efficiently.",
      presetPatch: { view: "schur", rho: 0.7, x2Val: 1.0 }
    },
    {
      id: "intro-3",
      kicker: "Heavy Tails",
      title: "Student-t Robustness vs Outliers",
      body: "Standard Gaussian maximum likelihood estimators are fragile when sensors experience corrupted outlier spikes. Student-t distributions model heavy tails via scale mixtures of Gaussians, automatically down-weighting outliers.",
      callout: "Expectation maximization and IRLS reweight samples using data-dependent robust weights w_out.",
      presetPatch: { view: "student", xOut: 9.0, nu: 3.0 }
    },
    {
      id: "intro-4",
      kicker: "Conjugate Priors",
      title: "Beta-Bernoulli Sequential Updating",
      body: "Exponential family distributions admit conjugate priors where posterior hyper-parameters update through simple arithmetic addition of sufficient statistics. Prior belief smoothly transitions to empirical MLE dominance.",
      callout: "Trial counts N and success counts m accumulate directly into alpha and beta parameters.",
      presetPatch: { view: "beta", trialsN: 20, headsM: 14 }
    },
    {
      id: "intro-5",
      kicker: "Exploration Ready",
      title: "Interactive Simulation Control",
      body: "Switch between Schur Precision, Student-t Robustness, and Beta-Bernoulli views in the toolbar below. Drag handles directly on the canvas to explore uncertainty reduction and robust estimation live.",
      callout: "All models are analytical and verified against rigorous statistical formulations.",
      presetPatch: { view: "schur", rho: 0.8, x2Val: 1.5 }
    }
  ],
  steps: [
    {
      id: "step-1",
      title: "Slice the 2D Gaussian",
      body: "Observe the bivariate Gaussian joint distribution in the left panel and its marginal and conditional slices in the right panel. Drag the x2 slice handle vertically to see the conditional mean shift according to the correlation coefficient rho.",
      tryPrompt: "Adjust the correlation rho slider and drag the x2 slice handle up and down.",
      whyExplanation: "Correlation links variables; conditioning on x2 removes variance proportional to rho squared, yielding precise state estimates vital for sensor fusion.",
      takeaway: "Conditional variance shrinks below marginal variance whenever variables are correlated.",
      visibleControls: ["view", "rho", "x2Val"],
      visibleLayers: ["ellipse", "sliceLine"],
      focusHandles: ["x2Handle"],
      goal: {
        prompt: "Set correlation rho > 0.5 and drag slice handle above x2 = 1.0.",
        check: (sim) => {
          const part = computePartitionedGaussian({ rho: sim.rho, x2Val: sim.x2Val, sigma1: sim.sigma1, sigma2: sim.sigma2 });
          return sim.rho > 0.45 && sim.x2Val > 0.8 && part.conditional.variance < part.marginal.variance;
        }
      },
      formalization: {
        label: "Conditional Gaussian",
        formula: "p(x_1 | x_2) = \\mathcal{N}(\\mu_1 + \\Sigma_{12}\\Sigma_{22}^{-1}(x_2 - \\mu_2), \\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21})",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-2",
      title: "Schur Precision & Sparsity",
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Bridge to Robotics",
          title: "Precision Matrix Sparsity in SLAM",
          body: "When building factor graphs and Simultaneous Localization and Mapping systems, precision matrices Lambda = Sigma^-1 represent sparse connectivity networks. Edge weights correspond to relative measurements.",
          callout: "Explore [Lab 4.5](#lab=ekf-factor-graph-slam) to see factor graph precision structures in real mobile robots."
        }
      ],
      body: "Increase the magnitude of correlation |rho| to observe how conditional variance collapses. The Schur complement formula Lambda_11 = 1 / Var(x1 | x2) demonstrates why precision matrices decouple independent spatial constraints.",
      tryPrompt: "Increase |rho| towards 0.9 and inspect the variance reduction in the right panel.",
      whyExplanation: "Inverting partitioned covariance matrices via the Schur complement enables O(N) sparse factor updates in large-scale state estimation.",
      takeaway: "Precision matrices store conditional inverse covariances that highlight direct causal links.",
      visibleControls: ["view", "rho", "sigma1", "sigma2"],
      visibleLayers: ["precisionMatrix", "conditionalPdf"],
      focusHandles: ["x2Handle"],
      goal: {
        prompt: "Increase correlation |rho| >= 0.8.",
        check: (sim) => {
          const part = computePartitionedGaussian({ rho: sim.rho, x2Val: sim.x2Val, sigma1: sim.sigma1, sigma2: sim.sigma2 });
          return Math.abs(sim.rho) >= 0.78 && part.conditional.schurPrecisionVar > 0;
        }
      },
      formalization: {
        label: "Schur Complement",
        formula: "(\\Lambda^{-1})_{11} = \\left( \\Sigma_{11} - \\Sigma_{12}\\Sigma_{22}^{-1}\\Sigma_{21} \\right)^{-1}",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Student-t Outlier Rejection",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Heavy Tails",
          title: "Robust Estimation Under Corrupted Data",
          body: "Real sensor streams suffer from sporadic glitch outliers. Gaussian likelihoods suffer infinite penalty distortion, whereas Student-t distributions treat outliers as heavy-tail probability events.",
          callout: "Lower degrees of freedom nu to increase robustness against extreme sensor noise."
        }
      ],
      body: "Switch to the Student-t view, drag the outlier handle far to the right, and lower degrees of freedom nu. Watch how the robust Student-t curve remains anchored on the clean cluster while Gaussian MLE gets dragged away.",
      tryPrompt: "Switch view to Student-t, drag outlier xOut to 10.0, and set nu = 3.",
      whyExplanation: "Student-t distributions act as infinite scale mixtures of Gaussians, assigning lower responsibility weights w_out to distant points during EM updates.",
      takeaway: "Heavy-tailed Student-t regression shields robotic state estimators from corrupted measurement spikes.",
      visibleControls: ["view", "xOut", "nu"],
      visibleLayers: ["studentPdf", "outlierPoints"],
      focusHandles: ["outlierHandle"],
      microCheck: {
        question: "Why does the Student-t distribution provide robustness against outlier measurements compared to standard Gaussian distributions?",
        options: [
          "It uses heavy polynomial tails that down-weight distant outliers via EM responsibility weights.",
          "It completely deletes all measurements located on the positive half-axis.",
          "It forces the variance parameter to always equal zero.",
          "It converts all input values into uniform random variables."
        ],
        correctIndex: 0,
        hint: "Consider tail weight decay behavior.",
        explanation: "Student-t heavy tails assign lower relative penalties and responsibility weights (w_out) to distant points, preventing outliers from distorting the location parameter."
      },
      goal: {
        prompt: "Set view to student, outlier position >= 9.0, and nu <= 3.",
        check: (sim) => {
          const stud = computeStudentTVsGaussian({ xOut: sim.xOut, nu: sim.nu });
          return sim.activeView === "student" && sim.xOut >= 8.5 && sim.nu <= 3.5 && stud.meanShiftStudent < stud.meanShiftGaussian;
        }
      },
      formalization: {
        label: "Student-t Scale Mixture",
        formula: "St(x | \\mu, \\sigma^2, \\nu) = \\int_0^\\infty \\mathcal{N}(x | \\mu, \\frac{\\sigma^2}{u}) G(u | \\frac{\\nu}{2}, \\frac{\\nu}{2}) du",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Beta-Bernoulli Conjugate Priors",
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Bridge to Exponential Families",
          title: "Conjugate Sequential Updating",
          body: "Exponential family likelihoods admit conjugate priors where posterior hyper-parameters sum sufficient statistics directly. We observe how trial count N shifts prior uncertainty into sharp posterior peaks.",
          callout: "Link forward to [Lab M.1](#lab=bayes-decision-kl-divergence) for Bayesian decision theory and KL divergence."
        }
      ],
      body: "Switch to the Beta-Bernoulli view and increase trial count N and successes m. Observe how the posterior Beta distribution transitions from prior shape alpha0, beta0 to concentrated MLE peaks.",
      tryPrompt: "Switch view to Beta-Bernoulli and increase trials N to 50 with 35 successes.",
      whyExplanation: "Conjugate updating avoids iterative gradient descent for exponential families, allowing real-time recursive belief updates in embedded controllers.",
      takeaway: "Sufficient statistics accumulate linearly in exponential family conjugate updating schemes.",
      visibleControls: ["view", "alpha0", "trialsN", "headsM"],
      visibleLayers: ["priorPdf", "posteriorPdf"],
      focusHandles: [],
      goal: {
        prompt: "Set view to beta and trial count N >= 40.",
        check: (sim) => {
          const betaRes = computeBetaBernoulli({ alpha0: sim.alpha0, beta0: sim.beta0, trialsN: sim.trialsN, headsM: sim.headsM });
          return sim.activeView === "beta" && betaRes.trialsN >= 40 && betaRes.posteriorVariance < 0.1;
        }
      },
      formalization: {
        label: "Beta Posterior Update",
        formula: "p(\\theta | m, N) = \\text{Beta}(\\alpha_0 + m, \\beta_0 + N - m)",
        citations: ["bishop2006prml"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "q1",
      title: "Conditional Variance vs Marginal Variance",
      question: "In a bivariate Gaussian distribution with positive correlation rho > 0, how does the conditional variance Var(x1 | x2) compare to the marginal variance Var(x1)?",
      options: [
        "Conditional variance is always equal to marginal variance.",
        "Conditional variance is strictly smaller than marginal variance.",
        "Conditional variance is strictly larger than marginal variance.",
        "Conditional variance becomes zero regardless of correlation."
      ],
      correctIndex: 1,
      hint: "Conditioning on correlated observations reduces remaining uncertainty.",
      explanation: "The conditional variance is Var(x1 | x2) = Sigma_11 (1 - rho^2). Since rho^2 > 0 for non-zero correlation, conditional variance is strictly less than marginal variance Sigma_11."
    },
    {
      id: "q2",
      title: "Schur Complement Role",
      question: "What is the primary role of the Schur complement when inverting block covariance matrices in Gaussian factor graphs?",
      options: [
        "It converts non-linear trajectories into linear ordinary differential equations.",
        "It guarantees positive semi-definiteness without matrix decomposition.",
        "It eliminates all cross-terms between sensor states instantly.",
        "It provides exact blockwise inversion and Schur precision blocks for conditional independence."
      ],
      correctIndex: 3,
      hint: "Think about block matrix inversion and precision matrices.",
      explanation: "The Schur complement arises in block matrix inversion, allowing exact computation of conditional precisions and marginal covariances in large factor graphs."
    },
    {
      id: "q3",
      title: "Student-t Outlier Resistance",
      question: "Why are Student-t regression models more robust to gross measurement outliers than standard Gaussian regression?",
      options: [
        "Student-t distributions have heavy tails that assign higher relative likelihood to distant residuals and down-weight them via EM weights.",
        "Student-t models automatically discard all negative data points.",
        "Gaussian models have infinite variance making them computationally unstable.",
        "Student-t models enforce strict sparsity on the weight vector."
      ],
      correctIndex: 0,
      hint: "Consider tail decay rates (exponential vs polynomial power-law).",
      explanation: "Heavy polynomial tails of Student-t distributions prevent distant outliers from exerting unbounded leverage on parameter estimates, unlike Gaussian quadratic penalties."
    },
    {
      id: "q4",
      title: "Conjugate Prior Updating",
      question: "What makes Beta-Bernoulli conjugate updating computationally efficient for sequential data streams?",
      options: [
        "It requires full MCMC sampling for every incoming data point.",
        "It stores every historical data point in memory indefinitely.",
        "Hyper-parameters update via simple addition of sufficient statistics (successes and failures) without iterative numerical integration.",
        "It relies exclusively on neural network backpropagation."
      ],
      correctIndex: 2,
      hint: "Look at how alpha and beta combine with m and N - m.",
      explanation: "Conjugate priors allow closed-form algebraic updates where incoming sufficient statistics simply add to prior hyper-parameters."
    },
    {
      id: "q5",
      title: "Exponential Family Natural Parameters",
      question: "What is a key property of the log-partition function (cumulant function) A(theta) in exponential family distributions?",
      options: [
        "It is always constant and independent of the natural parameters.",
        "Its first derivative yields the expected sufficient statistics, and its second derivative yields the covariance of sufficient statistics.",
        "It forces all probability mass to concentrate at zero.",
        "It computes the exact determinant of the covariance matrix directly."
      ],
      correctIndex: 1,
      hint: "Derivatives of the log-partition function generate cumulants.",
      explanation: "In exponential families, derivatives of the log-partition function A(theta) generate cumulants of the sufficient statistics, with the Hessian equal to the covariance matrix."
    }
  ],
  diveDeeper: [
    {
      id: "schur-proof",
      title: "Schur Complement & Block Matrix Inversion",
      category: "theory",
      markdown: "Let a joint covariance matrix be partitioned into blocks Sigma = [[Sigma_11, Sigma_12], [Sigma_21, Sigma_22]]. Its inverse precision matrix Lambda = Sigma^-1 can be partitioned blockwise. The Schur complement S = Sigma_11 - Sigma_12 Sigma_22^-1 Sigma_21 appears directly in the inverse block Lambda_11 = S^-1. This exact algebraic reduction permits O(N^3) dense inversions to be replaced by sparse factor graph message passing in SLAM and robotics.",
      citations: ["bishop2006prml"]
    },
    {
      id: "student-mixture",
      title: "Student-t as an Infinite Gaussian Scale Mixture",
      category: "theory",
      markdown: "The Student-t distribution can be represented exactly as an infinite scale mixture of Gaussians where the precision parameter u follows a Gamma distribution G(u | nu/2, nu/2). Integrating out u yields heavy polynomial tails. In expectation-maximization (EM) algorithms, the hidden weight w_i = E[u_i] automatically scales down the effective contribution of outlier data points.",
      citations: ["bishop2006prml"]
    },
    {
      id: "exp-family",
      title: "Exponential Family Canonical Form & Maximum Entropy",
      category: "theory",
      markdown: "Exponential family distributions take the general form p(x | eta) = h(x) exp(eta^T u(x) - A(eta)). The natural parameter vector eta, sufficient statistics u(x), base measure h(x), and log-partition function A(eta) uniquely determine maximum entropy distributions under moment constraints. Conjugate priors exist for any member of the exponential family.",
      citations: ["bishop2006prml"]
    }
  ],
  Inspector: ({ sim, params }: LabInspectorProps<LabM2Sim>) => {
    const view = String(params.view ?? sim.activeView);
    const part = computePartitionedGaussian({ rho: sim.rho, x2Val: sim.x2Val, sigma1: sim.sigma1, sigma2: sim.sigma2 });
    const stud = computeStudentTVsGaussian({ xOut: sim.xOut, nu: sim.nu });
    const betaRes = computeBetaBernoulli({ alpha0: sim.alpha0, beta0: sim.beta0, trialsN: sim.trialsN, headsM: sim.headsM });

    return React.createElement(
      "div",
      { style: { padding: 12, fontSize: 12, color: PALETTE.ink, fontFamily: "sans-serif" } },
      [
        React.createElement("div", { key: "title", style: { fontWeight: 700, marginBottom: 8, fontSize: 13 } }, "Matrix & Exponential Family Inspector"),
        view === "schur" && React.createElement(
          "div",
          { key: "schur-box", style: { background: PALETTE.soft, padding: 8, borderRadius: 6 } },
          [
            React.createElement("div", { key: "s1", style: { fontWeight: 600, marginBottom: 4 } }, "Partitioned Covariance Sigma & Precision Lambda"),
            React.createElement("div", { key: "matrix", style: { fontFamily: "monospace", fontSize: 11, lineHeight: 1.4 } }, [
              `Det = ${part.sigma[0][0] * part.sigma[1][1] - part.sigma[0][1] * part.sigma[1][0] !== 0 ? "Valid" : "Singular"}`,
              React.createElement("br", { key: "b1" }),
              `Lambda[0][0] = ${part.precision[0][0].toFixed(3)}`,
              React.createElement("br", { key: "b2" }),
              `Var(x1|x2) = 1/Lambda[0][0] = ${part.conditional.schurPrecisionVar.toFixed(3)}`
            ])
          ]
        ),
        view === "student" && React.createElement(
          "div",
          { key: "student-box", style: { background: PALETTE.soft, padding: 8, borderRadius: 6 } },
          [
            React.createElement("div", { key: "st1", style: { fontWeight: 600, marginBottom: 4 } }, "Student-t Robust Scale Mixture"),
            React.createElement("div", { key: "stxt", style: { fontFamily: "monospace", fontSize: 11 } }, [
              `Degrees of Freedom nu = ${stud.studentRobust.nu}`,
              React.createElement("br", { key: "sb1" }),
              `Outlier Position xOut = ${stud.outlierVal.toFixed(1)}`,
              React.createElement("br", { key: "sb2" }),
              `Outlier EM Weight w_out = ${stud.wOutlier.toFixed(3)}`
            ])
          ]
        ),
        view === "beta" && React.createElement(
          "div",
          { key: "beta-box", style: { background: PALETTE.soft, padding: 8, borderRadius: 6 } },
          [
            React.createElement("div", { key: "bt1", style: { fontWeight: 600, marginBottom: 4 } }, "Beta-Bernoulli Conjugate Update"),
            React.createElement("div", { key: "bttxt", style: { fontFamily: "monospace", fontSize: 11 } }, [
              `Prior: Beta(a0=${betaRes.alpha0.toFixed(1)}, b0=${betaRes.beta0.toFixed(1)})`,
              React.createElement("br", { key: "bb1" }),
              `Data: N=${betaRes.trialsN}, m=${betaRes.headsM}`,
              React.createElement("br", { key: "bb2" }),
              `Posterior: Beta(${betaRes.alphaN.toFixed(1)}, ${betaRes.betaN.toFixed(1)})`
            ])
          ]
        )
      ]
    );
  },
  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM2Sim>) => {
    const sim = state.sim;
    const view = sim.activeView;
    const panels = computeResponsiveTwoPanels(safe, true, true, { leftFrac: 0.52 });

    // Draw background
    ctx.fillStyle = PALETTE.white;
    ctx.fillRect(safe.x, safe.y, safe.w, safe.h);

    if (view === "schur") {
      const part = computePartitionedGaussian({
        rho: sim.rho,
        x2Val: sim.x2Val,
        sigma1: sim.sigma1,
        sigma2: sim.sigma2
      });

      // Left Panel: 2D Gaussian Ellipses & Slice Line
      const lp = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "2D Joint Gaussian & x2 Slice Handle");
      const cx = lp.x + lp.w * 0.5;
      const cy = lp.y + lp.h * 0.5;
      const scale = Math.min(lp.w, lp.h) * 0.16;

      // Draw grid axes
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lp.x + 20, cy);
      ctx.lineTo(lp.x + lp.w - 20, cy);
      ctx.moveTo(cx, lp.y + 25);
      ctx.lineTo(cx, lp.y + lp.h - 20);
      ctx.stroke();

      // Draw real ellipse1Sigma & ellipse2Sigma
      for (const [ell, col, dash] of [
        [part.ellipse1Sigma, PALETTE.blue, false],
        [part.ellipse2Sigma, PALETTE.mute, true]
      ] as const) {
        ctx.strokeStyle = col;
        ctx.lineWidth = dash ? 1 : 2;
        ctx.setLineDash(dash ? [4, 4] : []);
        ctx.beginPath();
        ell.forEach(([x1, x2], idx) => {
          const sx = cx + x1 * scale;
          const sy = cy - x2 * scale;
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Draw horizontal slice line at x2Val
      const sliceY = cy - sim.x2Val * scale;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(lp.x + 20, sliceY);
      ctx.lineTo(lp.x + lp.w - 20, sliceY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Clamp sliceY inside panel bounds
      const clampedSliceY = clamp(sliceY, lp.y + 35, lp.y + lp.h - 25);
      const isFocused = state.hoveredHandle === "x2Handle" || state.activeHandle === "x2Handle";
      drawDragHandle(ctx, { id: "x2Handle", x: cx, y: clampedSliceY, radius: 12, label: "x2" }, { hovered: isFocused, active: state.activeHandle === "x2Handle", accent: PALETTE.orange });

      // Right Panel: Marginal vs Conditional Slice
      const rp = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Marginal vs Conditional");
      const rcx = rp.x + rp.w * 0.15;
      const rcy = rp.y + rp.h * 0.75;
      const rscaleX = (rp.w - 40) / 6;
      const rscaleY = rp.h * 0.5;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rp.x + 20, rcy);
      ctx.lineTo(rp.x + rp.w - 20, rcy);
      ctx.stroke();

      // Marginal p(x1) curve (dashed)
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      part.grid1.forEach((x1, idx) => {
        const py = part.marginalPdf[idx];
        const sx = rcx + (x1 + 3) * rscaleX;
        const sy = rcy - py * rscaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Conditional slice p(x1 | x2) (solid purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 3;
      ctx.beginPath();
      part.grid1.forEach((x1, idx) => {
        const py = part.conditionalPdf[idx];
        const sx = rcx + (x1 + 3) * rscaleX;
        const sy = rcy - py * rscaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      drawPillRow(ctx, [
        { text: `Var: ${part.conditional.variance.toFixed(2)}`, color: PALETTE.purple },
        { text: `Schur: ${part.conditional.schurPrecisionVar.toFixed(2)}`, color: PALETTE.blue }
      ], rp.x + 12, rp.y + 24, rp.w - 24);

    } else if (view === "student") {
      const stud = computeStudentTVsGaussian({
        xOut: sim.xOut,
        nu: sim.nu
      });

      // Left Panel: Data Points & Curves
      const lp = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Robust Curves & Outlier");
      const lcx = lp.x + lp.w * 0.1;
      const lcy = lp.y + lp.h * 0.75;
      const lscaleX = (lp.w - 40) / 14;
      const lscaleY = lp.h * 0.5;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lp.x + 20, lcy);
      ctx.lineTo(lp.x + lp.w - 20, lcy);
      ctx.stroke();

      // Draw clean points
      ctx.fillStyle = PALETTE.blue;
      stud.cleanPoints.forEach((p) => {
        const sx = lcx + (p + 3) * lscaleX;
        ctx.beginPath();
        ctx.arc(sx, lcy - 5, 4, 0, 2 * Math.PI);
        ctx.fill();
      });

      // Draw outlier handle
      const outX = lcx + (stud.outlierVal + 3) * lscaleX;
      const clampedOutX = clamp(outX, lp.x + 20, lp.x + lp.w - 20);
      const isOutFocused = state.hoveredHandle === "outlierHandle" || state.activeHandle === "outlierHandle";
      drawDragHandle(ctx, { id: "outlierHandle", x: clampedOutX, y: lcy - 15, radius: 12, label: "Out" }, { hovered: isOutFocused, active: state.activeHandle === "outlierHandle", accent: PALETTE.red });

      // Gaussian PDF (orange dashed) vs Student PDF (green solid)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      stud.grid.forEach((x, idx) => {
        const py = stud.gaussianPdf[idx];
        const sx = lcx + (x + 4) * lscaleX;
        const sy = lcy - py * lscaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 3;
      ctx.beginPath();
      stud.grid.forEach((x, idx) => {
        const py = stud.studentPdf[idx];
        const sx = lcx + (x + 4) * lscaleX;
        const sy = lcy - py * lscaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Right Panel: Estimates & EM Weight
      const rp = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Robustness & EM Weights");
      const rcx = rp.x + rp.w * 0.5;
      const rcy = rp.y + rp.h * 0.6;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`Gauss MLE: ${stud.gaussianMle.mean.toFixed(2)}`, rcx, rcy - 40);
      ctx.fillText(`Student Mu: ${stud.studentRobust.mu.toFixed(2)}`, rcx, rcy - 10);
      ctx.fillText(`Outlier w: ${stud.wOutlier.toFixed(3)}`, rcx, rcy + 20);

      drawPillRow(ctx, [
        { text: `Shift G: ${stud.meanShiftGaussian.toFixed(2)}`, color: PALETTE.orange },
        { text: `Shift S: ${stud.meanShiftStudent.toFixed(2)}`, color: PALETTE.green }
      ], rp.x + 12, rp.y + 24, rp.w - 24);

    } else {
      // Beta-Bernoulli View
      const betaRes = computeBetaBernoulli({
        alpha0: sim.alpha0,
        beta0: sim.beta0,
        trialsN: sim.trialsN,
        headsM: sim.headsM
      });

      // Left Panel: Prior & Likelihood
      const lp = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Prior & Likelihood");
      const lcx = lp.x + 20;
      const lcy = lp.y + lp.h * 0.75;
      const lscaleW = lp.w - 40;
      const lscaleY = lp.h * 0.4;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lp.x + 20, lcy);
      ctx.lineTo(lp.x + lp.w - 20, lcy);
      ctx.stroke();

      // Prior PDF (mute)
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 2;
      ctx.beginPath();
      betaRes.grid.forEach((th, idx) => {
        const py = betaRes.priorPdf[idx];
        const sx = lcx + th * lscaleW;
        const sy = lcy - py * lscaleY * 0.2;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Likelihood shape (orange)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.beginPath();
      betaRes.grid.forEach((th, idx) => {
        const py = betaRes.likelihoodShape[idx];
        const maxL = Math.max(...betaRes.likelihoodShape, 1e-6);
        const normY = py / maxL;
        const sx = lcx + th * lscaleW;
        const sy = lcy - normY * lscaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Right Panel: Posterior Beta
      const rp = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Posterior Beta");
      const rcx = rp.x + 20;
      const rcy = rp.y + rp.h * 0.75;
      const rscaleW = rp.w - 40;
      const rscaleY = rp.h * 0.4;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rp.x + 20, rcy);
      ctx.lineTo(rp.x + rp.w - 20, rcy);
      ctx.stroke();

      // Posterior PDF (purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 3;
      ctx.beginPath();
      betaRes.grid.forEach((th, idx) => {
        const py = betaRes.posteriorPdf[idx];
        const maxP = Math.max(...betaRes.posteriorPdf, 1e-6);
        const normY = py / maxP;
        const sx = rcx + th * rscaleW;
        const sy = rcy - normY * rscaleY;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      drawPillRow(ctx, [
        { text: `Post Mean: ${betaRes.posteriorMean.toFixed(2)}`, color: PALETTE.purple },
        { text: `MLE: ${betaRes.mle.toFixed(2)}`, color: PALETTE.orange }
      ], rp.x + 12, rp.y + 24, rp.w - 24);
    }
  },
  getHandles: (safe: SafeRect, state: LabRenderState<LabM2Sim>): DragHandle[] => {
    const sim = state.sim;
    const view = sim.activeView;
    const panels = computeResponsiveTwoPanels(safe, true, true, { leftFrac: 0.52 });
    const handles: DragHandle[] = [];

    if (view === "schur") {
      const lp = panels.left;
      const cx = lp.x + lp.w * 0.5;
      const cy = lp.y + lp.h * 0.5;
      const scale = Math.min(lp.w, lp.h) * 0.16;
      const sliceY = cy - sim.x2Val * scale;
      const clampedSliceY = clamp(sliceY, lp.y + 35, lp.y + lp.h - 25);
      handles.push({
        id: "x2Handle",
        x: cx,
        y: clampedSliceY,
        radius: 12,
        label: "x2"
      });
    } else if (view === "student") {
      const lp = panels.left;
      const lcx = lp.x + lp.w * 0.1;
      const lcy = lp.y + lp.h * 0.75;
      const lscaleX = (lp.w - 40) / 14;
      const outX = lcx + (sim.xOut + 3) * lscaleX;
      const clampedOutX = clamp(outX, lp.x + 20, lp.x + lp.w - 20);
      handles.push({
        id: "outlierHandle",
        x: clampedOutX,
        y: lcy - 15,
        radius: 12,
        label: "Out"
      });
    }

    return handles;
  },
  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM2Sim) => {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { leftFrac: 0.52 });
    if (handleId === "x2Handle") {
      const lp = panels.left;
      const cy = lp.y + lp.h * 0.5;
      const scale = Math.min(lp.w, lp.h) * 0.16;
      const newX2 = (cy - ctx.y) / scale;
      sim.x2Val = clamp(newX2, -3.0, 3.0);
    } else if (handleId === "outlierHandle") {
      const lp = panels.left;
      const lcx = lp.x + lp.w * 0.1;
      const lscaleX = (lp.w - 40) / 14;
      const newOut = (ctx.x - lcx) / lscaleX - 3;
      sim.xOut = clamp(newOut, 0.0, 12.0);
    }
  }
};
