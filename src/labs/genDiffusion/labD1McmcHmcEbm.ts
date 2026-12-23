import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow
} from "../../components/canvasPrimitives";
import {
  computeImportanceSampling,
  computeMhGibbsHmc2D,
  computeEbmContrastiveDivergence,
  type ImportanceSamplingResult,
  type MhGibbsHmcResult,
  type EbmCdResult
} from "../../sim/genDiffusionCore";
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

export interface LabD1Sim {
  view: "is" | "mcmc" | "ebm";
  proposalScale: number;
  dim: number;
  method: "mh" | "gibbs" | "hmc";
  stepSize: number;
  leapfrogL: number;
  corrRho: number;
  cdSteps: number;
  lrSteps: number;
  animTime: number;
}

export const labD1McmcHmcEbm: LabDefinition<LabD1Sim> = {
  slug: "mcmc-gibbs-hmc-ebm-langevin",
  code: "D.1",
  pillarId: "gen_diffusion",
  title: "MCMC, Hamiltonian Monte Carlo & Energy-Based Models",
  shortTitle: "MCMC, HMC & EBM",
  subtitle: "Explore high-dimensional importance sampling collapse, MCMC chain dynamics on curved valleys, and contrastive divergence learning for energy-based models.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "hmc-ebm",
  controlsSummary: "Compare importance sampling degeneracy in high dimensions, Metropolis vs Gibbs vs Symplectic HMC on curved banana distributions, and 1D EBM contrastive divergence training.",
  landmarkPapers: ["bishop2006prml", "neal2011hmc", "lippe2025uvadlc"],

  defaultParams: {
    view: "is",
    proposalScale: 1.4,
    dim: 10,
    method: "hmc",
    stepSize: 0.08,
    leapfrogL: 10,
    corrRho: 0.65,
    cdSteps: 8,
    lrSteps: 12
  },

  initSim: (params: LabParams): LabD1Sim => ({
    view: (params.view as "is" | "mcmc" | "ebm") || "is",
    proposalScale: Number(params.proposalScale ?? 1.4),
    dim: Number(params.dim ?? 10),
    method: (params.method as "mh" | "gibbs" | "hmc") || "hmc",
    stepSize: Number(params.stepSize ?? 0.08),
    leapfrogL: Number(params.leapfrogL ?? 10),
    corrRho: Number(params.corrRho ?? 0.65),
    cdSteps: Number(params.cdSteps ?? 8),
    lrSteps: Number(params.lrSteps ?? 12),
    animTime: 0
  }),

  resetSim: (sim: LabD1Sim, params: LabParams) => {
    sim.view = (params.view as "is" | "mcmc" | "ebm") || "is";
    sim.proposalScale = Number(params.proposalScale ?? 1.4);
    sim.dim = Number(params.dim ?? 10);
    sim.method = (params.method as "mh" | "gibbs" | "hmc") || "hmc";
    sim.stepSize = Number(params.stepSize ?? 0.08);
    sim.leapfrogL = Number(params.leapfrogL ?? 10);
    sim.corrRho = Number(params.corrRho ?? 0.65);
    sim.cdSteps = Number(params.cdSteps ?? 8);
    sim.lrSteps = Number(params.lrSteps ?? 12);
    sim.animTime = 0;
  },

  stepSim: (sim: LabD1Sim, dt: number) => {
    sim.animTime += dt;
  },

  presets: [
    {
      id: "is-collapse",
      label: "High-Dim IS Collapse",
      description: "Observe exponential effective sample size collapse as dimensionality grows to 20.",
      params: { view: "is", proposalScale: 1.6, dim: 16 }
    },
    {
      id: "hmc-banana",
      label: "Symplectic HMC on Banana",
      description: "Traverse difficult curved valley geometry with high acceptance and low autocorrelation.",
      params: { view: "mcmc", method: "hmc", stepSize: 0.09, leapfrogL: 12, corrRho: 0.75 }
    },
    {
      id: "mh-random-walk",
      label: "Metropolis Random Walk",
      description: "Witness high rejection and slow diffusion when proposal scale is mismatched.",
      params: { view: "mcmc", method: "mh", stepSize: 0.04, leapfrogL: 5, corrRho: 0.5 }
    },
    {
      id: "ebm-cd",
      label: "EBM Contrastive Divergence",
      description: "Shape unnormalized energy function to match data distribution via Langevin particles.",
      params: { view: "ebm", cdSteps: 10, lrSteps: 18 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { label: "Importance Samp", value: "is" },
        { label: "MCMC & HMC", value: "mcmc" },
        { label: "EBM Divergence", value: "ebm" }
      ]
    },
    {
      kind: "slider",
      key: "proposalScale",
      label: "Proposal Scale s",
      min: 0.5,
      max: 2.6,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "is"
    },
    {
      kind: "slider",
      key: "dim",
      label: "Dimension d",
      min: 1,
      max: 20,
      step: 1,
      visibleWhen: (p: LabParams) => p.view === "is"
    },
    {
      kind: "segment",
      key: "method",
      label: "Sampler Method",
      options: [
        { label: "MH", value: "mh" },
        { label: "Gibbs", value: "gibbs" },
        { label: "HMC", value: "hmc" }
      ],
      visibleWhen: (p: LabParams) => p.view === "mcmc"
    },
    {
      kind: "slider",
      key: "stepSize",
      label: "Step Size eps",
      min: 0.01,
      max: 0.18,
      step: 0.01,
      visibleWhen: (p: LabParams) => p.view === "mcmc"
    },
    {
      kind: "slider",
      key: "leapfrogL",
      label: "Leapfrog Steps L",
      min: 1,
      max: 20,
      step: 1,
      visibleWhen: (p: LabParams) => p.view === "mcmc"
    },
    {
      kind: "slider",
      key: "corrRho",
      label: "Valley Curvature Rho",
      min: 0.1,
      max: 0.85,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "mcmc"
    },
    {
      kind: "slider",
      key: "cdSteps",
      label: "CD Langevin Steps",
      min: 5,
      max: 12,
      step: 1,
      visibleWhen: (p: LabParams) => p.view === "ebm"
    },
    {
      kind: "slider",
      key: "lrSteps",
      label: "Learning Iterations",
      min: 1,
      max: 25,
      step: 1,
      visibleWhen: (p: LabParams) => p.view === "ebm"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "High Dimensions",
      title: "Estimating Curved Valley Areas",
      body: "Estimating the area or integral of a curved valley in high-dimensional probability spaces is notoriously difficult. On screen right now, our Importance Sampling view demonstrates how weight degeneracy ruins naïve Monte Carlo estimators as dimension grows.",
      callout: "See [Lab M.1](#lab=bayes-decision-kl-divergence) for foundational KL divergence properties.",
      presetPatch: { view: "is", proposalScale: 1.4, dim: 10 }
    },
    {
      id: "intro-2",
      kicker: "Markov Chains",
      title: "From Importance Weights to Chains",
      body: "When direct sampling fails, we construct Markov chains whose stationary distribution matches our target. But standard random-walk Metropolis proposals crawl through narrow, winding valleys.",
      callout: "Markov chain mixing rates dictate sample efficiency.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.08 }
    },
    {
      id: "intro-3",
      kicker: "Symplectic HMC",
      title: "Hamiltonian Dynamics & Leapfrog",
      body: "By augmenting position with auxiliary momentum and simulating Hamiltonian flows using leapfrog integrators, Symplectic HMC leaps across complex energy landscapes with remarkable efficiency.",
      callout: "Compare with [Lab 0.5](#lab=lagrangian-symplectic-equivariance) for symplectic integrator invariants.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.08, leapfrogL: 10 }
    },
    {
      id: "intro-4",
      kicker: "Energy-Based Models",
      title: "Unnormalized Boltzmann Densities",
      body: "Energy-based models parameterize probability densities via unnormalized Boltzmann distributions: $p_\\theta(x) = \\frac{1}{Z_\\theta} e^{-E_\\theta(x)}$. Computing the partition function $Z_\\theta$ requires integrating over all states and is intractable.",
      callout: "Partition function normalization spans all possible states.",
      presetPatch: { view: "ebm", cdSteps: 8, lrSteps: 12 }
    },
    {
      id: "intro-5",
      kicker: "Contrastive Divergence",
      title: "Langevin Particles & CD Training",
      body: "We train EBMs using Contrastive Divergence, pulling down energy on true training data while pushing up energy on negative particles generated via Langevin MCMC dynamics.",
      callout: "Short-run MCMC approximates the intractable model gradient.",
      presetPatch: { view: "ebm", cdSteps: 12, lrSteps: 18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Importance Sampling Collapse",
      body: "In the left panel, the curve plots analytical effective sample size ratio across dimensions 1 to 20 for the current proposal width $s$. In the right panel, each bar displays one normalized sample weight. Even a mild variance mismatch concentrates almost all mass onto a single draw.",
      tryPrompt: "Adjust proposal scale and dimension to observe ESS collapse.",
      presetPatch: { view: "is", proposalScale: 1.6, dim: 12 },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "ESS Collapse",
          title: "High-Dimensional Volume Shells",
          body: "As dimensionality increases, probability mass concentrates in thin spherical shells where proposal distributions mismatch target variance.",
          callout: "Watch effective sample size drop rapidly."
        }
      ],
      visibleControls: ["view", "proposalScale", "dim"],
      visibleLayers: ["is-curve", "weights-bar"],
      focusHandles: ["proposalScale"],
      takeaway: "Effective sample size drops exponentially as dimension increases away from optimal proposal scale.",
      whyExplanation: "In high dimensions, the volume of spherical shells concentrates far from the mode. If the proposal variance does not precisely match the target covariance, a single weight dominates and ESS collapses to 1.",
      goal: {
        prompt: "Reduce proposal scale or dimension until ESS ratio exceeds 50%",
        check: (sim: LabD1Sim) => {
          const res = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
          return res.analyticalEssRatio > 0.5;
        },
        progressText: (sim: LabD1Sim) => `Current ESS Ratio: ${(computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim }).analyticalEssRatio * 100).toFixed(1)}%`
      },
      formalization: {
        label: "Effective Sample Size Formula",
        formula: "ESS = \\frac{1}{\\sum (w^{(l)})^2}, \\quad w^{(l)} \\propto \\frac{p(z^{(l)})}{q(z^{(l)})}",
        note: "Measures relative weight variance.",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "What happens to the Effective Sample Size (ESS) ratio as dimension d increases from 1 to 20 with fixed proposal scale?",
        options: [
          "It remains constant near 1.0",
          "It collapses exponentially toward zero due to weight degeneracy",
          "It increases linearly with dimension",
          "It oscillates sinusoidally without trend"
        ],
        correctIndex: 1,
        explanation: "Weight variance explodes exponentially in high dimensions when proposal and target distributions mismatch."
      }
    },
    {
      id: "step-2",
      title: "MCMC & Symplectic HMC on Curved Valleys",
      body: "The left panel renders the 2D curved banana target density with the sampled Markov chain path overlaid in amber and the latest leapfrog momentum trajectory in green. The right panel summarizes acceptance rate, lag-1 autocorrelation, and mean Hamiltonian error across the chain.",
      tryPrompt: "Switch sampler method between MH, Gibbs, and HMC.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.14, leapfrogL: 10, corrRho: 0.78 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Curved Valleys",
          title: "Navigating Ravines with Gradients",
          body: "Standard random-walk proposals crawl inefficiently in narrow valleys. Gradient-guided HMC leaps across complex geometry.",
          callout: "Notice the leapfrog momentum arc highlight."
        }
      ],
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["density-grid", "mcmc-path", "leapfrog-arc"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "HMC exploits gradient vector fields to navigate curved corridors with high acceptance and low autocorrelation.",
      whyExplanation: "Metropolis random walks get trapped in narrow ravines. Gibbs sampling struggles when variables are highly correlated. HMC simulates Hamiltonian vector fields to maintain momentum along contours.",
      goal: {
        prompt: "Switch to HMC and achieve acceptance rate above 70%",
        check: (sim: LabD1Sim) => {
          if (sim.method !== "hmc") return false;
          const res = computeMhGibbsHmc2D({ method: sim.method, steps: 100, stepSize: sim.stepSize, leapfrogL: sim.leapfrogL, corrRho: sim.corrRho });
          return res.acceptanceRate > 0.7;
        },
        progressText: (sim: LabD1Sim) => {
          const res = computeMhGibbsHmc2D({ method: sim.method, steps: 100, stepSize: sim.stepSize, leapfrogL: sim.leapfrogL, corrRho: sim.corrRho });
          return `Acceptance: ${(res.acceptanceRate * 100).toFixed(1)}%`;
        }
      },
      formalization: {
        label: "Hamiltonian Equations of Motion",
        formula: "H(q, p) = U(q) + \\frac{1}{2} p^T M^{-1} p, \\quad \\frac{dq}{dt} = \\frac{\\partial H}{\\partial p}, \\quad \\frac{dp}{dt} = -\\frac{\\partial H}{\\partial q}",
        note: "Phase space volume preservation.",
        citations: ["neal2011hmc"]
      },
      microCheck: {
        question: "Why does Symplectic HMC vastly outperform Metropolis random walk on curved valleys?",
        options: [
          "It uses random uniform jumps across the entire domain",
          "It leverages gradient vector fields to propose distant states along energy contours with high acceptance",
          "It completely avoids computing potential energy",
          "It requires zero tuning of step size or trajectory length"
        ],
        correctIndex: 1,
        explanation: "HMC uses analytical gradients to follow Hamiltonian trajectories along contours of constant energy."
      }
    },
    {
      id: "step-3",
      title: "Tuning Step Size and Trajectory Length",
      body: "Here the valley curvature is steepened and the leapfrog step size $\\epsilon$ is pushed up so numerical energy drift becomes visible. Compare the acceptance bar and mean Hamiltonian error in the right panel while dragging $\\epsilon$ down to stabilize the symplectic trajectory.",
      tryPrompt: "Tune leapfrog steps and step size to minimize Hamiltonian error.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.18, leapfrogL: 18, corrRho: 0.85 },
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["mcmc-metrics"],
      focusHandles: ["leapfrogL"],
      takeaway: "Too large a step size causes energy drift and rejection; too small a step size wastes compute on random walks.",
      whyExplanation: "Symplectic integrators preserve volume in phase space and bound energy error over long trajectories. Tuning step size epsilon and trajectory length L is critical for optimal sampling efficiency.",
      goal: {
        prompt: "Lower step size eps below 0.12 and keep mean Hamiltonian error below 0.15",
        check: (sim: LabD1Sim) => {
          const res = computeMhGibbsHmc2D({ method: sim.method, steps: 100, stepSize: sim.stepSize, leapfrogL: sim.leapfrogL, corrRho: sim.corrRho });
          return sim.stepSize < 0.12 && res.meanHamiltonianError < 0.15;
        },
        progressText: (sim: LabD1Sim) => {
          const res = computeMhGibbsHmc2D({ method: sim.method, steps: 100, stepSize: sim.stepSize, leapfrogL: sim.leapfrogL, corrRho: sim.corrRho });
          return `Ham Error: ${res.meanHamiltonianError.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Symplectic Energy Conservation",
        formula: "\\Delta H = H(q(T), p(T)) - H(q(0), p(0)) \\approx 0",
        note: "Bounded energy drift over leapfrog steps.",
        citations: ["neal2011hmc", "bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Energy-Based Models & Contrastive Divergence",
      body: "The left panel plots the bimodal true data density in blue, the learned Boltzmann density $p_\\theta(x)$ in purple, and amber tick marks showing Langevin negative particles. The right panel tracks discrete KL divergence across gradient iterations as Contrastive Divergence shapes the energy wells.",
      tryPrompt: "Increase CD steps and learning iterations to minimize KL divergence.",
      presetPatch: { view: "ebm", cdSteps: 8, lrSteps: 12 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Contrastive Divergence",
          title: "Shaping Unnormalized Energies",
          body: "Training EBMs requires balancing data likelihood against model particle generation via Langevin dynamics.",
          callout: "Watch KL divergence decay over iterations."
        }
      ],
      visibleControls: ["view", "cdSteps", "lrSteps"],
      visibleLayers: ["ebm-density", "energy-curve", "negative-particles", "kl-history"],
      focusHandles: ["cdSteps", "lrSteps"],
      takeaway: "Contrastive divergence minimizes KL divergence by lowering data energy and raising model particle energy.",
      whyExplanation: "Training EBMs requires gradients of the log partition function, which are intractable. Contrastive divergence approximates this by running short Langevin chains initialized at data points.",
      goal: {
        prompt: "Reduce final KL divergence below 0.2",
        check: (sim: LabD1Sim) => {
          const res = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
          return res.finalKl < 0.2;
        },
        progressText: (sim: LabD1Sim) => {
          const res = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
          return `Final KL: ${res.finalKl.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Contrastive Divergence Gradient",
        formula: "\\nabla_\\theta \\log p_\\theta(x) = - \\mathbb{E}_{p_{data}}[\\nabla_\\theta E_\\theta(x)] + \\mathbb{E}_{p_{model}}[\\nabla_\\theta E_\\theta(x)]",
        note: "Data energy down, model particle energy up.",
        citations: ["lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the role of negative particles in Energy-Based Model Contrastive Divergence training?",
        options: [
          "They act as numerical noise to destabilize training",
          "They represent samples from the current model distribution whose energy is pushed up by the gradient update",
          "They replace the true data distribution entirely",
          "They calculate the exact analytical partition function Z"
        ],
        correctIndex: 1,
        explanation: "Negative particles sample the model distribution so their energies can be increased by gradient descent."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Importance Sampling Collapse",
      kicker: "High Dimensions",
      question: "Why does Importance Sampling suffer severe variance explosion in high dimensions (d > 10)?",
      options: [
        "Proposal distributions sample too few points overall",
        "The volume of high-dimensional space concentrates in thin spherical shells where proposal and target densities mismatch exponentially",
        "Computers lack floating-point precision for 10 dimensions",
        "Importance weights are always uniformly distributed"
      ],
      correctIndex: 1,
      hint: "Think about spherical shell volume concentration.",
      explanation: "Exponential volume concentration in high dimensions causes importance weight variance to explode."
    },
    {
      id: "quiz-2",
      title: "Hamiltonian Dynamics",
      kicker: "Auxiliary Momentum",
      question: "How does Hamiltonian Monte Carlo utilize auxiliary momentum variables?",
      options: [
        "To introduce stochastic noise into deterministic trajectories",
        "To transform the difficult position-space sampling problem into phase-space simulation along conservative vector fields",
        "To replace the target energy function with a linear approximation",
        "To eliminate the need for gradient computations"
      ],
      correctIndex: 1,
      hint: "Momentum introduces vector fields in phase space.",
      explanation: "Momentum transforms sampling into simulating Hamiltonian phase-space trajectories."
    },
    {
      id: "quiz-3",
      title: "Metropolis Rejection",
      kicker: "Proposal Scale",
      question: "In Metropolis-Hastings sampling, what causes low acceptance rates?",
      options: [
        "Proposing steps that land in regions of much lower target probability",
        "Using a step size that is excessively small",
        "Running the chain for too many iterations",
        "Computing acceptance ratios in log space"
      ],
      correctIndex: 0,
      hint: "Acceptance depends on the ratio of target densities at proposed versus current states.",
      explanation: "Proposals landing in low probability density regions are frequently rejected by the Metropolis test."
    },
    {
      id: "quiz-4",
      title: "Partition Function",
      kicker: "Intractability",
      question: "What is the primary computational bottleneck in maximum likelihood training of Energy-Based Models?",
      options: [
        "Evaluating the unnormalized energy function E(x)",
        "Computing the gradient of energy with respect to parameters",
        "Estimating the intractable partition function Z over all possible states",
        "Generating initial data samples"
      ],
      correctIndex: 2,
      hint: "Summing or integrating over all possible configurations is combinatorial.",
      explanation: "The partition function Z requires integrating over the entire data space, which is intractable."
    },
    {
      id: "quiz-5",
      title: "Contrastive Divergence",
      kicker: "CD-k Approximation",
      question: "How does Contrastive Divergence (CD-k) bypass the intractable partition function gradient?",
      options: [
        "By setting Z equal to 1.0 permanently",
        "By initializing short-run Langevin MCMC chains at data points and running k steps to sample from the model distribution",
        "By replacing the exponential family with a Gaussian assumption",
        "By using importance sampling with uniform weights"
      ],
      correctIndex: 1,
      hint: "Short Markov chains initialized at data points.",
      explanation: "CD-k runs short Langevin chains starting from data to approximate model expectation without computing Z."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Bishop PRML Chapter 11: Sampling Methods",
      category: "theory",
      markdown: "Comprehensive treatment of basic sampling algorithms, importance sampling, Markov chain Monte Carlo, Metropolis-Hastings, Gibbs sampling, and simulated annealing.",
      formula: "p(z) = \\frac{1}{Z_p} \\tilde{p}(z)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-2",
      title: "Neal (2011): MCMC Using Hamiltonian Dynamics",
      category: "theory",
      markdown: "The definitive reference on Hamiltonian Monte Carlo and leapfrog symplectic integrators for exploring complex probability distributions.",
      formula: "H(q, p) = U(q) + K(p)",
      citations: ["neal2011hmc"]
    },
    {
      id: "dd-3",
      title: "UvA Deep Learning Course: Energy-Based Models & Diffusion",
      category: "architecture",
      markdown: "Modern deep learning perspective connecting energy-based models, score matching, Langevin dynamics, and diffusion generative models.",
      formula: "p_\\theta(x) = \\frac{1}{Z_\\theta} e^{-E_\\theta(x)}",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHud: (sim: LabD1Sim, params: LabParams, stepIndex: number, time: number): HudMetric[] => {
    if (sim.view === "is") {
      const isRes = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
      return [
        { label: "View", value: "Importance Sampling", tone: "blue" },
        { label: "Dim", value: `${sim.dim}`, tone: "ink" },
        { label: "Scale s", value: sim.proposalScale.toFixed(2), tone: "orange" },
        { label: "ESS Ratio", value: `${(isRes.analyticalEssRatio * 100).toFixed(1)}%`, tone: "green" }
      ];
    } else if (sim.view === "mcmc") {
      const simRes = computeMhGibbsHmc2D({ method: sim.method, steps: 100, stepSize: sim.stepSize, leapfrogL: sim.leapfrogL, corrRho: sim.corrRho });
      return [
        { label: "Method", value: sim.method.toUpperCase(), tone: "purple" },
        { label: "Acceptance", value: `${(simRes.acceptanceRate * 100).toFixed(1)}%`, tone: "green" },
        { label: "Autocorr", value: simRes.lag1Autocorr.toFixed(2), tone: "blue" },
        { label: "Ham Error", value: simRes.meanHamiltonianError.toFixed(3), tone: "orange" }
      ];
    } else {
      const ebmRes = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
      return [
        { label: "View", value: "EBM Divergence", tone: "purple" },
        { label: "CD Steps", value: `${sim.cdSteps}`, tone: "blue" },
        { label: "Iterations", value: `${sim.lrSteps}`, tone: "ink" },
        { label: "Final KL", value: ebmRes.finalKl.toFixed(3), tone: "green" }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD1Sim>): DragHandle[] => {
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const hy = panels.left.y + panels.left.h - 26;
    if (sim.view === "is") {
      return [
        {
          id: "proposalScale",
          x: panels.left.x + panels.left.w * 0.5,
          y: hy,
          radius: 11,
          label: `Scale s: ${sim.proposalScale.toFixed(2)}`
        }
      ];
    } else if (sim.view === "mcmc") {
      return [
        {
          id: "stepSize",
          x: panels.left.x + panels.left.w * 0.3,
          y: hy,
          radius: 11,
          label: `eps: ${sim.stepSize.toFixed(2)}`
        },
        {
          id: "leapfrogL",
          x: panels.left.x + panels.left.w * 0.72,
          y: hy,
          radius: 11,
          label: `L: ${sim.leapfrogL}`
        }
      ];
    } else {
      return [
        {
          id: "cdSteps",
          x: panels.left.x + panels.left.w * 0.5,
          y: hy,
          radius: 11,
          label: `CD k: ${sim.cdSteps}`
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD1Sim) => {
    const dx = pointer.dx;
    if (handleId === "proposalScale") {
      sim.proposalScale = clamp(sim.proposalScale + dx * 0.004, 0.5, 2.6);
    } else if (handleId === "stepSize") {
      sim.stepSize = clamp(sim.stepSize + dx * 0.0008, 0.01, 0.18);
    } else if (handleId === "leapfrogL") {
      sim.leapfrogL = Math.round(clamp(sim.leapfrogL + dx * 0.08, 1, 20));
    } else if (handleId === "cdSteps") {
      sim.cdSteps = Math.round(clamp(sim.cdSteps + dx * 0.06, 5, 12));
    }
  },

  Inspector: ({ sim, params, setParam }: LabInspectorProps<LabD1Sim>) => {
    const activeView = sim.view;
    const isRes = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
    const mcmcRes = computeMhGibbsHmc2D({
      method: sim.method,
      steps: 100,
      stepSize: sim.stepSize,
      leapfrogL: sim.leapfrogL,
      corrRho: sim.corrRho
    });
    const ebmRes = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px", fontSize: "12px" } },
      React.createElement(
        "div",
        { style: { fontWeight: 600, color: PALETTE.ink } },
        activeView === "is"
          ? `Importance Sampling (d=${sim.dim})`
          : activeView === "mcmc"
            ? `Sampler: ${sim.method.toUpperCase()}`
            : `EBM Contrastive Divergence (k=${sim.cdSteps})`
      ),
      React.createElement(
        "div",
        { style: { color: PALETTE.sub } },
        activeView === "is"
          ? `Analytical ESS: ${(isRes.analyticalEssRatio * 100).toFixed(1)}% (s=${sim.proposalScale.toFixed(2)})`
          : activeView === "mcmc"
            ? `Accept: ${(mcmcRes.acceptanceRate * 100).toFixed(1)}% | Autocorr: ${mcmcRes.lag1Autocorr.toFixed(2)} | dH: ${mcmcRes.meanHamiltonianError.toFixed(3)}`
            : `Final KL: ${ebmRes.finalKl.toFixed(3)} after ${sim.lrSteps} iterations`
      ),
      React.createElement(
        "button",
        {
          onClick: () =>
            setParam(
              "view",
              String(params.view ?? "is") === "is"
                ? "mcmc"
                : String(params.view ?? "is") === "mcmc"
                  ? "ebm"
                  : "is"
            ),
          style: {
            padding: "6px 10px",
            borderRadius: "6px",
            border: `1px solid ${PALETTE.line}`,
            background: PALETTE.soft,
            color: PALETTE.ink,
            cursor: "pointer",
            fontWeight: 600,
            fontSize: "11px"
          }
        },
        "Cycle View (IS / MCMC / EBM)"
      )
    );
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD1Sim>) => {
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Analysis View", undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Metrics & Details", undefined, PALETTE.purple);

    if (sim.view === "is") {
      renderImportanceSamplingView(ctx, left, right, sim);
    } else if (sim.view === "mcmc") {
      renderMcmcHmcView(ctx, left, right, sim);
    } else {
      renderEbmView(ctx, left, right, sim);
    }

    const handles = labD1McmcHmcEbm.getHandles ? labD1McmcHmcEbm.getHandles(safe, state) : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: state.hoveredHandle === h.id, active: state.activeHandle === h.id });
    }
  }
};

function renderImportanceSamplingView(ctx: CanvasRenderingContext2D, left: SafeRect, right: SafeRect, sim: LabD1Sim) {
  ctx.save();
  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 14px sans-serif";
  ctx.fillText("Importance Sampling ESS Collapse", left.x + 16, left.y + 24);

  const isRes = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });

  const plotX = left.x + 40;
  const plotY = left.y + 50;
  const plotW = left.w - 80;
  const plotH = left.h - 80;

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  ctx.strokeStyle = PALETTE.soft;
  for (let d = 1; d <= 20; d += 4) {
    const x = plotX + ((d - 1) / 19) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, plotY);
    ctx.lineTo(x, plotY + plotH);
    ctx.stroke();
  }

  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let d = 1; d <= 20; d++) {
    const res = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: d });
    const x = plotX + ((d - 1) / 19) * plotW;
    const y = plotY + plotH * (1 - clamp(res.analyticalEssRatio, 0, 1));
    if (d === 1) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  const curX = plotX + ((sim.dim - 1) / 19) * plotW;
  const curY = plotY + plotH * (1 - clamp(isRes.analyticalEssRatio, 0, 1));
  ctx.fillStyle = PALETTE.green;
  ctx.beginPath();
  ctx.arc(curX, curY, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = PALETTE.sub;
  ctx.font = "11px sans-serif";
  ctx.fillText(`Dim: ${sim.dim}, ESS Ratio: ${(isRes.analyticalEssRatio * 100).toFixed(1)}%`, left.x + 16, left.y + left.h - 12);

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 14px sans-serif";
  ctx.fillText("Normalized Weights Degeneracy", right.x + 16, right.y + 24);

  const barX = right.x + 30;
  const barY = right.y + 50;
  const barW = right.w - 60;
  const barH = right.h - 80;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(barX, barY, barW, barH);

  const weights = isRes.normalizedWeights.slice(0, 24);
  const nW = weights.length;
  const colW = barW / nW;
  const maxW = Math.max(...weights, 0.05);

  for (let i = 0; i < nW; i++) {
    const wVal = weights[i];
    const hRatio = clamp(wVal / maxW, 0, 1);
    const h = hRatio * (barH - 20);
    const x = barX + i * colW + 2;
    const y = barY + barH - h;

    ctx.fillStyle = i === 0 ? PALETTE.amber : PALETTE.blue;
    ctx.fillRect(x, y, Math.max(2, colW - 4), h);
  }

  ctx.fillStyle = PALETTE.sub;
  ctx.font = "11px sans-serif";
  ctx.fillText(`ESS: ${isRes.ess.toFixed(1)} / 120`, right.x + 16, right.y + right.h - 12);

  ctx.restore();
}

function renderMcmcHmcView(ctx: CanvasRenderingContext2D, left: SafeRect, right: SafeRect, sim: LabD1Sim) {
  ctx.save();
  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 14px sans-serif";
  ctx.fillText(`MCMC & HMC on Banana (${sim.method.toUpperCase()})`, left.x + 16, left.y + 24);

  const simRes = computeMhGibbsHmc2D({
    method: sim.method,
    steps: 150,
    stepSize: sim.stepSize,
    leapfrogL: sim.leapfrogL,
    corrRho: sim.corrRho
  });

  const gridX = left.x + 30;
  const gridY = left.y + 50;
  const gridW = left.w - 60;
  const gridH = left.h - 70;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(gridX, gridY, gridW, gridH);

  const cellW = gridW / 25;
  const cellH = gridH / 25;
  simRes.densityGrid.forEach((cell) => {
    const cx = gridX + ((cell.x + 3.5) / 7.0) * gridW;
    const cy = gridY + gridH - ((cell.y + 2.5) / 7.0) * gridH;
    const alpha = clamp(cell.density * 0.8, 0.05, 0.85);
    ctx.fillStyle = `rgba(42, 120, 214, ${alpha})`;
    ctx.fillRect(cx - cellW * 0.5, cy - cellH * 0.5, cellW + 0.5, cellH + 0.5);
  });

  if (simRes.path.length > 1) {
    ctx.strokeStyle = PALETTE.amber;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    simRes.path.forEach((pt, idx: number) => {
      const px = gridX + ((pt[0] + 3.5) / 7.0) * gridW;
      const py = gridY + gridH - ((pt[1] + 2.5) / 7.0) * gridH;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  if (sim.method === "hmc" && simRes.lastLeapfrogArc.length > 1) {
    ctx.strokeStyle = PALETTE.green;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    simRes.lastLeapfrogArc.forEach((pt, idx: number) => {
      const px = gridX + ((pt[0] + 3.5) / 7.0) * gridW;
      const py = gridY + gridH - ((pt[1] + 2.5) / 7.0) * gridH;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 14px sans-serif";
  ctx.fillText("Sampler Performance Metrics", right.x + 16, right.y + 24);

  const mX = right.x + 30;
  const mY = right.y + 50;
  const mW = right.w - 60;
  const mH = right.h - 70;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(mX, mY, mW, mH);

  const metrics = [
    { label: "Acceptance Rate", val: simRes.acceptanceRate, max: 1.0, col: PALETTE.green, fmt: `${(simRes.acceptanceRate * 100).toFixed(1)}%` },
    { label: "Lag-1 Autocorr", val: simRes.lag1Autocorr, max: 1.0, col: PALETTE.blue, fmt: simRes.lag1Autocorr.toFixed(2) },
    { label: "Mean Ham Error", val: clamp(simRes.meanHamiltonianError, 0, 1), max: 1.0, col: PALETTE.purple, fmt: simRes.meanHamiltonianError.toFixed(3) }
  ];

  const slotH = mH / 3;
  metrics.forEach((m, i) => {
    const sy = mY + i * slotH + 20;
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "12px sans-serif";
    ctx.fillText(`${m.label}: ${m.fmt}`, mX + 20, sy);

    const barW_ = mW - 40;
    const fillW = barW_ * clamp(m.val / m.max, 0, 1);
    ctx.fillStyle = PALETTE.soft;
    ctx.fillRect(mX + 20, sy + 8, barW_, 16);
    ctx.fillStyle = m.col;
    ctx.fillRect(mX + 20, sy + 8, fillW, 16);
  });

  ctx.restore();
}

function renderEbmView(ctx: CanvasRenderingContext2D, left: SafeRect, right: SafeRect, sim: LabD1Sim) {
  ctx.save();
  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 14px sans-serif";
  ctx.fillText("1D EBM Contrastive Divergence", left.x + 16, left.y + 24);

  const ebmRes = computeEbmContrastiveDivergence({
    cdSteps: sim.cdSteps,
    lrSteps: sim.lrSteps,
    langevinStep: 0.12
  });

  const plotX = left.x + 30;
  const plotY = left.y + 50;
  const plotW = left.w - 60;
  const plotH = left.h - 70;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  const nGrid = ebmRes.trueDensity.length;
  const dx = plotW / (nGrid - 1);

  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ebmRes.trueDensity.forEach((val, i) => {
    const px = plotX + i * dx;
    const py = plotY + plotH - val * plotH * 0.8;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ebmRes.boltzmannDensity.forEach((val, i) => {
    const px = plotX + i * dx;
    const py = plotY + plotH - val * plotH * 0.8;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.fillStyle = PALETTE.amber;
  ebmRes.negativeParticles.forEach((p) => {
    const px = plotX + ((p + 3.0) / 6.0) * plotW;
    ctx.fillRect(px - 2, plotY + plotH - 15, 4, 12);
  });

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 14px sans-serif";
  ctx.fillText(`KL Divergence Reduction (Final: ${ebmRes.finalKl.toFixed(3)})`, right.x + 16, right.y + 24);

  const klX = right.x + 30;
  const klY = right.y + 50;
  const klW = right.w - 60;
  const klH = right.h - 70;

  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(klX, klY, klW, klH);

  const klHist = ebmRes.klHistory;
  const maxKl = Math.max(...klHist, 1.0);
  const kDx = klW / Math.max(1, klHist.length - 1);

  ctx.strokeStyle = PALETTE.green;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  klHist.forEach((kl, i) => {
    const px = klX + i * kDx;
    const py = klY + klH - (kl / maxKl) * (klH - 20);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.restore();
}
