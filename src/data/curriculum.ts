import type { LabDefinition, PillarId } from "../types/lab";
import { SECTIONS } from "./pillars";
import { ALL_LABS } from "../labs/registry";

export interface LabCurriculumMeta {
  slug: string;
  pillarId: PillarId;
  trackIndex: 1 | 2 | 3;
  trackTitle: string;
  orderInPillar: number;
  isStartHere?: boolean;
  estimatedMinutes: number;
  coreInsight: string;
  motivatedBy?: { fromCode: string; bridge: string };
  prerequisites?: { code: string; slug: string; note?: string }[];
}

export interface PillarTrackGroup {
  trackIndex: 1 | 2 | 3;
  trackTitle: string;
  labs: LabDefinition[];
}

export const CURRICULUM_LIST: LabCurriculumMeta[] = [
  // =========================================================
  // Section 0: Foundations (12 labs)
  // =========================================================
  {
    slug: "conservation-projection",
    pillarId: "foundations",
    trackIndex: 1,
    trackTitle: "Conservation, PDEs & Symplectic Physics",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 7,
    coreInsight:
      "Real incompressible water never creates or destroys volume, yet unprojected simulation steps leak divergence until Leray pressure projection restores conservation."
  },
  {
    slug: "pde-archetypes-greens-solvers",
    pillarId: "foundations",
    trackIndex: 1,
    trackTitle: "Conservation, PDEs & Symplectic Physics",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "0.1",
      bridge: "Poisson projection needs fast elliptic solvers"
    },
    coreInsight:
      "Hyperbolic waves travel along characteristics, parabolic fields diffuse locally, and elliptic pressure couples everywhere at once."
  },
  {
    slug: "lagrangian-symplectic-equivariance",
    pillarId: "foundations",
    trackIndex: 1,
    trackTitle: "Conservation, PDEs & Symplectic Physics",
    orderInPillar: 3,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "0.4",
      bridge: "Evolving PDEs & mechanics without energy drift"
    },
    coreInsight:
      "Symplectic integrators and E(n)-equivariant forces preserve long-horizon energy and momentum where standard MLPs spiral outward."
  },
  {
    slug: "spectral-bias-fourier-features",
    pillarId: "foundations",
    trackIndex: 2,
    trackTitle: "Neural Representations, Transport & Guardrails",
    orderInPillar: 4,
    estimatedMinutes: 7,
    coreInsight:
      "Coordinate MLPs learn smooth low frequencies first, so random Fourier features are needed to resolve sharp shocks and fine edges."
  },
  {
    slug: "flow-matching-vs-mse",
    pillarId: "foundations",
    trackIndex: 2,
    trackTitle: "Neural Representations, Transport & Guardrails",
    orderInPillar: 5,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "0.6",
      bridge: "When futures bifurcate, MSE averages into obstacles"
    },
    prerequisites: [{ code: "M.1", slug: "bayes-decision-kl-divergence" }],
    coreInsight:
      "Mean-squared regression averages multi-modal trajectories straight into obstacles, whereas flow matching follows crisp conditional velocity paths."
  },
  {
    slug: "adjoints-and-conformal",
    pillarId: "foundations",
    trackIndex: 2,
    trackTitle: "Neural Representations, Transport & Guardrails",
    orderInPillar: 6,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "0.2",
      bridge: "Optimizing designs in O(1) solves & bounding OOD risk"
    },
    coreInsight:
      "Adjoint solves compute shape sensitivities across thousands of parameters in constant cost, while conformal calibration certifies error bounds."
  },
  {
    slug: "pinns-vs-diffphys-solver-in-loop",
    pillarId: "foundations",
    trackIndex: 2,
    trackTitle: "Neural Representations, Transport & Guardrails",
    orderInPillar: 7,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "0.3",
      bridge: "Soft PDE-residual penalties vs. exact unrolled differentiable solvers"
    },
    coreInsight:
      "Unrolled Solver-in-the-Loop correctors use exact reverse-mode VJPs to cure rollout drift and generalize across shifted waves where single-instance PINNs break."
  },
  {
    slug: "scale-invariant-half-inverse-gradients",
    pillarId: "foundations",
    trackIndex: 2,
    trackTitle: "Neural Representations, Transport & Guardrails",
    orderInPillar: 8,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "0.10",
      bridge: "Fixing stiff scale inversion inside differentiable physics training"
    },
    coreInsight:
      "Bayesian-damped SIP and truncated Half-Inverse Gradients balance first-order GD against Gauss-Newton without blowing up noisy singular modes."
  },
  {
    slug: "pid-lqr-mpc-mppi",
    pillarId: "foundations",
    trackIndex: 3,
    trackTitle: "Feedback Control, Imitation & GPU Systems",
    orderInPillar: 9,
    estimatedMinutes: 8,
    coreInsight:
      "Reactive PID fights current error, LQR optimizes quadratic linearized cost, and MPPI samples nonlinear rollouts around obstacles."
  },
  {
    slug: "bc-dagger-recap-grpo",
    pillarId: "foundations",
    trackIndex: 3,
    trackTitle: "Feedback Control, Imitation & GPU Systems",
    orderInPillar: 10,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "0.7",
      bridge: "Learning policies without compounding drift"
    },
    prerequisites: [
      { code: "L.7", slug: "rlhf-ppo-boltzmann-dpo-alignment" }
    ],
    coreInsight:
      "Pure behavior cloning compounds errors quadratically off-manifold until DAgger queries or advantage-weighted RL pull trajectories back."
  },
  {
    slug: "diffphys-control-vs-ppo-rl",
    pillarId: "foundations",
    trackIndex: 3,
    trackTitle: "Feedback Control, Imitation & GPU Systems",
    orderInPillar: 11,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "0.8",
      bridge: "Exact PDE adjoint control vs. black-box PPO policy gradients"
    },
    coreInsight:
      "Differentiable physics hands all actuators exact sensitivities in one backward pass, while sub-goals, SBPTT, or PPO stabilize chaotic horizons."
  },
  {
    slug: "gpu-roofline-kernels-aoti",
    pillarId: "foundations",
    trackIndex: 3,
    trackTitle: "Feedback Control, Imitation & GPU Systems",
    orderInPillar: 12,
    estimatedMinutes: 7,
    motivatedBy: {
      fromCode: "0.12",
      bridge: "Running 3D kernels & VLAs inside GPU memory walls"
    },
    coreInsight:
      "Most physics and attention kernels hit DRAM bandwidth ceilings long before peak FLOPs, making operator fusion and tiling decisive."
  },

  // =========================================================
  // ML Theory & Statistical Learning Foundations (4 labs)
  // =========================================================
  {
    slug: "bayes-decision-kl-divergence",
    pillarId: "ml_theory",
    trackIndex: 1,
    trackTitle: "Probabilistic Foundations & Model Selection",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 8,
    coreInsight:
      "Bayes decision theory balances expected classification risk with abstention zones, entropy quantifies surprise, and forward versus reverse KL capture moment matching versus mode seeking."
  },
  {
    slug: "gaussian-precision-exponential-family",
    pillarId: "ml_theory",
    trackIndex: 1,
    trackTitle: "Probabilistic Foundations & Model Selection",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "M.1",
      bridge: "Entropy and KL motivate Gaussian conditionals and exponential families"
    },
    prerequisites: [{ code: "M.1", slug: "bayes-decision-kl-divergence" }],
    coreInsight:
      "Gaussian precision matrices via Schur complements decouple marginal conditional updates, while exponential family natural parameters linearize conjugate updates."
  },
  {
    slug: "bias-variance-evidence-laplace",
    pillarId: "ml_theory",
    trackIndex: 1,
    trackTitle: "Probabilistic Foundations & Model Selection",
    orderInPillar: 3,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "M.2",
      bridge: "Gaussian conjugate posteriors unlock exact Bayesian model evidence and Laplace Hessians"
    },
    prerequisites: [
      { code: "M.2", slug: "gaussian-precision-exponential-family" },
      { code: "0.6", slug: "spectral-bias-fourier-features" }
    ],
    coreInsight:
      "The bias-variance tradeoff governs model capacity, and Laplace approximations around maximum a posteriori parameters compute exact Bayesian model evidence via parameter curvature."
  },
  {
    slug: "kernels-svm-duality-ard-gp",
    pillarId: "ml_theory",
    trackIndex: 2,
    trackTitle: "Kernels, Graphical Models & Approximate Inference",
    orderInPillar: 4,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "M.3",
      bridge: "Dualizing Bayesian basis regression yields Mercer kernels, ARD sparsity, and Gaussian Processes"
    },
    prerequisites: [{ code: "M.3", slug: "bias-variance-evidence-laplace" }],
    coreInsight:
      "Kernel duality enables infinite-dimensional feature spaces via Mercer kernels, support vector machines maximize margins through dual KKT sparsity, and Gaussian processes provide exact non-parametric posterior uncertainty."
  },
  {
    slug: "graphical-models-dsep-belief-prop",
    pillarId: "ml_theory",
    trackIndex: 2,
    trackTitle: "Kernels, Graphical Models & Approximate Inference",
    orderInPillar: 5,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "M.2",
      bridge: "Sparse Gaussian precision generalizes to conditional independence in graphical models"
    },
    prerequisites: [{ code: "M.2", slug: "gaussian-precision-exponential-family" }],
    coreInsight:
      "d-Separation characterizes conditional independence in directed graphs, while sum-product message passing computes exact marginals across tree-structured factor graphs without exponential search."
  },
  {
    slug: "em-variational-inference-ppca",
    pillarId: "ml_theory",
    trackIndex: 2,
    trackTitle: "Kernels, Graphical Models & Approximate Inference",
    orderInPillar: 6,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "M.5",
      bridge: "When latent variables are hidden or noisy across sensors, EM, PPCA, Factor Analysis, and FastICA recover structure"
    },
    prerequisites: [
      { code: "M.1", slug: "bayes-decision-kl-divergence" },
      { code: "M.2", slug: "gaussian-precision-exponential-family" },
      { code: "M.5", slug: "graphical-models-dsep-belief-prop" }
    ],
    coreInsight:
      "Expectation-Maximization ascends the marginal likelihood via soft latent responsibilities, PPCA shrinks isotropic subspaces while Factor Analysis handles heteroscedastic sensor noise, and FastICA separates non-Gaussian mixtures."
  },
  {
    slug: "mdn-bnn-bayes-by-backprop-ensembles",
    pillarId: "ml_theory",
    trackIndex: 3,
    trackTitle: "Deep Uncertainty & Representation Geometry",
    orderInPillar: 7,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "M.6",
      bridge: "Variational and ensemble ideas scale into deep networks for multimodal outputs and OOD uncertainty"
    },
    prerequisites: [
      { code: "M.3", slug: "bias-variance-evidence-laplace" },
      { code: "M.6", slug: "em-variational-inference-ppca" }
    ],
    coreInsight:
      "Mixture density networks resolve multivalued inverse mappings by parameterizing Gaussian mixture parameters, while deep ensembles and Bayes-by-Backprop separate aleatoric noise from epistemic OOD uncertainty."
  },
  {
    slug: "contrastive-infonce-adversarial-pgd",
    pillarId: "ml_theory",
    trackIndex: 3,
    trackTitle: "Deep Uncertainty & Representation Geometry",
    orderInPillar: 8,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "M.1",
      bridge: "Mutual information lower bounds shape self-supervised representations on the unit hypersphere"
    },
    prerequisites: [{ code: "M.1", slug: "bayes-decision-kl-divergence" }],
    coreInsight:
      "InfoNCE contrastive learning balances positive-pair alignment with hyperspherical uniformity, controlled directly by the softmax temperature parameter that emphasizes hard negatives."
  },
  {
    slug: "adversarial-geometry-fgsm-pgd-robustness",
    pillarId: "ml_theory",
    trackIndex: 3,
    trackTitle: "Deep Uncertainty & Representation Geometry",
    orderInPillar: 9,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "M.8",
      bridge: "Embedding geometry alone does not ensure input robustness against bounded worst-case perturbations"
    },
    prerequisites: [{ code: "M.8", slug: "contrastive-infonce-adversarial-pgd" }],
    coreInsight:
      "Single-step FGSM linearizes the loss surface and can overshoot curved boundaries, whereas multi-step projected gradient descent reliably finds worst-case perturbations inside the L-inf ball."
  },
  {
    slug: "variational-inference-ep-sparse-gp",
    pillarId: "ml_theory",
    trackIndex: 2,
    trackTitle: "Kernels, Graphical Models & Approximate Inference",
    orderInPillar: 10,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "M.6",
      bridge: "Intractable posteriors and O(N^3) Gaussian Processes motivate factorized VI, EP, inducing points, and Laplace GPC"
    },
    prerequisites: [
      { code: "M.4", slug: "kernels-svm-duality-ard-gp" },
      { code: "M.6", slug: "em-variational-inference-ppca" }
    ],
    coreInsight:
      "Mean-field VI minimizes exclusive KL divergence for mode-seeking approximations while EP minimizes inclusive KL for moment matching, and inducing points cut Gaussian Process inference from O(N^3) to O(N M^2)."
  },
  {
    slug: "mcmc-gibbs-hmc-ebm-langevin",
    pillarId: "gen_diffusion",
    trackIndex: 1,
    trackTitle: "Energy, Sampling & Continuous Generative Models",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 9,
    prerequisites: [
      { code: "M.1", slug: "bayes-decision-kl-divergence" },
      { code: "0.5", slug: "lagrangian-symplectic-equivariance" }
    ],
    coreInsight:
      "Metropolis-Hastings sampling and Hamiltonian dynamics with leapfrog integration explore unnormalized energy-based probability landscapes where partition functions remain intractable."
  },
  {
    slug: "vae-hierarchical-iwae-flow-priors",
    pillarId: "gen_diffusion",
    trackIndex: 1,
    trackTitle: "Energy, Sampling & Continuous Generative Models",
    orderInPillar: 2,
    motivatedBy: {
      fromCode: "D.1",
      bridge: "When MCMC mixes slowly in high dimensions, VAEs and exact-Jacobian flows offer fast amortized inference"
    },
    prerequisites: [
      { code: "M.6", slug: "em-variational-inference-ppca" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Variational autoencoders maximize amortization ELBO gaps, importance-weighted autoencoders tighten posterior bounds via multi-sample reweighting, and normalizing flows warp tractable base densities through triangular Jacobian determinants."
  },
  {
    slug: "score-sdes-probability-flow-cfg-dit",
    pillarId: "gen_diffusion",
    trackIndex: 1,
    trackTitle: "Energy, Sampling & Continuous Generative Models",
    orderInPillar: 3,
    motivatedBy: {
      fromCode: "D.2",
      bridge: "Continuous score SDEs and rectified flows overcome flow invertibility constraints for high-dimensional synthesis"
    },
    prerequisites: [
      { code: "D.1", slug: "mcmc-gibbs-hmc-ebm-langevin" },
      { code: "D.2", slug: "vae-hierarchical-iwae-flow-priors" },
      { code: "0.2", slug: "flow-matching-vs-mse" },
      { code: "G.4", slug: "neural-odes-adjoint-sindy-discovery" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Score-based stochastic differential equations denoise data across continuous noise schedules, probability flow ODEs deterministically transport noise to data, classifier-free guidance amplifies conditional prompt adherence, and diffusion transformers scale patch token processing."
  },
  {
    slug: "autoregressive-masked-discrete-diffusion",
    pillarId: "gen_diffusion",
    trackIndex: 2,
    trackTitle: "Discrete Generative & Combinatorial Sampling",
    orderInPillar: 4,
    motivatedBy: {
      fromCode: "D.3",
      bridge: "Extending continuous diffusion models into discrete token spaces for text and categorical sequences"
    },
    prerequisites: [
      { code: "D.3", slug: "score-sdes-probability-flow-cfg-dit" },
      { code: "M.1", slug: "bayes-decision-kl-divergence" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Autoregressive generation serializes token predictions while masked generative diffusion denoises multiple positions in parallel through absorbing state transitions."
  },
  {
    slug: "gumbel-softmax-subset-graph-sampling",
    pillarId: "gen_diffusion",
    trackIndex: 2,
    trackTitle: "Discrete Generative & Combinatorial Sampling",
    orderInPillar: 5,
    motivatedBy: {
      fromCode: "D.4",
      bridge: "Replacing discrete argmax bottlenecks with differentiable simplex relaxations and top-k subsets"
    },
    prerequisites: [
      { code: "M.1", slug: "bayes-decision-kl-divergence" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Gumbel-Softmax relaxations and continuous subset sampling enable backpropagation through discrete categorical choices and combinatorial subset selections."
  },
  {
    slug: "sinkhorn-birkhoff-ot-permutations",
    pillarId: "gen_diffusion",
    trackIndex: 2,
    trackTitle: "Discrete Generative & Combinatorial Sampling",
    orderInPillar: 6,
    motivatedBy: {
      fromCode: "D.5",
      bridge: "Balancing distribution transport matrices over Birkhoff polytopes via Sinkhorn-Knopp scaling"
    },
    prerequisites: [
      { code: "D.5", slug: "gumbel-softmax-subset-graph-sampling" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Sinkhorn-Knopp matrix scaling computes regularized optimal transport plans that converge to doubly stochastic permutation matrices on the Birkhoff polytope."
  },
  {
    slug: "discrete-graph-sampling-nri-interaction-discovery",
    pillarId: "gen_diffusion",
    trackIndex: 2,
    trackTitle: "Discrete Generative & Combinatorial Sampling",
    orderInPillar: 7,
    motivatedBy: {
      fromCode: "D.5",
      bridge: "Inferring hidden discrete interaction graphs directly from continuous particle trajectories"
    },
    prerequisites: [
      { code: "D.5", slug: "gumbel-softmax-subset-graph-sampling" },
      { code: "G.2", slug: "message-passing-gnn-spectral-oversmoothing" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Neural Relational Inference combines Gumbel-Softmax edge sampling with sparsity KL regularization to uncover latent physical interaction graphs from observed trajectories alone."
  },

  // =========================================================
  // Pillar F3: Geometric, Dynamical & Causal DL (Track 1: G.1..G.3)
  // =========================================================
  {
    slug: "group-convolutions-steerable-irreps",
    pillarId: "geom_dynamical",
    trackIndex: 1,
    trackTitle: "Symmetry, Graphs & Non-Euclidean Geometry",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 9,
    prerequisites: [
      { code: "0.5", slug: "lagrangian-symplectic-equivariance" }
    ],
    coreInsight:
      "Lifting convolutions turn discrete rotations into cyclic channel permutations, and steerable circular harmonics guarantee exact continuous rotation equivariance via 2x2 irreps."
  },
  {
    slug: "message-passing-gnn-spectral-oversmoothing",
    pillarId: "geom_dynamical",
    trackIndex: 1,
    trackTitle: "Symmetry, Graphs & Non-Euclidean Geometry",
    orderInPillar: 2,
    motivatedBy: {
      fromCode: "G.1",
      bridge: "Generalizing grid symmetries to arbitrary irregular graphs exposes spectral smoothing and 1-WL limits"
    },
    prerequisites: [
      { code: "M.2", slug: "gaussian-precision-exponential-family" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Deep message passing acts as Laplacian low-pass filtering that collapses Dirichlet energy unless mitigated by residuals or attention, and cannot surpass 1-WL color refinement."
  },
  {
    slug: "hyperbolic-poincare-lorentz-hierarchies",
    pillarId: "geom_dynamical",
    trackIndex: 1,
    trackTitle: "Symmetry, Graphs & Non-Euclidean Geometry",
    orderInPillar: 3,
    motivatedBy: {
      fromCode: "G.2",
      bridge: "Hierarchical tree graphs outgrow flat Euclidean volume and demand constant negative curvature"
    },
    prerequisites: [
      { code: "G.2", slug: "message-passing-gnn-spectral-oversmoothing" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Constant negative curvature on the Poincare disk and Lorentz hyperboloid expands volume exponentially so trees embed with much lower distortion than flat Euclidean space."
  },
  {
    slug: "neural-odes-adjoint-sindy-discovery",
    pillarId: "geom_dynamical",
    trackIndex: 2,
    trackTitle: "Continuous Dynamics & Causal Discovery",
    orderInPillar: 4,
    motivatedBy: {
      fromCode: "G.3",
      bridge: "Continuous-time differential flows and sparse governing-equation discovery"
    },
    prerequisites: [
      { code: "0.3", slug: "adjoints-and-conformal" },
      { code: "0.5", slug: "lagrangian-symplectic-equivariance" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Neural ODEs replace discrete residual layers with adaptive continuous integrators trained via O(1)-memory adjoints, while SINDy applies STLSQ thresholding to isolate compact governing laws."
  },
  {
    slug: "causal-scm-interventions-citris",
    pillarId: "geom_dynamical",
    trackIndex: 2,
    trackTitle: "Continuous Dynamics & Causal Discovery",
    orderInPillar: 5,
    motivatedBy: {
      fromCode: "G.4",
      bridge: "Separating true interventional mechanisms from observational confounding in temporal latents"
    },
    prerequisites: [
      { code: "M.5", slug: "graphical-models-dsep-belief-prop" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Pearl's do-operator severs incoming arrows to break backdoor confounding and Simpson sign reversal, while CITRIS exploits sparse temporal interventions to identify entangled latent causal factors."
  },

  // =========================================================
  // Pillar F4: RL & Sequential State Estimation (Track 1: R.1)
  // =========================================================
  {
    slug: "hmm-forward-backward-kalman-rts",
    pillarId: "rl_sequential",
    trackIndex: 1,
    trackTitle: "State-Space Filtering, RL & Meta-Learning",
    orderInPillar: 1,
    isStartHere: true,
    prerequisites: [
      { code: "M.2", slug: "gaussian-precision-exponential-family" },
      { code: "M.5", slug: "graphical-models-dsep-belief-prop" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Forward-backward alpha-beta message passing and Viterbi decoding solve discrete HMM chains exactly, while Kalman filtering and backward RTS smoothing generalize sequential inference to linear-Gaussian kinematics."
  },
  {
    slug: "mdp-bellman-td-gae-actor-critic",
    pillarId: "rl_sequential",
    trackIndex: 1,
    trackTitle: "State-Space Filtering, RL & Meta-Learning",
    orderInPillar: 2,
    motivatedBy: {
      fromCode: "R.1",
      bridge: "Extending passive state estimation into optimal sequential control under stochastic dynamics"
    },
    prerequisites: [
      { code: "R.1", slug: "hmm-forward-backward-kalman-rts" },
      { code: "0.7", slug: "pid-lqr-mpc-mppi" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Bellman optimality backups contract state values toward unique fixed points, while GAE(lambda) smoothly interpolates low-variance TD(0) bootstrapping with unbiased Monte Carlo returns."
  },
  {
    slug: "meta-learning-protonet-maml-bilevel",
    pillarId: "rl_sequential",
    trackIndex: 1,
    trackTitle: "State-Space Filtering, RL & Meta-Learning",
    orderInPillar: 3,
    motivatedBy: {
      fromCode: "R.2",
      bridge: "Adapting policies and classifiers rapidly to unseen tasks from only a handful of examples"
    },
    prerequisites: [
      { code: "R.2", slug: "mdp-bellman-td-gae-actor-critic" },
      { code: "M.3", slug: "bias-variance-evidence-laplace" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Prototypical Networks partition embedding spaces into centroid Voronoi cells for few-shot inference, while MAML optimizes initial weights through bilevel inner-outer updates for fast gradient adaptation."
  },
  {
    slug: "particle-filters-smc-multimodal-localization",
    pillarId: "rl_sequential",
    trackIndex: 1,
    trackTitle: "State-Space Filtering, RL & Meta-Learning",
    orderInPillar: 4,
    motivatedBy: {
      fromCode: "R.1",
      bridge: "Tracking multimodal hypotheses across symmetric landmarks where unimodal Kalman filters fail"
    },
    prerequisites: [
      { code: "R.1", slug: "hmm-forward-backward-kalman-rts" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Sequential Monte Carlo maintains competing state hypotheses via weighted particles, curing weight degeneracy with systematic resampling and motion roughening until symmetry breaks."
  },



  // =========================================================
  // Pillar 1: CFD & Neural Operators (12 labs: Pedagogical Order)
  // =========================================================
  {
    slug: "compressible-mach-yplus",
    pillarId: "pillar1",
    trackIndex: 1,
    trackTitle: "Compressible & Boundary-Layer Fluid Physics",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 8,
    coreInsight:
      "High-speed flows shift from elliptic to hyperbolic at Mach 1 while shrinking viscous wall layers down to sub-micron y+ scales."
  },
  {
    slug: "airfoil-cp-cf-separation",
    pillarId: "pillar1",
    trackIndex: 1,
    trackTitle: "Compressible & Boundary-Layer Fluid Physics",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.1",
      bridge: "Climbing into higher pressure peels the boundary layer into stall"
    },
    coreInsight:
      "An adverse pressure gradient slows near-wall fluid until skin friction drops to zero and the boundary layer separates into stall."
  },
  {
    slug: "turbomachinery-thermo-kpis",
    pillarId: "pillar1",
    trackIndex: 1,
    trackTitle: "Compressible & Boundary-Layer Fluid Physics",
    orderInPillar: 3,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.4",
      bridge: "Pushing pressure drop further chokes the throat & creates shock entropy"
    },
    coreInsight:
      "Once a nozzle throat reaches Mach 1, mass flow locks at its choked ceiling and excess pressure ratio dissipates across shock waves."
  },
  {
    slug: "fvm-fdm-lbm-discretization",
    pillarId: "pillar1",
    trackIndex: 2,
    trackTitle: "Numerical Discretization Walls",
    orderInPillar: 4,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.1",
      bridge: "Skewed FDMs leak mass & uniform 3D LBM hits the y+ VRAM wall"
    },
    coreInsight:
      "Finite volumes conserve fluxes on skewed stretched meshes where finite differences leak mass and uniform LBM grids overflow GPU memory."
  },
  {
    slug: "upwinding-shocks-flux-limiters",
    pillarId: "pillar1",
    trackIndex: 2,
    trackTitle: "Numerical Discretization Walls",
    orderInPillar: 5,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.5",
      bridge: "Linear 2nd-order schemes ring at shocks; TVD limiters tame them"
    },
    coreInsight:
      "Second-order linear advection rings violently across shocks, so TVD flux limiters blend back to upwind near steep gradients."
  },
  {
    slug: "turbulence-hierarchy-nut-loss",
    pillarId: "pillar1",
    trackIndex: 2,
    trackTitle: "Numerical Discretization Walls",
    orderInPillar: 6,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.4",
      bridge: "Eddy viscosity spans 8 orders of magnitude & stalls naive L2 loss"
    },
    coreInsight:
      "Turbulent eddy viscosity spans eight orders of magnitude from wall to wake, causing naive L2 losses to ignore near-wall drag."
  },
  {
    slug: "lagrangian-particles-cconv-dfsph",
    pillarId: "pillar1",
    trackIndex: 2,
    trackTitle: "Numerical Discretization Walls",
    orderInPillar: 7,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "1.6",
      bridge: "Free-surface splashes demand meshless particles & symmetric kernels"
    },
    coreInsight:
      "DFSPH prevents particle compression while antisymmetric Continuous Convolutions enforce Newton's 3rd law to eliminate phantom resting drift."
  },
  {
    slug: "neural-operators-mesh",
    pillarId: "pillar1",
    trackIndex: 3,
    trackTitle: "Mesh & Frontier Neural Operators",
    orderInPillar: 8,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.6",
      bridge: "FFT grids miss 20× stretched walls; slices & Green's kernels adapt"
    },
    prerequisites: [
      { code: "G.1", slug: "group-convolutions-steerable-irreps" },
      { code: "G.2", slug: "message-passing-gnn-spectral-oversmoothing" }
    ],
    coreInsight:
      "Physics-attention slice tokens and Green's basis operators resolve anisotropic boundary layers on arbitrary meshes without uniform FFT grids."
  },
  {
    slug: "frontier-3d-operators-erwin-abupt",
    pillarId: "pillar1",
    trackIndex: 3,
    trackTitle: "Mesh & Frontier Neural Operators",
    orderInPillar: 9,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.2",
      bridge: "Scaling Ball-Tree & anchor operators to 150M cells without CAD jitter"
    },
    coreInsight:
      "Hierarchical ball-tree attention and anchored surface-volume tokens scale 3D aerodynamic surrogates to 100M+ cells in linear time."
  },
  {
    slug: "generative-turbulence-pbfm",
    pillarId: "pillar1",
    trackIndex: 3,
    trackTitle: "Mesh & Frontier Neural Operators",
    orderInPillar: 10,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "1.8",
      bridge: "Recovering sharp k⁻⁵/³ eddies in 2 to 3 NFE via divergence-free PBFM"
    },
    prerequisites: [{ code: "D.3", slug: "score-sdes-probability-flow-cfg-dit" }],
    coreInsight:
      "Deterministic regression blurs turbulent eddies toward the mean, while physics-based flow matching restores sharp spectral cascades."
  },
  {
    slug: "diffusion-graph-nets-bifurcation-w2",
    pillarId: "pillar1",
    trackIndex: 3,
    trackTitle: "Mesh & Frontier Neural Operators",
    orderInPillar: 11,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "1.3",
      bridge: "Capturing bimodal wakes on unstructured meshes with joint W₂ accuracy"
    },
    prerequisites: [
      { code: "D.6", slug: "sinkhorn-birkhoff-ot-permutations" },
      { code: "G.2", slug: "message-passing-gnn-spectral-oversmoothing" }
    ],
    coreInsight:
      "Latent Diffusion and Flow-Matching Graph Nets preserve spatial wake coherence across Hopf bifurcations where independent node models fail joint W₂."
  },
  {
    slug: "autoregressive-stability-acdm-metrics",
    pillarId: "pillar1",
    trackIndex: 3,
    trackTitle: "Mesh & Frontier Neural Operators",
    orderInPillar: 12,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "1.12",
      bridge: "Long-horizon rollout stability, temporal coherence & non-RMSE metrics"
    },
    coreInsight:
      "Unrolled training, ACDM denoising, and velocity-advected tempoGAN stabilize wakes while LSiM and PSD expose the phase-shift RMSE paradox."
  },

  // =========================================================
  // Pillar 2: CAD & Inverse Design (6 labs)
  // =========================================================
  {
    slug: "brep-nurbs-winding",
    pillarId: "pillar2",
    trackIndex: 1,
    trackTitle: "Topological & Implicit Geometry",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 7,
    coreInsight:
      "Generalized winding numbers repair open or self-intersecting B-Rep shells into watertight domains ready for meshing."
  },
  {
    slug: "sdf-eikonal-levelset-simp",
    pillarId: "pillar2",
    trackIndex: 1,
    trackTitle: "Topological & Implicit Geometry",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "2.1",
      bridge: "Implicit CSG fillets break unit gradients & enable SIMP topology opt"
    },
    coreInsight:
      "Naive CSG min/max breaks the Eikonal |∇φ|=1 property near fillets, whereas smooth SDFs and SIMP filters grow clean load-bearing trusses."
  },
  {
    slug: "adversarial-jacobians-trmm",
    pillarId: "pillar2",
    trackIndex: 2,
    trackTitle: "Surrogate Gradients, BO & Agentic CAD",
    orderInPillar: 3,
    estimatedMinutes: 8,
    coreInsight:
      "Unconstrained gradient ascent exploits noisy surrogate peaks unless Sobolev training and conformal trust regions bound each design step."
  },
  {
    slug: "pareto-bayesian-opt-operators",
    pillarId: "pillar2",
    trackIndex: 2,
    trackTitle: "Surrogate Gradients, BO & Agentic CAD",
    orderInPillar: 4,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "2.2",
      bridge: "Navigating non-convex Pareto indents & active GP uncertainty"
    },
    prerequisites: [{ code: "M.4", slug: "kernels-svm-duality-ard-gp" }],
    coreInsight:
      "Scalar weighted sums skip non-convex Pareto indents that hypervolume-driven Bayesian optimization explores directly."
  },
  {
    slug: "probabilistic-inverse-flows-smdp",
    pillarId: "pillar2",
    trackIndex: 2,
    trackTitle: "Surrogate Gradients, BO & Agentic CAD",
    orderInPillar: 5,
    estimatedMinutes: 9,
    motivatedBy: {
      fromCode: "2.5",
      bridge: "Handling multimodal inverse ambiguity with exact flows & SMDP"
    },
    prerequisites: [{ code: "M.7", slug: "mdn-bnn-bayes-by-backprop-ensembles" }],
    coreInsight:
      "Bayesian UQ separates epistemic gaps from aleatoric noise, RealNVP computes exact log-det densities, and SMDP reverses bimodal physical decay."
  },
  {
    slug: "agentic-cad-grpo",
    pillarId: "pillar2",
    trackIndex: 2,
    trackTitle: "Surrogate Gradients, BO & Agentic CAD",
    orderInPillar: 6,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "2.6",
      bridge: "Closing the loop with OCCT + FEA-verified GRPO code agents"
    },
    prerequisites: [
      { code: "D.5", slug: "gumbel-softmax-subset-graph-sampling" },
      { code: "L.7", slug: "rlhf-ppo-boltzmann-dpo-alignment" },
      { code: "L.8", slug: "reasoning-rlvr-test-time-compute-adaptive-depth" }
    ],
    coreInsight:
      "Verifying generated CAD scripts against an OCCT kernel and FEA solver turns geometric synthesis into a reward-driven GRPO loop."
  },

  // =========================================================
  // Pillar 3: Contact & Crash (6 labs)
  // =========================================================
  {
    slug: "stress-mohr-poisson-locking",
    pillarId: "pillar3",
    trackIndex: 1,
    trackTitle: "Continuum Stress, Yield & Structural Collapse",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 7,
    coreInsight:
      "Mohr's circle exposes hidden shear planes, while near-incompressible materials lock low-order elements unless reduced integration is used."
  },
  {
    slug: "elastoplasticity-contact",
    pillarId: "pillar3",
    trackIndex: 1,
    trackTitle: "Continuum Stress, Yield & Structural Collapse",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "3.4",
      bridge: "Large rotations & permanent plastic denting under von Mises yield"
    },
    coreInsight:
      "Once deviatoric stress reaches the von Mises yield cylinder, radial return mapping converts excess elastic strain into permanent denting."
  },
  {
    slug: "shell-buckling-plastic-hinges",
    pillarId: "pillar3",
    trackIndex: 1,
    trackTitle: "Continuum Stress, Yield & Structural Collapse",
    orderInPillar: 3,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "3.1",
      bridge: "Thin shells buckle cubically & fold into plastic crush hinges"
    },
    coreInsight:
      "Thin-walled beams buckle at a critical load before folding into localized plastic hinges that absorb crash energy smoothly."
  },
  {
    slug: "time-integrators-contact-solvers",
    pillarId: "pillar3",
    trackIndex: 2,
    trackTitle: "Integrators, Differentiable Contact & Crash Models",
    orderInPillar: 4,
    estimatedMinutes: 8,
    coreInsight:
      "Explicit central differences hit tight CFL wave limits, while implicit Newton and XPBD trade step size for solver stiffness."
  },
  {
    slug: "contact-gradient-wall",
    pillarId: "pillar3",
    trackIndex: 2,
    trackTitle: "Integrators, Differentiable Contact & Crash Models",
    orderInPillar: 5,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "3.6",
      bridge: "Hard contact cliffs break autodiff; smoothing & KKT restore descent"
    },
    coreInsight:
      "Rigid complementarity gives zero gradients before impact and infinite spikes at contact unless smoothed penalties or implicit KKT derivatives are used."
  },
  {
    slug: "deformer-crashtral",
    pillarId: "pillar3",
    trackIndex: 2,
    trackTitle: "Integrators, Differentiable Contact & Crash Models",
    orderInPillar: 6,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "3.5",
      bridge: "Why GNNs cross shells & how DeFormer/Crashtral model full crashes"
    },
    prerequisites: [{ code: "G.2", slug: "message-passing-gnn-spectral-oversmoothing" }],
    coreInsight:
      "Local message-passing GNNs let colliding shells interpenetrate, whereas global contact-aware transformers preserve crush barriers in real time."
  },

  // =========================================================
  // Pillar 4: World Models & 3DGS (8 labs)
  // =========================================================
  {
    slug: "so3-quaternions-lie-algebra",
    pillarId: "pillar4",
    trackIndex: 1,
    trackTitle: "3D Rotations, Sensor Physics & SLAM",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 7,
    prerequisites: [{ code: "G.1", slug: "group-convolutions-steerable-irreps" }],
    coreInsight:
      "Euler angles lock into gimbal singularities that unit quaternions and Lie-algebra tangent updates avoid on SO(3)."
  },
  {
    slug: "se3-vio-drift",
    pillarId: "pillar4",
    trackIndex: 1,
    trackTitle: "3D Rotations, Sensor Physics & SLAM",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "4.4",
      bridge: "Tiny IMU biases explode quadratically during visual blackouts"
    },
    coreInsight:
      "Double-integrating a tiny accelerometer bias grows position error quadratically in time whenever camera tracking drops out."
  },
  {
    slug: "ekf-factor-graph-slam",
    pillarId: "pillar4",
    trackIndex: 1,
    trackTitle: "3D Rotations, Sensor Physics & SLAM",
    orderInPillar: 3,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "4.1",
      bridge: "Closing corridor drift with Joseph EKF & Huber pose graphs"
    },
    prerequisites: [
      { code: "M.2", slug: "gaussian-precision-exponential-family" },
      { code: "R.1", slug: "hmm-forward-backward-kalman-rts" }
    ],
    coreInsight:
      "Loop closures snap accumulated odometry drift back onto a globally consistent map when paired with robust Huber kernels."
  },
  {
    slug: "sensor-physics-sim-to-real",
    pillarId: "pillar4",
    trackIndex: 1,
    trackTitle: "3D Rotations, Sensor Physics & SLAM",
    orderInPillar: 4,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "4.5",
      bridge: "Rolling shutters, stereo z² noise & open-loop replay fool sim-to-real"
    },
    coreInsight:
      "Stereo depth uncertainty grows quadratically with range and rolling-shutter skew bends fast edges, breaking clean synthetic policies."
  },
  {
    slug: "scene-reps-tsdf-nerf-4dgs",
    pillarId: "pillar4",
    trackIndex: 2,
    trackTitle: "3D/4D Neural Scenes & Predictive World Models",
    orderInPillar: 5,
    estimatedMinutes: 7,
    prerequisites: [
      { code: "V.3", slug: "lidar-sparse-conv-bev-occupancy-fusion" }
    ],
    coreInsight:
      "TSDF volumes, NeRF rays, and 4D Gaussian splats trade memory footprint, view-dependent appearance, and deformable editing speed."
  },
  {
    slug: "gaussian-splatting-sim2",
    pillarId: "pillar4",
    trackIndex: 2,
    trackTitle: "3D/4D Neural Scenes & Predictive World Models",
    orderInPillar: 6,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "4.6",
      bridge: "Coupling photorealistic 3DGS splats to rigid-body contact physics"
    },
    prerequisites: [
      { code: "V.1", slug: "detr-set-prediction-dinov2-open-vocab" },
      { code: "V.3", slug: "lidar-sparse-conv-bev-occupancy-fusion" }
    ],
    coreInsight:
      "Binding anisotropic 3D Gaussian covariances to physical rigid bodies and particles keeps photorealistic renders synchronized with contact."
  },
  {
    slug: "world-models-jepa-mpc",
    pillarId: "pillar4",
    trackIndex: 2,
    trackTitle: "3D/4D Neural Scenes & Predictive World Models",
    orderInPillar: 7,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "4.2",
      bridge: "Planning in V-JEPA latent space without wasting bits on pixel noise"
    },
    prerequisites: [
      { code: "M.6", slug: "em-variational-inference-ppca" },
      { code: "M.8", slug: "contrastive-infonce-adversarial-pgd" },
      { code: "G.4", slug: "neural-odes-adjoint-sindy-discovery" }
    ],
    coreInsight:
      "Predicting abstract visual representations lets JEPA world models plan goal-reaching MPC trajectories without wasting capacity on pixel clutter."
  },
  {
    slug: "genie-lam-cosmos-jepa-internals",
    pillarId: "pillar4",
    trackIndex: 2,
    trackTitle: "3D/4D Neural Scenes & Predictive World Models",
    orderInPillar: 8,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "4.3",
      bridge: "How Genie discovers latent actions & VICReg prevents collapse"
    },
    prerequisites: [
      { code: "D.4", slug: "autoregressive-masked-discrete-diffusion" },
      { code: "G.5", slug: "causal-scm-interventions-citris" },
      { code: "L.4", slug: "subquadratic-ssm-mamba-deltanet-ttt" }
    ],
    coreInsight:
      "Latent action quantization extracts controllable verbs from unlabeled video while variance-covariance penalties prevent representation collapse."
  },

  // =========================================================
  // Pillar 5: VLM, VLA & WAM (7 labs)
  // =========================================================
  {
    slug: "manipulator-dynamics-dls-ik",
    pillarId: "pillar5",
    trackIndex: 1,
    trackTitle: "Physical Manipulation, Contact & Tactile Sensing",
    orderInPillar: 1,
    isStartHere: true,
    estimatedMinutes: 7,
    coreInsight:
      "Near kinematic singularities, damped least-squares regularizes the Jacobian inverse so joint velocities stay bounded."
  },
  {
    slug: "impedance-peg-in-hole",
    pillarId: "pillar5",
    trackIndex: 1,
    trackTitle: "Physical Manipulation, Contact & Tactile Sensing",
    orderInPillar: 2,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "5.4",
      bridge: "Why stiff position VLAs jam on chamfers & compliance slides cleanly"
    },
    coreInsight:
      "Stiff position control jams violently on slight alignment errors, whereas soft lateral impedance guides a peg smoothly down the chamfer."
  },
  {
    slug: "tactile-visuotactile-slip",
    pillarId: "pillar5",
    trackIndex: 1,
    trackTitle: "Physical Manipulation, Contact & Tactile Sensing",
    orderInPillar: 3,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "5.1",
      bridge: "Catching annular micro-slip optically before current leaves stiction"
    },
    coreInsight:
      "Visuotactile elastomers detect peripheral micro-slip inside the contact ring seconds before bulk sliding shows up in motor current."
  },
  {
    slug: "act-diffusion-policy-lineage",
    pillarId: "pillar5",
    trackIndex: 2,
    trackTitle: "VLM/Flow Policies, World-Action & Edge Determinism",
    orderInPillar: 4,
    estimatedMinutes: 8,
    prerequisites: [{ code: "D.3", slug: "score-sdes-probability-flow-cfg-dit" }],
    coreInsight:
      "Action chunking smooths jittery frame-by-frame control, and diffusion or flow heads capture multi-modal grasp strategies."
  },
  {
    slug: "vlm-to-flow-vla-rtc",
    pillarId: "pillar5",
    trackIndex: 2,
    trackTitle: "VLM/Flow Policies, World-Action & Edge Determinism",
    orderInPillar: 5,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "5.6",
      bridge: "Prefix-LM tokenization, RTC inpainting & VLA-FAIL/RECAP"
    },
    prerequisites: [
      { code: "D.3", slug: "score-sdes-probability-flow-cfg-dit" },
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "L.9", slug: "multimodal-vlm-rag-agents-sae-interpretability" },
      { code: "V.1", slug: "detr-set-prediction-dinov2-open-vocab" },
      { code: "V.2", slug: "potts-mask-sam-temporal-memory" }
    ],
    coreInsight:
      "Asynchronous real-time chunking inpaints smooth action continuations across VLM inference latency without freezing the robot arm."
  },
  {
    slug: "vla-world-model-synthesis",
    pillarId: "pillar5",
    trackIndex: 2,
    trackTitle: "VLM/Flow Policies, World-Action & Edge Determinism",
    orderInPillar: 6,
    estimatedMinutes: 8,
    motivatedBy: {
      fromCode: "5.2",
      bridge: "Unifying reactive VLAs with predictive world-model shooting & RL"
    },
    prerequisites: [
      { code: "G.5", slug: "causal-scm-interventions-citris" },
      { code: "L.8", slug: "reasoning-rlvr-test-time-compute-adaptive-depth" },
      { code: "L.9", slug: "multimodal-vlm-rag-agents-sae-interpretability" },
      { code: "V.3", slug: "lidar-sparse-conv-bev-occupancy-fusion" },
      { code: "V.4", slug: "generative-perception-active-eig-world-eval" }
    ],
    coreInsight:
      "Pairing fast reactive VLA chunks with forward world-model rollouts catches impending failures before physical contact occurs."
  },
  {
    slug: "edge-split-compute-determinism",
    pillarId: "pillar5",
    trackIndex: 2,
    trackTitle: "VLM/Flow Policies, World-Action & Edge Determinism",
    orderInPillar: 7,
    estimatedMinutes: 7,
    motivatedBy: {
      fromCode: "5.2",
      bridge: "Fitting VLAs inside Jetson DRAM walls & surviving 200 ms dropouts"
    },
    prerequisites: [
      { code: "L.6", slug: "llm-serving-paged-kv-speculative-peft-ptq" },
      { code: "V.4", slug: "generative-perception-active-eig-world-eval" }
    ],
    coreInsight:
      "Splitting semantic VLM planning off-board from an onboard quantized flow head survives 200 ms network dropouts safely."
  },

  // =========================================================
  // Pillar 6: LLMs & Foundation Models (Track 1: L.1..L.2)
  // =========================================================
  {
    slug: "transformer-attention-rope-gqa-modern-decoder",
    pillarId: "pillar6_llm",
    trackIndex: 1,
    trackTitle: "Modern Decoder & Scaling Laws",
    orderInPillar: 1,
    isStartHere: true,
    prerequisites: [
      { code: "M.1", slug: "bayes-decision-kl-divergence" },
      { code: "0.9", slug: "gpu-roofline-kernels-aoti" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "1/sqrt(d_k) scaling prevents softmax saturation, RoPE preserves relative-offset dot products via 2D rotations, and GQA shares KV heads across query groups to slash inference cache memory."
  },
  {
    slug: "chinchilla-scaling-laws-mup-emergence",
    pillarId: "pillar6_llm",
    trackIndex: 1,
    trackTitle: "Modern Decoder & Scaling Laws",
    orderInPillar: 2,
    motivatedBy: {
      fromCode: "L.1",
      bridge: "Allocating fixed training FLOPs between decoder parameters and data tokens while keeping LR stable across width"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "M.3", slug: "bias-variance-evidence-laplace" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Chinchilla isoFLOP frontiers balance model parameters and training tokens evenly, muP stabilizes feature updates across width for zero-shot LR transfer, and nonlinear metrics turn smooth loss decay into sharp emergence."
  },
  {
    slug: "distributed-5d-parallelism-zero-fsdp",
    pillarId: "pillar6_llm",
    trackIndex: 2,
    trackTitle: "Parallel Systems & Subquadratic Architectures",
    orderInPillar: 3,
    motivatedBy: {
      fromCode: "L.2",
      bridge: "Scaling compute-optimal models beyond single-GPU HBM limits across multi-node clusters"
    },
    prerequisites: [
      { code: "0.9", slug: "gpu-roofline-kernels-aoti" },
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "ZeRO/FSDP eliminates duplicate optimizer, gradient, and parameter bytes across DP ranks while 1F1B pipelining shrinks idle bubbles to (p-1)/(m+p-1)."
  },
  {
    slug: "subquadratic-ssm-mamba-deltanet-ttt",
    pillarId: "pillar6_llm",
    trackIndex: 2,
    trackTitle: "Parallel Systems & Subquadratic Architectures",
    orderInPillar: 4,
    motivatedBy: {
      fromCode: "L.3",
      bridge: "Escaping quadratic attention FLOPs and growing KV caches with constant-state recurrent layers"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "R.1", slug: "hmm-forward-backward-kalman-rts" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Input-selective ZOH gating lets Mamba latch salient tokens past distractors, while DeltaNet subtracts stale key projections to prevent associative crosstalk."
  },
  {
    slug: "sparse-moe-routing-hybrids",
    pillarId: "pillar6_llm",
    trackIndex: 2,
    trackTitle: "Parallel Systems & Subquadratic Architectures",
    orderInPillar: 5,
    motivatedBy: {
      fromCode: "L.4",
      bridge: "Decoupling total parameter capacity from active per-token FLOPs via sparse expert routing"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "D.5", slug: "gumbel-softmax-subset-graph-sampling" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Switch load-balancing losses prevent routing collapse onto popular experts while capacity factors bound hardware buffer overflows."
  },
  {
    slug: "llm-serving-paged-kv-speculative-peft-ptq",
    pillarId: "pillar6_llm",
    trackIndex: 2,
    trackTitle: "Parallel Systems & Subquadratic Architectures",
    orderInPillar: 6,
    motivatedBy: {
      fromCode: "L.5",
      bridge: "Serving massive models cheaply under memory-bandwidth-bound autoregressive decode"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "L.3", slug: "distributed-5d-parallelism-zero-fsdp" },
      { code: "0.9", slug: "gpu-roofline-kernels-aoti" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Roofline arithmetic intensity separates memory-bound decode from compute-bound prefill, PagedAttention removes KV fragmentation, and speculative decoding amortizes target reads across verified drafts."
  },
  {
    slug: "rlhf-ppo-boltzmann-dpo-alignment",
    pillarId: "pillar6_llm",
    trackIndex: 3,
    trackTitle: "Alignment, Reasoning & Multimodal Interpretability",
    orderInPillar: 7,
    motivatedBy: {
      fromCode: "L.6",
      bridge: "Aligning served models to human preferences without proxy reward hacking"
    },
    prerequisites: [
      { code: "M.1", slug: "bayes-decision-kl-divergence" },
      { code: "R.2", slug: "mdp-bellman-td-gae-actor-critic" },
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "KL-regularized RLHF has a closed-form Boltzmann optimum; DPO cancels its partition function directly into pairwise preference loss while KL anchoring curbs Goodhart hacking."
  },
  {
    slug: "reasoning-rlvr-test-time-compute-adaptive-depth",
    pillarId: "pillar6_llm",
    trackIndex: 3,
    trackTitle: "Alignment, Reasoning & Multimodal Interpretability",
    orderInPillar: 8,
    motivatedBy: {
      fromCode: "L.7",
      bridge: "Scaling verifiable reasoning via test-time search, critic-free GRPO, and recurrent depth"
    },
    prerequisites: [
      { code: "L.7", slug: "rlhf-ppo-boltzmann-dpo-alignment" },
      { code: "L.2", slug: "chinchilla-scaling-laws-mup-emergence" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Step-level PRM tree search beats noisy Best-of-N under matched FLOPs, GRPO drops the critic via group normalization, and contractive loops halt when residuals drop below epsilon."
  },
  {
    slug: "multimodal-vlm-rag-agents-sae-interpretability",
    pillarId: "pillar6_llm",
    trackIndex: 3,
    trackTitle: "Alignment, Reasoning & Multimodal Interpretability",
    orderInPillar: 9,
    motivatedBy: {
      fromCode: "L.8",
      bridge: "Connecting visual patches, external retrieval, verified agent loops, and sparse features"
    },
    prerequisites: [
      { code: "M.8", slug: "contrastive-infonce-adversarial-pgd" },
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" }
    ],
    estimatedMinutes: 11,
    coreInsight:
      "ViT patch token cost scales quadratically with image resolution, RAG distractors dilute attention beyond optimal top-k, and tool verification tames p^H agent horizon decay."
  },
  {
    slug: "peft-lora-qlora-quantization-model-merging",
    pillarId: "pillar6_llm",
    trackIndex: 2,
    trackTitle: "Parallel Systems & Subquadratic Architectures",
    orderInPillar: 10,
    motivatedBy: {
      fromCode: "L.6",
      bridge: "Compressing weights and adapting 70B models on a single GPU without outlier distortion"
    },
    prerequisites: [
      { code: "L.6", slug: "llm-serving-paged-kv-speculative-peft-ptq" },
      { code: "L.3", slug: "distributed-5d-parallelism-zero-fsdp" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "AWQ protects outlier weight channels in INT4/NF4, LoRA/DoRA/QLoRA and GaLore slash fine-tuning memory, and TIES resolves sign conflicts when merging multi-task adapters."
  },
  {
    slug: "superposition-sparse-autoencoders-mechanistic-interp",
    pillarId: "pillar6_llm",
    trackIndex: 3,
    trackTitle: "Alignment, Reasoning & Multimodal Interpretability",
    orderInPillar: 11,
    motivatedBy: {
      fromCode: "L.9",
      bridge: "Decomposing polysemantic residual-stream neurons into monosemantic sparse features"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "L.9", slug: "multimodal-vlm-rag-agents-sae-interpretability" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Sparse networks pack more features than neurons via nearly orthogonal superposition, and overcomplete L1 Sparse Autoencoders untangle them while balancing shrinkage against dead units."
  },
  {
    slug: "tokenization-bpe-long-context-yarn-data-collapse",
    pillarId: "pillar6_llm",
    trackIndex: 1,
    trackTitle: "Modern Decoder & Scaling Laws",
    orderInPillar: 12,
    motivatedBy: {
      fromCode: "L.1",
      bridge: "Subword vocabulary fertility, long-context RoPE extrapolation, MLA KV compression, and synthetic data collapse"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "L.2", slug: "chinchilla-scaling-laws-mup-emergence" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "BPE trades vocabulary size for sequence fertility, YaRN and Attention Sinks stabilize long-context attention, MLA compresses KV caches into low-rank latents, and real data anchors prevent model collapse."
  },
  {
    slug: "in-context-learning-induction-heads-fim-code",
    pillarId: "pillar6_llm",
    trackIndex: 3,
    trackTitle: "Alignment, Reasoning & Multimodal Interpretability",
    orderInPillar: 13,
    motivatedBy: {
      fromCode: "L.11",
      bridge: "Tracing two-layer induction circuits behind few-shot learning and rearranging causal spans for Fill-in-the-Middle code"
    },
    prerequisites: [
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "L.11", slug: "superposition-sparse-autoencoders-mechanistic-interp" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Two-layer previous-token plus induction heads phase-transition into few-shot pattern copying, while PSM Fill-in-the-Middle unlocks suffix-aware code completion under strict causal masking."
  },

  // =========================================================
  // Pillar 7: Spatial Computer Vision & Perception (V.1..V.4)
  // =========================================================
  {
    slug: "detr-set-prediction-dinov2-open-vocab",
    pillarId: "pillar7_cv",
    trackIndex: 1,
    trackTitle: "Spatial Perception & Open-Vocabulary Backbones",
    orderInPillar: 1,
    isStartHere: true,
    prerequisites: [
      { code: "M.8", slug: "contrastive-infonce-adversarial-pgd" },
      { code: "D.6", slug: "sinkhorn-birkhoff-ot-permutations" },
      { code: "L.1", slug: "transformer-attention-rope-gqa-modern-decoder" },
      { code: "L.9", slug: "multimodal-vlm-rag-agents-sae-interpretability" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "DETR replaces heuristic NMS with exact 1-to-1 Hungarian query matching, DINOv2 centering prevents self-distillation collapse, and CLIP cosine similarity grounds open text prompts on patch grids."
  },
  {
    slug: "potts-mask-sam-temporal-memory",
    pillarId: "pillar7_cv",
    trackIndex: 1,
    trackTitle: "Spatial Perception & Open-Vocabulary Backbones",
    orderInPillar: 2,
    motivatedBy: {
      fromCode: "V.1",
      bridge: "Refining box detections into crisp edge-preserving masks and tracking them across occlusions"
    },
    prerequisites: [
      { code: "M.5", slug: "graphical-models-dsep-belief-prop" },
      { code: "V.1", slug: "detr-set-prediction-dinov2-open-vocab" }
    ],
    estimatedMinutes: 9,
    coreInsight:
      "Bilateral Potts energy clears speckles without blurring edges, negative SAM clicks collapse nested mask ambiguity, and streaming keyframe memory recovers objects after occlusion."
  },
  {
    slug: "lidar-sparse-conv-bev-occupancy-fusion",
    pillarId: "pillar7_cv",
    trackIndex: 2,
    trackTitle: "3D Geometry, Occupancy & World-Model Evaluation",
    orderInPillar: 3,
    motivatedBy: {
      fromCode: "V.2",
      bridge: "Lifting 2D masks and semantics into metrically accurate 3D occupancy grids"
    },
    prerequisites: [
      { code: "V.1", slug: "detr-set-prediction-dinov2-open-vocab" },
      { code: "4.1", slug: "se3-vio-drift" },
      { code: "4.4", slug: "so3-quaternions-lie-algebra" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Lift-Splat-Shoot unprojects rays weighted by depth uncertainty, LiDAR fusion eliminates radial smear, and submanifold sparse 3D convs skip empty air."
  },
  {
    slug: "generative-perception-active-eig-world-eval",
    pillarId: "pillar7_cv",
    trackIndex: 2,
    trackTitle: "3D Geometry, Occupancy & World-Model Evaluation",
    orderInPillar: 4,
    motivatedBy: {
      fromCode: "V.3",
      bridge: "Selecting next-best viewpoints over occupancy beliefs and evaluating world models rigorously"
    },
    prerequisites: [
      { code: "D.3", slug: "score-sdes-probability-flow-cfg-dit" },
      { code: "V.3", slug: "lidar-sparse-conv-bev-occupancy-fusion" },
      { code: "4.3", slug: "world-models-jepa-mpc" },
      { code: "4.8", slug: "sensor-physics-sim-to-real" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Ray-cast EIG directs cameras around occluders, diffusion depth ensembles spike at step edges, and paired bootstrap CIs expose open-loop vs closed-loop rank reversal."
  },
  {
    slug: "epipolar-geometry-optical-flow-monocular-depth-pointmaps",
    pillarId: "pillar7_cv",
    trackIndex: 3,
    trackTitle: "Multi-View Geometry, Point Clouds & Weakly-Supervised 3D",
    orderInPillar: 5,
    motivatedBy: {
      fromCode: "V.4",
      bridge: "Recovering 3D geometry and dense motion from stereo epipolar lines, optical flow, monocular SSI depth, and uncalibrated DUSt3R pointmaps"
    },
    prerequisites: [
      { code: "4.4", slug: "so3-quaternions-lie-algebra" },
      { code: "V.4", slug: "generative-perception-active-eig-world-eval" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Stereo uncertainty explodes as baseline shrinks, corners break the 1D optical-flow aperture trap, SSI losses resolve monocular scale-shift ambiguity, and DUSt3R regresses shared-frame 3D pointmaps directly."
  },
  {
    slug: "pointnet-deep-sets-weakly-supervised-3d-masks",
    pillarId: "pillar7_cv",
    trackIndex: 3,
    trackTitle: "Multi-View Geometry, Point Clouds & Weakly-Supervised 3D",
    orderInPillar: 6,
    motivatedBy: {
      fromCode: "V.3",
      bridge: "Processing unordered 3D point clouds symmetrically, replacing quantized BEV anchors with CenterPoint keypoints, and learning masks from box labels"
    },
    prerequisites: [
      { code: "V.3", slug: "lidar-sparse-conv-bev-occupancy-fusion" }
    ],
    estimatedMinutes: 10,
    coreInsight:
      "Symmetric max-pooling makes PointNet invariant to point permutations via a critical skeleton, CenterPoint predicts continuous yaw from BEV peaks, and BoxInst extracts crisp masks from box projections plus color affinity."
  }
];

export const CURRICULUM_BY_SLUG: Record<string, LabCurriculumMeta> =
  Object.fromEntries(CURRICULUM_LIST.map((m) => [m.slug, m]));

const SECTION_ORDER: Record<PillarId, number> = Object.fromEntries(
  SECTIONS.map((s, idx) => [s.id, idx])
) as Record<PillarId, number>;

export function getOrderedPillarLabs(
  pillarId: PillarId,
  labs: LabDefinition[]
): LabDefinition[] {
  return labs
    .filter((l) => l.pillarId === pillarId)
    .sort((a, b) => {
      const ma = CURRICULUM_BY_SLUG[a.slug];
      const mb = CURRICULUM_BY_SLUG[b.slug];
      const oa = ma ? ma.orderInPillar : Number.MAX_SAFE_INTEGER;
      const ob = mb ? mb.orderInPillar : Number.MAX_SAFE_INTEGER;
      if (oa !== ob) return oa - ob;
      return a.code.localeCompare(b.code);
    });
}

export function getOrderedAllLabs(labs: LabDefinition[]): LabDefinition[] {
  return [...labs].sort((a, b) => {
    const sa = SECTION_ORDER[a.pillarId] ?? 99;
    const sb = SECTION_ORDER[b.pillarId] ?? 99;
    if (sa !== sb) return sa - sb;
    const ma = CURRICULUM_BY_SLUG[a.slug];
    const mb = CURRICULUM_BY_SLUG[b.slug];
    const oa = ma ? ma.orderInPillar : Number.MAX_SAFE_INTEGER;
    const ob = mb ? mb.orderInPillar : Number.MAX_SAFE_INTEGER;
    if (oa !== ob) return oa - ob;
    return a.code.localeCompare(b.code);
  });
}

export function getPillarTracks(
  pillarId: PillarId,
  labs: LabDefinition[]
): PillarTrackGroup[] {
  const ordered = getOrderedPillarLabs(pillarId, labs);
  const groups = new Map<1 | 2 | 3, PillarTrackGroup>();

  for (const lab of ordered) {
    const meta = CURRICULUM_BY_SLUG[lab.slug];
    const trackIndex: 1 | 2 | 3 = meta?.trackIndex ?? 1;
    const trackTitle = meta?.trackTitle ?? "Core Labs";
    let g = groups.get(trackIndex);
    if (!g) {
      g = { trackIndex, trackTitle, labs: [] };
      groups.set(trackIndex, g);
    }
    g.labs.push(lab);
  }

  return Array.from(groups.values()).sort((a, b) => a.trackIndex - b.trackIndex);
}

export function getInformsLabCodes(code: string): { code: string; slug: string }[] {
  const map = new Map<string, { code: string; slug: string }>();
  for (const lab of ALL_LABS) {
    const meta = CURRICULUM_BY_SLUG[lab.slug];
    if (!meta) continue;
    let matches = false;
    if (meta.motivatedBy?.fromCode === code) {
      matches = true;
    }
    if (meta.prerequisites) {
      if (meta.prerequisites.some((p) => p.code === code)) {
        matches = true;
      }
    }
    if (matches) {
      map.set(lab.code, { code: lab.code, slug: lab.slug });
    }
  }
  return Array.from(map.values()).sort((a, b) => a.code.localeCompare(b.code));
}
