# Master Two-Tier Curriculum Blueprint (86 Labs Across 12 Pillars)

This blueprint records the unified, non-duplicating **12-Pillar Two-Tier Curriculum Architecture** for the **Physical AI Studying Gym** (`51` existing labs preserved intact + `35` net-new first-principles labs = **`86` total labs**).

All source references are repository-relative or bibliographic citations drawn from the ten reading syntheses in `docs/curriculum-expansion/01_*.md` through `10_*.md` and verified against `docs/curriculum-expansion/00_existing_51_labs_inventory.md`.

## 1. Two-Tier Constellation Architecture

### Tier I: Fundamental Theory Core (`tier: "core"`, `group: "I. Fundamental Theory Core"`)

Pure first-principles theory pillars that point forward to the Domain & Frontier pillars they unlock:

| Code | Pillar ID | Labs | Focus | Informs (Tier II) |
| :--- | :--- | :---: | :--- | :--- |
| `F0` | `foundations` | 12 existing (`0.1..0.12`) | Physics, PDEs, Optimal Control & GPU Foundations | `P1`, `P2`, `P3`, `P4`, `P5`, `P6`, `P7` |
| `F1` | `ml_theory` | 8 new (`M.1..M.8`) | Probabilistic & Statistical ML Theory (Bishop PRML Ch. 1 to 10, 12, 14, App. D to E; DL2 BNN Tut 1 to 2; DL1 Tut 10, 17) | `F2`, `F3`, `F4`, `P6`, `P7`, `P1`, `P2`, `P4`, `P5` |
| `F2` | `gen_diffusion` | 6 new (`D.1..D.6`) | Generative Models, Diffusion & Discrete Sampling (Bishop Ch. 11; UvA-FoMo Lec 6; DL1 Tut 8, 9, 11, 12; DL2 DPM I/II, Glow, Discrete Sampling 1 to 4; `book2` Ch. 11, 22; `book3` Ch. 1) | `P6`, `P7`, `P1`, `P2`, `P4`, `P5` |
| `F3` | `geom_dynamical` | 5 new (`G.1..G.5`) | Geometric, Dynamical & Causal Deep Learning (DL2 Group Convs, Steerable CNNs, Dynamical NNs/SINDy, Neural ODEs, CITRIS; DL1 GNN Tut 7; UvA-FoMo Lec 9) | `P6`, `P7`, `P1`, `P3`, `P4`, `P5` |
| `F4` | `rl_sequential` | 3 new (`R.1..R.3`) | Sequential State-Space Models, RL & Meta-Learning (Bishop Ch. 13 HMM/Kalman/RTS; `book3` Ch. 14; DL1 Tut 16 ProtoNet/MAML) | `P6`, `P7`, `P4`, `P5` |

### Tier II: Domain & Frontier Pillars (`tier: "domain"`)

| Group | Code | Pillar ID | Labs | Focus |
| :--- | :--- | :--- | :---: | :--- |
| `II-A. Foundation Models, Language & Spatial Vision` | `P6` | `pillar6_llm` | 9 new (`L.1..L.9`) | Foundation Models, Modern LLMs & Scaling Systems (`book2` Ch. 01 to 22; UvA-FoMo Lec 1 to 5, 7; UvADLC `scaling/JAX` all 11 notebooks; DL2 `Multi_GPU`, `hpdlhyperparam`) |
| `II-A. Foundation Models, Language & Spatial Vision` | `P7` | `pillar7_cv` | 4 new (`V.1..V.4`) | Spatial Computer Vision, 3D Occupancy & World-Model Perception (`book3` Ch. 01 to 20 filtered for Physical AI; DL1 Tut 15 ViT) |
| `II-B. Embodied & Spatial Physical AI` | `P4` | `pillar4` | 8 existing (`4.1..4.8`) | 3D/4D Neural Scenes, SLAM & World Models |
| `II-B. Embodied & Spatial Physical AI` | `P5` | `pillar5` | 7 existing (`5.1..5.7`) | Embodied VLMs, VLAs & World-Action Models |
| `II-C. Continuum & Engineering Physics` | `P1` | `pillar1` | 12 existing (`1.1..1.12`) | CFD & Neural Operators |
| `II-C. Continuum & Engineering Physics` | `P2` | `pillar2` | 6 existing (`2.1..2.6`) | Differentiable CAD & Inverse Design |
| `II-C. Continuum & Engineering Physics` | `P3` | `pillar3` | 6 existing (`3.1..3.6`) | Contact-Rich Solid Mechanics & Crash |

### Directed Cross-Pillar Edges (`PILLAR_EDGES`)

- Core-to-Core progression: `foundations -> ml_theory`, `ml_theory -> gen_diffusion`, `ml_theory -> geom_dynamical`, `ml_theory -> rl_sequential`
- Core-to-LLM/CV bridges: `ml_theory -> pillar6_llm`, `gen_diffusion -> pillar6_llm`, `geom_dynamical -> pillar7_cv`, `rl_sequential -> pillar6_llm`, `gen_diffusion -> pillar7_cv`, `foundations -> pillar6_llm`, `foundations -> pillar7_cv`
- Core-to-Physical-AI bridges: `foundations -> pillar1`, `foundations -> pillar2`, `foundations -> pillar3`, `foundations -> pillar4`, `foundations -> pillar5`, `ml_theory -> pillar2`, `gen_diffusion -> pillar1`, `gen_diffusion -> pillar5`, `geom_dynamical -> pillar1`, `geom_dynamical -> pillar3`, `geom_dynamical -> pillar4`, `rl_sequential -> pillar4`, `rl_sequential -> pillar5`
- Domain-to-Domain bridges: `pillar6_llm -> pillar5`, `pillar7_cv -> pillar4`, `pillar7_cv -> pillar5`, `pillar1 -> pillar2`, `pillar2 -> pillar3`, `pillar4 -> pillar5`

---

## 2. All 35 Net-New Labs (Waves 1 through 9)

### Wave 1: `F1` ML Theory Part A (`ml_theory`, Labs `M.1..M.4`)

#### `M.1` · `bayes-decision-kl-divergence`
- **Pillar / Track:** `ml_theory` / Track 1: Probabilistic Foundations & Model Selection (`isStartHere: true`)
- **Title:** Bayesian Decision Theory, Entropy & KL Divergence
- **Primary Source Units:** Bishop PRML (2006) Ch. 1 (Sec. 1.5, 1.6)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.2` contrasts MSE vs flow matching qualitatively on bimodal targets; Lab `0.3` covers conformal prediction intervals. Neither formalizes Bayes risk under asymmetric loss matrices, reject options, differential entropy, forward vs reverse KL divergence asymmetry, or Gaussian mutual information.
- **Core Sim Math & Interactive Handles:** 1D bimodal Gaussian mixture on 241-point grid `[-6, 6]`; exact differential entropy `H[p]`, cross-entropy `H(p,q)`, forward mass-covering `KL(p||q)` (closed-form moment match) vs reverse mode-seeking `KL(q||p)` (draggable `(mu_q, sigma_q)` and optimizer); 2D Gaussian mutual information `-0.5 ln(1 - rho^2)`; asymmetric 2-class loss matrix + reject cost `lambda` yielding exact abstention interval.
- **Prerequisites:** None (entry point for `F1`; optionally links to `0.2`, `0.3`)
- **Downstream Labs Informed:** `M.2`, `M.6`, `D.2`, `L.7`, `0.2`, `0.3`

#### `M.2` · `gaussian-precision-exponential-family`
- **Pillar / Track:** `ml_theory` / Track 1: Probabilistic Foundations & Model Selection
- **Title:** Multivariate Gaussians, Schur Precision & Exponential Families
- **Primary Source Units:** Bishop PRML (2006) Ch. 2 (Sec. 2.1 to 2.5)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `4.5` applies EKF and factor-graph SLAM in robotics coordinates without deriving partitioned Gaussian conditionals, Schur complement precision inverses, heavy-tailed Student-t robustness, or exponential-family conjugate updating from first principles.
- **Core Sim Math & Interactive Handles:** 2D partitioned Gaussian with precision matrix `Lambda = Sigma^-1` and exact Schur conditional `Sigma_{1|2} = Lambda_{11}^-1`; Student-t(`nu`) EM/IRLS vs Gaussian under draggable outlier `x_out in [0, 12]`; sequential Beta-Bernoulli conjugate posterior updating (`alpha_N, beta_N`) from draggable coin-flip count `N` and success fraction.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`)
- **Downstream Labs Informed:** `M.3`, `M.5`, `M.6`, `R.1`, `4.5`

#### `M.3` · `bias-variance-evidence-laplace`
- **Pillar / Track:** `ml_theory` / Track 1: Probabilistic Foundations & Model Selection
- **Title:** Bias-Variance, Bayesian Evidence & Laplace Approximation
- **Primary Source Units:** Bishop PRML (2006) Ch. 3 (Sec. 3.1 to 3.5), Ch. 4 (Sec. 4.3 to 4.5)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.6` covers spectral bias in neural tangent / Fourier feature regimes. Neither derives the ensemble bias-variance decomposition, closed-form Bayesian linear regression marginal likelihood (Occam factor), or Laplace approximation with probit-moderated logistic predictions.
- **Core Sim Math & Interactive Handles:** `K = 24` dataset ensemble bias-variance decomposition on `sin(2 pi x)` with ridge `lambda = alpha / beta`; closed-form Bayesian Linear Regression posterior `S_N^-1 = alpha I + beta Phi^T Phi`, effective parameters `gamma`, exact log marginal likelihood peaking at intermediate `M*`; 2D Bayesian Logistic Regression via damped Newton-IRLS, exact Hessian `H`, Laplace Gaussian posterior, and Bishop Eq. 4.153 probit-moderated predictive probability `sigma(kappa(s^2) mu_a)`.
- **Prerequisites:** `M.2` (`gaussian-precision-exponential-family`), `0.6` (`spectral-bias-fourier-features`)
- **Downstream Labs Informed:** `M.4`, `M.7`, `2.5`, `2.6`

#### `M.4` · `kernels-svm-duality-ard-gp`
- **Pillar / Track:** `ml_theory` / Track 2: Kernels & Sparse Probabilistic Models
- **Title:** Kernels, Dual Soft-Margin SVM, RVM/ARD & Gaussian Processes
- **Primary Source Units:** Bishop PRML (2006) Ch. 6 (Sec. 6.1 to 6.4), Ch. 7 (Sec. 7.1, 7.2), App. E (KKT)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `2.5` uses Bayesian Optimization (EGO) as a black-box design loop without exposing KKT dual SVM geometry, Mercer kernel selection, RVM automatic relevance determination pruning, or Cholesky GP posterior sampling internals.
- **Core Sim Math & Interactive Handles:** Dual Soft-Margin SVM coordinate ascent / SMO (Linear, Poly, RBF; `C in [0.1, 50]`, lengthscale `l`) showing support vectors, margin `2/||w||`, and KKT slack violations; sparse RVM/ARD iterative updates `alpha_i = gamma_i / m_i^2` pruning redundant centers (`alpha_i > 10^4`); exact Cholesky GP regression (RBF, Matern-5/2, Periodic) with draggable observations, `+-2 sigma` band, log marginal likelihood, and 3 deterministic samples.
- **Prerequisites:** `M.3` (`bias-variance-evidence-laplace`)
- **Downstream Labs Informed:** `2.5`, `0.6`

---

### Wave 2: `F1` ML Theory Part B (`ml_theory`, Labs `M.5..M.8`)

#### `M.5` · `graphical-models-dsep-belief-prop`
- **Pillar / Track:** `ml_theory` / Track 3: Graphical Models & Approximate Inference
- **Title:** Graphical Models, d-Separation & Belief Propagation
- **Primary Source Units:** Bishop PRML (2006) Ch. 8 (Sec. 8.1 to 8.4)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `4.5` uses factor graphs specifically for SLAM Gauss-Newton optimization; this lab teaches discrete conditional independence, head-to-head explaining-away d-separation, and exact sum-product / max-product message passing on trees.
- **Core Sim Math & Interactive Handles:** Toggleable Chain / Fork / Collider DAG with live exact marginal conditioning showing explaining away; interactive tree factor graph executing exact sum-product marginals and max-product MAP decoding with inspectable message vectors.
- **Prerequisites:** `M.2` (`gaussian-precision-exponential-family`)
- **Downstream Labs Informed:** `M.6`, `G.5`, `R.1`, `V.2`, `4.5`

#### `M.6` · `em-variational-inference-ppca`
- **Pillar / Track:** `ml_theory` / Track 3: Graphical Models & Approximate Inference
- **Title:** EM, Mean-Field Variational Inference, EP & PPCA
- **Primary Source Units:** Bishop PRML (2006) Ch. 9 (Sec. 9.2 to 9.4), Ch. 10 (Sec. 10.1, 10.7), Ch. 12 (Sec. 12.1 to 12.3)
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab derives the EM ELBO lower bound, compares mode-seeking mean-field VI vs mass-covering Expectation Propagation on a correlated Gaussian, or fits probabilistic PCA via EM.
- **Core Sim Math & Interactive Handles:** 2D GMM EM step-through with draggable centers tracking responsibilities and monotone ELBO + KL gap closure; correlated 2D Gaussian comparing forward-KL EP moment matching vs reverse-KL Mean-Field VI ellipse shrinkage; PPCA EM low-rank covariance reconstruction vs standard PCA.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`), `M.2` (`gaussian-precision-exponential-family`)
- **Downstream Labs Informed:** `D.2`, `R.1`, `4.3`

#### `M.7` · `mdn-bnn-bayes-by-backprop-ensembles`
- **Pillar / Track:** `ml_theory` / Track 4: Deep Uncertainty & Representation Geometry
- **Title:** Mixture Density Networks, Bayes-by-Backprop & Deep Ensembles
- **Primary Source Units:** Bishop PRML (2006) Ch. 5 (Sec. 5.6, 5.7), Ch. 14 (Sec. 14.2 to 14.4); UvADLC DL2 BNN Tut 1 (`bayes_by_backprop`) & Tut 2 (`deep_ensembles`)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.2` motivates multimodal output distributions without teaching MDN mixture density heads; Lab `2.6` covers inverse design posterior flows without teaching epistemic vs aleatoric uncertainty decomposition across BBB, MC-dropout, and deep ensembles.
- **Core Sim Math & Interactive Handles:** 1D inverse multi-valued curve comparing unimodal MSE vs K-component MDN; epistemic vs aleatoric variance decomposition comparing single MLE net, Bayes-by-Backprop variational weights, and K-member Deep Ensemble on OOD gap; AdaBoost exponential-loss sample reweighting visual.
- **Prerequisites:** `M.3` (`bias-variance-evidence-laplace`), `M.6` (`em-variational-inference-ppca`)
- **Downstream Labs Informed:** `0.2`, `2.6`, `5.6`

#### `M.8` · `contrastive-infonce-adversarial-pgd`
- **Pillar / Track:** `ml_theory` / Track 4: Deep Uncertainty & Representation Geometry
- **Title:** Contrastive InfoNCE, Representation Collapse & Adversarial PGD
- **Primary Source Units:** UvADLC DL1 Tut 10 (`adversarial_attacks`), Tut 17 (`self_supervised_contrastive_learning`)
- **Non-Duplication Boundary vs Existing 51 Labs:** Existing labs cover JEPA (`4.3`, `4.7`) and Shape-DINO (`2.2`) at an architecture level without deriving InfoNCE temperature scaling, alignment/uniformity on the hypersphere, or L-inf FGSM/PGD perturbation geometry.
- **Core Sim Math & Interactive Handles:** 2D unit-circle embedding ring optimizing InfoNCE with draggable temperature `tau` and negative count `K`, reporting alignment and uniformity metrics; 2D non-linear classifier contour comparing single-step FGSM vs multi-step PGD adversarial perturbations under `epsilon`-ball constraint.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`)
- **Downstream Labs Informed:** `V.1`, `L.9`, `4.3`, `4.7`

---

### Wave 3: `F2` Generative Models, Diffusion & Discrete Sampling Part A (`gen_diffusion`, Labs `D.1..D.3`)

#### `D.1` · `mcmc-gibbs-hmc-ebm-langevin`
- **Pillar / Track:** `gen_diffusion` / Track 1: Energy, Sampling & Continuous Generative Models
- **Title:** MCMC, Gibbs, Hamiltonian Monte Carlo & Energy-Based Models
- **Primary Source Units:** Bishop PRML (2006) Ch. 11 (Sec. 11.1 to 11.5); UvADLC DL1 Tut 8 (`deep_energy_models`)
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab visualizes importance sampling ESS collapse in high dimensions, Metropolis-Hastings random-walk vs leapfrog HMC trajectories, or Contrastive Divergence Langevin dynamics on an energy landscape.
- **Core Sim Math & Interactive Handles:** Importance sampling proposal-width slider tracking ESS; 2D correlated crescent comparing random-walk Metropolis-Hastings, Gibbs sweeps, and leapfrog HMC acceptance/autocorrelation; 1D/2D EBM Contrastive Divergence pulling energy down at data modes and pushing up at Langevin samples.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`), `0.5` (`lagrangian-symplectic-equivariance`)
- **Downstream Labs Informed:** `D.3`, `1.3`, `2.6`

#### `D.2` · `vae-hierarchical-iwae-flow-priors`
- **Pillar / Track:** `gen_diffusion` / Track 1: Energy, Sampling & Continuous Generative Models
- **Title:** VAEs, Change-of-Variables & Normalizing Flows
- **Primary Source Units:** UvADLC DL1 Tut 9 (`autoencoders`), Tut 11 (`normalizing_flows`); DL2 Glow / Normalizing Flows
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `2.6` applies inverse flows in CAD design without deriving the Jacobian determinant change-of-variables rule, coupling layers (RealNVP/Glow), or the VAE reparameterization ELBO / beta-VAE rate-distortion tradeoff.
- **Core Sim Math & Interactive Handles:** 2D planar/affine-coupling invertible flow transforming Gaussian base grid into target rings with live Jacobian log-det heatmap; beta-VAE ELBO breakdown slider balancing reconstruction MSE vs latent KL collapse and IWAE tight bound comparison.
- **Prerequisites:** `M.6` (`em-variational-inference-ppca`)
- **Downstream Labs Informed:** `D.3`, `2.6`, `4.3`

#### `D.3` · `score-sdes-probability-flow-cfg-dit`
- **Pillar / Track:** `gen_diffusion` / Track 1: Energy, Sampling & Continuous Generative Models
- **Title:** Score SDEs, Probability Flow ODE, CFG & Rectified Flows
- **Primary Source Units:** UvA-FoMo Lec 6; UvADLC DL2 DPM I/II; `book2` Ch. 11; `book3` Ch. 1
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.2` introduces MSE vs flow matching conceptually on a toy split. This lab teaches the full VP/VE forward SDE schedule, Tweedie score-noise identity, deterministic probability flow ODE vs stochastic DDIM/SDE sampling, classifier-free guidance scale `w`, and straightness curvature in rectified flow vs curved diffusion paths.
- **Core Sim Math & Interactive Handles:** 2D bimodal manifold comparing VP-SDE stochastic trajectories, Probability Flow ODE curves, and straight Rectified Flow paths; draggable SNR schedule and CFG guidance weight `w` showing mode sharpness vs diversity collapse and NFE truncation error.
- **Prerequisites:** `D.1` (`mcmc-gibbs-hmc-ebm-langevin`), `D.2` (`vae-hierarchical-iwae-flow-priors`), `0.2` (`flow-matching-vs-mse`)
- **Downstream Labs Informed:** `D.4`, `V.4`, `1.3`, `1.12`, `5.2`, `5.6`

---

### Wave 4: `F2` Generative Models, Diffusion & Discrete Sampling Part B (`gen_diffusion`, Labs `D.4..D.6`)

#### `D.4` · `autoregressive-masked-discrete-diffusion`
- **Pillar / Track:** `gen_diffusion` / Track 2: Discrete Generative & Combinatorial Sampling
- **Title:** Autoregressive Modeling, VQ Tokens & Masked Discrete Diffusion
- **Primary Source Units:** UvADLC DL1 Tut 12 (`autoregressive_image_modeling`); `book2` Ch. 11, 22; `book3` Ch. 1
- **Non-Duplication Boundary vs Existing 51 Labs:** Existing labs cover continuous flow/diffusion only. This lab bridges discrete token sequences (causal autoregressive factorization, VQ-VAE codebook commitment/dead codes) and absorbing-state masked discrete diffusion (iterative parallel unmasking).
- **Core Sim Math & Interactive Handles:** 1D/grid causal mask vs absorbing `[MASK]` discrete diffusion reverse transition matrix with step slider and confidence-based unmasking order; 2D VQ codebook Voronoi cells showing straight-through gradient flow and codebook collapse vs EMA updates.
- **Prerequisites:** `D.3` (`score-sdes-probability-flow-cfg-dit`), `M.1` (`bayes-decision-kl-divergence`)
- **Downstream Labs Informed:** `L.1`, `L.8`, `4.7`

#### `D.5` · `gumbel-softmax-subset-graph-sampling`
- **Pillar / Track:** `gen_diffusion` / Track 2: Discrete Generative & Combinatorial Sampling
- **Title:** Gumbel-Softmax, Straight-Through & Differentiable Subset Sampling
- **Primary Source Units:** UvADLC DL2 Discrete Sampling Tutorials 1 to 3 (Gumbel-Softmax, Top-K Subsets, Spanning-Tree/Graph Sampling)
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab covers differentiable relaxation of discrete choices, bias-variance tradeoff between REINFORCE and Gumbel-Softmax temperature annealing, or differentiable top-k subset selection.
- **Core Sim Math & Interactive Handles:** Categorical simplex triangle showing Gumbel-Max argmax corners vs Gumbel-Softmax temperature `tau` samples; variance comparison of REINFORCE vs ST-Gumbel-Softmax gradient estimators; differentiable top-k relaxed mask heatmaps.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`)
- **Downstream Labs Informed:** `D.6`, `L.5`, `2.3`

#### `D.6` · `sinkhorn-birkhoff-ot-permutations`
- **Pillar / Track:** `gen_diffusion` / Track 2: Discrete Generative & Combinatorial Sampling
- **Title:** Sinkhorn-Knopp, Birkhoff Polytope & Optimal Transport Permutations
- **Primary Source Units:** UvADLC DL2 Discrete Sampling Tutorial 4 (Permutations, Birkhoff Polytope, Sinkhorn / Gumbel-Sinkhorn)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `1.12` mentions Wasserstein-2 as a distribution metric on flow bifurcations without exposing entropic optimal transport, Sinkhorn matrix balancing iterations, or doubly stochastic permutation relaxations.
- **Core Sim Math & Interactive Handles:** Interactive cost matrix with Sinkhorn iteration slider (`k = 0..20`) and temperature `tau` watching row/column sums converge onto the Birkhoff polytope; 2D matching plan coupling point clouds comparing greedy assignment vs entropic OT.
- **Prerequisites:** `D.5` (`gumbel-softmax-subset-graph-sampling`)
- **Downstream Labs Informed:** `V.1`, `1.12`

---

### Wave 5A: `F3` Geometric Deep Learning (`geom_dynamical`, Labs `G.1..G.3`)

#### `G.1` · `group-convolutions-steerable-irreps`
- **Pillar / Track:** `geom_dynamical` / Track 1: Symmetry, Graphs & Non-Euclidean Geometry
- **Title:** Group Convolutions, Steerable CNNs & Irreducible Representations
- **Primary Source Units:** UvADLC DL2 Group Convolutions (`G-CNNs`) & Steerable E(2)-CNNs
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.5` introduces SO(2) scalar equivariance conceptually and Lab `4.4` teaches SO(3) rigid poses/quaternions. Neither teaches group lifting (`Z^2 -> p4/p4m`), regular representations, Peter-Weyl / Fourier irrep decomposition, or steerable circular-harmonic filter constraints.
- **Core Sim Math & Interactive Handles:** 2D `C4`/`D4` lifting convolution grid animating filter rotation and equivariance error `||f(g x) - g f(x)||`; steerable angular harmonic basis composer (`m = 0, 1, 2`) showing how phase shifts mix inside `2x2` irrep blocks under arbitrary continuous rotation.
- **Prerequisites:** `0.5` (`lagrangian-symplectic-equivariance`)
- **Downstream Labs Informed:** `1.2`, `1.9`, `4.4`

#### `G.2` · `message-passing-gnn-spectral-oversmoothing`
- **Pillar / Track:** `geom_dynamical` / Track 1: Symmetry, Graphs & Non-Euclidean Geometry
- **Title:** Message Passing GNNs, WL Expressivity & Spectral Oversmoothing
- **Primary Source Units:** UvADLC DL1 Tut 7 (`gnn_node_classification`)
- **Non-Duplication Boundary vs Existing 51 Labs:** Labs `1.9` and `1.12` use graph/mesh neural operators directly on physics meshes without teaching graph Laplacian spectral smoothing, Dirichlet energy decay (oversmoothing), GCN vs GAT aggregation, or the 1-Weisfeiler-Leman isomorphism limit.
- **Core Sim Math & Interactive Handles:** Interactive small graph toggling Sum/Mean/GCN/GAT aggregation with depth slider (`L = 1..16`) tracking node feature collapse and Dirichlet energy; pair of non-isomorphic regular graphs demonstrating 1-WL color refinement collision.
- **Prerequisites:** `M.2` (`gaussian-precision-exponential-family`)
- **Downstream Labs Informed:** `1.2`, `1.9`, `1.12`, `3.3`

#### `G.3` · `hyperbolic-poincare-lorentz-hierarchies`
- **Pillar / Track:** `geom_dynamical` / Track 1: Symmetry, Graphs & Non-Euclidean Geometry
- **Title:** Hyperbolic Geometry, Poincare Ball & Lorentz Hierarchy Embeddings
- **Primary Source Units:** UvA-FoMo Lec 9 (Hyperbolic Foundation Models)
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab introduces non-Euclidean constant negative curvature `K < 0`, exponential volume growth for embedding trees with minimal distortion, Poincare geodesics, or Lorentz hyperboloid projection maps.
- **Core Sim Math & Interactive Handles:** Interactive Poincare disk with draggable tree nodes showing curved orthogonal-arc geodesics, conformal distance distortion vs Euclidean `R^2`, and exponential-map radial crowding near the boundary; curvature `K` slider linking Euclidean (`K = 0`) to hyperbolic (`K < 0`).
- **Prerequisites:** `G.2` (`message-passing-gnn-spectral-oversmoothing`)
- **Downstream Labs Informed:** `L.9`, `V.1`

---

### Wave 5B: `F3` Dynamical & Causal + `F4` Sequential (`geom_dynamical` `G.4..G.5`, `rl_sequential` `R.1`)

#### `G.4` · `neural-odes-adjoint-sindy-discovery`
- **Pillar / Track:** `geom_dynamical` / Track 2: Continuous Dynamics & Causal Discovery
- **Title:** Neural ODEs, Continuous Adjoints & SINDy Sparse Discovery
- **Primary Source Units:** UvADLC DL2 Dynamical NNs (SINDy) & Neural ODEs
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.3` covers discrete reverse-mode adjoints and conformal bounds; Lab `0.5` covers symplectic Hamiltonians. Neither derives continuous-time augmented ODE adjoint sensitivity (`O(1)` memory), adaptive step stiffness (RK45 vs Euler NFE), or SINDy sparse-thresholded governing-equation discovery.
- **Core Sim Math & Interactive Handles:** 2D spiral / Van der Pol vector field comparing discrete ResNet depth vs continuous ODE adaptive solver trajectories and backward augmented adjoint state; SINDy candidate library matrix with STLSQ sparsity threshold `lambda` pruning false terms back to true ODE coefficients.
- **Prerequisites:** `0.3` (`adjoints-and-conformal`), `0.5` (`lagrangian-symplectic-equivariance`)
- **Downstream Labs Informed:** `D.3`, `1.2`, `4.3`

#### `G.5` · `causal-scm-interventions-citris`
- **Pillar / Track:** `geom_dynamical` / Track 2: Continuous Dynamics & Causal Discovery
- **Title:** Structural Causal Models, do-Interventions & CITRIS
- **Primary Source Units:** UvADLC DL2 Causal Representation Learning (`CITRIS`)
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab distinguishes observational conditioning `P(Y | X)` from Pearl's interventional `P(Y | do(X))`, Simpson's paradox confounding, or temporal causal factor identifiability via interventions (CITRIS).
- **Core Sim Math & Interactive Handles:** Confounded 3-variable SCM (`Z -> X, Z -> Y, X -> Y`) comparing observational regression vs graph-mutilating `do(X = x)` slider; two-factor temporal latent system showing intervention mask matrix disentangling mixed observations into causal variables.
- **Prerequisites:** `M.5` (`graphical-models-dsep-belief-prop`)
- **Downstream Labs Informed:** `R.2`, `4.7`, `5.3`

#### `R.1` · `hmm-forward-backward-kalman-rts`
- **Pillar / Track:** `rl_sequential` / Track 1: State-Space Filtering, RL & Meta-Learning
- **Title:** HMM Forward-Backward, Viterbi, Kalman Filter & RTS Smoother
- **Primary Source Units:** Bishop PRML (2006) Ch. 13 (Sec. 13.1 to 13.3)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `4.5` jumps to nonlinear EKF and SLAM pose graphs in 2D/SE(3). This lab derives exact discrete HMM alpha-beta message passing and Viterbi decoding, then shows linear-Gaussian Kalman filtering vs backward Rauch-Tung-Striebel (RTS) smoothing.
- **Core Sim Math & Interactive Handles:** 2- or 3-state discrete HMM trellis animating forward `alpha`, backward `beta`, smoothed posterior `gamma`, and Viterbi path; 1D noisy constant-velocity track comparing raw measurements, causal Kalman filter gain `K_t`, and acausal RTS smoother variance reduction.
- **Prerequisites:** `M.2` (`gaussian-precision-exponential-family`), `M.5` (`graphical-models-dsep-belief-prop`)
- **Downstream Labs Informed:** `R.2`, `L.4`, `4.5`

---

### Wave 6: `F4` RL/Meta + `P6` LLM Foundations (`R.2, R.3, L.1, L.2`)

#### `R.2` · `mdp-bellman-td-gae-actor-critic`
- **Pillar / Track:** `rl_sequential` / Track 1: State-Space Filtering, RL & Meta-Learning
- **Title:** MDPs, Bellman Backup, TD(lambda), GAE & Actor-Critic
- **Primary Source Units:** `book3` Ch. 14 (RL Background); Sutton & Barto (2018) Ch. 3, 6, 12, 13
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.8` covers imitation (BC/DAgger/GRPO) and Lab `0.12` contrasts DiffPhys gradients vs PPO rollouts. Neither teaches tabular MDP value iteration, Bellman contraction operator, TD(0) vs Monte Carlo bias-variance, or GAE(`lambda`) advantage traces from scratch.
- **Core Sim Math & Interactive Handles:** Small gridworld MDP with draggable walls/discount `gamma`, stepping exact Bellman optimality backups `V*` and greedy policy arrows; episode return comparison slider for GAE `lambda in [0, 1]` illustrating TD-vs-MC variance tradeoff.
- **Prerequisites:** `R.1` (`hmm-forward-backward-kalman-rts`), `0.7` (`pid-lqr-mpc-mppi`)
- **Downstream Labs Informed:** `R.3`, `L.7`, `0.8`, `0.12`

#### `R.3` · `meta-learning-protonet-maml-bilevel`
- **Pillar / Track:** `rl_sequential` / Track 1: State-Space Filtering, RL & Meta-Learning
- **Title:** Meta-Learning: ProtoNets, MAML & Bilevel Adaptation
- **Primary Source Units:** UvADLC DL1 Tut 16 (`meta_learning`)
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab covers few-shot episodic training, metric-space Prototypical Networks, or MAML inner/outer bilevel initialization trajectories (first-order vs second-order Hessian-vector adaptation).
- **Core Sim Math & Interactive Handles:** 2D few-shot class support points updating ProtoNet class prototypes and Voronoi boundaries in real time; 2-parameter task loss contour comparing average-solution initialization vs MAML meta-init reaching three task optima in `1..5` inner gradient steps.
- **Prerequisites:** `R.2` (`mdp-bellman-td-gae-actor-critic`), `M.3` (`bias-variance-evidence-laplace`)
- **Downstream Labs Informed:** `L.2`, `L.8`, `5.2`

#### `L.1` · `transformer-attention-rope-gqa-modern-decoder`
- **Pillar / Track:** `pillar6_llm` / Track 1: Modern Decoder & Scaling Laws (`isStartHere: true`)
- **Title:** Transformers, Causal Attention, RoPE, SwiGLU & GQA
- **Primary Source Units:** UvADLC DL1 Tut 6 (`transformers`); UvA-FoMo Lec 1; `book2` Ch. 01, 02
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `5.2` uses VLMs/VLAs as black-box policy backbones and Lab `1.2` uses Transolver physics attention. This lab derives scaled dot-product attention variance normalization (`1/sqrt(d_k)`), causal masking, Rotary Position Embeddings (RoPE relative-phase invariance), RMSNorm pre-norm stability, SwiGLU, and MHA vs GQA vs MQA KV-cache byte math.
- **Core Sim Math & Interactive Handles:** Interactive `Q, K, V` attention matrix with draggable scaling factor showing softmax entropy collapse; 2D RoPE complex-plane pair rotation demonstrating that dot product depends only on offset `(m - n)`; MHA/GQA/MQA KV-cache memory calculator across context length and layers.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`), `0.9` (`gpu-roofline-kernels-aoti`)
- **Downstream Labs Informed:** `L.2`, `L.3`, `L.4`, `L.5`, `L.6`, `V.1`, `5.2`

#### `L.2` · `chinchilla-scaling-laws-mup-emergence`
- **Pillar / Track:** `pillar6_llm` / Track 1: Modern Decoder & Scaling Laws
- **Title:** Scaling Laws, Chinchilla Compute-Optimal Frontiers & muP
- **Primary Source Units:** UvA-FoMo Lec 2; `book2` Ch. 03; UvADLC `scaling/JAX` optimization/scaling notebooks
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab visualizes Kaplan vs Chinchilla isoFLOP loss curves (`L(N, D) = E + A/N^alpha + B/D^beta`), optimal `N*, D*` allocation at fixed `C = 6ND`, maximal update parametrization (`muP`) hyperparameter transfer across width, or smooth metric vs discontinuous emergent task plots.
- **Core Sim Math & Interactive Handles:** Live isoFLOP loss parabola solver with compute budget slider `C` comparing Kaplan (`N ~ C^0.73`) vs Chinchilla (`N ~ C^0.5`) trajectories; width-scaling LR stability plot comparing SP vs muP transfer; token-accuracy exponent transforming smooth cross-entropy into sharp exact-match emergence.
- **Prerequisites:** `L.1` (`transformer-attention-rope-gqa-modern-decoder`), `M.3` (`bias-variance-evidence-laplace`)
- **Downstream Labs Informed:** `L.3`, `L.5`, `L.8`

---

### Wave 7: `P6` LLM Systems, SSMs, MoE & Serving (`pillar6_llm`, Labs `L.3..L.6`)

#### `L.3` · `distributed-5d-parallelism-zero-fsdp`
- **Pillar / Track:** `pillar6_llm` / Track 2: Parallel Systems & Subquadratic Architectures
- **Title:** Distributed 5D Parallelism, ZeRO/FSDP Sharding & Pipeline Bubbles
- **Primary Source Units:** UvA-FoMo Lec 4; `book2` Ch. 04; UvADLC DL2 `Multi_GPU` & `scaling/JAX` (TP, PP, FSDP, SP, CP, EP)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.9` covers single-GPU roofline, SRAM tiling, and AOTI kernels. This lab covers multi-GPU memory accounting (params + grads + Adam FP32 states), ZeRO-1/2/3/FSDP sharding savings, 1F1B vs GPipe bubble fraction `(p-1)/(m+p-1)`, and Tensor/Context/Sequence communication volume.
- **Core Sim Math & Interactive Handles:** Interactive cluster configurator `(DP, TP, PP, CP, microbatches m, model size N)` computing per-GPU HBM breakdown bars, pipeline bubble timeline Gantt chart, and All-Reduce / All-Gather bandwidth time vs compute time.
- **Prerequisites:** `0.9` (`gpu-roofline-kernels-aoti`), `L.1` (`transformer-attention-rope-gqa-modern-decoder`)
- **Downstream Labs Informed:** `L.6`

#### `L.4` · `subquadratic-ssm-mamba-deltanet-ttt`
- **Pillar / Track:** `pillar6_llm` / Track 2: Parallel Systems & Subquadratic Architectures
- **Title:** Linear Attention, Selective SSMs (Mamba), DeltaNet & Test-Time Training
- **Primary Source Units:** `book2` Ch. 17, 18; UvA-FoMo Lec 1, 7
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.4` covers continuous PDE archetypes and Lab `R.1` covers Kalman state updates. Neither demonstrates causal associative-scan / recurrent equivalence of linear attention, input-dependent discretization in Mamba (`Delta, B, C`), DeltaNet delta-rule memory overwrite, or quadratic vs `O(L)` KV-state crossover.
- **Core Sim Math & Interactive Handles:** Interactive sequence length crossover chart (`O(L^2 d)` Attention vs `O(L d N)` SSM FLOPs and state bytes); 1D selective gating `Delta_t` impulse response demonstrating retention vs selective forgetting on a token stream; DeltaNet associative recall error comparing outer-product additive vs error-correcting delta rule.
- **Prerequisites:** `L.1` (`transformer-attention-rope-gqa-modern-decoder`), `R.1` (`hmm-forward-backward-kalman-rts`)
- **Downstream Labs Informed:** `L.5`, `4.7`

#### `L.5` · `sparse-moe-routing-hybrids`
- **Pillar / Track:** `pillar6_llm` / Track 2: Parallel Systems & Subquadratic Architectures
- **Title:** Sparse Mixture-of-Experts, Load Balancing & Hybrid Layers
- **Primary Source Units:** UvA-FoMo Lec 7; `book2` Ch. 05, 19
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab visualizes top-k router gating, routing collapse without auxiliary loss `alpha * N * sum(f_i P_i)`, expert capacity token dropping, or interleaved Attention-SSM-MoE efficiency ledgers.
- **Core Sim Math & Interactive Handles:** Live token-to-expert routing matrix toggling `top-k`, auxiliary load-balancing `alpha` (or aux-free bias), and capacity factor `CF`, plotting dropped tokens, expert utilization entropy, and active-vs-total FLOP efficiency.
- **Prerequisites:** `L.1` (`transformer-attention-rope-gqa-modern-decoder`), `D.5` (`gumbel-softmax-subset-graph-sampling`)
- **Downstream Labs Informed:** `L.6`, `L.8`

#### `L.6` · `llm-serving-paged-kv-speculative-peft-ptq`
- **Pillar / Track:** `pillar6_llm` / Track 2: Parallel Systems & Subquadratic Architectures
- **Title:** LLM Serving: Paged KV-Cache, Speculative Decoding, Quantization & LoRA
- **Primary Source Units:** `book2` Ch. 12, 17, 20, 21; UvA-FoMo Lec 5
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.9` covers general GPU roofline and Lab `5.7` covers robotics edge split compute. This lab models prefill vs decode arithmetic intensity, PagedAttention block fragmentation, speculative decoding expected acceptance speedup, PTQ uniform/AWQ outlier clipping error, and LoRA rank-`r` adaptation savings.
- **Core Sim Math & Interactive Handles:** Prefill vs decode roofline position tracker across batch size and context length; PagedAttention vs contiguous KV pool waste simulator; speculative decoding rejection-sampling speedup curve `(alpha, K)`; symmetric/outlier-aware INT4/INT8 quantization error histogram + LoRA parameter reduction ratio.
- **Prerequisites:** `L.1` (`transformer-attention-rope-gqa-modern-decoder`), `L.3` (`distributed-5d-parallelism-zero-fsdp`), `0.9` (`gpu-roofline-kernels-aoti`)
- **Downstream Labs Informed:** `5.7`

---

### Wave 8: `P6` Alignment, Reasoning & Multimodal/Agents/SAEs (`pillar6_llm`, Labs `L.7..L.9`)

#### `L.7` · `rlhf-ppo-boltzmann-dpo-alignment`
- **Pillar / Track:** `pillar6_llm` / Track 3: Alignment, Reasoning & Multimodal Interpretability
- **Title:** Alignment: Bradley-Terry Rewards, KL-Regularized RLHF & DPO
- **Primary Source Units:** UvA-FoMo Lec 5; `book2` Ch. 06
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `0.8` covers robotics imitation and GRPO at a policy-step level. This lab derives the Bradley-Terry preference likelihood, the closed-form Boltzmann optimal policy `pi*(y|x) propto pi_ref(y|x) exp(r/beta)`, the exact DPO substitution removing the explicit reward model, and Goodhart reward-hacking overoptimization under weak KL penalty `beta`.
- **Core Sim Math & Interactive Handles:** Interactive preference pair logit chart showing DPO gradient magnitude across margin `(r_w - r_l)` and `beta`; KL-vs-Reward Pareto frontier demonstrating reward hacking when `beta -> 0`; exact Boltzmann distribution reweighting of candidate responses.
- **Prerequisites:** `M.1` (`bayes-decision-kl-divergence`), `R.2` (`mdp-bellman-td-gae-actor-critic`), `L.1` (`transformer-attention-rope-gqa-modern-decoder`)
- **Downstream Labs Informed:** `L.8`, `0.8`, `2.3`

#### `L.8` · `reasoning-rlvr-test-time-compute-adaptive-depth`
- **Pillar / Track:** `pillar6_llm` / Track 3: Alignment, Reasoning & Multimodal Interpretability
- **Title:** Reasoning, RLVR, Test-Time Compute & Adaptive Latent Depth
- **Primary Source Units:** UvA-FoMo Lec 7; `book2` Ch. 07, 08, 22
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab quantifies `pass@k` estimator scaling, Best-of-N vs PRM-guided tree search under a fixed inference FLOP budget, GRPO verifiable-reward normalization without a critic, or looped/adaptive-depth transformer convergence.
- **Core Sim Math & Interactive Handles:** `pass@k` curve generator across problem difficulty `p` and sample budget `k`; compute-matched comparison of train-scale vs Best-of-N vs PRM tree search; iterative/looped depth block converging fixed-point residual `||h_{t+1} - h_t||` across adaptive halting thresholds.
- **Prerequisites:** `L.7` (`rlhf-ppo-boltzmann-dpo-alignment`), `L.2` (`chinchilla-scaling-laws-mup-emergence`)
- **Downstream Labs Informed:** `2.3`, `5.3`

#### `L.9` · `multimodal-vlm-rag-agents-sae-interpretability`
- **Pillar / Track:** `pillar6_llm` / Track 3: Alignment, Reasoning & Multimodal Interpretability
- **Title:** Multimodal VLMs, RAG, Agents & Sparse Autoencoder Interpretability
- **Primary Source Units:** UvA-FoMo Lec 3; `book2` Ch. 09, 10, 13, 14, 15, 16; UvADLC DL1 Tut 15 (`vision_transformer`)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `5.2` uses a VLM inside a robotics action head. This lab covers patch tokenization & cross-modal connector budget, dense bi-encoder RAG retrieval recall/latency, ReAct agent loop compounding error, and superposition / Sparse Autoencoder (SAE) monosemantic feature recovery (`L1` sparsity vs reconstruction MSE).
- **Core Sim Math & Interactive Handles:** 2D Toy Models of Superposition polygon showing `M > d` features packed into `d = 2` dimensions with L1 SAE dictionary recovery; RAG top-k recall vs context-distractor dilution; multi-step agent reliability `(p_step)^H` curve contrasting verified tool feedback vs open-loop rollout.
- **Prerequisites:** `M.8` (`contrastive-infonce-adversarial-pgd`), `L.1` (`transformer-attention-rope-gqa-modern-decoder`)
- **Downstream Labs Informed:** `V.1`, `5.2`, `5.3`

---

### Wave 9: `P7` Spatial Computer Vision, 3D Occupancy & World-Model Perception (`pillar7_cv`, Labs `V.1..V.4`)

#### `V.1` · `detr-set-prediction-dinov2-open-vocab`
- **Pillar / Track:** `pillar7_cv` / Track 1: Spatial Perception & Open-Vocabulary Backbones (`isStartHere: true`)
- **Title:** ViT, DETR Set Prediction, DINOv2 & Open-Vocabulary Detection
- **Primary Source Units:** `book3` Ch. 02, 03, 04, 17, 18; UvADLC DL1 Tut 15 (`vision_transformer`)
- **Non-Duplication Boundary vs Existing 51 Labs:** Lab `2.2` mentions Shape-DINO features for CAD retrieval without teaching ViT patch/positional tokens, bipartite Hungarian set matching (DETR vs NMS anchor boxes), DINOv2 centering/sharpening self-distillation, or CLIP open-vocabulary cosine grounding.
- **Core Sim Math & Interactive Handles:** 2D detection canvas comparing duplicate anchor-box NMS failure vs DETR 1-to-1 Hungarian bipartite matching cost matrix; DINOv2 teacher-student centering/sharpening collapse toggle; open-vocab text-query similarity heatmap over patch grid.
- **Prerequisites:** `M.8` (`contrastive-infonce-adversarial-pgd`), `D.6` (`sinkhorn-birkhoff-ot-permutations`), `L.1` (`transformer-attention-rope-gqa-modern-decoder`)
- **Downstream Labs Informed:** `V.2`, `V.3`, `4.2`, `5.2`

#### `V.2` · `potts-mask-sam-temporal-memory`
- **Pillar / Track:** `pillar7_cv` / Track 1: Spatial Perception & Open-Vocabulary Backbones
- **Title:** Potts/CRF Mask Classification, SAM Prompting & Temporal Video Memory
- **Primary Source Units:** `book3` Ch. 05, 06, 19, 20
- **Non-Duplication Boundary vs Existing 51 Labs:** No existing lab visualizes bilateral CRF/Potts energy smoothing across semantic boundaries, interactive point-prompt ambiguity resolution (multi-mask IoU scoring in SAM), or cross-frame memory-bank association under occlusion.
- **Core Sim Math & Interactive Handles:** 2D pixel label grid minimizing Potts/CRF unary + bilateral pairwise energy; interactive positive/negative click prompts selecting sub-object vs whole-object masks with IoU predictions; simple multi-frame video tracker comparing memory-bank decay vs occlusion recovery.
- **Prerequisites:** `M.5` (`graphical-models-dsep-belief-prop`), `V.1` (`detr-set-prediction-dinov2-open-vocab`)
- **Downstream Labs Informed:** `V.3`, `5.2`

#### `V.3` · `lidar-sparse-conv-bev-occupancy-fusion`
- **Pillar / Track:** `pillar7_cv` / Track 2: 3D Geometry, Occupancy & World-Model Evaluation
- **Title:** 3D LiDAR Voxel Sparse Convs, Lift-Splat-Shoot BEV & Occupancy
- **Primary Source Units:** `book3` Ch. 07, 08, 09, 10, 11
- **Non-Duplication Boundary vs Existing 51 Labs:** Labs `4.1` and `4.6` cover camera projection/VIO and TSDF/NeRF/4DGS rendering. Neither teaches 3D sparse submanifold convolution FLOP savings, monocular depth-frustum Lift-Splat-Shoot camera-to-BEV unprojection, deformable BEV cross-attention, or dense 3D semantic occupancy IoU vs bounding boxes.
- **Core Sim Math & Interactive Handles:** Interactive camera-frustum ray unprojection with draggable depth distribution uncertainty smearing rays across BEV grid cells (LSS); dense 3D voxel vs sparse occupied-submanifold FLOP meter; BEV multi-camera + LiDAR fusion occlusion recovery slider.
- **Prerequisites:** `V.1` (`detr-set-prediction-dinov2-open-vocab`), `4.1` (`se3-vio-drift`), `4.4` (`so3-quaternions-lie-algebra`)
- **Downstream Labs Informed:** `V.4`, `4.2`, `4.6`, `5.3`

#### `V.4` · `generative-perception-active-eig-world-eval`
- **Pillar / Track:** `pillar7_cv` / Track 2: 3D Geometry, Occupancy & World-Model Evaluation
- **Title:** Generative Perception, Active Next-Best-View EIG & Closed-Loop World-Model Eval
- **Primary Source Units:** `book3` Ch. 12, 13, 15, 16
- **Non-Duplication Boundary vs Existing 51 Labs:** Labs `4.3` and `4.7` cover world-model architectures (RSSM/JEPA/Genie/Cosmos) and Lab `4.8` covers sensor sim-to-real noise. Neither covers diffusion depth estimation (Marigold latent denoising), Expected Information Gain (EIG) active next-best-view camera placement, or closed-loop bootstrap confidence intervals and open-loop vs closed-loop policy-eval divergence.
- **Core Sim Math & Interactive Handles:** 2D occupancy map with draggable next-best-view camera computing exact ray-cast entropy reduction (EIG) over unknown cells; stochastic latent depth sample spread showing occlusion-edge uncertainty; closed-loop policy-ranking simulator comparing biased single-run metrics vs paired bootstrap CIs and compounding rollout drift.
- **Prerequisites:** `D.3` (`score-sdes-probability-flow-cfg-dit`), `V.3` (`lidar-sparse-conv-bev-occupancy-fusion`), `4.3` (`world-models-jepa-mpc`), `4.8` (`sensor-physics-sim-to-real`)
- **Downstream Labs Informed:** `5.3`, `5.7`
