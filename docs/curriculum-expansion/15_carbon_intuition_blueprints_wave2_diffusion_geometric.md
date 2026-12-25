# Wave 2 Carbon Intuition & Zero-Orphan-Concept Blueprints: Pillars F2 (`D.1` to `D.7`) and F3 (`G.1` to `G.5`)

This document records the Carbon Orchestrator's pedagogical structure, symbol glossary, concept-relationship bridges, and train of argument for Pillar `F2` (Generative Modeling, Diffusion & Discrete Sampling, Labs `D.1` to `D.7`) and Pillar `F3` (Geometric, Dynamical & Causal Deep Learning, Labs `G.1` to `G.5`).

## Global Hygiene Rules

- Zero em-dashes (`U+2014`) and zero disguised spaced dashes (spaced double hyphens or spaced en-dashes) anywhere.
- Zero nested `$...$` inside `**bold**` or `*italic*`.
- Zero raw `$...$` inside unparsed plain-text fields (`title`, `shortTitle`, `subtitle`, `controls[].label`, `presets[].label`, `presets[].description`, `introPages[].title`, `introPages[].kicker`, `steps[].title`, `bridgePages[].title`, `bridgePages[].kicker`, `masteryQuiz[].title`, `masteryQuiz[].kicker`).
- Zero raw `\(...\)` or `\[...\]` delimiters; zero inline `[@citeKey]` outside `diveDeeper`.
- Zero leaked camelCase control keys in user prose.
- Every `introPages[k].body`, `bridgePages[k].body`, and `steps[k].body` targets 4 to 6 fluent sentences (`340` to `700` characters).
- Every `step.whyExplanation` is `180` to `420` characters with word-level Jaccard similarity `< 0.65` versus `step.body`.

## D.1: MCMC, Hamiltonian Monte Carlo & Energy-Based Models (`labD1McmcHmcEbm.ts`)

- `intro-1` / `step-1` / `bridge-1`: Importance Sampling (`N = 24` darts from proposal `q(x)` of scale `s`, weights `w_i`), high-dimensional thin shells (`r^d`), and Effective Sample Size `ESS = 1 / sum w_i^2`.
- `intro-2` / `step-2` / `bridge-2`: Markov chains, Random-Walk Metropolis (`min(1, p(x')/p(x))`), curved banana valley stalling, acceptance rate, and lag-1 autocorrelation.
- `intro-3` / `step-3`: Hamiltonian Monte Carlo (potential `U = -ln p(x)`, kinetic `0.5 ||v||^2`), symplectic leapfrog steps `L`, step size `ε`, `O(ε^2)` energy drift (`Mean Ham Error`), and distant green proposal arcs.
- `intro-4` / `intro-5` / `bridge-4` / `step-4`: Energy-Based Models (`p_θ(x) = exp(-E_θ(x)) / Z_θ`), intractable partition function `Z_θ`, Langevin negative particles (amber ticks), and Contrastive Divergence (CD) matching blue data peaks.

## D.2: VAE, IWAE & Normalizing Flows (`labD2VaeNormalizingFlows.ts`)

- `intro-1` / `intro-2` / `step-1` / `bridge-2` / `step-2`: Change-of-variables rule, red compression (negative log-det) vs. blue expansion (positive log-det), and RealNVP triangular affine coupling (`O(D)` log-det and exact inversion `< 1e-11`).
- `intro-3` / `bridge-3` / `step-3`: Variational Autoencoder (VAE) amortized encoder `q_φ(z|x)` and decoder `p_θ(x|z)`, plus `β`-VAE rate-distortion ELBO tradeoff.
- `intro-4` / `bridge-4` / `step-4`: Importance Weighted Autoencoders (IWAE) tightening `L_K` toward exact `ln p(x)` via `K = 1..32` likelihood ratios inside the log.
- `intro-5` / `bridge-5` / `step-5`: Escaping the unimodal Gaussian prior bottleneck using a 2+ layer RealNVP flow prior matching bimodal posteriors.

## D.3: Score Vector Fields & Diffusion Unblurring (`labD3ScoreSdeCfgRectified.ts`)

- `intro-1`: Forward noising, log SNR schedule, and uphill score vector field `∇_x log p_t(x)`.
- `intro-2` / `step-1` / `bridge-3` / `step-3`: Tweedie's formula (`E[x_0 | x_t] - x_t`), stochastic Score SDE (Brownian kicks, zig-zag curvature) vs. deterministic Probability Flow ODE (Fokker-Planck half-drift, smooth matching marginals).
- `intro-3` / `bridge-2` / `step-2`: Classifier-Free Guidance (`s_uncond + (1+w)(s_cond - s_uncond)`) via label dropout and guidance scale `w`.
- `intro-4` / `bridge-4` / `step-4`: NFE step budget and Rectified Flow straightening velocity along chords `x_1 - x_0` (curvature near `1.00`).
- `intro-5` / `bridge-5` / `step-5`: DiT patchification (`T = (64/p)^2`), quadratic `O(T^2)` self-attention (`16x` jump halving patch size), and compute-quality Pareto frontier.

## D.4: Autoregressive Modeling, VQ Tokens & Masked Discrete Diffusion (`labD4AutoregressiveMaskedDiffusion.ts`)

- `intro-1` / `intro-2`: Causal AR sequential latency `O(L)` vs. parallel decoding on 4-beat cyclic grammar `x_{i+1} = (x_i + 1) mod 4` and phase-mismatch seams.
- `intro-3` / `intro-4` / `step-1` / `bridge-2` / `step-2`: Absorbing `[MASK]` MDLM, random-order island collisions vs. entropy-guided confident unmasking propagating from anchors in `<= 6` steps.
- `intro-5` / `bridge-3-mdlm-vq` / `bridge-3-revival` / `step-3` / `bridge-4` / `step-4`: VQ-VAE nearest-centroid quantization, straight-through estimator, codebook collapse, perplexity `exp(H[p])`, EMA centroid updates, dead-code resets, and commitment loss with stop-gradient `sg[.]`.

## D.5: Gumbel-Softmax, Straight-Through & Differentiable Subset Sampling (`labD5GumbelSubsetSampling.ts`)

- `intro-1`: Zero-slope argmax bottleneck, logits `s_i`, and equilateral 2-simplex geometry (corners vs. interior).
- `intro-2`: Gumbel-Max reparameterization `g_i = -ln(-ln u_i)` decoupling randomness from learnable logits.
- `intro-3` / `step-1`: Concrete / Gumbel-Softmax temperature `τ` interpolation between soft interior and sharp vertices.
- `intro-4` / `bridge-2` / `step-2`: `1/τ` pathwise Jacobian variance blowup vs. unbiased REINFORCE score-function estimator.
- `intro-5` / `bridge-3` / `step-3` / `bridge-4` / `step-4`: Sequential relaxed top-`k` subset selection without replacement conserving `sum p_i = k`.

## D.6: Sinkhorn-Knopp, Birkhoff Polytope & Optimal Transport Permutations (`labD6SinkhornBirkhoffOt.ts`)

- `intro-1` / `intro-2`: Hard drone-to-pad permutation matrices, doubly stochastic matrices (rows and columns summing to `1.00`), Birkhoff polytope `B_N`, and Birkhoff-von Neumann vertex theorem.
- `intro-3` / `bridge-2` / `step-2`: Entropic Optimal Transport subtracting `τ H[P]`, smoothing transport vs. cost gap relative to exact matching.
- `intro-4` / `step-1` / `bridge-4` / `step-4`: Gibbs kernel `K_ij = exp(-C_ij / τ)`, alternating row/column Sinkhorn-Knopp balancing, `Log10 Marginal Error`, and why cold `τ` needs more steps.
- `intro-5` / `bridge-3` / `step-3`: Smooth reassignment under moving target `B0` vs. discontinuous hard permutation swaps.

## D.7: Discrete Graph Sampling & Neural Relational Inference (`labD7DiscreteGraphSamplingNri.ts`)

- `intro-1` / `step-1`: Four particles with hidden Hookean spring chain `(0,1), (1,2), (2,3)`, NRI as a graph-latent VAE, and rollout horizon exposing curvature.
- `intro-2` / `bridge-2` / `step-2`: Binary Concrete edge sampling, discretization gap around `0.5` leaking phantom forces, and `1/τ` gradient slope.
- `intro-3` / `bridge-3` / `step-3`: Observation noise creating false-positive phantom springs, Edge F1 definition, and sparse Bernoulli KL prior (`p0 = 0.15`) pruning fake edges without erasing real springs.
- `intro-4` / `bridge-4` / `step-4`: Sparse 3-edge message passing beating dense all-to-all GNN rollout MSE by over `10x`.

## G.1: Group Convolutions, Steerable CNNs & Irreducible Representations (`labG1GroupSteerable.ts`)

- `intro-1` / `step-1`: Equivariance vs. invariance definition, and why axis-locked planar CNN filters fail on a rotated `9x9` L-bracket.
- `intro-2` / `intro-3` / `bridge-2` / `step-2`: Symmetry groups, cyclic group `C_4`, lifting convolution creating four orientation sheets, and cyclic channel permutation (`< 1e-10` error).
- `intro-4` / `intro-5` / `bridge-3` / `step-3` / `bridge-4` / `step-4`: Continuous `SO(2)` rotations, circular harmonics `ψ_m` (`m = 0` ring, `m = 1` dipole, `m = 2` quadrupole), and exact `2x2` irrep matrices `ρ_m(θ)` eliminating pixel resampling blur.

## G.2: Message Passing GNNs, WL Expressivity & Spectral Oversmoothing (`labG2GnnOversmoothingWl.ts`)

- `intro-1` / `intro-2` / `intro-3` / `bridge-3` / `step-3`: Barbell graph thermal-diffusion analogy, degree-normalized Laplacian smoothing (`1/sqrt(d_u d_v)`), Dirichlet energy `E(X^(l))`, and exponential spectral oversmoothing across depth `L`.
- `intro-4` / `step-1` / `bridge-2` / `step-2`: Residual skip anchors `α` preventing collapse at `L = 16`, and Graph Attention (GAT) feature-similarity gating across the bridge edge.
- `intro-5` / `bridge-4` / `step-4`: 1-Weisfeiler-Lehman (1-WL) color refinement ceiling and Fiedler connectivity `λ_2` (`1.00` vs. `0.00`) distinguishing `C_6` from `2 x C_3` where 2-regular 1-WL collides.

## G.3: Hyperbolic Geometry, Poincare Ball & Lorentz Hierarchy Embeddings (`labG3HyperbolicPoincare.ts`)

- `intro-1` / `intro-2`: Exponential tree branching (`2^d`) vs. linear flat circumference (`2πr`), constant negative curvature `K < 0`, and saddle geometry.
- `intro-2` / `intro-3` / `step-1` / `bridge-2` / `step-2`: Poincare unit disk, conformal metric factor `2/(1 - |x|^2)`, why geodesics bow inward (cheap center vs. stretched rim), and Mobius vector addition.
- `step-3` / `bridge-3` / `step-4` / `bridge-4`: Binary tree embedding distortion, curvature `K <= -1.0`, and radial leaf spread freeing outer sibling subtrees.
- `intro-4` / `intro-5` / `bridge-5` / `step-5`: Numerical boundary precision motivation for the Lorentz hyperboloid sheet (`-x0^2 + x1^2 + x2^2 = -1`) in Minkowski space and isometric stereographic projection.

## G.4: Neural ODEs, Continuous Adjoints & SINDy Sparse Discovery (`labG4NeuralOdesSindy.ts`)

- `intro-1` / `step-1`: 2D phase portrait `(x, y = dx/dt)`, ResNets as explicit Euler steps, and `O(Δt^2)` local truncation error causing outward spiral drift.
- `intro-2` / `bridge-2` / `step-2`: Embedded adaptive Runge-Kutta (Bogacki-Shampine) step-error estimates dynamically balancing accuracy and NFE.
- `intro-3` / `bridge-3-anode` / `step-3`: `O(N)` backprop activation cache vs. `O(1)` continuous adjoint memory, topological non-crossing of 1D ODE flows, and Augmented Neural ODEs (ANODE) lifting trajectories to 2D.
- `intro-4` / `intro-5` / `bridge-4-sindy` / `step-4` / `bridge-5-parsimony` / `step-5`: Continuous normalizing flows bridge (`Lab D.3`), SINDy polynomial library, STLSQ iterative pruning, and balancing threshold `λ` between sensor noise and weak true cubic stiffness (`-0.20 x^3`).

## G.5: Structural Causal Models, do-Interventions & CITRIS (`labG5CausalScmCitris.ts`)

- `intro-1` / `intro-2` / `step-1` / `bridge-2` / `step-2`: Cooling-fan (`X`) vs. motor-temperature (`Y`, true `β = -0.60`) under hidden heatwave confounder (`Z`), SCM directed equations, backdoor path `X <- Z -> Y`, and Simpson's sign reversal.
- `intro-3` / `bridge-4` / `step-4`: Passive conditioning `E[Y | X = x]` vs. active intervention `E[Y | do(X = x)]` and graph mutilation severing `Z -> X`.
- `intro-4` / `intro-5` / `bridge-3` / `step-3`: Rotational entanglement of mixed temporal observations, innovation (prediction-error) variance, and CITRIS isolating causal latent blocks under targeted sparse interventions.
