# Wave 1 Carbon Intuition & Zero-Orphan-Concept Blueprints: Pillar F1 (`M.1` to `M.10`)

This document records the Carbon Orchestrator's pedagogical structure, symbol glossary, concept-relationship bridges, and slide-by-slide train of argument for Pillar `F1` (Statistical & Probabilistic ML Theory, Labs `M.1` to `M.10`).

## Global Hygiene Rules

- Zero em-dashes (`U+2014`) and zero disguised spaced dashes (spaced double hyphens or spaced en-dashes) anywhere.
- Zero nested `$...$` inside `**bold**` or `*italic*`.
- Zero raw `$...$` inside unparsed plain-text fields (`title`, `shortTitle`, `subtitle`, `controls[].label`, `presets[].label`, `presets[].description`, `introPages[].title`, `introPages[].kicker`, `steps[].title`, `bridgePages[].title`, `bridgePages[].kicker`, `masteryQuiz[].title`, `masteryQuiz[].kicker`).
- Zero raw `\(...\)` or `\[...\]` delimiters; zero inline `[@citeKey]` outside `diveDeeper`.
- Zero leaked camelCase control keys in user prose.
- Every `introPages[k].body`, `bridgePages[k].body`, and `steps[k].body` targets 4 to 6 fluent sentences (`320` to `720` characters).
- Every `step.whyExplanation` is `170` to `420` characters with word-level Jaccard similarity `< 0.65` versus `step.body`.

## M.1: Bayesian Decision Theory, Entropy & KL Divergence (`labM1DecisionKl.ts`)

- Kernel fix in `src/sim/mlTheoryCore.ts`: corrected swapped `L12` / `L21` risk terms (`r1 = L12 * post2`, `r2 = L21 * post1`) and replaced symmetric `maxPost < 1 - lambda` with exact minimum-expected-risk deferral `lambda < Math.min(r1, r2)`.
- Controls & defaults: rename `l12` label to `"False-Neg Cost L12"`, set default `lambdaReject: 0.55`, update `"bayes-symmetric"` (`lambdaReject: 0.55`) and `"bayes-reject"` (`l12: 3.0, lambdaReject: 0.25`), update `renderBayesView` pill to `Defer λ=...`.
- Unbroken 5-slide `introPages` order (`kl` -> `kl` -> `kl` -> `bayes` -> `mi`):
  1. `intro-1`: Surprise `-ln p(x)` and Shannon entropy `H[p]` on the two-peak blue reality curve `p(x)`.
  2. `intro-2`: Single-bell model `q(x)` (center `μq`, width `σq`), cross-entropy `H(p,q)`, and exact bridge `KL(p||q) = H(p,q) - H[p]` showing avoidable extra surprise.
  3. `intro-3`: Asymmetric forward mass-covering `KL(p||q)` vs. reverse mode-seeking `KL(q||p)`.
  4. `intro-4`: Transition from calibrated posterior probabilities `p(C1|x)` (Healthy) and `p(C2|x)` (Disease) to asymmetric false-negative penalty `L12 = L(C1|C2)`, false-positive penalty `L21`, and fixed deferral/reject cost `λ`.
  5. `intro-5`: Mutual information `I(X;Y) = H[X] - H[X|Y] = KL(p(x,y)||p(x)p(y))` and 2D Gaussian correlation `ρ`.
- Guided steps: `step-1` (reverse mode-seeking `μq >= 1.0`), `step-2` (tail under-coverage `σq < 0.6` inflating `H(p,q)`), `step-3` (asymmetric `l12 >= 2.5` and `lambdaReject <= 0.30` opening the contiguous amber deferral zone), `step-4` (`|ρ| >= 0.7` boosting mutual information).

## M.2: Multivariate Gaussians, Schur Precision & Exponential Families (`labM2GaussianExpFam.ts`)

- `intro-1`: Drone barometer (`x1`) vs. IMU drift (`x2`), marginal `p(x1)` vs. conditional slice `p(x1|x2)`.
- `intro-2`: Precision = inverse variance (`1/variance`), covariance `Σ` vs. sparse precision `Λ = Σ^-1`, and Schur complement `Λ11 = 1 / [σ1^2 (1 - ρ^2)]`.
- `intro-3`: Quadratic Gaussian loss sensitivity to outlier spike `x_out` vs. Student-t heavy polynomial tails controlled by degrees of freedom `ν` and EM trustworthiness weights `w_i`.
- `intro-4`: Exponential family sufficient statistics `u(x)`, log-partition cumulant generator `A(θ)`, and conjugate Beta-Bernoulli updates `Beta(α0 + m, β0 + N - m)`.
- `intro-5`: Synthesis linking Schur conditioning (`Steps 1-2`), outlier rejection (`Step 3`), and constant-memory online updating (`Step 4`).

## M.3: Bias-Variance Tradeoff, Model Evidence & Laplace Approximation (`labM3EvidenceLaplace.ts`)

- `intro-1`: 16-point noisy sinusoidal bench calibration hook and full panel legend grounding.
- `intro-2`: Exact definitions of squared bias, variance, irreducible noise `σ_n^2`, and why polynomial capacity `M` trades underfitting against instability.
- `intro-3`: Precision = inverse variance (`α = 1/σ_w^2` weight prior, `β = 1/σ_n^2` sensor noise), Bayesian model evidence, and automatic Occam factor peaking at `M*`.
- `intro-4`: Binary logistic sigmoid classification, non-Gaussian posteriors, MAP mode `w_MAP`, Hessian curvature `H`, and Laplace Gaussian covariance `S_N = H^-1`.
- `intro-5`: Why plug-in `σ(w_MAP^T x)` becomes overconfident far from data, and how probit moderation `κ(s^2) = (1 + π s^2 / 8)^(-1/2)` pulls distant predictions back toward `0.50`.
- Steps also define effective parameter count `γ = sum λ_i / (α + λ_i)`.

## M.4: Kernels, Dual Soft-Margin SVM, RVM/ARD & Gaussian Processes (`labM4KernelsSvmGp.ts`)

- `intro-svm-street`: Margin street curbs `f(x) = ±1`, dual Lagrange weights `α_i`, and sparse support vectors holding up the street.
- `intro-kernel-trick`: Mercer kernels `k(x, x')`, RBF Gaussian bump with lengthscale `ℓ`, and implicit high-dimensional inner products.
- `intro-kkt-duality`: Soft-margin penalty `C` box ceiling and three-bucket KKT complementarity (`α_i = 0`, `0 < α_i < C`, `α_i = C`).
- `intro-rvm-ard`: RVM per-basis prior precisions `α_i` and ARD pruning (`α_i > 10^4`) yielding sparse relevance vectors with uncertainty bands.
- `intro-gp-tube`: Function-space GP prior, Cholesky factorization `K + σ_n^2 I = L L^T`, calibrated `±2σ` ribbon, and correlated sample paths.

## M.5: Graphical Models, d-Separation and Belief Propagation (`labM5GraphicalModels.ts`)

- `intro-1`: Wet-pavement puzzle (sprinkler `X`, wet pavement `Z`, rain `Y`), DAG definition, and left/right panel orientation.
- `intro-2`: Parents `pa(x_i)`, d-separation rule, and chain/fork blocking vs. collider explaining away.
- `intro-3`: Why brute force `2^N` explodes, undirected tree factor graphs, node/edge potentials (`φ_i`, `ψ_ij = exp(J s_i s_j)`), partition function `Z`, and exact two-pass sum-product beliefs.
- `intro-4`: Marginal averages (sum-product) vs. single best joint assignment (max-product MAP in log space).
- `intro-5`: Clamping observed sensor evidence as hard delta potentials and factor-graph SLAM connection.

## M.6: Latent Mixtures, EM, PPCA, Factor Analysis & ICA (`labM6EmVariationalPpca.ts`)

- `intro-1`: Unlabeled operating regimes, coupled log-sum-exp likelihood difficulty, and tractable ELBO floor.
- `intro-2`: E-step soft responsibilities `γ_nk` (zeroing KL gap) and M-step weighted parameter updates guaranteeing monotone ascent.
- `intro-3`: Continuous latent dial `z ~ N(0, I)`, isotropic noise `σ^2 I`, and PPCA Bayesian shrinkage toward the mean.
- `intro-4`: Anisotropic sensor noise tilting isotropic PPCA vs. diagonal noise matrix `Ψ` preserving Factor Analysis alignment.
- `intro-5`: Whitening rotational ambiguity vs. FastICA maximizing excess kurtosis `κ(u) = E[u^4] - 3` on super-Gaussian sources.

## M.7: Mixture Density Networks, Deep Ensembles & Bayesian Neural Networks (`labM7MdnBnnEnsembles.ts`)

- `intro-robotics`: Multivalued inverse kinematics hook, S-curve branches, and `exp(-NLL)` likelihood comparison.
- `intro-scurve`: Why MSE fits a conditional mean (`K = 1`) that lands in forbidden empty space, and NLL definition.
- `intro-mdn`: MDN input-dependent mixing gates `π_k(x)`, branch centers `μ_k(x)`, and widths `σ_k(x)`.
- `intro-aleatoric`: Out-of-distribution gap `[-0.8, 0.8]`, irreducible aleatoric sensor noise vs. reducible epistemic ignorance.
- `intro-bnn`: Deep Ensemble disagreement across `M` random initializations vs. Bayes-by-Backprop variational KL regularization.

## M.8: Contrastive InfoNCE, Alignment & Uniformity (`labM8ContrastivePgd.ts`)

- `intro-1`: Unlabeled video frames, anchor `z_a`, positive view `z_p`, and `K` negative keys `z_{n,j}` on unit circle `S^1`.
- `intro-2`: L2 normalization onto `S^1`, cosine similarity `cos(θ)`, and squared chord alignment distance `||z_a - z_p||^2`.
- `intro-3`: InfoNCE as a `(K+1)`-way classification quiz and why hard nearby negatives draw large softmax weights `p_j`.
- `intro-4`: Temperature `τ` spotlight sharpening gradients onto closest distractors (plus tradeoff with false negatives).
- `intro-5`: Dimensional collapse onto one vector, random-guess ceiling `ln(K+1)`, Gaussian uniformity potential `L_unif`, and MI lower bound `ln(K+1) - L_InfoNCE`.

## M.9: Adversarial Geometry: FGSM, PGD & Robust Margin Defense (`labM9AdversarialFgsmPgd.ts`)

- `intro-1`: Adversarial perturbation `δ` on stop-sign perception, 2D probability field, decision boundary `p = 0.5`, and loss bars.
- `intro-2`: Axis-aligned `L_inf` threat square (`max_i |δ_i| <= ε`) and why binary cross-entropy crosses `ln(2) ≈ 0.693` at class flip.
- `intro-3`: Single-step FGSM sign ascent and why linearizing once at `x0` overshoots curved boundary pockets.
- `intro-4`: Multi-step PGD with small steps `α` and coordinate-clipping projection `Π` bending along the worst-case ridge.
- `intro-5`: Min-max adversarial training, Lipschitz input sensitivity `||∇_x f||`, and clean-vs-robust boundary smoothing tradeoff.

## M.10: Mean-Field VI vs. EP, Sparse GPs & GP Classification (`labM10VariationalEpSparseGp.ts`)

- `intro-1`: Intractable high-dimensional posteriors, axis-aligned factorization `q(z) = prod q_i(z_i)`, exclusive KL (Mean-Field VI) vs. inclusive KL (EP).
- `intro-2`: Why strong correlation `ρ = -0.85` causes Mean-Field VI variance collapse `1 - ρ^2` while EP preserves marginal variance `1.0`.
- `intro-3`: Exact GP `O(N^3)` bottleneck vs. `M` inducing anchor points cutting compute to `O(N M^2)`.
- `intro-4`: Nystrom low-rank covariance `Q_NN = K_NM K_MM^-1 K_MN`, Titsias trace penalty, and why spatial spread across the domain matters.
- `intro-5`: Binary GP classification over latent logits `f(x)`, Newton MAP mode `f-hat` and curvature `W`, and probit moderation back toward `0.5`.
