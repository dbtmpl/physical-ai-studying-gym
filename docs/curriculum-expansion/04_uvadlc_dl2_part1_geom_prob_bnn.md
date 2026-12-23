# UVADLC Deep Learning 2 Part 1 Curriculum Analysis: Geometric Deep Learning, Probabilistic Models, Normalizing Flows & Bayesian Neural Networks

## 1. Header & Scope Covered

This report analyzes eight foundational and advanced notebooks from the University of Amsterdam Deep Learning 2 curriculum:

1. `uvadlc_notebooks/DL2/Geometric_deep_learning/tutorial1_regular_group_convolutions_answered.ipynb` (Regular Group Convolutions & Equivariant Networks)
2. `uvadlc_notebooks/DL2/Geometric_deep_learning/tutorial2_steerable_cnns.ipynb` (Steerable CNNs & Irreducible Representations)
3. `uvadlc_notebooks/DL2/deep_probabilistic_models_I/tutorial_1.ipynb` (Deep Generative Models & Variational Autoencoders)
4. `uvadlc_notebooks/DL2/deep_probabilistic_models_II/tutorial_2a.ipynb` (Hierarchical Variational Autoencoders & IWAE)
5. `uvadlc_notebooks/DL2/deep_probabilistic_models_II/tutorial_2b.ipynb` (Advanced Deep Continuous Latent Variable Models)
6. `uvadlc_notebooks/DL2/Advanced_Generative_Models/Normalizing_flows/advancednormflow.ipynb` (Invertible 1x1 Convolutions & Normalizing Flows)
7. `uvadlc_notebooks/DL2/Bayesian_Neural_Networks/dl2_bnn_tut1_students_with_answers.ipynb` (Bayesian Neural Networks via HMC & Mean-Field Variational Inference)
8. `uvadlc_notebooks/DL2/Bayesian_Neural_Networks/dl2_bnn_tut2_student_with_answers.ipynb` (Uncertainty Quantification, Ensembles, Dropout & Conformal Prediction)

---

## 2. Detailed Per-Unit Analysis

### Unit 1: Regular Group Convolutions & Equivariant Networks
- **Unit Title & Core Problem:** Standard Convolutional Neural Networks (CNNs) break down under arbitrary rotations and reflections because translational weight sharing does not enforce group equivariance. This unit solves group-equivariant feature extraction on discrete symmetry groups (such as C4 cyclic rotations).
- **First-Principles Buildup & Key Equations:**
  - Let $G$ be a finite group of transformations acting on spatial grid points $x \in \mathbb{Z}^2$. A representation $L_g$ acts on functions $f: \mathbb{Z}^2 \to \mathbb{R}^K$ via $(L_g f)(x) = f(g^{-1}x)$.
  - A group convolution layer maps an input feature map $f$ on group $G$ to output $h$ on $G$:
    \[
    (f \star k)(g) = \sum_{h \in G} \sum_{c} f_c(h^{-1}g) k_c(h)
    \]
  - Equivariance property: $\Phi(L_g f) = L_g \Phi(f)$, meaning transforming the input transforms the feature representation identically.
  - Failure Modes: Restricted to discrete subgroups (C4, D4), high memory footprint due to group dimension $|G|$, and loss of continuous rotational invariance unless interpolated.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `PARTIAL_OVERLAP (0.5)` - Lab 0.5 covers SO(2) equivariance and Lie algebra generators for Lagrangian mechanics, but lacks discrete group convolutions and group lifting filters.
- **Interactive Visualization & Manipulation Ideas:** Draggable rotation slider for input images with side-by-side activation maps showing equivariant channel responses across all group elements in real time.

### Unit 2: Steerable CNNs & Irreducible Representations
- **Unit Title & Core Problem:** Extending regular group convolutions to continuous rotation groups $SO(2)$ or $O(2)$ by decomposing convolutional kernels into steerable basis functions using irreducible representations (irreps).
- **First-Principles Buildup & Key Equations:**
  - Any rotation-equivariant kernel $k(\theta)$ can be expanded in Fourier basis functions (spherical harmonics or circular harmonics):
    \[
    k(r, \theta) = \sum_{m} \psi_m(r) e^{im\theta}
    \]
  - Feature maps transform according to direct sums of irreducible representations $\rho_j$:
    \[
    f(gx) = \bigoplus_j \rho_j(g) f_j(x)
    \]
  - Kernel constraint equation enforcing equivariance: $k(gx) = \rho_{out}(g) k(x) \rho_{in}(g)^{-1}$.
  - Failure Modes: Numerical instability in Clebsch-Gordan tensor products, complex arithmetic overhead, and rigidity in non-Euclidean domains.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - No existing lab implements continuous steerable CNN kernels and irrep decompositions.
- **Interactive Visualization & Manipulation Ideas:** Harmonic frequency selector slider (m=0, 1, 2, 3) visualizing kernel basis lobes and continuous rotation response curves.

### Unit 3: Deep Generative Models & Variational Autoencoders (VAEs)
- **Unit Title & Core Problem:** Maximum likelihood estimation in latent variable models where the marginal likelihood $p_\theta(x) = \int p_\theta(x|z)p(z)dz$ is analytically intractable.
- **First-Principles Buildup & Key Equations:**
  - The Evidence Lower Bound (ELBO) derived via Jensen's inequality:
    \[
    \log p_\theta(x) \ge \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{KL}(q_\phi(z|x) \parallel p(z))
    \]
  - Reparameterization trick for backpropagation through stochastic nodes: $z = g_\phi(\epsilon, x) = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$, where $\epsilon \sim \mathcal{N}(0, I)$.
  - Failure Modes: Posterior collapse where $q_\phi(z|x) \approx p(z)$ and decoder ignores latent code $z$, blurry reconstructions due to Gaussian observation noise assumptions (MSE loss).
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `ALREADY_COVERED (0.2)` - Lab 0.2 covers flow matching vs MSE, but VAE ELBO derivation and reparameterization are foundational background.
- **Interactive Visualization & Manipulation Ideas:** 2D latent space scatter plot with interactive point dragging to explore decoder manifold interpolations and reconstruction error contours.

### Unit 4: Hierarchical VAEs & Importance Weighted Autoencoders (IWAE)
- **Unit Title & Core Problem:** Overcoming the capacity limitations of single-layer Gaussian latent spaces and the loose bound of standard VAEs.
- **First-Principles Buildup & Key Equations:**
  - Hierarchical latent chain: $p(z_{1:L}) = p(z_L)\prod_{l=1}^{L-1} p(z_l|z_{l+1})$, encoder $q(z_{1:L}|x) = q(z_1|x)\prod_{l=2}^L q(z_l|z_{l-1})$.
  - Importance Weighted Autoencoder (IWAE) bound using $K$ Monte Carlo samples:
    \[
    \mathcal{L}_K = \mathbb{E}_{z^{(1)},\dots,z^{(K)} \sim q(z|x)} \left[ \log \frac{1}{K} \sum_{k=1}^K \frac{p(x, z^{(k)})}{q(z^{(k)}|x)} \right]
    \]
  - Strict bound hierarchy: $\log p(x) \ge \mathcal{L}_K \ge \mathcal{L}_{K-1} \ge \mathcal{L}_1$ (ELBO).
  - Failure Modes: Diminishing gradient signal for deeper stochastic layers when $K$ is small, training instability in very deep ladders.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - No existing lab implements multi-layer hierarchical ladder VAEs and IWAE multi-sample bounds.
- **Interactive Visualization & Manipulation Ideas:** Sample count slider ($K=1$ to $32$) showing bound tightness and latent posterior variance sharpening in real time.

### Unit 5: Advanced Deep Continuous Latent Variable Models
- **Unit Title & Core Problem:** Modeling complex multi-modal distributions in continuous latent spaces with flexible priors and structured posteriors.
- **First-Principles Buildup & Key Equations:**
  - Mixture of Gaussians prior: $p(z) = \sum_{k=1}^K \pi_k \mathcal{N}(z|\mu_k, \Sigma_k)$.
  - Flow-based priors inside VAEs: transforming base Gaussian noise $z_0 \sim \mathcal{N}(0, I)$ through invertible mappings $z_K = f_K \circ \dots \circ f_1(z_0)$.
  - Log-likelihood adjustment with normalizing flows:
    \[
    \log p_\theta(x) \ge \mathbb{E}_{q_0(z_0|x)} \left[ \log p_\theta(x|z_K) - \log q_0(z_0|x) + \sum_{k=1}^K \log \left| \det \frac{\partial f_k}{\partial z_{k-1}} \right| \right]
    \]
  - Failure Modes: Jacobian determinant computational bottlenecks and mode drop in sparse data regimes.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - Dedicated integration of normalizing flow priors into latent variable models.
- **Interactive Visualization & Manipulation Ideas:** Flow step slider showing progressive distortion of standard normal latent distributions into complex multimodal shapes.

### Unit 6: Invertible 1x1 Convolutions & Normalizing Flows
- **Unit Title & Core Problem:** Constructing expressive, invertible generative models with tractable Jacobian determinants for exact likelihood evaluation and efficient sampling.
- **First-Principles Buildup & Key Equations:**
  - Change of variables theorem for probability density functions:
    \[
    p_X(x) = p_Z(f(x)) \left| \det \frac{\partial f(x)}{\partial x} \right|
    \]
  - Invertible 1x1 convolution (Glow architecture): $y = Wx$, where weight matrix $W$ ($c \times c$) is parameterized via LU decomposition: $W = P L (U + \text{diag}(s))$, ensuring determinant computation cost is $\mathcal{O}(c)$ instead of $\mathcal{O}(c^3)$:
    \[
    \log |\det W| = \sum_{i=1}^c \log |s_i|
    \]
  - Failure Modes: Memory overhead from maintaining invertibility constraints and restricted network layer design.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `PARTIAL_OVERLAP (0.2)` - Lab 0.2 covers flow matching and optimal transport vector fields, but not explicit Jacobian-based normalizing flows and 1x1 LU decompositions.
- **Interactive Visualization & Manipulation Ideas:** Matrix determinant inspector slider showing singular value scaling and volume preservation during transformation.

### Unit 7: Bayesian Neural Networks via HMC & Mean-Field Variational Inference
- **Unit Title & Core Problem:** Quantifying epistemic uncertainty in neural network weights by computing the exact posterior distribution $p(w|D)$ rather than point estimates.
- **First-Principles Buildup & Key Equations:**
  - Bayes theorem for weights: $p(w|D) = \frac{p(D|w)p(w)}{p(D)}$.
  - Hamiltonian Monte Carlo (HMC) / No-U-Turn Sampler (NUTS) simulating Hamiltonian dynamics in phase space $(w, p)$:
    \[
    \frac{dw}{dt} = \frac{\partial H}{\partial p} = M^{-1}p, \quad \frac{dp}{dt} = -\frac{\partial H}{\partial w} = \nabla_w \log p(w, D)
    \]
  - Mean-Field Variational Inference (Bayes-by-Backprop): parameterizing posterior $q_\theta(w) = \mathcal{N}(w|\mu, \sigma^2)$ and minimizing KL divergence:
    \[
    \mathcal{L}_{VB} = \mathbb{E}_{q_\theta(w)}[\log p(D|w)] - D_{KL}(q_\theta(w) \parallel p(w))
    \]
  - Failure Modes: MCMC random walk mixing failures in high dimensional weight spaces, mean-field approximation underestimating posterior variance and weight correlations.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - First rigorous treatment of Bayesian neural network weight posteriors, HMC/NUTS sampling, and variational Bayes-by-backprop.
- **Interactive Visualization & Manipulation Ideas:** 2D weight posterior contour plotter comparing HMC particle samples against mean-field Gaussian variational ellipses.

### Unit 8: Uncertainty Quantification, Ensembles, Dropout & Conformal Prediction
- **Unit Title & Core Problem:** Practical deployment uncertainty estimation and distribution shift detection in safety-critical physical AI systems using fast approximations and calibration guarantees.
- **First-Principles Buildup & Key Equations:**
  - Monte Carlo Dropout: running inference with active dropout mask $z \sim \text{Bernoulli}(p)$ across $T$ forward passes to approximate model epistemic uncertainty:
    \[
    \sigma^2_{ epistemic } \approx \frac{1}{T} \sum_{t=1}^T \hat{y}_t^2 - \left(\frac{1}{T} \sum_{t=1}^T \hat{y}_t\right)^2
    \]
  - Split Conformal Prediction: computing empirical quantile $\hat{q}$ of calibration residuals $R_i = |y_i - \hat{f}(x_i)|$ to guarantee coverage probability $1-\alpha$:
    \[
    C(x) = \left[ \hat{f}(x) - \hat{q}, \hat{f}(x) + \hat{q} \right]
    \]
  - Failure Modes: Miscalibration under severe out-of-distribution domain shift, overly conservative prediction sets under heavy-tailed noise.
- **Taxonomy Bucket:** Neural Representations, Transport & Guardrails
- **Overlap Check vs. Existing 51 Labs:** `PARTIAL_OVERLAP (0.3)` - Lab 0.3 covers conformal guardrails and abstention brakes, but lacks MC dropout, Deep Ensembles, and conformal risk control (RAPS).
- **Interactive Visualization & Manipulation Ideas:** Confidence band plotter with calibration split slider and test set anomaly injection showing guaranteed coverage intervals.

---

## 3. Candidate New Labs Synthesis Table

| Proposed Slug | Title | Foundational vs Applied | Concepts Combined | Prerequisite Labs | Downstream Labs It Informs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `group-equivariant-cnn-flow` | Group Equivariant CNNs & Steerable Latent Flows | Foundational | Tutorial 1 + Tutorial 2 + Flow Matching | Lab 0.5, Lab 0.6 | Lab 4.2, Lab 5.2 |
| `hierarchical-vae-iwae-physics` | Hierarchical VAEs & Importance-Weighted Bounds | Foundational | Tutorial 3 + Tutorial 4 + VAE ELBO | Lab 0.2, Lab 0.3 | Lab 4.3, Lab 4.7 |
| `normalizing-flows-lu-invertible` | Invertible 1x1 Convolutions & Density Estimation | Foundational | Tutorial 5 + Tutorial 6 + Jacobian Det | Lab 0.2, Lab 0.6 | Lab 1.3, Lab 5.6 |
| `bnn-hmc-variational-bayes` | Bayesian Neural Networks: HMC & Bayes-by-Backprop | Foundational | Tutorial 7 + Tutorial 8 + Conformal Sets | Lab 0.3, Lab 0.7 | Lab 4.8, Lab 5.7 |

---

## 4. Comprehensive Mathematical Appendices & Derivations

### Appendix A: Group Convolution Derivation and Equivariance Proof
Let $G$ be a compact group with Haar measure $\mu$. A convolution operation between a feature map $f: G \to \mathbb{R}^{C_{in}}$ and a kernel $k: G \to \mathbb{R}^{C_{out} \times C_{in}}$ is defined on the group as:
\[
(f \star k)(g) = \int_G f(h^{-1}g) k(h) d\mu(h)
\]
To prove left-equivariance under group action $L_{g'}$, let us apply $L_{g'}$ to the input feature map $f$:
\[
(L_{g'} f)(g) = f({g'}^{-1} g)
\]
Evaluating the convolution of the transformed input:
\[
((L_{g'} f) \star k)(g) = \int_G f({h}^{-1} {g'}^{-1} g) k(h) d\mu(h)
\]
Substitute $u = {g'}^{-1} h$, noting that $h = g' u$ and $d\mu(h) = d\mu(u)$ by left-invariance of the Haar measure:
\[
= \int_G f(u^{-1} {g'}^{-1} g) k(g' u) d\mu(u)
\]
For steerable kernels where $k(g' u) = \rho_{out}(g') k(u) \rho_{in}(g')^{-1}$, this yields:
\[
= \rho_{out}(g') \int_G f(u^{-1} {g'}^{-1} g) k(u) d\mu(u) = \rho_{out}(g') (f \star k)({g'}^{-1} g) = (L_{g'} (f \star k))(g)
\]
This proves exact equivariance under arbitrary group transformations without loss of spatial orientation alignment.

### Appendix B: Variational Autoencoder ELBO Derivation
The marginal log-likelihood of observation $x$ given generative parameters $\theta$ is:
\[
\log p_\theta(x) = \log \int p_\theta(x, z) dz
\]
Introducing an arbitrary variational posterior distribution $q_\phi(z|x)$ over the latent variables $z$:
\[
\log p_\theta(x) = \log \int q_\phi(z|x) \frac{p_\theta(x, z)}{q_\phi(z|x)} dz
\]
Applying Jensen's inequality for concave logarithm function:
\[
\log p_\theta(x) \ge \int q_\phi(z|x) \log \frac{p_\theta(x, z)}{q_\phi(z|x)} dz = \mathbb{E}_{q_\phi(z|x)} \left[ \log \frac{p_\theta(x|z) p(z)}{q_\phi(z|x)} \right]
\]
Expanding the expectation into reconstruction and regularization terms:
\[
\mathcal{L}_{ELBO}(\theta, \phi; x) = \mathbb{E}_{q_\phi(z|x)} [\log p_\theta(x|z)] - D_{KL}(q_\phi(z|x) \parallel p(z))
\]
The Kullback-Leibler divergence measures the information loss when approximating the true intractable posterior $p_\theta(z|x)$ with the encoder distribution $q_\phi(z|x)$.

### Appendix C: Hamiltonian Monte Carlo Phase Space Dynamics
In Bayesian Neural Networks, sampling from weight posterior $p(w|D)$ is cast as simulating Hamiltonian dynamics on joint phase space $(w, p)$ where $w$ represents position (weights) and $p$ represents momentum vectors:
\[
H(w, p) = U(w) + K(p) = - \log p(w, D) + \frac{1}{2} p^T M^{-1} p
\]
Hamilton's equations of motion govern the Hamiltonian trajectory:
\[
\frac{dw}{dt} = \frac{\partial H}{\partial p} = M^{-1} p
\]
\[
\frac{dp}{dt} = -\frac{\partial H}{\partial w} = -\nabla_w U(w) = \nabla_w \log p(w, D)
\]
Discretizing these continuous differential equations using the symplectic leapfrog integrator ensures volume conservation in phase space and stable trajectory simulation over thousands of steps.

### Appendix D: Normalizing Flow Change of Variables Theorem
Let $x \sim p_X(x)$ be a random variable transformed via an invertible, differentiable mapping $z = f(x)$ with inverse $x = f^{-1}(z) = g(z)$. By the conservation of total probability mass in an infinitesimal volume element:
\[
p_X(x) dx = p_Z(z) dz
\]
In multi-dimensional spaces, the change in volume is governed by the absolute determinant of the Jacobian matrix $J_f(x) = \frac{\partial f}{\partial x}$:
\[
p_X(x) = p_Z(f(x)) \left| \det \frac{\partial f(x)}{\partial x} \right|
\]
Taking the logarithm yields the fundamental objective function for maximum likelihood training of normalizing flows:
\[
\log p_X(x) = \log p_Z(f(x)) + \log \left| \det \frac{\partial f(x)}{\partial x} \right|
\]
For a composition of $K$ sequential invertible transformations $f = f_K \circ f_{K-1} \circ \dots \circ f_1$, the log-determinant expands as a sum across layers:
\[
\log \left| \det \frac{\partial f}{\partial x} \right| = \sum_{k=1}^K \log \left| \det \frac{\partial f_k}{\partial z_{k-1}} \right|
\]

### Appendix E: Importance Weighted Autoencoder (IWAE) Bound Monotonicity
For any integer $K \ge 1$, the IWAE objective is defined as:
\[
\mathcal{L}_K = \mathbb{E}_{z^{(1)},\dots,z^{(K)} \sim q(z|x)} \left[ \log \frac{1}{K} \sum_{k=1}^K w_k \right]
\]
where $w_k = \frac{p(x, z^{(k)})}{q(z^{(k)}|x)}$. As $K$ increases, the Monte Carlo estimate of the marginal likelihood becomes a tighter lower bound. By Jensen's inequality and the properties of order statistics, $\mathcal{L}_{K+1} \ge \mathcal{L}_K$, and in the limit $K \to \infty$, $\mathcal{L}_K$ converges monotonically to the true marginal log-likelihood $\log p(x)$ under mild regularity conditions.

### Appendix F: Bayes-by-Backprop Local Reparameterization Gradient Variance
In mean-field variational inference, computing gradients of the expected lower bound with respect to variational parameters $\theta = (\mu, \rho)$ via score-function estimators suffers from high variance. The local reparameterization trick transforms weight-space noise into pre-activation activation noise. Let activation $a_i = \sum_j w_{ij} x_j$ where $w_{ij} \sim \mathcal{N}(\mu_{ij}, \sigma_{ij}^2)$. Because a linear combination of independent Gaussians is itself Gaussian, the pre-activation $a_i$ is distributed as:
\[
a_i \sim \mathcal{N}\left(\gamma_i, \delta_i^2\right), \quad \gamma_i = \sum_j \mu_{ij} x_j, \quad \delta_i^2 = \sum_j \sigma_{ij}^2 x_j^2
\]
Sampling directly at the activation level rather than the weight level reduces gradient variance by a factor proportional to the fan-in of the layer, drastically accelerating convergence and stabilizing training.

### Appendix G: Conformal Prediction Coverage Guarantees
Let $(X_1, Y_1), \dots, (X_n, Y_n)$ be exchangeable calibration data points and $(X_{n+1}, Y_{n+1})$ a test point. Given a nonconformity score function $s(x, y)$, the calibration scores are computed as $R_i = s(X_i, Y_i)$ for $i \in \{1, \dots, n\}$. The empirical quantile $\hat{q}$ is chosen as the $\lceil (n+1)(1-\alpha) \rceil / n$-th quantile of the calibration scores $\{R_1, \dots, R_n\}$. The prediction set for a test input $X_{n+1}$ is defined as:
\[
C(X_{n+1}) = \{ y : s(X_{n+1}, y) \le \hat{q} \}
\]
By exchangeability, the probability of marginal coverage is exactly guaranteed:
\[
P(Y_{n+1} \in C(X_{n+1})) \ge 1 - \alpha
\]
This distribution-free guarantee holds for any black-box underlying predictor without requiring restrictive parametric assumptions on the error distribution.
