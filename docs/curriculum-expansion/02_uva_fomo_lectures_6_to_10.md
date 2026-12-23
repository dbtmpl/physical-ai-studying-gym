# UvA FoMo Curriculum Expansion: Lectures 6 to 10 Analysis

## 1. Header and Scope Covered

This report analyzes lectures 6 through 10 of the University of Amsterdam Foundation Models (FoMo) 2026 course. All slides, derivations, architectural diagrams, and ethical frameworks were read in full chunks and cross-referenced against the existing 51 labs inventory of the Physical AI Studying Gym.

- **Lecture 6:** `UvA-FoMo/Lecture6-UvA-FoMo2026.pdf` (155 pages) - Diffusion Models: From Noise to Images
- **Lecture 7:** `UvA-FoMo/Lecture7-UvA-FoMo2026.pdf` (76 pages) - MoE Scaling and Test-Time Scaling
- **Lecture 8a:** `UvA-FoMo/Lecture8a-UvA-FoMo2026.pdf` (27 pages) - Regulating Foundation Models
- **Lecture 8b:** `UvA-FoMo/Lecture8b-UvA-FoMo2026.pdf` (52 pages) - Ethics and Artificial Intelligence
- **Lecture 9:** `UvA-FoMo/Lecture9-UvA-FoMo2026.pdf` (59 pages) - Hyperbolic Foundation Models
- **Lecture 10:** `UvA-FoMo/Lecture10-UvA-FoMo2026.pdf` (89 pages) - From Word to World Models

---

## 2. Detailed Per-Unit Analysis

### Unit 6: Diffusion Models, Score-Based Generative Models and Rectified Flows

- **Unit Title and Core Problem:** Diffusion Models and Continuous-Time Generative Transport. Learners explore how iterative refinement from isotropic Gaussian noise to complex data distributions overcomes mode collapse in generative adversarial networks and intractable density estimation in variational autoencoders.
- **First-Principles Buildup and Key Equations:**
  - Forward stochastic differential equation governed by drift \(f(x, t)\) and diffusion coefficient \(g(t)\): 
    \[dx = f(x, t)dt + g(t)dw\]
  - Reverse-time stochastic differential equation derived by Anderson (1982) running backward in time from \(T\) to \(0\): 
    \[dx = \left[f(x, t) - g(t)^2 \nabla_x \log p_t(x)\right] dt + g(t) d\bar{w}\]
  - Denoising score matching objective expectation over noise levels and data points: 
    \[\mathbb{L}_{SM} = \mathbb{E}_{t, x_0, x_t} \left[\| s_\theta(x_t, t) - \nabla_{x_t} \log p_{t|0}(x_t | x_0) \|^2\right]\]
  - Flow Matching and Rectified Flow velocity field regression matching straight lines between noise and data: 
    \[\mathbb{L}_{FM} = \mathbb{E}_{t, x_0, x_1} \left[\| v_\theta(x_t, t) - (x_1 - x_0) \|^2\right]\] where \(x_t = (1 - t)x_0 + t x_1\).
  - Probability flow ordinary differential equation connecting score functions to deterministic sampling trajectories: 
    \[dx = \left[f(x, t) - \frac{1}{2} g(t)^2 \nabla_x \log p_t(x)\right] dt\]
  - Variance preserving versus variance exploding stochastic differential equations.
  - Consistency models and distillation techniques enabling single-step or few-step sampling by enforcing self-consistency along ODE trajectories.
- **Taxonomy Bucket:** `Generative Models, Diffusion & Discrete Sampling`
- **Overlap Check vs. Existing 51 Labs:** `PARTIAL_OVERLAP (0.2, 1.11)` - Lab 0.2 covers flow matching versus mean squared error on simple two-dimensional toy trajectories, and Lab 1.11 covers rollout stability and tempoGAN metrics. However, Lecture 6 introduces full continuous-time score-based SDEs, probability flow ODEs, and straight-line rectified flows for high-dimensional image and video synthesis.
- **Interactive Visualization and Manipulation Ideas:**
  - Interactive SDE drift and diffusion coefficient sliders to watch sample paths diverge or converge across time horizons.
  - Side-by-side comparison of score matching vector fields versus Rectified Flow straight vector fields.
  - Draggable noise schedule parameters controlling signal-to-noise ratio degradation across diffusion timesteps.
  - Real-time denoising trajectory animator showing score vectors guiding noisy points toward complex data manifolds.

### Unit 7: Mixture of Experts (MoE) Scaling and Test-Time Scaling

- **Unit Title and Core Problem:** Sparse Mixture of Experts Routing and Inference Compute Scaling. Learners examine how conditional computation scales parameter counts without proportional floating point operations increases, and how test-time search and verification transcend static training compute limits.
- **First-Principles Buildup and Key Equations:**
  - Router gating function with top-k selection and routing noise injection: 
    \[g(x) = \text{Softmax}\left(\text{TopK}(H(x), k)\right)\]
  - Auxiliary load balancing loss to prevent routing collapse and dead experts: 
    \[\mathcal{L}_{aux} = \alpha \cdot N \sum_{i=1}^N f_i P_i\] where \(f_i\) is fraction of tokens routed to expert \(i\) and \(P_i\) is mean routing probability.
  - Expert capacity factor constraint and dropped token handling during high congestion phases: 
    \[C = \frac{\text{Tokens per Batch} \times k}{\text{Number of Experts}} \times \text{Capacity Factor}\]
  - Test-time scaling compute allocation: Evaluating multiple reasoning trajectories via process reward models and outcome reward models to scale effective inference compute.
  - Compute-optimal scaling laws balancing training tokens versus active parameter counts per token.
  - Verification-guided generation, tree search over thought spaces, and self-correction loops.
- **Taxonomy Bucket:** `Deep Architectures, Optimization & Scaling Systems`
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - The existing 51 labs inventory contains no dedicated lab on MoE routing load balancing dynamics, expert capacity overflow mitigation, or test-time compute scaling laws with process reward verification.
- **Interactive Visualization and Manipulation Ideas:**
  - Interactive MoE router dashboard showing token dispatch across experts with live visualization of routing collapse and auxiliary loss correction.
  - Test-time search tree visualizer where learners adjust compute budgets (number of rollout samples versus search depth) and observe accuracy gains.
  - Capacity factor slider demonstrating token dropping phenomena when expert queues overflow.

### Unit 8a & 8b: Regulating Foundation Models, Safety and Ethics

- **Unit Title and Core Problem:** Regulatory Compliance, Risk Tiering and Ethical Alignment for Foundation Models. Learners analyze the European Union Artificial Intelligence Act classification framework (unacceptable, high, systemic, minimal risk), General-Purpose Artificial Intelligence model obligations, watermarking, copyright, and adversarial red-teaming.
- **First-Principles Buildup and Key Equations:**
  - Systemic risk threshold computation: Cumulative training compute exceeding \(10^{25}\) floating point operations or frontier capabilities requiring mandatory evaluations and incident reporting.
  - Adversarial robustness and watermarking detection efficacy metrics: False positive rate versus false negative rate under message distortion attacks.
  - Copyright attribution metrics and training data auditing protocols.
  - Alignment loss formulations including reinforcement learning from human feedback, direct preference optimization, and constitutional artificial intelligence safety guardrails.
  - Red-teaming coverage metrics and vulnerability discovery rates across model generations.
- **Taxonomy Bucket:** `ML Theory & Probabilistic Inference`
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - Regulatory frameworks, Artificial Intelligence Act compliance thresholds, and ethical alignment auditing are entirely absent from the technical engineering labs.
- **Interactive Visualization and Manipulation Ideas:**
  - European Union Artificial Intelligence Act risk classifier wizard where learners input model parameters, deployment sector, and compute scale to determine legal compliance obligations.
  - Watermark robustness simulator injecting noise into generated outputs to test detection recovery curves.
  - Preference alignment trade-off dashboard balancing helpfulness versus harmlessness scores.

### Unit 9: Hyperbolic Foundation Models and Hierarchical Representations

- **Unit Title and Core Problem:** Non-Euclidean Representation Learning in Hyperbolic Space. Learners explore why tree-like semantic hierarchies and vision-language taxonomies suffer severe distortion in Euclidean spaces and how Poincaré ball and Lorentz models resolve this.
- **First-Principles Buildup and Key Equations:**
  - Poincaré ball metric tensor scaling Euclidean distance near the boundary: 
    \[g_x^{\mathbb{D}} = \left(\frac{2}{1 - \|x\|^2}\right)^2 g^{Euclidean}\]
  - Distance in the Poincaré ball model: 
    \[d(\mathbb{u}, \mathbb{v}) = \text{arcosh}\left(1 + 2 \frac{\|\mathbb{u} - \mathbb{v}\|^2}{(1 - \|\mathbb{u}\|^2)(1 - \|\mathbb{v}\|^2)}\right)\]
  - Exponential and logarithmic maps for projecting Euclidean gradient updates into hyperbolic manifolds.
  - Lorentz model inner product and hyperboloid mass shell constraint: 
    \[\langle x, y \rangle_L = -x_0 y_0 + \sum_{i=1}^n x_i y_i = -1\]
  - Hyperbolic neural network layers including Möbius matrix multiplication and Möbius addition.
  - Hierarchical capacity theorems proving exponential volume growth of hyperbolic space versus polynomial growth of Euclidean space.
- **Taxonomy Bucket:** `Geometric, Dynamical & Causal DL`
- **Overlap Check vs. Existing 51 Labs:** `NET_NEW` - While Pillar 4 covers special Euclidean and special orthogonal Lie groups for rigid body motions, hyperbolic geometry (Poincaré ball and Lorentz models) for semantic hierarchies and vision-language embeddings is entirely net-new.
- **Interactive Visualization and Manipulation Ideas:**
  - Interactive Poincaré disk visualization where learners drag hierarchical nodes and observe how hyperbolic distance expands exponentially near the boundary.
  - Side-by-side embedding distortion comparison (stress and mean average precision) between Euclidean and hyperbolic vector spaces.
  - Hierarchical tree embedding explorer showing parent-child distance preservation across manifolds.

### Unit 10: From Word to World Models

- **Unit Title and Core Problem:** Evolution from Static Word Embeddings to Predictive World Models and Embodied Simulation. Learners trace the conceptual lineage from Word2Vec and Transformers to joint embedding predictive architectures and physical world simulators.
- **First-Principles Buildup and Key Equations:**
  - Skip-gram objective with negative sampling: 
    \[\mathcal{L}_{SG} = -\sum_{t=1}^T \sum_{-c \le j \le c, j \ne 0} \log P(w_{t+j} | w_t)\]
  - Joint Embedding Predictive Architecture latent prediction loss: 
    \[\mathcal{L}_{JEPA} = \| s_\theta(z_x) - \text{stop\_grad}(z_y) \|^2\]
  - Predictive world model objective for physical state evolution: 
    \[\hat{s}_{t+1} = f_\theta(s_t, a_t)\] trained on video and action streams.
  - Transformer attention mechanisms and scaling behavior across token modalities.
  - Latent dynamics models for physical interaction planning and model predictive control in robotics.
  - Spatial tokenization of video streams for transformer-based physical world simulators.
- **Taxonomy Bucket:** `Spatial Computer Vision & World Models`
- **Overlap Check vs. Existing 51 Labs:** `PARTIAL_OVERLAP (4.3, 4.7)` - Labs 4.3 and 4.7 cover recurrent state space models, visual joint embedding predictive architectures, and tokenizers. Lecture 10 unifies the broader historical and architectural arc from static lexical representations to large-scale generative world models.
- **Interactive Visualization and Manipulation Ideas:**
  - Interactive latent space explorer showing how semantic word relationships evolve into video-level physical world prediction latents.
  - Action-conditioned world model rollout simulator allowing learners to perturb control inputs and observe predicted future frames.
  - Transformer attention weight visualizer across text, image, and video modalities.

---

## 3. Candidate New Labs Synthesis Table

| Proposed Slug | Title | Foundational vs Applied | Concepts Combined | Prerequisite Labs | Downstream Labs It Informs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `continuous-score-sdes-rectified-flow` | Continuous Score SDEs and Rectified Flow Transport | Foundational | SDE reverse time, score matching, straight-line optimal transport | `0.2`, `0.5` | `1.11`, `4.7` |
| `moe-routing-load-balancing-dynamics` | MoE Routing Load Balancing and Test-Time Scaling | Applied | Gated routers, auxiliary entropy loss, process reward verification | `0.9` | `5.7` |
| `hyperbolic-poincare-vision-hierarchy` | Hyperbolic Poincaré Ball Embeddings for Semantic Hierarchies | Foundational | Non-Euclidean geometry, Poincaré metric, hierarchical vision-language trees | `4.4` | `5.2`, `5.3` |
| `world-models-jepa-latent-prediction` | Joint Embedding Predictive Architectures for Physical World Modeling | Applied | JEPA latent prediction, action-conditioned rollouts, video tokenization | `4.3`, `4.7` | `5.3`, `5.6` |
