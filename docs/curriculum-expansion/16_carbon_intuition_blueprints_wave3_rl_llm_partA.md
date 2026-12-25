# Wave 3 Carbon Intuition & Zero-Orphan-Concept Blueprints: Pillar F4 (`R.1` to `R.4`) and Pillar P6 Part A (`L.1` to `L.7`)

This document records the Carbon Orchestrator's pedagogical structure, symbol glossary, concept-relationship bridges, and train of argument for Pillar `F4` (RL, Sequential & Meta-Decision Making, Labs `R.1` to `R.4`) and Pillar `P6` Part A (LLMs & Foundation Models, Labs `L.1` to `L.7`).

## Global Hygiene Rules

- Zero em-dashes (`U+2014`) and zero disguised spaced dashes (spaced double hyphens or spaced en-dashes) anywhere.
- Zero nested `$...$` inside `**bold**` or `*italic*`, and zero `$...$` inside backticks.
- Zero raw `$...$` inside unparsed plain-text fields (`title`, `shortTitle`, `subtitle`, `controls[].label`, `presets[].label`, `presets[].description`, `introPages[].title`, `introPages[].kicker`, `steps[].title`, `bridgePages[].title`, `bridgePages[].kicker`, `masteryQuiz[].title`, `masteryQuiz[].kicker`).
- Zero raw `\(...\)` or `\[...\]` delimiters; zero inline `[@citeKey]` outside `diveDeeper`.
- Zero leaked camelCase control keys in user prose.
- Every `introPages[k].body`, `bridgePages[k].body`, and `steps[k].body` targets 4 to 6 fluent sentences (`340` to `700` characters).
- Every `step.whyExplanation` is `180` to `420` characters with word-level Jaccard similarity `< 0.65` versus `step.body`.

## R.1: HMM Forward-Backward, Viterbi, Kalman Filter & RTS Smoother (`labR1HmmKalmanRts.ts`)

- `intro-1` / `intro-2` / `step-1`: HMM across `K = 3` hidden zones over `T = 10` steps with switch probability, scaled forward messages `α_t(s)` (preventing underflow and accumulating exact log-evidence), backward messages `β_t(s)`, and smoothed posterior marginals `γ_t(s)`.
- `intro-3`: Why per-step marginals can conflict vs. Viterbi max-sum recursion and backtracking pointers yielding the single most probable trajectory.
- `intro-4` / `bridge-2` / `step-2` / `bridge-3` / `step-3`: Continuous 1D position-velocity state space, process noise `Q` inflating `P`, sensor noise `R`, and Kalman gain `P / (P + R)`.
- `intro-5` / `bridge-4` / `step-4`: Causal forward Kalman filtering vs. backward Rauch-Tung-Striebel (RTS) smoothing shrinking the purple `95%` uncertainty envelope.

## R.2: MDPs, Bellman Backup, TD(lambda), GAE & Actor-Critic (`labR2MdpBellmanTdGae.ts`)

- `intro-1` / `intro-2` / `step-1` / `bridge-2` / `step-2`: Full MDP tuple `(S, A, P, R, γ)`, state value `V(s)`, synchronous Bellman optimality contraction, and discount effective horizon `1 / (1 - γ)`.
- `intro-3` / `intro-4` / `bridge-3` / `step-3` / `bridge-4` / `step-4`: Monte Carlo (`λ = 1`, zero bias, high variance) vs. TD(0) bootstrapping (`λ = 0`, low variance, initial bias) via TD residual `δ_t`, unified by GAE exponential blending around `λ in [0.4, 0.7]`.
- `intro-5` / `bridge-5` / `step-5`: Actor (softmax policy) and Critic (`V(s)`), explaining unbiased variance reduction by centering policy updates on TD advantage `δ_t`.

## R.3: Meta-Learning: ProtoNets, MAML & Bilevel Adaptation (`labR3MetaProtoNetMaml.ts`)

- `intro-1`: Few-shot episodes, support set (`4` examples per class across `3` terrain hazards), and query point.
- `intro-2` / `step-1` / `bridge-2` / `step-2`: ProtoNets diamond centroids `c_k` and why negative squared Euclidean distance cancels `||x||^2` to carve straight-edged Voronoi cells.
- `intro-3` / `intro-4` / `bridge-3` / `step-3`: Why joint compromise pretraining stalls vs. MAML bilevel optimization (inner support-set adaptation steps, outer query-loss meta-update).
- `intro-5` / `bridge-4` / `step-4`: Why differentiating through inner gradients invokes the Hessian factor `(I - α ∇^2 L)`, comparing FOMAML against exact Hessian-vector MAML.

## R.4: Particle Filters, SMC & Multimodal Robot Localization (`labR4ParticleFiltersSmcLocalization.ts`)

- `intro-1` / `step-1`: Extended Kalman Filter (EKF) unimodal trap in a 12-meter hallway with three identical doors (`2, 6, 9 m`) vs. trimodal Sequential Monte Carlo (SMC) particle cloud.
- `intro-2` / `intro-3` / `bridge-2` / `step-2`: Predict-weight-normalize cycle, weight degeneracy without resampling, and Effective Sample Size `N_eff = 1 / sum w_i^2`.
- `intro-4` / `bridge-3` / `step-3` / `bridge-4` / `step-4`: Systematic comb resampling, sample impoverishment cured by roughening motion jitter, and symmetry breaking at the unique `11.4 m` end wall.

## L.1: Transformers, Causal Attention, RoPE, SwiGLU & GQA (`labL1TransformerRopeGqa.ts`)

- `intro-1` / `step-1`: Query, Key, Value intuition and why `d_k = 128` dot-product variance spikes softmax into zero-entropy cliffs until divided by `sqrt(d_k)`.
- `intro-2` / `bridge-2` / `step-2`: Parallel training vs. causal `-∞` upper-triangular masking preventing future-token cheating.
- `intro-3` / `intro-4` / `bridge-3-norm` / `step-3`: Post-LN vanishing gradients vs. Pre-RMSNorm residual identity highway, plus SiLU and parameter-matched `8d/3` SwiGLU gating.
- `intro-5` / `bridge-4a` / `bridge-4b` / `step-4` / `bridge-5` / `step-5`: Complex-plane 2D RoPE relative-offset invariance (`m - n`, error `< 1e-12`) and GQA / MQA KV-cache compression (`4x` to `32x`).

## L.2: Scaling Laws, Chinchilla Compute-Optimal Frontiers & muP (`labL2ChinchillaScalingMup.ts`)

- `intro-1` / `step-1`: `C ≈ 6ND` derivation (`2` forward + `4` backward FLOPs per param-token) and isoFLOP U-curve trading parameters `N` against tokens `D`.
- `intro-2` / `bridge-2` / `step-2`: Why Kaplan under-trained large models (`N ~ C^0.73`) vs. Chinchilla equal scaling (`N, D ~ C^0.5`, roughly `20 tokens/param`).
- `intro-3` / `intro-4` / `bridge-3` / `step-3`: Width explosion in Standard Parametrization vs. zero-shot learning-rate transfer under Maximal Update Parametrization (`muP`).
- `intro-5` / `bridge-4` / `step-4`: Smooth power-law token loss vs. sharp `p^K` multi-step exact-match emergence knees.

## L.3: Distributed 5D Parallelism, ZeRO/FSDP Sharding & Pipeline Bubbles (`labL3Distributed5dZeroFsdp.ts`)

- `intro-1` / `step-1`: Exact `16 bytes/param` mixed-precision breakdown (`2B` weights, `2B` grads, `12B` FP32 AdamW state) shattering an `80 GiB` H100.
- `intro-2` / `bridge-2` / `step-2`: Data parallelism vs. ZeRO/FSDP Stages 1, 2, and 3 collective sharding across `N_dp` ranks.
- `intro-3` / `bridge-3` / `step-3`: Tensor parallelism, ring context parallelism, and activation checkpointing relieving long-context sequence activation HBM.
- `intro-4` / `bridge-4` / `step-4` / `intro-5` / `bridge-5` / `step-5`: `1F1B` pipeline microbatching bubble fraction `(p - 1)/(m + p - 1)` and inter-node bandwidth bounding Model FLOPs Utilization (MFU).

## L.4: Linear Attention, Selective SSMs (Mamba), DeltaNet & Test-Time Training (`labL4SubquadraticSsmMambaDeltanet.ts`)

- `intro-1` / `bridge-2` / `step-2`: Quadratic `O(L^2 d)` attention vs. linear `O(L N d)` SSM FLOP crossover shifted by state capacity `N`.
- `intro-2` / `intro-3` / `step-1` / `bridge-5` / `step-5`: Fixed-decay LTI blurring under zero-order hold vs. Mamba input-dependent selective gating (`Δ_t, B_t, C_t`).
- `intro-4` / `bridge-3` / `step-3`: Additive linear-attention outer-product crosstalk vs. DeltaNet error-correcting overwrite updates.
- `intro-5` / `bridge-4` / `step-4`: Test-Time Training (TTT) turning recurrent state into a nonlinear fast-weight network updated via online inner gradient descent.

## L.5: Sparse Mixture-of-Experts, Load Balancing & Hybrid Layers (`labL5SparseMoeRoutingHybrids.ts`)

- `intro-1` / `intro-2` / `bridge-2` / `step-2`: 8-specialist triage desk analogy, Top-2 (`0.250` active FFN FLOPs) vs. Switch Top-1 (`0.125`).
- `intro-3` / `intro-4` / `step-1`: Rich-get-richer routing collapse and Switch auxiliary loss multiplying hard fraction `f_i` by differentiable mean router probability `P_i`.
- `bridge-3` / `step-3` / `bridge-4` / `step-4`: Fixed hardware Capacity Factor buffers vs. dropped tokens, and router temperature softening token-expert heatmaps.
- `intro-5` / `bridge-5` / `step-5`: Hybrid Attention-SSM-MoE stacks cutting 128K KV cache by `75%` while keeping long-range recall above `90%`.

## L.6: LLM Inference Serving: Roofline, PagedAttention & Speculative Decoding (`labL6LlmServingPagedSpecPtq.ts`)

- `intro-1` / `intro-2` / `step-1` / `bridge-2` / `step-2`: Recipe-book analogy, arithmetic intensity (`1.0 FLOP/B` decode vs. `512 FLOP/B` prefill), `295 FLOP/B` H100 roofline ridge point, and batching up the bandwidth slope.
- `intro-3` / `intro-4` / `bridge-3` / `step-3`: Internal fragmentation (`> 70%` padding waste) vs. virtual-memory `16-token` PagedAttention blocks (`< 10%` waste).
- `intro-5` / `bridge-4` / `step-4`: Draft-and-verify speculative decoding with lossless rejection sampling achieving `>= 2.2x` speedup at high acceptance `α`.

## L.7: Alignment: Bradley-Terry Rewards, KL-Regularized RLHF & DPO (`labL7RlhfBoltzmannDpo.ts`)

- Fix literal `$` inside backticks on `intro-1` (`Concise`, `y_w`, `y_l`, `Fluff`).
- `intro-1` / `intro-5` / `bridge-2` / `step-2`: Proxy reward gaming and Goodhart's Law Pareto peak between proxy score and true human utility.
- `intro-2`: Pairwise preference ranking modeled via Bradley-Terry logistic win probability `σ(r(x, y_w) - r(x, y_l))`.
- `intro-3` / `bridge-1` / `step-1`: KL-regularized RLHF objective, closed-form Boltzmann policy `π*`, inverse-temperature role of `β`, and intractable partition function `Z(x)`.
- `intro-4` / `bridge-3` / `step-3`: Exact two-step DPO cancellation of `Z(x)` turning RLHF into binary logistic loss over log-probability ratio margin `Δ`.
