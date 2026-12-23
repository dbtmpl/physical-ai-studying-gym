# Physical AI Studying Gym

[![CI](https://github.com/dbtmpl/physical-ai-studying-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/dbtmpl/physical-ai-studying-gym/actions/workflows/ci.yml)
**Live site:** https://dbtmpl.github.io/physical-ai-studying-gym/

An interactive visual studying gym with **86 browser-native numerical simulation labs** organized into a two-tier, **12-pillar curriculum** spanning fundamental theory (physics, statistical ML theory, generative/diffusion modeling, geometric mechanics, and sequential decision making) and frontier domains (LLMs and foundation models, spatial computer vision, CFD, differentiable CAD, contact-rich solid mechanics, 3D/4D world models, and vision-language-action policies). Every lab pairs textbook-style visual intros, concept bridges, guided interactive lessons (`Check`, `Why?`, and `Continue`), and 5+ end-of-lab mastery quiz questions with an open-ended Sandbox mode, collapsible Deep Dive literature notes, and responsive desktop, tablet, and mobile touch controls (including 2-finger pinch-to-zoom).

## Curriculum (Two Tiers, 12 Pillars, 86 Labs)

### Tier I: Fundamental Theory Core (34 Labs)

| Pillar | Labs | Core Topics |
| --- | ---: | --- |
| `F0` Cross-Pillar Physical & Mathematical Foundations | 12 | Conservation laws, Leray projection, flow matching, adjoints, PDE archetypes, symplectic integrators, spectral bias, PINNs vs. differentiable physics, SIP & half-inverse gradients, DP PDE control vs. PPO RL, imitation learning, and GPU roofline kernels |
| `F1` Statistical Learning Theory & Optimization | 8 | Bayes decision theory and KL divergence, Gaussian precision and exponential families, bias-variance and Laplace evidence, kernels/SVM duality and ARD GPs, graphical models and belief propagation, EM/variational inference and PPCA, MDN/BNN/ensembles, and InfoNCE contrastive learning / PGD |
| `F2` Generative Modeling, Score & Diffusion | 6 | MCMC/HMC/EBM/Langevin dynamics, hierarchical VAEs/IWAE/flow priors, score SDEs/probability-flow/CFG/DiT, autoregressive and masked discrete diffusion, Gumbel-Softmax and subset sampling, and Sinkhorn-Birkhoff optimal transport permutations |
| `F3` Geometric Mechanics & Dynamical Systems | 5 | Group convolutions and steerable irreps, message-passing GNNs and spectral oversmoothing, hyperbolic Poincare/Lorentz geometry, neural ODEs/adjoints/SINDy discovery, and causal SCM interventions / CITRIS |
| `F4` Sequential Decision Making & RL | 3 | HMM forward-backward/Kalman/RTS smoothing, MDP Bellman/TD/GAE actor-critic, and meta-learning (ProtoNet, MAML, bilevel optimization) |

### Tier II: Domain & Frontier Pillars (52 Labs)

| Pillar | Labs | Core Topics |
| --- | ---: | --- |
| `P1` Continuum Physics, CFD & Neural Operators | 12 | Compressible Mach flow, y+ boundary layers, airfoil separation, turbomachinery choking, FVM/FDM/LBM, TVD flux limiters, turbulence closures, Lagrangian DFSPH & CConv particles, neural operators, generative turbulence, Diffusion Graph Nets (`W2`), and rollout stability / ACDM / tempoGAN / LSiM metrics |
| `P2` Differentiable CAD, Geometry & Inverse Design | 6 | B-Rep/NURBS winding, adversarial Jacobians, TRMM, SDF/Eikonal/SIMP topology optimization, Bayesian Pareto optimization, probabilistic inverse physics (Bayesian UQ, RealNVP flows, SMDP), and agentic CAD GRPO |
| `P3` Contact-Rich Solid Mechanics, Crash & Solvers | 6 | Elastoplasticity, contact gradient wall, Mohr's circle and locking, thin-shell buckling and plastic hinges, time integrators, and crash surrogates |
| `P4` 3D/4D Neural Representations & World Models | 8 | SO(3) Lie algebra, SE(3) VIO drift, EKF/factor-graph SLAM, TSDF/NeRF/3DGS/4DGS, JEPA/RSSM/video world models, and sim-to-real sensor physics |
| `P5` Embodied VLMs, VLAs & World-Action Models | 7 | Manipulator dynamics and DLS IK, impedance peg-in-hole, visuotactile slip, ACT/Diffusion Policy lineage, VLM-to-flow VLA RTC, world-action synthesis, and edge split-compute |
| `P6` Foundation Models, Language & Reasoning | 9 | Transformer attention/RoPE/GQA, Chinchilla scaling and muP, 5D parallelism and ZeRO/FSDP, SSMs/Mamba/DeltaNet, sparse MoE routing, serving (PagedAttention, speculative decoding, AWQ, LoRA), RLHF/Boltzmann/DPO alignment, reasoning/RLVR/test-time compute/adaptive depth, and multimodal VLMs/RAG/ReAct agents/SAE interpretability |
| `P7` Spatial Computer Vision & Perception | 4 | ViT/DETR Hungarian set matching/DINOv2 centering/CLIP open-vocab grounding, Potts/CRF masks/SAM prompting/SAM 2 video memory, sparse 3D voxel convolutions/LSS BEV/LiDAR fusion, and generative depth ensembles/active next-best-view EIG/closed-loop bootstrap evaluation |

## Numerical Conformance

Solvers run directly in TypeScript inside the browser with no backend required. The suite runs **31 Vitest test files** covering analytical checks, **30/30 Python conformance fixtures** in `conformance/`, content/KaTeX/pedagogy lints, and desktop + mobile programmatic canvas anti-overlap audits across all 86 labs.

## Development

```bash
pnpm install
pnpm dev         # local dev server
pnpm typecheck   # TypeScript strict check
pnpm test        # Vitest unit, content lint, layout audit & 30/30 conformance tests
pnpm build       # production bundle
pnpm test:e2e    # Playwright desktop, tablet, and mobile suite (86 labs)
```
