# Physical AI Studying Gym

[![CI](https://github.com/dbtmpl/physical-ai-studying-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/dbtmpl/physical-ai-studying-gym/actions/workflows/ci.yml)
**Live site:** https://dbtmpl.github.io/physical-ai-studying-gym/

An interactive visual studying gym with **51 browser-native numerical simulation labs** covering continuum physics, CFD, neural operators, differentiable physics, scale-invariant gradients, probabilistic inverse flows, differentiable CAD, contact-rich solid mechanics, 3D/4D world models, and vision-language-action policies. Every lab pairs textbook-style visual intros, concept bridges, guided interactive lessons (`Check`, `Why?`, and `Continue`), and 5+ end-of-lab mastery quiz questions with an open-ended Sandbox mode, collapsible Deep Dive literature notes, and responsive desktop, tablet, and mobile touch controls (including 2-finger pinch-to-zoom).

## Curriculum

| Section | Labs | Core Topics |
| --- | ---: | --- |
| `0` Cross-Pillar Physical & Mathematical Foundations | 12 | Conservation laws, Leray projection, flow matching, adjoints, PDE archetypes, symplectic integrators, spectral bias, PINNs vs. differentiable physics & Solver-in-the-Loop, SIP & Half-Inverse Gradients, DP PDE control vs. PPO RL, imitation learning, and GPU roofline kernels |
| `P1` Continuum Physics, CFD & Neural Operators | 12 | Compressible Mach flow, y+ boundary layers, airfoil separation, turbomachinery choking, FVM/FDM/LBM, TVD flux limiters, turbulence closures, Lagrangian DFSPH & antisymmetric CConv particles, neural operators, generative turbulence, Diffusion Graph Nets (`W₂`), and rollout stability / ACDM / tempoGAN / LSiM metrics |
| `P2` Differentiable CAD, Geometry & Inverse Design | 6 | B-Rep/NURBS winding, adversarial Jacobians, TRMM, SDF/Eikonal/SIMP topology optimization, Bayesian Pareto optimization, probabilistic inverse physics (Bayesian UQ, RealNVP flows, SMDP), and agentic CAD GRPO |
| `P3` Contact-Rich Solid Mechanics, Crash & Solvers | 6 | Elastoplasticity, contact gradient wall, Mohr's circle and locking, thin-shell buckling and plastic hinges, time integrators, and crash surrogates |
| `P4` 3D/4D Neural Representations & World Models | 8 | SO(3) Lie algebra, SE(3) VIO drift, EKF/factor-graph SLAM, TSDF/NeRF/3DGS/4DGS, JEPA/RSSM/video world models, and sim-to-real sensor physics |
| `P5` Embodied VLMs, VLAs & World-Action Models | 7 | Manipulator dynamics and DLS IK, impedance peg-in-hole, visuotactile slip, ACT/Diffusion Policy lineage, VLM-to-flow VLA RTC, world-action synthesis, and edge split-compute |

## Numerical Conformance

Solvers run directly in TypeScript inside the browser with no backend required. The suite in `conformance/` runs **30/30 solver parity checks** against analytical solutions and pre-generated Python reference fixtures covering continuum mechanics, CFD, differentiable physics adjoints, SVD half-inverse gradients, CConv momentum conservation, RealNVP/Wasserstein-2, geometry, contact dynamics, estimation, and policy control.

## Development

```bash
pnpm install
pnpm dev         # local dev server
pnpm typecheck   # TypeScript strict check
pnpm test        # Vitest unit, content lint, and 30/30 conformance tests
pnpm build       # production bundle
pnpm test:e2e    # Playwright desktop, tablet, and mobile suite
```
