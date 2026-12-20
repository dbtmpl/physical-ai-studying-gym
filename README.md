# Physical AI Studying Gym

[![CI](https://github.com/dbtmpl/physical-ai-studying-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/dbtmpl/physical-ai-studying-gym/actions/workflows/ci.yml)
**Live site:** https://dbtmpl.github.io/physical-ai-studying-gym/

An interactive visual studying gym with **44 browser-native numerical simulation labs** covering continuum physics, CFD, neural operators, differentiable CAD, contact-rich solid mechanics, 3D/4D world models, and vision-language-action policies. Every lab pairs textbook-style visual intros, concept bridges, guided interactive lessons (`Check`, `Why?`, and `Continue`), and 5+ end-of-lab mastery quiz questions with an open-ended Sandbox mode, collapsible Deep Dive literature notes, and responsive desktop, tablet, and mobile touch controls (including 2-finger pinch-to-zoom).

## Curriculum

| Section | Labs | Core Topics |
| --- | ---: | --- |
| `0` Cross-Pillar Physical & Mathematical Foundations | 9 | Conservation laws, Leray projection, flow matching, adjoints, PDE archetypes, symplectic integrators, spectral bias, MPC/MPPI, policy optimization, and GPU roofline kernels |
| `P1` Continuum Physics, CFD & Neural Operators | 9 | Compressible Mach flow, y+ boundary layers, airfoil separation, turbomachinery choking, FVM/FDM/LBM, TVD flux limiters, turbulence closures, neural operators, and generative turbulence |
| `P2` Differentiable CAD, Geometry & Inverse Design | 5 | B-Rep/NURBS winding, adversarial Jacobians, TRMM, SDF/Eikonal/SIMP topology optimization, Bayesian Pareto optimization, and agentic CAD GRPO |
| `P3` Contact-Rich Solid Mechanics, Crash & Solvers | 6 | Elastoplasticity, contact gradient wall, Mohr's circle and locking, thin-shell buckling and plastic hinges, time integrators, and crash surrogates |
| `P4` 3D/4D Neural Representations & World Models | 8 | SO(3) Lie algebra, SE(3) VIO drift, EKF/factor-graph SLAM, TSDF/NeRF/3DGS/4DGS, JEPA/RSSM/video world models, and sim-to-real sensor physics |
| `P5` Embodied VLMs, VLAs & World-Action Models | 7 | Manipulator dynamics and DLS IK, impedance peg-in-hole, visuotactile slip, ACT/Diffusion Policy lineage, VLM-to-flow VLA RTC, world-action synthesis, and edge split-compute |

## Numerical Conformance

Solvers run directly in TypeScript inside the browser with no backend required. The suite in `conformance/` runs **26/26 solver parity checks** against analytical solutions and pre-generated Python reference fixtures covering continuum mechanics, CFD, geometry, contact dynamics, estimation, and policy control.

## Development

```bash
pnpm install
pnpm dev         # local dev server
pnpm typecheck   # TypeScript strict check
pnpm test        # Vitest unit, content lint, and 26/26 conformance tests
pnpm build       # production bundle
pnpm test:e2e    # Playwright desktop, tablet, and mobile suite
```
