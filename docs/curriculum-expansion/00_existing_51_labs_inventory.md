# Existing 51 Labs Inventory (Baseline)

Generated directly from `ALL_LABS`, `CURRICULUM_BY_SLUG`, and `SECTIONS` in `physical-ai-explorer`.
Use this baseline to classify every concept across the 5 reading corpora as `ALREADY_COVERED`, `PARTIAL_OVERLAP`, or `NET_NEW`.

## Sections Overview

- **0** (`foundations`, 12 labs): **Cross-Pillar Physical & Mathematical Foundations** (Shared Core) | PDE conservation laws, 1-step generative transport, and distribution-free uncertainty bounds shared across every physical AI stack.
- **P1** (`pillar1`, 12 labs): **Continuum Physics, CFD & Neural Operators** (A. Continuum & Engineering Physics) | Navier-Stokes projection, shock-capturing compressible flows, and sub-quadratic physics-attention transformers on arbitrary 3D meshes.
- **P2** (`pillar2`, 6 labs): **Differentiable CAD, Geometry & Inverse Design** (A. Continuum & Engineering Physics) | NURBS/B-Rep kernels, topological validity, adjoint shape gradients, and conformalized trust-region inverse design.
- **P3** (`pillar3`, 6 labs): **Contact-Rich Solid Mechanics, Crash & Solvers** (A. Continuum & Engineering Physics) | Hyperelasticity, plastic yield return-mapping, nonsmooth complementarity contact, and real-time structural buckling surrogates.
- **P4** (`pillar4`, 8 labs): **3D/4D Neural Representations & World Models** (B. Embodied & Spatial Physical AI) | Anisotropic 3D Gaussian splats coupled with physics engines, latent JEPA dynamics, and predictive MPC planning.
- **P5** (`pillar5`, 7 labs): **Embodied VLMs, VLAs & World-Action Models** (B. Embodied & Spatial Physical AI) | VLM-to-action tokenization, flow-matching action chunks, asynchronous real-time chunking, and world-action unification.

## Quick Index Table (51 Labs)

| Code | Slug | Pillar | Track | Title | Tags |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0.1 | `conservation-projection` | `foundations` | Conservation, PDEs & Symplectic Physics | Conservation Laws & Leray Projection | Physics Theory, Foundational |
| 0.2 | `flow-matching-vs-mse` | `foundations` | Neural Representations, Transport & Guardrails | Why MSE Fails: Diffusion & Flow Matching | ML Architecture, Foundational, 2026 Frontier |
| 0.3 | `adjoints-and-conformal` | `foundations` | Neural Representations, Transport & Guardrails | Adjoint Gradients & Conformal Guardrails | Physics Theory, ML Architecture, 2026 Frontier |
| 0.4 | `pde-archetypes-greens-solvers` | `foundations` | Conservation, PDEs & Symplectic Physics | PDE Archetypes, Green's Functions & Multigrid | Physics Theory, Foundational |
| 0.5 | `lagrangian-symplectic-equivariance` | `foundations` | Conservation, PDEs & Symplectic Physics | Symplectic Integrators & SO(2) Equivariance | Physics Theory, Robotics, Foundational |
| 0.6 | `spectral-bias-fourier-features` | `foundations` | Neural Representations, Transport & Guardrails | Spectral Bias, Fourier Features & Non-Uniqueness | ML Architecture, Physics Theory, Foundational |
| 0.7 | `pid-lqr-mpc-mppi` | `foundations` | Feedback Control, Imitation & GPU Systems | Classical Control & Sampling MPC: PID, DARE LQR & MPPI | Robotics, Foundational |
| 0.8 | `bc-dagger-recap-grpo` | `foundations` | Feedback Control, Imitation & GPU Systems | Imitation, Flow & Policy Optimization: BC, DAgger, RECAP & GRPO | ML Architecture, Robotics, 2026 Frontier |
| 0.9 | `gpu-roofline-kernels-aoti` | `foundations` | Feedback Control, Imitation & GPU Systems | GPU Roofline, 3D Geometry Kernels, SRAM Tiling & AOTI | ML Architecture, 2026 Frontier |
| 0.10 | `pinns-vs-diffphys-solver-in-loop` | `foundations` | Neural Representations, Transport & Guardrails | PINNs vs. Differentiable Physics & SOL | Physics Theory, ML Architecture, Foundational |
| 0.11 | `scale-invariant-half-inverse-gradients` | `foundations` | Neural Representations, Transport & Guardrails | Scale-Invariant Physics (SIP) & HIG | Physics Theory, ML Architecture, Foundational |
| 0.12 | `diffphys-control-vs-ppo-rl` | `foundations` | Feedback Control, Imitation & GPU Systems | Differentiable Physics Control vs. PPO RL | Robotics, ML Architecture, Foundational |
| 1.1 | `compressible-mach-yplus` | `pillar1` | Compressible & Boundary-Layer Fluid Physics | Mach Shocks, Navier-Stokes & y+ Layers | Physics Theory, Foundational |
| 1.2 | `neural-operators-mesh` | `pillar1` | Mesh & Frontier Neural Operators | Neural Operators: FNO to Transolver & GLOBE | ML Architecture, Foundational, 2026 Frontier |
| 1.3 | `generative-turbulence-pbfm` | `pillar1` | Mesh & Frontier Neural Operators | Generative Turbulence & PBFM Spectra | ML Architecture, Physics Theory, 2026 Frontier |
| 1.4 | `airfoil-cp-cf-separation` | `pillar1` | Compressible & Boundary-Layer Fluid Physics | Airfoil Cp, Skin Friction & BL Separation | Physics Theory, Foundational |
| 1.5 | `turbomachinery-thermo-kpis` | `pillar1` | Compressible & Boundary-Layer Fluid Physics | Turbomachinery Choking, Shocks & Mollier | Physics Theory, Foundational |
| 1.6 | `fvm-fdm-lbm-discretization` | `pillar1` | Numerical Discretization Walls | FVM vs FDM Conservation & D2Q9 LBM | Physics Theory, Foundational, 2026 Frontier |
| 1.7 | `upwinding-shocks-flux-limiters` | `pillar1` | Numerical Discretization Walls | Upwinding, Shocks & TVD Flux Limiters | Physics Theory, Foundational |
| 1.8 | `turbulence-hierarchy-nut-loss` | `pillar1` | Numerical Discretization Walls | Turbulence Hierarchy, LES Filtering & νₜ Loss | Physics Theory, ML Architecture, 2026 Frontier |
| 1.9 | `frontier-3d-operators-erwin-abupt` | `pillar1` | Mesh & Frontier Neural Operators | 150M Frontier Operators: Erwin, AB-UPT & Jitter | ML Architecture, Physics Theory, 2026 Frontier |
| 1.10 | `lagrangian-particles-cconv-dfsph` | `pillar1` | Numerical Discretization Walls | Lagrangian Fluids, DFSPH & Continuous Convolutions | Physics Theory, ML Architecture, Foundational |
| 1.11 | `autoregressive-stability-acdm-metrics` | `pillar1` | Mesh & Frontier Neural Operators | Rollout Stability, ACDM, tempoGAN & Flow Metrics | ML Architecture, 2026 Frontier |
| 1.12 | `diffusion-graph-nets-bifurcation-w2` | `pillar1` | Mesh & Frontier Neural Operators | Diffusion Graph Nets, Bifurcations & Wasserstein-2 | ML Architecture, 2026 Frontier |
| 2.1 | `brep-nurbs-winding` | `pillar2` | Topological & Implicit Geometry | B-Rep CAD, NURBS & Winding Numbers | Physics Theory, ML Architecture, Foundational |
| 2.2 | `adversarial-jacobians-trmm` | `pillar2` | Surrogate Gradients, BO & Agentic CAD | Adversarial Jacobians, Shape-DINO & TRMM | Physics Theory, ML Architecture, 2026 Frontier |
| 2.3 | `agentic-cad-grpo` | `pillar2` | Surrogate Gradients, BO & Agentic CAD | Agentic B-Rep CAD & Physics-Verified GRPO | ML Architecture, 2026 Frontier |
| 2.4 | `sdf-eikonal-levelset-simp` | `pillar2` | Topological & Implicit Geometry | SDF Eikonal Fields, Airfoil Normals & SIMP FEM | Physics Theory, Foundational, ML Architecture |
| 2.5 | `pareto-bayesian-opt-operators` | `pillar2` | Surrogate Gradients, BO & Agentic CAD | Pareto Frontiers, Bayesian EGO & Neural Operators | ML Architecture, Physics Theory, 2026 Frontier |
| 2.6 | `probabilistic-inverse-flows-smdp` | `pillar2` | Surrogate Gradients, BO & Agentic CAD | Probabilistic Inverse Physics: Bayesian, Flows & SMDP | ML Architecture, Physics Theory, 2026 Frontier |
| 3.1 | `elastoplasticity-contact` | `pillar3` | Continuum Stress, Yield & Structural Collapse | Deformation, von Mises Yield & Hard Contact | Physics Theory, Foundational |
| 3.2 | `contact-gradient-wall` | `pillar3` | Integrators, Differentiable Contact & Crash Models | The Discontinuous Contact Gradient Wall | Physics Theory, ML Architecture, 2026 Frontier |
| 3.3 | `deformer-crashtral` | `pillar3` | Integrators, Differentiable Contact & Crash Models | Crash Foundation Models: DeFormer & Crashtral | ML Architecture, 2026 Frontier |
| 3.4 | `stress-mohr-poisson-locking` | `pillar3` | Continuum Stress, Yield & Structural Collapse | Cauchy Stress, Mohr's Circle & Q4 Locking | Physics Theory, Foundational |
| 3.5 | `shell-buckling-plastic-hinges` | `pillar3` | Continuum Stress, Yield & Structural Collapse | Shell Buckling & Plastic Hinge Super-Folding | Physics Theory, Foundational, 2026 Frontier |
| 3.6 | `time-integrators-contact-solvers` | `pillar3` | Integrators, Differentiable Contact & Crash Models | Time Integrators, Linkage & Contact Solvers | Physics Theory, Robotics, 2026 Frontier |
| 4.1 | `se3-vio-drift` | `pillar4` | 3D Rotations, Sensor Physics & SLAM | SE(3) Projection, VIO & Blackout Drift | Physics Theory, Robotics, Foundational |
| 4.2 | `gaussian-splatting-sim2` | `pillar4` | 3D/4D Neural Scenes & Predictive World Models | 3D Gaussian Splatting & Simulation 2.0 | ML Architecture, Robotics, 2026 Frontier |
| 4.3 | `world-models-jepa-mpc` | `pillar4` | 3D/4D Neural Scenes & Predictive World Models | World Models: RSSM & Video vs V-JEPA 2.1 | ML Architecture, Robotics, Foundational, 2026 Frontier |
| 4.4 | `so3-quaternions-lie-algebra` | `pillar4` | 3D Rotations, Sensor Physics & SLAM | SO(3), Quaternions & se(3) Lie Algebra | Physics Theory, Robotics, Foundational |
| 4.5 | `ekf-factor-graph-slam` | `pillar4` | 3D Rotations, Sensor Physics & SLAM | EKF SLAM & Factor-Graph Bundle Adjustment | Physics Theory, Robotics, Foundational |
| 4.6 | `scene-reps-tsdf-nerf-4dgs` | `pillar4` | 3D/4D Neural Scenes & Predictive World Models | Scene Reps: TSDF, NeRF & Dynamic 4DGS | ML Architecture, Robotics, 2026 Frontier |
| 4.7 | `genie-lam-cosmos-jepa-internals` | `pillar4` | 3D/4D Neural Scenes & Predictive World Models | World Model Internals: Genie LAM, Tokenizers & VICReg | ML Architecture, Foundational, 2026 Frontier, Robotics |
| 4.8 | `sensor-physics-sim-to-real` | `pillar4` | 3D Rotations, Sensor Physics & SLAM | Sensor Physics & Closed-Loop Sim-to-Real | Robotics, Physics Theory, 2026 Frontier, Foundational |
| 5.1 | `impedance-peg-in-hole` | `pillar5` | Physical Manipulation, Contact & Tactile Sensing | Impedance Control & Peg-in-Hole Physics | Physics Theory, Robotics, 2026 Frontier |
| 5.2 | `vlm-to-flow-vla-rtc` | `pillar5` | VLM/Flow Policies, World-Action & Edge Determinism | VLMs, Flow VLAs (π0/SmolVLA) & RTC | ML Architecture, Robotics, Foundational, 2026 Frontier |
| 5.3 | `vla-world-model-synthesis` | `pillar5` | VLM/Flow Policies, World-Action & Edge Determinism | Combining VLMs, VLAs & World Models | ML Architecture, Robotics, 2026 Frontier |
| 5.4 | `manipulator-dynamics-dls-ik` | `pillar5` | Physical Manipulation, Contact & Tactile Sensing | Manipulator Dynamics, Manipulability & DLS IK | Physics Theory, Robotics, Foundational |
| 5.5 | `tactile-visuotactile-slip` | `pillar5` | Physical Manipulation, Contact & Tactile Sensing | Visuotactile Sensors, Hertz Contact & Incipient Slip | Physics Theory, Robotics, 2026 Frontier |
| 5.6 | `act-diffusion-policy-lineage` | `pillar5` | VLM/Flow Policies, World-Action & Edge Determinism | Policy Lineage: ACT, Diffusion Policy & 2026 VLAs | ML Architecture, Robotics, Foundational, 2026 Frontier |
| 5.7 | `edge-split-compute-determinism` | `pillar5` | VLM/Flow Policies, World-Action & Edge Determinism | Edge Roofline, INT8 Quantization & Real-Time Split-Compute | Robotics, ML Architecture, Physics Theory, 2026 Frontier |

## Per-Lab Detailed Summary

### 0.1: Conservation Laws & Leray Projection (`conservation-projection`)
- **Pillar / Track:** `foundations` / Conservation, PDEs & Symplectic Physics
- **Subtitle:** Divergence-free PDE invariants, Pythagorean Helmholtz-Hodge splitting, staggered MAC vs collocated checkerboard modes, and winding numbers.
- **Core Insight:** Real incompressible water never creates or destroys volume, yet unprojected simulation steps leak divergence until Leray pressure projection restores conservation.
- **Landmark Refs:** chorin1968, pope2000, barill2018, jacobson2013
- **Intros (4):** Why Real Water Never Suffers Mass or Volume Leaks ; Why Fluid Simulations Leak Volume (and Why Physicists Care) ; How a Closed Loop Catches Simulation Leaks (Out − In) ; Real Physical Whirlpools Spin Without Leaking Volume
- **Steps (4):** (1) Step 1 · Catching Volume Creation with Gauss's Flux Law ; (2) Step 2 · Why Whirling Vortices Conserve Volume ; (3) Step 3 · Computing Pressure on a Grid: Collocated vs. Staggered MAC ; (4) Step 4 · Leray Projection: Subtracting Pressure Push to Recover Pure Flow
- **Quiz Topics (5):** Interpreting Net Boundary Flux ; Vortex vs. Volume Leak ; Engineering Tradeoff: Collocated vs. MAC ; Helmholtz-Hodge Energy Split ; Inside/Outside Masks on Unstructured Shapes

### 0.2: Why MSE Fails: Diffusion & Flow Matching (`flow-matching-vs-mse`)
- **Pillar / Track:** `foundations` / Neural Representations, Transport & Guardrails
- **Subtitle:** How L2 regression averages multimodal action/physics branches into obstacles, and how Score SDEs, OT Flow Matching, and 1-step Drifting recover clean bifurcated transport.
- **Core Insight:** Mean-squared regression averages multi-modal trajectories straight into obstacles, whereas flow matching follows crisp conditional velocity paths.
- **Motivated By:** From 0.6: When futures bifurcate, MSE averages into obstacles
- **Landmark Refs:** ho2020, song2021, lipman2023, drifting2026
- **Intros (4):** Why Averaging Two Safe Choices Causes a Crash ; Reading Prior Noise (τ = 0), Arrows, and Target Branches (τ = 1) ; How Transporting a Whole Cloud Recovers Both Branches ; Step Count (NFE): The Speed vs. Accuracy Tradeoff
- **Steps (4):** (1) Why MSE Averages Into Obstacles ; (2) Score SDEs & Curved Reverse Diffusion ; (3) Conditional Flow Matching & Mini-Batch OT ; (4) 1-Step Gaussian-Parzen Drifting
- **Quiz Topics (5):** Geometry of Squared-Error Collapse ; Discretization Error in Score SDEs ; Why Mini-Batch OT Straightens Flows ; Attraction vs. Repulsion in 1-Step Drifting ; Choosing a Solver for Real-Time Control

### 0.3: Adjoint Gradients & Conformal Guardrails (`adjoints-and-conformal`)
- **Pillar / Track:** `foundations` / Neural Representations, Transport & Guardrails
- **Subtitle:** O(1) PDE-constrained sensitivities via the adjoint state equation and finite-sample distribution-free safety envelopes under covariate shift.
- **Core Insight:** Adjoint solves compute shape sensitivities across thousands of parameters in constant cost, while conformal calibration certifies error bounds.
- **Motivated By:** From 0.2: Optimizing designs in O(1) solves & bounding OOD risk
- **Landmark Refs:** giles2000, vovk2005, angelopoulos2021, tibshirani2019, jia2026conformal
- **Intros (4):** How Do You Tune 1,000 Wing Knobs Without 1,001 Runs? ; Reading the 6-Node Chain and Finite-Difference Wall ; One Backward Wave Computes Every Sensitivity at Once ; Memory Checkpointing for Long Rollouts, Then Safety Bounds
- **Steps (4):** (1) The Parameter Scaling Wall (O(|θ|)) ; (2) Adjoint Backward Pass & Revolve Memory ; (3) Split Conformal Error Envelopes ; (4) Covariate Shift & +∞ Abstention Brake
- **Quiz Topics (5):** When Adjoints Beat Finite Differences ; Why Revolve Checkpointing Exists ; Miscoverage α and Band Width ; Interpreting Kish Effective Sample Size ; What +∞ Abstention Tells a System

### 0.4: PDE Archetypes, Green's Functions & Multigrid (`pde-archetypes-greens-solvers`)
- **Pillar / Track:** `foundations` / Conservation, PDEs & Symplectic Physics
- **Subtitle:** Elliptic Poisson (global Green's kernels & 2-grid V-cycle multigrid), parabolic heat diffusion, and hyperbolic wave propagation across physical and spectral bases.
- **Core Insight:** Hyperbolic waves travel along characteristics, parabolic fields diffuse locally, and elliptic pressure couples everywhere at once.
- **Motivated By:** From 0.1: Poisson projection needs fast elliptic solvers
- **Landmark Refs:** leveque2002, ferziger2020, chorin1968, tancik2020fourier, li2021fno
- **Intros (5):** Three Behaviors of Physics (and Why Your Solver Must Match) ; Steady Balance: Poisson's Equation and Global Coupling ; What Green's Function G(x, x₀) Is For (and the 2D Plate) ; Heat Flow: Why Sharp Temperature Spikes Melt First ; Wave Motion: Carrying Energy at Finite Speed c
- **Steps (4):** (1) Elliptic Poisson & Global Green's Tent ; (2) Why Local Smoothers Stall & Multigrid Wins ; (3) Parabolic Heat Diffusion & Spectral Damping ; (4) Hyperbolic Waves & the CFL Cone
- **Quiz Topics (5):** Interpreting Green's Function ; Why Elliptic PDEs Couple Globally ; Modal Decay in Heat Diffusion ; Physical Meaning of CFL > 1 ; Choosing the Right PDE & Solver

### 0.5: Symplectic Integrators & SO(2) Equivariance (`lagrangian-symplectic-equivariance`)
- **Pillar / Track:** `foundations` / Conservation, PDEs & Symplectic Physics
- **Subtitle:** Liouville phase-space area conservation (Forward Euler, Backward Euler, RK4, Störmer-Verlet), complex stability regions |R(z)| ≤ 1, and geometric SE(2)/SO(2) equivariance.
- **Core Insight:** Symplectic integrators and E(n)-equivariant forces preserve long-horizon energy and momentum where standard MLPs spiral outward.
- **Motivated By:** From 0.4: Evolving PDEs & mechanics without energy drift
- **Landmark Refs:** hairer2006, lynch2017, pfaff2021, barfoot2017
- **Intros (4):** Tracking a Frictionless Pendulum in Phase Space (q, p) ; Why Naive Time Steppers Invent or Drain Energy ; Four Time Steppers: Fwd Euler, Bwd Euler, RK4 & Störmer-Verlet ; Beyond Area: Step-Size Limits and Frame Rotation Symmetry
- **Steps (4):** (1) Liouville's Theorem & Symplectic Area ; (2) Complex Stability Regions |R(z)| ≤ 1 ; (3) SE(2) / SO(2) Rotation Equivariance ; (4) Shadow Hamiltonians & Long-Horizon Rollouts
- **Quiz Topics (5):** Forward vs Backward Euler Phase Area ; High Local Accuracy vs Symplectic Structure ; Verlet Imaginary-Axis Step Limit ; Exact Meaning of SO(2) Equivariance ; Building Equivariance Into Force Models

### 0.6: Spectral Bias, Fourier Features & Non-Uniqueness (`spectral-bias-fourier-features`)
- **Pillar / Track:** `foundations` / Neural Representations, Transport & Guardrails
- **Subtitle:** Live 24-unit coordinate MLP (Plain ReLU NTK bias vs Random Fourier Features), CAD coordinate jitter ringing, and 2-vane camber non-uniqueness without global geometry conditioning.
- **Core Insight:** Coordinate MLPs learn smooth low frequencies first, so random Fourier features are needed to resolve sharp shocks and fine edges.
- **Landmark Refs:** tancik2020fourier, li2021fno, czarnecki2017, geotransolver2025
- **Intros (4):** Why Neural PDE Surrogates Blur Sharp Pressure Shocks ; Reading the FFT Error Spectrum (Why Cliffs Stay Blurry) ; Fixing Blurry Cliffs With Sine/Cosine Inputs (RFF) ; Two Traps Beyond Blurry Shocks: Noise Ringing and Symmetric Shapes
- **Steps (4):** (1) Plain ReLU Spectral Bias on Shocks ; (2) Random Fourier Features & Bandwidth σ ; (3) Over-Tuned Bandwidth: High σ + CAD Sample Jitter ; (4) 2-Vane Non-Uniqueness vs Geo Conditioning
- **Quiz Topics (5):** Diagnosing NTK Spectral Bias ; Role of Sobolev Derivative Error ; Tuning RFF Bandwidth Under Noise ; Why Higher σ Cannot Fix 2-Vane Collapse ; Signed Distance vs Surface Normal

### 0.7: Classical Control & Sampling MPC: PID, DARE LQR & MPPI (`pid-lqr-mpc-mppi`)
- **Pillar / Track:** `foundations` / Feedback Control, Imitation & GPU Systems
- **Subtitle:** Anti-windup PID delay instability (ωcτ ≥ φm), exact 4×4 Discrete Algebraic Riccati LQR, and 64-trajectory softmax MPPI obstacle avoidance under RK4 dynamics.
- **Core Insight:** Reactive PID fights current error, LQR optimizes quadratic linearized cost, and MPPI samples nonlinear rollouts around obstacles.
- **Landmark Refs:** williams2017mppi, lynch2017, siciliano2009, hairer2006
- **Intros (4):** Steering a Frictionless Thruster Under Force Limits ; Present, Past, and Future Error: P, I, D & Windup ; Why Sensor and Compute Lag Makes Good Loops Oscillate ; When Straight-Line Feedback Hits Real Obstacles
- **Steps (4):** (1) 2D Thruster PID & Actuator Saturation ; (2) Feedback Delay Instability: ωc τd ≥ φm ; (3) 4×4 DARE LQR & Schur Unit-Disk Poles ; (4) 64-Rollout Softmax MPPI Obstacle Detour
- **Quiz Topics (5):** Purpose of PID Anti-Windup ; Computing Critical Feedback Delay ; LQR State Weight Q vs Effort Weight R ; Effect of Softmax Temperature λ in MPPI ; Choosing PID/LQR vs Sampling MPPI

### 0.8: Imitation, Flow & Policy Optimization: BC, DAgger, RECAP & GRPO (`bc-dagger-recap-grpo`)
- **Pillar / Track:** `foundations` / Feedback Control, Imitation & GPU Systems
- **Subtitle:** Compounding O(εT²) Behavioral Cloning drift solved via RBF Ridge DAgger, simulation-free CFM vs CNF trace FLOPs, and RECAP vs GRPO (G=8) bimodal obstacle RL.
- **Core Insight:** Pure behavior cloning compounds errors quadratically off-manifold until DAgger queries or advantage-weighted RL pull trajectories back.
- **Motivated By:** From 0.7: Learning policies without compounding drift
- **Landmark Refs:** ross2011dagger, shao2024, recap2025, lipman2023, meanflow2025
- **Intros (4):** Why Pure Behavioral Cloning Drifts Off Course ; How Small Off-Center Mistakes Snowball as O(εT²) ; DAgger: Asking the Expert How to Recover From Mistakes ; From Imitation to Fast Flows and Beyond-Demo RL
- **Steps (4):** (1) Pure Behavioral Cloning Drifts as O(εT²) ; (2) DAgger: On-Policy Aggregation → O(εT) ; (3) CNF Trace FLOPs vs Simulation-Free Flow Matching ; (4) Bimodal RL: RECAP Advantage Gate vs GRPO (G=8)
- **Quiz Topics (5):** Root Cause of O(εT²) Drift ; Why DAgger Cuts Drift to Linear ; Exact CNF vs CFM Scaling Ratio ; Why RECAP Preserves Two Safe Detours ; How GRPO Works Without a Value Critic

### 0.9: GPU Roofline, 3D Geometry Kernels, SRAM Tiling & AOTI (`gpu-roofline-kernels-aoti`)
- **Pillar / Track:** `foundations` / Feedback Control, Imitation & GPU Systems
- **Subtitle:** L4 GDDR6 (I* ≈ 403) vs H100 HBM3 (I* ≈ 295) hardware rooflines, 5×5×5 cube-sphere candidate rejection (1.73×), register top-K, online-softmax FlashAttention, and AOTI C++20 dispatch.
- **Core Insight:** Most physics and attention kernels hit DRAM bandwidth ceilings long before peak FLOPs, making operator fusion and tiling decisive.
- **Motivated By:** From 0.12: Running 3D kernels & VLAs inside GPU memory walls
- **Landmark Refs:** williams2009roofline, dao2022flashattn, flare2025, geotransolver2025
- **Intros (4):** Why Fast Neural Physics Still Crawls on GPUs ; Log-Log Axes and Four Neural Physics Landmarks ; Why L4 Has a Higher Ridge Point Than H100 ; Four Systems Levers for Real-Time Neural Physics
- **Steps (4):** (1) L4 GDDR6 vs H100 HBM3 Hardware Roofline ; (2) 3D 5³ Cube-Sphere Rejection & Register Top-K ; (3) FlashAttention SRAM Tiling vs [N,K,C] HBM ; (4) AOTI C++20 vs Eager Python Dispatch Waterfall
- **Quiz Topics (5):** Why L4 Has a Higher Ridge Point Than H100 ; Cube-Sphere Fill Efficiency ; Register Top-K vs HBM Heap ; Sizing FlashAttention Tiles to Chip SRAM ; When AOTI Gives Its Biggest Speedup

### 0.10: PINNs vs. Differentiable Physics & SOL (`pinns-vs-diffphys-solver-in-loop`)
- **Pillar / Track:** `foundations` / Neural Representations, Transport & Guardrails
- **Subtitle:** Contrast soft PDE-residual collocation (PINNs) against discrete Differentiable Physics adjoints and unrolled Solver-in-the-Loop (SOL) correction on 1D Burgers waves.
- **Core Insight:** Unrolled Solver-in-the-Loop correctors use exact reverse-mode VJPs to cure rollout drift and generalize across shifted waves where single-instance PINNs break.
- **Motivated By:** From 0.3: Soft PDE-residual penalties vs. exact unrolled differentiable solvers
- **Landmark Refs:** thuerey2021pbdl, raissi2019pinn, um2020sol, tompson2017, holl2024phiflow
- **Intros (4):** Why Coarse Waves Smear Out Before Shock Time ; Approach 1: Soft Physics Penalties (PINNs) ; The Catch: Single-Instance PINNs Break When Waves Shift ; Approach 2: Keeping the Coarse Solver Inside the Loop (SOL)
- **Steps (4):** (1) Balance Competing PINN Loss Weights ; (2) Test Single-Instance Generalization Under IC Shift ; (3) Compare Pure NN (NON) vs. Offline 1-Step Corrector (PRE) ; (4) Cure Drift With K-Step Unrolled SOL Training
- **Quiz Topics (5):** Trivial PINN Collapse ; Autodiff vs. Discrete Stencils ; Coarse Solver Smearing Cause ; Implicit Function Theorem Adjoint ; Why Local SOL Generalizes

### 0.11: Scale-Invariant Physics (SIP) & HIG (`scale-invariant-half-inverse-gradients`)
- **Pillar / Track:** `foundations` / Neural Representations, Transport & Guardrails
- **Subtitle:** See why gradient descent and diagonal Adam stall on stiff rotated physics, how Bayesian-damped SIP recovers heat spectra, and why Half-Inverse Gradients truncate rather than clamp small singular values.
- **Core Insight:** Bayesian-damped SIP and truncated Half-Inverse Gradients balance first-order GD against Gauss-Newton without blowing up noisy singular modes.
- **Motivated By:** From 0.10: Fixing stiff scale inversion inside differentiable physics training
- **Landmark Refs:** thuerey2021pbdl, holl2021pg, schnell2022hig
- **Intros (4):** The Stiff Inverse-Physics Problem and Three Spaces ; Why Rotation Breaks Both GD and Diagonal Adam ; Real PDE Example: Why Backprop Through Heat Blurs Twice ; Two Fixes: Inverse Solver (SIP) vs. General Half-Inverse (HIG)
- **Steps (4):** (1) Stretch & Rotate the Stiff Ravine ; (2) Tame High-Frequency Noise in Inverse Heat Conduction ; (3) Truncate Small Singular Values Instead of Clamping ; (4) Compare HIG Against Adam & Gauss-Newton Under λ = 0.02
- **Quiz Topics (5):** GD vs. PG Scaling ; Adam Rotation Blind Spot ; Double Diffusion in Heat Backprop ; SIP vs. HIG Requirement ; The Half-Inverse Exponent

### 0.12: Differentiable Physics Control vs. PPO RL (`diffphys-control-vs-ppo-rl`)
- **Pillar / Track:** `foundations` / Feedback Control, Imitation & GPU Systems
- **Subtitle:** Steer a 32-cell 1D Burgers fluid wave into a target profile using exact reverse-mode solver gradients, hierarchical sub-goals (OP + CFE), and black-box PPO-clip policy gradients.
- **Core Insight:** Differentiable physics hands all actuators exact sensitivities in one backward pass, while sub-goals, SBPTT, or PPO stabilize chaotic horizons.
- **Motivated By:** From 0.8: Exact PDE adjoint control vs. black-box PPO policy gradients
- **Landmark Refs:** thuerey2021pbdl, holl2019pdecontrol, schulman2017ppo, schnell2024sbptt
- **Intros (4):** Pushing a Fluid Wave Into a New Shape ; Black-Box PPO Explores Blindly Without Derivatives ; Differentiable Physics Tells Every Cell How to Push ; When Long Backpropagation Through Time Explodes
- **Steps (4):** (1) Compare Sample Efficiency: PPO Budget vs. Exact DP ; (2) Trade Terminal Accuracy Against Actuator Energy ; (3) Break Long Horizons Into OP + CFE Sub-Goals ; (4) Stop Exploding Adjoints With Truncated SBPTT
- **Quiz Topics (5):** Why PPO Needs More Samples ; Role of PPO Clipping ; Role of OP vs. CFE ; Effect of Increasing λ_f ; Raw BPTT Under Chaos

### 1.1: Mach Shocks, Navier-Stokes & y+ Layers (`compressible-mach-yplus`)
- **Pillar / Track:** `pillar1` / Compressible & Boundary-Layer Fluid Physics
- **Subtitle:** Compressible conservation laws, Rankine-Hugoniot throat shocks, anisotropic y+ boundary layers, and Von Kármán wakes.
- **Core Insight:** High-speed flows shift from elliptic to hyperbolic at Mach 1 while shrinking viscous wall layers down to sub-micron y+ scales.
- **Landmark Refs:** anderson2010, pope2000, jia2026conformal
- **Intros (6):** Three Questions Every Turbine-Blade Engineer Must Answer ; How Sound Waves Warn Moving Air (Mach Number) ; Past Mach 1: Trailing Cones and Conservative State U ; VKI-LS59 Throat Choking and Rankine-Hugoniot Shocks ; Reynolds Number, No-Slip Walls, and the u(y) Profile ; Von Kármán Vortex Shedding Behind an Obstacle
- **Steps (4):** (1) Can Sound Escape Upstream? ; (2) When Squeezing Slows Flow Down ; (3) Zoom Into the Wall: The 800× Grid Tax ; (4) Wake & Heavy-Tailed νₜ
- **Quiz Topics (5):** Computing Supersonic Mach Cone Angle ; Physical Jumps Across a Standing Normal Shock ; Meaning of Dimensionless Wall Unit y+ ; Sublayer vs Log-Law Regions ; Strouhal Frequency in Bluff-Body Wakes

### 1.2: Neural Operators: FNO to Transolver & GLOBE (`neural-operators-mesh`)
- **Pillar / Track:** `pillar1` / Mesh & Frontier Neural Operators
- **Subtitle:** Compare uniform FFT grids, k-hop GNNs, BQWarp hash-stencil bias, Transolver physics slices, and GLOBE Barnes-Hut kernels on a 20× stretched airfoil mesh.
- **Core Insight:** Physics-attention slice tokens and Green's basis operators resolve anisotropic boundary layers on arbitrary meshes without uniform FFT grids.
- **Motivated By:** From 1.6: FFT grids miss 20× stretched walls; slices & Green's kernels adapt
- **Landmark Refs:** li2021fno, lu2021deeponet, pfaff2021, wu2024transolver, flare2025, globe2025, geotransolver2025, erwin2025, abupt2025
- **Intros (6):** Why Engineers Want Millisecond Neural Operators ; FNO Spectral Mode Truncation, Geo-FNO, and GINO ; MeshGraphNets: Edge Message Passing and Hop Depth ; BQWarp Hash Grids and the Early-Exit Octant Bug ; Compressing Million-Cell Meshes Into Physics Slices ; GLOBE Barnes-Hut Multipoles on Dirty CAD
- **Steps (4):** (1) Why FNO & GNNs Hit Mesh Walls ; (2) BQWarp 5×5×5 Negative-Octant Bug ; (3) Transolver & FLARE++ Physics Tokens ; (4) GLOBE Barnes-Hut & Dirty-CAD Resilience
- **Quiz Topics (5):** Why FNO Struggles on Stretched Airfoils ; Receptive Field Tradeoff in MeshGraphNets ; Root Cause of BQWarp Directional Bias ; How Transolver Reaches O(N M) Global Mixing ; Tuning Barnes-Hut Opening Angle θ_BH

### 1.3: Generative Turbulence & PBFM Spectra (`generative-turbulence-pbfm`)
- **Pillar / Track:** `pillar1` / Mesh & Frontier Neural Operators
- **Subtitle:** Compare Kolmogorov -5/3 cascades across DNS, MSE spectral collapse, unconstrained Flow Matching, and divergence-free Physics-Based Flow Matching (PBFM).
- **Core Insight:** Deterministic regression blurs turbulent eddies toward the mean, while physics-based flow matching restores sharp spectral cascades.
- **Motivated By:** From 1.8: Recovering sharp k⁻⁵/³ eddies in 2 to 3 NFE via divergence-free PBFM
- **Landmark Refs:** pope2000, pbfm2026, gencfd2024, cfo2025
- **Intros (5):** Why AI Turbulence Predictors Blur Fine Eddies ; Reading E(k) Cascades and 2D vs. 3D Slopes ; Why Deterministic MSE Loss Blurs Small Eddies ; Flow Matching Recovers Eddies but Leaks Divergence ; Helmholtz-Hodge, Leray Projection, PBFM, and CFO
- **Steps (4):** (1) 3D K41 (-5/3) vs 2D Kraichnan (-3) Cascades ; (2) Why MSE Causes Spectral Collapse ; (3) Unconstrained Flow vs Divergence Error ; (4) PBFM & CFO: 1–4 NFE Physics Flow
- **Quiz Topics (5):** 3D K41 vs 2D Kraichnan Energy Cascades ; Verifying Turbulence Spectra With Parseval ; Recognizing MSE Spectral Collapse on E(k) ; Fixing Divergence Without Blowing Up NFE ; Why Non-Zero Divergence Matters in CFD

### 1.4: Airfoil Cp, Skin Friction & BL Separation (`airfoil-cp-cf-separation`)
- **Pillar / Track:** `pillar1` / Compressible & Boundary-Layer Fluid Physics
- **Subtitle:** 2D vortex-panel Kutta solver coupled with Thwaites laminar / Head turbulent boundary layers, Pohlhausen wall profiles, and Howarth ramp.
- **Core Insight:** An adverse pressure gradient slows near-wall fluid until skin friction drops to zero and the boundary layer separates into stall.
- **Motivated By:** From 1.1: Climbing into higher pressure peels the boundary layer into stall
- **Landmark Refs:** anderson2010, pope2000, ferziger2020, dixon2014turbo
- **Intros (6):** How Tilting and Camber Generate Wing Lift ; The Kutta Condition, Circulation, and Nose Stagnation ; Reading Inverted Suction (-Cp) Across Three Curves ; Adverse Pressure Gradients and Skin Friction (Cf) ; Boundary Thickness δ, Inflection Dots, and Backflow ; Exact Separation Yardstick: Howarth's Linear Ramp
- **Steps (4):** (1) Why Tilting Makes Lift, Until It Doesn't ; (2) Make the Flow Quit Early (Stall!) ; (3) Predict the Exact Separation Point ; (4) Can 'Messier' Flow Stay Attached Longer?
- **Quiz Topics (5):** Why Aerodynamic Plots Invert -Cp ; Wall Curvature Under Adverse Pressure Gradient ; Role of the Kutta Trailing-Edge Condition ; Zero Skin Friction as the Stall Signal ; Skin Friction vs Pressure Drag Tradeoff

### 1.5: Turbomachinery Choking, Shocks & Mollier (`turbomachinery-thermo-kpis`)
- **Pillar / Track:** `pillar1` / Compressible & Boundary-Layer Fluid Physics
- **Subtitle:** Quasi-1D compressible Area-Mach solver, Rankine-Hugoniot normal-shock placement, Mollier (h, s) entropy jump, and VKI-LS59 Euler KPIs.
- **Core Insight:** Once a nozzle throat reaches Mach 1, mass flow locks at its choked ceiling and excess pressure ratio dissipates across shock waves.
- **Motivated By:** From 1.4: Pushing pressure drop further chokes the throat & creates shock entropy
- **Landmark Refs:** anderson2010, dixon2014turbo, ferziger2020, geotransolver2025
- **Intros (6):** How Nozzles Squeeze Flow and Why Shocks Waste Fuel ; Why Lowering Back-Pressure Hits a Choked Plateau ; Axial Mach Jumps, Shocks, and Nozzle Exit Regimes ; Measuring Shock Waste on the Mollier (h, s) Diagram ; Euler Velocity Triangles: Stator to Spinning Rotor ; Euler Shaft Power and the 6 VKI-LS59 KPIs
- **Steps (4):** (1) Why Lowering Pressure Stops Increasing Flow ; (2) Marching the Normal Shock Downstream ; (3) The Entropy Tax on the Mollier Diagram ; (4) VKI-LS59 Euler Stage & 6 Turbine KPIs
- **Quiz Topics (5):** Why Mass Flow Stops Climbing Once Choked ; Moving the Normal Shock With Back-Pressure ; Adiabatic Shock Enthalpy vs Entropy ; Reading the Euler Velocity Triangle ; Why Six KPIs Matter Beyond Local Field Accuracy

### 1.6: FVM vs FDM Conservation & D2Q9 LBM (`fvm-fdm-lbm-discretization`)
- **Pillar / Track:** `pillar1` / Numerical Discretization Walls
- **Subtitle:** Exact Gauss-divergence flux telescoping on skewed quads, live 48×24 D2Q9 BGK lattice Boltzmann, and the 3D uniform-grid y+ VRAM trap.
- **Core Insight:** Finite volumes conserve fluxes on skewed stretched meshes where finite differences leak mass and uniform LBM grids overflow GPU memory.
- **Motivated By:** From 1.1: Skewed FDMs leak mass & uniform 3D LBM hits the y+ VRAM wall
- **Landmark Refs:** ferziger2020, kruger2017lbm, leveque2002, cfo2025
- **Intros (6):** Discretizing Curved Air Without Creating or Deleting Mass ; 4-Cell Flux Telescoping, Jacobian J, and Machine Zero ; Hopping Particle Populations on a D2Q9 Lattice ; Lattice Units, Relaxation τ, Viscosity, and Shear ; Halfway Bounce-Back and the Exact Poiseuille Parabola ; The 3D Uniform-Cube VRAM and y⁺ Wall-Unit Trap
- **Steps (4):** (1) Gauss Divergence & Exact Flux Telescoping ; (2) D2Q9 Lattice Boltzmann & Exact Weights ; (3) Halfway Bounce-Back & Analytical Parity ; (4) The 3D Uniform-Grid VRAM & y+ Trap
- **Quiz Topics (5):** Why Skewed FVM Keeps Exact Global Mass ; Stability Limit on BGK Relaxation τ ; Effective Wall Position in Halfway Bounce-Back ; 3D Uniform Cubic Grid Scaling ; What Non-Equilibrium Populations Encode

### 1.7: Upwinding, Shocks & TVD Flux Limiters (`upwinding-shocks-flux-limiters`)
- **Pillar / Track:** `pillar1` / Numerical Discretization Walls
- **Subtitle:** 120-cell 1D Finite-Volume solver for linear advection, conservative vs non-conservative Burgers shocks, and the Euler Sod shock tube.
- **Core Insight:** Second-order linear advection rings violently across shocks, so TVD flux limiters blend back to upwind near steep gradients.
- **Motivated By:** From 1.5: Linear 2nd-order schemes ring at shocks; TVD limiters tame them
- **Landmark Refs:** leveque2002, ferziger2020, anderson2010
- **Intros (6):** The Moving-Front Dilemma: Ringing vs. Blurry Soup ; Why Symmetric Central Differencing Rings Wildly ; Upwinding and the Courant (CFL) Speed Limit ; Total Variation & Godunov's Linear Barrier ; Slope Ratio r & Sweby's Flux-Limiter Zone ; Burgers Shocks & the 3-Wave Sod Shock Tube
- **Steps (4):** (1) Why Central Differencing Fails & Upwinding ; (2) Conservative Fluxes & Rankine-Hugoniot Speed ; (3) Godunov's Theorem & Sweby TVD Limiters ; (4) 1D Euler Sod Shock Tube (3-Wave Riemann Fan)
- **Quiz Topics (5):** Physical Meaning of CFL ≤ 1 ; What Godunov's Theorem Forbids ; Rankine-Hugoniot Burgers Shock Speed ; Distinguishing a Contact Discontinuity From a Shock ; Minmod vs Superbee Tradeoff

### 1.8: Turbulence Hierarchy, LES Filtering & νₜ Loss (`turbulence-hierarchy-nut-loss`)
- **Pillar / Track:** `pillar1` / Numerical Discretization Walls
- **Subtitle:** 128-mode spectral LES filtering, DNS-to-RANS grid scaling, and live analytical-gradient SGD on heavy-tailed Spalart-Allmaras νₜ.
- **Core Insight:** Turbulent eddy viscosity spans eight orders of magnitude from wall to wake, causing naive L2 losses to ignore near-wall drag.
- **Motivated By:** From 1.4: Eddy viscosity spans 8 orders of magnitude & stalls naive L2 loss
- **Landmark Refs:** pope2000, ferziger2020, geotransolver2025, flare2025
- **Intros (6):** Why Full-Wing Turbulence Breaks Both Grids and Naive Losses ; Splitting Big Eddies From Subgrid Swirls at Cutoff k_c ; The Grid-Scaling Wall: From DNS to WRLES, WMLES & RANS ; Heavy-Tailed Dimensionless νₜ/ν & the Trivial Mean Null ; Why Linear MSE + Local Stencils Produce Negative νₜ ; Three Surgical Fixes: SignedLog1p, Global Camber & νₜ ≥ 0
- **Steps (4):** (1) Resolved Eddies vs. Unresolved Stress ; (2) Why DNS Is Impossible on a Full Wing ; (3) Why Naive L2 Loss Predicts Zero Turbulence ; (4) Fix the Loss: SignedLog1p + Global Camber
- **Quiz Topics (5):** What Raising LES Cutoff k_c Changes ; Scaling of WRLES vs DNS vs RANS ; Checking Against the Trivial Mean Null ; Why SignedLog1p Fixes Heavy-Tail Training ; Physical Meaning of the νₜ ≥ 0 Clamp

### 1.9: 150M Frontier Operators: Erwin, AB-UPT & Jitter (`frontier-3d-operators-erwin-abupt`)
- **Pillar / Track:** `pillar1` / Mesh & Frontier Neural Operators
- **Subtitle:** Hierarchical Ball-Tree attention (Erwin), AB-UPT anchor routing, Lipschitz-1 sdf_cad vs singular GLOBE dipoles, Sobolev loss, and _vec3_gt tie-breaks.
- **Core Insight:** Hierarchical ball-tree attention and anchored surface-volume tokens scale 3D aerodynamic surrogates to 100M+ cells in linear time.
- **Motivated By:** From 1.2: Scaling Ball-Tree & anchor operators to 150M cells without CAD jitter
- **Landmark Refs:** erwin2025, abupt2025, globe2025, flare2025, geotransolver2025, czarnecki2017
- **Intros (6):** Scaling From Lab 1.2's 2D Wing to 150M-Cell Aircraft ; Why Alternating Ball-Tree Layers Rotate Split Axes ; AB-UPT Surface & Volume Anchor Routing ; CAD Vertex Jitter: 1/r Dipoles vs. 1-Lipschitz sdf_cad ; Sobolev Edge-Gradient Loss Exposes Near-Wall Spikes ; Equidistant Shell Ties & Coordinate Tie-Breaking
- **Steps (4):** (1) Erwin Ball-Tree & Rotated Cross-Ball Mixing ; (2) AB-UPT Surface-to-Anchor-to-Probe Routing ; (3) Singular GLOBE Dipoles vs Lipschitz-1 sdf_cad ; (4) Deterministic Coordinate Neighbor Tie-Breaking
- **Quiz Topics (5):** How Erwin Ball-Trees Achieve O(N B log N) ; Why AB-UPT Decouples Surface and Volume Anchors ; Meaning of 1-Lipschitz Stability Under Jitter ; Guaranteeing Permutation Invariance With _vec3_gt ; What Sobolev Edge Weight γ Penalizes

### 1.10: Lagrangian Fluids, DFSPH & Continuous Convolutions (`lagrangian-particles-cconv-dfsph`)
- **Pillar / Track:** `pillar1` / Numerical Discretization Walls
- **Subtitle:** Explore meshless fluid particles, Divergence-Free SPH pressure projection, ball-to-cube Continuous Convolutions (CConv), and antisymmetric momentum conservation.
- **Core Insight:** DFSPH prevents particle compression while antisymmetric Continuous Convolutions enforce Newton's 3rd law to eliminate phantom resting drift.
- **Motivated By:** From 1.6: Free-surface splashes demand meshless particles & symmetric kernels
- **Landmark Refs:** thuerey2021pbdl, bender2015dfsph, ummenhofer2020cconv, prantl2022momentum
- **Intros (5):** Why Splashing Liquids Break Fixed Eulerian Grids ; Soft EOS Springs vs. DFSPH Dual Projection ; Continuous Convolutions: Support Ball & Smooth Window ; Odd Ball-to-Cube Map Λ & Trainable 4×4 Kernel ; Pair Normalization a_N(i) & Antisymmetric Kernels
- **Steps (4):** (1) Switch Soft EOS to Divergence-Free SPH (DFSPH) ; (2) Drag the Neighborhood Ball Across the Fluid ; (3) Expose Artificial Phantom Drift in Zero-G ; (4) Restore Exact Momentum Conservation
- **Quiz Topics (5):** Cubic Falloff Purpose ; Ball-to-Cube Mapping Λ ; Real Liquid vs. Unconstrained Drift ; Boundary Wall Particles ; DFSPH vs. Soft EOS

### 1.11: Rollout Stability, ACDM, tempoGAN & Flow Metrics (`autoregressive-stability-acdm-metrics`)
- **Pillar / Track:** `pillar1` / Mesh & Frontier Neural Operators
- **Subtitle:** Diagnose exponential autoregressive blowup, stabilize long horizons via unrolling/training noise/ACDM, cut GAN flicker with velocity advection, and expose why RMSE favors blur over shifted eddies.
- **Core Insight:** Unrolled training, ACDM denoising, and velocity-advected tempoGAN stabilize wakes while LSiM and PSD expose the phase-shift RMSE paradox.
- **Motivated By:** From 1.12: Long-horizon rollout stability, temporal coherence & non-RMSE metrics
- **Landmark Refs:** thuerey2021pbdl, kohl2023acdm, xie2018tempogan, kohl2020lsim, wiewel2019lss, list2025unrolled
- **Intros (6):** Why 1-Step Accurate Models Explode at Step 60 ; Training Noise, Multi-Step Unrolling & Koopman ROM ; ACDM Denoises Every Step Back Onto the Physics Manifold ; Why Frame-by-Frame GANs Flicker Between Steps ; Why Gridwise RMSE Scores a Dead Blur Above a Real Wake ; Multiscale LSiM & Power Spectral Density (PSD)
- **Steps (4):** (1) Stabilize 100-Step Rollout Energy via Unrolling ; (2) Switch to ACDM to Preserve High-k Wake Spectra ; (3) Cut Sub-Grid Flicker With tempoGAN Advected Triplets ; (4) Expose the Phase-Shift RMSE Paradox
- **Quiz Topics (5):** Rollout Blowup Mechanism ; Batch Size vs. Unroll Length ; tempoGAN Temporal Coherence ; ACDM Strength ; Choosing a Physics Metric

### 1.12: Diffusion Graph Nets, Bifurcations & Wasserstein-2 (`diffusion-graph-nets-bifurcation-w2`)
- **Pillar / Track:** `pillar1` / Mesh & Frontier Neural Operators
- **Subtitle:** Explore unstructured body-fitted ellipse meshes across the Hopf vortex-shedding bifurcation, comparing DDPM vs. Flow Matching Graph Nets and marginal vs. joint Wasserstein-2 accuracy.
- **Core Insight:** Latent Diffusion and Flow-Matching Graph Nets preserve spatial wake coherence across Hopf bifurcations where independent node models fail joint W₂.
- **Motivated By:** From 1.3: Capturing bimodal wakes on unstructured meshes with joint W₂ accuracy
- **Landmark Refs:** thuerey2021pbdl, lino2025dgn, lipman2023, ho2020
- **Intros (6):** Generating Wakes on Curved Bodies Without Pixel Grids ; Past Re = 47, One Steady Wake Splits Into Two Modes ; Node-Wise GMM & the Wasserstein-2 (W₂) Trap ; Why Global Joint W₂ Catches Uncorrelated Checkerboards ; Compressing Graphs With VGAE & Avoiding KL Collapse ; DDPM SDEs vs. Straight Flow-Matching LDGN Paths
- **Steps (4):** (1) Cross the Critical Hopf Bifurcation (Re > 47) ; (2) Spot the Marginal vs. Joint Wasserstein-2 Trap ; (3) Tune the VGAE KL-Weight Sharpness Tradeoff ; (4) Recover Coherent Joint Wakes With Flow LDGN
- **Quiz Topics (5):** Why Use Graph Meshes ; Reynolds Bifurcation Effect ; Marginal vs. Joint W₂ ; DDPM vs. Flow Matching Paths ; Latent DGN Compute Win

### 2.1: B-Rep CAD, NURBS & Winding Numbers (`brep-nurbs-winding`)
- **Pillar / Track:** `pillar2` / Topological & Implicit Geometry
- **Subtitle:** Rational Cox-de Boor splines, B-Rep topology trees, and leak-proof generalized winding fields on dirty CAD.
- **Core Insight:** Generalized winding numbers repair open or self-intersecting B-Rep shells into watertight domains ready for meshing.
- **Landmark Refs:** occt, jacobson2013, wu2021deepcad, xu2024brepgen
- **Intros (6):** Why Machined Parts Need Exact Curves Before Meshing ; Convex Hulls, Weights wᵢ, and Exact Circular Arcs ; Cubic Basis Bells N_{i,3}(u) and Knot Spans ; Stitching Curves Into Solids With 7-Tier B-Rep Trees ; Signed Angles, Orientation, and the Winding Field w(q) ; Why Exported Gaps and Flipped Normals Fool Naive Tests
- **Steps (4):** (1) Rational NURBS Control Polygon & Weights ; (2) B-Rep Topology Tree: DeepCAD vs BrepGen ; (3) Open Edge Gap: Ray-Cast Leak vs GWN ; (4) Flipped Normal Voronoi Half-Plane Trap
- **Quiz Topics (5):** Convex Hull Property of Rational NURBS ; Purpose of Coedges in B-Rep Topology ; How Much a Small Gap Shifts Winding w(q) ; Why Ray-Cast Parity Breaks on Leaky CAD ; DeepCAD Sequences vs BrepGen Trees

### 2.2: Adversarial Jacobians, Shape-DINO & TRMM (`adversarial-jacobians-trmm`)
- **Pillar / Track:** `pillar2` / Surrogate Gradients, BO & Agentic CAD
- **Subtitle:** Why R² = 0.99 surrogates spawn jagged adversarial shapes, and how Sobolev Fréchet loss + Trust-Region Management fix inverse design.
- **Core Insight:** Unconstrained gradient ascent exploits noisy surrogate peaks unless Sobolev training and conformal trust regions bound each design step.
- **Landmark Refs:** czarnecki2017, shapedino2026, gano2026, alexandrov1998, prinster2026cpc
- **Intros (5):** Gradient-Based Wing Design With Neural Surrogates ; Why High-Accuracy Surrogates (R² = 0.99) Spawn Jagged Wings ; Misaligned Arrows Turn Smooth Wings Into High-Drag Ripples ; Fixing Ripples With Sobolev H¹, Shape-DINO, and GANO ; Trust-Region Model Management (TRMM) and Conformal Shift
- **Steps (4):** (1) Why R² = 0.99 Lies to Optimizers ; (2) Hicks-Henne Deformation & Adversarial Ripples ; (3) Sobolev, Shape-DINO & GANO Gradient Alignment ; (4) TRMM RBF Correction & Conformal Radius
- **Quiz Topics (5):** Why High-Frequency Ripples Break Gradients ; Reading Gradient Cosine Similarity ; What Sobolev H¹ Training Supervises ; TRMM Acceptance Ratio ρ_k ; Role of Conformal Band ±q_CPC Under Design Shift

### 2.3: Agentic B-Rep CAD & Physics-Verified GRPO (`agentic-cad-grpo`)
- **Pillar / Track:** `pillar2` / Surrogate Gradients, BO & Agentic CAD
- **Subtitle:** Group-relative reinforcement learning (G = 5) from visual-IoU traps to two-tier OCCT + FEA verified bracket design.
- **Core Insight:** Verifying generated CAD scripts against an OCCT kernel and FEA solver turns geometric synthesis into a reward-driven GRPO loop.
- **Motivated By:** From 2.6: Closing the loop with OCCT + FEA-verified GRPO code agents
- **Landmark Refs:** shao2024, cadrille2026, son2026cad, giles2000
- **Intros (5):** Why AI CAD Agents Need Real Stress Tests ; Editable CAD Programs vs Static Mesh Trees ; Bending Stress, Yield Strength, and Safety Factor ; Why High Volumetric IoU Hides Sharp Corner Cracks ; Two-Tier Verification and Group-Relative Policy Updates
- **Steps (4):** (1) Visual IoU Trap: Thin-Neck Fractures ; (2) Two-Tier OCCT + FEA Physics Reward ; (3) GRPO Clipped Ratio & KL Regularization ; (4) Extreme Overload & Material Adaptation
- **Quiz Topics (5):** Why Volumetric IoU Misses Structural Cracks ; Reading von Mises Stress and Safety Factor ; Two-Tier Verification Pipeline ; Critic-Free GRPO Advantages ; Adapting When Load and Material Specs Change

### 2.4: SDF Eikonal Fields, Airfoil Normals & SIMP FEM (`sdf-eikonal-levelset-simp`)
- **Pillar / Track:** `pillar2` / Topological & Implicit Geometry
- **Subtitle:** Smooth-min CSG Eikonal breaks, thin-airfoil topology-faithful normal repair, and live 18×9 Q4 plane-stress SIMP topology optimization.
- **Core Insight:** Naive CSG min/max breaks the Eikonal |∇φ|=1 property near fillets, whereas smooth SDFs and SIMP filters grow clean load-bearing trusses.
- **Motivated By:** From 2.1: Implicit CSG fillets break unit gradients & enable SIMP topology opt
- **Landmark Refs:** bendsoe2003, hughes2000fem, jacobson2013, occt, barill2018
- **Intros (6):** Why Engineering Geometry Needs Valid Fields and Clean Trusses ; Signed Distance Fields, Offsets, and the Eikonal Rule ; Hard Min vs Poly Smooth-Min vs Log-Sum-Exp ; Why Thin Wings Trick Nearest-Neighbor Normals ; SIMP Penalization (0.5³ = 0.125) and Q4 Checkerboards ; Cone Sensitivity Filtering and Optimality Criteria
- **Steps (4):** (1) CSG Hard-Min vs Smooth-Min Eikonal Break ; (2) Thin-Airfoil Normal Flip vs Coedge BFS ; (3) 18×9 Q4 SIMP Unfiltered Checkerboarding ; (4) Cone-Filtered Diagonal Truss Optimization
- **Quiz Topics (5):** Why Smooth-Min Breaks ||∇φ|| = 1 ; Consequence of Eikonal Violation ; When Euclidean k-NN Flips Normals ; Purpose of SIMP Penalization ρ^p (p = 3) ; Compliance vs Volume Fraction Tradeoff

### 2.5: Pareto Frontiers, Bayesian EGO & Neural Operators (`pareto-bayesian-opt-operators`)
- **Pillar / Track:** `pillar2` / Surrogate Gradients, BO & Agentic CAD
- **Subtitle:** Non-convex Chebyshev/ε Pareto reachability, exact Cholesky Matérn-5/2 GP + Expected Improvement, and permutation-invariant Shape-DINO operators.
- **Core Insight:** Scalar weighted sums skip non-convex Pareto indents that hypervolume-driven Bayesian optimization explores directly.
- **Motivated By:** From 2.2: Navigating non-convex Pareto indents & active GP uncertainty
- **Landmark Refs:** jones1998ego, rasmussen2006gp, lu2021deeponet, shapedino2026, gano2026, alexandrov1998
- **Intros (6):** Pareto Frontiers, Dominated Designs, and Hypervolume ; Reaching Inside Curved Indents With Chebyshev and ε-Caps ; Gaussian Process Posteriors and Cholesky Conditioning ; Balancing Exploration and Exploitation With Expected Improvement ; Wing Camber, Thickness, and Surface Pressure C_p(x/c) ; Coordinate Neural Operators vs Fixed-Mesh POD Blowups
- **Steps (4):** (1) Linear Scalarization Skips Non-Convex Indents ; (2) Chebyshev & ε-Constraint Enter the Indent ; (3) Matérn-5/2 GP & Expected Improvement EGO ; (4) Fixed-Mesh POD Explosion vs Shape-DINO
- **Quiz Topics (5):** Identifying the Pareto Frontier ; Why Weighted Sums Skip Concave Indents ; Chebyshev and ε-Constraint Reachability ; Gaussian Process Exploration vs Exploitation ; Mesh Renumbering and Fréchet Derivatives

### 2.6: Probabilistic Inverse Physics: Bayesian, Flows & SMDP (`probabilistic-inverse-flows-smdp`)
- **Pillar / Track:** `pillar2` / Surrogate Gradients, BO & Agentic CAD
- **Subtitle:** Separate epistemic from aleatoric uncertainty with Bayesian inference, warp exact densities using RealNVP affine couplings, and reverse quadratic-decay physics with Score Matching + Differentiable Physics (SMDP).
- **Core Insight:** Bayesian UQ separates epistemic gaps from aleatoric noise, RealNVP computes exact log-det densities, and SMDP reverses bimodal physical decay.
- **Motivated By:** From 2.5: Handling multimodal inverse ambiguity with exact flows & SMDP
- **Landmark Refs:** thuerey2021pbdl, gal2016mcdropout, dinh2017realnvp, holzschuh2023smdp
- **Intros (6):** Why Inverse Physics Demands Honest Uncertainty and Distributions ; Separating Model Ignorance From Sensor Noise ; RealNVP Normalizing Flows Warp Gaussians Without Folding ; Why Affine Coupling Makes Exact Likelihoods O(D) ; Why Inverting Physical Decay Collapses Under MSE ; Merging Diffusion Time With Physical Time
- **Steps (4):** (1) Shrink Epistemic Uncertainty With More Data ; (2) Stack Invertible RealNVP Affine Coupling Layers ; (3) Reverse Quadratic Decay With SMDP Reverse-Time SDE ; (4) Compare Deterministic Probability Flow ODE
- **Quiz Topics (5):** Epistemic vs. Aleatoric ; RealNVP Exact Invertibility ; Why MSE Collapses on Quadratic Decay ; What Makes SMDP Unique ; SDE vs. Probability Flow ODE

### 3.1: Deformation, von Mises Yield & Hard Contact (`elastoplasticity-contact`)
- **Pillar / Track:** `pillar3` / Continuum Stress, Yield & Structural Collapse
- **Subtitle:** Finite strain invariance E vs linearized strain ε_lin, J₂ radial return F = F_e F_p, Signorini-Coulomb cones, and explicit CFL wave limits.
- **Core Insight:** Once deviatoric stress reaches the von Mises yield cylinder, radial return mapping converts excess elastic strain into permanent denting.
- **Motivated By:** From 3.4: Large rotations & permanent plastic denting under von Mises yield
- **Landmark Refs:** simo1998, acary2008, todorov2012mujoco, warp2022
- **Intros (6):** Separating Rigid Spin, True Stretch, and Permanent Denting ; Why Finite Strain E Cancels Spin While Linear Strain Fails ; Reversible Spring Stretch vs Permanent Plastic Dent (F = F_e F_p) ; Deviatoric Distortion, J₂ Radial Return, and Volume-Preserving Slip ; Hard Contact: Non-Penetration and the Coulomb Friction Cone ; Acoustic Wave Speed and the Explicit CFL Ceiling
- **Steps (4):** (1) Finite Strain F & Rotational Invariance ; (2) von Mises Yield & Permanent Denting ; (3) Signorini Non-Penetration & Friction Cone ; (4) Explicit CFL Limit vs Implicit Stepping
- **Quiz Topics (5):** Pure Rotation Under Finite vs Linearized Strain ; Multiplicative Elastoplasticity F = F_e F_p ; Signorini Non-Penetration Complementarity ; Stick-to-Slip Boundary in the Coulomb Cone ; Acoustic CFL Timestep Scaling

### 3.2: The Discontinuous Contact Gradient Wall (`contact-gradient-wall`)
- **Pillar / Track:** `pillar3` / Integrators, Differentiable Contact & Crash Models
- **Subtitle:** Why naive hard-contact autodiff (wp.Tape) stalls or explodes at grazing bounces, and how smoothing & implicit KKT restore descent.
- **Core Insight:** Rigid complementarity gives zero gradients before impact and infinite spikes at contact unless smoothed penalties or implicit KKT derivatives are used.
- **Motivated By:** From 3.6: Hard contact cliffs break autodiff; smoothing & KKT restore descent
- **Landmark Refs:** warp2022, todorov2012mujoco, hu2020difftaichi, acary2008
- **Intros (5):** Why Gradient Optimizers Hit a Wall at Grazing Collisions ; How Pathwise Autodiff (wp.Tape) Records Only One Branch ; Reading the Loss Curve and the Red Contact Cliff ; Penalty Springs vs Randomized Gaussian Smoothing ; Implicit KKT Sensitivity & Continuous Time-of-Impact
- **Steps (4):** (1) Grazing Bounces Create Cliffs ; (2) Why Hard Contact AD Stalls ; (3) Penalty Softening vs Randomized Smoothing ; (4) Implicit KKT & DiffTaichi / Newton
- **Quiz Topics (5):** Origin of the Grazing Contact Cliff ; Why Hard Contact AD Misses Unhit Surfaces ; Tradeoff of Penalty Softening ; How Randomized Smoothing Escapes Cliffs ; Two-Stage Smoothing + Implicit KKT Workflow

### 3.3: Crash Foundation Models: DeFormer & Crashtral (`deformer-crashtral`)
- **Pillar / Track:** `pillar3` / Integrators, Differentiable Contact & Crash Models
- **Subtitle:** Double-wall bumper beam pole crash comparing GNN rollout drift & illegal crossings against DeFormer contact edges and Crashtral geodesic/weld tokens.
- **Core Insight:** Local message-passing GNNs let colliding shells interpenetrate, whereas global contact-aware transformers preserve crush barriers in real time.
- **Motivated By:** From 3.5: Why GNNs cross shells & how DeFormer/Crashtral model full crashes
- **Landmark Refs:** sanchez2020gns, pfaff2021, deformer2026, geotransolver2025, crashtral2026, carcrashnet2026
- **Intros (5):** Can Fast Neural Surrogates Replace Hours of Car Crash Simulation? ; Double-Wall Bumpers, Spot Welds, and Energy Balance ; Message-Passing GNNs, Shell Crossings, and Rollout Drift ; DeFormer: Dynamic Proximity Edges and Energy Conservation ; Crashtral: Geodesic Patches, Weld Tokens, and Off-Center Hits
- **Steps (4):** (1) Rollout Error & Illegal Shell Crossings ; (2) Spot-Weld Rupture & Load Decoupling ; (3) DeFormer Contact Edges & Energy Balance ; (4) Crashtral Geodesic Snapshots & Off-Center Drift
- **Quiz Topics (5):** Why Fixed-Topology GNNs Cross Shells ; Effect of Spot-Weld Rupture ; Work-Energy Audit in Crash Rollouts ; DeFormer Contact Corrector Mechanism ; Why Geodesic Patch Tokens Matter

### 3.4: Cauchy Stress, Mohr's Circle & Q4 Locking (`stress-mohr-poisson-locking`)
- **Pillar / Track:** `pillar3` / Continuum Stress, Yield & Structural Collapse
- **Subtitle:** 2D traction cut-plane rotation, hydrostatic-deviatoric J₂ invariance, and Q4 finite-element shear/volumetric locking vs SRI/B-bar.
- **Core Insight:** Mohr's circle exposes hidden shear planes, while near-incompressible materials lock low-order elements unless reduced integration is used.
- **Landmark Refs:** hughes2000fem, simo1998, acary2008
- **Intros (6):** Why Internal Forces Depend on How You Slice a Beam ; Mohr's Circle, the 2θ Factor, and Downward +τ_n Convention ; Hydrostatic Pressure vs Deviatoric Shear Distortion ; Discretizing Beams Into Q4 Elements and 2×2 Gauss Points ; Shear Locking (Slender L/t) vs Volumetric Locking (ν → 0.5) ; Hourglass Modes vs Selective Reduced Integration (SRI / B-bar)
- **Steps (4):** (1) Cut-Plane Rotation & 2-Theta Synchronization ; (2) Hydrostatic Pressure vs von Mises J₂ Invariance ; (3) Q4 Shear Locking in Slender Beams ; (4) Volumetric Locking & SRI / B-bar Cure
- **Quiz Topics (5):** The 2-Theta Factor on Mohr's Circle ; Principal Planes and Zero Shear ; Why Uniform Pressure Does Not Yield Ductile Metals ; Why Near-Incompressibility Locks Full 2x2 Q4 Elements ; Avoiding Hourglassing While Curing Locking

### 3.5: Shell Buckling & Plastic Hinge Super-Folding (`shell-buckling-plastic-hinges`)
- **Pillar / Track:** `pillar3` / Continuum Stress, Yield & Structural Collapse
- **Subtitle:** Membrane (t) vs bending (t³) shell scaling, Euler-Southwell imperfect bifurcation, and Wierzbicki-Abramowicz square crush-can hinges.
- **Core Insight:** Thin-walled beams buckle at a critical load before folding into localized plastic hinges that absorb crash energy smoothly.
- **Motivated By:** From 3.1: Thin shells buckle cubically & fold into plastic crush hinges
- **Landmark Refs:** wierzbicki1983, hughes2000fem, simo1998, crashtral2026, carcrashnet2026
- **Intros (5):** Why Thin Metal Folds Like an Accordion to Absorb Impact ; Why Membrane Stiffness Scales as t and Bending as t³ ; Pinned Columns, Euler Buckling, and Initial Imperfection e₀ ; Plastic Hinge Moment M_p and Toroidal Corner Stretching ; Mean Crush Force P_m and Specific Energy Absorption (SEA)
- **Steps (4):** (1) Thin-Shell Membrane (t) vs Bending (t³) ; (2) Euler-Southwell Imperfect Column Bifurcation ; (3) Wierzbicki-Abramowicz Plastic Hinge Folding ; (4) Mean Crush Force P_m & Specific Energy Absorption
- **Quiz Topics (5):** Membrane vs Bending Thickness Scaling ; Effect of Imperfection e_0 in Southwell Buckling ; Physical Meaning of Plastic Fold Half-Wavelength H ; Why Crash Rails Target Progressive Folding ; Improving Specific Energy Absorption (SEA)

### 3.6: Time Integrators, Linkage & Contact Solvers (`time-integrators-contact-solvers`)
- **Pillar / Track:** `pillar3` / Integrators, Differentiable Contact & Crash Models
- **Subtitle:** Explicit CFL limits vs Backward Euler damping & Newmark-β conservation, 4-bar P-ADMM projection, and Penalty/PGS/XPBD/MuJoCo/IPC contact.
- **Core Insight:** Explicit central differences hit tight CFL wave limits, while implicit Newton and XPBD trade step size for solver stiffness.
- **Landmark Refs:** macklin2016xpbd, li2020ipc, acary2008, hughes2000fem, deformer2026
- **Intros (6):** How Timestepping Choices Decide If Vibrations Hold or Explode ; Highest Frequency ω_max, Checkerboard Modes, and Stepping Rules ; Spectral Amplification |ζ|, A-Stability, and Symplectic Balance ; 4-Bar Linkages, Joint Manifolds g(q) = 0, and P-ADMM ; Penalty, PGS, XPBD Compliance α̃ = 1/(k Δt²), and MuJoCo ; IPC Log-Barrier Cutoff d̂ and Continuous Collision Detection
- **Steps (4):** (1) Explicit CFL Limit on a 10-Mass Elastic Chain ; (2) Backward Euler Damping vs Newmark-β Conservation ; (3) 4-Bar Kinematic Constraints: Baumgarte vs P-ADMM ; (4) Contact Solvers & IPC Strict Non-Penetration
- **Quiz Topics (5):** Explicit Central Difference Stability Limit ; Hidden Drawback of Implicit Backward Euler ; Why Velocity-Only 4-Bar Constraints Tear Apart ; Role of Compliance in XPBD ; How IPC Guarantees Strict Non-Penetration

### 4.1: SE(3) Projection, VIO & Blackout Drift (`se3-vio-drift`)
- **Pillar / Track:** `pillar4` / 3D Rotations, Sensor Physics & SLAM
- **Subtitle:** Rigid-body SE(3) pinhole reprojection, IMU bias quadratic drift ½bₐΔt², and conformal hover brakes.
- **Core Insight:** Double-integrating a tiny accelerometer bias grows position error quadratically in time whenever camera tracking drops out.
- **Motivated By:** From 4.4: Tiny IMU biases explode quadratically during visual blackouts
- **Landmark Refs:** sola2017, tibshirani2019, asyncvla2026
- **Intros (6):** How Drones Keep Their Bearings When Cameras Go Dark ; Camera Viewing Cones, Landmarks, and the Sensor Strip ; SE(3) Coordinate Frames and Telephoto Anchor Loss ; Accelerometer Bias and Quadratic Blackout Drift ; Why Tiny Gyroscope Bias Creates Cubic Drift ; ESKF 2σ Ellipses, NEES Honesty, and Conformal Hover Brakes
- **Steps (4):** (1) SE(3) Camera Frames & Pinhole FOV ; (2) Visual Blackout: Quadratic + Cubic IMU Drift ; (3) Causal 7×7 ESKF Covariance vs Overconfident Q ; (4) Conformal Safety Tubes & Safe Hover Brake
- **Quiz Topics (5):** Effect of Focal Length on Camera FOV ; Scaling of IMU Drift During a Blackout ; Diagnosing Filter Overconfidence via NEES ; What Restores ESKF Uncertainty After Blackout ; Purpose of Split-Conformal Safety Tubes

### 4.2: 3D Gaussian Splatting & Simulation 2.0 (`gaussian-splatting-sim2`)
- **Pillar / Track:** `pillar4` / 3D/4D Neural Scenes & Predictive World Models
- **Subtitle:** Positive-definite Σ = R S Sᵀ Rᵀ splats, EWA projection, alpha compositing, and Newton contact coupling.
- **Core Insight:** Binding anisotropic 3D Gaussian covariances to physical rigid bodies and particles keeps photorealistic renders synchronized with contact.
- **Motivated By:** From 4.6: Coupling photorealistic 3DGS splats to rigid-body contact physics
- **Landmark Refs:** kerbl2023, robot3dgs2026
- **Intros (6):** Turning Casual Photos Into Fast Interactive 3D Worlds ; Keeping Every Splat Shape Valid With Σ = R S Sᵀ Rᵀ ; Flattening 3D Ellipsoids Onto Pixels With EWA Splatting ; Stacked Tinted Glass: Depth Sorting and Transmittance T(u) ; Why Photorealistic 3DGS Still Behaves Like a Ghost Town ; Binding Splats to Newton Contact Forces in Lockstep
- **Steps (4):** (1) Positive-Definite Covariance Σ = R S Sᵀ Rᵀ ; (2) EWA Projection & Front-to-Back Transmittance ; (3) The Ghost Town Problem in Vanilla 3DGS ; (4) Simulation 2.0: Velocity-Verlet + Newton Coupling
- **Quiz Topics (5):** Guaranteeing Valid Gaussian Covariances ; Front-to-Back Transmittance Attenuation ; Why Vanilla 3DGS Is a Ghost Town ; Transforming Coupled Splats During Rigid Motion ; Role of the EWA Perspective Jacobian J

### 4.3: World Models: RSSM & Video vs V-JEPA 2.1 (`world-models-jepa-mpc`)
- **Pillar / Track:** `pillar4` / 3D/4D Neural Scenes & Predictive World Models
- **Subtitle:** Why pixel decoders burn capacity on stochastic noise, how V-JEPA 2.1 plans in latent space, and EMA collapse.
- **Core Insight:** Predicting abstract visual representations lets JEPA world models plan goal-reaching MPC trajectories without wasting capacity on pixel clutter.
- **Motivated By:** From 4.2: Planning in V-JEPA latent space without wasting bits on pixel noise
- **Landmark Refs:** ha2018, hafner2023dreamerv3, bruce2024genie, lecun2022jepa, vjepa2_2025, vjepa21_2026, dinowm2024, cosmos3_2026, wayvegaia
- **Intros (6):** Predicting What Matters Without Memorizing Wind-Blown Leaves ; DreamerV3 RSSM, Video Diffusion, and Aleatoric Pixel Waste ; V-JEPA 2.1: Dropping the Pixel Decoder Completely ; Representation Collapse: The Constant-Vector Shortcut ; Stop-Gradient and EMA Momentum Stabilize Latent Space ; Imagining Obstacle Detours With iCEM and MPPI MPC
- **Steps (4):** (1) DreamerV3 RSSM & Aleatoric Pixel Waste ; (2) V-JEPA 2.1: Latent Prediction Without Pixels ; (3) Why EMA & Stop-Gradient Prevent Collapse ; (4) Zero-Mean Latent iCEM vs MPPI MPC
- **Quiz Topics (5):** Why Pixel Decoders Waste Capacity ; What Makes V-JEPA 2.1 Fast for Real-Time Planning ; Symptom of Latent Representation Collapse ; Comparing iCEM and MPPI Action Selection ; Role of Momentum Coefficient τ in EMA Updates

### 4.4: SO(3), Quaternions & se(3) Lie Algebra (`so3-quaternions-lie-algebra`)
- **Pillar / Track:** `pillar4` / 3D Rotations, Sensor Physics & SLAM
- **Subtitle:** Euler gimbal-lock Jacobian det E = cos θ, quaternion SLERP double-cover, Rodrigues exp, and se(3) Gauss-Newton.
- **Core Insight:** Euler angles lock into gimbal singularities that unit quaternions and Lie-algebra tangent updates avoid on SO(3).
- **Landmark Refs:** sola2017, barfoot2017, lynch2017
- **Intros (7):** Why 3D Orientations Do Not Behave Like Flat Numbers ; Nested Gimbal Rings and Intrinsic ZYX Order ; Pitch ±90° Gimbal Lock: Mechanical Collapse and Software Failure ; Why Four Numbers With Half-Angles Eliminate Poles ; Constant-Speed SLERP and the Opposite-Sign Detour ; Matching 6 Landmark Corners: Why Flat Matrix GD Shears ; 6-DoF Tangent Twists se(3) and Rodrigues' Exponential Map
- **Steps (4):** (1) ZYX Euler Gimbal Lock (det E = cos θ) ; (2) Quaternion Double-Cover & Shortest-Arc SLERP ; (3) 6-Pt Alignment: Euclidean Shear vs se(3) GN ; (4) Full Lie-Group Kinematics Synthesis
- **Quiz Topics (5):** Cause of ZYX Euler Gimbal Lock ; Quaternion Double-Cover Antipodal Pairs ; Why Multiplicative se(3) Steps Stay Rigid ; Minimal Degrees of Freedom of se(3) ; Choosing Quaternion Sign Before SLERP

### 4.5: EKF SLAM & Factor-Graph Bundle Adjustment (`ekf-factor-graph-slam`)
- **Pillar / Track:** `pillar4` / 3D Rotations, Sensor Physics & SLAM
- **Subtitle:** Joseph-form SE(2) EKF with χ² NIS outlier gating vs 16-pose (48×48) sparse LDLᵀ Gauss-Newton with Huber IRLS.
- **Core Insight:** Loop closures snap accumulated odometry drift back onto a globally consistent map when paired with robust Huber kernels.
- **Motivated By:** From 4.1: Closing corridor drift with Joseph EKF & Huber pose graphs
- **Landmark Refs:** dellaert2017fg, forster2017imu, barfoot2017
- **Intros (6):** How Robots Map Buildings Without Losing Track of Reality ; Inside the EKF Predict, Measure, and Update Cycle ; Why Joseph-Form Updates Keep Covariance Valid Forever ; Blocking +2.8 m Multipath Glitches With Mahalanobis NIS ; 48×48 Sparse Factor Graphs and Loop Closure ; Surviving Perceptual Aliasing With Huber IRLS
- **Steps (4):** (1) SE(2) EKF & Joseph Covariance Breathing ; (2) χ² NIS Gate Rejects a +2.8 m Glitch ; (3) 16-Pose Corridor Loop Closure & 48×48 Sparse H ; (4) Perceptual Aliasing vs Huber IRLS Recovery
- **Quiz Topics (5):** Why EKFs Use the Joseph Covariance Update ; Effect of the Chi-Squared NIS Outlier Gate ; Sparsity Structure of Factor-Graph Hessians ; Advantage of Factor Graphs Over Filtering ; How Huber IRLS Handles Perceptual Aliasing

### 4.6: Scene Reps: TSDF, NeRF & Dynamic 4DGS (`scene-reps-tsdf-nerf-4dgs`)
- **Pillar / Track:** `pillar4` / 3D/4D Neural Scenes & Predictive World Models
- **Subtitle:** 2D TSDF Marching Squares vs NeRF ray quadrature & Fourier PE vs PhysTwin 4DGS deformation-gradient splats.
- **Core Insight:** TSDF volumes, NeRF rays, and 4D Gaussian splats trade memory footprint, view-dependent appearance, and deformable editing speed.
- **Landmark Refs:** curless1996tsdf, mildenhall2020nerf, phystwin2025, robot3dgs2026
- **Intros (6):** Mapping Both Solid Mugs and Thin Cables in 3D ; TSDF Signed-Distance Cells and Zero-Crossings ; Why Coarse Voxel Grids Erase Thin Cables Completely ; NeRF Ray Quadrature and Surviving Transmittance ; Defeating MLP Spectral Bias With Fourier PE Bands ; PhysTwin 4DGS: Bending Gaussian Splats With Deformation Gradients
- **Steps (4):** (1) Try Not to Lose the Antenna ; (2) Skip the Voxels: Shoot a Continuous Ray ; (3) Now Bend It: Make Splats Obey Physics ; (4) Pick Your Representation (3-Up Synthesis)
- **Quiz Topics (5):** Nyquist Aliasing in TSDF Voxel Grids ; Role of Transmittance Along a NeRF Ray ; Preserving Valid Ellipsoids in Dynamic 4DGS ; Why High-Frequency PE Beats Finer Sampling Alone ; Matching Scene Representations to Robotics Tasks

### 4.7: World Model Internals: Genie LAM, Tokenizers & VICReg (`genie-lam-cosmos-jepa-internals`)
- **Pillar / Track:** `pillar4` / 3D/4D Neural Scenes & Predictive World Models
- **Subtitle:** How Genie discovers latent actions via VQ-VAE, why factorized tokens beat 3D attention, and how VICReg stops collapse.
- **Core Insight:** Latent action quantization extracts controllable verbs from unlabeled video while variance-covariance penalties prevent representation collapse.
- **Motivated By:** From 4.3: How Genie discovers latent actions & VICReg prevents collapse
- **Landmark Refs:** bruce2024genie, cosmos3_2026, dreamerv4_2025, bardes2022vicreg, vjepa21_2026, wayvegaia
- **Intros (7):** Learning Playable Controls From Unlabeled Raw Video ; Snapping Motion Vectors Onto a K=4 Prototype Codebook ; Why Oversized Codebooks (K=32) Memorize Background Noise ; Why Joint 3D Video Attention Explodes as (T·H·W)² ; Factorized Space+Time Attention and DreamerV4 Shortcuts ; Watching 32 Embedding Particles Collapse Under Naive MSE ; VICReg Variance-Covariance Forces and Singular-Value Rank
- **Steps (4):** (1) Genie LAM: K=4 Pure Action Discovery ; (2) Oversized Codebooks (K=32) Memorize Noise ; (3) Factorized Space+Time & DreamerV4 Rollouts ; (4) Live Collapse: Naive MSE vs VICReg
- **Quiz Topics (5):** Why Tight VQ-VAE Bottlenecks Discover Actions ; Factorized Space+Time vs Joint 3D Attention Cost ; What Happens Under Naive MSE Embedding Training ; Purpose of VICReg's Covariance Penalty ; DreamerV4 Block-Causal Shortcut Forcing

### 4.8: Sensor Physics & Closed-Loop Sim-to-Real (`sensor-physics-sim-to-real`)
- **Pillar / Track:** `pillar4` / 3D Rotations, Sensor Physics & SLAM
- **Subtitle:** SE(3) rolling-shutter skew, stereo z²/(fB) depth uncertainty, extrinsic shifts, and live RLS online SysID.
- **Core Insight:** Stereo depth uncertainty grows quadratically with range and rolling-shutter skew bends fast edges, breaking clean synthetic policies.
- **Motivated By:** From 4.5: Rolling shutters, stereo z² noise & open-loop replay fool sim-to-real
- **Landmark Refs:** barfoot2017, robot3dgs2026, forster2017imu, phystwin2025
- **Intros (6):** Why Spinning CMOS Cameras Bend Straight Corridor Pillars ; Why Stereo Depth Uncertainty Explodes as z² / (fB) ; Intrinsics vs Extrinsic Mount Tilts on Grazing Rays ; Why Open-Loop Replay Hides Closed-Loop Crashes ; Why Narrow DR Oscillates and Wide DR Lags Behind ; Closing the Gap Online With Recursive Least-Squares SysID
- **Steps (4):** (1) SE(3) Rolling-Shutter Pillar Skew ; (2) Stereo z²/(fB) Uncertainty & Extrinsic Offset ; (3) Open-Loop Replay Illusion vs Closed-Loop DR ; (4) Live Recursive Least-Squares Online SysID
- **Quiz Topics (5):** Cause of Rolling-Shutter Pillar Skew ; Reducing Far-Range Stereo Depth Uncertainty ; The Open-Loop Replay Illusion ; Tradeoff of Wide Domain Randomization ; Role of Forgetting Factor λ in RLS SysID

### 5.1: Impedance Control & Peg-in-Hole Physics (`impedance-peg-in-hole`)
- **Pillar / Track:** `pillar5` / Physical Manipulation, Contact & Tactile Sensing
- **Subtitle:** 2-link planar Jacobian τ = JᵀF, chamfer friction cones, and Hogan variable impedance compliance vs stiff VLA jamming.
- **Core Insight:** Stiff position control jams violently on slight alignment errors, whereas soft lateral impedance guides a peg smoothly down the chamfer.
- **Motivated By:** From 5.4: Why stiff position VLAs jam on chamfers & compliance slides cleanly
- **Landmark Refs:** hogan1985, compvla2026, fact2026
- **Intros (6):** Why Rigid Position Control Jams on Millimeter Contact ; Letting the Chamfer Guide a Soft Sideways Wrist ; Mapping Wrist Forces Back to Shoulder and Elbow Torques ; Reading the Anisotropic Compliance Ellipse ; The Coulomb Friction Cone and Surface Grip μ ; Preview: Adaptive Compliance and Wrench-History VLAs
- **Steps (4):** (1) Geometric Jacobian & Joint Torque Mapping ; (2) Why Stiff Vision-Only VLAs Jam ; (3) Coulomb Friction Cone Wedging Limit ; (4) CompVLA Compliance & FACT Force-Flow
- **Quiz Topics (5):** Virtual Work and the Transpose Jacobian ; Why Anisotropic Stiffness Beats Rigid Position Gains ; Coulomb Friction Cone Sliding Threshold ; Why Pure Vision VLAs Struggle With Tight Assembly ; How CompVLA and FACT Complement Each Other

### 5.2: VLMs, Flow VLAs (π0/SmolVLA) & RTC (`vlm-to-flow-vla-rtc`)
- **Pillar / Track:** `pillar5` / VLM/Flow Policies, World-Action & Edge Determinism
- **Subtitle:** Blockwise attention masks, 256-bin vs FAST DCT tokenization, continuous flow matching, and Real-Time Action Chunking (RTC).
- **Core Insight:** Asynchronous real-time chunking inpaints smooth action continuations across VLM inference latency without freezing the robot arm.
- **Motivated By:** From 5.6: Prefix-LM tokenization, RTC inpainting & VLA-FAIL/RECAP
- **Landmark Refs:** paligemma2024, rt2_2023, fast2025, pi0_2024, rtc2025, vlafail2026, recap2025
- **Intros (7):** How a VLA Brain Turns Pixels and Prompts Into Action Chunks ; Reading the 4×4 Attention Mask: Row Reads Column ; Protecting the Cached VLM Prefix From Noisy Action Samples ; From 256-Bin Staircases and FAST DCT to Continuous Flow ; The 160 ms GPU Latency Seam and Boundary Jerk ; Real-Time Action Chunking (RTC) Soft-Masked Flow ; Workspace OOD Guardrails (VLA-FAIL) and RECAP Recovery
- **Steps (5):** (1) PaliGemma Prefix-LM vs LLaVA Causal Mask ; (2) Discrete 256-Bin Staircase vs FAST DCT vs π₀ Flow ; (3) 160 ms Inference Delay & RTC Prefix Inpainting ; (4) VLA-FAIL: Catching Silent Hallucinations ; (5) RECAP (π*₀.₆): Turning Corrections Into Recovery
- **Quiz Topics (5):** Prefix-LM vs Causal Vision-Language Attention ; Why Flow Matching Replaces 256-Bin Tokens ; How RTC Prefix Inpainting Removes Boundary Jerk ; VLA-FAIL Zero-Sampling Safety Guardrail ; RECAP Classifier-Free Advantage Guidance

### 5.3: Combining VLMs, VLAs & World Models (`vla-world-model-synthesis`)
- **Pillar / Track:** `pillar5` / VLM/Flow Policies, World-Action & Edge Determinism
- **Subtitle:** Four embodied paradigms on a variable-friction tabletop: reactive VLA, latent V-JEPA MPC, unified UVA/Cosmos WAM, and RL arenas.
- **Core Insight:** Pairing fast reactive VLA chunks with forward world-model rollouts catches impending failures before physical contact occurs.
- **Motivated By:** From 5.2: Unifying reactive VLAs with predictive world-model shooting & RL
- **Landmark Refs:** pi05_2025, dinowm2024, vjepa21_2026, uva2025, cosmos3_2026, robot3dgs2026, recap2025
- **Intros (6):** Why Stopping Distance Explodes on Hidden Ice ; Why Memorized One-Shot Policies Overshoot Ice ; Simulating 7 Futures With a System-2 VLM and Shooting MPC ; How World-Model Mismatch Δμ Leaks Into Real Error ; Co-Training Video and Actions in One Diffusion Transformer ; Offline 3DGS Arena RL Distilled Into a 50 Hz Student
- **Steps (4):** (1) Why Reactive VLAs Slide Off Ice ; (2) Pattern 1: V-JEPA Shooting MPC & Δμ Mismatch ; (3) Pattern 2: Unified UVA / Cosmos World-Action Model ; (4) Pattern 3: 3DGS Arena & RECAP RL Distillation
- **Quiz Topics (5):** Why Reactive Policies Overshoot on Ice ; Sensitivity of Latent MPC to Model Bias ; Unified World-Action Model Test-Time Video Bypass ; Benefit of Offline 3DGS Arena Distillation ; Role of Exponential Weighting exp(β A) in RECAP

### 5.4: Manipulator Dynamics, Manipulability & DLS IK (`manipulator-dynamics-dls-ik`)
- **Pillar / Track:** `pillar5` / Physical Manipulation, Contact & Tactile Sensing
- **Subtitle:** RK4 Euler-Lagrange M(q)q̈ + C(q,q̇)q̇ + g(q), computed-torque ablation, Yoshikawa SVD ellipsoids, DLS IK & 3-link null-space.
- **Core Insight:** Near kinematic singularities, damped least-squares regularizes the Jacobian inverse so joint velocities stay bounded.
- **Landmark Refs:** lynch2017, siciliano2009, hogan1985
- **Intros (6):** Gravity Sag, Joint Coupling, and Velocity Whip in Fast Arms ; Canceling Nonlinear Physics With Computed-Torque Control ; Bicycle Gears at the Wrist: Velocity vs Force Ellipses ; Why Exact Inverse Kinematics Blows Up at Full Reach ; Taming Singularity Spikes With Damped Least-Squares (DLS) ; Fingertip on the Desk: Moving the Elbow Around a Pinned Hand
- **Steps (4):** (1) RK4 Euler-Lagrange Gravity & M₁₂ Coupling ; (2) SVD Yoshikawa Velocity vs Force Duality ; (3) Singularity Blowup vs Damped Least-Squares IK ; (4) 3-Link Redundant Null-Space Self-Motion
- **Quiz Topics (5):** Why Computed-Torque Control Cancels g(q) and C ; Yoshikawa Manipulability Index at Full Extension ; Upper Bound on Damped Least-Squares IK Steps ; Effect of Orthogonal Null-Space Projection ; Why Off-Diagonal Inertia M₁₂ Matters

### 5.5: Visuotactile Sensors, Hertz Contact & Incipient Slip (`tactile-visuotactile-slip`)
- **Pillar / Track:** `pillar5` / Physical Manipulation, Contact & Tactile Sensing
- **Subtitle:** Hertzian sphere-on-elastomer contact, Cattaneo-Mindlin partial-slip annulus, RGB photometric-stereo GelSight/DIGIT & Stribeck stiction limits.
- **Core Insight:** Visuotactile elastomers detect peripheral micro-slip inside the contact ring seconds before bulk sliding shows up in motor current.
- **Motivated By:** From 5.1: Catching annular micro-slip optically before current leaves stiction
- **Landmark Refs:** yuan2017gelsight, lambeta2020digit, hogan1985, fact2026
- **Intros (6):** Why Robot Fingers Need Skin When Cameras Get Blocked ; Turning 120° Colored LEDs Into 3D Dimple Shape ; How Squeeze Force F_n and Gel Softness E* Size the Patch ; Reading Pressure p(r), Shear Traction q(r), and Rim Micro-Slip ; Why Harmonic-Drive Stribeck Stiction Blinds Motor Current ; Tactile Lead Time Before Gross Slip and Object Drop
- **Steps (4):** (1) Press the Gel: Hertzian Contact Patch ; (2) Shear Until the Outer Ring Micro-Slips ; (3) Why Motor Current Misses Delicate Slip ; (4) Gross Slip & Tactile Safety Reflex
- **Quiz Topics (5):** Hertzian Contact Radius Scaling ; How GelSight Reconstructs 3D Surface Normals ; Partial-Slip Ring Fraction Before Gross Drop ; Advantage of Fingertip Tactile Skin Over RGB ; Overcoming Stiction Blindness in Fragile Grasps

### 5.6: Policy Lineage: ACT, Diffusion Policy & 2026 VLAs (`act-diffusion-policy-lineage`)
- **Pillar / Track:** `pillar5` / VLM/Flow Policies, World-Action & Edge Determinism
- **Subtitle:** CVAE posterior collapse & ACT temporal ensembling averaging, DDIM reverse denoising on sharp velocity reversals, and the 2026 VLA/WAM Pareto frontier.
- **Core Insight:** Action chunking smooths jittery frame-by-frame control, and diffusion or flow heads capture multi-modal grasp strategies.
- **Landmark Refs:** act2023, chi2023diffusion, ho2020, lipman2023, openvlaoft2025, smolvla2025, pi05_2025, recap2025, dreamzero2026
- **Intros (7):** Why MSE Loss Averages Two Safe Paths Into a Crash ; Style Dial z, KL Regularization β, and Posterior Collapse ; Overlapping Chunks exp(-m·j) and the Mode-Flip Trap ; Denoising One Coherent Chunk Over Receding Horizon (To, Tp, Ta) ; DDIM Steps and 1D Conv vs Temporal Self-Attention ; Reading Latency, VRAM, the Pareto Frontier, and SLA Crosshairs ; Three Waves: Autoregressive Tokens to Parallel Flow and WAMs
- **Steps (4):** (1) ACT CVAE: Bimodal Paths & KL Collapse ; (2) Exponential Ensembling & Mode-Flip Crash ; (3) Diffusion Policy: 1D Conv vs Self-Attention ; (4) 2026 VLA / WAM Architecture Pareto Frontier
- **Quiz Topics (5):** Why High KL Penalty Breaks ACT on Bimodal Tasks ; Comparing 1D Conv vs Temporal Self-Attention ; Receding-Horizon Execution vs Mode-Flip Averaging ; Unlocking >10× Faster VLA Control Frequency ; Role of DDIM Steps in Deterministic Denoising

### 5.7: Edge Roofline, INT8 Quantization & Real-Time Split-Compute (`edge-split-compute-determinism`)
- **Pillar / Track:** `pillar5` / VLM/Flow Policies, World-Action & Edge Determinism
- **Subtitle:** Jetson Xavier NX / Orin Nano Super / Thor Roofline bounds, VLA-Cache & BitVLA, 512-sample KL-Entropy INT8 calibration, and deterministic 100 Hz AsyncVLA loops.
- **Core Insight:** Splitting semantic VLM planning off-board from an onboard quantized flow head survives 200 ms network dropouts safely.
- **Motivated By:** From 5.2: Fitting VLAs inside Jetson DRAM walls & surviving 200 ms dropouts
- **Landmark Refs:** williams2009roofline, vlacache2025, bitvla2025, asyncvla2026
- **Intros (6):** Why Running a 3B VLA Onboard Hits the DRAM Bandwidth Wall ; Reading Arithmetic Intensity I, Ridge Point I*, and OOM ; BitVLA 1.58-Bit Ternary Weights and VLA-Cache Token Reuse ; How 6 Rare Outliers Ruin Min-Max INT8 Scaling ; KL-Entropy Calibration (IInt8EntropyCalibrator2) and Core SQNR ; Broomstick Over Wi-Fi: 4 Pendulums and AsyncVLA Watchdogs
- **Steps (4):** (1) Edge Roofline: Jetson DRAM Bandwidth Wall ; (2) BitVLA 1.58-Bit Weights & VLA-Cache Reuse ; (3) 512-Sample Heavy-Tailed INT8 Quantizer ; (4) 100 Hz Closed-Loop Pendulum & AsyncVLA
- **Quiz Topics (5):** Why Edge Single-Batch VLAs Hit the Memory Wall ; How BitVLA Breaks the DRAM Bandwidth Wall ; Effect of VLA-Cache Token Reuse ; Why Clipping Rare Outliers Improves Core SQNR ; Why Average Hz Fails Without Real-Time Determinism
