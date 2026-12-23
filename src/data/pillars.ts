import type { PillarId } from "../types/lab";

export type PillarGroup =
  | "I. Fundamental Theory Core"
  | "II-A. Foundation Models, Language & Spatial Vision"
  | "II-B. Embodied & Spatial Physical AI"
  | "II-C. Continuum & Engineering Physics";

export interface PillarSection {
  id: PillarId;
  code: string;
  title: string;
  shortTitle: string;
  group: PillarGroup;
  tier: "core" | "domain";
  color: string;
  tagline: string;
  solved2026: string[];
  openFrontier2027: string[];
  informsPillarIds?: PillarId[];
}

export interface PillarEdge {
  id: string;
  from: PillarId;
  to: PillarId;
  label: string;
  kind: "core" | "bridge";
}

export const SECTIONS: PillarSection[] = [
  {
    id: "foundations",
    code: "F0",
    title: "Cross-Pillar Physical & Mathematical Foundations",
    shortTitle: "Foundations",
    group: "I. Fundamental Theory Core",
    tier: "core",
    color: "#0f172a",
    tagline: "PDE conservation laws, 1-step generative transport, and distribution-free uncertainty bounds shared across every physical AI stack.",
    solved2026: [
      "Continuous-time flow matching and score SDEs unify fluid field generation, CAD latent synthesis, and robot action chunking.",
      "Split and weighted conformal prediction provide finite-sample coverage guarantees for scalar and field-level surrogate predictions.",
      "Lie-group SE(3) kinematics and exact conservation projections eliminate coordinate drift in multi-step rollouts."
    ],
    openFrontier2027: [
      "Single-step equilibrium-seeking drifting fields matching 50-step diffusion quality without ODE solver overhead.",
      "Covariate-shifted conformal recalibration during closed-loop inverse design and out-of-distribution policy rollouts.",
      "Hard physics residual enforcement inside generative inference without breaking sample diversity."
    ],
    informsPillarIds: ["pillar1", "pillar2", "pillar3", "pillar4", "pillar5", "pillar6_llm", "pillar7_cv"]
  },
  {
    id: "ml_theory",
    code: "F1",
    title: "Statistical Learning Theory & Optimization Foundations",
    shortTitle: "ML Theory",
    group: "I. Fundamental Theory Core",
    tier: "core",
    color: "#3b82f6",
    tagline: "Generalization bounds, VC dimension, PAC-Bayes priors, neural tangent kernels, and optimization landscape geometry.",
    solved2026: [
      "Exact NTK spectral analysis explains overparameterized network convergence rates.",
      "PAC-Bayes generalization bounds certify robust out-of-distribution performance.",
      "Sharpness-aware minimization guarantees flat minima and stable transfer."
    ],
    openFrontier2027: [
      "Non-asymptotic optimization dynamics in hierarchical pre-training regimes.",
      "Exact sample complexity bounds for multi-modal foundational architectures."
    ],
    informsPillarIds: ["pillar6_llm", "pillar7_cv", "pillar1"]
  },
  {
    id: "gen_diffusion",
    code: "F2",
    title: "Generative Modeling, Score & Diffusion Foundations",
    shortTitle: "Gen & Diffusion",
    group: "I. Fundamental Theory Core",
    tier: "core",
    color: "#8b5cf6",
    tagline: "Score-based stochastic differential equations, flow matching, optimal transport paths, and stochastic interpolants.",
    solved2026: [
      "Optimal transport conditional flow matching accelerates sampling to 1 to 4 steps.",
      "Score SDE formulations unify diffusion and generative ODE solvers.",
      "Stochastic interpolants provide exact trajectory coupling between empirical distributions."
    ],
    openFrontier2027: [
      "One-step consistency distillation maintaining full multi-modal entropy.",
      "Exact score estimation on non-Euclidean manifolds and high-dimensional graphs."
    ],
    informsPillarIds: ["pillar4", "pillar5", "pillar6_llm", "pillar7_cv"]
  },
  {
    id: "geom_dynamical",
    code: "F3",
    title: "Geometric Mechanics & Dynamical Systems",
    shortTitle: "Geom & Dynamical",
    group: "I. Fundamental Theory Core",
    tier: "core",
    color: "#ec4899",
    tagline: "Hamiltonian neural networks, symplectic integrators, Lie group symmetries, and attractor topology.",
    solved2026: [
      "Symplectic neural networks preserve total energy over millions of rollout steps.",
      "Equivariant graph networks enforce SE(3) symmetry in multi-body physical systems.",
      "Koopman operator theory linearizes nonlinear dynamical systems in lifted functional spaces."
    ],
    openFrontier2027: [
      "Data-driven discovery of unobserved conserved quantities in complex fluid-structure interaction.",
      "Global attractor stability guarantees for stochastic neural dynamical systems."
    ],
    informsPillarIds: ["pillar1", "pillar3", "pillar4"]
  },
  {
    id: "rl_sequential",
    code: "F4",
    title: "Sequential Decision Making & Reinforcement Learning",
    shortTitle: "RL & Sequential",
    group: "I. Fundamental Theory Core",
    tier: "core",
    color: "#f59e0b",
    tagline: "Markov decision processes, Bellman optimality, policy gradients, advantage-weighted regression, and model-based MPC.",
    solved2026: [
      "Offline RL with conservative Q-learning prevents out-of-distribution extrapolation errors.",
      "Group relative policy optimization stabilizes alignment without reward hacking.",
      "Model predictive path integral control handles contact-rich non-smooth dynamics."
    ],
    openFrontier2027: [
      "Hierarchical reinforcement learning with long-horizon temporal abstraction.",
      "Zero-shot sim-to-real transfer via world model predictive control."
    ],
    informsPillarIds: ["pillar5", "pillar4"]
  },
  {
    id: "pillar6_llm",
    code: "P6",
    title: "Foundation Models, Language & Reasoning Architectures",
    shortTitle: "LLMs & FMs",
    group: "II-A. Foundation Models, Language & Spatial Vision",
    tier: "domain",
    color: "#6366f1",
    tagline: "Transformer attention mechanisms, rotary embeddings, mixture-of-experts routing, state-space models, and alignment.",
    solved2026: [
      "Sub-quadratic state-space models (Mamba) scale linear sequence processing to millions of tokens.",
      "Mixture-of-experts architectures achieve massive parameter capacity with sparse activation.",
      "Direct preference optimization and GRPO align foundation models efficiently."
    ],
    openFrontier2027: [
      "Infinite context reasoning with verifiable self-correction and memory distillation.",
      "Unified multi-modal reasoning across text, code, math, and physical control streams."
    ],
    informsPillarIds: ["pillar5"]
  },
  {
    id: "pillar7_cv",
    code: "P7",
    title: "Spatial Computer Vision & Perceptual Representation",
    shortTitle: "Spatial CV",
    group: "II-A. Foundation Models, Language & Spatial Vision",
    tier: "domain",
    color: "#06b6d4",
    tagline: "Vision transformers, dense prediction, object detection, metric depth estimation, and BEV semantic perception.",
    solved2026: [
      "Foundation vision models (SAM, Marigold, DETR) achieve zero-shot segmentation and metric depth.",
      "Bird eye view transformation and lift-splat-shoot fuse multi-camera feeds into spatial occupancy.",
      "Group-equivariant CNNs and Vision Transformers enforce rotation and scale robustness."
    ],
    openFrontier2027: [
      "Real-time panoptic 4D reconstruction from dynamic uncalibrated sensor suites.",
      "Uncertainty-aware semantic scene completion for safety-critical navigation."
    ],
    informsPillarIds: ["pillar4", "pillar5"]
  },
  {
    id: "pillar4",
    code: "P4",
    title: "3D/4D Neural Representations & World Models",
    shortTitle: "World Models & 3DGS",
    group: "II-B. Embodied & Spatial Physical AI",
    tier: "domain",
    color: "#1baf7a",
    tagline: "Anisotropic 3D Gaussian splats coupled with physics engines, latent JEPA dynamics, and predictive MPC planning.",
    solved2026: [
      "3D Gaussian Splatting (3DGS) enables real-time photorealistic real-to-sim scene capture and robot workspace reconstruction.",
      "Latent Joint-Embedding Predictive Architectures (V-JEPA 2 / 2.1, DINO-WM) plan manipulation tasks without pixel reconstruction.",
      "Physics-grounded video world models (Cosmos 3, Genie, GAIA-1) synthesize action-conditioned multi-view rollouts."
    ],
    openFrontier2027: [
      "Tightly coupled 3DGS + Newton/Warp particle dynamics (Robot3DGS) surviving large deformations and occlusion.",
      "Long-horizon latent world models that remain physically calibrated beyond 5 to 10 second rollout horizons.",
      "Zero-shot sim-to-real uncertainty detection when world-model rollouts diverge from physical observations."
    ],
    informsPillarIds: ["pillar5"]
  },
  {
    id: "pillar5",
    code: "P5",
    title: "Embodied VLMs, VLAs & World-Action Models",
    shortTitle: "VLM, VLA & WAM",
    group: "II-B. Embodied & Spatial Physical AI",
    tier: "domain",
    color: "#e34948",
    tagline: "VLM-to-action tokenization, flow-matching action chunks, asynchronous real-time chunking, and world-action unification.",
    solved2026: [
      "VLA backbones (RT-2, OpenVLA, pi0, pi0.5, SmolVLA, GR00T N1) transfer web vision-language priors to multi-embodiment manipulation.",
      "DCT-based FAST tokenization and flow-matching action experts deliver 50 Hz smooth continuous robot trajectories.",
      "Dual-rate asynchronous inference with Real-Time Chunking (RTC) inpainting hides VLM latency on physical hardware."
    ],
    openFrontier2027: [
      "Unified Video-Action Models (UVA) co-training future world prediction and continuous action generation in one backbone.",
      "Failure-aware VLA diagnostics and compositional token compression (CompVLA, FACT) for onboard edge compute.",
      "Generalist bimanual and mobile manipulation under contact-rich force feedback and impedance modulation."
    ],
    informsPillarIds: []
  },
  {
    id: "pillar1",
    code: "P1",
    title: "Continuum Physics, CFD & Neural Operators",
    shortTitle: "CFD & Neural Operators",
    group: "II-C. Continuum & Engineering Physics",
    tier: "domain",
    color: "#2a78d6",
    tagline: "Navier-Stokes projection, shock-capturing compressible flows, and sub-quadratic physics-attention transformers on arbitrary 3D meshes.",
    solved2026: [
      "Physics-attention slice tokens (Transolver, GeoTransolver, AB-UPT) scale neural operators to 100k+ unstructured surface and volume cells.",
      "Fourier and Green's-function latent expansions (FNO, GLOBE) capture global elliptic pressure coupling in a single forward pass.",
      "Score-based generative CFD (GenCFD) and physics-based flow matching (PBFM) recover multi-modal turbulent statistics."
    ],
    openFrontier2027: [
      "Zero-shot generalization across Reynolds numbers spanning 4+ orders of magnitude and unseen separated-flow wakes.",
      "Exact discrete flux conservation (CFO) paired with sub-millisecond GPU inference for interactive aerodynamic design.",
      "Calibrated 3D conformal error bars on drag, lift, and local wall shear stress."
    ],
    informsPillarIds: ["pillar2"]
  },
  {
    id: "pillar2",
    code: "P2",
    title: "Differentiable CAD, Geometry & Inverse Design",
    shortTitle: "CAD & Inverse Design",
    group: "II-C. Continuum & Engineering Physics",
    tier: "domain",
    color: "#6250d6",
    tagline: "NURBS/B-Rep kernels, topological validity, adjoint shape gradients, and conformalized trust-region inverse design.",
    solved2026: [
      "Autoregressive and diffusion CAD generators (DeepCAD, BrepGen, Cadrille) produce valid parametric sketch-extrude and B-Rep topologies.",
      "Adjoint-coupled neural operators (GANO) compute drag and stress sensitivities wrt shape parameters in O(1) solver runs.",
      "Winding-number and SDF projections repair self-intersecting meshes into watertight simulation domains."
    ],
    openFrontier2027: [
      "Closed-loop verifiable CAD synthesis with programmatic OCCT kernel feedback and RL fine-tuning (Son 2026).",
      "Conformalized trust regions preventing optimizer exploitation of surrogate blind spots during inverse design.",
      "Self-supervised geometry-physics foundation embeddings (ShapeDINO) bridging CAD trees and PDE meshes."
    ],
    informsPillarIds: ["pillar3"]
  },
  {
    id: "pillar3",
    code: "P3",
    title: "Contact-Rich Solid Mechanics, Crash & Solvers",
    shortTitle: "Contact & Crash",
    group: "II-C. Continuum & Engineering Physics",
    tier: "domain",
    color: "#eb6834",
    tagline: "Hyperelasticity, plastic yield return-mapping, nonsmooth complementarity contact, and real-time structural buckling surrogates.",
    solved2026: [
      "Differentiable GPU kernels (Warp, DiffTaichi, MJWarp) parallelize thousands of contact-rich rigid and soft-body rollouts.",
      "Graph and mesh-free elastoplastic surrogates (GNS, Deformer) predict ductile yield and tearing at interactive rates.",
      "Automotive crash surrogates (CarCrashNet, Crashtral) approximate millimeter-level intrusion and energy absorption."
    ],
    openFrontier2027: [
      "Smooth gradient flow through stick-slip friction transitions and stiff impact discontinuities without gradient explosion.",
      "Coupled fluid-structure-contact multi-physics surrogates preserving energy and momentum invariants.",
      "Certified worst-case structural safety margins from neural crash surrogates."
    ],
    informsPillarIds: ["pillar4"]
  }
];

export const SECTION_BY_ID: Record<PillarId, PillarSection> = Object.fromEntries(
  SECTIONS.map((s) => [s.id, s])
) as Record<PillarId, PillarSection>;

export const PILLAR_EDGES: PillarEdge[] = [
  // Radial core links from Theory Core F0..F4
  {
    id: "core-f0-p1",
    from: "foundations",
    to: "pillar1",
    label: "Conservation laws & flow UQ",
    kind: "core"
  },
  {
    id: "core-f0-p2",
    from: "foundations",
    to: "pillar2",
    label: "Conformal trust & geometry",
    kind: "core"
  },
  {
    id: "core-f0-p3",
    from: "foundations",
    to: "pillar3",
    label: "Variational contact & Lie ops",
    kind: "core"
  },
  {
    id: "core-f0-p4",
    from: "foundations",
    to: "pillar4",
    label: "Latent dynamics & SE(3)",
    kind: "core"
  },
  {
    id: "core-f0-p5",
    from: "foundations",
    to: "pillar5",
    label: "Flow heads & drifting",
    kind: "core"
  },
  {
    id: "core-f1-p6",
    from: "ml_theory",
    to: "pillar6_llm",
    label: "NTK & generalization bounds",
    kind: "core"
  },
  {
    id: "core-f2-p6",
    from: "gen_diffusion",
    to: "pillar6_llm",
    label: "Score SDEs & flow matching",
    kind: "core"
  },
  {
    id: "core-f2-p7",
    from: "gen_diffusion",
    to: "pillar7_cv",
    label: "Optimal transport perception",
    kind: "core"
  },
  {
    id: "core-f3-p1",
    from: "geom_dynamical",
    to: "pillar1",
    label: "Symplectic CFD & Hamiltonian",
    kind: "core"
  },
  {
    id: "core-f4-p5",
    from: "rl_sequential",
    to: "pillar5",
    label: "GRPO & offline RL control",
    kind: "core"
  },

  // Domain bridges requested
  {
    id: "bridge-p6-p5",
    from: "pillar6_llm",
    to: "pillar5",
    label: "LLM reasoning to VLA actions",
    kind: "bridge"
  },
  {
    id: "bridge-p7-p4",
    from: "pillar7_cv",
    to: "pillar4",
    label: "Spatial vision to 3DGS",
    kind: "bridge"
  },
  {
    id: "bridge-p7-p5",
    from: "pillar7_cv",
    to: "pillar5",
    label: "Visuomotor perception to VLA",
    kind: "bridge"
  },
  {
    id: "bridge-p1-p2",
    from: "pillar1",
    to: "pillar2",
    label: "Adjoints & fast surrogates",
    kind: "bridge"
  },
  {
    id: "bridge-p2-p3",
    from: "pillar2",
    to: "pillar3",
    label: "Warp / Triton 3D ops",
    kind: "bridge"
  },
  {
    id: "bridge-p3-p4",
    from: "pillar3",
    to: "pillar4",
    label: "Newton / MJWarp contact",
    kind: "bridge"
  },
  {
    id: "bridge-p4-p5",
    from: "pillar4",
    to: "pillar5",
    label: "3DGS + Newton arenas",
    kind: "bridge"
  }
];
