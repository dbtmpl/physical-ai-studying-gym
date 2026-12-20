import type { PillarId } from "../types/lab";

export type PillarGroup =
  | "Shared Core"
  | "A. Continuum & Engineering Physics"
  | "B. Embodied & Spatial Physical AI";

export interface PillarSection {
  id: PillarId;
  code: string;
  title: string;
  shortTitle: string;
  group: PillarGroup;
  color: string;
  tagline: string;
  solved2026: string[];
  openFrontier2027: string[];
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
    code: "0",
    title: "Cross-Pillar Physical & Mathematical Foundations",
    shortTitle: "Foundations",
    group: "Shared Core",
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
    ]
  },
  {
    id: "pillar1",
    code: "P1",
    title: "Continuum Physics, CFD & Neural Operators",
    shortTitle: "CFD & Neural Operators",
    group: "A. Continuum & Engineering Physics",
    color: "#2a78d6",
    tagline: "Navier-Stokes projection, shock-capturing compressible flows, and sub-quadratic physics-attention transformers on arbitrary 3D meshes.",
    solved2026: [
      "Physics-attention slice tokens (Transolver, GeoTransolver, AB-UPT) scale neural operators to 100k+ unstructured surface & volume cells.",
      "Fourier and Green's-function latent expansions (FNO, GLOBE) capture global elliptic pressure coupling in a single forward pass.",
      "Score-based generative CFD (GenCFD) and physics-based flow matching (PBFM) recover multi-modal turbulent statistics."
    ],
    openFrontier2027: [
      "Zero-shot generalization across Reynolds numbers spanning 4+ orders of magnitude and unseen separated-flow wakes.",
      "Exact discrete flux conservation (CFO) paired with sub-millisecond GPU inference for interactive aerodynamic design.",
      "Calibrated 3D conformal error bars on drag, lift, and local wall shear stress."
    ]
  },
  {
    id: "pillar2",
    code: "P2",
    title: "Differentiable CAD, Geometry & Inverse Design",
    shortTitle: "CAD & Inverse Design",
    group: "A. Continuum & Engineering Physics",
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
    ]
  },
  {
    id: "pillar3",
    code: "P3",
    title: "Contact-Rich Solid Mechanics, Crash & Solvers",
    shortTitle: "Contact & Crash",
    group: "A. Continuum & Engineering Physics",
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
    ]
  },
  {
    id: "pillar4",
    code: "P4",
    title: "3D/4D Neural Representations & World Models",
    shortTitle: "World Models & 3DGS",
    group: "B. Embodied & Spatial Physical AI",
    color: "#1baf7a",
    tagline: "Anisotropic 3D Gaussian splats coupled with physics engines, latent JEPA dynamics, and predictive MPC planning.",
    solved2026: [
      "3D Gaussian Splatting (3DGS) enables real-time photorealistic real-to-sim scene capture and robot workspace reconstruction.",
      "Latent Joint-Embedding Predictive Architectures (V-JEPA 2 / 2.1, DINO-WM) plan manipulation tasks without pixel reconstruction.",
      "Physics-grounded video world models (Cosmos 3, Genie, GAIA-1) synthesize action-conditioned multi-view rollouts."
    ],
    openFrontier2027: [
      "Tightly coupled 3DGS + Newton/Warp particle dynamics (Robot3DGS) surviving large deformations and occlusion.",
      "Long-horizon latent world models that remain physically calibrated beyond 5–10 second rollout horizons.",
      "Zero-shot sim-to-real uncertainty detection when world-model rollouts diverge from physical observations."
    ]
  },
  {
    id: "pillar5",
    code: "P5",
    title: "Embodied VLMs, VLAs & World-Action Models",
    shortTitle: "VLM, VLA & WAM",
    group: "B. Embodied & Spatial Physical AI",
    color: "#e34948",
    tagline: "VLM-to-action tokenization, flow-matching action chunks, asynchronous real-time chunking, and world-action unification.",
    solved2026: [
      "VLA backbones (RT-2, OpenVLA, π0, π0.5, SmolVLA, GR00T N1) transfer web vision-language priors to multi-embodiment manipulation.",
      "DCT-based FAST tokenization and flow-matching action experts deliver 50 Hz smooth continuous robot trajectories.",
      "Dual-rate asynchronous inference with Real-Time Chunking (RTC) inpainting hides VLM latency on physical hardware."
    ],
    openFrontier2027: [
      "Unified Video-Action Models (UVA) co-training future world prediction and continuous action generation in one backbone.",
      "Failure-aware VLA diagnostics and compositional token compression (CompVLA, FACT) for onboard edge compute.",
      "Generalist bimanual & mobile manipulation under contact-rich force feedback and impedance modulation."
    ]
  }
];

export const SECTION_BY_ID: Record<PillarId, PillarSection> = Object.fromEntries(
  SECTIONS.map((s) => [s.id, s])
) as Record<PillarId, PillarSection>;

export const PILLAR_EDGES: PillarEdge[] = [
  // Radial core links from Section 0
  {
    id: "core-p1",
    from: "foundations",
    to: "pillar1",
    label: "Conservation laws & flow UQ",
    kind: "core"
  },
  {
    id: "core-p2",
    from: "foundations",
    to: "pillar2",
    label: "Conformal trust & geometry",
    kind: "core"
  },
  {
    id: "core-p3",
    from: "foundations",
    to: "pillar3",
    label: "Variational contact & Lie ops",
    kind: "core"
  },
  {
    id: "core-p4",
    from: "foundations",
    to: "pillar4",
    label: "Latent dynamics & SE(3)",
    kind: "core"
  },
  {
    id: "core-p5",
    from: "foundations",
    to: "pillar5",
    label: "Flow heads & drifting",
    kind: "core"
  },

  // Exact cross-pillar bridges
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
  },
  {
    id: "bridge-p5-p4",
    from: "pillar5",
    to: "pillar4",
    label: "World-model MPC & flow heads",
    kind: "bridge"
  }
];
