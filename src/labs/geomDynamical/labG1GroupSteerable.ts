import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeGroupSteerableConv,
  type GroupSteerableResult
} from "../../sim/geomDynamicalCore";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export interface LabG1Sim {
  view: "c4" | "steerable";
  rotIdx: number;
  irrepM: number;
  steerTheta: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "c4",
  rotIdx: 1,
  irrepM: 1,
  steerTheta: 1.05
};

function toSimParams(params: LabParams): LabG1Sim {
  const viewRaw = String(params.view ?? "c4");
  const view: "c4" | "steerable" = viewRaw === "steerable" ? "steerable" : "c4";
  const rotIdx = ((Math.round(Number(params.rotIdx ?? 1)) % 4) + 4) % 4;
  const irrepM = clamp(Math.round(Number(params.irrepM ?? 1)), 0, 2);
  const steerTheta = clamp(Number(params.steerTheta ?? 1.05), 0, 6.28);
  const lastParamsKey = `${view}|${rotIdx}|${irrepM}|${steerTheta.toFixed(2)}`;
  return { view, rotIdx, irrepM, steerTheta, lastParamsKey };
}

function syncSimWithParams(sim: LabG1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabG1Inspector: React.FC<LabInspectorProps<LabG1Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "c4", label: "C4 Lifting" },
        { key: "steerable", label: "Steerable Irreps" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 10px",
              borderRadius: "6px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.view === v.key ? PALETTE.blue : PALETTE.soft,
              color: p.view === v.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          v.label
        )
      )
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Rotation Index rotIdx: ${p.rotIdx} (*90 deg)`),
      React.createElement("input", {
        type: "range",
        min: 0,
        max: 3,
        step: 1,
        value: p.rotIdx,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("rotIdx", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Harmonic Order m: ${p.irrepM}`),
      React.createElement("input", {
        type: "range",
        min: 0,
        max: 2,
        step: 1,
        value: p.irrepM,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("irrepM", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Steering Angle theta: ${p.steerTheta.toFixed(2)} rad`),
      React.createElement("input", {
        type: "range",
        min: 0,
        max: 6.28,
        step: 0.1,
        value: p.steerTheta,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("steerTheta", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labG1GroupSteerable: LabDefinition<LabG1Sim> = {
  slug: "group-convolutions-steerable-irreps",
  code: "G.1",
  pillarId: "geom_dynamical",
  title: "Group Convolutions, Steerable CNNs & Irreducible Representations",
  shortTitle: "Group & Steerable CNNs",
  subtitle: "C4 lifting equivariance versus planar CNNs, cyclic channel permutation, and continuous circular-harmonic irreps.",
  tags: ["ML Theory", "ML Architecture", "Foundational"],
  previewKind: "group-steerable",
  controlsSummary: "Switch between discrete C4 group conv and continuous steerable irrep views, rotate input angle, and vary harmonic order m.",
  landmarkPapers: ["cohen2016group", "weiler2019e2cnn", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabG1Sim => toSimParams(params),
  resetSim: (sim: LabG1Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "c4-90",
      label: "C4 Rotation 90 deg",
      description: "Compare planar CNN failure against exact C4 group convolution equivariance under 90-degree rotation.",
      params: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "c4-180",
      label: "C4 Rotation 180 deg",
      description: "Examine cyclic channel permutation by 2 steps under 180-degree group rotation.",
      params: { view: "c4", rotIdx: 2, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "steer-m1",
      label: "Steerable Harmonic m=1",
      description: "Continuous circular harmonic basis rotating via 2x2 irrep matrix with m=1.",
      params: { view: "steerable", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "steer-m2",
      label: "Steerable Harmonic m=2",
      description: "Double frequency circular harmonic basis with m=2 demonstrating higher-order rotational steering.",
      params: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.78 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "C4 Lifting", value: "c4" },
        { label: "Steerable Irreps", value: "steerable" }
      ]
    },
    {
      kind: "slider",
      key: "rotIdx",
      label: "Rotation rotIdx",
      min: 0,
      max: 3,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "c4") === "c4"
    },
    {
      kind: "slider",
      key: "irrepM",
      label: "Harmonic Order m",
      min: 0,
      max: 2,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "c4") === "steerable"
    },
    {
      kind: "slider",
      key: "steerTheta",
      label: "Steering Angle theta",
      min: 0,
      max: 6.28,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "c4") === "steerable"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Symmetry Breaking",
      title: "Why Planar CNNs Fail Under Rotation",
      body: "Standard planar CNNs use fixed translation filters that lack rotational symmetry. When an image or feature map is rotated by 90 degrees, standard convolutions return unaligned responses because grid filters do not transform covariantly with spatial rotations.",
      callout: "Planar convolutions break equivariance under discrete rotations.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-2",
      kicker: "Lifting Convolutions",
      title: "Lifting Planar Signals to the C4 Group",
      body: "Cohen and Welling (2016) introduced group convolutions by lifting planar filters across discrete rotations in C4. Instead of a single output channel, group convolutions produce multiple orientation channels that rotate cyclically under input transformations.",
      callout: "Lifting maps functions on planes to functions on the semi-direct product group C4.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-3",
      kicker: "Equivariant Mapping",
      title: "Cyclic Channel Permutation",
      body: "Under a 90-degree group rotation by rotIdx, C4 lifting group convolution channels undergo exact cyclic permutation. This ensures that the output feature map rotates precisely in tandem with the input, linking group equivariance to symplectic conservation in [Lab 0.5](#lab=lagrangian-symplectic-equivariance).",
      callout: "Group convolution channels permute cyclically while preserving equivariant response norms.",
      presetPatch: { view: "c4", rotIdx: 2, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Steerability",
      title: "Continuous Circular Harmonics & Irreps",
      body: "Generalizing discrete groups to continuous groups like SO(2) leads to steerable CNNs (Weiler and Cesa 2019). Filters are constructed from radial profiles times circular harmonics exp(i m phi), which transform under 2x2 irreducible representation matrices rho_m(theta).",
      callout: "Irreducible representations decompose feature spaces into independent transformation subspaces.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-5",
      kicker: "Higher Dimensions",
      title: "Scaling to 3D Rotations and Lie Groups",
      body: "The principles of irreducible representations and steerable filters extend directly from 2D planar rotations to 3D rotations in SO(3), spherical harmonics, and Lie group symmetries studied in [Lab 4.4](#lab=so3-quaternions-lie-algebra).",
      callout: "Steerable CNN architectures unify group theory and deep learning across dimensions.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.78 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Exposing Planar Equivariance Failure",
      body: "In the left panel, an asymmetric L-shaped motif is rotated by rotIdx * 90 degrees. In C4 view mode, compare the planar convolution error versus the group convolution error. Increase rotIdx from 0 to 1 to observe the planar equivariance error jump significantly while group convolution error remains below 1e-10.",
      tryPrompt: "Set rotation index rotIdx to 1 or higher to expose nonzero planar convolution equivariance error.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 },
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Standard spatial filters are tied to fixed Cartesian grid axes, causing planar convolution outputs to mismatch rotated feature responses.",
      takeaway: "Planar CNNs lack rotation equivariance, whereas group convolutions maintain zero equivariance error.",
      goal: {
        prompt: "Rotate rotIdx to 1 or higher in C4 view to see planar equivariance error rise while group error stays near zero.",
        check: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return sim.view === "c4" && sim.rotIdx >= 1 && r.planarEquivError > 0.01 && r.groupEquivError < 1e-10;
        },
        progressText: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return `rotIdx = ${sim.rotIdx}, planarErr = ${r.planarEquivError.toFixed(3)}, groupErr = ${r.groupEquivError.toExponential(1)}`;
        }
      },
      formalization: {
        label: "Planar vs Group Equivariance",
        formula: "L_{g} \\circ f \\neq f \\circ L_{g} \\quad \\text{vs} \\quad [L_{g} \\star \\psi](g) = [\\star \\psi](g^{-1} g)",
        citations: ["cohen2016group", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why do standard planar CNN feature maps fail to commute with 90-degree rotations?",
        options: [
          "Convolution kernels use floating-point precision",
          "Fixed Cartesian grid filter weights do not transform covariantly with spatial rotations",
          "Input images must be normalized to unit variance first",
          "The activation function is non-linear"
        ],
        correctIndex: 1,
        explanation: "Planar filters are anchored to rigid pixel axes, so rotating the input breaks filter-feature alignment."
      }
    },
    {
      id: "step-2",
      title: "Cyclic C4 Channel Permutation",
      body: "In C4 view mode, raise rotation index rotIdx to 2 (180 degrees). Examine the four orientation channels on the right panel. Notice how rotating the input motif by 180 degrees cyclically shifts the four group convolution orientation channels by 2 steps exactly.",
      tryPrompt: "Set rotation index rotIdx to 2 to observe exact cyclic channel permutation.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Group Lift",
          title: "Cyclic Channel Shifts",
          body: "Group convolutions lift 2D planes into 4 orientation sheets, ensuring that rotating the input cyclically permutes the output channels.",
          callout: "Observe the 2x2 grid of orientation heatmaps shift by 2 channels."
        }
      ],
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4-channels"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Group convolutions map spatial planes into orientation spaces, where spatial rotation translates directly into cyclic channel indexing.",
      takeaway: "C4 group convolutions translate spatial rotations into exact cyclic channel permutations.",
      goal: {
        prompt: "Set rotation index rotIdx to 2 (180 degrees) in C4 view.",
        check: (sim: LabG1Sim) => sim.view === "c4" && sim.rotIdx === 2,
        progressText: (sim: LabG1Sim) => `rotIdx = ${sim.rotIdx} (target === 2)`
      },
      formalization: {
        label: "C4 Group Action",
        formula: "[g \\cdot f](x, h) = f(g^{-1} x, g^{-1} h)",
        citations: ["cohen2016group", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens to the four C4 orientation channels when the input image is rotated by 90 degrees (rotIdx = 1)?",
        options: [
          "All channels become zero",
          "Channels undergo a cyclic shift of 1 step",
          "Channels are inverted in sign",
          "Channels remain completely unchanged"
        ],
        correctIndex: 1,
        explanation: "A 90-degree spatial rotation corresponds to a group translation that cyclically shifts the orientation channels by 1."
      }
    },
    {
      id: "step-3",
      title: "Continuous Steerable Harmonics (m=1)",
      body: "Switch to Steerable Irreps view mode. The left panel shows the continuous circular harmonic basis psi_m for harmonic order m. Raise harmonic order irrepM to 1 and vary the steering angle theta to observe orientation phase shifting governed by the 2x2 irrep matrix rho_m(theta).",
      tryPrompt: "Switch to Steerable view and set harmonic order m to 1.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 0, steerTheta: 0.6 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Harmonic Basis",
          title: "Circular Harmonics and Irreps",
          body: "Steerable CNNs decompose filters into radial functions and angular circular harmonics that transform via irreducible representations.",
          callout: "Watch the 2x2 irrep matrix update as you steer theta."
        }
      ],
      visibleControls: ["view", "irrepM", "steerTheta"],
      visibleLayers: ["steerable"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Circular harmonics of order m acquire a phase shift of m*theta under rotation, represented compactly by 2x2 orthogonal matrices.",
      takeaway: "Steerable CNNs achieve continuous rotation equivariance using circular harmonic irreps.",
      goal: {
        prompt: "Switch to Steerable view and set harmonic order irrepM to 1 or higher.",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM >= 1,
        progressText: (sim: LabG1Sim) => `view = steerable, irrepM = ${sim.irrepM} (target >= 1)`
      },
      formalization: {
        label: "SO(2) Irreducible Representation",
        formula: "\\rho_m(\\theta) = \\begin{pmatrix} \\cos(m\\theta) & -\\sin(m\\theta) \\\\ \\sin(m\\theta) & \\cos(m\\theta) \\end{pmatrix}",
        citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "How does a circular harmonic feature of order m transform under an in-plane rotation by angle theta?",
        options: [
          "It scales uniformly by theta",
          "It rotates by angle m*theta according to the 2x2 irrep matrix rho_m(theta)",
          "It vanishes completely",
          "It converts into a scalar invariant"
        ],
        correctIndex: 1,
        explanation: "Harmonic order m couples rotation angle theta into m*theta phase rotation via the 2x2 rotation matrix rho_m(theta)."
      }
    },
    {
      id: "step-4",
      title: "Higher-Order Steering and Zero Error",
      body: "In Steerable Irreps view with harmonic order irrepM set to 2, drag the steering angle theta to 1.5 radians or higher. Verify in the HUD and right panel readout that the direct coordinate rotation matches the linear irrep combination with steering error below 1e-10.",
      tryPrompt: "Set harmonic order m to 2 and steer angle theta to 1.5 radians or higher.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Equivariance",
          title: "Verifying Steerable Equivariance",
          body: "The direct rotated harmonic matches the linear irrep matrix combination to machine precision across all continuous angles.",
          callout: "Confirm steerError remains < 1e-10."
        }
      ],
      visibleControls: ["irrepM", "steerTheta"],
      visibleLayers: ["steerable-error"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Linear combinations of cosine and sine harmonic responses via rho_m(theta) exactly replicate spatial coordinate rotation.",
      takeaway: "Steerable filter banks guarantee continuous rotation equivariance with zero approximation error.",
      goal: {
        prompt: "Set harmonic order m to 2 and steer angle theta to 1.5 or higher in Steerable view.",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM === 2 && sim.steerTheta >= 1.5,
        progressText: (sim: LabG1Sim) => `irrepM = ${sim.irrepM}, theta = ${sim.steerTheta.toFixed(2)} (target >= 1.5)`
      },
      formalization: {
        label: "Equivariant Feature Transformation",
        formula: "f(R_{-\\theta} x) = \\rho_m(\\theta) f(x)",
        citations: ["weiler2019e2cnn", "cohen2016group"]
      },
      microCheck: {
        question: "What does a near-zero steerError (< 1e-10) confirm in steerable feature spaces?",
        options: [
          "The neural network has converged to zero loss",
          "The direct spatial coordinate rotation matches the linear irrep matrix transformation exactly",
          "The input image contains no noise",
          "The group order is infinite"
        ],
        correctIndex: 1,
        explanation: "Steerable equivariance states that transforming the input is identical to transforming the output via the irrep matrix."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Planar CNN Limitation",
      kicker: "Equivariance",
      question: "Why do standard planar CNNs fail to maintain equivariance under 90-degree image rotations?",
      options: [
        "Planar filters have too many parameters",
        "Cartesian grid convolution kernels are anchored to fixed spatial axes and do not transform covariantly",
        "Activation functions remove directional information",
        "Pooling layers discard all spatial structure"
      ],
      correctIndex: 1,
      hint: "Consider how a 3x3 pixel stencil aligns with rotated shapes.",
      explanation: "Standard convolutions use rigid Cartesian grid stencils that mismatch rotated spatial features."
    },
    {
      id: "quiz-2",
      title: "C4 Lifting Convolutions",
      kicker: "Group Convolutions",
      question: "What is the primary role of lifting convolutions in C4 group CNNs?",
      options: [
        "To reduce the number of feature channels",
        "To convert color images into grayscale",
        "To map planar signals onto the semi-direct product group by generating orientation channels",
        "To compute fully connected classification logits"
      ],
      correctIndex: 2,
      hint: "Think about lifting functions from base space to group space.",
      explanation: "Lifting convolutions apply rotated copies of filters to lift planar features into orientation channels."
    },
    {
      id: "quiz-3",
      title: "Cyclic Channel Permutation",
      kicker: "C4 Group Action",
      question: "How do the C4 orientation channels respond when the input image is rotated by 90 degrees?",
      options: [
        "They undergo an exact cyclic permutation of channels",
        "They are multiplied by a random noise matrix",
        "They remain completely static",
        "They collapse into a single scalar channel"
      ],
      correctIndex: 0,
      hint: "Rotation in base space corresponds to cyclic shift in group orientation space.",
      explanation: "Group convolutions translate spatial rotation into cyclic permutation of the orientation feature channels."
    },
    {
      id: "quiz-4",
      title: "Continuous Steerability",
      kicker: "Circular Harmonics",
      question: "How are steerable filter bases constructed for continuous rotation groups like SO(2)?",
      options: [
        "Using random polynomial coefficients",
        "Using fully connected dense layers",
        "Using boxcar threshold filters",
        "Using radial profiles multiplied by circular harmonics exp(i m phi)"
      ],
      correctIndex: 3,
      hint: "Fourier-like angular decomposition in polar coordinates.",
      explanation: "Steerable filters decompose into radial functions and angular circular harmonic basis functions."
    },
    {
      id: "quiz-5",
      title: "Irreducible Representations",
      kicker: "Irreps",
      question: "What does the 2x2 matrix rho_m(theta) represent in steerable CNN feature spaces?",
      options: [
        "A spatial translation matrix",
        "An irreducible representation (irrep) governing how harmonic order m features transform under rotation by theta",
        "A loss function scaling factor",
        "A covariance matrix of pixel intensities"
      ],
      correctIndex: 1,
      hint: "Irreps describe linear transformations of feature subspaces under symmetry group actions.",
      explanation: "rho_m(theta) is the 2x2 orthogonal irrep matrix transforming harmonic order m features under in-plane rotation."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Group Equivariant Convolutional Networks",
      category: "theory",
      markdown: "Cohen and Welling (2016) introduced Group Equivariant CNNs (G-CNNs), proving that equivariance under symmetry groups such as C4 or p4m can be built directly into convolutional layers by sharing weights across group elements.",
      formula: "[f \\star \\psi](g) = \\sum_{x} f(x) \\psi(g^{-1} x)",
      citations: ["cohen2016group"]
    },
    {
      id: "dd-2",
      title: "General E(2)-Equivariant Steerable CNNs",
      category: "architecture",
      markdown: "Weiler and Cesa (2019) generalized steerable CNNs to arbitrary compact groups and Euclidean spaces E(2), constructing complete steerable filter bases using spherical and circular harmonics coupled with irrep matrix actions.",
      formula: "f(R_{-\\theta} x) = \\rho_j(\\theta) f(x)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-3",
      title: "UvA Deep Learning II: Group & Steerable Equivariance",
      category: "systems",
      markdown: "The UvA Deep Learning course notes (Lippe 2025) formalize lifting convolutions, group action properties, steerable feature spaces, and their applications to molecular modeling and physical simulation.",
      formula: "h_{l+1} = \\rho_{\\text{out}}(g) (h_l \\star \\psi)",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG1Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 20,
        radius: 10,
        label: `rot: ${state.sim.rotIdx * 90} deg`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG1Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "c4") {
        sim.rotIdx = (sim.rotIdx + (pointer.dx > 5 ? 1 : pointer.dx < -5 ? -1 : 0) + 4) % 4;
      } else {
        sim.steerTheta = clamp(sim.steerTheta + pointer.dx * 0.02, 0, 6.28);
      }
    }
  },

  getHud: (sim: LabG1Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeGroupSteerableConv({
      rotIdx: sim.rotIdx,
      irrepM: sim.irrepM,
      steerTheta: sim.steerTheta
    });
    return [
      { label: "View Mode", value: sim.view.toUpperCase(), tone: "blue" },
      { label: "Rotation", value: `${sim.rotIdx * 90} deg`, tone: "ink" },
      { label: "Harmonic m", value: String(sim.irrepM), tone: "purple" },
      { label: sim.view === "c4" ? "Group Err" : "Steer Err", value: (sim.view === "c4" ? res.groupEquivError : res.steerError).toExponential(1), tone: "green" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG1Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeGroupSteerableConv({
      rotIdx: sim.rotIdx,
      irrepM: sim.irrepM,
      steerTheta: sim.steerTheta
    });

    if (sim.view === "c4") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Rotated 9x9 Input (rotIdx=${sim.rotIdx})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "C4 Lifting Channels (2x2 Grid)", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 9x9 input grid heatmap + Planar vs Group Equiv Error bars
      const cx = left.x + left.w * 0.5;
      const gridSz = 9;
      const cellSz = Math.min((left.w - 32) / gridSz, (left.h - 90) / gridSz);
      const startX = cx - (gridSz * cellSz) * 0.5;
      const startY = left.y + 24;

      ctx.save();
      for (let r = 0; r < gridSz; r++) {
        for (let c = 0; c < gridSz; c++) {
          const val = res.inputGrid[r][c];
          ctx.fillStyle = val > 0.5 ? PALETTE.blue : "#f1f5f9";
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.5;
          ctx.fillRect(startX + c * cellSz, startY + r * cellSz, cellSz, cellSz);
          ctx.strokeRect(startX + c * cellSz, startY + r * cellSz, cellSz, cellSz);
        }
      }

      // Equivalence error bar comparison below grid
      const barY = startY + gridSz * cellSz + 14;
      const maxErr = Math.max(0.1, res.planarEquivError, res.groupEquivError);
      const barWMax = left.w - 28;
      const pW = Math.max(4, Math.min(barWMax, (res.planarEquivError / maxErr) * barWMax));
      const gW = Math.max(4, Math.min(barWMax, (res.groupEquivError / maxErr) * barWMax));

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Planar Equiv Error: ${res.planarEquivError.toFixed(4)}`, left.x + 14, barY);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(left.x + 14, barY + 4, pW, 10);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(`Group Equiv Error: ${res.groupEquivError.toExponential(1)}`, left.x + 14, barY + 28);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(left.x + 14, barY + 32, gW, 10);

      // Right panel: 2x2 grid of 4 C4 lifted orientation channels (7x7 each)
      const rx = right.x + 14;
      const ry = right.y + 22;
      const channelNames = isCompact
        ? ["0 deg", "90 deg", "180 deg", "270 deg"]
        : ["Ch 0 (0 deg)", "Ch 1 (90 deg)", "Ch 2 (180 deg)", "Ch 3 (270 deg)"];
      const gapX = isCompact ? 16 : 12;
      const subSz = Math.min((right.w - 28 - gapX) * 0.5, (right.h - 52) * 0.5);
      for (let ch = 0; ch < 4; ch++) {
        const row = Math.floor(ch / 2);
        const col = ch % 2;
        const boxX = rx + col * (subSz + gapX);
        const boxY = ry + row * (subSz + 18);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(channelNames[ch], boxX, boxY - 4);

        const chGrid = res.groupRotChannels[ch];
        const hsz = chGrid.length;
        const subCell = subSz / hsz;

        for (let r = 0; r < hsz; r++) {
          for (let c = 0; c < hsz; c++) {
            const v = chGrid[r][c];
            const intensity = Math.min(255, Math.max(0, Math.round(Math.abs(v) * 60)));
            ctx.fillStyle = v >= 0 ? `rgb(${255 - intensity}, ${255 - intensity}, 255)` : `rgb(255, ${255 - intensity}, ${255 - intensity})`;
            ctx.fillRect(boxX + c * subCell, boxY + r * subCell, subCell, subCell);
            ctx.strokeStyle = PALETTE.line;
            ctx.lineWidth = 0.3;
            ctx.strokeRect(boxX + c * subCell, boxY + r * subCell, subCell, subCell);
          }
        }
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Steerable Harmonic Grid (m=${sim.irrepM})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Irrep Matrix & Equivariance", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 15x15 steerableRotatedDirect heatmap
      const cx = left.x + left.w * 0.5;
      const gridSz = 15;
      const cellSz = Math.min((left.w - 32) / gridSz, (left.h - 50) / gridSz);
      const startX = cx - (gridSz * cellSz) * 0.5;
      const startY = left.y + 24;

      ctx.save();
      for (let r = 0; r < gridSz; r++) {
        for (let c = 0; c < gridSz; c++) {
          const val = res.steerableRotatedDirect[r][c];
          const normV = Math.min(1, Math.max(-1, val * 0.8));
          const colVal = Math.round(128 + normV * 127);
          ctx.fillStyle = `rgb(${255 - Math.abs(normV) * 80}, ${colVal}, 255)`;
          ctx.fillRect(startX + c * cellSz, startY + r * cellSz, cellSz, cellSz);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.3;
          ctx.strokeRect(startX + c * cellSz, startY + r * cellSz, cellSz, cellSz);
        }
      }

      // Right panel: Irrep Matrix readout & Steer Error
      const rx = right.x + 14;
      let ry = right.y + 22;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("2x2 Irrep Matrix rho_m(theta):", rx, ry);
      ry += 20;

      const mMat = res.irrepMatrix;
      ctx.font = "11px monospace";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`[ ${mMat[0][0].toFixed(3)},  ${mMat[0][1].toFixed(3)} ]`, rx, ry);
      ry += 18;
      ctx.fillText(`[ ${mMat[1][0].toFixed(3)},  ${mMat[1][1].toFixed(3)} ]`, rx, ry);
      ry += 28;

      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Steering Angle theta: ${sim.steerTheta.toFixed(2)} rad`, rx, ry);
      ry += 20;

      ctx.fillStyle = PALETTE.green;
      ctx.fillText(`Steer Error: ${res.steerError.toExponential(1)}`, rx, ry);
      ry += 24;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 12 < right.y + right.h) {
        ctx.fillText("Direct rotation matches irrep linear combo", rx, ry);
      }
      ry += 16;
      if (ry + 12 < right.y + right.h) {
        ctx.fillText("Guarantees continuous rotation equivariance", rx, ry);
      }
      ctx.restore();
    }

    const handles = labG1GroupSteerable.getHandles
      ? labG1GroupSteerable.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabG1Inspector
};
