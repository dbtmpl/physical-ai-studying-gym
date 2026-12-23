import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused,
  type PanelBox
} from "../../components/canvasPrimitives";
import { computeGroupSteerableConv } from "../../sim/geomDynamicalCore";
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

function buildParamsKey(sim: Omit<LabG1Sim, "lastParamsKey">): string {
  return `${sim.view}|${sim.rotIdx}|${sim.irrepM}|${sim.steerTheta.toFixed(2)}`;
}

function toSimParams(params: LabParams): LabG1Sim {
  const viewRaw = String(params.view ?? "c4");
  const view: "c4" | "steerable" = viewRaw === "steerable" ? "steerable" : "c4";
  const rotIdx = ((Math.round(Number(params.rotIdx ?? 1)) % 4) + 4) % 4;
  const irrepM = clamp(Math.round(Number(params.irrepM ?? 1)), 0, 2);
  const steerTheta = clamp(Number(params.steerTheta ?? 1.05), 0, 6.28);
  const lastParamsKey = buildParamsKey({ view, rotIdx, irrepM, steerTheta });
  return { view, rotIdx, irrepM, steerTheta, lastParamsKey };
}

function syncSimWithParams(sim: LabG1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function estimatePanelInnerRect(box: PanelBox): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? (box.h < 120 ? 6 : 8) : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? (box.h < 120 ? 19 : 22) : isNarrowW ? 30 : 34;
  const innerX = box.x + pad;
  const innerY = box.y + headerH;
  const innerW = Math.max(20, box.w - pad * 2);
  const innerH = Math.max(20, box.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: box.w,
    fullH: box.h
  };
}

interface LeftTrackLayout {
  sideBySide: boolean;
  threeColCompact: boolean;
  gridPx: number;
  gridX: number;
  gridY: number;
  rightColX: number;
  rightColW: number;
  trackX: number;
  trackW: number;
  trackY: number;
}

function computeLeftPanelLayout(left: SafeRect, isC4: boolean): LeftTrackLayout {
  const sideBySide = left.h < 195 && left.w >= 210;
  if (sideBySide) {
    const gridPx = Math.max(48, Math.min(left.h - 8, left.w * 0.42));
    const gridX = left.x + 6;
    const gridY = left.y + Math.max(4, (left.h - gridPx) * 0.5);
    const remX = gridX + gridPx + 10;
    const remW = Math.max(60, left.x + left.w - remX - 6);
    // When height is very tight (< 108px) and width allows, place error bars in middle col & track in right col
    const threeColCompact = isC4 && left.h < 108 && remW >= 180;
    if (threeColCompact) {
      const barColW = Math.floor(remW * 0.52);
      const trackColX = remX + barColW + 10;
      const trackColW = Math.max(56, remW - barColW - 10);
      return {
        sideBySide,
        threeColCompact,
        gridPx,
        gridX,
        gridY,
        rightColX: remX,
        rightColW: barColW,
        trackX: trackColX + 10,
        trackW: Math.max(36, trackColW - 20),
        trackY: left.y + left.h - 14
      };
    }
    const trackPad = 14;
    const trackX = remX + trackPad;
    const trackW = Math.max(40, remW - trackPad * 2);
    const trackY = left.y + left.h - 16;
    return {
      sideBySide,
      threeColCompact: false,
      gridPx,
      gridX,
      gridY,
      rightColX: remX,
      rightColW: remW,
      trackX,
      trackW,
      trackY
    };
  }

  const reserveBottom = isC4 ? 104 : 48;
  const gridPx = Math.max(54, Math.min(left.w - 24, left.h - reserveBottom));
  const gridX = left.cx - gridPx * 0.5;
  const gridY = left.y + 6;
  const trackPad = Math.min(36, left.w * 0.14);
  const trackX = left.x + trackPad;
  const trackW = Math.max(60, left.w - trackPad * 2);
  const trackY = left.y + left.h - 18;
  return {
    sideBySide,
    threeColCompact: false,
    gridPx,
    gridX,
    gridY,
    rightColX: left.x + 10,
    rightColW: left.w - 20,
    trackX,
    trackW,
    trackY
  };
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
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Rotation Angle: ${p.rotIdx * 90} deg`
      ),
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
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Harmonic Order m: ${p.irrepM}`
      ),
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
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Steering Angle: ${p.steerTheta.toFixed(2)} rad`
      ),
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
  controlsSummary: "Switch between discrete C4 group convolution and continuous steerable irrep views, rotate the input angle, and vary harmonic order m.",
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
      description: "Continuous circular harmonic basis rotating via a 2x2 irrep matrix with m=1.",
      params: { view: "steerable", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "steer-m2",
      label: "Steerable Harmonic m=2",
      description: "Double-frequency circular harmonic basis with m=2 demonstrating higher-order rotational steering.",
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
      label: "Rotation Angle",
      min: 0,
      max: 3,
      step: 1,
      format: (v: number) => `${Math.round(v) * 90}°`,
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
      label: "Steering Angle",
      min: 0,
      max: 6.28,
      step: 0.1,
      unit: "rad",
      visibleWhen: (p: LabParams) => String(p.view ?? "c4") === "steerable"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Symmetry Breaking",
      title: "Why Planar CNNs Fail Under Rotation",
      body: "Imagine a vision sensor inspecting a robotic L-bracket or wrench on an assembly belt: turning the part by 90 degrees should simply turn the detector's feature map by 90 degrees, not scramble it. Yet standard planar filters are locked to fixed pixel axes. On the canvas right now, the left panel shows the 9x9 L-bracket rotated by 90 degrees in blue, with a tall red bar exposing planar equivariance failure below it. On the right panel, the four orientation heatmaps rotate in lockstep, keeping the green group error bar at zero.",
      callout: "Planar convolutions break equivariance under rotations because pixel stencils stay fixed.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-2",
      kicker: "Lifting Convolutions",
      title: "Lifting Planar Signals to the C4 Group",
      body: "Cohen and Welling (2016) introduced group convolutions by lifting planar filters across discrete rotations in the cyclic group $C_4$. Instead of producing a single flat response map, lifting convolutions evaluate four rotated copies of each filter so the feature stack transforms coherently with the part.",
      callout: "Lifting maps 2D planar images onto four discrete orientation channels.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-3",
      kicker: "Equivariant Mapping",
      title: "Cyclic Channel Permutation",
      body: "When an L-bracket rotates by $90^\\circ$ or $180^\\circ$, the four $C_4$ lifting channels undergo an exact cyclic shift alongside their spatial rotation. That guarantees downstream layers see the same relative pattern regardless of pose, linking discrete symmetry here to continuous conservation in [Lab 0.5](#lab=lagrangian-symplectic-equivariance).",
      callout: "Group convolution channels permute cyclically while keeping equivariance error at zero.",
      presetPatch: { view: "c4", rotIdx: 2, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Steerability",
      title: "Continuous Circular Harmonics & Irreps",
      body: "Generalizing discrete $90^\\circ$ turns to any continuous angle $\\theta \\in SO(2)$ leads to steerable CNNs (Weiler and Cesa 2019). Filters are built from radial envelopes multiplied by circular harmonics $\\exp(i m \\phi)$, whose cosine and sine components rotate linearly via $2 \\times 2$ irreducible representation matrices $\\rho_m(\\theta)$.",
      callout: "Irreducible representations decompose steerable features into independent rotational subspaces.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-5",
      kicker: "Higher Dimensions",
      title: "Scaling to 3D Rotations and Lie Groups",
      body: "The same irreducible representation principle extends directly from 2D planar rotations to full 3D rotations in $SO(3)$, spherical harmonics, and Lie group symmetries studied in [Lab 4.4](#lab=so3-quaternions-lie-algebra) for robotic perception and molecular force fields.",
      callout: "Steerable CNN architectures unify group theory and deep learning across dimensions.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.78 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Exposing Planar Equivariance Failure",
      body: "In the left panel, an asymmetric L-bracket silhouette starts unrotated at $0^\\circ$. Slide the Rotation Angle control (or drag the bottom handle) from $0^\\circ$ to $90^\\circ$ or higher. Watch the red Planar Equivariance Error bar surge while the green Group Equivariance Error stays below $10^{-10}$.",
      tryPrompt: "Set Rotation Angle to 90 deg or higher to expose nonzero planar equivariance error.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 },
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Standard spatial filters are tied to fixed Cartesian pixel axes, so rotating an asymmetric L-bracket causes horizontal and vertical edge detectors to mismatch rather than rotating the output feature map.",
      takeaway: "Planar CNNs lose rotation equivariance, whereas group convolutions preserve it to machine precision.",
      goal: {
        prompt: "Rotate the L-bracket to 90 deg or higher in C4 Lifting view to see planar error rise while group error stays near zero.",
        check: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return sim.view === "c4" && sim.rotIdx >= 1 && r.planarEquivError > 0.01 && r.groupEquivError < 1e-10;
        },
        progressText: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return `Angle = ${sim.rotIdx * 90} deg, Planar Err = ${r.planarEquivError.toFixed(3)}, Group Err = ${r.groupEquivError.toExponential(1)}`;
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
        explanation: "Planar filters are anchored to rigid pixel axes, so rotating the input breaks alignment between the L-bracket edges and the fixed stencil."
      }
    },
    {
      id: "step-2",
      title: "Cyclic C4 Channel Permutation",
      body: "Still in C4 Lifting view, raise the Rotation Angle from $90^\\circ$ to $180^\\circ$ (two quarter-turns). Inspect the four orientation heatmaps on the right panel. Notice how rotating the input by $180^\\circ$ cyclically shifts the four orientation channels by exactly two steps.",
      tryPrompt: "Set Rotation Angle to 180 deg to observe exact cyclic channel permutation.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Group Lift",
          title: "Cyclic Channel Shifts Across Orientations",
          body: "Instead of discarding orientation information, group convolutions lift a 2D signal onto four separate orientation sheets indexed by $0^\\circ$, $90^\\circ$, $180^\\circ$, and $270^\\circ$. Rotating the input physically rotates each sheet and cyclically shifts which channel sits at each index.",
          callout: "Watch the four orientation heatmaps shift by two slots as you turn to 180 degrees."
        }
      ],
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4-channels"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Lifting convolutions evaluate filters at every discrete group orientation, so a spatial turn by $90^\\circ$ becomes a clean spatial rotation paired with a cyclic shift along the channel axis.",
      takeaway: "C4 group convolutions convert spatial rotations into exact cyclic permutations of orientation channels.",
      goal: {
        prompt: "Set Rotation Angle to 180 deg in C4 Lifting view.",
        check: (sim: LabG1Sim) => sim.view === "c4" && sim.rotIdx === 2,
        progressText: (sim: LabG1Sim) => `Angle = ${sim.rotIdx * 90} deg (target: 180 deg)`
      },
      formalization: {
        label: "C4 Group Action",
        formula: "[g \\cdot f](x, h) = f(g^{-1} x, g^{-1} h)",
        citations: ["cohen2016group", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens to the four C4 orientation channels when the input image is rotated by 90 degrees?",
        options: [
          "All channels become zero",
          "Channels undergo a cyclic shift of 1 step",
          "Channels are inverted in sign",
          "Channels remain completely unchanged"
        ],
        correctIndex: 1,
        explanation: "A 90-degree spatial rotation corresponds to one step in the cyclic group $C_4$, shifting the four orientation channels cyclically by 1 slot."
      }
    },
    {
      id: "step-3",
      title: "Continuous Steerable Harmonics (m=1)",
      body: "Switch View Mode to Steerable Irreps. The left panel renders the continuous circular harmonic basis $\\psi_m$ for harmonic order $m$. Raise Harmonic Order $m$ from $0$ to $1$ and sweep the Steering Angle $\\theta$ to watch the dipole lobes rotate smoothly under the $2 \\times 2$ irreducible representation matrix $\\rho_m(\\theta)$.",
      tryPrompt: "Set Harmonic Order m to 1 or higher in Steerable Irreps view.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 0, steerTheta: 0.6 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Harmonic Basis",
          title: "From Discrete Angles to Circular Harmonics",
          body: "Discrete $90^\\circ$ copies cannot cover arbitrary in-plane angles like $37^\\circ$ without interpolation blur. Steerable CNNs solve this by expanding filters in radial envelopes times circular harmonics $\\psi_m$, which transform exactly at every continuous angle $\\theta$ through $2 \\times 2$ rotation matrices.",
          callout: "Watch the 2x2 irrep matrix update smoothly as you steer the harmonic angle."
        }
      ],
      visibleControls: ["view", "irrepM", "steerTheta"],
      visibleLayers: ["steerable"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Circular harmonics of angular frequency $m$ acquire an exact phase shift of $m\\theta$ under a spatial rotation by $\\theta$, which is represented linearly by an orthogonal $2 \\times 2$ rotation matrix $\\rho_m(\\theta)$.",
      takeaway: "Steerable CNNs achieve exact continuous rotation equivariance using circular harmonic irreps.",
      goal: {
        prompt: "In Steerable Irreps view, set Harmonic Order m to 1 or higher.",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM >= 1,
        progressText: (sim: LabG1Sim) => `View: ${sim.view}, Harmonic m = ${sim.irrepM} (target >= 1)`
      },
      formalization: {
        label: "SO(2) Irreducible Representation",
        formula: "\\rho_m(\\theta) = \\begin{pmatrix} \\cos(m\\theta) & -\\sin(m\\theta) \\\\ \\sin(m\\theta) & \\cos(m\\theta) \\end{pmatrix}",
        citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "How does a circular harmonic feature of order m transform under an in-plane rotation by angle theta?",
        options: [
          "It scales uniformly by the angle",
          "It rotates by m times the angle via the 2x2 irrep matrix",
          "It vanishes completely",
          "It converts into a scalar invariant"
        ],
        correctIndex: 1,
        explanation: "Harmonic order $m$ couples spatial rotation $\\theta$ into an $m\\theta$ phase rotation via the $2 \\times 2$ orthogonal matrix $\\rho_m(\\theta)$."
      }
    },
    {
      id: "step-4",
      title: "Higher-Order Steering and Zero Error",
      body: "In Steerable Irreps view with Harmonic Order $m = 2$, drag the Steering Angle $\\theta$ (or its canvas handle) to $1.5$ rad or higher. Observe the four-lobe quadrupole pattern rotate while the right panel confirms that direct coordinate rotation matches the linear irrep combination with steering error below $10^{-10}$.",
      tryPrompt: "Set Harmonic Order m to 2 and Steering Angle to 1.5 rad or higher.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Equivariance",
          title: "Verifying Continuous Steerable Equivariance",
          body: "Instead of re-sampling a pixel grid for every new orientation, steerable CNNs combine just two basis responses (cosine and sine) with the matrix $\\rho_m(\\theta)$. Comparing that algebraic combination against direct spatial rotation verifies equivariance down to floating-point precision.",
          callout: "Confirm the steering error readout stays below 1e-10."
        }
      ],
      visibleControls: ["irrepM", "steerTheta"],
      visibleLayers: ["steerable-error"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Linearly combining fixed cosine and sine harmonic filter responses through $\\rho_m(\\theta)$ reproduces the rotated filter field analytically, avoiding grid interpolation error at every angle.",
      takeaway: "Steerable filter banks guarantee continuous rotation equivariance with zero approximation error.",
      goal: {
        prompt: "Set Harmonic Order m to 2 and Steering Angle to 1.5 rad or higher in Steerable Irreps view.",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM === 2 && sim.steerTheta >= 1.5,
        progressText: (sim: LabG1Sim) => `m = ${sim.irrepM}, angle = ${sim.steerTheta.toFixed(2)} rad (target >= 1.50)`
      },
      formalization: {
        label: "Equivariant Feature Transformation",
        formula: "f(R_{-\\theta} x) = \\rho_m(\\theta) f(x)",
        citations: ["weiler2019e2cnn", "cohen2016group"]
      },
      microCheck: {
        question: "What does a near-zero steering error (< 1e-10) confirm in steerable feature spaces?",
        options: [
          "The neural network has converged to zero loss",
          "Direct spatial coordinate rotation matches the linear irrep matrix transformation exactly",
          "The input image contains no noise",
          "The group order is infinite"
        ],
        correctIndex: 1,
        explanation: "Steerable equivariance means rotating the input coordinates gives the exact same result as multiplying the feature vector by the irrep matrix $\\rho_m(\\theta)$."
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
      hint: "Consider how a 3x3 pixel stencil aligns with rotated edges of a mechanical bracket.",
      explanation: "Standard convolutions use rigid Cartesian grid stencils that mismatch rotated spatial features instead of rotating with the object."
    },
    {
      id: "quiz-2",
      title: "C4 Lifting Convolutions",
      kicker: "Group Convolutions",
      question: "What is the primary role of lifting convolutions in C4 group CNNs?",
      options: [
        "To reduce the number of feature channels",
        "To convert color images into grayscale",
        "To map planar signals onto the symmetry group by generating orientation channels",
        "To compute fully connected classification logits"
      ],
      correctIndex: 2,
      hint: "Think about lifting functions from the 2D plane into a 4-orientation group space.",
      explanation: "Lifting convolutions apply rotated copies of filters to lift planar features into distinct orientation channels."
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
      hint: "Rotation in spatial base coordinates corresponds to a cyclic shift along the orientation axis.",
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
        "Using radial profiles multiplied by circular harmonics exp(i·m·φ)"
      ],
      correctIndex: 3,
      hint: "Think of Fourier angular decomposition in polar coordinates.",
      explanation: "Steerable filters decompose into radial envelope functions and angular circular harmonic basis functions $\\exp(i m \\phi)$."
    },
    {
      id: "quiz-5",
      title: "Irreducible Representations",
      kicker: "Irreps",
      question: "What does the $2 \\times 2$ matrix $\\rho_m(\\theta)$ represent in steerable CNN feature spaces?",
      options: [
        "A spatial translation matrix",
        "An irreducible representation governing how order-m harmonic features transform under rotation by theta",
        "A loss function scaling factor",
        "A covariance matrix of pixel intensities"
      ],
      correctIndex: 1,
      hint: "Irreps describe linear transformations of feature subspaces under symmetry group actions.",
      explanation: "$\\rho_m(\\theta)$ is the $2 \\times 2$ orthogonal irrep matrix that rotates harmonic order-$m$ features by angle $m\\theta$ under in-plane rotation $\\theta$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Group Equivariant Convolutional Networks",
      category: "theory",
      markdown: "Cohen and Welling (2016) introduced Group Equivariant CNNs (G-CNNs), proving that equivariance under symmetry groups such as $C_4$ or $p4m$ can be built directly into convolutional layers by sharing weights across group elements.",
      formula: "[f \\star \\psi](g) = \\sum_{x} f(x) \\psi(g^{-1} x)",
      citations: ["cohen2016group"]
    },
    {
      id: "dd-2",
      title: "General E(2)-Equivariant Steerable CNNs",
      category: "architecture",
      markdown: "Weiler and Cesa (2019) generalized steerable CNNs to arbitrary compact groups and Euclidean spaces $E(2)$, constructing complete steerable filter bases using spherical and circular harmonics coupled with irrep matrix actions.",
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
    const left = estimatePanelInnerRect(panels.left);
    const isC4 = state.sim.view === "c4";
    const layout = computeLeftPanelLayout(left, isC4);

    if (isC4) {
      const frac = state.sim.rotIdx / 3;
      return [
        {
          id: "sim-handle",
          x: layout.trackX + frac * layout.trackW,
          y: layout.trackY,
          radius: 9,
          label: `Rot: ${state.sim.rotIdx * 90}°`
        }
      ];
    }

    const frac = clamp(state.sim.steerTheta / 6.28, 0, 1);
    return [
      {
        id: "sim-handle",
        x: layout.trackX + frac * layout.trackW,
        y: layout.trackY,
        radius: 9,
        label: `θ: ${state.sim.steerTheta.toFixed(2)} rad`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG1Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const left = estimatePanelInnerRect(panels.left);
    const isC4 = sim.view === "c4";
    const layout = computeLeftPanelLayout(left, isC4);
    const frac = clamp((pointer.x - layout.trackX) / Math.max(1, layout.trackW), 0, 1);

    if (isC4) {
      const nextRotIdx = clamp(Math.round(frac * 3), 0, 3);
      sim.rotIdx = nextRotIdx;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("rotIdx", nextRotIdx);
    } else {
      const nextTheta = Number((frac * 6.28).toFixed(2));
      sim.steerTheta = clamp(nextTheta, 0, 6.28);
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("steerTheta", sim.steerTheta);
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
      { label: "View Mode", value: sim.view === "c4" ? "C4 Lift" : "Steerable", tone: "blue" },
      { label: "Rotation", value: `${sim.rotIdx * 90}°`, tone: "ink" },
      { label: "Harmonic m", value: String(sim.irrepM), tone: "purple" },
      {
        label: sim.view === "c4" ? "Group Err" : "Steer Err",
        value: (sim.view === "c4" ? res.groupEquivError : res.steerError).toExponential(1),
        tone: "green"
      }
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

    let leftInner: SafeRect;

    if (sim.view === "c4") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `9x9 Input (${sim.rotIdx * 90}°)`,
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "C4 Lifting Channels",
        undefined,
        PALETTE.purple
      );
      leftInner = left;
      const isCompact = left.w < 260 || left.h < 195;
      const layout = computeLeftPanelLayout(left, true);

      // Left panel (clipped strictly inside left inner rect)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const gridSz = 9;
      const cellSz = layout.gridPx / gridSz;
      for (let r = 0; r < gridSz; r++) {
        for (let c = 0; c < gridSz; c++) {
          const val = res.inputGrid[r][c];
          ctx.fillStyle = val > 0.5 ? PALETTE.blue : "#f1f5f9";
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.5;
          ctx.fillRect(layout.gridX + c * cellSz, layout.gridY + r * cellSz, cellSz, cellSz);
          ctx.strokeRect(layout.gridX + c * cellSz, layout.gridY + r * cellSz, cellSz, cellSz);
        }
      }

      // Error bars positioned with safe clearance above the bottom track
      const maxErr = Math.max(0.1, res.planarEquivError, res.groupEquivError);
      const barAreaX = layout.sideBySide ? layout.rightColX : left.x + 12;
      const barAreaW = layout.sideBySide ? layout.rightColW - 4 : left.w - 24;
      const barStartY = layout.sideBySide
        ? left.y + 12
        : layout.gridY + layout.gridPx + 14;
      const barStep = layout.sideBySide ? 24 : 26;
      const pW = Math.max(4, Math.min(barAreaW, (res.planarEquivError / maxErr) * barAreaW));
      const gW = Math.max(4, Math.min(barAreaW, (res.groupEquivError / maxErr) * barAreaW));

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(`Planar Err: ${res.planarEquivError.toFixed(3)}`, barAreaX, barStartY);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(barAreaX, barStartY + 3, pW, 8);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(`Group Err: ${res.groupEquivError.toExponential(1)}`, barAreaX, barStartY + barStep);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(barAreaX, barStartY + barStep + 3, gW, 8);

      // 4-stop rotation track below error bars
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(layout.trackX, layout.trackY);
      ctx.lineTo(layout.trackX + layout.trackW, layout.trackY);
      ctx.stroke();

      for (let k = 0; k < 4; k++) {
        const tx = layout.trackX + (k / 3) * layout.trackW;
        ctx.fillStyle = k === sim.rotIdx ? PALETTE.blue : PALETTE.mute;
        ctx.beginPath();
        ctx.arc(tx, layout.trackY, k === sim.rotIdx ? 3.5 : 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // Right panel: 1x4 row on short panels, 2x2 grid on tall panels (clipped inside right)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const channelNames = isCompact
        ? ["0°", "90°", "180°", "270°"]
        : ["Ch 0 (0°)", "Ch 1 (90°)", "Ch 2 (180°)", "Ch 3 (270°)"];
      const useSingleRow = right.h < 185 && right.w >= 240;

      if (useSingleRow) {
        const gapX = 8;
        const subSz = Math.max(24, Math.min((right.w - 16 - gapX * 3) / 4, right.h - 24));
        const totalW = subSz * 4 + gapX * 3;
        const rx = right.cx - totalW * 0.5;
        const ry = right.y + 18 + Math.max(0, (right.h - 22 - subSz) * 0.5);

        for (let ch = 0; ch < 4; ch++) {
          const boxX = rx + ch * (subSz + gapX);
          ctx.fillStyle = ch === sim.rotIdx ? PALETTE.blue : PALETTE.ink;
          ctx.font = ch === sim.rotIdx ? "bold 9px sans-serif" : "9px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "alphabetic";
          ctx.fillText(channelNames[ch], boxX + subSz * 0.5, ry - 4);

          const chGrid = res.groupRotChannels[ch];
          const hsz = chGrid.length;
          const subCell = subSz / hsz;
          for (let r = 0; r < hsz; r++) {
            for (let c = 0; c < hsz; c++) {
              const v = chGrid[r][c];
              const intensity = Math.min(255, Math.max(0, Math.round(Math.abs(v) * 60)));
              ctx.fillStyle =
                v >= 0
                  ? `rgb(${255 - intensity}, ${255 - intensity}, 255)`
                  : `rgb(255, ${255 - intensity}, ${255 - intensity})`;
              ctx.fillRect(boxX + c * subCell, ry + r * subCell, subCell, subCell);
            }
          }
          ctx.strokeStyle = ch === sim.rotIdx ? PALETTE.blue : PALETTE.line;
          ctx.lineWidth = ch === sim.rotIdx ? 1.5 : 0.8;
          ctx.strokeRect(boxX, ry, subSz, subSz);
        }
      } else {
        const gapX = 12;
        const gapY = 20;
        const subSz = Math.max(24, Math.min((right.w - 28 - gapX) * 0.5, (right.h - 46 - gapY) * 0.5));
        const totalW = subSz * 2 + gapX;
        const rx = right.cx - totalW * 0.5;
        const ry = right.y + 18;

        for (let ch = 0; ch < 4; ch++) {
          const row = Math.floor(ch / 2);
          const col = ch % 2;
          const boxX = rx + col * (subSz + gapX);
          const boxY = ry + row * (subSz + gapY);

          ctx.fillStyle = ch === sim.rotIdx ? PALETTE.blue : PALETTE.ink;
          ctx.font = ch === sim.rotIdx ? "bold 10px sans-serif" : "9.5px sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "alphabetic";
          ctx.fillText(channelNames[ch], boxX, boxY - 4);

          const chGrid = res.groupRotChannels[ch];
          const hsz = chGrid.length;
          const subCell = subSz / hsz;
          for (let r = 0; r < hsz; r++) {
            for (let c = 0; c < hsz; c++) {
              const v = chGrid[r][c];
              const intensity = Math.min(255, Math.max(0, Math.round(Math.abs(v) * 60)));
              ctx.fillStyle =
                v >= 0
                  ? `rgb(${255 - intensity}, ${255 - intensity}, 255)`
                  : `rgb(255, ${255 - intensity}, ${255 - intensity})`;
              ctx.fillRect(boxX + c * subCell, boxY + r * subCell, subCell, subCell);
              ctx.strokeStyle = PALETTE.line;
              ctx.lineWidth = 0.3;
              ctx.strokeRect(boxX + c * subCell, boxY + r * subCell, subCell, subCell);
            }
          }
          if (ch === sim.rotIdx) {
            ctx.strokeStyle = PALETTE.blue;
            ctx.lineWidth = 1.6;
            ctx.strokeRect(boxX, boxY, subSz, subSz);
          }
        }
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `Steerable Harmonic (m=${sim.irrepM})`,
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Irrep Matrix & Equivariance",
        undefined,
        PALETTE.purple
      );
      leftInner = left;
      const isCompact = left.w < 260 || left.h < 195;
      const layout = computeLeftPanelLayout(left, false);

      // Left panel (clipped inside left inner rect)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const gridSz = 15;
      const cellSz = layout.gridPx / gridSz;
      for (let r = 0; r < gridSz; r++) {
        for (let c = 0; c < gridSz; c++) {
          const val = res.steerableRotatedDirect[r][c];
          const normV = Math.min(1, Math.max(-1, val * 0.8));
          const colVal = Math.round(128 + normV * 127);
          ctx.fillStyle = `rgb(${255 - Math.abs(normV) * 80}, ${colVal}, 255)`;
          ctx.fillRect(layout.gridX + c * cellSz, layout.gridY + r * cellSz, cellSz, cellSz);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.25;
          ctx.strokeRect(layout.gridX + c * cellSz, layout.gridY + r * cellSz, cellSz, cellSz);
        }
      }

      if (layout.sideBySide && layout.trackY - 30 >= left.y + 22) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`Harmonic m = ${sim.irrepM}`, layout.rightColX, left.y + 14);
        if (layout.trackY - 30 >= left.y + 38) {
          ctx.fillText(`Angle = ${sim.steerTheta.toFixed(2)} rad`, layout.rightColX, left.y + 30);
        }
      }

      // Steering track
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(layout.trackX, layout.trackY);
      ctx.lineTo(layout.trackX + layout.trackW, layout.trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel (clipped inside right inner rect)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const mMat = res.irrepMatrix;
      const rx = right.x + 12;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      if (right.h < 155 && right.w >= 240) {
        // Two-column compact readout so everything stays readable without clipping
        const midX = right.x + right.w * 0.52;
        ctx.fillStyle = PALETTE.ink;
        ctx.font = "bold 10px sans-serif";
        ctx.fillText(`2x2 Irrep ρ_${sim.irrepM}(θ):`, rx, right.y + 18);
        ctx.font = "10px monospace";
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText(`[ ${mMat[0][0].toFixed(3)}, ${mMat[0][1].toFixed(3)} ]`, rx, right.y + 36);
        ctx.fillText(`[ ${mMat[1][0].toFixed(3)}, ${mMat[1][1].toFixed(3)} ]`, rx, right.y + 52);

        ctx.font = "bold 10px sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`θ = ${sim.steerTheta.toFixed(2)} rad`, midX, right.y + 20);
        ctx.fillStyle = PALETTE.green;
        ctx.fillText(`Steer Err: ${res.steerError.toExponential(1)}`, midX, right.y + 38);
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText("Exact continuous rotation", midX, right.y + 56);
      } else {
        let ry = right.y + 20;
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
        ctx.fillText(`2x2 Irrep Matrix ρ_${sim.irrepM}(θ):`, rx, ry);
        ry += 20;

        ctx.font = "11px monospace";
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText(`[ ${mMat[0][0].toFixed(3)},  ${mMat[0][1].toFixed(3)} ]`, rx, ry);
        ry += 18;
        ctx.fillText(`[ ${mMat[1][0].toFixed(3)},  ${mMat[1][1].toFixed(3)} ]`, rx, ry);
        ry += 26;

        ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`Steering Angle θ: ${sim.steerTheta.toFixed(2)} rad`, rx, ry);
        ry += 20;

        ctx.fillStyle = PALETTE.green;
        ctx.fillText(`Steer Error: ${res.steerError.toExponential(1)}`, rx, ry);
        ry += 22;

        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        if (ry + 10 < right.y + right.h) {
          ctx.fillText("Direct rotation matches irrep linear combo", rx, ry);
        }
        ry += 16;
        if (ry + 10 < right.y + right.h) {
          ctx.fillText("Guarantees continuous rotation equivariance", rx, ry);
        }
      }
      ctx.restore();
    }

    const handles = labG1GroupSteerable.getHandles
      ? labG1GroupSteerable.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: leftInner
      });
    }
  },

  Inspector: LabG1Inspector
};
