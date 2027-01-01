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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Group & Steerable CNNs",
      body: "Cameras on robots, satellites, and microscopes see objects spun to arbitrary angles, yet standard neural networks break down the moment a part turns. In this lab, you will see how discrete group convolutions and continuous steerable harmonics bake exact rotation symmetry right into a network's weights, exploring $90^\\circ$ channel permutations and continuous circular harmonics. We care because built-in equivariance slashes data needs and keeps pose predictions exact for robotic grasping and 3D perception.",
      callout: "C4 lifting equivariance versus planar CNNs, cyclic channel permutation, and continuous circular-harmonic irreps.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Symmetry Breaking",
      title: "Why Planar CNNs Fail Under Rotation",
      body: "Picture a factory camera inspecting metal L-brackets tumbling down a conveyor belt. When rotating an input image $I$ by $T_g$ transforms the output feature map $\\Phi(I)$ by a matching action $T'_g$, we have **rotation equivariance**: $\\Phi(T_g I) = T'_g \\Phi(I)$. By contrast, **rotation invariance** ($\\Phi(T_g I) = \\Phi(I)$) throws away orientation completely, which hurts grasping because the gripper still needs to know which way the bracket points.\n\nStandard planar Convolutional Neural Networks (CNNs) break equivariance because each filter stays locked to fixed pixel axes, scrambling turned edges (an architectural artifact, not sensor noise). On the left right now, the blue `9x9` L-bracket is turned $90^\\circ$ above two normalized $L_2$ mismatch bars: red **Planar Err** spikes to `1.280`, while green **Group Err** stays at `0.0e+0`. On the right, four lifted orientation maps turn cleanly together. Next, we build those four sheets.",
      callout: "Equivariance requires $\\Phi(T_g I) = T'_g \\Phi(I)$; axis-locked planar filters break that contract whenever the input rotates.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-2",
      kicker: "Lifting Convolutions",
      title: "Lifting Planar Signals to the C4 Group",
      body: "Slide 1 showed that an axis-locked planar filter breaks $\\Phi(T_g I) = T'_g \\Phi(I)$ as soon as a bracket turns. To fix this cleanly, we borrow a simple idea from algebra: a closed set of reversible moves whose combinations stay inside the set is called a **group**. Here our discrete symmetry is the **cyclic group** $C_4 = \\{0^\\circ, 90^\\circ, 180^\\circ, 270^\\circ\\}$ of quarter-turn grid rotations.\n\nHow do we make a convolution respect all four turns without learning four separate filters? Share one base `3x3` stencil $\\psi$ across all four rotations $r \\in C_4$: $[I \\star \\psi](t, r) = \\sum_x I(x)\\,\\psi(r^{-1}(x - t))$, where $t$ is spatial position and $r^{-1}$ turns the stencil by $r$. This shared-weight layer is a **lifting convolution**.\n\nLook at the right panel right now. Those four shared correlations fill four `7x7` sheets labeled `Ch 0 (0°)` through `Ch 3 (270°)` (blue positive, red negative). Lifting embeds a flat `2D` image onto four linked orientation sheets ($\\mathbb{Z}^2 \\times C_4$), setting up the exact channel shift we track next.",
      callout: "Lifting correlates one shared base kernel at every $r \\in C_4$, lifting a flat 2D image onto four linked orientation sheets.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-3",
      kicker: "Equivariant Mapping",
      title: "Cyclic Channel Permutation",
      body: "Slide 2 lifted the upright L-bracket into four orientation sheets using four rotated copies of one shared filter. Now watch what happens when the bracket turns by $180^\\circ$ on the left panel.\n\nTwo synchronized motions happen at once: every `7x7` sheet rotates spatially in place, AND the four sheets shift cyclically around the ring of channels. Written compactly, $[L_r F](x, c) = F(R_r^{-1} x,\\, (c - r) \\bmod 4)$, where $R_r$ rotates pixel coordinates and $c \\in \\{0, 1, 2, 3\\}$ indexes the sheets. Mathematicians call this joint shift the **regular representation**. Quick gut check: a $90^\\circ$ turn ($r = 1$) shifts channels by `1` slot, and this $180^\\circ$ half-turn ($r = 2$) swaps channels by `2` slots.\n\nBecause deeper group-convolution layers see the exact same relative edge patterns merely rotated and cyclically shifted, the network gets `4x` weight sharing without wasting data augmentation re-learning four angles. Check the left bars: green **Group Err** stays at `0.0e+0`, while red **Planar Err** hits `2.000`. This discrete symmetry mirrors continuous physics symmetries in [Lab 0.5](#lab=lagrangian-symplectic-equivariance). Next, we move beyond $90^\\circ$ grid turns.",
      callout: "A $C_4$ rotation acts via $[L_r F](x,c) = F(R_r^{-1}x, (c-r)\\bmod 4)$, pairing spatial rotation with cyclic channel wrap-around.",
      presetPatch: { view: "c4", rotIdx: 2, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Steerability",
      title: "Continuous Circular Harmonics and Irreps",
      body: "Slides 1 through 3 solved $90^\\circ$ grid turns with four filter copies, yet real objects on a table stop at any angle, like $37^\\circ$ or $60^\\circ$. All continuous `2D` rotations form the group $SO(2)$, parameterized by angle $\\theta \\in [0, 2\\pi)$ in **radians** ($2\\pi \\approx 6.28\\text{ rad}$ per full turn). Storing infinitely many filter copies is impossible, and rotating a small pixel stencil onto a square grid creates resampling blur (a numerical grid artifact, not physics).\n\nHow do we steer filters continuously with zero blur? Write each filter in polar coordinates $(r, \\phi)$ as a radial bell $R(r)$ times a cosine-sine pair of frequency $m$: $\\psi_m(r, \\phi) = R(r)[\\cos(m\\phi), \\sin(m\\phi)]^\\top$. These angular waves are **circular harmonics** of **harmonic order** $m$, and networks built from them are **Steerable CNNs**.\n\nWatch why this works so cleanly. Rotating $\\phi \\mapsto \\phi - \\theta$ mixes only that cosine-sine pair using a `2x2` rotation matrix $\\rho_m(\\theta)$ with entries $\\cos(m\\theta)$ and $\\pm\\sin(m\\theta)$, called an **irreducible representation (irrep)**. Look at the blue matrix on the right and the $m = 1$ two-lobe dipole on the left `15x15` grid: filters now steer algebraically across any angle with zero resampling blur.",
      callout: "Circular harmonics $\\psi_m(r,\\phi)$ steer algebraically via `2x2` irrep matrices $\\rho_m(\\theta)$ across any continuous angle.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-5",
      kicker: "Higher Dimensions",
      title: "Scaling to 3D Rotations and Lie Groups",
      body: "Slide 4 turned continuous `2D` rotations into exact `2x2` matrix multiplications on circular harmonics. Look at the left `15x15` grid right now: raising harmonic order to $m = 2$ creates a four-lobe cloverleaf (quadrupole) that repeats every $180^\\circ$. Gut-check its irrep $\\rho_2(\\theta)$: because it repeats twice per full turn, it spins at double frequency $2\\theta$. Stacking orders $m = 0, 1, 2, \\dots$ builds a compact filter bank capturing edges, corners, and textures with exact equivariance.\n\nBetter yet, this same harmonic idea scales straight to `3D` robotics, point clouds, and molecular force fields under the continuous `3D` **Lie group** $SO(3)$. Copying `3D` filters onto dense angle grids explodes memory.\n\nInstead, replacing `2D` circular harmonics with `3D` **spherical harmonics** $Y_\\ell(\\hat{r})$ of degree $\\ell$ guarantees exact equivariance $Y_\\ell(R^{-1}\\hat{r}) = D^{(\\ell)}(R)\\, Y_\\ell(\\hat{r})$ via $(2\\ell + 1) \\times (2\\ell + 1)$ Wigner D-matrices. That machinery connects directly to [Lab 4.4](#lab=so3-quaternions-lie-algebra). Next, you put both discrete lifting and continuous steering to the test.",
      callout: "Harmonic irreps generalize cleanly from `2D` $SO(2)$ circular harmonics to `3D` $SO(3)$ spherical harmonics without angle grids.",
      manimVideo: {
        src: "manim/labG1_so3_spherical_harmonics_3d.mp4",
        caption: "Three-dimensional spherical harmonics steer continuously across any SO(3) rotation via Wigner D-matrices, avoiding cubic angle-grid memory and voxel resampling blur."
      },
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.78 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Exposing Planar Equivariance Failure",
      body: "Slide 1 defined rotation equivariance $\\Phi(T_g I) = T'_g \\Phi(I)$ and contrasted planar convolution with $C_4$ lifting. On the left panel right now, the `9x9` L-bracket sits upright at $0^\\circ$. Both the red **Planar Err** bar (normalized $L_2$ mismatch between filtering the turned input and turning the upright output) and the green **Group Err** bar read `0.000`.\n\nA junior engineer inspects this upright `0°` test, sees `Planar Err = 0.000`, and argues that a standard `3x3` planar edge filter is already rotation-equivariant on discrete $90^\\circ$ turns without needing a group-lifted architecture.\n\nFalsify their claim by testing the L-bracket outside its upright pose and comparing how planar versus group equivariance error behave.",
      tryPrompt: "Falsify the engineer's claim that planar convolution is $C_4$-equivariant by testing a non-upright pose where planar and group errors diverge.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 },
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the upright-only claim. At $0^\\circ$, $T_g = I$ hides every symmetry violation identically.\n\nOnce the L-bracket turns by $90^\\circ$, $180^\\circ$, or $270^\\circ$, a rigid planar `3x3` Sobel-x stencil stays locked to pixel axes: turning vertical edges into horizontal ones (or flipping sign at $180^\\circ$) pushes normalized planar error to `1.280`, `2.000`, or `1.098`. By contrast, $C_4$ lifting shares rotated filter copies across all four angles, holding group error at `0.0e+0` at the honest cost of `4x` channel activations.",
      takeaway: "Testing only at 0 degrees masks planar symmetry breaking; C4 lifting keeps equivariance exact across quarter-turns at 4x activation width.",
      goal: {
        prompt: "Falsify planar $C_4$ equivariance by reaching a pose where planar error is nonzero while group error remains near zero.",
        hint: "If the `3x3` planar stencil stays fixed on Cartesian pixel axes while the asymmetric L-bracket leaves $0^\\circ$, can filtering the turned image still equal turning the upright output?",
        check: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return sim.view === "c4" && sim.rotIdx >= 1 && r.planarEquivError > 0.01 && r.groupEquivError < 1e-10;
        },
        progressText: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return `Pose = ${sim.rotIdx * 90}°, Planar Err = ${r.planarEquivError.toFixed(3)}, Group Err = ${r.groupEquivError.toExponential(1)}`;
        }
      },
      formalization: {
        label: "Planar vs Group Equivariance",
        formula: "L_{g} \\circ f \\neq f \\circ L_{g} \\quad \\text{vs} \\quad [L_{g} \\star \\psi](g) = [\\star \\psi](g^{-1} g)",
        citations: ["cohen2016group", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "On an antisymmetric horizontal-gradient stencil $K_0$ (which satisfies $R_{180} K_0 = -K_0$), you rotate an asymmetric image $I$ by $180^\\circ$. Why does the normalized planar equivariance error $\\|K_0 * (R_{180} I) - R_{180}(K_0 * I)\\|_2 / \\|R_{180}(K_0 * I)\\|_2$ equal exactly `2.000`?",
        options: [
          "Because rotating a `9x9` grid by $180^\\circ$ introduces bilinear resampling noise of norm `2.0`.",
          "Because filtering the inverted image negates the rotated upright output ($K_0 * R_{180} I = -R_{180}(K_0 * I)$), so subtracting the two gives $\\|-2v\\|_2 / \\|v\\|_2 = 2.000$.",
          "Because a $180^\\circ$ turn doubles the number of nonzero pixels in the L-bracket.",
          "Because $C_4$ lifting averages positive and negative responses to zero at $180^\\circ$."
        ],
        correctIndex: 1,
        hint: "How does $K_0 * (R_{180} I)$ compare to $R_{180}(K_0 * I)$ when rotating the kernel $K_0$ by $180^\\circ$ flips every entry's sign?",
        explanation: "Because $R_{180} K_0 = -K_0$, convolving the $180^\\circ$-rotated image with unrotated $K_0$ yields the exact negative $-v$ of the rotated upright feature map $v = R_{180}(K_0 * I)$. The discrepancy norm is $\\|-v - v\\|_2 / \\|v\\|_2 = 2\\|v\\|_2 / \\|v\\|_2 = 2.000$."
      }
    },
    {
      id: "step-2",
      title: "Cyclic C4 Channel Permutation",
      body: "Step 1 showed that a $C_4$ lifting layer keeps group equivariance error at zero even when planar error spikes. Right now the bracket sits at a single quarter-turn ($90^\\circ$). On the right panel, `Ch 1 (90°)` is outlined in blue while the four `7x7` sheets display blue positive and red negative edge responses.\n\nA colleague predicts that turning the bracket into its upside-down half-turn pose simply rotates each sheet in place while leaving `Ch 0`'s edge pattern sitting inside `Ch 0`.\n\nTest their prediction by bringing the bracket to its inverted pose and checking which orientation sheet actually receives the shifted pattern.",
      tryPrompt: "Test the colleague's fixed-channel prediction by placing the L-bracket in its upside-down half-turn orientation.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Group Lift",
          title: "Cyclic Channel Shifts Across Orientations",
          body: "Step 1 proved that a $C_4$ lifting layer holds equivariance error at zero while a planar CNN fails. How does lifting preserve pose instead of discarding orientation like an invariant pooling layer? It correlates the input with four rotated copies of one shared filter to fill four sheets (`0°`, `90°`, `180°`, `270°`) on the right.\n\nUnder any quarter-turn $r \\in C_4$, the lifted tensor obeys the regular representation $[L_r F](x, c) = F(R_r^{-1} x,\\, (c - r) \\bmod 4)$. Every `7x7` sheet rotates spatially by $r$ in place, and every orientation index shifts cyclically by $+r \\pmod 4$, preserving an exact pose record for deeper layers.",
          callout: "Every $C_4$ rotation moves both space and orientation channel index together via $[L_r F](x,c) = F(R_r^{-1}x, (c-r)\\bmod 4)$."
        }
      ],
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4-channels"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the fixed-channel prediction and verified the regular representation of $C_4$. Rotating the input by $180^\\circ$ ($r = 2$) does not leave patterns in their original channels.\n\nInstead, it rotates every `7x7` sheet by $180^\\circ$ AND permutes the four sheets by two slots modulo four (`Ch 0` swaps with `Ch 2`, `Ch 1` with `Ch 3`) via $(c - 2) \\bmod 4$. The tradeoff of discrete $C_4$ lifting is that off-grid angles like $45^\\circ$ still break exact permutation.",
      takeaway: "C4 group convolutions map discrete spatial turns to joint spatial rotations plus modulo-4 cyclic channel permutations.",
      goal: {
        prompt: "Reach the upside-down half-turn pose to test whether orientation sheets stay in place or permute cyclically by two slots.",
        hint: "In $[L_r F](x, c) = F(R_r^{-1} x, (c - r) \\bmod 4)$, which rotation angle corresponds to two quarter-turns ($r = 2$), and which channel receives the upright `Ch 0` response?",
        check: (sim: LabG1Sim) => sim.view === "c4" && sim.rotIdx === 2,
        progressText: (sim: LabG1Sim) => `Pose = ${sim.rotIdx * 90}° (cyclic shift = ${sim.rotIdx} steps)`
      },
      formalization: {
        label: "C4 Group Action",
        formula: "[g \\cdot f](x, h) = f(g^{-1} x, g^{-1} h)",
        citations: ["cohen2016group", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "In a $C_4$-lifted feature stack with channels $c \\in \\{0, 1, 2, 3\\}$ (`0°, 90°, 180°, 270°`), you rotate the input counterclockwise by $270^\\circ$ ($r = 3$). Using $[L_r F](x, c) = F(R_r^{-1}x, (c - r) \\bmod 4)$, which original channel's rotated content lands in `Ch 1 (90°)`?",
        options: [
          "`Ch 0 (0°)`, because $1 - 3 = -2$ clips to $0$.",
          "`Ch 2 (180°)`, because $(1 - 3) \\bmod 4 = 2$.",
          "`Ch 3 (270°)`, because channel indices shift by $+r$ rather than $-r$.",
          "`Ch 1 (90°)`, because orientation channels only permute on $180^\\circ$ flips."
        ],
        correctIndex: 1,
        hint: "What value do you get when you evaluate $(c - r) \\bmod 4$ with target slot $c = 1$ and rotation step $r = 3$?",
        explanation: "Under the left regular action, target slot $c = 1$ reads from source index $(1 - 3) \\bmod 4 = (-2) \\bmod 4 = 2$, so the $270^\\circ$-rotated content of `Ch 2 (180°)` lands in `Ch 1 (90°)`."
      }
    },
    {
      id: "step-3",
      title: "Continuous Steerable Harmonics (m=1)",
      body: "Step 2 verified discrete $90^\\circ$ channel shifts, and the bridge above moved us to continuous $SO(2)$ rotations in **Steerable Irreps** view. On the left `15x15` grid right now, the filter uses **harmonic order** $m = 0$ at steering angle $\\theta = 0.60\\text{ rad}$. It draws a concentric circular ring, while the blue `2x2` irrep matrix $\\rho_0(\\theta)$ on the right stays frozen at the identity matrix $I_2$.\n\nA student looks at that frozen identity matrix and claims that circular-harmonic filters can never encode directional orientation because their radial envelope $R(r)$ is circularly symmetric.\n\nFalsify their claim by finding a steerable harmonic configuration that breaks radial symmetry and produces a non-identity rotation matrix $\\rho_m(\\theta)$.",
      tryPrompt: "Falsify the student's radial-invariance claim by finding a steerable harmonic that carries directional lobes and transforms via a non-identity irrep matrix.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 0, steerTheta: 0.6 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Harmonic Basis",
          title: "From Discrete Angles to Circular Harmonics",
          body: "Steps 1 and 2 handled $90^\\circ$ turns cleanly on a pixel grid, yet robotic cameras and drones rotate smoothly through every angle $\\theta \\in [0, 2\\pi)$ in the continuous group $SO(2)$. Storing filter copies at infinitely many angles is impossible, and rotating a discrete pixel stencil directly introduces numerical resampling blur.\n\nSteerable CNNs avoid both limits by building polar filters $\\psi_m(r, \\phi) = R(r)[\\cos(m\\phi), \\sin(m\\phi)]^\\top$ from a radial bell $R(r)$ times **circular harmonics** of order $m$. Because rotating $\\phi$ by $\\theta$ acts strictly through the `2x2` matrix $\\rho_m(\\theta)$ with phase $m\\theta$, order $m = 0$ is an angle-free scalar ring while $m \\ge 1$ creates directional lobes that steer continuously.",
          callout: "Order $m = 0$ is an isotropic scalar ring; higher orders $m \\ge 1$ carry orientation and rotate via `2x2` irrep matrices $\\rho_m(\\theta)$."
        }
      ],
      visibleControls: ["view", "irrepM", "steerTheta"],
      visibleLayers: ["steerable"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the claim and activated a non-trivial irreducible representation of $SO(2)$. At $m = 0$, $\\cos(0\\cdot\\phi) = 1$ erases all angular variation, leaving an invariant scalar ring with $\\rho_0(\\theta) = I_2$.\n\nAny integer order $m \\ge 1$ multiplies the radial bell by $\\cos(m\\phi)$ and $\\sin(m\\phi)$, creating $2m$ alternating directional lobes whose `2x2` irrep $\\rho_m(\\theta)$ rotates smoothly by $m\\theta$. The tradeoff is that higher orders need larger kernels to avoid pixel-grid Nyquist aliasing.",
      takeaway: "Circular harmonics of order m >= 1 break radial invariance and transform continuously under exact 2x2 irrep matrices.",
      goal: {
        prompt: "Falsify the identity-matrix claim in Steerable Irreps view by activating a directional harmonic with a non-identity irrep matrix.",
        hint: "In $\\psi_m(r, \\phi) = R(r)\\cos(m\\phi)$ and $\\rho_m(\\theta)$, why does $m = 0$ cancel every dependence on $\\phi$ and $\\theta$, and what parameter changes that?",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM >= 1,
        progressText: (sim: LabG1Sim) => `View: ${sim.view === "steerable" ? "Steerable" : "C4"}, Harmonic order m = ${sim.irrepM}`
      },
      formalization: {
        label: "SO(2) Irreducible Representation",
        formula: "\\rho_m(\\theta) = \\begin{pmatrix} \\cos(m\\theta) & -\\sin(m\\theta) \\\\ \\sin(m\\theta) & \\cos(m\\theta) \\end{pmatrix}",
        citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A developer builds a steerable CNN with `2D` order $m = 1$ dipole features $v = (v_1, v_2)^\\top$ and inserts a standard elementwise $\\operatorname{ReLU}(v) = (\\max(0, v_1), \\max(0, v_2))^\\top$ between layers. Why does that break continuous $SO(2)$ equivariance?",
        options: [
          "Because $\\operatorname{ReLU}$ is nonlinear, and equivariance holds only for strictly linear maps.",
          "Because elementwise $\\operatorname{ReLU}$ clips along the fixed horizontal and vertical axes, so rotating $v$ by $45^\\circ$ before clipping yields a different result than clipping first and then rotating.",
          "Because $m = 1$ dipole features can never take negative values on a `15x15` grid.",
          "Because $\\operatorname{ReLU}$ changes the harmonic order from $m = 1$ to $m = 0$."
        ],
        correctIndex: 1,
        hint: "Test $v = (1, 0)^\\top$ rotated by $\\theta = 135^\\circ$ before versus after elementwise $\\operatorname{ReLU}$: do the two paths give the same vector?",
        explanation: "Elementwise $\\operatorname{ReLU}$ privileges coordinate axes and does not commute with $\\rho_m(\\theta)$ (e.g., rotating $(1,0)$ by $135^\\circ$ gives $(-0.71, 0.71)$, which ReLU clips to $(0, 0.71)$, unlike rotating $(1,0)$ after ReLU). Steerable CNNs instead use norm or gated nonlinearities that depend only on invariant vector norms $\\|v\\|_2$."
      }
    },
    {
      id: "step-4",
      title: "Higher-Order Steering and Zero Error",
      body: "Step 3 moved from an invariant ring to directional circular harmonics. Right now the left `15x15` grid shows the four-lobe quadrupole harmonic ($m = 2$) at $\\theta = 0.50\\text{ rad}$ (about $29^\\circ$). The blue irrep matrix $\\rho_2(\\theta)$ has positive diagonal entries `0.540`, and green **Steer Error** reads near `0`.\n\nA student makes two predictions about this quadrupole filter. First, rotating it just past a physical quarter-turn ($\\theta \\ge 1.5\\text{ rad}$) can rotate $\\rho_2(\\theta)$ by at most $90^\\circ$, keeping its diagonal cosine nonnegative. Second, off-axis angles will add noticeable steering error.\n\nKeeping the four-lobe quadrupole active, test both predictions beyond a quarter-turn.",
      tryPrompt: "Keeping the quadrupole harmonic active, test both student predictions by steering past a quarter-turn and inspecting $\\rho_2(\\theta)$ and steering error.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Equivariance",
          title: "Verifying Continuous Steerable Equivariance",
          body: "Why do steerable filters avoid resampling blur even at off-axis angles like $37^\\circ$ or $1.50\\text{ rad}$? Instead of rotating a pixel stencil onto a square grid for every new pose, the layer evaluates just two fixed basis filters ($\\psi_m^{\\cos}$ and $\\psi_m^{\\sin}$) once and mixes their outputs with $\\rho_m(\\theta)$.\n\nBecause $\\cos(m(\\phi - \\theta)) = \\cos(m\\theta)\\cos(m\\phi) + \\sin(m\\theta)\\sin(m\\phi)$ is an exact trigonometric identity, that two-term blend matches the directly rotated continuous kernel at every grid sample. On the right, green **Steer Error** tracks the maximum pixelwise gap between the two paths, confirming $SO(2)$ equivariance to machine precision.",
          callout: "Exact angle-addition identities make algebraic irrep steering match direct continuous rotation to machine epsilon."
        }
      ],
      visibleControls: ["irrepM", "steerTheta"],
      visibleLayers: ["steerable-error"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted both student predictions. Because an order $m = 2$ quadrupole repeats every $180^\\circ$, its irrep matrix $\\rho_2(\\theta)$ spins at double frequency $2\\theta$: once $\\theta$ crosses $\\pi/2 \\approx 1.57\\text{ rad}$, internal phase $2\\theta$ passes $\\pi$ and drives $\\cos(2\\theta)$ to $-1$ (a full $180^\\circ$ sign flip in feature space from a $90^\\circ$ physical turn).\n\nMeanwhile, the exact cosine-difference identity keeps **Steer Error** near $10^{-16}$. The practical limit is that discrete `15x15` grids still cap maximum order $m_{\\max}$ via Nyquist aliasing.",
      takeaway: "An order-m irrep spins at frequency m*theta with exact machine-precision steerability up to the grid's Nyquist bandwidth limit.",
      goal: {
        prompt: "With the quadrupole harmonic active, reach a steering angle beyond a quarter-turn to falsify both the nonnegative-diagonal and error-growth predictions.",
        hint: "When $m = 2$, what happens to the internal phase $m\\theta$ and to $\\cos(m\\theta)$ as physical angle $\\theta$ passes $\\pi/2 \\approx 1.57\\text{ rad}$?",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM === 2 && sim.steerTheta >= 1.5,
        progressText: (sim: LabG1Sim) => {
          const r = computeGroupSteerableConv({ rotIdx: sim.rotIdx, irrepM: sim.irrepM, steerTheta: sim.steerTheta });
          return `m = ${sim.irrepM}, phase mθ = ${(sim.irrepM * sim.steerTheta).toFixed(2)} rad, Steer Err = ${r.steerError.toExponential(1)}`;
        }
      },
      formalization: {
        label: "Equivariant Feature Transformation",
        formula: "f(R_{-\\theta} x) = \\rho_m(\\theta) f(x)",
        citations: ["weiler2019e2cnn", "cohen2016group"]
      },
      microCheck: {
        question: "What is the smallest positive physical rotation angle $\\theta$ that negates an order $m = 3$ steerable feature vector ($\\rho_3(\\theta) v = -v$) compared to an order $m = 1$ dipole feature?",
        options: [
          "$\\theta = 180^\\circ$ for both, because negating a vector always requires a half-turn.",
          "$\\theta = 60^\\circ$ ($\\pi/3\\text{ rad}$) for $m = 3$ versus $180^\\circ$ ($\\pi\\text{ rad}$) for $m = 1$, because negation occurs when $m\\theta = \\pi$.",
          "$\\theta = 540^\\circ$ for $m = 3$, because higher harmonic order slows phase rotation by $1/m$.",
          "No angle can negate an $m = 3$ feature because $\\det \\rho_3(\\theta) = +1$."
        ],
        correctIndex: 1,
        hint: "Set $\\rho_m(\\theta) = -I_2$ (which requires $\\cos(m\\theta) = -1$ and $\\sin(m\\theta) = 0$) and solve for the smallest positive $\\theta$?",
        explanation: "Because $\\rho_m(\\theta) = -I_2$ whenever $m\\theta = \\pi$, the smallest physical angle that negates an order-$m$ feature is $\\theta = \\pi/m$: $180^\\circ$ for $m = 1$, $90^\\circ$ for $m = 2$, and $60^\\circ$ for $m = 3$ (notice $\\det(-I_2) = (-1)^2 = +1$, so $-I_2 \\in SO(2)$)."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Equivariance vs Early Invariance for Manipulation",
      kicker: "Symmetry Design",
      question: "An engineer builds a warehouse grasping pipeline and places a global $C_4$ max-pool (making features rotation-invariant) right after Layer 1, claiming it makes the downstream grasp-angle head generalize better across $90^\\circ$ bracket rotations. What is the flaw in this design?",
      options: [
        "Max-pooling over $C_4$ cannot produce an invariant descriptor on discrete pixel grids.",
        "Collapsing the four orientation channels to a single invariant map in Layer 1 erases which way the bracket points, leaving the downstream head unable to predict gripper orientation.",
        "Rotation-invariant features require four times more memory than equivariant $C_4$ channels.",
        "Planar CNNs already preserve $C_4$ equivariance without pooling or lifting."
      ],
      correctIndex: 1,
      hint: "If $\\Phi(R_{90} I) = \\Phi(I)$ already holds after Layer 1, how could any downstream layer tell a $0^\\circ$ bracket apart from a $90^\\circ$ bracket?",
      explanation: "Early invariance throws away pose information permanently: once $\\Phi(R_g I) = \\Phi(I)$, no downstream head can recover gripper orientation. Manipulation backbones stay equivariant throughout feature extraction and pool to invariance only on pose-free classification heads."
    },
    {
      id: "quiz-2",
      title: "Parameter Efficiency of C4 Weight Sharing",
      kicker: "Group Convolutions",
      question: "A teammate claims a $C_4$ lifting layer with 4 orientation output channels requires $4\\times$ as many learnable filter weights as a single-channel planar `3x3` convolution, making it `4x` more prone to overfitting. What is wrong with their claim?",
      options: [
        "Lifting layers drop all `3x3` corner pixels, leaving only `5` parameters per channel.",
        "Lifting layers freeze their weights randomly and never update them by backpropagation.",
        "All four orientation sheets share one single `3x3` base parameter tensor rotated by $0^\\circ, 90^\\circ, 180^\\circ, 270^\\circ$, so parameter count is `1x` while activation channels are `4x`.",
        "Lifting layers use `1x1` pointwise convolutions that have no spatial extent."
      ],
      correctIndex: 2,
      hint: "Distinguish the number of learnable base kernels stored in memory from the number of rotated copies applied to the image?",
      explanation: "A $C_4$ lifting layer ties all four rotated filter instances to one underlying `3x3` base tensor: gradients from all four sheets rotate back to $0^\\circ$ and sum into that single kernel, giving `4x` channel activations with `1x` learnable parameters."
    },
    {
      id: "quiz-3",
      title: "Tracking Channel Permutations Under Composition",
      kicker: "C4 Group Action",
      question: "Suppose an upright input produces a bright edge peak at the top-center of `Ch 0 (0°)` in a $C_4$ lifting layer. You rotate the input counterclockwise by $90^\\circ$, and then rotate it another $180^\\circ$ ($270^\\circ$ total). Where does that exact peak appear in the output stack?",
      options: [
        "In `Ch 3 (270°)`, rotated spatially by $270^\\circ$ counterclockwise from top-center.",
        "In `Ch 1 (90°)`, because counterclockwise rotations subtract from the channel index.",
        "In `Ch 0 (0°)`, because only spatial coordinates change once two rotations are composed.",
        "Split equally across `Ch 1` and `Ch 3` with half the peak amplitude in each."
      ],
      correctIndex: 0,
      hint: "In $C_4$, what is the combined rotation step $r = (1 + 2) \\bmod 4$, and which output channel $c$ pulls from source slot $(c - r) \\bmod 4 = 0$?",
      explanation: "Group actions compose cleanly: $90^\\circ$ followed by $180^\\circ$ equals $270^\\circ$ ($r = 3$). Under $[L_r F](x, c) = F(R_r^{-1}x, (c - 3) \\bmod 4)$, source slot $0$ moves to $c = 3$ (`Ch 3 (270°)`) while its spatial location rotates by $270^\\circ$."
    },
    {
      id: "quiz-4",
      title: "Why Pixel Interpolation Breaks Continuous Equivariance",
      kicker: "Steerable CNNs",
      question: "Instead of using circular harmonics, an engineer takes a learned `3x3` discrete kernel and rotates it by bilinear interpolation to `36` angles spaced every $10^\\circ$. Why does this still fail exact $SO(2)$ equivariance compared to a steerable harmonic basis?",
      options: [
        "Because bilinear interpolation cannot rotate a `3x3` grid by $90^\\circ$ or $180^\\circ$.",
        "Because circular harmonics automatically double the resolution of the input camera.",
        "Because `36` angles exceed the maximum number of channels allowed in a CNN.",
        "Because bilinear resampling blurs high frequencies unequally at off-axis angles like $37^\\circ$ versus $0^\\circ$, whereas evaluating fixed cosine/sine harmonics and mixing with $\\rho_m(\\theta)$ steers algebraically with zero resampling blur."
      ],
      correctIndex: 3,
      hint: "Compare what happens to sharp `3x3` weights under bilinear grid resampling at $45^\\circ$ versus combining two analytic basis filters via $\\rho_m(\\theta)$?",
      explanation: "Resampling a tiny discrete stencil at off-axis angles applies orientation-dependent low-pass smoothing, breaking exact equivariance. Steerable CNNs evaluate fixed continuous cosine/sine harmonics once and synthesize any angle algebraically via $\\rho_m(\\theta)$."
    },
    {
      id: "quiz-5",
      title: "Schur's Lemma and 3D Wigner Irrep Dimensions",
      kicker: "Irreps & 3D Scaling",
      question: "By Schur's lemma, an equivariant linear map $W$ between two $SO(2)$ irrep fibers of orders $m = 1$ and $m' = 2$ must satisfy $\\rho_2(\\theta) W = W \\rho_1(\\theta)$ for all $\\theta$. What does this force for $W$, and how do irrep dimensions change when moving to `3D` $SO(3)$?",
      options: [
        "$W$ must be identically zero (only matching orders $m = m'$ couple linearly), and `3D` $SO(3)$ irreps have dimension $2\\ell + 1$ for angular degree $\\ell = 0, 1, 2, \\dots$.",
        "$W$ can be any invertible `2x2` matrix, and `3D` $SO(3)$ irreps all remain `2x2` matrices.",
        "$W$ must equal the identity matrix, and `3D` $SO(3)$ irreps have dimension $\\ell^2$.",
        "$W$ vanishes only at $\\theta = 0$, and `3D` $SO(3)$ has no finite-dimensional irreps."
      ],
      correctIndex: 0,
      hint: "Check $\\rho_2(\\pi) W = W \\rho_1(\\pi)$ using $\\rho_2(\\pi) = +I_2$ and $\\rho_1(\\pi) = -I_2$, and recall the size of Wigner D-matrices $D^{(\\ell)}(R)$ from Slide 5?",
      explanation: "Evaluating at $\\theta = \\pi$ gives $(+I_2) W = W (-I_2) \\implies W = -W \\implies W = 0$, illustrating Schur's lemma (distinct irreps cannot mix linearly; nonlinear tensor products are needed). In `3D`, non-abelian $SO(3)$ has $(2\\ell + 1)$-dimensional Wigner D-matrix irreps."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Formal Equivariance vs Invariance on Feature Spaces",
      category: "theory",
      markdown: "A mapping $\\Phi: \\mathcal{X} \\to \\mathcal{Y}$ between feature spaces is **equivariant** under a symmetry group $G$ if transforming the input by representation $T_g$ before applying $\\Phi$ equals applying $\\Phi$ first and transforming the output via $T'_g$: $\\Phi(T_g x) = T'_g \\Phi(x)$ for all $g \\in G$. **Invariance** is the degenerate special case $T'_g = I$ (the trivial representation). Standard planar CNNs satisfy translation equivariance under $(\\mathbb{Z}^2, +)$ because weight sharing slides the same kernel over every pixel, yet break $C_4$ rotational equivariance because a rigid stencil does not rotate with $g$; crucially, composing equivariant layers preserves equivariance end to end, so pose-sensitive heads stay accurate while classification heads can pool over $G$ at the final layer.",
      formula: "\\Phi(T_g x) = T'_g \\Phi(x) \\quad \\text{(equivariance)}, \\qquad \\Phi(T_g x) = \\Phi(x) \\quad \\text{(invariance)}",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Group Lifting Convolutions on Semidirect Products",
      category: "architecture",
      markdown: "Combining discrete translations $\\mathbb{Z}^2$ with quarter-turn rotations $C_4$ forms the **semidirect product** $p4 = \\mathbb{Z}^2 \\rtimes C_4$, where group multiplication obeys $(t_1, r_1)(t_2, r_2) = (t_1 + r_1 t_2, r_1 r_2)$ (rotations act on translations, so $p4$ is non-abelian). The first layer of a Group-Equivariant CNN performs a **lifting correlation** mapping planar signal $f: \\mathbb{Z}^2 \\to \\mathbb{R}^K$ to a function on $p4$ by correlating $f$ with transformed copies $\\psi(r^{-1}(x - t))$. Because all four rotated stencils tie to one base parameter tensor, lifting yields `4x` feature-map channels with `1x` learnable weights and exact equivariance without augmentation noise.",
      formula: "[f \\star \\psi](t, r) = \\sum_{x \\in \\mathbb{Z}^2} \\sum_{k=1}^K f_k(x)\\, \\psi_k\\!\\left(r^{-1}(x - t)\\right)",
      citations: ["cohen2016group"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Regular Representation and Group-to-Group Layers",
      category: "theory",
      markdown: "After lifting, hidden activations live on $\\mathbb{Z}^2 \\times C_4$ and transform under the **regular representation** $[L_u f](h) = f(u^{-1} h)$, which simultaneously rotates each spatial sheet and cyclically permutes the four orientation indices. Deeper group-convolution layers correlate over both space and $C_4$ using `4`-channel kernels rotated and shifted together. A key architectural subtlety is that pointwise nonlinearities like ReLU and channel-shared BatchNorm commute with cyclic channel permutations, so deep $p4$ residual networks preserve exact equivariance at every layer while paying a `4x` compute/memory factor per channel unless channel width is scaled down by $\\sqrt{4} = 2$ to match planar FLOPs.",
      formula: "[f \\star \\psi](g) = \\sum_{h \\in p4} f(h)\\, \\psi(g^{-1} h), \\qquad [L_u f](h) = f(u^{-1} h)",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Steerability Constraint and Fourier Decomposition on SO(2)",
      category: "theory",
      markdown: "Weiler and Cesa (2019) proved that a continuous `2D` convolution kernel $K: \\mathbb{R}^2 \\to \\mathbb{R}^{c_{\\text{out}} \\times c_{\\text{in}}}$ maps $\\rho_{\\text{in}}$-fields to $\\rho_{\\text{out}}$-fields equivariantly under $E(2)$ or $SO(2)$ if and only if it satisfies the linear **steerability constraint** $K(gx) = \\rho_{\\text{out}}(g) K(x) \\rho_{\\text{in}}(g^{-1})$. Because $SO(2)$ is compact and abelian, Peter-Weyl decomposition splits every orthogonal representation into `1D` trivial ($m = 0$) and `2D` circular-harmonic irreps ($m \\ge 1$). Expanding $K(r,\\phi)$ in angular Fourier modes reduces the constraint to a finite basis of radial profiles times $\\cos(m\\phi)$ and $\\sin(m\\phi)$ at frequencies $m = |m_{\\text{out}} \\pm m_{\\text{in}}|$.",
      formula: "K(R_\\theta x) = \\rho_{\\text{out}}(\\theta)\\, K(x)\\, \\rho_{\\text{in}}(-\\theta)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "From Circular Harmonics to 3D Spherical Harmonics on SO(3)",
      category: "architecture",
      markdown: "In `3D` robotics and atomistic force fields, $SO(3)$ is non-abelian (rotations about distinct axes do not commute), so its real irreducible representations have odd dimension $2\\ell + 1$ for angular degree $\\ell = 0, 1, 2, \\dots$, given by the **Wigner D-matrices** $D^{(\\ell)}(R)$ (with $\\ell = 0$ scalars, $\\ell = 1$ `3D` vectors, and $\\ell = 2$ symmetric traceless tensors). Expanding radial kernels in **spherical harmonics** $Y_\\ell^m(\\hat{r})$ and coupling channels via **Clebsch-Gordan tensor products** powers SE(3)-Transformers, NequIP, and MACE. Systems cost scales with $\\ell_{\\max}^6$ for naive tensor products, motivating Gaunt/SO(2)-aligned fast spherical contractions in modern `3D` backbones.",
      formula: "Y_\\ell(R^{-1} \\hat{r}) = D^{(\\ell)}(R)\\, Y_\\ell(\\hat{r}), \\qquad \\dim(D^{(\\ell)}) = 2\\ell + 1",
      citations: ["weiler2019e2cnn", "sola2017"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Quantifying Planar vs Group Equivariance Discrepancy",
      category: "systems",
      markdown: "Measuring equivariance directly compares the two paths of the commutative diagram: filtering the transformed input $\\Phi(T_g I)$ versus transforming the upright output $T'_g \\Phi(I)$, normalized by $\\|T'_g \\Phi(I)\\|_2$. Notice an algebraic subtlety on antisymmetric stencils like Sobel-x ($R_{180} K_0 = -K_0$): at $g = 180^\\circ$, $\\Phi(R_{180} I) = -R_{180} \\Phi(I)$, producing an exact error of `2.000` regardless of image content, whereas at $90^\\circ$ the error (`1.280`) depends on the ratio of vertical to horizontal edge energy. In production tests, verifying $\\varepsilon_{\\text{equiv}}(g) < 10^{-5}$ in `fp32` across random inputs catches subtle boundary-padding and stride-alignment bugs that break theoretical equivariance.",
      formula: "\\varepsilon_{\\text{equiv}}(g) = \\frac{\\| \\Phi(T_g I) - T'_g \\Phi(I) \\|_2}{\\| T'_g \\Phi(I) \\|_2}",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why C4 Lifting Preserves Pose Without Data Augmentation",
      category: "systems",
      markdown: "Standard planar CNNs trained with `90°` data augmentation must allocate separate filters to horizontal, vertical, and inverted copies of every motif, increasing sample complexity and still leaving small equivariance drift between copies. A $C_4$ lifting layer enforces exact symmetry algebraically through weight tying: during backpropagation, gradients from all four rotated kernel instances rotate back to $0^\\circ$ and sum into one shared base tensor $W_0$, delivering `4x` gradient signal per motif. Note that `2x2` max-pooling or odd-sized striding on even grids can slightly shift sampling centers and break exact $p4$ equivariance unless padded symmetrically.",
      formula: "\\frac{\\partial \\mathcal{L}}{\\partial W_0} = \\sum_{r \\in C_4} R_r^{-1} \\frac{\\partial \\mathcal{L}}{\\partial (R_r W_0)}",
      citations: ["cohen2016group"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Why the Induced Left Regular Action Uses the Inverse Element",
      category: "theory",
      markdown: "When rotating a lifted feature map by $r \\in C_4$, both the spatial argument and the orientation slot take the **inverse** group element: $[L_r F](x, c) = F(R_r^{-1} x,\\, (c - r) \\bmod 4)$. Why is the minus sign mandatory? Check homomorphism composition: applying $L_a$ after $L_b$ gives $[L_a(L_b F)](g) = [L_b F](a^{-1} g) = F(b^{-1} a^{-1} g) = F((ab)^{-1} g) = [L_{ab} F](g)$. Omitting the inverse reverses multiplication order ($L_a L_b = L_{ba}$), which silently corrupts non-abelian semidirect groups like $p4$ or $SE(3)$ even though it happens to commute on abelian $C_4$ alone.",
      formula: "[L_r F](x, c) = F\\!\\left(R_r^{-1} x,\\; (c - r) \\bmod 4\\right), \\qquad L_a L_b = L_{ab}",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Why Naive Pixel-Grid Rotation Introduces Resampling Aliasing",
      category: "systems",
      markdown: "Rotating a small `3x3` or `5x5` discrete filter by an off-axis angle such as $37^\\circ$ requires bilinear or bicubic interpolation onto integer pixel coordinates. In the Fourier domain, bilinear interpolation multiplies the kernel spectrum by a $\\operatorname{sinc}^2$ low-pass filter whose attenuation varies with angle (strongest near $45^\\circ$, zero at $0^\\circ$ and $90^\\circ$), breaking exact equivariance and blurring diagonal edges. Evaluating analytic circular-harmonic basis functions directly on the sampling lattice eliminates repeated interpolation and lets precomputed basis weights fold cleanly into standard GPU `conv2d` kernels at inference time.",
      formula: "\\psi_m^{\\cos}(r,\\phi) = R(r)\\cos(m\\phi), \\qquad \\psi_m^{\\sin}(r,\\phi) = R(r)\\sin(m\\phi)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Irreducible Representations and Schur's Lemma on SO(2)",
      category: "theory",
      markdown: "An **irreducible representation (irrep)** is a group action on a vector space containing no nontrivial proper invariant subspace over $\\mathbb{R}$. For $SO(2)$, every real irrep is either `1D` trivial ($m = 0$) or `2D` orthogonal ($m \\ge 1$, rotating by $m\\theta$). By **Schur's lemma**, any equivariant linear map $W$ satisfying $\\rho_m(\\theta) W = W \\rho_{m'}(\\theta)$ for all $\\theta$ must vanish whenever $m \\neq m'$ (for instance, at $\\theta = \\pi$ with $m = 2, m' = 1$, $(+I)W = W(-I) \\implies W = 0$). Consequently, equivariant `1x1` pointwise layers block-diagonalize by frequency, and mixing distinct orders requires spatial convolution kernels or bilinear tensor products.",
      formula: "\\rho_m(\\theta)\\, W = W\\, \\rho_{m'}(\\theta) \\;\\forall \\theta \\implies W = 0 \\text{ whenever } m \\neq m'",
      citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Exact Algebraic Steering via Angle-Addition Identities",
      category: "theory",
      markdown: "Because the radial envelope $R(r) = r^m \\exp(-r^2 / 1.2)$ depends solely on radius $r = \\sqrt{x^2 + y^2}$ (and the $r^m$ factor ensures $C^\\infty$ smoothness at the origin $r = 0$, avoiding a singular cusp), rotating coordinates by $-\\theta$ leaves $R(r)$ untouched and shifts only polar angle $\\phi \\mapsto \\phi - \\theta$. The cosine difference identity gives $\\psi_m^{\\cos}(R_{-\\theta} x) = \\cos(m\\theta)\\psi_m^{\\cos}(x) + \\sin(m\\theta)\\psi_m^{\\sin}(x)$. Thus convolving once with just two fixed basis kernels suffices to synthesize the exact continuous response at every angle $\\theta \\in [0, 2\\pi)$ in $\\mathcal{O}(1)$ arithmetic.",
      formula: "\\psi_m^{\\cos}(R_{-\\theta} x) = \\cos(m\\theta)\\,\\psi_m^{\\cos}(x) + \\sin(m\\theta)\\,\\psi_m^{\\sin}(x)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Bandwidth Limits, Aliasing, and Norm Nonlinearities",
      category: "systems",
      markdown: "While analytic steering of $m = 2$ holds to machine epsilon ($\\sim 10^{-16}$) at the discrete sample points, practical steerable CNNs must cap maximum harmonic order $m_{\\max}$ according to kernel radius $r_{\\max}$ (roughly $m_{\\max} \\le \\pi r_{\\max}$) to respect the **Nyquist sampling limit**; otherwise high-frequency angular lobes alias across the square pixel grid and break equivariance when convolved with real images. Furthermore, elementwise ReLU breaks $SO(2)$ equivariance on `2D` irrep fibers by privileging coordinate axes, so steerable architectures apply **norm nonlinearities** $\\eta(v)$ or gated nonlinearities controlled by invariant $m = 0$ scalar channels.",
      formula: "\\eta(v) = \\operatorname{ReLU}(\\|v\\|_2 - b)\\, \\frac{v}{\\|v\\|_2 + \\epsilon}, \\qquad \\eta(\\rho_m(\\theta) v) = \\rho_m(\\theta)\\,\\eta(v)",
      citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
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
      const maxErr = 2.2;
      const barAreaX = layout.sideBySide ? layout.rightColX : left.x + 12;
      const barAreaW = layout.sideBySide ? layout.rightColW - 4 : left.w - 24;
      const barStartY = layout.sideBySide
        ? left.y + 12
        : layout.gridY + layout.gridPx + 14;
      const barStep = layout.sideBySide ? 24 : 26;
      const pW = res.planarEquivError < 1e-9 ? 0 : Math.min(barAreaW, Math.max(2, (res.planarEquivError / maxErr) * barAreaW));
      const gW = res.groupEquivError < 1e-9 ? 0 : Math.min(barAreaW, Math.max(2, (res.groupEquivError / maxErr) * barAreaW));

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(`Planar Err: ${res.planarEquivError.toFixed(3)}`, barAreaX, barStartY);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(barAreaX, barStartY + 3, barAreaW, 8);
      if (pW > 0) {
        ctx.fillStyle = PALETTE.red;
        ctx.fillRect(barAreaX, barStartY + 3, pW, 8);
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(`Group Err: ${res.groupEquivError.toExponential(1)}`, barAreaX, barStartY + barStep);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(barAreaX, barStartY + barStep + 3, barAreaW, 8);
      if (gW > 0) {
        ctx.fillStyle = PALETTE.green;
        ctx.fillRect(barAreaX, barStartY + barStep + 3, gW, 8);
      }

      // [0, 1, 2] scale ticks
      const tickY = barStartY + barStep + 13;
      if (tickY + 9 <= layout.trackY - 4 && barAreaW >= 60) {
        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textBaseline = "top";
        for (const tv of [0, 1, 2]) {
          const tx = barAreaX + (tv / maxErr) * barAreaW;
          ctx.textAlign = tv === 0 ? "left" : "center";
          ctx.fillText(String(tv), tx, tickY);
        }
        ctx.textBaseline = "alphabetic";
      }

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
