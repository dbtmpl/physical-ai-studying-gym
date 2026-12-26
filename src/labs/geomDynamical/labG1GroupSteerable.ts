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
      body: "Imagine a factory camera inspecting metal L-brackets tumbling down a conveyor belt. When a real bracket turns by $90^\\circ$, a trustworthy perception layer should turn its detected feature map by the exact same $90^\\circ$ instead of losing track of the edges. That property is called **rotation equivariance**, meaning rotating the input rotates the output to match. By contrast, **rotation invariance** throws away pose altogether and gives the same label at every angle, which hurts robotic grasping because the gripper still needs to know which way the bracket points.\n\nWhy do standard planar Convolutional Neural Networks (CNNs) break equivariance? Each planar filter is locked to fixed horizontal and vertical pixel axes, so turning the part scrambles how its edges line up with the kernel weights. On the left panel right now, the blue `9x9` L-bracket is rotated by $90^\\circ$ above two error bars measuring mismatch against an ideally rotated feature map: red **Planar Err** spikes to `1.280`, while green **Group Err** stays at `0.0e+0`. On the right, four lifted orientation maps turn cleanly together, and next we see how those four sheets are built.",
      callout: "Equivariance turns feature maps along with the object; fixed pixel-grid filters break that contract whenever the input rotates.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-2",
      kicker: "Lifting Convolutions",
      title: "Lifting Planar Signals to the C4 Group",
      body: "Slide 1 showed that a single axis-locked filter breaks when an object turns, so we need a mathematical language for symmetries that never leave the system. In algebra, a **group** is a closed collection of reversible actions where combining any two actions produces another action inside the same collection. Here our discrete symmetry is the **cyclic group** $C_4 = \\{0^\\circ, 90^\\circ, 180^\\circ, 270^\\circ\\}$, the four quarter-turn rotations of a flat pixel grid.\n\nHow do we give a CNN access to all four turns without training four unrelated filters from scratch? A **lifting convolution** takes one base `3x3` edge stencil, rotates copies of those exact shared weights to $0^\\circ$, $90^\\circ$, $180^\\circ$, and $270^\\circ$, and runs all four across the image. Look at the right panel: those four responses fill four `7x7` orientation sheets labeled `Ch 0 (0°)`, `Ch 1 (90°)`, `Ch 2 (180°)`, and `Ch 3 (270°)`, where blue marks positive edge responses and red marks negative responses. Together they lift a flat `2D` image onto the group $C_4$, setting up the exact channel shift we track next.",
      callout: "Lifting shares one base kernel across four rotated copies to produce four paired orientation sheets on the right.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-3",
      kicker: "Equivariant Mapping",
      title: "Cyclic Channel Permutation",
      body: "Slide 2 lifted the upright L-bracket into four orientation sheets by applying four rotated copies of the same edge filter. Now watch what happens when the bracket turns by $180^\\circ$ on the left panel. Each individual sheet on the right rotates spatially in place, AND the four sheets trade slots in a **cyclic channel permutation**. Under a single $90^\\circ$ turn, `Ch 0` shifts into `Ch 1`, `Ch 1` into `Ch 2`, `Ch 2` into `Ch 3`, and `Ch 3` wraps back around to `Ch 0`; under this $180^\\circ$ half-turn, every sheet shifts by exactly two slots.\n\nWhy is that channel wrap-around so valuable? Downstream layers always see the exact same stack of relative edge responses, just rotated and shifted predictably, so the network never needs to waste data augmentation re-learning the same bracket at four angles. Check the green **Group Err** bar on the left: it holds at `0.0e+0` (well below $10^{-10}$), whereas red **Planar Err** hits `2.000`. This discrete symmetry mirrors the continuous physical symmetries explored in [Lab 0.5](#lab=lagrangian-symplectic-equivariance), and next we break free from $90^\\circ$ steps altogether.",
      callout: "Every quarter-turn rotates each sheet in space and shifts its slot cyclically by one, keeping group error at machine zero.",
      presetPatch: { view: "c4", rotIdx: 2, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Steerability",
      title: "Continuous Circular Harmonics and Irreps",
      body: "Slides 1 through 3 solved $90^\\circ$ grid turns with four filter copies, yet real objects on a table stop at arbitrary angles like $37^\\circ$ or $60^\\circ$. That full circle of **continuous in-plane rotations** forms the group $SO(2)$, covering every angle $\\theta \\in [0, 2\\pi)$ measured in **radians** (where $2\\pi \\approx 6.28$ rad is one full turn). Storing infinitely many rotated filter copies is impossible, and rotating a discrete pixel stencil directly introduces numerical resampling blur, a computer-grid artifact rather than real physics.\n\n**Steerable CNNs** eliminate both problems by writing filters in polar coordinates $(r, \\phi)$ as a smooth radial bell curve times **circular harmonics** $\\psi_m$. A circular harmonic of **harmonic order** $m$ is simply an angular cosine/sine wave oscillating $m$ times around a circle: order $m = 0$ is a uniform ring, order $m = 1$ (drawn on the left `15x15` grid now) is a two-lobe dipole, and order $m = 2$ is a four-lobe cloverleaf. Because rotating angle $\\phi$ by $\\theta$ mixes only that wave's cosine and sine pair via a `2x2` **irreducible representation (irrep)** matrix $\\rho_m(\\theta)$ (shown in blue on the right), we can steer filters to any angle algebraically with zero blur.",
      callout: "Circular harmonics and 2x2 irrep matrices steer filters continuously across every angle without pixel-grid resampling blur.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 1, steerTheta: 1.05 }
    },
    {
      id: "intro-5",
      kicker: "Higher Dimensions",
      title: "Scaling to 3D Rotations and Lie Groups",
      body: "Slide 4 turned continuous `2D` rotations into clean `2x2` matrix multiplications on circular harmonics. Look at the left `15x15` grid now: raising harmonic order to $m = 2$ creates a four-lobe quadrupole cloverleaf that repeats after every $180^\\circ$ half-turn, so its irrep matrix $\\rho_2(\\theta)$ spins twice as fast as the physical angle $\\theta$. Stacking several orders ($m = 0, 1, 2, \\dots$) gives a rich, compact filter bank that captures corners, edges, and textures while staying exactly equivariant at every angle.\n\nWhy is this harmonic idea foundational across modern Physical AI? In `3D` robotics, point-cloud perception, and molecular force prediction, objects rotate freely under the continuous `3D` rotation group $SO(3)$, an example of a smooth **Lie group**. Copying a `3D` filter across thousands of discrete viewing angles would explode memory and compute, whereas replacing `2D` circular harmonics with `3D` **spherical harmonics** keeps filters compact and exact. That same symmetry machinery connects straight to the `3D` rotations, quaternions, and Lie algebras in [Lab 4.4](#lab=so3-quaternions-lie-algebra), and next you will test both discrete lifting and continuous steering yourself.",
      callout: "Higher harmonic orders build expressive equivariant filter banks that generalize cleanly from 2D images to 3D Lie groups.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.78 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Exposing Planar Equivariance Failure",
      body: "Let us test the symmetry break from Slide 1 directly on the live `9x9` L-bracket. Right now the bracket sits upright at $0^\\circ$, so the unrotated and rotated feature maps are identical; both the red **Planar Err** bar (normalized difference between filtering the turned image and turning the original output) and the green **Group Err** bar read zero. Because a `0°` pose hides every rotational flaw, an axis-locked CNN looks deceptively safe until the object actually turns.\n\nUse the **Rotation Angle** control or drag the bottom canvas track to rotate the L-bracket away from its upright pose. Compare how quickly the red **Planar Err** bar shoots upward against how steadily the green **Group Err** bar stays pinned at machine zero while all four orientation sheets on the right track the rotated part.",
      tryPrompt: "Rotate the L-bracket away from its upright pose in C4 Lifting view to expose planar equivariance failure while group error stays at zero.",
      presetPatch: { view: "c4", rotIdx: 0, irrepM: 1, steerTheta: 1.05 },
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just exposed the exact equivariance failure of standard `2D` convolution. A single `3x3` vertical-edge stencil is anchored to rigid Cartesian pixel axes, so turning an asymmetric L-bracket changes which edges align with its positive and negative weights. Comparing the filtered rotated bracket against a rotated copy of the original feature map therefore yields a large mismatch, whereas sharing rotated filter copies across $C_4$ preserves covariance to machine precision.",
      takeaway: "Planar CNNs fail rotation equivariance as soon as an asymmetric object turns, whereas C4 group convolutions keep equivariance exact.",
      goal: {
        prompt: "Turn the L-bracket out of its upright pose so planar equivariance error becomes nonzero while group equivariance error stays near zero.",
        hint: "Use the Rotation Angle slider or drag the handle on the 4-stop track at the bottom of the left panel to rotate the L-bracket.",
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
        question: "A warehouse robot uses a standard planar CNN with a horizontal-edge filter to inspect upright brackets. When a bracket arrives rotated by 90 degrees, why does the feature map fail to match a rotated version of the upright output?",
        options: [
          "Floating-point rounding flips the sign of every pixel when the image rotates.",
          "The convolution kernel stays locked to fixed pixel axes, so its weights react differently to vertical versus horizontal bracket edges.",
          "Standard CNNs cannot process binary images without batch normalization first.",
          "Nonlinear activations erase all spatial positions whenever an object rotates."
        ],
        correctIndex: 1,
        hint: "Compare how a fixed horizontal-difference stencil aligns with a vertical edge before and after a quarter-turn.",
        explanation: "Because a planar kernel never rotates with the input, turning the L-bracket moves vertical edges into horizontal positions where the fixed stencil produces a completely different response rather than a rotated copy."
      }
    },
    {
      id: "step-2",
      title: "Cyclic C4 Channel Permutation",
      body: "In Step 1, you saw the red planar error spike whenever the bracket left its upright pose while the green group error stayed at zero. Now look closely at how the four lifted sheets on the right pull off that exact equivariance. Right now the bracket sits at a single quarter-turn ($90^\\circ$), with `Ch 1 (90°)` outlined in blue on the right panel.\n\nTurn the L-bracket into its upside-down half-turn orientation so the stack shifts by two full cyclic steps around the $C_4$ ring. Follow the blue positive and red negative edge stripes across the four heatmaps before and after the move, and confirm that every sheet rotates in place while wrapping cyclically by two channel slots with zero group error.",
      tryPrompt: "Rotate the L-bracket to its upside-down half-turn pose and track how the four lifted orientation channels shift cyclically by two slots.",
      presetPatch: { view: "c4", rotIdx: 1, irrepM: 1, steerTheta: 1.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Group Lift",
          title: "Cyclic Channel Shifts Across Orientations",
          body: "Step 1 showed that a `C4` lifting layer keeps equivariance error at zero while a planar CNN breaks. How does it store pose without discarding orientation like an invariant pooling layer? Lifting applies four rotated copies of the same base edge filter to fill four orientation sheets (`0°`, `90°`, `180°`, `270°`) on the right panel.\n\nWhen the input turns by one quarter-turn in space, two synchronized motions happen at once: every `7x7` sheet rotates by $90^\\circ$ in place, and the entire stack shifts cyclically by one channel slot (`Ch 0` to `Ch 1`, wrapping `Ch 3` back to `Ch 0`). Turning through a half-turn shifts every slot by two steps, giving downstream group-convolution layers an exact, lossless record of object pose.",
          callout: "Watch which channel slot gets highlighted in blue as the orientation sheets wrap around the 4-channel ring."
        }
      ],
      visibleControls: ["rotIdx"],
      visibleLayers: ["c4-channels"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just observed the regular representation of the cyclic group $C_4$ in action. Sharing one filter across all four quarter-turns binds spatial rotation directly to the orientation channel axis. Applying a half-turn adds two modulo four to every filter index, transforming a spatial flip into an exact spatial rotation plus a two-step wrap-around permutation of the four sheets.",
      takeaway: "C4 group convolutions convert discrete spatial rotations into exact spatial turns paired with cyclic channel permutations.",
      goal: {
        prompt: "Place the L-bracket in the upside-down half-turn orientation so the C4 orientation stack undergoes a two-step cyclic shift.",
        hint: "Move the Rotation Angle control one quarter-turn further past 90 degrees so the bracket points upside down and highlights Ch 2.",
        check: (sim: LabG1Sim) => sim.view === "c4" && sim.rotIdx === 2,
        progressText: (sim: LabG1Sim) => `Pose = ${sim.rotIdx * 90}° (cyclic shift = ${sim.rotIdx} steps)`
      },
      formalization: {
        label: "C4 Group Action",
        formula: "[g \\cdot f](x, h) = f(g^{-1} x, g^{-1} h)",
        citations: ["cohen2016group", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "In a C4-lifted feature map with four orientation channels (0°, 90°, 180°, 270°), you rotate the input image counterclockwise by 90 degrees. Where does the rotated content of the 270-degree channel move?",
        options: [
          "It vanishes because 270 + 90 exceeds the four-channel range.",
          "It wraps cyclically back into the 0-degree channel while rotating spatially by 90 degrees.",
          "It flips sign and stays permanently in the 270-degree channel.",
          "It averages evenly across all four channels so orientation is discarded."
        ],
        correctIndex: 1,
        hint: "Addition in the cyclic group C4 wraps around modulo 4 (so 3 + 1 becomes 0).",
        explanation: "A 90-degree rotation adds 1 modulo 4 to every orientation index, sending Ch 3 (270°) back to Ch 0 (0°) while rotating the spatial grid of each sheet by 90 degrees."
      }
    },
    {
      id: "step-3",
      title: "Continuous Steerable Harmonics (m=1)",
      body: "Now we leave discrete $90^\\circ$ turns behind and enter the **Steerable Irreps** view. On the left, the `15x15` heatmap currently shows **harmonic order** $m = 0$, a smooth circularly symmetric ring that looks identical no matter how you spin it. On the right, notice that its `2x2` irrep matrix $\\rho_0(\\theta)$ stays frozen at the identity matrix because an order-0 scalar carries zero directional information.\n\nSwitch the filter from an isotropic ring to a directional circular harmonic with distinct positive and negative angular lobes, and sweep the **Steering Angle** to watch the wave turn smoothly across continuous angles. Observe how the blue `2x2` matrix $\\rho_m(\\theta)$ on the right comes alive with cosine and sine entries that steer the filter algebraically.",
      tryPrompt: "Move from the isotropic ring to a directional circular harmonic and sweep the steering angle to watch the 2x2 irrep matrix rotate the filter smoothly.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 0, steerTheta: 0.6 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Harmonic Basis",
          title: "From Discrete Angles to Circular Harmonics",
          body: "Steps 1 and 2 handled $90^\\circ$ rotations cleanly on a pixel grid, yet robotic cameras and aerial drones rotate smoothly through every angle in the **continuous rotation group** $SO(2)$, where $\\theta \\in [0, 2\\pi)$ radians. Copying a filter at every real angle is impossible, and interpolating a small discrete stencil at arbitrary angles creates numerical blur.\n\nSteerable CNNs solve this by building filters in polar coordinates from a radial envelope times **circular harmonics** $\\psi_m$, which are angular Fourier waves of **harmonic order** $m$. Order $m = 0$ is an angle-free scalar ring, order $m = 1$ is a two-lobe dipole that repeats every full turn, and order $m = 2$ is a four-lobe cloverleaf. Next, you will activate a directional harmonic and watch its `2x2` irrep matrix rotate it continuously.",
          callout: "Unlike an order-0 scalar ring, higher-order harmonics carry orientation and transform via a 2x2 rotation matrix."
        }
      ],
      visibleControls: ["view", "irrepM", "steerTheta"],
      visibleLayers: ["steerable"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just activated a non-trivial irreducible representation of $SO(2)$. Because an order-0 harmonic has no angular oscillation, rotating coordinates leaves it invariant and freezes $\\rho_0(\\theta) = I$. Raising $m$ introduces angular cosine and sine waves whose phase shifts by $m\\theta$ under spatial rotation, so basic angle-addition identities turn any continuous rotation into an exact `2x2` matrix multiplication.",
      takeaway: "Steerable CNNs represent directional features using circular harmonics that rotate continuously via exact 2x2 irrep matrices.",
      goal: {
        prompt: "Activate a directional circular harmonic in Steerable Irreps view so the filter develops angular lobes and transforms nontrivially under rotation.",
        hint: "Order m = 0 produces an isotropic ring that ignores rotation; raise the Harmonic Order control to create a directional dipole or cloverleaf.",
        check: (sim: LabG1Sim) => sim.view === "steerable" && sim.irrepM >= 1,
        progressText: (sim: LabG1Sim) => `View: ${sim.view === "steerable" ? "Steerable" : "C4"}, Harmonic order m = ${sim.irrepM}`
      },
      formalization: {
        label: "SO(2) Irreducible Representation",
        formula: "\\rho_m(\\theta) = \\begin{pmatrix} \\cos(m\\theta) & -\\sin(m\\theta) \\\\ \\sin(m\\theta) & \\cos(m\\theta) \\end{pmatrix}",
        citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does an order m = 0 circular harmonic stay unchanged as you sweep the steering angle, whereas an order m = 1 harmonic rotates smoothly?",
        options: [
          "Order m = 0 multiplies the angle by zero, leaving a rotationally invariant scalar ring with identity irrep matrix.",
          "Order m = 0 filters are disabled on 15x15 pixel grids to save memory.",
          "Order m = 1 uses discrete C4 channel permutation rather than a 2x2 matrix.",
          "Steering angle only affects the radial envelope when m is nonzero."
        ],
        correctIndex: 0,
        hint: "Plug m = 0 into cos(m*theta) and sin(m*theta) inside the 2x2 irrep matrix.",
        explanation: "When $m = 0$, $\\cos(0) = 1$ and $\\sin(0) = 0$ for every $\\theta$, so the filter is radially symmetric and invariant. For $m = 1$, $\\rho_1(\\theta)$ rotates the cosine and sine dipole components smoothly by angle $\\theta$."
      }
    },
    {
      id: "step-4",
      title: "Higher-Order Steering and Zero Error",
      body: "In Step 3, you moved from an invariant ring to a directional harmonic. Now the left panel shows **harmonic order** $m = 2$, a four-lobe quadrupole cloverleaf that repeats after every $180^\\circ$ half-turn. Notice how its `2x2` irrep matrix $\\rho_2(\\theta)$ spins at double angular frequency $2\\theta$: every physical turn of the object rotates the feature vector twice as far inside its two-channel subspace.\n\nKeep this four-lobe quadrupole harmonic active and steer it far enough past a quarter-turn (roughly $\\pi/2 \\approx 1.57$ rad) that the double-speed irrep phase sweeps past a full half-turn. Watch the green **Steer Error** readout on the right to verify that algebraic matrix steering matches direct coordinate rotation to machine floating-point precision.",
      tryPrompt: "Keep the four-lobe quadrupole harmonic active and steer it past a quarter-turn so its double-speed irrep phase sweeps beyond a half-turn with near-zero error.",
      presetPatch: { view: "steerable", rotIdx: 1, irrepM: 2, steerTheta: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Exact Equivariance",
          title: "Verifying Continuous Steerable Equivariance",
          body: "Why do steerable filters avoid resampling blur even at awkward angles like $37^\\circ$ or $1.50$ radians? Instead of rotating a pixel stencil on a square grid for each new orientation, the network evaluates just two fixed basis filters (the cosine and sine harmonics) once and mixes their outputs algebraically with the `2x2` **irrep matrix** $\\rho_m(\\theta)$.\n\nBecause $\\cos(m(\\phi - \\theta)) = \\cos(m\\theta)\\cos(m\\phi) + \\sin(m\\theta)\\sin(m\\phi)$ is an exact trigonometric identity, that linear combination reproduces the directly rotated continuous field at every pixel. On the right panel, green **Steer Error** measures the largest pixelwise discrepancy between the two methods, verifying exact $SO(2)$ equivariance to machine epsilon.",
          callout: "Check that algebraic irrep steering matches direct continuous coordinate rotation to near machine precision."
        }
      ],
      visibleControls: ["irrepM", "steerTheta"],
      visibleLayers: ["steerable-error"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just verified exact higher-order steerability for $SO(2)$. Setting harmonic frequency to $m = 2$ doubles the rotational speed of the feature pair so $\\rho_2(\\theta)$ sweeps through angle $2\\theta$ (crossing $\\pi$ once $\\theta$ passes $\\pi/2$). Because the cosine and sine harmonics span a closed two-dimensional invariant subspace, multiplying by $\\rho_2(\\theta)$ reproduces the rotated continuous kernel with floating-point accuracy near $10^{-16}$.",
      takeaway: "Steerable filter banks achieve exact continuous rotation equivariance across arbitrary angles with zero resampling blur.",
      goal: {
        prompt: "With the four-lobe quadrupole harmonic active, steer past a quarter-turn so the double-speed irrep matrix sweeps beyond a half-turn at machine precision.",
        hint: "Keep Harmonic Order on the four-lobe quadrupole (m = 2) and sweep the Steering Angle control past roughly 1.5 radians (near a quarter-turn).",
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
        question: "A robotic vision head rotates a quadrupole (m = 2) steerable feature by 90 degrees (pi/2 radians). How much does its 2D feature vector rotate inside the irrep subspace?",
        options: [
          "By 45 degrees, because higher frequencies divide the rotation angle in half.",
          "By 180 degrees (pi radians), flipping the feature vector to its negative via the 2*theta irrep phase.",
          "By 90 degrees, because every harmonic order rotates at the exact same angular speed.",
          "By 0 degrees, because a four-lobe filter is completely invariant to every angle."
        ],
        correctIndex: 1,
        hint: "Multiply the physical rotation angle by the harmonic order m = 2 inside rho_m(theta).",
        explanation: "An order-$m$ irrep matrix rotates features by $m\\theta$. For $m = 2$ and $\\theta = 90^\\circ$, the feature vector turns by $2 \\times 90^\\circ = 180^\\circ$, matching the half-turn symmetry of the four-lobe cloverleaf."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Equivariance vs Invariance for Grasping",
      kicker: "Symmetry Design",
      question: "A warehouse robot must both recognize an asymmetric bracket and orient its parallel-jaw gripper to pick it up at any 90-degree angle. Why is rotation equivariance better than early rotation invariance in the feature backbone?",
      options: [
        "Rotation invariance cannot be computed on discrete pixel grids.",
        "Rotation equivariance turns the feature map along with the bracket so downstream layers still know its pose, whereas invariance discards orientation.",
        "Planar CNNs are already rotation equivariant without changing their architecture.",
        "Rotation equivariance eliminates the need for any convolution weights."
      ],
      correctIndex: 1,
      hint: "Ask what geometric information a gripper loses if an early layer collapses all orientations into one identical number.",
      explanation: "Equivariance preserves pose by rotating outputs covariantly with inputs, allowing grasp heads to predict oriented jaws. Early invariance discards orientation information that manipulation tasks require."
    },
    {
      id: "quiz-2",
      title: "Role of C4 Lifting Convolutions",
      kicker: "Group Convolutions",
      question: "How does a C4 lifting convolution turn a standard 2D planar image into a group-equivariant feature representation without learning four independent filters?",
      options: [
        "It crops the image into four quadrants and discards three of them.",
        "It averages the image across four random Gaussian blurs to erase edges.",
        "It convolves the image with four 90-degree rotated copies of one shared filter, creating four linked orientation sheets.",
        "It replaces all convolution kernels with a single global fully connected layer."
      ],
      correctIndex: 2,
      hint: "Recall how weight sharing across the four elements of C4 populates Ch 0 through Ch 3 on the right panel.",
      explanation: "Lifting shares one base kernel across the four quarter-turn rotations of $C_4$, mapping a planar signal onto four coupled orientation channels while keeping parameter count compact."
    },
    {
      id: "quiz-3",
      title: "Cyclic Channel Permutation Under Rotation",
      kicker: "C4 Group Action",
      question: "An input L-bracket is rotated by 180 degrees (two quarter-turns) before entering a C4 lifting layer. How does the resulting 4-channel stack relate to the upright feature stack?",
      options: [
        "Each orientation sheet rotates spatially by 180 degrees AND shifts cyclically by two channel slots (Ch 0 swaps with Ch 2, Ch 1 with Ch 3).",
        "Each orientation sheet stays spatially fixed while only its pixel intensities double.",
        "The four channels collapse into one scalar average with zero spatial layout.",
        "All positive blue responses swap randomly into negative red responses."
      ],
      correctIndex: 0,
      hint: "Track both the spatial rotation inside each 7x7 map and the modulo-4 shift along the orientation channel index.",
      explanation: "Under $g \\in C_4$, group equivariance acts simultaneously on space and on the orientation axis: a $180^\\circ$ turn rotates every sheet by $180^\\circ$ and shifts channel indices by $+2 \\pmod 4$."
    },
    {
      id: "quiz-4",
      title: "Avoiding Grid Blur With Continuous Harmonics",
      kicker: "Steerable CNNs",
      question: "Why do steerable CNNs expand filters using radial profiles times circular harmonics instead of storing rotated copies of a discrete 3x3 pixel grid at every angle?",
      options: [
        "Because discrete pixel grids cannot represent 90-degree rotations accurately.",
        "Because circular harmonics remove all nonlinearities from deep networks.",
        "Because steerable networks only accept 1D audio signals rather than 2D images.",
        "Because continuous rotations SO(2) have infinitely many angles and rotating pixel grids causes resampling blur, whereas harmonic pairs steer algebraically with zero error."
      ],
      correctIndex: 3,
      hint: "Compare storing infinitely many resampled pixel stencils against combining two analytic basis filters with a 2x2 matrix.",
      explanation: "Circular harmonics $\\exp(i m \\phi)$ form a closed continuous basis under $SO(2)$, letting any angle be synthesized cleanly by a `2x2` matrix multiplication on two fixed cosine/sine basis responses with no resampling blur."
    },
    {
      id: "quiz-5",
      title: "Higher-Order Irrep Phase Speed",
      kicker: "Irreps",
      question: "Suppose a steerable layer stores an order m = 2 quadrupole feature vector (cosine and sine channels) and the camera rotates by angle $\\theta$. Which transformation governs the feature vector?",
      options: [
        "The identity matrix, because m = 2 features are strictly scalar invariants.",
        "The 2x2 orthogonal irrep matrix $\\rho_2(\\theta)$, which rotates the 2D feature vector by double angle $2\\theta$.",
        "A spatial translation matrix shifting every pixel by $2\\theta$ columns.",
        "A diagonal scaling matrix multiplying both channels by $\\theta^2$."
      ],
      correctIndex: 1,
      hint: "Check how the harmonic order m enters the trigonometric arguments of the 2x2 irrep matrix.",
      explanation: "An order-$m$ circular harmonic oscillates $m$ times per full turn, so rotating space by $\\theta$ shifts its phase by $m\\theta$, corresponding to multiplication by the orthogonal irrep matrix $\\rho_m(\\theta)$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Formal Equivariance vs Invariance on Feature Spaces",
      category: "theory",
      markdown: "A mapping $\\Phi$ between feature spaces is **equivariant** under a symmetry group $G$ if transforming the input by $g \\in G$ before applying $\\Phi$ equals applying $\\Phi$ first and then transforming the output via a group representation $T'_g$: $\\Phi(T_g x) = T'_g \\Phi(x)$. **Invariance** is the special case where $T'_g = I$ (the trivial representation). Standard planar CNNs are equivariant to translations $(\\mathbb{Z}^2, +)$ because weight sharing slides the same kernel everywhere, yet they fail rotational equivariance because a rigid stencil does not rotate with $g \\in C_4$.",
      formula: "\\Phi(T_g x) = T'_g \\Phi(x) \\quad \\text{(equivariance)}, \\qquad \\Phi(T_g x) = \\Phi(x) \\quad \\text{(invariance)}",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Group Lifting Convolutions on Semidirect Products",
      category: "architecture",
      markdown: "Combining discrete translations $\\mathbb{Z}^2$ with quarter-turn rotations $C_4$ forms the wallpaper symmetry group $p4 = \\mathbb{Z}^2 \\rtimes C_4$. The first layer of a Group-Equivariant CNN performs a **lifting correlation** that maps a planar signal $f: \\mathbb{Z}^2 \\to \\mathbb{R}^K$ to a function on $p4$ by correlating $f$ with transformed copies $\\psi(g^{-1}x)$ for every $g = (t, r) \\in p4$. Because the four rotated kernels share identical underlying parameters, lifting increases representational symmetry without quadrupling learnable weights.",
      formula: "[f \\star \\psi](t, r) = \\sum_{x \\in \\mathbb{Z}^2} \\sum_{k=1}^K f_k(x)\\, \\psi_k\\!\\left(r^{-1}(x - t)\\right)",
      citations: ["cohen2016group"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Regular Representation and Group-to-Group Layers",
      category: "theory",
      markdown: "After lifting, every hidden activation lives on $\\mathbb{Z}^2 \\times C_4$ and transforms under the **regular representation**: a rotation $r \\in C_4$ rotates each spatial slice and cyclically permutes the four orientation channels. Subsequent group-convolution layers correlate over both space and $C_4$ using `4`-channel kernels rotated and shifted together. Crucially, pointwise activations like ReLU commute with channel permutations, so deep stacks preserve exact $p4$ equivariance end to end, and a final max-pool over $C_4$ yields an invariant descriptor when needed.",
      formula: "[f \\star \\psi](g) = \\sum_{h \\in p4} f(h)\\, \\psi(g^{-1} h), \\qquad [L_u f](h) = f(u^{-1} h)",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Steerability Constraint and Fourier Decomposition on SO(2)",
      category: "theory",
      markdown: "Weiler and Cesa (2019) proved that a continuous `2D` convolution kernel $K: \\mathbb{R}^2 \\to \\mathbb{R}^{c_{\\text{out}} \\times c_{\\text{in}}}$ maps $\\rho_{\\text{in}}$-fields to $\\rho_{\\text{out}}$-fields equivariantly under $SO(2)$ if and only if it satisfies the linear **steerability constraint** $K(gx) = \\rho_{\\text{out}}(g) K(x) \\rho_{\\text{in}}(g^{-1})$. Because every compact representation of $SO(2)$ splits into `1D` trivial ($m = 0$) and `2D` circular-harmonic irreps ($m \\ge 1$), the solution space of valid kernels reduces cleanly to radial basis functions times circular harmonics $\\cos(m\\phi)$ and $\\sin(m\\phi)$.",
      formula: "K(R_\\theta x) = \\rho_{\\text{out}}(\\theta)\\, K(x)\\, \\rho_{\\text{in}}(-\\theta)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "From Circular Harmonics to 3D Spherical Harmonics on SO(3)",
      category: "architecture",
      markdown: "In `3D` robotics and atomistic force fields, the rotation group $SO(3)$ is non-abelian (rotations about different axes do not commute), so its irreducible representations have dimension $2\\ell + 1$ for angular degree $\\ell = 0, 1, 2, \\dots$, given by the **Wigner D-matrices** $D^{(\\ell)}(R)$. Replacing `2D` circular harmonics with **spherical harmonics** $Y_\\ell^m(\\hat{r})$ and combining features via Clebsch-Gordan tensor products lets architectures like SE(3)-Transformers and NequIP achieve exact `3D` rotational equivariance on irregular point clouds.",
      formula: "Y_\\ell(R^{-1} \\hat{r}) = D^{(\\ell)}(R)\\, Y_\\ell(\\hat{r}), \\qquad \\dim(D^{(\\ell)}) = 2\\ell + 1",
      citations: ["weiler2019e2cnn", "sola2017"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Quantifying Planar vs Group Equivariance Discrepancy",
      category: "systems",
      markdown: "To measure equivariance numerically on the `9x9` L-bracket, the simulator compares two paths through the commutative diagram: filtering the rotated input $\\Phi(R_g I)$ versus rotating the filtered upright input $R_g \\Phi(I)$, normalized by the $L_2$ norm of the expected map. On the Sobel-like `3x3` edge stencil, a $90^\\circ$ turn yields a normalized planar error of `1.280` and a $180^\\circ$ turn yields `2.000` (exact sign inversion on an antisymmetric stencil). By contrast, comparing $C_4$-lifted channels after the cyclic shift yields exact zero discrepancy.",
      formula: "\\varepsilon_{\\text{equiv}}(g) = \\frac{\\| \\Phi(T_g I) - T'_g \\Phi(I) \\|_2}{\\| T'_g \\Phi(I) \\|_2}",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why C4 Lifting Preserves Pose Without Data Augmentation",
      category: "systems",
      markdown: "Standard CNNs trained with `90°` data augmentation must dedicate separate filters to horizontal, vertical, and inverted versions of every motif, multiplying sample complexity and still leaving small equivariance gaps between copies. A $C_4$ lifting layer bakes the symmetry directly into weight tying: during backpropagation, gradients from all four rotated kernel instances are rotated back to $0^\\circ$ and summed into a single shared parameter tensor, giving `4x` statistical efficiency per filter.",
      formula: "\\frac{\\partial \\mathcal{L}}{\\partial W_0} = \\sum_{r \\in C_4} R_r^{-1} \\frac{\\partial \\mathcal{L}}{\\partial (R_r W_0)}",
      citations: ["cohen2016group"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Induced Group Action and Semidirect Composition",
      category: "theory",
      markdown: "In `step-2`, rotating the input by $180^\\circ$ shifts orientation index $c$ according to `srcIdx = (c - rotIdx + 4) % 4` while rotating each `7x7` spatial map by $180^\\circ$. Notice the minus sign (`c - rotIdx`): the inverse group element $g^{-1}$ appears because shifting a function's argument forward ($x \\mapsto g^{-1}x$) moves its graph forward by $g$. Checking `groupRotChannels[c] === rot90(groupBaseChannels[(c - k + 4) % 4], k)` verifies the induced regular action across all four sheets.",
      formula: "[L_r F](x, c) = F\\!\\left(R_r^{-1} x,\\; (c - r) \\bmod 4\\right)",
      citations: ["cohen2016group", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Why Naive Pixel-Grid Rotation Introduces Resampling Aliasing",
      category: "systems",
      markdown: "Rotating a small `3x3` or `5x5` discrete filter by an off-axis angle such as $37^\\circ$ requires bilinear or bicubic interpolation onto integer pixel coordinates. That resampling attenuates high spatial frequencies differently at $45^\\circ$ versus $0^\\circ$, breaking exact equivariance and adding orientation-dependent blur. Evaluating analytic circular-harmonic basis functions directly on the pixel sampling lattice guarantees that the continuous underlying kernel rotates smoothly without repeated grid interpolation.",
      formula: "\\psi_m^{\\cos}(r,\\phi) = R(r)\\cos(m\\phi), \\qquad \\psi_m^{\\sin}(r,\\phi) = R(r)\\sin(m\\phi)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Irreducible Representations and Schur's Lemma on SO(2)",
      category: "theory",
      markdown: "An **irreducible representation (irrep)** is a group action on a vector space that cannot be broken into smaller invariant subspaces over the reals. For $SO(2)$, every real irrep is either `1D` trivial ($m = 0$, scalar fields) or `2D` orthogonal ($m \\ge 1$, rotating by $m\\theta$). By **Schur's lemma**, any equivariant linear map between two distinct irreps $m \\neq m'$ must be identically zero, which block-diagonalizes steerable layers and slashes parameter count compared to unconstrained convolutions.",
      formula: "\\rho_m(\\theta)\\, W = W\\, \\rho_{m'}(\\theta) \\;\\forall \\theta \\implies W = 0 \\text{ whenever } m \\neq m'",
      citations: ["weiler2019e2cnn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Exact Algebraic Steering via Angle-Addition Identities",
      category: "theory",
      markdown: "Because the radial envelope $R(r) = r^m \\exp(-r^2/1.2)$ depends solely on radius $r = \\sqrt{x^2 + y^2}$, rotating coordinates by $-\\theta$ leaves $R(r)$ untouched and shifts only the polar angle $\\phi \\mapsto \\phi - \\theta$. Applying the cosine difference identity gives $\\psi_m^{\\cos}(R_{-\\theta} x) = \\cos(m\\theta)\\psi_m^{\\cos}(x) + \\sin(m\\theta)\\psi_m^{\\sin}(x)$. Consequently, convolving an image with just two fixed basis kernels suffices to synthesize the filter response at every angle $\\theta \\in [0, 2\\pi)$.",
      formula: "\\psi_m^{\\cos}(R_{-\\theta} x) = \\cos(m\\theta)\\,\\psi_m^{\\cos}(x) + \\sin(m\\theta)\\,\\psi_m^{\\sin}(x)",
      citations: ["weiler2019e2cnn"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Bandwidth Limits, Aliasing, and Norm Nonlinearities",
      category: "systems",
      markdown: "While analytic steering of $m = 2$ holds to machine epsilon ($\\sim 10^{-16}$) on the sampled grid, practical steerable CNNs must cap maximum harmonic order $m_{\\max}$ according to kernel radius to respect the **Nyquist sampling limit** on discrete pixels. Furthermore, standard elementwise ReLU would break $SO(2)$ equivariance on `2D` irrep fibers because it privileges coordinate axes; steerable networks instead apply **norm nonlinearities** $\\sigma(\\|v\\|)\\, v / \\|v\\|$ or gated nonlinearities driven by invariant $m = 0$ scalar channels.",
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
