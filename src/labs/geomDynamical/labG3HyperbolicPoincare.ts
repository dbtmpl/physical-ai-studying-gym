import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeHyperbolicPoincare } from "../../sim/geomDynamicalCore";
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

export interface LabG3Sim {
  view: "geodesic" | "tree";
  curvatureK: number;
  p1x: number;
  p1y: number;
  treeSpread: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "geodesic",
  curvatureK: -1.0,
  p1x: 0.45,
  p1y: 0.35,
  treeSpread: 0.85
};

function toSimParams(params: LabParams): LabG3Sim {
  const viewRaw = String(params.view ?? "geodesic");
  const view: "geodesic" | "tree" = viewRaw === "tree" ? "tree" : "geodesic";
  const curvatureK = clamp(Number(params.curvatureK ?? -1.0), -3.5, -0.05);
  const p1x = clamp(Number(params.p1x ?? 0.45), -0.8, 0.8);
  const p1y = clamp(Number(params.p1y ?? 0.35), -0.8, 0.8);
  const treeSpread = clamp(Number(params.treeSpread ?? 0.85), 0.4, 1.2);
  const lastParamsKey = `${view}|${curvatureK.toFixed(3)}|${p1x.toFixed(3)}|${p1y.toFixed(3)}|${treeSpread.toFixed(3)}`;
  return { view, curvatureK, p1x, p1y, treeSpread, lastParamsKey };
}

function syncSimWithParams(sim: LabG3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabG3Inspector: React.FC<LabInspectorProps<LabG3Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "geodesic", label: "Geodesic View" },
        { key: "tree", label: "Hierarchy Tree" }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Curvature K: ${p.curvatureK.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: -3.5,
        max: -0.05,
        step: 0.05,
        value: p.curvatureK,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("curvatureK", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Point p1 X: ${p.p1x.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: -0.8,
        max: 0.8,
        step: 0.05,
        value: p.p1x,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("p1x", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Point p1 Y: ${p.p1y.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: -0.8,
        max: 0.8,
        step: 0.05,
        value: p.p1y,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("p1y", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Tree Spread: ${p.treeSpread.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.4,
        max: 1.2,
        step: 0.05,
        value: p.treeSpread,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("treeSpread", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labG3HyperbolicPoincare: LabDefinition<LabG3Sim> = {
  slug: "hyperbolic-poincare-lorentz-hierarchies",
  code: "G.3",
  pillarId: "geom_dynamical",
  title: "Hyperbolic Geometry, Poincare Ball & Lorentz Hierarchy Embeddings",
  shortTitle: "Hyperbolic Poincare & Lorentz",
  subtitle: "Constant negative curvature, orthogonal Poincare geodesics, Lorentz hyperboloid sheet, and low-distortion tree embeddings.",
  tags: ["ML Theory", "LLMs & FMs", "2026 Frontier"],
  previewKind: "hyperbolic-poincare",
  controlsSummary: "Switch between geodesic and hierarchy tree views, sweep negative curvature K, drag points p1 and p2 across the disk.",
  landmarkPapers: ["nickel2017poincare", "snoek2026uvafomo"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabG3Sim => toSimParams(params),
  resetSim: (sim: LabG3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "flat-limit",
      label: "Flat Limit",
      description: "Near-zero negative curvature where hyperbolic geometry approaches Euclidean flat space.",
      params: { view: "geodesic", curvatureK: -0.05, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "curved-poincare",
      label: "Curved Poincare",
      description: "Strong negative curvature bending geodesics sharply toward the disk boundary.",
      params: { view: "geodesic", curvatureK: -1.5, p1x: 0.55, p1y: 0.45, treeSpread: 0.85 }
    },
    {
      id: "tree-hierarchy",
      label: "Tree Hierarchy",
      description: "Binary tree hierarchy embedded in the Poincare disk with minimal metric distortion.",
      params: { view: "tree", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "steep-tree",
      label: "Steep Tree",
      description: "High curvature tree embedding packing exponential leaf volume near the boundary ring.",
      params: { view: "tree", curvatureK: -2.5, p1x: 0.45, p1y: 0.35, treeSpread: 1.0 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Geodesic", value: "geodesic" },
        { label: "Tree Hierarchy", value: "tree" }
      ]
    },
    {
      kind: "slider",
      key: "curvatureK",
      label: "Curvature K",
      min: -3.5,
      max: -0.05,
      step: 0.05
    },
    {
      kind: "slider",
      key: "p1x",
      label: "Point p1 X",
      min: -0.8,
      max: 0.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "geodesic") === "geodesic"
    },
    {
      kind: "slider",
      key: "p1y",
      label: "Point p1 Y",
      min: -0.8,
      max: 0.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "geodesic") === "geodesic"
    },
    {
      kind: "slider",
      key: "treeSpread",
      label: "Tree Spread",
      min: 0.4,
      max: 1.2,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "tree") === "tree"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Exponential Growth",
      title: "Why Hierarchies Break Euclidean Space",
      body: "Euclidean spaces grow volume polynomially with radius $r^d$, whereas trees and taxonomic hierarchies expand exponentially with depth $b^d$. Trying to embed trees into Euclidean space forces severe metric distortion, crowding nodes near the origin or outer bounds.",
      callout: "Trees require exponential volume growth that flat Euclidean geometry cannot provide.",
      presetPatch: { view: "tree", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-2",
      kicker: "Poincare Disk",
      title: "Constant Negative Curvature",
      body: "Hyperbolic space possesses a constant negative curvature $K = -c < 0$. The Poincare disk model confines this infinite geometry inside a finite unit disk $|x| < 1$, where distance grows exponentially as points approach the circular boundary ring.",
      callout: "The unit disk compresses an infinite hyperbolic universe into a finite visual boundary.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.55, p1y: 0.45, treeSpread: 0.85 }
    },
    {
      id: "intro-3",
      kicker: "Orthogonal Geodesics",
      title: "Circular Arcs and Mobius Addition",
      body: "Shortest paths (geodesics) between points in the Poincare disk are circular arcs that intersect the unit boundary orthogonally at 90 degrees. Mobius vector addition translates these non-Euclidean movements smoothly across the manifold.",
      callout: "Geodesics in hyperbolic space curve away from straight Euclidean chords.",
      presetPatch: { view: "geodesic", curvatureK: -1.0, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 }
    },
    {
      id: "intro-4",
      kicker: "Lorentz Sheet",
      title: "The Hyperboloid Model and Minkowski Space",
      body: "The Lorentz (hyperboloid) model embeds hyperbolic space as the upper sheet of a two-sheet hyperboloid in Minkowski space with metric $-x_0^2 + c(x_1^2 + x_2^2) = -1$. Linear transformations on this sheet preserve hyperbolic inner products.",
      callout: "Minkowski spacetime inner products naturally describe hyperbolic manifolds.",
      presetPatch: { view: "geodesic", curvatureK: -2.0, p1x: 0.3, p1y: 0.3, treeSpread: 0.85 }
    },
    {
      id: "intro-5",
      kicker: "Graph Representations",
      title: "Connecting Graph Embeddings to GNNs",
      body: "Low-distortion hierarchical embeddings in hyperbolic space solve oversmoothing bottlenecks in graph neural networks, serving as foundational latent representations explored further in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing).",
      callout: "Hyperbolic latent spaces prevent structural collapse in deep graph architectures.",
      presetPatch: { view: "tree", curvatureK: -1.5, p1x: 0.45, p1y: 0.35, treeSpread: 0.95 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Bending Geodesics via Negative Curvature",
      body: "In the left panel, the purple curve traces the orthogonal Poincare geodesic between draggable point p1 and the fixed origin p2, while the dashed gray line shows the Euclidean straight chord. Steepen curvature to K <= -1.2 to bend the geodesic sharply toward the center.",
      tryPrompt: "Steepen curvature K to -1.2 or lower in Geodesic view.",
      presetPatch: { view: "geodesic", curvatureK: -0.05, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      visibleControls: ["curvatureK", "p1x", "p1y"],
      visibleLayers: ["geodesic"],
      focusHandles: ["p1-handle"],
      whyExplanation: "As negative curvature K becomes more negative, the hyperbolic metric tensor scales up near the boundary, forcing shortest paths into bowed circular arcs.",
      takeaway: "Stronger negative curvature increases geodesic bending relative to Euclidean chords.",
      goal: {
        prompt: "Steepen curvature K to -1.2 or lower in Geodesic view.",
        check: (sim: LabG3Sim) => sim.view === "geodesic" && sim.curvatureK <= -1.2,
        progressText: (sim: LabG3Sim) => `K = ${sim.curvatureK.toFixed(2)} (target <= -1.2)`
      },
      formalization: {
        label: "Poincare Metric Tensor",
        formula: "ds^2 = \\frac{4}{(1 - |x|^2)^2} (dx_1^2 + dx_2^2)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "What shape do shortest paths (geodesics) take in the Poincare disk model?",
        options: [
          "Straight Euclidean line segments",
          "Circular arcs intersecting the unit boundary orthogonally",
          "Concentric circles around the origin",
          "Parabolic curves pointing outwards"
        ],
        correctIndex: 1,
        explanation: "Poincare disk geodesics are Euclidean circle arcs whose endpoints meet the boundary circle at 90-degree right angles."
      }
    },
    {
      id: "step-2",
      title: "Hyperbolic Distance Explosion Near Boundary",
      body: "Drag point p1 further toward the disk boundary (Math.hypot(p1x, p1y) >= 0.65). Notice how the hyperbolic distance bar on the right panel shoots up drastically compared to the linear Euclidean distance, illustrating the vast volume expansion near infinity.",
      tryPrompt: "Move point p1 outward so its radial distance from origin exceeds 0.65.",
      presetPatch: { view: "geodesic", curvatureK: -1.5, p1x: 0.25, p1y: 0.2, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Distance Metric",
          title: "Stretching Space Near the Boundary",
          body: "The conformal factor $2 / (1 - |x|^2)$ diverges as $|x| \\to 1$, making distances near the edge astronomically larger than they appear visually.",
          callout: "Watch the Hyperbolic Distance readout expand rapidly."
        }
      ],
      visibleControls: ["p1x", "p1y", "curvatureK"],
      visibleLayers: ["distance"],
      focusHandles: ["p1-handle"],
      whyExplanation: "Integrating the conformal metric tensor along radial paths yields an inverse logarithmic divergence, causing hyperbolic distance to approach infinity at the boundary ring.",
      takeaway: "Hyperbolic distance grows exponentially as points approach the unit disk boundary.",
      goal: {
        prompt: "Move point p1 outward so radial distance >= 0.65.",
        check: (sim: LabG3Sim) => sim.view === "geodesic" && Math.hypot(sim.p1x, sim.p1y) >= 0.65,
        progressText: (sim: LabG3Sim) => `r = ${Math.hypot(sim.p1x, sim.p1y).toFixed(2)} (target >= 0.65)`
      },
      formalization: {
        label: "Poincare Distance Formula",
        formula: "d(u, v) = \\frac{2}{\\sqrt{|c|}} \\operatorname{artanh}(\\sqrt{|c|} ||-u \\oplus v||)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "What happens to the calculated hyperbolic distance between two points as they approach the disk boundary?",
        options: [
          "It approaches zero",
          "It remains constant regardless of position",
          "It explodes toward infinity logarithmically",
          "It becomes negative"
        ],
        correctIndex: 2,
        explanation: "Due to the conformal factor divergence, hyperbolic distance diverges to infinity as points near the boundary $|x| \\to 1$."
      }
    },
    {
      id: "step-3",
      title: "Low-Distortion Tree Hierarchy Embeddings",
      body: "Switch to Tree Hierarchy view. A 15-node binary tree is embedded in the Poincare disk. Steepening curvature K <= -1.0 compresses metric distortion, making hyperbolic tree distance closely match graph path distance compared to Euclidean distortion.",
      tryPrompt: "Switch to Tree view and steepen curvature K to -1.0 or lower.",
      presetPatch: { view: "tree", curvatureK: -0.1, p1x: 0.45, p1y: 0.35, treeSpread: 0.85 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Tree Distortion",
          title: "Embedding Trees Without Distortion",
          body: "Hyperbolic spaces can embed large trees with arbitrarily low distortion, whereas Euclidean embeddings suffer from severe crowding.",
          callout: "Compare the hyperbolic vs Euclidean distortion bars on the right panel."
        }
      ],
      visibleControls: ["view", "curvatureK", "treeSpread"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "Negative curvature provides exponential room for child nodes at each tree depth, eliminating the congestion that plagues Euclidean tree layouts.",
      takeaway: "Hyperbolic embeddings capture hierarchical tree structures with near-zero metric distortion.",
      goal: {
        prompt: "Switch to Tree view and set curvature K <= -1.0.",
        check: (sim: LabG3Sim) => sim.view === "tree" && sim.curvatureK <= -1.0,
        progressText: (sim: LabG3Sim) => `view=${sim.view}, K=${sim.curvatureK.toFixed(2)} (target <= -1.0)`
      },
      formalization: {
        label: "Tree Distortion Metric",
        formula: "\\epsilon = \\frac{1}{|P|} \\sum_{(u,v)} \\left| \\frac{d_{\\text{hyp}}(u,v)}{d_{\\text{tree}}(u,v)} - 1 \\right|",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Why does hyperbolic geometry achieve lower distortion for hierarchical trees than Euclidean space?",
        options: [
          "Hyperbolic space has fewer dimensions",
          "Hyperbolic volume grows exponentially with radius, matching tree node expansion",
          "Euclidean space prohibits tree structures entirely",
          "Distortion is always zero in any metric space"
        ],
        correctIndex: 1,
        explanation: "Exponential volume growth in hyperbolic space matches the exponential fan-out of binary trees, avoiding crowding."
      }
    },
    {
      id: "step-4",
      title: "Leaf Crowding and Tree Spread",
      body: "In Tree view with curvature K <= -1.2, raise treeSpread >= 0.95 to inspect leaf crowding near the boundary ring. Notice how leaf nodes pack tightly along the outer perimeter while root and parent nodes stay comfortably near the center.",
      tryPrompt: "Raise Tree Spread to 0.95 or higher in Tree view.",
      presetPatch: { view: "tree", curvatureK: -1.2, p1x: 0.45, p1y: 0.35, treeSpread: 0.6 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Perimeter Packing",
          title: "Leaf Nodes at the Boundary",
          body: "As tree spread increases, leaf nodes are pushed closer to the unit circle where exponential volume allows deep branches to coexist without colliding.",
          callout: "Observe the outer boundary density of leaf nodes."
        }
      ],
      visibleControls: ["treeSpread", "curvatureK"],
      visibleLayers: ["tree"],
      focusHandles: [],
      whyExplanation: "Higher tree spread scales radial coordinates outward, forcing descendant leaves into the high-capacity boundary zone of the Poincare disk.",
      takeaway: "Deep tree leaves naturally congregate near the Poincare boundary ring.",
      goal: {
        prompt: "Raise Tree Spread to 0.95 or higher in Tree view.",
        check: (sim: LabG3Sim) => sim.view === "tree" && sim.treeSpread >= 0.95,
        progressText: (sim: LabG3Sim) => `treeSpread = ${sim.treeSpread.toFixed(2)} (target >= 0.95)`
      },
      formalization: {
        label: "Radial Leaf Scaling",
        formula: "r_{\\text{leaf}} = \\tanh\\left( \\frac{\\text{spread} \\cdot \\text{depth}}{2} \\right)",
        citations: ["nickel2017poincare", "snoek2026uvafomo"]
      },
      microCheck: {
        question: "Where do leaf nodes of deep hierarchies tend to accumulate in Poincare disk embeddings?",
        options: [
          "In a tight cluster at the exact center origin",
          "Along the outer circular boundary ring",
          "Randomly scattered outside the unit disk",
          "Along the vertical axis only"
        ],
        correctIndex: 1,
        explanation: "Because volume expands exponentially toward the edge, leaf nodes naturally occupy the outer boundary region."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Curvature Sign",
      kicker: "Fundamentals",
      question: "What characterizes the Gaussian curvature $K$ of hyperbolic space?",
      options: [
        "Constant positive curvature ($K > 0$)",
        "Zero flat curvature ($K = 0$)",
        "Constant negative curvature ($K < 0$)",
        "Variable curvature that changes sign randomly"
      ],
      correctIndex: 2,
      hint: "Hyperbolic space is the model space for constant negative curvature.",
      explanation: "Hyperbolic space is defined by a constant negative sectional curvature $K = -c < 0$."
    },
    {
      id: "quiz-2",
      title: "Boundary Geodesics",
      kicker: "Geometry",
      question: "How do geodesics in the Poincare disk model intersect the unit boundary circle?",
      options: [
        "At zero degrees (tangent)",
        "At 90 degrees (orthogonal / right angles)",
        "They never touch the boundary",
        "At 45 degrees"
      ],
      correctIndex: 1,
      hint: "Think about orthogonal circles meeting at the conformal boundary.",
      explanation: "Poincare disk geodesics are circular arcs that meet the boundary circle perpendicularly at right angles."
    },
    {
      id: "quiz-3",
      title: "Lorentz Hyperboloid",
      kicker: "Models",
      question: "Which Minkowski spacetime constraint defines the upper hyperboloid sheet model?",
      options: [
        "$x_0^2 + x_1^2 + x_2^2 = 1$",
        "$-x_0^2 + c(x_1^2 + x_2^2) = -1$ with $x_0 > 0$",
        "$x_0^2 - x_1^2 - x_2^2 = 0$",
        "$x_0 + x_1 + x_2 = 1$"
      ],
      correctIndex: 1,
      hint: "Look at the Minkowski quadratic form signature $(-, +, +)$.",
      explanation: "The hyperboloid model resides on the upper sheet ($x_0 > 0$) of $-x_0^2 + c(x_1^2 + x_2^2) = -1$."
    },
    {
      id: "quiz-4",
      title: "Tree Distortion",
      kicker: "ML Embeddings",
      question: "Why are hyperbolic embeddings preferred over Euclidean spaces for knowledge graphs and taxonomies?",
      options: [
        "They require fewer floating point operations",
        "They eliminate the need for gradient descent",
        "They prevent all overfitting",
        "They embed hierarchical tree structures with exponentially lower distortion"
      ],
      correctIndex: 3,
      hint: "Relate tree growth rate to spatial volume growth.",
      explanation: "Hyperbolic space matches tree volume growth, avoiding the severe metric distortion seen in Euclidean embeddings."
    },
    {
      id: "quiz-5",
      title: "Distance Metric",
      kicker: "Calculations",
      question: "What causes hyperbolic distance to grow rapidly as coordinates approach the unit disk boundary $|x| \\to 1$?",
      options: [
        "The conformal metric scaling factor diverges to infinity",
        "The coordinate system switches to polar coordinates",
        "Floating point underflow",
        "Division by zero in the Euclidean norm"
      ],
      correctIndex: 0,
      hint: "Examine the denominator $(1 - |x|^2)$ in the metric tensor.",
      explanation: "The conformal factor $2 / (1 - |x|^2)$ blows up as $|x| \\to 1$, causing distance integrals to diverge."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Poincare Embeddings for Representing Hierarchical Structures",
      category: "theory",
      markdown: "Nickel and Kiela (2017) introduced Poincare embeddings, demonstrating that continuous representations in hyperbolic space capture taxonomic hierarchies and knowledge graphs with minimal distortion.",
      formula: "d(u,v) = \\operatorname{arcosh}\\left(1 + \\frac{2||u-v||^2}{(1-||u||^2)(1-||v||^2)}\\right)",
      citations: ["nickel2017poincare"]
    },
    {
      id: "dd-2",
      title: "Lorentz Hyperboloid Neural Networks & Optimizers",
      category: "architecture",
      markdown: "Riemannian optimization on the Lorentz hyperboloid model avoids numerical instabilities near the Poincare boundary by performing gradient updates directly on the hyperboloid sheet.",
      formula: "\\exp_x^{(c)}(v) = \\cosh\\left(\\sqrt{c} ||v||_\\text{Lorentz}\\right) x + \\sinh\\left(\\sqrt{c} ||v||_\\text{Lorentz}\\right) \\frac{v}{\\sqrt{c} ||v||_\\text{Lorentz}}",
      citations: ["nickel2017poincare", "snoek2026uvafomo"]
    },
    {
      id: "dd-3",
      title: "UVAFOMO Frontiers in Geometric Foundation Models",
      category: "systems",
      markdown: "Snoek et al. (2026) integrate hyperbolic embedding layers into foundation models and graph neural networks to eliminate oversmoothing and preserve long-range hierarchical dependencies.",
      formula: "\\mathcal{L}_{\\text{hier}} = \\sum_{(u,v) \\in \\mathcal{D}} \\log \\frac{\\exp(-d(u,v))}{\\sum_{v'} \\exp(-d(u,v'))}",
      citations: ["snoek2026uvafomo"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    if (state.sim.view === "tree") return [];
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const innerTop = panels.left.y + 34;
    const innerH = Math.max(80, panels.left.h - 44);
    const diskR = Math.min(panels.left.w - 24, innerH - 16) * 0.44;
    const cx = panels.left.x + panels.left.w * 0.5;
    const cy = innerTop + innerH * 0.5;
    return [
      {
        id: "p1-handle",
        x: cx + state.sim.p1x * diskR,
        y: cy + state.sim.p1y * diskR,
        radius: 10
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG3Sim) => {
    if (handleId === "p1-handle") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const innerTop = panels.left.y + 34;
      const innerH = Math.max(80, panels.left.h - 44);
      const diskR = Math.min(panels.left.w - 24, innerH - 16) * 0.44;
      const cx = panels.left.x + panels.left.w * 0.5;
      const cy = innerTop + innerH * 0.5;
      const nx = (pointer.x - cx) / diskR;
      const ny = (pointer.y - cy) / diskR;
      const r = Math.hypot(nx, ny);
      if (r < 0.85) {
        sim.p1x = nx;
        sim.p1y = ny;
      } else {
        sim.p1x = (nx / r) * 0.85;
        sim.p1y = (ny / r) * 0.85;
      }
    }
  },

  getHud: (sim: LabG3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeHyperbolicPoincare({
      p1: [sim.p1x, sim.p1y],
      p2: [-0.5, 0.4],
      curvatureK: sim.curvatureK,
      treeSpread: sim.treeSpread
    });
    return [
      { label: "Curvature K", value: sim.curvatureK.toFixed(2), tone: "blue" },
      { label: "Hyp Dist", value: res.hyperbolicDist.toFixed(2), tone: "purple" },
      { label: "Euc Dist", value: res.euclideanDist.toFixed(2), tone: "ink" },
      { label: "Hyp Distortion", value: res.hypDistortion.toFixed(3), tone: "green" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG3Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const p2Fixed: [number, number] = [-0.5, 0.4];
    const res = computeHyperbolicPoincare({
      p1: [sim.p1x, sim.p1y],
      p2: p2Fixed,
      curvatureK: sim.curvatureK,
      treeSpread: sim.treeSpread
    });

    if (sim.view === "geodesic") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Poincare Disk & Geodesic", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Hyperbolic vs Euclidean", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      const cx = left.cx;
      const cy = left.cy;
      const diskR = Math.min(left.w - 24, left.h - 16) * 0.44;

      ctx.save();
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, diskR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - diskR, cy);
      ctx.lineTo(cx + diskR, cy);
      ctx.moveTo(cx, cy - diskR);
      ctx.lineTo(cx, cy + diskR);
      ctx.stroke();

      const p1sx = cx + res.p1[0] * diskR;
      const p1sy = cy + res.p1[1] * diskR;
      const p2sx = cx + res.p2[0] * diskR;
      const p2sy = cy + res.p2[1] * diskR;

      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(p1sx, p1sy);
      ctx.lineTo(p2sx, p2sy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      res.geodesicPoints.forEach((pt, i) => {
        const psx = cx + pt[0] * diskR;
        const psy = cy + pt[1] * diskR;
        if (i === 0) ctx.moveTo(psx, psy);
        else ctx.lineTo(psx, psy);
      });
      ctx.stroke();

      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(p2sx, p2sy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("p2", p2sx + 8, p2sy - 6);

      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + (isCompact ? 18 : 24);

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Curvature K = ${sim.curvatureK.toFixed(2)}`, rx, ry);
      ry += isCompact ? 18 : 24;

      const maxDist = Math.max(2.0, res.hyperbolicDist, res.euclideanDist);
      const hypW = Math.max(4, Math.min(rw, (res.hyperbolicDist / maxDist) * rw));
      const eucW = Math.max(4, Math.min(rw, (res.euclideanDist / maxDist) * rw));

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry, hypW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Hyperbolic Dist: ${res.hyperbolicDist.toFixed(2)}`, rx, ry - 3);
      ry += isCompact ? 28 : 34;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, eucW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Euclidean Dist: ${res.euclideanDist.toFixed(2)}`, rx, ry - 3);
      ry += isCompact ? 28 : 34;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 12 < right.y + right.h) {
        ctx.fillText(`Lorentz: (${res.lorentzP1[0].toFixed(2)}, ${res.lorentzP1[1].toFixed(2)}, ${res.lorentzP1[2].toFixed(2)})`, rx, ry);
      }
      ry += isCompact ? 14 : 18;
      if (ry + 12 < right.y + right.h) {
        ctx.fillText(`Minkowski err: ${res.minkowskiCheck.toExponential(1)}`, rx, ry);
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Poincare Binary Tree", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Real Metric Distortion", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      const cx = left.cx;
      const cy = left.cy;
      const diskR = Math.min(left.w - 24, left.h - 16) * 0.44;

      ctx.save();
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, diskR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.2;
      const seen = new Set<string>();
      for (const [uIdx, vIdx] of res.treeEdges) {
        const key = uIdx < vIdx ? `${uIdx}-${vIdx}` : `${vIdx}-${uIdx}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const u = res.treeNodesHyp[uIdx];
        const v = res.treeNodesHyp[vIdx];
        ctx.beginPath();
        ctx.moveTo(cx + u[0] * diskR, cy + u[1] * diskR);
        ctx.lineTo(cx + v[0] * diskR, cy + v[1] * diskR);
        ctx.stroke();
      }

      res.treeNodesHyp.forEach((pos, idx) => {
        const depth = idx === 0 ? 0 : idx < 3 ? 1 : idx < 7 ? 2 : 3;
        ctx.fillStyle = depth === 0 ? PALETTE.orange : depth === 1 ? PALETTE.blue : PALETTE.purple;
        ctx.beginPath();
        ctx.arc(cx + pos[0] * diskR, cy + pos[1] * diskR, depth === 0 ? 5.5 : depth === 1 ? 4.2 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      });

      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + (isCompact ? 18 : 24);

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Spread = ${sim.treeSpread.toFixed(2)} | K = ${sim.curvatureK.toFixed(2)}`, rx, ry);
      ry += isCompact ? 18 : 24;

      const hypDistortion = res.hypDistortion;
      const eucDistortion = res.eucDistortion;
      const maxDist = Math.max(0.25, hypDistortion, eucDistortion);
      const hypW = Math.max(4, Math.min(rw, (hypDistortion / maxDist) * rw));
      const eucW = Math.max(4, Math.min(rw, (eucDistortion / maxDist) * rw));

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, ry, hypW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Hyperbolic Distort: ${hypDistortion.toFixed(3)}`, rx, ry - 3);
      ry += isCompact ? 30 : 36;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(rx, ry, eucW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Euclidean Distort: ${eucDistortion.toFixed(3)}`, rx, ry - 3);
      ry += isCompact ? 30 : 36;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 12 < right.y + right.h) {
        ctx.fillText("Sarkar Mobius tree keeps edge", rx, ry);
      }
      ry += isCompact ? 14 : 18;
      if (ry + 12 < right.y + right.h) {
        ctx.fillText("lengths equal in Poincare B_c^2.", rx, ry);
      }
      ctx.restore();
    }

    const handles = labG3HyperbolicPoincare.getHandles
      ? labG3HyperbolicPoincare.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabG3Inspector
};
