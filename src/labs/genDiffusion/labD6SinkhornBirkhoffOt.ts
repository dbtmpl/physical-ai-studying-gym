import React from "react";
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
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeSinkhornKnopp } from "../../sim/discreteSamplingCore";
import type { Vec2 } from "../../sim/mlTheoryCore";

export interface LabD6Sim {
  tau: number;
  iterations: number;
  b0x: number;
  b0y: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  tau: 0.35,
  iterations: 10,
  b0x: 0.1,
  b0y: 0.1
};

const POINT_SET_A: Vec2[] = [
  [0.05, 0.15],
  [0.85, 0.25],
  [0.18, 0.88],
  [0.88, 0.82],
  [0.48, 0.48]
];

function buildPointSetB(b0x: number, b0y: number): Vec2[] {
  return [
    [b0x, b0y],
    [0.82, 0.18],
    [0.12, 0.82],
    [0.76, 0.78],
    [0.52, 0.56]
  ];
}

function toSimParams(params: LabParams): LabD6Sim {
  const tau = clamp(Number(params.tau ?? 0.35), 0.04, 1.0);
  const iterations = clamp(Math.round(Number(params.iterations ?? 10)), 1, 40);
  const b0x = clamp(Number(params.b0x ?? 0.1), 0.0, 1.0);
  const b0y = clamp(Number(params.b0y ?? 0.1), 0.0, 1.0);
  const lastParamsKey = `${tau.toFixed(3)}|${iterations}|${b0x.toFixed(3)}|${b0y.toFixed(3)}`;
  return { tau, iterations, b0x, b0y, lastParamsKey };
}

function syncSimWithParams(sim: LabD6Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabD6Inspector: React.FC<LabInspectorProps<LabD6Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Temperature tau: ${p.tau.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.04,
        max: 1.0,
        step: 0.02,
        value: p.tau,
        style: { width: "100%" },
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("tau", parseFloat(e.target.value))
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Sinkhorn Steps: ${p.iterations}`),
      React.createElement("input", {
        type: "range",
        min: 1,
        max: 40,
        step: 1,
        value: p.iterations,
        style: { width: "100%" },
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("iterations", parseInt(e.target.value, 10))
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Target B0 X: ${p.b0x.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        value: p.b0x,
        style: { width: "100%" },
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("b0x", parseFloat(e.target.value))
      })
    )
  );
};

function getPlotRect(panel: { x: number; y: number; w: number; h: number }): { px: number; py: number; pw: number; ph: number } {
  const padX = 24;
  const padY = 22;
  return {
    px: panel.x + padX,
    py: panel.y + padY,
    pw: Math.max(48, panel.w - padX * 2),
    ph: Math.max(48, panel.h - padY * 2)
  };
}

export const labD6SinkhornBirkhoffOt: LabDefinition<LabD6Sim> = {
  slug: "sinkhorn-birkhoff-ot-permutations",
  code: "D.6",
  pillarId: "gen_diffusion",
  title: "Sinkhorn-Knopp, Birkhoff Polytope & Optimal Transport Permutations",
  shortTitle: "Sinkhorn & Birkhoff OT",
  subtitle: "Iterative matrix balancing onto doubly stochastic permutations, entropic cost gap, and bipartite matching.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "gumbel-sinkhorn",
  controlsSummary: "Drag target point B0, sweep entropic temperature tau and Sinkhorn iteration count, and inspect convergence onto the Birkhoff polytope.",
  landmarkPapers: ["mena2018sinkhorn", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  controls: [
    {
      kind: "slider",
      key: "tau",
      label: "Temperature tau",
      min: 0.04,
      max: 1.0,
      step: 0.02
    },
    {
      kind: "slider",
      key: "iterations",
      label: "Sinkhorn Steps",
      min: 1,
      max: 40,
      step: 1
    },
    {
      kind: "slider",
      key: "b0x",
      label: "Target B0 X",
      min: 0.0,
      max: 1.0,
      step: 0.02
    },
    {
      kind: "slider",
      key: "b0y",
      label: "Target B0 Y",
      min: 0.0,
      max: 1.0,
      step: 0.02
    }
  ],

  presets: [
    {
      id: "early-unbalanced",
      label: "Early Unbalanced",
      description: "Halting after 1 iteration leaves large row and column marginal errors.",
      params: { tau: 0.35, iterations: 1, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "soft-birkhoff",
      label: "Soft Birkhoff Plan",
      description: "Converged doubly stochastic coupling blurred smoothly across neighbors.",
      params: { tau: 0.45, iterations: 20, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "sharp-perm",
      label: "Sharp Permutation",
      description: "Low entropic temperature concentrating onto an exact matching corner.",
      params: { tau: 0.06, iterations: 30, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "swapped-target",
      label: "Swapped Target B0",
      description: "Dragging B0 across the point cloud switches the optimal assignment permutation.",
      params: { tau: 0.1, iterations: 25, b0x: 0.72, b0y: 0.36 }
    }
  ],

  initSim: (params: LabParams): LabD6Sim => toSimParams(params),
  resetSim: (sim: LabD6Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD6Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const innerLeftY = panels.left.y + 34;
    const innerLeftH = Math.max(48, panels.left.h - 44);
    const plot = getPlotRect({
      ...panels.left,
      y: innerLeftY,
      h: innerLeftH
    });
    return [
      {
        id: "b0",
        x: clamp(plot.px + state.sim.b0x * plot.pw, panels.left.x + 20, panels.left.x + panels.left.w - 20),
        y: clamp(plot.py + state.sim.b0y * plot.ph, panels.left.y + 44, panels.left.y + panels.left.h - 20),
        radius: 11
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD6Sim) => {
    if (handleId === "b0") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const innerLeftY = panels.left.y + 34;
      const innerLeftH = Math.max(48, panels.left.h - 44);
      const plot = getPlotRect({
        ...panels.left,
        y: innerLeftY,
        h: innerLeftH
      });
      sim.b0x = clamp((pointer.x - plot.px) / plot.pw, 0.0, 1.0);
      sim.b0y = clamp((pointer.y - plot.py) / plot.ph, 0.0, 1.0);
    }
  },

  getHud: (sim: LabD6Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeSinkhornKnopp({
      tau: sim.tau,
      iterations: sim.iterations,
      pointSetA: POINT_SET_A,
      pointSetB: buildPointSetB(sim.b0x, sim.b0y)
    });
    return [
      { label: "Row Error", value: res.rowError < 1e-4 ? "0.0000" : res.rowError.toFixed(4), tone: "blue" },
      { label: "Col Error", value: res.colError < 1e-4 ? "0.0000" : res.colError.toFixed(4), tone: "purple" },
      { label: "Entropic Cost", value: res.entropicCost.toFixed(2), tone: "ink" },
      { label: "Cost Gap", value: res.costGap.toFixed(3), tone: res.costGap < 0.05 ? "green" : "orange" }
    ];
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Discrete Matching",
      title: "Why Hard Permutations Block Gradients",
      body: "Matching two sets of objects or point clouds requires choosing a permutation matrix $P$ with one entry equal to $1$ in every row and column. Classical Hungarian matching finds exact optima but is piecewise constant, blocking end-to-end gradient backpropagation.",
      callout: "Hard permutations sit at sharp corners with zero derivatives.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "intro-2",
      kicker: "Convex Hull",
      title: "The Birkhoff Polytope",
      body: "The Birkhoff polytope $\\mathcal{B}_N$ contains all non-negative doubly stochastic matrices whose rows and columns each sum to $1$. By the Birkhoff-von Neumann theorem, its vertices are precisely the discrete permutation matrices.",
      callout: "Doubly stochastic matrices continuously relax discrete assignments.",
      presetPatch: { tau: 0.35, iterations: 10, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "intro-3",
      kicker: "Entropic OT",
      title: "Regularizing Optimal Transport with Temperature",
      body: "Adding an entropy bonus weighted by $\\tau > 0$ makes the transport objective strictly convex and infinitely smooth. High $\\tau$ produces blurry soft matchings with a larger cost gap relative to the exact optimum, while small $\\tau$ sharpens toward a discrete permutation.",
      callout: "Temperature $\\tau$ trades smoothness for transport exactness.",
      presetPatch: { tau: 0.45, iterations: 20, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "intro-4",
      kicker: "Alternating Scaling",
      title: "Sinkhorn-Knopp Matrix Balancing",
      body: "Sinkhorn-Knopp starts from the Gibbs kernel $K_{ij} = \\exp(-C_{ij} / \\tau)$ and alternates normalizing every row and column in log-space. This simple matrix-vector loop converges linearly to the unique doubly stochastic solution.",
      callout: "Watch row and column errors collapse exponentially on the log curve.",
      presetPatch: { tau: 0.15, iterations: 25, b0x: 0.1, b0y: 0.1 }
    },
    {
      id: "intro-5",
      kicker: "Connections",
      title: "From Discrete Choices to Graph Optimal Transport",
      body: "Differentiable permutations generalize the simplex relaxations of [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling) from single choices to full assignments, underpinning Wasserstein distribution matching on physical graphs in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2).",
      callout: "Entropic OT bridges combinatorial matching and deep learning.",
      presetPatch: { tau: 0.08, iterations: 30, b0x: 0.72, b0y: 0.36 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Sinkhorn Iteration Convergence",
      body: "Starting from a single Sinkhorn iteration leaves significant row and column marginal errors because normalizing columns disrupts the row sums. Raise the Sinkhorn step budget to at least $10$ and watch the log-error curve drop smoothly onto the Birkhoff polytope.",
      tryPrompt: "Raise Sinkhorn Steps to 10 or more until max marginal error falls below 0.05.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.1, b0y: 0.1 },
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Alternating row and column projections contract the Hilbert projective metric exponentially toward a doubly stochastic fixed point.",
      takeaway: "More Sinkhorn iterations tighten marginal balance onto the Birkhoff polytope.",
      goal: {
        prompt: "Raise iterations to at least 10 so max marginal error is below 0.05.",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.iterations >= 10 && Math.max(res.rowError, res.colError) < 0.05;
        },
        progressText: (sim: LabD6Sim) => `Iterations: ${sim.iterations}`
      },
      formalization: {
        label: "Log-Domain Sinkhorn Update",
        formula: "u_i^{(t+1)} = -\\log \\sum_j \\exp\\left(\\frac{-C_{ij}}{\\tau} + v_j^{(t)}\\right)",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What does alternating row and column scaling accomplish in Sinkhorn-Knopp?",
        options: [
          "It enforces non-negativity without controlling sums",
          "It balances the Gibbs kernel onto the doubly stochastic Birkhoff polytope",
          "It computes exact matrix determinants in O(N) time",
          "It increases the entropic temperature parameter automatically"
        ],
        correctIndex: 1,
        explanation: "Repeatedly rescaling rows and columns projects the kernel onto matrices whose row and column sums equal 1."
      }
    },
    {
      id: "step-2",
      title: "Entropic Temperature and Cost Gap",
      body: "With high entropic temperature $\\tau = 0.65$, the coupling heatmap in the top-right spreads probability mass across multiple suboptimal pairs, creating a noticeable cost gap above the exact permutation optimum. Lower $\\tau$ to $0.12$ or below to sharpen the plan and shrink the cost gap.",
      tryPrompt: "Lower Temperature tau to 0.12 or below so Cost Gap drops under 0.05.",
      presetPatch: { tau: 0.65, iterations: 20, b0x: 0.1, b0y: 0.1 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Annealing",
          title: "Closing the Entropic Gap",
          body: "Entropy favors spreading mass uniformly across edges, trading optimality for smoothness until $\\tau$ cools down.",
          callout: "Watch gray coupling lines sharpen onto the green optimum."
        }
      ],
      visibleControls: ["tau", "iterations"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Cooling $\\tau$ penalizes suboptimal distances exponentially harder inside $\\exp(-C_{ij}/\\tau)$, concentrating probability mass onto the minimum-cost permutation.",
      takeaway: "Lower temperature closes the gap between entropic OT and exact assignment.",
      goal: {
        prompt: "Lower tau to 0.12 or below so cost gap is under 0.05.",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.tau <= 0.12 && res.costGap < 0.05;
        },
        progressText: (sim: LabD6Sim) => `tau = ${sim.tau.toFixed(2)}`
      },
      formalization: {
        label: "Entropic OT Objective",
        formula: "\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "How does cooling temperature $\\tau$ change the transport matrix $P$?",
        options: [
          "It blurs mass uniformly across all entries",
          "It concentrates mass onto discrete permutation entries",
          "It breaks row-sum normalization",
          "It increases the cost gap above exact matching"
        ],
        correctIndex: 1,
        explanation: "As $\\tau \\to 0$, the entropy term vanishes and $P$ collapses onto the exact minimum-cost permutation vertex."
      }
    },
    {
      id: "step-3",
      title: "Bipartite Matching and Permutation Switches",
      body: "In the left panel, blue nodes $A_0..A_4$ match against target nodes $B_0..B_4$ with dashed green lines showing the exact optimal permutation. Drag the orange target point $B_0$ across the cloud to $x \\ge 0.65$ and watch the squared-distance cost matrix swap assignments smoothly through Sinkhorn weights.",
      tryPrompt: "Drag target handle B0 rightward past x = 0.65.",
      presetPatch: { tau: 0.08, iterations: 25, b0x: 0.1, b0y: 0.1 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Phase Transitions",
          title: "Continuous Drag, Discrete Reassignment",
          body: "When two target distances cross, the hard optimal permutation jumps instantaneously while soft Sinkhorn couplings interpolate smoothly.",
          callout: "Drag B0 across the square to see edges reroute."
        }
      ],
      visibleControls: ["b0x", "b0y", "tau"],
      visibleLayers: ["coupling"],
      focusHandles: ["b0"],
      whyExplanation: "Moving a point changes one column of the pairwise cost matrix $C_{ij}$, causing the exact matching permutation to flip at distance ties.",
      takeaway: "Entropic OT yields smooth gradients across permutation switch boundaries.",
      goal: {
        prompt: "Move target B0 so b0x >= 0.65.",
        check: (sim: LabD6Sim) => sim.b0x >= 0.65,
        progressText: (sim: LabD6Sim) => `B0 x = ${sim.b0x.toFixed(2)} (target >= 0.65)`
      },
      formalization: {
        label: "Squared Euclidean Cost",
        formula: "C_{ij} = \\|A_i - B_j\\|_2^2",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What causes the optimal permutation indices to switch while dragging target point $B_0$?",
        options: [
          "Random noise inside Sinkhorn normalization",
          "Crossings of pairwise squared distances in the cost matrix $C$",
          "Overflow of the iteration counter",
          "Failure of doubly stochastic constraints"
        ],
        correctIndex: 1,
        explanation: "The discrete optimal assignment flips whenever an alternative matching achieves a lower total sum of squared distances."
      }
    },
    {
      id: "step-4",
      title: "Sharp Doubly Stochastic Convergence",
      body: "Combining very low temperature with too few scaling steps leaves residual marginal error because sharp Gibbs kernels take longer to balance. Starting from $\\tau = 0.25$ and only $2$ steps, push iterations to $20$ or more and lower $\\tau$ to $0.10$ or below to achieve crisp marginal balance below $0.01$.",
      tryPrompt: "Set Sinkhorn Steps >= 20 and Temperature tau <= 0.10.",
      presetPatch: { tau: 0.25, iterations: 2, b0x: 0.56, b0y: 0.16 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stiff Scaling",
          title: "Balancing Cold Kernels Needs More Steps",
          body: "Cold temperatures sharpen the transport plan but slow Sinkhorn contraction, requiring extra alternating scaling iterations.",
          callout: "Confirm Row Error drops below 0.01."
        }
      ],
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "As $\\tau$ shrinks, the entries of $\\exp(-C/\\tau)$ span larger dynamic ranges, so more Sinkhorn iterations are needed to restore exact unit row and column sums.",
      takeaway: "High-precision differentiable permutations require balancing low $\\tau$ with enough Sinkhorn steps.",
      goal: {
        prompt: "Set iterations >= 20 and tau <= 0.10 with row error < 0.01.",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.iterations >= 20 && sim.tau <= 0.1 && res.rowError < 0.01;
        },
        progressText: (sim: LabD6Sim) => `Steps: ${sim.iterations}, tau: ${sim.tau.toFixed(2)}`
      },
      formalization: {
        label: "Birkhoff Polytope Definition",
        formula: "\\mathcal{B}_N = \\{ P \\in \\mathbb{R}_+^{N \\times N} : P\\mathbf{1} = \\mathbf{1},\\; P^T\\mathbf{1} = \\mathbf{1} \\}",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Which theorem states that doubly stochastic matrices form the convex hull of permutation matrices?",
        options: [
          "Birkhoff-von Neumann Theorem",
          "Cayley-Hamilton Theorem",
          "Banach Contraction Theorem",
          "Cauchy-Schwarz Inequality"
        ],
        correctIndex: 0,
        explanation: "The Birkhoff-von Neumann theorem proves that every doubly stochastic matrix is a convex combination of discrete permutation matrices."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Polytope Geometry",
      kicker: "Foundations",
      question: "What geometric object is formed by all $N \\times N$ doubly stochastic matrices?",
      options: [
        "The standard probability simplex",
        "The orthogonal group O(N)",
        "The Birkhoff polytope",
        "The Lorentz hyperboloid"
      ],
      correctIndex: 2,
      hint: "Its extreme points are permutation matrices.",
      explanation: "The Birkhoff polytope is the convex hull of all $N \\times N$ permutation matrices."
    },
    {
      id: "quiz-2",
      title: "Entropic Regularization",
      kicker: "Optimization",
      question: "What is the primary mathematical effect of adding entropic regularization $-\\tau H(P)$ to optimal transport?",
      options: [
        "It makes the transport objective strictly convex and smoothly differentiable",
        "It forces the cost gap to equal zero at every temperature",
        "It eliminates all row and column constraints",
        "It restricts P to integer entries"
      ],
      correctIndex: 0,
      hint: "Think about convexity and gradients.",
      explanation: "Negative entropy is strictly convex, smoothing optimal transport corners into unique differentiable couplings."
    },
    {
      id: "quiz-3",
      title: "Sinkhorn Updates",
      kicker: "Algorithm",
      question: "How does the Sinkhorn-Knopp algorithm balance a positive matrix $K$?",
      options: [
        "By inverting $K$ once with Gaussian elimination",
        "By sorting each column in ascending order",
        "By multiplying $K$ by its transpose",
        "By alternating row and column normalization scaling steps"
      ],
      correctIndex: 3,
      hint: "Two alternating projections.",
      explanation: "Alternating row and column scaling in log-space drives both marginal errors down toward zero."
    },
    {
      id: "quiz-4",
      title: "Zero Temperature Limit",
      kicker: "Limits",
      question: "What happens to the converged Sinkhorn matrix $P$ as temperature $\\tau \\to 0$?",
      options: [
        "Every entry approaches $1/N$",
        "It concentrates onto the optimal discrete permutation matrix",
        "Row sums diverge to infinity",
        "It becomes strictly skew-symmetric"
      ],
      correctIndex: 1,
      hint: "Entropy vanishes in the cold limit.",
      explanation: "Without entropy smoothing, the solution returns to the minimum-cost permutation vertex."
    },
    {
      id: "quiz-5",
      title: "Why Use Sinkhorn in Deep Nets",
      kicker: "Applications",
      question: "Why do neural architectures often prefer Sinkhorn layers over classical Hungarian matching during training?",
      options: [
        "Sinkhorn layers eliminate pairwise cost computation",
        "Sinkhorn layers guarantee exact integer outputs on the first step",
        "Sinkhorn iterations are fully differentiable for backpropagation",
        "Hungarian matching cannot solve $5 \\times 5$ matrices"
      ],
      correctIndex: 2,
      hint: "Gradient flow matters for end-to-end learning.",
      explanation: "Unrolled Sinkhorn iterations use smooth log-sum-exp operations that support GPU batching and backpropagation."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Gumbel-Sinkhorn Networks",
      category: "architecture",
      markdown: "Mena et al. (2018) combined Gumbel noise with unrolled Sinkhorn-Knopp normalization to define differentiable distributions over latent permutations for matching, sorting, and puzzle solving.",
      formula: "S(X / \\tau) = \\lim_{\\ell \\to \\infty} (\\mathcal{T}_c \\circ \\mathcal{T}_r)^\\ell (\\exp(X / \\tau))",
      citations: ["mena2018sinkhorn"]
    },
    {
      id: "dd-2",
      title: "Log-Domain Numerical Stability",
      category: "systems",
      markdown: "Direct multiplication by $\\exp(-C_{ij}/\\tau)$ underflows to zero at small $\\tau$. Performing alternating scaling with log-sum-exp shifts prevents underflow and preserves accurate gradients.",
      formula: "P_{ij} = \\exp(u_i - C_{ij}/\\tau + v_j)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Bridge to Entropic Wasserstein Distances",
      category: "theory",
      markdown: "Evaluating the optimal coupling cost $\\langle P^*, C \\rangle$ approximates squared Wasserstein-2 transport distances used to compare multimodal distributions in physical generative models.",
      formula: "W_{2,\\tau}^2(\\mu, \\nu) = \\langle P_\\tau^*, C \\rangle",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    }
  ],

  Inspector: LabD6Inspector,

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD6Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Bipartite Transport Coupling", undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Matrix P & Error Decay", undefined, PALETTE.purple);

    const pointSetB = buildPointSetB(sim.b0x, sim.b0y);
    const res = computeSinkhornKnopp({
      tau: sim.tau,
      iterations: sim.iterations,
      pointSetA: POINT_SET_A,
      pointSetB
    });

    ctx.save();
    const plot = getPlotRect(left);
    ctx.fillStyle = "#fafbfc";
    ctx.fillRect(plot.px, plot.py, plot.pw, plot.ph);
    ctx.strokeStyle = PALETTE.line;
    ctx.strokeRect(plot.px, plot.py, plot.pw, plot.ph);

    // Soft transport couplings
    for (let i = 0; i < 5; i++) {
      for (let j = 0; j < 5; j++) {
        const pVal = res.P[i][j];
        if (pVal > 0.03) {
          const ax = plot.px + res.pointSetA[i][0] * plot.pw;
          const ay = plot.py + res.pointSetA[i][1] * plot.ph;
          const bx = plot.px + res.pointSetB[j][0] * plot.pw;
          const by = plot.py + res.pointSetB[j][1] * plot.ph;
          ctx.strokeStyle = `rgba(42, 120, 214, ${clamp(pVal * 0.85, 0.08, 0.85)})`;
          ctx.lineWidth = Math.max(1, pVal * 5.5);
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
      }
    }

    // Exact optimal permutation dashed edges
    for (let i = 0; i < 5; i++) {
      const j = res.optPerm[i];
      const ax = plot.px + res.pointSetA[i][0] * plot.pw;
      const ay = plot.py + res.pointSetA[i][1] * plot.ph;
      const bx = plot.px + res.pointSetB[j][0] * plot.pw;
      const by = plot.py + res.pointSetB[j][1] * plot.ph;
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Point set A nodes
    res.pointSetA.forEach((pt, i) => {
      const px = plot.px + pt[0] * plot.pw;
      const py = plot.py + pt[1] * plot.ph;
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 9px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`A${i}`, px, py);
    });

    // Point set B nodes
    res.pointSetB.forEach((pt, j) => {
      const px = plot.px + pt[0] * plot.pw;
      const py = plot.py + pt[1] * plot.ph;
      ctx.fillStyle = j === 0 ? PALETTE.orange : PALETTE.purple;
      ctx.beginPath();
      ctx.arc(px, py, j === 0 ? 11 : 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 9px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`B${j}`, px, py);
    });

    // Right panel: top heatmap, bottom log-error curve
    const isCompact = right.w < 260 || right.h < 220;
    const rX = right.x + 14;
    const rW = Math.max(80, right.w - 28);
    const heatTop = right.y + (isCompact ? 16 : 22);
    const heatH = Math.max(55, (right.h - (isCompact ? 50 : 66)) * 0.58);
    const curveLabelY = heatTop + heatH + (isCompact ? 14 : 18);
    const curveTop = curveLabelY + 6;
    const curveH = Math.max(30, right.y + right.h - curveTop - 8);

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Matrix P (5x5)", rX, heatTop - 4);

    const cellW = rW / 5;
    const cellH = heatH / 5;
    const showNumbers = cellW >= 24 && cellH >= 15;

    for (let i = 0; i < 5; i++) {
      for (let j = 0; j < 5; j++) {
        const val = clamp(res.P[i][j], 0, 1);
        const cx = rX + j * cellW;
        const cy = heatTop + i * cellH;
        const r = Math.round(255 - val * 213);
        const g = Math.round(255 - val * 135);
        const b = Math.round(255 - val * 41);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(cx, cy, Math.max(1, cellW - 1.5), Math.max(1, cellH - 1.5));
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 0.8;
        ctx.strokeRect(cx, cy, Math.max(1, cellW - 1.5), Math.max(1, cellH - 1.5));

        if (showNumbers) {
          ctx.fillStyle = val > 0.55 ? "#ffffff" : PALETTE.ink;
          ctx.font = "9px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), cx + cellW * 0.48, cy + cellH * 0.48);
        }
      }
    }

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Log10 Marginal Error", rX, curveLabelY);

    ctx.fillStyle = "#fafbfc";
    ctx.fillRect(rX, curveTop, rW, curveH);
    ctx.strokeStyle = PALETTE.line;
    ctx.strokeRect(rX, curveTop, rW, curveH);

    const history = res.marginalErrorHistory;
    if (history.length > 0) {
      const logVals = history.map((e) => Math.log10(Math.max(1e-6, e)));
      const minLog = Math.min(-4, ...logVals);
      const maxLog = Math.max(0, ...logVals);
      const span = Math.max(1, maxLog - minLog);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.beginPath();
      logVals.forEach((lv, idx) => {
        const px = rX + (history.length === 1 ? 0.5 : idx / (history.length - 1)) * (rW - 8) + 4;
        const py = curveTop + curveH - clamp((lv - minLog) / span, 0, 1) * Math.max(8, curveH - 10) - 5;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    ctx.restore();

    const handles = labD6SinkhornBirkhoffOt.getHandles
      ? labD6SinkhornBirkhoffOt.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  }
};
