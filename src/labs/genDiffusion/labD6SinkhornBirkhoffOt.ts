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
  b0x: 0.22,
  b0y: 0.12
};

const POINT_SET_A: Vec2[] = [
  [0.12, 0.22],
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
  const b0x = clamp(Number(params.b0x ?? 0.22), 0.0, 1.0);
  const b0y = clamp(Number(params.b0y ?? 0.12), 0.0, 1.0);
  const lastParamsKey = `${tau.toFixed(3)}|${iterations}|${b0x.toFixed(3)}|${b0y.toFixed(3)}`;
  return { tau, iterations, b0x, b0y, lastParamsKey };
}

function syncSimWithParams(sim: LabD6Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function approxPanelInner(panel: { x: number; y: number; w: number; h: number }): {
  x: number;
  y: number;
  w: number;
  h: number;
} {
  const isCompactH = panel.h < 148;
  const isNarrowW = panel.w < 460;
  let pad = isCompactH || isNarrowW ? 10 : 12;
  let headerH = 34;
  if (isCompactH) {
    const isUltra = panel.h < 120;
    pad = isUltra ? 6 : 8;
    headerH = isUltra ? 19 : 22;
  } else if (isNarrowW) {
    headerH = 30;
  }
  return {
    x: panel.x + pad,
    y: panel.y + headerH,
    w: Math.max(20, panel.w - pad * 2),
    h: Math.max(20, panel.h - headerH - pad)
  };
}

function getPlotRect(inner: { x: number; y: number; w: number; h: number }): {
  px: number;
  py: number;
  pw: number;
  ph: number;
} {
  const isCompact = inner.w < 260 || inner.h < 170;
  const legendH = isCompact ? 16 : 20;
  const padX = isCompact ? 16 : 22;
  const padBot = isCompact ? 12 : 16;
  return {
    px: inner.x + padX,
    py: inner.y + legendH,
    pw: Math.max(40, inner.w - padX * 2),
    ph: Math.max(36, inner.h - legendH - padBot)
  };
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
      params: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "soft-birkhoff",
      label: "Soft Birkhoff Plan",
      description: "Converged doubly stochastic coupling blurred smoothly across neighbors.",
      params: { tau: 0.45, iterations: 20, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "sharp-perm",
      label: "Sharp Permutation",
      description: "Low entropic temperature concentrating onto an exact matching corner.",
      params: { tau: 0.06, iterations: 30, b0x: 0.22, b0y: 0.12 }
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
    const inner = approxPanelInner(panels.left);
    const plot = getPlotRect(inner);
    return [
      {
        id: "b0",
        x: clamp(plot.px + state.sim.b0x * plot.pw, plot.px, plot.px + plot.pw),
        y: clamp(plot.py + state.sim.b0y * plot.ph, plot.py, plot.py + plot.ph),
        radius: 11,
        label: "B0"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD6Sim) => {
    if (handleId === "b0") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const inner = approxPanelInner(panels.left);
      const plot = getPlotRect(inner);
      const nextX = Number(clamp((pointer.x - plot.px) / plot.pw, 0.0, 1.0).toFixed(2));
      const nextY = Number(clamp((pointer.y - plot.py) / plot.ph, 0.0, 1.0).toFixed(2));
      const next = toSimParams({
        ...pointer.params,
        tau: sim.tau,
        iterations: sim.iterations,
        b0x: nextX,
        b0y: nextY
      });
      Object.assign(sim, next);
      pointer.setParam?.("b0x", next.b0x);
      pointer.setParam?.("b0y", next.b0y);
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
      { label: "Cost Gap", value: res.costGap.toFixed(3), tone: res.costGap < 0.15 ? "green" : "orange" }
    ];
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Discrete Matching",
      title: "Differentiable Matching Across Point Clouds",
      body: "Suppose five blue drones (`A0` to `A4`) must each dock at a distinct landing pad (`B1` to `B4` in purple, draggable `B0` in orange) inside a neural planner. Assigning drone $i$ to pad $j$ incurs squared distance cost $C_{ij} = \\|A_i - B_j\\|_2^2$. A hard one-to-one assignment is a **permutation matrix** (binary `0` or `1` with exactly one `1` per row and column), whose flat jumps give zero gradients. Right now, the left (top) panel plots points and dashed green optimal links; the right (bottom) panel shows the $5 \\times 5$ matrix $P$, marginal sum gauges, and `Log10 Marginal Error` at iteration 1.",
      callout: "Hard permutation matrices sit at discrete corners where derivatives are zero everywhere.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-2",
      kicker: "Convex Hull",
      title: "The Birkhoff Polytope",
      body: "To let gradients flow through matching, relax each binary entry `{0, 1}` to a continuous weight $P_{ij} \\ge 0$ while keeping every row sum at `1.00` (each drone leaves once) and every column sum at `1.00` (each pad receives one drone). A grid obeying those rules is called a **doubly stochastic matrix**. The set of all $N \\times N$ doubly stochastic matrices forms a convex region called the **Birkhoff polytope** $\\mathcal{B}_N$. By the **Birkhoff-von Neumann theorem**, its sharp vertices are exactly the discrete permutation matrices, so moving inside $\\mathcal{B}_N$ smoothly interpolates valid matchings.",
      callout: "Doubly stochastic matrices fill the convex hull whose sharp corners are discrete permutations.",
      presetPatch: { tau: 0.35, iterations: 10, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-3",
      kicker: "Entropic OT",
      title: "Regularizing Optimal Transport with Temperature",
      body: "Minimizing linear cost $\\langle P, C \\rangle = \\sum_{i,j} P_{ij} C_{ij}$ over $\\mathcal{B}_N$ still snaps sharply onto corners with abrupt gradient jumps. **Entropic Optimal Transport** subtracts an entropy bonus $\\tau H[P]$ (from [Lab M.1](#lab=bayes-decision-kl-divergence)), weighted by **temperature** $\\tau > 0$, making the problem strictly convex and infinitely smooth. Warm $\\tau$ rewards spreading each drone's mass across several nearby pads, creating a larger **cost gap** above the green exact matching cost. Cooling $\\tau$ shrinks that entropy bonus, pulling $P$ cleanly back toward a discrete permutation.",
      callout: "Temperature τ trades smooth convexity against closeness to the exact discrete matching cost.",
      presetPatch: { tau: 0.45, iterations: 20, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-4",
      kicker: "Alternating Scaling",
      title: "Sinkhorn-Knopp Matrix Balancing",
      body: "Instead of running a combinatorial Hungarian search, **Sinkhorn-Knopp** builds a positive **Gibbs kernel** $K_{ij} = \\exp(-C_{ij} / \\tau)$ that gives close pairs huge weight and distant pairs tiny weight. It then alternates two simple loops: divide every row by its row sum, then divide every column by its column sum. Direct exponentials underflow when $\\tau$ is tiny, so the solver performs these shifts in log space using log-sum-exp (`u`, `v` dual vectors). Every pass contracts distance to $\\mathcal{B}_N$ exponentially, driving `Log10 Marginal Error` straight downward.",
      callout: "Alternating row and column rescaling in log space replaces combinatorial matching with smooth GPU loops.",
      presetPatch: { tau: 0.15, iterations: 25, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-5",
      kicker: "Connections",
      title: "From Discrete Choices to Graph Optimal Transport",
      body: "Why does Sinkhorn balancing matter beyond five docking drones? It generalizes the single-choice simplex relaxation of [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling) from one winning slot to full one-to-one assignments across objects, keypoints, or tokens. Evaluating the converged coupling cost $\\langle P^*, C \\rangle$ also approximates squared Wasserstein-2 distances used to match particle distributions on physical graphs in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2). Dragging `B0` lets you watch how entropic OT keeps gradients smooth right across discrete assignment flips.",
      callout: "Entropic OT connects combinatorial matching to differentiable deep learning and Wasserstein transport.",
      presetPatch: { tau: 0.08, iterations: 30, b0x: 0.72, b0y: 0.36 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Sinkhorn Iteration Convergence",
      body: "At iteration `1`, the column normalization pass ran last, leaving column sums balanced at `1.00` (green bottom gauges) while perturbing row sums off target (`Row Error = 0.0524`, orange right gauges). The `Log10 Marginal Error` plot therefore shows just one purple dot at `t=1` near `-1.28`. Why keep iterating? Because one projection onto column sums breaks row sums slightly until both converge together. Raise Sinkhorn Steps to `10` or more to watch the error curve plunge downward and every row gauge turn green at `1.00`.",
      tryPrompt: "Raise Sinkhorn Steps to 10 or more until max marginal error falls below 0.05.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 },
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Under Hilbert projective contraction, repeated row and column normalizations shrink the discrepancy between marginals geometrically at every round, turning the orange row gauges green and dropping `Log10 Marginal Error` cleanly down to `-6.00`.",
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
      body: "Even after 20 balanced steps, warm temperature $\\tau = 0.65$ tells the optimizer to spread each drone's mass across several suboptimal pads to collect a big entropy bonus $\\tau H[P]$. That blurry coupling lifts `Cost Gap` (entropic cost minus exact green matching cost) up to `1.237`, visible as multiple faded blue edges in the left panel. If you want near-exact assignments, the entropy term must quiet down. Lower Temperature tau to `0.08` or below to sharpen the matrix and pull `Cost Gap` under `0.15`.",
      tryPrompt: "Lower Temperature tau to 0.08 or below so Cost Gap drops under 0.15.",
      presetPatch: { tau: 0.65, iterations: 20, b0x: 0.22, b0y: 0.12 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Annealing",
          title: "Closing the Entropic Gap",
          body: "In the entropic optimal transport objective $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H[P]$, temperature $\\tau$ acts as a blur dial. Large $\\tau$ favors spread-out fractional plans. Those smooth couplings help gradients early in training, yet they waste travel distance. As $\\tau$ shrinks toward zero, $-C_{ij}/\\tau$ magnifies modest distance gaps, driving off-diagonal entries to zero so $P$ concentrates on a single optimal permutation corner.",
          callout: "Watch blue coupling lines collapse onto the dashed green optimal permutation as τ drops."
        }
      ],
      visibleControls: ["tau", "iterations"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Dividing distance costs by $\\tau = 0.08$ instead of `0.65` penalizes farther pads over eight times harder inside the Gibbs exponent, concentrating matrix mass onto one bright cell per row and shrinking `Cost Gap` from 1.237 to 0.128.",
      takeaway: "Lower temperature closes the gap between entropic OT and exact assignment.",
      goal: {
        prompt: "Lower tau to 0.08 or below so cost gap is under 0.15.",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.tau <= 0.08 && res.costGap < 0.15;
        },
        progressText: (sim: LabD6Sim) => `tau = ${sim.tau.toFixed(2)}`
      },
      formalization: {
        label: "Entropic OT Objective",
        formula: "\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "How does cooling temperature tau change the transport matrix P?",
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
      body: "Up to now, the target pads stayed frozen while the matrix settled around them. Now test what happens when a target moves in physical space: drag the orange pad `B0` rightward across the arena past `x = 0.65` (or adjust Target B0 X). Moving `B0` updates every entry in column 0 of the squared-distance cost matrix $C_{ij} = \\|A_i - B_j\\|_2^2$. Notice how the dashed green exact matching snaps instantaneously when two total distances tie, whereas the blue Sinkhorn couplings reroute mass continuously.",
      tryPrompt: "Drag target handle B0 rightward past x = 0.65.",
      presetPatch: { tau: 0.08, iterations: 25, b0x: 0.22, b0y: 0.12 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Phase Transitions",
          title: "Continuous Drag, Discrete Reassignment",
          body: "Why do neural planners prefer unrolled Sinkhorn layers over classical Hungarian matching during training? When a moving target crosses a distance tie, a hard Hungarian solver jumps instantly between permutations. That jump yields zero gradient everywhere else and an undefined spike right at the tie. By contrast, differentiable Sinkhorn iterations smoothly share mass across competing matrix cells across the tie, letting backpropagation nudge object positions steadily.",
          callout: "Drag B0 across the square and down toward the center to watch green links snap while blue cells blend."
        }
      ],
      visibleControls: ["b0x", "b0y", "tau"],
      visibleLayers: ["coupling"],
      focusHandles: ["b0"],
      whyExplanation: "Shifting orange pad `B0` recalculates column 0 distances against all five drones `A0` to `A4`, triggering abrupt discrete swaps in the green optimum at distance ties (for instance trading `A0` and `A4`) while smooth blue couplings transition gradually.",
      takeaway: "Entropic OT yields smooth gradients across permutation switch boundaries.",
      goal: {
        prompt: "Move target B0 so x >= 0.65.",
        check: (sim: LabD6Sim) => sim.b0x >= 0.65,
        progressText: (sim: LabD6Sim) => `B0 x = ${sim.b0x.toFixed(2)} (target >= 0.65)`
      },
      formalization: {
        label: "Squared Euclidean Cost",
        formula: "C_{ij} = \\|A_i - B_j\\|_2^2",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What causes the optimal permutation indices to switch while dragging target point B0?",
        options: [
          "Random noise inside Sinkhorn normalization",
          "Crossings of pairwise squared distances in the cost matrix C",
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
      body: "Here is the final numerical catch: sharp low-temperature kernels are much harder to balance than warm ones. At $\\tau = 0.25$ and only 2 Sinkhorn iterations, `Row Error` sits at `0.0127` because the scaling passes have barely started. Lowering $\\tau$ even further to `0.10` stretches entries of $\\exp(-C_{ij}/\\tau)$ across huge dynamic ranges, so 2 steps would leave a broken matching. Push Sinkhorn Steps to `20` or more and lower Temperature tau to `0.10` or below to drive `Row Error` below `0.01`.",
      tryPrompt: "Set Sinkhorn Steps >= 20 and Temperature tau <= 0.10.",
      presetPatch: { tau: 0.25, iterations: 2, b0x: 0.56, b0y: 0.16 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stiff Scaling",
          title: "Balancing Cold Kernels Needs More Steps",
          body: "Cooling temperature $\\tau$ sharpens the transport matrix toward a vertex of the Birkhoff polytope $\\mathcal{B}_N$. At the same time, cold kernels slow down Sinkhorn convergence. Because near-zero entries span many orders of magnitude relative to diagonal peaks, Hilbert projective contraction shrinks error by a smaller factor per pass. Real GPU pipelines pair a modest temperature schedule with enough log-domain iterations to keep both row and column sums accurate at `1.00`.",
          callout: "Confirm Row Error drops below 0.01 and every marginal gauge holds green at 1.00."
        }
      ],
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Cold Gibbs kernels ($\\tau \\le 0.10$) span huge ratios between nearby and distant pairs that slow contraction, so raising iterations to 20 or more gives alternating log-domain shifts time to pull `Row Error` down to roughly 0.0001.",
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
        "By inverting K once with Gaussian elimination",
        "By sorting each column in ascending order",
        "By multiplying K by its transpose",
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
        "Every entry approaches 1/N",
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
        "Hungarian matching cannot solve 5x5 matrices"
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
      markdown: "Mena et al. (2018) [@mena2018sinkhorn] combined Gumbel noise with unrolled Sinkhorn-Knopp normalization to define differentiable distributions over latent permutations for matching, sorting, and puzzle solving.",
      formula: "S(X / \\tau) = \\lim_{\\ell \\to \\infty} (\\mathcal{T}_c \\circ \\mathcal{T}_r)^\\ell (\\exp(X / \\tau))",
      citations: ["mena2018sinkhorn"]
    },
    {
      id: "dd-2",
      title: "Log-Domain Numerical Stability",
      category: "systems",
      markdown: "Direct multiplication by $\\exp(-C_{ij}/\\tau)$ underflows to zero at small $\\tau$. Performing alternating scaling with log-sum-exp shifts [@lippe2025uvadlc] prevents underflow and preserves accurate gradients.",
      formula: "P_{ij} = \\exp(u_i - C_{ij}/\\tau + v_j)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Bridge to Entropic Wasserstein Distances",
      category: "theory",
      markdown: "Evaluating the optimal coupling cost $\\langle P^*, C \\rangle$ approximates squared Wasserstein-2 transport distances used to compare multimodal distributions in physical generative models [@mena2018sinkhorn; @lippe2025uvadlc].",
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

    // Left panel: compact legend + clipped bipartite plot
    const isLeftCompact = left.w < 260 || left.h < 170;
    const plot = getPlotRect(left);

    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();

    // Compact legend above plot
    const legY = left.y + (isLeftCompact ? 7 : 9);
    let legX = plot.px;
    const drawLegendItem = (color: string, label: string, dashed = false) => {
      if (legX + 46 > left.x + left.w) return;
      if (dashed) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.moveTo(legX, legY);
        ctx.lineTo(legX + 11, legY);
        ctx.stroke();
        ctx.setLineDash([]);
        legX += 14;
      } else {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(legX + 4, legY, 3.5, 0, Math.PI * 2);
        ctx.fill();
        legX += 11;
      }
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isLeftCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, legX, legY);
      legX += ctx.measureText(label).width + (isLeftCompact ? 8 : 12);
    };
    drawLegendItem(PALETTE.blue, "Source A");
    drawLegendItem(PALETTE.purple, "Target B");
    drawLegendItem(PALETTE.orange, "B0 Drag");
    if (!isLeftCompact) {
      drawLegendItem(PALETTE.green, "Opt Match", true);
    }

    ctx.fillStyle = "#fafbfc";
    ctx.fillRect(plot.px, plot.py, plot.pw, plot.ph);
    ctx.strokeStyle = PALETTE.line;
    ctx.strokeRect(plot.px, plot.py, plot.pw, plot.ph);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.px, plot.py, plot.pw, plot.ph);
    ctx.clip();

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
          ctx.lineWidth = Math.max(1, pVal * 5.2);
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

    // Point set B nodes (B1..B4; B0 rendered via drag handle)
    res.pointSetB.forEach((pt, j) => {
      if (j === 0) return;
      const px = plot.px + pt[0] * plot.pw;
      const py = plot.py + pt[1] * plot.ph;
      ctx.fillStyle = PALETTE.purple;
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
      ctx.fillText(`B${j}`, px, py);
    });

    ctx.restore();
    ctx.restore();

    // Right panel: top 5x5 heatmap + row/col marginal gauges, bottom log-error curve
    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();

    const isCompact = right.w < 260 || right.h < 180;
    const rX = right.x + 10;
    const rW = Math.max(80, right.w - 20);
    const rowGaugeW = isCompact ? 18 : 26;
    const colGaugeH = isCompact ? 10 : 13;
    const matW = Math.max(60, rW - rowGaugeW - 6);
    const heatTop = right.y + (isCompact ? 13 : 16);
    const availRightH = Math.max(70, right.h - (isCompact ? 16 : 20));
    const heatTotalH = Math.max(46, availRightH * 0.56);
    const heatH = Math.max(36, heatTotalH - colGaugeH - 4);
    const curveLabelY = heatTop + heatTotalH + (isCompact ? 11 : 14);
    const curveTop = curveLabelY + 5;
    const curveH = Math.max(26, right.y + right.h - curveTop - 4);

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Matrix P (5x5)", rX, heatTop - 3);
    ctx.fillStyle = PALETTE.sub;
    ctx.font = isCompact ? "8px sans-serif" : "9px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("Row/Col=1", rX + rW, heatTop - 3);

    const cellW = matW / 5;
    const cellH = heatH / 5;
    const showNumbers = cellW >= 24 && cellH >= 13;

    const rowSums = Array(5).fill(0);
    const colSums = Array(5).fill(0);
    for (let i = 0; i < 5; i++) {
      for (let j = 0; j < 5; j++) {
        const val = clamp(res.P[i][j], 0, 1);
        rowSums[i] += val;
        colSums[j] += val;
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
          ctx.font = "8.5px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), cx + cellW * 0.48, cy + cellH * 0.48);
        }
      }
    }

    // Row-sum marginal gauges to the right of Matrix P
    const rgX = rX + matW + 5;
    const maxSumScale = Math.max(1.25, ...rowSums, ...colSums);
    const targetTickX = rgX + (1.0 / maxSumScale) * rowGaugeW;
    for (let i = 0; i < 5; i++) {
      const gy = heatTop + i * cellH + 1;
      const gh = Math.max(3, cellH - 3);
      const frac = clamp(rowSums[i] / maxSumScale, 0, 1);
      const ok = Math.abs(rowSums[i] - 1.0) < 0.02;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rgX, gy, rowGaugeW, gh);
      ctx.fillStyle = ok ? PALETTE.green : PALETTE.orange;
      ctx.fillRect(rgX, gy, rowGaugeW * frac, gh);
    }
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(targetTickX, heatTop);
    ctx.lineTo(targetTickX, heatTop + heatH);
    ctx.stroke();
    ctx.setLineDash([]);

    // Col-sum marginal gauges below Matrix P
    const cgY = heatTop + heatH + 3;
    const targetTickY = cgY + colGaugeH - (1.0 / maxSumScale) * colGaugeH;
    for (let j = 0; j < 5; j++) {
      const gx = rX + j * cellW + 1;
      const gw = Math.max(3, cellW - 3);
      const frac = clamp(colSums[j] / maxSumScale, 0, 1);
      const ok = Math.abs(colSums[j] - 1.0) < 0.02;
      const bh = colGaugeH * frac;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(gx, cgY, gw, colGaugeH);
      ctx.fillStyle = ok ? PALETTE.green : PALETTE.purple;
      ctx.fillRect(gx, cgY + colGaugeH - bh, gw, bh);
    }
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(rX, targetTickY);
    ctx.lineTo(rX + matW, targetTickY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Log10 Marginal Error Chart
    const history = res.marginalErrorHistory;
    const latestErr = history.length > 0 ? history[history.length - 1] : 1;
    const latestLog = Math.log10(Math.max(1e-6, latestErr));

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Log10 Marginal Error", rX, curveLabelY);
    ctx.fillStyle = PALETTE.purple;
    ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`t=${history.length}: ${latestLog.toFixed(2)}`, rX + rW, curveLabelY);

    const yAxisW = isCompact ? 20 : 24;
    const xAxisH = isCompact ? 11 : 13;
    const plotX = rX + yAxisW;
    const plotW = Math.max(40, rW - yAxisW);
    const plotH = Math.max(16, curveH - xAxisH);

    ctx.fillStyle = "#fafbfc";
    ctx.fillRect(plotX, curveTop, plotW, plotH);
    ctx.strokeStyle = PALETTE.line;
    ctx.strokeRect(plotX, curveTop, plotW, plotH);

    const logVals = history.map((e) => Math.log10(Math.max(1e-6, e)));
    const minLog = Math.min(-4, ...logVals);
    const maxLog = Math.max(0, ...logVals);
    const span = Math.max(1, maxLog - minLog);
    const yForLog = (lv: number) =>
      curveTop + plotH - clamp((lv - minLog) / span, 0, 1) * Math.max(6, plotH - 8) - 4;

    // Y ticks & dashed gridlines
    ctx.font = "8px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const botTick = minLog < -4.05 ? Number(minLog.toFixed(1)) : -4;
    const yTicks = plotH < 38 ? [0, botTick] : [0, -2, botTick];
    let lastTickY = -Infinity;
    for (const tick of yTicks) {
      if (tick < minLog - 0.1 || tick > maxLog + 0.1) continue;
      const ty = yForLog(tick);
      if (ty - lastTickY < 18) continue;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(plotX, ty);
      ctx.lineTo(plotX + plotW, ty);
      ctx.stroke();
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(String(tick), plotX - 3, ty);
      lastTickY = ty;
    }

    // X ticks
    ctx.fillStyle = PALETTE.sub;
    ctx.font = "8px sans-serif";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("t=1", plotX, curveTop + plotH + 2);
    if (history.length > 1) {
      ctx.textAlign = "right";
      ctx.fillText(`t=${history.length}`, plotX + plotW, curveTop + plotH + 2);
    }

    // Curve + explicit point markers
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, curveTop, plotW, plotH);
    ctx.clip();

    if (logVals.length > 0) {
      const pts = logVals.map((lv, idx) => {
        const px =
          logVals.length === 1
            ? plotX + plotW * 0.22
            : plotX + 6 + (idx / (logVals.length - 1)) * Math.max(8, plotW - 12);
        const py = yForLog(lv);
        return { px, py, lv };
      });

      if (pts.length >= 2) {
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        pts.forEach((p, idx) => {
          if (idx === 0) ctx.moveTo(p.px, p.py);
          else ctx.lineTo(p.px, p.py);
        });
        ctx.stroke();
      }

      const stride = pts.length > 16 ? 2 : 1;
      pts.forEach((p, idx) => {
        if (idx % stride !== 0 && idx !== pts.length - 1) return;
        const r = pts.length === 1 ? 4.2 : idx === pts.length - 1 ? 3.4 : 2.3;
        ctx.fillStyle = PALETTE.purple;
        ctx.beginPath();
        ctx.arc(p.px, p.py, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      if (pts.length === 1) {
        ctx.fillStyle = PALETTE.purple;
        ctx.font = "bold 8.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(`start: ${pts[0].lv.toFixed(2)}`, pts[0].px + 8, pts[0].py);
      }
    }
    ctx.restore();
    ctx.restore();

    const handles = labD6SinkhornBirkhoffOt.getHandles
      ? labD6SinkhornBirkhoffOt.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.orange,
        bounds: left
      });
    }
  }
};
