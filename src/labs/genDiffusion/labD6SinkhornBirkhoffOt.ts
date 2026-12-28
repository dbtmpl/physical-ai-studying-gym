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
      body: "Imagine five blue delivery drones (`A0` through `A4`) hovering above a warehouse yard with five landing pads (`B1` through `B4` in purple, plus draggable orange pad `B0`). Flying drone $i$ to pad $j$ incurs the **squared distance cost** $C_{ij} = \\|A_i - B_j\\|_2^2$, and exact collision-free pairing solves the linear assignment problem $\\min_{\\Pi \\in \\mathcal{P}_5} \\sum_{i,j} \\Pi_{ij} C_{ij}$ over binary **permutation matrices** $\\Pi$ having exactly one `1` in every row and every column. Because permutation entries jump abruptly between `0` and `1`, $\\partial \\Pi^* / \\partial C = 0$ almost everywhere and blocks end-to-end neural training.\n\nLook at both panels on screen right now. On the left, dashed green lines trace the exact shortest one-to-one pairing while translucent blue lines show a smooth transport plan. On the right, the top grid plots the $5 \\times 5$ coupling matrix $P$ beside row-sum gauges (right edge) and column-sum gauges (bottom edge), above the `Log10 Marginal Error` curve after one balancing step. Next, we embed discrete permutations inside a continuous convex shape that admits smooth gradients.",
      callout: "Hard permutation matrices sit at discrete corners whose zero derivative prevents end-to-end gradient training.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-2",
      kicker: "Convex Hull",
      title: "The Birkhoff Polytope",
      body: "Slide 1 showed why binary `0`-or-`1` permutations starve neural encoders of gradient slope. To relax matching continuously while conserving every drone and every pad, we replace binary entries with non-negative fractions $P_{ij} \\ge 0$ obeying simultaneous row and column conservation: $P\\mathbf{1} = \\mathbf{1}$ (every drone sends `100%` of its mass) and $P^\\top \\mathbf{1} = \\mathbf{1}$ (every pad receives exactly one drone's mass). Any non-negative matrix satisfying both sum rules is called **doubly stochastic**.\n\nThe set of all $N \\times N$ doubly stochastic matrices forms a bounded convex solid called the **Birkhoff polytope**, written $\\mathcal{B}_N = \\{P \\in \\mathbb{R}_+^{N \\times N} : P\\mathbf{1} = \\mathbf{1},\\, P^\\top \\mathbf{1} = \\mathbf{1}\\}$. By the **Birkhoff-von Neumann theorem**, its sharp outer corners are precisely the $N!$ discrete permutation matrices, and every interior point is a convex blend of valid one-to-one assignments. After `10` steps on screen now, every row and column gauge turns green at `1.00`, confirming $P \\in \\mathcal{B}_5$. Next, we steer $P$ smoothly toward the minimum-cost corner.",
      callout: "Every doubly stochastic matrix inside $\\mathcal{B}_N$ is a convex blend of valid one-to-one permutations.",
      presetPatch: { tau: 0.35, iterations: 10, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-3",
      kicker: "Entropic OT",
      title: "Regularizing Optimal Transport with Temperature",
      body: "Slide 2 built a smooth convex arena $\\mathcal{B}_N$ around discrete permutations. Yet minimizing pure linear cost $\\langle P, C \\rangle = \\sum_{i,j} P_{ij} C_{ij}$ over a polytope still slides straight into sharp corners, producing discontinuous jumps whenever two matchings tie. **Entropic Optimal Transport** smooths those corners by solving $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)$, subtracting Shannon entropy $H(P) = -\\sum_{i,j} P_{ij} \\ln P_{ij}$ ([Lab M.1](#lab=bayes-decision-kl-divergence)) weighted by **temperature** $\\tau > 0$.\n\nBecause $-H(P)$ is strictly convex, subtracting $\\tau H(P)$ makes the optimal plan unique and infinitely differentiable with respect to costs $C$. At warm $\\tau = 0.45$ (shown now), the entropy reward encourages each drone to split fractional weight across nearby pads. That extra travel cost above the exact dashed green matching is **Cost Gap**, a solver regularization artifact rather than real physical detour that shrinks back toward zero as $\\tau$ cools. Next, we learn the fast GPU algorithm that computes this matrix.",
      callout: "Entropic temperature $\\tau$ trades strictly convex smooth gradients against closeness to the exact discrete assignment cost.",
      presetPatch: { tau: 0.45, iterations: 20, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-4",
      kicker: "Alternating Scaling",
      title: "Sinkhorn-Knopp Matrix Balancing",
      body: "Slide 3 formulated smooth entropic optimal transport, yet solving constrained convex programs with linear programming is slow and awkward to differentiate. Setting the Lagrangian gradient of $\\langle P, C \\rangle - \\tau H(P)$ to zero reveals that the unique solution must factor as $P_{ij}^* = \\exp(u_i) K_{ij} \\exp(v_j)$ over the positive **Gibbs kernel** $K_{ij} = \\exp(-C_{ij} / \\tau)$, which gives high weight to close pairs and tiny weight to distant ones.\n\nThe **Sinkhorn-Knopp algorithm** finds those scaling factors by alternating two elementary sweeps: normalize every row to sum to `1`, then normalize every column to sum to `1`. Fixing columns nudges rows slightly off target, yet repeating both projections contracts marginal imbalance geometrically on every pass, driving purple `Log10 Marginal Error` straight downward on the right. To avoid `float32` exponential underflow at cold $\\tau$, production code updates dual log-scales via $u_i^{(t+1)} = -\\ln \\sum_j \\exp(-C_{ij}/\\tau + v_j^{(t)})$. Next, we connect Sinkhorn matching to broader Physical AI.",
      callout: "Log-domain Sinkhorn scaling replaces combinatorial Hungarian search with fast, differentiable GPU matrix operations.",
      presetPatch: { tau: 0.15, iterations: 25, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-5",
      kicker: "Connections",
      title: "From Discrete Choices to Graph Optimal Transport",
      body: "Slides 1 through 4 turned five-drone matching into a smooth, GPU-friendly layer. It directly generalizes the single-winner simplex relaxation of [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling) from choosing one item to pairing entire sets of 3D keypoints, detections, or particles one to one. Notice how relocating orange pad `B0` across the yard on screen right now triggers a clean reassignment while preserving smooth derivatives straight across the switch.\n\nFurthermore, the scaled converged transport cost $\\frac{1}{N}\\langle P^*, C \\rangle$ approximates the squared **Wasserstein-2 distance** $W_2^2$, a geometric metric measuring the minimum squared work required to morph one empirical point cloud into another. That same optimal transport machinery powers distributional metrics on turbulent fluid graphs in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2) and latent graph discovery in [Lab D.7](#lab=discrete-graph-sampling-nri-interaction-discovery). Next, you will put convergence, temperature, target motion, and cold-kernel stiffness to the test.",
      callout: "Differentiable Sinkhorn matching links combinatorial assignment directly to Wasserstein transport across point clouds and graphs.",
      presetPatch: { tau: 0.08, iterations: 30, b0x: 0.72, b0y: 0.36 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Test Single-Pass vs Iterated Matrix Balancing",
      body: "Slide 4 introduced Sinkhorn-Knopp as alternating row and column normalization. Right now, the solver has completed only `1` pass at $\\tau = 0.35$: because the column sweep ran last, all five bottom column gauges sit green at `1.00`, yet that column division knocked row sums off target (orange row gauges along the right edge of Matrix $P$) and `Log10 Marginal Error` holds a single high purple dot.\n\nA classmate sees that all column sums are already exact at `1.00` and conjectures that tuning temperature $\\tau$ alone after one pass will align the orange row gauges without needing extra balancing rounds. Test their conjecture, then find a regime that drives Matrix $P$ firmly onto the doubly stochastic Birkhoff polytope with every row and column gauge green (`Max Marginal Error < 0.05`).",
      tryPrompt: "Test whether tuning temperature alone fixes row sums after one pass, then drive Matrix $P$ onto the Birkhoff polytope so every row and column gauge locks green.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 },
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Your test refutes the single-pass conjecture. Changing $\\tau$ modifies the initial Gibbs kernel $K_{ij} = \\exp(-C_{ij}/\\tau)$ without removing the fact that dividing columns by five unequal sums disrupts previously normalized rows. Repeating alternating row and column projections contracts marginal imbalance exponentially under Hilbert's projective metric until every gauge locks green at `1.00` (with the systems tradeoff that more unrolled steps require extra GPU passes and backprop memory).",
      takeaway: "Single-pass column normalization always disturbs row sums; iterating alternating projections contracts marginal imbalance exponentially onto the Birkhoff polytope.",
      goal: {
        prompt: "Balance Matrix $P$ onto the doubly stochastic Birkhoff polytope (`Max Marginal Error < 0.05`) with all marginal gauges green.",
        hint: "If one column sweep rescales entries along each row by five different column factors, why can changing $\\tau$ never fix row sums in one pass, and what repeated process contracts both errors together?",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.iterations >= 10 && Math.max(res.rowError, res.colError) < 0.05;
        },
        progressText: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return `Max Marginal Error: ${Math.max(res.rowError, res.colError).toFixed(4)} (${sim.iterations} steps)`;
        }
      },
      formalization: {
        label: "Log-Domain Sinkhorn Update",
        formula: "u_i^{(t+1)} = -\\log \\sum_j \\exp\\left(\\frac{-C_{ij}}{\\tau} + v_j^{(t)}\\right)",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "After row normalization, Row 0 of a $2 \\times 2$ matrix is `[0.80, 0.20]` (summing to `1.00`). The next column sweep divides Column 0 by `2.0` and Column 1 by `0.5`. What becomes of Row 0's sum, and why do repeated alternating sweeps still converge?",
        options: [
          "Row 0 still sums to `1.00`, because column sweeps always preserve row sums.",
          "Row 0 drops to `0.40 + 0.40 = 0.80`, illustrating why one pass perturbs rows, while alternating both sweeps contracts under Hilbert's projective metric toward the unique fixed point.",
          "Row 0 diverges to `2.00`, proving alternating normalization is unstable unless $\\tau = 0$.",
          "Row 0 becomes negative because dividing by `0.5` flips entry signs."
        ],
        correctIndex: 1,
        hint: "What does `0.80 / 2.0 + 0.20 / 0.5` equal after the column sweep, and why do repeated alternating positive projections still contract in Hilbert's projective metric?",
        explanation: "Dividing the two entries by unequal column sums gives `0.40 + 0.40 = 0.80 != 1.00`. Each sweep satisfies one marginal exactly while mildly disturbing the other, and Birkhoff's contraction theorem guarantees repeated passes drive both errors exponentially to zero."
      }
    },
    {
      id: "step-2",
      title: "Closing the Entropic Cost Gap",
      body: "Step 1 balanced Matrix $P$ cleanly onto the Birkhoff polytope, yet balance alone does not guarantee a sharp matching. Look at the live state right now (`20` steps, $\\tau = 0.65$): every row and column gauge already glows green at `1.00`, yet a dense web of faded blue lines splits each drone across multiple pads and `Cost Gap` sits above `1.2` (a solver regularization artifact, not physical travel).\n\nAn engineer sees the blurry web and assumes Sinkhorn simply has not finished converging, claiming that doubling the balancing steps to `40` will erase `Cost Gap` and snap blue lines onto the dashed green assignment. Test their iteration claim directly, then find a converged regime that collapses the blurred coupling onto the dashed green matching (`Cost Gap < 0.15`).",
      tryPrompt: "Test whether extra Sinkhorn iterations eliminate the `Cost Gap`, then collapse the blurred blue couplings onto the dashed green optimal matching (`Cost Gap < 0.15`).",
      presetPatch: { tau: 0.65, iterations: 20, b0x: 0.22, b0y: 0.12 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Annealing",
          title: "What Sets the Entropic Cost Gap?",
          body: "In Step 1, you saw alternating Sinkhorn passes enforce row and column conservation at a fixed blur level. Now examine the objective those passes actually minimize: $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)$. Because every doubly stochastic matrix satisfies $0 \\le H(P) \\le N \\ln N$, the converged optimum $P_\\tau^*$ obeys the exact gap bound $0 \\le \\langle P_\\tau^*, C \\rangle - \\langle \\Pi^*, C \\rangle \\le \\tau N \\ln N$.\n\nAt warm $\\tau$, maximizing entropy $H(P)$ pays a substantial reward for spreading mass across neighboring pads, yielding smooth early-training gradients at the cost of a wide `Cost Gap`. Next, you will test whether full marginal convergence alone can ever close that gap.",
          callout: "The converged entropic plan obeys $0 \\le \\langle P_\\tau^*, C \\rangle - \\langle \\Pi^*, C \\rangle \\le \\tau N \\ln N$."
        }
      ],
      visibleControls: ["tau", "iterations"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Your experiment refutes the under-convergence claim: at `20` steps with $\\tau = 0.65$, Sinkhorn has already reached the exact global optimum of $\\langle P, C \\rangle - \\tau H(P)$, so doubling iterations leaves `Cost Gap` untouched. Cooling temperature ($\\tau \\le 0.08$) shrinks the entropy reward and magnifies pairwise distance margins inside $-C_{ij}/\\tau$, concentrating each row onto a single bright cell and pulling `Cost Gap` below `0.15` (at the tradeoff of a stiffer kernel that converges more slowly).",
      takeaway: "Once Sinkhorn has converged, only cooling temperature shrinks the entropic cost gap and pulls a blurry plan onto an exact permutation corner.",
      goal: {
        prompt: "Collapse the blurred coupling onto the dashed green optimal permutation with `Cost Gap < 0.15`.",
        hint: "In $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)$, if `20` steps have already converged to the exact optimum for the current $\\tau$, which parameter actually bounds the entropic gap $\\tau N \\ln N$?",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.tau <= 0.08 && res.costGap < 0.15;
        },
        progressText: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return `Cost Gap: ${res.costGap.toFixed(3)} | tau = ${sim.tau.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Entropic OT Objective",
        formula: "\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "On a $5 \\times 5$ assignment task at $\\tau = 0.65$, a teammate runs `20` Sinkhorn steps, observes `Cost Gap > 1.2`, and doubles iterations to `40` without changing $\\tau$. Why does `Cost Gap` barely budge?",
        options: [
          "Because `40` iterations overflows log-domain dual vectors and freezes Matrix $P$.",
          "Because `Cost Gap` only depends on row error, not on the entropic objective.",
          "Because the `20`-step matrix already converged to the unique entropic optimum $P_\\tau^*$ where the large $-\\tau H(P)$ reward deliberately prefers fractional spread.",
          "Because Sinkhorn cannot reduce transport cost on grids larger than $3 \\times 3$."
        ],
        correctIndex: 2,
        hint: "Once marginal error is already near zero, what objective is the converged matrix $P_\\tau^*$ minimizing?",
        explanation: "At `20` iterations and $\\tau = 0.65$, the solver has already converged to the unique minimizer of $\\langle P, C \\rangle - 0.65\\,H(P)$. Extra iterations cannot shrink a gap caused by the entropy penalty itself; only reducing $\\tau$ collapses $P_\\tau^*$ toward the exact permutation."
      }
    },
    {
      id: "step-3",
      title: "Testing Assignment Switches Across Distance Ties",
      body: "Steps 1 and 2 kept every drone and landing pad frozen in space. Right now, orange pad `B0` sits on the left near top-left drone `A0` (horizontal coordinate `0.22`), so the dashed green optimal pairing links `A0` directly to `B0` while the sharp Sinkhorn matrix ($\\tau = 0.08$, `25` steps) aligns closely with it.\n\nA classmate claims that because Matrix $P$ is already near-binary at $\\tau = 0.08$, relocating pad `B0` across the yard into the right-hand cluster of drones will make both the dashed green optimal matching and the blue Sinkhorn coupling jump discontinuously together. Test their claim by moving orange pad `B0` into the right-hand region of the arena and inspecting both couplings as `B0` crosses a geometric tie.",
      tryPrompt: "Test the simultaneous-jump claim by relocating orange pad `B0` into the right-hand region of the yard and comparing how the dashed green pairing and blue coupling cross the tie.",
      presetPatch: { tau: 0.08, iterations: 25, b0x: 0.22, b0y: 0.12 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Phase Transitions",
          title: "Continuous Motion vs Discrete Reassignment",
          body: "Why do neural object trackers and 3D keypoint matchers embed unrolled Sinkhorn layers instead of calling a classical Hungarian solver inside training? Whenever a moving target crosses a geometric tie between two competing permutations, a hard Hungarian solver jumps instantaneously from one corner of $\\mathcal{B}_N$ to another.\n\nThat abrupt corner jump leaves zero derivative everywhere away from the tie and an undefined discontinuity right on it, blinding gradient-based learning to nearby rearrangements. Unrolled Sinkhorn layers retain fractional shared mass across competing cells right through the crossover, preserving informative gradients. Next, you will test how both the exact green pairing and smooth blue coupling cross a distance tie.",
          callout: "Entropic OT turns discontinuous corner flips across distance ties into smooth, differentiable mass transfers."
        }
      ],
      visibleControls: ["b0x", "b0y", "tau"],
      visibleLayers: ["coupling"],
      focusHandles: ["b0"],
      whyExplanation: "Your motion test refutes the simultaneous-jump claim. Relocating `B0` across the yard updates column 0 of $C_{ij} = \\|A_i - B_j\\|_2^2$ until a different global pairing beats the original sum of squared distances, causing the dashed green discrete matching to flip abruptly. Meanwhile, even at $\\tau = 0.08$, the blue Sinkhorn coupling smoothly shifts weight through fractional values right across the tie, keeping $\\partial P / \\partial B_0$ finite and informative (with the tradeoff that colder $\\tau$ narrows the smooth zone and scales local slopes as $1/\\tau$).",
      takeaway: "Unrolled Sinkhorn layers transfer coupling weight continuously straight across discrete permutation flips, keeping coordinate gradients alive through distance ties.",
      goal: {
        prompt: "Relocate orange pad `B0` into the right-hand region of the yard to trigger a global reassignment across a distance tie.",
        hint: "Which cluster of drones sits on the right half of the arena, and as `B0` moves toward them, why does an alternative permutation beat the initial total squared distance $\\sum_i C_{i, \\pi(i)}$?",
        check: (sim: LabD6Sim) => sim.b0x >= 0.65,
        progressText: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return `B0 X = ${sim.b0x.toFixed(2)} | Drone A0 Opt Match: B${res.optPerm[0]}`;
        }
      },
      formalization: {
        label: "Squared Euclidean Cost",
        formula: "C_{ij} = \\|A_i - B_j\\|_2^2",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "At an exact geometric tie where two distinct permutations $\\Pi^{(1)}$ and $\\Pi^{(2)}$ achieve identical minimum total squared cost, what coupling matrix does converged entropic OT approach as $\\tau \\to 0^+$, and why does this matter for training?",
        options: [
          "It diverges to infinity because two optimal solutions make log-sum-exp undefined.",
          "It always picks $\\Pi^{(1)}$ deterministically based on row index order.",
          "It collapses to the all-zeros matrix until the tie is broken.",
          "It converges to the maximum-entropy midpoint $\\frac{1}{2}\\Pi^{(1)} + \\frac{1}{2}\\Pi^{(2)}$, smoothly interpolating across the tie so gradients remain well-defined."
        ],
        correctIndex: 3,
        hint: "Among all convex combinations of two equal-cost optimal permutations, which one maximizes Shannon entropy $H(P)$?",
        explanation: "When $\\Pi^{(1)}$ and $\\Pi^{(2)}$ tie in linear cost $\\langle P, C \\rangle$, the entropy bonus $-\\tau H(P)$ breaks the tie in favor of the equal `0.5 / 0.5` mixture $\\frac{1}{2}\\Pi^{(1)} + \\frac{1}{2}\\Pi^{(2)}$, smoothing the phase transition so backpropagation stays continuous."
      }
    },
    {
      id: "step-4",
      title: "Stiffness Tradeoff: Sharpness vs Balance",
      body: "Steps 1 and 2 introduced iteration count and temperature separately; now confront how they conflict numerically. At the starting baseline ($\\tau = 0.25$, `2` Sinkhorn steps, pad `B0` near a contested coordinate `(0.56, 0.16)`), Matrix $P$ is both blurry and unbalanced, with orange row gauges and noticeable `Row Error`.\n\nA developer on a strict latency budget wants a razor-sharp permutation quickly and hypothesizes that cooling $\\tau$ sharply while keeping only `2` to `5` Sinkhorn steps will snap `Row Error` toward zero faster because entries concentrate onto one cell per row. Test that hypothesis on the live error readout, then find a joint operating regime that is simultaneously sharp (near-permutation) AND accurately doubly stochastic (`Row Error < 0.01`, all gauges green).",
      tryPrompt: "Test whether cooling temperature at a tiny step count speeds up balancing, then reach a sharp near-permutation regime that stays tightly balanced on the Birkhoff polytope (`Row Error < 0.01`).",
      presetPatch: { tau: 0.25, iterations: 2, b0x: 0.56, b0y: 0.16 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stiff Scaling",
          title: "Why Cold Kernels Contract More Slowly",
          body: "Step 2 showed that cooling $\\tau$ pulls $P$ toward a sharp permutation corner, yet cold temperatures carry a hidden numerical bill. When $\\tau$ shrinks, the dynamic range between the largest and smallest entries of the Gibbs kernel $K_{ij} = \\exp(-C_{ij}/\\tau)$ expands exponentially with $\\Delta C / \\tau$.\n\nIn Hilbert's projective geometry, that growing cross-ratio pushes the contraction constant $\\lambda(K)$ closer to `1`, so every Sinkhorn pass removes a smaller fraction of marginal error. Halting early at cold $\\tau$ leaves broken row sums and distorted gradients, which is why GPU pipelines pair low temperatures with higher step counts or warm-started epsilon-scaling. Next, you will test whether cooling temperature alone is safe under a tight step budget.",
          callout: "Cold Gibbs kernels stretch dynamic range exponentially, slowing each contraction pass and requiring more iterations."
        }
      ],
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "Your experiment refutes the fast-cold hypothesis: shrinking $\\tau$ at `2` steps makes `Row Error` *worse*, because the kernel cross-ratio scales as $\\kappa \\sim \\exp(\\Delta C / \\tau)$ and drives Hilbert's contraction factor $\\lambda(K) = (\\sqrt{\\kappa}-1)/(\\sqrt{\\kappa}+1)$ close to `1`. Achieving both near-permutation sharpness ($\\tau \\le 0.10$) and tight doubly stochastic balance (`Row Error < 0.01`) therefore demands pairing low $\\tau$ with at least `20` log-domain iterations (the exact stiffness tradeoff mitigated by epsilon-scaling in production).",
      takeaway: "Sharp, low-temperature Sinkhorn plans suffer exponential kernel stiffness and require substantially more balancing iterations to remain doubly stochastic.",
      goal: {
        prompt: "Reach a sharp near-permutation coupling that remains tightly balanced on the Birkhoff polytope (`Row Error < 0.01`, all gauges green).",
        hint: "When $\\tau$ shrinks, how does the Gibbs kernel cross-ratio $\\kappa \\sim \\exp(\\Delta C / \\tau)$ affect Hilbert contraction per step, and what second lever must compensate so `Row Error` falls below `0.01`?",
        check: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return sim.iterations >= 20 && sim.tau <= 0.1 && res.rowError < 0.01;
        },
        progressText: (sim: LabD6Sim) => {
          const res = computeSinkhornKnopp({
            tau: sim.tau,
            iterations: sim.iterations,
            pointSetA: POINT_SET_A,
            pointSetB: buildPointSetB(sim.b0x, sim.b0y)
          });
          return `Row Error: ${res.rowError.toFixed(4)} | Steps: ${sim.iterations}, tau: ${sim.tau.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Birkhoff Polytope Definition",
        formula: "\\mathcal{B}_N = \\{ P \\in \\mathbb{R}_+^{N \\times N} : P\\mathbf{1} = \\mathbf{1},\\; P^T\\mathbf{1} = \\mathbf{1} \\}",
        citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A GPU keypoint matcher lowers temperature $\\tau$ from `0.40` to `0.08` while keeping its Sinkhorn budget fixed at `5` steps. Which failure appears in Matrix $P$ and why?",
        options: [
          "`Row Error` worsens and marginal gauges drift away from `1.00`, because the colder kernel's huge cross-ratio $\\kappa \\sim \\exp(\\Delta C / \\tau)$ pushes Hilbert contraction $\\lambda(K)$ close to `1`.",
          "Marginal error drops immediately to machine precision because colder matrices have fewer nonzero entries.",
          "All entries of $P$ converge to uniform `0.20` because five iterations cannot resolve costs.",
          "The Birkhoff-von Neumann theorem fails whenever $\\tau < 0.10$."
        ],
        correctIndex: 0,
        hint: "When $\\tau$ drops fivefold, how does $\\kappa \\sim \\exp(\\Delta C / \\tau)$ shift the contraction factor $\\lambda(K) = (\\sqrt{\\kappa} - 1)/(\\sqrt{\\kappa} + 1)$?",
        explanation: "Cooling $\\tau$ fivefold increases the exponential entry ratio $\\kappa$ dramatically, pushing the per-round contraction factor $\\lambda(K)$ close to `1`. Fixing the budget at `5` steps leaves the matrix under-converged with large row-sum errors."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Dimension of the Birkhoff Polytope",
      kicker: "Foundations",
      question: "A student counts `9` entries and `6` sum constraints (`3` row sums plus `3` column sums) on a $3 \\times 3$ doubly stochastic matrix and concludes that the Birkhoff polytope $\\mathcal{B}_3$ has dimension $9 - 6 = 3$. What is the geometric flaw in their count?",
      options: [
        "Every doubly stochastic matrix must be symmetric, which removes three additional degrees of freedom.",
        "Non-negativity $P_{ij} \\ge 0$ cuts the affine dimension strictly in half.",
        "One sum constraint is redundant because the sum of all row sums automatically equals the sum of all column sums, leaving `5` independent equations and dimension $(3 - 1)^2 = 4$.",
        "The Birkhoff polytope has dimension $N! = 6$, equal to its number of permutation vertices."
      ],
      correctIndex: 2,
      hint: "If all three rows sum to `1` and the first two columns sum to `1`, is the third column's sum still free to vary?",
      explanation: "The total sum of rows equals the total sum of columns identically, so $2N - 1$ of the $2N$ sum constraints are linearly independent. Hence $\\dim(\\mathcal{B}_N) = N^2 - (2N - 1) = (N - 1)^2 = 4$ for $N = 3$, with $3! = 6$ extreme permutation vertices."
    },
    {
      id: "quiz-2",
      title: "Why Convexity Alone Does Not Smooth LP Corners",
      kicker: "Optimization",
      question: "An engineer sets $\\tau = 0$ in $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)$ and argues that because the Birkhoff polytope $\\mathcal{B}_N$ is convex, the optimal matching will still vary smoothly with moving point coordinates. Why does that fail?",
      options: [
        "Minimizing a pure linear cost $\\langle P, C \\rangle$ over a polytope always locks onto sharp permutation vertices and jumps discontinuously across ties with zero gradient almost everywhere.",
        "Setting $\\tau = 0$ destroys convexity of the Birkhoff polytope $\\mathcal{B}_N$.",
        "Linear programs over $\\mathcal{B}_N$ have no optimal solutions unless $\\tau > 0$.",
        "Setting $\\tau = 0$ forces all entries of $P$ to equal $1/N$."
      ],
      correctIndex: 0,
      hint: "By the Birkhoff-von Neumann theorem, where does a linear objective attain its minimum on a convex polytope?",
      explanation: "Without the strictly convex term $-\\tau H(P)$, linear optimization over $\\mathcal{B}_N$ hits discrete permutation vertices. As coordinates move, the optimum stays frozen at one vertex (zero slope) and then snaps discontinuously across ties."
    },
    {
      id: "quiz-3",
      title: "Float32 Underflow in Naive vs Log-Domain Sinkhorn",
      kicker: "Numerical Systems",
      question: "In IEEE `float32`, a naive multiplicative Sinkhorn loop forms $K_{ij} = \\exp(-C_{ij}/\\tau)$ for squared distance $C_{ij} = 4.0$ at cold $\\tau = 0.04$. Why does naive scaling crash with `NaN` while log-domain Sinkhorn succeeds?",
      options: [
        "Naive Sinkhorn violates $C_{ij} \\ge 0$ when $\\tau < 0.05$.",
        "Because $C_{ij}/\\tau = 100$ overflows to `+Infinity`, whereas log-domain clips costs to `1.0`.",
        "Log-domain Sinkhorn drops the column-sum constraint whenever $C_{ij}/\\tau > 50$.",
        "Because $C_{ij}/\\tau = 100 > 88.7$, $\\exp(-100)$ underflows to exact `0.0` in `float32` and causes `0/0 = NaN` normalization; log-domain updates subtract the row/column maximum via log-sum-exp so exponentials stay $O(1)$."
      ],
      correctIndex: 3,
      hint: "How does $-C_{ij}/\\tau = -100$ compare to the IEEE `float32` exponential underflow threshold (`~ -88.7`), and how does log-sum-exp avoid exact `0.0`?",
      explanation: "In `float32`, $\\exp(-100)$ rounds to exact `0.0`, producing zero row sums and `0/0 = NaN` in multiplicative division. Log-domain Sinkhorn shifts every exponent by its maximum $m_i$ inside `logsumexp`, keeping values numerically stable even at very small $\\tau$."
    },
    {
      id: "quiz-4",
      title: "Cost-Gap Bound vs Stiffness Scaling",
      kicker: "Limits",
      question: "On a $5 \\times 5$ assignment problem with a unique shortest matching, compare converged Sinkhorn plans at $\\tau = 0.50$ versus $\\tau = 0.05$. How do the worst-case entropic cost-gap bound $\\tau N \\ln N$ and the iteration count needed for `Row Error < 0.01` each respond?",
      options: [
        "The cost-gap bound grows `10x`, while the required iterations drop to `1`.",
        "The cost-gap bound shrinks `10x` as $\\tau$ drops tenfold, while exponential kernel stiffness $\\kappa \\sim \\exp(\\Delta C / \\tau)$ slows Hilbert contraction and sharply increases the required Sinkhorn iterations.",
        "Both the cost-gap bound and the required iteration count shrink by `10x` together.",
        "Neither changes, because both depend solely on $N = 5$."
      ],
      correctIndex: 1,
      hint: "How does the linear $\\tau$ factor in $\\tau N \\ln N$ respond to a tenfold drop in $\\tau$ compared with the exponential $1/\\tau$ factor inside the Gibbs kernel cross-ratio $\\kappa$?",
      explanation: "Cutting $\\tau$ tenfold tightens the entropic gap ceiling $\\tau N \\ln N$ tenfold and pulls $P$ onto the optimal permutation vertex, yet widens the Gibbs kernel dynamic range exponentially so Hilbert contraction slows and demands many more passes."
    },
    {
      id: "quiz-5",
      title: "Unrolled vs Implicit Sinkhorn Memory",
      kicker: "Systems",
      question: "A 3D perception model unrolls $T = 50$ Sinkhorn iterations through PyTorch autograd for $N = 256$ keypoints and runs out of GPU memory. Why does switching to implicit differentiation fix the memory bottleneck?",
      options: [
        "Implicit differentiation replaces the $256 \\times 256$ cost matrix with a diagonal vector of size `256`.",
        "Implicit differentiation skips computing the forward Sinkhorn loop entirely.",
        "Unrolled autograd stores all $T$ intermediate $N \\times N$ iterates in $O(T N^2)$ memory, whereas implicit differentiation differentiates the converged fixed-point equations directly in $O(N^2)$ memory independent of $T$.",
        "Implicit differentiation forces convergence in a single iteration regardless of $\\tau$."
      ],
      correctIndex: 2,
      hint: "How much activation memory must backpropagation cache across $T = 50$ unrolled $N \\times N$ steps versus differentiating the converged fixed point $F(u^*, v^*, C) = 0$?",
      explanation: "Backpropagating through $T$ unrolled Sinkhorn steps retains $O(T N^2)$ intermediate activations. Applying the implicit function theorem at the converged dual fixed point computes exact gradients using only the final iterate in $O(N^2)$ memory."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "The Linear Assignment Problem and Permutation Matrices",
      category: "theory",
      markdown: "Matching $N$ sources to $N$ targets at minimum squared distance solves $\\min_{\\Pi \\in \\mathcal{P}_N} \\langle \\Pi, C \\rangle$, where $\\mathcal{P}_N$ is the finite group of $N!$ binary permutation matrices. Classical primal-dual methods like the Hungarian (Kuhn-Munkres) algorithm solve this exactly in $O(N^3)$ time [@carion2020detr], yet because $\\mathcal{P}_N$ is discrete, $\\partial \\Pi^* / \\partial C = 0$ almost everywhere and no gradient flows back into learned feature coordinates or cost predictors; moreover, serial augmenting-path updates parallelize poorly across GPU batches compared to dense tensor kernels [@mena2018sinkhorn].",
      formula: "\\Pi^* = \\arg\\min_{\\Pi \\in \\mathcal{P}_N} \\sum_{i=1}^N \\sum_{j=1}^N \\Pi_{ij} C_{ij}, \\quad |\\mathcal{P}_N| = N!",
      citations: ["mena2018sinkhorn", "carion2020detr"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Birkhoff-von Neumann Theorem and Polytope Dimension",
      category: "theory",
      markdown: "Relaxing $\\Pi_{ij} \\in \\{0, 1\\}$ to $P_{ij} \\ge 0$ with $P\\mathbf{1} = \\mathbf{1}$ and $P^\\top \\mathbf{1} = \\mathbf{1}$ defines the **Birkhoff polytope** $\\mathcal{B}_N$, which lives in an $(N-1)^2$-dimensional affine subspace of $\\mathbb{R}^{N \\times N}$ because one of the $2N$ sum equations is linearly redundant. The Birkhoff-von Neumann theorem proves $\\mathcal{B}_N = \\mathrm{conv}(\\mathcal{P}_N)$, so every extreme vertex is an integral permutation matrix [@mena2018sinkhorn; @lippe2025uvadlc]. A key subtlety is that linear cost minimization over $\\mathcal{B}_N$ still hits sharp corners unless strictly convex regularization pulls the solution into the interior.",
      formula: "\\mathcal{B}_N = \\mathrm{conv}(\\mathcal{P}_N) = \\left\\{ P \\ge 0 : P\\mathbf{1} = \\mathbf{1},\\; P^\\top \\mathbf{1} = \\mathbf{1} \\right\\}",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Dual Formulation of Entropic Optimal Transport",
      category: "theory",
      markdown: "Adding Shannon entropy $H(P) = -\\sum_{i,j} P_{ij} \\ln P_{ij}$ converts linear assignment into the strictly convex program $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)$ [@mena2018sinkhorn; @lippe2025uvadlc]. Forming the Lagrangian with row multipliers $\\alpha_i$ and column multipliers $\\beta_j$ and setting $\\partial \\mathcal{L}/\\partial P_{ij} = C_{ij} + \\tau(\\ln P_{ij} + 1) - \\alpha_i - \\beta_j = 0$ yields the unique closed-form primal-dual relation $P_{ij}^* = \\exp(u_i) \\exp(-C_{ij}/\\tau) \\exp(v_j)$, guaranteeing strict positivity ($P_{ij}^* > 0$) and turning $N^2$-variable optimization into $2N$-variable dual scaling.",
      formula: "P_{ij}^* = e^{u_i} K_{ij} e^{v_j}, \\quad K_{ij} = \\exp\\!\\left(-\\frac{C_{ij}}{\\tau}\\right)",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Gumbel-Sinkhorn Distributions Over Latent Permutations",
      category: "architecture",
      markdown: "Mena et al. (2018) [@mena2018sinkhorn] combined i.i.d. Gumbel noise with unrolled Sinkhorn-Knopp normalization to define differentiable stochastic distributions over permutations, extending Gumbel-Softmax from the simplex to the Birkhoff polytope. Perturbing a learned affinity matrix $X$ by i.i.d. Gumbel entries $G$ and running $\\ell$ alternating log-domain normalizations produces soft permutation samples $S((X + G)/\\tau)$ in $O(\\ell N^2)$ GPU tensor ops. A practical subtlety is that truncating $\\ell$ too small breaks doubly stochasticity during training, biasing downstream permutation losses in jigsaw reassembly and 3D object correspondence.",
      formula: "S(X / \\tau) = \\lim_{\\ell \\to \\infty} (\\mathcal{T}_c \\circ \\mathcal{T}_r)^\\ell \\!\\left(\\exp(X / \\tau)\\right)",
      citations: ["mena2018sinkhorn", "jang2017gumbel"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Bridge to Entropic Wasserstein-2 Transport Distances",
      category: "theory",
      markdown: "When $C_{ij} = \\|A_i - B_j\\|_2^2$ measures squared Euclidean distance between two empirical point clouds $\\mu = \\frac{1}{N}\\sum_i \\delta_{A_i}$ and $\\nu = \\frac{1}{N}\\sum_j \\delta_{B_j}$, the scaled cost $\\mathrm{OT}_\\tau(\\mu, \\nu) = \\frac{1}{N}\\langle P_\\tau^*, C \\rangle$ approximates squared **Wasserstein-2 distance** $W_2^2(\\mu, \\nu)$ [@mena2018sinkhorn; @lippe2025uvadlc]. A subtle bias arises at positive $\\tau$: $\\mathrm{OT}_\\tau(\\mu, \\mu) > 0$, so minimizing raw entropic OT shrinks generated clouds toward their mean; subtracting self-transport yields the debiased **Sinkhorn divergence** $S_\\tau(\\mu, \\nu) = \\mathrm{OT}_\\tau(\\mu, \\nu) - \\frac{1}{2}\\mathrm{OT}_\\tau(\\mu, \\mu) - \\frac{1}{2}\\mathrm{OT}_\\tau(\\nu, \\nu) \\ge 0$ [@lino2025dgn].",
      formula: "S_\\tau(\\mu, \\nu) = \\mathrm{OT}_\\tau(\\mu, \\nu) - \\frac{1}{2}\\mathrm{OT}_\\tau(\\mu, \\mu) - \\frac{1}{2}\\mathrm{OT}_\\tau(\\nu, \\nu)",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc", "lino2025dgn"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Hilbert Projective Metric and Geometric Contraction",
      category: "theory",
      markdown: "Sinkhorn-Knopp converges globally for every strictly positive kernel $K > 0$ by Birkhoff's theorem on positive linear operators. Measuring distance between scaling vectors in **Hilbert's projective metric** $d_H(x, y) = \\ln(\\max_i (x_i/y_i) / \\min_j (x_j/y_j))$, each row-column cycle contracts error by at least $\\lambda(K)^2 < 1$, where $\\lambda(K) = (\\sqrt{\\kappa} - 1)/(\\sqrt{\\kappa} + 1)$ depends on the kernel's maximum cross-ratio $\\kappa$ [@lippe2025uvadlc]. Taking $\\log_{10}$ turns geometric decay $\\lambda(K)^{2t}$ into the straight downward slope on the `Log10 Marginal Error` plot; note that sparse kernels with exact zeros can fail to converge unless total support holds.",
      formula: "d_H\\!\\left(u^{(t+1)}, u^*\\right) \\le \\lambda(K)^2\\, d_H\\!\\left(u^{(t)}, u^*\\right), \\quad \\lambda(K) < 1",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Bounding the Entropic Cost Gap via Maximum Entropy",
      category: "theory",
      markdown: "Because every doubly stochastic matrix $P \\in \\mathcal{B}_N$ has row entropies bounded between `0` (for a permutation) and $\\ln N$ (for uniform $P_{ij} = 1/N$), total entropy satisfies $0 \\le H(P) \\le N \\ln N$. Comparing optimality of $P_\\tau^*$ against the exact permutation $\\Pi^*$ gives $\\langle P_\\tau^*, C \\rangle - \\tau H(P_\\tau^*) \\le \\langle \\Pi^*, C \\rangle - \\tau H(\\Pi^*) = \\langle \\Pi^*, C \\rangle$, immediately yielding $0 \\le \\langle P_\\tau^*, C \\rangle - \\langle \\Pi^*, C \\rangle \\le \\tau N \\ln N$ [@lippe2025uvadlc]. Once $\\tau$ falls below the minimum suboptimal cost gap, convergence of the gap accelerates from linear $O(\\tau)$ to exponential $O(e^{-\\Delta/\\tau})$.",
      formula: "0 \\le \\langle P_\\tau^*, C \\rangle - \\langle \\Pi^*, C \\rangle \\le \\tau N \\ln N",
      citations: ["lippe2025uvadlc", "mena2018sinkhorn"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Log-Domain Numerical Stability via Log-Sum-Exp Shifts",
      category: "systems",
      markdown: "In naive multiplicative Sinkhorn ($a \\leftarrow \\mathbf{1} / (Kb)$), entries of $K_{ij} = \\exp(-C_{ij}/\\tau)$ underflow to exact `0.0` in IEEE `float32` as soon as $C_{ij}/\\tau > 88.7$, triggering `0/0 = NaN` divisions and destroying gradients [@lippe2025uvadlc]. Rewriting updates in log space via $u_i \\leftarrow -\\mathrm{LSE}_j(-C_{ij}/\\tau + v_j)$ subtracts the per-row maximum $m_i$ before exponentiating, keeping all intermediate exponentials in $(0, 1]$. On modern GPUs, fused log-sum-exp kernels avoid materializing large intermediate tensors and keep memory bandwidth tight even at $\\tau = 0.04$.",
      formula: "u_i^{(t+1)} = -\\left(m_i + \\log \\sum_{j=1}^N \\exp\\!\\left(-\\frac{C_{ij}}{\\tau} + v_j^{(t)} - m_i\\right)\\right)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Backpropagation Through Unrolled vs Implicit Sinkhorn Layers",
      category: "architecture",
      markdown: "Differentiating a Sinkhorn layer with respect to coordinates $A, B$ or cost matrix $C$ follows two systems strategies [@mena2018sinkhorn; @lippe2025uvadlc]. Unrolling $T$ log-domain iterations through standard autograd is simple and exact for finite $T$, yet activation memory scales as $O(T N^2)$ and degrades when $T$ is large. Alternatively, implicit differentiation applies the implicit function theorem directly to the converged fixed-point equations $P\\mathbf{1}=\\mathbf{1}, P^\\top\\mathbf{1}=\\mathbf{1}$, solving a single $2N \\times 2N$ Schur-complement linear system in $O(N^2)$ memory independent of $T$ (with the caveat that the forward pass must be converged accurately first).",
      formula: "\\frac{\\partial \\mathcal{L}}{\\partial C_{ij}} = \\sum_{k,l} \\frac{\\partial \\mathcal{L}}{\\partial P_{kl}} \\frac{\\partial P_{kl}}{\\partial C_{ij}}",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Smooth Gradient Flow Across Bipartite Assignment Ties",
      category: "theory",
      markdown: "At a geometric tie where two permutations $\\Pi^{(1)}$ and $\\Pi^{(2)}$ have identical total squared cost, the exact linear assignment map jumps discontinuously and lacks a derivative. Under entropic OT at $\\tau > 0$, the strictly concave entropy reward selects the unique maximum-entropy midpoint $\\frac{1}{2}\\Pi^{(1)} + \\frac{1}{2}\\Pi^{(2)}$ as $\\tau \\to 0^+$, interpolating continuously across the phase boundary with local Jacobian norm proportional to $1/\\tau$ [@mena2018sinkhorn]. This mirrors the exact bias-vs-gradient-sharpness tradeoff of Gumbel-Softmax in Lab D.5.",
      formula: "\\lim_{\\tau \\to 0^+} P_\\tau^*\\big|_{\\text{tie}} = \\frac{1}{2}\\Pi^{(1)} + \\frac{1}{2}\\Pi^{(2)}",
      citations: ["mena2018sinkhorn", "jang2017gumbel"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Why Cold Kernels Slow Down Contraction: Cross-Ratio Scaling",
      category: "systems",
      markdown: "The Hilbert contraction constant $\\lambda(K)$ approaches `1` exponentially fast as $\\tau \\to 0$ because the kernel cross-ratio scales as $\\kappa = \\max_{i,j,k,l} (K_{ij} K_{kl})/(K_{il} K_{kj}) \\sim \\exp(\\Delta C / \\tau)$, where $\\Delta C$ is the cost diameter [@lippe2025uvadlc]. Consequently, halving $\\tau$ can multiply the iterations required for `Row Error < 0.01` many times over. Production solvers resolve this stiffness with **epsilon-scaling** (continuation): warm-starting dual vectors $u, v$ at a large $\\tau$ where contraction is rapid, then annealing $\\tau$ geometrically across outer stages to reach sharp permutations with minimal GPU passes.",
      formula: "\\lambda(K) = \\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}, \\quad \\kappa = \\max_{i,j,k,l} \\frac{K_{ij} K_{kl}}{K_{il} K_{kj}} \\sim e^{\\Delta C / \\tau}",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Rounding Converged Couplings for Hard Test-Time Deployment",
      category: "systems",
      markdown: "During training, keeping $P$ slightly soft at converged low $\\tau$ maintains informative gradients into upstream perception encoders. At test time, robotics and detection pipelines require a strict one-to-one bijection without fractional splits, and greedy row-wise `argmax` can fail by assigning two rows to the same column whenever probabilities sit near a tie. Solving the linear assignment rounding $\\hat{\\Pi} = \\arg\\max_{\\Pi \\in \\mathcal{P}_N} \\langle \\Pi, \\log P_\\tau^* \\rangle$ guarantees a valid permutation vertex while inheriting representations trained smoothly through $\\mathcal{B}_N$ [@mena2018sinkhorn; @carion2020detr].",
      formula: "\\hat{\\Pi} = \\arg\\max_{\\Pi \\in \\mathcal{P}_N} \\langle \\Pi, \\log P_\\tau^* \\rangle",
      citations: ["mena2018sinkhorn", "carion2020detr"]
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
