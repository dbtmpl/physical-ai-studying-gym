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
      body: "Imagine five blue delivery drones (`A0` through `A4`) hovering above a warehouse yard with five landing pads (`B1` through `B4` in purple, plus a draggable orange pad `B0`). Every drone must claim a distinct pad so no two collide, and flying drone $i$ to pad $j$ incurs a travel penalty called the **squared distance cost**, written $C_{ij} = \\|A_i - B_j\\|_2^2$. A strict one-to-one assignment is encoded by a **permutation matrix**, a grid of `0`s and `1`s with exactly one `1` in every row and every column. Because permutation entries jump abruptly between `0` and `1`, their derivative is zero almost everywhere and blocks neural training.\n\nLook at the two panels on screen right now. On the left (top on mobile), dashed green lines trace the exact shortest one-to-one pairing, while translucent blue lines show a smooth transport plan. On the right (bottom on mobile), the top grid displays the $5 \\times 5$ coupling matrix $P$ with row-sum gauges on its right edge and column-sum gauges along its bottom edge. Below the grid sits the `Log10 Marginal Error` chart after just one balancing step. Next, we turn discrete permutations into a continuous geometric shape that welcomes gradients.",
      callout: "Hard permutation matrices sit at sharp discrete corners whose zero derivative prevents end-to-end gradient training.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-2",
      kicker: "Convex Hull",
      title: "The Birkhoff Polytope",
      body: "Slide 1 showed why rigid `0`-or-`1` assignments starve neural networks of slope information. To make matching smooth without breaking the conservation rules of our five drones, we relax each binary entry into a continuous fraction $P_{ij} \\ge 0$. Every row must still sum to `1.00` (each drone sends `100%` of its mass somewhere) and every column must still sum to `1.00` (each pad receives exactly one drone's worth of mass). A grid obeying both sum rules is called a **doubly stochastic matrix**.\n\nWhy is this relaxation so mathematically remarkable? The collection of all $N \\times N$ doubly stochastic matrices forms a bounded, convex geometric solid called the **Birkhoff polytope**, written $\\mathcal{B}_N$. According to the **Birkhoff-von Neumann theorem**, its sharp outer corners are precisely the discrete permutation matrices, and every interior point is a weighted average of valid one-to-one matchings. Notice on screen that after `10` steps every row and column gauge turns green at `1.00`, confirming that $P$ now sits squarely inside $\\mathcal{B}_5$. Next, we see how to steer $P$ smoothly toward the cheapest corner.",
      callout: "Every doubly stochastic matrix inside the Birkhoff polytope is a smooth blend of valid one-to-one permutations.",
      presetPatch: { tau: 0.35, iterations: 10, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-3",
      kicker: "Entropic OT",
      title: "Regularizing Optimal Transport with Temperature",
      body: "Slide 2 built a smooth convex arena $\\mathcal{B}_N$ around discrete permutations. Yet minimizing the pure linear travel cost $\\langle P, C \\rangle = \\sum_{i,j} P_{ij} C_{ij}$ over a polytope still slides straight into sharp corners, creating abrupt jumps whenever two matchings tie. **Entropic Optimal Transport** fixes those sharp corners by subtracting an entropy reward $\\tau H[P]$ (built from Shannon entropy in [Lab M.1](#lab=bayes-decision-kl-divergence)), scaled by a positive **temperature** dial $\\tau > 0$.\n\nWhat does subtracting $\\tau H[P]$ mean intuitively? Entropy measures how spread out a matrix is, so a warm temperature $\\tau = 0.45$ (shown right now) encourages each drone to split fractional probability across several nearby pads instead of committing blindly to one. That deliberate spreading makes the objective strictly convex and infinitely differentiable, yet it is a solver regularization artifact rather than extra physical distance. The extra travel penalty above the exact green assignment is measured by **Cost Gap**, which shrinks back toward zero as $\\tau$ cools. Next, we learn the fast iterative algorithm that computes this smooth matrix on GPUs.",
      callout: "Entropic temperature $\\tau$ trades smooth, strictly convex gradients against closeness to the exact discrete matching cost.",
      presetPatch: { tau: 0.45, iterations: 20, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-4",
      kicker: "Alternating Scaling",
      title: "Sinkhorn-Knopp Matrix Balancing",
      body: "Slide 3 defined the smooth entropic optimal transport problem, yet solving constrained convex programs with classical linear programming is slow and awkward to backpropagate through. The **Sinkhorn-Knopp algorithm** replaces combinatorial search with a remarkably simple loop. First, it builds a strictly positive **Gibbs kernel** $K_{ij} = \\exp(-C_{ij} / \\tau)$, which assigns large weight to close drone-pad pairs and tiny weight to distant pairs.\n\nNext, it alternates two elementary scaling sweeps: normalize every row so its entries sum to `1`, then normalize every column so its entries sum to `1`. Fixing column sums nudges row sums slightly off target, yet repeating both sweeps contracts the remaining imbalance geometrically on every pass, driving the purple `Log10 Marginal Error` curve straight downward on the right panel. Because raw exponentials underflow to zero when $\\tau$ is small, real implementations update dual log-scales $u$ and $v$ using log-sum-exp shifts. Next, we connect this differentiable matching engine to larger physical worlds.",
      callout: "Log-domain Sinkhorn scaling replaces combinatorial Hungarian search with fast, differentiable GPU matrix operations.",
      presetPatch: { tau: 0.15, iterations: 25, b0x: 0.22, b0y: 0.12 }
    },
    {
      id: "intro-5",
      kicker: "Connections",
      title: "From Discrete Choices to Graph Optimal Transport",
      body: "Slides 1 through 4 turned five-drone matching into a smooth, GPU-friendly layer. Why does this machinery appear across so many corners of modern Physical AI? It directly generalizes the single-winner simplex relaxation of [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling) from choosing one item to matching entire sets of objects, 3D keypoints, or bounding boxes one to one. Notice how relocating orange pad `B0` across the yard on screen right now triggers a clean reassignment while keeping smooth derivatives right across the switch.\n\nEven better, evaluating the converged transport cost $\\langle P^*, C \\rangle$ gives an entropic approximation to the squared **Wasserstein-2 distance**, a geometric metric that measures how much work it takes to morph one particle cloud into another. That same optimal transport distance powers distributional evaluation on turbulent fluid graphs in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2) and latent graph discovery in [Lab D.7](#lab=discrete-graph-sampling-nri-interaction-discovery). Next, you will take control of iteration count, temperature, and target geometry yourself.",
      callout: "Differentiable Sinkhorn matching links combinatorial assignment directly to Wasserstein transport across point clouds and graphs.",
      presetPatch: { tau: 0.08, iterations: 30, b0x: 0.72, b0y: 0.36 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Sinkhorn Iteration Convergence",
      body: "Start by observing why one single balancing round is not enough. Right now, Sinkhorn has completed only `1` pass: because the column sweep ran last, the bottom column-sum gauges are already green at `1.00`, yet that column division knocked the row sums out of alignment (visible as orange row gauges on the right edge of Matrix $P$). Below the matrix, the `Log10 Marginal Error` chart holds only a single starting purple dot.\n\nEach additional alternating pass pulls both marginals closer together under geometric contraction. Increase the Sinkhorn iteration budget until the error curve plunges cleanly downward, every row and column gauge turns green at `1.00`, and the coupling matrix rests firmly on the doubly stochastic Birkhoff polytope.",
      tryPrompt: "Run enough alternating row and column balancing steps to drive the matrix onto the doubly stochastic Birkhoff polytope with green marginal gauges.",
      presetPatch: { tau: 0.35, iterations: 1, b0x: 0.22, b0y: 0.12 },
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "You just watched Hilbert projective contraction balance a Gibbs kernel onto the Birkhoff polytope. Although each column normalization perturbs row sums slightly, alternating both projections shrinks the maximum marginal error exponentially per round, turning all orange row gauges green and collapsing `Log10 Marginal Error` steeply downward.",
      takeaway: "Repeating alternating row and column scaling contracts marginal imbalance exponentially onto the doubly stochastic Birkhoff polytope.",
      goal: {
        prompt: "Balance the Gibbs kernel onto the Birkhoff polytope with sufficient Sinkhorn iterations so every marginal gauge locks green.",
        hint: "Raise the Sinkhorn Steps slider steadily and watch both the orange row gauges turn green and the purple Log10 error curve plunge downward.",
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
        question: "After the very first Sinkhorn round (one row normalization followed by one column normalization), why are the column sums exact at `1.00` while the row sums still deviate?",
        options: [
          "Row normalization uses a different cost matrix than column normalization.",
          "Dividing each column by its sum rescales entries unevenly across rows, perturbing the row sums until repeated rounds converge.",
          "The Gibbs kernel starts with negative entries that violate probability rules.",
          "Log-domain updates skip row normalization during the first iteration."
        ],
        correctIndex: 1,
        hint: "Trace what happens to a row whose entries were scaled by five different column factors in the second half of the step.",
        explanation: "Each projection enforces one marginal constraint exactly while slightly disturbing the other. Because both projections contract under Hilbert's projective metric, iterating them drives both errors simultaneously to zero."
      }
    },
    {
      id: "step-2",
      title: "Entropic Temperature and Cost Gap",
      body: "Step 1 achieved clean doubly stochastic balance, yet balance alone does not guarantee an accurate discrete matching. Look at the live state right now: even with `20` converged iterations, a warm temperature causes the entropy reward $\\tau H[P]$ to dominate. Every drone spreads probability across multiple competing pads, creating a web of faded blue lines on the left and inflating `Cost Gap` (entropic transport cost minus exact green matching cost) above `1.2`.\n\nRemember that this blurry cost gap is a regularization artifact of warm $\\tau$, not physical drone motion. Quiet the entropy reward by adjusting Temperature until the blurry off-diagonal cells drain out, the blue coupling edges snap tightly onto the dashed green optimal permutation, and `Cost Gap` drops close to zero.",
      tryPrompt: "Quiet the entropy regularization until the blurred blue couplings collapse onto the dashed green optimal matching with a small cost gap.",
      presetPatch: { tau: 0.65, iterations: 20, b0x: 0.22, b0y: 0.12 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Annealing",
          title: "Closing the Entropic Gap",
          body: "In Step 1, you saw Sinkhorn steps enforce row and column conservation at a fixed blur level. Now focus on the objective being minimized: $\\langle P, C \\rangle - \\tau H[P]$. Here temperature $\\tau$ acts like a knob trading optimization smoothness against assignment sharpness.\n\nAt warm $\\tau$, maximizing entropy $H[P]$ pays a big bonus for spreading mass across several pads, leaving helpful smooth gradients early in neural training at the price of a large `Cost Gap`. As you cool $\\tau$ toward zero, dividing costs by $\\tau$ inside $\\exp(-C_{ij}/\\tau)$ magnifies even modest distance advantages, draining suboptimal cells to zero so $P$ settles onto an exact permutation vertex. Next, cool $\\tau$ and watch the web of faded blue lines snap onto the dashed green pairing.",
          callout: "Watch faded blue cross-edges disappear onto the dashed green optimal permutation as $\\tau$ cools."
        }
      ],
      visibleControls: ["tau", "iterations"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "You just closed the entropic regularization gap by cooling temperature. Dividing pairwise squared distances by a much smaller $\\tau$ magnifies the cost penalty of farther landing pads inside the Gibbs kernel, concentrating matrix mass onto a single bright cell per row and pulling entropic transport cost close to the exact discrete optimum.",
      takeaway: "Cooling temperature shrinks the entropic cost gap and collapses a blurry doubly stochastic plan onto an exact permutation corner.",
      goal: {
        prompt: "Sharpen the converged transport plan until it closely matches the exact green permutation with a small cost gap.",
        hint: "Lower Temperature tau leftward until Matrix P shows one bright blue cell per row and Cost Gap falls near zero.",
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
        question: "A 3D keypoint matcher uses converged Sinkhorn couplings at warm $\\tau = 0.70$, and its predicted correspondence weights spread thinly across many wrong keypoints. Why does cooling $\\tau$ fix this?",
        options: [
          "Cooling $\\tau$ removes the column-sum constraint so multiple keypoints can share one target.",
          "Cooling $\\tau$ weakens the entropy bonus and magnifies distance gaps inside $-C_{ij}/\\tau$, concentrating mass onto minimum-cost pairs.",
          "Cooling $\\tau$ changes the Euclidean distance matrix $C_{ij}$ itself.",
          "Cooling $\\tau$ increases `Cost Gap` so suboptimal matches are ignored."
        ],
        correctIndex: 1,
        hint: "Compare how strongly $-C_{ij}/\\tau$ penalizes a slightly farther keypoint when $\\tau$ is small versus large.",
        explanation: "Reducing $\\tau$ shrinks the entropy term $-\\tau H(P)$ and scales up cost differences in the Gibbs kernel, forcing $P$ away from the blurry interior toward the sharp minimum-cost permutation vertex."
      }
    },
    {
      id: "step-3",
      title: "Bipartite Matching and Permutation Switches",
      body: "Steps 1 and 2 kept every drone and landing pad frozen in space. In real perception and tracking, objects move continuously across the scene, forcing matchings to reorganize dynamically. Right now, orange pad `B0` sits near the top-left drone `A0`, so the dashed green optimal pairing links `A0` straight to `B0`.\n\nGrab the orange `B0` drag handle directly on the arena (or use the Target B0 position sliders) and move `B0` all the way from the left side across to the right side of the yard. Watch what happens right as `B0` crosses a geometric tie: the discrete green permutation jumps instantaneously to a brand-new pairing, while the blue Sinkhorn coupling smoothly shifts probability weight across competing cells so gradients never blow up.",
      tryPrompt: "Relocate orange pad B0 across the arena to the far right side to trigger a discrete assignment switch while observing smooth blue coupling transfer.",
      presetPatch: { tau: 0.08, iterations: 25, b0x: 0.22, b0y: 0.12 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Phase Transitions",
          title: "Continuous Drag, Discrete Reassignment",
          body: "Why do neural planners and object trackers embed unrolled Sinkhorn layers instead of calling a classical Hungarian solver inside the training loop? Whenever a moving target crosses a distance tie, a hard Hungarian solver jumps instantaneously from one discrete permutation corner to another.\n\nThat sudden jump leaves zero derivative everywhere away from the boundary and an undefined spike right on the boundary, making gradient-based learning blind to nearby rearrangements. Unrolled Sinkhorn iterations keep mass smoothly shared across competing matrix entries right through the tie, providing informative slopes that guide predicted 3D positions smoothly across assignment flips. Next, drag `B0` across the yard and watch the discrete green snap versus the smooth blue blend.",
          callout: "Drag orange `B0` across the yard to contrast abrupt green permutation flips against smooth blue Sinkhorn transitions."
        }
      ],
      visibleControls: ["b0x", "b0y", "tau"],
      visibleLayers: ["coupling"],
      focusHandles: ["b0"],
      whyExplanation: "You just triggered a geometric assignment phase transition by moving target geometry across a distance tie. Relocating pad `B0` to the right side recomputes every squared distance in column 0 of $C$, causing the discrete optimal pairing to swap partners abruptly while the smooth Sinkhorn matrix transfers probability continuously across rows.",
      takeaway: "Unrolled Sinkhorn layers preserve smooth, non-zero gradients straight through discrete assignment flips as objects move.",
      goal: {
        prompt: "Move orange pad B0 across the yard into the right-hand region so the optimal matching reorganizes around its new position.",
        hint: "Drag the orange `B0` handle (or slide Target B0 X) well past the center line toward the right cluster of drones.",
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
        question: "While tracking five moving robots with an optimal transport matcher, what physical event causes the exact optimal permutation to flip suddenly?",
        options: [
          "Random Gumbel noise injected into the distance matrix $C$.",
          "A crossing where an alternative pairing achieves a lower total sum of squared distances across all five robots.",
          "Overflow of the Sinkhorn iteration counter inside the GPU loop.",
          "Violation of the non-negativity condition $P_{ij} \\ge 0$."
        ],
        correctIndex: 1,
        hint: "Remember that the exact optimal assignment minimizes the global sum $\\sum_i C_{i, \\pi(i)}$ over all $5! = 120$ permutations.",
        explanation: "As a target moves, pairwise squared distances change continuously. The discrete optimal permutation switches instantaneously whenever a different global pairing beats the old pairing's total squared distance."
      }
    },
    {
      id: "step-4",
      title: "Sharp Doubly Stochastic Convergence",
      body: "Steps 1 and 2 revealed two separate levers, iteration count and temperature, and now you will confront how they fight each other numerically. Starting with a moderate temperature and only `2` Sinkhorn rounds, the matrix is barely balanced and still blurry. If you cool temperature sharply without increasing the iteration budget, entries of the Gibbs kernel $\\exp(-C_{ij}/\\tau)$ stretch across many orders of magnitude and make each Sinkhorn pass contract much more slowly.\n\nThis slowdown is a classic numerical stiffness effect of cold kernels. Configure a sharp, near-permutation coupling that simultaneously holds tight doubly stochastic balance, driving `Row Error` below `0.01` and locking every marginal gauge green at `1.00`.",
      tryPrompt: "Configure a cold, near-permutation transport matrix that remains tightly balanced on the Birkhoff polytope with green marginal gauges.",
      presetPatch: { tau: 0.25, iterations: 2, b0x: 0.56, b0y: 0.16 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stiff Scaling",
          title: "Balancing Cold Kernels Needs More Steps",
          body: "Step 2 showed that cooling $\\tau$ pulls $P$ toward a sharp permutation corner, yet cold temperatures carry a hidden computational bill. When $\\tau$ is tiny, the ratio between the largest and smallest entries of the Gibbs kernel $K_{ij} = \\exp(-C_{ij}/\\tau)$ grows exponentially wide.\n\nIn Hilbert's projective geometry, that huge dynamic range pushes the contraction factor closer to `1`, meaning each Sinkhorn pass removes a smaller fraction of marginal error. Stopping after just a few iterations at cold $\\tau$ therefore leaves broken row sums and distorted gradients. Practical GPU pipelines pair low temperatures with enough log-domain iterations (or warm-started temperature annealing) so every row and column gauge locks cleanly onto `1.00`. Next, tune both levers together.",
          callout: "Cold kernels contract more slowly, so sharp matchings demand both low $\\tau$ and enough Sinkhorn iterations."
        }
      ],
      visibleControls: ["iterations", "tau"],
      visibleLayers: ["coupling", "matrix"],
      whyExplanation: "You just resolved the stiffness tradeoff between entropic sharpness and balancing convergence. Cold Gibbs kernels span vast numerical ratios that slow each projective contraction step, so pairing low temperature with a generous iteration budget gives log-domain scaling enough rounds to pull `Row Error` below `0.01` while keeping couplings sharp.",
      takeaway: "Sharp, low-temperature Sinkhorn plans contract more slowly and require higher iteration counts to stay accurately doubly stochastic.",
      goal: {
        prompt: "Achieve a sharp low-temperature matching that stays accurately doubly stochastic with every marginal gauge green.",
        hint: "Cool Temperature tau into the sharp permutation regime, then raise Sinkhorn Steps enough to drive Row Error cleanly under `0.01`.",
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
        question: "Which classical theorem guarantees that every doubly stochastic matrix $P \\in \\mathcal{B}_N$ is a convex combination of discrete permutation matrices?",
        options: [
          "The Birkhoff-von Neumann Theorem.",
          "The Cayley-Hamilton Theorem.",
          "The Central Limit Theorem.",
          "The Cauchy-Schwarz Inequality."
        ],
        correctIndex: 0,
        hint: "Look at the name of the polytope $\\mathcal{B}_N$ whose extreme vertices are permutation matrices.",
        explanation: "The Birkhoff-von Neumann theorem proves that the extreme points of the Birkhoff polytope $\\mathcal{B}_N$ are precisely the $N!$ permutation matrices, so interior points smoothly interpolate discrete assignments."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Polytope Geometry",
      kicker: "Foundations",
      question: "A differentiable matching layer constrains its $N \\times N$ non-negative output matrix $P$ so that every row sums to `1` and every column sums to `1`. What convex geometric object do all such matrices form?",
      options: [
        "The $(N-1)$-dimensional probability simplex.",
        "The orthogonal rotation group $O(N)$.",
        "The Birkhoff polytope $\\mathcal{B}_N$, whose vertices are permutation matrices.",
        "The hyperbolic Poincare disk."
      ],
      correctIndex: 2,
      hint: "Its sharp corners correspond to the $N!$ discrete one-to-one assignments.",
      explanation: "Non-negative matrices with unit row and column sums are doubly stochastic matrices, which form the Birkhoff polytope $\\mathcal{B}_N$, the exact convex hull of all $N \\times N$ permutation matrices."
    },
    {
      id: "quiz-2",
      title: "Entropic Regularization",
      kicker: "Optimization",
      question: "Why does Entropic Optimal Transport subtract $\\tau H(P)$ from the linear transport cost $\\langle P, C \\rangle$ over the Birkhoff polytope?",
      options: [
        "Negative entropy makes the objective strictly convex and smoothly differentiable with a unique solution.",
        "It guarantees that `Cost Gap` equals zero at every positive temperature.",
        "It eliminates the need for row and column sum constraints.",
        "It forces all entries of $P$ to remain exact integers `0` or `1`."
      ],
      correctIndex: 0,
      hint: "Think about what happens to sharp linear-programming corners when you add a strictly convex smooth term.",
      explanation: "Because $-H(P)$ is strictly convex, subtracting $\\tau H(P)$ smooths away flat faces and sharp corners, producing a unique optimal coupling that varies differentiably with the cost matrix $C$."
    },
    {
      id: "quiz-3",
      title: "Sinkhorn Updates",
      kicker: "Algorithm",
      question: "How does the log-domain Sinkhorn-Knopp algorithm project a positive Gibbs kernel $K_{ij} = \\exp(-C_{ij}/\\tau)$ onto the Birkhoff polytope without numerical underflow?",
      options: [
        "By inverting $K$ once with Gaussian elimination.",
        "By sorting every column of $C$ independently from smallest to largest.",
        "By replacing $K$ with $K + K^\\top$ and dividing by its trace.",
        "By alternating row and column log-sum-exp shifts on dual vectors $u$ and $v$."
      ],
      correctIndex: 3,
      hint: "Recall the two alternating projections performed in log space.",
      explanation: "Sinkhorn-Knopp alternates log-sum-exp updates on row duals $u$ and column duals $v$, keeping exponentials numerically stable at cold $\\tau$ while contracting marginal error exponentially."
    },
    {
      id: "quiz-4",
      title: "Zero Temperature Limit",
      kicker: "Limits",
      question: "Suppose you run Sinkhorn-Knopp to full convergence while annealing temperature $\\tau \\to 0^+$ on a point cloud with a unique shortest pairing. What happens to the coupling matrix $P$ and the required iteration count?",
      options: [
        "Every entry approaches $1/N$, and convergence becomes instantaneous in one step.",
        "$P$ concentrates onto the exact minimum-cost permutation vertex, while colder kernels slow contraction and demand more iterations.",
        "Row sums diverge to infinity while column sums stay at `1`.",
        "$P$ becomes skew-symmetric with negative off-diagonal entries."
      ],
      correctIndex: 1,
      hint: "Combine the zero-entropy limit with the numerical stiffness you observed in Step 4.",
      explanation: "As $\\tau \\to 0^+$, the entropy bonus vanishes so $P$ collapses onto the exact optimal permutation, yet the wide dynamic range of $\\exp(-C_{ij}/\\tau)$ slows Hilbert contraction and requires more Sinkhorn steps."
    },
    {
      id: "quiz-5",
      title: "Why Use Sinkhorn in Deep Nets",
      kicker: "Applications",
      question: "Why do neural matching architectures frequently unroll Sinkhorn layers during training instead of backpropagating through a classical Hungarian matching solver?",
      options: [
        "Sinkhorn layers avoid computing pairwise distances between objects.",
        "Hungarian solvers cannot solve $5 \\times 5$ assignment problems accurately.",
        "Unrolled Sinkhorn passes are fully differentiable and parallelize cleanly across GPU batches.",
        "Sinkhorn layers guarantee zero marginal error after a single iteration."
      ],
      correctIndex: 2,
      hint: "Compare hard combinatorial branching against smooth matrix log-sum-exp loops during backpropagation.",
      explanation: "Classical Hungarian matching involves non-differentiable branching and zero slopes away from ties, whereas unrolled Sinkhorn iterations compose smooth GPU tensor operations that propagate gradients end to end."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "The Linear Assignment Problem and Permutation Matrices",
      category: "theory",
      markdown: "Matching $N$ sources to $N$ targets at minimum squared distance solves $\\min_{\\Pi \\in \\mathcal{P}_N} \\langle \\Pi, C \\rangle$, where $\\mathcal{P}_N$ is the finite set of $N!$ binary permutation matrices. Classical algorithms like the Hungarian (Kuhn-Munkres) method find exact solutions in $O(N^3)$ time [@carion2020detr], yet because $\\mathcal{P}_N$ is discrete, $\\partial \\Pi^* / \\partial C = 0$ almost everywhere and no gradient can flow back into learned feature coordinates or cost predictors [@mena2018sinkhorn].",
      formula: "\\Pi^* = \\arg\\min_{\\Pi \\in \\mathcal{P}_N} \\sum_{i=1}^N \\sum_{j=1}^N \\Pi_{ij} C_{ij}, \\quad |\\mathcal{P}_N| = N!",
      citations: ["mena2018sinkhorn", "carion2020detr"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Birkhoff-von Neumann Theorem and Polytope Dimension",
      category: "theory",
      markdown: "Relaxing $\\Pi_{ij} \\in \\{0, 1\\}$ to $P_{ij} \\ge 0$ with $P\\mathbf{1} = \\mathbf{1}$ and $P^\\top \\mathbf{1} = \\mathbf{1}$ defines the **Birkhoff polytope** $\\mathcal{B}_N$, which lives in an $(N-1)^2$-dimensional affine subspace of $\\mathbb{R}^{N \\times N}$. The Birkhoff-von Neumann theorem proves that $\\mathcal{B}_N = \\mathrm{conv}(\\mathcal{P}_N)$, so every extreme vertex of this convex polytope is an integral permutation matrix [@mena2018sinkhorn; @lippe2025uvadlc]. Consequently, a linear cost minimized over $\\mathcal{B}_N$ always attains its optimum at a discrete permutation.",
      formula: "\\mathcal{B}_N = \\mathrm{conv}(\\mathcal{P}_N) = \\left\\{ P \\ge 0 : P\\mathbf{1} = \\mathbf{1},\\; P^\\top \\mathbf{1} = \\mathbf{1} \\right\\}",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Dual Formulation of Entropic Optimal Transport",
      category: "theory",
      markdown: "Adding Shannon entropy $H(P) = -\\sum_{i,j} P_{ij} \\ln P_{ij}$ turns the linear assignment problem into the strictly convex program $\\min_{P \\in \\mathcal{B}_N} \\langle P, C \\rangle - \\tau H(P)$ [@mena2018sinkhorn; @lippe2025uvadlc]. Forming the Lagrangian with row multipliers $\\alpha_i$ and column multipliers $\\beta_j$ and setting $\\partial \\mathcal{L}/\\partial P_{ij} = 0$ reveals the unique optimal coupling form $P_{ij}^* = \\exp(u_i) \\exp(-C_{ij}/\\tau) \\exp(v_j)$, directly motivating diagonal matrix scaling.",
      formula: "P_{ij}^* = e^{u_i} K_{ij} e^{v_j}, \\quad K_{ij} = \\exp\\!\\left(-\\frac{C_{ij}}{\\tau}\\right)",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Gumbel-Sinkhorn Distributions Over Latent Permutations",
      category: "architecture",
      markdown: "Mena et al. (2018) [@mena2018sinkhorn] combined Gumbel noise with unrolled Sinkhorn-Knopp normalization to define differentiable stochastic distributions over permutations, extending Gumbel-Softmax from the simplex to the Birkhoff polytope. Perturbing a learned affinity matrix $X$ by i.i.d. Gumbel entries $G$ and running $\\ell$ alternating log-domain normalizations produces soft permutation samples $S((X + G)/\\tau)$ used in sorting, jigsaw reassembly, and object correspondence.",
      formula: "S(X / \\tau) = \\lim_{\\ell \\to \\infty} (\\mathcal{T}_c \\circ \\mathcal{T}_r)^\\ell \\!\\left(\\exp(X / \\tau)\\right)",
      citations: ["mena2018sinkhorn", "jang2017gumbel"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Bridge to Entropic Wasserstein-2 Transport Distances",
      category: "theory",
      markdown: "When $C_{ij} = \\|A_i - B_j\\|_2^2$ measures squared Euclidean distance between two empirical point clouds $\\mu = \\frac{1}{N}\\sum_i \\delta_{A_i}$ and $\\nu = \\frac{1}{N}\\sum_j \\delta_{B_j}$, the scaled transport cost $\\frac{1}{N}\\langle P_\\tau^*, C \\rangle$ approximates the squared **Wasserstein-2 distance** $W_2^2(\\mu, \\nu)$ [@mena2018sinkhorn; @lippe2025uvadlc]. Debiasing with self-transport terms yields the **Sinkhorn divergence**, a positive-definite loss widely used to compare multimodal particle distributions in physical generative models [@lino2025dgn].",
      formula: "W_{2,\\tau}^2(\\mu, \\nu) = \\frac{1}{N}\\langle P_\\tau^*, C \\rangle",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc", "lino2025dgn"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Hilbert Projective Metric and Geometric Contraction",
      category: "theory",
      markdown: "Sinkhorn-Knopp is guaranteed to converge for every strictly positive kernel $K > 0$ by Birkhoff's theorem on positive operators. Measuring distance between scaling vectors in **Hilbert's projective metric** $d_H(x, y) = \\ln(\\max_i (x_i/y_i) / \\min_j (x_j/y_j))$, each row-column cycle contracts error by at most $\\lambda(K)^2 < 1$, where $\\lambda(K) = (\\sqrt{\\kappa} - 1)/(\\sqrt{\\kappa} + 1)$ depends on the kernel's maximum cross-ratio $\\kappa$ [@lippe2025uvadlc]. That yields the straight downward line seen on the `Log10 Marginal Error` plot.",
      formula: "d_H\\!\\left(u^{(t+1)}, u^*\\right) \\le \\lambda(K)^2\\, d_H\\!\\left(u^{(t)}, u^*\\right), \\quad \\lambda(K) < 1",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Bounding the Entropic Cost Gap via Maximum Entropy",
      category: "theory",
      markdown: "Because every doubly stochastic matrix $P \\in \\mathcal{B}_N$ has row entropies bounded between `0` (for a permutation) and $\\ln N$ (for the uniform matrix $P_{ij} = 1/N$), its total entropy satisfies $0 \\le H(P) \\le N \\ln N$. Comparing optimality of $P_\\tau^*$ against the exact permutation $\\Pi^*$ immediately bounds the entropic cost gap: $0 \\le \\langle P_\\tau^*, C \\rangle - \\langle \\Pi^*, C \\rangle \\le \\tau N \\ln N$ [@lippe2025uvadlc]. Cooling $\\tau$ therefore closes the cost gap linearly in the worst case and exponentially once costs separate.",
      formula: "0 \\le \\langle P_\\tau^*, C \\rangle - \\langle \\Pi^*, C \\rangle \\le \\tau N \\ln N",
      citations: ["lippe2025uvadlc", "mena2018sinkhorn"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Log-Domain Numerical Stability via Log-Sum-Exp Shifts",
      category: "systems",
      markdown: "In naive multiplicative Sinkhorn ($a \\leftarrow \\mathbf{1} / (Kb)$), entries of $K_{ij} = \\exp(-C_{ij}/\\tau)$ underflow to exact `0.0` in IEEE `float32` as soon as $C_{ij}/\\tau > 88$, triggering `0/0 = NaN` divisions [@lippe2025uvadlc]. Rewriting the updates in log space via $u_i \\leftarrow -\\mathrm{LSE}_j(-C_{ij}/\\tau + v_j)$ subtracts the row maximum before exponentiating, keeping gradients finite and accurate even at cold temperatures like $\\tau = 0.04$.",
      formula: "u_i^{(t+1)} = -\\left(m_i + \\log \\sum_{j=1}^N \\exp\\!\\left(-\\frac{C_{ij}}{\\tau} + v_j^{(t)} - m_i\\right)\\right)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Backpropagation Through Unrolled vs Implicit Sinkhorn Layers",
      category: "architecture",
      markdown: "Differentiating a Sinkhorn layer with respect to point coordinates $A, B$ or cost matrix $C$ can follow two routes [@mena2018sinkhorn; @lippe2025uvadlc]. Unrolling $T$ log-domain iterations through standard autograd is simple and exact for finite $T$, though memory scales as $O(T N^2)$. Alternatively, implicit differentiation applies the implicit function theorem directly to the converged fixed-point equations $P\\mathbf{1}=\\mathbf{1}, P^\\top\\mathbf{1}=\\mathbf{1}$, computing exact gradients in $O(N^2)$ memory regardless of iteration count.",
      formula: "\\frac{\\partial \\mathcal{L}}{\\partial C_{ij}} = \\sum_{k,l} \\frac{\\partial \\mathcal{L}}{\\partial P_{kl}} \\frac{\\partial P_{kl}}{\\partial C_{ij}}",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Smooth Gradient Flow Across Bipartite Assignment Ties",
      category: "theory",
      markdown: "At a geometric tie where two permutations $\\Pi^{(1)}$ and $\\Pi^{(2)}$ have identical total squared cost, the exact matching map jumps discontinuously and its derivative fails to exist. Under entropic OT at temperature $\\tau > 0$, the converged matrix places equal weight $\\approx 0.5$ on both competing cycles right at the tie, smoothly interpolating across the phase boundary with bounded Jacobian norm proportional to $1/\\tau$ [@mena2018sinkhorn]. This mirrors the temperature-smoothness tradeoff of Gumbel-Softmax in Lab D.5.",
      formula: "\\lim_{\\tau \\to 0^+} P_\\tau^*\\big|_{\\text{tie}} = \\frac{1}{2}\\Pi^{(1)} + \\frac{1}{2}\\Pi^{(2)}",
      citations: ["mena2018sinkhorn", "jang2017gumbel"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Why Cold Kernels Slow Down Contraction: Cross-Ratio Scaling",
      category: "systems",
      markdown: "The Hilbert contraction constant $\\lambda(K)$ approaches `1` exponentially fast as $\\tau \\to 0$ because the kernel cross-ratio scales as $\\kappa \\sim \\exp(\\Delta C / \\tau)$, where $\\Delta C$ is the cost diameter [@lippe2025uvadlc]. Consequently, halving $\\tau$ can multiply the number of iterations needed to reach `Row Error < 0.01`. Production solvers use **epsilon-scaling** (warm-starting dual vectors $u, v$ from a larger $\\tau$ and cooling in stages) to achieve sharp permutations with far fewer total GPU passes.",
      formula: "\\lambda(K) = \\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}, \\quad \\kappa = \\max_{i,j,k,l} \\frac{K_{ij} K_{kl}}{K_{il} K_{kj}} \\sim e^{\\Delta C / \\tau}",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Rounding Converged Couplings for Hard Test-Time Deployment",
      category: "systems",
      markdown: "During training, keeping $P$ slightly soft at converged low $\\tau$ preserves useful gradient flow into upstream perception encoders. At test time, robotics and detection pipelines often require a strict one-to-one assignment without fractional splits. Applying a fast exact linear assignment solver (or greedy matching when $P$ is already near-binary) to the converged Sinkhorn matrix yields an exact permutation vertex while inheriting the feature representations trained smoothly through $\\mathcal{B}_N$ [@mena2018sinkhorn; @carion2020detr].",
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
