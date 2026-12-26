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
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeNriDiscreteGraphSampling } from "../../sim/discreteSamplingCore";

export interface LabD7Sim {
  view: "trajectories" | "tradeoff";
  temperature: number;
  klSparsityWeight: number;
  numRolloutSteps: number;
  noiseLevel: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "trajectories",
  temperature: 0.5,
  klSparsityWeight: 0.15,
  numRolloutSteps: 30,
  noiseLevel: 0.05
};

const EDGE_PAIRS: [number, number][] = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3]
];

function toSimParams(params: LabParams): LabD7Sim {
  const viewRaw = String(params.view ?? "trajectories");
  const view: "trajectories" | "tradeoff" = viewRaw === "tradeoff" ? "tradeoff" : "trajectories";
  const temperature = clamp(Number(params.temperature ?? 0.5), 0.1, 3.0);
  const klSparsityWeight = clamp(Number(params.klSparsityWeight ?? 0.15), 0.0, 1.5);
  const numRolloutSteps = clamp(Math.round(Number(params.numRolloutSteps ?? 30)), 10, 80);
  const noiseLevel = clamp(Number(params.noiseLevel ?? 0.05), 0.0, 0.6);
  const lastParamsKey = `${view}|${temperature.toFixed(2)}|${klSparsityWeight.toFixed(2)}|${numRolloutSteps}|${noiseLevel.toFixed(2)}`;
  return {
    view,
    temperature,
    klSparsityWeight,
    numRolloutSteps,
    noiseLevel,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabD7Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function isCompactTrackPanel(panel: { w: number; h: number }): boolean {
  return panel.h < 145 || panel.w < 260;
}

function getHandleTrack(panel: { x: number; y: number; w: number; h: number }): {
  x0: number;
  x1: number;
  y: number;
  compact: boolean;
} {
  const compact = isCompactTrackPanel(panel);
  if (compact) {
    const x0 = panel.x + 16;
    const x1 = Math.max(x0 + 24, panel.x + panel.w - 82);
    const y = panel.y + panel.h - 9;
    return { x0, x1, y, compact };
  }
  const padX = Math.min(40, Math.max(24, panel.w * 0.12));
  const x0 = panel.x + padX;
  const x1 = Math.max(x0 + 24, panel.x + panel.w - padX);
  const y = panel.y + panel.h - 16;
  return { x0, x1, y, compact };
}

const LabD7Inspector: React.FC<LabInspectorProps<LabD7Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "trajectories", label: "Trajectories & Graph" },
        { key: "tradeoff", label: "Temp & Rollout MSE" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 8px",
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Gumbel Temp tau: ${p.temperature.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.1,
        max: 3.0,
        step: 0.05,
        value: p.temperature,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("temperature", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Sparsity KL Weight: ${p.klSparsityWeight.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 1.5,
        step: 0.05,
        value: p.klSparsityWeight,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("klSparsityWeight", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Rollout Horizon: ${p.numRolloutSteps}`),
      React.createElement("input", {
        type: "range",
        min: 10,
        max: 80,
        step: 5,
        value: p.numRolloutSteps,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numRolloutSteps", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    )
  );
};

export const labD7DiscreteGraphSamplingNri: LabDefinition<LabD7Sim> = {
  slug: "discrete-graph-sampling-nri-interaction-discovery",
  code: "D.7",
  pillarId: "gen_diffusion",
  title: "Discrete Graph Sampling & Neural Relational Inference",
  shortTitle: "NRI Graph Sampling",
  subtitle: "Inferring hidden physical spring graphs from particle trajectories via Concrete Gumbel-Softmax edges and sparse KL priors.",
  tags: ["ML Architecture", "Physics Theory"],
  previewKind: "nri-graph",
  controlsSummary: "Switch between trajectory graph discovery and rollout MSE tradeoff views, tune Gumbel temperature tau, sparsity KL weight, rollout horizon, and observation noise.",
  landmarkPapers: ["kipf2018nri", "jang2017gumbel", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "Trajectories & Graph", value: "trajectories" },
        { label: "Temp & Rollout MSE", value: "tradeoff" }
      ]
    },
    {
      kind: "slider",
      key: "temperature",
      label: "Gumbel Temp tau",
      min: 0.1,
      max: 3.0,
      step: 0.05
    },
    {
      kind: "slider",
      key: "klSparsityWeight",
      label: "Sparsity KL Weight",
      min: 0.0,
      max: 1.5,
      step: 0.05
    },
    {
      kind: "slider",
      key: "numRolloutSteps",
      label: "Rollout Horizon",
      min: 10,
      max: 80,
      step: 5
    },
    {
      kind: "slider",
      key: "noiseLevel",
      label: "Observation Noise",
      min: 0.0,
      max: 0.6,
      step: 0.05
    }
  ],

  presets: [
    {
      id: "clean-chain-discovery",
      label: "Clean Chain Discovery",
      description: "Low-noise coupled motion where the NRI encoder recovers the exact 3-edge chain.",
      params: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.2, numRolloutSteps: 40, noiseLevel: 0.05 }
    },
    {
      id: "hot-concrete-blur",
      label: "Hot Concrete Blur",
      description: "High Gumbel temperature leaves edges fractional and increases trajectory drift.",
      params: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 40, noiseLevel: 0.05 }
    },
    {
      id: "noisy-phantom-edges",
      label: "Noisy Phantom Edges",
      description: "Observation noise with zero sparsity penalty admits false-positive springs.",
      params: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 }
    },
    {
      id: "sparse-nri-optimum",
      label: "Sparse NRI Optimum",
      description: "Balanced sparsity KL penalty prunes phantom springs while preserving true rollout dynamics.",
      params: { view: "tradeoff", temperature: 0.3, klSparsityWeight: 0.45, numRolloutSteps: 50, noiseLevel: 0.2 }
    }
  ],

  initSim: (params: LabParams): LabD7Sim => toSimParams(params),
  resetSim: (sim: LabD7Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD7Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTrack = getHandleTrack(panels.left);
    const rightTrack = getHandleTrack(panels.right);
    const tempFrac = clamp((state.sim.temperature - 0.1) / 2.9, 0, 1);
    const klFrac = clamp(state.sim.klSparsityWeight / 1.5, 0, 1);
    return [
      {
        id: "temp-handle",
        x: leftTrack.x0 + tempFrac * (leftTrack.x1 - leftTrack.x0),
        y: leftTrack.y,
        radius: leftTrack.compact ? 7 : 10,
        label: `tau: ${state.sim.temperature.toFixed(2)}`
      },
      {
        id: "kl-handle",
        x: rightTrack.x0 + klFrac * (rightTrack.x1 - rightTrack.x0),
        y: rightTrack.y,
        radius: rightTrack.compact ? 7 : 10,
        label: `KL: ${state.sim.klSparsityWeight.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD7Sim) => {
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    if (handleId === "temp-handle") {
      const track = getHandleTrack(panels.left);
      const frac = clamp((pointer.x - track.x0) / Math.max(1, track.x1 - track.x0), 0, 1);
      const nextTemp = Number(clamp(0.1 + frac * 2.9, 0.1, 3.0).toFixed(2));
      const next = toSimParams({
        ...pointer.params,
        view: sim.view,
        temperature: nextTemp,
        klSparsityWeight: sim.klSparsityWeight,
        numRolloutSteps: sim.numRolloutSteps,
        noiseLevel: sim.noiseLevel
      });
      Object.assign(sim, next);
      pointer.setParam?.("temperature", next.temperature);
    } else if (handleId === "kl-handle") {
      const track = getHandleTrack(panels.right);
      const frac = clamp((pointer.x - track.x0) / Math.max(1, track.x1 - track.x0), 0, 1);
      const nextKl = Number(clamp(frac * 1.5, 0.0, 1.5).toFixed(2));
      const next = toSimParams({
        ...pointer.params,
        view: sim.view,
        temperature: sim.temperature,
        klSparsityWeight: nextKl,
        numRolloutSteps: sim.numRolloutSteps,
        noiseLevel: sim.noiseLevel
      });
      Object.assign(sim, next);
      pointer.setParam?.("klSparsityWeight", next.klSparsityWeight);
    }
  },

  getHud: (sim: LabD7Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeNriDiscreteGraphSampling({
      temperature: sim.temperature,
      klSparsityWeight: sim.klSparsityWeight,
      numRolloutSteps: sim.numRolloutSteps,
      noiseLevel: sim.noiseLevel,
      seed: 42
    });
    return [
      { label: "Edge F1", value: res.edgeF1.toFixed(2), tone: res.edgeF1 >= 0.95 ? "green" : "orange" },
      { label: "Graph Sparsity", value: `${res.sparsityPct.toFixed(1)}%`, tone: "purple" },
      { label: "NRI Rollout MSE", value: res.rolloutMse.toFixed(4), tone: res.rolloutMse < 0.02 ? "blue" : "orange" },
      { label: "Dense Graph MSE", value: res.fullyConnectedMse.toFixed(4), tone: "red" }
    ];
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Hidden Interactions",
      title: "Discovering Invisible Springs From Motion Alone",
      body: "Four blue particles (`P0` to `P3`) move across a plane under a hidden 3-spring **Hookean chain** linking `(0,1)`, `(1,2)`, and `(2,3)`, where force scales with stretch from rest length $r_0$. **Neural Relational Inference (NRI)** models this as a **graph-latent VAE** ([Lab D.2](#lab=vae-hierarchical-iwae-flow-priors)). Its encoder scores all $\\binom{4}{2} = 6$ pairs as posterior probabilities, samples spring switches, and drives a decoder rolling dashed orange trails forward. Left (top) plots trails and green true links above a temperature handle; right (bottom) shows pair bars above a KL sparsity handle.",
      callout: "Correlated pairwise accelerations let the NRI encoder uncover hidden discrete spring links.",
      presetPatch: { view: "trajectories", temperature: 0.5, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 }
    },
    {
      id: "intro-2",
      kicker: "Concrete Edges",
      title: "Sampling Discrete Adjacency With Gumbel-Softmax",
      body: "Hard thresholding an encoder score into `0` or `1` kills gradients, just like `argmax`. NRI therefore samples each edge switch with the **Binary Concrete (Gumbel-Softmax)** distribution from [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling): $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0) / \\tau) \\in (0, 1)$, where $\\sigma$ is the logistic sigmoid, $\\ell_{ij}$ is the edge logit, and $g_0, g_1$ are independent Gumbel draws. Hot temperature $\\tau = 2.20$ creates a wide **discretization gap**, leaving fractional edges near `0.5` that leak phantom pulls during rollouts. Cooling $\\tau$ snaps switches near binary `0` or `1` while steepening the $1/\\tau$ gradient slope.",
      callout: "Temperature τ balances crisp binary edge switches against smooth 1/τ pathwise gradients.",
      presetPatch: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 }
    },
    {
      id: "intro-3",
      kicker: "Sparse Latent Graphs",
      title: "Pruning Phantom Springs With a KL Prior",
      body: "When observation sensors add noise to positions and velocities, uncoupled pairs show accidental correlations. Those correlations trick an unregularized encoder into activating red false-positive **phantom springs** like `(0,2)`. We score topology with **Edge F1**, the harmonic mean of precision and recall against the true green chain (`1.00` means exact recovery). Adding a **KL sparsity penalty** toward a sparse **Bernoulli prior** (`p_0 = 0.15`, assuming most pairs lack springs) pushes fake edges below `0.50` while keeping real springs intact.",
      callout: "A sparse Bernoulli KL prior trims noise-induced phantom edges and restores Edge F1 to 1.00.",
      presetPatch: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 }
    },
    {
      id: "intro-4",
      kicker: "Physical Rollouts",
      title: "Sparse Message Passing vs Dense Baselines",
      body: "Once the latent graph is sampled, the NRI decoder simulates future motion through **message passing**, summing spring force messages only across active edges. Compare that sparse 3-edge chain against a dense **all-to-all GNN baseline** that connects all six pairs indiscriminately. Phantom springs between non-interacting bodies inject systematic error at every time step, compounding drift and causing spectral mixing and oversmoothing explored in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing). Discovering the true sparse graph cuts 50-step rollout MSE more than tenfold below the red dense bar.",
      callout: "Inferring sparse topology cuts long-horizon rollout MSE far below dense all-to-all baselines.",
      presetPatch: { view: "tradeoff", temperature: 0.3, klSparsityWeight: 0.45, numRolloutSteps: 50, noiseLevel: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Observe Coupled Motion & Hidden Chain Edges",
      body: "In the left panel, particles `P0`, `P1`, `P2`, and `P3` follow hidden Hookean springs connecting only the chain `(0,1)`, `(1,2)`, and `(2,3)` (dashed green links). At the starting horizon of just 15 steps, the slate true paths and dashed orange predicted paths barely curve, so you cannot easily see springs pulling neighbors around corners. Notice also the right panel bars: true links carry an asterisk (`*`) and blue inner bars, while uncoupled pairs stay low. Raise Rollout Horizon to `45` steps or higher to watch sustained curvature expose true spring forces.",
      tryPrompt: "Raise Rollout Horizon to 45 steps or higher to compare coupled and uncoupled motion.",
      presetPatch: { view: "trajectories", temperature: 0.5, klSparsityWeight: 0.15, numRolloutSteps: 15, noiseLevel: 0.05 },
      visibleControls: ["numRolloutSteps", "noiseLevel"],
      visibleLayers: ["trajectories", "graph"],
      focusHandles: ["temp-handle"],
      whyExplanation: "Extending the rollout horizon from 15 to 45 steps lets repeated spring accelerations bend linked trajectories unmistakably, keeping NRI rollout MSE small (0.0161) while the dense baseline drifts far worse (0.5422).",
      takeaway: "Extended trajectory observations expose pairwise forces that identify sparse interaction graphs.",
      goal: {
        prompt: "Raise Rollout Horizon to 45 steps or higher.",
        check: (sim: LabD7Sim) => sim.numRolloutSteps >= 45,
        progressText: (sim: LabD7Sim) => `Horizon: ${sim.numRolloutSteps} steps (target >= 45)`
      },
      formalization: {
        label: "Pairwise Spring Acceleration",
        formula: "\\mathbf{a}_i(t) = \\sum_{j \\neq i} A_{ij} \\, k \\left(\\|\\mathbf{x}_j - \\mathbf{x}_i\\| - r_0\\right) \\hat{\\mathbf{u}}_{ij}",
        citations: ["kipf2018nri"]
      },
      microCheck: {
        question: "How does the NRI encoder distinguish a true spring edge from an uncoupled particle pair?",
        options: [
          "By assuming all particles within a fixed box radius are connected",
          "By sorting particle indices alphabetically",
          "By fitting pairwise interaction forces to observed particle accelerations",
          "By forcing every node to have degree three"
        ],
        correctIndex: 2,
        explanation: "True springs generate restoring forces along pair vectors that explain observed accelerations, whereas uncoupled pairs contribute zero force."
      }
    },
    {
      id: "step-2",
      title: "Cool Gumbel-Softmax Edge Temperature",
      body: "Switch mentally to the relaxation tradeoff in Temp & Rollout MSE view. At hot temperature $\\tau = 2.20$, the orange marker sits high on the **Discretization Gap** curve (average distance from crisp `0` or `1` switches). Non-edges like `(0,2)` leak fractional pull (`0.44`) while true links droop (`0.76` to `0.95`), inflating NRI rollout MSE to `0.0277`. Drag the blue handle left or cool Gumbel Temp tau to `0.35` or below to snap switches near binary values while watching the dashed purple $1/\\tau$ slope climb.",
      tryPrompt: "Cool Gumbel Temp tau to 0.35 or below in Temp & Rollout MSE view.",
      presetPatch: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Concrete Relaxation",
          title: "Trading Discretization Gap Against Gradient Slope",
          body: "In binary Concrete edge sampling, $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$ smoothly stretches between soft fractional guesses at high $\\tau$ and hard binary switches as $\\tau \\to 0$. Fractional non-edges exert partial phantom forces during multi-step physics simulation, steadily widening trajectory drift away from ground truth. Yet cooling $\\tau$ too aggressively multiplies the sigmoid derivative by $1/\\tau$, raising gradient sensitivity just like Lab D.5. Watch the orange dot drop down the gap curve while the dashed purple curve rises.",
          callout: "Watch the orange dot slide down the Discretization Gap curve as τ cools leftward."
        }
      ],
      visibleControls: ["view", "temperature"],
      visibleLayers: ["tradeoff"],
      focusHandles: ["temp-handle"],
      whyExplanation: "Cooling $\\tau$ from 2.20 to 0.35 drives Concrete sigmoid outputs close to 0 or 1, pulling the orange gap marker down, cutting 30-step NRI rollout MSE roughly elevenfold (0.0277 to 0.0024), and elevating the dashed purple $1/\\tau$ slope.",
      takeaway: "Cooling Gumbel temperature closes the discrete-vs-relaxed rollout gap at the cost of steeper gradients.",
      goal: {
        prompt: "Lower Gumbel Temp tau to 0.35 or below in Temp & Rollout MSE view.",
        check: (sim: LabD7Sim) => sim.view === "tradeoff" && sim.temperature <= 0.35,
        progressText: (sim: LabD7Sim) => `tau = ${sim.temperature.toFixed(2)} (target <= 0.35)`
      },
      formalization: {
        label: "Binary Concrete Edge Sample",
        formula: "z_{ij} = \\sigma\\!\\left(\\frac{\\ell_{ij} + g_1 - g_0}{\\tau}\\right), \\quad g_0, g_1 \\sim \\text{Gumbel}(0,1)",
        citations: ["kipf2018nri", "jang2017gumbel"]
      },
      microCheck: {
        question: "Why does NRI sample edges with the Concrete distribution during training instead of hard thresholding?",
        options: [
          "It preserves differentiable pathwise gradients through edge selection",
          "It eliminates the need for a decoder network",
          "It forces all six candidate edges to stay active",
          "It removes observation noise from trajectories"
        ],
        correctIndex: 0,
        explanation: "Hard thresholding has zero gradient everywhere; Concrete sampling keeps the edge-sampling bottleneck differentiable."
      }
    },
    {
      id: "step-3",
      title: "Prune Phantom Springs With Sparsity KL",
      body: "Here observation noise is raised to `0.20` and Sparsity KL Weight starts at `0.00`. Look at row `(0,2)` in the right posterior chart: noisy accelerations fooled the unregularized encoder into drawing a thick red dashed **phantom spring** (`0.90`, well past the `0.50` dashed threshold), dropping **Edge F1** to `0.86`. Real physical systems are usually sparse, so we add a KL penalty toward a sparse Bernoulli prior (`p_0 = 0.15`). Raise Sparsity KL Weight to `0.35` or above (staying below over-pruning past `1.0`) to push `(0,2)` below `0.50` and restore Edge F1 to `1.00`.",
      tryPrompt: "Raise Sparsity KL Weight until Edge F1 reaches 1.00 (around 0.35 to 0.70).",
      presetPatch: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Variational Prior",
          title: "ELBO Sparsity Against Noisy Correlations",
          body: "NRI minimizes the negative **Evidence Lower Bound (ELBO)** during training. That loss balances trajectory reconstruction error against $\\beta$ times the KL divergence between edge posteriors $q_\\phi(z_{ij} \\mid x)$ and a sparse Bernoulli prior ($p_0 = 0.15$). Without enough KL pressure, sensor noise pushes weak fake links above `0.50` as red false positives. Pushing KL too high (above `1.20`) swings the other way, crushing real springs like `(0,1)` down to `0.04` and dropping Edge F1 again.",
          callout: "Watch red phantom edge (0,2) shrink below the 0.50 threshold and turn orange as KL rises."
        }
      ],
      visibleControls: ["klSparsityWeight", "noiseLevel", "view"],
      visibleLayers: ["trajectories", "graph"],
      focusHandles: ["kl-handle"],
      whyExplanation: "Each increment in KL weight shifts every edge logit downward uniformly, knocking the weaker noise-driven `(0,2)` pair from 0.90 down to 0.45 (below 0.50) while genuine springs stay strongly active, restoring Edge F1 to 1.00.",
      takeaway: "A calibrated sparse KL prior rejects noise-induced phantom edges while retaining true springs.",
      goal: {
        prompt: "Raise Sparsity KL Weight >= 0.35 so Edge F1 reaches 1.00.",
        check: (sim: LabD7Sim) => {
          const res = computeNriDiscreteGraphSampling({
            temperature: sim.temperature,
            klSparsityWeight: sim.klSparsityWeight,
            numRolloutSteps: sim.numRolloutSteps,
            noiseLevel: sim.noiseLevel,
            seed: 42
          });
          return sim.klSparsityWeight >= 0.35 && res.edgeF1 >= 0.99;
        },
        progressText: (sim: LabD7Sim) => `KL Weight: ${sim.klSparsityWeight.toFixed(2)}`
      },
      formalization: {
        label: "Sparse Bernoulli KL Penalty",
        formula: "\\mathcal{L}_{\\text{ELBO}} = -\\mathbb{E}_{q_\\phi(z|x)}[\\log p_\\theta(x|z)] + \\beta \\sum_{i<j} \\mathrm{KL}\\!\\left(q_\\phi(z_{ij}|x) \\,\\|\\, p_{\\text{sparse}}\\right)",
        citations: ["kipf2018nri", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens if the sparsity KL weight is raised far too high (for example above 1.2)?",
        options: [
          "Observation noise increases automatically",
          "The graph becomes fully connected with all edges equal to 1",
          "Gumbel temperature drops to zero",
          "True physical springs are over-pruned, causing Edge F1 to fall"
        ],
        correctIndex: 3,
        explanation: "Excessive KL pressure pulls all edge logits below zero, collapsing genuine true springs toward the sparse prior."
      }
    },
    {
      id: "step-4",
      title: "Sparse NRI vs Dense Graph Rollout MSE",
      body: "Finally, put both levers together over a long 50-step rollout with observation noise `0.20`. Starting hot (`tau = 2.00`) with zero KL penalty, fractional edges and phantom springs drive `NRI Sparse MSE` up to `0.2074`, nearly half as bad as the red `Dense Graph MSE` baseline (`0.5654`). Real physics decoders must suppress spurious forces before errors snowball. Cool Gumbel Temp tau to `0.35` or below and raise Sparsity KL Weight to `0.40` or above so the sparse NRI bar turns green under `0.04`, beating the dense graph by over tenfold.",
      tryPrompt: "Set Gumbel Temp tau <= 0.35 and Sparsity KL Weight >= 0.40 so NRI Rollout MSE < 0.04.",
      presetPatch: { view: "tradeoff", temperature: 2.0, klSparsityWeight: 0.0, numRolloutSteps: 50, noiseLevel: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Structural Generalization",
          title: "Why Sparse Topology Beats All-to-All Coupling",
          body: "Why can a dense six-edge graph not simply learn zero force between uncoupled bodies under noise? In an all-to-all GNN baseline, spurious cross-forces between pairs like `(0,3)` and `(1,3)` perturb accelerations on every single step. Tiny velocity errors then integrate quadratically into runaway position drift across 50 steps. Combining crisp Binary Concrete switches with balanced KL sparsity strips away fake couplings cleanly, keeping long-horizon rollouts locked onto ground truth.",
          callout: "Watch the NRI Sparse MSE bar turn green under 0.04, dwarfing the red Dense Graph MSE bar."
        }
      ],
      visibleControls: ["view", "temperature", "klSparsityWeight", "numRolloutSteps"],
      visibleLayers: ["tradeoff"],
      focusHandles: ["temp-handle", "kl-handle"],
      whyExplanation: "Combining cold Concrete sampling ($\\tau \\le 0.35$) with balanced KL pruning ($\\ge 0.40$) isolates the true 3-edge chain, eliminating spurious cross-forces and cutting 50-step rollout MSE from 0.2074 down below 0.039 (more than 14x lower than Dense at 0.5654).",
      takeaway: "Accurate discrete structure discovery prevents compounding multi-step rollout errors.",
      goal: {
        prompt: "Tune tau <= 0.35 and KL Weight >= 0.40 with NRI Rollout MSE < 0.04.",
        check: (sim: LabD7Sim) => {
          const res = computeNriDiscreteGraphSampling({
            temperature: sim.temperature,
            klSparsityWeight: sim.klSparsityWeight,
            numRolloutSteps: sim.numRolloutSteps,
            noiseLevel: sim.noiseLevel,
            seed: 42
          });
          return (
            sim.temperature <= 0.35 &&
            sim.klSparsityWeight >= 0.4 &&
            res.rolloutMse < 0.04 &&
            res.rolloutMse < res.fullyConnectedMse * 0.1
          );
        },
        progressText: (sim: LabD7Sim) => `tau=${sim.temperature.toFixed(2)}, KL=${sim.klSparsityWeight.toFixed(2)}`
      },
      formalization: {
        label: "Multi-Step Rollout Error",
        formula: "\\mathrm{MSE}_{\\text{rollout}} = \\frac{1}{2 N T} \\sum_{t=1}^{T} \\sum_{i=1}^{N} \\|\\hat{\\mathbf{x}}_i(t) - \\mathbf{x}_i^*(t)\\|_2^2",
        citations: ["kipf2018nri", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does the fully-connected baseline accumulate much higher rollout MSE than the inferred sparse NRI graph?",
        options: [
          "It simulates fewer time steps than the ground truth",
          "It applies spurious spring forces between uncoupled particle pairs",
          "It uses lower Gumbel temperature than the encoder",
          "It ignores particle velocities at the initial step"
        ],
        correctIndex: 1,
        explanation: "A fully-connected graph forces non-interacting pairs to pull on each other, injecting systematic acceleration errors at every rollout step."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "NRI Encoder-Decoder Split",
      kicker: "Architecture",
      question: "In Neural Relational Inference, what is the latent variable inferred by the encoder from observed particle trajectories?",
      options: [
        "The integration time step size",
        "The global center-of-mass velocity",
        "The discrete edge-type adjacency graph over interacting pairs",
        "The number of particles in the system"
      ],
      correctIndex: 2,
      hint: "NRI discovers hidden interaction structure before predicting dynamics.",
      explanation: "The NRI encoder outputs posterior probabilities over discrete edge types between every pair of objects, and the decoder predicts trajectories conditioned on that sampled graph."
    },
    {
      id: "quiz-2",
      title: "Concrete Relaxation Purpose",
      kicker: "Differentiability",
      question: "Why does NRI replace hard discrete edge sampling with the Concrete (Gumbel-Softmax) distribution during training?",
      options: [
        "To propagate pathwise gradients through discrete edge choices back into the encoder",
        "To make every edge weight strictly equal to 0.5",
        "To avoid running a graph neural network decoder",
        "To guarantee zero rollout error at any horizon"
      ],
      correctIndex: 0,
      hint: "Hard argmax or thresholding has zero derivative almost everywhere.",
      explanation: "Concrete sampling injects Gumbel noise into a temperature-scaled sigmoid/softmax, enabling smooth backpropagation through discrete latent graphs."
    },
    {
      id: "quiz-3",
      title: "Temperature Effects",
      kicker: "Bias vs Variance",
      question: "What happens when the Concrete edge temperature is set too high (for example 2.5) during physical rollout evaluation?",
      options: [
        "All non-edges snap cleanly to zero",
        "Pathwise gradient variance explodes to infinity",
        "The KL prior weight automatically doubles",
        "Sampled edge weights stay fractional near 0.5, leaking phantom forces into the rollout"
      ],
      correctIndex: 3,
      hint: "High temperature blurs binary decisions toward the midpoint 0.5.",
      explanation: "At high temperature, the Concrete sample remains soft and fractional, applying partial phantom forces along non-existent edges and degrading rollout accuracy."
    },
    {
      id: "quiz-4",
      title: "Sparsity KL Tradeoff",
      kicker: "Regularization",
      question: "What role does the sparse Bernoulli KL penalty play when trajectory observations contain sensor noise?",
      options: [
        "It increases observation noise to regularize weights",
        "It penalizes unnecessary edge probability mass to prune noise-induced phantom springs",
        "It forces the adjacency matrix to be fully connected",
        "It replaces the decoder MSE loss completely"
      ],
      correctIndex: 1,
      hint: "Think about balancing reconstruction fit against prior simplicity.",
      explanation: "Minimizing KL divergence against a sparse prior suppresses weak spurious correlations caused by noise while strong physical couplings overcome the penalty."
    },
    {
      id: "quiz-5",
      title: "Sparse vs Dense Graphs",
      kicker: "Dynamics",
      question: "Why does message passing over a discovered sparse graph outperform a fully-connected graph on a 4-particle spring chain?",
      options: [
        "Fully-connected graphs cannot represent symmetric forces",
        "Sparse graphs eliminate initial position uncertainty",
        "Sparse graphs avoid spurious cross-forces between uncoupled particles",
        "Fully-connected graphs run in zero rollout steps"
      ],
      correctIndex: 2,
      hint: "What happens when non-edges like (0,3) exert spring forces?",
      explanation: "Excluding non-interacting pairs prevents false spring forces from corrupting particle accelerations over long rollouts."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Neural Relational Inference for Interacting Systems",
      category: "architecture",
      markdown: "Kipf et al. (2018) [@kipf2018nri] introduced Neural Relational Inference as a variational autoencoder over latent interaction graphs, using node-to-edge and edge-to-node message passing to discover hidden springs, charged particles, and motion-capture skeletons unsupervised.",
      formula: "q_\\phi(\\mathbf{z}_{ij} \\mid \\mathbf{x}) = \\mathrm{softmax}(\\mathbf{h}_{(i,j)}^2)",
      citations: ["kipf2018nri"]
    },
    {
      id: "dd-2",
      title: "Concrete Relaxation of Discrete Graph Edges",
      category: "theory",
      markdown: "Sampling edge indicators via the Concrete / Gumbel-Softmax distribution [@jang2017gumbel; @kipf2018nri] bridges discrete graph topology and continuous backpropagation, trading small relaxation bias at positive $\\tau$ for low-variance pathwise gradients.",
      formula: "z_{ij} = \\mathrm{Concrete}(\\ell_{ij}, \\tau)",
      citations: ["jang2017gumbel", "kipf2018nri"]
    },
    {
      id: "dd-3",
      title: "Sparse Variational Priors & Graph Structure Learning",
      category: "systems",
      markdown: "UvA Deep Learning II [@lippe2025uvadlc] connects NRI edge sampling with differentiable subset and graph structure learning, showing how sparse KL priors suppress noisy false-positive edges and prevent over-mixing in downstream graph decoders.",
      formula: "\\mathcal{L} = \\mathcal{L}_{\\text{recon}} + \\beta \\, \\mathrm{KL}(q_\\phi(\\mathbf{z}|\\mathbf{x}) \\,\\|\\, p_{\\text{sparse}}(\\mathbf{z}))",
      citations: ["lippe2025uvadlc", "kipf2018nri"]
    }
  ],

  Inspector: LabD7Inspector,

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD7Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeNriDiscreteGraphSampling({
      temperature: sim.temperature,
      klSparsityWeight: sim.klSparsityWeight,
      numRolloutSteps: sim.numRolloutSteps,
      noiseLevel: sim.noiseLevel,
      seed: 42
    });

    let leftBounds = panels.left;
    let rightBounds = panels.right;

    if (sim.view === "trajectories") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "4-Particle Spring Rollout & Graph",
        `T=${sim.numRolloutSteps}`,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Edge Posterior & Sparsity",
        `F1=${res.edgeF1.toFixed(2)}`,
        PALETTE.purple
      );
      leftBounds = left;
      rightBounds = right;

      const isLeftCompact = left.w < 260 || left.h < 175;
      const isRightCompact = right.w < 260 || right.h < 175;
      const leftTrack = getHandleTrack(panels.left);
      const rightTrack = getHandleTrack(panels.right);
      const handleReserve = leftTrack.compact ? 18 : 48;

      // Left panel: legend + trajectories + graph
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(leftTrack.x0, leftTrack.y);
      ctx.lineTo(leftTrack.x1, leftTrack.y);
      ctx.stroke();

      const legendH = isLeftCompact ? 13 : 18;
      const legY = left.y + (isLeftCompact ? 6 : 8);
      let legX = left.x + 8;
      const addLegend = (color: string, label: string, dashed = false) => {
        if (legX + 46 > left.x + left.w - 4) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        if (dashed) ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.moveTo(legX, legY);
        ctx.lineTo(legX + 12, legY);
        ctx.stroke();
        ctx.setLineDash([]);
        legX += 15;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isLeftCompact ? "8px sans-serif" : "9px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(label, legX, legY);
        legX += ctx.measureText(label).width + (isLeftCompact ? 7 : 10);
      };
      addLegend(PALETTE.green, "True Chain", true);
      addLegend(PALETTE.blue, "Sampled Edge");
      addLegend(PALETTE.orange, "Pred Trail", true);
      if (!isLeftCompact) addLegend(PALETTE.red, "False Edge", true);

      const px = left.x + 8;
      const py = left.y + legendH;
      const pw = Math.max(40, left.w - 16);
      const ph = Math.max(22, left.h - legendH - handleReserve);

      ctx.fillStyle = "#fafbfc";
      ctx.fillRect(px, py, pw, ph);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(px, py, pw, ph);

      ctx.save();
      ctx.beginPath();
      ctx.rect(px, py, pw, ph);
      ctx.clip();

      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const traj of [...res.trueTraj, ...res.predTraj]) {
        for (const pt of traj) {
          if (pt[0] < minX) minX = pt[0];
          if (pt[0] > maxX) maxX = pt[0];
          if (pt[1] < minY) minY = pt[1];
          if (pt[1] > maxY) maxY = pt[1];
        }
      }
      const spanX = Math.max(1.2, maxX - minX);
      const spanY = Math.max(1.2, maxY - minY);
      const padWorldX = spanX * (isLeftCompact ? 0.24 : 0.18);
      const padWorldY = spanY * (isLeftCompact ? 0.26 : 0.18);
      const mapX = (wx: number) =>
        px + ((wx - (minX - padWorldX)) / (spanX + 2 * padWorldX)) * pw;
      const mapY = (wy: number) =>
        py + ph - ((wy - (minY - padWorldY)) / (spanY + 2 * padWorldY)) * ph;

      // Trajectory trails
      for (let i = 0; i < 4; i++) {
        // True trajectory (slate)
        ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        res.trueTraj[i].forEach((pt, tIdx) => {
          const sx = mapX(pt[0]);
          const sy = mapY(pt[1]);
          if (tIdx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();

        // Predicted NRI rollout trajectory (dashed orange)
        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        res.predTraj[i].forEach((pt, tIdx) => {
          const sx = mapX(pt[0]);
          const sy = mapY(pt[1]);
          if (tIdx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Final particle positions for graph overlay
      const lastIdx = res.trueTraj[0].length - 1;
      const nodes = res.trueTraj.map((tr) => [mapX(tr[lastIdx][0]), mapY(tr[lastIdx][1])]);

      // Sampled Concrete edges
      for (const [u, v] of EDGE_PAIRS) {
        const w = res.sampledAdj[u][v];
        const isTrue = res.trueAdj[u][v] === 1;
        if (w > 0.06) {
          ctx.strokeStyle = isTrue
            ? `rgba(42, 120, 214, ${clamp(w * 0.9, 0.2, 0.95)})`
            : `rgba(227, 73, 72, ${clamp(w * 0.9, 0.2, 0.95)})`;
          ctx.lineWidth = Math.max(1.2, w * 4.5);
          if (!isTrue) ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(nodes[u][0], nodes[u][1]);
          ctx.lineTo(nodes[v][0], nodes[v][1]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        if (isTrue) {
          ctx.strokeStyle = PALETTE.green;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(nodes[u][0], nodes[u][1]);
          ctx.lineTo(nodes[v][0], nodes[v][1]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      // Particle nodes
      const nodeR = isLeftCompact ? 7 : 10;
      nodes.forEach((pt, idx) => {
        const nx = clamp(pt[0], px + nodeR + 1, px + pw - nodeR - 1);
        const ny = clamp(pt[1], py + nodeR + 1, py + ph - nodeR - 1);
        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(nx, ny, nodeR, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.font = isLeftCompact ? "bold 7.5px sans-serif" : "bold 9.5px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`P${idx}`, nx, ny);
      });

      ctx.restore();
      ctx.restore();

      // Right panel: 6 pairwise edge posterior vs sampled Concrete weights
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(rightTrack.x0, rightTrack.y);
      ctx.lineTo(rightTrack.x1, rightTrack.y);
      ctx.stroke();

      const rightHandleReserve = rightTrack.compact ? 13 : 48;
      const rx = right.x + 10;
      const rw = Math.max(70, right.w - 20);
      const barsTop = right.y + (isRightCompact ? 9 : 15);
      const rawAvail = Math.max(24, right.h - (barsTop - right.y) - rightHandleReserve);
      const summaryH = rawAvail >= 96 ? (isRightCompact ? 26 : 32) : rawAvail >= 82 ? 14 : 0;
      const barsAvailH = Math.max(24, rawAvail - summaryH);
      const rowH = barsAvailH / EDGE_PAIRS.length;
      const labelW = isRightCompact ? 46 : 62;
      const valW = isRightCompact ? 28 : 34;
      const barW = Math.max(32, rw - labelW - valW - 8);
      const barX = rx + labelW;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 8.5px sans-serif" : "bold 9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Pair (True*)", rx, barsTop - 3);
      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("Post. / Sample", rx + rw, barsTop - 3);

      // Threshold 0.50 guide line
      const threshX = barX + barW * 0.5;
      ctx.strokeStyle = "rgba(15, 23, 42, 0.28)";
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(threshX, barsTop);
      ctx.lineTo(threshX, barsTop + barsAvailH);
      ctx.stroke();
      ctx.setLineDash([]);

      EDGE_PAIRS.forEach(([u, v], idx) => {
        const y = barsTop + idx * rowH;
        const isTrue = res.trueAdj[u][v] === 1;
        const prob = clamp(res.edgeProbs[u][v], 0, 1);
        const samp = clamp(res.sampledAdj[u][v], 0, 1);
        const bh = Math.max(5, Math.min(13, rowH - 4));
        const by = y + (rowH - bh) * 0.5;

        ctx.fillStyle = isTrue ? PALETTE.green : PALETTE.sub;
        ctx.font = isRightCompact ? (rowH < 7 ? "8px sans-serif" : "8.5px sans-serif") : "9.5px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`(${u},${v})${isTrue ? "*" : ""}`, barX - 5, y + rowH * 0.5);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(barX, by, barW, bh);

        // Posterior probability underlay
        ctx.fillStyle = "rgba(98, 80, 214, 0.25)";
        ctx.fillRect(barX, by, barW * prob, bh);

        // Sampled Concrete edge weight bar
        ctx.fillStyle = isTrue ? PALETTE.blue : samp >= 0.5 ? PALETTE.red : PALETTE.orange;
        ctx.fillRect(barX, by + 1.5, barW * samp, Math.max(2, bh - 3));

        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.font = "8.5px sans-serif";
        ctx.fillText(samp.toFixed(2), barX + barW + 4, y + rowH * 0.5);
      });

      const sumY = barsTop + barsAvailH + (isRightCompact ? 11 : 14);
      if (sumY + 8 <= right.y + right.h - rightHandleReserve) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(
          `Sparsity: ${res.sparsityPct.toFixed(1)}% | KL: ${res.klLoss.toFixed(2)}`,
          rx,
          sumY
        );
      }
      if (sumY + (isRightCompact ? 21 : 27) <= right.y + right.h - rightHandleReserve) {
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText(
          `NRI MSE: ${res.rolloutMse.toFixed(4)} vs Dense: ${res.fullyConnectedMse.toFixed(4)}`,
          rx,
          sumY + (isRightCompact ? 11 : 14)
        );
      }
      ctx.restore();
    } else {
      // Tradeoff view: Left = Temperature gap vs 1/tau sensitivity, Right = Rollout MSE vs Dense + 4x4 Adj
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Temp: Discretization vs 1/tau Slope",
        `tau=${sim.temperature.toFixed(2)}`,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Rollout Error: NRI vs Dense",
        `MSE=${res.rolloutMse.toFixed(4)}`,
        PALETTE.purple
      );
      leftBounds = left;
      rightBounds = right;

      const isLeftCompact = left.w < 260 || left.h < 175;
      const isRightCompact = right.w < 260 || right.h < 175;
      const leftTrack = getHandleTrack(panels.left);
      const rightTrack = getHandleTrack(panels.right);
      const leftHandleReserve = leftTrack.compact ? 24 : 48;
      const rightHandleReserve = rightTrack.compact ? 16 : 48;

      // Left panel: sweep temperature 0.1..3.0
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(leftTrack.x0, leftTrack.y);
      ctx.lineTo(leftTrack.x1, leftTrack.y);
      ctx.stroke();

      const yAxisW = isLeftCompact ? 22 : 28;
      const legH = isLeftCompact ? 14 : 17;
      const gx = left.x + yAxisW;
      const gy = left.y + legH;
      const gw = Math.max(40, left.w - yAxisW - 8);
      const gh = Math.max(16, left.h - legH - leftHandleReserve - 10);

      // Compact legend
      ctx.font = isLeftCompact ? "8px sans-serif" : "9px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Discretization Gap", gx, left.y + (isLeftCompact ? 6 : 8));
      ctx.fillStyle = PALETTE.purple;
      ctx.textAlign = "right";
      ctx.fillText("1/tau Gradient Slope", gx + gw, left.y + (isLeftCompact ? 6 : 8));

      ctx.fillStyle = "#fafbfc";
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(gx, gy, gw, gh);

      const mapTX = (tVal: number) => gx + ((tVal - 0.1) / 2.9) * gw;
      const mapNormY = (val: number) => gy + gh - clamp(val, 0, 1) * (gh - 10) - 5;

      // Numeric y-axis ticks in reserved yAxisW gutter
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("1.0", gx - 4, mapNormY(1));
      if (gh >= 36) {
        ctx.fillText("0.5", gx - 4, mapNormY(0.5));
      }
      ctx.fillText("0.0", gx - 4, mapNormY(0));

      const sweepTemps = [0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0];
      const gapVals = sweepTemps.map((tVal) => {
        const sr = computeNriDiscreteGraphSampling({
          temperature: tVal,
          klSparsityWeight: sim.klSparsityWeight,
          numRolloutSteps: sim.numRolloutSteps,
          noiseLevel: sim.noiseLevel,
          seed: 42
        });
        let gapSum = 0;
        for (const [u, v] of EDGE_PAIRS) {
          const w = sr.sampledAdj[u][v];
          gapSum += Math.abs(w - (w >= 0.5 ? 1 : 0));
        }
        return gapSum / EDGE_PAIRS.length;
      });
      const slopeVals = sweepTemps.map((tVal) => clamp((1 / tVal) / 10.0, 0, 1));

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx, gy, gw, gh);
      ctx.clip();

      // Gap curve (orange)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.beginPath();
      sweepTemps.forEach((tv, idx) => {
        const px = mapTX(tv);
        const py = mapNormY(gapVals[idx] * 2.0);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // 1/tau sensitivity curve (purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      sweepTemps.forEach((tv, idx) => {
        const px = mapTX(tv);
        const py = mapNormY(slopeVals[idx]);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Current temperature marker
      const curX = mapTX(sim.temperature);
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(curX, gy);
      ctx.lineTo(curX, gy + gh);
      ctx.stroke();

      let curGap = 0;
      for (const [u, v] of EDGE_PAIRS) {
        const w = res.sampledAdj[u][v];
        curGap += Math.abs(w - (w >= 0.5 ? 1 : 0));
      }
      curGap = curGap / EDGE_PAIRS.length;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(curX, mapNormY(curGap * 2.0), 4, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("0.1", gx, gy + gh + 2);
      ctx.textAlign = "right";
      ctx.fillText("3.0", gx + gw, gy + gh + 2);
      ctx.restore();

      // Right panel: NRI vs Dense MSE bar + per-step rollout error curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(rightTrack.x0, rightTrack.y);
      ctx.lineTo(rightTrack.x1, rightTrack.y);
      ctx.stroke();

      const rx = right.x + 10;
      const rw = Math.max(60, right.w - 20);
      let ry = right.y + (isRightCompact ? 11 : 14);
      const maxMse = 1.6;
      const barH = isRightCompact ? 9 : 12;

      const nriOverflow = res.rolloutMse > maxMse;
      const nriBarW = res.rolloutMse <= 0 ? 0 : rw * clamp(res.rolloutMse / maxMse, 0, 1);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`NRI Sparse MSE: ${res.rolloutMse.toFixed(4)}${nriOverflow ? " \u2191" : ""}`, rx, ry);
      ry += 3;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = res.rolloutMse < 0.04 ? PALETTE.green : PALETTE.blue;
      ctx.fillRect(rx, ry, nriBarW, barH);
      ry += barH + (isRightCompact ? 12 : 15);

      const denseOverflow = res.fullyConnectedMse > maxMse;
      const denseBarW = res.fullyConnectedMse <= 0 ? 0 : rw * clamp(res.fullyConnectedMse / maxMse, 0, 1);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Dense Graph MSE: ${res.fullyConnectedMse.toFixed(4)}${denseOverflow ? " \u2191" : ""}`, rx, ry);
      ry += 3;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(rx, ry, denseBarW, barH);
      ry += barH + (isRightCompact ? 12 : 16);

      // Per-step MSE progression curve
      const curveH = right.y + right.h - rightHandleReserve - ry - 10;
      if (curveH >= 24) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "bold 8.5px sans-serif" : "bold 9.5px sans-serif";
        ctx.fillText("NRI Stepwise Trajectory Drift", rx, ry);
        const cy = ry + 4;
        const ch = Math.max(18, curveH - 6);
        const driftYAxisW = isRightCompact ? 26 : 32;
        const cPlotX = rx + driftYAxisW;
        const cPlotW = Math.max(40, rw - driftYAxisW);

        ctx.fillStyle = "#fafbfc";
        ctx.fillRect(cPlotX, cy, cPlotW, ch);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(cPlotX, cy, cPlotW, ch);

        const stepErrs: number[] = [];
        const T = res.trueTraj[0].length;
        for (let t = 0; t < T; t++) {
          let sumSq = 0;
          for (let i = 0; i < 4; i++) {
            const dx = res.predTraj[i][t][0] - res.trueTraj[i][t][0];
            const dy = res.predTraj[i][t][1] - res.trueTraj[i][t][1];
            sumSq += dx * dx + dy * dy;
          }
          stepErrs.push(sumSq / 8);
        }
        const maxStepErr = Math.max(0.02, res.fullyConnectedMse * 0.5, ...stepErrs);

        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(maxStepErr.toFixed(2), cPlotX - 4, cy + 4);
        if (ch >= 36) {
          ctx.fillText((maxStepErr * 0.5).toFixed(2), cPlotX - 4, cy + ch * 0.5);
        }
        ctx.fillText("0", cPlotX - 4, cy + ch - 4);

        ctx.save();
        ctx.beginPath();
        ctx.rect(cPlotX, cy, cPlotW, ch);
        ctx.clip();
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        stepErrs.forEach((err, t) => {
          const px = cPlotX + 4 + (t / Math.max(1, T - 1)) * Math.max(8, cPlotW - 8);
          const py = cy + ch - clamp(err / maxStepErr, 0, 1) * Math.max(6, ch - 8) - 4;
          if (t === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
      }
      ctx.restore();
    }

    const handles = labD7DiscreteGraphSamplingNri.getHandles
      ? labD7DiscreteGraphSamplingNri.getHandles(safe, state)
      : [];
    for (const h of handles) {
      const panel = h.id === "temp-handle" ? panels.left : panels.right;
      const bounds = h.id === "temp-handle" ? leftBounds : rightBounds;
      const accent = h.id === "temp-handle" ? PALETTE.blue : PALETTE.purple;
      const compactTrack = isCompactTrackPanel(panel);
      drawDragHandle(ctx, compactTrack ? { ...h, label: undefined } : h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        bounds
      });
      if (compactTrack && h.label) {
        drawPillLabel(ctx, h.label, panel.x + panel.w - 8, h.y, {
          align: "right",
          color: PALETTE.ink,
          border: accent + "66",
          font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
          padX: 5,
          padY: 1,
          bounds: panel
        });
      }
    }
  }
};
