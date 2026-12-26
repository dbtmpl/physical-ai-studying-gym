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
      body: "Imagine watching four pucks glide across an air hockey table while invisible elastic bands link only a few pairs. Even without seeing the bands, their pulls show up whenever two pucks accelerate toward each other. Here four blue particles (`P0` to `P3`) obey real **Hookean springs** along the hidden chain `(0,1)`, `(1,2)`, and `(2,3)`, where force scales with stretch from rest length $r_0$. **Neural Relational Inference (NRI)** discovers that graph using a **graph-latent VAE** ([Lab D.2](#lab=vae-hierarchical-iwae-flow-priors)): an encoder infers edge probabilities from motion, and a decoder predicts future trails.\n\nLook at both panels right now. Left (top on mobile) plots slate true paths, dashed orange predictions, dashed green true springs, and solid blue sampled edges above a blue temperature handle. Right (bottom on mobile) scores all $\\binom{4}{2} = 6$ pairs (true links marked `*`) above a purple KL sparsity handle. Next, we sample discrete switches without killing gradients.",
      callout: "Correlated pairwise accelerations allow an unsupervised encoder to uncover hidden physical spring links from motion alone.",
      presetPatch: { view: "trajectories", temperature: 0.5, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 }
    },
    {
      id: "intro-2",
      kicker: "Concrete Edges",
      title: "Sampling Discrete Adjacency With Gumbel-Softmax",
      body: "Slide 1 introduced an encoder that assigns every pair $(i, j)$ an unnormalized score called an **edge logit**, written $\\ell_{ij}$. Turning $\\ell_{ij}$ into a hard `0` (no spring) or `1` (active spring) with a step threshold kills backpropagation, just like `argmax` in [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling). To keep graph discovery trainable end to end, NRI samples every edge switch from the **Binary Concrete distribution**, $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau) \\in (0, 1)$, where $\\sigma$ is the smooth logistic sigmoid, $g_0, g_1$ are independent Gumbel noise draws, and $\\tau > 0$ is temperature.\n\nLook at the switched tradeoff view on screen right now at hot temperature $\\tau = 2.20$. The orange **Discretization Gap** curve measures how far sampled switches sit from crisp `0` or `1` binary values. At warm $\\tau$, fractional non-edges near `0.5` leak phantom spring pulls into the physics rollout, creating a solver relaxation artifact that widens trajectory drift. Cooling $\\tau$ snaps edges tightly toward binary values while raising the dashed purple $1/\\tau$ gradient slope. Next, we see what breaks when real sensors add measurement noise.",
      callout: "Temperature $\\tau$ trades crisp binary spring switches against smooth $1/\\tau$ pathwise gradients into the graph encoder.",
      presetPatch: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 }
    },
    {
      id: "intro-3",
      kicker: "Sparse Latent Graphs",
      title: "Pruning Phantom Springs With a KL Prior",
      body: "Slide 2 showed how cooling temperature $\\tau$ sharpens sampled switches, yet real laboratory cameras and motion trackers never measure clean positions. When sensor noise corrupts observed coordinates and velocities, two completely uncoupled particles can exhibit accidental short-term correlations. Without regularization, an eager encoder hallucinates a false-positive **phantom spring**, visible right now as the thick red dashed link `(0,2)` crossing the left panel and surpassing the `0.50` dashed decision line on the right.\n\nTo judge graph recovery accurately, we compute **Edge F1**, the harmonic mean of precision and recall against the true three-edge green chain, where `1.00` means exact structure recovery. Because physical interaction networks are usually sparse, NRI adds a **KL sparsity penalty** (using KL divergence from [Lab M.1](#lab=bayes-decision-kl-divergence)) pulling edge posteriors toward a sparse **Bernoulli prior** with low edge probability $p_0 = 0.15$. That gentle pressure pushes weak noise-driven phantom springs back below `0.50` while genuine physical forces overcome it. Next, we measure how much an accurate sparse graph improves long-horizon physics predictions.",
      callout: "A sparse Bernoulli KL prior trims sensor-noise phantom edges while leaving genuine physical springs intact.",
      presetPatch: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 }
    },
    {
      id: "intro-4",
      kicker: "Physical Rollouts",
      title: "Sparse Message Passing vs Dense Baselines",
      body: "Slides 1 through 3 walked through inferring a crisp, sparse interaction graph from noisy motion. Now ask why discovering the discrete topology matters at all instead of simply connecting every particle to every other particle. Once a latent graph is sampled, the NRI decoder simulates future trajectories using **message passing**, summing spring force messages strictly along active edges.\n\nCompare that discovered three-edge sparse graph against a naive **dense all-to-all baseline** that forces all six pairs to interact. On the right panel right now, the red `Dense Graph MSE` bar dwarfs the green `NRI Sparse MSE` bar across a 50-step rollout. Spurious forces between uncoupled bodies like `(0,3)` inject systematic acceleration errors at every single step, snowballing into runaway drift and causing the spectral mixing and oversmoothing pathologies studied in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing). Next, you will explore all four levers directly across trajectories, noise, temperature, and rollout error.",
      callout: "Discovering true sparse topology cuts long-horizon rollout MSE more than tenfold below dense all-to-all message passing.",
      presetPatch: { view: "tradeoff", temperature: 0.3, klSparsityWeight: 0.45, numRolloutSteps: 50, noiseLevel: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Observe Coupled Motion & Hidden Chain Edges",
      body: "Begin by examining how real spring physics reveals hidden structure over time. On the left panel, particles `P0`, `P1`, `P2`, and `P3` interact solely along the hidden three-edge chain `(0,1)`, `(1,2)`, and `(2,3)` marked in dashed green. At this short starting rollout window, every particle travels in an almost straight line, making it hard to see sustained spring forces bending trajectories or to appreciate how badly a dense all-to-all model drifts.\n\nExtend the rollout window far enough into the future that sustained Hookean forces clearly curve the paths around one another. Compare the slate ground-truth trails, the dashed orange NRI predictions, and the widening accuracy gap between `NRI MSE` and the dense baseline on the right summary readout.",
      tryPrompt: "Extend the trajectory rollout window far enough into the future that sustained spring forces curve the paths and expose the accuracy gap over the dense baseline.",
      presetPatch: { view: "trajectories", temperature: 0.5, klSparsityWeight: 0.15, numRolloutSteps: 15, noiseLevel: 0.05 },
      visibleControls: ["numRolloutSteps", "noiseLevel"],
      visibleLayers: ["trajectories", "graph"],
      focusHandles: ["temp-handle"],
      whyExplanation: "You just demonstrated why long-horizon rollouts magnify structural graph errors. Over dozens of time steps, repeated Hookean accelerations unmistakably bend linked particle paths, allowing the discovered sparse chain to stay closely aligned with ground truth while spurious cross-forces in the dense baseline integrate into large position drift.",
      takeaway: "Longer rollout horizons expose genuine pairwise spring forces while amplifying drift in structurally wrong dense graphs.",
      goal: {
        prompt: "Simulate a long-horizon rollout where sustained spring curvature reveals the hidden chain and sharply separates NRI accuracy from the dense baseline.",
        hint: "Raise the Rollout Horizon slider past the middle of its range and watch the trajectories bend while Dense Graph MSE climbs far past NRI MSE.",
        check: (sim: LabD7Sim) => sim.numRolloutSteps >= 45,
        progressText: (sim: LabD7Sim) => {
          const res = computeNriDiscreteGraphSampling({
            temperature: sim.temperature,
            klSparsityWeight: sim.klSparsityWeight,
            numRolloutSteps: sim.numRolloutSteps,
            noiseLevel: sim.noiseLevel,
            seed: 42
          });
          return `Horizon: ${sim.numRolloutSteps} steps | NRI MSE: ${res.rolloutMse.toFixed(4)} vs Dense: ${res.fullyConnectedMse.toFixed(4)}`;
        }
      },
      formalization: {
        label: "Pairwise Spring Acceleration",
        formula: "\\mathbf{a}_i(t) = \\sum_{j \\neq i} A_{ij} \\, k \\left(\\|\\mathbf{x}_j - \\mathbf{x}_i\\| - r_0\\right) \\hat{\\mathbf{u}}_{ij}",
        citations: ["kipf2018nri"]
      },
      microCheck: {
        question: "How does an unsupervised NRI encoder tell whether two particles share a hidden spring without ever receiving ground-truth edge labels?",
        options: [
          "It connects every pair of particles whose initial positions fall inside a fixed radius.",
          "It checks which candidate pairwise force laws explain the observed particle accelerations across the trajectory.",
          "It assigns springs strictly in alphabetical order of particle indices.",
          "It forces every particle to maintain exactly three active neighbors."
        ],
        correctIndex: 1,
        hint: "Think about what physical signature a Hookean spring leaves in a particle's motion.",
        explanation: "A real spring applies restoring acceleration along the vector connecting the two particles. Pairs whose mutual force basis explains observed accelerations earn high encoder logits, while uncoupled pairs contribute zero force."
      }
    },
    {
      id: "step-2",
      title: "Cool Gumbel-Softmax Edge Temperature",
      body: "Step 1 showed a healthy sparse chain at moderate temperature. Now examine the relaxation tradeoff view while starting in a hot, blurred Concrete regime. Look at the left chart: the orange marker rides high up the **Discretization Gap** curve because fractional edge weights hover near `0.5` instead of snapping to `0` or `1`. Those half-on non-edges leak phantom spring forces at every simulation step and visibly inflate `NRI Sparse MSE` on the right.\n\nUse the blue temperature handle on the left track (or the temperature slider) to cool the Binary Concrete sampler into a sharp near-binary regime. Watch the orange marker slide down toward the bottom of the gap curve, observe the blue rollout MSE shrink dramatically, and notice the dashed purple $1/\\tau$ gradient slope rising in return.",
      tryPrompt: "Cool the Concrete edge sampler until sampled switches snap close to binary values, collapsing the Discretization Gap marker and shrinking rollout error.",
      presetPatch: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Concrete Relaxation",
          title: "Trading Discretization Gap Against Gradient Slope",
          body: "In Step 1, you watched trajectories unfold under a nearly discrete graph. Now switch to the relaxation diagnostics to see how the Binary Concrete formula $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$ behaves as temperature changes. At warm $\\tau$, the sigmoid curve flattens so both true edges and non-edges drift toward `0.5`.\n\nThat fractional leakage is a neural relaxation artifact: uncoupled pairs apply partial phantom forces that corrupt physics predictions across every rollout step. Cooling $\\tau$ drives sampled weights sharply onto `0` or `1`, yet just like [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling) it steepens the dashed purple $1/\\tau$ derivative slope. Next, cool the sampler and watch the orange gap marker fall as rollout accuracy sharpens.",
          callout: "Watch the orange Discretization Gap marker drop while the dashed purple $1/\\tau$ gradient slope climbs leftward."
        }
      ],
      visibleControls: ["view", "temperature"],
      visibleLayers: ["tradeoff"],
      focusHandles: ["temp-handle"],
      whyExplanation: "You just eliminated fractional force leakage in the Concrete graph sampler. Cooling temperature steepens the logistic sigmoid so true spring logits saturate near `1` and uncoupled logits collapse near `0`, dropping the orange Discretization Gap marker, slashing multi-step NRI rollout MSE by more than an order of magnitude, and elevating the $1/\\tau$ sensitivity curve.",
      takeaway: "Cooling Binary Concrete temperature eliminates fractional phantom forces at the cost of steeper $1/\\tau$ gradient sensitivity.",
      goal: {
        prompt: "Snap the Concrete edge weights close to binary switches so the Discretization Gap collapses and rollout MSE drops near zero.",
        hint: "Drag the blue temperature handle leftward (or reduce Gumbel Temp tau) in Temp & Rollout MSE view until the orange dot reaches the low-gap corner.",
        check: (sim: LabD7Sim) => sim.view === "tradeoff" && sim.temperature <= 0.35,
        progressText: (sim: LabD7Sim) => {
          const res = computeNriDiscreteGraphSampling({
            temperature: sim.temperature,
            klSparsityWeight: sim.klSparsityWeight,
            numRolloutSteps: sim.numRolloutSteps,
            noiseLevel: sim.noiseLevel,
            seed: 42
          });
          return `tau = ${sim.temperature.toFixed(2)} | NRI MSE: ${res.rolloutMse.toFixed(4)}`;
        }
      },
      formalization: {
        label: "Binary Concrete Edge Sample",
        formula: "z_{ij} = \\sigma\\!\\left(\\frac{\\ell_{ij} + g_1 - g_0}{\\tau}\\right), \\quad g_0, g_1 \\sim \\text{Gumbel}(0,1)",
        citations: ["kipf2018nri", "jang2017gumbel"]
      },
      microCheck: {
        question: "Why does NRI replace a hard `0`/`1` edge threshold with Binary Concrete sampling during encoder-decoder training?",
        options: [
          "To route smooth pathwise gradients from trajectory reconstruction loss back into the encoder's edge logits.",
          "To eliminate the need for a graph neural network decoder altogether.",
          "To guarantee that all six pairwise edges remain active simultaneously.",
          "To filter measurement noise directly out of raw sensor positions."
        ],
        correctIndex: 0,
        hint: "Ask what happens to the derivative of a step threshold when backpropagating decoder error into the encoder.",
        explanation: "A hard binary threshold has zero derivative almost everywhere, trapping encoder weights. Binary Concrete sampling injects Gumbel noise into a smooth temperature-scaled sigmoid so gradients flow cleanly through discrete graph choices."
      }
    },
    {
      id: "step-3",
      title: "Prune Phantom Springs With Sparsity KL",
      body: "Step 2 cleaned up fractional leakage on almost noiseless motion. Now introduce a realistic sensor hazard: observation noise has been turned up while the sparsity KL penalty starts completely off. Look closely at pair `(0,2)` on both panels. Accidental noisy correlations fooled the unregularized encoder into drawing a thick red dashed **phantom spring** well past the `0.50` threshold line, knocking **Edge F1** down from perfection.\n\nUse the purple KL handle on the right track (or the sparsity slider) to apply variational pressure toward a sparse Bernoulli prior. Tune it carefully until the red false-positive bar shrinks below `0.50` and turns orange, restoring exact `Edge F1 = 1.00`, while stopping short of over-pruning genuine blue chain springs.",
      tryPrompt: "Apply balanced sparsity KL pressure to prune the noise-induced red phantom spring below 0.50 and restore perfect Edge F1 without erasing true links.",
      presetPatch: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Variational Prior",
          title: "ELBO Sparsity Against Noisy Correlations",
          body: "In Step 2, clean trajectories separated true springs from non-edges effortlessly. When real cameras or IMUs add measurement noise, least-squares or neural encoders can overfit random wiggles by inventing false springs between unrelated bodies. NRI counters this inside its variational **Evidence Lower Bound (ELBO)** objective.\n\nThe ELBO balances trajectory reconstruction error against $\\beta$ times the KL divergence from each edge posterior $q_\\phi(z_{ij} \\mid x)$ to a sparse Bernoulli prior ($p_0 = 0.15$). Zero KL weight lets phantom edges survive above `0.50` as red false positives, whereas cranking KL far too high swings to the opposite failure and crushes genuine physical springs down toward zero. Next, find the sweet spot where only true springs remain active.",
          callout: "Watch red phantom edge `(0,2)` retreat below the `0.50` line and turn orange as KL sparsity rises."
        }
      ],
      visibleControls: ["klSparsityWeight", "noiseLevel", "view"],
      visibleLayers: ["trajectories", "graph"],
      focusHandles: ["kl-handle"],
      whyExplanation: "You just calibrated a variational sparsity prior against sensor-noise hallucinations. Adding KL pressure toward the sparse Bernoulli prior shifts every edge logit downward uniformly, knocking the weak noise-driven `(0,2)` correlation below the `0.50` threshold while stronger genuine spring evidence holds all three true chain links active for `Edge F1 = 1.00`.",
      takeaway: "A well-calibrated sparse KL prior suppresses noise-induced phantom edges while preserving genuine physical couplings.",
      goal: {
        prompt: "Prune the noise-induced phantom spring `(0,2)` below the `0.50` decision line while keeping all three true chain springs active for perfect Edge F1.",
        hint: "Drag the purple KL handle rightward (or raise Sparsity KL Weight) until `(0,2)` turns orange under `0.50` and Edge F1 reads `1.00`, avoiding extreme values that delete true springs.",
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
        progressText: (sim: LabD7Sim) => {
          const res = computeNriDiscreteGraphSampling({
            temperature: sim.temperature,
            klSparsityWeight: sim.klSparsityWeight,
            numRolloutSteps: sim.numRolloutSteps,
            noiseLevel: sim.noiseLevel,
            seed: 42
          });
          return `Edge F1: ${res.edgeF1.toFixed(2)} | KL Weight: ${sim.klSparsityWeight.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Sparse Bernoulli KL Penalty",
        formula: "\\mathcal{L}_{\\text{ELBO}} = -\\mathbb{E}_{q_\\phi(z|x)}[\\log p_\\theta(x|z)] + \\beta \\sum_{i<j} \\mathrm{KL}\\!\\left(q_\\phi(z_{ij}|x) \\,\\|\\, p_{\\text{sparse}}\\right)",
        citations: ["kipf2018nri", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens if an engineer sets the sparsity KL weight $\\beta$ excessively high while trying to clean up noisy particle data?",
        options: [
          "Sensor observation noise rises automatically to compensate.",
          "The sampled graph becomes fully connected with all six edges active.",
          "Temperature $\\tau$ collapses to zero.",
          "Posterior collapse over-prunes genuine physical springs along with phantom edges, hurting both Edge F1 and rollout MSE."
        ],
        correctIndex: 3,
        hint: "Think about what dominates the ELBO when the sparse prior penalty outweighs trajectory reconstruction error.",
        explanation: "Excessive KL pressure drives every edge posterior toward the sparse prior $p_0 = 0.15$, erasing real springs like `(0,1)` and causing both Edge F1 and physical prediction accuracy to degrade."
      }
    },
    {
      id: "step-4",
      title: "Sparse NRI vs Dense Graph Rollout MSE",
      body: "Finally, combine both lessons from Steps 2 and 3 on a demanding 50-step rollout under noisy observations. Starting hot with zero sparsity regularization, the model suffers from both failure modes at once: fractional edges leak partial forces and noisy phantom springs pull uncoupled particles together, driving `NRI Sparse MSE` high up toward the red `Dense Graph MSE` bar.\n\nUse both handles (or the temperature and sparsity sliders) together to achieve crisp binary sampling and clean sparse topology recovery. Drive the sparse NRI error bar into the green accurate regime until it beats the dense all-to-all baseline by more than a factor of ten.",
      tryPrompt: "Combine crisp Binary Concrete sampling with balanced sparsity pruning so the sparse NRI bar turns green and outperforms the dense baseline by over tenfold.",
      presetPatch: { view: "tradeoff", temperature: 2.0, klSparsityWeight: 0.0, numRolloutSteps: 50, noiseLevel: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Structural Generalization",
          title: "Why Sparse Topology Beats All-to-All Coupling",
          body: "You might wonder why a dense six-edge graph neural network cannot simply learn to ignore uncoupled pairs under noisy observations. In an all-to-all baseline, even tiny spurious force errors between non-interacting bodies like `(0,3)` and `(1,3)` perturb particle accelerations on every time step.\n\nBecause position is the double time integral of acceleration, constant acceleration mistakes snowball quadratically across 50 rollout steps into severe trajectory divergence. Pairing cold Binary Concrete sampling with calibrated KL sparsity strips away fake interactions cleanly before the decoder unrolls, keeping predicted trajectories locked onto ground truth and preventing the over-mixing pathologies seen in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing). Next, tune both levers to unlock the tenfold accuracy gain.",
          callout: "Watch the `NRI Sparse MSE` bar turn green and shrink to less than one tenth of the red `Dense Graph MSE` bar."
        }
      ],
      visibleControls: ["view", "temperature", "klSparsityWeight", "numRolloutSteps"],
      visibleLayers: ["tradeoff"],
      focusHandles: ["temp-handle", "kl-handle"],
      whyExplanation: "You just paired crisp discrete edge sampling with variational sparsity to unlock long-horizon physical accuracy. Cooling Concrete temperature silenced fractional force leakage while raising KL sparsity removed noise-driven phantom springs, isolating the exact three-edge chain and cutting 50-step rollout MSE more than tenfold below the dense all-to-all baseline.",
      takeaway: "Accurate discrete graph discovery requires both sharp Concrete edge sampling and calibrated sparsity pruning to prevent compounding rollout drift.",
      goal: {
        prompt: "Configure sharp, sparse graph sampling so NRI rollout MSE turns green and beats the dense all-to-all baseline by more than 10x.",
        hint: "Cool Gumbel Temp tau leftward to remove fractional leakage, and raise Sparsity KL Weight rightward to prune phantom springs without deleting real chain edges.",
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
        progressText: (sim: LabD7Sim) => {
          const res = computeNriDiscreteGraphSampling({
            temperature: sim.temperature,
            klSparsityWeight: sim.klSparsityWeight,
            numRolloutSteps: sim.numRolloutSteps,
            noiseLevel: sim.noiseLevel,
            seed: 42
          });
          return `NRI MSE: ${res.rolloutMse.toFixed(4)} vs Dense: ${res.fullyConnectedMse.toFixed(4)}`;
        }
      },
      formalization: {
        label: "Multi-Step Rollout Error",
        formula: "\\mathrm{MSE}_{\\text{rollout}} = \\frac{1}{2 N T} \\sum_{t=1}^{T} \\sum_{i=1}^{N} \\|\\hat{\\mathbf{x}}_i(t) - \\mathbf{x}_i^*(t)\\|_2^2",
        citations: ["kipf2018nri", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does the fully-connected all-to-all graph baseline accumulate dramatically higher 50-step rollout MSE than the discovered sparse NRI graph?",
        options: [
          "The dense baseline simulates fewer integration steps than ground truth.",
          "The dense baseline injects spurious spring forces between uncoupled particle pairs at every step, compounding velocity and position drift.",
          "The dense baseline uses a colder Concrete temperature than the NRI encoder.",
          "The dense baseline discards initial particle velocities at step zero."
        ],
        correctIndex: 1,
        hint: "Trace what happens when non-edges like `(0,3)` exert spring pulls on every integration step.",
        explanation: "Forcing non-interacting pairs to exchange spring forces introduces systematic acceleration error on every step, which integrates over time into massive trajectory divergence compared to the true sparse chain."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "NRI Encoder-Decoder Split",
      kicker: "Architecture",
      question: "Neural Relational Inference is formulated as a variational autoencoder over interacting physical bodies. What hidden latent variable does the NRI encoder infer from observed trajectories?",
      options: [
        "The numerical integration step size $\\Delta t$.",
        "The constant center-of-mass drift velocity of the system.",
        "The discrete edge-type adjacency graph specifying which pairs physically interact.",
        "The total number of particles present in the simulation."
      ],
      correctIndex: 2,
      hint: "NRI uncovers discrete interaction structure before rolling out future motion.",
      explanation: "The NRI encoder outputs posterior probabilities over discrete edge types for every pair of objects, and the decoder performs message passing strictly over that sampled graph to predict future states."
    },
    {
      id: "quiz-2",
      title: "Concrete Relaxation Purpose",
      kicker: "Differentiability",
      question: "Why does NRI sample latent graph edges using the Binary Concrete (Gumbel-Softmax) distribution during training rather than hard thresholding edge probabilities at `0.5`?",
      options: [
        "To propagate low-variance pathwise gradients from trajectory reconstruction error back into the encoder's edge logits.",
        "To lock every edge weight permanently at `0.5` during evaluation.",
        "To bypass message passing inside the decoder network.",
        "To guarantee zero rollout error at arbitrarily long horizons."
      ],
      correctIndex: 0,
      hint: "Consider what happens to backpropagation when a step function has zero slope almost everywhere.",
      explanation: "Hard thresholding breaks gradient flow into the encoder. Concrete sampling uses Gumbel noise and a temperature-scaled sigmoid so derivatives pass smoothly through discrete edge choices."
    },
    {
      id: "quiz-3",
      title: "Temperature Effects",
      kicker: "Bias vs Variance",
      question: "During rollout evaluation on a 4-particle spring chain, an engineer accidentally leaves the Concrete edge temperature very hot ($\\tau = 2.5$). What failure immediately appears in the predicted trajectories?",
      options: [
        "Every non-edge snaps cleanly to exact `0` so rollout error drops to zero.",
        "Pathwise gradient variance diverges to infinity because $1/\\tau$ blows up.",
        "The sparse Bernoulli KL prior weight doubles automatically.",
        "Sampled edges stay fractional near `0.5`, leaking phantom spring forces across uncoupled pairs and increasing rollout MSE."
      ],
      correctIndex: 3,
      hint: "Check what dividing edge logits by a large $\\tau$ does to sigmoid outputs.",
      explanation: "At high temperature, $\\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$ compresses toward `0.5`. Those soft non-edges apply partial phantom pulls along missing links, widening trajectory drift."
    },
    {
      id: "quiz-4",
      title: "Sparsity KL Tradeoff",
      kicker: "Regularization",
      question: "When camera tracking adds measurement noise to particle positions and velocities, what is the primary role of the sparse Bernoulli KL penalty in NRI's ELBO loss?",
      options: [
        "It injects extra position noise to augment the training trajectories.",
        "It penalizes weak noise-induced edge probability mass to prune phantom springs while genuine interactions survive.",
        "It pushes the adjacency matrix toward a fully-connected dense graph.",
        "It replaces the trajectory reconstruction MSE term completely."
      ],
      correctIndex: 1,
      hint: "Remember how the KL term compares inferred edge posteriors against a low-probability prior $p_0 = 0.15$.",
      explanation: "The sparse KL penalty charges a cost for turning edges on, suppressing accidental correlations caused by sensor noise while strong physical spring forces easily pay the penalty to stay active."
    },
    {
      id: "quiz-5",
      title: "Sparse vs Dense Graphs",
      kicker: "Dynamics",
      question: "Why does message passing on the discovered 3-edge sparse chain achieve much lower 50-step rollout MSE than a dense 6-edge all-to-all graph?",
      options: [
        "All-to-all graphs cannot represent symmetric Newton third-law forces.",
        "Sparse graphs remove all observation noise from initial positions.",
        "Sparse graphs exclude uncoupled pairs so spurious cross-forces cannot compound acceleration drift over time.",
        "All-to-all graphs skip velocity integration at every second step."
      ],
      correctIndex: 2,
      hint: "Ask what happens to acceleration error when uncoupled pairs like `(0,3)` exchange force messages.",
      explanation: "Omitting non-interacting edges prevents phantom forces from corrupting particle accelerations at each step, stopping small errors from integrating into runaway multi-step trajectory drift."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Neural Relational Inference as a Graph-Latent VAE",
      category: "architecture",
      markdown: "Kipf et al. (2018) [@kipf2018nri] cast unsupervised interaction discovery as a variational autoencoder whose latent variable $\\mathbf{z}$ is a discrete edge-typed graph over $N$ bodies. The encoder alternates node-to-edge ($v \\to e$) and edge-to-node ($e \\to v$) message passing across observed trajectories to produce edge posteriors $q_\\phi(\\mathbf{z}_{ij} \\mid \\mathbf{x})$, while the decoder predicts future accelerations by passing type-specific force messages exclusively along sampled edges.",
      formula: "q_\\phi(\\mathbf{z}_{ij} \\mid \\mathbf{x}) = \\mathrm{softmax}\\!\\left(f_{\\text{enc}}(\\mathbf{x})_{(i,j)}\\right)",
      citations: ["kipf2018nri", "kingma2014vae"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Binary Concrete (BinConcrete) Edge Reparameterization",
      category: "theory",
      markdown: "For binary edge existence (no-edge vs spring), the $K = 2$ Gumbel-Softmax simplifies to the **Binary Concrete** distribution [@jang2017gumbel; @kipf2018nri]. Using the difference of two independent standard Gumbel variables, $g_1 - g_0 = \\ln(u / (1 - u))$ (a standard logistic random variable), yields $z_{ij} = \\sigma((\\ell_{ij} + L)/\\tau)$. As $\\tau \\to 0^+$, $z_{ij}$ converges in distribution to $\\mathrm{Bernoulli}(\\sigma(\\ell_{ij}))$, while staying smoothly differentiable for every $\\tau > 0$.",
      formula: "z_{ij} = \\sigma\\!\\left(\\frac{\\ell_{ij} + \\ln u - \\ln(1-u)}{\\tau}\\right), \\quad u \\sim \\mathrm{Uniform}(0, 1)",
      citations: ["jang2017gumbel", "kipf2018nri"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Closed-Form Bernoulli KL Divergence and Precision-Recall F1",
      category: "theory",
      markdown: "When every candidate pair $(i, j)$ has independent Bernoulli posterior probability $q_{ij}$ and sparse prior probability $p_0 = 0.15$, the KL regularizer evaluates in exact closed form without Monte Carlo noise: $\\mathrm{KL}(q_{ij} \\parallel p_0) = q_{ij} \\ln(q_{ij}/p_0) + (1 - q_{ij}) \\ln((1 - q_{ij})/(1 - p_0))$ [@kipf2018nri; @bishop2006prml]. Because sparse graphs have far more non-edges than true springs, **Edge F1** $= 2\\mathrm{TP}/(2\\mathrm{TP}+\\mathrm{FP}+\\mathrm{FN})$ catches both false phantom links and missed true springs better than raw accuracy.",
      formula: "\\mathrm{KL}(q_{ij} \\parallel p_0) = q_{ij}\\ln\\frac{q_{ij}}{p_0} + (1 - q_{ij})\\ln\\frac{1 - q_{ij}}{1 - p_0}",
      citations: ["kipf2018nri", "bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Why Sparse Topology Prevents Message-Passing Over-Mixing",
      category: "systems",
      markdown: "In graph simulators such as GNS [@sanchez2020gns] and MeshGraphNets [@pfaff2021], aggregating messages over irrelevant neighbors injects high-frequency noise and blurs localized physics. On $N$ particles, a dense graph sends $O(N^2)$ edge messages per step whereas a sparse physical graph sends $O(N)$, simultaneously reducing GPU compute and eliminating unphysical cross-forces that compound over long rollouts [@kipf2018nri; @lippe2025uvadlc].",
      formula: "\\mathbf{m}_{i \\leftarrow j}^{(t)} = z_{ij}\\,\\psi_\\theta\\!\\left(\\mathbf{x}_i^{(t)}, \\mathbf{x}_j^{(t)}, \\mathbf{v}_i^{(t)}, \\mathbf{v}_j^{(t)}\\right)",
      citations: ["kipf2018nri", "sanchez2020gns", "pfaff2021"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Identifiability of Pairwise Force Laws From Trajectory Windows",
      category: "theory",
      markdown: "Recovering edge weights $A_{ij}$ from observed positions and velocities is an inverse linear-in-forces problem: each particle's acceleration $\\mathbf{a}_i(t)$ is a weighted sum of known pairwise basis forces $\\phi_{ij}(t)$. Short observation windows can leave different pair vectors nearly collinear, producing an ill-conditioned Gram matrix $G = \\sum_t \\Phi(t)^\\top \\Phi(t)$ [@kipf2018nri; @lippe2025uvadlc]. Extending the trajectory horizon diversifies pairwise geometry over time, raising the smallest singular value of $G$ and separating real springs from uncoupled pairs cleanly.",
      formula: "\\hat{\\mathbf{w}} = \\left(\\sum_{t=1}^{T_{\\text{obs}}} \\Phi_t^\\top \\Phi_t + \\lambda I\\right)^{-1} \\sum_{t=1}^{T_{\\text{obs}}} \\Phi_t^\\top \\mathbf{a}_t",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Discretization Gap vs 1/tau Gradient Sensitivity",
      category: "theory",
      markdown: "Define the **discretization gap** as the mean distance of sampled Concrete weights from their rounded binary values, $\\frac{1}{|E|}\\sum_e |z_e - \\mathbf{1}_{z_e \\ge 0.5}|$. At hot $\\tau$, $z_e$ clusters near `0.5` so the gap peaks near `0.5` and fractional springs bias rollouts; meanwhile the sigmoid derivative $\\partial z_e / \\partial \\ell_e = z_e(1 - z_e)/\\tau$ stays small and smooth [@jang2017gumbel]. Cooling $\\tau$ drives the gap to zero while pushing the peak slope up as $1/(4\\tau)$.",
      formula: "\\frac{\\partial z_{ij}}{\\partial \\ell_{ij}} = \\frac{z_{ij}(1 - z_{ij})}{\\tau} \\le \\frac{1}{4\\tau}",
      citations: ["jang2017gumbel", "kipf2018nri"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Symplectic Euler Rollouts and Stability Under Fractional Edges",
      category: "systems",
      markdown: "The NRI physics decoder integrates particle states with semi-implicit (symplectic) Euler updates, updating velocities from spring forces before advancing positions. Unlike explicit Euler, symplectic stepping conserves a shadow Hamiltonian and avoids artificial energy blowup on clean springs. However, when hot Concrete edges leave fractional weights $z_{ij} \\approx 0.4$ on non-edges, the rollout integrates the wrong potential energy landscape $U_z(\\mathbf{x}) = \\frac{1}{2}\\sum_{i<j} z_{ij} k (\\|\\mathbf{x}_j - \\mathbf{x}_i\\| - r_0)^2$, causing systematic phase drift even with a stable integrator [@kipf2018nri; @lippe2025uvadlc].",
      formula: "\\mathbf{v}_i^{(t+1)} = \\mathbf{v}_i^{(t)} + \\Delta t\\,\\mathbf{a}_i^{(t)}, \\quad \\mathbf{x}_i^{(t+1)} = \\mathbf{x}_i^{(t)} + \\Delta t\\,\\mathbf{v}_i^{(t+1)}",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Beta-VAE ELBO Tradeoff and Posterior Collapse on Graphs",
      category: "theory",
      markdown: "Weighting the KL term by $\\beta$ in $\\mathcal{L}_{\\text{ELBO}} = \\mathcal{L}_{\\text{recon}} + \\beta \\sum_{i<j} \\mathrm{KL}(q_\\phi(z_{ij}|x) \\parallel p_0)$ controls the rate-distortion operating point of latent graph discovery [@kipf2018nri; @kingma2014vae]. For small $\\beta$, reconstruction noise variance dominates and admits false-positive phantom springs. For overly large $\\beta$, the prior dominates and triggers **posterior collapse**, driving all edge posteriors to $p_0 = 0.15$ regardless of trajectory evidence.",
      formula: "\\mathcal{L}_\\beta = \\frac{1}{2\\sigma^2} \\sum_{t,i} \\|\\hat{\\mathbf{x}}_i^{(t)} - \\mathbf{x}_i^{(t)}\\|_2^2 + \\beta \\sum_{i<j} \\mathrm{KL}\\!\\left(q_\\phi(z_{ij}|\\mathbf{x}) \\,\\|\\, p_0\\right)",
      citations: ["kipf2018nri", "kingma2014vae"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "How Observation Noise Amplifies Finite-Difference Acceleration Error",
      category: "systems",
      markdown: "Estimating accelerations from noisy velocities via finite differences $(\\tilde{\\mathbf{v}}_{t+1} - \\tilde{\\mathbf{v}}_t)/\\Delta t$ amplifies measurement noise variance by $2/\\Delta t^2$. Because $\\Delta t = 0.05$ here, even modest sensor noise creates noisy acceleration residuals that project onto uncoupled force basis vectors and inflate spurious logits [@lippe2025uvadlc]. Ridge regularization in the encoder plus sparse Bernoulli KL pruning prevents those noise projections from crossing the `0.50` active-edge threshold.",
      formula: "\\mathrm{Var}\\!\\left(\\frac{\\tilde{\\mathbf{v}}_{t+1} - \\tilde{\\mathbf{v}}_t}{\\Delta t}\\right) = \\frac{2\\sigma_v^2}{\\Delta t^2}",
      citations: ["lippe2025uvadlc", "kipf2018nri"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Quadratic Growth of Position Error Under Spurious Accelerations",
      category: "theory",
      markdown: "If a wrong edge injects a small systematic acceleration bias $\\delta \\mathbf{a}$ between two uncoupled particles, integrating twice in time produces a position discrepancy growing initially as $\\frac{1}{2} \\delta \\mathbf{a}\\, t^2$, and in coupled nonlinear spring chains that error feeds back into altered spring lengths on every subsequent step [@kipf2018nri; @lippe2025uvadlc]. Consequently, even a single unpruned phantom spring or dense all-to-all baseline can degrade 50-step rollout MSE by more than an order of magnitude.",
      formula: "\\|\\delta \\mathbf{x}(t)\\| \\approx \\frac{1}{2}\\|\\delta \\mathbf{a}\\|\\, t^2 + O(t^3)",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Multi-Step Teacher Forcing vs Autoregressive Unrolling in NRI",
      category: "architecture",
      markdown: "A classic failure mode in latent graph VAEs is training the decoder only on 1-step teacher-forced predictions: over one tiny step $\\Delta t$, the decoder can simply copy current position and velocity while ignoring the latent graph $\\mathbf{z}$ altogether [@kipf2018nri]. Unrolling the decoder autoregressively for $M = 10$ to $50$ steps without ground-truth resets forces the decoder to rely heavily on the sampled sparse edges to match curved trajectories, locking encoder and decoder together cleanly [@kipf2018nri; @lippe2025uvadlc].",
      formula: "\\mathcal{L}_{\\text{unroll}} = \\sum_{t=1}^{T} \\sum_{i=1}^{N} \\left\\|\\mathbf{x}_i^{(t)} - f_{\\text{dec}}^{(t)}\\!\\left(\\mathbf{x}^{(0)}, \\mathbf{z}\\right)_i\\right\\|_2^2",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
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
