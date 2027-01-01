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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: NRI Graph Sampling",
      body: "In physics, robotics, and multi-agent systems, we often observe moving bodies without knowing which pairs actually push or pull on each other. In this lab, you will see how a graph-latent autoencoder discovers hidden physical springs purely from motion trails, exploring differentiable edge sampling, sparse variational priors, and long-horizon rollouts. We care because uncovering the true sparse interaction graph stops learned physics simulators from accumulating runaway drift.",
      callout: "Inferring hidden physical spring graphs from particle trajectories via Concrete Gumbel-Softmax edges and sparse KL priors.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Hidden Interactions",
      title: "Discovering Invisible Springs From Motion Alone",
      body: "Picture four pucks (`P0` to `P3`) gliding across an air hockey table while invisible elastic bands link only the chain `(0,1)`, `(1,2)`, and `(2,3)`. Each puck accelerates under real **Hookean springs**: $\\mathbf{a}_i = \\sum_{j \\neq i} A_{ij}\\, k(\\|\\mathbf{x}_j - \\mathbf{x}_i\\| - r_0)\\hat{\\mathbf{u}}_{ij}$, where $A_{ij} \\in \\{0, 1\\}$ is the hidden edge switch, $k$ is stiffness, $r_0$ is rest length, and $\\hat{\\mathbf{u}}_{ij}$ points from $i$ to $j$. **Neural Relational Inference (NRI)** infers $A$ with a **graph-latent VAE** ([Lab D.2](#lab=vae-hierarchical-iwae-flow-priors)): an encoder scores edges from motion, and a decoder predicts future paths.\n\nLook at both panels right now. The left plot draws slate true trails, dashed orange predictions, dashed green true springs, and solid blue sampled edges above a blue temperature handle. The right chart scores all $\\binom{4}{2} = 6$ pairs (true links marked `*`) above a purple KL sparsity handle. Next, we sample discrete edge switches without killing gradients.",
      callout: "Correlated pairwise accelerations allow an unsupervised encoder to uncover hidden physical spring links from motion alone.",
      presetPatch: { view: "trajectories", temperature: 0.5, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 }
    },
    {
      id: "intro-2",
      kicker: "Concrete Edges",
      title: "Sampling Discrete Adjacency With Gumbel-Softmax",
      body: "Slide 1 introduced an encoder that gives every particle pair $(i, j)$ a raw **edge logit** $\\ell_{ij}$. Thresholding $\\ell_{ij}$ into a hard `0` (no spring) or `1` (active spring) creates a flat step with zero slope almost everywhere, blocking backpropagation just like `argmax` in [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling).\n\nTo keep graph discovery differentiable, NRI samples each edge switch from a smooth sigmoid perturbed by Gumbel noise: $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau) \\in (0, 1)$, where $\\sigma$ is the logistic sigmoid, $g_0, g_1$ are independent Gumbel draws, and $\\tau > 0$ is temperature. This smooth coin-flip relaxation is the **Binary Concrete distribution**.\n\nLook at the tradeoff view right now at hot $\\tau = 2.20$. The orange **Discretization Gap** curve measures how far sampled switches sit from binary `0` or `1`. At warm $\\tau$, fractional non-edges near `0.5` leak phantom spring pulls into the physics rollout (a neural relaxation artifact). Cooling $\\tau$ snaps edges tightly toward binary values while raising the dashed purple $1/\\tau$ gradient slope. Next, we see what happens when real sensors add noise.",
      callout: "Temperature $\\tau$ trades crisp binary spring switches against smooth $1/\\tau$ pathwise gradients into the graph encoder.",
      presetPatch: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 }
    },
    {
      id: "intro-3",
      kicker: "Sparse Latent Graphs",
      title: "Pruning Phantom Springs With a KL Prior",
      body: "Slide 2 showed how cooling $\\tau$ sharpens sampled switches, yet real cameras and trackers always inject measurement noise into positions and velocities. Sensor noise creates accidental short-term wiggles between uncoupled particles.\n\nWithout regularization, the encoder overfits those wiggles and invents a false-positive **phantom spring**. Look at the thick red dashed link `(0,2)` crossing the left panel and climbing above the `0.50` line on the right.\n\nWe score recovered topology with **Edge F1** $= 2\\mathrm{TP}/(2\\mathrm{TP} + \\mathrm{FP} + \\mathrm{FN})$ against the true three-edge chain (`1.00` means exact recovery). Because physical interaction graphs are sparse, NRI adds a **KL sparsity penalty** $\\beta \\sum_{i<j} \\mathrm{KL}(q_\\phi(z_{ij} \\mid x) \\parallel p_0)$ ([Lab M.1](#lab=bayes-decision-kl-divergence)) pulling edge posteriors toward a sparse Bernoulli prior $p_0 = 0.15$. Weak noise hallucinations drop away while genuine spring forces survive. Next, we measure how sparse topology protects long-horizon rollouts.",
      callout: "A sparse Bernoulli KL prior trims sensor-noise phantom edges while leaving genuine physical springs intact.",
      presetPatch: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 }
    },
    {
      id: "intro-4",
      kicker: "Physical Rollouts",
      title: "Sparse Message Passing vs Dense Baselines",
      body: "Slides 1 through 3 inferred a crisp, sparse interaction graph from noisy motion. Now ask why discovering discrete topology matters instead of just connecting every particle to every other particle.\n\nGiven a sampled graph, the NRI decoder simulates future motion by **message passing**, summing pairwise force messages strictly along active edges. We measure multi-step accuracy with $\\mathrm{MSE}_{\\text{rollout}} = \\frac{1}{2NT}\\sum_{t,i} \\|\\hat{\\mathbf{x}}_i(t) - \\mathbf{x}_i^*(t)\\|_2^2$.\n\nCompare that sparse three-edge chain against a naive **dense all-to-all baseline** coupling all six pairs. On the right panel right now, the red `Dense Graph MSE` bar dwarfs green `NRI Sparse MSE` across 50 steps. Spurious pulls between uncoupled bodies like `(0,3)` inject small acceleration errors $\\delta \\mathbf{a}$ that integrate quadratically ($\\sim \\frac{1}{2}\\delta\\mathbf{a}\\,t^2$) into runaway drift, echoing oversmoothing in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing). Next, you take the controls.",
      callout: "Discovering true sparse topology cuts long-horizon rollout MSE more than tenfold below dense all-to-all message passing.",
      presetPatch: { view: "tradeoff", temperature: 0.3, klSparsityWeight: 0.45, numRolloutSteps: 50, noiseLevel: 0.2 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Why Short Rollouts Hide Dense-Graph Errors",
      body: "Slide 4 argued that discovering a sparse graph matters dramatically for physical dynamics. Yet look closely at the short `15`-step rollout on screen right now (`Observation Noise = 0.05`). All four particles glide along nearly straight segments, and both `NRI MSE` and `Dense Graph MSE` look deceptively tiny.\n\nAn engineer inspects this `15`-step window and claims that inferring a sparse graph is unnecessary overhead because a dense all-to-all baseline already tracks trajectories almost as accurately as the true 3-edge chain.\n\nFalsify their claim by testing the models in a long-horizon regime where sustained Hookean spring pulls bend the trajectories and expose whether dense-graph error stays small.",
      tryPrompt: "Falsify the claim that a dense all-to-all graph matches sparse NRI accuracy by pushing the simulation into a long-horizon regime where sustained spring curvature separates the two errors.",
      presetPatch: { view: "trajectories", temperature: 0.5, klSparsityWeight: 0.15, numRolloutSteps: 15, noiseLevel: 0.05 },
      visibleControls: ["numRolloutSteps", "noiseLevel"],
      visibleLayers: ["trajectories", "graph"],
      focusHandles: ["temp-handle"],
      whyExplanation: "Your experiment refutes the short-horizon illusion. Over `15` steps, particles barely depart from straight-line inertia, masking wrong edges.\n\nOver `45+` steps, repeated Hookean forces bend the true paths while spurious cross-forces in the dense baseline integrate quadratically ($\\|\\delta\\mathbf{x}(t)\\| \\approx \\frac{1}{2}\\|\\delta\\mathbf{a}\\|t^2$) and feed back into wrong spring stretches, blowing up `Dense Graph MSE` far past sparse NRI. The training tradeoff is that multi-step unrolling is slower than 1-step teacher forcing, yet essential for graph identifiability.",
      takeaway: "Short rollouts hide structural graph mistakes under linear inertia, whereas long horizons integrate spurious cross-forces quadratically into severe dense-graph drift.",
      goal: {
        prompt: "Reach a long-horizon rollout regime where sustained spring curvature bends the paths and sharply separates NRI accuracy from the dense baseline.",
        hint: "If wrong edges inject a small acceleration bias $\\delta\\mathbf{a}$ on every step, how does position error $\\|\\delta\\mathbf{x}(t)\\| \\approx \\frac{1}{2}\\|\\delta\\mathbf{a}\\|t^2$ grow as you extend the prediction horizon?",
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
        question: "A team trains an NRI decoder strictly on 1-step teacher-forced predictions ($\\Delta t = 0.05$) instead of multi-step rollouts, and discovers the encoder fails to recover the true spring chain. Why does 1-step training hide the latent graph?",
        options: [
          "Hookean spring forces are identically zero during the first time step.",
          "1-step training disables Gumbel-Softmax sampling inside the encoder.",
          "Over one tiny $\\Delta t$, the decoder achieves tiny MSE by extrapolating current position and velocity linearly ($\\mathbf{x} + \\Delta t\\,\\mathbf{v}$) while largely ignoring spring messages from $\\mathbf{z}$.",
          "Teacher forcing replaces the sparse chain with a fully connected matrix."
        ],
        correctIndex: 2,
        hint: "Over one tiny step $\\Delta t = 0.05$, how does inertial displacement $\\Delta t\\,\\mathbf{v}$ compare in magnitude with spring acceleration displacement $\\frac{1}{2}\\Delta t^2\\,\\mathbf{a}$?",
        explanation: "Because spring acceleration shifts position by only $O(\\Delta t^2)$ in one step, a 1-step decoder can predict next positions accurately from velocity alone and ignore the latent graph $\\mathbf{z}$. Multi-step unrolling forces the decoder to rely on true spring edges."
      }
    },
    {
      id: "step-2",
      title: "Eliminating Fractional Force Leakage",
      body: "Step 1 confirmed that accurate sparse topology protects long-horizon rollouts. Now inspect the relaxation tradeoff view starting at hot temperature $\\tau = 2.20$ with low sensor noise (`0.05`). The orange marker rides high up the **Discretization Gap** curve while `NRI Sparse MSE` is visibly inflated, even though the encoder ranked the true springs correctly.\n\nA colleague sees smooth weights in $(0, 1)$ and hypothesizes that hot Concrete temperatures actually improve physical rollouts by averaging out Gumbel sampling fluctuations.\n\nFalsify their hot-averaging hypothesis on the live diagnostic curves by finding the regime where the orange Discretization Gap collapses toward zero and `NRI Sparse MSE` drops sharply, noting what happens to the dashed purple $1/\\tau$ slope in return.",
      tryPrompt: "Falsify the hot-averaging hypothesis by finding the Concrete sampling regime where the orange Discretization Gap collapses near zero and `NRI Sparse MSE` drops sharply.",
      presetPatch: { view: "tradeoff", temperature: 2.2, klSparsityWeight: 0.15, numRolloutSteps: 30, noiseLevel: 0.05 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Concrete Relaxation",
          title: "Trading Discretization Gap Against Gradient Slope",
          body: "In Step 1, trajectories rolled out under a moderate temperature. Now switch to the relaxation diagnostics to inspect $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$ across temperatures. At warm $\\tau$, dividing negative non-edge logits by a large denominator flattens the sigmoid so both true edges and non-edges drift toward `0.5`.\n\nThat fractional leakage is a neural relaxation artifact: uncoupled pairs exert partial phantom pulls that distort the symplectic rollout potential energy on every step. Conversely, sharpening switches steepens the dashed purple $1/\\tau$ derivative slope just like [Lab D.5](#lab=gumbel-softmax-subset-graph-sampling). Next, test whether hot temperatures help or hurt rollout physics.",
          callout: "Binary Concrete temperature trades fractional edge leakage against the dashed purple $1/\\tau$ gradient sensitivity."
        }
      ],
      visibleControls: ["view", "temperature"],
      visibleLayers: ["tradeoff"],
      focusHandles: ["temp-handle"],
      whyExplanation: "Your test refutes the hot-averaging hypothesis. Dividing strongly negative non-edge logits by large $\\tau$ pulls $\\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$ toward `0.5`, injecting fractional phantom forces into the wrong potential energy $U_z(\\mathbf{x})$ at every symplectic step.\n\nCooling into the crisp regime ($\\tau \\le 0.35$) snaps true links near `1` and non-edges near `0`, collapsing the orange Discretization Gap and slashing rollout MSE by over an order of magnitude. The optimization tradeoff is steeper $1/(4\\tau)$ gradient sensitivity.",
      takeaway: "Cooling Binary Concrete temperature eliminates fractional phantom forces in the physics rollout at the price of steeper $1/\\tau$ gradient sensitivity.",
      goal: {
        prompt: "Collapse the orange Discretization Gap toward zero so sampled switches snap near-binary and `NRI Sparse MSE` drops sharply.",
        hint: "In $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$, what happens to uncoupled edges with negative logits $\\ell_{ij} < 0$ when $\\tau$ shrinks versus stays large, and how do fractional weights near `0.5` distort rollout forces?",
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
        question: "At an ambiguous edge where $z_{ij} = 0.5$, the Binary Concrete slope $\\partial z_{ij} / \\partial \\ell_{ij} = z_{ij}(1 - z_{ij})/\\tau$ reaches its peak $1/(4\\tau)$. If you cut $\\tau$ from `2.0` down to `0.25`, how do both the peak logit slope and fractional leakage on a strongly negative non-edge ($\\ell_{ij} = -3$) respond?",
        options: [
          "Peak slope drops `8x`, while the negative non-edge rises toward `0.5`.",
          "Peak slope increases `8x` (from `0.125` to `1.0`), while the negative non-edge collapses sharply toward `0`, silencing fractional phantom pulls.",
          "Peak slope stays fixed at `0.25`, while all six edges converge to `0.5`.",
          "Peak slope increases `2x`, while Gumbel noise vanishes identically."
        ],
        correctIndex: 1,
        hint: "What values do $1/(4\\tau)$ and $\\sigma(-3/\\tau)$ take at $\\tau = 2.0$ compared with $\\tau = 0.25$?",
        explanation: "Cutting $\\tau$ by `8x` multiplies the peak sigmoid slope $1/(4\\tau)$ by `8x` (from `0.125` to `1.0`). Simultaneously, $\\sigma(-3/\\tau)$ drops from $\\sigma(-1.5) \\approx 0.18$ down to $\\sigma(-12) \\approx 6 \\times 10^{-6}$, eliminating fractional force leakage."
      }
    },
    {
      id: "step-3",
      title: "Resolving Noise-Induced Phantom Springs",
      body: "Step 2 silenced fractional leakage on clean motion. Now confront a realistic sensor hazard: observation noise is fixed at `0.20` while the sparsity KL penalty starts at `0.00`. Finite-difference noise projects onto uncoupled pair `(0,2)`, tricking the unregularized encoder into drawing a thick red dashed **phantom spring** above the `0.50` line and knocking **Edge F1** below `1.00`.\n\nKeeping sensor noise fixed at `0.20`, a student claims that monotonicity holds: either zero regularization or maximum sparsity regularization (`1.50`) must be best because stronger sparsity can only make the recovered graph cleaner.\n\nFalsify both extremes on the live edge posteriors and find the balanced variational regime that drops phantom spring `(0,2)` below `0.50` while keeping all three true chain links active (`Edge F1 = 1.00`).",
      tryPrompt: "Keeping sensor noise fixed at `0.20`, falsify both extremes (zero and maximum regularization) by finding a balanced regime that prunes phantom edge `(0,2)` below `0.50` and restores `Edge F1 = 1.00`.",
      presetPatch: { view: "trajectories", temperature: 0.35, klSparsityWeight: 0.0, numRolloutSteps: 30, noiseLevel: 0.2 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Variational Prior",
          title: "ELBO Sparsity Against Noisy Correlations",
          body: "In Step 2, clean trajectories separated true springs from non-edges effortlessly. When cameras or IMUs add measurement noise, finite-difference acceleration errors scale as $2\\sigma_v^2/\\Delta t^2$ and can fool an unregularized encoder into inventing phantom links between uncoupled bodies. NRI counters this inside its variational **Evidence Lower Bound (ELBO)**.\n\nThe ELBO trades trajectory reconstruction error against $\\beta$ times the KL divergence from each edge posterior $q_\\phi(z_{ij} \\mid x)$ to a sparse Bernoulli prior ($p_0 = 0.15$). Too little KL weight admits noisy false positives, while excessive KL pressure overwhelms physical evidence and erases genuine springs. Next, test both extremes on noisy data.",
          callout: "In the ELBO, $\\beta$ sets the tradeoff between admitting noisy false positives and over-pruning genuine physical links."
        }
      ],
      visibleControls: ["klSparsityWeight", "noiseLevel", "view"],
      visibleLayers: ["trajectories", "graph"],
      focusHandles: ["kl-handle"],
      whyExplanation: "You just falsified both monotonic extremes and found the rate-distortion sweet spot. At zero KL, noise-amplified acceleration residuals push weak pair `(0,2)` above `0.50` (a false positive), while extreme KL triggers **posterior collapse** toward $p_0 = 0.15$ and deletes real chain springs (false negatives).\n\nModerate sparse KL pressure ($\\beta \\ge 0.35$) shifts every logit downward just enough to drop weak noise edge `(0,2)` below `0.50` while strong Hookean evidence keeps all three true springs active for exact `Edge F1 = 1.00`.",
      takeaway: "A calibrated sparse Bernoulli KL prior suppresses noise-induced phantom edges while stopping short of posterior collapse that deletes genuine springs.",
      goal: {
        prompt: "At fixed noisy observations, prune phantom spring `(0,2)` below `0.50` while keeping all three true chain springs active (`Edge F1 = 1.00`).",
        hint: "In the ELBO, how does shifting edge logits downward toward the sparse prior ($p_0 = 0.15$) affect weak noise-driven pair `(0,2)` differently from strong physical springs, and what breaks if that penalty outweighs true trajectory evidence?",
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
        question: "With observation noise fixed at `0.20`, an engineer pushes sparsity KL weight $\\beta$ all the way to `1.50` to guarantee zero phantom edges, and watches `Edge F1` plummet even though `(0,2)` vanished. What mechanism caused `Edge F1` to collapse?",
        options: [
          "High $\\beta$ increases sensor observation noise inside the trajectories.",
          "High $\\beta$ forces the sampled adjacency matrix to become fully connected.",
          "High $\\beta$ raises Concrete temperature $\\tau$ until every edge equals `0.50`.",
          "Posterior collapse: the sparse prior penalty outweighs reconstruction likelihood, pulling genuine physical springs below `0.50` and causing false negatives."
        ],
        correctIndex: 3,
        hint: "What happens to recall inside $\\text{F1} = 2\\mathrm{TP}/(2\\mathrm{TP}+\\mathrm{FP}+\\mathrm{FN})$ when $\\beta$ drags true spring posteriors toward $p_0 = 0.15$?",
        explanation: "When $\\beta$ is too large, minimizing KL to $p_0 = 0.15$ dominates the ELBO and collapses real spring posteriors below `0.50`. Those false negatives slash recall, degrading both Edge F1 and physical rollout accuracy."
      }
    },
    {
      id: "step-4",
      title: "Sparse NRI vs Dense Graph Rollout MSE",
      body: "Finally, combine both lessons from Steps 2 and 3 on a demanding `50`-step rollout under noisy observations (`Observation Noise = 0.20`). Starting hot ($\\tau = 2.00$) with zero sparsity penalty, `NRI Sparse MSE` sits high beside the red `Dense Graph MSE` bar and the stepwise trajectory drift curve climbs steeply.\n\nA colleague claims that fixing *only* one failure mode (either sharpening Concrete switches OR pruning phantom links, without fixing both) suffices to push `NRI Sparse MSE` into the green accurate regime (`< 0.04`) and beat the dense baseline by more than tenfold.\n\nTest their single-lever claim directly, then discover the joint operating regime that unlocks the >10x accuracy advantage.",
      tryPrompt: "Test whether fixing only one failure mode is enough on a noisy 50-step rollout, then discover the joint operating regime where `NRI Sparse MSE` turns green and beats the dense baseline by more than tenfold.",
      presetPatch: { view: "tradeoff", temperature: 2.0, klSparsityWeight: 0.0, numRolloutSteps: 50, noiseLevel: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Structural Generalization",
          title: "Why Sparse Topology Beats All-to-All Coupling",
          body: "You might wonder why a dense six-edge graph neural network cannot simply learn to ignore uncoupled pairs under noisy data. In an all-to-all baseline, even small spurious force messages between uncoupled bodies like `(0,3)` and `(1,3)` perturb particle accelerations at every integration step.\n\nBecause position integrates acceleration twice, systematic acceleration bias compounds quadratically across 50 steps and feeds back into stretched spring lengths, mirroring the spectral over-mixing seen in [Lab G.2](#lab=message-passing-gnn-spectral-oversmoothing). Next, test on a noisy 50-step rollout whether fixing either temperature or sparsity alone can beat the dense baseline tenfold.",
          callout: "Long-horizon accuracy requires isolating the true sparse topology cleanly before the symplectic decoder unrolls."
        }
      ],
      visibleControls: ["view", "temperature", "klSparsityWeight", "numRolloutSteps"],
      visibleLayers: ["tradeoff"],
      focusHandles: ["temp-handle", "kl-handle"],
      whyExplanation: "Your test refutes the single-lever claim on a noisy 50-step rollout. Sharpening $\\tau$ without sparsity locks noisy phantom spring `(0,2)` hard ON near `1.0`, while adding KL sparsity at hot $\\tau = 2.0$ still leaves pruned non-edges smeared near `0.5`.\n\nPairing crisp Binary Concrete sampling ($\\tau \\le 0.35$) with balanced sparse KL regularization ($\\beta \\ge 0.40$) isolates the exact 3-edge chain and slashes 50-step rollout MSE more than tenfold below the dense baseline. The honest tradeoff is steeper training gradients and extra hyperparameter tuning in exchange for long-horizon structural accuracy.",
      takeaway: "Long-horizon physical accuracy under sensor noise requires both sharp Concrete switches and calibrated sparse KL pruning; fixing either failure alone leaves compounding drift.",
      goal: {
        prompt: "Reach a sharp, sparse operating regime where `NRI Sparse MSE` turns green (`< 0.04`) and outperforms `Dense Graph MSE` by more than 10x.",
        hint: "If you remove fractional leakage while phantom spring `(0,2)` stays active, what force still corrupts the 50-step rollout, and if you prune `(0,2)` while staying hot, why do non-edges near `0.5` still cause drift?",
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
        question: "On a noisy 50-step rollout, Engineer A sets $\\tau = 0.25$ with $\\beta = 0$, whereas Engineer B sets $\\beta = 0.45$ with $\\tau = 2.0$. Why do BOTH models suffer severe trajectory drift compared to tuning both levers together?",
        options: [
          "Engineer A locks noise-induced phantom spring `(0,2)` hard ON near `1.0`, while Engineer B lets hot $\\tau$ smear pruned non-edges back toward `0.5`; both inject systematic acceleration biases across 50 steps.",
          "Both engineers violate Newton's third law by making the adjacency matrix asymmetric.",
          "Both configurations drop the rollout horizon from `50` steps down to `10` steps.",
          "Engineer A suffers posterior collapse while Engineer B suffers $1/\\tau$ gradient blowup."
        ],
        correctIndex: 0,
        hint: "What happens to the sampled weight of phantom edge `(0,2)` under Engineer A, and what happens to all non-edge weights under Engineer B?",
        explanation: "Crisp temperature without sparsity turns false-positive `(0,2)` into a full-strength phantom spring, whereas sparsity without crisp temperature allows warm sigmoid compression to leak fractional forces on all non-edges. Both corrupt accelerations at every step."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Trajectory Length & Force Identifiability",
      kicker: "Inverse Problems",
      question: "Why does observing only `4` consecutive time steps of a 4-particle spring system often fail to separate true chain springs from uncoupled pairs even when sensor noise is very small?",
      options: [
        "Hookean springs exert zero force during the first four steps of simulation.",
        "The Binary Concrete distribution is undefined for fewer than 10 time steps.",
        "Over a tiny window, pairwise force basis vectors stay nearly collinear, leaving the normal-equation Gram matrix $G = \\sum_t \\Phi_t^\\top \\Phi_t$ ill-conditioned until longer motion diversifies relative geometry.",
        "Short windows force the encoder to drop the diagonal entries of the adjacency matrix."
      ],
      correctIndex: 2,
      hint: "When particle positions barely rotate over `4` frames, what happens to the columns of the force basis matrix $\\Phi$ and the conditioning of $G = \\sum_t \\Phi_t^\\top \\Phi_t$?",
      explanation: "Recovering edge weights from accelerations solves normal equations with Gram matrix $G = \\sum_t \\Phi_t^\\top \\Phi_t$. Over a few frames, pairwise direction vectors barely rotate, keeping $G$ nearly singular until longer trajectories raise its smallest singular value."
    },
    {
      id: "quiz-2",
      title: "Binary Concrete & Logistic Noise Limit",
      kicker: "Differentiability",
      question: "In Binary Concrete edge sampling $z_{ij} = \\sigma((\\ell_{ij} + g_1 - g_0)/\\tau)$, why does the Gumbel difference $g_1 - g_0$ simplify to $\\ln(u/(1 - u))$ for $u \\sim \\mathrm{Uniform}(0, 1)$, and what distribution does $z_{ij}$ approach as $\\tau \\to 0^+$?",
      options: [
        "The difference of two i.i.d. $\\mathrm{Gumbel}(0, 1)$ variables is a standard logistic variable, so as $\\tau \\to 0^+$ the sign of $\\ell_{ij} + \\ln(u/(1 - u))$ yields exact $\\mathrm{Bernoulli}(\\sigma(\\ell_{ij}))$ draws.",
        "$g_1 - g_0$ is standard Gaussian, so $z_{ij}$ converges to a deterministic constant `0.5` as $\\tau \\to 0^+$.",
        "$g_1 - g_0$ is always positive, forcing every edge probability toward `1.0` as $\\tau \\to 0^+$.",
        "The two Gumbel draws cancel identically to zero, removing all randomness from the latent graph."
      ],
      correctIndex: 0,
      hint: "When you solve $\\ell_{ij} + \\ln(u/(1 - u)) > 0$ for $u \\sim \\mathrm{Uniform}(0, 1)$, what exact probability do you obtain in terms of $\\sigma(\\ell_{ij})$?",
      explanation: "The inequality $\\ell_{ij} + \\ln(u/(1-u)) > 0$ rearranges to $u > 1/(1 + e^{\\ell_{ij}}) = 1 - \\sigma(\\ell_{ij})$, which occurs with probability exactly $\\sigma(\\ell_{ij})$. Thus Binary Concrete converges in distribution to exact Bernoulli edge sampling as $\\tau \\to 0^+$."
    },
    {
      id: "quiz-3",
      title: "Finite-Difference Noise Amplification",
      kicker: "Sensors",
      question: "An NRI pipeline cuts its camera sampling step $\\Delta t$ in half (from `0.05` to `0.025`) while velocity measurement variance $\\sigma_v^2$ stays constant, estimating accelerations via $(\\tilde{\\mathbf{v}}_{t+1} - \\tilde{\\mathbf{v}}_t)/\\Delta t$. How does acceleration noise variance respond, and what risk follows?",
      options: [
        "Acceleration noise variance halves (`0.5x`), automatically eliminating phantom springs.",
        "Acceleration noise variance stays unchanged because $\\sigma_v^2$ did not change.",
        "Acceleration noise variance doubles (`2x`), improving Edge F1 at zero KL weight.",
        "Acceleration noise variance quadruples (`4x`) because $\\mathrm{Var}(\\tilde{\\mathbf{a}}) = 2\\sigma_v^2 / \\Delta t^2$, increasing false-positive projections onto phantom springs unless regularized."
      ],
      correctIndex: 3,
      hint: "If you replace $\\Delta t$ with $\\Delta t / 2$ inside $\\mathrm{Var}((\\tilde{\\mathbf{v}}_{t+1} - \\tilde{\\mathbf{v}}_t)/\\Delta t) = 2\\sigma_v^2 / \\Delta t^2$, by what factor does the acceleration variance scale?",
      explanation: "Dividing noisy velocity differences by $\\Delta t$ scales variance by $1/\\Delta t^2$. Halving $\\Delta t$ quadruples acceleration noise variance, making unregularized force regression much more prone to hallucinating phantom edges."
    },
    {
      id: "quiz-4",
      title: "Why Prior p0 = 0.50 Fails to Prune",
      kicker: "Regularization",
      question: "A student wants to prune noise-induced phantom springs and argues that setting the Bernoulli prior to $p_0 = 0.50$ instead of $p_0 = 0.15$ will work just as well as long as the KL weight $\\beta$ is large. What is the flaw in their claim?",
      options: [
        "Bernoulli KL divergence is mathematically undefined at $p_0 = 0.50$.",
        "A prior at $p_0 = 0.50$ pulls edge posteriors toward the `0.50` decision boundary rather than below it, applying zero sparsity bias to suppress weak false-positive edges.",
        "Setting $p_0 = 0.50$ forces Concrete temperature $\\tau$ to diverge to infinity.",
        "A prior of $p_0 = 0.50$ deletes all three true springs immediately even at $\\beta = 0$."
      ],
      correctIndex: 1,
      hint: "Where does $\\mathrm{KL}(q_{ij} \\parallel p_0)$ reach its zero minimum when $p_0 = 0.50$ versus $p_0 = 0.15$, and which side of the `0.50` threshold does it pull weak edges toward?",
      explanation: "Minimizing $\\mathrm{KL}(q_{ij} \\parallel p_0)$ shrinks $q_{ij}$ toward $p_0$. When $p_0 = 0.50$, the prior treats edges and non-edges symmetrically and pulls weak edges toward `0.50` instead of pushing phantom links firmly below threshold."
    },
    {
      id: "quiz-5",
      title: "Quadratic Drift & O(N) Scaling",
      kicker: "Dynamics",
      question: "Why does a single unpruned phantom spring degrade 50-step rollout MSE far more than `5x` its 10-step MSE, and what secondary systems advantage does sparse topology provide on $N$-body simulations?",
      options: [
        "Rollout error grows linearly with $t$, while sparse graphs require $O(N^3)$ message passing.",
        "Symplectic Euler becomes unstable on sparse graphs unless all edges are active.",
        "A persistent acceleration error $\\delta\\mathbf{a}$ integrates as $\\sim \\frac{1}{2}\\delta\\mathbf{a}\\,t^2$ (multiplying position drift by $\\sim 25\\times$ and MSE even further across `5x` horizon, amplified by nonlinear spring feedback), while sparse graphs cut per-step message passing from $O(N^2)$ to $O(N)$.",
        "Dense graphs ignore initial velocities at $t = 0$, creating a constant offset independent of horizon."
      ],
      correctIndex: 2,
      hint: "How does a constant acceleration bias $\\delta\\mathbf{a}$ scale after integrating twice over time $t$, and how many active edges exist in a chain versus a complete graph on $N$ nodes?",
      explanation: "Double integration turns constant force error into $O(t^2)$ position drift (and $O(t^4)$ squared error before nonlinear coupling saturates it). Meanwhile, sparse physical graphs pass $O(N)$ edge messages per step rather than $O(N^2)$, cutting both drift and GPU compute."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Neural Relational Inference as a Graph-Latent VAE",
      category: "architecture",
      markdown: "Kipf et al. (2018) [@kipf2018nri] cast unsupervised interaction discovery as a permutation-equivariant variational autoencoder whose latent variable $\\mathbf{z}$ is a discrete edge-typed graph over $N$ bodies. The encoder alternates node-to-edge ($v \\to e$) and edge-to-node ($e \\to v$) message passing across observed trajectories to emit edge posteriors $q_\\phi(\\mathbf{z}_{ij} \\mid \\mathbf{x})$, while the decoder predicts future accelerations strictly along sampled edges. A key systems bottleneck is that evaluating all candidate pairs scales as $O(N^2)$ in the encoder, motivating spatial k-NN pruning or hierarchical pooling on large physical scenes.",
      formula: "q_\\phi(\\mathbf{z}_{ij} \\mid \\mathbf{x}) = \\mathrm{softmax}\\!\\left(f_{\\text{enc}}(\\mathbf{x})_{(i,j)}\\right)",
      citations: ["kipf2018nri", "kingma2014vae"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Binary Concrete (BinConcrete) Edge Reparameterization",
      category: "theory",
      markdown: "For binary edge existence (no-edge vs spring), the $K = 2$ Gumbel-Softmax simplifies to the **Binary Concrete** distribution [@jang2017gumbel; @kipf2018nri]. Using the exact identity that the difference of two i.i.d. $\\mathrm{Gumbel}(0, 1)$ draws equals a standard logistic variable $L = g_1 - g_0 = \\ln(u / (1 - u))$ yields $z_{ij} = \\sigma((\\ell_{ij} + L)/\\tau)$. Because $\\mathbb{P}(\\ell_{ij} + L > 0) = \\sigma(\\ell_{ij})$, $z_{ij}$ converges in distribution to $\\mathrm{Bernoulli}(\\sigma(\\ell_{ij}))$ as $\\tau \\to 0^+$ while staying smoothly differentiable for every $\\tau > 0$ (clamping $u$ away from `0` and `1` to prevent log overflow).",
      formula: "z_{ij} = \\sigma\\!\\left(\\frac{\\ell_{ij} + \\ln u - \\ln(1-u)}{\\tau}\\right), \\quad u \\sim \\mathrm{Uniform}(0, 1)",
      citations: ["jang2017gumbel", "kipf2018nri"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Closed-Form Bernoulli KL Divergence and Precision-Recall F1",
      category: "theory",
      markdown: "With independent Bernoulli edge posteriors $q_{ij}$ and sparse prior $p_0 = 0.15$, the KL regularizer evaluates in exact zero-variance closed form: $\\mathrm{KL}(q_{ij} \\parallel p_0) = q_{ij} \\ln(q_{ij}/p_0) + (1 - q_{ij}) \\ln((1 - q_{ij})/(1 - p_0))$ [@kipf2018nri; @bishop2006prml]. Notice the edge-case subtlety: choosing $p_0 = 0.5$ removes all sparsity push because the minimum sits right on the threshold, whereas $p_0 \\ll 0.5$ asymmetrically penalizes weak noise-induced false positives. Because sparse graphs are class-imbalanced, **Edge F1** $= 2\\mathrm{TP}/(2\\mathrm{TP}+\\mathrm{FP}+\\mathrm{FN})$ evaluates structure far more faithfully than raw accuracy.",
      formula: "\\mathrm{KL}(q_{ij} \\parallel p_0) = q_{ij}\\ln\\frac{q_{ij}}{p_0} + (1 - q_{ij})\\ln\\frac{1 - q_{ij}}{1 - p_0}",
      citations: ["kipf2018nri", "bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Why Sparse Topology Prevents Message-Passing Over-Mixing",
      category: "systems",
      markdown: "In learned physics simulators such as GNS [@sanchez2020gns] and MeshGraphNets [@pfaff2021], aggregating messages over non-interacting neighbors injects spurious force bias and accelerates spectral oversmoothing across layers. On $N$ particles, a dense all-to-all graph processes $O(N^2)$ edge messages per rollout step whereas a sparse physical graph processes $O(N)$, simultaneously slashing GPU compute/memory traffic and preventing unphysical cross-forces from compounding across long autoregressive rollouts [@kipf2018nri; @lippe2025uvadlc].",
      formula: "\\mathbf{m}_{i \\leftarrow j}^{(t)} = z_{ij}\\,\\psi_\\theta\\!\\left(\\mathbf{x}_i^{(t)}, \\mathbf{x}_j^{(t)}, \\mathbf{v}_i^{(t)}, \\mathbf{v}_j^{(t)}\\right)",
      citations: ["kipf2018nri", "sanchez2020gns", "pfaff2021"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Identifiability of Pairwise Force Laws From Trajectory Windows",
      category: "theory",
      markdown: "Recovering edge weights $A_{ij}$ from observed positions and velocities is an inverse linear-in-forces problem: each particle's acceleration $\\mathbf{a}_i(t)$ is a weighted sum of pairwise basis forces $\\phi_{ij}(t)$. Over short observation windows, relative displacement vectors barely rotate, making columns of $\\Phi$ nearly collinear and leaving the Gram matrix $G = \\sum_t \\Phi_t^\\top \\Phi_t$ ill-conditioned with tiny minimum singular value [@kipf2018nri; @lippe2025uvadlc]. Extending the trajectory horizon diversifies pairwise geometry over time, improving the condition number $\\kappa(G)$ and uniquely separating true springs from uncoupled pairs.",
      formula: "\\hat{\\mathbf{w}} = \\left(\\sum_{t=1}^{T_{\\text{obs}}} \\Phi_t^\\top \\Phi_t + \\lambda I\\right)^{-1} \\sum_{t=1}^{T_{\\text{obs}}} \\Phi_t^\\top \\mathbf{a}_t",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Discretization Gap vs 1/tau Gradient Sensitivity",
      category: "theory",
      markdown: "Define the **discretization gap** as the mean distance of sampled Concrete weights from rounded binary values, $\\frac{1}{|E|}\\sum_e |z_e - \\mathbf{1}_{z_e \\ge 0.5}|$. At hot $\\tau$, $z_e$ clusters near `0.5` so the gap peaks near `0.5` and fractional springs bias rollouts; meanwhile the sigmoid derivative $\\partial z_e / \\partial \\ell_e = z_e(1 - z_e)/\\tau$ stays small and smooth [@jang2017gumbel]. Cooling $\\tau$ drives the gap to zero while pushing the peak slope at $z_e = 0.5$ up as $1/(4\\tau)$, so NRI training typically anneals $\\tau$ from warm (`1.0` to `0.5`) down toward crisp evaluation.",
      formula: "\\frac{\\partial z_{ij}}{\\partial \\ell_{ij}} = \\frac{z_{ij}(1 - z_{ij})}{\\tau} \\le \\frac{1}{4\\tau}",
      citations: ["jang2017gumbel", "kipf2018nri"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Symplectic Euler Rollouts and Stability Under Fractional Edges",
      category: "systems",
      markdown: "The NRI physics decoder integrates particle states with semi-implicit (symplectic) Euler updates, advancing velocities from spring forces before updating positions. Unlike explicit Euler, symplectic stepping preserves phase-space volume and conserves a shadow Hamiltonian on clean springs. However, when hot Concrete edges leave fractional weights $z_{ij} \\approx 0.4$ on non-edges, even a perfectly symplectic integrator evolves the wrong potential energy landscape $U_z(\\mathbf{x}) = \\frac{1}{2}\\sum_{i<j} z_{ij} k (\\|\\mathbf{x}_j - \\mathbf{x}_i\\| - r_0)^2$, proving that numerical stability cannot rescue structural model bias [@kipf2018nri; @lippe2025uvadlc].",
      formula: "\\mathbf{v}_i^{(t+1)} = \\mathbf{v}_i^{(t)} + \\Delta t\\,\\mathbf{a}_i^{(t)}, \\quad \\mathbf{x}_i^{(t+1)} = \\mathbf{x}_i^{(t)} + \\Delta t\\,\\mathbf{v}_i^{(t+1)}",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Beta-VAE ELBO Tradeoff and Posterior Collapse on Graphs",
      category: "theory",
      markdown: "Weighting the KL term by $\\beta$ in $\\mathcal{L}_{\\beta} = \\mathcal{L}_{\\text{recon}} + \\beta \\sum_{i<j} \\mathrm{KL}(q_\\phi(z_{ij}|x) \\parallel p_0)$ traces the rate-distortion frontier of latent graph discovery [@kipf2018nri; @kingma2014vae]. For small $\\beta$, reconstruction noise variance dominates and admits false-positive phantom springs. For overly large $\\beta$, the prior dominates and triggers **posterior collapse**, driving all edge posteriors to $p_0 = 0.15$ regardless of trajectory evidence; practical systems schedule $\\beta$ warm-up (KL annealing) so the encoder first locks onto physical forces before pruning noise.",
      formula: "\\mathcal{L}_\\beta = \\frac{1}{2\\sigma^2} \\sum_{t,i} \\|\\hat{\\mathbf{x}}_i^{(t)} - \\mathbf{x}_i^{(t)}\\|_2^2 + \\beta \\sum_{i<j} \\mathrm{KL}\\!\\left(q_\\phi(z_{ij}|\\mathbf{x}) \\,\\|\\, p_0\\right)",
      citations: ["kipf2018nri", "kingma2014vae"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "How Observation Noise Amplifies Finite-Difference Acceleration Error",
      category: "systems",
      markdown: "Estimating accelerations from noisy velocities via finite differences $(\\tilde{\\mathbf{v}}_{t+1} - \\tilde{\\mathbf{v}}_t)/\\Delta t$ amplifies measurement noise variance by $2/\\Delta t^2$ (and second-order position differences amplify position noise by $6/\\Delta t^4$). Because $\\Delta t = 0.05$ here, variance jumps `800x`, projecting random residuals onto uncoupled force basis vectors and inflating spurious logits [@lippe2025uvadlc]. Ridge regularization in the encoder, integral/weak-form formulations, and sparse Bernoulli KL pruning prevent those noise projections from crossing the `0.50` active-edge threshold.",
      formula: "\\mathrm{Var}\\!\\left(\\frac{\\tilde{\\mathbf{v}}_{t+1} - \\tilde{\\mathbf{v}}_t}{\\Delta t}\\right) = \\frac{2\\sigma_v^2}{\\Delta t^2}",
      citations: ["lippe2025uvadlc", "kipf2018nri"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Quadratic Growth of Position Error Under Spurious Accelerations",
      category: "theory",
      markdown: "If a wrong edge injects a small systematic acceleration bias $\\delta \\mathbf{a}$ between two uncoupled particles, integrating twice in time produces a position discrepancy growing initially as $\\frac{1}{2} \\delta \\mathbf{a}\\, t^2$ (so squared position error grows as $O(t^4)$ before nonlinear coupling bounds it), and in coupled nonlinear spring chains that displacement immediately alters neighbor spring lengths on every subsequent step [@kipf2018nri; @lippe2025uvadlc]. Consequently, even one unpruned phantom spring or dense all-to-all baseline can degrade 50-step rollout MSE by more than an order of magnitude.",
      formula: "\\|\\delta \\mathbf{x}(t)\\| \\approx \\frac{1}{2}\\|\\delta \\mathbf{a}\\|\\, t^2 + O(t^3)",
      citations: ["kipf2018nri", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Multi-Step Teacher Forcing vs Autoregressive Unrolling in NRI",
      category: "architecture",
      markdown: "A classic failure mode in latent graph VAEs is training the decoder exclusively on 1-step teacher-forced predictions: over one tiny step $\\Delta t$, inertial motion $\\Delta t\\,\\mathbf{v}$ dwarfs spring acceleration $\\frac{1}{2}\\Delta t^2\\,\\mathbf{a}$, letting the decoder copy kinematics and ignore the latent graph $\\mathbf{z}$ altogether [@kipf2018nri]. Autoregressively unrolling the decoder for $M = 10$ to $50$ steps without ground-truth resets forces reliance on sampled sparse edges, though systems implementations must balance unroll length against $O(M)$ backpropagation-through-time memory and gradient clipping [@kipf2018nri; @lippe2025uvadlc].",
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
