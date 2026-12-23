import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeMdpBellmanAndGae,
  computeTabularActorCritic
} from "../../sim/rlMetaLlmCore";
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

export interface LabR2Sim {
  view: "mdp" | "gae" | "ac";
  gamma: number;
  gaeLambda: number;
  wallBlocked: boolean;
  valueIterSteps: number;
  livingReward: number;
  actorLr: number;
  criticLr: number;
  useBaseline: boolean;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "mdp",
  gamma: 0.9,
  gaeLambda: 0.8,
  wallBlocked: true,
  valueIterSteps: 20,
  livingReward: -0.04,
  actorLr: 0.08,
  criticLr: 0.15,
  useBaseline: true
};

function toSimParams(params: LabParams): LabR2Sim {
  const viewRaw = String(params.view ?? "mdp");
  const view: "mdp" | "gae" | "ac" =
    viewRaw === "gae" ? "gae" : viewRaw === "ac" ? "ac" : "mdp";
  const gamma = clamp(Number(params.gamma ?? 0.9), 0.5, 0.98);
  const gaeLambda = clamp(Number(params.gaeLambda ?? 0.8), 0.0, 1.0);
  const wallBlocked = Boolean(params.wallBlocked ?? true);
  const valueIterSteps = clamp(Math.round(Number(params.valueIterSteps ?? 20)), 1, 25);
  const livingReward = clamp(Number(params.livingReward ?? -0.04), -0.2, 0.0);
  const actorLr = clamp(Number(params.actorLr ?? 0.08), 0.01, 0.3);
  const criticLr = clamp(Number(params.criticLr ?? 0.15), 0.02, 0.4);
  const useBaseline = Boolean(params.useBaseline ?? true);
  const lastParamsKey = `${view}|${gamma.toFixed(3)}|${gaeLambda.toFixed(3)}|${wallBlocked}|${valueIterSteps}|${livingReward}|${actorLr.toFixed(3)}|${criticLr.toFixed(3)}|${useBaseline}`;
  return {
    view,
    gamma,
    gaeLambda,
    wallBlocked,
    valueIterSteps,
    livingReward,
    actorLr,
    criticLr,
    useBaseline,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabR2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getGaePlotGeometry(left: SafeRect) {
  const lx = left.x + 14;
  const ly = left.y + 24;
  const lw = Math.max(40, left.w - 28);
  const lh = Math.max(30, left.h - 42);
  return { lx, ly, lw, lh };
}

const LabR2Inspector: React.FC<LabInspectorProps<LabR2Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "mdp", label: "MDP Grid" },
        { key: "gae", label: "GAE Curve" },
        { key: "ac", label: "Actor-Critic" }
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
    p.view !== "ac"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Discount Gamma: ${p.gamma.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.5,
            max: 0.98,
            step: 0.02,
            value: p.gamma,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("gamma", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "mdp"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Value Iteration Steps: ${p.valueIterSteps}`),
          React.createElement("input", {
            type: "range",
            min: 1,
            max: 25,
            step: 1,
            value: p.valueIterSteps,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("valueIterSteps", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      : p.view === "gae"
        ? React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `GAE Lambda: ${p.gaeLambda.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.0,
              step: 0.1,
              value: p.gaeLambda,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("gaeLambda", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        : React.createElement(
            "div",
            { style: { display: "flex", flexDirection: "column", gap: "8px" } },
            React.createElement(
              "div",
              null,
              React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Actor Step Size: ${p.actorLr.toFixed(2)}`),
              React.createElement("input", {
                type: "range",
                min: 0.01,
                max: 0.3,
                step: 0.01,
                value: p.actorLr,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("actorLr", parseFloat(e.target.value)),
                style: { width: "100%" }
              })
            ),
            React.createElement(
              "div",
              null,
              React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Critic Step Size: ${p.criticLr.toFixed(2)}`),
              React.createElement("input", {
                type: "range",
                min: 0.02,
                max: 0.4,
                step: 0.02,
                value: p.criticLr,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("criticLr", parseFloat(e.target.value)),
                style: { width: "100%" }
              })
            ),
            React.createElement(
              "div",
              { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
              React.createElement("span", { style: { color: PALETTE.sub } }, "TD Critic Baseline"),
              React.createElement("input", {
                type: "checkbox",
                checked: p.useBaseline,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("useBaseline", e.target.checked)
              })
            )
          ),
    p.view === "mdp"
      ? React.createElement(
          "div",
          { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
          React.createElement("span", { style: { color: PALETTE.sub } }, "Wall Obstacle Blocked"),
          React.createElement("input", {
            type: "checkbox",
            checked: p.wallBlocked,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("wallBlocked", e.target.checked)
          })
        )
      : null
  );
};

export const labR2MdpBellmanTdGae: LabDefinition<LabR2Sim> = {
  slug: "mdp-bellman-td-gae-actor-critic",
  code: "R.2",
  pillarId: "rl_sequential",
  title: "MDPs, Bellman Backup, TD(lambda), GAE & Actor-Critic",
  shortTitle: "MDPs, Bellman & GAE",
  subtitle: "Master Markov decision processes, Bellman optimality contractions, TD bootstrapping, Generalized Advantage Estimation, and actor-critic updates.",
  tags: ["ML Theory", "Robotics", "Foundational"],
  previewKind: "mdp-bellman",
  controlsSummary: "Switch between MDP gridworld, GAE variance spectrum, and Actor-Critic learning views; tune discount gamma, Bellman steps, GAE lambda, and critic baseline.",
  landmarkPapers: ["sutton2018rl", "schulman2016gae", "schulman2017ppo"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabR2Sim => toSimParams(params),
  resetSim: (sim: LabR2Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "mdp-short-horizon",
      label: "Short Horizon MDP",
      description: "Low discount factor gamma = 0.5 focusing value propagation strictly on immediate neighbors.",
      params: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "mdp-full-backup",
      label: "Full Bellman Backup",
      description: "High gamma = 0.92 with blocked maze corridor requiring long-horizon planning.",
      params: { view: "mdp", gamma: 0.92, wallBlocked: true, valueIterSteps: 20 }
    },
    {
      id: "gae-td0",
      label: "TD(0) Bootstrap",
      description: "Generalized Advantage Estimation with lambda = 0.0 yielding low variance but high bootstrap bias.",
      params: { view: "gae", gaeLambda: 0.0 }
    },
    {
      id: "gae-mc",
      label: "Monte Carlo Returns",
      description: "Generalized Advantage Estimation with lambda = 1.0 yielding unbiased returns but maximum variance.",
      params: { view: "gae", gaeLambda: 1.0 }
    },
    {
      id: "ac-baseline",
      label: "Actor-Critic Baseline",
      description: "Tabular softmax actor-critic with TD value baseline cutting policy gradient variance.",
      params: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: true }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "MDP Grid", value: "mdp" },
        { label: "GAE Curve", value: "gae" },
        { label: "Actor-Critic", value: "ac" }
      ]
    },
    {
      kind: "slider",
      key: "gamma",
      label: "Discount Gamma",
      min: 0.5,
      max: 0.98,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") !== "ac"
    },
    {
      kind: "slider",
      key: "valueIterSteps",
      label: "Value Iteration Steps",
      min: 1,
      max: 25,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") === "mdp"
    },
    {
      kind: "toggle",
      key: "wallBlocked",
      label: "Wall Obstacle",
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") === "mdp"
    },
    {
      kind: "slider",
      key: "gaeLambda",
      label: "GAE Lambda",
      min: 0.0,
      max: 1.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") === "gae"
    },
    {
      kind: "slider",
      key: "actorLr",
      label: "Actor Step Size",
      min: 0.01,
      max: 0.3,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") === "ac"
    },
    {
      kind: "slider",
      key: "criticLr",
      label: "Critic Step Size",
      min: 0.02,
      max: 0.4,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") === "ac"
    },
    {
      kind: "toggle",
      key: "useBaseline",
      label: "Critic Baseline",
      onLabel: "TD Baseline",
      offLabel: "No Baseline",
      visibleWhen: (p: LabParams) => String(p.view ?? "mdp") === "ac"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Markov Foundations",
      title: "Navigating a Slippery Warehouse Grid",
      body: "Imagine programming a warehouse robot to cross a slippery floor toward a charging dock while avoiding a high-voltage hazard pit. On the canvas right now, the left panel renders a $4 \\times 4$ gridworld with a green goal (+1.0), red hazard (-1.0), slate obstacle walls, state value estimates, and blue directional policy arrows, while the right panel charts the Bellman residual shrinking on a log scale. Formalized as an MDP $(S, A, P, R, \\gamma)$, Bellman optimality backups contract values to a unique fixed point.",
      callout: "Bellman backup operators contract the value space toward a unique fixed point.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-2",
      kicker: "Discounting",
      title: "The Role of Discount Factor Gamma",
      body: "The discount factor $\\gamma \\in [0, 1)$ ensures infinite-horizon return sums remain bounded and models temporal preference. Low $\\gamma$ forces myopic short-horizon policies, while $\\gamma$ near $1$ propagates value around walls from distant future rewards.",
      callout: "Discounting controls the effective planning horizon and convergence rate.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-3",
      kicker: "Temporal Difference",
      title: "TD(0) Bootstrapping vs Monte Carlo",
      body: "Monte Carlo methods average full empirical returns with high variance and zero bias. Temporal-difference learning updates estimates using successor bootstrapped values, trading slight initial bias for dramatically reduced variance. See related recursive estimators in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
      callout: "TD bootstrapping updates estimates based on other learned estimates.",
      presetPatch: { view: "gae", gaeLambda: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Advantage Estimation",
      title: "Generalized Advantage Estimation (GAE)",
      body: "Schulman et al. (2016) introduced Generalized Advantage Estimation $\\hat{A}_t^{\\text{GAE}(\\gamma, \\lambda)}$, which exponentially blends multi-step temporal difference residuals using parameter $\\lambda$ to smoothly balance bias and variance.",
      callout: "GAE unifies TD(0) and Monte Carlo returns into a single tunable spectrum.",
      presetPatch: { view: "gae", gaeLambda: 0.5 }
    },
    {
      id: "intro-5",
      kicker: "Policy Gradients",
      title: "Actor-Critic Architectures",
      body: "Modern actor-critic methods like PPO use a learned value critic baseline to compute the TD advantage $\\hat{A}_t$ and slash variance in policy gradient updates, linking value estimation to robotic control explored in [Lab 0.7](#lab=pid-lqr-mpc-mppi) and [Lab 0.12](#lab=diffphys-control-vs-ppo-rl).",
      callout: "Advantage subtraction centers policy gradients around expected baseline performance.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Value Iteration & Bellman Contraction",
      body: "In the MDP Gridworld view, the left panel displays a $4 \\times 4$ grid with a terminal goal state (+1.0, green), hazard (-1.0, red), and wall obstacle (slate). Value iteration repeatedly applies the Bellman backup operator. Starting from 2 backups, raise Value Iteration Steps to 12 or higher so the contraction residual drops below 0.05.",
      tryPrompt: "Raise Value Iteration Steps from 2 to 12 or higher in MDP view.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 2, wallBlocked: true },
      visibleControls: ["view", "valueIterSteps", "gamma", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Each synchronous Bellman optimality backup sweeps across all states and contracts the maximum value error by at most the discount factor $\\gamma$, steadily propagating goal rewards around the obstacle walls to a unique fixed point.",
      takeaway: "Value iteration converges to optimal state values through repeated Bellman backup contractions.",
      goal: {
        prompt: "Raise Value Iteration Steps to 12 or higher in MDP view.",
        check: (sim: LabR2Sim) => sim.view === "mdp" && sim.valueIterSteps >= 12,
        progressText: (sim: LabR2Sim) => `Iteration steps = ${sim.valueIterSteps} (target >= 12)`
      },
      formalization: {
        label: "Bellman Optimality Operator",
        formula: "T^* V(s) = \\max_a \\sum_{s'} P(s'|s,a)[R + \\gamma V(s')]",
        citations: ["sutton2018rl"]
      },
      microCheck: {
        question: "What is the primary effect of increasing value iteration steps toward convergence?",
        options: [
          "It increases the stochastic slip probability",
          "It contracts value estimates closer to the true Bellman fixed point",
          "It converts the MDP into a discounted Markov reward process",
          "It eliminates the discount factor gamma"
        ],
        correctIndex: 1,
        explanation: "Each Bellman backup step contracts the maximum error by factor $\\gamma$, converging to the optimal value function."
      }
    },
    {
      id: "step-2",
      title: "Discount Factor Horizon & Policy Extraction",
      body: "Greedy policy arrows extracted from optimal values guide the agent around walls toward the goal. Starting from low discount $\\gamma = 0.50$ where distant rewards fade quickly, raise Discount Gamma to 0.85 or higher so the optimal start value exceeds 0.15.",
      tryPrompt: "Raise Discount Gamma to 0.85 or higher to expand the planning horizon.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Horizon",
          title: "Myopic vs Far-Sighted Policies",
          body: "When the discount factor $\\gamma$ is small, rewards several steps away are exponentially attenuated, causing the agent to undervalue paths around obstacles. Raising $\\gamma$ expands the effective horizon $1 / (1 - \\gamma)$ so long-range goal signals propagate cleanly back to the start cell.",
          callout: "Watch policy arrows reorient toward the optimal path as gamma increases."
        }
      ],
      visibleControls: ["view", "gamma", "valueIterSteps", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Higher discount factors preserve the value of future rewards over multi-step trajectories, enabling the greedy policy to route around blocking walls and reach distant high-reward terminal states.",
      takeaway: "Discount factor gamma determines how far ahead an agent evaluates future consequences.",
      goal: {
        prompt: "Raise Discount Gamma to 0.85 or higher in MDP view.",
        check: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          return sim.view === "mdp" && sim.gamma >= 0.85 && res.optimalStartValue > 0.15;
        },
        progressText: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          return `Gamma = ${sim.gamma.toFixed(2)}, Start value = ${res.optimalStartValue.toFixed(3)} (target > 0.15)`;
        }
      },
      formalization: {
        label: "Discounted Return",
        formula: "G_t = \\sum_{k=0}^{\\infty} \\gamma^k R_{t+k+1}",
        citations: ["sutton2018rl"]
      },
      microCheck: {
        question: "How does setting discount $\\gamma$ close to $1.0$ affect value propagation across a maze?",
        options: [
          "It makes rewards from distant terminal states propagate effectively across the entire state space",
          "It causes all state values to collapse to zero immediately",
          "It turns every state into an absorbing goal state",
          "It removes all stochastic transition slip"
        ],
        correctIndex: 0,
        explanation: "Discount $\\gamma$ near $1.0$ minimizes attenuation of future rewards, allowing value signals to propagate across extended horizons."
      }
    },
    {
      id: "step-3",
      title: "GAE Lambda Bias-Variance Tradeoff",
      body: "Switch to the GAE Curve view. The left chart plots squared bias (orange), variance (blue), and mean squared error (purple) across $\\lambda \\in [0, 1]$. Move GAE Lambda from 0.0 into the interior valley between 0.4 and 0.7 to minimize estimation error.",
      tryPrompt: "Switch to GAE Curve view and set GAE Lambda between 0.4 and 0.7.",
      presetPatch: { view: "gae", gaeLambda: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "GAE",
          title: "Blending Multi-Step TD Residuals",
          body: "Generalized Advantage Estimation uses $\\lambda$ to exponentially weight $k$-step temporal-difference residuals. At $\\lambda = 0$, the estimator trusts the value critic completely (low variance, high bias); intermediate $\\lambda$ values blend multi-step rewards to strike an optimal bias-variance balance.",
          callout: "Observe the minimum of the purple MSE curve in the interior lambda range."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Intermediate $\\lambda$ values exponentially average multi-step temporal-difference errors, dampening the value-function bootstrap bias of pure one-step TD while avoiding the high cumulative reward variance of full Monte Carlo rollouts.",
      takeaway: "GAE lambda provides a continuous spectrum balancing estimator bias and variance.",
      goal: {
        prompt: "Switch to GAE Curve view and set GAE Lambda between 0.4 and 0.7.",
        check: (sim: LabR2Sim) => sim.view === "gae" && sim.gaeLambda >= 0.4 && sim.gaeLambda <= 0.7,
        progressText: (sim: LabR2Sim) => `Lambda = ${sim.gaeLambda.toFixed(1)} (target 0.4..0.7)`
      },
      formalization: {
        label: "Generalized Advantage Estimator",
        formula: "\\hat{A}_t^{\\text{GAE}(\\gamma, \\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma \\lambda)^l \\delta_{t+l}^{V}",
        citations: ["schulman2016gae"]
      },
      microCheck: {
        question: "What is the primary benefit of choosing an intermediate GAE $\\lambda$ around $0.5$?",
        options: [
          "It eliminates all estimation errors entirely",
          "It achieves a robust compromise between TD bootstrap bias and Monte Carlo variance",
          "It forces the policy gradient variance to zero",
          "It removes the need for a value function baseline"
        ],
        correctIndex: 1,
        explanation: "Intermediate $\\lambda$ blends multi-step returns to curtail both high TD bias and high Monte Carlo variance."
      }
    },
    {
      id: "step-4",
      title: "Monte Carlo Variance Explosion",
      body: "Slide GAE Lambda from 0.2 up to 0.9 or 1.0 in the GAE Curve view. Watch the blue variance curve and the right-panel Mean Sq Error bar surge as the estimator collapses into unsmoothed Monte Carlo returns.",
      tryPrompt: "Slide GAE Lambda to 0.9 or 1.0 to observe Monte Carlo variance dominance.",
      presetPatch: { view: "gae", gaeLambda: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Monte Carlo",
          title: "Unbiased Returns with Maximum Variance",
          body: "When $\\lambda = 1.0$, the telescoping sum of discounted TD residuals collapses identically to the full empirical return minus the current state value. This removes value-critic bias completely, but every noisy reward along the horizon adds variance directly into policy gradient updates.",
          callout: "Inspect the surging blue variance bar in the right panel."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "At $\\lambda \\ge 0.9$, the estimator sums long strings of noisy future rewards with minimal attenuation, eliminating critic bootstrap bias while allowing stochastic trajectory noise to dominate total mean squared error.",
      takeaway: "Setting lambda to 1.0 removes bootstrap bias but maximizes return variance.",
      goal: {
        prompt: "Slide GAE Lambda to 0.9 or 1.0 in GAE Curve view.",
        check: (sim: LabR2Sim) => sim.view === "gae" && sim.gaeLambda >= 0.9,
        progressText: (sim: LabR2Sim) => `Lambda = ${sim.gaeLambda.toFixed(1)} (target >= 0.9)`
      },
      formalization: {
        label: "Monte Carlo Limit of GAE",
        formula: "\\hat{A}_t^{\\text{GAE}(\\gamma, 1.0)} = G_t - V(s_t)",
        citations: ["schulman2016gae", "schulman2017ppo"]
      },
      microCheck: {
        question: "What drawback occurs when GAE $\\lambda$ is set to $1.0$ (Monte Carlo limit)?",
        options: [
          "Bootstrapping bias increases exponentially",
          "Sample variance and gradient estimation noise reach their maximum",
          "Value function approximations are no longer required",
          "Discount factor gamma becomes 1.0"
        ],
        correctIndex: 1,
        explanation: "Setting $\\lambda = 1.0$ retains full trajectory reward stochasticity, maximizing estimator variance."
      }
    },
    {
      id: "step-5",
      title: "Actor-Critic TD Advantage Baseline",
      body: "Switch to the Actor-Critic view, where a 4-state softmax actor learns alongside a TD value critic over 120 episodes. Currently the Critic Baseline is turned off (dashed reference shows baseline performance). Enable Critic Baseline to cut TD advantage error and gradient variance while sharpening policy confidence.",
      tryPrompt: "Switch to Actor-Critic view and enable the TD Critic Baseline.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: false },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Actor-Critic",
          title: "Variance Reduction via Learned Baselines",
          body: "In REINFORCE without a baseline, every positive return reinforces the chosen action even when it performed worse than average. Subtracting a learned state-value baseline $V(s_t)$ centers updates around the TD advantage $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$, cutting policy gradient variance without biasing the expected gradient.",
          callout: "Toggle the TD Critic Baseline and compare learning curves and variance bars."
        }
      ],
      visibleControls: ["view", "useBaseline", "actorLr", "criticLr"],
      visibleLayers: ["ac-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Subtracting the learned TD value baseline centers policy updates around the advantage residual $\\delta_t$ instead of raw cumulative returns, slashing policy gradient variance and letting the softmax actor sharpen cleanly onto optimal actions.",
      takeaway: "TD critic baselines drastically reduce policy gradient variance in actor-critic training.",
      goal: {
        prompt: "Enable Critic Baseline in Actor-Critic view.",
        check: (sim: LabR2Sim) => sim.view === "ac" && sim.useBaseline === true,
        progressText: (sim: LabR2Sim) => `View: ${sim.view === "ac" ? "Actor-Critic" : sim.view}, Baseline: ${sim.useBaseline ? "On" : "Off"}`
      },
      formalization: {
        label: "TD Advantage Actor-Critic Update",
        formula: "\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t), \\quad \\theta \\leftarrow \\theta + \\alpha_\\theta \\delta_t \\nabla_\\theta \\log \\pi_\\theta(a_t|s_t)",
        citations: ["sutton2018rl", "schulman2016gae"]
      },
      microCheck: {
        question: "Why does subtracting a state-dependent value baseline $V(s_t)$ preserve an unbiased policy gradient?",
        options: [
          "Because the expected score function gradient weighted by any state-only function equals zero",
          "Because it forces the critic learning rate to zero",
          "Because it converts stochastic policies into deterministic tables",
          "Because it replaces all environment rewards with constants"
        ],
        correctIndex: 0,
        explanation: "Since $\\sum_a \\nabla_\\theta \\pi_\\theta(a|s) b(s) = b(s) \\nabla_\\theta 1 = 0$, a state-only baseline reduces variance with zero bias."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Bellman Contraction",
      kicker: "Theory",
      question: "Why does the Bellman optimality operator guarantee convergence to a unique optimal value function?",
      options: [
        "Because it is a contraction mapping in the supremum norm with modulus gamma",
        "Because state transition probabilities always sum to zero",
        "Because value iteration requires exactly one step per state",
        "Because rewards are constrained to be positive"
      ],
      correctIndex: 0,
      hint: "Think about the Banach fixed-point theorem and discount factor $\\gamma$.",
      explanation: "The Bellman backup operator is a $\\gamma$-contraction in infinity-norm, guaranteeing unique fixed-point convergence."
    },
    {
      id: "quiz-2",
      title: "Discount Factor Role",
      kicker: "Horizon",
      question: "What mathematical purpose does the discount factor $\\gamma$ serve in infinite-horizon MDPs?",
      options: [
        "It normalizes action probabilities to sum to one",
        "It prevents stochastic slip in gridworld transitions",
        "It ensures return sums remain bounded and models temporal preference for near-term rewards",
        "It converts value iteration into policy gradient updates"
      ],
      correctIndex: 2,
      hint: "Consider geometric series convergence for infinite reward sequences.",
      explanation: "Discount $\\gamma$ guarantees convergence of infinite geometric series and weights immediate rewards over distant ones."
    },
    {
      id: "quiz-3",
      title: "Stochastic Slip Shielding",
      kicker: "Dynamics",
      question: "How do stochastic transition dynamics (e.g., 0.8 intended, 0.1 perpendicular) affect optimal value iteration?",
      options: [
        "They make deterministic planning completely impossible",
        "They require expected value backups over successor states, smoothing value gradients around obstacles",
        "They eliminate the need for discount factors",
        "They restrict the agent to linear trajectories"
      ],
      correctIndex: 1,
      hint: "Bellman backups average over all possible successor states weighted by transition probabilities.",
      explanation: "Stochastic transitions require expectation over next states, yielding smoother, hazard-aware value surfaces."
    },
    {
      id: "quiz-4",
      title: "TD vs Monte Carlo",
      kicker: "Estimators",
      question: "How does TD(0) bootstrapping differ fundamentally from Monte Carlo return estimation?",
      options: [
        "TD(0) is unbiased but has infinite variance",
        "TD(0) requires complete trajectories before any update",
        "Monte Carlo estimates never depend on actual trajectory rewards",
        "TD(0) updates estimates using successor value approximations, trading initial bias for lower variance"
      ],
      correctIndex: 3,
      hint: "Bootstrapping relies on current estimates of future states.",
      explanation: "TD bootstrapping relies on current value estimates, reducing variance at the cost of bootstrap bias."
    },
    {
      id: "quiz-5",
      title: "GAE Exponential Weighting",
      kicker: "Advantage",
      question: "How does GAE parameter $\\lambda$ control the multi-step advantage sum?",
      options: [
        "It scales the learning rate of the actor network directly",
        "It acts as an exponential decay weighting factor on multi-step TD residuals",
        "It determines the probability of stochastic environment slip",
        "It sets the maximum episode horizon length"
      ],
      correctIndex: 1,
      hint: "Examine the term $(\\gamma \\lambda)^l$ in the GAE formula.",
      explanation: "Parameter $\\lambda$ weights multi-step TD errors exponentially, smoothly interpolating between TD(0) and Monte Carlo."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Markov Decision Processes & Bellman Equations",
      category: "theory",
      markdown: "Sutton and Barto (2018) establish the foundational framework for reinforcement learning, detailing Bellman equations, dynamic programming, temporal-difference learning, and actor-critic methods.",
      formula: "V^*(s) = \\max_a \\sum_{s'} P(s'|s,a) [R(s,a,s') + \\gamma V^*(s')]",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-2",
      title: "High-Dimensional Continuous Control with GAE",
      category: "architecture",
      markdown: "Schulman et al. (2016) introduced Generalized Advantage Estimation to tame variance in actor-critic policy gradient algorithms across continuous robotic control tasks.",
      formula: "\\hat{A}_t^{\\text{GAE}} = \\sum_{l=0}^{\\infty} (\\gamma \\lambda)^l \\delta_{t+l}^V",
      citations: ["schulman2016gae"]
    },
    {
      id: "dd-3",
      title: "Proximal Policy Optimization Architectures",
      category: "systems",
      markdown: "Schulman et al. (2017) combined clipped surrogate objectives with GAE advantage estimates to stabilize large-scale policy optimization in complex simulated environments.",
      formula: "L^{\\text{CLIP}}(\\theta) = \\hat{\\mathbb{E}}_t [ \\min(r_t(\\theta)\\hat{A}_t, \\text{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat{A}_t) ]",
      citations: ["schulman2017ppo"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabR2Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    if (state.sim.view === "gae") {
      // Align handle horizontally with the active lambda marker line inside left panel
      const headerEst = panels.left.h < 148 ? 22 : panels.left.w < 460 ? 32 : 36;
      const innerLeft: SafeRect = {
        x: panels.left.x + 10,
        y: panels.left.y + headerEst,
        w: Math.max(40, panels.left.w - 20),
        h: Math.max(40, panels.left.h - headerEst - 10),
        cx: panels.left.x + panels.left.w * 0.5,
        cy: panels.left.y + panels.left.h * 0.5,
        fullW: panels.left.w,
        fullH: panels.left.h
      };
      const { lx, ly, lw, lh } = getGaePlotGeometry(innerLeft);
      const hy = lh < 55 ? ly + lh * 0.35 : ly + lh - 12;
      return [
        {
          id: "sim-handle",
          x: clamp(lx + state.sim.gaeLambda * lw, lx + 8, lx + lw - 8),
          y: clamp(hy, ly + 8, ly + lh - 6),
          radius: 11,
          label: `lambda: ${state.sim.gaeLambda.toFixed(2)}`
        }
      ];
    }
    return [
      {
        id: "sim-handle",
        x: clamp(panels.left.x + panels.left.w - 42, panels.left.x + 28, panels.left.x + panels.left.w - 18),
        y: clamp(panels.left.y + panels.left.h - 14, panels.left.y + 32, panels.left.y + panels.left.h - 12),
        radius: 11,
        label:
          state.sim.view === "mdp"
            ? `gamma: ${state.sim.gamma.toFixed(2)}`
            : `actor lr: ${state.sim.actorLr.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR2Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "mdp") {
        const nextGamma = Number(clamp(sim.gamma + pointer.dx * 0.003, 0.5, 0.98).toFixed(3));
        sim.gamma = nextGamma;
        pointer.setParam?.("gamma", Number(nextGamma.toFixed(2)));
      } else if (sim.view === "gae") {
        const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
        const headerEst = panels.left.h < 148 ? 22 : panels.left.w < 460 ? 32 : 36;
        const innerLeft: SafeRect = {
          x: panels.left.x + 10,
          y: panels.left.y + headerEst,
          w: Math.max(40, panels.left.w - 20),
          h: Math.max(40, panels.left.h - headerEst - 10),
          cx: panels.left.x + panels.left.w * 0.5,
          cy: panels.left.y + panels.left.h * 0.5,
          fullW: panels.left.w,
          fullH: panels.left.h
        };
        const { lx, lw } = getGaePlotGeometry(innerLeft);
        const nextLambda = Number(clamp((pointer.x - lx) / Math.max(20, lw), 0.0, 1.0).toFixed(2));
        sim.gaeLambda = nextLambda;
        pointer.setParam?.("gaeLambda", Number(nextLambda.toFixed(1)));
      } else {
        const nextActorLr = Number(clamp(sim.actorLr + pointer.dx * 0.0015, 0.01, 0.3).toFixed(3));
        sim.actorLr = nextActorLr;
        pointer.setParam?.("actorLr", Number(nextActorLr.toFixed(2)));
      }
      sim.lastParamsKey = `${sim.view}|${sim.gamma.toFixed(3)}|${sim.gaeLambda.toFixed(3)}|${sim.wallBlocked}|${sim.valueIterSteps}|${sim.livingReward}|${sim.actorLr.toFixed(3)}|${sim.criticLr.toFixed(3)}|${sim.useBaseline}`;
    }
  },

  getHud: (sim: LabR2Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "ac") {
      const acRes = computeTabularActorCritic({
        actorLr: sim.actorLr,
        criticLr: sim.criticLr,
        useBaseline: sim.useBaseline,
        episodes: 120
      });
      const tailVar =
        acRes.episodeTrace.slice(-20).reduce((a, pt) => a + pt.gradVarianceProxy, 0) /
        Math.max(1, Math.min(20, acRes.episodeTrace.length));
      return [
        { label: "Critic Baseline", value: sim.useBaseline ? "TD On" : "Off", tone: sim.useBaseline ? "green" : "orange" },
        { label: "Final Return", value: acRes.finalReturn.toFixed(2), tone: "blue" },
        { label: "Policy Entropy", value: acRes.finalEntropy.toFixed(2), tone: "purple" },
        { label: "Grad Var Proxy", value: tailVar.toFixed(2), tone: "ink" }
      ];
    }

    const res = computeMdpBellmanAndGae({
      gamma: sim.gamma,
      gaeLambda: sim.gaeLambda,
      wallBlocked: sim.wallBlocked,
      valueIterSteps: sim.valueIterSteps,
      livingReward: sim.livingReward
    });

    if (sim.view === "mdp") {
      return [
        { label: "Discount Gamma", value: sim.gamma.toFixed(2), tone: "blue" },
        { label: "Start Value", value: res.optimalStartValue.toFixed(3), tone: "green" },
        { label: "Residual", value: (res.contractionResiduals[res.contractionResiduals.length - 1] ?? 0).toFixed(4), tone: "purple" },
        { label: "Iter Steps", value: String(sim.valueIterSteps), tone: "ink" }
      ];
    } else {
      return [
        { label: "GAE Lambda", value: sim.gaeLambda.toFixed(2), tone: "blue" },
        { label: "GAE Bias Sq", value: res.gaeBiasSq.toFixed(3), tone: "orange" },
        { label: "GAE Variance", value: res.gaeVariance.toFixed(3), tone: "purple" },
        { label: "GAE MSE", value: res.gaeMse.toFixed(3), tone: "green" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabR2Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    if (sim.view === "mdp") {
      const mdpRes = computeMdpBellmanAndGae({
        gamma: sim.gamma,
        gaeLambda: sim.gaeLambda,
        wallBlocked: sim.wallBlocked,
        valueIterSteps: sim.valueIterSteps,
        livingReward: sim.livingReward
      });

      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "MDP Gridworld & Policy", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Bellman Contraction Residuals", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: 4x4 Gridworld bounded cleanly inside left inner rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const rows = 4;
      const cols = 4;
      const topPad = isCompact ? 2 : 8;
      const botPad = isCompact ? 2 : 20;
      const maxGridSide = Math.max(48, Math.min(left.w - 12, left.h - topPad - botPad));
      const cellS = Math.max(12, Math.floor(maxGridSide / cols));
      const gridX = left.x + Math.round((left.w - cellS * cols) * 0.5);
      const gridY = left.y + topPad + Math.round((left.h - topPad - botPad - cellS * rows) * 0.5);

      const valFontPx = Math.max(7, Math.floor(cellS * 0.24));
      const dxs = [0, 1, 0, -1];
      const dys = [-1, 0, 1, 0];

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const x = gridX + c * cellS;
          const y = gridY + r * cellS;
          const val = mdpRes.values[r][c];

          let fill: string = PALETTE.soft;
          if (mdpRes.isGoal[r][c]) fill = "rgba(16, 185, 129, 0.25)";
          else if (mdpRes.isHazard[r][c]) fill = "rgba(239, 68, 68, 0.25)";
          else if (mdpRes.isWall[r][c]) fill = PALETTE.ink;
          else {
            const t = clamp((val + 0.5) / 1.5, 0, 1);
            fill = `rgba(59, 130, 246, ${0.1 + t * 0.45})`;
          }

          ctx.fillStyle = fill;
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 1;
          ctx.fillRect(x, y, cellS, cellS);
          ctx.strokeRect(x, y, cellS, cellS);

          if (!mdpRes.isWall[r][c]) {
            ctx.fillStyle = PALETTE.ink;
            ctx.font = `600 ${valFontPx}px sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            const valLabel = cellS < 22 ? val.toFixed(1) : val.toFixed(2);
            ctx.fillText(valLabel, x + cellS * 0.5, y + cellS * 0.30);

            // Crisp directional arrowhead policy vector: 0=Up, 1=Right, 2=Down, 3=Left
            const act = mdpRes.greedyPolicy[r][c];
            if (!mdpRes.isGoal[r][c] && !mdpRes.isHazard[r][c] && act >= 0 && act <= 3) {
              const ax = x + cellS * 0.5;
              const ay = y + cellS * 0.70;
              if (cellS >= 30) {
                ctx.strokeStyle = "rgba(42, 120, 214, 0.32)";
                ctx.lineWidth = 1.2;
                ctx.beginPath();
                ctx.arc(ax, ay, cellS * 0.19, 0, Math.PI * 2);
                ctx.stroke();
              }
              const halfSpan = Math.max(4.5, cellS * 0.15);
              const x1 = ax - dxs[act] * halfSpan * 0.65;
              const y1 = ay - dys[act] * halfSpan * 0.65;
              const x2 = ax + dxs[act] * halfSpan * 0.85;
              const y2 = ay + dys[act] * halfSpan * 0.85;
              drawArrow(ctx, x1, y1, x2, y2, {
                color: PALETTE.blue,
                lineWidth: cellS < 30 ? 1.4 : 1.9,
                headLen: Math.max(3.8, cellS * 0.14)
              });
            }
          }
        }
      }
      ctx.restore();

      // Right panel: Contraction residual curve bounded inside right inner rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const ry = right.y + (isRightCompact ? 18 : 24);
      const rw = Math.max(40, right.w - 24);
      const rh = Math.max(24, right.h - (isRightCompact ? 26 : 36));

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText("Bellman Residual (log10)", rx, ry - 5);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rx, ry, rw, rh);

      const residuals = mdpRes.contractionResiduals;
      if (residuals.length > 0) {
        const logMin = -5;
        const logMax = 0.2;
        ctx.save();
        ctx.beginPath();
        ctx.rect(rx, ry, rw, rh);
        ctx.clip();

        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < residuals.length; i++) {
          const px = rx + (i / Math.max(1, residuals.length - 1)) * rw;
          const logVal = Math.log10(Math.max(1e-5, residuals[i]));
          const valNorm = clamp((logVal - logMin) / (logMax - logMin), 0, 1);
          const py = ry + rh - valNorm * (rh - 10) - 5;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }
      ctx.restore();
    } else if (sim.view === "gae") {
      const mdpRes = computeMdpBellmanAndGae({
        gamma: sim.gamma,
        gaeLambda: sim.gaeLambda,
        wallBlocked: sim.wallBlocked,
        valueIterSteps: sim.valueIterSteps,
        livingReward: sim.livingReward
      });

      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "GAE Bias-Variance Spectrum", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Active GAE Metrics", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: GAE lambda curve chart strictly inside left inner rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { lx, ly, lw, lh } = getGaePlotGeometry(left);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 9.5px sans-serif" : "600 10.5px sans-serif";
      ctx.fillText(isCompact ? "Bias(O) Var(B) MSE(P)" : "BiasSq (Orange) | Var (Blue) | MSE (Purple)", lx, ly - 7);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, lh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(lx, ly, lw, lh);

      const pts = mdpRes.lambdaCurve;
      if (pts.length > 0) {
        const maxVal = Math.max(0.2, ...pts.map((p) => Math.max(p.biasSq, p.variance, p.mse)));

        ctx.save();
        ctx.beginPath();
        ctx.rect(lx, ly, lw, lh);
        ctx.clip();

        const drawCurve = (accessor: (p: typeof pts[0]) => number, color: string) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          for (let i = 0; i < pts.length; i++) {
            const px = lx + (pts[i].lambda / 1.0) * lw;
            const valNorm = clamp(accessor(pts[i]) / maxVal, 0, 1);
            const py = ly + lh - valNorm * (lh - 10) - 5;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        };

        drawCurve((p) => p.biasSq, PALETTE.orange);
        drawCurve((p) => p.variance, PALETTE.blue);
        drawCurve((p) => p.mse, PALETTE.purple);

        const activeX = lx + (sim.gaeLambda / 1.0) * lw;
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(activeX, ly);
        ctx.lineTo(activeX, ly + lh);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();
      }
      ctx.restore();

      // Right panel: 3 horizontal comparison bars strictly bounded inside right inner rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const availH = Math.max(40, right.h - 8);
      const titleH = isRightCompact ? 16 : 22;
      const slotH = clamp(Math.floor((availH - titleH) / 3), 18, 38);
      const barH = clamp(Math.floor(slotH * 0.36), 5, 12);

      let ry = right.y + (isRightCompact ? 12 : 16);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(`Metrics at Lambda = ${sim.gaeLambda.toFixed(1)}`, rx, ry);
      ry += titleH - 4;

      const metricsData = [
        { label: "Squared Bias", val: mdpRes.gaeBiasSq, max: 0.5, color: PALETTE.orange },
        { label: "Variance", val: mdpRes.gaeVariance, max: 0.5, color: PALETTE.blue },
        { label: "Mean Sq Error", val: mdpRes.gaeMse, max: 0.5, color: PALETTE.purple }
      ];

      for (const m of metricsData) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.4));
        const barY = labelY + 3;
        const barW = Math.max(3, Math.min(rw, (m.val / m.max) * rw));

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(m.val.toFixed(3), rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = m.color;
        ctx.fillRect(rx, barY, barW, barH);

        ry += slotH;
      }
      ctx.restore();
    } else {
      // Actor-Critic View powered by computeTabularActorCritic
      const acActive = computeTabularActorCritic({
        actorLr: sim.actorLr,
        criticLr: sim.criticLr,
        useBaseline: sim.useBaseline,
        episodes: 120
      });
      const acCompare = computeTabularActorCritic({
        actorLr: sim.actorLr,
        criticLr: sim.criticLr,
        useBaseline: !sim.useBaseline,
        episodes: 120
      });

      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Actor-Critic Episode Returns", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "TD-Critic Advantage & Policy", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: Episode return & entropy learning curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const lx = left.x + 14;
      const ly = left.y + 22;
      const lw = Math.max(40, left.w - 28);
      const lh = Math.max(30, left.h - 38);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 9px sans-serif" : "600 10.5px sans-serif";
      ctx.fillText(
        sim.useBaseline ? "Active: TD Baseline (Blue) vs No Base (Dash)" : "Active: No Baseline (Blue) vs TD Base (Dash)",
        lx,
        ly - 6
      );

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, lh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(lx, ly, lw, lh);

      const traceA = acActive.episodeTrace;
      const traceB = acCompare.episodeTrace;
      let minR = Infinity;
      let maxR = -Infinity;
      for (const pt of traceA) {
        minR = Math.min(minR, pt.avgReturn);
        maxR = Math.max(maxR, pt.avgReturn);
      }
      for (const pt of traceB) {
        minR = Math.min(minR, pt.avgReturn);
        maxR = Math.max(maxR, pt.avgReturn);
      }
      const spanR = Math.max(0.5, maxR - minR);

      ctx.save();
      ctx.beginPath();
      ctx.rect(lx, ly, lw, lh);
      ctx.clip();

      const plotReturn = (trace: typeof traceA, color: string, dashed: boolean) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 1.5 : 2.2;
        if (dashed) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = 0; i < trace.length; i++) {
          const px = lx + (i / Math.max(1, trace.length - 1)) * lw;
          const py = ly + lh - ((trace[i].avgReturn - minR) / spanR) * (lh - 12) - 6;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };

      plotReturn(traceB, PALETTE.orange, true);
      plotReturn(traceA, PALETTE.blue, false);

      // Policy entropy overlay (normalized by ln(3) ~ 1.0986) in purple
      const maxEnt = Math.log(3);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < traceA.length; i++) {
        const px = lx + (i / Math.max(1, traceA.length - 1)) * lw;
        const entNorm = clamp(traceA[i].policyEntropy / maxEnt, 0, 1);
        const py = ly + lh - entNorm * (lh - 12) - 6;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Episodes 1..120 (Purple = Entropy)", lx, left.y + left.h - 4);
      ctx.restore();

      // Right panel: Policy sharpness, TD error, and gradient variance bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const availH = Math.max(40, right.h - 8);
      const titleH = isRightCompact ? 16 : 22;
      const slotH = clamp(Math.floor((availH - titleH) / 3), 18, 38);
      const barH = clamp(Math.floor(slotH * 0.36), 5, 12);

      let ry = right.y + (isRightCompact ? 12 : 16);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(sim.useBaseline ? "TD Baseline Active" : "No Critic Baseline", rx, ry);
      ry += titleH - 4;

      const tailVar =
        acActive.episodeTrace.slice(-20).reduce((a, pt) => a + pt.gradVarianceProxy, 0) /
        Math.max(1, Math.min(20, acActive.episodeTrace.length));
      const compTailVar =
        acCompare.episodeTrace.slice(-20).reduce((a, pt) => a + pt.gradVarianceProxy, 0) /
        Math.max(1, Math.min(20, acCompare.episodeTrace.length));
      const policySharpness = clamp(1 - acActive.finalEntropy / Math.log(3), 0, 1);

      const acBars = [
        {
          label: "Policy Confidence",
          valText: `${(policySharpness * 100).toFixed(0)}%`,
          frac: policySharpness,
          color: PALETTE.green
        },
        {
          label: "TD Advantage |Err|",
          valText: acActive.finalTdError.toFixed(2),
          frac: clamp(acActive.finalTdError / Math.max(1.5, acActive.finalTdError, acCompare.finalTdError), 0, 1),
          color: PALETTE.orange
        },
        {
          label: "Grad Variance Proxy",
          valText: tailVar.toFixed(2),
          frac: clamp(tailVar / Math.max(0.5, tailVar, compTailVar), 0, 1),
          color: PALETTE.purple
        }
      ];

      for (const b of acBars) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.4));
        const barY = labelY + 3;
        const bw = Math.max(3, Math.min(rw, b.frac * rw));

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(b.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(b.valText, rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = b.color;
        ctx.fillRect(rx, barY, bw, barH);

        ry += slotH;
      }
      ctx.restore();
    }

    const handles = labR2MdpBellmanTdGae.getHandles
      ? labR2MdpBellmanTdGae.getHandles(safe, state)
      : [];
    const gaeCompactLabel = sim.view === "gae" && panels.left.h < 130;
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        labelOffsetY: gaeCompactLabel ? 18 : undefined,
        bounds: panels.left
      });
    }
  },

  Inspector: LabR2Inspector
};
