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
  const yAxisW = left.w < 260 ? 24 : 30;
  const lx = left.x + yAxisW;
  const ly = left.y + 24;
  const lw = Math.max(40, left.w - yAxisW - 12);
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
      body: "A robot crosses a `4x4` slippery warehouse floor toward a green goal (`+1.0`), avoiding a red hazard (`-1.0`) and dark slate walls. This **MDP** tuple $(S, A, P, R, \\gamma)$ pairs cells $S$ and moves $A$ with slippery transitions $P(s' \\mid s, a)$ (`0.8` intended, `0.1` left, `0.1` right). Moves earn living reward $R = -0.04$, while $\\gamma \\in [0, 1)$ discounts future payoffs. Each cell displays **state value** $V(s)$ and its best blue arrow, solved by **Value Iteration** applying synchronous **Bellman optimality backups** that contract the log10 residual on the right.",
      callout: "Every Bellman backup shrinks the worst-case value error across the grid by at most factor gamma.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-2",
      kicker: "Discounting",
      title: "The Role of Discount Factor Gamma",
      body: "Without discounting, infinite reward sums can diverge, making policies impossible to compare. The discount factor $\\gamma \\in [0, 1)$ keeps geometric sums bounded and weighs near-term rewards more heavily. It sets an **effective planning horizon** of roughly $1/(1-\\gamma)$ steps. At $\\gamma = 0.50$, the horizon is only `2` steps, so the start value sits at `-0.064`. Raising $\\gamma$ to `0.85` extends it to nearly `7` steps, lifting the start value to `0.160` around the slate walls.",
      callout: "Discount gamma controls both geometric convergence and how many steps ahead the robot cares about.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-3",
      kicker: "Temporal Difference",
      title: "TD(0) Bootstrapping vs Monte Carlo",
      body: "Without knowing $P(s' \\mid s, a)$, robots estimate values from noisy trial episodes. **Monte Carlo** ($\\lambda = 1$) averages full returns after an episode ends, giving zero bias but huge variance. **TD(0)** ($\\lambda = 0$) updates after one step using the **TD residual** $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$. By **bootstrapping** off its critic guess $V(s_{t+1})$, TD(0) slashes variance at the cost of initial bias, echoing recursive estimators in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
      callout: "TD bootstrapping updates a value guess from a successor guess to trade small bias for low variance.",
      presetPatch: { view: "gae", gaeLambda: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Advantage Estimation",
      title: "Generalized Advantage Estimation (GAE)",
      body: "**Generalized Advantage Estimation (GAE)** unifies TD(0) and Monte Carlo via $\\lambda \\in [0, 1]$: $\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma\\lambda)^l \\delta_{t+l}$. Advantage $\\hat{A}_t$ measures how much better an action did than average, weighted by $(\\gamma\\lambda)^l$. Setting $\\lambda = 0$ recovers low-variance TD(0). Setting $\\lambda = 1$ yields unbiased Monte Carlo (`Variance = 0.853`). Values in `0.4` to `0.7` blend multi-step residuals inside the low-MSE basin.",
      callout: "Parameter lambda smoothly dials from TD(0) bootstrapping up to full Monte Carlo returns.",
      presetPatch: { view: "gae", gaeLambda: 0.5 }
    },
    {
      id: "intro-5",
      kicker: "Policy Gradients",
      title: "Actor-Critic Architectures",
      body: "Modern methods like **Proximal Policy Optimization (PPO)** pair an **Actor** softmax policy $\\pi_\\theta(a \\mid s)$ with a **Critic** baseline $V(s)$. Weighting policy updates by raw positive returns reinforces even below-average actions and amplifies noise. Subtracting $V(s_t)$ centers every step on the **TD advantage** $\\delta_t$, cutting gradient variance without biasing expected updates. This links value learning directly to control in [Lab 0.7](#lab=pid-lqr-mpc-mppi) and [Lab 0.12](#lab=diffphys-control-vs-ppo-rl).",
      callout: "Pairing a softmax actor with a value critic centers updates on unexpected upside rather than raw return.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Value Iteration & Bellman Contraction",
      body: "How does a robot propagate a reward at the far corner backward through a slippery maze? Right now Value Iteration has completed only `2` synchronous sweeps, leaving most cells near zero, the start value at `-0.076`, and the purple log10 **Bellman residual** high at `0.5630`. Each sweep replaces every non-terminal cell with the best expected next-step payoff plus $\\gamma V(s')$, matching the **Bellman optimality backup** over the `0.8 / 0.1 / 0.1` slip probabilities. Raise Value Iteration Steps from `2` to `12` or higher to watch the residual drop below `0.05` (reaching `0.0045` at `12` sweeps) as the start value settles near `0.275`.",
      tryPrompt: "Raise Value Iteration Steps from 2 to 12 or higher in MDP view.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 2, wallBlocked: true },
      visibleControls: ["view", "valueIterSteps", "gamma", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Because the Bellman optimality backup obeys a supremum-norm contraction (Banach fixed-point theorem) with modulus $\\gamma$, every full sweep shrinks the worst-case gap to the true optimal table $V^*$ by at least factor `0.9`. Repeating sweeps feeds the `+1.0` goal payoff steadily around the slate obstacles until updates vanish.",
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
      body: "Even with `20` converged sweeps, a short-sighted robot can still ignore distant goals. Currently Discount Gamma sits at `0.50`, giving an effective planning horizon of only `1 / (1 - 0.50) = 2` steps, so the `+1.0` dock payoff vanishes before reaching the bottom-left start cell (`-0.064`). Once optimal values settle, the greedy policy simply picks the blue arrow with the largest expected backup in every cell. Raise Discount Gamma to `0.85` or higher (roughly a `7`-step horizon) so long-range goal value propagates around the slate walls and pushes the start value above `0.15`.",
      tryPrompt: "Raise Discount Gamma to 0.85 or higher to expand the planning horizon.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Horizon",
          title: "Myopic vs Far-Sighted Policies",
          body: "In a multi-step corridor with a `-0.04` living penalty per move, a reward six steps away gets multiplied by $\\gamma^6$. At $\\gamma = 0.50$, that factor is under `0.02`, so the living penalty overwhelms the distant goal and the robot behaves **myopically**, caring only about avoiding immediate hazards. Raising $\\gamma$ expands the **effective planning horizon** $1 / (1 - \\gamma)$, letting distant payoffs survive the detour around the dark slate walls. Note the tradeoff too: as $\\gamma$ approaches `1`, each backup contracts slightly slower because the contraction modulus is $\\gamma$ itself.",
          callout: "Raise Discount Gamma to lengthen the planning horizon and watch start value turn positive."
        }
      ],
      visibleControls: ["view", "gamma", "valueIterSteps", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Increasing $\\gamma$ reduces the geometric decay applied to multi-step returns, letting the `+1.0` dock reward remain stronger than the `-0.04` living penalty across the detour around the blocked column. Greedy action selection then tracks that rising gradient cleanly back to the start cell.",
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
      body: "Policy gradients need accurate advantages, yet critic errors add bias while noisy rewards add variance. Switch View Mode to GAE Curve to inspect `40` trajectories (`H = 8` steps). Orange plots **Squared Bias**, blue plots **Variance**, and purple plots **Mean Sq Error** (`MSE`). Starting at $\\lambda = 0.0$ (`Bias Sq = 0.037`, `Variance = 0.198`), drag GAE Lambda into `0.4` to `0.7` to see bias decline while MSE stays low before variance spikes.",
      tryPrompt: "Switch to GAE Curve view and set GAE Lambda between 0.4 and 0.7.",
      presetPatch: { view: "gae", gaeLambda: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "GAE",
          title: "Blending Multi-Step TD Residuals",
          body: "Why not stick with $\\lambda = 0$ forever? Whenever the learned critic $V(s)$ is slightly wrong on the next state, one-step TD(0) inherits that error directly as **bootstrap bias** (`0.037` to `0.044` squared bias near the left edge here). Adding higher $\\lambda$ lets GAE weight two-step, three-step, and deeper **TD residuals** $\\delta_{t+l} = r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l})$ by $(\\gamma \\lambda)^l$, averaging out local critic glitches. In return, extra future rewards inject more stochastic noise into the estimate, pulling the blue variance curve upward smoothly toward the right edge.",
          callout: "Switch to GAE Curve and explore the gentle interior basin from lambda 0.4 to 0.7."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Intermediate $\\lambda$ geometrically blends consecutive TD errors so real observed rewards cancel out part of the imperfect critic's bias (`0.042` at `0.4` down to `0.017` at `0.7`). Because distant noisy rewards still shrink by $(\\gamma \\lambda)^l$, total variance stays controlled (`0.205` to `0.281`) compared with the right-edge spike.",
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
      body: "What happens if you try to eliminate critic bias completely by pushing $\\lambda$ all the way up? Starting at `0.2` in the GAE Curve view (`Bias Sq = 0.043`, `Variance = 0.195`, `MSE = 0.238`), move GAE Lambda to `0.9` or `1.0`. Watch the orange squared bias bar collapse to `0.001` at `0.9` and `0.000` at `1.0` as the estimator becomes unbiased. Simultaneously, the blue variance bar and purple `Mean Sq Error` bar explode upward (`0.522` at `0.9` and `0.853` at `1.0`), proving why raw Monte Carlo makes noisy gradient learning brittle.",
      tryPrompt: "Slide GAE Lambda to 0.9 or 1.0 to observe Monte Carlo variance dominance.",
      presetPatch: { view: "gae", gaeLambda: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Monte Carlo",
          title: "Unbiased Returns with Maximum Variance",
          body: "Setting $\\lambda = 1.0$ turns the GAE sum into a clean telescoping series where every intermediate critic term $-\\gamma^l V(s_{t+l})$ cancels its neighbor $+\\gamma^l V(s_{t+l})$. What remains is identically the **Monte Carlo advantage** $G_t - V(s_t)$, containing zero bias from intermediate critic mistakes. However, every random reward fluctuation across all `H = 8` steps now enters with almost no decay, causing variance across episodes to compound rapidly. Watch the right-panel blue `Variance` and purple `Mean Sq Error` bars saturate as $\\lambda$ approaches `1.0`.",
          callout: "Drag lambda to 0.9 or 1.0 to watch bias vanish while variance dominates total MSE."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "With $\\lambda \\ge 0.9$, the decay factor $(\\gamma \\lambda)^l$ fades barely across the rollout horizon, so intermediate critic guesses telescope out and eliminate bias. Unfortunately, adding eight independent noisy rewards together causes their variances to accumulate, overwhelming total mean squared error.",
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
      body: "Why do raw policy-gradient algorithms waste so many episodes learning simple decisions? Switch View Mode to Actor-Critic, where a 4-state, 3-action softmax **Actor** trains over `120` episodes alongside a **Critic** table $V(s)$. Currently Critic Baseline is off (blue solid shows no-baseline returns ending at `4.20` with huge `TD Advantage |Err|` of `5.08` and `Grad Variance Proxy` of `1.68`; orange dashed previews the baseline run). Enable Critic Baseline to center updates on $\\delta_t$, slashing gradient variance to `0.06`, dropping `|Err|` to `0.78`, and raising final return to `4.60`.",
      tryPrompt: "Switch to Actor-Critic view and enable the TD Critic Baseline.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: false },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Actor-Critic",
          title: "Variance Reduction via Learned Baselines",
          body: "In **REINFORCE** (Monte Carlo policy gradient with no baseline), positive returns reinforce even below-average actions. Subtracting a state-value **baseline** $V(s_t)$ centers updates on the **TD advantage** $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$, rewarding only positive surprises. Because $\\sum_a \\nabla_\\theta \\pi_\\theta(a \\mid s) b(s) = b(s) \\nabla_\\theta 1 = 0$, this slashes variance with zero expected bias. Purple traces policy entropy across `120` episodes.",
          callout: "Toggle Critic Baseline on to slash gradient variance from 1.68 down to 0.06."
        }
      ],
      visibleControls: ["view", "useBaseline", "actorLr", "criticLr"],
      visibleLayers: ["ac-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Replacing uncentered returns-to-go with the critic's TD error $\\delta_t$ removes the large state-dependent offset from every softmax gradient step. Good actions get positive reinforcement and poor moves get negative feedback, shrinking gradient variance twenty-eight-fold (`1.68` to `0.06`) while preserving an unbiased expected direction.",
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
        pointer.setParam?.("gaeLambda", nextLambda);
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

      const yAxisW = isRightCompact ? 22 : 28;
      const rx = right.x + 8 + yAxisW;
      const ry = right.y + (isRightCompact ? 18 : 24);
      const rw = Math.max(40, right.w - 18 - yAxisW);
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

        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const yForLogTick = (lv: number) =>
          ry + rh - clamp((lv - logMin) / (logMax - logMin), 0, 1) * (rh - 10) - 5;
        ctx.fillText("0", rx - 4, yForLogTick(0));
        if (rh >= 38) {
          ctx.fillText("-2", rx - 4, yForLogTick(-2));
        }
        ctx.fillText("-5", rx - 4, yForLogTick(-5));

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

        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(maxVal.toFixed(2), lx - 4, ly + 5);
        if (lh >= 38) {
          ctx.fillText((maxVal * 0.5).toFixed(2), lx - 4, ly + lh * 0.5);
        }
        ctx.fillText("0", lx - 4, ly + lh - 5);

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
      ctx.fillText(`Metrics at Lambda = ${sim.gaeLambda.toFixed(2)}`, rx, ry);
      ry += titleH - 4;

      const metricsData = [
        { label: "Squared Bias", val: mdpRes.gaeBiasSq, max: 1.2, color: PALETTE.orange },
        { label: "Variance", val: mdpRes.gaeVariance, max: 1.2, color: PALETTE.blue },
        { label: "Mean Sq Error", val: mdpRes.gaeMse, max: 1.2, color: PALETTE.purple }
      ];

      for (const m of metricsData) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.4));
        const barY = labelY + 3;
        const barW = m.val <= 1e-6 ? 0 : Math.min(rw, clamp(m.val / m.max, 0, 1) * rw);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(`${m.val.toFixed(3)}${m.val > m.max ? " \u2191" : ""}`, rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        if (barW > 0) {
          ctx.fillStyle = m.color;
          ctx.fillRect(rx, barY, barW, barH);
        }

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

      const yAxisW = isCompact ? 26 : 32;
      const lx = left.x + yAxisW;
      const ly = left.y + 22;
      const lw = Math.max(40, left.w - yAxisW - 12);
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

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(maxR.toFixed(1), lx - 4, ly + 6);
      if (lh >= 38) {
        ctx.fillText(((minR + maxR) * 0.5).toFixed(1), lx - 4, ly + lh * 0.5);
      }
      ctx.fillText(minR.toFixed(1), lx - 4, ly + lh - 6);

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
