import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeMdpBellmanAndGae } from "../../sim/rlMetaLlmCore";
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
  view: "mdp" | "gae";
  gamma: number;
  gaeLambda: number;
  wallBlocked: boolean;
  valueIterSteps: number;
  livingReward: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "mdp",
  gamma: 0.9,
  gaeLambda: 0.8,
  wallBlocked: true,
  valueIterSteps: 20,
  livingReward: -0.04
};

function toSimParams(params: LabParams): LabR2Sim {
  const viewRaw = String(params.view ?? "mdp");
  const view: "mdp" | "gae" = viewRaw === "gae" ? "gae" : "mdp";
  const gamma = clamp(Number(params.gamma ?? 0.9), 0.5, 0.98);
  const gaeLambda = clamp(Number(params.gaeLambda ?? 0.8), 0.0, 1.0);
  const wallBlocked = Boolean(params.wallBlocked ?? true);
  const valueIterSteps = clamp(Math.round(Number(params.valueIterSteps ?? 20)), 1, 25);
  const livingReward = clamp(Number(params.livingReward ?? -0.04), -0.2, 0.0);
  const lastParamsKey = `${view}|${gamma.toFixed(3)}|${gaeLambda.toFixed(2)}|${wallBlocked}|${valueIterSteps}|${livingReward}`;
  return { view, gamma, gaeLambda, wallBlocked, valueIterSteps, livingReward, lastParamsKey };
}

function syncSimWithParams(sim: LabR2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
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
        { key: "mdp", label: "MDP & Bellman" },
        { key: "gae", label: "GAE & Actor-Critic" }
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
    ),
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
      : React.createElement(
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
  controlsSummary: "Switch between MDP gridworld and GAE variance views, tune discount gamma, value iteration steps, wall obstacles, and GAE lambda.",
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
      description: "High gamma = 0.92 with fully blocked maze corridor requiring long-horizon planning.",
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
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "MDP Gridworld", value: "mdp" },
        { label: "GAE & Bias-Variance", value: "gae" }
      ]
    },
    {
      kind: "slider",
      key: "gamma",
      label: "Discount Gamma",
      min: 0.5,
      max: 0.98,
      step: 0.02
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
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Markov Foundations",
      title: "Markov Decision Processes & Bellman Optimality",
      body: "Sequential decision making under uncertainty is formalized as a Markov Decision Process $(S, A, P, R, \\gamma)$. The optimal value function satisfies the Bellman Optimality Equation $V^*(s) = \\max_a \\sum_{s'} P(s'|s,a) [R(s,a,s') + \\gamma V^*(s')]$.",
      callout: "Bellman backup operators contract the value space toward a unique fixed point.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-2",
      kicker: "Discounting",
      title: "The Role of Discount Factor Gamma",
      body: "The discount factor $\\gamma \\in [0, 1)$ ensures infinite-horizon return sums remain bounded and models temporal preference. Low $\\gamma$ forces myopic short-horizon policies, while $\\gamma$ near $1$ requires planning across distant future rewards.",
      callout: "Discounting controls the effective planning horizon and convergence rate.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-3",
      kicker: "Temporal Difference",
      title: "TD(0) Bootstrapping vs Monte Carlo",
      body: "Monte Carlo methods average full empirical returns with high variance and zero bias. TD learning updates estimates using successor bootstrapped values, trading slight initial bias for dramatically reduced variance. See related estimators in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
      callout: "TD bootstrapping updates estimates based on other learned estimates.",
      presetPatch: { view: "gae", gaeLambda: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Advantage Estimation",
      title: "Generalized Advantage Estimation GAE(lambda)",
      body: "Schulman et al. (2016) introduced Generalized Advantage Estimation $\\hat{A}_t^{\\text{GAE}(\\gamma, \\lambda)}$, which exponentially blends multi-step temporal difference residuals using parameter $\\lambda$ to smoothly balance bias and variance.",
      callout: "GAE unifies TD(0) and Monte Carlo returns into a single tunable spectrum.",
      presetPatch: { view: "gae", gaeLambda: 0.5 }
    },
    {
      id: "intro-5",
      kicker: "Policy Gradients",
      title: "Actor-Critic Architectures",
      body: "Modern actor-critic methods like PPO (Schulman et al., 2017) use the advantage function $\\hat{A}_t$ to reduce variance in policy gradient updates, linking value estimation to robotic control explored in [Lab 0.7](#lab=pid-lqr-mpc-mppi) and [Lab 0.12](#lab=diffphys-control-vs-ppo-rl).",
      callout: "Advantage subtraction centers policy gradients around expected baseline performance.",
      presetPatch: { view: "gae", gaeLambda: 0.9 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Value Iteration & Bellman Contraction",
      body: "In the MDP Gridworld view, the left panel displays a $4 \\times 4$ grid with a terminal goal state (+1.0, green), hazard (-1.0, red), and wall obstacle (slate). Value iteration repeatedly applies the Bellman backup operator. Starting with few iterations, raise valueIterSteps to 12 or higher so the contraction residual drops below 0.05.",
      tryPrompt: "Raise Value Iteration Steps from 2 to 12 or higher in MDP view.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 2, wallBlocked: true },
      visibleControls: ["view", "valueIterSteps", "gamma", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Repeated Bellman backups contract value estimates toward the optimal value function fixed point at a rate governed by discount factor gamma.",
      takeaway: "Value iteration converges to optimal state values through repeated Bellman backup contractions.",
      goal: {
        prompt: "Raise valueIterSteps to 12 or higher in MDP view.",
        check: (sim: LabR2Sim) => sim.view === "mdp" && sim.valueIterSteps >= 12,
        progressText: (sim: LabR2Sim) => `valueIterSteps = ${sim.valueIterSteps} (target >= 12)`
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
        explanation: "Each Bellman backup step contracts the maximum error by factor gamma, converging to the optimal value function."
      }
    },
    {
      id: "step-2",
      title: "Discount Factor Horizon & Policy Extraction",
      body: "Greedy policy arrows extracted from optimal values guide agents through the grid. Starting from low discount gamma = 0.50 where distant goals are heavily discounted, raise gamma to 0.85 or higher so optimal start value exceeds 0.22 as long-horizon planning activates.",
      tryPrompt: "Raise Discount Gamma to 0.85 or higher to expand the planning horizon.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Horizon",
          title: "Myopic vs Far-Sighted Policies",
          body: "When gamma is small, future rewards contribute negligibly, causing the agent to ignore distant goals. Raising gamma restores long-range value propagation.",
          callout: "Watch policy arrows reorient toward the optimal path as gamma increases."
        }
      ],
      visibleControls: ["view", "gamma", "valueIterSteps", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Higher discount factors value future rewards more heavily, enabling agents to navigate longer paths around obstacles to reach distant goals.",
      takeaway: "Discount factor gamma determines how far ahead an agent evaluates future consequences.",
      goal: {
        prompt: "Raise discount gamma to 0.85 or higher in MDP view.",
        check: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          return sim.view === "mdp" && sim.gamma >= 0.85 && res.optimalStartValue > 0.22;
        },
        progressText: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          return `gamma = ${sim.gamma.toFixed(2)}, start value = ${res.optimalStartValue.toFixed(3)} (target > 0.22)`;
        }
      },
      formalization: {
        label: "Discounted Return",
        formula: "G_t = \\sum_{k=0}^{\\infty} \\gamma^k R_{t+k+1}",
        citations: ["sutton2018rl"]
      },
      microCheck: {
        question: "How does setting discount gamma close to 1.0 affect value propagation across a maze?",
        options: [
          "It makes rewards from distant terminal states propagate effectively across the entire state space",
          "It causes all state values to collapse to zero immediately",
          "It turns every state into an absorbing goal state",
          "It removes all stochastic transition slip"
        ],
        correctIndex: 0,
        explanation: "Gamma near 1.0 minimizes attenuation of future rewards, allowing value signals to propagate across extended horizons."
      }
    },
    {
      id: "step-3",
      title: "GAE Lambda Bias-Variance Tradeoff",
      body: "Switch to the GAE view. The left chart plots squared bias (orange), variance (blue), and mean squared error (purple) as functions of lambda. Move GAE lambda from 0.0 into the interior region between 0.4 and 0.7 to achieve an optimal bias-variance compromise.",
      tryPrompt: "Switch to GAE view and set GAE Lambda between 0.4 and 0.7.",
      presetPatch: { view: "gae", gaeLambda: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "GAE",
          title: "Blending TD Residuals",
          body: "Generalized Advantage Estimation uses parameter lambda to interpolate between one-step TD errors (low variance, high bias) and Monte Carlo returns (unbiased, high variance).",
          callout: "Observe the minimum of the purple MSE curve in the interior lambda range."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Intermediate lambda values combine multi-step temporal difference returns, balancing bootstrap model bias against empirical sampling variance.",
      takeaway: "GAE lambda provides a continuous spectrum balancing estimator bias and variance.",
      goal: {
        prompt: "Switch to GAE view and set GAE lambda between 0.4 and 0.7.",
        check: (sim: LabR2Sim) => sim.view === "gae" && sim.gaeLambda >= 0.4 && sim.gaeLambda <= 0.7,
        progressText: (sim: LabR2Sim) => `gaeLambda = ${sim.gaeLambda.toFixed(1)} (target 0.4..0.7)`
      },
      formalization: {
        label: "Generalized Advantage Estimator",
        formula: "\\hat{A}_t^{\\text{GAE}(\\gamma, \\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma \\lambda)^l \\delta_{t+l}^{V}",
        citations: ["schulman2016gae"]
      },
      microCheck: {
        question: "What is the primary benefit of choosing an intermediate GAE lambda around 0.5?",
        options: [
          "It eliminates all estimation errors entirely",
          "It achieves a robust compromise between TD bootstrap bias and Monte Carlo variance",
          "It forces the policy gradient variance to zero",
          "It removes the need for a value function baseline"
        ],
        correctIndex: 1,
        explanation: "Intermediate lambda blends multi-step returns to curtail both high TD bias and high MC variance."
      }
    },
    {
      id: "step-4",
      title: "Monte Carlo Variance Explosion",
      body: "Slide GAE lambda all the way from 0.0 to 1.0 (or >= 0.9). Notice in the charts and right comparison bars how variance and mean squared error surge as the estimator becomes equivalent to pure Monte Carlo returns.",
      tryPrompt: "Slide GAE Lambda to 1.0 to observe Monte Carlo variance dominance.",
      presetPatch: { view: "gae", gaeLambda: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Monte Carlo",
          title: "Unbiased Returns with Maximum Variance",
          body: "When lambda = 1.0, GAE reduces to the sum of discounted TD errors telescoping into pure Monte Carlo returns, eliminating bootstrapping bias at the cost of maximal sample variance.",
          callout: "Inspect the surging blue variance bar in the right panel."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Pure Monte Carlo estimation accumulates trajectory noise across every step, leading to high gradient variance in policy updates.",
      takeaway: "Setting lambda to 1.0 removes bootstrap bias but maximizes return variance.",
      goal: {
        prompt: "Slide GAE lambda to 0.9 or 1.0 in GAE view.",
        check: (sim: LabR2Sim) => sim.view === "gae" && sim.gaeLambda >= 0.9,
        progressText: (sim: LabR2Sim) => `gaeLambda = ${sim.gaeLambda.toFixed(1)} (target >= 0.9)`
      },
      formalization: {
        label: "Monte Carlo Limit of GAE",
        formula: "\\hat{A}_t^{\\text{GAE}(\\gamma, 1.0)} = G_t - V(s_t)",
        citations: ["schulman2016gae", "schulman2017ppo"]
      },
      microCheck: {
        question: "What drawback occurs when GAE lambda is set to 1.0 (Monte Carlo limit)?",
        options: [
          "Bootstrapping bias increases exponentially",
          "Sample variance and gradient estimation noise reach their maximum",
          "Value function approximations are no longer required",
          "Discount factor gamma becomes 1.0"
        ],
        correctIndex: 1,
        explanation: "Lambda = 1.0 includes full trajectory stochasticity, maximizing variance."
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
      hint: "Think about Banach fixed-point theorem and discount factor gamma.",
      explanation: "The Bellman backup operator is a gamma-contraction in infinity-norm, guaranteeing unique fixed-point convergence."
    },
    {
      id: "quiz-2",
      title: "Discount Factor Role",
      kicker: "Horizon",
      question: "What mathematical purpose does the discount factor gamma serve in infinite-horizon MDPs?",
      options: [
        "It normalizes action probabilities to sum to one",
        "It prevents stochastic slip in gridworld transitions",
        "It ensures return sums remain bounded and models temporal preference for near-term rewards",
        "It converts value iteration into policy gradient updates"
      ],
      correctIndex: 2,
      hint: "Consider geometric series convergence for infinite reward sequences.",
      explanation: "Gamma guarantees convergence of infinite geometric series and weights immediate rewards over distant ones."
    },
    {
      id: "quiz-3",
      title: "Stochastic Slip Shielding",
      kicker: "Dynamics",
      question: "How do stochastic transition dynamics (e.g., 0.8 intended, 0.1 perp) affect optimal value iteration?",
      options: [
        "They make deterministic planning completely impossible",
        "They require expected value backups over successor states, smoothing value gradients around obstacles",
        "They eliminate the need for discount factors",
        "They restrict the agent to linear trajectories"
      ],
      correctIndex: 1,
      hint: "Bellman backups average over all possible successor states weighted by transition probabilities.",
      explanation: "Stochastic transitions require expectation over next states, yielding smoother, more robust value surfaces."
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
      question: "How does GAE parameter lambda control the multi-step advantage sum?",
      options: [
        "It scales the learning rate of the actor network directly",
        "It acts as an exponential decay weighting factor on multi-step TD residuals",
        "It determines the probability of stochastic environment slip",
        "It sets the maximum episode horizon length"
      ],
      correctIndex: 1,
      hint: "Examine the term $(\\gamma \\lambda)^l$ in the GAE formula.",
      explanation: "Lambda weights multi-step TD errors exponentially, smoothly interpolating between TD(0) and Monte Carlo."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Markov Decision Processes & Bellman Equations",
      category: "theory",
      markdown: "Sutton and Barto (2018) establish the foundational framework for reinforcement learning, detailing Bellman equations, dynamic programming, and temporal difference learning.",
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
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w - 48,
        y: panels.left.y + panels.left.h - 14,
        radius: 12,
        label: state.sim.view === "mdp" ? `gamma: ${state.sim.gamma.toFixed(2)}` : `lambda: ${state.sim.gaeLambda.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR2Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "mdp") {
        sim.gamma = clamp(sim.gamma + pointer.dx * 0.002, 0.5, 0.98);
      } else {
        sim.gaeLambda = clamp(sim.gaeLambda + pointer.dx * 0.002, 0.0, 1.0);
      }
    }
  },

  getHud: (sim: LabR2Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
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

    const mdpRes = computeMdpBellmanAndGae({
      gamma: sim.gamma,
      gaeLambda: sim.gaeLambda,
      wallBlocked: sim.wallBlocked,
      valueIterSteps: sim.valueIterSteps,
      livingReward: sim.livingReward
    });

    if (sim.view === "mdp") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "MDP Gridworld & Policy", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Bellman Contraction Residuals", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 4x4 Gridworld
      const rows = 4;
      const cols = 4;
      const topPad = isCompact ? 12 : 24;
      const botPad = isCompact ? 12 : 16;
      const gridW = Math.min(left.w - 24, left.h - topPad - botPad - 6);
      const cellS = Math.max(16, Math.floor(gridW / cols));
      const gridX = left.x + Math.round((left.w - cellS * cols) * 0.5);
      const gridY = left.y + topPad + Math.round((left.h - topPad - botPad - cellS * rows) * 0.5);

      ctx.save();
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
            ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(val.toFixed(2), x + cellS * 0.5, y + cellS * 0.35);

            // Policy arrow: 0=Up, 1=Right, 2=Down, 3=Left
            const act = mdpRes.greedyPolicy[r][c];
            if (!mdpRes.isGoal[r][c] && !mdpRes.isHazard[r][c]) {
              const ax = x + cellS * 0.5;
              const ay = y + cellS * 0.72;
              ctx.strokeStyle = PALETTE.blue;
              ctx.lineWidth = 1.8;
              ctx.beginPath();
              ctx.arc(ax, ay, cellS * 0.18, 0, Math.PI * 2);
              ctx.stroke();

              const dxs = [0, 6, 0, -6];
              const dys = [-6, 0, 6, 0];
              ctx.beginPath();
              ctx.moveTo(ax, ay);
              ctx.lineTo(ax + dxs[act], ay + dys[act]);
              ctx.stroke();
            }
          }
        }
      }

      // Right panel: Contraction residual curve
      const rx = right.x + 16;
      const ry = right.y + 28;
      const rw = right.w - 32;
      const rh = right.h - 48;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rx, ry, rw, rh);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText("Bellman Residual (log scale)", rx, ry - 8);

      const residuals = mdpRes.contractionResiduals;
      if (residuals.length > 0) {
        const logMin = -5;
        const logMax = 0.2;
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
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "GAE Bias-Variance Spectrum", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Active GAE Metrics", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: GAE lambda curve chart
      const lx = left.x + 20;
      const ly = left.y + 32;
      const lw = left.w - 40;
      const lh = left.h - 56;

      ctx.save();
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(lx, ly, lw, lh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(lx, ly, lw, lh);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(isCompact ? "Bias(O) Var(B) MSE(P)" : "BiasSq (Orange) | Var (Blue) | MSE (Purple)", lx, ly - 8);

      const pts = mdpRes.lambdaCurve;
      if (pts.length > 0) {
        const maxVal = Math.max(0.2, ...pts.map((p) => Math.max(p.biasSq, p.variance, p.mse)));

        const drawCurve = (accessor: (p: typeof pts[0]) => number, color: string) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          for (let i = 0; i < pts.length; i++) {
            const px = lx + (pts[i].lambda / 1.0) * lw;
            const valNorm = clamp(accessor(pts[i]) / maxVal, 0, 1);
            const py = ly + lh - valNorm * (lh - 12) - 6;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        };

        drawCurve((p) => p.biasSq, PALETTE.orange);
        drawCurve((p) => p.variance, PALETTE.blue);
        drawCurve((p) => p.mse, PALETTE.purple);

        // Vertical marker for active gaeLambda
        const activeX = lx + (sim.gaeLambda / 1.0) * lw;
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(activeX, ly);
        ctx.lineTo(activeX, ly + lh);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Right panel: 3 horizontal comparison bars for active GAE metrics
      const rx = right.x + 16;
      let ry = right.y + 28;
      const rw = right.w - 32;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Metrics at Lambda = ${sim.gaeLambda.toFixed(1)}`, rx, ry);
      ry += 18;

      const metricsData = [
        { label: "Squared Bias", val: mdpRes.gaeBiasSq, max: 0.5, color: PALETTE.orange },
        { label: "Variance", val: mdpRes.gaeVariance, max: 0.5, color: PALETTE.blue },
        { label: "Mean Sq Error", val: mdpRes.gaeMse, max: 0.5, color: PALETTE.purple }
      ];

      for (const m of metricsData) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "10px sans-serif";
        ctx.fillText(`${m.label}: ${m.val.toFixed(3)}`, rx, ry);
        ry += 14;

        const barW = Math.max(2, Math.min(rw, (m.val / m.max) * rw));
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, 12);
        ctx.fillStyle = m.color;
        ctx.fillRect(rx, ry, barW, 12);
        ry += 22;
      }
      ctx.restore();
    }

    const handles = labR2MdpBellmanTdGae.getHandles
      ? labR2MdpBellmanTdGae.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabR2Inspector
};
