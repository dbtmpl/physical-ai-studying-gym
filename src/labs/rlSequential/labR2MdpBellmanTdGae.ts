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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: MDPs, Bellman & GAE",
      body: "Imagine steering a robot across a wet `4x4` warehouse floor toward a green charging dock (`+1.0`) while avoiding a red hazard pit (`-1.0`) and dark slate walls. Every move succeeds `80%` of the time and slips sideways `10%` left or right. In this lab, you will explore how reinforcement learning turns risky sequential worlds into optimal policies: from exact **Value Iteration** on grids, to **Generalized Advantage Estimation (`GAE`)**, to live **Actor-Critic** learning.",
      callout: "Master Markov decision processes, Bellman optimality contractions, TD bootstrapping, Generalized Advantage Estimation, and actor-critic updates.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Markov Foundations",
      title: "1. Navigating a Slippery Warehouse Grid",
      body: "We formalize the grid as a **Markov Decision Process** (`MDP`) $(S, A, P, R, \\gamma)$: cells $S$, moves $A$, slip odds $P(s' \\mid s, a)$, per-step reward $R$ (`-0.04` battery cost), and **discount factor** $\\gamma \\in [0, 1)$. On the left, each tile shows its **state value** $V(s)$, the best expected total future reward from cell $s$, with a blue arrow for the optimal move.\n\n**Value Iteration** finds the unique optimum by repeating **Bellman optimality backups**: $V_{k+1}(s) = \\max_a \\sum_{s'} P(s' \\mid s, a)[R(s, a, s') + \\gamma V_k(s')]$. On the right, the purple log10 **Bellman residual** (the largest single-step change across cells) contracts steadily toward zero. Next, we see how $\\gamma$ governs planning reach.",
      callout: "Every synchronous Bellman backup propagates goal and hazard values outward while contracting worst-case value error by factor $\\gamma$.",
      manimVideo: {
        src: "manim/labR2_bellman_value_surface_3d.mp4",
        caption: "Synchronous Bellman backups lift a flat zero initialization into the optimal 3D value terrain V*(s), rippling discounted reward around walls while greedy policy arrows align uphill at contraction rate γ."
      },
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-2",
      kicker: "Discounting",
      title: "2. The Role of Discount Factor Gamma",
      body: "Slide 1 introduced the discount factor $\\gamma \\in [0, 1)$, which weights future rewards inside the **discounted return** $G_t = \\sum_{k=0}^{\\infty} \\gamma^k R_{t+k+1}$. Why do we need discounting at all? Without $\\gamma < 1$, an endless task can add up to infinite reward, making two competing policies impossible to rank. Discounting keeps returns finite and prefers sooner payoffs.\n\nIntuitively, $\\gamma$ sets the robot's **effective planning horizon**, roughly $1 / (1 - \\gamma)$ steps ahead. Gut-check two values: at $\\gamma = 0$, the horizon is `1` step (purely myopic); at $\\gamma = 0.50$, the horizon is just `2` steps.\n\nLook at the `4x4` grid right now with $\\gamma = 0.50$: the `+1.0` charging dock fades away before its value can wrap around the dark slate walls, leaving the bottom-left start cell at `-0.064`. Raising $\\gamma$ toward `0.85` stretches the horizon to nearly `7` steps and lifts the start value to `+0.160`. Next, we drop the exact slip table and learn values from noisy trial runs.",
      callout: "Discount factor $\\gamma$ keeps infinite-horizon returns bounded and sets how many steps ahead a robot values distant goals.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-3",
      kicker: "Temporal Difference",
      title: "3. TD(0) Bootstrapping vs Monte Carlo",
      body: "Slides 1 and 2 solved the grid exactly because we knew the `0.8 / 0.1 / 0.1` slip table ahead of time. Real robots must learn values from noisy trial episodes instead. **Monte Carlo** estimation waits until an episode ends and averages full returns: zero bias, yet huge episode-to-episode noise.\n\n**Temporal-Difference learning** (**TD(0)**) updates after just one move using the **TD residual** $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$. In plain words, it compares immediate reward $r_t$ plus our discounted guess of the next state against our current guess. Updating a guess from another guess is called **bootstrapping**.\n\nLook at the newly switched **GAE Curve** view at the left edge ($\\lambda = 0$). TD(0) keeps blue `Variance` low (`0.198`), trading a small orange `Squared Bias` (`0.037`) from imperfect critic guesses (an estimator artifact echoing recursive updates in [Lab R.1](#lab=hmm-forward-backward-kalman-rts)). Next, we blend TD(0) and Monte Carlo smoothly.",
      callout: "TD(0) bootstraps off its own next-state value guess to slash variance, trading a small critic bias for much calmer updates.",
      presetPatch: { view: "gae", gaeLambda: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Advantage Estimation",
      title: "4. Generalized Advantage Estimation (GAE)",
      body: "Slide 3 contrasted low-variance biased TD(0) against unbiased high-variance Monte Carlo. **Generalized Advantage Estimation (`GAE`)** unifies both with one dial $\\lambda \\in [0, 1]$. Here, **advantage** $\\hat{A}_t$ measures how much better an action turned out than the average return expected from state $s_t$.\n\n`GAE` forms an exponentially weighted sum of future TD residuals: $\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma\\lambda)^l \\delta_{t+l}$. Gut-check both endpoints: setting $\\lambda = 0$ drops every future term and recovers one-step TD(0); setting $\\lambda = 1$ cancels all intermediate critic guesses and recovers unbiased Monte Carlo (`Variance = 0.853`).\n\nOn the left, sweeping $\\lambda$ from `0` to `1` shows orange **Squared Bias** falling, blue **Variance** climbing, and purple **Mean Sq Error** (`MSE`, squared error against true advantage) dipping into a calm basin. At $\\lambda = 0.50$ shown now, the dashed green line sits right inside that sweet spot. Next, we plug advantages into a live policy.",
      callout: "The decay knob $\\lambda$ smoothly interpolates from low-variance TD(0) bootstrapping to unbiased high-variance Monte Carlo returns.",
      presetPatch: { view: "gae", gaeLambda: 0.5 }
    },
    {
      id: "intro-5",
      kicker: "Policy Gradients",
      title: "5. Actor-Critic Architectures",
      body: "Slides 1 through 4 built value tables and low-variance advantage estimators. Now look at the newly switched **Actor-Critic** view showing how modern algorithms like **Proximal Policy Optimization (`PPO`)** train real policies. An **Actor-Critic** agent pairs a softmax **Actor** $\\pi_\\theta(a \\mid s)$ that chooses actions with a **Critic** $V(s)$ that evaluates states, updating weights via $\\theta \\leftarrow \\theta + \\alpha_\\theta \\delta_t \\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)$ with step size $\\alpha_\\theta$.\n\nWhy does the Actor need a Critic? Scaling updates by raw positive returns rewards even below-average moves and floods gradients with noise. Subtracting the Critic **baseline** $V(s_t)$ centers updates on **TD advantage** $\\delta_t$, pushing up only moves that beat expectations with zero expected bias.\n\nOn the left, solid blue tracks return over `120` episodes (against orange dashed no-baseline learning) while purple traces policy entropy. Right bars show confidence, TD error, and gradient variance, bridging directly to control in [Lab 0.7](#lab=pid-lqr-mpc-mppi) and [Lab 0.12](#lab=diffphys-control-vs-ppo-rl).",
      callout: "Centering policy gradients with a learned Critic baseline reinforces unexpected upside while slashing gradient noise without bias.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Value Iteration & Bellman Contraction",
      body: "Slide 1 introduced synchronous Bellman optimality backups on the slippery `4x4` warehouse floor (`0.8` intended, `0.1` left, `0.1` right, `-0.04` step cost). Right now Value Iteration has run only `2` sweeps: the bottom-left start cell sits negative at `-0.076`, and the purple log10 **Bellman residual** on the right stands high at `0.5630`.\n\nA newcomer sees that negative start value and claims the `-0.04` battery penalty makes navigating around the dark slate walls permanently unprofitable under $\\gamma = 0.90$. Test whether that negative start value is genuine or merely an unconverged iterate by driving the Bellman residual below `0.01`.",
      tryPrompt: "Test whether the negative start value at `2` sweeps is permanent or merely unconverged by driving the Bellman residual below `0.01` in MDP Grid view.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 2, wallBlocked: true },
      visibleControls: ["view", "valueIterSteps", "gamma", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the claim and watched the Banach contraction property of the Bellman optimality operator in action. Every synchronous sweep propagates values one hop further around the walls while shrinking worst-case error $\\|V_k - V^*\\|_\\infty$ by at least factor $\\gamma = 0.9$. Once the residual drops below `0.01`, the `+1.0` charging dock wraps cleanly around the dark obstacles, lifting the start value to `+0.275` or higher while routing blue greedy arrows safely past the `-1.0` hazard. The engineering tradeoff is that high $\\gamma$ slows each sweep's contraction rate.",
      takeaway: "Repeating Bellman optimality backups contracts worst-case value error geometrically by factor gamma until optimal values and greedy arrows stabilize.",
      goal: {
        prompt: "Converge Value Iteration in MDP Grid view until the Bellman residual falls below `0.01`.",
        hint: "If the `+1.0` charging dock lies six moves around the wall from the start tile, why can `2` synchronous sweeps not propagate its value all the way back to the start yet?",
        check: (sim: LabR2Sim) => sim.view === "mdp" && sim.valueIterSteps >= 12,
        progressText: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          const latestRes = res.contractionResiduals[res.contractionResiduals.length - 1] ?? 0;
          return `Residual = ${latestRes.toFixed(4)}, Start Value = ${res.optimalStartValue.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Bellman Optimality Operator",
        formula: "T^* V(s) = \\max_a \\sum_{s'} P(s' \\mid s, a)\\,[R + \\gamma V(s')]",
        citations: ["sutton2018rl"]
      },
      microCheck: {
        question: "With $\\gamma = 0.9$, your latest Value Iteration sweep reports a Bellman residual of $\\Delta_k = \\|V_k - V_{k-1}\\|_\\infty = 0.01$. A student claims the remaining distance to the true optimum $\\|V_k - V^*\\|_\\infty$ therefore cannot exceed `0.01`. What is wrong with their claim, and what is the true worst-case bound?",
        options: [
          "The student is right: one-step change $\\Delta_k$ always upper-bounds total remaining error.",
          "Future sweeps still accumulate a geometric tail $\\gamma + \\gamma^2 + \\dots = \\frac{\\gamma}{1 - \\gamma}$, so worst-case remaining error can be up to $\\frac{0.9}{0.1}(0.01) = 0.09$.",
          "Because $\\gamma = 0.9 < 1$, remaining error shrinks to $\\gamma \\Delta_k = 0.009$.",
          "Bellman residuals cannot bound $\\|V_k - V^*\\|_\\infty$ because the operator is nonlinear."
        ],
        correctIndex: 1,
        hint: "Sum the geometric bound $\\sum_{m=1}^{\\infty} \\gamma^m \\Delta_k$ on all remaining future sweeps when $\\gamma = 0.9$; how many times larger than $\\Delta_k$ is that sum?",
        explanation: "By the triangle inequality and $\\gamma$-contraction, $\\|V_k - V^*\\|_\\infty \\le \\sum_{m=1}^{\\infty} \\gamma^m \\|V_k - V_{k-1}\\|_\\infty = \\frac{\\gamma}{1 - \\gamma} \\Delta_k$. At $\\gamma = 0.9$, $\\frac{\\gamma}{1-\\gamma} = 9$, so a `0.01` residual only certifies error within `0.09`."
      }
    },
    {
      id: "step-2",
      title: "Discount Factor Horizon & Policy Extraction",
      body: "Step 1 converged the grid in `20` sweeps, yet convergence alone does not make a robot far-sighted. Look at the grid right now under $\\gamma = 0.50$: even with the Bellman residual already at `0.0000`, the bottom-left start tile sits negative at `-0.064`.\n\nA teammate inspects that converged table and claims that with the dark slate wall blocking the shortcut and a `-0.04` battery cost per step, no choice of discount $\\gamma < 1$ can make the bottom-left start cell clearly profitable (above `+0.15`). Keeping the wall obstacle intact, test whether you can falsify their claim.",
      tryPrompt: "Keeping the wall obstacle blocked in MDP Grid view, falsify the teammate's claim by finding a converged discount regime where the start-cell value exceeds `+0.15`.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Horizon",
          title: "Myopic vs Far-Sighted Policies",
          body: "In Step 1, you ran enough sweeps to reach the exact fixed point $V^*$ for a fixed discount factor. Now examine how $\\gamma$ itself changes what the robot values. Along a six-step detour with a `-0.04` living penalty per move, a reward six steps away is scaled by $\\gamma^6$. When $\\gamma$ is small, $\\gamma^6$ shrinks nearly to zero, so the `-0.04` living cost overwhelms the dock and produces a **myopic** (short-sighted) policy.\n\nThe **effective planning horizon** $1 / (1 - \\gamma)$ governs how far future payoffs travel before decaying away. Notice the practical engineering tradeoff too: as $\\gamma$ approaches `1`, the robot plans further ahead, yet Value Iteration contracts more slowly per sweep because the contraction factor equals $\\gamma$ itself.",
          callout: "Effective planning horizon $1 / (1 - \\gamma)$ controls whether distant rewards survive multi-step detours around obstacles."
        }
      ],
      visibleControls: ["view", "gamma", "valueIterSteps", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the teammate's claim by shifting the robot from a myopic regime into a far-sighted planning regime. At $\\gamma = 0.50$, a reward six moves away shrinks to $0.5^6 \\approx 0.016$, which cannot overcome six `-0.04` living penalties. Raising $\\gamma$ to `0.85` or higher stretches the effective horizon $1/(1-\\gamma)$ from `2` steps to nearly `7+` steps and lifts $\\gamma^6$ to `0.377+`, turning the start cell clearly positive (`+0.160` or higher) and aligning greedy arrows cleanly around the wall. The tradeoff is slower contraction per sweep as $\\gamma \\to 1$.",
      takeaway: "Discount factor gamma sets the effective planning horizon, deciding whether distant rewards survive multi-step detours and living penalties.",
      goal: {
        prompt: "Keeping the wall blocked in MDP Grid view, reach a discount regime where the start-cell value climbs above `0.15`.",
        hint: "Along a six-step detour to a `+1.0` dock, how does the discounted payoff $\\gamma^6$ compare against accumulated `-0.04` step penalties as the effective horizon $1/(1-\\gamma)$ changes?",
        check: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          return sim.view === "mdp" && sim.gamma >= 0.85 && res.optimalStartValue > 0.15;
        },
        progressText: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, valueIterSteps: sim.valueIterSteps, wallBlocked: sim.wallBlocked });
          return `Horizon ~ ${(1 / (1 - sim.gamma)).toFixed(1)} steps, Start Value = ${res.optimalStartValue.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Discounted Return",
        formula: "G_t = \\sum_{k=0}^{\\infty} \\gamma^k R_{t+k+1}",
        citations: ["sutton2018rl"]
      },
      microCheck: {
        question: "An engineer doubles a robot's effective planning horizon $H_{\\mathrm{eff}} = 1/(1-\\gamma)$ from `5` steps ($\\gamma = 0.80$) to `10` steps ($\\gamma = 0.90$). How do both the discounted weight $\\gamma^6$ of a 6-step goal and Value Iteration's per-sweep contraction change?",
        options: [
          "The 6-step goal weight $\\gamma^6$ more than doubles (from `0.262` to `0.531`), while Value Iteration contracts more slowly per sweep because `0.90 > 0.80`.",
          "The 6-step goal weight halves because doubling the horizon dilutes immediate rewards.",
          "Both the 6-step goal weight and the Value Iteration convergence speed double together.",
          "The 6-step goal weight stays unchanged because $\\gamma$ only scales terminal states."
        ],
        correctIndex: 0,
        hint: "Compare $0.80^6$ versus $0.90^6$, and recall which parameter equals the per-sweep contraction factor $\\|T^* U - T^* V\\|_\\infty / \\|U - V\\|_\\infty$?",
        explanation: "Raising $\\gamma$ from `0.80` to `0.90` boosts $\\gamma^6$ from $0.262$ to $0.531$, making distant goals far more influential. Simultaneously, each Bellman sweep reduces remaining error by only `10%` instead of `20%`, creating a classic horizon-versus-convergence tradeoff."
      }
    },
    {
      id: "step-3",
      title: "GAE Lambda Bias-Variance Tradeoff",
      body: "Steps 1 and 2 solved values using an exact slip model. Now inspect the **GAE Curve** view, which estimates advantages from `40` noisy rollouts (`H = 8` steps each) using an imperfect critic $V(s)$. Orange plots **Squared Bias**, blue plots **Variance**, and purple plots total **Mean Sq Error** (`MSE = Bias^2 + Variance`) across $\\lambda \\in [0, 1]$.\n\nAt pure one-step TD(0) ($\\lambda = 0$), blue variance sits low at `0.198` while critic error leaves orange `Squared Bias = 0.037`. A colleague claims that because TD(0) keeps variance tiny, moving away from $\\lambda = 0$ can only worsen total error without meaningfully cutting bias. Explore the curve to test that claim and locate the balanced interior regime where squared bias clearly drops while total MSE stays restrained before the steep right-hand climb.",
      tryPrompt: "Test the pure-TD(0) claim in GAE Curve view by locating an interior multi-step regime where critic bias declines below TD(0) without triggering the right-hand variance surge.",
      presetPatch: { view: "gae", gaeLambda: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "GAE",
          title: "Blending Multi-Step TD Residuals",
          body: "Whenever a learned critic $V(s)$ is slightly inaccurate on the next state, one-step TD(0) copies that error directly into the advantage estimate as **bootstrap bias** (`0.037` squared bias at $\\lambda = 0$ here). That bias is a critic approximation artifact, not noise from the environment.\n\n**Generalized Advantage Estimation (GAE)** mixes one-step, two-step, and deeper **TD residuals** $\\delta_{t+l} = r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l})$ with exponential weights $(\\gamma \\lambda)^l$. Real observed rewards wash out local critic glitches while future stochasticity gradually adds variance. Next, test whether pure TD(0) or an interior blend offers the better compromise.",
          callout: "Blending consecutive TD residuals with $\\lambda$ lets real observed rewards cancel critic bias while exponentially damping distant noise."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just located the interior bias-variance compromise basin of GAE. Geometrically weighting multi-step TD residuals by $(\\gamma \\lambda)^l$ replaces part of the imperfect critic's guess with real observed rewards, pulling orange squared bias downward from its TD(0) plateau. Because distant stochastic rewards still decay exponentially, blue variance remains contained (`MSE` stays moderate) instead of blowing up. The honest tradeoff is critic dependence: an accurate critic allows smaller $\\lambda$ with minimal bias, while a noisy early critic needs moderate $\\lambda$.",
      takeaway: "Intermediate GAE lambda values balance critic bootstrap bias against multi-step reward variance inside a stable low-error basin.",
      goal: {
        prompt: "Locate the balanced interior bias-variance compromise zone in GAE Curve view.",
        hint: "How do real multi-step rewards weighted by $(\\gamma\\lambda)^l$ trade critic bootstrap bias against accumulated rollout variance as $\\lambda$ moves into the interior of `[0, 1]`?",
        check: (sim: LabR2Sim) => sim.view === "gae" && sim.gaeLambda >= 0.4 && sim.gaeLambda <= 0.7,
        progressText: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, gaeLambda: sim.gaeLambda });
          return `Bias Sq = ${res.gaeBiasSq.toFixed(3)}, Variance = ${res.gaeVariance.toFixed(3)}, MSE = ${res.gaeMse.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Generalized Advantage Estimator",
        formula: "\\hat{A}_t^{\\text{GAE}(\\gamma, \\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma \\lambda)^l \\delta_{t+l}^{V}",
        citations: ["schulman2016gae"]
      },
      microCheck: {
        question: "Suppose an oracle hands you the *exact* true state value function $V(s) = V^\\pi(s)$ with zero approximation error on a stochastic environment. Which GAE parameter $\\lambda \\in [0, 1]$ now minimizes total MSE of the advantage estimator $\\hat{A}_t$?",
        options: [
          "$\\lambda = 1.0$, because Monte Carlo returns always minimize MSE regardless of critic accuracy.",
          "$\\lambda = 0.0$ (pure TD(0)), because when $V = V^\\pi$ has zero error, $\\delta_t = r_t + \\gamma V^\\pi(s_{t+1}) - V^\\pi(s_t)$ is already strictly unbiased and has the lowest possible variance.",
          "$\\lambda = 0.5$, because bias and variance must always be weighted equally.",
          "All $\\lambda \\in [0, 1]$ yield the exact same variance whenever $V = V^\\pi$."
        ],
        correctIndex: 1,
        hint: "Check $\\mathbb{E}[r_t + \\gamma V^\\pi(s_{t+1}) - V^\\pi(s_t) \\mid s_t, a_t]$ when $V = V^\\pi$; does TD(0) still have any bootstrap bias left?",
        explanation: "Bootstrap bias exists solely because the learned critic $V$ deviates from $V^\\pi$. If $V = V^\\pi$ exactly, then $\\mathbb{E}[\\delta_t \\mid s_t, a_t] = Q^\\pi(s_t, a_t) - V^\\pi(s_t) = A^\\pi(s_t, a_t)$ is completely unbiased at $\\lambda = 0$, while avoiding all variance from noisy future steps $t+1, t+2, \\dots$."
      }
    },
    {
      id: "step-4",
      title: "Monte Carlo Variance Explosion",
      body: "Step 3 kept GAE inside the balanced interior zone. Starting back near the left side of the **GAE Curve** view (`Bias Sq = 0.043`, `Variance = 0.195`, `MSE = 0.238`), consider a strong claim made by an engineer: because any bootstrap bias points gradients in the wrong direction, driving orange `Squared Bias` all the way to zero must always achieve the lowest total `Mean Sq Error`.\n\nTest that claim directly on the live GAE curve by finding the near-unbiased regime where orange `Squared Bias` virtually vanishes, and compare the resulting `Variance` and `Mean Sq Error` against the `0.238` starting point.",
      tryPrompt: "Falsify the 'zero bias means lowest MSE' claim in GAE Curve view by reaching the near-unbiased regime where Squared Bias virtually vanishes.",
      presetPatch: { view: "gae", gaeLambda: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Monte Carlo",
          title: "Telescoping Cancellation at the Unbiased Limit",
          body: "In Step 3, intermediate $\\lambda$ decayed distant TD residuals before noise compounded. What happens algebraically when $\\lambda$ approaches `1.0`? Every intermediate critic term inside $\\sum_{l=0}^{\\infty} \\gamma^l (r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l}))$ pairs up and cancels its neighbor in a **telescoping sum**: $+\\gamma^l V(s_{t+l})$ cancels $-\\gamma^l V(s_{t+l})$ step after step.\n\nAll that survives is the **Monte Carlo advantage** $G_t - V(s_t)$, removing systematic bias from intermediate critic errors completely. Next, test whether eliminating critic bias at this limit actually improves total MSE on our stochastic `H = 8` rollouts.",
          callout: "At the Monte Carlo limit, telescoping cancels every intermediate critic guess $V(s_{t+l})$ out of the advantage sum."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the claim that zero bias guarantees minimum MSE. Near $\\lambda = 1.0$, the decay factor $(\\gamma \\lambda)^l$ barely attenuates across the rollout, so intermediate critic guesses telescope out and drive orange `Squared Bias` to `0.001` or `0.000`. Yet retaining every random reward fluctuation across all `H = 8` steps lets variances add up, launching blue `Variance` and purple `Mean Sq Error` past `0.50` (up to `0.853`, more than triple the `0.238` baseline). That variance spike is why vanilla Monte Carlo policy gradients require massive batch sizes on long-horizon tasks.",
      takeaway: "Eliminating critic bias at the Monte Carlo limit lets stochastic rewards compound across the entire horizon, maximizing estimator variance and total MSE.",
      goal: {
        prompt: "Reach the near-unbiased Monte Carlo regime in GAE Curve view where Squared Bias drops near zero and inspect the resulting MSE.",
        hint: "In $\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma\\lambda)^l \\delta_{t+l}$, what setting of $\\lambda$ causes adjacent $+\\gamma^l V(s_{t+l})$ and $-\\gamma^l V(s_{t+l})$ terms to telescope out completely?",
        check: (sim: LabR2Sim) => sim.view === "gae" && sim.gaeLambda >= 0.9,
        progressText: (sim: LabR2Sim) => {
          const res = computeMdpBellmanAndGae({ gamma: sim.gamma, gaeLambda: sim.gaeLambda });
          return `Bias Sq = ${res.gaeBiasSq.toFixed(3)}, Variance = ${res.gaeVariance.toFixed(3)}, MSE = ${res.gaeMse.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Monte Carlo Limit of GAE",
        formula: "\\hat{A}_t^{\\text{GAE}(\\gamma, 1.0)} = G_t - V(s_t)",
        citations: ["schulman2016gae", "schulman2017ppo"]
      },
      microCheck: {
        question: "In a `3`-step finite rollout ending at a terminal state ($V(s_3) = 0$), expand $\\hat{A}_0^{\\mathrm{GAE}(\\gamma, 1)} = \\delta_0 + \\gamma\\delta_1 + \\gamma^2\\delta_2$. Which critic terms survive after telescoping?",
        options: [
          "Only $-V(s_0)$ survives, leaving $(r_0 + \\gamma r_1 + \\gamma^2 r_2) - V(s_0) = G_0 - V(s_0)$ with zero dependence on $V(s_1)$ or $V(s_2)$.",
          "All three critic guesses $V(s_0)$, $V(s_1)$, and $V(s_2)$ add together constructively.",
          "Only $\\gamma^2 V(s_2)$ survives, leaving pure one-step bootstrapping at the final tick.",
          "All reward terms $r_0, r_1, r_2$ cancel out, leaving zero variance."
        ],
        correctIndex: 0,
        hint: "Write out $(r_0 + \\gamma V(s_1) - V(s_0)) + \\gamma(r_1 + \\gamma V(s_2) - V(s_1)) + \\gamma^2(r_2 - V(s_2))$; which $V(s_k)$ terms cancel identically?",
        explanation: "The $+\\gamma V(s_1)$ in $\\delta_0$ cancels $-\\gamma V(s_1)$ in $\\gamma\\delta_1$, and $+\\gamma^2 V(s_2)$ cancels $-\\gamma^2 V(s_2)$ in $\\gamma^2\\delta_2$. Only the exact discounted return minus the starting state baseline $G_0 - V(s_0)$ remains."
      }
    },
    {
      id: "step-5",
      title: "Actor-Critic TD Advantage Baseline",
      body: "Steps 3 and 4 revealed how estimator variance shapes advantage quality. Now inspect a live softmax policy learning over `120` episodes in **Actor-Critic** view on a `4`-state, `3`-action task. At this baseline (`No Baseline`), solid blue returns stall at `4.20`, `TD Advantage |Err|` sits at `5.08`, and `Grad Variance Proxy` spikes to `1.68`.\n\nA skeptical student argues that subtracting a learned state value $V(s_t)$ from positive returns will weaken the reward signal and bias or slow down policy learning. Test their hypothesis on the live `120`-episode learning curve and compare both final return and `Grad Variance Proxy` with and without a Critic baseline.",
      tryPrompt: "Test the skeptic's hypothesis in Actor-Critic view by switching to baseline-centered TD advantage updates and comparing final return and gradient variance.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: false },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Actor-Critic",
          title: "Variance Reduction via Learned Baselines",
          body: "In raw **REINFORCE** (policy gradient without a baseline), every action taken during a positive-return episode gets pushed upward, even a sloppy move that scored worse than usual. Because all returns share a large positive offset, gradient estimates swing wildly from episode to episode.\n\nSubtracting a state-only **baseline** $V(s_t)$ centers every update on the **TD advantage** $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$: better-than-expected actions receive a positive push, and worse-than-expected actions receive a negative push. Remarkably, any state-only offset contributes zero expected gradient ($\\sum_a \\nabla_\\theta \\pi_\\theta(a \\mid s) b(s) = b(s) \\nabla_\\theta 1 = 0$). Next, test that zero-bias variance trick on the live Actor-Critic learner.",
          callout: "Subtracting a state-value baseline leaves the expected policy gradient untouched while dramatically calming update noise."
        }
      ],
      visibleControls: ["view", "useBaseline", "actorLr", "criticLr"],
      visibleLayers: ["ac-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the skeptic's claim and verified the variance-reduction foundation of Actor-Critic and PPO. Subtracting the state-only Critic baseline $V(s_t)$ strips the large positive offset out of raw returns without changing the expected gradient direction (since $\\sum_a \\nabla_\\theta \\pi_\\theta(a \\mid s) V(s) = V(s) \\nabla_\\theta 1 = 0$). Better-than-average moves now get positive reinforcement while below-average moves get pushed down, slashing `Grad Variance Proxy` twenty-eight-fold (`1.68` to `0.06`) and lifting final return from `4.20` to `4.60`. The systems tradeoff is maintaining a second Critic network that tracks a moving policy.",
      takeaway: "Subtracting a learned Critic baseline centers policy updates on unexpected advantage, cutting gradient variance dramatically with zero expected bias.",
      goal: {
        prompt: "Test baseline-centered TD advantage updates in Actor-Critic view to evaluate their effect on gradient variance and final return.",
        hint: "If raw returns are all positive, which state-only baseline option centers every gradient update around zero without biasing $\\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)]$?",
        check: (sim: LabR2Sim) => sim.view === "ac" && sim.useBaseline === true,
        progressText: (sim: LabR2Sim) => `View: ${sim.view === "ac" ? "Actor-Critic" : sim.view}, Critic Baseline: ${sim.useBaseline ? "Active" : "Off"}`
      },
      formalization: {
        label: "TD Advantage Actor-Critic Update",
        formula: "\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t), \\quad \\theta \\leftarrow \\theta + \\alpha_\\theta \\delta_t \\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)",
        citations: ["sutton2018rl", "schulman2016gae"]
      },
      microCheck: {
        question: "Encouraged by how well subtracting $V(s_t)$ reduced variance, an engineer proposes subtracting an *action-dependent* baseline $b(s_t, a_t)$ instead. Why does an action-dependent baseline break the standard policy-gradient unbiasedness proof?",
        options: [
          "Because $b(s, a)$ cannot be pulled outside the sum $\\sum_a b(s, a) \\nabla_\\theta \\pi_\\theta(a \\mid s)$, so the subtracted expectation generally does NOT equal zero and injects bias.",
          "Because action-dependent baselines always increase variance to infinity.",
          "Because softmax probabilities $\\pi_\\theta(a \\mid s)$ no longer sum to `1` when $b$ depends on $a$.",
          "Because action-dependent baselines force the Critic learning rate $\\alpha_v$ to zero."
        ],
        correctIndex: 0,
        hint: "Try repeating the proof $\\sum_a \\pi_\\theta(a \\mid s) b(\\cdot) \\nabla_\\theta \\log \\pi_\\theta(a \\mid s) = \\sum_a b(\\cdot) \\nabla_\\theta \\pi_\\theta(a \\mid s)$; which step fails if $b$ depends on $a$?",
        explanation: "The zero-bias proof relies on factoring $b(s)$ outside the sum over actions so $\\sum_a \\nabla_\\theta \\pi_\\theta(a \\mid s) = \\nabla_\\theta(1) = 0$. If $b(s, a)$ varies with $a$, it stays trapped inside the sum and generally produces a nonzero bias term unless compensated explicitly."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Contraction Rate Across Discount Regimes",
      kicker: "Theory",
      question: "Because Value Iteration satisfies $\\|V_k - V^*\\|_\\infty \\le \\gamma^k \\|V_0 - V^*\\|_\\infty$, compare how many synchronous sweeps are guaranteed to shrink initial error by `100x` ($\\gamma^k \\le 0.01$) at $\\gamma = 0.50$ versus $\\gamma = 0.95$.",
      options: [
        "Both need the exact same `10` sweeps because grid size (`4x4`) fixes the iteration count.",
        "`7` sweeps suffice at $\\gamma = 0.50$ ($0.5^7 \\approx 0.0078$), whereas `90` sweeps are required at $\\gamma = 0.95$ ($0.95^{90} \\approx 0.0099$).",
        "`90` sweeps are required at $\\gamma = 0.50$, whereas `7` sweeps suffice at $\\gamma = 0.95$.",
        "Neither converges in finite sweeps unless the starting table $V_0$ is initialized to all zeros."
      ],
      correctIndex: 1,
      hint: "Solve $\\gamma^k \\le 0.01$ via $k \\ge \\ln(0.01) / \\ln(\\gamma)$ for $\\gamma = 0.50$ versus $\\gamma = 0.95$; how dramatically does $k$ grow near `1`?",
      explanation: "Taking logs gives $k \\ge \\ln(0.01)/\\ln(\\gamma)$: at $\\gamma = 0.50$, $-4.605 / -0.693 \\approx 6.64$ (`7` sweeps), whereas at $\\gamma = 0.95$, $-4.605 / -0.0513 \\approx 89.8$ (`90` sweeps). Longer horizons buy far-sighted policies at the direct price of slower Value Iteration contraction."
    },
    {
      id: "quiz-2",
      title: "Numerical Stochastic Bellman Backup",
      kicker: "Dynamics",
      question: "On our slippery grid (`0.8` intended, `0.1` left, `0.1` right, `-0.04` living reward, $\\gamma = 0.9$), action `Up` moves into a cell valued `+0.80` (intended), stays in a cell valued `+0.50` (left slip), or enters the `-1.0` hazard (right slip). What is the backed-up value of choosing `Up`?",
      options: [
        "`+0.491`, from $-0.04 + 0.9\\,(0.8 \\times 0.80 + 0.1 \\times 0.50 + 0.1 \\times (-1.0))$",
        "`+0.680`, because Bellman optimality takes the max over the three slip outcomes instead of the expectation",
        "`+0.590`, because the living cost `-0.04` and discount $\\gamma = 0.9$ cancel out",
        "`-0.040`, because any nonzero risk of hitting `-1.0` forces the action value negative"
      ],
      correctIndex: 0,
      hint: "Compute the probability-weighted expectation $\\sum_{s'} P(s' \\mid s, a) V(s')$, multiply by $\\gamma = 0.9$, and add the `-0.04` step reward; what value do you get?",
      explanation: "The expected next-state value is $0.8(0.80) + 0.1(0.50) + 0.1(-1.0) = 0.64 + 0.05 - 0.10 = 0.59$. Discounting by $\\gamma = 0.9$ gives `0.531`, and adding the `-0.04` living reward yields `+0.491`."
    },
    {
      id: "quiz-3",
      title: "Time-Limit Truncation Bug in GAE Backward Scans",
      kicker: "Systems",
      question: "In a PPO rollout buffer running the backward scan $\\hat{A}_t = \\delta_t + \\gamma\\lambda(1 - d_t)\\hat{A}_{t+1}$, an engineer sets termination mask $d_t = 1$ (zeroing $V(s_{t+1})$) whenever an episode hits an arbitrary `1{,}000`-step clock timeout. Why is this a classic RL systems bug?",
      options: [
        "Setting $d_t = 1$ forces GAE to divide by zero inside the backward loop.",
        "Setting $d_t = 1$ turns the backward scan from $O(T)$ into $O(T^2)$ complexity.",
        "Treating an artificial time-limit truncation as a true terminal state pretends future rewards abruptly vanish after step `1{,}000`, biasing value targets instead of bootstrapping off $V(s_{t+1})$.",
        "Setting $d_t = 1$ deletes the Critic baseline from every earlier step in the rollout."
      ],
      correctIndex: 2,
      hint: "Does the physical environment really end with zero future value at an artificial step cap, or would the robot keep earning rewards if the clock had not stopped?",
      explanation: "Only true absorbing terminal states have $V(s_{t+1}) = 0$. Zeroing the bootstrap value at an artificial timeout tells the critic that surviving to step `1{,}000` is suddenly worthless, corrupting value estimates near the horizon."
    },
    {
      id: "quiz-4",
      title: "Reward Shift Invariance: With vs Without a Baseline",
      kicker: "Policy Gradients",
      question: "Suppose you add a constant `+100` bonus to every single step reward in a fixed-length episodic task. How do raw no-baseline REINFORCE and baseline-centered Actor-Critic each respond to that shift?",
      options: [
        "Both become completely invariant because adding `+100` never changes gradient variance.",
        "Actor-Critic diverges because $V(s_t)$ cannot represent values larger than `+10`.",
        "Raw REINFORCE cuts its variance because every return is now strictly positive.",
        "Raw REINFORCE suffers a massive variance explosion from the huge `+100` offset multiplying $\\nabla_\\theta \\log \\pi_\\theta$, whereas a converged Critic baseline $V(s_t)$ absorbs the constant offset inside $G_t - V(s_t)$ and keeps updates centered."
      ],
      correctIndex: 3,
      hint: "In $(G_t - b(s_t))\\nabla_\\theta \\log \\pi_\\theta$, what happens to a constant $+100$ shift when $b(s_t) = 0$ versus when $b(s_t) = V(s_t)$?",
      explanation: "Adding a constant shifts both $G_t$ and true $V(s_t)$ by the exact same amount. Without a baseline, that huge constant multiplies $\\nabla_\\theta \\log \\pi_\\theta$ and blows up gradient variance; with a learned Critic baseline, the constant cancels inside the advantage $G_t - V(s_t)$."
    },
    {
      id: "quiz-5",
      title: "Two-Timescale Step Sizes & Entropy Collapse",
      kicker: "Advantage",
      question: "In online Actor-Critic training, why do practitioners typically keep the Critic step size larger than the Actor step size ($\\alpha_v > \\alpha_\\theta$) and monitor policy entropy $H[\\pi(\\cdot \\mid s)]$?",
      options: [
        "Because the Critic tracks a moving policy target and must adapt fast enough to supply accurate TD advantages, while tracking entropy catches premature collapse onto a suboptimal action.",
        "Because setting $\\alpha_v > \\alpha_\\theta$ forces policy entropy to equal `0` on episode `1`.",
        "Because the Actor cannot update its softmax weights unless $\\alpha_\\theta = 0$.",
        "Because larger $\\alpha_v$ converts Actor-Critic into an exact discrete Bellman solver."
      ],
      correctIndex: 0,
      hint: "What happens to the quality of TD advantages $\\delta_t$ if the Actor changes its policy much faster than the Critic can update $V(s)$, and what does zero policy entropy mean?",
      explanation: "If the Actor outruns the Critic, $V(s)$ lags behind the current policy and feeds noisy, stale TD advantages back into the Actor. Setting $\\alpha_v > \\alpha_\\theta$ lets $V(s)$ track $\\pi_\\theta$ reliably, while monitoring entropy ensures the Actor keeps exploring until values stabilize."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "MDP Tuple, Bellman Optimality & Banach Contraction",
      category: "theory",
      markdown:
        "For any finite Markov Decision Process $(S, A, P, R, \\gamma)$ with $\\gamma \\in [0, 1)$, the Bellman optimality operator $(T^* V)(s) = \\max_a \\sum_{s'} P(s' \\mid s, a)[R(s, a, s') + \\gamma V(s')]$ is a contraction in the $\\ell_\\infty$ norm: $\\|T^* U - T^* V\\|_\\infty \\le \\gamma \\|U - V\\|_\\infty$. By the Banach fixed-point theorem, $V^*$ is unique and Value Iteration satisfies $\\|V_k - V^*\\|_\\infty \\le \\gamma^k \\|V_0 - V^*\\|_\\infty$, explaining the straight-line slope on the log10 residual plot.",
      formula: "\\|T^* U - T^* V\\|_\\infty \\le \\gamma \\|U - V\\|_\\infty",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Geometric Horizon Bounds & Effective Planning Depth",
      category: "theory",
      markdown:
        "When per-step rewards are bounded by $|R_t| \\le R_{\\max}$, the discounted return satisfies $|G_t| \\le R_{\\max} / (1 - \\gamma)$, and the tail of rewards after $H$ steps is bounded by $\\gamma^H R_{\\max} / (1 - \\gamma)$. Thus $H_{\\mathrm{eff}} = 1 / (1 - \\gamma)$ sets the characteristic timescale over which future payoffs remain influential. As $\\gamma \\to 1$, planning grows far-sighted while the Bellman residual decays more slowly, often requiring policy iteration or accelerated solvers.",
      formula: "\\sum_{k=H}^{\\infty} \\gamma^k R_{\\max} = \\frac{\\gamma^H}{1 - \\gamma} R_{\\max}, \\quad H_{\\mathrm{eff}} = \\frac{1}{1 - \\gamma}",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "TD(0) Contraction Under Stationary Policies & Bootstrapping Bias",
      category: "theory",
      markdown:
        "Given samples from a fixed policy $\\pi$, Monte Carlo estimates $V^\\pi(s)$ by averaging complete episodic returns $G_t$, which is unbiased ($\\mathbb{E}[G_t \\mid s_t = s] = V^\\pi(s)$) but suffers variance scaling with trajectory length. Tabular TD(0) updates $V(s_t) \\leftarrow V(s_t) + \\alpha \\delta_t$ using the bootstrapped target $r_t + \\gamma V(s_{t+1})$. While any error $e(s) = V(s) - V^\\pi(s)$ biases the target by $\\gamma \\mathbb{E}[e(s_{t+1})]$, stochastic approximation theory guarantees convergence to $V^\\pi$ under decaying step sizes.",
      formula: "\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t), \\quad V(s_t) \\leftarrow V(s_t) + \\alpha \\delta_t",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Exponentially Weighted k-Step Advantages in GAE",
      category: "architecture",
      markdown:
        "Schulman et al. (2016) showed that forming the $k$-step advantage $\\hat{A}_t^{(k)} = \\sum_{l=0}^{k-1} \\gamma^l \\delta_{t+l}$ trades bias against variance discretely across integer lookahead $k$. Taking an exponentially weighted average $(1 - \\lambda) \\sum_{k=1}^{\\infty} \\lambda^{k-1} \\hat{A}_t^{(k)}$ collapses algebraically into the single-sum GAE formula $\\sum_{l=0}^{\\infty} (\\gamma \\lambda)^l \\delta_{t+l}$. Notice that $\\lambda$ plays the exact same structural role as in eligibility traces $\\mathrm{TD}(\\lambda)$, acting as a continuous bias-variance regularizer.",
      formula: "\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)} = (1-\\lambda)\\sum_{k=1}^{\\infty} \\lambda^{k-1} \\hat{A}_t^{(k)} = \\sum_{l=0}^{\\infty} (\\gamma\\lambda)^l \\delta_{t+l}",
      citations: ["schulman2016gae"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Policy Gradient Theorem & Clipped PPO Surrogates",
      category: "architecture",
      markdown:
        "The Policy Gradient Theorem proves $\\nabla_\\theta J(\\theta) = \\mathbb{E}_\\pi[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, A^\\pi(s, a)]$, allowing direct optimization of continuous or discrete stochastic policies without differentiating through unknown environment dynamics. Modern robotics trainers like PPO pair GAE advantages with a clipped probability ratio $r_t(\\theta) = \\pi_\\theta(a_t \\mid s_t) / \\pi_{\\theta_{\\mathrm{old}}}(a_t \\mid s_t)$ to prevent destructive policy jumps during multi-epoch minibatch updates.",
      formula: "L^{\\mathrm{CLIP}}(\\theta) = \\hat{\\mathbb{E}}_t\\!\\left[\\min\\!\\left(r_t(\\theta)\\hat{A}_t,\\, \\mathrm{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat{A}_t\\right)\\right]",
      citations: ["schulman2017ppo", "sutton2018rl"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Residual Stopping Criterion & Suboptimality Bound",
      category: "theory",
      markdown:
        "In practice, we never know $V^*$ beforehand to measure $\\|V_k - V^*\\|_\\infty$ directly. Fortunately, the contraction inequality converts the observable one-step Bellman residual $\\Delta_k = \\|V_k - V_{k-1}\\|_\\infty$ into a strict certificate on true suboptimality: $\\|V_k - V^*\\|_\\infty \\le \\frac{\\gamma}{1 - \\gamma} \\Delta_k$. Furthermore, extracting the greedy policy $\\pi_k$ from $V_k$ yields a value loss bounded by $\\frac{2\\gamma}{1 - \\gamma} \\Delta_k$, guaranteeing near-optimal control once the residual drops small.",
      formula: "\\|V_k - V^*\\|_\\infty \\le \\frac{\\gamma}{1 - \\gamma} \\|V_k - V_{k-1}\\|_\\infty",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Value Iteration vs Policy Iteration Convergence Speed",
      category: "systems",
      markdown:
        "When $\\gamma$ approaches `0.98`, Value Iteration takes many sweeps to tighten residuals because each step contracts by only `2%`. **Policy Iteration** alternates exact policy evaluation (solving a linear system $(I - \\gamma P^\\pi) V^\\pi = R^\\pi$) with greedy policy improvement, often finding the exact optimal policy in fewer than ten iterations. On massive state spaces where matrix inversion is infeasible, **Modified Policy Iteration** bridges both worlds by running a few evaluation sweeps per improvement step.",
      formula: "V^\\pi = (I - \\gamma P^\\pi)^{-1} R^\\pi, \\quad \\pi'(s) = \\arg\\max_a Q^\\pi(s, a)",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Living Costs, Risk-Averse Detours & Optimal Policy Extraction",
      category: "theory",
      markdown:
        "Once optimal state values $V^*(s)$ converge, greedy policy extraction selects $\\pi^*(s) = \\arg\\max_a \\sum_{s'} P(s' \\mid s, a)[R(s, a, s') + \\gamma V^*(s')]$. Notice how the `-0.04` living cost interacts with $\\gamma$: if living cost is tiny and $\\gamma$ is high, the robot willingly takes a longer safe detour around the `-1.0` pit; if living cost becomes strongly negative (for instance `-0.5`), the robot may dash straight past the hazard or even jump into the pit to end the episode faster.",
      formula: "\\pi^*(s) = \\arg\\max_a \\sum_{s'} P(s' \\mid s, a)\\,[R(s, a, s') + \\gamma V^*(s')]",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Backward-Scan Implementation of GAE in Rollout Buffers",
      category: "systems",
      markdown:
        "Computing the nested GAE sum naively over a trajectory of length $T$ would cost $O(T^2)$ operations. Because GAE satisfies the linear backward recurrence $\\hat{A}_t = \\delta_t + \\gamma \\lambda (1 - d_t) \\hat{A}_{t+1}$ (where $d_t \\in \\{0, 1\\}$ flags episode termination), RL engines compute all $T$ advantages in a single $O(T)$ reverse scan right after collecting a rollout batch. Properly masking $1 - d_t$ at true terminal states versus time-limit truncations is a classic systems bug in PPO codebases.",
      formula: "\\hat{A}_t = \\delta_t + \\gamma \\lambda (1 - d_t) \\hat{A}_{t+1}",
      citations: ["schulman2016gae", "schulman2017ppo"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Bias-Variance Decomposition of Advantage Estimators",
      category: "theory",
      markdown:
        "For any estimator $\\hat{A}_t$ targeting the true advantage $A_t^*$, expected squared error splits orthogonally into $\\mathrm{MSE}(\\hat{A}_t) = (\\mathbb{E}[\\hat{A}_t] - A_t^*)^2 + \\mathrm{Var}(\\hat{A}_t)$. When the critic has approximation error $\\varepsilon_V$, $\\lambda < 1$ acts like an extra discount factor on the value function, shrinking effective bias only as critic accuracy improves while suppressing variance across noisy future transitions. In deep RL, standard choices sit in $\\lambda \\in [0.90, 0.97]$ once the critic is reasonably accurate, or lower early in noisy training.",
      formula: "\\mathrm{MSE}(\\hat{A}_t) = \\mathrm{Bias}(\\hat{A}_t)^2 + \\mathrm{Var}(\\hat{A}_t)",
      citations: ["schulman2016gae"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Telescoping Cancellation Proof at the Monte Carlo Limit",
      category: "theory",
      markdown:
        "Expanding $\\hat{A}_t^{\\mathrm{GAE}(\\gamma, 1)} = \\sum_{l=0}^{T-t-1} \\gamma^l (r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l}))$ pairs every $+\\gamma^{l+1} V(s_{t+l+1})$ term with the next step's $-\\gamma^{l+1} V(s_{t+l+1})$. Every intermediate critic estimate vanishes identically, leaving $G_t - V(s_t)$ (plus $\\gamma^{T-t} V(s_T)$ if truncated). Thus $V(s_t)$ enters strictly as a baseline with zero bootstrap bias, while every stochastic reward $r_{t+l}$ contributes its full unattenuated variance.",
      formula: "\\sum_{l=0}^{\\infty} \\gamma^l \\left(r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l})\\right) = \\sum_{l=0}^{\\infty} \\gamma^l r_{t+l} - V(s_t)",
      citations: ["schulman2016gae"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Group Relative Baselines (GRPO) When Critics Are Expensive",
      category: "architecture",
      markdown:
        "When training huge language or reasoning models, storing a separate neural Critic as large as the Actor doubles GPU memory. Algorithms like **Group Relative Policy Optimization (GRPO)** avoid a learned Critic by sampling a group of $G$ full Monte Carlo rollouts from the same prompt and normalizing each reward against the group mean and standard deviation. That trades multi-step TD bootstrapping for parallel Monte Carlo sampling, which works cleanly when terminal rewards are verifiable and fast to score.",
      formula: "\\hat{A}_i = \\frac{r_i - \\mathrm{mean}(r_{1:G})}{\\mathrm{std}(r_{1:G}) + \\epsilon}",
      citations: ["shao2024", "schulman2017ppo"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Proof of Zero-Bias State Baselines & Optimal Variance Baseline",
      category: "theory",
      markdown:
        "For any state-only function $b(s)$, $\\mathbb{E}_{a \\sim \\pi_\\theta}[b(s) \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)] = b(s) \\sum_a \\pi_\\theta(a \\mid s) \\frac{\\nabla_\\theta \\pi_\\theta(a \\mid s)}{\\pi_\\theta(a \\mid s)} = b(s) \\nabla_\\theta (1) = 0$. Consequently, subtracting $b(s)$ never biases the expected policy gradient. Minimizing gradient variance with respect to $b(s)$ yields a gradient-norm-weighted average return, which in practice is approximated accurately and cheaply by the state value function $V(s)$.",
      formula: "\\mathbb{E}_{a \\sim \\pi_\\theta}\\!\\left[b(s)\\,\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\right] = b(s)\\,\\nabla_\\theta \\sum_a \\pi_\\theta(a \\mid s) = 0",
      citations: ["sutton2018rl"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Two-Timescale Step Sizes & Entropy Regularization in Actor-Critic",
      category: "systems",
      markdown:
        "In online Actor-Critic, the Critic tracks a moving target because the Actor's policy changes on every episode. Classical two-timescale stochastic approximation sets the Critic step size larger than the Actor step size ($\\alpha_v > \\alpha_\\theta$, here `0.15` vs `0.08`) so $V(s)$ stays accurate enough to supply reliable TD advantages. Monitoring **policy entropy** $H[\\pi(\\cdot \\mid s)] = -\\sum_a \\pi(a \\mid s) \\ln \\pi(a \\mid s)$ (purple curve) also guards against premature collapse onto a suboptimal action, which is why PPO adds an explicit entropy bonus.",
      formula: "H[\\pi(\\cdot \\mid s)] = -\\sum_a \\pi(a \\mid s)\\ln \\pi(a \\mid s), \\quad \\alpha_v > \\alpha_\\theta",
      citations: ["sutton2018rl", "schulman2017ppo"]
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
