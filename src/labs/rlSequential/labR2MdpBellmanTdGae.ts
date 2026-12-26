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
      title: "1. Navigating a Slippery Warehouse Grid",
      body: "Imagine steering a robot across a wet `4x4` tile floor toward a green charging dock (`+1.0`) while avoiding a red hazard pit (`-1.0`) and dark slate walls. Each move succeeds `80%` of the time and slips sideways `10%` left or right. A **Markov Decision Process (MDP)** packages this task as $(S, A, P, R, \\gamma)$: cells $S$, moves $A$, slip odds $P(s' \\mid s, a)$ of landing in next cell $s'$ after action $a$ from $s$, per-step reward $R$ (`-0.04` battery cost), and **discount factor** $\\gamma \\in [0, 1)$.\n\nOn the left, each tile shows its **state value** $V(s)$, the best expected total future reward from cell $s$, with a blue arrow for the best move. Slippery tiles near the pit force safe detours. **Value Iteration** applies repeated **Bellman optimality backups**, updating each cell from its neighbors until the purple log10 **Bellman residual** on the right (the largest single-step change across cells) drops toward zero. Next, we see how $\\gamma$ sets planning reach.",
      callout: "Every synchronous Bellman backup propagates goal and hazard values outward while contracting worst-case value error by factor gamma.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-2",
      kicker: "Discounting",
      title: "2. The Role of Discount Factor Gamma",
      body: "Slide 1 introduced the discount factor $\\gamma \\in [0, 1)$, which shrinks rewards earned $k$ steps in the future by $\\gamma^k$. Why do we need discounting at all? Without $\\gamma < 1$, an endless task can accumulate infinite reward sums, making it mathematically impossible to compare two competing policies. Discounting keeps total return finite and encodes preference for sooner payoffs.\n\nIntuitively, $\\gamma$ sets the robot's **effective planning horizon**, roughly $1 / (1 - \\gamma)$ steps ahead. Look at the `4x4` grid right now with $\\gamma = 0.50$: the planning horizon is only `2` steps, so the `+1.0` charging dock fades away before its value can wrap around the dark slate walls. As a result, the bottom-left start cell sits at `-0.064`, dominated by the `-0.04` living cost. Raising $\\gamma$ toward `0.85` stretches the horizon to nearly `7` steps and lifts the start value to `+0.160`. So far we assumed we knew the exact slip map $P(s' \\mid s, a)$, and next we tackle real robots that must learn values strictly from noisy trial runs.",
      callout: "Discount factor gamma keeps infinite-horizon returns bounded and sets how many steps ahead a robot values distant goals.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true }
    },
    {
      id: "intro-3",
      kicker: "Temporal Difference",
      title: "3. TD(0) Bootstrapping vs Monte Carlo",
      body: "Slides 1 and 2 solved the grid exactly because we knew the `0.8 / 0.1 / 0.1` slip table ahead of time. Real robots must instead learn values from noisy trial episodes. **Monte Carlo** estimation waits until an episode ends and averages full returns, giving zero bias but huge episode-to-episode noise.\n\n**Temporal-Difference learning** (**TD(0)**) updates after a single move using the **TD residual** $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$, comparing immediate reward $r_t$ plus the discounted guess of the next state against the current guess. Updating a guess from another guess is called **bootstrapping**. Look at the newly switched **GAE Curve** view at the left edge ($\\lambda = 0$): TD(0) keeps blue `Variance` low (`0.198`), trading a small orange `Squared Bias` (`0.037`) from imperfect critic guesses (an estimator artifact echoing recursive updates in [Lab R.1](#lab=hmm-forward-backward-kalman-rts)). Next, we blend TD(0) and Monte Carlo smoothly.",
      callout: "TD(0) bootstraps off its own next-state value guess to slash variance, trading a small critic bias for much calmer updates.",
      presetPatch: { view: "gae", gaeLambda: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Advantage Estimation",
      title: "4. Generalized Advantage Estimation (GAE)",
      body: "Slide 3 contrasted low-variance biased TD(0) against unbiased high-variance Monte Carlo. **Generalized Advantage Estimation (GAE)** unifies them with one dial $\\lambda \\in [0, 1]$. First, **advantage** $\\hat{A}_t$ measures how much better an action turned out compared with the average return expected from state $s_t$.\n\nGAE forms the exponentially weighted sum $\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)} = \\sum_{l=0}^{\\infty} (\\gamma\\lambda)^l \\delta_{t+l}$, shrinking each future residual by $\\gamma\\lambda$. On the left, sweeping $\\lambda$ from `0` to `1` shows orange **Squared Bias** falling, blue **Variance** rising, and purple **Mean Sq Error** (`MSE`, squared error against true advantage) dipping into a shallow basin. Setting $\\lambda = 0$ recovers TD(0); $\\lambda = 1$ yields unbiased Monte Carlo (`Variance = 0.853`). At $\\lambda = 0.50$ shown now, the dashed green line sits inside that calm basin. Next, we plug advantages into a live policy.",
      callout: "The decay knob lambda smoothly interpolates from low-variance TD(0) bootstrapping to unbiased high-variance Monte Carlo returns.",
      presetPatch: { view: "gae", gaeLambda: 0.5 }
    },
    {
      id: "intro-5",
      kicker: "Policy Gradients",
      title: "5. Actor-Critic Architectures",
      body: "Slides 1 through 4 built value tables and low-variance advantage estimators. Now look at the newly switched **Actor-Critic** view showing how modern methods like **Proximal Policy Optimization (PPO)** train real policies. An **Actor-Critic** agent pairs a softmax **Actor** $\\pi_\\theta(a \\mid s)$ that selects actions with a **Critic** $V(s)$ that evaluates states.\n\nWhy does the Actor need a Critic? Pushing up action probabilities with raw positive returns reinforces even below-average moves and floods gradients with noise. Subtracting the Critic **baseline** $V(s_t)$ centers updates on **TD advantage** $\\delta_t$, rewarding only moves that beat expectations with zero expected bias. On the left, solid blue tracks return over `120` episodes (against orange dashed no-baseline learning) while purple traces policy entropy; on the right, bars show confidence, TD error, and gradient variance. This connects value theory to control in [Lab 0.7](#lab=pid-lqr-mpc-mppi) and [Lab 0.12](#lab=diffphys-control-vs-ppo-rl).",
      callout: "Centering policy gradients with a learned Critic baseline reinforces unexpected upside while slashing gradient noise without bias.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Value Iteration & Bellman Contraction",
      body: "Let us watch Bellman backups propagate reward information across the slippery `4x4` warehouse floor from Slide 1. Right now Value Iteration has run only `2` synchronous sweeps across the grid. Almost every open tile still sits near zero, the bottom-left start value is stuck at `-0.076`, and the purple log10 **Bellman residual** curve on the right remains high at `0.5630` because the `+1.0` charging dock signal has barely spread past its immediate neighbors.\n\nBecause each synchronous sweep updates every tile using the best expected payoff over the `0.8 / 0.1 / 0.1` slip probabilities, repeating sweeps carries the goal value steadily around the dark slate walls. Increase the number of Value Iteration sweeps until the Bellman residual collapses below `0.01` and the start-cell value settles cleanly near its optimal fixed point (`0.275` or higher).",
      tryPrompt: "Run enough synchronous Value Iteration sweeps that the `+1.0` dock value wraps around the walls, driving the Bellman residual below `0.01` and stabilizing the start cell.",
      presetPatch: { view: "mdp", gamma: 0.9, valueIterSteps: 2, wallBlocked: true },
      visibleControls: ["view", "valueIterSteps", "gamma", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just watched the Banach contraction property of the Bellman optimality operator in action. Every full synchronous backup shrinks the maximum distance to the unique optimal value table $V^*$ by at least factor $\\gamma = 0.9$. Repeating backups feeds the `+1.0` reward around the dark walls while routing greedy blue arrows safely past the `-1.0` hazard until cell updates vanish.",
      takeaway: "Repeating Bellman optimality backups contracts worst-case value error geometrically by factor gamma until optimal values and greedy arrows stabilize.",
      goal: {
        prompt: "Converge the MDP grid values so the Bellman residual drops below `0.01` and the optimal policy settles across the warehouse.",
        hint: "Increase the Value Iteration Steps slider and watch the purple log10 residual curve plunge downward while the start-cell value climbs toward `0.275`.",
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
        question: "Why does running more synchronous Value Iteration sweeps guarantee that the `4x4` grid values converge to a single unique table $V^*$ rather than oscillating forever?",
        options: [
          "Extra sweeps gradually reduce the slippery `0.1` sideways transition noise to zero",
          "Each Bellman optimality backup is a $\\gamma$-contraction in infinity norm, shrinking worst-case error by at least factor $\\gamma$ every sweep",
          "Value Iteration deletes the discount factor $\\gamma$ after the first ten sweeps",
          "Every open cell turns into a terminal goal state once its value becomes positive"
        ],
        correctIndex: 1,
        hint: "Think about what happens to the maximum gap $\\|T^* V - V^*\\|_\\infty$ after applying the Bellman backup when $\\gamma < 1$.",
        explanation: "Because $\\gamma < 1$, the Bellman optimality operator satisfies $\\|T^* U - T^* V\\|_\\infty \\le \\gamma \\|U - V\\|_\\infty$. By the Banach fixed-point theorem, repeated sweeps are guaranteed to converge to the unique optimal value table $V^*$."
      }
    },
    {
      id: "step-2",
      title: "Discount Factor Horizon & Policy Extraction",
      body: "Step 1 showed how `20` sweeps converge the table, yet convergence alone does not make a robot far-sighted. Look at the grid right now under a short-horizon discount: even after `20` full sweeps, the robot's effective planning horizon $1 / (1 - \\gamma)$ is only `2` steps. Because the `+1.0` charging dock lies six moves around the dark slate walls, its discounted value vanishes below the `-0.04` living cost, leaving the bottom-left start cell negative (`-0.064`).\n\nExpand the robot's planning horizon until distant future rewards survive the detour around the walls, turning the start cell clearly positive (above `0.15`) and aligning the blue greedy arrows into a coherent route toward the charging dock.",
      tryPrompt: "Lengthen the robot's planning horizon in MDP Grid view so the distant `+1.0` dock propagates around the walls and lifts the start-cell value above `0.15`.",
      presetPatch: { view: "mdp", gamma: 0.5, valueIterSteps: 20, wallBlocked: true },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Horizon",
          title: "Myopic vs Far-Sighted Policies",
          body: "In Step 1, you ran enough sweeps to reach the exact fixed point $V^*$ for a fixed discount factor. Now examine how $\\gamma$ itself changes what the robot cares about. Along a six-step detour with a `-0.04` living penalty per move, a reward six steps away is multiplied by $\\gamma^6$. When $\\gamma$ is small, $\\gamma^6$ shrinks nearly to zero, so the `-0.04` living cost overwhelms the goal and produces a **myopic** (short-sighted) robot.\n\nLengthening the **effective planning horizon** $1 / (1 - \\gamma)$ lets distant payoffs travel across the corridor without decaying away. Notice the practical engineering tradeoff too: as $\\gamma$ approaches `1`, the robot plans further ahead, yet Value Iteration contracts slightly more slowly per sweep because the contraction rate equals $\\gamma$ itself.",
          callout: "Expanding the planning horizon allows distant rewards to survive multi-step detours around obstacles."
        }
      ],
      visibleControls: ["view", "gamma", "valueIterSteps", "wallBlocked"],
      visibleLayers: ["mdp-grid"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just shifted the robot from a myopic regime into a far-sighted planning regime. Raising $\\gamma$ slows the geometric attenuation $\\gamma^k$ across multi-step paths, so the `+1.0` charging dock stays larger than accumulated `-0.04` step penalties all the way back to the bottom-left start tile. Greedy policy extraction then follows that rising value gradient cleanly around the wall.",
      takeaway: "Discount factor gamma sets the effective planning horizon, deciding whether distant rewards survive multi-step detours and living penalties.",
      goal: {
        prompt: "Expand the planning horizon in MDP Grid view until the start-cell value climbs above `0.15`.",
        hint: "Increase the Discount Gamma slider (or drag the handle on the canvas) so $\\gamma^6$ stays large enough for the `+1.0` goal to reach the bottom-left corner.",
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
        question: "A warehouse robot pays `-0.04` battery cost per step and must detour six tiles around a wall to reach a `+1.0` dock. What happens when you raise discount $\\gamma$ closer to `1.0`?",
        options: [
          "Future rewards decay far less over six steps, allowing the distant `+1.0` payoff to propagate across the whole maze",
          "Every open tile value collapses immediately to zero because the living penalty dominates",
          "Every tile becomes an absorbing terminal goal state",
          "The slippery `0.1` sideways transition odds vanish automatically"
        ],
        correctIndex: 0,
        hint: "Compare $0.5^6$ versus $0.9^6$ when multiplying a `+1.0` reward six moves away.",
        explanation: "At $\\gamma = 0.5$, a reward six steps away shrinks to $0.5^6 \\approx 0.016$, whereas at $\\gamma = 0.9$ it retains $0.9^6 \\approx 0.531$. Raising $\\gamma$ lengthens the planning horizon so distant goals guide early moves."
      }
    },
    {
      id: "step-3",
      title: "GAE Lambda Bias-Variance Tradeoff",
      body: "Steps 1 and 2 solved values using an exact slip model. Now move into the **GAE Curve** view to study advantage estimation from `40` noisy trial rollouts (`H = 8` steps each) when the critic $V(s)$ is imperfect. On the left, orange plots **Squared Bias**, blue plots **Variance**, and purple plots total **Mean Sq Error** (`MSE`, equal to squared bias plus variance) across $\\lambda \\in [0, 1]$, with a dashed green marker at your current setting.\n\nRight now the estimator sits at pure one-step TD(0), where critic imperfections leave noticeable orange `Squared Bias` (`0.037`). Move the GAE decay control into the calm middle bias-variance compromise zone where multi-step residuals noticeably trim critic bias while variance stays moderate before the steep right-hand climb.",
      tryPrompt: "In GAE Curve view, tune the multi-step blending knob into the balanced interior basin where squared bias falls below pure TD(0) without triggering the right-hand variance explosion.",
      presetPatch: { view: "gae", gaeLambda: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "GAE",
          title: "Blending Multi-Step TD Residuals",
          body: "Why not stay at pure one-step TD(0) forever? Whenever the learned critic $V(s)$ is slightly inaccurate on the next state, one-step TD(0) copies that error directly into the advantage estimate as **bootstrap bias** (`0.037` to `0.044` squared bias near the left edge here). That bias is a critic approximation artifact, not noise from the environment.\n\nIncreasing the GAE decay weight $\\lambda$ mixes in two-step, three-step, and deeper **TD residuals** $\\delta_{t+l} = r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l})$ weighted by $(\\gamma \\lambda)^l$. Real observed rewards cancel out local critic glitches, steadily pulling the orange squared-bias curve downward. The tradeoff is visible in blue: summing more future stochastic rewards gradually lifts variance toward the right edge.",
          callout: "Blending consecutive TD residuals with an intermediate lambda trims critic bias while keeping trajectory noise contained."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just located the interior bias-variance sweet spot of Generalized Advantage Estimation. Geometrically weighting multi-step TD residuals replaces part of the imperfect critic's guess with real observed rewards, pulling orange squared bias down from its TD(0) plateau. Because distant noisy rewards still decay exponentially by $(\\gamma \\lambda)^l$, blue variance stays restrained instead of blowing up.",
      takeaway: "Intermediate GAE lambda values balance critic bootstrap bias against multi-step reward variance inside a stable low-error basin.",
      goal: {
        prompt: "Position the GAE estimator inside the balanced interior bias-variance compromise zone in GAE Curve view.",
        hint: "Drag the green lambda handle (or adjust GAE Lambda) toward the middle of the horizontal axis where orange squared bias is declining and purple MSE remains under `0.32`.",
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
        question: "Why do practitioners in PPO robotics training prefer an intermediate GAE $\\lambda$ over pure TD(0) ($\\lambda = 0$) or pure Monte Carlo ($\\lambda = 1$)?",
        options: [
          "An intermediate $\\lambda$ drives both bias and variance identically to zero",
          "It blends real multi-step rewards with critic bootstrapping, trimming critic bias while capping the variance explosion of long rollouts",
          "It eliminates the need to train any critic network $V(s)$",
          "It changes the physical environment dynamics to be deterministic"
        ],
        correctIndex: 1,
        hint: "Look at the purple MSE curve (`Bias Sq + Variance`) across the middle versus the two edges of the GAE chart.",
        explanation: "Because total MSE equals squared bias plus variance, an intermediate $\\lambda$ captures the best of both worlds: multi-step rewards wash out local critic errors while exponential decay $(\\gamma\\lambda)^l$ suppresses distant reward noise."
      }
    },
    {
      id: "step-4",
      title: "Monte Carlo Variance Explosion",
      body: "Step 3 kept GAE inside the calm interior basin. Now test the extreme edge: what happens if you insist on wiping out critic bootstrap bias completely? Starting near the left side of the GAE Curve view (`Bias Sq = 0.043`, `Variance = 0.195`, `MSE = 0.238`), push the GAE blending control into the near-unbiased **Monte Carlo limit** on the far right.\n\nWatch the right-hand bars closely as you enter that regime: orange `Squared Bias` collapses nearly to zero (`0.001` or `0.000`), confirming that critic bias disappears. At the exact same moment, blue `Variance` and purple `Mean Sq Error` soar past `0.50` (hitting `0.853` at full Monte Carlo), revealing why unbiased raw returns still cripple policy-gradient sample efficiency.",
      tryPrompt: "Push the GAE estimator into its unbiased Monte Carlo regime until orange Squared Bias virtually vanishes and blue Variance dominates total MSE.",
      presetPatch: { view: "gae", gaeLambda: 0.2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Monte Carlo",
          title: "Unbiased Returns with Maximum Variance",
          body: "In Step 3, intermediate decay kept distant stochastic rewards quiet. What happens mathematically when you push $\\lambda$ all the way to `1.0`? Every intermediate critic term inside the GAE sum cancels its neighbor cleanly in a **telescoping sum**: $-\\gamma^l V(s_{t+l})$ cancels $+\\gamma^l V(s_{t+l})$ step after step.\n\nAll that survives is the pure **Monte Carlo advantage** $G_t - V(s_t)$, which has zero systematic bias from intermediate critic mistakes. Yet removing all decay means every random reward fluctuation across all `H = 8` steps enters at full strength, causing episode-to-episode variance to compound rapidly and overwhelm total MSE.",
          callout: "At the Monte Carlo limit, telescoping cancels intermediate critic errors completely while letting full-trajectory noise explode."
        }
      ],
      visibleControls: ["view", "gaeLambda"],
      visibleLayers: ["gae-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just triggered the exact variance spike that makes vanilla Monte Carlo policy gradients noisy on multi-step tasks. Near the right edge of the spectrum, the decay factor $(\\gamma\\lambda)^l$ barely fades across the rollout, so intermediate critic guesses telescope out and drive bias to near zero. Unfortunately, summing eight independent noisy rewards causes their variances to add up, inflating total MSE more than threefold.",
      takeaway: "Eliminating critic bias at the Monte Carlo limit lets stochastic rewards compound across the entire horizon, maximizing estimator variance.",
      goal: {
        prompt: "Enter the near-unbiased Monte Carlo regime in GAE Curve view so Squared Bias drops near zero while Variance dominates MSE.",
        hint: "Move GAE Lambda (or the green handle) all the way toward the far right edge of the chart until Squared Bias approaches `0.000` and Variance exceeds `0.50`.",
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
        question: "Why does setting $\\lambda = 1.0$ inside GAE remove bias from an imperfect critic $V(s)$ yet cause total MSE to spike sharply on stochastic tasks?",
        options: [
          "Setting $\\lambda = 1.0$ multiplies bootstrap bias by the horizon length $H$",
          "Intermediate critic terms telescope out cleanly, leaving zero bias, but every noisy reward over the full rollout adds into the return variance",
          "Setting $\\lambda = 1.0$ forces the discount factor $\\gamma$ to equal `1.0`",
          "Setting $\\lambda = 1.0$ freezes the policy so no new episodes can be sampled"
        ],
        correctIndex: 1,
        hint: "Write out $\\delta_t + \\gamma\\delta_{t+1} + \\gamma^2\\delta_{t+2}$ and notice which $V(s_{t+l})$ terms cancel.",
        explanation: "At $\\lambda = 1.0$, adjacent $+\\gamma^l V(s_{t+l})$ and $-\\gamma^l V(s_{t+l})$ terms cancel identically, removing intermediate critic bias. However, retaining every stochastic reward across the whole trajectory maximizes sample variance."
      }
    },
    {
      id: "step-5",
      title: "Actor-Critic TD Advantage Baseline",
      body: "Steps 3 and 4 revealed how variance cripples advantage estimation. Now switch to the **Actor-Critic** view to see that variance hit a live learning policy over `120` episodes on a 4-state, 3-action decision task. Right now the Critic baseline is disabled: the solid blue curve shows raw no-baseline returns struggling to `4.20`, while the right panel flags a huge `TD Advantage |Err|` (`5.08`) and noisy `Grad Variance Proxy` (`1.68`). The orange dashed curve previews what a baseline-stabilized learner achieves.\n\nActivate the state-value baseline so the softmax Actor centers every gradient step on the Critic's TD advantage $\\delta_t$. Watch the solid blue return curve climb smoothly to `4.60` while `Grad Variance Proxy` plunges by nearly thirtyfold down to `0.06`.",
      tryPrompt: "Enable the Critic value baseline in Actor-Critic view to center policy updates on TD advantage and slash gradient variance.",
      presetPatch: { view: "ac", actorLr: 0.08, criticLr: 0.15, useBaseline: false },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Actor-Critic",
          title: "Variance Reduction via Learned Baselines",
          body: "In raw **REINFORCE** (policy gradient with no baseline), every action taken during a positive-return episode gets pushed upward, even a sloppy move that scored worse than usual. Because all returns share a large positive offset, gradient estimates swing wildly from episode to episode.\n\nSubtracting a state-only **baseline** $V(s_t)$ centers every update on the **TD advantage** $\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)$: better-than-expected actions receive a positive push, and worse-than-expected actions receive a negative push. Remarkably, this introduces zero systematic bias because the expected gradient of any state-only offset sums identically to zero ($\\sum_a \\nabla_\\theta \\pi_\\theta(a \\mid s) b(s) = b(s) \\nabla_\\theta 1 = 0$). On the left, the purple trace also tracks policy entropy over the `120` episodes as the Actor sharpens its choices.",
          callout: "Subtracting a state-value baseline leaves the expected policy gradient untouched while dramatically calming update noise."
        }
      ],
      visibleControls: ["view", "useBaseline", "actorLr", "criticLr"],
      visibleLayers: ["ac-chart"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just verified the zero-bias variance-reduction trick at the heart of Actor-Critic and PPO training. Replacing uncentered raw returns with the Critic's TD advantage $\\delta_t$ strips out the large state-dependent reward offset from every softmax update. Good moves get positive reinforcement, poor moves get negative feedback, gradient variance drops twenty-eight-fold (`1.68` to `0.06`), and final episode return climbs cleanly.",
      takeaway: "Subtracting a learned Critic baseline centers policy updates on unexpected advantage, cutting gradient variance dramatically with zero expected bias.",
      goal: {
        prompt: "Activate the TD Critic baseline in Actor-Critic view to stabilize learning and cut gradient variance.",
        hint: "Turn on the Critic Baseline toggle and watch the purple Grad Variance Proxy bar plunge while the blue return curve rises.",
        check: (sim: LabR2Sim) => sim.view === "ac" && sim.useBaseline === true,
        progressText: (sim: LabR2Sim) => `View: ${sim.view === "ac" ? "Actor-Critic" : sim.view}, Critic Baseline: ${sim.useBaseline ? "Active" : "Off"}`
      },
      formalization: {
        label: "TD Advantage Actor-Critic Update",
        formula: "\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t), \\quad \\theta \\leftarrow \\theta + \\alpha_\\theta \\delta_t \\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)",
        citations: ["sutton2018rl", "schulman2016gae"]
      },
      microCheck: {
        question: "Why can an Actor-Critic learner subtract a state-dependent Critic baseline $V(s_t)$ from its return estimate without biasing the expected policy gradient direction?",
        options: [
          "Because for any function $b(s)$ that does not depend on action $a$, $\\sum_a \\pi_\\theta(a \\mid s)\\, b(s)\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s) = b(s)\\, \\nabla_\\theta \\sum_a \\pi_\\theta(a \\mid s) = 0$",
          "Because subtracting $V(s_t)$ sets the Critic step size to zero during training",
          "Because baselines convert stochastic softmax policies into deterministic lookup tables",
          "Because subtracting $V(s_t)$ cancels all environment rewards so every state yields zero return"
        ],
        correctIndex: 0,
        hint: "Rewrite $\\pi_\\theta \\nabla_\\theta \\log \\pi_\\theta$ as $\\nabla_\\theta \\pi_\\theta$ and pull $b(s)$ outside the sum over actions $a$.",
        explanation: "Because probabilities over all actions sum to the constant `1`, the gradient of that sum is identically `0`. Multiplying by any state-only baseline $b(s)$ keeps the expected contribution zero, cutting variance without introducing bias."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Bellman Contraction Guarantee",
      kicker: "Theory",
      question: "A warehouse planner starts Value Iteration from an arbitrary random table $V_0(s)$ instead of all zeros. Why does it still converge to the exact same optimal value function $V^*$?",
      options: [
        "Because the Bellman optimality operator is a $\\gamma$-contraction in supremum norm, so it possesses a single unique fixed point from any starting table",
        "Because all transition probabilities sum to zero after the first sweep",
        "Because Value Iteration always reaches exact convergence in exactly one sweep per cell",
        "Because every reward in an MDP must be strictly positive"
      ],
      correctIndex: 0,
      hint: "Recall the Banach fixed-point theorem when $\\gamma < 1$.",
      explanation: "Any contraction mapping on a complete metric space has a unique fixed point that attracts every starting estimate exponentially at rate $\\gamma^k$, regardless of whether $V_0$ starts at zero or random values."
    },
    {
      id: "quiz-2",
      title: "Planning Horizon & Discounting",
      kicker: "Horizon",
      question: "In an infinite-horizon warehouse task with a `-0.04` step penalty, an engineer lowers discount $\\gamma$ from `0.92` to `0.50` and notices the robot stops bothering to navigate around the wall to reach the `+1.0` dock. What mathematical shift explains this?",
      options: [
        "Lowering $\\gamma$ increased the physical slip probability from `0.1` to `0.5`",
        "Lowering $\\gamma$ forced the policy to use Monte Carlo returns instead of Bellman backups",
        "Lowering $\\gamma$ shrank the effective planning horizon $1 / (1 - \\gamma)$ to `2` steps, attenuating the six-step goal reward below accumulated living penalties",
        "Lowering $\\gamma$ made the Bellman operator diverge to infinity"
      ],
      correctIndex: 2,
      hint: "Compute the effective horizon $1 / (1 - \\gamma)$ and compare $\\gamma^6$ at both discount values.",
      explanation: "At $\\gamma = 0.50$, the effective horizon is only `2` steps and a reward six moves away decays by $0.5^6 \\approx 0.016$. The distant dock can no longer outweigh step penalties, making the policy myopic."
    },
    {
      id: "quiz-3",
      title: "Hazard Awareness Under Slippery Transitions",
      kicker: "Dynamics",
      question: "Why does the optimal arrow next to the red `-1.0` hazard pit sometimes point away from the shortest geometric path to the green dock on a slippery floor (`0.8` intended, `0.1` left, `0.1` right)?",
      options: [
        "Because deterministic dynamic programming cannot handle four-way grids",
        "Because Bellman backups average over all probable next cells weighted by $P(s' \\mid s, a)$, penalizing moves whose `10%` sideways slip lands in the hazard",
        "Because living rewards turn positive near walls and hazards",
        "Because greedy policy extraction picks the action with the highest variance"
      ],
      correctIndex: 1,
      hint: "Check how the expected backup $\\sum_{s'} P(s' \\mid s, a) V(s')$ treats a `10%` chance of slipping into `-1.0`.",
      explanation: "Stochastic Bellman backups weight every possible successor by its transition odds. Even a `10%` chance of slipping into `-1.0` subtracts `0.10` expected value immediately, steering the optimal policy along safer detours."
    },
    {
      id: "quiz-4",
      title: "TD(0) Bootstrapping Tradeoff",
      kicker: "Estimators",
      question: "How does one-step TD(0) estimation differ fundamentally from full Monte Carlo estimation when learning state values from noisy robot episodes?",
      options: [
        "TD(0) is strictly unbiased but suffers from infinite sample variance",
        "TD(0) must wait until the episode terminates before performing any update",
        "Monte Carlo ignores observed environment rewards and relies solely on the critic table",
        "TD(0) updates immediately using the critic's own next-state guess $V(s_{t+1})$, trading initial bootstrap bias for much lower variance"
      ],
      correctIndex: 3,
      hint: "Ask what makes TD(0) able to update after a single step and where its orange squared bias comes from.",
      explanation: "TD(0) bootstraps off $r_t + \\gamma V(s_{t+1})$, avoiding the noise of summing an entire future trajectory at the cost of inheriting any error currently present in $V(s_{t+1})$."
    },
    {
      id: "quiz-5",
      title: "GAE Exponential Weighting & Baselines",
      kicker: "Advantage",
      question: "In Generalized Advantage Estimation $\\hat{A}_t^{\\mathrm{GAE}} = \\sum_{l=0}^{\\infty} (\\gamma \\lambda)^l \\delta_{t+l}$, what does raising $\\lambda$ from `0.0` toward `1.0` physically do to the estimator?",
      options: [
        "It directly multiplies the Actor's learning rate by $\\lambda$",
        "It puts heavier weight on deeper multi-step TD residuals, steadily reducing critic bootstrap bias while admitting more multi-step reward variance",
        "It removes the discount factor $\\gamma$ so distant rewards never decay",
        "It disables the state-value baseline $V(s_t)$ so policy gradients become biased"
      ],
      correctIndex: 1,
      hint: "Trace how $(\\gamma \\lambda)^l$ behaves for $l = 1, 2, 3, \\dots$ as $\\lambda$ moves from `0` to `1`.",
      explanation: "Parameter $\\lambda$ exponentially decays future TD residuals. At $\\lambda = 0$ only $\\delta_t$ survives (TD(0)); raising $\\lambda$ includes longer reward horizons that wash out critic errors at the cost of higher variance."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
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
