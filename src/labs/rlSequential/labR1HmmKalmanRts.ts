import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeHmmAndKalmanRts } from "../../sim/dynamicalCausalSeqCore";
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

export interface LabR1Sim {
  view: "hmm" | "kalman";
  obsNoise: number;
  processNoise: number;
  hmmSwitchProb: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "hmm",
  obsNoise: 0.8,
  processNoise: 0.15,
  hmmSwitchProb: 0.18
};

function toSimParams(params: LabParams): LabR1Sim {
  const viewRaw = String(params.view ?? "hmm");
  const view: "hmm" | "kalman" = viewRaw === "kalman" ? "kalman" : "hmm";
  const obsNoise = clamp(Number(params.obsNoise ?? 0.8), 0.2, 1.8);
  const processNoise = clamp(Number(params.processNoise ?? 0.15), 0.02, 0.6);
  const hmmSwitchProb = clamp(Number(params.hmmSwitchProb ?? 0.18), 0.04, 0.5);
  const lastParamsKey = `${view}|${obsNoise.toFixed(3)}|${processNoise.toFixed(3)}|${hmmSwitchProb.toFixed(3)}`;
  return { view, obsNoise, processNoise, hmmSwitchProb, lastParamsKey };
}

function syncSimWithParams(sim: LabR1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabR1Inspector: React.FC<LabInspectorProps<LabR1Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "hmm", label: "Discrete HMM" },
        { key: "kalman", label: "Kalman & RTS" }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `HMM Switch Prob: ${p.hmmSwitchProb.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.04,
        max: 0.5,
        step: 0.02,
        value: p.hmmSwitchProb,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("hmmSwitchProb", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Sensor Noise: ${p.obsNoise.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.2,
        max: 1.8,
        step: 0.1,
        value: p.obsNoise,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("obsNoise", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Process Noise: ${p.processNoise.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.02,
        max: 0.6,
        step: 0.02,
        value: p.processNoise,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("processNoise", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labR1HmmKalmanRts: LabDefinition<LabR1Sim> = {
  slug: "hmm-forward-backward-kalman-rts",
  code: "R.1",
  pillarId: "rl_sequential",
  title: "HMM Forward-Backward, Viterbi, Kalman Filter & RTS Smoother",
  shortTitle: "HMM, Kalman & RTS",
  subtitle: "Discrete alpha-beta message passing and Viterbi decoding alongside linear-Gaussian Kalman filtering and RTS smoothing.",
  tags: ["ML Theory", "Robotics", "Foundational"],
  previewKind: "hmm-kalman",
  controlsSummary: "Switch between discrete HMM trellis and continuous Kalman/RTS views, adjust sensor noise, process noise, and HMM transition rate.",
  landmarkPapers: ["bishop2006prml", "kalman1960filter"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabR1Sim => toSimParams(params),
  resetSim: (sim: LabR1Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "hmm-sticky",
      label: "Sticky HMM",
      description: "Low state transition probability forming persistent latent regimes.",
      params: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "hmm-agile",
      label: "Agile HMM",
      description: "Rapid state transitions and dynamic regime switching.",
      params: { view: "hmm", hmmSwitchProb: 0.42, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "kalman-noisy",
      label: "Noisy Kalman",
      description: "High observation sensor noise requiring aggressive filtering.",
      params: { view: "kalman", obsNoise: 1.4, processNoise: 0.12, hmmSwitchProb: 0.18 }
    },
    {
      id: "kalman-trust-obs",
      label: "Trust Observations",
      description: "Low sensor noise where Kalman tracking hugs noisy measurements tightly.",
      params: { view: "kalman", obsNoise: 0.3, processNoise: 0.4, hmmSwitchProb: 0.18 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Discrete HMM", value: "hmm" },
        { label: "Kalman & RTS", value: "kalman" }
      ]
    },
    {
      kind: "slider",
      key: "hmmSwitchProb",
      label: "HMM Switch Prob",
      min: 0.04,
      max: 0.5,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "hmm") === "hmm"
    },
    {
      kind: "slider",
      key: "obsNoise",
      label: "Sensor Noise",
      min: 0.2,
      max: 1.8,
      step: 0.1
    },
    {
      kind: "slider",
      key: "processNoise",
      label: "Process Noise",
      min: 0.02,
      max: 0.6,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "hmm") === "kalman"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Sequential Chains",
      title: "1. Tracking a Noisy Beacon Across Time",
      body: "Imagine rolling down a dark warehouse while a flaky radio beacon announces your aisle, getting it right only `78%` of the time. Trusting one ping in isolation would make a single glitch look like teleportation. A **Hidden Markov Model (HMM)** solves this by chaining hidden states across time so neighboring pings vote together. Here, $z_t \\in \\{0, 1, 2\\}$ is the robot's hidden zone at tick $t$ (`0` to `9`), and $x_t$ is the noisy beacon reading at that step.\n\nConsecutive steps connect via a **switch probability** $p_{\\mathrm{switch}}$, the chance of leaving the current aisle on one tick. On the left, the `10x3` heatmap displays zone probabilities (`State 0` blue, `State 1` orange, `State 2` green) beneath an orange path. On the right, stacked bars sum to `1.0` below the total log-evidence score. Extending static belief networks from [Lab M.5](#lab=graphical-models-dsep-belief-prop) into time chains, next we see how two exact passes compute these beliefs.",
      callout: "Temporal Markov links connect hidden states across adjacent ticks so noisy pings inform their neighbors.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-2",
      kicker: "Discrete HMMs",
      title: "2. Forward-Backward Message Passing",
      body: "Slide 1 chained hidden zones across ten ticks, but summing over all $3^{10} = 59{,}049$ paths by brute force does not scale. **Forward-backward message passing** computes exact beliefs in two linear sweeps. First, the **forward message** $\\alpha_t(s)$ sweeps from tick `0` to `9`, summarizing what past and present pings say about being in zone $s$ at tick $t$.\n\nMultiplying many small probabilities quickly hits **numerical underflow** (a computer floating-point artifact, not real uncertainty). Rescaling $\\alpha_t$ to sum to `1` at every tick stops underflow, and summing the logarithms of those scale factors gives exact **sequence log-evidence** $\\ln p(x_{1:T})$, scoring how well the model explains all $T = 10$ pings. Next, the **backward message** $\\beta_t(s)$ sweeps from `9` down to `0`, scoring how well future pings support zone $s$. Multiplying them yields the **smoothed marginal** $\\gamma_t(s) \\propto \\alpha_t(s)\\beta_t(s)$. Next, we decode one unbroken path.",
      callout: "Forward-backward smoothing fuses past clues and future lookahead in linear time while rescaling prevents floating-point underflow.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.18, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-3",
      kicker: "Viterbi Decoding",
      title: "3. Max-Sum Sequence Decoding",
      body: "Slide 2 computed each zone's smoothed marginal $\\gamma_t(s)$ at every tick. Surprisingly, picking the tallest bar independently at each tick can assemble a choppy, unlikely route. At switch rate `0.18`, per-step winners hop briefly into State 2 (`0011122100`), even though paying two switch penalties makes that detour less likely overall than staying in State 1 (`0011111100`).\n\n**Viterbi decoding** finds the single highest-probability unbroken path across all ten ticks. Instead of summing routes like the forward pass (**sum-product**), Viterbi keeps only the best incoming route at each cell in log space, a **max-sum recursion** (max-product in probability space). At each cell, it records a **backtracking pointer** to the winning prior zone, then traces backward from tick `9` to `0` to draw the unbroken orange path. At the agile switch rate (`0.35`) shown now, transitions are cheap enough that the path tracks State 2 cleanly. Continuous position and velocity break discrete tables, leading to the Kalman filter next.",
      callout: "Viterbi replaces sums with maximizations and backtracks pointers to recover the single most probable unbroken path.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.35, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-4",
      kicker: "Linear-Gaussian Filtering",
      title: "4. Kalman Filtering and Information Precision",
      body: "Slides 1 through 3 tracked a robot jumping between three aisles. Real rovers move smoothly through continuous space, where tracking position and velocity $(x_t, v_t)$ over `24` ticks (`0` to `23`) makes finite zone tables impossible. In this newly switched **Kalman & RTS** view, the left plot draws true position (green), noisy sensor readings (orange dots), the causal filter (blue), and the backward smoother (purple) with its 95% confidence band. On the right, bars compare `Raw Obs MSE`, `Filter MSE`, and `RTS Smooth MSE` against green ground truth.\n\nFor linear motion with Gaussian noise, the **Kalman filter** tracks belief exactly using only a mean vector and covariance matrix, extending [Lab M.2](#lab=gaussian-precision-exponential-family). Between ticks, unmodeled pushes add **process noise** $Q$, widening predicted variance $P$. When a reading arrives with **sensor noise variance** $R$, the **Kalman gain** $K_t$ acts as a trust weight between `0` and `1` (roughly $P / (P + R)$ in 1D), blending prediction with measurement. Next, we remove causal lag.",
      callout: "The Kalman gain balances predicted state variance P against measurement variance R at every incoming sensor reading.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.15, hmmSwitchProb: 0.18 }
    },
    {
      id: "intro-5",
      kicker: "Acausal Smoothing",
      title: "5. RTS Smoothing for Uncertainty Reduction",
      body: "Slide 4 showed how the blue **causal** Kalman filter cleans up noisy orange pings in real time. Because a causal filter sees only readings collected from tick `0` up to the current tick $t$, it reacts to sudden turns slightly late until later pings pull it onto the new heading. That delay is an estimator latency effect rather than physical lag in the rover itself. Whenever a robot maps a room offline or replays a recorded log, all `24` readings are already available.\n\nThe **Rauch-Tung-Striebel (RTS) smoother** unlocks that future information by running one backward recursion from tick `23` down to tick `0`, just as the backward $\\beta_t$ pass sharpened discrete HMM beliefs on Slide 2. Look at the live trajectory on screen: the purple smoothed curve hugs the green ground truth closely, slashing mean squared error from `0.134` (blue filter) down to `0.022` (purple smoother). Its shaded purple 95% confidence envelope also shrinks dramatically relative to causal filtering. This exact backward smoothing principle powers offline factor-graph SLAM in [Lab 4.5](#lab=ekf-factor-graph-slam), and next you will take direct control of both estimators.",
      callout: "Walking backward from the final tick lets future measurements cancel causal lag and tighten the 95% uncertainty band.",
      presetPatch: { view: "kalman", obsNoise: 0.8, processNoise: 0.15, hmmSwitchProb: 0.18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Discrete HMM Transition Agility",
      body: "Let us test how the HMM transition prior shapes both smoothed beliefs and decoded trajectories from Slides 1 through 3. Right now the model assumes a very sticky robot that rarely changes aisles, so it treats the brief burst of State 2 beacon pings near ticks `5` and `6` as sensor errors. Notice how the orange Viterbi path stays flat inside State 1 (`0011111100`) and sequence log-evidence sits low at `-12.57`, showing that this sticky prior fits the observed beacon stream poorly.\n\nOn the left, watch the `10x3` heatmap cells and the orange Viterbi line. On the right, watch the stacked belief bars and the `Log Evid` score. Adjust the transition control until the HMM enters an agile switching regime where changing aisles is cheap enough for the orange Viterbi trajectory to track the State 2 pings cleanly and lift sequence log-evidence substantially.",
      tryPrompt: "Make the discrete HMM transition model agile enough that it stops suppressing aisle changes, allowing the orange Viterbi path to follow the State 2 pings and boosting sequence log-evidence.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 },
      visibleControls: ["hmmSwitchProb", "obsNoise"],
      visibleLayers: ["hmm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just observed how transition probabilities regulate temporal inertia in a discrete HMM. Increasing the off-diagonal switching entries reduces the log-probability cost of leaving a zone between consecutive ticks. Because the recorded radio stream genuinely visits State 0, State 1, State 2, and returns to State 0, permitting faster regime changes lets the smoothed posterior and backtracking trace honor the State 2 measurements while improving total data likelihood.",
      takeaway: "HMM transition rates set the penalty for changing states, governing whether brief observation bursts are smoothed away as noise or tracked as real regime switches.",
      goal: {
        prompt: "Configure an agile discrete HMM regime where the transition model expects frequent aisle changes and the orange Viterbi trajectory follows the State 2 pings.",
        hint: "Raise the HMM Switch Prob slider so leaving a zone carries a smaller penalty, and watch Log Evid climb while the orange path steps down into State 2.",
        check: (sim: LabR1Sim) => sim.view === "hmm" && sim.hmmSwitchProb >= 0.25,
        progressText: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return `Switch Prob = ${sim.hmmSwitchProb.toFixed(2)}, Log Evid = ${res.hmm.logEvidence.toFixed(2)}, S2 visited: ${res.hmm.viterbiPath.includes(2) ? "Yes" : "No"}`;
        }
      },
      formalization: {
        label: "Forward Alpha Recursion",
        formula: "\\alpha_t(j) = p(x_t \\mid s_t = j) \\sum_i \\alpha_{t-1}(i) A_{ij}",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "While analyzing a warehouse log with an HMM, what information does the backward message $\\beta_t(i)$ carry into the smoothed estimate at time $t$?",
        options: [
          "The initial prior probability of starting the mission in zone $i$ at tick `0`",
          "The conditional probability of seeing all future pings from tick $t+1$ to $T$ if the robot is in zone $i$ at tick $t$",
          "The physical sensor noise variance matrix of the radio beacon",
          "The single highest-scoring Viterbi path leading from tick `0` up to tick $t$"
        ],
        correctIndex: 1,
        hint: "Think about which portion of the observation timeline the backward sweep reads before arriving at step $t$.",
        explanation: "The backward message $\\beta_t(i) = p(x_{t+1:T} \\mid z_t = i)$ summarizes how well every future observation after step $t$ supports being in hidden state $i$ right now. Multiplying it with forward evidence $\\alpha_t(i)$ yields the full smoothed posterior."
      }
    },
    {
      id: "step-2",
      title: "Transition to Continuous Kalman View",
      body: "In Step 1, summing over three discrete aisles took only a tiny `3x3` transition matrix. When a robot drives along a smooth track, however, we need continuous position and velocity $(x_t, v_t)$ instead of coarse aisle IDs, and enumerating every real coordinate in a table is impossible.\n\nRight now the canvas still displays the discrete HMM trellis under an agile transition rate (`0.40`). Switch the workspace into the continuous linear-Gaussian view so you can compare the true green trajectory, noisy orange readings, causal blue Kalman filter, and acausal purple RTS smoother directly on screen.",
      tryPrompt: "Switch from the discrete HMM trellis to the continuous Kalman & RTS view to inspect linear-Gaussian position tracking and smoothing.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.40, obsNoise: 0.8, processNoise: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Continuous Dynamics",
          title: "From Discrete Trellises to Linear-Gaussian State Space",
          body: "In Step 1, our belief over hidden aisles was a short table of three probabilities summing to `1`. Moving to continuous position and velocity replaces that table with a bell-shaped **Gaussian distribution**, summarized completely by a mean vector $\\hat{x}_t$ and an uncertainty covariance matrix $P_t$. This exact summary is why continuous tracking stays fast in real time.\n\nAt each tick, a constant-velocity transition matrix $A$ propagates the old estimate forward, while **process noise covariance** $Q$ adds spread for unmodeled accelerations or wheel slips between measurements. When you switch views next, the left panel renders this 24-step continuous rollout (`0` to `23`) while the right panel compares mean squared error across raw pings, forward filtering, and backward smoothing.",
          callout: "Switching to continuous state space replaces finite probability tables with recursive Gaussian mean and covariance updates."
        }
      ],
      visibleControls: ["view", "obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Changing modes swaps the discrete `10x3` chain for a continuous 2D constant-velocity state-space model tracking position and velocity simultaneously. On the left, you can now visually separate raw sensor scatter (orange) from causal filtering (blue) and acausal smoothing (purple) with its 95% envelope, while the right panel quantifies each method's error against ground truth.",
      takeaway: "Linear-Gaussian state-space models replace discrete HMM tables with recursive Gaussian mean and covariance updates for continuous motion.",
      goal: {
        prompt: "Switch the View Mode to the continuous Kalman & RTS estimator.",
        hint: "Click the Kalman & RTS option in the View Mode selector to leave the discrete HMM trellis.",
        check: (sim: LabR1Sim) => sim.view === "kalman",
        progressText: (sim: LabR1Sim) => `Current view: ${sim.view === "kalman" ? "Kalman & RTS" : "Discrete HMM"}`
      },
      formalization: {
        label: "Kalman State Prediction",
        formula: "\\hat{x}_{t\\mid t-1} = A \\hat{x}_{t-1\\mid t-1}, \\quad P_{t\\mid t-1} = A P_{t-1\\mid t-1} A^T + Q",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "In the Kalman prediction step $P_{t\\mid t-1} = A P_{t-1\\mid t-1} A^T + Q$, why must we add the process noise covariance matrix $Q$ even when the rover starts with a clean initial estimate?",
        options: [
          "To describe the measurement jitter inside the GPS or lidar sensor",
          "To account for unmodeled real-world accelerations, wheel slip, and random disturbances between ticks so uncertainty does not become overconfident",
          "To normalize discrete HMM emission probabilities so they sum to one",
          "To force the backward RTS smoother to match the raw sensor observations"
        ],
        correctIndex: 1,
        hint: "Ask what happens to a constant-velocity model between sensor readings when a real robot hits a bump or changes speed.",
        explanation: "Process noise $Q$ represents physical disturbances and unmodeled accelerations during motion. Adding $Q$ widens predicted covariance $P_{t\\mid t-1}$ so the filter stays receptive to new measurements instead of growing overconfident in an idealized motion model."
      }
    },
    {
      id: "step-3",
      title: "Sensor Precision & Kalman Gain",
      body: "Now that we are inside the continuous Kalman & RTS view, let us see how sensor quality controls tracking error. Right now sensor jitter is severe (`Raw Obs MSE` sits at `2.249`), scattering orange dots wildly away from the green curve. Because the filter recognizes that measurements are unreliable, it relies conservatively on its motion prediction, leaving `Filter MSE` elevated at `0.427`.\n\nImagine upgrading the rover from a noisy budget receiver to a crisp high-precision sensor. Adjust the measurement precision control until the orange dots tighten closely around the green ground truth and the filter enters a high-accuracy tracking regime with `Filter MSE` well below `0.10`. Watch how the Kalman gain shifts trust onto incoming pings and shrinks all three MSE bars together.",
      tryPrompt: "Upgrade sensor precision so the orange readings hug the green path and the Kalman filter reaches a tight tracking regime with Filter MSE below `0.10`.",
      presetPatch: { view: "kalman", obsNoise: 1.5, processNoise: 0.15, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sensor Precision",
          title: "Balancing Observation Trust and Prior Dynamics",
          body: "Whenever a new sensor ping $y_t$ arrives, the Kalman filter compares it against its predicted position $H\\hat{x}_{t\\mid t-1}$. That gap is called the **innovation** (how surprised the filter is by the new reading). Its total expected variance is the **innovation covariance** $S = H P_{t\\mid t-1} H^T + R$, which in 1D simply adds predicted variance $P$ and sensor variance $R$.\n\nThe **Kalman gain** $K_t$ divides predicted uncertainty by $S$, creating an optimal trust weight between `0` and `1`. When measurement variance $R$ shrinks relative to $P$, the gain climbs toward `1` and the filter hugs each clean ping closely. When $R$ grows large, the gain falls toward `0` so the filter ignores wild sensor scatter and coasts smoothly on its motion model.",
          callout: "Kalman gain acts as an automatic precision ratio, shifting trust toward whichever source has smaller variance."
        }
      ],
      visibleControls: ["obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just tuned the precision balance inside the Kalman gain equation. Lowering measurement noise shrinks the sensor variance term $R$ inside the innovation denominator $S = P + R$, which simultaneously tightens raw observation scatter and increases the optimal gain weight assigned to fresh readings. As a result, both the causal blue filter and purple RTS smoother lock onto the green curve with minimal squared error.",
      takeaway: "Cleaner sensors reduce measurement variance R, raising the Kalman gain so the filter trusts fresh readings and tracks the true trajectory closely.",
      goal: {
        prompt: "Improve measurement precision in Kalman & RTS view until Filter MSE drops below `0.10`.",
        hint: "Reduce the Sensor Noise control so the orange dots cluster near the green curve and watch Filter MSE on the right panel fall below `0.10`.",
        check: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return sim.view === "kalman" && sim.obsNoise <= 0.6 && res.kalman.filterMse < 0.25;
        },
        progressText: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return `Raw MSE = ${res.kalman.rawMse.toFixed(3)}, Filter MSE = ${res.kalman.filterMse.toFixed(3)}, Smooth MSE = ${res.kalman.smoothMse.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Kalman Gain Equation",
        formula: "K_t = P_{t\\mid t-1} H^T (H P_{t\\mid t-1} H^T + R)^{-1}",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "Suppose you install an ultra-precise laser rangefinder whose measurement noise variance $R$ approaches zero while motion prediction variance $P$ stays positive. How does the 1D Kalman gain $K_t = P / (P + R)$ behave?",
        options: [
          "It drops to `0`, forcing the filter to ignore the laser completely",
          "It approaches `1`, telling the update to trust the precise measurement almost completely",
          "It turns negative to subtract motion drift from future steps",
          "It diverges to infinity and breaks the Gaussian covariance update"
        ],
        correctIndex: 1,
        hint: "Plug $R \\to 0$ into the ratio $P / (P + R)$ while keeping $P > 0$.",
        explanation: "When sensor noise variance $R$ shrinks toward zero, the innovation variance $P + R$ reduces to $P$, so $K_t = P / P = 1$. The update therefore sets the posterior state directly to the virtually noiseless measurement."
      }
    },
    {
      id: "step-4",
      title: "RTS Smoothing & Dynamic Coupling",
      body: "Step 3 showed how measurement precision controls the forward filter. Now ask how strongly the robot's physics ties one tick to the next, and how that affects the backward RTS smoother. Right now the motion model expects heavy unpredictable velocity jolts at every tick, loosening the cross-time link between consecutive steps. Even so, look at the right panel: `RTS Smooth MSE` (`0.037`) already beats causal `Filter MSE` (`0.211`) because the backward pass pools future pings.\n\nWhat happens when the rover moves more smoothly with far smaller unmodeled disturbances? Tighten the motion-model disturbance control so neighboring ticks become strongly coupled through the smoother gain, visibly constricting the shaded purple 95% confidence band and trimming `RTS Smooth MSE` even further.",
      tryPrompt: "Tighten the motion disturbance model so consecutive ticks couple strongly across time, narrowing the purple 95% RTS confidence band and lowering RTS Smooth MSE.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.45, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Acausal Smoothing",
          title: "How Future Lookahead Reaches Backward Through Dynamics",
          body: "Because a causal forward filter sees only pings up to tick $t$, it cannot tell whether an unusual reading is a random glitch or the start of a real turn until later readings arrive. Offline, the **Rauch-Tung-Striebel (RTS) smoother** walks backward from tick `23` down to `0` to share those later clues with earlier steps.\n\nAt each backward step, the **smoother gain** $G_t = P_{t\\mid t} A^T P_{t+1\\mid t}^{-1}$ decides how much tomorrow's refined estimate corrects today's state. Notice the predicted covariance $P_{t+1\\mid t} = A P_{t\\mid t} A^T + Q$ in the inverse: when process noise $Q$ is huge, tomorrow's state is weakly linked to today's, so $G_t$ shrinks. When motion is smooth and $Q$ is small, strong dynamic coupling lets future measurements reach further backward and squeeze the purple 95% uncertainty band tighter.",
          callout: "Lower process noise strengthens cross-time correlation, letting the backward RTS pass share future pings further back in time."
        }
      ],
      visibleControls: ["processNoise", "obsNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just saw how process covariance $Q$ governs the reach of acausal smoothing. Reducing unmodeled motion noise shrinks $P_{t+1\\mid t}$, which amplifies the cross-time correlation encoded in the smoother gain $G_t$. Because the constant-velocity link between consecutive ticks is now tighter, later measurements inform earlier states more effectively, pinching the purple 95% envelope and cutting smoothed error.",
      takeaway: "Stronger dynamic coupling between steps amplifies the RTS smoother gain, allowing future measurements to tighten past uncertainty bands even further.",
      goal: {
        prompt: "Strengthen cross-time dynamic coupling in Kalman & RTS view so the motion model expects smooth dynamics and the purple 95% RTS envelope tightens.",
        hint: "Lower the Process Noise slider until the purple uncertainty ribbon constricts noticeably and RTS Smooth MSE drops toward `0.031` or below.",
        check: (sim: LabR1Sim) => sim.view === "kalman" && sim.processNoise <= 0.16,
        progressText: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return `Filter MSE = ${res.kalman.filterMse.toFixed(3)}, RTS Smooth MSE = ${res.kalman.smoothMse.toFixed(3)}`;
        }
      },
      formalization: {
        label: "RTS Smoother Gain",
        formula: "G_t = P_{t\\mid t} A^T P_{t+1\\mid t}^{-1}, \\quad \\hat{x}_{t\\mid T} = \\hat{x}_{t\\mid t} + G_t(\\hat{x}_{t+1\\mid T} - \\hat{x}_{t+1\\mid t})",
        citations: ["bishop2006prml", "kalman1960filter"]
      },
      microCheck: {
        question: "Why does the offline RTS smoother achieve strictly lower estimation variance than the causal forward Kalman filter on interior time steps $0 < t < T$?",
        options: [
          "It runs extra random restarts until one curve happens to touch the ground truth",
          "It conditions each past state on both past and future observations via a backward recursion, reducing estimator lag and uncertainty",
          "It deletes sensor noise variance $R$ from the measurements before running the filter",
          "It replaces the continuous state space with a three-state discrete HMM table"
        ],
        correctIndex: 1,
        hint: "Compare which observations $y_{1:t}$ versus $y_{1:T}$ each estimator is allowed to use when estimating state $x_t$.",
        explanation: "A causal filter computes $p(x_t \\mid y_{1:t})$, while the RTS smoother computes $p(x_t \\mid y_{1:T})$. Conditioning on extra future observations $y_{t+1:T}$ can only decrease or preserve posterior variance, eliminating forward lag on recorded trajectories."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Preventing Forward-Pass Underflow",
      kicker: "Message Passing",
      question: "During a long `1{,}000`-step HMM forward pass, multiplying transition and emission probabilities directly causes every $\\alpha_t(s)$ entry to round to `0.0` in floating-point memory. How does the standard forward-backward algorithm fix this without losing exact sequence log-evidence?",
      options: [
        "It adds a constant positive offset to every probability at each tick so numbers never shrink",
        "It normalizes $\\alpha_t$ to sum to `1` at every tick and sums the logarithms of the normalizing factors to obtain exact $\\ln p(x_{1:T})$",
        "It switches from discrete probabilities to a continuous Kalman filter after step `10`",
        "It replaces the forward sum with Viterbi maximization so no multiplications occur"
      ],
      correctIndex: 1,
      hint: "Remember that multiplying many numbers in $(0, 1)$ is a computer precision artifact, and each step's normalizer is $c_t = p(x_t \\mid x_{1:t-1})$.",
      explanation: "Rescaling $\\alpha_t$ by $c_t = \\sum_s \\tilde{\\alpha}_t(s)$ at each tick keeps values in a healthy numerical range, while $\\sum_t \\ln c_t = \\ln \\prod_t p(x_t \\mid x_{1:t-1}) = \\ln p(x_{1:T})$ recovers the exact log-evidence."
    },
    {
      id: "quiz-2",
      title: "Viterbi vs Per-Step Marginal Winners",
      kicker: "Decoding",
      question: "In our `10`-step warehouse HMM with switch probability `0.18`, picking the highest smoothed marginal $\\arg\\max_s \\gamma_t(s)$ at each tick yields `0011122100`, whereas Viterbi decoding outputs `0011111100`. Why do they disagree?",
      options: [
        "Viterbi maximizes the joint probability of an entire unbroken path (penalizing extra transitions), whereas marginal winners optimize each single step independently",
        "Forward-backward smoothing ignores the sensor emission probabilities on ticks `5` and `6`",
        "Viterbi uses only past observations and cannot see ticks `7` through `9`",
        "Marginal smoothing only works for continuous Gaussian states and fails on discrete zones"
      ],
      correctIndex: 0,
      hint: "Compare optimizing one single global trajectory versus picking the locally most likely state at each tick separately.",
      explanation: "Forward-backward uses sum-product to find per-step marginals $\\gamma_t(s)$, which can assemble locally popular states whose transitions are costly together. Viterbi uses max-sum over the full chain to find the single globally most probable unbroken sequence."
    },
    {
      id: "quiz-3",
      title: "Kalman Gain Under Severe Sensor Noise",
      kicker: "Estimation",
      question: "A drone's GPS receiver suddenly experiences heavy multipath interference, causing sensor noise variance $R$ to spike far above predicted state variance $P$. How does a properly tuned Kalman filter react?",
      options: [
        "The Kalman gain climbs toward `1` so the drone snaps directly onto each noisy GPS reading",
        "The Kalman gain turns negative to cancel out the multipath bias",
        "The Kalman gain shrinks toward `0`, causing the estimator to lean primarily on its motion prediction until clean readings return",
        "The filter automatically disables process noise $Q$ so covariance drops to zero"
      ],
      correctIndex: 2,
      hint: "Look at the denominator $H P_{t\\mid t-1} H^T + R$ of the Kalman gain when $R$ grows huge.",
      explanation: "Because $R$ sits in the denominator of $K_t = P_{t\\mid t-1} H^T (H P_{t\\mid t-1} H^T + R)^{-1}$, huge sensor variance pushes $K_t$ toward zero. The filter therefore protects the estimate from erratic spikes by relying on its prior motion dynamics."
    },
    {
      id: "quiz-4",
      title: "Causal Lag vs Acausal RTS Smoothing",
      kicker: "Smoothing",
      question: "When reconstructing a recorded robot trajectory offline after a test run finishes, why is the RTS smoother run backward from $t = T - 1$ down to `0` instead of running a second forward pass?",
      options: [
        "A forward pass already includes future observations, so a second forward pass would double-count them",
        "Backward recursion is the only way to handle linear constant-velocity dynamics",
        "Running backward removes the need to ever compute a forward Kalman filter first",
        "The final filtered state at $t = T$ already incorporates all measurements $y_{1:T}$, so sweeping backward propagates that future information to every earlier step"
      ],
      correctIndex: 3,
      hint: "Ask which single time step already knows the entire observation sequence once the forward Kalman pass ends.",
      explanation: "At the final tick $T$, the forward filtered estimate $\\hat{x}_{T\\mid T}$ already conditions on all data $y_{1:T}$. Sweeping backward from $T - 1$ down to `0` transfers that future information into every prior state via the smoother gain $G_t$."
    },
    {
      id: "quiz-5",
      title: "Discrete HMM vs Linear-Gaussian State Space",
      kicker: "Foundations",
      question: "Both discrete HMMs and Kalman/RTS models share the exact same chain graph $z_0 \\to z_1 \\to \\dots \\to z_T$ with observations $x_t$ attached at each tick. What core modeling assumption changes when moving from an HMM to a Kalman filter?",
      options: [
        "Kalman filters drop the Markov property so each state depends directly on all past states",
        "The hidden state switches from a finite discrete category table to a continuous vector with linear dynamics and Gaussian noise",
        "Kalman filters forbid backward smoothing passes because continuous integrals never close",
        "HMMs require continuous sensor readings whereas Kalman filters only accept discrete pings"
      ],
      correctIndex: 1,
      hint: "Compare how belief is parameterized in the `10x3` zone heatmap versus the continuous position-velocity tracker.",
      explanation: "Both models are Markov chains with noisy observations, but HMMs maintain probability vectors over finitely many discrete states while Kalman/RTS models track continuous state vectors using closed-form Gaussian means and covariances."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Markov Factorizations & Discrete Emission Likelihoods",
      category: "theory",
      markdown:
        "A discrete Hidden Markov Model defines a joint distribution over latent states $z_{1:T}$ and observations $x_{1:T}$ by combining an initial prior $\\pi(z_1)$, a transition matrix $A_{ij} = p(z_t = j \\mid z_{t-1} = i)$, and an emission likelihood $p(x_t \\mid z_t)$. Because each $z_t$ depends only on $z_{t-1}$ and each $x_t$ depends only on $z_t$, the chain satisfies conditional independence across past and future given the present state. In our 3-zone warehouse, $A$ puts $1 - p_{\\mathrm{switch}}$ on the diagonal and splits $p_{\\mathrm{switch}}/2$ onto each off-diagonal move.",
      formula: "p(z_{1:T}, x_{1:T}) = p(z_1) p(x_1 \\mid z_1) \\prod_{t=2}^T p(z_t \\mid z_{t-1}) p(x_t \\mid z_t)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Scaled Forward-Backward Recursion & Exact Log-Evidence",
      category: "theory",
      markdown:
        "Direct evaluation of $\\alpha_t(j) = p(x_t \\mid z_t = j) \\sum_i \\alpha_{t-1}(i) A_{ij}$ underflows IEEE-754 doubles exponentially fast as $T$ grows because every step multiplies probabilities strictly less than `1`. Rescaling $\\hat{\\alpha}_t(j) = \\alpha_t(j) / c_t$ with $c_t = \\sum_j \\alpha_t(j) = p(x_t \\mid x_{1:t-1})$ keeps $\\hat{\\alpha}_t$ normalized to `1` at every tick. Using the same $c_t$ factors to rescale $\\hat{\\beta}_t$ preserves the exact marginal identity $\\gamma_t(j) = \\hat{\\alpha}_t(j)\\hat{\\beta}_t(j)$ while yielding exact sequence log-evidence $\\ln p(x_{1:T}) = \\sum_{t=1}^T \\ln c_t$.",
      formula: "\\ln p(x_{1:T}) = \\sum_{t=1}^T \\ln c_t, \\quad \\gamma_t(j) = \\hat{\\alpha}_t(j)\\hat{\\beta}_t(j)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Viterbi Dynamic Programming vs Marginal MAP Decoding",
      category: "theory",
      markdown:
        "Marginal MAP decoding picks $\\arg\\max_s \\gamma_t(s)$ independently at every tick, minimizing expected Hamming error (number of wrong individual ticks) even if the stitched sequence has zero transition probability. Viterbi decoding instead solves $\\arg\\max_{z_{1:T}} \\ln p(z_{1:T}, x_{1:T})$ in $O(T K^2)$ time by storing log-scores $\\omega_t(j) = \\ln p(x_t \\mid z_t = j) + \\max_i [\\omega_{t-1}(i) + \\ln A_{ij}]$ along with argmax pointers $\\psi_t(j)$. Because $\\ln$ is strictly monotonic, log-space max-sum avoids underflow completely and guarantees the globally optimal trajectory.",
      formula: "\\omega_t(j) = \\ln p(x_t \\mid z_t = j) + \\max_i \\left(\\omega_{t-1}(i) + \\ln A_{ij}\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Linear-Gaussian State Space & Precision-Form Kalman Update",
      category: "architecture",
      markdown:
        "For continuous linear dynamics $x_t = A x_{t-1} + w_t$ with $w_t \\sim \\mathcal{N}(0, Q)$ and observations $y_t = H x_t + v_t$ with $v_t \\sim \\mathcal{N}(0, R)$, Gaussians remain closed under linear transformation and conditioning. In precision (information) form, the measurement update adds sensor precision directly onto prior precision: $P_{t\\mid t}^{-1} = P_{t\\mid t-1}^{-1} + H^T R^{-1} H$. Applying the Woodbury matrix identity converts that precision sum into the classic Kalman gain form $K_t = P_{t\\mid t-1} H^T (H P_{t\\mid t-1} H^T + R)^{-1}$, proving optimality in minimum mean squared error.",
      formula: "P_{t\\mid t}^{-1} = P_{t\\mid t-1}^{-1} + H^T R^{-1} H",
      citations: ["kalman1960filter", "barfoot2017"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Rauch-Tung-Striebel Acausal Smoothing & Factor-Graph Equivalence",
      category: "systems",
      markdown:
        "On a linear-Gaussian chain, running the forward Kalman filter followed by the backward RTS pass computes the exact same posterior marginals and means as solving the giant block-tridiagonal batch least-squares problem across all $T$ poses simultaneously. That algebraic equivalence bridges classic sequential filtering and modern sparse factor-graph SLAM: forward filtering corresponds to Cholesky elimination moving forward in time, while the RTS backward pass is back-substitution returning refined smoothed poses and shrunk covariances $P_{t\\mid T} \\preceq P_{t\\mid t}$.",
      formula: "P_{t\\mid T} = P_{t\\mid t} + G_t (P_{t+1\\mid T} - P_{t+1\\mid t}) G_t^T",
      citations: ["barfoot2017", "dellaert2017fg"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Expected State Dwell Time & Baum-Welch Learning",
      category: "theory",
      markdown:
        "In a symmetric discrete HMM with self-transition probability $a_{ii} = 1 - p_{\\mathrm{switch}}$, the duration spent in a single state before switching follows a geometric distribution with expected dwell time $\\mathbb{E}[D] = 1 / p_{\\mathrm{switch}}$. At $p_{\\mathrm{switch}} = 0.06$, the prior expects roughly `16.7` consecutive ticks per zone, strongly penalizing brief excursions into State 2. In practice, unknown transition matrices $A$ and emission tables are learned directly from unlabeled sequences using the Baum-Welch (EM) algorithm, which maximizes $\\ln p(x_{1:T})$ using pairwise smoothed posteriors $\\xi_t(i, j)$.",
      formula: "\\mathbb{E}[D_i] = \\frac{1}{1 - A_{ii}} = \\frac{1}{p_{\\mathrm{switch}}}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Constant-Velocity Kinematic Model & Discretized Process Noise",
      category: "architecture",
      markdown:
        "Tracking 1D position and velocity with state $x_t = [p_t, v_t]^T$ uses the upper-triangular transition matrix $A = [[1, \\Delta t], [0, 1]]$. Even though velocity is unobserved directly (since $H = [1, 0]$ measures only position), the off-diagonal covariance term $\\mathrm{Cov}(p_t, v_t)$ inside $P_t$ couples position innovations directly into velocity corrections. Without that cross-covariance term, a position-only sensor could never infer how fast the rover is moving or anticipate where it will be at the next tick.",
      formula: "A = \\begin{bmatrix} 1 & \\Delta t \\\\ 0 & 1 \\end{bmatrix}, \\quad H = \\begin{bmatrix} 1 & 0 \\end{bmatrix}",
      citations: ["kalman1960filter", "barfoot2017"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Computational Complexity: Discrete Trellis vs Continuous Covariance",
      category: "systems",
      markdown:
        "A discrete HMM requires $O(T K^2)$ operations for $K$ states, which explodes exponentially if you discretize a $d$-dimensional continuous space into $M$ bins per axis ($K = M^d$). By exploiting linear-Gaussian closure, the Kalman filter tracks a $d$-dimensional continuous state in $O(T d^3)$ time without any grid discretization. The tradeoff is unimodality: a single Gaussian cannot represent multi-peaked ambiguity (such as identical hallway doors), which is why Lab R.4 introduces nonparametric particle filters.",
      formula: "\\text{HMM: } O(T K^2) \\quad \\text{vs.} \\quad \\text{Kalman: } O(T d^3)",
      citations: ["bishop2006prml", "kalman1960filter"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Joseph-Form Covariance Update for Numerical Stability",
      category: "systems",
      markdown:
        "Textbook derivations often write the covariance update as $P_{t\\mid t} = (I - K_t H) P_{t\\mid t-1}$. On finite-precision embedded flight controllers, subtracting two nearly equal matrices can break symmetry or produce tiny negative eigenvalues when $R$ is very small. Production robotics stacks instead use the algebraically equivalent **Joseph stabilized form**, which adds two symmetric positive-semidefinite terms so $P_{t\\mid t}$ stays strictly symmetric positive-definite even under aggressive high-precision sensor updates.",
      formula: "P_{t\\mid t} = (I - K_t H) P_{t\\mid t-1} (I - K_t H)^T + K_t R K_t^T",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Steady-State Algebraic Riccati Solution & Noise Ratio Q/R",
      category: "theory",
      markdown:
        "For time-invariant $(A, H, Q, R)$ that are observable and controllable, the Kalman covariance $P_{t\\mid t-1}$ converges rapidly to the unique positive-definite fixed point of the **Discrete Algebraic Riccati Equation (DARE)**. Remarkably, the steady-state Kalman gain depends only on the dimensionless signal-to-noise ratio between process covariance $Q$ and sensor variance $R$: scaling both $Q$ and $R$ by the same factor leaves $K_\\infty$ unchanged, while shrinking $R$ alone lifts $K_\\infty$ toward measurement dominance.",
      formula: "P_\\infty = A \\left(P_\\infty - P_\\infty H^T (H P_\\infty H^T + R)^{-1} H P_\\infty\\right) A^T + Q",
      citations: ["kalman1960filter", "barfoot2017"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Derivation of the RTS Backward Gain via Conditional Gaussians",
      category: "theory",
      markdown:
        "Because the joint distribution of $(x_t, x_{t+1})$ conditioned on past data $y_{1:t}$ is Gaussian with cross-covariance $\\mathrm{Cov}(x_t, x_{t+1} \\mid y_{1:t}) = P_{t\\mid t} A^T$, conditioning $x_t$ on $x_{t+1}$ yields the linear regression coefficient $G_t = P_{t\\mid t} A^T P_{t+1\\mid t}^{-1}$. By the Markov property, $x_t$ is conditionally independent of future observations $y_{t+1:T}$ given $x_{t+1}$. Integrating over the already-smoothed posterior $p(x_{t+1} \\mid y_{1:T})$ produces the exact RTS mean and covariance recurrences without touching raw observations $y_t$ a second time.",
      formula: "p(x_t \\mid y_{1:T}) = \\int p(x_t \\mid x_{t+1}, y_{1:t})\\, p(x_{t+1} \\mid y_{1:T})\\, dx_{t+1}",
      citations: ["bishop2006prml", "barfoot2017"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Fixed-Lag Smoothing & Online-Offline Latency Tradeoffs",
      category: "systems",
      markdown:
        "Full RTS smoothing requires waiting until the final tick $T$, which is ideal for offline mapping and dataset curation but unacceptable for closed-loop balancing or high-speed drones. When process noise $Q$ is small, the smoother gain products $G_t G_{t+1} \\cdots G_{t+L}$ decay exponentially with lag $L$. **Fixed-lag smoothing** exploits that decay by running the backward pass only $L$ steps behind real time (often $L = 5$ to $15$ ticks), capturing almost all of the variance reduction of full RTS at bounded latency.",
      formula: "\\hat{x}_{t\\mid t+L} \\approx \\hat{x}_{t\\mid T} \\quad \\text{once } \\|G_t G_{t+1} \\cdots G_{t+L}\\| \\ll 1",
      citations: ["barfoot2017", "dellaert2017fg"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabR1Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: clamp(panels.left.x + panels.left.w - 38, panels.left.x + 24, panels.left.x + panels.left.w - 18),
        y: clamp(panels.left.y + panels.left.h - 14, panels.left.y + 32, panels.left.y + panels.left.h - 12),
        radius: 10,
        label: "drag noise"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR1Sim) => {
    if (handleId === "sim-handle") {
      const nextObs = Number(clamp(sim.obsNoise + pointer.dx * 0.005, 0.2, 1.8).toFixed(3));
      sim.obsNoise = nextObs;
      pointer.setParam?.("obsNoise", Number(nextObs.toFixed(2)));
      if (sim.view === "hmm") {
        const nextSwitch = Number(clamp(sim.hmmSwitchProb - pointer.dy * 0.002, 0.04, 0.5).toFixed(3));
        sim.hmmSwitchProb = nextSwitch;
        pointer.setParam?.("hmmSwitchProb", Number(nextSwitch.toFixed(2)));
      } else {
        const nextProc = Number(clamp(sim.processNoise - pointer.dy * 0.002, 0.02, 0.6).toFixed(3));
        sim.processNoise = nextProc;
        pointer.setParam?.("processNoise", Number(nextProc.toFixed(2)));
      }
      sim.lastParamsKey = `${sim.view}|${sim.obsNoise.toFixed(3)}|${sim.processNoise.toFixed(3)}|${sim.hmmSwitchProb.toFixed(3)}`;
    }
  },

  getHud: (sim: LabR1Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeHmmAndKalmanRts({
      obsNoise: sim.obsNoise,
      processNoise: sim.processNoise,
      hmmSwitchProb: sim.hmmSwitchProb
    });
    if (sim.view === "hmm") {
      return [
        { label: "View Mode", value: "Discrete HMM", tone: "blue" },
        { label: "Switch Prob", value: sim.hmmSwitchProb.toFixed(2), tone: "orange" },
        { label: "Log Evidence", value: res.hmm.logEvidence.toFixed(2), tone: "purple" },
        { label: "Viterbi Final", value: `State ${res.hmm.viterbiPath[res.hmm.viterbiPath.length - 1]}`, tone: "green" }
      ];
    } else {
      return [
        { label: "View Mode", value: "Kalman & RTS", tone: "blue" },
        { label: "Sensor Noise", value: sim.obsNoise.toFixed(2), tone: "orange" },
        { label: "Filter MSE", value: res.kalman.filterMse.toFixed(3), tone: "purple" },
        { label: "Smooth MSE", value: res.kalman.smoothMse.toFixed(3), tone: "green" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabR1Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeHmmAndKalmanRts({
      obsNoise: sim.obsNoise,
      processNoise: sim.processNoise,
      hmmSwitchProb: sim.hmmSwitchProb
    });

    if (sim.view === "hmm") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "HMM Posterior Heatmap & Viterbi", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Posterior State-Belief & Evidence", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: 10 x 3 smoothed posterior heatmap + Viterbi path
      ctx.save();
      const T_hmm = res.hmm.gamma.length;
      const numStates = 3;
      const topPad = isCompact ? 6 : 12;
      const botPad = isCompact ? 20 : 26;
      const leftPad = isCompact ? 38 : 46;
      const rightPad = 10;
      const availW = Math.max(40, left.w - leftPad - rightPad);
      const availH = Math.max(30, left.h - topPad - botPad);
      const cellW = availW / T_hmm;
      const cellH = availH / numStates;
      const gridX = left.x + leftPad;
      const gridY = left.y + topPad;

      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const stateColors = ["42, 120, 214", "235, 104, 52", "27, 175, 122"];
      for (let t = 0; t < T_hmm; t++) {
        for (let s = 0; s < numStates; s++) {
          const x = gridX + t * cellW;
          const y = gridY + s * cellH;
          const val = res.hmm.gamma[t][s];

          ctx.fillStyle = `rgba(${stateColors[s]}, ${Math.max(0.1, val).toFixed(3)})`;
          ctx.fillRect(x, y, Math.max(1, cellW - 1), Math.max(1, cellH - 1));

          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.5;
          ctx.strokeRect(x, y, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
        }
      }

      // Draw Viterbi path overlay
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = isCompact ? 2.0 : 2.5;
      ctx.beginPath();
      for (let t = 0; t < T_hmm; t++) {
        const s = res.hmm.viterbiPath[t];
        const x = gridX + t * cellW + cellW * 0.5;
        const y = gridY + s * cellH + cellH * 0.5;
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Time steps t (0..9)", gridX, left.y + left.h - 6);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let s = 0; s < numStates; s++) {
        ctx.fillText(isCompact ? `S${s}` : `State ${s}`, gridX - 6, gridY + s * cellH + cellH * 0.5);
      }
      ctx.restore();

      // Right panel: Posterior state-belief stacked bar chart + Log-Evidence readout
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 10;
      const rw = Math.max(40, right.w - 20);
      const headerY = right.y + (isRightCompact ? 12 : 16);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(`Log Evid: ${res.hmm.logEvidence.toFixed(2)}`, rx, headerY);

      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Switch: ${sim.hmmSwitchProb.toFixed(2)}`, rx + rw, headerY);

      const showLegend = right.h >= 120;
      const chartTop = headerY + (isRightCompact ? 8 : 12);
      const chartBotPad = showLegend ? 26 : 16;
      const chartH = Math.max(24, right.y + right.h - chartTop - chartBotPad);
      const chartLeft = rx + (isRightCompact ? 20 : 26);
      const chartW = Math.max(30, rx + rw - chartLeft);

      // Background and gridlines
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(chartLeft, chartTop, chartW, chartH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(chartLeft, chartTop, chartW, chartH);

      // Y axis labels (0 and 1)
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("1.0", chartLeft - 3, chartTop + 4);
      ctx.fillText("0.0", chartLeft - 3, chartTop + chartH - 3);

      // Stacked posterior bars for t = 0..9
      const barColors = [PALETTE.blue, PALETTE.orange, PALETTE.green];
      const slotW = chartW / T_hmm;
      const barW = Math.max(4, slotW * 0.68);
      for (let t = 0; t < T_hmm; t++) {
        const bx = chartLeft + t * slotW + (slotW - barW) * 0.5;
        let accY = chartTop + chartH;
        for (let s = 0; s < numStates; s++) {
          const p = res.hmm.gamma[t][s];
          const segH = p * chartH;
          accY -= segH;
          ctx.fillStyle = barColors[s];
          ctx.fillRect(bx, accY, barW, Math.max(0.5, segH));
        }
        // Step tick
        if (!isRightCompact || t % 2 === 0) {
          ctx.fillStyle = PALETTE.sub;
          ctx.font = "8px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(String(t), bx + barW * 0.5, chartTop + chartH + 2);
        }
      }

      if (showLegend) {
        const legY = right.y + right.h - 6;
        const labels = ["S0", "S1", "S2"];
        let lx = chartLeft;
        ctx.font = "9px sans-serif";
        ctx.textBaseline = "alphabetic";
        for (let s = 0; s < 3; s++) {
          ctx.fillStyle = barColors[s];
          ctx.fillRect(lx, legY - 7, 8, 8);
          ctx.fillStyle = PALETTE.sub;
          ctx.textAlign = "left";
          ctx.fillText(labels[s], lx + 11, legY);
          lx += 34;
        }
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Kalman Filter & RTS Trajectory", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Tracking Performance MSE", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const T_k = res.kalman.truePos.length;
      const topPad = isCompact ? 8 : 12;
      const botPad = isCompact ? 20 : 26;
      const leftPad = isCompact ? 28 : 34;
      const rightPad = 10;
      const plotW = Math.max(40, left.w - leftPad - rightPad);
      const plotH = Math.max(30, left.h - topPad - botPad);
      const plotX = left.x + leftPad;
      const plotY = left.y + topPad;

      let minP = Infinity;
      let maxP = -Infinity;
      for (let t = 0; t < T_k; t++) {
        const band = 1.96 * Math.sqrt(res.kalman.smoothVar[t]);
        minP = Math.min(
          minP,
          res.kalman.truePos[t],
          res.kalman.observations[t],
          res.kalman.filterPos[t],
          res.kalman.smoothPos[t] - band
        );
        maxP = Math.max(
          maxP,
          res.kalman.truePos[t],
          res.kalman.observations[t],
          res.kalman.filterPos[t],
          res.kalman.smoothPos[t] + band
        );
      }
      const rangeP = Math.max(1e-3, maxP - minP);

      const getX = (t: number) => plotX + (t / (T_k - 1)) * plotW;
      const getY = (val: number) => plotY + plotH - ((val - minP) / rangeP) * plotH;

      // Y-axis ticks for trajectory plot
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(maxP.toFixed(1), plotX - 4, plotY + 4);
      if (plotH >= 38) {
        ctx.fillText(((minP + maxP) * 0.5).toFixed(1), plotX - 4, plotY + plotH * 0.5);
      }
      ctx.fillText(minP.toFixed(1), plotX - 4, plotY + plotH - 3);

      // Clip trajectory plot inside plot box
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX - 2, plotY - 2, plotW + 4, plotH + 4);
      ctx.clip();

      // Draw uncertainty band for smoothVar
      const yMinBand = plotY;
      const yMaxBand = plotY + plotH;
      ctx.fillStyle = "rgba(124, 58, 237, 0.15)";
      ctx.beginPath();
      for (let t = 0; t < T_k; t++) {
        const x = getX(t);
        const yTop = clamp(getY(res.kalman.smoothPos[t] + 1.96 * Math.sqrt(res.kalman.smoothVar[t])), yMinBand, yMaxBand);
        if (t === 0) ctx.moveTo(x, yTop);
        else ctx.lineTo(x, yTop);
      }
      for (let t = T_k - 1; t >= 0; t--) {
        const x = getX(t);
        const yBot = clamp(getY(res.kalman.smoothPos[t] - 1.96 * Math.sqrt(res.kalman.smoothVar[t])), yMinBand, yMaxBand);
        ctx.lineTo(x, yBot);
      }
      ctx.closePath();
      ctx.fill();

      // True position (green)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let t = 0; t < T_k; t++) {
        const x = getX(t);
        const y = getY(res.kalman.truePos[t]);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Noisy observations (orange dots)
      ctx.fillStyle = PALETTE.orange;
      for (let t = 0; t < T_k; t++) {
        const x = getX(t);
        const y = getY(res.kalman.observations[t]);
        ctx.beginPath();
        ctx.arc(x, y, isCompact ? 2.4 : 3.0, 0, Math.PI * 2);
        ctx.fill();
      }

      // Filter position (blue)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let t = 0; t < T_k; t++) {
        const x = getX(t);
        const y = getY(res.kalman.filterPos[t]);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Smooth position (purple)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let t = 0; t < T_k; t++) {
        const x = getX(t);
        const y = getY(res.kalman.smoothPos[t]);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Time steps t (0..23)", plotX, left.y + left.h - 6);
      ctx.restore();

      // Right panel: MSE comparison bars bounded strictly inside right rect
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const availH = Math.max(40, right.h - 10);
      const titleH = isRightCompact ? 16 : 22;
      const showFooter = availH >= 148;
      const footerH = showFooter ? 30 : 0;
      const slotH = clamp(Math.floor((availH - titleH - footerH) / 3), 18, 36);
      const barH = clamp(Math.floor(slotH * 0.36), 5, 13);

      let ry = right.y + (isRightCompact ? 13 : 16);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 10px sans-serif" : "600 11px sans-serif";
      ctx.fillText("Mean Squared Error", rx, ry);
      ry += titleH - 6;

      const maxMse = 3.5;
      const bars = [
        { label: "Raw Obs MSE", val: res.kalman.rawMse, color: PALETTE.orange },
        { label: "Filter MSE", val: res.kalman.filterMse, color: PALETTE.blue },
        { label: "RTS Smooth MSE", val: res.kalman.smoothMse, color: PALETTE.purple }
      ];

      for (const b of bars) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.38));
        const barY = labelY + 3;
        const bw = b.val < 1e-9 ? 0 : Math.min(rw, clamp(b.val / maxMse, 0, 1) * rw);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(b.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(b.val.toFixed(3), rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        if (bw > 0) {
          ctx.fillStyle = b.color;
          ctx.fillRect(rx, barY, bw, barH);
        }

        ry += slotH;
      }

      if (rw >= 60 && ry + 8 < right.y + right.h) {
        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.fillText("0", rx, ry - 2);
        ctx.textAlign = "center";
        ctx.fillText("1.75", rx + rw * 0.5, ry - 2);
        ctx.textAlign = "right";
        ctx.fillText("3.5", rx + rw, ry - 2);
        ctx.textBaseline = "alphabetic";
      }

      if (showFooter) {
        ctx.textAlign = "left";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.fillText(`R = ${sim.obsNoise.toFixed(2)}  |  Q = ${sim.processNoise.toFixed(2)}`, rx, ry + 15);
      }
      ctx.restore();
    }

    const handles = labR1HmmKalmanRts.getHandles
      ? labR1HmmKalmanRts.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabR1Inspector
};
