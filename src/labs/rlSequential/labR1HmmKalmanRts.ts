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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: HMM, Kalman & RTS",
      body: "Imagine rolling down a dark warehouse while a flaky radio beacon announces your aisle, getting it right only `78%` of the time. Trusting one ping in isolation makes a single glitch look like teleportation. In this lab, you will explore how robots fuse noisy measurements across time: first across discrete aisles with **Hidden Markov Models** (`HMM`s) and **Viterbi** decoding, then across continuous motion with **Kalman filtering** and backward **RTS smoothing**.",
      callout: "Discrete alpha-beta message passing and Viterbi decoding alongside linear-Gaussian Kalman filtering and RTS smoothing.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Sequential Chains",
      title: "1. Tracking a Noisy Beacon Across Time",
      body: "An `HMM` chains hidden zones $z_t \\in \\{0, 1, 2\\}$ across ticks $t = 0 \\dots 9$ so neighboring pings $x_t$ vote together. Its joint probability factors cleanly into local transitions and sensor emissions: $p(z_{1:T}, x_{1:T}) = p(z_1)p(x_1 \\mid z_1)\\prod_{t=2}^T p(z_t \\mid z_{t-1})p(x_t \\mid z_t)$. Consecutive steps link via **switch probability** $p_{\\mathrm{switch}}$, the chance of leaving the current aisle on one tick (splitting $p_{\\mathrm{switch}}/2$ onto each other aisle).\n\nOn the left, the `10x3` heatmap displays zone probabilities (`State 0` blue, `State 1` orange, `State 2` green) beneath an orange decoded path. On the right, stacked bars sum to `1.0` below the total log-evidence score. Extending static belief networks from [Lab M.5](#lab=graphical-models-dsep-belief-prop) into time chains, next we compute these beliefs in linear time.",
      callout: "Temporal Markov links factor the full trajectory into local transition and emission steps so noisy pings inform their neighbors.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-2",
      kicker: "Discrete HMMs",
      title: "2. Forward-Backward Message Passing",
      body: "Slide 1 chained hidden zones across ten ticks. Try the naive approach first: sum over every possible path, all $3^{10} = 59{,}049$ of them! On a 100-tick log, $3^{100}$ exceeds the atoms in the universe. **Forward-backward message passing** computes exact marginals in linear $O(T K^2)$ time using two sweeps.\n\nFirst, the **forward message** $\\alpha_t(j) = p(x_t \\mid z_t = j)\\sum_i \\alpha_{t-1}(i) A_{ij}$ sweeps from tick `0` to `9` using transition matrix $A_{ij} = p(z_t = j \\mid z_{t-1} = i)$, summarizing what past and present pings say about zone $j$. Multiplying many small probabilities triggers **numerical underflow** (a floating-point artifact, not real uncertainty), so we rescale $\\alpha_t$ to sum to `1` at every tick via $c_t = \\sum_j \\tilde{\\alpha}_t(j)$; summing $\\sum_t \\ln c_t$ gives exact **sequence log-evidence** $\\ln p(x_{1:T})$.\n\nSecond, the **backward message** $\\beta_t(i)$ sweeps from `9` down to `0`, scoring how future pings support zone $i$. Multiplying both gives the **smoothed marginal** $\\gamma_t(i) \\propto \\alpha_t(i)\\beta_t(i)$. Next, we decode one unbroken path.",
      callout: "Forward-backward smoothing fuses past clues and future lookahead in linear time while rescaling prevents floating-point underflow.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.18, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-3",
      kicker: "Viterbi Decoding",
      title: "3. Max-Sum Sequence Decoding",
      body: "Slide 2 computed each zone's smoothed marginal $\\gamma_t(s)$ at every tick. Surprisingly, picking the tallest bar independently at each tick can stitch together a choppy, unlikely route! At switch rate `0.18`, per-step winners hop briefly into State 2 (`0011122100`), even though paying two switch penalties makes that detour less likely jointly than staying in State 1 (`0011111100`).\n\n**Viterbi decoding** finds the single highest-probability unbroken path across all ten ticks. Instead of summing incoming routes like the forward pass (**sum-product**), Viterbi keeps only the single strongest predecessor in log space via the **max-sum recursion** $\\omega_t(j) = \\ln p(x_t \\mid z_t = j) + \\max_i [\\omega_{t-1}(i) + \\ln A_{ij}]$.\n\nRecording each winning predecessor index and backtracking from tick `9` to `0` traces the unbroken orange path. At the agile switch rate (`0.35`) shown now, transitions are cheap enough to track State 2 cleanly. Continuous position and velocity break finite tables, leading to the Kalman filter next.",
      callout: "Viterbi replaces sums with maximizations and backtracks pointers to recover the single most probable unbroken path.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.35, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-4",
      kicker: "Linear-Gaussian Filtering",
      title: "4. Kalman Filtering and Information Precision",
      body: "Slides 1 through 3 tracked a robot jumping between three aisles. Real rovers glide smoothly through continuous space, where tracking position and velocity $(x_t, v_t)$ over `24` ticks (`0` to `23`) makes finite zone tables impossible. In this newly switched **Kalman & RTS** view, the left plot draws true position (green), noisy sensor readings $y_t$ (orange dots), the causal filter (blue), and the backward smoother (purple) with its `95%` confidence band. Right bars compare `Raw Obs MSE`, `Filter MSE`, and `RTS Smooth MSE`.\n\nFor linear motion with Gaussian noise, the **Kalman filter** tracks belief exactly using only a mean vector $\\hat{x}_t$ and covariance matrix $P_t$, extending [Lab M.2](#lab=gaussian-precision-exponential-family). Between ticks, unmodeled pushes add **process noise** $Q$, widening predicted variance $P$.\n\nWhen reading $y_t$ arrives with **sensor variance** $R$, the **Kalman gain** $K_t$ (roughly $P / (P + R)$ in 1D) blends prediction and measurement via $\\hat{x}_{t\\mid t} = \\hat{x}_{t\\mid t-1} + K_t(y_t - H\\hat{x}_{t\\mid t-1})$. Gut-check the limits: tiny sensor noise ($R \\to 0$) sends $K_t \\to 1$ to trust the ping; huge noise ($R \\to \\infty$) sends $K_t \\to 0$ to ignore it. Next, we remove causal lag.",
      callout: "The Kalman gain balances predicted state variance $P$ against measurement variance $R$ at every incoming sensor reading.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.15, hmmSwitchProb: 0.18 }
    },
    {
      id: "intro-5",
      kicker: "Acausal Smoothing",
      title: "5. RTS Smoothing for Uncertainty Reduction",
      body: "Slide 4 showed the blue **causal** Kalman filter cleaning up noisy orange pings in real time. Because a causal filter sees only readings from tick `0` up to tick $t$, it reacts to sudden turns slightly late until later pings pull it onto the new heading. That delay is an estimator latency effect, not physical lag in the rover itself. Whenever a robot maps a room offline or replays a log, all `24` readings are already on hand.\n\nThe **Rauch-Tung-Striebel (`RTS`) smoother** unlocks those future clues with one backward pass from tick `23` down to `0`, refining each filtered state via $\\hat{x}_{t\\mid T} = \\hat{x}_{t\\mid t} + G_t(\\hat{x}_{t+1\\mid T} - \\hat{x}_{t+1\\mid t})$ with **smoother gain** $G_t = P_{t\\mid t} A^T P_{t+1\\mid t}^{-1}$.\n\nLook at the live trajectory: the purple smoothed curve hugs green truth, slashing error from `0.134` (blue filter) to `0.022` (purple smoother) while pinching the `95%` band. This backward smoothing principle powers offline factor-graph SLAM in [Lab 4.5](#lab=ekf-factor-graph-slam), and now you will test both estimators directly.",
      callout: "Walking backward from the final tick lets future measurements cancel causal lag and tighten the 95% uncertainty band.",
      presetPatch: { view: "kalman", obsNoise: 0.8, processNoise: 0.15, hmmSwitchProb: 0.18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Discrete HMM Transition Agility",
      body: "Slides 1 through 3 introduced how an HMM's transition prior balances inertia against incoming observations. At this starting configuration (`Switch Prob = 0.06`), the orange Viterbi path stays flat inside State 1 (`0011111100`), ignoring the State 2 beacon pings near ticks `5` and `6`, while sequence log-evidence sits low at `-12.57`.\n\nAn engineer inspects those flat orange segments and claims the State 2 pings must be isolated radio glitches, insisting that no reasonable transition prior can track State 2 while improving overall data log-evidence. Test that claim on the live `10x3` trellis and right-hand `Log Evid` score to see whether a different transition regime refutes it.",
      tryPrompt: "Falsify the engineer's claim by finding a discrete HMM transition regime where the orange Viterbi trajectory visits State 2 and sequence log-evidence climbs substantially.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 },
      visibleControls: ["hmmSwitchProb", "obsNoise"],
      visibleLayers: ["hmm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the glitch hypothesis and saw how transition probabilities govern temporal inertia in an HMM. Increasing $p_{\\mathrm{switch}}$ shrinks the off-diagonal switching penalty $-\\ln(p_{\\mathrm{switch}}/2)$ and drops expected dwell time $1 / p_{\\mathrm{switch}}$ from `16.7` ticks to `4` ticks or fewer. Because the recorded radio stream genuinely visits States 0, 1, 2, and back to 0, relaxing the sticky prior lets Viterbi backtrack cleanly through State 2 while raising sequence log-evidence above `-10.5`. The honest tradeoff is chattering: pushing $p_{\\mathrm{switch}}$ too high causes the tracker to chase genuine single-tick sensor glitches.",
      takeaway: "HMM transition rates set the log-penalty for changing states, deciding whether brief observation bursts are smoothed away as glitches or tracked as real regime switches.",
      goal: {
        prompt: "Find a discrete HMM transition regime where the orange Viterbi path tracks State 2 and sequence log-evidence improves markedly.",
        hint: "In the Viterbi log-score $\\omega_t(j) = \\ln p(x_t \\mid z_t = j) + \\max_i[\\omega_{t-1}(i) + \\ln A_{ij}]$, what happens to the off-diagonal switching cost $\\ln A_{ij}$ when the prior allows more frequent aisle changes?",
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
        question: "A student computing smoothed marginals $\\gamma_t(i) \\propto \\alpha_t(i)\\beta_t(i)$ argues that multiplying $\\alpha_t(i)$ and $\\beta_t(i)$ must double-count the current observation $x_t$ at tick $t$. What is the flaw in their argument?",
        options: [
          "Forward message $\\alpha_t(i)$ excludes $x_t$, so only $\\beta_t(i)$ ever uses the current ping.",
          "Forward message $\\alpha_t(i) = p(x_{1:t}, z_t = i)$ includes $x_t$, whereas backward message $\\beta_t(i) = p(x_{t+1:T} \\mid z_t = i)$ conditions strictly on strictly future pings from $t+1$ to $T$.",
          "Both $\\alpha_t(i)$ and $\\beta_t(i)$ include $x_t$, and dividing by $c_t$ cancels the extra copy.",
          "HMM observations $x_t$ are conditionally independent of hidden states $z_t$ once rescaled."
        ],
        correctIndex: 1,
        hint: "Which range of observation ticks appears inside $\\alpha_t(i)$ versus $\\beta_t(i)$ in the forward-backward factorization?",
        explanation: "By construction, $\\alpha_t(i) = p(x_{1:t}, z_t = i)$ incorporates observations up to and including $x_t$, while $\\beta_t(i) = p(x_{t+1:T} \\mid z_t = i)$ summarizes only strictly future observations $x_{t+1:T}$. Given $z_t$, past-and-present is conditionally independent of the future, so their product equals $p(x_{1:T}, z_t = i)$ with zero double-counting."
      }
    },
    {
      id: "step-2",
      title: "Transition to Continuous Kalman View",
      body: "In Step 1, summing over three discrete aisles required only a tiny `3x3` transition table. When a rover drives along a smooth corridor, however, we must track continuous position and velocity $(x_t, v_t)$ rather than coarse zone labels, and discretizing every continuous coordinate into a table scales poorly.\n\nRight now the workspace still displays the discrete `10x3` HMM trellis under an agile transition rate (`0.40`). Enter the continuous linear-Gaussian estimator view to inspect how a single recursive mean and covariance replace finite tables across `24` continuous time steps.",
      tryPrompt: "Switch to the continuous linear-Gaussian estimator view to compare noisy readings, causal Kalman filtering, and backward RTS smoothing.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.40, obsNoise: 0.8, processNoise: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Continuous Dynamics",
          title: "From Discrete Trellises to Linear-Gaussian State Space",
          body: "In Step 1, our belief over hidden aisles was a short table of three probabilities summing to `1`. Moving to continuous position and velocity replaces that table with a bell-shaped **Gaussian distribution**, summarized completely by a mean vector $\\hat{x}_t$ and an uncertainty covariance matrix $P_t$. This exact parametric closure is why continuous tracking stays fast in real time.\n\nAt each tick, a constant-velocity transition matrix $A$ propagates the old estimate forward via $\\hat{x}_{t\\mid t-1} = A\\hat{x}_{t-1\\mid t-1}$, while **process noise covariance** $Q$ adds spread via $P_{t\\mid t-1} = A P_{t-1\\mid t-1} A^T + Q$ for unmodeled accelerations or wheel slips. Next, enter the continuous view to inspect this `24`-step rollout (`0` to `23`) alongside raw, filtered, and smoothed MSE bars.",
          callout: "Switching to continuous state space replaces finite probability tables with recursive Gaussian mean and covariance updates."
        }
      ],
      visibleControls: ["view", "obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Switching modes replaces the `10x3` discrete chain with a continuous 2D constant-velocity state-space model tracking position and velocity simultaneously. On the left, you can now separate raw orange sensor scatter from the causal blue Kalman filter and acausal purple RTS smoother with its 95% confidence envelope, while the right bars quantify each estimator's MSE against green ground truth. The key engineering tradeoff is unimodality: a single Gaussian scales as $O(T d^3)$ instead of exponential grid tables, but it cannot represent multi-peaked ambiguity.",
      takeaway: "Linear-Gaussian state-space models replace discrete HMM tables with recursive Gaussian mean and covariance updates for continuous motion.",
      goal: {
        prompt: "Switch the View Mode to the continuous Kalman & RTS estimator.",
        hint: "Which View Mode replaces the finite `3`-state trellis with a continuous Gaussian mean and covariance tracker over `24` ticks?",
        check: (sim: LabR1Sim) => sim.view === "kalman",
        progressText: (sim: LabR1Sim) => `Current view: ${sim.view === "kalman" ? "Kalman & RTS" : "Discrete HMM"}`
      },
      formalization: {
        label: "Kalman State Prediction",
        formula: "\\hat{x}_{t\\mid t-1} = A \\hat{x}_{t-1\\mid t-1}, \\quad P_{t\\mid t-1} = A P_{t-1\\mid t-1} A^T + Q",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "An engineer sets process noise covariance $Q = 0$ in a constant-velocity Kalman filter, reasoning that the rover's nominal speed is nearly constant so zero $Q$ should give the tightest possible estimate. What failure develops over time if the rover actually undergoes small unmodeled accelerations?",
        options: [
          "The Kalman gain climbs to `1.0`, making the filter trace raw sensor noise identically.",
          "Predicted covariance $P_{t\\mid t-1}$ shrinks steadily toward zero, driving Kalman gain $K_t \\to 0$ so the overconfident filter ignores new measurements and drifts away from reality.",
          "The innovation covariance $S = H P_{t\\mid t-1} H^T + R$ becomes negative and flips the velocity sign.",
          "The backward RTS smoother automatically reconstructs $Q$ from the raw observations."
        ],
        correctIndex: 1,
        hint: "If $Q = 0$, what happens to $P_{t\\mid t-1}$ and $K_t = P_{t\\mid t-1}H^T(H P_{t\\mid t-1}H^T + R)^{-1}$ after dozens of measurement updates?",
        explanation: "With $Q = 0$, each measurement shrinks covariance $P$ monotonically toward zero, which drives $K_t \\to 0$. The filter grows completely overconfident in its idealized constant-velocity model, stops listening to incoming measurements, and suffers classic filter divergence whenever real motion deviates."
      }
    },
    {
      id: "step-3",
      title: "Sensor Precision & Kalman Gain",
      body: "Now that we are inside the continuous **Kalman & RTS** view, examine how measurement noise shapes filter accuracy. At this baseline (`Raw Obs MSE = 2.249`), orange sensor dots scatter wildly around the green trajectory and causal `Filter MSE` sits high at `0.427`.\n\nA teammate notices that `Filter MSE` is already five times smaller than `Raw Obs MSE` and claims that because the constant-velocity model (`Process Noise = 0.15`) smooths out noise anyway, changing sensor variance $R$ cannot push `Filter MSE` below `0.10`. Test their claim on the live tracker and find a measurement-precision regime that drives `Filter MSE` cleanly below `0.10`.",
      tryPrompt: "Falsify the teammate's claim in Kalman & RTS view by finding a measurement-precision regime where causal Filter MSE drops below `0.10`.",
      presetPatch: { view: "kalman", obsNoise: 1.5, processNoise: 0.15, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sensor Precision",
          title: "Balancing Observation Trust and Prior Dynamics",
          body: "Whenever a new sensor ping $y_t$ arrives, the Kalman filter compares it against its predicted position $H\\hat{x}_{t\\mid t-1}$. That gap is called the **innovation** (how surprised the filter is by the new reading). Its total expected variance is the **innovation covariance** $S = H P_{t\\mid t-1} H^T + R$, which in 1D simply adds predicted variance $P$ and sensor variance $R$.\n\nThe **Kalman gain** $K_t = P_{t\\mid t-1} H^T S^{-1}$ divides predicted uncertainty by $S$, creating an optimal trust weight between `0` and `1` (roughly $P / (P + R)$ in 1D). Because $K_t$ adapts automatically to the precision ratio between motion prediction and sensor readings, next you will test how strongly measurement variance $R$ actually governs steady-state tracking error.",
          callout: "Kalman gain acts as an automatic precision ratio, shifting trust toward whichever source has smaller variance."
        }
      ],
      visibleControls: ["obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the teammate's claim by tuning the precision balance inside the Kalman gain equation. Lowering measurement noise shrinks sensor variance $R$ in the innovation covariance $S = H P_{t\\mid t-1} H^T + R$, which simultaneously tightens orange observation scatter and lifts the optimal gain $K_t$ assigned to fresh readings. Both causal `Filter MSE` (dropping from `0.427` to `0.081` or lower) and acausal `RTS Smooth MSE` fall sharply. The systems tradeoff is miscalibration: under-reporting $R$ in software without actually having a cleaner sensor causes the filter to chase raw measurement jitter.",
      takeaway: "Cleaner sensors shrink measurement variance R, raising Kalman gain K so the filter trusts fresh readings and cuts tracking MSE sharply.",
      goal: {
        prompt: "Reach a measurement-precision regime in Kalman & RTS view where causal Filter MSE drops below `0.10`.",
        hint: "In the 1D steady-state precision update $P_{\\mathrm{post}}^{-1} = P_{\\mathrm{pred}}^{-1} + R^{-1}$, how does changing measurement variance $R$ alter both raw scatter and posterior variance?",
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
        question: "In a steady-state linear-Gaussian Kalman filter, suppose you quadruple BOTH process noise $Q \\to 4Q$ and sensor noise $R \\to 4R$ simultaneously. A teammate predicts that because sensor noise quadrupled, the steady-state Kalman gain $K_\\infty$ must drop by a factor of four. What actually happens?",
        options: [
          "The steady-state Kalman gain $K_\\infty$ drops by `4x` while posterior covariance $P_\\infty$ stays unchanged.",
          "Both $P_\\infty$ and $S_\\infty$ scale linearly by `4x`, so the factor of `4` cancels and the steady-state Kalman gain $K_\\infty$ stays completely unchanged.",
          "The Kalman gain $K_\\infty$ quadruples because process noise $Q$ dominates the numerator.",
          "The Riccati equation diverges whenever $Q$ and $R$ are scaled together."
        ],
        correctIndex: 1,
        hint: "Substitute $Q' = 4Q$, $R' = 4R$, and trial solution $P' = 4P_\\infty$ into $K_\\infty = P_\\infty H^T (H P_\\infty H^T + R)^{-1}$; what happens to the factor of `4`?",
        explanation: "Scaling both $Q$ and $R$ by a positive constant $c = 4$ scales the Discrete Algebraic Riccati fixed point linearly ($P_\\infty' = 4 P_\\infty$). Inside $K_\\infty' = (4 P_\\infty) H^T (4 H P_\\infty H^T + 4 R)^{-1}$, the factor of `4` cancels identically, leaving $K_\\infty$ unchanged even though posterior error variance quadruples."
      }
    },
    {
      id: "step-4",
      title: "RTS Smoothing & Dynamic Coupling",
      body: "Step 3 showed how sensor precision shapes the forward filter. Now examine what governs the backward **RTS smoother**. At this starting configuration (`Process Noise = 0.45`, `Raw Obs MSE = 0.999`), causal `Filter MSE` sits at `0.211` while backward `RTS Smooth MSE` already sits lower at `0.037`.\n\nA colleague sees that low `0.037` smoothed error and claims that because the offline RTS smoother already uses all `24` sensor pings, its shaded purple 95% confidence band and `RTS Smooth MSE` depend only on measurement noise $R$ and are insensitive to motion-model process noise $Q$. Test their claim on the live trajectory by finding a motion-noise regime that visibly constricts the purple 95% band and trims `RTS Smooth MSE` further.",
      tryPrompt: "Falsify the colleague's claim in Kalman & RTS view by finding a motion-noise regime that visibly tightens the purple 95% RTS envelope and lowers RTS Smooth MSE below `0.032`.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.45, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Acausal Smoothing",
          title: "How Future Lookahead Reaches Backward Through Dynamics",
          body: "Because a causal forward filter sees only pings up to tick $t$, it cannot tell whether an unusual reading is a random glitch or the start of a real turn until later readings arrive. Offline, the **Rauch-Tung-Striebel (RTS) smoother** walks backward from tick `23` down to `0` to share those later clues with earlier steps.\n\nAt each backward step, the **smoother gain** $G_t = P_{t\\mid t} A^T P_{t+1\\mid t}^{-1}$ decides how much tomorrow's refined estimate corrects today's state via $\\hat{x}_{t\\mid T} = \\hat{x}_{t\\mid t} + G_t(\\hat{x}_{t+1\\mid T} - \\hat{x}_{t+1\\mid t})$. Notice that $P_{t+1\\mid t} = A P_{t\\mid t} A^T + Q$ sits inside the inverse of $G_t$, linking process noise $Q$ directly to backward information flow. Next, test whether $Q$ actually changes the RTS uncertainty band.",
          callout: "The RTS smoother gain $G_t$ depends directly on predicted covariance $P_{t+1\\mid t} = A P_{t\\mid t} A^T + Q$, coupling future pings back across time."
        }
      ],
      visibleControls: ["processNoise", "obsNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the claim that RTS uncertainty depends only on sensor noise $R$. Lowering process noise covariance $Q$ shrinks predicted covariance $P_{t+1\\mid t} = A P_{t\\mid t} A^T + Q$, which increases the cross-time correlation encoded in smoother gain $G_t = P_{t\\mid t} A^T P_{t+1\\mid t}^{-1}$. Stronger dynamic coupling lets future observations reach further backward in time, visibly pinching the purple 95% envelope and cutting `RTS Smooth MSE` from `0.037` to `0.031` or below. The engineering tradeoff is model mismatch: setting $Q$ below real unmodeled accelerations will make the smoother over-smooth genuine sharp turns.",
      takeaway: "Process noise Q controls cross-time correlation inside the RTS smoother gain G, governing how far backward future observations can tighten past uncertainty.",
      goal: {
        prompt: "Find a motion-noise regime in Kalman & RTS view where stronger dynamic coupling visibly tightens the purple 95% RTS band and reduces RTS Smooth MSE.",
        hint: "In the RTS smoother gain $G_t = P_{t\\mid t} A^T (A P_{t\\mid t} A^T + Q)^{-1}$, how does changing process noise covariance $Q$ affect how strongly state $x_{t+1}$ informs $x_t$?",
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
        question: "Consider the extreme limit where process noise grows arbitrarily large ($Q \\to \\infty$) between ticks. How does the RTS smoother gain $G_t = P_{t\\mid t} A^T (A P_{t\\mid t} A^T + Q)^{-1}$ behave, and what does the RTS smoothed estimate become?",
        options: [
          "$G_t \\to I$, so the RTS smoother ignores all current pings and copies the final state $\\hat{x}_{T\\mid T}$ backward.",
          "$G_t \\to 0$, so the RTS smoother collapses back to the causal forward Kalman filter $\\hat{x}_{t\\mid t}$ because future states carry zero information about the present.",
          "$G_t$ diverges to infinity, causing smoothed variance $P_{t\\mid T}$ to turn negative.",
          "$G_t$ stays constant because $Q$ cancels out of the backward recursion."
        ],
        correctIndex: 1,
        hint: "Look at the inverse matrix $(A P_{t\\mid t} A^T + Q)^{-1}$ inside $G_t$ as $Q$ grows unboundedly large; what happens to the correction term $G_t(\\hat{x}_{t+1\\mid T} - \\hat{x}_{t+1\\mid t})$?",
        explanation: "As $Q \\to \\infty$, consecutive states become independent random jumps, driving $(A P_{t\\mid t} A^T + Q)^{-1} \\to 0$ and $G_t \\to 0$. With zero dynamic link between tick $t$ and tick $t+1$, future measurements $y_{t+1:T}$ tell you nothing new about $x_t$, so $\\hat{x}_{t\\mid T} = \\hat{x}_{t\\mid t}$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Preventing Forward-Pass Underflow",
      kicker: "Message Passing",
      question: "During a `1{,}000`-step HMM forward pass, multiplying probabilities directly causes $\\alpha_t(s)$ to underflow to `0.0`. A teammate proposes adding a tiny floor $+10^{-6}$ to every $\\alpha_t(s)$ at each tick instead of rescaling. Why does their fix fail while scaled forward-backward succeeds?",
      options: [
        "Adding $+10^{-6}$ shifts every state upward asymmetrically and corrupts exact posteriors and log-evidence, whereas normalizing by $c_t = \\sum_s \\tilde{\\alpha}_t(s)$ preserves ratios and yields exact $\\ln p(x_{1:T}) = \\sum_t \\ln c_t$.",
        "Adding $+10^{-6}$ makes probabilities larger than `1` on the first tick, causing immediate overflow.",
        "Rescaling by $c_t$ changes the Markov transition matrix $A$ into a continuous Gaussian kernel.",
        "Normalized forward messages $\\hat{\\alpha}_t$ eliminate the need for a backward pass $\\beta_t$."
      ],
      correctIndex: 0,
      hint: "Does adding a constant preserve probability ratios across states, and what does the normalizer $c_t = p(x_t \\mid x_{1:t-1})$ sum to in log space?",
      explanation: "Adding an arbitrary floor distorts relative state probabilities and destroys exact marginal likelihood. Dividing $\\tilde{\\alpha}_t$ by $c_t = \\sum_s \\tilde{\\alpha}_t(s) = p(x_t \\mid x_{1:t-1})$ keeps all entries well-scaled while preserving exact ratios and recovering exact sequence log-evidence $\\ln p(x_{1:T}) = \\sum_{t=1}^T \\ln c_t$."
    },
    {
      id: "quiz-2",
      title: "Viterbi vs Per-Step Marginal Winners",
      kicker: "Decoding",
      question: "Suppose a 3-state HMM forbids direct jumps from State 0 to State 2 ($A_{02} = 0$). A colleague claims picking the highest smoothed marginal $\\arg\\max_s \\gamma_t(s)$ at every tick can never output a `0 -> 2` jump because $A_{02} = 0$. What is the flaw in their claim?",
      options: [
        "Smoothed marginals $\\gamma_t(s)$ ignore transition matrix $A$ entirely during forward-backward.",
        "Per-step marginal MAP optimizes each tick independently by summing over all paths, so State 0 can win at tick $t$ and State 2 can win at tick $t+1$ via different intermediate paths, whereas Viterbi maximizes joint path probability and can never pick an impossible $A_{02} = 0$ step.",
        "Viterbi decoding can also output `0 -> 2` because log-space maximization ignores zero entries.",
        "Per-step marginals and Viterbi always output the identical sequence whenever $A$ contains zeros."
      ],
      correctIndex: 1,
      hint: "In Viterbi, what log-score does an impossible transition $\\ln(A_{02}) = \\ln(0) = -\\infty$ contribute to a joint path versus summing separate paths in $\\gamma_t(s)$?",
      explanation: "Each marginal $\\gamma_t(s)$ sums probability over all valid paths passing through $s$ at tick $t$, so locally popular states at adjacent ticks can stitch together a globally impossible transition ($0 \\to 2$). Viterbi maximizes $\\ln p(z_{1:T}, x_{1:T})$ jointly, assigning $-\\infty$ to any $A_{ij} = 0$ jump and guaranteeing a valid unbroken path."
    },
    {
      id: "quiz-3",
      title: "Numerical 1D Kalman Update",
      kicker: "Estimation",
      question: "A 1D rover's Kalman filter predicts position $\\hat{x}_{t\\mid t-1} = 4.0\\text{ m}$ with predicted variance $P = 0.20\\text{ m}^2$. A noisy beacon reads $y_t = 5.0\\text{ m}$ with sensor noise variance $R = 0.80\\text{ m}^2$. What are the Kalman gain $K_t$, updated mean $\\hat{x}_{t\\mid t}$, and updated variance $P_{t\\mid t}$?",
      options: [
        "$K_t = 0.80$, $\\hat{x}_{t\\mid t} = 4.8\\text{ m}$, $P_{t\\mid t} = 0.04\\text{ m}^2$",
        "$K_t = 0.50$, $\\hat{x}_{t\\mid t} = 4.5\\text{ m}$, $P_{t\\mid t} = 0.10\\text{ m}^2$",
        "$K_t = 0.20$, $\\hat{x}_{t\\mid t} = 4.2\\text{ m}$, $P_{t\\mid t} = 0.16\\text{ m}^2$",
        "$K_t = 0.25$, $\\hat{x}_{t\\mid t} = 4.25\\text{ m}$, $P_{t\\mid t} = 0.20\\text{ m}^2$"
      ],
      correctIndex: 2,
      hint: "Evaluate $K_t = P/(P+R)$, $\\hat{x}_{t\\mid t} = \\hat{x}_{t\\mid t-1} + K_t(y_t - \\hat{x}_{t\\mid t-1})$, and $P_{t\\mid t} = (1 - K_t)P$ with $P = 0.20$ and $R = 0.80$; which option matches all three?",
      explanation: "With $P = 0.20$ and $R = 0.80$, $K_t = 0.20 / (0.20 + 0.80) = 0.20$. The innovation is $y_t - \\hat{x}_{t\\mid t-1} = 1.0\\text{ m}$, giving $\\hat{x}_{t\\mid t} = 4.0 + 0.20(1.0) = 4.2\\text{ m}$ and posterior variance $P_{t\\mid t} = (1 - 0.20)(0.20) = 0.16\\text{ m}^2$."
    },
    {
      id: "quiz-4",
      title: "Markov Structure of the RTS Backward Pass",
      kicker: "Smoothing",
      question: "A robotics engineer notices that the RTS backward update $\\hat{x}_{t\\mid T} = \\hat{x}_{t\\mid t} + G_t(\\hat{x}_{t+1\\mid T} - \\hat{x}_{t+1\\mid t})$ never reads the raw sensor measurements $y_{t+1:T}$ directly, and suspects it must be an approximation. Why is the RTS recursion exact without touching $y_t$ a second time?",
      options: [
        "Because RTS smoothing ignores sensor noise variance $R$ during the backward pass.",
        "Because the forward filter discards all measurements before tick $T$, leaving only dynamics $A$.",
        "Because RTS is actually a first-order linearization that drops future measurement terms.",
        "Because by the Markov property, $x_t$ is conditionally independent of future observations $y_{t+1:T}$ given $x_{t+1}$, so all future sensor information already flows through the smoothed next state $\\hat{x}_{t+1\\mid T}$."
      ],
      correctIndex: 3,
      hint: "In the chain $x_t \\to x_{t+1} \\to \\dots \\to x_T$, once you condition on $x_{t+1}$, do future observations $y_{t+1:T}$ provide any additional path to $x_t$?",
      explanation: "In a Markov state-space chain, $x_{t+1}$ d-separates $x_t$ from all future observations $y_{t+1:T}$. Integrating $p(x_t \\mid x_{t+1}, y_{1:t}) p(x_{t+1} \\mid y_{1:T})$ over $x_{t+1}$ therefore transfers 100% of future measurement evidence backward using only stored forward means, covariances, and $G_t$."
    },
    {
      id: "quiz-5",
      title: "Complexity Scaling: Discrete Grid HMM vs Kalman Filter",
      kicker: "Foundations",
      question: "To track a drone's 6D continuous state (3D position and 3D velocity), a developer considers discretizing each axis into $M = 20$ bins and running an exact discrete HMM instead of a Kalman filter. How do the per-step computational costs compare?",
      options: [
        "The discretized HMM has $K = 20^6 = 6.4 \\times 10^7$ states and costs $O(K^2)$ per tick (completely intractable), whereas the Kalman filter exploits Gaussian closure to run in $O(d^3)$ with $d = 6$.",
        "Both methods scale identically as $O(M \\cdot d)$ because transition matrices are always diagonal.",
        "The discrete HMM runs faster because matrix inversion in $O(d^3)$ is slower than table lookup for $d = 6$.",
        "The Kalman filter also requires $20^6$ bins internally to compute the innovation covariance $S$."
      ],
      correctIndex: 0,
      hint: "How many discrete states $K = M^d$ are created by gridding $d = 6$ continuous axes into $M = 20$ bins each, compared with $d^3 = 6^3$ operations in a Kalman filter?",
      explanation: "Gridding a $d$-dimensional space into $M$ bins per axis explodes exponentially to $K = M^d = 20^6 = 6.4 \\times 10^7$ discrete states, making $O(K^2)$ HMM transitions impossible. Exploiting linear-Gaussian closure collapses belief to a $6$-vector mean and $6 \\times 6$ covariance updated in $O(d^3)$ time, trading away multimodal expressivity."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Markov Blanket d-Separation & Exponential Brute-Force vs DP Complexity",
      category: "theory",
      markdown:
        "In a discrete HMM, the joint factorization $p(z_{1:T}, x_{1:T}) = p(z_1)p(x_1 \\mid z_1)\\prod_{t=2}^T p(z_t \\mid z_{t-1})p(x_t \\mid z_t)$ implies that the Markov blanket of $z_t$ is $\\{z_{t-1}, z_{t+1}, x_t\\}$: conditioned on $z_t$, past observations $x_{1:t}$ are d-separated from future observations $x_{t+1:T}$. Evaluating the marginal likelihood $p(x_{1:T}) = \\sum_{z_{1:T}} p(z_{1:T}, x_{1:T})$ naively requires $O(T K^T)$ operations ($3^{10} = 59{,}049$ paths even for $T = 10$), whereas distributing sums inside products via dynamic programming collapses cost to $O(T K^2)$. Note also the identifiability subtlety when learning an HMM from unlabeled data: permuting the $K$ state indices leaves $p(x_{1:T})$ invariant (label switching), creating $K!$ symmetric likelihood optima.",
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
