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
      title: "Tracking a Noisy Beacon Across Time",
      body: "A warehouse robot moves across $K = 3$ hidden zones $z_t \\in \\{0, 1, 2\\}$ over $T = 10$ steps (`0` to `9`) while reading noisy radio pings $x_t$ (78% accurate). A **Hidden Markov Model (HMM)** chains consecutive zones via a **switch probability** $p_{\\mathrm{switch}}$ controlling how often the robot leaves its zone. On the left, the `10x3` heatmap shows smoothed posteriors (blue, orange, green) with an orange Viterbi path. On the right, stacked belief bars appear below sequence log-evidence. Extending [Lab M.5](#lab=graphical-models-dsep-belief-prop), Markov links $z_{t-1} \\to z_t$ propagate evidence across time.",
      callout: "Temporal Markov links chain hidden states forward in time so noisy pings inform neighboring steps.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-2",
      kicker: "Discrete HMMs",
      title: "Forward-Backward Message Passing",
      body: "An HMM runs two **sum-product** passes across all ten pings to infer exact zone probabilities at each step. The **forward message** $\\alpha_t(s)$ sweeps $1 \\to T$, tracking causal belief from past and present pings. Rescaling $\\alpha_t$ at every step stops floating-point underflow, and summing the log-normalizers gives exact **sequence log-evidence** $\\ln p(x_{1:T})$. The **backward message** $\\beta_t(s)$ sweeps $T \\to 1$, scoring how strongly future pings support zone $s$. Multiplying them yields the smoothed marginal $\\gamma_t(s) \\propto \\alpha_t(s)\\beta_t(s)$.",
      callout: "Forward-backward smoothing fuses past evidence and future lookahead while scaling prevents underflow.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.18, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-3",
      kicker: "Viterbi Decoding",
      title: "Max-Sum Sequence Decoding",
      body: "Picking the top marginal zone $\\arg\\max_s \\gamma_t(s)$ independently at each tick can assemble unlikely zone jumps. At switch rate `0.18`, per-step winners hop through State 2 (`0011122100`), whereas the best full sequence stays in State 1 (`0011111100`). **Viterbi decoding** replaces sums with maximizations in log space (a **max-sum recursion**, or max-product in probability space). It records a **backtracking pointer** to the best prior zone at every cell, then traces $T \\to 1$ to recover the unbroken orange path.",
      callout: "Viterbi swaps sums for maxes and backtracks pointers to recover the single best global trajectory.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.35, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-4",
      kicker: "Linear-Gaussian Filtering",
      title: "Kalman Filtering and Information Precision",
      body: "For continuous states like 1D position and velocity $(x_t, v_t)$ over 24 steps (`0` to `23`), finite zone tables no longer work. Linear-Gaussian dynamics solve this with the **Kalman filter**, tracking only a mean and covariance matrix, extending [Lab M.2](#lab=gaussian-precision-exponential-family). Between ticks, **process noise** $Q$ captures unmodeled disturbances and widens predicted covariance $P$. When an orange ping arrives with **sensor noise variance** $R$, the **Kalman gain** balances prediction against measurement via $P/(P + R)$.",
      callout: "The Kalman gain weights predicted covariance P against sensor variance R on every update.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.15, hmmSwitchProb: 0.18 }
    },
    {
      id: "intro-5",
      kicker: "Acausal Smoothing",
      title: "RTS Smoothing for Uncertainty Reduction",
      body: "A **causal** forward Kalman filter sees only pings from `0` to $t$, so it lags slightly behind sudden turns. Offline, the **Rauch-Tung-Striebel (RTS) smoother** adds a backward pass (`23` down to `0`) to send future observations back to earlier steps. At default noise, the purple smoothed curve hugs the green truth and drops MSE from `0.134` (filter) to `0.022`. Its purple 95% confidence band also shrinks noticeably relative to filtering. This smoother underpins factor-graph SLAM in [Lab 4.5](#lab=ekf-factor-graph-slam).",
      callout: "The backward RTS pass shares future pings with earlier ticks to slash both lag and variance.",
      presetPatch: { view: "kalman", obsNoise: 0.8, processNoise: 0.15, hmmSwitchProb: 0.18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Discrete HMM Transition Rate",
      body: "Why does the transition prior matter when beacon pings are noisy? With a low switch probability (`0.06`), the HMM expects the robot to linger in one zone and resists brief ping bursts, holding the orange Viterbi path at `0011111100` with log-evidence `-12.57`. The left `10x3` heatmap displays smoothed marginals $\\gamma_t(s)$ while the right panel stacks the same probabilities across steps `0` through `9` alongside total sequence log-evidence. Raise HMM Switch Prob to `0.25` or higher to watch both the marginal beliefs and the Viterbi trajectory follow the State 2 pings (`0011122100`) and push log-evidence above `-10.5`.",
      tryPrompt: "Raise HMM Switch Prob to 0.25 or higher in Discrete HMM view.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 },
      visibleControls: ["hmmSwitchProb", "obsNoise"],
      visibleLayers: ["hmm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "A larger off-diagonal transition entry lowers the log-probability penalty for changing zones between adjacent ticks. Because the observed beacon sequence genuinely visits State 0, State 1, State 2, and back to State 0, higher transition agility aligns better with the data, freeing the posterior mass and backtracking path to switch zones and raising total log-likelihood.",
      takeaway: "HMM transition parameters govern the expected duration and frequency of latent regime changes.",
      goal: {
        prompt: "Raise HMM Switch Prob to 0.25 or higher.",
        check: (sim: LabR1Sim) => sim.view === "hmm" && sim.hmmSwitchProb >= 0.25,
        progressText: (sim: LabR1Sim) => `Switch Prob = ${sim.hmmSwitchProb.toFixed(2)} (target >= 0.25)`
      },
      formalization: {
        label: "Forward Alpha Recursion",
        formula: "\\alpha_t(j) = p(x_t | s_t=j) \\sum_i \\alpha_{t-1}(i) A_{ij}",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "What does the backward pass message $\\beta_t(i)$ represent in a hidden Markov model?",
        options: [
          "The prior probability of starting in state i",
          "The probability of future observations given latent state i at time t",
          "The sensor noise variance matrix",
          "The optimal Viterbi path score"
        ],
        correctIndex: 1,
        explanation: "Backward messages $\\beta_t(i)$ capture the conditional probability of all subsequent observations from time $t+1$ to $T$ given state $s_t = i$."
      }
    },
    {
      id: "step-2",
      title: "Transition to Continuous Kalman View",
      body: "Discrete HMMs work whenever state can be grouped into a handful of named zones, because summing over three states takes only a tiny matrix multiply. Physical robot tracking, however, needs smooth position and velocity estimates $(x_t, v_t)$ instead of coarse zone IDs, which calls for continuous linear-Gaussian filtering. Right now you are still viewing the discrete HMM trellis with a high switch rate (`0.40`). Switch View Mode to Kalman & RTS to replace the trellis with a 24-step continuous position trajectory, scattered orange pings, causal filter curve, and acausal RTS smoother.",
      tryPrompt: "Switch view to Kalman & RTS to track continuous state trajectories.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.40, obsNoise: 0.8, processNoise: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Continuous Dynamics",
          title: "From Discrete Trellises to Linear-Gaussian State Space",
          body: "In discrete HMMs, every belief is a probability vector over finite categories like States 0, 1, and 2. Moving to continuous position and velocity replaces that table with a bell curve parameterized by a mean vector $\\hat{x}_t$ and a covariance matrix $P_t$. A constant-velocity transition matrix $A$ advances the mean forward each tick, while **process noise covariance** $Q$ adds disturbance uncertainty from unmodeled accelerations between measurements. Switching views reveals this continuous estimator live across 24 discrete steps (`0` to `23`), along with a right-hand bar chart comparing raw observation, forward filter, and RTS smoother mean squared error.",
          callout: "Switch View Mode to explore continuous linear-Gaussian filtering and smoothing."
        }
      ],
      visibleControls: ["view", "obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Changing modes activates the continuous 2D constant-velocity model tracking both position and velocity via recursive Gaussian updates. Instead of discrete zone bars, the canvas renders the true path in green, noisy pings in orange, causal filter estimates in blue, and acausal RTS output in purple with its 95% confidence envelope.",
      takeaway: "Linear-Gaussian state estimation models continuous kinematics with recursive Gaussian updates.",
      goal: {
        prompt: "Switch view mode to Kalman & RTS.",
        check: (sim: LabR1Sim) => sim.view === "kalman",
        progressText: (sim: LabR1Sim) => `Current view: ${sim.view === "kalman" ? "Kalman & RTS" : "Discrete HMM"}`
      },
      formalization: {
        label: "Kalman State Prediction",
        formula: "\\hat{x}_{t|t-1} = A \\hat{x}_{t-1|t-1}, \\quad P_{t|t-1} = A P_{t-1|t-1} A^T + Q",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "What role does the process noise covariance matrix $Q$ play in the Kalman filter prediction step?",
        options: [
          "It measures the sensor measurement error variance",
          "It accounts for unmodeled dynamics and disturbances injected into the latent state transition",
          "It normalizes the discrete HMM emission probabilities",
          "It computes the Viterbi backtracking path"
        ],
        correctIndex: 1,
        explanation: "Process noise $Q$ adds uncertainty during state prediction to account for stochastic disturbances and unmodeled acceleration dynamics."
      }
    },
    {
      id: "step-3",
      title: "Sensor Noise Reduction",
      body: "Why can the Kalman filter still beat a raw sensor even when every ping carries noise? Right now Sensor Noise is set high (`1.50`), scattering the orange dots far from the true green curve (`Raw Obs MSE` is `2.249` and `Filter MSE` sits at `0.427`). As precision improves, the filter trusts each incoming ping more strongly rather than smoothing over it conservatively. Lower Sensor Noise to `0.60` or below so the Kalman gain rises and pulls `Filter MSE` below `0.25` (reaching `0.081` at `0.60`).",
      tryPrompt: "Lower Sensor Noise to 0.6 or below in Kalman view.",
      presetPatch: { view: "kalman", obsNoise: 1.5, processNoise: 0.15, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sensor Precision",
          title: "Balancing Observation Trust and Prior Dynamics",
          body: "Every Kalman correction computes the **innovation**, which is the gap between the incoming ping and the predicted position. Its uncertainty is the **innovation covariance** $S = H P_{t|t-1} H^T + R$, which in 1D position updates simplifies to predicted variance plus measurement variance ($P + R$). The **Kalman gain** $K_t$ divides predicted variance by $S$, producing a weight between `0` and `1` that splits trust between the motion model and the sensor. When $R$ shrinks relative to $P$, $K_t$ climbs toward `1`, pulling the estimate close to each measurement; when $R$ explodes, $K_t$ falls toward `0` so the filter coasts on its motion prediction.",
          callout: "Lower Sensor Noise to see the orange pings tighten and Filter MSE drop sharply."
        }
      ],
      visibleControls: ["obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Shrinking the sensor noise scale squares down the variance $R$ inside the innovation denominator $S = P + R$, simultaneously reducing ping scatter and raising the optimal weight placed on fresh measurements. Consequently, both the blue causal trace and the purple smoothed curve track the true green curve far more accurately.",
      takeaway: "High sensor precision enables tighter state tracking when observation noise is small.",
      goal: {
        prompt: "Lower Sensor Noise to 0.6 or below in Kalman view.",
        check: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return sim.view === "kalman" && sim.obsNoise <= 0.6 && res.kalman.filterMse < 0.25;
        },
        progressText: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return `Sensor noise = ${sim.obsNoise.toFixed(2)}, Filter MSE = ${res.kalman.filterMse.toFixed(3)} (target < 0.25)`;
        }
      },
      formalization: {
        label: "Kalman Gain Equation",
        formula: "K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "As sensor noise variance $R$ approaches zero, what happens to the Kalman gain $K_t$?",
        options: [
          "It goes to zero, causing the filter to ignore measurements entirely",
          "It approaches a weight that trusts the observation completely",
          "It becomes negative",
          "It diverges to infinity without affecting state updates"
        ],
        correctIndex: 1,
        explanation: "When sensor noise $R$ is negligible, innovation covariance $S$ is dominated by predicted variance $P$, making the Kalman gain weight measurements fully."
      }
    },
    {
      id: "step-4",
      title: "RTS Smoothing Variance Tightening",
      body: "Knowing how tightly your robot obeys constant-velocity physics determines how much future readings can sharpen past estimates. Right now Process Noise sits high at `0.45`, telling the model to expect large unpredictable velocity jolts between ticks, which loosens the purple 95% RTS band around the trajectory. Notice that `RTS Smooth MSE` (`0.037`) already beats `Filter MSE` (`0.211`) because the backward pass uses all 24 pings. Lower Process Noise to `0.16` or below to strengthen dynamic coupling across steps and visibly constrict the purple uncertainty envelope.",
      tryPrompt: "Lower Process Noise to 0.16 or lower in Kalman view.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.45, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Acausal Smoothing",
          title: "Incorporating Future Lookahead",
          body: "Because a causal forward filter only conditions on observations collected up to time $t$, it reacts to turns only after noisy pings pull it off its old heading. Offline trajectory reconstruction removes that limitation via the **Rauch-Tung-Striebel (RTS) smoother**, which walks backward across the 24 steps from `t = 23` down to `t = 0`. At each tick, the smoother gain $G_t = P_{t|t} A^T P_{t+1|t}^{-1}$ measures how strongly tomorrow's refined estimate constrains today's pose. Lower process noise increases that cross-time correlation, allowing future pings to reach further back and squeeze the purple 95% uncertainty band tighter.",
          callout: "Lower Process Noise and watch the purple 95% uncertainty band narrow tightly."
        }
      ],
      visibleControls: ["processNoise", "obsNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Tightening the process noise parameter lowers $Q$ inside the predicted covariance $P_{t+1|t}$, strengthening the correlation encoded in the smoother gain $G_t$. With stronger trust in the constant-velocity link between consecutive ticks, the backward pass propagates future measurements further back and trims residual variance.",
      takeaway: "RTS smoothing achieves lower mean squared error than forward filtering by utilizing acausal future information.",
      goal: {
        prompt: "Lower Process Noise to 0.16 or lower in Kalman view.",
        check: (sim: LabR1Sim) => sim.view === "kalman" && sim.processNoise <= 0.16,
        progressText: (sim: LabR1Sim) => `Process noise = ${sim.processNoise.toFixed(2)} (target <= 0.16)`
      },
      formalization: {
        label: "RTS Smoother Gain",
        formula: "G_t = P_{t|t} A^T P_{t+1|t}^{-1}, \\quad \\hat{x}_{t|T} = \\hat{x}_{t|t} + G_t(\\hat{x}_{t+1|T} - \\hat{x}_{t+1|t})",
        citations: ["bishop2006prml", "kalman1960filter"]
      },
      microCheck: {
        question: "Why does the RTS smoother achieve lower estimation error variance than the forward Kalman filter?",
        options: [
          "It uses random restarts at every time step",
          "It incorporates future observations via backward message recursion",
          "It eliminates process noise entirely",
          "It operates without any sensor measurements"
        ],
        correctIndex: 1,
        explanation: "By combining forward filter estimates with a backward smoothing pass, RTS incorporates both past and future data to reduce uncertainty."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "HMM Forward Pass",
      kicker: "Message Passing",
      question: "What is the primary purpose of scaling factors in the forward-backward HMM algorithm?",
      options: [
        "To speed up matrix multiplication on GPUs",
        "To prevent numerical underflow caused by multiplying many small probabilities",
        "To enforce a constant Gaussian sensor noise variance",
        "To compute the exact Viterbi path directly"
      ],
      correctIndex: 1,
      hint: "Multiplying dozens of probabilities in $[0, 1]$ quickly underflows floating point representation.",
      explanation: "Scaling forward messages by inverse sum probabilities prevents numerical underflow while allowing exact log-evidence computation."
    },
    {
      id: "quiz-2",
      title: "Viterbi vs Forward-Backward",
      kicker: "Decoding",
      question: "What is the key structural difference between Viterbi decoding and Forward-Backward marginal smoothing?",
      options: [
        "Viterbi uses max-sum (or max-product) to find a single optimal path, whereas Forward-Backward uses sum-product to compute marginal posterior probabilities",
        "Viterbi only applies to continuous linear-Gaussian systems",
        "Forward-Backward cannot compute log-evidence",
        "Viterbi requires future observations to be known beforehand"
      ],
      correctIndex: 0,
      hint: "Compare max-product versus sum-product operations.",
      explanation: "Viterbi finds the single most probable global sequence using max-product, whereas Forward-Backward computes exact marginals for every time step."
    },
    {
      id: "quiz-3",
      title: "Kalman Gain Balance",
      kicker: "Estimation",
      question: "In a linear-Gaussian Kalman filter, how does the Kalman gain respond when sensor noise variance $R$ is very large relative to prediction variance?",
      options: [
        "It increases so the filter trusts the noisy sensor measurement completely",
        "It sets all state variables to zero",
        "It decreases so the filter relies primarily on the dynamic model prediction",
        "It triggers an immediate RTS smoothing pass"
      ],
      correctIndex: 2,
      hint: "High sensor noise means measurements are untrustworthy.",
      explanation: "Large $R$ makes the innovation denominator large, shrinking the Kalman gain so predictions dominate over noisy sensor updates."
    },
    {
      id: "quiz-4",
      title: "RTS Smoother Direction",
      kicker: "Smoothing",
      question: "In what temporal direction does the Rauch-Tung-Striebel smoothing pass operate?",
      options: [
        "Forward from t = 0 to T",
        "Only at the final time step T",
        "Randomly across time steps",
        "Backward from t = T - 1 down to 0"
      ],
      correctIndex: 3,
      hint: "Smoothing incorporates future data by working backwards from the end.",
      explanation: "RTS smoothing runs a backward recursion starting from the final filtered estimate at time $T$ down to $0$."
    },
    {
      id: "quiz-5",
      title: "Sequential State Space Models",
      kicker: "Foundations",
      question: "How do dynamical state-space models generalize static graphical models?",
      options: [
        "They remove all probabilistic dependencies between variables",
        "They introduce temporal Markov links connecting latent states across successive time steps",
        "They require exact combinatorial optimization without probabilities",
        "They assume all variables are independent and identically distributed"
      ],
      correctIndex: 1,
      hint: "Think about temporal transition links $z_{t-1} \\to z_t$.",
      explanation: "Sequential models extend static graphical models by chaining latent states forward in time via Markov transition kernels."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Pattern Recognition and Machine Learning: Hidden Markov Models",
      category: "theory",
      markdown: "Bishop (2006) Chapter 13 details sequential latent variable models, deriving the forward-backward algorithm, Baum-Welch expectation-maximization training, and Viterbi decoding for discrete HMMs.",
      formula: "p(X) = \\sum_Z p(X, Z)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-2",
      title: "A New Approach to Linear Filtering and Prediction Problems",
      category: "architecture",
      markdown: "Kalman (1960) established the recursive linear-Gaussian state estimator that computes optimal state mean and error covariance updates online for noisy dynamical control systems.",
      formula: "\\hat{x}_{t|t} = \\hat{x}_{t|t-1} + K_t (y_t - H \\hat{x}_{t|t-1})",
      citations: ["kalman1960filter"]
    },
    {
      id: "dd-3",
      title: "Smoothing and Filtering for Linear-Gaussian Dynamics",
      category: "systems",
      markdown: "Advanced sequential state estimation combines forward filtering with Rauch-Tung-Striebel acausal smoothing to achieve minimum variance estimates for robotics, tracking, and factor-graph SLAM.",
      formula: "P_{t|T} = P_{t|t} + G_t (P_{t+1|T} - P_{t+1|t}) G_t^T",
      citations: ["bishop2006prml", "kalman1960filter"]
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
