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
      body: "Suppose a warehouse robot moves between three zones while reading a noisy radio beacon that randomly flips zones. On the canvas right now, the left panel displays a $10 \\times 3$ smoothed posterior heatmap (blue, orange, green) overlaid with an orange Viterbi path, while the right panel charts the marginal state-belief distribution across time steps alongside sequence log-evidence. Extending static graphs from [Lab M.5](#lab=graphical-models-dsep-belief-prop), Markov transitions chain latent states $z_t$ forward in time.",
      callout: "Time evolution couples successive latent states into a directed Markov chain.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-2",
      kicker: "Discrete HMMs",
      title: "Forward-Backward Message Passing",
      body: "Discrete Hidden Markov Models compute exact posterior marginals $\\gamma_t(s)$ via scaled forward messages $\\alpha_t$ and backward messages $\\beta_t$. The normalization constant yields the exact sequence log-evidence.",
      callout: "Forward-backward smoothing combines past evidence and future lookahead.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.18, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-3",
      kicker: "Viterbi Decoding",
      title: "Max-Sum Sequence Decoding",
      body: "While forward-backward computes marginal probabilities for each time step, Viterbi decoding extracts the single globally most likely state sequence using max-sum recursion and backtracking pointers.",
      callout: "Viterbi finds the optimal global path through the discrete trellis.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.35, obsNoise: 0.8, processNoise: 0.15 }
    },
    {
      id: "intro-4",
      kicker: "Linear-Gaussian Filtering",
      title: "Kalman Filtering and Information Precision",
      body: "For continuous state spaces, linear-Gaussian dynamics yield the Kalman filter. The optimal Kalman gain balances prediction uncertainty against sensor noise, bridging Gaussian precision forms studied in [Lab M.2](#lab=gaussian-precision-exponential-family).",
      callout: "Kalman filtering maintains recursive mean and covariance estimates online.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.15, hmmSwitchProb: 0.18 }
    },
    {
      id: "intro-5",
      kicker: "Acausal Smoothing",
      title: "RTS Smoothing for Uncertainty Reduction",
      body: "The Rauch-Tung-Striebel (RTS) smoother runs a backward pass over filter estimates, drastically reducing estimation variance. This foundational smoothing underpins nonlinear SLAM pipelines in [Lab 4.5](#lab=ekf-factor-graph-slam).",
      callout: "Acausal smoothing incorporates future measurements to tighten state variance.",
      presetPatch: { view: "kalman", obsNoise: 0.8, processNoise: 0.15, hmmSwitchProb: 0.18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Discrete HMM Transition Rate",
      body: "In the left panel, the $10 \\times 3$ heatmap shows smoothed posterior probabilities $\\gamma_t(s)$ across three discrete states over time, overlaid with the orange Viterbi path. The right panel stacks the posterior belief across all 10 steps alongside sequence log-evidence. Raise the HMM switch probability to 0.25 or higher to observe faster regime switches.",
      tryPrompt: "Raise HMM Switch Prob to 0.25 or higher in Discrete HMM view.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 },
      visibleControls: ["hmmSwitchProb", "obsNoise"],
      visibleLayers: ["hmm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Raising the transition switch probability reduces the penalty for jumping between latent zones across consecutive steps, allowing both the marginal posterior mass and the globally optimal Viterbi path to track rapid observation shifts and altering total log-evidence.",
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
      body: "Switch from the discrete HMM trellis to the continuous Kalman and RTS view. This tracks a 1D position and velocity trajectory subjected to process noise and noisy sensor measurements over 24 discrete time steps.",
      tryPrompt: "Switch view to Kalman & RTS to track continuous state trajectories.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.40, obsNoise: 0.8, processNoise: 0.15 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Continuous Dynamics",
          title: "From Discrete Trellises to Linear-Gaussian State Space",
          body: "While discrete hidden Markov models track categorical regimes over finite state alphabets, continuous robotics estimation requires linear-Gaussian state-space models. Here, transition matrices propagate position and velocity while covariance matrices capture spreading uncertainty between noisy measurements.",
          callout: "Switch view mode to explore continuous filtering."
        }
      ],
      visibleControls: ["view", "obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Switching to the continuous Kalman and RTS view activates the 24-step kinematic estimator, plotting the true trajectory, scattered sensor dots, causal forward filter tracking, and backward smoothed estimates with their 95% uncertainty envelope.",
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
      body: "In the Kalman view, noisy observations are plotted as orange dots around the true green trajectory. Lower the sensor noise slider to 0.6 or below so the filter tracking MSE drops below 0.25.",
      tryPrompt: "Lower Sensor Noise to 0.6 or below in Kalman view.",
      presetPatch: { view: "kalman", obsNoise: 1.5, processNoise: 0.15, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sensor Precision",
          title: "Balancing Observation Trust and Prior Dynamics",
          body: "The optimal Kalman gain dynamically blends the prior prediction with each incoming observation according to the ratio between sensor noise variance $R$ and predicted state covariance $P$. When sensor precision improves, measurements carry greater statistical weight in every recursive update.",
          callout: "Watch filter tracking error shrink as sensor noise decreases."
        }
      ],
      visibleControls: ["obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Lowering sensor noise shrinks the observation variance $R$ inside the Kalman gain denominator, causing the filter to trust incoming measurements more strongly and pull both filtered and smoothed estimates tightly toward the true trajectory.",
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
        explanation: "When sensor noise $R$ is negligible, innovation covariance $S$ is dominated by $R$, making the Kalman gain weight measurements fully."
      }
    },
    {
      id: "step-4",
      title: "RTS Smoothing Variance Tightening",
      body: "The Rauch-Tung-Striebel smoother runs backward from the final time step to incorporate future observations. Reduce process noise to 0.16 or lower to observe a tightly constricted purple smoothed uncertainty band relative to raw filtering.",
      tryPrompt: "Lower Process Noise to 0.16 or lower in Kalman view.",
      presetPatch: { view: "kalman", obsNoise: 1.0, processNoise: 0.45, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Acausal Smoothing",
          title: "Incorporating Future Lookahead",
          body: "Because a causal forward filter only conditions on observations received up to time $t$, its estimate lags behind sudden turns. The Rauch-Tung-Striebel smoother runs a backward pass from the final step to condition every state on the entire trajectory.",
          callout: "Observe how smoothing uncertainty is narrower than forward filtering."
        }
      ],
      visibleControls: ["processNoise", "obsNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Reducing process noise increases confidence in the constant-velocity transition dynamics between measurements, enabling the backward RTS pass to propagate future observations backward and tighten the purple 95% uncertainty band.",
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
        minP = Math.min(minP, res.kalman.truePos[t], res.kalman.observations[t], res.kalman.smoothPos[t]);
        maxP = Math.max(maxP, res.kalman.truePos[t], res.kalman.observations[t], res.kalman.smoothPos[t]);
      }
      const rangeP = Math.max(1e-3, maxP - minP);

      const getX = (t: number) => plotX + (t / (T_k - 1)) * plotW;
      const getY = (val: number) => plotY + plotH - ((val - minP) / rangeP) * plotH;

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

      const maxMse = Math.max(0.5, res.kalman.rawMse, res.kalman.filterMse, res.kalman.smoothMse);
      const bars = [
        { label: "Raw Obs MSE", val: res.kalman.rawMse, color: PALETTE.orange },
        { label: "Filter MSE", val: res.kalman.filterMse, color: PALETTE.blue },
        { label: "RTS Smooth MSE", val: res.kalman.smoothMse, color: PALETTE.purple }
      ];

      for (const b of bars) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.38));
        const barY = labelY + 3;
        const bw = Math.max(3, Math.min(rw, (b.val / maxMse) * rw));

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(b.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(b.val.toFixed(3), rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = b.color;
        ctx.fillRect(rx, barY, bw, barH);

        ry += slotH;
      }

      if (showFooter) {
        ctx.textAlign = "left";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.fillText(`R = ${sim.obsNoise.toFixed(2)}  |  Q = ${sim.processNoise.toFixed(2)}`, rx, ry + 12);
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
