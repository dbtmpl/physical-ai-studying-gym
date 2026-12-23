import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeHmmAndKalmanRts
} from "../../sim/dynamicalCausalSeqCore";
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
  const lastParamsKey = `${view}|${obsNoise.toFixed(2)}|${processNoise.toFixed(2)}|${hmmSwitchProb.toFixed(2)}`;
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Observation Noise: ${p.obsNoise.toFixed(2)}`),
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
      title: "Temporal Latent-State Chains",
      body: "Sequential modeling generalizes static graphical models explored in [Lab M.5](#lab=graphical-models-dsep-belief-prop) by introducing time dynamics. Latent states $z_t$ evolve through Markov transitions while emitting noisy observations $x_t$.",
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
      body: "In the left panel, the $10 \\times 3$ heatmap displays smoothed posterior probabilities $\\gamma_t(s)$ across three discrete states over time, overlaid with the orange Viterbi maximum-likelihood path. Raise the HMM switch probability to 0.25 or higher to observe faster regime switches and sequence log-evidence changes.",
      tryPrompt: "Raise HMM Switch Prob to 0.25 or higher in Discrete HMM view.",
      presetPatch: { view: "hmm", hmmSwitchProb: 0.06, obsNoise: 0.8, processNoise: 0.15 },
      visibleControls: ["hmmSwitchProb", "obsNoise"],
      visibleLayers: ["hmm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Higher transition probabilities permit more frequent latent state jumps, shifting the Viterbi path and posterior marginal heatmap.",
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
          "The prior probability of starting in state $i$",
          "The probability of future observations given latent state $s_t = i$",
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
          body: "While HMMs handle discrete categorical states, continuous robotics problems employ linear-Gaussian state-space models governed by transition matrices and covariance noise.",
          callout: "Switch view mode to explore continuous filtering."
        }
      ],
      visibleControls: ["view", "obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Switching view modes activates the linear-Gaussian simulation pipeline, plotting true position, noisy observations, filter estimates, and RTS smoothing.",
      takeaway: "Linear-Gaussian state estimation models continuous kinematics with recursive Gaussian updates.",
      goal: {
        prompt: "Switch view mode to Kalman & RTS.",
        check: (sim: LabR1Sim) => sim.view === "kalman",
        progressText: (sim: LabR1Sim) => `Current view: ${sim.view}`
      },
      formalization: {
        label: "Kalman State Prediction",
        formula: "\\hat{x}_{t|t-1} = A \\hat{x}_{t-1|t-1}, \\quad P_{t|t-1} = A P_{t-1|t-1} A^T + Q",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "What role does the process noise covariance matrix Q play in the Kalman filter prediction step?",
        options: [
          "It measures the sensor measurement error variance",
          "It accounts for unmodeled dynamics and disturbances injected into the latent state transition",
          "It normalizes the discrete HMM emission probabilities",
          "It computes the Viterbi backtracking path"
        ],
        correctIndex: 1,
        explanation: "Process noise Q adds uncertainty during state prediction to account for stochastic disturbances and unmodeled acceleration dynamics."
      }
    },
    {
      id: "step-3",
      title: "Sensor Noise Reduction",
      body: "In the Kalman view, noisy observations are plotted as orange dots around the true green trajectory. Lower the sensor observation noise slider to 0.6 or below so the filter tracking MSE drops below 0.25.",
      tryPrompt: "Lower Sensor Noise to 0.6 or below in Kalman view.",
      presetPatch: { view: "kalman", obsNoise: 1.5, processNoise: 0.15, hmmSwitchProb: 0.18 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sensor Precision",
          title: "Balancing Observation Trust and Prior Dynamics",
          body: "The optimal Kalman gain adjusts dynamically based on the ratio between sensor noise R and prediction covariance P. Lower sensor noise increases observation trust.",
          callout: "Watch filter tracking error shrink as sensor noise decreases."
        }
      ],
      visibleControls: ["obsNoise", "processNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Smaller observation noise gives measurements higher statistical weight in the Kalman gain, pulling filter estimates closer to sensor readings.",
      takeaway: "High sensor precision enables tighter state tracking when observation noise is small.",
      goal: {
        prompt: "Lower Sensor Noise to 0.6 or below in Kalman view.",
        check: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return sim.view === "kalman" && sim.obsNoise <= 0.6 && res.kalman.filterMse < 0.25;
        },
        progressText: (sim: LabR1Sim) => {
          const res = computeHmmAndKalmanRts({ obsNoise: sim.obsNoise, processNoise: sim.processNoise, hmmSwitchProb: sim.hmmSwitchProb });
          return `obsNoise = ${sim.obsNoise.toFixed(2)}, filterMse = ${res.kalman.filterMse.toFixed(3)} (target <= 0.25)`;
        }
      },
      formalization: {
        label: "Kalman Gain Equation",
        formula: "K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}",
        citations: ["kalman1960filter"]
      },
      microCheck: {
        question: "As sensor noise variance R approaches zero, what happens to the Kalman gain K_t?",
        options: [
          "It goes to zero, causing the filter to ignore measurements entirely",
          "It approaches a weight that trusts the observation completely",
          "It becomes negative",
          "It diverges to infinity without affecting state updates"
        ],
        correctIndex: 1,
        explanation: "When sensor noise R is negligible, innovation covariance S is dominated by R, making the Kalman gain weight measurements fully."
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
          body: "While forward filtering only sees past data up to time t, RTS smoothing leverages the complete trajectory data to reduce estimation variance across all intermediate steps.",
          callout: "Observe how smoothing uncertainty is narrower than forward filtering."
        }
      ],
      visibleControls: ["processNoise", "obsNoise"],
      visibleLayers: ["kalman"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Lower process noise increases model confidence over temporal steps, allowing the backward RTS smoother to refine state estimates with minimal uncertainty.",
      takeaway: "RTS smoothing achieves lower mean squared error than forward filtering by utilizing acausal future information.",
      goal: {
        prompt: "Lower Process Noise to 0.16 or lower in Kalman view.",
        check: (sim: LabR1Sim) => sim.view === "kalman" && sim.processNoise <= 0.16,
        progressText: (sim: LabR1Sim) => `processNoise = ${sim.processNoise.toFixed(2)} (target <= 0.16)`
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
      hint: "Multiplying dozens of probabilities in [0,1] quickly underflows floating point representation.",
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
      question: "In a linear-Gaussian Kalman filter, how does the Kalman gain respond when sensor noise variance R is very large relative to prediction variance?",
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
        "Forward from $t = 0$ to $T$",
        "Only at the final time step $T$",
        "Randomly across time steps",
        "Backward from $t = T-1$ down to $0$"
      ],
      correctIndex: 3,
      hint: "Smoothing incorporates future data by working backwards from the end.",
      explanation: "RTS smoothing runs a backward recursion starting from the final filtered estimate at time T down to 0."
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
      hint: "Think about temporal transition links z_{t-1} -> z_t.",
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
        x: panels.left.x + panels.left.w - 48,
        y: panels.left.y + panels.left.h - 14,
        radius: 10,
        label: "drag noise"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR1Sim) => {
    if (handleId === "sim-handle") {
      sim.obsNoise = clamp(sim.obsNoise + pointer.dx * 0.005, 0.2, 1.8);
      sim.hmmSwitchProb = clamp(sim.hmmSwitchProb - pointer.dy * 0.002, 0.04, 0.5);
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
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "HMM Smoothed Posterior gamma[t][s]", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Viterbi Path & Log Evidence", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 10 x 3 smoothed posterior heatmap + Viterbi path
      ctx.save();
      const T_hmm = res.hmm.gamma.length;
      const numStates = 3;
      const topPad = 24;
      const botPad = 32;
      const leftPad = 36;
      const rightPad = 16;
      const cellW = Math.max(12, (left.w - leftPad - rightPad) / T_hmm);
      const cellH = Math.max(16, (left.h - topPad - botPad) / numStates);

      for (let t = 0; t < T_hmm; t++) {
        for (let s = 0; s < numStates; s++) {
          const x = left.x + leftPad + t * cellW;
          const y = left.y + topPad + s * cellH;
          const val = res.hmm.gamma[t][s];

          ctx.fillStyle = s === 0 ? `rgba(59, 130, 246, ${Math.max(0.1, val)})` : s === 1 ? `rgba(249, 115, 22, ${Math.max(0.1, val)})` : `rgba(16, 185, 129, ${Math.max(0.1, val)})`;
          ctx.fillRect(x, y, cellW - 1, cellH - 1);

          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.5;
          ctx.strokeRect(x, y, cellW - 1, cellH - 1);
        }
      }

      // Draw Viterbi path overlay
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let t = 0; t < T_hmm; t++) {
        const s = res.hmm.viterbiPath[t];
        const x = left.x + leftPad + t * cellW + cellW * 0.5;
        const y = left.y + topPad + s * cellH + cellH * 0.5;
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Time steps t ->", left.x + leftPad, left.y + left.h - 12);
      for (let s = 0; s < numStates; s++) {
        ctx.textAlign = "right";
        ctx.fillText(`State ${s}`, left.x + leftPad - 6, left.y + topPad + s * cellH + cellH * 0.6);
      }

      // Right panel: Log Evidence & Final Readouts
      const rx = right.x + 14;
      let ry = right.y + 24;
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Sequence Log Evidence: ${res.hmm.logEvidence.toFixed(3)}`, rx, ry);
      ry += 22;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Switch Prob: ${sim.hmmSwitchProb.toFixed(2)}`, rx, ry);
      ry += 18;
      ctx.fillText("Obs: [0,0,1,1,1,2,2,1,0,0]", rx, ry);
      ry += 18;
      ctx.fillText(`Viterbi: [${res.hmm.viterbiPath.join(",")}]`, rx, ry);
      ry += 18;
      ctx.fillText("Orange line = Viterbi max path", rx, ry);
      ry += 18;
      ctx.fillText("Heatmap = gamma[t][s] posterior", rx, ry);
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Kalman Filter & RTS Smoother Trajectory", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Tracking Performance MSE", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      ctx.save();
      const T_k = res.kalman.truePos.length;
      const topPad = 24;
      const botPad = 32;
      const leftPad = 36;
      const rightPad = 16;
      const plotW = left.w - leftPad - rightPad;
      const plotH = left.h - topPad - botPad;

      let minP = Infinity;
      let maxP = -Infinity;
      for (let t = 0; t < T_k; t++) {
        minP = Math.min(minP, res.kalman.truePos[t], res.kalman.observations[t], res.kalman.smoothPos[t]);
        maxP = Math.max(maxP, res.kalman.truePos[t], res.kalman.observations[t], res.kalman.smoothPos[t]);
      }
      const rangeP = Math.max(1e-3, maxP - minP);

      const getX = (t: number) => left.x + leftPad + (t / (T_k - 1)) * plotW;
      const getY = (val: number) => left.y + topPad + plotH - ((val - minP) / rangeP) * plotH;

      // Draw uncertainty band for smoothVar vs filterVar
      const yMinBand = left.y + topPad;
      const yMaxBand = left.y + topPad + plotH;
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

      // Draw true position (green)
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

      // Draw noisy observations (orange dots)
      ctx.fillStyle = PALETTE.orange;
      for (let t = 0; t < T_k; t++) {
        const x = getX(t);
        const y = getY(res.kalman.observations[t]);
        ctx.beginPath();
        ctx.arc(x, y, 3.0, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw filterPos (blue)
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

      // Draw smoothPos (purple)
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

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Time steps t ->", left.x + leftPad, left.y + left.h - 10);

      // Right panel: MSE comparison bars
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + 24;

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
      ctx.fillText("Mean Squared Error (MSE)", rx, ry);
      ry += 22;

      const maxMse = Math.max(0.5, res.kalman.rawMse, res.kalman.filterMse, res.kalman.smoothMse);
      const rawW = Math.max(4, Math.min(rw, (res.kalman.rawMse / maxMse) * rw));
      const filtW = Math.max(4, Math.min(rw, (res.kalman.filterMse / maxMse) * rw));
      const smW = Math.max(4, Math.min(rw, (res.kalman.smoothMse / maxMse) * rw));

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillRect(rx, ry, rawW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Raw Obs MSE: ${res.kalman.rawMse.toFixed(3)}`, rx, ry - 3);
      ry += 32;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, filtW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Filter MSE: ${res.kalman.filterMse.toFixed(3)}`, rx, ry - 3);
      ry += 32;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry, smW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`RTS Smooth MSE: ${res.kalman.smoothMse.toFixed(3)}`, rx, ry - 3);
      ry += 32;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Sensor Noise R: ${sim.obsNoise.toFixed(2)}`, rx, ry);
      ry += 16;
      ctx.fillText(`Process Noise Q: ${sim.processNoise.toFixed(2)}`, rx, ry);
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
