import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect,
  LabIntroPage,
  LabQuizPage,
  LabStep,
  ControlDef,
  LabPreset,
  DiveDeeperItem
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeScoreSdeVsOdeVsRf,
  ScoreSdeResult
} from "../../sim/genDiffusionCore";

export interface LabD3Sim {
  sampler: "rectified" | "pf_ode" | "sde";
  nfeSteps: number;
  cfgScale: number;
  timeT: number;
  targetClass: 0 | 1;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  sampler: "rectified",
  nfeSteps: 12,
  cfgScale: 1.5,
  timeT: 0.5,
  targetClass: 0
};

function toSimParams(params: LabParams): LabD3Sim {
  const samplerRaw = String(params.sampler ?? "rectified");
  const sampler: "rectified" | "pf_ode" | "sde" =
    samplerRaw === "pf_ode" || samplerRaw === "sde" ? samplerRaw : "rectified";
  const nfeSteps = clamp(Math.round(Number(params.nfeSteps ?? 12)), 2, 40);
  const cfgScale = clamp(Number(params.cfgScale ?? 1.5), 0, 6.0);
  const timeT = clamp(Number(params.timeT ?? 0.5), 0.08, 0.92);
  const targetClassRaw = Number(params.targetClass ?? 0);
  const targetClass: 0 | 1 = targetClassRaw === 1 ? 1 : 0;
  const lastParamsKey = `${sampler}|${nfeSteps}|${cfgScale.toFixed(2)}|${timeT.toFixed(3)}|${targetClass}`;

  return { sampler, nfeSteps, cfgScale, timeT, targetClass, lastParamsKey };
}

function syncSimWithParams(sim: LabD3Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabD3Inspector: React.FC<LabInspectorProps<LabD3Sim>> = ({ sim, params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Diffusion Sampler"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { key: "rectified", label: "Rectified Flow" },
          { key: "pf_ode", label: "PF ODE" },
          { key: "sde", label: "Score SDE" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.key,
              onClick: () => setParam("sampler", v.key),
              style: {
                padding: "6px 10px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.sampler === v.key ? PALETTE.blue : PALETTE.soft,
                color: p.sampler === v.key ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.label
          )
        )
      )
    ),
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Sampler Hyperparameters"),
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `NFE Steps: ${p.nfeSteps}`),
        React.createElement("input", {
          type: "range",
          min: 2,
          max: 40,
          step: 1,
          value: p.nfeSteps,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("nfeSteps", parseInt(e.target.value, 10)),
          style: { width: "100%" }
        })
      ),
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `CFG Scale: ${p.cfgScale.toFixed(1)}`),
        React.createElement("input", {
          type: "range",
          min: 0,
          max: 6,
          step: 0.2,
          value: p.cfgScale,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("cfgScale", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
      React.createElement(
        "div",
        null,
        React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Time t: ${p.timeT.toFixed(2)}`),
        React.createElement("input", {
          type: "range",
          min: 0.08,
          max: 0.92,
          step: 0.02,
          value: p.timeT,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("timeT", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      )
    ),
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Target Class"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "8px" } },
        [
          { key: 0, label: "Class 0 (c0)" },
          { key: 1, label: "Class 1 (c1)" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.key,
              onClick: () => setParam("targetClass", v.key),
              style: {
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.targetClass === v.key ? PALETTE.orange : PALETTE.soft,
                color: p.targetClass === v.key ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.label
          )
        )
      )
    )
  );
};

const INTRO_PAGES: LabIntroPage[] = [
  {
    id: "intro-1",
    title: "Score Vector Fields & Diffusion Unblurring",
    body: "Welcome to Lab D.3! In generative diffusion models, cleaning up Gaussian noise is like clearing a heavy fog. Instead of predicting raw pixels in one shot, models learn vector fields (scores or velocities) pointing toward data manifolds. On your right, you can see the 2D vector field guiding particles from noise toward two distinct class modes.",
    callout: "Diffusion unblurring maps Gaussian noise to clustered multi-modal data.",
    presetPatch: { sampler: "sde", nfeSteps: 20, cfgScale: 0.5, timeT: 0.65, targetClass: 0 }
  },
  {
    id: "intro-2",
    title: "Score SDEs and Probability Flow ODEs",
    body: "Song et al. (2021) unified diffusion models under Stochastic Differential Equations (SDEs). Every diffusion SDE has a corresponding deterministic Probability Flow ODE that shares the exact same marginal distributions while offering deterministic trajectories and exact likelihood computation.",
    callout: "Probability Flow ODEs remove stochastic noise while preserving score distributions.",
    presetPatch: { sampler: "pf_ode", nfeSteps: 16, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-3",
    title: "Classifier-Free Guidance (CFG)",
    body: "To steer generation toward desired classes without trained classifiers, Classifier-Free Guidance (Ho & Salimans, 2021) extrapolates between unconditional and conditional score estimates: $\\tilde{s} = s_{\\text{uncond}} + w(s_{\\text{cond}} - s_{\\text{uncond}})$.",
    callout: "CFG weights conditional vector fields to steer sample modes.",
    presetPatch: { sampler: "sde", nfeSteps: 20, cfgScale: 4.0, timeT: 0.4, targetClass: 1 }
  },
  {
    id: "intro-4",
    title: "Rectified Flows & Straight Trajectories",
    body: "Standard diffusion trajectories curve through latent space, requiring many function evaluations (NFE). Rectified Flow (RectifiedFlow / Flow Matching) straightens transport paths by regressing velocity directly onto linear interpolations between noise and data, enabling high sample quality in fewer than 10 steps.",
    callout: "Rectified flows achieve straight transport paths for ultra-fast sampling.",
    presetPatch: { sampler: "rectified", nfeSteps: 8, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "intro-5",
    title: "Interactive Lab Navigation",
    body: "Use the interactive controls to switch between Rectified Flow, Probability Flow ODE, and Score SDE samplers. Inspect vector field curvature, trajectory straightness, and target mode hit rates in real time!",
    callout: "Explore samplers, NFE budgets, and guidance scales interactively.",
    presetPatch: { sampler: "rectified", nfeSteps: 12, cfgScale: 2.5, timeT: 0.3, targetClass: 1 }
  }
];

const STEPS: LabStep<LabD3Sim>[] = [
  {
    id: "step-1",
    title: "Score Vector Fields & Tweedie Formula",
    body: "The left panel displays the 2D score vector field $\\nabla_x \\log p_t(x)$ evaluated at noise time $t$ alongside sample trajectories moving toward modes $c_0$ and $c_1$. The right panel plots the cosine variance-preserving SNR curve in decibels and marks the active time slice $t$.",
    tryPrompt: "Set sampler to Score SDE and adjust time t to observe vector field gradients.",
    presetPatch: { sampler: "rectified", nfeSteps: 12, cfgScale: 1.0, timeT: 0.5, targetClass: 0 },
    whyExplanation: "Tweedie's formula relates score estimation directly to conditional expectation of clean data given noisy observations, forming the theoretical backbone of score-based generative modeling.",
    takeaway: "Score vectors point from isotropic noise toward the high-density data manifold.",
    visibleControls: ["sampler", "timeT"],
    visibleLayers: ["vectorField"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Select Score SDE sampler.",
      check: (sim: LabD3Sim) => sim.sampler === "sde"
    },
    microCheck: {
      question: "What does the score function $\\nabla_x \\log p_t(x)$ represent?",
      options: [
        "The gradient of log probability density pointing toward higher data density",
        "The exact velocity vector of linear interpolation",
        "The reconstruction loss of an autoencoder",
        "The classifier probability output"
      ],
      correctIndex: 0,
      explanation: "The score function points in the direction of steepest increase in data log-density."
    },
    formalization: {
      label: "Score Matching",
      formula: "s_\\theta(x, t) \\approx \\nabla_x \\log p_t(x)",
      citations: ["ho2020", "song2021"]
    }
  },
  {
    id: "step-2",
    title: "Classifier-Free Guidance (CFG)",
    body: "Classifier-Free Guidance eliminates external classifiers by linearly extrapolating between unconditional and conditional score estimates using scale $w$. Push $w$ higher while watching the target mode hit-rate bar in the bottom-right panel climb sharply toward the chosen class mode.",
    tryPrompt: "Increase CFG Scale to 4.0 to observe sharper conditional steering toward target class.",
    presetPatch: { sampler: "sde", nfeSteps: 20, cfgScale: 1.5, timeT: 0.45, targetClass: 1 },
    bridgePages: [
      {
        id: "bridge-2",
        kicker: "Guidance",
        title: "Steering Without a Classifier",
        body: "By dropping class labels randomly during training, one network learns both conditional and unconditional scores needed for extrapolated steering.",
        callout: "Watch hit rate climb as CFG weight grows."
      }
    ],
    whyExplanation: "CFG amplifies conditional score differences relative to unconditional scores, trading diversity for sample fidelity and class alignment.",
    takeaway: "Higher CFG scales sharpen generation toward the specified class mode.",
    visibleControls: ["cfgScale", "targetClass"],
    visibleLayers: ["conditioning"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Set CFG Scale to at least 3.0.",
      check: (sim: LabD3Sim) => sim.cfgScale >= 3.0
    },
    microCheck: {
      question: "How does CFG modify score guidance?",
      options: [
        "It extrapolates between unconditional and conditional scores using guidance scale w",
        "It replaces the neural network with a random number generator",
        "It forces all trajectories to be perfectly straight lines",
        "It computes exact maximum likelihood without score estimation"
      ],
      correctIndex: 0,
      explanation: "CFG uses $(1+w) s_{\\text{cond}} - w s_{\\text{uncond}}$ or equivalent formulations."
    },
    formalization: {
      label: "Classifier-Free Guidance",
      formula: "\\tilde{s}_t(x) = (1 + w) s_t(x | c) - w s_t(x)",
      citations: ["ho2020", "song2021"]
    }
  },
  {
    id: "step-3",
    title: "Probability Flow ODE vs Stochastic SDE",
    body: "While reverse SDEs inject Langevin Brownian noise at every step, the deterministic Probability Flow ODE removes the noise term and halves the score drift coefficient. Compare trajectory smoothness and arc-to-chord curvature bars between the two samplers on identical marginal densities.",
    tryPrompt: "Switch sampler to Probability Flow ODE and compare trajectory curvature against SDE.",
    presetPatch: { sampler: "sde", nfeSteps: 16, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-3",
        kicker: "Deterministic Flow",
        title: "Removing Diffusion Noise",
        body: "Replacing stochastic Brownian steps with half the score drift produces smooth deterministic paths with identical time-marginals.",
        callout: "Notice curvature drops sharply relative to SDE."
      }
    ],
    whyExplanation: "Probability Flow ODEs enable deterministic encoding, latent manipulation, and exact likelihood evaluation via the instantaneous change of variables formula.",
    takeaway: "Probability Flow ODEs remove stochastic diffusion during sampling while preserving marginal distributions.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["odeSde"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Select Probability Flow ODE sampler.",
      check: (sim: LabD3Sim) => sim.sampler === "pf_ode"
    },
    microCheck: {
      question: "What is the key advantage of Probability Flow ODEs over SDEs?",
      options: [
        "Deterministic trajectories and exact likelihood computation",
        "Requires zero neural network function evaluations",
        "Guarantees zero curvature under all time steps",
        "Eliminates the need for training data"
      ],
      correctIndex: 0,
      explanation: "PF-ODEs are deterministic and allow exact likelihood evaluation."
    },
    formalization: {
      label: "Probability Flow ODE",
      formula: "dx = \\left[ f(x, t) - \\frac{1}{2} g(t)^2 \\nabla_x \\log p_t(x) \\right] dt",
      citations: ["song2021", "snoek2026uvafomo"]
    }
  },
  {
    id: "step-4",
    title: "Rectified Flow Straight Transport",
    body: "Rectified Flow regresses velocity directly onto straight linear interpolations $x_1 - x_0$ between Gaussian noise and clean data. Lower the NFE step budget and watch the curvature bar stay near 1.00, allowing accurate transport with far fewer neural network evaluations.",
    tryPrompt: "Switch sampler to Rectified Flow and reduce NFE steps to 4 to observe high-fidelity low-NFE generation.",
    presetPatch: { sampler: "rectified", nfeSteps: 10, cfgScale: 2.0, timeT: 0.5, targetClass: 0 },
    bridgePages: [
      {
        id: "bridge-4",
        kicker: "Straight Paths",
        title: "Few-Step Sampling via Rectified Flow",
        body: "Linear paths eliminate Euler truncation error caused by curved score trajectories, cutting required inference steps dramatically.",
        callout: "Curvature near 1.00 means almost straight transport."
      }
    ],
    whyExplanation: "Rectified flows straighten transport paths, minimizing curvature and allowing numerical integration in very few steps (NFE < 10).",
    takeaway: "Rectified flows achieve straight trajectories for ultra-fast few-step generation.",
    visibleControls: ["sampler", "nfeSteps"],
    visibleLayers: ["rectifiedFlow"],
    focusHandles: ["timeHandle"],
    goal: {
      prompt: "Select Rectified Flow sampler with NFE <= 6.",
      check: (sim: LabD3Sim) => sim.sampler === "rectified" && sim.nfeSteps <= 6
    },
    formalization: {
      label: "Rectified Flow Velocity",
      formula: "v_\\theta(x, t) = x_1 - x_0",
      citations: ["meanflow2025", "snoek2026uvafomo"]
    }
  }
];

const MASTERY_QUIZ: LabQuizPage[] = [
  {
    id: "quiz-1",
    title: "Score SDE Foundation",
    question: "What do score-based SDE models learn during training?",
    options: [
      "The score function $\\nabla_x \\log p_t(x)$ across noise levels",
      "Exact posterior probabilities using MCMC sampling",
      "Deterministic classification boundaries",
      "Raw discrete tokens via autoregressive cross-entropy"
    ],
    correctIndex: 0,
    hint: "Denoising score matching targets gradients of log density.",
    explanation: "Score models are trained via denoising score matching to estimate $\\nabla_x \\log p_t(x)$."
  },
  {
    id: "quiz-2",
    title: "Probability Flow ODE Equivalence",
    question: "How do Probability Flow ODEs relate to Score SDEs?",
    options: [
      "They require twice as many neural network parameters",
      "They share identical marginal distributions $p_t(x)$ without stochastic noise",
      "They can only be evaluated at $t = 0$",
      "They eliminate the score function entirely"
    ],
    correctIndex: 1,
    hint: "Both share the same marginals.",
    explanation: "The PF-ODE produces the same marginal distributions as the corresponding SDE."
  },
  {
    id: "quiz-3",
    title: "Classifier-Free Guidance Mechanism",
    question: "How does Classifier-Free Guidance (CFG) steer generation?",
    options: [
      "Training an external classifier on latent space embeddings",
      "Adding random Gaussian noise during ODE integration",
      "Extrapolating between unconditional and conditional score predictions",
      "Projecting samples into an L-infinity ball"
    ],
    correctIndex: 2,
    hint: "CFG uses conditional and unconditional score estimates.",
    explanation: "CFG combines unconditional and conditional scores to amplify class adherence."
  },
  {
    id: "quiz-4",
    title: "Rectified Flow Advantages",
    question: "What is the primary benefit of Rectified Flows ([Lab 0.2](#lab=flow-matching-vs-mse)) over traditional diffusion?",
    options: [
      "Infinite capacity without neural network approximation",
      "Elimination of all training data requirements",
      "Deterministic likelihood bounds without ODE integration",
      "Straight transport paths enabling high-quality sampling in few NFE steps"
    ],
    correctIndex: 3,
    hint: "Think about trajectory straightness and NFE.",
    explanation: "Rectified flows straighten trajectories, drastically reducing required inference steps."
  },
  {
    id: "quiz-5",
    title: "Downstream Robotic Diffusion Policies",
    question: "How do [Lab 5.2](#lab=vlm-to-flow-vla-rtc) and [Lab 5.6](#lab=act-diffusion-policy-lineage) utilize diffusion and flow matching?",
    options: [
      "To perform rigid-body kinematics solving without neural networks",
      "To model multi-modal continuous robot action distributions conditioned on visual tokens",
      "To enforce strict impedance control limits on robotic joints",
      "To compute convex collision-free trajectories in simulation"
    ],
    correctIndex: 1,
    hint: "Robot actions are multi-modal.",
    explanation: "Diffusion and flow policies capture multi-modal action distributions for robotic manipulation."
  }
];

const DIVE_DEEPER: DiveDeeperItem[] = [
  {
    id: "dd-1",
    title: "Stochastic Differential Equations and Score Matching",
    category: "theory",
    markdown: "Song et al. (2021) demonstrated that score-based generative models generalize continuous diffusion processes via Ito SDEs. By estimating $\\nabla_x \\log p_t(x)$ via denoising score matching (Ho et al., 2020), reverse-time SDEs and probability flow ODEs synthesize novel samples from Gaussian noise.",
    formula: "dx = \\left[ f(x,t) - \\frac{1}{2} g(t)^2 \\nabla_x \\log p_t(x) \\right] dt + g(t) d\\bar{w}",
    citations: ["ho2020", "song2021"]
  },
  {
    id: "dd-2",
    title: "Rectified Flows and Optimal Transport",
    category: "theory",
    markdown: "Rectified Flow (Flow Matching) constructs ordinary differential equations with straight transport paths between noise and data distributions. By minimizing velocity field regression loss, rectified flows achieve superior sample quality in fewer than 10 function evaluations (NFE), connecting generative modeling to optimal transport theory.",
    formula: "\\min_\\theta \\int_0^1 \\mathbb{E}_{x_0, x_1} [ ||v_\\theta(x_t, t) - (x_1 - x_0)||^2 ] dt",
    citations: ["meanflow2025", "snoek2026uvafomo"]
  },
  {
    id: "dd-3",
    title: "Frontier Applications in Physical AI & Robotics",
    category: "systems",
    markdown: "Modern physical AI architectures ([Lab 5.2](#lab=vlm-to-flow-vla-rtc), [Lab 5.6](#lab=act-diffusion-policy-lineage)) deploy diffusion and flow matching policies for robotic manipulation. Because robot actions are multi-modal and contact-rich, flow-based policies trained with classifier-free guidance execute robust closed-loop dexterous behaviors at high control frequencies.",
    formula: "a_t \\sim \\pi_\\theta(a | s_t, \\text{instruction})",
    citations: ["snoek2026uvafomo", "meanflow2025"]
  }
];

const CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "sampler",
    label: "Sampler",
    options: [
      { value: "rectified", label: "Rectified Flow" },
      { value: "pf_ode", label: "PF ODE" },
      { value: "sde", label: "Score SDE" }
    ]
  },
  {
    kind: "slider",
    key: "nfeSteps",
    label: "NFE Steps",
    min: 2,
    max: 40,
    step: 1
  },
  {
    kind: "slider",
    key: "cfgScale",
    label: "CFG Scale",
    min: 0,
    max: 6,
    step: 0.2
  },
  {
    kind: "slider",
    key: "timeT",
    label: "Time t",
    min: 0.08,
    max: 0.92,
    step: 0.02
  },
  {
    kind: "segment",
    key: "targetClass",
    label: "Target Class",
    options: [
      { value: "0", label: "Class 0" },
      { value: "1", label: "Class 1" }
    ]
  }
];

const PRESETS: LabPreset[] = [
  {
    id: "preset-rectified",
    label: "Rectified Flow (Fast)",
    description: "Straight transport paths with low NFE steps.",
    params: { sampler: "rectified", nfeSteps: 6, cfgScale: 1.5, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "preset-pf-ode",
    label: "PF-ODE (Deterministic)",
    description: "Deterministic probability flow sharing exact diffusion marginals.",
    params: { sampler: "pf_ode", nfeSteps: 14, cfgScale: 2.0, timeT: 0.5, targetClass: 0 }
  },
  {
    id: "preset-sde",
    label: "Score SDE (Stochastic)",
    description: "Stochastic diffusion with Langevin noise and CFG.",
    params: { sampler: "sde", nfeSteps: 20, cfgScale: 3.0, timeT: 0.5, targetClass: 1 }
  }
];

export const labD3ScoreSdeCfgRectified: LabDefinition<LabD3Sim> = {
  slug: "score-sdes-probability-flow-cfg-dit",
  code: "D.3",
  pillarId: "gen_diffusion",
  title: "Score SDEs, PF-ODE, CFG, & Rectified Flows",
  shortTitle: "Score SDE & Rectified Flow",
  subtitle: "Explore score-based SDEs, probability flow ODEs, classifier-free guidance, and rectified flow straight trajectories.",
  tags: ["ML Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "score-dit",
  controlsSummary: "Switch samplers, adjust NFE steps, classifier-free guidance scales, time horizons, and target classes.",
  landmarkPapers: ["ho2020", "song2021", "snoek2026uvafomo", "meanflow2025"],
  defaultParams: DEFAULT_PARAMS,
  controls: CONTROLS,
  presets: PRESETS,
  steps: STEPS,
  introPages: INTRO_PAGES,
  masteryQuiz: MASTERY_QUIZ,
  diveDeeper: DIVE_DEEPER,
  Inspector: LabD3Inspector,

  initSim: (params: LabParams): LabD3Sim => {
    return toSimParams(params);
  },

  resetSim: (sim: LabD3Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD3Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const p = state.sim;
    const res = computeScoreSdeVsOdeVsRf({
      sampler: p.sampler,
      nfeSteps: p.nfeSteps,
      cfgScale: p.cfgScale,
      timeT: p.timeT,
      targetClass: p.targetClass
    });

    ctx.save();
    ctx.clearRect(0, 0, safe.fullW, safe.fullH);

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Vector Field & Trajectories", undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "SNR Schedule & Metrics", undefined, PALETTE.orange);

    // Left Panel: Vector Field & Trajectories
    const lBoxW = left.w - 24;
    const lBoxH = left.h - 40;
    const lSize = Math.min(lBoxW, lBoxH);
    const lCx = left.x + left.w / 2;
    const lCy = left.y + 24 + lBoxH / 2;
    const lx0 = lCx - lSize / 2;
    const ly0 = lCy - lSize / 2;

    ctx.fillStyle = "#fafbfc";
    ctx.strokeStyle = PALETTE.line;
    ctx.fillRect(lx0, ly0, lSize, lSize);
    ctx.strokeRect(lx0, ly0, lSize, lSize);

    const scaleL = (v: number) => lx0 + ((v + 3) / 6) * lSize;
    const scaleLY = (v: number) => ly0 + ((v + 3) / 6) * lSize;

    res.gridVecs.forEach((gv) => {
      const px = scaleL(gv.x);
      const py = scaleLY(gv.y);
      const mag = Math.hypot(gv.vx, gv.vy);
      if (mag < 1e-5) return;
      const cellSpacing = lSize / 15;
      const len = Math.min(cellSpacing * 0.8, mag * 3.5);
      const dx = (gv.vx / mag) * len;
      const dy = (gv.vy / mag) * len;

      ctx.strokeStyle = "rgba(100, 116, 139, 0.4)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + dx, py + dy);
      ctx.stroke();
    });

    const c0Screen = { x: scaleL(-1.5), y: scaleLY(-0.6) };
    const c1Screen = { x: scaleL(1.5), y: scaleLY(0.6) };

    ctx.fillStyle = p.targetClass === 0 ? PALETTE.blue : "rgba(59, 130, 246, 0.4)";
    ctx.beginPath();
    ctx.arc(c0Screen.x, c0Screen.y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = "10px sans-serif";
    ctx.fillText("c0", c0Screen.x - 6, c0Screen.y + 3);

    ctx.fillStyle = p.targetClass === 1 ? PALETTE.orange : "rgba(249, 115, 22, 0.4)";
    ctx.beginPath();
    ctx.arc(c1Screen.x, c1Screen.y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText("c1", c1Screen.x - 6, c1Screen.y + 3);

    res.trajectories.forEach((traj, idx) => {
      if (traj.length < 2) return;
      ctx.strokeStyle = idx % 2 === 0 ? PALETTE.blue : PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.beginPath();
      traj.forEach((pt, k) => {
        const x = scaleL(pt[0]);
        const y = scaleLY(pt[1]);
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });

    // Right Panel top: SNR curve
    const rW = right.w - 24;
    const isCompact = right.h < 220;
    const rH = Math.max(48, (right.h - (isCompact ? 20 : 32)) / 2);
    const rx0 = right.x + 12;
    const ry0 = right.y + (isCompact ? 6 : 12);

    ctx.fillStyle = "#fafbfc";
    ctx.strokeStyle = PALETTE.line;
    ctx.fillRect(rx0, ry0, rW, rH);
    ctx.strokeRect(rx0, ry0, rW, rH);

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompact ? "10px sans-serif" : "11px sans-serif";
    ctx.fillText(isCompact ? "VP SNR (dB vs t)" : "Cosine VP SNR Curve (dB vs t)", rx0 + 8, ry0 + 13);

    const snr = res.snrCurve;
    if (snr.length > 1) {
      const minT = snr[0].t;
      const maxT = snr[snr.length - 1].t;
      const minDb = Math.min(...snr.map((s) => s.snrDb));
      const maxDb = Math.max(...snr.map((s) => s.snrDb));

      const toX = (t: number) => rx0 + 20 + ((t - minT) / (maxT - minT)) * (rW - 40);
      const toY = (db: number) => ry0 + rH - 8 - ((db - minDb) / Math.max(1, maxDb - minDb)) * Math.max(14, rH - 28);

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      snr.forEach((s, i) => {
        const x = toX(s.t);
        const y = toY(s.snrDb);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      const curX = toX(p.timeT);
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(curX, ry0 + 18);
      ctx.lineTo(curX, ry0 + rH - 6);
      ctx.stroke();
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText(`t=${p.timeT.toFixed(2)}`, clamp(curX + 4, rx0 + 6, rx0 + rW - 42), ry0 + 28);
    }

    // Right Panel bottom: Metrics comparison
    const rB_y0 = ry0 + rH + (isCompact ? 8 : 10);
    const rB_h = Math.max(52, right.y + right.h - rB_y0 - 6);

    ctx.fillStyle = "#fafbfc";
    ctx.strokeStyle = PALETTE.line;
    ctx.fillRect(rx0, rB_y0, rW, rB_h);
    ctx.strokeRect(rx0, rB_y0, rW, rB_h);

    ctx.fillStyle = PALETTE.ink;
    ctx.font = isCompact ? "10px sans-serif" : "11px sans-serif";
    ctx.fillText(isCompact ? "Curvature & Hit Rate" : "Curvature & Hit Rate Comparison", rx0 + 8, rB_y0 + 13);

    const barW = Math.min(44, Math.max(24, (rW - 80) * 0.35));
    const maxBarH = Math.max(12, rB_h - 46);
    const b1x = rx0 + Math.round(rW * 0.25 - barW * 0.5);
    const b2x = rx0 + Math.round(rW * 0.72 - barW * 0.5);

    const curvH = Math.max(0, Math.min(maxBarH, ((res.meanCurvature - 1) / 8) * maxBarH));
    const hitH = Math.max(0, Math.min(maxBarH, res.targetModeHitRate * maxBarH));
    const baseY = rB_y0 + rB_h - 16;

    ctx.fillStyle = PALETTE.blue;
    ctx.fillRect(b1x, baseY - curvH, barW, curvH);
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "10px sans-serif";
    ctx.fillText("Curvature", b1x - 4, rB_y0 + rB_h - 4);
    if (!isCompact || curvH <= maxBarH - 2) {
      ctx.fillText(res.meanCurvature.toFixed(2), b1x + 4, Math.max(rB_y0 + 26, baseY - curvH - 4));
    }

    ctx.fillStyle = PALETTE.orange;
    ctx.fillRect(b2x, baseY - hitH, barW, hitH);
    ctx.fillStyle = PALETTE.ink;
    ctx.fillText("Hit Rate", b2x + 2, rB_y0 + rB_h - 4);
    if (!isCompact || hitH <= maxBarH - 2) {
      ctx.fillText(`${Math.round(res.targetModeHitRate * 100)}%`, b2x + 6, Math.max(rB_y0 + 26, baseY - hitH - 4));
    }

    ctx.restore();

    const handles = labD3ScoreSdeCfgRectified.getHandles
      ? labD3ScoreSdeCfgRectified.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD3Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const rHeaderY = panels.right.y + 34;
    const rInnerH = Math.max(80, panels.right.h - 46);
    const rW = Math.max(80, panels.right.w - 24);
    const rH = (rInnerH - 50) / 2;
    const rx0 = panels.right.x + 12;
    const ry0 = rHeaderY + 24;
    const curX = rx0 + 20 + ((state.sim.timeT - 0.01) / 0.98) * (rW - 40);
    return [
      {
        id: "timeHandle",
        x: clamp(curX, panels.right.x + 24, panels.right.x + panels.right.w - 24),
        y: clamp(ry0 + rH - 18, panels.right.y + 44, panels.right.y + panels.right.h - 24),
        radius: 10,
        label: `t=${state.sim.timeT.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pctx: PointerCtx, sim: LabD3Sim) => {
    if (handleId === "timeHandle") {
      sim.timeT = clamp(sim.timeT + pctx.dx * 0.003, 0.08, 0.92);
    }
  },

  getHud: (sim: LabD3Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeScoreSdeVsOdeVsRf({
      sampler: sim.sampler,
      nfeSteps: sim.nfeSteps,
      cfgScale: sim.cfgScale,
      timeT: sim.timeT,
      targetClass: sim.targetClass
    });
    const samplerLabel =
      sim.sampler === "pf_ode"
        ? "PF-ODE"
        : sim.sampler === "sde"
          ? "Score SDE"
          : "Rectified";

    return [
      { label: "Sampler", value: samplerLabel },
      { label: "NFE", value: String(sim.nfeSteps) },
      { label: "Curvature", value: res.meanCurvature.toFixed(2) },
      { label: "Hit Rate", value: `${Math.round(res.targetModeHitRate * 100)}%` }
    ];
  }
};
