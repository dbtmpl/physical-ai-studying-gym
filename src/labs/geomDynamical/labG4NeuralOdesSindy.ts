import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeNeuralOdeAndSindy } from "../../sim/dynamicalCausalSeqCore";
import type { Vec2 } from "../../sim/mlTheoryCore";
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

export interface LabG4Sim {
  view: "ode" | "sindy";
  alpha: number;
  omega: number;
  eulerSteps: number;
  rkTol: number;
  sindyNoise: number;
  sindyLambda: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "ode",
  alpha: 0.25,
  omega: 1.4,
  eulerSteps: 14,
  rkTol: 0.02,
  sindyNoise: 0.03,
  sindyLambda: 0.12
};

function toSimParams(params: LabParams): LabG4Sim {
  const viewRaw = String(params.view ?? "ode");
  const view: "ode" | "sindy" = viewRaw === "sindy" ? "sindy" : "ode";
  const alpha = clamp(Number(params.alpha ?? 0.25), 0.05, 1.0);
  const omega = clamp(Number(params.omega ?? 1.4), 0.5, 3.0);
  const eulerSteps = clamp(Math.round(Number(params.eulerSteps ?? 14)), 6, 40);
  const rkTol = clamp(Number(params.rkTol ?? 0.02), 0.005, 0.1);
  const sindyNoise = clamp(Number(params.sindyNoise ?? 0.03), 0.0, 0.15);
  const sindyLambda = clamp(Number(params.sindyLambda ?? 0.12), 0.01, 0.4);
  const lastParamsKey = `${view}|${alpha.toFixed(3)}|${omega.toFixed(3)}|${eulerSteps}|${rkTol.toFixed(3)}|${sindyNoise.toFixed(3)}|${sindyLambda.toFixed(3)}`;
  return { view, alpha, omega, eulerSteps, rkTol, sindyNoise, sindyLambda, lastParamsKey };
}

function syncSimWithParams(sim: LabG4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabG4Inspector: React.FC<LabInspectorProps<LabG4Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "ode", label: "Neural ODE" },
        { key: "sindy", label: "SINDy Discovery" }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Euler Steps: ${p.eulerSteps}`),
      React.createElement("input", {
        type: "range",
        min: 6,
        max: 40,
        step: 2,
        value: p.eulerSteps,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("eulerSteps", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Adaptive RK Tol: ${p.rkTol.toFixed(3)}`),
      React.createElement("input", {
        type: "range",
        min: 0.005,
        max: 0.1,
        step: 0.005,
        value: p.rkTol,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("rkTol", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `SINDy Noise: ${p.sindyNoise.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 0.15,
        step: 0.01,
        value: p.sindyNoise,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sindyNoise", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `STLSQ Threshold lambda: ${p.sindyLambda.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.01,
        max: 0.4,
        step: 0.02,
        value: p.sindyLambda,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sindyLambda", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labG4NeuralOdesSindy: LabDefinition<LabG4Sim> = {
  slug: "neural-odes-adjoint-sindy-discovery",
  code: "G.4",
  pillarId: "geom_dynamical",
  title: "Neural ODEs, Continuous Adjoints & SINDy Sparse Discovery",
  shortTitle: "Neural ODEs & SINDy",
  subtitle: "Continuous-depth ODE integration, O(1)-memory adjoint sensitivity, and STLSQ sparse governing-equation discovery.",
  tags: ["ML Theory", "Physics Theory", "Foundational"],
  previewKind: "neural-ode-sindy",
  controlsSummary: "Switch between Neural ODE and SINDy discovery views, vary Euler steps, adaptive RK tolerance, noise, and STLSQ threshold lambda.",
  landmarkPapers: ["chen2018neuralode", "brunton2016sindy", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabG4Sim => toSimParams(params),
  resetSim: (sim: LabG4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "coarse-euler",
      label: "Coarse Euler",
      description: "Low-step explicit Euler integration exhibiting truncation drift and phase error.",
      params: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "tight-rk",
      label: "Tight Adaptive RK",
      description: "High-precision adaptive Runge-Kutta solver tracking ground truth closely with low NFE.",
      params: { view: "ode", eulerSteps: 28, rkTol: 0.005, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "sindy-noisy",
      label: "Noisy Sparse Discovery",
      description: "Sparse identification under sensor noise demonstrating threshold pruning sensitivity.",
      params: { view: "sindy", sindyNoise: 0.08, sindyLambda: 0.01, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "sindy-sparse",
      label: "Clean STLSQ Recovery",
      description: "Optimal STLSQ thresholding recovering true governing library terms cleanly.",
      params: { view: "sindy", sindyNoise: 0.03, sindyLambda: 0.14, alpha: 0.25, omega: 1.4 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "Neural ODE", value: "ode" },
        { label: "SINDy Discovery", value: "sindy" }
      ]
    },
    {
      kind: "slider",
      key: "eulerSteps",
      label: "Euler Steps",
      min: 6,
      max: 40,
      step: 2,
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "ode"
    },
    {
      kind: "slider",
      key: "rkTol",
      label: "Adaptive RK Tolerance",
      min: 0.005,
      max: 0.1,
      step: 0.005,
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "ode"
    },
    {
      kind: "slider",
      key: "sindyNoise",
      label: "SINDy Sensor Noise",
      min: 0.0,
      max: 0.15,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "sindy") === "sindy"
    },
    {
      kind: "slider",
      key: "sindyLambda",
      label: "STLSQ Threshold lambda",
      min: 0.01,
      max: 0.4,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "sindy") === "sindy"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Residual Networks",
      title: "ResNets as Discrete Euler ODEs",
      body: "Residual networks define layer updates as $z_{t+1} = z_t + f(z_t, \\theta)$. Taking the continuous limit $\\Delta t \\to 0$ turns discrete residual layers into ordinary differential equations parametrized by neural weights.",
      callout: "ResNets are discretized Euler approximations of continuous-depth Neural ODEs.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-2",
      kicker: "Continuous Depth",
      title: "Neural ODE Integration & Adaptive Solvers",
      body: "Neural ODEs parametrize the derivative function $dz/dt = f(z(t), t, \\theta)$ with a neural network. Evaluation requires numerical solvers like Runge-Kutta, which adapt step sizes to maintain tight error bounds while minimizing function evaluations (NFE).",
      callout: "Adaptive ODE solvers adjust integration steps dynamically based on local truncation error.",
      presetPatch: { view: "ode", eulerSteps: 28, rkTol: 0.005, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-3",
      kicker: "Constant Memory",
      title: "Continuous Adjoint Sensitivity Method",
      body: "Backpropagating through discrete solver steps requires storing intermediate activations, scaling memory with step count $O(N)$. The continuous adjoint method solves a second ODE backward in time, computing gradients with $O(1)$ memory, linking closely to conformal flows in [Lab 0.3](#lab=adjoints-and-conformal).",
      callout: "Adjoint sensitivity computes gradients by integrating backward in constant memory.",
      presetPatch: { view: "ode", eulerSteps: 16, rkTol: 0.02, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-4",
      kicker: "Probability Flow",
      title: "Generative Flows & Continuous Diffusion",
      body: "Diffusion models and normalizing flows transport probability distributions along continuous vector fields. Score-based ordinary differential equations generalize generative modeling, tying into score SDEs in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit).",
      callout: "Continuous vector fields transport probability densities smoothly across latent space.",
      presetPatch: { view: "ode", eulerSteps: 20, rkTol: 0.01, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-5",
      kicker: "Symbolic Discovery",
      title: "SINDy Sparse Governing Equations",
      body: "Sparse Identification of Nonlinear Dynamics (SINDy) constructs a library of candidate nonlinear functions (polynomials, trig terms) and uses Sequential Thresholded Least Squares (STLSQ) to discover compact governing equations from trajectory data.",
      callout: "STLSQ sparsification isolates true physical terms from noisy candidate libraries.",
      presetPatch: { view: "sindy", sindyNoise: 0.04, sindyLambda: 0.14, alpha: 0.25, omega: 1.4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Euler Truncation Error & Step Count",
      body: "In the left phase portrait, the green curve is the ground-truth reference trajectory, while the red dashed curve plots explicit Euler integration with limited steps. When Euler step count is too low, accumulated truncation error causes severe phase drift and orbital divergence. Raise the Euler step count so the error drops below acceptable thresholds.",
      tryPrompt: "Raise Euler Steps to 24 or higher so eulerError drops below 0.4.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 },
      visibleControls: ["eulerSteps"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Explicit Euler methods incur local truncation errors proportional to $O(\\Delta t^2)$, accumulating into $O(\\Delta t)$ global error over fixed intervals.",
      takeaway: "Increasing step count reduces explicit discretization error at the expense of higher computation time.",
      goal: {
        prompt: "Raise Euler Steps to 24 or higher in Neural ODE view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return sim.view === "ode" && sim.eulerSteps >= 24 && res.eulerError < 0.4;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return `steps = ${sim.eulerSteps}, eulerError = ${res.eulerError.toFixed(3)} (target < 0.4)`;
        }
      },
      formalization: {
        label: "Explicit Euler Step",
        formula: "z_{k+1} = z_k + \\Delta t f(z_k, t_k)",
        citations: ["chen2018neuralode", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why do explicit Euler integration schemes exhibit phase drift over long simulation horizons?",
        options: [
          "Because they evaluate derivatives at infinite future time points",
          "Because local truncation errors accumulate linearly into global discretization drift",
          "Because neural network weights decay exponentially to zero",
          "Because adaptive step sizes force the simulation time to reverse"
        ],
        correctIndex: 1,
        explanation: "Each step incurs local error $O(\\Delta t^2)$, which accumulates over $N$ steps into global error of order $O(\\Delta t)$."
      }
    },
    {
      id: "step-2",
      title: "Adaptive Runge-Kutta Tolerance",
      body: "Switching from fixed-step Euler to adaptive Runge-Kutta integration allows solvers to dynamically refine steps where gradients change rapidly. Tighten the adaptive Runge-Kutta tolerance parameter so the integration error drops below strict precision limits while preserving efficient function evaluation counts.",
      tryPrompt: "Tighten Adaptive RK Tolerance to 0.015 or lower so rkError drops below 0.05.",
      presetPatch: { view: "ode", eulerSteps: 16, rkTol: 0.08, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Adaptive Solvers",
          title: "Controlling Error Bounds Dynamically",
          body: "Adaptive step-size control evaluates embedding error estimates at each substep, shrinking $\\Delta t$ in turbulent regions and expanding it in smooth regimes.",
          callout: "Lower tolerance parameters force solvers to take smaller, highly accurate integration steps."
        }
      ],
      visibleControls: ["rkTol"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Higher-order Runge-Kutta methods combined with step doubling or embedded error estimators guarantee bounded numerical precision across stiff dynamical systems.",
      takeaway: "Adaptive tolerances ensure high fidelity without wasting compute on smooth trajectory arcs.",
      goal: {
        prompt: "Tighten Adaptive RK Tolerance to 0.015 or lower in Neural ODE view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return sim.view === "ode" && sim.rkTol <= 0.015 && res.rkError < 0.05;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return `rkTol = ${sim.rkTol.toFixed(3)}, rkError = ${res.rkError.toFixed(3)} (target < 0.05)`;
        }
      },
      formalization: {
        label: "Embedded Runge-Kutta Error",
        formula: "\\|z_{n+1} - \\hat{z}_{n+1}\\| < \\text{tol}",
        citations: ["chen2018neuralode", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the primary advantage of adaptive Runge-Kutta solvers over fixed-step integrators in Neural ODEs?",
        options: [
          "They guarantee zero memory consumption during backpropagation",
          "They dynamically adjust step sizes to maintain error bounds while saving compute on smooth intervals",
          "They eliminate the need to evaluate neural network gradients",
          "They convert stiff differential equations into linear algebraic systems"
        ],
        correctIndex: 1,
        explanation: "Adaptive solvers take large steps where dynamics are smooth and small steps where gradients change rapidly."
      }
    },
    {
      id: "step-3",
      title: "SINDy Noise & STLSQ Thresholding",
      body: "Switching to the SINDy Discovery view reveals bar charts comparing true governing coefficients against discovered sparse coefficients across seven library terms. Under sensor noise, unregularized regression fits spurious nonzero coefficients to noise artifacts. Raise the STLSQ threshold lambda to prune noisy false terms and clean up active term counts.",
      tryPrompt: "Raise STLSQ Threshold lambda to 0.10 or higher so activeTermsCount drops to 6 or fewer.",
      presetPatch: { view: "sindy", sindyNoise: 0.08, sindyLambda: 0.01, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sparse Regression",
          title: "Pruning Spurious Library Terms",
          body: "Sequential Thresholded Least Squares (STLSQ) iteratively fits coefficients and zeroes out terms falling below threshold lambda, enforcing parsimony in physical model discovery.",
          callout: "Higher lambda thresholds eliminate noisy coefficients while preserving true dynamical drivers."
        }
      ],
      visibleControls: ["sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Parsimonious model discovery prevents overfitting by balancing goodness-of-fit against model complexity via sparse regularization.",
      takeaway: "STLSQ thresholding successfully isolates true governing equations from noisy sensor measurements.",
      goal: {
        prompt: "Raise STLSQ Threshold lambda to 0.10 or higher in SINDy Discovery view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return sim.view === "sindy" && sim.sindyLambda >= 0.10 && res.sindy.activeTermsCount <= 6;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return `lambda = ${sim.sindyLambda.toFixed(2)}, activeTerms = ${res.sindy.activeTermsCount} (target <= 6)`;
        }
      },
      formalization: {
        label: "STLSQ Thresholding",
        formula: "\\min \\| \\Theta(X)\\Xi - \\dot{X} \\|_2^2 + \\lambda \\| \\Xi \\|_0",
        citations: ["brunton2016sindy", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What role does threshold parameter lambda play in Sequential Thresholded Least Squares (STLSQ)?",
        options: [
          "It determines the learning rate for gradient descent optimization",
          "It sets the coefficient magnitude cutoff below which candidate library terms are zeroed out",
          "It controls the temperature of the underlying Gumbel-Softmax distribution",
          "It defines the step size for numerical Runge-Kutta integration"
        ],
        correctIndex: 1,
        explanation: "STLSQ zeroes out any candidate coefficients falling below threshold lambda to enforce model sparseness."
      }
    },
    {
      id: "step-4",
      title: "Optimizing SINDy L2 Recovery Error",
      body: "Fine-tuning the STLSQ threshold under low sensor noise allows precise recovery of nonlinear dynamical coefficients (such as cubic restoring forces). Adjust threshold lambda into the optimal window so the learned coefficients match true governing equations with low L2 error.",
      tryPrompt: "Lower STLSQ Threshold lambda to 0.16 or lower (with low noise) so sindyL2Error drops below 0.15.",
      presetPatch: { view: "sindy", sindyNoise: 0.03, sindyLambda: 0.36, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Optimal Parsimony",
          title: "Balancing Sparsity and Coefficient Accuracy",
          body: "If lambda is set too high, true physical coefficients are mistakenly thresholded to zero, increasing recovery error. Finding the sweet spot preserves true terms while zeroing noise.",
          callout: "Watch sindyL2Error drop as learned coefficients align with ground-truth physics."
        }
      ],
      visibleControls: ["sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Optimal threshold tuning ensures that true nonlinear terms are retained without picking up spurious regression noise.",
      takeaway: "Precise hyperparameter tuning in SINDy unlocks faithful discovery of hidden physical laws from data.",
      goal: {
        prompt: "Lower STLSQ Threshold lambda to 0.16 or lower in SINDy Discovery view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return sim.view === "sindy" && sim.sindyLambda <= 0.16 && res.sindy.sindyL2Error < 0.15;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({ alpha: sim.alpha, omega: sim.omega, eulerSteps: sim.eulerSteps, rkTol: sim.rkTol, sindyNoise: sim.sindyNoise, sindyLambda: sim.sindyLambda });
          return `lambda = ${sim.sindyLambda.toFixed(2)}, sindyL2Error = ${res.sindy.sindyL2Error.toFixed(3)} (target < 0.15)`;
        }
      },
      formalization: {
        label: "Sparse Coefficient Recovery",
        formula: "\\| \\Xi_{\\text{true}} - \\Xi_{\\text{learned}} \\|_2 < \\epsilon",
        citations: ["brunton2016sindy", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens if the STLSQ threshold lambda is set excessively high during SINDy discovery?",
        options: [
          "All noise terms are removed and true coefficients are recovered with zero error",
          "True active governing coefficients are incorrectly thresholded to zero, increasing model error",
          "The ODE solver switches from Runge-Kutta to explicit Euler automatically",
          "Sensor noise increases exponentially"
        ],
        correctIndex: 1,
        explanation: "Over-thresholding zeroes out genuine physical coefficients along with noise, leading to high representation error."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "ResNet Continuous Limit",
      kicker: "Foundations",
      question: "In what sense is a Residual Network (ResNet) equivalent to a Neural ODE?",
      options: [
        "ResNets use infinite memory layers while Neural ODEs use zero memory",
        "ResNet residual blocks are discrete Euler discretization steps of a continuous differential equation",
        "ResNets cannot be integrated numerically",
        "ResNets replace activation functions with STLSQ thresholding"
      ],
      correctIndex: 1,
      hint: "Think about taking the limit as layer step size approaches zero.",
      explanation: "Discrete residual updates $z_{t+1} = z_t + f(z_t)$ mirror Euler integration steps of $dz/dt = f(z, t)$."
    },
    {
      id: "quiz-2",
      title: "Adjoint Memory Complexity",
      kicker: "Adjoints",
      question: "What is the key computational benefit of the continuous adjoint sensitivity method over standard backpropagation through solver steps?",
      options: [
        "It reduces gradient computation time to zero",
        "It reduces activation memory complexity from $O(N)$ solver steps to $O(1)$ constant memory",
        "It eliminates numerical stiffness in differential equations",
        "It requires no derivative evaluations during backward passes"
      ],
      correctIndex: 1,
      hint: "Consider how gradients are computed by running an ODE backward in time.",
      explanation: "The adjoint method reconstructs states backward by solving an augmented ODE, avoiding storage of all intermediate forward activations."
    },
    {
      id: "quiz-3",
      title: "SINDy Library Construction",
      kicker: "Discovery",
      question: "What is the primary purpose of the candidate library matrix $\\Theta(X)$ in SINDy?",
      options: [
        "To store neural network weight matrices across layers",
        "To generate random Gumbel noise for subset sampling",
        "To evaluate nonlinear candidate functions (polynomials, trig terms) against trajectory measurements",
        "To compute adaptive step sizes for Runge-Kutta integration"
      ],
      correctIndex: 2,
      hint: "Library columns represent candidate basis functions like $x$, $x^2$, $xy$, etc.",
      explanation: "$\\Theta(X)$ contains evaluated candidate functions whose sparse linear combination reconstructs system derivatives."
    },
    {
      id: "quiz-4",
      title: "STLSQ Sparsification",
      kicker: "Algorithms",
      question: "How does Sequential Thresholded Least Squares achieve parsimonious models?",
      options: [
        "By recursively fitting least squares and zeroing out coefficients below a threshold lambda",
        "By training deep neural networks with dropout",
        "By enforcing strict probability simplex constraints",
        "By running continuous adjoint integration forward in time"
      ],
      correctIndex: 0,
      hint: "Sequential thresholding prunes weak coefficients iteratively.",
      explanation: "STLSQ alternates standard least-squares regression with thresholding to eliminate statistically insignificant terms."
    },
    {
      id: "quiz-5",
      title: "Adaptive Solvers and NFE",
      kicker: "Numerics",
      question: "Why do adaptive ODE solvers track Number of Function Evaluations (NFE)?",
      options: [
        "To enforce constant memory bounds during forward passes",
        "To determine the exact sensor noise variance in SINDy",
        "To calculate the probability simplex vertex coordinates",
        "To measure computational cost and solver efficiency across varying tolerances"
      ],
      correctIndex: 3,
      hint: "NFE counts how many times $f(z, t)$ is invoked.",
      explanation: "NFE quantifies the computational workload required by adaptive integration algorithms to meet error tolerances."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Neural Ordinary Differential Equations",
      category: "theory",
      markdown: "Chen et al. (2018) introduced Neural ODEs, parametrizing continuous hidden state dynamics with neural networks and enabling continuous-depth models with O(1) memory adjoint backpropagation.",
      formula: "\\frac{dz(t)}{dt} = f(z(t), t, \\theta), \\quad z(T) = z(0) + \\int_0^T f(z(t), t, \\theta) dt",
      citations: ["chen2018neuralode"]
    },
    {
      id: "dd-2",
      title: "Sparse Identification of Nonlinear Dynamics (SINDy)",
      category: "architecture",
      markdown: "Brunton, Proctor, and Kutz (2016) developed SINDy to discover governing physical laws from measurement data by combining sparse regression with candidate function libraries.",
      formula: "\\dot{X} = \\Theta(X)\\Xi",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-3",
      title: "UvA Deep Learning II: Dynamical Systems & Flows",
      category: "systems",
      markdown: "The University of Amsterdam Deep Learning curriculum covers continuous-time latent models, normalizing flows, score-based SDEs, and physics-informed discovery methods.",
      formula: "p_t(z_t) = p_0(z_0) \\exp\\left(-\\int_0^t \\nabla \\cdot f(z_s, s) ds\\right)",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 20,
        radius: 10,
        label: "drag alpha/omega"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG4Sim) => {
    if (handleId === "sim-handle") {
      sim.alpha = clamp(sim.alpha + pointer.dx * 0.002, 0.05, 1.0);
      sim.omega = clamp(sim.omega - pointer.dy * 0.002, 0.5, 3.0);
    }
  },

  getHud: (sim: LabG4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeNeuralOdeAndSindy({
      alpha: sim.alpha,
      omega: sim.omega,
      eulerSteps: sim.eulerSteps,
      rkTol: sim.rkTol,
      sindyNoise: sim.sindyNoise,
      sindyLambda: sim.sindyLambda
    });
    if (sim.view === "ode") {
      return [
        { label: "Euler Steps", value: String(sim.eulerSteps), tone: "blue" },
        { label: "Euler Error", value: res.eulerError.toFixed(3), tone: res.eulerError < 0.4 ? "green" : "red" },
        { label: "RK Error", value: res.rkError.toFixed(3), tone: res.rkError < 0.05 ? "green" : "amber" },
        { label: "RK NFE", value: String(res.rkNfe), tone: "purple" }
      ];
    } else {
      return [
        { label: "SINDy Lambda", value: sim.sindyLambda.toFixed(2), tone: "blue" },
        { label: "Active Terms", value: String(res.sindy.activeTermsCount), tone: res.sindy.activeTermsCount <= 6 ? "green" : "orange" },
        { label: "SINDy L2 Err", value: res.sindy.sindyL2Error.toFixed(3), tone: res.sindy.sindyL2Error < 0.15 ? "green" : "red" },
        { label: "Noise Level", value: sim.sindyNoise.toFixed(2), tone: "ink" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG4Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeNeuralOdeAndSindy({
      alpha: sim.alpha,
      omega: sim.omega,
      eulerSteps: sim.eulerSteps,
      rkTol: sim.rkTol,
      sindyNoise: sim.sindyNoise,
      sindyLambda: sim.sindyLambda
    });

    if (sim.view === "ode") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Neural ODE Phase Portrait", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Error, NFE & Adjoint Gradients", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Draw 2D phase portrait in left panel
      const cx = left.x + left.w * 0.5;
      const cy = left.y + left.h * 0.5;
      const scale = Math.min(left.w, left.h) * 0.35;

      ctx.save();
      // Axis grid
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left.x + 20, cy);
      ctx.lineTo(left.x + left.w - 20, cy);
      ctx.moveTo(cx, left.y + 20);
      ctx.lineTo(cx, left.y + left.h - 20);
      ctx.stroke();

      // Helper to map coordinate
      const toScreen = (p: Vec2): [number, number] => [
        cx + p[0] * scale,
        cy - p[1] * scale
      ];

      // Reference trajectory (green)
      if (res.refTrajectory.length > 1) {
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        const start = toScreen(res.refTrajectory[0]);
        ctx.moveTo(start[0], start[1]);
        for (let i = 1; i < res.refTrajectory.length; i++) {
          const pt = toScreen(res.refTrajectory[i]);
          ctx.lineTo(pt[0], pt[1]);
        }
        ctx.stroke();
      }

      // Euler trajectory (red dashed)
      if (res.eulerTrajectory.length > 1) {
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.8;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        const start = toScreen(res.eulerTrajectory[0]);
        ctx.moveTo(start[0], start[1]);
        for (let i = 1; i < res.eulerTrajectory.length; i++) {
          const pt = toScreen(res.eulerTrajectory[i]);
          ctx.lineTo(pt[0], pt[1]);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // RK trajectory (blue)
      if (res.rkTrajectory.length > 1) {
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        const start = toScreen(res.rkTrajectory[0]);
        ctx.moveTo(start[0], start[1]);
        for (let i = 1; i < res.rkTrajectory.length; i++) {
          const pt = toScreen(res.rkTrajectory[i]);
          ctx.lineTo(pt[0], pt[1]);
        }
        ctx.stroke();
      }

      // Legend
      const legX = left.x + 12;
      const legY = left.y + 18;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";

      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(legX, legY, 12, 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText("True Ref", legX + 16, legY + 4);

      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(legX, legY + 14, 12, 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Euler (${sim.eulerSteps})`, legX + 16, legY + 18);

      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(legX, legY + 28, 12, 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Adaptive RK (NFE:${res.rkNfe})`, legX + 16, legY + 32);

      // Right panel: Error bars and Adjoint vs Finite Diff
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + (isCompact ? 18 : 24);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText("Trajectory Integration Errors", rx, ry);
      ry += isCompact ? 16 : 22;

      const maxErr = Math.max(0.6, res.eulerError, res.rkError);
      const eW = Math.max(4, Math.min(rw, (res.eulerError / maxErr) * rw));
      const rkW = Math.max(4, Math.min(rw, (res.rkError / maxErr) * rw));

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(rx, ry, eW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Euler Error: ${res.eulerError.toFixed(3)}`, rx, ry - 3);
      ry += isCompact ? 28 : 34;

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 14);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, rkW, 14);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Adaptive RK Error: ${res.rkError.toFixed(3)}`, rx, ry - 3);
      ry += isCompact ? 28 : 34;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      if (ry + 16 < right.y + right.h) {
        ctx.fillText("Adjoint vs Finite Diff Gradient", rx, ry);
      }
      ry += isCompact ? 16 : 20;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Adjoint Grad: [${res.adjointGrad[0].toFixed(3)}, ${res.adjointGrad[1].toFixed(3)}]`, rx, ry);
      }
      ry += 16;
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Finite Diff:  [${res.finiteDiffGrad[0].toFixed(3)}, ${res.finiteDiffGrad[1].toFixed(3)}]`, rx, ry);
      }
      ry += 18;
      if (ry + 14 < right.y + right.h) {
        ctx.fillText(`Adjoint Rel Error: ${(res.adjointRelError * 100).toFixed(2)}%`, rx, ry);
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "SINDy X Coefficients (True vs Learned)", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "SINDy Y Coefficients & Sparsity", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      ctx.save();
      const terms = res.sindy.terms;
      const numTerms = terms.length;
      const topPad = 14;
      const botPad = 36;
      const rowH = Math.max(12, (left.h - topPad - botPad) / numTerms);
      const labelW = isCompact ? 48 : 64;
      const barMaxW = Math.max(40, (left.w - labelW - 36) * 0.5);
      const startX = left.x + 10;

      // Draw X coefficients on left panel
      for (let i = 0; i < numTerms; i++) {
        const y = left.y + topPad + i * rowH;
        const trueC = res.sindy.trueCoeffsX[i];
        const learnedC = res.sindy.learnedCoeffsX[i];

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(terms[i], startX + labelW - 4, y + rowH * 0.65);

        const bx = startX + labelW;
        const bh = Math.max(4, rowH - 4);

        // True coeff bar (green)
        const tW = Math.abs(trueC) * 30;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, y + 2, barMaxW, bh);
        ctx.fillStyle = PALETTE.green;
        ctx.fillRect(bx, y + 2, Math.min(barMaxW, Math.max(2, tW)), bh);

        // Learned coeff bar (blue or orange if zeroed)
        const lW = Math.abs(learnedC) * 30;
        const lx = bx + barMaxW + 8;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(lx, y + 2, barMaxW, bh);
        ctx.fillStyle = Math.abs(learnedC) > 0.001 ? PALETTE.blue : PALETTE.sub;
        ctx.fillRect(lx, y + 2, Math.min(barMaxW, Math.max(2, lW)), bh);
      }

      // Draw Y coefficients and metrics on right panel
      const rx = right.x + 14;
      let ry = right.y + 18;
      ctx.textAlign = "left";

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`STLSQ lambda: ${sim.sindyLambda.toFixed(2)} | Noise: ${sim.sindyNoise.toFixed(2)}`, rx, ry);
      ry += 18;

      ctx.fillStyle = PALETTE.green;
      ctx.font = isCompact ? "10px sans-serif" : "11px sans-serif";
      ctx.fillText(`Active Terms Count: ${res.sindy.activeTermsCount} / ${numTerms * 2}`, rx, ry);
      ry += 16;

      ctx.fillStyle = PALETTE.purple;
      ctx.fillText(`SINDy L2 Error: ${res.sindy.sindyL2Error.toFixed(4)}`, rx, ry);
      ry += 20;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText("Y Library Coefficients (Learned)", rx, ry);
      ry += 14;

      const yRowH = Math.max(10, (right.h - (ry - right.y) - 10) / numTerms);
      for (let i = 0; i < numTerms; i++) {
        const y = ry + i * yRowH;
        const trueCy = res.sindy.trueCoeffsY[i];
        const learnedCy = res.sindy.learnedCoeffsY[i];

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(`${terms[i]}: True ${trueCy.toFixed(2)} | Learned ${learnedCy.toFixed(2)}`, rx, y + 8);
      }

      ctx.restore();
    }

    const handles = labG4NeuralOdesSindy.getHandles
      ? labG4NeuralOdesSindy.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabG4Inspector
};
