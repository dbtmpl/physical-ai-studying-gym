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
  computeNeuralOdeAndSindy,
  computeNeuralOdeMemoryAndCrossing
} from "../../sim/dynamicalCausalSeqCore";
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
  view: "ode" | "adjoint" | "sindy";
  alpha: number;
  omega: number;
  eulerSteps: number;
  rkTol: number;
  solverSteps: number;
  augmented: boolean;
  coupling: number;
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
  solverSteps: 64,
  augmented: false,
  coupling: 1.0,
  sindyNoise: 0.03,
  sindyLambda: 0.12
};

function buildParamsKey(p: Omit<LabG4Sim, "lastParamsKey">): string {
  return [
    p.view,
    p.alpha.toFixed(3),
    p.omega.toFixed(3),
    p.eulerSteps,
    p.rkTol.toFixed(3),
    p.solverSteps,
    p.augmented ? "1" : "0",
    p.coupling.toFixed(2),
    p.sindyNoise.toFixed(3),
    p.sindyLambda.toFixed(3)
  ].join("|");
}

function toSimParams(params: LabParams): LabG4Sim {
  const viewRaw = String(params.view ?? "ode");
  const view: "ode" | "adjoint" | "sindy" =
    viewRaw === "sindy" ? "sindy" : viewRaw === "adjoint" ? "adjoint" : "ode";
  const alpha = clamp(Number(params.alpha ?? 0.25), 0.05, 1.0);
  const omega = clamp(Number(params.omega ?? 1.4), 0.5, 3.0);
  const eulerSteps = clamp(Math.round(Number(params.eulerSteps ?? 14)), 6, 40);
  const rkTol = clamp(Number(params.rkTol ?? 0.02), 0.005, 0.1);
  const solverSteps = clamp(Math.round(Number(params.solverSteps ?? 64)), 4, 128);
  const augmented = Boolean(params.augmented ?? false);
  const coupling = clamp(Number(params.coupling ?? 1.0), 0.2, 1.5);
  const sindyNoise = clamp(Number(params.sindyNoise ?? 0.03), 0.0, 0.15);
  const sindyLambda = clamp(Number(params.sindyLambda ?? 0.12), 0.01, 0.4);
  const core = {
    view,
    alpha,
    omega,
    eulerSteps,
    rkTol,
    solverSteps,
    augmented,
    coupling,
    sindyNoise,
    sindyLambda
  };
  return { ...core, lastParamsKey: buildParamsKey(core) };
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
        { key: "adjoint", label: "Adjoint & ANODE" },
        { key: "sindy", label: "SINDy Discovery" }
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
    React.createElement(
      "div",
      null,
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Euler Steps: ${p.eulerSteps}`
      ),
      React.createElement("input", {
        type: "range",
        min: 6,
        max: 40,
        step: 2,
        value: p.eulerSteps,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setParam("eulerSteps", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Adaptive RK Tolerance: ${p.rkTol.toFixed(3)}`
      ),
      React.createElement("input", {
        type: "range",
        min: 0.005,
        max: 0.1,
        step: 0.005,
        value: p.rkTol,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setParam("rkTol", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Solver Steps N: ${p.solverSteps}`
      ),
      React.createElement("input", {
        type: "range",
        min: 4,
        max: 128,
        step: 4,
        value: p.solverSteps,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setParam("solverSteps", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      { style: { display: "flex", alignItems: "center", justifyContent: "space-between" } },
      React.createElement(
        "span",
        { style: { color: PALETTE.sub } },
        "Augmented Lift (2D)"
      ),
      React.createElement(
        "button",
        {
          onClick: () => setParam("augmented", !p.augmented),
          style: {
            padding: "4px 10px",
            borderRadius: "6px",
            fontSize: "11px",
            fontWeight: 600,
            cursor: "pointer",
            background: p.augmented ? PALETTE.green : PALETTE.soft,
            color: p.augmented ? "#ffffff" : PALETTE.ink,
            border: `1px solid ${PALETTE.line}`
          }
        },
        p.augmented ? "Augmented (2D)" : "Standard (1D)"
      )
    ),
    React.createElement(
      "div",
      null,
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Flow Coupling: ${p.coupling.toFixed(2)}`
      ),
      React.createElement("input", {
        type: "range",
        min: 0.2,
        max: 1.5,
        step: 0.05,
        value: p.coupling,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setParam("coupling", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `SINDy Sensor Noise: ${p.sindyNoise.toFixed(2)}`
      ),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 0.15,
        step: 0.01,
        value: p.sindyNoise,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setParam("sindyNoise", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement(
        "label",
        { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
        `Sparsity Threshold λ: ${p.sindyLambda.toFixed(2)}`
      ),
      React.createElement("input", {
        type: "range",
        min: 0.01,
        max: 0.4,
        step: 0.02,
        value: p.sindyLambda,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setParam("sindyLambda", parseFloat(e.target.value)),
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
  subtitle:
    "Continuous-depth ODE integration, O(1)-memory adjoint sensitivity, augmented lifts, and sparse governing-equation discovery.",
  tags: ["ML Theory", "Physics Theory", "Foundational"],
  previewKind: "neural-ode-sindy",
  controlsSummary:
    "Switch across Neural ODE, Adjoint & ANODE, and SINDy Discovery views; tune solver steps, tolerance, augmentation, coupling, noise, and sparsity threshold.",
  landmarkPapers: ["chen2018neuralode", "dupont2019anode", "brunton2016sindy", "lippe2025uvadlc"],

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
      description: "High-precision adaptive Runge-Kutta solver tracking ground truth closely with low evaluations.",
      params: { view: "ode", eulerSteps: 28, rkTol: 0.005, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "anode-lift",
      label: "Augmented 2D Lift",
      description: "Constant-memory adjoint scaling paired with an extra state dimension to untangle 1D crossings.",
      params: { view: "adjoint", solverSteps: 64, augmented: true, coupling: 1.0 }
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
        { label: "Adjoint & ANODE", value: "adjoint" },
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
      key: "solverSteps",
      label: "Solver Steps N",
      min: 4,
      max: 128,
      step: 4,
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "adjoint"
    },
    {
      kind: "toggle",
      key: "augmented",
      label: "State Augmentation",
      onLabel: "Augmented (2D)",
      offLabel: "Standard (1D)",
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "adjoint"
    },
    {
      kind: "slider",
      key: "coupling",
      label: "Flow Coupling",
      min: 0.2,
      max: 1.5,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "adjoint"
    },
    {
      kind: "slider",
      key: "sindyNoise",
      label: "SINDy Sensor Noise",
      min: 0.0,
      max: 0.15,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "sindy"
    },
    {
      kind: "slider",
      key: "sindyLambda",
      label: "Sparsity Threshold λ",
      min: 0.01,
      max: 0.4,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "ode") === "sindy"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Continuous Depth",
      title: "ResNets as Discrete Euler Steps",
      body: "Imagine a robotic arm joint spiraling smoothly to rest like a damped spring with cubic stiffness. A Residual Network updates a state in discrete hops $z_{t+1} = z_t + f(z_t, \\theta)$, which is just explicit Euler integration of an ordinary differential equation. On screen right now, the left panel plots the 2D phase portrait: the true spiral is solid green, coarse Euler steps drift outward along the red dashed curve, and adaptive Runge-Kutta tracks in blue. Drag the bottom-right handle to reshape damping and frequency while the right panel compares integration errors and gradients.",
      callout: "ResNets act like coarse Euler steps; shrinking step size recovers smooth continuous-time dynamics.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-2",
      kicker: "Adaptive Solvers",
      title: "Adaptive Runge-Kutta & Function Evaluations",
      body: "Taking tiny fixed steps everywhere wastes compute on smooth arcs, while taking large fixed steps causes spiral blowup on tight curves. Adaptive Runge-Kutta solvers compare two embedded approximations at every step and adjust $\\Delta t$ dynamically to keep local error below a target tolerance while minimizing the Number of Function Evaluations (NFE). Watch the blue curve snap onto the green reference as tolerance tightens.",
      callout: "Adaptive ODE solvers spend extra evaluations only where trajectories curve sharply.",
      presetPatch: { view: "ode", eulerSteps: 28, rkTol: 0.005, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-3",
      kicker: "Adjoint & Augmentation",
      title: "Constant Memory & Crossing Flows",
      body: "Standard backpropagation stores every intermediate solver stage, inflating memory linearly $O(N)$ with step count, as shown by the rising red line on the left. The continuous adjoint method integrates a backward sensitivity ODE in $O(1)$ constant memory (flat green line). Yet a standard 1D ODE cannot cross trajectories because flows preserve topology: in the right panel, the blue and orange paths get stuck near zero until an extra augmented dimension lifts them around each other.",
      callout: "Adjoints cut memory to O(1), while Augmented Neural ODEs add extra dimensions so flows can cross.",
      presetPatch: { view: "adjoint", solverSteps: 64, augmented: false, coupling: 1.0 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Flows",
      title: "From Latent Flows to Probability Transport",
      body: "Once you can integrate vector fields smoothly and differentiate through them in constant memory, Neural ODEs do more than model springs. Continuous normalizing flows and score-based probability flow ODEs (explored in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)) transport simple Gaussian noise smoothly into complex data distributions along invertible trajectories.",
      callout: "Continuous vector fields transport both physical states and probability densities smoothly.",
      presetPatch: { view: "ode", eulerSteps: 20, rkTol: 0.01, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-5",
      kicker: "Symbolic Discovery",
      title: "SINDy Sparse Governing Equations",
      body: "Neural ODEs learn black-box weights, but engineers often want an explicit equation they can read and verify. Sparse Identification of Nonlinear Dynamics (SINDy) builds a library of candidate functions ($1, x, y, x^2, xy, y^2, x^3$) and runs Sequential Thresholded Least Squares (STLSQ) to prune noisy terms. Compare the green ground-truth bars against the blue learned bars on screen.",
      callout: "SINDy swaps black-box weights for sparse symbolic equations built from basis functions.",
      presetPatch: { view: "sindy", sindyNoise: 0.04, sindyLambda: 0.14, alpha: 0.25, omega: 1.4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Euler Truncation Error & Step Count",
      body: "In the left phase portrait, the solid green curve is the ground-truth oscillator spiral, while the red dashed curve uses coarse explicit Euler integration. When the Euler step count is too low, local truncation errors accumulate into visible phase drift and orbital overshoot. Raise the Euler step count so the discrete approximation hugs the true trajectory.",
      tryPrompt: "Raise Euler Steps to 24 or higher so the Euler trajectory error drops below 0.40.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 },
      visibleControls: ["eulerSteps"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "We solved the nonlinear oscillator ODE with explicit Euler steps. Each step commits $O(\\Delta t^2)$ local error, so halving $\\Delta t$ by doubling step count cuts global drift proportionally to $O(\\Delta t)$ and restores orbital phase.",
      takeaway: "Increasing fixed step count reduces explicit discretization drift at the cost of linearly higher compute.",
      goal: {
        prompt: "Raise Euler Steps to 24 or higher in Neural ODE view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return sim.view === "ode" && sim.eulerSteps >= 24 && res.eulerError < 0.4;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return `steps = ${sim.eulerSteps}, Euler error = ${res.eulerError.toFixed(3)} (target < 0.40)`;
        }
      },
      formalization: {
        label: "Explicit Euler Step",
        formula: "z_{k+1} = z_k + \\Delta t\\, f(z_k, t_k)",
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
      body: "In Step 1, you shrank Euler error only by forcing more uniform steps everywhere. Switching to an adaptive Runge-Kutta solver lets the integrator measure local step-to-step discrepancy automatically and refine steps only where the vector field bends sharply. Tighten the adaptive tolerance so the blue trajectory matches the green ground truth closely.",
      tryPrompt: "Lower Adaptive RK Tolerance to 0.015 or below so the solver error drops under 0.05.",
      presetPatch: { view: "ode", eulerSteps: 16, rkTol: 0.08, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Adaptive Solvers",
          title: "Controlling Error Bounds Dynamically",
          body: "Instead of picking a rigid grid before running, an embedded Runge-Kutta solver computes two estimates of different orders at each step. Their difference flags local curvature error, shrinking $\\Delta t$ in tight bends and stretching $\\Delta t$ across smooth arcs to balance accuracy and function evaluations.",
          callout: "Lower tolerance targets force smaller, tighter steps wherever curvature spikes."
        }
      ],
      visibleControls: ["rkTol"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "We integrated the ODE with an embedded Bogacki-Shampine Runge-Kutta solver. Tightening the local error tolerance forces the controller to shorten steps along tight spiral turns, driving final trajectory error below 0.05.",
      takeaway: "Adaptive tolerances guarantee numerical precision without wasting evaluations on smooth trajectory arcs.",
      goal: {
        prompt: "Lower Adaptive RK Tolerance to 0.015 or below in Neural ODE view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return sim.view === "ode" && sim.rkTol <= 0.015 && res.rkError < 0.05;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return `tolerance = ${sim.rkTol.toFixed(3)}, RK error = ${res.rkError.toFixed(3)} (target < 0.05)`;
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
      title: "Adjoint Memory & Augmented Crossing Flows",
      body: "In the Adjoint and ANODE view, the left panel compares activation memory when training across $N$ solver steps: standard backprop climbs linearly while the continuous adjoint stays flat at $O(1)$. The right panel reveals a surprising expressivity limit: in 1D, two trajectories starting at $-1$ and $+1$ cannot cross to reach $+1$ and $-1$ because ODE flows preserve ordering. Enable State Augmentation to lift the flow into 2D so the paths detour around each other and swap places.",
      tryPrompt: "Enable Augmented (2D) in Adjoint & ANODE view so the crossing trajectories reach their swapped targets.",
      presetPatch: { view: "adjoint", solverSteps: 64, augmented: false, coupling: 1.0 },
      bridgePages: [
        {
          id: "bridge-3-anode",
          kicker: "Memory & Topology",
          title: "Why Continuous Flows Need Extra Dimensions",
          body: "Standard backpropagation caches every forward solver stage, scaling memory as $O(N)$ with depth. The adjoint method avoids caching by integrating states and gradients backward in $O(1)$ memory. Yet continuous ODEs are homeomorphisms: trajectories in the original dimension can never intersect. Adding auxiliary dimensions lets trajectories loop past one another cleanly in lifted space.",
          callout: "Adjoints solve the memory bottleneck; Augmented Neural ODEs solve the crossing bottleneck."
        }
      ],
      visibleControls: ["view", "solverSteps", "augmented", "coupling"],
      visibleLayers: ["adjoint"],
      focusHandles: ["adjoint-handle", "anode-handle"],
      whyExplanation: "We coupled the 1D state to an auxiliary coordinate inside an Augmented Neural ODE. Because continuous trajectories cannot intersect in phase space, lifting from 1D to 2D gives the blue and orange paths opposite half-planes to rotate cleanly to their swapped targets.",
      takeaway: "Continuous adjoints give O(1) memory gradients, while augmenting state dimensions breaks 1D topological crossing limits.",
      goal: {
        prompt: "Switch to Adjoint & ANODE view and enable Augmented (2D) so the paths swap targets.",
        check: (sim: LabG4Sim) => {
          const mem = computeNeuralOdeMemoryAndCrossing({
            solverSteps: sim.solverSteps,
            augmented: sim.augmented,
            coupling: sim.coupling
          });
          return sim.view === "adjoint" && sim.augmented && mem.crossed && mem.endpointMse < 0.05;
        },
        progressText: (sim: LabG4Sim) => {
          const mem = computeNeuralOdeMemoryAndCrossing({
            solverSteps: sim.solverSteps,
            augmented: sim.augmented,
            coupling: sim.coupling
          });
          return `mode = ${sim.augmented ? "Augmented (2D)" : "Standard (1D)"}, endpoint MSE = ${mem.endpointMse.toFixed(3)} (target < 0.05)`;
        }
      },
      formalization: {
        label: "Adjoint Dynamics & Augmented State",
        formula: "\\frac{da(t)}{dt} = -a(t)^\\top \\frac{\\partial f}{\\partial z}, \\quad \\tilde{z}(t) = [z(t),\\, a_{\\text{aug}}(t)]",
        citations: ["chen2018neuralode", "dupont2019anode"]
      },
      microCheck: {
        question: "Why can a standard 1D Neural ODE never map $x = -1$ to $+1$ and $x = +1$ to $-1$ simultaneously?",
        options: [
          "Because adaptive Runge-Kutta solvers forbid negative numbers",
          "Because continuous ODE flows are homeomorphisms whose trajectories cannot intersect in state space",
          "Because the adjoint sensitivity equation always returns zero gradient in 1D",
          "Because explicit Euler steps require at least two dimensions to compile"
        ],
        correctIndex: 1,
        explanation: "By uniqueness of ODE solutions, distinct trajectories cannot cross at the same time in the same space, preserving 1D ordering unless extra dimensions are added."
      }
    },
    {
      id: "step-4",
      title: "SINDy Noise & Sparsity Thresholding",
      body: "Switching to SINDy Discovery moves from black-box neural vector fields to explicit symbolic equations. The left panel compares true governing weights (green) against learned weights (blue) across seven candidate functions ($1, x, y, x^2, xy, y^2, x^3$), while the right panel shows the $y$-equation terms. Under sensor noise, plain least squares assigns tiny nonzero weights to noise artifacts. Raise the sparsity threshold $\\lambda$ to prune spurious terms.",
      tryPrompt: "Raise Sparsity Threshold λ to 0.10 or higher so active library terms drop to 6 or fewer.",
      presetPatch: { view: "sindy", sindyNoise: 0.08, sindyLambda: 0.01, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-4-sindy",
          kicker: "Black-Box vs Symbolic",
          title: "From Implicit Neural Flows to Sparse Equations",
          body: "In Steps 1 to 3, a Neural ODE hid the vector field inside dense network weights, giving accuracy and constant-memory training without revealing a closed-form law. SINDy flips the perspective: it evaluates a dictionary of known candidate terms on trajectory data and uses Sequential Thresholded Least Squares to zero out weak coefficients, isolating the few true physical drivers.",
          callout: "Neural ODEs learn implicit flows; SINDy distills data into compact symbolic equations."
        }
      ],
      visibleControls: ["view", "sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sindy-handle"],
      whyExplanation: "We solved Sequential Thresholded Least Squares on noisy trajectory derivatives. Raising the cutoff $\\lambda$ above the noise floor zeroes out spurious polynomial coefficients and refits regression solely on the surviving physical terms.",
      takeaway: "STLSQ thresholding isolates true physical drivers by pruning small noise-induced library weights.",
      goal: {
        prompt: "Switch to SINDy Discovery view and raise Sparsity Threshold λ to 0.10 or higher.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return sim.view === "sindy" && sim.sindyLambda >= 0.1 && res.sindy.activeTermsCount <= 6;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return `threshold = ${sim.sindyLambda.toFixed(2)}, active terms = ${res.sindy.activeTermsCount} (target <= 6)`;
        }
      },
      formalization: {
        label: "STLSQ Sparse Regression",
        formula: "\\min_{\\Xi} \\| \\Theta(X)\\Xi - \\dot{X} \\|_2^2 + \\lambda \\| \\Xi \\|_0",
        citations: ["brunton2016sindy", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What role does the threshold parameter λ play in Sequential Thresholded Least Squares?",
        options: [
          "It determines the learning rate for gradient descent optimization",
          "It sets the coefficient magnitude cutoff below which candidate library terms are zeroed out",
          "It controls the temperature of an underlying softmax distribution",
          "It defines the step size for numerical Runge-Kutta integration"
        ],
        correctIndex: 1,
        explanation: "STLSQ zeroes out any candidate coefficients falling below threshold $\\lambda$ to enforce model sparseness."
      }
    },
    {
      id: "step-5",
      title: "Balancing Sparsity & Coefficient Accuracy",
      body: "In Step 4, raising the threshold pruned noisy clutter, but pushing the cutoff too high carries the opposite risk: genuine physical terms like the cubic restoring force ($-0.20\\,x^3$) get wiped out along with the noise! Starting from an over-pruned threshold ($0.36$) under low sensor noise, lower the threshold into the sweet spot so the learned bars match the green ground-truth weights closely.",
      tryPrompt: "Lower Sparsity Threshold λ to 0.16 or below so the L2 coefficient error drops under 0.15.",
      presetPatch: { view: "sindy", sindyNoise: 0.03, sindyLambda: 0.36, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-5-parsimony",
          kicker: "Optimal Parsimony",
          title: "Avoiding Over-Pruning of Weak True Terms",
          body: "Real physical systems often mix strong linear couplings with weaker nonlinear terms like $-0.20\\,x^3$. If the sparsity cutoff $\\lambda$ exceeds the magnitude of a real nonlinear driver, STLSQ deletes it and forces the remaining terms to compensate inaccurately. Balancing $\\lambda$ between the noise floor and the weakest true term recovers the exact equation.",
          callout: "Watch the L2 coefficient error drop as true nonlinear terms return to the active set."
        }
      ],
      visibleControls: ["sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sindy-handle"],
      whyExplanation: "We tuned the STLSQ cutoff below the $-0.20$ cubic stiffness magnitude while staying above sensor noise. Restoring the true nonlinear term lets the least-squares refit snap all learned weights back onto the exact governing equation.",
      takeaway: "Optimal thresholding sits between the sensor noise floor and the smallest true physical coefficient.",
      goal: {
        prompt: "Lower Sparsity Threshold λ to 0.16 or below in SINDy Discovery view.",
        check: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return sim.view === "sindy" && sim.sindyLambda <= 0.16 && res.sindy.sindyL2Error < 0.15;
        },
        progressText: (sim: LabG4Sim) => {
          const res = computeNeuralOdeAndSindy({
            alpha: sim.alpha,
            omega: sim.omega,
            eulerSteps: sim.eulerSteps,
            rkTol: sim.rkTol,
            sindyNoise: sim.sindyNoise,
            sindyLambda: sim.sindyLambda
          });
          return `threshold = ${sim.sindyLambda.toFixed(2)}, L2 error = ${res.sindy.sindyL2Error.toFixed(3)} (target < 0.15)`;
        }
      },
      formalization: {
        label: "Sparse Coefficient Recovery",
        formula: "\\| \\Xi_{\\text{true}} - \\Xi_{\\text{learned}} \\|_2 < \\epsilon",
        citations: ["brunton2016sindy", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens if the STLSQ threshold λ is set excessively high during SINDy discovery?",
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
        "It reduces activation memory complexity from O(N) solver steps to O(1) constant memory",
        "It eliminates numerical stiffness in differential equations",
        "It requires no derivative evaluations during backward passes"
      ],
      correctIndex: 1,
      hint: "Consider how gradients are computed by running an ODE backward in time.",
      explanation: "The adjoint method reconstructs states backward by solving an augmented ODE, avoiding storage of all intermediate forward activations."
    },
    {
      id: "quiz-3",
      title: "Augmented Neural ODEs",
      kicker: "Topology",
      question: "Why do Augmented Neural ODEs append extra zero-initialized dimensions to the input state?",
      options: [
        "To let trajectories detour through higher dimensions and solve mappings that would require intersecting paths in the original space",
        "To force the ODE solver to use fixed-step explicit Euler instead of Runge-Kutta",
        "To disable the continuous adjoint method and revert to O(N) backprop",
        "To convert differential equations into discrete SINDy polynomial tables"
      ],
      correctIndex: 0,
      hint: "Remember what happened to the 1D crossing trajectories before and after enabling 2D augmentation.",
      explanation: "ODE flows are homeomorphisms that cannot cross in the original state space; lifting into extra dimensions lets trajectories flow around one another cleanly."
    },
    {
      id: "quiz-4",
      title: "SINDy Library Construction",
      kicker: "Discovery",
      question: "What is the primary purpose of the candidate library matrix $\\Theta(X)$ in SINDy?",
      options: [
        "To store neural network weight matrices across layers",
        "To generate random noise for trajectory perturbation",
        "To evaluate nonlinear candidate functions such as polynomials against trajectory measurements",
        "To compute adaptive step sizes for Runge-Kutta integration"
      ],
      correctIndex: 2,
      hint: "Library columns represent candidate basis functions like x, x^2, xy, and x^3.",
      explanation: "$\\Theta(X)$ contains evaluated candidate functions whose sparse linear combination reconstructs system derivatives."
    },
    {
      id: "quiz-5",
      title: "STLSQ Sparsification",
      kicker: "Algorithms",
      question: "How does Sequential Thresholded Least Squares achieve parsimonious models?",
      options: [
        "By iteratively fitting least squares and zeroing out coefficients below a threshold λ",
        "By training deep neural networks with dropout",
        "By enforcing strict probability simplex constraints",
        "By running continuous adjoint integration forward in time"
      ],
      correctIndex: 0,
      hint: "Sequential thresholding prunes weak coefficients iteratively.",
      explanation: "STLSQ alternates standard least-squares regression with thresholding to eliminate statistically insignificant terms."
    },
    {
      id: "quiz-6",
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
      hint: "NFE counts how many times the derivative function f(z, t) is invoked.",
      explanation: "NFE quantifies the computational workload required by adaptive integration algorithms to meet error tolerances."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Neural Ordinary Differential Equations",
      category: "theory",
      markdown:
        "Chen et al. (2018) introduced Neural ODEs [@chen2018neuralode], parametrizing continuous hidden state dynamics with neural networks and enabling continuous-depth models with $O(1)$ memory adjoint backpropagation.",
      formula:
        "\\frac{dz(t)}{dt} = f(z(t), t, \\theta), \\quad z(T) = z(0) + \\int_0^T f(z(t), t, \\theta)\\, dt",
      citations: ["chen2018neuralode"]
    },
    {
      id: "dd-2",
      title: "Augmented Neural ODEs (ANODE)",
      category: "theory",
      markdown:
        "Dupont, Doucet, and Teh (2019) proved that standard Neural ODEs are restricted to homeomorphisms preserving topology [@dupont2019anode], and showed that augmenting state space with extra dimensions resolves crossing trajectories and simplifies flows.",
      formula:
        "\\frac{d}{dt}\\begin{bmatrix} z(t) \\\\ a_{\\text{aug}}(t) \\end{bmatrix} = f\\!\\left(\\begin{bmatrix} z(t) \\\\ a_{\\text{aug}}(t) \\end{bmatrix}, t, \\theta\\right), \\quad a_{\\text{aug}}(0) = 0",
      citations: ["dupont2019anode"]
    },
    {
      id: "dd-3",
      title: "Sparse Identification of Nonlinear Dynamics (SINDy)",
      category: "architecture",
      markdown:
        "Brunton, Proctor, and Kutz (2016) developed SINDy [@brunton2016sindy] to discover governing physical laws from measurement data by combining sparse regression with candidate function libraries.",
      formula: "\\dot{X} = \\Theta(X)\\Xi",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-4",
      title: "UvA Deep Learning II: Dynamical Systems & Flows",
      category: "systems",
      markdown:
        "The University of Amsterdam Deep Learning curriculum [@lippe2025uvadlc] covers continuous-time latent models, normalizing flows, score-based SDEs, and physics-informed discovery methods.",
      formula: "p_t(z_t) = p_0(z_0) \\exp\\left(-\\int_0^t \\nabla \\cdot f(z_s, s)\\, ds\\right)",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const sim = state.sim;
    if (sim.view === "ode") {
      return [
        {
          id: "sim-handle",
          x: panels.left.x + panels.left.w - 64,
          y: panels.left.y + panels.left.h - 20,
          radius: 9,
          label: `damp ${sim.alpha.toFixed(2)} / freq ${sim.omega.toFixed(1)}`
        }
      ];
    }
    if (sim.view === "adjoint") {
      return [
        {
          id: "adjoint-handle",
          x: panels.left.x + panels.left.w - 58,
          y: panels.left.y + panels.left.h - 14,
          radius: 9,
          label: `steps: ${sim.solverSteps}`
        },
        {
          id: "anode-handle",
          x: panels.right.x + panels.right.w - 58,
          y: panels.right.y + panels.right.h - 14,
          radius: 9,
          label: `twist: ${sim.coupling.toFixed(2)}`
        }
      ];
    }
    return [
      {
        id: "sindy-handle",
        x: panels.right.x + panels.right.w - 64,
        y: panels.right.y + panels.right.h - 20,
        radius: 9,
        label: `thresh: ${sim.sindyLambda.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG4Sim) => {
    if (handleId === "sim-handle") {
      const nextAlpha = Number(clamp(sim.alpha + pointer.dx * 0.002, 0.05, 1.0).toFixed(3));
      const nextOmega = Number(clamp(sim.omega - pointer.dy * 0.004, 0.5, 3.0).toFixed(3));
      sim.alpha = nextAlpha;
      sim.omega = nextOmega;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("alpha", nextAlpha);
      pointer.setParam?.("omega", nextOmega);
    } else if (handleId === "adjoint-handle") {
      const rawSteps = clamp(sim.solverSteps + pointer.dx * 0.5, 4, 128);
      const nextSteps = clamp(Math.round(rawSteps / 4) * 4, 4, 128);
      sim.solverSteps = nextSteps;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("solverSteps", nextSteps);
    } else if (handleId === "anode-handle") {
      const nextCoupling = Number(
        clamp(Math.round((sim.coupling + pointer.dx * 0.005) * 20) / 20, 0.2, 1.5).toFixed(2)
      );
      sim.coupling = nextCoupling;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("coupling", nextCoupling);
    } else if (handleId === "sindy-handle") {
      const nextLambda = Number(
        clamp(Math.round((sim.sindyLambda + pointer.dx * 0.002) * 50) / 50, 0.01, 0.4).toFixed(2)
      );
      const nextNoise = Number(
        clamp(Math.round((sim.sindyNoise - pointer.dy * 0.001) * 100) / 100, 0.0, 0.15).toFixed(2)
      );
      sim.sindyLambda = nextLambda;
      sim.sindyNoise = nextNoise;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("sindyLambda", nextLambda);
      pointer.setParam?.("sindyNoise", nextNoise);
    }
  },

  getHud: (sim: LabG4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "adjoint") {
      const mem = computeNeuralOdeMemoryAndCrossing({
        solverSteps: sim.solverSteps,
        augmented: sim.augmented,
        coupling: sim.coupling
      });
      return [
        { label: "Solver Steps", value: String(sim.solverSteps), tone: "blue" },
        { label: "BPTT Memory", value: `${mem.bpttMemMB.toFixed(1)} MB`, tone: "red" },
        { label: "Adjoint Memory", value: `${mem.adjointMemMB.toFixed(2)} MB`, tone: "green" },
        {
          label: "Endpoint MSE",
          value: mem.endpointMse.toFixed(3),
          tone: mem.endpointMse < 0.05 ? "green" : "amber"
        }
      ];
    }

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
        {
          label: "Euler Error",
          value: res.eulerError.toFixed(3),
          tone: res.eulerError < 0.4 ? "green" : "red"
        },
        {
          label: "RK Error",
          value: res.rkError.toFixed(3),
          tone: res.rkError < 0.05 ? "green" : "amber"
        },
        { label: "RK NFE", value: String(res.rkNfe), tone: "purple" }
      ];
    }
    return [
      { label: "Threshold λ", value: sim.sindyLambda.toFixed(2), tone: "blue" },
      {
        label: "Active Terms",
        value: String(res.sindy.activeTermsCount),
        tone: res.sindy.activeTermsCount <= 6 ? "green" : "orange"
      },
      {
        label: "SINDy L2 Error",
        value: res.sindy.sindyL2Error.toFixed(3),
        tone: res.sindy.sindyL2Error < 0.15 ? "green" : "red"
      },
      { label: "Noise Level", value: sim.sindyNoise.toFixed(2), tone: "ink" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG4Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    if (sim.view === "ode") {
      const res = computeNeuralOdeAndSindy({
        alpha: sim.alpha,
        omega: sim.omega,
        eulerSteps: sim.eulerSteps,
        rkTol: sim.rkTol,
        sindyNoise: sim.sindyNoise,
        sindyLambda: sim.sindyLambda
      });
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Neural ODE Phase Portrait",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Error, NFE & Adjoint Gradients",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 2D phase portrait clipped to inner bounds
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const cx = left.x + left.w * 0.5;
      const cy = left.y + left.h * (isCompact ? 0.52 : 0.5);
      const scale = Math.min(left.w, left.h) * (isCompact ? 0.28 : 0.32);

      // Axis grid
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left.x + 12, cy);
      ctx.lineTo(left.x + left.w - 12, cy);
      ctx.moveTo(cx, left.y + 12);
      ctx.lineTo(cx, left.y + left.h - 12);
      ctx.stroke();

      const toScreen = (p: Vec2): [number, number] => [cx + p[0] * scale, cy - p[1] * scale];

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

      // Legend pill card at top-left
      const legX = left.x + 6;
      const legY = left.y + 6;
      const legW = isCompact ? 116 : 146;
      const legH = isCompact ? 42 : 48;
      ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(legX, legY, legW, legH);
      ctx.strokeRect(legX, legY, legW, legH);

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";

      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(legX + 6, legY + 8, 12, 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText("True Ref", legX + 22, legY + 12);

      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(legX + 6, legY + 21, 12, 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Euler (${sim.eulerSteps})`, legX + 22, legY + 25);

      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(legX + 6, legY + 34, 12, 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Adaptive RK (NFE: ${res.rkNfe})`, legX + 22, legY + 38);

      ctx.restore();

      // Right panel: Error bars and Adjoint vs Finite Diff
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      let ry = right.y + (isCompact ? 12 : 18);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Trajectory Integration Errors", rx, ry);
      ry += isCompact ? 16 : 22;

      const maxErr = Math.max(0.6, res.eulerError, res.rkError);
      const eW = Math.max(4, Math.min(rw, (res.eulerError / maxErr) * rw));
      const rkW = Math.max(4, Math.min(rw, (res.rkError / maxErr) * rw));
      const barH = isCompact ? 11 : 14;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Euler Error: ${res.eulerError.toFixed(3)}`, rx, ry - 3);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(rx, ry, eW, barH);
      ry += isCompact ? 24 : 32;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Adaptive RK Error: ${res.rkError.toFixed(3)}`, rx, ry - 3);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, rkW, barH);
      ry += isCompact ? 24 : 32;

      if (ry + 14 < right.y + right.h) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
        ctx.fillText("Adjoint vs Finite-Diff Gradient", rx, ry);
      }
      ry += isCompact ? 14 : 18;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 10 < right.y + right.h) {
        ctx.fillText(
          `Adjoint: [${res.adjointGrad[0].toFixed(3)}, ${res.adjointGrad[1].toFixed(3)}]`,
          rx,
          ry
        );
      }
      ry += isCompact ? 13 : 16;
      if (ry + 10 < right.y + right.h) {
        ctx.fillText(
          `Finite Diff: [${res.finiteDiffGrad[0].toFixed(3)}, ${res.finiteDiffGrad[1].toFixed(3)}]`,
          rx,
          ry
        );
      }
      ry += isCompact ? 13 : 16;
      if (ry + 10 < right.y + right.h) {
        ctx.fillStyle = PALETTE.green;
        ctx.fillText(`Relative Match Error: ${(res.adjointRelError * 100).toFixed(2)}%`, rx, ry);
      }
      ctx.restore();
    } else if (sim.view === "adjoint") {
      const mem = computeNeuralOdeMemoryAndCrossing({
        solverSteps: sim.solverSteps,
        augmented: sim.augmented,
        coupling: sim.coupling
      });
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Activation Memory: Backprop O(N) vs Adjoint O(1)",
        undefined,
        PALETTE.red
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        sim.augmented ? "Augmented 2D Flow (Crosses Cleanly)" : "Standard 1D Flow (Cannot Cross)",
        undefined,
        sim.augmented ? PALETTE.green : PALETTE.orange
      );
      const isCompact = left.w < 260 || left.h < 180;

      // Left panel: Memory scaling curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padL = isCompact ? 34 : 42;
      const padR = 14;
      const padT = isCompact ? 20 : 24;
      const padB = isCompact ? 48 : 56;
      const px0 = left.x + padL;
      const py0 = left.y + padT;
      const pw = Math.max(60, left.w - padL - padR);
      const ph = Math.max(40, left.h - padT - padB);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(px0, py0, pw, ph);
      ctx.strokeRect(px0, py0, pw, ph);

      const maxMem = mem.memoryCurve[mem.memoryCurve.length - 1].bpttMemMB * 1.08;
      const toMemPt = (steps: number, mb: number): [number, number] => [
        px0 + ((steps - 4) / (128 - 4)) * pw,
        py0 + ph - (clamp(mb, 0, maxMem) / maxMem) * ph
      ];

      // Horizontal grid lines
      ctx.strokeStyle = "#e2e8f0";
      for (const frac of [0.25, 0.5, 0.75]) {
        const gy = py0 + ph * (1 - frac);
        ctx.beginPath();
        ctx.moveTo(px0, gy);
        ctx.lineTo(px0 + pw, gy);
        ctx.stroke();
      }

      // BPTT O(N) curve (red)
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      mem.memoryCurve.forEach((pt, idx) => {
        const [sx, sy] = toMemPt(pt.steps, pt.bpttMemMB);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Adjoint O(1) curve (green)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      mem.memoryCurve.forEach((pt, idx) => {
        const [sx, sy] = toMemPt(pt.steps, pt.adjointMemMB);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Current solverSteps marker
      const [curX, curBpttY] = toMemPt(sim.solverSteps, mem.bpttMemMB);
      const [, curAdjY] = toMemPt(sim.solverSteps, mem.adjointMemMB);
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, py0);
      ctx.lineTo(curX, py0 + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.red;
      ctx.beginPath();
      ctx.arc(curX, curBpttY, 4, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.green;
      ctx.beginPath();
      ctx.arc(curX, curAdjY, 4, 0, Math.PI * 2);
      ctx.fill();

      // Readout header above plot
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        `N=${sim.solverSteps}: Backprop ${mem.bpttMemMB.toFixed(1)} MB vs Adjoint ${mem.adjointMemMB.toFixed(2)} MB`,
        left.x + 6,
        left.y + 12
      );

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(maxMem)} MB`, px0 - 4, py0 + 8);
      ctx.fillText("0 MB", px0 - 4, py0 + ph);
      ctx.textAlign = "left";
      ctx.fillText("4 steps", px0, py0 + ph + 12);
      ctx.textAlign = "right";
      ctx.fillText("128 steps", px0 + pw, py0 + ph + 12);

      ctx.restore();

      // Right panel: 1D crossing trajectories + 2D lift inset
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rPadL = isCompact ? 28 : 34;
      const rPadR = 12;
      const rPadT = isCompact ? 22 : 26;
      const rPadB = isCompact ? 48 : 56;
      const showInset = right.w >= 260 && right.h >= 150;
      const insetW = showInset ? Math.min(98, right.w * 0.34) : 0;
      const mainW = Math.max(70, right.w - rPadL - rPadR - (showInset ? insetW + 10 : 0));
      const mainH = Math.max(44, right.h - rPadT - rPadB);
      const rx0 = right.x + rPadL;
      const ry0 = right.y + rPadT;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(rx0, ry0, mainW, mainH);
      ctx.strokeRect(rx0, ry0, mainW, mainH);

      // Zero line
      const zeroY = ry0 + mainH * 0.5;
      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.moveTo(rx0, zeroY);
      ctx.lineTo(rx0 + mainW, zeroY);
      ctx.stroke();

      const toTrajPt = (t: number, xVal: number): [number, number] => [
        rx0 + clamp(t, 0, 1) * mainW,
        ry0 + mainH - ((clamp(xVal, -1.35, 1.35) + 1.35) / 2.7) * mainH
      ];

      // Target markers at t=1
      const [targAX, targAY] = toTrajPt(1, 1);
      const [targBX, targBY] = toTrajPt(1, -1);
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(targAX - 4, targAY - 4, 8, 8);
      ctx.strokeStyle = PALETTE.orange;
      ctx.strokeRect(targBX - 4, targBY - 4, 8, 8);

      // Trajectory A (blue: starts -1, targets +1)
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      mem.trajA.forEach((pt, idx) => {
        const [sx, sy] = toTrajPt(pt.t, pt.x);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Trajectory B (orange: starts +1, targets -1)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      mem.trajB.forEach((pt, idx) => {
        const [sx, sy] = toTrajPt(pt.t, pt.x);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Top status bar
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        `Crossed: ${mem.crossed ? "Yes" : "No"} | Endpoint MSE: ${mem.endpointMse.toFixed(3)}`,
        right.x + 6,
        right.y + 12
      );

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText("+1", rx0 - 4, toTrajPt(0, 1)[1] + 3);
      ctx.fillText("0", rx0 - 4, zeroY + 3);
      ctx.fillText("-1", rx0 - 4, toTrajPt(0, -1)[1] + 3);
      ctx.textAlign = "left";
      ctx.fillText("t=0", rx0, ry0 + mainH + 12);
      ctx.textAlign = "right";
      ctx.fillText("t=1", rx0 + mainW, ry0 + mainH + 12);

      // 2D Lifted (x, a) phase portrait inset
      if (showInset) {
        const ix = rx0 + mainW + 10;
        const iy = ry0;
        const ih = Math.min(insetW, mainH);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = PALETTE.line;
        ctx.fillRect(ix, iy, insetW, ih);
        ctx.strokeRect(ix, iy, insetW, ih);

        const icx = ix + insetW * 0.5;
        const icy = iy + ih * 0.5;
        const iScale = Math.min(insetW, ih) * 0.34;
        ctx.strokeStyle = "#e2e8f0";
        ctx.beginPath();
        ctx.moveTo(ix + 4, icy);
        ctx.lineTo(ix + insetW - 4, icy);
        ctx.moveTo(icx, iy + 4);
        ctx.lineTo(icx, iy + ih - 4);
        ctx.stroke();

        const toInset = (xVal: number, aVal: number): [number, number] => [
          icx + xVal * iScale,
          icy - aVal * iScale
        ];

        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        mem.trajA.forEach((pt, idx) => {
          const [sx, sy] = toInset(pt.x, pt.a);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();

        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        mem.trajB.forEach((pt, idx) => {
          const [sx, sy] = toInset(pt.x, pt.a);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Lifted (x, a)", icx, iy + ih + 11);
      }

      ctx.restore();
    } else {
      const res = computeNeuralOdeAndSindy({
        alpha: sim.alpha,
        omega: sim.omega,
        eulerSteps: sim.eulerSteps,
        rkTol: sim.rkTol,
        sindyNoise: sim.sindyNoise,
        sindyLambda: sim.sindyLambda
      });
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "SINDy X Coefficients (True vs Learned)",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "SINDy Y Coefficients & Sparsity",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 200;

      // Left panel: bar chart with explicit True vs Learned column headers
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const terms = res.sindy.terms;
      const numTerms = terms.length;
      const topPad = isCompact ? 15 : 24;
      const botPad = isCompact ? 4 : 10;
      const availBarH = Math.max(20, left.h - topPad - botPad);
      const rowH = availBarH / numTerms;
      const labelW = isCompact ? 34 : 44;
      const colGap = 10;
      const barMaxW = Math.max(36, (left.w - labelW - colGap - 18) * 0.5);
      const startX = left.x + 6;
      const bx = startX + labelW;
      const lx = bx + barMaxW + colGap;

      // Crisp column headers
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("Term", startX + labelW - 4, left.y + (isCompact ? 10 : 12));
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "left";
      ctx.fillText("True", bx, left.y + (isCompact ? 10 : 12));
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Learned", lx, left.y + (isCompact ? 10 : 12));

      const maxCoeff = 1.6;
      let lastTermLabelY = -Infinity;
      const minTermLabelGap = isCompact ? 8.5 : 10;
      for (let i = 0; i < numTerms; i++) {
        const y = left.y + topPad + i * rowH;
        if (y + Math.min(rowH, 4) > left.y + left.h) break;
        const trueC = res.sindy.trueCoeffsX[i];
        const learnedC = res.sindy.learnedCoeffsX[i];

        const labelY = y + rowH * 0.65;
        if (labelY - lastTermLabelY >= minTermLabelGap) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = isCompact ? (rowH < 8 ? "7.5px sans-serif" : "9px sans-serif") : "10px sans-serif";
          ctx.textAlign = "right";
          ctx.fillText(terms[i], startX + labelW - 4, labelY);
          lastTermLabelY = labelY;
        }

        const bh = Math.max(3, Math.min(14, rowH - (rowH < 8 ? 2 : 5)));
        const by = y + (rowH - bh) * 0.5;

        const tW = Math.min(barMaxW, (Math.abs(trueC) / maxCoeff) * barMaxW);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, by, barMaxW, bh);
        if (Math.abs(trueC) > 0.001) {
          ctx.fillStyle = PALETTE.green;
          ctx.fillRect(bx, by, Math.max(2, tW), bh);
        }

        const lW = Math.min(barMaxW, (Math.abs(learnedC) / maxCoeff) * barMaxW);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(lx, by, barMaxW, bh);
        if (Math.abs(learnedC) > 0.001) {
          ctx.fillStyle = PALETTE.blue;
          ctx.fillRect(lx, by, Math.max(2, lW), bh);
        }
      }
      ctx.restore();

      // Right panel: summary stats + Y library coefficients
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      let ry = right.y + (isCompact ? 12 : 16);
      ctx.textAlign = "left";

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(
        `Threshold λ: ${sim.sindyLambda.toFixed(2)} | Noise: ${sim.sindyNoise.toFixed(2)}`,
        rx,
        ry
      );
      ry += isCompact ? 14 : 17;

      ctx.fillStyle = res.sindy.activeTermsCount <= 6 ? PALETTE.green : PALETTE.orange;
      ctx.font = isCompact ? "9.5px sans-serif" : "10.5px sans-serif";
      ctx.fillText(
        `Active Terms: ${res.sindy.activeTermsCount} / ${numTerms * 2} | L2 Err: ${res.sindy.sindyL2Error.toFixed(3)}`,
        rx,
        ry
      );
      ry += isCompact ? 16 : 20;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText("Y Library Coefficients (True vs Learned)", rx, ry);
      ry += isCompact ? 12 : 15;

      const availY = Math.max(40, right.y + right.h - 28 - ry);
      const yRowH = Math.max(10, availY / numTerms);
      for (let i = 0; i < numTerms; i++) {
        const y = ry + i * yRowH;
        if (y + 8 > right.y + right.h - 6) break;
        const trueCy = res.sindy.trueCoeffsY[i];
        const learnedCy = res.sindy.learnedCoeffsY[i];

        ctx.fillStyle = Math.abs(learnedCy - trueCy) > 0.08 ? PALETTE.red : PALETTE.sub;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(
          `${terms[i].padEnd(4, " ")} True ${trueCy.toFixed(2)} | Learned ${learnedCy.toFixed(2)}`,
          rx,
          y + 8
        );
      }
      ctx.restore();
    }

    const handles = labG4NeuralOdesSindy.getHandles
      ? labG4NeuralOdesSindy.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id
      });
    }
  },

  Inspector: LabG4Inspector
};
