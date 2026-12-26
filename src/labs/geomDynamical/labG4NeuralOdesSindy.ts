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
    p.view === "ode" &&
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
    p.view === "ode" &&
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
    p.view === "adjoint" &&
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
    p.view === "adjoint" &&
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
    p.view === "adjoint" &&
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
    p.view === "sindy" &&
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
    p.view === "sindy" &&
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
      description: "Balanced STLSQ thresholding that removes noise clutter across the governing library.",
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
      body: "Imagine watching a heavy pendulum swing inside a jar of honey while slowing down toward rest. Instead of tracking only position $x$, physics plots both position $x$ (horizontal axis) and coupled velocity state $y$ (vertical axis) on a **2D phase portrait**, where a damped nonlinear spring spirals smoothly inward along the solid green curve on the left panel. A Residual Network (ResNet) updates its hidden state by adding a small change at each layer, $z_{t+1} = z_t + f_\\theta(z_t)$, which is mathematically one **explicit Euler step** of a continuous **ordinary differential equation (ODE)** $\\dot{z} = f_\\theta(z)$.\n\nWhy does a coarse Euler step fail to follow the real physics? Explicit Euler marches in a straight tangent line for step size $\\Delta t$, overshooting the outside of every curved bend and committing a numerical artifact called **local truncation error** of size $\\mathcal{O}(\\Delta t^2)$ per step. On screen right now, the dashed red curve spirals outward away from green truth solely because of coarse discretization, while the solid blue adaptive curve hugs green closely and the right panel compares their errors and gradients.",
      callout: "ResNets act like coarse Euler steps along a vector field; outward spiral drift is a numerical artifact, not real physics.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-2",
      kicker: "Adaptive Solvers",
      title: "Adaptive Runge-Kutta and Function Evaluations",
      body: "Slide 1 showed that coarse fixed steps drift wildly off a curved spiral. You could shrink $\\Delta t$ everywhere, yet uniform tiny steps waste compute on gentle, almost-straight arcs while large steps lose accuracy on tight bends. An **embedded adaptive Runge-Kutta solver** (here the Bogacki-Shampine method) solves this automatically without ever knowing the true solution in advance.\n\nHow does it guess its own error? At every step, it computes two candidate updates of different polynomial orders (2nd and 3rd order) from the same shared slope probes and measures how far apart they disagree. When the gap exceeds your chosen error budget, the solver trims $\\Delta t$ locally on sharp turns; on smooth segments, it stretches $\\Delta t$ to minimize the **Number of Function Evaluations (NFE)** (total calls to $f_\\theta$). Notice on screen how blue tracks green tightly at low error; next we confront the memory and topology limits of training continuous-depth ODEs.",
      callout: "Adaptive solvers estimate local error from nested slope orders, spending evaluations only where trajectories curve sharply.",
      presetPatch: { view: "ode", eulerSteps: 28, rkTol: 0.005, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-3",
      kicker: "Adjoint and Augmentation",
      title: "Constant Memory and Crossing Flows",
      body: "Slide 2 achieved smooth, accurate forward rollouts with adaptive solvers, yet training a Neural ODE introduces two fresh bottlenecks shown side by side now. On the left, standard backpropagation through time (BPTT) caches every intermediate solver stage in GPU memory, tracing the climbing red $\\mathcal{O}(N)$ memory line as step count $N$ grows. Pontryagin's **continuous adjoint method** avoids that cache by running the state and an **adjoint sensitivity** vector $a(t)$ backward in time from the final loss, holding memory flat at $\\mathcal{O}(1)$ (green line).\n\nOn the right, a separate geometric bottleneck appears. Because a smooth ODE assigns one unique velocity $f(z, t)$ at each point in space and time, continuous ODE flows are **homeomorphisms** (smooth invertible maps whose paths can never cross without merging forever). Watching `Standard (1D)` right now, blue (starting at $-1$, trying to reach $+1$) and orange (starting at $+1$, trying to reach $-1$) stall in a traffic jam near zero until **Augmented Neural ODEs (ANODE)** append an extra zero-initialized coordinate $a_{\\text{aug}}$ so paths can detour smoothly around each other in `2D`.",
      callout: "Adjoints hold training memory at O(1), while extra state dimensions let non-crossing ODE flows untangle swapped targets.",
      presetPatch: { view: "adjoint", solverSteps: 64, augmented: false, coupling: 1.0 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Flows",
      title: "From Latent Flows to Probability Transport",
      body: "Slides 1 through 3 showed how Neural ODEs turn discrete layers into smooth, invertible, constant-memory trajectories. That continuous-time viewpoint reaches far beyond mechanical springs and oscillators. In generative modeling, **continuous normalizing flows** steer a cloud of simple Gaussian noise along a learned velocity field until it morphs into complex real-world data while tracking exact density changes via the field's divergence.\n\nLikewise, modern diffusion models replace noisy random walks with deterministic **probability flow ODEs** (explored in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)), enabling fast adaptive solvers to draw crisp samples in far fewer steps. On screen, our `2D` oscillator highlights how cleanly continuous fields transport states over time. Yet even a flawless Neural ODE hides its learned dynamics inside opaque weights, so next we flip the goal and ask how to recover a short, human-readable equation directly from trajectory data.",
      callout: "Continuous vector fields power both physical trajectory modeling and deterministic generative probability flows.",
      presetPatch: { view: "ode", eulerSteps: 20, rkTol: 0.01, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-5",
      kicker: "Symbolic Discovery",
      title: "SINDy Sparse Governing Equations",
      body: "Slide 4 noted that Neural ODEs predict trajectories accurately yet remain black boxes that engineers cannot easily inspect, audit, or extrapolate safely outside the training domain. **Sparse Identification of Nonlinear Dynamics (SINDy)** takes a complementary path by searching for **parsimony**, the simplest explicit equation that explains the observed motion. First, it evaluates a candidate library $\\Theta(X)$ of seven simple functions (`1, x, y, x^2, x*y, y^2, x^3`) across measured trajectory states.\n\nFitting plain least squares against noisy velocity measurements scatters small bogus weights across every candidate term. SINDy removes that clutter via **Sequential Thresholded Least Squares (STLSQ)**: run least squares, zero out every coefficient smaller than **sparsity threshold** $\\lambda$, and refit solely on the surviving terms. On screen, compare green `True` bars against blue `Learned` bars for the $x$-equation (left) and $y$-equation (right); next you will control both Neural ODE solvers and SINDy discovery directly.",
      callout: "SINDy trades black-box weights for compact symbolic laws by pruning noisy candidate terms below a sparsity cutoff.",
      presetPatch: { view: "sindy", sindyNoise: 0.04, sindyLambda: 0.14, alpha: 0.25, omega: 1.4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Euler Truncation Error and Step Count",
      body: "Let us measure discretization drift directly on the `2D` damped cubic spring from Slide 1. On the left phase portrait, position $x$ runs horizontally and velocity state $y$ runs vertically. The solid green spiral shows the accurate continuous reference trajectory, whereas the red dashed curve uses coarse explicit Euler steps (mirroring a shallow ResNet). Notice how straight tangent steps overshoot every tight bend, inflating the red **Euler Error** bar on the right well above `1.0`.\n\nRefine the explicit time grid using the **Euler Steps** slider until the dashed red spiral pulls closely onto the green reference curve and cumulative Euler error drops below `0.40`. Notice the tradeoff: shrinking step size cuts global drift proportionally, yet raises total function evaluations linearly.",
      tryPrompt: "Refine the explicit Euler grid until the dashed red trajectory stops overshooting outward and final Euler error falls below 0.40.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 },
      visibleControls: ["eulerSteps"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just tamed explicit discretization drift by shrinking the fixed step size $\\Delta t$. Explicit Euler holds the velocity constant across each time step, curving late and injecting artificial outward energy on every bend. Increasing the step count shrinks $\\Delta t$, cuts $\\mathcal{O}(\\Delta t^2)$ local truncation error quadratically, and reduces cumulative $\\mathcal{O}(\\Delta t)$ global drift proportionally.",
      takeaway: "Refining a fixed Euler grid cuts discretization drift proportionally at the cost of linearly more evaluations.",
      goal: {
        prompt: "Refine the explicit Euler step count until the dashed red spiral tracks the green reference with final Euler error below 0.40.",
        hint: "Increase Euler Steps using the slider and watch the red dashed spiral tighten inward while the red Euler Error bar drops below 0.40.",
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
          return `Euler steps = ${sim.eulerSteps}, Euler error = ${res.eulerError.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Explicit Euler Step",
        formula: "z_{k+1} = z_k + \\Delta t\\, f(z_k, t_k)",
        citations: ["chen2018neuralode", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A fixed-step explicit Euler simulator models a damped pendulum spiral, yet the simulated path spirals slightly outward instead of inward. What causes this artifact?",
        options: [
          "The pendulum's physical damping coefficient turns negative whenever time is discretized.",
          "Straight-line tangent steps overshoot curved trajectories, accumulating O(dt^2) local truncation errors into O(dt) global drift.",
          "Explicit Euler evaluates derivatives backward in time using the adjoint equation.",
          "Adaptive step controllers force the pendulum to gain extra momentum."
        ],
        correctIndex: 1,
        hint: "Picture stepping straight along the tangent to a circle: does the endpoint land inside or outside the curve?",
        explanation: "Every straight tangent step along an inward spiral lands slightly outside the true curve, committing $\\mathcal{O}(\\Delta t^2)$ local error that sums over $N \\propto 1/\\Delta t$ steps into $\\mathcal{O}(\\Delta t)$ global outward drift."
      }
    },
    {
      id: "step-2",
      title: "Adaptive Runge-Kutta Tolerance",
      body: "In Step 1, you tamed drift only by paying for uniformly fine Euler steps across the entire horizon. Now let the embedded **Bogacki-Shampine Runge-Kutta** solver allocate effort automatically. Right now its tolerance starts loose (`0.080`), letting the solid blue curve drift noticeably away from the green truth.\n\nTighten the **Adaptive RK Tolerance** budget until the solver locks the blue trajectory tightly onto the green spiral with final **Adaptive RK Error** below `0.05`. Watch the right panel update `RK NFE` alongside the near-zero mismatch between continuous adjoint and finite-difference gradients, and try dragging the bottom-right handle to vary damping and frequency.",
      tryPrompt: "Tighten the adaptive solver's error budget until the blue curve locks onto the green reference with final RK error below 0.05.",
      presetPatch: { view: "ode", eulerSteps: 16, rkTol: 0.08, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Adaptive Solvers",
          title: "Controlling Error Bounds Dynamically",
          body: "Step 1 showed that fixed-step grids force an awkward tradeoff: either waste compute everywhere or suffer drift on sharp bends. An embedded **Bogacki-Shampine Runge-Kutta** solver removes manual step-size guessing without ever needing the ground-truth curve.\n\nAt each advance, it builds both a 2nd-order and a 3rd-order estimate from shared slope evaluations. Whenever those two estimates disagree beyond your tolerance budget, the controller shrinks $\\Delta t$ right on the sharp turn; wherever they agree closely, it stretches $\\Delta t$ to keep **NFE** low.",
          callout: "Tighter tolerances trigger finer steps only where curvature spikes, keeping NFE far below uniform fine grids."
        }
      ],
      visibleControls: ["rkTol"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just tuned an embedded error controller in action. Comparing nested 2nd- and 3rd-order Runge-Kutta updates produces a free local error estimate at every step. Tightening tolerance rejects sloppy steps early on tight bends while keeping larger strides on smooth segments, driving error below `0.05` with modest NFE.",
      takeaway: "Adaptive error tolerances protect trajectory accuracy on sharp turns without wasting evaluations on smooth arcs.",
      goal: {
        prompt: "Tighten the adaptive Runge-Kutta error budget so the blue curve hugs the green reference with RK error under 0.05.",
        hint: "Lower the Adaptive RK Tolerance slider toward the tight left end of its range and watch the blue RK Error bar drop below 0.05.",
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
          return `RK tol = ${sim.rkTol.toFixed(3)}, RK error = ${res.rkError.toFixed(3)}, RK NFE = ${res.rkNfe}`;
        }
      },
      formalization: {
        label: "Embedded Runge-Kutta Error",
        formula: "\\|z_{n+1} - \\hat{z}_{n+1}\\| < \\text{tol}",
        citations: ["chen2018neuralode", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "How does an embedded adaptive Runge-Kutta solver know when to shrink its step size if it never sees the exact analytical solution?",
        options: [
          "It measures the discrepancy between two updates of different polynomial orders built from shared intermediate slopes.",
          "It always halves the step size after every single iteration until time freezes.",
          "It runs backpropagation through time on every step to check gradient norm.",
          "It requires a precomputed reference trajectory stored in GPU memory."
        ],
        correctIndex: 0,
        hint: "Recall what the word 'embedded' refers to in Bogacki-Shampine RK23.",
        explanation: "Embedded pairs reuse the same slope evaluations to compute both a lower-order and higher-order step; their difference estimates local truncation error and guides automatic step-size scaling."
      }
    },
    {
      id: "step-3",
      title: "Adjoint Memory and Augmented Crossing Flows",
      body: "Steps 1 and 2 focused on forward numerical accuracy. Now inspect the **Adjoint & ANODE** view, where training memory and flow topology sit side by side. On the left, notice how red BPTT activation memory grows linearly with solver steps $N$, while Pontryagin's green **continuous adjoint** curve stays flat at `0.53 MB` regardless of depth.\n\nOn the right, a `1D` Neural ODE tries to swap two particles: blue starts at $-1$ targeting $+1$, while orange starts at $+1$ targeting $-1$. Because smooth `1D` ODE trajectories cannot intersect without sharing the same velocity forever, both stall in the middle with high endpoint MSE. Break this topological traffic jam by lifting the state into an extra auxiliary dimension so both paths rotate cleanly around opposite sides of the `Lifted (x, a)` inset and hit their swapped targets.",
      tryPrompt: "Lift the stalled 1D ODE into an extra dimension in Adjoint & ANODE view so both trajectories detour smoothly past each other and reach their swapped targets.",
      presetPatch: { view: "adjoint", solverSteps: 64, augmented: false, coupling: 1.0 },
      bridgePages: [
        {
          id: "bridge-3-anode",
          kicker: "Memory and Topology",
          title: "Why Continuous Flows Need Extra Dimensions",
          body: "Training a deep Neural ODE via standard backpropagation through time (BPTT) stores every forward activation, causing memory to scale linearly as $\\mathcal{O}(N)$ with solver steps. Pontryagin's **continuous adjoint method** removes that cache by solving an adjoint sensitivity ODE $a(t)$ backward from the endpoint in flat $\\mathcal{O}(1)$ memory.\n\nYet expressivity hits a separate wall called **topological non-crossing**: by uniqueness of ODE solutions, two trajectories meeting at the same $(z, t)$ must share the exact same velocity $f(z, t)$ forever, so `1D` points can never swap order. **Augmented Neural ODEs (ANODE)** append an extra zero-initialized coordinate $a_{\\text{aug}}$, turning a blocked `1D` swap into an effortless `2D` rotation.",
          callout: "Adjoints solve the O(N) memory bottleneck; extra state dimensions solve the 1D topological crossing bottleneck."
        }
      ],
      visibleControls: ["view", "solverSteps", "augmented", "coupling"],
      visibleLayers: ["adjoint"],
      focusHandles: ["adjoint-handle", "anode-handle"],
      whyExplanation: "You just resolved the classic topological limitation proved by Dupont et al. (2019). Because a continuous ODE defines a homeomorphism on state space, two `1D` curves can never pass through one another to invert their order. Appending an auxiliary coordinate lifts the two paths into opposite half-planes of `(x, a)`, allowing a smooth rotation that collapses endpoint MSE to zero while retaining $\\mathcal{O}(1)$ adjoint memory.",
      takeaway: "Continuous adjoints give constant-memory gradients, while augmented dimensions let non-crossing ODE flows untangle complex mappings.",
      goal: {
        prompt: "Enable state augmentation in Adjoint & ANODE view so the stalled trajectories detour through the extra dimension and swap targets with near-zero MSE.",
        hint: "Toggle State Augmentation from Standard (1D) to Augmented (2D) and watch the lifted (x, a) inset separate the two curves cleanly.",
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
          return `Mode = ${sim.augmented ? "Augmented (2D)" : "Standard (1D)"}, endpoint MSE = ${mem.endpointMse.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Adjoint Dynamics & Augmented State",
        formula: "\\frac{da(t)}{dt} = -a(t)^\\top \\frac{\\partial f}{\\partial z}, \\quad \\tilde{z}(t) = [z(t),\\, a_{\\text{aug}}(t)]",
        citations: ["chen2018neuralode", "dupont2019anode"]
      },
      microCheck: {
        question: "Why can no smooth 1D Neural ODE map x = -1 to +1 and x = +1 to -1 at the same terminal time T, no matter how large the neural network f_theta is?",
        options: [
          "Adaptive Runge-Kutta solvers refuse to integrate negative coordinates.",
          "By uniqueness of ODE solutions, distinct trajectories cannot cross at the same point and time, so 1D ordering is topologically preserved.",
          "Pontryagin's adjoint equation always returns zero gradient in 1D.",
          "Explicit Euler steps require at least two dimensions to update weights."
        ],
        correctIndex: 1,
        hint: "If two 1D trajectories tried to swap positions continuously, what would happen at the moment they met?",
        explanation: "Because a Lipschitz velocity field assigns one unique velocity at every $(z, t)$, two trajectories that meet must move identically forever. Thus `1D` ODEs preserve point ordering unless lifted into higher dimensions."
      }
    },
    {
      id: "step-4",
      title: "SINDy Noise and Sparsity Thresholding",
      body: "Steps 1 through 3 modeled dynamics with black-box neural vector fields. Now enter **SINDy Discovery** to distill explicit polynomial equations straight from noisy measurements. On the left, green `True` bars mark the real $x$-equation terms while blue `Learned` bars show the current fit across seven basis functions (`1, x, y, x^2, x*y, y^2, x^3`); the right panel shows the $y$-equation and counts `Active Terms` out of `14` slots (only `5` are genuinely nonzero).\n\nRight now sensor noise and a tiny threshold fool ordinary least squares into filling almost every slot with spurious blue clutter. Use **Sparsity Threshold** $\\lambda$ (and sensor noise if helpful) to prune the noise artifacts until STLSQ isolates a compact governing model with at most `6` active terms.",
      tryPrompt: "Prune the noisy polynomial clutter in SINDy Discovery view until sparse regression recovers a parsimonious model with at most 6 active terms.",
      presetPatch: { view: "sindy", sindyNoise: 0.08, sindyLambda: 0.01, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-4-sindy",
          kicker: "Black-Box vs Symbolic",
          title: "From Implicit Neural Flows to Sparse Equations",
          body: "Steps 1 through 3 kept the learned vector field locked inside neural weights, gaining flexibility without exposing an interpretable physical law. **SINDy** flips that paradigm whenever engineers need compact symbolic equations they can audit and extrapolate.\n\nFirst, it builds a library matrix $\\Theta(X)$ evaluating seven polynomial candidates (`1, x, y, x^2, x*y, y^2, x^3`) on sampled states alongside estimated derivatives $\\dot{X}$. Next, **Sequential Thresholded Least Squares (STLSQ)** alternates ordinary least squares with hard thresholding below $\\lambda$, refitting solely on surviving candidates to strip out noise bias.",
          callout: "Neural ODEs learn implicit flows; SINDy distills trajectories into sparse, human-readable differential equations."
        }
      ],
      visibleControls: ["view", "sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sindy-handle"],
      whyExplanation: "You just used STLSQ to separate real dynamics from measurement noise. Under noisy derivatives, plain least squares assigns small nonzero weights to every unused library column to overfit random fluctuations. Raising the sparsity cutoff above the noise floor zeroes out those spurious columns, and refitting on the surviving support restores clean physical coefficients.",
      takeaway: "Sequential thresholded least squares prunes noise-induced basis terms to reveal a compact governing equation.",
      goal: {
        prompt: "Prune noisy library clutter in SINDy Discovery view so STLSQ leaves a compact model with at most 6 active terms.",
        hint: "Raise the Sparsity Threshold λ slider above the small spurious bars (optionally lowering sensor noise too) until Active Terms drops to 6 or fewer.",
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
          return `Threshold λ = ${sim.sindyLambda.toFixed(2)}, Active terms = ${res.sindy.activeTermsCount}`;
        }
      },
      formalization: {
        label: "STLSQ Sparse Regression",
        formula: "\\min_{\\Xi} \\| \\Theta(X)\\Xi - \\dot{X} \\|_2^2 + \\lambda \\| \\Xi \\|_0",
        citations: ["brunton2016sindy", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does SINDy refit ordinary least squares on only the surviving columns after zeroing out small coefficients below threshold lambda?",
        options: [
          "To eliminate shrinkage bias and let the true surviving terms fit the dynamics cleanly without compensating for deleted noise columns.",
          "To switch the solver from adaptive Runge-Kutta to explicit Euler.",
          "To force every remaining coefficient to equal exactly 1.0.",
          "To increase sensor noise variance before the next iteration."
        ],
        correctIndex: 0,
        hint: "Think about what happens to remaining weights when correlated bogus columns are removed from a regression.",
        explanation: "Spurious noise columns soak up part of the signal during the first fit; removing them and refitting OLS solely on the active support yields unbiased estimates of the true physical coefficients."
      }
    },
    {
      id: "step-5",
      title: "Balancing Sparsity and Coefficient Accuracy",
      body: "In Step 4, raising $\\lambda$ cleaned away noisy clutter, yet aggressive pruning carries an opposite danger: deleting real physics. Here we start from an over-pruned model where the cutoff sits well above the weak nonlinear cubic stiffness ($-0.20\\,x^3$ in the $x$-equation). Look at the `x^3` bar on the left: STLSQ has wiped it completely to zero, forcing the remaining linear bars to absorb the error and pushing `L2 Err` high.\n\nFind the **parsimony sweet spot** between the sensor noise floor and the weakest real physical coefficient. Adjust **Sparsity Threshold** $\\lambda$ and **SINDy Sensor Noise** together so the true cubic restoring term reappears, spurious clutter stays pruned, and overall coefficient `L2 Err` drops below `0.15`.",
      tryPrompt: "Rescue the over-pruned model by balancing the sparsity threshold and sensor noise until the true cubic stiffness returns and L2 error drops below 0.15.",
      presetPatch: { view: "sindy", sindyNoise: 0.03, sindyLambda: 0.36, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-5-parsimony",
          kicker: "Optimal Parsimony",
          title: "Avoiding Over-Pruning of Weak True Terms",
          body: "Step 4 showed how under-thresholding leaves spurious noise terms cluttering the equation. Yet true parsimony means keeping the simplest model that still captures real physics, not deleting small coefficients blindly.\n\nReal physical systems routinely pair large linear terms with weaker nonlinear terms, like the cubic restoring stiffness $-0.20\\,x^3$ in our oscillator. Whenever threshold $\\lambda$ climbs above that weak term's magnitude, STLSQ erases real physics and spikes `L2 Err` (the root-sum-of-squares gap between true and learned coefficients). Next, dial both noise and threshold into the narrow recovery window.",
          callout: "True parsimony sits inside the window above the noise floor yet strictly below the smallest real physical term."
        }
      ],
      visibleControls: ["sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sindy-handle"],
      whyExplanation: "You just hit the exact recovery window of sparse system identification. When sensor noise is low enough that the initial estimate of $-0.20\\,x^3$ stays clear of clutter, placing $\\lambda$ strictly between the noise floor and `0.20` prunes every bogus polynomial while preserving all five genuine governing terms, collapsing coefficient L2 error below `0.15`.",
      takeaway: "Reliable sparse discovery places the sparsity cutoff strictly between the measurement noise floor and the weakest true physical term.",
      goal: {
        prompt: "Recover the missing cubic stiffness term in SINDy Discovery view and drive coefficient L2 error below 0.15 without re-introducing noise clutter.",
        hint: "Lower Sparsity Threshold λ below the cubic coefficient magnitude (0.20) and reduce Sensor Noise so the weak x^3 term survives cleanly.",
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
          return `Threshold λ = ${sim.sindyLambda.toFixed(2)}, Active = ${res.sindy.activeTermsCount}, L2 err = ${res.sindy.sindyL2Error.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Sparse Coefficient Recovery",
        formula: "\\| \\Xi_{\\text{true}} - \\Xi_{\\text{learned}} \\|_2 < \\epsilon",
        citations: ["brunton2016sindy", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A nonlinear oscillator has a genuine weak cubic stiffness of -0.20*x^3 alongside strong linear terms of magnitude 1.4. What happens if you set STLSQ threshold lambda = 0.35?",
        options: [
          "STLSQ recovers all five true terms with zero error because 0.35 removes all noise.",
          "STLSQ wipes out the genuine -0.20*x^3 term along with noise, leaving an underfit linear model with high coefficient error.",
          "STLSQ automatically switches to a Neural ODE to represent the missing cubic term.",
          "Sensor noise drops to zero whenever lambda exceeds 0.30."
        ],
        correctIndex: 1,
        hint: "Compare the cutoff magnitude 0.35 against the true cubic coefficient magnitude 0.20.",
        explanation: "Because $|-0.20| < 0.35$, over-thresholding deletes the true cubic restoring force during pruning, forcing the remaining linear terms to misfit the nonlinear dynamics."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "ResNets as Discretized ODEs",
      kicker: "Continuous Depth",
      question: "A Residual Network updates hidden representations via $z_{k+1} = z_k + f_\\theta(z_k)$. Which numerical integration scheme does this discrete update directly mirror?",
      options: [
        "Backward implicit Runge-Kutta with zero truncation error.",
        "An explicit forward Euler discretization step (with step size 1) of the continuous ODE $dz/dt = f_\\theta(z)$.",
        "Sequential thresholded least squares on polynomial libraries.",
        "Pontryagin's backward adjoint sensitivity equation."
      ],
      correctIndex: 1,
      hint: "Compare $z_{k+1} = z_k + \\Delta t\\, f(z_k)$ with a standard ResNet skip-connection block.",
      explanation: "Taking the continuous limit as step size $\\Delta t \\to 0$ turns stacked ResNet updates $z_{k+1} = z_k + \\Delta t\\, f_\\theta(z_k)$ into the continuous Neural ODE $dz/dt = f_\\theta(z, t)$."
    },
    {
      id: "quiz-2",
      title: "Adjoint O(1) Memory Scaling",
      kicker: "Adjoint Method",
      question: "Why does training a 128-step Neural ODE with Pontryagin's continuous adjoint method use constant O(1) memory instead of the O(N) memory required by standard BPTT?",
      options: [
        "The adjoint method skips computing parameter gradients altogether.",
        "The adjoint method reconstructs states backward from the terminal endpoint by integrating an adjoint ODE, avoiding caching all N intermediate forward states.",
        "The adjoint method compresses every layer into a 1-bit binary weight.",
        "The adjoint method forces the adaptive solver to take only 1 step."
      ],
      correctIndex: 1,
      hint: "Compare storing every forward checkpoint in GPU RAM against re-integrating the trajectory backward from z(T).",
      explanation: "Rather than caching all $N$ forward activations in memory, the adjoint method integrates both $z(t)$ and sensitivity $a(t)$ backward from $T$ to $0$, keeping activation memory flat at $\\mathcal{O}(1)$."
    },
    {
      id: "quiz-3",
      title: "Topological Limits and ANODE",
      kicker: "Topology",
      question: "Why do Augmented Neural ODEs (ANODE) append extra zero-initialized dimensions to the state vector before integrating?",
      options: [
        "So trajectories can detour smoothly through higher dimensions and represent mappings that would require impossible path crossings in the original state space.",
        "So explicit Euler steps can run without any local truncation error.",
        "So BPTT memory drops below O(1) to zero bytes.",
        "So SINDy can remove all polynomial columns from its candidate library."
      ],
      correctIndex: 0,
      hint: "Recall what happened in Step 3 when blue (-1 -> +1) and orange (+1 -> -1) collided in 1D versus rotated in 2D.",
      explanation: "Standard ODE flows are homeomorphisms whose trajectories cannot intersect; augmenting the state lets paths bypass one another in higher dimensions and achieve zero endpoint error."
    },
    {
      id: "quiz-4",
      title: "Role of the SINDy Candidate Library",
      kicker: "Symbolic Discovery",
      question: "In SINDy's governing equation model $\\dot{X} = \\Theta(X)\\Xi$, what does the matrix $\\Theta(X)$ contain?",
      options: [
        "The backpropagated adjoint gradients of a neural network.",
        "The adaptive step sizes chosen by Bogacki-Shampine RK23.",
        "Candidate nonlinear basis functions (such as $1, x, y, x^2, xy, y^2, x^3$) evaluated on measured state snapshots.",
        "Random Gaussian noise samples added to stabilize ordinary least squares."
      ],
      correctIndex: 2,
      hint: "Think of the seven labeled columns along the horizontal axis of the SINDy bar chart.",
      explanation: "Each column of $\\Theta(X)$ evaluates one candidate basis function across the measured trajectory, so a sparse weight vector $\\Xi$ picks out the exact symbolic governing equation."
    },
    {
      id: "quiz-5",
      title: "Choosing the STLSQ Sparsity Window",
      kicker: "Parsimony",
      question: "On a noisy trajectory whose weakest genuine physical term has magnitude 0.20, what happens if you pick STLSQ threshold lambda too small versus too large?",
      options: [
        "Too small keeps spurious noise-driven terms cluttering the model; too large deletes the genuine 0.20 physical term and inflates coefficient error.",
        "Too small deletes all true terms; too large adds infinitely many extra basis functions.",
        "Any positive value of lambda guarantees zero L2 coefficient error regardless of noise.",
        "Threshold lambda only affects forward ODE integration, never the SINDy regression."
      ],
      correctIndex: 0,
      hint: "Combine the lessons from Step 4 (under-pruning noise) and Step 5 (over-pruning the weak cubic term).",
      explanation: "Optimal sparse discovery requires placing $\\lambda$ above the measurement noise floor to kill bogus terms yet strictly below the smallest true coefficient (`0.20`) so genuine nonlinear physics survives."
    },
    {
      id: "quiz-6",
      title: "Adaptive Tolerances and NFE",
      kicker: "Numerical Solvers",
      question: "When you tighten the error tolerance of an adaptive Runge-Kutta solver on a high-frequency nonlinear oscillator, what happens to accuracy and Number of Function Evaluations (NFE)?",
      options: [
        "Error increases while NFE drops to one.",
        "Both error and NFE stay completely fixed because tolerance only changes plot colors.",
        "Error falls to zero in a single Euler step regardless of frequency.",
        "Trajectory error drops toward the tighter bound while NFE rises because the controller takes smaller steps on sharp bends."
      ],
      correctIndex: 3,
      hint: "Think about the compute-versus-accuracy knob inside an adaptive ODE solver.",
      explanation: "Tightening tolerance forces the error controller to reject coarse bends and take finer steps, lowering trajectory error while spending more function evaluations (higher NFE)."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "From Discrete Residual Blocks to Continuous-Depth ODEs",
      category: "theory",
      markdown: "Chen et al. (2018) observed that a deep ResNet block $z_{k+1} = z_k + f(z_k, \\theta_k)$ equals an explicit forward Euler step with $\\Delta t = 1$. Parameterizing a continuous velocity field $f(z(t), t, \\theta)$ defines hidden representations as the exact integral $z(T) = z(0) + \\int_0^T f(z(t), t, \\theta)\\,dt$. Unlike fixed-depth networks, continuous-depth models decouple model parameters from solver discretization, allowing users to trade speed for precision at inference time.",
      formula: "\\frac{dz(t)}{dt} = f(z(t), t, \\theta), \\qquad z(T) = z(0) + \\int_0^T f(z(t), t, \\theta)\\,dt",
      citations: ["chen2018neuralode"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Embedded Bogacki-Shampine RK23 Error Control",
      category: "systems",
      markdown: "The Bogacki-Shampine (RK23) method uses four stages with the **First Same As Last (FSAL)** property (reusing the final slope $k_4$ as the next step's $k_1$, costing only `3` new evaluations per accepted step) to build a 3rd-order advance $z_{n+1}$ alongside a 2nd-order embedded check $\\hat{z}_{n+1}$. The controller scales the next step size via $h_{\\text{new}} = 0.9\\, h\\, (\\text{tol}/\\|z_{n+1} - \\hat{z}_{n+1}\\|)^{1/3}$, adapting smoothly to local stiffness.",
      formula: "h_{\\text{new}} = 0.9\\, h \\left(\\frac{\\text{tol} \\cdot (\\|z_{n+1}\\| + 1)}{\\|z_{n+1} - \\hat{z}_{n+1}\\|}\\right)^{1/3}",
      citations: ["hairer2006", "chen2018neuralode"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Pontryagin Continuous Adjoint and Augmented Neural ODEs",
      category: "theory",
      markdown: "Defining the adjoint sensitivity $a(t) = \\partial \\mathcal{L} / \\partial z(t)$, Pontryagin's theorem shows that $a(t)$ satisfies the backward linear ODE $\\dot{a}(t) = -a(t)^\\top \\frac{\\partial f}{\\partial z}$, while parameter gradients integrate via $\\frac{\\partial \\mathcal{L}}{\\partial \\theta} = -\\int_T^0 a(t)^\\top \\frac{\\partial f}{\\partial \\theta}\\,dt$ in $\\mathcal{O}(1)$ memory. Separately, Dupont et al. (2019) proved that standard ODE flows preserve input topology (homeomorphisms) and resolved crossing barriers by augmenting states with $a_{\\text{aug}}(0) = 0$.",
      formula: "\\frac{da(t)}{dt} = -a(t)^\\top \\frac{\\partial f}{\\partial z}, \\qquad \\frac{d}{dt}\\begin{bmatrix} z(t) \\\\ a_{\\text{aug}}(t) \\end{bmatrix} = f\\!\\left(\\begin{bmatrix} z(t) \\\\ a_{\\text{aug}}(t) \\end{bmatrix}, t, \\theta\\right)",
      citations: ["chen2018neuralode", "dupont2019anode"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Instantaneous Change of Variables and Probability Flows",
      category: "architecture",
      markdown: "For continuous normalizing flows and probability flow ODEs, tracking how probability density $p_t(z_t)$ evolves along $\\dot{z} = f(z, t)$ avoids expensive $\\mathcal{O}(d^3)$ Jacobian determinants: the **instantaneous change of variables** uses only the trace (divergence) $\\nabla \\cdot f$, estimable in $\\mathcal{O}(d)$ via Hutchinson's trace estimator. This continuity equation links Neural ODEs directly to score-based diffusion and flow matching.",
      formula: "\\frac{\\partial \\ln p_t(z(t))}{\\partial t} = -\\operatorname{Tr}\\!\\left(\\frac{\\partial f}{\\partial z(t)}\\right) = -\\nabla \\cdot f(z(t), t)",
      citations: ["chen2018neuralode", "song2021", "lipman2023"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Sparse Identification of Nonlinear Dynamics (SINDy)",
      category: "architecture",
      markdown: "Brunton, Proctor, and Kutz (2016) exploited the physical observation that most governing equations in mechanics, fluids, and biology contain only a handful of active terms inside a broad basis library $\\Theta(X)$. Casting discovery as sparse linear regression $\\dot{X} \\approx \\Theta(X)\\Xi$ turns symbolic physics identification into fast convex-like optimization, yielding compact models that generalize far better out of distribution than opaque black-box approximators.",
      formula: "\\dot{X} = \\Theta(X)\\,\\Xi, \\qquad \\Theta(X) = \\begin{bmatrix} 1 & X & X^{P_2} & X^{P_3} & \\cdots \\end{bmatrix}",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Local vs Global Truncation Error in Explicit Euler",
      category: "theory",
      markdown: "Expanding the exact flow in a Taylor series gives $z(t + \\Delta t) = z(t) + \\Delta t\\, f(z(t)) + \\frac{1}{2}\\Delta t^2\\, J_f f + \\mathcal{O}(\\Delta t^3)$. Explicit Euler drops the quadratic curvature term, incurring $\\mathcal{O}(\\Delta t^2)$ local error on every single step. Marching over a fixed horizon $T = N\\Delta t$ sums $N = T/\\Delta t$ local errors, yielding $\\mathcal{O}(\\Delta t)$ global error and artificial energy growth on oscillatory systems unless symplectic or higher-order schemes are used.",
      formula: "\\|z_{\\text{Euler}}(T) - z_{\\text{exact}}(T)\\| \\le C\\,\\Delta t \\left(e^{LT} - 1\\right)",
      citations: ["hairer2006"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why NFE Spikes During Neural ODE Training (Stiffness)",
      category: "systems",
      markdown: "A well-known practical pitfall of training Neural ODEs with adaptive solvers is **NFE blowup**: as gradient descent pushes neural weights $\\theta$ larger, the vector field becomes stiffer and more curved, causing the adaptive controller to take exponentially more tiny steps per batch. Regularizing the kinetic energy $\\int \\|f(z, t)\\|^2\\,dt$ or the Jacobian Frobenius norm $\\|\\nabla_z f\\|_F^2$ keeps learned flows smooth and keeps NFE low throughout training.",
      formula: "\\mathcal{R}_{\\text{kinetic}} = \\int_0^T \\|f(z(t), t, \\theta)\\|_2^2\\,dt + \\gamma \\int_0^T \\|\\nabla_z f(z(t), t, \\theta)\\|_F^2\\,dt",
      citations: ["chen2018neuralode", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Verify Adjoint vs Finite-Difference Gradient Parity",
      category: "systems",
      markdown: "In `step-2`, the right panel verifies that the backward continuous adjoint gradient matches central finite differences $\\frac{\\mathcal{L}(z_0 + \\epsilon e_i) - \\mathcal{L}(z_0 - \\epsilon e_i)}{2\\epsilon}$. An honest numerical nuance: on strongly dissipative or chaotic systems, running $z(t)$ backward from $z(T)$ can amplify tiny discretization errors exponentially, causing **adjoint gradient drift**. Practical packages like `diffrax` and `torchdiffeq` combine adjoints with **binomial checkpointing** (revolving checkpoints) to stay accurate with logarithmic memory.",
      formula: "\\frac{\\partial \\mathcal{L}}{\\partial z_0} = a(0) \\approx \\frac{\\mathcal{L}(z_0 + \\epsilon e_i) - \\mathcal{L}(z_0 - \\epsilon e_i)}{2\\epsilon}",
      citations: ["chen2018neuralode", "giles2000"]
    },
    {
      id: "dd-bridge-3-anode",
      slideId: "bridge-3-anode",
      title: "Picard-Lindelof Uniqueness and Diffeomorphic Flows",
      category: "theory",
      markdown: "By the **Picard-Lindelof theorem**, if $f(z, t)$ is Lipschitz continuous in $z$ and continuous in $t$, the initial value problem $\\dot{z} = f(z, t)$ has a unique solution through every point. Because trajectories cannot merge or split in finite time, the time-$T$ map $\\Phi_T: z(0) \\mapsto z(T)$ is a **homeomorphism** (in fact, a diffeomorphism) preserving connectedness, knots, and orientation. In `1D`, every orientation-preserving homeomorphism is strictly monotonic, forbidding $g(-1) = +1$ and $g(+1) = -1$.",
      formula: "z_1(0) < z_2(0) \\implies \\Phi_T(z_1(0)) < \\Phi_T(z_2(0)) \\quad \\forall\\, T \\in \\mathbb{R} \\text{ in } 1\\text{D}",
      citations: ["dupont2019anode"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "How Augmented Dimensions Simplify Flow Transport",
      category: "architecture",
      markdown: "Appending a single zero-initialized coordinate $a_{\\text{aug}}(0) = 0$ lifts the `1D` reflection task into the `2D` plane $(x, a_{\\text{aug}})$, where a simple linear rotation $\\dot{x} = -\\pi a_{\\text{aug}}$, $\\dot{a}_{\\text{aug}} = \\pi x$ swaps $(-1, 0)$ and $(+1, 0)$ smoothly in unit time $T = 1$. Beyond resolving impossible crossings, Dupont et al. (2019) showed that even on representable tasks, augmented dimensions allow dramatically straighter, lower-NFE trajectories than cramped unaugmented flows.",
      formula: "\\frac{d}{dt}\\begin{bmatrix} x \\\\ a_{\\text{aug}} \\end{bmatrix} = \\begin{bmatrix} 0 & -\\omega \\\\ \\omega & 0 \\end{bmatrix}\\begin{bmatrix} x \\\\ a_{\\text{aug}} \\end{bmatrix} \\implies x(T) = x(0)\\cos(\\omega T)",
      citations: ["dupont2019anode", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4-sindy",
      slideId: "bridge-4-sindy",
      title: "Derivative Estimation Noise Amplification in SINDy",
      category: "systems",
      markdown: "Unlike Neural ODEs (which integrate forward and compare directly against noisy positions $X$), classical SINDy regresses against time derivatives $\\dot{X}$. Naive finite differences $(x_{k+1} - x_k)/\\Delta t$ amplify high-frequency sensor noise by $1/\\Delta t$, quickly corrupting the normal equations $\\Theta^\\top \\Theta \\Xi = \\Theta^\\top \\dot{X}$. Real deployments mitigate this using Savitzky-Golay smoothing, total-variation regularized differentiation, or **Weak-form SINDy**, which integrates against smooth test functions to move derivatives off noisy data.",
      formula: "\\int_{t_a}^{t_b} \\phi(t)\\,\\dot{x}(t)\\,dt = -\\int_{t_a}^{t_b} \\dot{\\phi}(t)\\,x(t)\\,dt = \\int_{t_a}^{t_b} \\phi(t)\\,\\Theta(x(t))\\Xi\\,dt",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Why STLSQ Outperforms Plain L1 (LASSO) on Physics Libraries",
      category: "theory",
      markdown: "Polynomial library columns ($x$ and $x^3$, or $1$ and $x^2$) are strongly correlated along trajectories, creating ill-conditioned Gram matrices $\\Theta^\\top \\Theta$. Pure $\\ell_1$ LASSO shrinks every active coefficient toward zero and often retains small correlated false positives to offset that bias. STLSQ approximates non-convex $\\ell_0$ sparsity directly by alternating hard thresholding at $\\lambda$ with unpenalized OLS refits on the active support, converging in just a few iterations to unbiased physical weights.",
      formula: "\\Xi^{(k+1)}_{S_k} = \\arg\\min_{\\Xi_{S_k}} \\|\\Theta_{S_k}\\Xi_{S_k} - \\dot{X}\\|_2^2, \\qquad S_k = \\{i : |\\Xi_i^{(k)}| \\ge \\lambda\\}",
      citations: ["brunton2016sindy", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-5-parsimony",
      slideId: "bridge-5-parsimony",
      title: "Pareto Front of Complexity vs Residual Error (AIC/BIC)",
      category: "theory",
      markdown: "In real scientific discovery where ground-truth coefficients $\\Xi_{\\text{true}}$ are unknown, engineers sweep $\\lambda$ across a logarithmic grid and plot trajectory prediction error against active term count $\\|\\Xi\\|_0$. The true governing law typically sits at the sharp **Pareto elbow** (selected automatically via AIC or BIC): reducing complexity below that elbow causes error to jump steeply (as happens when $-0.20\\,x^3$ is pruned), while adding terms past the elbow barely improves fit.",
      formula: "\\text{BIC}(\\lambda) = n \\ln\\!\\left(\\frac{\\|\\Theta\\Xi_\\lambda - \\dot{X}\\|_2^2}{n}\\right) + \\|\\Xi_\\lambda\\|_0 \\ln n",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Signal-to-Noise Threshold Condition for Exact Support Recovery",
      category: "systems",
      markdown: "Exact support recovery in `step-5` requires a non-empty gap between the largest spurious OLS coefficient induced by noise, $\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{OLS}}|$, and the smallest true active coefficient, $\\min_{i \\in S^*} |\\Xi_i^*| = 0.20$. When sensor noise grows too high, random correlations inflate spurious columns above `0.20` or pull the estimated cubic weight below $\\lambda$, closing the window completely. Ensembling SINDy over bootstrapped trajectory subsamples (Ensemble-SINDy) dramatically widens this recovery window.",
      formula: "\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{noise}}| < \\lambda < \\min_{i \\in S^*} |\\Xi_i^*|",
      citations: ["brunton2016sindy", "lippe2025uvadlc"]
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

      const maxErr = 2.2;
      const eW = res.eulerError < 1e-9 ? 0 : Math.min(rw, clamp(res.eulerError / maxErr, 0, 1) * rw);
      const rkW = res.rkError < 1e-9 ? 0 : Math.min(rw, clamp(res.rkError / maxErr, 0, 1) * rw);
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
      const botPad = isCompact ? 12 : 16;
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

      const maxCoeff = 3.2;
      const halfBarW = barMaxW * 0.5;
      const trueZeroX = bx + halfBarW;
      const learnedZeroX = lx + halfBarW;
      let lastTermLabelY = -Infinity;
      const minTermLabelGap = isCompact ? 8.5 : 10;
      for (let i = 0; i < numTerms; i++) {
        const y = left.y + topPad + i * rowH;
        if (y + Math.min(rowH, 4) > left.y + left.h - botPad) break;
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

        const drawSignedCoeffBar = (colX: number, zeroX: number, val: number, col: string) => {
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(colX, by, barMaxW, bh);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(zeroX, by);
          ctx.lineTo(zeroX, by + bh);
          ctx.stroke();
          if (Math.abs(val) > 0.001) {
            const w = Math.min(halfBarW, Math.max(2, (Math.abs(val) / maxCoeff) * halfBarW));
            ctx.fillStyle = col;
            ctx.fillRect(val >= 0 ? zeroX : zeroX - w, by, w, bh);
          }
        };

        drawSignedCoeffBar(bx, trueZeroX, trueC, PALETTE.green);
        drawSignedCoeffBar(lx, learnedZeroX, learnedC, PALETTE.blue);
      }

      if (barMaxW >= 56) {
        const tickY = left.y + left.h - 4;
        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textBaseline = "alphabetic";
        for (const colX of [bx, lx]) {
          ctx.textAlign = "left";
          ctx.fillText("-3.2", colX, tickY);
          ctx.textAlign = "center";
          ctx.fillText("0", colX + halfBarW, tickY);
          ctx.textAlign = "right";
          ctx.fillText("+3.2", colX + barMaxW, tickY);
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
