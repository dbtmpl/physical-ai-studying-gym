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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Neural ODEs & SINDy",
      body: "Physical systems evolve continuously in time, yet neural networks normally step through discrete layers one block at a time. In this lab, you will see how deep residual networks become continuous-time **Neural ODEs**, explore adaptive Runge-Kutta solvers, constant-memory adjoint training, augmented crossing flows, and sparse symbolic equation discovery with SINDy. We care because continuous-time models bridge deep learning directly to classical physics simulation and interpretable system identification.",
      callout: "Continuous-depth ODE integration, O(1)-memory adjoint sensitivity, augmented lifts, and sparse governing-equation discovery.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Continuous Depth",
      title: "ResNets as Discrete Euler Steps",
      body: "Picture a heavy pendulum swinging inside a jar of honey, tracing a smooth inward spiral through position-velocity phase space. A Residual Network (ResNet) updates its hidden state via $z_{k+1} = z_k + f_\\theta(z_k)$, which is mathematically one **explicit forward Euler step** ($\\Delta t = 1$) of a continuous **ordinary differential equation (ODE)** $\\dot{z} = f_\\theta(z, t)$, with position $x$ horizontal and velocity $y$ vertical on the left.\n\nExplicit Euler walks along a straight tangent for step $\\Delta t$, overshooting curved bends with local error $\\mathcal{O}(\\Delta t^2)$ and cumulative drift $\\mathcal{O}(\\Delta t)$. On screen at `8` Euler steps, the dashed red curve spirals outward from solid green damped-spring truth (`Euler Error = 0.785`): a purely numerical discretization artifact, not real anti-damping physics, while solid blue adaptive Runge-Kutta hugs green closely. Next, we see how adaptive solvers choose step sizes automatically.",
      callout: "ResNet updates mirror coarse Euler steps $z_{k+1} = z_k + \\Delta t\\,f(z_k)$; outward spiral drift is discretization error, not real physics.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-2",
      kicker: "Adaptive Solvers",
      title: "Adaptive Runge-Kutta and Function Evaluations",
      body: "Slide 1 showed that coarse fixed steps drift off curved spirals. Yet shrinking $\\Delta t$ uniformly wastes compute on gentle straightaways just to survive sharp turns.\n\nHow does a solver adapt its step size $h$ without knowing the true answer ahead of time? An **embedded adaptive Runge-Kutta solver** (here 2nd/3rd-order Bogacki-Shampine RK23) reuses shared slope probes to compute both a 3rd-order update $z_{n+1}$ and a 2nd-order check $\\hat{z}_{n+1}$.\n\nWhenever the gap $\\|z_{n+1} - \\hat{z}_{n+1}\\|$ fits inside target tolerance `tol`, the solver accepts the step and rescales $h_{\\text{new}} = 0.9\\, h\\, (\\text{tol} / \\|z_{n+1} - \\hat{z}_{n+1}\\|)^{1/3}$. Tight bends shrink $h$ while smooth arcs stretch $h$, keeping the **Number of Function Evaluations (NFE)** (total calls to $f_\\theta$) low while holding solid blue right on top of green truth on screen. Next, we confront two bottlenecks of training continuous-depth ODEs.",
      callout: "Embedded RK23 estimates local error from nested slope orders and scales $h$ dynamically to minimize NFE at target tolerance.",
      presetPatch: { view: "ode", eulerSteps: 28, rkTol: 0.005, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-3",
      kicker: "Adjoint and Augmentation",
      title: "Constant Memory and Crossing Flows",
      body: "Slide 2 solved forward accuracy with adaptive solvers, yet training Neural ODEs hits two fresh bottlenecks shown side by side now. On the left, standard backpropagation through time (BPTT) stores all $N$ solver stages in memory (climbing red $\\mathcal{O}(N)$ line, `36.3 MB` at $N = 64$). Pontryagin's **continuous adjoint method** avoids caching stages by integrating the **adjoint sensitivity** $a(t) = \\partial\\mathcal{L}/\\partial z(t)$ backward via $\\dot{a}(t) = -a(t)^\\top \\frac{\\partial f}{\\partial z}$, holding memory flat at $\\mathcal{O}(1)$ (`0.53 MB`, green line).\n\nOn the right, a topological wall appears. Because a smooth ODE assigns one unique velocity $f(z, t)$ to each point and time, two trajectories can never intersect without merging forever (the flow is a **homeomorphism**).\n\nIn `Standard (1D)` right now, blue (`-1` targeting `+1`) and orange (`+1` targeting `-1`) stall near zero. **Augmented Neural ODEs (ANODE)** break that deadlock by appending an extra coordinate $\\tilde{z}(t) = [z(t), a_{\\text{aug}}(t)]$ so paths swing cleanly past each other in `2D`. Next, we link continuous flows to probability transport.",
      callout: "Continuous adjoints give $\\mathcal{O}(1)$ training memory, while extra state dimensions resolve non-crossing `1D` ODE bottlenecks.",
      presetPatch: { view: "adjoint", solverSteps: 64, augmented: false, coupling: 1.0 }
    },
    {
      id: "intro-4",
      kicker: "Continuous Flows",
      title: "From Latent Flows to Probability Transport",
      body: "Slides 1 through 3 turned deep networks into continuous-time trajectories with constant-memory gradients and smooth invertible maps. That exact ODE machinery also powers generative density estimation.\n\nA **continuous normalizing flow** moves simple Gaussian noise along $\\dot{z} = f_\\theta(z, t)$ into complex data while tracking exact log-density via the **instantaneous change of variables**: $\\frac{\\partial \\ln p_t(z(t))}{\\partial t} = -\\nabla \\cdot f_\\theta(z(t), t)$. Gut-check the sign: if trajectories converge inward (negative divergence $\\nabla \\cdot f < 0$), density grows; if they spread outward, density drops.\n\nReplacing $\\mathcal{O}(d^3)$ Jacobian determinants with a single divergence trace ($\\mathcal{O}(d)$ via Hutchinson estimation) connects Neural ODEs straight to deterministic **probability flow ODEs** in diffusion and flow matching ([Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)). Still, an accurate neural field hides its physics inside opaque weights. Next, we distill trajectories back into compact, human-readable equations.",
      callout: "Instantaneous change of variables $\\partial_t \\ln p_t = -\\nabla \\cdot f$ links Neural ODEs directly to continuous normalizing flows and diffusion ODEs.",
      presetPatch: { view: "ode", eulerSteps: 20, rkTol: 0.01, alpha: 0.25, omega: 1.4 }
    },
    {
      id: "intro-5",
      kicker: "Symbolic Discovery",
      title: "SINDy Sparse Governing Equations",
      body: "Slide 4 noted that Neural ODEs predict motion accurately yet stay opaque black boxes that are hard to audit or extrapolate. What if we want compact, human-readable laws with the fewest active terms (**parsimony**)? **Sparse Identification of Nonlinear Dynamics (SINDy)** casts equation discovery as sparse regression $\\dot{X} = \\Theta(X)\\,\\Xi$, where $\\Theta(X)$ evaluates seven candidate polynomials (`1, x, y, x^2, x*y, y^2, x^3`) and $\\Xi$ holds sparse weights.\n\nPlain least squares on noisy derivatives $\\dot{X}$ scatters tiny bogus weights across every library column. SINDy strips out that clutter using **Sequential Thresholded Least Squares (STLSQ)**, approximating $\\min_\\Xi \\|\\Theta(X)\\Xi - \\dot{X}\\|_2^2 + \\lambda\\|\\Xi\\|_0$.\n\nIt alternates ordinary least squares with hard zeroing below **sparsity threshold** $\\lambda$, then refits cleanly on the surviving terms. On screen, compare green `True` bars against blue `Learned` bars for both equations. Next, you take the controls.",
      callout: "SINDy solves $\\dot{X} = \\Theta(X)\\Xi$ via STLSQ to distill noisy trajectories into compact, auditable symbolic laws.",
      presetPatch: { view: "sindy", sindyNoise: 0.04, sindyLambda: 0.14, alpha: 0.25, omega: 1.4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Euler Truncation Error and Step Count",
      body: "Slide 1 linked ResNet blocks to explicit forward Euler steps $z_{k+1} = z_k + \\Delta t\\,f(z_k)$ on our `2D` damped cubic oscillator. Right now the explicit solver uses only `8` coarse steps over $T = 3.0$. On the left phase portrait, the dashed red curve spirals visibly outside the solid green reference truth, with `Euler Error = 0.785` on the right.\n\nA student sees the dashed red curve spiraling outward and claims that the oscillator itself has negative physical damping injecting energy, so refining time discretization alone cannot push Euler error below `0.40`.\n\nFalsify their claim by refining the explicit grid until final **Euler Error** falls below `0.40`.",
      tryPrompt: "Falsify the negative-damping claim by refining the explicit Euler discretization until final Euler error drops below `0.40`.",
      presetPatch: { view: "ode", eulerSteps: 8, rkTol: 0.02, alpha: 0.25, omega: 1.4 },
      visibleControls: ["eulerSteps"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the physical anti-damping claim and exposed pure discretization drift. Explicit Euler freezes velocity across each finite step $\\Delta t = T/N$, overshooting the convex outside of every inward turn with $\\mathcal{O}(\\Delta t^2)$ local error and $\\mathcal{O}(\\Delta t)$ global drift.\n\nRefining to $N \\ge 24$ steps cuts Euler error from `0.785` down below `0.21`, proving the outward spiral was a numerical artifact. The engineering tradeoff is that global accuracy improves only linearly ($1/N$) while function evaluations grow linearly with $N$.",
      takeaway: "Outward Euler spiral drift is an O(dt) discretization artifact that shrinks proportionally as step count rises, at linear NFE cost.",
      goal: {
        prompt: "Falsify the anti-damping claim by reaching an explicit Euler discretization where final Euler error drops below `0.40`.",
        hint: "If explicit Euler's global drift scales as $\\mathcal{O}(T / N)$ with step count $N$, by roughly what factor must $N$ grow from `8` to cut `0.785` error well below `0.40`?",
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
        question: "You halve the fixed step size $\\Delta t \\mapsto \\Delta t / 2$ (doubling compute) on both a 1st-order explicit Euler solver (global error $\\mathcal{O}(\\Delta t)$) and a 3rd-order Runge-Kutta solver (global error $\\mathcal{O}(\\Delta t^3)$). By what factors do their global endpoint errors shrink?",
        options: [
          "Both shrink by `2x`, because halving $\\Delta t$ always halves global error.",
          "Euler shrinks by `2x`, whereas 3rd-order RK shrinks by `8x` ($2^3$), giving far steeper accuracy gains per unit of extra compute.",
          "Euler shrinks by `4x` ($2^2$) while 3rd-order RK shrinks by `3x`.",
          "Both errors stay constant because global error depends only on horizon $T$, not $\\Delta t$."
        ],
        correctIndex: 1,
        hint: "Substitute $\\Delta t / 2$ into $\\mathcal{O}(\\Delta t^1)$ versus $\\mathcal{O}(\\Delta t^3)$?",
        explanation: "A $p$-th order method accumulates $\\mathcal{O}(\\Delta t^p)$ global error over fixed horizon $T$. Halving $\\Delta t$ divides error by $2^1 = 2$ for Euler versus $2^3 = 8$ for 3rd-order RK, explaining why higher-order methods dominate smooth ODEs."
      }
    },
    {
      id: "step-2",
      title: "Adaptive Runge-Kutta Tolerance",
      body: "Step 1 cut fixed-grid drift only by paying for uniformly fine Euler steps everywhere. On screen right now, `16`-step Euler still has `0.335` error, while embedded **Bogacki-Shampine RK23** already tracks green closely (`RK Error = 0.017`, `36` NFE) with near-zero adjoint-versus-finite-difference mismatch. Yet its **Adaptive RK Tolerance** ceiling sits very loose at `0.080`.\n\nA reliability engineer warns that a loose `0.080` local error budget only looks safe while the oscillator stays gentle. If frequency $\\omega$ stiffens, a loose ceiling permits large drift.\n\nTighten the adaptive solver's error budget into a strict high-precision regime (well below `0.02`, keeping `RK Error < 0.05`) so the controller guarantees tight tracking even under sharper curvature.",
      tryPrompt: "Enforce a strict high-precision adaptive RK error budget (well below `0.02`) while keeping final RK error under `0.05`.",
      presetPatch: { view: "ode", eulerSteps: 16, rkTol: 0.08, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Adaptive Solvers",
          title: "Controlling Error Bounds Dynamically",
          body: "Step 1 showed that fixed-step grids force an awkward tradeoff: either waste compute everywhere or suffer drift on tight turns. An embedded **Bogacki-Shampine RK23** solver solves this without knowing the analytical answer by computing both a 3rd-order update $z_{n+1}$ and an embedded 2nd-order check $\\hat{z}_{n+1}$ from shared slopes.\n\nWhenever $\\|z_{n+1} - \\hat{z}_{n+1}\\| > \\text{tol}$, the solver rejects the step and shrinks it via $h_{\\text{new}} = 0.9\\, h\\, (\\text{tol}/\\text{err})^{1/3}$; on gentle arcs, $h$ grows up to its safety cap to save **NFE**. Next, enforce a strict tolerance guarantee on the live solver.",
          callout: "Embedded RK23 enforces $\\|z_{n+1} - \\hat{z}_{n+1}\\| \\le \\text{tol}$ automatically, concentrating NFE only where trajectory curvature spikes."
        }
      ],
      visibleControls: ["rkTol"],
      visibleLayers: ["ode"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just tightened the embedded RK23 error controller into a strict tolerance regime (`tol <= 0.015`, `RK Error < 0.05`). Because the controller checks $\\|z_{n+1} - \\hat{z}_{n+1}\\| \\le \\text{tol}$ at every step, even if oscillator stiffness $\\omega$ climbs, the solver automatically subdivides sharp bends instead of letting drift approach `0.08`.\n\nThe honest training tradeoff in Neural ODEs is **stiffness NFE blowup**: tight tolerances can force hundreds of evaluations per batch unless vector-field curvature or kinetic energy is regularized.",
      takeaway: "Tight adaptive tolerances guarantee local accuracy under stiff dynamics, trading higher NFE whenever vector-field curvature grows.",
      goal: {
        prompt: "Enforce a strict adaptive RK tolerance regime (nearly an order of magnitude tighter than `0.080`) with final RK error below `0.05`.",
        hint: "In $h_{\\text{new}} = 0.9\\, h\\, (\\text{tol}/\\|z_{n+1} - \\hat{z}_{n+1}\\|)^{1/3}$, how does tightening the tolerance ceiling affect the worst-case local error the solver will accept?",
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
        question: "On a stiff trajectory where RK23 is actively tolerance-limited (not hitting its max step cap), you tighten `tol` by a factor of `8x` (from `0.016` down to `0.002`). Using $h_{\\text{new}} \\propto (\\text{tol}/\\text{err})^{1/3}$ with 3rd-order local error $\\text{err} \\propto h^3$, how do typical step size $h$ and total NFE scale?",
        options: [
          "Step size $h$ halves (`0.5x`) and NFE roughly doubles (`2x`), because $8^{-1/3} = 1/2$.",
          "Step size $h$ shrinks by `8x` and NFE rises by `8x`, because tolerance scales linearly with $h$.",
          "NFE drops by `8x` because tighter tolerance rejects fewer steps.",
          "Step size $h$ shrinks by `64x` because the local error is quadratic in $h$."
        ],
        correctIndex: 0,
        hint: "If local truncation error scales as $h^3 \\approx \\text{tol}$, solve for the new step ratio $(h_{\\text{new}}/h_{\\text{old}})^3 = 1/8$?",
        explanation: "Because local error scales as $\\mathcal{O}(h^3)$ in the embedded pair, cutting `tol` by `8x` requires $h$ to shrink by only $8^{1/3} = 2\\times$, roughly doubling NFE rather than multiplying compute by `8x`."
      }
    },
    {
      id: "step-3",
      title: "Adjoint Memory and Augmented Crossing Flows",
      body: "Steps 1 and 2 focused on forward numerical solvers. Now inspect **Adjoint & ANODE** view. On the left, red BPTT activation memory climbs linearly to `36.3 MB` at $N = 64$ steps while Pontryagin's green continuous adjoint stays flat at `0.53 MB`. On the right, a `Standard (1D)` Neural ODE tries to swap two particles (blue `-1` targeting `+1`, orange `+1` targeting `-1`), yet both stall near zero with high endpoint MSE.\n\nA colleague claims this stall is purely an underfitting bug and that a larger `1D` neural network could swap `-1` and `+1` without changing state dimensionality.\n\nFalsify the need for impossible `1D` crossings by reaching a flow configuration where both trajectories swap cleanly and endpoint MSE drops below `0.05`.",
      tryPrompt: "Resolve the stalled particle swap in Adjoint & ANODE view so both trajectories reach their swapped targets with endpoint MSE below `0.05`.",
      presetPatch: { view: "adjoint", solverSteps: 64, augmented: false, coupling: 1.0 },
      bridgePages: [
        {
          id: "bridge-3-anode",
          kicker: "Memory and Topology",
          title: "Why Continuous Flows Need Extra Dimensions",
          body: "Training a deep Neural ODE via backpropagation through time (BPTT) caches all $N$ solver stages ($\\mathcal{O}(N)$ memory). Pontryagin's **continuous adjoint method** solves $\\dot{a}(t) = -a(t)^\\top \\frac{\\partial f}{\\partial z}$ backward from $t = T$ to $0$, holding memory flat at $\\mathcal{O}(1)$.\n\nSeparately, expressivity hits **Picard-Lindelof non-crossing**: because a smooth ODE has one unique solution through every $(z, t)$, its flow preserves ordering in `1D` ($z_1(0) < z_2(0) \\implies z_1(T) < z_2(T)$). **Augmented Neural ODEs (ANODE)** append an extra zero-initialized coordinate $\\tilde{z} = [z, a_{\\text{aug}}]$, turning an impossible `1D` swap into a smooth `2D` rotation.",
          callout: "Adjoints solve $\\mathcal{O}(N)$ activation memory; augmented dimensions break the `1D` homeomorphism barrier so paths can swap without crossing."
        }
      ],
      visibleControls: ["view", "solverSteps", "augmented", "coupling"],
      visibleLayers: ["adjoint"],
      focusHandles: ["adjoint-handle", "anode-handle"],
      whyExplanation: "You just resolved the topological barrier proved by Dupont et al. (2019). No matter how wide a `1D` network $f_\\theta$ is, Picard-Lindelof uniqueness forbids distinct paths from crossing at the same $(z, t)$, locking `1D` endpoints in order.\n\nAppending an auxiliary coordinate $a_{\\text{aug}}(0) = 0$ lifts blue and orange into opposite half-planes of `(x, a)` so they rotate smoothly past each other, dropping endpoint MSE to `0.000` while keeping $\\mathcal{O}(1)$ adjoint memory. The honest systems caveat is that backward adjoint reconstruction can drift on strongly dissipative or chaotic systems unless stabilized with binomial checkpointing.",
      takeaway: "Continuous adjoints give O(1) memory, while state augmentation resolves homeomorphic non-crossing barriers so ODE flows can untangle swapped targets.",
      goal: {
        prompt: "Resolve the stalled particle swap in Adjoint & ANODE view so both trajectories reach their swapped targets with endpoint MSE under `0.05`.",
        hint: "If Lipschitz ODE trajectories cannot cross in `1D` without merging forever, what geometric change lets blue (`-1 -> +1`) and orange (`+1 -> -1`) pass around each other?",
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
        question: "A continuous `1D` Neural ODE with Lipschitz velocity field $f_\\theta(z, t)$ starts two points at $z_1(0) = -1$ and $z_2(0) = +1$. Why is it mathematically impossible for $z_1(T) = +1$ and $z_2(T) = -1$ at terminal time $T$, even with a 10-billion-parameter MLP?",
        options: [
          "By the Intermediate Value Theorem, swapping $-1$ and $+1$ continuously requires $z_1(t^*) = z_2(t^*)$ at some time $t^* \\in (0, T)$, where Picard-Lindelof uniqueness forces both trajectories to become identical forever afterward.",
          "Because Pontryagin's adjoint equation zeroes out all gradients whenever $z < 0$.",
          "Because adaptive Runge-Kutta solvers cannot integrate across $z = 0$.",
          "Because a `1D` MLP cannot output negative velocities $f_\\theta(z, t) < 0$."
        ],
        correctIndex: 0,
        hint: "Apply the Intermediate Value Theorem to $g(t) = z_2(t) - z_1(t)$ when $g(0) = +2$ and $g(T) = -2$, then invoke ODE uniqueness at the root $g(t^*) = 0$?",
        explanation: "Since $g(t) = z_2(t) - z_1(t)$ is continuous with $g(0) = +2$ and $g(T) = -2$, there must exist $t^*$ with $z_1(t^*) = z_2(t^*)$. By Picard-Lindelof uniqueness, two solutions passing through the same $(z, t^*)$ coincide for all $t$, contradicting $z_1(T) \\neq z_2(T)$."
      }
    },
    {
      id: "step-4",
      title: "SINDy Noise and Sparsity Thresholding",
      body: "Steps 1 through 3 modeled dynamics with implicit neural vector fields. Now enter **SINDy Discovery** view, where seven candidate basis terms (`1, x, y, x^2, x*y, y^2, x^3`) compete to explain the measured oscillator equations (`5` genuine nonzero terms out of `14` total slots). Right now `SINDy Sensor Noise = 0.08` and tiny cutoff $\\lambda = 0.01$ fill all `14` slots with spurious blue bars (`Active Terms = 14`, `L2 Err = 0.820`).\n\nA colleague inspects this dense 14-term least-squares fit and claims that keeping every polynomial term always yields a more accurate physical model than zeroing out small weights.\n\nFalsify their dense-is-better claim by finding a sparse STLSQ regime that prunes noisy clutter down to at most `6` active terms.",
      tryPrompt: "Falsify the dense-model claim in SINDy Discovery view by finding a sparse thresholding regime that leaves at most `6` active terms.",
      presetPatch: { view: "sindy", sindyNoise: 0.08, sindyLambda: 0.01, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-4-sindy",
          kicker: "Black-Box vs Symbolic",
          title: "From Implicit Neural Flows to Sparse Equations",
          body: "Steps 1 through 3 kept dynamics locked inside black-box neural weights, offering flexibility without revealing an auditable governing law. **SINDy** flips that paradigm whenever engineers need compact symbolic equations they can verify and extrapolate.\n\nIt builds a library matrix $\\Theta(X)$ of seven candidate polynomials evaluated on trajectory snapshots and regresses against estimated derivatives $\\dot{X}$ via $\\min_\\Xi \\|\\Theta(X)\\Xi - \\dot{X}\\|_2^2 + \\lambda\\|\\Xi\\|_0$. **Sequential Thresholded Least Squares (STLSQ)** alternates OLS with hard zeroing below $\\lambda$, then refits solely on surviving columns to strip noise overfitting.",
          callout: "STLSQ alternates hard thresholding at $\\lambda$ with active-support OLS refits to distill noisy trajectories into sparse governing laws."
        }
      ],
      visibleControls: ["view", "sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sindy-handle"],
      whyExplanation: "You just falsified the dense-model claim using STLSQ. When measured derivatives $\\dot{X}$ contain sensor noise, ordinary least squares overfits random wiggles by assigning small nonzero weights to all `9` unused polynomial columns (corrupting even the true linear terms via column correlation).\n\nRaising the sparsity cutoff above the noise-induced clutter floor zeroes those bogus columns and refits unbiased OLS on the surviving support. The honest caveat is that raw finite differences amplify high-frequency noise by $1/\\Delta t$, so production pipelines use Savitzky-Golay smoothing or Weak-form SINDy.",
      takeaway: "Hard thresholding plus active-support refitting eliminates noise-driven library clutter that corrupts dense least-squares physics discovery.",
      goal: {
        prompt: "Falsify the dense-model claim in SINDy Discovery view by reaching a sparse STLSQ regime with at most `6` active terms.",
        hint: "In STLSQ, what happens to the `9` noise-induced false-positive bars once threshold $\\lambda$ rises above their spurious OLS magnitudes?",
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
        question: "Why does SINDy use STLSQ (hard thresholding plus unpenalized OLS refit on surviving columns) rather than plain $\\ell_1$ LASSO on correlated polynomial libraries like $x$ and $x^3$?",
        options: [
          "Pure $\\ell_1$ LASSO shrinks active physical coefficients toward zero and often retains small correlated false positives to compensate, whereas STLSQ's active-support OLS refit recovers unbiased physical weights.",
          "LASSO cannot be solved numerically on matrices with `7` columns.",
          "STLSQ automatically replaces polynomial basis functions with neural networks.",
          "LASSO always zeroes out the linear $x$ term before any quadratic or cubic terms."
        ],
        correctIndex: 0,
        hint: "How does an $\\ell_1$ penalty $\\lambda\\|\\Xi\\|_1$ bias the magnitude of large true weights compared to refitting ordinary least squares on only the surviving support?",
        explanation: "Because $\\ell_1$ penalizes every nonzero coefficient linearly, it biases true physical constants downward (forcing correlated bogus terms to soak up residual variance). STLSQ approximates $\\ell_0$ sparsity by thresholding and refitting unpenalized OLS solely on active columns."
      }
    },
    {
      id: "step-5",
      title: "Balancing Sparsity and Coefficient Accuracy",
      body: "Step 4 pruned noisy clutter by raising $\\lambda$, yet aggressive pruning triggers the opposite failure: deleting real physics. Right now `Sparsity Threshold` starts high (`0.36`, `Sensor Noise = 0.03`), wiping out the weak genuine cubic restoring term ($-0.20\\,x^3$ in the $x$-equation) down to `0`. Just `3` active terms survive, and coefficient `L2 Err` sits high at `0.385`.\n\nA student sees just `3` terms and insists that sparser is always better, or that lowering $\\lambda$ alone works equally well regardless of sensor noise.\n\nFalsify both claims by finding the true **parsimony recovery window** where all five real terms (including $-0.20\\,x^3$) survive without clutter and coefficient `L2 Err` falls below `0.15`.",
      tryPrompt: "Rescue the over-pruned model in SINDy Discovery view by finding the recovery window where genuine cubic stiffness returns and coefficient L2 error drops below `0.15`.",
      presetPatch: { view: "sindy", sindyNoise: 0.03, sindyLambda: 0.36, alpha: 0.25, omega: 1.4 },
      bridgePages: [
        {
          id: "bridge-5-parsimony",
          kicker: "Optimal Parsimony",
          title: "Avoiding Over-Pruning of Weak True Terms",
          body: "Step 4 showed how under-thresholding leaves spurious noise terms cluttering the equation. Yet real physical systems routinely pair large linear terms (`1.40`) with weaker nonlinear terms like the cubic stiffness $-0.20\\,x^3$ in our oscillator.\n\nExact support recovery requires an open separation window $\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{noise}}| < \\lambda < \\min_{i \\in S^*} |\\Xi_i^*| = 0.20$. If $\\lambda$ rises above `0.20`, STLSQ erases real physics and spikes `L2 Err`; if sensor noise inflates bogus weights near `0.20`, the window shuts completely.",
          callout: "Exact recovery exists only inside $\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{noise}}| < \\lambda < 0.20$ above noise yet strictly below the weakest true term."
        }
      ],
      visibleControls: ["sindyNoise", "sindyLambda"],
      visibleLayers: ["sindy"],
      focusHandles: ["sindy-handle"],
      whyExplanation: "You just found the exact support-recovery window of sparse system identification. Because the genuine cubic term has magnitude `0.20`, any threshold above `0.20` deletes real physics, while at `Sensor Noise = 0.03` correlated noise perturbs the weak cubic estimate enough to keep `L2 Err` above `0.29`.\n\nLowering sensor noise (`<= 0.02`) and placing $\\lambda$ strictly between the noise floor and `0.20` recovers all `5` true terms with `L2 Err < 0.01`. When ground truth is unknown in real experiments, engineers find this elbow via BIC, Pareto fronts, and Ensemble-SINDy.",
      takeaway: "Exact sparse discovery requires a clean signal-to-noise gap placing lambda above noise clutter yet strictly below the weakest real physical term.",
      goal: {
        prompt: "Locate the parsimony recovery window in SINDy Discovery view so the genuine cubic term survives cleanly and coefficient L2 error drops below `0.15`.",
        hint: "Look at $\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{noise}}| < \\lambda < 0.20$: what must be true of both $\\lambda$ and measurement noise for $-0.20\\,x^3$ to survive cleanly?",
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
        question: "Suppose heavy derivative noise inflates the largest spurious polynomial coefficient in $\\hat{\\Xi}^{\\text{OLS}}$ to `0.24`, while the weakest true physical coefficient in the system is `-0.20` (for $x^3$). Can *any* choice of STLSQ threshold $\\lambda$ achieve exact support recovery?",
        options: [
          "Yes: setting $\\lambda = 0.22$ keeps `-0.20` while deleting `0.24`.",
          "No: the recovery window $(0.24, 0.20)$ is empty, so any $\\lambda > 0.20$ deletes the real cubic term while any $\\lambda < 0.24$ retains spurious noise clutter unless noise is reduced first (e.g., via Weak-form SINDy).",
          "Yes: setting $\\lambda = 0.00$ guarantees zero L2 error regardless of derivative noise.",
          "No, because STLSQ can never recover negative coefficients like `-0.20`."
        ],
        correctIndex: 1,
        hint: "Check whether there exists any real number $\\lambda$ satisfying both $\\lambda > 0.24$ and $\\lambda < 0.20$ simultaneously?",
        explanation: "Exact support recovery requires $\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{noise}}| < \\lambda < \\min_{i \\in S^*} |\\Xi_i^*|$. When noise pushes a bogus term (`0.24`) above the weakest real term (`0.20`), no scalar $\\lambda$ separates them without denoising or Weak-form integral testing."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Explicit Euler Energy Artifact vs Real Physics",
      kicker: "Continuous Depth",
      question: "A ResNet-style explicit Euler rollout of a damped spring ($\\dot{z} = f(z)$ with damping $\\alpha > 0$) spirals slightly *outward* on coarse steps $\\Delta t$. A teammate concludes the physical spring must have negative damping. What is the mathematical flaw in their diagnosis?",
      options: [
        "ResNets use implicit midpoint steps, which always shrink energy too quickly.",
        "Explicit Euler marches along straight tangents, dropping the inward curvature term $\\frac{1}{2}\\Delta t^2 J_f f$ and injecting artificial outward $\\mathcal{O}(\\Delta t)$ global drift that disappears as $\\Delta t \\to 0$.",
        "Explicit Euler integrates backward from $T$ to $0$, reversing the sign of damping.",
        "Any polynomial nonlinearity like $-0.2 x^3$ forces exact solutions to spiral outward."
      ],
      correctIndex: 1,
      hint: "Compare the Taylor expansion $z(t + \\Delta t) = z(t) + \\Delta t f(z) + \\frac{1}{2}\\Delta t^2 J_f f + \\dots$ against where a straight tangent line lands outside a curved spiral?",
      explanation: "On a curved orbit, stepping straight along the tangent always overshoots outside the curve, injecting numerical energy when $\\Delta t$ is coarse. That outward spiral is a solver artifact, not negative physical damping."
    },
    {
      id: "quiz-2",
      title: "Adjoint O(1) Memory and Its Numerical Subtlety",
      kicker: "Adjoint Method",
      question: "Training a 128-step Neural ODE with Pontryagin's continuous adjoint drops activation memory from `72.3 MB` (BPTT) to `0.53 MB` ($\\mathcal{O}(1)$). What subtle numerical failure can still arise when using the continuous adjoint on strongly dissipative or chaotic dynamics?",
      options: [
        "The adjoint method requires storing all `128` forward checkpoints anyway.",
        "Re-integrating the forward state $z(t)$ backward from $z(T)$ reverses damping into exponential growth, amplifying tiny discretization errors and causing adjoint gradient drift unless stabilized via checkpointing.",
        "The adjoint ODE cannot compute gradients with respect to network parameters $\\theta$.",
        "The adjoint method forces forward integration to use fixed-step explicit Euler."
      ],
      correctIndex: 1,
      hint: "If a forward trajectory decays rapidly like $e^{-\\alpha t}$ toward rest, how do tiny rounding errors behave when you integrate $z(t)$ *backward* from $t = T$ to $0$?",
      explanation: "Because continuous adjoints reconstruct $z(t)$ backward from $z(T)$ rather than caching forward activations, forward contraction becomes backward exponential amplification on stiff or chaotic flows. Practical libraries use binomial checkpointing to keep memory $\\mathcal{O}(\\log N)$ with exact gradients."
    },
    {
      id: "quiz-3",
      title: "Homeomorphism Topology and ANODE",
      kicker: "Topology",
      question: "In `2D`, an unaugmented Neural ODE tries to turn a solid inner red disk surrounded by an outer blue ring inside-out (putting blue inside red). Why does this fail in `2D`, and what fixes it?",
      options: [
        "Because ODE flows are homeomorphisms preserving connectedness and Jordan-curve nesting in `2D`, so the inner disk cannot pass through the surrounding ring without crossing; appending a 3rd augmented dimension (`ANODE`) lets it lift out of the plane and swap smoothly.",
        "Because `2D` Neural ODEs cannot represent nonlinear vector fields.",
        "Because BPTT runs out of GPU memory whenever the state dimension is `2`.",
        "Because tightening adaptive RK tolerance below `0.001` allows trajectories to cross cleanly in `2D`."
      ],
      correctIndex: 0,
      hint: "Does a `2D` continuous non-crossing deformation allow an enclosed disk to escape a closed surrounding loop without lifting into a 3rd dimension?",
      explanation: "Just like swapping `-1` and `+1` in `1D`, pulling a disk through a surrounding closed loop in `2D` requires trajectories to intersect, violating Picard-Lindelof uniqueness. Adding a zero-initialized 3rd dimension (`ANODE`) lets the disk lift over the ring without crossing."
    },
    {
      id: "quiz-4",
      title: "Instantaneous Change of Variables in Probability Flows",
      kicker: "Continuous Normalizing Flows",
      question: "In a `d`-dimensional Continuous Normalizing Flow $\\dot{z} = f_\\theta(z, t)$, why does tracking log-density via $\\frac{\\partial \\ln p_t(z(t))}{\\partial t} = -\\operatorname{Tr}(\\partial f_\\theta / \\partial z)$ scale far better with dimension $d$ than discrete normalizing flows?",
      options: [
        "Because continuous flows assume probability density never changes over time.",
        "Because the trace of a matrix always equals its determinant in high dimensions.",
        "Because evaluating the trace (divergence $\\nabla \\cdot f_\\theta$) via Hutchinson's stochastic estimator costs $\\mathcal{O}(d)$ (one vector-Jacobian product) instead of $\\mathcal{O}(d^3)$ for an unconstrained Jacobian determinant.",
        "Because continuous normalizing flows restrict $f_\\theta$ to be a diagonal linear matrix."
      ],
      correctIndex: 2,
      hint: "Compare the computational cost of an unconstrained $d \\times d$ matrix determinant versus a matrix trace $\\operatorname{Tr}(J) = \\mathbb{E}_\\epsilon[\\epsilon^\\top J \\epsilon]$?",
      explanation: "Discrete flows must restrict architectures (e.g., triangular coupling layers) to avoid $\\mathcal{O}(d^3)$ determinants, whereas continuous-time ODEs replace log-determinants with the trace $\\nabla \\cdot f$, estimable in $\\mathcal{O}(d)$ via Hutchinson's estimator for unrestricted architectures."
    },
    {
      id: "quiz-5",
      title: "Derivative Noise Amplification in Classical SINDy",
      kicker: "Symbolic Discovery",
      question: "A lab collects position data $x(t_k)$ every $\\Delta t = 0.001\\text{ s}$ with tiny sensor noise $\\sigma = 10^{-3}$, and estimates velocities via finite differences $(x_{k+1} - x_k)/\\Delta t$ before running SINDy. Why does STLSQ suddenly fail completely?",
      options: [
        "Finite differences divide sensor noise by $\\Delta t = 10^{-3}$, amplifying velocity noise by $1/\\Delta t = 1000\\times$ (to $\\mathcal{O}(1)$) and collapsing the STLSQ signal-to-noise recovery window unless smoothed or cast in Weak-form SINDy.",
        "Sampling faster (`dt = 0.001 s`) shrinks the polynomial library $\\Theta(X)$ to zero columns.",
        "SINDy requires explicit Euler integration rather than trajectory measurements.",
        "Finite differences eliminate all cubic $x^3$ terms from the true physics."
      ],
      correctIndex: 0,
      hint: "Compute the standard deviation of $( (x_{k+1} + \\eta_{k+1}) - (x_k + \\eta_k) ) / \\Delta t$ when $\\sigma(\\eta) = 10^{-3}$ and $\\Delta t = 10^{-3}$?",
      explanation: "Dividing independent noise of scale $10^{-3}$ by $\\Delta t = 10^{-3}$ yields derivative noise of scale $\\sqrt{2} \\approx 1.4$, completely drowning out true coefficients like `-0.20`. Weak-form SINDy avoids this by moving derivatives onto smooth test functions via integration by parts."
    },
    {
      id: "quiz-6",
      title: "Diagnosing Stiffness NFE Blowup in Neural ODEs",
      kicker: "Numerical Solvers",
      question: "During training of a Neural ODE with an adaptive RK solver at fixed `tol = 1e-4`, loss improves nicely for 50 epochs, then training suddenly slows down by `20x` per batch even though batch size and `tol` never changed. What happened, and how do you fix it?",
      options: [
        "The adjoint method switched automatically from $\\mathcal{O}(1)$ memory back to $\\mathcal{O}(N)$ BPTT.",
        "Adaptive tolerances stop working after 50 epochs of gradient descent.",
        "Explicit Euler replaced RK23 mid-training and increased truncation error.",
        "Gradient descent drove weights toward a stiff, sharply curved vector field, forcing the adaptive controller to take tiny steps (NFE blowup); regularizing kinetic energy $\\int \\|f\\|^2\\,dt$ or Jacobian norm $\\|\\nabla_z f\\|_F^2$ restores smooth, low-NFE flows."
      ],
      correctIndex: 3,
      hint: "If `tol` is fixed and the adaptive step controller suddenly multiplies NFE by `20x`, what must have happened to the curvature/stiffness of the learned vector field $f_\\theta$?",
      explanation: "Unregularized Neural ODEs often learn twisted, stiff trajectories with large $\\|\\nabla_z f\\|$ that force adaptive solvers to shrink $h$ dramatically to meet `tol`. Penalizing kinetic energy $\\int \\|f\\|^2\\,dt$ and Jacobian Frobenius norm keeps trajectories straight and NFE small."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "From Discrete Residual Blocks to Continuous-Depth ODEs",
      category: "theory",
      markdown: "Chen et al. (2018) observed that a deep ResNet block $z_{k+1} = z_k + f(z_k, \\theta_k)$ is an explicit forward Euler step with $\\Delta t = 1$. Parameterizing a continuous velocity field $f(z(t), t, \\theta)$ defines hidden representations via the exact integral $z(T) = z(0) + \\int_0^T f(z(t), t, \\theta)\\,dt$. Decoupling model parameterization from solver discretization lets practitioners adjust the accuracy-speed Pareto frontier at test time (e.g., tighter tolerance at deployment, looser during quick search) and ingest irregularly sampled physical sensor timestamps natively without imputation.",
      formula: "\\frac{dz(t)}{dt} = f(z(t), t, \\theta), \\qquad z(T) = z(0) + \\int_0^T f(z(t), t, \\theta)\\,dt",
      citations: ["chen2018neuralode"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Embedded Bogacki-Shampine RK23 Error Control",
      category: "systems",
      markdown: "The Bogacki-Shampine (RK23) method uses four stages with the **First Same As Last (FSAL)** property (reusing the accepted step's final slope $k_4$ as the next step's $k_1$, costing only `3` new function evaluations per accepted step) to construct a 3rd-order advance $z_{n+1}$ alongside a 2nd-order embedded check $\\hat{z}_{n+1}$. The proportional controller updates step size via $h_{\\text{new}} = 0.9\\, h\\, (\\text{tol}/\\|z_{n+1} - \\hat{z}_{n+1}\\|)^{1/3}$; for strongly stiff physics where explicit stability regions force tiny $h$, implicit BDF or Rosenbrock solvers replace explicit RK pairs.",
      formula: "h_{\\text{new}} = 0.9\\, h \\left(\\frac{\\text{tol} \\cdot (\\|z_{n+1}\\| + 1)}{\\|z_{n+1} - \\hat{z}_{n+1}\\|}\\right)^{1/3}",
      citations: ["hairer2006", "chen2018neuralode"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Pontryagin Continuous Adjoint and Augmented Neural ODEs",
      category: "theory",
      markdown: "Defining adjoint sensitivity $a(t) = \\partial \\mathcal{L} / \\partial z(t)$, differentiating the Lagrangian $\\mathcal{L}(z(T)) - \\int_0^T a(t)^\\top(\\dot{z} - f(z,t,\\theta))\\,dt$ by parts proves that $a(t)$ solves the backward linear ODE $\\dot{a}(t) = -a(t)^\\top \\frac{\\partial f}{\\partial z}$, while parameter gradients accumulate via $\\frac{\\partial \\mathcal{L}}{\\partial \\theta} = -\\int_T^0 a(t)^\\top \\frac{\\partial f}{\\partial \\theta}\\,dt$ in $\\mathcal{O}(1)$ memory using reverse-mode vector-Jacobian products. Separately, Dupont et al. (2019) proved standard ODE flows are homeomorphisms and lifted state space via $a_{\\text{aug}}(0) = 0$ to resolve crossing barriers.",
      formula: "\\frac{da(t)}{dt} = -a(t)^\\top \\frac{\\partial f}{\\partial z}, \\qquad \\frac{d}{dt}\\begin{bmatrix} z(t) \\\\ a_{\\text{aug}}(t) \\end{bmatrix} = f\\!\\left(\\begin{bmatrix} z(t) \\\\ a_{\\text{aug}}(t) \\end{bmatrix}, t, \\theta\\right)",
      citations: ["chen2018neuralode", "dupont2019anode"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Instantaneous Change of Variables and Probability Flows",
      category: "architecture",
      markdown: "For continuous normalizing flows and probability flow ODEs, tracking how probability density $p_t(z_t)$ evolves along $\\dot{z} = f(z, t)$ avoids $\\mathcal{O}(d^3)$ Jacobian determinants: applying Liouville's continuity equation $\\partial_t p + \\nabla \\cdot (p f) = 0$ yields the **instantaneous change of variables** $\\frac{d}{dt}\\ln p_t(z(t)) = -\\nabla \\cdot f(z(t), t)$. Estimating the trace via Hutchinson's identity $\\operatorname{Tr}(J) = \\mathbb{E}_{\\epsilon \\sim \\mathcal{N}(0,I)}[\\epsilon^\\top J \\epsilon]$ requires only a single reverse-mode vector-Jacobian product ($\\mathcal{O}(d)$), unifying Neural ODEs with score-based diffusion and flow matching.",
      formula: "\\frac{\\partial \\ln p_t(z(t))}{\\partial t} = -\\operatorname{Tr}\\!\\left(\\frac{\\partial f}{\\partial z(t)}\\right) = -\\nabla \\cdot f(z(t), t)",
      citations: ["chen2018neuralode", "song2021", "lipman2023"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Sparse Identification of Nonlinear Dynamics (SINDy)",
      category: "architecture",
      markdown: "Brunton, Proctor, and Kutz (2016) exploited the physical observation that governing laws across mechanics, fluids, and biology are sparse inside broad candidate function libraries $\\Theta(X)$. Casting symbolic discovery as sparse linear regression $\\dot{X} \\approx \\Theta(X)\\Xi$ avoids combinatorial search while recovering interpretable equations that extrapolate cleanly outside training trajectories. Key structural caveats include library completeness (if the true physical nonlinearity is absent from $\\Theta(X)$, SINDy approximates it poorly with dense polynomials) and trajectory excitation (data stuck at an equilibrium cannot separate correlated basis columns).",
      formula: "\\dot{X} = \\Theta(X)\\,\\Xi, \\qquad \\Theta(X) = \\begin{bmatrix} 1 & X & X^{P_2} & X^{P_3} & \\cdots \\end{bmatrix}",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Local vs Global Truncation Error in Explicit Euler",
      category: "theory",
      markdown: "Expanding the exact flow in a Taylor series gives $z(t + \\Delta t) = z(t) + \\Delta t\\, f(z(t)) + \\frac{1}{2}\\Delta t^2\\, J_f f + \\mathcal{O}(\\Delta t^3)$. Explicit Euler drops the quadratic curvature term, incurring $\\mathcal{O}(\\Delta t^2)$ local error per step. Over fixed horizon $T = N\\Delta t$, Gronwall's inequality bounds cumulative global drift by $C\\,\\Delta t\\,(e^{LT} - 1) = \\mathcal{O}(\\Delta t)$, where $L$ is the Lipschitz constant of $f$. For linear oscillatory modes $\\dot{z} = i\\omega z$, explicit Euler has amplification factor $|1 + i\\omega\\Delta t| = \\sqrt{1 + (\\omega\\Delta t)^2} > 1$, proving it injects artificial outward energy for every $\\Delta t > 0$.",
      formula: "\\|z_{\\text{Euler}}(T) - z_{\\text{exact}}(T)\\| \\le C\\,\\Delta t \\left(e^{LT} - 1\\right), \\qquad |1 + i\\omega\\Delta t| = \\sqrt{1 + (\\omega\\Delta t)^2} > 1",
      citations: ["hairer2006"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why NFE Spikes During Neural ODE Training (Stiffness)",
      category: "systems",
      markdown: "A classic practical hazard when training Neural ODEs with adaptive solvers is **NFE blowup**: as gradient descent increases neural weights $\\theta$, the vector field develops stiff eigenvalues and sharp curvature, causing the adaptive controller to slash step sizes exponentially per batch even at fixed tolerance. Regularizing trajectory kinetic energy $\\int \\|f(z, t)\\|^2\\,dt$ and Jacobian Frobenius norm $\\|\\nabla_z f\\|_F^2$ (as in RNODE and optimal-transport flow matching) steers training toward straight, low-curvature flows that solve in `5` to `10` NFE.",
      formula: "\\mathcal{R}_{\\text{kinetic}} = \\int_0^T \\|f(z(t), t, \\theta)\\|_2^2\\,dt + \\gamma \\int_0^T \\|\\nabla_z f(z(t), t, \\theta)\\|_F^2\\,dt",
      citations: ["chen2018neuralode", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Adjoint vs Finite-Difference Gradient Parity and Reversibility Drift",
      category: "systems",
      markdown: "Comparing backward continuous adjoint sensitivity $a(0)$ against central finite differences $\\frac{\\mathcal{L}(z_0 + \\epsilon e_i) - \\mathcal{L}(z_0 - \\epsilon e_i)}{2\\epsilon}$ verifies gradient correctness to machine precision on smooth horizons. Yet a crucial numerical subtlety arises on dissipative or chaotic flows: integrating $z(t)$ backward from $z(T)$ reverses forward contraction into backward exponential error growth, causing **adjoint gradient drift** (differentiate-then-discretize differs from discretize-then-differentiate). Libraries like `diffrax` and `torchdiffeq` resolve this via **binomial checkpointing** (revolving checkpoints), achieving exact discrete gradients in $\\mathcal{O}(\\log N)$ memory.",
      formula: "\\frac{\\partial \\mathcal{L}}{\\partial z_0} = a(0) \\approx \\frac{\\mathcal{L}(z_0 + \\epsilon e_i) - \\mathcal{L}(z_0 - \\epsilon e_i)}{2\\epsilon}",
      citations: ["chen2018neuralode", "giles2000"]
    },
    {
      id: "dd-bridge-3-anode",
      slideId: "bridge-3-anode",
      title: "Picard-Lindelof Uniqueness and Diffeomorphic Flows",
      category: "theory",
      markdown: "By the **Picard-Lindelof theorem**, if $f(z, t)$ is Lipschitz continuous in $z$ and continuous in $t$, the initial value problem $\\dot{z} = f(z, t)$ admits a unique solution through every state-time pair. Because trajectories cannot merge or split in finite time, the time-$T$ flow $\\Phi_T: z(0) \\mapsto z(T)$ is an orientation-preserving **diffeomorphism** preserving connectedness, knots, and nesting. In `1D`, every orientation-preserving diffeomorphism is strictly increasing ($\\Phi_T'(z) > 0$), proving that no `1D` Neural ODE can ever represent the reflection $g(-1) = +1$, $g(+1) = -1$.",
      formula: "z_1(0) < z_2(0) \\implies \\Phi_T(z_1(0)) < \\Phi_T(z_2(0)) \\quad \\forall\\, T \\in \\mathbb{R} \\text{ in } 1\\text{D}",
      citations: ["dupont2019anode"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "How Augmented Dimensions Simplify Flow Transport",
      category: "architecture",
      markdown: "Appending a single zero-initialized coordinate $a_{\\text{aug}}(0) = 0$ lifts the `1D` reflection task into the `2D` plane $(x, a_{\\text{aug}})$, where the simple linear rotation $\\dot{x} = -\\pi a_{\\text{aug}}$, $\\dot{a}_{\\text{aug}} = \\pi x$ swaps $(-1, 0)$ and $(+1, 0)$ smoothly along opposite semicircles in unit time $T = 1$. Beyond resolving impossible crossings, Dupont et al. (2019) showed that even on topologically representable tasks, augmented dimensions yield much simpler, straighter velocity fields that converge faster and cut adaptive solver NFE by `2x` to `5x`.",
      formula: "\\frac{d}{dt}\\begin{bmatrix} x \\\\ a_{\\text{aug}} \\end{bmatrix} = \\begin{bmatrix} 0 & -\\omega \\\\ \\omega & 0 \\end{bmatrix}\\begin{bmatrix} x \\\\ a_{\\text{aug}} \\end{bmatrix} \\implies x(T) = x(0)\\cos(\\omega T)",
      citations: ["dupont2019anode", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4-sindy",
      slideId: "bridge-4-sindy",
      title: "Derivative Estimation Noise Amplification in SINDy",
      category: "systems",
      markdown: "Unlike Neural ODEs (which integrate forward and match noisy positions $X$ directly), classical SINDy regresses against time derivatives $\\dot{X}$. Naive finite differences $(x_{k+1} - x_k)/\\Delta t$ amplify high-frequency measurement noise by $\\sqrt{2}/\\Delta t$, rapidly corrupting the normal equations $\\Theta^\\top \\Theta \\Xi = \\Theta^\\top \\dot{X}$. Practical deployments replace raw finite differences with Savitzky-Golay polynomial filtering, total-variation regularized differentiation, or **Weak-form SINDy**, which multiplies by compactly supported smooth test functions $\\phi(t)$ and integrates by parts to move all derivatives off noisy data.",
      formula: "\\int_{t_a}^{t_b} \\phi(t)\\,\\dot{x}(t)\\,dt = -\\int_{t_a}^{t_b} \\dot{\\phi}(t)\\,x(t)\\,dt = \\int_{t_a}^{t_b} \\phi(t)\\,\\Theta(x(t))\\Xi\\,dt",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Why STLSQ Outperforms Plain L1 (LASSO) on Physics Libraries",
      category: "theory",
      markdown: "Polynomial library columns (such as $x$ and $x^3$, or $1$ and $x^2$) are strongly collinear along bounded orbits, creating ill-conditioned Gram matrices $\\Theta^\\top \\Theta$ that violate the restricted isometry conditions of $\\ell_1$ compressed sensing. Pure $\\ell_1$ LASSO shrinks active physical constants toward zero and retains small correlated false positives to compensate. STLSQ instead targets non-convex $\\ell_0$ sparsity directly by alternating hard thresholding at $\\lambda$ with unpenalized OLS refits on the active support $S_k$, converging in under `10` iterations to unbiased weights.",
      formula: "\\Xi^{(k+1)}_{S_k} = \\arg\\min_{\\Xi_{S_k}} \\|\\Theta_{S_k}\\Xi_{S_k} - \\dot{X}\\|_2^2, \\qquad S_k = \\{i : |\\Xi_i^{(k)}| \\ge \\lambda\\}",
      citations: ["brunton2016sindy", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-5-parsimony",
      slideId: "bridge-5-parsimony",
      title: "Pareto Front of Complexity vs Residual Error (AIC/BIC)",
      category: "theory",
      markdown: "In real scientific discovery where ground-truth coefficients $\\Xi_{\\text{true}}$ are unknown, engineers sweep $\\lambda$ logarithmically and plot trajectory rollout error against active term count $\\|\\Xi\\|_0$. The true governing law typically sits at the sharp **Pareto elbow** selected automatically by AIC or BIC: pruning below that elbow drops a genuine physical term (like $-0.20\\,x^3$) and spikes residual error sharply, whereas keeping extra terms past the elbow barely lowers training residual while degrading out-of-sample extrapolation.",
      formula: "\\text{BIC}(\\lambda) = n \\ln\\!\\left(\\frac{\\|\\Theta\\Xi_\\lambda - \\dot{X}\\|_2^2}{n}\\right) + \\|\\Xi_\\lambda\\|_0 \\ln n",
      citations: ["brunton2016sindy"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Signal-to-Noise Threshold Condition for Exact Support Recovery",
      category: "systems",
      markdown: "Exact support recovery in STLSQ requires a strictly positive gap between the largest spurious OLS coefficient induced by measurement noise, $\\max_{j \\notin S^*} |\\hat{\\Xi}_j^{\\text{noise}}|$, and the smallest true active coefficient, $\\min_{i \\in S^*} |\\Xi_i^*| = 0.20$. Once sensor noise pushes bogus column estimates above `0.20` (or pulls the weak cubic estimate downward), the recovery window closes completely so no single $\\lambda$ succeeds. **Ensemble-SINDy** (bootstrapping library rows/columns and thresholding inclusion probabilities) plus Weak-form integration dramatically widens this window on noisy real hardware.",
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
