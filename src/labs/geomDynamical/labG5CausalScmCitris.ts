import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeCausalScmAndCitris } from "../../sim/dynamicalCausalSeqCore";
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

export interface LabG5Sim {
  view: "scm" | "citris";
  causalBeta: number;
  confounderStrength: number;
  doX: number;
  mixAngle: number;
  interventionRate: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "scm",
  causalBeta: -0.6,
  confounderStrength: 1.1,
  doX: 1.0,
  mixAngle: 0.65,
  interventionRate: 0.0
};

function buildParamsKey(p: Omit<LabG5Sim, "lastParamsKey">): string {
  return [
    p.view,
    p.causalBeta.toFixed(2),
    p.confounderStrength.toFixed(2),
    p.doX.toFixed(2),
    p.mixAngle.toFixed(2),
    p.interventionRate.toFixed(2)
  ].join("|");
}

function toSimParams(params: LabParams): LabG5Sim {
  const viewRaw = String(params.view ?? "scm");
  const view: "scm" | "citris" = viewRaw === "citris" ? "citris" : "scm";
  const causalBeta = clamp(Number(params.causalBeta ?? -0.6), -1.2, 1.2);
  const confounderStrength = clamp(Number(params.confounderStrength ?? 1.1), 0.0, 1.8);
  const doX = clamp(Number(params.doX ?? 1.0), -1.5, 1.5);
  const mixAngle = clamp(Number(params.mixAngle ?? 0.65), 0.1, 1.4);
  const interventionRate = clamp(Number(params.interventionRate ?? 0.0), 0.0, 0.8);
  const core = { view, causalBeta, confounderStrength, doX, mixAngle, interventionRate };
  return { ...core, lastParamsKey: buildParamsKey(core) };
}

function syncSimWithParams(sim: LabG5Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabG5Inspector: React.FC<LabInspectorProps<LabG5Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "scm", label: "SCM Confounding" },
        { key: "citris", label: "CITRIS Temporal" }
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
    p.view === "scm" &&
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Causal Effect β: ${p.causalBeta.toFixed(2)}`
        ),
        React.createElement("input", {
          type: "range",
          min: -1.2,
          max: 1.2,
          step: 0.1,
          value: p.causalBeta,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("causalBeta", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view === "scm" &&
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Confounder Strength c: ${p.confounderStrength.toFixed(2)}`
        ),
        React.createElement("input", {
          type: "range",
          min: 0.0,
          max: 1.8,
          step: 0.1,
          value: p.confounderStrength,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("confounderStrength", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view === "scm" &&
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Intervention do(X = x): ${p.doX.toFixed(2)}`
        ),
        React.createElement("input", {
          type: "range",
          min: -1.5,
          max: 1.5,
          step: 0.1,
          value: p.doX,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("doX", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view === "citris" &&
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Intervention Rate: ${p.interventionRate.toFixed(2)}`
        ),
        React.createElement("input", {
          type: "range",
          min: 0.0,
          max: 0.8,
          step: 0.05,
          value: p.interventionRate,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("interventionRate", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
    p.view === "citris" &&
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Observation Mix Angle: ${p.mixAngle.toFixed(2)} rad`
        ),
        React.createElement("input", {
          type: "range",
          min: 0.1,
          max: 1.4,
          step: 0.05,
          value: p.mixAngle,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("mixAngle", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      )
  );
};

export const labG5CausalScmCitris: LabDefinition<LabG5Sim> = {
  slug: "causal-scm-interventions-citris",
  code: "G.5",
  pillarId: "geom_dynamical",
  title: "Structural Causal Models, do-Interventions & CITRIS",
  shortTitle: "Causal SCMs & CITRIS",
  subtitle:
    "Observational confounding versus Pearl's do-operator, Simpson sign reversal, and CITRIS temporal causal identifiability.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "causal-dag",
  controlsSummary:
    "Switch between confounded SCM and CITRIS views; adjust causal effect, confounder strength, intervention probe, and temporal intervention rate.",
  landmarkPapers: ["lippe2022citris", "bishop2006prml", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabG5Sim => toSimParams(params),
  resetSim: (sim: LabG5Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "simpson-flip",
      label: "Simpson Sign Reversal",
      description: "Confounder Z induces positive observational correlation while true causal effect is negative.",
      params: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "unconfounded",
      label: "Unconfounded Direct",
      description: "Zero confounding strength makes observational slope match true causal effect identically.",
      params: { view: "scm", causalBeta: -0.6, confounderStrength: 0.0, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "citris-low-int",
      label: "CITRIS Unidentifiable",
      description: "Zero temporal interventions leave mixed sensor observations entangled with 50/50 factor ambiguity.",
      params: { view: "citris", interventionRate: 0.0, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    },
    {
      id: "citris-disentangled",
      label: "CITRIS Disentangled",
      description: "Frequent interventions identify independent temporal causal blocks and diagonalize assignments.",
      params: { view: "citris", interventionRate: 0.6, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "SCM Confounding", value: "scm" },
        { label: "CITRIS Temporal", value: "citris" }
      ]
    },
    {
      kind: "slider",
      key: "causalBeta",
      label: "Causal Effect β",
      min: -1.2,
      max: 1.2,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "scm") === "scm"
    },
    {
      kind: "slider",
      key: "confounderStrength",
      label: "Confounder Strength c",
      min: 0.0,
      max: 1.8,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "scm") === "scm"
    },
    {
      kind: "slider",
      key: "doX",
      label: "Intervention do(X = x)",
      min: -1.5,
      max: 1.5,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "scm") === "scm"
    },
    {
      kind: "slider",
      key: "interventionRate",
      label: "Intervention Rate",
      min: 0.0,
      max: 0.8,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "scm") === "citris"
    },
    {
      kind: "slider",
      key: "mixAngle",
      label: "Observation Mix Angle",
      min: 0.1,
      max: 1.4,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "scm") === "citris"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Correlation vs Causation",
      title: "Observational Confounding in Causal Graphs",
      body: "Suppose robot fleet logs show cooling fan speed $X$ rising alongside hotter motor temperature $Y$, even though the fan cools the motor ($\\beta = -0.60$). A **Structural Causal Model (SCM)** captures data generation with directed equations plus noise: $X = cZ + \\epsilon_X$ and $Y = \\beta X + cZ + \\epsilon_Y$. Here $Z$ is an unobserved **confounder** (an ambient heatwave) driving both fan and motor heat. On screen, the blue passive scatter tilts upward while orange interventions slope downward at `-0.60`; the right **directed acyclic graph (DAG)** draws $Z \\to X$, $Z \\to Y$, and $X \\to Y$ above slope bars.",
      callout: "Passive correlation mixes direct physics with hidden common causes; interventions isolate causality.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Simpson's Paradox",
      title: "Sign Reversal from Confounder Bias",
      body: "The fork motif $X \\leftarrow Z \\to Y$ (analyzed via conditional independence in [Lab M.5](#lab=graphical-models-dsep-belief-prop)) creates a **backdoor path** linking fan speed and motor heat through the hidden heatwave. In passive logs, high fan speeds disproportionately occur on hot days, adding positive backdoor bias $+c^2/(c^2 + \\sigma_X^2)$, where $\\sigma_X = 0.6$ is the fan's independent noise standard deviation. When confounder strength $c$ grows large (`1.4` here), that positive bias overwhelms negative $\\beta = -0.60$ and causes **Simpson's sign reversal**. The blue `Obs Slope` flips to `+0.24` while orange `Do Slope` stays true at `-0.60`.",
      callout: "Strong hidden confounding can invert the sign of an observed trend relative to true causality.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.4, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-3",
      kicker: "Pearl's do-Operator",
      title: "Graph Mutilation and Interventional Distributions",
      body: "Look at the purple vertical probe line crossing two hollow rings on the scatter plot. The blue ring marks **passive conditioning** $E[Y \\mid X = x]$, the average heat when watching the thermostat naturally pick fan speed $x$ (carrying hidden heatwave clues). The orange ring marks **active intervention** $E[Y \\mid do(X = x)]$, the average heat when overriding the thermostat to force fan speed to $x$. Mathematically, Pearl's operator performs **graph mutilation**, severing all incoming arrows into $X$ (deleting $Z \\to X$) so backdoor bias vanishes and orange predictions recover $\\beta x$.",
      callout: "Intervening with do(X) severs incoming arrows into X and blocks the backdoor confounding path.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Latent Temporal Factors",
      title: "CITRIS Causal Blocks from Interventions",
      body: "Sensor streams mix hidden physical states $(z_1, z_2)$ (motor spin, slider position) into rotated readings $(x_1, x_2)$. Any **orthogonal rotation** fits passive correlations equally well, echoing [Lab M.6](#lab=em-variational-inference-ppca) and leaving assignment cells at `0.50`. **Innovation (prediction-error) variance** measures the unpredictable step-to-step change $z_t - \\hat{z}_t$ unexplained by past state $z_{t-1}$. Sparse targeted interventions shift only their targeted factor's innovation variance, letting **CITRIS (Causal Identifiability through Interventions)** diagonalize the matrix.",
      callout: "Occasional targeted interventions break rotational ambiguity and separate mixed latent factors.",
      presetPatch: { view: "citris", interventionRate: 0.5, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    },
    {
      id: "intro-5",
      kicker: "World Models",
      title: "Causal Representations for Reliable Planning",
      body: "When an agent plans from entangled pixels, changing one actuator fools the model into predicting spurious shifts across unrelated objects. A diagonalized CITRIS assignment matrix (green `Identifiability` bar at `0.89`, low `Entanglement` equal to $1 - \\text{Identifiability}$) confirms each latent block tracks one real physical factor. When the agent acts, only that targeted factor and its true causal descendants update while independent factors remain invariant. Identifiable temporal factors anchor reliable counterfactual rollouts and video world models explored in [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals).",
      callout: "Disentangled causal factors keep world-model predictions stable under novel agent actions.",
      presetPatch: { view: "citris", interventionRate: 0.6, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Eliminating Confounding Bias",
      body: "Passive motor logs distort physical reality whenever hidden heatwave $Z$ drives both fan speed $X$ and temperature $Y$. On the left scatter, blue passive samples tilt upward (`+0.17`) even though the orange true effect is negative (`-0.60`), while the right DAG highlights active orange arrows $Z \\to X$ and $Z \\to Y$. Before trusting observational regression for control, test what happens when the hidden common cause weakens. Lower **Confounder Strength** $c$ to `0.25` or below and watch the blue `Obs` line and bar align closely with orange `Do`.",
      tryPrompt: "Lower Confounder Strength c to 0.25 or below so observational and interventional slopes align.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 },
      visibleControls: ["confounderStrength", "causalBeta", "doX"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "Because $X$ and $Y$ share the same parent $Z$ in the linear SCM, ordinary regression conflates the direct arrow $X \\to Y$ with the indirect fork $X \\leftarrow Z \\to Y$. Shrinking $c$ dries up the additive bias term $c^2/(c^2 + \\sigma_X^2)$ while leaving $\\beta$ untouched, uniting both regression slopes.",
      takeaway: "Without backdoor confounding, passive observational regression agrees with active do-interventions.",
      goal: {
        prompt: "Lower Confounder Strength c to 0.25 or below in SCM view.",
        check: (sim: LabG5Sim) => sim.view === "scm" && sim.confounderStrength <= 0.25,
        progressText: (sim: LabG5Sim) => `confounder c = ${sim.confounderStrength.toFixed(2)} (target <= 0.25)`
      },
      formalization: {
        label: "Observational vs Interventional Slope",
        formula: "\\text{ObsSlope} = \\beta + \\frac{c^2}{c^2 + \\sigma_x^2}, \\quad \\text{DoSlope} = \\beta",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does an unobserved confounder $Z$ distort the observational regression slope between $X$ and $Y$?",
        options: [
          "It adds zero-mean sensor noise that zeroes out all correlations",
          "It opens a backdoor path X <- Z -> Y that blends confounding with causation",
          "It converts linear structural equations into nonlinear polynomials",
          "It prevents interventions from changing variable X"
        ],
        correctIndex: 1,
        explanation: "Confounder $Z$ creates a common-cause backdoor path that adds spurious association onto the direct causal effect."
      }
    },
    {
      id: "step-2",
      title: "Inducing Simpson's Sign Reversal",
      body: "In Step 1, removing the confounder brought both slopes together; now trigger the opposite failure mode. We start cleanly unconfounded at $c = 0.00$ with muted dashed arrows from $Z$ and true causal effect $\\beta = -0.50$, so both blue and orange slopes agree at `-0.50`. Raise **Confounder Strength** $c$ to `1.1` or higher to inject strong ambient heatwave confounding. Watch passive logs flip blue `Obs Slope` from negative to positive (`+0.27`) while orange `Do Slope` stays anchored at `-0.50`, reproducing **Simpson's sign reversal**.",
      tryPrompt: "Raise Confounder Strength c to 1.1 or higher to flip the observational slope sign.",
      presetPatch: { view: "scm", causalBeta: -0.5, confounderStrength: 0.0, doX: 1.0, interventionRate: 0.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Backdoor Paths",
          title: "When Association Inverts Causation",
          body: "In real fleet logs, a cooling controller or safety brake activates hardest under extreme load. Because extreme load hurts outcomes far more than the fix helps, passive records select hard days whenever the fix is on. Quantitatively, that adds positive bias $+c^2/(c^2 + \\sigma_X^2)$ onto negative $\\beta$ along the backdoor fork $X \\leftarrow Z \\to Y$. Once that bias exceeds $|\\beta|$, helpful fixes look harmful in naive correlations even when direct causal physics helps every time.",
          callout: "Observe the blue observational slope invert sign relative to the orange causal slope."
        }
      ],
      visibleControls: ["confounderStrength", "causalBeta"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "Increasing $c$ pumps up both shared variance from $Z$ into $X$ and direct heating from $Z$ into $Y$. Past the tipping point where $c^2/(c^2 + \\sigma_X^2)$ outweighs $0.50$, naive regression treats high fan speed as a proxy for heatwaves and predicts the exact wrong sign compared to intervening.",
      takeaway: "Simpson's paradox proves that strong confounding can make helpful interventions look harmful in passive data.",
      goal: {
        prompt: "Raise Confounder Strength c to 1.1 or higher in SCM view.",
        check: (sim: LabG5Sim) => sim.view === "scm" && sim.confounderStrength >= 1.1,
        progressText: (sim: LabG5Sim) => `confounder c = ${sim.confounderStrength.toFixed(2)} (target >= 1.1)`
      },
      formalization: {
        label: "Simpson Sign Reversal Condition",
        formula: "\\text{ObsSlope} > 0 \\quad \\text{while} \\quad \\beta < 0",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What does Pearl's do-operator do to resolve Simpson's paradox?",
        options: [
          "It averages data across all confounding sub-populations",
          "It severs incoming arrows into X, eliminating the backdoor confounding path",
          "It amplifies sensor noise until correlation vanishes",
          "It multiplies observational slopes by minus one"
        ],
        correctIndex: 1,
        explanation: "Graph mutilation via $do(X)$ deletes arrows entering $X$, cutting the backdoor path and exposing the true causal effect."
      }
    },
    {
      id: "step-3",
      title: "CITRIS Temporal Causal Identifiability",
      body: "Switch to the **CITRIS Temporal** view, where hidden factors $(z_1, z_2)$ are rotated into mixed readings $(x_1, x_2)$. The left heatmap displays `corr(x1, x2)` showing nonzero off-diagonal coupling from sensor mixing. On the right, with `Intervention Rate` at `0.00`, every cell of the **CITRIS Block Assignment Matrix** sits at `0.50`, giving complete rotational ambiguity (`Identifiability: 0.50`, `Entanglement: 0.50`). Raise **Intervention Rate** to `0.40` or higher so targeted nudges $I_i$ light up each factor's diagonal and lift `Identifiability` past `0.75`.",
      tryPrompt: "Raise Intervention Rate to 0.40 or higher in CITRIS view so identifiability exceeds 0.75.",
      presetPatch: { view: "citris", interventionRate: 0.0, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Latent Causal Blocks",
          title: "How CITRIS Untangles Mixed Temporal Streams",
          body: "Without interventions, rotating two hidden Gaussian factors by any angle leaves passive correlations indistinguishable, an identifiability limit echoing [Lab M.6](#lab=em-variational-inference-ppca). **CITRIS** breaks that tie across time steps by watching **innovation (prediction-error) variance**: the spread of $z_t - \\hat{z}_t$ left unexplained after predicting from past state $z_{t-1}$. When a binary intervention target $I_i$ flips to `1`, only factor $i$'s innovation distribution jumps abruptly. Comparing variance shifts across factors scores each matrix entry and isolates the true latent blocks.",
          callout: "Sparse targeted interventions over time break rotational symmetry and lock each block to its true factor."
        }
      ],
      visibleControls: ["view", "interventionRate"],
      visibleLayers: ["citris"],
      focusHandles: ["citris-handle"],
      whyExplanation: "Each binary intervention $I_i$ overrides the transition for its own latent factor, injecting wider innovation variance than normal autoregressive updates while leaving other factors calmer. Tracking which residual jumps under $I_1$ versus $I_2$ yields normalized variance-shift ratios concentrating along the green diagonal above `0.75`.",
      takeaway: "Temporal interventions break rotational indeterminacy and make mixed latent causal blocks identifiable.",
      goal: {
        prompt: "Switch to CITRIS Temporal view and raise Intervention Rate to 0.40 or higher.",
        check: (sim: LabG5Sim) => {
          const res = computeCausalScmAndCitris({
            causalBeta: sim.causalBeta,
            confounderStrength: sim.confounderStrength,
            doX: sim.doX,
            mixAngle: sim.mixAngle,
            interventionRate: sim.interventionRate
          });
          return sim.view === "citris" && sim.interventionRate >= 0.4 && res.citrisIdentifiability >= 0.75;
        },
        progressText: (sim: LabG5Sim) => {
          const res = computeCausalScmAndCitris({
            causalBeta: sim.causalBeta,
            confounderStrength: sim.confounderStrength,
            doX: sim.doX,
            mixAngle: sim.mixAngle,
            interventionRate: sim.interventionRate
          });
          return `rate = ${sim.interventionRate.toFixed(2)}, identifiability = ${res.citrisIdentifiability.toFixed(2)} (target >= 0.75)`;
        }
      },
      formalization: {
        label: "CITRIS Identifiability Criterion",
        formula: "\\text{Identifiability} = \\frac{1}{d} \\sum_{i=1}^d \\frac{\\Delta \\text{Var}_i(I_i)}{\\sum_j \\Delta \\text{Var}_i(I_j)}",
        citations: ["lippe2022citris", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why are temporal interventions necessary for identifiability in CITRIS?",
        options: [
          "Observational distributions alone cannot distinguish rotated equivalent latent spaces",
          "Interventions remove all temporal memory from the dynamical system",
          "They guarantee zero observational noise",
          "They replace neural networks with linear regressions"
        ],
        correctIndex: 0,
        explanation: "Without interventions, orthogonal rotations of latent factors yield identical observational distributions; interventions break this rotational indeterminacy."
      }
    },
    {
      id: "step-4",
      title: "Probing Interventional Divergence",
      body: "Switch back to **SCM Confounding** view, now set to positive direct effect $\\beta = 0.60$ and strong confounding $c = 1.20$. Look at the purple dashed vertical probe line at $X = -0.50$: the blue ring sits at passive `Observed E[Y|X]` (`-0.70`), far from orange `Causal E[Y|do(X)]` (`-0.30`). Because a policy forces action $X = x$ rather than passively observing it, planning with the blue curve systematically misjudges action outcomes. Move **Intervention** $do(X = x)$ to `1.0` or higher and inspect the widened gap between `+1.40` (blue) and `+0.60` (orange).",
      tryPrompt: "Switch to SCM view and set Intervention do(X = x) to 1.0 or higher to inspect the divergence.",
      presetPatch: { view: "scm", causalBeta: 0.6, confounderStrength: 1.2, doX: -0.5, interventionRate: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Counterfactual Divergence",
          title: "Passive Conditioning vs Active Policy Predictions",
          body: "In Step 3, sparse interventions untangled mixed latent factors across time. Returning to the single-step SCM graph, autonomous policies face the same split between seeing and doing whenever a confounder stays active (`c = 1.20`). **Passive conditioning** $E[Y \\mid X = x]$ treats a chosen action $x$ as evidence about hidden heatwave $Z$, adding backdoor bias onto the prediction. **Active intervention** $E[Y \\mid do(X = x)]$ applies graph mutilation to cut $Z \\to X$, leaving pure direct effect $\\beta x$ (even though the static DAG diagram still displays $Z \\to X$).",
          callout: "Watch the vertical gap widen between Observed E[Y|X] and Causal E[Y|do(X)] as the probe moves."
        }
      ],
      visibleControls: ["view", "doX", "confounderStrength", "causalBeta"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "Observational conditioning updates our belief about hidden $Z$ from $X = x$, so `Observed E[Y|X]` compounds direct effect $0.60x$ with backdoor inflation $0.80x$ to hit $1.40x$. Overriding $X$ via $do(X = x)$ breaks the link from $Z$ into $X$, keeping expected outcome strictly on $\\beta x = 0.60x$ and doubling the gap as $x$ increases.",
      takeaway: "Policy decisions must evaluate interventional expectations E[Y | do(X)] rather than passive correlations E[Y | X].",
      goal: {
        prompt: "Switch to SCM Confounding view and set Intervention do(X = x) to 1.0 or higher.",
        check: (sim: LabG5Sim) => sim.view === "scm" && sim.doX >= 1.0,
        progressText: (sim: LabG5Sim) => `do(X) = ${sim.doX.toFixed(2)} (target >= 1.0)`
      },
      formalization: {
        label: "Interventional Expectation",
        formula: "E[Y \\mid do(X = x)] = \\beta x",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the primary danger of using observational conditional expectations for policy decisions?",
        options: [
          "Computations require infinite sample sizes",
          "They fail to account for backdoor confounding shifts induced by active interventions",
          "They violate the law of total probability",
          "They only function in linear Gaussian systems"
        ],
        correctIndex: 1,
        explanation: "Actions change the system via $do$-interventions, whereas passive conditioning assumes observed confounder correlations remain intact."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Confounding vs Causation",
      kicker: "SCM",
      question: "What defines a confounder in a structural causal model between treatment $X$ and outcome $Y$?",
      options: [
        "A variable caused jointly by X and Y",
        "A common cause of both X and Y that opens a backdoor path",
        "An intermediate mediator lying strictly on the path from X to Y",
        "Additive Gaussian noise added to the measurement sensor"
      ],
      correctIndex: 1,
      hint: "Think of a fork graph X <- Z -> Y.",
      explanation: "A confounder is a common cause of treatment and outcome, creating spurious statistical association."
    },
    {
      id: "quiz-2",
      title: "Pearl's do-Operator",
      kicker: "Interventions",
      question: "Geometrically, what does applying Pearl's do-operator $do(X = x)$ do to the structural causal model graph?",
      options: [
        "It adds a directed edge from Y back to X",
        "It scales all edge weights by the noise variance",
        "It deletes all incoming edges pointing into X",
        "It merges nodes X and Y into a single composite variable"
      ],
      correctIndex: 2,
      hint: "Think about graph mutilation severing incoming causal arrows into X.",
      explanation: "The do-operator severs all incoming arrows into the intervened variable, removing dependency on its parents."
    },
    {
      id: "quiz-3",
      title: "Simpson's Paradox",
      kicker: "Reversal",
      question: "How can Simpson's paradox occur in a linear structural causal model?",
      options: [
        "When the direct causal effect and the backdoor confounding path have opposing signs and sufficient magnitude",
        "When sample sizes are too small to compute a regression slope",
        "When the noise variance exceeds the signal variance",
        "When observations are collected at discrete time intervals"
      ],
      correctIndex: 0,
      hint: "Compare β against the backdoor term c^2 / (c^2 + σ_x^2).",
      explanation: "A strong confounding path can invert the apparent sign of the observational regression slope relative to causality."
    },
    {
      id: "quiz-4",
      title: "CITRIS Identifiability",
      kicker: "CITRIS",
      question: "What key mechanism enables CITRIS to identify independent latent causal blocks from mixed observations?",
      options: [
        "Unsupervised clustering of static image frames",
        "Minimizing reconstruction loss in a standard autoencoder",
        "Assuming that all latent dimensions are orthogonal without noise",
        "Sparse temporal interventions that shift innovation variances across causal latent blocks"
      ],
      correctIndex: 3,
      hint: "Think about targeted nudges across time steps.",
      explanation: "CITRIS leverages sparse temporal interventions to break rotational indeterminacy and identify true causal blocks."
    },
    {
      id: "quiz-5",
      title: "Policy Decisions",
      kicker: "Causality",
      question: "Why must autonomous agents rely on causal models rather than observational correlations for robust control?",
      options: [
        "Observational models cannot be evaluated on GPUs",
        "Actions actively intervene on the environment, severing backdoor paths and invalidating passive correlations",
        "Causal models require fewer training parameters",
        "Correlations are always equal to zero in dynamic environments"
      ],
      correctIndex: 1,
      hint: "Think about taking actions versus passive observation.",
      explanation: "Taking actions corresponds to $do$-interventions, which break passive observational correlations."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Causal Identifiability through Interventions (CITRIS)",
      category: "theory",
      markdown:
        "Lippe et al. (2022) established CITRIS [@lippe2022citris], showing that temporal sequences with sparse interventions enable full identifiability of latent causal factors and their structural assignment matrices from high-dimensional observations.",
      formula: "p(z_t \\mid z_{t-1}, I_t) = \\prod_{i=1}^d p(z_{i,t} \\mid z_{pa(i), t-1}, I_{i,t})",
      citations: ["lippe2022citris"]
    },
    {
      id: "dd-2",
      title: "Structural Causal Models and Graph Mutilation",
      category: "theory",
      markdown:
        "Graphical models and Bayesian inference [@bishop2006prml] frame structural causal models, the do-operator, and backdoor adjustment formulas for separating causal mechanisms from confounding associations.",
      formula: "P(y \\mid do(x)) = \\sum_z P(y \\mid x, z)\\, P(z)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-3",
      title: "UvA Deep Learning II: Causal Machine Learning",
      category: "architecture",
      markdown:
        "UvA Deep Learning II [@lippe2025uvadlc] covers structural causal models, counterfactual reasoning, normalizing flows for causal discovery, and invariant risk minimization for robust generalization.",
      formula: "\\min_\\theta \\max_{e \\in \\mathcal{E}} \\mathbb{R}^e(\\theta)",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG5Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: state.sim.view === "scm" ? "scm-handle" : "citris-handle",
        x: panels.left.x + panels.left.w - 58,
        y: panels.left.y + panels.left.h - 18,
        radius: 9,
        label:
          state.sim.view === "scm"
            ? `β: ${state.sim.causalBeta.toFixed(2)}`
            : `rate: ${state.sim.interventionRate.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG5Sim) => {
    if (handleId === "scm-handle") {
      const nextBeta = Number(
        clamp(Math.round((sim.causalBeta + pointer.dx * 0.005) * 10) / 10, -1.2, 1.2).toFixed(2)
      );
      const nextConf = Number(
        clamp(Math.round((sim.confounderStrength - pointer.dy * 0.005) * 10) / 10, 0.0, 1.8).toFixed(2)
      );
      sim.causalBeta = nextBeta;
      sim.confounderStrength = nextConf;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("causalBeta", nextBeta);
      pointer.setParam?.("confounderStrength", nextConf);
    } else if (handleId === "citris-handle") {
      const nextRate = Number(
        clamp(Math.round((sim.interventionRate + pointer.dx * 0.003) * 20) / 20, 0.0, 0.8).toFixed(2)
      );
      const nextAngle = Number(
        clamp(Math.round((sim.mixAngle + pointer.dy * 0.003) * 20) / 20, 0.1, 1.4).toFixed(2)
      );
      sim.interventionRate = nextRate;
      sim.mixAngle = nextAngle;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("interventionRate", nextRate);
      pointer.setParam?.("mixAngle", nextAngle);
    }
  },

  getHud: (sim: LabG5Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeCausalScmAndCitris({
      causalBeta: sim.causalBeta,
      confounderStrength: sim.confounderStrength,
      doX: sim.doX,
      mixAngle: sim.mixAngle,
      interventionRate: sim.interventionRate
    });
    if (sim.view === "scm") {
      return [
        { label: "Causal Effect β", value: sim.causalBeta.toFixed(2), tone: "blue" },
        { label: "Confounder c", value: sim.confounderStrength.toFixed(2), tone: "orange" },
        { label: "Observed Slope", value: res.obsSlope.toFixed(2), tone: "amber" },
        { label: "Causal Do Slope", value: res.doSlope.toFixed(2), tone: "purple" }
      ];
    }
    return [
      { label: "Interv. Rate", value: sim.interventionRate.toFixed(2), tone: "blue" },
      { label: "Mix Angle", value: sim.mixAngle.toFixed(2), tone: "orange" },
      { label: "Identifiability", value: res.citrisIdentifiability.toFixed(2), tone: "green" },
      { label: "Entanglement", value: res.entanglementScore.toFixed(2), tone: "purple" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG5Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeCausalScmAndCitris({
      causalBeta: sim.causalBeta,
      confounderStrength: sim.confounderStrength,
      doX: sim.doX,
      mixAngle: sim.mixAngle,
      interventionRate: sim.interventionRate
    });

    if (sim.view === "scm") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Observational vs do(X) Scatter",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Causal DAG & Slope Comparison",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 220 || right.h < 200;

      // Left panel: top slope bar above plotY, clipped [-3.2, 3.2] scatter plot
      const topBarH = isCompact ? 14 : 20;
      const plotX = left.x + (isCompact ? 24 : 30);
      const plotY = left.y + topBarH + (isCompact ? 2 : 4);
      const botPad = isCompact ? (left.h < 90 ? 14 : 24) : 32;
      const plotW = Math.max(80, left.w - (isCompact ? 34 : 44));
      const plotH = Math.max(18, left.h - topBarH - botPad - (isCompact ? 2 : 4));
      const domainLim = 3.2;

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      // Top readout bar strictly above plotY
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`Obs Slope: ${res.obsSlope.toFixed(2)}`, plotX, left.y + (isCompact ? 10 : 14));
      ctx.fillStyle = PALETTE.orange;
      const doLabel = `Do Slope: ${res.doSlope.toFixed(2)}`;
      const doTextX = Math.min(plotX + plotW - ctx.measureText(doLabel).width, plotX + (isCompact ? 96 : 124));
      ctx.fillText(doLabel, Math.max(plotX + 86, doTextX), left.y + (isCompact ? 10 : 14));

      // Plot frame
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const toPx = (x: number, y: number): [number, number] => [
        plotX + ((x + domainLim) / (2 * domainLim)) * plotW,
        plotY + plotH - ((y + domainLim) / (2 * domainLim)) * plotH
      ];

      // Clip scatter points and regression lines inside plot box
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      // Grid lines across [-3, 3]
      for (let g = -3; g <= 3; g += 1) {
        const [gx] = toPx(g, 0);
        const [, gy] = toPx(0, g);
        ctx.strokeStyle = g === 0 ? "#cbd5e1" : "#e2e8f0";
        ctx.lineWidth = g === 0 ? 1.2 : 1;
        ctx.beginPath();
        ctx.moveTo(gx, plotY);
        ctx.lineTo(gx, plotY + plotH);
        ctx.moveTo(plotX, gy);
        ctx.lineTo(plotX + plotW, gy);
        ctx.stroke();
      }

      // Observational samples (blue)
      for (const pt of res.obsSamples) {
        const [px, py] = toPx(pt[0], pt[1]);
        ctx.fillStyle = "rgba(37, 99, 235, 0.58)";
        ctx.beginPath();
        ctx.arc(px, py, isCompact ? 2.4 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Interventional do(X) samples (orange)
      for (const pt of res.doSamples) {
        const [px, py] = toPx(pt[0], pt[1]);
        ctx.fillStyle = "rgba(217, 119, 6, 0.65)";
        ctx.beginPath();
        ctx.arc(px, py, isCompact ? 2.4 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Observational regression line
      const [p1x, p1y] = toPx(-domainLim, res.obsSlope * -domainLim);
      const [p2x, p2y] = toPx(domainLim, res.obsSlope * domainLim);
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ctx.moveTo(p1x, p1y);
      ctx.lineTo(p2x, p2y);
      ctx.stroke();

      // Interventional regression line
      const [d1x, d1y] = toPx(-domainLim, res.doSlope * -domainLim);
      const [d2x, d2y] = toPx(domainLim, res.doSlope * domainLim);
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ctx.moveTo(d1x, d1y);
      ctx.lineTo(d2x, d2y);
      ctx.stroke();

      // Probe vertical line and expectation markers at x = sim.doX
      const [probePx, obsExpPy] = toPx(sim.doX, res.obsExpectedY);
      const [, doExpPy] = toPx(sim.doX, res.doExpectedY);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(probePx, plotY);
      ctx.lineTo(probePx, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(probePx, obsExpPy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(probePx, doExpPy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.restore();

      // Axis tick labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText("+3", plotX - 3, toPx(0, 3)[1] + 3);
      ctx.fillText("-3", plotX - 3, toPx(0, -3)[1] + 3);
      if (plotY + plotH + 11 <= left.y + left.h) {
        ctx.textAlign = "left";
        ctx.fillText("X in [-3.2, 3.2]", plotX, plotY + plotH + 10);
      }
      ctx.restore();

      // Right panel: Causal DAG with crisp arrowheads + compact Slope & Expectation readout
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 10;
      const rw = Math.max(80, right.w - 20);
      let ry = right.y + (isCompact ? 11 : 15);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Structural Causal Model DAG", rx, ry);

      const nodeR = isCompact ? 10 : 12;
      const dagDx = isCompact ? 34 : 42;
      const dagDy = isCompact ? 26 : 34;
      const dagCx = rx + rw * 0.5;
      const dagCy = ry + (isCompact ? 16 : 20);

      const zNode: [number, number] = [dagCx, dagCy];
      const xNode: [number, number] = [dagCx - dagDx, dagCy + dagDy];
      const yNode: [number, number] = [dagCx + dagDx, dagCy + dagDy];

      const drawEdgeArrow = (
        src: [number, number],
        dst: [number, number],
        color: string,
        dashed = false
      ) => {
        const dx = dst[0] - src[0];
        const dy = dst[1] - src[1];
        const len = Math.max(1e-3, Math.hypot(dx, dy));
        const ux = dx / len;
        const uy = dy / len;
        const padStart = nodeR + 2;
        const padEnd = nodeR + 2;
        drawArrow(
          ctx,
          src[0] + ux * padStart,
          src[1] + uy * padStart,
          dst[0] - ux * padEnd,
          dst[1] - uy * padEnd,
          {
            color,
            lineWidth: dashed ? 1.3 : 1.8,
            headLen: isCompact ? 6.5 : 8,
            dash: dashed ? [3, 3] : undefined,
            alpha: dashed ? 0.45 : 1.0
          }
        );
      };

      const confActive = sim.confounderStrength > 0.05;
      drawEdgeArrow(zNode, xNode, confActive ? PALETTE.orange : PALETTE.mute, !confActive);
      drawEdgeArrow(zNode, yNode, confActive ? PALETTE.orange : PALETTE.mute, !confActive);
      drawEdgeArrow(xNode, yNode, PALETTE.blue, false);

      const drawCircleNode = (pos: [number, number], label: string, color: string) => {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pos[0], pos[1], nodeR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pos[0], pos[1]);
      };
      drawCircleNode(zNode, "Z", confActive ? PALETTE.orange : PALETTE.mute);
      drawCircleNode(xNode, "X", PALETTE.blue);
      drawCircleNode(yNode, "Y", PALETTE.blue);

      ry = xNode[1] + nodeR + (isCompact ? 13 : 16);

      // Slope comparison bars
      ctx.textBaseline = "alphabetic";
      if (ry + 12 < right.y + right.h) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("Slope & Expectation Comparison", rx, ry);
      }
      ry += isCompact ? 10 : 14;

      const maxSlope = 2.2;
      const barX = rx + 32;
      const barMaxW = Math.max(40, rw - 76);
      const halfBarW = barMaxW * 0.5;
      const zeroX = barX + halfBarW;
      const barH = isCompact ? 9 : 11;

      const drawDivergingSlopeRow = (label: string, val: number, col: string) => {
        if (ry + barH >= right.y + right.h) return;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(label, rx, ry + barH - 1);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(barX, ry, barMaxW, barH);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(zeroX, ry);
        ctx.lineTo(zeroX, ry + barH);
        ctx.stroke();
        if (Math.abs(val) > 1e-6) {
          const w = Math.min(halfBarW, Math.max(2, (Math.abs(val) / maxSlope) * halfBarW));
          ctx.fillStyle = col;
          ctx.fillRect(val >= 0 ? zeroX : zeroX - w, ry, w, barH);
        }
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`${val >= 0 ? "+" : ""}${val.toFixed(2)}`, barX + barMaxW + 4, ry + barH - 1);
      };

      drawDivergingSlopeRow("Obs", res.obsSlope, PALETTE.blue);
      ry += isCompact ? 14 : 17;

      drawDivergingSlopeRow("Do", res.doSlope, PALETTE.orange);
      ry += isCompact ? 13 : 16;

      if (barMaxW >= 56 && ry + 8 < right.y + right.h) {
        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8px ui-monospace, monospace";
        ctx.textAlign = "left";
        ctx.fillText("-2.2", barX, ry);
        ctx.textAlign = "center";
        ctx.fillText("0", zeroX, ry);
        ctx.textAlign = "right";
        ctx.fillText("+2.2", barX + barMaxW, ry);
        ctx.textAlign = "left";
        ry += isCompact ? 10 : 12;
      } else {
        ry += isCompact ? 5 : 6;
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      if (ry + 8 < right.y + right.h) {
        ctx.fillText(`Intervention do(X) = ${sim.doX.toFixed(2)}`, rx, ry);
        ry += isCompact ? 11 : 14;
      }
      if (ry + 8 < right.y + right.h) {
        ctx.fillStyle = PALETTE.blue;
        ctx.fillText(`Observed E[Y|X]: ${res.obsExpectedY.toFixed(2)}`, rx, ry);
        ry += isCompact ? 11 : 14;
      }
      if (ry + 8 < right.y + right.h) {
        ctx.fillStyle = PALETTE.orange;
        ctx.fillText(`Causal E[Y|do(X)]: ${res.doExpectedY.toFixed(2)}`, rx, ry);
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Unintervened Cross-Correlation",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "CITRIS Assignment Matrix",
        undefined,
        PALETTE.green
      );
      const isCompact = left.w < 260 || left.h < 200;

      // Left panel: 2x2 cross-correlation matrix heatmap clipped to inner bounds
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const padL = isCompact ? 8 : 16;
      const topL = isCompact ? 20 : 30;
      const botL = isCompact ? 28 : 38;
      const lw = Math.max(40, left.w - padL * 2);
      const lh = Math.max(36, left.h - topL - botL);
      const cellSz = Math.max(18, Math.min(lw * 0.42, lh * 0.48));

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        isCompact ? "corr(x1, x2)" : "Cross-Corr Matrix corr(x1, x2)",
        left.x + padL,
        left.y + (isCompact ? 12 : 18)
      );

      const startMatX = left.x + padL + (lw - cellSz * 2) * 0.5;
      const startMatY = left.y + topL + Math.max(0, (lh - cellSz * 2) * 0.5);

      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 2; c++) {
          const val = res.unintervenedCrossCorr[r][c];
          const cx = startMatX + c * cellSz;
          const cy = startMatY + r * cellSz;
          const intensity = clamp(val, 0, 1);
          ctx.fillStyle =
            r === c ? "rgba(37, 99, 235, 0.85)" : `rgba(217, 119, 6, ${0.2 + intensity * 0.7})`;
          ctx.fillRect(cx, cy, cellSz - 4, cellSz - 4);
          ctx.strokeStyle = PALETTE.line;
          ctx.strokeRect(cx, cy, cellSz - 4, cellSz - 4);

          ctx.fillStyle = "#ffffff";
          ctx.font = isCompact ? "bold 9px sans-serif" : "bold 12px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), cx + (cellSz - 4) * 0.5, cy + (cellSz - 4) * 0.5);
        }
      }

      if (!isCompact || left.h >= 115) {
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(
          isCompact ? "Off-diag = mixed" : "Off-diagonal coupling = mixed sensors",
          left.x + padL,
          left.y + left.h - 10
        );
      }
      ctx.restore();

      // Right panel: 2x2 CITRIS assignment matrix + Identifiability bar
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const padR = isCompact ? 8 : 16;
      const topR = isCompact ? 20 : 30;
      const rw = Math.max(40, right.w - padR * 2);
      const availMatH = Math.max(36, right.h - topR - (isCompact ? 42 : 76));
      const cellSz2 = Math.max(18, Math.min(rw * 0.42, availMatH * 0.48));

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        isCompact ? "Assignment Matrix" : "CITRIS Block Assignment Matrix",
        right.x + padR,
        right.y + (isCompact ? 12 : 18)
      );

      const startMatX2 = right.x + padR + (rw - cellSz2 * 2) * 0.5;
      const startMatY2 = right.y + topR;

      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 2; c++) {
          const val = res.citrisAssignMatrix[r][c];
          const cx = startMatX2 + c * cellSz2;
          const cy = startMatY2 + r * cellSz2;
          ctx.fillStyle =
            r === c
              ? `rgba(16, 185, 129, ${0.3 + val * 0.7})`
              : `rgba(124, 58, 237, ${0.1 + val * 0.5})`;
          ctx.fillRect(cx, cy, cellSz2 - 4, cellSz2 - 4);
          ctx.strokeStyle = PALETTE.line;
          ctx.strokeRect(cx, cy, cellSz2 - 4, cellSz2 - 4);

          ctx.fillStyle = PALETTE.ink;
          ctx.font = isCompact ? "bold 9px sans-serif" : "bold 12px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), cx + (cellSz2 - 4) * 0.5, cy + (cellSz2 - 4) * 0.5);
        }
      }

      const rx = right.x + padR;
      let ry = startMatY2 + cellSz2 * 2 + (isCompact ? 12 : 16);
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      if (ry < right.y + right.h - 14) {
        ctx.fillText(`Identifiability: ${res.citrisIdentifiability.toFixed(2)}`, rx, ry);
      }
      ry += isCompact ? 5 : 8;

      const idBarW = rw;
      const barH = isCompact ? 9 : 13;
      if (ry + barH < right.y + right.h - 4) {
        const fillW = Math.max(4, Math.min(idBarW, res.citrisIdentifiability * idBarW));
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, idBarW, barH);
        ctx.fillStyle = res.citrisIdentifiability >= 0.75 ? PALETTE.green : PALETTE.amber;
        ctx.fillRect(rx, ry, fillW, barH);
      }
      ry += barH + (isCompact ? 11 : 14);

      if (ry + 8 < right.y + right.h) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8px sans-serif" : "10px sans-serif";
        ctx.fillText(
          `Int Rate: ${sim.interventionRate.toFixed(2)} | Entanglement: ${res.entanglementScore.toFixed(2)}`,
          rx,
          ry
        );
      }
      ctx.restore();
    }

    const handles = labG5CausalScmCitris.getHandles
      ? labG5CausalScmCitris.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id
      });
    }
  },

  Inspector: LabG5Inspector
};
