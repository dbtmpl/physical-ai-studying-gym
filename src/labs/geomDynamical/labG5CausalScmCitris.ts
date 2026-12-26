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
      body: "Imagine reading fleet telemetry from delivery robots and noticing that higher cooling fan speed $X$ goes hand in hand with hotter motor temperatures $Y$. Does spinning the fan actually heat up the motor? Of course not: a hidden summer heatwave $Z$ heats the motor AND makes the thermostat spin the fan harder. A variable like $Z$ that causes both $X$ and $Y$ is called a **confounder**, and we describe the true data-generating physics using a **Structural Causal Model (SCM)**: $X = cZ + \\epsilon_X$ and $Y = \\beta X + cZ + \\epsilon_Y$, where $\\beta = -0.60$ is the fan's real cooling effect, $c$ is confounder strength, and $\\epsilon_X, \\epsilon_Y$ are independent random noise terms.\n\nLook at the left scatter plot right now: blue passive telemetry samples tilt upward (`Obs Slope` positive), whereas orange dots from active cooling tests slope downward at `-0.60` (`Do Slope`). On the right panel, the **directed acyclic graph (DAG)** draws the three causal arrows $Z \\to X$, $Z \\to Y$, and $X \\to Y$ above the blue and orange slope bars, setting up the classic sign reversal we quantify next.",
      callout: "Passive logs blend direct physics with hidden common causes; active tests isolate the true causal effect.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Simpson's Paradox",
      title: "Sign Reversal from Confounder Bias",
      body: "Slide 1 showed passive blue data tilting in the opposite direction of orange causal physics. Why can a hidden common cause flip the apparent sign of a real effect? In the DAG on the right, the fork $X \\leftarrow Z \\to Y$ (an open path analyzed via conditional independence in [Lab M.5](#lab=graphical-models-dsep-belief-prop)) creates a **backdoor path** linking fan speed and motor heat through the unobserved heatwave $Z$.\n\nWhen you run ordinary regression on passive logs, observing high fan speed tells the model that a heatwave is likely underway. Mathematically, that adds positive **confounding bias** $+c^2/(c^2 + \\sigma_X^2)$ on top of the direct slope $\\beta$, where $\\sigma_X = 0.6$ is the fan's independent noise spread. Here confounder strength $c$ is raised to `1.4`: the positive backdoor term overwhelms negative $\\beta = -0.60$, flipping blue `Obs Slope` to `+0.24` while orange `Do Slope` stays true at `-0.60`. That reversal is **Simpson's paradox**, and next we see how Pearl's intervention operator cuts the backdoor path cleanly.",
      callout: "When backdoor bias outweighs a negative causal effect, passive regression flips sign and makes a helpful fix look harmful.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.4, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-3",
      kicker: "Pearl's do-Operator",
      title: "Graph Mutilation and Interventional Distributions",
      body: "Slide 2 proved that predicting outcomes from passive logs can guide an autonomous controller in the exact wrong direction. Look at the vertical dashed purple probe line at $X = 1.00$ crossing two hollow rings on the scatter plot. The blue ring marks **passive conditioning** $E[Y \\mid X = x]$, the average temperature on days when you merely *observe* the thermostat pick fan speed $x$ (which carries hidden clues about ambient heat $Z$). The orange ring marks **active intervention** $E[Y \\mid do(X = x)]$, the average temperature when you *override* the thermostat and force fan speed to $x$.\n\nPearl formalized overriding a variable with the **do-operator**, which performs **graph mutilation**: it severs every incoming causal arrow into $X$ (cutting $Z \\to X$) while leaving the downstream physics $X \\to Y$ intact. Because a forced fan speed carries zero information about the weather, backdoor bias vanishes and $E[Y \\mid do(X = x)] = \\beta x$ recovers true cooling physics. Next, we move from known variables $(X, Y)$ to mixed latent sensor streams over time.",
      callout: "Overriding X via do(X) severs incoming arrows into X, blocking the backdoor path and exposing the true causal slope.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Latent Temporal Factors",
      title: "CITRIS Causal Blocks from Interventions",
      body: "Slides 1 through 3 assumed we could directly read fan speed $X$ and motor heat $Y$ separately. Real robots often see only high-dimensional camera pixels or rotated multi-axis sensors $(x_1, x_2)$ that mix hidden physical factors $(z_1, z_2)$ together, such as motor spin and slider position. On the left heatmap, nonzero off-diagonal entries in `corr(x1, x2)` show that the two sensor channels are entangled. Without interventions, rotating hidden Gaussian factors by any **orthogonal angle** matches passive correlations identically (the rotational indeterminacy from [Lab M.6](#lab=em-variational-inference-ppca)), leaving every cell of the assignment matrix stuck at `0.50`.\n\nHow can a learner untangle those mixed streams? Watch **innovation variance**, the unpredictable step-to-step change $z_t - \\hat{z}_t$ left unexplained after predicting from past state $z_{t-1}$. When an agent occasionally nudges one physical actuator at a time via a targeted intervention, only that targeted factor's innovation variance jumps abruptly. **CITRIS (Causal Identifiability through Interventions)** tracks those selective variance shifts to lock each latent block onto the green diagonal on the right.",
      callout: "Sparse targeted interventions shift one factor's prediction-error variance at a time, breaking rotational ambiguity.",
      presetPatch: { view: "citris", interventionRate: 0.5, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    },
    {
      id: "intro-5",
      kicker: "World Models",
      title: "Causal Representations for Reliable Planning",
      body: "Slide 4 showed how sparse temporal interventions diagonalize the CITRIS assignment matrix. Why does disentangling latent causal factors matter so much for embodied AI and robotics? When a world model plans inside an entangled pixel embedding, commanding a single joint or switch tricks the predictor into hallucinating spurious motion across unrelated objects in the scene.\n\nLook at the right panel now: the green diagonal approaches `0.89`, lifting the **Identifiability** bar into the green zone while **Entanglement** ($1 - \\text{Identifiability}$) drops to `0.11`. Each latent block now tracks one genuine physical variable cleanly, so under a novel action only the intervened factor and its true causal descendants change while independent parts of the world stay invariant. Identifiable causal blocks anchor reliable counterfactual rollouts and video world models in [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals), and next you will manipulate both confounded SCMs and CITRIS yourself.",
      callout: "Identifiable causal blocks ensure an agent's action updates only its true physical descendants during planning.",
      presetPatch: { view: "citris", interventionRate: 0.6, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Eliminating Confounding Bias",
      body: "Let us test the boundary between correlation and causation directly on the motor-cooling SCM from Slide 1. On the left scatter plot, blue passive logs currently tilt upward (`Obs Slope = +0.17`) even though the fan genuinely cools the motor (`Do Slope = -0.60`), because strong ambient heatwave confounding ($c = 1.10$) opens the bright orange fork $X \\leftarrow Z \\to Y$ in the right DAG.\n\nBefore trusting observational regression to tune a controller, see what happens as the hidden common cause disappears. Weaken **Confounder Strength** $c$ until the backdoor path nearly vanishes and the blue observational regression line aligns closely with the orange interventional slope.",
      tryPrompt: "Weaken the hidden common cause until the backdoor fork nearly vanishes and the blue observational slope aligns closely with the orange causal slope.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 },
      visibleControls: ["confounderStrength", "causalBeta", "doX"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "You just confirmed when passive data becomes safe for causal inference. In the linear SCM, ordinary regression estimates $\\beta + c^2/(c^2 + \\sigma_X^2)$, blending direct cooling with the backdoor fork $X \\leftarrow Z \\to Y$. Driving confounder strength $c$ close to zero shrinks the additive bias term near zero while leaving $\\beta$ untouched, uniting observational and interventional slopes.",
      takeaway: "Only when backdoor confounding vanishes does passive observational regression match active do-interventions.",
      goal: {
        prompt: "Quiet the hidden confounder in SCM view until the backdoor bias nearly vanishes and both regression slopes align.",
        hint: "Lower Confounder Strength c close to zero and watch the blue Obs slope bar converge toward the orange Do slope bar.",
        check: (sim: LabG5Sim) => sim.view === "scm" && sim.confounderStrength <= 0.25,
        progressText: (sim: LabG5Sim) => {
          const r = computeCausalScmAndCitris({
            causalBeta: sim.causalBeta,
            confounderStrength: sim.confounderStrength,
            doX: sim.doX,
            mixAngle: sim.mixAngle,
            interventionRate: sim.interventionRate
          });
          return `Confounder c = ${sim.confounderStrength.toFixed(2)}, Obs = ${r.obsSlope.toFixed(2)}, Do = ${r.doSlope.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Observational vs Interventional Slope",
        formula: "\\text{ObsSlope} = \\beta + \\frac{c^2}{c^2 + \\sigma_x^2}, \\quad \\text{DoSlope} = \\beta",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "In a fleet of warehouse robots, an unobserved ambient temperature variable Z drives both cooling fan speed X and motor temperature Y. Why does regressing Y on X passively misestimate the fan's true cooling effect?",
        options: [
          "Unobserved variables always force ordinary least squares to output zero.",
          "Variable Z opens a backdoor fork X <- Z -> Y that adds spurious positive correlation onto the direct causal effect.",
          "Linear regression cannot handle negative slope coefficients.",
          "Independent noise in X prevents any intervention from changing X."
        ],
        correctIndex: 1,
        hint: "Trace both paths connecting X and Y in the right-hand DAG: the direct arrow and the fork through Z.",
        explanation: "Because $Z$ causes both $X$ and $Y$, high observed values of $X$ signal high $Z$, adding positive backdoor bias $c^2/(c^2 + \\sigma_X^2)$ onto the direct effect $\\beta$."
      }
    },
    {
      id: "step-2",
      title: "Inducing Simpson's Sign Reversal",
      body: "In Step 1, quieting the hidden confounder brought both slopes into agreement. Now trigger the opposite, safety-critical failure mode from Slide 2. Right now we start completely unconfounded ($c = 0.00$, muted dashed arrows from $Z$) with true cooling effect $\\beta = -0.50$, so passive and interventional slopes both read `-0.50`.\n\nInject strong hidden confounding via **Confounder Strength** $c$ until the positive backdoor bias overwhelms the negative direct effect and flips the blue `Obs Slope` cleanly into positive territory while the orange `Do Slope` stays anchored at `-0.50`. Watch **Simpson's sign reversal** unfold across both the scatter plot and the diverging slope bars.",
      tryPrompt: "Strengthen the hidden confounder until backdoor bias overwhelms the negative cooling effect and flips the blue observational slope firmly positive.",
      presetPatch: { view: "scm", causalBeta: -0.5, confounderStrength: 0.0, doX: 1.0, interventionRate: 0.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Backdoor Paths",
          title: "When Association Inverts Causation",
          body: "Step 1 showed passive logs agreeing with causal physics when confounding is absent. In real engineering fleets, however, safety interventions like cooling fans or emergency brakes fire hardest during the worst operating conditions.\n\nBecause harsh external load harms outcomes more than the fix helps, passive records select bad days whenever the fix turns on, adding positive bias $+c^2/(c^2 + \\sigma_X^2)$ along the backdoor fork $X \\leftarrow Z \\to Y$. Once that bias exceeds $|\\beta|$, naive observational trends invert sign completely and make a genuinely helpful mechanism look harmful.",
          callout: "Watch the blue Obs bar cross zero and flip opposite to the orange causal Do bar."
        }
      ],
      visibleControls: ["confounderStrength", "causalBeta"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "You just reproduced Simpson's sign reversal in a continuous SCM. Raising $c$ strengthens both arrows of the fork $X \\leftarrow Z \\to Y$, driving backdoor bias $c^2/(c^2 + \\sigma_X^2)$ rapidly toward `1.0`. Once that positive bias climbs past `0.50` (and hits `+0.77` at strong confounding), passive data treats high fan speed as a heatwave indicator and predicts the exact opposite sign of active cooling.",
      takeaway: "Strong confounding can invert the apparent sign of a passive trend, making helpful actions look harmful.",
      goal: {
        prompt: "Inject strong confounding in SCM view until Simpson's paradox flips the blue observational slope solidly positive while the causal slope stays negative.",
        hint: "Raise Confounder Strength c well past the crossover where the blue Obs slope flips from negative to clearly positive.",
        check: (sim: LabG5Sim) => sim.view === "scm" && sim.confounderStrength >= 1.1,
        progressText: (sim: LabG5Sim) => {
          const r = computeCausalScmAndCitris({
            causalBeta: sim.causalBeta,
            confounderStrength: sim.confounderStrength,
            doX: sim.doX,
            mixAngle: sim.mixAngle,
            interventionRate: sim.interventionRate
          });
          return `Confounder c = ${sim.confounderStrength.toFixed(2)}, Obs = ${r.obsSlope.toFixed(2)}, Do = ${r.doSlope.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Simpson Sign Reversal Condition",
        formula: "\\text{ObsSlope} > 0 \\quad \\text{while} \\quad \\beta < 0",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A hospital dataset shows patients receiving an aggressive ICU drug have higher mortality than untreated patients, even though the drug saves lives. How does Pearl's do-operator resolve this paradox mathematically?",
        options: [
          "By averaging mortality rates across all patients without checking severity.",
          "By mutilating the graph to sever incoming arrows into treatment (such as severity -> treatment), eliminating backdoor confounding.",
          "By adding extra measurement noise until the positive correlation disappears.",
          "By multiplying every observational regression slope by minus one."
        ],
        correctIndex: 1,
        hint: "What incoming causal arrow links patient illness severity to whether doctors prescribe the ICU drug?",
        explanation: "Applying $do(\\text{Drug})$ models randomized assignment by deleting the arrow from underlying illness severity into treatment, blocking the backdoor path and exposing the true life-saving direct effect."
      }
    },
    {
      id: "step-3",
      title: "CITRIS Temporal Causal Identifiability",
      body: "Steps 1 and 2 worked with directly labeled variables $(X, Y)$. Now switch to the **CITRIS Temporal** view, where two hidden physical factors $(z_1, z_2)$ are rotated into mixed sensor readings $(x_1, x_2)$, producing the nonzero off-diagonal coupling shown in the left `corr(x1, x2)` heatmap. Right now `Intervention Rate` sits at `0.00`, so every cell in the right **CITRIS Block Assignment Matrix** is stuck at `0.50` (`Identifiability: 0.50`, `Entanglement: 0.50`): pure observational data cannot tell which latent direction belongs to which factor.\n\nSupply frequent targeted temporal interventions using **Intervention Rate** until selective innovation-variance jumps break the 50/50 tie, concentrate green weights along the matrix diagonal, and lift **Identifiability** into the green zone (`>= 0.75`).",
      tryPrompt: "Increase targeted temporal interventions in CITRIS view until the assignment matrix diagonalizes and Identifiability enters the green zone (>= 0.75).",
      presetPatch: { view: "citris", interventionRate: 0.0, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Latent Causal Blocks",
          title: "How CITRIS Untangles Mixed Temporal Streams",
          body: "Steps 1 and 2 relied on observing treatment $X$ and outcome $Y$ directly. When sensors mix hidden factors $(z_1, z_2)$ by an unknown rotation, passive distributions alone cannot identify the original axes because any orthogonal rotation fits equally well (echoing [Lab M.6](#lab=em-variational-inference-ppca)).\n\n**CITRIS** resolves that rotational tie across time by monitoring **innovation variance**, the unpredictable step-to-step residual $z_t - \\hat{z}_t$ unexplained by past state $z_{t-1}$. Whenever a binary intervention target $I_i$ activates, only factor $i$'s innovation variance jumps abruptly, letting CITRIS match each latent block to its true physical driver.",
          callout: "Targeted interventions break rotational symmetry by spiking one factor's prediction-error variance at a time."
        }
      ],
      visibleControls: ["view", "interventionRate"],
      visibleLayers: ["citris"],
      focusHandles: ["citris-handle"],
      whyExplanation: "You just broke latent rotational indeterminacy with temporal interventions. Each binary intervention $I_i$ overrides the normal transition of factor $i$, widening its innovation variance while leaving unintervened factors quieter. Comparing variance shifts across $I_1$ versus $I_2$ pushes normalized assignment weights onto the green diagonal and drives Identifiability above `0.75`.",
      takeaway: "Sparse targeted interventions across time break rotational ambiguity and identify mixed latent causal blocks.",
      goal: {
        prompt: "Break the 50/50 rotational tie in CITRIS Temporal view by supplying enough targeted interventions to move Identifiability into the green regime.",
        hint: "Increase the Intervention Rate slider (or drag the bottom handle rightward) until the green diagonal cells dominate and the Identifiability bar turns green.",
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
          return `Int Rate = ${sim.interventionRate.toFixed(2)}, Identifiability = ${res.citrisIdentifiability.toFixed(2)}`;
        }
      },
      formalization: {
        label: "CITRIS Identifiability Criterion",
        formula: "\\text{Identifiability} = \\frac{1}{d} \\sum_{i=1}^d \\frac{\\Delta \\text{Var}_i(I_i)}{\\sum_j \\Delta \\text{Var}_i(I_j)}",
        citations: ["lippe2022citris", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does the CITRIS assignment matrix stay flat at 0.50 in every cell when the intervention rate is zero, even if you collect infinitely many passive video frames?",
        options: [
          "Any orthogonal rotation of independent Gaussian latent factors produces the exact same passive joint distribution, leaving the true axes unidentifiable.",
          "Zero interventions erase all temporal memory from the physical sensors.",
          "Passive video frames cannot be represented as matrices.",
          "Zero interventions force the observation mixing angle to jump to zero."
        ],
        correctIndex: 0,
        hint: "Think about rotating a circular 2D standard Gaussian cloud: does its passive probability density change at all?",
        explanation: "Passive observational distributions are invariant to orthogonal rotations of isotropic latent variables; targeted temporal interventions break that symmetry by changing one factor's transition variance independently."
      }
    },
    {
      id: "step-4",
      title: "Probing Interventional Divergence",
      body: "Step 3 used targeted interventions to untangle hidden temporal factors. Now return to **SCM Confounding** view to see why confusing passive conditioning with active intervention ruins policy planning even when direct effect $\\beta$ is positive (`+0.60`, with strong confounding $c = 1.20$). Look at the vertical dashed purple probe line currently sitting at $X = -0.50$: the hollow blue ring (`Observed E[Y|X] = -0.70`) already disagrees sharply with the hollow orange ring (`Causal E[Y|do(X)] = -0.30`).\n\nBecause an autonomous policy actively forces action $X = x$ rather than passively watching it happen, using the blue curve systematically overestimates the payoff of large actions. Move the **Intervention** $do(X = x)$ probe far into strong positive territory and inspect how wide the vertical gap between `Observed E[Y|X]` and `Causal E[Y|do(X)]` becomes.",
      tryPrompt: "Move the vertical policy probe far into the strong positive action regime in SCM Confounding view to expose the widening gap between E[Y|X] and E[Y|do(X)].",
      presetPatch: { view: "scm", causalBeta: 0.6, confounderStrength: 1.2, doX: -0.5, interventionRate: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Counterfactual Divergence",
          title: "Passive Conditioning vs Active Policy Predictions",
          body: "Step 3 used sparse interventions to disentangle latent variables over time. Returning to the single-step SCM, an active policy faces the exact same divide between seeing and doing whenever a confounder stays active ($c = 1.20$).\n\n**Passive conditioning** $E[Y \\mid X = x]$ treats observing $X = x$ as statistical evidence about hidden $Z$, inflating the expected outcome by backdoor bias. **Active intervention** $E[Y \\mid do(X = x)]$ cuts the incoming arrow $Z \\to X$, leaving pure direct response $\\beta x$ so the gap between blue and orange grows linearly with action magnitude $|x|$.",
          callout: "Notice how the vertical gap between the hollow blue and orange rings widens linearly as the action probe moves away from zero."
        }
      ],
      visibleControls: ["view", "doX", "confounderStrength", "causalBeta"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "You just measured the exact planning error caused by mistaking observational correlation for causal effect. Passive conditioning compounds direct effect $0.60x$ with backdoor inflation $0.80x$ to predict $1.40x$, more than double the true interventional response $0.60x$. Pushing the action probe far positive reveals how badly an observational world model overpromises on bold control commands.",
      takeaway: "Autonomous policies must optimize interventional expectations E[Y | do(X)] rather than confounded passive predictions E[Y | X].",
      goal: {
        prompt: "Push the vertical action probe far into strong positive territory in SCM Confounding view to expose a wide gap between passive and interventional expectations.",
        hint: "Ensure SCM Confounding view is active and slide Intervention do(X = x) well into the positive right third of its range (at least +1.0).",
        check: (sim: LabG5Sim) => sim.view === "scm" && sim.doX >= 1.0,
        progressText: (sim: LabG5Sim) => {
          const r = computeCausalScmAndCitris({
            causalBeta: sim.causalBeta,
            confounderStrength: sim.confounderStrength,
            doX: sim.doX,
            mixAngle: sim.mixAngle,
            interventionRate: sim.interventionRate
          });
          return `Probe x = ${sim.doX.toFixed(2)}, Obs E[Y|X] = ${r.obsExpectedY.toFixed(2)}, Do E[Y|do(X)] = ${r.doExpectedY.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Interventional Expectation",
        formula: "E[Y \\mid do(X = x)] = \\beta x",
        citations: ["bishop2006prml", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A reinforcement learning agent plans bold actions using a model trained solely on passive logs with positive confounding ($\\beta = 0.6$, $c = 1.2$). Why does executing a large positive action $do(X = +1.5)$ disappoint expectations?",
        options: [
          "The passive model cannot be evaluated when $X > 1.0$.",
          "Passive conditioning E[Y|X] assumes large X also brings favorable hidden confounder Z, whereas forcing do(X) severs Z -> X and delivers only beta*x.",
          "Active interventions always violate the law of total probability.",
          "Linear Gaussian models produce zero expected outcome whenever $do(X)$ is positive."
        ],
        correctIndex: 1,
        hint: "Compare the hollow blue ring E[Y|X] against the hollow orange ring E[Y|do(X)] at x = +1.5.",
        explanation: "Passive regression credits action $X$ with the hidden boost from $Z$; when the agent forces $X = +1.5$ actively, $Z$ does not move along with $X$, leaving only the smaller direct effect $\\beta x$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Identifying a Confounder in a DAG",
      kicker: "Causal Graphs",
      question: "In a Structural Causal Model relating action $X$ and outcome $Y$, what structural role defines a confounder $Z$?",
      options: [
        "A common effect caused jointly by both $X$ and $Y$ ($X \\to Z \\leftarrow Y$, a collider).",
        "A common cause pointing into both $X$ and $Y$ ($X \\leftarrow Z \\to Y$) that opens a spurious backdoor path.",
        "A mediator sitting strictly along the directed chain $X \\to Z \\to Y$.",
        "Independent measurement noise added solely to the sensor reading of $Y$."
      ],
      correctIndex: 1,
      hint: "Picture the triangle DAG from Slides 1 and 2 showing ambient heatwave Z driving both fan speed and motor heat.",
      explanation: "A confounder is a common cause of both treatment $X$ and outcome $Y$, forming a fork $X \\leftarrow Z \\to Y$ that injects spurious association into passive data."
    },
    {
      id: "quiz-2",
      title: "Graph Mutilation Under Pearl's do-Operator",
      kicker: "Interventions",
      question: "When a robot overrides its thermostat to force fan speed via Pearl's operator $do(X = x)$, how does the underlying causal DAG transform?",
      options: [
        "A new reverse arrow $Y \\to X$ is inserted to feed outcomes back into the fan.",
        "Every edge weight in the graph is multiplied by the noise variance $\\sigma_X^2$.",
        "All incoming arrows pointing into $X$ (such as $Z \\to X$) are deleted, while outgoing arrows like $X \\to Y$ remain intact.",
        "Nodes $X$ and $Z$ merge into a single composite variable."
      ],
      correctIndex: 2,
      hint: "Ask which physical mechanism is broken when you manually override X, and which downstream mechanism still runs.",
      explanation: "Graph mutilation severs every incoming parent arrow into $X$ because the intervention sets $X$ directly, cutting off backdoor confounding while keeping the downstream causal arrow $X \\to Y$ unchanged."
    },
    {
      id: "quiz-3",
      title: "Condition for Simpson's Sign Reversal",
      kicker: "Simpson's Paradox",
      question: "In our linear SCM ($X = cZ + \\epsilon_X$, $Y = \\beta X + cZ + \\epsilon_Y$), under what condition does passive regression exhibit Simpson's sign reversal relative to true causality?",
      options: [
        "When the backdoor confounding term $c^2/(c^2 + \\sigma_X^2)$ has opposite sign to $\\beta$ and larger magnitude than $|\\beta|$.",
        "Whenever the sample count drops below 50 passive observations.",
        "Whenever independent outcome noise $\\sigma_Y$ exceeds direct effect $|\\beta|$.",
        "Only when confounder strength $c$ equals exactly zero."
      ],
      correctIndex: 0,
      hint: "Check when ObsSlope = beta + c^2 / (c^2 + sigma_X^2) switches sign compared to beta.",
      explanation: "Because passive regression adds $+c^2/(c^2 + \\sigma_X^2)$ onto $\\beta$, a negative causal effect $\\beta < 0$ flips to a positive observed slope whenever that positive backdoor bias exceeds $|\\beta|$."
    },
    {
      id: "quiz-4",
      title: "How CITRIS Breaks Rotational Ambiguity",
      kicker: "Causal Representation Learning",
      question: "Two hidden physical variables are mixed by an unknown rotation into two sensor channels. What signal lets CITRIS recover the true unmixed causal blocks across time?",
      options: [
        "Running k-means clustering on static single-frame snapshots.",
        "Minimizing pixel reconstruction loss in a standard non-interventional autoencoder.",
        "Assuming the mixing angle is always fixed at 0 degrees.",
        "Sparse targeted temporal interventions that abruptly shift the innovation variance of one latent causal factor at a time."
      ],
      correctIndex: 3,
      hint: "Recall what changed in the CITRIS Block Assignment Matrix as you increased Intervention Rate in Step 3.",
      explanation: "Observational sequences alone suffer orthogonal rotational indeterminacy; sparse targeted interventions shift only the intervened factor's prediction-error variance, diagonalizing the assignment matrix."
    },
    {
      id: "quiz-5",
      title: "Seeing vs Doing in Autonomous Control",
      kicker: "World Models",
      question: "An autonomous controller has $\\beta = +0.60$ and strong positive confounding $c = 1.20$. Why will planning with passive expectation $E[Y \\mid X = x]$ instead of $E[Y \\mid do(X = x)]$ fail on real hardware?",
      options: [
        "Passive expectations cannot be computed efficiently on GPUs.",
        "Passive conditioning credits the action $x$ with hidden confounder gains that disappear once the controller forces $do(X = x)$ actively, causing systematic overestimation.",
        "Interventional expectations always require twice as many neural network layers.",
        "Active interventions force the direct causal slope $\\beta$ to drop to zero."
      ],
      correctIndex: 1,
      hint: "Remember the widening vertical gap between the blue and orange rings you probed in Step 4.",
      explanation: "When the controller forces action $X = x$, it breaks the link from hidden $Z$ into $X$, so real outcomes follow $\\beta x$ rather than the confounded passive slope $(\\beta + c^2/(c^2 + \\sigma_X^2)) x$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Structural Causal Models as Functional Mechanisms",
      category: "theory",
      markdown: "A **Structural Causal Model (SCM)** is a tuple $(\\mathcal{U}, \\mathcal{V}, \\mathcal{F}, P(\\mathcal{U}))$ specifying exogenous noise variables $\\mathcal{U}$, endogenous observed variables $\\mathcal{V}$, and deterministic structural assignments $V_i := f_i(\\text{PA}_i, U_i)$. Notice the asymmetric assignment symbol `:=` rather than algebraic equality `=`: it encodes physical directionality, specifying how nature computes $Y$ from $X$ and $Z$, not how to invert $Y$ to solve for $X$.",
      formula: "Z := \\epsilon_Z, \\qquad X := cZ + \\epsilon_X, \\qquad Y := \\beta X + cZ + \\epsilon_Y",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Exact Algebraic Derivation of Confounding Bias",
      category: "theory",
      markdown: "With independent zero-mean noise $\\operatorname{Var}(Z) = 1$ and $\\operatorname{Var}(\\epsilon_X) = \\sigma_X^2 = 0.36$, we have $\\operatorname{Var}(X) = c^2 + \\sigma_X^2$ and $\\operatorname{Cov}(X, Y) = \\beta\\operatorname{Var}(X) + c\\operatorname{Cov}(X, Z) = \\beta(c^2 + \\sigma_X^2) + c^2$. Dividing gives the exact ordinary least-squares slope $\\operatorname{Cov}(X, Y)/\\operatorname{Var}(X) = \\beta + c^2/(c^2 + \\sigma_X^2)$. Whenever $\\beta < 0$ and $c^2 > |\\beta|\\sigma_X^2 / (1 - |\\beta|)$, Simpson's sign reversal occurs deterministically.",
      formula: "\\frac{\\operatorname{Cov}(X, Y)}{\\operatorname{Var}(X)} = \\beta + \\frac{c^2}{c^2 + \\sigma_X^2} \\neq \\beta",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Backdoor Adjustment Formula and Truncated Factorization",
      category: "theory",
      markdown: "In Pearl's causal hierarchy, intervening via $do(X = x)$ replaces the factor $P(X \\mid \\text{PA}_X)$ in the joint Markov factorization with a point mass $\\delta(X - x)$, yielding the **truncated factorization**. When confounder $Z$ is observed (blocking every backdoor path from $X$ to $Y$ without containing descendants of $X$), integrating over the marginal $P(Z)$ recovers the exact interventional distribution via the **backdoor adjustment formula** without running physical experiments.",
      formula: "P(y \\mid do(x)) = \\int P(y \\mid x, z)\\, P(z)\\, dz",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Temporal Causal Factorizations in CITRIS",
      category: "architecture",
      markdown: "Lippe et al. (2022) introduced **CITRIS** for temporal causal representation learning, modeling high-dimensional observations $x_t = g(z_t)$ generated by latent causal variables whose transitions factorize conditionally given the previous step and binary intervention targets $I_t$: $p(z_t \\mid z_{t-1}, I_t) = \\prod_{i=1}^d p(z_{i,t} \\mid z_{\\text{pa}(i), t-1}, I_{i,t})$. By pairing a variational autoencoder with a target-conditioned prior, CITRIS separates each intervened factor up to blockwise invertible reparameterizations.",
      formula: "p(z_t \\mid z_{t-1}, I_t) = \\prod_{i=1}^d p(z_{i,t} \\mid z_{\\text{pa}(i), t-1}, I_{i,t})",
      citations: ["lippe2022citris"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Invariant Mechanisms and Out-of-Distribution World Models",
      category: "systems",
      markdown: "A core principle of causal ML is **Independent Causal Mechanisms (ICM)**: changing one physical mechanism (like intervening on a robot joint or moving to a new friction surface) leaves all other mechanisms untouched. World models built on entangled pixels break under distribution shift because correlations between unrelated objects change across environments. Disentangled causal latent blocks allow sparse adaptation and reliable counterfactual rollouts across novel tasks.",
      formula: "\\min_\\theta \\max_{e \\in \\mathcal{E}} \\mathcal{R}^e(\\theta), \\qquad P^e(V) = \\prod_i P^e(V_i \\mid \\text{PA}_i)",
      citations: ["lippe2022citris", "ha2018", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Randomized Controlled Trials as Physical Graph Mutilation",
      category: "systems",
      markdown: "In `step-1`, reducing $c \\to 0$ eliminates confounding in the data-generating process itself. In real medicine and robotics where hidden confounders $Z$ cannot be turned off, engineers instead run **Randomized Controlled Trials (RCTs)** or active exploration policies that draw $X \\sim P_{\\text{rand}}(X)$ independently of $Z$. Randomization physically sets the arrow $Z \\to X$ to zero, guaranteeing $\\operatorname{Cov}(X, Z) = 0$ and making ordinary regression unbiased even when strong confounders still act on $Y$.",
      formula: "X \\perp\\!\\!\\!\\perp Z \\implies \\frac{\\operatorname{Cov}(X, Y)}{\\operatorname{Var}(X)} = \\beta + \\frac{c\\operatorname{Cov}(X, Z)}{\\operatorname{Var}(X)} = \\beta",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why Conditioning on a Collider Creates Bias Instead of Fixing It",
      category: "theory",
      markdown: "An essential warning alongside backdoor adjustment: conditioning on a **confounder** ($X \\leftarrow Z \\to Y$) blocks spurious correlation, yet conditioning on a **collider** ($X \\to C \\leftarrow Y$, a shared effect of treatment and outcome) *opens* a spurious path and creates selection bias where none existed (Berkson's paradox). Consequently, blindly throwing every recorded feature into a regression model can worsen causal bias unless you inspect the underlying DAG first.",
      formula: "X \\perp\\!\\!\\!\\perp Y \\text{ in } (X \\to C \\leftarrow Y), \\quad \\text{yet } X \\not\\perp\\!\\!\\!\\perp Y \\mid C",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Confounding-by-Indication in Robotics and Offline RL",
      category: "systems",
      markdown: "In offline reinforcement learning and imitation learning, **confounding-by-indication** happens whenever a human demonstrator reacts to cues missing from the robot's sensor state (such as noticing slippery glare on the floor and braking hard). A naive behavioral-cloning policy trained on passive logs sees braking strongly correlated with skidding and can learn the exact wrong causal sign, mirroring Simpson's paradox in `step-2` unless unobserved confounders are recorded or resolved via online intervention.",
      formula: "\\mathbb{E}[R \\mid a] = \\int \\mathbb{E}[R \\mid a, z]\\, P(z \\mid a)\\,dz \\neq \\int \\mathbb{E}[R \\mid a, z]\\, P(z)\\,dz = \\mathbb{E}[R \\mid do(a)]",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Nonlinear ICA Impossibility and Temporal Identifiability",
      category: "theory",
      markdown: "Classic Independent Component Analysis (Hyvarinen and Oja 2000) proves that linear mixtures of **Gaussian** independent sources are strictly unidentifiable because any orthogonal rotation preserves the isotropic Gaussian density $p(z) \\propto \\exp(-\\frac{1}{2}\\|z\\|^2)$. For arbitrary nonlinear observation maps $x = g(z)$, unsupervised disentanglement from i.i.d. frames is provably impossible without auxiliary structure such as non-stationarity, temporal transitions, or known intervention targets as in CITRIS.",
      formula: "z' = Qz,\\; Q^\\top Q = I \\implies p(z') = p(z) \\text{ for } z \\sim \\mathcal{N}(0, I)",
      citations: ["hyvarinen2000ica", "lippe2022citris"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Variance-Shift Ratios and Minimal-Causal-Variables in CITRIS",
      category: "architecture",
      markdown: "In CITRIS, each latent dimension $z_k$ is assigned to one causal factor (or to an unintervened noise block) via a learned Gumbel-Softmax assignment matrix $\\psi$. When intervention target $I_i = 1$ fires with probability $p_{\\text{int}}$, the excess innovation variance $\\Delta \\text{Var}_i(I_i)$ over unintervened steps creates a clean statistical signature separating factor $i$ from factor $j$. Higher intervention rates improve finite-sample signal-to-noise, pushing the assignment matrix toward an exact permutation.",
      formula: "A_{ij} = \\frac{\\Delta \\text{Var}_i(I_j)}{\\sum_{k=1}^d \\Delta \\text{Var}_i(I_k)} \\xrightarrow{p_{\\text{int}} \\uparrow} \\delta_{ij}",
      citations: ["lippe2022citris"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Three Rungs of Pearl's Causal Ladder",
      category: "theory",
      markdown: "Judea Pearl organizes causal reasoning into three strictly nested rungs: **Rung 1 (Association)** computes passive conditionals $P(Y \\mid X = x)$ from data alone; **Rung 2 (Intervention)** computes active policy outcomes $P(Y \\mid do(X = x))$ via graph mutilation; and **Rung 3 (Counterfactuals)** asks retrospective 'what if' questions $P(Y_{x'} \\mid X = x, Y = y)$ by abducting individual noise realizations $\\epsilon$ before modifying the mechanism. Step 4 contrasts Rung 1 against Rung 2 directly.",
      formula: "\\text{Rung 1: } P(y \\mid x) \\;\\subset\\; \\text{Rung 2: } P(y \\mid do(x)) \\;\\subset\\; \\text{Rung 3: } P(y_{x'} \\mid x, y)",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Linear Scaling of Policy Misspecification Error",
      category: "systems",
      markdown: "In `step-4`, the absolute prediction gap between passive conditioning and active intervention grows linearly with action magnitude: $|E[Y \\mid X = x] - E[Y \\mid do(X = x)]| = \\frac{c^2}{c^2 + \\sigma_X^2} |x|$. Because optimization algorithms deliberately push actions $x$ toward extreme values where predicted reward looks highest, a confounded world model suffers its worst hallucination precisely at the actions a planner selects (a causal form of reward hacking).",
      formula: "\\left|E[Y \\mid X = x] - E[Y \\mid do(X = x)]\\right| = \\frac{c^2}{c^2 + \\sigma_X^2} |x|",
      citations: ["lippe2025uvadlc", "lippe2022citris"]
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
