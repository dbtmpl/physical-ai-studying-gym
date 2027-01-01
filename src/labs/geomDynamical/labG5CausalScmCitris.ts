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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Causal SCMs & CITRIS",
      body: "Passive sensor logs often make helpful control actions look harmful whenever an unobserved external factor drives both. In this lab, you will explore **Structural Causal Models (SCMs)**, see how hidden confounders flip passive regression signs through Simpson's paradox, apply Pearl's `do`-operator to isolate true physics, and use targeted temporal interventions in **CITRIS** to untangle mixed latent factors. We care because robot controllers and world models trained on passive logs hallucinate bad actions unless they separate seeing from doing.",
      callout: "Observational confounding versus Pearl's do-operator, Simpson sign reversal, and CITRIS temporal causal identifiability.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Correlation vs Causation",
      title: "Observational Confounding in Causal Graphs",
      body: "Picture delivery-robot telemetry where faster cooling-fan speed $X$ correlates with hotter motors $Y$ because a hidden summer heatwave $Z$ drives both. A shared cause $Z$ affecting both action $X$ and outcome $Y$ is a **confounder**. We write the directional physics as an **SCM**: $X := cZ + \\epsilon_X$ and $Y := \\beta X + cZ + \\epsilon_Y$, where $\\beta = -0.60$ is true cooling, $c$ is confounder strength, and $\\epsilon_X, \\epsilon_Y$ are independent zero-mean noise terms (with $\\sigma_X = 0.60$).\n\nLook at both panels right now. On the left, blue passive telemetry tilts upward (`Obs Slope = +0.17`), while orange active cooling tests slope downward at `-0.60` (`Do Slope`). On the right, the **directed acyclic graph (DAG)** draws the three causal arrows $Z \\to X$, $Z \\to Y$, and $X \\to Y$ above both slope bars. Next, we derive the exact sign-reversal formula.",
      callout: "An SCM separates directional physics ($Y := \\beta X + cZ + \\epsilon_Y$) from passive correlation blended with hidden common causes.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-2",
      kicker: "Simpson's Paradox",
      title: "Sign Reversal from Confounder Bias",
      body: "Slide 1 showed passive blue telemetry tilting opposite to orange cooling physics. Look at the right-hand DAG: the fork $X \\leftarrow Z \\to Y$ (an open path analyzed via d-separation in [Lab M.5](#lab=graphical-models-dsep-belief-prop)) opens a **backdoor path** linking fan speed and motor heat through hidden heatwave $Z$.\n\nRegressing $Y$ on $X$ in passive logs gives $\\text{ObsSlope} = \\operatorname{Cov}(X, Y)/\\operatorname{Var}(X) = \\beta + \\frac{c^2}{c^2 + \\sigma_X^2}$. Notice the extra term $\\frac{c^2}{c^2 + \\sigma_X^2}$ (**confounding bias**): let's gut-check both extremes. When $c = 0$, bias is `0` and passive matches $\\beta$; as $c$ grows large, bias climbs toward `+1.0`.\n\nRight now at $c = 1.4$, `+0.84` backdoor bias overwhelms $\\beta = -0.60$, flipping blue `Obs Slope` to `+0.24` while orange `Do Slope` stays at `-0.60`. That **Simpson's paradox** sign flip is a statistical confounding artifact of passive logs, not reversed fan physics. Next, we cut the backdoor path with Pearl's `do`-operator.",
      callout: "Passive regression adds backdoor bias $+c^2/(c^2 + \\sigma_X^2)$ onto $\\beta$, reversing apparent sign whenever bias exceeds $|\\beta|$.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.4, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-3",
      kicker: "Pearl's do-Operator",
      title: "Graph Mutilation and Interventional Distributions",
      body: "Slide 2 showed how backdoor bias flips passive slopes into dangerous control advice. Look at the vertical dashed purple probe at $X = 1.00$ on the left scatter plot right now, crossing two hollow rings.\n\nThe blue ring marks **passive conditioning** $E[Y \\mid X = x] = (\\beta + \\frac{c^2}{c^2 + \\sigma_X^2}) x$: observing the thermostat pick $x$ leaks clues about ambient heat $Z$. The orange ring marks **active intervention** $E[Y \\mid do(X = x)] = \\beta x$: overriding the thermostat to force $X = x$.\n\nPearl formalized overriding a variable with the **do-operator**, which performs **graph mutilation**: it deletes every incoming parent arrow into $X$ (cutting $Z \\to X$) while keeping downstream physics $X \\to Y$ intact. Because a forced action carries zero information about hidden $Z$, backdoor bias vanishes cleanly and exposes true cooling physics. Next, we move from labeled variables $(X, Y)$ to mixed latent sensor streams.",
      callout: "Pearl's $do(X = x)$ severs incoming arrows into $X$, isolating $E[Y \\mid do(X = x)] = \\beta x$ from passive conditioning $E[Y \\mid X = x]$.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Latent Temporal Factors",
      title: "CITRIS Causal Blocks from Interventions",
      body: "Slides 1 through 3 assumed separate readings of fan speed $X$ and heat $Y$, yet robots often observe pixels or rotated multi-axis sensors $(x_1, x_2)$ mixing latent physical factors $(z_1, z_2)$. On the left heatmap, nonzero off-diagonal `corr(x1, x2)` shows that mixing.\n\nFrom passive data alone, any orthogonal rotation $z' = Qz$ ($Q^\\top Q = I$) leaves isotropic Gaussian densities unchanged (echoing [Lab M.6](#lab=em-variational-inference-ppca)), locking every cell of the assignment matrix at `0.50`.\n\n**CITRIS (Causal Identifiability through Interventions)** breaks rotational ambiguity by tracking **innovation variance** $\\Delta\\text{Var}_i(I_j)$, the sudden jump in prediction-error variance of $z_t - \\hat{z}_t$ when binary intervention target $I_j$ nudges actuator $j$. Comparing normalized shifts $A_{ij} = \\Delta\\text{Var}_i(I_j) / \\sum_k \\Delta\\text{Var}_i(I_k)$ locks each latent block onto the green diagonal on the right. Next, we see why disentangled causal blocks matter for planning.",
      callout: "Sparse single-factor interventions spike one factor's innovation variance at a time, breaking orthogonal rotational ambiguity.",
      presetPatch: { view: "citris", interventionRate: 0.5, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    },
    {
      id: "intro-5",
      kicker: "World Models",
      title: "Causal Representations for Reliable Planning",
      body: "Slide 4 showed how sparse temporal interventions diagonalize CITRIS latent assignments. Why does causal disentanglement matter so much for embodied world models? Under the principle of **Independent Causal Mechanisms (ICM)**, a world's joint distribution splits into modular physical laws $P^e(V) = \\prod_i P^e(V_i \\mid \\text{PA}_i)$, so intervening on one mechanism leaves unrelated mechanisms untouched.\n\nWhen a world model plans inside an entangled pixel latent space, commanding one joint causes spurious hallucinated motion across unrelated objects.\n\nOn the right panel at intervention rate `0.60`, the green diagonal climbs near `0.90` (**Identifiability** `0.90`, **Entanglement** `0.10`), ensuring each latent block tracks one genuine physical variable cleanly. Identifiable causal blocks anchor reliable counterfactual rollouts in video world models ([Lab 4.7](#lab=genie-lam-cosmos-jepa-internals)). Next, you take the controls.",
      callout: "Modular causal blocks enforce Independent Causal Mechanisms so actions update only their true physical descendants during planning.",
      presetPatch: { view: "citris", interventionRate: 0.6, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Eliminating Confounding Bias",
      body: "Slide 1 introduced the motor-cooling SCM with true cooling effect $\\beta = -0.60$ and strong ambient heatwave confounding ($c = 1.10$). On the left scatter plot right now, passive blue logs tilt upward (`Obs Slope = +0.17`) while orange interventional dots slope downward (`Do Slope = -0.60`), driven by positive backdoor bias along the bright orange fork $X \\leftarrow Z \\to Y$.\n\nA student inspects this mismatch and claims that passive observational regression can *never* align closely with active interventional physics in an SCM unless the true causal effect $\\beta$ is zero.\n\nHolding $\\beta = -0.60$ fixed, falsify their claim by finding the structural confounding regime where backdoor bias nearly vanishes and both slopes closely agree.",
      tryPrompt: "Holding true cooling $\\beta = -0.60$, falsify the never-agrees claim by finding the structural regime where backdoor bias nearly vanishes and both slopes align.",
      presetPatch: { view: "scm", causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0, interventionRate: 0.0 },
      visibleControls: ["confounderStrength", "causalBeta", "doX"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "You just falsified the claim and found the exact condition where passive regression matches causality. In the linear SCM, $\\text{ObsSlope} = \\beta + \\frac{c^2}{c^2 + \\sigma_X^2}$.\n\nDriving confounder strength $c \\le 0.25$ shrinks the additive backdoor fraction below `0.15` (and to exact `0` at $c = 0$), bringing passive `Obs Slope` cleanly into alignment with `Do Slope = -0.60`. In real engineering where external confounders like weather cannot be dialed down, randomized controlled trials achieve the exact same math by forcing $\\operatorname{Cov}(X, Z) = 0$.",
      takeaway: "Passive regression matches causal effect if and only if backdoor confounding vanishes (either naturally or via randomization).",
      goal: {
        prompt: "Falsify the never-agrees claim in SCM view by reaching a low-confounding regime where passive and interventional slopes closely align.",
        hint: "In $\\text{ObsSlope} = \\beta + \\frac{c^2}{c^2 + \\sigma_X^2}$, what happens to the discrepancy between `Obs Slope` and `Do Slope` as confounder strength $c$ approaches zero?",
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
        question: "In the linear SCM with true cooling $\\beta = -0.60$ and independent fan noise $\\sigma_X = 0.60$ ($\\sigma_X^2 = 0.36$), suppose moderate heatwave confounding acts with strength $c = 0.60$. What exact slope does ordinary least squares estimate on passive logs?",
        options: [
          "`-0.60`, because moderate confounding $c = \\sigma_X$ cancels out completely.",
          "`-0.10`, because backdoor bias equals $0.36 / (0.36 + 0.36) = +0.50$, shifting `-0.60` up to `-0.10`.",
          "`+0.60`, because confounding always multiplies $\\beta$ by `-1`.",
          "`-1.10`, because positive confounding makes the negative slope steeper."
        ],
        correctIndex: 1,
        hint: "Substitute $\\beta = -0.60$, $c^2 = 0.36$, and $\\sigma_X^2 = 0.36$ into $\\beta + c^2/(c^2 + \\sigma_X^2)$?",
        explanation: "With $c^2 = 0.36$ and $\\sigma_X^2 = 0.36$, the backdoor bias is $0.36 / 0.72 = +0.50$. Adding `+0.50` onto $\\beta = -0.60$ yields an observational slope of `-0.10`, masking `83%` of the fan's true cooling power."
      }
    },
    {
      id: "step-2",
      title: "Inducing Simpson's Sign Reversal",
      body: "Step 1 showed passive logs agreeing with causal physics once confounding vanishes. Right now we start completely unconfounded ($c = 0.00$, muted dashed arrows from $Z$) with true cooling $\\beta = -0.50$, so both blue `Obs Slope` and orange `Do Slope` read `-0.50`.\n\nAn engineer sees that $\\beta = -0.50$ is strongly negative and argues that adding an unobserved positive common cause $Z$ can at worst pull the passive slope partway toward zero, never flipping `Obs Slope` firmly positive (past `+0.25`) while cooling physics stays at `-0.50`.\n\nFalsify their bounded-drift claim by inducing **Simpson's sign reversal**.",
      tryPrompt: "Falsify the no-sign-flip claim at $\\beta = -0.50$ by reaching a confounding regime where Simpson's paradox flips the passive slope firmly positive.",
      presetPatch: { view: "scm", causalBeta: -0.5, confounderStrength: 0.0, doX: 1.0, interventionRate: 0.0 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Backdoor Paths",
          title: "When Association Inverts Causation",
          body: "Step 1 confirmed that passive logs match causal physics when $c = 0$. In real fleets and clinics, however, safety fixes like cooling fans or ICU treatments fire hardest during the worst external conditions, opening a strong backdoor fork $X \\leftarrow Z \\to Y$.\n\nBecause passive regression adds $+c^2/(c^2 + \\sigma_X^2)$ onto $\\beta$, sign reversal happens deterministically whenever $\\frac{c^2}{c^2 + \\sigma_X^2} > |\\beta|$ (equivalently $c^2 > \\frac{|\\beta|\\sigma_X^2}{1 - |\\beta|}$). Once crossed, passive logs make a genuinely helpful mechanism look harmful.",
          callout: "Simpson's sign reversal occurs deterministically whenever backdoor bias $c^2/(c^2 + \\sigma_X^2)$ surpasses $|\\beta|$."
        }
      ],
      visibleControls: ["confounderStrength", "causalBeta"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "You just falsified the no-sign-flip claim and triggered Simpson's paradox in a continuous SCM. Because the backdoor bias $c^2 / (c^2 + 0.36)$ approaches `+1.0` as $c$ grows, crossing $c = 0.60$ already exceeds `0.50` and flips passive sign, and by $c \\ge 1.10$ bias exceeds `+0.77` so `Obs Slope` climbs past `+0.27` while `Do Slope` stays true at `-0.50`.\n\nKeep one key DAG caveat in mind: while conditioning on an observed confounder $Z$ blocks this bias, blindly conditioning on a downstream **collider** ($X \\to C \\leftarrow Y$) opens a new spurious path (Berkson's paradox).",
      takeaway: "Strong backdoor confounding can invert the apparent sign of passive trends, yet adjusting blindly for colliders creates fresh bias.",
      goal: {
        prompt: "Falsify the no-sign-flip claim in SCM view by inducing strong Simpson's sign reversal (`Obs Slope` firmly positive while $\\beta < 0$).",
        hint: "In $\\text{ObsSlope} = -0.50 + \\frac{c^2}{c^2 + 0.36}$, how large must confounder strength $c$ become for the positive bias fraction to exceed `0.75` and push `Obs Slope` past `+0.25`?",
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
        question: "Trying to eliminate confounding bias from fleet logs, a data scientist conditions their regression on *every* column in the database, including a binary overheating-alarm flag $C$ triggered jointly by high fan draw $X$ and high motor heat $Y$ ($X \\to C \\leftarrow Y$). What goes wrong?",
        options: [
          "Nothing: conditioning on extra variables can only reduce bias, never increase it.",
          "Variable $C$ is a **collider** (common effect of $X$ and $Y$); conditioning on it *opens* a spurious path between $X$ and $Y$ and injects Berkson selection bias.",
          "Conditioning on $C$ automatically performs Pearl's graph mutilation $do(X)$.",
          "Variable $C$ converts the DAG into a cyclic graph with infinite variance."
        ],
        correctIndex: 1,
        hint: "Contrast d-separation on a fork $X \\leftarrow Z \\to Y$ versus a collider $X \\to C \\leftarrow Y$ when you condition on the middle node?",
        explanation: "A collider $X \\to C \\leftarrow Y$ blocks correlation passively, yet conditioning on $C$ explains away one cause given the other and creates spurious dependence between $X$ and $Y$. Safe adjustment requires checking the DAG rather than adding every variable blindly."
      }
    },
    {
      id: "step-3",
      title: "CITRIS Temporal Causal Identifiability",
      body: "Steps 1 and 2 worked with directly observed variables $(X, Y)$. Now we are in **CITRIS Temporal** view, where two hidden physical factors $(z_1, z_2)$ are mixed into sensors $(x_1, x_2)$ (nonzero off-diagonal `corr(x1, x2)` on the left). With `Intervention Rate = 0.00`, every cell in the right **CITRIS Block Assignment Matrix** sits stuck at `0.50` (`Identifiability = 0.50`, `Entanglement = 0.50`).\n\nA researcher argues that because $z_1$ and $z_2$ evolve independently over time, pure observational dynamics suffice and targeted interventions cannot push Identifiability above `0.50`.\n\nFalsify their passive-only claim by finding an interventional regime that diagonalizes the assignment matrix and lifts **Identifiability** into the green zone (at least `0.75`).",
      tryPrompt: "Falsify the passive-only claim in CITRIS Temporal view by finding a targeted-intervention regime that diagonalizes the assignment matrix and lifts Identifiability to at least `0.75`.",
      presetPatch: { view: "citris", interventionRate: 0.0, mixAngle: 0.65, causalBeta: -0.6, confounderStrength: 1.1, doX: 1.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Latent Causal Blocks",
          title: "How CITRIS Untangles Mixed Temporal Streams",
          body: "Steps 1 and 2 assumed treatment $X$ and outcome $Y$ were observed separately. When sensors mix independent Gaussian factors $(z_1, z_2)$ by an unknown rotation, passive frames suffer rotational ambiguity ($p(Qz) = p(z)$ for any orthogonal $Q$, echoing [Lab M.6](#lab=em-variational-inference-ppca)).\n\n**CITRIS** breaks that tie across time using targeted interventions $I_t$: whenever binary target $I_i = 1$ nudges factor $i$, only factor $i$'s **innovation variance** $\\Delta\\text{Var}_i(I_i)$ jumps abruptly. The normalized variance-shift ratio $A_{ij} = \\Delta\\text{Var}_i(I_j)/\\sum_k \\Delta\\text{Var}_i(I_k)$ concentrates on the diagonal and isolates each latent block.",
          callout: "Selective single-factor interventions break orthogonal rotation symmetry by shifting one factor's innovation variance at a time."
        }
      ],
      visibleControls: ["view", "interventionRate"],
      visibleLayers: ["citris"],
      focusHandles: ["citris-handle"],
      whyExplanation: "You just falsified the passive-only claim and broke rotational ambiguity with temporal interventions. Because each binary intervention $I_i$ selectively boosts the innovation variance of factor $i$ while leaving unintervened factors quieter, frequent targeted interventions (`rate >= 0.40`) concentrate assignment weights onto the green diagonal and lift Identifiability from `0.50` past `0.89`.\n\nTwo honest limitations remain: CITRIS identifies factors only up to invertible blockwise reparameterizations, and it needs distinct intervention targets (if $I_1$ and $I_2$ always fire together, their blocks stay entangled).",
      takeaway: "Sparse single-factor interventions break rotational ambiguity via innovation-variance shifts, identifying latent causal blocks up to blockwise reparameterization.",
      goal: {
        prompt: "Falsify the passive-only claim in CITRIS Temporal view by reaching a targeted-intervention regime where Identifiability enters the green zone (at least `0.75`).",
        hint: "In $A_{ij} = \\Delta\\text{Var}_i(I_j)/\\sum_k \\Delta\\text{Var}_i(I_k)$, how does increasing the frequency of single-factor interventions affect the finite-sample contrast between diagonal and off-diagonal cells?",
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
        question: "Suppose an agent intervenes frequently (`rate = 0.60`), yet every single intervention always perturbs *both* latent factors $z_1$ and $z_2$ simultaneously by the exact same variance jump ($I_1 \\equiv I_2$). What happens to CITRIS identifiability?",
        options: [
          "Identifiability stays stuck at `0.50`, because simultaneous identical interventions preserve orthogonal symmetry between $z_1$ and $z_2$ and produce identical variance shifts across both rows.",
          "Identifiability jumps to `1.00` because total intervention energy doubled.",
          "Identifiability drops to `0.00` because simultaneous interventions flip the sign of mixing angle $\\theta$.",
          "CITRIS still separates $z_1$ and $z_2$ cleanly as long as `rate >= 0.40`."
        ],
        correctIndex: 0,
        hint: "If $I_1$ and $I_2$ always fire together with identical variance jump, can the ratio $\\Delta\\text{Var}_i(I_1) / (\\Delta\\text{Var}_i(I_1) + \\Delta\\text{Var}_i(I_2))$ ever deviate from `0.50`?",
        explanation: "CITRIS relies on *selective* interventions that break symmetry between factors. If two factors are always intervened upon identically together, they form a single unseparated minimal causal block and remain rotationally ambiguous (`0.50`)."
      }
    },
    {
      id: "step-4",
      title: "Probing Interventional Divergence",
      body: "Step 3 used targeted interventions to disentangle latent variables over time. Returning to **SCM Confounding** view, we now test a positive direct effect ($\\beta = +0.60$) paired with strong positive confounding ($c = 1.20$), so there is NO Simpson sign reversal. At the current vertical purple probe ($X = -0.50$), `Observed E[Y|X] = -0.70` and `Causal E[Y|do(X)] = -0.30` differ by `0.40`.\n\nA control engineer notices both slopes share the same positive sign and claims the prediction gap between passive conditioning and active intervention stays safely small (around `0.40`) even when the policy commands bold positive actions.\n\nFalsify their claim by probing the strong positive action regime and measuring how wide the vertical gap between `E[Y|X]` and `E[Y|do(X)]` grows.",
      tryPrompt: "Falsify the small-gap claim in SCM Confounding view by probing the strong positive action regime and exposing how widely $E[Y \\mid X]$ and $E[Y \\mid do(X)]$ diverge.",
      presetPatch: { view: "scm", causalBeta: 0.6, confounderStrength: 1.2, doX: -0.5, interventionRate: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Counterfactual Divergence",
          title: "Passive Conditioning vs Active Policy Predictions",
          body: "Step 3 disentangled latent factors using selective interventions. Returning to the single-step SCM, even when passive and causal slopes share the same sign ($\\beta = +0.60, c = 1.20$), mistaking seeing for doing still corrupts control decisions.\n\nPassive conditioning predicts $E[Y \\mid X = x] = (\\beta + \\frac{c^2}{c^2 + \\sigma_X^2})x$, while active intervention gives $E[Y \\mid do(X = x)] = \\beta x$. Their planning gap grows linearly with action magnitude: $|E[Y \\mid X = x] - E[Y \\mid do(X = x)]| = \\frac{c^2}{c^2 + \\sigma_X^2}|x|$. Next, test how badly bold commands amplify that gap.",
          callout: "The planning error $|E[Y \\mid X = x] - E[Y \\mid do(X = x)]| = \\frac{c^2}{c^2 + \\sigma_X^2}|x|$ scales linearly with action magnitude $|x|$."
        }
      ],
      visibleControls: ["view", "doX", "confounderStrength", "causalBeta"],
      visibleLayers: ["scm"],
      focusHandles: ["scm-handle"],
      whyExplanation: "You just falsified the bounded-gap claim and quantified causal policy misspecification. At $c = 1.20$ and $\\sigma_X = 0.60$, backdoor inflation adds `+0.80` onto $\\beta = +0.60$, so passive conditioning predicts `1.40x` while active hardware delivers only `0.60x`. That creates an error of `0.80|x|` that doubles to `0.80` at $x = +1.0$ and triples to `1.20` at $x = +1.5$.\n\nIn RL and world-model planning, this triggers a sharp systems hazard: optimizers deliberately choose extreme actions $x$ where an observational model hallucinates the largest phantom reward.",
      takeaway: "Observational planning error scales linearly with action magnitude |x|, making extreme optimizer-chosen actions suffer the worst causal hallucinations.",
      goal: {
        prompt: "Falsify the small-gap claim in SCM Confounding view by probing the strong positive action regime to expose the widening gap between $E[Y \\mid X]$ and $E[Y \\mid do(X)]$.",
        hint: "In $|E[Y \\mid X = x] - E[Y \\mid do(X = x)]| = 0.80|x|$, what happens to the vertical gap between the hollow blue and orange rings when probe $x$ moves into strong positive territory ($x \\ge +1.0$)?",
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
        question: "With $\\beta = +0.60$, confounder $c = 1.20$, and $\\sigma_X = 0.60$ ($\\sigma_X^2 = 0.36$), an RL planner uses a passive world model $E[Y \\mid X = x]$ to command a bold action $do(X = +1.50)$. How much phantom reward does the passive model hallucinate above the true interventional outcome?",
        options: [
          "`+0.36`, because backdoor bias equals $\\sigma_X^2$ independent of $x$.",
          "`+1.20`, because passive predicts $(0.60 + 0.80)(1.50) = +2.10$ whereas active intervention delivers only $0.60(1.50) = +0.90$.",
          "`0.00`, because $\\beta > 0$ prevents Simpson's sign reversal and removes bias.",
          "`+0.90`, because active intervention always yields `0.00` when confounding is present."
        ],
        correctIndex: 1,
        hint: "Compute the backdoor bias slope $c^2/(c^2 + \\sigma_X^2) = 1.44/(1.44 + 0.36)$ and multiply it by action $x = +1.50$?",
        explanation: "The backdoor bias slope is $1.44 / 1.80 = +0.80$. Multiplying by $x = +1.50$ gives a phantom surplus of $0.80 \\times 1.50 = +1.20$: the passive model expects `+2.10` while the physical robot achieves only `+0.90`."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Confounder vs Mediator vs Collider Adjustment",
      kicker: "Causal Graphs",
      question: "You want to estimate the total causal effect of action $X$ on outcome $Y$ from passive logs. Which middle variable $Z$ should you condition on via backdoor adjustment, and which two should you NOT condition on?",
      options: [
        "Condition on a collider $X \\to Z \\leftarrow Y$; do not condition on a confounder or mediator.",
        "Condition on a confounder $X \\leftarrow Z \\to Y$ to block the backdoor path; do NOT condition on a mediator $X \\to Z \\to Y$ (which blocks part of the true effect) or a collider $X \\to Z \\leftarrow Y$ (which opens Berkson selection bias).",
        "Condition on all three (`confounder`, `mediator`, and `collider`) to maximize statistical $R^2$.",
        "Condition on a mediator $X \\to Z \\to Y$ only, because forks never create correlation."
      ],
      correctIndex: 1,
      hint: "Trace what conditioning on $Z$ does to the path between $X$ and $Y$ in each of the three motifs: fork, chain, and collider?",
      explanation: "Backdoor adjustment blocks spurious non-causal forks ($X \\leftarrow Z \\to Y$) while avoiding descendants of $X$: conditioning on a mediator erases the indirect causal effect, and conditioning on a collider induces spurious dependence."
    },
    {
      id: "quiz-2",
      title: "Truncated Factorization Under Pearl's do-Operator",
      kicker: "Interventions",
      question: "A 3-node causal system has joint distribution $P(Z, X, Y) = P(Z)\\, P(X \\mid Z)\\, P(Y \\mid X, Z)$. When an agent forces $do(X = x_0)$, how does the mutilated joint distribution transform, and why does that yield the backdoor adjustment formula?",
      options: [
        "It replaces $P(Y \\mid X, Z)$ with a point mass at $x_0$ while keeping $P(X \\mid Z)$ intact.",
        "It replaces $P(Z)$ with $P(Z \\mid X = x_0)$, weighting hot weather days more heavily.",
        "It replaces $P(X \\mid Z)$ with $\\delta(X - x_0)$, giving $P(y \\mid do(x_0)) = \\int P(y \\mid x_0, z)\\, P(z)\\, dz$ weighted by the unconditioned marginal $P(z)$ rather than $P(z \\mid x_0)$.",
        "It deletes variable $Z$ from $P(Y \\mid X, Z)$ so weather no longer heats the motor physically."
      ],
      correctIndex: 2,
      hint: "Which single conditional factor in $P(Z)\\,P(X \\mid Z)\\,P(Y \\mid X, Z)$ describes the mechanism determining $X$ that gets overridden by $do(X = x_0)$?",
      explanation: "Graph mutilation replaces only the intervened mechanism $P(X \\mid Z)$ with $\\delta(X - x_0)$, leaving $P(Z)$ and $P(Y \\mid X, Z)$ untouched; marginalizing $Z$ over $P(Z)$ (instead of $P(Z \\mid X = x_0)$) eliminates backdoor bias."
    },
    {
      id: "quiz-3",
      title: "Exact Threshold for Simpson's Sign Reversal",
      kicker: "Simpson's Paradox",
      question: "In the SCM $X := cZ + \\epsilon_X$, $Y := \\beta X + cZ + \\epsilon_Y$ with $\\sigma_X = 0.60$ ($\\sigma_X^2 = 0.36$) and true cooling $\\beta = -0.50$, at what minimum confounder strength $c > 0$ does passive `Obs Slope` cross zero and begin exhibiting Simpson's sign reversal?",
      options: [
        "At $c = 0.60$, where backdoor bias $c^2/(c^2 + 0.36) = 0.36/0.72 = +0.50$ cancels $\\beta = -0.50$ exactly.",
        "At $c = 0.50$, because sign reversal always starts when $c = |\\beta|$ regardless of $\\sigma_X$.",
        "At $c = 0.36$, because sign reversal requires $c > \\sigma_X^2$.",
        "Never, because $c^2/(c^2 + 0.36)$ is always strictly smaller than `0.50`."
      ],
      correctIndex: 0,
      hint: "Solve $-0.50 + \\frac{c^2}{c^2 + 0.36} = 0$ for $c > 0$?",
      explanation: "Setting $\\frac{c^2}{c^2 + 0.36} = 0.50$ gives $c^2 = 0.50 c^2 + 0.18 \\implies 0.50 c^2 = 0.18 \\implies c^2 = 0.36 \\implies c = 0.60$. Any $c > 0.60$ flips the passive slope strictly positive."
    },
    {
      id: "quiz-4",
      title: "Why Passive Video Autoencoders Cannot Guarantee Disentanglement",
      kicker: "Causal Representation Learning",
      question: "A team trains a standard VAE on millions of passive robot video frames and claims its latent coordinates must recover the true underlying physical factors $(z_1, z_2)$ once reconstruction loss nears zero. What theorem refutes their claim, and how does CITRIS bypass it?",
      options: [
        "VAEs cannot reconstruct `2D` images with mixing angles above `0.5` radians.",
        "Reconstruction loss always drives latent variances to zero unless $c > 1$.",
        "Pearl's do-operator forbids learning continuous latent variables from video.",
        "Nonlinear ICA / Gaussian rotational indeterminacy proves infinitely many orthogonal rotations $z' = Qz$ produce identical passive distributions; CITRIS breaks that symmetry using sparse targeted temporal interventions that shift one factor's innovation variance at a time."
      ],
      correctIndex: 3,
      hint: "If $z \\sim \\mathcal{N}(0, I)$ is rotated by any orthogonal matrix $Q$, does $p(Qz)$ differ from $p(z)$ in passive frames, and what breaks that invariance in CITRIS?",
      explanation: "Because isotropic Gaussian priors and passive observations are invariant to orthogonal rotations $Q$, unsupervised i.i.d. disentanglement is provably unidentifiable. CITRIS leverages selective temporal interventions whose distinct innovation-variance jumps uniquely identify each causal block."
    },
    {
      id: "quiz-5",
      title: "Causal Reward Hacking in Offline RL",
      kicker: "World Models",
      question: "An offline RL planner optimizes actions $x \\in [-2, +2]$ against a world model trained purely on confounded passive logs ($\\beta = +0.50$, positive backdoor bias `+0.75`). Why does the planner's worst hallucination happen at its *chosen* optimal action rather than at random actions?",
      options: [
        "Because passive world models have zero error at $x = \\pm 2$ and peak error at $x = 0$.",
        "Because the discrepancy $|E[Y \\mid X = x] - E[Y \\mid do(X = x)]| = 0.75|x|$ grows linearly with $|x|$, so maximizing the confounded model deliberately pushes $x$ to the extreme boundary `+2.0` where phantom backdoor gain is largest (`+1.50`).",
        "Because offline RL policies can only output negative actions when $\\beta > 0$.",
        "Because Pearl's Rung 3 counterfactuals require zero confounding to evaluate."
      ],
      correctIndex: 1,
      hint: "Which action $x \\in [-2, +2]$ maximizes passive prediction $1.25 x$, and how large is the backdoor hallucination $0.75|x|$ at that chosen action?",
      explanation: "Optimization exploits model bias: since passive reward `1.25x` climbs steepest toward `x = +2.0`, the planner picks the exact extreme action where the linear confounding error `0.75|x| = +1.50` is maximized, delivering only `+1.00` instead of the promised `+2.50`."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Structural Causal Models as Asymmetric Functional Mechanisms",
      category: "theory",
      markdown: "A **Structural Causal Model (SCM)** is a tuple $(\\mathcal{U}, \\mathcal{V}, \\mathcal{F}, P(\\mathcal{U}))$ specifying exogenous noise $\\mathcal{U}$, endogenous variables $\\mathcal{V}$, and deterministic structural assignments $V_i := f_i(\\text{PA}_i, U_i)$. Unlike symmetric algebraic equality `=`, the assignment operator `:=` encodes physical directionality: changing $X$ propagates into $Y$, whereas changing $Y$ does not rewrite $X$ or $Z$. When exogenous noises $U_i$ are mutually independent (**Markovian SCM**), the induced joint distribution factorizes along the DAG as $P(V) = \\prod_i P(V_i \\mid \\text{PA}_i)$.",
      formula: "Z := \\epsilon_Z, \\qquad X := cZ + \\epsilon_X, \\qquad Y := \\beta X + cZ + \\epsilon_Y",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Exact Algebraic Derivation of Confounding Bias and Reversal",
      category: "theory",
      markdown: "With independent zero-mean noise $\\operatorname{Var}(Z) = 1$ and $\\operatorname{Var}(\\epsilon_X) = \\sigma_X^2 = 0.36$, expanding moments gives $\\operatorname{Var}(X) = c^2 + \\sigma_X^2$ and $\\operatorname{Cov}(X, Y) = \\beta\\operatorname{Var}(X) + c\\operatorname{Cov}(X, Z) = \\beta(c^2 + \\sigma_X^2) + c^2$. Dividing yields the exact OLS slope $\\operatorname{Cov}(X, Y)/\\operatorname{Var}(X) = \\beta + c^2/(c^2 + \\sigma_X^2)$. Notice two subtleties: bias never exceeds `+1.0` when $Z$ enters $X$ and $Y$ with equal weight $c$, and whenever $\\beta \\in (-1, 0)$ and $c^2 > |\\beta|\\sigma_X^2 / (1 - |\\beta|)$, Simpson's sign reversal occurs deterministically regardless of sample size $N$.",
      formula: "\\frac{\\operatorname{Cov}(X, Y)}{\\operatorname{Var}(X)} = \\beta + \\frac{c^2}{c^2 + \\sigma_X^2} \\neq \\beta",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Backdoor Adjustment Formula and Truncated Factorization",
      category: "theory",
      markdown: "In Pearl's do-calculus, intervening via $do(X = x)$ replaces the single factor $P(X \\mid \\text{PA}_X)$ in the DAG factorization with a point mass $\\delta(X - x)$, producing the **truncated factorization** $P(v \\mid do(x)) = \\prod_{i \\neq X} P(v_i \\mid \\text{pa}_i)$. Whenever an observed set $Z$ satisfies the **backdoor criterion** (blocks every non-causal path into $X$ and contains no descendants of $X$), integrating against the unconditioned marginal $P(Z)$ recovers $P(y \\mid do(x))$ purely from observational data without physical experiments. When $Z$ is unobserved, frontdoor adjustment or instrumental variables are required instead.",
      formula: "P(y \\mid do(x)) = \\int P(y \\mid x, z)\\, P(z)\\, dz",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Temporal Causal Factorizations in CITRIS",
      category: "architecture",
      markdown: "Lippe et al. (2022) introduced **CITRIS** for temporal causal representation learning, modeling high-dimensional images $x_t = g(z_t)$ generated by latent causal variables whose dynamics factorize conditionally given the previous step and binary intervention targets $I_t$: $p(z_t \\mid z_{t-1}, I_t) = \\prod_{i=1}^d p(z_{i,t} \\mid z_{\\text{pa}(i), t-1}, I_{i,t})$. Pairing a variational autoencoder with a learned target-conditioned transition prior identifies **minimal causal variables** up to invertible blockwise reparameterizations without needing to know the exact functional form of $g$.",
      formula: "p(z_t \\mid z_{t-1}, I_t) = \\prod_{i=1}^d p(z_{i,t} \\mid z_{\\text{pa}(i), t-1}, I_{i,t})",
      citations: ["lippe2022citris"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Invariant Mechanisms and Out-of-Distribution World Models",
      category: "systems",
      markdown: "The **Independent Causal Mechanisms (ICM)** principle states that a physical system's causal factorization consists of autonomous modules: intervening on one mechanism (a joint actuator or friction regime) does not alter unrelated conditionals. Entangled world models fail under distribution shift because spurious pixel correlations break across environments, whereas causally disentangled latent blocks enable sparse fine-tuning (updating only the shifted module) and reliable counterfactual rollouts for out-of-distribution planning.",
      formula: "\\min_\\theta \\max_{e \\in \\mathcal{E}} \\mathcal{R}^e(\\theta), \\qquad P^e(V) = \\prod_i P^e(V_i \\mid \\text{PA}_i)",
      citations: ["lippe2022citris", "ha2018", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Randomized Controlled Trials as Physical Graph Mutilation",
      category: "systems",
      markdown: "Reducing confounder strength $c \\to 0$ removes confounding inside the environment itself. In real clinical trials and robotics where hidden confounders $Z$ (weather, patient genetics, floor glare) cannot be turned off, engineers instead deploy **Randomized Controlled Trials (RCTs)** or epsilon-greedy exploration drawing $X \\sim P_{\\text{rand}}(X)$ independently of $Z$. Randomization physically deletes the arrow $Z \\to X$, forcing $\\operatorname{Cov}(X, Z) = 0$ so ordinary regression recovers exact $\\beta$ even while $Z$ still strongly influences $Y$; the practical cost is exploration safety risk and sample budget.",
      formula: "X \\perp\\!\\!\\!\\perp Z \\implies \\frac{\\operatorname{Cov}(X, Y)}{\\operatorname{Var}(X)} = \\beta + \\frac{c\\operatorname{Cov}(X, Z)}{\\operatorname{Var}(X)} = \\beta",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why Conditioning on a Collider Creates Bias Instead of Fixing It",
      category: "theory",
      markdown: "A vital subtlety alongside backdoor adjustment: conditioning on a **confounder** ($X \\leftarrow Z \\to Y$) blocks a spurious path, yet conditioning on a **collider** ($X \\to C \\leftarrow Y$, a common effect of action and outcome) *opens* a spurious path and manufactures selection bias (**Berkson's paradox**). Similarly, conditioning on a **mediator** ($X \\to M \\to Y$) blocks part of the true causal effect. Thus throwing every available database feature into a regression model can worsen causal error unless guided by the DAG's d-separation structure.",
      formula: "X \\perp\\!\\!\\!\\perp Y \\text{ in } (X \\to C \\leftarrow Y), \\quad \\text{yet } X \\not\\perp\\!\\!\\!\\perp Y \\mid C",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Confounding-by-Indication in Robotics and Offline RL",
      category: "systems",
      markdown: "In offline reinforcement learning and behavioral cloning, **confounding-by-indication** arises whenever an expert operator reacts to cues absent from the robot's recorded state (e.g., spotting black ice ahead and braking hard). A policy trained solely on passive logs observes strong correlation between braking and skidding, potentially reversing the causal sign just like Simpson's paradox. Resolving this in deployed robots requires recording privileged state features during data collection, applying conservative offline-RL penalties, or running targeted online interventional rollouts.",
      formula: "\\mathbb{E}[R \\mid a] = \\int \\mathbb{E}[R \\mid a, z]\\, P(z \\mid a)\\,dz \\neq \\int \\mathbb{E}[R \\mid a, z]\\, P(z)\\,dz = \\mathbb{E}[R \\mid do(a)]",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Nonlinear ICA Impossibility and Temporal Identifiability",
      category: "theory",
      markdown: "Hyvarinen and Oja (2000) proved that linear mixtures of independent **Gaussian** sources are strictly unidentifiable because every orthogonal rotation $Q$ leaves the isotropic density $p(z) \\propto \\exp(-\\frac{1}{2}\\|z\\|^2)$ invariant. Worse, for arbitrary nonlinear observation maps $x = g(z)$, Locatello et al. proved that unsupervised disentanglement from i.i.d. observational frames is fundamentally impossible without inductive bias or auxiliary structure such as non-stationarity, sparse temporal transitions, or known intervention targets as exploited in CITRIS.",
      formula: "z' = Qz,\\; Q^\\top Q = I \\implies p(z') = p(z) \\text{ for } z \\sim \\mathcal{N}(0, I)",
      citations: ["hyvarinen2000ica", "lippe2022citris"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Variance-Shift Ratios and Minimal Causal Variables in CITRIS",
      category: "architecture",
      markdown: "In CITRIS, each latent coordinate $z_k$ is mapped to one causal factor (or to an unintervened noise block) via a learned Gumbel-Softmax assignment matrix $\\psi$. When single-factor intervention $I_i = 1$ activates with rate $p_{\\text{int}}$, the excess innovation variance $\\Delta\\text{Var}_i(I_i)$ over unintervened transitions separates factor $i$ from factor $j$, pushing normalized assignment ratios onto the diagonal. Crucially, if two factors are always intervened upon simultaneously ($I_1 \\equiv I_2$), CITRIS groups them into one composite block rather than falsely claiming individual identifiability.",
      formula: "A_{ij} = \\frac{\\Delta \\text{Var}_i(I_j)}{\\sum_{k=1}^d \\Delta \\text{Var}_i(I_k)} \\xrightarrow{p_{\\text{int}} \\uparrow} \\delta_{ij}",
      citations: ["lippe2022citris"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Three Rungs of Pearl's Causal Ladder",
      category: "theory",
      markdown: "Judea Pearl organizes causal reasoning into three strictly nested rungs: **Rung 1 (Association)** answers observational queries $P(Y \\mid X = x)$ from passive data alone; **Rung 2 (Intervention)** answers active policy queries $P(Y \\mid do(X = x))$ via graph mutilation; and **Rung 3 (Counterfactuals)** answers retrospective individual queries $P(Y_{x'} \\mid X = x, Y = y)$ through the three-step Abduction-Action-Prediction procedure (inferring unit-specific noise $\\epsilon$, mutilating $X := x'$, and rolling forward). No amount of Rung 1 passive data alone determines Rung 2 without causal assumptions.",
      formula: "\\text{Rung 1: } P(y \\mid x) \\;\\subset\\; \\text{Rung 2: } P(y \\mid do(x)) \\;\\subset\\; \\text{Rung 3: } P(y_{x'} \\mid x, y)",
      citations: ["bishop2006prml", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Linear Scaling of Policy Misspecification Error and Causal Reward Hacking",
      category: "systems",
      markdown: "In the confounded linear SCM, the absolute gap between passive expectation and true interventional outcome scales linearly with action magnitude: $|E[Y \\mid X = x] - E[Y \\mid do(X = x)]| = \\frac{c^2}{c^2 + \\sigma_X^2}|x|$. Because model-based planners actively push control inputs $x$ toward boundary extremes where predicted reward peaks, a confounded observational world model suffers its maximum hallucination precisely at the chosen optimal action, a causal form of **reward hacking** that breaks sim-to-real deployment unless trained on interventional data or regularized against out-of-support actions.",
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
