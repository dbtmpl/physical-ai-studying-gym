import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type FlowEvaluationResult,
  type FlowMatchingParams,
  type Vec2,
  evalMarginalFlowVelocity,
  evaluateFlowMatching
} from "../../sim/foundations";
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

const WORLD_X_MIN = -1.35;
const WORLD_X_MAX = 1.35;
const WORLD_Y_MIN = -0.95;
const WORLD_Y_MAX = 0.95;
const WORLD_W = WORLD_X_MAX - WORLD_X_MIN; // 2.7
const WORLD_H = WORLD_Y_MAX - WORLD_Y_MIN; // 1.9

export interface Lab02Sim {
  obsX: number;
  obsY: number;
  x0X: number;
  x0Y: number;
  modeAX: number;
  modeAY: number;
  modeBX: number;
  modeBY: number;
  animPhase: number;
  evalRes: FlowEvaluationResult;
  lastKey: string;
}

function toFlowParams(sim: Lab02Sim, params: LabParams): FlowMatchingParams {
  const modeRaw = String(params.mode ?? "flow");
  const mode =
    modeRaw === "mse" ||
    modeRaw === "sde" ||
    modeRaw === "flow" ||
    modeRaw === "meanflow"
      ? modeRaw
      : "flow";
  const couplingRaw = String(params.coupling ?? "ot");
  const coupling = couplingRaw === "independent" ? "independent" : "ot";
  return {
    mode,
    coupling,
    tau: clamp(Number(params.tau ?? 0.55), 0, 1),
    nfe: Math.max(1, Math.round(Number(params.nfe ?? 12))),
    modeSep: Math.abs(sim.modeAY - sim.modeBY),
    modeSigma: Number(params.modeSigma ?? 0.12),
    sdeNoise: Number(params.sdeNoise ?? 0.12),
    obsX: sim.obsX,
    obsY: sim.obsY,
    obsR: Number(params.obsR ?? 0.25),
    x0X: sim.x0X,
    x0Y: sim.x0Y,
    modeAX: sim.modeAX,
    modeAY: sim.modeAY,
    modeBX: sim.modeBX,
    modeBY: sim.modeBY
  };
}

function ensureEval(sim: Lab02Sim, params: LabParams): FlowEvaluationResult {
  const fp = toFlowParams(sim, params);
  const key = [
    fp.mode,
    fp.coupling,
    fp.nfe,
    fp.modeSigma.toFixed(3),
    fp.sdeNoise.toFixed(3),
    fp.obsX.toFixed(3),
    fp.obsY.toFixed(3),
    fp.obsR.toFixed(3),
    fp.x0X.toFixed(3),
    fp.x0Y.toFixed(3),
    fp.modeAX.toFixed(3),
    fp.modeAY.toFixed(3),
    fp.modeBX.toFixed(3),
    fp.modeBY.toFixed(3)
  ].join("|");
  if (key !== sim.lastKey) {
    sim.evalRes = evaluateFlowMatching(fp, 18);
    sim.lastKey = key;
  }
  return sim.evalRes;
}

interface WorldViewport {
  x0: number;
  y0: number;
  w: number;
  h: number;
  scale: number;
}

function getWorldViewport(safe: SafeRect): WorldViewport {
  const fx = safe.x + 16 + 12;
  const fy = safe.y + 16 + 36;
  const fw = Math.max(20, safe.w - 32 - 24);
  const fh = Math.max(20, safe.h - 32 - 36 - 12);
  const availW = Math.max(100, fw - 20);
  const availH = Math.max(100, fh - 16);
  const scale = Math.min(availW / WORLD_W, availH / WORLD_H);
  const w = WORLD_W * scale;
  const h = WORLD_H * scale;
  const x0 = fx + (fw - w) * 0.5;
  const y0 = fy + (fh - h) * 0.5;
  return { x0, y0, w, h, scale };
}

function worldToPx(vp: WorldViewport, x: number, y: number): Vec2 {
  return {
    x: vp.x0 + (x - WORLD_X_MIN) * vp.scale,
    y: vp.y0 + (y - WORLD_Y_MIN) * vp.scale
  };
}

function pxToWorld(vp: WorldViewport, px: number, py: number): Vec2 {
  return {
    x: clamp(WORLD_X_MIN + (px - vp.x0) / vp.scale, WORLD_X_MIN + 0.1, WORLD_X_MAX - 0.1),
    y: clamp(WORLD_Y_MIN + (py - vp.y0) / vp.scale, WORLD_Y_MIN + 0.1, WORLD_Y_MAX - 0.1)
  };
}

function samplePathAtTau(points: Vec2[], tau: number): Vec2 {
  if (points.length === 0) return { x: 0, y: 0 };
  if (points.length === 1) return points[0];
  const t = clamp(tau, 0, 1) * (points.length - 1);
  const i0 = Math.floor(t);
  const i1 = Math.min(points.length - 1, i0 + 1);
  const frac = t - i0;
  return {
    x: points[i0].x + frac * (points[i1].x - points[i0].x),
    y: points[i0].y + frac * (points[i1].y - points[i0].y)
  };
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab02Sim>): DragHandle[] {
  const vp = getWorldViewport(safe);
  const obs = worldToPx(vp, state.sim.obsX, state.sim.obsY);
  const x0 = worldToPx(vp, state.sim.x0X, state.sim.x0Y);
  const mA = worldToPx(vp, state.sim.modeAX, state.sim.modeAY);
  const mB = worldToPx(vp, state.sim.modeBX, state.sim.modeBY);
  const all: DragHandle[] = [
    { id: "obstacle", x: obs.x, y: obs.y, radius: 9, label: "Obstacle" },
    { id: "x0", x: x0.x, y: x0.y, radius: 9, label: "Prior x₀" },
    { id: "modeA", x: mA.x, y: mA.y, radius: 8, label: "Mode A" },
    { id: "modeB", x: mB.x, y: mB.y, radius: 8, label: "Mode B" }
  ];
  return all.filter((h) => isHandleFocused(state, h.id));
}

const Lab02Inspector: React.FC<LabInspectorProps<Lab02Sim>> = ({ sim, params }) => {
  const res = ensureEval(sim, params);
  const svgW = 264;
  const barH = 92;
  const stops = res.nfeComparison.filter((d) => [1, 4, 8, 16].includes(d.nfe));

  // Cross-section density chart
  const densH = 92;
  const padL = 22;
  const padR = 8;
  const padT = 12;
  const padB = 18;
  const pw = svgW - padL - padR;
  const ph = densH - padT - padB;
  const maxD = Math.max(
    0.8,
    ...res.targetDensity,
    ...res.mseDensity,
    ...res.flowDensity
  );

  const toCurve = (arr: number[]) =>
    arr
      .map((v, i) => {
        const px = padL + (i / Math.max(1, arr.length - 1)) * pw;
        const py = padT + (1 - v / maxD) * ph;
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");

  const targetD = toCurve(res.targetDensity);
  const mseD = toCurve(res.mseDensity);
  const flowD = toCurve(res.flowDensity);

  const h = React.createElement;
  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 10 } },
    h(
      "div",
      null,
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "Collision Rate % vs NFE"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
          `Spread ${res.metamerSpread.toFixed(2)}`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${barH}`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: 22,
          y: 6,
          width: svgW - 28,
          height: barH - 26,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h("text", { x: 18, y: 14, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, "100%"),
        h("text", { x: 18, y: barH - 22, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, "0%"),
        ...stops.map((d, gIdx) => {
          const groupW = (svgW - 36) / stops.length;
          const gx = 28 + gIdx * groupW;
          const plotBase = barH - 22;
          const maxBarH = barH - 32;
          const vals = [
            { v: d.mseCollision, c: PALETTE.red },
            { v: d.sdeCollision, c: PALETTE.purple },
            { v: d.flowCollision, c: PALETTE.blue },
            { v: d.meanflowCollision, c: PALETTE.green }
          ];
          return h(
            "g",
            { key: d.nfe },
            ...vals.map((item, bIdx) => {
              const bh = Math.max(1.5, (item.v / 100) * maxBarH);
              return h("rect", {
                key: bIdx,
                x: gx + bIdx * 10,
                y: plotBase - bh,
                width: 8,
                height: bh,
                rx: 1.5,
                fill: item.c
              });
            }),
            h(
              "text",
              {
                x: gx + 18,
                y: barH - 6,
                textAnchor: "middle",
                fontSize: 8.5,
                fontFamily: "ui-monospace, monospace",
                fill: PALETTE.sub
              },
              `NFE=${d.nfe}`
            )
          );
        })
      ),
      h(
        "div",
        {
          style: {
            display: "flex",
            gap: 8,
            flexWrap: "wrap",
            fontSize: 9.5,
            color: PALETTE.sub,
            marginTop: 2
          }
        },
        h("span", null, h("b", { style: { color: PALETTE.red } }, "■"), " MSE"),
        h("span", null, h("b", { style: { color: PALETTE.purple } }, "■"), " Score SDE"),
        h("span", null, h("b", { style: { color: PALETTE.blue } }, "■"), " OT Flow"),
        h("span", null, h("b", { style: { color: PALETTE.green } }, "■"), " Drifting")
      )
    ),
    h(
      "div",
      { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 8 } },
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "1D Cross-Section p(y) at Modes"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.blue } },
          `Cov ${res.modeCoveragePct.toFixed(0)}%`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${densH}`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: padL,
          y: padT,
          width: pw,
          height: ph,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h("path", {
          d: `${targetD} L${padL + pw},${padT + ph} L${padL},${padT + ph} Z`,
          fill: "rgba(148, 163, 184, 0.22)"
        }),
        h("path", { d: targetD, fill: "none", stroke: PALETTE.mute, strokeWidth: 1.2 }),
        h("path", {
          d: mseD,
          fill: "none",
          stroke: PALETTE.red,
          strokeWidth: 1.5,
          strokeDasharray: "3 2"
        }),
        h("path", { d: flowD, fill: "none", stroke: PALETTE.blue, strokeWidth: 2 }),
        h("text", { x: padL + 4, y: densH - 4, fontSize: 8.5, fill: PALETTE.mute }, "y = -1 (Mode A)"),
        h(
          "text",
          { x: padL + pw - 4, y: densH - 4, textAnchor: "end", fontSize: 8.5, fill: PALETTE.mute },
          "y = +1 (Mode B)"
        )
      )
    ),
    h(
      "div",
      {
        style: {
          borderTop: `1px solid ${PALETTE.line}`,
          paddingTop: 7,
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 6,
          fontSize: 9.5,
          fontFamily: "ui-monospace, monospace"
        }
      },
      h(
        "div",
        {
          style: {
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`,
            borderRadius: 6,
            padding: "4px 6px"
          }
        },
        h("div", { style: { color: PALETTE.sub, fontSize: 8.5 } }, "Kernel B_eff(σ) = B/(1+ρ_σ²)²"),
        h(
          "b",
          { style: { color: res.bEff < 3 ? PALETTE.orange : PALETTE.green } },
          `${res.bEff.toFixed(1)} / 18 (ρ=${res.rhoSigma.toFixed(2)})`
        )
      ),
      h(
        "div",
        {
          style: {
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`,
            borderRadius: 6,
            padding: "4px 6px"
          }
        },
        h("div", { style: { color: PALETTE.sub, fontSize: 8.5 } }, "Crossings / W₂² Cost"),
        h(
          "b",
          { style: { color: res.crossingCount > 0 ? PALETTE.red : PALETTE.blue } },
          `${res.crossingCount} cross · ${res.transportCost.toFixed(2)}`
        )
      ),
      h(
        "div",
        {
          style: {
            gridColumn: "1 / -1",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`,
            borderRadius: 6,
            padding: "4px 6px",
            display: "flex",
            justifyContent: "space-between"
          }
        },
        h("span", { style: { color: PALETTE.sub } }, "Metamer σ_intra vs NN Mem:"),
        h(
          "b",
          { style: { color: res.intraModeSpread > 0.02 ? PALETTE.green : PALETTE.red } },
          `σ=${res.intraModeSpread.toFixed(3)} · d_NN=${res.nearestTargetDist.toFixed(3)}`
        )
      )
    )
  );
};

export const lab02FlowMatching: LabDefinition<Lab02Sim> = {
  slug: "flow-matching-vs-mse",
  code: "0.2",
  pillarId: "foundations",
  title: "Why MSE Fails: Diffusion & Flow Matching",
  shortTitle: "Flow Matching",
  subtitle:
    "How L2 regression averages multimodal action/physics branches into obstacles, and how Score SDEs, OT Flow Matching, and 1-step Drifting recover clean bifurcated transport.",
  tags: ["ML Architecture", "Foundational", "2026 Frontier"],
  previewKind: "flow",
  controlsSummary: "Drag Obstacle, Prior x₀ & Modes · Switch solver, scrub τ & tune NFE",
  landmarkPapers: ["ho2020", "song2021", "lipman2023", "drifting2026"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Why Physical AI Cares",
      title: "Why Robots and Physics AI Must Choose, Not Average",
      body: "On this map, left to right traces **generative transport time `τ` from `0` (gray random noise seed) to `1` (chosen safe action)** rather than a physical highway. Imagine a self-driving car or robot arm approaching a concrete pillar (red hatched disk) dead ahead: going cleanly **above** (**Mode A**, green ring) or cleanly **below** (**Mode B**, blue ring) are both safe. A standard neural network trained with **Mean Squared Error (MSE)** tries to stay close to both answers at once, so its best compromise steers straight into the pillar!",
      callout: "Two equally safe paths around a hazard average into one crash unless the model can sample distinct branches.",
      presetPatch: {
        mode: "flow",
        coupling: "ot",
        tau: 0.72,
        nfe: 12,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes"],
      focusHandles: [],
      hudIndices: [],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-visual",
      kicker: "Visual Guide",
      title: "Reading the Prior Cloud, Target Modes, and Collision Zone",
      body: "Read this map from left to right as a journey across fake generation time `τ` from `0` to `1`. Every trajectory starts inside the gray **Prior cloud** on the left (`τ = 0`, **Gaussian noise**, a simple bell-curve cloud of random starting guesses). The faint arrows show the learned **velocity field**, telling each bead which way and how fast to slide toward two valid targets on the right (`τ = 1`): green **Mode A** and blue **Mode B**. The red hatched disk is the forbidden **Obstacle**; red lines mean a path crashed through it.",
      callout: "Gray prior (`τ = 0`) is random starting noise. Moving beads travel to green Mode A or blue Mode B (`τ = 1`).",
      presetPatch: {
        mode: "mse",
        coupling: "ot",
        tau: 0.65,
        nfe: 8,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: true,
      camera: { scale: 1.22, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-3-nfe-budget",
      kicker: "Solver Latency",
      title: "Curved Denoising vs. Straight Optimal Transport",
      body: "Generative models solve an **ordinary or stochastic differential equation** step by step to carry noise (`τ = 0`) to valid physical data (`τ = 1`). Every time the computer calls the neural network along that trip counts as one **NFE (Number of Function Evaluations)**. Older curved diffusion paths need many small steps (`NFE = 20–50`), whereas straightening the paths with **Optimal Transport (OT) Flow Matching** cuts wasted backtracking so fewer steps suffice.",
      callout: "Lower NFE means faster decisions, provided trajectories stay straight enough to avoid overshooting modes.",
      presetPatch: {
        mode: "sde",
        coupling: "ot",
        tau: 0.72,
        nfe: 4,
        modeSigma: 0.12,
        sdeNoise: 0.16,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-drifting",
      kicker: "Frontier Solver",
      title: "Real-Time Control in a Single Evaluation (NFE = 1)",
      body: "A high-rate robot policy balancing at 50–100 Hz has only 10–20 milliseconds per move, leaving little room for dozens of sequential network calls. **1-Step Drifting** balances two forces during training: attraction pulling samples toward real data modes and repulsion pushing peer samples apart. That lets a policy jump cleanly from noise to a diverse valid choice in **one single step (`NFE = 1`)**.",
      callout: "Green trajectories show 1-step Drifting covering both safe modes cleanly without memorizing one rigid point.",
      presetPatch: {
        mode: "meanflow",
        coupling: "ot",
        tau: 0.85,
        nfe: 1,
        modeSigma: 0.14,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field", "synthesis"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.54, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "flow",
    coupling: "ot",
    tau: 0.65,
    nfe: 12,
    modeSigma: 0.12,
    sdeNoise: 0.12,
    obsR: 0.25
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Transport Solver",
      options: [
        { value: "mse", label: "MSE Mean" },
        { value: "sde", label: "Score SDE" },
        { value: "flow", label: "OT Flow" },
        { value: "meanflow", label: "1-Step Drift" }
      ]
    },
    {
      kind: "segment",
      key: "coupling",
      label: "Batch Coupling",
      visibleWhen: (p) => String(p.mode ?? "flow") === "flow",
      options: [
        { value: "ot", label: "OT Mini-Batch" },
        { value: "independent", label: "Independent" }
      ]
    },
    {
      kind: "slider",
      key: "tau",
      label: "Time Scrubber τ",
      min: 0,
      max: 1,
      step: 0.02
    },
    {
      kind: "slider",
      key: "nfe",
      label: "NFEs (Steps)",
      visibleWhen: (p) => String(p.mode ?? "flow") !== "mse",
      min: 1,
      max: 32,
      step: 1
    },
    {
      kind: "slider",
      key: "modeSigma",
      label: "Mode Spread σ₁",
      visibleWhen: (p) => String(p.mode ?? "flow") !== "mse",
      min: 0.06,
      max: 0.26,
      step: 0.01
    },
    {
      kind: "slider",
      key: "sdeNoise",
      label: "SDE Diffusion σ",
      visibleWhen: (p) => String(p.mode ?? "flow") === "sde",
      min: 0,
      max: 0.25,
      step: 0.01
    },
    {
      kind: "slider",
      key: "obsR",
      label: "Obstacle Radius",
      min: 0.12,
      max: 0.36,
      step: 0.01
    }
  ],
  presets: [
    {
      id: "mse-obstacle-crash",
      label: "MSE Regression Collapse",
      description: "Conditional expectation E[x₁|x₀] plows directly through the obstacle.",
      params: {
        mode: "mse",
        tau: 0.65,
        nfe: 8,
        modeSigma: 0.12,
        obsR: 0.26
      }
    },
    {
      id: "sde-low-nfe",
      label: "Score SDE (Low NFE = 4)",
      description: "Curved reverse diffusion suffers discretization overshoot at low NFE.",
      params: {
        mode: "sde",
        tau: 0.7,
        nfe: 4,
        sdeNoise: 0.16,
        obsR: 0.25
      }
    },
    {
      id: "cfm-ot-clean",
      label: "OT Flow Matching (NFE = 12)",
      description: "Conditional OT ODE bifurcates cleanly into Mode A and Mode B.",
      params: {
        mode: "flow",
        tau: 0.75,
        nfe: 12,
        modeSigma: 0.12,
        obsR: 0.25
      }
    },
    {
      id: "drifting-1step",
      label: "1-Step Drifting / MeanFlow",
      description: "Equilibrium-seeking 1-NFE jump with high metamer diversity.",
      params: {
        mode: "meanflow",
        tau: 0.9,
        nfe: 1,
        modeSigma: 0.12,
        obsR: 0.25
      }
    }
  ],
  steps: [
    {
      id: "mse-averaging",
      title: "Why MSE Averages Into Obstacles",
      body: "In our visual guide, particles had to choose between two safe target rings around a hazard. Let's start with the simplest baseline: L2 (squared-error) regression predicts the single conditional average of all training paths. Look at the red trajectories leaving the gray Prior cloud: averaging Mode A and Mode B aims them straight through the red Obstacle.",
      tryPrompt: "Drag the red Obstacle off the centerline until collision drops below 20%, and answer the check.",
      presetPatch: {
        mode: "mse",
        coupling: "ot",
        tau: 0.65,
        nfe: 8,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleControls: ["obsR"],
      visibleLayers: ["trajectories", "obstacle", "modes"],
      canvasStage: "mse-crash",
      focusHandles: ["obstacle"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Drag the red Obstacle vertically clear of the MSE mean path (Collision < 20%).",
        check: (sim, params) => ensureEval(sim, params).collisionRatePct < 20,
        progressText: (sim, params) =>
          `Collision: ${ensureEval(sim, params).collisionRatePct.toFixed(0)}% (target < 20%)`,
        insight:
          "Notice the MSE paths never adapt around the obstacle. They only survive when the middle happens to be empty."
      },
      microCheck: {
        question:
          "If safe trajectories go equally often above (+y) or below (-y) an obstacle, what does an L2/MSE regressor predict?",
        options: [
          "The conditional expectation y = 0, colliding directly with the obstacle",
          "Whichever mode appeared last in the training mini-batch",
          "A stochastic bifurcation splitting 50/50 around the obstacle",
          "An exact copy of the closest obstacle edge point"
        ],
        correctIndex: 0,
        hint: "Minimizing average squared distance to +y and -y places the prediction halfway between both modes.",
        explanation:
          "Minimizing expected squared error uniquely recovers the posterior mean E[x₁|x₀], which lies in the low-density saddle between valid modes."
      },
      takeaway:
        "L2 regression averages multimodal futures into the invalid gap between valid trajectories.",
      whyExplanation:
        "You just proved that a squared-error predictor never steers around a hazard; it only avoids crashing when you move the obstacle out of its rigid average path. In physical AI, training robots or fluid surrogates with MSE turns distinct valid strategies into impossible middle-ground failures.",
      camera: { scale: 1.18, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Conditional Mean Collapse",
        formula:
          "\\arg\\min_{\\hat{x}_1} \\mathbb{E}\\!\\left[\\|\\hat{x}_1 - x_1\\|_2^2\\right] = \\mathbb{E}[x_1 \\mid x_0] = \\frac{1}{2}(\\mu_A + \\mu_B)",
        note: "When $p(x_1\\mid x_0) = \\frac{1}{2}\\delta_{\\mu_A} + \\frac{1}{2}\\delta_{\\mu_B}$, the L2 minimizer lands on the low-density saddle between modes [@pi0_2024].",
        citations: ["pi0_2024"]
      }
    },
    {
      id: "score-sde",
      title: "Score SDEs & Curved Reverse Diffusion",
      body: "Unlike Step 1's rigid average, generative diffusion splits particles into both safe branches. A **Score SDE** (stochastic differential equation) nudges noisy samples along the **score** (an arrow pointing uphill toward likelier data regions) while adding small random **Langevin kicks** so samples stay spread out. With only 3 reverse steps (NFEs), these purple paths wobble and overshoot the target rings: a **coarse ODE/SDE step-size discretization artifact**.",
      tryPrompt: "Raise NFEs from 3 up to ≥ 12 (and optionally tune SDE Diffusion σ) to stabilize mode landings.",
      presetPatch: {
        mode: "sde",
        coupling: "ot",
        tau: 0.75,
        nfe: 3,
        modeSigma: 0.12,
        sdeNoise: 0.18,
        obsR: 0.25
      },
      visibleControls: ["nfe", "sdeNoise"],
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      canvasStage: "score-sde",
      focusHandles: ["obstacle", "x0"],
      hudIndices: [0, 3, 4, 1],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Raise NFEs ≥ 12 until Endpoint Error drops below 0.28.",
        check: (sim, params) =>
          Number(params.nfe ?? 3) >= 12 &&
          ensureEval(sim, params).endpointError < 0.28,
        progressText: (sim, params) =>
          `NFEs=${Math.round(Number(params.nfe ?? 3))} (≥12) · Endpoint Err=${ensureEval(sim, params).endpointError.toFixed(3)} (<0.28)`,
        insight:
          "More reverse steps tame curved diffusion drift and Langevin noise so particles settle cleanly onto Mode A and Mode B."
      },
      takeaway:
        "Curved reverse Score SDE trajectories need many function evaluations to avoid discretization overshoot.",
      whyExplanation:
        "Raising the step count tamed the curved diffusion drift and random Langevin kicks so particles stopped overshooting the two target modes. That explains why classic diffusion policies need many neural network evaluations per action, making high-frequency control expensive.",
      camera: { scale: 1.14, nx: 0.52, ny: 0.50 },
      formalization: {
        label: "Formalize Reverse Score SDE",
        formula:
          "dx = \\left[f(x,t) - g(t)^2 \\nabla_x \\log p_t(x)\\right]dt + g(t)\\,d\\bar{w}",
        note: "DDPM and Score SDEs [@ho2020; @song2021] invert an Ornstein-Uhlenbeck process via the Stein score $\\nabla_x \\log p_t(x)$, incurring curvature error at low NFE.",
        citations: ["ho2020", "song2021"]
      }
    },
    {
      id: "cfm-ot",
      title: "Conditional Flow Matching & Mini-Batch OT",
      bridgePages: [
        {
          id: "bridge-ot-pairing",
          kicker: "Concept Bridge",
          title: "Why Random Pairing Crosses Paths (and Optimal Transport Fixes It)",
          body: "In Step 2, **Score SDE** followed curved noisy trajectories that required many neural network evaluations (NFEs). **Conditional Flow Matching (CFM)** simplifies training by learning straight-line velocities from noise `x₀` to data `x₁`, yet pairing them randomly causes a hidden problem: top noise points often get matched to bottom target modes and vice versa, creating giant **X-shaped crossings**. Right where those arrows cross in the center, opposite training targets average to zero (just like Step 1's MSE!). **Mini-batch Optimal Transport (OT)** matches each noise point to the *nearest* available target point instead, eliminating crossings so paths stay straight and fast to integrate.",
          callout: "Random pairing creates crossing X-paths that cancel out in the middle; OT matching pairs nearby points to straighten the flow.",
          presetPatch: {
            mode: "flow",
            coupling: "independent",
            tau: 0.55,
            nfe: 12,
            modeSigma: 0.12,
            sdeNoise: 0.12,
            obsR: 0.25
          },
          visibleLayers: ["trajectories", "obstacle", "modes", "field"],
          canvasStage: "cfm-ot",
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now test **Step 2 vs. Step 3** directly on this canvas. Right now **Independent** batch coupling pairs random noise dots with random targets, creating X-shaped crossings that cancel in the middle. Switch **Batch Coupling** to **OT Mini-Batch** (**2-Wasserstein assignment**, pairing each starting dot with its closest target partner to minimize total squared travel distance), then scrub **Time `τ` ≥ 0.70** to watch beads glide cleanly around the obstacle.",
      tryPrompt: "Switch Batch Coupling from Independent to OT Mini-Batch, then scrub τ ≥ 0.70.",
      presetPatch: {
        mode: "flow",
        coupling: "independent",
        tau: 0.25,
        nfe: 12,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleControls: ["coupling", "tau"],
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      canvasStage: "cfm-ot",
      focusHandles: ["x0", "modeA", "modeB"],
      hudIndices: [0, 1, 2, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Select OT Mini-Batch coupling and scrub Time τ ≥ 0.70 to observe clean bifurcation.",
        check: (_sim, params) =>
          String(params.coupling ?? "independent") === "ot" &&
          Number(params.tau ?? 0.25) >= 0.7,
        progressText: (_sim, params) =>
          `Coupling=${String(params.coupling ?? "independent")} · τ=${Number(params.tau ?? 0.25).toFixed(2)} (target ≥ 0.70)`,
        insight:
          "Mini-batch 2-Wasserstein assignment removes crossing pairs so the learned ODE bends cleanly around the obstacle."
      },
      takeaway:
        "Mini-batch optimal transport straightens flow trajectories and prevents crossing-path averaging.",
      whyExplanation:
        "Switching to OT Mini-Batch pairing eliminated crossing training paths so the learned velocity field no longer cancels out in the middle. Straighter trajectories let flow-matching action heads like π₀ integrate cleanly around obstacles in far fewer steps.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Conditional Flow Matching",
        formula:
          "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{\\tau, (x_0, x_1)\\sim\\pi_{\\mathrm{OT}}}\\!\\left[\\left\\|v_\\theta\\big((1-\\tau)x_0 + \\tau x_1,\\, \\tau\\big) - (x_1 - x_0)\\right\\|_2^2\\right]",
        note: "Pairing $(x_0, x_1)$ via optimal transport $\\pi_{\\mathrm{OT}}$ slashes path crossings relative to independent sampling [@lipman2023].",
        citations: ["lipman2023"]
      }
    },
    {
      id: "meanflow-drifting",
      title: "1-Step Gaussian-Parzen Drifting",
      body: "Even straight OT flows in Step 3 take multiple ODE steps, which is too slow for 100 Hz robot control. **1-Step Gaussian-Parzen Drifting** uses smooth bell-curve neighbor weights (`σ₁`) to balance attraction toward real data against repulsion from peer samples. That spreads particles evenly across each safe ring's **continuous manifold** (the full smooth curve of valid choices) in one evaluation (`NFE = 1`) instead of memorizing single dots. Raise `σ₁ ≥ 0.18` and watch `σ_intra` widen.",
      tryPrompt: "Raise Mode Spread σ₁ ≥ 0.18 at NFE = 1 to expand within-mode sample diversity.",
      presetPatch: {
        mode: "meanflow",
        coupling: "ot",
        tau: 0.85,
        nfe: 1,
        modeSigma: 0.08,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleControls: ["mode", "modeSigma", "tau"],
      visibleLayers: ["trajectories", "obstacle", "modes", "field", "synthesis"],
      canvasStage: "synthesis",
      focusHandles: ["obstacle", "x0", "modeA", "modeB"],
      hudIndices: [0, 2, 3, 4],
      usesClock: true,
      autoPlay: true,
      goal: {
        prompt: "In 1-Step Drift mode, raise Mode Spread σ₁ ≥ 0.18 to broaden within-mode sample diversity.",
        check: (_sim, params) =>
          String(params.mode ?? "meanflow") === "meanflow" &&
          Number(params.modeSigma ?? 0.08) >= 0.18,
        progressText: (sim, params) => {
          const res = ensureEval(sim, params);
          return `σ₁=${Number(params.modeSigma ?? 0.08).toFixed(2)} (≥0.18) · B_eff=${res.bEff.toFixed(1)} · σ_intra=${res.intraModeSpread.toFixed(3)}`;
        },
        insight:
          "Peer repulsion keeps particles distributed across each mode's continuous manifold in 1 NFE instead of collapsing onto memorized training points."
      },
      takeaway:
        "Gaussian-Parzen drifting preserves multimodal diversity in a single step without paired memorization.",
      whyExplanation:
        "Widening Mode Spread expanded the equilibrium balance between data attraction and peer repulsion so particles covered the full mode manifold in just one evaluation. This lets real-time physical AI policies react at 100 Hz while avoiding both mode collapse and memorization.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Equilibrium Drifting & B_eff(σ)",
        formula:
          "\\mathbf{V}_\\sigma(x) = \\sum_j w_j^+(x)\\,y_j^+ - \\sum_k w_k^-(x)\\,y_k^-, \\qquad B_{\\mathrm{eff}}(\\sigma) = \\frac{B}{(1 + \\rho_\\sigma^2)^D}",
        note: "With $\\rho_\\sigma = \\tanh(\\sigma^{-2})$, equilibrium drifting [@drifting2026] scales effective kernel batch size cleanly while enforcing physical constraints [@pbfm2026].",
        citations: ["drifting2026", "pbfm2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-02-mse-geometry",
      title: "Geometry of Squared-Error Collapse",
      question:
        "Why does moving the target rings farther apart (`+y` and `-y`) never fix an MSE-trained policy facing a centered obstacle?",
      options: [
        "MSE minimizes distance to Mode A only and ignores Mode B completely",
        "The average `(μ_A + μ_B) / 2` still sits exactly on the centerline `y = 0`, straight inside the obstacle",
        "MSE introduces random Langevin kicks that push every trajectory sideways",
        "Increasing target distance automatically lowers the obstacle radius"
      ],
      correctIndex: 1,
      hint: "Compute the midpoint of `(+1.0)` and `(-1.0)`, then try `(+2.0)` and `(-2.0)`.",
      explanation:
        "By symmetry, the conditional expectation `E[x₁ | x₀]` stays at `y = 0` no matter how far apart the two safe modes sit, driving every sample directly through the invalid middle region.",
      presetPatch: {
        mode: "mse",
        coupling: "ot",
        tau: 0.75,
        nfe: 8,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes"],
      hudIndices: [0, 1],
      autoPlay: false
    },
    {
      id: "quiz-02-score-sde-nfe",
      title: "Discretization Error in Score SDEs",
      question:
        "What happens when you run a curved **Score SDE** reverse process with only `NFE = 3` neural network evaluations?",
      options: [
        "Curvature and random noise kicks cause large discrete steps to overshoot the target rings, raising endpoint error",
        "The solver automatically turns into a deterministic exact Green's function",
        "Each step executes 10 times slower than `NFE = 24`",
        "Particles collapse strictly into Mode A and abandon Mode B"
      ],
      correctIndex: 0,
      hint: "Imagine tracing a sharp hairpin road using only 3 long straight line segments.",
      explanation:
        "Large Euler-Maruyama steps cannot track curved reverse diffusion streamlines or dampen stochastic noise kicks, causing particles to overshoot target modes. Raising `NFE` shrinks each step and reduces endpoint error.",
      presetPatch: {
        mode: "sde",
        coupling: "ot",
        tau: 0.8,
        nfe: 3,
        modeSigma: 0.12,
        sdeNoise: 0.18,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      hudIndices: [0, 3, 4],
      autoPlay: false
    },
    {
      id: "quiz-02-ot-coupling",
      title: "Why Mini-Batch OT Straightens Flows",
      question:
        "In **Conditional Flow Matching**, what specific problem does **Mini-Batch Optimal Transport (OT)** solve compared to random **Independent** pairing?",
      options: [
        "It adds extra Gaussian noise `sdeNoise` at every step to escape local minima",
        "It deletes Mode B so the policy only ever learns one path",
        "It pairs nearby noise and target samples to eliminate crossing paths whose opposing velocities average together",
        "It forces every sample to use `NFE = 100` for stability"
      ],
      correctIndex: 2,
      hint: "Picture two arrows crossing in an X right in front of the obstacle: what is the average velocity vector at the intersection?",
      explanation:
        "Random pairing matches top noise points with bottom targets and vice versa. Where those training paths cross, the learned velocity field averages opposite directions into the hazard. OT coupling removes crossings and straightens trajectories.",
      presetPatch: {
        mode: "flow",
        coupling: "ot",
        tau: 0.72,
        nfe: 12,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      hudIndices: [0, 1, 4],
      autoPlay: false
    },
    {
      id: "quiz-02-drifting-repulsion",
      title: "Attraction vs. Repulsion in 1-Step Drifting",
      question:
        "In **1-Step Gaussian-Parzen Drifting**, what role does the negative **peer repulsion** term play alongside attraction toward training data?",
      options: [
        "It pushes all samples onto the single nearest training point to minimize MSE",
        "It halts inference until a separate critic network finishes training",
        "It forces trajectories to pass through the center of the obstacle",
        "It prevents generated samples from collapsing onto one point, preserving continuous spread across both modes"
      ],
      correctIndex: 3,
      hint: "Compare what happens when particles only attract to data centers versus balancing attraction with pushing peers apart.",
      explanation:
        "Equilibrium drifting balances data attraction (`w⁺`) against peer repulsion (`w⁻`). When generated samples match the target distribution, attraction and repulsion cancel cleanly, keeping continuous diversity (`σ_intra`) in a single step.",
      presetPatch: {
        mode: "meanflow",
        coupling: "ot",
        tau: 0.85,
        nfe: 1,
        modeSigma: 0.16,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "synthesis"],
      hudIndices: [2, 3],
      autoPlay: false
    },
    {
      id: "quiz-02-robotics-latency",
      title: "Choosing a Solver for Real-Time Control",
      question:
        "A robot policy must output multimodal obstacle-avoiding action chunks at 50-100 Hz on embedded hardware. Which ranking orders solvers from most problematic to best suited for fast multimodal control?",
      options: [
        "MSE (collides in middle) -> high-NFE Score SDE (slow) -> OT Flow / 1-Step Drifting (fast & multimodal)",
        "1-Step Drifting -> OT Flow -> MSE (best for obstacles)",
        "High-NFE Score SDE -> MSE (fastest & safe) -> OT Flow",
        "All four methods produce identical paths and identical runtime latency"
      ],
      correctIndex: 0,
      hint: "Consider both requirements together: (1) avoiding obstacle collisions on bimodal choices, and (2) minimizing neural network calls per control tick.",
      explanation:
        "MSE fails on multimodality by averaging into the obstacle. Score SDEs avoid collisions but burn high NFE on curved paths. OT Flow Matching cuts steps dramatically, and 1-Step Drifting reaches `NFE = 1` for tight real-time budgets.",
      presetPatch: {
        mode: "flow",
        coupling: "ot",
        tau: 0.82,
        nfe: 12,
        modeSigma: 0.14,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      hudIndices: [0, 2, 4],
      autoPlay: false
    }
  ],
  diveDeeper: [
    {
      id: "sde-vs-cfm",
      title: "Score SDE vs Conditional Flow Matching Exact Formulas",
      category: "theory",
      markdown:
        "Score SDEs [@ho2020; @song2021] invert an Ornstein-Uhlenbeck process via $\\nabla_x\\log p_t(x)$, whereas CFM [@lipman2023] matches the conditional velocity $u_t(z\\mid x_0,x_1) = x_1 - x_0$ directly via an expectation over $(x_0, x_1)$ couplings. Straighter OT paths slash integration NFE by 5–10×.",
      formula:
        "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{\\tau, x_0, x_1}\\!\\left[\\left\\|v_\\theta\\!\\big((1-\\tau)x_0 + \\tau x_1,\\, \\tau\\big) - (x_1 - x_0)\\right\\|_2^2\\right]",
      citations: ["ho2020", "song2021", "lipman2023"]
    },
    {
      id: "drifting-metamers",
      title: "Gaussian-Parzen Drifting & Kernel ESS Collapse",
      category: "architecture",
      markdown:
        "In PDE surrogates [@pbfm2026], L2 regression blurs fine eddies (spectral collapse). Equilibrium Drifting [@drifting2026] uses softmax weights $\\exp(-\\|x - y\\|^2/(2\\sigma^2))$ to balance data attraction against peer repulsion, avoiding paired memorization while obeying the kernel ESS scaling $B_{\\mathrm{eff}}(\\sigma) = B / (1 + \\rho_\\sigma^2)^D$ ($\\rho_\\sigma = \\tanh(\\sigma^{-2})$).",
      formula:
        "\\mathbf{V}_\\sigma(x) = \\sum_j w_j^+(x)\\,y_j^+ - \\sum_k w_k^-(x)\\,y_k^-, \\qquad B_{\\mathrm{eff}}(\\sigma) = \\frac{B}{(1 + \\rho_\\sigma^2)^D}",
      citations: ["drifting2026", "pbfm2026"]
    },
    {
      id: "vla-action-head",
      title: "Action Heads & PDE Deployment",
      category: "systems",
      markdown:
        "Vision-Language-Action policies like $\\pi_0$ [@pi0_2024] attach a lightweight flow-matching action expert (`~300M` params) to a VLM backbone, denoising action chunks `(B, H=50, A=7)` in 5–10 Euler steps at 50 Hz while avoiding the left-vs-right averaging failure shown on this canvas.",
      formula:
        "\\mathbf{A}^{\\tau + \\Delta\\tau} = \\mathbf{A}^{\\tau} + \\Delta\\tau\\, v_\\theta(\\mathbf{A}^{\\tau}, \\tau \\mid \\mathbf{o}_t, \\ell)",
      citations: ["pi0_2024"]
    }
  ],
  initSim(params) {
    const sim: Lab02Sim = {
      obsX: 0.0,
      obsY: 0.0,
      x0X: -0.95,
      x0Y: 0.0,
      modeAX: 0.78,
      modeAY: -0.64,
      modeBX: 0.78,
      modeBY: 0.64,
      animPhase: 0.65,
      evalRes: null as unknown as FlowEvaluationResult,
      lastKey: ""
    };
    ensureEval(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.obsX = 0.0;
    sim.obsY = 0.0;
    sim.x0X = -0.95;
    sim.x0Y = 0.0;
    sim.modeAX = 0.78;
    sim.modeAY = -0.64;
    sim.modeBX = 0.78;
    sim.modeBY = 0.64;
    sim.animPhase = 0.0;
    sim.lastKey = "";
    ensureEval(sim, params);
  },
  stepSim(sim, dt) {
    if (dt > 0) {
      sim.animPhase = (sim.animPhase + dt * 0.32) % 1;
    }
  },
  getHud(sim, params) {
    const res = ensureEval(sim, params);
    const fp = toFlowParams(sim, params);
    return [
      {
        label: "Solver",
        value:
          fp.mode === "mse"
            ? "MSE"
            : fp.mode === "sde"
            ? "Score SDE"
            : fp.mode === "flow"
            ? "OT Flow"
            : "Drifting",
        tone:
          fp.mode === "mse"
            ? "red"
            : fp.mode === "sde"
            ? "purple"
            : fp.mode === "flow"
            ? "blue"
            : "green"
      },
      {
        label: "Collision",
        value: `${res.collisionRatePct.toFixed(0)}%`,
        tone: res.collisionRatePct > 15 ? "red" : "green"
      },
      {
        label: "Mode Cov",
        value: `${res.modeCoveragePct.toFixed(0)}%`,
        tone: res.modeCoveragePct >= 99 ? "green" : "orange"
      },
      {
        label: "NFEs",
        value: String(fp.nfe),
        tone: fp.nfe <= 2 ? "green" : "blue"
      },
      {
        label: "Endpoint Err",
        value: res.endpointError.toFixed(3),
        tone: res.endpointError < 0.25 ? "green" : "amber"
      }
    ];
  },
  getHandles: buildHandles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const vp = getWorldViewport(ctx.safe);
    const w = pxToWorld(vp, ctx.x, ctx.y);
    if (handleId === "obstacle") {
      sim.obsX = w.x;
      sim.obsY = w.y;
    } else if (handleId === "x0") {
      sim.x0X = w.x;
      sim.x0Y = w.y;
    } else if (handleId === "modeA") {
      sim.modeAX = w.x;
      sim.modeAY = w.y;
    } else if (handleId === "modeB") {
      sim.modeBX = w.x;
      sim.modeBY = w.y;
    }
    ensureEval(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    const res = ensureEval(state.sim, state.params);
    const fp = toFlowParams(state.sim, state.params);
    const tau = fp.tau;

    const frame = drawPanelFrame(
      ctx,
      safe.x + 16,
      safe.y + 16,
      safe.w - 32,
      safe.h - 32,
      "2D Bimodal Transport: Conditional Mean vs Marginal Flow Field",
      `τ=${tau.toFixed(2)} · NFE=${fp.nfe} · ${fp.coupling === "ot" ? "OT" : "Indep"} · ${fp.mode.toUpperCase()}`,
      fp.mode === "mse" ? PALETTE.red : PALETTE.blue
    );

    const vp = getWorldViewport(safe);

    ctx.save();
    ctx.beginPath();
    ctx.rect(vp.x0, vp.y0, vp.w, vp.h);
    ctx.clip();

    // 1. Subtle velocity field arrows at current tau (revealed when field layer is active)
    if (hasLayer(state, "field")) {
      const gxN = 16;
      const gyN = 11;
      for (let j = 0; j < gyN; j++) {
        for (let i = 0; i < gxN; i++) {
          const wx = WORLD_X_MIN + ((i + 0.5) / gxN) * WORLD_W;
          const wy = WORLD_Y_MIN + ((j + 0.5) / gyN) * WORLD_H;
          const vel = evalMarginalFlowVelocity({ x: wx, y: wy }, tau, fp);
          const mag = Math.hypot(vel.x, vel.y);
          if (mag < 0.03) continue;
          const p0 = worldToPx(vp, wx, wy);
          const len = Math.min(20, mag * 10);
          const dx = (vel.x / mag) * len;
          const dy = (vel.y / mag) * len;
          drawArrow(ctx, p0.x - dx * 0.3, p0.y - dy * 0.3, p0.x + dx * 0.7, p0.y + dy * 0.7, {
            color: fp.mode === "mse" ? "rgba(227, 73, 72, 0.25)" : "rgba(42, 120, 214, 0.26)",
            lineWidth: 1.1,
            headLen: 4
          });
        }
      }
    }

    // 2. Prior & Target Mode Gaussian density rings
    const drawDensityBlob = (center: Vec2, sigma: number, color: string) => {
      const c = worldToPx(vp, center.x, center.y);
      for (const mult of [1, 2]) {
        ctx.beginPath();
        ctx.arc(c.x, c.y, sigma * mult * vp.scale, 0, Math.PI * 2);
        ctx.fillStyle = mult === 1 ? `${color}1f` : `${color}0d`;
        ctx.fill();
        ctx.strokeStyle = `${color}66`;
        ctx.lineWidth = mult === 1 ? 1.4 : 1;
        ctx.setLineDash(mult === 2 ? [4, 3] : []);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    };

    drawDensityBlob({ x: fp.x0X, y: fp.x0Y }, 0.14, PALETTE.slate);
    drawDensityBlob({ x: fp.modeAX, y: fp.modeAY }, fp.modeSigma, PALETTE.green);
    drawDensityBlob({ x: fp.modeBX, y: fp.modeBY }, fp.modeSigma, PALETTE.blue);

    // 3. Obstacle disk with diagonal hatch
    const obsPx = worldToPx(vp, fp.obsX, fp.obsY);
    const obsRPx = fp.obsR * vp.scale;
    ctx.save();
    ctx.beginPath();
    ctx.arc(obsPx.x, obsPx.y, obsRPx, 0, Math.PI * 2);
    ctx.fillStyle =
      res.collisionRatePct > 15 ? "rgba(227, 73, 72, 0.18)" : "rgba(148, 163, 184, 0.14)";
    ctx.fill();
    ctx.clip();
    ctx.strokeStyle =
      res.collisionRatePct > 15 ? "rgba(227, 73, 72, 0.35)" : "rgba(100, 116, 139, 0.25)";
    ctx.lineWidth = 1.2;
    for (let d = -obsRPx * 2; d <= obsRPx * 2; d += 9) {
      ctx.beginPath();
      ctx.moveTo(obsPx.x + d - obsRPx, obsPx.y - obsRPx);
      ctx.lineTo(obsPx.x + d + obsRPx, obsPx.y + obsRPx);
      ctx.stroke();
    }
    ctx.restore();
    ctx.beginPath();
    ctx.arc(obsPx.x, obsPx.y, obsRPx, 0, Math.PI * 2);
    ctx.strokeStyle = res.collisionRatePct > 15 ? PALETTE.red : PALETTE.sub;
    ctx.lineWidth = 2;
    ctx.stroke();

    // 4. Ensemble trajectories + tau beads + animated transport pulse
    for (const pth of res.paths) {
      ctx.beginPath();
      pth.points.forEach((pt, idx) => {
        const px = worldToPx(vp, pt.x, pt.y);
        if (idx === 0) ctx.moveTo(px.x, px.y);
        else ctx.lineTo(px.x, px.y);
      });
      ctx.strokeStyle = pth.collided
        ? "rgba(227, 73, 72, 0.55)"
        : fp.mode === "sde"
        ? "rgba(98, 80, 214, 0.45)"
        : fp.mode === "meanflow"
        ? "rgba(27, 175, 122, 0.55)"
        : "rgba(42, 120, 214, 0.45)";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Bead at scrubbed tau
      const atTau = samplePathAtTau(pth.points, tau);
      const tauPx = worldToPx(vp, atTau.x, atTau.y);
      ctx.beginPath();
      ctx.arc(tauPx.x, tauPx.y, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = pth.collided ? PALETTE.red : PALETTE.ink;
      ctx.fill();

      // Subtle animated transport bead when playing
      if (state.playing) {
        const pulse = samplePathAtTau(pth.points, state.sim.animPhase);
        const pulsePx = worldToPx(vp, pulse.x, pulse.y);
        ctx.beginPath();
        ctx.arc(pulsePx.x, pulsePx.y, 2.2, 0, Math.PI * 2);
        ctx.fillStyle = pth.collided ? PALETTE.orange : PALETTE.green;
        ctx.fill();
      }
    }

    // 5. Bold highlighted hero path from x0 handle
    ctx.beginPath();
    res.heroPath.points.forEach((pt, idx) => {
      const px = worldToPx(vp, pt.x, pt.y);
      if (idx === 0) ctx.moveTo(px.x, px.y);
      else ctx.lineTo(px.x, px.y);
    });
    ctx.strokeStyle = res.heroPath.collided ? PALETTE.red : PALETTE.ink;
    ctx.lineWidth = 2.8;
    ctx.stroke();

    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(vp.x0, vp.y0, vp.w, vp.h);
    ctx.restore();

    // Status pill near obstacle
    const statusY = clamp(obsPx.y + obsRPx + 15, frame.y + 18, frame.y + frame.h - 14);
    drawPillLabel(
      ctx,
      res.collisionRatePct > 15
        ? `COLLISION (${res.collisionRatePct.toFixed(0)}%)`
        : `CLEAR (${res.collisionRatePct.toFixed(0)}% hit)`,
      clamp(obsPx.x, frame.x + 70, frame.x + frame.w - 70),
      statusY,
      {
        color: res.collisionRatePct > 15 ? PALETTE.red : PALETTE.green,
        border: res.collisionRatePct > 15 ? PALETTE.red : PALETTE.green
      }
    );

    if (hasLayer(state, "synthesis") && fp.mode === "meanflow") {
      drawPillLabel(
        ctx,
        `B_eff(σ) = ${res.bEff.toFixed(1)} · σ_intra = ${res.intraModeSpread.toFixed(3)}`,
        frame.x + frame.w - 8,
        frame.y + 14,
        {
          align: "right",
          color: PALETTE.green,
          border: `${PALETTE.green}66`
        }
      );
    }

    const handles = buildHandles(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "obstacle"
          ? PALETTE.red
          : h.id === "modeA"
          ? PALETTE.green
          : h.id === "modeB"
          ? PALETTE.blue
          : PALETTE.orange;
      drawDragHandle(ctx, h, {
        accent,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  }
};
