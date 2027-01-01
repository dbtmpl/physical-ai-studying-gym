import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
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
    nfe: mode === "meanflow" ? 1 : Math.max(1, Math.round(Number(params.nfe ?? 12))),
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

function getWorldViewport(safe: SafeRect, reserveTopPillBand = false): WorldViewport {
  const outerPad = 16;
  const pw = safe.w - outerPad * 2;
  const ph = safe.h - outerPad * 2;
  const isCompactH = ph < 148;
  const isNarrowW = pw < 460;
  const pad = isCompactH || isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 38 : 34;
  const extraTop = reserveTopPillBand ? 22 : 0;
  const fx = safe.x + outerPad + pad;
  const fy = safe.y + outerPad + headerH + extraTop;
  const fw = Math.max(20, pw - pad * 2);
  const fh = Math.max(20, ph - headerH - pad - extraTop);
  const availW = Math.max(80, fw - (isNarrowW ? 8 : 20));
  const availH = Math.max(80, fh - (isNarrowW ? 8 : 16));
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
  const fp = toFlowParams(state.sim, state.params);
  const showSynthBand = hasLayer(state, "synthesis") && fp.mode === "meanflow";
  const vp = getWorldViewport(safe, showSynthBand);
  const obs = worldToPx(vp, state.sim.obsX, state.sim.obsY);
  const x0 = worldToPx(vp, state.sim.x0X, state.sim.x0Y);
  const mA = worldToPx(vp, state.sim.modeAX, state.sim.modeAY);
  const mB = worldToPx(vp, state.sim.modeBX, state.sim.modeBY);
  const all: DragHandle[] = [
    { id: "obstacle", x: obs.x, y: obs.y, radius: 9, label: "Obstacle" },
    { id: "x0", x: x0.x, y: x0.y, radius: 9, label: "Prior x₀" },
    { id: "modeA", x: mA.x, y: mA.y, radius: 8, label: "Branch A" },
    { id: "modeB", x: mB.x, y: mB.y, radius: 8, label: "Branch B" }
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
  const maxD = 2.2;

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
              const bh = item.v <= 0 ? 0 : Math.max(1.5, (item.v / 100) * maxBarH);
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
        h("span", null, "1D Cross-Section p(y) at Branches"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.blue } },
          `Cov ${res.modeCoveragePct.toFixed(0)}%`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${densH}`, width: "100%", style: { display: "block" } },
        h(
          "defs",
          null,
          h(
            "clipPath",
            { id: "lab02-dens-clip" },
            h("rect", { x: padL, y: padT, width: pw, height: ph })
          )
        ),
        h("rect", {
          x: padL,
          y: padT,
          width: pw,
          height: ph,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h(
          "g",
          { clipPath: "url(#lab02-dens-clip)" },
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
          h("path", { d: flowD, fill: "none", stroke: PALETTE.blue, strokeWidth: 2 })
        ),
        h("text", { x: padL + 4, y: densH - 4, fontSize: 8.5, fill: PALETTE.mute }, "y = -1 (Branch A)"),
        h(
          "text",
          { x: padL + pw - 4, y: densH - 4, textAnchor: "end", fontSize: 8.5, fill: PALETTE.mute },
          "y = +1 (Branch B)"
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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Flow Matching",
      body: "Imagine a delivery robot rolling down a hallway straight toward a concrete pillar. Passing `1 m` above (green **Branch A**, center $\\mu_A$) and passing `1 m` below (blue **Branch B**, center $\\mu_B$) are equally safe. In this lab, you will explore why averaging those two safe routes crashes straight into the pillar, and how **Flow Matching** and **Optimal Transport** guide smooth, straight trajectories cleanly onto either branch.",
      callout: "How L2 regression averages multimodal action/physics branches into obstacles, and how Score SDEs, OT Flow Matching, and 1-step Drifting recover clean bifurcated transport.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Why Physical AI Cares",
      title: "Why Averaging Two Safe Choices Causes a Crash",
      body: "In this lab, you will explore why standard regression fails when multiple valid futures exist, and how modern generative models fix it by transporting whole probability clouds. On this 2D action map, trajectories travel left-to-right across generative progress $\\tau$ from a gray starting cloud ($\\tau = 0$) to a chosen action on the right ($\\tau = 1$). Crossing the red hatched disk means colliding with the pillar.\n\nWhy does standard supervised learning crash here? A neural network trained with **Mean Squared Error (MSE)** minimizes expected squared distance $\\mathbb{E}[\\|\\hat{x}_1 - x_1\\|_2^2]$. As a quick gut check, what single number sits closest in squared distance to both `+1` and `-1`? Their midpoint `0`! Mathematically, MSE always outputs the conditional average $\\hat{x}_1^* = \\mathbb{E}[x_1 \\mid x_0] = \\frac{1}{2}(\\mu_A + \\mu_B)$, steering every red trajectory straight into the pillar. This **neural regression artifact** motivates transporting whole clouds instead of predicting one mean. Next, we learn to read the full transport canvas.",
      callout: "Two equally safe paths around a hazard average into one crash unless the model can sample distinct branches.",
      presetPatch: {
        mode: "mse",
        coupling: "ot",
        tau: 0.72,
        nfe: 8,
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
      title: "Reading Prior Noise (τ = 0), Arrows, and Target Branches (τ = 1)",
      body: "Slide 1 showed how averaging two safe routes creates a crash. To see how generative models fix this, let us read the three visual elements on screen right now.\n\nEvery trajectory starts inside the gray **Prior cloud** on the left ($\\tau = 0$). Think of this cloud as a simple **Gaussian** (bell-curve) pool of random starting seeds $x_0 \\sim p_0$. Across the middle of the canvas, faint arrows draw the model's **velocity field** $v_\\tau(x)$. This field acts like a local current that steers every black bead smoothly from left to right via $dx / d\\tau = v_\\tau(x)$.\n\nOn the far right ($\\tau = 1$), the green **Branch A** and blue **Branch B** rings mark the two safe target clusters. In the top bar, **Collision** reports the share of paths slicing through the red hatched disk. Right now, MSE arrows pull every single seed into the middle regardless of where it began. Next, we see how a generative model splits upper and lower seeds into separate branches.",
      callout: "Gray prior ($\\tau = 0$) holds random starting seeds; velocity arrows steer beads toward green Branch A or blue Branch B ($\\tau = 1$).",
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
      id: "intro-3-branches",
      kicker: "Multimodal Transport",
      title: "How Transporting a Whole Cloud Recovers Both Branches",
      body: "Slide 2 showed MSE pulling the entire gray starting cloud into one middle line. Generative flow and diffusion models flip the problem around. Instead of predicting one compromise point, they learn a continuous **probability transport** map that stretches and splits the starting cloud across all valid outcomes.\n\nWatch the blue trajectories on screen right now. Seeds starting in the upper half of the gray cloud curve cleanly up into green **Branch A**. Seeds starting in the lower half glide down into blue **Branch B**, bypassing the red obstacle completely.\n\nIn the HUD, **Branch Cov** (Branch Coverage) tracks what percentage of valid target modes receive generated paths. `100%` means both safe strategies survive, whereas `50%` warns of mode collapse onto a single choice. Next, we uncover the hidden runtime cost of marching along these paths on a real robot.",
      callout: "Blue Optimal Transport (OT) Flow paths split cleanly around the hazard (`0%` collision, `100%` Branch Cov).",
      presetPatch: {
        mode: "flow",
        coupling: "ot",
        tau: 0.78,
        nfe: 12,
        modeSigma: 0.12,
        sdeNoise: 0.12,
        obsR: 0.25
      },
      visibleLayers: ["trajectories", "obstacle", "modes", "field"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-nfe-budget",
      kicker: "Solver Latency",
      title: "Step Count (NFE): The Speed vs. Accuracy Tradeoff",
      body: "Slide 3 showed that transporting a whole noise cloud solves the multimodal crash problem. Yet real robots and fluid surrogates run under tight millisecond deadlines, so we must count how many times we call the neural network to trace one path. Each call to the steering network counts as one **NFE (Number of Function Evaluations)**.\n\nLook at the purple **Score SDE** diffusion trajectories on screen now. Classic reverse diffusion paths curve sharply and inject random noise kicks at every tick. If you cut the budget down to `4` coarse steps, each jump overshoots the curved bend and misses the target ring, a pure **numerical discretization artifact**.\n\nStraightening trajectories with **Optimal Transport Flow Matching** slashes the needed step count. Even better, **1-Step Drifting** collapses generation down to a single evaluation (`NFE = 1`), keeping `50` to `100 Hz` robot policies both fast and multimodal. Next, you will test each solver family yourself.",
      callout: "Lower NFE makes inference faster, provided trajectories do not curve too sharply to integrate accurately.",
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
      camera: { scale: 1.16, nx: 0.52, ny: 0.50 }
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
      visibleWhen: (p) => {
        const m = String(p.mode ?? "flow");
        return m !== "mse" && m !== "meanflow";
      },
      min: 1,
      max: 32,
      step: 1
    },
    {
      kind: "slider",
      key: "modeSigma",
      label: "Branch Spread σ₁",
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
      description: "Conditional OT ODE bifurcates cleanly into Branch A and Branch B.",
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
      label: "1-Step Equilibrium Drifting",
      description: "Equilibrium-seeking 1-NFE jump (attraction minus repulsion) with high metamer diversity.",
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
      body: "Slides 1 through 4 contrasted single-point averaging against full distribution transport. On screen right now is our simplest baseline: a deterministic neural regressor trained with squared error (**L2 / MSE loss**) on symmetric demonstrations split evenly between green Branch A and blue Branch B, currently suffering a `100%` collision rate against the centered hazard.\n\nA teammate inspects the crashing red bundle and conjectures that the regressor merely misjudged the pillar's exact location, and that moving the hazard aside will make the red paths visibly bend around it. Test that claim directly with the red **Obstacle** handle: find a placement where the collision rate drops below `20%` and check whether the red MSE trajectories actually react, then answer the concept check.",
      tryPrompt: "Test the teammate's claim by finding an Obstacle placement where the collision rate drops below `20%`, observing whether the red MSE paths steer around it, and answer the check.",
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
        prompt: "Find a hazard placement where the MSE collision rate drops below `20%` and verify whether the red paths adapt to the obstacle.",
        hint: "If an L2 regressor ignores the obstacle and always predicts the conditional midpoint between Branch A and Branch B, where must the hazard move so that fixed line stops intersecting it?",
        check: (sim, params) => ensureEval(sim, params).collisionRatePct < 20,
        progressText: (sim, params) =>
          `Collision rate: ${ensureEval(sim, params).collisionRatePct.toFixed(0)}%`,
        insight:
          "The MSE paths never react or split around the obstacle. They only avoid a crash when the invalid middle saddle happens to be empty."
      },
      microCheck: {
        question:
          "A robot learns from human demonstrations that steer equally often left (`+y`) or right (`-y`) around a table leg. If you train a deterministic policy with L2 / MSE loss, what action does it predict?",
        options: [
          "The conditional mean $y = 0$, steering straight into the table leg.",
          "Whichever demonstration branch appeared most recently in the training mini-batch.",
          "A clean `50/50` split that randomly commits to either the left or right safe path.",
          "A path that hugs the outer perimeter of the obstacle at minimum clearance."
        ],
        correctIndex: 0,
        hint: "Which single number $\\hat{y}$ minimizes $\\frac{1}{2}(\\hat{y} - y_A)^2 + \\frac{1}{2}(\\hat{y} + y_A)^2$, and does that minimizer depend on whether an obstacle sits at $y = 0$?",
        explanation:
          "Minimizing expected squared error uniquely recovers the posterior expectation $\\mathbb{E}[x_1 \\mid x_0] = \\frac{1}{2}(\\mu_A + \\mu_B)$, which lands directly on the low-density collision saddle between the two valid modes."
      },
      takeaway:
        "L2 regression collapses multimodal futures onto their conditional average, turning two valid choices into one invalid middle path.",
      whyExplanation:
        "You just refuted the teammate's claim and demonstrated **conditional mean collapse** on a bimodal action space. Even as you relocated the hazard, the MSE trajectories stayed rigidly locked on $y = 0$ because minimizing squared error over symmetric modes always picks the midpoint $\\frac{1}{2}(\\mu_A + \\mu_B)$ halfway between Branch A and Branch B. In physical systems, averaging two valid strategies (or two turbulent eddies) creates an unphysical compromise, which is why Step 2 moves to generative diffusion.",
      camera: { scale: 1.18, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Conditional Mean Collapse",
        formula:
          "\\arg\\min_{\\hat{x}_1} \\mathbb{E}\\!\\left[\\|\\hat{x}_1 - x_1\\|_2^2\\right] = \\mathbb{E}[x_1 \\mid x_0] = \\frac{1}{2}(\\mu_A + \\mu_B)",
        note: "When $p(x_1\\mid x_0) = \\frac{1}{2}\\delta_{\\mu_A} + \\frac{1}{2}\\delta_{\\mu_B}$, the L2 minimizer lands directly on the low-density saddle between valid branches.",
        citations: ["pi0_2024"]
      }
    },
    {
      id: "score-sde",
      title: "Score SDEs & Curved Reverse Diffusion",
      bridgePages: [
        {
          id: "bridge-2a-ode-sde",
          kicker: "Concept Bridge",
          title: "Reverse Diffusion: ODE vs. SDE, Stein Score & Endpoint Error",
          body: "In Step 1, deterministic MSE averaging plowed straight into the obstacle because it could only output one mean path. Generative diffusion solves this by starting from random noise and steering particles along a **differential equation** toward the data cloud. An **ODE** (ordinary differential equation) applies a smooth, deterministic steering rule so the same seed always follows the exact same path. An **SDE** (stochastic differential equation) adds small random **Langevin kicks** at every step so particles explore the full width of each branch.\n\nHow does a **Score SDE** know which way to steer? At every point $x$ and time $t$, it reads a compass arrow pointing uphill toward higher probability density, written $\\nabla_x \\log p_t(x)$ and called the **Stein score**. As a gut check, right at the peak of a target branch the slope flattens to `0`, so the pull stops.\n\nBecause reverse diffusion paths curve sharply, taking too few discrete steps causes overshoot. Watch **Endpoint Err** in the HUD (average landing distance at $\\tau = 1$ from the target sample) and **Branch Cov** as we test integration accuracy next.",
          callout: "ODE = smooth deterministic steering; SDE = steering plus random Langevin kicks. Endpoint Err measures landing accuracy at $\\tau = 1$.",
          presetPatch: {
            mode: "sde",
            coupling: "ot",
            tau: 0.75,
            nfe: 4,
            modeSigma: 0.12,
            sdeNoise: 0.18,
            obsR: 0.25
          },
          visibleLayers: ["trajectories", "obstacle", "modes", "field"],
          canvasStage: "score-sde",
          focusHandles: ["x0"],
          hudIndices: [0, 3, 4],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "On screen right now, the **Score SDE** solver starts at `NFE = 3`, where purple trajectories visibly overshoot Branch A and Branch B and inflate **Endpoint Err**. This overshoot is purely a **numerical discretization artifact** of coarse Euler-Maruyama integration along a curved score field, not an error in the underlying reverse SDE.\n\nA drone engineer argues that simply lowering stochastic noise will fix the landing error at `NFE = 3` without spending more network evaluations. Put that claim to the test: explore the solver's step budget and noise controls until curved-path overshoot vanishes and purple trajectories land cleanly inside both target rings.",
      tryPrompt: "Test whether calming noise alone suffices at coarse step budgets, and find a well-resolved Score SDE integration regime where trajectories land cleanly on both target branches.",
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
        prompt: "Eliminate coarse curved-path discretization overshoot so Score SDE trajectories track the score field accurately and land cleanly inside both branches.",
        hint: "In Euler-Maruyama integration, step size is $\\Delta\\tau = 1/\\mathrm{NFE}$ and drift truncation scales with curvature times $\\Delta\\tau$: why does calming noise alone fail at tiny step budgets, and how does taking finer integration steps change Endpoint Err?",
        check: (sim, params) =>
          Number(params.nfe ?? 3) >= 12 &&
          ensureEval(sim, params).endpointError < 0.28,
        progressText: (sim, params) =>
          `NFEs=${Math.round(Number(params.nfe ?? 3))} · Endpoint Err=${ensureEval(sim, params).endpointError.toFixed(3)}`,
        insight:
          "Smaller integration steps tame curved reverse diffusion drift and stochastic Langevin kicks so particles settle cleanly onto Branch A and Branch B."
      },
      takeaway:
        "Curved reverse Score SDE trajectories require many function evaluations to avoid coarse discretization overshoot.",
      whyExplanation:
        "You just refuted the low-NFE shortcut and resolved the **Euler-Maruyama discretization error** tradeoff on a reverse diffusion process. Even with calmer noise, taking only `3` giant jumps along a sharply curving Stein score field flings beads past the target modes because local truncation error scales with path curvature times $\\Delta\\tau = 1/\\mathrm{NFE}$. Refining the integration budget shrank $\\Delta\\tau$ so trajectories tracked the curved score field cleanly, at the cost of many neural network calls per action.",
      camera: { scale: 1.14, nx: 0.52, ny: 0.50 },
      formalization: {
        label: "Formalize Reverse Score SDE",
        formula:
          "dx = \\left[f(x,t) - g(t)^2 \\nabla_x \\log p_t(x)\\right]dt + g(t)\\,d\\bar{w}",
        note: "DDPM and Score SDEs invert a noising process via the Stein score $\\nabla_x \\log p_t(x)$, incurring curved-path discretization error when NFE is small.",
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
          title: "Why Random Pairing Crosses Paths (and 2-Wasserstein OT Fixes It)",
          body: "In Step 2, **Score SDE** avoided the obstacle but needed many neural network steps because its reverse paths curved sharply. The simplest fix you might try is **Conditional Flow Matching (CFM)**: draw straight interpolation lines from noise $x_0$ to data $x_1$, and train a velocity field to follow them. Yet a subtle trap appears if we pair noise dots and target dots randomly.\n\nUnder **Independent** random pairing, a top noise dot often gets paired with bottom Branch B, while a bottom noise dot gets paired with top Branch A. Those training lines form giant **X-shaped crossings** right in front of the obstacle. Right at the crossing point, an upward arrow and a downward arrow cancel toward `0`, accidentally re-creating Step 1's MSE crash!\n\nHow do we untangle those crossings? Before training on each mini-batch, we pair every seed with a nearby target so total squared travel distance is minimized. That geometric matching is called **2-Wasserstein Optimal Transport (OT)**, and it straightens the flow so trajectories glide cleanly around the hazard.",
          callout: "Random pairing creates crossing X-paths whose velocities cancel in the middle; 2-Wasserstein OT pairing eliminates crossings to straighten the ODE.",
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
      body: "On screen right now, **Conditional Flow Matching (CFM)** is paused early at $\\tau = 0.25$ under **Independent** random pairing, producing tangled X-shaped paths whose opposing arrows pull trajectories straight toward the red obstacle.\n\nA colleague argues that because CFM supervises straight-line interpolants, any random pairing of noise seeds and target actions still separates cleanly around the hazard once you march forward in time. Put that claim to the test: eliminate crossing training pairs and inspect the moving beads late in the transport journey to verify clean two-branch bifurcation.",
      tryPrompt: "Falsify the random-pairing claim by eliminating crossing paths and inspecting the transport beads late in the trajectory to verify clean two-branch separation.",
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
        prompt: "Eliminate X-shaped crossing paths and inspect late-stage transport where beads clearly separate into both safe branches.",
        hint: "Which coupling minimizes squared travel distance $W_2^2$ so upper seeds match the upper branch without crossing downward, and what region of generative time $\\tau \\in [0, 1]$ shows beads approaching the target rings?",
        check: (_sim, params) =>
          String(params.coupling ?? "independent") === "ot" &&
          Number(params.tau ?? 0.25) >= 0.7,
        progressText: (_sim, params) =>
          `Coupling=${String(params.coupling ?? "independent") === "ot" ? "OT Mini-Batch" : "Independent"} · τ=${Number(params.tau ?? 0.25).toFixed(2)}`,
        insight:
          "Mini-batch 2-Wasserstein assignment removes crossing training pairs so the learned ODE velocity field splits cleanly around the obstacle."
      },
      takeaway:
        "Mini-batch optimal transport eliminates crossing training pairs, straightening flow paths so low-NFE ODE integration stays accurate.",
      whyExplanation:
        "You just refuted the random-pairing claim and saw how **2-Wasserstein optimal transport coupling** cures crossing-path cancellation in Conditional Flow Matching. Under independent pairing, top-to-bottom and bottom-to-top training segments intersect near the center, forcing the marginal velocity field to average opposing vectors into the obstacle. Solving mini-batch OT pairs nearest seeds and targets first, straightening trajectories so beads glide cleanly around the hazard in far fewer steps than Score SDE.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Conditional Flow Matching",
        formula:
          "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{\\tau, (x_0, x_1)\\sim\\pi_{\\mathrm{OT}}}\\!\\left[\\left\\|v_\\theta\\big((1-\\tau)x_0 + \\tau x_1,\\, \\tau\\big) - (x_1 - x_0)\\right\\|_2^2\\right]",
        note: "Pairing $(x_0, x_1)$ via optimal transport $\\pi_{\\mathrm{OT}}$ slashes path crossings relative to independent sampling.",
        citations: ["lipman2023"]
      }
    },
    {
      id: "meanflow-drifting",
      title: "1-Step Gaussian-Parzen Drifting",
      bridgePages: [
        {
          id: "bridge-4a-drifting",
          kicker: "Concept Bridge",
          title: "1-Step Drifting vs. MeanFlow & Kernel Diversity Metrics",
          body: "Step 3's Optimal Transport Flow straightened trajectories, yet it still requires multiple ODE steps. How can a model jump from noise to clean multimodal actions in a **single step (`NFE = 1`)**? Two frontier families achieve this. **MeanFlow** distills the time-averaged velocity along a flow, while **Equilibrium Drifting** (rendered here in green) treats generation as a push-pull force balance.\n\nPicture each generated bead feeling two competing forces. Nearby training data pulls the bead inward, while neighboring generated peers push it outward using smooth bell-curve weights of width $\\sigma_1$ (a **Gaussian-Parzen** kernel). As a gut check, if $\\sigma_1$ is tiny, peers barely repel each other and collapse onto tight dots; widen $\\sigma_1$, and repulsion spreads beads across each branch's smooth ring (**continuous manifold**).\n\nWatch the canvas pills and Inspector: $\\sigma_{\\mathrm{intra}}$ tracks within-branch spread (diversity), $d_{\\mathrm{NN}}$ tracks distance to the nearest memorized training dot, and $B_{\\mathrm{eff}}(\\sigma)$ counts effective distinct peers after kernel weighting (producing **metamers**, distinct valid outputs matching the same target statistics). Next, you will tune that kernel spread yourself.",
          callout: "Drifting balances data attraction against peer repulsion in 1 NFE; MeanFlow is a separate average-velocity distillation family.",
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
          canvasStage: "synthesis",
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, **1-Step Gaussian-Parzen Drifting** (`NFE = 1`, green paths) clears the obstacle in a single network evaluation, yet a narrow kernel packs particles tightly near each ring center, leaving within-branch spread $\\sigma_{\\mathrm{intra}}$ and effective peer count $B_{\\mathrm{eff}}(\\sigma)$ small.\n\nA reviewer argues that any single-step generator collapses onto narrow point prototypes and cannot fill a broad continuous action manifold without switching back to a multi-step ODE. Staying at `NFE = 1`, test whether adjusting the Gaussian-Parzen kernel scale lets single-step samples disperse broadly across both safe target rings without colliding with the obstacle.",
      tryPrompt: "Falsify the point-collapse claim at `NFE = 1` by finding a kernel regime where single-step samples disperse broadly across both target rings.",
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
        prompt: "Keep single-step drifting (`NFE = 1`) active while expanding within-branch manifold diversity $\\sigma_{\\mathrm{intra}}$ and effective peer count $B_{\\mathrm{eff}}(\\sigma)$ across both rings.",
        hint: "In Gaussian-Parzen equilibrium drifting, how does changing kernel bandwidth $\\sigma_1$ shift the balance between peer repulsion and tight center attraction inside $B_{\\mathrm{eff}}(\\sigma)$?",
        check: (_sim, params) =>
          String(params.mode ?? "meanflow") === "meanflow" &&
          Number(params.modeSigma ?? 0.08) >= 0.18,
        progressText: (sim, params) => {
          const res = ensureEval(sim, params);
          return `Solver=${String(params.mode ?? "meanflow") === "meanflow" ? "1-Step Drift" : String(params.mode)} · B_eff=${res.bEff.toFixed(1)} · σ_intra=${res.intraModeSpread.toFixed(3)}`;
        },
        insight:
          "Peer repulsion keeps particles distributed across each branch's continuous manifold in a single NFE instead of collapsing onto memorized training points."
      },
      takeaway:
        "Gaussian-Parzen drifting balances attraction and repulsion to preserve multimodal diversity in a single network evaluation.",
      whyExplanation:
        "You just refuted the point-collapse claim by tuning the attraction-versus-repulsion kernel bandwidth in **1-Step Equilibrium Drifting**. Broadening the Gaussian-Parzen width $\\sigma_1$ strengthened peer repulsion relative to tight center attraction, lifting both within-branch spread $\\sigma_{\\mathrm{intra}}$ and effective kernel batch size $B_{\\mathrm{eff}}(\\sigma)$. That balance lets real-time `100 Hz` robot policies generate diverse, obstacle-free actions in one pass (`NFE = 1`) without memorizing discrete training points.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Equilibrium Drifting & B_eff(σ)",
        formula:
          "\\mathbf{V}_\\sigma(x) = \\sum_j w_j^+(x)\\,y_j^+ - \\sum_k w_k^-(x)\\,y_k^-, \\qquad B_{\\mathrm{eff}}(\\sigma) = \\frac{B}{(1 + \\rho_\\sigma^2)^D}",
        note: "With $\\rho_\\sigma = \\tanh(\\sigma^{-2})$, equilibrium drifting scales effective kernel batch size cleanly while enforcing physical constraints.",
        citations: ["drifting2026", "pbfm2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-02-mse-geometry",
      title: "Geometry of Squared-Error Collapse",
      question:
        "A robotic arm sees two valid grasp trajectories symmetrically placed at $+y$ and $-y$ around a glass vase at $y = 0$. A teammate proposes pushing the two demonstration branches twice as far apart (`±2y`) so an MSE policy can distinguish them. Why does this fix fail?",
      options: [
        "MSE fits only Branch A and ignores demonstrations from Branch B once separation exceeds the obstacle radius.",
        "By symmetry, the L2 conditional mean $\\frac{1}{2}(\\mu_A + \\mu_B)$ remains locked at $y = 0$, steering straight through the vase at any separation.",
        "Widening the gap injects larger stochastic Langevin kicks that push paths sideways into the vase.",
        "Separating the modes forces MSE regression to double its ODE step count until control latency expires."
      ],
      correctIndex: 1,
      hint: "What is the average of `+0.6` and `-0.6` versus `+2.0` and `-2.0`, and where does that midpoint land relative to the glass vase?",
      explanation:
        "By symmetry, the Bayes-optimal L2 minimizer is always the conditional expectation $\\mathbb{E}[x_1 \\mid x_0] = \\frac{1}{2}(\\mu_A + \\mu_B) = 0$. Spreading the two valid modes farther apart increases conditional variance without ever moving their midpoint out of the hazard.",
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
      title: "Discretization Error in Low-NFE Score SDEs",
      question:
        "To meet a `50 Hz` drone control budget, an engineer slashes a curved **Score SDE** policy from `NFE = 16` down to `NFE = 3`, arguing that landing accuracy should stay intact because the learned Stein score weights did not change. What is the flaw in this argument?",
      options: [
        "Coarse Euler-Maruyama increments ($\\Delta\\tau = 1/3$) overshoot strongly curved score trajectories and amplify stochastic kick variance, inflating Endpoint Err.",
        "Cutting NFE converts the Score SDE into a 1-step Equilibrium Drifting jump with zero discretization error.",
        "Lowering NFE increases wall-clock latency because each remaining step must invert a global Hessian matrix.",
        "Smaller NFE exclusively drops Branch B while landing `100%` of trajectories accurately on Branch A."
      ],
      correctIndex: 0,
      hint: "Even if the true score field $\\nabla_x\\log p_t(x)$ is exact, how does Euler-Maruyama truncation error scale when step size $\\Delta\\tau = 1/\\mathrm{NFE}$ grows by more than `5x` along a curved path?",
      explanation:
        "Exact score weights do not eliminate numerical integration error. With only `3` Euler-Maruyama steps, large $\\Delta\\tau$ increments overshoot curved reverse-diffusion drift (error $\\propto \\|\\dot{v}\\|\\Delta\\tau$) and leave Brownian kicks poorly averaged ($O(\\sqrt{\\Delta\\tau})$), inflating Endpoint Err.",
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
        "In **Conditional Flow Matching**, both **Independent** random pairing and **Mini-Batch Optimal Transport (OT)** supervise straight conditional segments $(1-\\tau)x_0 + \\tau x_1$. Why does OT pairing still yield dramatically straighter, collision-free ODE paths?",
      options: [
        "OT pairing adds extra Langevin diffusion noise at $\\tau = 0.5$ to shake trajectories away from obstacles.",
        "OT pairing drops half the training demonstrations so the velocity field only models a single unimodal target.",
        "OT pairing minimizes squared travel distance $W_2^2$ to eliminate X-shaped segment crossings whose opposing velocities otherwise average toward the obstacle.",
        "OT pairing replaces the first-order ODE with a `100`-step stochastic reverse SDE."
      ],
      correctIndex: 2,
      hint: "At a point where a downward-sloping training segment crosses an upward-sloping training segment, what does the marginal velocity field average those two opposite vectors to?",
      explanation:
        "Random independent pairing matches upper seeds to lower targets and lower seeds to upper targets. Where those straight segments intersect, the marginal velocity field averages opposing directions, bending paths toward the central hazard. Minimizing $W_2^2$ removes crossings so flows stay straight and low-NFE accurate.",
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
      title: "Removing Peer Repulsion in 1-Step Drifting",
      question:
        "Suppose you delete the negative **peer repulsion** term ($-\\sum_k w_k^- y_k^-$) from **1-Step Gaussian-Parzen Drifting** so generated samples feel only positive attraction toward training data. What happens to within-branch diversity $\\sigma_{\\mathrm{intra}}$?",
      options: [
        "Within-branch diversity doubles because samples stop interfering with one another.",
        "The generator automatically reverts to a `16`-step Probability Flow ODE.",
        "Trajectories divert straight through the obstacle center just like MSE regression.",
        "Generated samples collapse onto tight memorized data centers, shrinking $\\sigma_{\\mathrm{intra}}$ and destroying continuous manifold coverage."
      ],
      correctIndex: 3,
      hint: "Without any outward force keeping generated peers apart, where does pure attraction toward local data averages pull every particle inside a branch?",
      explanation:
        "Equilibrium drifting achieves distributional balance $\\mathbf{V}_\\sigma(x) = 0$ at $q = p$ specifically because positive data attraction ($w^+$) is countered by negative peer repulsion ($w^-$). Removing repulsion collapses particles onto local mode peaks or memorized training points, crushing $\\sigma_{\\mathrm{intra}}$.",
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
        "A manipulation controller must generate multimodal obstacle-avoiding action chunks at `50-100 Hz` on an onboard robot GPU. Which progression orders these methods from worst-suited to best-suited when both safety and millisecond latency bind?",
      options: [
        "MSE (averages into hazard) -> high-NFE Score SDE (multimodal but slow) -> OT Flow / 1-Step Drifting (multimodal at low or single NFE).",
        "1-Step Drifting -> OT Flow -> MSE (fastest and safest around centered obstacles).",
        "High-NFE Score SDE -> MSE (single-step and collision-free) -> OT Flow.",
        "All four solvers produce identical trajectories and identical runtime latency once trained on bimodal data."
      ],
      correctIndex: 0,
      hint: "Which solver fails on safety regardless of speed, which succeeds on safety only by burning many network calls, and which preserves both branches at low or single NFE?",
      explanation:
        "MSE fails completely on multimodal obstacle avoidance by averaging safe branches into a collision. Score SDEs recover both branches but burn many NFEs along curved paths. OT Flow Matching cuts steps sharply via straight paths, and 1-Step Drifting reaches `NFE = 1` for tight real-time control budgets.",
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
      id: "dd-intro-1-hook",
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "Why L2 Loss Produces Conditional Mean Collapse in Robotics",
      category: "theory",
      markdown:
        "For any conditional action distribution $p(a \\mid o)$ given observation $o$, minimizing expected L2 risk $\\mathbb{E}[\\|\\hat{a}(o) - a\\|_2^2]$ has the unique Bayes-optimal solution $\\hat{a}^*(o) = \\mathbb{E}[a \\mid o]$ [@chi2023diffusion]. When expert demonstrations form two disjoint safe modes (passing left or right of an obstacle), the expectation falls inside the zero-density forbidden gap between them. Vision-Language-Action architectures like $\\pi_0$ [@pi0_2024] replace MSE regression heads with generative flow or diffusion heads specifically to preserve multimodality.",
      formula:
        "\\hat{a}^*(o) = \\arg\\min_{\\hat{a}} \\mathbb{E}_{a\\sim p(\\cdot\\mid o)}\\!\\left[\\|\\hat{a}-a\\|_2^2\\right] = \\mathbb{E}[a\\mid o]",
      citations: ["chi2023diffusion", "pi0_2024"]
    },
    {
      id: "dd-intro-2-visual",
      slideId: "intro-2-visual",
      title: "Probability Paths & Continuity Equation in Generative Transport",
      category: "theory",
      markdown:
        "Continuous generative models evolve a simple Gaussian prior $p_0 = \\mathcal{N}(0, I)$ into a complex target distribution $p_1$ along a time-indexed density path $p_\\tau(x)$ for $\\tau \\in [0, 1]$ [@song2021; @lipman2023]. Moving particles according to an ODE velocity field $dx/d\\tau = v_\\tau(x)$ conserves total probability mass via the **continuity equation** $\\partial_\\tau p_\\tau + \\nabla\\cdot(p_\\tau v_\\tau) = 0$, the exact same mass-conservation PDE studied in fluid mechanics.",
      formula:
        "\\frac{\\partial p_\\tau(x)}{\\partial \\tau} + \\nabla\\cdot\\big(p_\\tau(x)\\,v_\\tau(x)\\big) = 0, \\qquad p_0 = \\mathcal{N}(0, I)",
      citations: ["song2021", "lipman2023"]
    },
    {
      id: "dd-intro-3-branches",
      slideId: "intro-3-branches",
      title: "Bifurcating Transport Maps & Mode Coverage",
      category: "architecture",
      markdown:
        "A smooth velocity field $v_\\tau(x)$ creates a diffeomorphism (an invertible continuous deformation) on the support of the prior cloud, partitioning the Gaussian noise space along a decision separatrix between Branch A and Branch B [@lipman2023]. Unlike GANs that can silently drop modes (`50%` coverage), likelihood-based diffusion and flow-matching objectives supervise every training demonstration, guaranteeing full mode coverage across all behavioral branches [@chi2023diffusion].",
      formula:
        "\\psi_1(x_0) = x_0 + \\int_0^1 v_\\tau\\big(\\psi_\\tau(x_0)\\big)\\,d\\tau, \\qquad (\\psi_1)_{\\#} p_0 = p_1",
      citations: ["lipman2023", "chi2023diffusion"]
    },
    {
      id: "dd-intro-4-nfe-budget",
      slideId: "intro-4-nfe-budget",
      title: "Inference Latency, NFE & Closed-Loop Control Rates",
      category: "systems",
      markdown:
        "Every numerical integration step calls the denoising neural backbone once, so wall-clock action latency scales linearly with NFE [@ho2020; @song2021]. Running a `300M`-parameter action expert for `100` DDPM steps takes hundreds of milliseconds, missing `50 Hz` (`20 ms`) robot control budgets. Straightening trajectories with flow matching cuts required evaluations to `5-10` Euler steps in systems like $\\pi_0$ [@pi0_2024], and single-step methods push latency down to `NFE = 1`.",
      formula:
        "t_{\\mathrm{infer}} \\approx \\mathrm{NFE} \\cdot t_{\\mathrm{fwd}}(\\theta) \\le \\frac{1}{f_{\\mathrm{ctrl}}}",
      citations: ["ho2020", "song2021", "pi0_2024"]
    },
    {
      id: "dd-mse-averaging",
      slideId: "mse-averaging",
      title: "Spectral Blurring & Multimodal Failure in Physical Surrogates",
      category: "theory",
      markdown:
        "Conditional mean collapse hurts physical simulation surrogates just as severely as robot policies [@pbfm2026]. In chaotic turbulent flows, two slightly shifted vortex realizations share the same coarse initial state; training a deterministic surrogate with L2 loss averages out phase-shifted eddies, erasing high-wavenumber kinetic energy (spectral collapse). Generative sampling restores sharp, physically realizable fields rather than blurry ensemble averages [@pi0_2024].",
      formula:
        "\\mathrm{Var}(x_1 \\mid x_0) = \\mathbb{E}[\\|x_1 - \\mathbb{E}[x_1\\mid x_0]\\|^2 \\mid x_0] > 0 \\implies \\text{L2 blurs fine structure}",
      citations: ["pbfm2026", "pi0_2024"]
    },
    {
      id: "dd-bridge-2a-ode-sde",
      slideId: "bridge-2a-ode-sde",
      title: "Probability Flow ODE vs. Reverse-Time Score SDE",
      category: "theory",
      markdown:
        "Anderson's theorem shows that any forward noising SDE $dx = f(x,t)\\,dt + g(t)\\,dw$ admits both a reverse-time SDE and a deterministic **Probability Flow ODE** sharing the exact same marginal densities $p_t(x)$ at every time $t$ [@song2021; @ho2020]. The SDE adds stochastic Langevin noise $g(t)\\,d\\bar{w}$ that can help correct small score estimation errors at high step counts, whereas the deterministic ODE enables exact likelihood evaluation and faster higher-order solvers.",
      formula:
        "dx = \\left[f(x,t) - \\frac{1}{2}g(t)^2 \\nabla_x\\log p_t(x)\\right]dt \\quad \\text{(Probability Flow ODE)}",
      citations: ["ho2020", "song2021"]
    },
    {
      id: "dd-score-sde",
      slideId: "score-sde",
      title: "Euler-Maruyama Discretization Error & Local Truncation Scaling",
      category: "systems",
      markdown:
        "Discretizing a reverse Score SDE with step size $\\Delta t = 1 / \\mathrm{NFE}$ via Euler-Maruyama introduces strong error scaling as $O(\\sqrt{\\Delta t})$ from the Brownian increment $\\sqrt{\\Delta t}\\,\\epsilon$ and drift error proportional to trajectory curvature $\\|\\dot{v}\\|\\,\\Delta t$ [@song2021; @ho2020]. When $\\mathrm{NFE}$ is too small (`3-4` steps), particles overshoot sharp bends near multimodal branches. Higher-order exponential integrators or straightened flows are needed for low-NFE robotic deployment [@chi2023diffusion].",
      formula:
        "x_{k+1} = x_k + \\Delta t\\left[f(x_k, t_k) - g(t_k)^2 s_\\theta(x_k, t_k)\\right] + g(t_k)\\sqrt{\\Delta t}\\,\\epsilon_k",
      citations: ["ho2020", "song2021", "chi2023diffusion"]
    },
    {
      id: "dd-bridge-ot-pairing",
      slideId: "bridge-ot-pairing",
      title: "2-Wasserstein Optimal Transport & Dynamic Benamou-Brenier Principle",
      category: "theory",
      markdown:
        "The Benamou-Brenier theorem proves that the minimum kinetic-energy flow transporting $p_0$ to $p_1$ moves every particle along a non-crossing straight line at constant speed, achieving the squared 2-Wasserstein distance $W_2^2(p_0, p_1)$ [@lipman2023]. In practice, solving a small exact or Sinkhorn linear assignment problem over each training mini-batch approximates this optimal coupling $\\pi_{\\mathrm{OT}}$, slashing path curvature and conditional velocity variance.",
      formula:
        "W_2^2(p_0, p_1) = \\inf_{\\pi \\in \\Pi(p_0, p_1)} \\mathbb{E}_{(x_0, x_1)\\sim\\pi}\\!\\left[\\|x_1 - x_0\\|_2^2\\right]",
      citations: ["lipman2023"]
    },
    {
      id: "dd-cfm-ot",
      slideId: "cfm-ot",
      title: "Conditional Flow Matching Equivalence & Action-Chunk Rollout",
      category: "architecture",
      markdown:
        "Flow Matching proves that regressing a network $v_\\theta(x_\\tau, \\tau)$ onto the simple conditional vector $x_1 - x_0$ along straight interpolants $x_\\tau = (1-\\tau)x_0 + \\tau x_1$ has the exact same gradient with respect to $\\theta$ as matching the intractable marginal flow field [@lipman2023]. In embodied VLA systems like $\\pi_0$ [@pi0_2024], this objective trains a lightweight flow expert over action chunks `(B, H=50, A=7)` that integrates cleanly in just `5-10` Euler steps.",
      formula:
        "\\nabla_\\theta \\mathcal{L}_{\\mathrm{FM}}(\\theta) = \\nabla_\\theta \\mathcal{L}_{\\mathrm{CFM}}(\\theta), \\qquad \\mathbf{A}^{\\tau+\\Delta\\tau} = \\mathbf{A}^{\\tau} + \\Delta\\tau\\,v_\\theta(\\mathbf{A}^\\tau, \\tau \\mid \\mathbf{o}_t)",
      citations: ["lipman2023", "pi0_2024"]
    },
    {
      id: "dd-bridge-4a-drifting",
      slideId: "bridge-4a-drifting",
      title: "MeanFlow Average-Velocity Distillation vs. Equilibrium Drifting",
      category: "architecture",
      markdown:
        "Single-step generative models avoid multi-step ODE loops through two distinct mathematical mechanisms. **MeanFlow** [@meanflow2025] learns the interval-averaged velocity $u(x_t, r, t) = \\frac{1}{t-r}\\int_r^t v(x_\\tau, \\tau)\\,d\\tau$ via a Jacobian-vector identity so one jump reproduces the full integral. **Equilibrium Drifting** [@drifting2026] instead defines an attraction-minus-repulsion kernel field $\\mathbf{V}_\\sigma(x)$ whose unique fixed point is $q = p$, driving a 1-NFE generator directly to distributional equilibrium without trajectory distillation.",
      formula:
        "u(x_t, r, t) = v(x_t, t) - (t - r)\\frac{d}{dt}u(x_t, r, t) \\quad \\text{(MeanFlow)} \\quad \\text{vs.} \\quad \\mathbf{V}_\\sigma(q) = 0 \\iff q = p",
      citations: ["meanflow2025", "drifting2026"]
    },
    {
      id: "dd-meanflow-drifting",
      slideId: "meanflow-drifting",
      title: "Gaussian-Parzen Kernel ESS Collapse & Metamer Generalization",
      category: "systems",
      markdown:
        "In Equilibrium Drifting [@drifting2026], softmax attraction weights $w_j^+(x) \\propto \\exp(-\\|x - y_j^+\\|^2 / (2\\sigma^2))$ pull generated samples toward data while peer weights $w_k^-(x)$ repel generated neighbors to prevent point memorization. In $D$ dimensions, overly sharp kernels collapse the effective peer count according to $B_{\\mathrm{eff}}(\\sigma) = B / (1 + \\rho_\\sigma^2)^D$ with $\\rho_\\sigma = \\tanh(\\sigma^{-2})$. Choosing $\\sigma$ in the sweet spot preserves metamer diversity while remaining compatible with physics constraints [@pbfm2026; @pi0_2024].",
      formula:
        "w_j^+(x) = \\frac{\\exp\\!\\left(-\\|x-y_j^+\\|^2/(2\\sigma^2)\\right)}{\\sum_m \\exp\\!\\left(-\\|x-y_m^+\\|^2/(2\\sigma^2)\\right)}, \\qquad B_{\\mathrm{eff}}(\\sigma) = \\frac{B}{(1 + \\rho_\\sigma^2)^D}",
      citations: ["drifting2026", "pbfm2026", "pi0_2024"]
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
        label: "Branch Cov",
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
    const showSynthBand = String(ctx.params.mode ?? "flow") === "meanflow";
    const vp = getWorldViewport(ctx.safe, showSynthBand);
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
    const showSynthBand = hasLayer(state, "synthesis") && fp.mode === "meanflow";

    const frame = drawPanelFrame(
      ctx,
      safe.x + 16,
      safe.y + 16,
      safe.w - 32,
      safe.h - 32,
      safe.w < 500
        ? "OT vs. MSE Paths"
        : "2D Bimodal Transport: Conditional Mean vs Marginal Flow Field",
      `τ=${tau.toFixed(2)} · NFE=${fp.nfe} · ${fp.coupling === "ot" ? "OT" : "Indep"} · ${
        fp.mode === "mse"
          ? "MSE"
          : fp.mode === "sde"
          ? "SDE"
          : fp.mode === "flow"
          ? "OT Flow"
          : "Drifting"
      }`,
      fp.mode === "mse" ? PALETTE.red : PALETTE.blue
    );

    const vp = getWorldViewport(safe, showSynthBand);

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

    const pillBounds = { x: frame.x, y: frame.y, w: frame.w, h: frame.h };
    if (showSynthBand) {
      drawPillRow(
        ctx,
        [
          {
            text: `B_eff(σ)=${res.bEff.toFixed(1)}`,
            color: PALETTE.green,
            border: `${PALETTE.green}66`
          },
          {
            text: `σ_intra=${res.intraModeSpread.toFixed(3)}`,
            color: PALETTE.green,
            border: `${PALETTE.green}66`
          }
        ],
        frame.x,
        frame.y + 10,
        frame.w,
        { align: frame.w < 360 ? "center" : "right" }
      );
    }

    // Status pill near obstacle
    const minStatusY = showSynthBand ? frame.y + 32 : frame.y + 18;
    const statusY = clamp(obsPx.y + obsRPx + 15, minStatusY, frame.y + frame.h - 14);
    drawPillLabel(
      ctx,
      res.collisionRatePct > 15
        ? `COLLISION (${res.collisionRatePct.toFixed(0)}%)`
        : `CLEAR (${res.collisionRatePct.toFixed(0)}% hit)`,
      clamp(obsPx.x, frame.x + 70, frame.x + frame.w - 70),
      statusY,
      {
        color: res.collisionRatePct > 15 ? PALETTE.red : PALETTE.green,
        border: res.collisionRatePct > 15 ? PALETTE.red : PALETTE.green,
        bounds: pillBounds
      }
    );

    const handleBounds = {
      x: frame.x,
      y: showSynthBand ? frame.y + 22 : frame.y,
      w: frame.w,
      h: Math.max(40, frame.h - (showSynthBand ? 22 : 0))
    };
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
        active: state.activeHandle === h.id,
        bounds: handleBounds
      });
    }
  },
  Inspector: Lab02Inspector
};
