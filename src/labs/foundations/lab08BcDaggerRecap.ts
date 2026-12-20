import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type BcDaggerResult,
  type CnfVsFlowFlops,
  type RecapGrpoResult,
  type Vec2,
  computeCnfVsFlowFlops,
  corridorCenterY,
  evaluateBcVsDagger,
  evaluateRecapVsGrpo
} from "../../sim/foundationsControlSys";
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

interface LayerFlags {
  corridor: boolean;
  flops: boolean;
  rl: boolean;
}

export interface Lab08Sim {
  bendAmp: number;
  epsPerturb: number;
  obsY: number;
  animPhase: number;
  bcDagger: BcDaggerResult;
  recapGrpo: RecapGrpoResult;
  flops: CnfVsFlowFlops;
  lastKey: string;
  activeLayers: LayerFlags;
}

const DOM_X_MIN = -1.05;
const DOM_X_MAX = 1.05;
const DOM_Y_MIN = -0.82;
const DOM_Y_MAX = 0.82;

function ensureLab08(sim: Lab08Sim, params: LabParams) {
  const daggerRounds = Number(params.daggerRounds ?? 3);
  const corridorHalfWidth = Number(params.corridorHalfWidth ?? 0.16);
  const cnfDim = Number(params.cnfDim ?? 16);
  const odeSteps = Number(params.odeSteps ?? 20);
  const recapThreshold = Number(params.recapThreshold ?? 0.15);
  const grpoEps = Number(params.grpoEps ?? 0.2);

  const key = [
    sim.bendAmp.toFixed(3),
    sim.epsPerturb.toFixed(3),
    sim.obsY.toFixed(3),
    daggerRounds.toFixed(0),
    corridorHalfWidth.toFixed(3),
    cnfDim.toFixed(0),
    odeSteps.toFixed(0),
    recapThreshold.toFixed(2),
    grpoEps.toFixed(2)
  ].join("|");

  if (key !== sim.lastKey) {
    sim.bcDagger = evaluateBcVsDagger({
      nDemos: 5,
      epsPerturb: sim.epsPerturb,
      daggerRounds,
      bendAmp: sim.bendAmp,
      corridorHalfWidth,
      regLambda: 0.018
    });
    sim.recapGrpo = evaluateRecapVsGrpo({
      obsY: sim.obsY,
      obsR: 0.24,
      recapThreshold,
      grpoEps
    });
    sim.flops = computeCnfVsFlowFlops({
      dim: cnfDim,
      width: 128,
      depth: 4,
      odeSteps,
      hutchinsonProbes: 1
    });
    sim.lastKey = key;
  }
}

interface LayoutBoxes {
  mainPanel: { x: number; y: number; w: number; h: number };
  flopsPanel: { x: number; y: number; w: number; h: number };
  rlPanel: { x: number; y: number; w: number; h: number };
  mapX0: number;
  mapY0: number;
  mapW: number;
  mapH: number;
  scale: number;
}

function getLayerFlags(state: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }): LayerFlags {
  return {
    corridor: hasLayer(state, "corridor"),
    flops: hasLayer(state, "flops"),
    rl: hasLayer(state, "rl")
  };
}

function computeLayout(safe: SafeRect, layers: LayerFlags): LayoutBoxes {
  const pad = 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(180, safe.h - pad * 2);
  const gap = 12;

  const onlyCorridor = layers.corridor && !layers.flops && !layers.rl;
  const onlyFlops = !layers.corridor && layers.flops && !layers.rl;
  const onlyRl = !layers.corridor && !layers.flops && layers.rl;
  const stackVert = safe.w < 580 || safe.w < safe.h * 0.95;

  let mainPanel = { x: x0, y: y0, w, h };
  let flopsPanel = { x: x0, y: y0, w, h };
  let rlPanel = { x: x0, y: y0, w, h };

  if (onlyCorridor) {
    mainPanel = { x: x0, y: y0, w, h };
  } else if (onlyFlops) {
    flopsPanel = { x: x0, y: y0, w, h };
  } else if (onlyRl && stackVert) {
    const topH = Math.max(120, Math.round((h - gap) * 0.56));
    mainPanel = { x: x0, y: y0, w, h: topH };
    rlPanel = { x: x0, y: y0 + topH + gap, w, h: Math.max(88, h - topH - gap) };
  } else if (onlyRl) {
    const rightW = clamp(w * 0.4, 210, 340);
    const leftW = Math.max(180, w - rightW - gap);
    mainPanel = { x: x0, y: y0, w: leftW, h };
    rlPanel = { x: x0 + leftW + gap, y: y0, w: rightW, h };
  } else if (stackVert) {
    const topH = Math.max(115, Math.round((h - gap * 2) * 0.46));
    const remH = Math.max(110, h - topH - gap * 2);
    const fH = Math.max(54, Math.round(remH * 0.46));
    mainPanel = { x: x0, y: y0, w, h: topH };
    flopsPanel = { x: x0, y: y0 + topH + gap, w, h: fH };
    rlPanel = { x: x0, y: y0 + topH + gap + fH + gap, w, h: Math.max(56, remH - fH) };
  } else {
    // Full 3-panel Sandbox view
    const rightW = clamp(w * 0.35, 190, 300);
    const leftW = Math.max(160, w - rightW - gap);
    const topRightH = Math.max(95, (h - gap) * 0.46);
    const botRightH = Math.max(100, h - gap - topRightH);
    mainPanel = { x: x0, y: y0, w: leftW, h };
    flopsPanel = { x: x0 + leftW + gap, y: y0, w: rightW, h: topRightH };
    rlPanel = { x: x0 + leftW + gap, y: y0 + topRightH + gap, w: rightW, h: botRightH };
  }

  const fx = mainPanel.x + 12;
  const fy = mainPanel.y + 36;
  const fw = Math.max(20, mainPanel.w - 24);
  const fh = Math.max(20, mainPanel.h - 48);
  const domW = DOM_X_MAX - DOM_X_MIN;
  const domH = DOM_Y_MAX - DOM_Y_MIN;
  const scale = Math.min((fw - 16) / domW, (fh - 16) / domH);
  const mapW = domW * scale;
  const mapH = domH * scale;
  const mapX0 = fx + (fw - mapW) * 0.5;
  const mapY0 = fy + (fh - mapH) * 0.5;

  return {
    mainPanel,
    flopsPanel,
    rlPanel,
    mapX0,
    mapY0,
    mapW,
    mapH,
    scale
  };
}

function domToPx(lay: LayoutBoxes, x: number, y: number): Vec2 {
  return {
    x: lay.mapX0 + (x - DOM_X_MIN) * lay.scale,
    y: lay.mapY0 + (DOM_Y_MAX - y) * lay.scale
  };
}

function pxToDom(lay: LayoutBoxes, px: number, py: number): Vec2 {
  return {
    x: clamp((px - lay.mapX0) / lay.scale + DOM_X_MIN, DOM_X_MIN + 0.05, DOM_X_MAX - 0.05),
    y: clamp(DOM_Y_MAX - (py - lay.mapY0) / lay.scale, DOM_Y_MIN + 0.05, DOM_Y_MAX - 0.05)
  };
}

const Lab08Inspector: React.FC<LabInspectorProps<Lab08Sim>> = ({ sim, params }) => {
  ensureLab08(sim, params);
  const grpoEps = Number(params.grpoEps ?? 0.2);
  const roundErrs = sim.bcDagger.roundErrors;
  const maxErr = Math.max(0.25, ...roundErrs);
  const svgW = 264;
  const svgH = 74;
  const padL = 26;
  const padR = 10;
  const padT = 10;
  const padB = 18;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const errPath = roundErrs
    .map((e, i) => {
      const px = padL + (i / Math.max(1, roundErrs.length - 1)) * plotW;
      const py = padT + (1 - clamp(e / maxErr, 0, 1)) * plotH;
      return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");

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
        h("span", null, "DAgger Rollout Drift Across Rounds"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.green } },
          `${sim.bcDagger.bcMeanErr.toFixed(3)} → ${sim.bcDagger.daggerMeanErr.toFixed(3)}`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${svgH}`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: padL,
          y: padT,
          width: plotW,
          height: plotH,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h(
          "text",
          { x: padL - 3, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute },
          maxErr.toFixed(2)
        ),
        h(
          "text",
          { x: padL - 3, y: padT + plotH, textAnchor: "end", fontSize: 8, fill: PALETTE.mute },
          "0"
        ),
        errPath ? h("path", { d: errPath, fill: "none", stroke: PALETTE.green, strokeWidth: 2.1 }) : null,
        roundErrs.map((e, i) => {
          const px = padL + (i / Math.max(1, roundErrs.length - 1)) * plotW;
          const py = padT + (1 - clamp(e / maxErr, 0, 1)) * plotH;
          return h("circle", {
            key: i,
            cx: px,
            cy: py,
            r: 3,
            fill: i === 0 ? PALETTE.orange : PALETTE.green,
            stroke: PALETTE.white,
            strokeWidth: 1
          });
        }),
        h(
          "text",
          { x: padL + plotW * 0.5, y: svgH - 4, textAnchor: "middle", fontSize: 8.5, fill: PALETTE.mute },
          `Round 0 (BC) .. Round ${roundErrs.length - 1} · N=${sim.bcDagger.datasetSize}`
        )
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
        h("span", null, `GRPO (G=8) Clipping [1−ε, 1+ε]`),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.purple } },
          `${sim.recapGrpo.grpoClippedCount}/8 clipped`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} 86`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: ((1 - grpoEps) / 1.6) * svgW,
          y: 2,
          width: ((2 * grpoEps) / 1.6) * svgW,
          height: 70,
          fill: "rgba(98, 80, 214, 0.08)",
          stroke: `${PALETTE.purple}44`,
          strokeDasharray: "3 2"
        }),
        sim.recapGrpo.grpoRollouts.map((r, i) => {
          const y = 6 + i * 8.2;
          const xRaw = clamp(r.rawRatio / 1.6, 0, 1) * svgW;
          const xClip = clamp(r.clippedRatio / 1.6, 0, 1) * svgW;
          const color = r.advantage >= 0 ? PALETTE.green : PALETTE.orange;
          return h(
            "g",
            { key: i },
            h("line", {
              x1: 0,
              y1: y,
              x2: xRaw,
              y2: y,
              stroke: `${color}55`,
              strokeWidth: 2.2
            }),
            h("circle", { cx: xRaw, cy: y, r: 2.1, fill: PALETTE.mute }),
            h("circle", {
              cx: xClip,
              cy: y,
              r: 2.8,
              fill: r.wasClipped ? PALETTE.red : color
            })
          );
        }),
        h(
          "text",
          { x: svgW * 0.5, y: 82, textAnchor: "middle", fontSize: 8.5, fill: PALETTE.mute },
          `Clip band [${(1 - grpoEps).toFixed(2)}, ${(1 + grpoEps).toFixed(2)}] · Red = clipped r_i`
        )
      )
    )
  );
};

function buildLab08Handles(
  safe: SafeRect,
  state: LabRenderState<Lab08Sim>
): DragHandle[] {
  const layers = getLayerFlags(state);
  state.sim.activeLayers = layers;
  const lay = computeLayout(safe, layers);
  const viewMode = String(state.params.viewMode ?? "corridor");
  const bendPt = domToPx(lay, 0.5, corridorCenterY(0.5, state.sim.bendAmp));
  const pertPt = domToPx(
    lay,
    -0.9,
    corridorCenterY(-0.9, state.sim.bendAmp) + state.sim.epsPerturb
  );
  const obsPt = domToPx(lay, 0.0, state.sim.obsY);

  if (state.mode === "guided") {
    if (layers.corridor) {
      return [
        { id: "perturb", x: pertPt.x, y: pertPt.y, radius: 9, label: "Init Shift ε" },
        { id: "bend", x: bendPt.x, y: bendPt.y, radius: 9, label: "Corridor Bend" }
      ];
    }
    if (layers.rl) {
      return [{ id: "obs", x: obsPt.x, y: obsPt.y, radius: 9, label: "RL Obstacle" }];
    }
    return [];
  }

  if (viewMode === "recap_grpo") {
    return [
      { id: "obs", x: obsPt.x, y: obsPt.y, radius: 9, label: "Obstacle" },
      { id: "perturb", x: pertPt.x, y: pertPt.y, radius: 8, label: "Init Shift ε" }
    ];
  }
  return [
    { id: "bend", x: bendPt.x, y: bendPt.y, radius: 9, label: "Corridor Bend" },
    { id: "perturb", x: pertPt.x, y: pertPt.y, radius: 9, label: "Init Shift ε" },
    { id: "obs", x: obsPt.x, y: obsPt.y, radius: 8, label: "RL Obstacle" }
  ];
}

export const lab08BcDaggerRecap: LabDefinition<Lab08Sim> = {
  slug: "bc-dagger-recap-grpo",
  code: "0.8",
  pillarId: "foundations",
  title: "Imitation, Flow & Policy Optimization: BC, DAgger, RECAP & GRPO",
  shortTitle: "BC, DAgger, RECAP & GRPO",
  subtitle:
    "Compounding O(εT²) Behavioral Cloning drift solved via RBF Ridge DAgger, simulation-free CFM vs CNF trace FLOPs, and RECAP vs GRPO (G=8) bimodal obstacle RL.",
  tags: ["ML Architecture", "Robotics", "2026 Frontier"],
  previewKind: "flow",
  controlsSummary: "Drag Corridor Bend, Init Shift ε & Obstacle · Step DAgger rounds & GRPO ε",
  landmarkPapers: ["ross2011dagger", "shao2024", "recap2025", "lipman2023", "meanflow2025"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-bc-drift",
      kicker: "Imitation Learning",
      title: "Why Pure Behavioral Cloning Drifts Off Course",
      body: "Imagine teaching a robot to steer down a curved blue lane solely by copying recorded expert drives (blue dashed line). That supervised method is called Behavioral Cloning (BC). On the exact centerline it looks fine, yet a tiny starting bump ε pushes the robot into slightly unfamiliar edge states the expert never demonstrated. Each wrong turn feeds a slightly worse next state, so error snowballs quadratically as O(εT²) over T steps until the orange BC path runs straight off the road.",
      callout: "Small off-center bumps compound step after step because static expert demos never show how to recover from mistakes.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 0,
        corridorHalfWidth: 0.16,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleLayers: ["corridor"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-dagger",
      kicker: "Covariate Shift Fix",
      title: "How DAgger Teaches Recovery on Visited States",
      body: "How do you fix a policy that never saw its own mistakes? DAgger (Dataset Aggregation) lets the learned student policy actually drive the lane, records the off-center green dot positions it actually visits, asks the expert what steering correction recovers from those exact spots, and retrains. Aligning training states with real driving states collapses compounding drift from quadratic O(εT²) down to linear O(εT).",
      callout: "Green dots show off-center recovery labels gathered along the student's own rollouts, pulling the green trajectory back inside.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 4,
        corridorHalfWidth: 0.16,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleLayers: ["corridor"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-flows",
      kicker: "Fast Action Models",
      title: "Why Flow Matching Trains Much Faster Than CNFs",
      body: "Modern robot policies often output smooth multi-step actions via generative flow models rather than one single average. Classic Continuous Normalizing Flows (CNFs) simulate a multi-step ODE forward and backward while computing an exact Jacobian trace (divergence) at every step, costing O(D · N_steps) FLOPs for action dimension D. Conditional Flow Matching (CFM) skips the ODE completely during training by regressing straight velocity arrows (x₁ − x₀), while 1-NFE MeanFlow needs just one network evaluation at inference.",
      callout: "Notice the log-scale horizontal bars: simulation-free CFM slashes training compute by orders of magnitude vs exact CNF traces.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 32,
        odeSteps: 25,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleLayers: ["flops"],
      focusHandles: [],
      hudIndices: [2],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-rl",
      kicker: "Bimodal RL",
      title: "Clearing Hazards With RECAP Gates and GRPO Clipping",
      body: "Imitation learns from demos, yet outperforming demos around a new red obstacle requires Reinforcement Learning (RL). Here paths split into two safe routes (bimodal): above or below the hazard. Advantage A measures how much better a rollout scored than average. RECAP filters flow-matching updates to keep only high-advantage green paths (A ≥ τ) on both sides. GRPO (Group Relative Policy Optimization) scores G = 8 rollouts as a group without a separate critic network and clips probability ratios r_i inside [1−ε, 1+ε] so one outlier cannot wreck training.",
      callout: "Green RECAP trajectories preserve both safe detours; red dots on the right chart mark GRPO ratios clipped at the purple fence.",
      presetPatch: {
        viewMode: "recap_grpo",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 32,
        odeSteps: 25,
        recapThreshold: 0.25,
        grpoEps: 0.2
      },
      visibleLayers: ["rl"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.54, ny: 0.50 }
    }
  ],
  defaultParams: {
    viewMode: "corridor",
    daggerRounds: 3,
    corridorHalfWidth: 0.16,
    cnfDim: 16,
    odeSteps: 20,
    recapThreshold: 0.15,
    grpoEps: 0.2
  },
  controls: [
    {
      kind: "segment",
      key: "viewMode",
      label: "Workspace Focus",
      options: [
        { value: "corridor", label: "BC vs DAgger" },
        { value: "recap_grpo", label: "RECAP vs GRPO" }
      ]
    },
    {
      kind: "slider",
      key: "daggerRounds",
      label: "DAgger Rounds",
      min: 0,
      max: 5,
      step: 1,
      visibleWhen: (p) => String(p.viewMode ?? "corridor") === "corridor"
    },
    {
      kind: "slider",
      key: "corridorHalfWidth",
      label: "Corridor Width",
      min: 0.08,
      max: 0.28,
      step: 0.02,
      visibleWhen: (p) => String(p.viewMode ?? "corridor") === "corridor"
    },
    {
      kind: "slider",
      key: "cnfDim",
      label: "Action/State Dim D",
      min: 4,
      max: 64,
      step: 4
    },
    {
      kind: "slider",
      key: "odeSteps",
      label: "CNF ODE Steps",
      min: 5,
      max: 50,
      step: 5
    },
    {
      kind: "slider",
      key: "recapThreshold",
      label: "RECAP Adv Gate τ",
      min: -0.5,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p) => String(p.viewMode ?? "corridor") === "recap_grpo"
    },
    {
      kind: "slider",
      key: "grpoEps",
      label: "GRPO Clip ε",
      min: 0.05,
      max: 0.4,
      step: 0.05,
      visibleWhen: (p) => String(p.viewMode ?? "corridor") === "recap_grpo"
    }
  ],
  presets: [
    {
      id: "bc-drift-collapse",
      label: "Pure BC Drift (DAgger = 0)",
      description: "Without on-policy aggregation, covariate shift drives O(εT²) corridor exit.",
      params: {
        viewMode: "corridor",
        daggerRounds: 0,
        corridorHalfWidth: 0.15,
        cnfDim: 16,
        odeSteps: 20
      }
    },
    {
      id: "dagger-recovery",
      label: "DAgger On-Policy Recovery (R = 4)",
      description: "4 rounds of expert labeling on visited states collapse drift to O(εT).",
      params: {
        viewMode: "corridor",
        daggerRounds: 4,
        corridorHalfWidth: 0.15,
        cnfDim: 16,
        odeSteps: 20
      }
    },
    {
      id: "recap-grpo-bimodal",
      label: "RECAP & GRPO (G=8) Bimodal RL",
      description: "Advantage-gated flow matching vs clipped group-relative probability ratios.",
      params: {
        viewMode: "recap_grpo",
        daggerRounds: 3,
        recapThreshold: 0.25,
        grpoEps: 0.2,
        cnfDim: 32,
        odeSteps: 25
      }
    }
  ],
  steps: [
    {
      id: "bc-compounding-error",
      title: "Pure Behavioral Cloning Drifts as O(εT²)",
      body: "In our intro, a robot trained purely on recorded expert demos (blue dashed line) looked accurate at the center yet wandered off the curved lane after a small starting nudge ε. Behavioral Cloning (BC) fits actions via supervised Ridge regression on clean expert states alone. Each slight off-center error pushes the robot into an unseen state where the next error is larger, snowballing quadratically as O(εT²). Drag Init Shift ε to watch orange BC exit the blue corridor, then add DAgger rounds to compare.",
      tryPrompt: "Drag Init Shift ε to watch pure BC exit the corridor, then raise DAgger Rounds ≥ 2 to compare.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 0,
        corridorHalfWidth: 0.16,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleControls: ["daggerRounds", "corridorHalfWidth"],
      visibleLayers: ["corridor"],
      canvasStage: "bc-only",
      focusHandles: ["perturb", "bend"],
      hudIndices: [0, 1],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Increase DAgger Rounds ≥ 2 to watch on-policy error collapse below pure BC drift.",
        check: (sim, params) =>
          Number(params.daggerRounds ?? 0) >= 2 &&
          sim.bcDagger.daggerMeanErr < sim.bcDagger.bcMeanErr * 0.75,
        progressText: (sim, params) =>
          `DAgger Rounds: ${Number(params.daggerRounds ?? 0)}/2 · BC=${sim.bcDagger.bcMeanErr.toFixed(3)} vs DAgger=${sim.bcDagger.daggerMeanErr.toFixed(3)}`
      },
      takeaway: "Pure Behavioral Cloning suffers compounding O(εT²) drift whenever rollouts step off the expert demonstration manifold.",
      whyExplanation:
        "Comparing pure Behavioral Cloning against even two rounds of DAgger showed how rapidly tiny off-demo mistakes snowball over a curved horizon. Static offline imitation alone fails whenever real-world disturbances nudge a robot into states the expert never demonstrated.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Ridge BC & Quadratic Regret",
        formula: "W^* = (\\Phi^\\top \\Phi + \\lambda I)^{-1} \\Phi^\\top Y, \\qquad J(\\hat{\\pi}_{\\mathrm{BC}}) \\sim O(\\varepsilon T^2)",
        note: "Fitting $\\hat{\\pi}_{\\mathrm{BC}}$ solely on $d_{\\pi^*}$ lets off-manifold errors compound at every horizon step [@ross2011dagger].",
        citations: ["ross2011dagger"]
      }
    },
    {
      id: "dagger-aggregation",
      title: "DAgger: On-Policy Aggregation → O(εT)",
      body: "Step 1 showed that static expert demos leave a policy helpless once it wanders slightly off-center. DAgger (Dataset Aggregation) fixes this mismatch: in each round, the current student policy drives the corridor, we query the expert for the right recovery steering at those exact off-center green dot states, and we refit on the combined dataset. That aligns training and test distributions, cutting regret from quadratic O(εT²) to linear O(εT). Raise DAgger Rounds to ≥ 3 to keep exit rate ≤ 5%.",
      tryPrompt: "Raise DAgger Rounds to 4 (and adjust Corridor Width) until off-corridor exit drops ≤ 5%.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 1,
        corridorHalfWidth: 0.14,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleControls: ["daggerRounds", "corridorHalfWidth"],
      visibleLayers: ["corridor"],
      canvasStage: "dagger-corridor",
      focusHandles: ["bend", "perturb"],
      hudIndices: [0, 1],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Run ≥ 3 DAgger rounds to keep off-corridor exit rate ≤ 5%.",
        check: (sim, params) =>
          Number(params.daggerRounds ?? 1) >= 3 && sim.bcDagger.daggerOutPct <= 5,
        progressText: (sim, params) =>
          `Rounds: ${Number(params.daggerRounds ?? 1)}/3 · DAgger Out: ${sim.bcDagger.daggerOutPct.toFixed(0)}%`
      },
      microCheck: {
        question:
          "How does DAgger eliminate the quadratic O(εT²) compounding error of pure Behavioral Cloning?",
        options: [
          "By querying the expert on states actually visited by the learned policy's own rollouts",
          "By increasing L2 Ridge regularization λ until all trajectories collapse to y = 0",
          "By differentiating through an exact Jacobian trace at every ODE step",
          "By deleting all curved segments from the training demonstrations"
        ],
        correctIndex: 0,
        hint: "Look at where the green dots sit inside the corridor: they are sampled along the student's own trajectory.",
        explanation:
          "Training on the induced state distribution of the learned policy aligns train and test distributions, teaching recovery actions and reducing regret from O(εT²) to O(εT)."
      },
      takeaway: "DAgger aggregates expert labels on visited off-manifold states, collapsing regret from O(εT²) to O(εT).",
      whyExplanation:
        "Labeling the exact states visited by the student policy's own rollouts taught it how to steer back onto the road instead of drifting further out. Aligning training states with rollout states cuts compounding regret from quadratic to linear in horizon length T.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: No-Regret Online Aggregation",
        formula: "\\mathcal{D}_{i+1} = \\mathcal{D}_i \\cup \\{(s, \\pi^*(s)) : s \\sim d_{\\hat{\\pi}_i}\\}, \\qquad J(\\hat{\\pi}) \\sim O(\\varepsilon T)",
        note: "Aggregating on-policy corrections aligns training covariates with $d_{\\hat{\\pi}}$ [@ross2011dagger].",
        citations: ["ross2011dagger"]
      }
    },
    {
      id: "cnf-vs-cfm",
      title: "CNF Trace FLOPs vs Simulation-Free Flow Matching",
      bridgePages: [
        {
          id: "bridge-imitation-to-flows",
          kicker: "Concept Bridge",
          title: "From Simple Steering Data to Fast Generative Action Training",
          body: "Steps 1 and 2 fixed covariate shift using a simple Ridge policy. Real robot tasks often have multiple valid actions (go left or right around a cup), so modern policies use generative flow models instead of averaging conflicting actions. Earlier Continuous Normalizing Flows (CNFs) were painfully slow to train because they unroll N_steps of an ODE and compute a D-dimensional Jacobian trace (divergence) at every step, costing N_steps·(1+2D)/3 times more FLOPs than Conditional Flow Matching (CFM). CFM skips the ODE entirely during training by regressing straight velocity arrows (x₁ − x₀). Note MeanFlow adds 1-NFE (1 neural evaluation) fast inference on top.",
          callout: "Watch the four log-scale bars: Exact CNF scales poorly in both action dimension D and ODE step count N_steps.",
          presetPatch: {
            viewMode: "corridor",
            daggerRounds: 3,
            corridorHalfWidth: 0.16,
            cnfDim: 16,
            odeSteps: 20,
            recapThreshold: 0.15,
            grpoEps: 0.2
          },
          visibleLayers: ["flops"],
          focusHandles: [],
          hudIndices: [2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On these horizontal log-scale FLOP comparison bars, compare Exact CNF (red, full D-column Jacobian-vector products), Hutchinson 1-probe trace (orange, noisy randomized trace estimate), simulation-free CFM (green), and 1-NFE MeanFlow inference (blue). Scale Action/State Dim D and CNF ODE Steps upward until Exact CNF / CFM compute cost exceeds 200×.",
      tryPrompt: "Increase Action/State Dim D and CNF ODE Steps until Exact CNF / CFM FLOP ratio exceeds 200×.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 8,
        odeSteps: 10,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleControls: ["cnfDim", "odeSteps"],
      visibleLayers: ["flops"],
      canvasStage: "flops-full",
      focusHandles: [],
      hudIndices: [2, 0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Scale Dim D and ODE Steps until Exact CNF vs CFM cost exceeds 200×.",
        check: (sim) => sim.flops.speedupExactVsCfm >= 200,
        progressText: (sim) =>
          `Exact CNF / CFM: ${sim.flops.speedupExactVsCfm.toFixed(0)}× (target ≥ 200×)`
      },
      takeaway: "Simulation-free CFM and 1-NFE MeanFlow bypass O(D · N_steps) ODE divergence traces, slashing compute by orders of magnitude.",
      whyExplanation:
        "Scaling action dimension D and ODE steps exposed why exact Continuous Normalizing Flow traces blow up training cost linearly in both quantities. Simulation-free Conditional Flow Matching skips ODE integration during training altogether, making expressive multi-modal robot action policies practical at scale.",
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Simulation-Free Flow Matching",
        formula:
          "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{t, x_0, x_1}\\!\\left[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|_2^2\\right], \\qquad \\frac{\\mathrm{FLOP}_{\\mathrm{CNF}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} = \\frac{N_{\\mathrm{steps}}(1 + 2D)}{3}",
        note: "CFM [@lipman2023] regresses conditional velocities directly; MeanFlow [@meanflow2025] distills average velocities for 1-step inference.",
        citations: ["lipman2023", "meanflow2025"]
      }
    },
    {
      id: "recap-vs-grpo",
      title: "Bimodal RL: RECAP Advantage Gate vs GRPO (G=8)",
      bridgePages: [
        {
          id: "bridge-flows-to-rl",
          kicker: "Concept Bridge",
          title: "Surpassing Demonstrations Safely Around New Obstacles",
          body: "Imitation and flow matching (Steps 1 to 3) can only mimic existing demos. When a new red Obstacle blocks the middle, safe paths split into two branches (upper and lower: bimodal). Reinforcement Learning improves past demos using advantage A, how much better a rollout scored than average. RECAP gates flow-matching targets by keeping only trajectories with A ≥ τ (green), preserving both safe routes. GRPO (Group Relative Policy Optimization) removes the need for a separate critic network by normalizing rewards across G = 8 rollouts from the same start, and clips policy ratio r_i = π_new / π_old inside [1−ε, 1+ε] so one lucky spike cannot destabilize updates.",
          callout: "Green tracks passing RECAP routes; purple/blue show GRPO rollouts, with red dots on the right indicating clipped probability ratios r_i.",
          presetPatch: {
            viewMode: "recap_grpo",
            daggerRounds: 3,
            corridorHalfWidth: 0.16,
            cnfDim: 32,
            odeSteps: 25,
            recapThreshold: 0.1,
            grpoEps: 0.25
          },
          visibleLayers: ["rl"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "On the left is the bimodal obstacle rollout arena; on the right is the GRPO probability-ratio clipping chart showing the purple `[1−ε, 1+ε]` fence. Drag the red Obstacle vertically to change which branch is safer, then tighten GRPO Clip ε ≤ 0.15 (clipping outlier ratios in red) or raise RECAP Adv Gate τ ≥ 0.30 (raising the quality bar so weak or risky rollouts fade gray while safe green branches stay).",
      tryPrompt: "Drag the red Obstacle vertically, then tighten GRPO Clip ε ≤ 0.15 or raise RECAP Adv Gate τ ≥ 0.30.",
      presetPatch: {
        viewMode: "recap_grpo",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 32,
        odeSteps: 25,
        recapThreshold: -0.1,
        grpoEps: 0.35
      },
      visibleControls: ["recapThreshold", "grpoEps"],
      visibleLayers: ["rl"],
      canvasStage: "rl-full",
      focusHandles: ["obs"],
      hudIndices: [3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Tighten GRPO Clip ε ≤ 0.15 or raise RECAP Gate τ ≥ 0.30 to filter unsafe rollouts.",
        check: (_sim, params) =>
          Number(params.grpoEps ?? 0.35) <= 0.15 ||
          Number(params.recapThreshold ?? -0.1) >= 0.3,
        progressText: (sim, params) =>
          `GRPO clipped: ${sim.recapGrpo.grpoClippedCount}/8 (ε=${Number(params.grpoEps ?? 0.35).toFixed(2)}) · RECAP pass: ${sim.recapGrpo.recapPassRatePct.toFixed(0)}%`
      },
      takeaway: "RECAP preserves multimodal safe paths via advantage gating while GRPO clips group-normalized policy ratios without a critic.",
      whyExplanation:
        "Tightening GRPO's clip band [1−ε, 1+ε] or raising RECAP's advantage gate τ filtered out risky or over-confident updates while keeping both safe branches around the obstacle alive. Together, advantage-filtered flow matching and critic-free group normalization let physical AI policies improve through RL without collapsing multimodal behaviors.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: GRPO Clipped Surrogate",
        formula:
          "\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\frac{1}{G}\\sum_{i=1}^{G} \\min\\!\\Big(r_i \\hat{A}_i,\\; \\operatorname{clip}(r_i, 1-\\varepsilon, 1+\\varepsilon)\\hat{A}_i\\Big) - \\beta\\,D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})",
        note: "RECAP [@recap2025] filters flow targets by $A(\\tau) \\ge \\tau$; GRPO [@shao2024] normalizes rewards across $G=8$ group samples.",
        citations: ["recap2025", "shao2024"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab08-q1-covariate-shift",
      title: "Root Cause of O(εT²) Drift",
      question:
        "Why does pure Behavioral Cloning suffer quadratic O(εT²) error instead of staying at its small single-step validation error ε?",
      options: [
        "Ridge regression always diverges whenever horizon length T > 10",
        "One small mistake nudges the robot off expert states into unfamiliar edges where prediction error grows further at every subsequent step",
        "The expert demonstrations deliberately steer toward the outside wall of the lane",
        "Supervised MSE loss forces the robot to stop moving after one time step"
      ],
      correctIndex: 1,
      hint: "Compare the distribution of states seen during offline training vs live closed-loop rollout.",
      explanation:
        "In closed-loop control, current errors shift the next input state off the expert demonstration manifold (covariate shift). Because the BC policy never saw recovery examples in those edge states, errors stack at every step, compounding up to O(εT²) over horizon T.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 0,
        corridorHalfWidth: 0.16,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleLayers: ["corridor"],
      hudIndices: [0, 1]
    },
    {
      id: "lab08-q2-dagger-tradeoff",
      title: "Why DAgger Cuts Drift to Linear",
      question:
        "What practical ingredient does DAgger require that plain offline Behavioral Cloning does not?",
      options: [
        "Removing all steering feedback sensors from the robot during evaluation",
        "Computing exact D-dimensional Jacobian traces through a continuous ODE",
        "An interactive expert (human or oracle controller) that can label recovery actions on the states the student policy actually visits",
        "Running 64 parallel stochastic MPPI rollouts inside every Ridge fit"
      ],
      correctIndex: 2,
      hint: "Think about where the green recovery dots inside the corridor come from during each DAgger round.",
      explanation:
        "DAgger's core requirement is querying an expert for corrective labels along states drawn from the student's own rollout distribution d_π̂. That extra feedback teaches recovery behavior directly where mistakes occur, turning regret from O(εT²) down to O(εT).",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 4,
        corridorHalfWidth: 0.16,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleLayers: ["corridor"],
      hudIndices: [0, 1]
    },
    {
      id: "lab08-q3-cnf-vs-cfm-scaling",
      title: "Exact CNF vs CFM Scaling Ratio",
      question:
        "For action dimension D = 32 and N_steps = 25 ODE steps, roughly how much more expensive is training an exact-trace CNF compared to simulation-free CFM?",
      options: [
        "Only 1.2× slower because ODE steps run simultaneously in one multiply",
        "Identical cost (1×) whenever action dimension D is a power of two",
        "CFM is actually 25× slower than exact CNF for large D",
        "Over 500× more expensive because exact CNF pays N_steps·(1+2D)/3 ≈ 542×"
      ],
      correctIndex: 3,
      hint: "Plug N_steps = 25 and D = 32 into the FLOP ratio formula N_steps · (1 + 2D) / 3.",
      explanation:
        "Exact divergence requires D Jacobian-vector products per ODE step, scaling cost linearly in both N_steps and D: 25 × (1 + 64) / 3 ≈ 542× more FLOPs than Conditional Flow Matching, which trains by regressing straight target velocities (x₁ − x₀) in a single forward-backward pass.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 32,
        odeSteps: 25,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleLayers: ["flops"],
      hudIndices: [2]
    },
    {
      id: "lab08-q4-recap-bimodal",
      title: "Why RECAP Preserves Two Safe Detours",
      question:
        "In front of a red obstacle with equally good upper and lower corridors, how does advantage-gated flow matching (RECAP) keep both safe routes alive?",
      options: [
        "It keeps only high-advantage trajectories (A ≥ τ) as flow-matching targets without averaging upper and lower paths into one colliding middle path",
        "It deletes the lower branch permanently whenever the upper branch finishes 1 ms faster",
        "It replaces the generative flow head with a single deterministic mean action",
        "It forces all negative-advantage colliding paths to receive extra positive weight"
      ],
      correctIndex: 0,
      hint: "Remember why generative flow models handle bimodal paths better than deterministic MSE regression.",
      explanation:
        "By filtering training demonstrations on advantage A ≥ τ while training a conditional flow field, RECAP drops low-reward collisions yet preserves full multimodal support across both high-reward upper and lower corridors instead of collapsing them into their average.",
      presetPatch: {
        viewMode: "recap_grpo",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 32,
        odeSteps: 25,
        recapThreshold: 0.25,
        grpoEps: 0.2
      },
      visibleLayers: ["rl"],
      hudIndices: [3, 4]
    },
    {
      id: "lab08-q5-grpo-critic-free",
      title: "How GRPO Works Without a Value Critic",
      question:
        "How does GRPO estimate advantage Â_i and avoid destructive oversized policy updates without training a separate neural critic network?",
      options: [
        "It sets advantage equal to zero whenever a rollout passes the obstacle safely",
        "It normalizes rewards relative to the group of G rollouts from the same state, and clips probability ratios r_i inside [1−ε, 1+ε]",
        "It solves an exact 4×4 Discrete Algebraic Riccati Equation after every batch",
        "It freezes all network weights except the final bias scalar"
      ],
      correctIndex: 1,
      hint: "Check both ingredients drawn in the GRPO panel: the G = 8 group rows and the shaded purple clip band.",
      explanation:
        "GRPO samples a group of G = 8 trajectories from the same state and uses the group's own mean and standard deviation as the baseline for normalized advantage Â_i (eliminating a separate critic model). It then applies PPO-style ratio clipping within [1−ε, 1+ε] plus a KL penalty so one extreme rollout cannot wreck the policy.",
      presetPatch: {
        viewMode: "recap_grpo",
        daggerRounds: 3,
        corridorHalfWidth: 0.16,
        cnfDim: 32,
        odeSteps: 25,
        recapThreshold: 0.15,
        grpoEps: 0.15
      },
      visibleLayers: ["rl"],
      hudIndices: [3, 4]
    }
  ],
  diveDeeper: [
    {
      id: "bc-dagger-theory",
      title: "Ross et al. (2011) Covariate Shift & Ridge RBF Solver",
      category: "theory",
      markdown:
        "If per-step imitation error under expert state distribution $d_{\\pi^*}$ is $\\varepsilon$, compounding state drift induces worst-case task loss $\\le \\varepsilon T^2$. Aggregating trajectories under $d_{\\pi_i}$ yields no-regret online learning with loss $\\le O(\\varepsilon T)$ [@ross2011dagger]. Our browser solver evaluates exact closed-form Ridge regression $(\\Phi^\\top\\Phi + \\lambda I)^{-1}\\Phi^\\top Y$.",
      formula:
        "W^* = (\\Phi^\\top \\Phi + \\lambda I)^{-1} \\Phi^\\top Y, \\qquad J(\\hat{\\pi}_{\\mathrm{BC}}) \\sim O(\\varepsilon T^2) \\;\\xrightarrow{\\text{DAgger}}\\; O(\\varepsilon T)",
      citations: ["ross2011dagger"]
    },
    {
      id: "cfm-meanflow-flops",
      title: "Simulation-Free Flow Matching & MeanFlow vs CNF Traces",
      category: "architecture",
      markdown:
        "Instead of backpropagating through an adaptive ODE solver with $\\operatorname{Tr}(\\partial f_\\theta/\\partial x)$ at $O(D \\cdot N_{\\mathrm{steps}})$ cost, Conditional Flow Matching [@lipman2023] minimizes MSE against linear interpolant velocities $u_t = x_1 - x_0$. MeanFlow [@meanflow2025] learns average velocity fields enabling 1-NFE action sampling.",
      formula:
        "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{t, x_0, x_1}\\!\\left[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|_2^2\\right], \\qquad \\frac{\\mathrm{FLOP}_{\\mathrm{CNF}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} \\propto N_{\\mathrm{steps}}(1 + 2D)",
      citations: ["lipman2023", "meanflow2025"]
    },
    {
      id: "recap-grpo-rl",
      title: "RECAP Advantage-Thresholded CFM & GRPO Clipped Surrogate",
      category: "systems",
      markdown:
        "RECAP [@recap2025] conditions or filters flow-matching demonstrations using learned value advantages $A(\\tau) > \\tau$ so policies sharpen toward high-reward modes without mode collapse. GRPO [@shao2024] eliminates a separate critic network by normalizing rewards across $G=8$ rollouts from the same state and applying PPO-style ratio clipping.",
      formula:
        "\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\frac{1}{G}\\sum_{i=1}^{G} \\min\\!\\Big(r_i \\hat{A}_i,\\; \\operatorname{clip}(r_i, 1-\\varepsilon, 1+\\varepsilon)\\hat{A}_i\\Big) - \\beta\\,D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})",
      citations: ["recap2025", "shao2024"]
    }
  ],
  initSim(params) {
    const sim: Lab08Sim = {
      bendAmp: 0.38,
      epsPerturb: 0.11,
      obsY: 0.0,
      animPhase: 0,
      bcDagger: null as unknown as BcDaggerResult,
      recapGrpo: null as unknown as RecapGrpoResult,
      flops: null as unknown as CnfVsFlowFlops,
      lastKey: "",
      activeLayers: { corridor: true, flops: true, rl: true }
    };
    ensureLab08(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.bendAmp = 0.38;
    sim.epsPerturb = 0.11;
    sim.obsY = 0.0;
    sim.animPhase = 0;
    sim.lastKey = "";
    ensureLab08(sim, params);
  },
  stepSim(sim, dt, params) {
    ensureLab08(sim, params);
    sim.animPhase = (sim.animPhase + dt * 0.45) % 1;
  },
  getHud(sim, params) {
    ensureLab08(sim, params);
    return [
      {
        label: "BC Drift",
        value: sim.bcDagger.bcMeanErr.toFixed(3),
        tone: sim.bcDagger.bcOutPct > 20 ? "red" : "orange"
      },
      {
        label: "DAgger Err",
        value: sim.bcDagger.daggerMeanErr.toFixed(3),
        tone: sim.bcDagger.daggerOutPct < 10 ? "green" : "amber"
      },
      {
        label: "CNF/CFM",
        value: `${sim.flops.speedupExactVsCfm.toFixed(0)}×`,
        tone: "blue"
      },
      {
        label: "GRPO Clipped",
        value: `${sim.recapGrpo.grpoClippedCount}/8`,
        tone: "purple"
      },
      {
        label: "RECAP Pass",
        value: `${sim.recapGrpo.recapPassRatePct.toFixed(0)}%`,
        tone: "green"
      }
    ];
  },
  getHandles: buildLab08Handles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const lay = computeLayout(ctx.safe, sim.activeLayers);
    const dom = pxToDom(lay, ctx.x, ctx.y);
    if (handleId === "bend") {
      sim.bendAmp = clamp(dom.y, -0.55, 0.55);
    } else if (handleId === "perturb") {
      const y0 = corridorCenterY(-0.9, sim.bendAmp);
      sim.epsPerturb = clamp(dom.y - y0, -0.35, 0.35);
    } else if (handleId === "obs") {
      sim.obsY = clamp(dom.y, -0.48, 0.48);
    }
    ensureLab08(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    ensureLab08(state.sim, state.params);
    const layers = getLayerFlags(state);
    state.sim.activeLayers = layers;
    const lay = computeLayout(safe, layers);
    const viewMode = String(state.params.viewMode ?? "corridor");
    const halfW = Number(state.params.corridorHalfWidth ?? 0.16);
    const rounds = Number(state.params.daggerRounds ?? 3);

    const drawMainArena =
      layers.corridor || (layers.rl && state.mode === "guided") || (layers.rl && viewMode === "recap_grpo");
    const isRlArena = (!layers.corridor && layers.rl) || (viewMode === "recap_grpo" && state.mode !== "guided");

    // 1. Main Arena (Curved Corridor OR Bimodal Obstacle RL)
    if (drawMainArena) {
      const mainInner = drawPanelFrame(
        ctx,
        lay.mainPanel.x,
        lay.mainPanel.y,
        lay.mainPanel.w,
        lay.mainPanel.h,
        isRlArena
          ? "Bimodal Obstacle Avoidance: RECAP (Adv-Gated CFM) vs GRPO (G=8)"
          : "2D Curved Corridor: RBF Ridge BC O(εT²) Drift vs DAgger O(εT)",
        isRlArena
          ? `RECAP τ=${Number(state.params.recapThreshold ?? 0.15).toFixed(2)} · GRPO ε=${Number(state.params.grpoEps ?? 0.2).toFixed(2)}`
          : `DAgger R=${rounds} · N=${state.sim.bcDagger.datasetSize} labeled states`,
        isRlArena ? PALETTE.purple : PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(mainInner.x, mainInner.y, mainInner.w, mainInner.h);
      ctx.clip();

      if (!isRlArena) {
        const nSeg = 48;
        ctx.beginPath();
        for (let i = 0; i <= nSeg; i++) {
          const x = -0.95 + (1.9 * i) / nSeg;
          const yc = corridorCenterY(x, state.sim.bendAmp);
          const p = domToPx(lay, x, yc + halfW);
          if (i === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        }
        for (let i = nSeg; i >= 0; i--) {
          const x = -0.95 + (1.9 * i) / nSeg;
          const yc = corridorCenterY(x, state.sim.bendAmp);
          const p = domToPx(lay, x, yc - halfW);
          ctx.lineTo(p.x, p.y);
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(42, 120, 214, 0.08)";
        ctx.fill();
        ctx.strokeStyle = "rgba(42, 120, 214, 0.28)";
        ctx.lineWidth = 1.1;
        ctx.stroke();

        const showDagger = rounds > 0;
        if (showDagger) {
          for (const pt of state.sim.bcDagger.visitedOffManifoldPts) {
            const pp = domToPx(lay, pt.x, pt.y);
            ctx.fillStyle = "rgba(27, 175, 122, 0.38)";
            ctx.beginPath();
            ctx.arc(pp.x, pp.y, 2.3, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        const drawPath = (pts: Vec2[], color: string, lw: number, dash?: number[]) => {
          ctx.save();
          ctx.beginPath();
          pts.forEach((pt, idx) => {
            const pp = domToPx(lay, pt.x, pt.y);
            if (idx === 0) ctx.moveTo(pp.x, pp.y);
            else ctx.lineTo(pp.x, pp.y);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = lw;
          if (dash) ctx.setLineDash(dash);
          ctx.stroke();
          ctx.restore();
        };

        drawPath(state.sim.bcDagger.expertTraj, PALETTE.blue, 2.0, [5, 4]);
        drawPath(state.sim.bcDagger.bcTraj, PALETTE.orange, 2.6);
        if (showDagger) {
          drawPath(state.sim.bcDagger.daggerTraj, PALETTE.green, 2.8);
        }

        const idxBc = Math.floor(state.sim.animPhase * (state.sim.bcDagger.bcTraj.length - 1));
        const pBc = domToPx(
          lay,
          state.sim.bcDagger.bcTraj[idxBc].x,
          state.sim.bcDagger.bcTraj[idxBc].y
        );
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(pBc.x, pBc.y, 5, 0, Math.PI * 2);
        ctx.fill();

        if (showDagger) {
          const pDag = domToPx(
            lay,
            state.sim.bcDagger.daggerTraj[idxBc].x,
            state.sim.bcDagger.daggerTraj[idxBc].y
          );
          ctx.fillStyle = PALETTE.green;
          ctx.beginPath();
          ctx.arc(pDag.x, pDag.y, 5, 0, Math.PI * 2);
          ctx.fill();
        }

        drawPillLabel(
          ctx,
          showDagger
            ? "Blue dashed: Expert  ·  Orange: Pure BC  ·  Green: DAgger"
            : "Blue dashed: Expert  ·  Orange: Pure BC O(εT²) Drift",
          mainInner.cx,
          mainInner.y + 13,
          { color: PALETTE.ink }
        );
      } else {
        const obsPx = domToPx(lay, 0.0, state.sim.obsY);
        const obsRPx = 0.24 * lay.scale;
        ctx.beginPath();
        ctx.arc(obsPx.x, obsPx.y, obsRPx, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(227, 73, 72, 0.16)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 2;
        ctx.stroke();

        for (const r of state.sim.recapGrpo.recapRejected) {
          ctx.beginPath();
          r.pts.forEach((pt, idx) => {
            const pp = domToPx(lay, pt.x, pt.y);
            if (idx === 0) ctx.moveTo(pp.x, pp.y);
            else ctx.lineTo(pp.x, pp.y);
          });
          ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
        for (const r of state.sim.recapGrpo.recapAccepted) {
          ctx.beginPath();
          r.pts.forEach((pt, idx) => {
            const pp = domToPx(lay, pt.x, pt.y);
            if (idx === 0) ctx.moveTo(pp.x, pp.y);
            else ctx.lineTo(pp.x, pp.y);
          });
          ctx.strokeStyle = "rgba(27, 175, 122, 0.55)";
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }

        for (const r of state.sim.recapGrpo.grpoRollouts) {
          ctx.beginPath();
          r.pts.forEach((pt, idx) => {
            const pp = domToPx(lay, pt.x, pt.y);
            if (idx === 0) ctx.moveTo(pp.x, pp.y);
            else ctx.lineTo(pp.x, pp.y);
          });
          ctx.strokeStyle = r.collided
            ? PALETTE.red
            : r.wasClipped
            ? PALETTE.purple
            : PALETTE.blue;
          ctx.lineWidth = r.wasClipped ? 2.4 : 1.7;
          ctx.stroke();
        }

        drawPillLabel(
          ctx,
          "Green: RECAP A≥τ  ·  Purple: GRPO Clipped  ·  Red: Collision",
          mainInner.cx,
          mainInner.y + 13,
          { color: PALETTE.ink }
        );
      }
      ctx.restore();
    }

    // 2. CNF Jacobian-Trace FLOPs vs Simulation-Free CFM
    if (layers.flops) {
      const isFullFlops = !layers.corridor && !layers.rl;
      const fInner = drawPanelFrame(
        ctx,
        lay.flopsPanel.x,
        lay.flopsPanel.y,
        lay.flopsPanel.w,
        lay.flopsPanel.h,
        isFullFlops
          ? `CNF Jacobian-Trace FLOPs vs Simulation-Free CFM / MeanFlow (D=${Number(state.params.cnfDim ?? 16)}, Steps=${Number(state.params.odeSteps ?? 20)})`
          : "CNF Trace vs CFM FLOPs",
        `${state.sim.flops.speedupExactVsCfm.toFixed(0)}× step speedup`,
        PALETTE.blue
      );

      const fl = state.sim.flops;
      const items = [
        { label: "Exact CNF (D·JVP + ODE)", val: fl.cnfExactFlops, color: PALETTE.red },
        { label: "Hutchinson (1-probe trace)", val: fl.cnfHutchinsonFlops, color: PALETTE.orange },
        { label: "CFM (Simulation-Free)", val: fl.cfmFlops, color: PALETTE.green },
        { label: "MeanFlow (1-NFE Inference)", val: fl.meanFlowInferFlops, color: PALETTE.blue }
      ];
      const maxLog = Math.log10(Math.max(10, fl.cnfExactFlops));
      const minLog = Math.log10(Math.max(1, fl.meanFlowInferFlops * 0.4));
      const barH = isFullFlops ? 22 : 9;
      const topPad = isFullFlops ? 18 : 4;
      const rowGap = (fInner.h - (isFullFlops ? 66 : 10)) / items.length;
      ctx.save();
      items.forEach((it, idx) => {
        const y = fInner.y + topPad + idx * rowGap;
        const t = clamp(
          (Math.log10(Math.max(1, it.val)) - minLog) / Math.max(0.5, maxLog - minLog),
          0.08,
          1
        );
        ctx.font = isFullFlops
          ? "600 11.5px Inter, ui-sans-serif, sans-serif"
          : "600 9.5px Inter, ui-sans-serif, sans-serif";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "left";
        ctx.fillText(it.label, fInner.x, y + 10);
        ctx.font = isFullFlops
          ? "600 11px ui-monospace, monospace"
          : "600 9px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillStyle = it.color;
        ctx.fillText(`${(it.val / 1e6).toFixed(2)} MFLOP`, fInner.x + fInner.w, y + 10);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(fInner.x, y + (isFullFlops ? 18 : 11), fInner.w, barH);
        ctx.fillStyle = it.color;
        ctx.fillRect(fInner.x, y + (isFullFlops ? 18 : 11), fInner.w * t, barH);
      });

      if (isFullFlops) {
        drawPillLabel(
          ctx,
          `Exact CNF/CFM = N_steps·(1+2D)/3 = ${fl.speedupExactVsCfm.toFixed(1)}×`,
          fInner.cx,
          fInner.y + fInner.h - 14,
          { color: PALETTE.blue, border: `${PALETTE.blue}55` }
        );
      }
      ctx.restore();
    }

    // 3. GRPO (G=8) Clipped Ratio & RECAP Gate
    if (layers.rl) {
      const rInner = drawPanelFrame(
        ctx,
        lay.rlPanel.x,
        lay.rlPanel.y,
        lay.rlPanel.w,
        lay.rlPanel.h,
        "GRPO (G=8) Ratio Clipping",
        `ε=${Number(state.params.grpoEps ?? 0.2).toFixed(2)} · ${state.sim.recapGrpo.grpoClippedCount}/8 clipped`,
        PALETTE.purple
      );

      const eps = Number(state.params.grpoEps ?? 0.2);
      const xLo = rInner.x + ((1 - eps) / 1.6) * rInner.w;
      const xHi = rInner.x + ((1 + eps) / 1.6) * rInner.w;
      ctx.save();
      ctx.fillStyle = "rgba(98, 80, 214, 0.08)";
      ctx.fillRect(xLo, rInner.y + 4, Math.max(4, xHi - xLo), rInner.h - 26);
      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(xLo, rInner.y + 4);
      ctx.lineTo(xLo, rInner.y + rInner.h - 22);
      ctx.moveTo(xHi, rInner.y + 4);
      ctx.lineTo(xHi, rInner.y + rInner.h - 22);
      ctx.stroke();
      ctx.setLineDash([]);

      const rows = state.sim.recapGrpo.grpoRollouts;
      const stepY = (rInner.h - 34) / rows.length;
      rows.forEach((ro, i) => {
        const cy = rInner.y + 12 + i * stepY;
        const pxRaw = rInner.x + clamp(ro.rawRatio / 1.6, 0, 1) * rInner.w;
        const pxClip = rInner.x + clamp(ro.clippedRatio / 1.6, 0, 1) * rInner.w;
        ctx.strokeStyle = ro.advantage >= 0 ? `${PALETTE.green}66` : `${PALETTE.orange}66`;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(rInner.x, cy);
        ctx.lineTo(pxRaw, cy);
        ctx.stroke();

        ctx.fillStyle = ro.wasClipped ? PALETTE.red : ro.advantage >= 0 ? PALETTE.green : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(pxClip, cy, 3.4, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.font = "600 9px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText(
        `Clip [${(1 - eps).toFixed(2)}, ${(1 + eps).toFixed(2)}] · Red = clipped r_i · RECAP ${state.sim.recapGrpo.recapPassRatePct.toFixed(0)}% pass`,
        rInner.cx,
        rInner.y + rInner.h - 6
      );
      ctx.restore();
    }

    // Handles
    const handles = buildLab08Handles(safe, state);
    for (const h of handles) {
      const focused = isHandleFocused(state, h.id);
      const accent =
        h.id === "bend" ? PALETTE.blue : h.id === "perturb" ? PALETTE.orange : PALETTE.red;
      drawDragHandle(ctx, h, {
        accent: focused ? accent : PALETTE.mute,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  },
  Inspector: Lab08Inspector
};
