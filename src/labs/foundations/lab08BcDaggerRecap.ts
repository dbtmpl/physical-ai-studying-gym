import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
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
  const isCompact = safe.w < 460 || safe.h < 340;
  const pad = isCompact ? 8 : 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(160, safe.h - pad * 2);
  const gap = safe.h < 340 ? 8 : 12;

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
    const topH = Math.max(104, Math.round((h - gap) * (safe.h < 400 ? 0.50 : 0.54)));
    mainPanel = { x: x0, y: y0, w, h: topH };
    rlPanel = { x: x0, y: y0 + topH + gap, w, h: Math.max(88, h - topH - gap) };
  } else if (onlyRl) {
    const rightW = clamp(w * 0.4, 210, 340);
    const leftW = Math.max(180, w - rightW - gap);
    mainPanel = { x: x0, y: y0, w: leftW, h };
    rlPanel = { x: x0 + leftW + gap, y: y0, w: rightW, h };
  } else if (stackVert) {
    const topH = Math.max(102, Math.round((h - gap * 2) * 0.44));
    const remH = Math.max(108, h - topH - gap * 2);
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

  const fx = mainPanel.x + (isCompact ? 8 : 12);
  const fy = mainPanel.y + (mainPanel.h < 148 ? 22 : mainPanel.w < 460 ? 30 : 36);
  const fw = Math.max(20, mainPanel.w - (isCompact ? 16 : 24));
  const fh = Math.max(20, mainPanel.h - (fy - mainPanel.y) - (isCompact ? 8 : 12));
  const domW = DOM_X_MAX - DOM_X_MIN;
  const domH = DOM_Y_MAX - DOM_Y_MIN;
  const scale = Math.min((fw - 14) / domW, (fh - 14) / domH);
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
        { viewBox: `0 0 ${svgW} 96`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: ((1 - grpoEps) / 1.6) * svgW,
          y: 2,
          width: ((2 * grpoEps) / 1.6) * svgW,
          height: 68,
          fill: "rgba(98, 80, 214, 0.08)",
          stroke: `${PALETTE.purple}44`,
          strokeDasharray: "3 2"
        }),
        h("line", {
          x1: (1.0 / 1.6) * svgW,
          y1: 2,
          x2: (1.0 / 1.6) * svgW,
          y2: 70,
          stroke: PALETTE.slate,
          strokeWidth: 1,
          strokeDasharray: "2 2"
        }),
        sim.recapGrpo.grpoRollouts.map((r, i) => {
          const y = 7 + i * 8.0;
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
        [0, 0.5, 1.0, 1.5].map((tick) =>
          h(
            "text",
            {
              key: tick,
              x: (tick / 1.6) * svgW,
              y: 80,
              textAnchor: tick === 0 ? "start" : "middle",
              fontSize: 7.5,
              fill: PALETTE.sub
            },
            tick.toFixed(1)
          )
        ),
        h(
          "text",
          { x: svgW * 0.5, y: 92, textAnchor: "middle", fontSize: 8.5, fill: PALETTE.mute },
          `r_i = π_new/π_old · Band [${(1 - grpoEps).toFixed(2)}, ${(1 + grpoEps).toFixed(2)}]`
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
    const candidates: DragHandle[] = layers.corridor
      ? [
          { id: "perturb", x: pertPt.x, y: pertPt.y, radius: 9, label: "Init Shift ε" },
          { id: "bend", x: bendPt.x, y: bendPt.y, radius: 9, label: "Corridor Bend" }
        ]
      : layers.rl
      ? [{ id: "obs", x: obsPt.x, y: obsPt.y, radius: 9, label: "RL Obstacle" }]
      : [];
    return Array.isArray(state.focusHandles)
      ? candidates.filter((h) => state.focusHandles!.includes(h.id))
      : candidates;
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
      title: "1. Why Pure Behavioral Cloning Drifts Off Course",
      body: "Imagine teaching a student driver to follow a winding mountain road strictly by showing them videos of an expert who never once strayed from the middle of the lane. Turning recorded expert actions directly into a supervised learning dataset is called **Behavioral Cloning (BC)**. On screen right now is a curved blue corridor whose dashed blue centerline marks the expert's ideal path, while the solid orange curve traces the BC robot trying to imitate it.\n\nRight along the dashed centerline, the orange policy looks accurate. Yet notice what happens after one tiny starting offset $\\varepsilon$ nudges the robot slightly off center: because the robot's own steering decides the next state it enters (**closed-loop** driving), `BC Drift` (average distance from the blue dashed centerline) grows rapidly across the horizon $T$ until the orange trajectory exits the shaded blue lane. Next, we zoom in on why tiny errors snowball so fast.",
      callout:
        "Orange traces pure Behavioral Cloning drifting away from the blue dashed expert centerline after one small initial offset $\\varepsilon$.",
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
      canvasStage: "bc-only",
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-compounding",
      kicker: "Covariate Shift",
      title: "2. How Small Off-Center Mistakes Snowball as O(εT²)",
      body: "Slide 1 showed pure Behavioral Cloning drifting straight out of the lane after a tiny starting nudge $\\varepsilon$. Zooming in on the diverging orange path exposes the exact mechanism behind this failure. Clean expert demonstrations visit only a narrow ribbon around the centerline (the **expert manifold**), so the training data never shows how to steer back from the curb.\n\nThe instant a small single-step mistake $\\varepsilon$ pushes the student slightly off that ribbon, its sensor inputs shift outside the states seen during training, a failure mode called **covariate shift**. In unfamiliar edge territory, the student makes a worse steering choice, pushing it even farther off center on the next tick. Because errors stack on top of earlier errors across $T$ steps, total regret snowballs quadratically as $O(\\varepsilon T^2)$. Importantly, this quadratic drift is a closed-loop train-versus-test mismatch artifact rather than physical wheel slip. Next, we cure it with interactive recovery data.",
      callout:
        "Quadratic $O(\\varepsilon T^2)$ lane departure is a closed-loop distribution-shift artifact, not physical tire slip or sensor noise.",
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
      canvasStage: "bc-only",
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.22, nx: 0.62, ny: 0.48 }
    },
    {
      id: "intro-3-dagger",
      kicker: "On-Policy Aggregation",
      title: "3. DAgger: Asking the Expert How to Recover From Mistakes",
      body: "Slide 2 showed that static offline demonstrations leave a robot helpless once covariate shift nudges it toward the curb. **DAgger (Dataset Aggregation)** fixes this mismatch by putting the student in the driver's seat during training. In each aggregation round, the current student drives the corridor, logs the exact off-center states it actually visits (shown as the small **green dots** near the lane walls), and asks the expert oracle for recovery steering at those spots.\n\nRefitting on the combined dataset aligns the training distribution with the states the robot encounters in closed-loop execution, collapsing compounding drift from quadratic $O(\\varepsilon T^2)$ down to linear $O(\\varepsilon T)$. Watch the solid green path on screen hug the blue lane smoothly while orange BC still wanders outside. The honest engineering tradeoff: DAgger requires an interactive expert (human teleoperator or privileged oracle) ready to label new states online.",
      callout:
        "Green dots mark off-center states gathered along the student's own rollouts and labeled by the expert, pulling the green path cleanly inside the lane.",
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
      canvasStage: "dagger-corridor",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Policy Stack",
      title: "4. From Imitation to Fast Action Flows and Beyond-Demo RL",
      body: "Slides 1 through 3 solved single-lane compounding drift with DAgger. Real embodied robots face two bigger hurdles beyond mimicking one deterministic steering curve. First, manipulation and navigation are often **multimodal** (passing either left or right around an obstacle), which requires expressive generative action models rather than averaging two paths into one crash. Second, pure imitation hits a hard ceiling at the quality of its demonstrations.\n\nIn Steps 1 and 2, you will trigger pure BC corridor exit and cure it interactively with DAgger. Step 3 then compares slow exact-trace **Continuous Normalizing Flows (CNFs)** against fast simulation-free **Conditional Flow Matching (CFM)** and 1-step **MeanFlow**. Finally, Step 4 moves beyond imitation into Reinforcement Learning, contrasting advantage-gated **RECAP** against critic-free **GRPO** around a blocking obstacle.",
      callout:
        "Four connected stages: expose BC drift, cure it with DAgger, accelerate generative action flows, and surpass static demos with RL.",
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
      canvasStage: "dagger-corridor",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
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
      body: "Here the robot learns steering through **RBF** (Radial Basis Function: smooth bell-shaped basis bumps placed along the road) **Ridge regression** (a small weight penalty keeping the fitted steering rule smooth) trained exclusively on clean centerline expert drives. Right now DAgger is turned OFF and the shaded blue corridor starts extra wide, so pure orange BC barely stays inside.\n\nStress-test this static offline policy to witness covariate shift firsthand. Pull the **Init Shift** $\\varepsilon$ handle farther off the dashed centerline, bend the road sharper with **Corridor Bend**, or narrow **Corridor Width** until compounding $O(\\varepsilon T^2)$ errors drive a large fraction of the orange rollout straight outside the blue corridor walls.",
      tryPrompt:
        "Stress-test pure offline imitation by perturbing the starting offset, bending the road, or tightening the lane until compounding drift drives the orange BC path well outside the corridor.",
      presetPatch: {
        viewMode: "corridor",
        daggerRounds: 0,
        corridorHalfWidth: 0.24,
        cnfDim: 16,
        odeSteps: 20,
        recapThreshold: 0.15,
        grpoEps: 0.2
      },
      visibleControls: ["corridorHalfWidth"],
      visibleLayers: ["corridor"],
      canvasStage: "bc-only",
      focusHandles: ["perturb", "bend"],
      hudIndices: [0],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt:
          "Expose closed-loop covariate shift by making pure Behavioral Cloning leave the shaded blue lane for a substantial portion of the rollout.",
        hint: "Drag the orange Init Shift $\\varepsilon$ handle farther away from the dashed centerline (or tighten Corridor Width / sharpen Corridor Bend) until `BC Exit` climbs to `30%` or higher.",
        check: (sim) => sim.bcDagger.bcOutPct >= 30,
        progressText: (sim) =>
          `BC Drift: ${sim.bcDagger.bcMeanErr.toFixed(3)} · BC Exit: ${sim.bcDagger.bcOutPct.toFixed(0)}%`
      },
      takeaway:
        "Pure Behavioral Cloning suffers compounding $O(\\varepsilon T^2)$ drift whenever closed-loop rollouts step off the expert demonstration manifold.",
      whyExplanation:
        "Perturbing the initial position or sharpening the turn exposed the Achilles heel of offline imitation. Because static demonstrations never taught recovery steering near the lane edges, one small early error snowballed into unfamiliar states at every subsequent step until the robot crossed the corridor wall.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Ridge BC & Quadratic Regret",
        formula: "W^* = (\\Phi^\\top \\Phi + \\lambda I)^{-1} \\Phi^\\top Y, \\qquad J(\\hat{\\pi}_{\\mathrm{BC}}) \\sim O(\\varepsilon T^2)",
        note: "Fitting $\\hat{\\pi}_{\\mathrm{BC}}$ strictly on the expert state distribution $d_{\\pi^*}$ allows off-manifold errors to compound quadratically across horizon length $T$.",
        citations: ["ross2011dagger"]
      }
    },
    {
      id: "dagger-aggregation",
      title: "DAgger: On-Policy Aggregation → O(εT)",
      body: "Step 1 showed that static expert demonstrations leave pure BC helpless once it strays off center. Now turn on interactive **DAgger (Dataset Aggregation)**: each round rolls out the current student policy, logs the off-center states it actually visits (green dots), asks the expert oracle for recovery steering there, and retrains on the growing dataset.\n\nStarting from a single aggregation round inside a narrow corridor, add enough interactive **DAgger Rounds** to teach reliable recovery across the bend and suppress the green trajectory's off-corridor **exit rate** (the percentage of rollout steps falling outside the blue lane walls). Drag **Corridor Bend** afterward to see whether on-policy recovery holds up around tighter curves.",
      tryPrompt:
        "Aggregate additional interactive expert rounds until the green DAgger trajectory recovers cleanly and stays almost entirely inside the narrow corridor.",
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
        prompt:
          "Run enough DAgger aggregation rounds to align training states with rollouts and keep off-corridor exit near zero.",
        hint: "Increase DAgger Rounds into the multi-round regime so green recovery labels populate the edges and `DAgger Out` falls to `5%` or less.",
        check: (sim, params) =>
          Number(params.daggerRounds ?? 1) >= 3 && sim.bcDagger.daggerOutPct <= 5,
        progressText: (sim, params) =>
          `Rounds: ${Number(params.daggerRounds ?? 1)} · DAgger Out: ${sim.bcDagger.daggerOutPct.toFixed(0)}%`
      },
      microCheck: {
        question:
          "How does DAgger collapse the quadratic $O(\\varepsilon T^2)$ compounding error of pure Behavioral Cloning down to linear $O(\\varepsilon T)$?",
        options: [
          "By querying an interactive expert for recovery actions on the exact states visited by the student policy's own rollouts.",
          "By raising Ridge regularization $\\lambda$ until every trajectory collapses to a straight horizontal line.",
          "By differentiating through an exact Jacobian trace inside a continuous ODE solver.",
          "By discarding every curved turn from the expert demonstration dataset."
        ],
        correctIndex: 0,
        hint: "Look at where the green recovery dots sit inside the corridor: they come directly from the student's own trajectory.",
        explanation:
          "Aggregating expert labels on states drawn from the student's induced distribution $d_{\\hat{\\pi}}$ closes the train-test covariate shift gap, teaching explicit recovery steering and cutting worst-case regret from $O(\\varepsilon T^2)$ to $O(\\varepsilon T)$."
      },
      takeaway:
        "DAgger aggregates interactive expert labels on visited off-manifold states, collapsing compounding regret from $O(\\varepsilon T^2)$ to $O(\\varepsilon T)$.",
      whyExplanation:
        "Collecting expert recovery actions along the student's own off-center visits eliminated the blind spots near the lane walls. Once the training distribution matches the closed-loop rollout distribution, small mistakes get corrected immediately instead of compounding across the full horizon $T$.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: No-Regret Online Aggregation",
        formula: "\\mathcal{D}_{i+1} = \\mathcal{D}_i \\cup \\{(s, \\pi^*(s)) : s \\sim d_{\\hat{\\pi}_i}\\}, \\qquad J(\\hat{\\pi}) \\sim O(\\varepsilon T)",
        note: "Iteratively aggregating on-policy expert corrections aligns training covariates with $d_{\\hat{\\pi}}$ and reduces imitation learning to no-regret online learning.",
        citations: ["ross2011dagger"]
      }
    },
    {
      id: "cnf-vs-cfm",
      title: "CNF Trace FLOPs vs Simulation-Free Flow Matching",
      bridgePages: [
        {
          id: "bridge-imitation-to-flows-a",
          kicker: "Concept Bridge 3A",
          title: "Why Multimodal Actions Need Flows (and Why Exact CNFs Are Slow)",
          body: "Steps 1 and 2 cured lane drift for a single deterministic steering angle. Real manipulation tasks are often **multimodal**: a robot arm can reach left or right around a coffee mug, and averaging both valid choices drives the wrist straight into the mug. Representing full multi-peaked action distributions requires generative flow models.\n\nClassic **Continuous Normalizing Flows (CNFs)** compute exact log-likelihood by integrating an **ODE** across $N_{\\text{steps}}$ small steps and summing the **Jacobian trace** (divergence) $\\mathrm{Tr}(\\partial f / \\partial x)$ at every step. Computing that exact trace requires $D$ directional derivative passes (**Jacobian-vector products**, or **JVPs**) per ODE step for an action vector of dimension $D$. Look at the top red bar on the log-scale chart: **FLOPs** (floating-point arithmetic operations, shown in millions as `MFLOP`) blow up linearly in both $N_{\\text{steps}}$ and $D$. Next, we compare three faster ways to train and sample flows.",
          callout:
            "The top red bar shows exact CNF training cost exploding as both action dimension $D$ and ODE integration steps grow.",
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
          canvasStage: "flops-full",
          focusHandles: [],
          hudIndices: [2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-imitation-to-flows-b",
          kicker: "Concept Bridge 3B",
          title: "Simulation-Free CFM, Hutchinson Probes, and 1-NFE MeanFlow",
          body: "Now compare all four log-scale bars on screen. Second from top, orange **Hutchinson (1-probe)** avoids all $D$ derivative passes by estimating the Jacobian trace with a single random probe vector, trading lower cost for extra gradient noise.\n\nThird, green **Conditional Flow Matching (CFM)** eliminates ODE integration and Jacobian traces during training completely! It simply picks a random noise sample $x_0$, a real action $x_1$, and an intermediate time $t$, then regresses the straight connecting velocity arrow $x_1 - x_0$ in roughly `3` forward-equivalent passes. That gives the exact training FLOP ratio $N_{\\text{steps}}(1 + 2D)/3$ shown in the bottom badge. Finally, blue **MeanFlow** distills average velocity across intervals so test-time action generation finishes in a single `1-NFE` (one function evaluation) step for high-rate robot control.",
          callout:
            "Simulation-free CFM removes ODE and trace overhead during training, while 1-NFE MeanFlow makes test-time action sampling instant.",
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
          canvasStage: "flops-full",
          focusHandles: [],
          hudIndices: [2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On this horizontal log-scale `MFLOP` chart, compare all four flow methods side by side: red **Exact CNF** ($D$ JVP passes per ODE step), orange **Hutchinson 1-probe** (stochastic trace), green simulation-free **CFM** (direct regression on $x_1 - x_0$), and blue **1-NFE MeanFlow** inference. Right now both dimensionality and ODE depth start small, so the compute gap is modest.\n\nScale **Action/State Dim** $D$ (for example, moving from a tiny 2D point toward a full bimanual humanoid action chunk) and **CNF ODE Steps** upward to witness how rapidly exact-trace CNF cost outpaces simulation-free CFM until the speedup crosses two full orders of magnitude.",
      tryPrompt:
        "Scale action dimensionality and ODE integration depth upward until exact-trace CNF training becomes more than two orders of magnitude costlier than simulation-free CFM.",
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
      hudIndices: [2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt:
          "Scale action dimension and ODE solver steps into a high-dimensional robotics regime where exact CNF requires over `200×` more training FLOPs than simulation-free CFM.",
        hint: "Raise both Action/State Dim $D$ and CNF ODE Steps so their product drives the `CNF/CFM` ratio past `200×`.",
        check: (sim) => sim.flops.speedupExactVsCfm >= 200,
        progressText: (sim) =>
          `Exact CNF / CFM: ${sim.flops.speedupExactVsCfm.toFixed(0)}×`
      },
      takeaway:
        "Simulation-free CFM and 1-NFE MeanFlow bypass $O(D \\cdot N_{\\mathrm{steps}})$ ODE divergence traces, slashing compute by orders of magnitude.",
      whyExplanation:
        "Raising both action dimensionality $D$ and ODE integration steps showed why exact-trace CNFs stall on high-DoF robots: computing $\\mathrm{Tr}(\\partial f/\\partial x)$ multiplies cost by $N_{\\mathrm{steps}}(1 + 2D)$. Regressing straight conditional velocities directly lets CFM scale cleanly to large vision-language-action policies.",
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Simulation-Free Flow Matching",
        formula:
          "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{t, x_0, x_1}\\!\\left[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|_2^2\\right], \\qquad \\frac{\\mathrm{FLOP}_{\\mathrm{CNF}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} = \\frac{N_{\\mathrm{steps}}(1 + 2D)}{3}",
        note: "Conditional Flow Matching regresses straight interpolant velocities without integrating an ODE during training, while MeanFlow distills average velocities for 1-step inference.",
        citations: ["lipman2023", "meanflow2025"]
      }
    },
    {
      id: "recap-vs-grpo",
      title: "Bimodal RL: RECAP Advantage Gate vs GRPO (G=8)",
      bridgePages: [
        {
          id: "bridge-flows-to-rl-a",
          kicker: "Concept Bridge 4A",
          title: "Surpassing Demonstrations Around Obstacles With RECAP",
          body: "Imitation learning and flow matching (Steps 1 through 3) can faithfully copy demonstrations, yet they can never discover better strategies than the data they saw. Now a red **Obstacle** blocks the center of the workspace, splitting safe routes into two separate corridors (upper and lower: a **bimodal** solution). To surpass static demos, Reinforcement Learning scores each rollout using **Advantage** $A$, defined as a rollout's return minus the baseline average ($A > 0$ means better than usual, $A < 0$ means worse).\n\n**RECAP** upgrades flow matching with a simple advantage gate: it trains the generative flow exclusively on rollouts exceeding threshold $A \\ge \\tau$. Look at the left arena: **green** trajectories pass the gate ($A \\ge \\tau$), keeping both safe upper and lower detours alive without averaging them into a crash, while low-reward **gray** trajectories are filtered out.",
          callout:
            "Green paths pass RECAP's advantage gate ($A \\ge \\tau$), preserving both safe bimodal corridors around the red obstacle without collapsing them.",
          presetPatch: {
            viewMode: "recap_grpo",
            daggerRounds: 3,
            corridorHalfWidth: 0.16,
            cnfDim: 32,
            odeSteps: 25,
            recapThreshold: 0.15,
            grpoEps: 0.25
          },
          visibleLayers: ["rl"],
          canvasStage: "rl-full",
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.35, ny: 0.50 }
        },
        {
          id: "bridge-flows-to-rl-b",
          kicker: "Concept Bridge 4B",
          title: "Critic-Free GRPO (G = 8) & Probability-Ratio Clipping",
          body: "Classical policy-gradient RL trains a separate neural **critic** network to predict baseline returns, which doubles memory use and can destabilize training. **GRPO (Group Relative Policy Optimization)** removes the critic entirely: it samples a group of $G = 8$ rollouts from the exact same start state and normalizes each rollout's reward against the group's own mean and standard deviation to form group-relative advantage $\\hat{A}_i$.\n\nLook at the right panel. Each horizontal bar plots a rollout's **probability ratio** $r_i = \\pi_{\\text{new}} / \\pi_{\\text{old}}$ relative to the vertical dashed `1.0` line (meaning no policy change). **Green** bars have positive advantage ($\\hat{A}_i \\ge 0$) and **orange** bars have negative advantage ($\\hat{A}_i < 0$). Whenever a rollout's ratio tries to jump outside the shaded purple trust band $[1 - \\varepsilon, 1 + \\varepsilon]$, its dot turns **red** and gets clipped so one lucky rollout cannot wreck the policy, while a gentle **KL penalty** anchors updates near the reference policy. On the left arena, purple curves highlight clipped rollouts, blue marks unclipped GRPO rollouts, and red marks collisions.",
          callout:
            "On the right chart, ratios crossing the purple $[1 - \\varepsilon, 1 + \\varepsilon]$ fence turn red and clip, keeping critic-free policy updates stable.",
          presetPatch: {
            viewMode: "recap_grpo",
            daggerRounds: 3,
            corridorHalfWidth: 0.16,
            cnfDim: 32,
            odeSteps: 25,
            recapThreshold: 0.15,
            grpoEps: 0.2
          },
          visibleLayers: ["rl"],
          canvasStage: "rl-full",
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "Both panels now compare `8` candidate trajectories launched from the same start around the movable red **Obstacle**. Right now the filters start very permissive: GRPO's purple trust band $[1 - \\varepsilon, 1 + \\varepsilon]$ is wide so large policy shifts go unclipped, and RECAP's advantage gate $\\tau$ sits below zero so even below-average rollouts slip into training.\n\nDrag the red **Obstacle** vertically to see how shifting clearance reshapes upper versus lower route advantages. Then tighten the safety filter using either control: narrow the **GRPO Clip** trust band so oversized probability ratios get capped at the fence, or raise the **RECAP Adv Gate** so only clearly above-average safe detours pass into flow-matching training.",
      tryPrompt:
        "Shift the red obstacle vertically, then make either the GRPO trust-region fence or the RECAP advantage filter strict enough to reject risky or overly aggressive rollout updates.",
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
        prompt:
          "Enforce a conservative RL update by tightening the GRPO clipping trust band or raising the RECAP advantage gate to filter out risky rollouts.",
        hint: "Either lower GRPO Clip $\\varepsilon$ into a tighter band around `1.0` (so red clipped dots appear on the right chart) or raise RECAP Adv Gate $\\tau$ cleanly above zero so low-reward paths drop out.",
        check: (_sim, params) =>
          Number(params.grpoEps ?? 0.35) <= 0.15 ||
          Number(params.recapThreshold ?? -0.1) >= 0.3,
        progressText: (sim, params) =>
          `GRPO clipped: ${sim.recapGrpo.grpoClippedCount}/8 (ε=${Number(params.grpoEps ?? 0.35).toFixed(2)}) · RECAP pass: ${sim.recapGrpo.recapPassRatePct.toFixed(0)}%`
      },
      takeaway:
        "RECAP preserves multimodal safe detours via advantage gating, while GRPO stabilizes critic-free policy updates with group normalization and ratio clipping.",
      whyExplanation:
        "Tightening the GRPO ratio band $[1 - \\varepsilon, 1 + \\varepsilon]$ or raising RECAP's advantage gate $\\tau$ prevented low-reward collisions and oversized probability jumps from corrupting the policy. Pairing multimodal flow-matching heads with conservative RL updates lets physical AI systems improve beyond static human demonstrations without collapsing into unsafe averages.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: GRPO Clipped Surrogate",
        formula:
          "\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\frac{1}{G}\\sum_{i=1}^{G} \\min\\!\\Big(r_i \\hat{A}_i,\\; \\operatorname{clip}(r_i, 1-\\varepsilon, 1+\\varepsilon)\\hat{A}_i\\Big) - \\beta\\,D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})",
        note: "RECAP filters flow-matching targets by $A(\\tau) \\ge \\tau$, while GRPO normalizes rewards across $G = 8$ same-state rollouts and clips probability ratios $r_i$ inside $[1-\\varepsilon, 1+\\varepsilon]$.",
        citations: ["recap2025", "shao2024"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab08-q1-covariate-shift",
      title: "Root Cause of O(εT²) Drift",
      question:
        "A Behavioral Cloning policy achieves tiny single-step steering error $\\varepsilon$ on held-out expert frames, yet still crashes out of a curved corridor during live closed-loop driving. Why does error grow as $O(\\varepsilon T^2)$?",
      options: [
        "Ridge regression always diverges whenever horizon length $T$ exceeds `10`.",
        "One small mistake nudges the robot off the expert manifold into unseen edge states (covariate shift), where larger errors stack at every subsequent step.",
        "The expert demonstrations intentionally steer toward the outer corridor wall.",
        "Squared-error loss forces the robot to stop moving after the first time step."
      ],
      correctIndex: 1,
      hint: "Compare the distribution of states recorded in offline demos against the states visited during live closed-loop execution.",
      explanation:
        "In closed-loop driving, each action changes the next input state. Once a small single-step error $\\varepsilon$ pushes the robot off the expert manifold where no recovery examples exist, errors compound step by step up to $O(\\varepsilon T^2)$ over horizon $T$.",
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
      title: "Operational Requirement of DAgger",
      question:
        "DAgger reduces imitation drift from $O(\\varepsilon T^2)$ to $O(\\varepsilon T)$, yet comes with a real engineering tradeoff. What extra resource does DAgger require that plain offline Behavioral Cloning does not?",
      options: [
        "Removing all steering sensors from the robot during closed-loop testing.",
        "Computing exact $D$-dimensional Jacobian traces through a continuous ODE.",
        "An interactive expert (human teleoperator or privileged oracle) able to label recovery actions on the states the student policy actually visits.",
        "Running `64` stochastic MPPI rollouts inside every Ridge regression update."
      ],
      correctIndex: 2,
      hint: "Remember where the green off-center training dots inside the corridor come from during each DAgger round.",
      explanation:
        "DAgger relies on querying an expert oracle for corrective steering actions at states drawn from the student's own rollouts $d_{\\hat{\\pi}}$. That interactive labeling loop aligns training and test distributions while demanding live expert access.",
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
      title: "Exact CNF vs CFM Compute Scaling",
      question:
        "For a robot action dimension of $D = 32$ and $N_{\\mathrm{steps}} = 25$ ODE solver steps, roughly how much costlier is training an exact-trace CNF compared to simulation-free CFM?",
      options: [
        "Only `1.2×` costlier because all ODE steps execute simultaneously in one matrix multiply.",
        "Identical cost (`1×`) whenever action dimension $D$ is a power of two.",
        "CFM is `25×` slower than exact CNF once $D$ exceeds `16`.",
        "Over `500×` costlier because exact CNF pays $N_{\\mathrm{steps}}(1 + 2D)/3 \\approx 542\\times$."
      ],
      correctIndex: 3,
      hint: "Substitute $N_{\\mathrm{steps}} = 25$ and $D = 32$ into the FLOP ratio $N_{\\mathrm{steps}}(1 + 2D) / 3$.",
      explanation:
        "Exact divergence requires $D$ Jacobian-vector products at every ODE step, multiplying training FLOPs by $N_{\\mathrm{steps}}(1 + 2D)/3 = 25 \\times 65 / 3 \\approx 542\\times$ relative to simulation-free CFM, which regresses straight target velocities $(x_1 - x_0)$ in one pass.",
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
        "When a red obstacle creates equally valid upper and lower safe corridors, how does advantage-gated flow matching (RECAP) improve over demonstrations without crashing straight into the middle?",
      options: [
        "It retains only high-advantage rollouts ($A \\ge \\tau$) as conditional flow-matching targets, preserving both safe corridors without averaging them into a colliding midpoint.",
        "It permanently deletes the lower route whenever the upper route finishes `1` ms faster.",
        "It replaces the generative flow head with a single deterministic mean action.",
        "It assigns extra positive weight to every negative-advantage collision rollout."
      ],
      correctIndex: 0,
      hint: "Recall why generative flow models represent bimodal distributions cleanly whereas single-point MSE averages separated modes.",
      explanation:
        "By filtering training targets on advantage $A \\ge \\tau$ while training a conditional flow field, RECAP rejects low-reward collisions yet preserves full multimodal support across both safe upper and lower branches.",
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
        "How does GRPO estimate rollout advantage $\\hat{A}_i$ and prevent destructive oversized policy updates without training a separate neural critic network?",
      options: [
        "It sets advantage to zero whenever any rollout avoids the obstacle.",
        "It normalizes each reward against a group of $G$ same-state rollouts to compute $\\hat{A}_i$, and clips policy probability ratios $r_i$ inside $[1 - \\varepsilon, 1 + \\varepsilon]$ with a KL penalty.",
        "It solves an exact `4×4` Discrete Algebraic Riccati Equation after every minibatch.",
        "It freezes all hidden neural weights and updates only a single bias scalar."
      ],
      correctIndex: 1,
      hint: "Look at the two mechanisms plotted on the right GRPO panel: the $G = 8$ group rows and the shaded purple clipping band.",
      explanation:
        "GRPO draws a group of $G = 8$ trajectories from the same state and uses the group mean and standard deviation as a critic-free baseline for $\\hat{A}_i$. PPO-style ratio clipping inside $[1 - \\varepsilon, 1 + \\varepsilon]$ plus a KL term keeps updates within a safe trust region.",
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
      id: "dd-intro-1-bc-drift",
      slideId: "intro-1-bc-drift",
      title: "Supervised Behavioral Cloning & Closed-Loop State Distribution",
      category: "theory",
      markdown:
        "Behavioral Cloning treats control as standard i.i.d. supervised learning, minimizing $\\mathbb{E}_{s \\sim d_{\\pi^*}}[\\ell(\\hat{\\pi}(s), \\pi^*(s))]$ over recorded expert state-action pairs [@ross2011dagger]. While simple and offline, deployment runs in closed loop where the learned policy induces its own visitation distribution $d_{\\hat{\\pi}}$ rather than $d_{\\pi^*}$. Any mismatch between $d_{\\hat{\\pi}}$ and $d_{\\pi^*}$ breaks standard i.i.d. generalization bounds.",
      formula:
        "\\hat{\\pi}_{\\mathrm{BC}} = \\arg\\min_{\\pi} \\; \\mathbb{E}_{s \\sim d_{\\pi^*}}\\!\\big[\\ell(\\pi(s), \\pi^*(s))\\big], \\qquad d_{\\hat{\\pi}} \\neq d_{\\pi^*}",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-intro-2-compounding",
      slideId: "intro-2-compounding",
      title: "Proof Sketch of Quadratic O(εT²) Compounding Error",
      category: "theory",
      markdown:
        "Suppose a cloned policy has probability at most $\\varepsilon$ of making a mistake on any state drawn from $d_{\\pi^*}$ [@ross2011dagger]. At step $t$, the chance it has already made at least one prior error is bounded by $t\\varepsilon$; once off the expert manifold, worst-case per-step cost can reach `1`. Summing across horizon $t = 1, \\dots, T$ yields total expected task cost $\\sum_{t=1}^T t\\varepsilon = O(\\varepsilon T^2)$, explaining why doubling episode length can quadruple failure severity.",
      formula:
        "J(\\hat{\\pi}_{\\mathrm{BC}}) - J(\\pi^*) \\le \\sum_{t=1}^{T} \\big(1 - (1 - \\varepsilon)^t\\big) \\le \\varepsilon \\frac{T(T+1)}{2} = O(\\varepsilon T^2)",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-intro-3-dagger",
      slideId: "intro-3-dagger",
      title: "DAgger Reduction to No-Regret Online Learning",
      category: "theory",
      markdown:
        "Ross, Gordon, and Bagnell proved that aggregating expert labels along the student's own rollouts turns imitation learning into online convex optimization over state distributions $d_{\\pi_i}$ [@ross2011dagger]. Using a no-regret learner guarantees average policy loss scales linearly as $O(\\varepsilon T) + O(\\log N / N)$ in horizon length $T$. In practice, mixing $\\beta_i \\pi^* + (1 - \\beta_i)\\hat{\\pi}_i$ during early rounds keeps physical robots safe while collecting recovery labels.",
      formula:
        "\\mathcal{D}_{i+1} = \\mathcal{D}_i \\cup \\{(s, \\pi^*(s)) : s \\sim d_{\\pi_i}\\}, \\qquad J(\\hat{\\pi}) \\le J(\\pi^*) + u\\,T\\,\\varepsilon_N + O(1)",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Modern Physical AI Policy Stack: Imitation, Generative Flows & RL",
      category: "systems",
      markdown:
        "State-of-the-art robot policies layer all three ideas from this lab into one pipeline [@chi2023diffusion; @lipman2023; @recap2025]. Pretraining uses large-scale imitation with multimodal flow-matching or diffusion action heads so policies never average separated trajectories. Interactive human corrections (DAgger-style interventions) patch covariate shift near contact edges, and post-training RL (RECAP or GRPO) lifts performance strictly past human demonstrator speed and reliability.",
      formula:
        "\\text{Pretrain (CFM/Diffusion BC)} \\;\\longrightarrow\\; \\text{Online Corrections (DAgger)} \\;\\longrightarrow\\; \\text{Post-Train RL (RECAP / GRPO)}",
      citations: ["chi2023diffusion", "lipman2023", "recap2025"]
    },
    {
      id: "dd-step-1-bc-compounding-error",
      slideId: "bc-compounding-error",
      title: "Closed-Form RBF Ridge Regression for Continuous Steering",
      category: "architecture",
      markdown:
        "This lab's corridor solver fits a smooth policy $\\hat{\\pi}(s) = W^\\top \\phi(s)$ using Gaussian radial basis features $\\phi_j(s) = \\exp(-\\|s - c_j\\|^2 / (2\\ell^2))$ and L2 Ridge penalty $\\lambda \\|W\\|_F^2$ [@ross2011dagger]. Solving the normal equations $W^* = (\\Phi^\\top\\Phi + \\lambda I)^{-1}\\Phi^\\top Y$ in closed form guarantees exact optimization with zero stochastic SGD noise, proving that the observed corridor exit comes purely from covariate shift rather than underfitting.",
      formula:
        "\\phi_j(s) = \\exp\\!\\left(-\\frac{\\|s - c_j\\|_2^2}{2\\ell^2}\\right), \\qquad W^* = (\\Phi^\\top \\Phi + \\lambda I)^{-1} \\Phi^\\top Y",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-step-2-dagger-aggregation",
      slideId: "dagger-aggregation",
      title: "Dataset Growth & Diminishing Returns Across DAgger Rounds",
      category: "systems",
      markdown:
        "Because every DAgger round appends newly visited off-manifold states to the aggregate buffer $\\mathcal{D}_i$, the effective support widens rapidly over the first `3` to `4` rounds before stabilizing [@ross2011dagger]. Notice in the Live Inspector how rollout drift plunges sharply between Round 0 (pure BC) and Round 3 once recovery gradients cover both lane walls. Practical robotics systems trigger human takeovers selectively when uncertainty spikes to reduce labeling load.",
      formula:
        "\\mathbb{E}_{s \\sim d_{\\hat{\\pi}}}\\!\\big[\\ell(\\hat{\\pi}(s), \\pi^*(s))\\big] \\approx \\frac{1}{|\\mathcal{D}_R|}\\sum_{(s, a^*) \\in \\mathcal{D}_R} \\ell(\\hat{\\pi}(s), a^*)",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-bridge-imitation-to-flows-a",
      slideId: "bridge-imitation-to-flows-a",
      title: "Instantaneous Change-of-Variables & Exact CNF Trace Cost",
      category: "theory",
      markdown:
        "A Continuous Normalizing Flow evolves a sample $\\mathbf{x}(t) \\in \\mathbb{R}^D$ via ODE $\\dot{\\mathbf{x}} = f_\\theta(\\mathbf{x}, t)$ while tracking log-density via the instantaneous change-of-variables formula $\\frac{d}{dt}\\ln p(\\mathbf{x}(t)) = -\\mathrm{Tr}(\\partial f_\\theta / \\partial \\mathbf{x})$ [@chen2018neuralode]. Computing every diagonal entry of the $D \\times D$ Jacobian exactly requires $D$ separate vector-Jacobian or Jacobian-vector products at every single ODE step, making exact maximum-likelihood training scale as $O(D \\cdot N_{\\mathrm{steps}})$.",
      formula:
        "\\ln p(\\mathbf{x}_1) = \\ln p(\\mathbf{x}_0) - \\int_0^1 \\mathrm{Tr}\\!\\left(\\frac{\\partial f_\\theta(\\mathbf{x}_t, t)}{\\partial \\mathbf{x}_t}\\right) dt",
      citations: ["chen2018neuralode"]
    },
    {
      id: "dd-bridge-imitation-to-flows-b",
      slideId: "bridge-imitation-to-flows-b",
      title: "Conditional Flow Matching & MeanFlow 1-NFE Distillation",
      category: "architecture",
      markdown:
        "Conditional Flow Matching proves that regressing a neural velocity field $v_\\theta(x_t, t)$ directly against simple straight-line conditional paths $x_t = (1-t)x_0 + t x_1$ has the exact same expected gradient as matching the intractable marginal flow, with zero ODE calls or Jacobian traces during training [@lipman2023]. **MeanFlow** [@meanflow2025] extends this by learning interval-averaged velocity $u(x_t, r, t)$ satisfying the MeanFlow identity, enabling single-step (`1-NFE`) robot action generation at high control frequencies.",
      formula:
        "\\mathcal{L}_{\\mathrm{CFM}}(\\theta) = \\mathbb{E}_{t, x_0, x_1}\\!\\left[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|_2^2\\right], \\qquad u(x_t, r, t) = \\frac{1}{t-r}\\int_r^t v(x_\\tau, \\tau)\\,d\\tau",
      citations: ["lipman2023", "meanflow2025"]
    },
    {
      id: "dd-step-3-cnf-vs-cfm",
      slideId: "cnf-vs-cfm",
      title: "Exact FLOP Accounting for High-DoF Action Chunk Policies",
      category: "systems",
      markdown:
        "Modern robot policies predict action chunks spanning $H = 16$ future timesteps across $7$ to $14$ joints ($D \\ge 64$ to $224$) [@chi2023diffusion; @lipman2023]. At $D = 64$ and $N_{\\mathrm{steps}} = 25$, an exact CNF pays $25 \\times (1 + 128)/3 \\approx 1075\\times$ more FLOPs per optimization step than simulation-free CFM. Even Hutchinson's 1-probe trace estimator still pays $O(N_{\\mathrm{steps}})$ ODE backprop cost, explaining why modern VLA action experts universally adopt simulation-free flow matching.",
      formula:
        "\\frac{\\mathrm{FLOP}_{\\mathrm{Exact\\,CNF}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} = \\frac{N_{\\mathrm{steps}}(1 + 2D)}{3}, \\qquad \\frac{\\mathrm{FLOP}_{\\mathrm{Hutch}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} = N_{\\mathrm{steps}}",
      citations: ["chi2023diffusion", "lipman2023"]
    },
    {
      id: "dd-bridge-flows-to-rl-a",
      slideId: "bridge-flows-to-rl-a",
      title: "RECAP Advantage-Conditioned Flow Matching Beyond Demonstrations",
      category: "architecture",
      markdown:
        "In advantage-weighted or advantage-gated imitation (**RECAP**), a learned value function estimates rollout advantage $A(\\tau) = R(\\tau) - V(s_0)$ [@recap2025; @sutton2018rl]. Conditioning or filtering flow-matching updates strictly on high-advantage trajectories $A(\\tau) \\ge \\tau$ concentrates probability mass onto optimal safe paths while retaining full multimodal expressiveness across equally good corridors, avoiding the mode collapse often seen in naive deterministic policy gradients.",
      formula:
        "\\mathcal{L}_{\\mathrm{RECAP}}(\\theta) = \\mathbb{E}_{(s, \\tau) \\sim \\mathcal{D}}\\!\\left[\\mathbb{I}\\big(A(\\tau) \\ge \\tau\\big)\\,\\big\\|v_\\theta(x_t, t \\mid s) - (x_1 - x_0)\\big\\|_2^2\\right]",
      citations: ["recap2025", "sutton2018rl"]
    },
    {
      id: "dd-bridge-flows-to-rl-b",
      slideId: "bridge-flows-to-rl-b",
      title: "Group-Relative Advantage Normalization & PPO-Style Trust Regions",
      category: "theory",
      markdown:
        "GRPO removes the neural value critic by drawing $G$ independent completions from the same prompt or robot state and standardizing their returns within the group: $\\hat{A}_i = (r_i - \\mu_G) / (\\sigma_G + \\delta)$ [@shao2024]. Combining this critic-free baseline with PPO's clipped importance ratio $r_i = \\pi_\\theta / \\pi_{\\mathrm{old}}$ [@schulman2017ppo] limits single-step policy drift to $[1 - \\varepsilon, 1 + \\varepsilon]$ while an explicit KL penalty prevents reward hacking.",
      formula:
        "\\hat{A}_i = \\frac{R_i - \\operatorname{mean}(\\{R_1,\\dots,R_G\\})}{\\operatorname{std}(\\{R_1,\\dots,R_G\\}) + \\delta}, \\qquad r_i = \\frac{\\pi_\\theta(a_i \\mid s)}{\\pi_{\\mathrm{old}}(a_i \\mid s)}",
      citations: ["shao2024", "schulman2017ppo"]
    },
    {
      id: "dd-step-4-recap-vs-grpo",
      slideId: "recap-vs-grpo",
      title: "Tuning Clipping ε and Advantage Threshold τ in Safe Robot RL",
      category: "systems",
      markdown:
        "Both $\\tau$ (RECAP) and $\\varepsilon$ (GRPO) control the exploration-versus-stability tradeoff in post-training RL [@recap2025; @shao2024; @schulman2017ppo]. Setting $\\tau$ too high starves the flow model of sample diversity (high variance), whereas setting $\\tau < 0$ leaks crashing trajectories into training. Similarly, shrinking GRPO's $\\varepsilon$ caps aggressive updates early for safe deployment, while overly wide $\\varepsilon$ allows one lucky outlier rollout to destabilize the policy.",
      formula:
        "\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\frac{1}{G}\\sum_{i=1}^{G} \\min\\!\\Big(r_i \\hat{A}_i,\\; \\operatorname{clip}(r_i, 1-\\varepsilon, 1+\\varepsilon)\\hat{A}_i\\Big) - \\beta\\,D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})",
      citations: ["recap2025", "shao2024", "schulman2017ppo"]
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

        const showDagger = rounds > 0 && String(state.canvasStage ?? "") !== "bc-only";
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

        if (mainInner.w < 380) {
          const pills = showDagger
            ? [
                { text: "Expert", color: PALETTE.blue, border: `${PALETTE.blue}55` },
                { text: "Pure BC", color: PALETTE.orange, border: `${PALETTE.orange}55` },
                { text: "DAgger", color: PALETTE.green, border: `${PALETTE.green}55` }
              ]
            : [
                { text: "Expert", color: PALETTE.blue, border: `${PALETTE.blue}55` },
                { text: "Pure BC Drift", color: PALETTE.orange, border: `${PALETTE.orange}55` }
              ];
          drawPillRow(ctx, pills, mainInner.x, mainInner.y + 3, mainInner.w, {
            align: "center",
            font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace"
          });
        } else {
          drawPillLabel(
            ctx,
            showDagger
              ? "Blue dashed: Expert  ·  Orange: Pure BC  ·  Green: DAgger"
              : "Blue dashed: Expert  ·  Orange: Pure BC O(εT²) Drift",
            mainInner.cx,
            mainInner.y + 13,
            { color: PALETTE.ink, bounds: mainInner }
          );
        }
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

        if (mainInner.w < 380) {
          drawPillRow(
            ctx,
            [
              { text: "RECAP≥τ", color: PALETTE.green, border: `${PALETTE.green}55` },
              { text: "Clipped", color: PALETTE.purple, border: `${PALETTE.purple}55` },
              { text: "Crash", color: PALETTE.red, border: `${PALETTE.red}55` }
            ],
            mainInner.x,
            mainInner.y + 3,
            mainInner.w,
            { align: "center", font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" }
          );
        } else {
          drawPillLabel(
            ctx,
            "Green: RECAP A≥τ  ·  Purple: GRPO Clipped  ·  Red: Collision",
            mainInner.cx,
            mainInner.y + 13,
            { color: PALETTE.ink, bounds: mainInner }
          );
        }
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
          ? `CNF Trace FLOPs vs CFM / MeanFlow (D=${Number(state.params.cnfDim ?? 16)}, N=${Number(state.params.odeSteps ?? 20)})`
          : "CNF Trace vs CFM FLOPs",
        `${state.sim.flops.speedupExactVsCfm.toFixed(0)}× step speedup`,
        PALETTE.blue
      );

      const fl = state.sim.flops;
      const narrowFlops = fInner.w < 380;
      const items = [
        { label: narrowFlops ? "Exact CNF (D·JVP)" : "Exact CNF (D·JVP + ODE)", val: fl.cnfExactFlops, color: PALETTE.red },
        { label: narrowFlops ? "Hutchinson (1-probe)" : "Hutchinson (1-probe trace)", val: fl.cnfHutchinsonFlops, color: PALETTE.orange },
        { label: narrowFlops ? "CFM (Sim-Free)" : "CFM (Simulation-Free)", val: fl.cfmFlops, color: PALETTE.green },
        { label: narrowFlops ? "MeanFlow (1-NFE)" : "MeanFlow (1-NFE Inference)", val: fl.meanFlowInferFlops, color: PALETTE.blue }
      ];
      const minLog = 2.4;
      const maxLog = 10.6;
      const compactFlops = fInner.h < 150;
      const barH = isFullFlops ? (compactFlops ? 12 : 20) : 8;
      const topPad = isFullFlops ? (compactFlops ? 6 : 16) : 4;
      const botReserve = isFullFlops ? (compactFlops ? 30 : 58) : 14;
      const rowGap = Math.max(18, (fInner.h - topPad - botReserve) / items.length);
      ctx.save();
      const tickDefs = [
        { exp: 3, label: "10³" },
        { exp: 6, label: "10⁶" },
        { exp: 9, label: "10⁹" }
      ];
      const barsTopY = fInner.y + topPad + (isFullFlops && !compactFlops ? 17 : 12);
      const barsBotY = fInner.y + topPad + (items.length - 1) * rowGap + (isFullFlops && !compactFlops ? 17 : 12) + barH;
      if (fInner.w >= 120) {
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 2]);
        for (const tk of tickDefs) {
          const tx = fInner.x + ((tk.exp - minLog) / (maxLog - minLog)) * fInner.w;
          ctx.beginPath();
          ctx.moveTo(tx, barsTopY);
          ctx.lineTo(tx, barsBotY + 2);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
      items.forEach((it, idx) => {
        const y = fInner.y + topPad + idx * rowGap;
        const t = clamp(
          (Math.log10(Math.max(1, it.val)) - minLog) / (maxLog - minLog),
          0.02,
          1
        );
        ctx.font = isFullFlops && !narrowFlops
          ? "600 11.5px Inter, ui-sans-serif, sans-serif"
          : "600 9.5px Inter, ui-sans-serif, sans-serif";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "left";
        ctx.fillText(it.label, fInner.x, y + 9);
        ctx.font = isFullFlops && !narrowFlops
          ? "600 11px ui-monospace, monospace"
          : "600 9px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillStyle = it.color;
        ctx.fillText(`${(it.val / 1e6).toFixed(2)} MFLOP`, fInner.x + fInner.w, y + 9);

        const barY = y + (isFullFlops && !compactFlops ? 17 : 12);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(fInner.x, barY, fInner.w, barH);
        ctx.fillStyle = it.color;
        ctx.fillRect(fInner.x, barY, fInner.w * t, barH);
      });
      if (fInner.w >= 120 && barsBotY + 12 <= fInner.y + fInner.h - (isFullFlops ? 22 : 2)) {
        ctx.font = "500 8px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "center";
        for (const tk of tickDefs) {
          const tx = fInner.x + ((tk.exp - minLog) / (maxLog - minLog)) * fInner.w;
          ctx.fillText(tk.label, tx, barsBotY + 11);
        }
      }

      if (isFullFlops) {
        drawPillLabel(
          ctx,
          `Exact CNF/CFM = N_steps·(1+2D)/3 = ${fl.speedupExactVsCfm.toFixed(1)}×`,
          fInner.cx,
          fInner.y + fInner.h - 12,
          { color: PALETTE.blue, border: `${PALETTE.blue}55`, bounds: fInner }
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
      const padL = rInner.w < 380 ? 6 : 10;
      const padR = rInner.w < 380 ? 6 : 10;
      const plotX = rInner.x + padL;
      const plotW = Math.max(40, rInner.w - padL - padR);
      const plotTop = rInner.y + 4;
      const plotBot = rInner.y + rInner.h - 32;
      const plotH = Math.max(30, plotBot - plotTop);

      const xLo = plotX + ((1 - eps) / 1.6) * plotW;
      const xHi = plotX + ((1 + eps) / 1.6) * plotW;
      const xOne = plotX + (1.0 / 1.6) * plotW;
      ctx.save();
      ctx.fillStyle = "rgba(98, 80, 214, 0.08)";
      ctx.fillRect(xLo, plotTop, Math.max(4, xHi - xLo), plotH);
      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(xLo, plotTop);
      ctx.lineTo(xLo, plotBot);
      ctx.moveTo(xHi, plotTop);
      ctx.lineTo(xHi, plotBot);
      ctx.stroke();

      // r_i = 1.0 reference line ("no change")
      ctx.strokeStyle = PALETTE.slate;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(xOne, plotTop);
      ctx.lineTo(xOne, plotBot);
      ctx.stroke();
      ctx.setLineDash([]);

      const rows = state.sim.recapGrpo.grpoRollouts;
      const stepY = plotH / rows.length;
      rows.forEach((ro, i) => {
        const cy = plotTop + (i + 0.5) * stepY;
        const pxRaw = plotX + clamp(ro.rawRatio / 1.6, 0, 1) * plotW;
        const pxClip = plotX + clamp(ro.clippedRatio / 1.6, 0, 1) * plotW;
        ctx.strokeStyle = ro.advantage >= 0 ? `${PALETTE.green}66` : `${PALETTE.orange}66`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(plotX, cy);
        ctx.lineTo(pxRaw, cy);
        ctx.stroke();

        ctx.fillStyle = ro.wasClipped ? PALETTE.red : ro.advantage >= 0 ? PALETTE.green : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(pxClip, cy, 3.2, 0, Math.PI * 2);
        ctx.fill();
      });

      // X-axis ticks 0.0, 0.5, 1.0, 1.5
      ctx.font = "600 8.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textBaseline = "top";
      for (const tick of [0.0, 0.5, 1.0, 1.5]) {
        const tx = plotX + (tick / 1.6) * plotW;
        ctx.textAlign = tick === 0 ? "left" : "center";
        ctx.fillText(tick.toFixed(1), tx, plotBot + 2);
      }

      ctx.font = rInner.w < 380 ? "600 8.2px ui-monospace, monospace" : "600 9px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText(
        rInner.w < 380
          ? `Band [${(1 - eps).toFixed(2)}, ${(1 + eps).toFixed(2)}] · Red=clipped · RECAP ${state.sim.recapGrpo.recapPassRatePct.toFixed(0)}%`
          : `r_i=1.0 ref · Band [${(1 - eps).toFixed(2)}, ${(1 + eps).toFixed(2)}] · Red=clipped · RECAP ${state.sim.recapGrpo.recapPassRatePct.toFixed(0)}%`,
        rInner.cx,
        plotBot + 15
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
        active: state.activeHandle === h.id,
        bounds: {
          x: lay.mainPanel.x + 6,
          y: lay.mainPanel.y + (lay.mainPanel.h < 148 ? 22 : 34),
          w: Math.max(40, lay.mainPanel.w - 12),
          h: Math.max(40, lay.mainPanel.h - 40)
        }
      });
    }
  },
  Inspector: Lab08Inspector
};
