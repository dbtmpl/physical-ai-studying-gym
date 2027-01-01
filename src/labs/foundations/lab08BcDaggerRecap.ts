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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: BC, DAgger, RECAP & GRPO",
      body: "Imagine teaching a student driver to follow a winding mountain road strictly from videos of an expert who never once left the center of the lane. In this lab, you will explore why naive imitation drifts off course, how interactive recovery cures it, why flow matching slashes training cost for multimodal actions, and how RL surpasses static demonstrations.",
      callout: "Compounding O(εT²) Behavioral Cloning drift solved via RBF Ridge DAgger, simulation-free CFM vs CNF trace FLOPs, and RECAP vs GRPO (G=8) bimodal obstacle RL.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-bc-drift",
      kicker: "Imitation Learning",
      title: "1. Why Pure Behavioral Cloning Drifts Off Course",
      body: "Turning recorded demos into offline supervised learning is called **Behavioral Cloning (BC)**. It fits $\\hat{\\pi}_{\\mathrm{BC}} = \\arg\\min_\\pi \\mathbb{E}_{s \\sim d_{\\pi^*}}[\\ell(\\pi(s), \\pi^*(s))]$, where $d_{\\pi^*}$ is the expert's state distribution and $\\ell$ is per-step action error. On screen right now, the dashed blue centerline marks the expert's path inside the curved corridor while solid orange traces the cloned BC robot.\n\nRight on the centerline, orange BC looks accurate. Yet once a tiny starting offset $\\varepsilon$ nudges the robot slightly off center during **closed-loop** driving (where its own steering chooses the next state), `BC Drift` (average distance from the centerline) grows rapidly across horizon $T$ until orange exits the shaded lane. Next, we unpack why tiny mistakes snowball so fast.",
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
      body: "Slide 1 showed pure Behavioral Cloning drifting out of the lane after one small starting nudge $\\varepsilon$. Zooming in on the diverging orange path exposes the root cause. Clean expert videos cover only a narrow ribbon around the centerline (the **expert manifold**), so the offline dataset never shows how to recover from the curb.\n\nThe instant a small per-step mistake probability $\\varepsilon$ pushes the student off that ribbon, its sensor state leaves $d_{\\pi^*}$, a train-versus-test mismatch called **covariate shift**. By step $t$, the chance of having already drifted off-manifold grows up to $t\\varepsilon$, leaving the untrained student to rack up worst-case errors on every remaining tick.\n\nSumming across horizon $T$ gives quadratic total regret, $\\sum_{t=1}^T t\\varepsilon = O(\\varepsilon T^2)$. As a quick gut check, making a road `10` times longer multiplies worst-case regret by `100` times! Crucially, this lane departure is a closed-loop distribution-shift artifact, not physical tire slip. Next, we cure it with interactive recovery data.",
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
      body: "Slide 2 showed that static offline demos leave a robot helpless once covariate shift nudges it toward the curb. How do we teach recovery? Put the student in the driver's seat during training, watch which off-center states it actually visits (shown as small **green dots** near the lane walls), ask the expert $\\pi^*(s)$ what to do there, and merge those fixes into the dataset: $\\mathcal{D}_{i+1} = \\mathcal{D}_i \\cup \\{(s, \\pi^*(s)) : s \\sim d_{\\hat{\\pi}_i}\\}$.\n\nThis interactive loop is called **DAgger (Dataset Aggregation)**. Refitting on the growing buffer aligns training states with closed-loop execution, collapsing regret from quadratic $O(\\varepsilon T^2)$ down to linear $O(\\varepsilon T)$.\n\nWatch the solid green path hug the blue lane cleanly while orange BC still wanders outside. The honest tradeoff: DAgger requires an interactive expert oracle ready to label new states online. Next, we extend imitation to multimodal flows and beyond-demo RL.",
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
      body: "Slides 1 through 3 solved single-lane compounding drift with DAgger. Real embodied robots face two bigger hurdles beyond mimicking one deterministic steering curve. First, manipulation and navigation are often **multimodal** (passing either left or right around an obstacle), which requires generative action distributions rather than averaging two paths into one crash. Second, pure imitation hits a hard performance ceiling at the quality of its demonstrations.\n\nIn the guided experiments ahead, you will test pure BC covariate shift, verify how iterative DAgger rounds close the off-manifold gap, compare exact-trace **Continuous Normalizing Flows (CNFs)** against simulation-free **Conditional Flow Matching (CFM)** and 1-step **MeanFlow**, and finally contrast advantage-gated **RECAP** against critic-free **GRPO** around a blocking obstacle.",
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
      body: "Slide 2 derived quadratic $O(\\varepsilon T^2)$ covariate-shift drift. Here the robot learns steering via closed-form **RBF** (Radial Basis Function) **Ridge regression**, $W^* = (\\Phi^\\top \\Phi + \\lambda I)^{-1}\\Phi^\\top Y$, trained strictly on clean centerline expert drives with DAgger OFF. Because the blue corridor starts extra wide, the orange BC trajectory currently looks deceptively safe.\n\nAn engineer inspects that exact closed-form Ridge fit (zero SGD noise!) and claims that pure offline BC will remain reliably inside the lane even under realistic deployment perturbations such as tighter lane tolerances, sharper turns, or small starting offsets $\\varepsilon$. Put that claim to the test on the live corridor to expose closed-loop covariate shift.",
      tryPrompt:
        "Falsify the 'exact offline fit stays safe' claim by finding a realistic corridor or starting-offset regime where pure BC exits the blue lane for a substantial share of the rollout.",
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
          "Expose closed-loop covariate shift by finding a regime where pure Behavioral Cloning exits the shaded blue corridor for a substantial portion of the rollout.",
        hint: "Why does pure BC look safe near the center of an extra-wide lane, and what happens to closed-loop drift when initial offset $\\varepsilon$, road bend, or lane tolerance pushes the rollout outside the narrow expert centerline?",
        check: (sim) => sim.bcDagger.bcOutPct >= 30,
        progressText: (sim) =>
          `BC Drift: ${sim.bcDagger.bcMeanErr.toFixed(3)} · BC Exit: ${sim.bcDagger.bcOutPct.toFixed(0)}%`
      },
      takeaway:
        "Pure Behavioral Cloning suffers compounding $O(\\varepsilon T^2)$ drift whenever closed-loop rollouts step off the expert demonstration manifold.",
      whyExplanation:
        "Exposing large off-corridor exits proved that exact closed-form optimization does not protect offline imitation from covariate shift. Because the training buffer contains zero examples near the corridor walls, the RBF weights have no restoring steering gradient once a perturbation nudges the robot off the centerline, so errors snowball across $T$ steps as $O(\\varepsilon T^2)$. The honest tradeoff: pure BC is cheap, safe, and fully offline, yet fragile whenever real deployment states drift outside demonstration support.",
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
      body: "Step 1 showed that exact offline fitting leaves pure BC helpless once it strays off the centerline. Now interactive **DAgger** starts inside a narrow corridor with `1` aggregation round already collected: the green dots mark off-center states from the first student rollout labeled by the expert, yet the green trajectory still leaks outside the blue walls.\n\nA teammate sees that `1`-round improvement and argues that a single round of DAgger already covers the curb, so running further rounds cannot meaningfully cut off-corridor exits while using the same RBF Ridge model. Put that 'one round is enough' claim to the test inside the narrow lane and verify whether iterative aggregation suppresses green lane exits nearly to zero.",
      tryPrompt:
        "Falsify the 'one round is enough' claim by testing how iterative on-policy aggregation eliminates green off-corridor exits inside the narrow lane.",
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
          "Align training covariates with closed-loop rollouts through interactive DAgger aggregation so off-corridor exit drops nearly to zero.",
        hint: "After just `1` round, the retrained student $\\hat{\\pi}_1$ visits slightly different states than pure BC did; how does iterating the on-policy aggregation loop change green recovery coverage near the lane edges?",
        check: (sim, params) =>
          Number(params.daggerRounds ?? 1) >= 3 && sim.bcDagger.daggerOutPct <= 5,
        progressText: (sim, params) =>
          `Rounds: ${Number(params.daggerRounds ?? 1)} · DAgger Out: ${sim.bcDagger.daggerOutPct.toFixed(0)}%`
      },
      microCheck: {
        question:
          "A robotics team wants to eliminate Behavioral Cloning's $O(\\varepsilon T^2)$ corridor exits without querying an interactive expert online, so they collect `10×` more clean expert demonstrations strictly along the centerline instead of running DAgger. Why does `10×` more centerline data still fail when a small perturbation nudges the robot toward the wall?",
        options: [
          "Extra centerline demonstrations still sample only $d_{\\pi^*}$ and leave zero recovery labels on off-manifold wall states, so covariate shift still triggers compounding drift once perturbed.",
          "Collecting `10×` more centerline demos increases Ridge regularization $\\lambda$ until steering freezes to zero.",
          "Online aggregation is needed only to reduce the ODE step count $N_{\\mathrm{steps}}$ inside the controller.",
          "More centerline data causes the expert manifold to become bimodal and average into the corridor wall."
        ],
        correctIndex: 0,
        hint: "Adding `10×` more samples along the exact same centerline shrinks error on $d_{\\pi^*}$, yet how many recovery examples does it add on the off-center states visited by $d_{\\hat{\\pi}}$?",
        explanation:
          "More samples drawn strictly from $d_{\\pi^*}$ shrink in-distribution error slightly, yet leave zero supervision near the lane boundaries. DAgger succeeds because it labels states drawn from the student's own induced distribution $d_{\\hat{\\pi}}$, directly teaching recovery steering and cutting regret from $O(\\varepsilon T^2)$ to $O(\\varepsilon T)$."
      },
      takeaway:
        "DAgger aggregates interactive expert labels on visited off-manifold states, collapsing compounding regret from $O(\\varepsilon T^2)$ to $O(\\varepsilon T)$.",
      whyExplanation:
        "Running multiple aggregation rounds refuted the single-round hypothesis: Round `1` patches pure BC's exit zone, yet the retrained policy $\\hat{\\pi}_1$ visits slightly shifted states $d_{\\hat{\\pi}_1}$ that require their own expert corrections until the aggregate buffer covers the full closed-loop trajectory tube. The honest systems tradeoff: each round demands online expert labeling and risks unsafe exploratory rollouts unless blended with expert authority $\\beta_i \\pi^*$ early on.",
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
          body: "Steps 1 and 2 cured lane drift for a single deterministic steering angle. Real manipulation tasks are often **multimodal**: a robot arm can reach left or right around a coffee mug, and averaging both valid paths drives the wrist straight into the mug. Representing multi-peaked action distributions requires generative flow models.\n\nClassic **Continuous Normalizing Flows (CNFs)** compute exact log-likelihood by stepping an **ODE** across $N_{\\text{steps}}$ ticks and summing the **Jacobian trace** (divergence) $\\mathrm{Tr}(\\partial f / \\partial x)$ at every tick. Computing that exact trace takes $D$ directional derivative passes (**Jacobian-vector products**, or **JVPs**) per ODE step for an action vector of dimension $D$.\n\nLook at the top red bar on the log-scale chart: **FLOPs** (floating-point operations, in millions as `MFLOP`) multiply across both $N_{\\text{steps}}$ and $D$. Next, we compare three faster ways to train and sample flows.",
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
          body: "Now compare all four log-scale bars on screen. Second from top, orange **Hutchinson (1-probe)** avoids all $D$ derivative passes by estimating the Jacobian trace with a single random probe vector, trading lower cost for extra gradient noise.\n\nThird, green **Conditional Flow Matching (CFM)** skips ODE integration and Jacobian traces during training completely. It simply draws noise $x_0$, a real action $x_1$, and time $t$, then regresses the straight velocity target $x_1 - x_0$ in roughly `3` forward-equivalent passes. That gives the exact training FLOP ratio $N_{\\text{steps}}(1 + 2D)/3$. As a gut check, at `D = 32` and `25` ODE steps, exact CNF costs $25 \\times 65 / 3 \\approx 542\\times$ more FLOPs!\n\nFinally, blue **MeanFlow** distills interval-averaged velocity so test-time generation finishes in `1-NFE` (one function evaluation). Next, you will test how rapidly this compute gap widens at realistic robot dimensions.",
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
      body: "On this horizontal log-scale `MFLOP` chart, both action dimensionality ($D = 8$) and ODE depth ($N_{\\text{steps}} = 10$) start small, so red **Exact CNF** sits only `57×` costlier than green simulation-free **CFM**.\n\nA systems engineer inspects this toy benchmark and claims that exact-trace CNFs stay within two orders of magnitude (`< 200×`) of simulation-free CFM even when moving toward realistic multi-joint robot action chunks and finer ODE integration. Test that claim across **Action/State Dim** $D$ and **CNF ODE Steps** to see how fast the compute gap explodes.",
      tryPrompt:
        "Falsify the 'within two orders of magnitude' claim by testing realistic high-dimensional robotics action chunks and ODE depths until exact-trace CNF exceeds `200×` the cost of simulation-free CFM.",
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
          "Locate a high-dimensional robotics flow regime where exact-trace CNF exceeds `200×` the training FLOPs of simulation-free CFM.",
        hint: "In the exact training cost ratio $N_{\\text{steps}}(1 + 2D)/3$, how do action dimension $D$ and ODE step count $N_{\\text{steps}}$ multiply together to push `CNF/CFM` past `200×`?",
        check: (sim) => sim.flops.speedupExactVsCfm >= 200,
        progressText: (sim) =>
          `Exact CNF / CFM: ${sim.flops.speedupExactVsCfm.toFixed(0)}×`
      },
      takeaway:
        "Simulation-free CFM and 1-NFE MeanFlow bypass $O(D \\cdot N_{\\mathrm{steps}})$ ODE divergence traces, slashing compute by orders of magnitude.",
      whyExplanation:
        "Scaling into realistic robotics dimensions refuted the two-orders-of-magnitude claim: because exact divergence requires $D$ directional derivative passes at every ODE step, training FLOPs multiply bilinearly as $N_{\\mathrm{steps}}(1 + 2D)/3$ relative to simulation-free CFM. Regressing straight conditional paths $(x_1 - x_0)$ directly lets flow-matching action heads scale effortlessly to high-DoF vision-language-action policies. The tradeoff: exact CNFs yield direct log-density evaluation during training, whereas CFM trades away one-shot training likelihood for massive speedups (and MeanFlow adds distillation complexity to achieve `1-NFE` inference).",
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
          body: "Imitation learning and flow matching (Steps 1 through 3) copy demonstrations faithfully, yet they can never outperform the data they saw. Now a red **Obstacle** blocks the center of the workspace, splitting safe routes into two separate corridors (upper and lower, a **bimodal** solution). To surpass static demos, Reinforcement Learning scores each rollout using **Advantage** $A$, its return minus the baseline average ($A > 0$ beats average, $A < 0$ trails average).\n\n**RECAP** upgrades flow matching with a clean advantage gate: it trains the generative flow strictly on rollouts exceeding threshold $A \\ge \\tau$. Look at the left arena: **green** trajectories pass the gate ($A \\ge \\tau$), keeping both safe upper and lower detours alive without averaging them into a crash, while low-reward **gray** trajectories are dropped. Next, we compare RECAP's gate against critic-free GRPO.",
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
          body: "Classical policy-gradient RL trains a separate neural **critic** network to predict baseline returns, doubling memory use and often destabilizing training. **GRPO (Group Relative Policy Optimization)** drops the critic completely. It samples a group of $G = 8$ rollouts from the exact same start state and normalizes each reward against the group mean and standard deviation to form group-relative advantage $\\hat{A}_i$.\n\nLook at the right panel. Each horizontal bar plots a rollout's **probability ratio** $r_i = \\pi_{\\text{new}} / \\pi_{\\text{old}}$ relative to the vertical dashed `1.0` line (no policy change), with **green** bars for $\\hat{A}_i \\ge 0$ and **orange** for $\\hat{A}_i < 0$.\n\nWhenever a ratio crosses the shaded purple trust fence $[1 - \\varepsilon, 1 + \\varepsilon]$, its dot turns **red** and clips while a gentle **KL penalty** anchors the policy (on the left arena, purple = clipped, blue = unclipped GRPO, red = collision). Next, you will test how both safety filters behave under permissive settings.",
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
      body: "Both panels now compare `8` rollouts launched from the same start around the movable red **Obstacle**. Right now both filters sit in a permissive regime: RECAP's advantage gate sits below zero ($\\tau = -0.10$) and GRPO's trust band is wide ($\\varepsilon = 0.35$), letting below-average paths slip into training and leaving oversized probability ratios unclipped.\n\nA practitioner argues that keeping $\\tau < 0$ and wide $\\varepsilon$ accelerates RL safely because the optimizer consumes more rollouts per batch. Drag the red **Obstacle** vertically to inspect how shifting clearance reshapes route advantages, then establish a conservative filtering regime (using either GRPO's trust band or RECAP's advantage gate) that blocks risky or overly aggressive updates.",
      tryPrompt:
        "Shift the red obstacle vertically, then establish a conservative RL filtering regime (via either GRPO's trust fence or RECAP's advantage gate) that blocks risky or overly aggressive updates.",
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
          "Establish a conservative RL update regime using either GRPO's ratio clip or RECAP's advantage gate to filter out risky rollouts.",
        hint: "What happens to crashing or below-average paths when $\\tau < 0$ in RECAP, and how must GRPO's trust band $[1 - \\varepsilon, 1 + \\varepsilon]$ change so oversized probability ratios turn red and clip?",
        check: (_sim, params) =>
          Number(params.grpoEps ?? 0.35) <= 0.15 ||
          Number(params.recapThreshold ?? -0.1) >= 0.3,
        progressText: (sim, params) =>
          `GRPO clipped: ${sim.recapGrpo.grpoClippedCount}/8 (ε=${Number(params.grpoEps ?? 0.35).toFixed(2)}) · RECAP pass: ${sim.recapGrpo.recapPassRatePct.toFixed(0)}%`
      },
      takeaway:
        "RECAP preserves multimodal safe detours via advantage gating, while GRPO stabilizes critic-free policy updates with group normalization and ratio clipping.",
      whyExplanation:
        "Moving into a conservative filtering regime showed why permissive RL thresholds fail: with $\\tau < 0$, RECAP trains its flow head directly on crashing or suboptimal paths, while wide $\\varepsilon$ lets a single noisy high-ratio rollout destabilize $\\pi_{\\text{new}}$. Tightening either $\\varepsilon$ or $\\tau$ keeps updates safe while preserving bimodal obstacle detours. The honest engineering tradeoff: setting $\\tau$ too high starves sample efficiency by discarding almost every rollout, and setting $\\varepsilon$ too tiny slows policy improvement.",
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
      title: "Horizon Scaling of Pure BC Regret",
      question:
        "A Behavioral Cloning policy has fixed single-step mistake probability $\\varepsilon = 0.01$ on expert states. If you double episode length from $T = 20$ to $T = 40$ steps, how does its worst-case closed-loop regret bound $O(\\varepsilon T^2)$ scale, and why?",
      options: [
        "It doubles ($2\\times$), because independent per-step errors add linearly across the `40` steps.",
        "It quadruples ($4\\times$), because an early covariate-shift mistake compounds across every remaining step in the horizon ($\\sum_{t=1}^T t\\varepsilon \\propto T^2$).",
        "It stays unchanged, because single-step offline accuracy $\\varepsilon = 0.01$ did not change.",
        "It grows eightfold ($8\\times$), because Ridge regression matrix inversion scales as $O(T^3)$."
      ],
      correctIndex: 1,
      hint: "In the closed-loop regret bound $J(\\hat{\\pi}_{\\mathrm{BC}}) - J(\\pi^*) \\le \\varepsilon T(T+1)/2$, by what factor does $T^2$ grow when $T$ doubles from `20` to `40`?",
      explanation:
        "Under i.i.d. open-loop prediction, doubling horizon $T$ only doubles expected error ($O(\\varepsilon T)$). In closed-loop control, one off-manifold mistake shifts all subsequent states outside $d_{\\pi^*}$, summing errors across $t = 1..T$ into $O(\\varepsilon T^2)$ so doubling $T$ quadruples worst-case regret."
      ,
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
        "DAgger reduces imitation drift from $O(\\varepsilon T^2)$ to $O(\\varepsilon T)$, yet introduces a major deployment constraint that offline Behavioral Cloning avoids. What extra capability does DAgger require?",
      options: [
        "Training a separate neural value critic $V(s)$ alongside the policy network.",
        "Computing exact $D$-dimensional Jacobian traces inside a continuous ODE solver.",
        "An interactive expert (human teleoperator or privileged oracle) able to label corrective recovery actions on the states the student policy actually visits online.",
        "Discarding all original expert demonstrations after Round `1` so only student actions remain."
      ],
      correctIndex: 2,
      hint: "Where do the corrective labels on the green off-center states come from during each DAgger round, and why cannot a fixed offline dataset supply them?",
      explanation:
        "DAgger aligns training and test distributions by querying an interactive expert $\\pi^*(s)$ on states visited by the student's own rollouts $s \\sim d_{\\hat{\\pi}_i}$. That online oracle access (and safe rollout execution during early rounds) is the core practical tradeoff of DAgger."
      ,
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
        "For a robot action chunk of dimension $D = 32$ and $N_{\\mathrm{steps}} = 25$ ODE solver steps, roughly how much costlier is training an exact-trace CNF compared to simulation-free CFM under the FLOP ratio $N_{\\mathrm{steps}}(1 + 2D)/3$?",
      options: [
        "Roughly `25×` costlier, scaling only with $N_{\\mathrm{steps}}$ independent of action dimension $D$.",
        "Roughly `65×` costlier, scaling only with $1 + 2D$ because all ODE steps backpropagate in one pass.",
        "Roughly `271×` costlier, because exact trace needs $D$ passes rather than $2D$ forward-plus-backward JVP passes.",
        "Over `500×` costlier (`~542×`), because every ODE step pays $1 + 2D = 65$ forward-equivalent passes versus `3` for simulation-free CFM."
      ],
      correctIndex: 3,
      hint: "Plug $N_{\\mathrm{steps}} = 25$ and $D = 32$ directly into $N_{\\mathrm{steps}}(1 + 2D)/3$: what numerical ratio do you obtain?",
      explanation:
        "Evaluating all $D = 32$ diagonal Jacobian entries at each of $N_{\\mathrm{steps}} = 25$ ODE steps yields $25 \\times (1 + 64) / 3 \\approx 542\\times$ more FLOPs than simulation-free CFM, which regresses straight conditional velocities $(x_1 - x_0)$ in one pass without integrating an ODE."
      ,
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
        "Around a centered red obstacle, both upper and lower detours earn high advantage $A = +0.8 > \\tau$. A teammate predicts that filtering with RECAP ($A \\ge \\tau$) will still average both surviving modes straight into the obstacle, just like MSE Behavioral Cloning. What is the flaw in their prediction?",
      options: [
        "RECAP trains a conditional flow-matching generative head on the surviving $A \\ge \\tau$ rollouts, which represents bimodal action distributions cleanly instead of regressing to a single conditional mean.",
        "RECAP automatically deletes the lower corridor whenever the upper corridor has equal advantage.",
        "RECAP replaces advantage gating with deterministic Ridge regression, which cannot average two paths.",
        "RECAP assigns negative advantage to both safe corridors so neither enters the training buffer."
      ],
      correctIndex: 0,
      hint: "What kind of generative policy head sits inside RECAP after the $A \\ge \\tau$ filter selects good rollouts, and how does it handle multimodal targets compared to single-point MSE?",
      explanation:
        "Advantage gating removes colliding rollouts while passing both high-advantage detours into a conditional flow-matching (CFM) policy. Because CFM models the full multimodal distribution rather than predicting a single deterministic average, both safe upper and lower corridors stay sharp and collision-free."
      ,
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
      title: "Edge Case of Critic-Free GRPO Group Normalization",
      question:
        "Suppose all $G = 8$ rollouts sampled by GRPO from a hard initial state hit the obstacle and receive the exact same reward $R_i = -10$. What happens to GRPO's group-relative advantages $\\hat{A}_i = (R_i - \\mu_G)/(\\sigma_G + \\delta)$, and what systems tradeoff does this expose?",
      options: [
        "Every $\\hat{A}_i$ becomes $-10$, creating a massive negative gradient that immediately discovers a safe detour.",
        "Every $\\hat{A}_i$ equals `0` because all rollouts tie the group mean $\\mu_G = -10$, yielding zero policy gradient and showing why critic-free GRPO needs sufficient group diversity $G$ or warm-start demos.",
        "Ratio clipping $[1 - \\varepsilon, 1 + \\varepsilon]$ automatically converts tied rewards into positive advantages on half the group.",
        "GRPO falls back to solving an exact `4×4` Discrete Algebraic Riccati Equation whenever $\\sigma_G = 0$."
      ],
      correctIndex: 1,
      hint: "Substitute $R_1 = R_2 = \\dots = R_8 = -10$ into $\\mu_G = \\operatorname{mean}(\\{R_i\\})$ and then evaluate $R_i - \\mu_G$: what learning signal remains?",
      explanation:
        "When every rollout in a GRPO group achieves the exact same reward, $R_i - \\mu_G = 0$ for all $i$, so every normalized advantage $\\hat{A}_i$ vanishes and the policy receives no reward gradient (only KL anchoring). Removing the value critic saves memory yet requires enough rollout diversity $G$ or imitation warm-starting so at least some trajectories outperform the group."
      ,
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
      slideIds: ["intro-0-overview", "intro-1-bc-drift"],
      title: "Supervised Behavioral Cloning & Closed-Loop State Distribution Shift",
      category: "theory",
      markdown:
        "Behavioral Cloning minimizes $\\mathbb{E}_{s \\sim d_{\\pi^*}}[\\ell(\\hat{\\pi}(s), \\pi^*(s))]$ as i.i.d. supervised learning over recorded expert trajectories [@ross2011dagger]. In deployment, however, control is closed-loop: the policy's own actions determine future states, inducing visitation measure $d_{\\hat{\\pi}}$ instead of $d_{\\pi^*}$. Because total variation distance $\\|d_{\\hat{\\pi}} - d_{\\pi^*}\\|_{\\mathrm{TV}}$ grows with horizon $T$, standard PAC generalization bounds on $d_{\\pi^*}$ fail to bound closed-loop task cost.",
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
        "Suppose a cloned policy errs with probability at most $\\varepsilon$ on any expert state $s \\sim d_{\\pi^*}$, and per-step task cost is bounded in $[0, 1]$ [@ross2011dagger]. By union bound, the probability of having made at least one prior error by step $t$ is at most $1 - (1 - \\varepsilon)^t \\le t\\varepsilon$; once off the expert manifold, no guarantee prevents worst-case cost `1` on every remaining step. Summing $t = 1..T$ yields $\\varepsilon T(T+1)/2 = O(\\varepsilon T^2)$. Notice this worst-case bound is tight for unstable plants, while strongly contractive systems recover naturally.",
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
        "Ross, Gordon, and Bagnell reduced imitation learning to no-regret online convex optimization over the sequence of student-induced distributions $d_{\\pi_i}$ [@ross2011dagger]. Aggregating expert labels on visited states guarantees average task regret scales linearly as $O(u T \\varepsilon_N) + O(u T \\log N / N)$ where $u$ is the recovery cost constant. In physical robotics, mixing $\\pi_i = \\beta_i \\pi^* + (1 - \\beta_i)\\hat{\\pi}_i$ with decaying $\\beta_i$ keeps early hardware rollouts safe while gradually exposing the student to realistic edge states.",
      formula:
        "\\mathcal{D}_{i+1} = \\mathcal{D}_i \\cup \\{(s, \\pi^*(s)) : s \\sim d_{\\pi_i}\\}, \\qquad J(\\hat{\\pi}) \\le J(\\pi^*) + u\\,T\\,\\varepsilon_N + O(1)",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Modern Physical AI Policy Stack: Chunked Flows, Interventions & RL",
      category: "systems",
      markdown:
        "State-of-the-art generalist robot policies layer all three mechanisms from this lab into one pipeline [@chi2023diffusion; @lipman2023; @recap2025]. Pretraining combines multimodal flow-matching or diffusion heads with **action chunking** (predicting $H$ future actions at once to prevent Markovian mode-switching hesitation and amortize inference latency). Selective human interventions (DAgger-style takeovers) patch contact-rich covariate shift, and KL-anchored post-training RL (RECAP or GRPO) improves speed and recovery beyond demonstrator quality without catastrophic forgetting.",
      formula:
        "\\text{Pretrain (Chunked CFM/Diffusion)} \\;\\longrightarrow\\; \\text{Online Corrections (DAgger)} \\;\\longrightarrow\\; \\text{Post-Train RL (RECAP / GRPO)}",
      citations: ["chi2023diffusion", "lipman2023", "recap2025"]
    },
    {
      id: "dd-step-1-bc-compounding-error",
      slideId: "bc-compounding-error",
      title: "Closed-Form RBF Ridge Regression & Off-Manifold Extrapolation Decay",
      category: "architecture",
      markdown:
        "This lab's corridor policy fits $\\hat{\\pi}(s) = W^\\top \\phi(s)$ with localized Gaussian radial basis features $\\phi_j(s) = \\exp(-\\|s - c_j\\|^2 / (2\\ell^2))$ and L2 Ridge penalty $\\lambda \\|W\\|_F^2$ [@ross2011dagger]. Solving the normal equations $W^* = (\\Phi^\\top\\Phi + \\lambda I)^{-1}\\Phi^\\top Y$ in closed form eliminates stochastic SGD noise as a confounder. Furthermore, because Gaussian basis activations decay toward zero far from training centers $c_j$, steering naturally collapses off-manifold, cleanly illustrating why covariate shift destroys even exact empirical risk minimizers.",
      formula:
        "\\phi_j(s) = \\exp\\!\\left(-\\frac{\\|s - c_j\\|_2^2}{2\\ell^2}\\right), \\qquad W^* = (\\Phi^\\top \\Phi + \\lambda I)^{-1} \\Phi^\\top Y",
      citations: ["ross2011dagger"]
    },
    {
      id: "dd-step-2-dagger-aggregation",
      slideId: "dagger-aggregation",
      title: "Non-Stationary Support Expansion & Selective Human Takeovers",
      category: "systems",
      markdown:
        "Because each DAgger iteration appends states visited by the updated policy $\\hat{\\pi}_i$ rather than the initial BC policy, the dataset distribution is non-i.i.d. and expands outward across the reachable state tube over `3` to `4` rounds before stabilizing [@ross2011dagger]. Querying a human for every single timestep creates severe annotation fatigue and inconsistent teleoperation lag; production robot learning therefore uses **human-gated or uncertainty-triggered interventions** (labeling only high-risk off-manifold segments) to achieve $O(\\varepsilon T)$ reliability at a fraction of the labeling cost.",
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
        "A Continuous Normalizing Flow evolves $\\mathbf{x}(t) \\in \\mathbb{R}^D$ under ODE $\\dot{\\mathbf{x}} = f_\\theta(\\mathbf{x}, t)$ while tracking log-density via Liouville's continuity equation $\\frac{d}{dt}\\ln p(\\mathbf{x}(t)) = -\\mathrm{Tr}(\\partial f_\\theta / \\partial \\mathbf{x})$ [@chen2018neuralode]. Computing every diagonal entry of the $D \\times D$ Jacobian exactly requires $D$ separate vector-Jacobian or Jacobian-vector products at every ODE substep, and backpropagating through the adaptive ODE solver (either via memory-heavy checkpointing or numerically drifting reverse adjoints) makes exact MLE scale as $O(D \\cdot N_{\\mathrm{steps}})$.",
      formula:
        "\\ln p(\\mathbf{x}_1) = \\ln p(\\mathbf{x}_0) - \\int_0^1 \\mathrm{Tr}\\!\\left(\\frac{\\partial f_\\theta(\\mathbf{x}_t, t)}{\\partial \\mathbf{x}_t}\\right) dt",
      citations: ["chen2018neuralode"]
    },
    {
      id: "dd-bridge-imitation-to-flows-b",
      slideId: "bridge-imitation-to-flows-b",
      title: "Conditional Flow Matching Equivalence & MeanFlow 1-NFE Identity",
      category: "architecture",
      markdown:
        "Conditional Flow Matching proves via conditional expectation orthogonality that regressing $v_\\theta(x_t, t)$ directly onto simple straight-line conditional paths $x_t = (1-t)x_0 + t x_1$ has the exact same parameter gradient as matching the intractable marginal velocity field, with zero ODE solves or trace estimators during training [@lipman2023]. **MeanFlow** [@meanflow2025] generalizes this to interval-averaged velocity $u(x_t, r, t)$ via the differential identity $u = v - (t - r)\\frac{d}{dt}u$, enabling single-step (`1-NFE`) robot action generation at high control frequencies.",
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
        "Modern generalist robot policies predict action chunks spanning $H = 16$ to $50$ future steps across $7$ to $14$ joints ($D \\approx 112$ to $700$) [@chi2023diffusion; @lipman2023]. Even at $D = 64$ and $N_{\\mathrm{steps}} = 25$, an exact CNF costs $25(1 + 128)/3 \\approx 1075\\times$ more FLOPs per optimization step than simulation-free CFM. Hutchinson's 1-probe estimator reduces the $D$ factor to $O(1)$ yet still pays $O(N_{\\mathrm{steps}})$ ODE backprop overhead and suffers high trace variance when the Jacobian has large off-diagonal entries, explaining why modern VLA action experts universally adopt simulation-free flow matching.",
      formula:
        "\\frac{\\mathrm{FLOP}_{\\mathrm{Exact\\,CNF}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} = \\frac{N_{\\mathrm{steps}}(1 + 2D)}{3}, \\qquad \\frac{\\mathrm{FLOP}_{\\mathrm{Hutch}}}{\\mathrm{FLOP}_{\\mathrm{CFM}}} = N_{\\mathrm{steps}}",
      citations: ["chi2023diffusion", "lipman2023"]
    },
    {
      id: "dd-bridge-flows-to-rl-a",
      slideId: "bridge-flows-to-rl-a",
      title: "RECAP Advantage-Gated Flow Matching & Multimodal Preservation",
      category: "architecture",
      markdown:
        "In advantage-conditioned or advantage-gated RL (**RECAP**), a learned value function estimates rollout advantage $A(\\tau) = R(\\tau) - V(s_0)$ [@recap2025; @sutton2018rl]. Conditioning or filtering conditional flow-matching updates on $A(\\tau) \\ge \\tau$ concentrates probability mass onto optimal trajectories without needing exact flow likelihoods or unstable backprop through ODE steps. Because CFM matches a full conditional distribution over surviving high-advantage demos, equally good upper and lower obstacle corridors remain intact instead of collapsing into one mode.",
      formula:
        "\\mathcal{L}_{\\mathrm{RECAP}}(\\theta) = \\mathbb{E}_{(s, \\tau) \\sim \\mathcal{D}}\\!\\left[\\mathbb{I}\\big(A(\\tau) \\ge \\tau\\big)\\,\\big\\|v_\\theta(x_t, t \\mid s) - (x_1 - x_0)\\big\\|_2^2\\right]",
      citations: ["recap2025", "sutton2018rl"]
    },
    {
      id: "dd-bridge-flows-to-rl-b",
      slideId: "bridge-flows-to-rl-b",
      title: "Group-Relative Advantage Normalization, Variance & PPO Trust Regions",
      category: "theory",
      markdown:
        "GRPO removes the neural value critic by drawing $G$ independent rollouts from the exact same initial state and standardizing returns within the group: $\\hat{A}_i = (R_i - \\mu_G) / (\\sigma_G + \\delta)$ [@shao2024]. Combining this critic-free baseline with PPO's clipped importance ratio $r_i = \\pi_\\theta / \\pi_{\\mathrm{old}}$ [@schulman2017ppo] bounds per-step policy updates inside $[1 - \\varepsilon, 1 + \\varepsilon]$ while a KL penalty anchors $\\pi_\\theta$ near $\\pi_{\\mathrm{ref}}$. Note the edge-case pathology: if all $G$ rollouts achieve identical rewards (e.g., all crash on a hard task), $\\hat{A}_i \\equiv 0$ produces zero reward gradient.",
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
        "Both $\\tau$ (RECAP) and $\\varepsilon$ (GRPO) govern the sample-efficiency versus stability tradeoff in post-training robot RL [@recap2025; @shao2024; @schulman2017ppo]. Setting $\\tau$ too high discards most experience (starving gradient signal and raising variance), whereas $\\tau < 0$ admits crashing trajectories directly into supervised flow updates. Likewise, overly wide $\\varepsilon$ lets high-ratio outlier rollouts yank $\\pi_\\theta$ off the safe manifold and induce reward hacking, while tiny $\\varepsilon$ throttles convergence; combining tight clipping with KL regularization $\\beta D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})$ stabilizes multimodal fine-tuning.",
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
