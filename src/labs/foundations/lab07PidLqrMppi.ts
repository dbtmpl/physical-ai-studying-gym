import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type Lab07Comparison,
  type Vec2,
  buildCartPoleSystem,
  clampVal,
  matVec,
  runLab07Comparison,
  solveDare4x4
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
  arena: boolean;
  margin: boolean;
  poles: boolean;
}

export interface Lab07Sim {
  startX: number;
  startY: number;
  goalX: number;
  goalY: number;
  obsX: number;
  obsY: number;
  animTime: number;
  cartState: [number, number, number, number];
  cartRing: [number, number, number, number][];
  cartTrace: { t: number; theta: number; x: number }[];
  comp: Lab07Comparison;
  lastKey: string;
  activeLayers: LayerFlags;
}

const DOM_X_MIN = -1.2;
const DOM_X_MAX = 1.2;
const DOM_Y_MIN = -0.82;
const DOM_Y_MAX = 0.82;

function getComp(sim: Lab07Sim, params: LabParams): Lab07Comparison {
  const obsR = Number(params.obsR ?? 0.24);
  const kp = Number(params.kp ?? 8.5);
  const ki = Number(params.ki ?? 0.9);
  const kd = Number(params.kd ?? 4.2);
  const tauMs = Number(params.tauMs ?? 40);
  const uMax = Number(params.uMax ?? 6.0);
  const lqrQ = Number(params.lqrQ ?? 8.0);
  const lqrR = Number(params.lqrR ?? 0.25);
  const mppiLambda = Number(params.mppiLambda ?? 1.1);

  const key = [
    sim.startX.toFixed(3),
    sim.startY.toFixed(3),
    sim.goalX.toFixed(3),
    sim.goalY.toFixed(3),
    sim.obsX.toFixed(3),
    sim.obsY.toFixed(3),
    obsR.toFixed(3),
    kp.toFixed(2),
    ki.toFixed(2),
    kd.toFixed(2),
    tauMs.toFixed(0),
    uMax.toFixed(2),
    lqrQ.toFixed(2),
    lqrR.toFixed(3),
    mppiLambda.toFixed(2)
  ].join("|");

  if (key !== sim.lastKey) {
    sim.comp = runLab07Comparison({
      start: { x: sim.startX, y: sim.startY },
      goal: { x: sim.goalX, y: sim.goalY },
      obs: { x: sim.obsX, y: sim.obsY },
      obsR,
      kp,
      ki,
      kd,
      tauMs,
      uMax,
      lqrQ,
      lqrR,
      mppiLambda
    });
    sim.lastKey = key;
  }
  return sim.comp;
}

interface LayoutBoxes {
  mainPanel: { x: number; y: number; w: number; h: number };
  marginPanel: { x: number; y: number; w: number; h: number };
  darePanel: { x: number; y: number; w: number; h: number };
  mapX0: number;
  mapY0: number;
  mapW: number;
  mapH: number;
  scale: number;
}

function getLayerFlags(state: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }): LayerFlags {
  return {
    arena: hasLayer(state, "arena"),
    margin: hasLayer(state, "margin"),
    poles: hasLayer(state, "poles")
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
  const hasRight = layers.margin || layers.poles;
  const bothRight = layers.margin && layers.poles;
  const stackRight = hasRight && (safe.w < 580 || safe.w < safe.h * 0.95);

  let mainPanel = { x: x0, y: y0, w, h };
  let marginPanel = { x: x0, y: y0, w, h };
  let darePanel = { x: x0, y: y0, w, h };

  if (hasRight && stackRight) {
    const isShort = safe.h < 450;
    const topFrac = isShort ? (bothRight ? 0.52 : 0.58) : 0.54;
    const topH = Math.max(96, Math.round((h - gap) * topFrac));
    const remH = Math.max(68, h - topH - gap);
    mainPanel = { x: x0, y: y0, w, h: topH };
    const botY = y0 + topH + gap;
    if (bothRight && isShort && safe.w >= 300) {
      // Side-by-side compact gauges under main arena so vertical height stays within safe.h < 450
      const halfW = Math.floor((w - gap) * 0.5);
      marginPanel = { x: x0, y: botY, w: halfW, h: remH };
      darePanel = { x: x0 + halfW + gap, y: botY, w: w - halfW - gap, h: remH };
    } else if (bothRight) {
      const mH = Math.max(58, Math.round((remH - gap) * 0.5));
      marginPanel = { x: x0, y: botY, w, h: mH };
      darePanel = { x: x0, y: botY + mH + gap, w, h: Math.max(58, remH - mH - gap) };
    } else {
      marginPanel = { x: x0, y: botY, w, h: remH };
      darePanel = { x: x0, y: botY, w, h: remH };
    }
  } else if (hasRight) {
    const rightW = clamp(w * 0.35, 190, 300);
    const leftW = Math.max(160, w - rightW - gap);
    const topRightH = bothRight ? Math.max(95, (h - gap) * 0.5) : h;
    const botRightH = bothRight ? Math.max(95, h - gap - topRightH) : h;
    mainPanel = { x: x0, y: y0, w: leftW, h };
    marginPanel = { x: x0 + leftW + gap, y: y0, w: rightW, h: topRightH };
    darePanel = bothRight
      ? { x: x0 + leftW + gap, y: y0 + topRightH + gap, w: rightW, h: botRightH }
      : { x: x0 + leftW + gap, y: y0, w: rightW, h };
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
    marginPanel,
    darePanel,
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
    x: clamp((px - lay.mapX0) / lay.scale + DOM_X_MIN, DOM_X_MIN + 0.08, DOM_X_MAX - 0.08),
    y: clamp(DOM_Y_MAX - (py - lay.mapY0) / lay.scale, DOM_Y_MIN + 0.08, DOM_Y_MAX - 0.08)
  };
}

const Lab07Inspector: React.FC<LabInspectorProps<Lab07Sim>> = ({ sim, params }) => {
  const comp = getComp(sim, params);
  const isCartPole = String(params.plantMode ?? "thruster2d") === "cartpole";
  const activeDare = isCartPole ? comp.cartPoleDare : comp.dare;
  const uMax = Number(params.uMax ?? 6.0);
  const svgW = 264;
  const svgH = 92;
  const padL = 26;
  const padR = 8;
  const padT = 14;
  const padB = 18;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const EFFORT_Y_MAX = 12.6;
  const toPath = (arr: number[]) =>
    arr
      .filter((_, i) => i % 2 === 0)
      .map((u, idx, sub) => {
        const px = padL + (idx / Math.max(1, sub.length - 1)) * plotW;
        const py = padT + (1 - clamp(u / EFFORT_Y_MAX, 0, 1)) * plotH;
        return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");

  const uMaxY = padT + (1 - clamp(uMax / EFFORT_Y_MAX, 0, 1)) * plotH;
  const marginRatio = clamp(
    comp.pidMargin.delayPhaseRad / Math.max(1e-3, comp.pidMargin.phiMRad),
    0,
    1.5
  );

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
        h("span", null, "Actuator Effort ||u(t)|| vs u_max"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
          `u_max=${uMax.toFixed(1)}`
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
        h("line", {
          x1: padL,
          y1: uMaxY,
          x2: padL + plotW,
          y2: uMaxY,
          stroke: PALETTE.red,
          strokeWidth: 1,
          strokeDasharray: "4 3"
        }),
        h(
          "text",
          { x: padL - 3, y: padT + 7, textAnchor: "end", fontSize: 8, fill: PALETTE.mute },
          EFFORT_Y_MAX.toFixed(1)
        ),
        h(
          "text",
          {
            x: padL + plotW - 3,
            y: Math.max(padT + 9, uMaxY - 3),
            textAnchor: "end",
            fontSize: 8,
            fill: PALETTE.red
          },
          `u_max=${uMax.toFixed(0)}`
        ),
        h(
          "text",
          { x: padL - 3, y: padT + plotH, textAnchor: "end", fontSize: 8, fill: PALETTE.mute },
          "0"
        ),
        h("path", { d: toPath(comp.pid.uHist), fill: "none", stroke: PALETTE.orange, strokeWidth: 1.7 }),
        h("path", { d: toPath(comp.lqr.uHist), fill: "none", stroke: PALETTE.blue, strokeWidth: 1.7 }),
        h("path", { d: toPath(comp.mppi.uHist), fill: "none", stroke: PALETTE.green, strokeWidth: 1.9 }),
        h(
          "text",
          { x: padL + plotW * 0.5, y: svgH - 4, textAnchor: "middle", fontSize: 8.5, fill: PALETTE.mute },
          "3.6s RK4 Horizon · Orange=PID · Blue=LQR · Green=MPPI"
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
        h("span", null, "PID Delay Phase Budget (ω_c τ_d / φ_m)"),
        h(
          "span",
          {
            style: {
              fontFamily: "ui-monospace, monospace",
              color: comp.pidMargin.unstable ? PALETTE.red : PALETTE.green
            }
          },
          `${(marginRatio * 100).toFixed(0)}% ${comp.pidMargin.unstable ? "UNSTABLE" : "OK"}`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} 28`, width: "100%", style: { display: "block" } },
        h("rect", { x: 0, y: 4, width: svgW, height: 8, rx: 4, fill: PALETTE.soft }),
        h("rect", {
          x: 0,
          y: 4,
          width: clamp(marginRatio / 1.5, 0, 1) * svgW,
          height: 8,
          rx: 4,
          fill: comp.pidMargin.unstable ? PALETTE.red : marginRatio > 0.75 ? PALETTE.amber : PALETTE.green
        }),
        h("line", {
          x1: (1 / 1.5) * svgW,
          y1: 1,
          x2: (1 / 1.5) * svgW,
          y2: 15,
          stroke: PALETTE.ink,
          strokeWidth: 1.5
        }),
        h(
          "text",
          { x: (1 / 1.5) * svgW, y: 24, textAnchor: "middle", fontSize: 8.5, fill: PALETTE.sub },
          `ω_c τ_d = φ_m (${comp.pidMargin.tauCritMs.toFixed(0)} ms)`
        )
      ),
      h(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6,
            marginTop: 6,
            fontSize: 10,
            fontFamily: "ui-monospace, monospace",
            color: PALETTE.sub
          }
        },
        h("span", null, `DARE res: ${activeDare.residual.toExponential(1)}`),
        h("span", { style: { textAlign: "right" } }, `max|λ|: ${activeDare.maxEigMag.toFixed(4)}`),
        h("span", null, `${isCartPole ? "K_x" : "K_pos"}: ${activeDare.K[0][0].toFixed(2)}`),
        h("span", { style: { textAlign: "right" } }, `${isCartPole ? "K_θ" : "K_vel"}: ${activeDare.K[0][2].toFixed(2)}`)
      )
    )
  );
};

function buildLab07Handles(
  safe: SafeRect,
  state: LabRenderState<Lab07Sim>
): DragHandle[] {
  const layers = getLayerFlags(state);
  state.sim.activeLayers = layers;
  const lay = computeLayout(safe, layers);
  const plantMode = String(state.params.plantMode ?? "thruster2d");

  if (plantMode === "cartpole") {
    const isCompact = lay.mainPanel.h < 148 || lay.mainPanel.w < 460;
    const hdrH = lay.mainPanel.h < 148 ? 22 : lay.mainPanel.w < 460 ? 30 : 36;
    const pad = isCompact ? 8 : 12;
    const innerY = lay.mainPanel.y + hdrH;
    const innerH = Math.max(20, lay.mainPanel.h - hdrH - pad);
    const innerW = Math.max(20, lay.mainPanel.w - pad * 2);
    const cx = lay.mainPanel.x + pad + innerW * 0.5;
    const trackY = innerY + innerH * 0.5 + innerH * 0.22;
    const trackW = innerW * 0.8;
    const cartPxX = cx + clamp(state.sim.cartState[0], -1.0, 1.0) * (trackW * 0.42);
    const refPxX = cx + clamp(state.sim.goalX * 0.6, -0.7, 0.7) * (trackW * 0.42);
    return [
      { id: "start", x: cartPxX, y: trackY - 2, radius: 9, label: "Start x₀" },
      { id: "goal", x: refPxX, y: trackY - 2, radius: 9, label: "Goal g" }
    ];
  }

  const sPt = domToPx(lay, state.sim.startX, state.sim.startY);
  const oPt = domToPx(lay, state.sim.obsX, state.sim.obsY);
  const gPt = domToPx(lay, state.sim.goalX, state.sim.goalY);

  const stage = String(state.canvasStage ?? "");
  const showObs =
    state.mode !== "guided" || stage === "mppi-all" || (layers.margin && layers.poles);

  const out: DragHandle[] = [
    { id: "start", x: sPt.x, y: sPt.y, radius: 9, label: "Start x₀" }
  ];
  if (showObs) {
    out.push({ id: "obs", x: oPt.x, y: oPt.y, radius: 9, label: "Obstacle" });
  }
  out.push({ id: "goal", x: gPt.x, y: gPt.y, radius: 9, label: "Goal g" });
  return out;
}

export const lab07PidLqrMppi: LabDefinition<Lab07Sim> = {
  slug: "pid-lqr-mpc-mppi",
  code: "0.7",
  pillarId: "foundations",
  title: "Classical Control & Sampling MPC: PID, DARE LQR & MPPI",
  shortTitle: "PID, LQR & MPPI",
  subtitle:
    "Anti-windup PID delay instability (ωcτ ≥ φm), exact 4×4 Discrete Algebraic Riccati LQR, and 64-trajectory softmax MPPI obstacle avoidance under RK4 dynamics.",
  tags: ["Robotics", "Foundational"],
  previewKind: "traject",
  controlsSummary: "Drag Start x₀, Obstacle & Goal · Tune PID gains, delay τd, u_max, LQR & MPPI λ",
  landmarkPapers: ["williams2017mppi", "lynch2017", "siciliano2009", "hairer2006"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-setup",
      kicker: "Control Theory",
      title: "Steering a Frictionless Thruster Under Force Limits",
      body: "Imagine guiding a hovering hockey puck (or spacecraft) across frictionless ice from Start `x₀` to Goal `g` using thrusters capped at max force `u_max`. Tracking error `e = g − x` measures how far the puck sits from Goal. Over this lab we progress from single-axis PID feedback and sensor-delay oscillation limits to optimal multi-axis balance and receding-horizon obstacle detours.",
      callout: "Orange traces the puck's live motion from Start x₀ toward Goal g under physical inertia and force ceiling u_max.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 12.0,
        ki: 1.8,
        kd: 2.2,
        tauMs: 20,
        uMax: 6.0,
        obsR: 0.25,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 0.9
      },
      visibleLayers: ["arena"],
      canvasStage: "pid-arena",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-pid-levers",
      kicker: "Feedback & Saturation",
      title: "Present, Past, and Future Error: P, I, D & Windup",
      body: "A classical **PID** controller sums three forces from error `e = g − x`: **Proportional** (`Kp · e`, spring pull on present error), **Integral** (`Ki · ∫e dt`, trims steady offset from past error), and **Derivative** (`Kd · de/dt`, velocity brake on future overshoot). Natural frequency `ω_n = √Kp` sets speed while damping ratio `ζ = Kd / (2√Kp)` controls bounce. When thrusters clip at `u_max = 4.0`, **back-calculation anti-windup** drains excess integral charge so the puck does not overshoot.",
      callout: "Lower u_max clips thrust (check the top saturation badge) while low Kd lowers ζ and makes the puck swing past Goal.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 14.0,
        ki: 2.0,
        kd: 1.6,
        tauMs: 20,
        uMax: 4.0,
        obsR: 0.25,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 0.9
      },
      visibleLayers: ["arena"],
      canvasStage: "pid-arena",
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-delay",
      kicker: "Feedback Latency",
      title: "Why Sensor and Compute Lag Makes Good Loops Oscillate",
      body: "Even a well-tuned PID loop breaks if measurements arrive late by delay `τ_d` ms, like pushing a playground swing half a cycle (`180°`) late so a brake becomes a push. **Crossover frequency `ω_c`** (rad/s) is the speed where corrective pushes match puck motion; **phase margin `φ_m`** (green arc on the right gauge) is your safety cushion above the `-180°` wall. Delay steals `ω_c · τ_d` radians (converted to degrees on the gauge), pushing the needle left toward `-180°` until oscillations grow at `τ_crit`.",
      callout: "The right gauge marks -180° (left instability wall) and 0° (right); crossing past -180° turns feedback destabilizing.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 18.0,
        ki: 2.4,
        kd: 3.4,
        tauMs: 175,
        uMax: 8.0,
        obsR: 0.22,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.1
      },
      visibleLayers: ["arena", "margin"],
      canvasStage: "delay-margin",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.56, ny: 0.50 }
    },
    {
      id: "intro-4-control-map",
      kicker: "Planning Ahead",
      title: "When Straight-Line Feedback Hits Real Obstacles",
      body: "Now place a circular red Obstacle between Start and Goal. Pure reactive controllers (orange PID and blue optimal linear feedback) only look at error toward Goal, so they drive straight into the hazard. In Steps 3 and 4, we move from single-axis PID to coupled multi-axis balancing and then to **Model Predictive Control (`MPC`)**, which optimizes a finite horizon of future moves and executes the first safe step around obstacles.",
      callout: "Orange and blue aim straight through the red obstacle, while green receding-horizon planning bends smoothly around it.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 8.5,
        ki: 0.9,
        kd: 4.2,
        tauMs: 30,
        uMax: 6.0,
        obsR: 0.25,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 0.9
      },
      visibleLayers: ["arena"],
      canvasStage: "mppi-all",
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    plantMode: "thruster2d",
    kp: 8.5,
    ki: 0.9,
    kd: 4.2,
    tauMs: 40,
    uMax: 6.0,
    obsR: 0.24,
    lqrQ: 8.0,
    lqrR: 0.25,
    mppiLambda: 1.1
  },
  controls: [
    {
      kind: "segment",
      key: "plantMode",
      label: "Dynamics View",
      options: [
        { value: "thruster2d", label: "2D Thruster" },
        { value: "cartpole", label: "Cart-Pole DARE" }
      ]
    },
    {
      kind: "slider",
      key: "tauMs",
      label: "Feedback Delay τd",
      min: 0,
      max: 240,
      step: 5,
      unit: "ms"
    },
    {
      kind: "slider",
      key: "uMax",
      label: "Actuator Limit u_max",
      min: 2.0,
      max: 12.0,
      step: 0.5
    },
    {
      kind: "slider",
      key: "kp",
      label: "PID Proportional Kp",
      min: 2.0,
      max: 24.0,
      step: 0.5,
      visibleWhen: (p) => String(p.plantMode ?? "thruster2d") === "thruster2d"
    },
    {
      kind: "slider",
      key: "ki",
      label: "PID Integral Ki",
      min: 0.0,
      max: 6.0,
      step: 0.2,
      visibleWhen: (p) => String(p.plantMode ?? "thruster2d") === "thruster2d"
    },
    {
      kind: "slider",
      key: "kd",
      label: "PID Derivative Kd",
      min: 0.5,
      max: 10.0,
      step: 0.2,
      visibleWhen: (p) => String(p.plantMode ?? "thruster2d") === "thruster2d"
    },
    {
      kind: "slider",
      key: "lqrQ",
      label: "LQR State Weight Q",
      min: 1.0,
      max: 25.0,
      step: 0.5
    },
    {
      kind: "slider",
      key: "mppiLambda",
      label: "MPPI Temp λ",
      min: 0.2,
      max: 4.0,
      step: 0.1,
      visibleWhen: (p) => String(p.plantMode ?? "thruster2d") === "thruster2d"
    }
  ],
  presets: [
    {
      id: "obstacle-detour",
      label: "MPPI Obstacle Avoidance",
      description: "Linear PID/LQR collide with the obstacle; 64-rollout MPPI detours cleanly.",
      params: {
        plantMode: "thruster2d",
        kp: 8.5,
        ki: 0.9,
        kd: 4.2,
        tauMs: 30,
        uMax: 6.0,
        obsR: 0.25,
        lqrQ: 8.0,
        mppiLambda: 0.9
      }
    },
    {
      id: "delay-instability",
      label: "Delay Margin Violation (ωcτ ≥ φm)",
      description: "High Kp + 190 ms ring-buffer delay breaches phase margin and triggers oscillation.",
      params: {
        plantMode: "thruster2d",
        kp: 18.0,
        ki: 2.4,
        kd: 3.4,
        tauMs: 190,
        uMax: 8.0,
        obsR: 0.22,
        lqrQ: 6.0,
        mppiLambda: 1.4
      }
    },
    {
      id: "cartpole-dare",
      label: "Cart-Pole 4×4 DARE Balance",
      description: "Exact discrete Riccati stabilization of unstable upright pendulum poles inside |λ| < 1.",
      params: {
        plantMode: "cartpole",
        kp: 10.0,
        ki: 0.5,
        kd: 4.8,
        tauMs: 20,
        uMax: 10.0,
        lqrQ: 12.0,
        mppiLambda: 1.0
      }
    }
  ],
  steps: [
    {
      id: "pid-damping-antiwindup",
      title: "2D Thruster PID & Actuator Saturation",
      body: "On the 2D arena, test both levers of physical PID tuning together. Proportional gain `Kp` pulls toward Goal (`ω_n = √Kp`), Integral gain `Ki` trims lingering steady offset (`∫e dt`), and Derivative gain `Kd` damps velocity bounce (`ζ = Kd / (2√Kp)`, where `ζ ≈ 0.7` settles crisply). Lower **Actuator Limit `u_max ≤ 4.0`** to watch thrusters clip against the red dashed ceiling in the Live Inspector (where back-calculation anti-windup subtracts `k_aw(u_sat − u_raw)` so `Ki` does not wind up), AND raise `Kd` so `ζ ≥ 0.65`. Drag `Start x₀` or `Goal g` to force longer slews that saturate harder.",
      tryPrompt: "Lower u_max ≤ 4.0 to observe clipping AND raise Kd (or tune Kp/Ki) so damping ζ ≥ 0.65.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 14.0,
        ki: 2.2,
        kd: 1.8,
        tauMs: 20,
        uMax: 8.0,
        obsR: 0.24,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.1
      },
      visibleControls: ["uMax", "kd", "kp", "ki"],
      visibleLayers: ["arena"],
      canvasStage: "pid-arena",
      focusHandles: ["start", "goal"],
      hudIndices: [0, 1],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      showInspectorInGuided: true,
      goal: {
        prompt: "Reduce Actuator Limit u_max ≤ 4.0 to trigger clamping AND tune Kd/Kp so damping ratio ζ ≥ 0.65.",
        check: (sim, params) => {
          const uMax = Number(params.uMax ?? 8.0);
          const comp = getComp(sim, params);
          return uMax <= 4.0 && comp.pidMargin.zeta >= 0.65;
        },
        progressText: (sim, params) => {
          const c = getComp(sim, params);
          return `u_max=${Number(params.uMax ?? 8).toFixed(1)} · ζ=${c.pidMargin.zeta.toFixed(2)} · sat=${c.pid.saturatedSteps} steps`;
        }
      },
      takeaway: "Derivative gain Kd sets damping ratio ζ while back-calculation anti-windup stops integral overshoot during u_max saturation.",
      whyExplanation:
        "Testing both u_max clamping and derivative damping together revealed the two physical limits every real controller obeys: bleed down the integral backlog whenever thrusters clip, and match velocity braking Kd to spring stiffness Kp so ζ reaches ~0.7 without ringing.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Damping Ratio & Anti-Windup",
        formula: "\\omega_n = \\sqrt{K_p}, \\qquad \\zeta = \\frac{K_d}{2\\sqrt{K_p}}, \\qquad \\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})",
        note: "Feeding back $u_{\\mathrm{sat}} - u_{\\mathrm{raw}}$ prevents the integrator from winding up during prolonged slews [@siciliano2009].",
        citations: ["siciliano2009"]
      }
    },
    {
      id: "delay-phase-margin",
      title: "Feedback Delay Instability: ωc τd ≥ φm",
      body: "Step 1 tuned PID assuming zero measurement lag. Now inspect the right semicircular **Phase Margin gauge**, spanning from `-180°` (left instability wall) to `0°` (right). Real sensors and neural estimators introduce delay `τ_d` (ms). At crossover frequency `ω_c` (rad/s), un-delayed phase margin `φ_m` (green arc) is your angle cushion before feedback flips `180°` out of phase. Delay steals `ω_c · τ_d` radians (`ω_c · τ_d · 180/π` degrees on the gauge); raise **Feedback Delay `τ_d`** past `τ_crit` until the needle crosses `-180°` and oscillation grows.",
      tryPrompt: "Increase Feedback Delay τd past τ_crit in the right gauge to push PID past -180° into oscillation.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 18.0,
        ki: 2.2,
        kd: 3.4,
        tauMs: 30,
        uMax: 8.0,
        obsR: 0.24,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.1
      },
      visibleControls: ["tauMs", "kp"],
      visibleLayers: ["arena", "margin"],
      canvasStage: "delay-margin",
      focusHandles: [],
      hudIndices: [0, 1],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Push Feedback Delay τd past τ_crit so ωc τd ≥ φm and PID becomes unstable.",
        check: (sim, params) => getComp(sim, params).pidMargin.unstable,
        progressText: (sim, params) => {
          const m = getComp(sim, params).pidMargin;
          return `τd=${Number(params.tauMs ?? 30)} ms / τ_crit=${m.tauCritMs.toFixed(0)} ms · Margin=${m.effMarginDeg.toFixed(1)}°`;
        }
      },
      microCheck: {
        question:
          "At crossover frequency ωc with un-delayed phase margin φm (radians), what feedback delay τd drives the closed loop unstable?",
        options: [
          "ωc τd ≥ φm (the delay consumes the entire phase margin to -180°)",
          "ωc τd ≥ π + φm (the delay adds a full half-cycle beyond -180°)",
          "τd ≥ ζ / ωn regardless of crossover frequency ωc",
          "Any τd > 0 ms immediately causes unbounded blowup regardless of φm"
        ],
        correctIndex: 0,
        hint: "Phase margin φm already measures the angular buffer above -180° at |L(jωc)| = 1.",
        explanation:
          "Phase margin φm is already the distance above -180° at |L(jωc)| = 1, so subtracting ωc τd radians (or ωc τd · 180/π degrees) hits the -180° Nyquist wall as soon as ωc τd = φm."
      },
      takeaway: "Pure feedback delay τd subtracts ωc τd radians of phase margin, destabilizing control as soon as ωc τd ≥ φm.",
      whyExplanation:
        "Adding milliseconds of sensor or compute delay drained the green phase margin wedge until the gauge needle crossed -180°, causing corrective pushes to arrive late and amplify oscillations. Stiff high-ω_c loops therefore tolerate much smaller τ_crit.",
      camera: { scale: 1.08, nx: 0.62, ny: 0.48 },
      formalization: {
        label: "Formalize: Delay Phase Budget",
        formula: "\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d, \\qquad \\tau_{\\mathrm{crit}} = \\frac{\\varphi_m}{\\omega_c}",
        note: "An $N_d = \\lfloor \\tau_d / \\Delta t \\rfloor$ ring-buffer delay erodes phase margin linearly at gain crossover [@lynch2017; @hairer2006].",
        citations: ["lynch2017", "hairer2006"]
      }
    },
    {
      id: "exact-dare-lqr",
      title: "4×4 DARE LQR & Schur Unit-Disk Poles",
      bridgePages: [
        {
          id: "bridge-pid-to-lqr",
          kicker: "Concept Bridge",
          title: "From Single-Axis PID to Multi-Axis DARE LQR Balance",
          body: "Steps 1 and 2 tuned a single PID loop where position and velocity errors act along one axis. Balancing an upright pole on a sliding cart couples four states together (`x`, `ẋ`, `θ`, `θ̇`): accelerating the cart right tips the pole left. **LQR (Linear Quadratic Regulator)** solves the **Discrete Algebraic Riccati Equation (`DARE`)** to minimize state-error cost `Q` plus effort cost `R` (held fixed at `0.25` here), yielding the optimal feedback matrix `K` (`u = −Kx`) down to equation balance residual `res < 10⁻¹¹`. On the right unit circle, each purple **Schur pole `λ`** is a per-step shrink factor: keeping all four inside `|λ| < 1` guarantees perturbations decay geometrically.",
          callout: "A green bob means the pole stays balanced while all four purple Schur poles sit strictly inside the unit disk |λ| < 1.",
          presetPatch: {
            plantMode: "cartpole",
            kp: 10.0,
            ki: 0.5,
            kd: 4.8,
            tauMs: 20,
            uMax: 10.0,
            obsR: 0.24,
            lqrQ: 12.0,
            lqrR: 0.25,
            mppiLambda: 1.0
          },
          visibleLayers: ["arena", "poles"],
          canvasStage: "dare-poles",
          focusHandles: [],
          hudIndices: [2],
          autoPlay: true,
          camera: { scale: 1.08, nx: 0.54, ny: 0.50 }
        }
      ],
      body: "Switch **Dynamics View** from `2D Thruster` to **`Cart-Pole DARE`**: the left panel becomes a side-view sliding cart balancing an upright pendulum, and the right circle plots the four closed-loop **Schur poles `λ`** inside `|λ| < 1` (`res < 10⁻¹¹`). Tune **State Weight `Q`** to pull poles closer to the origin for faster decay (with fixed `R = 0.25`), and drag **`Goal g`** to slide the green dashed cart target `x_ref` or **`Start x₀`** to tilt the initial pole angle.",
      tryPrompt: "Switch Dynamics View to Cart-Pole DARE (and tune Q or drag Goal/Start) to verify all four poles sit inside |λ| < 1.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 10.0,
        ki: 0.5,
        kd: 4.8,
        tauMs: 20,
        uMax: 10.0,
        obsR: 0.24,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.0
      },
      visibleControls: ["plantMode", "lqrQ"],
      visibleLayers: ["arena", "poles"],
      canvasStage: "dare-poles",
      focusHandles: ["start", "goal"],
      hudIndices: [2],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Switch Dynamics View to Cart-Pole DARE to balance the upright pendulum with all Schur poles |λ| < 1.",
        check: (sim, params) =>
          String(params.plantMode ?? "thruster2d") === "cartpole" &&
          getComp(sim, params).cartPoleDare.stable,
        progressText: (sim, params) => {
          const c = getComp(sim, params);
          const active = String(params.plantMode) === "cartpole" ? c.cartPoleDare : c.dare;
          return `View: ${params.plantMode} · max|λ|=${active.maxEigMag.toFixed(4)} · res=${active.residual.toExponential(1)}`;
        }
      },
      microCheck: {
        question:
          "For discrete closed-loop dynamics x_{t+1} = (A - B K) x_t, what condition on closed-loop eigenvalues guarantees stability?",
        options: [
          "All four eigenvalues lie strictly inside the unit disk: max |λi| < 1",
          "All eigenvalues have positive real part Re(λi) > 1",
          "The Riccati fixed-point residual exceeds 1.0",
          "Every eigenvalue has zero imaginary part and equals exactly 1.0"
        ],
        correctIndex: 0,
        hint: "Repeated discrete updates multiply each eigenmode by λ^t over time.",
        explanation:
          "Discrete-time modes decay geometrically only when every closed-loop eigenvalue magnitude satisfies |λi(A - BK)| < 1. Any pole with |λi| > 1 grows exponentially step after step."
      },
      takeaway: "Solving the 4×4 DARE produces optimal feedback K whose closed-loop Schur eigenvalues all lie inside |λi| < 1.",
      whyExplanation:
        "Solving the discrete Riccati equation automatically coordinated cart motion and pole tilt to pull all four eigenvalues strictly inside the unit disk, balancing the inverted pendulum without manual gain guessing. Whenever dynamics can be linearized locally, DARE provides a rigorous optimal baseline.",
      camera: { scale: 1.06, nx: 0.56, ny: 0.50 },
      formalization: {
        label: "Formalize: Discrete Algebraic Riccati Equation",
        formula:
          "P = Q + A^\\top P A - A^\\top P B (R + B^\\top P B)^{-1} B^\\top P A, \\qquad K = (R + B^\\top P B)^{-1} B^\\top P A",
        note: "Fixed-point Riccati iteration converges to residual $< 10^{-11}$, placing every closed-loop pole inside $|\\lambda_i| < 1$ [@siciliano2009].",
        citations: ["siciliano2009"]
      }
    },
    {
      id: "sampling-mppi",
      title: "64-Rollout Softmax MPPI Obstacle Detour",
      bridgePages: [
        {
          id: "bridge-lqr-to-mppi",
          kicker: "Concept Bridge",
          title: "Receding-Horizon MPC and Sampling-Based MPPI",
          body: "Step 3's DARE LQR excels near a linear equilibrium, yet real robots face **non-convex** detours where safe paths split into two separate corridors (above and below a red Obstacle). Straight-line PID and LQR crash right through it. **Model Predictive Control (`MPC`)** solves this by optimizing a sequence of future moves over a look-ahead horizon `H`, executing only the **first** move, re-measuring the true state, and re-planning every tick. **MPPI (Model Predictive Path Integral)** implements MPC without needing smooth obstacle gradients: a 4th-order Runge-Kutta (**`RK4`**) simulator rolls forward `K = 64` noisy thrust plans, scores each by goal miss plus collision penalty `S_k`, and blends winners with softmax weights `w_k ∝ exp(−(S_k − S_min)/λ)`.",
          callout: "Faint green curves in the fan carry high softmax weight w_k; faint gray curves are heavily penalized collisions.",
          presetPatch: {
            plantMode: "thruster2d",
            kp: 8.5,
            ki: 0.9,
            kd: 4.2,
            tauMs: 30,
            uMax: 6.0,
            obsR: 0.25,
            lqrQ: 8.0,
            lqrR: 0.25,
            mppiLambda: 3.2
          },
          visibleLayers: ["arena"],
          canvasStage: "mppi-all",
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: true,
          camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Notice orange PID and blue LQR both cut straight across the red Obstacle, while green MPC/MPPI starts too diffuse at high temperature `λ = 3.2` (averaging high-weight green and penalized gray rollouts nearly equally). Lower **MPPI Temp `λ ≤ 1.2`** so softmax weights lock onto the best green corridor, and drag the red **`Obstacle`** above or below the centerline to watch all `64` `RK4` rollouts flip instantly to the wider safe side.",
      tryPrompt: "Lower MPPI Temp λ ≤ 1.2 and drag the red Obstacle vertically to watch all 64 rollouts flip to the wider corridor.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 8.5,
        ki: 0.9,
        kd: 4.2,
        tauMs: 30,
        uMax: 6.0,
        obsR: 0.25,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 3.2
      },
      visibleControls: ["mppiLambda", "uMax"],
      visibleLayers: ["arena"],
      canvasStage: "mppi-all",
      focusHandles: ["obs", "goal"],
      hudIndices: [3, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Tune MPPI Temp λ ≤ 1.2 so softmax rollouts avoid the obstacle and reach Goal (final err < 0.25).",
        check: (sim, params) => {
          const c = getComp(sim, params);
          return Number(params.mppiLambda ?? 3.2) <= 1.2 && !c.mppi.collided && c.mppi.finalErr < 0.25;
        },
        progressText: (sim, params) => {
          const c = getComp(sim, params);
          return `λ=${Number(params.mppiLambda ?? 3.2).toFixed(1)} · MPPI err=${c.mppi.finalErr.toFixed(2)} · ${c.mppi.collided ? "Collision" : "Clear"}`;
        }
      },
      takeaway: "Sampling-based MPPI solves non-convex obstacle avoidance via receding-horizon softmax importance weighting without differentiable barriers.",
      whyExplanation:
        "Lowering temperature λ focused softmax weight onto the lowest-cost collision-free RK4 rollouts so the puck curved smoothly around the hazard while PID and LQR ran straight into it. Re-planning over a receding horizon every tick lets MPC/MPPI handle non-convex obstacles and hard actuator limits effortlessly.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: MPPI Free-Energy Update",
        formula:
          "w_k = \\frac{\\exp\\!\\left(-\\frac{S_k - S_{\\min}}{\\lambda}\\right)}{\\sum_{j=1}^{K}\\exp\\!\\left(-\\frac{S_j - S_{\\min}}{\\lambda}\\right)}, \\qquad \\mathbf{u}_t \\leftarrow \\operatorname{clip}_{u_{\\max}}\\!\\left(\\mathbf{u}_t + \\sum_{k=1}^{K} w_k \\,\\delta\\mathbf{u}_{k,t}\\right)",
        note: "Lower temperature $\\lambda$ concentrates weight onto the lowest-cost collision-free rollouts [@williams2017mppi].",
        citations: ["williams2017mppi"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab07-q1-antiwindup",
      title: "Purpose of PID Anti-Windup",
      question:
        "A heavy robot arm takes 2 seconds to slew to a target while its motors sit clamped at max torque u_max. What goes wrong without anti-windup?",
      options: [
        "Derivative gain Kd flips sign and pushes the arm backward toward Start",
        "The integral term keeps accumulating large error while motors cannot push harder, causing huge overshoot past Goal",
        "Phase margin φ_m increases to infinity whenever thrust saturates",
        "The Riccati matrix K resets all entries to zero"
      ],
      correctIndex: 1,
      hint: "Think about what the integral sum ∫ e(t) dt keeps storing during the long period when u_sat < u_raw.",
      explanation:
        "During actuator saturation, the motor cannot deliver extra force requested by the integrator, yet the integral keeps growing. Once the arm finally arrives at Goal, that banked-up charge keeps pushing past the target. Back-calculation anti-windup subtracts (u_sat − u_raw) to unwind it immediately.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 14.0,
        ki: 2.2,
        kd: 1.8,
        tauMs: 20,
        uMax: 3.5,
        obsR: 0.24,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.1
      },
      visibleLayers: ["arena"],
      canvasStage: "pid-arena",
      hudIndices: [0, 4]
    },
    {
      id: "lab07-q2-delay-budget",
      title: "Computing Critical Feedback Delay",
      question:
        "A PID loop has un-delayed phase margin φ_m = 0.8 rad and crossover frequency ω_c = 8 rad/s. How much pure feedback delay τ_d destroys its entire phase margin?",
      options: [
        "τ_crit = 6.4 s (multiply φ_m by ω_c)",
        "τ_crit = 10 ms (divide φ_m by 80)",
        "τ_crit = 0.10 s = 100 ms (solve ω_c τ_d = φ_m)",
        "τ_crit = 0.80 s because ω_c does not affect time delay lag"
      ],
      correctIndex: 2,
      hint: "Use the formula τ_crit = φ_m / ω_c in consistent units (radians and rad/s).",
      explanation:
        "Time delay τ_d adds phase lag ω_c τ_d radians at crossover frequency ω_c. Setting ω_c τ_crit = φ_m gives τ_crit = 0.8 / 8 = 0.10 s (100 ms). Making the loop stiffer raises ω_c, which shrinks the allowable delay budget even further.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 18.0,
        ki: 2.2,
        kd: 3.4,
        tauMs: 120,
        uMax: 8.0,
        obsR: 0.24,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.1
      },
      visibleLayers: ["arena", "margin"],
      canvasStage: "delay-margin",
      hudIndices: [0, 1]
    },
    {
      id: "lab07-q3-lqr-qr-tradeoff",
      title: "LQR State Weight Q vs Effort Weight R",
      question:
        "In DARE LQR, what happens physically when you sharply raise state-error weight Q while keeping control-effort weight R fixed?",
      options: [
        "The cart stops applying force altogether and lets the pole fall slowly",
        "All closed-loop poles move outside the unit circle |λ| > 1",
        "The controller becomes identical to 64-rollout MPPI and avoids obstacles",
        "Feedback gain K grows more aggressive, correcting errors faster with larger thrust peaks (closer to u_max)"
      ],
      correctIndex: 3,
      hint: "LQR minimizes Σ (xᵀ Q x + uᵀ R u): raising Q makes tracking error much more expensive than burning thrust.",
      explanation:
        "Increasing the ratio Q / R tells the Riccati optimizer that state deviations hurt far more than actuator effort. As a result, K grows larger, pulling closed-loop poles closer to the origin for faster recovery at the cost of stronger peak forces.",
      presetPatch: {
        plantMode: "cartpole",
        kp: 10.0,
        ki: 0.5,
        kd: 4.8,
        tauMs: 20,
        uMax: 10.0,
        obsR: 0.24,
        lqrQ: 22.0,
        lqrR: 0.25,
        mppiLambda: 1.0
      },
      visibleLayers: ["arena", "poles"],
      canvasStage: "dare-poles",
      hudIndices: [2]
    },
    {
      id: "lab07-q4-mppi-temp",
      title: "Effect of Softmax Temperature λ in MPPI",
      question:
        "Why does setting MPPI temperature λ too high (e.g., λ = 3.2) cause the thruster path to drift close to or clip the red Obstacle?",
      options: [
        "High λ flattens exp(−(S_k − S_min)/λ) weights, blending high-cost colliding rollouts nearly as strongly as safe detours",
        "High λ disables obstacle collision costs S_k completely inside the simulator",
        "High λ turns off the RK4 physics dynamics step inside MPPI",
        "High λ forces all 64 random noise samples δu_k to equal zero"
      ],
      correctIndex: 0,
      hint: "Check what happens to exp(−ΔS / λ) when λ becomes huge compared to the cost difference ΔS.",
      explanation:
        "Softmax weight depends on (S_k − S_min)/λ. When λ is very large, even big collision penalties look small after division by λ, so unsafe trajectories receive non-trivial averaging weight and pull the blended path straight back toward the hazard.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 8.5,
        ki: 0.9,
        kd: 4.2,
        tauMs: 30,
        uMax: 6.0,
        obsR: 0.25,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 3.2
      },
      visibleLayers: ["arena"],
      canvasStage: "mppi-all",
      hudIndices: [3, 4]
    },
    {
      id: "lab07-q5-linear-vs-sampling",
      title: "Choosing PID/LQR vs Sampling MPPI",
      question:
        "When is sampling-based MPPI strictly more suitable than classical PID or DARE LQR?",
      options: [
        "When regulating a perfectly linear spring with zero obstacles and no constraints",
        "When you want the lowest possible CPU cost on an 8-bit microcontroller",
        "When the task involves non-convex obstacles, discontinuous contact costs, or hard actuator clipping where straight-line feedback collides",
        "When feedback latency τ_d exceeds 10 seconds and dynamics are completely unknown"
      ],
      correctIndex: 2,
      hint: "Compare how orange PID, blue LQR, and green MPPI behave in the arena when a red obstacle blocks the centerline.",
      explanation:
        "PID and LQR compute local linear feedback laws toward Goal and shine for smooth regulation near a setpoint. MPPI excels when non-convex obstacles, hard limits u_max, or non-differentiable contact costs require evaluating parallel alternative futures and picking safe corridors.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 8.5,
        ki: 0.9,
        kd: 4.2,
        tauMs: 30,
        uMax: 6.0,
        obsR: 0.25,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 0.9
      },
      visibleLayers: ["arena", "margin", "poles"],
      canvasStage: "mppi-all",
      hudIndices: [3, 4]
    }
  ],
  diveDeeper: [
    {
      id: "dare-derivation",
      title: "Discrete Algebraic Riccati Equation & Spectral Stability",
      category: "theory",
      markdown:
        "For linear discrete dynamics $\\mathbf{x}_{t+1} = A\\mathbf{x}_t + B\\mathbf{u}_t$, Bellman optimality yields value $V(\\mathbf{x}) = \\mathbf{x}^\\top P \\mathbf{x}$ and optimal state feedback $\\mathbf{u}_t = -K\\mathbf{x}_t$. Whenever $(A,B)$ is stabilizable and $(A, Q^{1/2})$ detectable, fixed-point Riccati iteration converges to the unique stabilizing $P \\succ 0$ with all closed-loop poles strictly inside the unit disk [@siciliano2009; @lynch2017].",
      formula:
        "K = (R + B^\\top P B)^{-1} B^\\top P A, \\qquad P = Q + A^\\top P A - A^\\top P B K, \\qquad \\max_i |\\lambda_i(A - B K)| < 1",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "mppi-information-theoretic",
      title: "Information-Theoretic MPPI & Free-Energy Weights",
      category: "architecture",
      markdown:
        "MPPI minimizes a KL-regularized path-integral free energy over trajectories without requiring differentiable obstacle barriers [@williams2017mppi]. Temperature $\\lambda$ trades exploration breadth against greediness: low $\\lambda$ collapses effective sample size toward the single lowest-cost rollout, while moderate $\\lambda$ averages smooth collision-free corridors.",
      formula:
        "w_k = \\frac{\\exp\\!\\left(-\\frac{S_k - S_{\\min}}{\\lambda}\\right)}{\\sum_{j=1}^{K}\\exp\\!\\left(-\\frac{S_j - S_{\\min}}{\\lambda}\\right)}, \\qquad \\mathbf{u}_t \\leftarrow \\operatorname{clip}_{u_{\\max}}\\!\\left(\\mathbf{u}_t + \\sum_{k=1}^{K} w_k \\,\\delta\\mathbf{u}_{k,t}\\right)",
      citations: ["williams2017mppi"]
    },
    {
      id: "rk4-delay-ringbuffer",
      title: "RK4 Integration & Ring-Buffer Feedback Delay",
      category: "systems",
      markdown:
        "Physical controllers execute on discrete $50\\text{–}500\\,\\mathrm{Hz}$ loops while continuous plant dynamics evolve via 4th-order Runge-Kutta [@hairer2006]. Sensor, inference, or actuation latency $\\tau_d$ acts as an $N_d = \\lfloor\\tau_d / \\Delta t\\rfloor$ ring-buffer shift on feedback $\\mathbf{x}(t - \\tau_d)$, eroding phase margin by $\\omega_c \\tau_d$ radians.",
      formula:
        "\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d, \\qquad \\text{Unstable when } \\omega_c \\tau_d \\ge \\varphi_m",
      citations: ["hairer2006", "lynch2017"]
    }
  ],
  initSim(params) {
    const sim: Lab07Sim = {
      startX: -0.86,
      startY: -0.1,
      goalX: 0.86,
      goalY: 0.1,
      obsX: 0.0,
      obsY: 0.0,
      animTime: 0,
      cartState: [0, 0, 0.24, 0],
      cartRing: Array.from({ length: 14 }, () => [0, 0, 0.24, 0]),
      cartTrace: [],
      comp: null as unknown as Lab07Comparison,
      lastKey: "",
      activeLayers: { arena: true, margin: true, poles: true }
    };
    getComp(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.startX = -0.86;
    sim.startY = -0.1;
    sim.goalX = 0.86;
    sim.goalY = 0.1;
    sim.obsX = 0.0;
    sim.obsY = 0.0;
    sim.animTime = 0;
    sim.cartState = [0, 0, 0.24, 0];
    sim.cartRing = Array.from({ length: 14 }, () => [0, 0, 0.24, 0]);
    sim.cartTrace = [];
    sim.lastKey = "";
    getComp(sim, params);
  },
  stepSim(sim, dt, params) {
    const comp = getComp(sim, params);
    sim.animTime = (sim.animTime + dt) % 3.6;

    const subDt = 0.02;
    const steps = Math.max(1, Math.min(3, Math.round(dt / subDt)));
    const uMax = Number(params.uMax ?? 6.0);
    const tauMs = Number(params.tauMs ?? 40);
    const delaySteps = Math.min(sim.cartRing.length - 1, Math.round((tauMs / 1000) / subDt));
    const sys = buildCartPoleSystem(subDt);
    const dareCp =
      comp.cartPoleDare ??
      solveDare4x4(
        sys.A,
        sys.B,
        [
          [2, 0, 0, 0],
          [0, 0.4, 0, 0],
          [0, 0, 12, 0],
          [0, 0, 0, 1]
        ],
        [[0.2]]
      );

    for (let s = 0; s < steps; s++) {
      const refX = clampVal(sim.goalX * 0.6, -0.7, 0.7);
      const delayed = sim.cartRing[sim.cartRing.length - 1 - delaySteps] ?? sim.cartState;
      const err = [delayed[0] - refX, delayed[1], delayed[2], delayed[3]];
      const uRaw = -matVec(dareCp.K, err)[0];
      const u = clampVal(uRaw, -uMax, uMax);

      const [x, xd, th, thd] = sim.cartState;
      const mc = 1.0;
      const mp = 0.2;
      const l = 0.5;
      const g = 9.81;
      const sinT = Math.sin(th);
      const cosT = Math.cos(th);
      const temp = (u + mp * l * thd * thd * sinT) / (mc + mp);
      const thdd = (g * sinT - cosT * temp) / (l * (4 / 3 - (mp * cosT * cosT) / (mc + mp)));
      const xdd = temp - (mp * l * thdd * cosT) / (mc + mp);

      sim.cartState = [
        clampVal(x + subDt * xd, -1.1, 1.1),
        clampVal(xd + subDt * xdd, -4, 4),
        clampVal(th + subDt * thd, -1.4, 1.4),
        clampVal(thd + subDt * thdd, -8, 8)
      ];
      sim.cartRing.push([...sim.cartState]);
      if (sim.cartRing.length > 20) sim.cartRing.shift();

      if (Math.abs(sim.cartState[2]) > 1.25) {
        sim.cartState = [0, 0, 0.22, 0];
      }
      sim.cartTrace.push({
        t: sim.animTime,
        theta: sim.cartState[2],
        x: sim.cartState[0]
      });
      if (sim.cartTrace.length > 90) sim.cartTrace.shift();
    }
  },
  getHud(sim, params) {
    const comp = getComp(sim, params);
    const m = comp.pidMargin;
    const isCartPole = String(params.plantMode ?? "thruster2d") === "cartpole";
    const activeDare = isCartPole ? comp.cartPoleDare : comp.dare;
    return [
      {
        label: "PID Margin",
        value: `${m.effMarginDeg.toFixed(1)}°`,
        tone: m.unstable ? "red" : m.effMarginDeg < 15 ? "amber" : "green"
      },
      {
        label: "τ_crit",
        value: `${m.tauCritMs.toFixed(0)}ms`,
        tone: Number(params.tauMs ?? 40) >= m.tauCritMs ? "red" : "blue"
      },
      {
        label: "DARE max|λ|",
        value: activeDare.maxEigMag.toFixed(4),
        tone: activeDare.stable ? "green" : "red"
      },
      {
        label: "MPPI Err",
        value: comp.mppi.finalErr.toFixed(3),
        tone: comp.mppi.collided ? "red" : "green"
      },
      {
        label: "PID/LQR Hit",
        value: `${comp.pid.collided ? "PID×" : "PID✓"} ${comp.lqr.collided ? "LQR×" : "LQR✓"}`,
        tone: comp.pid.collided || comp.lqr.collided ? "orange" : "green"
      }
    ];
  },
  getHandles: buildLab07Handles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const lay = computeLayout(ctx.safe, sim.activeLayers);
    const plantMode = String(ctx.params.plantMode ?? "thruster2d");
    if (plantMode === "cartpole") {
      const isCompact = lay.mainPanel.h < 148 || lay.mainPanel.w < 460;
      const pad = isCompact ? 8 : 12;
      const innerW = Math.max(20, lay.mainPanel.w - pad * 2);
      const cx = lay.mainPanel.x + pad + innerW * 0.5;
      const trackScale = Math.max(1e-6, innerW * 0.8 * 0.42);
      if (handleId === "start") {
        const cartX = clampVal((ctx.x - cx) / trackScale, -1.0, 1.0);
        sim.cartState = [cartX, 0, sim.cartState[2], 0];
        sim.startX = cartX;
      } else if (handleId === "goal") {
        const refX = clampVal((ctx.x - cx) / trackScale, -0.7, 0.7);
        sim.goalX = refX / 0.6;
      }
      getComp(sim, ctx.params);
      return;
    }

    const dom = pxToDom(lay, ctx.x, ctx.y);
    if (handleId === "start") {
      sim.startX = dom.x;
      sim.startY = dom.y;
      sim.cartState = [clampVal(dom.x * 0.5, -0.7, 0.7), 0, clampVal(dom.y * 0.6, -0.45, 0.45), 0];
    } else if (handleId === "obs") {
      sim.obsX = dom.x;
      sim.obsY = dom.y;
      sim.cartState[3] += 0.9 * Math.sign(dom.y || 1);
    } else if (handleId === "goal") {
      sim.goalX = dom.x;
      sim.goalY = dom.y;
    }
    getComp(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    const comp = getComp(state.sim, state.params);
    const layers = getLayerFlags(state);
    state.sim.activeLayers = layers;
    const lay = computeLayout(safe, layers);
    const plantMode = String(state.params.plantMode ?? "thruster2d");
    const obsR = Number(state.params.obsR ?? 0.24);
    const stage = String(state.canvasStage ?? "");
    const pidOnlyStage =
      state.mode === "guided" && (stage === "pid-arena" || stage === "delay-margin");

    // 1. Main Arena Panel
    if (layers.arena) {
      const mainInner = drawPanelFrame(
        ctx,
        lay.mainPanel.x,
        lay.mainPanel.y,
        lay.mainPanel.w,
        lay.mainPanel.h,
        plantMode === "cartpole"
          ? "Cart-Pole 4×4 DARE Stabilization & Impulse Recovery"
          : pidOnlyStage
          ? "2D Mass-Thruster RK4: Anti-Windup PID Response"
          : "2D Mass-Thruster RK4: Anti-Windup PID vs DARE LQR vs 64-Rollout MPPI",
        `τd=${Number(state.params.tauMs ?? 40)}ms · u_max=${Number(state.params.uMax ?? 6).toFixed(1)} · ζ=${comp.pidMargin.zeta.toFixed(2)}`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(mainInner.x, mainInner.y, mainInner.w, mainInner.h);
      ctx.clip();

      if (plantMode === "thruster2d") {
        const originPx = domToPx(lay, 0, 0);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(lay.mapX0, originPx.y);
        ctx.lineTo(lay.mapX0 + lay.mapW, originPx.y);
        ctx.moveTo(originPx.x, lay.mapY0);
        ctx.lineTo(originPx.x, lay.mapY0 + lay.mapH);
        ctx.stroke();

        const drawTrace = (pts: Vec2[], color: string, width: number, dash?: number[]) => {
          ctx.save();
          ctx.beginPath();
          pts.forEach((p, idx) => {
            const pp = domToPx(lay, p.x, p.y);
            if (idx === 0) ctx.moveTo(pp.x, pp.y);
            else ctx.lineTo(pp.x, pp.y);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          if (dash) ctx.setLineDash(dash);
          ctx.stroke();
          ctx.restore();
        };

        const tIdx = Math.min(
          comp.pid.pts.length - 1,
          Math.floor((state.sim.animTime / 3.6) * (comp.pid.pts.length - 1))
        );
        const drawMarker = (pts: Vec2[], color: string) => {
          const p = pts[Math.min(tIdx, pts.length - 1)];
          const pp = domToPx(lay, p.x, p.y);
          ctx.beginPath();
          ctx.arc(pp.x, pp.y, 5, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = PALETTE.white;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        };

        if (!pidOnlyStage) {
          const obsPx = domToPx(lay, state.sim.obsX, state.sim.obsY);
          const obsRPx = obsR * lay.scale;
          ctx.beginPath();
          ctx.arc(obsPx.x, obsPx.y, obsRPx + 0.14 * lay.scale, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(227, 73, 72, 0.24)";
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = 1.2;
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.beginPath();
          ctx.arc(obsPx.x, obsPx.y, obsRPx, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(227, 73, 72, 0.16)";
          ctx.fill();
          ctx.strokeStyle = PALETTE.red;
          ctx.lineWidth = 2;
          ctx.stroke();

          const plan = comp.mppiLastPlan;
          const maxW = Math.max(1e-6, ...plan.weights);
          for (let k = 0; k < plan.rollouts.length; k++) {
            const wNorm = plan.weights[k] / maxW;
            const pts = plan.rollouts[k];
            ctx.beginPath();
            pts.forEach((p, idx) => {
              const pp = domToPx(lay, p.x, p.y);
              if (idx === 0) ctx.moveTo(pp.x, pp.y);
              else ctx.lineTo(pp.x, pp.y);
            });
            ctx.strokeStyle =
              wNorm > 0.35
                ? `rgba(27, 175, 122, ${(0.18 + 0.45 * wNorm).toFixed(2)})`
                : `rgba(100, 116, 139, ${(0.06 + 0.12 * wNorm).toFixed(2)})`;
            ctx.lineWidth = wNorm > 0.5 ? 1.5 : 0.85;
            ctx.stroke();
          }

          drawTrace(comp.pid.pts, PALETTE.orange, 2.2, [6, 3]);
          drawTrace(comp.lqr.pts, PALETTE.blue, 2.3);
          drawTrace(comp.mppi.pts, PALETTE.green, 2.8);

          drawMarker(comp.pid.pts, PALETTE.orange);
          drawMarker(comp.lqr.pts, PALETTE.blue);
          drawMarker(comp.mppi.pts, PALETTE.green);

          const isNarrowMain = mainInner.w < 380;
          if (isNarrowMain) {
            drawPillRow(
              ctx,
              [
                { text: "Org:PID", color: PALETTE.orange, border: `${PALETTE.orange}55` },
                { text: "Blu:LQR", color: PALETTE.blue, border: `${PALETTE.blue}55` },
                { text: "Grn:MPPI", color: PALETTE.green, border: `${PALETTE.green}55` }
              ],
              mainInner.x,
              mainInner.y + 4,
              mainInner.w,
              { align: "center", font: "600 9px ui-monospace, SFMono-Regular, Menlo, monospace" }
            );
          } else {
            drawPillLabel(
              ctx,
              "Orange: PID  ·  Blue: DARE LQR  ·  Green: 64-MPPI",
              mainInner.x + mainInner.w * 0.5,
              mainInner.y + 13,
              { color: PALETTE.ink, border: PALETTE.line, bounds: mainInner }
            );
          }
        } else {
          // Single-focus PID trace + saturation badge
          drawTrace(comp.pid.pts, PALETTE.orange, 2.8);
          drawMarker(comp.pid.pts, PALETTE.orange);

          drawPillLabel(
            ctx,
            mainInner.w < 380
              ? `ζ=${comp.pidMargin.zeta.toFixed(2)} · sat=${comp.pid.saturatedSteps}`
              : `PID: ζ=${comp.pidMargin.zeta.toFixed(2)} · sat=${comp.pid.saturatedSteps}/180 steps · overshoot=${comp.pid.maxOvershoot.toFixed(2)}`,
            mainInner.x + mainInner.w * 0.5,
            mainInner.y + 13,
            {
              color: comp.pidMargin.unstable ? PALETTE.red : PALETTE.orange,
              border: (comp.pidMargin.unstable ? PALETTE.red : PALETTE.orange) + "55",
              bounds: mainInner
            }
          );
        }
      } else {
        // Cart-Pole physical view
        const trackY = mainInner.cy + mainInner.h * 0.22;
        const trackW = mainInner.w * 0.8;
        const trackX0 = mainInner.cx - trackW * 0.5;
        ctx.strokeStyle = PALETTE.slate;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(trackX0, trackY);
        ctx.lineTo(trackX0 + trackW, trackY);
        ctx.stroke();

        const cartPxX = mainInner.cx + clamp(state.sim.cartState[0], -1.0, 1.0) * (trackW * 0.42);
        const refPxX = mainInner.cx + clamp(state.sim.goalX * 0.6, -0.7, 0.7) * (trackW * 0.42);

        ctx.strokeStyle = PALETTE.green;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(refPxX, trackY - 90);
        ctx.lineTo(refPxX, trackY + 18);
        ctx.stroke();
        ctx.setLineDash([]);

        drawRoundedBox(ctx, cartPxX - 28, trackY - 16, 56, 28, 6, {
          fill: PALETTE.blue,
          stroke: PALETTE.ink,
          lineWidth: 1.5
        });

        const th = state.sim.cartState[2];
        const poleLen = Math.min(110, mainInner.h * 0.42);
        const bobX = cartPxX + Math.sin(th) * poleLen;
        const bobY = trackY - 14 - Math.cos(th) * poleLen;
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(cartPxX, trackY - 14);
        ctx.lineTo(bobX, bobY);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(bobX, bobY, 9, 0, Math.PI * 2);
        ctx.fillStyle = Math.abs(th) < 0.08 ? PALETTE.green : PALETTE.orange;
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.8;
        ctx.stroke();

        drawPillLabel(
          ctx,
          `θ = ${((th * 180) / Math.PI).toFixed(1)}°  ·  x = ${state.sim.cartState[0].toFixed(2)} m`,
          mainInner.cx,
          mainInner.y + 16,
          { color: PALETTE.ink, bounds: mainInner }
        );
      }
      ctx.restore();
    }

    // 2. Phase Margin & Delay Instability Gauge
    if (layers.margin) {
      const mInner = drawPanelFrame(
        ctx,
        lay.marginPanel.x,
        lay.marginPanel.y,
        lay.marginPanel.w,
        lay.marginPanel.h,
        "PID Delay Stability Margin",
        comp.pidMargin.unstable ? "ωc τd ≥ φm (Unstable)" : "ωc τd < φm (Stable)",
        comp.pidMargin.unstable ? PALETTE.red : PALETTE.green
      );

      const pm = comp.pidMargin;
      const cx = mInner.cx;
      const compactGauge = mInner.h < 95;
      const cy = mInner.y + mInner.h * (compactGauge ? 0.78 : 0.68);
      const rad = Math.max(20, Math.min(mInner.w * 0.34, mInner.h * (compactGauge ? 0.44 : 0.46)));

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, rad, Math.PI, 0, false);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = compactGauge ? 5 : 7;
      ctx.stroke();

      const phiClamp = clamp(pm.phiMRad, 0.02, Math.PI * 0.48);
      ctx.beginPath();
      ctx.arc(cx, cy, rad, Math.PI, Math.PI + phiClamp, false);
      ctx.strokeStyle = `${PALETTE.green}88`;
      ctx.lineWidth = compactGauge ? 5 : 7;
      ctx.stroke();

      const effAng = Math.PI + (pm.phiMRad - pm.delayPhaseRad);
      const nx = cx + Math.cos(effAng) * Math.max(8, rad - 6);
      const ny = cy + Math.sin(effAng) * Math.max(8, rad - 6);
      drawArrow(ctx, cx, cy, nx, ny, {
        color: pm.unstable ? PALETTE.red : PALETTE.blue,
        lineWidth: 2.2,
        headLen: 6
      });

      ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textBaseline = "top";
      ctx.textAlign = "center";
      ctx.fillText("-180°", cx - rad, cy + 5);
      ctx.fillText("0°", cx + rad, cy + 5);
      if (!compactGauge) {
        const phiMid = Math.PI + phiClamp * 0.55;
        ctx.fillStyle = PALETTE.green;
        ctx.fillText(
          "+φm",
          cx + Math.cos(phiMid) * (rad + 14),
          cy + Math.sin(phiMid) * (rad + 14) - 4
        );
      }

      drawPillLabel(
        ctx,
        `φm=${pm.phiMDeg.toFixed(0)}° · lag=${((pm.delayPhaseRad * 180) / Math.PI).toFixed(0)}°`,
        cx,
        mInner.y + 11,
        {
          color: pm.unstable ? PALETTE.red : PALETTE.ink,
          border: pm.unstable ? PALETTE.red : PALETTE.line,
          bounds: mInner
        }
      );
      if (!layers.poles && mInner.h >= 115) {
        drawPillLabel(
          ctx,
          `τ_crit = ${pm.tauCritMs.toFixed(0)} ms`,
          cx,
          mInner.y + mInner.h - 12,
          { color: pm.unstable ? PALETTE.red : PALETTE.green, bounds: mInner }
        );
      }
      ctx.restore();
    }

    // 3. 4x4 DARE Closed-Loop Eigenvalues
    if (layers.poles) {
      const activeDare = plantMode === "cartpole" ? comp.cartPoleDare : comp.dare;
      const dInner = drawPanelFrame(
        ctx,
        lay.darePanel.x,
        lay.darePanel.y,
        lay.darePanel.w,
        lay.darePanel.h,
        "4×4 DARE Schur Poles",
        `res=${activeDare.residual.toExponential(1)}`,
        PALETTE.purple
      );

      const cx = dInner.cx;
      const cy = dInner.y + 22 + Math.max(20, dInner.h - 24) * 0.5;
      const rad = Math.max(16, Math.min(dInner.w * 0.34, (dInner.h - 28) * 0.42));

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(27, 175, 122, 0.06)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - rad - 8, cy);
      ctx.lineTo(cx + rad + 8, cy);
      ctx.moveTo(cx, cy - rad - 8);
      ctx.lineTo(cx, cy + rad + 8);
      ctx.stroke();

      for (const ev of activeDare.eigenvalues) {
        const px = cx + ev.re * rad;
        const py = cy - ev.im * rad;
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = ev.mag < 1 ? PALETTE.purple : PALETTE.red;
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }

      drawPillLabel(
        ctx,
        activeDare.stable
          ? `max|λ| = ${activeDare.maxEigMag.toFixed(4)} < 1`
          : `max|λ| = ${activeDare.maxEigMag.toFixed(4)} ≥ 1`,
        cx,
        dInner.y + 10,
        { color: activeDare.stable ? PALETTE.green : PALETTE.red, bounds: dInner }
      );
      ctx.restore();
    }

    // Interactive drag handles
    const handles = buildLab07Handles(safe, state);
    for (const h of handles) {
      const focused = isHandleFocused(state, h.id);
      const accent =
        h.id === "start" ? PALETTE.blue : h.id === "obs" ? PALETTE.red : PALETTE.green;
      drawDragHandle(ctx, h, {
        accent: focused ? accent : PALETTE.mute,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        labelOffsetY: plantMode === "cartpole" ? 16 : h.id === "obs" ? 18 : undefined,
        bounds: {
          x: lay.mainPanel.x + 6,
          y: lay.mainPanel.y + (lay.mainPanel.h < 148 ? 22 : 34),
          w: Math.max(40, lay.mainPanel.w - 12),
          h: Math.max(40, lay.mainPanel.h - 40)
        }
      });
    }
  },
  Inspector: Lab07Inspector
};
