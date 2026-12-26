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
      title: "1. Steering a Frictionless Thruster Under Force Limits",
      body: "Imagine guiding an air-hockey puck or free-floating spacecraft across frictionless ice from **Start** $x_0$ to **Goal** $g$. Because there is zero ice friction to slow the puck down, every push changes velocity permanently, and the real thrusters can never exceed a hard hardware ceiling $u_{\\max}$. At any moment, the **tracking error** $e = g - x$ measures how far the puck sits from the target.\n\nOn screen right now is a top-down 2D arena tracing a `3.6`-second trajectory simulated with 4th-order Runge-Kutta (**RK4**) dynamics. The solid orange path and moving marker show a reactive feedback controller steering the puck toward the goal while obeying real physical inertia and the thrust limit $u_{\\max}$. Pulling blindly toward the goal without braking makes the puck fly straight past it. Over the next slides, we build from single-axis feedback and sensor-delay limits to coupled multi-axis balancing and receding-horizon obstacle avoidance.",
      callout:
        "The orange path shows the puck steering from Start $x_0$ to Goal $g$ across frictionless ice under physical inertia and thrust cap $u_{\\max}$.",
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
      title: "2. Present, Past, and Future Error: P, I, D & Anti-Windup",
      body: "Slide 1 introduced tracking error $e = g - x$ on a frictionless puck. A classical **PID** controller turns that error into thrust by summing three distinct physical terms. **Proportional** thrust ($K_p e$) acts like an invisible spring pulling harder when error is large, setting speed via the **natural frequency** $\\omega_n = \\sqrt{K_p}$. **Derivative** thrust ($K_d \\dot{e}$) acts like a shock absorber braking velocity before overshoot, setting smoothness through the **damping ratio** $\\zeta = K_d / (2\\sqrt{K_p})$ (where $\\zeta \\approx 0.7$ settles briskly with minimal bounce). **Integral** thrust ($K_i \\int e\\,dt$) accumulates past error to erase stubborn steady offsets.\n\nNow notice a real hardware limit on screen: lowering the thrust ceiling to $u_{\\max} = 4.0$ clips the motors during long slews (check the saturation count in the top badge). Without protection, the integral term keeps banking up unused error charge while the thruster sits pinned at $u_{\\max}$, causing severe overshoot called **integrator windup**. **Back-calculation anti-windup** drains that excess charge whenever thrust saturates. Next, we see what breaks even a well-damped loop when sensor measurements arrive late.",
      callout:
        "Low damping $\\zeta$ makes the orange path swing past the goal, while low $u_{\\max}$ clips thrust and requires anti-windup to prevent runaway integral overshoot.",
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
      title: "3. Why Sensor and Compute Lag Makes Good Loops Oscillate",
      body: "Slide 2 tuned PID assuming position and velocity arrive instantaneously. On real robots, cameras, communication buses, and neural estimators always introduce pure **feedback delay** $\\tau_d$ (measured in milliseconds). Imagine pushing someone on a playground swing half a cycle (`180°`) late: a corrective brake meant to slow the swing arrives just in time to push it faster, pumping energy into growing oscillations.\n\nA semicircular **PID Delay Stability Margin** gauge has now opened on the right, spanning from `-180°` (the left instability wall) to `0°` (right). **Crossover frequency** $\\omega_c$ (rad/s) is the speed where corrective pushes match puck motion, and **phase margin** $\\varphi_m$ (the green arc) is the safety cushion above `-180°` at zero delay. Every millisecond of delay steals $\\omega_c \\tau_d$ radians of margin, pushing the gauge needle leftward until the loop turns unstable at critical delay $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$. On screen right now, `175` ms of lag has crossed `-180°` and driven the orange puck into wild ringing. Next, we see what breaks straight-line feedback even with zero delay.",
      callout:
        "The right gauge runs from `-180°` (instability wall) to `0°`: once delay lag $\\omega_c \\tau_d$ consumes the green arc $\\varphi_m$, negative feedback flips destabilizing.",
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
      title: "4. When Straight-Line Feedback Hits Real Obstacles",
      body: "Slides 1 through 3 studied steering in open space, where pulling straight toward Goal works cleanly once damping and latency are respected. Now place a solid circular red **Obstacle** directly between Start and Goal. On screen right now, three controllers compete side by side. Dashed orange **PID** and solid blue **LQR** (optimal linear feedback) both compute thrust purely from current state error relative to the goal, so both drive straight into the red hazard.\n\nOnly the solid green trajectory curves smoothly around the obstacle, surrounded by a fan of thin candidate preview paths. That green curve comes from **Model Predictive Control (MPC)**, which simulates future moves over a look-ahead horizon, penalizes collisions, executes only the first safe command, and re-plans every tick. In the guided steps ahead, you will test PID damping under actuator clipping, trigger delay-margin instability, balance a coupled 4-state inverted pendulum with exact Riccati LQR, and tune 64-rollout sampling MPPI around moving obstacles.",
      callout:
        "Orange PID and blue LQR pull blindly through the red obstacle, while green receding-horizon planning simulates alternative futures and detours cleanly.",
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
      body: "Right now the thruster starts with plenty of headroom and relatively weak velocity braking, so the orange puck swings visibly past the goal with low damping ratio $\\zeta = K_d / (2\\sqrt{K_p})$. Remember how the three PID gains work together: proportional stiffness $K_p$ pulls toward Goal, integral gain $K_i$ removes lingering steady error, and derivative braking $K_d$ damps bounce before overshoot. In the Live Inspector, the red dashed line marks the hardware force ceiling $u_{\\max}$, where back-calculation anti-windup subtracts $k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$ whenever the thruster clips.\n\nTest both physical constraints at once: tighten the **Actuator Limit** so the thrust trace visibly saturates against the red dashed ceiling during the slew, AND tune the PID gains into a well-damped, crisp-settling regime. Drag `Start x₀` or `Goal g` to force longer slews and watch anti-windup keep overshoot controlled.",
      tryPrompt:
        "Tighten the actuator force ceiling so thrust visibly saturates during the slew, while simultaneously tuning the PID gains into a crisp, well-damped regime.",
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
        prompt:
          "Put the thruster into visible hardware saturation while tuning the loop into a well-damped, low-overshoot regime.",
        hint: "Lower the Actuator Limit enough to clip the orange effort trace against the red ceiling, and raise Derivative braking $K_d$ (or soften $K_p$) so damping ratio $\\zeta$ reaches the well-damped zone near `0.65` or higher.",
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
      takeaway:
        "Derivative gain $K_d$ governs damping ratio $\\zeta$, while back-calculation anti-windup prevents integral overshoot during hardware thrust saturation.",
      whyExplanation:
        "Balancing hardware force limits against velocity braking captures the two physical realities of every actuator loop. Bleeding off integral error whenever raw commands exceed $u_{\\max}$ prevents stored overshoot energy, while matching $K_d$ to $2\\sqrt{K_p}$ lifts $\\zeta$ toward `0.7` so the puck stops cleanly without ringing.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Damping Ratio & Anti-Windup",
        formula: "\\omega_n = \\sqrt{K_p}, \\qquad \\zeta = \\frac{K_d}{2\\sqrt{K_p}}, \\qquad \\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})",
        note: "Feeding back the saturation discrepancy $u_{\\mathrm{sat}} - u_{\\mathrm{raw}}$ drains excess integral state immediately whenever physical motors clip.",
        citations: ["siciliano2009"]
      }
    },
    {
      id: "delay-phase-margin",
      title: "Feedback Delay Instability: ωc τd ≥ φm",
      body: "Step 1 tuned PID with almost zero measurement lag (`20` ms). Now the semicircular **PID Delay Stability Margin** gauge opens on the right, spanning from `-180°` (left instability wall) to `0°` (right). In real robotics, sensor readout, network transport, and neural vision inference all insert pure loop delay $\\tau_d$. At crossover frequency $\\omega_c$, the green arc shows your un-delayed **phase margin** $\\varphi_m$ before corrective thrust flips `180°` out of phase.\n\nEach additional millisecond of lag subtracts $\\omega_c \\tau_d$ radians from that cushion, rotating the needle leftward toward `-180°`. Notice also how stiffening **PID Proportional** $K_p$ raises $\\omega_c$, shrinking your allowable delay budget $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$. Explore the controls to push the closed loop across its stability wall and watch sustained oscillations take over the arena.",
      tryPrompt:
        "Erode the entire green phase-margin cushion on the right gauge until the needle crosses `-180°` and feedback delay triggers growing oscillations.",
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
        prompt:
          "Drive the PID feedback loop past its critical delay boundary so phase lag consumes the full phase margin and triggers instability.",
        hint: "Increase Feedback Delay (or stiffen Proportional gain $K_p$ to raise crossover speed $\\omega_c$) until the effective `PID Margin` drops to `0°` or below.",
        check: (sim, params) => getComp(sim, params).pidMargin.unstable,
        progressText: (sim, params) => {
          const m = getComp(sim, params).pidMargin;
          return `τd=${Number(params.tauMs ?? 30)} ms · τ_crit=${m.tauCritMs.toFixed(0)} ms · Margin=${m.effMarginDeg.toFixed(1)}°`;
        }
      },
      microCheck: {
        question:
          "At gain crossover frequency $\\omega_c$ with un-delayed phase margin $\\varphi_m$ (in radians), what condition on pure feedback delay $\\tau_d$ drives the closed loop unstable?",
        options: [
          "$\\omega_c \\tau_d \\ge \\varphi_m$, because delay lag consumes the entire angular cushion down to `-180°`.",
          "$\\omega_c \\tau_d \\ge \\pi + \\varphi_m$, because delay must add an extra half-cycle past `-180°`.",
          "$\\tau_d \\ge \\zeta / \\omega_n$ regardless of crossover frequency $\\omega_c$.",
          "Any positive delay $\\tau_d > 0\\text{ ms}$ causes immediate instability no matter how large $\\varphi_m$ is."
        ],
        correctIndex: 0,
        hint: "Remember that $\\varphi_m$ already measures how many radians of safety remain above `-180°` at $|L(j\\omega_c)| = 1$.",
        explanation:
          "Because un-delayed phase margin $\\varphi_m$ already equals the distance above `-180°` at gain crossover $\\omega_c$, pure time lag $\\omega_c \\tau_d$ reaches the Nyquist instability wall the moment $\\omega_c \\tau_d = \\varphi_m$."
      },
      takeaway:
        "Pure feedback latency $\\tau_d$ subtracts $\\omega_c \\tau_d$ radians of phase margin, destabilizing the loop as soon as $\\omega_c \\tau_d \\ge \\varphi_m$.",
      whyExplanation:
        "Once loop latency grew past $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$, corrective braking commands arrived half a cycle late and reinforced motion instead of damping it. That inverse relation also reveals a vital systems tradeoff: aggressive high-$\\omega_c$ loops respond fast yet tolerate much smaller vision or compute latency.",
      camera: { scale: 1.08, nx: 0.62, ny: 0.48 },
      formalization: {
        label: "Formalize: Delay Phase Budget",
        formula: "\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d, \\qquad \\tau_{\\mathrm{crit}} = \\frac{\\varphi_m}{\\omega_c}",
        note: "An $N_d = \\lfloor \\tau_d / \\Delta t \\rfloor$ ring-buffer delay erodes closed-loop phase margin linearly with crossover frequency $\\omega_c$.",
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
          title: "From Single-Axis PID to Coupled Multi-Axis DARE LQR Balance",
          body: "Steps 1 and 2 tuned a single PID loop where thrust pushes directly along the same axis as error. Now imagine balancing a broomstick upright on your palm, modeled as a **Cart-Pole** system with four tightly coupled states: cart position $x$, cart speed $\\dot{x}$, pole tilt angle $\\theta$, and angular velocity $\\dot{\\theta}$. Accelerating the cart right tips the pole left, so hand-tuning separate PID loops becomes fragile.\n\n**LQR (Linear Quadratic Regulator)** solves all four states simultaneously. You choose a penalty weight $Q$ on state errors and a penalty weight $R$ on motor effort (held fixed at `0.25` here), and solving the **Discrete Algebraic Riccati Equation (DARE)** yields the exact optimal feedback gain matrix $K$ ($u = -Kx$) to equation residual $< 10^{-11}$. On the right panel, the unit circle plots the four purple closed-loop **Schur poles** $\\lambda_i$ of $A - BK$. Each pole is a per-step shrink factor: placing all four strictly inside the unit circle ($|\\lambda_i| < 1$) guarantees every wobble decays geometrically back to upright balance.",
          callout:
            "A green bob confirms upright balance on the left while all four purple Schur poles sit strictly inside the unit circle $|\\lambda| < 1$ on the right.",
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
      body: "Right now the workspace is still showing the `2D Thruster` view. Switch **Dynamics View** to the coupled inverted-pendulum plant to see the side-view sliding cart balancing an upright pole on the left while the right unit circle displays its four closed-loop **Schur poles** $\\lambda_i$ computed by the `4×4` discrete Riccati solver.\n\nOnce balanced, experiment with **LQR State Weight** $Q$ to see how penalizing state deviations more heavily pulls the purple poles closer to the origin for faster recovery (trading higher thrust effort against tighter tracking). You can also drag `Goal g` to slide the green dashed cart target $x_{\\text{ref}}$ or drag `Start x₀` to test how the coupled gain matrix $K$ catches the falling pole.",
      tryPrompt:
        "Switch to the coupled inverted-pendulum view, verify that the Riccati controller stabilizes all four poles inside the unit disk, and test sliding the cart target or tuning state weight $Q$.",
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
        prompt:
          "Activate the Cart-Pole Riccati controller and verify upright balance with all four closed-loop Schur poles strictly inside the unit disk $|\\lambda| < 1$.",
        hint: "Use the Dynamics View selector to switch to Cart-Pole DARE, then confirm `DARE max|λ|` stays strictly below `1.0`.",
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
          "For discrete closed-loop dynamics $\\mathbf{x}_{t+1} = (A - BK)\\mathbf{x}_t$, which eigenvalue condition guarantees that small perturbations decay back to equilibrium?",
        options: [
          "All four eigenvalues lie strictly inside the unit circle: $\\max_i |\\lambda_i| < 1$.",
          "All eigenvalues have real part strictly greater than one: $\\mathrm{Re}(\\lambda_i) > 1$.",
          "The Riccati equation residual grows larger than `1.0`.",
          "Every eigenvalue equals exactly $+1.0$ with zero imaginary part."
        ],
        correctIndex: 0,
        hint: "After $t$ discrete time steps, an eigenmode scales by $\\lambda_i^t$.",
        explanation:
          "In discrete time, repeated updates multiply each eigenmode by $\\lambda_i^t$. Perturbations shrink geometrically toward zero if and only if every closed-loop pole satisfies $|\\lambda_i(A - BK)| < 1$; any pole outside the unit circle grows exponentially."
      },
      takeaway:
        "Solving the `4×4` Discrete Algebraic Riccati Equation yields an optimal coupled gain $K$ placing every closed-loop Schur pole inside $|\\lambda_i| < 1$.",
      whyExplanation:
        "Moving to the inverted pendulum showed why matrix Riccati control beats ad-hoc single-axis tuning on coupled physics. By minimizing quadratic state error and effort simultaneously, the DARE solution automatically coordinates cart acceleration with pole lean so every discrete eigenmode decays inside the unit circle.",
      camera: { scale: 1.06, nx: 0.56, ny: 0.50 },
      formalization: {
        label: "Formalize: Discrete Algebraic Riccati Equation",
        formula:
          "P = Q + A^\\top P A - A^\\top P B (R + B^\\top P B)^{-1} B^\\top P A, \\qquad K = (R + B^\\top P B)^{-1} B^\\top P A",
        note: "Fixed-point Riccati iteration converges to residual $< 10^{-11}$, placing every closed-loop pole of $A - BK$ strictly inside the unit disk $|\\lambda_i| < 1$.",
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
          body: "Step 3's DARE LQR excels near a smooth linear equilibrium, yet real robots face **non-convex** hazards where safe routes split into separate corridors above and below a solid obstacle. Straight-line PID and LQR crash straight through the red disk. **Model Predictive Control (MPC)** solves this by planning a sequence of future actions over a look-ahead horizon, executing only the **first** move, re-measuring the state, and re-planning on the next tick.\n\n**MPPI (Model Predictive Path Integral)** runs MPC without requiring differentiable obstacle gradients. At every tick, an RK4 simulator rolls out $K = 64$ randomly perturbed thrust sequences, scores each rollout's goal miss plus collision penalty $S_k$, and blends the winning thrust perturbations using softmax weights $w_k \\propto \\exp(-(S_k - S_{\\min})/\\lambda)$. Here **temperature** $\\lambda$ sets how sharply the controller favors the lowest-cost safe rollouts: faint green curves carry high weight $w_k$, while faint gray curves were penalized for colliding. Notice how high $\\lambda = 3.2$ currently blurs safe and colliding trajectories together.",
          callout:
            "Thin green curves carry high softmax weight $w_k$ while faint gray curves hit the obstacle; excessive temperature $\\lambda$ blends unsafe rollouts back in.",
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
      body: "On screen right now, orange PID and blue LQR cut straight through the red Obstacle, while green MPPI starts overly diffuse at high temperature $\\lambda = 3.2$. Because dividing cost differences $(S_k - S_{\\min})$ by a large $\\lambda$ flattens the softmax weights, high-cost colliding rollouts still receive significant averaging weight and pull the blended path toward the hazard.\n\nSharpen the **MPPI Temp** $\\lambda$ weighting so the softmax average concentrates tightly onto the best collision-free corridor, guiding the green trajectory cleanly around the obstacle to the goal. Then drag the red **Obstacle** vertically above or below the centerline to watch all `64` RK4 preview rollouts immediately commit to the wider open passage.",
      tryPrompt:
        "Sharpen the MPPI softmax weighting so the green trajectory stops blending colliding paths, detours cleanly around the red obstacle, and reaches the goal; then drag the obstacle vertically to test corridor switching.",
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
        prompt:
          "Concentrate MPPI's softmax weights onto collision-free rollouts so the puck clears the obstacle and settles closely onto the goal.",
        hint: "Lower MPPI Temp $\\lambda$ well below its diffuse starting value so high-cost colliding rollouts lose weight and `MPPI Err` falls below `0.25` with zero collision.",
        check: (sim, params) => {
          const c = getComp(sim, params);
          return Number(params.mppiLambda ?? 3.2) <= 1.2 && !c.mppi.collided && c.mppi.finalErr < 0.25;
        },
        progressText: (sim, params) => {
          const c = getComp(sim, params);
          return `λ=${Number(params.mppiLambda ?? 3.2).toFixed(1)} · MPPI err=${c.mppi.finalErr.toFixed(2)} · ${c.mppi.collided ? "Collision" : "Clear"}`;
        }
      },
      takeaway:
        "Sampling-based MPPI handles non-convex obstacles and thrust limits through receding-horizon softmax weighting without needing smooth barrier gradients.",
      whyExplanation:
        "Reducing softmax temperature $\\lambda$ exponentially suppressed colliding trajectories inside $w_k \\propto \\exp(-(S_k - S_{\\min})/\\lambda)$, letting the blended thrust commit cleanly to the lowest-cost safe side. Because MPPI evaluates parallel forward rollouts directly in physics simulation, it adapts instantly whenever the obstacle moves or hard actuator limits clip thrust.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: MPPI Free-Energy Update",
        formula:
          "w_k = \\frac{\\exp\\!\\left(-\\frac{S_k - S_{\\min}}{\\lambda}\\right)}{\\sum_{j=1}^{K}\\exp\\!\\left(-\\frac{S_j - S_{\\min}}{\\lambda}\\right)}, \\qquad \\mathbf{u}_t \\leftarrow \\operatorname{clip}_{u_{\\max}}\\!\\left(\\mathbf{u}_t + \\sum_{k=1}^{K} w_k \\,\\delta\\mathbf{u}_{k,t}\\right)",
        note: "Lowering temperature $\\lambda$ concentrates importance weight onto the lowest-cost collision-free rollouts while hard clipping respects physical actuator limits $u_{\\max}$.",
        citations: ["williams2017mppi"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab07-q1-antiwindup",
      title: "Purpose of PID Anti-Windup",
      question:
        "A heavy robot arm spends `2` seconds slewing toward a distant target while its motors remain pinned at maximum torque $u_{\\max}$. What fails if the PID loop has no anti-windup protection?",
      options: [
        "Derivative gain $K_d$ reverses sign and accelerates the arm backward toward Start.",
        "The integral state keeps accumulating large error while motors cannot push harder, storing excess charge that causes huge overshoot past Goal.",
        "Phase margin $\\varphi_m$ grows to infinity whenever motor torque clips.",
        "The discrete Riccati gain matrix $K$ resets all entries to zero."
      ],
      correctIndex: 1,
      hint: "Consider what the running sum $\\int e(t)\\,dt$ keeps banking during the long stretch when $u_{\\mathrm{sat}} < u_{\\mathrm{raw}}$.",
      explanation:
        "While hardware sits saturated at $u_{\\max}$, extra integral command cannot move the arm any faster, yet the integrator keeps winding up. Once the arm finally reaches Goal, that banked charge keeps pushing past the target until back-calculation anti-windup drains $(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$.",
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
        "A PID feedback loop has un-delayed phase margin $\\varphi_m = 0.8\\text{ rad}$ and gain crossover frequency $\\omega_c = 8\\text{ rad/s}$. How much pure loop delay $\\tau_d$ consumes its entire phase margin?",
      options: [
        "$\\tau_{\\text{crit}} = 6.4\\text{ s}$, obtained by multiplying $\\varphi_m$ by $\\omega_c$.",
        "$\\tau_{\\text{crit}} = 10\\text{ ms}$, obtained by dividing $\\varphi_m$ by `80`.",
        "$\\tau_{\\text{crit}} = 0.10\\text{ s} = 100\\text{ ms}$, obtained by solving $\\omega_c \\tau_d = \\varphi_m$.",
        "$\\tau_{\\text{crit}} = 0.80\\text{ s}$, because crossover frequency $\\omega_c$ does not scale delay lag."
      ],
      correctIndex: 2,
      hint: "Solve $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$ in consistent units (radians and radians per second).",
      explanation:
        "Pure time delay $\\tau_d$ erodes phase margin by $\\omega_c \\tau_d$ radians at gain crossover. Setting $\\omega_c \\tau_{\\text{crit}} = \\varphi_m$ yields $\\tau_{\\text{crit}} = 0.8 / 8 = 0.10\\text{ s}$ (`100` ms). Stiffer loops have larger $\\omega_c$ and tolerate even less delay.",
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
        "In a DARE LQR cart-pole controller, what changes physically when you sharply raise state-error weight $Q$ while keeping effort weight $R$ fixed?",
      options: [
        "The cart stops applying thrust altogether and lets the pole fall gently.",
        "All four closed-loop Schur poles move outside the unit circle $|\\lambda| > 1$.",
        "Linear feedback automatically transforms into 64-rollout sampling MPPI.",
        "The optimal gain $K$ grows more aggressive, pulling Schur poles closer to the origin for faster correction at the cost of higher peak thrust."
      ],
      correctIndex: 3,
      hint: "Look at the quadratic cost $\\sum (\\mathbf{x}_t^\\top Q \\mathbf{x}_t + \\mathbf{u}_t^\\top R \\mathbf{u}_t)$: raising $Q$ makes tracking error much more expensive than burning thrust.",
      explanation:
        "Increasing the ratio $Q / R$ tells the Riccati solver that state deviations hurt far more than actuator effort. As a result, gain $K$ increases, pulling closed-loop poles inward toward the origin for snappier disturbance rejection while demanding larger peak motor forces.",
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
        "Why does setting MPPI temperature $\\lambda$ too high (such as $\\lambda = 3.2$) pull the green trajectory dangerously close to or straight into the red Obstacle?",
      options: [
        "Large $\\lambda$ flattens $\\exp(-(S_k - S_{\\min})/\\lambda)$ weights, giving colliding rollouts nearly as much blending weight as clean detours.",
        "Large $\\lambda$ deletes all obstacle collision terms from the cost function $S_k$.",
        "Large $\\lambda$ disables RK4 physics integration inside the trajectory rollouts.",
        "Large $\\lambda$ forces all `64` random thrust perturbations $\\delta\\mathbf{u}_k$ to zero."
      ],
      correctIndex: 0,
      hint: "Evaluate $\\exp(-\\Delta S / \\lambda)$ as $\\lambda$ grows large compared to the cost gap $\\Delta S$.",
      explanation:
        "Softmax weights decay with $(S_k - S_{\\min}) / \\lambda$. When $\\lambda$ is too large, even severe collision penalties become small after division by $\\lambda$, so unsafe rollouts receive non-trivial weight and drag the blended trajectory toward the obstacle.",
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
        "In which physical control scenario is sampling-based MPPI decisively better suited than classical PID or DARE LQR?",
      options: [
        "Regulating a single frictionless linear spring around zero with no obstacles or force constraints.",
        "Running with the lowest possible microsecond CPU footprint on a tiny 8-bit microcontroller.",
        "Navigating around non-convex obstacles with discontinuous collision costs and hard actuator limits where straight-line feedback collides.",
        "Controlling a system with `10`-second feedback lag and no forward dynamics model at all."
      ],
      correctIndex: 2,
      hint: "Compare how orange PID, blue LQR, and green MPPI behave in the arena when a solid obstacle blocks the straight path.",
      explanation:
        "PID and LQR provide lightweight, optimal local feedback near smooth equilibria. Sampling-based MPPI shines when non-convex obstacles, discontinuous contact penalties, or hard force caps require evaluating parallel alternative futures over a receding horizon.",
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
      id: "dd-intro-1-setup",
      slideId: "intro-1-setup",
      title: "Double-Integrator Plant Dynamics & Hard Actuator Saturation",
      category: "theory",
      markdown:
        "A frictionless puck or spacecraft thruster in 2D obeys Newton's second law $\\ddot{\\mathbf{x}} = \\mathbf{u} / m$, a canonical double integrator with zero natural damping [@siciliano2009; @lynch2017]. Because physical thrusters cannot deliver infinite force, commands pass through a saturation nonlinearity $\\mathbf{u}_{\\mathrm{sat}} = \\operatorname{clip}_{u_{\\max}}(\\mathbf{u})$. Continuous trajectories are stepped accurately via 4th-order Runge-Kutta (RK4) [@hairer2006] so observed overshoots reflect real control dynamics rather than solver drift.",
      formula:
        "\\dot{\\mathbf{x}} = \\mathbf{v}, \\qquad \\dot{\\mathbf{v}} = \\frac{1}{m}\\,\\operatorname{clip}_{u_{\\max}}(\\mathbf{u}), \\qquad \\mathbf{e}(t) = \\mathbf{g} - \\mathbf{x}(t)",
      citations: ["siciliano2009", "lynch2017", "hairer2006"]
    },
    {
      id: "dd-intro-2-pid-levers",
      slideId: "intro-2-pid-levers",
      title: "Second-Order PID Pole Placement and Back-Calculation Anti-Windup",
      category: "theory",
      markdown:
        "On a unit-mass double integrator without integral action, PD feedback produces the classic second-order characteristic equation $s^2 + K_d s + K_p = 0$, linking natural frequency $\\omega_n = \\sqrt{K_p}$ and damping ratio $\\zeta = K_d / (2\\sqrt{K_p})$ [@siciliano2009; @hogan1985]. Adding integral gain $K_i$ eliminates steady disturbance offsets, yet risks integrator windup under $u_{\\max}$ clipping. Back-calculation feeds $k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$ back into the integrator state to unwind excess charge automatically.",
      formula:
        "u_{\\mathrm{raw}} = K_p e + K_i I + K_d \\dot{e}, \\qquad \\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})",
      citations: ["siciliano2009", "hogan1985"]
    },
    {
      id: "dd-intro-3-delay",
      slideId: "intro-3-delay",
      title: "Frequency-Domain Phase Lag From Pure Transport Delay",
      category: "systems",
      markdown:
        "In the Laplace domain, a pure transport or compute latency $\\tau_d$ multiplies the open-loop transfer function $L(s)$ by $e^{-s\\tau_d}$ [@lynch2017; @siciliano2009]. Along the frequency axis $s = j\\omega$, this factor has unit magnitude $|e^{-j\\omega\\tau_d}| = 1$ (so gain crossover $\\omega_c$ does not move) while subtracting linear phase lag $-\\omega\\tau_d$ radians. In discrete-time robotics loops running at `50` to `500` Hz, latency acts as an $N_d = \\lfloor \\tau_d / \\Delta t \\rfloor$ ring-buffer shift on sensor state.",
      formula:
        "L_{\\mathrm{del}}(j\\omega) = L(j\\omega)\\,e^{-j\\omega\\tau_d}, \\qquad \\angle L_{\\mathrm{del}}(j\\omega_c) = \\angle L(j\\omega_c) - \\omega_c\\tau_d",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-intro-4-control-map",
      slideId: "intro-4-control-map",
      title: "Why Local Reactive Laws Fail Non-Convex Geometric Constraints",
      category: "architecture",
      markdown:
        "Linear feedback laws such as PID and LQR act strictly as gradients of a single quadratic bowl centered at the goal [@siciliano2009]. When a solid obstacle creates a non-convex forbidden region blocking the line of sight, any purely reactive linear law pushes straight into the barrier or stalls at a local saddle point. Receding-horizon planning solves a finite-horizon optimal control problem over trajectory space, enabling smooth detours around obstacles [@williams2017mppi].",
      formula:
        "\\mathbf{u}_{0:H-1}^* = \\arg\\min_{\\mathbf{u}_{0:H-1}} \\sum_{t=0}^{H-1} \\Big(c_{\\mathrm{goal}}(\\mathbf{x}_t) + c_{\\mathrm{obs}}(\\mathbf{x}_t) + \\mathbf{u}_t^\\top R\\mathbf{u}_t\\Big)",
      citations: ["siciliano2009", "williams2017mppi"]
    },
    {
      id: "dd-step-1-pid-damping-antiwindup",
      slideId: "pid-damping-antiwindup",
      title: "Impedance Interpretation of Proportional-Derivative Gains",
      category: "systems",
      markdown:
        "In physical robotics, PD gains directly define virtual mechanical impedance: $K_p$ acts as virtual spring stiffness and $K_d$ acts as virtual viscous damping [@hogan1985; @siciliano2009]. Setting $\\zeta = 1 / \\sqrt{2} \\approx 0.707$ achieves minimal settling time with under `5%` overshoot on unconstrained linear plants. When real actuators hit torque ceilings $u_{\\max}$, preserving anti-windup prevents stored integral energy from destabilizing contact transitions.",
      formula:
        "\\zeta = \\frac{K_d}{2\\sqrt{K_p}}, \\qquad M_p = \\exp\\!\\left(-\\frac{\\pi\\zeta}{\\sqrt{1 - \\zeta^2}}\\right) \\quad (0 < \\zeta < 1)",
      citations: ["hogan1985", "siciliano2009"]
    },
    {
      id: "dd-step-2-delay-phase-margin",
      slideId: "delay-phase-margin",
      title: "Nyquist Stability Criterion and the Stiffness-Latency Tradeoff",
      category: "theory",
      markdown:
        "By the Nyquist stability criterion, a minimum-phase open-loop system crosses into closed-loop instability when the Nyquist curve encircles $-1 + 0j$, meaning $|L(j\\omega_c)| = 1$ at phase $-180^\\circ$ [@lynch2017; @hairer2006]. Because $\\tau_{\\mathrm{crit}} = \\varphi_m / \\omega_c$, doubling controller bandwidth $\\omega_c$ cuts tolerable compute latency in half. This bound explains why high-stiffness robot controllers run fast low-level loops locally while slower vision-language policies run asynchronously above them.",
      formula:
        "\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d, \\qquad \\tau_{\\mathrm{crit}} = \\frac{\\varphi_m}{\\omega_c}",
      citations: ["lynch2017", "hairer2006"]
    },
    {
      id: "dd-bridge-pid-to-lqr",
      slideId: "bridge-pid-to-lqr",
      title: "Linearized Cart-Pole Dynamics & Bellman Optimality",
      category: "theory",
      markdown:
        "Linearizing the inverted pendulum around its upright equilibrium $\\theta = 0$ yields a 4-state discrete linear system $\\mathbf{x}_{t+1} = A\\mathbf{x}_t + B u_t$ with one unstable open-loop pole outside the unit circle ($|\\lambda| > 1$) [@siciliano2009; @kalman1960filter]. Dynamic programming proves the infinite-horizon optimal cost-to-go is quadratic, $V(\\mathbf{x}) = \\mathbf{x}^\\top P \\mathbf{x}$, where $P \\succ 0$ satisfies the Discrete Algebraic Riccati Equation and yields a single state-feedback matrix $K$ coordinating all four coupled states.",
      formula:
        "J = \\sum_{t=0}^\\infty \\left(\\mathbf{x}_t^\\top Q \\mathbf{x}_t + u_t^\\top R u_t\\right), \\qquad V(\\mathbf{x}) = \\mathbf{x}^\\top P \\mathbf{x}, \\qquad u_t^* = -K\\mathbf{x}_t",
      citations: ["siciliano2009", "kalman1960filter"]
    },
    {
      id: "dd-step-3-exact-dare-lqr",
      slideId: "exact-dare-lqr",
      title: "Discrete Algebraic Riccati Fixed-Point Convergence & Schur Stability",
      category: "theory",
      markdown:
        "Whenever the discrete pair $(A, B)$ is stabilizable and $(A, Q^{1/2})$ is detectable, iterating the backward Riccati recursion converges globally to the unique positive-definite stabilizing solution $P \\succ 0$ [@siciliano2009; @lynch2017; @kalman1960filter]. The resulting closed-loop matrix $A - BK$ is guaranteed Schur-stable ($\\max_i |\\lambda_i| < 1$). Raising $Q$ relative to $R$ shifts closed-loop poles inward toward the origin, accelerating disturbance rejection while demanding larger peak actuator commands.",
      formula:
        "K = (R + B^\\top P B)^{-1} B^\\top P A, \\qquad P = Q + A^\\top P A - A^\\top P B K, \\qquad \\max_i |\\lambda_i(A - BK)| < 1",
      citations: ["siciliano2009", "lynch2017", "kalman1960filter"]
    },
    {
      id: "dd-bridge-lqr-to-mppi",
      slideId: "bridge-lqr-to-mppi",
      title: "Information-Theoretic Path Integral Control (MPPI)",
      category: "architecture",
      markdown:
        "MPPI derives its softmax weighting rule from minimizing a KL-regularized free-energy objective over trajectory distributions [@williams2017mppi]. Rather than linearizing nonlinear dynamics or requiring smooth obstacle derivatives, MPPI draws $K$ perturbed control trajectories around the previous nominal plan, evaluates arbitrary non-convex costs $S_k$ via parallel forward rollouts, and computes an importance-weighted update whose sharpness is governed by inverse temperature $1/\\lambda$.",
      formula:
        "q^*(\\mathbf{U}) = \\arg\\min_q \\left\\{\\mathbb{E}_q[S(\\mathbf{U})] + \\lambda\\,KL(q \\parallel p_{\\mathrm{prior}})\\right\\} \\implies w_k \\propto \\exp\\!\\left(-\\frac{S_k - S_{\\min}}{\\lambda}\\right)",
      citations: ["williams2017mppi"]
    },
    {
      id: "dd-step-4-sampling-mppi",
      slideId: "sampling-mppi",
      title: "Effective Sample Size, Temperature Tuning & GPU Parallelism",
      category: "systems",
      markdown:
        "In practical robotics deployments, temperature $\\lambda$ governs the effective sample size $\\mathrm{ESS} = 1 / \\sum_k w_k^2$ [@williams2017mppi]. Very small $\\lambda$ collapses weight onto a single lucky rollout (causing jittery steering), whereas overly large $\\lambda$ averages colliding trajectories back into the command. Because all $K$ RK4 rollouts are completely independent, MPPI maps effortlessly onto parallel GPU kernels running hundreds or thousands of rollouts at `50+` Hz.",
      formula:
        "\\mathrm{ESS} = \\frac{1}{\\sum_{k=1}^K w_k^2} \\in [1, K], \\qquad \\mathbf{u}_t \\leftarrow \\operatorname{clip}_{u_{\\max}}\\!\\left(\\mathbf{u}_t + \\sum_{k=1}^{K} w_k\\,\\delta\\mathbf{u}_{k,t}\\right)",
      citations: ["williams2017mppi"]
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
