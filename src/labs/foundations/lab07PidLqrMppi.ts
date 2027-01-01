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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: PID, LQR & MPPI",
      body: "Imagine guiding an air-hockey puck or free-floating spacecraft across frictionless ice from **Start** $x_0$ to **Goal** $g$. Because there is zero ice friction to bleed velocity, pulling blindly toward Goal makes the puck fly straight past it. In this lab, you will explore how **PID feedback**, **LQR optimal control**, and **MPPI trajectory sampling** brake smoothly, respect actuator limits, and steer around obstacles.",
      callout: "Anti-windup PID delay instability (ωcτ ≥ φm), exact 4×4 Discrete Algebraic Riccati LQR, and 64-trajectory softmax MPPI obstacle avoidance under RK4 dynamics.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-setup",
      kicker: "Control Theory",
      title: "1. Steering a Frictionless Thruster Under Force Limits",
      body: "In this lab, you will explore how feedback controllers tame inertia, handle motor limits and sensor lag, balance an unstable upright pole, and detour around solid obstacles. The puck's 2D position $\\mathbf{x}$ obeys Newton's law $\\ddot{\\mathbf{x}} = \\operatorname{clip}_{u_{\\max}}(\\mathbf{u}) / m$, where $m$ is mass, $\\mathbf{u}$ is commanded thrust capped at hardware ceiling $u_{\\max}$, and $\\mathbf{e} = \\mathbf{g} - \\mathbf{x}$ is the **tracking error**.\n\nOn screen right now is a top-down 2D arena tracing a `3.6`-second flight integrated with 4th-order Runge-Kutta (**RK4**) so every overshoot reflects real inertia rather than solver drift. Next, we unpack the three feedback levers that bring a frictionless puck smoothly to rest.",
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
      body: "Slide 1 introduced tracking error $e = g - x$ on a frictionless puck. How do engineers pull the puck toward Goal *and* brake it smoothly on arrival? They sum three physical terms into $u_{\\mathrm{raw}} = K_p e + K_i I + K_d \\dot{e}$, called a **PID** controller.\n\n**Proportional** stiffness $K_p e$ acts like a spring pulling toward Goal, setting response speed via **natural frequency** $\\omega_n = \\sqrt{K_p}$. **Derivative** braking $K_d \\dot{e}$ acts like virtual air drag via **damping ratio** $\\zeta = K_d / (2\\sqrt{K_p})$. As a gut check, $\\zeta = 0$ swings back and forth forever, while $\\zeta \\approx 0.7$ settles briskly with minimal bounce. **Integral** state $I = \\int e\\,dt$ sums past error to erase steady offset.\n\nNow notice a real hardware limit on screen: lowering the thrust cap to $u_{\\max} = 4.0$ clips the motors during long slews. Without protection, $I$ keeps banking unused error while motors sit pinned at $u_{\\max}$, causing severe overshoot called **integrator windup**. **Back-calculation anti-windup**, $\\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$, drains excess integral charge whenever thrust clips. Next, we see what breaks even a well-damped loop when sensors arrive late.",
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
      body: "Slide 2 tuned PID assuming position and velocity arrive instantaneously. On real robots, cameras, networks, and estimators always introduce pure **feedback delay** $\\tau_d$ (in milliseconds). Like pushing a playground swing half a cycle (`180°`) late, a delayed brake arrives in time to push the puck *faster*.\n\nA semicircular **PID Delay Stability Margin** gauge has now opened on the right, spanning from `-180°` (the left instability wall) to `0°` (right). **Crossover frequency** $\\omega_c$ (rad/s) is the speed where open-loop gain crosses `1`, and **phase margin** $\\varphi_m$ (the green arc) is the angular safety cushion above `-180°` at zero delay.\n\nPure delay subtracts $\\omega_c \\tau_d$ radians from that cushion, leaving effective margin $\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d$. As a gut check, at $\\tau_d = 0$ the full cushion $\\varphi_m$ remains; past $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$, the cushion hits `0` and feedback turns unstable. Right now, `175` ms of lag has crossed `-180°` and driven the orange puck into wild ringing. Next, we see what breaks straight-line feedback even at zero delay.",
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
      body: "Slides 1 through 3 studied steering in open space, where pulling straight toward Goal works cleanly once damping and latency are tamed. Now place a solid circular red **Obstacle** directly between Start and Goal. On screen right now, dashed orange **PID** and solid blue **LQR** (optimal linear feedback) compute thrust solely from current state error relative to Goal, so both plow straight into the red hazard.\n\nOnly the solid green path curves cleanly around the obstacle, surrounded by a fan of preview trajectories from **Model Predictive Control (MPC)**. At every tick, MPC scores candidate future action sequences over a look-ahead window using $\\sum_{t=0}^{H-1} (c_{\\mathrm{goal}} + c_{\\mathrm{obs}} + \\mathbf{u}_t^\\top R\\mathbf{u}_t)$, executes only the first safe move, and re-plans.\n\nIn the guided steps ahead, you will tune PID damping under motor clipping, trigger delay-margin instability, balance a coupled 4-state inverted pendulum with exact Riccati LQR, and tune 64-rollout sampling MPPI around moving obstacles.",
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
      body: "Slide 2 introduced the damping ratio $\\zeta = K_d / (2\\sqrt{K_p})$ and back-calculation anti-windup under hardware thrust cap $u_{\\max}$. Right now, the thruster starts with high headroom ($u_{\\max} = 8.0$) and weak braking ($K_p = 14.0$, $K_d = 1.8$, $\\zeta \\approx 0.24$), so the orange puck swings visibly past Goal while the effort curve stays below the red dashed ceiling.\n\nAn engineer sees that overshoot and conjectures that restricting the hardware thrust limit $u_{\\max}$ alone will stop the puck from overshooting without retuning the PID damping ratio. Put that conjecture to the test: find a constrained hardware regime where thrust visibly saturates against the red ceiling AND the loop settles cleanly in a well-damped regime (drag `Start x₀` or `Goal g` to test longer slews).",
      tryPrompt:
        "Test whether thrust clipping alone stops overshoot, and find a visibly saturated hardware regime where the PID loop settles in a crisp, well-damped state.",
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
          "Operate the thruster under visible hardware saturation while establishing a well-damped, low-overshoot PID regime.",
        hint: "In $\\zeta = K_d / (2\\sqrt{K_p})$, how do $K_d$ and $K_p$ shape damping into the well-damped zone while a tighter force cap $u_{\\max}$ brings the orange thrust trace onto the red saturation ceiling?",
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
        "Your experiment disproved the cap-only conjecture: tightening $u_{\\max}$ clips peak acceleration yet leaves the puck oscillating unless $\\zeta = K_d / (2\\sqrt{K_p})$ is brought into the well-damped zone near `0.7`. Meanwhile, back-calculation anti-windup $\\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$ prevents stored integral error from launching the puck past Goal once motors unclip. The honest engineering tradeoff: large $K_d$ amplifies high-frequency velocity sensor noise, whereas lowering $K_p$ slows initial rise time.",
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
      body: "Step 1 tuned PID with almost zero measurement lag (`20` ms). Now the semicircular **PID Delay Stability Margin** gauge opens on the right (`-180°` instability wall on the left to `0°` on the right), starting comfortably stable at $\\tau_d = 30\\text{ ms}$ and $K_p = 18.0$ with a clear green phase-margin cushion $\\varphi_m$.\n\nA robotics engineer observes that stable `30` ms trajectory and claims that as long as derivative braking $K_d$ stays strictly positive (`3.4`), adding extra sensor latency $\\tau_d$ or stiffening proportional gain $K_p$ can only slow or sharpen settling, never trigger sustained instability. Put that claim to the test on the arena and phase-margin gauge.",
      tryPrompt:
        "Falsify the 'positive damping always stabilizes' claim by finding a delay and stiffness regime where the closed loop crosses its instability boundary.",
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
          "Drive the delayed PID feedback loop past its critical boundary so phase lag consumes the full phase margin and triggers instability.",
        hint: "In $\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d$, how do pure delay $\\tau_d$ and crossover frequency $\\omega_c$ (which rises with stiffness $K_p$) combine to push the gauge needle past `-180°`?",
        check: (sim, params) => getComp(sim, params).pidMargin.unstable,
        progressText: (sim, params) => {
          const m = getComp(sim, params).pidMargin;
          return `τd=${Number(params.tauMs ?? 30)} ms · τ_crit=${m.tauCritMs.toFixed(0)} ms · Margin=${m.effMarginDeg.toFixed(1)}°`;
        }
      },
      microCheck: {
        question:
          "A robot loop runs stably at camera latency $\\tau_d = 80\\text{ ms}$ with crossover frequency $\\omega_c = 5\\text{ rad/s}$ and un-delayed phase margin $\\varphi_m = 0.60\\text{ rad}$. An engineer stiffens the controller so $\\omega_c$ doubles to $10\\text{ rad/s}$ (keeping $\\varphi_m = 0.60\\text{ rad}$ and $\\tau_d = 80\\text{ ms}$) to get faster tracking. What happens to stability?",
        options: [
          "The loop turns unstable because delay phase lag doubles to $\\omega_c \\tau_d = 0.80\\text{ rad} > \\varphi_m = 0.60\\text{ rad}$, crossing `-180°`.",
          "The loop stays safely stable because $\\tau_d = 80\\text{ ms}$ did not increase.",
          "The loop becomes twice as stable because higher crossover frequency $\\omega_c$ outruns the `80` ms latency.",
          "Effective phase margin drops only to $0.20\\text{ rad}$ because delay lag scales as $\\sqrt{\\omega_c}\\,\\tau_d$."
        ],
        correctIndex: 0,
        hint: "Compute the delay phase lag $\\omega_c \\tau_d$ in radians (with $\\tau_d = 0.08\\text{ s}$) before and after doubling $\\omega_c$, then compare against $\\varphi_m = 0.60\\text{ rad}$?",
        explanation:
          "Before stiffening, $\\omega_c \\tau_d = 5 \\times 0.08 = 0.40\\text{ rad} < 0.60\\text{ rad}$, leaving a healthy `0.20` rad margin. Doubling $\\omega_c$ to $10\\text{ rad/s}$ doubles delay lag to $0.80\\text{ rad} > 0.60\\text{ rad}$, pushing phase past `-180°` and destabilizing the loop even at identical latency."
      },
      takeaway:
        "Pure feedback latency $\\tau_d$ subtracts $\\omega_c \\tau_d$ radians of phase margin, destabilizing the loop as soon as $\\omega_c \\tau_d \\ge \\varphi_m$.",
      whyExplanation:
        "Crossing $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$ proved that positive derivative gain cannot save a loop whose phase lag exceeds `180°`: delayed braking pushes in phase with velocity and pumps energy into growing oscillations. The inverse law $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$ exposes a core robotics architecture tradeoff: stiff, fast inner loops tolerate far less latency, which is why torque control runs locally at kilohertz rates while slower vision-language policies run asynchronously above them.",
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
          body: "Steps 1 and 2 tuned a single PID loop where thrust pushes directly along the same axis as error. Balancing a broomstick upright on your palm is harder. This **Cart-Pole** plant couples four states: cart position $x$, cart speed $\\dot{x}$, pole tilt $\\theta$, and tilt speed $\\dot{\\theta}$. Accelerating the cart right tips the pole left, making separate PID loops fragile.\n\n**LQR (Linear Quadratic Regulator)** coordinates all four states at once by minimizing $\\sum_t (\\mathbf{x}_t^\\top Q \\mathbf{x}_t + u_t^\\top R u_t)$ (with $R = 0.25$ fixed here). Solving the **Discrete Algebraic Riccati Equation (DARE)** to residual $< 10^{-11}$ yields the optimal state-feedback matrix $K$ ($u = -K\\mathbf{x}$).\n\nLook at the right unit circle. Each discrete tick multiplies eigenmodes by $\\lambda_i$, so placing all four purple closed-loop **Schur poles** $\\lambda_i$ of $A - BK$ strictly inside $|\\lambda_i| < 1$ guarantees every perturbation decays toward zero. Next, you will test this coupled controller live.",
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
      body: "Right now the workspace starts on the flat `2D Thruster` plant, where the puck has no unstable upright equilibrium. Unlike that flat puck, an inverted pendulum possesses an open-loop pole strictly outside the unit circle ($|\\lambda| > 1$).\n\nA student doubts that a single static linear gain $u = -K\\mathbf{x}$ can catch a falling pole and track a moving cart target simultaneously without oscillating out of control. Engage the coupled inverted-pendulum plant to test whether the `4×4` Riccati solver pulls all four closed-loop Schur poles inside $|\\lambda| < 1$, then vary **LQR State Weight** $Q$ and drag `Goal g` or `Start x₀` to observe how pole placement trades tracking speed against motor effort.",
      tryPrompt:
        "Engage the coupled inverted-pendulum plant to test whether exact DARE feedback stabilizes all four states inside the unit circle, then probe how state weight $Q$ reshapes pole locations.",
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
          "Activate the coupled Cart-Pole Riccati controller and verify upright Schur stability with all four closed-loop poles inside $|\\lambda| < 1$.",
        hint: "Which **Dynamics View** tests the 4-state inverted pendulum, and where on the right complex unit circle must all four purple eigenvalues of $A - BK$ sit to guarantee decay?",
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
          "For a discrete-time closed-loop system $\\mathbf{x}_{t+1} = (A - BK)\\mathbf{x}_t$, a student sees one real eigenvalue at $\\lambda_1 = -0.85$ and another at $\\lambda_2 = +1.05$, and claims $\\lambda_1$ is unstable because it is negative while $\\lambda_2$ is safe because it is positive. What is wrong with their claim?",
        options: [
          "Discrete stability depends on magnitude $|\\lambda_i| < 1$: $(-0.85)^t$ decays cleanly (with alternating sign), whereas $(+1.05)^t$ grows exponentially without bound.",
          "Both $\\lambda_1$ and $\\lambda_2$ are stable because only complex eigenvalues with nonzero imaginary parts can blow up.",
          "Only $\\mathrm{Re}(\\lambda_i) < 0$ matters in discrete time, just like continuous-time Laplace poles.",
          "Every discrete-time LQR pole must equal exactly $+1.0$ to conserve energy."
        ],
        correctIndex: 0,
        hint: "Evaluate $\\lambda_1^t = (-0.85)^t$ versus $\\lambda_2^t = (+1.05)^t$ as discrete step count $t$ grows large: which magnitude shrinks toward zero and which diverges?",
        explanation:
          "In discrete time, modes evolve as $\\lambda_i^t$, so stability is the unit-disk Schur condition $|\\lambda_i| < 1$ rather than the left half-plane $\\mathrm{Re}(\\lambda) < 0$. Thus $\\lambda_1 = -0.85$ decays geometrically (alternating sign each tick), while $\\lambda_2 = +1.05$ blows up exponentially."
      },
      takeaway:
        "Solving the `4×4` Discrete Algebraic Riccati Equation yields an optimal coupled gain $K$ placing every closed-loop Schur pole inside $|\\lambda_i| < 1$.",
      whyExplanation:
        "Activating the coupled Cart-Pole confirmed that one optimal gain matrix $K = (R + B^\\top P B)^{-1} B^\\top P A$ simultaneously coordinates cart position and upright lean, pulling every discrete pole strictly inside $|\\lambda_i| < 1$. Raising state weight $Q$ relative to $R$ draws poles closer to the origin for faster disturbance rejection at higher peak motor force. The honest tradeoff: DARE LQR relies on a linear approximation near $\\theta \\approx 0$ and ignores hard thrust limits or non-convex obstacles, which motivates sampling MPC next.",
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
          body: "Step 3's DARE LQR excels near a smooth linear equilibrium, yet real robots face **non-convex** hazards where safe routes split into separate corridors above and below a solid obstacle. Straight-line PID and LQR crash straight through the red disk. **Model Predictive Control (MPC)** avoids this by optimizing a sequence of future moves over a look-ahead horizon, executing only the **first** command, re-measuring, and re-planning.\n\n**MPPI (Model Predictive Path Integral)** runs MPC without needing smooth obstacle gradients. Each tick, an RK4 simulator rolls out $K = 64$ randomly perturbed thrust sequences, scores each rollout's goal miss plus collision penalty $S_k$, and blends them with softmax weights $w_k \\propto \\exp(-(S_k - S_{\\min})/\\lambda)$.\n\nHere **temperature** $\\lambda$ sets how sharply MPPI favors low-cost paths (green = high weight, gray = penalized). Do a quick gut check: as $\\lambda \\to \\infty$, every exponent approaches `0`, giving crashing and safe paths nearly equal weight! Next, you will test how $\\lambda$ governs obstacle avoidance.",
          callout:
            "Thin green curves carry high softmax weight $w_k$ while faint gray curves hit the obstacle; temperature $\\lambda$ controls how sharply MPPI favors safe paths.",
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
      body: "On screen right now, orange PID and blue LQR cut straight through the red Obstacle, and at starting temperature $\\lambda = 3.2$ even green MPPI struggles to clear the hazard cleanly and reach Goal.\n\nA teammate sees colliding gray trajectories near the obstacle and argues that raising **MPPI Temp** $\\lambda$ even higher will encourage wider exploration and produce a cleaner detour. Put that claim to the test by exploring $\\lambda$ to find a regime where green MPPI clears the obstacle cleanly and settles closely onto Goal, then drag the red **Obstacle** vertically to observe real-time corridor switching.",
      tryPrompt:
        "Falsify the 'higher temperature detours better' claim by finding an MPPI temperature regime that clears the obstacle cleanly and settles onto Goal, then drag the obstacle vertically.",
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
          "Find an MPPI softmax temperature regime that clears the red obstacle cleanly and guides the puck tightly onto the goal.",
        hint: "In $w_k \\propto \\exp(-(S_k - S_{\\min}) / \\lambda)$, how does changing $\\lambda$ affect the blending weight given to high-cost colliding rollouts ($S_k \\gg S_{\\min}$) relative to the best safe detour?",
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
        "Your experiment refuted the higher-temperature conjecture: lowering $\\lambda$ sharpens the exponential penalty inside $w_k \\propto \\exp(-(S_k - S_{\\min})/\\lambda)$, suppressing colliding rollouts so the blended thrust commits cleanly to the lowest-cost open corridor and adapts instantly when the obstacle moves. The honest systems tradeoff: setting $\\lambda$ excessively tiny collapses effective sample size ($\\mathrm{ESS} \\to 1$) onto a single noisy rollout and induces jitter, and simulating $K$ parallel rollouts per tick requires far more compute than microsecond PID or LQR.",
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
      title: "Diagnosing PID Integrator Windup",
      question:
        "A heavy robot arm spends `2` seconds slewing toward a distant target while its motors remain pinned at maximum torque $u_{\\max}$. Why does a plain PID loop without back-calculation anti-windup suffer severe overshoot when it finally reaches Goal?",
      options: [
        "Proportional gain $K_p$ drops to zero during saturation, causing the arm to coast freely past Goal.",
        "The integral state $I = \\int e\\,dt$ keeps accumulating large error while motors cannot push harder, storing excess charge that keeps driving torque past Goal even after error flips sign.",
        "Derivative damping $K_d$ reverses sign under saturation and accelerates the arm forward.",
        "Back-calculation anti-windup permanently disables $K_i$ after the first clipped step, leaving zero steady-state accuracy."
      ],
      correctIndex: 1,
      hint: "While $u_{\\mathrm{sat}}$ sits capped at $u_{\\max} < u_{\\mathrm{raw}}$ for `2` full seconds, what keeps happening to the running integral $\\int e(t)\\,dt$ without the $k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$ drain term?",
      explanation:
        "During sustained saturation, extra integral command cannot accelerate the arm faster than $u_{\\max}$, yet the unprotected integrator keeps winding up. Once the arm crosses Goal, that banked charge takes a long time to unwind, causing huge overshoot unless back-calculation drains $(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$."
      ,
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
        "A PID feedback loop has un-delayed phase margin $\\varphi_m = 0.80\\text{ rad}$ and gain crossover frequency $\\omega_c = 8.0\\text{ rad/s}$. How much pure loop delay $\\tau_d$ consumes its entire phase margin?",
      options: [
        "$\\tau_{\\text{crit}} = 6.4\\text{ s}$, obtained by multiplying $\\varphi_m$ by $\\omega_c$.",
        "$\\tau_{\\text{crit}} = 10\\text{ s}$, obtained by dividing $\\omega_c$ by $\\varphi_m$.",
        "$\\tau_{\\text{crit}} = 0.10\\text{ s} = 100\\text{ ms}$, obtained by solving $\\omega_c \\tau_d = \\varphi_m$.",
        "$\\tau_{\\text{crit}} = 0.80\\text{ s}$, because pure time delay erodes `1` rad per second regardless of $\\omega_c$."
      ],
      correctIndex: 2,
      hint: "Setting effective phase margin $\\varphi_m - \\omega_c \\tau_{\\text{crit}} = 0$ in consistent units (rad and rad/s), what is $\\tau_{\\text{crit}} = \\varphi_m / \\omega_c$?",
      explanation:
        "Pure time delay $\\tau_d$ subtracts $\\omega_c \\tau_d$ radians of phase at gain crossover $\\omega_c$. Solving $8.0\\,\\tau_{\\text{crit}} = 0.80$ gives $\\tau_{\\text{crit}} = 0.10\\text{ s} = 100\\text{ ms}$; stiffer loops have larger $\\omega_c$ and tolerate even less lag."
      ,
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
      title: "LQR Scaling Invariance vs. Q/R Ratio",
      question:
        "An engineer doubles BOTH LQR weights simultaneously ($Q \\to 2Q$ and $R \\to 2R$) expecting the optimal Cart-Pole gain matrix $K$ to double, while a second engineer raises only $Q$ with $R$ fixed. What actually happens in each case?",
      options: [
        "Doubling both $Q$ and $R$ doubles gain $K$ and halves settling time.",
        "Raising only $Q$ pushes all four closed-loop Schur poles outside the unit circle $|\\lambda| > 1$.",
        "Doubling both $Q$ and $R$ cuts gain $K$ in half while raising $Q$ alone leaves $K$ unchanged.",
        "Doubling both $Q$ and $R$ leaves $K$ completely unchanged (it only multiplies the total objective by `2`), whereas raising $Q$ relative to $R$ increases $K$ and pulls Schur poles inward at higher peak thrust."
      ],
      correctIndex: 3,
      hint: "Factor the scalar `2` outside $J = \\sum_t (\\mathbf{x}_t^\\top (2Q) \\mathbf{x}_t + u_t^\\top (2R) u_t)$: does multiplying a cost function by a positive constant change its minimizer $u_t^* = -K\\mathbf{x}_t$?",
      explanation:
        "Because $2J(\\mathbf{u})$ has the exact same minimizing policy as $J(\\mathbf{u})$, scaling $Q$ and $R$ together leaves $K$ identical (only $P$ doubles). Only changing the relative ratio $Q / R$ shifts the optimal tradeoff: raising $Q$ with $R$ fixed increases $K$, pulling Schur poles closer to the origin at the cost of higher peak thrust."
      ,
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
      title: "Quantitative Softmax Weighting in MPPI",
      question:
        "In 64-rollout MPPI, the best safe detour has cost $S_{\\min} = 10$ while a colliding rollout has cost $S_{\\text{hit}} = 20$. How does the colliding rollout's relative unnormalized weight $\\exp(-(S_{\\text{hit}} - S_{\\min})/\\lambda)$ compare at $\\lambda = 1.0$ versus $\\lambda = 10.0$?",
      options: [
        "At $\\lambda = 1.0$ its weight is $e^{-10} \\approx 4.5 \\times 10^{-5}$ (virtually ignored), whereas at $\\lambda = 10.0$ its weight rises to $e^{-1} \\approx 0.37$, blending the colliding path heavily into the thrust command.",
        "At $\\lambda = 1.0$ its weight is $e^{-1} \\approx 0.37$, whereas at $\\lambda = 10.0$ its weight drops to $e^{-10} \\approx 4.5 \\times 10^{-5}$.",
        "Both temperatures give identical weight because subtracting $S_{\\min}$ cancels $\\lambda$ out of the softmax.",
        "At $\\lambda = 10.0$ the weight turns negative, actively repelling the puck away from the obstacle."
      ],
      correctIndex: 0,
      hint: "Substitute $\\Delta S = S_{\\text{hit}} - S_{\\min} = 10$ into $\\exp(-\\Delta S / \\lambda)$ for $\\lambda = 1.0$ versus $\\lambda = 10.0$?",
      explanation:
        "With cost gap $\\Delta S = 10$, $\\lambda = 1.0$ suppresses the collision by $e^{-10} \\approx 0.000045$, keeping the blended command cleanly on safe paths. Raising $\\lambda$ to `10.0` shrinks $\\Delta S / \\lambda$ to `1`, giving colliding trajectories weight $e^{-1} \\approx 0.37$ and pulling the robot toward the hazard."
      ,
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
      title: "Matching Control Architecture to Constraints",
      question:
        "A robot must steer across a cluttered room with hard actuator limits $u_{\\max}$ and discontinuous obstacle collision penalties, using an onboard GPU that can simulate `64` rollouts per tick. Why does sampling MPPI outperform both PID and DARE LQR here, and what is its main tradeoff?",
      options: [
        "MPPI guarantees infinite phase margin under arbitrary feedback latency $\\tau_d$ while using less CPU than PID.",
        "MPPI linearizes obstacles into a `4×4` Riccati matrix so it never needs a forward dynamics simulator.",
        "MPPI evaluates non-convex collision costs and hard thrust caps directly over parallel receding-horizon rollouts without needing smooth gradients, trading much higher compute per tick than PID or LQR.",
        "MPPI requires zero dynamics model and discovers obstacle locations only after colliding with them."
      ],
      correctIndex: 2,
      hint: "Contrast what PID/LQR assume about the cost landscape (quadratic, unconstrained) against how MPPI evaluates non-convex obstacles and what hardware resource those `64` rollouts demand?",
      explanation:
        "PID and DARE LQR optimize local quadratic tracking around an equilibrium and cut straight into non-convex obstacles. MPPI optimizes arbitrary discontinuous costs and hard actuator caps directly through parallel forward rollouts, at the cost of significantly higher per-step simulation compute and dependence on a reasonably accurate forward model."
      ,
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
      slideIds: ["intro-0-overview", "intro-1-setup"],
      title: "Double-Integrator Plant Dynamics, Time-Optimal Bang-Bang & Saturation",
      category: "theory",
      markdown:
        "A frictionless 2D thruster obeys $\\ddot{\\mathbf{x}} = \\operatorname{clip}_{u_{\\max}}(\\mathbf{u}) / m$, a marginally stable double integrator with two open-loop poles at $s = 0$ [@siciliano2009; @lynch2017]. Under a hard thrust bound $|u| \\le u_{\\max}$, Pontryagin's maximum principle shows that the minimum-time maneuver is a **bang-bang** switching curve (full acceleration to the midpoint, then full reverse braking). Continuous dynamics are integrated with 4th-order RK4 [@hairer2006] so observed overshoots reflect real inertial control physics rather than numerical energy drift.",
      formula:
        "\\dot{\\mathbf{x}} = \\mathbf{v}, \\qquad \\dot{\\mathbf{v}} = \\frac{1}{m}\\,\\operatorname{clip}_{u_{\\max}}(\\mathbf{u}), \\qquad \\mathbf{e}(t) = \\mathbf{g} - \\mathbf{x}(t)",
      citations: ["siciliano2009", "lynch2017", "hairer2006"]
    },
    {
      id: "dd-intro-2-pid-levers",
      slideId: "intro-2-pid-levers",
      title: "Second-Order PID Pole Placement, Derivative Kick & Anti-Windup",
      category: "theory",
      markdown:
        "On a unit-mass double integrator, PD feedback yields the characteristic polynomial $s^2 + K_d s + K_p = 0$, setting $\\omega_n = \\sqrt{K_p}$ and $\\zeta = K_d / (2\\sqrt{K_p})$ [@siciliano2009; @hogan1985]. Adding integral action $K_i$ increases system type to eliminate constant disturbance bias, yet introduces a third pole that reduces phase margin and risks windup under $u_{\\max}$ clipping. Production PID controllers pair back-calculation anti-windup $\\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})$ with a low-pass filtered derivative on measured velocity ($-K_d \\dot{x}$) to prevent **derivative kick** on step goal changes.",
      formula:
        "u_{\\mathrm{raw}} = K_p e + K_i I + K_d \\dot{e}, \\qquad \\dot{I} = e + k_{\\mathrm{aw}}(u_{\\mathrm{sat}} - u_{\\mathrm{raw}})",
      citations: ["siciliano2009", "hogan1985"]
    },
    {
      id: "dd-intro-3-delay",
      slideId: "intro-3-delay",
      title: "Infinite-Dimensional Spectrum of Pure Transport Delay exp(-s τd)",
      category: "systems",
      markdown:
        "In the Laplace domain, pure compute or sensor latency $\\tau_d$ multiplies the open-loop transfer function $L(s)$ by the transcendental factor $e^{-s\\tau_d}$ [@lynch2017; @siciliano2009]. Along $s = j\\omega$, $|e^{-j\\omega\\tau_d}| = 1$ leaves gain crossover $\\omega_c$ untouched while subtracting linear phase $-\\omega\\tau_d$ radians; unlike a rational pole, $e^{-s\\tau_d}$ has infinitely many poles (often approximated via Padé rational functions with right-half-plane non-minimum-phase zeros). In discrete robotics loops, latency acts as an $N_d = \\lfloor \\tau_d / \\Delta t \\rfloor$ ring-buffer delay, motivating Smith predictors or action chunking.",
      formula:
        "L_{\\mathrm{del}}(j\\omega) = L(j\\omega)\\,e^{-j\\omega\\tau_d}, \\qquad e^{-s\\tau_d} \\approx \\frac{1 - s\\tau_d / 2}{1 + s\\tau_d / 2}",
      citations: ["lynch2017", "siciliano2009"]
    },
    {
      id: "dd-intro-4-control-map",
      slideId: "intro-4-control-map",
      title: "Why Local Reactive Laws Fail Non-Convex Geometric Constraints",
      category: "architecture",
      markdown:
        "Unconstrained PID and LQR act as linear feedback on a single convex quadratic Lyapunov bowl centered at $\\mathbf{g}$ [@siciliano2009]. Inserting a circular obstacle creates a non-convex free space with two distinct homotopy classes (passing above versus below); even artificial potential fields that add local repulsive gradients suffer zero-gradient saddle traps directly behind the obstacle. Receding-horizon optimal control optimizes directly over finite trajectory sequences, enabling globally clean detours around hazards [@williams2017mppi].",
      formula:
        "\\mathbf{u}_{0:H-1}^* = \\arg\\min_{\\mathbf{u}_{0:H-1}} \\sum_{t=0}^{H-1} \\Big(c_{\\mathrm{goal}}(\\mathbf{x}_t) + c_{\\mathrm{obs}}(\\mathbf{x}_t) + \\mathbf{u}_t^\\top R\\mathbf{u}_t\\Big)",
      citations: ["siciliano2009", "williams2017mppi"]
    },
    {
      id: "dd-step-1-pid-damping-antiwindup",
      slideId: "pid-damping-antiwindup",
      title: "Impedance Control, Percent Overshoot & Actuator Saturation Limits",
      category: "systems",
      markdown:
        "In manipulation robotics, PD gains specify virtual mechanical impedance: $K_p$ is virtual spring stiffness and $K_d$ is virtual viscous damping [@hogan1985; @siciliano2009]. On an unconstrained linear second-order plant, $\\zeta = 1/\\sqrt{2} \\approx 0.707$ achieves under `4.3%` peak overshoot $M_p = \\exp(-\\pi\\zeta / \\sqrt{1 - \\zeta^2})$. Under tight saturation $u_{\\max}$, the effective braking deceleration caps at $u_{\\max}/m$, meaning large initial velocities require earlier braking and fast anti-windup time constants ($k_{\\mathrm{aw}} \\approx 1/\\sqrt{T_i T_d}$) to avoid secondary rebounds.",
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
        "By the Nyquist criterion, an open-loop stable system becomes closed-loop unstable when $L(j\\omega)e^{-j\\omega\\tau_d}$ encircles $-1 + 0j$, occurring first at gain crossover $|L(j\\omega_c)| = 1$ once $\\omega_c \\tau_d = \\varphi_m$ [@lynch2017; @hairer2006]. Note a vital systems consequence: doubling loop bandwidth $\\omega_c$ cuts maximum tolerable latency $\\tau_{\\mathrm{crit}} = \\varphi_m / \\omega_c$ in half. This fundamental bound drives hierarchical robotics architectures, pairing high-bandwidth `500-1000` Hz local PD/impedance controllers with slower `5-30` Hz asynchronous vision-language planners.",
      formula:
        "\\phi_{\\mathrm{eff}} = \\varphi_m - \\omega_c \\tau_d, \\qquad \\tau_{\\mathrm{crit}} = \\frac{\\varphi_m}{\\omega_c}",
      citations: ["lynch2017", "hairer2006"]
    },
    {
      id: "dd-bridge-pid-to-lqr",
      slideId: "bridge-pid-to-lqr",
      title: "Linearized Cart-Pole Non-Minimum-Phase Dynamics & Bellman Optimality",
      category: "theory",
      markdown:
        "Linearizing the inverted pendulum around $\\theta = 0$ yields a 4-state system $\\mathbf{x}_{t+1} = A\\mathbf{x}_t + B u_t$ that is both open-loop unstable ($|\\lambda| > 1$) and **non-minimum phase**: to move the cart right while staying upright, the controller must first accelerate *left* briefly to lean the pole rightward [@siciliano2009; @kalman1960filter]. Bellman's principle of optimality proves the infinite-horizon value function is quadratic $V(\\mathbf{x}) = \\mathbf{x}^\\top P \\mathbf{x}$, where $P \\succ 0$ solves the DARE and automatically encodes this counter-steering coupling inside one matrix $K$.",
      formula:
        "J = \\sum_{t=0}^\\infty \\left(\\mathbf{x}_t^\\top Q \\mathbf{x}_t + u_t^\\top R u_t\\right), \\qquad V(\\mathbf{x}) = \\mathbf{x}^\\top P \\mathbf{x}, \\qquad u_t^* = -K\\mathbf{x}_t",
      citations: ["siciliano2009", "kalman1960filter"]
    },
    {
      id: "dd-step-3-exact-dare-lqr",
      slideId: "exact-dare-lqr",
      title: "Discrete Riccati Convergence, Robustness Margins & LQG Caveats",
      category: "theory",
      markdown:
        "When $(A, B)$ is stabilizable and $(A, Q^{1/2})$ is detectable, backward Riccati iteration converges globally to the unique positive-definite stabilizing solution $P \\succ 0$, guaranteeing Schur stability $\\max_i |\\lambda_i(A - BK)| < 1$ [@siciliano2009; @lynch2017; @kalman1960filter]. Continuous-time state-feedback LQR enjoys a famous `60°` phase margin and infinite upward gain margin; in discrete time (or when pairing LQR with a Kalman state observer in LQG), those margins shrink as $\\Delta t$ grows and can vanish without loop transfer recovery.",
      formula:
        "K = (R + B^\\top P B)^{-1} B^\\top P A, \\qquad P = Q + A^\\top P A - A^\\top P B K, \\qquad \\max_i |\\lambda_i(A - BK)| < 1",
      citations: ["siciliano2009", "lynch2017", "kalman1960filter"]
    },
    {
      id: "dd-bridge-lqr-to-mppi",
      slideId: "bridge-lqr-to-mppi",
      title: "Information-Theoretic Path Integral Control (MPPI) & Free Energy",
      category: "architecture",
      markdown:
        "MPPI derives its exponential weighting from minimizing a KL-regularized variational free energy over control sequence distributions $q(\\mathbf{U})$ relative to a Gaussian sampling prior $p_{\\mathrm{prior}}$ [@williams2017mppi]. Setting the first variation to zero yields the optimal Gibbs density $q^*(\\mathbf{U}) \\propto p_{\\mathrm{prior}}(\\mathbf{U})\\exp(-S(\\mathbf{U})/\\lambda)$, and importance sampling from $p_{\\mathrm{prior}}$ produces the exact softmax update without differentiating through discontinuous contact dynamics or obstacle indicators.",
      formula:
        "q^*(\\mathbf{U}) = \\arg\\min_q \\left\\{\\mathbb{E}_q[S(\\mathbf{U})] + \\lambda\\,KL(q \\parallel p_{\\mathrm{prior}})\\right\\} \\implies w_k \\propto \\exp\\!\\left(-\\frac{S_k - S_{\\min}}{\\lambda}\\right)",
      citations: ["williams2017mppi"]
    },
    {
      id: "dd-step-4-sampling-mppi",
      slideId: "sampling-mppi",
      title: "Effective Sample Size, Bimodal Tie Pathology & GPU Parallelism",
      category: "systems",
      markdown:
        "In deployment, temperature $\\lambda$ governs the effective sample size $\\mathrm{ESS} = 1 / \\sum_k w_k^2 \\in [1, K]$ [@williams2017mppi]. Too-small $\\lambda$ collapses $\\mathrm{ESS} \\to 1$ onto one noisy rollout (causing control chattering), whereas overly large $\\lambda$ averages colliding trajectories back in. Notice a subtle pathology when an obstacle sits dead-center: if upper and lower corridors score identically, unimodal Gaussian MPPI can momentarily average both winning modes straight into the obstacle until symmetry breaks. Because all $K$ RK4 rollouts are embarrassingly parallel, GPU kernels execute thousands of trajectories at `50+` Hz.",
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
