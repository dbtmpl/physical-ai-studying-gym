import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  const pad = 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(180, safe.w - pad * 2);
  const h = Math.max(180, safe.h - pad * 2);

  const gap = 12;
  const hasRight = layers.margin || layers.poles;
  const bothRight = layers.margin && layers.poles;
  const stackRight = hasRight && (safe.w < 580 || safe.w < safe.h * 0.95);

  let mainPanel = { x: x0, y: y0, w, h };
  let marginPanel = { x: x0, y: y0, w, h };
  let darePanel = { x: x0, y: y0, w, h };

  if (hasRight && stackRight) {
    const topH = Math.max(120, Math.round((h - gap) * 0.54));
    const remH = Math.max(96, h - topH - gap);
    mainPanel = { x: x0, y: y0, w, h: topH };
    const botY = y0 + topH + gap;
    if (bothRight) {
      const mH = Math.max(64, Math.round((remH - gap) * 0.5));
      marginPanel = { x: x0, y: botY, w, h: mH };
      darePanel = { x: x0, y: botY + mH + gap, w, h: Math.max(64, remH - mH - gap) };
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
  const uMax = Number(params.uMax ?? 6.0);
  const svgW = 264;
  const svgH = 92;
  const padL = 26;
  const padR = 8;
  const padT = 14;
  const padB = 18;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const toPath = (arr: number[]) =>
    arr
      .filter((_, i) => i % 2 === 0)
      .map((u, idx, sub) => {
        const px = padL + (idx / Math.max(1, sub.length - 1)) * plotW;
        const py = padT + (1 - clamp(u / Math.max(1, uMax * 1.08), 0, 1)) * plotH;
        return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");

  const uMaxY = padT + (1 - clamp(uMax / Math.max(1, uMax * 1.08), 0, 1)) * plotH;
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
          { x: padL - 3, y: uMaxY + 3, textAnchor: "end", fontSize: 8, fill: PALETTE.red },
          uMax.toFixed(0)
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
        h("span", null, `DARE res: ${comp.dare.residual.toExponential(1)}`),
        h("span", { style: { textAlign: "right" } }, `max|λ|: ${comp.dare.maxEigMag.toFixed(4)}`),
        h("span", null, `K_pos: ${comp.dare.K[0][0].toFixed(2)}`),
        h("span", { style: { textAlign: "right" } }, `K_vel: ${comp.dare.K[0][2].toFixed(2)}`)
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
      id: "intro-1-hook",
      kicker: "Control Theory",
      title: "Steering Physical Systems Under Real-World Limits",
      body: "Real robots and autonomous vehicles face three harsh physical limits together: actuators saturate at maximum thrust, sensor and compute delays erode feedback stability, and obstacles block straight paths. Comparing classical PID and optimal LQR against sampling-based MPC reveals how each control law handles real constraints.",
      callout: "Orange PID and blue LQR aim straight through the red obstacle, while green MPPI samples 64 futures to detour cleanly.",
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
      hudIndices: [],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-gauges",
      kicker: "Visual Guide",
      title: "Reading Delay Margins, Schur Poles, and Rollouts",
      body: "The left arena animates live trajectories amid faint green MPPI rollout candidates. On the right, the top arc shows how much phase margin remains before feedback delay causes oscillation, and the bottom unit circle tracks whether closed-loop eigenvalues stay safely damped.",
      callout: "Crossing the delay margin or stepping outside the unit disk turns stable feedback into growing oscillation.",
      presetPatch: {
        plantMode: "thruster2d",
        kp: 18.0,
        ki: 2.4,
        kd: 3.4,
        tauMs: 140,
        uMax: 8.0,
        obsR: 0.22,
        lqrQ: 8.0,
        lqrR: 0.25,
        mppiLambda: 1.1
      },
      visibleLayers: ["arena", "margin", "poles"],
      canvasStage: "mppi-all",
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.56, ny: 0.50 }
    },
    {
      id: "intro-3-cartpole",
      kicker: "Balance Control",
      title: "Balancing an Inverted Pendulum With DARE LQR",
      body: "In Cart-Pole mode, a discrete Riccati solver balances an unstable upright pole on a sliding cart under force limits and sensor delay. The right plot confirms that optimal state feedback pulls all four closed-loop eigenvalues inside the unit circle.",
      callout: "A green bob signals the pole is upright and balanced while every closed-loop pole sits inside |λ| < 1.",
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
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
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
      body: "Let's begin inside the 2D arena with classical PID (Proportional-Integral-Derivative) control. Spring gain Kp pulls toward Goal, derivative damping Kd slows overshoot, and anti-windup bleeds off integral buildup when thrust hits ceiling u_max. Lower u_max or raise Kd on the orange path to watch clamping and damping tame overshoot.",
      tryPrompt: "Lower u_max ≤ 4.0 to see actuator saturation, or raise Kd to boost damping ζ ≥ 0.65.",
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
      visibleControls: ["uMax", "kd", "kp"],
      visibleLayers: ["arena"],
      canvasStage: "pid-arena",
      focusHandles: ["start", "goal"],
      hudIndices: [0, 1, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reduce Actuator Limit u_max ≤ 4.0 to trigger clamping, OR tune Kd so damping ratio ζ ≥ 0.65.",
        check: (sim, params) => {
          const uMax = Number(params.uMax ?? 8.0);
          const comp = getComp(sim, params);
          return uMax <= 4.0 || comp.pidMargin.zeta >= 0.65;
        },
        progressText: (sim, params) => {
          const c = getComp(sim, params);
          return `u_max=${Number(params.uMax ?? 8).toFixed(1)} · ζ=${c.pidMargin.zeta.toFixed(2)} · sat=${c.pid.saturatedSteps} steps`;
        }
      },
      takeaway: "Derivative gain Kd sets damping ratio ζ while back-calculation anti-windup stops integral overshoot during u_max saturation.",
      whyExplanation:
        "Clamping actuator authority or raising derivative damping showed the two levers every physical controller must respect: never command impossible forces without unwinding the integrator, and match velocity damping to stiffness. Without anti-windup, saturated robots overshoot wildly once they reach their target.",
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
      body: "Step 1 tuned PID assuming instant sensor readings. What happens when measurement or compute latency τd delays feedback? Phase margin φm measures how much angular lag the loop can absorb before corrective pushes arrive late and amplify oscillations. Raise Feedback Delay τd and watch the right gauge fill until the orange path rings.",
      tryPrompt: "Increase Feedback Delay τd past τ_crit in the right gauge to push PID into oscillation.",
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
      focusHandles: ["start"],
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
          "τd ≥ ζ / ωn regardless of crossover frequency ωc"
        ],
        correctIndex: 0,
        hint: "Phase margin φm already measures the angular buffer above -180° at |L(jωc)| = 1.",
        explanation:
          "Phase margin φm is already the distance above -180° at |L(jωc)| = 1, so subtracting ωc τd hits the -180° Nyquist point as soon as ωc τd = φm."
      },
      takeaway: "Pure feedback delay τd subtracts ωc τd radians of phase margin, destabilizing control as soon as ωc τd ≥ φm.",
      whyExplanation:
        "Adding milliseconds of sensor or compute delay steadily ate through the phase margin gauge until the thruster began oscillating on its own. That hard limit explains why high-latency perception or planning loops must run faster or predict ahead to stay stable.",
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
      body: "Instead of hand-tuning PID gains for multi-axis dynamics like an inverted pendulum, optimal control computes gains automatically. LQR solves the Discrete Algebraic Riccati Equation (DARE) to balance state error Q against effort R, pulling all closed-loop poles inside |λ| < 1. Switch to Cart-Pole DARE to watch all four poles stabilize inside the unit disk.",
      tryPrompt: "Switch Dynamics View to Cart-Pole DARE (and tune Q) to verify all four poles sit inside |λ| < 1.",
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
      hudIndices: [2, 0],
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
          "The Riccati fixed-point residual exceeds 1.0"
        ],
        correctIndex: 0,
        hint: "Repeated discrete updates multiply each eigenmode by λ^t over time.",
        explanation:
          "Discrete-time modes decay geometrically only when every closed-loop eigenvalue magnitude satisfies |λi(A - BK)| < 1."
      },
      takeaway: "Solving the 4×4 DARE produces optimal feedback K whose closed-loop Schur eigenvalues all lie inside |λi| < 1.",
      whyExplanation:
        "Solving the discrete Riccati equation automatically balanced cart position and pole angle to pull all four eigenvalues inside the unit disk, keeping the inverted pendulum upright without manual gain guessing. Whenever local dynamics are linearizable, DARE gives a mathematically optimal baseline controller.",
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
      body: "Step 3's LQR is optimal for smooth quadratic costs, yet both PID and LQR drive straight into obstacles because they lack non-convex search. MPPI (Model Predictive Path Integral) simulates 64 noisy trajectories under exact u_max limits and blends them by cost exp(−S/λ). Lower MPPI Temp λ to steer the faint green fan cleanly around the red Obstacle.",
      tryPrompt: "Lower MPPI Temp λ ≤ 1.2 (and drag the red Obstacle) to bend the 64-rollout fan cleanly to Goal.",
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
      visibleLayers: ["arena", "margin", "poles"],
      canvasStage: "mppi-all",
      focusHandles: ["obs", "goal"],
      hudIndices: [3, 4, 2],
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
      takeaway: "Sampling-based MPPI solves non-convex obstacle avoidance via softmax importance weighting without differentiable barriers.",
      whyExplanation:
        "Lowering temperature λ concentrated importance weights onto the collision-free rollouts so the thruster smoothly curved around the obstacle while PID and LQR drove straight into it. Because MPPI evaluates trajectories in parallel on GPU without needing smooth gradients, it handles obstacles and hard actuator limits effortlessly.",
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
        value: comp.dare.maxEigMag.toFixed(4),
        tone: comp.dare.stable ? "green" : "red"
      },
      {
        label: "MPPI Err",
        value: comp.mppi.finalErr.toFixed(3),
        tone: comp.mppi.collided ? "red" : "green"
      },
      {
        label: "PID / LQR Hit",
        value: `${comp.pid.collided ? "PID×" : "PID✓"} ${comp.lqr.collided ? "LQR×" : "LQR✓"}`,
        tone: comp.pid.collided || comp.lqr.collided ? "orange" : "green"
      }
    ];
  },
  getHandles: buildLab07Handles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const lay = computeLayout(ctx.safe, sim.activeLayers);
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

          drawPillLabel(
            ctx,
            "Orange: PID  ·  Blue: DARE LQR  ·  Green: 64-MPPI",
            mainInner.x + mainInner.w * 0.5,
            mainInner.y + 13,
            { color: PALETTE.ink, border: PALETTE.line }
          );
        } else {
          // Single-focus PID trace + saturation badge
          drawTrace(comp.pid.pts, PALETTE.orange, 2.8);
          drawMarker(comp.pid.pts, PALETTE.orange);

          drawPillLabel(
            ctx,
            `PID: ζ=${comp.pidMargin.zeta.toFixed(2)} · sat=${comp.pid.saturatedSteps}/180 steps · overshoot=${comp.pid.maxOvershoot.toFixed(2)}`,
            mainInner.x + mainInner.w * 0.5,
            mainInner.y + 13,
            {
              color: comp.pidMargin.unstable ? PALETTE.red : PALETTE.orange,
              border: (comp.pidMargin.unstable ? PALETTE.red : PALETTE.orange) + "55"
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
          { color: PALETTE.ink }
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
      const cy = mInner.y + mInner.h * 0.68;
      const rad = Math.min(mInner.w * 0.36, mInner.h * 0.48);

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, rad, Math.PI, 0, false);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 7;
      ctx.stroke();

      const phiClamp = clamp(pm.phiMRad, 0.02, Math.PI * 0.48);
      ctx.beginPath();
      ctx.arc(cx, cy, rad, Math.PI, Math.PI + phiClamp, false);
      ctx.strokeStyle = `${PALETTE.green}88`;
      ctx.lineWidth = 7;
      ctx.stroke();

      const effAng = Math.PI + (pm.phiMRad - pm.delayPhaseRad);
      const nx = cx + Math.cos(effAng) * (rad - 6);
      const ny = cy + Math.sin(effAng) * (rad - 6);
      drawArrow(ctx, cx, cy, nx, ny, {
        color: pm.unstable ? PALETTE.red : PALETTE.blue,
        lineWidth: 2.2,
        headLen: 6
      });

      drawPillLabel(
        ctx,
        `φm=${pm.phiMDeg.toFixed(0)}° · ωcτ=${((pm.delayPhaseRad * 180) / Math.PI).toFixed(0)}°`,
        cx,
        mInner.y + 12,
        {
          color: pm.unstable ? PALETTE.red : PALETTE.ink,
          border: pm.unstable ? PALETTE.red : PALETTE.line
        }
      );
      if (!layers.poles) {
        drawPillLabel(
          ctx,
          `τ_crit = ${pm.tauCritMs.toFixed(0)} ms`,
          cx,
          mInner.y + mInner.h - 14,
          { color: pm.unstable ? PALETTE.red : PALETTE.green }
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
      const cy = dInner.cy + 8;
      const rad = Math.min(dInner.w * 0.34, dInner.h * 0.34);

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
        `max|λ| = ${activeDare.maxEigMag.toFixed(4)} < 1`,
        cx,
        dInner.y + 10,
        { color: activeDare.stable ? PALETTE.green : PALETTE.red }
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
        active: state.activeHandle === h.id
      });
    }
  },
  Inspector: Lab07Inspector
};
