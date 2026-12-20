import React from "react";
import {
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  PALETTE
} from "../../components/canvasPrimitives";
import {
  BOUNCE_LAUNCH_ORIGIN,
  computeBounceGradient,
  runBounceDescent,
  sampleBounceLandscape,
  simulateBounce,
  type BounceEstimatorKind,
  type BounceParams
} from "../../sim/contactCrash";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const h = React.createElement;

export interface Lab32Sim {
  thetaDeg: number;
  ledgeX: number;
  ledgeY: number;
  ledgeW: number;
  targetX: number;
  animPhase: number;
  lastShowObjective: boolean;
}

function toBounceParams(sim: Lab32Sim, params: LabParams): BounceParams {
  return {
    thetaDeg: sim.thetaDeg,
    v0: Number(params.v0 ?? 8.6),
    ledgeX: sim.ledgeX,
    ledgeY: sim.ledgeY,
    ledgeW: sim.ledgeW,
    targetX: sim.targetX,
    kPen: Number(params.kPen ?? 140),
    smoothSigmaDeg: Number(params.smoothSigma ?? 2.5)
  };
}

function getLayout(safe: SafeRect, showObjective = true) {
  const pad = 16;
  const ax = safe.x + pad;
  const ay = safe.y + pad;
  const aw = Math.max(240, safe.w - pad * 2);
  const ah = Math.max(200, safe.h - pad * 2);

  const sideBySide = showObjective && aw >= 540;
  const leftW = showObjective ? (sideBySide ? Math.round(aw * 0.54) : aw) : aw;
  const rightW = sideBySide ? aw - leftW - 12 : aw;
  const rightX = sideBySide ? ax + leftW + 12 : ax;
  const leftH = showObjective ? (sideBySide ? ah : Math.round(ah * 0.54)) : ah;
  const rightY = sideBySide ? ay : ay + leftH + 10;
  const rightH = sideBySide ? ah : ah - leftH - 10;

  return { ax, ay, aw, ah, leftW, leftH, rightX, rightY, rightW, rightH };
}

function arenaMapper(inner: SafeRect) {
  const xMin = 0;
  const xMax = 8.4;
  const yMin = -0.35;
  const yMax = 4.2;
  const toPx = (wx: number, wy: number): [number, number] => [
    inner.x + ((wx - xMin) / (xMax - xMin)) * inner.w,
    inner.y + inner.h - ((wy - yMin) / (yMax - yMin)) * inner.h
  ];
  const toWorld = (px: number, py: number): [number, number] => [
    xMin + ((px - inner.x) / Math.max(1, inner.w)) * (xMax - xMin),
    yMin + ((inner.y + inner.h - py) / Math.max(1, inner.h)) * (yMax - yMin)
  ];
  return { toPx, toWorld, xMin, xMax, yMin, yMax };
}

const ESTIMATOR_COLOR: Record<BounceEstimatorKind, string> = {
  hard: PALETTE.red,
  penalty: PALETTE.blue,
  smooth: PALETTE.green,
  implicit: PALETTE.purple
};

const Lab32Inspector: React.FC<LabInspectorProps<Lab32Sim>> = ({ sim, params, bump }) => {
  const est = String(params.estimator ?? "smooth") as BounceEstimatorKind;
  const bp = toBounceParams(sim, params);

  const hardHist = runBounceDescent(bp, "hard", 10, 0.75);
  const activeHist = runBounceDescent(bp, est, 10, 0.75);

  const all4: { key: BounceEstimatorKind; label: string; grad: number }[] = (
    ["hard", "penalty", "smooth", "implicit"] as BounceEstimatorKind[]
  ).map((k) => ({
    key: k,
    label: k === "hard" ? "Hard AD" : k === "penalty" ? "Penalty" : k === "smooth" ? "Smooth" : "Implicit",
    grad: computeBounceGradient(bp, k).grad
  }));

  const maxLoss = Math.max(
    1,
    ...hardHist.map((s) => s.loss),
    ...activeHist.map((s) => s.loss)
  );
  const W = 276;
  const H = 112;
  const px0 = 28;
  const py0 = H - 20;
  const pw = W - 40;
  const ph = H - 38;

  const toPath = (hist: { iter: number; loss: number }[]) =>
    hist
      .map((s, i) => {
        const x = px0 + (s.iter / Math.max(1, hist.length - 1)) * pw;
        const y = py0 - clamp(s.loss / maxLoss, 0, 1) * ph;
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");

  const maxGrad = Math.max(0.5, ...all4.map((a) => Math.min(25, Math.abs(a.grad))));

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    h(
      "svg",
      { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto", display: "block" } },
      h("rect", {
        x: 1,
        y: 1,
        width: W - 2,
        height: H - 2,
        rx: 8,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h(
        "text",
        { x: 10, y: 14, fontSize: 9.5, fontWeight: 700, fill: PALETTE.ink },
        "SysID Descent: J(theta_k) vs Step k"
      ),
      h("line", { x1: px0, y1: py0, x2: px0 + pw, y2: py0, stroke: PALETTE.line }),
      h("line", { x1: px0, y1: 18, x2: px0, y2: py0, stroke: PALETTE.line }),
      h("path", {
        d: toPath(hardHist),
        fill: "none",
        stroke: PALETTE.red,
        strokeWidth: 1.5,
        strokeDasharray: "4 2"
      }),
      h("path", {
        d: toPath(activeHist),
        fill: "none",
        stroke: ESTIMATOR_COLOR[est],
        strokeWidth: 2.2
      }),
      h(
        "text",
        { x: W - 10, y: 14, textAnchor: "end", fontSize: 8.5, fill: PALETTE.red },
        "dashed: Hard AD"
      )
    ),
    h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 4 } },
      h(
        "div",
        { style: { fontSize: 10.5, fontWeight: 600, color: PALETTE.sub } },
        "Estimator |dJ/dtheta| at current angle"
      ),
      ...all4.map((item) => {
        const mag = Math.abs(item.grad);
        const pct = clamp((Math.min(25, mag) / maxGrad) * 100, 0, 100);
        return h(
          "div",
          {
            key: item.key,
            style: {
              display: "grid",
              gridTemplateColumns: "62px 1fr 48px",
              alignItems: "center",
              gap: 6,
              fontSize: 10.5
            }
          },
          h(
            "span",
            {
              style: {
                fontWeight: item.key === est ? 700 : 500,
                color: item.key === est ? ESTIMATOR_COLOR[item.key] : PALETTE.sub
              }
            },
            item.label
          ),
          h(
            "div",
            {
              style: {
                height: 6,
                background: PALETTE.soft,
                borderRadius: 99,
                overflow: "hidden"
              }
            },
            h("div", {
              style: {
                width: `${pct}%`,
                height: "100%",
                background: ESTIMATOR_COLOR[item.key]
              }
            })
          ),
          h(
            "span",
            {
              style: {
                textAlign: "right",
                fontFamily: "ui-monospace, monospace",
                fontSize: 10,
                color: PALETTE.ink
              }
            },
            mag > 99 ? ">99" : mag.toFixed(2)
          )
        );
      })
    ),
    h(
      "button",
      {
        type: "button",
        className: "pe-ghost-btn",
        onClick: () => {
          const g = computeBounceGradient(bp, est);
          const step = clamp(-0.85 * g.grad, -4.5, 4.5);
          sim.thetaDeg = clamp(sim.thetaDeg + step, 14, 76);
          bump?.();
        }
      },
      `Take 1 ${est.toUpperCase()} GD Step`
    )
  );
};

export const lab32ContactGradientWall: LabDefinition<Lab32Sim> = {
  slug: "contact-gradient-wall",
  code: "3.2",
  pillarId: "pillar3",
  title: "The Discontinuous Contact Gradient Wall",
  shortTitle: "Contact Gradients",
  subtitle:
    "Why naive hard-contact autodiff (wp.Tape) stalls or explodes at grazing bounces, and how smoothing & implicit KKT restore descent.",
  tags: ["Physics Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "bounce",
  controlsSummary:
    "Drag Launch Aim theta, Ledge Corner obstacle, and Target Flag directly on the Bounce Arena.",
  landmarkPapers: ["warp2022", "todorov2012mujoco", "hu2020difftaichi", "acary2008"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Differentiable Physics",
      title: "Why Gradient Optimizers Hit a Wall at Grazing Collisions",
      body: "On screen, a launched ball aims at the orange target flag behind a gray stepped ledge, with dashed green ghost arcs sampling nearby angles. At the sharp corner, a tiny angle tweak causes a **real-world physical jump** from bouncing backward off the wall to skimming over the top deck. By contrast, flat/wrong-way slopes inside `wp.Tape` autodiff and mushy floor sinking from soft springs are **differentiable-simulator artifacts** that stall naive optimizers.",
      callout: "The ball bounces backward off the ledge face while dashed green perturbed paths peek over the corner.",
      presetPatch: {
        estimator: "smooth",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.44, ny: 0.56 }
    },
    {
      id: "intro-2-tape-ad",
      kicker: "Autodiff Mechanics",
      title: "What Reverse-Mode Autodiff Actually Records",
      body: "Differentiable physics engines such as NVIDIA Warp record every executed math step onto a computation tape (wp.Tape) during the forward rollout, then run the chain rule backward. When a collision branch reads 'if gap <= 0, bounce', the tape differentiates only the collision that actually happened. It has no awareness of a ledge top the ball missed by 1 millimeter.",
      callout: "Pathwise autodiff differentiates strictly inside the current collision branch and ignores nearby missed surfaces.",
      presetPatch: {
        estimator: "hard",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.1, nx: 0.48, ny: 0.52 }
    },
    {
      id: "intro-3-cliff-guide",
      kicker: "Visual Guide",
      title: "Reading the Loss Curve and the Red Contact Cliff",
      body: "On the right, the plot charts landing-error loss J(θ) = (x_land - x_target)^2 across launch angles θ. The vertical red dashed line marks the Contact Cliff where the ball switches from wall reflection to ledge-top landing. Left of that cliff, Hard AD sees a flat or wrong-way slope that pushes the aim deeper into the wall instead of up and over the corner.",
      callout: "Crossing the grazing ray angle θ_c flips the active contact face and jumps landing position by meters.",
      presetPatch: {
        estimator: "hard",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena", "objective"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-bridges",
      kicker: "Repairing Gradients",
      title: "Three Ways Through the Cliff: Penalty, Smoothing, and KKT",
      body: "To carry slopes past corners, engines use three tools. Penalty softening swaps rigid walls for compliant springs of stiffness `k_pen` (easy to differentiate, yet mushy). Randomized Gaussian smoothing samples perturbed paths within spread `σ` and averages slopes across the cliff. **Implicit KKT** (Karush-Kuhn-Tucker equilibrium conditions) applies the implicit function theorem straight to the rigid contact equations for crisp local slopes.",
      callout: "Smoothing crosses macro cliffs reliably; implicit KKT locks tightly onto the target without spring penetration.",
      presetPatch: {
        estimator: "implicit",
        kPen: 140,
        smoothSigma: 2.5,
        v0: 8.6
      },
      visibleLayers: ["arena", "objective"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.52, ny: 0.5 }
    }
  ],
  defaultParams: {
    estimator: "smooth",
    kPen: 140,
    smoothSigma: 2.5,
    v0: 8.6
  },
  controls: [
    {
      kind: "segment",
      key: "estimator",
      label: "Gradient Estimator",
      options: [
        { value: "hard", label: "Hard AD" },
        { value: "penalty", label: "Penalty" },
        { value: "smooth", label: "Smooth" },
        { value: "implicit", label: "Implicit KKT" }
      ]
    },
    {
      kind: "slider",
      key: "kPen",
      label: "Penalty Stiffness k_pen",
      min: 40,
      max: 400,
      step: 10,
      unit: "N/m",
      visibleWhen: (p) => String(p.estimator ?? "smooth") === "penalty"
    },
    {
      kind: "slider",
      key: "smoothSigma",
      label: "Gaussian Smoothing sigma",
      min: 0.8,
      max: 6.0,
      step: 0.2,
      unit: "deg",
      visibleWhen: (p) => String(p.estimator ?? "smooth") === "smooth"
    },
    {
      kind: "slider",
      key: "v0",
      label: "Launch Speed v_0",
      min: 6.5,
      max: 11.0,
      step: 0.1,
      unit: "m/s"
    }
  ],
  presets: [
    {
      id: "wall-trap",
      label: "Wall-Trap Deadzone (Hard AD)",
      description: "Ball bounces off vertical ledge face; Hard AD sees zero path across cliff.",
      params: { estimator: "hard", v0: 8.6 }
    },
    {
      id: "smooth-bridge",
      label: "Randomized Smoothing Bridge",
      description: "Gaussian perturbations sample across the grazing corner to pull theta up.",
      params: { estimator: "smooth", smoothSigma: 2.8, v0: 8.6 }
    },
    {
      id: "penalty-soft",
      label: "Compliant Penalty Softening",
      description: "Soft spring-damper contact rounds the cliff at the cost of mushy bounce.",
      params: { estimator: "penalty", kPen: 90, v0: 8.6 }
    },
    {
      id: "implicit-kkt",
      label: "Implicit KKT Sensitivity",
      description: "Active-set complementarity Jacobian -(dR/du)^{-1}(dR/dtheta) across 0 <= lambda_n _|_ g >= 0.",
      params: { estimator: "implicit", v0: 8.6 }
    }
  ],
  initSim: (params) => {
    const sim: Lab32Sim = {
      thetaDeg: 22.5,
      ledgeX: 2.6,
      ledgeY: 1.25,
      ledgeW: 1.0,
      targetX: 5.5,
      animPhase: 0,
      lastShowObjective: true
    };
    lab32ContactGradientWall.resetSim!(sim, params);
    return sim;
  },
  resetSim: (sim, params) => {
    sim.ledgeX = 2.6;
    sim.ledgeY = 1.25;
    sim.ledgeW = 1.0;
    sim.targetX = 5.5;
    sim.thetaDeg =
      params.estimator === "hard"
        ? 21.0
        : params.estimator === "implicit"
        ? 31.0
        : 22.5;
    sim.animPhase = 0;
  },
  stepSim: (sim, dt) => {
    if (dt <= 0) return;
    sim.animPhase = (sim.animPhase + dt * 0.55) % 1;
  },
  getHud: (sim, params) => {
    const est = String(params.estimator ?? "smooth") as BounceEstimatorKind;
    const bp = toBounceParams(sim, params);
    const res = computeBounceGradient(bp, est);
    return [
      { label: "Launch theta", value: sim.thetaDeg.toFixed(1), unit: "deg", tone: "blue" },
      { label: "Landing x", value: res.xLand.toFixed(2), unit: "m", tone: "ink" },
      { label: "Loss J(theta)", value: res.loss.toFixed(2), tone: res.loss > 4 ? "red" : "green" },
      {
        label: "dJ / dtheta",
        value: Math.abs(res.grad) > 99 ? ">99" : res.grad.toFixed(2),
        tone:
          est === "hard" && Math.abs(res.grad) < 0.08
            ? "red"
            : est === "smooth"
            ? "green"
            : "purple"
      },
      { label: "Contact Mode", value: res.hitMode, tone: "orange" }
    ];
  },
  getHandles: (safe, state) => {
    const showObjective = hasLayer(state, "objective");
    state.sim.lastShowObjective = showObjective;
    const lay = getLayout(safe, showObjective);
    const leftInner: SafeRect = {
      x: lay.ax + 12,
      y: lay.ay + 36,
      w: Math.max(40, lay.leftW - 24),
      h: Math.max(40, lay.leftH - 48),
      cx: lay.ax + lay.leftW * 0.5,
      cy: lay.ay + 36 + (lay.leftH - 48) * 0.5,
      fullW: lay.leftW,
      fullH: lay.leftH
    };
    const map = arenaMapper(leftInner);
    const rad = (state.sim.thetaDeg * Math.PI) / 180;
    const aimLen = 1.25;
    const [ax, ay] = map.toPx(
      BOUNCE_LAUNCH_ORIGIN.x + aimLen * Math.cos(rad),
      BOUNCE_LAUNCH_ORIGIN.y + aimLen * Math.sin(rad)
    );
    const [lx, ly] = map.toPx(state.sim.ledgeX, state.sim.ledgeY);
    const [tx, ty] = map.toPx(state.sim.targetX, 0);

    const allHandles: DragHandle[] = [
      {
        id: "aim_theta",
        x: clamp(ax, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(ay, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8,
        label: `theta=${state.sim.thetaDeg.toFixed(1)} deg`
      },
      {
        id: "ledge_corner",
        x: clamp(lx, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(ly, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8,
        label: "Ledge Corner"
      },
      {
        id: "target_flag",
        x: clamp(tx, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(ty, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8,
        label: `Target ${state.sim.targetX.toFixed(1)}m`
      }
    ];
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const lay = getLayout(ctx.safe, sim.lastShowObjective);
    const leftInner: SafeRect = {
      x: lay.ax + 12,
      y: lay.ay + 36,
      w: Math.max(40, lay.leftW - 24),
      h: Math.max(40, lay.leftH - 48),
      cx: lay.ax + lay.leftW * 0.5,
      cy: lay.ay + 36 + (lay.leftH - 48) * 0.5,
      fullW: lay.leftW,
      fullH: lay.leftH
    };
    const map = arenaMapper(leftInner);
    const [wx, wy] = map.toWorld(ctx.x, ctx.y);

    if (handleId === "aim_theta") {
      const dx = Math.max(0.05, wx - BOUNCE_LAUNCH_ORIGIN.x);
      const dy = wy - BOUNCE_LAUNCH_ORIGIN.y;
      const deg = (Math.atan2(dy, dx) * 180) / Math.PI;
      sim.thetaDeg = clamp(deg, 14, 76);
    } else if (handleId === "ledge_corner") {
      sim.ledgeX = clamp(wx, 1.5, 4.6);
      sim.ledgeY = clamp(wy, 0.4, 2.2);
    } else if (handleId === "target_flag") {
      sim.targetX = clamp(wx, 1.2, 7.8);
    }
  },
  draw: (ctx, safe, state) => {
    const showObjective = hasLayer(state, "objective");
    state.sim.lastShowObjective = showObjective;
    const lay = getLayout(safe, showObjective);
    const est = String(state.params.estimator ?? "smooth") as BounceEstimatorKind;
    const estColor = ESTIMATOR_COLOR[est];
    const bp = toBounceParams(state.sim, state.params);
    const gradRes = computeBounceGradient(bp, est);

    // 1. Left Panel: Bounce Arena
    const arenaInner = drawPanelFrame(
      ctx,
      lay.ax,
      lay.ay,
      lay.leftW,
      lay.leftH,
      "2D Contact Bounce Arena",
      `Mode: ${gradRes.hitMode} · x_land = ${gradRes.xLand.toFixed(2)} m`,
      estColor
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(arenaInner.x, arenaInner.y, arenaInner.w, arenaInner.h);
    ctx.clip();

    const map = arenaMapper(arenaInner);
    const [flX0, flY0] = map.toPx(map.xMin, 0);
    const [flX1] = map.toPx(map.xMax, 0);

    // Floor slab
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(arenaInner.x, flY0, arenaInner.w, arenaInner.y + arenaInner.h - flY0);
    ctx.beginPath();
    ctx.moveTo(flX0, flY0);
    ctx.lineTo(flX1, flY0);
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Raised Ledge obstacle
    const [lgX0, lgTopY] = map.toPx(state.sim.ledgeX, state.sim.ledgeY);
    const [lgX1] = map.toPx(state.sim.ledgeX + state.sim.ledgeW, 0);
    drawRoundedBox(ctx, lgX0, lgTopY, lgX1 - lgX0, flY0 - lgTopY, 3, {
      fill: "#e2e8f0",
      stroke: PALETTE.slate,
      lineWidth: 1.8
    });

    // Ghost trajectories for smoothing / penalty / implicit samples
    if (gradRes.ghostThetas.length > 0) {
      ctx.save();
      ctx.strokeStyle = estColor;
      ctx.globalAlpha = 0.24;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      for (const gt of gradRes.ghostThetas) {
        const gTrace = simulateBounce({ ...bp, thetaDeg: gt }, est === "penalty", true);
        if (gTrace.points.length > 1) {
          ctx.beginPath();
          gTrace.points.forEach((pt, idx) => {
            const [px, py] = map.toPx(pt.x, pt.y);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Active main trajectory
    const trace = simulateBounce(bp, est === "penalty", true);
    if (trace.points.length > 1) {
      ctx.beginPath();
      trace.points.forEach((pt, idx) => {
        const [px, py] = map.toPx(pt.x, pt.y);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = estColor;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Animated projectile ball along trace
      const ballIdx = Math.min(
        trace.points.length - 1,
        Math.floor(state.sim.animPhase * (trace.points.length - 1))
      );
      const bPt = trace.points[ballIdx];
      const [bx, by] = map.toPx(bPt.x, bPt.y);
      ctx.beginPath();
      ctx.arc(bx, by, 6, 0, Math.PI * 2);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.strokeStyle = estColor;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    // Launcher pivot & aim ray
    const [ox, oy] = map.toPx(BOUNCE_LAUNCH_ORIGIN.x, BOUNCE_LAUNCH_ORIGIN.y);
    const rad = (state.sim.thetaDeg * Math.PI) / 180;
    const [ax, ay] = map.toPx(
      BOUNCE_LAUNCH_ORIGIN.x + 1.25 * Math.cos(rad),
      BOUNCE_LAUNCH_ORIGIN.y + 1.25 * Math.sin(rad)
    );
    drawArrow(ctx, ox, oy, ax, ay, { color: PALETTE.ink, lineWidth: 2 });
    ctx.beginPath();
    ctx.arc(ox, oy, 5, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.ink;
    ctx.fill();

    // Target flag + landing marker + error span
    const [tx, ty] = map.toPx(state.sim.targetX, 0);
    const [lx, ly] = map.toPx(trace.xLand, 0);
    ctx.strokeStyle = PALETTE.orange;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx, ty - 28);
    ctx.stroke();
    ctx.fillStyle = PALETTE.orange;
    ctx.beginPath();
    ctx.moveTo(tx, ty - 28);
    ctx.lineTo(tx + 14, ty - 22);
    ctx.lineTo(tx, ty - 16);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.arc(lx, ly, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = estColor;
    ctx.fill();

    if (Math.abs(lx - tx) > 8) {
      ctx.save();
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(lx, flY0 + 10);
      ctx.lineTo(tx, flY0 + 10);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();

    // 2. Right Panel: Objective Curve J(theta)
    if (showObjective) {
      const objInner = drawPanelFrame(
        ctx,
        lay.rightX,
        lay.rightY,
        lay.rightW,
        lay.rightH,
        "Objective J(theta) = (x_land - target)^2",
        `est = ${est.toUpperCase()}`,
        estColor
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(objInner.x, objInner.y, objInner.w, objInner.h);
      ctx.clip();

      const hardCurve = sampleBounceLandscape(bp, 120, false);
      const softCurve =
        est === "penalty" ? sampleBounceLandscape(bp, 120, true) : null;

      const maxJ = Math.max(
        4,
        ...hardCurve.map((s) => s.loss),
        ...(softCurve ? softCurve.map((s) => s.loss) : [0])
      );

      const plotL = objInner.x + 14;
      const plotR = objInner.x + objInner.w - 14;
      const plotT = objInner.y + 24;
      const plotB = objInner.y + objInner.h - 24;
      const toPlot = (thetaDeg: number, loss: number): [number, number] => [
        plotL + ((thetaDeg - 14) / (76 - 14)) * (plotR - plotL),
        plotB - clamp(loss / maxJ, 0, 1) * (plotB - plotT)
      ];

      // Grid axes
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotL, plotB);
      ctx.lineTo(plotR, plotB);
      ctx.moveTo(plotL, plotT);
      ctx.lineTo(plotL, plotB);
      ctx.stroke();

      // Plot hard-contact curve and detect cliffs
      let cliffTheta = 0;
      let cliffY = plotT;
      let maxJump = 0;

      ctx.beginPath();
      hardCurve.forEach((pt, idx) => {
        const [px, py] = toPlot(pt.thetaDeg, pt.loss);
        if (idx === 0) ctx.moveTo(px, py);
        else {
          const dJ = Math.abs(pt.loss - hardCurve[idx - 1].loss);
          if (dJ > maxJump) {
            maxJump = dJ;
            cliffTheta = 0.5 * (pt.thetaDeg + hardCurve[idx - 1].thetaDeg);
            cliffY = py;
          }
          ctx.lineTo(px, py);
        }
      });
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      // Soft / Smoothed curve overlay
      if (softCurve) {
        ctx.beginPath();
        softCurve.forEach((pt, idx) => {
          const [px, py] = toPlot(pt.thetaDeg, pt.loss);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2;
        ctx.stroke();
      } else if (est === "smooth") {
        ctx.beginPath();
        hardCurve.forEach((pt, idx) => {
          const sm = computeBounceGradient({ ...bp, thetaDeg: pt.thetaDeg }, "smooth");
          const [px, py] = toPlot(pt.thetaDeg, sm.loss);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Highlight grazing cliff discontinuity
      if (maxJump > 1.5) {
        const [cxCliff] = toPlot(cliffTheta, 0);
        ctx.save();
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(cxCliff, plotT);
        ctx.lineTo(cxCliff, plotB);
        ctx.stroke();
        ctx.restore();
        drawPillLabel(
          ctx,
          "Contact Cliff!",
          clamp(cxCliff, plotL + 46, plotR - 46),
          clamp(cliffY, plotT + 14, plotB - 20),
          { color: PALETTE.red, border: PALETTE.red }
        );
      }

      // Current theta dot + gradient descent arrow
      const [curX, curY] = toPlot(state.sim.thetaDeg, gradRes.loss);
      ctx.beginPath();
      ctx.arc(curX, curY, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = estColor;
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Tangent descent arrow (-grad along theta)
      const dirPx = clamp(-gradRes.grad * 5.5, -52, 52);
      if (Math.abs(dirPx) > 4) {
        drawArrow(ctx, curX, curY, clamp(curX + dirPx, plotL, plotR), curY, {
          color: estColor,
          lineWidth: 2.2
        });
      } else {
        drawPillLabel(ctx, "Grad ~ 0 (Stalled!)", clamp(curX, plotL + 56, plotR - 56), curY - 18, {
          color: PALETTE.red,
          border: PALETTE.red
        });
      }

      drawPillLabel(ctx, `theta = ${state.sim.thetaDeg.toFixed(1)} deg`, curX, plotB + 12, {
        color: PALETTE.ink,
        border: PALETTE.line
      });

      ctx.restore();
    }

    // Draw interactive handles on top
    const handles = lab32ContactGradientWall.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent:
          hd.id === "target_flag"
            ? PALETTE.orange
            : hd.id === "ledge_corner"
            ? PALETTE.slate
            : estColor
      });
    }
  },
  Inspector: Lab32Inspector,
  steps: [
    {
      id: "grazing-cliffs",
      title: "Grazing Bounces Create Cliffs",
      body: "We start this differentiable-contact arc by watching how a single grazing collision breaks smooth trajectory sensitivity. A grazing bounce occurs when a slight change in launch angle swaps which face of an obstacle the ball hits first. Drag the black launch arrow upward until the red trajectory clears the gray ledge corner and lands on top.",
      tryPrompt:
        "Drag **Launch Aim** upward past the ledge corner until the ball skips onto the top face instead of bouncing back.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.4 },
      visibleControls: ["v0"],
      visibleLayers: ["arena"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 1, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Launch Aim above the grazing cliff so the ball clears the vertical wall face",
        check: (sim, params) => {
          const res = computeBounceGradient(toBounceParams(sim, params), "hard");
          return res.hitMode !== "wall" && sim.thetaDeg >= 26;
        },
        progressText: (sim, params) => {
          const res = computeBounceGradient(toBounceParams(sim, params), "hard");
          return `theta = ${sim.thetaDeg.toFixed(1)} deg · Mode: ${res.hitMode} · x_land = ${res.xLand.toFixed(2)} m`;
        },
        insight:
          "Crossing the grazing ray angle switches the active contact mode discontinuously, jumping x_land by several meters."
      },
      takeaway:
        "Discrete active-set switching at grazing obstacle corners cuts vertical cliffs into physical simulation objectives.",
      whyExplanation:
        "Sweeping across the ledge corner showed that a fraction of a degree can switch which surface gets hit and shift the landing point by meters. In differentiable robotics and inverse design, these sudden contact-mode switches shatter smoothness and create blind spots for naive gradient optimizers.",
      camera: { scale: 1.12, nx: 0.44, ny: 0.54 },
      formalization: {
        label: "Formalize Grazing Mode-Switch Discontinuity",
        formula:
          "J(\\theta) = \\big(x_{\\text{land}}(\\theta) - x_{\\text{target}}\\big)^2, \\qquad \\Delta x_{\\text{land}}(\\theta_c^+) \\gg 0",
        note: "A vanishingly small angular change across the corner ray $\\theta_c$ toggles between wall reflection and ledge-top bounce, creating a jump discontinuity in $J(\\theta)$.",
        citations: ["warp2022"]
      }
    },
    {
      id: "why-hard-ad-stalls",
      title: "Why Hard Contact AD Stalls",
      body: "You just saw the landing spot jump meters at the corner, and now the right-hand loss plot exposes the optimizer's view. Pathwise autodiff (AD) differentiates only the specific impacts recorded at your current angle, ignoring missed surfaces nearby. Stuck left of the red dashed Contact Cliff, the red dot shows a stalled zero-gradient badge.",
      tryPrompt:
        "Inspect the red **Contact Cliff!** and zero/wrong-way slope at theta = 21 deg, then answer the Concept Check.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "v0"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      microCheck: {
        question:
          "Why does exact reverse-mode AD (wp.Tape) fail to optimize launch angle across a grazing obstacle corner?",
        options: [
          "Autodiff ignores gravity during backward integration",
          "Recorded tape derivatives miss the knife-edge contact-switching boundary and stall or spike away from it",
          "Objective landscapes for quadratic losses have no curvature",
          "Explicit Euler cannot propagate gradients backwards"
        ],
        correctIndex: 1,
        hint: "Look at the Objective J(theta) curve on the right: Hard AD only sees the slope on its own side of the red dashed cliff.",
        explanation:
          "Exact pathwise AD differentiates only within a fixed contact mode [@warp2022]. Across a grazing boundary, contact switches abruptly, leaving flat or wrong-way basins on one side and an infinite spike right on the knife-edge cliff."
      },
      takeaway:
        "Pathwise reverse-mode autodiff differentiates within one fixed collision sequence and cannot see across discrete contact cliffs.",
      whyExplanation:
        "Inspecting the objective curve proved why standard reverse-mode autodiff stalls: recorded computation tapes differentiate only the collisions that actually occurred, ignoring nearby impacts that barely missed. Without gradients across mode boundaries, gradient-based policy learning gets stuck pushing into the wall.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Pathwise AD vs Branch Indicator",
        formula:
          "\\frac{d}{d\\theta} \\mathbf{1}\\{g(\\theta) \\le 0\\} = -\\delta(g(\\theta))\\,\\frac{\\partial g}{\\partial \\theta}",
        note: "Recorded tapes like `wp.Tape` differentiate arithmetic kernels along the active branch only, missing contacts that almost occurred [@warp2022; @todorov2012mujoco].",
        citations: ["warp2022", "todorov2012mujoco"]
      }
    },
    {
      id: "penalty-vs-smoothing",
      title: "Penalty Softening vs Randomized Smoothing",
      bridgePages: [
        {
          id: "bridge-ad-to-smoothing",
          kicker: "Concept Bridge",
          title: "Averaging Nearby Paths to See Over the Corner",
          body: "Step 2 showed that exact reverse-mode AD gets trapped inside the current contact branch with zero awareness of the ledge top just millimeters away. How can an optimizer discover that higher launch angles clear the corner? Randomized Gaussian smoothing launches a cloud of slightly jittered ghost angles (spread σ) around your current aim and averages their landing losses. Even while the mean ball slams into the vertical wall, upper ghost trajectories hop over the ledge and pull the smoothed slope downhill toward the flag.",
          callout: "Perturbed ghost rollouts let the objective feel across the red cliff before the mean path clears it.",
          presetPatch: { estimator: "smooth", kPen: 140, smoothSigma: 3.4, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Because exact autodiff stalls behind the cliff, we next test how randomized smoothing bridges across it. Randomized smoothing adds Gaussian jitter of width `σ` to launch angle `θ` and averages slopes across perturbed rollouts. Watch dashed green ghost arcs clear the ledge while the green curve on the right slopes smoothly across the cliff.",
      tryPrompt:
        "Raise **Gaussian Smoothing sigma** to >= 3.8 deg (or drag **Launch Aim** onto the ledge) so green ghost arcs bridge the cliff.",
      presetPatch: { estimator: "smooth", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["smoothSigma", "estimator"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Gaussian Smoothing sigma >= 3.8 deg (or steer Launch Aim to Loss J < 4.0) to bridge the cliff",
        check: (sim, params) => {
          const estNow = String(params.estimator ?? "smooth") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return Number(params.smoothSigma ?? 2.5) >= 3.8 || res.loss < 4.0;
        },
        progressText: (sim, params) => {
          const sig = Number(params.smoothSigma ?? 2.5);
          const estNow = String(params.estimator ?? "smooth") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return `sigma = ${sig.toFixed(1)} deg / 3.8 deg · dJ/dtheta = ${res.grad.toFixed(2)} · J = ${res.loss.toFixed(2)}`;
        },
        insight:
          "Perturbed ghost rollouts across the corner supply a nonzero descent gradient even while the mean launch still hits the wall."
      },
      takeaway:
        "Gaussian randomized smoothing bridges discontinuous contact cliffs by averaging loss sensitivity over perturbed rollouts.",
      whyExplanation:
        "Increasing Gaussian smoothing spread ghost trajectories across the corner, averaging both sides of the cliff into a usable downhill signal. Modern differentiable simulators and reinforcement-learning critics rely on this randomized smoothing trick to escape flat contact traps before fine-tuning.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Stein Randomized Smoothing",
        formula:
          "\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\frac{1}{\\sigma^2}\\,\\mathbb{E}_{\\delta \\sim \\mathcal{N}(0,\\sigma^2 I)}\\!\\left[\\delta\\, J(\\theta + \\delta)\\right]",
        note: "Zero-order Stein smoothing pairs naturally with continuous collision time-of-impact interpolation in `DiffTaichi` to cross discrete barriers [@hu2020difftaichi].",
        citations: ["hu2020difftaichi"]
      }
    },
    {
      id: "implicit-kkt",
      title: "Implicit KKT & DiffTaichi / Newton",
      bridgePages: [
        {
          id: "bridge-smooth-to-kkt",
          kicker: "Concept Bridge",
          title: "Trading Blurry Smoothing for Exact Equilibrium Gradients",
          body: "Smoothing and soft penalty springs help cross macro cliffs, yet they pay a price near the goal: wide Gaussian jitter blurs the minimum, while soft penalty springs (low k_pen) let the ball sink into the floor like mush. Implicit KKT differentiation solves this cleanly once you are in the right contact basin. Instead of differentiating dozens of spring sub-steps, it applies the implicit function theorem directly to the rigid contact residual R(u, θ) = 0, returning crisp piecewise-exact slopes with zero interpenetration.",
          callout: "Use smoothing to hop across global cliffs, then switch to implicit KKT sensitivity for sharp final convergence.",
          presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
          visibleLayers: ["arena", "objective"],
          focusHandles: [],
          hudIndices: [0, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Randomized smoothing gets us over the cliff, yet noisy averages or soft penalty springs blur fine aiming near the target. Implicit Karush-Kuhn-Tucker (KKT) differentiation computes the exact slope of the rigid contact equilibrium directly without mushy spring penetration. Toggle between Penalty and Implicit KKT, then drag the launch arrow to land cleanly at the orange target flag.",
      tryPrompt:
        "Drag **Launch Aim** (or switch between **Implicit KKT** and **Penalty** with **k_pen**) to land within 0.35 m of the orange **Target** flag.",
      presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleControls: ["estimator", "kPen", "v0"],
      visibleLayers: ["arena", "objective"],
      focusHandles: ["aim_theta", "target_flag", "ledge_corner"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Steer Launch Aim so the bounce lands within 0.35 m of the Target flag",
        check: (sim, params) => {
          const estNow = String(params.estimator ?? "implicit") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return Math.abs(res.xLand - sim.targetX) <= 0.35;
        },
        progressText: (sim, params) => {
          const estNow = String(params.estimator ?? "implicit") as BounceEstimatorKind;
          const res = computeBounceGradient(toBounceParams(sim, params), estNow);
          return `|x_land - target| = ${Math.abs(res.xLand - sim.targetX).toFixed(2)} m (goal <= 0.35 m)`;
        },
        insight:
          "Active-set KKT sensitivity gives crisp piecewise-exact gradients for rapid final convergence without soft-spring artifacts."
      },
      takeaway:
        "Implicit KKT differentiation computes exact active-set gradients without compliant spring distortion, complementing coarse smoothing.",
      whyExplanation:
        "Switching to implicit KKT sensitivity delivered exact gradients along the active bounce without mushy spring penetration, guiding the ball straight onto the target flag. Combining coarse smoothing to cross cliffs with implicit equilibrium differentiation lets Physical AI solve stiff contact planning accurately.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Active-Set KKT Sensitivity",
        formula:
          "\\frac{\\partial u}{\\partial \\theta} = -\\left(\\frac{\\partial R}{\\partial u}\\right)^{-1} \\frac{\\partial R}{\\partial \\theta}, \\qquad 0 \\le \\lambda_n \\perp g(q) \\ge 0",
        note: "Applying the implicit function theorem to the complementarity residual $R(u, \\theta) = 0$ yields sharp local gradients in `Warp` and `DiffTaichi` [@hu2020difftaichi; @warp2022; @acary2008].",
        citations: ["hu2020difftaichi", "warp2022", "acary2008"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab32-q1",
      kicker: "Concept Check",
      title: "Origin of the Grazing Contact Cliff",
      question:
        "Why does the landing-error objective J(θ) jump discontinuously as launch angle θ crosses a sharp ledge corner?",
      options: [
        "Gravity reverses sign directly above horizontal ledges.",
        "Numerical rounding errors double at integer degree values.",
        "A tiny angle shift flips the active contact face between vertical wall reflection and ledge-top bounce, jumping x_land by meters.",
        "Ball radius shrinks to zero whenever velocity becomes horizontal."
      ],
      correctIndex: 2,
      hint: "Compare where the ball lands just below the corner ray versus just above it.",
      explanation:
        "Crossing the grazing corner ray θ_c toggles a discrete contact mode switch (wall vs top deck), cutting a vertical jump cliff into J(θ).",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q2",
      kicker: "Concept Check",
      title: "Why Hard Contact AD Misses Unhit Surfaces",
      question:
        "What causes reverse-mode tape autodiff (such as wp.Tape) to stall when the launch aim hits the vertical wall left of the cliff?",
      options: [
        "The tape differentiates only the executed collision branch, so it receives zero gradient information from the ledge top the ball missed.",
        "Reverse-mode autodiff cannot differentiate quadratic landing error losses.",
        "Autodiff sets launch speed v_0 to zero automatically on every wall bounce.",
        "Backward passes always point uphill toward higher loss values."
      ],
      correctIndex: 0,
      hint: "Remember what an 'if gap <= 0' statement looks like on a recorded computation tape.",
      explanation:
        "Pathwise AD differentiates strictly along the active collision sequence, missing measure-zero branch transitions and producing flat or wrong-way local slopes.",
      presetPatch: { estimator: "hard", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q3",
      kicker: "Concept Check",
      title: "Tradeoff of Penalty Softening",
      question:
        "If you replace a rigid obstacle with a soft penalty spring (low k_pen) to make bounces differentiable, what physical artifact do you introduce?",
      options: [
        "Trajectories turn strictly straight with zero gravitational curve.",
        "Exact contact mode switching becomes even sharper than hard contact.",
        "The optimizer instantly jumps straight to the global optimum without evaluating loss.",
        "Unphysical mushy penetration and distorted bounce dynamics compared to rigid contact."
      ],
      correctIndex: 3,
      hint: "Think about what a weak spring floor does when a fast ball presses into it.",
      explanation:
        "Low-stiffness penalty springs smooth gradients by letting bodies sink into obstacles, whereas overly stiff springs recover sharp, ill-conditioned cliffs.",
      presetPatch: { estimator: "penalty", kPen: 70, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q4",
      kicker: "Concept Check",
      title: "How Randomized Smoothing Escapes Cliffs",
      question:
        "How does Gaussian randomized smoothing produce a downhill gradient while the mean trajectory still slams into the wall?",
      options: [
        "It deletes the vertical wall during backward evaluation.",
        "Perturbed ghost samples with angle θ + δ hop across the corner onto the ledge, averaging both sides into a nonzero descent slope.",
        "It switches the objective function to ignore landing position x_land.",
        "It forces all contacts to stick permanently with infinite friction."
      ],
      correctIndex: 1,
      hint: "Watch the dashed green ghost trajectories when Gaussian sigma >= 3.5 deg.",
      explanation:
        "Stein zero-order smoothing averages J(θ + δ) weighted by perturbation δ, letting trajectories that clear the corner pull the mean angle over the cliff.",
      presetPatch: { estimator: "smooth", kPen: 140, smoothSigma: 4.0, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab32-q5",
      kicker: "Concept Check",
      title: "Two-Stage Smoothing + Implicit KKT Workflow",
      question:
        "Why do differentiable robotics pipelines often pair coarse randomized smoothing with implicit KKT differentiation?",
      options: [
        "Implicit KKT replaces the need for physical laws like gravity.",
        "Smoothing only works in 1D, while KKT only works when collisions never occur.",
        "Smoothing bridges across discontinuous contact cliffs globally, and implicit KKT delivers sharp, non-penetrating equilibrium gradients for fine local convergence.",
        "Both estimators return identical biased slopes at every launch angle."
      ],
      correctIndex: 2,
      hint: "Compare each method's strengths far from the corner versus right near the target flag.",
      explanation:
        "Using zero-order smoothing to cross macro mode switches and active-set implicit KKT differentiation for local polishing combines global reach with rigid accuracy.",
      presetPatch: { estimator: "implicit", kPen: 140, smoothSigma: 2.5, v0: 8.6 },
      visibleLayers: ["arena", "objective"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-warp-tape",
      title: "Why wp.Tape Breaks on Discrete Collisions",
      category: "systems",
      markdown:
        "NVIDIA Warp (`wp.Tape`) [@warp2022] records every arithmetic kernel executed during a forward rollout and replays adjoints in reverse. When a discrete `if gap < 0:` branch flips at a grazing collision, the forward branch flag is non-differentiable, yielding zero sensitivity to contacts that *almost* happened and unbounded spikes at exact grazing incidence [@todorov2012mujoco].",
      formula:
        "\\frac{d}{d\\theta} \\mathbf{1}\\{g(\\theta) \\le 0\\} = -\\delta(g(\\theta)) \\frac{\\partial g}{\\partial \\theta}",
      citations: ["warp2022", "todorov2012mujoco"]
    },
    {
      id: "dd-difftaichi-smooth",
      title: "DiffTaichi & Smooth / KKT Differentiable Sim",
      category: "theory",
      markdown:
        "DiffTaichi [@hu2020difftaichi] demonstrated that continuous collision resolution (time-of-impact interpolation) eliminates sub-step jitter gradients, while randomized Gaussian smoothing (zero-order Stein gradient) and implicit KKT regularization smooth macro-scale mode switches across corners and edges.",
      formula:
        "\\nabla_\\theta \\tilde{J}_\\sigma(\\theta) = \\frac{1}{\\sigma^2}\\,\\mathbb{E}_{\\delta \\sim \\mathcal{N}(0,\\sigma^2 I)}\\!\\left[\\delta\\, J(\\theta + \\delta)\\right]",
      citations: ["hu2020difftaichi"]
    },
    {
      id: "dd-sysid-contact",
      title: "Real-World SysID & Robot Contact Optimization",
      category: "architecture",
      markdown:
        "In manipulation and locomotion SysID, friction coefficients $\\mu$, restitution, and contact geometries create piecewise-smooth complementarity manifolds [@acary2008]. Combining coarse Gaussian/batched smoothing to escape flat basins with local implicit KKT refinement achieves both global jump traversal and crisp final convergence.",
      citations: ["acary2008"]
    }
  ]
};
